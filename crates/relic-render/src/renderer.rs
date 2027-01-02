//! High-level Three.js-style [`Renderer`] driving a complete Tier-1 & Tier-2 pipeline from a
//! [`relic_core::Scene`]: camera & shadow-slot view-frustum culling, discrete distance
//! [`relic_core::Lod`] selection, hardware-instanced PBR meshes for every [`relic_core::Geometry`], cached
//! morph-target vertex deformation, 4-bone GPU skeletal skinning ([`SkinnedMeshPass`]) with live
//! shadow casting, cached [`relic_core::Texture2D`] material maps, 128-light lighting with a 2D PCF
//! [`ShadowAtlas`], custom WGSL [`relic_core::ShaderMaterial`] meshes, back-to-front sorted
//! transparency, [`relic_core::Sprite`] billboards, [`relic_core::LineSegments`] and wireframes,
//! GPU [`relic_core::Points`], 3D ribbons, HDR [`crate::EffectComposer`] post-processing, and exact
//! [`RenderStats`] telemetry.
//!
//! # Frame structure
//!
//! 1. **Shadow pass** ([`Renderer::encode_shadows`]): every opaque shadow-casting
//!    [`relic_core::StandardMaterial`] mesh, [`relic_core::Lod`], and [`relic_core::SkinnedMesh`]
//!    (including off-camera casters whose world AABB intersects a light's shadow frustum) is
//!    rendered into one tile of the shadow atlas per shadow-casting light (up to
//!    [`MAX_SHADOW_MAPS`]).
//! 2. **Opaque phase**: opaque PBR batches (grouped by geometry, pipeline permutation, and
//!    material textures), opaque GPU-skinned meshes, opaque custom-shader meshes, then opaque
//!    lines and wireframes.
//! 3. **Transparent phase**: translucent PBR meshes, translucent GPU-skinned meshes, translucent
//!    custom-shader meshes, and sprites sorted **back-to-front** along the camera's forward axis
//!    (adjacent compatible draws are coalesced without changing order), followed by translucent
//!    lines, point clouds, and ribbons.

use std::collections::{HashMap, HashSet};
use std::hash::BuildHasherDefault;
use std::ops::Range;
use std::sync::{Arc, OnceLock};

#[cfg(feature = "skinned")]
use relic_core::Vertex;
use relic_core::{Camera, Frustum, MeshData, NodeId, Scene};

use crate::color_hook::{ColorHookBinding, ColorHookData};
use crate::context::{CameraBinding, SceneUniforms, TargetFormats};
use crate::ibl::{IblCache, SkyboxPass, TransmissionGrabChain};
use crate::line::{LineBlend, LinePass, LineVertex};
use crate::mesh::{MeshPipelineKey, MeshShadingProfile, SharedLitScene, SharedMeshPipelines};
use crate::pipeline_cache::RelicPipelineCache;
use crate::points::{PointInstance, PointsPass};
use crate::post::LightShaftLights;
use crate::ribbon::{RibbonPass, RibbonVertex};
use crate::shader_pass::ShaderPass;
use crate::shadow::{MAX_SHADOW_MAPS, ShadowAtlas, ShadowPass, ShadowQuality};
#[cfg(feature = "skinned")]
use crate::skinned::SkinnedMeshPass;
use crate::sprite::{SpriteInstance, SpritePass};
use crate::target::OffscreenTarget;
#[cfg(feature = "vat")]
use crate::vat::VatMeshPass;
#[cfg(all(test, feature = "atmosphere"))]
pub(crate) use atmosphere::compile_sky_shader;
use atmosphere::{ActiveBackdrop, AtmosphereState};
pub(crate) use batch_arena::{BatchArena, BatchId, GeoBatch};
use color_hook::clear_color;
use edge_cache::EdgeCache;
pub(crate) use geo_key::GeoKey;
use geo_key::{base_mesh, base_scale};
pub(crate) use material_cache::{MatTexId, MaterialBindCache};
use pipeline_key::{
    is_solid_blended, is_solid_opaque, mesh_pipeline_key, mesh_shading_profile, pipeline_bucket,
    quantized_front_to_back_depth,
};
#[cfg(feature = "skinned")]
use scratch::SkinnedItem;
use scratch::{
    Bounds, MeshItem, OffscreenCaster, PrepareScratch, SortedItem, SortedKind, TransmissiveItem,
    TransmissiveKind,
};
use shadow_cache::PrepareEyeMode;
#[cfg(feature = "skinned")]
use skin_cache::SkinCache;
use texture_cache::TextureCache;
#[cfg(feature = "vat")]
use vat_encode::{DecodedVideoVatCache, VatDraw, VatFrameState};
use water::SceneCapture;

/// Alias for [`Renderer`].
pub type SceneRenderer = Renderer;

/// Frames a cached GPU resource (texture, bind group, geometry batch) may stay unused before
/// it is evicted.
const EVICT_AFTER_FRAMES: u64 = 240;
/// Frames a compiled custom [`ShaderPass`] WGSL module and render pipeline may stay unused before
/// eviction (~45–60 s at 60–80 Hz, avoiding synchronous Naga/driver recompiles when turning away
/// from custom-shader surfaces in a room).
const SHADER_PIPELINE_EVICT_FRAMES: u64 = 3_600;
/// Points-pass viewport used until a target size is known (see [`Renderer::set_viewport_size`]).
const FALLBACK_VIEWPORT: [f32; 2] = [1280.0, 720.0];

/// Fast deterministic `HashMap` avoiding per-lookup `SipHash-1-3` overhead on internal GPU cache
/// keys (`GeoKey`, `MatTexKey`, `(u64, NodeId)`).
pub(crate) type FastHashMap<K, V> =
    HashMap<K, V, BuildHasherDefault<shadow_cache::DeterministicHasher>>;
type FastHashSet<K> = HashSet<K, BuildHasherDefault<shadow_cache::DeterministicHasher>>;

/// Resolved GPU texture `content_id`s for custom `ShaderMaterial` slots (`tex0..tex3`).
type ShaderTexKey = [Option<u64>; 4];

const NO_SHADER_TEXTURES: ShaderTexKey = [None; 4];

/// Cached morph-deformed CPU mesh for an unskinned morphed [`MeshEntry`].
#[derive(Debug)]
struct CachedMorphedMesh {
    generation: u64,
    mesh: Arc<MeshData>,
}

/// A cached GPU value tagged with the frame it was last referenced in.
#[derive(Debug)]
struct Cached<T> {
    value: T,
    last_used: u64,
}

impl<T> Cached<T> {
    fn new(value: T, frame: u64) -> Self {
        Self {
            value,
            last_used: frame,
        }
    }
}

/// One instanced PBR draw (`range` into a batch's instance buffer, or indirect via GPU culling).
#[derive(Clone, Debug, PartialEq)]
struct MeshDraw {
    batch_id: BatchId,
    key: GeoKey,
    range: Range<u32>,
    pipeline: MeshPipelineKey,
    profile: MeshShadingProfile,
    pipeline_bucket: u16,
    tex: MatTexId,
    tbdr_tier: opaque::OpaqueTbdrTier,
    coarse_depth_bucket: u8,
    depth_bucket: u16,
    solid: bool,
    world_aabb: Option<relic_core::Aabb>,
    gpu_indirect: opaque::GpuIndirectKind,
    bindless_collapsed: bool,
}

impl MeshDraw {
    #[inline]
    const fn is_gpu_indirect(&self) -> bool {
        !matches!(self.gpu_indirect, opaque::GpuIndirectKind::Direct)
    }
}

/// One instanced shadow-caster draw (`range` into a batch's instance buffer).
#[derive(Clone, Debug, PartialEq)]
struct ShadowBatchDraw {
    batch_id: BatchId,
    range: Range<u32>,
    cutout: Option<(MatTexId, bool)>,
}

/// One line draw (`range` into the line vertex buffer).
#[derive(Clone, Debug, PartialEq)]
struct LineDraw {
    range: Range<u32>,
    blend: LineBlend,
    depth_write: bool,
}

/// One billboard or particle draw (`range` into the sprite or points instance buffer).
#[derive(Clone, Debug, PartialEq)]
struct PrimDraw {
    range: Range<u32>,
    tex: Option<u64>,
    additive: bool,
    depth_write: bool,
    probe_lit: bool,
}

/// One draw of the back-to-front sorted screen-space refractive transmission sub-phase.
#[derive(Clone, Debug, PartialEq)]
enum TransmissiveDraw {
    Mesh(MeshDraw),
    #[cfg(feature = "vat")]
    Vat(VatDraw),
    #[cfg(feature = "skinned")]
    Skinned(Range<usize>),
}

/// One draw of the back-to-front sorted transparent phase.
#[derive(Clone, Debug, PartialEq)]
enum SortedDraw {
    Mesh(MeshDraw),
    #[cfg(feature = "vat")]
    Vat(VatDraw),
    #[cfg(feature = "skinned")]
    Skinned(Range<usize>),
    Shader(Range<usize>),
    Sprite(PrimDraw),
}

/// High-level Three.js-style scene renderer.
///
/// Evaluates a [`Scene`]'s transform hierarchy, camera & shadow frustum culling,
/// [`relic_core::Lod`] tiers, lights, fog, textures, meshes, morph targets, [`SkinnedMeshPass`]
/// skeletal rigs, custom shaders, sprites, lines, point clouds, and [`relic_core::RibbonCurve`]s,
/// automatically batching meshes of equal geometry into hardware-instanced [`crate::InstancedMeshPass`]
/// draws, rendering shadow maps for up to [`MAX_SHADOW_MAPS`] shadow-casting lights, sorting
/// translucent surfaces back-to-front, and recording exact [`RenderStats`].
#[derive(Debug)]
pub struct Renderer {
    device: wgpu::Device,
    pipeline_cache: RelicPipelineCache,
    background_compiler: Option<crate::background_compile::BackgroundCompiler>,
    formats: TargetFormats,
    multiview_mask: Option<std::num::NonZeroU32>,
    formats_generation: u64,
    hdr_output: bool,
    frame: u64,
    last_scene_id: u64,
    viewport: [f32; 2],
    lit_frame: lighting::LitFrameState,
    light_culling: bool,
    depth_prepass: bool,
    shadow_quality: ShadowQuality,
    /// Whether meshes are drawn with shaders that have only the filter of [`ShadowQuality::Low`]:
    /// so as long as that is what the renderer is set to. Probe faces of a renderer set higher
    /// borrow the tier for a moment, and use the shaders that are there.
    single_tap_shadows: bool,
    direct_exposure: f32,
    direct_exposure_configured: bool,
    water_scene_capture: bool,
    box_capacity: usize,
    sphere_capacity: usize,
    ribbon_vertex_capacity: usize,
    camera_binding: CameraBinding,
    depth_camera_bg: wgpu::BindGroup,
    mesh_shared: Arc<SharedMeshPipelines>,
    color_hook: Option<ColorHookBinding>,
    shared_lit_scene: SharedLitScene,
    batches: BatchArena,
    batch_order: Vec<BatchId>,
    scratch: PrepareScratch,
    instanced: instanced::InstancedCache,
    morphed_meshes: FastHashMap<(u64, NodeId), Cached<CachedMorphedMesh>>,
    #[cfg(feature = "skinned")]
    skinned_meshes: SkinCache,
    #[cfg(feature = "skinned")]
    morph_scratch: Vec<Vertex>,
    textures: TextureCache,
    material_bgs: MaterialBindCache,
    material_bg_generation: u64,
    lightmaps: material_cache::LightmapCache,
    surface_details: material_cache::SurfaceDetailCache,
    sprite_bgs: FastHashMap<u64, Cached<wgpu::BindGroup>>,
    points_bgs: FastHashMap<u64, Cached<wgpu::BindGroup>>,
    edge_cache: EdgeCache,
    shader_meshes: FastHashMap<GeoKey, Cached<(u64, u64, Arc<MeshData>)>>,
    next_shader_mesh_id: u64,
    shadow_atlas: ShadowAtlas,
    shadow_cache: shadow_cache::ShadowAtlasCache,
    shadow_last_used_frame: u64,
    shadow_pass: Option<ShadowPass>,
    #[cfg(feature = "virtual-shadows")]
    virtual_shadows: Option<crate::VirtualShadowPass>,
    #[cfg(feature = "virtual-shadows")]
    vsm_last_used_frame: u64,
    shadow_count: usize,
    shadow_is_octa: [bool; MAX_SHADOW_MAPS],
    shaft_lights: LightShaftLights,
    shadow_draws: [Vec<ShadowBatchDraw>; MAX_SHADOW_MAPS],
    #[cfg(feature = "skinned")]
    skinned_shadow_draws: [Vec<Range<usize>>; MAX_SHADOW_MAPS],
    ibl_cache: OnceLock<IblCache>,
    skybox: Option<SkyboxPass>,
    atmosphere: AtmosphereState,
    backdrop: ActiveBackdrop,
    transmission_grab: Option<TransmissionGrabChain>,
    transmission_last_used_frame: u64,
    scene_capture: SceneCapture,
    #[cfg(feature = "skinned")]
    skinned_pass: Option<SkinnedMeshPass>,
    #[cfg(feature = "skinned")]
    opaque_skinned_count: usize,
    #[cfg(feature = "vat")]
    vat_pass: Option<VatMeshPass>,
    #[cfg(feature = "vat")]
    video_vat_cache: DecodedVideoVatCache,
    #[cfg(feature = "vat")]
    vat_lightmap_uvs: vat_encode::VatLightmapUvs,
    #[cfg(feature = "vat")]
    vat_state: VatFrameState,
    #[cfg(feature = "vat")]
    vat_bilinear_angular_threshold: f32,
    shader_pass: Option<ShaderPass>,
    sprites: Option<SpritePass>,
    lines: Option<LinePass>,
    points: Option<PointsPass>,
    ribbons: Option<RibbonPass>,
    decals: decals::DecalState,
    vfx: vfx::VfxState,
    opaque_draws: Vec<MeshDraw>,
    solid_opaque_count: usize,
    coverage_opaque_end: usize,
    opaque_bundle: bundles::OpaqueBundleCache,
    bindless_opaque: bindless_opaque::BindlessOpaqueState,
    opaque_shader_count: usize,
    transmissive_draws: Vec<TransmissiveDraw>,
    sorted_draws: Vec<SortedDraw>,
    outline_mesh_draws: Vec<(BatchId, Range<u32>)>,
    #[cfg(feature = "skinned")]
    outline_skinned_draws: Vec<Range<usize>>,
    opaque_line_draws: Vec<LineDraw>,
    transparent_line_draws: Vec<LineDraw>,
    #[cfg(feature = "wide-lines")]
    wide_lines: crate::wide_lines::WideLinesState,
    #[cfg(feature = "terrain-clipmaps")]
    terrain: Option<crate::terrain::TerrainPass>,
    deformable: Option<crate::deformable::DeformableSurfacePass>,
    #[cfg(feature = "grass-blades")]
    grass: Option<crate::grass::GrassPass>,
    #[cfg(feature = "dust-motes")]
    dust_motes: Option<crate::dust_motes::DustMotesPass>,
    #[cfg(feature = "meshlets")]
    meshlet_pass: Option<crate::meshlet::MeshletPass>,
    #[cfg(feature = "dynamic-gi")]
    dynamic_gi: Option<crate::dynamic_gi::DynamicGiPass>,
    restir_di: Option<crate::restir_di::RestirDiPass>,
    sdf_shadows: Option<crate::SdfShadowsPass>,
    #[cfg(feature = "water")]
    spectral_caustics: Option<crate::caustics::SpectralCausticsPass>,
    oit_mode: relic_core::OitMode,
    wboit: Option<crate::wboit::WboitState>,
    impostors: Option<crate::impostor::ImpostorPass>,
    impostor_atlases: FastHashMap<(u64, u64), Cached<crate::impostor::GpuImpostorAtlas>>,
    impostor_draws: Vec<wboit_impostor::ImpostorDraw>,
    impostor_instance_count: u32,
    points_draws: Vec<PrimDraw>,
    line_verts: Vec<LineVertex>,
    sprite_instances: Vec<SpriteInstance>,
    point_instances: Vec<PointInstance>,
    retained_prims: prims::RetainedPrims,
    ribbon_verts: Vec<RibbonVertex>,
    offscreen: offscreen::OffscreenViews,
    floating_origin: floating_origin::FloatingOriginState,
    motion: motion::MotionHistory,
    opaque_reuse: opaque_reuse::OpaqueReuse,
    gpu_cull: gpu_cull::RendererGpuCull,
    gpu_timer: Option<crate::timing::GpuTimer>,
    gpu_timing_detail: crate::timing::GpuTimingDetail,
    staging_belt: crate::upload::StagingBelt,
    staging_belt_chunk_size: wgpu::BufferAddress,
    #[cfg(feature = "xr")]
    last_stereo_lighting_builds: u32,
    #[cfg(feature = "xr")]
    last_stereo_shadow_passes: u32,
    #[cfg(feature = "xr")]
    hidden_area_mask: crate::xr::HiddenAreaMaskState,
    #[cfg(feature = "xr")]
    space_warp: crate::xr::SpaceWarpMotionState,
    stats: RenderStats,
    frame_trace: crate::perf_trace::FrameTrace,
}

impl Renderer {
    /// Creates a scene renderer for `formats` with generous default capacities
    /// (`4096` boxes, `256` spheres, `8192` ribbon vertices; every buffer grows on demand).
    pub fn new(device: &wgpu::Device, formats: TargetFormats) -> Self {
        Self::with_capacities(device, formats, 4096, 256, 8192)
    }

    /// Creates a scene renderer with explicit initial instance/vertex capacities.
    ///
    /// Render passes and WGSL shaders are compiled lazily on demand when a [`Scene`] first submits
    /// primitives, shadows, environment lighting, or custom materials that require them.
    pub fn with_capacities(
        device: &wgpu::Device,
        formats: TargetFormats,
        box_capacity: usize,
        sphere_capacity: usize,
        ribbon_vertex_capacity: usize,
    ) -> Self {
        rune_wgsl_gpu::install();
        let pipeline_cache = RelicPipelineCache::new(device);
        let camera_binding = CameraBinding::new(device);
        let mesh_shared = Arc::new(SharedMeshPipelines::new_with_cache(
            device,
            formats,
            pipeline_cache.as_wgpu(),
        ));
        let depth_camera_bg = mesh_shared
            .resources()
            .create_depth_bind_group(&camera_binding.buffer);
        Self {
            device: device.clone(),
            pipeline_cache,
            background_compiler: None,
            formats,
            multiview_mask: None,
            formats_generation: 0,
            hdr_output: false,
            frame: 0,
            last_scene_id: 0,
            viewport: FALLBACK_VIEWPORT,
            lit_frame: lighting::LitFrameState::default(),
            light_culling: true,
            depth_prepass: true,
            shadow_quality: ShadowQuality::High,
            single_tap_shadows: false,
            direct_exposure: 1.0,
            direct_exposure_configured: false,
            water_scene_capture: true,
            box_capacity,
            sphere_capacity,
            ribbon_vertex_capacity,
            camera_binding,
            depth_camera_bg,
            mesh_shared,
            color_hook: None,
            shared_lit_scene: SharedLitScene::default(),
            batches: BatchArena::default(),
            batch_order: Vec::new(),
            scratch: PrepareScratch::default(),
            instanced: instanced::InstancedCache::default(),
            morphed_meshes: FastHashMap::default(),
            #[cfg(feature = "skinned")]
            skinned_meshes: SkinCache::default(),
            #[cfg(feature = "skinned")]
            morph_scratch: Vec::new(),
            textures: TextureCache::default(),
            material_bgs: MaterialBindCache::default(),
            material_bg_generation: 0,
            lightmaps: material_cache::LightmapCache::default(),
            surface_details: material_cache::SurfaceDetailCache::default(),
            sprite_bgs: FastHashMap::default(),
            points_bgs: FastHashMap::default(),
            edge_cache: EdgeCache::default(),
            shader_meshes: FastHashMap::default(),
            next_shader_mesh_id: 1,
            shadow_atlas: ShadowAtlas::new_lazy(device),
            shadow_cache: shadow_cache::ShadowAtlasCache::default(),
            shadow_last_used_frame: 0,
            shadow_pass: None,
            #[cfg(feature = "virtual-shadows")]
            virtual_shadows: None,
            #[cfg(feature = "virtual-shadows")]
            vsm_last_used_frame: 0,
            shadow_count: 0,
            shadow_is_octa: [false; MAX_SHADOW_MAPS],
            shaft_lights: LightShaftLights::default(),
            shadow_draws: std::array::from_fn(|_| Vec::new()),
            #[cfg(feature = "skinned")]
            skinned_shadow_draws: std::array::from_fn(|_| Vec::new()),
            ibl_cache: OnceLock::new(),
            skybox: None,
            atmosphere: AtmosphereState::default(),
            backdrop: ActiveBackdrop::None,
            transmission_grab: None,
            transmission_last_used_frame: 0,
            scene_capture: SceneCapture::None,
            #[cfg(feature = "skinned")]
            skinned_pass: None,
            #[cfg(feature = "skinned")]
            opaque_skinned_count: 0,
            #[cfg(feature = "vat")]
            vat_pass: None,
            #[cfg(feature = "vat")]
            video_vat_cache: DecodedVideoVatCache::default(),
            #[cfg(feature = "vat")]
            vat_lightmap_uvs: vat_encode::VatLightmapUvs::default(),
            #[cfg(feature = "vat")]
            vat_state: VatFrameState::default(),
            #[cfg(feature = "vat")]
            vat_bilinear_angular_threshold: vat_encode::DEFAULT_VAT_BILINEAR_ANGULAR_THRESHOLD,
            shader_pass: None,
            sprites: None,
            lines: None,
            points: None,
            ribbons: None,
            decals: decals::DecalState::default(),
            vfx: vfx::VfxState::default(),
            opaque_draws: Vec::new(),
            solid_opaque_count: 0,
            coverage_opaque_end: 0,
            opaque_bundle: bundles::OpaqueBundleCache::default(),
            bindless_opaque: bindless_opaque::BindlessOpaqueState::default(),
            opaque_shader_count: 0,
            transmissive_draws: Vec::new(),
            sorted_draws: Vec::new(),
            outline_mesh_draws: Vec::new(),
            #[cfg(feature = "skinned")]
            outline_skinned_draws: Vec::new(),
            opaque_line_draws: Vec::new(),
            transparent_line_draws: Vec::new(),
            #[cfg(feature = "wide-lines")]
            wide_lines: crate::wide_lines::WideLinesState::default(),
            #[cfg(feature = "terrain-clipmaps")]
            terrain: None,
            deformable: None,
            #[cfg(feature = "grass-blades")]
            grass: None,
            #[cfg(feature = "dust-motes")]
            dust_motes: None,
            #[cfg(feature = "meshlets")]
            meshlet_pass: None,
            #[cfg(feature = "dynamic-gi")]
            dynamic_gi: None,
            restir_di: None,
            sdf_shadows: None,
            #[cfg(feature = "water")]
            spectral_caustics: None,
            oit_mode: relic_core::OitMode::Sorted,
            wboit: None,
            impostors: None,
            impostor_atlases: FastHashMap::default(),
            impostor_draws: Vec::new(),
            impostor_instance_count: 0,
            points_draws: Vec::new(),
            line_verts: Vec::new(),
            sprite_instances: Vec::new(),
            point_instances: Vec::new(),
            retained_prims: prims::RetainedPrims::default(),
            ribbon_verts: Vec::with_capacity(1024),
            offscreen: offscreen::OffscreenViews::default(),
            floating_origin: floating_origin::FloatingOriginState::default(),
            motion: motion::MotionHistory::default(),
            opaque_reuse: opaque_reuse::OpaqueReuse::default(),
            gpu_cull: gpu_cull::RendererGpuCull::new(device),
            gpu_timer: None,
            gpu_timing_detail: crate::timing::GpuTimingDetail::Coarse,
            staging_belt: crate::upload::StagingBelt::new(
                device.clone(),
                crate::upload::DEFAULT_STAGING_BELT_CHUNK_SIZE,
            ),
            staging_belt_chunk_size: crate::upload::DEFAULT_STAGING_BELT_CHUNK_SIZE,
            #[cfg(feature = "xr")]
            last_stereo_lighting_builds: 0,
            #[cfg(feature = "xr")]
            last_stereo_shadow_passes: 0,
            #[cfg(feature = "xr")]
            hidden_area_mask: crate::xr::HiddenAreaMaskState::default(),
            #[cfg(feature = "xr")]
            space_warp: crate::xr::SpaceWarpMotionState::default(),
            stats: RenderStats::default(),
            frame_trace: crate::perf_trace::FrameTrace::default(),
        }
    }

    /// Most recent per-frame CPU stall and GPU resource-creation trace
    /// ([`crate::FrameTrace`]). Always empty with zero runtime overhead in default `--release`
    /// builds without `--features perf-trace`.
    #[inline]
    pub fn frame_trace(&self) -> &crate::perf_trace::FrameTrace {
        &self.frame_trace
    }

    /// Safe driver pipeline cache owned by this renderer ([`RelicPipelineCache`]).
    #[inline]
    pub fn pipeline_cache(&self) -> &RelicPipelineCache {
        &self.pipeline_cache
    }

    /// Returns `true` when this renderer owns an active driver [`wgpu::PipelineCache`] (created
    /// safely via [`wgpu::Device::create_empty_pipeline_cache`] when
    /// [`crate::supports_pipeline_cache`] is `true` on `device`).
    #[inline]
    pub fn has_pipeline_cache(&self) -> bool {
        self.pipeline_cache.is_active()
    }

    /// Extracts serialized driver pipeline-cache bytes accumulated so far, or `None` when pipeline
    /// caching is inactive or when the active backend manages pipeline caches transparently without
    /// exposing raw bytes.
    #[inline]
    pub fn pipeline_cache_data(&self) -> Option<Vec<u8>> {
        self.pipeline_cache.get_data()
    }

    /// Target formats this renderer is currently compiled for.
    pub fn formats(&self) -> TargetFormats {
        self.formats
    }

    /// Controls whether PBR fragment shaders emit raw linear HDR radiance (`true`) for
    /// [`crate::EffectComposer`] post-processing instead of colours tone mapped with AgX for direct
    /// display (`false`, the default).
    pub fn set_hdr_output(&mut self, hdr_output: bool) {
        self.hdr_output = hdr_output;
    }

    /// Whether raw linear HDR output mode is enabled on [`crate::SceneLighting`].
    #[inline]
    pub fn hdr_output(&self) -> bool {
        self.hdr_output
    }

    /// GPU Image-Based Lighting cache holding prefiltered specular & irradiance cubemaps and the
    /// shared `128 × 128` split-sum BRDF + Charlie sheen LUT.
    #[inline]
    pub fn ibl_cache(&self) -> &IblCache {
        self.ibl_cache.get_or_init(|| IblCache::new(&self.device))
    }

    /// Mutable access to the GPU [`IblCache`].
    #[inline]
    pub fn ibl_cache_mut(&mut self) -> &mut IblCache {
        let _ = self.ibl_cache.get_or_init(|| IblCache::new(&self.device));
        match self.ibl_cache.get_mut() {
            Some(cache) => cache,
            None => unreachable!(),
        }
    }

    /// Sets the physical viewport size in pixels used for constant-pixel-size
    /// [`relic_core::Points`] (`size_attenuation = false`).
    ///
    /// [`relic_core::Reflector`] mirrors size their reflection from it too.
    ///
    /// [`Self::encode_into`] (and everything built on it) sets this automatically from the
    /// target; call it yourself only when using [`Self::prepare`] + [`Self::draw`].
    pub fn set_viewport_size(&mut self, width: u32, height: u32) {
        self.viewport = [width.max(1) as f32, height.max(1) as f32];
    }

    #[inline]
    fn has_outlined_draws(&self) -> bool {
        #[cfg_attr(
            not(any(feature = "skinned", feature = "vat")),
            expect(unused_mut, reason = "mutated when `skinned` or `vat` is enabled")
        )]
        let mut any = !self.outline_mesh_draws.is_empty();
        #[cfg(feature = "skinned")]
        {
            any |= !self.outline_skinned_draws.is_empty();
        }
        #[cfg(feature = "vat")]
        {
            any |= !self.vat_state.outline_draws.is_empty();
        }
        any
    }

    /// Rebuilds internal render pipelines in place when `formats` differs from [`Self::formats`]
    /// (for example when switching between direct LDR output and an `Rgba16Float` [`crate::EffectComposer`]),
    /// preserving format-independent caches (`ibl_cache`, `shadow_atlas`, `shadow_pass`,
    /// `transmission_grab`, `video_vat_cache`, `textures`, and mesh geometry buffers).
    fn ensure_formats(&mut self, device: &wgpu::Device, formats: TargetFormats) {
        self.ensure_formats_with_multiview(device, formats, None);
    }

    /// Rebuilds internal render pipelines in place when `formats` or `multiview_mask` differs from
    /// the currently active configuration.
    pub(super) fn ensure_formats_with_multiview(
        &mut self,
        device: &wgpu::Device,
        formats: TargetFormats,
        multiview_mask: Option<std::num::NonZeroU32>,
    ) {
        if self.formats != formats || self.multiview_mask != multiview_mask {
            self.formats = formats;
            self.multiview_mask = multiview_mask;
            self.rebuild_passes(device, false);
        }
    }

    /// Evaluates `scene` from `camera` and uploads every uniform, instance, vertex, texture, and
    /// shadow-slot buffer to the GPU while computing exact [`RenderStats`].
    ///
    /// The scene's offscreen views that are due (render targets, reflection probes, mirrors) are
    /// drawn and submitted to `queue` here, ahead of the frame they appear in.
    ///
    /// When using your own render pass, call [`Self::encode_shadows`] on the frame encoder
    /// *before* beginning the pass and [`Self::draw`] inside it; or use [`Self::render`] /
    /// [`Self::encode`] / [`Self::encode_into`] / [`Self::render_with_composer`] for one-call
    /// rendering into an [`OffscreenTarget`].
    pub fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene,
        camera: &Camera,
    ) {
        let saved_origin = self.save_floating_origin_view_state();
        let (_, rel_camera) = self.begin_view_floating_origin(scene, camera);
        self.floating_origin.camera_already_relative = true;
        self.render_offscreen_views(device, queue, None, scene, &rel_camera);
        self.prepare_for(device, queue, None, scene, &rel_camera, None);
        let main_view = self.offscreen.pass.is_none();
        self.restore_floating_origin_view_state(saved_origin, main_view);
        self.textures.submit_pending_mips(device, queue);
    }

    /// [`Self::prepare`] for a frame drawn into a full target of `target_size` pixels, which
    /// lets the light clusters map fragment coordinates to tiles (`None` shades unculled).
    ///
    /// When `encoder` is `Some`, mid-frame GPU bakes (IBL convolution, procedural atmosphere IBL,
    /// BRDF/LTC LUT init, dummy shadow/IBL clears, and spotlight gobo atlas blits) record directly
    /// onto `encoder` so the frame executes in a single [`wgpu::Queue::submit`].
    fn prepare_for(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: Option<&mut wgpu::CommandEncoder>,
        scene: &Scene,
        camera: &Camera,
        target_size: Option<[u32; 2]>,
    ) {
        self.prepare_for_mode(
            device,
            queue,
            encoder,
            scene,
            camera,
            target_size,
            PrepareEyeMode::Monocular,
        );
    }

    fn prepare_for_mode(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        mut encoder: Option<&mut wgpu::CommandEncoder>,
        scene: &Scene,
        camera: &Camera,
        target_size: Option<[u32; 2]>,
        eye_mode: PrepareEyeMode<'_>,
    ) {
        let t_prepare = stats::FrameClock::start();
        let (_, is_secondary_eye) = eye_mode.flags();
        let already_rel = self.floating_origin.camera_already_relative;
        let (active_origin, rel_cam_val) = if already_rel {
            self.floating_origin
                .ensure_shifted_worlds(scene, self.floating_origin.active_origin);
            (self.floating_origin.active_origin, *camera)
        } else if is_secondary_eye {
            let ro = self.floating_origin.active_origin;
            self.floating_origin.ensure_shifted_worlds(scene, ro);
            (ro, camera.relative_to(ro.0))
        } else {
            self.begin_view_floating_origin(scene, camera)
        };
        let camera = &rel_cam_val;
        #[cfg(feature = "xr")]
        let (rel_center_storage, rel_right_storage);
        let eye_mode = match eye_mode {
            #[cfg(feature = "xr")]
            PrepareEyeMode::StereoPrimary {
                center_camera,
                gpu_cull_right,
                out_shared,
            } if !already_rel
                && (!active_origin.is_zero() || !center_camera.world_origin.is_zero()) =>
            {
                rel_center_storage = center_camera.relative_to(active_origin.0);
                rel_right_storage = gpu_cull_right.map(|rc| rc.relative_to(active_origin.0));
                PrepareEyeMode::StereoPrimary {
                    center_camera: &rel_center_storage,
                    gpu_cull_right: rel_right_storage.as_ref(),
                    out_shared,
                }
            }
            #[cfg(feature = "xr")]
            PrepareEyeMode::StereoMultiview {
                center_camera,
                right_camera,
            } if !already_rel
                && (!active_origin.is_zero()
                    || !center_camera.world_origin.is_zero()
                    || !right_camera.world_origin.is_zero()) =>
            {
                rel_center_storage = center_camera.relative_to(active_origin.0);
                rel_right_storage = Some(right_camera.relative_to(active_origin.0));
                PrepareEyeMode::StereoMultiview {
                    center_camera: &rel_center_storage,
                    right_camera: rel_right_storage.as_ref().unwrap_or(right_camera),
                }
            }
            other => other,
        };
        let _ = active_origin;
        let right_camera = eye_mode.right_camera();
        let gpu_cull_mode = eye_mode.gpu_cull_secondary_camera();
        self.last_scene_id = scene.id();
        // Offscreen views are drawn within the frame of the main view that follows them; a stereo
        // pair shares one frame number across both eyes.
        if !is_secondary_eye && self.offscreen.pass.is_none() {
            self.frame += 1;
            self.textures.begin_streaming_frame();
        }
        let frame = self.frame;
        if let Some(enc) = encoder.as_deref_mut() {
            self.shadow_atlas.ensure_dummy_cleared(enc);
        } else {
            self.shadow_atlas.ensure_initialized(queue);
        }
        self.mesh_shared
            .resources()
            .defaults
            .ensure_uploaded_shared(queue);
        let bg = scene.background;
        let hook_values = self.active_hook_values(scene);
        {
            let mut uploader = crate::upload::BufferUploader::new(
                &mut self.staging_belt,
                encoder.as_deref_mut(),
                queue,
            );
            self.camera_binding
                .write_with(&mut uploader, &SceneUniforms::new(camera, bg, scene.time));
            if let Some(hook) = &self.color_hook {
                let block = ColorHookData::new(camera, right_camera, self.viewport, hook_values);
                hook.write_with(&mut uploader, &block);
            }
        }

        let saved_shadow_count = self.shadow_count;
        let single_eye = matches!(eye_mode, PrepareEyeMode::Monocular);
        self.begin_opaque_reuse_view(single_eye && self.offscreen.pass.is_none());
        self.reset_frame_state();
        if is_secondary_eye {
            self.shadow_count = saved_shadow_count;
        }
        if gpu_cull_mode.is_some() {
            self.begin_gpu_cull_view(target_size);
        }
        let mut phase_clock = stats::FrameClock::start();
        let cull_start = phase_clock;

        let mut taken_worlds = Vec::new();
        let worlds = self.take_or_borrow_worlds(scene, &mut taken_worlds);
        let graph_us = phase_clock.lap();
        let camera_frustum = match &eye_mode {
            #[cfg(feature = "xr")]
            PrepareEyeMode::StereoPrimary { center_camera, .. }
            | PrepareEyeMode::StereoMultiview { center_camera, .. } => {
                let cull_cam = stereo::stereo_union_cull_camera(camera, center_camera);
                Frustum::from_camera(&cull_cam)
            }
            _ => Frustum::from_camera(camera),
        };

        let mut scratch = std::mem::take(&mut self.scratch);
        scratch.clear();
        let mut caster_bounds = Bounds::default();
        let mut plane_bounds = Bounds::default();

        #[cfg(any(feature = "skinned", feature = "vat"))]
        let is_node_outlined = |node: NodeId| draw::is_node_outlined(scene, node);
        let mirror_pass = self.offscreen.is_mirror_pass();
        let max_draw_distance = self.offscreen.max_draw_distance();
        let collect_shadow_casters = !is_secondary_eye && warm::scene_has_shadow_casters(scene);

        // 1. Collect scene geometry: meshes, LODs, skinned, VAT, sprites, lines, points, instanced.
        self.collect_meshes(
            device,
            queue,
            scene,
            worlds,
            camera,
            &camera_frustum,
            mirror_pass,
            collect_shadow_casters,
            max_draw_distance,
            frame,
            &mut scratch,
            &mut caster_bounds,
            &mut plane_bounds,
        );
        self.collect_lods(
            (device, queue),
            (scene, worlds, camera, &camera_frustum),
            collect_shadow_casters,
            (&mut caster_bounds, &mut plane_bounds),
            &mut scratch,
        );
        #[cfg(feature = "skinned")]
        self.collect_skinned_meshes(
            device,
            queue,
            scene,
            worlds,
            camera,
            &camera_frustum,
            mirror_pass,
            collect_shadow_casters,
            max_draw_distance,
            is_node_outlined,
            frame,
            &mut scratch,
            &mut caster_bounds,
        );
        #[cfg(feature = "vat")]
        self.collect_vat_meshes(
            device,
            queue,
            scene,
            worlds,
            camera,
            &camera_frustum,
            collect_shadow_casters,
            is_node_outlined,
            frame,
            &mut scratch.opaque_vat,
            &mut scratch.offscreen_vat_casters,
            &mut scratch.transmissive,
            &mut scratch.sorted,
            &mut caster_bounds,
        );
        #[cfg(feature = "meshlets")]
        self.collect_meshlets(
            device,
            queue,
            scene,
            worlds,
            camera,
            &camera_frustum,
            collect_shadow_casters,
            frame,
            &mut caster_bounds,
            &mut scratch.collected_meshlets,
        );

        let visible_nodes = scene.graph().world_visibility_slice();
        self.collect_sprites(
            device,
            queue,
            scene,
            worlds,
            visible_nodes,
            camera,
            &camera_frustum,
            frame,
            &mut scratch,
        );
        self.collect_scene_lines(scene, worlds, visible_nodes);
        self.collect_scene_points(device, queue, scene, worlds, visible_nodes, frame);

        let use_gpu_cull = gpu_cull_mode
            .is_some_and(|right| self.use_gpu_cull_for_instances(target_size, right.is_some()));
        self.collect_instanced(
            (device, queue),
            (scene, worlds, camera, &camera_frustum),
            use_gpu_cull,
            (&mut caster_bounds, &mut plane_bounds),
            (&mut scratch.sorted, &mut scratch.transmissive),
        );
        let collect_us = phase_clock.lap();

        // 2. Sort & coalesce opaque, transmissive, water/decals, and transparent draw lists.
        self.assign_and_sort_opaque_draws(&mut scratch, collect_shadow_casters);
        #[cfg(feature = "vat")]
        self.assign_opaque_vat_draws(&mut scratch.opaque_vat, &mut scratch.assigned_vat_casters);
        let transmissive_needs_mips = self.sort_and_coalesce_transmissive(&mut scratch);
        let water_captures =
            self.collect_water(device, queue, scene, worlds, camera, target_size.is_some());
        self.collect_decals(device, queue, scene, worlds, camera, target_size);
        self.collect_vfx(
            device,
            queue,
            scene,
            camera,
            &camera_frustum,
            worlds,
            visible_nodes,
            target_size,
            frame,
        );
        self.scene_capture = SceneCapture::of(
            !self.transmissive_draws.is_empty(),
            transmissive_needs_mips,
            water_captures,
        );
        self.sort_and_coalesce_transparent(&mut scratch);
        if !is_secondary_eye && self.offscreen.pass.is_none() {
            self.step_texture_streaming(device, queue, scene);
        }

        // 3. Lights, shadow slots, and per-slot shadow frustum culling.
        let sort_us = phase_clock.lap();
        let (lighting, lit) = self.prepare_lighting_and_shadows(
            device,
            queue,
            encoder.as_deref_mut(),
            (scene, worlds),
            camera,
            right_camera,
            target_size,
            eye_mode,
            frame,
            &caster_bounds,
            &plane_bounds,
            &mut scratch,
        );

        // 4. GPU uploads, eviction, GPU-cull / opaque render bundles, and terrain/foliage passes.
        let shadow_cull_us = phase_clock.lap();
        let cull_us = cull_start.elapsed_to(phase_clock);
        self.upload_scene_geometry_passes(
            device,
            queue,
            encoder.as_deref_mut(),
            (scene, worlds),
            camera,
            right_camera,
            &lighting,
            &lit,
            frame,
            target_size,
            &scratch,
        );
        let formats = self.formats;
        let fog = scene.fog;
        self.upload_prims(
            device,
            queue,
            encoder.as_deref_mut(),
            camera,
            right_camera,
            formats,
            fog,
            &lit,
        );
        self.upload_custom_shaders(
            device,
            queue,
            encoder.as_deref_mut(),
            scene,
            camera,
            right_camera,
            bg,
            fog,
            frame,
            &lit,
            &mut scratch,
        );
        self.upload_ribbons(device, queue, encoder.as_deref_mut(), scene, camera);
        self.upload_vfx(device, queue, encoder, scene, camera);
        if !is_secondary_eye {
            self.evict_stale();
        }
        self.finalize_gpu_cull_and_bundles(device, queue, camera, target_size, gpu_cull_mode);

        #[cfg(feature = "terrain-clipmaps")]
        self.prepare_terrain(device, queue, scene, camera, &lighting);
        self.prepare_deformable_surface(device, queue, scene, camera, &lighting);
        #[cfg(feature = "grass-blades")]
        self.prepare_grass(device, queue, scene, camera, &lighting);
        self.prepare_impostors(
            device,
            queue,
            scene,
            worlds,
            visible_nodes,
            &camera_frustum,
            camera,
            &lighting,
            frame,
        );
        #[cfg(feature = "dust-motes")]
        self.prepare_dust_motes(
            device,
            queue,
            scene,
            camera,
            &lighting,
            target_size.unwrap_or([
                self.viewport[0].max(1.0) as u32,
                self.viewport[1].max(1.0) as u32,
            ]),
        );
        #[cfg(feature = "dynamic-gi")]
        if single_eye
            && self.offscreen.pass.is_none()
            && let Some(size) = target_size
        {
            self.prepare_dynamic_gi(device, queue, scene, worlds, camera, size);
        }
        if single_eye
            && self.offscreen.pass.is_none()
            && let Some(size) = target_size
        {
            self.prepare_restir_di(device, queue, scene, worlds, camera, size);
            self.prepare_sdf_shadows(device, queue, scene, camera, size);
            #[cfg(feature = "water")]
            self.prepare_spectral_caustics(device, scene, worlds, camera, &lighting, size);
        }

        // 5. Finalize exact RenderStats across shadow + main passes.
        let upload_us = phase_clock.lap();
        let prepare_us = t_prepare.elapsed_to(phase_clock);
        self.finalize_stats(
            &lighting,
            #[cfg(feature = "skinned")]
            &scratch.skinned_items,
            &scratch.shader_tri_counts,
            stats::CpuPhaseSamples {
                prepare_us,
                graph_us,
                collect_us,
                sort_us,
                shadow_cull_us,
                cull_us,
                upload_us,
            },
        );
        scratch.lights = lighting.lights;
        self.scratch = scratch;
        self.restore_taken_worlds(taken_worlds);
    }

    /// Prepares `scene`, records its shadow pass and offscreen MSAA render pass (automatically
    /// splitting into a 2-pass [`TransmissionGrabChain`] refraction capture when transmissive
    /// meshes are visible) directly onto an existing `encoder`.
    pub fn encode_into(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        scene: &Scene,
        camera: &Camera,
        target: &OffscreenTarget,
    ) {
        self.encode_into_with_custom_draws(
            device,
            queue,
            encoder,
            scene,
            camera,
            target,
            |_, _| {},
        );
    }

    /// Like [`Self::encode_into`], invoking `custom_draws(renderer, &mut pass)` inside the active
    /// 3D scene [`wgpu::RenderPass`] right before MSAA resolve so external zero-copy draws (such as
    /// opt-in WebGPU compute `GpuParticleSystem` and `GpuSpringCloth`) composite with full
    /// `Depth32Float` testing and report telemetry via [`Self::add_external_stats`].
    pub fn encode_into_with_custom_draws(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        scene: &Scene,
        camera: &Camera,
        target: &OffscreenTarget,
        custom_draws: impl FnOnce(&mut Self, &mut wgpu::RenderPass<'_>),
    ) {
        self.begin_timed_frame(encoder, None);
        self.encode_into_with_custom_draws_inner(
            device,
            queue,
            encoder,
            scene,
            camera,
            target,
            |_| true,
            custom_draws,
        );
        self.staging_belt.finish_and_recall_on_submit(encoder);
        self.end_timed_frame();
    }

    pub(super) fn encode_into_with_custom_draws_inner(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        scene: &Scene,
        camera: &Camera,
        target: &OffscreenTarget,
        store_depth: impl FnOnce(&Self) -> bool,
        custom_draws: impl FnOnce(&mut Self, &mut wgpu::RenderPass<'_>),
    ) {
        self.ensure_formats(device, target.formats());
        self.set_viewport_size(target.width(), target.height());
        let size = [target.width(), target.height()];
        let saved_origin = self.save_floating_origin_view_state();
        let (_, rel_camera) = self.begin_view_floating_origin(scene, camera);
        let camera = &rel_camera;
        self.floating_origin.camera_already_relative = true;
        self.render_offscreen_views(device, queue, Some(encoder), scene, camera);
        self.prepare_for(device, queue, Some(encoder), scene, camera, Some(size));
        let main_view = self.offscreen.pass.is_none();
        self.restore_floating_origin_view_state(saved_origin, main_view);
        let t_encode = stats::FrameClock::start();
        self.textures.flush_pending_mips(device, encoder);
        self.encode_gpu_cull_syncs(device, queue, encoder);
        self.encode_shadows(encoder);
        #[cfg(feature = "water")]
        if self.offscreen.pass.is_none()
            && let Some(caustics) = &mut self.spectral_caustics
        {
            let timer = self.gpu_timer.as_ref().map(crate::timing::GpuTimer::passes);
            caustics.encode_caustic_map(queue, encoder, &mut self.staging_belt, timer);
        }
        #[cfg(feature = "dynamic-gi")]
        if self.offscreen.pass.is_none()
            && let Some(dynamic_gi) = &mut self.dynamic_gi
        {
            let timer = self.gpu_timer.as_ref().map(crate::timing::GpuTimer::passes);
            dynamic_gi.encode_probe_update(device, queue, encoder, &mut self.staging_belt, timer);
        }
        let clear = clear_color(scene);
        let keep_depth = store_depth(self);
        #[cfg(feature = "meshlets")]
        let prepass_ran = self
            .encode_cull_and_depth_prepass_with_meshlets(device, queue, encoder, camera, target);
        #[cfg(not(feature = "meshlets"))]
        let prepass_ran =
            self.encode_cull_and_depth_prepass(device, queue, encoder, camera, target);
        #[cfg(all(feature = "virtual-shadows", feature = "compute"))]
        if prepass_ran
            && self.offscreen.pass.is_none()
            && let Some(vsm) = &mut self.virtual_shadows
        {
            vsm.encode_depth_demand_mark(device, queue, encoder, target, camera);
        }
        let has_dust_motes = {
            #[cfg(feature = "dust-motes")]
            {
                self.dust_motes
                    .as_ref()
                    .is_some_and(crate::dust_motes::DustMotesPass::has_draws)
            }
            #[cfg(not(feature = "dust-motes"))]
            {
                false
            }
        };
        let water_first =
            self.offscreen.water.is_behind_glass() && !self.transmissive_draws.is_empty();
        let has_dynamic_gi = {
            #[cfg(feature = "dynamic-gi")]
            {
                self.offscreen.pass.is_none()
                    && self
                        .dynamic_gi
                        .as_ref()
                        .is_some_and(crate::dynamic_gi::DynamicGiPass::has_draws)
            }
            #[cfg(not(feature = "dynamic-gi"))]
            {
                false
            }
        };
        let has_restir_di = self.offscreen.pass.is_none()
            && self
                .restir_di
                .as_ref()
                .is_some_and(crate::restir_di::RestirDiPass::has_draws);
        let has_caustics = {
            #[cfg(feature = "water")]
            {
                self.offscreen.pass.is_none()
                    && self
                        .spectral_caustics
                        .as_ref()
                        .is_some_and(crate::caustics::SpectralCausticsPass::has_draws)
            }
            #[cfg(not(feature = "water"))]
            {
                false
            }
        };
        let wboit_active = self.wboit_active_for(scene);
        let has_sdf_shadows = self.has_active_sdf_shadows();
        if self.scene_capture.any()
            || self.decals.has_draws()
            || self.vfx.needs_depth_copy()
            || has_dust_motes
            || has_dynamic_gi
            || has_restir_di
            || has_sdf_shadows
            || has_caustics
            || wboit_active
        {
            {
                let ts = self.pass_timestamps("scene opaque");
                let mut pass = if prepass_ran {
                    target.begin_after_depth_prepass(encoder, clear, true, true, ts)
                } else {
                    target.begin_clear_pass(encoder, clear, true, true, ts)
                };
                self.draw_opaque_phase_with_prepass(&mut pass, prepass_ran);
            }
            #[cfg(feature = "compute")]
            if has_restir_di {
                self.encode_restir_di(device, queue, encoder, target);
                if self.scene_capture.any()
                    && let Some(restir_di) = &self.restir_di
                {
                    let ts = self.pass_timestamps("restir resolve");
                    let mut pass = target.begin_load_pass(encoder, true, true, ts);
                    restir_di.draw_resolve(&mut pass);
                }
            }
            #[cfg(feature = "water")]
            if has_caustics {
                if let Some(caustics) = &mut self.spectral_caustics {
                    caustics.capture_scene(device, encoder, target);
                }
                let ts = self.pass_timestamps("spectral caustics");
                if let Some(caustics) = &self.spectral_caustics {
                    let mut pass = target.begin_load_pass(encoder, true, true, ts);
                    caustics.draw_composite(&mut pass);
                }
            }
            if self.scene_capture.any()
                && let Some(grab) = &mut self.transmission_grab
            {
                // Water reads the sharp copy alone, and what refracts gets another with the water in it.
                let mips = self.scene_capture.needs_mips() && !water_first;
                let timer = gpu_timings::grab_timer(&self.offscreen, self.gpu_timer.as_ref());
                grab.capture_target_levels(device, queue, encoder, target, mips, timer);
            }
            self.offscreen.water.capture_depth(device, encoder, target);
            self.decals.capture_depth(device, encoder, target);
            if let Some(sdf) = &mut self.sdf_shadows {
                sdf.capture_depth(device, encoder, target);
            }
            self.vfx.capture_depth(device, encoder, target);
            #[cfg(feature = "dust-motes")]
            if let Some(dust_motes) = &mut self.dust_motes {
                dust_motes.capture_depth(device, encoder, target);
            }
            #[cfg(feature = "dynamic-gi")]
            if self.offscreen.pass.is_none()
                && let Some(dynamic_gi) = &mut self.dynamic_gi
            {
                dynamic_gi.capture_scene(device, encoder, target);
                dynamic_gi.encode_gather_and_filter(device, encoder);
            }
            if water_first {
                let ts = self.pass_timestamps("scene water");
                let mut pass = target.begin_load_pass(encoder, true, true, ts);
                self.draw_over_opaque(&mut pass);
                self.offscreen.water.draw(&mut pass);
                drop(pass);
                if let Some(grab) = &mut self.transmission_grab {
                    let mips = self.scene_capture.needs_mips();
                    let timer = gpu_timings::grab_timer(&self.offscreen, self.gpu_timer.as_ref());
                    grab.capture_target_levels(device, queue, encoder, target, mips, timer);
                }
            }
            if wboit_active {
                if self.has_pre_wboit_transparent_work(water_first) {
                    let ts = self.pass_timestamps("scene transmissive");
                    let mut pass = target.begin_load_pass(encoder, true, true, ts);
                    self.draw_pre_wboit_phase(&mut pass, water_first);
                }
                self.encode_wboit_accum_pass(device, encoder, target);
                let ts = self.pass_timestamps("scene transparent");
                let mut pass = target.begin_load_pass(encoder, false, keep_depth, ts);
                self.draw_wboit_resolve_and_remainder(&mut pass, target.has_depth());
                #[cfg(feature = "dynamic-gi")]
                if self.offscreen.pass.is_none()
                    && let Some(dynamic_gi) = &self.dynamic_gi
                {
                    dynamic_gi.draw_debug_probes(&mut pass);
                }
                custom_draws(self, &mut pass);
            } else {
                let ts = self.pass_timestamps("scene transparent");
                let mut pass = target.begin_load_pass(encoder, false, keep_depth, ts);
                if water_first {
                    self.draw_over_water(&mut pass);
                } else {
                    self.draw_over_opaque(&mut pass);
                    self.draw_transmissive_and_transparent_phase(&mut pass);
                }
                #[cfg(feature = "dynamic-gi")]
                if self.offscreen.pass.is_none()
                    && let Some(dynamic_gi) = &self.dynamic_gi
                {
                    dynamic_gi.draw_debug_probes(&mut pass);
                }
                custom_draws(self, &mut pass);
            }
        } else {
            let ts = self.pass_timestamps("scene");
            let mut pass = if prepass_ran {
                target.begin_after_depth_prepass(encoder, clear, false, keep_depth, ts)
            } else {
                target.begin_clear_pass(encoder, clear, false, keep_depth, ts)
            };
            self.draw_opaque_phase_with_prepass(&mut pass, prepass_ran);
            self.draw_transmissive_and_transparent_phase(&mut pass);
            custom_draws(self, &mut pass);
        }
        self.stats.cpu.encode_us = t_encode.elapsed_us();
    }

    /// Prepares `scene` and records a complete shadow + render pass into `target` (clearing to
    /// `scene.background`), returning the finished command buffer.
    pub fn encode(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene,
        camera: &Camera,
        target: &OffscreenTarget,
    ) -> wgpu::CommandBuffer {
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("relic-scene-renderer"),
        });
        self.encode_into(device, queue, &mut encoder, scene, camera, target);
        encoder.finish()
    }

    /// One-call Three.js-style render: prepares `scene`, draws into `target` (with MSAA resolve),
    /// and submits to `queue`.
    pub fn render(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene,
        camera: &Camera,
        target: &OffscreenTarget,
    ) {
        let cmd = self.encode(device, queue, scene, camera, target);
        queue.submit([cmd]);
    }
}

mod atmosphere;
mod batch_arena;
mod bindless_gpu_cull;
#[cfg(feature = "compute")]
mod bindless_gpu_cull_encode;
mod bindless_opaque;
mod bundles;
mod cache_ops;
#[cfg(feature = "water")]
mod caustics;
mod color_hook;
mod cull;
mod decals;
mod deformable;
mod draw;
mod draw_lists;
#[cfg(feature = "dynamic-gi")]
mod dynamic_gi;
mod edge_cache;
mod floating_origin;
pub(crate) mod geo_key;
mod gpu_cull;
mod gpu_cull_batches;
#[cfg(all(feature = "compute", feature = "xr"))]
mod gpu_cull_stereo;
mod gpu_timings;
mod instanced;
mod instanced_lod;
mod lighting;
mod lod;
mod material_cache;
#[cfg(feature = "meshlets")]
mod meshlets;
mod motion;
mod offscreen;
mod opaque;
mod opaque_reuse;
mod pipeline_key;
mod postfx;
mod prepare_draws;
mod prepare_upload;
mod prims;
#[cfg(any(feature = "reflector", feature = "water"))]
mod reflector_cache;
mod restir_di;
mod scratch;
mod sdf_shadows;
mod shadow_cache;
mod shadow_casters;
#[cfg(feature = "skinned")]
mod skin_cache;
mod stats;
#[cfg(feature = "xr")]
mod stereo;
#[cfg(feature = "xr")]
mod stereo_multiview;
mod taa_signature;
mod texture_cache;
#[cfg(feature = "vat")]
mod vat_encode;
mod vfx;
mod viewport;
#[cfg(feature = "virtual-shadows")]
mod virtual_shadows;
mod warm;
mod warm_hook;
mod warm_pipelines;
mod water;
mod wboit_impostor;
mod wireframe;

pub use opaque::{GpuOcclusionConfig, GpuOcclusionStats};
pub use stats::{CpuFrameTimings, RenderStats};
pub use texture_cache::{KeptTextures, TextureBudget};
pub use viewport::{EmbeddedViewport, ViewportPool};
pub use warm::{WarmBudget, WarmProgress};

#[cfg(test)]
mod tests {
    use glam::Vec3;
    use relic_core::Geometry;

    use super::*;
    use crate::PostProcessConfig;

    #[test]
    fn geo_keys_share_equal_parametric_geometry_and_separate_custom_and_morphed_meshes() {
        use relic_core::{CylinderGeometry, TorusGeometry, box_mesh};

        assert_eq!(
            GeoKey::of(&TorusGeometry::new(1.0, 0.3, 16, 48)),
            GeoKey::of(&TorusGeometry::new(1.0, 0.3, 16, 48))
        );
        assert_ne!(
            GeoKey::of(&TorusGeometry::new(1.0, 0.3, 16, 48)),
            GeoKey::of(&TorusGeometry::new(1.0, 0.31, 16, 48))
        );
        assert_ne!(
            GeoKey::of(&CylinderGeometry::uniform(0.5, 1.0, 24)),
            GeoKey::of(&CylinderGeometry::open(0.5, 0.5, 1.0, 24))
        );
        let a = Geometry::custom(box_mesh(Vec3::ONE));
        let b = Geometry::custom(box_mesh(Vec3::ONE));
        assert_eq!(GeoKey::of(&a), GeoKey::of(&a.clone()));
        assert_ne!(GeoKey::of(&a), GeoKey::of(&b));
        let mut scene_test = Scene::new();
        let n1 = scene_test.add_group("m1", relic_core::Transform::IDENTITY);
        let n2 = scene_test.add_group("m2", relic_core::Transform::IDENTITY);
        assert_ne!(
            GeoKey::Morphed(scene_test.id(), n1),
            GeoKey::Morphed(scene_test.id(), n2)
        );
        assert!(GeoKey::of(&Geometry::Box(Vec3::ONE)).is_persistent());
        assert!(!GeoKey::of(&a).is_persistent());
        assert!(!GeoKey::Morphed(scene_test.id(), n1).is_persistent());
    }

    #[test]
    fn evicted_meshes_free_their_gpu_memory_without_waiting_for_the_last_handle() {
        use crate::GpuContext;
        use relic_core::{Mesh, PerspectiveCamera, ShaderMaterial, StandardMaterial, box_mesh};

        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let camera =
            *PerspectiveCamera::new(0.8, 1.0, 0.1, 50.0).look_at(Vec3::Z * 5.0, Vec3::ZERO);
        let mut left = Scene::new();
        left.add_mesh(Mesh::new(
            Geometry::custom(box_mesh(Vec3::ONE)),
            StandardMaterial::gold(),
        ));
        left.add_mesh(Mesh::from_shader(
            Geometry::custom(box_mesh(Vec3::ONE)),
            ShaderMaterial::from_fragment(
                "@fragment fn fs_main(in: VertOut) -> @location(0) vec4<f32> { return vec4<f32>(in.uv, 0.5, 1.0); }",
            ),
        ));
        let target = OffscreenTarget::new(&gpu.device, 32, 32, TargetFormats::default());
        let mut renderer = Renderer::new(&gpu.device, target.formats());
        // Often enough that the opaque draws are replayed from a render bundle.
        for _ in 0..3 {
            renderer.render(&gpu.device, &gpu.queue, &left, &camera, &target);
        }
        assert!(renderer.stats().render_bundle_replays > 0);
        let before = target
            .read_rgba(&gpu.device, &gpu.queue)
            .expect("the picture");

        let mut handles: Vec<wgpu::Buffer> = renderer
            .batches
            .iter()
            .filter(|(key, _)| !key.is_persistent())
            .flat_map(|(_, batch)| batch.pass.buffers().cloned().collect::<Vec<_>>())
            .collect();
        let lit = handles.len();
        assert!(lit >= 3, "vertices, indices and instances");
        let shaders = renderer.shader_pass.as_ref().expect("the shader pass");
        handles.extend(shaders.mesh_buffers().cloned());
        assert_eq!(handles.len(), lit + 2, "vertices and indices");
        // Whether the GPU still takes work that names the buffer.
        let is_alive = |buffer: &wgpu::Buffer| {
            let scope = gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            encoder.transition_resources(
                std::iter::once(wgpu::BufferTransition {
                    buffer,
                    state: wgpu::BufferUses::empty(),
                }),
                std::iter::empty(),
            );
            gpu.queue.submit([encoder.finish()]);
            pollster::block_on(scope.pop()).is_none()
        };
        assert!(handles.iter().all(is_alive));

        let elsewhere = Scene::new();
        for _ in 0..EVICT_AFTER_FRAMES + 2 {
            renderer.render(&gpu.device, &gpu.queue, &elsewhere, &camera, &target);
        }
        assert!(!handles.iter().any(is_alive));

        let scope = gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);
        renderer.render(&gpu.device, &gpu.queue, &left, &camera, &target);
        let error = pollster::block_on(scope.pop());
        assert!(error.is_none(), "a bundle drew freed buffers: {error:?}");
        let after = target
            .read_rgba(&gpu.device, &gpu.queue)
            .expect("the picture");
        assert!(before == after, "a scene comes back as it was");
    }

    #[test]
    fn viewport_pool_pre_device_postfx_defaults_and_slot_overrides_work() {
        let mut pool = ViewportPool::new();
        assert_eq!(pool.slot_count(), 0);
        assert_eq!(
            pool.default_post_processing(),
            Some(&PostProcessConfig::default())
        );
        assert_eq!(
            pool.slot_post_processing(1),
            Some(PostProcessConfig::default())
        );
        assert_eq!(pool.slot_stats(1), None);
        assert_eq!(pool.total_stats(), RenderStats::default());

        // Disable post-processing on minimap slot 2 while customizing hero slot 1.
        let custom = PostProcessConfig::new()
            .with_exposure(1.35)
            .with_fxaa(false);
        pool.set_slot_post_processing(1, Some(custom));
        pool.set_slot_post_processing(2, None);
        assert_eq!(pool.slot_post_processing(1), Some(custom));
        assert_eq!(pool.slot_post_processing(2), None);

        // Clearing slot 2's override restores inheritance from default_post_processing.
        pool.clear_slot_post_processing_override(2);
        assert_eq!(
            pool.slot_post_processing(2),
            Some(PostProcessConfig::default())
        );

        pool.set_default_post_processing(None);
        assert_eq!(pool.slot_post_processing(2), None);
        assert_eq!(pool.slot_post_processing(1), Some(custom));
    }

    #[test]
    fn static_meshes_sharing_mesh_data_and_material_auto_instance_into_one_draw_call() {
        use relic_core::{
            DirectionalLight, Mesh, PerspectiveCamera, StandardMaterial, box_mesh, sphere_mesh,
        };

        let Ok(gpu) = crate::GpuContext::headless() else {
            return;
        };
        let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());
        let camera = PerspectiveCamera::new(0.85, 16.0 / 9.0, 0.1, 200.0)
            .look_at(Vec3::new(0.0, 4.0, 28.0), Vec3::ZERO)
            .into_camera();

        // 24 separate Mesh nodes at distinct depths sharing one Arc<MeshData> + StandardMaterial.
        let shared_box = Arc::new(box_mesh(Vec3::splat(0.75)));
        let material = StandardMaterial::dielectric_hex(0xb0b8c8, 0.45);
        let mut scene = Scene::new().with_directional_light(
            DirectionalLight::new(Vec3::new(-0.4, 0.8, 0.3), 1.5).with_cast_shadow(false),
        );
        for i in 0..24_u32 {
            let x = (i % 6) as f32 * 2.2 - 5.5;
            let z = (i / 6) as f32 * 4.5 - 6.75;
            scene.add_mesh(
                Mesh::new(Geometry::Custom(Arc::clone(&shared_box)), material)
                    .with_xyz(x, 0.5, z)
                    .with_cast_shadow(false),
            );
        }

        renderer.prepare(&gpu.device, &gpu.queue, &scene, &camera);
        let stats = renderer.stats();
        assert_eq!(stats.instances, 24);
        assert_eq!(
            stats.draw_calls, 1,
            "24 separate Mesh nodes sharing MeshData + StandardMaterial must collapse into 1 draw call"
        );

        // Interleave a second distinct MeshData at overlapping depths with the same material:
        // each shared geometry must still collapse into 1 draw call (2 total).
        let shared_sphere = Arc::new(sphere_mesh(0.45, 12, 16));
        for i in 0..12_u32 {
            let x = (i % 4) as f32 * 2.5 - 3.75;
            let z = (i / 4) as f32 * 5.0 - 5.0;
            scene.add_mesh(
                Mesh::new(Geometry::Custom(Arc::clone(&shared_sphere)), material)
                    .with_xyz(x, 1.8, z)
                    .with_cast_shadow(false),
            );
        }
        renderer.prepare(&gpu.device, &gpu.queue, &scene, &camera);
        let stats = renderer.stats();
        assert_eq!(stats.instances, 36);
        assert_eq!(
            stats.draw_calls, 2,
            "two interleaved shared MeshData groups must collapse into 2 draw calls"
        );
    }
}
