//! High-level Three.js-style [`Renderer`] driving a complete Tier-1 & Tier-2 pipeline from a
//! [`relic_core::Scene`]: camera & shadow-slot view-frustum culling, discrete distance
//! [`relic_core::Lod`] selection, hardware-instanced PBR meshes for every [`Geometry`], cached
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

use std::collections::HashMap;
use std::hash::BuildHasherDefault;
use std::ops::Range;
use std::sync::{Arc, OnceLock};

use glam::{Mat4, Vec2, Vec3};
#[cfg(feature = "skinned")]
use relic_core::Vertex;
use relic_core::{
    BlendMode, Camera, Frustum, Geometry, MeshData, MeshEntry, NodeId, RibbonCurve, Scene,
};

use crate::context::{CameraBinding, SceneUniforms, TargetFormats};
use crate::ibl::{IblCache, SkyboxPass, TransmissionGrabChain};
use crate::line::{LineBlend, LinePass, LineVertex};
#[cfg(feature = "skinned")]
use crate::mesh::GpuBlendMode;
use crate::mesh::{
    InstanceData, InstancedMeshPass, MeshPipelineKey, MeshShadingProfile, SharedLitScene,
    SharedMeshPipelines,
};
use crate::points::{PointInstance, PointsPass};
use crate::post::LightShaftLights;
use crate::ribbon::{RibbonPass, RibbonVertex, push_polyline_ribbon, push_ribbon};
use crate::shader_pass::{RelicScene, ShaderDrawCall, ShaderPass};
use crate::shadow::{MAX_SHADOW_MAPS, ShadowAtlas, ShadowPass, ShadowQuality};
#[cfg(feature = "skinned")]
use crate::skinned::{SkinnedDrawCall, SkinnedMeshPass};
use crate::sprite::{SpriteInstance, SpritePass};
use crate::target::OffscreenTarget;
use crate::texture::GpuTexture2D;
#[cfg(feature = "vat")]
use crate::vat::VatMeshPass;
use atmosphere::{ActiveBackdrop, AtmosphereState, BackdropView, prepare_backdrop_and_ibl};
use edge_cache::EdgeCache;
use geo_key::{GeoKey, base_mesh, base_scale};
use material_cache::MatTexKey;
use pipeline_key::{
    is_solid_opaque, line_blend, mesh_pipeline_key, mesh_shading_profile, pipeline_bucket,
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
use vat_encode::{DecodedVideoVatCache, VatDraw, VatFrameState, push_outline_vat_draw};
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
type FastHashMap<K, V> = HashMap<K, V, BuildHasherDefault<shadow_cache::DeterministicHasher>>;

/// Resolved GPU texture `content_id`s for custom `ShaderMaterial` slots (`tex0..tex3`).
type ShaderTexKey = [Option<u64>; 4];

const NO_SHADER_TEXTURES: ShaderTexKey = [None; 4];

/// One cached instanced geometry batch.
#[derive(Debug)]
pub(crate) struct GeoBatch {
    pub(crate) pass: InstancedMeshPass,
    /// Geometry identity backing `pass`; prevents stale reuse across scenes that share a `NodeId`.
    pub(crate) geo_key: GeoKey,
    mesh: Arc<MeshData>,
    instances: Vec<InstanceData>,
    /// Bevel highlight applied to this batch (box batches only).
    bevel: bool,
    /// Position of this batch in [`Renderer::batch_order`] during the current view (`usize::MAX`
    /// while untouched).
    order: usize,
    /// Whether this batch binds [`Renderer::shared_lit_scene`] at `@group(0)` instead of its own
    /// uniform buffer.
    uses_shared_scene_bg: bool,
    last_used: u64,
}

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
    key: GeoKey,
    range: Range<u32>,
    pipeline: MeshPipelineKey,
    profile: MeshShadingProfile,
    pipeline_bucket: u16,
    tex: MatTexKey,
    tbdr_tier: opaque::OpaqueTbdrTier,
    coarse_depth_bucket: u8,
    depth_bucket: u16,
    solid: bool,
    world_aabb: Option<relic_core::Aabb>,
    gpu_indirect: opaque::GpuIndirectKind,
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
    key: GeoKey,
    range: Range<u32>,
    cutout: Option<(MatTexKey, bool)>,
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
/// skeletal rigs, custom shaders, sprites, lines, point clouds, and [`RibbonCurve`]s,
/// automatically batching meshes of equal geometry into hardware-instanced [`InstancedMeshPass`]
/// draws, rendering shadow maps for up to [`MAX_SHADOW_MAPS`] shadow-casting lights, sorting
/// translucent surfaces back-to-front, and recording exact [`RenderStats`].
#[derive(Debug)]
pub struct Renderer {
    device: wgpu::Device,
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
    direct_exposure: f32,
    direct_exposure_configured: bool,
    water_scene_capture: bool,
    box_capacity: usize,
    sphere_capacity: usize,
    ribbon_vertex_capacity: usize,
    camera_binding: CameraBinding,
    depth_camera_bg: wgpu::BindGroup,
    mesh_shared: Arc<SharedMeshPipelines>,
    shared_lit_scene: SharedLitScene,
    batches: FastHashMap<GeoKey, GeoBatch>,
    batch_order: Vec<GeoKey>,
    scratch: PrepareScratch,
    instanced: instanced::InstancedCache,
    morphed_meshes: FastHashMap<(u64, NodeId), Cached<CachedMorphedMesh>>,
    #[cfg(feature = "skinned")]
    skinned_meshes: SkinCache,
    #[cfg(feature = "skinned")]
    morph_scratch: Vec<Vertex>,
    textures: TextureCache,
    material_bgs: FastHashMap<MatTexKey, Cached<wgpu::BindGroup>>,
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
    opaque_draws: Vec<MeshDraw>,
    solid_opaque_count: usize,
    coverage_opaque_end: usize,
    opaque_bundle: bundles::OpaqueBundleCache,
    opaque_shader_count: usize,
    transmissive_draws: Vec<TransmissiveDraw>,
    sorted_draws: Vec<SortedDraw>,
    outline_mesh_draws: Vec<(GeoKey, Range<u32>)>,
    #[cfg(feature = "skinned")]
    outline_skinned_draws: Vec<Range<usize>>,
    opaque_line_draws: Vec<LineDraw>,
    transparent_line_draws: Vec<LineDraw>,
    #[cfg(feature = "wide-lines")]
    wide_lines: crate::wide_lines::WideLinesState,
    #[cfg(feature = "terrain-clipmaps")]
    terrain: Option<crate::terrain::TerrainPass>,
    #[cfg(feature = "grass-blades")]
    grass: Option<crate::grass::GrassPass>,
    #[cfg(feature = "dust-motes")]
    dust_motes: Option<crate::dust_motes::DustMotesPass>,
    points_draws: Vec<PrimDraw>,
    line_verts: Vec<LineVertex>,
    sprite_instances: Vec<SpriteInstance>,
    point_instances: Vec<PointInstance>,
    ribbon_verts: Vec<RibbonVertex>,
    offscreen: offscreen::OffscreenViews,
    motion: motion::MotionHistory,
    gpu_cull: gpu_cull::RendererGpuCull,
    gpu_timer: Option<crate::timing::GpuTimer>,
    gpu_timing_detail: crate::timing::GpuTimingDetail,
    staging_belt: wgpu::util::StagingBelt,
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
        let camera_binding = CameraBinding::new(device);
        let mesh_shared = Arc::new(SharedMeshPipelines::new(device, formats));
        let depth_camera_bg = mesh_shared
            .resources()
            .create_depth_bind_group(&camera_binding.buffer);
        Self {
            device: device.clone(),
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
            direct_exposure: 1.0,
            direct_exposure_configured: false,
            water_scene_capture: true,
            box_capacity,
            sphere_capacity,
            ribbon_vertex_capacity,
            camera_binding,
            depth_camera_bg,
            mesh_shared,
            shared_lit_scene: SharedLitScene::default(),
            batches: FastHashMap::default(),
            batch_order: Vec::new(),
            scratch: PrepareScratch::default(),
            instanced: instanced::InstancedCache::default(),
            morphed_meshes: FastHashMap::default(),
            #[cfg(feature = "skinned")]
            skinned_meshes: SkinCache::default(),
            #[cfg(feature = "skinned")]
            morph_scratch: Vec::new(),
            textures: TextureCache::default(),
            material_bgs: FastHashMap::default(),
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
            opaque_draws: Vec::new(),
            solid_opaque_count: 0,
            coverage_opaque_end: 0,
            opaque_bundle: bundles::OpaqueBundleCache::default(),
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
            #[cfg(feature = "grass-blades")]
            grass: None,
            #[cfg(feature = "dust-motes")]
            dust_motes: None,
            points_draws: Vec::new(),
            line_verts: Vec::new(),
            sprite_instances: Vec::new(),
            point_instances: Vec::new(),
            ribbon_verts: Vec::with_capacity(1024),
            offscreen: offscreen::OffscreenViews::default(),
            motion: motion::MotionHistory::default(),
            gpu_cull: gpu_cull::RendererGpuCull::new(device),
            gpu_timer: None,
            gpu_timing_detail: crate::timing::GpuTimingDetail::Coarse,
            staging_belt: wgpu::util::StagingBelt::new(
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
        }
    }

    /// Current [`wgpu::util::StagingBelt`] chunk size in bytes used for batched per-frame dynamic
    /// buffer uploads.
    #[inline]
    pub fn staging_belt_chunk_size(&self) -> wgpu::BufferAddress {
        self.staging_belt_chunk_size
    }

    /// Sets the [`wgpu::util::StagingBelt`] chunk size in bytes for future dynamic buffer uploads
    /// (clamped to at least 64 KiB and aligned to [`wgpu::COPY_BUFFER_ALIGNMENT`]).
    pub fn set_staging_belt_chunk_size(&mut self, chunk_size: wgpu::BufferAddress) {
        let sanitized = crate::upload::sanitize_chunk_size(chunk_size);
        if sanitized != self.staging_belt_chunk_size {
            self.staging_belt_chunk_size = sanitized;
            self.staging_belt = wgpu::util::StagingBelt::new(self.device.clone(), sanitized);
        }
    }

    /// Recalls any finished staging-belt chunks back to the ring buffer.
    ///
    /// [`Self::encode_into`], [`Self::encode_with_composer`], [`Self::render`], and
    /// [`Self::render_with_composer`] schedule automatic recall on submission via
    /// `StagingBelt::finish_and_recall_on_submit`, so calling this explicitly is optional and
    /// harmless.
    pub fn recall_staging_belt(&mut self) {
        self.staging_belt.recall();
    }

    /// Target formats this renderer is currently compiled for.
    pub fn formats(&self) -> TargetFormats {
        self.formats
    }

    /// Controls whether PBR fragment shaders emit raw linear HDR radiance (`true`) for
    /// [`crate::EffectComposer`] post-processing instead of built-in LDR highlight rolloff (`false`).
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
        if self.formats == formats && self.multiview_mask == multiview_mask {
            return;
        }
        self.formats = formats;
        self.multiview_mask = multiview_mask;
        self.formats_generation = self.formats_generation.wrapping_add(1);
        self.opaque_bundle.invalidate();
        self.offscreen.release(&mut self.textures);
        self.mesh_shared = Arc::new(SharedMeshPipelines::with_resources_multiview(
            Arc::clone(self.mesh_shared.resources()),
            formats,
            multiview_mask,
        ));
        for batch in self.batches.values_mut() {
            batch.pass.set_shared(Arc::clone(&self.mesh_shared));
        }
        if let Some(skybox) = &mut self.skybox {
            skybox.ensure_formats_with_multiview(device, formats, multiview_mask);
        }
        self.atmosphere
            .ensure_formats(device, formats, multiview_mask);
        #[cfg(feature = "skinned")]
        if let Some(skinned_pass) = &mut self.skinned_pass {
            skinned_pass.ensure_formats_with_multiview(formats, multiview_mask);
        }
        #[cfg(feature = "vat")]
        {
            self.vat_pass = None;
        }
        if let Some(shader_pass) = &mut self.shader_pass {
            shader_pass.ensure_formats_with_multiview(formats, multiview_mask);
        }
        if self.sprites.take().is_some() {
            self.sprite_bgs.clear();
        }
        self.lines = None;
        #[cfg(feature = "wide-lines")]
        self.wide_lines.reset_pass();
        #[cfg(feature = "terrain-clipmaps")]
        if let Some(terrain) = &mut self.terrain {
            terrain.ensure_formats(device, formats);
        }
        #[cfg(feature = "grass-blades")]
        if let Some(grass) = &mut self.grass {
            grass.ensure_formats(device, formats);
        }
        #[cfg(feature = "dust-motes")]
        if let Some(dust_motes) = &mut self.dust_motes {
            dust_motes.ensure_formats(device, formats);
        }
        if self.points.take().is_some() {
            self.points_bgs.clear();
        }
        self.ribbons = None;
        self.decals.ensure_formats(device, formats);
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
        self.render_offscreen_views(device, queue, None, scene, camera);
        self.prepare_for(device, queue, None, scene, camera, None);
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
        let right_camera = eye_mode.right_camera();
        let gpu_cull_mode = eye_mode.gpu_cull_secondary_camera();
        self.last_scene_id = scene.id();
        // Offscreen views are drawn within the frame of the main view that follows them; a stereo
        // pair shares one frame number across both eyes.
        if !is_secondary_eye {
            self.frame += u64::from(self.offscreen.pass.is_none());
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
        {
            let mut uploader = crate::upload::BufferUploader::new(
                &mut self.staging_belt,
                encoder.as_deref_mut(),
                queue,
            );
            self.camera_binding
                .write_with(&mut uploader, &SceneUniforms::new(camera, bg, scene.time));
        }

        let saved_shadow_count = self.shadow_count;
        self.reset_frame_state();
        if is_secondary_eye {
            self.shadow_count = saved_shadow_count;
        }
        if gpu_cull_mode.is_some() {
            self.begin_gpu_cull_view(target_size);
        }
        let t_cull = stats::FrameClock::start();

        let worlds = scene.graph().world_matrices_slice();
        let world_of = |node: NodeId| worlds.get(node.index()).copied().unwrap_or(Mat4::IDENTITY);
        let eye = camera.eye;
        let forward = camera.forward();
        let view_depth = |p: Vec3| (p - eye).dot(forward);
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

        // 1a. Meshes: PBR batches (with optional morph deformation), custom shaders, and wireframes.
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

        // 1b. Distance / screen-space coverage LOD entries (with optional IGN dithered cross-fade).
        self.collect_lods(
            (device, queue),
            (scene, camera, &camera_frustum),
            collect_shadow_casters,
            (&mut caster_bounds, &mut plane_bounds),
            &mut scratch,
        );

        // 1c. GPU-skinned meshes (with bind-space morph target caching and shadow casting).
        #[cfg(feature = "skinned")]
        self.collect_skinned_meshes(
            device,
            queue,
            scene,
            worlds,
            &camera_frustum,
            eye,
            forward,
            mirror_pass,
            collect_shadow_casters,
            max_draw_distance,
            is_node_outlined,
            frame,
            &mut scratch,
            &mut caster_bounds,
        );

        // 1d. Zero-compute hardware-instanced bicubic VatMesh surfaces.
        #[cfg(feature = "vat")]
        self.collect_vat_meshes(
            device,
            queue,
            scene,
            worlds,
            &camera_frustum,
            eye,
            forward,
            collect_shadow_casters,
            is_node_outlined,
            frame,
            &mut scratch.opaque_vat,
            &mut scratch.offscreen_vat_casters,
            &mut scratch.transmissive,
            &mut scratch.sorted,
            &mut caster_bounds,
        );

        // 2. Sprites join the sorted transparent phase (with conservative sphere frustum culling).
        for entry in scene.sprites() {
            if !scene.graph().world_visible(entry.node) {
                continue;
            }
            let world = world_of(entry.node);
            let (scale, _, pos) = world.to_scale_rotation_translation();
            let size = entry.size * Vec2::new(scale.x.abs(), scale.y.abs());
            let bound_radius = 0.5 * size.length();
            if entry.frustum_culled && !camera_frustum.intersects_sphere(pos, bound_radius) {
                self.stats.culled_meshes += 1;
                continue;
            }
            let instance = SpriteInstance::new(pos, size, entry.color)
                .with_rotation(entry.rotation_2d)
                .with_cylindrical(entry.cylindrical)
                .with_uv_rect(entry.uv_rect);
            let tex = self
                .textures
                .resolve(device, queue, scene, entry.texture, frame);
            if let Some(key) = tex {
                self.ensure_prim_bind_group(device, key, true, frame);
            }
            let additive = entry.blend_mode == BlendMode::Additive;
            scratch.sorted.push(SortedItem {
                depth: view_depth(pos),
                order: scratch.sorted.len(),
                kind: SortedKind::Sprite(
                    instance,
                    tex,
                    [additive, entry.depth_write, entry.probe_light],
                ),
            });
        }

        // 3. Line segments.
        for entry in scene.lines() {
            if !scene.graph().world_visible(entry.node) {
                continue;
            }
            let world = world_of(entry.node);
            #[cfg(feature = "wide-lines")]
            if entry.width > 0.0 {
                self.wide_lines
                    .push_entry(world, entry, line_blend(entry.blend_mode));
                continue;
            }
            let start = self.line_verts.len() as u32;
            self.line_verts.extend(
                entry
                    .vertices
                    .iter()
                    .map(|v| LineVertex::new(world.transform_point3(v.pos), v.color)),
            );
            let end = self.line_verts.len() as u32;
            Self::push_line_draw(
                &mut self.opaque_line_draws,
                &mut self.transparent_line_draws,
                start..end,
                line_blend(entry.blend_mode),
                entry.depth_write,
            );
        }

        // 4. Point clouds.
        for entry in scene.points() {
            if !scene.graph().world_visible(entry.node) {
                continue;
            }
            let world = world_of(entry.node);
            let scale = world.to_scale_rotation_translation().0.abs().max_element();
            let mat = entry.material;
            let start = self.point_instances.len() as u32;
            for (i, p) in entry.positions.iter().enumerate() {
                let size_mul = entry.sizes.get(i).copied().unwrap_or(1.0);
                let c = entry.colors.get(i).copied().unwrap_or([1.0; 4]);
                let color = [
                    mat.color[0] * c[0],
                    mat.color[1] * c[1],
                    mat.color[2] * c[2],
                    mat.opacity * c[3],
                ];
                let pos = world.transform_point3(*p);
                self.point_instances.push(if mat.size_attenuation {
                    PointInstance::world(pos, mat.size * size_mul * scale, color)
                } else {
                    PointInstance::screen_px(pos, mat.size * size_mul, color)
                });
            }
            let end = self.point_instances.len() as u32;
            if start == end {
                continue;
            }
            let tex = self
                .textures
                .resolve(device, queue, scene, mat.texture, frame);
            if let Some(key) = tex {
                self.ensure_prim_bind_group(device, key, false, frame);
            }
            let draw = PrimDraw {
                range: start..end,
                tex,
                additive: mat.blend_mode == BlendMode::Additive,
                depth_write: mat.depth_write,
                probe_lit: mat.probe_light,
            };
            match self.points_draws.last_mut() {
                Some(last)
                    if last.range.end == start
                        && last.tex == draw.tex
                        && last.additive == draw.additive
                        && last.depth_write == draw.depth_write
                        && last.probe_lit == draw.probe_lit =>
                {
                    last.range.end = end;
                }
                _ => self.points_draws.push(draw),
            }
        }

        // 4b. Instanced meshes: instances stay uploaded, only what the camera sees is drawn.
        let use_gpu_cull = gpu_cull_mode.is_some() && self.use_gpu_cull_for_view(target_size);
        self.collect_instanced(
            (device, queue),
            (scene, camera, &camera_frustum),
            use_gpu_cull,
            (&mut caster_bounds, &mut plane_bounds),
            (&mut scratch.sorted, &mut scratch.transmissive),
        );

        // 5. Assign contiguous auto-instanced batch ranges and sort/partition `opaque_draws`
        //    strictly by TBDR tier (`Solid` -> `AlphaToCoverage` -> `AlphaMaskDiscard`) and coarse
        //    front-to-back depth buckets (`renderer/opaque.rs`).
        self.assign_and_sort_opaque_draws(&mut scratch);
        #[cfg(feature = "vat")]
        self.assign_opaque_vat_draws(&mut scratch.opaque_vat, &mut scratch.assigned_vat_casters);

        // 6a. Back-to-front screen-space refractive transmission sub-phase (Pass 2, before translucent).
        scratch
            .transmissive
            .sort_by(|a, b| b.depth.total_cmp(&a.depth).then(a.order.cmp(&b.order)));
        self.opaque_shader_count = scratch.shader_items.len();
        #[cfg(feature = "skinned")]
        {
            self.opaque_skinned_count = scratch.skinned_items.len();
            for (idx, item) in scratch.skinned_items.iter().enumerate() {
                if item.outlined {
                    Self::push_outline_skinned_draw(&mut self.outline_skinned_draws, idx);
                }
            }
        }

        let mut transmissive_needs_mips = false;
        for item in scratch.transmissive.drain(..) {
            transmissive_needs_mips |= item.needs_mips;
            match item.kind {
                TransmissiveKind::Batch(draw) => {
                    self.transmissive_draws.push(TransmissiveDraw::Mesh(draw));
                }
                TransmissiveKind::Mesh(mesh) => {
                    let Some(batch) = self.batches.get_mut(&mesh.key) else {
                        continue;
                    };
                    let start = batch.instances.len() as u32;
                    batch.instances.push(mesh.instance);
                    if mesh.outlined {
                        Self::push_outline_mesh_draw(&mut self.outline_mesh_draws, mesh.key, start);
                    }
                    let draw = MeshDraw {
                        key: mesh.key,
                        range: start..start + 1,
                        pipeline: mesh.pipeline,
                        profile: mesh.profile,
                        pipeline_bucket: mesh.pipeline_bucket,
                        tex: mesh.tex,
                        tbdr_tier: opaque::OpaqueTbdrTier::AlphaMaskDiscard,
                        coarse_depth_bucket: opaque::coarse_opaque_depth_bucket(mesh.depth_bucket),
                        depth_bucket: mesh.depth_bucket,
                        solid: false,
                        world_aabb: None,
                        gpu_indirect: opaque::GpuIndirectKind::Direct,
                    };
                    match self.transmissive_draws.last_mut() {
                        Some(TransmissiveDraw::Mesh(last))
                            if !last.is_gpu_indirect()
                                && last.key == draw.key
                                && last.pipeline == draw.pipeline
                                && last.profile == draw.profile
                                && last.tex == draw.tex
                                && last.range.end == start =>
                        {
                            last.range.end = start + 1;
                        }
                        _ => self.transmissive_draws.push(TransmissiveDraw::Mesh(draw)),
                    }
                }
                #[cfg(feature = "vat")]
                TransmissiveKind::Vat(vat) => {
                    let start = self.vat_state.instances.len() as u32;
                    self.vat_state.instances.push(vat.instance);
                    if vat.outlined {
                        push_outline_vat_draw(
                            &mut self.vat_state.outline_draws,
                            vat.source_slot,
                            vat.carrier,
                            vat.eval_mode,
                            start,
                        );
                    }
                    let draw = VatDraw {
                        source_slot: vat.source_slot,
                        carrier: vat.carrier,
                        range: start..start + 1,
                        pipeline: vat.pipeline,
                        tex: vat.tex,
                        eval_mode: vat.eval_mode,
                    };
                    match self.transmissive_draws.last_mut() {
                        Some(TransmissiveDraw::Vat(last))
                            if last.source_slot == draw.source_slot
                                && last.carrier == draw.carrier
                                && last.pipeline == draw.pipeline
                                && last.tex == draw.tex
                                && last.eval_mode == draw.eval_mode
                                && last.range.end == start =>
                        {
                            last.range.end = start + 1;
                        }
                        _ => self.transmissive_draws.push(TransmissiveDraw::Vat(draw)),
                    }
                }
                #[cfg(feature = "skinned")]
                TransmissiveKind::Skinned(skinned) => {
                    let index = scratch.skinned_items.len();
                    if skinned.outlined {
                        Self::push_outline_skinned_draw(&mut self.outline_skinned_draws, index);
                    }
                    scratch.skinned_items.push(*skinned);
                    match self.transmissive_draws.last_mut() {
                        Some(TransmissiveDraw::Skinned(last)) if last.end == index => {
                            last.end = index + 1;
                        }
                        _ => self
                            .transmissive_draws
                            .push(TransmissiveDraw::Skinned(index..index + 1)),
                    }
                }
            }
        }
        // Water in view shows the opaque scene too. Collected whether or not a mesh transmits.
        let water_captures =
            self.collect_water(device, queue, scene, camera, target_size.is_some());
        self.collect_decals(device, queue, scene, camera, target_size);
        self.scene_capture = SceneCapture::of(
            !self.transmissive_draws.is_empty(),
            transmissive_needs_mips,
            water_captures,
        );

        // 6b. Back-to-front transparent phase (farthest first, stable index tie-break).
        scratch
            .sorted
            .sort_by(|a, b| b.depth.total_cmp(&a.depth).then(a.order.cmp(&b.order)));

        for item in scratch.sorted.drain(..) {
            match item.kind {
                SortedKind::Batch(draw) => self.sorted_draws.push(SortedDraw::Mesh(draw)),
                SortedKind::Mesh(mesh) => {
                    let Some(batch) = self.batches.get_mut(&mesh.key) else {
                        continue;
                    };
                    let start = batch.instances.len() as u32;
                    batch.instances.push(mesh.instance);
                    if mesh.outlined {
                        Self::push_outline_mesh_draw(&mut self.outline_mesh_draws, mesh.key, start);
                    }
                    let draw = MeshDraw {
                        key: mesh.key,
                        range: start..start + 1,
                        pipeline: mesh.pipeline,
                        profile: mesh.profile,
                        pipeline_bucket: mesh.pipeline_bucket,
                        tex: mesh.tex,
                        tbdr_tier: opaque::OpaqueTbdrTier::AlphaMaskDiscard,
                        coarse_depth_bucket: opaque::coarse_opaque_depth_bucket(mesh.depth_bucket),
                        depth_bucket: mesh.depth_bucket,
                        solid: false,
                        world_aabb: None,
                        gpu_indirect: opaque::GpuIndirectKind::Direct,
                    };
                    match self.sorted_draws.last_mut() {
                        Some(SortedDraw::Mesh(last))
                            if !last.is_gpu_indirect()
                                && last.key == draw.key
                                && last.pipeline == draw.pipeline
                                && last.profile == draw.profile
                                && last.tex == draw.tex
                                && last.range.end == start =>
                        {
                            last.range.end = start + 1;
                        }
                        _ => self.sorted_draws.push(SortedDraw::Mesh(draw)),
                    }
                }
                #[cfg(feature = "vat")]
                SortedKind::Vat(vat) => {
                    let start = self.vat_state.instances.len() as u32;
                    self.vat_state.instances.push(vat.instance);
                    if vat.outlined {
                        push_outline_vat_draw(
                            &mut self.vat_state.outline_draws,
                            vat.source_slot,
                            vat.carrier,
                            vat.eval_mode,
                            start,
                        );
                    }
                    let draw = VatDraw {
                        source_slot: vat.source_slot,
                        carrier: vat.carrier,
                        range: start..start + 1,
                        pipeline: vat.pipeline,
                        tex: vat.tex,
                        eval_mode: vat.eval_mode,
                    };
                    match self.sorted_draws.last_mut() {
                        Some(SortedDraw::Vat(last))
                            if last.source_slot == draw.source_slot
                                && last.carrier == draw.carrier
                                && last.pipeline == draw.pipeline
                                && last.tex == draw.tex
                                && last.eval_mode == draw.eval_mode
                                && last.range.end == start =>
                        {
                            last.range.end = start + 1;
                        }
                        _ => self.sorted_draws.push(SortedDraw::Vat(draw)),
                    }
                }
                #[cfg(feature = "skinned")]
                SortedKind::Skinned(skinned) => {
                    let index = scratch.skinned_items.len();
                    if skinned.outlined {
                        Self::push_outline_skinned_draw(&mut self.outline_skinned_draws, index);
                    }
                    scratch.skinned_items.push(*skinned);
                    match self.sorted_draws.last_mut() {
                        Some(SortedDraw::Skinned(last)) if last.end == index => {
                            last.end = index + 1;
                        }
                        _ => self
                            .sorted_draws
                            .push(SortedDraw::Skinned(index..index + 1)),
                    }
                }
                SortedKind::Shader(shader) => {
                    let index = scratch.shader_items.len();
                    scratch.shader_items.push(shader);
                    match self.sorted_draws.last_mut() {
                        Some(SortedDraw::Shader(last)) if last.end == index => {
                            last.end = index + 1;
                        }
                        _ => self.sorted_draws.push(SortedDraw::Shader(index..index + 1)),
                    }
                }
                SortedKind::Sprite(instance, tex, [additive, depth_write, probe_lit]) => {
                    let start = self.sprite_instances.len() as u32;
                    self.sprite_instances.push(instance);
                    let draw = PrimDraw {
                        range: start..start + 1,
                        tex,
                        additive,
                        depth_write,
                        probe_lit,
                    };
                    match self.sorted_draws.last_mut() {
                        Some(SortedDraw::Sprite(last))
                            if last.tex == tex
                                && last.additive == additive
                                && last.depth_write == depth_write
                                && last.probe_lit == probe_lit
                                && last.range.end == start =>
                        {
                            last.range.end = start + 1;
                        }
                        _ => self.sorted_draws.push(SortedDraw::Sprite(draw)),
                    }
                }
            }
        }

        // 7. Lights, shadow slots, and per-slot shadow frustum culling (retaining off-camera casters!).
        let (lighting, lit) = match eye_mode {
            #[cfg(feature = "xr")]
            PrepareEyeMode::StereoSecondary {
                shared_lighting,
                shared_lit,
            } => {
                let lit = self.rebind_shared_lighting_for_right_eye(
                    device,
                    queue,
                    encoder.as_deref_mut(),
                    camera,
                    target_size,
                    shared_lighting,
                    shared_lit,
                );
                (shared_lighting.clone(), lit)
            }
            other => {
                let shadow_cam = other.shadow_camera(camera);
                let fit = caster_bounds.sphere().or_else(|| plane_bounds.sphere());
                let (lighting, shadow_frustums, lit) = self.build_lighting_with_shadow_camera(
                    device,
                    queue,
                    encoder.as_deref_mut(),
                    scene,
                    camera,
                    right_camera,
                    shadow_cam,
                    fit,
                    target_size,
                    std::mem::take(&mut scratch.lights),
                );
                self.populate_shadow_draws_and_cache(
                    device,
                    queue,
                    scene,
                    frame,
                    &shadow_frustums,
                    &mut scratch,
                );
                #[cfg(feature = "xr")]
                if let PrepareEyeMode::StereoPrimary { out_shared, .. } = other {
                    *out_shared = Some((lighting.clone(), lit.clone()));
                }
                (lighting, lit)
            }
        };

        // 8. Uploads (VAT source slots, IBL cubemap bake/fetch, skybox preparation, transmission grab sizing, and mesh batches).
        let cull_us = t_cull.elapsed_us();
        let t_upload = stats::FrameClock::start();
        #[cfg(feature = "vat")]
        self.bind_active_vat_source_slots(device, queue, encoder.as_deref_mut());
        if self.scene_capture.any() {
            let gw = (self.viewport[0].round() as u32).max(1);
            let gh = (self.viewport[1].round() as u32).max(1);
            let want_mips = self.scene_capture.needs_mips();
            let color_fmt = self.formats.color;
            let grab = self.transmission_grab.get_or_insert_with(|| {
                TransmissionGrabChain::new_for_target(device, gw, gh, color_fmt, want_mips)
            });
            grab.ensure_for_target(device, gw, gh, color_fmt, want_mips);
            self.transmission_last_used_frame = frame;
        }
        let formats = self.formats;
        let hdr_output = self.hdr_output;
        if let Some(enc) = encoder.as_deref_mut()
            && let Some(cache) = self.ibl_cache.get_mut()
        {
            cache.encode_init(device, enc);
        }
        let (ibl_env, backdrop) = prepare_backdrop_and_ibl(
            device,
            queue,
            encoder.as_deref_mut(),
            &mut self.staging_belt,
            BackdropView {
                formats,
                multiview_mask: self.multiview_mask,
                right_camera,
                hdr_output,
                frame,
            },
            scene,
            camera,
            &mut self.ibl_cache,
            &mut self.skybox,
            &mut self.atmosphere,
        );
        self.backdrop = backdrop;
        if let Some(enc) = encoder.as_deref_mut() {
            self.mesh_shared
                .resources()
                .encode_fallback_init(queue, enc, ibl_env.is_none());
        }
        let grab_view = (self.scene_capture.any())
            .then(|| {
                self.transmission_grab
                    .as_ref()
                    .map(TransmissionGrabChain::view)
            })
            .flatten();

        let water_frame = water::WaterFrame {
            environment: ibl_env,
            grab: self.transmission_grab.as_ref(),
            textures: &self.textures,
            right_camera,
            hdr_output,
            direct_exposure: self.direct_exposure,
            frame,
        };
        let main_view = self.offscreen.pass.is_none();
        #[cfg(feature = "water-ripples")]
        if main_view && let Some(enc) = encoder.as_deref_mut() {
            self.offscreen
                .water
                .step_ripples(device, &mut self.staging_belt, enc, scene, frame);
        }
        {
            let mut uploader = crate::upload::BufferUploader::new(
                &mut self.staging_belt,
                encoder.as_deref_mut(),
                queue,
            );
            (self.offscreen.water).upload(
                device,
                &mut uploader,
                scene,
                camera,
                main_view,
                water_frame,
            );
            self.decals.upload(
                device,
                &mut uploader,
                scene,
                camera,
                &self.textures,
                &self.mesh_shared.resources().defaults,
                hdr_output,
                frame,
            );

            let shadow_view = self.shadow_atlas.view_for_count(self.shadow_count);
            let shadow_sampler = self.shadow_atlas.sampler();
            let mut shared_scene_prepared = false;
            for key in &self.batch_order {
                let Some(batch) = self.batches.get_mut(key) else {
                    continue;
                };
                if batch.instances.is_empty() && !batch.pass.is_retained() {
                    continue;
                }
                let probe_env = self.offscreen.probe_env(key);
                let needs_bevel = batch.bevel && scene.box_bevel.abs() > 1e-6;
                if !needs_bevel && probe_env.is_none() {
                    if !shared_scene_prepared {
                        self.shared_lit_scene.prepare_with_right(
                            device,
                            &mut uploader,
                            self.mesh_shared.resources(),
                            camera,
                            right_camera,
                            &lighting,
                            shadow_view,
                            shadow_sampler,
                            ibl_env,
                            grab_view,
                            &lit,
                        );
                        shared_scene_prepared = true;
                    }
                    batch.uses_shared_scene_bg = true;
                    batch
                        .pass
                        .upload_instances_only(device, &mut uploader, &batch.instances);
                } else {
                    batch.uses_shared_scene_bg = false;
                    let mut batch_lighting = lighting.clone();
                    if needs_bevel {
                        batch_lighting.bevel = scene.box_bevel;
                    } else {
                        batch_lighting =
                            batch_lighting.with_ibl(scene.environment_intensity.max(0.0), 0.0);
                    }
                    batch.pass.set_frame_bindings(&lit);
                    batch.pass.upload_lit_ibl_with_right(
                        device,
                        &mut uploader,
                        camera,
                        right_camera,
                        &batch_lighting,
                        shadow_view,
                        shadow_sampler,
                        probe_env.or(ibl_env),
                        grab_view,
                        &batch.instances,
                    );
                }
            }
            #[cfg(feature = "vat")]
            if !self.vat_state.instances.is_empty() {
                let shared = Arc::clone(self.mesh_shared.resources());
                let vat_pass = self.vat_pass.get_or_insert_with(|| {
                    VatMeshPass::with_shared_resources(device, formats, shared)
                });
                vat_pass.set_frame_bindings(&lit);
                vat_pass.upload_lit_ibl_with(
                    device,
                    &mut uploader,
                    camera,
                    &lighting,
                    shadow_view,
                    shadow_sampler,
                    ibl_env,
                    grab_view,
                    &self.vat_state.instances,
                );
            }

            // Upload SkinnedMeshPass scene lighting & per-character joint palettes.
            #[cfg(feature = "skinned")]
            if !scratch.skinned_items.is_empty() {
                let skin_calls: Vec<SkinnedDrawCall<'_>> = scratch
                    .skinned_items
                    .iter()
                    .map(|item| {
                        let mut call = SkinnedDrawCall::new(item.mesh_id, item.uniforms)
                            .with_key(item.pipeline)
                            .with_cast_shadow(
                                item.cast_shadow && item.pipeline.blend == GpuBlendMode::Opaque,
                            );
                        if let Some(bg) = self.material_bgs.get(&item.tex) {
                            call = call.with_material_bind_group(&bg.value);
                        }
                        call
                    })
                    .collect();
                let shared = Arc::clone(self.mesh_shared.resources());
                let multiview_mask = self.multiview_mask;
                let skinned_pass = self.skinned_pass.get_or_insert_with(|| {
                    SkinnedMeshPass::with_shared_resources_multiview(
                        device,
                        formats,
                        multiview_mask,
                        shared,
                    )
                });
                skinned_pass.ensure_formats_with_multiview(formats, multiview_mask);
                skinned_pass.set_frame_bindings(&lit);
                skinned_pass.prepare_lit_ibl_with_right(
                    device,
                    &mut uploader,
                    camera,
                    right_camera,
                    &lighting,
                    shadow_view,
                    shadow_sampler,
                    ibl_env,
                    grab_view,
                    &skin_calls,
                );
            } else if let Some(skinned_pass) = &mut self.skinned_pass {
                skinned_pass.prepare_lit_ibl_with_right(
                    device,
                    &mut uploader,
                    camera,
                    right_camera,
                    &lighting,
                    shadow_view,
                    shadow_sampler,
                    ibl_env,
                    grab_view,
                    &[],
                );
            }
        }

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

        // Custom shader draws (opaque first, then transparent in sorted order).
        if !scratch.shader_items.is_empty() {
            let (fog_color, fog_near, fog_far) = match fog {
                Some(f) => (f.color, f.near, f.far),
                None => (bg, 0.0, 0.0),
            };
            let relic_scene =
                RelicScene::from_camera(camera, fog_color, fog_near, fog_far, scene.time);
            let right_relic_scene = right_camera
                .map(|rc| RelicScene::from_camera(rc, fog_color, fog_near, fog_far, scene.time));
            let shader_direct_exposure = (!self.hdr_output && self.direct_exposure_configured)
                .then_some(self.direct_exposure);
            let meshes = scene.meshes();
            let calls: Vec<ShaderDrawCall<'_>> = scratch
                .shader_items
                .iter()
                .filter_map(|item| {
                    let shader = meshes.get(item.entry_index)?.shader.as_ref()?;
                    let (mesh_id, _, mesh) = &self.shader_meshes.get(&item.key)?.value;
                    scratch
                        .shader_tri_counts
                        .push((mesh.indices.len() / 3) as u64);
                    let mut textures = [None; 4];
                    for (slot, key) in textures.iter_mut().zip(item.tex) {
                        *slot = self.textures.get(key).map(GpuTexture2D::view);
                    }
                    let sampler = item
                        .tex
                        .iter()
                        .find_map(|k| self.textures.get(*k))
                        .map(GpuTexture2D::sampler);
                    Some(ShaderDrawCall {
                        mesh_id: *mesh_id,
                        mesh,
                        wgsl: &shader.wgsl,
                        is_fragment_only: shader.is_fragment_only,
                        key: item.pipeline,
                        world: item.world,
                        custom: shader.uniforms,
                        sampler,
                        textures,
                    })
                })
                .collect();
            let mut uploader = crate::upload::BufferUploader::new(
                &mut self.staging_belt,
                encoder.as_deref_mut(),
                queue,
            );
            let multiview_mask = self.multiview_mask;
            let shader_pass = self.shader_pass.get_or_insert_with(|| {
                ShaderPass::new_with_multiview(device, formats, multiview_mask)
            });
            shader_pass.ensure_formats_with_multiview(formats, multiview_mask);
            #[cfg(feature = "audio-reactive")]
            shader_pass.update_audio_spectrum_with(&mut uploader, scene.audio_spectrum());
            shader_pass.prepare_stereo_lit_with(
                device,
                &mut uploader,
                &relic_scene,
                right_relic_scene.as_ref(),
                shader_direct_exposure,
                &calls,
                frame,
                &lit,
            );
        } else if let Some(shader_pass) = &mut self.shader_pass {
            shader_pass.clear_prepared();
        }

        // Ribbons.
        for curve in scene.ribbons() {
            match curve {
                RibbonCurve::Bezier {
                    p0,
                    ctrl,
                    p1,
                    width,
                    color,
                    segments,
                } => push_ribbon(
                    &mut self.ribbon_verts,
                    *p0,
                    *ctrl,
                    *p1,
                    *width,
                    *color,
                    *segments,
                    camera.eye,
                ),
                RibbonCurve::Polyline {
                    points,
                    closed,
                    width,
                    color,
                } => push_polyline_ribbon(
                    &mut self.ribbon_verts,
                    points,
                    *closed,
                    *width,
                    *color,
                    camera.eye,
                ),
            }
        }
        {
            let mut uploader =
                crate::upload::BufferUploader::new(&mut self.staging_belt, encoder, queue);
            if !self.ribbon_verts.is_empty() {
                let cap = self.ribbon_vertex_capacity;
                let camera_binding = &self.camera_binding;
                let ribbons = self
                    .ribbons
                    .get_or_insert_with(|| RibbonPass::new(device, camera_binding, formats, cap));
                ribbons.ensure_capacity(device, self.ribbon_verts.len());
                ribbons.upload_with(&mut uploader, &self.ribbon_verts);
            } else if let Some(ribbons) = &mut self.ribbons {
                ribbons.upload_with(&mut uploader, &[]);
            }
        }

        if !is_secondary_eye {
            self.evict_stale();
        }
        match gpu_cull_mode {
            Some(None) => {
                self.promote_opaque_batches_to_gpu_cull(device, queue, camera, None, target_size);
                self.prepare_gpu_cull_for_bundle(device, camera, None, target_size);
                self.prepare_opaque_bundle(device);
            }
            Some(Some(stereo_right)) => {
                self.opaque_bundle.pause_for_view();
                self.promote_opaque_batches_to_gpu_cull(
                    device,
                    queue,
                    camera,
                    Some(stereo_right),
                    target_size,
                );
                self.prepare_gpu_cull_for_bundle(device, camera, Some(stereo_right), target_size);
            }
            None => {
                self.opaque_bundle.pause_for_view();
            }
        }

        // 9. Finalize exact RenderStats across shadow + main passes.
        #[cfg(feature = "terrain-clipmaps")]
        self.prepare_terrain(device, queue, scene, camera, &lighting);
        #[cfg(feature = "grass-blades")]
        self.prepare_grass(device, queue, scene, camera, &lighting);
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
        let upload_us = t_upload.elapsed_us();
        self.finalize_stats(
            &lighting,
            #[cfg(feature = "skinned")]
            &scratch.skinned_items,
            &scratch.shader_tri_counts,
            (t_prepare.elapsed_us(), cull_us, upload_us),
        );
        scratch.lights = lighting.lights;
        self.scratch = scratch;
    }

    fn reset_frame_state(&mut self) {
        for key in self.batch_order.drain(..) {
            if let Some(batch) = self.batches.get_mut(&key) {
                batch.instances.clear();
                batch.order = usize::MAX;
            }
        }
        self.motion.begin_view();
        self.lightmaps.begin_view();
        self.surface_details.begin_view();
        self.opaque_draws.clear();
        self.solid_opaque_count = 0;
        self.coverage_opaque_end = 0;
        #[cfg(feature = "skinned")]
        {
            self.opaque_skinned_count = 0;
        }
        self.opaque_shader_count = 0;
        self.transmissive_draws.clear();
        self.sorted_draws.clear();
        self.outline_mesh_draws.clear();
        #[cfg(feature = "skinned")]
        self.outline_skinned_draws.clear();
        self.backdrop = ActiveBackdrop::None;
        self.scene_capture = SceneCapture::None;
        self.decals.clear_draws();
        self.opaque_line_draws.clear();
        self.transparent_line_draws.clear();
        #[cfg(feature = "wide-lines")]
        self.wide_lines.clear_frame();
        #[cfg(feature = "terrain-clipmaps")]
        if let Some(terrain) = &mut self.terrain {
            terrain.clear_frame();
        }
        #[cfg(feature = "grass-blades")]
        if let Some(grass) = &mut self.grass {
            grass.clear_frame();
        }
        #[cfg(feature = "dust-motes")]
        if let Some(dust_motes) = &mut self.dust_motes {
            dust_motes.clear_frame();
        }
        self.points_draws.clear();
        self.line_verts.clear();
        self.sprite_instances.clear();
        self.point_instances.clear();
        self.ribbon_verts.clear();
        self.shadow_count = 0;
        self.shadow_cache.reset_pending();
        for s in &mut self.shadow_draws {
            s.clear();
        }
        #[cfg(feature = "skinned")]
        for s in &mut self.skinned_shadow_draws {
            s.clear();
        }
        #[cfg(feature = "vat")]
        self.vat_state.reset();
        self.stats = RenderStats::default();
    }

    /// Evaluates or retrieves cached morph-deformed [`MeshData`] for `entry`, avoiding CPU
    /// recomputation on frames where `entry.morph_generation` has not changed.
    fn resolve_morphed_mesh(
        &mut self,
        scene_id: u64,
        entry: &MeshEntry,
        frame: u64,
    ) -> Option<(u64, Arc<MeshData>)> {
        if !entry.has_active_morphs() {
            return None;
        }
        let key = (scene_id, entry.node);
        if let Some(cached) = self.morphed_meshes.get_mut(&key)
            && cached.value.generation == entry.morph_generation
        {
            cached.last_used = frame;
            return Some((cached.value.generation, Arc::clone(&cached.value.mesh)));
        }
        let morphed = Arc::new(entry.morphed_mesh_data()?);
        self.morphed_meshes.insert(
            key,
            Cached::new(
                CachedMorphedMesh {
                    generation: entry.morph_generation,
                    mesh: Arc::clone(&morphed),
                },
                frame,
            ),
        );
        Some((entry.morph_generation, morphed))
    }

    fn ensure_batch(
        &mut self,
        device: &wgpu::Device,
        key: GeoKey,
        geometry: &Geometry,
        frame: u64,
    ) -> usize {
        let initial_cap = match key {
            GeoKey::Box => self.box_capacity,
            GeoKey::Sphere => self.sphere_capacity,
            GeoKey::Plane => 128,
            _ => 64,
        };
        let mesh_shared = &self.mesh_shared;
        let batch = self.batches.entry(key).or_insert_with(|| {
            let geo_key = GeoKey::of(geometry);
            let mesh = base_mesh(geometry);
            GeoBatch {
                pass: InstancedMeshPass::with_shared(
                    device,
                    Arc::clone(mesh_shared),
                    &mesh,
                    initial_cap,
                ),
                geo_key,
                mesh,
                instances: Vec::new(),
                bevel: key == GeoKey::Box,
                order: usize::MAX,
                uses_shared_scene_bg: false,
                last_used: frame,
            }
        });
        batch.last_used = frame;
        if batch.order == usize::MAX {
            batch.order = self.batch_order.len();
            self.batch_order.push(key);
        }
        batch.order
    }

    fn ensure_morphed_batch(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        key: GeoKey,
        morphed_mesh: &Arc<MeshData>,
        generation: u64,
        frame: u64,
    ) -> usize {
        let _ = generation;
        // A batch is updated in place with the index buffer it has, so one whose triangles join
        // other vertices (another scene's mesh on this node, say) has to make way.
        if self.batches.get(&key).is_some_and(|batch| {
            !Arc::ptr_eq(&batch.mesh, morphed_mesh) && batch.mesh.indices != morphed_mesh.indices
        }) {
            self.batches.remove(&key);
        }
        let mesh_shared = &self.mesh_shared;
        let batch = match self.batches.get_mut(&key) {
            Some(batch) => {
                if !Arc::ptr_eq(&batch.mesh, morphed_mesh) {
                    batch.pass.update_vertices(device, queue, morphed_mesh);
                    batch.mesh = Arc::clone(morphed_mesh);
                }
                batch.last_used = frame;
                batch
            }
            None => {
                let pass = InstancedMeshPass::with_shared(
                    device,
                    Arc::clone(mesh_shared),
                    morphed_mesh,
                    4,
                );
                self.batches.entry(key).or_insert(GeoBatch {
                    pass,
                    geo_key: key,
                    mesh: Arc::clone(morphed_mesh),
                    instances: Vec::new(),
                    bevel: false,
                    order: usize::MAX,
                    uses_shared_scene_bg: false,
                    last_used: frame,
                })
            }
        };
        if batch.order == usize::MAX {
            batch.order = self.batch_order.len();
            self.batch_order.push(key);
        }
        batch.order
    }

    fn ensure_shader_mesh(&mut self, key: GeoKey, geometry: &Geometry, frame: u64) {
        let next_id = &mut self.next_shader_mesh_id;
        let entry = self.shader_meshes.entry(key).or_insert_with(|| {
            let id = *next_id;
            *next_id += 1;
            Cached::new((id, 0, base_mesh(geometry)), frame)
        });
        entry.last_used = frame;
    }

    fn ensure_morphed_shader_mesh(
        &mut self,
        device: &wgpu::Device,
        key: GeoKey,
        morphed_mesh: &Arc<MeshData>,
        generation: u64,
        frame: u64,
    ) {
        let formats = self.formats;
        match self.shader_meshes.get_mut(&key) {
            Some(cached) => {
                cached.last_used = frame;
                if cached.value.1 != generation {
                    let id = cached.value.0;
                    self.shader_pass
                        .get_or_insert_with(|| ShaderPass::new(device, formats))
                        .upload_mesh(device, id, morphed_mesh);
                    cached.value.1 = generation;
                    cached.value.2 = Arc::clone(morphed_mesh);
                }
            }
            None => {
                let id = self.next_shader_mesh_id;
                self.next_shader_mesh_id += 1;
                self.shader_pass
                    .get_or_insert_with(|| ShaderPass::new(device, formats))
                    .upload_mesh(device, id, morphed_mesh);
                self.shader_meshes.insert(
                    key,
                    Cached::new((id, generation, Arc::clone(morphed_mesh)), frame),
                );
            }
        }
    }

    fn ensure_prim_bind_group(
        &mut self,
        device: &wgpu::Device,
        key: u64,
        sprite: bool,
        frame: u64,
    ) {
        let Some(texture) = self.textures.get(Some(key)) else {
            return;
        };
        let formats = self.formats;
        if sprite {
            let sprites = self
                .sprites
                .get_or_insert_with(|| SpritePass::new(device, formats, 256));
            let entry = self.sprite_bgs.entry(key).or_insert_with(|| {
                Cached::new(
                    sprites.bind_texture(device, texture.view(), texture.sampler()),
                    frame,
                )
            });
            entry.last_used = frame;
        } else {
            let mv = self.multiview_mask;
            let points = self
                .points
                .get_or_insert_with(|| PointsPass::new_with_multiview(device, formats, 1024, mv));
            let entry = self.points_bgs.entry(key).or_insert_with(|| {
                Cached::new(
                    points.bind_texture(device, texture.view(), texture.sampler()),
                    frame,
                )
            });
            entry.last_used = frame;
        }
    }

    fn evict_stale(&mut self) {
        let frame = self.frame;
        let fresh = |last_used: u64| last_used + EVICT_AFTER_FRAMES >= frame;
        let before_batches = self.batches.len();
        self.batches
            .retain(|key, b| key.is_persistent() || fresh(b.last_used) || b.pass.destroy_buffers());
        if self.batches.len() != before_batches {
            self.instanced.evict_stale(&self.batches);
        }
        self.morphed_meshes.retain(|_, m| fresh(m.last_used));
        #[cfg(feature = "skinned")]
        {
            let skinned_pass = &mut self.skinned_pass;
            self.skinned_meshes.retain_fresh(fresh, |mesh_id| {
                if let Some(sp) = skinned_pass.as_mut() {
                    sp.remove_mesh(mesh_id);
                }
            });
        }
        self.textures.evict(fresh);
        self.offscreen.evict(fresh, &mut self.textures);
        self.decals.evict(fresh);
        #[cfg(feature = "vat")]
        self.evict_vat_caches(frame);
        let before_mat_bgs = self.material_bgs.len();
        self.material_bgs.retain(|_, b| fresh(b.last_used));
        if self.material_bgs.len() != before_mat_bgs {
            self.material_bg_generation = self.material_bg_generation.wrapping_add(1);
        }
        self.lightmaps.evict(&self.material_bgs);
        self.surface_details.evict(&self.material_bgs);
        self.sprite_bgs.retain(|_, b| fresh(b.last_used));
        self.points_bgs.retain(|_, b| fresh(b.last_used));
        self.edge_cache.retain_fresh(fresh);
        let shader_pass = &mut self.shader_pass;
        self.shader_meshes.retain(|_, m| {
            let keep = fresh(m.last_used);
            if !keep && let Some(sp) = shader_pass.as_mut() {
                sp.remove_mesh(m.value.0);
            }
            keep
        });
        if self.shadow_atlas.has_atlas()
            && self.shadow_count == 0
            && !fresh(self.shadow_last_used_frame)
        {
            self.shadow_atlas.release_atlas();
        }
        if self.transmission_grab.is_some()
            && !self.scene_capture.any()
            && !fresh(self.transmission_last_used_frame)
        {
            self.transmission_grab = None;
        }
        if let Some(ibl_cache) = self.ibl_cache.get_mut() {
            ibl_cache.evict_stale(frame, EVICT_AFTER_FRAMES);
        }
        self.atmosphere.evict_stale(frame, EVICT_AFTER_FRAMES);
        if let Some(shader_pass) = &mut self.shader_pass {
            shader_pass.evict_stale(frame, SHADER_PIPELINE_EVICT_FRAMES);
        }
        #[cfg(feature = "vat")]
        if let Some(vat_pass) = &mut self.vat_pass {
            vat_pass.evict_stale(frame, EVICT_AFTER_FRAMES, self.vat_state.sources.len());
        }
        self.evict_stale_gpu_cull();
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
        self.render_offscreen_views(device, queue, Some(encoder), scene, camera);
        self.prepare_for(device, queue, Some(encoder), scene, camera, Some(size));
        let t_encode = stats::FrameClock::start();
        self.textures.flush_pending_mips(device, encoder);
        self.encode_gpu_cull_syncs(device, queue, encoder);
        self.encode_shadows(encoder);
        let clear = wgpu::Color {
            r: f64::from(scene.background[0]),
            g: f64::from(scene.background[1]),
            b: f64::from(scene.background[2]),
            a: 1.0,
        };
        let keep_depth = store_depth(self);
        let prepass_ran =
            self.encode_cull_and_depth_prepass(device, queue, encoder, camera, target);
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
        if self.scene_capture.any() || self.decals.has_draws() || has_dust_motes {
            {
                let ts = self.pass_timestamps("scene opaque");
                let mut pass = if prepass_ran {
                    target.begin_after_depth_prepass(encoder, clear, true, true, ts)
                } else {
                    target.begin_clear_pass(encoder, clear, true, true, ts)
                };
                self.draw_opaque_phase_with_prepass(&mut pass, prepass_ran);
            }
            if self.scene_capture.any()
                && let Some(grab) = &mut self.transmission_grab
            {
                let mips = self.scene_capture.needs_mips();
                let timer = self
                    .offscreen
                    .pass
                    .is_none()
                    .then(|| self.gpu_timer.as_ref().map(crate::timing::GpuTimer::passes))
                    .flatten();
                grab.capture_target_levels(device, queue, encoder, target, mips, timer);
            }
            self.offscreen.water.capture_depth(device, encoder, target);
            self.decals.capture_depth(device, encoder, target);
            #[cfg(feature = "dust-motes")]
            if let Some(dust_motes) = &mut self.dust_motes {
                dust_motes.capture_depth(device, encoder, target);
            }
            {
                let ts = self.pass_timestamps("scene transparent");
                let mut pass = target.begin_load_pass(encoder, keep_depth, ts);
                self.decals.draw(&mut pass);
                self.draw_transmissive_and_transparent_phase(&mut pass);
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
mod bundles;
mod cull;
mod decals;
mod draw;
mod draw_lists;
mod edge_cache;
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
mod motion;
mod offscreen;
mod opaque;
mod pipeline_key;
mod postfx;
mod prims;
#[cfg(any(feature = "reflector", feature = "water"))]
mod reflector_cache;
mod scratch;
mod shadow_cache;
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
mod viewport;
mod warm;
mod water;
mod wireframe;

pub use opaque::{GpuOcclusionConfig, GpuOcclusionStats};
pub use stats::{CpuFrameTimings, RenderStats};
pub use texture_cache::{KeptTextures, TextureBudget};
pub use viewport::{EmbeddedViewport, ViewportPool};
pub use warm::{WarmBudget, WarmProgress};

#[cfg(test)]
mod tests {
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
