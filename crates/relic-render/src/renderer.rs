//! High-level Three.js-style [`Renderer`] driving a complete Tier-1 & Tier-2 pipeline from a
//! [`relic_core::Scene`]: camera & shadow-slot view-frustum culling, discrete distance
//! [`relic_core::Lod`] selection, hardware-instanced PBR meshes for every [`Geometry`], cached
//! morph-target vertex deformation, 4-bone GPU skeletal skinning ([`SkinnedMeshPass`]) with live
//! shadow casting, cached [`relic_core::Texture2D`] material maps, 128-light lighting with a 2D PCF
//! [`ShadowAtlas`], custom WGSL [`relic_core::ShaderMaterial`] meshes, back-to-front sorted
//! transparency, [`relic_core::Sprite`] billboards, [`relic_core::LineSegments`] and wireframes,
//! GPU [`relic_core::Points`], 3D ribbons, HDR [`EffectComposer`] post-processing, and exact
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
use std::ops::Range;
use std::sync::Arc;

use glam::{Mat4, Quat, Vec2, Vec3};
use relic_core::{
    Aabb, BlendMode, Camera, DirectionalLight, Frustum, Geometry, MeshData, MeshEntry, NodeId,
    RibbonCurve, Scene, ShaderMaterial, SkinnedMeshEntry, StandardMaterial, TextureFilter,
    TextureId, TextureWrap, Vertex, transform_aabb,
};

use crate::blit::{BlitPass, BlitSource};
use crate::context::{CameraBinding, DEPTH_FORMAT, SceneUniforms, TargetFormats};
use crate::ibl::{IblCache, SkyboxParams, SkyboxPass, TransmissionGrabChain};
use crate::line::{LineBlend, LinePass, LineVertex};
use crate::mesh::{
    GpuBlendMode, GpuLight, InstanceData, InstancedMeshPass, MAX_LIGHTS, MeshPipelineKey,
    SceneLighting,
};
use crate::points::{PointInstance, PointsPass};
use crate::post::{EffectComposer, PostProcessConfig};
use crate::ribbon::{RibbonPass, RibbonVertex, push_polyline_ribbon, push_ribbon};
use crate::shader_pass::{RelicScene, ShaderDrawCall, ShaderPass};
use crate::shadow::{
    MAX_SHADOW_MAPS, ShadowAtlas, ShadowPass, csm_directional_matrices, directional_shadow_matrix,
    point_light_shadow_matrices, spot_shadow_matrix,
};
use crate::skinned::{GpuSkinVertex, SkinnedDrawCall, SkinnedDrawUniforms, SkinnedMeshPass};
use crate::sprite::{SpriteInstance, SpritePass};
use crate::target::OffscreenTarget;
use crate::texture::{DefaultTextures, GpuFilterMode, GpuTexture2D, GpuTextureDesc, GpuWrapMode};

/// Alias for [`Renderer`].
pub type SceneRenderer = Renderer;

/// Exact per-frame GPU draw, culling, LOD, triangle, lighting, and cache telemetry recorded by
/// [`Renderer`] and exposed via [`Renderer::stats`] and [`EmbeddedViewport::stats`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RenderStats {
    /// Actual GPU `draw` / `draw_indexed` invocations across shadow and main camera passes.
    pub draw_calls: u32,
    /// Visible rendered mesh, skinned-mesh, custom-shader, and LOD instances in the camera pass.
    pub instances: u32,
    /// Camera-frustum-culled mesh, skinned-mesh, LOD, and sprite objects skipped this frame.
    pub culled_meshes: u32,
    /// Visible [`relic_core::LodEntry`] objects evaluated and rendered in the camera pass.
    pub active_lods: u32,
    /// Total rendered triangles across meshes, skinned meshes, custom shaders, sprites (`×2`),
    /// points (`×2`), and ribbons (including shadow-pass triangles).
    pub triangles: u64,
    /// Active dynamic lights uploaded to the shader (`0..=128`).
    pub active_lights: u32,
    /// Active PCF shadow-atlas tiles rendered (`0..=16`).
    pub shadow_tiles: u32,
    /// Visible GPU point-cloud particle instances submitted.
    pub particles: u32,
    /// Visible camera-facing 3D billboard sprites submitted.
    pub sprites: u32,
    /// 3D line segments submitted (`vertex_count / 2`).
    pub lines: u32,
    /// Cached hardware-instanced geometry batches (`batches.len()`).
    pub cached_batches: u32,
    /// Cached GPU 2D textures (`textures.len()`).
    pub cached_textures: u32,
}

/// Stacks of the shared unit sphere used by every [`Geometry::Sphere`] instance.
const SPHERE_STACKS: u32 = 44;
/// Slices of the shared unit sphere used by every [`Geometry::Sphere`] instance.
const SPHERE_SLICES: u32 = 68;
/// Frames a cached GPU resource (texture, bind group, geometry batch) may stay unused before
/// it is evicted.
const EVICT_AFTER_FRAMES: u64 = 240;
/// Minimum bounding radius of an auto-fitted directional shadow frustum.
const MIN_SHADOW_RADIUS: f32 = 2.5;
/// Near plane of spot-light shadow frusta.
const SPOT_SHADOW_NEAR: f32 = 0.15;
/// Points-pass viewport used until a target size is known (see [`Renderer::set_viewport_size`]).
const FALLBACK_VIEWPORT: [f32; 2] = [1280.0, 720.0];

/// Instancing bucket: meshes with equal keys share one [`InstancedMeshPass`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum GeoKey {
    Box,
    Sphere,
    Plane,
    Cylinder {
        top: u32,
        bottom: u32,
        height: u32,
        segments: u32,
        open: bool,
    },
    Cone {
        radius: u32,
        height: u32,
        segments: u32,
        open: bool,
    },
    Torus {
        radius: u32,
        tube: u32,
        radial: u32,
        tubular: u32,
    },
    Capsule {
        radius: u32,
        length: u32,
        cap: u32,
        radial: u32,
    },
    /// Keyed by `Arc` pointer; the cache keeps the `Arc` alive so the address cannot be reused.
    Custom(usize),
    /// Per-node morphed unskinned mesh updated in place only when `morph_generation` changes.
    Morphed(NodeId),
}

impl GeoKey {
    fn of(geometry: &Geometry) -> Self {
        match geometry {
            Geometry::Box(_) => Self::Box,
            Geometry::Sphere { .. } => Self::Sphere,
            Geometry::Plane(_) => Self::Plane,
            Geometry::Cylinder {
                radius_top,
                radius_bottom,
                height,
                radial_segments,
                open_ended,
            } => Self::Cylinder {
                top: radius_top.to_bits(),
                bottom: radius_bottom.to_bits(),
                height: height.to_bits(),
                segments: *radial_segments,
                open: *open_ended,
            },
            Geometry::Cone {
                radius,
                height,
                radial_segments,
                open_ended,
            } => Self::Cone {
                radius: radius.to_bits(),
                height: height.to_bits(),
                segments: *radial_segments,
                open: *open_ended,
            },
            Geometry::Torus {
                radius,
                tube,
                radial_segments,
                tubular_segments,
            } => Self::Torus {
                radius: radius.to_bits(),
                tube: tube.to_bits(),
                radial: *radial_segments,
                tubular: *tubular_segments,
            },
            Geometry::Capsule {
                radius,
                length,
                cap_segments,
                radial_segments,
            } => Self::Capsule {
                radius: radius.to_bits(),
                length: length.to_bits(),
                cap: *cap_segments,
                radial: *radial_segments,
            },
            Geometry::Custom(mesh) => Self::Custom(Arc::as_ptr(mesh) as usize),
        }
    }

    /// Box, sphere, and plane batches are shared unit meshes that are never evicted.
    fn is_persistent(self) -> bool {
        matches!(self, Self::Box | Self::Sphere | Self::Plane)
    }
}

/// Mesh uploaded for a [`GeoKey`]: unit meshes for boxes/spheres/planes (scaled per instance),
/// exact meshes for every other geometry.
fn base_mesh(geometry: &Geometry) -> Arc<MeshData> {
    match geometry {
        Geometry::Box(_) => Arc::new(MeshData::unit_box()),
        Geometry::Sphere { .. } => Arc::new(MeshData::unit_sphere(SPHERE_STACKS, SPHERE_SLICES)),
        Geometry::Plane(_) => Arc::new(MeshData::unit_plane()),
        Geometry::Custom(mesh) => Arc::clone(mesh),
        other => Arc::new(other.to_mesh_data()),
    }
}

/// Local scale mapping [`base_mesh`] onto the authored geometry dimensions.
fn base_scale(geometry: &Geometry) -> Vec3 {
    match geometry {
        Geometry::Box(size) => *size,
        Geometry::Sphere { radius, .. } => Vec3::splat(*radius),
        Geometry::Plane(ext) => Vec3::new(ext.x, 1.0, ext.y),
        _ => Vec3::ONE,
    }
}

/// Resolved GPU texture `content_id`s for the albedo, normal, roughness, emissive, and AO slots.
type MatTexKey = [Option<u64>; 5];

const NO_TEXTURES: MatTexKey = [None; 5];

/// Resolved GPU texture `content_id`s for custom `ShaderMaterial` slots (`tex0..tex3`).
type ShaderTexKey = [Option<u64>; 4];

const NO_SHADER_TEXTURES: ShaderTexKey = [None; 4];

fn mesh_pipeline_key(material: &StandardMaterial) -> MeshPipelineKey {
    let blend = match material.blend_mode {
        BlendMode::Additive => GpuBlendMode::Additive,
        BlendMode::Alpha => GpuBlendMode::Alpha,
        BlendMode::Opaque if material.opacity < 1.0 => GpuBlendMode::Alpha,
        BlendMode::Opaque => GpuBlendMode::Opaque,
    };
    MeshPipelineKey::new(blend, material.depth_write, material.double_sided)
}

fn shader_pipeline_key(shader: &ShaderMaterial) -> MeshPipelineKey {
    let blend = match shader.blend_mode {
        BlendMode::Additive => GpuBlendMode::Additive,
        BlendMode::Alpha => GpuBlendMode::Alpha,
        BlendMode::Opaque => GpuBlendMode::Opaque,
    };
    MeshPipelineKey::new(blend, shader.depth_write, shader.double_sided)
}

fn line_blend(mode: BlendMode) -> LineBlend {
    match mode {
        BlendMode::Opaque => LineBlend::Opaque,
        BlendMode::Alpha => LineBlend::Alpha,
        BlendMode::Additive => LineBlend::Additive,
    }
}

fn gpu_wrap(wrap: TextureWrap) -> GpuWrapMode {
    match wrap {
        TextureWrap::Repeat => GpuWrapMode::Repeat,
        TextureWrap::ClampToEdge => GpuWrapMode::ClampToEdge,
        TextureWrap::MirrorRepeat => GpuWrapMode::MirrorRepeat,
    }
}

fn gpu_filter(filter: TextureFilter) -> GpuFilterMode {
    match filter {
        TextureFilter::Linear => GpuFilterMode::Linear,
        TextureFilter::Nearest => GpuFilterMode::Nearest,
    }
}

/// One cached instanced geometry batch.
#[derive(Debug)]
struct GeoBatch {
    pass: InstancedMeshPass,
    mesh: Arc<MeshData>,
    instances: Vec<InstanceData>,
    /// Bevel highlight applied to this batch (box batches only).
    bevel: bool,
    last_used: u64,
}

/// Cached morph-deformed CPU mesh for an unskinned morphed [`MeshEntry`].
#[derive(Debug)]
struct CachedMorphedMesh {
    generation: u64,
    mesh: Arc<MeshData>,
}

/// Cached GPU skinning buffer registration for a [`SkinnedMeshEntry`].
#[derive(Debug)]
struct CachedSkinGpu {
    mesh_id: u64,
    base_ptr: usize,
    morph_generation: u64,
    tri_count: u64,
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

/// GPU texture cache keyed by [`relic_core::Texture2D::content_id`].
#[derive(Debug, Default)]
struct TextureCache {
    map: HashMap<u64, Cached<GpuTexture2D>>,
}

impl TextureCache {
    /// Uploads (on first use) and returns the `content_id` of the texture registered at `id`.
    fn resolve(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene,
        id: Option<TextureId>,
        frame: u64,
    ) -> Option<u64> {
        let tex = scene.texture(id?)?;
        let key = tex.content_id();
        let entry = self.map.entry(key).or_insert_with(|| {
            let desc = GpuTextureDesc::new(tex.width(), tex.height(), tex.srgb())
                .with_label("relic-scene-texture")
                .with_wrap(gpu_wrap(tex.wrap()))
                .with_filter(gpu_filter(tex.filter()));
            Cached::new(GpuTexture2D::new(device, queue, desc, tex.rgba()), frame)
        });
        entry.last_used = frame;
        Some(key)
    }

    fn get(&self, key: Option<u64>) -> Option<&GpuTexture2D> {
        self.map.get(&key?).map(|c| &c.value)
    }
}

/// One instanced PBR draw (`range` into a batch's instance buffer).
#[derive(Clone, Debug, PartialEq)]
struct MeshDraw {
    key: GeoKey,
    range: Range<u32>,
    pipeline: MeshPipelineKey,
    tex: MatTexKey,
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
}

/// One draw of the back-to-front sorted screen-space refractive transmission sub-phase.
#[derive(Clone, Debug, PartialEq)]
enum TransmissiveDraw {
    Mesh(MeshDraw),
    Skinned(Range<usize>),
}

/// One draw of the back-to-front sorted transparent phase.
#[derive(Clone, Debug, PartialEq)]
enum SortedDraw {
    Mesh(MeshDraw),
    Skinned(Range<usize>),
    Shader(Range<usize>),
    Sprite(PrimDraw),
}

/// Per-frame PBR mesh record before instance-buffer assignment.
#[derive(Clone, Copy, Debug)]
struct MeshItem {
    key: GeoKey,
    instance: InstanceData,
    pipeline: MeshPipelineKey,
    tex: MatTexKey,
    cutout: Option<(MatTexKey, bool)>,
    cast_shadow: bool,
    frustum_culled: bool,
    world_aabb: Option<Aabb>,
    outlined: bool,
}

/// Off-camera opaque PBR shadow caster skipped by camera culling but eligible for shadow slots.
#[derive(Clone, Copy, Debug)]
struct OffscreenCaster {
    key: GeoKey,
    instance: InstanceData,
    cutout: Option<(MatTexKey, bool)>,
    frustum_culled: bool,
    world_aabb: Option<Aabb>,
}

/// Per-frame GPU-skinned mesh record before `SkinnedMeshPass` upload.
#[derive(Clone, Debug)]
struct SkinnedItem {
    mesh_id: u64,
    tri_count: u64,
    uniforms: SkinnedDrawUniforms,
    pipeline: MeshPipelineKey,
    tex: MatTexKey,
    cast_shadow: bool,
    frustum_culled: bool,
    world_aabb: Option<Aabb>,
    outlined: bool,
}

/// Per-frame custom-shader mesh record.
#[derive(Clone, Copy, Debug)]
struct ShaderItem {
    key: GeoKey,
    entry_index: usize,
    world: Mat4,
    pipeline: MeshPipelineKey,
    tex: ShaderTexKey,
}

#[derive(Clone, Debug)]
enum TransmissiveKind {
    Mesh(Box<MeshItem>),
    Skinned(Box<SkinnedItem>),
}

/// A refractive transmissive draw awaiting back-to-front sorting in Pass 2.
#[derive(Clone, Debug)]
struct TransmissiveItem {
    depth: f32,
    order: usize,
    kind: TransmissiveKind,
}

#[derive(Clone, Debug)]
enum SortedKind {
    Mesh(MeshItem),
    Skinned(Box<SkinnedItem>),
    Shader(ShaderItem),
    Sprite(SpriteInstance, Option<u64>, bool, bool),
}

/// A transparent draw awaiting back-to-front sorting.
#[derive(Clone, Debug)]
struct SortedItem {
    depth: f32,
    order: usize,
    kind: SortedKind,
}

/// A shadow slot assignment collected while building lights.
#[derive(Clone, Copy, Debug)]
struct ShadowAssignment {
    view_proj: Mat4,
    bias: f32,
}

/// Accumulates world-space bounds of shadow casters for directional auto-fitting.
#[derive(Clone, Copy, Debug)]
struct Bounds {
    min: Vec3,
    max: Vec3,
    any: bool,
}

impl Default for Bounds {
    fn default() -> Self {
        Self {
            min: Vec3::splat(f32::INFINITY),
            max: Vec3::splat(f32::NEG_INFINITY),
            any: false,
        }
    }
}

impl Bounds {
    fn add_aabb(&mut self, aabb: Aabb) {
        if aabb.min.is_finite() && aabb.max.is_finite() {
            let lo = aabb.min.min(aabb.max);
            let hi = aabb.min.max(aabb.max);
            self.min = self.min.min(lo);
            self.max = self.max.max(hi);
            self.any = true;
        }
    }

    fn sphere(&self) -> Option<(Vec3, f32)> {
        self.any.then(|| {
            (
                (self.min + self.max) * 0.5,
                (self.max - self.min).length() * 0.5,
            )
        })
    }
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
    formats: TargetFormats,
    hdr_output: bool,
    frame: u64,
    viewport: [f32; 2],
    box_capacity: usize,
    sphere_capacity: usize,
    ribbon_vertex_capacity: usize,
    camera_binding: CameraBinding,
    material_defaults: DefaultTextures,
    batches: HashMap<GeoKey, GeoBatch>,
    batch_order: Vec<GeoKey>,
    morphed_meshes: HashMap<NodeId, Cached<CachedMorphedMesh>>,
    skinned_meshes: HashMap<NodeId, Cached<CachedSkinGpu>>,
    next_skinned_mesh_id: u64,
    morph_scratch: Vec<Vertex>,
    textures: TextureCache,
    material_bgs: HashMap<MatTexKey, Cached<wgpu::BindGroup>>,
    sprite_bgs: HashMap<u64, Cached<wgpu::BindGroup>>,
    points_bgs: HashMap<u64, Cached<wgpu::BindGroup>>,
    edge_cache: HashMap<GeoKey, Cached<Arc<[[Vec3; 2]]>>>,
    shader_meshes: HashMap<GeoKey, Cached<(u64, u64, Arc<MeshData>)>>,
    next_shader_mesh_id: u64,
    shadow_atlas: ShadowAtlas,
    shadow_pass: ShadowPass,
    shadow_count: usize,
    shadow_draws: [Vec<ShadowBatchDraw>; MAX_SHADOW_MAPS],
    skinned_shadow_draws: [Vec<Range<usize>>; MAX_SHADOW_MAPS],
    ibl_cache: IblCache,
    skybox: SkyboxPass,
    skybox_active: bool,
    transmission_grab: TransmissionGrabChain,
    has_transmissive: bool,
    skinned_pass: SkinnedMeshPass,
    opaque_skinned_count: usize,
    shader_pass: ShaderPass,
    sprites: SpritePass,
    lines: LinePass,
    points: PointsPass,
    ribbons: RibbonPass,
    opaque_draws: Vec<MeshDraw>,
    opaque_shader_count: usize,
    transmissive_draws: Vec<TransmissiveDraw>,
    sorted_draws: Vec<SortedDraw>,
    outline_mesh_draws: Vec<(GeoKey, Range<u32>)>,
    outline_skinned_draws: Vec<Range<usize>>,
    opaque_line_draws: Vec<LineDraw>,
    transparent_line_draws: Vec<LineDraw>,
    points_draws: Vec<PrimDraw>,
    line_verts: Vec<LineVertex>,
    sprite_instances: Vec<SpriteInstance>,
    point_instances: Vec<PointInstance>,
    ribbon_verts: Vec<RibbonVertex>,
    stats: RenderStats,
}

impl Renderer {
    /// Creates a scene renderer for `formats` with generous default capacities
    /// (`4096` boxes, `256` spheres, `8192` ribbon vertices; every buffer grows on demand).
    pub fn new(device: &wgpu::Device, formats: TargetFormats) -> Self {
        Self::with_capacities(device, formats, 4096, 256, 8192)
    }

    /// Creates a scene renderer with explicit initial instance/vertex capacities.
    pub fn with_capacities(
        device: &wgpu::Device,
        formats: TargetFormats,
        box_capacity: usize,
        sphere_capacity: usize,
        ribbon_vertex_capacity: usize,
    ) -> Self {
        let camera_binding = CameraBinding::new(device);
        let ribbons = RibbonPass::new(device, &camera_binding, formats, ribbon_vertex_capacity);
        let mut batches = HashMap::new();
        let unit_meshes = [
            (GeoKey::Box, Arc::new(MeshData::unit_box()), box_capacity),
            (
                GeoKey::Sphere,
                Arc::new(MeshData::unit_sphere(SPHERE_STACKS, SPHERE_SLICES)),
                sphere_capacity,
            ),
            (GeoKey::Plane, Arc::new(MeshData::unit_plane()), 128),
        ];
        for (key, mesh, capacity) in unit_meshes {
            let pass = InstancedMeshPass::new(device, formats, &mesh, capacity);
            batches.insert(
                key,
                GeoBatch {
                    pass,
                    mesh,
                    instances: Vec::new(),
                    bevel: key == GeoKey::Box,
                    last_used: 0,
                },
            );
        }
        let stats = RenderStats {
            cached_batches: batches.len() as u32,
            ..RenderStats::default()
        };
        Self {
            formats,
            hdr_output: false,
            frame: 0,
            viewport: FALLBACK_VIEWPORT,
            box_capacity,
            sphere_capacity,
            ribbon_vertex_capacity,
            camera_binding,
            material_defaults: DefaultTextures::from_device(device),
            batches,
            batch_order: Vec::new(),
            morphed_meshes: HashMap::new(),
            skinned_meshes: HashMap::new(),
            next_skinned_mesh_id: 1,
            morph_scratch: Vec::new(),
            textures: TextureCache::default(),
            material_bgs: HashMap::new(),
            sprite_bgs: HashMap::new(),
            points_bgs: HashMap::new(),
            edge_cache: HashMap::new(),
            shader_meshes: HashMap::new(),
            next_shader_mesh_id: 1,
            shadow_atlas: ShadowAtlas::new(device),
            shadow_pass: ShadowPass::new(device),
            shadow_count: 0,
            shadow_draws: std::array::from_fn(|_| Vec::new()),
            skinned_shadow_draws: std::array::from_fn(|_| Vec::new()),
            ibl_cache: IblCache::new(device),
            skybox: SkyboxPass::new(device, formats),
            skybox_active: false,
            transmission_grab: TransmissionGrabChain::new(device, 1, 1),
            has_transmissive: false,
            skinned_pass: SkinnedMeshPass::new(device, formats),
            opaque_skinned_count: 0,
            shader_pass: ShaderPass::new(device, formats),
            sprites: SpritePass::new(device, formats, 256),
            lines: LinePass::new(device, formats, 4096),
            points: PointsPass::new(device, formats, 1024),
            ribbons,
            opaque_draws: Vec::new(),
            opaque_shader_count: 0,
            transmissive_draws: Vec::new(),
            sorted_draws: Vec::new(),
            outline_mesh_draws: Vec::new(),
            outline_skinned_draws: Vec::new(),
            opaque_line_draws: Vec::new(),
            transparent_line_draws: Vec::new(),
            points_draws: Vec::new(),
            line_verts: Vec::new(),
            sprite_instances: Vec::new(),
            point_instances: Vec::new(),
            ribbon_verts: Vec::with_capacity(1024),
            stats,
        }
    }

    /// Target formats this renderer is currently compiled for.
    pub fn formats(&self) -> TargetFormats {
        self.formats
    }

    /// Controls whether PBR fragment shaders emit raw linear HDR radiance (`true`) for
    /// [`EffectComposer`] post-processing instead of built-in LDR highlight rolloff (`false`).
    pub fn set_hdr_output(&mut self, hdr_output: bool) {
        self.hdr_output = hdr_output;
    }

    /// Whether raw linear HDR output mode is enabled on [`SceneLighting`].
    #[inline]
    pub fn hdr_output(&self) -> bool {
        self.hdr_output
    }

    /// Exact GPU draw, culling, LOD, triangle, light, particle, and cache statistics from the most
    /// recently prepared frame.
    #[inline]
    pub fn stats(&self) -> RenderStats {
        self.stats
    }

    /// Accumulates telemetry from zero-copy external GPU draws (such as opt-in WebGPU compute
    /// `GpuParticleSystem` and `GpuSpringCloth`) into the current frame's [`RenderStats`].
    #[inline]
    pub fn add_external_stats(&mut self, draw_calls: u32, triangles: u64, particles: u32) {
        self.stats.draw_calls = self.stats.draw_calls.saturating_add(draw_calls);
        self.stats.triangles = self.stats.triangles.saturating_add(triangles);
        self.stats.particles = self.stats.particles.saturating_add(particles);
    }

    /// GPU Image-Based Lighting cache holding prefiltered specular & irradiance cubemaps and the
    /// shared `128 × 128` split-sum BRDF + Charlie sheen LUT.
    #[inline]
    pub fn ibl_cache(&self) -> &IblCache {
        &self.ibl_cache
    }

    /// Mutable access to the GPU [`IblCache`].
    #[inline]
    pub fn ibl_cache_mut(&mut self) -> &mut IblCache {
        &mut self.ibl_cache
    }

    /// Sets the physical viewport size in pixels used for constant-pixel-size
    /// [`relic_core::Points`] (`size_attenuation = false`).
    ///
    /// [`Self::encode_into`] (and everything built on it) sets this automatically from the
    /// target; call it yourself only when using [`Self::prepare`] + [`Self::draw`].
    pub fn set_viewport_size(&mut self, width: u32, height: u32) {
        self.viewport = [width.max(1) as f32, height.max(1) as f32];
    }

    /// Number of shadow-atlas slots rendered for the most recently prepared frame.
    pub fn shadow_count(&self) -> usize {
        self.shadow_count
    }

    /// Number of distinct hardware-instanced geometry batches currently cached.
    pub fn cached_batch_count(&self) -> usize {
        self.batches.len()
    }

    /// Number of scene textures currently uploaded to the GPU.
    pub fn cached_texture_count(&self) -> usize {
        self.textures.map.len()
    }

    /// Rebuilds internal render pipelines in place when `formats` differs from [`Self::formats`]
    /// (for example when switching between direct LDR output and an `Rgba16Float` [`EffectComposer`]).
    fn ensure_formats(&mut self, device: &wgpu::Device, formats: TargetFormats) {
        if self.formats == formats {
            return;
        }
        let prev_hdr = self.hdr_output;
        let prev_viewport = self.viewport;
        let mut rebuilt = Self::with_capacities(
            device,
            formats,
            self.box_capacity,
            self.sphere_capacity,
            self.ribbon_vertex_capacity,
        );
        rebuilt.hdr_output = prev_hdr;
        rebuilt.viewport = prev_viewport;
        std::mem::swap(&mut rebuilt.ibl_cache, &mut self.ibl_cache);
        std::mem::swap(&mut rebuilt.transmission_grab, &mut self.transmission_grab);
        *self = rebuilt;
    }

    /// Evaluates `scene` from `camera` and uploads every uniform, instance, vertex, texture, and
    /// shadow-slot buffer to the GPU while computing exact [`RenderStats`].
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
        self.frame += 1;
        let frame = self.frame;
        self.shadow_atlas.ensure_initialized(queue);
        self.material_defaults.ensure_uploaded(queue);
        let bg = scene.background;
        self.camera_binding
            .write(queue, &SceneUniforms::new(camera, bg, scene.time));

        self.reset_frame_state();

        let worlds = scene.graph().world_matrices();
        let world_of = |node: NodeId| worlds.get(node.index()).copied().unwrap_or(Mat4::IDENTITY);
        let eye = camera.eye;
        let forward = camera.forward();
        let view_depth = |p: Vec3| (p - eye).dot(forward);
        let camera_frustum = Frustum::from_camera(camera);

        let mut opaque: Vec<MeshItem> = Vec::new();
        let mut offscreen_casters: Vec<OffscreenCaster> = Vec::new();
        let mut opaque_skinned: Vec<SkinnedItem> = Vec::new();
        let mut offscreen_skinned_casters: Vec<SkinnedItem> = Vec::new();
        let mut opaque_shaders: Vec<ShaderItem> = Vec::new();
        let mut transmissive: Vec<TransmissiveItem> = Vec::new();
        let mut sorted: Vec<SortedItem> = Vec::new();
        let mut caster_bounds = Bounds::default();
        let mut plane_bounds = Bounds::default();

        let has_outlines = !scene.outlined_nodes().is_empty();
        let is_node_outlined = |mut node: NodeId| -> bool {
            if !has_outlines {
                return false;
            }
            loop {
                if scene.is_outlined(node) {
                    return true;
                }
                match scene.graph().node(node).and_then(|n| n.parent) {
                    Some(parent) => node = parent,
                    None => return false,
                }
            }
        };

        // 1a. Meshes: PBR batches (with optional morph deformation), custom shaders, and wireframes.
        for (entry_index, entry) in scene.meshes().iter().enumerate() {
            if !scene.graph().world_visible(entry.node) {
                continue;
            }
            let world = world_of(entry.node);
            let morphed = self.resolve_morphed_mesh(entry, frame);
            let (key, geom_scale, local_aabb) = match &morphed {
                Some((_, mesh_arc)) => (
                    GeoKey::Morphed(entry.node),
                    Vec3::ONE,
                    mesh_arc.local_aabb(),
                ),
                None => (
                    GeoKey::of(&entry.geometry),
                    base_scale(&entry.geometry),
                    entry.geometry.local_aabb(),
                ),
            };
            let world_aabb = local_aabb.map(|b| transform_aabb(b, world));
            let in_camera = !entry.frustum_culled
                || world_aabb.is_none_or(|b| camera_frustum.intersects_aabb(&b));

            if !in_camera {
                self.stats.culled_meshes += 1;
                if entry.shader.is_none()
                    && !entry.material.wireframe
                    && !entry.material.is_transparent()
                    && !entry.material.is_transmissive()
                    && entry.cast_shadow
                {
                    if let Some(wb) = world_aabb {
                        if morphed.is_none() && matches!(entry.geometry, Geometry::Plane(_)) {
                            plane_bounds.add_aabb(wb);
                        } else {
                            caster_bounds.add_aabb(wb);
                        }
                    }
                    let (world_scale, world_rot, world_pos) = world.to_scale_rotation_translation();
                    let instance = Self::instance_for_material(
                        &entry.material,
                        entry.receive_shadow,
                        world_pos,
                        world_scale * geom_scale,
                        world_rot,
                    );
                    let cutout = entry.material.is_alpha_masked().then(|| {
                        let tex = self.resolve_material_textures(
                            device,
                            queue,
                            scene,
                            &entry.material,
                            frame,
                        );
                        (tex, entry.material.double_sided)
                    });
                    if let Some((morph_gen, ref mesh_arc)) = morphed {
                        self.ensure_morphed_batch(device, queue, key, mesh_arc, morph_gen, frame);
                    } else {
                        self.ensure_batch(device, key, &entry.geometry, frame);
                    }
                    offscreen_casters.push(OffscreenCaster {
                        key,
                        instance,
                        cutout,
                        frustum_culled: entry.frustum_culled,
                        world_aabb,
                    });
                }
                continue;
            }

            let center =
                world_aabb.map_or_else(|| world.w_axis.truncate(), |b| (b.min + b.max) * 0.5);

            if let Some(shader) = &entry.shader {
                if let Some((morph_gen, ref mesh_arc)) = morphed {
                    self.ensure_morphed_shader_mesh(device, key, mesh_arc, morph_gen, frame);
                } else {
                    self.ensure_shader_mesh(key, &entry.geometry, frame);
                }
                let mut tex = NO_SHADER_TEXTURES;
                for (slot, id) in tex.iter_mut().zip(shader.textures) {
                    *slot = self.textures.resolve(device, queue, scene, id, frame);
                }
                let item = ShaderItem {
                    key,
                    entry_index,
                    world: world * Mat4::from_scale(geom_scale),
                    pipeline: shader_pipeline_key(shader),
                    tex,
                };
                self.stats.instances += 1;
                if shader.is_transparent() {
                    sorted.push(SortedItem {
                        depth: view_depth(center),
                        order: sorted.len(),
                        kind: SortedKind::Shader(item),
                    });
                } else {
                    opaque_shaders.push(item);
                }
                continue;
            }

            let material = &entry.material;
            if material.wireframe {
                if let Some((_, ref mesh_arc)) = morphed {
                    self.push_mesh_data_wireframe(mesh_arc, material, world, Vec3::ONE);
                } else {
                    self.push_wireframe(&entry.geometry, material, key, world, frame);
                }
                continue;
            }

            self.stats.instances += 1;
            let (world_scale, world_rot, world_pos) = world.to_scale_rotation_translation();
            let instance = Self::instance_for_material(
                material,
                entry.receive_shadow,
                world_pos,
                world_scale * geom_scale,
                world_rot,
            );
            let tex = self.resolve_material_textures(device, queue, scene, material, frame);
            let cutout = material
                .is_alpha_masked()
                .then_some((tex, material.double_sided));
            if let Some((morph_gen, ref mesh_arc)) = morphed {
                self.ensure_morphed_batch(device, queue, key, mesh_arc, morph_gen, frame);
            } else {
                self.ensure_batch(device, key, &entry.geometry, frame);
            }
            let item = MeshItem {
                key,
                instance,
                pipeline: mesh_pipeline_key(material),
                tex,
                cutout,
                cast_shadow: entry.cast_shadow,
                frustum_culled: entry.frustum_culled,
                world_aabb,
                outlined: is_node_outlined(entry.node),
            };
            if material.is_transmissive() {
                transmissive.push(TransmissiveItem {
                    depth: view_depth(center),
                    order: transmissive.len(),
                    kind: TransmissiveKind::Mesh(Box::new(item)),
                });
            } else if material.is_transparent() {
                sorted.push(SortedItem {
                    depth: view_depth(center),
                    order: sorted.len(),
                    kind: SortedKind::Mesh(item),
                });
            } else {
                if entry.cast_shadow
                    && let Some(wb) = world_aabb
                {
                    if morphed.is_none() && matches!(entry.geometry, Geometry::Plane(_)) {
                        plane_bounds.add_aabb(wb);
                    } else {
                        caster_bounds.add_aabb(wb);
                    }
                }
                opaque.push(item);
            }
        }

        // 1b. Discrete distance LOD entries routed directly into hardware-instanced batches.
        for lod in scene.lods() {
            if !scene.graph().world_visible(lod.node) {
                continue;
            }
            let world = world_of(lod.node);
            let world_pos = world.w_axis.truncate();
            let Some((_, geometry)) = lod.select_level(eye, world_pos) else {
                continue;
            };
            let local_aabb = geometry.local_aabb().or_else(|| lod.local_aabb());
            let world_aabb = local_aabb.map(|b| transform_aabb(b, world));
            let in_camera = !lod.frustum_culled
                || world_aabb.is_none_or(|b| camera_frustum.intersects_aabb(&b));
            let key = GeoKey::of(geometry);
            let geom_scale = base_scale(geometry);

            if !in_camera {
                self.stats.culled_meshes += 1;
                if !lod.material.wireframe
                    && !lod.material.is_transparent()
                    && !lod.material.is_transmissive()
                    && lod.cast_shadow
                {
                    if let Some(wb) = world_aabb {
                        if matches!(geometry, Geometry::Plane(_)) {
                            plane_bounds.add_aabb(wb);
                        } else {
                            caster_bounds.add_aabb(wb);
                        }
                    }
                    let (world_scale, world_rot, w_pos) = world.to_scale_rotation_translation();
                    let instance = Self::instance_for_material(
                        &lod.material,
                        lod.receive_shadow,
                        w_pos,
                        world_scale * geom_scale,
                        world_rot,
                    );
                    let cutout = lod.material.is_alpha_masked().then(|| {
                        let tex = self.resolve_material_textures(
                            device,
                            queue,
                            scene,
                            &lod.material,
                            frame,
                        );
                        (tex, lod.material.double_sided)
                    });
                    self.ensure_batch(device, key, geometry, frame);
                    offscreen_casters.push(OffscreenCaster {
                        key,
                        instance,
                        cutout,
                        frustum_culled: lod.frustum_culled,
                        world_aabb,
                    });
                }
                continue;
            }

            self.stats.active_lods += 1;
            let material = &lod.material;
            if material.wireframe {
                self.push_wireframe(geometry, material, key, world, frame);
                continue;
            }

            self.stats.instances += 1;
            let (world_scale, world_rot, w_pos) = world.to_scale_rotation_translation();
            let instance = Self::instance_for_material(
                material,
                lod.receive_shadow,
                w_pos,
                world_scale * geom_scale,
                world_rot,
            );
            let tex = self.resolve_material_textures(device, queue, scene, material, frame);
            let cutout = material
                .is_alpha_masked()
                .then_some((tex, material.double_sided));
            self.ensure_batch(device, key, geometry, frame);
            let center = world_aabb.map_or(world_pos, |b| (b.min + b.max) * 0.5);
            let item = MeshItem {
                key,
                instance,
                pipeline: mesh_pipeline_key(material),
                tex,
                cutout,
                cast_shadow: lod.cast_shadow,
                frustum_culled: lod.frustum_culled,
                world_aabb,
                outlined: is_node_outlined(lod.node),
            };
            if material.is_transmissive() {
                transmissive.push(TransmissiveItem {
                    depth: view_depth(center),
                    order: transmissive.len(),
                    kind: TransmissiveKind::Mesh(Box::new(item)),
                });
            } else if material.is_transparent() {
                sorted.push(SortedItem {
                    depth: view_depth(center),
                    order: sorted.len(),
                    kind: SortedKind::Mesh(item),
                });
            } else {
                if lod.cast_shadow
                    && let Some(wb) = world_aabb
                {
                    if matches!(geometry, Geometry::Plane(_)) {
                        plane_bounds.add_aabb(wb);
                    } else {
                        caster_bounds.add_aabb(wb);
                    }
                }
                opaque.push(item);
            }
        }

        // 1c. GPU-skinned meshes (with bind-space morph target caching and shadow casting).
        for entry in scene.skinned_meshes() {
            if !scene.graph().world_visible(entry.node) || entry.base_mesh.is_empty() {
                continue;
            }
            let world_aabb = entry.world_aabb(&worlds);
            let in_camera = !entry.frustum_culled
                || world_aabb.is_none_or(|b| camera_frustum.intersects_aabb(&b));

            if !in_camera {
                self.stats.culled_meshes += 1;
                if !entry.material.wireframe
                    && !entry.material.is_transparent()
                    && !entry.material.is_transmissive()
                    && entry.cast_shadow
                {
                    if let Some(wb) = world_aabb {
                        caster_bounds.add_aabb(wb);
                    }
                    let (mesh_id, tri_count) =
                        self.ensure_skinned_mesh(device, queue, entry, frame);
                    let joint_matrices = entry.skeleton.compute_joint_matrices(&worlds);
                    let uniforms = SkinnedDrawUniforms::from_standard_material(
                        &joint_matrices,
                        &entry.material,
                    )
                    .with_receive_shadow(entry.receive_shadow);
                    offscreen_skinned_casters.push(SkinnedItem {
                        mesh_id,
                        tri_count,
                        uniforms,
                        pipeline: mesh_pipeline_key(&entry.material),
                        tex: NO_TEXTURES,
                        cast_shadow: true,
                        frustum_culled: entry.frustum_culled,
                        world_aabb,
                        outlined: false,
                    });
                }
                continue;
            }

            if entry.material.wireframe {
                let deformed = entry.deformed_world_mesh(&worlds);
                self.push_mesh_data_wireframe(
                    &deformed,
                    &entry.material,
                    Mat4::IDENTITY,
                    Vec3::ONE,
                );
                continue;
            }

            self.stats.instances += 1;
            let (mesh_id, tri_count) = self.ensure_skinned_mesh(device, queue, entry, frame);
            let joint_matrices = entry.skeleton.compute_joint_matrices(&worlds);
            let uniforms =
                SkinnedDrawUniforms::from_standard_material(&joint_matrices, &entry.material)
                    .with_receive_shadow(entry.receive_shadow);
            let tex = self.resolve_material_textures(device, queue, scene, &entry.material, frame);
            let item = SkinnedItem {
                mesh_id,
                tri_count,
                uniforms,
                pipeline: mesh_pipeline_key(&entry.material),
                tex,
                cast_shadow: entry.cast_shadow,
                frustum_culled: entry.frustum_culled,
                world_aabb,
                outlined: is_node_outlined(entry.node),
            };
            if entry.material.is_transmissive() {
                let center = world_aabb.map_or_else(
                    || world_of(entry.node).w_axis.truncate(),
                    |b| (b.min + b.max) * 0.5,
                );
                transmissive.push(TransmissiveItem {
                    depth: view_depth(center),
                    order: transmissive.len(),
                    kind: TransmissiveKind::Skinned(Box::new(item)),
                });
            } else if entry.material.is_transparent() {
                let center = world_aabb.map_or_else(
                    || world_of(entry.node).w_axis.truncate(),
                    |b| (b.min + b.max) * 0.5,
                );
                sorted.push(SortedItem {
                    depth: view_depth(center),
                    order: sorted.len(),
                    kind: SortedKind::Skinned(Box::new(item)),
                });
            } else {
                if entry.cast_shadow
                    && let Some(wb) = world_aabb
                {
                    caster_bounds.add_aabb(wb);
                }
                opaque_skinned.push(item);
            }
        }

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
            sorted.push(SortedItem {
                depth: view_depth(pos),
                order: sorted.len(),
                kind: SortedKind::Sprite(
                    instance,
                    tex,
                    entry.blend_mode == BlendMode::Additive,
                    entry.depth_write,
                ),
            });
        }

        // 3. Line segments.
        for entry in scene.lines() {
            if !scene.graph().world_visible(entry.node) {
                continue;
            }
            let world = world_of(entry.node);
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
            };
            match self.points_draws.last_mut() {
                Some(last)
                    if last.range.end == start
                        && last.tex == draw.tex
                        && last.additive == draw.additive
                        && last.depth_write == draw.depth_write =>
                {
                    last.range.end = end;
                }
                _ => self.points_draws.push(draw),
            }
        }

        // 5. Assign instance ranges: opaque batches first (casters first within each batch).
        let order_of = |key: &GeoKey, order: &[GeoKey]| {
            order.iter().position(|k| k == key).unwrap_or(usize::MAX)
        };
        opaque.sort_by_cached_key(|item| {
            (
                order_of(&item.key, &self.batch_order),
                !item.cast_shadow,
                item.pipeline.index(),
                item.tex,
            )
        });

        struct AssignedCaster {
            key: GeoKey,
            inst_idx: u32,
            cutout: Option<(MatTexKey, bool)>,
            frustum_culled: bool,
            world_aabb: Option<Aabb>,
        }
        let mut assigned_casters: Vec<AssignedCaster> = Vec::new();

        for item in &opaque {
            let Some(batch) = self.batches.get_mut(&item.key) else {
                continue;
            };
            let start = batch.instances.len() as u32;
            batch.instances.push(item.instance);
            if item.outlined {
                Self::push_outline_mesh_draw(&mut self.outline_mesh_draws, item.key, start);
            }
            if item.cast_shadow {
                assigned_casters.push(AssignedCaster {
                    key: item.key,
                    inst_idx: start,
                    cutout: item.cutout,
                    frustum_culled: item.frustum_culled,
                    world_aabb: item.world_aabb,
                });
            }
            let draw = MeshDraw {
                key: item.key,
                range: start..start + 1,
                pipeline: item.pipeline,
                tex: item.tex,
            };
            Self::push_mesh_draw(&mut self.opaque_draws, draw);
        }

        // 6a. Back-to-front screen-space refractive transmission sub-phase (Pass 2, before translucent).
        transmissive.sort_by(|a, b| b.depth.total_cmp(&a.depth).then(a.order.cmp(&b.order)));
        let mut shader_items = opaque_shaders;
        self.opaque_shader_count = shader_items.len();
        let mut skinned_items = opaque_skinned;
        self.opaque_skinned_count = skinned_items.len();
        for (idx, item) in skinned_items.iter().enumerate() {
            if item.outlined {
                Self::push_outline_skinned_draw(&mut self.outline_skinned_draws, idx);
            }
        }

        for item in transmissive {
            match item.kind {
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
                        tex: mesh.tex,
                    };
                    match self.transmissive_draws.last_mut() {
                        Some(TransmissiveDraw::Mesh(last))
                            if last.key == draw.key
                                && last.pipeline == draw.pipeline
                                && last.tex == draw.tex
                                && last.range.end == start =>
                        {
                            last.range.end = start + 1;
                        }
                        _ => self.transmissive_draws.push(TransmissiveDraw::Mesh(draw)),
                    }
                }
                TransmissiveKind::Skinned(skinned) => {
                    let index = skinned_items.len();
                    if skinned.outlined {
                        Self::push_outline_skinned_draw(&mut self.outline_skinned_draws, index);
                    }
                    skinned_items.push(*skinned);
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
        self.has_transmissive = !self.transmissive_draws.is_empty();

        // 6b. Back-to-front transparent phase (farthest first, stable index tie-break).
        sorted.sort_by(|a, b| b.depth.total_cmp(&a.depth).then(a.order.cmp(&b.order)));

        for item in sorted {
            match item.kind {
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
                        tex: mesh.tex,
                    };
                    match self.sorted_draws.last_mut() {
                        Some(SortedDraw::Mesh(last))
                            if last.key == draw.key
                                && last.pipeline == draw.pipeline
                                && last.tex == draw.tex
                                && last.range.end == start =>
                        {
                            last.range.end = start + 1;
                        }
                        _ => self.sorted_draws.push(SortedDraw::Mesh(draw)),
                    }
                }
                SortedKind::Skinned(skinned) => {
                    let index = skinned_items.len();
                    if skinned.outlined {
                        Self::push_outline_skinned_draw(&mut self.outline_skinned_draws, index);
                    }
                    skinned_items.push(*skinned);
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
                    let index = shader_items.len();
                    shader_items.push(shader);
                    match self.sorted_draws.last_mut() {
                        Some(SortedDraw::Shader(last)) if last.end == index => {
                            last.end = index + 1;
                        }
                        _ => self.sorted_draws.push(SortedDraw::Shader(index..index + 1)),
                    }
                }
                SortedKind::Sprite(instance, tex, additive, depth_write) => {
                    let start = self.sprite_instances.len() as u32;
                    self.sprite_instances.push(instance);
                    let draw = PrimDraw {
                        range: start..start + 1,
                        tex,
                        additive,
                        depth_write,
                    };
                    match self.sorted_draws.last_mut() {
                        Some(SortedDraw::Sprite(last))
                            if last.tex == tex
                                && last.additive == additive
                                && last.depth_write == depth_write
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
        let fit = caster_bounds.sphere().or_else(|| plane_bounds.sphere());
        let (lighting, shadow_frustums) = self.build_lighting(queue, scene, camera, fit);

        if self.shadow_count > 0 {
            offscreen_casters.sort_by_cached_key(|c| order_of(&c.key, &self.batch_order));
            for off in &offscreen_casters {
                let any_slot = (0..self.shadow_count).any(|slot| {
                    !off.frustum_culled
                        || off
                            .world_aabb
                            .is_none_or(|b| shadow_frustums[slot].intersects_aabb(&b))
                });
                if !any_slot {
                    continue;
                }
                let Some(batch) = self.batches.get_mut(&off.key) else {
                    continue;
                };
                let inst_idx = batch.instances.len() as u32;
                batch.instances.push(off.instance);
                assigned_casters.push(AssignedCaster {
                    key: off.key,
                    inst_idx,
                    cutout: off.cutout,
                    frustum_culled: off.frustum_culled,
                    world_aabb: off.world_aabb,
                });
            }

            assigned_casters
                .sort_by_cached_key(|c| (order_of(&c.key, &self.batch_order), c.inst_idx));
            for (slot, slot_frustum) in shadow_frustums.iter().enumerate().take(self.shadow_count) {
                let slot_list = &mut self.shadow_draws[slot];
                for caster in &assigned_casters {
                    let visible_in_slot = !caster.frustum_culled
                        || caster
                            .world_aabb
                            .is_none_or(|b| slot_frustum.intersects_aabb(&b));
                    if !visible_in_slot {
                        continue;
                    }
                    match slot_list.last_mut() {
                        Some(last)
                            if last.key == caster.key
                                && last.cutout == caster.cutout
                                && last.range.end == caster.inst_idx =>
                        {
                            last.range.end = caster.inst_idx + 1;
                        }
                        _ => slot_list.push(ShadowBatchDraw {
                            key: caster.key,
                            range: caster.inst_idx..caster.inst_idx + 1,
                            cutout: caster.cutout,
                        }),
                    }
                }
            }

            // Append off-camera skinned casters after all camera-visible skinned draws so camera
            // passes never draw them, while shadow passes draw any slot they intersect.
            for off_skin in offscreen_skinned_casters {
                let any_slot = (0..self.shadow_count).any(|slot| {
                    !off_skin.frustum_culled
                        || off_skin
                            .world_aabb
                            .is_none_or(|b| shadow_frustums[slot].intersects_aabb(&b))
                });
                if any_slot {
                    skinned_items.push(off_skin);
                }
            }

            for (slot, slot_frustum) in shadow_frustums.iter().enumerate().take(self.shadow_count) {
                let slot_list = &mut self.skinned_shadow_draws[slot];
                for (idx, item) in skinned_items.iter().enumerate() {
                    if !item.cast_shadow {
                        continue;
                    }
                    // Transparent skinned items sit in `opaque_skinned_count..` before offscreen
                    // opaque casters; their `cast_shadow` is gated to opaque items here.
                    if item.pipeline.blend != GpuBlendMode::Opaque {
                        continue;
                    }
                    let visible_in_slot = !item.frustum_culled
                        || item
                            .world_aabb
                            .is_none_or(|b| slot_frustum.intersects_aabb(&b));
                    if !visible_in_slot {
                        continue;
                    }
                    match slot_list.last_mut() {
                        Some(last) if last.end == idx => {
                            last.end = idx + 1;
                        }
                        _ => slot_list.push(idx..idx + 1),
                    }
                }
            }
        }

        // 8. Uploads (IBL cubemap bake/fetch, skybox preparation, transmission grab sizing, and mesh batches).
        if self.has_transmissive {
            let gw = (self.viewport[0].round() as u32).max(1);
            let gh = (self.viewport[1].round() as u32).max(1);
            self.transmission_grab.ensure_size(device, gw, gh);
        }
        let ibl_env = match scene.environment() {
            Some(cfg) => {
                let env = self.ibl_cache.get_or_bake(
                    device,
                    queue,
                    cfg.map.content_id(),
                    cfg.map.width(),
                    cfg.map.height(),
                    cfg.map.pixels(),
                );
                if cfg.render_skybox {
                    self.skybox.ensure_formats(device, self.formats);
                    self.skybox.prepare(
                        device,
                        queue,
                        camera,
                        env,
                        SkyboxParams::new()
                            .with_rotation_yaw(cfg.rotation_yaw)
                            .with_background_blur(cfg.background_blur)
                            .with_background_intensity(cfg.background_intensity)
                            .with_hdr_output(self.hdr_output),
                    );
                    self.skybox_active = true;
                }
                Some(env)
            }
            None => None,
        };
        let grab_view = self.has_transmissive.then(|| self.transmission_grab.view());

        let shadow_view = self.shadow_atlas.view_for_count(self.shadow_count);
        let shadow_sampler = self.shadow_atlas.sampler();
        for key in &self.batch_order {
            let Some(batch) = self.batches.get_mut(key) else {
                continue;
            };
            if batch.instances.is_empty() {
                continue;
            }
            let batch_lighting;
            let lighting_ref = if batch.bevel {
                batch_lighting = SceneLighting {
                    bevel: scene.box_bevel,
                    ..lighting.clone()
                };
                &batch_lighting
            } else {
                &lighting
            };
            batch.pass.upload_lit_ibl(
                device,
                queue,
                camera,
                lighting_ref,
                shadow_view,
                shadow_sampler,
                ibl_env,
                grab_view,
                &batch.instances,
            );
        }

        // Upload SkinnedMeshPass scene lighting & per-character joint palettes.
        if !skinned_items.is_empty() {
            let skin_calls: Vec<SkinnedDrawCall<'_>> = skinned_items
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
            self.skinned_pass.prepare_lit_ibl(
                device,
                queue,
                camera,
                &lighting,
                shadow_view,
                shadow_sampler,
                ibl_env,
                grab_view,
                &skin_calls,
            );
        } else {
            self.skinned_pass.prepare_lit_ibl(
                device,
                queue,
                camera,
                &lighting,
                shadow_view,
                shadow_sampler,
                ibl_env,
                grab_view,
                &[],
            );
        }

        let fog = scene.fog;
        self.lines.ensure_capacity(device, self.line_verts.len());
        self.lines.upload(queue, camera, fog, &self.line_verts);
        self.sprites
            .ensure_capacity(device, self.sprite_instances.len());
        self.sprites
            .upload(queue, camera, fog, &self.sprite_instances);
        self.points
            .ensure_capacity(device, self.point_instances.len());
        self.points
            .upload(queue, camera, self.viewport, fog, &self.point_instances);

        // Custom shader draws (opaque first, then transparent in sorted order).
        let (fog_color, fog_near, fog_far) = match fog {
            Some(f) => (f.color, f.near, f.far),
            None => (bg, 0.0, 0.0),
        };
        let relic_scene = RelicScene::from_camera(camera, fog_color, fog_near, fog_far, scene.time);
        let meshes = scene.meshes();
        let mut shader_tri_counts: Vec<u64> = Vec::with_capacity(shader_items.len());
        let calls: Vec<ShaderDrawCall<'_>> = shader_items
            .iter()
            .filter_map(|item| {
                let shader = meshes.get(item.entry_index)?.shader.as_ref()?;
                let (mesh_id, _, mesh) = &self.shader_meshes.get(&item.key)?.value;
                shader_tri_counts.push((mesh.indices.len() / 3) as u64);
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
        self.shader_pass
            .prepare(device, queue, &relic_scene, &calls);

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
        self.ribbons
            .ensure_capacity(device, self.ribbon_verts.len());
        self.ribbons.upload(queue, &self.ribbon_verts);

        self.evict_stale();

        // 9. Finalize exact RenderStats across shadow + main passes.
        self.finalize_stats(&lighting, &skinned_items, &shader_tri_counts);
    }

    fn finalize_stats(
        &mut self,
        lighting: &SceneLighting,
        skinned_items: &[SkinnedItem],
        shader_tri_counts: &[u64],
    ) {
        let mut draw_calls = 0_u32;
        let mut triangles = 0_u64;

        let batch_tris = |key: &GeoKey, batches: &HashMap<GeoKey, GeoBatch>| -> u64 {
            batches
                .get(key)
                .map_or(0, |b| (b.mesh.indices.len() / 3) as u64)
        };

        // Shadow pass draw calls & triangles.
        for slot in 0..self.shadow_count {
            for d in &self.shadow_draws[slot] {
                let count = d.range.len() as u64;
                let tris = batch_tris(&d.key, &self.batches);
                if count > 0 && tris > 0 {
                    draw_calls = draw_calls.saturating_add(1);
                    triangles = triangles.saturating_add(tris * count);
                }
            }
            for range in &self.skinned_shadow_draws[slot] {
                for item in skinned_items.get(range.clone()).unwrap_or(&[]) {
                    if item.tri_count > 0 {
                        draw_calls = draw_calls.saturating_add(1);
                        triangles = triangles.saturating_add(item.tri_count);
                    }
                }
            }
        }

        // Opaque camera-pass draws.
        for d in &self.opaque_draws {
            let count = d.range.len() as u64;
            let tris = batch_tris(&d.key, &self.batches);
            if count > 0 && tris > 0 {
                draw_calls = draw_calls.saturating_add(1);
                triangles = triangles.saturating_add(tris * count);
            }
        }
        for item in skinned_items.iter().take(self.opaque_skinned_count) {
            if item.tri_count > 0 {
                draw_calls = draw_calls.saturating_add(1);
                triangles = triangles.saturating_add(item.tri_count);
            }
        }
        for &tris in shader_tri_counts.iter().take(self.opaque_shader_count) {
            if tris > 0 {
                draw_calls = draw_calls.saturating_add(1);
                triangles = triangles.saturating_add(tris);
            }
        }
        draw_calls = draw_calls.saturating_add(self.opaque_line_draws.len() as u32);
        if self.skybox_active {
            draw_calls = draw_calls.saturating_add(1);
            triangles = triangles.saturating_add(1);
        }

        // Back-to-front sorted refractive transmission draws.
        for draw in &self.transmissive_draws {
            match draw {
                TransmissiveDraw::Mesh(d) => {
                    let count = d.range.len() as u64;
                    let tris = batch_tris(&d.key, &self.batches);
                    if count > 0 && tris > 0 {
                        draw_calls = draw_calls.saturating_add(1);
                        triangles = triangles.saturating_add(tris * count);
                    }
                }
                TransmissiveDraw::Skinned(range) => {
                    for item in skinned_items.get(range.clone()).unwrap_or(&[]) {
                        if item.tri_count > 0 {
                            draw_calls = draw_calls.saturating_add(1);
                            triangles = triangles.saturating_add(item.tri_count);
                        }
                    }
                }
            }
        }

        // Back-to-front sorted transparent draws.
        for draw in &self.sorted_draws {
            match draw {
                SortedDraw::Mesh(d) => {
                    let count = d.range.len() as u64;
                    let tris = batch_tris(&d.key, &self.batches);
                    if count > 0 && tris > 0 {
                        draw_calls = draw_calls.saturating_add(1);
                        triangles = triangles.saturating_add(tris * count);
                    }
                }
                SortedDraw::Skinned(range) => {
                    for item in skinned_items.get(range.clone()).unwrap_or(&[]) {
                        if item.tri_count > 0 {
                            draw_calls = draw_calls.saturating_add(1);
                            triangles = triangles.saturating_add(item.tri_count);
                        }
                    }
                }
                SortedDraw::Shader(range) => {
                    for &tris in shader_tri_counts.get(range.clone()).unwrap_or(&[]) {
                        if tris > 0 {
                            draw_calls = draw_calls.saturating_add(1);
                            triangles = triangles.saturating_add(tris);
                        }
                    }
                }
                SortedDraw::Sprite(prim) => {
                    let count = prim.range.len() as u64;
                    if count > 0 {
                        draw_calls = draw_calls.saturating_add(1);
                        triangles = triangles.saturating_add(count * 2);
                    }
                }
            }
        }

        draw_calls = draw_calls.saturating_add(self.transparent_line_draws.len() as u32);
        for d in &self.points_draws {
            let count = d.range.len() as u64;
            if count > 0 {
                draw_calls = draw_calls.saturating_add(1);
                triangles = triangles.saturating_add(count * 2);
            }
        }
        if !self.ribbon_verts.is_empty() {
            draw_calls = draw_calls.saturating_add(1);
            triangles = triangles.saturating_add((self.ribbon_verts.len() / 3) as u64);
        }

        self.stats.draw_calls = draw_calls;
        self.stats.triangles = triangles;
        self.stats.active_lights = lighting.lights.len().min(MAX_LIGHTS) as u32;
        self.stats.shadow_tiles = self.shadow_count as u32;
        self.stats.particles = self.point_instances.len() as u32;
        self.stats.sprites = self.sprite_instances.len() as u32;
        self.stats.lines = (self.line_verts.len() / 2) as u32;
        self.stats.cached_batches = self.batches.len() as u32;
        self.stats.cached_textures = self.textures.map.len() as u32;
    }

    fn reset_frame_state(&mut self) {
        for batch in self.batches.values_mut() {
            batch.instances.clear();
        }
        self.batch_order.clear();
        self.opaque_draws.clear();
        self.opaque_skinned_count = 0;
        self.opaque_shader_count = 0;
        self.transmissive_draws.clear();
        self.sorted_draws.clear();
        self.outline_mesh_draws.clear();
        self.outline_skinned_draws.clear();
        self.skybox_active = false;
        self.has_transmissive = false;
        self.opaque_line_draws.clear();
        self.transparent_line_draws.clear();
        self.points_draws.clear();
        self.line_verts.clear();
        self.sprite_instances.clear();
        self.point_instances.clear();
        self.ribbon_verts.clear();
        self.shadow_count = 0;
        for s in &mut self.shadow_draws {
            s.clear();
        }
        for s in &mut self.skinned_shadow_draws {
            s.clear();
        }
        self.stats = RenderStats::default();
    }

    fn instance_for_material(
        m: &StandardMaterial,
        receive_shadow: bool,
        pos: Vec3,
        scale: Vec3,
        rot: Quat,
    ) -> InstanceData {
        InstanceData::new(pos, scale, rot, m.color)
            .with_material(*m)
            .with_opacity(m.opacity)
            .with_normal_scale(if m.normal_map.is_some() {
                m.normal_scale
            } else {
                0.0
            })
            .with_uv_transform(m.uv_scale, m.uv_offset)
            .with_receive_shadow(receive_shadow)
            .with_clearcoat(m.clearcoat, m.clearcoat_roughness)
            .with_transmission(m.transmission, m.ior, m.thickness)
            .with_sheen(m.sheen, m.sheen_roughness, m.sheen_color)
            .with_ao_intensity(m.ao_intensity)
            .with_alpha_cutoff(m.alpha_cutoff)
    }

    /// Evaluates or retrieves cached morph-deformed [`MeshData`] for `entry`, avoiding CPU
    /// recomputation on frames where `entry.morph_generation` has not changed.
    fn resolve_morphed_mesh(
        &mut self,
        entry: &MeshEntry,
        frame: u64,
    ) -> Option<(u64, Arc<MeshData>)> {
        if !entry.has_active_morphs() {
            return None;
        }
        if let Some(cached) = self.morphed_meshes.get_mut(&entry.node)
            && cached.value.generation == entry.morph_generation
        {
            cached.last_used = frame;
            return Some((cached.value.generation, Arc::clone(&cached.value.mesh)));
        }
        let morphed = Arc::new(entry.morphed_mesh_data()?);
        self.morphed_meshes.insert(
            entry.node,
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
    ) {
        let formats = self.formats;
        let batch = self.batches.entry(key).or_insert_with(|| {
            let mesh = base_mesh(geometry);
            GeoBatch {
                pass: InstancedMeshPass::new(device, formats, &mesh, 64),
                mesh,
                instances: Vec::new(),
                bevel: key == GeoKey::Box,
                last_used: frame,
            }
        });
        batch.last_used = frame;
        if !self.batch_order.contains(&key) {
            self.batch_order.push(key);
        }
    }

    fn ensure_morphed_batch(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        key: GeoKey,
        morphed_mesh: &Arc<MeshData>,
        generation: u64,
        frame: u64,
    ) {
        let _ = generation;
        let formats = self.formats;
        match self.batches.get_mut(&key) {
            Some(batch) => {
                if !Arc::ptr_eq(&batch.mesh, morphed_mesh) {
                    batch.pass.update_vertices(device, queue, morphed_mesh);
                    batch.mesh = Arc::clone(morphed_mesh);
                }
                batch.last_used = frame;
            }
            None => {
                let pass = InstancedMeshPass::new(device, formats, morphed_mesh, 4);
                self.batches.insert(
                    key,
                    GeoBatch {
                        pass,
                        mesh: Arc::clone(morphed_mesh),
                        instances: Vec::new(),
                        bevel: false,
                        last_used: frame,
                    },
                );
            }
        }
        if !self.batch_order.contains(&key) {
            self.batch_order.push(key);
        }
    }

    fn ensure_skinned_mesh(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        entry: &SkinnedMeshEntry,
        frame: u64,
    ) -> (u64, u64) {
        let base_ptr = Arc::as_ptr(&entry.base_mesh) as usize;
        let tri_count = (entry.base_mesh.indices.len() / 3) as u64;

        if let Some(cached) = self.skinned_meshes.get_mut(&entry.node) {
            cached.last_used = frame;
            let mesh_id = cached.value.mesh_id;
            if cached.value.base_ptr != base_ptr {
                entry.evaluate_morphed_vertices(&mut self.morph_scratch);
                let gpu_verts: Vec<GpuSkinVertex> = self
                    .morph_scratch
                    .iter()
                    .enumerate()
                    .map(|(i, v)| {
                        let j = entry.joints.get(i).copied().unwrap_or([0; 4]);
                        let w = entry
                            .weights
                            .get(i)
                            .copied()
                            .unwrap_or([1.0, 0.0, 0.0, 0.0]);
                        GpuSkinVertex::new(v.pos, v.normal, v.uv, j, w)
                    })
                    .collect();
                self.skinned_pass.upload_mesh(
                    device,
                    mesh_id,
                    &gpu_verts,
                    &entry.base_mesh.indices,
                );
                cached.value.base_ptr = base_ptr;
                cached.value.morph_generation = entry.morph_generation;
                cached.value.tri_count = tri_count;
            } else if cached.value.morph_generation != entry.morph_generation {
                entry.evaluate_morphed_vertices(&mut self.morph_scratch);
                let gpu_verts: Vec<GpuSkinVertex> = self
                    .morph_scratch
                    .iter()
                    .enumerate()
                    .map(|(i, v)| {
                        let j = entry.joints.get(i).copied().unwrap_or([0; 4]);
                        let w = entry
                            .weights
                            .get(i)
                            .copied()
                            .unwrap_or([1.0, 0.0, 0.0, 0.0]);
                        GpuSkinVertex::new(v.pos, v.normal, v.uv, j, w)
                    })
                    .collect();
                self.skinned_pass
                    .update_mesh_vertices(device, queue, mesh_id, &gpu_verts);
                cached.value.morph_generation = entry.morph_generation;
            }
            return (mesh_id, cached.value.tri_count);
        }

        let mesh_id = self.next_skinned_mesh_id;
        self.next_skinned_mesh_id += 1;
        if entry.has_active_morphs() {
            entry.evaluate_morphed_vertices(&mut self.morph_scratch);
            let gpu_verts: Vec<GpuSkinVertex> = self
                .morph_scratch
                .iter()
                .enumerate()
                .map(|(i, v)| {
                    let j = entry.joints.get(i).copied().unwrap_or([0; 4]);
                    let w = entry
                        .weights
                        .get(i)
                        .copied()
                        .unwrap_or([1.0, 0.0, 0.0, 0.0]);
                    GpuSkinVertex::new(v.pos, v.normal, v.uv, j, w)
                })
                .collect();
            self.skinned_pass
                .upload_mesh(device, mesh_id, &gpu_verts, &entry.base_mesh.indices);
        } else {
            self.skinned_pass.upload_mesh_data(
                device,
                mesh_id,
                &entry.base_mesh,
                &entry.joints,
                &entry.weights,
            );
        }
        self.skinned_meshes.insert(
            entry.node,
            Cached::new(
                CachedSkinGpu {
                    mesh_id,
                    base_ptr,
                    morph_generation: entry.morph_generation,
                    tri_count,
                },
                frame,
            ),
        );
        (mesh_id, tri_count)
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
        match self.shader_meshes.get_mut(&key) {
            Some(cached) => {
                cached.last_used = frame;
                if cached.value.1 != generation {
                    let id = cached.value.0;
                    self.shader_pass.upload_mesh(device, id, morphed_mesh);
                    cached.value.1 = generation;
                    cached.value.2 = Arc::clone(morphed_mesh);
                }
            }
            None => {
                let id = self.next_shader_mesh_id;
                self.next_shader_mesh_id += 1;
                self.shader_pass.upload_mesh(device, id, morphed_mesh);
                self.shader_meshes.insert(
                    key,
                    Cached::new((id, generation, Arc::clone(morphed_mesh)), frame),
                );
            }
        }
    }

    fn resolve_material_textures(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene,
        material: &StandardMaterial,
        frame: u64,
    ) -> MatTexKey {
        let ids = [
            material.albedo_map,
            material.normal_map,
            material.roughness_map,
            material.emissive_map,
            material.ao_map,
        ];
        let mut tex = NO_TEXTURES;
        for (slot, id) in tex.iter_mut().zip(ids) {
            *slot = self.textures.resolve(device, queue, scene, id, frame);
        }
        if tex == NO_TEXTURES {
            return tex;
        }
        let textures = &self.textures;
        let defaults = &self.material_defaults;
        let entry = self.material_bgs.entry(tex).or_insert_with(|| {
            let sampler = tex
                .iter()
                .find_map(|k| textures.get(*k))
                .map(GpuTexture2D::sampler);
            let view = |i: usize| textures.get(tex[i]).map(GpuTexture2D::view);
            Cached::new(
                defaults.create_physical_material_bind_group(
                    device,
                    sampler,
                    view(0),
                    view(1),
                    view(2),
                    view(3),
                    view(4),
                ),
                frame,
            )
        });
        entry.last_used = frame;
        tex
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
        let (map, bind) = if sprite {
            (
                &mut self.sprite_bgs,
                &self.sprites as &dyn PrimTextureBinder,
            )
        } else {
            (&mut self.points_bgs, &self.points as &dyn PrimTextureBinder)
        };
        let entry = map.entry(key).or_insert_with(|| {
            Cached::new(bind.bind(device, texture.view(), texture.sampler()), frame)
        });
        entry.last_used = frame;
    }

    fn push_wireframe(
        &mut self,
        geometry: &Geometry,
        material: &StandardMaterial,
        key: GeoKey,
        world: Mat4,
        frame: u64,
    ) {
        let cached = self
            .edge_cache
            .entry(key)
            .or_insert_with(|| Cached::new(Arc::from(base_mesh(geometry).unique_edges()), frame));
        cached.last_used = frame;
        let edges = Arc::clone(&cached.value);
        self.emit_wireframe_edges(
            &edges,
            material,
            world * Mat4::from_scale(base_scale(geometry)),
        );
    }

    fn push_mesh_data_wireframe(
        &mut self,
        mesh: &MeshData,
        material: &StandardMaterial,
        world: Mat4,
        scale: Vec3,
    ) {
        let edges = mesh.unique_edges();
        self.emit_wireframe_edges(&edges, material, world * Mat4::from_scale(scale));
    }

    fn emit_wireframe_edges(&mut self, edges: &[[Vec3; 2]], m: &StandardMaterial, transform: Mat4) {
        let color = [m.color[0], m.color[1], m.color[2], m.opacity];
        let start = self.line_verts.len() as u32;
        self.line_verts.reserve(edges.len() * 2);
        for [a, b] in edges {
            self.line_verts
                .push(LineVertex::new(transform.transform_point3(*a), color));
            self.line_verts
                .push(LineVertex::new(transform.transform_point3(*b), color));
        }
        let end = self.line_verts.len() as u32;
        let (blend, depth_write) = if m.is_transparent() {
            let blend = if m.blend_mode == BlendMode::Additive {
                LineBlend::Additive
            } else {
                LineBlend::Alpha
            };
            (blend, m.depth_write)
        } else {
            (LineBlend::Opaque, true)
        };
        Self::push_line_draw(
            &mut self.opaque_line_draws,
            &mut self.transparent_line_draws,
            start..end,
            blend,
            depth_write,
        );
    }

    fn push_line_draw(
        opaque: &mut Vec<LineDraw>,
        transparent: &mut Vec<LineDraw>,
        range: Range<u32>,
        blend: LineBlend,
        depth_write: bool,
    ) {
        if range.is_empty() {
            return;
        }
        let list = if blend == LineBlend::Opaque {
            opaque
        } else {
            transparent
        };
        match list.last_mut() {
            Some(last)
                if last.range.end == range.start
                    && last.blend == blend
                    && last.depth_write == depth_write =>
            {
                last.range.end = range.end;
            }
            _ => list.push(LineDraw {
                range,
                blend,
                depth_write,
            }),
        }
    }

    fn push_mesh_draw(list: &mut Vec<MeshDraw>, draw: MeshDraw) {
        match list.last_mut() {
            Some(last)
                if last.key == draw.key
                    && last.pipeline == draw.pipeline
                    && last.tex == draw.tex
                    && last.range.end == draw.range.start =>
            {
                last.range.end = draw.range.end;
            }
            _ => list.push(draw),
        }
    }

    fn push_outline_mesh_draw(list: &mut Vec<(GeoKey, Range<u32>)>, key: GeoKey, inst_idx: u32) {
        match list.last_mut() {
            Some((last_key, last_range)) if *last_key == key && last_range.end == inst_idx => {
                last_range.end = inst_idx + 1;
            }
            _ => list.push((key, inst_idx..inst_idx + 1)),
        }
    }

    fn push_outline_skinned_draw(list: &mut Vec<Range<usize>>, idx: usize) {
        match list.last_mut() {
            Some(last) if last.end == idx => {
                last.end = idx + 1;
            }
            _ => list.push(idx..idx + 1),
        }
    }

    /// Builds [`SceneLighting`] for `scene`, assigning shadow-atlas slots (and uploading their
    /// light matrices to both [`ShadowPass`] and [`SkinnedMeshPass`]) for up to
    /// [`MAX_SHADOW_MAPS`] shadow-casting directional (single or `1..=4` CSM cascades), spot, and
    /// 6-face omnidirectional point lights.
    fn build_lighting(
        &mut self,
        queue: &wgpu::Queue,
        scene: &Scene,
        camera: &Camera,
        fit: Option<(Vec3, f32)>,
    ) -> (SceneLighting, [Frustum; MAX_SHADOW_MAPS]) {
        let (fog_color, fog_near, fog_far) = match scene.fog {
            Some(f) => (f.color, f.near, f.far),
            None => (scene.background, 0.0, 0.0),
        };
        let mut lighting = SceneLighting {
            ambient_color: scene.ambient_light.color,
            ambient_intensity: scene.ambient_light.intensity,
            environment_intensity: scene.environment_intensity,
            rim_intensity: 0.45 * scene.environment_intensity,
            bevel: 0.0,
            fog_color,
            fog_near,
            fog_far,
            lights: Vec::with_capacity(MAX_LIGHTS),
            shadow_atlas_size: self.shadow_atlas.size() as f32,
            hdr_output: self.hdr_output,
            ..SceneLighting::default()
        };
        if let Some(cfg) = scene.environment() {
            lighting = lighting.with_ibl(
                (cfg.intensity * scene.environment_intensity).max(0.0),
                cfg.rotation_yaw,
            );
        }
        let mut assignments: Vec<ShadowAssignment> = Vec::new();

        // Shadow-capable lights first so truncation at `MAX_LIGHTS` never drops a caster;
        // zero-intensity lights are skipped so active_lights reflects live contributors.
        let directionals =
            std::iter::once(&scene.directional_light).chain(scene.extra_directional_lights());
        for light in directionals {
            if light.intensity <= 0.0 {
                continue;
            }
            if lighting.lights.len() >= MAX_LIGHTS {
                break;
            }
            let mut gpu_light =
                GpuLight::directional(light.direction, light.color, light.intensity);
            if let Some((center, radius)) = fit
                && Self::casts(light)
                && assignments.len() < MAX_SHADOW_MAPS
            {
                let avail = MAX_SHADOW_MAPS - assignments.len();
                let requested_csm = (light.csm_cascades as usize).clamp(1, 4);
                let k = requested_csm.min(avail);
                let first_slot = assignments.len();
                if light.csm_cascades > 1 && k > 1 {
                    let (matrices, splits) = csm_directional_matrices(
                        light.direction,
                        camera,
                        k,
                        light.csm_max_distance,
                        0.65,
                    );
                    lighting = lighting.with_csm_splits(splits);
                    for vp in matrices {
                        assignments.push(ShadowAssignment {
                            view_proj: vp,
                            bias: light.shadow_bias,
                        });
                    }
                    gpu_light = gpu_light.with_csm_shadow_slots(first_slot, k);
                } else {
                    let radius = if light.shadow_extent > 0.0 {
                        light.shadow_extent
                    } else {
                        radius.max(MIN_SHADOW_RADIUS)
                    };
                    assignments.push(ShadowAssignment {
                        view_proj: directional_shadow_matrix(light.direction, center, radius),
                        bias: light.shadow_bias,
                    });
                    gpu_light = gpu_light.with_shadow_slot(first_slot);
                }
            }
            lighting.lights.push(gpu_light);
        }
        for light in scene.spot_lights() {
            if light.intensity <= 0.0 {
                continue;
            }
            if lighting.lights.len() >= MAX_LIGHTS {
                break;
            }
            let mut gpu_light = GpuLight::spot(
                light.position,
                light.direction,
                light.color,
                light.intensity,
                light.range,
                light.inner_angle,
                light.outer_angle,
            );
            if fit.is_some() && light.cast_shadow && assignments.len() < MAX_SHADOW_MAPS {
                let slot = assignments.len();
                assignments.push(ShadowAssignment {
                    view_proj: spot_shadow_matrix(
                        light.position,
                        light.direction,
                        light.outer_angle,
                        SPOT_SHADOW_NEAR,
                        light.range.max(1.0),
                    ),
                    bias: light.shadow_bias,
                });
                gpu_light = gpu_light.with_shadow_slot(slot);
            }
            lighting.lights.push(gpu_light);
        }

        // Shadow-casting point lights first, followed by unshadowed point lights.
        for want_shadow in [true, false] {
            for light in scene.point_lights() {
                if light.cast_shadow != want_shadow || light.intensity <= 0.0 {
                    continue;
                }
                if lighting.lights.len() >= MAX_LIGHTS {
                    break;
                }
                let mut gpu_light =
                    GpuLight::point(light.position, light.color, light.intensity, light.range);
                if want_shadow && fit.is_some() && assignments.len() + 6 <= MAX_SHADOW_MAPS {
                    let first_slot = assignments.len();
                    let far = if light.range > 0.0 {
                        light.range.max(1.0)
                    } else {
                        32.0
                    };
                    for vp in point_light_shadow_matrices(light.position, 0.12, far) {
                        assignments.push(ShadowAssignment {
                            view_proj: vp,
                            bias: light.shadow_bias,
                        });
                    }
                    gpu_light = gpu_light.with_point_shadow_slots(first_slot);
                }
                lighting.lights.push(gpu_light);
            }
        }

        if let Some(hemi) = scene.hemisphere_light
            && hemi.intensity > 0.0
            && lighting.lights.len() < MAX_LIGHTS
        {
            lighting.lights.push(GpuLight::hemisphere(
                hemi.up,
                hemi.sky_color,
                hemi.ground_color,
                hemi.intensity,
            ));
        }

        let mut shadow_frustums = [Frustum::from_view_proj(Mat4::IDENTITY); MAX_SHADOW_MAPS];
        let count = assignments.len();
        for (slot, a) in assignments.iter().enumerate() {
            lighting.shadows[slot] =
                self.shadow_atlas
                    .slot_descriptor(slot, count, a.view_proj, a.bias);
            self.shadow_pass.upload_slot(queue, slot, a.view_proj);
            self.skinned_pass
                .upload_shadow_slot(queue, slot, a.view_proj);
            shadow_frustums[slot] = Frustum::from_view_proj(a.view_proj);
        }
        lighting.shadow_count = count as u32;
        self.shadow_count = count;
        (lighting, shadow_frustums)
    }

    fn casts(light: &DirectionalLight) -> bool {
        light.cast_shadow && light.intensity > 0.0
    }

    fn evict_stale(&mut self) {
        let frame = self.frame;
        let fresh = |last_used: u64| last_used + EVICT_AFTER_FRAMES >= frame;
        self.batches
            .retain(|key, b| key.is_persistent() || fresh(b.last_used));
        self.morphed_meshes.retain(|_, m| fresh(m.last_used));
        let skinned_pass = &mut self.skinned_pass;
        self.skinned_meshes.retain(|_, s| {
            let keep = fresh(s.last_used);
            if !keep {
                skinned_pass.remove_mesh(s.value.mesh_id);
            }
            keep
        });
        self.textures.map.retain(|_, t| fresh(t.last_used));
        self.material_bgs.retain(|_, b| fresh(b.last_used));
        self.sprite_bgs.retain(|_, b| fresh(b.last_used));
        self.points_bgs.retain(|_, b| fresh(b.last_used));
        self.edge_cache.retain(|_, e| fresh(e.last_used));
        let shader_pass = &mut self.shader_pass;
        self.shader_meshes.retain(|_, m| {
            let keep = fresh(m.last_used);
            if !keep {
                shader_pass.remove_mesh(m.value.0);
            }
            keep
        });
    }

    /// Records the shadow-atlas depth pass for the prepared frame onto `encoder` (a no-op when
    /// no light casts shadows), rendering both instanced static/LOD/morphed casters and
    /// [`SkinnedMeshPass`] skeletal casters culled per shadow slot.
    ///
    /// [`Self::encode_into`] calls this automatically; when driving [`Self::prepare`] +
    /// [`Self::draw`] yourself, call it on the frame encoder *before* beginning the render pass
    /// that calls [`Self::draw`].
    pub fn encode_shadows(&mut self, encoder: &mut wgpu::CommandEncoder) {
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum ActiveShadowPipe {
            None,
            DepthOnly,
            Cutout(bool),
        }

        self.shadow_atlas.ensure_dummy_cleared(encoder);
        let count = self.shadow_count;
        if count == 0 {
            return;
        }
        let mut pass = self.shadow_atlas.begin_pass(encoder);
        for slot in 0..count {
            self.shadow_atlas.set_tile_viewport(&mut pass, slot, count);
            if !self.shadow_draws[slot].is_empty() {
                let slot_bg = self.shadow_pass.slot_bind_group(slot);
                let mut active_pipe = ActiveShadowPipe::None;
                for draw in &self.shadow_draws[slot] {
                    let Some(batch) = self.batches.get(&draw.key) else {
                        continue;
                    };
                    if let Some((tex, double_sided)) = draw.cutout {
                        if active_pipe != ActiveShadowPipe::Cutout(double_sided) {
                            self.shadow_pass
                                .bind_cutout_pipeline(&mut pass, double_sided);
                            active_pipe = ActiveShadowPipe::Cutout(double_sided);
                        }
                        let mat_bg = self.material_bgs.get(&tex).map(|c| &c.value);
                        batch.pass.draw_shadow_cutout(
                            &mut pass,
                            slot_bg,
                            mat_bg,
                            draw.range.clone(),
                        );
                    } else {
                        if active_pipe != ActiveShadowPipe::DepthOnly {
                            self.shadow_pass.bind_pipeline(&mut pass);
                            active_pipe = ActiveShadowPipe::DepthOnly;
                        }
                        batch
                            .pass
                            .draw_shadow(&mut pass, slot_bg, draw.range.clone());
                    }
                }
            }
            for range in &self.skinned_shadow_draws[slot] {
                self.skinned_pass
                    .draw_shadow_range(&mut pass, slot, range.clone());
            }
        }
    }

    fn draw_mesh(&self, pass: &mut wgpu::RenderPass<'_>, draw: &MeshDraw) {
        let Some(batch) = self.batches.get(&draw.key) else {
            return;
        };
        let material_bg = self.material_bgs.get(&draw.tex).map(|c| &c.value);
        batch
            .pass
            .draw_styled(pass, draw.pipeline, material_bg, draw.range.clone());
    }

    fn draw_lines(&self, pass: &mut wgpu::RenderPass<'_>, draws: &[LineDraw]) {
        for d in draws {
            self.lines
                .draw_range(pass, d.range.clone(), d.blend, d.depth_write);
        }
    }

    fn draw_opaque_phase(&self, pass: &mut wgpu::RenderPass<'_>) {
        for draw in &self.opaque_draws {
            self.draw_mesh(pass, draw);
        }
        self.skinned_pass
            .draw_range(pass, 0..self.opaque_skinned_count);
        self.shader_pass
            .draw_range(pass, 0..self.opaque_shader_count);
        self.draw_lines(pass, &self.opaque_line_draws);
        if self.skybox_active {
            self.skybox.draw(pass);
        }
    }

    fn draw_transmissive_and_transparent_phase(&self, pass: &mut wgpu::RenderPass<'_>) {
        for draw in &self.transmissive_draws {
            match draw {
                TransmissiveDraw::Mesh(mesh) => self.draw_mesh(pass, mesh),
                TransmissiveDraw::Skinned(range) => {
                    self.skinned_pass.draw_range(pass, range.clone());
                }
            }
        }

        for draw in &self.sorted_draws {
            match draw {
                SortedDraw::Mesh(mesh) => self.draw_mesh(pass, mesh),
                SortedDraw::Skinned(range) => self.skinned_pass.draw_range(pass, range.clone()),
                SortedDraw::Shader(range) => self.shader_pass.draw_range(pass, range.clone()),
                SortedDraw::Sprite(sprite) => {
                    let bg = sprite
                        .tex
                        .and_then(|k| self.sprite_bgs.get(&k))
                        .map(|c| &c.value);
                    self.sprites.draw_range(
                        pass,
                        sprite.range.clone(),
                        bg,
                        sprite.additive,
                        sprite.depth_write,
                    );
                }
            }
        }

        self.draw_lines(pass, &self.transparent_line_draws);
        for draw in &self.points_draws {
            let bg = draw
                .tex
                .and_then(|k| self.points_bgs.get(&k))
                .map(|c| &c.value);
            self.points.draw_range(
                pass,
                draw.range.clone(),
                bg,
                draw.additive,
                draw.depth_write,
            );
        }
        self.ribbons.draw(pass, &self.camera_binding);
    }

    /// Records all prepared draws into `pass`: opaque meshes, opaque skinned meshes, opaque custom
    /// shaders, opaque lines, and optional HDR [`SkyboxPass`], then back-to-front transmissive and
    /// transparent draws, translucent lines, point clouds, and ribbons (call [`Self::prepare`] and
    /// [`Self::encode_shadows`] first).
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>) {
        self.draw_opaque_phase(pass);
        self.draw_transmissive_and_transparent_phase(pass);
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
        self.ensure_formats(device, target.formats());
        self.set_viewport_size(target.width(), target.height());
        self.prepare(device, queue, scene, camera);
        self.encode_shadows(encoder);
        let clear = wgpu::Color {
            r: f64::from(scene.background[0]),
            g: f64::from(scene.background[1]),
            b: f64::from(scene.background[2]),
            a: 1.0,
        };
        if self.has_transmissive {
            {
                let mut pass = target.begin_with_msaa_store(encoder, clear, true);
                self.draw_opaque_phase(&mut pass);
            }
            self.transmission_grab
                .capture_target(device, queue, encoder, target);
            {
                let mut pass = target.begin_load(encoder);
                self.draw_transmissive_and_transparent_phase(&mut pass);
                custom_draws(self, &mut pass);
            }
        } else {
            let mut pass = target.begin(encoder, clear);
            self.draw(&mut pass);
            custom_draws(self, &mut pass);
        }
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

    fn encode_outline_mask_if_needed(
        &self,
        composer: &EffectComposer,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        scene: &Scene,
        camera: &Camera,
    ) -> bool {
        if !composer.config().outline.enabled || scene.outlined_nodes().is_empty() {
            return false;
        }
        if self.outline_mesh_draws.is_empty() && self.outline_skinned_draws.is_empty() {
            return false;
        }
        let outline_pipe = composer.outline_pipeline();
        outline_pipe.upload_camera(queue, camera);
        let mut mask_pass = composer.begin_outline_mask(encoder);
        for (key, range) in &self.outline_mesh_draws {
            if let Some(batch) = self.batches.get(key) {
                outline_pipe.draw_instanced(&mut mask_pass, &batch.pass, range.clone());
            }
        }
        for range in &self.outline_skinned_draws {
            self.skinned_pass
                .draw_outline_mask_range(outline_pipe, &mut mask_pass, range.clone());
        }
        true
    }

    /// Renders `scene` into `composer.hdr_target()` in linear HDR mode (`hdr_output = true`),
    /// stamps any visible [`Scene::outlined_nodes`] into `composer`'s silhouette mask, and
    /// executes `composer`'s SSAO, dual-filter HDR Bloom, Tone-Mapping, FXAA, and selection
    /// outline passes into `output_target` on `encoder`.
    pub fn encode_with_composer(
        &mut self,
        composer: &mut EffectComposer,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        scene: &Scene,
        camera: &Camera,
        output_target: &OffscreenTarget,
    ) {
        self.encode_with_composer_and_custom_draws(
            composer,
            device,
            queue,
            encoder,
            scene,
            camera,
            output_target,
            |_, _| {},
        );
    }

    /// Like [`Self::encode_with_composer`], invoking `custom_draws(renderer, &mut hdr_pass)` inside
    /// `composer.hdr_target()` before HDR post-processing (SSAO, Bloom, ToneMapping, FXAA, and
    /// selection outlines).
    pub fn encode_with_composer_and_custom_draws(
        &mut self,
        composer: &mut EffectComposer,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        scene: &Scene,
        camera: &Camera,
        output_target: &OffscreenTarget,
        custom_draws: impl FnOnce(&mut Self, &mut wgpu::RenderPass<'_>),
    ) {
        composer.ensure_size(device, output_target.width(), output_target.height());
        let prev_hdr = self.hdr_output;
        self.hdr_output = true;
        self.encode_into_with_custom_draws(
            device,
            queue,
            encoder,
            scene,
            camera,
            composer.hdr_target(),
            custom_draws,
        );
        self.hdr_output = prev_hdr;

        let stamped = self.encode_outline_mask_if_needed(composer, queue, encoder, scene, camera);
        let prev_outline = composer.config().outline.enabled;
        if prev_outline && !stamped {
            composer.config_mut().outline.enabled = false;
        }
        composer.encode_post(device, queue, encoder, camera, output_target);
        composer.config_mut().outline.enabled = prev_outline;
    }

    /// One-call HDR post-processed render: renders `scene` through `composer` (SSAO + HDR Bloom +
    /// Tone Mapping + FXAA) into `output_target` and submits to `queue`.
    pub fn render_with_composer(
        &mut self,
        composer: &mut EffectComposer,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene,
        camera: &Camera,
        output_target: &OffscreenTarget,
    ) {
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("relic-scene-composer"),
        });
        self.encode_with_composer(
            composer,
            device,
            queue,
            &mut encoder,
            scene,
            camera,
            output_target,
        );
        queue.submit([encoder.finish()]);
    }
}

/// Creates `@group(1)` texture bind groups for [`SpritePass`] and [`PointsPass`].
trait PrimTextureBinder {
    fn bind(
        &self,
        device: &wgpu::Device,
        view: &wgpu::TextureView,
        sampler: &wgpu::Sampler,
    ) -> wgpu::BindGroup;
}

impl PrimTextureBinder for SpritePass {
    fn bind(
        &self,
        device: &wgpu::Device,
        view: &wgpu::TextureView,
        sampler: &wgpu::Sampler,
    ) -> wgpu::BindGroup {
        self.bind_texture(device, view, sampler)
    }
}

impl PrimTextureBinder for PointsPass {
    fn bind(
        &self,
        device: &wgpu::Device,
        view: &wgpu::TextureView,
        sampler: &wgpu::Sampler,
    ) -> wgpu::BindGroup {
        self.bind_texture(device, view, sampler)
    }
}

/// Turnkey zero-copy 3D viewport for embedding Relic inside external [`wgpu`] UI compositors
/// (such as Rune) or windowed swapchains without any UI-framework dependency.
///
/// Owns a [`Renderer`], a [`BlitPass`], an optional HDR [`EffectComposer`], and a
/// lazily-allocated, auto-resizing `(`[`OffscreenTarget`]`, `[`BlitSource`]`)` pair — collapsing
/// resize checks, 4× MSAA resolve setup, HDR post-processing, bind-group rebinding, and format
/// preparation down to two calls per frame: [`Self::encode_frame`] before the host render pass and
/// [`Self::blit`] inside it.
#[derive(Debug)]
pub struct EmbeddedViewport {
    formats: TargetFormats,
    renderer: Renderer,
    blit: BlitPass,
    post_config: Option<PostProcessConfig>,
    composer: Option<EffectComposer>,
    surface: Option<(OffscreenTarget, BlitSource)>,
}

impl EmbeddedViewport {
    /// Creates an embedded 3D viewport using [`TargetFormats::default`] (4× MSAA + `Depth32Float`).
    pub fn new(device: &wgpu::Device) -> Self {
        Self::with_formats(device, TargetFormats::default())
    }

    /// Creates an embedded 3D viewport with explicit offscreen [`TargetFormats`].
    pub fn with_formats(device: &wgpu::Device, formats: TargetFormats) -> Self {
        Self {
            formats,
            renderer: Renderer::new(device, formats),
            blit: BlitPass::new(device),
            post_config: None,
            composer: None,
            surface: None,
        }
    }

    /// Offscreen [`TargetFormats`] used by this viewport.
    pub fn formats(&self) -> TargetFormats {
        self.formats
    }

    /// Active 3D scene pass [`TargetFormats`] (`Rgba16Float` HDR when [`Self::post_processing`] is
    /// `Some`, or [`Self::formats`] when rendering directly into the LDR offscreen target).
    ///
    /// Pass this to custom zero-copy GPU pipelines (such as `GpuParticleSystem` and
    /// `GpuSpringCloth`) drawn via [`Self::encode_frame_with_custom_draws`].
    #[inline]
    pub fn active_scene_formats(&self) -> TargetFormats {
        if self.post_config.is_some() {
            TargetFormats {
                color: wgpu::TextureFormat::Rgba16Float,
                depth: DEPTH_FORMAT,
                samples: self.formats.samples.clamp(1, 4),
            }
        } else {
            self.formats
        }
    }

    /// Exact [`RenderStats`] recorded during the most recently encoded frame.
    #[inline]
    pub fn stats(&self) -> RenderStats {
        self.renderer.stats()
    }

    /// Enables, updates, or disables (`None`) HDR post-processing ([`EffectComposer`]: SSAO, Bloom,
    /// ACES/AgX/Reinhard Tone Mapping, Exposure, and FXAA) on this viewport.
    pub fn set_post_processing(&mut self, config: Option<PostProcessConfig>) {
        self.post_config = config;
        if let (Some(cfg), Some(comp)) = (config, &mut self.composer) {
            comp.set_config(cfg);
        }
    }

    /// Active [`PostProcessConfig`] if HDR post-processing is enabled.
    #[inline]
    pub fn post_processing(&self) -> Option<&PostProcessConfig> {
        self.post_config.as_ref()
    }

    /// Mutable access to the active [`PostProcessConfig`] if HDR post-processing is enabled.
    #[inline]
    pub fn post_processing_mut(&mut self) -> Option<&mut PostProcessConfig> {
        self.post_config.as_mut()
    }

    /// Mutable access to the underlying [`Renderer`].
    pub fn renderer_mut(&mut self) -> &mut Renderer {
        &mut self.renderer
    }

    /// Currently allocated [`OffscreenTarget`], if at least one frame has been encoded.
    pub fn target(&self) -> Option<&OffscreenTarget> {
        self.surface.as_ref().map(|(t, _)| t)
    }

    /// Ensures the offscreen target is `(width, height)` (clamped to `>= 1`), reallocating and
    /// rebinding its [`BlitSource`] only when dimensions change.
    pub fn ensure_target(
        &mut self,
        device: &wgpu::Device,
        width: u32,
        height: u32,
    ) -> &OffscreenTarget {
        let (w, h) = (width.max(1), height.max(1));
        match &mut self.surface {
            Some((target, source)) => {
                if target.ensure_size(device, w, h) {
                    *source = self.blit.bind(device, target.resolve_view());
                }
            }
            None => {
                let target = OffscreenTarget::new(device, w, h, self.formats);
                let source = self.blit.bind(device, target.resolve_view());
                self.surface = Some((target, source));
            }
        }
        // Guaranteed `Some` immediately above.
        match &self.surface {
            Some((target, _)) => target,
            None => unreachable!(),
        }
    }

    /// Resizes the offscreen target if needed, prepares the [`BlitPass`] for `destination_format`,
    /// and records the 3D shadow + scene passes (plus HDR [`EffectComposer`] post-processing when
    /// [`Self::post_processing`] is `Some`) directly onto `encoder`.
    pub fn encode_frame(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        scene: &Scene,
        camera: &Camera,
        width: u32,
        height: u32,
        destination_format: wgpu::TextureFormat,
    ) {
        self.encode_frame_with_custom_draws(
            device,
            queue,
            encoder,
            scene,
            camera,
            (width, height),
            destination_format,
            |_, _| {},
        );
    }

    /// Like [`Self::encode_frame`], invoking `custom_draws(renderer, &mut pass)` inside the active
    /// 3D scene render pass (inside `EffectComposer::hdr_target()` when HDR post-processing is
    /// active, so custom draws participate in HDR Bloom, ToneMapping, FXAA, and [`Self::stats`]).
    pub fn encode_frame_with_custom_draws(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        scene: &Scene,
        camera: &Camera,
        size: (u32, u32),
        destination_format: wgpu::TextureFormat,
        custom_draws: impl FnOnce(&mut Renderer, &mut wgpu::RenderPass<'_>),
    ) {
        let (w, h) = (size.0.max(1), size.1.max(1));
        self.ensure_target(device, w, h);
        self.blit.prepare(device, destination_format);
        let Some((target, _)) = &self.surface else {
            return;
        };
        if let Some(cfg) = self.post_config {
            let samples = self.formats.samples;
            let composer = match &mut self.composer {
                Some(comp) => {
                    comp.set_samples(device, samples);
                    comp.ensure_size(device, w, h);
                    comp.set_config(cfg);
                    comp
                }
                None => self
                    .composer
                    .insert(EffectComposer::with_config(device, w, h, samples, cfg)),
            };
            self.renderer.encode_with_composer_and_custom_draws(
                composer,
                device,
                queue,
                encoder,
                scene,
                camera,
                target,
                custom_draws,
            );
        } else {
            self.renderer.encode_into_with_custom_draws(
                device,
                queue,
                encoder,
                scene,
                camera,
                target,
                custom_draws,
            );
        }
    }

    /// Composites the most recently encoded 3D frame into `rect = [x, y, w, h]` (physical pixels,
    /// top-left origin) of `pass` (`surface_size = [width, height]` physical pixels).
    ///
    /// Pass `encode_srgb = false` when `destination_format` is an `*Srgb` surface (hardware sRGB
    /// write) and `true` when writing linear floats into a non-sRGB surface that expects manual
    /// sRGB encoding (for example `site.srgb_blend` in Rune).
    pub fn blit(
        &self,
        queue: &wgpu::Queue,
        pass: &mut wgpu::RenderPass<'_>,
        rect: [f32; 4],
        surface_size: [f32; 2],
        destination_format: wgpu::TextureFormat,
        encode_srgb: bool,
    ) -> bool {
        let Some((_, source)) = &self.surface else {
            return false;
        };
        self.blit.draw(
            queue,
            pass,
            source,
            rect,
            surface_size,
            destination_format,
            encode_srgb,
        )
    }
}

#[derive(Debug)]
struct ViewportSlotEntry {
    viewport: EmbeddedViewport,
    last_used_frame: u64,
    rendered_in_current_frame: bool,
}

/// Multi-slot [`EmbeddedViewport`] manager for UI compositors (such as Rune) hosting multiple 3D
/// viewports (`slot: u32`) inside a single window (e.g. main 3D editor + material preview card +
/// minimap).
///
/// [`ViewportPool`] can be constructed before a [`wgpu::Device`] exists: per-slot GPU targets,
/// renderers, and HDR [`EffectComposer`]s are created lazily on first [`Self::encode_slot`] or
/// [`Self::viewport_mut`] call, inherit a default-on [`PostProcessConfig`] (overridable per slot),
/// evict idle slots automatically via [`Self::begin_frame`] + [`Self::evict_unused`], aggregate
/// [`RenderStats`] across active slots, and drop cleanly on [`Self::release_gpu`].
#[derive(Debug)]
pub struct ViewportPool {
    formats: TargetFormats,
    default_post_config: Option<PostProcessConfig>,
    slot_post_overrides: HashMap<u32, Option<PostProcessConfig>>,
    slots: HashMap<u32, ViewportSlotEntry>,
    frame: u64,
}

impl Default for ViewportPool {
    fn default() -> Self {
        Self::new()
    }
}

impl ViewportPool {
    /// Creates an empty viewport pool using [`TargetFormats::default`] and default-enabled HDR
    /// post-processing (`Some(PostProcessConfig::default())`).
    pub fn new() -> Self {
        Self::with_formats(TargetFormats::default())
    }

    /// Creates an empty viewport pool with explicit offscreen [`TargetFormats`] and default-enabled
    /// HDR post-processing (`Some(PostProcessConfig::default())`).
    pub fn with_formats(formats: TargetFormats) -> Self {
        Self {
            formats,
            default_post_config: Some(PostProcessConfig::default()),
            slot_post_overrides: HashMap::new(),
            slots: HashMap::new(),
            frame: 0,
        }
    }

    /// Offscreen [`TargetFormats`] used for newly created viewport slots.
    #[inline]
    pub fn formats(&self) -> TargetFormats {
        self.formats
    }

    /// Default [`PostProcessConfig`] inherited by slots without a per-slot override.
    #[inline]
    pub fn default_post_processing(&self) -> Option<&PostProcessConfig> {
        self.default_post_config.as_ref()
    }

    /// Sets or disables (`None`) the default HDR [`PostProcessConfig`] inherited by all slots that
    /// do not have an explicit [`Self::set_slot_post_processing`] override.
    pub fn set_default_post_processing(&mut self, config: Option<PostProcessConfig>) {
        self.default_post_config = config;
        for (&slot_id, entry) in &mut self.slots {
            if !self.slot_post_overrides.contains_key(&slot_id) {
                entry.viewport.set_post_processing(config);
            }
        }
    }

    /// Overrides HDR post-processing for `slot` (`Some(cfg)` to enable/customize, or `None` to
    /// disable post-processing on `slot` even when [`Self::default_post_processing`] is `Some`).
    pub fn set_slot_post_processing(&mut self, slot: u32, config: Option<PostProcessConfig>) {
        self.slot_post_overrides.insert(slot, config);
        if let Some(entry) = self.slots.get_mut(&slot) {
            entry.viewport.set_post_processing(config);
        }
    }

    /// Removes any per-slot post-processing override on `slot`, reverting it to
    /// [`Self::default_post_processing`].
    pub fn clear_slot_post_processing_override(&mut self, slot: u32) {
        self.slot_post_overrides.remove(&slot);
        let fallback = self.default_post_config;
        if let Some(entry) = self.slots.get_mut(&slot) {
            entry.viewport.set_post_processing(fallback);
        }
    }

    /// Effective [`PostProcessConfig`] currently configured for `slot`.
    #[inline]
    pub fn slot_post_processing(&self, slot: u32) -> Option<PostProcessConfig> {
        self.slot_post_overrides
            .get(&slot)
            .copied()
            .unwrap_or(self.default_post_config)
    }

    /// Number of GPU-allocated viewport slots currently held in the pool.
    #[inline]
    pub fn slot_count(&self) -> usize {
        self.slots.len()
    }

    /// Returns `true` if `slot` currently holds an allocated [`EmbeddedViewport`].
    #[inline]
    pub fn has_slot(&self, slot: u32) -> bool {
        self.slots.contains_key(&slot)
    }

    /// Read-only access to `slot`'s [`EmbeddedViewport`], if already allocated on the GPU.
    #[inline]
    pub fn viewport(&self, slot: u32) -> Option<&EmbeddedViewport> {
        self.slots.get(&slot).map(|entry| &entry.viewport)
    }

    /// Returns mutable access to `slot`'s [`EmbeddedViewport`], creating it lazily on `device`
    /// with its effective [`PostProcessConfig`] if it does not exist yet.
    pub fn viewport_mut(&mut self, device: &wgpu::Device, slot: u32) -> &mut EmbeddedViewport {
        let formats = self.formats;
        let effective_post = self.slot_post_processing(slot);
        let frame = self.frame;
        let entry = self.slots.entry(slot).or_insert_with(|| {
            let mut viewport = EmbeddedViewport::with_formats(device, formats);
            viewport.set_post_processing(effective_post);
            ViewportSlotEntry {
                viewport,
                last_used_frame: frame,
                rendered_in_current_frame: false,
            }
        });
        &mut entry.viewport
    }

    /// Advances the pool's frame counter and resets per-frame active markers before encoding slots
    /// for a new compositor frame.
    pub fn begin_frame(&mut self) {
        self.frame = self.frame.wrapping_add(1);
        for entry in self.slots.values_mut() {
            entry.rendered_in_current_frame = false;
        }
    }

    /// Evicts every GPU viewport slot that has not been encoded within the last `max_idle_frames`
    /// frames (`frame - last_used_frame > max_idle_frames`).
    pub fn evict_unused(&mut self, max_idle_frames: u64) {
        let current_frame = self.frame;
        self.slots.retain(|_, entry| {
            current_frame.saturating_sub(entry.last_used_frame) <= max_idle_frames
        });
    }

    /// Lazily allocates/resizes `slot` to `pixel_size` and encodes `scene` from `camera` (including
    /// shadows and configured HDR post-processing) onto `encoder`.
    pub fn encode_slot(
        &mut self,
        slot: u32,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        scene: &Scene,
        camera: &Camera,
        pixel_size: (u32, u32),
        destination_format: wgpu::TextureFormat,
    ) {
        self.encode_slot_with_custom_draws(
            slot,
            device,
            queue,
            encoder,
            scene,
            camera,
            pixel_size,
            destination_format,
            |_, _| {},
        );
    }

    /// Like [`Self::encode_slot`], invoking `custom_draws(renderer, &mut pass)` inside `slot`'s
    /// active 3D scene render pass before MSAA resolve / HDR post-processing.
    #[expect(
        clippy::too_many_arguments,
        reason = "slot + explicit wgpu device/queue/encoder/scene/camera/size/format + custom draw closure"
    )]
    pub fn encode_slot_with_custom_draws(
        &mut self,
        slot: u32,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        scene: &Scene,
        camera: &Camera,
        pixel_size: (u32, u32),
        destination_format: wgpu::TextureFormat,
        custom_draws: impl FnOnce(&mut Renderer, &mut wgpu::RenderPass<'_>),
    ) {
        let frame = self.frame;
        let _ = self.viewport_mut(device, slot);
        if let Some(entry) = self.slots.get_mut(&slot) {
            entry.last_used_frame = frame;
            entry.rendered_in_current_frame = true;
            entry.viewport.encode_frame_with_custom_draws(
                device,
                queue,
                encoder,
                scene,
                camera,
                pixel_size,
                destination_format,
                custom_draws,
            );
        }
    }

    /// Composites `slot`'s most recently encoded 3D texture into `rect = [x, y, w, h]` (physical
    /// pixels, top-left origin) of `pass` (`surface_size = [width, height]` physical pixels).
    ///
    /// Returns `false` if `slot` has not been encoded yet (or was evicted / released).
    pub fn blit_slot(
        &self,
        slot: u32,
        queue: &wgpu::Queue,
        pass: &mut wgpu::RenderPass<'_>,
        rect: [f32; 4],
        surface_size: [f32; 2],
        destination_format: wgpu::TextureFormat,
        encode_srgb: bool,
    ) -> bool {
        let Some(entry) = self.slots.get(&slot) else {
            return false;
        };
        entry.viewport.blit(
            queue,
            pass,
            rect,
            surface_size,
            destination_format,
            encode_srgb,
        )
    }

    /// Latest [`RenderStats`] recorded for `slot`, or `None` if `slot` is not currently allocated.
    #[inline]
    pub fn slot_stats(&self, slot: u32) -> Option<RenderStats> {
        self.slots.get(&slot).map(|entry| entry.viewport.stats())
    }

    /// Sums [`RenderStats`] (`draw_calls`, `instances`, `triangles`, `particles`, etc.) across all
    /// active slots encoded during the current frame.
    pub fn total_stats(&self) -> RenderStats {
        let mut total = RenderStats::default();
        for entry in self.slots.values() {
            if !entry.rendered_in_current_frame {
                continue;
            }
            let s = entry.viewport.stats();
            total.draw_calls = total.draw_calls.saturating_add(s.draw_calls);
            total.instances = total.instances.saturating_add(s.instances);
            total.culled_meshes = total.culled_meshes.saturating_add(s.culled_meshes);
            total.active_lods = total.active_lods.saturating_add(s.active_lods);
            total.triangles = total.triangles.saturating_add(s.triangles);
            total.active_lights = total.active_lights.saturating_add(s.active_lights);
            total.shadow_tiles = total.shadow_tiles.saturating_add(s.shadow_tiles);
            total.particles = total.particles.saturating_add(s.particles);
            total.sprites = total.sprites.saturating_add(s.sprites);
            total.lines = total.lines.saturating_add(s.lines);
            total.cached_batches = total.cached_batches.saturating_add(s.cached_batches);
            total.cached_textures = total.cached_textures.saturating_add(s.cached_textures);
        }
        total
    }

    /// Releases all GPU-allocated per-slot [`EmbeddedViewport`]s (for example when a host UI
    /// compositor's `wgpu::Device` / `DeviceKey` changes), preserving configured target formats and
    /// post-processing defaults/overrides for future frames.
    pub fn release_gpu(&mut self) {
        self.slots.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
        assert_ne!(GeoKey::Morphed(n1), GeoKey::Morphed(n2));
        assert!(GeoKey::of(&Geometry::Box(Vec3::ONE)).is_persistent());
        assert!(!GeoKey::of(&a).is_persistent());
        assert!(!GeoKey::Morphed(n1).is_persistent());
    }

    #[test]
    fn pipeline_keys_follow_material_blend_opacity_depth_and_culling() {
        let opaque = mesh_pipeline_key(&StandardMaterial::gold());
        assert_eq!(opaque, MeshPipelineKey::OPAQUE);
        let glass = mesh_pipeline_key(&StandardMaterial::glass(0xff0000, 0.4));
        assert_eq!(glass, MeshPipelineKey::ALPHA);
        let faded = mesh_pipeline_key(&StandardMaterial::gold().with_opacity(0.5));
        assert_eq!(faded.blend, GpuBlendMode::Alpha);
        let additive = mesh_pipeline_key(
            &StandardMaterial::emissive_hex(0x33ccff, 1.0)
                .additive()
                .with_double_sided(true),
        );
        assert_eq!(
            additive,
            MeshPipelineKey::new(GpuBlendMode::Additive, false, true)
        );
        let shader = shader_pipeline_key(&ShaderMaterial::from_fragment("").transparent());
        assert_eq!(shader, MeshPipelineKey::ALPHA);
    }

    #[test]
    fn bounds_fit_world_space_boxes_into_a_bounding_sphere() {
        let mut b = Bounds::default();
        assert!(b.sphere().is_none());
        b.add_aabb(transform_aabb(
            Aabb::new(Vec3::splat(-1.0), Vec3::splat(1.0)),
            Mat4::from_translation(Vec3::new(2.0, 0.0, 0.0)),
        ));
        let Some((center, radius)) = b.sphere() else {
            panic!("bounds should be non-empty");
        };
        assert!((center - Vec3::new(2.0, 0.0, 0.0)).length() < 1e-5);
        assert!((radius - 3.0_f32.sqrt()).abs() < 1e-5);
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
}
