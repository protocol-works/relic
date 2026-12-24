//! 4-bone linear-blend GPU skeletal skinning pass ([`SkinnedMeshPass`]) with full multi-light
//! Cook-Torrance GGX PBR shading (`MAX_LIGHTS = 128`), 9-tap PCF shadow receiving, 4-slot material
//! textures, dynamic morph-target vertex updates, and a depth-only skinned shadow-caster pipeline.
//!
//! Requires only [`wgpu::Features::empty()`] and [`wgpu::Limits::downlevel_defaults()`]:
//! scene lighting (`~8.6 KiB` at `@group(0)`) and per-character 64-bone joint palettes (`4,160 B`
//! pooled at `@group(2)`) stay strictly within the `16 KiB` portable uniform-buffer limit with zero
//! storage buffers.

mod dqs;
mod dqs_pass;
mod dqs_shaders;
mod lightmap;
mod shaders;
mod shadow_shader;
mod uniforms;

use std::collections::HashMap;
use std::ops::Range;
use std::sync::{Arc, OnceLock};

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use relic_core::{Camera, MeshData};
use wgpu::util::DeviceExt;

pub(crate) use dqs::{SkinnedBatchDraw, SkinnedUniformsRef};
pub use dqs::{SkinnedDqsDrawCall, SkinnedDqsDrawUniforms};
pub use uniforms::SkinnedDrawUniforms;
pub(crate) use uniforms::SkinnedFragmentProfile;

use crate::context::{COVERAGE_BLEND, DEPTH_FORMAT, TargetFormats, color_target, uniform_entry};
use crate::ibl::IblEnvironment;
use crate::irradiance_volume::LitFrameBindings;
use crate::mesh::{
    Lighting, MeshPipelineKey, MeshUniforms, SceneBindGroupKey, SceneLighting, SharedMeshResources,
};
use crate::shadow::{MAX_SHADOW_MAPS, OctaShadowSlotUniforms};
use crate::texture::DefaultTextures;

/// Maximum number of skeletal joint matrices supported per [`SkinnedMeshPass`] draw (`64`).
pub const MAX_GPU_JOINTS: usize = 64;

/// GPU vertex format for 4-bone linear-blend skeletal skinning (48 bytes = `3 × 16` B,
/// 16-byte aligned).
///
/// Attribute layout:
/// * `@location(0)` `Float32x3`: bind-space position (`12 B`)
/// * `@location(1)` `Float32x3`: bind-space normal (`12 B`)
/// * `@location(2)` `Float32x2`: texture UV (`8 B`)
/// * `@location(3)` `Uint16x4`: 4 bone indices in `0..MAX_GPU_JOINTS` (`8 B`)
/// * `@location(4)` `Unorm16x4`: 4 normalized bone weights unpacking to `vec4<f32>` in `[0..=1]` (`8 B`)
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuSkinVertex {
    /// Bind-space vertex position (`Float32x3`).
    pub pos: [f32; 3],
    /// Bind-space vertex normal (`Float32x3`).
    pub normal: [f32; 3],
    /// Surface UV coordinates (`Float32x2`).
    pub uv: [f32; 2],
    /// Four skeletal joint indices (`Uint16x4`, clamped to `0..64` in the vertex shader).
    pub joints: [u16; 4],
    /// Four quantized normalized blend weights (`Unorm16x4`, `65535 == 1.0`).
    pub weights: [u16; 4],
}

impl GpuSkinVertex {
    /// Constructs a [`GpuSkinVertex`], normalizing non-negative `weights` and quantizing them to
    /// `Unorm16x4` so the four quantized `u16` components sum cleanly to `65535` (`1.0`).
    pub fn new(
        pos: [f32; 3],
        normal: [f32; 3],
        uv: [f32; 2],
        joints: [u16; 4],
        weights: [f32; 4],
    ) -> Self {
        Self {
            pos,
            normal,
            uv,
            joints,
            weights: quantize_weights_unorm16(weights),
        }
    }

    /// Constructs a [`GpuSkinVertex`] from pre-quantized `Unorm16x4` `weights`.
    #[inline]
    pub const fn from_raw_weights(
        pos: [f32; 3],
        normal: [f32; 3],
        uv: [f32; 2],
        joints: [u16; 4],
        weights: [u16; 4],
    ) -> Self {
        Self {
            pos,
            normal,
            uv,
            joints,
            weights,
        }
    }

    /// Converts a [`MeshData`] (base or morph-target-deformed) and parallel `joints` / `weights`
    /// slices into a GPU-ready `Vec<GpuSkinVertex>`.
    ///
    /// Missing trailing entries in `joints` or `weights` fall back to joint `0` with weight `1.0`.
    pub fn from_mesh_data(mesh: &MeshData, joints: &[[u16; 4]], weights: &[[f32; 4]]) -> Vec<Self> {
        mesh.vertices
            .iter()
            .enumerate()
            .map(|(i, v)| {
                let j = joints.get(i).copied().unwrap_or([0, 0, 0, 0]);
                let w = weights.get(i).copied().unwrap_or([1.0, 0.0, 0.0, 0.0]);
                Self::new(v.pos, v.normal, v.uv, j, w)
            })
            .collect()
    }

    /// Unpacks [`Self::weights`] back to floating-point `[0.0..=1.0]` values.
    #[inline]
    pub fn normalized_weights(&self) -> [f32; 4] {
        const INV: f32 = 1.0 / 65535.0;
        [
            f32::from(self.weights[0]) * INV,
            f32::from(self.weights[1]) * INV,
            f32::from(self.weights[2]) * INV,
            f32::from(self.weights[3]) * INV,
        ]
    }
}

fn quantize_weights_unorm16(weights: [f32; 4]) -> [u16; 4] {
    let clamped = [
        if weights[0].is_finite() {
            weights[0].max(0.0)
        } else {
            0.0
        },
        if weights[1].is_finite() {
            weights[1].max(0.0)
        } else {
            0.0
        },
        if weights[2].is_finite() {
            weights[2].max(0.0)
        } else {
            0.0
        },
        if weights[3].is_finite() {
            weights[3].max(0.0)
        } else {
            0.0
        },
    ];
    let sum = clamped[0] + clamped[1] + clamped[2] + clamped[3];
    if sum <= 1e-6 {
        return [u16::MAX, 0, 0, 0];
    }
    let inv = 1.0 / sum;
    let mut q = [0_u16; 4];
    let mut max_idx = 0_usize;
    let mut max_val = -1.0_f32;
    let mut total = 0_i32;
    for i in 0..4 {
        let norm = clamped[i] * inv;
        if norm > max_val {
            max_val = norm;
            max_idx = i;
        }
        let qi = (norm * 65535.0).round().clamp(0.0, 65535.0) as u16;
        q[i] = qi;
        total += i32::from(qi);
    }
    let adjusted = (i32::from(q[max_idx]) + (65535 - total)).clamp(0, 65535) as u16;
    q[max_idx] = adjusted;
    q
}

/// One per-frame skinned mesh draw descriptor passed to [`SkinnedMeshPass::prepare`] or
/// [`SkinnedMeshPass::prepare_lit`].
#[derive(Clone, Debug)]
pub struct SkinnedDrawCall<'a> {
    /// Identifier of a mesh previously uploaded via [`SkinnedMeshPass::upload_mesh`].
    pub mesh_id: u64,
    /// Per-character 64-bone joint palette and PBR material parameters.
    pub uniforms: SkinnedDrawUniforms,
    /// Blend mode, depth-write, and double-sided culling permutation.
    pub key: MeshPipelineKey,
    /// Optional `@group(1)` PBR material texture bind group (`None` uses [`DefaultTextures`]).
    pub material_bg: Option<&'a wgpu::BindGroup>,
    /// Whether this draw casts depth into [`crate::ShadowAtlas`] tiles during [`SkinnedMeshPass::draw_shadow`].
    pub cast_shadow: bool,
}

impl<'a> SkinnedDrawCall<'a> {
    /// Creates an opaque, shadow-casting [`SkinnedDrawCall`] for `mesh_id`.
    #[inline]
    pub fn new(mesh_id: u64, uniforms: SkinnedDrawUniforms) -> Self {
        Self {
            mesh_id,
            uniforms,
            key: MeshPipelineKey::OPAQUE,
            material_bg: None,
            cast_shadow: true,
        }
    }

    /// Sets the blend, depth-write, and double-sided pipeline permutation key.
    #[inline]
    #[must_use]
    pub fn with_key(mut self, key: MeshPipelineKey) -> Self {
        self.key = key;
        self
    }

    /// Binds a custom `@group(1)` PBR material texture bind group.
    #[inline]
    #[must_use]
    pub fn with_material_bind_group(mut self, bind_group: &'a wgpu::BindGroup) -> Self {
        self.material_bg = Some(bind_group);
        self
    }

    /// Controls whether this draw participates in [`SkinnedMeshPass::draw_shadow`].
    #[inline]
    #[must_use]
    pub fn with_cast_shadow(mut self, cast_shadow: bool) -> Self {
        self.cast_shadow = cast_shadow;
        self
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct SkinnedShadowLightUniforms {
    view_proj: [[f32; 4]; 4],
}

pub(crate) const SKIN_VERTEX_ATTRS: [wgpu::VertexAttribute; 5] = wgpu::vertex_attr_array![
    0 => Float32x3,
    1 => Float32x3,
    2 => Float32x2,
    3 => Uint16x4,
    4 => Unorm16x4
];

#[derive(Debug)]
struct CachedSkinnedMesh {
    vertex_buf: wgpu::Buffer,
    vertex_capacity: usize,
    index_buf: wgpu::Buffer,
    index_count: u32,
    /// Lightmap UV stream, present once [`SkinnedMeshPass::ensure_lightmap_uvs`] was called
    /// for this mesh.
    lightmap_uv_buf: Option<wgpu::Buffer>,
}

#[derive(Debug)]
pub(super) struct PooledSkinSlot {
    pub(super) buffer: wgpu::Buffer,
    pub(super) bind_group: wgpu::BindGroup,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PreparedSkinPalette {
    LinearBlend(usize),
    DualQuaternion(usize),
}

#[derive(Debug)]
pub(super) struct PreparedSkinDraw {
    pub(super) mesh_id: u64,
    pub(super) key: MeshPipelineKey,
    pub(super) profile: SkinnedFragmentProfile,
    pub(super) palette: PreparedSkinPalette,
    pub(super) material_bg: Option<wgpu::BindGroup>,
    pub(super) cast_shadow: bool,
}

/// Renders 4-bone linear-blend or dual-quaternion skeletal [`GpuSkinVertex`] meshes with full
/// Cook-Torrance GGX PBR shading, 128 dynamic lights, 9-tap PCF shadow receiving, pooled
/// per-character joint uniform buffers (`4,256` B LBS / `2,208` B DQS), dynamic vertex updates
/// (for morph targets), and live animated PCF shadow casting into [`crate::ShadowAtlas`] tiles.
#[derive(Debug)]
pub struct SkinnedMeshPass {
    device: wgpu::Device,
    formats: TargetFormats,
    multiview_mask: Option<std::num::NonZeroU32>,
    pipeline_layout: wgpu::PipelineLayout,
    shadow_pl: wgpu::PipelineLayout,
    octa_shadow_pl: wgpu::PipelineLayout,
    shader: OnceLock<wgpu::ShaderModule>,
    dqs_shader: OnceLock<wgpu::ShaderModule>,
    shadow_shader: OnceLock<wgpu::ShaderModule>,
    dqs_shadow_shader: OnceLock<wgpu::ShaderModule>,
    octa_shadow_shader: OnceLock<wgpu::ShaderModule>,
    dqs_octa_shadow_shader: OnceLock<wgpu::ShaderModule>,
    pipelines: [[OnceLock<wgpu::RenderPipeline>; 12]; SkinnedFragmentProfile::COUNT],
    dqs_pipelines: [[OnceLock<wgpu::RenderPipeline>; 12]; SkinnedFragmentProfile::COUNT],
    shadow_pipeline: OnceLock<wgpu::RenderPipeline>,
    dqs_shadow_pipeline: OnceLock<wgpu::RenderPipeline>,
    octa_shadow_pipeline: OnceLock<wgpu::RenderPipeline>,
    dqs_octa_shadow_pipeline: OnceLock<wgpu::RenderPipeline>,
    dqs_outline_pipeline: OnceLock<wgpu::RenderPipeline>,
    shared: Arc<SharedMeshResources>,
    skin_bgl: wgpu::BindGroupLayout,
    uniform_buf: wgpu::Buffer,
    default_scene_bg: OnceLock<wgpu::BindGroup>,
    cached_lit_scene_bg: Option<(SceneBindGroupKey, wgpu::BindGroup)>,
    use_lit_scene_bg: bool,
    frame: LitFrameBindings,
    shadow_slot_buffers: [wgpu::Buffer; MAX_SHADOW_MAPS],
    shadow_slot_bgs: [wgpu::BindGroup; MAX_SHADOW_MAPS],
    octa_shadow_slot_buffers: [[wgpu::Buffer; 2]; MAX_SHADOW_MAPS],
    octa_shadow_slot_bgs: [[wgpu::BindGroup; 2]; MAX_SHADOW_MAPS],
    meshes: HashMap<u64, CachedSkinnedMesh>,
    draw_pool: Vec<PooledSkinSlot>,
    dqs_draw_pool: Vec<PooledSkinSlot>,
    prepared: Vec<PreparedSkinDraw>,
}

fn create_pipeline_layout(
    device: &wgpu::Device,
    shared: &SharedMeshResources,
    skin_bgl: &wgpu::BindGroupLayout,
) -> wgpu::PipelineLayout {
    device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("relic-skinned-mesh-pl"),
        bind_group_layouts: &[
            Some(&shared.scene_bgl),
            Some(&shared.defaults.layout),
            Some(skin_bgl),
        ],
        immediate_size: 0,
    })
}

impl SkinnedMeshPass {
    /// Creates a skinned-mesh pass targeting `formats`.
    ///
    /// Shader modules and the 12 blend/depth/cull PBR pipeline permutations (plus the depth-only
    /// skinned shadow-caster pipeline) are compiled lazily on first draw so scenes without skinned
    /// meshes incur zero skinned shader/pipeline startup cost.
    pub fn new(device: &wgpu::Device, formats: TargetFormats) -> Self {
        Self::with_shared_resources(device, formats, Arc::new(SharedMeshResources::new(device)))
    }

    pub(crate) fn with_shared_resources(
        device: &wgpu::Device,
        formats: TargetFormats,
        shared: Arc<SharedMeshResources>,
    ) -> Self {
        Self::with_shared_resources_multiview(device, formats, None, shared)
    }

    pub(crate) fn with_shared_resources_multiview(
        device: &wgpu::Device,
        formats: TargetFormats,
        multiview_mask: Option<std::num::NonZeroU32>,
        shared: Arc<SharedMeshResources>,
    ) -> Self {
        let skin_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-skinned-draw-bgl"),
            entries: &[uniform_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT)],
        });

        let pipeline_layout = create_pipeline_layout(device, &shared, &skin_bgl);

        let shadow_light_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-skinned-shadow-light-bgl"),
            entries: &[uniform_entry(0, wgpu::ShaderStages::VERTEX)],
        });
        let shadow_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-skinned-shadow-pl"),
            bind_group_layouts: &[Some(&shadow_light_bgl), Some(&skin_bgl)],
            immediate_size: 0,
        });
        let octa_shadow_light_bgl =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("relic-skinned-octa-shadow-light-bgl"),
                entries: &[uniform_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT)],
            });
        let octa_shadow_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-skinned-octa-shadow-pl"),
            bind_group_layouts: &[Some(&octa_shadow_light_bgl), Some(&skin_bgl)],
            immediate_size: 0,
        });

        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-skinned-scene-ub"),
            contents: bytemuck::bytes_of(&MeshUniforms::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let shadow_slot_buffers = std::array::from_fn(|i| {
            let label = format!("relic-skinned-shadow-slot-ub-{i}");
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(&label),
                contents: bytemuck::bytes_of(&SkinnedShadowLightUniforms::zeroed()),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            })
        });
        let shadow_slot_bgs = std::array::from_fn(|i| {
            let label = format!("relic-skinned-shadow-slot-bg-{i}");
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(&label),
                layout: &shadow_light_bgl,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: shadow_slot_buffers[i].as_entire_binding(),
                }],
            })
        });

        let (octa_shadow_slot_buffers, octa_shadow_slot_bgs) =
            shadow_shader::create_octa_slot_bindings(device, &octa_shadow_light_bgl);

        Self {
            device: device.clone(),
            formats,
            multiview_mask,
            pipeline_layout,
            shadow_pl,
            octa_shadow_pl,
            shader: OnceLock::new(),
            dqs_shader: OnceLock::new(),
            shadow_shader: OnceLock::new(),
            dqs_shadow_shader: OnceLock::new(),
            octa_shadow_shader: OnceLock::new(),
            dqs_octa_shadow_shader: OnceLock::new(),
            pipelines: std::array::from_fn(|_| std::array::from_fn(|_| OnceLock::new())),
            dqs_pipelines: std::array::from_fn(|_| std::array::from_fn(|_| OnceLock::new())),
            shadow_pipeline: OnceLock::new(),
            dqs_shadow_pipeline: OnceLock::new(),
            octa_shadow_pipeline: OnceLock::new(),
            dqs_octa_shadow_pipeline: OnceLock::new(),
            dqs_outline_pipeline: OnceLock::new(),
            shared,
            skin_bgl,
            uniform_buf,
            default_scene_bg: OnceLock::new(),
            cached_lit_scene_bg: None,
            use_lit_scene_bg: false,
            frame: LitFrameBindings::default(),
            shadow_slot_buffers,
            shadow_slot_bgs,
            octa_shadow_slot_buffers,
            octa_shadow_slot_bgs,
            meshes: HashMap::new(),
            draw_pool: Vec::new(),
            dqs_draw_pool: Vec::new(),
            prepared: Vec::new(),
        }
    }

    /// Takes over the shared resources of another colour hook in place: the meshes and their joint
    /// buffers stay, and so do the shadow pipelines, which no hook reaches.
    pub(crate) fn set_shared(&mut self, shared: Arc<SharedMeshResources>) {
        self.pipeline_layout = create_pipeline_layout(&self.device, &shared, &self.skin_bgl);
        self.shader = OnceLock::new();
        self.dqs_shader = OnceLock::new();
        self.pipelines = std::array::from_fn(|_| std::array::from_fn(|_| OnceLock::new()));
        self.dqs_pipelines = std::array::from_fn(|_| std::array::from_fn(|_| OnceLock::new()));
        self.default_scene_bg = OnceLock::new();
        self.cached_lit_scene_bg = None;
        self.shared = shared;
    }

    fn default_scene_bg(&self) -> &wgpu::BindGroup {
        self.default_scene_bg.get_or_init(|| {
            self.shared
                .create_default_scene_bg("relic-skinned-default-scene-bg", &self.uniform_buf)
        })
    }

    /// Number of lazily-compiled render pipelines (across PBR/lean/unlit LBS + DQS permutations + shadow).
    #[inline]
    pub fn compiled_pipeline_count(&self) -> usize {
        self.pipelines
            .iter()
            .flat_map(|row| row.iter())
            .filter(|p| p.get().is_some())
            .count()
            + self
                .dqs_pipelines
                .iter()
                .flat_map(|row| row.iter())
                .filter(|p| p.get().is_some())
                .count()
            + usize::from(self.shadow_pipeline.get().is_some())
            + usize::from(self.dqs_shadow_pipeline.get().is_some())
    }

    fn vertex_buffers() -> [Option<wgpu::VertexBufferLayout<'static>>; 1] {
        [Some(wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<GpuSkinVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &SKIN_VERTEX_ATTRS,
        })]
    }

    /// Reconfigures color/depth/MSAA target formats and optional `VK_KHR_multiview` mask in place,
    /// invalidating cached render pipelines while keeping all uploaded skeletal meshes and joint
    /// uniform pool buffers intact.
    pub(crate) fn ensure_formats_with_multiview(
        &mut self,
        formats: TargetFormats,
        multiview_mask: Option<std::num::NonZeroU32>,
    ) {
        if self.formats == formats && self.multiview_mask == multiview_mask {
            return;
        }
        let multiview_changed = self.multiview_mask != multiview_mask;
        self.formats = formats;
        self.multiview_mask = multiview_mask;
        if multiview_changed {
            self.shader = OnceLock::new();
            self.dqs_shader = OnceLock::new();
        }
        self.pipelines = std::array::from_fn(|_| std::array::from_fn(|_| OnceLock::new()));
        self.dqs_pipelines = std::array::from_fn(|_| std::array::from_fn(|_| OnceLock::new()));
    }

    fn pbr_shader(&self) -> &wgpu::ShaderModule {
        self.shader.get_or_init(|| {
            let shader_f16 = crate::context::supports_shader_f16(&self.device);
            let wgsl = shaders::build_skinned_wgsl(shader_f16);
            self.lit_shader("relic-skinned-mesh-shader", &wgsl)
        })
    }

    /// Compiles a lit skinned shader of either skinning mode with the colour hook, for one view or
    /// for both eyes.
    fn lit_shader(&self, label: &str, wgsl: &str) -> wgpu::ShaderModule {
        let patch: Option<crate::shader_module::Patch<'_>> = self
            .multiview_mask
            .map(|_| &shaders::patch_skinned_wgsl_for_multiview as _);
        let hook = self.shared.hook_shader();
        crate::shader_module::create(&self.device, label, wgsl, hook, patch)
    }

    /// Whether the skinned pipeline permutation for `(key, profile)` has already been compiled.
    #[inline]
    pub(crate) fn has_pipeline_for(
        &self,
        key: MeshPipelineKey,
        profile: SkinnedFragmentProfile,
    ) -> bool {
        self.pipelines[profile as usize][key.index()]
            .get()
            .is_some()
    }

    /// Eagerly compiles and caches the skinned pipeline permutation for `(key, profile)`.
    #[inline]
    pub(crate) fn warm_pipeline_for(&self, key: MeshPipelineKey, profile: SkinnedFragmentProfile) {
        let _ = self.pipeline_for(key, profile);
    }

    fn pipeline_for(
        &self,
        key: MeshPipelineKey,
        profile: SkinnedFragmentProfile,
    ) -> &wgpu::RenderPipeline {
        self.pipelines[profile as usize][key.index()].get_or_init(|| {
            let shader = self.pbr_shader();
            let buffers = lightmap::lit_vertex_buffers();
            let compare = wgpu::CompareFunction::LessEqual;
            let cull_mode = if key.double_sided {
                None
            } else {
                Some(wgpu::Face::Back)
            };
            let (blend, multisample) = if profile == SkinnedFragmentProfile::Coverage {
                (Some(COVERAGE_BLEND), self.formats.coverage_multisample())
            } else {
                (key.blend.to_blend_state(), self.formats.multisample())
            };
            self.device
                .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("relic-skinned-mesh-pipeline"),
                    layout: Some(&self.pipeline_layout),
                    vertex: wgpu::VertexState {
                        module: shader,
                        entry_point: Some("vs_main"),
                        compilation_options: Default::default(),
                        buffers: &buffers,
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: shader,
                        entry_point: Some(profile.entry_point()),
                        compilation_options: Default::default(),
                        targets: &color_target(self.formats.color, blend),
                    }),
                    primitive: wgpu::PrimitiveState {
                        topology: wgpu::PrimitiveTopology::TriangleList,
                        front_face: wgpu::FrontFace::Ccw,
                        cull_mode,
                        ..Default::default()
                    },
                    depth_stencil: self.formats.depth_state(key.depth_write, compare),
                    multisample,
                    multiview_mask: self.multiview_mask,
                    cache: None,
                })
        })
    }

    fn shadow_pipeline(&self) -> &wgpu::RenderPipeline {
        self.shadow_pipeline.get_or_init(|| {
            let shadow_shader = self.shadow_shader.get_or_init(|| {
                self.device
                    .create_shader_module(wgpu::ShaderModuleDescriptor {
                        label: Some("relic-skinned-shadow-shader"),
                        source: wgpu::ShaderSource::Wgsl(shadow_shader::SKINNED_SHADOW_WGSL.into()),
                    })
            });
            let buffers = Self::vertex_buffers();
            self.device
                .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("relic-skinned-shadow-pipeline"),
                    layout: Some(&self.shadow_pl),
                    vertex: wgpu::VertexState {
                        module: shadow_shader,
                        entry_point: Some("vs_shadow"),
                        compilation_options: Default::default(),
                        buffers: &buffers,
                    },
                    fragment: None,
                    primitive: wgpu::PrimitiveState {
                        topology: wgpu::PrimitiveTopology::TriangleList,
                        front_face: wgpu::FrontFace::Ccw,
                        cull_mode: Some(wgpu::Face::Back),
                        ..Default::default()
                    },
                    depth_stencil: Some(wgpu::DepthStencilState {
                        format: DEPTH_FORMAT,
                        depth_write_enabled: Some(true),
                        depth_compare: Some(wgpu::CompareFunction::LessEqual),
                        stencil: wgpu::StencilState::default(),
                        bias: wgpu::DepthBiasState {
                            constant: 2,
                            slope_scale: 2.0,
                            clamp: 0.0,
                        },
                    }),
                    multisample: wgpu::MultisampleState {
                        count: 1,
                        mask: !0,
                        alpha_to_coverage_enabled: false,
                    },
                    multiview_mask: None,
                    cache: None,
                })
        })
    }

    fn octa_shadow_pipeline(&self) -> &wgpu::RenderPipeline {
        self.octa_shadow_pipeline.get_or_init(|| {
            let shader = self.octa_shadow_shader.get_or_init(|| {
                self.device
                    .create_shader_module(wgpu::ShaderModuleDescriptor {
                        label: Some("relic-skinned-octa-shadow-shader"),
                        source: wgpu::ShaderSource::Wgsl(
                            shadow_shader::SKINNED_OCTA_SHADOW_WGSL.into(),
                        ),
                    })
            });
            let buffers = Self::vertex_buffers();
            shadow_shader::create_octa_shadow_pipeline(
                &self.device,
                &self.octa_shadow_pl,
                shader,
                &buffers,
            )
        })
    }

    /// Target attachment formats this pass compiles pipelines for.
    #[inline]
    pub fn formats(&self) -> TargetFormats {
        self.formats
    }

    /// Shared `@group(1)` [`DefaultTextures`] owned by this pass.
    #[inline]
    pub fn default_textures(&self) -> &DefaultTextures {
        &self.shared.defaults
    }

    /// Number of skinned meshes currently cached on the GPU.
    #[inline]
    pub fn cached_mesh_count(&self) -> usize {
        self.meshes.len()
    }

    /// Whether `mesh_id` is currently uploaded in the GPU mesh cache.
    #[inline]
    pub fn has_mesh(&self, mesh_id: u64) -> bool {
        self.meshes.contains_key(&mesh_id)
    }

    /// Number of pooled per-character [`SkinnedDrawUniforms`] (`4,256` B LBS) buffers currently allocated.
    #[inline]
    pub fn pool_capacity(&self) -> usize {
        self.draw_pool.len()
    }

    /// Number of pooled per-character [`SkinnedDqsDrawUniforms`] (`2,208` B DQS) buffers currently allocated.
    #[inline]
    pub fn dqs_pool_capacity(&self) -> usize {
        self.dqs_draw_pool.len()
    }

    /// Number of skinned draws prepared for the current frame.
    #[inline]
    pub fn prepared_count(&self) -> usize {
        self.prepared.len()
    }

    /// Uploads or replaces the GPU vertex (`VERTEX | COPY_DST`) and `u16` index buffers for
    /// `mesh_id`. A replaced mesh loses its lightmap UV stream: call
    /// [`Self::ensure_lightmap_uvs`] again if it is lightmapped.
    pub fn upload_mesh(
        &mut self,
        device: &wgpu::Device,
        mesh_id: u64,
        vertices: &[GpuSkinVertex],
        indices: &[u16],
    ) {
        let safe_verts: &[GpuSkinVertex] = if vertices.is_empty() {
            &[GpuSkinVertex {
                pos: [0.0; 3],
                normal: [0.0, 1.0, 0.0],
                uv: [0.0; 2],
                joints: [0; 4],
                weights: [u16::MAX, 0, 0, 0],
            }]
        } else {
            vertices
        };
        let safe_indices: &[u16] = if indices.is_empty() {
            &[0, 0, 0]
        } else {
            indices
        };

        let vertex_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-skinned-vb"),
            contents: bytemuck::cast_slice(safe_verts),
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        });
        let index_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-skinned-ib"),
            contents: bytemuck::cast_slice(safe_indices),
            usage: wgpu::BufferUsages::INDEX,
        });

        self.meshes.insert(
            mesh_id,
            CachedSkinnedMesh {
                vertex_buf,
                vertex_capacity: safe_verts.len(),
                index_buf,
                index_count: indices.len() as u32,
                lightmap_uv_buf: None,
            },
        );
    }

    /// Convenience wrapper uploading a [`MeshData`] alongside parallel `joints` and `weights`
    /// slices under `mesh_id`.
    pub fn upload_mesh_data(
        &mut self,
        device: &wgpu::Device,
        mesh_id: u64,
        mesh: &MeshData,
        joints: &[[u16; 4]],
        weights: &[[f32; 4]],
    ) {
        let gpu_verts = GpuSkinVertex::from_mesh_data(mesh, joints, weights);
        self.upload_mesh(device, mesh_id, &gpu_verts, &mesh.indices);
    }

    /// Updates the vertex buffer of an already-uploaded `mesh_id` in place (e.g. after CPU morph
    /// target evaluation prior to GPU skeletal skinning).
    ///
    /// Returns `false` if `mesh_id` has not been uploaded via [`Self::upload_mesh`].
    pub fn update_mesh_vertices(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        mesh_id: u64,
        vertices: &[GpuSkinVertex],
    ) -> bool {
        let mut uploader = crate::upload::BufferUploader::from_queue(queue);
        self.update_mesh_vertices_with(device, &mut uploader, mesh_id, vertices)
    }

    /// Like [`Self::update_mesh_vertices`], writing vertex updates through `uploader`.
    pub(crate) fn update_mesh_vertices_with(
        &mut self,
        device: &wgpu::Device,
        uploader: &mut crate::upload::BufferUploader<'_>,
        mesh_id: u64,
        vertices: &[GpuSkinVertex],
    ) -> bool {
        let Some(entry) = self.meshes.get_mut(&mesh_id) else {
            return false;
        };
        if vertices.is_empty() {
            return true;
        }
        if vertices.len() <= entry.vertex_capacity {
            uploader.write_buffer(&entry.vertex_buf, 0, bytemuck::cast_slice(vertices));
        } else {
            entry.vertex_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("relic-skinned-vb"),
                contents: bytemuck::cast_slice(vertices),
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            });
            entry.vertex_capacity = vertices.len();
        }
        true
    }

    /// Evicts `mesh_id` from the GPU mesh cache, returning `true` if present. Its GPU memory is
    /// freed at once, so no encoder that draws it may still be waiting to be submitted.
    pub fn remove_mesh(&mut self, mesh_id: u64) -> bool {
        let Some(mesh) = self.meshes.remove(&mesh_id) else {
            return false;
        };
        mesh.vertex_buf.destroy();
        mesh.index_buf.destroy();
        if let Some(buffer) = mesh.lightmap_uv_buf {
            buffer.destroy();
        }
        true
    }

    /// Clears all cached GPU meshes and prepared draw records.
    pub fn clear_meshes(&mut self) {
        self.meshes.clear();
        self.prepared.clear();
    }

    fn flush_fallback_init(&self, queue: &wgpu::Queue) {
        self.shared.flush_fallback_init(queue);
    }

    fn ensure_pool_slot(&mut self, device: &wgpu::Device, slot_index: usize) {
        while self.draw_pool.len() <= slot_index {
            let idx = self.draw_pool.len();
            let ub_label = format!("relic-skinned-draw-ub-{idx}");
            let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(&ub_label),
                contents: bytemuck::bytes_of(&SkinnedDrawUniforms::default()),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });
            let bg_label = format!("relic-skinned-draw-bg-{idx}");
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(&bg_label),
                layout: &self.skin_bgl,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: buffer.as_entire_binding(),
                }],
            });
            self.draw_pool.push(PooledSkinSlot { buffer, bind_group });
        }
    }

    fn upload_draw_list(
        &mut self,
        device: &wgpu::Device,
        uploader: &mut crate::upload::BufferUploader<'_>,
        calls: &[SkinnedDrawCall<'_>],
    ) {
        self.prepared.clear();
        for (slot_idx, call) in calls.iter().enumerate() {
            self.ensure_pool_slot(device, slot_idx);
            uploader.write_buffer(
                &self.draw_pool[slot_idx].buffer,
                0,
                bytemuck::bytes_of(&call.uniforms),
            );
            self.prepared.push(PreparedSkinDraw {
                mesh_id: call.mesh_id,
                key: call.key,
                profile: call
                    .uniforms
                    .fragment_profile_for(call.key, self.formats.samples),
                palette: PreparedSkinPalette::LinearBlend(slot_idx),
                material_bg: call.material_bg.cloned(),
                cast_shadow: call.cast_shadow,
            });
        }
    }

    /// Uploads camera, legacy single-sun [`Lighting`], and pooled per-draw joint palettes for `calls`.
    pub fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        camera: &Camera,
        lighting: &Lighting,
        calls: &[SkinnedDrawCall<'_>],
    ) {
        let _ = self.default_scene_bg();
        self.flush_fallback_init(queue);
        let scene_lighting = SceneLighting::from_legacy(lighting);
        let uniforms = MeshUniforms::from_scene_lighting(camera, &scene_lighting);
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniforms));
        self.use_lit_scene_bg = false;
        let mut uploader = crate::upload::BufferUploader::from_queue(queue);
        self.upload_draw_list(device, &mut uploader, calls);
    }

    /// Uploads camera, multi-light [`SceneLighting`] (`MAX_LIGHTS = 128`), bound shadow-atlas view
    /// & comparison sampler, and pooled per-draw joint palettes for `calls`.
    pub fn prepare_lit(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        camera: &Camera,
        scene_lighting: &SceneLighting,
        shadow_view: &wgpu::TextureView,
        shadow_sampler: &wgpu::Sampler,
        calls: &[SkinnedDrawCall<'_>],
    ) {
        self.prepare_lit_ibl(
            device,
            queue,
            camera,
            scene_lighting,
            shadow_view,
            shadow_sampler,
            None,
            None,
            calls,
        );
    }

    /// Binds the cluster masks and probe light read by the next lit upload.
    pub(crate) fn set_frame_bindings(&mut self, frame: &LitFrameBindings) {
        if self.frame != *frame {
            self.frame = frame.clone();
        }
    }

    /// Uploads camera, multi-light [`SceneLighting`], shadow-atlas view & sampler, optional
    /// split-sum [`IblEnvironment`], optional [`crate::TransmissionGrabChain`] view, and pooled
    /// per-draw joint palettes for `calls`.
    #[expect(
        clippy::too_many_arguments,
        reason = "low-level skinned preparation binds camera, lighting, shadow atlas, IBL environment, and transmission grab explicitly"
    )]
    pub fn prepare_lit_ibl(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        camera: &Camera,
        scene_lighting: &SceneLighting,
        shadow_view: &wgpu::TextureView,
        shadow_sampler: &wgpu::Sampler,
        ibl: Option<&IblEnvironment>,
        grab_view: Option<&wgpu::TextureView>,
        calls: &[SkinnedDrawCall<'_>],
    ) {
        let mut uploader = crate::upload::BufferUploader::from_queue(queue);
        self.prepare_lit_ibl_with(
            device,
            &mut uploader,
            camera,
            scene_lighting,
            shadow_view,
            shadow_sampler,
            ibl,
            grab_view,
            calls,
        );
    }

    /// Like [`Self::prepare_lit_ibl`], writing uniforms and joint palettes through `uploader`.
    #[expect(
        clippy::too_many_arguments,
        reason = "low-level skinned preparation binds camera, lighting, shadow atlas, IBL environment, and transmission grab explicitly"
    )]
    pub(crate) fn prepare_lit_ibl_with(
        &mut self,
        device: &wgpu::Device,
        uploader: &mut crate::upload::BufferUploader<'_>,
        camera: &Camera,
        scene_lighting: &SceneLighting,
        shadow_view: &wgpu::TextureView,
        shadow_sampler: &wgpu::Sampler,
        ibl: Option<&IblEnvironment>,
        grab_view: Option<&wgpu::TextureView>,
        calls: &[SkinnedDrawCall<'_>],
    ) {
        self.prepare_lit_ibl_with_right(
            device,
            uploader,
            camera,
            None,
            scene_lighting,
            shadow_view,
            shadow_sampler,
            ibl,
            grab_view,
            calls,
        );
    }

    /// Like [`Self::prepare_lit_ibl_with`], also uploading an optional secondary (right-eye)
    /// [`Camera`] for single-pass stereoscopic (`VK_KHR_multiview`) rendering.
    #[expect(
        clippy::too_many_arguments,
        reason = "low-level skinned preparation binds stereo cameras, lighting, shadow atlas, IBL environment, and transmission grab explicitly"
    )]
    pub(crate) fn prepare_lit_ibl_with_right(
        &mut self,
        device: &wgpu::Device,
        uploader: &mut crate::upload::BufferUploader<'_>,
        camera: &Camera,
        right_camera: Option<&Camera>,
        scene_lighting: &SceneLighting,
        shadow_view: &wgpu::TextureView,
        shadow_sampler: &wgpu::Sampler,
        ibl: Option<&IblEnvironment>,
        grab_view: Option<&wgpu::TextureView>,
        calls: &[SkinnedDrawCall<'_>],
    ) {
        let _ = self.shared.update_lit_scene_bg_with_right(
            device,
            uploader,
            &self.uniform_buf,
            &mut self.cached_lit_scene_bg,
            camera,
            right_camera,
            scene_lighting,
            shadow_view,
            shadow_sampler,
            ibl,
            grab_view,
            &self.frame,
        );
        self.use_lit_scene_bg = true;

        self.upload_draw_list(device, uploader, calls);
    }

    /// Uploads `light_view_proj` for shadow-atlas `slot` (`0..MAX_SHADOW_MAPS`) prior to calling
    /// [`Self::draw_shadow`]. Out-of-range slot indices are ignored safely.
    pub fn upload_shadow_slot(&self, queue: &wgpu::Queue, slot: usize, light_view_proj: Mat4) {
        let mut uploader = crate::upload::BufferUploader::from_queue(queue);
        self.upload_shadow_slot_with(&mut uploader, slot, light_view_proj);
    }

    /// Like [`Self::upload_shadow_slot`], writing through `uploader`.
    pub(crate) fn upload_shadow_slot_with(
        &self,
        uploader: &mut crate::upload::BufferUploader<'_>,
        slot: usize,
        light_view_proj: Mat4,
    ) {
        let Some(buf) = self.shadow_slot_buffers.get(slot) else {
            return;
        };
        let u = SkinnedShadowLightUniforms {
            view_proj: light_view_proj.to_cols_array_2d(),
        };
        uploader.write_buffer(buf, 0, bytemuck::bytes_of(&u));
    }

    /// Uploads a dual-hemisphere octahedral point-light shadow slot into `slot`.
    pub(crate) fn upload_octa_shadow_slot_with(
        &self,
        uploader: &mut crate::upload::BufferUploader<'_>,
        slot: usize,
        position: Vec3,
        far: f32,
    ) {
        let Some(bufs) = self.octa_shadow_slot_buffers.get(slot) else {
            return;
        };
        for (hemi, buf) in bufs.iter().enumerate() {
            let u = OctaShadowSlotUniforms::new(position, far, hemi);
            uploader.write_buffer(buf, 0, bytemuck::bytes_of(&u));
        }
    }

    /// Records all prepared skinned draws (`0..self.prepared_count()`) into `pass`.
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>) {
        self.draw_range(pass, 0..self.prepared.len());
    }

    /// Records a single prepared skinned draw at `index` into `pass` (useful for back-to-front
    /// sorted transparent draws).
    pub fn draw_one(&self, pass: &mut wgpu::RenderPass<'_>, index: usize) {
        self.draw_range(pass, index..index.saturating_add(1));
    }

    /// Records a range of prepared skinned draws into `pass`.
    pub fn draw_range(&self, pass: &mut wgpu::RenderPass<'_>, range: Range<usize>) {
        let start = range.start.min(self.prepared.len());
        let end = range.end.min(self.prepared.len());
        if start >= end {
            return;
        }
        let scene_bg = if self.use_lit_scene_bg {
            self.cached_lit_scene_bg
                .as_ref()
                .map_or_else(|| self.default_scene_bg(), |(_, bg)| bg)
        } else {
            self.default_scene_bg()
        };

        for item in &self.prepared[start..end] {
            let Some(mesh) = self.meshes.get(&item.mesh_id) else {
                continue;
            };
            if mesh.index_count == 0 {
                continue;
            }
            let mat_bg = item
                .material_bg
                .as_ref()
                .unwrap_or_else(|| self.shared.defaults.bind_group());

            let (pipeline, draw_bg) = match item.palette {
                PreparedSkinPalette::LinearBlend(slot) => (
                    self.pipeline_for(item.key, item.profile),
                    &self.draw_pool[slot].bind_group,
                ),
                PreparedSkinPalette::DualQuaternion(slot) => (
                    self.dqs_pipeline_for(item.key, item.profile),
                    &self.dqs_draw_pool[slot].bind_group,
                ),
            };
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, scene_bg, &[]);
            pass.set_bind_group(1, mat_bg, &[]);
            pass.set_bind_group(2, draw_bg, &[]);
            pass.set_vertex_buffer(0, mesh.vertex_buf.slice(..));
            let lightmap_uvs = mesh.lightmap_uv_buf.as_ref();
            let lightmap_uvs = lightmap_uvs.unwrap_or_else(|| self.shared.no_lightmap_uvs());
            pass.set_vertex_buffer(1, lightmap_uvs.slice(..));
            pass.set_index_buffer(mesh.index_buf.slice(..), wgpu::IndexFormat::Uint16);
            pass.draw_indexed(0..mesh.index_count, 0, 0..1);
        }
    }

    /// Records all shadow-casting (`cast_shadow == true`) prepared skinned draws into an active
    /// [`crate::ShadowAtlas`] depth render pass for `slot` (`0..MAX_SHADOW_MAPS`).
    ///
    /// Call [`crate::ShadowAtlas::set_tile_viewport`] before calling this method; this method
    /// binds its own skinned depth shadow pipeline automatically.
    pub fn draw_shadow(&self, pass: &mut wgpu::RenderPass<'_>, slot: usize) {
        self.draw_shadow_range(pass, slot, 0..self.prepared.len());
    }

    /// Records a single shadow-casting prepared skinned draw at `index` into `pass` for `slot`.
    pub fn draw_shadow_one(&self, pass: &mut wgpu::RenderPass<'_>, slot: usize, index: usize) {
        self.draw_shadow_range(pass, slot, index..index.saturating_add(1));
    }

    /// Records shadow-casting prepared skinned draws within `range` into `pass` for `slot`.
    pub fn draw_shadow_range(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        slot: usize,
        range: Range<usize>,
    ) {
        let start = range.start.min(self.prepared.len());
        let end = range.end.min(self.prepared.len());
        if start >= end {
            return;
        }
        let light_bg = &self.shadow_slot_bgs[slot.min(MAX_SHADOW_MAPS - 1)];
        let mut bound_dqs: Option<bool> = None;

        for item in &self.prepared[start..end] {
            if !item.cast_shadow {
                continue;
            }
            let Some(mesh) = self.meshes.get(&item.mesh_id) else {
                continue;
            };
            if mesh.index_count == 0 {
                continue;
            }
            let (is_dqs, draw_bg) = match item.palette {
                PreparedSkinPalette::LinearBlend(s) => (false, &self.draw_pool[s].bind_group),
                PreparedSkinPalette::DualQuaternion(s) => (true, &self.dqs_draw_pool[s].bind_group),
            };
            if bound_dqs != Some(is_dqs) {
                pass.set_pipeline(if is_dqs {
                    self.dqs_shadow_pipeline()
                } else {
                    self.shadow_pipeline()
                });
                pass.set_bind_group(0, light_bg, &[]);
                bound_dqs = Some(is_dqs);
            }
            pass.set_bind_group(1, draw_bg, &[]);
            pass.set_vertex_buffer(0, mesh.vertex_buf.slice(..));
            pass.set_index_buffer(mesh.index_buf.slice(..), wgpu::IndexFormat::Uint16);
            pass.draw_indexed(0..mesh.index_count, 0, 0..1);
        }
    }

    /// Records shadow-casting prepared skinned draws within `range` into an active octahedral
    /// point-light shadow hemisphere pass for `(slot, hemisphere)`.
    pub(crate) fn draw_octa_shadow_range(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        slot: usize,
        hemisphere: usize,
        range: Range<usize>,
    ) {
        let start = range.start.min(self.prepared.len());
        let end = range.end.min(self.prepared.len());
        if start >= end {
            return;
        }
        let light_bg = &self.octa_shadow_slot_bgs[slot.min(MAX_SHADOW_MAPS - 1)][hemisphere.min(1)];
        let mut bound_dqs: Option<bool> = None;

        for item in &self.prepared[start..end] {
            if !item.cast_shadow {
                continue;
            }
            let Some(mesh) = self.meshes.get(&item.mesh_id) else {
                continue;
            };
            if mesh.index_count == 0 {
                continue;
            }
            let (is_dqs, draw_bg) = match item.palette {
                PreparedSkinPalette::LinearBlend(s) => (false, &self.draw_pool[s].bind_group),
                PreparedSkinPalette::DualQuaternion(s) => (true, &self.dqs_draw_pool[s].bind_group),
            };
            if bound_dqs != Some(is_dqs) {
                pass.set_pipeline(if is_dqs {
                    self.dqs_octa_shadow_pipeline()
                } else {
                    self.octa_shadow_pipeline()
                });
                pass.set_bind_group(0, light_bg, &[]);
                bound_dqs = Some(is_dqs);
            }
            pass.set_bind_group(1, draw_bg, &[]);
            pass.set_vertex_buffer(0, mesh.vertex_buf.slice(..));
            pass.set_index_buffer(mesh.index_buf.slice(..), wgpu::IndexFormat::Uint16);
            pass.draw_indexed(0..mesh.index_count, 0, 0..1);
        }
    }
    /// Shared `@group(2)` [`SkinnedDrawUniforms`] bind-group layout (used by
    /// [`crate::OutlineMaskPipeline`] to stamp skinned meshes with zero extra uniform uploads).
    #[inline]
    pub fn skin_bind_group_layout(&self) -> &wgpu::BindGroupLayout {
        &self.skin_bgl
    }

    /// Stamps prepared skinned draws within `range` into an active selection outline mask pass
    /// using `outline_pipeline`.
    pub fn draw_outline_mask_range(
        &self,
        outline_pipeline: &crate::OutlineMaskPipeline,
        pass: &mut wgpu::RenderPass<'_>,
        range: Range<usize>,
    ) {
        let start = range.start.min(self.prepared.len());
        let end = range.end.min(self.prepared.len());
        for item in &self.prepared[start..end] {
            let Some(mesh) = self.meshes.get(&item.mesh_id) else {
                continue;
            };
            if mesh.index_count == 0 {
                continue;
            }
            match item.palette {
                PreparedSkinPalette::LinearBlend(slot) => {
                    outline_pipeline.draw_skinned_buffers(
                        pass,
                        &self.draw_pool[slot].bind_group,
                        &mesh.vertex_buf,
                        &mesh.index_buf,
                        mesh.index_count,
                    );
                }
                PreparedSkinPalette::DualQuaternion(slot) => {
                    let (cam_bg, cam_bgl) = outline_pipeline.camera_bind_group_and_layout();
                    pass.set_pipeline(self.dqs_outline_pipeline(cam_bgl));
                    pass.set_bind_group(0, cam_bg, &[]);
                    pass.set_bind_group(1, &self.dqs_draw_pool[slot].bind_group, &[]);
                    pass.set_vertex_buffer(0, mesh.vertex_buf.slice(..));
                    pass.set_index_buffer(mesh.index_buf.slice(..), wgpu::IndexFormat::Uint16);
                    pass.draw_indexed(0..mesh.index_count, 0, 0..1);
                }
            }
        }
    }

    /// Stamps a single prepared skinned draw at `index` into an active selection outline mask pass.
    pub fn draw_outline_mask_one(
        &self,
        outline_pipeline: &crate::OutlineMaskPipeline,
        pass: &mut wgpu::RenderPass<'_>,
        index: usize,
    ) {
        self.draw_outline_mask_range(outline_pipeline, pass, index..index.saturating_add(1));
    }
}
#[cfg(test)]
mod tests {
    use std::f32::consts::FRAC_PI_2;

    use glam::{Quat, Vec3};
    use relic_core::{PerspectiveCamera, StandardMaterial, Vertex};

    use super::*;
    use crate::mesh::instance_ext::TRANSLUCENT_THICKNESS;
    use crate::{
        DEFAULT_SHADOW_BIAS, GpuContext, GpuLight, GpuShadowSlot, InstanceData, InstancedMeshPass,
        OffscreenTarget, ShadowAtlas, ShadowPass, directional_shadow_matrix,
    };

    #[test]
    fn skin_vertex_and_draw_uniforms_are_16_byte_aligned_and_quantize_weights_cleanly() {
        assert_eq!(MAX_GPU_JOINTS, 64);
        assert_eq!(std::mem::size_of::<GpuSkinVertex>(), 48);
        assert_eq!(std::mem::size_of::<GpuSkinVertex>() % 16, 0);
        assert_eq!(std::mem::size_of::<SkinnedDrawUniforms>(), 4256);
        assert_eq!(std::mem::size_of::<SkinnedDrawUniforms>() % 16, 0);
        assert!(std::mem::size_of::<SkinnedDrawUniforms>() <= 16_384);
        assert_eq!(std::mem::size_of::<SkinnedShadowLightUniforms>(), 64);
        assert_eq!(std::mem::size_of::<SkinnedShadowLightUniforms>() % 16, 0);

        let v = GpuSkinVertex::new(
            [0.0, 1.5, 0.0],
            [0.0, 0.0, 1.0],
            [0.5, 0.75],
            [0, 1, 2, 3],
            [0.5, 0.5, 0.0, 0.0],
        );
        let sum_u32: u32 = v.weights.iter().copied().map(u32::from).sum();
        assert_eq!(
            sum_u32, 65535,
            "quantized Unorm16x4 weights must sum to exact 1.0 (65535)"
        );
        let unpacked = v.normalized_weights();
        assert!((unpacked[0] - 0.5).abs() < 1e-4 && (unpacked[1] - 0.5).abs() < 1e-4);

        let zero_fallback =
            GpuSkinVertex::new([0.0; 3], [0.0, 1.0, 0.0], [0.0; 2], [2, 0, 0, 0], [0.0; 4]);
        assert_eq!(zero_fallback.weights, [65535, 0, 0, 0]);
    }

    #[test]
    fn a_translucent_material_packs_its_shares_into_the_skinned_volume_slot() {
        let joints = [Mat4::IDENTITY];
        let opaque =
            SkinnedDrawUniforms::from_standard_material(&joints, &StandardMaterial::default());
        assert!(opaque.extra_params[2] >= 0.0);
        assert_eq!(&opaque.volume_iridescence[..3], &[0.0; 3]);

        let leaf = StandardMaterial::default()
            .with_translucency_linear(0.5, [1.0, 0.8, 0.2])
            .with_iridescence(0.75, 1.3);
        let packed = SkinnedDrawUniforms::from_standard_material(&joints, &leaf);
        assert_eq!(packed.extra_params[2], TRANSLUCENT_THICKNESS);
        assert_eq!(packed.volume_iridescence, [0.5, 0.4, 0.1, 0.75]);

        // Refraction wins: glass keeps its thickness and absorption.
        let glass = StandardMaterial::tinted_glass(0x2fd0a0, 0.5);
        let refractive = SkinnedDrawUniforms::from_standard_material(
            &joints,
            &glass.with_translucency(0.5, 0xffffff),
        );
        assert_eq!(refractive.extra_params[2], 0.5);
        assert_eq!(
            refractive.volume_iridescence,
            SkinnedDrawUniforms::from_standard_material(&joints, &glass).volume_iridescence
        );
    }

    #[test]
    fn the_later_of_translucency_and_a_volume_builder_wins_on_a_skinned_mesh() {
        let plain = SkinnedDrawUniforms::new(&[Mat4::IDENTITY], [1.0; 3]);
        let glass = plain.with_transmission(1.0, 1.5, 0.5);
        let leaf = glass.with_translucency([0.5, 0.4, 0.1]);
        // Translucency last: transmission off, the slot holds its shares.
        assert_eq!(leaf.physical_params[2], 0.0);
        assert_eq!(leaf.extra_params[2], TRANSLUCENT_THICKNESS);
        assert_eq!(&leaf.volume_iridescence[..3], &[0.5, 0.4, 0.1]);
        // A volume builder last: translucency ends and the volume starts clear.
        let thick = leaf.with_thickness(0.25);
        assert_eq!(thick.extra_params[2], 0.25);
        assert_eq!(&thick.volume_iridescence[..3], &[0.0; 3]);
        let clear = leaf.with_transmission(1.0, 1.5, 0.5);
        assert_eq!(clear.physical_params[2], 1.0);
        assert_eq!(clear.extra_params[2], 0.5);
        assert_eq!(&clear.volume_iridescence[..3], &[0.0; 3]);
        let tinted = leaf.with_volume_absorption([0.0, 2.0, 0.0]);
        assert_eq!(tinted.extra_params[2], 0.0);
        assert_eq!(&tinted.volume_iridescence[..3], &[0.0, 2.0, 0.0]);
        // A refractive volume is left alone by the volume builders.
        assert_eq!(glass.with_volume_absorption([0.0; 3]).extra_params[2], 0.5);
    }

    /// Builds a segmented vertical square bar spanning `x, z in [-half_w, +half_w]`, `y in [0.0, height]`
    /// bound to 2 bones: joint `0` at `(0, 0, 0)` and joint `1` hinged at `(0, 1.0, 0)`.
    fn build_two_bone_segmented_bar(
        half_w: f32,
        height: f32,
        rings: u32,
    ) -> (Vec<GpuSkinVertex>, Vec<u16>) {
        let mut vertices = Vec::new();
        let mut indices = Vec::new();

        let weight_for_y = |y: f32| -> ([u16; 4], [f32; 4]) {
            let w1 = ((y - 0.85) / 0.30).clamp(0.0, 1.0);
            ([0, 1, 0, 0], [1.0 - w1, w1, 0.0, 0.0])
        };

        // Four outward CCW side faces (+Z, +X, -Z, -X) subdivided into `rings` vertical segments.
        let faces: [([f32; 3], [[f32; 2]; 2]); 4] = [
            ([0.0, 0.0, 1.0], [[-half_w, half_w], [half_w, half_w]]),
            ([1.0, 0.0, 0.0], [[half_w, half_w], [half_w, -half_w]]),
            ([0.0, 0.0, -1.0], [[half_w, -half_w], [-half_w, -half_w]]),
            ([-1.0, 0.0, 0.0], [[-half_w, -half_w], [-half_w, half_w]]),
        ];

        for (normal, [c0, c1]) in faces {
            let base = vertices.len() as u16;
            for r in 0..=rings {
                let v_frac = r as f32 / rings as f32;
                let y = height * v_frac;
                let (joints, weights) = weight_for_y(y);
                vertices.push(GpuSkinVertex::new(
                    [c0[0], y, c0[1]],
                    normal,
                    [0.0, v_frac],
                    joints,
                    weights,
                ));
                vertices.push(GpuSkinVertex::new(
                    [c1[0], y, c1[1]],
                    normal,
                    [1.0, v_frac],
                    joints,
                    weights,
                ));
            }
            for r in 0..rings as u16 {
                let row0 = base + r * 2;
                let row1 = row0 + 2;
                // CCW outward: (row0, row0+1, row1+1) and (row0, row1+1, row1)
                indices.extend_from_slice(&[row0, row0 + 1, row1 + 1, row0, row1 + 1, row1]);
            }
        }

        // Top cap at `y = height` (+Y normal, 100% joint 1).
        let top_base = vertices.len() as u16;
        let (tj, tw) = weight_for_y(height);
        for ([x, z], uv) in [
            ([-half_w, half_w], [0.0, 1.0]),
            ([half_w, half_w], [1.0, 1.0]),
            ([half_w, -half_w], [1.0, 0.0]),
            ([-half_w, -half_w], [0.0, 0.0]),
        ] {
            vertices.push(GpuSkinVertex::new(
                [x, height, z],
                [0.0, 1.0, 0.0],
                uv,
                tj,
                tw,
            ));
        }
        indices.extend_from_slice(&[
            top_base,
            top_base + 1,
            top_base + 2,
            top_base,
            top_base + 2,
            top_base + 3,
        ]);

        let _ = Vertex {
            pos: [0.0; 3],
            normal: [0.0, 1.0, 0.0],
            uv: [0.0; 2],
        };
        (vertices, indices)
    }

    #[test]
    fn skinned_mesh_pass_bends_2_bone_bar_and_casts_bent_animated_pcf_shadow_onto_floor() {
        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let formats = TargetFormats {
            samples: 1,
            ..TargetFormats::default()
        };
        let (w, h) = (160_u32, 128_u32);
        let target = OffscreenTarget::new(&gpu.device, w, h, formats);
        let atlas = ShadowAtlas::with_size(&gpu.device, 1024);
        let shadow_pass = ShadowPass::new(&gpu.device);

        // Camera views the 2-bone bar (`y in 0..2`) and the floor (`y = 0`):
        // - Unbent top tip `(0.0, 1.78, 0.0)` projects into the upper sky above the floor horizon.
        // - Bent `+X` arm `(0.78, 1.0, 0.0)` projects clearly to the right of the vertical trunk.
        // - Floor point `(0.78, 0.0, -0.22)` sits directly under the bent `+X` arm's directional shadow!
        let cam = PerspectiveCamera::new(0.82, w as f32 / h as f32, 0.1, 40.0)
            .look_at(Vec3::new(0.25, 1.18, 3.55), Vec3::new(0.32, 0.85, 0.0));

        let mut floor_pass = InstancedMeshPass::planes(&gpu.device, formats, 2);
        let floor_inst = [InstanceData::new(
            Vec3::ZERO,
            Vec3::new(5.0, 1.0, 2.4),
            Quat::IDENTITY,
            [0.88, 0.88, 0.88],
        )
        .with_metallic(0.0)
        .with_roughness(0.75)
        .unfogged()];

        let mut skinned_pass = SkinnedMeshPass::new(&gpu.device, formats);
        let (bar_verts, bar_indices) = build_two_bone_segmented_bar(0.17, 2.0, 16);
        skinned_pass.upload_mesh(&gpu.device, 1, &bar_verts, &bar_indices);
        assert!(skinned_pass.has_mesh(1));
        assert_eq!(skinned_pass.cached_mesh_count(), 1);

        // Overhead directional light tilted slightly from +Z (`(0, 1, 0.22)`) so an arm overhanging
        // `(x = 0.78, y = 1.0, z = 0.0)` casts its shadow onto `(x = 0.78, y = 0.0, z = -0.22)`.
        let sun_dir = Vec3::new(0.0, 1.0, 0.22);
        let sun_vp = directional_shadow_matrix(sun_dir, Vec3::new(0.3, 0.7, 0.0), 3.2);
        shadow_pass.upload_slot(&gpu.queue, 0, sun_vp);
        skinned_pass.upload_shadow_slot(&gpu.queue, 0, sun_vp);

        let mut shadows = [GpuShadowSlot::zeroed(); MAX_SHADOW_MAPS];
        shadows[0] = atlas.slot_descriptor(0, 1, sun_vp, DEFAULT_SHADOW_BIAS);
        let lighting = SceneLighting {
            ambient_intensity: 0.08,
            environment_intensity: 0.0,
            rim_intensity: 0.0,
            lights: vec![GpuLight::directional(sun_dir, [1.0, 1.0, 1.0], 1.6).with_shadow_slot(0)],
            shadows,
            shadow_count: 1,
            shadow_atlas_size: atlas.size() as f32,
            ..SceneLighting::default()
        };

        // Joint 0 bind is identity at `(0, 0, 0)`; Joint 1 bind pivot is `(0, 1.0, 0)`.
        let ibm_0 = Mat4::IDENTITY;
        let ibm_1 = Mat4::from_translation(Vec3::new(0.0, -1.0, 0.0));

        let unbent_joints = [
            Mat4::IDENTITY * ibm_0,
            Mat4::from_translation(Vec3::Y) * ibm_1,
        ];
        // Rotate Joint 1 by -90° around Z at pivot `(0, 1.0, 0)`, bending `y in 1..2` horizontally along +X!
        let bent_world_1 =
            Mat4::from_rotation_translation(Quat::from_rotation_z(-FRAC_PI_2), Vec3::Y);
        let bent_joints = [Mat4::IDENTITY * ibm_0, bent_world_1 * ibm_1];

        let render_pose =
            |sp: &mut SkinnedMeshPass, fp: &mut InstancedMeshPass, joints: &[Mat4; 2]| -> Vec<u8> {
                fp.upload_lit(
                    &gpu.device,
                    &gpu.queue,
                    &cam,
                    &lighting,
                    atlas.view(),
                    atlas.sampler(),
                    &floor_inst,
                );
                let skin_u = SkinnedDrawUniforms::new(joints, [0.95, 0.35, 0.12])
                    .with_metallic(0.1)
                    .with_roughness(0.45)
                    .unfogged();
                let calls = [SkinnedDrawCall::new(1, skin_u)];
                sp.prepare_lit(
                    &gpu.device,
                    &gpu.queue,
                    &cam,
                    &lighting,
                    atlas.view(),
                    atlas.sampler(),
                    &calls,
                );

                let mut enc = gpu.device.create_command_encoder(&Default::default());
                {
                    let mut spass = atlas.begin_pass(&mut enc);
                    atlas.set_tile_viewport(&mut spass, 0, 1);
                    shadow_pass.bind_pipeline(&mut spass);
                    fp.draw_shadow(&mut spass, shadow_pass.slot_bind_group(0), 0..1);
                    sp.draw_shadow(&mut spass, 0);
                }
                {
                    let mut cpass = target.begin(&mut enc, wgpu::Color::BLACK);
                    fp.draw(&mut cpass);
                    sp.draw(&mut cpass);
                }
                gpu.queue.submit([enc.finish()]);
                target.read_rgba(&gpu.device, &gpu.queue).expect("readback")
            };

        let unbent_rgba = render_pose(&mut skinned_pass, &mut floor_pass, &unbent_joints);
        let bent_rgba = render_pose(&mut skinned_pass, &mut floor_pass, &bent_joints);

        let sample_world = |rgba: &[u8], world: Vec3| -> [u8; 3] {
            let [sx, sy] = cam
                .project_to_screen(world, w as f32, h as f32)
                .expect("point must project inside viewport");
            let x = (sx.floor() as i32).clamp(0, w as i32 - 1) as u32;
            let y = (sy.floor() as i32).clamp(0, h as i32 - 1) as u32;
            let idx = ((y * w + x) * 4) as usize;
            [rgba[idx], rgba[idx + 1], rgba[idx + 2]]
        };

        // 1) Unbent top `(0.0, 1.75, 0.17)` has orange bar pixels when unbent, and pure black sky `(0,0,0)` when bent!
        let top_unbent = sample_world(&unbent_rgba, Vec3::new(0.0, 1.75, 0.17));
        let top_bent = sample_world(&bent_rgba, Vec3::new(0.0, 1.75, 0.17));
        assert!(
            top_unbent[0] > 100 && top_unbent[0] > top_unbent[2] + 50,
            "unbent bar top must appear at (0, 1.75), got {top_unbent:?}"
        );
        assert_eq!(
            top_bent,
            [0, 0, 0],
            "after 90-deg +X bend, unbent top (0, 1.75) must be empty background, got {top_bent:?}"
        );

        // 2) Bent `+X` region `(0.78, 1.0, 0.17)` (`x > 0.6`!) is empty before bending and brightly rendered after bending!
        let arm_unbent = sample_world(&unbent_rgba, Vec3::new(0.78, 1.0, 0.17));
        let arm_bent = sample_world(&bent_rgba, Vec3::new(0.78, 1.0, 0.17));
        assert_eq!(
            arm_unbent,
            [0, 0, 0],
            "before bending, +X region (0.78, 1.0) must be empty background, got {arm_unbent:?}"
        );
        assert!(
            arm_bent[0] > 100 && arm_bent[0] > arm_bent[2] + 50,
            "bent +X arm (x = 0.78 > 0.6) must render orange bar pixels, got {arm_bent:?}"
        );

        // 3) Cast PCF shadow on the floor at `(0.78, 0.0, -0.22)` bends along `+X` too:
        //    brightly lit when the bar is vertical, and darkened by the overhanging `+X` arm when bent!
        let floor_shadow_unbent = sample_world(&unbent_rgba, Vec3::new(0.78, 0.0, -0.22));
        let floor_shadow_bent = sample_world(&bent_rgba, Vec3::new(0.78, 0.0, -0.22));
        let floor_open_bent = sample_world(&bent_rgba, Vec3::new(0.78, 0.0, 0.55));
        assert!(
            floor_shadow_unbent[0] > floor_shadow_bent[0] + 65
                && floor_open_bent[0] > floor_shadow_bent[0] + 65,
            "cast floor shadow must bend along +X under the bent arm (unbent_floor={floor_shadow_unbent:?}, bent_shadow={floor_shadow_bent:?}, open_floor={floor_open_bent:?})"
        );

        // 4) Dynamic vertex update (`update_mesh_vertices`) + multi-draw pooling:
        //    shift base vertices by +0.15 along Y (simulating a morph target) and draw two characters
        //    in the same frame with distinct pooled joint palettes!
        let morphed_verts: Vec<GpuSkinVertex> = bar_verts
            .iter()
            .map(|v| {
                let mut mv = *v;
                mv.pos[1] += 0.15;
                mv
            })
            .collect();
        assert!(skinned_pass.update_mesh_vertices(&gpu.device, &gpu.queue, 1, &morphed_verts));
        let left_char = SkinnedDrawUniforms::new(
            &[
                Mat4::from_translation(Vec3::new(-0.9, 0.0, 0.0)),
                Mat4::from_translation(Vec3::new(-0.9, 0.0, 0.0)),
            ],
            [0.1, 0.9, 0.2],
        )
        .emissive()
        .unfogged();
        let right_char = SkinnedDrawUniforms::new(&bent_joints, [0.1, 0.3, 1.0])
            .emissive()
            .unfogged();
        skinned_pass.prepare(
            &gpu.device,
            &gpu.queue,
            &cam,
            &Lighting::default(),
            &[
                SkinnedDrawCall::new(1, left_char),
                SkinnedDrawCall::new(1, right_char),
            ],
        );
        assert_eq!(skinned_pass.prepared_count(), 2);
        assert!(skinned_pass.pool_capacity() >= 2);

        let mut enc = gpu.device.create_command_encoder(&Default::default());
        {
            let mut cpass = target.begin(&mut enc, wgpu::Color::BLACK);
            skinned_pass.draw(&mut cpass);
        }
        gpu.queue.submit([enc.finish()]);
        let two_chars = target.read_rgba(&gpu.device, &gpu.queue).expect("readback");
        let left_px = sample_world(&two_chars, Vec3::new(-0.9, 1.2, 0.17));
        let right_px = sample_world(&two_chars, Vec3::new(0.95, 1.0, 0.17));
        assert!(
            left_px[1] > 220 && left_px[1] > left_px[2] + 90 && left_px[1] > left_px[0] + 120,
            "first pooled skinned draw must keep its green color & left pose, got {left_px:?}"
        );
        assert!(
            right_px[2] > 220 && right_px[2] > right_px[1] + 80 && right_px[2] > right_px[0] + 120,
            "second pooled skinned draw must keep its blue color & morphed +X bent pose, got {right_px:?}"
        );
    }

    #[test]
    fn skinned_multiview_wgsl_has_unique_locations_and_compiles() {
        use wgpu::naga::front::wgsl;
        use wgpu::naga::valid::{Capabilities, ValidationFlags, Validator};

        for shader_f16 in [false, true] {
            let caps = if shader_f16 {
                Capabilities::SHADER_FLOAT16
            } else {
                Capabilities::empty()
            };
            let mono = shaders::build_skinned_wgsl(shader_f16);
            assert_eq!(mono.starts_with("enable f16;"), shader_f16);
            let mono_mod = wgsl::parse_str(&mono).expect("parse mono skinned WGSL");
            Validator::new(ValidationFlags::all(), caps)
                .validate(&mono_mod)
                .expect("validate mono skinned WGSL");

            let mv = shaders::patch_skinned_wgsl_for_multiview(&mono);
            assert_eq!(mv.starts_with("enable f16;"), shader_f16);
            assert!(
                mv.contains("@builtin(view_index) view_index: u32"),
                "missing @builtin(view_index)"
            );
            assert!(
                mv.contains("@location(7) @interpolate(flat) view_index: u32"),
                "missing @location(7) view_index in VertOut"
            );
            assert!(mv.contains("_skinned_view_index = in.view_index;"));
            assert!(mv.contains("u.view_proj_right"));
            assert!(mv.contains("u.camera_pos_right.xyz"));
            assert!(mv.contains("tonemap_agx"));

            let mv_mod = wgsl::parse_str(&mv).expect("parse multiview skinned WGSL");
            Validator::new(ValidationFlags::all(), caps | Capabilities::MULTIVIEW)
                .validate(&mv_mod)
                .expect("validate multiview skinned WGSL");
        }
        let mv = shaders::patch_skinned_wgsl_for_multiview(&shaders::build_skinned_wgsl(false));

        let vert_out = mv
            .split("struct VertOut {")
            .nth(1)
            .and_then(|s| s.split("};").next())
            .expect("VertOut block");
        let mut seen = std::collections::HashSet::new();
        for part in vert_out.split("@location(").skip(1) {
            let loc: u32 = part
                .split(')')
                .next()
                .expect("closed @location")
                .parse()
                .expect("integer @location");
            assert!(
                seen.insert(loc),
                "duplicate @location({loc}) in SkinnedMeshPass VertOut:\n{vert_out}"
            );
        }

        let Ok(gpu) =
            crate::GpuContext::headless_with(crate::GpuContextOptions::new().with_multiview(true))
        else {
            return;
        };
        if crate::supports_multiview(&gpu.device) {
            let shared = Arc::new(SharedMeshResources::new(&gpu.device));
            let pass = SkinnedMeshPass::with_shared_resources_multiview(
                &gpu.device,
                TargetFormats::single_sample(),
                std::num::NonZeroU32::new(0b11),
                Arc::clone(&shared),
            );
            for profile in [
                SkinnedFragmentProfile::Full,
                SkinnedFragmentProfile::PhysicalSolid,
                SkinnedFragmentProfile::LeanSolid,
                SkinnedFragmentProfile::UnlitSolid,
            ] {
                let _ = pass.pipeline_for(MeshPipelineKey::OPAQUE, profile);
            }
            if crate::supports_multiview_samples(&gpu.device, 2) {
                let msaa_pass = SkinnedMeshPass::with_shared_resources_multiview(
                    &gpu.device,
                    TargetFormats {
                        samples: 2,
                        ..TargetFormats::default()
                    },
                    std::num::NonZeroU32::new(0b11),
                    shared,
                );
                let _ = msaa_pass.pipeline_for(
                    MeshPipelineKey::OPAQUE.with_alpha_to_coverage(true),
                    SkinnedFragmentProfile::Coverage,
                );
            }
        }
    }

    #[test]
    fn skinned_fragment_profiles_classify_materials_and_match_full_shader_output() {
        let key = MeshPipelineKey::OPAQUE;
        let std_mat = StandardMaterial::dielectric_hex(0x4488cc, 0.45);
        assert_eq!(
            SkinnedFragmentProfile::from_standard_material(&std_mat, key, 1),
            SkinnedFragmentProfile::LeanSolid
        );
        let unlit_mat = StandardMaterial::dielectric_hex(0x22cc88, 0.5).with_emissive(-1.0);
        let unlit_u = SkinnedDrawUniforms::from_standard_material(&[Mat4::IDENTITY], &unlit_mat);
        assert!(unlit_u.emissive_fog_shadow[0] < 0.0);
        assert_eq!(
            unlit_u.fragment_profile(key),
            SkinnedFragmentProfile::UnlitSolid
        );
        let coated_mat = StandardMaterial::clearcoat_paint(0xaa3344, 0.4, 0.08);
        assert_eq!(
            SkinnedFragmentProfile::from_standard_material(&coated_mat, key, 1),
            SkinnedFragmentProfile::PhysicalSolid
        );
        let cutout_mat = std_mat.with_alpha_cutoff(0.5);
        assert_eq!(
            SkinnedFragmentProfile::from_standard_material(&cutout_mat, key, 4),
            SkinnedFragmentProfile::Full
        );
        let cov_mat = cutout_mat.with_alpha_to_coverage(true);
        let cov_key = key.with_alpha_to_coverage(true);
        assert_eq!(
            SkinnedFragmentProfile::from_standard_material(&cov_mat, cov_key, 1),
            SkinnedFragmentProfile::Full
        );
        assert_eq!(
            SkinnedFragmentProfile::from_standard_material(&cov_mat, cov_key, 2),
            SkinnedFragmentProfile::Coverage
        );

        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let formats = TargetFormats::single_sample();
        let target = OffscreenTarget::new(&gpu.device, 64, 64, formats);
        let atlas = ShadowAtlas::new_lazy(&gpu.device);
        let cam = PerspectiveCamera::new(0.8, 1.0, 0.1, 20.0)
            .look_at(Vec3::new(0.0, 1.0, 2.2), Vec3::new(0.0, 1.0, 0.0));
        let mut pass = SkinnedMeshPass::new(&gpu.device, formats);
        let (verts, indices) = build_two_bone_segmented_bar(0.6, 2.0, 4);
        pass.upload_mesh(&gpu.device, 1, &verts, &indices);
        let lighting = SceneLighting {
            lights: vec![GpuLight::directional(
                Vec3::new(0.3, 0.7, 0.6),
                [1.0, 0.95, 0.9],
                1.4,
            )],
            ..SceneLighting::default()
        };

        let render_with = |pass: &mut SkinnedMeshPass, u: SkinnedDrawUniforms| -> [u8; 4] {
            let calls = [SkinnedDrawCall::new(1, u)];
            pass.prepare_lit(
                &gpu.device,
                &gpu.queue,
                &cam,
                &lighting,
                atlas.dummy_view(),
                atlas.sampler(),
                &calls,
            );
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            {
                let mut rpass = target.begin(&mut enc, wgpu::Color::BLACK);
                pass.draw(&mut rpass);
            }
            gpu.queue.submit([enc.finish()]);
            let rgba = target.read_rgba(&gpu.device, &gpu.queue).expect("readback");
            let idx = (32 * 64 + 32) * 4;
            [rgba[idx], rgba[idx + 1], rgba[idx + 2], rgba[idx + 3]]
        };

        // Compare LeanSolid against Full (forced via tiny alpha_cutoff = 1e-4 on opaque alpha=1.0).
        let base_u =
            SkinnedDrawUniforms::from_standard_material(&[Mat4::IDENTITY; 2], &std_mat).unfogged();
        assert_eq!(
            base_u.fragment_profile(key),
            SkinnedFragmentProfile::LeanSolid
        );
        let full_u = base_u.with_alpha_cutoff(1.0e-4);
        assert_eq!(full_u.fragment_profile(key), SkinnedFragmentProfile::Full);
        let px_lean = render_with(&mut pass, base_u);
        let px_full = render_with(&mut pass, full_u);
        for c in 0..3 {
            assert!(
                px_lean[c].abs_diff(px_full[c]) <= 1,
                "LeanSolid {px_lean:?} must match Full {px_full:?}"
            );
        }

        // Compare UnlitSolid against Full unlit early-out.
        let unlit_solid =
            SkinnedDrawUniforms::from_standard_material(&[Mat4::IDENTITY; 2], &unlit_mat)
                .unfogged();
        let unlit_cutout = unlit_solid.with_alpha_cutoff(1.0e-4);
        let px_unlit_solid = render_with(&mut pass, unlit_solid);
        let px_unlit_full = render_with(&mut pass, unlit_cutout);
        assert_eq!(px_unlit_solid, px_unlit_full);
    }
}
