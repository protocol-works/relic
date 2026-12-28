//! Zero-compute, hardware-instanced Vertex Animation Texture (VAT) pass ([`VatMeshPass`]) with
//! Dual-Tile 16-Bit `Rgba8Unorm` position unpacking, separable Catmull-Rom bicubic surface
//! evaluation (`subdivision = 1..=4`), analytical tangent-derivative normals
//! (`normalize(cross(∂P/∂v, ∂P/∂u))`), full 128-light Cook-Torrance + `PhysicalMaterial` + split-sum
//! IBL + 9-tap PCF CSM shadow receiving, real-time CSM shadow casting, and silhouette selection
//! outline mask stamping.
//!
//! Requires only [`wgpu::Features::empty()`] and [`wgpu::Limits::downlevel_defaults()`]: zero
//! compute shaders, zero storage buffers, and `<= 16 KiB` uniform buffers.

mod carrier;
mod lightmap;
mod wgsl;

pub(crate) use carrier::VatFragmentProfile;
use carrier::{CachedCarrierGpu, build_carrier_gpu};

use std::collections::HashMap;
use std::ops::Range;
use std::sync::{Arc, OnceLock};

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use relic_core::{Aabb, Camera};
use wgpu::util::DeviceExt;

use crate::context::{COVERAGE_BLEND, DEPTH_FORMAT, TargetFormats, color_target, uniform_entry};
use crate::ibl::IblEnvironment;
use crate::irradiance_volume::LitFrameBindings;
use crate::mesh::lean_wgsl::{LEAN_TEXTURED_INSTANCE_ATTRS, LEAN_UNTEXTURED_INSTANCE_ATTRS};
use crate::mesh::lightmap_uv::LIGHTMAP_UV_STRIDE;
use crate::mesh::{
    INSTANCE_ATTRS, InstanceData, LIGHTMAP_UV_ATTRS, Lighting, MeshPipelineKey, MeshUniforms,
    SceneBindGroupKey, SceneLighting, SharedMeshResources,
};
use crate::post::OUTLINE_MASK_FORMAT;
use crate::shadow::{MAX_SHADOW_MAPS, OctaShadowSlotUniforms};

/// Static carrier vertex storing normalized `[0.0..=1.0]` `(u, v)` surface coordinates (8 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuVatCarrierVertex {
    /// Normalized `(u, v)` coordinates across the control grid (`0.0..=1.0`).
    pub uv: [f32; 2],
}

/// Per-source `@group(2)` GPU uniform block holding world/local dequantization bounds and control
/// grid dimensions (32 bytes = `2 × 16` B, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct VatUniforms {
    /// `xyz` = `bounds.min`, `w` = `cols as f32`.
    pub bounds_min_cols: [f32; 4],
    /// `xyz` = `bounds.size()`, `w` = `rows as f32`.
    pub bounds_ext_rows: [f32; 4],
}

impl VatUniforms {
    /// Packs `cols`, `rows`, and `bounds` into a 32-byte GPU uniform block.
    #[inline]
    pub fn new(cols: u32, rows: u32, bounds: Aabb) -> Self {
        let ext = bounds.size();
        Self {
            bounds_min_cols: [bounds.min.x, bounds.min.y, bounds.min.z, cols.max(2) as f32],
            bounds_ext_rows: [ext.x, ext.y, ext.z, rows.max(2) as f32],
        }
    }
}

/// Subdivided carrier grid dimensions `(sub_cols, sub_rows)` shared across compatible VAT draws.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct VatCarrierKey {
    /// Subdivided vertex column count (`(cols - 1) * subdivision + 1`).
    pub sub_cols: u32,
    /// Subdivided vertex row count (`(rows - 1) * subdivision + 1`).
    pub sub_rows: u32,
    /// Id of the lightmap UV stream drawn beside the grid (see
    /// [`VatMeshPass::ensure_lightmap_uvs`]); `0` reads a lightmap through the grid's own UVs.
    pub lightmap_uvs: u32,
}

impl VatCarrierKey {
    /// Computes the subdivided carrier grid dimensions for `cols × rows` at `subdivision` (`1..=4`).
    #[inline]
    pub fn new(cols: u32, rows: u32, subdivision: u32) -> Self {
        let c = cols.max(2);
        let r = rows.max(2);
        let s = subdivision.clamp(1, 4);
        Self {
            sub_cols: (c - 1) * s + 1,
            sub_rows: (r - 1) * s + 1,
            lightmap_uvs: 0,
        }
    }

    /// Number of vertices in the grid (`sub_cols * sub_rows`).
    #[inline]
    pub fn vertex_count(self) -> u64 {
        u64::from(self.sub_cols.max(2)) * u64::from(self.sub_rows.max(2))
    }

    /// Number of rendered triangles per instance (`(sub_cols - 1) * (sub_rows - 1) * 2`).
    #[inline]
    pub fn triangle_count(self) -> u64 {
        u64::from(self.sub_cols.saturating_sub(1)) * u64::from(self.sub_rows.saturating_sub(1)) * 2
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct VatProjUniforms {
    view_proj: [[f32; 4]; 4],
}

const VAT_CARRIER_ATTRS: [wgpu::VertexAttribute; 1] = wgpu::vertex_attr_array![0 => Float32x2];

const VAT_AUX_INSTANCE_ATTRS: [wgpu::VertexAttribute; 3] = wgpu::vertex_attr_array![
    3 => Float32x4,
    4 => Float32x4,
    5 => Float32x4
];

#[derive(Debug)]
struct PooledVatSourceSlot {
    uniform_buf: wgpu::Buffer,
    last_uniforms: Option<VatUniforms>,
    cached_bg: Option<(wgpu::TextureView, wgpu::BindGroup)>,
}

/// Surface interpolation mode for [`VatMeshPass`] vertex evaluation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum VatEvalMode {
    /// Full 16-tap separable Catmull-Rom bicubic interpolation with analytical tangent
    /// derivatives (`32` texture loads per vertex).
    #[default]
    Bicubic,
    /// Fast 4-tap bilinear interpolation with analytical tangent derivatives (`8` texture loads
    /// per vertex), selected automatically for distant VAT instances.
    Bilinear,
}

impl VatEvalMode {
    #[inline]
    pub(crate) const fn is_bilinear(self) -> bool {
        matches!(self, Self::Bilinear)
    }

    #[inline]
    const fn index(self) -> usize {
        match self {
            Self::Bicubic => 0,
            Self::Bilinear => 1,
        }
    }
}

/// Hardware-instanced, zero-compute Catmull-Rom bicubic / distance-adaptive bilinear Vertex
/// Animation Texture pass.
#[derive(Debug)]
pub struct VatMeshPass {
    device: wgpu::Device,
    formats: TargetFormats,
    pbr_layout: wgpu::PipelineLayout,
    lean_untextured_layout: wgpu::PipelineLayout,
    aux_layout: wgpu::PipelineLayout,
    octa_layout: wgpu::PipelineLayout,
    pbr_shaders: [OnceLock<wgpu::ShaderModule>; VatFragmentProfile::TOTAL_SHADERS],
    aux_shaders: [OnceLock<wgpu::ShaderModule>; 2],
    octa_shaders: [OnceLock<wgpu::ShaderModule>; 2],
    pipelines: Box<[OnceLock<wgpu::RenderPipeline>]>,
    shadow_pipelines: [OnceLock<wgpu::RenderPipeline>; 4],
    octa_shadow_pipelines: [OnceLock<wgpu::RenderPipeline>; 4],
    outline_mask_pipelines: [OnceLock<wgpu::RenderPipeline>; 2],
    shared: Arc<SharedMeshResources>,
    vat_bgl: wgpu::BindGroupLayout,
    uniform_buf: wgpu::Buffer,
    default_scene_bg: OnceLock<wgpu::BindGroup>,
    cached_lit_scene_bg: Option<(SceneBindGroupKey, wgpu::BindGroup)>,
    use_lit_scene_bg: bool,
    frame: LitFrameBindings,
    shadow_slot_buffers: [wgpu::Buffer; MAX_SHADOW_MAPS],
    shadow_slot_bgs: [wgpu::BindGroup; MAX_SHADOW_MAPS],
    octa_shadow_slot_buffers: [[wgpu::Buffer; 2]; MAX_SHADOW_MAPS],
    octa_shadow_slot_bgs: [[wgpu::BindGroup; 2]; MAX_SHADOW_MAPS],
    outline_cam_buf: wgpu::Buffer,
    outline_cam_bg: wgpu::BindGroup,
    carriers: HashMap<VatCarrierKey, CachedCarrierGpu>,
    lightmap_streams: HashMap<u32, lightmap::CachedLightmapUvs>,
    source_pool: Vec<PooledVatSourceSlot>,
    instance_buf: wgpu::Buffer,
    instance_capacity: usize,
    instance_count: u32,
}

impl VatMeshPass {
    /// Creates a VAT mesh pass targeting `formats`.
    ///
    /// Shader modules, the 12 PBR blend/depth/cull permutations, depth-only shadow-caster
    /// pipelines, and the silhouette selection-outline pipeline are compiled lazily on first draw
    /// so scenes without VAT meshes incur zero VAT shader/pipeline startup cost.
    pub fn new(device: &wgpu::Device, formats: TargetFormats) -> Self {
        Self::with_shared_resources(device, formats, Arc::new(SharedMeshResources::new(device)))
    }

    pub(crate) fn with_shared_resources(
        device: &wgpu::Device,
        formats: TargetFormats,
        shared: Arc<SharedMeshResources>,
    ) -> Self {
        let vat_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-vat-source-bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::VERTEX),
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let proj_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-vat-proj-bgl"),
            entries: &[uniform_entry(0, wgpu::ShaderStages::VERTEX)],
        });

        let pbr_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-vat-pbr-pl"),
            bind_group_layouts: &[
                Some(&shared.scene_bgl),
                Some(&shared.defaults.layout),
                Some(&vat_bgl),
            ],
            immediate_size: 0,
        });
        let lean_untextured_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("relic-vat-lean-untextured-pl"),
                bind_group_layouts: &[Some(&shared.scene_bgl), Some(&vat_bgl)],
                immediate_size: 0,
            });
        let aux_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-vat-aux-pl"),
            bind_group_layouts: &[Some(&proj_bgl), Some(&vat_bgl)],
            immediate_size: 0,
        });
        let octa_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-vat-octa-bgl"),
            entries: &[uniform_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT)],
        });
        let octa_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-vat-octa-pl"),
            bind_group_layouts: &[Some(&octa_bgl), Some(&vat_bgl)],
            immediate_size: 0,
        });

        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-vat-scene-ub"),
            contents: bytemuck::bytes_of(&MeshUniforms::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let shadow_slot_buffers = std::array::from_fn(|i| {
            let label = format!("relic-vat-shadow-slot-ub-{i}");
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(&label),
                contents: bytemuck::bytes_of(&VatProjUniforms::zeroed()),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            })
        });
        let shadow_slot_bgs = std::array::from_fn(|i| {
            let label = format!("relic-vat-shadow-slot-bg-{i}");
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(&label),
                layout: &proj_bgl,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: shadow_slot_buffers[i].as_entire_binding(),
                }],
            })
        });

        let outline_cam_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-vat-outline-cam-ub"),
            contents: bytemuck::bytes_of(&VatProjUniforms::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let outline_cam_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-vat-outline-cam-bg"),
            layout: &proj_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: outline_cam_buf.as_entire_binding(),
            }],
        });

        let instance_capacity = 64;
        let instance_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relic-vat-instances"),
            size: (instance_capacity * std::mem::size_of::<InstanceData>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let octa_shadow_slot_buffers: [[wgpu::Buffer; 2]; MAX_SHADOW_MAPS] =
            std::array::from_fn(|i| {
                std::array::from_fn(|h| {
                    let label = format!("relic-vat-octa-shadow-slot-ub-{i}-{h}");
                    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some(&label),
                        contents: bytemuck::bytes_of(&OctaShadowSlotUniforms::zeroed()),
                        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    })
                })
            });
        let octa_shadow_slot_bgs: [[wgpu::BindGroup; 2]; MAX_SHADOW_MAPS] =
            std::array::from_fn(|i| {
                std::array::from_fn(|h| {
                    let label = format!("relic-vat-octa-shadow-slot-bg-{i}-{h}");
                    device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some(&label),
                        layout: &octa_bgl,
                        entries: &[wgpu::BindGroupEntry {
                            binding: 0,
                            resource: octa_shadow_slot_buffers[i][h].as_entire_binding(),
                        }],
                    })
                })
            });

        Self {
            device: device.clone(),
            formats,
            pbr_layout,
            lean_untextured_layout,
            aux_layout,
            octa_layout,
            pbr_shaders: std::array::from_fn(|_| OnceLock::new()),
            aux_shaders: [OnceLock::new(), OnceLock::new()],
            octa_shaders: [OnceLock::new(), OnceLock::new()],
            pipelines: (0..VatFragmentProfile::TOTAL_PIPELINES)
                .map(|_| OnceLock::new())
                .collect::<Vec<_>>()
                .into_boxed_slice(),
            shadow_pipelines: std::array::from_fn(|_| OnceLock::new()),
            octa_shadow_pipelines: std::array::from_fn(|_| OnceLock::new()),
            outline_mask_pipelines: [OnceLock::new(), OnceLock::new()],
            shared,
            vat_bgl,
            uniform_buf,
            default_scene_bg: OnceLock::new(),
            cached_lit_scene_bg: None,
            use_lit_scene_bg: false,
            frame: LitFrameBindings::default(),
            shadow_slot_buffers,
            shadow_slot_bgs,
            octa_shadow_slot_buffers,
            octa_shadow_slot_bgs,
            outline_cam_buf,
            outline_cam_bg,
            carriers: HashMap::new(),
            lightmap_streams: HashMap::new(),
            source_pool: Vec::new(),
            instance_buf,
            instance_capacity,
            instance_count: 0,
        }
    }

    fn default_scene_bg(&self) -> &wgpu::BindGroup {
        self.default_scene_bg.get_or_init(|| {
            self.shared
                .create_default_scene_bg("relic-vat-default-scene-bg", &self.uniform_buf)
        })
    }

    /// Number of lazily-compiled render pipelines (PBR, shadow, and outline permutations).
    #[inline]
    pub fn compiled_pipeline_count(&self) -> usize {
        self.pipelines.iter().filter(|p| p.get().is_some()).count()
            + self
                .shadow_pipelines
                .iter()
                .filter(|p| p.get().is_some())
                .count()
            + self
                .outline_mask_pipelines
                .iter()
                .filter(|p| p.get().is_some())
                .count()
    }

    fn pbr_buffers() -> [Option<wgpu::VertexBufferLayout<'static>>; 3] {
        [
            Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<GpuVatCarrierVertex>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &VAT_CARRIER_ATTRS,
            }),
            Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<InstanceData>() as u64,
                step_mode: wgpu::VertexStepMode::Instance,
                attributes: &INSTANCE_ATTRS,
            }),
            Some(wgpu::VertexBufferLayout {
                array_stride: LIGHTMAP_UV_STRIDE,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &LIGHTMAP_UV_ATTRS,
            }),
        ]
    }

    fn lean_textured_buffers() -> [Option<wgpu::VertexBufferLayout<'static>>; 3] {
        [
            Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<GpuVatCarrierVertex>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &VAT_CARRIER_ATTRS,
            }),
            Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<InstanceData>() as u64,
                step_mode: wgpu::VertexStepMode::Instance,
                attributes: &LEAN_TEXTURED_INSTANCE_ATTRS,
            }),
            Some(wgpu::VertexBufferLayout {
                array_stride: LIGHTMAP_UV_STRIDE,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &LIGHTMAP_UV_ATTRS,
            }),
        ]
    }

    fn lean_untextured_buffers() -> [Option<wgpu::VertexBufferLayout<'static>>; 2] {
        [
            Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<GpuVatCarrierVertex>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &VAT_CARRIER_ATTRS,
            }),
            Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<InstanceData>() as u64,
                step_mode: wgpu::VertexStepMode::Instance,
                attributes: &LEAN_UNTEXTURED_INSTANCE_ATTRS,
            }),
        ]
    }

    fn aux_buffers() -> [Option<wgpu::VertexBufferLayout<'static>>; 2] {
        [
            Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<GpuVatCarrierVertex>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &VAT_CARRIER_ATTRS,
            }),
            Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<InstanceData>() as u64,
                step_mode: wgpu::VertexStepMode::Instance,
                attributes: &VAT_AUX_INSTANCE_ATTRS,
            }),
        ]
    }

    fn pbr_shader(
        &self,
        profile: VatFragmentProfile,
        coverage: bool,
        eval_mode: VatEvalMode,
    ) -> &wgpu::ShaderModule {
        let bilinear = eval_mode.is_bilinear();
        let idx = profile.shader_slot(coverage, eval_mode);
        let label = match (profile, coverage, bilinear) {
            (VatFragmentProfile::LeanUntextured, _, false) => "relic-vat-lean-untextured-shader",
            (VatFragmentProfile::LeanUntextured, _, true) => {
                "relic-vat-lean-untextured-bilinear-shader"
            }
            (VatFragmentProfile::LeanTexturedSolid, _, false) => {
                "relic-vat-lean-textured-solid-shader"
            }
            (VatFragmentProfile::LeanTexturedSolid, _, true) => {
                "relic-vat-lean-textured-solid-bilinear-shader"
            }
            (VatFragmentProfile::LeanTextured, false, false) => "relic-vat-lean-textured-shader",
            (VatFragmentProfile::LeanTextured, true, false) => {
                "relic-vat-lean-textured-coverage-shader"
            }
            (VatFragmentProfile::LeanTextured, false, true) => {
                "relic-vat-lean-textured-bilinear-shader"
            }
            (VatFragmentProfile::LeanTextured, true, true) => {
                "relic-vat-lean-textured-bilinear-coverage-shader"
            }
            (VatFragmentProfile::FullPhysicalSolid, _, false) => "relic-vat-pbr-solid-shader",
            (VatFragmentProfile::FullPhysicalSolid, _, true) => {
                "relic-vat-pbr-solid-bilinear-shader"
            }
            (VatFragmentProfile::FullPhysical, false, false) => "relic-vat-pbr-shader",
            (VatFragmentProfile::FullPhysical, true, false) => "relic-vat-pbr-coverage-shader",
            (VatFragmentProfile::FullPhysical, false, true) => "relic-vat-pbr-bilinear-shader",
            (VatFragmentProfile::FullPhysical, true, true) => {
                "relic-vat-pbr-bilinear-coverage-shader"
            }
        };
        self.pbr_shaders[idx].get_or_init(|| {
            let pbr_wgsl = wgsl::build_vat_pbr_wgsl(profile, coverage, bilinear);
            crate::shader_module::create(
                &self.device,
                label,
                &pbr_wgsl,
                self.shared.hook_shader(),
                None,
            )
        })
    }

    fn aux_shader(&self, eval_mode: VatEvalMode) -> &wgpu::ShaderModule {
        let bilinear = eval_mode.is_bilinear();
        let label = if bilinear {
            "relic-vat-aux-bilinear-shader"
        } else {
            "relic-vat-aux-shader"
        };
        self.aux_shaders[eval_mode.index()].get_or_init(|| {
            let aux_wgsl = wgsl::build_vat_aux_wgsl(bilinear);
            self.device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some(label),
                    source: wgpu::ShaderSource::Wgsl(aux_wgsl.into()),
                })
        })
    }

    /// Compiles one pipeline of every lit shader variant.
    #[cfg(test)]
    pub(crate) fn compile_every_shader(&self) {
        for eval_mode in [VatEvalMode::Bicubic, VatEvalMode::Bilinear] {
            for profile in [
                VatFragmentProfile::LeanUntextured,
                VatFragmentProfile::LeanTexturedSolid,
                VatFragmentProfile::FullPhysicalSolid,
            ] {
                self.pipeline_for_profile(MeshPipelineKey::OPAQUE, eval_mode, profile);
            }
            for profile in [
                VatFragmentProfile::LeanTextured,
                VatFragmentProfile::FullPhysical,
            ] {
                for coverage in [false, true] {
                    let key = MeshPipelineKey::OPAQUE.with_alpha_to_coverage(coverage);
                    self.pipeline_for_profile(key, eval_mode, profile);
                }
            }
        }
    }

    fn pipeline_slot(
        &self,
        key: MeshPipelineKey,
        eval_mode: VatEvalMode,
        profile: VatFragmentProfile,
    ) -> usize {
        let coverage = match profile {
            VatFragmentProfile::LeanTextured | VatFragmentProfile::FullPhysical => {
                key.covers(self.formats.samples)
            }
            VatFragmentProfile::LeanUntextured
            | VatFragmentProfile::LeanTexturedSolid
            | VatFragmentProfile::FullPhysicalSolid => false,
        };
        key.index() + profile.shader_slot(coverage, eval_mode) * MeshPipelineKey::KEY_COUNT
    }

    /// Whether the lit pipeline for `(key, eval_mode, profile)` is compiled.
    pub(crate) fn has_pipeline(
        &self,
        key: MeshPipelineKey,
        eval_mode: VatEvalMode,
        profile: VatFragmentProfile,
    ) -> bool {
        self.pipelines[self.pipeline_slot(key, eval_mode, profile)]
            .get()
            .is_some()
    }

    /// Compiles the lit pipeline for `(key, eval_mode, profile)` ahead of its first draw.
    pub(crate) fn warm_pipeline(
        &self,
        key: MeshPipelineKey,
        eval_mode: VatEvalMode,
        profile: VatFragmentProfile,
    ) {
        let _ = self.pipeline_for_profile(key, eval_mode, profile);
    }

    fn pipeline_for_profile(
        &self,
        key: MeshPipelineKey,
        eval_mode: VatEvalMode,
        profile: VatFragmentProfile,
    ) -> &wgpu::RenderPipeline {
        let coverage = match profile {
            VatFragmentProfile::LeanTextured | VatFragmentProfile::FullPhysical => {
                key.covers(self.formats.samples)
            }
            VatFragmentProfile::LeanUntextured
            | VatFragmentProfile::LeanTexturedSolid
            | VatFragmentProfile::FullPhysicalSolid => false,
        };
        self.pipelines[self.pipeline_slot(key, eval_mode, profile)].get_or_init(|| {
            let pbr_shader = self.pbr_shader(profile, coverage, eval_mode);
            let pbr_buffers = Self::pbr_buffers();
            let lean_tex_buffers = Self::lean_textured_buffers();
            let lean_untex_buffers = Self::lean_untextured_buffers();
            let (layout, buffers): (
                &wgpu::PipelineLayout,
                &[Option<wgpu::VertexBufferLayout<'_>>],
            ) = match profile {
                VatFragmentProfile::LeanUntextured => {
                    (&self.lean_untextured_layout, &lean_untex_buffers)
                }
                VatFragmentProfile::LeanTexturedSolid | VatFragmentProfile::LeanTextured => {
                    (&self.pbr_layout, &lean_tex_buffers)
                }
                VatFragmentProfile::FullPhysicalSolid | VatFragmentProfile::FullPhysical => {
                    (&self.pbr_layout, &pbr_buffers)
                }
            };
            let compare = wgpu::CompareFunction::LessEqual;
            let cull_mode = if key.double_sided {
                None
            } else {
                Some(wgpu::Face::Back)
            };
            let (blend, multisample) = if coverage {
                (Some(COVERAGE_BLEND), self.formats.coverage_multisample())
            } else {
                (key.blend.to_blend_state(), self.formats.multisample())
            };
            self.device
                .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("relic-vat-pbr-pipeline"),
                    layout: Some(layout),
                    vertex: wgpu::VertexState {
                        module: pbr_shader,
                        entry_point: Some("vs_main"),
                        compilation_options: Default::default(),
                        buffers,
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: pbr_shader,
                        entry_point: Some("fs_main"),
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
                    multiview_mask: None,
                    cache: None,
                })
        })
    }

    fn shadow_pipeline(&self, double_sided: bool, eval_mode: VatEvalMode) -> &wgpu::RenderPipeline {
        let idx = usize::from(double_sided) + eval_mode.index() * 2;
        let cull_mode = if double_sided {
            None
        } else {
            Some(wgpu::Face::Back)
        };
        let label = match (double_sided, eval_mode.is_bilinear()) {
            (false, false) => "relic-vat-shadow-cull-pipeline",
            (true, false) => "relic-vat-shadow-2s-pipeline",
            (false, true) => "relic-vat-shadow-bilinear-cull-pipeline",
            (true, true) => "relic-vat-shadow-bilinear-2s-pipeline",
        };
        self.shadow_pipelines[idx].get_or_init(|| {
            let aux_shader = self.aux_shader(eval_mode);
            let aux_buffers = Self::aux_buffers();
            self.device
                .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some(label),
                    layout: Some(&self.aux_layout),
                    vertex: wgpu::VertexState {
                        module: aux_shader,
                        entry_point: Some("vs_aux"),
                        compilation_options: Default::default(),
                        buffers: &aux_buffers,
                    },
                    fragment: None,
                    primitive: wgpu::PrimitiveState {
                        topology: wgpu::PrimitiveTopology::TriangleList,
                        front_face: wgpu::FrontFace::Ccw,
                        cull_mode,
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
                    multisample: wgpu::MultisampleState::default(),
                    multiview_mask: None,
                    cache: None,
                })
        })
    }

    fn octa_shadow_pipeline(
        &self,
        double_sided: bool,
        eval_mode: VatEvalMode,
    ) -> &wgpu::RenderPipeline {
        let idx = usize::from(double_sided) + eval_mode.index() * 2;
        let cull_mode = if double_sided {
            None
        } else {
            Some(wgpu::Face::Back)
        };
        let label = if double_sided {
            "relic-vat-octa-shadow-ds-pipeline"
        } else {
            "relic-vat-octa-shadow-cull-pipeline"
        };
        self.octa_shadow_pipelines[idx].get_or_init(|| {
            let shader = self.octa_shaders[eval_mode.index()].get_or_init(|| {
                let src = wgsl::build_vat_octa_wgsl(eval_mode.is_bilinear());
                self.device
                    .create_shader_module(wgpu::ShaderModuleDescriptor {
                        label: Some("relic-vat-octa-shader"),
                        source: wgpu::ShaderSource::Wgsl(src.into()),
                    })
            });
            let aux_buffers = Self::aux_buffers();
            self.device
                .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some(label),
                    layout: Some(&self.octa_layout),
                    vertex: wgpu::VertexState {
                        module: shader,
                        entry_point: Some("vs_octa"),
                        compilation_options: Default::default(),
                        buffers: &aux_buffers,
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: shader,
                        entry_point: Some("fs_octa"),
                        compilation_options: Default::default(),
                        targets: &[],
                    }),
                    primitive: wgpu::PrimitiveState {
                        topology: wgpu::PrimitiveTopology::TriangleList,
                        front_face: wgpu::FrontFace::Ccw,
                        cull_mode,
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
                    multisample: wgpu::MultisampleState::default(),
                    multiview_mask: None,
                    cache: None,
                })
        })
    }

    fn outline_mask_pipeline(&self, eval_mode: VatEvalMode) -> &wgpu::RenderPipeline {
        self.outline_mask_pipelines[eval_mode.index()].get_or_init(|| {
            let aux_shader = self.aux_shader(eval_mode);
            let aux_buffers = Self::aux_buffers();
            self.device
                .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("relic-vat-outline-mask-pipeline"),
                    layout: Some(&self.aux_layout),
                    vertex: wgpu::VertexState {
                        module: aux_shader,
                        entry_point: Some("vs_aux"),
                        compilation_options: Default::default(),
                        buffers: &aux_buffers,
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: aux_shader,
                        entry_point: Some("fs_outline_mask"),
                        compilation_options: Default::default(),
                        targets: &color_target(OUTLINE_MASK_FORMAT, None),
                    }),
                    primitive: wgpu::PrimitiveState {
                        topology: wgpu::PrimitiveTopology::TriangleList,
                        front_face: wgpu::FrontFace::Ccw,
                        cull_mode: None,
                        ..Default::default()
                    },
                    depth_stencil: Some(wgpu::DepthStencilState {
                        format: DEPTH_FORMAT,
                        depth_write_enabled: Some(true),
                        depth_compare: Some(wgpu::CompareFunction::LessEqual),
                        stencil: wgpu::StencilState::default(),
                        bias: wgpu::DepthBiasState::default(),
                    }),
                    multisample: wgpu::MultisampleState::default(),
                    multiview_mask: None,
                    cache: None,
                })
        })
    }

    /// Target attachment formats this pass was compiled for.
    #[inline]
    pub fn formats(&self) -> TargetFormats {
        self.formats
    }

    /// Instances uploaded for the current frame.
    #[inline]
    pub fn instance_count(&self) -> u32 {
        self.instance_count
    }

    /// Number of cached `(sub_cols, sub_rows)` `(u, v)` carrier grids on the GPU.
    #[inline]
    pub fn carrier_count(&self) -> usize {
        self.carriers.len()
    }

    /// Number of pooled `@group(2)` VAT source bind-group slots allocated.
    #[inline]
    pub fn source_slot_count(&self) -> usize {
        self.source_pool.len()
    }

    fn flush_fallback_init(&self, queue: &wgpu::Queue) {
        self.shared.flush_fallback_init(queue);
    }

    fn ensure_instance_capacity(&mut self, device: &wgpu::Device, needed: usize) {
        if needed <= self.instance_capacity {
            return;
        }
        let new_cap = needed.next_power_of_two().max(1);
        self.instance_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relic-vat-instances"),
            size: (new_cap * std::mem::size_of::<InstanceData>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.instance_capacity = new_cap;
    }

    /// Ensures the static `(u, v)` carrier grid for `key` exists on the GPU and returns its
    /// per-instance triangle count.
    pub fn ensure_carrier(&mut self, device: &wgpu::Device, key: VatCarrierKey) -> u64 {
        self.ensure_carrier_stamped(device, key, 0)
    }

    /// Like [`Self::ensure_carrier`], stamping `frame` for LRU eviction via [`Self::evict_stale`].
    pub fn ensure_carrier_stamped(
        &mut self,
        device: &wgpu::Device,
        key: VatCarrierKey,
        frame: u64,
    ) -> u64 {
        self.stamp_lightmap_uvs(key, frame);
        let entry = self
            .carriers
            .entry(key.grid())
            .or_insert_with(|| build_carrier_gpu(device, key, frame));
        entry.last_used_frame = frame;
        key.triangle_count()
    }

    /// Evicts cached carrier grids unused for more than `max_idle_frames` frames and releases
    /// cached texture views from inactive `source_pool[active_source_slots..]` entries.
    pub fn evict_stale(&mut self, frame: u64, max_idle_frames: u64, active_source_slots: usize) {
        self.carriers
            .retain(|_, c| c.last_used_frame.saturating_add(max_idle_frames) >= frame);
        self.lightmap_streams
            .retain(|_, s| s.last_used_frame.saturating_add(max_idle_frames) >= frame);
        for slot in self.source_pool.iter_mut().skip(active_source_slots) {
            slot.cached_bg = None;
        }
    }

    /// Binds `uniforms` and `vat_texture_view` into pooled `@group(2)` `slot`, reusing the GPU
    /// bind group without reallocation whenever `vat_texture_view` is unchanged.
    pub fn prepare_source_slot(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        slot: usize,
        uniforms: VatUniforms,
        vat_texture_view: &wgpu::TextureView,
    ) {
        let mut uploader = crate::upload::BufferUploader::from_queue(queue);
        self.prepare_source_slot_with(device, &mut uploader, slot, uniforms, vat_texture_view);
    }

    /// Like [`Self::prepare_source_slot`], writing uniforms through `uploader`.
    pub(crate) fn prepare_source_slot_with(
        &mut self,
        device: &wgpu::Device,
        uploader: &mut crate::upload::BufferUploader<'_>,
        slot: usize,
        uniforms: VatUniforms,
        vat_texture_view: &wgpu::TextureView,
    ) {
        while self.source_pool.len() <= slot {
            let idx = self.source_pool.len();
            let label = format!("relic-vat-source-ub-{idx}");
            let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(&label),
                contents: bytemuck::bytes_of(&VatUniforms::zeroed()),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });
            self.source_pool.push(PooledVatSourceSlot {
                uniform_buf,
                last_uniforms: None,
                cached_bg: None,
            });
        }

        let entry = &mut self.source_pool[slot];
        if entry.last_uniforms != Some(uniforms) {
            uploader.write_buffer(&entry.uniform_buf, 0, bytemuck::bytes_of(&uniforms));
            entry.last_uniforms = Some(uniforms);
        }

        let hit = entry
            .cached_bg
            .as_ref()
            .is_some_and(|(view, _)| view == vat_texture_view);
        if !hit {
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("relic-vat-source-bg"),
                layout: &self.vat_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: entry.uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(vat_texture_view),
                    },
                ],
            });
            entry.cached_bg = Some((vat_texture_view.clone(), bg));
        }
    }

    /// Uploads camera, single-sun legacy [`Lighting`], and `instances` (auto-growing the instance
    /// buffer if needed).
    pub fn upload(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        camera: &Camera,
        lighting: &Lighting,
        instances: &[InstanceData],
    ) -> u32 {
        let _ = self.default_scene_bg();
        self.flush_fallback_init(queue);
        self.ensure_instance_capacity(device, instances.len());
        let scene_lighting = SceneLighting::from_legacy(lighting);
        let uniforms = MeshUniforms::from_scene_lighting(camera, &scene_lighting);
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniforms));
        self.use_lit_scene_bg = false;

        if !instances.is_empty() {
            queue.write_buffer(&self.instance_buf, 0, bytemuck::cast_slice(instances));
        }
        self.instance_count = instances.len() as u32;
        self.instance_count
    }

    /// Binds the cluster masks and probe light read by the next lit upload.
    pub(crate) fn set_frame_bindings(&mut self, frame: &LitFrameBindings) {
        if self.frame != *frame {
            self.frame = frame.clone();
        }
    }

    /// Uploads camera, multi-light [`SceneLighting`] (`MAX_LIGHTS = 128`), shadow-atlas view &
    /// comparison sampler, optional split-sum [`IblEnvironment`], optional
    /// [`crate::TransmissionGrabChain`] view, and `instances`.
    #[expect(
        clippy::too_many_arguments,
        reason = "low-level VAT upload binds camera, lighting, shadow atlas, IBL environment, and transmission grab explicitly"
    )]
    pub fn upload_lit_ibl(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        camera: &Camera,
        scene_lighting: &SceneLighting,
        shadow_view: &wgpu::TextureView,
        shadow_sampler: &wgpu::Sampler,
        ibl: Option<&IblEnvironment>,
        grab_view: Option<&wgpu::TextureView>,
        instances: &[InstanceData],
    ) -> u32 {
        let mut uploader = crate::upload::BufferUploader::from_queue(queue);
        self.upload_lit_ibl_with(
            device,
            &mut uploader,
            camera,
            scene_lighting,
            shadow_view,
            shadow_sampler,
            ibl,
            grab_view,
            instances,
        )
    }

    /// Like [`Self::upload_lit_ibl`], writing uniforms and instances through `uploader`.
    #[expect(
        clippy::too_many_arguments,
        reason = "low-level VAT upload binds camera, lighting, shadow atlas, IBL environment, and transmission grab explicitly"
    )]
    pub(crate) fn upload_lit_ibl_with(
        &mut self,
        device: &wgpu::Device,
        uploader: &mut crate::upload::BufferUploader<'_>,
        camera: &Camera,
        scene_lighting: &SceneLighting,
        shadow_view: &wgpu::TextureView,
        shadow_sampler: &wgpu::Sampler,
        ibl: Option<&IblEnvironment>,
        grab_view: Option<&wgpu::TextureView>,
        instances: &[InstanceData],
    ) -> u32 {
        self.ensure_instance_capacity(device, instances.len());

        let _ = self.shared.update_lit_scene_bg(
            device,
            uploader,
            &self.uniform_buf,
            &mut self.cached_lit_scene_bg,
            camera,
            scene_lighting,
            shadow_view,
            shadow_sampler,
            ibl,
            grab_view,
            &self.frame,
        );
        self.use_lit_scene_bg = true;

        if !instances.is_empty() {
            uploader.write_buffer(&self.instance_buf, 0, bytemuck::cast_slice(instances));
        }
        self.instance_count = instances.len() as u32;
        self.instance_count
    }

    /// Uploads `light_view_proj` for shadow-atlas tile `slot` (`0..MAX_SHADOW_MAPS`).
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
        if let Some(buf) = self.shadow_slot_buffers.get(slot) {
            let u = VatProjUniforms {
                view_proj: light_view_proj.to_cols_array_2d(),
            };
            uploader.write_buffer(buf, 0, bytemuck::bytes_of(&u));
        }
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

    /// Uploads `camera.view_proj()` for silhouette selection-outline mask draws.
    pub fn upload_outline_camera(&self, queue: &wgpu::Queue, camera: &Camera) {
        let mut uploader = crate::upload::BufferUploader::from_queue(queue);
        self.upload_outline_camera_with(&mut uploader, camera);
    }

    /// Like [`Self::upload_outline_camera`], writing through `uploader`.
    pub(crate) fn upload_outline_camera_with(
        &self,
        uploader: &mut crate::upload::BufferUploader<'_>,
        camera: &Camera,
    ) {
        let u = VatProjUniforms {
            view_proj: camera.view_proj().to_cols_array_2d(),
        };
        uploader.write_buffer(&self.outline_cam_buf, 0, bytemuck::bytes_of(&u));
    }

    /// Records a hardware-instanced PBR bicubic VAT draw for `instance_range` using `carrier`,
    /// pooled `source_slot`, pipeline permutation `key`, and optional `@group(1)` `material_bg`.
    pub fn draw_styled(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        carrier: VatCarrierKey,
        source_slot: usize,
        key: MeshPipelineKey,
        material_bg: Option<&wgpu::BindGroup>,
        instance_range: Range<u32>,
    ) {
        self.draw_styled_mode(
            pass,
            carrier,
            source_slot,
            key,
            material_bg,
            instance_range,
            VatEvalMode::Bicubic,
        );
    }

    /// Records a hardware-instanced PBR VAT draw using `eval_mode` ([`VatEvalMode::Bicubic`] or
    /// [`VatEvalMode::Bilinear`]).
    pub fn draw_styled_mode(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        carrier: VatCarrierKey,
        source_slot: usize,
        key: MeshPipelineKey,
        material_bg: Option<&wgpu::BindGroup>,
        instance_range: Range<u32>,
        eval_mode: VatEvalMode,
    ) {
        self.draw_styled_profile(
            pass,
            carrier,
            source_slot,
            key,
            material_bg,
            instance_range,
            eval_mode,
            VatFragmentProfile::FullPhysical,
        );
    }

    /// Records a hardware-instanced PBR VAT draw using `eval_mode` and fragment `profile`.
    pub(crate) fn draw_styled_profile(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        carrier: VatCarrierKey,
        source_slot: usize,
        key: MeshPipelineKey,
        material_bg: Option<&wgpu::BindGroup>,
        instance_range: Range<u32>,
        eval_mode: VatEvalMode,
        profile: VatFragmentProfile,
    ) {
        let start = instance_range.start.min(self.instance_count);
        let end = instance_range.end.min(self.instance_count);
        if start >= end {
            return;
        }
        let Some(grid) = self.carriers.get(&carrier.grid()) else {
            return;
        };
        let Some((_, vat_bg)) = self
            .source_pool
            .get(source_slot)
            .and_then(|s| s.cached_bg.as_ref())
        else {
            return;
        };
        if grid.index_count == 0 {
            return;
        }

        let scene_bg = if self.use_lit_scene_bg {
            self.cached_lit_scene_bg
                .as_ref()
                .map_or_else(|| self.default_scene_bg(), |(_, bg)| bg)
        } else {
            self.default_scene_bg()
        };

        pass.set_pipeline(self.pipeline_for_profile(key, eval_mode, profile));
        pass.set_bind_group(0, scene_bg, &[]);
        pass.set_vertex_buffer(0, grid.vertex_buf.slice(..));
        pass.set_vertex_buffer(1, self.instance_buf.slice(..));
        if profile == VatFragmentProfile::LeanUntextured {
            pass.set_bind_group(1, vat_bg, &[]);
        } else {
            let mat_bg = material_bg.unwrap_or_else(|| self.shared.defaults.bind_group());
            pass.set_bind_group(1, mat_bg, &[]);
            pass.set_bind_group(2, vat_bg, &[]);
            // Without a second UV set the lightmap is read through the grid's own UVs.
            let lightmap_uvs = self.lightmap_uv_stream(carrier);
            pass.set_vertex_buffer(2, lightmap_uvs.unwrap_or(&grid.vertex_buf).slice(..));
        }
        pass.set_index_buffer(grid.index_buf.slice(..), grid.index_format);
        pass.draw_indexed(0..grid.index_count, 0, start..end);
    }

    /// Records a hardware-instanced depth-only shadow-caster draw for `instance_range` into an
    /// active [`crate::ShadowAtlas`] pass (set the tile viewport first).
    pub fn draw_shadow(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        shadow_slot: usize,
        double_sided: bool,
        carrier: VatCarrierKey,
        source_slot: usize,
        instance_range: Range<u32>,
    ) {
        self.draw_shadow_mode(
            pass,
            shadow_slot,
            double_sided,
            carrier,
            source_slot,
            instance_range,
            VatEvalMode::Bicubic,
        );
    }

    /// Records a hardware-instanced depth-only shadow-caster draw using `eval_mode`.
    pub fn draw_shadow_mode(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        shadow_slot: usize,
        double_sided: bool,
        carrier: VatCarrierKey,
        source_slot: usize,
        instance_range: Range<u32>,
        eval_mode: VatEvalMode,
    ) {
        let start = instance_range.start.min(self.instance_count);
        let end = instance_range.end.min(self.instance_count);
        if start >= end || shadow_slot >= MAX_SHADOW_MAPS {
            return;
        }
        let Some(grid) = self.carriers.get(&carrier.grid()) else {
            return;
        };
        let Some((_, vat_bg)) = self
            .source_pool
            .get(source_slot)
            .and_then(|s| s.cached_bg.as_ref())
        else {
            return;
        };
        if grid.index_count == 0 {
            return;
        }

        let pipe = self.shadow_pipeline(double_sided, eval_mode);
        pass.set_pipeline(pipe);
        pass.set_bind_group(0, &self.shadow_slot_bgs[shadow_slot], &[]);
        pass.set_bind_group(1, vat_bg, &[]);
        pass.set_vertex_buffer(0, grid.vertex_buf.slice(..));
        pass.set_vertex_buffer(1, self.instance_buf.slice(..));
        pass.set_index_buffer(grid.index_buf.slice(..), grid.index_format);
        pass.draw_indexed(0..grid.index_count, 0, start..end);
    }

    /// Records a hardware-instanced octahedral point-light shadow draw for `(shadow_slot,
    /// hemisphere)` into an active [`crate::ShadowAtlas`] pass.
    pub(crate) fn draw_octa_shadow(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        shadow_slot: usize,
        hemisphere: usize,
        double_sided: bool,
        carrier: VatCarrierKey,
        source_slot: usize,
        instance_range: Range<u32>,
        eval_mode: VatEvalMode,
    ) {
        let start = instance_range.start.min(self.instance_count);
        let end = instance_range.end.min(self.instance_count);
        if start >= end || shadow_slot >= MAX_SHADOW_MAPS {
            return;
        }
        let Some(grid) = self.carriers.get(&carrier.grid()) else {
            return;
        };
        let Some((_, vat_bg)) = self
            .source_pool
            .get(source_slot)
            .and_then(|s| s.cached_bg.as_ref())
        else {
            return;
        };
        if grid.index_count == 0 {
            return;
        }

        let pipe = self.octa_shadow_pipeline(double_sided, eval_mode);
        pass.set_pipeline(pipe);
        pass.set_bind_group(
            0,
            &self.octa_shadow_slot_bgs[shadow_slot][hemisphere.min(1)],
            &[],
        );
        pass.set_bind_group(1, vat_bg, &[]);
        pass.set_vertex_buffer(0, grid.vertex_buf.slice(..));
        pass.set_vertex_buffer(1, self.instance_buf.slice(..));
        pass.set_index_buffer(grid.index_buf.slice(..), grid.index_format);
        pass.draw_indexed(0..grid.index_count, 0, start..end);
    }

    /// Records a hardware-instanced silhouette mask stamp for `instance_range` into an active
    /// [`crate::EffectComposer::begin_outline_mask`] pass.
    pub fn draw_outline_mask(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        carrier: VatCarrierKey,
        source_slot: usize,
        instance_range: Range<u32>,
    ) {
        self.draw_outline_mask_mode(
            pass,
            carrier,
            source_slot,
            instance_range,
            VatEvalMode::Bicubic,
        );
    }

    /// Records a hardware-instanced silhouette mask stamp using `eval_mode`.
    pub fn draw_outline_mask_mode(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        carrier: VatCarrierKey,
        source_slot: usize,
        instance_range: Range<u32>,
        eval_mode: VatEvalMode,
    ) {
        let start = instance_range.start.min(self.instance_count);
        let end = instance_range.end.min(self.instance_count);
        if start >= end {
            return;
        }
        let Some(grid) = self.carriers.get(&carrier.grid()) else {
            return;
        };
        let Some((_, vat_bg)) = self
            .source_pool
            .get(source_slot)
            .and_then(|s| s.cached_bg.as_ref())
        else {
            return;
        };
        if grid.index_count == 0 {
            return;
        }

        pass.set_pipeline(self.outline_mask_pipeline(eval_mode));
        pass.set_bind_group(0, &self.outline_cam_bg, &[]);
        pass.set_bind_group(1, vat_bg, &[]);
        pass.set_vertex_buffer(0, grid.vertex_buf.slice(..));
        pass.set_vertex_buffer(1, self.instance_buf.slice(..));
        pass.set_index_buffer(grid.index_buf.slice(..), grid.index_format);
        pass.draw_indexed(0..grid.index_count, 0, start..end);
    }
}

#[cfg(test)]
mod tests {
    use relic_core::glam::Vec3;

    use super::*;

    #[test]
    fn vat_gpu_structs_are_16_byte_aligned_and_within_16kib_uniform_limit() {
        assert_eq!(std::mem::size_of::<GpuVatCarrierVertex>(), 8);
        assert_eq!(std::mem::size_of::<VatUniforms>(), 32);
        assert_eq!(std::mem::size_of::<VatUniforms>() % 16, 0);
        assert!(std::mem::size_of::<VatUniforms>() <= 16_384);
        assert_eq!(std::mem::size_of::<VatProjUniforms>(), 64);
        assert_eq!(std::mem::size_of::<VatProjUniforms>() % 16, 0);
        assert!(std::mem::size_of::<VatProjUniforms>() <= 16_384);

        let key = VatCarrierKey::new(48, 32, 2);
        assert_eq!((key.sub_cols, key.sub_rows), (95, 63));
        assert_eq!(key.triangle_count(), 94 * 62 * 2);

        let u = VatUniforms::new(
            48,
            32,
            Aabb::new(Vec3::new(-1.0, -2.0, -0.5), Vec3::new(1.5, 2.0, 0.5)),
        );
        assert_eq!(u.bounds_min_cols, [-1.0, -2.0, -0.5, 48.0]);
        assert_eq!(u.bounds_ext_rows, [2.5, 4.0, 1.0, 32.0]);
    }

    #[test]
    fn vat_lean_untextured_and_solid_profiles_match_full_physical_above_60db() {
        use std::f32::consts::TAU;

        use relic_core::{PerspectiveCamera, StandardMaterial, pack_vat_position_texture};

        use crate::texture::{GpuFilterMode, GpuTexture2D, GpuTextureDesc, GpuWrapMode};
        use crate::{GpuContext, OffscreenTarget};

        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let formats = TargetFormats {
            samples: 1,
            ..TargetFormats::default()
        };
        let target = OffscreenTarget::new(&gpu.device, 192, 192, formats);
        let (cols, rows) = (32_u32, 32_u32);
        let bounds = Aabb::new(Vec3::new(-1.0, -1.0, -0.2), Vec3::new(1.0, 1.0, 0.2));
        let wave: Vec<Vec3> = (0..rows * cols)
            .map(|i| {
                let (u, v) = ((i % cols) as f32 / 31.0, (i / cols) as f32 / 31.0);
                Vec3::new(
                    u * 2.0 - 1.0,
                    1.0 - v * 2.0,
                    0.2 * (u * TAU).sin() * (v * TAU).cos(),
                )
            })
            .collect();
        let cpu_tex = pack_vat_position_texture(cols, rows, bounds, &wave);
        let desc = GpuTextureDesc::linear(cpu_tex.width(), cpu_tex.height())
            .with_wrap(GpuWrapMode::ClampToEdge)
            .with_filter(GpuFilterMode::Nearest);
        let gpu_tex = GpuTexture2D::new(&gpu.device, &gpu.queue, desc, cpu_tex.rgba());

        let material = StandardMaterial::from_hex(0xd8c8a8).with_roughness(0.5);
        let inst = InstanceData::for_material(
            &material,
            false,
            Vec3::ZERO,
            (Vec3::ONE, Vec3::ONE),
            glam::Quat::IDENTITY,
        );
        let camera = PerspectiveCamera::new(0.82, 1.0, 0.2, 60.0)
            .look_at(Vec3::new(0.0, 0.0, 3.2), Vec3::ZERO)
            .into_camera();
        let lighting = Lighting::default();

        let mut pass = VatMeshPass::new(&gpu.device, formats);
        let carrier = VatCarrierKey::new(cols, rows, 4);
        pass.ensure_carrier(&gpu.device, carrier);
        pass.prepare_source_slot(
            &gpu.device,
            &gpu.queue,
            0,
            VatUniforms::new(cols, rows, bounds),
            gpu_tex.view(),
        );
        pass.upload(&gpu.device, &gpu.queue, &camera, &lighting, &[inst]);

        let render_profile = |eval_mode: VatEvalMode, profile: VatFragmentProfile| -> Vec<u8> {
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            {
                let mut rp = target.begin(&mut enc, wgpu::Color::BLACK);
                pass.draw_styled_profile(
                    &mut rp,
                    carrier,
                    0,
                    MeshPipelineKey::OPAQUE,
                    None,
                    0..1,
                    eval_mode,
                    profile,
                );
            }
            gpu.queue.submit([enc.finish()]);
            target
                .read_rgba(&gpu.device, &gpu.queue)
                .expect("readback must succeed")
        };

        let psnr_db = |a: &[u8], b: &[u8]| -> f64 {
            let mse: f64 = a
                .iter()
                .zip(b.iter())
                .map(|(&x, &y)| {
                    let d = f64::from(x) - f64::from(y);
                    d * d
                })
                .sum::<f64>()
                / a.len().max(1) as f64;
            if mse == 0.0 {
                f64::INFINITY
            } else {
                10.0 * ((255.0_f64 * 255.0_f64) / mse).log10()
            }
        };

        for eval_mode in [VatEvalMode::Bicubic, VatEvalMode::Bilinear] {
            let px_full = render_profile(eval_mode, VatFragmentProfile::FullPhysical);
            for profile in [
                VatFragmentProfile::LeanUntextured,
                VatFragmentProfile::LeanTexturedSolid,
                VatFragmentProfile::FullPhysicalSolid,
            ] {
                let px = render_profile(eval_mode, profile);
                let psnr = psnr_db(&px_full, &px);
                assert!(
                    psnr >= 60.0,
                    "{profile:?} ({eval_mode:?}) must match FullPhysical (got PSNR={psnr:.2} dB)"
                );
            }
        }
    }
}
