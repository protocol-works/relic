//! Zero-compute, hardware-instanced Vertex Animation Texture (VAT) pass ([`VatMeshPass`]) with
//! Dual-Tile 16-Bit `Rgba8Unorm` position unpacking, separable Catmull-Rom bicubic surface
//! evaluation (`subdivision = 1..=4`), analytical tangent-derivative normals
//! (`normalize(cross(∂P/∂v, ∂P/∂u))`), full 128-light Cook-Torrance + `PhysicalMaterial` + split-sum
//! IBL + 9-tap PCF CSM shadow receiving, real-time CSM shadow casting, and silhouette selection
//! outline mask stamping.
//!
//! Requires only [`wgpu::Features::empty()`] and [`wgpu::Limits::downlevel_defaults()`]: zero
//! compute shaders, zero storage buffers, and `<= 16 KiB` uniform buffers.

mod wgsl;

use std::collections::HashMap;
use std::ops::Range;
use std::sync::OnceLock;

use bytemuck::{Pod, Zeroable};
use glam::Mat4;
use relic_core::{Aabb, Camera};
use wgpu::util::DeviceExt;

use crate::context::{DEPTH_FORMAT, TargetFormats, color_target, uniform_entry};
use crate::ibl::{DummyIbl, IblEnvironment, sampled_cube_entry};
use crate::mesh::{
    INSTANCE_ATTRS, InstanceData, Lighting, MeshPipelineKey, MeshUniforms, SceneBindGroupKey,
    SceneLighting,
};
use crate::post::OUTLINE_MASK_FORMAT;
use crate::shadow::{
    MAX_SHADOW_MAPS, create_depth_texture, create_shadow_comparison_sampler,
    record_depth_clear_pass,
};
use crate::texture::{DefaultTextures, sampled_texture_entry};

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
        }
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
struct CachedCarrierGpu {
    vertex_buf: wgpu::Buffer,
    index_buf: wgpu::Buffer,
    index_count: u32,
    last_used_frame: u64,
}

#[derive(Debug)]
struct PooledVatSourceSlot {
    uniform_buf: wgpu::Buffer,
    last_uniforms: Option<VatUniforms>,
    cached_bg: Option<(wgpu::TextureView, wgpu::BindGroup)>,
}

/// Hardware-instanced, zero-compute Catmull-Rom bicubic Vertex Animation Texture pass.
#[derive(Debug)]
pub struct VatMeshPass {
    device: wgpu::Device,
    formats: TargetFormats,
    pbr_layout: wgpu::PipelineLayout,
    aux_layout: wgpu::PipelineLayout,
    pbr_shader: OnceLock<wgpu::ShaderModule>,
    aux_shader: OnceLock<wgpu::ShaderModule>,
    pipelines: [OnceLock<wgpu::RenderPipeline>; 12],
    shadow_cull_pipeline: OnceLock<wgpu::RenderPipeline>,
    shadow_double_sided_pipeline: OnceLock<wgpu::RenderPipeline>,
    outline_mask_pipeline: OnceLock<wgpu::RenderPipeline>,
    scene_bgl: wgpu::BindGroupLayout,
    vat_bgl: wgpu::BindGroupLayout,
    defaults: DefaultTextures,
    dummy_ibl: DummyIbl,
    _dummy_shadow_texture: wgpu::Texture,
    dummy_shadow_view: wgpu::TextureView,
    dummy_shadow_sampler: wgpu::Sampler,
    dummy_shadow_init_cmd: Option<wgpu::CommandBuffer>,
    uniform_buf: wgpu::Buffer,
    default_scene_bg: wgpu::BindGroup,
    cached_lit_scene_bg: Option<(SceneBindGroupKey, wgpu::BindGroup)>,
    use_lit_scene_bg: bool,
    shadow_slot_buffers: [wgpu::Buffer; MAX_SHADOW_MAPS],
    shadow_slot_bgs: [wgpu::BindGroup; MAX_SHADOW_MAPS],
    outline_cam_buf: wgpu::Buffer,
    outline_cam_bg: wgpu::BindGroup,
    carriers: HashMap<VatCarrierKey, CachedCarrierGpu>,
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
        let scene_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-vat-scene-bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT),
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                sampled_cube_entry(4),
                sampled_cube_entry(5),
                sampled_texture_entry(6),
                sampled_texture_entry(7),
            ],
        });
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

        let defaults = DefaultTextures::from_device(device);
        let dummy_ibl = DummyIbl::new(device);

        let pbr_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-vat-pbr-pl"),
            bind_group_layouts: &[Some(&scene_bgl), Some(&defaults.layout), Some(&vat_bgl)],
            immediate_size: 0,
        });
        let aux_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-vat-aux-pl"),
            bind_group_layouts: &[Some(&proj_bgl), Some(&vat_bgl)],
            immediate_size: 0,
        });

        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-vat-scene-ub"),
            contents: bytemuck::bytes_of(&MeshUniforms::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let (dummy_shadow_texture, dummy_shadow_view) =
            create_depth_texture(device, "relic-vat-dummy-shadow", 1);
        let dummy_shadow_sampler = create_shadow_comparison_sampler(device);
        let mut init_enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("relic-vat-dummy-shadow-init"),
        });
        record_depth_clear_pass(
            &mut init_enc,
            &dummy_shadow_view,
            "relic-vat-dummy-shadow-clear",
        );
        let dummy_shadow_init_cmd = Some(init_enc.finish());

        let default_scene_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-vat-default-scene-bg"),
            layout: &scene_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&dummy_shadow_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&dummy_shadow_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(dummy_ibl.sampler()),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(dummy_ibl.irradiance_view()),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(dummy_ibl.prefiltered_view()),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(dummy_ibl.brdf_lut_view()),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::TextureView(dummy_ibl.grab_view()),
                },
            ],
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

        Self {
            device: device.clone(),
            formats,
            pbr_layout,
            aux_layout,
            pbr_shader: OnceLock::new(),
            aux_shader: OnceLock::new(),
            pipelines: std::array::from_fn(|_| OnceLock::new()),
            shadow_cull_pipeline: OnceLock::new(),
            shadow_double_sided_pipeline: OnceLock::new(),
            outline_mask_pipeline: OnceLock::new(),
            scene_bgl,
            vat_bgl,
            defaults,
            dummy_ibl,
            _dummy_shadow_texture: dummy_shadow_texture,
            dummy_shadow_view,
            dummy_shadow_sampler,
            dummy_shadow_init_cmd,
            uniform_buf,
            default_scene_bg,
            cached_lit_scene_bg: None,
            use_lit_scene_bg: false,
            shadow_slot_buffers,
            shadow_slot_bgs,
            outline_cam_buf,
            outline_cam_bg,
            carriers: HashMap::new(),
            source_pool: Vec::new(),
            instance_buf,
            instance_capacity,
            instance_count: 0,
        }
    }

    /// Number of lazily-compiled render pipelines (out of 12 PBR + 2 shadow + 1 outline).
    #[inline]
    pub fn compiled_pipeline_count(&self) -> usize {
        self.pipelines.iter().filter(|p| p.get().is_some()).count()
            + usize::from(self.shadow_cull_pipeline.get().is_some())
            + usize::from(self.shadow_double_sided_pipeline.get().is_some())
            + usize::from(self.outline_mask_pipeline.get().is_some())
    }

    fn pbr_buffers() -> [Option<wgpu::VertexBufferLayout<'static>>; 2] {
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

    fn pbr_shader(&self) -> &wgpu::ShaderModule {
        self.pbr_shader.get_or_init(|| {
            let pbr_wgsl = wgsl::build_vat_pbr_wgsl();
            self.device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("relic-vat-pbr-shader"),
                    source: wgpu::ShaderSource::Wgsl(pbr_wgsl.into()),
                })
        })
    }

    fn aux_shader(&self) -> &wgpu::ShaderModule {
        self.aux_shader.get_or_init(|| {
            let aux_wgsl = wgsl::build_vat_aux_wgsl();
            self.device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("relic-vat-aux-shader"),
                    source: wgpu::ShaderSource::Wgsl(aux_wgsl.into()),
                })
        })
    }

    fn pipeline(&self, key: MeshPipelineKey) -> &wgpu::RenderPipeline {
        self.pipelines[key.index()].get_or_init(|| {
            let pbr_shader = self.pbr_shader();
            let pbr_buffers = Self::pbr_buffers();
            let compare = if key.depth_write {
                wgpu::CompareFunction::Less
            } else {
                wgpu::CompareFunction::LessEqual
            };
            let cull_mode = if key.double_sided {
                None
            } else {
                Some(wgpu::Face::Back)
            };
            self.device
                .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("relic-vat-pbr-pipeline"),
                    layout: Some(&self.pbr_layout),
                    vertex: wgpu::VertexState {
                        module: pbr_shader,
                        entry_point: Some("vs_main"),
                        compilation_options: Default::default(),
                        buffers: &pbr_buffers,
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: pbr_shader,
                        entry_point: Some("fs_main"),
                        compilation_options: Default::default(),
                        targets: &color_target(self.formats.color, key.blend.to_blend_state()),
                    }),
                    primitive: wgpu::PrimitiveState {
                        topology: wgpu::PrimitiveTopology::TriangleList,
                        front_face: wgpu::FrontFace::Ccw,
                        cull_mode,
                        ..Default::default()
                    },
                    depth_stencil: self.formats.depth_state(key.depth_write, compare),
                    multisample: self.formats.multisample(),
                    multiview_mask: None,
                    cache: None,
                })
        })
    }

    fn shadow_pipeline(&self, double_sided: bool) -> &wgpu::RenderPipeline {
        let (slot, cull_mode, label) = if double_sided {
            (
                &self.shadow_double_sided_pipeline,
                None,
                "relic-vat-shadow-2s-pipeline",
            )
        } else {
            (
                &self.shadow_cull_pipeline,
                Some(wgpu::Face::Back),
                "relic-vat-shadow-cull-pipeline",
            )
        };
        slot.get_or_init(|| {
            let aux_shader = self.aux_shader();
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

    fn outline_mask_pipeline(&self) -> &wgpu::RenderPipeline {
        self.outline_mask_pipeline.get_or_init(|| {
            let aux_shader = self.aux_shader();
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

    fn flush_fallback_init(&mut self, queue: &wgpu::Queue) {
        self.defaults.ensure_uploaded(queue);
        self.dummy_ibl.ensure_initialized(queue);
        if let Some(cmd) = self.dummy_shadow_init_cmd.take() {
            queue.submit([cmd]);
        }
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
        let entry = self.carriers.entry(key).or_insert_with(|| {
            let sc = key.sub_cols.max(2) as usize;
            let sr = key.sub_rows.max(2) as usize;
            let inv_u = 1.0 / (sc - 1) as f32;
            let inv_v = 1.0 / (sr - 1) as f32;

            let mut verts = Vec::with_capacity(sc * sr);
            for r in 0..sr {
                let v = r as f32 * inv_v;
                for c in 0..sc {
                    let u = c as f32 * inv_u;
                    verts.push(GpuVatCarrierVertex { uv: [u, v] });
                }
            }

            let mut indices = Vec::with_capacity((sc - 1) * (sr - 1) * 6);
            for r in 0..(sr - 1) {
                for c in 0..(sc - 1) {
                    let i00 = (r * sc + c) as u32;
                    let i10 = i00 + 1;
                    let i01 = ((r + 1) * sc + c) as u32;
                    let i11 = i01 + 1;
                    indices.extend_from_slice(&[i00, i01, i11, i00, i11, i10]);
                }
            }

            let vertex_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("relic-vat-carrier-vb"),
                contents: bytemuck::cast_slice(&verts),
                usage: wgpu::BufferUsages::VERTEX,
            });
            let index_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("relic-vat-carrier-ib"),
                contents: bytemuck::cast_slice(&indices),
                usage: wgpu::BufferUsages::INDEX,
            });
            CachedCarrierGpu {
                vertex_buf,
                index_buf,
                index_count: indices.len() as u32,
                last_used_frame: frame,
            }
        });
        entry.last_used_frame = frame;
        key.triangle_count()
    }

    /// Evicts cached carrier grids unused for more than `max_idle_frames` frames and releases
    /// cached texture views from inactive `source_pool[active_source_slots..]` entries.
    pub fn evict_stale(&mut self, frame: u64, max_idle_frames: u64, active_source_slots: usize) {
        self.carriers
            .retain(|_, c| c.last_used_frame.saturating_add(max_idle_frames) >= frame);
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
            queue.write_buffer(&entry.uniform_buf, 0, bytemuck::bytes_of(&uniforms));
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
        self.flush_fallback_init(queue);
        self.ensure_instance_capacity(device, instances.len());
        let scene_lighting = SceneLighting::from_legacy(lighting);
        let uniforms = MeshUniforms::from_scene_lighting(camera, &scene_lighting);
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniforms));
        self.use_lit_scene_bg = false;
        let _ = (&self.dummy_shadow_view, &self.dummy_shadow_sampler);

        if !instances.is_empty() {
            queue.write_buffer(&self.instance_buf, 0, bytemuck::cast_slice(instances));
        }
        self.instance_count = instances.len() as u32;
        self.instance_count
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
        self.flush_fallback_init(queue);
        self.ensure_instance_capacity(device, instances.len());

        let uniforms = MeshUniforms::from_scene_lighting_with_ibl(
            camera,
            scene_lighting,
            ibl.is_some(),
            grab_view.is_some(),
        );
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniforms));

        let (ibl_sampler, irr_view, pref_view, lut_view) = match ibl {
            Some(env) => (
                env.sampler(),
                env.irradiance_view(),
                env.prefiltered_view(),
                env.brdf_lut_view(),
            ),
            None => (
                self.dummy_ibl.sampler(),
                self.dummy_ibl.irradiance_view(),
                self.dummy_ibl.prefiltered_view(),
                self.dummy_ibl.brdf_lut_view(),
            ),
        };
        let active_grab = grab_view.unwrap_or_else(|| self.dummy_ibl.grab_view());

        let cache_hit = self.cached_lit_scene_bg.as_ref().is_some_and(|(key, _)| {
            key.matches(
                shadow_view,
                shadow_sampler,
                ibl_sampler,
                irr_view,
                pref_view,
                lut_view,
                active_grab,
            )
        });
        if !cache_hit {
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("relic-vat-lit-scene-bg"),
                layout: &self.scene_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(shadow_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Sampler(shadow_sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::Sampler(ibl_sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(irr_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: wgpu::BindingResource::TextureView(pref_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: wgpu::BindingResource::TextureView(lut_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: wgpu::BindingResource::TextureView(active_grab),
                    },
                ],
            });
            let key = SceneBindGroupKey {
                shadow_view: shadow_view.clone(),
                shadow_sampler: shadow_sampler.clone(),
                ibl_sampler: ibl_sampler.clone(),
                irr_view: irr_view.clone(),
                pref_view: pref_view.clone(),
                lut_view: lut_view.clone(),
                grab_view: active_grab.clone(),
            };
            self.cached_lit_scene_bg = Some((key, bg));
        }
        self.use_lit_scene_bg = true;

        if !instances.is_empty() {
            queue.write_buffer(&self.instance_buf, 0, bytemuck::cast_slice(instances));
        }
        self.instance_count = instances.len() as u32;
        self.instance_count
    }

    /// Uploads `light_view_proj` for shadow-atlas tile `slot` (`0..MAX_SHADOW_MAPS`).
    pub fn upload_shadow_slot(&self, queue: &wgpu::Queue, slot: usize, light_view_proj: Mat4) {
        if let Some(buf) = self.shadow_slot_buffers.get(slot) {
            let u = VatProjUniforms {
                view_proj: light_view_proj.to_cols_array_2d(),
            };
            queue.write_buffer(buf, 0, bytemuck::bytes_of(&u));
        }
    }

    /// Uploads `camera.view_proj()` for silhouette selection-outline mask draws.
    pub fn upload_outline_camera(&self, queue: &wgpu::Queue, camera: &Camera) {
        let u = VatProjUniforms {
            view_proj: camera.view_proj().to_cols_array_2d(),
        };
        queue.write_buffer(&self.outline_cam_buf, 0, bytemuck::bytes_of(&u));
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
        let start = instance_range.start.min(self.instance_count);
        let end = instance_range.end.min(self.instance_count);
        if start >= end {
            return;
        }
        let Some(grid) = self.carriers.get(&carrier) else {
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
                .map_or(&self.default_scene_bg, |(_, bg)| bg)
        } else {
            &self.default_scene_bg
        };
        let mat_bg = material_bg.unwrap_or_else(|| self.defaults.bind_group());

        pass.set_pipeline(self.pipeline(key));
        pass.set_bind_group(0, scene_bg, &[]);
        pass.set_bind_group(1, mat_bg, &[]);
        pass.set_bind_group(2, vat_bg, &[]);
        pass.set_vertex_buffer(0, grid.vertex_buf.slice(..));
        pass.set_vertex_buffer(1, self.instance_buf.slice(..));
        pass.set_index_buffer(grid.index_buf.slice(..), wgpu::IndexFormat::Uint32);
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
        let start = instance_range.start.min(self.instance_count);
        let end = instance_range.end.min(self.instance_count);
        if start >= end || shadow_slot >= MAX_SHADOW_MAPS {
            return;
        }
        let Some(grid) = self.carriers.get(&carrier) else {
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

        let pipe = self.shadow_pipeline(double_sided);
        pass.set_pipeline(pipe);
        pass.set_bind_group(0, &self.shadow_slot_bgs[shadow_slot], &[]);
        pass.set_bind_group(1, vat_bg, &[]);
        pass.set_vertex_buffer(0, grid.vertex_buf.slice(..));
        pass.set_vertex_buffer(1, self.instance_buf.slice(..));
        pass.set_index_buffer(grid.index_buf.slice(..), wgpu::IndexFormat::Uint32);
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
        let start = instance_range.start.min(self.instance_count);
        let end = instance_range.end.min(self.instance_count);
        if start >= end {
            return;
        }
        let Some(grid) = self.carriers.get(&carrier) else {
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

        pass.set_pipeline(self.outline_mask_pipeline());
        pass.set_bind_group(0, &self.outline_cam_bg, &[]);
        pass.set_bind_group(1, vat_bg, &[]);
        pass.set_vertex_buffer(0, grid.vertex_buf.slice(..));
        pass.set_vertex_buffer(1, self.instance_buf.slice(..));
        pass.set_index_buffer(grid.index_buf.slice(..), wgpu::IndexFormat::Uint32);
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
}
