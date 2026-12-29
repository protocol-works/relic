//! GPU-driven instanced meshlet cluster culler and single-`draw_indirect` render pipelines
//! (`--features compute`).

use std::collections::HashMap;
use std::sync::OnceLock;

use bytemuck::{Pod, Zeroable};
use glam::Mat4;
use relic_core::{Camera, MeshletInstance, MeshletStats};

use crate::context::{COVERAGE_BLEND, DEPTH_FORMAT, TargetFormats, color_target, supports_compute};
use crate::mesh::{GpuBlendMode, MeshPipelineKey, SharedMeshResources};

use super::instanced_wgsl::{
    GpuMeshletInstance, INSTANCED_MESHLET_CULL_WGSL, INSTANCED_MESHLET_DEPTH_WGSL,
    InstancedMeshletCullUniforms, MAX_CLUSTER_DRAW_VERTS, build_instanced_cull_uniforms,
    build_instanced_meshlet_lit_wgsl,
};
use super::types::{MeshletDrawUniforms, UploadedMeshletDag};

/// Byte size of `ctrl_buf` (`16 × u32 = 64` bytes: `DrawIndirectArgs` + 7 `MeshletStats` words).
const INSTANCED_CTRL_BYTES: u64 = 64;
const INSTANCED_STATS_OFFSET: u64 = 16;
const NUM_PIPELINE_KEYS: usize = 24;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(super) struct InstancedDepthUniforms {
    view_proj: [[f32; 4]; 4],
}

const _: () = assert!(std::mem::size_of::<InstancedDepthUniforms>() == 64);

fn storage_ro_entry(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn storage_rw_entry(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: false },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

#[derive(Debug)]
pub(super) struct GpuInstancedMeshletSlot {
    pub dag_id: u64,
    pub instance_count: u32,
    pub cluster_count: u32,
    pub instance_cap: u32,
    pub pair_cap: u32,
    pub instance_buf: wgpu::Buffer,
    pub visible_pairs_buf: wgpu::Buffer,
    pub ctrl_buf: wgpu::Buffer,
    pub cull_u_buf: wgpu::Buffer,
    pub depth_u_buf: wgpu::Buffer,
    pub draw_uniform_offset: u32,
    pub pipeline_key: MeshPipelineKey,
    pub solid_opaque: bool,
    pub debug_cluster_colors: bool,
    pub use_visbuf: bool,
    pub vis_inst_base: u32,
    pub vis_draw_slot: u32,
    pub mat_tex_slot: Option<usize>,
    pub cull_uniforms: InstancedMeshletCullUniforms,
    pub depth_uniforms: InstancedDepthUniforms,
    pub packed_instances: Vec<GpuMeshletInstance>,
    pub lit_bg: Option<wgpu::BindGroup>,
    pub depth_bg: Option<wgpu::BindGroup>,
}

impl GpuInstancedMeshletSlot {
    fn new(device: &wgpu::Device, dag_id: u64, inst_count: u32, cluster_count: u32) -> Self {
        let instance_cap = inst_count.max(16).next_power_of_two();
        let pair_cap = (inst_count.saturating_mul(cluster_count))
            .clamp(256, 2_000_000)
            .next_power_of_two();
        Self {
            dag_id,
            instance_count: inst_count,
            cluster_count,
            instance_cap,
            pair_cap,
            instance_buf: Self::alloc_instance_buf(device, instance_cap),
            visible_pairs_buf: Self::alloc_pairs_buf(device, pair_cap),
            ctrl_buf: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("relic-meshlet-instanced-ctrl"),
                size: INSTANCED_CTRL_BYTES,
                usage: wgpu::BufferUsages::INDIRECT
                    | wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            cull_u_buf: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("relic-meshlet-instanced-cull-u"),
                size: std::mem::size_of::<InstancedMeshletCullUniforms>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            depth_u_buf: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("relic-meshlet-instanced-depth-u"),
                size: std::mem::size_of::<InstancedDepthUniforms>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            draw_uniform_offset: 0,
            pipeline_key: MeshPipelineKey::OPAQUE,
            solid_opaque: true,
            debug_cluster_colors: false,
            use_visbuf: false,
            vis_inst_base: 0,
            vis_draw_slot: 0,
            mat_tex_slot: None,
            cull_uniforms: InstancedMeshletCullUniforms::zeroed(),
            depth_uniforms: InstancedDepthUniforms::zeroed(),
            packed_instances: Vec::new(),
            lit_bg: None,
            depth_bg: None,
        }
    }

    fn alloc_instance_buf(device: &wgpu::Device, cap: u32) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relic-meshlet-instanced-transforms"),
            size: u64::from(cap) * (std::mem::size_of::<GpuMeshletInstance>() as u64),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    fn alloc_pairs_buf(device: &wgpu::Device, cap: u32) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relic-meshlet-instanced-visible-pairs"),
            size: u64::from(cap) * 8,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        })
    }

    fn ensure_capacity(&mut self, device: &wgpu::Device, inst_count: u32, cluster_count: u32) {
        if inst_count > self.instance_cap {
            self.instance_cap = inst_count.next_power_of_two();
            self.instance_buf = Self::alloc_instance_buf(device, self.instance_cap);
            self.lit_bg = None;
            self.depth_bg = None;
        }
        let needed_pairs = inst_count.saturating_mul(cluster_count).min(2_000_000);
        if needed_pairs > self.pair_cap {
            self.pair_cap = needed_pairs.next_power_of_two();
            self.visible_pairs_buf = Self::alloc_pairs_buf(device, self.pair_cap);
            self.lit_bg = None;
            self.depth_bg = None;
        }
    }
}

/// GPU-driven instanced meshlet cluster culler and single-`draw_indirect` renderer.
#[derive(Debug)]
pub(super) struct GpuInstancedMeshletCuller {
    formats: TargetFormats,
    cull_bgl: wgpu::BindGroupLayout,
    cull_pipeline: wgpu::ComputePipeline,
    lit_bgl: wgpu::BindGroupLayout,
    depth_bgl: wgpu::BindGroupLayout,
    lit_layout: wgpu::PipelineLayout,
    depth_layout: wgpu::PipelineLayout,
    lit_shaders: [OnceLock<wgpu::ShaderModule>; 3],
    depth_shader: OnceLock<wgpu::ShaderModule>,
    lit_pipelines: Box<[OnceLock<wgpu::RenderPipeline>]>,
    prepass_pipelines: [OnceLock<wgpu::RenderPipeline>; 2],
    pub slots: Vec<GpuInstancedMeshletSlot>,
    pub active_slot_count: usize,
}

impl GpuInstancedMeshletCuller {
    /// Returns `Some` when the device supports compute shaders and >= 5 vertex storage buffers.
    pub(super) fn try_new(
        device: &wgpu::Device,
        formats: TargetFormats,
        shared: &SharedMeshResources,
    ) -> Option<Self> {
        let limits = device.limits();
        if !supports_compute(device) || limits.max_storage_buffers_per_shader_stage < 5 {
            return None;
        }
        rune_wgsl_gpu::install();

        let cull_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-meshlet-inst-cull-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(std::mem::size_of::<
                            InstancedMeshletCullUniforms,
                        >() as u64),
                    },
                    count: None,
                },
                storage_ro_entry(1, wgpu::ShaderStages::COMPUTE),
                storage_ro_entry(2, wgpu::ShaderStages::COMPUTE),
                storage_rw_entry(3, wgpu::ShaderStages::COMPUTE),
                storage_rw_entry(4, wgpu::ShaderStages::COMPUTE),
            ],
        });
        let cull_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-meshlet-inst-cull-pl"),
            bind_group_layouts: &[Some(&cull_bgl)],
            immediate_size: 0,
        });
        let cull_mod = crate::shader_module::create(
            device,
            "relic-meshlet-inst-cull-shader",
            INSTANCED_MESHLET_CULL_WGSL,
            None,
            None,
        );
        let cull_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("relic-meshlet-inst-cull-pipe"),
            layout: Some(&cull_pl),
            module: &cull_mod,
            entry_point: Some("cs_cull_instanced_meshlets"),
            compilation_options: Default::default(),
            cache: None,
        });

        let lit_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-meshlet-inst-lit-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: wgpu::BufferSize::new(std::mem::size_of::<
                            MeshletDrawUniforms,
                        >() as u64),
                    },
                    count: None,
                },
                storage_ro_entry(1, wgpu::ShaderStages::VERTEX),
                storage_ro_entry(2, wgpu::ShaderStages::VERTEX),
                storage_ro_entry(3, wgpu::ShaderStages::VERTEX),
                storage_ro_entry(4, wgpu::ShaderStages::VERTEX),
                storage_ro_entry(5, wgpu::ShaderStages::VERTEX),
            ],
        });
        let depth_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-meshlet-inst-depth-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(std::mem::size_of::<
                            InstancedDepthUniforms,
                        >() as u64),
                    },
                    count: None,
                },
                storage_ro_entry(1, wgpu::ShaderStages::VERTEX),
                storage_ro_entry(2, wgpu::ShaderStages::VERTEX),
                storage_ro_entry(3, wgpu::ShaderStages::VERTEX),
                storage_ro_entry(4, wgpu::ShaderStages::VERTEX),
                storage_ro_entry(5, wgpu::ShaderStages::VERTEX),
            ],
        });

        let lit_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-meshlet-inst-lit-pl"),
            bind_group_layouts: &[
                Some(&shared.scene_bgl),
                Some(&shared.defaults.layout),
                Some(&lit_bgl),
            ],
            immediate_size: 0,
        });
        let depth_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-meshlet-inst-depth-pl"),
            bind_group_layouts: &[Some(&depth_bgl)],
            immediate_size: 0,
        });

        let mut lit_pipelines = Vec::with_capacity(NUM_PIPELINE_KEYS * 2);
        lit_pipelines.resize_with(NUM_PIPELINE_KEYS * 2, OnceLock::new);

        Some(Self {
            formats,
            cull_bgl,
            cull_pipeline,
            lit_bgl,
            depth_bgl,
            lit_layout,
            depth_layout,
            lit_shaders: std::array::from_fn(|_| OnceLock::new()),
            depth_shader: OnceLock::new(),
            lit_pipelines: lit_pipelines.into_boxed_slice(),
            prepass_pipelines: std::array::from_fn(|_| OnceLock::new()),
            slots: Vec::new(),
            active_slot_count: 0,
        })
    }

    pub(super) fn ensure_formats(&mut self, formats: TargetFormats) {
        if self.formats != formats {
            self.formats = formats;
            for p in &mut self.lit_pipelines {
                p.take();
            }
            for p in &mut self.prepass_pipelines {
                p.take();
            }
        }
    }

    pub(super) fn clear_frame(&mut self) {
        self.active_slot_count = 0;
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::fn_params_excessive_bools,
        reason = "prepares GPU-driven instanced meshlet slot with transforms, uniforms, and cull flags"
    )]
    pub(super) fn prepare_slot(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        slot_idx: usize,
        dag_id: u64,
        cluster_count: u32,
        parent_world: Mat4,
        instances: &[MeshletInstance],
        camera: &Camera,
        cull_camera: &Camera,
        viewport_height: f32,
        lod_error_threshold_px: f32,
        frustum_culled: bool,
        cone_culled: bool,
        draw_uniform_offset: u32,
        pipeline_key: MeshPipelineKey,
        solid_opaque: bool,
        debug_cluster_colors: bool,
        use_visbuf: bool,
        mat_tex_slot: Option<usize>,
    ) {
        let inst_count = instances.len() as u32;
        if slot_idx >= self.slots.len() {
            self.slots.push(GpuInstancedMeshletSlot::new(
                device,
                dag_id,
                inst_count,
                cluster_count,
            ));
        }
        let slot = &mut self.slots[slot_idx];
        slot.ensure_capacity(device, inst_count, cluster_count);
        if slot.dag_id != dag_id {
            slot.dag_id = dag_id;
            slot.lit_bg = None;
            slot.depth_bg = None;
        }
        slot.instance_count = inst_count;
        slot.cluster_count = cluster_count;
        slot.draw_uniform_offset = draw_uniform_offset;
        slot.pipeline_key = pipeline_key;
        slot.solid_opaque = solid_opaque;
        slot.debug_cluster_colors = debug_cluster_colors;
        slot.use_visbuf = use_visbuf;
        slot.mat_tex_slot = mat_tex_slot;
        slot.packed_instances.clear();
        slot.packed_instances.extend(
            instances
                .iter()
                .map(|i| GpuMeshletInstance::from_instance(parent_world, i)),
        );
        if !slot.packed_instances.is_empty() {
            queue.write_buffer(
                &slot.instance_buf,
                0,
                bytemuck::cast_slice(&slot.packed_instances),
            );
        }
        slot.cull_uniforms = build_instanced_cull_uniforms(
            cull_camera,
            viewport_height,
            lod_error_threshold_px,
            inst_count,
            cluster_count,
            slot.pair_cap,
            frustum_culled,
            cone_culled,
        );
        slot.depth_uniforms = InstancedDepthUniforms {
            view_proj: camera.view_proj().to_cols_array_2d(),
        };
        queue.write_buffer(&slot.cull_u_buf, 0, bytemuck::bytes_of(&slot.cull_uniforms));
        queue.write_buffer(
            &slot.depth_u_buf,
            0,
            bytemuck::bytes_of(&slot.depth_uniforms),
        );
        let init_ctrl: [u32; 16] = [
            MAX_CLUSTER_DRAW_VERTS,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
        ];
        queue.write_buffer(&slot.ctrl_buf, 0, bytemuck::cast_slice(&init_ctrl));
    }

    pub(super) fn encode_cull(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        dags: &HashMap<u64, UploadedMeshletDag>,
        draw_uniform_buf: &wgpu::Buffer,
    ) {
        if self.active_slot_count == 0 {
            return;
        }
        for slot in &mut self.slots[..self.active_slot_count] {
            let Some(dag) = dags.get(&slot.dag_id) else {
                continue;
            };
            let (Some(cluster_buf), Some(dag_index_buf)) =
                (dag.cluster_buf.as_ref(), dag.dag_index_buf.as_ref())
            else {
                continue;
            };
            let total_pairs = slot.instance_count.saturating_mul(slot.cluster_count);
            if total_pairs == 0 {
                continue;
            }
            let cull_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("relic-meshlet-inst-cull-bg"),
                layout: &self.cull_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: slot.cull_u_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: cluster_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: slot.instance_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: slot.visible_pairs_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: slot.ctrl_buf.as_entire_binding(),
                    },
                ],
            });
            {
                let mut cp = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("relic-meshlet-instanced-cull"),
                    timestamp_writes: None,
                });
                cp.set_pipeline(&self.cull_pipeline);
                cp.set_bind_group(0, &cull_bg, &[]);
                cp.dispatch_workgroups(total_pairs.div_ceil(64), 1, 1);
            }
            // Refresh draw bind groups referencing current DAG + slot buffers.
            slot.lit_bg = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("relic-meshlet-inst-lit-bg"),
                layout: &self.lit_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: draw_uniform_buf,
                            offset: 0,
                            size: wgpu::BufferSize::new(
                                std::mem::size_of::<MeshletDrawUniforms>() as u64
                            ),
                        }),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: dag.vertex_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: dag_index_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: cluster_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: slot.instance_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: slot.visible_pairs_buf.as_entire_binding(),
                    },
                ],
            }));
            slot.depth_bg = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("relic-meshlet-inst-depth-bg"),
                layout: &self.depth_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: slot.depth_u_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: dag.vertex_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: dag_index_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: cluster_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: slot.instance_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: slot.visible_pairs_buf.as_entire_binding(),
                    },
                ],
            }));
        }
    }

    fn lit_pipeline(
        &self,
        device: &wgpu::Device,
        key: MeshPipelineKey,
        solid: bool,
    ) -> &wgpu::RenderPipeline {
        let idx = key.index() * 2 + usize::from(solid);
        self.lit_pipelines[idx].get_or_init(|| {
            let coverage = !solid && key.alpha_to_coverage && self.formats.samples > 1;
            let s_idx = if solid { 0 } else { 1 + usize::from(coverage) };
            let module = self.lit_shaders[s_idx].get_or_init(|| {
                let src = build_instanced_meshlet_lit_wgsl(solid, coverage);
                crate::shader_module::create(
                    device,
                    "relic-meshlet-inst-lit-shader",
                    &src,
                    None,
                    None,
                )
            });
            let blend = match key.blend {
                GpuBlendMode::Opaque => {
                    if coverage {
                        Some(COVERAGE_BLEND)
                    } else {
                        None
                    }
                }
                GpuBlendMode::Alpha => Some(wgpu::BlendState::ALPHA_BLENDING),
                GpuBlendMode::Additive => Some(wgpu::BlendState {
                    color: wgpu::BlendComponent {
                        src_factor: wgpu::BlendFactor::SrcAlpha,
                        dst_factor: wgpu::BlendFactor::One,
                        operation: wgpu::BlendOperation::Add,
                    },
                    alpha: wgpu::BlendComponent::OVER,
                }),
            };
            let cull_mode = if key.double_sided {
                None
            } else {
                Some(wgpu::Face::Back)
            };
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("relic-meshlet-inst-lit-pipe"),
                layout: Some(&self.lit_layout),
                vertex: wgpu::VertexState {
                    module,
                    entry_point: Some("vs_instanced_main"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module,
                    entry_point: Some("fs_main"),
                    targets: &color_target(self.formats.color, blend),
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    cull_mode,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH_FORMAT,
                    depth_write_enabled: Some(key.depth_write),
                    depth_compare: Some(wgpu::CompareFunction::LessEqual),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState {
                    count: self.formats.samples,
                    mask: !0,
                    alpha_to_coverage_enabled: coverage,
                },
                multiview_mask: None,
                cache: None,
            })
        })
    }

    fn prepass_pipeline(&self, device: &wgpu::Device, double_sided: bool) -> &wgpu::RenderPipeline {
        let idx = usize::from(double_sided);
        self.prepass_pipelines[idx].get_or_init(|| {
            let module = self.depth_shader.get_or_init(|| {
                crate::shader_module::create(
                    device,
                    "relic-meshlet-inst-depth-shader",
                    INSTANCED_MESHLET_DEPTH_WGSL,
                    None,
                    None,
                )
            });
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("relic-meshlet-inst-depth-pipe"),
                layout: Some(&self.depth_layout),
                vertex: wgpu::VertexState {
                    module,
                    entry_point: Some("vs_instanced_depth"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: None,
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    cull_mode: if double_sided {
                        None
                    } else {
                        Some(wgpu::Face::Back)
                    },
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH_FORMAT,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::LessEqual),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState {
                    count: self.formats.samples,
                    mask: !0,
                    alpha_to_coverage_enabled: false,
                },
                multiview_mask: None,
                cache: None,
            })
        })
    }

    pub(super) fn draw_depth_prepass(
        &self,
        device: &wgpu::Device,
        pass: &mut wgpu::RenderPass<'_>,
    ) {
        for slot in &self.slots[..self.active_slot_count] {
            if !slot.solid_opaque || slot.use_visbuf {
                continue;
            }
            let Some(bg) = slot.depth_bg.as_ref() else {
                continue;
            };
            pass.set_pipeline(self.prepass_pipeline(device, slot.pipeline_key.double_sided));
            pass.set_bind_group(0, bg, &[]);
            pass.draw_indirect(&slot.ctrl_buf, 0);
        }
    }

    pub(super) fn draw_lit<'a>(
        &'a self,
        device: &wgpu::Device,
        pass: &mut wgpu::RenderPass<'_>,
        scene_bg: &'a wgpu::BindGroup,
        default_mat_bg: &'a wgpu::BindGroup,
        resolve_mat_bg: &impl Fn(usize) -> Option<&'a wgpu::BindGroup>,
    ) {
        for slot in &self.slots[..self.active_slot_count] {
            if slot.use_visbuf {
                continue;
            }
            let Some(bg) = slot.lit_bg.as_ref() else {
                continue;
            };
            pass.set_pipeline(self.lit_pipeline(device, slot.pipeline_key, slot.solid_opaque));
            pass.set_bind_group(0, scene_bg, &[]);
            let mat_bg = if slot.debug_cluster_colors {
                default_mat_bg
            } else {
                slot.mat_tex_slot
                    .and_then(resolve_mat_bg)
                    .unwrap_or(default_mat_bg)
            };
            pass.set_bind_group(1, mat_bg, &[]);
            pass.set_bind_group(2, bg, &[slot.draw_uniform_offset]);
            pass.draw_indirect(&slot.ctrl_buf, 0);
        }
    }

    pub(super) fn read_stats(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<MeshletStats, crate::RenderError> {
        if self.active_slot_count == 0 {
            return Ok(MeshletStats::default());
        }
        let n = self.active_slot_count;
        let stride = 32_u64; // 7 u32s padded to 32 B
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relic-meshlet-inst-stats-readback"),
            size: (n as u64) * stride,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("relic-meshlet-inst-stats-copy"),
        });
        for (i, slot) in self.slots[..n].iter().enumerate() {
            enc.copy_buffer_to_buffer(
                &slot.ctrl_buf,
                INSTANCED_STATS_OFFSET,
                &staging,
                (i as u64) * stride,
                28,
            );
        }
        queue.submit(Some(enc.finish()));
        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            drop(tx.send(res));
        });
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|_| {
                crate::RenderError::Readback("meshlet instanced stats poll failed".into())
            })?;
        rx.recv()
            .map_err(|_| {
                crate::RenderError::Readback("meshlet instanced stats channel closed".into())
            })?
            .map_err(|_| {
                crate::RenderError::Readback("meshlet instanced stats map failed".into())
            })?;
        let data = slice.get_mapped_range().map_err(|_| {
            crate::RenderError::Readback("meshlet instanced stats view failed".into())
        })?;
        let mut total = MeshletStats::default();
        for i in 0..n {
            let off = i * (stride as usize);
            let w: &[u32] = bytemuck::cast_slice(&data[off..off + 28]);
            total.accumulate(MeshletStats {
                total_clusters: w[0],
                drawn_clusters: w[1],
                drawn_triangles: w[2],
                culled_frustum: w[3],
                culled_cone: w[4],
                culled_lod: w[5],
                culled_hiz: w[6],
            });
        }
        drop(data);
        staging.unmap();
        Ok(total)
    }
}
