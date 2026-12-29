//! Hardware `R32Uint` visibility-buffer geometry pass, unified DAG arena, and analytical-
//! barycentric deferred PBR material resolve pass (`--features meshlets`).

use std::collections::HashMap;

use bytemuck::{Pod, Zeroable};
use relic_core::MAX_MESHLET_TRIANGLES;
use wgpu::util::DeviceExt;

use crate::context::{DEPTH_FORMAT, TargetFormats, color_target};
use crate::mesh::SharedMeshResources;

use super::types::{MeshletDrawUniforms, UploadedMeshletDag};
#[cfg(feature = "compute")]
use super::visbuf_wgsl::VISBUF_EMIT_WGSL;
use super::visbuf_wgsl::{VISBUF_GEOM_WGSL, build_visbuf_resolve_wgsl};

const MAX_CLUSTER_DRAW_VERTS: u32 = (MAX_MESHLET_TRIANGLES as u32) * 3;
const INITIAL_PAIR_HALF_CAP: u32 = 4_096;
const INITIAL_INSTANCE_CAP: u32 = 256;
const INITIAL_DRAW_CAP: u32 = 64;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(super) struct VisCameraUniforms {
    pub view_proj: [[f32; 4]; 4],
    pub pair_offset: [u32; 4],
}

const _: () = assert!(std::mem::size_of::<VisCameraUniforms>() == 80);

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(super) struct VisResolveUniforms {
    pub viewport: [f32; 4],
    pub filter_params: [u32; 4],
}

const _: () = assert!(std::mem::size_of::<VisResolveUniforms>() == 32);

#[cfg(feature = "compute")]
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(super) struct VisEmitUniforms {
    pub bases: [u32; 4],
    pub ctrl_info: [u32; 4],
    pub mode: [u32; 4],
}

#[cfg(feature = "compute")]
const _: () = assert!(std::mem::size_of::<VisEmitUniforms>() == 48);

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct DagArenaSpan {
    pub vert_base: u32,
    pub idx_base: u32,
}

#[cfg(feature = "compute")]
pub(super) struct VisEmitRequest<'a> {
    pub dag_id: u64,
    pub inst_or_pair_base: u32,
    pub draw_slot: u32,
    pub double_sided: bool,
    pub src_pair_offset: u32,
    pub count_ctrl_word: u32,
    pub is_instanced: bool,
    pub src_pairs: &'a wgpu::Buffer,
    pub src_ctrl: &'a wgpu::Buffer,
}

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

/// Lazily-allocated hardware `R32Uint` visibility-buffer pass owned by [`super::MeshletPass`].
#[derive(Debug)]
pub(super) struct VisBufferPass {
    formats: TargetFormats,
    geom_bgl: wgpu::BindGroupLayout,
    geom_pipe_front: wgpu::RenderPipeline,
    geom_pipe_back: wgpu::RenderPipeline,
    resolve_bgl: wgpu::BindGroupLayout,
    resolve_pipeline: wgpu::RenderPipeline,
    resolve_shader: wgpu::ShaderModule,
    resolve_layout: wgpu::PipelineLayout,
    cam_buf_front: wgpu::Buffer,
    cam_buf_back: wgpu::Buffer,
    resolve_u_buf: wgpu::Buffer,
    resolve_u_stride: u64,
    resolve_u_cap: usize,
    arena_verts: wgpu::Buffer,
    arena_verts_cap: u32,
    arena_indices: wgpu::Buffer,
    arena_indices_cap: u32,
    arena_dag_key: Vec<u64>,
    pub(super) arena_spans: HashMap<u64, DagArenaSpan>,
    pairs_buf: wgpu::Buffer,
    pair_half_cap: u32,
    instances_buf: wgpu::Buffer,
    instances_cap: u32,
    draws_buf: wgpu::Buffer,
    draws_cap: u32,
    ctrl_buf: wgpu::Buffer,
    target_size: (u32, u32),
    vis_tex: Option<wgpu::Texture>,
    vis_view: Option<wgpu::TextureView>,
    vis_depth_tex: Option<wgpu::Texture>,
    vis_depth_view: Option<wgpu::TextureView>,
    depth_seed: Option<crate::depth_copy::SceneDepthCopy>,
    geom_bg_front: Option<wgpu::BindGroup>,
    geom_bg_back: Option<wgpu::BindGroup>,
    resolve_bg: Option<wgpu::BindGroup>,
    cpu_front_count: u32,
    cpu_back_count: u32,
    use_indirect: bool,
    pub(super) active_mat_slots: Vec<Option<usize>>,
    pub(super) active_has_front: bool,
    pub(super) active_has_back: bool,
    #[cfg(feature = "compute")]
    emit_bgl: Option<wgpu::BindGroupLayout>,
    #[cfg(feature = "compute")]
    emit_pipeline: Option<wgpu::ComputePipeline>,
    #[cfg(feature = "compute")]
    emit_u_buf: Option<wgpu::Buffer>,
    #[cfg(feature = "compute")]
    emit_u_stride: u64,
    #[cfg(feature = "compute")]
    emit_u_cap: usize,
}

impl VisBufferPass {
    /// Returns `Some` when the device supports `>= 5` storage buffers per shader stage
    /// (`wgpu::Features::empty()`, baseline WebGPU/Metal/Vulkan/DX12).
    pub(super) fn try_new(
        device: &wgpu::Device,
        formats: TargetFormats,
        shared: &SharedMeshResources,
    ) -> Option<Self> {
        if device.limits().max_storage_buffers_per_shader_stage < 5 {
            return None;
        }
        let geom_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-meshlet-visbuf-geom-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(
                            std::mem::size_of::<VisCameraUniforms>() as u64,
                        ),
                    },
                    count: None,
                },
                storage_ro_entry(1, wgpu::ShaderStages::VERTEX),
                storage_ro_entry(2, wgpu::ShaderStages::VERTEX),
                storage_ro_entry(3, wgpu::ShaderStages::VERTEX),
                storage_ro_entry(4, wgpu::ShaderStages::VERTEX),
            ],
        });
        let geom_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-meshlet-visbuf-geom-pl"),
            bind_group_layouts: &[Some(&geom_bgl)],
            immediate_size: 0,
        });
        let geom_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-meshlet-visbuf-geom-wgsl"),
            source: wgpu::ShaderSource::Wgsl(VISBUF_GEOM_WGSL.into()),
        });
        let make_geom_pipe = |label: &str, cull: Option<wgpu::Face>| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&geom_pl),
                vertex: wgpu::VertexState {
                    module: &geom_shader,
                    entry_point: Some("vs_visbuf"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &geom_shader,
                    entry_point: Some("fs_visbuf"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::R32Uint,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode: cull,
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
        };
        let geom_pipe_front =
            make_geom_pipe("relic-meshlet-visbuf-geom-front", Some(wgpu::Face::Back));
        let geom_pipe_back = make_geom_pipe("relic-meshlet-visbuf-geom-back", None);

        let resolve_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-meshlet-visbuf-resolve-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: wgpu::BufferSize::new(std::mem::size_of::<
                            VisResolveUniforms,
                        >() as u64),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Uint,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                storage_ro_entry(2, wgpu::ShaderStages::FRAGMENT),
                storage_ro_entry(3, wgpu::ShaderStages::FRAGMENT),
                storage_ro_entry(4, wgpu::ShaderStages::FRAGMENT),
                storage_ro_entry(5, wgpu::ShaderStages::FRAGMENT),
                storage_ro_entry(6, wgpu::ShaderStages::FRAGMENT),
            ],
        });
        let resolve_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-meshlet-visbuf-resolve-pl"),
            bind_group_layouts: &[
                Some(&shared.scene_bgl),
                Some(&shared.defaults.layout),
                Some(&resolve_bgl),
            ],
            immediate_size: 0,
        });
        let resolve_src = build_visbuf_resolve_wgsl();
        let resolve_shader = crate::shader_module::create(
            device,
            "relic-meshlet-visbuf-resolve-wgsl",
            &resolve_src,
            shared.hook_shader(),
            None,
        );
        let resolve_pipeline =
            Self::create_resolve_pipeline(device, &resolve_layout, &resolve_shader, formats);

        let min_align = u64::from(device.limits().min_uniform_buffer_offset_alignment.max(256));
        let resolve_u_stride =
            (std::mem::size_of::<VisResolveUniforms>() as u64).div_ceil(min_align) * min_align;
        let resolve_u_cap = 16_usize;
        let resolve_u_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relic-meshlet-visbuf-resolve-u"),
            size: resolve_u_stride * (resolve_u_cap as u64),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let cam_buf_front = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-meshlet-visbuf-cam-front"),
            contents: bytemuck::bytes_of(&VisCameraUniforms::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let cam_buf_back = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-meshlet-visbuf-cam-back"),
            contents: bytemuck::bytes_of(&VisCameraUniforms::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let arena_verts_cap = 1_024_u32;
        let arena_indices_cap = 4_096_u32;
        let arena_verts = Self::alloc_storage(
            device,
            "relic-meshlet-visbuf-arena-verts",
            u64::from(arena_verts_cap) * 24,
            wgpu::BufferUsages::COPY_DST,
        );
        let arena_indices = Self::alloc_storage(
            device,
            "relic-meshlet-visbuf-arena-indices",
            u64::from(arena_indices_cap) * 4,
            wgpu::BufferUsages::COPY_DST,
        );
        let pairs_buf = Self::alloc_storage(
            device,
            "relic-meshlet-visbuf-pairs",
            u64::from(INITIAL_PAIR_HALF_CAP) * 2 * 16,
            wgpu::BufferUsages::COPY_DST,
        );
        let instances_buf = Self::alloc_storage(
            device,
            "relic-meshlet-visbuf-instances",
            u64::from(INITIAL_INSTANCE_CAP) * 64,
            wgpu::BufferUsages::COPY_DST,
        );
        let draws_buf = Self::alloc_storage(
            device,
            "relic-meshlet-visbuf-draws",
            u64::from(INITIAL_DRAW_CAP) * (std::mem::size_of::<MeshletDrawUniforms>() as u64),
            wgpu::BufferUsages::COPY_DST,
        );
        let ctrl_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relic-meshlet-visbuf-ctrl"),
            size: 32,
            usage: wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        #[cfg(feature = "compute")]
        let (emit_bgl, emit_pipeline, emit_u_buf, emit_u_stride, emit_u_cap) =
            if crate::context::supports_compute(device) {
                let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("relic-meshlet-visbuf-emit-bgl"),
                    entries: &[
                        wgpu::BindGroupLayoutEntry {
                            binding: 0,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::Buffer {
                                ty: wgpu::BufferBindingType::Uniform,
                                has_dynamic_offset: true,
                                min_binding_size: wgpu::BufferSize::new(std::mem::size_of::<
                                    VisEmitUniforms,
                                >(
                                )
                                    as u64),
                            },
                            count: None,
                        },
                        storage_ro_entry(1, wgpu::ShaderStages::COMPUTE),
                        storage_ro_entry(2, wgpu::ShaderStages::COMPUTE),
                        storage_ro_entry(3, wgpu::ShaderStages::COMPUTE),
                        wgpu::BindGroupLayoutEntry {
                            binding: 4,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::Buffer {
                                ty: wgpu::BufferBindingType::Storage { read_only: false },
                                has_dynamic_offset: false,
                                min_binding_size: None,
                            },
                            count: None,
                        },
                        wgpu::BindGroupLayoutEntry {
                            binding: 5,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::Buffer {
                                ty: wgpu::BufferBindingType::Storage { read_only: false },
                                has_dynamic_offset: false,
                                min_binding_size: None,
                            },
                            count: None,
                        },
                    ],
                });
                let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("relic-meshlet-visbuf-emit-pl"),
                    bind_group_layouts: &[Some(&bgl)],
                    immediate_size: 0,
                });
                let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("relic-meshlet-visbuf-emit-wgsl"),
                    source: wgpu::ShaderSource::Wgsl(VISBUF_EMIT_WGSL.into()),
                });
                let pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("relic-meshlet-visbuf-emit-pipe"),
                    layout: Some(&pl),
                    module: &shader,
                    entry_point: Some("cs_vis_emit_pairs"),
                    compilation_options: Default::default(),
                    cache: None,
                });
                let stride =
                    (std::mem::size_of::<VisEmitUniforms>() as u64).div_ceil(min_align) * min_align;
                let cap = 64_usize;
                let ubuf = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("relic-meshlet-visbuf-emit-u"),
                    size: stride * (cap as u64),
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                (Some(bgl), Some(pipe), Some(ubuf), stride, cap)
            } else {
                (None, None, None, min_align, 0)
            };

        Some(Self {
            formats,
            geom_bgl,
            geom_pipe_front,
            geom_pipe_back,
            resolve_bgl,
            resolve_pipeline,
            resolve_shader,
            resolve_layout,
            cam_buf_front,
            cam_buf_back,
            resolve_u_buf,
            resolve_u_stride,
            resolve_u_cap,
            arena_verts,
            arena_verts_cap,
            arena_indices,
            arena_indices_cap,
            arena_dag_key: Vec::new(),
            arena_spans: HashMap::new(),
            pairs_buf,
            pair_half_cap: INITIAL_PAIR_HALF_CAP,
            instances_buf,
            instances_cap: INITIAL_INSTANCE_CAP,
            draws_buf,
            draws_cap: INITIAL_DRAW_CAP,
            ctrl_buf,
            target_size: (0, 0),
            vis_tex: None,
            vis_view: None,
            vis_depth_tex: None,
            vis_depth_view: None,
            depth_seed: None,
            geom_bg_front: None,
            geom_bg_back: None,
            resolve_bg: None,
            cpu_front_count: 0,
            cpu_back_count: 0,
            use_indirect: false,
            active_mat_slots: Vec::new(),
            active_has_front: false,
            active_has_back: false,
            #[cfg(feature = "compute")]
            emit_bgl,
            #[cfg(feature = "compute")]
            emit_pipeline,
            #[cfg(feature = "compute")]
            emit_u_buf,
            #[cfg(feature = "compute")]
            emit_u_stride,
            #[cfg(feature = "compute")]
            emit_u_cap,
        })
    }

    fn alloc_storage(
        device: &wgpu::Device,
        label: &str,
        bytes: u64,
        extra: wgpu::BufferUsages,
    ) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: bytes.max(16),
            usage: wgpu::BufferUsages::STORAGE | extra,
            mapped_at_creation: false,
        })
    }

    fn create_resolve_pipeline(
        device: &wgpu::Device,
        layout: &wgpu::PipelineLayout,
        shader: &wgpu::ShaderModule,
        formats: TargetFormats,
    ) -> wgpu::RenderPipeline {
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("relic-meshlet-visbuf-resolve-pipe"),
            layout: Some(layout),
            vertex: wgpu::VertexState {
                module: shader,
                entry_point: Some("vs_visbuf_resolve"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: shader,
                entry_point: Some("fs_visbuf_resolve"),
                compilation_options: Default::default(),
                targets: &color_target(formats.color, None),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: formats.depth,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState {
                count: formats.samples,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            multiview_mask: None,
            cache: None,
        })
    }

    pub(super) fn ensure_formats(&mut self, device: &wgpu::Device, formats: TargetFormats) {
        if self.formats != formats {
            self.formats = formats;
            self.resolve_pipeline = Self::create_resolve_pipeline(
                device,
                &self.resolve_layout,
                &self.resolve_shader,
                formats,
            );
        }
    }

    pub(super) fn release_transient_targets(&mut self) {
        self.vis_tex = None;
        self.vis_view = None;
        self.vis_depth_tex = None;
        self.vis_depth_view = None;
        self.depth_seed = None;
        self.target_size = (0, 0);
        self.resolve_bg = None;
    }

    pub(super) fn clear_frame(&mut self) {
        self.active_mat_slots.clear();
        self.active_has_front = false;
        self.active_has_back = false;
        self.cpu_front_count = 0;
        self.cpu_back_count = 0;
        self.use_indirect = false;
    }

    #[inline]
    pub(super) fn has_draws(&self) -> bool {
        self.active_has_front || self.active_has_back
    }

    /// Rebuilds the unified DAG vertex/index arena only when the set of referenced DAGs changes.
    pub(super) fn ensure_arena(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        dags: &HashMap<u64, UploadedMeshletDag>,
        needed_dag_ids: &[u64],
    ) {
        let mut sorted: Vec<u64> = needed_dag_ids.to_vec();
        sorted.sort_unstable();
        sorted.dedup();
        if sorted == self.arena_dag_key {
            return;
        }

        let mut total_verts = 0_u32;
        let mut total_indices = 0_u32;
        for &id in &sorted {
            if let Some(d) = dags.get(&id) {
                total_verts = total_verts.saturating_add(d.vertex_count);
                total_indices = total_indices.saturating_add(d.vis_index_count);
            }
        }
        if total_verts > self.arena_verts_cap {
            self.arena_verts_cap = total_verts.next_power_of_two().max(1_024);
            self.arena_verts = Self::alloc_storage(
                device,
                "relic-meshlet-visbuf-arena-verts",
                u64::from(self.arena_verts_cap) * 24,
                wgpu::BufferUsages::COPY_DST,
            );
            self.geom_bg_front = None;
            self.geom_bg_back = None;
            self.resolve_bg = None;
        }
        if total_indices > self.arena_indices_cap {
            self.arena_indices_cap = total_indices.next_power_of_two().max(4_096);
            self.arena_indices = Self::alloc_storage(
                device,
                "relic-meshlet-visbuf-arena-indices",
                u64::from(self.arena_indices_cap) * 4,
                wgpu::BufferUsages::COPY_DST,
            );
            self.geom_bg_front = None;
            self.geom_bg_back = None;
            self.resolve_bg = None;
        }

        self.arena_spans.clear();
        let mut v_cur = 0_u32;
        let mut i_cur = 0_u32;
        for &id in &sorted {
            let Some(d) = dags.get(&id) else { continue };
            if d.vertex_count == 0 || d.vis_index_count == 0 {
                continue;
            }
            let Some(src_idx) = d.vis_index_buf.as_ref() else {
                continue;
            };
            encoder.copy_buffer_to_buffer(
                &d.vertex_buf,
                0,
                &self.arena_verts,
                u64::from(v_cur) * 24,
                u64::from(d.vertex_count) * 24,
            );
            encoder.copy_buffer_to_buffer(
                src_idx,
                0,
                &self.arena_indices,
                u64::from(i_cur) * 4,
                u64::from(d.vis_index_count) * 4,
            );
            self.arena_spans.insert(
                id,
                DagArenaSpan {
                    vert_base: v_cur,
                    idx_base: i_cur,
                },
            );
            v_cur = v_cur.saturating_add(d.vertex_count);
            i_cur = i_cur.saturating_add(d.vis_index_count);
        }
        self.arena_dag_key = sorted;
    }

    pub(super) fn ensure_targets(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        let size = (width.max(1), height.max(1));
        if self.target_size == size && self.vis_tex.is_some() && self.vis_depth_tex.is_some() {
            return;
        }
        let vis_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("relic-meshlet-visbuf-id"),
            size: wgpu::Extent3d {
                width: size.0,
                height: size.1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R32Uint,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let vis_view = vis_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let vis_depth_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("relic-meshlet-visbuf-depth"),
            size: wgpu::Extent3d {
                width: size.0,
                height: size.1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let vis_depth_view = vis_depth_tex.create_view(&wgpu::TextureViewDescriptor::default());
        self.vis_tex = Some(vis_tex);
        self.vis_view = Some(vis_view);
        self.vis_depth_tex = Some(vis_depth_tex);
        self.vis_depth_view = Some(vis_depth_view);
        self.target_size = size;
        self.resolve_bg = None;
    }

    pub(super) fn ensure_dynamic_caps(
        &mut self,
        device: &wgpu::Device,
        pair_half_needed: u32,
        inst_needed: u32,
        draw_needed: u32,
        resolve_passes_needed: usize,
    ) {
        if pair_half_needed > self.pair_half_cap {
            self.pair_half_cap = pair_half_needed
                .next_power_of_two()
                .max(INITIAL_PAIR_HALF_CAP);
            self.pairs_buf = Self::alloc_storage(
                device,
                "relic-meshlet-visbuf-pairs",
                u64::from(self.pair_half_cap) * 2 * 16,
                wgpu::BufferUsages::COPY_DST,
            );
            self.geom_bg_front = None;
            self.geom_bg_back = None;
            self.resolve_bg = None;
        }
        if inst_needed > self.instances_cap {
            self.instances_cap = inst_needed.next_power_of_two().max(INITIAL_INSTANCE_CAP);
            self.instances_buf = Self::alloc_storage(
                device,
                "relic-meshlet-visbuf-instances",
                u64::from(self.instances_cap) * 64,
                wgpu::BufferUsages::COPY_DST,
            );
            self.geom_bg_front = None;
            self.geom_bg_back = None;
            self.resolve_bg = None;
        }
        if draw_needed > self.draws_cap {
            self.draws_cap = draw_needed.next_power_of_two().max(INITIAL_DRAW_CAP);
            self.draws_buf = Self::alloc_storage(
                device,
                "relic-meshlet-visbuf-draws",
                u64::from(self.draws_cap) * (std::mem::size_of::<MeshletDrawUniforms>() as u64),
                wgpu::BufferUsages::COPY_DST,
            );
            self.resolve_bg = None;
        }
        if resolve_passes_needed > self.resolve_u_cap {
            self.resolve_u_cap = resolve_passes_needed.next_power_of_two().max(16);
            self.resolve_u_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("relic-meshlet-visbuf-resolve-u"),
                size: self.resolve_u_stride * (self.resolve_u_cap as u64),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.resolve_bg = None;
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "uploads visibility-buffer camera, instance, draw, pair, and resolve-filter buffers together"
    )]
    pub(super) fn write_frame_buffers(
        &mut self,
        queue: &wgpu::Queue,
        view_proj: [[f32; 4]; 4],
        instances_bytes: &[u8],
        draws_bytes: &[u8],
        front_pairs: &[[u32; 4]],
        back_pairs: &[[u32; 4]],
        use_indirect: bool,
        mat_slots: Vec<Option<usize>>,
        has_front: bool,
        has_back: bool,
    ) {
        self.use_indirect = use_indirect;
        self.active_mat_slots = mat_slots;
        self.active_has_front = has_front;
        self.active_has_back = has_back;
        self.cpu_front_count = front_pairs.len() as u32;
        self.cpu_back_count = back_pairs.len() as u32;

        let cam_f = VisCameraUniforms {
            view_proj,
            pair_offset: [0, 0, 0, 0],
        };
        let cam_b = VisCameraUniforms {
            view_proj,
            pair_offset: [self.pair_half_cap, 0, 0, 0],
        };
        queue.write_buffer(&self.cam_buf_front, 0, bytemuck::bytes_of(&cam_f));
        queue.write_buffer(&self.cam_buf_back, 0, bytemuck::bytes_of(&cam_b));
        if !instances_bytes.is_empty() {
            queue.write_buffer(&self.instances_buf, 0, instances_bytes);
        }
        if !draws_bytes.is_empty() {
            queue.write_buffer(&self.draws_buf, 0, draws_bytes);
        }
        if !front_pairs.is_empty() {
            queue.write_buffer(&self.pairs_buf, 0, bytemuck::cast_slice(front_pairs));
        }
        if !back_pairs.is_empty() {
            let off = u64::from(self.pair_half_cap) * 16;
            queue.write_buffer(&self.pairs_buf, off, bytemuck::cast_slice(back_pairs));
        }
        let init_ctrl: [u32; 8] = [
            MAX_CLUSTER_DRAW_VERTS,
            0,
            0,
            0,
            MAX_CLUSTER_DRAW_VERTS,
            0,
            0,
            0,
        ];
        queue.write_buffer(&self.ctrl_buf, 0, bytemuck::cast_slice(&init_ctrl));

        // Write per-mat-slot resolve uniform entries.
        let filter_enabled = u32::from(self.active_mat_slots.len() > 1);
        let (wf, hf) = (
            self.target_size.0.max(1) as f32,
            self.target_size.1.max(1) as f32,
        );
        let pass_count = self.active_mat_slots.len().max(1);
        for i in 0..pass_count {
            let slot_tag = self
                .active_mat_slots
                .get(i)
                .copied()
                .flatten()
                .map_or(0_u32, |s| (s as u32).saturating_add(1));
            let ru = VisResolveUniforms {
                viewport: [wf, hf, 1.0 / wf, 1.0 / hf],
                filter_params: [filter_enabled, slot_tag, 0, 0],
            };
            queue.write_buffer(
                &self.resolve_u_buf,
                (i as u64) * self.resolve_u_stride,
                bytemuck::bytes_of(&ru),
            );
        }
    }

    #[cfg(feature = "compute")]
    pub(super) fn encode_emit_pairs(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        dags: &HashMap<u64, UploadedMeshletDag>,
        requests: &[VisEmitRequest<'_>],
        max_dispatches_per_req: u32,
    ) {
        let (Some(bgl), Some(pipe)) = (self.emit_bgl.as_ref(), self.emit_pipeline.as_ref()) else {
            return;
        };
        if requests.is_empty() {
            return;
        }
        if requests.len() > self.emit_u_cap {
            self.emit_u_cap = requests.len().next_power_of_two().max(64);
            self.emit_u_buf = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("relic-meshlet-visbuf-emit-u"),
                size: self.emit_u_stride * (self.emit_u_cap as u64),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
        }
        let Some(u_buf) = self.emit_u_buf.as_ref() else {
            return;
        };
        let workgroups = max_dispatches_per_req.div_ceil(64).max(1);

        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("relic-meshlet-visbuf-emit"),
            timestamp_writes: None,
        });
        pass.set_pipeline(pipe);
        for (i, req) in requests.iter().enumerate() {
            let Some(span) = self.arena_spans.get(&req.dag_id).copied() else {
                continue;
            };
            let Some(cluster_buf) = dags.get(&req.dag_id).and_then(|d| d.cluster_buf.as_ref())
            else {
                continue;
            };
            let eu = VisEmitUniforms {
                bases: [
                    span.idx_base,
                    span.vert_base,
                    req.inst_or_pair_base,
                    req.draw_slot,
                ],
                ctrl_info: [
                    req.src_pair_offset,
                    req.count_ctrl_word,
                    if req.double_sided {
                        self.pair_half_cap
                    } else {
                        0
                    },
                    self.pair_half_cap,
                ],
                mode: [
                    if req.double_sided { 4 } else { 0 },
                    u32::from(req.is_instanced),
                    0,
                    0,
                ],
            };
            let off = (i as u64) * self.emit_u_stride;
            queue.write_buffer(u_buf, off, bytemuck::bytes_of(&eu));
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("relic-meshlet-visbuf-emit-bg"),
                layout: bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: u_buf,
                            offset: 0,
                            size: wgpu::BufferSize::new(
                                std::mem::size_of::<VisEmitUniforms>() as u64
                            ),
                        }),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: cluster_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: req.src_pairs.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: req.src_ctrl.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: self.pairs_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: self.ctrl_buf.as_entire_binding(),
                    },
                ],
            });
            pass.set_bind_group(0, &bg, &[off as u32]);
            pass.dispatch_workgroups(workgroups, 1, 1);
        }
    }

    fn ensure_draw_bgs(&mut self, device: &wgpu::Device) {
        let make_geom = |cam_buf: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("relic-meshlet-visbuf-geom-bg"),
                layout: &self.geom_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: cam_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self.arena_verts.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: self.arena_indices.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: self.pairs_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: self.instances_buf.as_entire_binding(),
                    },
                ],
            })
        };
        if self.geom_bg_front.is_none() {
            self.geom_bg_front = Some(make_geom(&self.cam_buf_front));
        }
        if self.geom_bg_back.is_none() {
            self.geom_bg_back = Some(make_geom(&self.cam_buf_back));
        }
        if self.resolve_bg.is_none()
            && let Some(vis_view) = self.vis_view.as_ref()
        {
            self.resolve_bg = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("relic-meshlet-visbuf-resolve-bg"),
                layout: &self.resolve_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &self.resolve_u_buf,
                            offset: 0,
                            size: wgpu::BufferSize::new(
                                std::mem::size_of::<VisResolveUniforms>() as u64
                            ),
                        }),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(vis_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: self.arena_verts.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: self.arena_indices.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: self.pairs_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: self.instances_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: self.draws_buf.as_entire_binding(),
                    },
                ],
            }));
        }
    }

    /// Encodes the ultra-thin `R32Uint` visibility-buffer geometry pass (zero PBR shading).
    /// When `seed_depth` is provided (1× single-sample regular depth pre-pass), copies it into
    /// `vis_depth_tex` via a WebGPU-portable depth-copy render pass so foreground occluders reject
    /// hidden meshlet pixels via Early-Z.
    pub(super) fn encode_geometry_pass(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        seed_depth: Option<&wgpu::TextureView>,
    ) {
        if !self.has_draws() {
            return;
        }
        self.ensure_draw_bgs(device);
        let (Some(vis_view), Some(vis_depth_view)) =
            (self.vis_view.as_ref(), self.vis_depth_view.as_ref())
        else {
            return;
        };
        let seeded = if let Some(src_depth) = seed_depth {
            let copy = self
                .depth_seed
                .get_or_insert_with(|| crate::depth_copy::SceneDepthCopy::new(device, 1));
            copy.copy_view_into(device, encoder, src_depth, vis_depth_view);
            true
        } else {
            false
        };

        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("relic-meshlet-visbuf-geom"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: vis_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: vis_depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: if seeded {
                        wgpu::LoadOp::Load
                    } else {
                        wgpu::LoadOp::Clear(1.0)
                    },
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });

        if self.active_has_front
            && let Some(bg) = self.geom_bg_front.as_ref()
        {
            pass.set_pipeline(&self.geom_pipe_front);
            pass.set_bind_group(0, bg, &[]);
            if self.use_indirect {
                pass.draw_indirect(&self.ctrl_buf, 0);
            } else if self.cpu_front_count > 0 {
                pass.draw(0..MAX_CLUSTER_DRAW_VERTS, 0..self.cpu_front_count);
            }
        }
        if self.active_has_back
            && let Some(bg) = self.geom_bg_back.as_ref()
        {
            pass.set_pipeline(&self.geom_pipe_back);
            pass.set_bind_group(0, bg, &[]);
            if self.use_indirect {
                pass.draw_indirect(&self.ctrl_buf, 16);
            } else if self.cpu_back_count > 0 {
                pass.draw(0..MAX_CLUSTER_DRAW_VERTS, 0..self.cpu_back_count);
            }
        }
    }

    /// Resolves the `R32Uint` visibility buffer with full PBR + IBL + shadow shading once per
    /// visible pixel into `pass` (exact analytical barycentrics + `textureSampleGrad` + depth write).
    pub(super) fn draw_resolve<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'_>,
        scene_bg: &'a wgpu::BindGroup,
        default_mat_bg: &'a wgpu::BindGroup,
        resolve_mat_bg: &impl Fn(usize) -> Option<&'a wgpu::BindGroup>,
    ) {
        if !self.has_draws() {
            return;
        }
        let Some(rbg) = self.resolve_bg.as_ref() else {
            return;
        };
        pass.set_pipeline(&self.resolve_pipeline);
        pass.set_bind_group(0, scene_bg, &[]);
        if self.active_mat_slots.is_empty() {
            pass.set_bind_group(1, default_mat_bg, &[]);
            pass.set_bind_group(2, rbg, &[0]);
            pass.draw(0..3, 0..1);
            return;
        }
        for (i, &slot) in self.active_mat_slots.iter().enumerate() {
            let mat_bg = slot.and_then(resolve_mat_bg).unwrap_or(default_mat_bg);
            pass.set_bind_group(1, mat_bg, &[]);
            pass.set_bind_group(2, rbg, &[(i as u32) * (self.resolve_u_stride as u32)]);
            pass.draw(0..3, 0..1);
        }
    }
}
