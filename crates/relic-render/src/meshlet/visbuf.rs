//! Hardware `R32Uint` visibility-buffer geometry pass, unified DAG arena, multi-material
//! [`GpuMeshletMaterial`] storage table, `16×16` compute tile-classified deferred shading
//! dispatch (`--features compute`), and portable (`wgpu::Features::empty()` / `wasm32`)
//! analytical-barycentric fullscreen PBR resolve fallback.

use std::collections::HashMap;

use bytemuck::{Pod, Zeroable};
use relic_core::{GpuMeshletMaterial, MAX_MESHLET_TRIANGLES, MeshletVisDebugMode};
use wgpu::util::DeviceExt;

use crate::context::{DEPTH_FORMAT, TargetFormats, color_target};
use crate::mesh::SharedMeshResources;

use super::types::{MeshletDrawUniforms, UploadedMeshletDag};
#[cfg(feature = "compute")]
use super::visbuf_tile_gpu::VisBufferTilePipeline;
#[cfg(feature = "compute")]
use super::visbuf_wgsl::VISBUF_EMIT_WGSL;
use super::visbuf_wgsl::{VISBUF_GEOM_WGSL, build_visbuf_resolve_wgsl};

pub(super) const MAX_CLUSTER_DRAW_VERTS: u32 = (MAX_MESHLET_TRIANGLES as u32) * 3;
pub(super) const INITIAL_PAIR_HALF_CAP: u32 = 4_096;
pub(super) const INITIAL_INSTANCE_CAP: u32 = 256;
pub(super) const INITIAL_DRAW_CAP: u32 = 64;
pub(super) const INITIAL_MATERIAL_CAP: u32 = 32;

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
    pub(super) geom_bgl: wgpu::BindGroupLayout,
    pub(super) geom_pipe_front: wgpu::RenderPipeline,
    pub(super) geom_pipe_back: wgpu::RenderPipeline,
    pub(super) resolve_bgl: wgpu::BindGroupLayout,
    pub(super) resolve_pipeline: wgpu::RenderPipeline,
    resolve_shader: wgpu::ShaderModule,
    resolve_layout: wgpu::PipelineLayout,
    pub(super) cam_buf_front: wgpu::Buffer,
    pub(super) cam_buf_back: wgpu::Buffer,
    pub(super) resolve_u_buf: wgpu::Buffer,
    pub(super) resolve_u_stride: u64,
    pub(super) resolve_u_cap: usize,
    pub(super) arena_verts: wgpu::Buffer,
    arena_verts_cap: u32,
    pub(super) arena_indices: wgpu::Buffer,
    arena_indices_cap: u32,
    arena_dag_key: Vec<u64>,
    pub(super) arena_spans: HashMap<u64, DagArenaSpan>,
    pub(super) pairs_buf: wgpu::Buffer,
    pub(super) pair_half_cap: u32,
    pub(super) instances_buf: wgpu::Buffer,
    pub(super) instances_cap: u32,
    pub(super) draws_buf: wgpu::Buffer,
    pub(super) draws_cap: u32,
    pub(super) materials_buf: wgpu::Buffer,
    pub(super) materials_cap: u32,
    pub(super) active_material_count: u32,
    pub(super) active_debug_mode: MeshletVisDebugMode,
    pub(super) ctrl_buf: wgpu::Buffer,
    pub(super) target_size: (u32, u32),
    vis_tex: Option<wgpu::Texture>,
    pub(super) vis_view: Option<wgpu::TextureView>,
    vis_depth_tex: Option<wgpu::Texture>,
    pub(super) vis_depth_view: Option<wgpu::TextureView>,
    pub(super) depth_seed: Option<crate::depth_copy::SceneDepthCopy>,
    pub(super) geom_bg_front: Option<wgpu::BindGroup>,
    pub(super) geom_bg_back: Option<wgpu::BindGroup>,
    pub(super) resolve_bg: Option<wgpu::BindGroup>,
    pub(super) cpu_front_count: u32,
    pub(super) cpu_back_count: u32,
    pub(super) use_indirect: bool,
    pub(super) active_mat_slots: Vec<Option<usize>>,
    pub(super) active_has_front: bool,
    pub(super) active_has_back: bool,
    #[cfg(feature = "compute")]
    pub(super) emit_bgl: Option<wgpu::BindGroupLayout>,
    #[cfg(feature = "compute")]
    pub(super) emit_pipeline: Option<wgpu::ComputePipeline>,
    #[cfg(feature = "compute")]
    pub(super) emit_u_buf: Option<wgpu::Buffer>,
    #[cfg(feature = "compute")]
    pub(super) emit_u_stride: u64,
    #[cfg(feature = "compute")]
    pub(super) emit_u_cap: usize,
    #[cfg(feature = "compute")]
    pub(super) tile_gpu: Option<VisBufferTilePipeline>,
}

impl VisBufferPass {
    /// Returns `Some` when the device supports `>= 6` storage buffers per shader stage
    /// (`wgpu::Features::empty()`, baseline WebGPU/Metal/Vulkan/DX12).
    pub(super) fn try_new(
        device: &wgpu::Device,
        formats: TargetFormats,
        shared: &SharedMeshResources,
    ) -> Option<Self> {
        if device.limits().max_storage_buffers_per_shader_stage < 6 {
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
                storage_ro_entry(7, wgpu::ShaderStages::FRAGMENT),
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
        let materials_buf = Self::alloc_storage(
            device,
            "relic-meshlet-visbuf-materials",
            u64::from(INITIAL_MATERIAL_CAP) * (std::mem::size_of::<GpuMeshletMaterial>() as u64),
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
            Self::build_emit_pipeline(device, min_align);
        #[cfg(feature = "compute")]
        let tile_gpu = VisBufferTilePipeline::try_new(device, formats);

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
            materials_buf,
            materials_cap: INITIAL_MATERIAL_CAP,
            active_material_count: 1,
            active_debug_mode: MeshletVisDebugMode::Shaded,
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
            #[cfg(feature = "compute")]
            tile_gpu,
        })
    }

    #[cfg(feature = "compute")]
    fn build_emit_pipeline(
        device: &wgpu::Device,
        min_align: u64,
    ) -> (
        Option<wgpu::BindGroupLayout>,
        Option<wgpu::ComputePipeline>,
        Option<wgpu::Buffer>,
        u64,
        usize,
    ) {
        if !crate::context::supports_compute(device) {
            return (None, None, None, min_align, 0);
        }
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-meshlet-visbuf-emit-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: wgpu::BufferSize::new(
                            std::mem::size_of::<VisEmitUniforms>() as u64,
                        ),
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
    }

    pub(super) fn alloc_storage(
        device: &wgpu::Device,
        label: &str,
        bytes: u64,
        extra: wgpu::BufferUsages,
    ) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: bytes.max(64),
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
            #[cfg(feature = "compute")]
            if let Some(tg) = self.tile_gpu.as_mut() {
                tg.ensure_formats(device, formats);
            }
        }
    }

    pub(super) fn invalidate_bgs(&mut self) {
        self.geom_bg_front = None;
        self.geom_bg_back = None;
        self.resolve_bg = None;
        #[cfg(feature = "compute")]
        if let Some(tg) = self.tile_gpu.as_mut() {
            tg.invalidate_bindings();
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
        #[cfg(feature = "compute")]
        if let Some(tg) = self.tile_gpu.as_mut() {
            tg.release_transient_targets();
        }
    }

    pub(super) fn clear_frame(&mut self) {
        self.active_mat_slots.clear();
        self.active_has_front = false;
        self.active_has_back = false;
        self.cpu_front_count = 0;
        self.cpu_back_count = 0;
        self.use_indirect = false;
        #[cfg(feature = "compute")]
        if let Some(tg) = self.tile_gpu.as_mut() {
            tg.clear_frame();
        }
    }

    #[inline]
    pub(super) fn has_draws(&self) -> bool {
        self.active_has_front || self.active_has_back
    }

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
            self.invalidate_bgs();
        }
        if total_indices > self.arena_indices_cap {
            self.arena_indices_cap = total_indices.next_power_of_two().max(4_096);
            self.arena_indices = Self::alloc_storage(
                device,
                "relic-meshlet-visbuf-arena-indices",
                u64::from(self.arena_indices_cap) * 4,
                wgpu::BufferUsages::COPY_DST,
            );
            self.invalidate_bgs();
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
        #[cfg(feature = "compute")]
        if let Some(tg) = self.tile_gpu.as_mut() {
            tg.ensure_targets(device, size.0, size.1);
        }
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
        #[cfg(feature = "compute")]
        if let Some(tg) = self.tile_gpu.as_mut() {
            tg.invalidate_bindings();
        }
    }
}
