//! Compute and fullscreen-resolve GPU pipelines, storage buffers, and pre-built ping-pong bind
//! groups for [`super::RestirDiPass`] (`--features compute`).

use bytemuck::Zeroable;
use relic_core::MAX_RESTIR_DI_LIGHTS;
use wgpu::util::DeviceExt;

use crate::color_hook::ColorHookBinding;
use crate::context::{TargetFormats, uniform_entry};
use crate::shader_module;
use crate::texture::sampled_texture_entry;

use super::compute_wgsl::{build_initial_temporal_wgsl, build_spatial_reuse_wgsl};
use super::gbuffer::{
    RestirGbufferPipelines, RestirGbufferSlot, allocate_stbn_texture, upload_stbn_pixels,
};
use super::lights::{MAX_RESTIR_BVH_NODES, dummy_bvh_node, dummy_light};
use super::resolve_wgsl::build_resolve_wgsl;
use super::{
    GpuRestirBvhNode, GpuRestirLight, Reservoir, RestirUniforms, supports_restir_di_compute,
};

const ADDITIVE_HDR_BLEND: wgpu::BlendState = wgpu::BlendState {
    color: wgpu::BlendComponent {
        src_factor: wgpu::BlendFactor::One,
        dst_factor: wgpu::BlendFactor::One,
        operation: wgpu::BlendOperation::Add,
    },
    alpha: wgpu::BlendComponent {
        src_factor: wgpu::BlendFactor::Zero,
        dst_factor: wgpu::BlendFactor::One,
        operation: wgpu::BlendOperation::Add,
    },
};

fn storage_entry(
    binding: u32,
    visibility: wgpu::ShaderStages,
    read_only: bool,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn depth_tex_entry(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Depth,
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn float_tex_entry(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    let mut e = sampled_texture_entry(binding);
    e.visibility = visibility;
    e
}

/// Final reservoir buffer resolved by Pass 4: `0 = hist[slot]`, `1 = work_a`, `2 = work_b`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FinalReservoirSource {
    HistorySlot = 0,
    WorkA = 1,
    WorkB = 2,
}

/// Screen-sized `1×` G-buffer, ping-pong `[Reservoir; N] + [PackedCellSurface; N]` history
/// buffers, spatial ping-pong buffers, and pre-built bind groups.
#[derive(Debug)]
pub(crate) struct RestirScreenResources {
    pub size: (u32, u32),
    pub res_size: (u32, u32),
    pub full_res: bool,
    pub gbuf: RestirGbufferSlot,
    pub _work_a: wgpu::Buffer,
    pub _work_b: wgpu::Buffer,
    pub _hist: [wgpu::Buffer; 2],
    /// `[slot]` fused Pass 1 (Initial RIS + Visibility) + Pass 2 (Temporal Reuse) writing `hist[slot]`.
    pub initial_temporal_bgs: [wgpu::BindGroup; 2],
    /// `[slot]` Pass 3.0 reading `hist[slot] -> work_a`.
    pub spatial0_bgs: [wgpu::BindGroup; 2],
    /// `[slot]` Pass 3.1 reading `work_a + hist[slot] (cell surfaces) -> work_b`.
    pub spatial1_bgs: [wgpu::BindGroup; 2],
    /// `[slot][FinalReservoirSource as usize]`.
    pub resolve_bgs: [[wgpu::BindGroup; 3]; 2],
}

/// Persistent GPU pipelines and scene buffers owned by [`super::RestirDiPass`] (`--features compute`).
#[derive(Debug)]
pub(crate) struct RestirGpuResources {
    pub gbuf_pipes: RestirGbufferPipelines,
    pub stbn_tex: wgpu::Texture,
    pub stbn_view: wgpu::TextureView,
    pub stbn_uploaded: bool,
    pub uniform_buf: wgpu::Buffer,
    pub spatial1_uniform_buf: wgpu::Buffer,
    pub lights_buf: wgpu::Buffer,
    pub bvh_buf: wgpu::Buffer,
    pub initial_temporal_bgl: wgpu::BindGroupLayout,
    pub spatial_bgl: wgpu::BindGroupLayout,
    pub resolve_bgl: wgpu::BindGroupLayout,
    pub initial_temporal_pipeline: wgpu::ComputePipeline,
    pub spatial_pipeline: wgpu::ComputePipeline,
    pub resolve_pipeline: wgpu::RenderPipeline,
    pub resolve_cold_pipeline: wgpu::RenderPipeline,
    pub screen: Option<RestirScreenResources>,
}

impl RestirGpuResources {
    pub(crate) fn try_new(
        device: &wgpu::Device,
        formats: TargetFormats,
        hook: Option<&ColorHookBinding>,
    ) -> Option<Self> {
        if !supports_restir_di_compute(device) {
            return None;
        }

        let gbuf_pipes = RestirGbufferPipelines::new(device, formats.samples);
        let (stbn_tex, stbn_view) = allocate_stbn_texture(device);

        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-restir-uniforms"),
            contents: bytemuck::bytes_of(&RestirUniforms::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let spatial1_uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-restir-spatial1-uniforms"),
            contents: bytemuck::bytes_of(&RestirUniforms::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let init_lights = vec![dummy_light(); MAX_RESTIR_DI_LIGHTS];
        let lights_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-restir-lights-buf"),
            contents: bytemuck::cast_slice(&init_lights),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let init_bvh = vec![dummy_bvh_node(); MAX_RESTIR_BVH_NODES];
        let bvh_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-restir-bvh-buf"),
            contents: bytemuck::cast_slice(&init_bvh),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        // Every shader stage binds `<= 4` storage buffers (`Limits::downlevel_defaults()`).
        let cs = wgpu::ShaderStages::COMPUTE;
        let initial_temporal_bgl =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("relic-restir-initial-temporal-bgl"),
                entries: &[
                    uniform_entry(0, cs),
                    storage_entry(1, cs, true),
                    storage_entry(2, cs, true),
                    storage_entry(3, cs, true),
                    storage_entry(4, cs, false),
                    depth_tex_entry(5, cs),
                    float_tex_entry(6, cs),
                    float_tex_entry(7, cs),
                    float_tex_entry(8, cs),
                ],
            });
        let spatial_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-restir-spatial-bgl"),
            entries: &[
                uniform_entry(0, cs),
                storage_entry(1, cs, true),
                storage_entry(2, cs, true),
                storage_entry(3, cs, true),
                storage_entry(4, cs, false),
                float_tex_entry(5, cs),
            ],
        });

        let fs = wgpu::ShaderStages::FRAGMENT;
        let resolve_entries = ColorHookBinding::with_layout_entry(
            hook,
            &[
                uniform_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT),
                storage_entry(1, fs, true),
                storage_entry(2, fs, true),
                storage_entry(3, fs, true),
                storage_entry(4, fs, true),
                depth_tex_entry(5, fs),
                float_tex_entry(6, fs),
                float_tex_entry(7, fs),
                float_tex_entry(8, fs),
                float_tex_entry(9, fs),
            ],
        );
        let resolve_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-restir-resolve-bgl"),
            entries: &resolve_entries,
        });

        rune_wgsl_gpu::install();
        let initial_temporal_pipeline = create_compute_pipe(
            device,
            "relic-restir-initial-temporal",
            &initial_temporal_bgl,
            &build_initial_temporal_wgsl(),
            "cs_restir_initial_temporal",
        );
        let spatial_pipeline = create_compute_pipe(
            device,
            "relic-restir-spatial",
            &spatial_bgl,
            &build_spatial_reuse_wgsl(),
            "cs_restir_spatial",
        );
        let resolve_pipeline = create_resolve_pipeline(device, &resolve_bgl, formats, hook, false);
        let resolve_cold_pipeline =
            create_resolve_pipeline(device, &resolve_bgl, formats, hook, true);

        let _ = (
            std::mem::size_of::<GpuRestirLight>(),
            std::mem::size_of::<GpuRestirBvhNode>(),
        );

        Some(Self {
            gbuf_pipes,
            stbn_tex,
            stbn_view,
            stbn_uploaded: false,
            uniform_buf,
            spatial1_uniform_buf,
            lights_buf,
            bvh_buf,
            initial_temporal_bgl,
            spatial_bgl,
            resolve_bgl,
            initial_temporal_pipeline,
            spatial_pipeline,
            resolve_pipeline,
            resolve_cold_pipeline,
            screen: None,
        })
    }

    pub(crate) fn ensure_stbn_uploaded(&mut self, queue: &wgpu::Queue) {
        if !self.stbn_uploaded {
            upload_stbn_pixels(queue, &self.stbn_tex);
            self.stbn_uploaded = true;
        }
    }

    pub(crate) fn rebuild_formats(
        &mut self,
        device: &wgpu::Device,
        formats: TargetFormats,
        hook: Option<&ColorHookBinding>,
    ) {
        self.gbuf_pipes
            .ensure_depth_samples(device, formats.samples);
        self.resolve_pipeline =
            create_resolve_pipeline(device, &self.resolve_bgl, formats, hook, false);
        self.resolve_cold_pipeline =
            create_resolve_pipeline(device, &self.resolve_bgl, formats, hook, true);
    }

    pub(crate) fn ensure_screen_resources(
        &mut self,
        device: &wgpu::Device,
        width: u32,
        height: u32,
        full_res: bool,
        hook: Option<&ColorHookBinding>,
    ) -> bool {
        let size = (width.max(1), height.max(1));
        let res_size = if full_res {
            size
        } else {
            (size.0.div_ceil(2).max(1), size.1.div_ceil(2).max(1))
        };
        if self
            .screen
            .as_ref()
            .is_some_and(|s| s.size == size && s.full_res == full_res)
        {
            return false;
        }

        let gbuf = RestirGbufferSlot::allocate(device, size.0, size.1, 0);
        let res_count = u64::from(res_size.0) * u64::from(res_size.1);
        let res_bytes = (res_count * (std::mem::size_of::<Reservoir>() as u64)).max(64);
        // `hist[slot]` stores `[Reservoir; res_count]` in `0..res_count` and
        // `[PackedCellSurface; res_count]` in `res_count..2*res_count` (`2 * 16 B = 32 B/cell`).
        let hist_bytes = (res_bytes * 2).max(128);
        let mk_buf = |label: &str, bytes: u64| -> wgpu::Buffer {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let work_a = mk_buf("relic-restir-reservoirs-work-a", res_bytes);
        let work_b = mk_buf("relic-restir-reservoirs-work-b", res_bytes);
        let hist = [
            mk_buf("relic-restir-hist-0", hist_bytes),
            mk_buf("relic-restir-hist-1", hist_bytes),
        ];

        let initial_temporal_bgs = std::array::from_fn(|slot| {
            let prev = 1 - slot;
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("relic-restir-initial-temporal-bg"),
                layout: &self.initial_temporal_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self.lights_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: self.bvh_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: hist[prev].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: hist[slot].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: wgpu::BindingResource::TextureView(&gbuf.depth_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: wgpu::BindingResource::TextureView(&gbuf.norm_rough_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: wgpu::BindingResource::TextureView(&gbuf.diff_ao_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: wgpu::BindingResource::TextureView(&self.stbn_view),
                    },
                ],
            })
        });

        let mk_spatial_bg = |u_buf: &wgpu::Buffer,
                             res_in: &wgpu::Buffer,
                             hist_slot: &wgpu::Buffer,
                             res_out: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("relic-restir-spatial-bg"),
                layout: &self.spatial_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: u_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self.lights_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: res_in.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: hist_slot.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: res_out.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: wgpu::BindingResource::TextureView(&self.stbn_view),
                    },
                ],
            })
        };

        let spatial0_bgs = std::array::from_fn(|slot| {
            mk_spatial_bg(&self.uniform_buf, &hist[slot], &hist[slot], &work_a)
        });
        let spatial1_bgs = std::array::from_fn(|slot| {
            mk_spatial_bg(&self.spatial1_uniform_buf, &work_a, &hist[slot], &work_b)
        });

        let resolve_bgs = std::array::from_fn(|slot| {
            let sources = [&hist[slot], &work_a, &work_b];
            std::array::from_fn(|src_idx| {
                let entries = ColorHookBinding::with_entry(
                    hook,
                    &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: self.uniform_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: self.lights_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: self.bvh_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: sources[src_idx].as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: hist[slot].as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: wgpu::BindingResource::TextureView(&gbuf.depth_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 6,
                            resource: wgpu::BindingResource::TextureView(&gbuf.norm_rough_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 7,
                            resource: wgpu::BindingResource::TextureView(&gbuf.diff_ao_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 8,
                            resource: wgpu::BindingResource::TextureView(&gbuf.f0_metal_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 9,
                            resource: wgpu::BindingResource::TextureView(&self.stbn_view),
                        },
                    ],
                );
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("relic-restir-resolve-bg"),
                    layout: &self.resolve_bgl,
                    entries: &entries,
                })
            })
        });

        self.screen = Some(RestirScreenResources {
            size,
            res_size,
            full_res,
            gbuf,
            _work_a: work_a,
            _work_b: work_b,
            _hist: hist,
            initial_temporal_bgs,
            spatial0_bgs,
            spatial1_bgs,
            resolve_bgs,
        });
        true
    }
}

fn create_compute_pipe(
    device: &wgpu::Device,
    label: &str,
    bgl: &wgpu::BindGroupLayout,
    wgsl: &str,
    entry_point: &str,
) -> wgpu::ComputePipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(wgsl.into()),
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[Some(bgl)],
        immediate_size: 0,
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(&layout),
        module: &shader,
        entry_point: Some(entry_point),
        compilation_options: Default::default(),
        cache: None,
    })
}

fn create_resolve_pipeline(
    device: &wgpu::Device,
    bgl: &wgpu::BindGroupLayout,
    formats: TargetFormats,
    hook: Option<&ColorHookBinding>,
    cold: bool,
) -> wgpu::RenderPipeline {
    let wgsl = build_resolve_wgsl(cold);
    let shader = shader_module::create(
        device,
        "relic-restir-resolve-shader",
        &wgsl,
        hook.map(|h| h.shader(0)),
        None,
    );
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("relic-restir-resolve-pl"),
        bind_group_layouts: &[Some(bgl)],
        immediate_size: 0,
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("relic-restir-resolve-pipeline"),
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_restir_resolve"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_restir_resolve"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: formats.color,
                blend: Some(ADDITIVE_HDR_BLEND),
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: Some(wgpu::DepthStencilState {
            format: formats.depth,
            depth_write_enabled: Some(false),
            depth_compare: Some(wgpu::CompareFunction::Always),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState {
            count: formats.samples,
            ..Default::default()
        },
        multiview_mask: None,
        cache: None,
    })
}
