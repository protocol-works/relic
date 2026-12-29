//! Compute, radiance-accumulation, and fullscreen-composite GPU pipelines, storage buffers, and
//! pre-built ping-pong bind groups for [`super::RestirDiPass`] (`--features compute`).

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
use super::resolve_wgsl::{build_accum_wgsl, build_composite_wgsl};
use super::{
    GpuRestirBvhNode, GpuRestirLight, Reservoir, RestirUniforms, supports_restir_di_compute,
};

const RAD_HIST_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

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

fn filtering_sampler_entry(
    binding: u32,
    visibility: wgpu::ShaderStages,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        count: None,
    }
}

/// Final reservoir buffer resolved by Pass 4: `0 = hist[slot]`, `1 = work_a`, `2 = work_b`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FinalReservoirSource {
    HistorySlot = 0,
    WorkA = 1,
    WorkB = 2,
}

/// Screen-sized `1×` G-buffer, ping-pong `[Reservoir; N] + [PackedCellSurface; N]` history
/// buffers, spatial ping-pong buffers, `Rgba16Float` direct-lighting history views, and pre-built
/// bind groups.
#[derive(Debug)]
pub(crate) struct RestirScreenResources {
    pub size: (u32, u32),
    pub res_size: (u32, u32),
    pub full_res: bool,
    pub gbuf: RestirGbufferSlot,
    pub _work_a: wgpu::Buffer,
    pub _work_b: wgpu::Buffer,
    pub _hist: [wgpu::Buffer; 2],
    pub _rad_hist: [wgpu::Texture; 2],
    pub rad_hist_views: [wgpu::TextureView; 2],
    /// `[slot]` fused Pass 1 (Initial RIS + Visibility) + Pass 2 (Temporal Reuse) writing `hist[slot]`.
    pub initial_temporal_bgs: [wgpu::BindGroup; 2],
    /// `[slot]` Pass 3.0 reading `hist[slot] -> work_a`.
    pub spatial0_bgs: [wgpu::BindGroup; 2],
    /// `[slot]` Pass 3.1 reading `work_a + hist[slot] (cell surfaces) -> work_b`.
    pub spatial1_bgs: [wgpu::BindGroup; 2],
    /// `[slot][FinalReservoirSource as usize]` rendering into `rad_hist_views[slot]`.
    pub accum_bgs: [[wgpu::BindGroup; 3]; 2],
    /// `[slot]` additive fullscreen composite reading `rad_hist_views[slot]`.
    pub composite_bgs: [wgpu::BindGroup; 2],
}

/// Persistent GPU pipelines and scene buffers owned by [`super::RestirDiPass`] (`--features compute`).
#[derive(Debug)]
pub(crate) struct RestirGpuResources {
    pub gbuf_pipes: RestirGbufferPipelines,
    pub stbn_tex: wgpu::Texture,
    pub stbn_view: wgpu::TextureView,
    pub stbn_uploaded: bool,
    pub rad_sampler: wgpu::Sampler,
    pub uniform_buf: wgpu::Buffer,
    pub spatial1_uniform_buf: wgpu::Buffer,
    pub lights_buf: wgpu::Buffer,
    pub bvh_buf: wgpu::Buffer,
    pub initial_temporal_bgl: wgpu::BindGroupLayout,
    pub spatial_bgl: wgpu::BindGroupLayout,
    pub accum_bgl: wgpu::BindGroupLayout,
    pub composite_bgl: wgpu::BindGroupLayout,
    pub initial_temporal_pipeline: wgpu::ComputePipeline,
    pub spatial_pipeline: wgpu::ComputePipeline,
    pub accum_pipeline: wgpu::RenderPipeline,
    pub accum_cold_pipeline: wgpu::RenderPipeline,
    pub composite_pipeline: wgpu::RenderPipeline,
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
        let rad_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("relic-restir-rad-hist-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });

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

        let mut init_lights = vec![dummy_light(); MAX_RESTIR_DI_LIGHTS];
        if let Some(first) = init_lights.first_mut() {
            first.alias_prob = 1.0;
        }
        let lights_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-restir-lights"),
            contents: bytemuck::cast_slice(&init_lights),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        let init_bvh = vec![dummy_bvh_node(); MAX_RESTIR_BVH_NODES];
        let bvh_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-restir-bvh"),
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
        let accum_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-restir-accum-bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT),
                storage_entry(1, fs, true),
                storage_entry(2, fs, true),
                storage_entry(3, fs, true),
                depth_tex_entry(4, fs),
                float_tex_entry(5, fs),
                float_tex_entry(6, fs),
                float_tex_entry(7, fs),
                float_tex_entry(8, fs),
                float_tex_entry(9, fs),
                filtering_sampler_entry(10, fs),
            ],
        });

        let composite_entries = ColorHookBinding::with_layout_entry(
            hook,
            &[
                uniform_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT),
                float_tex_entry(1, fs),
                depth_tex_entry(2, fs),
            ],
        );
        let composite_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-restir-composite-bgl"),
            entries: &composite_entries,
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
        let accum_pipeline = create_accum_pipeline(device, &accum_bgl, false);
        let accum_cold_pipeline = create_accum_pipeline(device, &accum_bgl, true);
        let composite_pipeline = create_composite_pipeline(device, &composite_bgl, formats, hook);

        let _ = (
            std::mem::size_of::<GpuRestirLight>(),
            std::mem::size_of::<GpuRestirBvhNode>(),
        );

        Some(Self {
            gbuf_pipes,
            stbn_tex,
            stbn_view,
            stbn_uploaded: false,
            rad_sampler,
            uniform_buf,
            spatial1_uniform_buf,
            lights_buf,
            bvh_buf,
            initial_temporal_bgl,
            spatial_bgl,
            accum_bgl,
            composite_bgl,
            initial_temporal_pipeline,
            spatial_pipeline,
            accum_pipeline,
            accum_cold_pipeline,
            composite_pipeline,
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
        self.composite_pipeline =
            create_composite_pipeline(device, &self.composite_bgl, formats, hook);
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
        // Each reservoir buffer stores `[Reservoir; N]`, optional `[PackedCellSurface; N]`, and
        // `[PackedLightSample; 2*N]` (`4 * 16 B = 64 B/cell`).
        let full_slot_bytes = (res_bytes * 4).max(256);
        let mk_buf = |label: &str, bytes: u64| -> wgpu::Buffer {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let work_a = mk_buf("relic-restir-reservoirs-work-a", full_slot_bytes);
        let work_b = mk_buf("relic-restir-reservoirs-work-b", full_slot_bytes);
        let hist = [
            mk_buf("relic-restir-hist-0", full_slot_bytes),
            mk_buf("relic-restir-hist-1", full_slot_bytes),
        ];

        let mk_rad_tex = |label: &str| -> (wgpu::Texture, wgpu::TextureView) {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: size.0,
                    height: size.1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: RAD_HIST_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            (tex, view)
        };
        let (rad0, rad0_view) = mk_rad_tex("relic-restir-rad-hist-0");
        let (rad1, rad1_view) = mk_rad_tex("relic-restir-rad-hist-1");
        let rad_hist = [rad0, rad1];
        let rad_hist_views = [rad0_view, rad1_view];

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

        let accum_bgs = std::array::from_fn(|slot| {
            let prev = 1 - slot;
            let sources = [&hist[slot], &work_a, &work_b];
            std::array::from_fn(|src_idx| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("relic-restir-accum-bg"),
                    layout: &self.accum_bgl,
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
                            resource: sources[src_idx].as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: hist[slot].as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: wgpu::BindingResource::TextureView(&gbuf.depth_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: wgpu::BindingResource::TextureView(&gbuf.norm_rough_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 6,
                            resource: wgpu::BindingResource::TextureView(&gbuf.diff_ao_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 7,
                            resource: wgpu::BindingResource::TextureView(&gbuf.f0_metal_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 8,
                            resource: wgpu::BindingResource::TextureView(&self.stbn_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 9,
                            resource: wgpu::BindingResource::TextureView(&rad_hist_views[prev]),
                        },
                        wgpu::BindGroupEntry {
                            binding: 10,
                            resource: wgpu::BindingResource::Sampler(&self.rad_sampler),
                        },
                    ],
                })
            })
        });

        let composite_bgs = std::array::from_fn(|slot| {
            let entries = ColorHookBinding::with_entry(
                hook,
                &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&rad_hist_views[slot]),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(&gbuf.depth_view),
                    },
                ],
            );
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("relic-restir-composite-bg"),
                layout: &self.composite_bgl,
                entries: &entries,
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
            _rad_hist: rad_hist,
            rad_hist_views,
            initial_temporal_bgs,
            spatial0_bgs,
            spatial1_bgs,
            accum_bgs,
            composite_bgs,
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

fn create_accum_pipeline(
    device: &wgpu::Device,
    bgl: &wgpu::BindGroupLayout,
    cold: bool,
) -> wgpu::RenderPipeline {
    let wgsl = build_accum_wgsl(cold);
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("relic-restir-accum-shader"),
        source: wgpu::ShaderSource::Wgsl(wgsl.into()),
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("relic-restir-accum-pl"),
        bind_group_layouts: &[Some(bgl)],
        immediate_size: 0,
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("relic-restir-accum-pipeline"),
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_restir_accum"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_restir_accum"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: RAD_HIST_FORMAT,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    })
}

fn create_composite_pipeline(
    device: &wgpu::Device,
    bgl: &wgpu::BindGroupLayout,
    formats: TargetFormats,
    hook: Option<&ColorHookBinding>,
) -> wgpu::RenderPipeline {
    let wgsl = build_composite_wgsl();
    let shader = shader_module::create(
        device,
        "relic-restir-composite-shader",
        &wgsl,
        hook.map(|h| h.shader(0)),
        None,
    );
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("relic-restir-composite-pl"),
        bind_group_layouts: &[Some(bgl)],
        immediate_size: 0,
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("relic-restir-composite-pipeline"),
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_restir_composite"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_restir_composite"),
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
