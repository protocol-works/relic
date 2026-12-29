//! GPU textures, pipelines, bind-group layouts, and debug-sphere mesh resources for
//! [`super::DynamicGiPass`].

use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use relic_core::{DYNAMIC_GI_IRRADIANCE_OCT_SIZE, DYNAMIC_GI_MOMENTS_OCT_SIZE, sphere_mesh};
use wgpu::util::DeviceExt;

use super::{DynamicGiUniforms, composite_wgsl};
#[cfg(feature = "compute")]
use super::{GpuGiProxy, compute_wgsl, supports_dynamic_gi_compute, trace_wgsl};
use crate::color_hook::ColorHookBinding;
use crate::context::TargetFormats;
#[cfg(feature = "compute")]
use crate::context::uniform_entry;

pub(super) const IRR_TILE_SIZE: u32 = DYNAMIC_GI_IRRADIANCE_OCT_SIZE + 2;
pub(super) const MOM_TILE_SIZE: u32 = DYNAMIC_GI_MOMENTS_OCT_SIZE + 2;
pub(super) const PROBE_ATLAS_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(super) struct DebugProbeVertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
}

#[derive(Debug)]
pub(super) struct DebugSphereMesh {
    pub vertex_buf: wgpu::Buffer,
    pub index_buf: wgpu::Buffer,
    pub index_count: u32,
    pub tri_count: u64,
}

impl DebugSphereMesh {
    pub(super) fn new(device: &wgpu::Device) -> Self {
        let mesh = sphere_mesh(1.0, 12, 16);
        let verts: Vec<DebugProbeVertex> = mesh
            .vertices
            .iter()
            .map(|v| DebugProbeVertex {
                pos: v.pos,
                normal: v.normal,
            })
            .collect();
        let vertex_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-ddgi-debug-sphere-vb"),
            contents: bytemuck::cast_slice(&verts),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let index_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-ddgi-debug-sphere-ib"),
            contents: bytemuck::cast_slice(&mesh.indices),
            usage: wgpu::BufferUsages::INDEX,
        });
        let index_count = mesh.indices.len() as u32;
        Self {
            vertex_buf,
            index_buf,
            index_count,
            tri_count: u64::from(index_count / 3),
        }
    }
}

#[derive(Debug)]
pub(super) struct ProbeAtlases {
    pub grid_dims: [u32; 3],
    pub probe_count: u32,
    pub probes_per_row: u32,
    pub state_size: [u32; 2],
    pub irr_size: [u32; 2],
    pub mom_size: [u32; 2],
    pub state_tex: [wgpu::Texture; 2],
    pub state_view: [wgpu::TextureView; 2],
    pub irr_tex: [wgpu::Texture; 2],
    pub irr_view: [wgpu::TextureView; 2],
    pub mom_tex: [wgpu::Texture; 2],
    pub mom_view: [wgpu::TextureView; 2],
    pub active_slot: usize,
    pub history_valid: bool,
    pub prev_grid_min: Vec3,
    pub prev_scene_id: u64,
    pub last_content_hash: u64,
    pub settle_frames_remaining: u8,
}

impl ProbeAtlases {
    pub(super) fn allocate(
        device: &wgpu::Device,
        dims: [u32; 3],
        scene_id: u64,
        storage: bool,
    ) -> Self {
        let probe_count = dims[0] * dims[1] * dims[2];
        let ppr = ((probe_count as f32).sqrt().ceil() as u32).max(1);
        let rows = probe_count.div_ceil(ppr).max(1);
        let state_size = [ppr, rows];
        let irr_size = [ppr * IRR_TILE_SIZE, rows * IRR_TILE_SIZE];
        let mom_size = [ppr * MOM_TILE_SIZE, rows * MOM_TILE_SIZE];

        let mut usage = wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_DST
            | wgpu::TextureUsages::COPY_SRC;
        if storage {
            usage |= wgpu::TextureUsages::STORAGE_BINDING;
        }
        let make_pair =
            |label: &str, size: [u32; 2]| -> ([wgpu::Texture; 2], [wgpu::TextureView; 2]) {
                let t0 = device.create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d {
                        width: size[0],
                        height: size[1],
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: PROBE_ATLAS_FORMAT,
                    usage,
                    view_formats: &[],
                });
                let t1 = device.create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d {
                        width: size[0],
                        height: size[1],
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: PROBE_ATLAS_FORMAT,
                    usage,
                    view_formats: &[],
                });
                let v0 = t0.create_view(&wgpu::TextureViewDescriptor::default());
                let v1 = t1.create_view(&wgpu::TextureViewDescriptor::default());
                ([t0, t1], [v0, v1])
            };
        let (state_tex, state_view) = make_pair("relic-ddgi-probe-state", state_size);
        let (irr_tex, irr_view) = make_pair("relic-ddgi-irradiance-atlas", irr_size);
        let (mom_tex, mom_view) = make_pair("relic-ddgi-moments-atlas", mom_size);

        Self {
            grid_dims: dims,
            probe_count,
            probes_per_row: ppr,
            state_size,
            irr_size,
            mom_size,
            state_tex,
            state_view,
            irr_tex,
            irr_view,
            mom_tex,
            mom_view,
            active_slot: 0,
            history_valid: false,
            prev_grid_min: Vec3::ZERO,
            prev_scene_id: scene_id,
            last_content_hash: 0,
            settle_frames_remaining: 0,
        }
    }
}

pub(super) fn compute_gi_content_hash(
    cfg: &relic_core::DynamicGiConfig,
    grid_min: Vec3,
    time_step: u32,
    proxies: &[super::GpuGiProxy],
    lighting: &super::proxy::ExtractedGiLighting,
) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mix_u32 = |h: &mut u64, v: u32| {
        for b in v.to_le_bytes() {
            *h ^= u64::from(b);
            *h = h.wrapping_mul(0x0100_0000_01b3);
        }
    };
    mix_u32(&mut h, time_step);
    mix_u32(&mut h, grid_min.x.to_bits());
    mix_u32(&mut h, grid_min.y.to_bits());
    mix_u32(&mut h, grid_min.z.to_bits());
    for &d in &cfg.grid_dims {
        mix_u32(&mut h, d);
    }
    for &s in &cfg.probe_spacing {
        mix_u32(&mut h, s.to_bits());
    }
    mix_u32(&mut h, cfg.rays_per_probe);
    mix_u32(&mut h, cfg.max_ray_distance.to_bits());
    mix_u32(&mut h, cfg.bounce_intensity.to_bits());
    mix_u32(&mut h, cfg.sky_intensity.to_bits());
    for c in lighting.sky_up {
        mix_u32(&mut h, c.to_bits());
    }
    for c in lighting.sky_ground {
        mix_u32(&mut h, c.to_bits());
    }
    mix_u32(&mut h, lighting.light_count);
    let light_bytes: &[u8] =
        bytemuck::cast_slice(&lighting.lights[..lighting.light_count as usize]);
    for chunk in light_bytes.chunks(4) {
        let mut arr = [0_u8; 4];
        arr[..chunk.len()].copy_from_slice(chunk);
        mix_u32(&mut h, u32::from_le_bytes(arr));
    }
    let proxy_bytes: &[u8] = bytemuck::cast_slice(proxies);
    for chunk in proxy_bytes.chunks(16) {
        let mut arr = [0_u8; 4];
        arr.copy_from_slice(&chunk[..4]);
        let a = u32::from_le_bytes(arr);
        arr.copy_from_slice(&chunk[chunk.len() - 4..]);
        let b = u32::from_le_bytes(arr);
        mix_u32(&mut h, a ^ b.rotate_left(13));
    }
    h
}

#[derive(Debug)]
pub(super) struct ScreenRadianceTargets {
    pub size: (u32, u32),
    pub raw_view: wgpu::TextureView,
    pub hist_view: [wgpu::TextureView; 2],
    pub gbuf_view: [wgpu::TextureView; 2],
    pub hist_slot: usize,
    pub hist_valid: bool,
    pub prev_view_proj: glam::Mat4,
}

impl ScreenRadianceTargets {
    pub(super) fn allocate(device: &wgpu::Device, size: (u32, u32)) -> Self {
        let mk = |label: &str| {
            let t = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: size.0,
                    height: size.1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: PROBE_ATLAS_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            t.create_view(&wgpu::TextureViewDescriptor::default())
        };
        Self {
            size,
            raw_view: mk("relic-ddgi-ss-raw"),
            hist_view: [mk("relic-ddgi-ss-hist0"), mk("relic-ddgi-ss-hist1")],
            gbuf_view: [mk("relic-ddgi-ss-gbuf0"), mk("relic-ddgi-ss-gbuf1")],
            hist_slot: 0,
            hist_valid: false,
            prev_view_proj: glam::Mat4::IDENTITY,
        }
    }
}

#[cfg(feature = "compute")]
pub(super) type ComputeBindGroupQuad = (
    [wgpu::BindGroup; 2],
    [wgpu::BindGroup; 2],
    [wgpu::BindGroup; 2],
    [wgpu::BindGroup; 2],
);

#[cfg(feature = "compute")]
#[derive(Debug)]
pub(super) struct ComputeResources {
    pub relocate_bgl: wgpu::BindGroupLayout,
    pub relocate_pipeline: wgpu::ComputePipeline,
    pub trace_bgl: wgpu::BindGroupLayout,
    pub trace_pipeline: wgpu::ComputePipeline,
    pub update_bgl: wgpu::BindGroupLayout,
    pub update_irr_pipeline: wgpu::ComputePipeline,
    pub update_mom_pipeline: wgpu::ComputePipeline,
    pub proxy_buf: wgpu::Buffer,
    pub proxy_capacity: usize,
    pub ray_buf: Option<(u32, wgpu::Buffer)>,
    pub gdf: super::gdf::GdfVolume,
    pub bind_groups: Option<ComputeBindGroupQuad>,
}

pub(super) fn create_gather_bgl(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    let tex_2d = |binding: u32| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    };
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("relic-ddgi-gather-bgl"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: wgpu::BufferSize::new(
                        std::mem::size_of::<DynamicGiUniforms>() as u64,
                    ),
                },
                count: None,
            },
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
            tex_2d(2),
            tex_2d(3),
            tex_2d(4),
            wgpu::BindGroupLayoutEntry {
                binding: 5,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
            tex_2d(6),
            wgpu::BindGroupLayoutEntry {
                binding: 7,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D3,
                    multisampled: false,
                },
                count: None,
            },
        ],
    })
}

pub(super) fn create_filter_bgl(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    let tex_2d = |binding: u32| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    };
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("relic-ddgi-filter-bgl"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: wgpu::BufferSize::new(
                        std::mem::size_of::<DynamicGiUniforms>() as u64,
                    ),
                },
                count: None,
            },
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
            tex_2d(2),
            tex_2d(3),
            tex_2d(4),
            tex_2d(5),
            wgpu::BindGroupLayoutEntry {
                binding: 6,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
        ],
    })
}

pub(super) fn create_ss_pipelines(
    device: &wgpu::Device,
    gather_bgl: &wgpu::BindGroupLayout,
    filter_bgl: &wgpu::BindGroupLayout,
) -> (wgpu::RenderPipeline, wgpu::RenderPipeline) {
    let g_src = composite_wgsl::build_gather_wgsl();
    let g_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("relic-ddgi-gather-shader"),
        source: wgpu::ShaderSource::Wgsl(g_src.into()),
    });
    let g_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("relic-ddgi-gather-pl"),
        bind_group_layouts: &[Some(gather_bgl)],
        immediate_size: 0,
    });
    let gather_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("relic-ddgi-gather-pipe"),
        layout: Some(&g_pl),
        vertex: wgpu::VertexState {
            module: &g_mod,
            entry_point: Some("vs_ddgi_gather"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module: &g_mod,
            entry_point: Some("fs_ddgi_gather"),
            compilation_options: Default::default(),
            targets: &[
                Some(wgpu::ColorTargetState {
                    format: PROBE_ATLAS_FORMAT,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                }),
                Some(wgpu::ColorTargetState {
                    format: PROBE_ATLAS_FORMAT,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                }),
            ],
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    });

    let f_src = composite_wgsl::build_filter_wgsl();
    let f_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("relic-ddgi-filter-shader"),
        source: wgpu::ShaderSource::Wgsl(f_src.into()),
    });
    let f_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("relic-ddgi-filter-pl"),
        bind_group_layouts: &[Some(filter_bgl)],
        immediate_size: 0,
    });
    let filter_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("relic-ddgi-filter-pipe"),
        layout: Some(&f_pl),
        vertex: wgpu::VertexState {
            module: &f_mod,
            entry_point: Some("vs_ddgi_filter"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module: &f_mod,
            entry_point: Some("fs_ddgi_filter"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: PROBE_ATLAS_FORMAT,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    });
    (gather_pipe, filter_pipe)
}

pub(super) fn create_render_bgl(
    device: &wgpu::Device,
    hook: Option<&ColorHookBinding>,
) -> wgpu::BindGroupLayout {
    let tex_float = |binding: u32, visibility: wgpu::ShaderStages| wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    };
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("relic-ddgi-render-bgl"),
        entries: &ColorHookBinding::with_layout_entry(
            hook,
            &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(
                            std::mem::size_of::<DynamicGiUniforms>() as u64,
                        ),
                    },
                    count: None,
                },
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
                tex_float(2, wgpu::ShaderStages::FRAGMENT),
                tex_float(3, wgpu::ShaderStages::VERTEX_FRAGMENT),
                tex_float(4, wgpu::ShaderStages::FRAGMENT),
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                tex_float(6, wgpu::ShaderStages::VERTEX_FRAGMENT),
                tex_float(7, wgpu::ShaderStages::FRAGMENT),
                tex_float(8, wgpu::ShaderStages::FRAGMENT),
            ],
        ),
    })
}

pub(super) fn create_render_pipelines(
    device: &wgpu::Device,
    render_bgl: &wgpu::BindGroupLayout,
    formats: TargetFormats,
    hook: Option<&ColorHookBinding>,
) -> (wgpu::RenderPipeline, wgpu::RenderPipeline) {
    let comp_src = composite_wgsl::build_composite_wgsl();
    let comp_shader = crate::shader_module::create(
        device,
        "relic-ddgi-composite-shader",
        &comp_src,
        hook.map(|h| h.shader(0)),
        None,
    );
    let dbg_src = composite_wgsl::build_debug_probe_wgsl();
    let dbg_shader = crate::shader_module::create(
        device,
        "relic-ddgi-debug-probe-shader",
        &dbg_src,
        hook.map(|h| h.shader(0)),
        None,
    );
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("relic-ddgi-render-pl"),
        bind_group_layouts: &[Some(render_bgl)],
        immediate_size: 0,
    });

    let composite_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("relic-ddgi-composite-pipeline"),
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module: &comp_shader,
            entry_point: Some("vs_ddgi_composite"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module: &comp_shader,
            entry_point: Some("fs_ddgi_composite"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: formats.color,
                blend: Some(wgpu::BlendState {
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
                }),
                write_mask: wgpu::ColorWrites::COLOR,
            })],
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            cull_mode: None,
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: formats.depth,
            depth_write_enabled: Some(false),
            depth_compare: Some(wgpu::CompareFunction::Always),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState {
            count: formats.samples.max(1),
            mask: !0,
            alpha_to_coverage_enabled: false,
        },
        multiview_mask: None,
        cache: None,
    });

    let debug_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("relic-ddgi-debug-probe-pipeline"),
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module: &dbg_shader,
            entry_point: Some("vs_ddgi_debug_probe"),
            compilation_options: Default::default(),
            buffers: &[Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<DebugProbeVertex>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &[
                    wgpu::VertexAttribute {
                        format: wgpu::VertexFormat::Float32x3,
                        offset: 0,
                        shader_location: 0,
                    },
                    wgpu::VertexAttribute {
                        format: wgpu::VertexFormat::Float32x3,
                        offset: 12,
                        shader_location: 1,
                    },
                ],
            })],
        },
        fragment: Some(wgpu::FragmentState {
            module: &dbg_shader,
            entry_point: Some("fs_ddgi_debug_probe"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: formats.color,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: Some(wgpu::Face::Back),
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
            count: formats.samples.max(1),
            mask: !0,
            alpha_to_coverage_enabled: false,
        },
        multiview_mask: None,
        cache: None,
    });

    (composite_pipeline, debug_pipeline)
}

/// Allocates a `1 × 1 × 1` `Rgba16Float` far-distance dummy GDF texture (`d = 100.0`) used when
/// compute shaders are disabled or unavailable so `dfao` evaluates cleanly to `1.0`.
pub(super) fn create_dummy_gdf_view(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
) -> wgpu::TextureView {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("relic-ddgi-gdf-dummy"),
        size: wgpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D3,
        format: PROBE_ATLAS_FORMAT,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let far_f16: [u16; 4] = [
        crate::ibl::f32_to_f16_clamped(100.0),
        0,
        crate::ibl::f32_to_f16_clamped(1.0),
        0,
    ];
    queue.write_texture(
        tex.as_image_copy(),
        bytemuck::cast_slice(&far_f16),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(8),
            rows_per_image: Some(1),
        },
        wgpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
    );
    tex.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D3),
        ..Default::default()
    })
}

#[cfg(feature = "compute")]
pub(super) fn build_compute_resources(device: &wgpu::Device) -> Option<ComputeResources> {
    if !supports_dynamic_gi_compute(device) {
        return None;
    }
    let storage_buf = |binding: u32, read_only: bool| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };
    let sampled_tex = |binding: u32| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    };
    let storage_tex = |binding: u32| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format: PROBE_ATLAS_FORMAT,
            view_dimension: wgpu::TextureViewDimension::D2,
        },
        count: None,
    };

    let relocate_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("relic-ddgi-relocate-bgl"),
        entries: &[
            uniform_entry(0, wgpu::ShaderStages::COMPUTE),
            storage_buf(1, true),
            storage_tex(2),
        ],
    });
    let relocate_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("relic-ddgi-relocate-pl"),
        bind_group_layouts: &[Some(&relocate_bgl)],
        immediate_size: 0,
    });
    let relocate_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("relic-ddgi-relocate-shader"),
        source: wgpu::ShaderSource::Wgsl(trace_wgsl::build_relocate_wgsl().into()),
    });
    let relocate_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("relic-ddgi-relocate-pipeline"),
        layout: Some(&relocate_pl),
        module: &relocate_shader,
        entry_point: Some("cs_ddgi_classify_relocate"),
        compilation_options: Default::default(),
        cache: None,
    });

    let trace_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("relic-ddgi-trace-bgl"),
        entries: &[
            uniform_entry(0, wgpu::ShaderStages::COMPUTE),
            storage_buf(1, true),
            storage_buf(2, false),
            sampled_tex(3),
            sampled_tex(4),
            wgpu::BindGroupLayoutEntry {
                binding: 5,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
            sampled_tex(6),
            sampled_tex(7),
            wgpu::BindGroupLayoutEntry {
                binding: 8,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D3,
                    multisampled: false,
                },
                count: None,
            },
            storage_buf(9, true),
            storage_buf(10, true),
            storage_buf(11, true),
        ],
    });
    let trace_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("relic-ddgi-trace-pl"),
        bind_group_layouts: &[Some(&trace_bgl)],
        immediate_size: 0,
    });
    let trace_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("relic-ddgi-trace-shader"),
        source: wgpu::ShaderSource::Wgsl(trace_wgsl::build_trace_wgsl().into()),
    });
    let trace_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("relic-ddgi-trace-pipeline"),
        layout: Some(&trace_pl),
        module: &trace_shader,
        entry_point: Some("cs_ddgi_trace"),
        compilation_options: Default::default(),
        cache: None,
    });

    let update_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("relic-ddgi-update-bgl"),
        entries: &[
            uniform_entry(0, wgpu::ShaderStages::COMPUTE),
            storage_buf(1, true),
            sampled_tex(2),
            sampled_tex(3),
            wgpu::BindGroupLayoutEntry {
                binding: 4,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
            storage_tex(5),
            storage_tex(6),
            sampled_tex(7),
        ],
    });
    let update_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("relic-ddgi-update-pl"),
        bind_group_layouts: &[Some(&update_bgl)],
        immediate_size: 0,
    });
    let update_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("relic-ddgi-update-shader"),
        source: wgpu::ShaderSource::Wgsl(compute_wgsl::build_update_wgsl().into()),
    });
    let update_irr_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("relic-ddgi-update-irr-pipeline"),
        layout: Some(&update_pl),
        module: &update_shader,
        entry_point: Some("cs_ddgi_update_irradiance"),
        compilation_options: Default::default(),
        cache: None,
    });
    let update_mom_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("relic-ddgi-update-mom-pipeline"),
        layout: Some(&update_pl),
        module: &update_shader,
        entry_point: Some("cs_ddgi_update_moments"),
        compilation_options: Default::default(),
        cache: None,
    });

    let initial_cap = 64_usize;
    let proxy_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("relic-ddgi-proxy-buf"),
        size: (initial_cap * std::mem::size_of::<GpuGiProxy>()) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let gdf = super::gdf::GdfVolume::new(device, initial_cap);
    Some(ComputeResources {
        relocate_bgl,
        relocate_pipeline,
        trace_bgl,
        trace_pipeline,
        update_bgl,
        update_irr_pipeline,
        update_mom_pipeline,
        proxy_buf,
        proxy_capacity: initial_cap,
        ray_buf: None,
        gdf,
        bind_groups: None,
    })
}
