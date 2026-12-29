//! Render targets, bind-group layouts, and GPU compute/render pipeline builders for
//! [`super::SpectralCausticsPass`].

use super::{CAUSTIC_MAP_FORMAT, CausticUniforms, composite_wgsl};
#[cfg(feature = "compute")]
use super::{GpuCausticPhoton, compute_wgsl, supports_spectral_caustics_compute};
use crate::color_hook::ColorHookBinding;
use crate::context::TargetFormats;
#[cfg(feature = "compute")]
use crate::context::uniform_entry;

#[cfg(feature = "compute")]
use wgpu::util::DeviceExt;

#[cfg(feature = "compute")]
#[derive(Debug)]
pub(super) struct CausticComputeResources {
    pub(super) trace_bgl: wgpu::BindGroupLayout,
    pub(super) trace_pipeline: wgpu::ComputePipeline,
    pub(super) temporal_bgl: wgpu::BindGroupLayout,
    pub(super) temporal_seed_pipeline: wgpu::RenderPipeline,
    pub(super) splat_pipeline: wgpu::RenderPipeline,
    pub(super) indirect_buf: wgpu::Buffer,
    pub(super) photon_buf: Option<(u32, wgpu::Buffer)>,
    pub(super) trace_bg: Option<wgpu::BindGroup>,
    pub(super) temporal_bgs: [Option<wgpu::BindGroup>; 2],
}

#[derive(Debug)]
pub(super) struct CausticMapTarget {
    pub(super) resolution: u32,
    #[expect(
        dead_code,
        reason = "texture handle must stay alive for the lifetime of its view"
    )]
    pub(super) texture: wgpu::Texture,
    pub(super) view: wgpu::TextureView,
}

impl CausticMapTarget {
    pub(super) fn new(device: &wgpu::Device, resolution: u32) -> Self {
        let res = resolution.max(1);
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("relic-spectral-caustic-map"),
            size: wgpu::Extent3d {
                width: res,
                height: res,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: CAUSTIC_MAP_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        Self {
            resolution: res,
            texture,
            view,
        }
    }
}

pub(super) fn create_render_bgl(
    device: &wgpu::Device,
    hook: Option<&ColorHookBinding>,
) -> wgpu::BindGroupLayout {
    let tex_float = |binding: u32| wgpu::BindGroupLayoutEntry {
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
        label: Some("relic-spectral-caustics-render-bgl"),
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
                            std::mem::size_of::<CausticUniforms>() as u64,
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
                tex_float(2),
                tex_float(3),
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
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
        "relic-caustics-composite-shader",
        &comp_src,
        hook.map(|h| h.shader(0)),
        None,
    );
    let fb_src = composite_wgsl::build_fallback_wgsl();
    let fb_shader = crate::shader_module::create(
        device,
        "relic-caustics-fallback-shader",
        &fb_src,
        hook.map(|h| h.shader(0)),
        None,
    );
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("relic-spectral-caustics-render-pl"),
        bind_group_layouts: &[Some(render_bgl)],
        immediate_size: 0,
    });
    let blend = Some(wgpu::BlendState {
        color: wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::One,
            dst_factor: wgpu::BlendFactor::SrcAlpha,
            operation: wgpu::BlendOperation::Add,
        },
        alpha: wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::Zero,
            dst_factor: wgpu::BlendFactor::One,
            operation: wgpu::BlendOperation::Add,
        },
    });
    let make = |label: &str, module: &wgpu::ShaderModule, fs_entry: &str| {
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(label),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module,
                entry_point: Some("vs_caustics_composite"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module,
                entry_point: Some(fs_entry),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: formats.color,
                    blend,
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
        })
    };

    (
        make(
            "relic-caustics-composite-pipeline",
            &comp_shader,
            "fs_caustics_composite",
        ),
        make(
            "relic-caustics-fallback-pipeline",
            &fb_shader,
            "fs_caustics_fallback",
        ),
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "binds uniform, depth copy, opaque color copy, caustic map, CSM shadow view, and samplers"
)]
pub(super) fn create_render_bind_group(
    device: &wgpu::Device,
    render_bgl: &wgpu::BindGroupLayout,
    hook: Option<&ColorHookBinding>,
    uniform_buf: &wgpu::Buffer,
    depth_view: &wgpu::TextureView,
    color_view: &wgpu::TextureView,
    map_view: &wgpu::TextureView,
    linear_sampler: &wgpu::Sampler,
    shadow_view: &wgpu::TextureView,
    shadow_sampler: &wgpu::Sampler,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("relic-spectral-caustics-render-bg"),
        layout: render_bgl,
        entries: &ColorHookBinding::with_entry(
            hook,
            &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(depth_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(color_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(map_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::Sampler(linear_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(shadow_view),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::Sampler(shadow_sampler),
                },
            ],
        ),
    })
}

#[cfg(feature = "compute")]
pub(super) fn build_temporal_bind_groups(
    device: &wgpu::Device,
    temporal_bgl: &wgpu::BindGroupLayout,
    uniform_buf: &wgpu::Buffer,
    maps: &[CausticMapTarget; 2],
    linear_sampler: &wgpu::Sampler,
) -> [Option<wgpu::BindGroup>; 2] {
    std::array::from_fn(|dst_idx| {
        let prev_view = &maps[1 - dst_idx].view;
        Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-spectral-caustics-temporal-bg"),
            layout: temporal_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(prev_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(linear_sampler),
                },
            ],
        }))
    })
}

#[cfg(feature = "compute")]
pub(super) fn build_compute_resources(device: &wgpu::Device) -> Option<CausticComputeResources> {
    if !supports_spectral_caustics_compute(device) {
        return None;
    }
    rune_wgsl_gpu::install();
    let trace_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("relic-caustics-trace-bgl"),
        entries: &[
            uniform_entry(0, wgpu::ShaderStages::COMPUTE),
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: wgpu::BufferSize::new(16),
                },
                count: None,
            },
        ],
    });
    let trace_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("relic-caustics-trace-pl"),
        bind_group_layouts: &[Some(&trace_bgl)],
        immediate_size: 0,
    });
    let trace_src = format!(
        "{}\n{}",
        compute_wgsl::CAUSTICS_HEADER_WGSL,
        compute_wgsl::CAUSTICS_TRACE_COMPUTE_WGSL
    );
    let trace_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("relic-caustics-trace-shader"),
        source: wgpu::ShaderSource::Wgsl(trace_src.into()),
    });
    let trace_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("relic-caustics-trace-pipeline"),
        layout: Some(&trace_pl),
        module: &trace_shader,
        entry_point: Some("cs_trace_caustic_photons"),
        compilation_options: Default::default(),
        cache: None,
    });

    let splat_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("relic-caustics-splat-pl"),
        bind_group_layouts: &[],
        immediate_size: 0,
    });
    let splat_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("relic-caustics-splat-shader"),
        source: wgpu::ShaderSource::Wgsl(CAUSTICS_SPLAT_WGSL.into()),
    });
    let splat_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("relic-caustics-splat-pipeline"),
        layout: Some(&splat_pl),
        vertex: wgpu::VertexState {
            module: &splat_shader,
            entry_point: Some("vs_caustic_splat"),
            compilation_options: Default::default(),
            buffers: &[Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<GpuCausticPhoton>() as u64,
                step_mode: wgpu::VertexStepMode::Instance,
                attributes: &[
                    wgpu::VertexAttribute {
                        format: wgpu::VertexFormat::Float32x4,
                        offset: 0,
                        shader_location: 0,
                    },
                    wgpu::VertexAttribute {
                        format: wgpu::VertexFormat::Float32x4,
                        offset: 16,
                        shader_location: 1,
                    },
                    wgpu::VertexAttribute {
                        format: wgpu::VertexFormat::Float32x4,
                        offset: 32,
                        shader_location: 2,
                    },
                ],
            })],
        },
        fragment: Some(wgpu::FragmentState {
            module: &splat_shader,
            entry_point: Some("fs_caustic_splat"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: CAUSTIC_MAP_FORMAT,
                blend: Some(wgpu::BlendState {
                    color: wgpu::BlendComponent {
                        src_factor: wgpu::BlendFactor::One,
                        dst_factor: wgpu::BlendFactor::One,
                        operation: wgpu::BlendOperation::Add,
                    },
                    alpha: wgpu::BlendComponent {
                        src_factor: wgpu::BlendFactor::One,
                        dst_factor: wgpu::BlendFactor::One,
                        operation: wgpu::BlendOperation::Add,
                    },
                }),
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            cull_mode: None,
            ..Default::default()
        },
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    });

    let temporal_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("relic-caustics-temporal-bgl"),
        entries: &[
            uniform_entry(0, wgpu::ShaderStages::FRAGMENT),
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
        ],
    });
    let temporal_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("relic-caustics-temporal-pl"),
        bind_group_layouts: &[Some(&temporal_bgl)],
        immediate_size: 0,
    });
    let temporal_src = format!(
        "{}\n{}",
        compute_wgsl::CAUSTICS_HEADER_WGSL,
        CAUSTICS_TEMPORAL_SEED_WGSL
    );
    let temporal_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("relic-caustics-temporal-shader"),
        source: wgpu::ShaderSource::Wgsl(temporal_src.into()),
    });
    let temporal_seed_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("relic-caustics-temporal-seed-pipeline"),
        layout: Some(&temporal_pl),
        vertex: wgpu::VertexState {
            module: &temporal_shader,
            entry_point: Some("vs_caustic_temporal_seed"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module: &temporal_shader,
            entry_point: Some("fs_caustic_temporal_seed"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: CAUSTIC_MAP_FORMAT,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            cull_mode: None,
            ..Default::default()
        },
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    });

    let indirect_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("relic-caustics-splat-indirect"),
        contents: bytemuck::bytes_of(&[3_u32, 0, 0, 0]),
        usage: wgpu::BufferUsages::INDIRECT
            | wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST,
    });

    Some(CausticComputeResources {
        trace_bgl,
        trace_pipeline,
        temporal_bgl,
        temporal_seed_pipeline,
        splat_pipeline,
        indirect_buf,
        photon_buf: None,
        trace_bg: None,
        temporal_bgs: [None, None],
    })
}

/// Fused TBDR fullscreen history-decay draw (`0.55 * prev`) executed at the start of
/// `relic-caustics-splat-pass` before additive `0.45 * new` photon splatting.
#[cfg(feature = "compute")]
pub(super) const CAUSTICS_TEMPORAL_SEED_WGSL: &str = r#"
@group(0) @binding(0) var<uniform> u: CausticUniforms;
@group(0) @binding(1) var prev_caustic_map: texture_2d<f32>;
@group(0) @binding(2) var lin_sampler: sampler;

struct TemporalFsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_caustic_temporal_seed(@builtin(vertex_index) vi: u32) -> TemporalFsOut {
    let x = f32((vi << 1u) & 2u);
    let y = f32(vi & 2u);
    var out: TemporalFsOut;
    out.pos = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    out.uv = vec2<f32>(x, y);
    return out;
}

@fragment
fn fs_caustic_temporal_seed(in: TemporalFsOut) -> @location(0) vec4<f32> {
    let prev_uv = in.uv + u.temporal_params.xy;
    let edge = min(min(prev_uv.x, 1.0 - prev_uv.x), min(prev_uv.y, 1.0 - prev_uv.y));
    if edge <= 0.0 {
        return vec4<f32>(0.0);
    }
    let prev_rgba = textureSampleLevel(prev_caustic_map, lin_sampler, prev_uv, 0.0);
    let border = smoothstep(0.0, 0.02, edge);
    return max(prev_rgba, vec4<f32>(0.0)) * (u.temporal_params.z * border);
}
"#;

/// Hardware-instanced oriented-capsule additive Gaussian photon splatting shaders
/// (`vs_caustic_splat` / `fs_caustic_splat`, 1 circumscribed triangle per compacted photon).
#[cfg(feature = "compute")]
pub(super) const CAUSTICS_SPLAT_WGSL: &str = r#"
struct PhotonIn {
    @location(0) uv_rg: vec4<f32>,
    @location(1) uv_b_rad: vec4<f32>,
    @location(2) gain_rgb: vec4<f32>,
};

struct SplatOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv_pos: vec2<f32>,
    @location(1) uv_rg: vec4<f32>,
    @location(2) uv_b_inv_r: vec4<f32>,
    @location(3) gain_rgba: vec4<f32>,
};

fn tri_corner(vi: u32) -> vec2<f32> {
    switch vi {
        case 0u: { return vec2<f32>(0.0, 2.0); }
        case 1u: { return vec2<f32>(-1.7320508, -1.0); }
        default: { return vec2<f32>( 1.7320508, -1.0); }
    }
}

@vertex
fn vs_caustic_splat(@builtin(vertex_index) vi: u32, p: PhotonIn) -> SplatOut {
    let rad_uv = p.uv_b_rad.z;
    let mask_bits = u32(p.gain_rgb.w + 0.5);
    let has_r = (mask_bits & 1u) != 0u && p.gain_rgb.x > 1e-5;
    let has_g = (mask_bits & 2u) != 0u && p.gain_rgb.y > 1e-5;
    let has_b = (mask_bits & 4u) != 0u && p.gain_rgb.z > 1e-5;

    var out: SplatOut;
    if (!has_r && !has_g && !has_b) || rad_uv <= 0.0 {
        out.clip_pos = vec4<f32>(4.0, 4.0, 0.0, 1.0);
        out.uv_pos = vec2<f32>(0.0);
        out.uv_rg = vec4<f32>(-4.0);
        out.uv_b_inv_r = vec4<f32>(-4.0, -4.0, 0.0, 0.0);
        out.gain_rgba = vec4<f32>(0.0);
        return out;
    }

    let anchor = select(select(p.uv_b_rad.xy, p.uv_rg.zw, has_g), p.uv_rg.xy, has_r);
    let ur = select(anchor, p.uv_rg.xy, has_r);
    let ug = select(anchor, p.uv_rg.zw, has_g);
    let ub = select(anchor, p.uv_b_rad.xy, has_b);

    let lo = min(ur, min(ug, ub));
    let hi = max(ur, max(ug, ub));
    if hi.x < -0.1 || lo.x > 1.1 || hi.y < -0.1 || lo.y > 1.1 {
        out.clip_pos = vec4<f32>(4.0, 4.0, 0.0, 1.0);
        out.uv_pos = vec2<f32>(0.0);
        out.uv_rg = vec4<f32>(-4.0);
        out.uv_b_inv_r = vec4<f32>(-4.0, -4.0, 0.0, 0.0);
        out.gain_rgba = vec4<f32>(0.0);
        return out;
    }

    let span = ub - ur;
    let span_len = length(span);
    let axis = select(vec2<f32>(1.0, 0.0), span / max(span_len, 1e-6), span_len > 1e-5);
    let perp = vec2<f32>(-axis.y, axis.x);
    let mid_rb = 0.5 * (ur + ub);
    let g_rel = ug - mid_rb;
    let half_along = max(0.5 * span_len, abs(dot(g_rel, axis))) + rad_uv;
    let half_perp = abs(dot(g_rel, perp)) + rad_uv;

    let q = tri_corner(vi);
    let uv = mid_rb + axis * (q.x * half_along) + perp * (q.y * half_perp);

    out.clip_pos = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
    out.uv_pos = uv;
    out.uv_rg = vec4<f32>(
        select(vec2<f32>(-8.0), ur, has_r),
        select(vec2<f32>(-8.0), ug, has_g),
    );
    out.uv_b_inv_r = vec4<f32>(
        select(vec2<f32>(-8.0), ub, has_b),
        1.0 / max(rad_uv, 1e-6),
        0.0,
    );
    out.gain_rgba = vec4<f32>(
        select(0.0, p.gain_rgb.x, has_r),
        select(0.0, p.gain_rgb.y, has_g),
        select(0.0, p.gain_rgb.z, has_b),
        max(p.uv_b_rad.w, 0.0),
    );
    return out;
}

fn eval_band_kernel(delta_scaled: vec2<f32>) -> f32 {
    let t = max(1.0 - dot(delta_scaled, delta_scaled), 0.0);
    return t * t * t;
}

@fragment
fn fs_caustic_splat(in: SplatOut) -> @location(0) vec4<f32> {
    let inv_r = in.uv_b_inv_r.z;
    let kr = eval_band_kernel((in.uv_pos - in.uv_rg.xy) * inv_r);
    let kg = eval_band_kernel((in.uv_pos - in.uv_rg.zw) * inv_r);
    let kb = eval_band_kernel((in.uv_pos - in.uv_b_inv_r.xy) * inv_r);
    let k_any = max(kr, max(kg, kb));
    return vec4<f32>(
        in.gain_rgba.r * kr,
        in.gain_rgba.g * kg,
        in.gain_rgba.b * kb,
        in.gain_rgba.a * k_any,
    );
}
"#;
