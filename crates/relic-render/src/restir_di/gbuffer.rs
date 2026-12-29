//! Ping-pong `1×` single-sample depth + material G-buffer attachments, `64 × 64` Spatiotemporal
//! Blue-Noise (`STBN`) texture, and instanced G-buffer stamp pipelines for [`super::RestirDiPass`].

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::context::{DEPTH_FORMAT, uniform_entry};
use crate::mesh::{GpuVertex, INSTANCE_ATTRS, InstanceData, VERTEX_ATTRS};
use crate::texture::DefaultTextures;

use super::gbuffer_wgsl::{RESTIR_GBUFFER_WGSL, build_depth_copy_wgsl};

pub(crate) const GBUF_NORM_ROUGH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgb10a2Unorm;
pub(crate) const GBUF_DIFF_AO_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
pub(crate) const GBUF_F0_METAL_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
pub(crate) const STBN_SIZE: u32 = 64;

/// Minimal camera uniform block for the `1×` instanced G-buffer stamp (`80` bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub(crate) struct GbufUniforms {
    pub view_proj: [[f32; 4]; 4],
    pub camera_pos: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<GbufUniforms>() == 80);
const _: () = assert!(std::mem::size_of::<GbufUniforms>().is_multiple_of(16));

/// One frame's `1×` single-sample depth and 12-byte/pixel PBR material G-buffer attachments.
#[derive(Debug)]
pub(crate) struct RestirGbufferSlot {
    pub depth_view: wgpu::TextureView,
    pub norm_rough_view: wgpu::TextureView,
    pub diff_ao_view: wgpu::TextureView,
    pub f0_metal_view: wgpu::TextureView,
}

impl RestirGbufferSlot {
    pub(crate) fn allocate(
        device: &wgpu::Device,
        width: u32,
        height: u32,
        label_idx: usize,
    ) -> Self {
        let size = wgpu::Extent3d {
            width: width.max(1),
            height: height.max(1),
            depth_or_array_layers: 1,
        };
        let usage = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING;
        let mk = |label: &str, format: wgpu::TextureFormat| -> wgpu::TextureView {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size,
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage,
                    view_formats: &[],
                })
                .create_view(&wgpu::TextureViewDescriptor::default())
        };
        Self {
            depth_view: mk(&format!("relic-restir-depth-{label_idx}"), DEPTH_FORMAT),
            norm_rough_view: mk(
                &format!("relic-restir-gbuf-norm-{label_idx}"),
                GBUF_NORM_ROUGH_FORMAT,
            ),
            diff_ao_view: mk(
                &format!("relic-restir-gbuf-diff-{label_idx}"),
                GBUF_DIFF_AO_FORMAT,
            ),
            f0_metal_view: mk(
                &format!("relic-restir-gbuf-f0-{label_idx}"),
                GBUF_F0_METAL_FORMAT,
            ),
        }
    }
}

/// Depth-copy and 4-permutation (`solid`/`cutout` × `cull_back`/`double_sided`) `1×` G-buffer
/// stamp pipelines sharing `DefaultTextures`'s canonical `@group(1)` material layout.
#[derive(Debug)]
pub struct RestirGbufferPipelines {
    pub(crate) depth_copy_bgl: wgpu::BindGroupLayout,
    pub(crate) depth_copy_pipeline: wgpu::RenderPipeline,
    pub(crate) depth_samples: u32,
    pub(crate) depth_source_cache: Option<(wgpu::TextureView, wgpu::BindGroup)>,
    pub(crate) gbuf_uniform_buf: wgpu::Buffer,
    pub(crate) gbuf_uniform_bg: wgpu::BindGroup,
    /// `[solid_back, solid_double, cutout_back, cutout_double]`.
    pub(crate) stamp_pipelines: [wgpu::RenderPipeline; 4],
}

impl RestirGbufferPipelines {
    pub(crate) fn new(device: &wgpu::Device, depth_samples: u32) -> Self {
        let (depth_copy_bgl, depth_copy_pipeline) =
            create_depth_copy_pipeline(device, depth_samples);
        let gbuf_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-restir-gbuf-bgl"),
            entries: &[uniform_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT)],
        });
        let gbuf_uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-restir-gbuf-uniforms"),
            contents: bytemuck::bytes_of(&GbufUniforms::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let gbuf_uniform_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-restir-gbuf-bg"),
            layout: &gbuf_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: gbuf_uniform_buf.as_entire_binding(),
            }],
        });

        let mat_bgl = DefaultTextures::create_bind_group_layout(device);
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-restir-gbuf-pl"),
            bind_group_layouts: &[Some(&gbuf_bgl), Some(&mat_bgl)],
            immediate_size: 0,
        });
        rune_wgsl_gpu::install();
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-restir-gbuf-shader"),
            source: wgpu::ShaderSource::Wgsl(RESTIR_GBUFFER_WGSL.into()),
        });

        let stamp_pipelines = [
            create_stamp_pipeline(device, &layout, &shader, false, false),
            create_stamp_pipeline(device, &layout, &shader, false, true),
            create_stamp_pipeline(device, &layout, &shader, true, false),
            create_stamp_pipeline(device, &layout, &shader, true, true),
        ];

        Self {
            depth_copy_bgl,
            depth_copy_pipeline,
            depth_samples,
            depth_source_cache: None,
            gbuf_uniform_buf,
            gbuf_uniform_bg,
            stamp_pipelines,
        }
    }

    pub(crate) fn ensure_depth_samples(&mut self, device: &wgpu::Device, samples: u32) {
        if self.depth_samples != samples {
            let (bgl, pipe) = create_depth_copy_pipeline(device, samples);
            self.depth_copy_bgl = bgl;
            self.depth_copy_pipeline = pipe;
            self.depth_samples = samples;
            self.depth_source_cache = None;
        }
    }

    /// Selects the `1×` G-buffer stamp pipeline for `(alpha_cutout, double_sided)`.
    #[inline]
    pub fn pipeline(&self, alpha_cutout: bool, double_sided: bool) -> &wgpu::RenderPipeline {
        let idx = (usize::from(alpha_cutout) << 1) | usize::from(double_sided);
        &self.stamp_pipelines[idx]
    }
}

fn create_depth_copy_pipeline(
    device: &wgpu::Device,
    samples: u32,
) -> (wgpu::BindGroupLayout, wgpu::RenderPipeline) {
    let multisampled = samples > 1;
    let wgsl = build_depth_copy_wgsl(multisampled);
    rune_wgsl_gpu::install();
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("relic-restir-depth-copy-shader"),
        source: wgpu::ShaderSource::Wgsl(wgsl.into()),
    });
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("relic-restir-depth-copy-bgl"),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Depth,
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled,
            },
            count: None,
        }],
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("relic-restir-depth-copy-pl"),
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("relic-restir-depth-copy-pipeline"),
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_restir_depth"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_restir_depth"),
            compilation_options: Default::default(),
            targets: &[],
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: Some(wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::Always),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    });
    (bgl, pipeline)
}

fn create_stamp_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    cutout: bool,
    double_sided: bool,
) -> wgpu::RenderPipeline {
    let entry_point = if cutout {
        "fs_restir_gbuf_cutout"
    } else {
        "fs_restir_gbuf_solid"
    };
    let targets = [
        Some(wgpu::ColorTargetState {
            format: GBUF_NORM_ROUGH_FORMAT,
            blend: None,
            write_mask: wgpu::ColorWrites::ALL,
        }),
        Some(wgpu::ColorTargetState {
            format: GBUF_DIFF_AO_FORMAT,
            blend: None,
            write_mask: wgpu::ColorWrites::ALL,
        }),
        Some(wgpu::ColorTargetState {
            format: GBUF_F0_METAL_FORMAT,
            blend: None,
            write_mask: wgpu::ColorWrites::ALL,
        }),
    ];
    let buffers = [
        Some(wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<GpuVertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &VERTEX_ATTRS,
        }),
        Some(wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<InstanceData>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &INSTANCE_ATTRS,
        }),
    ];
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("relic-restir-gbuf-stamp-pipeline"),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_restir_gbuf"),
            compilation_options: Default::default(),
            buffers: &buffers,
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some(entry_point),
            compilation_options: Default::default(),
            targets: &targets,
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            cull_mode: (!double_sided).then_some(wgpu::Face::Back),
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            // Hardware Early-Z rejects occluded overdraw against `depth_view[curr]`!
            // Tiny negative depth bias ensures `1x` rasterization matches `min`-resolved `4x` MSAA depth.
            depth_write_enabled: Some(false),
            depth_compare: Some(wgpu::CompareFunction::LessEqual),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState {
                constant: -4,
                slope_scale: -1.5,
                clamp: 0.0,
            },
        }),
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    })
}

/// Allocates the deterministic `64 × 64` 4-channel Spatiotemporal Blue-Noise (`Rgba8Unorm`) tile
/// on `device` without requiring a `wgpu::Queue` at pipeline warm-up time; call
/// [`upload_stbn_pixels`] once on first `prepare`.
pub(crate) fn allocate_stbn_texture(device: &wgpu::Device) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("relic-restir-stbn-64x64"),
        size: wgpu::Extent3d {
            width: STBN_SIZE,
            height: STBN_SIZE,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    (tex, view)
}

/// Uploads the deterministic `64 × 64` STBN pattern into `tex` once.
pub(crate) fn upload_stbn_pixels(queue: &wgpu::Queue, tex: &wgpu::Texture) {
    let mut pixels = vec![0_u8; (STBN_SIZE * STBN_SIZE * 4) as usize];
    for y in 0..STBN_SIZE {
        for x in 0..STBN_SIZE {
            let fx = x as f32 + 0.5;
            let fy = y as f32 + 0.5;
            let ign0 = (52.982_918 * (0.067_110_56 * fx + 0.005_837_15 * fy).fract()).fract();
            let ign1 = (52.982_918 * (0.005_837_15 * fx - 0.067_110_56 * fy + 4.0).fract()).fract();
            let bayer = bayer4(x & 3, y & 3);
            let r2_a = (bayer + 0.754_877_7 * fx + 0.569_840_3 * fy).fract();
            let r2_b = (bayer + 0.569_840_3 * fx + 0.754_877_7 * fy + 0.5).fract();

            let base = ((y * STBN_SIZE + x) * 4) as usize;
            pixels[base] = (ign0 * 255.0).clamp(0.0, 255.0) as u8;
            pixels[base + 1] = (ign1 * 255.0).clamp(0.0, 255.0) as u8;
            pixels[base + 2] = (r2_a * 255.0).clamp(0.0, 255.0) as u8;
            pixels[base + 3] = (r2_b * 255.0).clamp(0.0, 255.0) as u8;
        }
    }
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &pixels,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(STBN_SIZE * 4),
            rows_per_image: Some(STBN_SIZE),
        },
        wgpu::Extent3d {
            width: STBN_SIZE,
            height: STBN_SIZE,
            depth_or_array_layers: 1,
        },
    );
}

#[inline]
fn bayer4(x: u32, y: u32) -> f32 {
    const M: [[u8; 4]; 4] = [[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]];
    f32::from(M[(y & 3) as usize][(x & 3) as usize]) * (1.0 / 16.0)
}
