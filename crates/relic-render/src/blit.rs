//! Composites an offscreen texture into any rectangle of another target ([`BlitPass`]).
//!
//! Typical use: render a 3D scene into an [`crate::OffscreenTarget`], then blit it into a
//! UI framework's swapchain pass at the widget's rectangle.

use std::collections::HashMap;

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::context::{color_target, uniform_entry};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BlitPlace {
    rect: [f32; 4],
    viewport: [f32; 2],
    encode_srgb: f32,
    _pad: f32,
}

const BLIT_WGSL: &str = r#"
struct Place {
    rect: vec4<f32>,
    viewport: vec2<f32>,
    encode_srgb: f32,
    pad: f32,
};

@group(0) @binding(0) var image: texture_2d<f32>;
@group(0) @binding(1) var image_sampler: sampler;
@group(0) @binding(2) var<uniform> place: Place;

struct Out {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs(@builtin(vertex_index) i: u32) -> Out {
    let corner = vec2<f32>(f32(i & 1u), f32(i >> 1u));
    let at = (place.rect.xy + corner * place.rect.zw) / place.viewport * 2.0 - 1.0;
    return Out(vec4<f32>(at.x, -at.y, 0.0, 1.0), corner);
}

fn to_srgb(v: f32) -> f32 {
    if v <= 0.0031308 { return v * 12.92; }
    return 1.055 * pow(v, 1.0 / 2.4) - 0.055;
}

@fragment
fn fs(in: Out) -> @location(0) vec4<f32> {
    let c = textureSample(image, image_sampler, in.uv);
    let enc = vec3<f32>(to_srgb(c.r), to_srgb(c.g), to_srgb(c.b));
    return vec4<f32>(select(c.rgb, enc, place.encode_srgb > 0.5), c.a);
}
"#;

/// A source texture bound for blitting (one per source; reuse it across frames).
#[derive(Debug)]
pub struct BlitSource {
    place_buf: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
}

/// Draws textured rectangles; pipelines are created lazily per destination format.
#[derive(Debug)]
pub struct BlitPass {
    shader: wgpu::ShaderModule,
    bgl: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    pipelines: HashMap<wgpu::TextureFormat, wgpu::RenderPipeline>,
}

impl BlitPass {
    /// Creates the shader, layout, and a linear sampler.
    pub fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-blit-shader"),
            source: wgpu::ShaderSource::Wgsl(BLIT_WGSL.into()),
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-blit-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                uniform_entry(2, wgpu::ShaderStages::VERTEX_FRAGMENT),
            ],
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("relic-blit-sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        Self {
            shader,
            bgl,
            sampler,
            pipelines: HashMap::new(),
        }
    }

    /// Ensures a pipeline exists for `format` (call before recording a pass).
    pub fn prepare(&mut self, device: &wgpu::Device, format: wgpu::TextureFormat) {
        if self.pipelines.contains_key(&format) {
            return;
        }
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-blit-pl"),
            bind_group_layouts: &[Some(&self.bgl)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("relic-blit-pipeline"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &self.shader,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &self.shader,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &color_target(format, Some(wgpu::BlendState::ALPHA_BLENDING)),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleStrip,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        self.pipelines.insert(format, pipeline);
    }

    /// Binds a source texture view.
    pub fn bind(&self, device: &wgpu::Device, source: &wgpu::TextureView) -> BlitSource {
        let place_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-blit-place"),
            contents: bytemuck::bytes_of(&BlitPlace::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-blit-bg"),
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(source),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: place_buf.as_entire_binding(),
                },
            ],
        });
        BlitSource {
            place_buf,
            bind_group,
        }
    }

    /// Draws `source` into `rect = [x, y, w, h]` (pixels, top-left origin) of a destination
    /// of `viewport = [w, h]` pixels and `format`. Set `encode_srgb` when the destination
    /// is a *non*-sRGB format that expects sRGB-encoded values.
    ///
    /// Returns `false` (drawing nothing) if [`Self::prepare`] was not called for `format`.
    #[allow(clippy::too_many_arguments)]
    pub fn draw(
        &self,
        queue: &wgpu::Queue,
        pass: &mut wgpu::RenderPass<'_>,
        source: &BlitSource,
        rect: [f32; 4],
        viewport: [f32; 2],
        format: wgpu::TextureFormat,
        encode_srgb: bool,
    ) -> bool {
        let Some(pipeline) = self.pipelines.get(&format) else {
            return false;
        };
        let place = BlitPlace {
            rect,
            viewport: [viewport[0].max(1.0), viewport[1].max(1.0)],
            encode_srgb: if encode_srgb { 1.0 } else { 0.0 },
            _pad: 0.0,
        };
        queue.write_buffer(&source.place_buf, 0, bytemuck::bytes_of(&place));
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &source.bind_group, &[]);
        pass.draw(0..4, 0..1);
        true
    }
}
