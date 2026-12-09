//! GPU mip-chain generation and [`relic_core::Texture2D`] upload ([`MipGenerator`]).

use std::sync::OnceLock;

use relic_core::{Texture2D, TextureFilter, full_mip_level_count};

use super::{GpuTexture2D, GpuTextureDesc};
use crate::context::color_target;

/// Fullscreen-triangle downsample: four bilinear taps around each destination texel, which is an
/// exact `2 × 2` box filter when the source is twice the destination size and still covers the
/// wider footprint of odd-sized sources.
const MIPGEN_WGSL: &str = r#"
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var src_sampler: sampler;

struct Out {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs(@builtin(vertex_index) i: u32) -> Out {
    let uv = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return Out(vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0), uv);
}

@fragment
fn fs(in: Out) -> @location(0) vec4<f32> {
    let o = 0.5 / vec2<f32>(textureDimensions(src));
    return 0.25 * (
        textureSample(src, src_sampler, in.uv + vec2<f32>(-o.x, -o.y))
        + textureSample(src, src_sampler, in.uv + vec2<f32>(o.x, -o.y))
        + textureSample(src, src_sampler, in.uv + vec2<f32>(-o.x, o.y))
        + textureSample(src, src_sampler, in.uv + vec2<f32>(o.x, o.y))
    );
}
"#;

#[derive(Debug)]
struct Shared {
    shader: wgpu::ShaderModule,
    layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
}

/// Fills the mip chain of [`GpuTexture2D`]s by rendering each level from the one above it.
///
/// Uses render passes only (no compute shaders or storage textures), so it runs under
/// [`wgpu::Features::empty()`] on every backend. Rendering into an `Rgba8UnormSrgb` level decodes
/// and re-encodes through the hardware, so color is averaged in linear light.
///
/// Creating a generator is free: its shader, layout, and one pipeline per texture format are
/// compiled on first use. A generator belongs to the [`wgpu::Device`] it is first used with.
#[derive(Debug, Default)]
pub struct MipGenerator {
    shared: OnceLock<Shared>,
    linear_pipeline: OnceLock<wgpu::RenderPipeline>,
    srgb_pipeline: OnceLock<wgpu::RenderPipeline>,
}

impl MipGenerator {
    /// Creates an empty generator that allocates nothing until first used.
    #[inline]
    pub const fn new() -> Self {
        Self {
            shared: OnceLock::new(),
            linear_pipeline: OnceLock::new(),
            srgb_pipeline: OnceLock::new(),
        }
    }

    fn shared(&self, device: &wgpu::Device) -> &Shared {
        self.shared.get_or_init(|| Shared {
            shader: device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("relic-mipgen-shader"),
                source: wgpu::ShaderSource::Wgsl(MIPGEN_WGSL.into()),
            }),
            layout: device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("relic-mipgen-bgl"),
                entries: &[
                    super::sampled_texture_entry(0),
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                ],
            }),
            sampler: device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("relic-mipgen-sampler"),
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                ..Default::default()
            }),
        })
    }

    fn pipeline(
        &self,
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
    ) -> &wgpu::RenderPipeline {
        let slot = if format.is_srgb() {
            &self.srgb_pipeline
        } else {
            &self.linear_pipeline
        };
        slot.get_or_init(|| {
            let shared = self.shared(device);
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("relic-mipgen-pl"),
                bind_group_layouts: &[Some(&shared.layout)],
                immediate_size: 0,
            });
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("relic-mipgen-pipeline"),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &shared.shader,
                    entry_point: Some("vs"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shared.shader,
                    entry_point: Some("fs"),
                    compilation_options: Default::default(),
                    targets: &color_target(format, None),
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            })
        })
    }

    /// Regenerates mip levels `first_level..` of `texture` from the level above each, submitting
    /// one command buffer. `first_level` is clamped to `>= 1`; nothing happens when the texture
    /// has no such level.
    ///
    /// Writes queued with [`GpuTexture2D::update_rgba8`] or [`GpuTexture2D::write_mip_level`]
    /// before this call are applied first.
    pub fn generate_from(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        texture: &GpuTexture2D,
        first_level: u32,
    ) {
        let first_level = first_level.max(1);
        // Compressed textures are not render targets; their levels come from the source file.
        if first_level >= texture.mip_level_count() || texture.compressed_format().is_some() {
            return;
        }
        let pipeline = self.pipeline(device, texture.format());
        let shared = self.shared(device);
        let level_view = |level: u32| {
            texture.texture().create_view(&wgpu::TextureViewDescriptor {
                label: Some("relic-mipgen-level"),
                base_mip_level: level,
                mip_level_count: Some(1),
                ..Default::default()
            })
        };
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("relic-mipgen-encoder"),
        });
        let mut src = level_view(first_level - 1);
        for level in first_level..texture.mip_level_count() {
            let dst = level_view(level);
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("relic-mipgen-bg"),
                layout: &shared.layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&src),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&shared.sampler),
                    },
                ],
            });
            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("relic-mipgen-pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &dst,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, &bind_group, &[]);
                pass.draw(0..3, 0..1);
            }
            src = dst;
        }
        queue.submit([encoder.finish()]);
    }

    /// Regenerates every mip level above the base level of `texture` (see [`Self::generate_from`]).
    #[inline]
    pub fn generate(&self, device: &wgpu::Device, queue: &wgpu::Queue, texture: &GpuTexture2D) {
        self.generate_from(device, queue, texture, 1);
    }

    /// Uploads a CPU [`Texture2D`] with its sampling settings and mip chain.
    ///
    /// [`TextureFilter::Linear`] textures get the levels stored in `texture` (see
    /// [`Texture2D::with_mip_levels`]); when it stores none and
    /// [`Texture2D::generate_mipmaps`] is set, the full chain is generated on the GPU.
    /// [`TextureFilter::Nearest`] textures and `1 × 1` textures keep a single level.
    ///
    /// A texture carrying block-compressed levels ([`Texture2D::compressed`]) is uploaded
    /// compressed when the device supports the format, the image size is a multiple of the block
    /// size, and the compressed chain has at least as many levels as the RGBA8 path would
    /// produce. Otherwise its RGBA8 pixels are uploaded, so the result looks the same either way.
    pub fn upload(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        label: &str,
        texture: &Texture2D,
    ) -> GpuTexture2D {
        let (width, height) = (texture.width(), texture.height());
        let stored = texture.mip_level_count();
        let mip_level_count = if texture.filter() != TextureFilter::Linear {
            1
        } else if stored > 1 {
            stored
        } else if texture.generate_mipmaps() {
            full_mip_level_count(width, height)
        } else {
            1
        };
        let desc = GpuTextureDesc::new(width, height, texture.srgb())
            .with_label(label)
            .with_wrap(texture.wrap().into())
            .with_filter(texture.filter().into())
            .with_mip_level_count(mip_level_count)
            .with_anisotropy(texture.anisotropy());
        if let Some(compressed) = texture.compressed()
            && compressed.level_count() >= mip_level_count
            && let Some(gpu) = GpuTexture2D::from_compressed(device, queue, desc, compressed)
        {
            return gpu;
        }
        let gpu = GpuTexture2D::new(device, queue, desc, texture.rgba());
        if stored > 1 {
            for level in 1..gpu.mip_level_count() {
                if let Some(bytes) = texture.mip_level(level) {
                    gpu.write_mip_level(queue, level, bytes);
                }
            }
        } else {
            self.generate(device, queue, &gpu);
        }
        gpu
    }
}

#[cfg(test)]
mod tests {
    use relic_core::TextureWrap;

    use super::*;
    use crate::{BlitPass, GpuContext, OffscreenTarget, TargetFormats};

    /// Reads back the texels of one mip level by blitting it 1:1 into a same-format target.
    fn read_level(gpu: &GpuContext, texture: &GpuTexture2D, level: u32) -> Vec<u8> {
        let (w, h) = texture.mip_size(level);
        let formats = TargetFormats {
            color: texture.format(),
            samples: 1,
            ..TargetFormats::default()
        };
        let target = OffscreenTarget::new(&gpu.device, w, h, formats);
        let view = texture.texture().create_view(&wgpu::TextureViewDescriptor {
            base_mip_level: level,
            mip_level_count: Some(1),
            ..Default::default()
        });
        let mut blit = BlitPass::new(&gpu.device);
        blit.prepare(&gpu.device, formats.color);
        let source = blit.bind(&gpu.device, &view);
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("mipgen-test-readback"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target.resolve_view(),
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            assert!(blit.draw(
                &gpu.queue,
                &mut pass,
                &source,
                [0.0, 0.0, w as f32, h as f32],
                [w as f32, h as f32],
                formats.color,
                false,
            ));
        }
        gpu.queue.submit([encoder.finish()]);
        target.read_rgba(&gpu.device, &gpu.queue).expect("readback")
    }

    fn max_abs_diff(a: &[u8], b: &[u8]) -> u8 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b)
            .map(|(x, y)| x.abs_diff(*y))
            .max()
            .unwrap_or(0)
    }

    #[test]
    fn generated_mips_match_the_cpu_box_filter_for_srgb_and_linear_textures() {
        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let mips = MipGenerator::new();
        for texture in [
            Texture2D::uv_grid(32, 4, 2, 0xffd296, 0x231a16),
            Texture2D::checkerboard(16, 8, 0xffffff, 0x000000),
            Texture2D::normal_wave(32, 2.0, 0.8),
            Texture2D::roughness_checker(16, 8, 0.0, 1.0),
        ] {
            let reference = texture.clone().with_cpu_mipmaps();
            let uploaded = mips.upload(&gpu.device, &gpu.queue, "mipgen-test", &texture);
            assert_eq!(uploaded.mip_level_count(), reference.mip_level_count());
            for level in 0..uploaded.mip_level_count() {
                let expected = reference.mip_level(level).expect("reference level");
                let actual = read_level(&gpu, &uploaded, level);
                assert!(
                    max_abs_diff(&actual, expected) <= 3,
                    "level {level} of a {}x{} srgb={} texture differs from the CPU box filter",
                    texture.width(),
                    texture.height(),
                    texture.srgb(),
                );
            }
        }

        // A black-and-white sRGB checker averages to linear 0.5 (sRGB 188), not to byte 128.
        let checker = Texture2D::checkerboard(16, 8, 0xffffff, 0x000000);
        let uploaded = mips.upload(&gpu.device, &gpu.queue, "mipgen-test", &checker);
        let top = read_level(&gpu, &uploaded, uploaded.mip_level_count() - 1);
        assert!(
            top[0].abs_diff(188) <= 3,
            "linear-light average, got {top:?}"
        );
    }

    #[test]
    fn odd_sized_textures_generate_a_full_chain_down_to_one_texel() {
        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let texture = Texture2D::from_linear_rgba8(20, 12, [90_u8, 90, 90, 255].repeat(20 * 12));
        let uploaded = MipGenerator::new().upload(&gpu.device, &gpu.queue, "mipgen-odd", &texture);
        assert_eq!(uploaded.mip_level_count(), 5);
        assert_eq!(uploaded.mip_size(2), (5, 3));
        for level in 0..5 {
            let texels = read_level(&gpu, &uploaded, level);
            assert!(
                texels
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .all(|px| px[0].abs_diff(90) <= 1),
                "a solid texture stays solid at level {level}: {texels:?}"
            );
        }
    }

    #[test]
    fn upload_keeps_stored_levels_and_skips_mips_for_nearest_or_opted_out_textures() {
        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let mips = MipGenerator::new();
        let base = Texture2D::from_linear_rgba8(4, 4, vec![255_u8; 4 * 4 * 4]);

        // Stored levels are uploaded untouched, and no further level is allocated.
        let stored = base
            .clone()
            .with_mip_levels([[10_u8, 20, 30, 255].repeat(4)]);
        let uploaded = mips.upload(&gpu.device, &gpu.queue, "mipgen-stored", &stored);
        assert_eq!(uploaded.mip_level_count(), 2);
        assert_eq!(
            read_level(&gpu, &uploaded, 1),
            [10_u8, 20, 30, 255].repeat(4)
        );
        assert!(!uploaded.write_mip_level(&gpu.queue, 2, &[0; 4]));
        assert!(!uploaded.write_mip_level(&gpu.queue, 1, &[0; 4]));

        let nearest = base
            .clone()
            .with_filter(TextureFilter::Nearest)
            .with_anisotropy(16);
        let uploaded = mips.upload(&gpu.device, &gpu.queue, "mipgen-nearest", &nearest);
        assert_eq!((uploaded.mip_level_count(), uploaded.anisotropy()), (1, 1));

        let opted_out = base.clone().with_generate_mipmaps(false);
        let uploaded = mips.upload(&gpu.device, &gpu.queue, "mipgen-off", &opted_out);
        assert_eq!(uploaded.mip_level_count(), 1);

        let anisotropic = base.with_wrap(TextureWrap::ClampToEdge).with_anisotropy(16);
        let uploaded = mips.upload(&gpu.device, &gpu.queue, "mipgen-aniso", &anisotropic);
        assert_eq!((uploaded.mip_level_count(), uploaded.anisotropy()), (3, 16));

        // Regenerating after a base-level update refreshes every higher level.
        assert!(uploaded.update_rgba8(&gpu.queue, &[40_u8, 40, 40, 255].repeat(4 * 4)));
        mips.generate(&gpu.device, &gpu.queue, &uploaded);
        assert!(read_level(&gpu, &uploaded, 2)[0].abs_diff(40) <= 1);
    }
}
