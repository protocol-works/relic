//! GPU mip-chain generation and [`relic_core::Texture2D`] upload ([`MipGenerator`]).

use std::sync::OnceLock;

use relic_core::{Texture2D, TextureFilter, full_mip_level_count};

use super::{GpuTexture2D, GpuTextureDesc};
use crate::context::color_target;

/// The overlap of texels along one axis of a downsample from `s` to `d = max(s / 2, 1)` texels.
/// Texel `i` overlaps at most three finer ones, from `i * s / d` on.
pub(crate) const BOX_SHARE_WGSL: &str = r#"// Share of destination texel `i` that source texel `t` covers along an axis on which `s`
// source texels are reduced to `d`.
fn share(i: u32, t: u32, s: u32, d: u32) -> f32 {
    let lo = max(i * s, t * d);
    let hi = min((i + 1u) * s, (t + 1u) * d);
    if hi <= lo {
        return 0.0;
    }
    return f32(hi - lo) / f32(s);
}
"#;

/// Fullscreen-triangle downsample with an area-weighted box filter: every source texel counts by
/// the share of the destination texel's footprint it takes up. Halving averages `2 × 2` texels;
/// an odd source size covers three texels along that axis, the outer ones in part. The weights
/// are integer overlaps ([`BOX_SHARE_WGSL`]), so they match `Texture2D::with_cpu_mipmaps` exactly.
const MIPGEN_WGSL: &str = r#"
@group(0) @binding(0) var src: texture_2d<f32>;

@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let uv = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
}

@fragment
fn fs(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let s = textureDimensions(src);
    let d = max(s / 2u, vec2<u32>(1u));
    let i = vec2<u32>(position.xy);
    let first = i * s / d;
    var sum = vec4<f32>(0.0);
    for (var ky = 0u; ky < 3u; ky += 1u) {
        let wy = share(i.y, first.y + ky, s.y, d.y);
        for (var kx = 0u; kx < 3u; kx += 1u) {
            let wx = share(i.x, first.x + kx, s.x, d.x);
            let texel = min(first + vec2<u32>(kx, ky), s - vec2<u32>(1u));
            sum += wx * wy * textureLoad(src, texel, 0);
        }
    }
    return sum;
}

@fragment
fn fs_normal(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let s = textureDimensions(src);
    let d = max(s / 2u, vec2<u32>(1u));
    let i = vec2<u32>(position.xy);
    let first = i * s / d;
    var sum_n = vec3<f32>(0.0);
    var sum_a = 0.0;
    for (var ky = 0u; ky < 3u; ky += 1u) {
        let wy = share(i.y, first.y + ky, s.y, d.y);
        for (var kx = 0u; kx < 3u; kx += 1u) {
            let wx = share(i.x, first.x + kx, s.x, d.x);
            let w = wx * wy;
            let texel = min(first + vec2<u32>(kx, ky), s - vec2<u32>(1u));
            let c = textureLoad(src, texel, 0);
            sum_n += w * (c.xyz * 2.0 - vec3<f32>(1.0));
            sum_a += w * c.a;
        }
    }
    let len_sq = dot(sum_n, sum_n);
    let unit = select(vec3<f32>(0.0, 0.0, 1.0), sum_n * inverseSqrt(len_sq), len_sq > 1e-12);
    return vec4<f32>(unit * 0.5 + vec3<f32>(0.5), sum_a);
}
"#;

#[derive(Debug)]
struct Shared {
    shader: wgpu::ShaderModule,
    layout: wgpu::BindGroupLayout,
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
    rgba16f_pipeline: OnceLock<wgpu::RenderPipeline>,
    normal_pipeline: OnceLock<wgpu::RenderPipeline>,
    #[cfg(feature = "compute")]
    spd: super::spd::SpdMipGenerator,
}

impl MipGenerator {
    /// Creates an empty generator that allocates nothing until first used.
    #[inline]
    pub const fn new() -> Self {
        Self {
            shared: OnceLock::new(),
            linear_pipeline: OnceLock::new(),
            srgb_pipeline: OnceLock::new(),
            rgba16f_pipeline: OnceLock::new(),
            normal_pipeline: OnceLock::new(),
            #[cfg(feature = "compute")]
            spd: super::spd::SpdMipGenerator::new(),
        }
    }

    /// Returns `true` when the build has `--features compute` and `device` supports the
    /// single-pass compute downsampler (SPD) fast path for `Rgba8Unorm` and `Rgba16Float`
    /// textures.
    #[inline]
    pub fn supports_spd(&self, device: &wgpu::Device) -> bool {
        #[cfg(feature = "compute")]
        {
            super::spd::supports_spd(device)
        }
        #[cfg(not(feature = "compute"))]
        {
            let _ = device;
            false
        }
    }

    fn shared(&self, device: &wgpu::Device) -> &Shared {
        self.shared.get_or_init(|| Shared {
            shader: device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("relic-mipgen-shader"),
                source: wgpu::ShaderSource::Wgsl(format!("{BOX_SHARE_WGSL}{MIPGEN_WGSL}").into()),
            }),
            layout: device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("relic-mipgen-bgl"),
                entries: &[super::sampled_texture_entry(0)],
            }),
        })
    }

    fn pipeline(
        &self,
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
    ) -> &wgpu::RenderPipeline {
        let slot = match format {
            wgpu::TextureFormat::Rgba16Float => &self.rgba16f_pipeline,
            f if f.is_srgb() => &self.srgb_pipeline,
            _ => &self.linear_pipeline,
        };
        slot.get_or_init(|| self.create_pipeline(device, format, "fs", "relic-mipgen-pipeline"))
    }

    fn normal_pipeline(&self, device: &wgpu::Device) -> &wgpu::RenderPipeline {
        self.normal_pipeline.get_or_init(|| {
            self.create_pipeline(
                device,
                wgpu::TextureFormat::Rgba8Unorm,
                "fs_normal",
                "relic-mipgen-normal-pipeline",
            )
        })
    }

    fn create_pipeline(
        &self,
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        entry_point: &str,
        label: &str,
    ) -> wgpu::RenderPipeline {
        let shared = self.shared(device);
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-mipgen-pl"),
            bind_group_layouts: &[Some(&shared.layout)],
            immediate_size: 0,
        });
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(label),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shared.shader,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shared.shader,
                entry_point: Some(entry_point),
                compilation_options: Default::default(),
                targets: &color_target(format, None),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        })
    }

    fn encode_step(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        src: &wgpu::TextureView,
        dst: &wgpu::TextureView,
        format: wgpu::TextureFormat,
        normal_map: bool,
    ) {
        let pipeline = if normal_map {
            self.normal_pipeline(device)
        } else {
            self.pipeline(device, format)
        };
        let shared = self.shared(device);
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-mipgen-bg"),
            layout: &shared.layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(src),
            }],
        });
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("relic-mipgen-pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: dst,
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

    /// Downsamples `staging` by `skip_levels` halvings into mip level `0` of `dst`, then fills
    /// `dst`'s remaining mip levels (`1..dst.mip_level_count()`) on `encoder`.
    ///
    /// When `normal_map` is `true`, each halving unpacks tangent-space normals in linear space,
    /// area-averages them, and re-normalizes (preserving alpha linearly).
    pub(crate) fn encode_downsample_into(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        staging: &wgpu::Texture,
        skip_levels: u32,
        dst: &GpuTexture2D,
        normal_map: bool,
    ) {
        if skip_levels == 0 {
            return;
        }
        let format = dst.format();
        let view_of = |tex: &wgpu::Texture, level: u32| {
            tex.create_view(&wgpu::TextureViewDescriptor {
                label: Some("relic-mipgen-level"),
                base_mip_level: level,
                mip_level_count: Some(1),
                ..Default::default()
            })
        };
        if skip_levels > 1 {
            if normal_map {
                for level in 1..skip_levels {
                    let src = view_of(staging, level - 1);
                    let target = view_of(staging, level);
                    self.encode_step(device, encoder, &src, &target, format, true);
                }
            } else {
                self.encode_from(device, encoder, staging, format, 1, skip_levels, true);
            }
        }
        let src_last = view_of(staging, skip_levels - 1);
        let dst_base = view_of(dst.texture(), 0);
        self.encode_step(device, encoder, &src_last, &dst_base, format, normal_map);

        let dst_mips = dst.mip_level_count();
        if dst_mips > 1 {
            if normal_map {
                for level in 1..dst_mips {
                    let src = view_of(dst.texture(), level - 1);
                    let target = view_of(dst.texture(), level);
                    self.encode_step(device, encoder, &src, &target, format, true);
                }
            } else {
                self.encode_from(device, encoder, dst.texture(), format, 1, dst_mips, true);
            }
        }
    }

    /// Encodes mip-level generation for levels `1..mip_level_count` of `texture` into `encoder`
    /// without submitting a command buffer, allowing multiple texture uploads to share a single
    /// [`wgpu::CommandEncoder`] and [`wgpu::Queue::submit`].
    ///
    /// Uses the compute Single-Pass Downsampler (SPD) fast path when built with `--features compute`
    /// on a compute-capable device for linear `Rgba8Unorm` textures with
    /// [`wgpu::TextureUsages::STORAGE_BINDING`], and falls back cleanly to fragment mipgen
    /// otherwise. Nothing is recorded when `mip_level_count <= 1`.
    pub fn encode_mips(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        texture: &wgpu::Texture,
        mip_level_count: u32,
        is_srgb: bool,
    ) {
        let format = if is_srgb {
            wgpu::TextureFormat::Rgba8UnormSrgb
        } else {
            wgpu::TextureFormat::Rgba8Unorm
        };
        self.encode_from(device, encoder, texture, format, 1, mip_level_count, true);
    }

    /// Encodes mip-level generation for levels `1..mip_level_count` of `texture` with an explicit
    /// [`wgpu::TextureFormat`] (`Rgba8Unorm`, `Rgba8UnormSrgb`, or `Rgba16Float`).
    ///
    /// Automatically dispatches the compute Single-Pass Downsampler (SPD) fast path for
    /// `Rgba8Unorm` and `Rgba16Float` textures with [`wgpu::TextureUsages::STORAGE_BINDING`] when
    /// `--features compute` and device compute limits are available, falling back to the fragment
    /// box filter otherwise.
    pub fn encode_mips_for_format(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        texture: &wgpu::Texture,
        format: wgpu::TextureFormat,
        mip_level_count: u32,
    ) {
        self.encode_from(device, encoder, texture, format, 1, mip_level_count, true);
    }

    /// Encodes mip-level generation using only the portable fragment box-filter path (bypassing
    /// compute SPD even when `--features compute` is enabled).
    pub fn encode_mips_fragment(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        texture: &wgpu::Texture,
        format: wgpu::TextureFormat,
        mip_level_count: u32,
    ) {
        self.encode_from(device, encoder, texture, format, 1, mip_level_count, false);
    }

    /// Encodes tangent-space normal-map mip-level generation (unpacking, area-averaging, and
    /// re-normalizing vectors while averaging alpha linearly) for levels `1..mip_level_count` of
    /// an `Rgba8Unorm` normal map.
    pub(crate) fn encode_normal_mips(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        texture: &wgpu::Texture,
        mip_level_count: u32,
    ) {
        if mip_level_count <= 1 {
            return;
        }
        let level_view = |level: u32| {
            texture.create_view(&wgpu::TextureViewDescriptor {
                label: Some("relic-mipgen-normal-level"),
                base_mip_level: level,
                mip_level_count: Some(1),
                ..Default::default()
            })
        };
        for level in 1..mip_level_count {
            let src = level_view(level - 1);
            let dst = level_view(level);
            self.encode_step(
                device,
                encoder,
                &src,
                &dst,
                wgpu::TextureFormat::Rgba8Unorm,
                true,
            );
        }
    }

    fn encode_from(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        texture: &wgpu::Texture,
        format: wgpu::TextureFormat,
        first_level: u32,
        mip_level_count: u32,
        allow_spd: bool,
    ) {
        let first_level = first_level.max(1);
        if first_level >= mip_level_count {
            return;
        }
        #[cfg(feature = "compute")]
        let can_use_spd = allow_spd
            && super::spd::supports_spd(device)
            && super::spd::supports_spd_format(format)
            && texture
                .usage()
                .contains(wgpu::TextureUsages::STORAGE_BINDING);
        #[cfg(not(feature = "compute"))]
        let _ = allow_spd;

        let level_view = |level: u32| {
            texture.create_view(&wgpu::TextureViewDescriptor {
                label: Some("relic-mipgen-level"),
                base_mip_level: level,
                mip_level_count: Some(1),
                ..Default::default()
            })
        };

        let mut level = first_level;
        while level < mip_level_count {
            #[cfg(feature = "compute")]
            if can_use_spd {
                let batch = super::spd::exact_spd_batch_len(
                    texture.width(),
                    texture.height(),
                    level - 1,
                    mip_level_count,
                );
                if batch > 0 {
                    self.spd
                        .encode_batch(device, encoder, texture, format, level - 1, batch);
                    level += batch;
                    continue;
                }
            }

            let src = level_view(level - 1);
            let dst = level_view(level);
            self.encode_step(device, encoder, &src, &dst, format, false);
            level += 1;
        }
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
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("relic-mipgen-encoder"),
        });
        self.encode_from(
            device,
            &mut encoder,
            texture.texture(),
            texture.format(),
            first_level,
            texture.mip_level_count(),
            true,
        );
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
    /// size, the format has a variant for the texture's color space, and the compressed chain has
    /// at least as many levels as the RGBA8 path would produce. Otherwise its RGBA8 pixels are
    /// uploaded. The two paths show the same image as long as the blocks and the pixels do,
    /// which is the caller's responsibility in [`Texture2D::try_with_compressed`] and holds for
    /// textures decoded from KTX2 files.
    pub fn upload(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        label: &str,
        texture: &Texture2D,
    ) -> GpuTexture2D {
        let (gpu, needs_gpu_mips) = self.upload_deferred(device, queue, label, texture);
        if needs_gpu_mips {
            self.generate(device, queue, &gpu);
        }
        gpu
    }

    /// Uploads a CPU [`Texture2D`] without submitting a GPU mip-generation command buffer.
    ///
    /// Returns `(gpu_texture, needs_gpu_mips)`. When `needs_gpu_mips` is `true`, the caller must
    /// call [`Self::encode_mips`] into a shared [`wgpu::CommandEncoder`] before sampling the
    /// texture so multiple uploads batch into a single `queue.submit`.
    pub(crate) fn upload_deferred(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        label: &str,
        texture: &Texture2D,
    ) -> (GpuTexture2D, bool) {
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
            return (gpu, false);
        }
        let gpu = GpuTexture2D::new(device, queue, desc, texture.rgba())
            .with_supplied_levels(stored > 1 && !texture.has_cpu_mipmaps());
        if stored > 1 {
            for level in 1..gpu.mip_level_count() {
                if let Some(bytes) = texture.mip_level(level) {
                    gpu.write_mip_level(queue, level, bytes);
                }
            }
            (gpu, false)
        } else {
            let needs_gpu_mips = gpu.mip_level_count() > 1 && gpu.compressed_format().is_none();
            (gpu, needs_gpu_mips)
        }
    }
}

#[cfg(test)]
mod tests {
    use relic_core::TextureWrap;

    use super::*;
    use crate::{GpuContext, OffscreenTarget, TargetFormats};

    /// Reads back the texels of one mip level by copying it texel for texel, without blending,
    /// into a same-format target.
    fn read_level(gpu: &GpuContext, texture: &GpuTexture2D, level: u32) -> Vec<u8> {
        const COPY_WGSL: &str = r#"
@group(0) @binding(0) var src: texture_2d<f32>;
@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let uv = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
}
@fragment
fn fs(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    return textureLoad(src, vec2<u32>(position.xy), 0);
}
"#;
        let device = &gpu.device;
        let (w, h) = texture.mip_size(level);
        let formats = TargetFormats {
            color: texture.format(),
            samples: 1,
            ..TargetFormats::default()
        };
        let target = OffscreenTarget::new(device, w, h, formats);
        let view = texture.texture().create_view(&wgpu::TextureViewDescriptor {
            base_mip_level: level,
            mip_level_count: Some(1),
            ..Default::default()
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("mipgen-test-copy"),
            source: wgpu::ShaderSource::Wgsl(COPY_WGSL.into()),
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[crate::texture::sampled_texture_entry(0)],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("mipgen-test-copy"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &color_target(formats.color, None),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&view),
            }],
        });
        let mut encoder = device.create_command_encoder(&Default::default());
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
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.draw(0..3, 0..1);
        }
        gpu.queue.submit([encoder.finish()]);
        target.read_rgba(device, &gpu.queue).expect("readback")
    }

    /// Deterministic noise with every channel, alpha included, spread over the whole byte range.
    fn noise(width: u32, height: u32, seed: u32) -> Vec<u8> {
        let mut state = seed.wrapping_mul(0x9e37_79b9) | 1;
        (0..width * height * 4)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (state >> 24) as u8
            })
            .collect()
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
                    max_abs_diff(&actual, expected) <= 2,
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
    fn odd_sized_and_translucent_textures_match_the_cpu_box_filter_at_every_level() {
        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let mips = MipGenerator::new();
        for (seed, (width, height)) in
            (1..).zip([(5, 3), (3, 3), (7, 7), (17, 33), (255, 1), (1, 6)])
        {
            for srgb in [false, true] {
                let texture =
                    Texture2D::from_linear_rgba8(width, height, noise(width, height, seed))
                        .with_srgb(srgb);
                let reference = texture.clone().with_cpu_mipmaps();
                let uploaded = mips.upload(&gpu.device, &gpu.queue, "mipgen-odd-noise", &texture);
                assert_eq!(uploaded.mip_level_count(), reference.mip_level_count());
                for level in 0..uploaded.mip_level_count() {
                    let expected = reference.mip_level(level).expect("reference level");
                    let actual = read_level(&gpu, &uploaded, level);
                    assert!(
                        max_abs_diff(&actual, expected) <= 2,
                        "level {level} of a {width}x{height} srgb={srgb} texture: {actual:?} vs {expected:?}"
                    );
                }
            }
        }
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

        // Out-of-range descriptor values are clamped, not passed to the GPU.
        let wild = |anisotropy: u8, levels: u32| {
            let desc = GpuTextureDesc::new(4, 4, false)
                .with_mip_level_count(levels)
                .with_anisotropy(anisotropy);
            let gpu_tex = GpuTexture2D::new(&gpu.device, &gpu.queue, desc, &[255_u8; 4 * 4 * 4]);
            (gpu_tex.mip_level_count(), gpu_tex.anisotropy())
        };
        assert_eq!(wild(0, 0), (1, 1));
        assert_eq!(wild(255, 99), (3, 16));

        // Regenerating after a base-level update refreshes every higher level.
        assert!(uploaded.update_rgba8(&gpu.queue, &[40_u8, 40, 40, 255].repeat(4 * 4)));
        mips.generate(&gpu.device, &gpu.queue, &uploaded);
        assert!(read_level(&gpu, &uploaded, 2)[0].abs_diff(40) <= 1);
    }

    #[test]
    fn encode_mips_batches_multiple_textures_into_one_encoder() {
        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let mips = MipGenerator::new();
        let linear = Texture2D::from_linear_rgba8(8, 8, [64_u8, 128, 192, 255].repeat(64));
        let srgb = Texture2D::from_rgba8(8, 8, [200_u8, 100, 50, 255].repeat(64));

        let (gpu_linear, needs_lin) =
            mips.upload_deferred(&gpu.device, &gpu.queue, "batch-linear", &linear);
        let (gpu_srgb, needs_srgb) =
            mips.upload_deferred(&gpu.device, &gpu.queue, "batch-srgb", &srgb);
        assert!(needs_lin && needs_srgb);

        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("batch-mipgen-test"),
            });
        mips.encode_mips(
            &gpu.device,
            &mut encoder,
            gpu_linear.texture(),
            gpu_linear.mip_level_count(),
            false,
        );
        mips.encode_mips(
            &gpu.device,
            &mut encoder,
            gpu_srgb.texture(),
            gpu_srgb.mip_level_count(),
            true,
        );
        gpu.queue.submit([encoder.finish()]);

        let lin_top = read_level(&gpu, &gpu_linear, 3);
        assert!(lin_top[0].abs_diff(64) <= 1);
        assert!(lin_top[1].abs_diff(128) <= 1);
        assert!(lin_top[2].abs_diff(192) <= 1);

        let srgb_top = read_level(&gpu, &gpu_srgb, 3);
        assert!(srgb_top[0].abs_diff(200) <= 1);
        assert!(srgb_top[1].abs_diff(100) <= 1);
        assert!(srgb_top[2].abs_diff(50) <= 1);
    }
}
