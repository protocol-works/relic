//! Block-compressed GPU textures: capability checks and upload of [`CompressedTexture`] levels
//! without decoding them ([`GpuTexture2D::from_compressed`]).

use relic_core::{CompressedFamily, CompressedFormat, CompressedTexture, mip_extent};

use super::{GpuTexture2D, GpuTextureDesc, UPLOAD_USAGE, create_sampler};

/// The optional [`wgpu::Features`] that let a device sample block-compressed textures:
/// `TEXTURE_COMPRESSION_BC` and `TEXTURE_COMPRESSION_ASTC`.
///
/// Relic never requires them. Request the subset an adapter offers
/// ([`supported_texture_compression`], or [`crate::GpuContextOptions::with_texture_compression`])
/// to keep [`CompressedTexture`] payloads compressed in GPU memory; without them the renderer
/// uploads the RGBA8 pixels instead.
pub const TEXTURE_COMPRESSION_FEATURES: wgpu::Features =
    wgpu::Features::TEXTURE_COMPRESSION_BC.union(wgpu::Features::TEXTURE_COMPRESSION_ASTC);

/// The subset of [`TEXTURE_COMPRESSION_FEATURES`] that `adapter` supports, ready to be added to
/// [`wgpu::DeviceDescriptor::required_features`] by applications that create their own device.
#[inline]
pub fn supported_texture_compression(adapter: &wgpu::Adapter) -> wgpu::Features {
    adapter.features() & TEXTURE_COMPRESSION_FEATURES
}

/// Whether `device` was created with the feature needed to sample `format`.
#[inline]
pub fn supports_compressed_format(device: &wgpu::Device, format: CompressedFormat) -> bool {
    let needed = match format.family() {
        CompressedFamily::Bc => wgpu::Features::TEXTURE_COMPRESSION_BC,
        CompressedFamily::Astc => wgpu::Features::TEXTURE_COMPRESSION_ASTC,
    };
    device.features().contains(needed)
}

/// Maps a core block format to its `wgpu` texture format, or `None` when no format samples the
/// blocks the way the RGBA8 fallback would be sampled.
fn wgpu_format(format: CompressedFormat, srgb: bool) -> Option<wgpu::TextureFormat> {
    use wgpu::TextureFormat as F;
    Some(match (format, srgb) {
        (CompressedFormat::Bc1, false) => F::Bc1RgbaUnorm,
        (CompressedFormat::Bc1, true) => F::Bc1RgbaUnormSrgb,
        (CompressedFormat::Bc3, false) => F::Bc3RgbaUnorm,
        (CompressedFormat::Bc3, true) => F::Bc3RgbaUnormSrgb,
        // The single- and dual-channel formats have no sRGB variant, so a texture flagged sRGB
        // keeps its RGBA8 pixels, which do get decoded.
        (CompressedFormat::Bc4, false) => F::Bc4RUnorm,
        (CompressedFormat::Bc5, false) => F::Bc5RgUnorm,
        (CompressedFormat::Bc7, false) => F::Bc7RgbaUnorm,
        (CompressedFormat::Bc7, true) => F::Bc7RgbaUnormSrgb,
        (
            CompressedFormat::Astc {
                block_width,
                block_height,
            },
            srgb,
        ) => {
            use wgpu::AstcBlock as B;
            let block = match (block_width, block_height) {
                (4, 4) => B::B4x4,
                (5, 4) => B::B5x4,
                (5, 5) => B::B5x5,
                (6, 5) => B::B6x5,
                (6, 6) => B::B6x6,
                (8, 5) => B::B8x5,
                (8, 6) => B::B8x6,
                (8, 8) => B::B8x8,
                (10, 5) => B::B10x5,
                (10, 6) => B::B10x6,
                (10, 8) => B::B10x8,
                (10, 10) => B::B10x10,
                (12, 10) => B::B12x10,
                (12, 12) => B::B12x12,
                _ => return None,
            };
            let channel = if srgb {
                wgpu::AstcChannel::UnormSrgb
            } else {
                wgpu::AstcChannel::Unorm
            };
            F::Astc { block, channel }
        }
        _ => return None,
    })
}

impl GpuTexture2D {
    /// Creates a block-compressed texture and uploads `compressed`'s levels without decoding
    /// them.
    ///
    /// `desc.width` / `desc.height` must be the image size the levels were built for, and
    /// `desc.mip_level_count` selects how many of the stored levels to upload (clamped to
    /// `1..=`[`CompressedTexture::level_count`]). `desc.srgb` picks the sRGB variant of the
    /// format where one exists.
    ///
    /// Returns `None`, leaving the caller to upload RGBA8 pixels instead, when:
    ///
    /// * `device` was not created with the format's compression feature
    ///   ([`supports_compressed_format`]);
    /// * the image size is not a multiple of the block size (required by WebGPU for compressed
    ///   textures);
    /// * the levels were built for another image size than `desc`'s
    ///   ([`CompressedTexture::width`] / [`CompressedTexture::height`]);
    /// * the format has no variant for `desc.srgb` (BC4 and BC5 are linear only).
    pub fn from_compressed(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        desc: GpuTextureDesc<'_>,
        compressed: &CompressedTexture,
    ) -> Option<Self> {
        Self::from_compressed_at_level(device, queue, desc, compressed, 0, None).map(|(gpu, _)| gpu)
    }

    /// Creates a block-compressed texture starting at `start_level` of `compressed` (so
    /// `desc.width × desc.height` must match `mip_extent(compressed.width(), compressed.height(), start_level)`),
    /// uploading at most `write_level_limit` levels (`None` = all allocated levels) and returning
    /// `(gpu_texture, uploaded_bytes)`.
    pub(crate) fn from_compressed_at_level(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        desc: GpuTextureDesc<'_>,
        compressed: &CompressedTexture,
        start_level: u32,
        write_level_limit: Option<u32>,
    ) -> Option<(Self, u64)> {
        let format = compressed.format();
        let (width, height) = (desc.width, desc.height);
        let (block_w, block_h) = format.block_dimensions();
        let expected_extent = mip_extent(compressed.width(), compressed.height(), start_level);
        if width == 0
            || height == 0
            || start_level >= compressed.level_count()
            || !width.is_multiple_of(block_w)
            || !height.is_multiple_of(block_h)
            || !supports_compressed_format(device, format)
            || expected_extent != (width, height)
        {
            return None;
        }
        let wgpu_format = wgpu_format(format, desc.srgb)?;
        let available = compressed.level_count() - start_level;
        let mip_level_count = desc.mip_level_count.clamp(1, available);
        let write_levels = write_level_limit
            .unwrap_or(mip_level_count)
            .min(mip_level_count);

        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: desc.label,
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu_format,
            usage: UPLOAD_USAGE,
            view_formats: &[],
        });
        let mut uploaded_bytes = 0_u64;
        for level in 0..write_levels {
            let (w, h) = mip_extent(width, height, level);
            let (blocks_x, blocks_y) = (w.div_ceil(block_w), h.div_ceil(block_h));
            let slice = compressed.level(start_level + level)?;
            uploaded_bytes = uploaded_bytes.saturating_add(slice.len() as u64);
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &texture,
                    mip_level: level,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                slice,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(blocks_x * format.block_bytes() as u32),
                    rows_per_image: Some(blocks_y),
                },
                // Compressed copies cover whole blocks, so small levels round up to one block.
                wgpu::Extent3d {
                    width: blocks_x * block_w,
                    height: blocks_y * block_h,
                    depth_or_array_layers: 1,
                },
            );
        }
        let view = texture.create_view(&wgpu::TextureViewDescriptor {
            label: desc.label,
            ..Default::default()
        });
        let (sampler, anisotropy) = create_sampler(device, &desc);
        Some((
            Self {
                width,
                height,
                srgb: desc.srgb,
                wrap: desc.wrap,
                filter: desc.filter,
                mip_level_count,
                anisotropy,
                format: wgpu_format,
                compressed: Some(format),
                supplied_levels: true,
                texture,
                view,
                sampler,
            },
            uploaded_bytes,
        ))
    }

    /// Computes how many compressed bytes [`Self::from_compressed_at_level`] would upload for
    /// `start_level..end_level` when `device` supports `compressed` at `start_level`.
    pub(crate) fn compressed_upload_cost(
        device: &wgpu::Device,
        compressed: &CompressedTexture,
        srgb: bool,
        start_level: u32,
        level_count: u32,
    ) -> Option<u64> {
        let format = compressed.format();
        let (block_w, block_h) = format.block_dimensions();
        let (width, height) = mip_extent(compressed.width(), compressed.height(), start_level);
        if width == 0
            || height == 0
            || start_level >= compressed.level_count()
            || !width.is_multiple_of(block_w)
            || !height.is_multiple_of(block_h)
            || !supports_compressed_format(device, format)
            || wgpu_format(format, srgb).is_none()
        {
            return None;
        }
        let end = start_level
            .saturating_add(level_count)
            .min(compressed.level_count());
        let mut total = 0_u64;
        for lvl in start_level..end {
            total = total.saturating_add(compressed.level(lvl)?.len() as u64);
        }
        Some(total)
    }
}
