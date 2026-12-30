//! The same texels under the other transfer function: an sRGB texture read as data, or data read
//! as colour, copied from one GPU texture to the next without the pixels in main memory.

use relic_core::mip_extent;

use super::{GpuTexture2D, GpuTextureDesc, create_sampler};

impl GpuTexture2D {
    /// Records whether the levels after the base were supplied with the texture, so that they
    /// cannot be made from it again.
    pub(crate) fn with_supplied_levels(mut self, supplied: bool) -> Self {
        self.supplied_levels = supplied;
        self
    }

    /// Allocates a texture for these texels with the other sRGB flag, still empty. It has the
    /// size, levels and sampling of this one; [`Self::encode_reread`] fills it.
    pub(crate) fn allocate_reread(&self, device: &wgpu::Device, label: &str) -> Self {
        let desc = GpuTextureDesc {
            label: Some(label),
            width: self.width,
            height: self.height,
            srgb: !self.srgb,
            wrap: self.wrap,
            filter: self.filter,
            mip_level_count: self.mip_level_count,
            anisotropy: self.anisotropy,
        };
        if self.compressed.is_none() {
            return Self::allocate_uninitialized(device, desc)
                .with_supplied_levels(self.supplied_levels);
        }
        let format = if self.srgb {
            self.format.remove_srgb_suffix()
        } else {
            self.format.add_srgb_suffix()
        };
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: desc.label,
            size: self.texture.size(),
            mip_level_count: self.mip_level_count,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: self.texture.usage(),
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor {
            label: desc.label,
            ..Default::default()
        });
        let (sampler, anisotropy) = create_sampler(device, &desc);
        Self {
            srgb: desc.srgb,
            format,
            anisotropy,
            texture,
            view,
            sampler,
            ..*self
        }
    }

    /// Levels of this texture that a copy with the other sRGB flag takes over as they are. The
    /// flag decides how colours are averaged, so a chain made from the base level is made again;
    /// supplied and block-compressed levels cannot be.
    pub(crate) fn reread_levels(&self) -> u32 {
        if self.supplied_levels || self.compressed.is_some() {
            self.mip_level_count
        } else {
            1
        }
    }

    /// Copies the first `levels` levels of `source`, byte for byte, into this texture from
    /// [`Self::allocate_reread`].
    pub(crate) fn encode_reread(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        source: &wgpu::Texture,
        levels: u32,
    ) {
        self.encode_copy_mip_range(encoder, source, 0, 0, levels);
    }

    /// Copies `level_count` mip levels from `source` (`src_base_level..`) into `self`
    /// (`dst_base_level..`) on the GPU without reading back to CPU memory.
    pub(crate) fn encode_copy_mip_range(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        source: &wgpu::Texture,
        src_base_level: u32,
        dst_base_level: u32,
        level_count: u32,
    ) {
        let (block_w, block_h) = self.format.block_dimensions();
        let max_levels = self.mip_level_count.saturating_sub(dst_base_level);
        for offset in 0..level_count.min(max_levels) {
            let src_level = src_base_level + offset;
            let dst_level = dst_base_level + offset;
            let (width, height) = mip_extent(self.width, self.height, dst_level);
            encoder.copy_texture_to_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: source,
                    mip_level: src_level,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyTextureInfo {
                    texture: &self.texture,
                    mip_level: dst_level,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::Extent3d {
                    width: width.next_multiple_of(block_w),
                    height: height.next_multiple_of(block_h),
                    depth_or_array_layers: 1,
                },
            );
        }
    }

    /// Allocates an empty GPU texture holding only the coarser tail levels `skip_levels..` of
    /// `self` (ready to be populated on the GPU via [`Self::encode_copy_mip_range`]).
    ///
    /// Returns `None` when `self` has no mip levels at or past `skip_levels`, or when `self` is
    /// block-compressed and the demoted base extent is not a multiple of the format's block size.
    pub(crate) fn allocate_demoted_tail(
        &self,
        device: &wgpu::Device,
        label: &str,
        skip_levels: u32,
    ) -> Option<Self> {
        if skip_levels == 0 || self.mip_level_count <= skip_levels {
            return None;
        }
        let (width, height) = mip_extent(self.width, self.height, skip_levels);
        let (block_w, block_h) = self.format.block_dimensions();
        if !width.is_multiple_of(block_w) || !height.is_multiple_of(block_h) {
            return None;
        }
        let mip_level_count = self.mip_level_count - skip_levels;
        let desc = GpuTextureDesc {
            label: Some(label),
            width,
            height,
            srgb: self.srgb,
            wrap: self.wrap,
            filter: self.filter,
            mip_level_count,
            anisotropy: self.anisotropy,
        };
        if self.compressed.is_none() {
            return Some(
                Self::allocate_uninitialized(device, desc)
                    .with_supplied_levels(self.supplied_levels),
            );
        }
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
            format: self.format,
            usage: self.texture.usage(),
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor {
            label: desc.label,
            ..Default::default()
        });
        let (sampler, anisotropy) = create_sampler(device, &desc);
        Some(Self {
            width,
            height,
            mip_level_count,
            anisotropy,
            texture,
            view,
            sampler,
            ..*self
        })
    }
}
