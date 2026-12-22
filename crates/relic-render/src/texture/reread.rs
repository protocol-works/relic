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
        let (block_w, block_h) = self.format.block_dimensions();
        for level in 0..levels.min(self.mip_level_count) {
            let (width, height) = mip_extent(self.width, self.height, level);
            let at = |texture| wgpu::TexelCopyTextureInfo {
                texture,
                mip_level: level,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            };
            encoder.copy_texture_to_texture(
                at(source),
                at(&self.texture),
                wgpu::Extent3d {
                    width: width.next_multiple_of(block_w),
                    height: height.next_multiple_of(block_h),
                    depth_or_array_layers: 1,
                },
            );
        }
    }
}
