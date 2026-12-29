//! Fixed foveated rendering for single-pass stereo: [`FoveationMap`] and [`MultiviewColor`].
//!
//! Headsets with `XR_FB_foveation_vulkan` hand out a fragment density map with every swapchain
//! image. The GPU shades fewer fragments where the map says so, at the edges of the lenses. The map
//! belongs to the render pass, and every pipeline drawn in that pass must be created for it, which
//! [`TargetFormats::foveated`] asks for.

use crate::context::TargetFormats;

/// The fragment density map of one swapchain image.
///
/// Only Vulkan has these (Linux and Android); on every other platform no value of this type exists.
#[derive(Clone, Debug)]
pub struct FoveationMap {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    map: wgpu::VkFragmentDensityMap,
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    never: std::convert::Infallible,
}

#[cfg(any(target_os = "linux", target_os = "android"))]
impl FoveationMap {
    /// Takes the density map of a swapchain image, which must be `VK_FORMAT_R8G8_UNORM` with one
    /// layer for each eye.
    ///
    /// Returns `None` for a map of another format or layer count: Relic's foveated pipelines are
    /// made for this one.
    pub fn from_vk(map: wgpu::VkFragmentDensityMap) -> Option<Self> {
        (map.format() == DENSITY_MAP_FORMAT && map.array_layers() == 2).then_some(Self { map })
    }
}

/// The only format `XR_FB_foveation_vulkan` hands out.
#[cfg(any(target_os = "linux", target_os = "android"))]
pub(crate) const DENSITY_MAP_FORMAT: wgpu::vk::Format = wgpu::vk::Format::R8G8_UNORM;

/// Begins `desc` with `map` attached, or as an ordinary pass without one.
pub(super) fn begin_render_pass<'e>(
    encoder: &'e mut wgpu::CommandEncoder,
    desc: &wgpu::RenderPassDescriptor<'_>,
    map: Option<&FoveationMap>,
) -> wgpu::RenderPass<'e> {
    match map {
        #[cfg(any(target_os = "linux", target_os = "android"))]
        Some(map) => encoder.begin_render_pass_with_vk_fragment_density_map(desc, &map.map),
        #[cfg(not(any(target_os = "linux", target_os = "android")))]
        Some(map) => match map.never {},
        None => encoder.begin_render_pass(desc),
    }
}

/// Whether `device` was created with `Features::VULKAN_FRAGMENT_DENSITY_MAP`, which
/// [`TargetFormats::foveated`] needs.
#[inline]
pub fn supports_foveation(device: &wgpu::Device) -> bool {
    cfg!(any(target_os = "linux", target_os = "android"))
        && device
            .features()
            .contains(wgpu::Features::VULKAN_FRAGMENT_DENSITY_MAP)
}

impl TargetFormats {
    /// Creates an attachment for a single-pass stereo pass of these formats: `desc` as it is, or a
    /// subsampled image where [`Self::foveated`] passes on `device` accept nothing else.
    ///
    /// A subsampled image cannot be read by a shader, so it is created without
    /// `TextureUsages::TEXTURE_BINDING`; check the usage of the returned texture before binding it.
    pub fn create_stereo_attachment(
        &self,
        device: &wgpu::Device,
        desc: &wgpu::TextureDescriptor<'_>,
    ) -> wgpu::Texture {
        #[cfg(any(target_os = "linux", target_os = "android"))]
        if self.foveated
            && supports_foveation(device)
            && !device.has_vk_fragment_density_map_non_subsampled_images()
        {
            return device.create_vk_subsampled_texture(&wgpu::TextureDescriptor {
                usage: desc.usage - wgpu::TextureUsages::TEXTURE_BINDING,
                ..desc.clone()
            });
        }
        device.create_texture(desc)
    }
}

/// The acquired swapchain image of a single-pass stereo frame: its 2-layer colour view, and the
/// fragment density map that goes with it on a foveated swapchain.
#[derive(Clone, Copy, Debug)]
pub struct MultiviewColor<'a> {
    /// `2`-layer `D2Array` colour view.
    pub view: &'a wgpu::TextureView,
    /// The image's density map, on a foveated swapchain.
    pub foveation: Option<&'a FoveationMap>,
}

impl<'a> From<&'a wgpu::TextureView> for MultiviewColor<'a> {
    fn from(view: &'a wgpu::TextureView) -> Self {
        Self {
            view,
            foveation: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::GpuContext;

    #[test]
    fn attachments_stay_ordinary_textures_on_a_device_without_density_maps() {
        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        assert!(!supports_foveation(&gpu.device));
        let formats = TargetFormats {
            foveated: true,
            ..TargetFormats::single_sample()
        };
        let usage = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING;
        let texture = formats.create_stereo_attachment(
            &gpu.device,
            &wgpu::TextureDescriptor {
                label: None,
                size: wgpu::Extent3d {
                    width: 8,
                    height: 8,
                    depth_or_array_layers: 2,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: formats.depth,
                usage,
                view_formats: &[],
            },
        );
        assert_eq!(texture.usage(), usage);
    }
}
