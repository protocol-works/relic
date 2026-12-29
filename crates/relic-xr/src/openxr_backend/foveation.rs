//! Hardware Fixed Foveated Rendering (`XR_FB_foveation` + `XR_FB_foveation_configuration` +
//! `XR_FB_foveation_vulkan` + `XR_FB_swapchain_update_state` + `VK_EXT_fragment_density_map`).

use std::ptr;

use openxr::sys;
use relic_render::FoveationMap;
use wgpu::vk;

use super::vulkan::{ImageKind, StereoSwapchain};
use crate::config::{XrConfig, XrError, XrFoveationLevel};

/// Maps [`XrFoveationLevel`] to OpenXR `(XrFoveationLevelFB, vertical_offset_degrees)`.
#[inline]
pub(super) const fn map_foveation_level(
    level: XrFoveationLevel,
) -> (openxr::FoveationLevelFB, f32) {
    match level {
        XrFoveationLevel::Off => (openxr::FoveationLevelFB::NONE, 0.0),
        XrFoveationLevel::Low => (openxr::FoveationLevelFB::LOW, 0.0),
        XrFoveationLevel::Medium => (openxr::FoveationLevelFB::MEDIUM, 0.0),
        XrFoveationLevel::High => (openxr::FoveationLevelFB::HIGH, 0.0),
        XrFoveationLevel::HighTop => (openxr::FoveationLevelFB::HIGH, 5.0),
    }
}

/// Returns `true` when OpenXR foveation extensions should be enabled on the `XrInstance`.
pub(super) fn should_enable_openxr_exts(
    available: &openxr::ExtensionSet,
    config: &XrConfig,
) -> bool {
    if config.foveation_level == XrFoveationLevel::Off {
        return false;
    }
    let supported = available.fb_foveation
        && available.fb_foveation_configuration
        && available.fb_foveation_vulkan
        && available.fb_swapchain_update_state;
    if !supported {
        eprintln!(
            "relic-xr: runtime lacks XR_FB_foveation[_vulkan] / XR_FB_swapchain_update_state; falling back to Off"
        );
    }
    supported
}

/// Populates the OpenXR foveation extension flags on `enabled` when `active` is `true`.
#[inline]
pub(super) fn set_openxr_exts(
    available: &openxr::ExtensionSet,
    enabled: &mut openxr::ExtensionSet,
    active: bool,
) {
    if active {
        enabled.fb_foveation = true;
        enabled.fb_foveation_configuration = true;
        enabled.fb_foveation_vulkan = true;
        enabled.fb_swapchain_update_state = true;
        enabled.fb_swapchain_update_state_vulkan = available.fb_swapchain_update_state_vulkan;
    }
}

/// Allocates a 2-layer `D2Array` OpenXR color swapchain with
/// `XR_SWAPCHAIN_CREATE_FOVEATION_FRAGMENT_DENSITY_MAP_BIT_FB` and
/// `XR_SWAPCHAIN_USAGE_SAMPLED_BIT | XR_SWAPCHAIN_USAGE_COLOR_ATTACHMENT_BIT` (required by Meta
/// Horizon OS so TimeWarp can sample `VK_IMAGE_CREATE_SUBSAMPLED_BIT_EXT` swapchain images via a
/// subsampled sampler), enumerates each image's `XrSwapchainImageFoveationVulkanFB` density-map
/// `VkImage`, applies `level`, and wraps both.
pub(super) fn create_foveated_array_swapchain(
    instance: &openxr::Instance,
    session: &openxr::Session<openxr::Vulkan>,
    device: &wgpu::Device,
    vk_format: vk::Format,
    wgpu_format: wgpu::TextureFormat,
    width: u32,
    height: u32,
    level: XrFoveationLevel,
) -> Result<StereoSwapchain, XrError> {
    let mut fov_create = sys::SwapchainCreateInfoFoveationFB {
        ty: sys::SwapchainCreateInfoFoveationFB::TYPE,
        next: ptr::null_mut(),
        flags: sys::SwapchainCreateFoveationFlagsFB::FRAGMENT_DENSITY_MAP,
    };
    let create_info = sys::SwapchainCreateInfo {
        ty: sys::SwapchainCreateInfo::TYPE,
        next: (&raw mut fov_create).cast(),
        create_flags: sys::SwapchainCreateFlags::EMPTY,
        usage_flags: sys::SwapchainUsageFlags::SAMPLED | sys::SwapchainUsageFlags::COLOR_ATTACHMENT,
        format: i64::from(vk_format.as_raw()),
        sample_count: 1,
        width,
        height,
        face_count: 1,
        array_size: 2,
        mip_count: 1,
    };
    let mut raw_swapchain = sys::Swapchain::NULL;
    // SAFETY: `session.as_raw()` is a live Vulkan `XrSession`, and `create_info` + `fov_create`
    // remain valid on the stack for the duration of `xrCreateSwapchain`.
    let res = unsafe {
        (instance.fp().create_swapchain)(session.as_raw(), &create_info, &mut raw_swapchain)
    };
    if res != sys::Result::SUCCESS {
        return Err(XrError::Runtime(format!(
            "xrCreateSwapchain (FRAGMENT_DENSITY_MAP) failed: {res:?}"
        )));
    }
    // SAFETY: `raw_swapchain` was just created from `session`; `openxr::Swapchain` now owns its
    // destruction via `xrDestroySwapchain` on drop.
    let handle =
        unsafe { openxr::Swapchain::<openxr::Vulkan>::from_raw(session.clone(), raw_swapchain) };

    let mut image_count = 0_u32;
    // SAFETY: First call of OpenXR two-call idiom querying swapchain image count.
    let count_res = unsafe {
        (instance.fp().enumerate_swapchain_images)(
            handle.as_raw(),
            0,
            &mut image_count,
            ptr::null_mut(),
        )
    };
    if count_res != sys::Result::SUCCESS || image_count == 0 {
        return Err(XrError::Runtime(format!(
            "xrEnumerateSwapchainImages count failed: {count_res:?} (count={image_count})"
        )));
    }

    let n = image_count as usize;
    let mut fdm_images = vec![
        sys::SwapchainImageFoveationVulkanFB {
            ty: sys::SwapchainImageFoveationVulkanFB::TYPE,
            next: ptr::null_mut(),
            image: 0,
            width: 0,
            height: 0,
        };
        n
    ];
    let mut vk_images: Vec<sys::SwapchainImageVulkanKHR> = fdm_images
        .iter_mut()
        .map(|fdm| sys::SwapchainImageVulkanKHR {
            ty: sys::SwapchainImageVulkanKHR::TYPE,
            next: (&raw mut *fdm).cast(),
            image: 0,
        })
        .collect();

    let mut written = 0_u32;
    // SAFETY: `vk_images` has capacity `image_count`, and each element's `next` points into the
    // pinned `fdm_images` slice which is neither moved nor resized across this call.
    let enum_res = unsafe {
        (instance.fp().enumerate_swapchain_images)(
            handle.as_raw(),
            image_count,
            &mut written,
            vk_images.as_mut_ptr().cast(),
        )
    };
    if enum_res != sys::Result::SUCCESS || written == 0 {
        return Err(XrError::Runtime(format!(
            "xrEnumerateSwapchainImages (SwapchainImageFoveationVulkanFB) failed: {enum_res:?}"
        )));
    }
    let count = (written as usize).min(n);

    // Apply the initial foveation profile via `xrUpdateSwapchainFB`; if the runtime defers FDM
    // image population until after `xrUpdateSwapchainFB`, re-enumerate once to capture the handle.
    apply_foveation_profile(instance, session, &handle, level)?;
    if fdm_images[..count].iter().any(|f| f.image == 0) {
        let mut retry_written = 0_u32;
        // SAFETY: Same valid `vk_images` + `fdm_images` chain as above.
        let retry_res = unsafe {
            (instance.fp().enumerate_swapchain_images)(
                handle.as_raw(),
                image_count,
                &mut retry_written,
                vk_images.as_mut_ptr().cast(),
            )
        };
        if retry_res != sys::Result::SUCCESS || fdm_images[..count].iter().any(|f| f.image == 0) {
            return Err(XrError::Vulkan(format!(
                "runtime returned null SwapchainImageFoveationVulkanFB::image (count={count}, color0={:#x}, fdm0={}x{}, retry={retry_res:?})",
                vk_images[0].image, fdm_images[0].width, fdm_images[0].height
            )));
        }
    }

    let kind = ImageKind::color("relic-openxr-foveated-stereo-swapchain", wgpu_format);
    let mut images = Vec::with_capacity(count);
    let mut foveation = Vec::with_capacity(count);
    for (vk_img, fdm_img) in vk_images[..count].iter().zip(&fdm_images[..count]) {
        // SAFETY: the density map is a 2-layer `VK_FORMAT_R8G8_UNORM` image that the runtime
        // created on `device` for this swapchain. The runtime keeps it in
        // `VK_IMAGE_LAYOUT_FRAGMENT_DENSITY_MAP_OPTIMAL_EXT`, and `handle`, which owns it, is
        // dropped after the maps.
        let map = unsafe {
            device.create_vk_fragment_density_map(
                vk::Image::from_raw(fdm_img.image),
                &wgpu::VkFragmentDensityMapDesc {
                    format: vk::Format::R8G8_UNORM,
                    width: fdm_img.width,
                    height: fdm_img.height,
                    array_layers: 2,
                    view_flags: vk::ImageViewCreateFlags::default(),
                },
                None,
            )
        }
        .map_err(XrError::Vulkan)?;
        foveation.push(FoveationMap::from_vk(map).ok_or_else(|| {
            XrError::Vulkan(String::from("unexpected kind of fragment density map"))
        })?);
        images.push(kind.wrap_array(device, vk_img.image, [width, height]));
    }

    let (fdm_w, fdm_h) = (fdm_images[0].width, fdm_images[0].height);
    eprintln!(
        "relic-xr: XR_FB_foveation_vulkan enabled level={level:?} swapchain={width}x{height} fdm={fdm_w}x{fdm_h}"
    );

    Ok(StereoSwapchain::Array {
        images,
        foveation,
        handle,
        width,
        height,
    })
}

/// Updates `swapchain`'s active [`XrFoveationLevel`] profile via `xrCreateFoveationProfileFB` +
/// `xrUpdateSwapchainFB` when `is_foveated` is `true`.
pub(super) fn apply_foveation_level(
    instance: &openxr::Instance,
    session: &openxr::Session<openxr::Vulkan>,
    swapchain: &StereoSwapchain,
    is_foveated: bool,
    level: XrFoveationLevel,
) -> Result<bool, XrError> {
    if !is_foveated {
        return Ok(false);
    }
    let StereoSwapchain::Array { handle, .. } = swapchain else {
        return Ok(false);
    };
    apply_foveation_profile(instance, session, handle, level)?;
    Ok(true)
}

fn apply_foveation_profile(
    instance: &openxr::Instance,
    session: &openxr::Session<openxr::Vulkan>,
    swapchain: &openxr::Swapchain<openxr::Vulkan>,
    level: XrFoveationLevel,
) -> Result<(), XrError> {
    let (xr_level, vertical_offset) = map_foveation_level(level);
    let profile = session
        .create_foveation_profile(Some(openxr::FoveationLevelProfile {
            level: xr_level,
            vertical_offset,
            dynamic: openxr::FoveationDynamicFB::DISABLED,
        }))
        .map_err(|e| XrError::Runtime(format!("xrCreateFoveationProfileFB failed: {e}")))?;
    let update_ext = instance
        .exts()
        .fb_swapchain_update_state
        .as_ref()
        .ok_or_else(|| {
            XrError::UnsupportedExtension(String::from("XR_FB_swapchain_update_state"))
        })?;
    let state = sys::SwapchainStateFoveationFB {
        ty: sys::SwapchainStateFoveationFB::TYPE,
        next: ptr::null_mut(),
        flags: sys::SwapchainStateFoveationFlagsFB::EMPTY,
        profile: profile.as_raw(),
    };
    // SAFETY: `swapchain.as_raw()` is a live foveated `XrSwapchain`, `profile` remains alive across
    // `xrUpdateSwapchainFB`, and `SwapchainStateFoveationFB` satisfies `XrSwapchainStateBaseHeaderFB`.
    let res =
        unsafe { (update_ext.update_swapchain)(swapchain.as_raw(), (&raw const state).cast()) };
    if res != sys::Result::SUCCESS {
        return Err(XrError::Runtime(format!(
            "xrUpdateSwapchainFB (SwapchainStateFoveationFB) failed: {res:?}"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn foveation_level_mapping_matches_meta_openxr_profiles() {
        assert_eq!(
            map_foveation_level(XrFoveationLevel::Off),
            (openxr::FoveationLevelFB::NONE, 0.0)
        );
        assert_eq!(
            map_foveation_level(XrFoveationLevel::Low),
            (openxr::FoveationLevelFB::LOW, 0.0)
        );
        assert_eq!(
            map_foveation_level(XrFoveationLevel::Medium),
            (openxr::FoveationLevelFB::MEDIUM, 0.0)
        );
        assert_eq!(
            map_foveation_level(XrFoveationLevel::High),
            (openxr::FoveationLevelFB::HIGH, 0.0)
        );
        assert_eq!(
            map_foveation_level(XrFoveationLevel::HighTop),
            (openxr::FoveationLevelFB::HIGH, 5.0)
        );
    }
}
