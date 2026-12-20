//! Hardware Fixed Foveated Rendering (`XR_FB_foveation` + `XR_FB_foveation_configuration` +
//! `XR_FB_foveation_vulkan` + `XR_FB_swapchain_update_state` + `VK_EXT_fragment_density_map` /
//! `VK_EXT_fragment_density_map2`).
//!
//! The `wgpu-hal` Fragment Density Map attachment hook (`texture_from_raw_foveated` +
//! `set_foveated_multiview_formats`) is gated behind `#[cfg(feature = "openxr-foveation")]` so
//! default `--features openxr` builds compile cleanly against stock crates.io `wgpu-hal`.

#[cfg(feature = "openxr-foveation")]
use std::{ffi::CStr, ptr};

#[cfg(feature = "openxr-foveation")]
use ash::vk::{self, Handle};
#[cfg(feature = "openxr-foveation")]
use openxr::sys;

use super::vulkan::StereoSwapchain;
use crate::config::{XrConfig, XrError, XrFoveationLevel};

/// Queried `VK_EXT_fragment_density_map` / `VK_EXT_fragment_density_map2` capabilities on the
/// OpenXR `VkPhysicalDevice`.
#[cfg(feature = "openxr-foveation")]
#[derive(Clone, Copy, Debug)]
pub(super) struct VulkanFdmSupport {
    pub(super) dynamic: bool,
    pub(super) fdm2_ext: bool,
    pub(super) deferred: bool,
}

/// Maps [`XrFoveationLevel`] to OpenXR `(XrFoveationLevelFB, vertical_offset_degrees)`.
#[cfg(any(feature = "openxr-foveation", test))]
#[inline]
pub(super) const fn map_foveation_level(level: XrFoveationLevel) -> (openxr::FoveationLevelFB, f32) {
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
    #[cfg(not(feature = "openxr-foveation"))]
    {
        let _ = available;
        eprintln!(
            "relic-xr: XrConfig::foveation_level={:?} requested without `openxr-foveation` feature; falling back to Off",
            config.foveation_level
        );
        false
    }
    #[cfg(feature = "openxr-foveation")]
    {
        if config.samples > 1 {
            eprintln!(
                "relic-xr: skipping XR_FB_foveation_vulkan because MSAA samples={} > 1",
                config.samples
            );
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

/// Queries whether `vk_phys` supports `VK_EXT_fragment_density_map` (`fragmentDensityMap == 1`)
/// and optional `VK_EXT_fragment_density_map2` (`fragmentDensityMapDeferred`).
#[cfg(feature = "openxr-foveation")]
pub(super) fn query_vulkan_fdm_support(
    vk_instance: &ash::Instance,
    vk_phys: vk::PhysicalDevice,
) -> Option<VulkanFdmSupport> {
    // SAFETY: `vk_phys` is a valid `VkPhysicalDevice` belonging to `vk_instance`.
    let exts = unsafe { vk_instance.enumerate_device_extension_properties(vk_phys) }.ok()?;
    let has_ext = |wanted: &CStr| {
        exts.iter().any(|prop| {
            // SAFETY: Vulkan guarantees `extension_name` is a NUL-terminated C string.
            unsafe { CStr::from_ptr(prop.extension_name.as_ptr()) == wanted }
        })
    };
    if !has_ext(ash::ext::fragment_density_map::NAME) {
        return None;
    }
    let fdm2_ext = has_ext(ash::ext::fragment_density_map2::NAME);
    let mut fdm = vk::PhysicalDeviceFragmentDensityMapFeaturesEXT::default();
    let mut fdm2 = vk::PhysicalDeviceFragmentDensityMap2FeaturesEXT::default();
    let mut features2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut fdm);
    if fdm2_ext {
        features2 = features2.push_next(&mut fdm2);
    }
    // SAFETY: `vk_phys` belongs to Vulkan 1.1+ `vk_instance` and `fdm`/`fdm2` live for the call.
    unsafe { vk_instance.get_physical_device_features2(vk_phys, &mut features2) };
    (fdm.fragment_density_map != 0).then_some(VulkanFdmSupport {
        dynamic: fdm.fragment_density_map_dynamic != 0,
        fdm2_ext,
        deferred: fdm2_ext && fdm2.fragment_density_map_deferred != 0,
    })
}

/// Walks `VkDeviceCreateInfo::pNext` in-place to enable `fragment_density_map` (and
/// `fragment_density_map_deferred` if already chained). Returns `(patched_fdm, patched_fdm2)`.
#[cfg(feature = "openxr-foveation")]
pub(super) unsafe fn patch_fdm_in_pnext(
    p_next: *const std::ffi::c_void,
    support: VulkanFdmSupport,
) -> (bool, bool) {
    let (mut patched_fdm, mut patched_fdm2) = (false, false);
    let mut cur = p_next as *mut vk::BaseOutStructure<'_>;
    while !cur.is_null() {
        // SAFETY: Every node in `vk_dev_info.p_next` is a valid mutable Vulkan feature struct.
        let s_type = unsafe { (*cur).s_type };
        if s_type == vk::StructureType::PHYSICAL_DEVICE_FRAGMENT_DENSITY_MAP_FEATURES_EXT {
            // SAFETY: `s_type` uniquely identifies `VkPhysicalDeviceFragmentDensityMapFeaturesEXT`.
            unsafe {
                let node = &mut *cur.cast::<vk::PhysicalDeviceFragmentDensityMapFeaturesEXT<'_>>();
                node.fragment_density_map = vk::TRUE;
                if support.dynamic {
                    node.fragment_density_map_dynamic = vk::TRUE;
                }
            }
            patched_fdm = true;
        } else if s_type == vk::StructureType::PHYSICAL_DEVICE_FRAGMENT_DENSITY_MAP_2_FEATURES_EXT {
            // SAFETY: `s_type` uniquely identifies `VkPhysicalDeviceFragmentDensityMap2FeaturesEXT`.
            unsafe {
                let node =
                    &mut *cur.cast::<vk::PhysicalDeviceFragmentDensityMap2FeaturesEXT<'_>>();
                if support.deferred {
                    node.fragment_density_map_deferred = vk::TRUE;
                }
            }
            patched_fdm2 = true;
        }
        // SAFETY: `cur` is a valid `BaseOutStructure` pointer in the `pNext` chain.
        cur = unsafe { (*cur).p_next };
    }
    (patched_fdm, patched_fdm2)
}

/// Allocates a 2-layer `D2Array` OpenXR color swapchain with
/// `XR_SWAPCHAIN_CREATE_FOVEATION_FRAGMENT_DENSITY_MAP_BIT_FB` and
/// `XR_SWAPCHAIN_USAGE_SAMPLED_BIT | XR_SWAPCHAIN_USAGE_COLOR_ATTACHMENT_BIT` (required by Meta
/// Horizon OS so TimeWarp can sample `VK_IMAGE_CREATE_SUBSAMPLED_BIT_EXT` swapchain images via a
/// subsampled sampler), enumerates each image's `XrSwapchainImageFoveationVulkanFB` density-map
/// `VkImage`, applies `level`, creates a matching 2-layer `VK_FORMAT_R8G8_UNORM` `VkImageView`,
/// and binds it onto the `wgpu-hal` texture via `texture_from_raw_foveated`.
#[cfg(feature = "openxr-foveation")]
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
    let label = "relic-openxr-foveated-stereo-swapchain";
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

    let size = wgpu::Extent3d {
        width,
        height,
        depth_or_array_layers: 2,
    };
    let hal_desc = wgpu_hal::TextureDescriptor {
        label: Some(label),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu_format,
        usage: wgpu::TextureUses::COLOR_TARGET,
        memory_flags: wgpu_hal::MemoryFlags::empty(),
        view_formats: Vec::new(),
    };
    let wgpu_desc = wgpu::TextureDescriptor {
        label: Some(label),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu_format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    };
    let fdm_vk_format = vk::Format::R8G8_UNORM;

    let mut textures = Vec::with_capacity(count);
    let mut left_views = Vec::with_capacity(count);
    let mut right_views = Vec::with_capacity(count);
    let mut array_views = Vec::with_capacity(count);

    for (vk_img, fdm_img) in vk_images[..count].iter().zip(&fdm_images[..count]) {
        let color_vk_image = vk::Image::from_raw(vk_img.image);
        let fdm_vk_image = vk::Image::from_raw(fdm_img.image);
        let view_info = vk::ImageViewCreateInfo::default()
            .image(fdm_vk_image)
            .view_type(vk::ImageViewType::TYPE_2D_ARRAY)
            .format(fdm_vk_format)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 2,
            });
        // SAFETY: `device` is our Vulkan `wgpu::Device`, `fdm_vk_image` is a 2-layer
        // `VK_FORMAT_R8G8_UNORM` image owned by `handle`, and `drop_callback` destroys `fdm_view`
        // before `DeviceShared` destroys the `VkDevice`, without touching OpenXR's `VkImage`s.
        let hal_tex = unsafe {
            let hal_dev = device
                .as_hal::<wgpu_hal::api::Vulkan>()
                .ok_or_else(|| XrError::Vulkan(String::from("expected Vulkan wgpu::Device")))?;
            let fdm_view = hal_dev
                .raw_device()
                .create_image_view(&view_info, None)
                .map_err(|e| XrError::Vulkan(format!("create FDM VkImageView failed: {e}")))?;
            let raw_dev = hal_dev.raw_device().clone();
            hal_dev.texture_from_raw_foveated(
                color_vk_image,
                &hal_desc,
                Some(Box::new(move || {
                    raw_dev.destroy_image_view(fdm_view, None);
                })),
                wgpu_hal::vulkan::TextureMemory::External,
                fdm_view,
                fdm_vk_format,
            )
        };
        // SAFETY: `hal_tex` matches `wgpu_desc` and acquired swapchain images arrive in
        // `COLOR_ATTACHMENT_OPTIMAL` (`COLOR_TARGET`).
        let tex = unsafe {
            device.create_texture_from_hal::<wgpu_hal::api::Vulkan>(
                hal_tex,
                &wgpu_desc,
                wgpu::TextureUses::COLOR_TARGET,
            )
        };
        let left_view = tex.create_view(&wgpu::TextureViewDescriptor {
            label: Some("relic-openxr-left-eye-view"),
            dimension: Some(wgpu::TextureViewDimension::D2),
            base_array_layer: 0,
            array_layer_count: Some(1),
            ..Default::default()
        });
        let right_view = tex.create_view(&wgpu::TextureViewDescriptor {
            label: Some("relic-openxr-right-eye-view"),
            dimension: Some(wgpu::TextureViewDimension::D2),
            base_array_layer: 1,
            array_layer_count: Some(1),
            ..Default::default()
        });
        let array_view = tex.create_view(&wgpu::TextureViewDescriptor {
            label: Some("relic-openxr-foveated-stereo-array-view"),
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            base_array_layer: 0,
            array_layer_count: Some(2),
            ..Default::default()
        });
        textures.push(tex);
        left_views.push(left_view);
        right_views.push(right_view);
        array_views.push(array_view);
    }

    // SAFETY: `device` is our Vulkan `wgpu::Device`. Setting `(vk_format, R8G8_UNORM)` before any
    // multiview depth textures or render pipelines are built ensures `wgpu-hal` marks the 2-layer
    // multiview depth buffer `SUBSAMPLED_EXT` and compiles multiview color pipelines against a
    // matching `VkRenderPassFragmentDensityMapCreateInfoEXT` render pass.
    unsafe {
        if let Some(hal_dev) = device.as_hal::<wgpu_hal::api::Vulkan>() {
            hal_dev.set_foveated_multiview_formats(Some((vk_format, fdm_vk_format)));
        }
    }

    let (fdm_w, fdm_h) = (fdm_images[0].width, fdm_images[0].height);
    eprintln!(
        "relic-xr: XR_FB_foveation_vulkan enabled level={level:?} swapchain={width}x{height} fdm={fdm_w}x{fdm_h}"
    );

    Ok(StereoSwapchain::Array {
        handle,
        _textures: textures,
        left_views,
        right_views,
        array_views,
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
    #[cfg(not(feature = "openxr-foveation"))]
    {
        let _ = (instance, session, swapchain, is_foveated, level);
        Ok(false)
    }
    #[cfg(feature = "openxr-foveation")]
    {
        if !is_foveated {
            return Ok(false);
        }
        let StereoSwapchain::Array { handle, .. } = swapchain else {
            return Ok(false);
        };
        apply_foveation_profile(instance, session, handle, level)?;
        Ok(true)
    }
}

#[cfg(feature = "openxr-foveation")]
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
