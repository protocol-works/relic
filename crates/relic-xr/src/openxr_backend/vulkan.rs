//! Shared `XR_KHR_vulkan_enable2` + `wgpu-hal` Vulkan device setup and zero-copy `XrSwapchain`
//! `VkImage` wrapping into [`wgpu::Texture`] / [`wgpu::TextureView`] handles.

use std::ffi::{CStr, CString};

use ash::vk::{self, Handle};
use relic_render::{StereoSwapchainAttachments, StereoTarget, TargetFormats};

use crate::config::{XrBlendMode, XrConfig, XrError, XrReferenceSpace, sanitize_sub_extent};

pub(super) struct EyeSwapchain {
    pub(super) handle: openxr::Swapchain<openxr::Vulkan>,
    pub(super) _textures: Vec<wgpu::Texture>,
    pub(super) views: Vec<wgpu::TextureView>,
    pub(super) width: u32,
    pub(super) height: u32,
}

/// Stereo swapchain backing an [`crate::OpenXrBackend`]: prefers a single 2-layer `D2Array`
/// swapchain (`array_size = 2`) for single acquire/wait/release and future `VK_KHR_multiview`,
/// falling back to a pair of single-layer swapchains if eye extents differ or a runtime rejects
/// `array_size = 2`.
pub(super) enum StereoSwapchain {
    Array {
        handle: openxr::Swapchain<openxr::Vulkan>,
        _textures: Vec<wgpu::Texture>,
        left_views: Vec<wgpu::TextureView>,
        right_views: Vec<wgpu::TextureView>,
        array_views: Vec<wgpu::TextureView>,
        width: u32,
        height: u32,
    },
    Pair([EyeSwapchain; 2]),
}

impl StereoSwapchain {
    #[inline]
    pub(super) fn eye_extent(&self) -> [u32; 2] {
        match self {
            Self::Array { width, height, .. } => [*width, *height],
            Self::Pair([left, _]) => [left.width, left.height],
        }
    }

    #[inline]
    pub(super) const fn is_array(&self) -> bool {
        matches!(self, Self::Array { .. })
    }

    pub(super) fn render_eyes(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        attachments: &StereoSwapchainAttachments,
        quads: &mut [super::quad::QuadSwapchain],
        record: &mut dyn FnMut(
            &wgpu::Device,
            &wgpu::Queue,
            &mut wgpu::CommandEncoder,
            StereoTarget<'_>,
        ),
    ) -> Result<(), XrError> {
        match self {
            Self::Array {
                handle,
                left_views,
                right_views,
                ..
            } => {
                let idx = handle.acquire_image().map_err(runtime_err)? as usize;
                handle
                    .wait_image(openxr::Duration::INFINITE)
                    .map_err(runtime_err)?;
                let mut submitted = false;
                let render_res = (|| -> Result<(), XrError> {
                    let left_view = left_views.get(idx).ok_or_else(|| {
                        XrError::Runtime(String::from("stereo swapchain index out of bounds"))
                    })?;
                    let right_view = right_views.get(idx).ok_or_else(|| {
                        XrError::Runtime(String::from("stereo swapchain index out of bounds"))
                    })?;
                    let stereo_target = attachments.targets(left_view, right_view);
                    let mut encoder =
                        device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("relic-openxr-stereo-frame"),
                        });
                    record(device, queue, &mut encoder, stereo_target);
                    super::quad::encode_pending_layout_syncs(quads, &mut encoder);
                    queue.submit([encoder.finish()]);
                    submitted = true;
                    Ok(())
                })();
                let release = handle.release_image();
                let quad_release = if submitted {
                    super::quad::release_pending_images(quads)
                } else {
                    super::quad::flush_pending_standalone(device, queue, quads)
                };
                render_res?;
                release.map_err(runtime_err)?;
                quad_release?;
                Ok(())
            }
            Self::Pair([left, right]) => {
                let left_idx = left.handle.acquire_image().map_err(runtime_err)? as usize;
                left.handle
                    .wait_image(openxr::Duration::INFINITE)
                    .map_err(runtime_err)?;
                let right_idx = right.handle.acquire_image().map_err(runtime_err)? as usize;
                right
                    .handle
                    .wait_image(openxr::Duration::INFINITE)
                    .map_err(runtime_err)?;
                let mut submitted = false;
                let render_res = (|| -> Result<(), XrError> {
                    let left_view = left.views.get(left_idx).ok_or_else(|| {
                        XrError::Runtime(String::from("left swapchain index out of bounds"))
                    })?;
                    let right_view = right.views.get(right_idx).ok_or_else(|| {
                        XrError::Runtime(String::from("right swapchain index out of bounds"))
                    })?;
                    let stereo_target = attachments.targets(left_view, right_view);
                    let mut encoder =
                        device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("relic-openxr-stereo-frame"),
                        });
                    record(device, queue, &mut encoder, stereo_target);
                    super::quad::encode_pending_layout_syncs(quads, &mut encoder);
                    queue.submit([encoder.finish()]);
                    submitted = true;
                    Ok(())
                })();
                let release_left = left.handle.release_image();
                let release_right = right.handle.release_image();
                let quad_release = if submitted {
                    super::quad::release_pending_images(quads)
                } else {
                    super::quad::flush_pending_standalone(device, queue, quads)
                };
                render_res?;
                release_left.map_err(runtime_err)?;
                release_right.map_err(runtime_err)?;
                quad_release?;
                Ok(())
            }
        }
    }

    pub(super) fn render_multiview(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        quads: &mut [super::quad::QuadSwapchain],
        record: &mut dyn FnMut(
            &wgpu::Device,
            &wgpu::Queue,
            &mut wgpu::CommandEncoder,
            &wgpu::TextureView,
        ),
    ) -> Result<(), XrError> {
        let Self::Array {
            handle,
            array_views,
            ..
        } = self
        else {
            super::quad::flush_pending_standalone(device, queue, quads)?;
            return Err(XrError::Runtime(String::from(
                "multiview rendering requires a 2-layer array swapchain",
            )));
        };
        let idx = handle.acquire_image().map_err(runtime_err)? as usize;
        handle
            .wait_image(openxr::Duration::INFINITE)
            .map_err(runtime_err)?;
        let mut submitted = false;
        let render_res = (|| -> Result<(), XrError> {
            let array_view = array_views.get(idx).ok_or_else(|| {
                XrError::Runtime(String::from("stereo array swapchain index out of bounds"))
            })?;
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("relic-openxr-multiview-frame"),
            });
            record(device, queue, &mut encoder, array_view);
            super::quad::encode_pending_layout_syncs(quads, &mut encoder);
            queue.submit([encoder.finish()]);
            submitted = true;
            Ok(())
        })();
        let release = handle.release_image();
        let quad_release = if submitted {
            super::quad::release_pending_images(quads)
        } else {
            super::quad::flush_pending_standalone(device, queue, quads)
        };
        render_res?;
        release.map_err(runtime_err)?;
        quad_release?;
        Ok(())
    }

    pub(super) fn projection_views<'a>(
        &'a self,
        raw_views: &[openxr::View; 2],
        sub_extent: Option<[u32; 2]>,
    ) -> [openxr::CompositionLayerProjectionView<'a, openxr::Vulkan>; 2] {
        let rect = |width: u32, height: u32| openxr::Rect2Di {
            offset: openxr::Offset2Di { x: 0, y: 0 },
            extent: openxr::Extent2Di {
                width: width as i32,
                height: height as i32,
            },
        };
        match self {
            Self::Array {
                handle,
                width,
                height,
                ..
            } => {
                let [sub_w, sub_h] = sanitize_sub_extent(sub_extent, [*width, *height]);
                let r = rect(sub_w, sub_h);
                [
                    openxr::CompositionLayerProjectionView::new()
                        .pose(raw_views[0].pose)
                        .fov(raw_views[0].fov)
                        .sub_image(
                            openxr::SwapchainSubImage::new()
                                .swapchain(handle)
                                .image_array_index(0)
                                .image_rect(r),
                        ),
                    openxr::CompositionLayerProjectionView::new()
                        .pose(raw_views[1].pose)
                        .fov(raw_views[1].fov)
                        .sub_image(
                            openxr::SwapchainSubImage::new()
                                .swapchain(handle)
                                .image_array_index(1)
                                .image_rect(r),
                        ),
                ]
            }
            Self::Pair([left, right]) => {
                let [lw, lh] = sanitize_sub_extent(sub_extent, [left.width, left.height]);
                let [rw, rh] = sanitize_sub_extent(sub_extent, [right.width, right.height]);
                [
                    openxr::CompositionLayerProjectionView::new()
                        .pose(raw_views[0].pose)
                        .fov(raw_views[0].fov)
                        .sub_image(
                            openxr::SwapchainSubImage::new()
                                .swapchain(&left.handle)
                                .image_array_index(0)
                                .image_rect(rect(lw, lh)),
                        ),
                    openxr::CompositionLayerProjectionView::new()
                        .pose(raw_views[1].pose)
                        .fov(raw_views[1].fov)
                        .sub_image(
                            openxr::SwapchainSubImage::new()
                                .swapchain(&right.handle)
                                .image_array_index(0)
                                .image_rect(rect(rw, rh)),
                        ),
                ]
            }
        }
    }
}

#[inline]
fn runtime_err(err: impl std::fmt::Display) -> XrError {
    XrError::Runtime(err.to_string())
}

pub(super) struct SharedVulkanDevice {
    pub(super) wgpu_instance: wgpu::Instance,
    pub(super) wgpu_adapter: wgpu::Adapter,
    pub(super) device: wgpu::Device,
    pub(super) queue: wgpu::Queue,
    pub(super) vk_instance_raw: u64,
    pub(super) vk_phys_raw: u64,
    pub(super) vk_device_raw: u64,
    pub(super) queue_family_index: u32,
    pub(super) vulkan_fdm_enabled: bool,
}

pub(super) fn init_shared_vulkan_wgpu(
    xr_instance: &openxr::Instance,
    system: openxr::SystemId,
    config: &XrConfig,
    target_vk_version: u32,
    want_vulkan_fdm: bool,
) -> Result<SharedVulkanDevice, XrError> {
    // SAFETY: Dynamically loads the system Vulkan loader (`libvulkan` / `vulkan-1.dll`).
    let vk_entry = unsafe { ash::Entry::load() }.map_err(|e| XrError::Vulkan(e.to_string()))?;
    let app_name_c =
        CString::new(config.app_name.as_bytes()).unwrap_or_else(|_| CString::default());
    let engine_name_c = CString::new("Relic").unwrap_or_else(|_| CString::default());
    let instance_flags = wgpu::InstanceFlags::empty();

    let desired_instance_exts = wgpu_hal::vulkan::Instance::desired_extensions(
        &vk_entry,
        target_vk_version,
        instance_flags,
    )
    .map_err(|e| XrError::Vulkan(e.to_string()))?;
    let instance_ext_ptrs: Vec<*const std::ffi::c_char> =
        desired_instance_exts.iter().map(|s| s.as_ptr()).collect();

    let vk_app_info = vk::ApplicationInfo::default()
        .application_name(&app_name_c)
        .application_version(config.app_version)
        .engine_name(&engine_name_c)
        .engine_version(1)
        .api_version(target_vk_version);
    let vk_instance_info = vk::InstanceCreateInfo::default()
        .application_info(&vk_app_info)
        .enabled_extension_names(&instance_ext_ptrs);

    // SAFETY: Forwards `vkGetInstanceProcAddr` and valid `VkInstanceCreateInfo` to
    // `xrCreateVulkanInstanceKHR`, which merges OpenXR's required instance extensions.
    let vk_instance_handle = unsafe {
        #[expect(
            clippy::missing_transmute_annotations,
            reason = "ash PFN_vkGetInstanceProcAddr and openxr VkGetInstanceProcAddr have identical C ABI"
        )]
        let get_proc = std::mem::transmute(vk_entry.static_fn().get_instance_proc_addr);
        xr_instance
            .create_vulkan_instance(system, get_proc, (&raw const vk_instance_info).cast())
            .map_err(|e| XrError::Runtime(e.to_string()))?
            .map_err(|vk_res| {
                XrError::Vulkan(format!(
                    "xrCreateVulkanInstanceKHR failed: {:?}",
                    vk::Result::from_raw(vk_res)
                ))
            })?
    };
    let vk_instance_raw = vk_instance_handle as u64;
    // SAFETY: `vk_instance_raw` is a live `VkInstance` created from `vk_entry`.
    let vk_instance = unsafe {
        ash::Instance::load(
            vk_entry.static_fn(),
            vk::Instance::from_raw(vk_instance_raw),
        )
    };

    // SAFETY: `vk_instance` was created with `target_vk_version` and `desired_instance_exts`;
    // `None` drop callback transfers teardown ownership cleanly to `wgpu-hal`.
    let hal_instance = unsafe {
        wgpu_hal::vulkan::Instance::from_raw(
            vk_entry.clone(),
            vk_instance.clone(),
            target_vk_version,
            0,
            None,
            desired_instance_exts,
            instance_flags,
            wgpu::MemoryBudgetThresholds::default(),
            false,
            None,
        )
    }
    .map_err(|e| XrError::Vulkan(e.to_string()))?;

    // SAFETY: `vk_instance` was created via `xrCreateVulkanInstanceKHR` for `system`.
    let vk_phys_ptr = unsafe {
        xr_instance.vulkan_graphics_device(system, vk_instance.handle().as_raw() as *const _)
    }
    .map_err(|e| XrError::Runtime(e.to_string()))?;
    let vk_phys_raw = vk_phys_ptr as u64;
    let vk_phys = vk::PhysicalDevice::from_raw(vk_phys_raw);

    let mut hal_exposed = hal_instance
        .expose_adapter(vk_phys)
        .ok_or_else(|| XrError::Vulkan(String::from("wgpu-hal refused OpenXR VkPhysicalDevice")))?;

    // SAFETY: `vk_phys` is a valid physical device belonging to `vk_instance`.
    let queue_families =
        unsafe { vk_instance.get_physical_device_queue_family_properties(vk_phys) };
    let queue_family_index = queue_families
        .iter()
        .position(|q| q.queue_flags.contains(vk::QueueFlags::GRAPHICS))
        .ok_or_else(|| XrError::Vulkan(String::from("no Vulkan GRAPHICS queue family found")))?
        as u32;

    let wanted_features = config.optional_features
        | if config.optional_features.contains(wgpu::Features::MULTIVIEW) || config.samples > 1 {
            wgpu::Features::MULTISAMPLE_ARRAY
                | wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES
        } else {
            wgpu::Features::empty()
        };
    let base_features = wanted_features & hal_exposed.features;
    let unlock_alu_f16 = config
        .optional_features
        .contains(wgpu::Features::SHADER_F16)
        && !base_features.contains(wgpu::Features::SHADER_F16)
        && supports_alu_f16(&vk_instance, vk_phys);
    let mut enabled_dev_exts = hal_exposed
        .adapter
        .required_device_extensions(base_features);
    if unlock_alu_f16 {
        for ext in [
            ash::khr::shader_float16_int8::NAME,
            ash::khr::_16bit_storage::NAME,
        ] {
            if !enabled_dev_exts.contains(&ext) {
                enabled_dev_exts.push(ext);
            }
        }
    }
    #[cfg(feature = "openxr-foveation")]
    let fdm_support = if want_vulkan_fdm {
        super::foveation::query_vulkan_fdm_support(&vk_instance, vk_phys)
    } else {
        None
    };
    #[cfg(feature = "openxr-foveation")]
    if let Some(sup) = fdm_support {
        if !enabled_dev_exts.contains(&ash::ext::fragment_density_map::NAME) {
            enabled_dev_exts.push(ash::ext::fragment_density_map::NAME);
        }
        if sup.fdm2_ext && !enabled_dev_exts.contains(&ash::ext::fragment_density_map2::NAME) {
            enabled_dev_exts.push(ash::ext::fragment_density_map2::NAME);
        }
    }
    #[cfg(not(feature = "openxr-foveation"))]
    let _ = want_vulkan_fdm;
    let dev_ext_ptrs: Vec<*const std::ffi::c_char> =
        enabled_dev_exts.iter().map(|s| s.as_ptr()).collect();
    let mut phd_features = hal_exposed
        .adapter
        .physical_device_features(&enabled_dev_exts, base_features);

    let queue_priorities = [1.0_f32];
    let queue_infos = [vk::DeviceQueueCreateInfo::default()
        .queue_family_index(queue_family_index)
        .queue_priorities(&queue_priorities)];
    let base_dev_info = vk::DeviceCreateInfo::default()
        .queue_create_infos(&queue_infos)
        .enabled_extension_names(&dev_ext_ptrs);
    let mut vk_dev_info = phd_features.add_to_device_create(base_dev_info);
    let mut extra_f16_i8 =
        vk::PhysicalDeviceShaderFloat16Int8Features::default().shader_float16(true);
    let mut extra_16bit =
        vk::PhysicalDevice16BitStorageFeatures::default().storage_buffer16_bit_access(true);
    if unlock_alu_f16 {
        // SAFETY: `vk_dev_info.p_next` points to `phd_features`'s mutable Vulkan feature structs;
        // updating existing nodes in-place avoids duplicate `pNext` structure types.
        let (patched_f16, patched_16bit) = unsafe { patch_f16_in_pnext(vk_dev_info.p_next) };
        if !patched_f16 {
            vk_dev_info = vk_dev_info.push_next(&mut extra_f16_i8);
        }
        if !patched_16bit {
            vk_dev_info = vk_dev_info.push_next(&mut extra_16bit);
        }
    }
    #[cfg(feature = "openxr-foveation")]
    let mut extra_fdm = vk::PhysicalDeviceFragmentDensityMapFeaturesEXT::default();
    #[cfg(feature = "openxr-foveation")]
    let mut extra_fdm2 = vk::PhysicalDeviceFragmentDensityMap2FeaturesEXT::default();
    #[cfg(feature = "openxr-foveation")]
    if let Some(sup) = fdm_support {
        // SAFETY: `vk_dev_info.p_next` points to mutable Vulkan feature structs in scope.
        let (patched_fdm, patched_fdm2) =
            unsafe { super::foveation::patch_fdm_in_pnext(vk_dev_info.p_next, sup) };
        if !patched_fdm {
            extra_fdm = extra_fdm
                .fragment_density_map(true)
                .fragment_density_map_dynamic(sup.dynamic);
            vk_dev_info = vk_dev_info.push_next(&mut extra_fdm);
        }
        if sup.fdm2_ext && !patched_fdm2 {
            extra_fdm2.fragment_density_map_deferred = vk::Bool32::from(sup.deferred);
            vk_dev_info = vk_dev_info.push_next(&mut extra_fdm2);
        }
    }

    // SAFETY: Forwards `vkGetInstanceProcAddr`, `vk_phys`, and `vk_dev_info` to
    // `xrCreateVulkanDeviceKHR`, which merges OpenXR's required device extensions.
    let vk_device_ptr = unsafe {
        #[expect(
            clippy::missing_transmute_annotations,
            reason = "ash PFN_vkGetInstanceProcAddr and openxr VkGetInstanceProcAddr have identical C ABI"
        )]
        let get_proc = std::mem::transmute(vk_entry.static_fn().get_instance_proc_addr);
        xr_instance
            .create_vulkan_device(
                system,
                get_proc,
                vk_phys.as_raw() as *const _,
                (&raw const vk_dev_info).cast(),
            )
            .map_err(|e| XrError::Runtime(e.to_string()))?
            .map_err(|vk_res| {
                XrError::Vulkan(format!(
                    "xrCreateVulkanDeviceKHR failed: {:?}",
                    vk::Result::from_raw(vk_res)
                ))
            })?
    };
    let mut features = base_features;
    if unlock_alu_f16 {
        hal_exposed.features |= wgpu::Features::SHADER_F16;
        features |= wgpu::Features::SHADER_F16;
        eprintln!(
            "relic-xr: unlocked SHADER_F16 (shaderFloat16 + storageBuffer16BitAccess without uniform16)"
        );
    }
    let vk_device_raw = vk_device_ptr as u64;
    // SAFETY: `vk_device_raw` is a live `VkDevice` created from `vk_instance` and `vk_phys`.
    let vk_device =
        unsafe { ash::Device::load(vk_instance.fp_v1_0(), vk::Device::from_raw(vk_device_raw)) };

    let mut limits = wgpu::Limits::downlevel_defaults()
        .using_resolution(hal_exposed.capabilities.limits.clone());
    if features.contains(wgpu::Features::MULTIVIEW) {
        limits.max_multiview_view_count = hal_exposed.capabilities.limits.max_multiview_view_count;
    }
    let mem_hints = wgpu::MemoryHints::Performance;
    // SAFETY: `vk_device` was created from `hal_exposed.adapter` with `enabled_dev_exts`,
    // `phd_features`, and `queue_family_index`.
    let hal_open_device = unsafe {
        hal_exposed.adapter.device_from_raw(
            vk_device,
            None,
            &enabled_dev_exts,
            features,
            &limits,
            &mem_hints,
            queue_family_index,
            0,
        )
    }
    .map_err(|e| XrError::Vulkan(e.to_string()))?;

    // SAFETY: `hal_instance`, `hal_exposed`, and `hal_open_device` form a matched `wgpu-hal`
    // Vulkan hierarchy.
    let (wgpu_instance, wgpu_adapter, device, queue) = unsafe {
        let inst = wgpu::Instance::from_hal::<wgpu_hal::api::Vulkan>(hal_instance);
        let adapter = inst.create_adapter_from_hal(hal_exposed);
        let (dev, q) = adapter
            .create_device_from_hal(
                hal_open_device,
                &wgpu::DeviceDescriptor {
                    label: Some("relic-openxr-vulkan-device"),
                    required_features: features,
                    required_limits: limits,
                    memory_hints: mem_hints,
                    ..Default::default()
                },
            )
            .map_err(|e| XrError::Vulkan(e.to_string()))?;
        (inst, adapter, dev, q)
    };

    #[cfg(feature = "openxr-foveation")]
    let vulkan_fdm_enabled = fdm_support.is_some();
    #[cfg(not(feature = "openxr-foveation"))]
    let vulkan_fdm_enabled = false;

    Ok(SharedVulkanDevice {
        wgpu_instance,
        wgpu_adapter,
        device,
        queue,
        vk_instance_raw,
        vk_phys_raw,
        vk_device_raw,
        queue_family_index,
        vulkan_fdm_enabled,
    })
}

pub(super) fn select_blend_mode(
    instance: &openxr::Instance,
    system: openxr::SystemId,
    wanted: XrBlendMode,
) -> Result<openxr::EnvironmentBlendMode, XrError> {
    let modes = instance
        .enumerate_environment_blend_modes(system, openxr::ViewConfigurationType::PRIMARY_STEREO)
        .map_err(|e| XrError::Runtime(e.to_string()))?;
    let target = match wanted {
        XrBlendMode::Opaque => openxr::EnvironmentBlendMode::OPAQUE,
        XrBlendMode::Additive => openxr::EnvironmentBlendMode::ADDITIVE,
        XrBlendMode::AlphaBlend => openxr::EnvironmentBlendMode::ALPHA_BLEND,
    };
    if modes.contains(&target) {
        Ok(target)
    } else {
        modes
            .first()
            .copied()
            .ok_or_else(|| XrError::Runtime(String::from("runtime reported zero blend modes")))
    }
}

pub(super) fn create_reference_space(
    session: &openxr::Session<openxr::Vulkan>,
    wanted: XrReferenceSpace,
) -> Result<openxr::Space, XrError> {
    let identity = openxr::Posef::IDENTITY;
    if wanted == XrReferenceSpace::Stage
        && let Ok(stage) =
            session.create_reference_space(openxr::ReferenceSpaceType::STAGE, identity)
    {
        return Ok(stage);
    }
    session
        .create_reference_space(openxr::ReferenceSpaceType::LOCAL, identity)
        .map_err(|e| XrError::Runtime(e.to_string()))
}

pub(super) fn select_swapchain_format(
    session: &openxr::Session<openxr::Vulkan>,
) -> Result<(vk::Format, wgpu::TextureFormat), XrError> {
    let formats = session
        .enumerate_swapchain_formats()
        .map_err(|e| XrError::Runtime(e.to_string()))?;
    let candidates = [
        (
            vk::Format::R8G8B8A8_SRGB,
            wgpu::TextureFormat::Rgba8UnormSrgb,
        ),
        (
            vk::Format::B8G8R8A8_SRGB,
            wgpu::TextureFormat::Bgra8UnormSrgb,
        ),
        (vk::Format::R8G8B8A8_UNORM, wgpu::TextureFormat::Rgba8Unorm),
        (vk::Format::B8G8R8A8_UNORM, wgpu::TextureFormat::Bgra8Unorm),
    ];
    for (vk_fmt, wgpu_fmt) in candidates {
        if formats.contains(&(vk_fmt.as_raw() as u32)) {
            return Ok((vk_fmt, wgpu_fmt));
        }
    }
    Err(XrError::Vulkan(format!(
        "OpenXR runtime offered no compatible RGBA8/BGRA8 swapchain format: {formats:?}"
    )))
}

pub(super) fn create_stereo_swapchain(
    session: &openxr::Session<openxr::Vulkan>,
    device: &wgpu::Device,
    vk_format: vk::Format,
    wgpu_format: wgpu::TextureFormat,
    left_extent: (u32, u32),
    right_extent: (u32, u32),
) -> Result<StereoSwapchain, XrError> {
    if left_extent == right_extent
        && let Ok(array_swap) = create_array_swapchain(
            session,
            device,
            vk_format,
            wgpu_format,
            left_extent.0,
            left_extent.1,
        )
    {
        return Ok(array_swap);
    }
    let left_swap = create_eye_swapchain(
        session,
        device,
        vk_format,
        wgpu_format,
        left_extent.0,
        left_extent.1,
        "relic-openxr-left-swapchain",
    )?;
    let right_swap = create_eye_swapchain(
        session,
        device,
        vk_format,
        wgpu_format,
        right_extent.0,
        right_extent.1,
        "relic-openxr-right-swapchain",
    )?;
    Ok(StereoSwapchain::Pair([left_swap, right_swap]))
}

pub(super) fn wrap_swapchain_image_with_use(
    device: &wgpu::Device,
    raw_img: u64,
    hal_desc: &wgpu_hal::TextureDescriptor<'_>,
    wgpu_desc: &wgpu::TextureDescriptor<'_>,
    initial_use: wgpu::TextureUses,
) -> Result<wgpu::Texture, XrError> {
    let vk_image = vk::Image::from_raw(raw_img);
    // SAFETY: `device` is our Vulkan `wgpu::Device`, and `vk_image` is owned by the OpenXR
    // `XrSwapchain`, which outlives the returned `wgpu::Texture`. Passing `Some(Box::new(|| {}))`
    // + `TextureMemory::External` ensures `wgpu-hal` never destroys OpenXR's `VkImage`.
    let hal_tex = unsafe {
        let hal_dev = device
            .as_hal::<wgpu_hal::api::Vulkan>()
            .ok_or_else(|| XrError::Vulkan(String::from("expected Vulkan wgpu::Device")))?;
        hal_dev.texture_from_raw(
            vk_image,
            hal_desc,
            Some(Box::new(|| {})),
            wgpu_hal::vulkan::TextureMemory::External,
        )
    };
    // SAFETY: `hal_tex` matches `wgpu_desc` and OpenXR delivers acquired swapchain images in
    // the layout corresponding to `initial_use` (`COLOR_TARGET` or `DEPTH_STENCIL_WRITE`).
    Ok(unsafe {
        device.create_texture_from_hal::<wgpu_hal::api::Vulkan>(hal_tex, wgpu_desc, initial_use)
    })
}

fn wrap_swapchain_image(
    device: &wgpu::Device,
    raw_img: u64,
    hal_desc: &wgpu_hal::TextureDescriptor<'_>,
    wgpu_desc: &wgpu::TextureDescriptor<'_>,
) -> Result<wgpu::Texture, XrError> {
    wrap_swapchain_image_with_use(
        device,
        raw_img,
        hal_desc,
        wgpu_desc,
        wgpu::TextureUses::COLOR_TARGET,
    )
}

fn create_array_swapchain(
    session: &openxr::Session<openxr::Vulkan>,
    device: &wgpu::Device,
    vk_format: vk::Format,
    wgpu_format: wgpu::TextureFormat,
    width: u32,
    height: u32,
) -> Result<StereoSwapchain, XrError> {
    let label = "relic-openxr-stereo-swapchain";
    let handle = session
        .create_swapchain(&openxr::SwapchainCreateInfo {
            create_flags: openxr::SwapchainCreateFlags::EMPTY,
            usage_flags: openxr::SwapchainUsageFlags::COLOR_ATTACHMENT,
            format: vk_format.as_raw() as u32,
            sample_count: 1,
            width,
            height,
            face_count: 1,
            array_size: 2,
            mip_count: 1,
        })
        .map_err(|e| XrError::Runtime(e.to_string()))?;
    let raw_images = handle
        .enumerate_images()
        .map_err(|e| XrError::Runtime(e.to_string()))?;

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

    let mut textures = Vec::with_capacity(raw_images.len());
    let mut left_views = Vec::with_capacity(raw_images.len());
    let mut right_views = Vec::with_capacity(raw_images.len());
    let mut array_views = Vec::with_capacity(raw_images.len());
    for raw_img in raw_images {
        let tex = wrap_swapchain_image(device, raw_img, &hal_desc, &wgpu_desc)?;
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
            label: Some("relic-openxr-stereo-array-view"),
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

fn create_eye_swapchain(
    session: &openxr::Session<openxr::Vulkan>,
    device: &wgpu::Device,
    vk_format: vk::Format,
    wgpu_format: wgpu::TextureFormat,
    width: u32,
    height: u32,
    label: &'static str,
) -> Result<EyeSwapchain, XrError> {
    let handle = session
        .create_swapchain(&openxr::SwapchainCreateInfo {
            create_flags: openxr::SwapchainCreateFlags::EMPTY,
            usage_flags: openxr::SwapchainUsageFlags::COLOR_ATTACHMENT,
            format: vk_format.as_raw() as u32,
            sample_count: 1,
            width,
            height,
            face_count: 1,
            array_size: 1,
            mip_count: 1,
        })
        .map_err(|e| XrError::Runtime(e.to_string()))?;
    let raw_images = handle
        .enumerate_images()
        .map_err(|e| XrError::Runtime(e.to_string()))?;

    let size = wgpu::Extent3d {
        width,
        height,
        depth_or_array_layers: 1,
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

    let mut textures = Vec::with_capacity(raw_images.len());
    let mut views = Vec::with_capacity(raw_images.len());
    for raw_img in raw_images {
        let tex = wrap_swapchain_image(device, raw_img, &hal_desc, &wgpu_desc)?;
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        textures.push(tex);
        views.push(view);
    }

    Ok(EyeSwapchain {
        handle,
        _textures: textures,
        views,
        width,
        height,
    })
}

#[inline]
pub(super) fn swapchain_target_formats(color: wgpu::TextureFormat, samples: u32) -> TargetFormats {
    TargetFormats {
        color,
        samples: samples.max(1),
        ..TargetFormats::default()
    }
}

/// Returns `true` when `vk_phys` supports native `shaderFloat16` ALU + `storageBuffer16BitAccess`
/// (even when `uniformAndStorageBuffer16BitAccess` is unsupported, as on Qualcomm Adreno 740).
fn supports_alu_f16(vk_instance: &ash::Instance, vk_phys: vk::PhysicalDevice) -> bool {
    // SAFETY: `vk_phys` is a valid `VkPhysicalDevice` belonging to `vk_instance`.
    let Ok(exts) = (unsafe { vk_instance.enumerate_device_extension_properties(vk_phys) }) else {
        return false;
    };
    let has_ext = |wanted: &CStr| {
        exts.iter().any(|prop| {
            // SAFETY: Vulkan guarantees `extension_name` is a NUL-terminated C string.
            unsafe { CStr::from_ptr(prop.extension_name.as_ptr()) == wanted }
        })
    };
    if !has_ext(ash::khr::shader_float16_int8::NAME) || !has_ext(ash::khr::_16bit_storage::NAME) {
        return false;
    }
    let mut f16_i8 = vk::PhysicalDeviceShaderFloat16Int8Features::default();
    let mut bit16 = vk::PhysicalDevice16BitStorageFeatures::default();
    let mut features2 = vk::PhysicalDeviceFeatures2::default()
        .push_next(&mut f16_i8)
        .push_next(&mut bit16);
    // SAFETY: `vk_phys` belongs to Vulkan 1.1+ `vk_instance` and `f16_i8`/`bit16` live for the call.
    unsafe { vk_instance.get_physical_device_features2(vk_phys, &mut features2) };
    f16_i8.shader_float16 != 0 && bit16.storage_buffer16_bit_access != 0
}

/// Walks a mutable `pNext` chain on `VkDeviceCreateInfo`, enabling `shader_float16` and
/// `storage_buffer16_bit_access` in-place if those feature structs were already chained by
/// `wgpu-hal`. Returns `(patched_f16_i8, patched_16bit)`.
unsafe fn patch_f16_in_pnext(p_next: *const std::ffi::c_void) -> (bool, bool) {
    let (mut patched_f16, mut patched_16bit) = (false, false);
    let mut cur = p_next as *mut vk::BaseOutStructure<'_>;
    while !cur.is_null() {
        // SAFETY: Every node in `phd_features`'s `pNext` chain is a valid mutable Vulkan struct.
        let s_type = unsafe { (*cur).s_type };
        if s_type == vk::StructureType::PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES {
            // SAFETY: `s_type` uniquely identifies `VkPhysicalDeviceShaderFloat16Int8Features`.
            unsafe {
                (*cur.cast::<vk::PhysicalDeviceShaderFloat16Int8Features<'_>>()).shader_float16 =
                    vk::TRUE;
            }
            patched_f16 = true;
        } else if s_type == vk::StructureType::PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES {
            // SAFETY: `s_type` uniquely identifies `VkPhysicalDevice16BitStorageFeatures`.
            unsafe {
                (*cur.cast::<vk::PhysicalDevice16BitStorageFeatures<'_>>())
                    .storage_buffer16_bit_access = vk::TRUE;
            }
            patched_16bit = true;
        }
        // SAFETY: `cur` is a valid `BaseOutStructure` pointer in the chain.
        cur = unsafe { (*cur).p_next };
    }
    (patched_f16, patched_16bit)
}

/// Keeps `CStr` imported cleanly when target-specific debug extensions are added.
const _: &CStr = c"Relic";
