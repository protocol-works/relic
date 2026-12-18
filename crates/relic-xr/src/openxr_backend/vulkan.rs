//! Shared `XR_KHR_vulkan_enable2` + `wgpu-hal` Vulkan device setup and zero-copy `XrSwapchain`
//! `VkImage` wrapping into [`wgpu::Texture`] / [`wgpu::TextureView`] handles.

use std::ffi::{CStr, CString};

use ash::vk::{self, Handle};
use relic_render::TargetFormats;

use crate::config::{XrBlendMode, XrConfig, XrError, XrReferenceSpace};

pub(super) struct EyeSwapchain {
    pub(super) handle: openxr::Swapchain<openxr::Vulkan>,
    pub(super) _textures: Vec<wgpu::Texture>,
    pub(super) views: Vec<wgpu::TextureView>,
    pub(super) width: u32,
    pub(super) height: u32,
}

#[expect(
    clippy::type_complexity,
    reason = "internal helper returning initialized wgpu objects alongside raw Vulkan FFI handles for xrCreateSession"
)]
pub(super) fn init_shared_vulkan_wgpu(
    xr_instance: &openxr::Instance,
    system: openxr::SystemId,
    config: &XrConfig,
    target_vk_version: u32,
) -> Result<
    (
        wgpu::Instance,
        wgpu::Adapter,
        wgpu::Device,
        wgpu::Queue,
        u64,
        u64,
        u64,
        u32,
    ),
    XrError,
> {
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

    let hal_exposed = hal_instance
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

    let features = wgpu::Features::empty();
    let enabled_dev_exts = hal_exposed.adapter.required_device_extensions(features);
    let dev_ext_ptrs: Vec<*const std::ffi::c_char> =
        enabled_dev_exts.iter().map(|s| s.as_ptr()).collect();
    let mut phd_features = hal_exposed
        .adapter
        .physical_device_features(&enabled_dev_exts, features);

    let queue_priorities = [1.0_f32];
    let queue_infos = [vk::DeviceQueueCreateInfo::default()
        .queue_family_index(queue_family_index)
        .queue_priorities(&queue_priorities)];
    let base_dev_info = vk::DeviceCreateInfo::default()
        .queue_create_infos(&queue_infos)
        .enabled_extension_names(&dev_ext_ptrs);
    let vk_dev_info = phd_features.add_to_device_create(base_dev_info);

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
    let vk_device_raw = vk_device_ptr as u64;
    // SAFETY: `vk_device_raw` is a live `VkDevice` created from `vk_instance` and `vk_phys`.
    let vk_device =
        unsafe { ash::Device::load(vk_instance.fp_v1_0(), vk::Device::from_raw(vk_device_raw)) };

    let limits = wgpu::Limits::downlevel_defaults()
        .using_resolution(hal_exposed.capabilities.limits.clone());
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

    Ok((
        wgpu_instance,
        wgpu_adapter,
        device,
        queue,
        vk_instance_raw,
        vk_phys_raw,
        vk_device_raw,
        queue_family_index,
    ))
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

pub(super) fn create_eye_swapchain(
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
            usage_flags: openxr::SwapchainUsageFlags::COLOR_ATTACHMENT
                | openxr::SwapchainUsageFlags::SAMPLED,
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
        usage: wgpu::TextureUses::COLOR_TARGET | wgpu::TextureUses::RESOURCE,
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
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    };

    let mut textures = Vec::with_capacity(raw_images.len());
    let mut views = Vec::with_capacity(raw_images.len());
    for raw_img in raw_images {
        let vk_image = vk::Image::from_raw(raw_img);
        // SAFETY: `device` is our Vulkan `wgpu::Device`, and `vk_image` is owned by `handle`
        // (`XrSwapchain`), which outlives `textures`. Passing `Some(Box::new(|| {}))` +
        // `TextureMemory::External` ensures `wgpu-hal` never destroys OpenXR's `VkImage`.
        let hal_tex = unsafe {
            let hal_dev = device
                .as_hal::<wgpu_hal::api::Vulkan>()
                .ok_or_else(|| XrError::Vulkan(String::from("expected Vulkan wgpu::Device")))?;
            hal_dev.texture_from_raw(
                vk_image,
                &hal_desc,
                Some(Box::new(|| {})),
                wgpu_hal::vulkan::TextureMemory::External,
            )
        };
        // SAFETY: `hal_tex` matches `wgpu_desc` and OpenXR delivers acquired swapchain images in
        // `VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL` (`TextureUses::COLOR_TARGET`).
        let tex = unsafe {
            device.create_texture_from_hal::<wgpu_hal::api::Vulkan>(
                hal_tex,
                &wgpu_desc,
                wgpu::TextureUses::COLOR_TARGET,
            )
        };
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

/// Keeps `CStr` imported cleanly when target-specific debug extensions are added.
const _: &CStr = c"Relic";
