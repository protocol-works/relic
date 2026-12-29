//! Shared `XR_KHR_vulkan_enable2` Vulkan device setup and zero-copy `XrSwapchain` `VkImage`
//! wrapping into [`wgpu::Texture`] / [`wgpu::TextureView`] handles.

use relic_render::{
    FoveationMap, MultiviewColor, StereoSwapchainAttachments, StereoTarget, TargetFormats,
};
use wgpu::vk;

use crate::config::{XrBlendMode, XrConfig, XrError, XrReferenceSpace, sanitize_sub_extent};

/// Runs an OpenXR call that uses the session's `VkQueue` while nothing else submits to it, which
/// `XR_KHR_vulkan_enable2` asks for in `xrBeginFrame`, `xrEndFrame`, `xrAcquireSwapchainImage` and
/// `xrReleaseSwapchainImage`.
///
/// `call` must not use `queue` itself.
pub(super) fn with_queue<T>(
    queue: &wgpu::Queue,
    call: impl FnOnce() -> openxr::Result<T>,
) -> openxr::Result<T> {
    // SAFETY: `call` is one of the OpenXR calls above, which uses the queue as Vulkan allows, and
    // does not submit through `queue`.
    unsafe { queue.with_vk_queue_locked(|_| call()) }
        .unwrap_or(Err(openxr::sys::Result::ERROR_RUNTIME_FAILURE))
}

/// Acquires the next image of `swapchain` and waits until it can be drawn into.
pub(super) fn acquire(
    queue: &wgpu::Queue,
    swapchain: &mut openxr::Swapchain<openxr::Vulkan>,
) -> Result<usize, XrError> {
    let idx = with_queue(queue, || swapchain.acquire_image()).map_err(runtime_err)?;
    if let Err(err) = swapchain.wait_image(openxr::Duration::INFINITE) {
        if let Err(_release_err) = with_queue(queue, || swapchain.release_image()) {}
        return Err(runtime_err(err));
    }
    Ok(idx as usize)
}

pub(super) struct EyeSwapchain {
    // Declared, and so dropped, before the swapchain that owns the images.
    views: Vec<wgpu::TextureView>,
    handle: openxr::Swapchain<openxr::Vulkan>,
    pub(super) width: u32,
    pub(super) height: u32,
}

/// One wrapped image of a 2-layer swapchain: each eye's layer, and both together.
pub(super) struct ArrayImage {
    pub(super) left: wgpu::TextureView,
    pub(super) right: wgpu::TextureView,
    pub(super) both: wgpu::TextureView,
}

/// Stereo swapchain backing an [`crate::OpenXrBackend`]: prefers a single 2-layer `D2Array`
/// swapchain (`array_size = 2`) for single acquire/wait/release and future `VK_KHR_multiview`,
/// falling back to a pair of single-layer swapchains if eye extents differ or a runtime rejects
/// `array_size = 2`.
pub(super) enum StereoSwapchain {
    Array {
        images: Vec<ArrayImage>,
        /// One for each image on a foveated swapchain, otherwise empty.
        foveation: Vec<FoveationMap>,
        handle: openxr::Swapchain<openxr::Vulkan>,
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
            Self::Array { handle, images, .. } => {
                let idx = acquire(queue, handle)?;
                let mut submitted = false;
                let render_res = (|| -> Result<(), XrError> {
                    let image = images.get(idx).ok_or_else(|| {
                        XrError::Runtime(String::from("stereo swapchain index out of bounds"))
                    })?;
                    let stereo_target = attachments.targets(&image.left, &image.right);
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
                let release = with_queue(queue, || handle.release_image());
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
                let left_idx = acquire(queue, &mut left.handle)?;
                let right_idx = acquire(queue, &mut right.handle)?;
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
                let release_left = with_queue(queue, || left.handle.release_image());
                let release_right = with_queue(queue, || right.handle.release_image());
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
            MultiviewColor<'_>,
        ),
    ) -> Result<(), XrError> {
        let Self::Array {
            handle,
            images,
            foveation,
            ..
        } = self
        else {
            super::quad::flush_pending_standalone(device, queue, quads)?;
            return Err(XrError::Runtime(String::from(
                "multiview rendering requires a 2-layer array swapchain",
            )));
        };
        let idx = acquire(queue, handle)?;
        let mut submitted = false;
        let render_res = (|| -> Result<(), XrError> {
            let image = images.get(idx).ok_or_else(|| {
                XrError::Runtime(String::from("stereo array swapchain index out of bounds"))
            })?;
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("relic-openxr-multiview-frame"),
            });
            let color = MultiviewColor {
                view: &image.both,
                foveation: foveation.get(idx),
            };
            record(device, queue, &mut encoder, color);
            super::quad::encode_pending_layout_syncs(quads, &mut encoder);
            queue.submit([encoder.finish()]);
            submitted = true;
            Ok(())
        })();
        let release = with_queue(queue, || handle.release_image());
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
    pub(super) vk_instance: vk::InstanceHandle,
    pub(super) vk_physical_device: vk::PhysicalDevice,
}

/// Rune's `vkGetInstanceProcAddr` as OpenXR takes it.
fn openxr_proc_addr(
    get_proc: vk::PFN_vkGetInstanceProcAddr,
) -> openxr::sys::platform::VkGetInstanceProcAddr {
    // SAFETY: both are the C function `vkGetInstanceProcAddr`, declared by two crates. The only
    // difference is `VkInstance`, a pointer here and a transparent `usize` there.
    unsafe {
        std::mem::transmute::<
            vk::PFN_vkGetInstanceProcAddr,
            openxr::sys::platform::VkGetInstanceProcAddr,
        >(get_proc)
    }
}

/// Turns the answer of `xrCreateVulkan*KHR` into Rune's, keeping an OpenXR error in `xr_error`,
/// which Rune's error type has no room for.
fn vulkan_answer<T>(
    answer: openxr::Result<Result<T, i32>>,
    xr_error: &mut Option<openxr::sys::Result>,
) -> Result<T, vk::Result> {
    match answer {
        Ok(answer) => answer.map_err(vk::Result::from_raw),
        Err(err) => {
            *xr_error = Some(err);
            Err(vk::Result::ERROR_INITIALIZATION_FAILED)
        }
    }
}

/// The error of a failed `call`: the runtime's own if it gave one, otherwise Vulkan's.
fn creation_error(
    call: &str,
    xr_error: Option<openxr::sys::Result>,
    err: &dyn std::fmt::Display,
) -> XrError {
    match xr_error {
        Some(xr_error) => XrError::Runtime(format!("{call} failed: {xr_error}")),
        None => XrError::Vulkan(format!("{call} failed: {err}")),
    }
}

pub(super) fn init_shared_vulkan_wgpu(
    xr_instance: &openxr::Instance,
    system: openxr::SystemId,
    config: &XrConfig,
    target_vk_version: u32,
    want_vulkan_fdm: bool,
) -> Result<SharedVulkanDevice, XrError> {
    let mut xr_error = None;
    // SAFETY: `xrCreateVulkanInstanceKHR` creates the `VkInstance` from the create info it is
    // given, adding only the extensions the runtime needs, and with the default allocator.
    // `xr_instance` is kept alive until after the `VkInstance` is gone.
    let instance = unsafe {
        wgpu::Instance::new_with_vk_create(
            wgpu::InstanceDescriptor::new_without_display_handle(),
            target_vk_version,
            Some(Box::new(xr_instance.clone())),
            |get_proc, info| {
                let created = xr_instance.create_vulkan_instance(
                    system,
                    openxr_proc_addr(get_proc),
                    (&raw const *info).cast(),
                );
                vulkan_answer(created, &mut xr_error)
                    .map(|raw| vk::InstanceHandle::from_raw(raw as u64))
            },
        )
    }
    .map_err(|err| creation_error("xrCreateVulkanInstanceKHR", xr_error, &err))?;
    let vk_instance = instance
        .try_raw_vk_instance()
        .ok_or_else(|| XrError::Vulkan(String::from("expected a Vulkan instance")))?
        .handle();

    // SAFETY: `vk_instance` was created via `xrCreateVulkanInstanceKHR` for `system`.
    let vk_physical_device =
        unsafe { xr_instance.vulkan_graphics_device(system, vk_instance.as_raw() as *const _) }
            .map_err(runtime_err)?;
    let vk_physical_device = vk::PhysicalDevice::from_raw(vk_physical_device as u64);
    // SAFETY: the runtime chose `vk_physical_device` from `vk_instance`.
    let adapter = unsafe { instance.adapter_from_vk_physical_device(vk_physical_device) }
        .ok_or_else(|| XrError::Vulkan(String::from("the headset's GPU cannot be used")))?;

    let mut wanted = config.optional_features;
    if wanted.intersects(relic_render::SHADER_F16_FEATURES) {
        wanted |= relic_render::SHADER_F16_FEATURES;
    }
    if want_vulkan_fdm {
        wanted |= wgpu::Features::VULKAN_FRAGMENT_DENSITY_MAP;
    }
    let mut features = wanted & adapter.features();
    if wanted.contains(wgpu::Features::MULTIVIEW) || config.samples > 1 {
        features |= relic_render::supported_multisample_array_features(&adapter);
    }
    let adapter_limits = adapter.limits();
    let mut limits = wgpu::Limits::downlevel_defaults().using_resolution(adapter_limits.clone());
    if features.contains(wgpu::Features::MULTIVIEW) {
        limits.max_multiview_view_count = adapter_limits.max_multiview_view_count;
    }

    let mut xr_error = None;
    // SAFETY: `xrCreateVulkanDeviceKHR` creates the `VkDevice` from the create info it is given,
    // adding only the extensions the runtime needs, and with the default allocator.
    let (device, queue) = unsafe {
        adapter.request_device_with_vk_create(
            &wgpu::DeviceDescriptor {
                label: Some("relic-openxr-vulkan-device"),
                required_features: features,
                required_limits: limits,
                memory_hints: wgpu::MemoryHints::Performance,
                ..Default::default()
            },
            |get_proc, physical_device, info| {
                let created = xr_instance.create_vulkan_device(
                    system,
                    openxr_proc_addr(get_proc),
                    physical_device.as_raw() as *const _,
                    (&raw const *info).cast(),
                );
                vulkan_answer(created, &mut xr_error)
                    .map(|raw| vk::DeviceHandle::from_raw(raw as u64))
            },
        )
    }
    .map_err(|err| creation_error("xrCreateVulkanDeviceKHR", xr_error, &err))?;

    Ok(SharedVulkanDevice {
        wgpu_instance: instance,
        wgpu_adapter: adapter,
        device,
        queue,
        vk_instance,
        vk_physical_device,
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

/// What the images of a swapchain are, besides their size.
#[derive(Clone, Copy)]
pub(super) struct ImageKind {
    pub(super) label: &'static str,
    pub(super) format: wgpu::TextureFormat,
    pub(super) usage: wgpu::TextureUsages,
    /// The layout the runtime hands out acquired images in and takes them back in.
    pub(super) layout: vk::ImageLayout,
}

impl ImageKind {
    pub(super) const fn color(label: &'static str, format: wgpu::TextureFormat) -> Self {
        Self {
            label,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        }
    }

    /// Wraps `raw_img`, an image of `[width, height]` and `layers` that belongs to an
    /// `XrSwapchain`.
    pub(super) fn wrap(
        self,
        device: &wgpu::Device,
        raw_img: u64,
        [width, height]: [u32; 2],
        layers: u32,
    ) -> wgpu::Texture {
        let desc = wgpu::TextureDescriptor {
            label: Some(self.label),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: layers,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.format,
            usage: self.usage,
            view_formats: &[],
        };
        // SAFETY: `raw_img` is an image of the `XrSwapchain` that was created on `device` with this
        // size and format, and that is dropped after every view of it. The runtime delivers
        // acquired images in `self.layout`. An image wrapped this way is never destroyed by Rune.
        unsafe {
            device.texture_from_vk_image_with_components(
                vk::Image::from_raw(raw_img),
                &desc,
                None,
                vk::ComponentMapping::default(),
                self.layout,
            )
        }
    }

    /// [`Self::wrap`] for an image with a layer for each eye.
    pub(super) fn wrap_array(
        self,
        device: &wgpu::Device,
        raw_img: u64,
        extent: [u32; 2],
    ) -> ArrayImage {
        let texture = self.wrap(device, raw_img, extent, 2);
        let view = |dimension, first, count| {
            texture.create_view(&wgpu::TextureViewDescriptor {
                label: Some(self.label),
                dimension: Some(dimension),
                base_array_layer: first,
                array_layer_count: Some(count),
                ..Default::default()
            })
        };
        ArrayImage {
            left: view(wgpu::TextureViewDimension::D2, 0, 1),
            right: view(wgpu::TextureViewDimension::D2, 1, 1),
            both: view(wgpu::TextureViewDimension::D2Array, 0, 2),
        }
    }
}

fn create_array_swapchain(
    session: &openxr::Session<openxr::Vulkan>,
    device: &wgpu::Device,
    vk_format: vk::Format,
    wgpu_format: wgpu::TextureFormat,
    width: u32,
    height: u32,
) -> Result<StereoSwapchain, XrError> {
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

    let kind = ImageKind::color("relic-openxr-stereo-swapchain", wgpu_format);
    Ok(StereoSwapchain::Array {
        images: raw_images
            .into_iter()
            .map(|raw| kind.wrap_array(device, raw, [width, height]))
            .collect(),
        foveation: Vec::new(),
        handle,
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

    let kind = ImageKind::color(label, wgpu_format);
    Ok(EyeSwapchain {
        views: raw_images
            .into_iter()
            .map(|raw| {
                kind.wrap(device, raw, [width, height], 1)
                    .create_view(&wgpu::TextureViewDescriptor::default())
            })
            .collect(),
        handle,
        width,
        height,
    })
}

#[inline]
pub(super) fn swapchain_target_formats(
    color: wgpu::TextureFormat,
    samples: u32,
    foveated: bool,
) -> TargetFormats {
    TargetFormats {
        color,
        samples: samples.max(1),
        foveated,
        ..TargetFormats::default()
    }
}
