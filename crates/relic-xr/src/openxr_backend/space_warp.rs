//! `XR_FB_space_warp` (Application SpaceWarp) motion-vector + depth swapchains and composition
//! layer chaining (`XrCompositionLayerSpaceWarpInfoFB`).

use std::ptr;

use ash::vk;
use openxr::sys;
use relic_core::XrPose;
use relic_render::{StereoSwapchainAttachments, StereoTarget};

use super::vulkan::{StereoSwapchain, wrap_swapchain_image_with_use};
use crate::config::XrError;

/// Acquired motion-vector (`Rgba16Float`) and depth (`Depth32Float`) views for one Application
/// SpaceWarp (`XR_FB_space_warp`) frame.
#[derive(Clone, Copy, Debug)]
pub struct SpaceWarpTarget<'a> {
    /// Left-eye `D2` view of the motion-vector swapchain (`Rgba16Float`, layer `0`).
    pub left_motion: &'a wgpu::TextureView,
    /// Right-eye `D2` view of the motion-vector swapchain (`Rgba16Float`, layer `1`).
    pub right_motion: &'a wgpu::TextureView,
    /// Combined 2-layer `D2Array` motion-vector view (`layers 0..2`) for multiview passes.
    pub array_motion: &'a wgpu::TextureView,
    /// Left-eye `D2` view of the SpaceWarp depth swapchain (`Depth32Float`, layer `0`).
    pub left_depth: &'a wgpu::TextureView,
    /// Right-eye `D2` view of the SpaceWarp depth swapchain (`Depth32Float`, layer `1`).
    pub right_depth: &'a wgpu::TextureView,
    /// Combined 2-layer `D2Array` depth view (`layers 0..2`) for multiview passes.
    pub array_depth: &'a wgpu::TextureView,
    /// Per-eye SpaceWarp swapchain extent `[width, height]` in pixels.
    pub extent: [u32; 2],
}

struct ArraySwapchain {
    handle: openxr::Swapchain<openxr::Vulkan>,
    _textures: Vec<wgpu::Texture>,
    left_views: Vec<wgpu::TextureView>,
    right_views: Vec<wgpu::TextureView>,
    array_views: Vec<wgpu::TextureView>,
}

/// Pair of 2-layer `D2Array` OpenXR swapchains (motion vectors + depth) for `XR_FB_space_warp`.
pub(super) struct SpaceWarpSwapchains {
    motion: ArraySwapchain,
    depth: ArraySwapchain,
    extent: [u32; 2],
}

/// Queries the runtime's recommended Application SpaceWarp motion-vector extent via
/// `XrSystemSpaceWarpPropertiesFB`.
pub(super) fn query_recommended_extent(
    instance: &openxr::Instance,
    system: openxr::SystemId,
) -> Option<[u32; 2]> {
    let mut sw_props = sys::SystemSpaceWarpPropertiesFB::out(ptr::null_mut());
    let mut sys_props = sys::SystemProperties::out(sw_props.as_mut_ptr().cast());
    // SAFETY: `instance` and `system` are valid, and `sw_props` outlives the `xrGetSystemProperties`
    // call via its `next` pointer in `sys_props`.
    let res = unsafe {
        (instance.fp().get_system_properties)(instance.as_raw(), system, sys_props.as_mut_ptr())
    };
    if res != sys::Result::SUCCESS {
        return None;
    }
    // SAFETY: `xrGetSystemProperties` succeeded and populated `sw_props`.
    let sw = unsafe { sw_props.assume_init() };
    let (w, h) = (
        sw.recommended_motion_vector_image_rect_width,
        sw.recommended_motion_vector_image_rect_height,
    );
    (w > 0 && h > 0).then_some([w, h])
}

impl SpaceWarpSwapchains {
    /// Allocates 2-layer `Rgba16Float` motion-vector and `Depth32Float` depth swapchains at
    /// `extent`.
    pub(super) fn create(
        session: &openxr::Session<openxr::Vulkan>,
        device: &wgpu::Device,
        extent: [u32; 2],
    ) -> Result<Self, XrError> {
        let [w, h] = extent;
        let motion = create_array_swap(
            session,
            device,
            vk::Format::R16G16B16A16_SFLOAT,
            wgpu::TextureFormat::Rgba16Float,
            openxr::SwapchainUsageFlags::COLOR_ATTACHMENT,
            wgpu::TextureUses::COLOR_TARGET,
            w,
            h,
            "relic-openxr-spacewarp-motion",
        )?;
        let depth = create_array_swap(
            session,
            device,
            vk::Format::D32_SFLOAT,
            wgpu::TextureFormat::Depth32Float,
            openxr::SwapchainUsageFlags::DEPTH_STENCIL_ATTACHMENT,
            wgpu::TextureUses::DEPTH_STENCIL_WRITE,
            w,
            h,
            "relic-openxr-spacewarp-depth",
        )?;
        eprintln!(
            "relic-xr: XR_FB_space_warp swapchains ready {w}x{h} (2-layer Rgba16Float + Depth32Float)"
        );
        Ok(Self {
            motion,
            depth,
            extent,
        })
    }

    #[inline]
    pub(super) const fn extent(&self) -> [u32; 2] {
        self.extent
    }

    /// Acquires color + motion-vector + depth swapchains, invokes `record` on a single encoder,
    /// submits GPU work, and releases all swapchains.
    pub(super) fn render_eyes(
        &mut self,
        color: &mut StereoSwapchain,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        attachments: &StereoSwapchainAttachments,
        quads: &mut [super::quad::QuadSwapchain],
        record: &mut dyn FnMut(
            &wgpu::Device,
            &wgpu::Queue,
            &mut wgpu::CommandEncoder,
            StereoTarget<'_>,
            SpaceWarpTarget<'_>,
        ),
    ) -> Result<(), XrError> {
        let motion_idx = self.motion.handle.acquire_image().map_err(runtime_err)? as usize;
        self.motion
            .handle
            .wait_image(openxr::Duration::INFINITE)
            .map_err(runtime_err)?;
        let depth_idx = self.depth.handle.acquire_image().map_err(runtime_err)? as usize;
        self.depth
            .handle
            .wait_image(openxr::Duration::INFINITE)
            .map_err(runtime_err)?;

        let render_res = (|| -> Result<(), XrError> {
            let sw_target = SpaceWarpTarget {
                left_motion: self.motion.left_views.get(motion_idx).ok_or_else(|| {
                    XrError::Runtime(String::from("spacewarp motion index out of bounds"))
                })?,
                right_motion: self.motion.right_views.get(motion_idx).ok_or_else(|| {
                    XrError::Runtime(String::from("spacewarp motion index out of bounds"))
                })?,
                array_motion: self.motion.array_views.get(motion_idx).ok_or_else(|| {
                    XrError::Runtime(String::from("spacewarp motion index out of bounds"))
                })?,
                left_depth: self.depth.left_views.get(depth_idx).ok_or_else(|| {
                    XrError::Runtime(String::from("spacewarp depth index out of bounds"))
                })?,
                right_depth: self.depth.right_views.get(depth_idx).ok_or_else(|| {
                    XrError::Runtime(String::from("spacewarp depth index out of bounds"))
                })?,
                array_depth: self.depth.array_views.get(depth_idx).ok_or_else(|| {
                    XrError::Runtime(String::from("spacewarp depth index out of bounds"))
                })?,
                extent: self.extent,
            };
            color.render_eyes(
                device,
                queue,
                attachments,
                quads,
                &mut |dev, q, enc, stereo_target| {
                    record(dev, q, enc, stereo_target, sw_target);
                },
            )
        })();

        let release_motion = self.motion.handle.release_image();
        let release_depth = self.depth.handle.release_image();
        render_res?;
        release_motion.map_err(runtime_err)?;
        release_depth.map_err(runtime_err)?;
        Ok(())
    }

    /// Acquires 2-layer `D2Array` color + motion-vector + depth swapchains for single-pass
    /// multiview rendering with SpaceWarp.
    pub(super) fn render_multiview(
        &mut self,
        color: &mut StereoSwapchain,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        quads: &mut [super::quad::QuadSwapchain],
        record: &mut dyn FnMut(
            &wgpu::Device,
            &wgpu::Queue,
            &mut wgpu::CommandEncoder,
            &wgpu::TextureView,
            SpaceWarpTarget<'_>,
        ),
    ) -> Result<(), XrError> {
        let motion_idx = self.motion.handle.acquire_image().map_err(runtime_err)? as usize;
        self.motion
            .handle
            .wait_image(openxr::Duration::INFINITE)
            .map_err(runtime_err)?;
        let depth_idx = self.depth.handle.acquire_image().map_err(runtime_err)? as usize;
        self.depth
            .handle
            .wait_image(openxr::Duration::INFINITE)
            .map_err(runtime_err)?;

        let render_res = (|| -> Result<(), XrError> {
            let sw_target = SpaceWarpTarget {
                left_motion: self.motion.left_views.get(motion_idx).ok_or_else(|| {
                    XrError::Runtime(String::from("spacewarp motion index out of bounds"))
                })?,
                right_motion: self.motion.right_views.get(motion_idx).ok_or_else(|| {
                    XrError::Runtime(String::from("spacewarp motion index out of bounds"))
                })?,
                array_motion: self.motion.array_views.get(motion_idx).ok_or_else(|| {
                    XrError::Runtime(String::from("spacewarp motion index out of bounds"))
                })?,
                left_depth: self.depth.left_views.get(depth_idx).ok_or_else(|| {
                    XrError::Runtime(String::from("spacewarp depth index out of bounds"))
                })?,
                right_depth: self.depth.right_views.get(depth_idx).ok_or_else(|| {
                    XrError::Runtime(String::from("spacewarp depth index out of bounds"))
                })?,
                array_depth: self.depth.array_views.get(depth_idx).ok_or_else(|| {
                    XrError::Runtime(String::from("spacewarp depth index out of bounds"))
                })?,
                extent: self.extent,
            };
            color.render_multiview(device, queue, quads, &mut |dev, q, enc, array_view| {
                record(dev, q, enc, array_view, sw_target);
            })
        })();

        let release_motion = self.motion.handle.release_image();
        let release_depth = self.depth.handle.release_image();
        render_res?;
        release_motion.map_err(runtime_err)?;
        release_depth.map_err(runtime_err)?;
        Ok(())
    }

    /// Builds per-eye `XrCompositionLayerSpaceWarpInfoFB` structs referencing the motion-vector
    /// and depth swapchain layers (`0` and `1`).
    pub(super) fn layer_infos(
        &self,
        app_space_delta_pose: XrPose,
        near_z: f32,
        far_z: f32,
    ) -> [sys::CompositionLayerSpaceWarpInfoFB; 2] {
        build_layer_infos(
            self.motion.handle.as_raw(),
            self.depth.handle.as_raw(),
            self.extent,
            app_space_delta_pose,
            near_z,
            far_z,
        )
    }
}

/// Chains `sw_infos[0]` and `sw_infos[1]` onto `base[0].next` and `base[1].next` for submission
/// via `FrameStream::end`.
pub(super) fn attach_space_warp<'a>(
    base: [openxr::CompositionLayerProjectionView<'a, openxr::Vulkan>; 2],
    sw_infos: &'a [sys::CompositionLayerSpaceWarpInfoFB; 2],
) -> [openxr::CompositionLayerProjectionView<'a, openxr::Vulkan>; 2] {
    let [left_view, right_view] = base;
    let mut left = left_view.into_raw();
    left.next = (&raw const sw_infos[0]).cast();
    let mut right = right_view.into_raw();
    right.next = (&raw const sw_infos[1]).cast();
    // SAFETY: `sw_infos` is borrowed for `'a`, outliving the returned projection views, and its
    // swapchain handles are owned by `SpaceWarpSwapchains` for at least `'a`.
    unsafe {
        [
            openxr::CompositionLayerProjectionView::from_raw(left),
            openxr::CompositionLayerProjectionView::from_raw(right),
        ]
    }
}

fn build_layer_infos(
    motion_swapchain: sys::Swapchain,
    depth_swapchain: sys::Swapchain,
    extent: [u32; 2],
    app_space_delta_pose: XrPose,
    near_z: f32,
    far_z: f32,
) -> [sys::CompositionLayerSpaceWarpInfoFB; 2] {
    let rect = openxr::Rect2Di {
        offset: openxr::Offset2Di { x: 0, y: 0 },
        extent: openxr::Extent2Di {
            width: extent[0] as i32,
            height: extent[1] as i32,
        },
    };
    let delta = pose_to_xr(app_space_delta_pose);
    let make = |layer: u32| sys::CompositionLayerSpaceWarpInfoFB {
        ty: sys::CompositionLayerSpaceWarpInfoFB::TYPE,
        next: ptr::null(),
        layer_flags: sys::CompositionLayerSpaceWarpInfoFlagsFB::EMPTY,
        motion_vector_sub_image: sys::SwapchainSubImage {
            swapchain: motion_swapchain,
            image_rect: rect,
            image_array_index: layer,
        },
        app_space_delta_pose: delta,
        depth_sub_image: sys::SwapchainSubImage {
            swapchain: depth_swapchain,
            image_rect: rect,
            image_array_index: layer,
        },
        min_depth: 0.0,
        max_depth: 1.0,
        near_z,
        far_z,
    };
    [make(0), make(1)]
}

#[inline]
fn pose_to_xr(pose: XrPose) -> openxr::Posef {
    openxr::Posef {
        orientation: openxr::Quaternionf {
            x: pose.orientation.x,
            y: pose.orientation.y,
            z: pose.orientation.z,
            w: pose.orientation.w,
        },
        position: openxr::Vector3f {
            x: pose.position.x,
            y: pose.position.y,
            z: pose.position.z,
        },
    }
}

fn create_array_swap(
    session: &openxr::Session<openxr::Vulkan>,
    device: &wgpu::Device,
    vk_format: vk::Format,
    wgpu_format: wgpu::TextureFormat,
    xr_usage: openxr::SwapchainUsageFlags,
    initial_use: wgpu::TextureUses,
    width: u32,
    height: u32,
    label: &'static str,
) -> Result<ArraySwapchain, XrError> {
    let handle = session
        .create_swapchain(&openxr::SwapchainCreateInfo {
            create_flags: openxr::SwapchainCreateFlags::EMPTY,
            usage_flags: xr_usage,
            format: vk_format.as_raw() as u32,
            sample_count: 1,
            width,
            height,
            face_count: 1,
            array_size: 2,
            mip_count: 1,
        })
        .map_err(runtime_err)?;
    let raw_images = handle.enumerate_images().map_err(runtime_err)?;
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
        usage: initial_use,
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
        let tex =
            wrap_swapchain_image_with_use(device, raw_img, &hal_desc, &wgpu_desc, initial_use)?;
        let left_view = tex.create_view(&wgpu::TextureViewDescriptor {
            label: Some(label),
            dimension: Some(wgpu::TextureViewDimension::D2),
            base_array_layer: 0,
            array_layer_count: Some(1),
            ..Default::default()
        });
        let right_view = tex.create_view(&wgpu::TextureViewDescriptor {
            label: Some(label),
            dimension: Some(wgpu::TextureViewDimension::D2),
            base_array_layer: 1,
            array_layer_count: Some(1),
            ..Default::default()
        });
        let array_view = tex.create_view(&wgpu::TextureViewDescriptor {
            label: Some(label),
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

    Ok(ArraySwapchain {
        handle,
        _textures: textures,
        left_views,
        right_views,
        array_views,
    })
}

#[inline]
fn runtime_err(err: impl std::fmt::Display) -> XrError {
    XrError::Runtime(err.to_string())
}

#[cfg(test)]
mod tests {
    use relic_core::glam::{Quat, Vec3};

    use super::*;

    #[test]
    fn space_warp_layer_infos_populate_stereo_indices_and_clip_range() {
        let delta = XrPose::new(Vec3::new(0.1, -0.2, 0.3), Quat::IDENTITY);
        let infos = build_layer_infos(
            sys::Swapchain::NULL,
            sys::Swapchain::NULL,
            [420, 440],
            delta,
            0.05,
            900.0,
        );
        assert_eq!(infos[0].motion_vector_sub_image.image_array_index, 0);
        assert_eq!(infos[1].motion_vector_sub_image.image_array_index, 1);
        assert_eq!(infos[0].depth_sub_image.image_array_index, 0);
        assert_eq!(infos[1].depth_sub_image.image_array_index, 1);
        assert_eq!(
            infos[0].motion_vector_sub_image.image_rect.extent.width,
            420
        );
        assert_eq!(
            infos[0].motion_vector_sub_image.image_rect.extent.height,
            440
        );
        assert!((infos[0].min_depth - 0.0).abs() < 1.0e-6);
        assert!((infos[0].max_depth - 1.0).abs() < 1.0e-6);
        assert!((infos[0].near_z - 0.05).abs() < 1.0e-6);
        assert!((infos[0].far_z - 900.0).abs() < 1.0e-4);
        assert!((infos[0].app_space_delta_pose.position.x - 0.1).abs() < 1.0e-6);
    }
}
