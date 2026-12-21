//! OpenXR `XrCompositionLayerQuad` swapchain allocation, CPU `RGBA8` upload, and compositor
//! submission for crisp head- or world-anchored VR HUDs and settings overlays.

use ash::vk;
use relic_core::XrPose;
use relic_core::glam::Quat;

use super::vulkan::wrap_swapchain_image_with_use;
use crate::config::{XrError, XrQuadLayer};

#[inline]
fn runtime_err(err: impl std::fmt::Display) -> XrError {
    XrError::Runtime(err.to_string())
}

fn select_quad_format(
    session: &openxr::Session<openxr::Vulkan>,
) -> Result<(vk::Format, wgpu::TextureFormat, bool), XrError> {
    let formats = session.enumerate_swapchain_formats().map_err(runtime_err)?;
    let candidates = [
        (
            vk::Format::R8G8B8A8_SRGB,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            false,
        ),
        (
            vk::Format::B8G8R8A8_SRGB,
            wgpu::TextureFormat::Bgra8UnormSrgb,
            true,
        ),
        (
            vk::Format::R8G8B8A8_UNORM,
            wgpu::TextureFormat::Rgba8Unorm,
            false,
        ),
        (
            vk::Format::B8G8R8A8_UNORM,
            wgpu::TextureFormat::Bgra8Unorm,
            true,
        ),
    ];
    for (vk_fmt, wgpu_fmt, swizzle_rb) in candidates {
        if formats.contains(&(vk_fmt.as_raw() as u32)) {
            return Ok((vk_fmt, wgpu_fmt, swizzle_rb));
        }
    }
    Err(XrError::Vulkan(format!(
        "OpenXR runtime offered no RGBA8/BGRA8 quad swapchain format: {formats:?}"
    )))
}

#[inline]
fn to_openxr_pose(pose: XrPose) -> openxr::Posef {
    let q = if pose.orientation.is_finite() && pose.orientation.length_squared() > 1.0e-12 {
        pose.orientation.normalize()
    } else {
        Quat::IDENTITY
    };
    openxr::Posef {
        orientation: openxr::Quaternionf {
            x: q.x,
            y: q.y,
            z: q.z,
            w: q.w,
        },
        position: openxr::Vector3f {
            x: pose.position.x,
            y: pose.position.y,
            z: pose.position.z,
        },
    }
}

/// Retained 1-layer sRGB `RGBA8` OpenXR swapchain backing one [`XrQuadLayer`].
pub(super) struct QuadSwapchain {
    handle: openxr::Swapchain<openxr::Vulkan>,
    textures: Vec<wgpu::Texture>,
    views: Vec<wgpu::TextureView>,
    width: u32,
    height: u32,
    swizzle_rb: bool,
    swizzle_scratch: Vec<u8>,
    /// Acquired & waited swapchain image index awaiting `COLOR_ATTACHMENT_OPTIMAL` layout sync on
    /// the frame's command encoder and `xrReleaseSwapchainImage` after `queue.submit`.
    pending_sync_idx: Option<usize>,
    has_image: bool,
    pub(super) state: XrQuadLayer,
}

impl Drop for QuadSwapchain {
    fn drop(&mut self) {
        if self.pending_sync_idx.take().is_some()
            && let Err(_release_err) = self.handle.release_image()
        {}
    }
}

impl QuadSwapchain {
    pub(super) fn create(
        session: &openxr::Session<openxr::Vulkan>,
        device: &wgpu::Device,
        width: u32,
        height: u32,
    ) -> Result<Self, XrError> {
        if width == 0 || height == 0 {
            return Err(XrError::Runtime(format!(
                "quad layer dimensions must be non-zero (got {width}x{height})"
            )));
        }
        let (vk_format, wgpu_format, swizzle_rb) = select_quad_format(session)?;
        let create_with_usage = |usage_flags: openxr::SwapchainUsageFlags| {
            session.create_swapchain(&openxr::SwapchainCreateInfo {
                create_flags: openxr::SwapchainCreateFlags::EMPTY,
                usage_flags,
                format: vk_format.as_raw() as u32,
                sample_count: 1,
                width,
                height,
                face_count: 1,
                array_size: 1,
                mip_count: 1,
            })
        };
        let handle = create_with_usage(
            openxr::SwapchainUsageFlags::SAMPLED
                | openxr::SwapchainUsageFlags::COLOR_ATTACHMENT
                | openxr::SwapchainUsageFlags::TRANSFER_DST,
        )
        .or_else(|_| {
            create_with_usage(
                openxr::SwapchainUsageFlags::SAMPLED
                    | openxr::SwapchainUsageFlags::COLOR_ATTACHMENT,
            )
        })
        .map_err(runtime_err)?;

        let raw_images = handle.enumerate_images().map_err(runtime_err)?;
        if raw_images.is_empty() {
            return Err(XrError::Runtime(String::from(
                "quad layer swapchain returned zero images",
            )));
        }

        let label = "relic-openxr-quad-swapchain";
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
            usage: wgpu::TextureUses::COLOR_TARGET | wgpu::TextureUses::COPY_DST,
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
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        };

        let mut textures = Vec::with_capacity(raw_images.len());
        let mut views = Vec::with_capacity(raw_images.len());
        for raw_img in raw_images {
            let tex = wrap_swapchain_image_with_use(
                device,
                raw_img,
                &hal_desc,
                &wgpu_desc,
                wgpu::TextureUses::COLOR_TARGET,
            )?;
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            textures.push(tex);
            views.push(view);
        }

        Ok(Self {
            handle,
            textures,
            views,
            width,
            height,
            swizzle_rb,
            swizzle_scratch: Vec::new(),
            pending_sync_idx: None,
            has_image: false,
            state: XrQuadLayer::default(),
        })
    }

    #[inline]
    pub(super) const fn extent(&self) -> [u32; 2] {
        [self.width, self.height]
    }

    #[inline]
    pub(super) const fn has_pending_sync(&self) -> bool {
        self.pending_sync_idx.is_some()
    }

    /// Acquires the next quad swapchain image (reusing the already-acquired slot if updated
    /// multiple times before the next frame submit) and queues tight sRGB `RGBA8` pixels
    /// (`width * height * 4` bytes, top-to-bottom) via `queue.write_texture`.
    ///
    /// The `TRANSFER_DST_OPTIMAL -> COLOR_ATTACHMENT_OPTIMAL` barrier pass and
    /// `xrReleaseSwapchainImage` are coalesced onto the upcoming frame [`wgpu::CommandEncoder`]
    /// via [`encode_pending_layout_syncs`] + [`release_pending_images`] so all dirty overlays and
    /// the 3D stereo pass execute in a single `vkQueueSubmit`.
    pub(super) fn write_rgba(&mut self, queue: &wgpu::Queue, rgba: &[u8]) -> Result<(), XrError> {
        let expected = (self.width as usize)
            .saturating_mul(self.height as usize)
            .saturating_mul(4);
        if rgba.len() != expected {
            return Err(XrError::Runtime(format!(
                "quad layer RGBA buffer length {} != expected {} ({}x{}x4)",
                rgba.len(),
                expected,
                self.width,
                self.height
            )));
        }

        let (idx, newly_acquired) = match self.pending_sync_idx {
            Some(existing) => (existing, false),
            None => {
                let idx = self.handle.acquire_image().map_err(runtime_err)? as usize;
                if let Err(err) = self.handle.wait_image(openxr::Duration::INFINITE) {
                    if let Err(_release_err) = self.handle.release_image() {}
                    return Err(runtime_err(err));
                }
                (idx, true)
            }
        };

        let Some(tex) = self.textures.get(idx) else {
            if newly_acquired && let Err(_release_err) = self.handle.release_image() {}
            return Err(XrError::Runtime(String::from(
                "quad swapchain texture index out of bounds",
            )));
        };
        if self.views.get(idx).is_none() {
            if newly_acquired && let Err(_release_err) = self.handle.release_image() {}
            return Err(XrError::Runtime(String::from(
                "quad swapchain view index out of bounds",
            )));
        }

        let pixels: &[u8] = if self.swizzle_rb {
            self.swizzle_scratch.clear();
            self.swizzle_scratch.reserve(rgba.len());
            for px in rgba.as_chunks::<4>().0 {
                self.swizzle_scratch
                    .extend_from_slice(&[px[2], px[1], px[0], px[3]]);
            }
            &self.swizzle_scratch
        } else {
            rgba
        };

        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            pixels,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(self.width * 4),
                rows_per_image: Some(self.height),
            },
            wgpu::Extent3d {
                width: self.width,
                height: self.height,
                depth_or_array_layers: 1,
            },
        );
        self.pending_sync_idx = Some(idx);
        Ok(())
    }

    fn encode_pending_layout_sync(&self, encoder: &mut wgpu::CommandEncoder) {
        let Some(idx) = self.pending_sync_idx else {
            return;
        };
        let Some(view) = self.views.get(idx) else {
            return;
        };
        // Transition the wrapped `VkImage` back from `TRANSFER_DST_OPTIMAL` to
        // `COLOR_ATTACHMENT_OPTIMAL` so OpenXR `xrReleaseSwapchainImage` and future ring-buffer
        // acquisitions agree with `wgpu`'s tracked `TextureUses::COLOR_TARGET` state.
        let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("relic-openxr-quad-layout-sync"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
    }

    fn release_pending_image(&mut self) -> Result<(), XrError> {
        if self.pending_sync_idx.take().is_some() {
            self.handle.release_image().map_err(runtime_err)?;
            self.has_image = true;
        }
        Ok(())
    }

    pub(super) fn composition_layer<'a>(
        &'a self,
        space: &'a openxr::Space,
    ) -> Option<openxr::CompositionLayerQuad<'a, openxr::Vulkan>> {
        let [w_m, h_m] = self.state.size_meters;
        if !self.has_image
            || !self.state.visible
            || !w_m.is_finite()
            || !h_m.is_finite()
            || w_m <= 0.0
            || h_m <= 0.0
        {
            return None;
        }
        let mut flags = openxr::CompositionLayerFlags::BLEND_TEXTURE_SOURCE_ALPHA;
        if self.state.unpremultiplied_alpha {
            flags |= openxr::CompositionLayerFlags::UNPREMULTIPLIED_ALPHA;
        }
        Some(
            openxr::CompositionLayerQuad::new()
                .layer_flags(flags)
                .space(space)
                .eye_visibility(openxr::EyeVisibility::BOTH)
                .sub_image(
                    openxr::SwapchainSubImage::new()
                        .swapchain(&self.handle)
                        .image_array_index(0)
                        .image_rect(openxr::Rect2Di {
                            offset: openxr::Offset2Di { x: 0, y: 0 },
                            extent: openxr::Extent2Di {
                                width: self.width as i32,
                                height: self.height as i32,
                            },
                        }),
                )
                .pose(to_openxr_pose(self.state.pose))
                .size(openxr::Extent2Df {
                    width: w_m,
                    height: h_m,
                }),
        )
    }
}

/// Records `COLOR_ATTACHMENT_OPTIMAL` layout-sync transitions for all dirty [`QuadSwapchain`]s
/// onto an active frame `encoder` right before `queue.submit`.
pub(super) fn encode_pending_layout_syncs(
    quads: &[QuadSwapchain],
    encoder: &mut wgpu::CommandEncoder,
) {
    for quad in quads {
        quad.encode_pending_layout_sync(encoder);
    }
}

/// Releases all swapchain images whose layout-sync transitions were just submitted to `queue`.
pub(super) fn release_pending_images(quads: &mut [QuadSwapchain]) -> Result<(), XrError> {
    let mut first_err: Option<XrError> = None;
    for quad in quads {
        if let Err(err) = quad.release_pending_image()
            && first_err.is_none()
        {
            first_err = Some(err);
        }
    }
    match first_err {
        Some(err) => Err(err),
        None => Ok(()),
    }
}

/// Flushes and releases any pending quad uploads in a single standalone submission when a frame
/// ends without rendering 3D views (such as [`super::OpenXrBackend::end_empty_frame`]).
pub(super) fn flush_pending_standalone(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    quads: &mut [QuadSwapchain],
) -> Result<(), XrError> {
    if !quads.iter().any(QuadSwapchain::has_pending_sync) {
        return Ok(());
    }
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("relic-openxr-quad-batch-upload"),
    });
    encode_pending_layout_syncs(quads, &mut encoder);
    queue.submit([encoder.finish()]);
    release_pending_images(quads)
}
