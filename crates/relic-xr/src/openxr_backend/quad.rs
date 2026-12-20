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
    has_image: bool,
    pub(super) state: XrQuadLayer,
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
            has_image: false,
            state: XrQuadLayer::default(),
        })
    }

    #[inline]
    pub(super) const fn extent(&self) -> [u32; 2] {
        [self.width, self.height]
    }

    /// Acquires the next quad swapchain image, uploads tight sRGB `RGBA8` pixels (`width * height *
    /// 4` bytes, top-to-bottom), transitions the Vulkan image layout back to
    /// `COLOR_ATTACHMENT_OPTIMAL`, and releases the swapchain image to the OpenXR compositor.
    pub(super) fn write_rgba(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        rgba: &[u8],
    ) -> Result<(), XrError> {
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

        let idx = self.handle.acquire_image().map_err(runtime_err)? as usize;
        self.handle
            .wait_image(openxr::Duration::INFINITE)
            .map_err(runtime_err)?;

        let upload_res = (|| -> Result<(), XrError> {
            let tex = self.textures.get(idx).ok_or_else(|| {
                XrError::Runtime(String::from("quad swapchain texture index out of bounds"))
            })?;
            let view = self.views.get(idx).ok_or_else(|| {
                XrError::Runtime(String::from("quad swapchain view index out of bounds"))
            })?;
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

            // Transition the wrapped `VkImage` back from `TRANSFER_DST_OPTIMAL` to
            // `COLOR_ATTACHMENT_OPTIMAL` so OpenXR `xrReleaseSwapchainImage` and future ring-buffer
            // acquisitions agree with `wgpu`'s tracked `TextureUses::COLOR_TARGET` state.
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("relic-openxr-quad-upload"),
            });
            {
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
            queue.submit([encoder.finish()]);
            Ok(())
        })();

        let release = self.handle.release_image();
        upload_res?;
        release.map_err(runtime_err)?;
        self.has_image = true;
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
