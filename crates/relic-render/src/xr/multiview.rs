//! Single-pass stereoscopic (`VK_KHR_multiview`) 2-layer `D2Array` attachment helpers
//! ([`StereoMultiviewAttachments`], [`MultiviewTarget`]).

use std::num::NonZeroU32;

use crate::context::TargetFormats;

/// Multiview bitmask enabling layers `0` (left eye) and `1` (right eye) simultaneously.
pub(crate) const STEREO_MULTIVIEW_MASK: Option<NonZeroU32> = NonZeroU32::new(0b11);

/// Borrowed destination attachments for a single-pass stereoscopic (`VK_KHR_multiview`) frame.
#[derive(Clone, Copy, Debug)]
pub struct MultiviewTarget<'a> {
    /// Destination `2`-layer `D2Array` color [`wgpu::TextureView`] (or resolve destination when
    /// `msaa_view` is `Some`).
    pub color_view: &'a wgpu::TextureView,
    /// Optional `2`-layer `D2Array` multisampled transient color view (`Some` iff `samples > 1`).
    pub msaa_view: Option<&'a wgpu::TextureView>,
    /// `2`-layer `D2Array` `Depth32Float` depth view matching `formats.samples`.
    pub depth_view: &'a wgpu::TextureView,
    /// Per-eye width in pixels (`>= 1`).
    pub width: u32,
    /// Per-eye height in pixels (`>= 1`).
    pub height: u32,
    /// Attachment formats of the multiview surface.
    pub formats: TargetFormats,
}

impl<'a> MultiviewTarget<'a> {
    /// Begins a single-pass stereoscopic (`multiview_mask = 0b11`) render pass clearing color and
    /// depth, resolving MSAA into [`Self::color_view`] when multisampled, and discarding both
    /// transient MSAA color and depth on chip (`StoreOp::Discard`).
    pub(crate) fn begin_clear_pass<'e>(
        self,
        encoder: &'e mut wgpu::CommandEncoder,
        clear: wgpu::Color,
        timestamps: Option<wgpu::RenderPassTimestampWrites<'_>>,
    ) -> wgpu::RenderPass<'e> {
        let (view, resolve_target, color_store) = match self.msaa_view {
            Some(msaa) => (msaa, Some(self.color_view), wgpu::StoreOp::Discard),
            None => (self.color_view, None, wgpu::StoreOp::Store),
        };
        encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("relic-xr-multiview-pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view,
                depth_slice: None,
                resolve_target,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(clear),
                    store: color_store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: self.depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Discard,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: timestamps,
            occlusion_query_set: None,
            multiview_mask: STEREO_MULTIVIEW_MASK,
        })
    }
}

/// Reusable `2`-layer `D2Array` depth (+ optional MSAA color) attachments paired with an external
/// `2`-layer `D2Array` OpenXR swapchain color view for single-pass stereoscopic (`VK_KHR_multiview`)
/// rendering.
#[derive(Debug)]
pub struct StereoMultiviewAttachments {
    width: u32,
    height: u32,
    formats: TargetFormats,
    msaa_view: Option<wgpu::TextureView>,
    depth_view: wgpu::TextureView,
}

impl StereoMultiviewAttachments {
    /// Allocates a `2`-layer `D2Array` depth texture for per-eye dimensions `(width, height)`.
    ///
    /// Note: WebGPU / `wgpu` forbids `sample_count > 1` on `D2Array` (`depth_or_array_layers > 1`)
    /// textures, so `samples` is clamped to `1` here (`formats.samples` is normalized to `1`).
    /// Callers requesting hardware MSAA (`samples > 1`) should fall back to two-pass
    /// [`crate::Renderer::encode_stereo_into`].
    pub fn new(device: &wgpu::Device, width: u32, height: u32, formats: TargetFormats) -> Self {
        let (width, height) = (width.max(1), height.max(1));
        let samples = 1_u32;
        let size = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 2,
        };
        let array_view_desc = wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            base_array_layer: 0,
            array_layer_count: Some(2),
            ..Default::default()
        };
        let depth_view = device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("relic-xr-multiview-depth"),
                size,
                mip_level_count: 1,
                sample_count: samples,
                dimension: wgpu::TextureDimension::D2,
                format: formats.depth,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            })
            .create_view(&array_view_desc);
        Self {
            width,
            height,
            formats: TargetFormats { samples, ..formats },
            msaa_view: None,
            depth_view,
        }
    }

    /// Reallocates attachments only when `(width, height, formats)` changes.
    pub fn ensure_size(
        &mut self,
        device: &wgpu::Device,
        width: u32,
        height: u32,
        formats: TargetFormats,
    ) -> bool {
        let (w, h) = (width.max(1), height.max(1));
        let norm = TargetFormats {
            samples: 1,
            ..formats
        };
        if self.width == w && self.height == h && self.formats == norm {
            return false;
        }
        *self = Self::new(device, w, h, norm);
        true
    }

    /// Per-eye width in pixels.
    #[inline]
    pub const fn width(&self) -> u32 {
        self.width
    }

    /// Per-eye height in pixels.
    #[inline]
    pub const fn height(&self) -> u32 {
        self.height
    }

    /// Attachment formats.
    #[inline]
    pub const fn formats(&self) -> TargetFormats {
        self.formats
    }

    /// Pairs an acquired `2`-layer `D2Array` swapchain color view with these attachments.
    #[inline]
    pub fn target<'a>(&'a self, color_array_view: &'a wgpu::TextureView) -> MultiviewTarget<'a> {
        MultiviewTarget {
            color_view: color_array_view,
            msaa_view: self.msaa_view.as_ref(),
            depth_view: &self.depth_view,
            width: self.width,
            height: self.height,
            formats: self.formats,
        }
    }
}

#[cfg(test)]
mod tests {
    use glam::Vec3;
    use relic_core::{
        BoxGeometry, DirectionalLight, Mesh, Scene, StandardMaterial, XrPose, XrStereoViews,
    };

    use super::*;
    use crate::{GpuContext, GpuContextOptions, Renderer, supports_multiview};

    #[test]
    fn multiview_stereo_renders_distinct_left_and_right_layers_in_one_pass() {
        let Ok(gpu) = GpuContext::headless_with(GpuContextOptions::new().with_multiview(true))
        else {
            return;
        };
        if !supports_multiview(&gpu.device) {
            return;
        }

        let mut scene = Scene::new()
            .with_background(0x0c141f)
            .with_directional_light(DirectionalLight::new(Vec3::new(0.4, 0.9, 0.3), 2.5));
        let box_node = scene.add_mesh(Mesh::new(
            BoxGeometry::cube(1.2),
            StandardMaterial::from_hex(0xd96b27).with_roughness(0.35),
        ));
        let _ = box_node;

        let (w, h) = (64_u32, 64_u32);
        let formats = TargetFormats::single_sample();
        let color_tex = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("test-mv-color-array"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 2,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: formats.color,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let color_array_view = color_tex.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            base_array_layer: 0,
            array_layer_count: Some(2),
            ..Default::default()
        });
        let attachments = StereoMultiviewAttachments::new(&gpu.device, w, h, formats);
        let mut renderer = Renderer::new(&gpu.device, formats);
        assert!(renderer.can_encode_stereo_multiview(&gpu.device, &scene));

        let stereo_views = XrStereoViews::from_head_pose(
            XrPose::from_position(Vec3::new(0.0, 0.0, 3.0)),
            0.5,
            1.0,
            1.0,
        );

        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("test-mv-encoder"),
            });
        renderer.encode_stereo_multiview_into(
            &gpu.device,
            &gpu.queue,
            &mut encoder,
            &scene,
            &stereo_views,
            attachments.target(&color_array_view),
        );

        let bpr = 256_u32;
        let readback = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("test-mv-readback"),
            size: u64::from(bpr * h * 2),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        for layer in 0..2_u32 {
            encoder.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    texture: &color_tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d {
                        x: 0,
                        y: 0,
                        z: layer,
                    },
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyBufferInfo {
                    buffer: &readback,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: u64::from(layer * bpr * h),
                        bytes_per_row: Some(bpr),
                        rows_per_image: Some(h),
                    },
                },
                wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
            );
        }
        gpu.queue.submit([encoder.finish()]);

        let slice = readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            tx.send(res).expect("send map result");
        });
        gpu.device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("poll device");
        rx.recv().expect("map channel").expect("map buffer");

        let mapped = slice.get_mapped_range().expect("mapped range");
        let layer_bytes = (bpr * h) as usize;
        let left = &mapped[..layer_bytes];
        let right = &mapped[layer_bytes..layer_bytes * 2];

        // Both layers should render the orange box (not just background), and with 0.5m IPD the
        // two eye images must differ significantly due to stereo parallax.
        let count_bright = |buf: &[u8]| {
            (0..h as usize)
                .flat_map(|y| (0..w as usize).map(move |x| y * bpr as usize + x * 4))
                .filter(|&o| buf[o] > 80)
                .count()
        };
        assert!(count_bright(left) > 50, "left eye should render the cube");
        assert!(count_bright(right) > 50, "right eye should render the cube");

        let diff_pixels = (0..h as usize)
            .flat_map(|y| (0..w as usize).map(move |x| y * bpr as usize + x * 4))
            .filter(|&o| left[o].abs_diff(right[o]) > 20)
            .count();
        assert!(
            diff_pixels > 40,
            "left and right multiview layers must exhibit stereo parallax (diff_pixels={diff_pixels})"
        );
    }
}
