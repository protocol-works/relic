//! Single-pass stereoscopic (`VK_KHR_multiview`) 2-layer `D2Array` attachment helpers
//! ([`StereoMultiviewAttachments`], [`MultiviewTarget`]).

use std::num::NonZeroU32;

use super::foveation::{self, FoveationMap, MultiviewColor};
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
    /// Optional sub-viewport `[width, height]` in pixels (`(0, 0, vw, vh)`) for Dynamic
    /// Resolution Scaling (`None` renders to the full `(width, height)` target extent).
    pub viewport: Option<[u32; 2]>,
    /// Density map of the destination image, on a foveated swapchain. The attachments must then
    /// come from [`TargetFormats::create_stereo_attachment`].
    pub foveation: Option<&'a FoveationMap>,
}

impl<'a> MultiviewTarget<'a> {
    /// Restricts rendering to a top-left sub-viewport `(0, 0, vw, vh)` clamped to
    /// `1..=self.width` and `1..=self.height` for Dynamic Resolution Scaling.
    #[inline]
    #[must_use]
    pub fn with_viewport(mut self, width: u32, height: u32) -> Self {
        let max_w = self.width.max(1);
        let max_h = self.height.max(1);
        self.viewport = Some([width.clamp(1, max_w), height.clamp(1, max_h)]);
        self
    }

    /// Clears any sub-viewport override, rendering to the full `(width, height)` target extent.
    #[inline]
    #[must_use]
    pub const fn without_viewport(mut self) -> Self {
        self.viewport = None;
        self
    }

    /// Clamped sub-viewport `[vw, vh]` if configured, or `None` when rendering full-target.
    #[inline]
    pub fn clamped_viewport(self) -> Option<[u32; 2]> {
        let max_w = self.width.max(1);
        let max_h = self.height.max(1);
        self.viewport
            .map(|[w, h]| [w.clamp(1, max_w), h.clamp(1, max_h)])
    }

    /// Active pixel extent `[vw, vh]` rendered this frame (clamped [`Self::viewport`] when
    /// `Some`, otherwise `[self.width.max(1), self.height.max(1)]`).
    #[inline]
    pub fn active_extent(self) -> [u32; 2] {
        self.clamped_viewport()
            .unwrap_or([self.width.max(1), self.height.max(1)])
    }

    /// [`Self::formats`] as the passes of this target are: foveated exactly when there is a map.
    #[inline]
    pub(crate) fn pass_formats(self) -> TargetFormats {
        TargetFormats {
            foveated: self.foveation.is_some(),
            ..self.formats
        }
    }

    fn begin<'e>(
        self,
        encoder: &'e mut wgpu::CommandEncoder,
        desc: &wgpu::RenderPassDescriptor<'_>,
    ) -> wgpu::RenderPass<'e> {
        foveation::begin_render_pass(encoder, desc, self.foveation)
    }

    /// Begins a fragment-free (`color_attachments: &[]`) single-pass stereoscopic
    /// (`multiview_mask = 0b11`) depth pre-pass clearing both layers to `1.0` and storing depth
    /// for `HiZPyramid` reduction and [`Self::begin_after_depth_prepass`].
    #[cfg(feature = "compute")]
    pub(crate) fn begin_depth_prepass<'e>(
        self,
        encoder: &'e mut wgpu::CommandEncoder,
        timestamps: Option<wgpu::RenderPassTimestampWrites<'_>>,
    ) -> wgpu::RenderPass<'e> {
        self.begin(
            encoder,
            &wgpu::RenderPassDescriptor {
                label: Some("relic-xr-multiview-depth-prepass"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: self.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: timestamps,
                occlusion_query_set: None,
                multiview_mask: STEREO_MULTIVIEW_MASK,
            },
        )
    }

    /// Begins a continuation fragment-free single-pass stereoscopic (`multiview_mask = 0b11`)
    /// depth pre-pass loading the already-populated 2-layer depth attachment (`LoadOp::Load`) and
    /// storing updated depth (`StoreOp::Store`).
    #[cfg(feature = "compute")]
    pub(crate) fn begin_depth_prepass_load<'e>(
        self,
        encoder: &'e mut wgpu::CommandEncoder,
    ) -> wgpu::RenderPass<'e> {
        self.begin(
            encoder,
            &wgpu::RenderPassDescriptor {
                label: Some("relic-xr-multiview-depth-prepass-late"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: self.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: STEREO_MULTIVIEW_MASK,
            },
        )
    }

    /// Begins the single-pass stereoscopic (`multiview_mask = 0b11`) main color pass after
    /// [`Self::begin_depth_prepass`], clearing color to `clear`, loading the pre-populated 2-layer
    /// depth attachment (`LoadOp::Load`), and discarding transient MSAA color and depth on chip at
    /// pass completion (`StoreOp::Discard`).
    #[cfg(feature = "compute")]
    pub(crate) fn begin_after_depth_prepass<'e>(
        self,
        encoder: &'e mut wgpu::CommandEncoder,
        clear: wgpu::Color,
        timestamps: Option<wgpu::RenderPassTimestampWrites<'_>>,
    ) -> wgpu::RenderPass<'e> {
        let (view, resolve_target, color_store) = match self.msaa_view {
            Some(msaa) => (msaa, Some(self.color_view), wgpu::StoreOp::Discard),
            None => (self.color_view, None, wgpu::StoreOp::Store),
        };
        self.begin(
            encoder,
            &wgpu::RenderPassDescriptor {
                label: Some("relic-xr-multiview-after-prepass"),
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
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Discard,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: timestamps,
                occlusion_query_set: None,
                multiview_mask: STEREO_MULTIVIEW_MASK,
            },
        )
    }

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
        self.begin(
            encoder,
            &wgpu::RenderPassDescriptor {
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
            },
        )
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
    /// Allocates a `2`-layer `D2Array` depth texture (plus a transient `2`-layer `D2Array` MSAA
    /// color texture when `formats.samples > 1` and [`crate::supports_multisample_array`] is
    /// enabled on `device`) for per-eye dimensions `(width, height)`.
    ///
    /// Both the transient MSAA color attachment (`resolve_target = color_view`) and MSAA depth
    /// attachment use [`wgpu::StoreOp::Discard`] inside `MultiviewTarget::begin_clear_pass` so
    /// tile-based mobile GPUs (such as Adreno 740 on Quest 3) resolve `2×`/`4×` MSAA entirely in
    /// on-chip GMEM without flushing multisampled tiles to DRAM. When `device` lacks
    /// [`wgpu::Features::MULTISAMPLE_ARRAY`], `samples` degrades gracefully to `1`.
    pub fn new(device: &wgpu::Device, width: u32, height: u32, formats: TargetFormats) -> Self {
        let (width, height) = (width.max(1), height.max(1));
        let samples = crate::normalize_multiview_samples(device, formats.samples);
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
        let msaa_view = (samples > 1).then(|| {
            formats
                .create_stereo_attachment(
                    device,
                    &wgpu::TextureDescriptor {
                        label: Some("relic-xr-multiview-msaa"),
                        size,
                        mip_level_count: 1,
                        sample_count: samples,
                        dimension: wgpu::TextureDimension::D2,
                        format: formats.color,
                        usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                            | wgpu::TextureUsages::TRANSIENT_ATTACHMENT,
                        view_formats: &[],
                    },
                )
                .create_view(&array_view_desc)
        });
        let depth_view = formats
            .create_stereo_attachment(
                device,
                &wgpu::TextureDescriptor {
                    label: Some("relic-xr-multiview-depth"),
                    size,
                    mip_level_count: 1,
                    sample_count: samples,
                    dimension: wgpu::TextureDimension::D2,
                    format: formats.depth,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                        | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                },
            )
            .create_view(&array_view_desc);
        Self {
            width,
            height,
            formats: TargetFormats { samples, ..formats },
            msaa_view,
            depth_view,
        }
    }

    /// Reallocates attachments only when `(width, height)` or normalized `formats` (including MSAA
    /// sample count `1`, `2`, or `4`) changes.
    pub fn ensure_size(
        &mut self,
        device: &wgpu::Device,
        width: u32,
        height: u32,
        formats: TargetFormats,
    ) -> bool {
        let (w, h) = (width.max(1), height.max(1));
        let samples = crate::normalize_multiview_samples(device, formats.samples);
        let norm = TargetFormats { samples, ..formats };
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
    ///
    /// Attachments for a foveated swapchain are made with [`TargetFormats::foveated`].
    #[inline]
    pub fn target<'a>(&'a self, color: impl Into<MultiviewColor<'a>>) -> MultiviewTarget<'a> {
        let color = color.into();
        MultiviewTarget {
            color_view: color.view,
            msaa_view: self.msaa_view.as_ref(),
            depth_view: &self.depth_view,
            width: self.width,
            height: self.height,
            formats: self.formats,
            viewport: None,
            foveation: color.foveation,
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

    #[test]
    fn stereo_and_multiview_with_viewport_clamps_and_renders_sub_extent() {
        let Ok(gpu) = GpuContext::headless_with(GpuContextOptions::new().with_multiview(true))
        else {
            return;
        };

        let (w, h) = (64_u32, 64_u32);
        let formats = TargetFormats::single_sample();
        let stereo_off = crate::xr::StereoOffscreenTargets::new(&gpu.device, w, h, formats);
        let base_stereo = stereo_off.targets();
        assert_eq!(base_stereo.viewport, None);
        assert_eq!(base_stereo.active_extent(), [64, 64]);
        assert_eq!(base_stereo.with_viewport(0, 0).viewport, Some([1, 1]));
        assert_eq!(base_stereo.with_viewport(999, 500).viewport, Some([64, 64]));
        let sub_stereo = base_stereo.with_viewport(32, 24);
        assert_eq!(sub_stereo.viewport, Some([32, 24]));
        assert_eq!(sub_stereo.active_extent(), [32, 24]);
        assert_eq!(sub_stereo.without_viewport().viewport, None);

        let mv_att = StereoMultiviewAttachments::new(&gpu.device, w, h, formats);
        let dummy_tex = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("test-mv-clamp-color"),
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
        let dummy_array_view = dummy_tex.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            base_array_layer: 0,
            array_layer_count: Some(2),
            ..Default::default()
        });
        let base_mv = mv_att.target(&dummy_array_view);
        assert_eq!(base_mv.viewport, None);
        assert_eq!(base_mv.active_extent(), [64, 64]);
        assert_eq!(base_mv.with_viewport(0, 0).clamped_viewport(), Some([1, 1]));
        assert_eq!(
            base_mv.with_viewport(200, 300).clamped_viewport(),
            Some([64, 64])
        );
        assert_eq!(
            base_mv.with_viewport(32, 24).without_viewport().viewport,
            None
        );

        // Large bright cube filling the entire frustum so full-extent rendering would paint all
        // 64×64 pixels; with `.with_viewport(32, 32)`, pixels outside (0..32, 0..32) must stay at
        // the dark clear color.
        let mut scene = Scene::new()
            .with_background(0x040608)
            .with_directional_light(DirectionalLight::new(Vec3::new(0.2, 0.7, 0.6), 3.0));
        let _ = scene.add_mesh(Mesh::new(
            BoxGeometry::cube(6.0),
            StandardMaterial::from_hex(0xf07828).with_roughness(0.4),
        ));
        let stereo_views = XrStereoViews::from_head_pose(
            XrPose::from_position(Vec3::new(0.0, 0.0, 5.0)),
            0.064,
            1.0,
            1.0,
        );

        let mut renderer = Renderer::new(&gpu.device, formats);
        renderer.set_depth_prepass(true);
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("test-drs-stereo-encoder"),
            });
        renderer.encode_stereo_into(
            &gpu.device,
            &gpu.queue,
            &mut encoder,
            &scene,
            &stereo_views,
            stereo_off.targets().with_viewport(32, 32),
        );
        gpu.queue.submit([encoder.finish()]);

        let left_rgba = stereo_off
            .left
            .read_rgba(&gpu.device, &gpu.queue)
            .expect("read left drs pixels");
        let mut inside_bright = 0_usize;
        let mut outside_bright = 0_usize;
        for y in 0..h as usize {
            for x in 0..w as usize {
                let r = left_rgba[(y * w as usize + x) * 4];
                if r > 60 {
                    if x < 32 && y < 32 {
                        inside_bright += 1;
                    } else {
                        outside_bright += 1;
                    }
                }
            }
        }
        assert!(
            inside_bright > 200,
            "sub-viewport (0..32, 0..32) must render bright cube (got {inside_bright})"
        );
        assert_eq!(
            outside_bright, 0,
            "pixels outside sub-viewport must remain clear background"
        );

        if supports_multiview(&gpu.device) {
            let mut mv_encoder =
                gpu.device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("test-drs-mv-encoder"),
                    });
            renderer.encode_stereo_multiview_into(
                &gpu.device,
                &gpu.queue,
                &mut mv_encoder,
                &scene,
                &stereo_views,
                mv_att.target(&dummy_array_view).with_viewport(32, 32),
            );
            let bpr = 256_u32;
            let readback = gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("test-drs-mv-readback"),
                size: u64::from(bpr * h),
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            mv_encoder.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    texture: &dummy_tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyBufferInfo {
                    buffer: &readback,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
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
            gpu.queue.submit([mv_encoder.finish()]);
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
            let mut mv_inside = 0_usize;
            let mut mv_outside = 0_usize;
            for y in 0..h as usize {
                for x in 0..w as usize {
                    if mapped[y * bpr as usize + x * 4] > 60 {
                        if x < 32 && y < 32 {
                            mv_inside += 1;
                        } else {
                            mv_outside += 1;
                        }
                    }
                }
            }
            assert!(
                mv_inside > 200,
                "multiview sub-viewport must render bright cube (got {mv_inside})"
            );
            assert_eq!(
                mv_outside, 0,
                "multiview pixels outside sub-viewport must remain clear background"
            );
        }
    }

    #[cfg(feature = "skinned")]
    #[test]
    fn multiview_supports_skinned_meshes_and_offscreen_render_targets() {
        use relic_core::{Camera, RenderTarget, Skeleton, SkinnedMesh};

        let Ok(gpu) = GpuContext::headless_with(GpuContextOptions::new().with_multiview(true))
        else {
            return;
        };
        if !supports_multiview(&gpu.device) {
            return;
        }

        let mut studio = Scene::new()
            .with_background(0xf05020)
            .with_directional_light(DirectionalLight::new(Vec3::new(0.0, 0.2, 1.0), 3.0));
        let _ = studio.add_mesh(Mesh::new(
            BoxGeometry::cube(2.0),
            StandardMaterial::from_hex(0xffa040).with_emissive(1.5),
        ));
        let rt_cam = Camera::perspective(
            Vec3::new(0.0, 0.0, 4.0),
            Vec3::ZERO,
            Vec3::Y,
            1.0,
            1.0,
            0.1,
            20.0,
        );

        let mut scene = Scene::new()
            .with_background(0x060a10)
            .with_directional_light(DirectionalLight::new(Vec3::new(0.3, 0.8, 0.5), 2.5));
        let rt = scene.add_render_target(RenderTarget::new(32, 32, rt_cam).with_scene(studio));
        let cube_mesh = BoxGeometry::cube(1.3).to_mesh_data();
        let vcount = cube_mesh.vertices.len();
        let _ = scene.add_skinned_mesh(SkinnedMesh::new(
            cube_mesh,
            vec![[0; 4]; vcount],
            vec![[1.0, 0.0, 0.0, 0.0]; vcount],
            Skeleton::new(Vec::new(), Vec::new()),
            StandardMaterial::from_hex(0xffffff)
                .with_albedo_map(rt.texture())
                .with_roughness(0.4),
        ));

        let (w, h) = (64_u32, 64_u32);
        let formats = TargetFormats::single_sample();
        let mut renderer = Renderer::new(&gpu.device, formats);
        assert!(
            renderer.can_encode_stereo_multiview(&gpu.device, &scene),
            "scenes with SkinnedMesh and RenderTarget must stay on single-pass multiview"
        );

        let color_tex = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("test-mv-skin-rt-color"),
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
        let stereo_views = XrStereoViews::from_head_pose(
            XrPose::from_position(Vec3::new(0.0, 0.0, 3.0)),
            0.5,
            1.0,
            1.0,
        );

        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("test-mv-skin-rt-encoder"),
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
            label: Some("test-mv-skin-rt-readback"),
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

        let count_warm = |buf: &[u8]| {
            (0..h as usize)
                .flat_map(|y| (0..w as usize).map(move |x| y * bpr as usize + x * 4))
                .filter(|&o| buf[o] > 80 && buf[o] > buf[o + 2] + 30)
                .count()
        };
        assert!(
            count_warm(left) > 50,
            "left multiview layer must render warm RenderTarget-textured SkinnedMesh"
        );
        assert!(
            count_warm(right) > 50,
            "right multiview layer must render warm RenderTarget-textured SkinnedMesh"
        );
        let diff_pixels = (0..h as usize)
            .flat_map(|y| (0..w as usize).map(move |x| y * bpr as usize + x * 4))
            .filter(|&o| left[o].abs_diff(right[o]) > 20)
            .count();
        assert!(
            diff_pixels > 30,
            "multiview SkinnedMesh layers must exhibit stereo parallax (diff_pixels={diff_pixels})"
        );
    }

    #[test]
    fn multiview_msaa_2x_and_4x_resolve_into_single_sample_array_swapchain() {
        let Ok(gpu) = GpuContext::headless_with(GpuContextOptions::new().with_multiview(true))
        else {
            return;
        };
        if !supports_multiview(&gpu.device) || !crate::supports_multisample_array(&gpu.device) {
            return;
        }

        let mut scene = Scene::new()
            .with_background(0x081018)
            .with_directional_light(DirectionalLight::new(Vec3::new(0.3, 0.8, 0.4), 2.5));
        scene.add_mesh(Mesh::new(
            BoxGeometry::cube(1.2),
            StandardMaterial::from_hex(0xe87830).with_roughness(0.35),
        ));
        scene.add_mesh(
            Mesh::new(
                BoxGeometry::new(0.5, 1.4, 0.1),
                StandardMaterial::from_hex(0x55cc66)
                    .with_alpha_cutoff(0.5)
                    .with_alpha_to_coverage(true),
            )
            .with_xyz(0.35, 0.0, 0.4),
        );

        let (w, h) = (64_u32, 64_u32);
        let base_formats = TargetFormats::single_sample();
        let color_tex = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("test-mv-msaa-resolve-color"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 2,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: base_formats.color,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let color_array_view = color_tex.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            base_array_layer: 0,
            array_layer_count: Some(2),
            ..Default::default()
        });

        let mut attachments = StereoMultiviewAttachments::new(&gpu.device, w, h, base_formats);
        let mut renderer = Renderer::new(&gpu.device, base_formats);
        let mask_verts = [[-4.0_f32, -4.0], [-2.5, -4.0], [-2.5, -2.5]];
        let mask_indices = [0_u32, 1, 2];
        renderer.set_hidden_area_masks(Some((&mask_verts, &mask_indices)), None);

        let stereo_views = XrStereoViews::from_head_pose(
            XrPose::from_position(Vec3::new(0.0, 0.0, 3.0)),
            0.4,
            1.0,
            1.0,
        );

        for requested_samples in [2_u32, 4, 1] {
            if !crate::supports_multiview_samples(&gpu.device, requested_samples) {
                continue;
            }
            let req_formats = TargetFormats {
                samples: requested_samples,
                ..base_formats
            };
            assert!(attachments.ensure_size(&gpu.device, w, h, req_formats));
            assert_eq!(attachments.formats().samples, requested_samples);
            assert!(renderer.can_encode_stereo_multiview_with_samples(
                &gpu.device,
                &scene,
                requested_samples,
            ));
            renderer.configure_stereo_multiview(&gpu.device, req_formats);
            let _ = renderer.warm_scene(
                &gpu.device,
                &gpu.queue,
                &scene,
                crate::WarmBudget::unlimited(),
            );

            let mut encoder = gpu
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("test-mv-msaa-encoder"),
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
                label: Some("test-mv-msaa-readback"),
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
            let count_lit = |buf: &[u8]| {
                (0..h as usize)
                    .flat_map(|y| (0..w as usize).map(move |x| y * bpr as usize + x * 4))
                    .filter(|&o| buf[o] > 80 || buf[o + 1] > 80)
                    .count()
            };
            assert!(
                count_lit(left) > 50,
                "left eye must resolve {requested_samples}x multiview MSAA"
            );
            assert!(
                count_lit(right) > 50,
                "right eye must resolve {requested_samples}x multiview MSAA"
            );
        }
    }
}
