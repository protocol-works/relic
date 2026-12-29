//! Opt-in (`feature = "xr"`) stereoscopic render targets, external OpenXR swapchain attachment
//! wrappers, per-eye post-processing composers, and Side-by-Side / Red-Cyan Anaglyph display
//! compositors.
//!
//! Every pass in this module requires only [`wgpu::Features::empty()`] and
//! [`wgpu::Limits::downlevel_defaults()`], with `#![forbid(unsafe_code)]`.

mod composite;
mod foveation;
mod hidden_mask;
mod multiview;
mod space_warp;

use crate::context::{DEPTH_FORMAT, RenderError, TargetFormats};
use crate::post::{EffectComposer, PostProcessConfig};
use crate::target::OffscreenTarget;

pub use self::composite::{StereoCompositePass, StereoDisplayMode};
#[cfg(any(target_os = "linux", target_os = "android"))]
pub(crate) use self::foveation::DENSITY_MAP_FORMAT;
pub use self::foveation::{FoveationMap, MultiviewColor, supports_foveation};
pub(crate) use self::hidden_mask::{HiddenAreaMaskState, HiddenMaskPipeline};
pub(crate) use self::multiview::STEREO_MULTIVIEW_MASK;
pub use self::multiview::{MultiviewTarget, StereoMultiviewAttachments};
pub use self::space_warp::SpaceWarpMotionTarget;
pub(crate) use self::space_warp::{SpaceWarpMotionState, begin_space_warp_pass};

/// Destination attachments for one eye of a stereoscopic frame.
#[derive(Clone, Copy, Debug)]
pub enum EyeTarget<'a> {
    /// Renders into a Relic [`OffscreenTarget`] (with its own MSAA resolve and `Depth32Float`
    /// depth attachment).
    Offscreen(&'a OffscreenTarget),
    /// Renders directly into an external `1×` swapchain color [`wgpu::TextureView`] (such as an
    /// acquired OpenXR swapchain image), paired with a `Depth32Float` depth view and optional
    /// multisampled color view when `formats.samples > 1`.
    External {
        /// Destination `1×` color view (or resolve destination when `msaa_view` is `Some`).
        color_view: &'a wgpu::TextureView,
        /// Optional multisampled transient color view (`Some` iff `formats.samples > 1`).
        msaa_view: Option<&'a wgpu::TextureView>,
        /// Optional `Depth32Float` depth view matching `formats.samples` (`None` only when used as
        /// a color-only destination of [`EffectComposer`]).
        depth_view: Option<&'a wgpu::TextureView>,
        /// Target width in pixels (`>= 1`).
        width: u32,
        /// Target height in pixels (`>= 1`).
        height: u32,
        /// Attachment formats of this eye surface.
        formats: TargetFormats,
    },
}

impl<'a> EyeTarget<'a> {
    /// Wraps an [`OffscreenTarget`] as an [`EyeTarget`].
    #[inline]
    pub const fn from_offscreen(target: &'a OffscreenTarget) -> Self {
        Self::Offscreen(target)
    }

    /// Wraps a bare `1×` color-only destination view (suitable as the tone-mapped LDR output of
    /// [`crate::Renderer::encode_stereo_with_composer`]).
    #[inline]
    pub fn color_only_view(
        color_view: &'a wgpu::TextureView,
        width: u32,
        height: u32,
        color_format: wgpu::TextureFormat,
    ) -> Self {
        Self::External {
            color_view,
            msaa_view: None,
            depth_view: None,
            width: width.max(1),
            height: height.max(1),
            formats: TargetFormats {
                color: color_format,
                depth: DEPTH_FORMAT,
                samples: 1,
                foveated: false,
            },
        }
    }

    /// Target width in pixels.
    #[inline]
    pub fn width(self) -> u32 {
        match self {
            Self::Offscreen(t) => t.width(),
            Self::External { width, .. } => width.max(1),
        }
    }

    /// Target height in pixels.
    #[inline]
    pub fn height(self) -> u32 {
        match self {
            Self::Offscreen(t) => t.height(),
            Self::External { height, .. } => height.max(1),
        }
    }

    /// Aspect ratio (`width / height`).
    #[inline]
    pub fn aspect(self) -> f32 {
        self.width() as f32 / self.height() as f32
    }

    /// Attachment formats passes must compile against to draw into this eye target.
    #[inline]
    pub fn formats(self) -> TargetFormats {
        match self {
            Self::Offscreen(t) => t.formats(),
            Self::External { formats, .. } => TargetFormats {
                samples: formats.samples.max(1),
                ..formats
            },
        }
    }

    /// Whether this target owns a depth attachment.
    #[inline]
    pub fn has_depth(self) -> bool {
        match self {
            Self::Offscreen(t) => t.has_depth(),
            Self::External { depth_view, .. } => depth_view.is_some(),
        }
    }

    /// Resolved `1×` color [`wgpu::TextureView`].
    #[inline]
    pub fn resolve_view(self) -> &'a wgpu::TextureView {
        match self {
            Self::Offscreen(t) => t.resolve_view(),
            Self::External { color_view, .. } => color_view,
        }
    }

    /// Depth [`wgpu::TextureView`], if present.
    #[inline]
    pub fn depth_view(self) -> Option<&'a wgpu::TextureView> {
        match self {
            Self::Offscreen(t) => t.depth_view(),
            Self::External { depth_view, .. } => depth_view,
        }
    }

    /// Underlying [`OffscreenTarget`] when this eye is [`Self::Offscreen`].
    #[inline]
    pub const fn offscreen(self) -> Option<&'a OffscreenTarget> {
        match self {
            Self::Offscreen(t) => Some(t),
            Self::External { .. } => None,
        }
    }

    pub(crate) fn begin_depth_prepass<'e>(
        self,
        encoder: &'e mut wgpu::CommandEncoder,
        timestamps: Option<wgpu::RenderPassTimestampWrites<'_>>,
    ) -> Option<wgpu::RenderPass<'e>> {
        match self {
            Self::Offscreen(t) => t.begin_depth_prepass(encoder, timestamps),
            Self::External { depth_view, .. } => {
                let view = depth_view?;
                Some(encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("relic-xr-depth-prepass"),
                    color_attachments: &[],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(1.0),
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: timestamps,
                    occlusion_query_set: None,
                    multiview_mask: None,
                }))
            }
        }
    }

    #[cfg(feature = "compute")]
    pub(crate) fn begin_depth_prepass_load<'e>(
        self,
        encoder: &'e mut wgpu::CommandEncoder,
    ) -> Option<wgpu::RenderPass<'e>> {
        match self {
            Self::Offscreen(t) => t.begin_depth_prepass_load(encoder),
            Self::External { depth_view, .. } => {
                let view = depth_view?;
                Some(encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("relic-xr-depth-prepass-late"),
                    color_attachments: &[],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                }))
            }
        }
    }

    pub(crate) fn begin_clear_pass<'e>(
        self,
        encoder: &'e mut wgpu::CommandEncoder,
        clear: wgpu::Color,
        preserve_msaa: bool,
        store_depth: bool,
        timestamps: Option<wgpu::RenderPassTimestampWrites<'_>>,
    ) -> wgpu::RenderPass<'e> {
        match self {
            Self::Offscreen(t) => {
                t.begin_clear_pass(encoder, clear, preserve_msaa, store_depth, timestamps)
            }
            Self::External {
                color_view,
                msaa_view,
                depth_view,
                ..
            } => begin_external_pass(
                encoder,
                "relic-xr-clear-pass",
                color_view,
                msaa_view,
                depth_view,
                wgpu::LoadOp::Clear(clear),
                wgpu::LoadOp::Clear(1.0),
                preserve_msaa,
                store_depth,
                timestamps,
            ),
        }
    }

    pub(crate) fn begin_after_depth_prepass<'e>(
        self,
        encoder: &'e mut wgpu::CommandEncoder,
        clear: wgpu::Color,
        preserve_msaa: bool,
        store_depth: bool,
        timestamps: Option<wgpu::RenderPassTimestampWrites<'_>>,
    ) -> wgpu::RenderPass<'e> {
        match self {
            Self::Offscreen(t) => {
                t.begin_after_depth_prepass(encoder, clear, preserve_msaa, store_depth, timestamps)
            }
            Self::External {
                color_view,
                msaa_view,
                depth_view,
                ..
            } => begin_external_pass(
                encoder,
                "relic-xr-after-prepass",
                color_view,
                msaa_view,
                depth_view,
                wgpu::LoadOp::Clear(clear),
                wgpu::LoadOp::Load,
                preserve_msaa,
                store_depth,
                timestamps,
            ),
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal helper assembling one external swapchain wgpu::RenderPassDescriptor"
)]
fn begin_external_pass<'e>(
    encoder: &'e mut wgpu::CommandEncoder,
    label: &'static str,
    color_view: &wgpu::TextureView,
    msaa_view: Option<&wgpu::TextureView>,
    depth_view: Option<&wgpu::TextureView>,
    color_load: wgpu::LoadOp<wgpu::Color>,
    depth_load: wgpu::LoadOp<f32>,
    preserve_msaa: bool,
    store_depth: bool,
    timestamps: Option<wgpu::RenderPassTimestampWrites<'_>>,
) -> wgpu::RenderPass<'e> {
    let (view, resolve_target) = match msaa_view {
        Some(msaa) => (msaa, Some(color_view)),
        None => (color_view, None),
    };
    let color_store = if msaa_view.is_some() && !preserve_msaa {
        wgpu::StoreOp::Discard
    } else {
        wgpu::StoreOp::Store
    };
    let depth_store = if store_depth {
        wgpu::StoreOp::Store
    } else {
        wgpu::StoreOp::Discard
    };
    encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(label),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view,
            depth_slice: None,
            resolve_target,
            ops: wgpu::Operations {
                load: color_load,
                store: color_store,
            },
        })],
        depth_stencil_attachment: depth_view.map(|dv| wgpu::RenderPassDepthStencilAttachment {
            view: dv,
            depth_ops: Some(wgpu::Operations {
                load: depth_load,
                store: depth_store,
            }),
            stencil_ops: None,
        }),
        timestamp_writes: timestamps,
        occlusion_query_set: None,
        multiview_mask: None,
    })
}

/// Pair of left and right [`EyeTarget`] destinations rendered in one stereoscopic frame.
#[derive(Clone, Copy, Debug)]
pub struct StereoTarget<'a> {
    /// Left-eye render destination.
    pub left: EyeTarget<'a>,
    /// Right-eye render destination.
    pub right: EyeTarget<'a>,
    /// Optional sub-viewport `[width, height]` in pixels (`(0, 0, vw, vh)`) for Dynamic
    /// Resolution Scaling (`None` renders to each eye's full target extent).
    pub viewport: Option<[u32; 2]>,
}

impl<'a> StereoTarget<'a> {
    /// Creates a [`StereoTarget`] from explicit left and right [`EyeTarget`]s.
    #[inline]
    pub const fn new(left: EyeTarget<'a>, right: EyeTarget<'a>) -> Self {
        Self {
            left,
            right,
            viewport: None,
        }
    }

    /// Creates a [`StereoTarget`] backed by two Relic [`OffscreenTarget`]s.
    #[inline]
    pub const fn from_offscreen(left: &'a OffscreenTarget, right: &'a OffscreenTarget) -> Self {
        Self {
            left: EyeTarget::Offscreen(left),
            right: EyeTarget::Offscreen(right),
            viewport: None,
        }
    }

    /// Creates a [`StereoTarget`] backed by external `1×` swapchain color [`wgpu::TextureView`]s
    /// (for example acquired from an OpenXR `XrSwapchain`) paired with reusable depth / MSAA
    /// attachments in `attachments`.
    #[inline]
    pub fn from_swapchain_views(
        left_color: &'a wgpu::TextureView,
        right_color: &'a wgpu::TextureView,
        attachments: &'a StereoSwapchainAttachments,
    ) -> Self {
        attachments.targets(left_color, right_color)
    }

    /// Creates a lightweight color-only [`StereoTarget`] over two `1×` swapchain
    /// [`wgpu::TextureView`]s for [`crate::Renderer::encode_stereo_with_composer`] (where the
    /// [`EffectComposer`] owns the HDR + MSAA + depth scene buffers).
    #[inline]
    pub fn from_color_only_views(
        left_color: &'a wgpu::TextureView,
        right_color: &'a wgpu::TextureView,
        width: u32,
        height: u32,
        color_format: wgpu::TextureFormat,
    ) -> Self {
        Self {
            left: EyeTarget::color_only_view(left_color, width, height, color_format),
            right: EyeTarget::color_only_view(right_color, width, height, color_format),
            viewport: None,
        }
    }

    /// Restricts rendering on both eyes to a top-left sub-viewport `(0, 0, vw, vh)`, clamped to
    /// `1..=eye_extent` for Dynamic Resolution Scaling.
    #[inline]
    #[must_use]
    pub fn with_viewport(mut self, width: u32, height: u32) -> Self {
        let max_w = self.left.width().min(self.right.width()).max(1);
        let max_h = self.left.height().min(self.right.height()).max(1);
        self.viewport = Some([width.clamp(1, max_w), height.clamp(1, max_h)]);
        self
    }

    /// Clears any sub-viewport override, rendering to each eye's full target extent.
    #[inline]
    #[must_use]
    pub const fn without_viewport(mut self) -> Self {
        self.viewport = None;
        self
    }

    /// Clamped sub-viewport `[vw, vh]` for `eye`, or `None` when rendering full-target.
    #[inline]
    pub fn clamped_viewport_for(self, eye: EyeTarget<'_>) -> Option<[u32; 2]> {
        let max_w = eye.width().max(1);
        let max_h = eye.height().max(1);
        self.viewport
            .map(|[w, h]| [w.clamp(1, max_w), h.clamp(1, max_h)])
    }

    /// Active pixel extent `[vw, vh]` rendered on the left eye this frame (clamped
    /// [`Self::viewport`] when `Some`, otherwise `[self.width(), self.height()]`).
    #[inline]
    pub fn active_extent(self) -> [u32; 2] {
        self.clamped_viewport_for(self.left)
            .unwrap_or([self.width(), self.height()])
    }

    /// Left-eye pixel width.
    #[inline]
    pub fn width(self) -> u32 {
        self.left.width()
    }

    /// Left-eye pixel height.
    #[inline]
    pub fn height(self) -> u32 {
        self.left.height()
    }

    /// Attachment formats of the left eye target.
    #[inline]
    pub fn formats(self) -> TargetFormats {
        self.left.formats()
    }
}

impl<'a> From<(&'a OffscreenTarget, &'a OffscreenTarget)> for StereoTarget<'a> {
    #[inline]
    fn from((left, right): (&'a OffscreenTarget, &'a OffscreenTarget)) -> Self {
        Self::from_offscreen(left, right)
    }
}

/// Owned pair of left and right [`OffscreenTarget`]s for headless stereo rendering, testing, or
/// desktop/web stereo compositing ([`StereoCompositePass`]).
#[derive(Debug)]
pub struct StereoOffscreenTargets {
    /// Left-eye offscreen target.
    pub left: OffscreenTarget,
    /// Right-eye offscreen target.
    pub right: OffscreenTarget,
}

impl StereoOffscreenTargets {
    /// Allocates left and right `width × height` color + depth targets with `formats`.
    pub fn new(device: &wgpu::Device, width: u32, height: u32, formats: TargetFormats) -> Self {
        Self {
            left: OffscreenTarget::new(device, width, height, formats),
            right: OffscreenTarget::new(device, width, height, formats),
        }
    }

    /// Allocates lightweight `1×` color-only left and right targets suitable as LDR destinations
    /// of [`crate::Renderer::encode_stereo_with_composer`].
    pub fn new_color_only(
        device: &wgpu::Device,
        width: u32,
        height: u32,
        color_format: wgpu::TextureFormat,
    ) -> Self {
        Self {
            left: OffscreenTarget::new_color_only(device, width, height, color_format),
            right: OffscreenTarget::new_color_only(device, width, height, color_format),
        }
    }

    /// Reallocates both eye targets in place only when `(width, height)` changes. Returns `true`
    /// if either eye reallocated.
    pub fn ensure_size(&mut self, device: &wgpu::Device, width: u32, height: u32) -> bool {
        let l = self.left.ensure_size(device, width, height);
        let r = self.right.ensure_size(device, width, height);
        l || r
    }

    /// Ensures both eye targets are full color + depth targets matching `(width, height, formats)`.
    pub fn ensure_full(
        &mut self,
        device: &wgpu::Device,
        width: u32,
        height: u32,
        formats: TargetFormats,
    ) -> bool {
        let l = self.left.ensure_full(device, width, height, formats);
        let r = self.right.ensure_full(device, width, height, formats);
        l || r
    }

    /// Ensures both eye targets are lightweight `1×` color-only targets at `(width, height)`.
    pub fn ensure_color_only(
        &mut self,
        device: &wgpu::Device,
        width: u32,
        height: u32,
        color_format: wgpu::TextureFormat,
    ) -> bool {
        let l = self
            .left
            .ensure_color_only(device, width, height, color_format);
        let r = self
            .right
            .ensure_color_only(device, width, height, color_format);
        l || r
    }

    /// Per-eye width in pixels.
    #[inline]
    pub fn width(&self) -> u32 {
        self.left.width()
    }

    /// Per-eye height in pixels.
    #[inline]
    pub fn height(&self) -> u32 {
        self.left.height()
    }

    /// Per-eye aspect ratio (`width / height`).
    #[inline]
    pub fn aspect(&self) -> f32 {
        self.left.aspect()
    }

    /// Per-eye [`TargetFormats`].
    #[inline]
    pub fn formats(&self) -> TargetFormats {
        self.left.formats()
    }

    /// Borrows both eyes as a [`StereoTarget`].
    #[inline]
    pub const fn targets(&self) -> StereoTarget<'_> {
        StereoTarget::from_offscreen(&self.left, &self.right)
    }

    /// Reads back tightly packed RGBA8 pixels `(left_rgba, right_rgba)` from both eyes.
    pub fn read_rgba(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<(Vec<u8>, Vec<u8>), RenderError> {
        let left = self.left.read_rgba(device, queue)?;
        let right = self.right.read_rgba(device, queue)?;
        Ok((left, right))
    }
}

impl<'a> From<&'a StereoOffscreenTargets> for StereoTarget<'a> {
    #[inline]
    fn from(targets: &'a StereoOffscreenTargets) -> Self {
        targets.targets()
    }
}

/// Reusable per-eye `Depth32Float` (+ optional transient MSAA color) attachments for rendering
/// directly into external swapchain `1×` color [`wgpu::TextureView`]s (such as OpenXR swapchains)
/// with zero per-frame GPU allocations.
#[derive(Debug)]
pub struct StereoSwapchainAttachments {
    width: u32,
    height: u32,
    formats: TargetFormats,
    left_msaa: Option<wgpu::TextureView>,
    right_msaa: Option<wgpu::TextureView>,
    left_depth: wgpu::TextureView,
    right_depth: wgpu::TextureView,
}

impl StereoSwapchainAttachments {
    /// Allocates reusable depth (and optional `samples > 1` MSAA color) views for a pair of
    /// `width × height` external swapchain images.
    pub fn new(device: &wgpu::Device, width: u32, height: u32, formats: TargetFormats) -> Self {
        let (width, height) = (width.max(1), height.max(1));
        let samples = formats.samples.max(1);
        let size = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        let make_view = |label: &str, format: wgpu::TextureFormat, usage: wgpu::TextureUsages| {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size,
                    mip_level_count: 1,
                    sample_count: samples,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage,
                    view_formats: &[],
                })
                .create_view(&wgpu::TextureViewDescriptor::default())
        };
        let msaa_pair = (samples > 1).then(|| {
            (
                make_view(
                    "relic-xr-left-msaa",
                    formats.color,
                    wgpu::TextureUsages::RENDER_ATTACHMENT,
                ),
                make_view(
                    "relic-xr-right-msaa",
                    formats.color,
                    wgpu::TextureUsages::RENDER_ATTACHMENT,
                ),
            )
        });
        let depth_usage =
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING;
        let left_depth = make_view("relic-xr-left-depth", formats.depth, depth_usage);
        let right_depth = make_view("relic-xr-right-depth", formats.depth, depth_usage);
        let (left_msaa, right_msaa) = match msaa_pair {
            Some((l, r)) => (Some(l), Some(r)),
            None => (None, None),
        };
        Self {
            width,
            height,
            formats: TargetFormats { samples, ..formats },
            left_msaa,
            right_msaa,
            left_depth,
            right_depth,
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
            samples: formats.samples.max(1),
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

    /// Pairs acquired `left_color` and `right_color` swapchain views with these attachments.
    #[inline]
    pub fn targets<'a>(
        &'a self,
        left_color: &'a wgpu::TextureView,
        right_color: &'a wgpu::TextureView,
    ) -> StereoTarget<'a> {
        StereoTarget {
            left: EyeTarget::External {
                color_view: left_color,
                msaa_view: self.left_msaa.as_ref(),
                depth_view: Some(&self.left_depth),
                width: self.width,
                height: self.height,
                formats: self.formats,
            },
            right: EyeTarget::External {
                color_view: right_color,
                msaa_view: self.right_msaa.as_ref(),
                depth_view: Some(&self.right_depth),
                width: self.width,
                height: self.height,
                formats: self.formats,
            },
            viewport: None,
        }
    }
}

/// Dedicated left and right [`EffectComposer`] instances so temporal post-processing stages
/// (`TaaConfig`, temporal SSR, temporal light shafts) keep independent history buffers per eye
/// without stereo parallax cross-talk.
///
/// Nothing warms the two by itself. To compile nothing in the first frame, call
/// [`EffectComposer::set_color_hook`] (if the renderer has a [`crate::ColorHook`]) and then
/// [`EffectComposer::warm_pipelines`] on each, and give each its own [`crate::RenderPassHook`]s.
#[derive(Debug)]
pub struct StereoComposer {
    /// Left-eye HDR post-processing composer.
    pub left: EffectComposer,
    /// Right-eye HDR post-processing composer.
    pub right: EffectComposer,
}

impl StereoComposer {
    /// Allocates left and right [`EffectComposer`]s with identical initial `config`.
    pub fn with_config(
        device: &wgpu::Device,
        width: u32,
        height: u32,
        samples: u32,
        config: PostProcessConfig,
    ) -> Self {
        Self {
            left: EffectComposer::with_config(device, width, height, samples, config),
            right: EffectComposer::with_config(device, width, height, samples, config),
        }
    }

    /// Updates [`PostProcessConfig`] on both eyes.
    pub fn set_config(&mut self, config: PostProcessConfig) {
        self.left.set_config(config);
        self.right.set_config(config);
    }

    /// Sets the internal render scale (`0.25..=1.0`) on both eye composers (applied when either
    /// temporal or single-pass `SGSR + RCAS` spatial upscaling is enabled).
    pub fn set_render_scale(&mut self, scale: f32) {
        self.left.set_render_scale(scale);
        self.right.set_render_scale(scale);
    }

    /// Active internal render scale of the left eye composer (`1.0` by default).
    #[inline]
    pub fn render_scale(&self) -> f32 {
        self.left.render_scale()
    }

    /// Whether either eye composer renders below its output resolution and upscales.
    #[inline]
    pub fn upscaling(&self) -> bool {
        self.left.upscaling() || self.right.upscaling()
    }

    /// Ensures both eye composers match `(width, height)`.
    pub fn ensure_output_size(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        self.left.ensure_output_size(device, width, height);
        self.right.ensure_output_size(device, width, height);
    }

    /// Resets TAA history on both eye composers (e.g. on a scene cut or teleport).
    pub fn reset_taa_history(&mut self) {
        self.left.reset_taa_history();
        self.right.reset_taa_history();
    }

    /// Whether either eye composer is still converging its TAA sequence.
    #[inline]
    pub fn taa_settling(&self) -> bool {
        self.left.taa_settling() || self.right.taa_settling()
    }
}
