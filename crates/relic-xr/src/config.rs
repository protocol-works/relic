//! Safe configuration, session state machine, action bindings, frame descriptors, and errors for
//! `relic-xr`.

use std::fmt;

use relic_core::{
    DEFAULT_XR_FAR, DEFAULT_XR_IPD_METERS, DEFAULT_XR_NEAR, Ray, XrControllerState, XrHand, XrPose,
    XrStereoViews,
};
use relic_render::{DEFAULT_COLOR_FORMAT, RenderError, wgpu};

/// Default per-eye swapchain resolution (`1440 × 1584`) used by [`crate::HeadlessXrBackend`] when
/// no physical headset dictates a recommended view extent.
pub const DEFAULT_HEADLESS_EYE_EXTENT: [u32; 2] = [1440, 1584];

/// Errors raised by XR session creation, runtime polling, swapchain acquisition, or rendering.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum XrError {
    /// No OpenXR loader library or active runtime was found on this host.
    NoRuntime(String),
    /// A required OpenXR extension (such as `XR_KHR_vulkan_enable2`) is unsupported by the runtime.
    UnsupportedExtension(String),
    /// An OpenXR API call returned an error.
    Runtime(String),
    /// Vulkan graphics device or swapchain interop failed.
    Vulkan(String),
    /// Underlying `relic-render` GPU error.
    Render(RenderError),
    /// Attempted to render while the XR session was not in a running state.
    SessionNotRunning,
}

impl fmt::Display for XrError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoRuntime(e) => write!(f, "no OpenXR runtime available: {e}"),
            Self::UnsupportedExtension(ext) => {
                write!(f, "OpenXR runtime lacks required extension {ext}")
            }
            Self::Runtime(e) => write!(f, "OpenXR runtime error: {e}"),
            Self::Vulkan(e) => write!(f, "OpenXR Vulkan interop error: {e}"),
            Self::Render(e) => write!(f, "XR render error: {e}"),
            Self::SessionNotRunning => write!(f, "XR session is not currently running"),
        }
    }
}

impl std::error::Error for XrError {}

impl From<RenderError> for XrError {
    #[inline]
    fn from(err: RenderError) -> Self {
        Self::Render(err)
    }
}

/// Tracking reference space used to locate headset eyes and motion controllers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum XrReferenceSpace {
    /// Seated or standing origin anchored near the headset's initial pose
    /// (`XR_REFERENCE_SPACE_TYPE_LOCAL`).
    Local,
    /// Room-scale floor-level origin aligned with guardian bounds
    /// (`XR_REFERENCE_SPACE_TYPE_STAGE`, falling back gracefully to [`Self::Local`] on runtimes
    /// without a configured stage floor).
    #[default]
    Stage,
}

/// Composition environment blend mode requested from the XR runtime.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum XrBlendMode {
    /// Fully opaque virtual reality (`XR_ENVIRONMENT_BLEND_MODE_OPAQUE`).
    #[default]
    Opaque,
    /// Optical see-through additive display (`XR_ENVIRONMENT_BLEND_MODE_ADDITIVE`).
    Additive,
    /// Camera passthrough alpha compositing (`XR_ENVIRONMENT_BLEND_MODE_ALPHA_BLEND`).
    AlphaBlend,
}

/// Standard OpenXR controller interaction profile bindings enabled for [`XrActions`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum XrActionProfile {
    /// Binds Oculus / Meta Touch (`/interaction_profiles/oculus/touch_controller`), Valve Index
    /// (`/interaction_profiles/valve/index_controller`), and Khronos Simple Controller
    /// (`/interaction_profiles/khr/simple_controller`) fallback bindings together.
    #[default]
    UniversalTouchAndSimple,
    /// Minimal Khronos Simple Controller profile only (`/interaction_profiles/khr/simple_controller`).
    SimpleOnly,
}

/// Triangle mesh describing the hidden (lens-occluded) periphery of one stereo eye in tangent
/// space (`[tan_x, tan_y]` at `z = -1`), queried from `XR_KHR_visibility_mask`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct VisibilityMaskMesh {
    /// 2D tangent-space vertex positions (`[x, y]`).
    pub vertices: Vec<[f32; 2]>,
    /// Triangle-list vertex indices into [`Self::vertices`].
    pub indices: Vec<u32>,
}

impl VisibilityMaskMesh {
    /// Returns `true` when the mask contains at least one triangle.
    #[inline]
    pub fn is_non_empty(&self) -> bool {
        !self.vertices.is_empty() && self.indices.len() >= 3
    }
}

/// CPU/GPU clock performance hint requested from the XR runtime via `XR_EXT_performance_settings`
/// when supported.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum XrPerformanceLevel {
    /// Leave CPU and GPU clock selection entirely to the runtime.
    RuntimeDefault,
    /// Prioritize battery and thermal savings (`XR_PERF_SETTINGS_LEVEL_POWER_SAVINGS_EXT`).
    PowerSavings,
    /// Low, stable scene complexity (`XR_PERF_SETTINGS_LEVEL_SUSTAINED_LOW_EXT`).
    SustainedLow,
    /// Thermally sustainable high performance (`XR_PERF_SETTINGS_LEVEL_SUSTAINED_HIGH_EXT`).
    #[default]
    SustainedHigh,
    /// Maximum clock boost above the thermally sustainable range (`XR_PERF_SETTINGS_LEVEL_BOOST_EXT`).
    Boost,
}

/// Fixed Foveated Rendering (FFR) peripheral coarsening level requested from the XR runtime via
/// `XR_FB_foveation` + `XR_FB_foveation_configuration` when supported (`Off` by default).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum XrFoveationLevel {
    /// Full `1:1` fragment shading across the entire eye viewport (`XR_FOVEATION_LEVEL_NONE_FB`).
    #[default]
    Off,
    /// Mild peripheral coarsening (`XR_FOVEATION_LEVEL_LOW_FB`, `0°` vertical offset).
    Low,
    /// Balanced peripheral coarsening (`XR_FOVEATION_LEVEL_MEDIUM_FB`, `0°` vertical offset).
    Medium,
    /// Aggressive peripheral coarsening (`XR_FOVEATION_LEVEL_HIGH_FB`, `0°` vertical offset).
    High,
    /// Aggressive peripheral coarsening with the sharp foveal sweet spot shifted upward (`+5°`
    /// vertical offset) so lower peripheral and ground tiles shade more coarsely.
    HighTop,
}

/// How the headset's compositor sharpens the projection layer while it enlarges it to the display,
/// requested via `XR_FB_composition_layer_settings` when supported (`Off` by default).
///
/// The compositor filters every displayed frame, so its cost is paid at the display's refresh rate,
/// not at the application's.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum XrLayerSharpening {
    /// Plain bilinear filtering.
    #[default]
    Off,
    /// The cheap filter (`NORMAL_SHARPENING`).
    Normal,
    /// The best filter (`QUALITY_SHARPENING`, on Meta Quest its edge-aware Super Resolution),
    /// falling back to [`Self::Normal`] if the runtime rejects it.
    Quality,
}

/// Lifecycle state machine of an XR session (mirroring OpenXR `XrSessionState`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum XrSessionState {
    /// Session created; waiting for runtime readiness.
    #[default]
    Idle,
    /// The session has begun; the runtime leaves this state only once the frame loop submits.
    Ready,
    /// Session is synchronized with the compositor; frame loop ticks with `should_render = false`.
    Synchronized,
    /// Session renders visible frames (`should_render = true`), without input focus yet.
    Visible,
    /// Session renders visible frames and receives active controller action inputs.
    Focused,
    /// Runtime requested `xrEndSession`.
    Stopping,
    /// Session has exited or was lost; the host loop should terminate XR rendering.
    Exiting,
}

impl XrSessionState {
    /// Whether the session's frame loop (`xrWaitFrame` / `xrBeginFrame` / `xrEndFrame`) is active.
    ///
    /// Includes [`Self::Ready`]: OpenXR moves a begun session on to `SYNCHRONIZED` only after the
    /// application submits frames, so a loop that waits for `SYNCHRONIZED` first never starts.
    #[inline]
    pub const fn is_running(self) -> bool {
        matches!(
            self,
            Self::Ready | Self::Synchronized | Self::Visible | Self::Focused
        )
    }

    /// Whether the session has reached a terminal [`Self::Exiting`] state.
    #[inline]
    pub const fn is_exiting(self) -> bool {
        matches!(self, Self::Exiting)
    }
}

/// Configuration builder for creating an [`crate::XrSession`] (either a real OpenXR headset
/// session or a headless [`crate::MockXrSession`]).
#[derive(Clone, Debug, PartialEq)]
pub struct XrConfig {
    /// Application name reported to the OpenXR runtime.
    pub app_name: String,
    /// Application version integer reported to the OpenXR runtime.
    pub app_version: u32,
    /// Tracking reference space (`Stage` by default, with `Local` fallback).
    pub reference_space: XrReferenceSpace,
    /// Environment composition blend mode (`Opaque` VR by default).
    pub blend_mode: XrBlendMode,
    /// Controller interaction profile set bound for [`XrActions`].
    pub action_profile: XrActionProfile,
    /// MSAA sample count for per-eye rendering (`1` or `4`).
    pub samples: u32,
    /// Near clip distance in meters (`> 0`).
    pub near: f32,
    /// Far clip distance in meters (`> near`).
    pub far: f32,
    /// Fraction of the runtime's recommended eye resolution to render at, on each axis.
    pub render_scale: f32,
    /// CPU domain performance level hint requested via `XR_EXT_performance_settings` when
    /// supported ([`Self::with_performance_level`] sets both CPU and GPU to the same level;
    /// [`Self::with_domain_performance_levels`] configures them independently).
    pub performance_level: XrPerformanceLevel,
    /// GPU domain performance level hint requested via `XR_EXT_performance_settings` when
    /// supported.
    pub gpu_performance_level: XrPerformanceLevel,
    /// Preferred headset display refresh rate in Hz requested via `XR_FB_display_refresh_rate`
    /// when supported (`None` leaves the runtime's default refresh rate unchanged).
    pub refresh_rate_hz: Option<f32>,
    /// Whether to allocate `XR_FB_space_warp` (Application SpaceWarp) motion-vector and depth
    /// swapchains when the runtime supports it (`false` by default).
    pub space_warp: bool,
    /// Compositor sharpening requested via `XR_FB_composition_layer_settings` when supported (`Off`
    /// by default).
    pub layer_sharpening: XrLayerSharpening,
    /// Fixed Foveated Rendering level requested via `XR_FB_foveation` + `XR_FB_foveation_vulkan`
    /// (`Off` by default).
    pub foveation_level: XrFoveationLevel,
    /// Optional [`wgpu::Features`] to enable where the adapter has them (none by default).
    pub optional_features: wgpu::Features,
    /// Fallback per-eye pixel extent `[width, height]` used by [`crate::HeadlessXrBackend`].
    pub fallback_eye_extent: [u32; 2],
    /// Simulated interpupillary distance in meters used by [`crate::HeadlessXrBackend`].
    pub ipd_meters: f32,
    /// Simulated horizontal outward frustum asymmetry (`-0.85..=0.85`) used by
    /// [`crate::HeadlessXrBackend`].
    pub fov_asymmetry: f32,
}

impl Default for XrConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl XrConfig {
    /// Default VR configuration: `"Relic XR"`, [`XrReferenceSpace::Stage`], [`XrBlendMode::Opaque`],
    /// `1×` MSAA (or `4×` via [`Self::with_samples`]), `0.05..=200.0 m` clip planes, `64 mm` IPD.
    pub fn new() -> Self {
        Self {
            app_name: String::from("Relic XR"),
            app_version: 1,
            reference_space: XrReferenceSpace::Stage,
            blend_mode: XrBlendMode::Opaque,
            action_profile: XrActionProfile::UniversalTouchAndSimple,
            samples: 1,
            near: DEFAULT_XR_NEAR,
            far: DEFAULT_XR_FAR,
            render_scale: 1.0,
            performance_level: XrPerformanceLevel::SustainedHigh,
            gpu_performance_level: XrPerformanceLevel::SustainedHigh,
            refresh_rate_hz: None,
            space_warp: false,
            layer_sharpening: XrLayerSharpening::Off,
            foveation_level: XrFoveationLevel::Off,
            optional_features: wgpu::Features::empty(),
            fallback_eye_extent: DEFAULT_HEADLESS_EYE_EXTENT,
            ipd_meters: DEFAULT_XR_IPD_METERS,
            fov_asymmetry: 0.12,
        }
    }

    /// Sets the application name reported to OpenXR.
    #[must_use]
    pub fn with_app_name(mut self, name: impl Into<String>) -> Self {
        self.app_name = name.into();
        self
    }

    /// Sets the application version number reported to OpenXR.
    #[inline]
    #[must_use]
    pub const fn with_app_version(mut self, version: u32) -> Self {
        self.app_version = version;
        self
    }

    /// Selects [`XrReferenceSpace::Local`] or [`XrReferenceSpace::Stage`].
    #[inline]
    #[must_use]
    pub const fn with_reference_space(mut self, space: XrReferenceSpace) -> Self {
        self.reference_space = space;
        self
    }

    /// Selects the environment [`XrBlendMode`].
    #[inline]
    #[must_use]
    pub const fn with_blend_mode(mut self, blend_mode: XrBlendMode) -> Self {
        self.blend_mode = blend_mode;
        self
    }

    /// Selects the controller [`XrActionProfile`].
    #[inline]
    #[must_use]
    pub const fn with_action_profile(mut self, profile: XrActionProfile) -> Self {
        self.action_profile = profile;
        self
    }

    /// Sets per-eye MSAA sample count (`4` enables `4×` MSAA; values `< 4` use `1×`).
    #[inline]
    #[must_use]
    pub const fn with_samples(mut self, samples: u32) -> Self {
        self.samples = if samples >= 4 { 4 } else { 1 };
        self
    }

    /// Sets near and far clip distances in meters.
    #[inline]
    #[must_use]
    pub fn with_clip_planes(mut self, near: f32, far: f32) -> Self {
        let n = if near.is_finite() {
            near.max(1.0e-4)
        } else {
            DEFAULT_XR_NEAR
        };
        let f = if far.is_finite() {
            far.max(n + 1.0e-2)
        } else {
            DEFAULT_XR_FAR
        };
        self.near = n;
        self.far = f;
        self
    }

    /// Renders each eye at `scale` (`0.25..=2.0`) of the runtime's recommended resolution, for GPUs
    /// that cannot fill it. The runtime resamples the result.
    #[inline]
    #[must_use]
    pub const fn with_render_scale(mut self, scale: f32) -> Self {
        self.render_scale = if scale.is_finite() {
            scale.clamp(0.25, 2.0)
        } else {
            1.0
        };
        self
    }

    /// Sets both the CPU and GPU [`XrPerformanceLevel`] hints requested via
    /// `XR_EXT_performance_settings` when the runtime supports it.
    #[inline]
    #[must_use]
    pub const fn with_performance_level(mut self, level: XrPerformanceLevel) -> Self {
        self.performance_level = level;
        self.gpu_performance_level = level;
        self
    }

    /// Sets independent `(cpu, gpu)` [`XrPerformanceLevel`] hints requested via
    /// `XR_EXT_performance_settings` when the runtime supports it (for example
    /// `(XrPerformanceLevel::SustainedHigh, XrPerformanceLevel::Boost)` on standalone mobile
    /// headsets whose sustained thermal envelope budgets CPU and GPU domains jointly).
    #[inline]
    #[must_use]
    pub const fn with_domain_performance_levels(
        mut self,
        cpu: XrPerformanceLevel,
        gpu: XrPerformanceLevel,
    ) -> Self {
        self.performance_level = cpu;
        self.gpu_performance_level = gpu;
        self
    }

    /// Configured `(cpu, gpu)` [`XrPerformanceLevel`] hints.
    #[inline]
    pub const fn domain_performance_levels(&self) -> (XrPerformanceLevel, XrPerformanceLevel) {
        (self.performance_level, self.gpu_performance_level)
    }

    /// Requests a preferred display refresh rate in Hz (for example `Some(72.0)`, `Some(80.0)`, or
    /// `Some(90.0)`) via `XR_FB_display_refresh_rate` when supported. Non-finite or non-positive
    /// values clear the request back to `None` (runtime default).
    #[inline]
    #[must_use]
    pub fn with_refresh_rate(mut self, hz: Option<f32>) -> Self {
        self.refresh_rate_hz = hz.filter(|v| v.is_finite() && *v > 0.0);
        self
    }

    /// Enables or disables `XR_FB_space_warp` (Application SpaceWarp) motion-vector and depth
    /// swapchain allocation when supported by the runtime (`false` by default).
    #[inline]
    #[must_use]
    pub const fn with_space_warp(mut self, enabled: bool) -> Self {
        self.space_warp = enabled;
        self
    }

    /// Enables or disables hardware compositor contrast-adaptive sharpening via
    /// `XR_FB_composition_layer_settings` (`QUALITY_SHARPENING`, compatible with `XR_FB_space_warp`
    /// and falling back automatically to `NORMAL_SHARPENING` / off if rejected by the runtime;
    /// `false` by default). [`Self::with_layer_sharpening_mode`] can ask for the cheap filter.
    #[inline]
    #[must_use]
    pub const fn with_layer_sharpening(self, enabled: bool) -> Self {
        self.with_layer_sharpening_mode(if enabled {
            XrLayerSharpening::Quality
        } else {
            XrLayerSharpening::Off
        })
    }

    /// Chooses the compositor's sharpening filter (see [`XrLayerSharpening`]).
    #[inline]
    #[must_use]
    pub const fn with_layer_sharpening_mode(mut self, mode: XrLayerSharpening) -> Self {
        self.layer_sharpening = mode;
        self
    }

    /// Sets the [`XrFoveationLevel`] requested via `XR_FB_foveation` + `XR_FB_foveation_vulkan`
    /// (`Off` by default).
    #[inline]
    #[must_use]
    pub const fn with_foveation_level(mut self, level: XrFoveationLevel) -> Self {
        self.foveation_level = level;
        self
    }

    /// Asks for optional [`wgpu::Features`] (for example [`relic_render::SHADER_F16_FEATURES`]).
    /// The request is masked by what the adapter offers, so it never makes session creation fail.
    #[inline]
    #[must_use]
    pub const fn with_optional_features(mut self, features: wgpu::Features) -> Self {
        self.optional_features = features;
        self
    }

    /// Eye resolution for a runtime that recommends `recommended` pixels on one axis and accepts
    /// at most `max`.
    #[cfg(any(
        test,
        all(feature = "openxr", any(target_os = "linux", target_os = "android"))
    ))]
    pub(crate) fn scaled_extent(&self, recommended: u32, max: u32) -> u32 {
        let scaled = (f64::from(recommended) * f64::from(self.render_scale)).round() as u32;
        scaled.clamp(1, max.max(1))
    }
}

/// Clamps an optional Dynamic Resolution Scaling sub-extent `requested` into `1..=max_extent`,
/// aligning each axis down to an even pixel count (`>= 2` whenever `max_extent >= 2`) so stereo
/// sub-viewports and OpenXR `SwapchainSubImage::image_rect` extents stay tile- and chroma-aligned.
#[cfg(any(
    test,
    all(feature = "openxr", any(target_os = "linux", target_os = "android"))
))]
pub(crate) fn sanitize_sub_extent(requested: Option<[u32; 2]>, max_extent: [u32; 2]) -> [u32; 2] {
    let max_w = max_extent[0].max(1);
    let max_h = max_extent[1].max(1);
    let Some([req_w, req_h]) = requested else {
        return [max_w, max_h];
    };
    let align_axis = |req: u32, max: u32| -> u32 {
        let even_max = max & !1;
        if even_max >= 2 {
            (req.clamp(2, max) & !1).clamp(2, even_max)
        } else {
            1
        }
    };
    [align_axis(req_w, max_w), align_axis(req_h, max_h)]
}

impl XrConfig {
    /// Sets the per-eye resolution `[width, height]` used by [`crate::HeadlessXrBackend`].
    #[inline]
    #[must_use]
    pub fn with_eye_resolution(mut self, width: u32, height: u32) -> Self {
        self.fallback_eye_extent = [width.max(1), height.max(1)];
        self
    }

    /// Sets the simulated interpupillary distance in meters used by [`crate::HeadlessXrBackend`].
    #[inline]
    #[must_use]
    pub fn with_ipd_meters(mut self, ipd_meters: f32) -> Self {
        self.ipd_meters = if ipd_meters.is_finite() {
            ipd_meters.clamp(0.0, 0.150)
        } else {
            DEFAULT_XR_IPD_METERS
        };
        self
    }

    /// Sets the simulated outward horizontal frustum asymmetry (`-0.85..=0.85`) used by
    /// [`crate::HeadlessXrBackend`].
    #[inline]
    #[must_use]
    pub fn with_fov_asymmetry(mut self, asymmetry: f32) -> Self {
        self.fov_asymmetry = if asymmetry.is_finite() {
            asymmetry.clamp(-0.85, 0.85)
        } else {
            0.0
        };
        self
    }
}

/// Synchronized left and right motion controller action states for one [`XrFrame`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct XrActions {
    /// Left hand controller state.
    pub left: XrControllerState,
    /// Right hand controller state.
    pub right: XrControllerState,
}

impl Default for XrActions {
    fn default() -> Self {
        Self {
            left: XrControllerState::inactive(XrHand::Left),
            right: XrControllerState::inactive(XrHand::Right),
        }
    }
}

impl XrActions {
    /// Creates an [`XrActions`] pair from `left` and `right` controller states.
    #[inline]
    pub const fn new(left: XrControllerState, right: XrControllerState) -> Self {
        Self { left, right }
    }

    /// Returns the controller state for `hand`.
    #[inline]
    pub const fn controller(&self, hand: XrHand) -> &XrControllerState {
        match hand {
            XrHand::Left => &self.left,
            XrHand::Right => &self.right,
        }
    }

    /// Mutable controller state for `hand`.
    #[inline]
    pub fn controller_mut(&mut self, hand: XrHand) -> &mut XrControllerState {
        match hand {
            XrHand::Left => &mut self.left,
            XrHand::Right => &mut self.right,
        }
    }

    /// World- or tracking-space pointing [`Ray`] for `hand`, when active and tracked.
    #[inline]
    pub fn aim_ray(&self, hand: XrHand) -> Option<Ray> {
        self.controller(hand).aim_ray()
    }

    /// Transforms both hands' aim and grip poses from tracking space into world space via `origin`.
    #[inline]
    #[must_use]
    pub fn transformed_by(self, origin: XrPose) -> Self {
        Self {
            left: self.left.transformed_by(origin),
            right: self.right.transformed_by(origin),
        }
    }
}

/// Per-frame timing, stereo eye views, and controller inputs produced by [`crate::XrBackend::begin_frame`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct XrFrame {
    /// Zero-based monotonic frame index since session start.
    pub frame_index: u64,
    /// Runtime-predicted photon display timestamp in nanoseconds.
    pub predicted_display_time_nanos: i64,
    /// Runtime-predicted display refresh period in nanoseconds (e.g. `11_111_111` for 90 Hz).
    pub predicted_display_period_nanos: i64,
    /// Whether the compositor expects stereo eye layers to be rendered this frame.
    pub should_render: bool,
    /// Located left and right eye views (`XrPose` + asymmetric `XrFov` + clip planes) in tracking
    /// space (or transformed into world space by [`crate::XrSession::step_and_render`]).
    pub views: XrStereoViews,
    /// Sampled left and right hand controller states.
    pub actions: XrActions,
    /// Per-eye swapchain dimensions `[width, height]` in pixels.
    pub eye_extent: [u32; 2],
    /// Per-eye color attachment format.
    pub color_format: wgpu::TextureFormat,
}

impl XrFrame {
    /// Predicted frame delta time in seconds (`predicted_display_period_nanos * 1e-9`, defaulting
    /// to `1 / 90` s when non-positive).
    #[inline]
    pub fn dt_seconds(&self) -> f32 {
        if self.predicted_display_period_nanos > 0 {
            (self.predicted_display_period_nanos as f64 * 1.0e-9) as f32
        } else {
            1.0 / 90.0
        }
    }

    /// Returns a copy whose eye views and controller poses are transformed by `stage_origin`.
    #[inline]
    #[must_use]
    pub fn transformed_by(mut self, stage_origin: XrPose) -> Self {
        self.views = self.views.transformed_by(stage_origin);
        self.actions = self.actions.transformed_by(stage_origin);
        self
    }

    /// Constructs a synthetic frame (used by [`crate::HeadlessXrBackend`] and unit tests).
    pub fn synthetic(
        frame_index: u64,
        period_nanos: i64,
        views: XrStereoViews,
        actions: XrActions,
        eye_extent: [u32; 2],
    ) -> Self {
        let period = period_nanos.max(1_000_000);
        Self {
            frame_index,
            predicted_display_time_nanos: (frame_index.saturating_add(1) as i64)
                .saturating_mul(period),
            predicted_display_period_nanos: period,
            should_render: true,
            views,
            actions,
            eye_extent,
            color_format: DEFAULT_COLOR_FORMAT,
        }
    }
}

/// Handle to an allocated OpenXR `XrCompositionLayerQuad` swapchain on [`crate::OpenXrBackend`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct XrQuadLayerId(pub u32);

/// Placement, physical meter dimensions, alpha mode, and visibility of an OpenXR
/// `XrCompositionLayerQuad` overlay composited directly by the headset runtime after the 3D
/// stereo projection layer.
///
/// The quad is centered at [`Self::pose`] in the session's reference space, spanning
/// `[-width / 2, +width / 2]` along local `+X` (right) and `[-height / 2, +height / 2]` along
/// local `+Y` (up), with its front face normal pointing along local `+Z` (toward the viewer).
/// Top-left pixel `(0, 0)` of the uploaded `RGBA8` buffer maps to `(-width / 2, +height / 2)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct XrQuadLayer {
    /// Center pose of the quad in the XR session's reference space.
    pub pose: XrPose,
    /// Physical `[width, height]` of the quad in meters (`> 0.0` to display).
    pub size_meters: [f32; 2],
    /// Whether the XR compositor should display this quad layer on subsequent frames.
    pub visible: bool,
    /// Whether uploaded `RGBA8` pixels use straight / unpremultiplied alpha (`true`, default,
    /// setting `XR_COMPOSITION_LAYER_UNPREMULTIPLIED_ALPHA_BIT`) or premultiplied alpha (`false`).
    pub unpremultiplied_alpha: bool,
}

impl Default for XrQuadLayer {
    fn default() -> Self {
        Self {
            pose: XrPose::IDENTITY,
            size_meters: [0.6, 0.4],
            visible: false,
            unpremultiplied_alpha: true,
        }
    }
}

impl XrQuadLayer {
    /// Creates a visible quad layer centered at `pose` with physical dimensions `size_meters`
    /// (`[width_m, height_m]`) and straight / unpremultiplied source-alpha blending.
    #[inline]
    pub const fn new(pose: XrPose, size_meters: [f32; 2]) -> Self {
        Self {
            pose,
            size_meters,
            visible: true,
            unpremultiplied_alpha: true,
        }
    }

    /// Sets whether this quad layer is composited (`true`) or hidden (`false`).
    #[inline]
    #[must_use]
    pub const fn with_visible(mut self, visible: bool) -> Self {
        self.visible = visible;
        self
    }

    /// Sets whether uploaded `RGBA8` pixels use straight / unpremultiplied alpha (`true`, default)
    /// or premultiplied alpha (`false`).
    #[inline]
    #[must_use]
    pub const fn with_unpremultiplied_alpha(mut self, unpremultiplied: bool) -> Self {
        self.unpremultiplied_alpha = unpremultiplied;
        self
    }

    /// Intersects a pointing [`Ray`] (in the same reference space as [`Self::pose`]) against the
    /// front (`+Z`) face of this quad when [`Self::visible`] is `true`.
    ///
    /// Returns `Some((distance_meters, [u, v]))` where `u` and `v` lie in `0.0..=1.0` with
    /// `[0.0, 0.0]` at the top-left pixel `(0, 0)` and `[1.0, 1.0]` at the bottom-right pixel
    /// `(width, height)`.
    pub fn intersect_ray(&self, ray: &Ray) -> Option<(f32, [f32; 2])> {
        let [w, h] = self.size_meters;
        if !self.visible || !w.is_finite() || !h.is_finite() || w <= 1.0e-6 || h <= 1.0e-6 {
            return None;
        }
        let rot = if self.pose.orientation.is_finite()
            && self.pose.orientation.length_squared() > 1.0e-12
        {
            self.pose.orientation.normalize()
        } else {
            relic_core::glam::Quat::IDENTITY
        };
        let inv_rot = rot.conjugate();
        let local_origin = inv_rot * (ray.origin - self.pose.position);
        let local_dir = inv_rot * ray.dir;
        // Front face normal is `+Z`; rays hitting from the front travel with `local_dir.z < 0`.
        if local_dir.z >= -1.0e-6 {
            return None;
        }
        let t = -local_origin.z / local_dir.z;
        if !t.is_finite() || t <= 0.0 {
            return None;
        }
        let hit = local_origin + local_dir * t;
        let u = hit.x / w + 0.5;
        let v = 0.5 - hit.y / h;
        (0.0..=1.0)
            .contains(&u)
            .then_some(())
            .filter(|_| (0.0..=1.0).contains(&v))
            .map(|_| (t, [u, v]))
    }
}
