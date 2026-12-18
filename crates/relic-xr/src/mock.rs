//! 100% safe, headset-free [`HeadlessXrBackend`] and [`crate::MockXrSession`] for CI regression
//! tests, offline stereo capture, and XR gameplay/interaction prototyping without an OpenXR loader.

use relic_core::glam::{Quat, Vec2, Vec3};
use relic_core::{XrButtons, XrControllerState, XrHand, XrPose, XrStereoViews};
use relic_render::{
    DEFAULT_COLOR_FORMAT, GpuContext, GpuContextOptions, RenderError, StereoOffscreenTargets,
    StereoTarget, TargetFormats,
};

use crate::XrBackend;
use crate::config::{XrActions, XrConfig, XrError, XrFrame, XrReferenceSpace, XrSessionState};

/// Default simulated 90 Hz display period (`11_111_111 ns`).
const DEFAULT_PERIOD_NANOS: i64 = 11_111_111;

/// Default standing eye height above a [`XrReferenceSpace::Stage`] floor (`1.65 m`).
const DEFAULT_STAGE_HEAD_HEIGHT_M: f32 = 1.65;

/// Safe headless [`XrBackend`] backed by [`GpuContext::headless`] (`wgpu::Features::empty()`,
/// `Limits::downlevel_defaults()`) and a [`StereoOffscreenTargets`] pair.
///
/// Simulates 6-DoF head pose, configurable IPD, asymmetric per-eye frustums, left/right hand
/// controller poses and analog/digital actions, and haptic event recording — running anywhere
/// Relic's headless GPU tests run (Metal, Vulkan, DX12) with zero OpenXR loader or physical HMD.
#[derive(Debug)]
pub struct HeadlessXrBackend {
    gpu: GpuContext,
    config: XrConfig,
    state: XrSessionState,
    targets: StereoOffscreenTargets,
    frame_index: u64,
    period_nanos: i64,
    vertical_fov_rad: f32,
    head_pose: XrPose,
    actions: XrActions,
    sim_time: f32,
    last_haptics: [Option<(f32, f32)>; 2],
}

impl HeadlessXrBackend {
    /// Creates a headless stereo XR backend using [`GpuContext::headless`].
    ///
    /// Returns [`XrError::Render`]`(`[`RenderError::NoAdapter`]`)` on GPU-less CI runners so tests
    /// can skip cleanly.
    pub fn new(config: XrConfig) -> Result<Self, XrError> {
        let gpu = GpuContext::headless_with(GpuContextOptions::new())?;
        Ok(Self::from_gpu(gpu, config))
    }

    /// Creates a headless stereo XR backend from an existing [`GpuContext`].
    pub fn from_gpu(gpu: GpuContext, config: XrConfig) -> Self {
        let [w, h] = [
            config.fallback_eye_extent[0].max(1),
            config.fallback_eye_extent[1].max(1),
        ];
        let formats = TargetFormats {
            color: DEFAULT_COLOR_FORMAT,
            samples: config.samples.max(1),
            ..TargetFormats::default()
        };
        let targets = StereoOffscreenTargets::new(&gpu.device, w, h, formats);
        let head_y = match config.reference_space {
            XrReferenceSpace::Stage => DEFAULT_STAGE_HEAD_HEIGHT_M,
            XrReferenceSpace::Local => 0.0,
        };
        let head_pose = XrPose::from_position(Vec3::new(0.0, head_y, 0.0));
        let left_ctrl = default_hand_controller(XrHand::Left, head_y);
        let right_ctrl = default_hand_controller(XrHand::Right, head_y);

        Self {
            gpu,
            config,
            state: XrSessionState::Focused,
            targets,
            frame_index: 0,
            period_nanos: DEFAULT_PERIOD_NANOS,
            vertical_fov_rad: 1.52,
            head_pose,
            actions: XrActions::new(left_ctrl, right_ctrl),
            sim_time: 0.0,
            last_haptics: [None, None],
        }
    }

    /// Underlying headless [`GpuContext`].
    #[inline]
    pub const fn gpu(&self) -> &GpuContext {
        &self.gpu
    }

    /// Rendered left and right [`StereoOffscreenTargets`].
    #[inline]
    pub const fn targets(&self) -> &StereoOffscreenTargets {
        &self.targets
    }

    /// Reads back tightly packed RGBA8 pixels `(left_rgba, right_rgba)` from the most recently
    /// rendered stereo frame.
    pub fn read_stereo_rgba(&self) -> Result<(Vec<u8>, Vec<u8>), RenderError> {
        self.targets.read_rgba(&self.gpu.device, &self.gpu.queue)
    }

    /// Current simulated 6-DoF head pose in tracking space.
    #[inline]
    pub const fn head_pose(&self) -> XrPose {
        self.head_pose
    }

    /// Sets the simulated 6-DoF head pose in tracking space.
    #[inline]
    pub fn set_head_pose(&mut self, pose: XrPose) {
        self.head_pose = pose;
    }

    /// Sets the simulated interpupillary distance in meters (`0.0..=0.150`).
    #[inline]
    pub fn set_ipd_meters(&mut self, ipd_meters: f32) {
        self.config = self.config.clone().with_ipd_meters(ipd_meters);
    }

    /// Sets the simulated outward horizontal frustum asymmetry (`-0.85..=0.85`).
    #[inline]
    pub fn set_fov_asymmetry(&mut self, asymmetry: f32) {
        self.config = self.config.clone().with_fov_asymmetry(asymmetry);
    }

    /// Sets the vertical field of view in radians (`0.2..=2.6`).
    #[inline]
    pub fn set_vertical_fov_rad(&mut self, fov_y_rad: f32) {
        if fov_y_rad.is_finite() {
            self.vertical_fov_rad = fov_y_rad.clamp(0.2, 2.6);
        }
    }

    /// Sets the simulated refresh period in nanoseconds (e.g. `11_111_111` for 90 Hz,
    /// `8_333_333` for 120 Hz).
    #[inline]
    pub fn set_display_period_nanos(&mut self, period_nanos: i64) {
        self.period_nanos = period_nanos.max(1_000_000);
    }

    /// Current simulated [`XrActions`] controller state.
    #[inline]
    pub const fn actions(&self) -> &XrActions {
        &self.actions
    }

    /// Mutable access to the simulated [`XrActions`] controller state.
    #[inline]
    pub fn actions_mut(&mut self) -> &mut XrActions {
        &mut self.actions
    }

    /// Replaces the simulated controller state for `hand`.
    #[inline]
    pub fn set_controller(&mut self, state: XrControllerState) {
        *self.actions.controller_mut(state.hand) = state;
    }

    /// Transitions the simulated session state (for testing `Visible`, `Synchronized`, `Stopping`,
    /// or `Exiting` lifecycle transitions).
    #[inline]
    pub fn set_session_state(&mut self, state: XrSessionState) {
        self.state = state;
    }

    /// Resizes both offscreen eye targets to `(width, height)`.
    pub fn resize_eyes(&mut self, width: u32, height: u32) {
        let (w, h) = (width.max(1), height.max(1));
        self.config.fallback_eye_extent = [w, h];
        self.targets.ensure_size(&self.gpu.device, w, h);
    }

    /// Last haptic pulse `(amplitude, duration_secs)` triggered on `hand`.
    #[inline]
    pub fn last_haptic(&self, hand: XrHand) -> Option<(f32, f32)> {
        self.last_haptics[hand.index()]
    }

    /// Deterministically advances natural breathing/idle head sway and gentle hand controller arc
    /// motion by `dt` seconds (takes `dt` explicitly; never reads wall-clock time).
    pub fn advance_simulated_motion(&mut self, dt: f32) {
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }
        self.sim_time += dt;
        let t = self.sim_time;
        let base_y = match self.config.reference_space {
            XrReferenceSpace::Stage => DEFAULT_STAGE_HEAD_HEIGHT_M,
            XrReferenceSpace::Local => 0.0,
        };
        let head_pos = Vec3::new(
            0.045 * (t * 0.9).sin(),
            base_y + 0.015 * (t * 1.7).sin(),
            0.025 * (t * 0.6).cos(),
        );
        let head_rot = Quat::from_euler(
            relic_core::glam::EulerRot::YXZ,
            0.08 * (t * 0.65).sin(),
            -0.04 + 0.03 * (t * 1.1).cos(),
            0.02 * (t * 0.8).sin(),
        );
        self.head_pose = XrPose::new(head_pos, head_rot);

        for hand in XrHand::ALL {
            let sign = match hand {
                XrHand::Left => -1.0_f32,
                XrHand::Right => 1.0_f32,
            };
            let phase = t * 1.4 + sign * 0.8;
            let grip_pos = Vec3::new(
                sign * 0.24 + 0.04 * phase.cos(),
                base_y - 0.36 + 0.03 * phase.sin(),
                -0.42 + 0.03 * (phase * 0.7).sin(),
            );
            let aim_rot = Quat::from_euler(
                relic_core::glam::EulerRot::YXZ,
                -sign * 0.14 + 0.05 * phase.sin(),
                -0.22 + 0.04 * phase.cos(),
                0.0,
            );
            let pose = XrPose::new(grip_pos, aim_rot);
            let trigger = (0.5 + 0.5 * phase.sin()).clamp(0.0, 1.0);
            let mut buttons = XrButtons::TRIGGER_TOUCH;
            if trigger > 0.75 {
                buttons |= XrButtons::TRIGGER_CLICK;
            }
            self.set_controller(
                XrControllerState::new(hand)
                    .with_grip_pose(Some(pose))
                    .with_aim_pose(Some(pose))
                    .with_trigger(trigger)
                    .with_squeeze(0.15)
                    .with_thumbstick(Vec2::new(0.2 * phase.cos(), 0.2 * phase.sin()))
                    .with_buttons(buttons),
            );
        }
    }

    /// Synthesizes the current [`XrStereoViews`] from [`Self::head_pose`] and [`Self::config`].
    pub fn current_stereo_views(&self) -> XrStereoViews {
        let aspect = self.targets.aspect();
        XrStereoViews::from_head_pose_asymmetric(
            self.head_pose,
            self.config.ipd_meters,
            self.vertical_fov_rad,
            aspect,
            self.config.fov_asymmetry,
        )
        .with_clip_planes(self.config.near, self.config.far)
    }
}

fn default_hand_controller(hand: XrHand, head_y: f32) -> XrControllerState {
    let x = match hand {
        XrHand::Left => -0.22,
        XrHand::Right => 0.22,
    };
    let pose = XrPose::new(
        Vec3::new(x, head_y - 0.35, -0.40),
        Quat::from_rotation_x(-0.18),
    );
    XrControllerState::new(hand)
        .with_grip_pose(Some(pose))
        .with_aim_pose(Some(pose))
}

impl XrBackend for HeadlessXrBackend {
    #[inline]
    fn device(&self) -> &wgpu::Device {
        &self.gpu.device
    }

    #[inline]
    fn queue(&self) -> &wgpu::Queue {
        &self.gpu.queue
    }

    #[inline]
    fn config(&self) -> &XrConfig {
        &self.config
    }

    #[inline]
    fn state(&self) -> XrSessionState {
        self.state
    }

    #[inline]
    fn eye_extent(&self) -> [u32; 2] {
        [self.targets.width(), self.targets.height()]
    }

    #[inline]
    fn target_formats(&self) -> TargetFormats {
        self.targets.formats()
    }

    fn poll_events(&mut self) -> Result<XrSessionState, XrError> {
        if self.state == XrSessionState::Ready {
            self.state = XrSessionState::Focused;
        } else if self.state == XrSessionState::Stopping {
            self.state = XrSessionState::Exiting;
        }
        Ok(self.state)
    }

    fn begin_frame(&mut self) -> Result<Option<XrFrame>, XrError> {
        if !self.state.is_running() {
            return Ok(None);
        }
        let idx = self.frame_index;
        self.frame_index = self.frame_index.saturating_add(1);
        let should_render = matches!(
            self.state,
            XrSessionState::Visible | XrSessionState::Focused
        );
        let actions = if self.state == XrSessionState::Focused {
            self.actions
        } else {
            XrActions::default()
        };
        let mut frame = XrFrame::synthetic(
            idx,
            self.period_nanos,
            self.current_stereo_views(),
            actions,
            self.eye_extent(),
        );
        frame.should_render = should_render;
        frame.color_format = self.targets.formats().color;
        Ok(Some(frame))
    }

    fn render_frame_with(
        &mut self,
        frame: &XrFrame,
        record: &mut dyn FnMut(
            &wgpu::Device,
            &wgpu::Queue,
            &mut wgpu::CommandEncoder,
            StereoTarget<'_>,
        ),
    ) -> Result<(), XrError> {
        if !self.state.is_running() {
            return Err(XrError::SessionNotRunning);
        }
        if !frame.should_render {
            return Ok(());
        }
        let mut encoder = self
            .gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("relic-xr-headless-frame"),
            });
        record(
            &self.gpu.device,
            &self.gpu.queue,
            &mut encoder,
            self.targets.targets(),
        );
        self.gpu.queue.submit([encoder.finish()]);
        Ok(())
    }

    fn trigger_haptic(
        &mut self,
        hand: XrHand,
        amplitude: f32,
        duration_secs: f32,
    ) -> Result<(), XrError> {
        let amp = if amplitude.is_finite() {
            amplitude.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let dur = if duration_secs.is_finite() {
            duration_secs.max(0.0)
        } else {
            0.0
        };
        self.last_haptics[hand.index()] = Some((amp, dur));
        Ok(())
    }
}
