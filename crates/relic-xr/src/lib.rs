//! # relic-xr
//!
//! Optional stereoscopic XR and OpenXR 1.x runtime bridge for
//! [Relic](https://github.com/protocol-works/relic).
//!
//! * **Default build (100% `#![forbid(unsafe_code)]`, zero OpenXR loader required)**: provides
//!   [`XrConfig`], [`XrSession`], [`XrFrame`], [`XrBackend`], [`XrReferenceSpace`], [`XrActions`],
//!   and [`MockXrSession`] / [`HeadlessXrBackend`] — running deterministic stereo rendering tests
//!   on Metal, Vulkan, or DX12 with zero headset attached.
//! * **`--features openxr`** (Linux and Android): adds [`OpenXrBackend`], connecting dynamically to the host's active
//!   OpenXR runtime (SteamVR, Monado, WiVRn, Meta Quest Link, ALVR, Android/Quest) via
//!   `XR_KHR_vulkan_enable2` and zero-copy Vulkan swapchain wrapping into
//!   [`relic_render::Renderer::encode_stereo_into`].
//!
//! ```no_run
//! use relic_core::{Mesh, Scene, SphereGeometry, StandardMaterial};
//! use relic_xr::{MockXrSession, XrConfig, XrReferenceSpace};
//!
//! # fn main() -> Result<(), relic_xr::XrError> {
//! let config = XrConfig::new()
//!     .with_reference_space(XrReferenceSpace::Stage)
//!     .with_eye_resolution(512, 512)
//!     .with_ipd_meters(0.064);
//! let mut xr = MockXrSession::new_mock(config)?;
//!
//! let mut scene = Scene::new().with_background(0x07080b);
//! scene.add_mesh(
//!     Mesh::new(SphereGeometry::new(0.4, 32), StandardMaterial::gold())
//!         .with_xyz(0.0, 1.5, -1.8),
//! );
//!
//! if let Some(frame) = xr.step_and_render(&scene)? {
//!     assert!(frame.should_render);
//!     assert_eq!(xr.renderer().last_stereo_shadow_pass_count(), 1);
//! }
//! # Ok(())
//! # }
//! ```

#![cfg_attr(not(feature = "openxr"), forbid(unsafe_code))]
#![warn(missing_docs)]
#![warn(clippy::expect_used, clippy::panic)]

pub mod config;
pub mod mock;
#[cfg(all(feature = "openxr", any(target_os = "linux", target_os = "android")))]
pub mod openxr_backend;

pub use config::{
    DEFAULT_HEADLESS_EYE_EXTENT, VisibilityMaskMesh, XrActionProfile, XrActions, XrBlendMode,
    XrConfig, XrError, XrFoveationLevel, XrFrame, XrLayerSharpening, XrPerformanceLevel,
    XrQuadLayer, XrQuadLayerId, XrReferenceSpace, XrSessionState,
};
pub use mock::HeadlessXrBackend;
#[cfg(all(feature = "openxr", any(target_os = "linux", target_os = "android")))]
pub use openxr_backend::{OpenXrBackend, SpaceWarpTarget};
pub use relic_core::{
    DEFAULT_XR_FAR, DEFAULT_XR_IPD_METERS, DEFAULT_XR_NEAR, XrButtons, XrControllerState, XrEye,
    XrFov, XrHand, XrPose, XrStereoViews, XrView,
};
pub use relic_render::{
    DEFAULT_UPSCALE_SHARPNESS, EyeTarget, FoveationMap, MultiviewColor, PostProcessConfig,
    RenderStats, Renderer, SpatialUpscalePass, StereoComposer, StereoCompositePass,
    StereoDisplayMode, StereoOffscreenTargets, StereoSwapchainAttachments, StereoTarget,
    UpscaleConfig, UpscaleFilter, wgpu,
};

use relic_core::Scene;
use relic_render::TargetFormats;

/// Convenience alias for a headless, 100% safe [`XrSession`] backed by [`HeadlessXrBackend`].
pub type MockXrSession = XrSession<HeadlessXrBackend>;

/// Convenience alias for a live OpenXR 1.x headset [`XrSession`] backed by [`OpenXrBackend`].
#[cfg(all(feature = "openxr", any(target_os = "linux", target_os = "android")))]
pub type OpenXrSession = XrSession<OpenXrBackend>;

/// Runtime-agnostic stereoscopic XR backend interface implemented by [`HeadlessXrBackend`] and
/// (behind `--features openxr`) [`OpenXrBackend`].
pub trait XrBackend {
    /// Logical [`wgpu::Device`] shared with the XR compositor.
    fn device(&self) -> &wgpu::Device;

    /// Submission [`wgpu::Queue`] shared with the XR compositor.
    fn queue(&self) -> &wgpu::Queue;

    /// Session configuration.
    fn config(&self) -> &XrConfig;

    /// Current session lifecycle state.
    fn state(&self) -> XrSessionState;

    /// Per-eye swapchain dimensions `[width, height]` in pixels.
    fn eye_extent(&self) -> [u32; 2];

    /// Per-eye attachment [`TargetFormats`].
    fn target_formats(&self) -> TargetFormats;

    /// Polls runtime lifecycle events and advances the [`XrSessionState`] machine.
    fn poll_events(&mut self) -> Result<XrSessionState, XrError>;

    /// Waits for the next XR frame slot, locates left/right eye views, and samples controller
    /// [`XrActions`]. Returns `Ok(None)` while the session is not running.
    fn begin_frame(&mut self) -> Result<Option<XrFrame>, XrError>;

    /// Acquires left/right swapchain targets for `frame`, invokes `record` with a single
    /// [`wgpu::CommandEncoder`] and [`StereoTarget`], submits GPU work, and presents projection
    /// layers to the XR compositor.
    fn render_frame_with(
        &mut self,
        frame: &XrFrame,
        record: &mut dyn FnMut(
            &wgpu::Device,
            &wgpu::Queue,
            &mut wgpu::CommandEncoder,
            StereoTarget<'_>,
        ),
    ) -> Result<(), XrError>;

    /// Applies haptic vibration feedback (`amplitude` in `0.0..=1.0`, `duration_secs >= 0.0`) to
    /// `hand`'s controller.
    fn trigger_haptic(
        &mut self,
        hand: XrHand,
        amplitude: f32,
        duration_secs: f32,
    ) -> Result<(), XrError>;
}

/// High-level stereoscopic XR session pairing an [`XrBackend`] with a Relic [`Renderer`], optional
/// per-eye HDR [`StereoComposer`], and configurable world-space `stage_origin` rig transform.
#[derive(Debug)]
pub struct XrSession<B: XrBackend> {
    backend: B,
    renderer: Renderer,
    post_config: Option<PostProcessConfig>,
    composers: Option<StereoComposer>,
    stage_origin: XrPose,
}

impl XrSession<HeadlessXrBackend> {
    /// Creates a headless, 100% safe [`MockXrSession`] on the host's default `wgpu` GPU adapter
    /// with zero OpenXR loader or physical headset required.
    pub fn new_mock(config: XrConfig) -> Result<Self, XrError> {
        let backend = HeadlessXrBackend::new(config)?;
        Ok(Self::new(backend))
    }
}

#[cfg(all(feature = "openxr", any(target_os = "linux", target_os = "android")))]
impl XrSession<OpenXrBackend> {
    /// Connects to the active OpenXR 1.x headset runtime via `XR_KHR_vulkan_enable2` and creates a
    /// live [`XrSession`].
    pub fn new_openxr(config: XrConfig) -> Result<Self, XrError> {
        let backend = OpenXrBackend::new(config)?;
        Ok(Self::new(backend))
    }
}

impl<B: XrBackend> XrSession<B> {
    /// Wraps an initialized [`XrBackend`] with a fresh Relic [`Renderer`].
    pub fn new(backend: B) -> Self {
        let renderer = Renderer::new(backend.device(), backend.target_formats());
        Self {
            backend,
            renderer,
            post_config: None,
            composers: None,
            stage_origin: XrPose::IDENTITY,
        }
    }

    /// Underlying [`XrBackend`].
    #[inline]
    pub const fn backend(&self) -> &B {
        &self.backend
    }

    /// Mutable access to the underlying [`XrBackend`].
    #[inline]
    pub fn backend_mut(&mut self) -> &mut B {
        &mut self.backend
    }

    /// Underlying Relic [`Renderer`].
    #[inline]
    pub const fn renderer(&self) -> &Renderer {
        &self.renderer
    }

    /// Mutable access to the underlying Relic [`Renderer`].
    #[inline]
    pub fn renderer_mut(&mut self) -> &mut Renderer {
        &mut self.renderer
    }

    ///Latest [`RenderStats`] recorded across the shared shadow pass and both stereo eyes.
    #[inline]
    pub fn stats(&self) -> RenderStats {
        self.renderer.stats()
    }

    /// World-space rig transform applied to tracking-space headset and controller poses (for
    /// player locomotion, smooth/snap turns, or teleportation).
    #[inline]
    pub const fn stage_origin(&self) -> XrPose {
        self.stage_origin
    }

    /// Sets the world-space rig transform applied to tracking-space headset and controller poses,
    /// resetting per-eye TAA history when teleporting or snap-turning.
    pub fn set_stage_origin(&mut self, origin: XrPose) {
        if self.stage_origin != origin {
            self.stage_origin = origin;
            if let Some(composers) = &mut self.composers {
                composers.reset_taa_history();
            }
        }
    }

    /// Current optional HDR [`PostProcessConfig`] applied per eye.
    #[inline]
    pub const fn post_processing(&self) -> Option<PostProcessConfig> {
        self.post_config
    }

    /// Enables or disables per-eye HDR post-processing ([`StereoComposer`]).
    pub fn set_post_processing(&mut self, config: Option<PostProcessConfig>) {
        self.post_config = config.filter(|c| !c.is_noop());
        if self.post_config.is_none() {
            self.composers = None;
        }
    }

    /// Polls runtime events (`poll_events`), begins the next XR frame (`begin_frame`), transforms
    /// eye and controller poses into world space via [`Self::stage_origin`], and renders `scene`
    /// across both eyes in a single [`wgpu::CommandEncoder`] with shared single-pass lighting and
    /// shadows.
    pub fn step_and_render(&mut self, scene: &Scene) -> Result<Option<XrFrame>, XrError> {
        self.step_and_render_with(scene, |_, _| {})
    }

    /// Like [`Self::step_and_render`], invoking `before_render(&world_frame, &mut scene)` (or
    /// letting the caller inspect `world_frame` poses/actions right before stereo GPU encoding).
    pub fn step_and_render_with(
        &mut self,
        scene: &Scene,
        mut on_frame: impl FnMut(&XrFrame, &mut Renderer),
    ) -> Result<Option<XrFrame>, XrError> {
        let state = self.backend.poll_events()?;
        if state.is_exiting() || !state.is_running() {
            return Ok(None);
        }
        let Some(raw_frame) = self.backend.begin_frame()? else {
            return Ok(None);
        };
        let world_frame = raw_frame.transformed_by(self.stage_origin);
        on_frame(&world_frame, &mut self.renderer);

        if world_frame.should_render {
            let [eye_w, eye_h] = self.backend.eye_extent();
            let samples = self.backend.target_formats().samples.clamp(1, 4);
            let post_cfg = self.post_config;
            let renderer = &mut self.renderer;
            let composers_slot = &mut self.composers;
            let views = world_frame.views;

            self.backend.render_frame_with(
                &world_frame,
                &mut |device, queue, encoder, targets| {
                    if let Some(cfg) = post_cfg {
                        let composers = composers_slot.get_or_insert_with(|| {
                            StereoComposer::with_config(device, eye_w, eye_h, samples, cfg)
                        });
                        composers.set_config(cfg);
                        composers.ensure_output_size(device, eye_w, eye_h);
                        renderer.encode_stereo_with_stereo_composer(
                            composers, device, queue, encoder, scene, &views, targets,
                        );
                    } else {
                        renderer.encode_stereo_into(device, queue, encoder, scene, &views, targets);
                    }
                },
            )?;
        }

        Ok(Some(world_frame))
    }

    /// Triggers haptic feedback on `hand`'s controller.
    #[inline]
    pub fn trigger_haptic(
        &mut self,
        hand: XrHand,
        amplitude: f32,
        duration_secs: f32,
    ) -> Result<(), XrError> {
        self.backend.trigger_haptic(hand, amplitude, duration_secs)
    }
}

#[cfg(test)]
mod tests {
    use relic_core::glam::{Quat, Vec3};
    use relic_core::{
        BoxGeometry, DirectionalLight, Mesh, PlaneGeometry, Scene, SphereGeometry, StandardMaterial,
    };

    use super::*;

    #[test]
    fn xr_config_builders_and_session_state_machine_behave_deterministically() {
        let cfg = XrConfig::new()
            .with_app_name("Relic Test")
            .with_app_version(3)
            .with_reference_space(XrReferenceSpace::Local)
            .with_blend_mode(XrBlendMode::AlphaBlend)
            .with_action_profile(XrActionProfile::SimpleOnly)
            .with_samples(4)
            .with_clip_planes(0.08, 120.0)
            .with_eye_resolution(256, 256)
            .with_ipd_meters(0.068)
            .with_fov_asymmetry(0.16);

        assert_eq!(cfg.app_name, "Relic Test");
        assert_eq!(cfg.app_version, 3);
        assert_eq!(cfg.reference_space, XrReferenceSpace::Local);
        assert_eq!(cfg.blend_mode, XrBlendMode::AlphaBlend);
        assert_eq!(cfg.samples, 4);
        assert!((cfg.near - 0.08).abs() < 1.0e-6);
        assert!((cfg.far - 120.0).abs() < 1.0e-4);
        assert_eq!(cfg.fallback_eye_extent, [256, 256]);
        assert!((cfg.ipd_meters - 0.068).abs() < 1.0e-6);
        assert!((cfg.fov_asymmetry - 0.16).abs() < 1.0e-6);

        assert_eq!(
            cfg.clone().with_render_scale(0.5).scaled_extent(1680, 4096),
            840
        );
        assert_eq!(
            cfg.clone().with_render_scale(2.0).scaled_extent(1680, 2048),
            2048
        );
        assert_eq!(
            cfg.clone().with_render_scale(f32::NAN).scaled_extent(0, 0),
            1
        );
        assert_eq!(cfg.performance_level, XrPerformanceLevel::SustainedHigh);
        assert_eq!(cfg.gpu_performance_level, XrPerformanceLevel::SustainedHigh);
        assert_eq!(
            cfg.domain_performance_levels(),
            (
                XrPerformanceLevel::SustainedHigh,
                XrPerformanceLevel::SustainedHigh,
            )
        );
        assert_eq!(
            cfg.clone()
                .with_performance_level(XrPerformanceLevel::Boost)
                .domain_performance_levels(),
            (XrPerformanceLevel::Boost, XrPerformanceLevel::Boost)
        );
        assert_eq!(
            cfg.clone()
                .with_domain_performance_levels(
                    XrPerformanceLevel::SustainedHigh,
                    XrPerformanceLevel::Boost,
                )
                .domain_performance_levels(),
            (XrPerformanceLevel::SustainedHigh, XrPerformanceLevel::Boost)
        );
        assert_eq!(cfg.refresh_rate_hz, None);
        assert_eq!(
            cfg.clone().with_refresh_rate(Some(90.0)).refresh_rate_hz,
            Some(90.0)
        );
        assert_eq!(
            cfg.clone().with_refresh_rate(Some(0.0)).refresh_rate_hz,
            None
        );
        assert_eq!(
            cfg.clone().with_refresh_rate(Some(-72.0)).refresh_rate_hz,
            None
        );
        assert_eq!(
            cfg.clone()
                .with_refresh_rate(Some(f32::NAN))
                .refresh_rate_hz,
            None
        );
        assert!(!cfg.space_warp);
        assert!(cfg.clone().with_space_warp(true).space_warp);
        assert_eq!(cfg.layer_sharpening, XrLayerSharpening::Off);
        let sharpened = cfg.clone().with_layer_sharpening(true);
        assert_eq!(sharpened.layer_sharpening, XrLayerSharpening::Quality);
        let cheap = sharpened.with_layer_sharpening_mode(XrLayerSharpening::Normal);
        assert_eq!(cheap.layer_sharpening, XrLayerSharpening::Normal);
        assert_eq!(
            cheap.with_layer_sharpening(false).layer_sharpening,
            XrLayerSharpening::Off
        );
        assert_eq!(cfg.foveation_level, XrFoveationLevel::Off);
        assert_eq!(
            cfg.clone()
                .with_foveation_level(XrFoveationLevel::HighTop)
                .foveation_level,
            XrFoveationLevel::HighTop
        );
        assert_eq!(
            config::sanitize_sub_extent(None, [1680, 1760]),
            [1680, 1760]
        );
        assert_eq!(
            config::sanitize_sub_extent(Some([1345, 1409]), [1680, 1760]),
            [1344, 1408]
        );
        assert_eq!(
            config::sanitize_sub_extent(Some([0, 1]), [1680, 1760]),
            [2, 2]
        );
        assert_eq!(
            config::sanitize_sub_extent(Some([4000, 4000]), [1428, 1496]),
            [1428, 1496]
        );
        assert_eq!(config::sanitize_sub_extent(Some([5, 5]), [1, 1]), [1, 1]);
        assert!(!VisibilityMaskMesh::default().is_non_empty());
        assert!(
            VisibilityMaskMesh {
                vertices: vec![[-1.0, -1.0], [1.0, -1.0], [0.0, 1.0]],
                indices: vec![0, 1, 2],
            }
            .is_non_empty()
        );
        assert!(cfg.optional_features.is_empty());

        // A begun session must submit frames to leave `Ready`.
        assert!(XrSessionState::Ready.is_running());
        assert!(!XrSessionState::Idle.is_running());
        assert!(!XrSessionState::Stopping.is_running());
        assert!(XrSessionState::Synchronized.is_running());
        assert!(XrSessionState::Visible.is_running());
        assert!(XrSessionState::Focused.is_running());
        assert!(XrSessionState::Exiting.is_exiting());
    }

    #[test]
    fn mock_xr_session_drives_single_shadow_stereo_render_and_controller_picking() {
        let cfg = XrConfig::new()
            .with_reference_space(XrReferenceSpace::Stage)
            .with_eye_resolution(160, 120)
            .with_ipd_meters(0.070);
        let mut session = match MockXrSession::new_mock(cfg) {
            Ok(s) => s,
            Err(XrError::Render(relic_render::RenderError::NoAdapter(_))) => return,
            Err(other) => panic!("unexpected mock XR init error: {other}"),
        };

        let mut scene = Scene::new()
            .with_background(0x090b12)
            .with_directional_light(
                DirectionalLight::new(Vec3::new(-0.3, 0.8, 0.5), 2.0).with_cast_shadow(true),
            );
        scene.add_mesh(Mesh::new(
            PlaneGeometry::new(12.0, 12.0),
            StandardMaterial::obsidian(),
        ));
        let target_orb = scene.add_mesh(
            Mesh::new(
                SphereGeometry::new(0.35, 32),
                StandardMaterial::emissive_hex(0xffb830, 2.5),
            )
            .with_xyz(0.0, 1.65, -2.0),
        );
        scene.add_mesh(
            Mesh::new(BoxGeometry::new(0.5, 1.2, 0.5), StandardMaterial::gold())
                .with_xyz(-1.1, 0.6, -2.6),
        );

        // Aim right controller directly at `target_orb` and verify raycast picking from XrActions.
        let aim = XrPose::look_at(
            Vec3::new(0.22, 1.30, -0.40),
            Vec3::new(0.0, 1.65, -2.0),
            Vec3::Y,
        );
        session.backend_mut().set_controller(
            XrControllerState::new(XrHand::Right)
                .with_aim_pose(Some(aim))
                .with_grip_pose(Some(aim))
                .with_trigger(0.9)
                .with_buttons(XrButtons::PRIMARY | XrButtons::TRIGGER_CLICK),
        );

        let frame = session
            .step_and_render(&scene)
            .expect("step_and_render succeeds")
            .expect("active frame");
        assert_eq!(frame.frame_index, 0);
        assert!(frame.should_render);
        assert!((frame.views.ipd_meters() - 0.070).abs() < 1.0e-5);
        assert_eq!(session.renderer().last_stereo_lighting_build_count(), 1);
        assert_eq!(session.renderer().last_stereo_shadow_pass_count(), 1);

        let ray = frame
            .actions
            .aim_ray(XrHand::Right)
            .expect("right controller aim ray");
        let hit = scene.pick(&ray).expect("controller ray hits target_orb");
        assert_eq!(hit.tag, target_orb);

        // Verify stage_origin locomotion shifts world views and haptics record cleanly.
        session.set_stage_origin(XrPose::new(Vec3::new(0.0, 0.0, 1.5), Quat::IDENTITY));
        session
            .trigger_haptic(XrHand::Right, 0.8, 0.05)
            .expect("haptics");
        assert_eq!(
            session.backend().last_haptic(XrHand::Right),
            Some((0.8, 0.05))
        );

        session.set_post_processing(Some(PostProcessConfig::default()));
        session.backend_mut().advance_simulated_motion(1.0 / 90.0);
        let frame2 = session
            .step_and_render(&scene)
            .expect("postfx stereo frame")
            .expect("active frame 2");
        assert!(frame2.views.left.pose.position.z > 1.0);

        let (left_rgba, right_rgba) = session
            .backend()
            .read_stereo_rgba()
            .expect("readback stereo targets");
        assert_eq!(left_rgba.len(), 160 * 120 * 4);
        assert_ne!(
            left_rgba, right_rgba,
            "left and right stereo frames must differ due to IPD parallax"
        );
    }

    #[test]
    fn quad_layer_ray_intersection_maps_top_left_uv_and_rejects_backfaces_or_hidden() {
        let pose = XrPose::new(Vec3::new(0.0, 1.4, -1.2), Quat::IDENTITY);
        let quad = XrQuadLayer::new(pose, [0.8, 0.5]);

        // Center hit -> (u = 0.5, v = 0.5) at distance 1.2 m.
        let center_ray = XrPose::new(Vec3::new(0.0, 1.4, 0.0), Quat::IDENTITY).ray();
        let (dist, [u, v]) = quad.intersect_ray(&center_ray).expect("center hit");
        assert!((dist - 1.2).abs() < 1.0e-5);
        assert!((u - 0.5).abs() < 1.0e-5 && (v - 0.5).abs() < 1.0e-5);

        // Top-left corner (-0.4, +0.25) -> (u = 0.0, v = 0.0).
        let tl_ray = XrPose::new(Vec3::new(-0.4, 1.65, 0.0), Quat::IDENTITY).ray();
        let (_, [tu, tv]) = quad.intersect_ray(&tl_ray).expect("top-left hit");
        assert!(tu.abs() < 1.0e-5 && tv.abs() < 1.0e-5);

        // Hidden quad and backface ray must both return None.
        assert!(
            quad.with_visible(false)
                .intersect_ray(&center_ray)
                .is_none()
        );
        let back_ray = XrPose::new(
            Vec3::new(0.0, 1.4, -2.0),
            Quat::from_rotation_y(std::f32::consts::PI),
        )
        .ray();
        assert!(quad.intersect_ray(&back_ray).is_none());
    }

    #[cfg(all(feature = "openxr", any(target_os = "linux", target_os = "android")))]
    #[test]
    #[cfg_attr(
        target_os = "android",
        ignore = "Android's OpenXR loader needs an activity, which a test binary does not have"
    )]
    fn openxr_dynamic_loader_fails_cleanly_without_headset_or_falls_back_to_mock() {
        let cfg = XrConfig::new().with_eye_resolution(64, 64);
        match OpenXrSession::new_openxr(cfg.clone()) {
            Ok(_real_session) => {}
            Err(XrError::NoRuntime(_) | XrError::UnsupportedExtension(_) | XrError::Vulkan(_)) => {}
            Err(other) => panic!("unexpected error variant from OpenXrBackend::new: {other}"),
        }
    }
}
