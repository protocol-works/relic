//! Real OpenXR 1.x headset runtime backend (`feature = "openxr"`) using dynamic OpenXR loader
//! discovery (`openxr::Entry::load`), `XR_KHR_vulkan_enable2` Vulkan device creation, and
//! zero-copy `wgpu-hal` Vulkan swapchain wrapping into [`relic_render::StereoTarget`].

mod vulkan;

use ash::vk;
use relic_core::glam::{Quat, Vec2, Vec3};
use relic_core::{
    XrButtons, XrControllerState, XrEye, XrFov, XrHand, XrPose, XrStereoViews, XrView,
};
use relic_render::{StereoSwapchainAttachments, StereoTarget, TargetFormats};

use self::vulkan::{
    EyeSwapchain, create_eye_swapchain, create_reference_space, init_shared_vulkan_wgpu,
    select_blend_mode, select_swapchain_format, swapchain_target_formats,
};
use crate::XrBackend;
use crate::config::{XrActionProfile, XrActions, XrConfig, XrError, XrFrame, XrSessionState};

struct BoundActions {
    action_set: openxr::ActionSet,
    hand_paths: [openxr::Path; 2],
    aim_pose: openxr::Action<openxr::Posef>,
    grip_pose: openxr::Action<openxr::Posef>,
    aim_spaces: [openxr::Space; 2],
    grip_spaces: [openxr::Space; 2],
    trigger: openxr::Action<f32>,
    squeeze: openxr::Action<f32>,
    thumbstick: openxr::Action<openxr::Vector2f>,
    primary_click: openxr::Action<bool>,
    secondary_click: openxr::Action<bool>,
    thumbstick_click: openxr::Action<bool>,
    menu_click: openxr::Action<bool>,
    haptic: openxr::Action<openxr::Haptic>,
}

/// Real OpenXR 1.x headset backend sharing a single Vulkan `VkDevice` and `VkQueue` between the
/// OpenXR compositor (`XR_KHR_vulkan_enable2`) and [`wgpu`].
pub struct OpenXrBackend {
    _xr_entry: openxr::Entry,
    xr_instance: openxr::Instance,
    _wgpu_instance: wgpu::Instance,
    _wgpu_adapter: wgpu::Adapter,
    device: wgpu::Device,
    queue: wgpu::Queue,
    session: openxr::Session<openxr::Vulkan>,
    frame_waiter: openxr::FrameWaiter,
    frame_stream: openxr::FrameStream<openxr::Vulkan>,
    space: openxr::Space,
    blend_mode: openxr::EnvironmentBlendMode,
    swapchains: [EyeSwapchain; 2],
    attachments: StereoSwapchainAttachments,
    actions: BoundActions,
    config: XrConfig,
    state: XrSessionState,
    session_running: bool,
    frame_index: u64,
    last_located_views: Option<[openxr::View; 2]>,
}

impl std::fmt::Debug for OpenXrBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OpenXrBackend")
            .field("state", &self.state)
            .field("session_running", &self.session_running)
            .field("eye_extent", &self.eye_extent())
            .field("frame_index", &self.frame_index)
            .finish()
    }
}

impl OpenXrBackend {
    /// Connects to the host's active OpenXR runtime, negotiates `XR_KHR_vulkan_enable2` + `wgpu`
    /// Vulkan interop, allocates stereo `XrSwapchain`s, and binds hand controller [`XrActions`].
    pub fn new(config: XrConfig) -> Result<Self, XrError> {
        // SAFETY: Dynamically loads the system's OpenXR loader shared library (`openxr_loader`)
        // via `libloading`. Returns `Err` cleanly when no OpenXR loader is installed.
        let xr_entry =
            unsafe { openxr::Entry::load() }.map_err(|e| XrError::NoRuntime(e.to_string()))?;

        let available_exts = xr_entry.enumerate_extensions().map_err(runtime_err)?;
        if !available_exts.khr_vulkan_enable2 {
            return Err(XrError::UnsupportedExtension(String::from(
                "XR_KHR_vulkan_enable2",
            )));
        }

        let mut enabled_exts = openxr::ExtensionSet::default();
        enabled_exts.khr_vulkan_enable2 = true;

        let xr_instance = xr_entry
            .create_instance(
                &openxr::ApplicationInfo {
                    application_name: &config.app_name,
                    application_version: config.app_version,
                    engine_name: "Relic",
                    engine_version: 1,
                    api_version: openxr::Version::new(1, 0, 0),
                },
                &enabled_exts,
                &[],
            )
            .map_err(|e| XrError::NoRuntime(e.to_string()))?;

        let system = xr_instance
            .system(openxr::FormFactor::HEAD_MOUNTED_DISPLAY)
            .map_err(|e| XrError::NoRuntime(e.to_string()))?;

        let blend_mode = select_blend_mode(&xr_instance, system, config.blend_mode)?;

        let vk_reqs = xr_instance
            .graphics_requirements::<openxr::Vulkan>(system)
            .map_err(runtime_err)?;
        let target_vk_version = vk::make_api_version(0, 1, 2, 0);
        let min_xr_vk = openxr::Version::new(1, 1, 0);
        if vk_reqs.min_api_version_supported > openxr::Version::new(1, 2, 0)
            || vk_reqs.max_api_version_supported < min_xr_vk
        {
            return Err(XrError::Vulkan(format!(
                "incompatible OpenXR Vulkan version range {}..={}",
                vk_reqs.min_api_version_supported, vk_reqs.max_api_version_supported
            )));
        }

        let (
            wgpu_instance,
            wgpu_adapter,
            device,
            queue,
            vk_instance_raw,
            vk_phys_dev_raw,
            vk_device_raw,
            queue_family_index,
        ) = init_shared_vulkan_wgpu(&xr_instance, system, &config, target_vk_version)?;

        // SAFETY: `vk_instance_raw`, `vk_phys_dev_raw`, and `vk_device_raw` were created through
        // `XR_KHR_vulkan_enable2` for `system` and outlive `session` (owned by `_wgpu_instance`
        // and `device` fields declared above `session` in `OpenXrBackend` struct drop order).
        let (session, frame_waiter, frame_stream) = unsafe {
            xr_instance.create_session::<openxr::Vulkan>(
                system,
                &openxr::vulkan::SessionCreateInfo {
                    instance: vk_instance_raw as *const _,
                    physical_device: vk_phys_dev_raw as *const _,
                    device: vk_device_raw as *const _,
                    queue_family_index,
                    queue_index: 0,
                },
            )
        }
        .map_err(runtime_err)?;

        let space = create_reference_space(&session, config.reference_space)?;
        let view_cfgs = xr_instance
            .enumerate_view_configuration_views(
                system,
                openxr::ViewConfigurationType::PRIMARY_STEREO,
            )
            .map_err(runtime_err)?;
        if view_cfgs.len() < 2 {
            return Err(XrError::Runtime(format!(
                "expected 2 PRIMARY_STEREO views, runtime reported {}",
                view_cfgs.len()
            )));
        }

        let (vk_color_format, wgpu_color_format) = select_swapchain_format(&session)?;
        let eye_w = view_cfgs[0].recommended_image_rect_width.max(1);
        let eye_h = view_cfgs[0].recommended_image_rect_height.max(1);
        let left_swap = create_eye_swapchain(
            &session,
            &device,
            vk_color_format,
            wgpu_color_format,
            eye_w,
            eye_h,
            "relic-openxr-left-swapchain",
        )?;
        let right_swap = create_eye_swapchain(
            &session,
            &device,
            vk_color_format,
            wgpu_color_format,
            view_cfgs[1].recommended_image_rect_width.max(1),
            view_cfgs[1].recommended_image_rect_height.max(1),
            "relic-openxr-right-swapchain",
        )?;

        let formats = swapchain_target_formats(wgpu_color_format, config.samples);
        let attachments = StereoSwapchainAttachments::new(&device, eye_w, eye_h, formats);
        let actions = bind_controller_actions(&xr_instance, &session, config.action_profile)?;

        Ok(Self {
            _xr_entry: xr_entry,
            xr_instance,
            _wgpu_instance: wgpu_instance,
            _wgpu_adapter: wgpu_adapter,
            device,
            queue,
            session,
            frame_waiter,
            frame_stream,
            space,
            blend_mode,
            swapchains: [left_swap, right_swap],
            attachments,
            actions,
            config,
            state: XrSessionState::Idle,
            session_running: false,
            frame_index: 0,
            last_located_views: None,
        })
    }
}

#[inline]
fn runtime_err(err: impl std::fmt::Display) -> XrError {
    XrError::Runtime(err.to_string())
}

fn bind_controller_actions(
    instance: &openxr::Instance,
    session: &openxr::Session<openxr::Vulkan>,
    profile: XrActionProfile,
) -> Result<BoundActions, XrError> {
    let action_set = instance
        .create_action_set("relic_xr_input", "Relic XR Controller Actions", 0)
        .map_err(runtime_err)?;
    let left_path = instance
        .string_to_path("/user/hand/left")
        .map_err(runtime_err)?;
    let right_path = instance
        .string_to_path("/user/hand/right")
        .map_err(runtime_err)?;
    let hands = [left_path, right_path];

    let aim_pose = action_set
        .create_action::<openxr::Posef>("aim_pose", "Pointer Aim Pose", &hands)
        .map_err(runtime_err)?;
    let grip_pose = action_set
        .create_action::<openxr::Posef>("grip_pose", "Hand Grip Pose", &hands)
        .map_err(runtime_err)?;
    let trigger = action_set
        .create_action::<f32>("trigger", "Trigger Pull", &hands)
        .map_err(runtime_err)?;
    let squeeze = action_set
        .create_action::<f32>("squeeze", "Grip Squeeze", &hands)
        .map_err(runtime_err)?;
    let thumbstick = action_set
        .create_action::<openxr::Vector2f>("thumbstick", "Thumbstick", &hands)
        .map_err(runtime_err)?;
    let primary_click = action_set
        .create_action::<bool>("primary_click", "Primary Button (A / X)", &hands)
        .map_err(runtime_err)?;
    let secondary_click = action_set
        .create_action::<bool>("secondary_click", "Secondary Button (B / Y)", &hands)
        .map_err(runtime_err)?;
    let thumbstick_click = action_set
        .create_action::<bool>("thumbstick_click", "Thumbstick Click", &hands)
        .map_err(runtime_err)?;
    let menu_click = action_set
        .create_action::<bool>("menu_click", "Menu Button", &hands)
        .map_err(runtime_err)?;
    let haptic = action_set
        .create_action::<openxr::Haptic>("haptic", "Controller Vibration", &hands)
        .map_err(runtime_err)?;

    let path = |s: &str| instance.string_to_path(s).map_err(runtime_err);

    let simple_profile = path("/interaction_profiles/khr/simple_controller")?;
    instance
        .suggest_interaction_profile_bindings(
            simple_profile,
            &[
                openxr::Binding::new(&aim_pose, path("/user/hand/left/input/aim/pose")?),
                openxr::Binding::new(&aim_pose, path("/user/hand/right/input/aim/pose")?),
                openxr::Binding::new(&grip_pose, path("/user/hand/left/input/grip/pose")?),
                openxr::Binding::new(&grip_pose, path("/user/hand/right/input/grip/pose")?),
                openxr::Binding::new(&primary_click, path("/user/hand/left/input/select/click")?),
                openxr::Binding::new(&primary_click, path("/user/hand/right/input/select/click")?),
                openxr::Binding::new(&menu_click, path("/user/hand/left/input/menu/click")?),
                openxr::Binding::new(&haptic, path("/user/hand/left/output/haptic")?),
                openxr::Binding::new(&haptic, path("/user/hand/right/output/haptic")?),
            ],
        )
        .map_err(runtime_err)?;

    if profile == XrActionProfile::UniversalTouchAndSimple
        && let Ok(touch_profile) = path("/interaction_profiles/oculus/touch_controller")
        && let Err(_unsupported) = instance.suggest_interaction_profile_bindings(
            touch_profile,
            &[
                openxr::Binding::new(&aim_pose, path("/user/hand/left/input/aim/pose")?),
                openxr::Binding::new(&aim_pose, path("/user/hand/right/input/aim/pose")?),
                openxr::Binding::new(&grip_pose, path("/user/hand/left/input/grip/pose")?),
                openxr::Binding::new(&grip_pose, path("/user/hand/right/input/grip/pose")?),
                openxr::Binding::new(&trigger, path("/user/hand/left/input/trigger/value")?),
                openxr::Binding::new(&trigger, path("/user/hand/right/input/trigger/value")?),
                openxr::Binding::new(&squeeze, path("/user/hand/left/input/squeeze/value")?),
                openxr::Binding::new(&squeeze, path("/user/hand/right/input/squeeze/value")?),
                openxr::Binding::new(&thumbstick, path("/user/hand/left/input/thumbstick")?),
                openxr::Binding::new(&thumbstick, path("/user/hand/right/input/thumbstick")?),
                openxr::Binding::new(&primary_click, path("/user/hand/left/input/x/click")?),
                openxr::Binding::new(&primary_click, path("/user/hand/right/input/a/click")?),
                openxr::Binding::new(&secondary_click, path("/user/hand/left/input/y/click")?),
                openxr::Binding::new(&secondary_click, path("/user/hand/right/input/b/click")?),
                openxr::Binding::new(
                    &thumbstick_click,
                    path("/user/hand/left/input/thumbstick/click")?,
                ),
                openxr::Binding::new(
                    &thumbstick_click,
                    path("/user/hand/right/input/thumbstick/click")?,
                ),
                openxr::Binding::new(&menu_click, path("/user/hand/left/input/menu/click")?),
                openxr::Binding::new(&haptic, path("/user/hand/left/output/haptic")?),
                openxr::Binding::new(&haptic, path("/user/hand/right/output/haptic")?),
            ],
        )
    {
        // Runtimes that do not expose `/interaction_profiles/oculus/touch_controller` fall back
        // automatically to the suggested `khr/simple_controller` bindings above.
    }

    let aim_left = aim_pose
        .create_space(session.clone(), left_path, openxr::Posef::IDENTITY)
        .map_err(runtime_err)?;
    let aim_right = aim_pose
        .create_space(session.clone(), right_path, openxr::Posef::IDENTITY)
        .map_err(runtime_err)?;
    let grip_left = grip_pose
        .create_space(session.clone(), left_path, openxr::Posef::IDENTITY)
        .map_err(runtime_err)?;
    let grip_right = grip_pose
        .create_space(session.clone(), right_path, openxr::Posef::IDENTITY)
        .map_err(runtime_err)?;

    session
        .attach_action_sets(&[&action_set])
        .map_err(runtime_err)?;

    Ok(BoundActions {
        action_set,
        hand_paths: hands,
        aim_pose,
        grip_pose,
        aim_spaces: [aim_left, aim_right],
        grip_spaces: [grip_left, grip_right],
        trigger,
        squeeze,
        thumbstick,
        primary_click,
        secondary_click,
        thumbstick_click,
        menu_click,
        haptic,
    })
}

#[inline]
fn convert_pose(p: openxr::Posef) -> XrPose {
    XrPose::new(
        Vec3::new(p.position.x, p.position.y, p.position.z),
        Quat::from_xyzw(
            p.orientation.x,
            p.orientation.y,
            p.orientation.z,
            p.orientation.w,
        ),
    )
}

#[inline]
fn convert_fov(f: openxr::Fovf) -> XrFov {
    XrFov::new(f.angle_left, f.angle_right, f.angle_up, f.angle_down)
}

impl OpenXrBackend {
    fn sample_actions(&self, time: openxr::Time) -> XrActions {
        if self.state != XrSessionState::Focused {
            return XrActions::default();
        }
        if self
            .session
            .sync_actions(&[openxr::ActiveActionSet::new(&self.actions.action_set)])
            .is_err()
        {
            return XrActions::default();
        }
        let sample_hand = |hand: XrHand| -> XrControllerState {
            let i = hand.index();
            let sub = self.actions.hand_paths[i];
            let aim_active = self
                .actions
                .aim_pose
                .is_active(&self.session, sub)
                .unwrap_or(false);
            let grip_active = self
                .actions
                .grip_pose
                .is_active(&self.session, sub)
                .unwrap_or(false);
            let trig_state = self.actions.trigger.state(&self.session, sub).ok();
            if !aim_active && !grip_active && trig_state.is_none() {
                return XrControllerState::inactive(hand);
            }
            let locate = |sp: &openxr::Space| -> Option<XrPose> {
                let loc = sp.locate(&self.space, time).ok()?;
                let valid = loc.location_flags.contains(
                    openxr::SpaceLocationFlags::POSITION_VALID
                        | openxr::SpaceLocationFlags::ORIENTATION_VALID,
                );
                valid.then(|| convert_pose(loc.pose))
            };
            let trigger_val = trig_state.map_or(0.0, |s| s.current_state);
            let squeeze_val = self
                .actions
                .squeeze
                .state(&self.session, sub)
                .map_or(0.0, |s| s.current_state);
            let stick_val = self
                .actions
                .thumbstick
                .state(&self.session, sub)
                .map_or(Vec2::ZERO, |s| {
                    Vec2::new(s.current_state.x, s.current_state.y)
                });
            let flag = |act: &openxr::Action<bool>, bit: XrButtons| -> XrButtons {
                if act.state(&self.session, sub).is_ok_and(|s| s.current_state) {
                    bit
                } else {
                    XrButtons::NONE
                }
            };
            let mut buttons = flag(&self.actions.primary_click, XrButtons::PRIMARY)
                | flag(&self.actions.secondary_click, XrButtons::SECONDARY)
                | flag(&self.actions.thumbstick_click, XrButtons::THUMBSTICK_CLICK)
                | flag(&self.actions.menu_click, XrButtons::MENU);
            if trigger_val > 0.75 {
                buttons |= XrButtons::TRIGGER_CLICK;
            }
            if squeeze_val > 0.75 {
                buttons |= XrButtons::SQUEEZE_CLICK;
            }
            XrControllerState::new(hand)
                .with_aim_pose(
                    aim_active
                        .then(|| locate(&self.actions.aim_spaces[i]))
                        .flatten(),
                )
                .with_grip_pose(
                    grip_active
                        .then(|| locate(&self.actions.grip_spaces[i]))
                        .flatten(),
                )
                .with_trigger(trigger_val)
                .with_squeeze(squeeze_val)
                .with_thumbstick(stick_val)
                .with_buttons(buttons)
        };
        XrActions::new(sample_hand(XrHand::Left), sample_hand(XrHand::Right))
    }
}

impl XrBackend for OpenXrBackend {
    #[inline]
    fn device(&self) -> &wgpu::Device {
        &self.device
    }

    #[inline]
    fn queue(&self) -> &wgpu::Queue {
        &self.queue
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
        [self.swapchains[0].width, self.swapchains[0].height]
    }

    #[inline]
    fn target_formats(&self) -> TargetFormats {
        self.attachments.formats()
    }

    fn poll_events(&mut self) -> Result<XrSessionState, XrError> {
        let mut buf = openxr::EventDataBuffer::new();
        while let Some(event) = self.xr_instance.poll_event(&mut buf).map_err(runtime_err)? {
            match event {
                openxr::Event::SessionStateChanged(change) => match change.state() {
                    openxr::SessionState::IDLE | openxr::SessionState::UNKNOWN => {
                        self.state = XrSessionState::Idle;
                    }
                    openxr::SessionState::READY => {
                        self.session
                            .begin(openxr::ViewConfigurationType::PRIMARY_STEREO)
                            .map_err(runtime_err)?;
                        self.session_running = true;
                        self.state = XrSessionState::Ready;
                    }
                    openxr::SessionState::SYNCHRONIZED => {
                        self.state = XrSessionState::Synchronized;
                    }
                    openxr::SessionState::VISIBLE => {
                        self.state = XrSessionState::Visible;
                    }
                    openxr::SessionState::FOCUSED => {
                        self.state = XrSessionState::Focused;
                    }
                    openxr::SessionState::STOPPING => {
                        if self.session_running {
                            self.session.end().map_err(runtime_err)?;
                            self.session_running = false;
                        }
                        self.state = XrSessionState::Stopping;
                    }
                    openxr::SessionState::EXITING | openxr::SessionState::LOSS_PENDING => {
                        self.session_running = false;
                        self.state = XrSessionState::Exiting;
                    }
                    _ => {}
                },
                openxr::Event::InstanceLossPending(_) => {
                    self.session_running = false;
                    self.state = XrSessionState::Exiting;
                }
                _ => {}
            }
        }
        Ok(self.state)
    }

    fn begin_frame(&mut self) -> Result<Option<XrFrame>, XrError> {
        if !self.session_running {
            return Ok(None);
        }
        let xr_state = self.frame_waiter.wait().map_err(runtime_err)?;
        self.frame_stream.begin().map_err(runtime_err)?;

        let idx = self.frame_index;
        self.frame_index = self.frame_index.saturating_add(1);
        let time = xr_state.predicted_display_time;

        if !xr_state.should_render {
            self.last_located_views = None;
            self.frame_stream
                .end(time, self.blend_mode, &[])
                .map_err(runtime_err)?;
            return Ok(Some(XrFrame {
                frame_index: idx,
                predicted_display_time_nanos: time.as_nanos(),
                predicted_display_period_nanos: xr_state.predicted_display_period.as_nanos(),
                should_render: false,
                views: XrStereoViews::default().with_clip_planes(self.config.near, self.config.far),
                actions: XrActions::default(),
                eye_extent: self.eye_extent(),
                color_format: self.attachments.formats().color,
            }));
        }

        let (_, views) = self
            .session
            .locate_views(
                openxr::ViewConfigurationType::PRIMARY_STEREO,
                time,
                &self.space,
            )
            .map_err(runtime_err)?;
        if views.len() < 2 {
            self.frame_stream
                .end(time, self.blend_mode, &[])
                .map_err(runtime_err)?;
            return Err(XrError::Runtime(String::from(
                "locate_views returned fewer than 2 stereo views",
            )));
        }
        self.last_located_views = Some([views[0], views[1]]);
        let stereo_views = XrStereoViews::new(
            XrView::new(
                XrEye::Left,
                convert_pose(views[0].pose),
                convert_fov(views[0].fov),
            ),
            XrView::new(
                XrEye::Right,
                convert_pose(views[1].pose),
                convert_fov(views[1].fov),
            ),
        )
        .with_clip_planes(self.config.near, self.config.far);

        let actions = self.sample_actions(time);
        Ok(Some(XrFrame {
            frame_index: idx,
            predicted_display_time_nanos: time.as_nanos(),
            predicted_display_period_nanos: xr_state.predicted_display_period.as_nanos(),
            should_render: true,
            views: stereo_views,
            actions,
            eye_extent: self.eye_extent(),
            color_format: self.attachments.formats().color,
        }))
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
        if !self.session_running {
            return Err(XrError::SessionNotRunning);
        }
        if !frame.should_render {
            return Ok(());
        }
        let time = openxr::Time::from_nanos(frame.predicted_display_time_nanos);
        let Some(raw_views) = self.last_located_views else {
            self.frame_stream
                .end(time, self.blend_mode, &[])
                .map_err(runtime_err)?;
            return Ok(());
        };

        let left_idx = self.swapchains[0]
            .handle
            .acquire_image()
            .map_err(runtime_err)? as usize;
        self.swapchains[0]
            .handle
            .wait_image(openxr::Duration::INFINITE)
            .map_err(runtime_err)?;

        let right_idx = self.swapchains[1]
            .handle
            .acquire_image()
            .map_err(runtime_err)? as usize;
        self.swapchains[1]
            .handle
            .wait_image(openxr::Duration::INFINITE)
            .map_err(runtime_err)?;

        let render_res = (|| -> Result<(), XrError> {
            let left_view = self.swapchains[0].views.get(left_idx).ok_or_else(|| {
                XrError::Runtime(String::from("left swapchain index out of bounds"))
            })?;
            let right_view = self.swapchains[1].views.get(right_idx).ok_or_else(|| {
                XrError::Runtime(String::from("right swapchain index out of bounds"))
            })?;
            let stereo_target = self.attachments.targets(left_view, right_view);

            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("relic-openxr-stereo-frame"),
                });
            record(&self.device, &self.queue, &mut encoder, stereo_target);
            self.queue.submit([encoder.finish()]);
            Ok(())
        })();

        let release_left = self.swapchains[0].handle.release_image();
        let release_right = self.swapchains[1].handle.release_image();
        render_res?;
        release_left.map_err(runtime_err)?;
        release_right.map_err(runtime_err)?;

        let rect = |sw: &EyeSwapchain| openxr::Rect2Di {
            offset: openxr::Offset2Di { x: 0, y: 0 },
            extent: openxr::Extent2Di {
                width: sw.width as i32,
                height: sw.height as i32,
            },
        };
        let proj_views = [
            openxr::CompositionLayerProjectionView::new()
                .pose(raw_views[0].pose)
                .fov(raw_views[0].fov)
                .sub_image(
                    openxr::SwapchainSubImage::new()
                        .swapchain(&self.swapchains[0].handle)
                        .image_array_index(0)
                        .image_rect(rect(&self.swapchains[0])),
                ),
            openxr::CompositionLayerProjectionView::new()
                .pose(raw_views[1].pose)
                .fov(raw_views[1].fov)
                .sub_image(
                    openxr::SwapchainSubImage::new()
                        .swapchain(&self.swapchains[1].handle)
                        .image_array_index(0)
                        .image_rect(rect(&self.swapchains[1])),
                ),
        ];
        let layer = openxr::CompositionLayerProjection::new()
            .space(&self.space)
            .views(&proj_views);
        self.frame_stream
            .end(time, self.blend_mode, &[&layer])
            .map_err(runtime_err)?;
        Ok(())
    }

    fn trigger_haptic(
        &mut self,
        hand: XrHand,
        amplitude: f32,
        duration_secs: f32,
    ) -> Result<(), XrError> {
        if self.state != XrSessionState::Focused {
            return Ok(());
        }
        let amp = if amplitude.is_finite() {
            amplitude.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let nanos = if duration_secs.is_finite() && duration_secs > 0.0 {
            (f64::from(duration_secs) * 1.0e9) as i64
        } else {
            0
        };
        let event = openxr::HapticVibration::new()
            .amplitude(amp)
            .duration(openxr::Duration::from_nanos(nanos))
            .frequency(openxr::FREQUENCY_UNSPECIFIED);
        self.actions
            .haptic
            .apply_feedback(&self.session, self.actions.hand_paths[hand.index()], &event)
            .map_err(runtime_err)
    }
}
