//! Real OpenXR 1.x headset runtime backend (`feature = "openxr"`) using dynamic OpenXR loader
//! discovery (`openxr::Entry::load`), `XR_KHR_vulkan_enable2` Vulkan device creation, and
//! zero-copy Vulkan swapchain wrapping into [`relic_render::StereoTarget`].

mod extensions;
mod foveation;
mod poses;
mod quad;
mod space_warp;
mod visibility_mask;
mod vulkan;

pub use self::space_warp::SpaceWarpTarget;

use relic_core::glam::{Quat, Vec2, Vec3};
use relic_core::{
    XrButtons, XrControllerState, XrEye, XrFov, XrHand, XrPose, XrStereoViews, XrView,
};
use relic_render::{MultiviewColor, StereoSwapchainAttachments, StereoTarget, TargetFormats};
use wgpu::vk;

use self::vulkan::{
    StereoSwapchain, create_reference_space, create_stereo_swapchain, init_shared_vulkan_wgpu,
    select_blend_mode, select_swapchain_format, swapchain_target_formats, with_queue,
};
use crate::config::{
    VisibilityMaskMesh, XrActionProfile, XrActions, XrConfig, XrError, XrFoveationLevel, XrFrame,
    XrQuadLayer, XrQuadLayerId, XrSessionState, sanitize_sub_extent,
};
use crate::{XrBackend, XrLayerSharpening, XrPerformanceLevel};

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
    swapchain: StereoSwapchain,
    quad_layers: Vec<quad::QuadSwapchain>,
    space_warp: Option<space_warp::SpaceWarpSwapchains>,
    space_warp_extent: Option<[u32; 2]>,
    visibility_masks: visibility_mask::VisibilityMasks,
    attachments: StereoSwapchainAttachments,
    actions: BoundActions,
    active_exts: extensions::ActiveExtensions,
    layer_settings: Option<openxr::sys::CompositionLayerSettingsFB>,
    current_refresh_rate_hz: Option<f32>,
    last_perf_notification: Option<(
        openxr::sys::PerfSettingsDomainEXT,
        openxr::sys::PerfSettingsNotificationLevelEXT,
    )>,
    sub_extent: Option<[u32; 2]>,
    is_foveated: bool,
    active_foveation: XrFoveationLevel,
    config: XrConfig,
    state: XrSessionState,
    session_running: bool,
    frame_index: u64,
    last_located_views: Option<[openxr::View; 2]>,
    /// Eye poses of the last frame the runtime tracked the head in.
    tracked_poses: Option<[openxr::Posef; 2]>,
}

impl Drop for OpenXrBackend {
    /// Waits for the frames the GPU still draws, whose images go away with the swapchains.
    fn drop(&mut self) {
        if let Err(err) = self.device.poll(wgpu::PollType::wait_indefinitely()) {
            eprintln!("relic-xr: waiting for the GPU at the end of the session failed: {err}");
        }
    }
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

        // Android's loader answers nothing until it knows the JVM and the activity, which the
        // host registers with `ndk-context`.
        #[cfg(target_os = "android")]
        xr_entry
            .initialize_android_loader()
            .map_err(|e| XrError::NoRuntime(format!("Android loader initialization: {e}")))?;

        let available_exts = xr_entry.enumerate_extensions().map_err(runtime_err)?;
        if !available_exts.khr_vulkan_enable2 {
            return Err(XrError::UnsupportedExtension(String::from(
                "XR_KHR_vulkan_enable2",
            )));
        }

        let mut enabled_exts = openxr::ExtensionSet::default();
        enabled_exts.khr_vulkan_enable2 = true;
        #[cfg(target_os = "android")]
        {
            enabled_exts.khr_android_create_instance = available_exts.khr_android_create_instance;
        }
        let layer_sharpening = config.layer_sharpening;
        let active_exts = extensions::enable_optional(
            &available_exts,
            &mut enabled_exts,
            layer_sharpening != XrLayerSharpening::Off,
            &config,
        );

        let xr_instance = xr_entry
            .create_instance(
                &openxr::ApplicationInfo {
                    application_name: &config.app_name,
                    application_version: config.app_version,
                    engine_name: "Relic",
                    engine_version: 1,
                    // Report OpenXR 1.0.34 headers: every OpenXR 1.0/1.1 runtime accepts any 1.0.x
                    // patch version, while Meta Horizon OS strips `XrSwapchainCreateInfo::next`
                    // (disabling `XR_FB_foveation` swapchains) when `api_version < 1.0.23`.
                    api_version: openxr::Version::new(1, 0, 34),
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

        let vulkan::SharedVulkanDevice {
            wgpu_instance,
            wgpu_adapter,
            device,
            queue,
            vk_instance,
            vk_physical_device,
        } = init_shared_vulkan_wgpu(
            &xr_instance,
            system,
            &config,
            target_vk_version,
            active_exts.foveation,
        )?;

        // SAFETY: the instance and the device were created through `XR_KHR_vulkan_enable2` for
        // `system`, and the guard keeps both alive until after the session is destroyed.
        let (session, frame_waiter, frame_stream) = unsafe {
            xr_instance.create_session_with_guard::<openxr::Vulkan>(
                system,
                &openxr::vulkan::SessionCreateInfo {
                    instance: vk_instance.as_raw() as *const _,
                    physical_device: vk_physical_device.as_raw() as *const _,
                    device: device.raw_vk_device().handle().as_raw() as *const _,
                    queue_family_index: device.graphics_queue_family(),
                    queue_index: 0,
                },
                Box::new((device.clone(), wgpu_instance.clone())),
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
        let extent = |view: &openxr::ViewConfigurationView| {
            (
                config.scaled_extent(view.recommended_image_rect_width, view.max_image_rect_width),
                config.scaled_extent(
                    view.recommended_image_rect_height,
                    view.max_image_rect_height,
                ),
            )
        };
        let (eye_w, eye_h) = extent(&view_cfgs[0]);
        let (right_w, right_h) = extent(&view_cfgs[1]);
        let (swapchain, is_foveated, active_foveation) = if active_exts.foveation
            && relic_render::supports_foveation(&device)
            && (eye_w, eye_h) == (right_w, right_h)
        {
            match foveation::create_foveated_array_swapchain(
                &xr_instance,
                &session,
                &device,
                vk_color_format,
                wgpu_color_format,
                eye_w,
                eye_h,
                config.foveation_level,
            ) {
                Ok(fov_swap) => (fov_swap, true, config.foveation_level),
                Err(err) => {
                    eprintln!("relic-xr: XR_FB_foveation_vulkan fallback to Off: {err}");
                    let fallback = create_stereo_swapchain(
                        &session,
                        &device,
                        vk_color_format,
                        wgpu_color_format,
                        (eye_w, eye_h),
                        (right_w, right_h),
                    )?;
                    (fallback, false, XrFoveationLevel::Off)
                }
            }
        } else {
            let swap = create_stereo_swapchain(
                &session,
                &device,
                vk_color_format,
                wgpu_color_format,
                (eye_w, eye_h),
                (right_w, right_h),
            )?;
            (swap, false, XrFoveationLevel::Off)
        };
        let formats = swapchain_target_formats(wgpu_color_format, config.samples, is_foveated);
        let attachments = StereoSwapchainAttachments::new(&device, eye_w, eye_h, formats);
        let actions = bind_controller_actions(&xr_instance, &session, config.action_profile)?;
        if active_exts.color_space {
            extensions::configure_color_space(&session);
        }
        let current_refresh_rate_hz = if active_exts.display_refresh_rate {
            extensions::configure_refresh_rate(&session, config.refresh_rate_hz)
        } else {
            None
        };
        let visibility_masks = if active_exts.visibility_mask {
            visibility_mask::VisibilityMasks::query_all(&session)
        } else {
            visibility_mask::VisibilityMasks::default()
        };
        let space_warp_extent = if active_exts.space_warp {
            space_warp::query_recommended_extent(&xr_instance, system)
        } else {
            None
        };
        let space_warp = if config.space_warp
            && let Some(ext) = space_warp_extent
        {
            match space_warp::SpaceWarpSwapchains::create(&session, &device, ext) {
                Ok(sw) => Some(sw),
                Err(err) => {
                    eprintln!("relic-xr: XR_FB_space_warp unavailable: {err}");
                    None
                }
            }
        } else {
            None
        };

        let layer_settings = extensions::layer_sharpening_settings(
            active_exts.composition_layer_settings,
            layer_sharpening,
        );
        if layer_settings.is_some() {
            eprintln!(
                "relic-xr: XR_FB_composition_layer_settings enabled ({}, space_warp={})",
                extensions::filter_name(layer_sharpening),
                space_warp.is_some(),
            );
        }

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
            swapchain,
            quad_layers: Vec::new(),
            space_warp,
            space_warp_extent,
            visibility_masks,
            attachments,
            actions,
            active_exts,
            layer_settings,
            current_refresh_rate_hz,
            last_perf_notification: None,
            sub_extent: None,
            is_foveated,
            active_foveation,
            config,
            state: XrSessionState::Idle,
            session_running: false,
            frame_index: 0,
            last_located_views: None,
            tracked_poses: None,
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

fn submit_projection_frame(
    frame_stream: &mut openxr::FrameStream<openxr::Vulkan>,
    space: &openxr::Space,
    blend_mode: openxr::EnvironmentBlendMode,
    layer_settings: Option<&openxr::sys::CompositionLayerSettingsFB>,
    quad_layers: &[quad::QuadSwapchain],
    time: openxr::Time,
    proj_views: &[openxr::CompositionLayerProjectionView<'_, openxr::Vulkan>; 2],
) -> openxr::Result<()> {
    let base = openxr::CompositionLayerProjection::new()
        .space(space)
        .views(proj_views);
    let layer = if let Some(settings) = layer_settings {
        let mut raw = base.into_raw();
        raw.next = (&raw const *settings).cast();
        // SAFETY: `settings` is borrowed from `self.layer_settings` and outlives `layer` across
        // the `frame_stream.end(...)` call below.
        unsafe { openxr::CompositionLayerProjection::from_raw(raw) }
    } else {
        base
    };
    if quad_layers.is_empty() {
        return frame_stream.end(time, blend_mode, &[&layer]);
    }
    // Steady frames submit their quads from the stack; only more than `STACK_QUADS` visible
    // overlays fall back to the heap.
    const STACK_QUADS: usize = 8;
    let mut quads: [Option<openxr::CompositionLayerQuad<'_, openxr::Vulkan>>; STACK_QUADS] =
        std::array::from_fn(|_| None);
    let mut overflow: Vec<openxr::CompositionLayerQuad<'_, openxr::Vulkan>> = Vec::new();
    let mut count = 0;
    for quad in quad_layers
        .iter()
        .filter_map(|q| q.composition_layer(space))
    {
        if let Some(slot) = quads.get_mut(count) {
            *slot = Some(quad);
            count += 1;
        } else {
            overflow.push(quad);
        }
    }
    if count == 0 {
        return frame_stream.end(time, blend_mode, &[&layer]);
    }
    if overflow.is_empty() {
        let mut layers: [&openxr::CompositionLayerBase<'_, openxr::Vulkan>; STACK_QUADS + 1] =
            [&layer; STACK_QUADS + 1];
        for (dst, quad) in layers[1..].iter_mut().zip(quads.iter().flatten()) {
            *dst = quad;
        }
        return frame_stream.end(time, blend_mode, &layers[..=count]);
    }
    let mut layers: Vec<&openxr::CompositionLayerBase<'_, openxr::Vulkan>> =
        Vec::with_capacity(1 + count + overflow.len());
    layers.push(&layer);
    layers.extend(
        quads
            .iter()
            .flatten()
            .map(|q| -> &openxr::CompositionLayerBase<'_, openxr::Vulkan> { q }),
    );
    layers.extend(
        overflow
            .iter()
            .map(|q| -> &openxr::CompositionLayerBase<'_, openxr::Vulkan> { q }),
    );
    frame_stream.end(time, blend_mode, &layers)
}

fn end_projection_frame(
    queue: &wgpu::Queue,
    frame_stream: &mut openxr::FrameStream<openxr::Vulkan>,
    space: &openxr::Space,
    blend_mode: openxr::EnvironmentBlendMode,
    layer_settings: &mut Option<openxr::sys::CompositionLayerSettingsFB>,
    quad_layers: &[quad::QuadSwapchain],
    time: openxr::Time,
    proj_views: &[openxr::CompositionLayerProjectionView<'_, openxr::Vulkan>; 2],
) -> Result<(), XrError> {
    let mut retried = false;
    loop {
        let ended = with_queue(queue, || {
            submit_projection_frame(
                frame_stream,
                space,
                blend_mode,
                layer_settings.as_ref(),
                quad_layers,
                time,
                proj_views,
            )
        });
        match ended {
            Ok(()) => return Ok(()),
            // If a runtime already closed the frame on the rejected first call, a retry sees
            // `ERROR_CALL_ORDER_INVALID`; `layer_settings` is now downgraded for future frames.
            Err(openxr::sys::Result::ERROR_CALL_ORDER_INVALID) if retried => return Ok(()),
            Err(err)
                if layer_settings.is_some()
                    && extensions::is_recoverable_layer_settings_error(err)
                    && extensions::downgrade_layer_sharpening(layer_settings) =>
            {
                match layer_settings.as_ref() {
                    Some(_) => eprintln!(
                        "relic-xr: xrEndFrame rejected QUALITY_SHARPENING ({err:?}); falling back to NORMAL_SHARPENING"
                    ),
                    None => eprintln!(
                        "relic-xr: xrEndFrame rejected NORMAL_SHARPENING ({err:?}); disabling XR_FB_composition_layer_settings"
                    ),
                }
                retried = true;
            }
            Err(err) => return Err(runtime_err(err)),
        }
    }
}

impl OpenXrBackend {
    /// Current display refresh rate in Hz reported by `XR_FB_display_refresh_rate`, if supported.
    #[inline]
    pub const fn refresh_rate_hz(&self) -> Option<f32> {
        self.current_refresh_rate_hz
    }

    /// Active CPU [`XrPerformanceLevel`] hint configured on this session (for independent
    /// `(cpu, gpu)` domain inspection, see [`Self::domain_performance_levels`]).
    #[inline]
    pub const fn performance_level(&self) -> XrPerformanceLevel {
        self.config.performance_level
    }

    /// Active `(cpu, gpu)` [`XrPerformanceLevel`] hints configured on this session.
    #[inline]
    pub const fn domain_performance_levels(&self) -> (XrPerformanceLevel, XrPerformanceLevel) {
        self.config.domain_performance_levels()
    }

    /// Dynamically updates both the CPU and GPU [`XrPerformanceLevel`] hints to `level` via
    /// `XR_EXT_performance_settings`.
    ///
    /// Also updates the stored session levels so subsequent `READY` / `FOCUSED` transitions
    /// re-apply `level` automatically.
    pub fn set_performance_level(&mut self, level: XrPerformanceLevel) {
        self.set_domain_performance_levels(level, level);
    }

    /// Dynamically updates the independent `(cpu, gpu)` [`XrPerformanceLevel`] hints via
    /// `XR_EXT_performance_settings` (for example `(SustainedHigh, Boost)` during steady-state
    /// rendering on standalone mobile headsets after `(Boost, Boost)` startup loading).
    ///
    /// Also updates the stored session levels so subsequent `READY` / `FOCUSED` transitions
    /// re-apply `(cpu, gpu)` automatically.
    pub fn set_domain_performance_levels(
        &mut self,
        cpu: XrPerformanceLevel,
        gpu: XrPerformanceLevel,
    ) {
        self.config.performance_level = cpu;
        self.config.gpu_performance_level = gpu;
        if self.session_running && self.active_exts.performance_settings {
            extensions::apply_domain_performance_levels(&self.xr_instance, &self.session, cpu, gpu);
        }
    }

    /// Whether this session uses a single 2-layer `D2Array` swapchain (`array_size = 2`) suitable
    /// for single-pass `VK_KHR_multiview` rendering via [`Self::render_multiview_frame_with`].
    #[inline]
    pub const fn is_array_swapchain(&self) -> bool {
        self.swapchain.is_array()
    }

    /// Cached `XR_KHR_visibility_mask` hidden-area triangle mesh in tangent space for `eye`
    /// (`0` = left, `1` = right), if supported and non-empty.
    #[inline]
    pub fn hidden_area_mask(&self, eye: usize) -> Option<&VisibilityMaskMesh> {
        self.visibility_masks.get(eye)
    }

    /// Whether the runtime supports `XR_FB_space_warp` (Application SpaceWarp) and reported a
    /// valid recommended motion-vector swapchain extent.
    #[inline]
    pub const fn supports_space_warp(&self) -> bool {
        self.space_warp_extent.is_some()
    }

    /// Recommended (or active) `XR_FB_space_warp` motion-vector and depth swapchain extent
    /// `[width, height]` in pixels, if supported.
    #[inline]
    pub const fn space_warp_extent(&self) -> Option<[u32; 2]> {
        match &self.space_warp {
            Some(sw) => Some(sw.extent()),
            None => self.space_warp_extent,
        }
    }

    /// Sets or clears the per-eye Dynamic Resolution Scaling sub-extent `[width, height]` in
    /// pixels (`None` submits the full [`XrBackend::eye_extent`]).
    ///
    /// When `Some([w, h])`, the submitted `CompositionLayerProjectionView::sub_image.image_rect`
    /// is anchored at `(0, 0)` and clamped to even dimensions within `1..=eye_extent` (inspect the
    /// exact clamped extent via [`Self::active_sub_extent`]). Pair with
    /// [`relic_render::MultiviewTarget::with_viewport`] or
    /// [`relic_render::StereoTarget::with_viewport`] so rendered pixels match `image_rect`.
    /// Application SpaceWarp's dedicated quarter-resolution swapchain extent is unaffected.
    #[inline]
    pub fn set_sub_extent(&mut self, extent: Option<[u32; 2]>) {
        self.sub_extent = extent;
    }

    /// Active per-eye pixel extent `[width, height]` submitted in `SwapchainSubImage::image_rect`
    /// (even-aligned and clamped to `1..=self.eye_extent()`).
    #[inline]
    pub fn active_sub_extent(&self) -> [u32; 2] {
        sanitize_sub_extent(self.sub_extent, self.eye_extent())
    }

    /// Whether the stereo color swapchain was allocated with hardware Fixed Foveated Rendering
    /// (`XR_FB_foveation_vulkan` + `VK_EXT_fragment_density_map`).
    #[inline]
    pub const fn is_foveated(&self) -> bool {
        self.is_foveated
    }

    /// Active [`XrFoveationLevel`] applied to the stereo color swapchain (`XrFoveationLevel::Off`
    /// when foveation was not enabled or is unsupported).
    #[inline]
    pub const fn foveation_level(&self) -> XrFoveationLevel {
        self.active_foveation
    }

    /// Dynamically updates the active [`XrFoveationLevel`] on a foveated swapchain via
    /// `xrCreateFoveationProfileFB` + `xrUpdateSwapchainFB`.
    ///
    /// Returns `Ok(true)` if the new profile was applied, or `Ok(false)` when this session's
    /// swapchain is not foveated ([`Self::is_foveated`] is `false`).
    pub fn set_foveation_level(&mut self, level: XrFoveationLevel) -> Result<bool, XrError> {
        let applied = foveation::apply_foveation_level(
            &self.xr_instance,
            &self.session,
            &self.swapchain,
            self.is_foveated,
            level,
        )?;
        if applied {
            self.active_foveation = level;
        }
        Ok(applied)
    }

    /// Ends `frame` with zero composition layers (`xrEndFrame(..., &[])`) so the OpenXR runtime
    /// keeps its system loading transition active while the app finishes background loading,
    /// without stalling the frame loop or switching projection modes mid-session.
    ///
    /// When `!frame.should_render`, [`XrBackend::begin_frame`] already ended the frame, so this
    /// returns `Ok(())` without calling `xrEndFrame` a second time.
    pub fn end_empty_frame(&mut self, frame: &XrFrame) -> Result<(), XrError> {
        if !self.session_running {
            return Err(XrError::SessionNotRunning);
        }
        quad::flush_pending_standalone(&self.device, &self.queue, &mut self.quad_layers)?;
        if !frame.should_render {
            return Ok(());
        }
        let time = openxr::Time::from_nanos(frame.predicted_display_time_nanos);
        self.end_without_layers(time)
    }

    /// `xrEndFrame` with nothing to show.
    fn end_without_layers(&mut self, time: openxr::Time) -> Result<(), XrError> {
        with_queue(&self.queue, || {
            self.frame_stream.end(time, self.blend_mode, &[])
        })
        .map_err(runtime_err)
    }

    /// Acquires stereo color + `XR_FB_space_warp` motion-vector and depth swapchains, invokes
    /// `record`, submits GPU work, and presents projection layers with
    /// `XrCompositionLayerSpaceWarpInfoFB` chained for `app_space_delta_pose`.
    ///
    /// Returns `Err(XrError::UnsupportedExtension(_))` if SpaceWarp was not enabled in
    /// [`XrConfig::with_space_warp`] or is unsupported by the runtime.
    pub fn render_frame_with_space_warp(
        &mut self,
        frame: &XrFrame,
        app_space_delta_pose: XrPose,
        record: &mut dyn FnMut(
            &wgpu::Device,
            &wgpu::Queue,
            &mut wgpu::CommandEncoder,
            StereoTarget<'_>,
            SpaceWarpTarget<'_>,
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
            quad::flush_pending_standalone(&self.device, &self.queue, &mut self.quad_layers)?;
            self.end_without_layers(time)?;
            return Ok(());
        };
        let Some(sw) = self.space_warp.as_mut() else {
            return Err(XrError::UnsupportedExtension(String::from(
                "XR_FB_space_warp",
            )));
        };
        sw.render_eyes(
            &mut self.swapchain,
            &self.device,
            &self.queue,
            &self.attachments,
            &mut self.quad_layers,
            record,
        )?;
        let sw_infos = sw.layer_infos(app_space_delta_pose, frame.views.near, frame.views.far);
        let proj_views = space_warp::attach_space_warp(
            self.swapchain.projection_views(&raw_views, self.sub_extent),
            &sw_infos,
        );
        end_projection_frame(
            &self.queue,
            &mut self.frame_stream,
            &self.space,
            self.blend_mode,
            &mut self.layer_settings,
            &self.quad_layers,
            time,
            &proj_views,
        )
    }

    /// Single-pass `VK_KHR_multiview` variant of [`Self::render_frame_with_space_warp`], passing
    /// the 2-layer `D2Array` picture alongside [`SpaceWarpTarget`].
    pub fn render_multiview_frame_with_space_warp(
        &mut self,
        frame: &XrFrame,
        app_space_delta_pose: XrPose,
        record: &mut dyn FnMut(
            &wgpu::Device,
            &wgpu::Queue,
            &mut wgpu::CommandEncoder,
            MultiviewColor<'_>,
            SpaceWarpTarget<'_>,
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
            quad::flush_pending_standalone(&self.device, &self.queue, &mut self.quad_layers)?;
            self.end_without_layers(time)?;
            return Ok(());
        };
        let Some(sw) = self.space_warp.as_mut() else {
            return Err(XrError::UnsupportedExtension(String::from(
                "XR_FB_space_warp",
            )));
        };
        sw.render_multiview(
            &mut self.swapchain,
            &self.device,
            &self.queue,
            &mut self.quad_layers,
            record,
        )?;
        let sw_infos = sw.layer_infos(app_space_delta_pose, frame.views.near, frame.views.far);
        let proj_views = space_warp::attach_space_warp(
            self.swapchain.projection_views(&raw_views, self.sub_extent),
            &sw_infos,
        );
        end_projection_frame(
            &self.queue,
            &mut self.frame_stream,
            &self.space,
            self.blend_mode,
            &mut self.layer_settings,
            &self.quad_layers,
            time,
            &proj_views,
        )
    }

    /// Acquires the current 2-layer stereo array swapchain image (`D2Array`, layers `0..2`),
    /// invokes `record` for single-pass `VK_KHR_multiview` rendering, submits GPU work, and
    /// presents projection layers (`image_array_index` `0` and `1`) to the XR compositor.
    ///
    /// Returns `Err(XrError::Runtime(_))` if the runtime did not accept a 2-layer array swapchain
    /// (check [`Self::is_array_swapchain`]).
    pub fn render_multiview_frame_with(
        &mut self,
        frame: &XrFrame,
        record: &mut dyn FnMut(
            &wgpu::Device,
            &wgpu::Queue,
            &mut wgpu::CommandEncoder,
            MultiviewColor<'_>,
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
            quad::flush_pending_standalone(&self.device, &self.queue, &mut self.quad_layers)?;
            self.end_without_layers(time)?;
            return Ok(());
        };
        self.swapchain.render_multiview(
            &self.device,
            &self.queue,
            &mut self.quad_layers,
            record,
        )?;
        let proj_views = self.swapchain.projection_views(&raw_views, self.sub_extent);
        end_projection_frame(
            &self.queue,
            &mut self.frame_stream,
            &self.space,
            self.blend_mode,
            &mut self.layer_settings,
            &self.quad_layers,
            time,
            &proj_views,
        )
    }

    /// Allocates a 1-layer sRGB `RGBA8` OpenXR swapchain of `(width, height)` pixels for crisp
    /// compositor-sampled `XrCompositionLayerQuad` overlays (such as floating VR HUDs and settings
    /// menus).
    ///
    /// Newly created quad layers start hidden (`visible == false`) and are composited after the 3D
    /// stereo projection layer once pixels have been uploaded via [`Self::update_quad_layer_rgba`]
    /// and [`XrQuadLayer::visible`] is set via [`Self::set_quad_layer`].
    pub fn create_quad_layer(&mut self, width: u32, height: u32) -> Result<XrQuadLayerId, XrError> {
        let quad =
            quad::QuadSwapchain::create(&self.session, &self.device, &self.queue, width, height)?;
        let id = XrQuadLayerId(self.quad_layers.len() as u32);
        self.quad_layers.push(quad);
        Ok(id)
    }

    /// Uploads tight top-to-bottom sRGB `RGBA8` pixels (`width * height * 4` bytes) into `id`'s
    /// OpenXR quad swapchain.
    ///
    /// Only needs to be called when the overlay's pixel contents actually change; the OpenXR
    /// swapchain retains its last uploaded image across subsequent frames at zero GPU cost.
    pub fn update_quad_layer_rgba(
        &mut self,
        id: XrQuadLayerId,
        rgba: &[u8],
    ) -> Result<(), XrError> {
        let slot = self
            .quad_layers
            .get_mut(id.0 as usize)
            .ok_or_else(|| XrError::Runtime(format!("invalid XrQuadLayerId({})", id.0)))?;
        slot.write_rgba(rgba)
    }

    /// Updates `id`'s 3D reference-space [`XrQuadLayer`] placement (`pose`, `size_meters`,
    /// `visible`, and `unpremultiplied_alpha`) without re-uploading texture pixels.
    pub fn set_quad_layer(&mut self, id: XrQuadLayerId, layer: XrQuadLayer) -> Result<(), XrError> {
        let slot = self
            .quad_layers
            .get_mut(id.0 as usize)
            .ok_or_else(|| XrError::Runtime(format!("invalid XrQuadLayerId({})", id.0)))?;
        slot.state = layer;
        Ok(())
    }

    /// Shows or hides `id`'s quad composition layer without altering its pose or pixels.
    pub fn set_quad_layer_visible(
        &mut self,
        id: XrQuadLayerId,
        visible: bool,
    ) -> Result<(), XrError> {
        let slot = self
            .quad_layers
            .get_mut(id.0 as usize)
            .ok_or_else(|| XrError::Runtime(format!("invalid XrQuadLayerId({})", id.0)))?;
        slot.state.visible = visible;
        Ok(())
    }

    /// Returns the current [`XrQuadLayer`] descriptor and pixel `[width, height]` of `id`, if valid.
    #[inline]
    pub fn quad_layer(&self, id: XrQuadLayerId) -> Option<(XrQuadLayer, [u32; 2])> {
        let slot = self.quad_layers.get(id.0 as usize)?;
        Some((slot.state, slot.extent()))
    }

    /// Applies haptic vibration feedback to `hand`'s controller with an explicit LRA frequency in
    /// Hz (`frequency_hz <= 0.0` or non-finite uses `XR_FREQUENCY_UNSPECIFIED`).
    ///
    /// For Quest 3 Touch Plus linear resonant actuators, short high-frequency ticks (`~180 Hz`)
    /// feel crisp for hover/UI cues while lower-frequency pulses (`~80 Hz`) feel deeper for
    /// grab, dock, and snap feedback.
    pub fn trigger_haptic_hz(
        &mut self,
        hand: XrHand,
        amplitude: f32,
        duration_secs: f32,
        frequency_hz: f32,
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
        let freq = if frequency_hz.is_finite() && frequency_hz > 0.0 {
            frequency_hz
        } else {
            openxr::FREQUENCY_UNSPECIFIED
        };
        let event = openxr::HapticVibration::new()
            .amplitude(amp)
            .duration(openxr::Duration::from_nanos(nanos))
            .frequency(freq);
        self.actions
            .haptic
            .apply_feedback(&self.session, self.actions.hand_paths[hand.index()], &event)
            .map_err(runtime_err)
    }

    /// Stops any active haptic feedback on `hand`'s controller (`xrStopHapticFeedback`).
    pub fn stop_haptic(&mut self, hand: XrHand) -> Result<(), XrError> {
        if self.state != XrSessionState::Focused {
            return Ok(());
        }
        self.actions
            .haptic
            .stop_feedback(&self.session, self.actions.hand_paths[hand.index()])
            .map_err(runtime_err)
    }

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
        self.swapchain.eye_extent()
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
                        if self.active_exts.performance_settings {
                            extensions::apply_domain_performance_levels(
                                &self.xr_instance,
                                &self.session,
                                self.config.performance_level,
                                self.config.gpu_performance_level,
                            );
                        }
                        if self.active_exts.display_refresh_rate
                            && self.config.refresh_rate_hz.is_some()
                        {
                            self.current_refresh_rate_hz = extensions::configure_refresh_rate(
                                &self.session,
                                self.config.refresh_rate_hz,
                            );
                        }
                        if self.is_foveated
                            && let Err(err) = foveation::apply_foveation_level(
                                &self.xr_instance,
                                &self.session,
                                &self.swapchain,
                                self.is_foveated,
                                self.active_foveation,
                            )
                        {
                            eprintln!("relic-xr: apply_foveation_level on READY failed: {err}");
                        }
                    }
                    openxr::SessionState::SYNCHRONIZED => {
                        self.state = XrSessionState::Synchronized;
                    }
                    openxr::SessionState::VISIBLE => {
                        self.state = XrSessionState::Visible;
                    }
                    openxr::SessionState::FOCUSED => {
                        self.state = XrSessionState::Focused;
                        if self.active_exts.performance_settings {
                            extensions::apply_domain_performance_levels(
                                &self.xr_instance,
                                &self.session,
                                self.config.performance_level,
                                self.config.gpu_performance_level,
                            );
                        }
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
                openxr::Event::PerfSettingsEXT(ev) => {
                    self.last_perf_notification = Some((ev.domain(), ev.to_level()));
                    eprintln!(
                        "relic-xr: PerfSettingsEXT domain={:?} sub={:?} {:?} -> {:?}",
                        ev.domain(),
                        ev.sub_domain(),
                        ev.from_level(),
                        ev.to_level(),
                    );
                }
                openxr::Event::DisplayRefreshRateChangedFB(ev) => {
                    self.current_refresh_rate_hz = Some(ev.to_display_refresh_rate());
                    eprintln!(
                        "relic-xr: DisplayRefreshRateChangedFB {:.1} -> {:.1} Hz",
                        ev.from_display_refresh_rate(),
                        ev.to_display_refresh_rate(),
                    );
                }
                openxr::Event::VisibilityMaskChangedKHR(ev) => {
                    if self.active_exts.visibility_mask {
                        self.visibility_masks
                            .refresh_eye(&self.session, ev.view_index());
                    }
                }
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
        // Frees what the GPU has finished with. On Vulkan `rune-gpu` does so only here and when a
        // window's next image is acquired, and a headset has no window: without this every frame's
        // uploads stay in memory.
        self.device
            .poll(wgpu::PollType::Poll)
            .map_err(runtime_err)?;
        with_queue(&self.queue, || self.frame_stream.begin()).map_err(runtime_err)?;

        let idx = self.frame_index;
        self.frame_index = self.frame_index.saturating_add(1);
        let time = xr_state.predicted_display_time;

        if !xr_state.should_render {
            quad::flush_pending_standalone(&self.device, &self.queue, &mut self.quad_layers)?;
            self.last_located_views = None;
            self.end_without_layers(time)?;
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

        let (tracked, mut views) = self
            .session
            .locate_views(
                openxr::ViewConfigurationType::PRIMARY_STEREO,
                time,
                &self.space,
            )
            .map_err(runtime_err)?;
        if views.len() < 2 {
            self.end_without_layers(time)?;
            return Err(XrError::Runtime(String::from(
                "locate_views returned fewer than 2 stereo views",
            )));
        }
        let poses = poses::usable(tracked, [views[0].pose, views[1].pose], self.tracked_poses);
        for (view, pose) in views.iter_mut().zip(poses) {
            view.pose = pose;
        }
        self.tracked_poses = Some(poses);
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
            quad::flush_pending_standalone(&self.device, &self.queue, &mut self.quad_layers)?;
            self.end_without_layers(time)?;
            return Ok(());
        };

        self.swapchain.render_eyes(
            &self.device,
            &self.queue,
            &self.attachments,
            &mut self.quad_layers,
            record,
        )?;
        let proj_views = self.swapchain.projection_views(&raw_views, self.sub_extent);
        end_projection_frame(
            &self.queue,
            &mut self.frame_stream,
            &self.space,
            self.blend_mode,
            &mut self.layer_settings,
            &self.quad_layers,
            time,
            &proj_views,
        )
    }

    fn trigger_haptic(
        &mut self,
        hand: XrHand,
        amplitude: f32,
        duration_secs: f32,
    ) -> Result<(), XrError> {
        self.trigger_haptic_hz(
            hand,
            amplitude,
            duration_secs,
            openxr::FREQUENCY_UNSPECIFIED,
        )
    }
}
