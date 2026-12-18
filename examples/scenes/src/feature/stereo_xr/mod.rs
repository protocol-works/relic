//! Feature scene `stereo-xr`: interactive first-person VR Headset Simulator and third-person
//! stereoscopic off-axis XR camera showcase with 6-DoF simulated hand controllers, laser raycast
//! targeting, trigger/grab interaction, and single-pass shared-shadow stereo views.

mod stage;

use relic_core::glam::{Quat, Vec3};
use relic_core::{Camera, Ray, Scene, XrButtons, XrControllerState, XrHand, XrPose, XrStereoViews};
use relic_physics::{SpringCamera, SpringValue, SpringVec3};

use super::{
    AntiAliasing, Control, ControlInput, FeatureInfo, FeatureScene, FeatureStereo,
    FeatureStereoMode, Gesture, HostSetup, Readout,
};
use crate::perf::CameraPreset;
use stage::{
    BACKGROUND_HEX, HandVisualState, StageNodes, apply_target_feedback, build_stage,
    sync_hand_visuals,
};

const DEFAULT_IPD_MM: f32 = 64.0;
const MIN_IPD_MM: f32 = 0.0;
const MAX_IPD_MM: f32 = 100.0;
const DEFAULT_FOV_ASYMMETRY: f32 = 0.0;
const MIN_FOV_ASYMMETRY: f32 = -0.35;
const MAX_FOV_ASYMMETRY: f32 = 0.35;
const MIN_HEAD_YAW_DEG: f32 = -90.0;
const MAX_HEAD_YAW_DEG: f32 = 90.0;

const XR_NEAR: f32 = 0.06;
const XR_FAR: f32 = 90.0;
const VR_FOV_Y: f32 = 1.08;
const VR_HOME_POS: Vec3 = Vec3::new(0.0, 1.65, 2.95);
const VR_HOME_YAW: f32 = 0.0;
const VR_HOME_PITCH: f32 = -0.05;
const VR_MIN_PITCH: f32 = -1.15;
const VR_MAX_PITCH: f32 = 1.15;
const VR_STEP_METERS: f32 = 0.28;
const VR_BOUNDS_X: f32 = 3.2;
const VR_MIN_Z: f32 = -1.2;
const VR_MAX_Z: f32 = 4.4;

const HEAD_SPRING_STIFFNESS: f32 = 145.0;
const HEAD_SPRING_DAMPING: f32 = 24.0;
const TRIGGER_SPRING_STIFFNESS: f32 = 240.0;
const TRIGGER_SPRING_DAMPING: f32 = 28.0;
const ORBIT_SENSITIVITY: f32 = 0.0062;
const VR_LOOK_SENSITIVITY: f32 = 0.0048;
const DEFAULT_REACH_PLANE_DIST: f32 = 2.15;
const DEFAULT_BEAM_LEN: f32 = 3.2;
const BEAM_EMITTER_OFFSET: f32 = 0.045;
const REST_EPS: f32 = 1.0e-4;

const HEADSET_MODES: [&str; 2] = ["VR Simulator", "Orbit Camera"];
const VIEW_MODES: [&str; 4] = ["Side-by-Side", "Red-Cyan Anaglyph", "Left Eye", "Right Eye"];
const HAND_AIM_MODES: [&str; 3] = ["Right Hand", "Left Hand", "Mirror Both"];

/// Camera rig mode for [`StereoXr`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum HeadsetMode {
    /// First-person standing 6-DoF headset at eye height (`1.65 m` in `STAGE` space).
    #[default]
    VrSimulator,
    /// Third-person orbit camera inspecting the chamber and controllers from outside.
    OrbitCamera,
}

impl HeadsetMode {
    const ALL: [Self; 2] = [Self::VrSimulator, Self::OrbitCamera];

    const fn index(self) -> usize {
        match self {
            Self::VrSimulator => 0,
            Self::OrbitCamera => 1,
        }
    }
}

/// Which simulated 6-DoF hand controller follows the pointer hover ray.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
enum HandAimMode {
    #[default]
    RightHand,
    LeftHand,
    MirrorBoth,
}

impl HandAimMode {
    const ALL: [Self; 3] = [Self::RightHand, Self::LeftHand, Self::MirrorBoth];

    const fn index(self) -> usize {
        match self {
            Self::RightHand => 0,
            Self::LeftHand => 1,
            Self::MirrorBoth => 2,
        }
    }

    const fn drives_left(self) -> bool {
        matches!(self, Self::LeftHand | Self::MirrorBoth)
    }

    const fn drives_right(self) -> bool {
        matches!(self, Self::RightHand | Self::MirrorBoth)
    }
}

/// Explicit state machine for hand-controller raycast hover and grab interaction.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
enum HandInteraction {
    /// Neither hovering nor holding any target.
    #[default]
    Idle,
    /// Laser ray is currently intersecting target `target`.
    Hovering { target: usize },
    /// Trigger is holding and moving grabbable target `target` at `grab_distance` along the beam.
    Grabbing { target: usize, grab_distance: f32 },
}

#[derive(Clone, Copy, Debug)]
struct RayTargetHit {
    target: usize,
    distance: f32,
    point: Vec3,
    normal: Vec3,
}

impl FeatureStereoMode {
    const ALL: [Self; 4] = [
        Self::SideBySide,
        Self::RedCyanAnaglyph,
        Self::LeftEye,
        Self::RightEye,
    ];

    const fn index(self) -> usize {
        match self {
            Self::SideBySide => 0,
            Self::RedCyanAnaglyph => 1,
            Self::LeftEye => 2,
            Self::RightEye => 3,
        }
    }

    const fn label(self) -> &'static str {
        VIEW_MODES[self.index()]
    }

    fn eye_aspect(self, viewport_aspect: f32) -> f32 {
        let a = if viewport_aspect.is_finite() {
            viewport_aspect.max(1.0e-4)
        } else {
            1.0
        };
        match self {
            Self::SideBySide => (a * 0.5).max(1.0e-4),
            Self::RedCyanAnaglyph | Self::LeftEye | Self::RightEye => a,
        }
    }
}

/// Depth-layered stereoscopic XR calibration chamber with an interactive first-person VR Headset
/// Simulator, live 6-DoF simulated hand controllers, raycast targeting & grab interaction, a
/// midground 3-axis gyroscopic astrolabe, and receding architectural depth arches.
#[derive(Clone, Debug)]
pub struct StereoXr {
    scene: Scene,
    nodes: StageNodes,
    home: CameraPreset,
    rig: SpringCamera,
    headset_mode: HeadsetMode,
    head_pos: SpringVec3,
    head_yaw: SpringValue,
    head_pitch: SpringValue,
    mode: FeatureStereoMode,
    hand_aim: HandAimMode,
    pointer_aim: Option<Vec3>,
    interaction: HandInteraction,
    trigger_latched: bool,
    trigger_spring: SpringValue,
    trigger_pulse: f32,
    core_pulse: f32,
    left_controller: XrControllerState,
    right_controller: XrControllerState,
    last_primary_hit: Option<RayTargetHit>,
    ipd_mm: f32,
    fov_asymmetry: f32,
    animate: bool,
    time: f32,
    gyro_phase: f32,
}

impl Default for StereoXr {
    fn default() -> Self {
        Self::new()
    }
}

fn make_rig(preset: CameraPreset) -> SpringCamera {
    let mut rig = SpringCamera::new(preset.focus, preset.yaw, preset.pitch, preset.distance)
        .with_fov_y(preset.fov_y)
        .with_distance_limits(1.6, 18.0);
    rig.snap_to(preset.focus, preset.yaw, preset.pitch, preset.distance);
    rig
}

fn rig_settled(rig: &SpringCamera) -> bool {
    rig.yaw.is_settled(REST_EPS)
        && rig.pitch.is_settled(REST_EPS)
        && rig.distance.is_settled(REST_EPS)
        && rig.focus.is_settled(REST_EPS)
}

fn ray_sphere_hit(ray: &Ray, center: Vec3, radius: f32) -> Option<(f32, Vec3, Vec3)> {
    let dir = ray.dir.normalize_or_zero();
    if dir.length_squared() < 1.0e-6 {
        return None;
    }
    let oc = ray.origin - center;
    let b = oc.dot(dir);
    let c = oc.dot(oc) - radius * radius;
    let disc = b * b - c;
    if disc < 0.0 {
        return None;
    }
    let sqrt_d = disc.sqrt();
    let mut t = -b - sqrt_d;
    if t < 0.05 {
        t = -b + sqrt_d;
    }
    if t < 0.05 {
        return None;
    }
    let point = ray.origin + dir * t;
    let normal = (point - center).normalize_or_zero();
    Some((
        t,
        point,
        if normal.length_squared() > 0.5 {
            normal
        } else {
            -dir
        },
    ))
}

fn clamp_head_pos(pos: Vec3) -> Vec3 {
    Vec3::new(
        pos.x.clamp(-VR_BOUNDS_X, VR_BOUNDS_X),
        VR_HOME_POS.y,
        pos.z.clamp(VR_MIN_Z, VR_MAX_Z),
    )
}

impl StereoXr {
    /// Registry description of this scene.
    pub const INFO: FeatureInfo = FeatureInfo {
        id: "stereo-xr",
        title: "Stereo & XR",
        summary: "Interactive first-person VR Headset Simulator and off-axis OpenXR stereo \
                  rendering with single-pass shared shadows. Drag to look, WASD/arrows to move, \
                  hover to aim simulated 6-DoF hand lasers, and click or press Space to grab orbs \
                  and crystals.",
        background_hex: BACKGROUND_HEX,
        home: CameraPreset {
            focus: Vec3::new(0.0, 1.42, 0.0),
            yaw: 0.14,
            pitch: 0.14,
            distance: 5.6,
            fov_y: 0.72,
        },
    };

    /// Builds the stereoscopic XR calibration stage in its default `VR Simulator` (`64 mm`
    /// Side-by-Side) state.
    pub fn new() -> Self {
        let (scene, nodes) = build_stage();
        let home = Self::INFO.home;
        let head_pos = SpringVec3::new(VR_HOME_POS, HEAD_SPRING_STIFFNESS, HEAD_SPRING_DAMPING);
        let head_yaw = SpringValue::new(VR_HOME_YAW, HEAD_SPRING_STIFFNESS, HEAD_SPRING_DAMPING);
        let head_pitch =
            SpringValue::new(VR_HOME_PITCH, HEAD_SPRING_STIFFNESS, HEAD_SPRING_DAMPING);
        let trigger_spring =
            SpringValue::new(0.0, TRIGGER_SPRING_STIFFNESS, TRIGGER_SPRING_DAMPING);
        let mut this = Self {
            scene,
            nodes,
            home,
            rig: make_rig(home),
            headset_mode: HeadsetMode::VrSimulator,
            head_pos,
            head_yaw,
            head_pitch,
            mode: FeatureStereoMode::SideBySide,
            hand_aim: HandAimMode::RightHand,
            pointer_aim: None,
            interaction: HandInteraction::Idle,
            trigger_latched: false,
            trigger_spring,
            trigger_pulse: 0.0,
            core_pulse: 0.0,
            left_controller: XrControllerState::new(XrHand::Left),
            right_controller: XrControllerState::new(XrHand::Right),
            last_primary_hit: None,
            ipd_mm: DEFAULT_IPD_MM,
            fov_asymmetry: DEFAULT_FOV_ASYMMETRY,
            animate: true,
            time: 0.0,
            gyro_phase: 0.0,
        };
        this.sync_scene();
        this
    }

    /// Active headset simulation mode (`VR Simulator` vs `Orbit Camera`).
    pub const fn headset_mode(&self) -> HeadsetMode {
        self.headset_mode
    }

    /// Current simulated left-hand [`XrControllerState`].
    pub const fn left_controller(&self) -> XrControllerState {
        self.left_controller
    }

    /// Current simulated right-hand [`XrControllerState`].
    pub const fn right_controller(&self) -> XrControllerState {
        self.right_controller
    }

    /// Current 6-DoF head [`XrPose`] in `STAGE` world space.
    pub fn head_pose(&self) -> XrPose {
        match self.headset_mode {
            HeadsetMode::VrSimulator => {
                let orientation = Quat::from_rotation_y(self.head_yaw.value)
                    * Quat::from_rotation_x(self.head_pitch.value);
                XrPose::new(self.head_pos.value, orientation)
            }
            HeadsetMode::OrbitCamera => {
                let center_cam = self.rig.camera(16.0 / 9.0);
                XrPose::look_at(center_cam.eye, center_cam.target, Vec3::Y)
            }
        }
    }

    /// Computes the current 6-DoF headset [`XrPose`] and asymmetric off-axis [`XrStereoViews`]
    /// converged on the focal target plane (plus user `fov_asymmetry`) for `aspect`.
    pub fn stereo_views(&self, aspect: f32) -> XrStereoViews {
        let eye_aspect = self.mode.eye_aspect(aspect);
        let ipd_m = self.ipd_mm * 0.001;
        let (head_pose, fov_y, focus_dist) = match self.headset_mode {
            HeadsetMode::VrSimulator => {
                let pose = self.head_pose();
                let focal = self.last_primary_hit.map_or(2.35, |hit| {
                    (hit.point - pose.position).length().clamp(0.85, 6.0)
                });
                (pose, VR_FOV_Y, focal)
            }
            HeadsetMode::OrbitCamera => {
                let center_cam = self.rig.camera(eye_aspect);
                let pose = XrPose::look_at(center_cam.eye, center_cam.target, Vec3::Y);
                let dist = (center_cam.eye - center_cam.target).length().max(0.25);
                (pose, self.rig.fov_y, dist)
            }
        };
        let half_tan_x = ((fov_y * 0.5).tan() * eye_aspect).max(1.0e-4);
        let convergence_asymmetry = -(ipd_m * 0.5) / (focus_dist * half_tan_x);
        XrStereoViews::from_head_pose_asymmetric(
            head_pose,
            ipd_m,
            fov_y,
            eye_aspect,
            convergence_asymmetry + self.fov_asymmetry,
        )
        .with_clip_planes(XR_NEAR, XR_FAR)
    }

    fn raycast_targets(&self, ray: &Ray, skip: Option<usize>) -> Option<RayTargetHit> {
        let mut best: Option<RayTargetHit> = None;
        for (idx, target) in self.nodes.targets.iter().enumerate() {
            if skip == Some(idx) {
                continue;
            }
            if let Some((distance, point, normal)) =
                ray_sphere_hit(ray, target.position, target.radius)
            {
                if best.is_none_or(|b| distance < b.distance) {
                    best = Some(RayTargetHit {
                        target: idx,
                        distance,
                        point,
                        normal,
                    });
                }
            }
        }
        best
    }

    fn project_pointer_ray(&self, ray: &Ray) -> Vec3 {
        let dir = ray.dir.normalize_or_zero();
        if dir.length_squared() < 1.0e-6 {
            return Vec3::new(0.0, 1.55, 1.0);
        }
        // If already grabbing, keep projecting onto the grab sphere/plane so dragging feels direct.
        if let HandInteraction::Grabbing { grab_distance, .. } = self.interaction {
            let dist = (grab_distance + 0.35).clamp(0.85, 5.5);
            return ray.origin + dir * dist;
        }
        if let Some(hit) = self.raycast_targets(ray, None) {
            return hit.point;
        }
        let head = self.head_pose();
        let plane_normal = head.forward();
        let plane_center = head.position + plane_normal * DEFAULT_REACH_PLANE_DIST;
        let denom = dir.dot(plane_normal);
        if denom.abs() > 1.0e-4 {
            let t = (plane_center - ray.origin).dot(plane_normal) / denom;
            if t.is_finite() && t > 0.65 && t < 7.5 {
                return ray.origin + dir * t;
            }
        }
        ray.origin + dir * DEFAULT_REACH_PLANE_DIST
    }

    fn compute_hand_anchor(&self, hand: XrHand) -> Vec3 {
        let side = match hand {
            XrHand::Left => -1.0_f32,
            XrHand::Right => 1.0_f32,
        };
        let bob_phase = if hand == XrHand::Left { 0.0 } else { 1.2 };
        let bob = if self.animate {
            (self.time * 1.5 + bob_phase).sin() * 0.022
        } else {
            0.0
        };
        match self.headset_mode {
            HeadsetMode::VrSimulator => {
                // Anchor controllers comfortably in front of the user's chest in head yaw frame,
                // following half of head pitch so hands remain naturally in view while looking up/down.
                let yaw_rot = Quat::from_rotation_y(self.head_yaw.value);
                let pitch_follow = Quat::from_rotation_x(self.head_pitch.value * 0.45);
                let frame = yaw_rot * pitch_follow;
                let local_offset = Vec3::new(side * 0.21, -0.23 + bob, -0.54);
                self.head_pos.value + frame * local_offset
            }
            HeadsetMode::OrbitCamera => Vec3::new(side * 0.56, 1.06 + bob * 1.4, 2.25),
        }
    }

    fn default_aim_point(&self, hand: XrHand) -> Vec3 {
        let bob = if self.animate {
            let phase = if hand == XrHand::Left { 0.0 } else { 1.2 };
            (self.time * 1.5 + phase).sin() * 0.04
        } else {
            0.0
        };
        match (self.headset_mode, hand) {
            // Aim at the floating Cyan & Amber calibration crystals by default for immediate reticle feedback.
            (HeadsetMode::VrSimulator, XrHand::Left) => {
                self.nodes
                    .targets
                    .get(2)
                    .map_or(Vec3::new(-0.60, 1.54, 1.18), |t| t.position)
                    + Vec3::new(0.0, bob * 0.5, 0.0)
            }
            (HeadsetMode::VrSimulator, XrHand::Right) => {
                self.nodes
                    .targets
                    .get(3)
                    .map_or(Vec3::new(0.60, 1.54, 1.18), |t| t.position)
                    + Vec3::new(0.0, bob * 0.5, 0.0)
            }
            (HeadsetMode::OrbitCamera, XrHand::Left) => Vec3::new(-0.26, 1.42 + bob, 0.85),
            (HeadsetMode::OrbitCamera, XrHand::Right) => Vec3::new(0.26, 1.42 + bob, 0.85),
        }
    }

    fn active_trigger_value(&self, hand: XrHand) -> f32 {
        let driven = match hand {
            XrHand::Left => self.hand_aim.drives_left(),
            XrHand::Right => self.hand_aim.drives_right(),
        };
        if !driven {
            return 0.0;
        }
        self.trigger_spring
            .value
            .max(self.trigger_pulse)
            .clamp(0.0, 1.0)
    }

    fn trigger_interaction(&mut self) {
        if let HandInteraction::Grabbing { target, .. } = self.interaction {
            self.interaction = HandInteraction::Hovering { target };
            self.trigger_latched = false;
            self.trigger_spring.target = 0.0;
            self.sync_scene();
            return;
        }
        if let Some(hit) = self.last_primary_hit {
            if let Some(target) = self.nodes.targets.get(hit.target) {
                if target.grabbable {
                    let center_dist = (hit.distance + target.radius).clamp(0.65, 4.5);
                    self.interaction = HandInteraction::Grabbing {
                        target: hit.target,
                        grab_distance: center_dist,
                    };
                    self.trigger_latched = true;
                    self.trigger_spring.target = 1.0;
                    self.sync_scene();
                    return;
                }
                // Non-grabbable Astrolabe Core: tactile energy pulse + spin boost.
                self.core_pulse = 1.0;
                self.trigger_pulse = 1.0;
                self.sync_scene();
                return;
            }
        }
        // Empty space click: visible trigger pull + laser flash.
        self.trigger_pulse = 1.0;
        self.sync_scene();
    }

    fn move_head_local(&mut self, right_delta: f32, forward_delta: f32) {
        let yaw_rot = Quat::from_rotation_y(self.head_yaw.target);
        let right = yaw_rot * Vec3::X;
        let forward = yaw_rot * Vec3::NEG_Z;
        let next = self.head_pos.target + right * right_delta + forward * forward_delta;
        self.head_pos.target = clamp_head_pos(next);
    }

    fn reset_head_and_targets(&mut self) {
        self.head_pos.target = VR_HOME_POS;
        self.head_yaw.target = VR_HOME_YAW;
        self.head_pitch.target = VR_HOME_PITCH;
        self.rig.fly_to(
            self.home.focus,
            self.home.yaw,
            self.home.pitch,
            self.home.distance,
        );
        self.pointer_aim = None;
        self.interaction = HandInteraction::Idle;
        self.trigger_latched = false;
        self.trigger_spring.target = 0.0;
        self.trigger_pulse = 0.0;
        self.core_pulse = 0.0;
        for target in &mut self.nodes.targets {
            target.position = target.home_pos;
        }
        self.sync_scene();
    }

    fn sync_scene(&mut self) {
        let p = self.gyro_phase;
        let outer_q = Quat::from_rotation_y(0.35 + p * 0.55) * Quat::from_rotation_z(0.22);
        let mid_q = Quat::from_rotation_x(0.65 + p * 0.82) * Quat::from_rotation_y(-p * 0.42);
        let inner_q =
            Quat::from_rotation_z(0.4 + p * 1.15) * Quat::from_rotation_x(-0.5 + p * 0.65);
        let sat_q = Quat::from_rotation_y(-p * 0.72) * Quat::from_rotation_z(0.18);

        for (node, rot) in [
            (self.nodes.outer_ring, outer_q),
            (self.nodes.mid_ring, mid_q),
            (self.nodes.inner_ring, inner_q),
            (self.nodes.orbit_satellites, sat_q),
        ] {
            if let Some(tf) = self.scene.transform_mut(node) {
                tf.rotation = rot;
            }
        }

        // Compute 6-DoF poses for both simulated hand controllers.
        let left_anchor = self.compute_hand_anchor(XrHand::Left);
        let right_anchor = self.compute_hand_anchor(XrHand::Right);
        let left_target_pt = if self.hand_aim.drives_left() {
            self.pointer_aim
                .unwrap_or_else(|| self.default_aim_point(XrHand::Left))
        } else {
            self.default_aim_point(XrHand::Left)
        };
        let right_target_pt = if self.hand_aim.drives_right() {
            self.pointer_aim
                .unwrap_or_else(|| self.default_aim_point(XrHand::Right))
        } else {
            self.default_aim_point(XrHand::Right)
        };

        let left_pose = XrPose::look_at(left_anchor, left_target_pt, Vec3::Y);
        let right_pose = XrPose::look_at(right_anchor, right_target_pt, Vec3::Y);

        // If grabbing a target, move it smoothly along the primary hand's aim ray!
        if let HandInteraction::Grabbing {
            target,
            grab_distance,
        } = self.interaction
        {
            let driver_pose = match self.hand_aim {
                HandAimMode::LeftHand => left_pose,
                HandAimMode::RightHand | HandAimMode::MirrorBoth => right_pose,
            };
            let ray = driver_pose.ray();
            let desired = ray.origin + ray.dir * grab_distance;
            if let Some(obj) = self.nodes.targets.get_mut(target) {
                obj.position = Vec3::new(
                    desired.x.clamp(-2.8, 2.8),
                    desired.y.clamp(0.35, 3.0),
                    desired.z.clamp(-2.2, 3.6),
                );
            }
        }

        // Raycast both controllers' 3D aim rays against chamber targets.
        let left_ray = left_pose.ray();
        let right_ray = right_pose.ray();
        let left_hit = self.raycast_targets(&left_ray, None);
        let right_hit = self.raycast_targets(&right_ray, None);

        let primary_hit = match self.hand_aim {
            HandAimMode::RightHand => right_hit,
            HandAimMode::LeftHand => left_hit,
            HandAimMode::MirrorBoth => right_hit.or(left_hit),
        };
        self.last_primary_hit = primary_hit;

        if !matches!(self.interaction, HandInteraction::Grabbing { .. }) {
            self.interaction = match primary_hit {
                Some(hit) => HandInteraction::Hovering { target: hit.target },
                None => HandInteraction::Idle,
            };
        }

        let left_trigger = self.active_trigger_value(XrHand::Left);
        let right_trigger = self.active_trigger_value(XrHand::Right);
        let is_grabbing = matches!(self.interaction, HandInteraction::Grabbing { .. });

        let make_buttons = |trigger: f32, grabbing: bool| {
            let mut b = XrButtons::NONE;
            if trigger > 0.1 {
                b |= XrButtons::TRIGGER_TOUCH;
            }
            if trigger > 0.65 {
                b |= XrButtons::TRIGGER_CLICK;
            }
            if grabbing {
                b |= XrButtons::SQUEEZE_CLICK;
            }
            b
        };

        self.left_controller = XrControllerState::new(XrHand::Left)
            .with_aim_pose(Some(left_pose))
            .with_grip_pose(Some(left_pose))
            .with_trigger(left_trigger)
            .with_squeeze(if is_grabbing && self.hand_aim.drives_left() {
                1.0
            } else {
                0.0
            })
            .with_buttons(make_buttons(
                left_trigger,
                is_grabbing && self.hand_aim.drives_left(),
            ));
        self.right_controller = XrControllerState::new(XrHand::Right)
            .with_aim_pose(Some(right_pose))
            .with_grip_pose(Some(right_pose))
            .with_trigger(right_trigger)
            .with_squeeze(if is_grabbing && self.hand_aim.drives_right() {
                1.0
            } else {
                0.0
            })
            .with_buttons(make_buttons(
                right_trigger,
                is_grabbing && self.hand_aim.drives_right(),
            ));

        // Update both hand controller meshes, articulated triggers, dynamic laser beams, and reticles.
        for (nodes, pose, ray, hit, fallback_pt, trigger, spin_sign) in [
            (
                self.nodes.left_hand,
                left_pose,
                left_ray,
                left_hit,
                left_target_pt,
                left_trigger,
                1.0_f32,
            ),
            (
                self.nodes.right_hand,
                right_pose,
                right_ray,
                right_hit,
                right_target_pt,
                right_trigger,
                -1.0_f32,
            ),
        ] {
            let (beam_len, reticle_pos, reticle_rot, has_hit) = if let Some(h) = hit {
                let surface_pt = h.point + h.normal * 0.012;
                let facing =
                    XrPose::look_at(surface_pt, surface_pt - h.normal, Vec3::Y).orientation;
                let spin = Quat::from_rotation_z(spin_sign * self.time * 1.4);
                (
                    (h.distance - BEAM_EMITTER_OFFSET).max(0.08),
                    surface_pt,
                    facing * spin,
                    true,
                )
            } else {
                let dist = (fallback_pt - ray.origin)
                    .length()
                    .clamp(0.5, DEFAULT_BEAM_LEN);
                let pt = ray.origin + ray.dir * dist;
                let facing = XrPose::look_at(pt, ray.origin, Vec3::Y).orientation;
                let spin = Quat::from_rotation_z(spin_sign * self.time * 0.9);
                (
                    (dist - BEAM_EMITTER_OFFSET).max(0.08),
                    pt,
                    facing * spin,
                    false,
                )
            };
            sync_hand_visuals(
                &mut self.scene,
                &nodes,
                HandVisualState {
                    pose_pos: pose.position,
                    pose_rot: pose.orientation,
                    trigger,
                    beam_len,
                    reticle_pos,
                    reticle_rot,
                    has_hit,
                },
            );
        }

        // Update interactive target transforms, hover highlights, and core energy pulse.
        let grabbed_idx = match self.interaction {
            HandInteraction::Grabbing { target, .. } => Some(target),
            _ => None,
        };
        for (idx, target) in self.nodes.targets.iter().enumerate() {
            let hovered = left_hit.is_some_and(|h| h.target == idx)
                || right_hit.is_some_and(|h| h.target == idx);
            let grabbed = grabbed_idx == Some(idx);
            let pulse = if !target.grabbable {
                self.core_pulse
            } else {
                0.0
            };
            apply_target_feedback(&mut self.scene, target, hovered, grabbed, pulse, self.time);
        }
    }

    fn head_settled(&self) -> bool {
        self.head_pos.is_settled(REST_EPS)
            && self.head_yaw.is_settled(REST_EPS)
            && self.head_pitch.is_settled(REST_EPS)
    }
}

impl FeatureScene for StereoXr {
    fn scene(&self) -> &Scene {
        &self.scene
    }

    fn configure(&mut self, _host: &HostSetup<'_>) {
        // Keep the stage centered in each eye's frustum so Side-by-Side halves and full-viewport
        // Dubois anaglyph remain symmetrically balanced around the central focal plane.
        self.home = Self::INFO.home;
        self.rig = make_rig(self.home);
    }

    fn step(&mut self, dt: f32) {
        if !(dt.is_finite() && dt > 0.0) {
            return;
        }
        let mut dirty = false;
        if !rig_settled(&self.rig) {
            self.rig.step(dt);
            dirty = true;
        }
        if !self.head_settled() {
            self.head_pos.step(dt);
            self.head_yaw.step(dt);
            self.head_pitch.step(dt);
            dirty = true;
        }
        if !self.trigger_spring.is_settled(REST_EPS) {
            self.trigger_spring.step(dt);
            dirty = true;
        }
        if self.trigger_pulse > REST_EPS {
            self.trigger_pulse = (self.trigger_pulse - dt * 3.8).max(0.0);
            dirty = true;
        } else {
            self.trigger_pulse = 0.0;
        }
        if self.core_pulse > REST_EPS {
            self.core_pulse = (self.core_pulse - dt * 1.25).max(0.0);
            self.gyro_phase += dt * (2.6 * self.core_pulse);
            dirty = true;
        } else {
            self.core_pulse = 0.0;
        }
        if self.animate {
            self.time += dt;
            self.gyro_phase += dt;
            dirty = true;
        }
        if dirty {
            self.sync_scene();
        }
    }

    fn is_animating(&self) -> bool {
        self.animate
            || !rig_settled(&self.rig)
            || !self.head_settled()
            || !self.trigger_spring.is_settled(REST_EPS)
            || self.trigger_pulse > REST_EPS
            || self.core_pulse > REST_EPS
    }

    fn camera(&self, aspect: f32) -> Option<Camera> {
        let views = self.stereo_views(aspect);
        Some(match self.mode {
            FeatureStereoMode::LeftEye => views.left_camera(),
            FeatureStereoMode::RightEye => views.right_camera(),
            FeatureStereoMode::SideBySide | FeatureStereoMode::RedCyanAnaglyph => {
                views.center_camera()
            }
        })
    }

    fn stereo(&self, aspect: f32) -> Option<FeatureStereo> {
        Some(FeatureStereo {
            views: self.stereo_views(aspect),
            mode: self.mode,
        })
    }

    fn anti_aliasing(&self) -> Option<AntiAliasing> {
        Some(AntiAliasing::Fxaa)
    }

    fn gesture(&mut self, gesture: Gesture) -> bool {
        match self.headset_mode {
            HeadsetMode::VrSimulator => match gesture {
                Gesture::Orbit { dx, dy } => {
                    self.head_yaw.target -= dx * VR_LOOK_SENSITIVITY;
                    self.head_pitch.target = (self.head_pitch.target - dy * VR_LOOK_SENSITIVITY)
                        .clamp(VR_MIN_PITCH, VR_MAX_PITCH);
                    true
                }
                Gesture::Pan {
                    dx,
                    dy,
                    viewport_height,
                } => {
                    let scale = 2.4 / viewport_height.max(1.0);
                    self.move_head_local(-dx * scale, dy * scale);
                    true
                }
                Gesture::Zoom { factor } => {
                    let step = (1.0 - factor).clamp(-0.5, 0.5) * 1.4;
                    self.move_head_local(0.0, step);
                    true
                }
                Gesture::Home => {
                    self.head_pos.target = VR_HOME_POS;
                    self.head_yaw.target = VR_HOME_YAW;
                    self.head_pitch.target = VR_HOME_PITCH;
                    false
                }
            },
            HeadsetMode::OrbitCamera => match gesture {
                Gesture::Orbit { dx, dy } => {
                    self.rig
                        .orbit_by(-dx * ORBIT_SENSITIVITY, dy * ORBIT_SENSITIVITY);
                    true
                }
                Gesture::Pan {
                    dx,
                    dy,
                    viewport_height,
                } => {
                    self.rig.pan_pixels(dx, dy, viewport_height.max(1.0));
                    true
                }
                Gesture::Zoom { factor } => {
                    self.rig.zoom_by(factor);
                    true
                }
                Gesture::Home => {
                    self.rig.fly_to(
                        self.home.focus,
                        self.home.yaw,
                        self.home.pitch,
                        self.home.distance,
                    );
                    false
                }
            },
        }
    }

    fn hover(&mut self, ray: Option<&Ray>) -> bool {
        let Some(ray) = ray else {
            return false;
        };
        let target_pt = self.project_pointer_ray(ray);
        self.pointer_aim = Some(target_pt);
        self.sync_scene();
        true
    }

    fn click(&mut self, ray: &Ray) -> bool {
        self.pointer_aim = Some(self.project_pointer_ray(ray));
        self.sync_scene();
        self.trigger_interaction();
        true
    }

    fn key(&mut self, key: &str) -> bool {
        match key {
            "w" | "ArrowUp" if self.headset_mode == HeadsetMode::VrSimulator => {
                self.move_head_local(0.0, VR_STEP_METERS);
                true
            }
            "s" | "ArrowDown" if self.headset_mode == HeadsetMode::VrSimulator => {
                self.move_head_local(0.0, -VR_STEP_METERS);
                true
            }
            "a" | "ArrowLeft" if self.headset_mode == HeadsetMode::VrSimulator => {
                self.move_head_local(-VR_STEP_METERS, 0.0);
                true
            }
            "d" | "ArrowRight" if self.headset_mode == HeadsetMode::VrSimulator => {
                self.move_head_local(VR_STEP_METERS, 0.0);
                true
            }
            " " => {
                self.trigger_interaction();
                true
            }
            _ => false,
        }
    }

    fn controls(&self) -> Vec<Control> {
        let yaw_deg = self
            .head_yaw
            .target
            .to_degrees()
            .clamp(MIN_HEAD_YAW_DEG, MAX_HEAD_YAW_DEG);
        vec![
            Control::choice(
                "headset-mode",
                "Headset mode",
                &HEADSET_MODES,
                self.headset_mode.index(),
            )
            .with_hint("VR Simulator: drag to look, WASD/arrows to move"),
            Control::choice("view-mode", "View mode", &VIEW_MODES, self.mode.index())
                .with_hint("Stereo composite or individual off-axis eye"),
            Control::choice(
                "hand-aim",
                "Hand aim",
                &HAND_AIM_MODES,
                self.hand_aim.index(),
            )
            .with_hint("Move pointer to aim 6-DoF laser; click or Space to grab"),
            Control::toggle("trigger-pull", "Pull trigger / grab", self.trigger_latched)
                .with_hint("Latch simulated XrControllerState::trigger on the active hand"),
            Control::slider("ipd-mm", "IPD (mm)", self.ipd_mm, MIN_IPD_MM, MAX_IPD_MM),
            Control::slider(
                "fov-asymmetry",
                "FOV asymmetry",
                self.fov_asymmetry,
                MIN_FOV_ASYMMETRY,
                MAX_FOV_ASYMMETRY,
            ),
            Control::slider(
                "head-yaw",
                "Head yaw (°)",
                yaw_deg,
                MIN_HEAD_YAW_DEG,
                MAX_HEAD_YAW_DEG,
            ),
            Control::toggle("animate", "Animate gyroscope & hands", self.animate)
                .with_hint("Rotate astrolabe rings and idle hand sway"),
            Control::action("reset-targets", "Reset headset & targets"),
        ]
    }

    fn apply(&mut self, control: &str, input: ControlInput<'_>) {
        match (control, input) {
            ("headset-mode", ControlInput::Choice(index)) => {
                if let Some(&mode) = HeadsetMode::ALL.get(index) {
                    self.headset_mode = mode;
                    self.sync_scene();
                }
            }
            ("view-mode", ControlInput::Choice(index)) => {
                if let Some(&mode) = FeatureStereoMode::ALL.get(index) {
                    self.mode = mode;
                }
            }
            ("hand-aim", ControlInput::Choice(index)) => {
                if let Some(&aim) = HandAimMode::ALL.get(index) {
                    self.hand_aim = aim;
                    self.sync_scene();
                }
            }
            ("trigger-pull", ControlInput::Toggle(on)) => {
                self.trigger_latched = on;
                if on {
                    if let Some(hit) = self.last_primary_hit {
                        if let Some(target) = self.nodes.targets.get(hit.target) {
                            if target.grabbable {
                                let center_dist = (hit.distance + target.radius).clamp(0.65, 4.5);
                                self.interaction = HandInteraction::Grabbing {
                                    target: hit.target,
                                    grab_distance: center_dist,
                                };
                            } else {
                                self.core_pulse = 1.0;
                            }
                        }
                    }
                    self.trigger_spring.target = 1.0;
                } else {
                    if let HandInteraction::Grabbing { target, .. } = self.interaction {
                        self.interaction = HandInteraction::Hovering { target };
                    }
                    self.trigger_spring.target = 0.0;
                }
                self.sync_scene();
            }
            ("ipd-mm", ControlInput::Slider(v)) if v.is_finite() => {
                self.ipd_mm = v.clamp(MIN_IPD_MM, MAX_IPD_MM);
            }
            ("fov-asymmetry", ControlInput::Slider(v)) if v.is_finite() => {
                self.fov_asymmetry = v.clamp(MIN_FOV_ASYMMETRY, MAX_FOV_ASYMMETRY);
            }
            ("head-yaw", ControlInput::Slider(v)) if v.is_finite() => {
                self.head_yaw.target = v.clamp(MIN_HEAD_YAW_DEG, MAX_HEAD_YAW_DEG).to_radians();
                self.head_yaw.value = self.head_yaw.target;
                self.head_yaw.velocity = 0.0;
                self.sync_scene();
            }
            ("animate", ControlInput::Toggle(on)) => {
                self.animate = on;
            }
            ("reset-targets", ControlInput::Action) => {
                self.reset_head_and_targets();
            }
            _ => {}
        }
    }

    fn readouts(&self) -> Vec<Readout> {
        let views = self.stereo_views(16.0 / 9.0);
        let left_fov = views.left.fov;
        let right_fov = views.right.fov;
        let head = self.head_pose();
        let headset_text = match self.headset_mode {
            HeadsetMode::VrSimulator => format!(
                "VR ({:.2}, {:.2}, {:.2})m",
                head.position.x, head.position.y, head.position.z
            ),
            HeadsetMode::OrbitCamera => String::from("Orbit Camera"),
        };
        let ray_text = match self.interaction {
            HandInteraction::Grabbing { target, .. } => {
                let name = self.nodes.targets.get(target).map_or("Target", |t| t.label);
                format!("Grabbing {name}")
            }
            _ => match self.last_primary_hit {
                Some(hit) => {
                    let name = self
                        .nodes
                        .targets
                        .get(hit.target)
                        .map_or("Target", |t| t.label);
                    format!("{name} ({:.2} m)", hit.distance)
                }
                None => String::from("No target hit"),
            },
        };
        let r_tag = if self
            .right_controller
            .buttons
            .contains(XrButtons::TRIGGER_CLICK)
        {
            " [CLICK]"
        } else {
            ""
        };
        let l_tag = if self
            .left_controller
            .buttons
            .contains(XrButtons::TRIGGER_CLICK)
        {
            " [CLICK]"
        } else {
            ""
        };
        vec![
            Readout::new("Headset", headset_text),
            Readout::new(
                "Stereo",
                format!("{:.1} mm · {}", self.ipd_mm, self.mode.label()),
            ),
            Readout::new(
                "Eye FOV",
                format!(
                    "L {:.0}°..+{:.0}° · R {:.0}°..+{:.0}°",
                    left_fov.angle_left.to_degrees(),
                    left_fov.angle_right.to_degrees(),
                    right_fov.angle_left.to_degrees(),
                    right_fov.angle_right.to_degrees(),
                ),
            ),
            Readout::new("Hand Ray", ray_text),
            Readout::new(
                "Trigger",
                format!(
                    "R {:.2}{r_tag} · L {:.2}{l_tag}",
                    self.right_controller.trigger, self.left_controller.trigger
                ),
            ),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ipd_asymmetry_and_view_modes_produce_distinct_off_axis_eye_cameras() {
        let mut scene = StereoXr::new();
        let sbs = scene.stereo(16.0 / 9.0).expect("stereo config");
        assert_eq!(sbs.mode, FeatureStereoMode::SideBySide);
        assert!((sbs.views.ipd_meters() - 0.064).abs() < 1.0e-5);

        // Off-axis zero-parallax convergence makes both eyes asymmetric even at fov_asymmetry = 0;
        // positive temporal fov_asymmetry widens outer temporal frustum angles on each eye.
        assert!((sbs.views.left.fov.angle_left + sbs.views.left.fov.angle_right).abs() > 1.0e-4);
        scene.apply("fov-asymmetry", ControlInput::Slider(0.18));
        let canted = scene.stereo(16.0 / 9.0).expect("canted stereo config");
        assert!(canted.views.left.fov.angle_left.abs() > canted.views.left.fov.angle_right.abs());
        assert!(canted.views.right.fov.angle_right.abs() > canted.views.right.fov.angle_left.abs());

        // Switching to LeftEye vs RightEye exposes asymmetric off-axis cameras separated by IPD.
        scene.apply("ipd-mm", ControlInput::Slider(80.0));
        scene.apply("view-mode", ControlInput::Choice(2));
        let left_cam = scene.camera(16.0 / 9.0).expect("left eye camera");
        scene.apply("view-mode", ControlInput::Choice(3));
        let right_cam = scene.camera(16.0 / 9.0).expect("right eye camera");
        assert!(((right_cam.eye - left_cam.eye).length() - 0.080).abs() < 1.0e-4);

        // Disabling animation lets the scene rest once springs settle.
        scene.apply("animate", ControlInput::Toggle(false));
        assert!(!scene.is_animating());
    }

    #[test]
    fn vr_simulator_head_look_wasd_hand_aim_and_trigger_grab_work_deterministically() {
        let mut scene = StereoXr::new();
        assert_eq!(scene.headset_mode(), HeadsetMode::VrSimulator);
        assert!((scene.head_pose().position.y - 1.65).abs() < 1.0e-4);

        // WASD steps the standing headset forward and settles cleanly when animate is off.
        scene.apply("animate", ControlInput::Toggle(false));
        let start_z = scene.head_pose().position.z;
        assert!(scene.key("w"));
        assert!(scene.is_animating());
        for _ in 0..180 {
            scene.step(1.0 / 60.0);
        }
        assert!(scene.head_pose().position.z < start_z - 0.2);
        assert!(
            !scene.is_animating(),
            "settled VR simulator rests at 0% GPU"
        );

        // Hovering and clicking on a floating crystal pulls the right trigger and grabs it.
        let cam = scene.camera(16.0 / 9.0).expect("center camera");
        let crystal_pos = scene.nodes.targets[3].position;
        let aim_ray = Ray::new(cam.eye, (crystal_pos - cam.eye).normalize());
        assert!(scene.hover(Some(&aim_ray)));
        assert!(scene.click(&aim_ray));
        for _ in 0..60 {
            scene.step(1.0 / 60.0);
        }
        assert!(
            scene.right_controller().trigger > 0.9,
            "clicking hit crystal latches XrControllerState::trigger"
        );
        assert!(
            scene
                .right_controller()
                .buttons
                .contains(XrButtons::TRIGGER_CLICK)
        );
        assert!(
            scene
                .right_controller()
                .buttons
                .contains(XrButtons::SQUEEZE_CLICK)
        );

        // Moving the pointer while grabbing drags the crystal to a new 3D position.
        let shifted_ray = Ray::new(
            cam.eye,
            (crystal_pos + Vec3::new(-0.35, 0.25, 0.0) - cam.eye).normalize(),
        );
        assert!(scene.hover(Some(&shifted_ray)));
        assert!(
            (scene.nodes.targets[3].position - crystal_pos).length() > 0.15,
            "grabbed crystal follows the aimed hand ray"
        );

        // Pressing Space releases the grab and lets the trigger spring settle back to 0.
        assert!(scene.key(" "));
        for _ in 0..90 {
            scene.step(1.0 / 60.0);
        }
        assert!(scene.right_controller().trigger < 0.02);
        assert!(!scene.is_animating());

        // Switching to Orbit Camera mode switches camera rig cleanly.
        scene.apply("headset-mode", ControlInput::Choice(1));
        assert_eq!(scene.headset_mode(), HeadsetMode::OrbitCamera);
    }
}
