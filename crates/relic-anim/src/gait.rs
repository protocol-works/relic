//! Biomechanical locomotion and expressive gesture synthesizers ([`GaitGenerator`],
//! [`IdleParams`], [`GaitParams`], [`StairParams`]) built directly atop [`ClipBuilder`] and
//! [`crate::PoseBuilder`].

mod action;
mod curve;
mod cycle;
mod locomotion;
mod set;

use glam::Vec3;

use crate::clip::PoseClip;
use crate::clip_builder::ClipBuilder;
use crate::hand_pose::HandPose;
use crate::humanoid::{HumanoidBone, HumanoidRig, Side};
use crate::pose_builder::{ArmPose, LegPose};

/// Events at which the left and the right foot are planted. They keep gaits in step.
const FOOT_PLANTS: [&str; 2] = ["foot_plant_l", "foot_plant_r"];

pub use action::{JumpParams, SitParams};
pub use cycle::{GaitCycle, GaitKind};
pub use set::LocomotionSet;

/// Parameters tuning [`GaitGenerator::idle`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IdleParams {
    /// Loop duration in seconds (default `3.2` s).
    pub duration: f32,
    /// Lateral pelvis weight-shift amplitude in meters (default `0.015` m).
    pub weight_shift_m: f32,
    /// Chest respiratory pitch amplitude in degrees (default `1.6°`).
    pub breathing_deg: f32,
    /// Subtle shoulder rise amplitude during inhalation in degrees (default `1.1°`).
    pub shoulder_lift_deg: f32,
    /// Natural relaxed elbow bend in degrees (default `16.0°`).
    pub elbow_relax_deg: f32,
    /// Gentle horizontal gaze scan amplitude in degrees (default `7.0°`).
    pub head_scan_yaw_deg: f32,
}

impl Default for IdleParams {
    fn default() -> Self {
        Self {
            duration: 3.2,
            weight_shift_m: 0.015,
            breathing_deg: 1.6,
            shoulder_lift_deg: 1.1,
            elbow_relax_deg: 16.0,
            head_scan_yaw_deg: 7.0,
        }
    }
}

impl IdleParams {
    /// Creates default living idle parameters.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Overrides the idle cycle duration in seconds.
    #[inline]
    #[must_use]
    pub const fn with_duration(mut self, duration: f32) -> Self {
        self.duration = duration;
        self
    }

    /// Overrides lateral pelvis weight-shift amplitude in meters.
    #[inline]
    #[must_use]
    pub const fn with_weight_shift(mut self, meters: f32) -> Self {
        self.weight_shift_m = meters;
        self
    }

    /// Overrides respiratory chest pitch amplitude in degrees.
    #[inline]
    #[must_use]
    pub const fn with_breathing_deg(mut self, deg: f32) -> Self {
        self.breathing_deg = deg;
        self
    }

    /// Overrides relaxed elbow flexion in degrees.
    #[inline]
    #[must_use]
    pub const fn with_elbow_relax_deg(mut self, deg: f32) -> Self {
        self.elbow_relax_deg = deg;
        self
    }

    /// Overrides gentle horizontal head-scan yaw in degrees.
    #[inline]
    #[must_use]
    pub const fn with_head_scan_yaw_deg(mut self, deg: f32) -> Self {
        self.head_scan_yaw_deg = deg;
        self
    }
}

/// Parameters tuning [`GaitGenerator::walk`] and [`GaitGenerator::run`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GaitParams {
    /// Ground speed in meters per second (`None` = a comfortable speed for the leg length).
    pub speed: Option<f32>,
    /// Duration of a full cycle in seconds (`None` = natural for the speed).
    pub cycle_duration: Option<f32>,
    /// Longitudinal stride angle multiplier (`1.0` = natural human stride).
    pub stride_scale: f32,
    /// Contra-lateral arm-swing multiplier (`1.0` = natural arm swing).
    pub arm_swing_scale: f32,
    /// Vertical pelvis bounce/crouch multiplier (`1.0` = natural vertical excursion).
    pub bounce_scale: f32,
    /// Lateral pelvic weight-transfer multiplier (`1.0` = natural mid-stance sway).
    pub hip_sway_scale: f32,
    /// Forward lean of the trunk in degrees (`None` = natural for the speed).
    pub lean_forward_deg: Option<f32>,
    /// Rounding of the upper back in degrees; negative values throw out the chest.
    pub slouch_deg: f32,
    /// How deep the knees stay bent, from `0.0` (upright) to `1.0` (sneaking).
    pub crouch: f32,
    /// Sideways distance between the feet (`1.0` = natural).
    pub step_width_scale: f32,
}

impl Default for GaitParams {
    fn default() -> Self {
        Self {
            speed: None,
            cycle_duration: None,
            stride_scale: 1.0,
            arm_swing_scale: 1.0,
            bounce_scale: 1.0,
            hip_sway_scale: 1.0,
            lean_forward_deg: None,
            slouch_deg: 0.0,
            crouch: 0.0,
            step_width_scale: 1.0,
        }
    }
}

impl GaitParams {
    /// Creates default biomechanical locomotion parameters.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Tired: short slow steps, rounded back, arms that barely swing.
    pub fn weary() -> Self {
        Self::default()
            .with_stride_scale(0.72)
            .with_arm_swing_scale(0.45)
            .with_bounce_scale(0.7)
            .with_slouch_deg(16.0)
            .with_crouch(0.12)
    }

    /// Proud: long steps, open chest, wide arm swing.
    pub fn confident() -> Self {
        Self::default()
            .with_stride_scale(1.1)
            .with_arm_swing_scale(1.25)
            .with_slouch_deg(-6.0)
            .with_step_width_scale(1.2)
    }

    /// Sneaking: low and slow on bent knees.
    pub fn sneaking() -> Self {
        Self::default()
            .with_stride_scale(0.75)
            .with_arm_swing_scale(0.35)
            .with_bounce_scale(0.5)
            .with_slouch_deg(8.0)
            .with_crouch(0.7)
    }

    /// Sets the ground speed in meters per second. Stride and cadence follow from it.
    #[inline]
    #[must_use]
    pub const fn with_speed(mut self, meters_per_second: f32) -> Self {
        self.speed = Some(meters_per_second);
        self
    }

    /// Rounds the upper back by `deg` degrees; negative values throw out the chest.
    #[inline]
    #[must_use]
    pub const fn with_slouch_deg(mut self, deg: f32) -> Self {
        self.slouch_deg = deg;
        self
    }

    /// Keeps the knees bent, from `0.0` (upright) to `1.0` (sneaking).
    #[inline]
    #[must_use]
    pub const fn with_crouch(mut self, crouch: f32) -> Self {
        self.crouch = crouch;
        self
    }

    /// Scales the sideways distance between the feet.
    #[inline]
    #[must_use]
    pub const fn with_step_width_scale(mut self, scale: f32) -> Self {
        self.step_width_scale = scale;
        self
    }

    /// Overrides the full two-step gait cycle duration in seconds.
    #[inline]
    #[must_use]
    pub const fn with_cycle_duration(mut self, duration: f32) -> Self {
        self.cycle_duration = Some(duration);
        self
    }

    /// Scales longitudinal leg stride amplitude (`0.5..=1.6`).
    #[inline]
    #[must_use]
    pub const fn with_stride_scale(mut self, scale: f32) -> Self {
        self.stride_scale = scale;
        self
    }

    /// Scales contra-lateral arm swing amplitude.
    #[inline]
    #[must_use]
    pub const fn with_arm_swing_scale(mut self, scale: f32) -> Self {
        self.arm_swing_scale = scale;
        self
    }

    /// Scales vertical pelvis bounce and absorption crouch.
    #[inline]
    #[must_use]
    pub const fn with_bounce_scale(mut self, scale: f32) -> Self {
        self.bounce_scale = scale;
        self
    }

    /// Scales lateral mid-stance pelvic sway.
    #[inline]
    #[must_use]
    pub const fn with_hip_sway_scale(mut self, scale: f32) -> Self {
        self.hip_sway_scale = scale;
        self
    }

    /// Overrides upper-body forward lean angle in degrees.
    #[inline]
    #[must_use]
    pub const fn with_lean_forward_deg(mut self, deg: f32) -> Self {
        self.lean_forward_deg = Some(deg);
        self
    }
}

/// Parameters tuning [`GaitGenerator::climb_stairs`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StairParams {
    /// Two-step stair climb cycle duration in seconds (default `0.94` s).
    pub cycle_duration: f32,
    /// Target stair riser height in meters guiding swing knee clearance (default `0.18` m).
    pub step_height_m: f32,
    /// Upper-body forward drive lean in degrees (default `10.5°`).
    pub lean_forward_deg: f32,
    /// Contra-lateral arm drive multiplier (default `1.0`).
    pub arm_drive_scale: f32,
}

impl Default for StairParams {
    fn default() -> Self {
        Self {
            cycle_duration: 0.94,
            step_height_m: 0.18,
            lean_forward_deg: 10.5,
            arm_drive_scale: 1.0,
        }
    }
}

impl StairParams {
    /// Creates default stair-climbing parameters (`18 cm` step height).
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Overrides the stair-climbing cycle duration in seconds.
    #[inline]
    #[must_use]
    pub const fn with_cycle_duration(mut self, duration: f32) -> Self {
        self.cycle_duration = duration;
        self
    }

    /// Sets nominal stair riser height in meters (`0.08..=0.32`).
    #[inline]
    #[must_use]
    pub const fn with_step_height(mut self, meters: f32) -> Self {
        self.step_height_m = meters;
        self
    }

    /// Overrides forward torso lean in degrees.
    #[inline]
    #[must_use]
    pub const fn with_lean_forward_deg(mut self, deg: f32) -> Self {
        self.lean_forward_deg = deg;
        self
    }

    /// Scales arm-drive counter-balance amplitude.
    #[inline]
    #[must_use]
    pub const fn with_arm_drive_scale(mut self, scale: f32) -> Self {
        self.arm_drive_scale = scale;
        self
    }
}

/// Procedural synthesizer producing lifelike, anatomically clamped humanoid [`PoseClip`]s.
pub struct GaitGenerator;

impl GaitGenerator {
    /// Synthesizes a calm, living standing idle clip with bilateral weight shift, S-curve spine
    /// balance, subtle breathing, relaxed bent elbows, and gentle overlapping head scan.
    pub fn idle(humanoid: &HumanoidRig, params: &IdleParams) -> PoseClip {
        let dur = params.duration.max(0.4);
        let shift = params.weight_shift_m.clamp(0.0, 0.08);
        let elbow = params.elbow_relax_deg.clamp(2.0, 65.0);
        let yaw = params.head_scan_yaw_deg.clamp(0.0, 35.0);

        let arm = |swing: f32, bend: f32| {
            ArmPose::new()
                .with_shoulder_swing_deg(swing)
                .with_shoulder_raise_deg(7.0)
                .with_elbow_bend_deg(elbow + bend)
                .with_forearm_twist_deg(-11.0)
        };
        // The pelvis tips towards the free leg, and the spine curves back over the other one.
        let left_weight = humanoid
            .pose()
            .hips_offset(Vec3::new(-shift, -0.010, 0.0))
            .hips_sway_deg(100.0 * shift)
            .hips_twist_deg(1.5)
            .lean_forward_deg(1.5)
            .lean_side_deg(-115.0 * shift)
            .chest_twist_deg(-1.8)
            .head_look_deg(-yaw, 1.2, 1.0)
            .hands(HandPose::relaxed())
            .arm(Side::Left, arm(2.0, 0.0))
            .arm(Side::Right, arm(-1.5, 3.0));
        let center_pass = humanoid
            .pose()
            .hips_offset(Vec3::new(0.0, -0.006, 0.004))
            .lean_forward_deg(1.8)
            .head_look_deg(0.0, 0.5, 0.0)
            .hands(HandPose::relaxed().with_spread_deg(0.0))
            .arm(Side::Left, arm(0.5, 1.5))
            .arm(Side::Right, arm(0.5, 1.5));
        let stance_leg = LegPose::new().with_hip_abduct_deg(1.0);
        let stance = humanoid
            .pose()
            .leg(Side::Left, stance_leg)
            .leg(Side::Right, stance_leg)
            .hip_twist_deg(Side::Left, 6.0)
            .hip_twist_deg(Side::Right, 6.0);

        ClipBuilder::new("idle", dur, humanoid)
            .key(0.0, left_weight)
            .key(0.25, center_pass)
            .mirror_second_half()
            .with_foot_stance(stance, 0.0, 1.0)
            .with_breathing(params.breathing_deg, params.shoulder_lift_deg, 2.0)
            .with_overlap(HumanoidBone::Head, 0.06)
            .with_overlap(HumanoidBone::LeftForearm, 0.05)
            .with_overlap(HumanoidBone::RightForearm, 0.05)
            .with_overlap(HumanoidBone::LeftHand, 0.08)
            .with_overlap(HumanoidBone::RightHand, 0.08)
            .clamped()
            .build_looping()
    }

    /// Synthesizes a walk loop that starts with the strike of the left heel.
    ///
    /// Feet roll from heel to toe without sliding when the character travels at the speed that
    /// [`GaitCycle::plan`] gives for the same `params`. Emits `"foot_plant_l"` and
    /// `"foot_plant_r"` events.
    pub fn walk(humanoid: &HumanoidRig, params: &GaitParams) -> PoseClip {
        let cycle = GaitCycle::plan(humanoid, GaitKind::Walk, params);
        cycle::build(humanoid, &cycle, params)
    }

    /// Synthesizes a run loop with a flight phase between steps; otherwise like [`Self::walk`].
    pub fn run(humanoid: &HumanoidRig, params: &GaitParams) -> PoseClip {
        let cycle = GaitCycle::plan(humanoid, GaitKind::Run, params);
        cycle::build(humanoid, &cycle, params)
    }

    /// Synthesizes a stair-climbing gait with high swing-leg step clearance, forward torso drive,
    /// strong stance push-up extension, and `"foot_plant_l"` / `"foot_plant_r"` events.
    #[inline]
    pub fn climb_stairs(humanoid: &HumanoidRig, params: &StairParams) -> PoseClip {
        locomotion::build_climb_stairs(humanoid, params)
    }

    /// Synthesizes a standing jump: wind-up with the arms back, take-off from the toes, ballistic
    /// flight and a soft landing. Emits `"jump_takeoff"` and `"jump_land"` events.
    pub fn jump(humanoid: &HumanoidRig, params: &JumpParams) -> PoseClip {
        action::jump(humanoid, params)
    }

    /// Synthesizes sitting down on a seat behind the character. The feet stay in place, and the
    /// last frame is a seated pose.
    pub fn sit_down(humanoid: &HumanoidRig, params: &SitParams) -> PoseClip {
        action::sit(humanoid, params, true)
    }

    /// Synthesizes standing up from where [`Self::sit_down`] ends.
    pub fn stand_up(humanoid: &HumanoidRig, params: &SitParams) -> PoseClip {
        action::sit(humanoid, params, false)
    }

    /// Synthesizes an expressive upper-body greeting wave clip (directly usable full-body or
    /// layered over locomotion via [`HumanoidRig::upper_body_mask`]).
    pub fn wave(humanoid: &HumanoidRig) -> PoseClip {
        let relax_leg = LegPose::new()
            .with_hip_abduct_deg(1.5)
            .with_knee_bend_deg(4.0)
            .with_ankle_pitch_deg(-1.8);
        let left_arm = ArmPose::new()
            .with_shoulder_swing_deg(3.0)
            .with_shoulder_raise_deg(10.0)
            .with_elbow_bend_deg(18.0)
            .with_forearm_twist_deg(-10.0);
        let base_wave = |elbow_deg: f32, wrist_deg: f32, lean_side: f32, head_tilt: f32| {
            humanoid
                .pose()
                .lean_forward_deg(2.0)
                .lean_side_deg(lean_side)
                .chest_twist_deg(-5.0)
                .hand(Side::Left, HandPose::relaxed())
                .hand(Side::Right, HandPose::open())
                .head_look_deg(4.0, 3.0, head_tilt)
                .leg(Side::Left, relax_leg)
                .leg(Side::Right, relax_leg)
                .arm(Side::Left, left_arm)
                .arm(
                    Side::Right,
                    ArmPose::new()
                        .with_shoulder_swing_deg(18.0)
                        .with_shoulder_raise_deg(98.0)
                        .with_elbow_bend_deg(elbow_deg)
                        .with_forearm_twist_deg(25.0)
                        .with_wrist_pitch_deg(wrist_deg),
                )
                .shoulder_twist_deg(Side::Right, 72.0)
                .wrist_roll_deg(Side::Right, wrist_deg * 0.8)
        };

        ClipBuilder::new("wave", 1.50, humanoid)
            .key(0.00, base_wave(68.0, 14.0, -3.0, -3.5))
            .key(0.25, base_wave(108.0, -10.0, -1.5, 2.0))
            .key(0.50, base_wave(66.0, 16.0, -3.2, -3.0))
            .key(0.75, base_wave(106.0, -8.0, -1.6, 2.2))
            .with_planted_feet()
            .with_breathing(1.2, 0.7, 1.0)
            .with_overlap(HumanoidBone::RightHand, 0.065)
            .with_overlap(HumanoidBone::Head, 0.05)
            .clamped()
            .build_looping()
    }
}
