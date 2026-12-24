//! One-shot whole-body actions on planted feet: jumping, sitting down and standing up.

use glam::Vec3;

use crate::clip::PoseClip;
use crate::clip_builder::{ClipBuilder, Ease};
use crate::foot::Leg;
use crate::hand_pose::HandPose;
use crate::humanoid::{HumanoidBone, HumanoidRig, Side};
use crate::pose_builder::{ArmPose, LegPose, PoseBuilder};

const GRAVITY: f32 = 9.81;

/// Parameters of [`super::GaitGenerator::jump`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JumpParams {
    /// How far the hips rise above standing height, in meters (default `0.35`).
    pub height: f32,
    /// Depth of the wind-up and landing (`1.0` = natural for the height).
    pub crouch_scale: f32,
}

impl Default for JumpParams {
    fn default() -> Self {
        Self {
            height: 0.35,
            crouch_scale: 1.0,
        }
    }
}

impl JumpParams {
    /// Creates a jump of average height.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the rise of the hips in meters. The time in the air follows from gravity.
    #[must_use]
    pub const fn with_height(mut self, meters: f32) -> Self {
        self.height = meters;
        self
    }

    /// Scales the depth of the wind-up and landing.
    #[must_use]
    pub const fn with_crouch_scale(mut self, scale: f32) -> Self {
        self.crouch_scale = scale;
        self
    }
}

/// Parameters of [`super::GaitGenerator::sit_down`] and [`super::GaitGenerator::stand_up`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SitParams {
    /// Height of the seat above the ground in meters (default `0.45`).
    pub seat_height: f32,
    /// Duration in seconds (default `1.5`).
    pub duration: f32,
}

impl Default for SitParams {
    fn default() -> Self {
        Self {
            seat_height: 0.45,
            duration: 1.5,
        }
    }
}

impl SitParams {
    /// Creates parameters for an ordinary chair.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the height of the seat above the ground in meters.
    #[must_use]
    pub const fn with_seat_height(mut self, meters: f32) -> Self {
        self.seat_height = meters;
        self
    }

    /// Sets the duration in seconds.
    #[must_use]
    pub const fn with_duration(mut self, seconds: f32) -> Self {
        self.duration = seconds;
        self
    }
}

fn arms(pose: PoseBuilder<'_>, arm: ArmPose) -> PoseBuilder<'_> {
    pose.arm(Side::Left, arm).arm(Side::Right, arm)
}

fn legs(pose: PoseBuilder<'_>, hip: f32, knee: f32, ankle: f32) -> PoseBuilder<'_> {
    let leg = LegPose::new()
        .with_hip_swing_deg(hip)
        .with_hip_abduct_deg(1.5)
        .with_knee_bend_deg(knee)
        .with_ankle_pitch_deg(ankle);
    pose.leg(Side::Left, leg).leg(Side::Right, leg)
}

fn standing(humanoid: &HumanoidRig) -> PoseBuilder<'_> {
    let arm = ArmPose::new()
        .with_shoulder_raise_deg(8.0)
        .with_elbow_bend_deg(16.0)
        .with_forearm_twist_deg(-10.0);
    arms(
        humanoid
            .pose()
            .hips_offset(Vec3::Y * -0.006)
            .hands(HandPose::relaxed()),
        arm,
    )
}

fn leg_length(humanoid: &HumanoidRig) -> f32 {
    Leg::measure(humanoid, Side::Left).map_or(0.80, |leg| leg.length)
}

pub(super) fn jump(humanoid: &HumanoidRig, params: &JumpParams) -> PoseClip {
    let leg = leg_length(humanoid);
    let height = if params.height.is_finite() {
        params.height.clamp(0.05, 1.2)
    } else {
        0.35
    };
    let effort = (height / 0.45).sqrt();
    let depth = leg * (0.30 * effort * params.crouch_scale.clamp(0.3, 1.6)).min(0.48);
    // The hips leave the ground above standing height, stretched and on the toes, and meet it again
    // a little lower with bent knees. The rest of the height is thrown, which sets the time.
    let stretch = 0.085 * leg / 0.8;
    let landed = 0.35 * stretch;
    let thrown = (height - 0.5 * (stretch + landed)).max(0.02);
    let flight = (8.0 * thrown / GRAVITY).sqrt();
    let (wind_up, push, settle) = (0.42, 0.24, 0.62);
    let duration = wind_up + push + flight + settle;
    let at = |seconds: f32| seconds / duration;
    let (takeoff, landing) = (at(wind_up + push), at(wind_up + push + flight));

    let crouched = |share: f32, arm_swing: f32| {
        let pose = humanoid
            .pose()
            .hips_offset(Vec3::new(0.0, -depth * share, -0.16 * depth * share))
            .pelvis_tilt_deg(16.0 * share)
            .lean_forward_deg(26.0 * share)
            .head_look_deg(0.0, 22.0 * share, 0.0)
            .hands(HandPose::relaxed());
        // The ankles undo the tilt of the pelvis, which keeps the heels down.
        arms(
            legs(pose, 0.0, 0.0, 16.0 * share),
            ArmPose::new()
                .with_shoulder_swing_deg(arm_swing)
                .with_shoulder_raise_deg(12.0)
                .with_elbow_bend_deg(28.0),
        )
    };
    // Feet point down when they leave the ground and flex to meet it again.
    let airborne = |lift: f32, arm_swing: f32, knee: f32, ankle: f32| {
        let pose = humanoid
            .pose()
            .hips_offset(Vec3::Y * lift)
            .lean_forward_deg(4.0)
            .head_look_deg(0.0, 4.0, 0.0)
            .shoulder_lift_deg(Side::Left, 8.0)
            .shoulder_lift_deg(Side::Right, 8.0)
            .hands(HandPose::open());
        arms(
            legs(pose, 0.5 * knee, knee, ankle),
            ArmPose::new()
                .with_shoulder_swing_deg(arm_swing)
                .with_shoulder_raise_deg(18.0)
                .with_elbow_bend_deg(34.0),
        )
    };

    let mut clip = ClipBuilder::new("jump", duration, humanoid)
        .key(0.0, standing(humanoid))
        .key(at(0.8 * wind_up), crouched(1.0, -48.0))
        .key(at(wind_up), crouched(0.92, -34.0))
        .key(takeoff, airborne(stretch, 72.0, 2.0, -46.0));
    for (s, tuck) in [(0.25, 0.7), (0.5, 1.0), (0.75, 0.7)] {
        clip = clip.key(
            takeoff + (landing - takeoff) * s,
            airborne(
                stretch + (landed - stretch) * s,
                72.0 - 34.0 * s,
                4.0 + 34.0 * tuck,
                -46.0 + 32.0 * s,
            ),
        );
    }
    clip.key(landing, airborne(landed, 38.0, 12.0, -14.0))
        .key(landing + at(0.17), crouched(0.84, 34.0))
        .key(1.0, standing(humanoid))
        .with_flight(takeoff, landing)
        .with_foot_plant(Side::Left, 0.0, takeoff - at(0.03))
        .with_foot_plant(Side::Right, 0.0, takeoff - at(0.03))
        .with_foot_stance(standing(humanoid), landing + at(0.04), 1.0)
        .with_overlap(HumanoidBone::LeftHand, at(0.05))
        .with_overlap(HumanoidBone::RightHand, at(0.05))
        .event(takeoff, "jump_takeoff")
        .event(landing, "jump_land")
        .clamped()
        .build_once()
}

pub(super) fn sit(humanoid: &HumanoidRig, params: &SitParams, down: bool) -> PoseClip {
    let leg = leg_length(humanoid);
    let hips = humanoid
        .bone(HumanoidBone::Hips)
        .map_or(0.94, |b| humanoid.rig().bind_model_matrix(b).w_axis.y);
    // The hip bone sits above the seat by the flesh below the pelvis.
    let seat = (params.seat_height.clamp(0.15, 1.0) + 0.115 * leg / 0.8).min(hips);
    let back = -0.46 * leg;
    let seated = arms(
        humanoid
            .pose()
            .hips_offset(Vec3::new(0.0, seat - hips, back))
            .pelvis_tilt_deg(-6.0)
            .lean_forward_deg(9.0)
            .head_look_deg(0.0, 3.0, 0.0)
            .hands(HandPose::relaxed()),
        ArmPose::new()
            .with_shoulder_swing_deg(27.0)
            .with_shoulder_raise_deg(9.0)
            .with_elbow_bend_deg(23.0)
            .with_forearm_twist_deg(-58.0),
    );
    // Halfway the trunk leans over the feet, which keeps the balance.
    let bowing = arms(
        humanoid
            .pose()
            .hips_offset(Vec3::new(0.0, 0.52 * (seat - hips), 0.74 * back))
            .pelvis_tilt_deg(18.0)
            .lean_forward_deg(30.0)
            .head_look_deg(0.0, 24.0, 0.0)
            .hands(HandPose::relaxed()),
        ArmPose::new()
            .with_shoulder_swing_deg(58.0)
            .with_shoulder_raise_deg(10.0)
            .with_elbow_bend_deg(32.0),
    );
    let duration = if params.duration.is_finite() {
        params.duration.clamp(0.4, 6.0)
    } else {
        1.5
    };
    let stand = standing(humanoid);
    let clip = if down {
        ClipBuilder::new("sit_down", duration, humanoid)
            .key(0.0, stand)
            .key(0.52, bowing)
            .key_eased(0.86, Ease::EaseOut, seated)
            .key(1.0, seated)
    } else {
        ClipBuilder::new("stand_up", duration, humanoid)
            .key(0.0, seated)
            .key(0.42, bowing)
            .key_eased(0.92, Ease::EaseOut, stand)
            .key(1.0, stand)
    };
    let feet = standing(humanoid);
    clip.with_foot_stance(feet, 0.0, 1.0).clamped().build_once()
}
