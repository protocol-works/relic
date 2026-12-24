//! The stair-climbing cycle for [`super::GaitGenerator`].

use glam::Vec3;

use super::{FOOT_PLANTS, StairParams};
use crate::clip::PoseClip;
use crate::clip_builder::ClipBuilder;
use crate::hand_pose::HandPose;
use crate::humanoid::{HumanoidBone, HumanoidRig, Side};
use crate::pose_builder::{ArmPose, LegPose};

#[inline]
fn leg(swing: f32, abduct: f32, knee: f32, ankle: f32) -> LegPose {
    LegPose {
        hip_swing_deg: swing,
        hip_abduct_deg: abduct,
        knee_bend_deg: knee,
        ankle_pitch_deg: ankle,
    }
}

#[inline]
fn arm(swing: f32, raise: f32, elbow: f32, twist: f32) -> ArmPose {
    ArmPose {
        shoulder_swing_deg: swing,
        shoulder_raise_deg: raise,
        elbow_bend_deg: elbow,
        forearm_twist_deg: twist,
        wrist_pitch_deg: 0.0,
    }
}

pub(super) fn build_climb_stairs(humanoid: &HumanoidRig, params: &StairParams) -> PoseClip {
    let dur = params.cycle_duration.max(0.35);
    let h_ratio = (params.step_height_m / 0.18).clamp(0.45, 1.65);
    let lean = params.lean_forward_deg;
    let arm_s = params.arm_drive_scale.clamp(0.0, 1.6);

    // t = 0.00: Left foot planted onto upper step tread, knee flexed ready to press upward.
    let p_step_plant = humanoid
        .pose()
        .hips_offset(Vec3::new(-0.014, -0.028, 0.0))
        .hips_sway_deg(2.0)
        .hips_twist_deg(5.0)
        .pelvis_tilt_deg(3.0)
        .lean_forward_deg(lean)
        .lean_side_deg(-1.5)
        .chest_twist_deg(-7.0)
        .head_look_deg(-1.0, 4.0, 0.0)
        .hands(HandPose::relaxed())
        .toe_bend_deg(Side::Right, 24.0)
        .leg(
            Side::Left,
            leg(
                (38.0 * h_ratio).min(68.0),
                1.8,
                (52.0 * h_ratio).min(88.0),
                8.0,
            ),
        )
        .leg(Side::Right, leg(-14.0, 1.8, 16.0, -14.0))
        .arm(Side::Left, arm(-22.0 * arm_s, 11.0, 38.0, -12.0))
        .arm(Side::Right, arm(28.0 * arm_s, 11.0, 52.0, -8.0));

    // t = 0.22: Left leg pressing body up over step while Right knee lifts high to clear riser.
    let p_press_lift = humanoid
        .pose()
        .hips_offset(Vec3::new(-0.022, -0.008, 0.0))
        .hips_sway_deg(3.5)
        .hips_twist_deg(0.5)
        .pelvis_tilt_deg(2.5)
        .lean_forward_deg(lean + 1.2)
        .lean_side_deg(-2.4)
        .chest_twist_deg(-1.0)
        .head_look_deg(0.0, 4.5, 0.6)
        .hands(HandPose::relaxed())
        .leg(Side::Left, leg(10.0, 1.4, 18.0, 4.0))
        .leg(
            Side::Right,
            leg(
                (48.0 * h_ratio).min(78.0),
                2.4,
                (88.0 * h_ratio).min(118.0),
                12.0,
            ),
        )
        .arm(Side::Left, arm(4.0 * arm_s, 11.5, 44.0, -10.0))
        .arm(Side::Right, arm(-2.0 * arm_s, 11.5, 44.0, -10.0));

    // t = 0.38: Left stance leg nearly extended, Right foot poised above next tread.
    let p_poise = humanoid
        .pose()
        .hips_offset(Vec3::new(-0.012, -0.018, 0.0))
        .hips_sway_deg(1.5)
        .hips_twist_deg(-3.5)
        .pelvis_tilt_deg(2.5)
        .lean_forward_deg(lean)
        .lean_side_deg(-1.0)
        .chest_twist_deg(5.0)
        .head_look_deg(0.8, 4.0, 0.0)
        .hands(HandPose::relaxed())
        .toe_bend_deg(Side::Left, 12.0)
        .leg(Side::Left, leg(-8.0, 1.6, 10.0, -8.0))
        .leg(
            Side::Right,
            leg(
                (44.0 * h_ratio).min(74.0),
                2.0,
                (64.0 * h_ratio).min(96.0),
                10.0,
            ),
        )
        .arm(Side::Left, arm(22.0 * arm_s, 11.0, 50.0, -8.0))
        .arm(Side::Right, arm(-18.0 * arm_s, 11.0, 38.0, -12.0));

    ClipBuilder::new("climb_stairs", dur, humanoid)
        .key(0.00, p_step_plant)
        .key(0.22, p_press_lift)
        .key(0.38, p_poise)
        .mirror_second_half()
        .with_breathing(1.4, 0.8, 1.0)
        .with_overlap(HumanoidBone::LeftForearm, 0.04)
        .with_overlap(HumanoidBone::RightForearm, 0.04)
        .with_overlap(HumanoidBone::LeftHand, 0.07)
        .with_overlap(HumanoidBone::RightHand, 0.07)
        .event(0.03, FOOT_PLANTS[0])
        .event(0.53, FOOT_PLANTS[1])
        .clamped()
        .build_looping()
        .with_sync_markers(&FOOT_PLANTS)
}
