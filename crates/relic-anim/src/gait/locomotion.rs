//! Cyclic locomotion synthesizers (`walk`, `run`, `climb_stairs`) for [`super::GaitGenerator`].

use glam::Vec3;

use super::{GaitParams, StairParams};
use crate::clip::PoseClip;
use crate::clip_builder::ClipBuilder;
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

pub(super) fn build_walk(humanoid: &HumanoidRig, params: &GaitParams) -> PoseClip {
    let dur = params.cycle_duration.unwrap_or(1.04).max(0.35);
    let st = params.stride_scale.clamp(0.35, 1.6);
    let arm_s = params.arm_swing_scale.clamp(0.0, 1.8);
    let bnc = params.bounce_scale.clamp(0.2, 1.8);
    let swy = params.hip_sway_scale.clamp(0.0, 1.8);
    let lean = params.lean_forward_deg.unwrap_or(3.5);

    // Phase 0 (t = 0.00): Left heel-strike contact, Right trailing pre-swing.
    let p_contact = humanoid
        .pose()
        .hips_offset(Vec3::new(-0.008 * swy, -0.036 * bnc, 0.0))
        .hips_sway_deg(1.2 * swy)
        .hips_twist_deg(5.5 * st)
        .pelvis_tilt_deg(1.5)
        .lean_forward_deg(lean)
        .lean_side_deg(-0.8 * swy)
        .chest_twist_deg(-7.5 * st)
        .head_look_deg(-1.2 * st, 0.5, 0.0)
        .leg(Side::Left, leg(22.0 * st, 1.5, 5.0, 12.0 * st))
        .leg(Side::Right, leg(-18.0 * st, 1.5, 24.0 * st, -14.0 * st))
        .arm(
            Side::Left,
            arm(-18.0 * arm_s, 9.0, 18.0 + 4.0 * arm_s, -12.0),
        )
        .arm(
            Side::Right,
            arm(22.0 * arm_s, 9.0, 26.0 + 10.0 * arm_s, -8.0),
        );

    // Phase 1 (t = 0.12): Left flat-foot weight acceptance, Right initial swing.
    let p_down = humanoid
        .pose()
        .hips_offset(Vec3::new(-0.020 * swy, -0.014 * bnc, 0.0))
        .hips_sway_deg(3.2 * swy)
        .hips_twist_deg(3.2 * st)
        .pelvis_tilt_deg(2.0)
        .lean_forward_deg(lean + 0.8)
        .lean_side_deg(-2.2 * swy)
        .chest_twist_deg(-4.5 * st)
        .head_look_deg(-0.6 * st, 0.0, 0.6 * swy)
        .leg(Side::Left, leg(10.0 * st, 1.2, 16.0, -2.0))
        .leg(Side::Right, leg(-5.0 * st, 2.0, 52.0, -8.0))
        .arm(
            Side::Left,
            arm(-10.0 * arm_s, 9.5, 20.0 + 4.0 * arm_s, -11.0),
        )
        .arm(
            Side::Right,
            arm(13.0 * arm_s, 9.5, 24.0 + 8.0 * arm_s, -9.0),
        );

    // Phase 2 (t = 0.25): Left mid-stance passing apex, Right high-clearance mid-swing.
    let p_passing = humanoid
        .pose()
        .hips_offset(Vec3::new(-0.024 * swy, -0.004 * bnc, 0.0))
        .hips_sway_deg(4.0 * swy)
        .pelvis_tilt_deg(1.2)
        .lean_forward_deg(lean)
        .lean_side_deg(-2.6 * swy)
        .head_look_deg(0.0, 0.6, 0.8 * swy)
        .leg(Side::Left, leg(-2.0 * st, 1.0, 6.0, 3.0))
        .leg(Side::Right, leg(15.0 * st, 2.2, 58.0, 8.0))
        .arm(Side::Left, arm(3.0 * arm_s, 9.5, 22.0 + 5.0 * arm_s, -10.0))
        .arm(
            Side::Right,
            arm(-2.0 * arm_s, 9.5, 22.0 + 5.0 * arm_s, -10.0),
        );

    // Phase 3 (t = 0.38): Left terminal stance / push-off, Right terminal swing reach.
    let p_push = humanoid
        .pose()
        .hips_offset(Vec3::new(-0.010 * swy, -0.032 * bnc, 0.0))
        .hips_sway_deg(1.5 * swy)
        .hips_twist_deg(-3.8 * st)
        .pelvis_tilt_deg(1.8)
        .lean_forward_deg(lean + 0.4)
        .lean_side_deg(-swy)
        .chest_twist_deg(5.2 * st)
        .head_look_deg(0.8 * st, 0.4, 0.2 * swy)
        .leg(Side::Left, leg(-15.0 * st, 1.4, 8.0, -11.0 * st))
        .leg(Side::Right, leg(23.5 * st, 1.8, 18.0, 13.5 * st))
        .arm(Side::Left, arm(16.0 * arm_s, 9.0, 25.0 + 8.0 * arm_s, -9.0))
        .arm(
            Side::Right,
            arm(-13.0 * arm_s, 9.0, 19.0 + 4.0 * arm_s, -12.0),
        );

    ClipBuilder::new("walk", dur, humanoid)
        .key(0.00, p_contact)
        .key(0.12, p_down)
        .key(0.25, p_passing)
        .key(0.38, p_push)
        .mirror_second_half()
        .with_breathing(1.0, 0.6, 1.0)
        .with_overlap(HumanoidBone::LeftForearm, 0.045)
        .with_overlap(HumanoidBone::RightForearm, 0.045)
        .with_overlap(HumanoidBone::LeftHand, 0.075)
        .with_overlap(HumanoidBone::RightHand, 0.075)
        .with_overlap(HumanoidBone::Head, 0.04)
        .event(0.04, "foot_plant_l")
        .event(0.54, "foot_plant_r")
        .clamped()
        .build_looping()
}

pub(super) fn build_run(humanoid: &HumanoidRig, params: &GaitParams) -> PoseClip {
    let dur = params.cycle_duration.unwrap_or(0.68).max(0.28);
    let st = params.stride_scale.clamp(0.4, 1.5);
    let arm_s = params.arm_swing_scale.clamp(0.0, 1.6);
    let bnc = params.bounce_scale.clamp(0.2, 1.6);
    let swy = params.hip_sway_scale.clamp(0.0, 1.6);
    let lean = params.lean_forward_deg.unwrap_or(11.5);

    // t = 0.00: Left foot strike landing on ground, Right leg folded high behind hip.
    let p_strike = humanoid
        .pose()
        .hips_offset(Vec3::new(-0.008 * swy, -0.044 * bnc, 0.0))
        .hips_sway_deg(1.8 * swy)
        .hips_twist_deg(7.5 * st)
        .pelvis_tilt_deg(3.5)
        .lean_forward_deg(lean)
        .lean_side_deg(-1.2 * swy)
        .chest_twist_deg(-10.5 * st)
        .head_look_deg(-1.5 * st, 3.0, 0.0)
        .leg(Side::Left, leg(24.0 * st, 1.5, 14.0, 8.0))
        .leg(Side::Right, leg(-16.0 * st, 2.0, 74.0, -14.0))
        .arm(Side::Left, arm(-32.0 * arm_s, 12.0, 76.0, -14.0))
        .arm(Side::Right, arm(38.0 * arm_s, 11.0, 94.0, -6.0));

    // t = 0.12: Left mid-stance absorption compression, Right knee driving rapidly forward.
    let p_absorb = humanoid
        .pose()
        .hips_offset(Vec3::new(-0.018 * swy, -0.026 * bnc, 0.0))
        .hips_sway_deg(3.4 * swy)
        .hips_twist_deg(2.5 * st)
        .pelvis_tilt_deg(4.0)
        .lean_forward_deg(lean + 1.5)
        .lean_side_deg(-2.4 * swy)
        .chest_twist_deg(-3.5 * st)
        .head_look_deg(0.0, 3.5, 0.6 * swy)
        .leg(Side::Left, leg(8.0 * st, 1.2, 26.0, 10.0))
        .leg(Side::Right, leg(18.0 * st, 2.2, 90.0, 6.0))
        .arm(Side::Left, arm(-8.0 * arm_s, 12.5, 84.0, -10.0))
        .arm(Side::Right, arm(12.0 * arm_s, 12.0, 88.0, -10.0));

    // t = 0.24: Left explosive ground push-off, Right high knee punch.
    let p_drive = humanoid
        .pose()
        .hips_offset(Vec3::new(-0.010 * swy, -0.046 * bnc, 0.0))
        .hips_sway_deg(1.6 * swy)
        .hips_twist_deg(-4.5 * st)
        .pelvis_tilt_deg(3.5)
        .lean_forward_deg(lean + 0.5)
        .lean_side_deg(-1.2 * swy)
        .chest_twist_deg(6.5 * st)
        .head_look_deg(1.0 * st, 3.0, 0.0)
        .leg(Side::Left, leg(-17.0 * st, 1.4, 8.0, -22.0))
        .leg(Side::Right, leg(40.0 * st, 2.0, 80.0, 12.0))
        .arm(Side::Left, arm(22.0 * arm_s, 11.5, 90.0, -8.0))
        .arm(Side::Right, arm(-18.0 * arm_s, 12.0, 80.0, -12.0));

    // t = 0.38: Airborne flight phase — both feet clear of ground, pelvis at apex.
    let p_flight = humanoid
        .pose()
        .hips_offset(Vec3::new(0.0, 0.020 * bnc, 0.0))
        .hips_twist_deg(-7.0 * st)
        .pelvis_tilt_deg(3.0)
        .lean_forward_deg(lean)
        .chest_twist_deg(9.5 * st)
        .head_look_deg(1.4 * st, 2.8, 0.0)
        .leg(Side::Left, leg(-25.0 * st, 1.8, 46.0, -18.0))
        .leg(Side::Right, leg(34.0 * st, 1.8, 34.0, 12.0))
        .arm(Side::Left, arm(36.0 * arm_s, 11.0, 94.0, -6.0))
        .arm(Side::Right, arm(-30.0 * arm_s, 12.0, 76.0, -14.0));

    ClipBuilder::new("run", dur, humanoid)
        .key(0.00, p_strike)
        .key(0.12, p_absorb)
        .key(0.24, p_drive)
        .key(0.38, p_flight)
        .mirror_second_half()
        .with_breathing(1.8, 1.0, 1.0)
        .with_overlap(HumanoidBone::LeftForearm, 0.035)
        .with_overlap(HumanoidBone::RightForearm, 0.035)
        .with_overlap(HumanoidBone::LeftHand, 0.06)
        .with_overlap(HumanoidBone::RightHand, 0.06)
        .with_overlap(HumanoidBone::Head, 0.035)
        .event(0.04, "foot_plant_l")
        .event(0.54, "foot_plant_r")
        .clamped()
        .build_looping()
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
        .event(0.03, "foot_plant_l")
        .event(0.53, "foot_plant_r")
        .clamped()
        .build_looping()
}
