//! Procedural 4-state humanoid gait clips (`Idle`, `Walk`, `Climb`, `Run`) for `character-rig`.

use std::f32::consts::TAU;

use relic_anim::{BoneTrack, PoseClip, Rig};
use relic_core::glam::{EulerRot, Quat, Vec3};

use crate::feature::character_rig::{
    B_CHEST, B_HIPS, B_L_CALF, B_L_FOOT, B_L_FOREARM, B_L_THIGH, B_L_UPPER_ARM, B_R_CALF, B_R_FOOT,
    B_R_FOREARM, B_R_THIGH, B_R_UPPER_ARM, B_SPINE,
};

pub(super) const CLIP_IDLE: usize = 0;
pub(super) const CLIP_WALK: usize = 1;
pub(super) const CLIP_CLIMB: usize = 2;
pub(super) const CLIP_RUN: usize = 3;

#[derive(Clone, Copy)]
struct GaitSpec {
    duration: f32,
    stride_rad: f32,
    knee_lift_rad: f32,
    thigh_swing_lift: f32,
    stance_knee_rad: f32,
    crouch_m: f32,
    arm_swing_rad: f32,
    elbow_base_rad: f32,
    elbow_swing_rad: f32,
    bob_m: f32,
    sway_m: f32,
    lean_rad: f32,
    breath_rad: f32,
}

/// Builds the 4-clip library `[idle, walk, climb, run]` bound to `rig`.
pub(super) fn build_locomotion_clips(rig: &Rig) -> Vec<PoseClip> {
    let idle = build_gait_clip(
        "idle",
        rig,
        GaitSpec {
            duration: 2.40,
            stride_rad: 0.024,
            knee_lift_rad: 0.04,
            thigh_swing_lift: 0.25,
            stance_knee_rad: 0.06,
            crouch_m: 0.012,
            arm_swing_rad: 0.035,
            elbow_base_rad: 0.34,
            elbow_swing_rad: 0.04,
            bob_m: 0.008,
            sway_m: 0.012,
            lean_rad: 0.020,
            breath_rad: 0.035,
        },
    );
    let walk = build_gait_clip(
        "walk",
        rig,
        GaitSpec {
            duration: 1.02,
            stride_rad: 0.35,
            knee_lift_rad: 0.64,
            thigh_swing_lift: 0.30,
            stance_knee_rad: 0.07,
            crouch_m: 0.044,
            arm_swing_rad: 0.38,
            elbow_base_rad: 0.36,
            elbow_swing_rad: 0.28,
            bob_m: 0.024,
            sway_m: 0.022,
            lean_rad: 0.055,
            breath_rad: 0.018,
        },
    );
    let climb = build_gait_clip(
        "climb",
        rig,
        GaitSpec {
            duration: 0.84,
            stride_rad: 0.36,
            knee_lift_rad: 0.98,
            thigh_swing_lift: 0.46,
            stance_knee_rad: 0.08,
            crouch_m: 0.058,
            arm_swing_rad: 0.46,
            elbow_base_rad: 0.50,
            elbow_swing_rad: 0.32,
            bob_m: 0.026,
            sway_m: 0.025,
            lean_rad: 0.135,
            breath_rad: 0.022,
        },
    );
    let run = build_gait_clip(
        "run",
        rig,
        GaitSpec {
            duration: 0.64,
            stride_rad: 0.62,
            knee_lift_rad: 1.12,
            thigh_swing_lift: 0.34,
            stance_knee_rad: 0.10,
            crouch_m: 0.068,
            arm_swing_rad: 0.74,
            elbow_base_rad: 0.70,
            elbow_swing_rad: 0.44,
            bob_m: 0.042,
            sway_m: 0.024,
            lean_rad: 0.165,
            breath_rad: 0.026,
        },
    );
    vec![idle, walk, climb, run]
}

fn build_gait_clip(name: &str, rig: &Rig, spec: GaitSpec) -> PoseClip {
    const STEPS: usize = 24;
    let mut times = Vec::with_capacity(STEPS + 1);
    let mut hips_p = Vec::with_capacity(STEPS + 1);
    let mut hips_r = Vec::with_capacity(STEPS + 1);
    let mut spine_r = Vec::with_capacity(STEPS + 1);
    let mut chest_r = Vec::with_capacity(STEPS + 1);
    let mut l_thigh_r = Vec::with_capacity(STEPS + 1);
    let mut l_calf_r = Vec::with_capacity(STEPS + 1);
    let mut l_foot_r = Vec::with_capacity(STEPS + 1);
    let mut r_thigh_r = Vec::with_capacity(STEPS + 1);
    let mut r_calf_r = Vec::with_capacity(STEPS + 1);
    let mut r_foot_r = Vec::with_capacity(STEPS + 1);
    let mut l_arm_r = Vec::with_capacity(STEPS + 1);
    let mut l_fore_r = Vec::with_capacity(STEPS + 1);
    let mut r_arm_r = Vec::with_capacity(STEPS + 1);
    let mut r_fore_r = Vec::with_capacity(STEPS + 1);

    let hips_bind = rig.bind_transform(B_HIPS).position;
    let phase0 = -0.55_f32;

    for k in 0..=STEPS {
        let frac = k as f32 / STEPS as f32;
        let cyc = frac * TAU;
        let phase = cyc + phase0;
        times.push(frac * spec.duration);

        let s = phase.sin();
        let c = phase.cos();
        let bob = (phase * 2.0).cos() * spec.bob_m - spec.crouch_m;
        let lateral_sway = c * spec.sway_m;
        hips_p.push(hips_bind + Vec3::new(lateral_sway, bob, 0.0));

        let pel_yaw = s * spec.stride_rad * 0.14;
        let pel_roll = -c * spec.stride_rad * 0.055;
        hips_r.push(Quat::from_euler(
            EulerRot::YXZ,
            pel_yaw,
            spec.lean_rad * 0.25,
            pel_roll,
        ));

        let breath = cyc.sin() * spec.breath_rad;
        spine_r.push(Quat::from_euler(
            EulerRot::YXZ,
            -pel_yaw * 0.65,
            spec.lean_rad * 0.45 + breath * 0.4,
            -pel_roll * 0.55,
        ));
        chest_r.push(Quat::from_euler(
            EulerRot::YXZ,
            -pel_yaw * 0.85,
            spec.lean_rad * 0.42 - breath * 0.6,
            -pel_roll * 0.45,
        ));

        let leg_angles = |u: f32, v: f32| -> (f32, f32, f32) {
            let swing = v.max(0.0);
            let swing_bell = swing * swing;
            let stance = (-v).max(0.0);
            let thigh_pitch =
                -u * spec.stride_rad - swing_bell * (spec.knee_lift_rad * spec.thigh_swing_lift);
            let knee_flex = spec.stance_knee_rad + swing_bell * spec.knee_lift_rad + stance * 0.03;
            let ankle_pitch = -(thigh_pitch + knee_flex) * 0.55 - u * spec.stride_rad * 0.16;
            (thigh_pitch, knee_flex, ankle_pitch)
        };

        let (lt_x, lc_x, lf_x) = leg_angles(s, c);
        let (rt_x, rc_x, rf_x) = leg_angles(-s, -c);

        l_thigh_r.push(Quat::from_euler(EulerRot::XYZ, lt_x, 0.0, -0.02));
        l_calf_r.push(Quat::from_rotation_x(lc_x));
        l_foot_r.push(Quat::from_rotation_x(lf_x));

        r_thigh_r.push(Quat::from_euler(EulerRot::XYZ, rt_x, 0.0, 0.02));
        r_calf_r.push(Quat::from_rotation_x(rc_x));
        r_foot_r.push(Quat::from_rotation_x(rf_x));

        let l_fwd = (-s).max(0.0);
        let r_fwd = s.max(0.0);
        l_arm_r.push(Quat::from_euler(
            EulerRot::XYZ,
            s * spec.arm_swing_rad + 0.04,
            -0.06,
            -0.17 - breath * 0.25,
        ));
        l_fore_r.push(Quat::from_euler(
            EulerRot::XYZ,
            -(spec.elbow_base_rad + l_fwd * spec.elbow_swing_rad),
            0.22 + s * 0.72,
            0.05,
        ));

        r_arm_r.push(Quat::from_euler(
            EulerRot::XYZ,
            -s * spec.arm_swing_rad + 0.04,
            0.06,
            0.17 + breath * 0.25,
        ));
        r_fore_r.push(Quat::from_euler(
            EulerRot::XYZ,
            -(spec.elbow_base_rad + r_fwd * spec.elbow_swing_rad),
            -0.22 + s * 0.72,
            -0.05,
        ));
    }

    PoseClip::from_tracks(
        name,
        vec![
            BoneTrack::new(B_HIPS)
                .with_translations(times.clone(), hips_p)
                .with_rotations(times.clone(), hips_r),
            BoneTrack::new(B_SPINE).with_rotations(times.clone(), spine_r),
            BoneTrack::new(B_CHEST).with_rotations(times.clone(), chest_r),
            BoneTrack::new(B_L_THIGH).with_rotations(times.clone(), l_thigh_r),
            BoneTrack::new(B_L_CALF).with_rotations(times.clone(), l_calf_r),
            BoneTrack::new(B_L_FOOT).with_rotations(times.clone(), l_foot_r),
            BoneTrack::new(B_R_THIGH).with_rotations(times.clone(), r_thigh_r),
            BoneTrack::new(B_R_CALF).with_rotations(times.clone(), r_calf_r),
            BoneTrack::new(B_R_FOOT).with_rotations(times.clone(), r_foot_r),
            BoneTrack::new(B_L_UPPER_ARM).with_rotations(times.clone(), l_arm_r),
            BoneTrack::new(B_L_FOREARM).with_rotations(times.clone(), l_fore_r),
            BoneTrack::new(B_R_UPPER_ARM).with_rotations(times.clone(), r_arm_r),
            BoneTrack::new(B_R_FOREARM).with_rotations(times, r_fore_r),
        ],
    )
}
