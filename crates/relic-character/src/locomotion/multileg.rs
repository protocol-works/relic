//! Multi-legged phase-oscillator footfall scheduler, Center-of-Mass (CoM) support-polygon body
//! leveling, Two-Bone leg IK, Look-At tracking, and tail spring-bone dynamics.

use glam::{EulerRot, Quat, Vec3};
use relic_anim::{
    LocalPose, LookAtBone, LookAtConfig, ModelPose, Rig, Side, SpringBoneChain, SpringBoneCollider,
    TwoBoneIkConfig, solve_look_at_chain, solve_two_bone_ik,
};
use relic_core::Transform;

use crate::character::LimbChain;

#[derive(Clone, Debug)]
pub(super) struct FootState {
    pub(super) phase_offset: f32,
    pub(super) planted_world: Vec3,
    pub(super) swing_start_world: Vec3,
    pub(super) swing_target_world: Vec3,
    pub(super) current_world: Vec3,
    pub(super) in_swing: bool,
    pub(super) initialized: bool,
}

#[derive(Clone, Debug)]
pub(super) struct MultiLegRuntime {
    pub(super) rig: Rig,
    pub(super) limbs: Vec<LimbChain>,
    pub(super) feet: Vec<FootState>,
    pub(super) head_bones: Vec<usize>,
    pub(super) arm_shoulders: Vec<(usize, f32)>,
    pub(super) tail_spring: Option<SpringBoneChain>,
    pub(super) local_pose: LocalPose,
    pub(super) model_pose: ModelPose,
    pub(super) bind_pelvis: Transform,
    pub(super) leg_reach: f32,
    pub(super) pair_count: u8,
    pub(super) phase: f32,
    pub(super) idle_time: f32,
    pub(super) com_y: f32,
    pub(super) com_y_vel: f32,
    pub(super) com_pitch: f32,
    pub(super) com_pitch_vel: f32,
    pub(super) com_roll: f32,
    pub(super) com_roll_vel: f32,
}

/// Biological phase offsets `φ in [0, 1)` across biped, diagonal-trot quadruped, alternating-tripod
/// hexapod, and metachronal-wave arachnid body plans.
pub(super) fn canonical_phase_offset(pair_count: u8, pair_index: u8, side: Side) -> f32 {
    let is_right = side == Side::Right;
    match pair_count {
        1 => {
            if is_right {
                0.5
            } else {
                0.0
            }
        }
        2 => match (pair_index, is_right) {
            (0, false) => 0.00,
            (1, true) => 0.04,
            (0, true) => 0.50,
            _ => 0.54,
        },
        3 => {
            let parity = (pair_index + u8::from(is_right)) & 1;
            if parity == 0 { 0.0 } else { 0.5 }
        }
        _ => {
            let base = (pair_index as f32) * 0.25;
            (base + if is_right { 0.5 } else { 0.0 }).fract()
        }
    }
}

#[derive(Clone, Copy)]
struct GaitParams {
    froude: f32,
    stride_len: f32,
    duty: f32,
    step_lift: f32,
    stance_time: f32,
    vel_world: Vec3,
}

#[derive(Clone, Copy, Default)]
struct FootSupport {
    sum_w: f32,
    sum_foot_y: f32,
    front_y_sum: f32,
    front_w: f32,
    back_y_sum: f32,
    back_w: f32,
    left_y_sum: f32,
    left_w: f32,
    right_y_sum: f32,
    right_w: f32,
}

impl FootSupport {
    fn record(&mut self, limb: &LimbChain, pair_count: u8, ground_at_foot: f32, w: f32) {
        self.sum_w += w;
        self.sum_foot_y += ground_at_foot * w;
        if pair_count >= 2 {
            if limb.pair_index == 0 {
                self.front_y_sum += ground_at_foot * w;
                self.front_w += w;
            } else if limb.pair_index + 1 == pair_count {
                self.back_y_sum += ground_at_foot * w;
                self.back_w += w;
            }
        }
        match limb.side {
            Side::Left => {
                self.left_y_sum += ground_at_foot * w;
                self.left_w += w;
            }
            Side::Right => {
                self.right_y_sum += ground_at_foot * w;
                self.right_w += w;
            }
        }
    }
}

fn compute_gait_params(
    c: &mut MultiLegRuntime,
    dt: f32,
    speed: f32,
    position: Vec3,
    prev_position: Vec3,
    fwd_world: Vec3,
    has_stepped: bool,
) -> GaitParams {
    let froude = (speed / (9.81 * c.leg_reach).sqrt().max(0.4)).clamp(0.0, 2.2);
    let stride_len = (c.leg_reach * (0.58 + 0.42 * froude)).max(0.18);
    let duty = if speed < 0.04 {
        1.0
    } else {
        (0.70 - 0.14 * froude).clamp(0.48, 0.76)
    };
    let cadence = if speed < 0.04 {
        0.0
    } else {
        (speed / stride_len).clamp(0.35, 3.8)
    };
    c.phase = (c.phase + cadence * dt).fract();

    let step_lift = (c.leg_reach * (0.14 + 0.10 * froude.min(1.2))).clamp(0.04, 0.28);
    let vel_world = if dt > 1e-4 && has_stepped {
        let raw_v = (position - prev_position) / dt;
        if raw_v.length_squared() > 1e-4 {
            Vec3::new(raw_v.x, 0.0, raw_v.z)
        } else {
            fwd_world * speed
        }
    } else {
        fwd_world * speed
    };
    let stance_time = if cadence > 1e-3 { duty / cadence } else { 0.0 };
    GaitParams {
        froude,
        stride_len,
        duty,
        step_lift,
        stance_time,
        vel_world,
    }
}

#[derive(Clone, Copy)]
struct StepCtx {
    dt: f32,
    speed: f32,
    position: Vec3,
    root_rot: Quat,
    fwd_world: Vec3,
    base_ground_y: f32,
    has_stepped: bool,
}

fn step_single_foot(
    limb: &LimbChain,
    foot: &mut FootState,
    phase: f32,
    gait: GaitParams,
    ctx: StepCtx,
    ground_height: &impl Fn(f32, f32) -> f32,
) {
    let rest_world_xz =
        Vec3::new(ctx.position.x, 0.0, ctx.position.z) + ctx.root_rot * limb.rest_foot_offset;
    let rest_ground_y = sanitize_y(
        ground_height(rest_world_xz.x, rest_world_xz.z),
        ctx.base_ground_y,
    ) + limb.foot_height;
    let ideal_rest = Vec3::new(rest_world_xz.x, rest_ground_y, rest_world_xz.z);

    if !foot.initialized || !ctx.has_stepped {
        foot.planted_world = ideal_rest;
        foot.swing_start_world = ideal_rest;
        foot.swing_target_world = ideal_rest;
        foot.current_world = ideal_rest;
        foot.in_swing = false;
        foot.initialized = true;
    }

    let leg_phase = (phase + foot.phase_offset).fract();
    let want_swing = gait.duty < 0.999 && leg_phase >= gait.duty;

    if want_swing {
        let u = ((leg_phase - gait.duty) / (1.0 - gait.duty).max(1e-4)).clamp(0.0, 1.0);
        if !foot.in_swing {
            foot.in_swing = true;
            foot.swing_start_world = foot.current_world;
        }
        let pred_xz = rest_world_xz + gait.vel_world * (0.48 * gait.stance_time);
        let pred_y =
            sanitize_y(ground_height(pred_xz.x, pred_xz.z), ctx.base_ground_y) + limb.foot_height;
        foot.swing_target_world = Vec3::new(pred_xz.x, pred_y, pred_xz.z);

        let s_u = u * u * (3.0 - 2.0 * u);
        let horiz = foot.swing_start_world.lerp(foot.swing_target_world, s_u);
        let base_y =
            foot.swing_start_world.y + (foot.swing_target_world.y - foot.swing_start_world.y) * u;
        let mid_ground =
            sanitize_y(ground_height(horiz.x, horiz.z), ctx.base_ground_y) + limb.foot_height;
        let step_over = (mid_ground - base_y).max(0.0);
        let arc_y = base_y + 4.0 * u * (1.0 - u) * (gait.step_lift + step_over * 0.85);
        foot.current_world = Vec3::new(horiz.x, arc_y, horiz.z);
    } else {
        if foot.in_swing {
            foot.in_swing = false;
            foot.planted_world = Vec3::new(
                foot.swing_target_world.x,
                sanitize_y(
                    ground_height(foot.swing_target_world.x, foot.swing_target_world.z),
                    ctx.base_ground_y,
                ) + limb.foot_height,
                foot.swing_target_world.z,
            );
        } else if ctx.speed < 0.04
            && foot.planted_world.distance(ideal_rest) > gait.stride_len * 0.65
        {
            foot.planted_world = ideal_rest;
        } else {
            foot.planted_world.y = sanitize_y(
                ground_height(foot.planted_world.x, foot.planted_world.z),
                ctx.base_ground_y,
            ) + limb.foot_height;
        }
        foot.current_world = foot.planted_world;
    }
}

fn update_com_leveling(
    c: &mut MultiLegRuntime,
    gait: GaitParams,
    support: FootSupport,
    ctx: StepCtx,
    ground_height: &impl Fn(f32, f32) -> f32,
) -> f32 {
    let mean_ground_y = if support.sum_w > 1e-4 {
        support.sum_foot_y / support.sum_w
    } else {
        ctx.base_ground_y
    };
    let gait_bob = if ctx.speed > 0.04 {
        (c.phase * std::f32::consts::TAU * 2.0).cos() * (0.014 * c.leg_reach * gait.froude.min(1.3))
    } else {
        (c.idle_time * 2.1).sin() * (0.008 * c.leg_reach)
    };
    let crouch = (0.025 * c.leg_reach * gait.froude.min(1.2)).min(0.05);
    let target_y = mean_ground_y + gait_bob - crouch;

    let target_pitch = if c.pair_count >= 2 && support.front_w > 1e-4 && support.back_w > 1e-4 {
        let fy = support.front_y_sum / support.front_w;
        let by = support.back_y_sum / support.back_w;
        let span_z = (c.limbs.first().map_or(0.4, |l| l.rest_foot_offset.z)
            - c.limbs.last().map_or(-0.4, |l| l.rest_foot_offset.z))
        .abs()
        .max(0.25);
        (-((fy - by) / span_z).atan()).clamp(-0.42, 0.42)
    } else {
        let ahead = ctx.position + ctx.fwd_world * 0.35;
        let behind = ctx.position - ctx.fwd_world * 0.35;
        let grade = sanitize_y(ground_height(ahead.x, ahead.z), ctx.base_ground_y)
            - sanitize_y(ground_height(behind.x, behind.z), ctx.base_ground_y);
        (0.08 * gait.froude.min(1.3) - (grade / 0.70).atan() * 0.35).clamp(-0.32, 0.35)
    };

    let target_roll = if support.left_w > 1e-4 && support.right_w > 1e-4 {
        let ly = support.left_y_sum / support.left_w;
        let ry = support.right_y_sum / support.right_w;
        let span_x = c
            .limbs
            .first()
            .map_or(0.4, |l| l.rest_foot_offset.x.abs() * 2.0)
            .max(0.25);
        (((ly - ry) / span_x).atan() * 0.55).clamp(-0.28, 0.28)
    } else {
        0.0
    };

    if !ctx.has_stepped || ctx.dt <= 0.0 {
        c.com_y = target_y;
        c.com_pitch = target_pitch;
        c.com_roll = target_roll;
        c.com_y_vel = 0.0;
        c.com_pitch_vel = 0.0;
        c.com_roll_vel = 0.0;
    } else {
        smooth_spring(&mut c.com_y, &mut c.com_y_vel, target_y, 0.065, ctx.dt);
        smooth_spring(
            &mut c.com_pitch,
            &mut c.com_pitch_vel,
            target_pitch,
            0.085,
            ctx.dt,
        );
        smooth_spring(
            &mut c.com_roll,
            &mut c.com_roll_vel,
            target_roll,
            0.085,
            ctx.dt,
        );
    }
    mean_ground_y
}

fn apply_body_secondary_motion(
    c: &mut MultiLegRuntime,
    root_rot: Quat,
    position: Vec3,
    speed: f32,
    froude: f32,
) {
    c.local_pose.reset_to_bind(&c.rig);
    let sway_yaw = if speed > 0.04 {
        (c.phase * std::f32::consts::TAU).sin() * 0.045
    } else {
        0.0
    };
    let body_rot = root_rot
        * Quat::from_euler(EulerRot::YXZ, sway_yaw, c.com_pitch, c.com_roll)
        * c.bind_pelvis.rotation;
    let pelvis_world_pos =
        Vec3::new(position.x, c.com_y, position.z) + root_rot * c.bind_pelvis.position;
    c.local_pose.set(
        0,
        Transform {
            position: pelvis_world_pos,
            rotation: body_rot.normalize(),
            ..c.bind_pelvis
        },
    );

    let breath = (c.idle_time * 2.1).sin() * 0.022;
    for b in 1..=3 {
        if c.rig
            .bone_name(b)
            .is_some_and(|n| n.starts_with("spine") || n == "chest")
            && let Some(slot) = c.local_pose.get_mut(b)
        {
            slot.rotation = (slot.rotation
                * Quat::from_euler(EulerRot::YXZ, -sway_yaw * 0.55, breath, 0.0))
            .normalize();
        }
    }

    for &(arm_bone, side_sign) in &c.arm_shoulders {
        if let Some(slot) = c.local_pose.get_mut(arm_bone) {
            let swing = if speed > 0.04 {
                (c.phase * std::f32::consts::TAU).sin() * side_sign * (0.28 * froude.min(1.3))
            } else {
                (c.idle_time * 1.7).sin() * 0.04
            };
            slot.rotation = (slot.rotation * Quat::from_rotation_x(swing)).normalize();
        }
    }

    if let Some(tb0) = c.rig.bone_index("tail_0")
        && let Some(slot) = c.local_pose.get_mut(tb0)
    {
        let wag_freq = if speed > 0.04 {
            c.phase * std::f32::consts::TAU
        } else {
            c.idle_time * 2.6
        };
        let wag = wag_freq.sin() * if c.pair_count >= 3 { 0.08 } else { 0.16 };
        slot.rotation = (slot.rotation * Quat::from_rotation_y(wag)).normalize();
    }
}

fn clamp_pelvis_to_stance_reach(c: &mut MultiLegRuntime) {
    c.model_pose.compute_from(&c.rig, &c.local_pose);
    let mut max_excess = 0.0_f32;
    for (limb, foot) in c.limbs.iter().zip(c.feet.iter()) {
        if !foot.in_swing {
            let hip_p = c.model_pose.transform(limb.hip_bone).position;
            let ex = hip_p.distance(foot.current_world) - c.leg_reach * 0.965;
            if ex > max_excess {
                max_excess = ex;
            }
        }
    }
    if max_excess > 1e-4
        && let Some(pelvis_slot) = c.local_pose.get_mut(0)
    {
        pelvis_slot.position.y -= max_excess.min(c.leg_reach * 0.35);
        c.model_pose.compute_from(&c.rig, &c.local_pose);
    }
}

fn solve_leg_ik(c: &mut MultiLegRuntime, fwd_world: Vec3, right_world: Vec3) {
    for (limb, foot) in c.limbs.iter().zip(c.feet.iter()) {
        let hip_p = c.model_pose.transform(limb.hip_bone).position;
        let side_sign = if limb.side == Side::Left { -1.0 } else { 1.0 };
        let pole_dir = if limb.lateral_pole > 0.45 {
            (right_world * (side_sign * limb.lateral_pole)
                + Vec3::Y * 0.88
                + fwd_world * (limb.bend_sign * 0.25))
                .normalize_or(Vec3::Y)
        } else {
            (fwd_world * limb.bend_sign
                + right_world * (side_sign * limb.lateral_pole)
                + Vec3::Y * 0.15)
                .normalize_or(fwd_world)
        };
        let pole_target = hip_p + pole_dir * (c.leg_reach * 1.25);
        let ik = TwoBoneIkConfig::new(
            limb.hip_bone,
            limb.knee_bone,
            limb.foot_bone,
            foot.current_world,
            pole_target,
        )
        .with_soft_extension(0.025 * c.leg_reach);
        let _ = solve_two_bone_ik(&c.rig, &mut c.local_pose, &mut c.model_pose, &ik);
    }
}

fn solve_head_look_at(c: &mut MultiLegRuntime, look_at: Option<Vec3>) {
    let (Some(target), false) = (look_at, c.head_bones.is_empty()) else {
        return;
    };
    let mut chain = [LookAtBone::new(0, 0.0, 0.0, 0.0); 6];
    let count = c.head_bones.len().min(6);
    for (i, &bone) in c.head_bones.iter().take(count).enumerate() {
        let frac = (i + 1) as f32 / (count as f32);
        chain[i] = LookAtBone::new(bone, frac, 0.32 + 0.28 * frac, 0.22 + 0.22 * frac);
    }
    solve_look_at_chain(
        &c.rig,
        &mut c.local_pose,
        &mut c.model_pose,
        &chain[..count],
        target,
        &LookAtConfig::new().with_weight(0.85),
    );
}

fn step_tail_spring(
    c: &mut MultiLegRuntime,
    dt: f32,
    position: Vec3,
    prev_position: Vec3,
    mean_ground_y: f32,
    has_stepped: bool,
) {
    let Some(spring) = &mut c.tail_spring else {
        return;
    };
    if has_stepped {
        let delta = position - prev_position;
        if delta.length_squared() > 1e-10 {
            spring.apply_character_displacement(delta);
        }
    }
    let ground_col = SpringBoneCollider::sphere(
        Vec3::new(position.x, mean_ground_y - 1.85, position.z),
        1.90,
    );
    spring.step(
        dt,
        &c.rig,
        &mut c.local_pose,
        &mut c.model_pose,
        &[ground_col],
    );
}

pub(super) fn step_multileg_creature(
    c: &mut MultiLegRuntime,
    dt: f32,
    speed: f32,
    position: Vec3,
    prev_position: Vec3,
    yaw: f32,
    look_at: Option<Vec3>,
    has_stepped: bool,
    ground_height: &impl Fn(f32, f32) -> f32,
) {
    c.idle_time += dt;
    let root_rot = Quat::from_rotation_y(yaw);
    let fwd_world = root_rot * Vec3::Z;
    let right_world = root_rot * Vec3::X;
    let base_ground_y = sanitize_y(ground_height(position.x, position.z), position.y);

    let ctx = StepCtx {
        dt,
        speed,
        position,
        root_rot,
        fwd_world,
        base_ground_y,
        has_stepped,
    };

    // 1. Embodiment-scaling stride length, cadence, and duty factor (Alexander Froude similarity).
    let gait = compute_gait_params(
        c,
        dt,
        speed,
        position,
        prev_position,
        fwd_world,
        has_stepped,
    );

    // 2. Update each leg's world-anchored footstep state & parabolic swing trajectory.
    let mut support = FootSupport::default();
    let phase = c.phase;
    let pair_count = c.pair_count;
    for (limb, foot) in c.limbs.iter().zip(c.feet.iter_mut()) {
        step_single_foot(limb, foot, phase, gait, ctx, ground_height);
        let w = if foot.in_swing { 0.35 } else { 1.0 };
        support.record(limb, pair_count, foot.current_world.y - limb.foot_height, w);
    }

    // 3. Center-of-Mass (CoM) Support-Polygon Body Leveling & secondary motion.
    let mean_ground_y = update_com_leveling(c, gait, support, ctx, ground_height);
    apply_body_secondary_motion(c, root_rot, position, speed, gait.froude);
    clamp_pelvis_to_stance_reach(c);

    // 4. Analytical Two-Bone IK per leg.
    solve_leg_ik(c, fwd_world, right_world);

    // 5. Distributed Neck/Head Look-At IK.
    solve_head_look_at(c, look_at);

    // 6. Tail Spring-Bone Secondary Physics.
    step_tail_spring(c, dt, position, prev_position, mean_ground_y, has_stepped);
}

#[inline]
fn smooth_spring(val: &mut f32, vel: &mut f32, target: f32, half_life: f32, dt: f32) {
    let y = std::f32::consts::LN_2 / half_life.max(1e-4);
    let j0 = *val - target;
    let j1 = *vel + j0 * y;
    let eydt = (-y * dt).exp();
    *val = target + eydt * (j0 + j1 * dt);
    *vel = eydt * (*vel - j1 * y * dt);
}

#[inline]
fn sanitize_y(y: f32, fallback: f32) -> f32 {
    if y.is_finite() { y } else { fallback }
}
