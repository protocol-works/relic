//! Monotone Steffen cubic Hermite spline, cubic Bezier solver, and pose-channel packing for
//! [`super::ClipBuilder`].

use glam::Vec3;

use super::Ease;
use crate::hand_pose::HandPose;
use crate::humanoid::Side;
use crate::pose_builder::{ArmPose, LegPose, PoseBuilder};

pub(super) const POSE_CHANNEL_COUNT: usize = 52;

#[derive(Clone, Copy, Debug)]
pub(super) struct RawKey {
    pub(super) norm_t: f32,
    pub(super) ease: Ease,
    pub(super) channels: [f32; POSE_CHANNEL_COUNT],
    pub(super) clamp_anatomy: bool,
}

pub(super) fn compute_steffen_tangents(
    keys: &[RawKey],
    looping: bool,
) -> Vec<[f32; POSE_CHANNEL_COUNT]> {
    let n = keys.len();
    let mut tangents = vec![[0.0; POSE_CHANNEL_COUNT]; n];
    if n <= 1 {
        return tangents;
    }

    for (i, tan_row) in tangents.iter_mut().enumerate() {
        if !looping && (i == 0 || i == n - 1) {
            let (i0, i1) = if i == 0 { (0, 1) } else { (n - 2, n - 1) };
            let h = (keys[i1].norm_t - keys[i0].norm_t).max(1e-5);
            for (slot, (&v1, &v0)) in tan_row
                .iter_mut()
                .zip(keys[i1].channels.iter().zip(keys[i0].channels.iter()))
            {
                *slot = (v1 - v0) / h;
            }
            continue;
        }

        let prev = if i == 0 { n - 1 } else { i - 1 };
        let next = if i + 1 == n { 0 } else { i + 1 };
        let h_prev = if i == 0 {
            (keys[0].norm_t + 1.0 - keys[prev].norm_t).max(1e-5)
        } else {
            (keys[i].norm_t - keys[prev].norm_t).max(1e-5)
        };
        let h_next = if i + 1 == n {
            (keys[0].norm_t + 1.0 - keys[i].norm_t).max(1e-5)
        } else {
            (keys[next].norm_t - keys[i].norm_t).max(1e-5)
        };

        for (c, slot) in tan_row.iter_mut().enumerate() {
            let s_prev = (keys[i].channels[c] - keys[prev].channels[c]) / h_prev;
            let s_next = (keys[next].channels[c] - keys[i].channels[c]) / h_next;
            if s_prev * s_next <= 0.0 {
                *slot = 0.0;
            } else {
                let p = (s_prev * h_next + s_next * h_prev) / (h_prev + h_next);
                let bound = 2.0 * s_prev.abs().min(s_next.abs());
                *slot = s_prev.signum() * p.abs().min(bound);
            }
        }
    }
    tangents
}

pub(super) fn sample_channels(
    u: f32,
    looping: bool,
    keys: &[RawKey],
    tangents: &[[f32; POSE_CHANNEL_COUNT]],
) -> [f32; POSE_CHANNEL_COUNT] {
    let n = keys.len();
    if n == 0 {
        return [0.0; POSE_CHANNEL_COUNT];
    }
    if n == 1 {
        return keys[0].channels;
    }

    if !looping {
        if u <= keys[0].norm_t {
            return keys[0].channels;
        }
        if u >= keys[n - 1].norm_t {
            return keys[n - 1].channels;
        }
        let idx = keys.partition_point(|k| k.norm_t <= u);
        let i0 = idx.saturating_sub(1);
        let i1 = idx.min(n - 1);
        let h = (keys[i1].norm_t - keys[i0].norm_t).max(1e-6);
        let s = ((u - keys[i0].norm_t) / h).clamp(0.0, 1.0);
        return interp_segment(i0, i1, h, s, keys, tangents);
    }

    let u_wrap = u.rem_euclid(1.0);
    let first_t = keys[0].norm_t;
    let last_t = keys[n - 1].norm_t;
    let (i0, i1, h, s) = if u_wrap < first_t {
        let span = (first_t + 1.0 - last_t).max(1e-6);
        let local = ((u_wrap + 1.0 - last_t) / span).clamp(0.0, 1.0);
        (n - 1, 0, span, local)
    } else if u_wrap >= last_t {
        let span = (first_t + 1.0 - last_t).max(1e-6);
        let local = ((u_wrap - last_t) / span).clamp(0.0, 1.0);
        (n - 1, 0, span, local)
    } else {
        let idx = keys.partition_point(|k| k.norm_t <= u_wrap);
        let a = idx.saturating_sub(1);
        let b = idx.min(n - 1);
        let span = (keys[b].norm_t - keys[a].norm_t).max(1e-6);
        let local = ((u_wrap - keys[a].norm_t) / span).clamp(0.0, 1.0);
        (a, b, span, local)
    };
    interp_segment(i0, i1, h, s, keys, tangents)
}

#[inline]
fn interp_segment(
    i0: usize,
    i1: usize,
    h: f32,
    s: f32,
    keys: &[RawKey],
    tangents: &[[f32; POSE_CHANNEL_COUNT]],
) -> [f32; POSE_CHANNEL_COUNT] {
    let mut out = [0.0; POSE_CHANNEL_COUNT];
    let target_ease = keys[i1].ease;
    if target_ease == Ease::Smooth {
        let s2 = s * s;
        let s3 = s2 * s;
        let h00 = 2.0 * s3 - 3.0 * s2 + 1.0;
        let h10 = (s3 - 2.0 * s2 + s) * h;
        let h01 = -2.0 * s3 + 3.0 * s2;
        let h11 = (s3 - s2) * h;
        for (c, slot) in out.iter_mut().enumerate() {
            *slot = keys[i0].channels[c] * h00
                + tangents[i0][c] * h10
                + keys[i1].channels[c] * h01
                + tangents[i1][c] * h11;
        }
    } else {
        let w = target_ease.eval(s);
        for (c, slot) in out.iter_mut().enumerate() {
            let a = keys[i0].channels[c];
            let b = keys[i1].channels[c];
            *slot = a + (b - a) * w;
        }
    }
    out
}

pub(super) fn eval_cubic_bezier(x1: f32, y1: f32, x2: f32, y2: f32, target_x: f32) -> f32 {
    let cx1 = if x1.is_finite() {
        x1.clamp(0.0, 1.0)
    } else {
        0.5
    };
    let cx2 = if x2.is_finite() {
        x2.clamp(0.0, 1.0)
    } else {
        0.5
    };
    let cy1 = if y1.is_finite() { y1 } else { 0.0 };
    let cy2 = if y2.is_finite() { y2 } else { 1.0 };

    let sample_b = |u: f32, p1: f32, p2: f32| -> f32 {
        let inv = 1.0 - u;
        3.0 * inv * inv * u * p1 + 3.0 * inv * u * u * p2 + u * u * u
    };
    let sample_db = |u: f32, p1: f32, p2: f32| -> f32 {
        let inv = 1.0 - u;
        3.0 * inv * inv * p1 + 6.0 * inv * u * (p2 - p1) + 3.0 * u * u * (1.0 - p2)
    };

    let mut lo = 0.0_f32;
    let mut hi = 1.0_f32;
    let mut u = target_x;
    for _ in 0..8 {
        let x = sample_b(u, cx1, cx2);
        let err = x - target_x;
        if err.abs() <= 1e-6 {
            break;
        }
        if err < 0.0 {
            lo = u;
        } else {
            hi = u;
        }
        let dx = sample_db(u, cx1, cx2);
        if dx.abs() > 1e-5 {
            let next = u - err / dx;
            u = if next > lo && next < hi {
                next
            } else {
                0.5 * (lo + hi)
            };
        } else {
            u = 0.5 * (lo + hi);
        }
    }
    sample_b(u, cy1, cy2)
}

pub(super) fn pack_pose_channels(p: &PoseBuilder<'_>) -> [f32; POSE_CHANNEL_COUNT] {
    let [left, right] = p.hands;
    [
        p.hips_offset.x,
        p.hips_offset.y,
        p.hips_offset.z,
        p.hips_sway_deg,
        p.hips_twist_deg,
        p.pelvis_tilt_deg,
        p.lean_forward_deg,
        p.lean_side_deg,
        p.chest_twist_deg,
        p.head_yaw_deg,
        p.head_pitch_deg,
        p.head_tilt_deg,
        p.left_leg.hip_swing_deg,
        p.left_leg.hip_abduct_deg,
        p.left_leg.knee_bend_deg,
        p.left_leg.ankle_pitch_deg,
        p.right_leg.hip_swing_deg,
        p.right_leg.hip_abduct_deg,
        p.right_leg.knee_bend_deg,
        p.right_leg.ankle_pitch_deg,
        p.left_arm.shoulder_swing_deg,
        p.left_arm.shoulder_raise_deg,
        p.left_arm.elbow_bend_deg,
        p.left_arm.forearm_twist_deg,
        p.left_arm.wrist_pitch_deg,
        p.right_arm.shoulder_swing_deg,
        p.right_arm.shoulder_raise_deg,
        p.right_arm.elbow_bend_deg,
        p.right_arm.forearm_twist_deg,
        p.right_arm.wrist_pitch_deg,
        p.left_hip_twist_deg,
        p.right_hip_twist_deg,
        p.left_shoulder_twist_deg,
        p.right_shoulder_twist_deg,
        p.left_wrist_roll_deg,
        p.right_wrist_roll_deg,
        p.toe_bend_deg[0],
        p.toe_bend_deg[1],
        p.shoulder_lift_deg[0],
        p.shoulder_lift_deg[1],
        left.curl[0],
        left.curl[1],
        left.curl[2],
        left.curl[3],
        left.curl[4],
        left.spread_deg,
        right.curl[0],
        right.curl[1],
        right.curl[2],
        right.curl[3],
        right.curl[4],
        right.spread_deg,
    ]
}

pub(super) fn unpack_pose_channels(
    ch: &[f32; POSE_CHANNEL_COUNT],
    clamp: bool,
) -> PoseBuilder<'static> {
    let mut b = PoseBuilder::detached()
        .hips_offset(Vec3::new(ch[0], ch[1], ch[2]))
        .hips_sway_deg(ch[3])
        .hips_twist_deg(ch[4])
        .pelvis_tilt_deg(ch[5])
        .lean_forward_deg(ch[6])
        .lean_side_deg(ch[7])
        .chest_twist_deg(ch[8])
        .head_look_deg(ch[9], ch[10], ch[11])
        .leg(
            Side::Left,
            LegPose {
                hip_swing_deg: ch[12],
                hip_abduct_deg: ch[13],
                knee_bend_deg: ch[14],
                ankle_pitch_deg: ch[15],
            },
        )
        .leg(
            Side::Right,
            LegPose {
                hip_swing_deg: ch[16],
                hip_abduct_deg: ch[17],
                knee_bend_deg: ch[18],
                ankle_pitch_deg: ch[19],
            },
        )
        .arm(
            Side::Left,
            ArmPose {
                shoulder_swing_deg: ch[20],
                shoulder_raise_deg: ch[21],
                elbow_bend_deg: ch[22],
                forearm_twist_deg: ch[23],
                wrist_pitch_deg: ch[24],
            },
        )
        .arm(
            Side::Right,
            ArmPose {
                shoulder_swing_deg: ch[25],
                shoulder_raise_deg: ch[26],
                elbow_bend_deg: ch[27],
                forearm_twist_deg: ch[28],
                wrist_pitch_deg: ch[29],
            },
        )
        .hip_twist_deg(Side::Left, ch[30])
        .hip_twist_deg(Side::Right, ch[31])
        .shoulder_twist_deg(Side::Left, ch[32])
        .shoulder_twist_deg(Side::Right, ch[33])
        .wrist_roll_deg(Side::Left, ch[34])
        .wrist_roll_deg(Side::Right, ch[35])
        .toe_bend_deg(Side::Left, ch[36])
        .toe_bend_deg(Side::Right, ch[37])
        .shoulder_lift_deg(Side::Left, ch[38])
        .shoulder_lift_deg(Side::Right, ch[39])
        .hand(Side::Left, unpack_hand(ch, 40))
        .hand(Side::Right, unpack_hand(ch, 46));
    if clamp {
        b = b.clamped();
    }
    b
}

fn unpack_hand(ch: &[f32; POSE_CHANNEL_COUNT], at: usize) -> HandPose {
    HandPose {
        curl: std::array::from_fn(|i| ch[at + i]),
        spread_deg: ch[at + 5],
    }
}
