//! Deterministic quaternion, swing-twist, cone-clamping, and critically-damped spring math.

use glam::{Mat4, Quat, Vec2, Vec3};
use relic_core::Transform;

/// Critically-damped natural frequency multiplier `u` solving `(1 + u) * exp(-u) = 0.5`,
/// so an offset decaying from rest reaches exact `0.5 * x0` at `t = half_life`.
const CRITICALLY_DAMPED_HALF_LIFE_OMEGA: f32 = 1.678_347;

/// Safely normalizes `q`, falling back to [`Quat::IDENTITY`] when degenerate or non-finite.
#[inline]
pub fn safe_normalize_quat(q: Quat) -> Quat {
    let len_sq = q.length_squared();
    if len_sq.is_finite() && len_sq > 1e-12 {
        q / len_sq.sqrt()
    } else {
        Quat::IDENTITY
    }
}

/// Ensures `q` lies in the positive `w >= 0` hemisphere (shortest arc from [`Quat::IDENTITY`]).
#[inline]
pub fn quat_abs(q: Quat) -> Quat {
    let n = safe_normalize_quat(q);
    if n.w < 0.0 { -n } else { n }
}

/// Shortest-arc spherical linear interpolation between unit quaternions `a` and `b`.
#[inline]
pub fn quat_slerp_shortest(a: Quat, b: Quat, t: f32) -> Quat {
    let na = safe_normalize_quat(a);
    let mut nb = safe_normalize_quat(b);
    if na.dot(nb) < 0.0 {
        nb = -nb;
    }
    safe_normalize_quat(na.slerp(nb, t.clamp(0.0, 1.0)))
}

/// Converts a unit quaternion into a scaled axis-angle vector `axis * angle` (`angle` in `[0, pi]`).
#[inline]
pub fn quat_to_scaled_angle_axis(q: Quat) -> Vec3 {
    let pos = quat_abs(q);
    let v = Vec3::new(pos.x, pos.y, pos.z);
    let sin_half = v.length();
    if sin_half < 1e-6 {
        // First-order Taylor approximation: sin(theta/2) ~ theta/2 => angle * axis ~ 2 * v.
        v * 2.0
    } else {
        let half_angle = sin_half.atan2(pos.w.max(0.0));
        v * ((2.0 * half_angle) / sin_half)
    }
}

/// Like [`quat_to_scaled_angle_axis`], but goes the way round that `q` stands for: a negative `w`
/// gives an angle beyond half a turn.
#[inline]
pub(crate) fn quat_log(q: Quat) -> Vec3 {
    let v = Vec3::new(q.x, q.y, q.z);
    let sin_half = v.length();
    if sin_half < 1e-6 {
        v * 2.0
    } else {
        v * (2.0 * sin_half.atan2(q.w) / sin_half)
    }
}

/// Converts a scaled axis-angle vector `axis * angle` (in radians) back into a unit [`Quat`].
#[inline]
pub fn quat_from_scaled_angle_axis(scaled: Vec3) -> Quat {
    if !scaled.is_finite() {
        return Quat::IDENTITY;
    }
    let angle_sq = scaled.length_squared();
    if angle_sq < 1e-10 {
        // Taylor expansion around 0 avoids division by near-zero angle.
        let half = scaled * 0.5;
        safe_normalize_quat(Quat::from_xyzw(
            half.x,
            half.y,
            half.z,
            1.0 - 0.125 * angle_sq,
        ))
    } else {
        let angle = angle_sq.sqrt();
        let half = 0.5 * angle;
        let k = half.sin() / angle;
        safe_normalize_quat(Quat::from_xyzw(
            scaled.x * k,
            scaled.y * k,
            scaled.z * k,
            half.cos(),
        ))
    }
}

/// Decomposes `q` into `(swing, twist)` around unit `twist_axis` such that `q = swing * twist`,
/// `twist`'s rotation axis is parallel to `twist_axis`, and `swing`'s axis is orthogonal to it.
#[inline]
pub fn swing_twist_decomposition(q: Quat, twist_axis: Vec3) -> (Quat, Quat) {
    let nq = safe_normalize_quat(q);
    let axis = twist_axis.try_normalize().unwrap_or(Vec3::Y);
    let q_vec = Vec3::new(nq.x, nq.y, nq.z);
    let proj = axis * q_vec.dot(axis);
    let twist_raw = Quat::from_xyzw(proj.x, proj.y, proj.z, nq.w);
    let twist_len_sq = twist_raw.length_squared();
    if twist_len_sq <= 1e-12 {
        // Pure 180-degree swing perpendicular to `axis`: zero twist.
        return (nq, Quat::IDENTITY);
    }
    let twist = quat_abs(twist_raw / twist_len_sq.sqrt());
    let swing = safe_normalize_quat(nq * twist.conjugate());
    (swing, twist)
}

/// Clamps unit direction `dir` so its angle from unit `reference_dir` does not exceed `max_angle`
/// radians (`>= 0.0`).
#[inline]
pub fn clamp_dir_to_cone(dir: Vec3, reference_dir: Vec3, max_angle: f32) -> Vec3 {
    let ref_n = reference_dir.try_normalize().unwrap_or(Vec3::Y);
    let dir_n = dir.try_normalize().unwrap_or(ref_n);
    let clamped_max = max_angle.clamp(0.0, std::f32::consts::PI);
    let cos_angle = ref_n.dot(dir_n).clamp(-1.0, 1.0);
    let angle = cos_angle.acos();
    if angle <= clamped_max || angle <= 1e-6 {
        return dir_n;
    }
    let rot_axis = ref_n
        .cross(dir_n)
        .try_normalize()
        .unwrap_or_else(|| any_orthogonal_unit(ref_n));
    (Quat::from_axis_angle(rot_axis, clamped_max) * ref_n)
        .try_normalize()
        .unwrap_or(ref_n)
}

/// Returns a deterministic unit vector orthogonal to unit vector `n`.
#[inline]
pub fn any_orthogonal_unit(n: Vec3) -> Vec3 {
    let helper = if n.x.abs() < 0.8 { Vec3::X } else { Vec3::Y };
    n.cross(helper).try_normalize().unwrap_or(Vec3::Z)
}

/// Analytically decays a 1D critically-damped spring `(x, v)` toward `(0, 0)` over `dt` seconds.
///
/// Exact closed-form solution to `x'' + 2*w*x' + w^2*x = 0`, making integration step-size invariant.
#[inline]
pub fn decay_spring_damper_exact_f32(x: f32, v: f32, half_life: f32, dt: f32) -> (f32, f32) {
    if !dt.is_finite() || dt <= 0.0 {
        return (x, v);
    }
    if !half_life.is_finite() || half_life <= 1e-5 {
        return (0.0, 0.0);
    }
    let w = CRITICALLY_DAMPED_HALF_LIFE_OMEGA / half_life;
    let j1 = v + x * w;
    let e = (-w * dt).exp();
    let x_next = e * (x + j1 * dt);
    let v_next = e * (v - j1 * w * dt);
    (x_next, v_next)
}

/// Analytically decays a 3D critically-damped spring `(x, v)` toward `(0, 0)` over `dt` seconds.
#[inline]
pub fn decay_spring_damper_exact_vec3(x: Vec3, v: Vec3, half_life: f32, dt: f32) -> (Vec3, Vec3) {
    if !dt.is_finite() || dt <= 0.0 {
        return (x, v);
    }
    if !half_life.is_finite() || half_life <= 1e-5 {
        return (Vec3::ZERO, Vec3::ZERO);
    }
    let w = CRITICALLY_DAMPED_HALF_LIFE_OMEGA / half_life;
    let j1 = v + x * w;
    let e = (-w * dt).exp();
    let x_next = e * (x + j1 * dt);
    let v_next = e * (v - j1 * w * dt);
    (x_next, v_next)
}

/// Analytically steps a 2D critically-damped spring `(x, v)` toward `goal` over `dt` seconds.
#[inline]
pub fn spring_damper_exact_vec2(
    x: Vec2,
    v: Vec2,
    goal: Vec2,
    half_life: f32,
    dt: f32,
) -> (Vec2, Vec2) {
    if !dt.is_finite() || dt <= 0.0 {
        return (x, v);
    }
    if !half_life.is_finite() || half_life <= 1e-5 {
        return (goal, Vec2::ZERO);
    }
    let w = CRITICALLY_DAMPED_HALF_LIFE_OMEGA / half_life;
    let j0 = x - goal;
    let j1 = v + j0 * w;
    let e = (-w * dt).exp();
    let x_next = goal + e * (j0 + j1 * dt);
    let v_next = e * (v - j1 * w * dt);
    (x_next, v_next)
}

/// Wraps an angle difference `target - current` into `[-pi, pi]`.
#[inline]
pub fn wrap_angle_pi(angle: f32) -> f32 {
    let two_pi = std::f32::consts::TAU;
    (angle + std::f32::consts::PI).rem_euclid(two_pi) - std::f32::consts::PI
}

/// Safely decomposes an affine TRS matrix into a [`Transform`], returning [`Transform::IDENTITY`]
/// when singular or non-finite.
#[inline]
pub fn decompose_mat4_to_transform(m: Mat4) -> Transform {
    let det = m.determinant();
    if !det.is_finite() || det.abs() <= 1e-12 {
        return Transform::IDENTITY;
    }
    let (scale, rotation, position) = m.to_scale_rotation_translation();
    if !scale.is_finite() || !rotation.is_finite() || !position.is_finite() {
        return Transform::IDENTITY;
    }
    Transform {
        position,
        rotation: safe_normalize_quat(rotation),
        scale,
        visible: true,
    }
}
