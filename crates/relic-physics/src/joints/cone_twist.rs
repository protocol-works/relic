//! Anatomical 3-DOF ball-and-socket / swing-twist cone joint ([`ConeTwistJoint`]) solved in both
//! the projected Gauss–Seidel velocity solver and the nonlinear position solver.

use std::f32::consts::PI;

use glam::{Mat3, Mat3A, Quat, Vec3, Vec3A};

use super::{
    apply_position_impulse_raw, cached_joint_inv_inertia, integrate_quat_delta, invert_linear3_3a,
    point_to_point_mass_and_responses, solve_point_to_point_sym3,
};
use crate::body::{RigidBodyId, normalize_quat_safe};
use crate::collide::any_perpendicular_unit;
use crate::solver::{SolverMass, SolverPosBody};

/// Anatomical 3-DOF spherical ball-and-socket constraint connecting `(body_a, local_anchor_a)` and
/// `(body_b, local_anchor_b)` with optional elliptical swing-cone limits and axial twist limits.
///
/// Captures the initial attachment relative orientation when added via
/// [`crate::PhysicsWorld::add_cone_twist_joint`], locks all 3 translational anchor degrees of
/// freedom, and disables self-collision between `body_a` and `body_b` by default.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ConeTwistJoint {
    /// First (parent) attached rigid body.
    pub body_a: RigidBodyId,
    /// Pivot point in `body_a`'s local space.
    pub local_anchor_a: Vec3,
    /// Second (child) attached rigid body.
    pub body_b: RigidBodyId,
    /// Pivot point in `body_b`'s local space.
    pub local_anchor_b: Vec3,
    /// Unit primary twist axis in `body_b`'s local space (`Vec3::Y` by default for `+Y` capsules).
    pub local_twist_axis: Vec3,
    /// Optional `(swing_limit_1, swing_limit_2)` elliptical cone half-angles in radians (`0.0..=PI`)
    /// around two orthogonal axes perpendicular to `local_twist_axis`.
    pub swing_limits: Option<(f32, f32)>,
    /// Optional `(min_twist, max_twist)` axial twist limits in radians (`-PI..=PI`) around
    /// `local_twist_axis`.
    pub twist_limits: Option<(f32, f32)>,
    /// Whether `body_a` and `body_b` generate contact collisions with each other (`false` by default).
    pub collide_connected: bool,
}

impl ConeTwistJoint {
    /// Creates an unconstrained 3-DOF ball-and-socket joint (`swing_limits = None`,
    /// `twist_limits = None`, `collide_connected = false`).
    pub fn new(
        body_a: RigidBodyId,
        local_anchor_a: Vec3,
        body_b: RigidBodyId,
        local_anchor_b: Vec3,
    ) -> Self {
        Self {
            body_a,
            local_anchor_a,
            body_b,
            local_anchor_b,
            local_twist_axis: Vec3::Y,
            swing_limits: None,
            twist_limits: None,
            collide_connected: false,
        }
    }

    /// Sets the primary twist axis in `body_b`'s local space (normalized defensively).
    #[inline]
    #[must_use]
    pub fn with_twist_axis(mut self, local_twist_axis: Vec3) -> Self {
        self.local_twist_axis = local_twist_axis.normalize_or(Vec3::Y);
        self
    }

    /// Configures a symmetric circular swing cone of half-angle `max_swing_angle` in radians.
    #[inline]
    #[must_use]
    pub fn with_swing_cone(mut self, max_swing_angle: f32) -> Self {
        let clamped = max_swing_angle.abs().clamp(1e-3, PI);
        self.swing_limits = Some((clamped, clamped));
        self
    }

    /// Configures elliptical swing-cone half-angles `(swing_limit_1, swing_limit_2)` in radians.
    #[inline]
    #[must_use]
    pub fn with_swing_limits(mut self, swing_limit_1: f32, swing_limit_2: f32) -> Self {
        self.swing_limits = Some((
            swing_limit_1.abs().clamp(1e-3, PI),
            swing_limit_2.abs().clamp(1e-3, PI),
        ));
        self
    }

    /// Configures `(min_twist, max_twist)` axial twist limits in radians around `local_twist_axis`.
    #[inline]
    #[must_use]
    pub fn with_twist_limits(mut self, min_twist: f32, max_twist: f32) -> Self {
        let lo = min_twist.min(max_twist).clamp(-PI, PI);
        let hi = max_twist.max(min_twist).clamp(-PI, PI);
        self.twist_limits = Some((lo, hi));
        self
    }

    /// Configures whether the two connected bodies collide with each other.
    #[inline]
    #[must_use]
    pub fn with_collide_connected(mut self, collide_connected: bool) -> Self {
        self.collide_connected = collide_connected;
        self
    }
}

/// Captured attachment frame of a [`ConeTwistJoint`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct StoredConeTwist {
    pub(crate) spec: ConeTwistJoint,
    pub(crate) bind_rel_rot: Quat,
    pub(crate) perp_1: Vec3,
    pub(crate) perp_2: Vec3,
}

impl StoredConeTwist {
    pub(crate) fn new(mut spec: ConeTwistJoint, rot_a: Quat, rot_b: Quat) -> Self {
        let qa = normalize_quat_safe(rot_a);
        let qb = normalize_quat_safe(rot_b);
        let twist_axis = spec.local_twist_axis.normalize_or(Vec3::Y);
        spec.local_twist_axis = twist_axis;
        let bind_rel_rot = normalize_quat_safe(qa.conjugate() * qb);
        let perp_1 = any_perpendicular_unit(twist_axis);
        let perp_2 = twist_axis.cross(perp_1).normalize_or(Vec3::Z);
        Self {
            spec,
            bind_rel_rot,
            perp_1,
            perp_2,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct AngularStopSample {
    /// Unit world-space rotation axis along which `error` is measured.
    pub(crate) world_axis: Vec3,
    /// Signed angle violation (`> 0.0` = upper limit exceeded, `< 0.0` = lower limit exceeded).
    pub(crate) error: f32,
    /// `true` for an upper limit (`impulse <= 0`), `false` for a lower limit (`impulse >= 0`).
    pub(crate) is_upper: bool,
}

/// Evaluates current swing-cone and twist-angle violations for `stored` at `(rot_a, rot_b)` using
/// NaN-free `atan2` quaternion swing-twist decomposition.
pub(crate) fn evaluate_cone_twist_stops(
    stored: &StoredConeTwist,
    rot_a: Quat,
    rot_b: Quat,
) -> (Option<AngularStopSample>, Option<AngularStopSample>) {
    if stored.spec.swing_limits.is_none() && stored.spec.twist_limits.is_none() {
        return (None, None);
    }
    let rot_b_ref = normalize_quat_safe(rot_a * stored.bind_rel_rot);
    let mut q_rel = normalize_quat_safe(rot_b_ref.conjugate() * rot_b);
    if q_rel.w < 0.0 {
        q_rel = -q_rel;
    }

    let u = stored.spec.local_twist_axis;
    let v = Vec3::new(q_rel.x, q_rel.y, q_rel.z);
    let v_proj = u * v.dot(u);
    let twist_norm_sq = v_proj.length_squared() + q_rel.w * q_rel.w;
    let (q_twist, twist_angle) = if twist_norm_sq > 1e-12 {
        let inv_len = 1.0 / twist_norm_sq.sqrt();
        let mut qt = Quat::from_xyzw(
            v_proj.x * inv_len,
            v_proj.y * inv_len,
            v_proj.z * inv_len,
            q_rel.w * inv_len,
        );
        if qt.w < 0.0 {
            qt = -qt;
        }
        let sin_half = Vec3::new(qt.x, qt.y, qt.z).dot(u);
        let angle = 2.0 * sin_half.atan2(qt.w.max(0.0));
        (qt, angle)
    } else {
        (Quat::IDENTITY, 0.0)
    };

    let mut q_swing = normalize_quat_safe(q_rel * q_twist.conjugate());
    if q_swing.w < 0.0 {
        q_swing = -q_swing;
    }

    let swing_stop = stored.spec.swing_limits.and_then(|(max_s1, max_s2)| {
        let s1 = max_s1.max(1e-3);
        let s2 = max_s2.max(1e-3);
        let sv = Vec3::new(q_swing.x, q_swing.y, q_swing.z);
        let sv_len = sv.length();
        if sv_len <= 1e-7 {
            return None;
        }
        let swing_angle = 2.0 * sv_len.atan2(q_swing.w.max(0.0));
        let unit_sv = sv / sv_len;
        let a1 = unit_sv.dot(stored.perp_1) * swing_angle;
        let a2 = unit_sv.dot(stored.perp_2) * swing_angle;
        let nx = a1 / s1;
        let ny = a2 / s2;
        let ellipse_r = (nx * nx + ny * ny).sqrt();
        if ellipse_r < 1.0 {
            return None;
        }
        let factor = (1.0 - 1.0 / ellipse_r).max(0.0);
        let excess_local = stored.perp_1 * (a1 * factor) + stored.perp_2 * (a2 * factor);
        let err_mag = excess_local.length();
        let local_axis = if err_mag > 1e-6 {
            excess_local / err_mag
        } else {
            unit_sv
        };
        let world_axis = (rot_b_ref * local_axis).normalize_or(Vec3::X);
        Some(AngularStopSample {
            world_axis,
            error: err_mag,
            is_upper: true,
        })
    });

    let twist_stop = stored.spec.twist_limits.and_then(|(lo, hi)| {
        let fallback_axis = (rot_b * u).normalize_or(Vec3::Y);
        let world_axis = (rot_b_ref * u + rot_b * u).normalize_or(fallback_axis);
        if twist_angle <= lo {
            Some(AngularStopSample {
                world_axis,
                error: (twist_angle - lo).min(0.0),
                is_upper: false,
            })
        } else if twist_angle >= hi {
            Some(AngularStopSample {
                world_axis,
                error: (twist_angle - hi).max(0.0),
                is_upper: true,
            })
        } else {
            None
        }
    });

    (swing_stop, twist_stop)
}

/// Solves nonlinear position projection for a [`StoredConeTwist`] joint on flat [`SolverPosBody`] buffers.
#[inline]
pub(crate) fn solve_cone_twist_position(
    stored: &StoredConeTwist,
    slot_a: usize,
    slot_b: usize,
    inv_ma: f32,
    inv_mb: f32,
    pos_bodies: &mut [SolverPosBody],
    inertia_cache: &mut [(Quat, Mat3)],
) {
    if slot_a >= pos_bodies.len() || slot_b >= pos_bodies.len() {
        return;
    }
    let pa = pos_bodies[slot_a];
    let pb = pos_bodies[slot_b];
    let mut pos_a = pa.position;
    let mut rot_a = pa.rotation;
    let mut pos_b = pb.position;
    let mut rot_b = pb.rotation;

    // 1. Swing-cone and twist-angle nonlinear position projection.
    let (swing_stop, twist_stop) = evaluate_cone_twist_stops(stored, rot_a, rot_b);
    for stop in [swing_stop, twist_stop].into_iter().flatten() {
        if stop.error.abs() > 1e-4 {
            let inv_ia = cached_joint_inv_inertia(
                inv_ma,
                rot_a,
                pa.local_inv_inertia,
                &mut inertia_cache[slot_a],
            );
            let inv_ib = cached_joint_inv_inertia(
                inv_mb,
                rot_b,
                pb.local_inv_inertia,
                &mut inertia_cache[slot_b],
            );
            let k_ax = stop.world_axis.dot((inv_ia + inv_ib) * stop.world_axis);
            if k_ax > 1e-12 {
                let p = stop.world_axis * ((-0.65 * stop.error).clamp(-0.35, 0.35) / k_ax);
                if inv_ma > 0.0 {
                    rot_a = integrate_quat_delta(rot_a, -(inv_ia * p));
                }
                if inv_mb > 0.0 {
                    rot_b = integrate_quat_delta(rot_b, inv_ib * p);
                }
            }
        }
    }

    // 2. 3-DOF point-to-point anchor position projection solved last so world pivots remain coincident.
    let ra = rot_a * stored.spec.local_anchor_a;
    let rb = rot_b * stored.spec.local_anchor_b;
    let err_pos = (pos_b + rb) - (pos_a + ra);
    if err_pos.length_squared() > 1e-12 {
        let inv_ia = cached_joint_inv_inertia(
            inv_ma,
            rot_a,
            pa.local_inv_inertia,
            &mut inertia_cache[slot_a],
        );
        let inv_ib = cached_joint_inv_inertia(
            inv_mb,
            rot_b,
            pb.local_inv_inertia,
            &mut inertia_cache[slot_b],
        );
        let target = (-0.8 * err_pos).clamp(Vec3::splat(-0.35), Vec3::splat(0.35));
        let p_pos = solve_point_to_point_sym3(inv_ma, inv_ia, ra, inv_mb, inv_ib, rb, target);
        apply_position_impulse_raw(
            &mut pos_a, &mut rot_a, inv_ma, inv_ia, ra, &mut pos_b, &mut rot_b, inv_mb, inv_ib, rb,
            p_pos,
        );
    }

    if pos_a != pa.position || rot_a != pa.rotation {
        pos_bodies[slot_a].position = pos_a;
        pos_bodies[slot_a].rotation = rot_a;
        pos_bodies[slot_a].epoch = pa.epoch.wrapping_add(1);
    }
    if pos_b != pb.position || rot_b != pb.rotation {
        pos_bodies[slot_b].position = pos_b;
        pos_bodies[slot_b].rotation = rot_b;
        pos_bodies[slot_b].epoch = pb.epoch.wrapping_add(1);
    }
}

#[derive(Clone, Copy, Debug)]
struct PreparedAngularStop {
    axis: Vec3A,
    ia_axis: Vec3A,
    ib_axis: Vec3A,
    eff_mass: f32,
    bias: f32,
    is_upper: bool,
    impulse: f32,
}

impl PreparedAngularStop {
    fn from_sample(
        sample: AngularStopSample,
        inv_ia: Mat3A,
        inv_ib: Mat3A,
        h: f32,
    ) -> Option<Self> {
        let axis = Vec3A::from(sample.world_axis);
        let ia_axis = inv_ia * axis;
        let ib_axis = inv_ib * axis;
        let k_ax = axis.dot(ia_axis + ib_axis);
        if k_ax <= 1e-12 {
            return None;
        }
        let bias = if h > 1e-8 {
            (sample.error / h) * 0.2
        } else {
            0.0
        };
        Some(Self {
            axis,
            ia_axis,
            ib_axis,
            eff_mass: 1.0 / k_ax,
            bias,
            is_upper: sample.is_upper,
            impulse: 0.0,
        })
    }

    #[inline]
    fn solve(&mut self, ang_a: &mut Vec3A, ang_b: &mut Vec3A) {
        let w_ax = (*ang_b - *ang_a).dot(self.axis);
        let raw_next = self.impulse - (w_ax + self.bias) * self.eff_mass;
        let next = if self.is_upper {
            raw_next.min(0.0)
        } else {
            raw_next.max(0.0)
        };
        let applied = next - self.impulse;
        self.impulse = next;
        *ang_a -= self.ia_axis * applied;
        *ang_b += self.ib_axis * applied;
    }
}

/// Per-substep velocity solver representation of a [`StoredConeTwist`] joint.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PreparedConeTwist {
    pub(crate) slot_a: u32,
    pub(crate) slot_b: u32,
    pub(crate) inv_ma: f32,
    pub(crate) inv_mb: f32,
    ra: Vec3A,
    rb: Vec3A,
    anchor_inv_mass: Mat3A,
    inv_ia_x_ra: Mat3A,
    inv_ib_x_rb: Mat3A,
    swing_stop: Option<PreparedAngularStop>,
    twist_stop: Option<PreparedAngularStop>,
}

impl PreparedConeTwist {
    pub(crate) fn from_mass(
        stored: &StoredConeTwist,
        slot_a: u32,
        slot_b: u32,
        ma: &SolverMass,
        mb: &SolverMass,
        h: f32,
    ) -> Option<Self> {
        let inv_ma = ma.inv_mass;
        let inv_mb = mb.inv_mass;
        if inv_ma + inv_mb <= 0.0 {
            return None;
        }
        let ra = Vec3A::from(ma.rotation * stored.spec.local_anchor_a);
        let rb = Vec3A::from(mb.rotation * stored.spec.local_anchor_b);
        let (k3, inv_ia_x_ra, inv_ib_x_rb) = point_to_point_mass_and_responses(
            inv_ma,
            ma.inv_inertia,
            ra,
            inv_mb,
            mb.inv_inertia,
            rb,
        );

        let (swing_sample, twist_sample) =
            evaluate_cone_twist_stops(stored, ma.rotation, mb.rotation);
        let swing_stop = swing_sample
            .and_then(|s| PreparedAngularStop::from_sample(s, ma.inv_inertia, mb.inv_inertia, h));
        let twist_stop = twist_sample
            .and_then(|s| PreparedAngularStop::from_sample(s, ma.inv_inertia, mb.inv_inertia, h));

        Some(Self {
            slot_a,
            slot_b,
            inv_ma,
            inv_mb,
            ra,
            rb,
            anchor_inv_mass: invert_linear3_3a(k3),
            inv_ia_x_ra,
            inv_ib_x_rb,
            swing_stop,
            twist_stop,
        })
    }

    #[inline]
    pub(crate) fn solve(
        &mut self,
        lin_a: &mut Vec3A,
        ang_a: &mut Vec3A,
        lin_b: &mut Vec3A,
        ang_b: &mut Vec3A,
    ) {
        if let Some(stop) = &mut self.swing_stop {
            stop.solve(ang_a, ang_b);
        }
        if let Some(stop) = &mut self.twist_stop {
            stop.solve(ang_a, ang_b);
        }
        let v_rel = (*lin_b + ang_b.cross(self.rb)) - (*lin_a + ang_a.cross(self.ra));
        let p = self.anchor_inv_mass * (-v_rel);
        *lin_a -= p * self.inv_ma;
        *ang_a -= self.inv_ia_x_ra * p;
        *lin_b += p * self.inv_mb;
        *ang_b += self.inv_ib_x_rb * p;
    }
}
