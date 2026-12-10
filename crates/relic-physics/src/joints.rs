//! Rigid-body joint constraints ([`JointId`], [`DistanceJoint`], [`HingeJoint`]) solved inside the
//! projected Gauss–Seidel velocity and nonlinear position solvers.

use glam::{Mat3, Quat, Vec2, Vec3};

use crate::body::{RigidBody, RigidBodyId, normalize_quat_safe};
use crate::collide::any_perpendicular_unit;

/// Stable generational handle identifying a joint added to a [`crate::PhysicsWorld`].
///
/// Recycled joint slots increment their generation counter so stale handles never alias newly
/// created joints.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct JointId {
    index: u32,
    generation: u32,
}

impl JointId {
    /// Constructs a handle from raw `(index, generation)` components.
    #[inline]
    pub(crate) const fn from_parts(index: u32, generation: u32) -> Self {
        Self { index, generation }
    }

    /// Raw zero-based joint arena slot index.
    #[inline]
    pub const fn raw(self) -> u32 {
        self.index
    }

    /// Zero-based joint index as `usize`.
    #[inline]
    pub const fn index(self) -> usize {
        self.index as usize
    }

    /// Monotonic generation counter for the joint slot referenced by this handle.
    #[inline]
    pub const fn generation(self) -> u32 {
        self.generation
    }
}

/// Point-to-point distance constraint connecting `(body_a, local_anchor_a)` and
/// `(body_b, local_anchor_b)`.
///
/// Supports three modes:
/// * **Exact rod** when `(max_distance - min_distance).abs() <= 1e-6` and `stiffness <= 0.0`.
/// * **Rope / bounded interval** when `0.0 <= min_distance < max_distance` and `stiffness <= 0.0`.
/// * **Compliant implicit Hooke spring** when `stiffness > 0.0` (with optional viscous `damping`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DistanceJoint {
    /// First attached rigid body.
    pub body_a: RigidBodyId,
    /// Anchor point in `body_a`'s local space.
    pub local_anchor_a: Vec3,
    /// Second attached rigid body.
    pub body_b: RigidBodyId,
    /// Anchor point in `body_b`'s local space.
    pub local_anchor_b: Vec3,
    /// Minimum allowed anchor separation (`>= 0.0`).
    pub min_distance: f32,
    /// Maximum allowed anchor separation (`>= min_distance`).
    pub max_distance: f32,
    /// Compliant Hooke spring stiffness (`0.0` = rigid constraint; `> 0.0` = soft spring).
    pub stiffness: f32,
    /// Viscous damping coefficient active when `stiffness > 0.0`.
    pub damping: f32,
    /// Whether `body_a` and `body_b` generate contact collisions with each other (`true` by default).
    pub collide_connected: bool,
}

impl DistanceJoint {
    /// Creates a rigid distance constraint clamping anchor separation to `[min_distance, max_distance]`.
    pub fn new(
        body_a: RigidBodyId,
        local_anchor_a: Vec3,
        body_b: RigidBodyId,
        local_anchor_b: Vec3,
        min_distance: f32,
        max_distance: f32,
    ) -> Self {
        let lo = min_distance.max(0.0);
        let hi = max_distance.max(lo);
        Self {
            body_a,
            local_anchor_a,
            body_b,
            local_anchor_b,
            min_distance: lo,
            max_distance: hi,
            stiffness: 0.0,
            damping: 0.0,
            collide_connected: true,
        }
    }

    /// Creates a fixed-length rigid rod (`min_distance = max_distance = distance`).
    pub fn rod(
        body_a: RigidBodyId,
        local_anchor_a: Vec3,
        body_b: RigidBodyId,
        local_anchor_b: Vec3,
        distance: f32,
    ) -> Self {
        let d = distance.max(0.0);
        Self::new(body_a, local_anchor_a, body_b, local_anchor_b, d, d)
    }

    /// Creates an inextensible rope (`min_distance = 0.0`, `max_distance`).
    pub fn rope(
        body_a: RigidBodyId,
        local_anchor_a: Vec3,
        body_b: RigidBodyId,
        local_anchor_b: Vec3,
        max_distance: f32,
    ) -> Self {
        Self::new(
            body_a,
            local_anchor_a,
            body_b,
            local_anchor_b,
            0.0,
            max_distance.max(0.0),
        )
    }

    /// Creates a compliant spring distance joint with rest length `rest_distance`, Hooke
    /// `stiffness`, and viscous `damping`.
    pub fn spring(
        body_a: RigidBodyId,
        local_anchor_a: Vec3,
        body_b: RigidBodyId,
        local_anchor_b: Vec3,
        rest_distance: f32,
        stiffness: f32,
        damping: f32,
    ) -> Self {
        let d = rest_distance.max(0.0);
        Self {
            body_a,
            local_anchor_a,
            body_b,
            local_anchor_b,
            min_distance: d,
            max_distance: d,
            stiffness: stiffness.max(0.0),
            damping: damping.max(0.0),
            collide_connected: true,
        }
    }

    /// Configures whether the two connected bodies collide with each other.
    #[inline]
    #[must_use]
    pub fn with_collide_connected(mut self, collide_connected: bool) -> Self {
        self.collide_connected = collide_connected;
        self
    }

    /// Replaces `[min_distance, max_distance]`.
    #[inline]
    #[must_use]
    pub fn with_limits(mut self, min_distance: f32, max_distance: f32) -> Self {
        let lo = min_distance.max(0.0);
        self.min_distance = lo;
        self.max_distance = max_distance.max(lo);
        self
    }

    /// Configures compliant spring `(stiffness, damping)` (`stiffness = 0.0` restores a rigid constraint).
    #[inline]
    #[must_use]
    pub fn with_spring(mut self, stiffness: f32, damping: f32) -> Self {
        self.stiffness = stiffness.max(0.0);
        self.damping = damping.max(0.0);
        self
    }
}

/// Revolute hinge constraint connecting `(body_a, local_anchor_a, local_axis_a)` and
/// `(body_b, local_anchor_b, local_axis_b)` with 3-DOF point-to-point lock, 2-DOF angular axis
/// lock, optional `[min_angle, max_angle]` twist limits, and an axial angular motor.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HingeJoint {
    /// First attached rigid body.
    pub body_a: RigidBodyId,
    /// Hinge pivot in `body_a`'s local space.
    pub local_anchor_a: Vec3,
    /// Unit hinge rotation axis in `body_a`'s local space.
    pub local_axis_a: Vec3,
    /// Second attached rigid body.
    pub body_b: RigidBodyId,
    /// Hinge pivot in `body_b`'s local space.
    pub local_anchor_b: Vec3,
    /// Unit hinge rotation axis in `body_b`'s local space.
    pub local_axis_b: Vec3,
    /// Optional `(min_angle, max_angle)` twist limits in radians relative to the initial attachment pose.
    pub limits: Option<(f32, f32)>,
    /// Target relative axial angular speed `(ω_b - ω_a) · axis` in radians per second.
    pub motor_target_vel: f32,
    /// Maximum axial motor torque impulse per substep (`<= 0.0` disables the motor).
    pub motor_max_impulse: f32,
    /// Whether `body_a` and `body_b` generate contact collisions with each other (`false` by default
    /// so shared hinge pivots do not fight self-overlap).
    pub collide_connected: bool,
}

impl HingeJoint {
    /// Creates an unlimited unmotorized revolute hinge joint.
    pub fn new(
        body_a: RigidBodyId,
        local_anchor_a: Vec3,
        local_axis_a: Vec3,
        body_b: RigidBodyId,
        local_anchor_b: Vec3,
        local_axis_b: Vec3,
    ) -> Self {
        Self {
            body_a,
            local_anchor_a,
            local_axis_a: local_axis_a.normalize_or(Vec3::Y),
            body_b,
            local_anchor_b,
            local_axis_b: local_axis_b.normalize_or(Vec3::Y),
            limits: None,
            motor_target_vel: 0.0,
            motor_max_impulse: 0.0,
            collide_connected: false,
        }
    }

    /// Configures whether the two hinged bodies collide with each other.
    #[inline]
    #[must_use]
    pub fn with_collide_connected(mut self, collide_connected: bool) -> Self {
        self.collide_connected = collide_connected;
        self
    }

    /// Enables `(min_angle, max_angle)` twist limits in radians.
    #[inline]
    #[must_use]
    pub fn with_limits(mut self, min_angle: f32, max_angle: f32) -> Self {
        let lo = min_angle.min(max_angle);
        let hi = max_angle.max(min_angle);
        self.limits = Some((lo, hi));
        self
    }

    /// Configures an axial angular velocity motor with `target_vel` (rad/s) and `max_impulse` (`>= 0.0`).
    #[inline]
    #[must_use]
    pub fn with_motor(mut self, target_vel: f32, max_impulse: f32) -> Self {
        self.motor_target_vel = target_vel;
        self.motor_max_impulse = max_impulse.max(0.0);
        self
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum StoredJoint {
    Distance {
        spec: DistanceJoint,
        impulse_accum: f32,
    },
    Hinge {
        spec: HingeJoint,
        ref_perp_a1: Vec3,
        ref_perp_a2: Vec3,
        ref_perp_b1: Vec3,
        motor_impulse_accum: f32,
        limit_impulse_accum: f32,
        limit_state: i8,
    },
}

impl StoredJoint {
    pub(crate) fn new_distance(spec: DistanceJoint) -> Self {
        Self::Distance {
            spec,
            impulse_accum: 0.0,
        }
    }

    pub(crate) fn new_hinge(spec: HingeJoint, rot_a: Quat, rot_b: Quat) -> Self {
        let qa = normalize_quat_safe(rot_a);
        let qb = normalize_quat_safe(rot_b);
        let axis_a_local = spec.local_axis_a.normalize_or(Vec3::Y);
        let world_axis = (qa * axis_a_local).normalize_or(Vec3::Y);
        let world_perp = any_perpendicular_unit(world_axis);
        let ref_perp_a1 = (qa.conjugate() * world_perp).normalize_or(Vec3::X);
        let ref_perp_a2 = axis_a_local.cross(ref_perp_a1).normalize_or(Vec3::Z);
        let ref_perp_b1 = (qb.conjugate() * world_perp).normalize_or(Vec3::X);
        Self::Hinge {
            spec,
            ref_perp_a1,
            ref_perp_a2,
            ref_perp_b1,
            motor_impulse_accum: 0.0,
            limit_impulse_accum: 0.0,
            limit_state: 0,
        }
    }

    #[inline]
    pub(crate) fn bodies(&self) -> (RigidBodyId, RigidBodyId) {
        match self {
            Self::Distance { spec, .. } => (spec.body_a, spec.body_b),
            Self::Hinge { spec, .. } => (spec.body_a, spec.body_b),
        }
    }

    #[inline]
    pub(crate) fn disables_collision(&self) -> bool {
        match self {
            Self::Distance { spec, .. } => !spec.collide_connected,
            Self::Hinge { spec, .. } => !spec.collide_connected,
        }
    }

    pub(crate) fn pre_step(&mut self, ba: &RigidBody, bb: &RigidBody) {
        match self {
            Self::Distance { impulse_accum, .. } => {
                *impulse_accum = 0.0;
            }
            Self::Hinge {
                spec,
                ref_perp_a1,
                ref_perp_a2,
                ref_perp_b1,
                motor_impulse_accum,
                limit_impulse_accum,
                limit_state,
            } => {
                *motor_impulse_accum = 0.0;
                *limit_impulse_accum = 0.0;
                *limit_state = 0;
                if let Some((lo, hi)) = spec.limits {
                    let angle = hinge_twist_angle(
                        ba.rotation,
                        bb.rotation,
                        *ref_perp_a1,
                        *ref_perp_a2,
                        *ref_perp_b1,
                    );
                    if angle <= lo {
                        *limit_state = -1;
                    } else if angle >= hi {
                        *limit_state = 1;
                    }
                }
            }
        }
    }

    pub(crate) fn solve_velocity(&mut self, ba: &mut RigidBody, bb: &mut RigidBody, h: f32) {
        match self {
            Self::Distance {
                spec,
                impulse_accum,
            } => solve_distance_velocity(spec, impulse_accum, ba, bb, h),
            Self::Hinge {
                spec,
                ref_perp_a1,
                ref_perp_a2,
                ref_perp_b1,
                motor_impulse_accum,
                limit_impulse_accum,
                limit_state,
            } => solve_hinge_velocity(
                spec,
                HingeRefBasis {
                    perp_a1: *ref_perp_a1,
                    perp_a2: *ref_perp_a2,
                    perp_b1: *ref_perp_b1,
                },
                motor_impulse_accum,
                limit_impulse_accum,
                *limit_state,
                ba,
                bb,
                h,
            ),
        }
    }

    pub(crate) fn solve_position(&self, ba: &mut RigidBody, bb: &mut RigidBody) {
        match self {
            Self::Distance { spec, .. } => solve_distance_position(spec, ba, bb),
            Self::Hinge {
                spec,
                ref_perp_a1,
                ref_perp_a2,
                ref_perp_b1,
                ..
            } => solve_hinge_position(spec, *ref_perp_a1, *ref_perp_a2, *ref_perp_b1, ba, bb),
        }
    }
}

#[inline]
pub(crate) fn integrate_quat_delta(q: Quat, delta_angle_world: Vec3) -> Quat {
    let dq = Quat::from_xyzw(
        delta_angle_world.x,
        delta_angle_world.y,
        delta_angle_world.z,
        0.0,
    ) * q;
    normalize_quat_safe(q + dq * 0.5)
}

#[inline]
fn hinge_twist_angle(
    rot_a: Quat,
    rot_b: Quat,
    ref_perp_a1: Vec3,
    ref_perp_a2: Vec3,
    ref_perp_b1: Vec3,
) -> f32 {
    let u_a1 = rot_a * ref_perp_a1;
    let u_a2 = rot_a * ref_perp_a2;
    let u_b1 = rot_b * ref_perp_b1;
    u_b1.dot(u_a2).atan2(u_b1.dot(u_a1))
}

#[inline]
fn effective_inv_mass_along(
    inv_ma: f32,
    inv_ia: Mat3,
    ra: Vec3,
    inv_mb: f32,
    inv_ib: Mat3,
    rb: Vec3,
    dir: Vec3,
) -> f32 {
    let rna = ra.cross(dir);
    let rnb = rb.cross(dir);
    inv_ma + inv_mb + rna.dot(inv_ia * rna) + rnb.dot(inv_ib * rnb)
}

fn solve_distance_velocity(
    spec: &DistanceJoint,
    impulse_accum: &mut f32,
    ba: &mut RigidBody,
    bb: &mut RigidBody,
    h: f32,
) {
    let inv_ma = ba.solver_inv_mass();
    let inv_mb = bb.solver_inv_mass();
    if inv_ma + inv_mb <= 0.0 {
        return;
    }
    let inv_ia = ba.solver_world_inv_inertia();
    let inv_ib = bb.solver_world_inv_inertia();

    let ra = ba.rotation * spec.local_anchor_a;
    let rb = bb.rotation * spec.local_anchor_b;
    let wa = ba.position + ra;
    let wb = bb.position + rb;
    let d = wb - wa;
    let dist = d.length();
    let u = if dist > 1e-6 { d / dist } else { Vec3::Y };

    let k = effective_inv_mass_along(inv_ma, inv_ia, ra, inv_mb, inv_ib, rb, u);
    if k <= 1e-12 {
        return;
    }

    let v_rel = (bb.linear_velocity + bb.angular_velocity.cross(rb))
        - (ba.linear_velocity + ba.angular_velocity.cross(ra));
    let vn = v_rel.dot(u);

    if spec.stiffness > 0.0 {
        // Unconditionally stable implicit soft constraint (Erin Catto formulation).
        let c = if dist < spec.min_distance {
            dist - spec.min_distance
        } else if dist > spec.max_distance {
            dist - spec.max_distance
        } else {
            0.0
        };
        let denom = h * (spec.damping + h * spec.stiffness);
        if denom <= 1e-12 {
            return;
        }
        let gamma = 1.0 / denom;
        let beta = (h * h * spec.stiffness) * gamma;
        let eff_mass = 1.0 / (k + gamma);
        let bias = if h > 1e-8 { (beta / h) * c } else { 0.0 };
        let delta = -(vn + bias + gamma * (*impulse_accum)) * eff_mass;
        *impulse_accum += delta;
        let p = u * delta;
        apply_linear_angular_impulse(ba, inv_ma, inv_ia, ra, bb, inv_mb, inv_ib, rb, p);
        return;
    }

    let eff_mass = 1.0 / k;
    let is_rod = (spec.max_distance - spec.min_distance).abs() <= 1e-6;
    if is_rod {
        let delta = -vn * eff_mass;
        *impulse_accum += delta;
        let p = u * delta;
        apply_linear_angular_impulse(ba, inv_ma, inv_ia, ra, bb, inv_mb, inv_ib, rb, p);
    } else if dist >= spec.max_distance {
        // Upper limit active: pull together (`impulse <= 0`).
        let bias = if h > 1e-8 {
            ((dist - spec.max_distance) / h) * 0.2
        } else {
            0.0
        };
        let delta = -(vn + bias) * eff_mass;
        let next = (*impulse_accum + delta).min(0.0);
        let applied = next - *impulse_accum;
        *impulse_accum = next;
        apply_linear_angular_impulse(ba, inv_ma, inv_ia, ra, bb, inv_mb, inv_ib, rb, u * applied);
    } else if dist <= spec.min_distance {
        // Lower limit active: push apart (`impulse >= 0`).
        let bias = if h > 1e-8 {
            ((dist - spec.min_distance) / h) * 0.2
        } else {
            0.0
        };
        let delta = -(vn + bias) * eff_mass;
        let next = (*impulse_accum + delta).max(0.0);
        let applied = next - *impulse_accum;
        *impulse_accum = next;
        apply_linear_angular_impulse(ba, inv_ma, inv_ia, ra, bb, inv_mb, inv_ib, rb, u * applied);
    }
}

fn solve_distance_position(spec: &DistanceJoint, ba: &mut RigidBody, bb: &mut RigidBody) {
    if spec.stiffness > 0.0 {
        return;
    }
    let inv_ma = ba.solver_inv_mass();
    let inv_mb = bb.solver_inv_mass();
    if inv_ma + inv_mb <= 0.0 {
        return;
    }
    let inv_ia = ba.solver_world_inv_inertia();
    let inv_ib = bb.solver_world_inv_inertia();

    let ra = ba.rotation * spec.local_anchor_a;
    let rb = bb.rotation * spec.local_anchor_b;
    let wa = ba.position + ra;
    let wb = bb.position + rb;
    let d = wb - wa;
    let dist = d.length();
    let c = if dist < spec.min_distance {
        dist - spec.min_distance
    } else if dist > spec.max_distance {
        dist - spec.max_distance
    } else {
        return;
    };

    let u = if dist > 1e-6 { d / dist } else { Vec3::Y };
    let k = effective_inv_mass_along(inv_ma, inv_ia, ra, inv_mb, inv_ib, rb, u);
    if k <= 1e-12 {
        return;
    }
    let corr = (-0.65 * c).clamp(-0.25, 0.25) / k;
    let p = u * corr;
    apply_position_impulse(ba, inv_ma, inv_ia, ra, bb, inv_mb, inv_ib, rb, p);
}

#[derive(Clone, Copy)]
struct HingeRefBasis {
    perp_a1: Vec3,
    perp_a2: Vec3,
    perp_b1: Vec3,
}

fn solve_hinge_velocity(
    spec: &HingeJoint,
    basis: HingeRefBasis,
    motor_accum: &mut f32,
    limit_accum: &mut f32,
    limit_state: i8,
    ba: &mut RigidBody,
    bb: &mut RigidBody,
    h: f32,
) {
    let ref_perp_a1 = basis.perp_a1;
    let ref_perp_a2 = basis.perp_a2;
    let ref_perp_b1 = basis.perp_b1;
    let inv_ma = ba.solver_inv_mass();
    let inv_mb = bb.solver_inv_mass();
    if inv_ma + inv_mb <= 0.0 {
        return;
    }
    let inv_ia = ba.solver_world_inv_inertia();
    let inv_ib = bb.solver_world_inv_inertia();
    let sum_inv_i = inv_ia + inv_ib;

    // 1. 2-DOF angular axis lock perpendicular to world hinge axis `a1` (solved before 3-DOF anchor
    // so the final point-to-point solve compensates any linear anchor shift from angular impulses).
    let a1 = (ba.rotation * spec.local_axis_a).normalize_or(Vec3::Y);
    let t1 = any_perpendicular_unit(a1);
    let t2 = a1.cross(t1).normalize_or(Vec3::Z);
    let w_rel = bb.angular_velocity - ba.angular_velocity;
    let rhs2 = Vec2::new(-w_rel.dot(t1), -w_rel.dot(t2));
    let k11 = t1.dot(sum_inv_i * t1);
    let k12 = t1.dot(sum_inv_i * t2);
    let k22 = t2.dot(sum_inv_i * t2);
    let lam2 = solve_sym_2x2(k11, k12, k22, rhs2);
    let p_ang_perp = t1 * lam2.x + t2 * lam2.y;
    ba.angular_velocity -= inv_ia * p_ang_perp;
    bb.angular_velocity += inv_ib * p_ang_perp;

    // 2. 1-DOF axial angular motor & limits around `a1`.
    let k_ax = a1.dot(sum_inv_i * a1);
    if k_ax > 1e-12 {
        let m_ax = 1.0 / k_ax;

        if spec.motor_max_impulse > 0.0 {
            let w_ax = (bb.angular_velocity - ba.angular_velocity).dot(a1);
            let delta = (spec.motor_target_vel - w_ax) * m_ax;
            let next =
                (*motor_accum + delta).clamp(-spec.motor_max_impulse, spec.motor_max_impulse);
            let applied = next - *motor_accum;
            *motor_accum = next;
            let p = a1 * applied;
            ba.angular_velocity -= inv_ia * p;
            bb.angular_velocity += inv_ib * p;
        }

        if let Some((lo, hi)) = spec.limits
            && limit_state != 0
        {
            let angle = hinge_twist_angle(
                ba.rotation,
                bb.rotation,
                ref_perp_a1,
                ref_perp_a2,
                ref_perp_b1,
            );
            let w_ax = (bb.angular_velocity - ba.angular_velocity).dot(a1);
            if limit_state < 0 {
                let err = (angle - lo).min(0.0);
                let bias = if h > 1e-8 { (err / h) * 0.2 } else { 0.0 };
                let delta = -(w_ax + bias) * m_ax;
                let next = (*limit_accum + delta).max(0.0);
                let applied = next - *limit_accum;
                *limit_accum = next;
                let p = a1 * applied;
                ba.angular_velocity -= inv_ia * p;
                bb.angular_velocity += inv_ib * p;
            } else {
                let err = (angle - hi).max(0.0);
                let bias = if h > 1e-8 { (err / h) * 0.2 } else { 0.0 };
                let delta = -(w_ax + bias) * m_ax;
                let next = (*limit_accum + delta).min(0.0);
                let applied = next - *limit_accum;
                *limit_accum = next;
                let p = a1 * applied;
                ba.angular_velocity -= inv_ia * p;
                bb.angular_velocity += inv_ib * p;
            }
        }
    }

    // 3. 3-DOF point-to-point anchor velocity lock (`wb_vel == wa_vel`) solved last in each sweep.
    let ra = ba.rotation * spec.local_anchor_a;
    let rb = bb.rotation * spec.local_anchor_b;
    let k3 = point_to_point_mass_matrix(inv_ma, inv_ia, ra, inv_mb, inv_ib, rb);
    let v_rel = (bb.linear_velocity + bb.angular_velocity.cross(rb))
        - (ba.linear_velocity + ba.angular_velocity.cross(ra));
    let p_lin = solve_mat3_linear(k3, -v_rel);
    apply_linear_angular_impulse(ba, inv_ma, inv_ia, ra, bb, inv_mb, inv_ib, rb, p_lin);
}

fn solve_hinge_position(
    spec: &HingeJoint,
    ref_perp_a1: Vec3,
    ref_perp_a2: Vec3,
    ref_perp_b1: Vec3,
    ba: &mut RigidBody,
    bb: &mut RigidBody,
) {
    let inv_ma = ba.solver_inv_mass();
    let inv_mb = bb.solver_inv_mass();
    if inv_ma + inv_mb <= 0.0 {
        return;
    }
    let inv_ia = ba.solver_world_inv_inertia();
    let inv_ib = bb.solver_world_inv_inertia();
    let sum_inv_i = inv_ia + inv_ib;

    // 1. 2-DOF hinge axis alignment (`b1 -> a1`).
    let a1 = (ba.rotation * spec.local_axis_a).normalize_or(Vec3::Y);
    let b1 = (bb.rotation * spec.local_axis_b).normalize_or(Vec3::Y);
    let cross = a1.cross(b1);
    if cross.length_squared() > 1e-10 {
        let t1 = any_perpendicular_unit(a1);
        let t2 = a1.cross(t1).normalize_or(Vec3::Z);
        let err2 = Vec2::new(cross.dot(t1), cross.dot(t2));
        let k11 = t1.dot(sum_inv_i * t1);
        let k12 = t1.dot(sum_inv_i * t2);
        let k22 = t2.dot(sum_inv_i * t2);
        let lam2 = solve_sym_2x2(k11, k12, k22, -0.75 * err2);
        let p_ang = t1 * lam2.x + t2 * lam2.y;
        if inv_ma > 0.0 {
            ba.rotation = integrate_quat_delta(ba.rotation, -(inv_ia * p_ang));
        }
        if inv_mb > 0.0 {
            bb.rotation = integrate_quat_delta(bb.rotation, inv_ib * p_ang);
        }
    }

    // 2. Twist angle limit position projection.
    if let Some((lo, hi)) = spec.limits {
        let angle = hinge_twist_angle(
            ba.rotation,
            bb.rotation,
            ref_perp_a1,
            ref_perp_a2,
            ref_perp_b1,
        );
        let angle_err = if angle < lo {
            angle - lo
        } else if angle > hi {
            angle - hi
        } else {
            0.0
        };
        if angle_err.abs() > 1e-4 {
            let a1 = (ba.rotation * spec.local_axis_a).normalize_or(Vec3::Y);
            let inv_ia = ba.solver_world_inv_inertia();
            let inv_ib = bb.solver_world_inv_inertia();
            let k_ax = a1.dot((inv_ia + inv_ib) * a1);
            if k_ax > 1e-12 {
                let p = a1 * ((-0.65 * angle_err).clamp(-0.35, 0.35) / k_ax);
                if inv_ma > 0.0 {
                    ba.rotation = integrate_quat_delta(ba.rotation, -(inv_ia * p));
                }
                if inv_mb > 0.0 {
                    bb.rotation = integrate_quat_delta(bb.rotation, inv_ib * p);
                }
            }
        }
    }

    // 3. 3-DOF anchor position projection (`wb -> wa`) solved last so any rotation change above
    // keeps the world pivot anchors tightly coincident.
    let inv_ia = ba.solver_world_inv_inertia();
    let inv_ib = bb.solver_world_inv_inertia();
    let ra = ba.rotation * spec.local_anchor_a;
    let rb = bb.rotation * spec.local_anchor_b;
    let err_pos = (bb.position + rb) - (ba.position + ra);
    if err_pos.length_squared() > 1e-12 {
        let k3 = point_to_point_mass_matrix(inv_ma, inv_ia, ra, inv_mb, inv_ib, rb);
        let target = (-0.8 * err_pos).clamp(Vec3::splat(-0.35), Vec3::splat(0.35));
        let p_pos = solve_mat3_linear(k3, target);
        apply_position_impulse(ba, inv_ma, inv_ia, ra, bb, inv_mb, inv_ib, rb, p_pos);
    }
}

fn point_to_point_mass_matrix(
    inv_ma: f32,
    inv_ia: Mat3,
    ra: Vec3,
    inv_mb: f32,
    inv_ib: Mat3,
    rb: Vec3,
) -> Mat3 {
    let diag = inv_ma + inv_mb;
    let axes = [Vec3::X, Vec3::Y, Vec3::Z];
    let mut cols = [Vec3::ZERO; 3];
    for j in 0..3 {
        let ej = axes[j];
        let rna = ra.cross(ej);
        let rnb = rb.cross(ej);
        let ia_rna = inv_ia * rna;
        let ib_rnb = inv_ib * rnb;
        // `(ra × e_i) · (I⁻¹ (ra × e_j)) = e_i · ((I⁻¹ (ra × e_j)) × ra) = (ra × (I⁻¹ (ra × e_j))) · (-e_i)` -> wait:
        // Directly compute dot products for each row `i` so zero sign mistakes are possible!
        let mut col = ej * diag;
        for i in 0..3 {
            let ei = axes[i];
            col[i] += ra.cross(ei).dot(ia_rna) + rb.cross(ei).dot(ib_rnb);
        }
        cols[j] = col;
    }
    Mat3::from_cols(cols[0], cols[1], cols[2])
}

fn solve_mat3_linear(k: Mat3, rhs: Vec3) -> Vec3 {
    let det = k.determinant();
    if det.is_finite() && det.abs() > 1e-10 {
        k.inverse() * rhs
    } else {
        Vec3::new(
            if k.x_axis.x > 1e-10 {
                rhs.x / k.x_axis.x
            } else {
                0.0
            },
            if k.y_axis.y > 1e-10 {
                rhs.y / k.y_axis.y
            } else {
                0.0
            },
            if k.z_axis.z > 1e-10 {
                rhs.z / k.z_axis.z
            } else {
                0.0
            },
        )
    }
}

fn solve_sym_2x2(k11: f32, k12: f32, k22: f32, rhs: Vec2) -> Vec2 {
    let det = k11 * k22 - k12 * k12;
    if det.is_finite() && det.abs() > 1e-12 {
        let inv = 1.0 / det;
        Vec2::new(
            (k22 * rhs.x - k12 * rhs.y) * inv,
            (k11 * rhs.y - k12 * rhs.x) * inv,
        )
    } else {
        Vec2::new(
            if k11 > 1e-10 { rhs.x / k11 } else { 0.0 },
            if k22 > 1e-10 { rhs.y / k22 } else { 0.0 },
        )
    }
}

#[inline]
fn apply_linear_angular_impulse(
    ba: &mut RigidBody,
    inv_ma: f32,
    inv_ia: Mat3,
    ra: Vec3,
    bb: &mut RigidBody,
    inv_mb: f32,
    inv_ib: Mat3,
    rb: Vec3,
    p: Vec3,
) {
    ba.linear_velocity -= p * inv_ma;
    ba.angular_velocity -= inv_ia * ra.cross(p);
    bb.linear_velocity += p * inv_mb;
    bb.angular_velocity += inv_ib * rb.cross(p);
}

#[inline]
fn apply_position_impulse(
    ba: &mut RigidBody,
    inv_ma: f32,
    inv_ia: Mat3,
    ra: Vec3,
    bb: &mut RigidBody,
    inv_mb: f32,
    inv_ib: Mat3,
    rb: Vec3,
    p: Vec3,
) {
    ba.position -= p * inv_ma;
    if inv_ma > 0.0 {
        ba.rotation = integrate_quat_delta(ba.rotation, -(inv_ia * ra.cross(p)));
    }
    bb.position += p * inv_mb;
    if inv_mb > 0.0 {
        bb.rotation = integrate_quat_delta(bb.rotation, inv_ib * rb.cross(p));
    }
}
