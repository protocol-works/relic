//! Rigid-body joint constraints ([`JointId`], [`DistanceJoint`], [`HingeJoint`],
//! [`ConeTwistJoint`]) solved inside the projected Gauss–Seidel velocity and nonlinear position
//! solvers.

use glam::{Mat3, Mat3A, Quat, Vec2, Vec3, Vec3A};

use crate::body::{RigidBodyId, normalize_quat_safe};
use crate::collide::any_perpendicular_unit;
use crate::solver::{SolverMass, SolverPosBody};

mod cone_twist;
mod velocity;

pub use cone_twist::ConeTwistJoint;
pub(crate) use cone_twist::{PreparedConeTwist, StoredConeTwist, solve_cone_twist_position};
pub(crate) use velocity::PreparedJoints;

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
    },
    Hinge {
        spec: HingeJoint,
        ref_perp_a1: Vec3,
        ref_perp_a2: Vec3,
        ref_perp_b1: Vec3,
    },
    ConeTwist(StoredConeTwist),
}

impl StoredJoint {
    pub(crate) fn new_distance(spec: DistanceJoint) -> Self {
        Self::Distance { spec }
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
        }
    }

    pub(crate) fn new_cone_twist(spec: ConeTwistJoint, rot_a: Quat, rot_b: Quat) -> Self {
        Self::ConeTwist(StoredConeTwist::new(spec, rot_a, rot_b))
    }

    #[inline]
    pub(crate) fn bodies(&self) -> (RigidBodyId, RigidBodyId) {
        match self {
            Self::Distance { spec } => (spec.body_a, spec.body_b),
            Self::Hinge { spec, .. } => (spec.body_a, spec.body_b),
            Self::ConeTwist(stored) => (stored.spec.body_a, stored.spec.body_b),
        }
    }

    #[inline]
    pub(crate) fn disables_collision(&self) -> bool {
        match self {
            Self::Distance { spec } => !spec.collide_connected,
            Self::Hinge { spec, .. } => !spec.collide_connected,
            Self::ConeTwist(stored) => !stored.spec.collide_connected,
        }
    }
}

#[inline]
fn world_inv_inertia_joint(rot: Quat, local_inv_inertia: Vec3) -> Mat3 {
    if local_inv_inertia.x.to_bits() == local_inv_inertia.y.to_bits()
        && local_inv_inertia.y.to_bits() == local_inv_inertia.z.to_bits()
    {
        return Mat3::from_diagonal(local_inv_inertia);
    }
    let r = Mat3::from_quat(rot);
    let rx = r.x_axis;
    let ry = r.y_axis;
    let rz = r.z_axis;
    let sx = rx * local_inv_inertia.x;
    let sy = ry * local_inv_inertia.y;
    let sz = rz * local_inv_inertia.z;
    let m00 = sx.x * rx.x + sy.x * ry.x + sz.x * rz.x;
    let m01 = sx.x * rx.y + sy.x * ry.y + sz.x * rz.y;
    let m02 = sx.x * rx.z + sy.x * ry.z + sz.x * rz.z;
    let m11 = sx.y * rx.y + sy.y * ry.y + sz.y * rz.y;
    let m12 = sx.y * rx.z + sy.y * ry.z + sz.y * rz.z;
    let m22 = sx.z * rx.z + sy.z * ry.z + sz.z * rz.z;
    Mat3::from_cols(
        Vec3::new(m00, m01, m02),
        Vec3::new(m01, m11, m12),
        Vec3::new(m02, m12, m22),
    )
}

#[inline]
fn cached_joint_inv_inertia(
    inv_m: f32,
    rot: Quat,
    local_inv_inertia: Vec3,
    cache: &mut (Quat, Mat3),
) -> Mat3 {
    if inv_m <= 0.0 {
        return Mat3::ZERO;
    }
    if cache.0 == rot {
        cache.1
    } else {
        let mat = world_inv_inertia_joint(rot, local_inv_inertia);
        cache.0 = rot;
        cache.1 = mat;
        mat
    }
}

/// Compact per-substep joint record for the nonlinear position solver operating directly on flat
/// [`SolverPosBody`] poses and the shared [`Mat3`] world inverse-inertia cache.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PreparedPositionJoint {
    slot_a: u32,
    slot_b: u32,
    inv_ma: f32,
    inv_mb: f32,
    kind: PositionJointKind,
}

#[derive(Clone, Copy, Debug)]
enum PositionJointKind {
    Distance {
        local_anchor_a: Vec3,
        local_anchor_b: Vec3,
        min_distance: f32,
        max_distance: f32,
    },
    Hinge {
        local_anchor_a: Vec3,
        local_axis_a: Vec3,
        local_anchor_b: Vec3,
        local_axis_b: Vec3,
        limits: Option<(f32, f32)>,
        ref_perp_a1: Vec3,
        ref_perp_a2: Vec3,
        ref_perp_b1: Vec3,
    },
    ConeTwist(StoredConeTwist),
}

impl PreparedPositionJoint {
    /// Builds a position-solver joint from `joint` and precomputed solver masses, returning `None`
    /// when neither body can move or the joint is a compliant spring.
    #[inline]
    pub(crate) fn new(joint: &StoredJoint, ma: &SolverMass, mb: &SolverMass) -> Option<Self> {
        let (a, b) = joint.bodies();
        let slot_a = a.index();
        let slot_b = b.index();
        if slot_a == slot_b {
            return None;
        }
        let inv_ma = ma.inv_mass;
        let inv_mb = mb.inv_mass;
        if inv_ma + inv_mb <= 0.0 {
            return None;
        }
        let kind = match joint {
            StoredJoint::Distance { spec } => {
                if spec.stiffness > 0.0 {
                    return None;
                }
                PositionJointKind::Distance {
                    local_anchor_a: spec.local_anchor_a,
                    local_anchor_b: spec.local_anchor_b,
                    min_distance: spec.min_distance,
                    max_distance: spec.max_distance,
                }
            }
            StoredJoint::Hinge {
                spec,
                ref_perp_a1,
                ref_perp_a2,
                ref_perp_b1,
            } => PositionJointKind::Hinge {
                local_anchor_a: spec.local_anchor_a,
                local_axis_a: spec.local_axis_a,
                local_anchor_b: spec.local_anchor_b,
                local_axis_b: spec.local_axis_b,
                limits: spec.limits,
                ref_perp_a1: *ref_perp_a1,
                ref_perp_a2: *ref_perp_a2,
                ref_perp_b1: *ref_perp_b1,
            },
            StoredJoint::ConeTwist(stored) => PositionJointKind::ConeTwist(*stored),
        };
        Some(Self {
            slot_a: slot_a as u32,
            slot_b: slot_b as u32,
            inv_ma,
            inv_mb,
            kind,
        })
    }

    #[inline]
    pub(crate) fn solve(
        &self,
        pos_bodies: &mut [SolverPosBody],
        inertia_cache: &mut [(Quat, Mat3)],
    ) {
        let ia = self.slot_a as usize;
        let ib = self.slot_b as usize;
        if ia >= pos_bodies.len() || ib >= pos_bodies.len() {
            return;
        }
        if let PositionJointKind::ConeTwist(ref stored) = self.kind {
            solve_cone_twist_position(
                stored,
                ia,
                ib,
                self.inv_ma,
                self.inv_mb,
                pos_bodies,
                inertia_cache,
            );
            return;
        }
        let pa = pos_bodies[ia];
        let pb = pos_bodies[ib];
        let mut pos_a = pa.position;
        let mut rot_a = pa.rotation;
        let mut pos_b = pb.position;
        let mut rot_b = pb.rotation;

        match self.kind {
            PositionJointKind::Distance {
                local_anchor_a,
                local_anchor_b,
                min_distance,
                max_distance,
            } => {
                let ra = rot_a * local_anchor_a;
                let rb = rot_b * local_anchor_b;
                let d = (pos_b + rb) - (pos_a + ra);
                let dist = d.length();
                let c = if dist < min_distance {
                    dist - min_distance
                } else if dist > max_distance {
                    dist - max_distance
                } else {
                    return;
                };

                let inv_ia = cached_joint_inv_inertia(
                    self.inv_ma,
                    rot_a,
                    pa.local_inv_inertia,
                    &mut inertia_cache[ia],
                );
                let inv_ib = cached_joint_inv_inertia(
                    self.inv_mb,
                    rot_b,
                    pb.local_inv_inertia,
                    &mut inertia_cache[ib],
                );
                let u = if dist > 1e-6 { d / dist } else { Vec3::Y };
                let k =
                    effective_inv_mass_along(self.inv_ma, inv_ia, ra, self.inv_mb, inv_ib, rb, u);
                if k <= 1e-12 {
                    return;
                }
                let corr = (-0.65 * c).clamp(-0.25, 0.25) / k;
                let p = u * corr;
                apply_position_impulse_raw(
                    &mut pos_a,
                    &mut rot_a,
                    self.inv_ma,
                    inv_ia,
                    ra,
                    &mut pos_b,
                    &mut rot_b,
                    self.inv_mb,
                    inv_ib,
                    rb,
                    p,
                );
            }
            PositionJointKind::Hinge {
                local_anchor_a,
                local_axis_a,
                local_anchor_b,
                local_axis_b,
                limits,
                ref_perp_a1,
                ref_perp_a2,
                ref_perp_b1,
            } => {
                // 1. 2-DOF hinge axis alignment (`b1 -> a1`). Both `rot` and `local_axis` are unit.
                let a1 = rot_a * local_axis_a;
                let b1 = rot_b * local_axis_b;
                let cross = a1.cross(b1);
                if cross.length_squared() > 1e-10 {
                    let inv_ia = cached_joint_inv_inertia(
                        self.inv_ma,
                        rot_a,
                        pa.local_inv_inertia,
                        &mut inertia_cache[ia],
                    );
                    let inv_ib = cached_joint_inv_inertia(
                        self.inv_mb,
                        rot_b,
                        pb.local_inv_inertia,
                        &mut inertia_cache[ib],
                    );
                    let sum_inv_i = inv_ia + inv_ib;
                    let t1 = any_perpendicular_unit(a1);
                    let t2 = a1.cross(t1).normalize_or(Vec3::Z);
                    let err2 = Vec2::new(cross.dot(t1), cross.dot(t2));
                    let k11 = t1.dot(sum_inv_i * t1);
                    let k12 = t1.dot(sum_inv_i * t2);
                    let k22 = t2.dot(sum_inv_i * t2);
                    let lam2 = Symmetric2::new(k11, k12, k22).solve(-0.75 * err2);
                    let p_ang = t1 * lam2.x + t2 * lam2.y;
                    if self.inv_ma > 0.0 {
                        rot_a = integrate_quat_delta(rot_a, -(inv_ia * p_ang));
                    }
                    if self.inv_mb > 0.0 {
                        rot_b = integrate_quat_delta(rot_b, inv_ib * p_ang);
                    }
                }

                // 2. Twist angle limit position projection.
                if let Some((lo, hi)) = limits {
                    let angle =
                        hinge_twist_angle(rot_a, rot_b, ref_perp_a1, ref_perp_a2, ref_perp_b1);
                    let angle_err = if angle < lo {
                        angle - lo
                    } else if angle > hi {
                        angle - hi
                    } else {
                        0.0
                    };
                    if angle_err.abs() > 1e-4 {
                        let a1 = rot_a * local_axis_a;
                        let inv_ia = cached_joint_inv_inertia(
                            self.inv_ma,
                            rot_a,
                            pa.local_inv_inertia,
                            &mut inertia_cache[ia],
                        );
                        let inv_ib = cached_joint_inv_inertia(
                            self.inv_mb,
                            rot_b,
                            pb.local_inv_inertia,
                            &mut inertia_cache[ib],
                        );
                        let k_ax = a1.dot((inv_ia + inv_ib) * a1);
                        if k_ax > 1e-12 {
                            let p = a1 * ((-0.65 * angle_err).clamp(-0.35, 0.35) / k_ax);
                            if self.inv_ma > 0.0 {
                                rot_a = integrate_quat_delta(rot_a, -(inv_ia * p));
                            }
                            if self.inv_mb > 0.0 {
                                rot_b = integrate_quat_delta(rot_b, inv_ib * p);
                            }
                        }
                    }
                }

                // 3. 3-DOF anchor position projection (`wb -> wa`) solved last so any rotation
                // change above keeps the world pivot anchors tightly coincident.
                let ra = rot_a * local_anchor_a;
                let rb = rot_b * local_anchor_b;
                let err_pos = (pos_b + rb) - (pos_a + ra);
                if err_pos.length_squared() > 1e-12 {
                    let inv_ia = cached_joint_inv_inertia(
                        self.inv_ma,
                        rot_a,
                        pa.local_inv_inertia,
                        &mut inertia_cache[ia],
                    );
                    let inv_ib = cached_joint_inv_inertia(
                        self.inv_mb,
                        rot_b,
                        pb.local_inv_inertia,
                        &mut inertia_cache[ib],
                    );
                    let target = (-0.8 * err_pos).clamp(Vec3::splat(-0.35), Vec3::splat(0.35));
                    let p_pos = solve_point_to_point_sym3(
                        self.inv_ma,
                        inv_ia,
                        ra,
                        self.inv_mb,
                        inv_ib,
                        rb,
                        target,
                    );
                    apply_position_impulse_raw(
                        &mut pos_a,
                        &mut rot_a,
                        self.inv_ma,
                        inv_ia,
                        ra,
                        &mut pos_b,
                        &mut rot_b,
                        self.inv_mb,
                        inv_ib,
                        rb,
                        p_pos,
                    );
                }
            }
            PositionJointKind::ConeTwist(_) => return,
        }

        if pos_a != pa.position || rot_a != pa.rotation {
            pos_bodies[ia].position = pos_a;
            pos_bodies[ia].rotation = rot_a;
            pos_bodies[ia].epoch = pa.epoch.wrapping_add(1);
        }
        if pos_b != pb.position || rot_b != pb.rotation {
            pos_bodies[ib].position = pos_b;
            pos_bodies[ib].rotation = rot_b;
            pos_bodies[ib].epoch = pb.epoch.wrapping_add(1);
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

/// Computes the 3x3 point-to-point effective inverse-mass matrix `K` together with the pre-multiplied
/// `I_a⁻¹ [r_a]×` and `I_b⁻¹ [r_b]×` angular response matrices (reusing the exact same intermediate
/// column products).
#[inline]
pub(crate) fn point_to_point_mass_and_responses(
    inv_ma: f32,
    inv_ia: Mat3A,
    ra: Vec3A,
    inv_mb: f32,
    inv_ib: Mat3A,
    rb: Vec3A,
) -> (Mat3A, Mat3A, Mat3A) {
    let diag = inv_ma + inv_mb;
    let (ia_c0, ia_c1, ia_c2) = if inv_ma > 0.0 {
        (
            inv_ia.y_axis * ra.z - inv_ia.z_axis * ra.y,
            inv_ia.z_axis * ra.x - inv_ia.x_axis * ra.z,
            inv_ia.x_axis * ra.y - inv_ia.y_axis * ra.x,
        )
    } else {
        (Vec3A::ZERO, Vec3A::ZERO, Vec3A::ZERO)
    };
    let (ib_c0, ib_c1, ib_c2) = if inv_mb > 0.0 {
        (
            inv_ib.y_axis * rb.z - inv_ib.z_axis * rb.y,
            inv_ib.z_axis * rb.x - inv_ib.x_axis * rb.z,
            inv_ib.x_axis * rb.y - inv_ib.y_axis * rb.x,
        )
    } else {
        (Vec3A::ZERO, Vec3A::ZERO, Vec3A::ZERO)
    };
    let c0 = Vec3A::new(diag, 0.0, 0.0) + (ia_c0.cross(ra) + ib_c0.cross(rb));
    let c1 = Vec3A::new(0.0, diag, 0.0) + (ia_c1.cross(ra) + ib_c1.cross(rb));
    let c2 = Vec3A::new(0.0, 0.0, diag) + (ia_c2.cross(ra) + ib_c2.cross(rb));
    (
        Mat3A::from_cols(c0, c1, c2),
        Mat3A::from_cols(ia_c0, ia_c1, ia_c2),
        Mat3A::from_cols(ib_c0, ib_c1, ib_c2),
    )
}

#[cfg(test)]
#[inline]
fn point_to_point_mass_matrix(
    inv_ma: f32,
    inv_ia: Mat3,
    ra: Vec3,
    inv_mb: f32,
    inv_ib: Mat3,
    rb: Vec3,
) -> Mat3 {
    let (k, _, _) = point_to_point_mass_and_responses(
        inv_ma,
        Mat3A::from(inv_ia),
        Vec3A::from(ra),
        inv_mb,
        Mat3A::from(inv_ib),
        Vec3A::from(rb),
    );
    Mat3::from(k)
}

/// Accumulates the 6 unique upper-triangular entries of `[r]×ᵀ I [r]×` for a symmetric `I`.
#[inline]
fn add_skew_inertia(inv_i: Mat3, r: Vec3, k: &mut [f32; 6]) {
    let i00 = inv_i.x_axis.x;
    let i01 = inv_i.x_axis.y;
    let i02 = inv_i.x_axis.z;
    let i11 = inv_i.y_axis.y;
    let i12 = inv_i.y_axis.z;
    let i22 = inv_i.z_axis.z;

    let rx = r.x;
    let ry = r.y;
    let rz = r.z;

    // v0 = I * (0, rz, -ry)
    let v0x = i01 * rz - i02 * ry;
    let v0y = i11 * rz - i12 * ry;
    let v0z = i12 * rz - i22 * ry;
    k[0] += v0y * rz - v0z * ry;
    k[1] += v0z * rx - v0x * rz;
    k[2] += v0x * ry - v0y * rx;

    // v1 = I * (-rz, 0, rx)
    let v1x = i02 * rx - i00 * rz;
    let v1y = i12 * rx - i01 * rz;
    let v1z = i22 * rx - i02 * rz;
    k[3] += v1z * rx - v1x * rz;
    k[4] += v1x * ry - v1y * rx;

    // v2 = I * (ry, -rx, 0)
    let v2x = i00 * ry - i01 * rx;
    let v2y = i01 * ry - i11 * rx;
    k[5] += v2x * ry - v2y * rx;
}

/// Builds the symmetric 3x3 point-to-point mass matrix (6 upper-triangular entries) and solves
/// `K * x = rhs` directly via cofactors, falling back to diagonal division if `|det| <= 1e-10`.
#[inline]
fn solve_point_to_point_sym3(
    inv_ma: f32,
    inv_ia: Mat3,
    ra: Vec3,
    inv_mb: f32,
    inv_ib: Mat3,
    rb: Vec3,
    rhs: Vec3,
) -> Vec3 {
    let diag = inv_ma + inv_mb;
    let mut k = [diag, 0.0, 0.0, diag, 0.0, diag];
    if inv_ma > 0.0 {
        add_skew_inertia(inv_ia, ra, &mut k);
    }
    if inv_mb > 0.0 {
        add_skew_inertia(inv_ib, rb, &mut k);
    }
    let [a, d, e, b, f, c] = k;
    let c00 = b * c - f * f;
    let c01 = e * f - d * c;
    let c02 = d * f - b * e;
    let det = a * c00 + d * c01 + e * c02;
    if det.is_finite() && det.abs() > 1e-10 {
        let inv_det = 1.0 / det;
        let c11 = a * c - e * e;
        let c12 = d * e - a * f;
        let c22 = a * b - d * d;
        Vec3::new(
            (c00 * rhs.x + c01 * rhs.y + c02 * rhs.z) * inv_det,
            (c01 * rhs.x + c11 * rhs.y + c12 * rhs.z) * inv_det,
            (c02 * rhs.x + c12 * rhs.y + c22 * rhs.z) * inv_det,
        )
    } else {
        let divide = |r: f32, diag_i: f32| if diag_i > 1e-10 { r / diag_i } else { 0.0 };
        Vec3::new(divide(rhs.x, a), divide(rhs.y, b), divide(rhs.z, c))
    }
}

/// Branchless pre-inverted 2x2 symmetric linear solver (`inv_k * rhs`), falling back to diagonal
/// inverse when singular.
#[derive(Clone, Copy, Debug)]
struct Symmetric2Inv {
    m11: f32,
    m12: f32,
    m22: f32,
}

impl Symmetric2Inv {
    #[inline]
    fn new(k11: f32, k12: f32, k22: f32) -> Self {
        let det = k11 * k22 - k12 * k12;
        if det.is_finite() && det.abs() > 1e-12 {
            let inv = 1.0 / det;
            Self {
                m11: k22 * inv,
                m12: -k12 * inv,
                m22: k11 * inv,
            }
        } else {
            Self {
                m11: if k11 > 1e-10 { 1.0 / k11 } else { 0.0 },
                m12: 0.0,
                m22: if k22 > 1e-10 { 1.0 / k22 } else { 0.0 },
            }
        }
    }
}

/// Branchless pre-inverted 3x3 linear solver (`inv_k * rhs`), falling back to diagonal inverse
/// when singular.
#[inline]
fn invert_linear3_3a(k: Mat3A) -> Mat3A {
    let det = k.determinant();
    if det.is_finite() && det.abs() > 1e-10 {
        k.inverse()
    } else {
        let inv = |d: f32| if d > 1e-10 { 1.0 / d } else { 0.0 };
        Mat3A::from_diagonal(Vec3::new(inv(k.x_axis.x), inv(k.y_axis.y), inv(k.z_axis.z)))
    }
}

/// Solves `k * x = rhs` for a symmetric 2x2 `k`, or row by row on its diagonal if it is singular.
#[derive(Clone, Copy, Debug)]
struct Symmetric2 {
    k11: f32,
    k12: f32,
    k22: f32,
    /// `None` for a singular matrix.
    inv_det: Option<f32>,
}

impl Symmetric2 {
    #[inline]
    fn new(k11: f32, k12: f32, k22: f32) -> Self {
        let det = k11 * k22 - k12 * k12;
        Self {
            k11,
            k12,
            k22,
            inv_det: (det.is_finite() && det.abs() > 1e-12).then(|| 1.0 / det),
        }
    }

    #[inline]
    fn solve(&self, rhs: Vec2) -> Vec2 {
        let (k11, k12, k22) = (self.k11, self.k12, self.k22);
        if let Some(inv) = self.inv_det {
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
}

#[inline]
#[expect(
    clippy::too_many_arguments,
    reason = "Position impulse application takes the two body poses, inverse masses, inverse inertias, lever arms, and impulse."
)]
fn apply_position_impulse_raw(
    pos_a: &mut Vec3,
    rot_a: &mut Quat,
    inv_ma: f32,
    inv_ia: Mat3,
    ra: Vec3,
    pos_b: &mut Vec3,
    rot_b: &mut Quat,
    inv_mb: f32,
    inv_ib: Mat3,
    rb: Vec3,
    p: Vec3,
) {
    *pos_a -= p * inv_ma;
    if inv_ma > 0.0 {
        *rot_a = integrate_quat_delta(*rot_a, -(inv_ia * ra.cross(p)));
    }
    *pos_b += p * inv_mb;
    if inv_mb > 0.0 {
        *rot_b = integrate_quat_delta(*rot_b, inv_ib * rb.cross(p));
    }
}
