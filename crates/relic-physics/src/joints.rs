//! Rigid-body joint constraints ([`JointId`], [`DistanceJoint`], [`HingeJoint`],
//! [`ConeTwistJoint`]) solved inside the projected Gauss–Seidel velocity and nonlinear position
//! solvers.

use glam::{Mat3, Mat3A, Quat, Vec2, Vec3, Vec3A};

use crate::body::{RigidBodyId, normalize_quat_safe, world_inv_inertia_prenorm};
use crate::collide::any_perpendicular_unit;

mod cone_twist;
mod position;
mod velocity;

pub use cone_twist::ConeTwistJoint;
pub(crate) use cone_twist::{PreparedConeTwist, StoredConeTwist, solve_cone_twist_position};
pub(crate) use position::PreparedPositionJoints;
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
        limit_tan_window: Option<(f32, f32)>,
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
        let limit_tan_window = spec.limits.and_then(|(lo, hi)| {
            let inner_lo = lo + 2e-4;
            let inner_hi = hi - 2e-4;
            (inner_lo > -1.5 && inner_hi < 1.5 && inner_lo < inner_hi)
                .then(|| (inner_lo.tan(), inner_hi.tan()))
        });
        Self::Hinge {
            spec,
            ref_perp_a1,
            ref_perp_a2,
            ref_perp_b1,
            limit_tan_window,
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
    world_inv_inertia_prenorm(rot, local_inv_inertia)
}

#[inline]
pub(super) fn cached_joint_inv_inertia(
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

#[cfg(test)]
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

/// Checks whether the current hinge twist lies strictly inside `tan_window` (`(lo + 2e-4, hi - 2e-4)`
/// on `(-1.5, 1.5)`) without calling `atan2`, returning `Ok(())` when safely inside and
/// `Err(exact_atan2_angle)` otherwise.
#[inline]
pub(super) fn hinge_twist_inside_window(
    rot_a: Quat,
    rot_b: Quat,
    refs: [Vec3; 3],
    tan_window: Option<(f32, f32)>,
) -> Result<(), f32> {
    let u_a1 = rot_a * refs[0];
    let u_a2 = rot_a * refs[1];
    let u_b1 = rot_b * refs[2];
    let cos_x = u_b1.dot(u_a1);
    let sin_y = u_b1.dot(u_a2);
    if let Some((tan_lo, tan_hi)) = tan_window
        && cos_x > 1e-6
        && sin_y > cos_x * tan_lo
        && sin_y < cos_x * tan_hi
    {
        return Ok(());
    }
    Err(sin_y.atan2(cos_x))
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

/// Computes the symmetric 3×3 point-to-point effective inverse-mass matrix `K` inverted into a
/// NEON-aligned [`Mat3A`] via 6 symmetric cofactors, together with the pre-multiplied
/// `I_a⁻¹ [r_a]×` and `I_b⁻¹ [r_b]×` angular response matrices.
#[inline]
pub(super) fn point_to_point_inv_and_responses(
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

    let (a, d, e) = (c0.x, c0.y, c0.z);
    let (b, f, c) = (c1.y, c1.z, c2.z);
    let k00 = b * c - f * f;
    let k01 = e * f - d * c;
    let k02 = d * f - b * e;
    let det = a * k00 + d * k01 + e * k02;
    let inv_k = if det.is_finite() && det.abs() > 1e-10 {
        let inv_det = 1.0 / det;
        let k11 = a * c - e * e;
        let k12 = d * e - a * f;
        let k22 = a * b - d * d;
        Mat3A::from_cols(
            Vec3A::new(k00, k01, k02) * inv_det,
            Vec3A::new(k01, k11, k12) * inv_det,
            Vec3A::new(k02, k12, k22) * inv_det,
        )
    } else {
        let inv = |diag_i: f32| if diag_i > 1e-10 { 1.0 / diag_i } else { 0.0 };
        Mat3A::from_diagonal(Vec3::new(inv(a), inv(b), inv(c)))
    };
    (
        inv_k,
        Mat3A::from_cols(ia_c0, ia_c1, ia_c2),
        Mat3A::from_cols(ib_c0, ib_c1, ib_c2),
    )
}

/// Computes the 3x3 point-to-point effective inverse-mass matrix `K` (test helper).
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
    let diag = inv_ma + inv_mb;
    let mut k = [diag, 0.0, 0.0, diag, 0.0, diag];
    if inv_ma > 0.0 {
        add_skew_inertia(inv_ia, ra, &mut k);
    }
    if inv_mb > 0.0 {
        add_skew_inertia(inv_ib, rb, &mut k);
    }
    let [m00, m01, m02, m11, m12, m22] = k;
    Mat3::from_cols(
        Vec3::new(m00, m01, m02),
        Vec3::new(m01, m11, m12),
        Vec3::new(m02, m12, m22),
    )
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
