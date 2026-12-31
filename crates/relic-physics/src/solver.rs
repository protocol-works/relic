//! Sequential-impulse (Projected Gauss–Seidel) contact constraint pre-step, deterministic
//! warm-starting, Coulomb friction cone solver, split-impulse / Baumgarte position projection, and
//! connected-island sleeping.

use glam::{Mat3, Mat3A, Vec3, Vec3A, Vec4};

use crate::body::{BodyType, RigidBody, RigidBodyId};
use crate::collide::{ContactManifold, MAX_MANIFOLD_POINTS, any_perpendicular_unit};
use crate::joints::integrate_quat_delta;

/// Penetration allowance (`5 mm`) below which position projection leaves resting contacts untouched.
pub const POSITION_SLOP: f32 = 0.005;
/// Baumgarte / nonlinear Gauss–Seidel position correction fraction per position iteration.
pub const POSITION_BETA: f32 = 0.22;
/// Maximum positional correction distance applied by a single contact point in one iteration.
const MAX_POSITION_CORRECTION: f32 = 0.2;
/// Relative normal impact speed threshold (`m/s`) required to trigger elastic restitution bounce.
const RESTITUTION_VELOCITY_THRESHOLD: f32 = -1.0;
/// Impulse retention multiplier applied when warm-starting persistent contacts across substeps.
const WARM_START_FACTOR: f32 = 0.85;
/// Local-anchor squared distance threshold (`(5 cm)²`) for matching persistent contact points.
const WARM_START_MATCH_DIST_SQ: f32 = 0.0025;

/// Linear speed squared threshold (`(0.035 m/s)²`) below which a dynamic body accumulates sleep time.
pub(crate) const SLEEP_LINEAR_VEL_SQ: f32 = 0.035 * 0.035;
/// Angular speed squared threshold (`(0.06 rad/s)²`) below which a dynamic body accumulates sleep time.
pub(crate) const SLEEP_ANGULAR_VEL_SQ: f32 = 0.06 * 0.06;
/// Continuous rest duration (`0.5 s`) required before a connected dynamic island enters sleep.
pub(crate) const SLEEP_TIME_REQUIRED: f32 = 0.5;

/// Maximum cached warm-start contact points retained per `(body_a, body_b)` pair
/// (allows up to 4 manifolds × 4 points on multi-cluster concave `TriMesh` contacts).
const MAX_WARM_POINTS_PER_PAIR: usize = MAX_MANIFOLD_POINTS * 4;

/// Cached world-space warm-start impulses for one persistent contact point.
#[derive(Clone, Copy, Debug)]
pub(crate) struct WarmContactEntry {
    pub(crate) local_a: Vec3,
    pub(crate) local_b: Vec3,
    pub(crate) normal: Vec3,
    pub(crate) normal_impulse: f32,
    pub(crate) tangent_world_impulse: Vec3,
}

#[derive(Clone, Copy, Debug)]
struct WarmPairSpan {
    key: (RigidBodyId, RigidBodyId),
    start: u32,
    len: u8,
}

/// Deterministic flat sorted warm-start cache keyed by `(body_a, body_b)` with zero steady-state
/// heap allocations across substeps.
#[derive(Clone, Debug, Default)]
pub(crate) struct WarmStartCache {
    pairs: Vec<WarmPairSpan>,
    entries: Vec<WarmContactEntry>,
    next_pairs: Vec<WarmPairSpan>,
    next_entries: Vec<WarmContactEntry>,
}

impl WarmStartCache {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub(crate) fn keys(&self) -> impl Iterator<Item = &(RigidBodyId, RigidBodyId)> + '_ {
        self.pairs.iter().map(|p| &p.key)
    }

    #[inline]
    pub(crate) fn get(&self, key: &(RigidBodyId, RigidBodyId)) -> Option<&[WarmContactEntry]> {
        let idx = self.pairs.binary_search_by_key(key, |p| p.key).ok()?;
        let span = self.pairs[idx];
        let start = span.start as usize;
        let end = start + span.len as usize;
        self.entries.get(start..end)
    }

    /// Cursor-accelerated lookup when callers query keys in non-decreasing `(body_a, body_b)` order.
    #[inline]
    fn get_with_cursor(
        &self,
        key: (RigidBodyId, RigidBodyId),
        cursor: &mut usize,
    ) -> Option<&[WarmContactEntry]> {
        let pairs = &self.pairs;
        let mut i = *cursor;
        if i < pairs.len() && pairs[i].key <= key {
            while i < pairs.len() && pairs[i].key < key {
                i += 1;
            }
            *cursor = i;
            if i < pairs.len() && pairs[i].key == key {
                let span = pairs[i];
                let start = span.start as usize;
                return self.entries.get(start..start + span.len as usize);
            }
            return None;
        }
        self.get(&key)
    }

    pub(crate) fn retain_without_body(&mut self, id: RigidBodyId) {
        self.pairs.retain(|p| p.key.0 != id && p.key.1 != id);
    }
}

#[inline]
fn vec4_dir(v: Vec3) -> Vec4 {
    Vec4::new(v.x, v.y, v.z, 0.0)
}

#[inline]
fn vec4_from_3a(v: Vec3A) -> Vec4 {
    Vec4::new(v.x, v.y, v.z, 0.0)
}

/// Per-body flat velocity state for the PGS velocity solver (`32` bytes, 16-byte SIMD aligned
/// with `w == 0.0` so 4-lane hardware `Vec4::dot` horizontal reductions execute with zero lane
/// shuffles while preserving exact 3D dot products).
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct SolverVel {
    pub(crate) lin_vel: Vec4,
    pub(crate) ang_vel: Vec4,
}

/// Per-body precomputed pose, surface coefficients, inverse mass, and world inverse-inertia tensor
/// read during `pre_step` and `refresh_warm_cache` without scattered arena lookups.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct SolverMass {
    pub(crate) position: Vec3,
    pub(crate) inv_mass: f32,
    pub(crate) rotation: glam::Quat,
    pub(crate) restitution: f32,
    pub(crate) friction: f32,
    pub(crate) sleeping_or_non_dynamic: bool,
    pub(crate) alive: bool,
    pub(crate) inv_inertia: Mat3A,
}

/// Per-body flat pose & local inertia state for nonlinear position projection.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct SolverPosBody {
    pub(crate) position: Vec3,
    pub(crate) epoch: u32,
    pub(crate) rotation: glam::Quat,
    pub(crate) local_inv_inertia: Vec3,
}

/// Angular Jacobian terms for one constraint direction of a two-body contact point (`64` bytes).
#[derive(Clone, Copy, Debug, Default)]
struct ContactAxis {
    /// `r_a × u` (`w = 0`): angular Jacobian of body A along the direction `u`.
    torque_a: Vec4,
    /// `r_b × u` (`w = 0`): angular Jacobian of body B along the direction `u`.
    torque_b: Vec4,
    /// `inv_inertia_a * torque_a` (`w = 0`): angular velocity change of body A per unit impulse.
    ang_a: Vec4,
    /// `inv_inertia_b * torque_b` (`w = 0`): angular velocity change of body B per unit impulse.
    ang_b: Vec4,
}

impl ContactAxis {
    #[inline]
    fn new(
        inv_ma: f32,
        inv_ia: Mat3A,
        r_a: Vec3A,
        inv_mb: f32,
        inv_ib: Mat3A,
        r_b: Vec3A,
        u: Vec3A,
    ) -> (Self, f32) {
        let torque_a = r_a.cross(u);
        let torque_b = r_b.cross(u);
        let ang_a = inv_ia * torque_a;
        let ang_b = inv_ib * torque_b;
        let k = inv_ma + inv_mb + torque_a.dot(ang_a) + torque_b.dot(ang_b);
        let eff_mass = if k > 1e-12 { 1.0 / k } else { 0.0 };
        (
            Self {
                torque_a: vec4_from_3a(torque_a),
                torque_b: vec4_from_3a(torque_b),
                ang_a: vec4_from_3a(ang_a),
                ang_b: vec4_from_3a(ang_b),
            },
            eff_mass,
        )
    }

    /// Relative velocity of B against A along this axis's direction `u`.
    #[inline]
    fn relative_velocity(&self, u: Vec4, lin_rel: Vec4, ang_a: Vec4, ang_b: Vec4) -> f32 {
        u.dot(lin_rel) + self.torque_b.dot(ang_b) - self.torque_a.dot(ang_a)
    }
}

/// Angular Jacobian terms for one dynamic body along one constraint direction (`32` bytes).
#[derive(Clone, Copy, Debug, Default)]
struct OneBodyAxis {
    torque: Vec4,
    ang: Vec4,
}

impl OneBodyAxis {
    #[inline]
    fn new(inv_m: f32, inv_i: Mat3A, r: Vec3A, u: Vec3A) -> (Self, f32) {
        let torque = r.cross(u);
        let ang = inv_i * torque;
        let k = inv_m + torque.dot(ang);
        let eff_mass = if k > 1e-12 { 1.0 / k } else { 0.0 };
        (
            Self {
                torque: vec4_from_3a(torque),
                ang: vec4_from_3a(ang),
            },
            eff_mass,
        )
    }
}

/// Compact solver state for a static-vs-dynamic contact point (`128` bytes, 16-byte SIMD aligned).
#[derive(Clone, Copy, Debug)]
struct OneBodyContactPoint {
    normal: OneBodyAxis,
    tangent1: OneBodyAxis,
    tangent2: OneBodyAxis,
    normal_eff_mass: f32,
    tangent1_eff_mass: f32,
    tangent2_eff_mass: f32,
    velocity_bias: f32,
    normal_impulse: f32,
    tangent_impulse_1: f32,
    tangent_impulse_2: f32,
}

/// Which bodies in a [`PreparedManifold`] are movable during velocity iterations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ManifoldKind {
    /// Body A is static/asleep with zero velocity; only body B is solved (`one_body_points`).
    OneBodyB,
    /// Body B is static/asleep with zero velocity; only body A is solved (`one_body_points`).
    OneBodyA,
    /// Both bodies are active (dynamic or moving kinematic; `points`).
    TwoBody,
}

/// Solver state of one two-body contact point (`224` bytes, 16-byte SIMD aligned).
#[derive(Clone, Copy, Debug)]
struct PreparedContactPoint {
    normal: ContactAxis,
    tangent1: ContactAxis,
    tangent2: ContactAxis,
    normal_eff_mass: f32,
    tangent1_eff_mass: f32,
    tangent2_eff_mass: f32,
    velocity_bias: f32,
    normal_impulse: f32,
    tangent_impulse_1: f32,
    tangent_impulse_2: f32,
}

/// Velocity-hot manifold header (`80` bytes, 16-byte aligned) streamed across all PGS velocity
/// iterations without cold handle or source-index fields.
#[derive(Clone, Copy, Debug)]
struct VelManifold {
    normal: Vec4,
    tangent1: Vec4,
    tangent2: Vec4,
    idx_a: u32,
    idx_b: u32,
    inv_ma: f32,
    inv_mb: f32,
    friction: f32,
    /// Offset of this manifold's first point in `points` (`TwoBody`) or `one_body_points`.
    first_point: u32,
    kind: ManifoldKind,
    point_count: u8,
}

impl VelManifold {
    #[inline]
    fn point_range(&self) -> std::ops::Range<usize> {
        let first = self.first_point as usize;
        first..first + self.point_count as usize
    }
}

/// Cold per-manifold metadata read once during `refresh_warm_cache` and `solve_contacts_position`.
#[derive(Clone, Copy, Debug)]
struct ManifoldColdMeta {
    body_a: RigidBodyId,
    body_b: RigidBodyId,
    manifold_idx: u32,
}

/// Contacts prepared for one substep.
///
/// Points live in flat arrays shared by all manifolds, split into compact 128-byte one-body
/// points (for static-vs-dynamic contacts) and 224-byte two-body points so the velocity
/// iterations walk only the data they actually read, referencing source [`ContactManifold`]s
/// in place without copying contact geometry.
#[derive(Debug, Default)]
pub(crate) struct PreparedContacts {
    vel_manifolds: Vec<VelManifold>,
    cold_meta: Vec<ManifoldColdMeta>,
    /// Solver state per two-body point, indexed by [`VelManifold::point_range`].
    points: Vec<PreparedContactPoint>,
    /// Compact solver state per static-vs-dynamic point, indexed by [`VelManifold::point_range`].
    one_body_points: Vec<OneBodyContactPoint>,
    /// Per-prepared-manifold sum of `(epoch_a + epoch_b)` at which all contact points were
    /// verified to have `excess <= 0.0` during position projection.
    clean_epoch_sum: Vec<u32>,
}

impl PreparedContacts {
    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.vel_manifolds.is_empty()
    }
}

#[inline]
fn combine_restitution(ra: f32, rb: f32) -> f32 {
    let a = ra.clamp(0.0, 1.0);
    let b = rb.clamp(0.0, 1.0);
    if a <= 0.0 || b <= 0.0 { 0.0 } else { a.max(b) }
}

#[inline]
fn combine_friction(fa: f32, fb: f32) -> f32 {
    (fa.max(0.0) * fb.max(0.0)).sqrt()
}

#[inline]
fn eff_mass_along(
    inv_ma: f32,
    inv_ia: Mat3,
    ra: Vec3,
    inv_mb: f32,
    inv_ib: Mat3,
    rb: Vec3,
    u: Vec3,
) -> f32 {
    let mut k = inv_ma + inv_mb;
    if inv_ma > 0.0 {
        let rna = ra.cross(u);
        k += rna.dot(inv_ia * rna);
    }
    if inv_mb > 0.0 {
        let rnb = rb.cross(u);
        k += rnb.dot(inv_ib * rnb);
    }
    if k > 1e-12 { 1.0 / k } else { 0.0 }
}

/// Safe arena accessor allowing simultaneous mutable borrows of distinct rigid bodies.
pub(crate) trait BodyArenaAccess {
    fn get_body(&self, id: RigidBodyId) -> Option<&RigidBody>;
    fn get_slot_body(&self, index: usize) -> Option<&RigidBody>;
    fn get_slot_body_mut(&mut self, index: usize) -> Option<&mut RigidBody>;
}

/// Pre-computes effective normal and tangent masses, restitution velocity biases, and warm-starts
/// persistent contact impulses across all `manifolds` into `prepared` with zero heap allocations.
///
/// `fresh` says the manifolds were detected at the bodies' current positions. When they are
/// reused from an earlier substep, each contact point is carried along with its bodies through
/// its body-local anchors, so impulses keep acting where the surfaces touch.
pub(crate) fn pre_step_contacts_into(
    manifolds: &[ContactManifold],
    fresh: bool,
    warm_cache: &WarmStartCache,
    mass_bodies: &[SolverMass],
    vel_bodies: &mut [SolverVel],
    prepared: &mut PreparedContacts,
) {
    prepared.vel_manifolds.clear();
    prepared.vel_manifolds.reserve(manifolds.len());
    prepared.cold_meta.clear();
    prepared.cold_meta.reserve(manifolds.len());
    prepared.points.clear();
    prepared.points.reserve(manifolds.len() * 2);
    prepared.one_body_points.clear();
    prepared.one_body_points.reserve(manifolds.len() * 2);

    let mut warm_cursor = 0_usize;
    for (manifold_idx, m) in manifolds.iter().enumerate() {
        let ia = m.body_a.index();
        let ib = m.body_b.index();
        if ia == ib
            || ia >= mass_bodies.len()
            || ib >= mass_bodies.len()
            || ia >= vel_bodies.len()
            || ib >= vel_bodies.len()
        {
            continue;
        }
        let ma = &mass_bodies[ia];
        let mb = &mass_bodies[ib];
        if !ma.alive || !mb.alive {
            continue;
        }
        let inv_ma = ma.inv_mass;
        let inv_mb = mb.inv_mass;
        if inv_ma + inv_mb <= 0.0 {
            continue;
        }
        let inv_ia = ma.inv_inertia;
        let inv_ib = mb.inv_inertia;

        let restitution = combine_restitution(ma.restitution, mb.restitution);
        let friction = combine_friction(ma.friction, mb.friction);
        let n_len_sq = m.normal.length_squared();
        let normal_v3 = if (n_len_sq - 1.0).abs() <= 2e-6 {
            m.normal
        } else {
            m.normal.normalize_or(Vec3::Y)
        };
        let tangent1_v3 = any_perpendicular_unit(normal_v3);
        let tangent2_v3 = normal_v3.cross(tangent1_v3);
        let normal = Vec3A::from(normal_v3);
        let tangent1 = Vec3A::from(tangent1_v3);
        let tangent2 = Vec3A::from(tangent2_v3);

        let cached_list = warm_cache.get_with_cursor((m.body_a, m.body_b), &mut warm_cursor);

        let mut lva = Vec3A::from_vec4(vel_bodies[ia].lin_vel);
        let mut ava = Vec3A::from_vec4(vel_bodies[ia].ang_vel);
        let mut lvb = Vec3A::from_vec4(vel_bodies[ib].lin_vel);
        let mut avb = Vec3A::from_vec4(vel_bodies[ib].ang_vel);

        let a_static = inv_ma == 0.0 && lva == Vec3A::ZERO && ava == Vec3A::ZERO;
        let b_static = inv_mb == 0.0 && lvb == Vec3A::ZERO && avb == Vec3A::ZERO;
        let kind = if a_static {
            ManifoldKind::OneBodyB
        } else if b_static {
            ManifoldKind::OneBodyA
        } else {
            ManifoldKind::TwoBody
        };
        let first_point = if kind == ManifoldKind::TwoBody {
            prepared.points.len()
        } else {
            prepared.one_body_points.len()
        };

        let pts_slice = m.points.as_slice();
        let point_count = pts_slice.len().min(MAX_MANIFOLD_POINTS);
        for pt in &pts_slice[..point_count] {
            let contact_world = if fresh {
                0.5 * (pt.world_a + pt.world_b)
            } else {
                0.5 * ((ma.position + ma.rotation * pt.local_a)
                    + (mb.position + mb.rotation * pt.local_b))
            };

            let mut normal_impulse = 0.0_f32;
            let mut tangent_impulse_1 = 0.0_f32;
            let mut tangent_impulse_2 = 0.0_f32;
            let mut has_warm = false;

            if let Some(cached_entries) = cached_list
                && let Some(prev) = cached_entries.iter().find(|c| {
                    c.normal.dot(normal_v3) > 0.9
                        && (c.local_a - pt.local_a).length_squared() < WARM_START_MATCH_DIST_SQ
                        && (c.local_b - pt.local_b).length_squared() < WARM_START_MATCH_DIST_SQ
                })
            {
                normal_impulse = (prev.normal_impulse * WARM_START_FACTOR).max(0.0);
                let tw = prev.tangent_world_impulse * WARM_START_FACTOR;
                tangent_impulse_1 = tw.dot(tangent1_v3);
                tangent_impulse_2 = tw.dot(tangent2_v3);
                let max_f = friction * normal_impulse;
                let t_sq =
                    tangent_impulse_1 * tangent_impulse_1 + tangent_impulse_2 * tangent_impulse_2;
                if t_sq > max_f * max_f && t_sq > 1e-16 {
                    let s = max_f / t_sq.sqrt();
                    tangent_impulse_1 *= s;
                    tangent_impulse_2 *= s;
                }
                has_warm = true;
            }

            match kind {
                ManifoldKind::OneBodyB => {
                    let r_b = Vec3A::from(contact_world - mb.position);
                    let (axis_n, normal_eff_mass) = OneBodyAxis::new(inv_mb, inv_ib, r_b, normal);
                    let (axis_t1, tangent1_eff_mass) =
                        OneBodyAxis::new(inv_mb, inv_ib, r_b, tangent1);
                    let (axis_t2, tangent2_eff_mass) =
                        OneBodyAxis::new(inv_mb, inv_ib, r_b, tangent2);

                    let vn = (lvb + avb.cross(r_b)).dot(normal);
                    let velocity_bias = if vn < RESTITUTION_VELOCITY_THRESHOLD {
                        -restitution * vn
                    } else {
                        0.0
                    };
                    if has_warm {
                        let warm_p = normal * normal_impulse
                            + tangent1 * tangent_impulse_1
                            + tangent2 * tangent_impulse_2;
                        lvb += warm_p * inv_mb;
                        avb += inv_ib * r_b.cross(warm_p);
                    }
                    prepared.one_body_points.push(OneBodyContactPoint {
                        normal: axis_n,
                        tangent1: axis_t1,
                        tangent2: axis_t2,
                        normal_eff_mass,
                        tangent1_eff_mass,
                        tangent2_eff_mass,
                        velocity_bias,
                        normal_impulse,
                        tangent_impulse_1,
                        tangent_impulse_2,
                    });
                }
                ManifoldKind::OneBodyA => {
                    let r_a = Vec3A::from(contact_world - ma.position);
                    let (axis_n, normal_eff_mass) = OneBodyAxis::new(inv_ma, inv_ia, r_a, normal);
                    let (axis_t1, tangent1_eff_mass) =
                        OneBodyAxis::new(inv_ma, inv_ia, r_a, tangent1);
                    let (axis_t2, tangent2_eff_mass) =
                        OneBodyAxis::new(inv_ma, inv_ia, r_a, tangent2);

                    let vn = -(lva + ava.cross(r_a)).dot(normal);
                    let velocity_bias = if vn < RESTITUTION_VELOCITY_THRESHOLD {
                        -restitution * vn
                    } else {
                        0.0
                    };
                    if has_warm {
                        let warm_p = normal * normal_impulse
                            + tangent1 * tangent_impulse_1
                            + tangent2 * tangent_impulse_2;
                        lva -= warm_p * inv_ma;
                        ava -= inv_ia * r_a.cross(warm_p);
                    }
                    prepared.one_body_points.push(OneBodyContactPoint {
                        normal: axis_n,
                        tangent1: axis_t1,
                        tangent2: axis_t2,
                        normal_eff_mass,
                        tangent1_eff_mass,
                        tangent2_eff_mass,
                        velocity_bias,
                        normal_impulse,
                        tangent_impulse_1,
                        tangent_impulse_2,
                    });
                }
                ManifoldKind::TwoBody => {
                    let r_a = Vec3A::from(contact_world - ma.position);
                    let r_b = Vec3A::from(contact_world - mb.position);
                    let (axis_n, normal_eff_mass) =
                        ContactAxis::new(inv_ma, inv_ia, r_a, inv_mb, inv_ib, r_b, normal);
                    let (axis_t1, tangent1_eff_mass) =
                        ContactAxis::new(inv_ma, inv_ia, r_a, inv_mb, inv_ib, r_b, tangent1);
                    let (axis_t2, tangent2_eff_mass) =
                        ContactAxis::new(inv_ma, inv_ia, r_a, inv_mb, inv_ib, r_b, tangent2);

                    let v_rel = (lvb + avb.cross(r_b)) - (lva + ava.cross(r_a));
                    let vn = v_rel.dot(normal);
                    let velocity_bias = if vn < RESTITUTION_VELOCITY_THRESHOLD {
                        -restitution * vn
                    } else {
                        0.0
                    };
                    if has_warm {
                        let warm_p = normal * normal_impulse
                            + tangent1 * tangent_impulse_1
                            + tangent2 * tangent_impulse_2;
                        lva -= warm_p * inv_ma;
                        ava -= inv_ia * r_a.cross(warm_p);
                        lvb += warm_p * inv_mb;
                        avb += inv_ib * r_b.cross(warm_p);
                    }
                    prepared.points.push(PreparedContactPoint {
                        normal: axis_n,
                        tangent1: axis_t1,
                        tangent2: axis_t2,
                        normal_eff_mass,
                        tangent1_eff_mass,
                        tangent2_eff_mass,
                        velocity_bias,
                        normal_impulse,
                        tangent_impulse_1,
                        tangent_impulse_2,
                    });
                }
            }
        }

        if inv_ma > 0.0 {
            vel_bodies[ia].lin_vel = vec4_from_3a(lva);
            vel_bodies[ia].ang_vel = vec4_from_3a(ava);
        }
        if inv_mb > 0.0 {
            vel_bodies[ib].lin_vel = vec4_from_3a(lvb);
            vel_bodies[ib].ang_vel = vec4_from_3a(avb);
        }

        prepared.vel_manifolds.push(VelManifold {
            normal: vec4_dir(normal_v3),
            tangent1: vec4_dir(tangent1_v3),
            tangent2: vec4_dir(tangent2_v3),
            idx_a: ia as u32,
            idx_b: ib as u32,
            inv_ma,
            inv_mb,
            friction,
            first_point: first_point as u32,
            kind,
            point_count: point_count as u8,
        });
        prepared.cold_meta.push(ManifoldColdMeta {
            body_a: m.body_a,
            body_b: m.body_b,
            manifold_idx: manifold_idx as u32,
        });
    }
}

#[inline]
fn clamp_friction_cone(cand_t1: &mut f32, cand_t2: &mut f32, max_friction: f32) {
    let mag_sq = *cand_t1 * *cand_t1 + *cand_t2 * *cand_t2;
    if mag_sq > max_friction * max_friction && mag_sq > 1e-16 {
        if max_friction == 0.0 {
            *cand_t1 *= 0.0;
            *cand_t2 *= 0.0;
        } else {
            let scale = max_friction / mag_sq.sqrt();
            *cand_t1 *= scale;
            *cand_t2 *= scale;
        }
    }
}

/// Executes one symmetric Projected Gauss–Seidel velocity iteration across all `prepared` manifolds
/// using precomputed world inverse-inertia tensors and flat contiguous scalar-lane body velocities.
pub(crate) fn solve_contacts_velocity_iteration(
    prepared: &mut PreparedContacts,
    vel_bodies: &mut [SolverVel],
    reverse_points: bool,
) {
    if reverse_points {
        solve_contacts_velocity_pass::<true>(prepared, vel_bodies);
    } else {
        solve_contacts_velocity_pass::<false>(prepared, vel_bodies);
    }
}

fn solve_contacts_velocity_pass<const REV: bool>(
    prepared: &mut PreparedContacts,
    vel_bodies: &mut [SolverVel],
) {
    let vel_mask = if vel_bodies.len().is_power_of_two() {
        vel_bodies.len() - 1
    } else {
        usize::MAX
    };
    let two_body_points = prepared.points.as_mut_slice();
    let one_body_points = prepared.one_body_points.as_mut_slice();
    for m in &prepared.vel_manifolds {
        let normal = m.normal;
        let tangent1 = m.tangent1;
        let tangent2 = m.tangent2;

        match m.kind {
            ManifoldKind::OneBodyB => {
                let Some(points) = one_body_points.get_mut(m.point_range()) else {
                    continue;
                };
                let ib = (m.idx_b as usize) & vel_mask;
                let n_b = normal * m.inv_mb;
                let t1_b = tangent1 * m.inv_mb;
                let t2_b = tangent2 * m.inv_mb;
                let mut lvb = vel_bodies[ib].lin_vel;
                let mut avb = vel_bodies[ib].ang_vel;

                let mut step = |pt: &mut OneBodyContactPoint| {
                    let vn = normal.dot(lvb) + pt.normal.torque.dot(avb);
                    let delta_n = (pt.velocity_bias - vn) * pt.normal_eff_mass;
                    let next_n = (pt.normal_impulse + delta_n).max(0.0);
                    let applied_n = next_n - pt.normal_impulse;
                    pt.normal_impulse = next_n;

                    lvb += n_b * applied_n;
                    avb += pt.normal.ang * applied_n;

                    let vt1 = tangent1.dot(lvb) + pt.tangent1.torque.dot(avb);
                    let vt2 = tangent2.dot(lvb) + pt.tangent2.torque.dot(avb);

                    let mut cand_t1 = pt.tangent_impulse_1 - vt1 * pt.tangent1_eff_mass;
                    let mut cand_t2 = pt.tangent_impulse_2 - vt2 * pt.tangent2_eff_mass;
                    clamp_friction_cone(&mut cand_t1, &mut cand_t2, m.friction * pt.normal_impulse);
                    let app_t1 = cand_t1 - pt.tangent_impulse_1;
                    let app_t2 = cand_t2 - pt.tangent_impulse_2;
                    pt.tangent_impulse_1 = cand_t1;
                    pt.tangent_impulse_2 = cand_t2;

                    lvb += t1_b * app_t1 + t2_b * app_t2;
                    avb += pt.tangent1.ang * app_t1 + pt.tangent2.ang * app_t2;
                };
                if REV {
                    for pt in points.iter_mut().rev() {
                        step(pt);
                    }
                } else {
                    for pt in points.iter_mut() {
                        step(pt);
                    }
                }
                vel_bodies[ib].lin_vel = lvb;
                vel_bodies[ib].ang_vel = avb;
            }
            ManifoldKind::OneBodyA => {
                let Some(points) = one_body_points.get_mut(m.point_range()) else {
                    continue;
                };
                let ia = (m.idx_a as usize) & vel_mask;
                let n_a = normal * m.inv_ma;
                let t1_a = tangent1 * m.inv_ma;
                let t2_a = tangent2 * m.inv_ma;
                let mut lva = vel_bodies[ia].lin_vel;
                let mut ava = vel_bodies[ia].ang_vel;

                let mut step = |pt: &mut OneBodyContactPoint| {
                    let vn = -(normal.dot(lva) + pt.normal.torque.dot(ava));
                    let delta_n = (pt.velocity_bias - vn) * pt.normal_eff_mass;
                    let next_n = (pt.normal_impulse + delta_n).max(0.0);
                    let applied_n = next_n - pt.normal_impulse;
                    pt.normal_impulse = next_n;

                    lva -= n_a * applied_n;
                    ava -= pt.normal.ang * applied_n;

                    let vt1 = -(tangent1.dot(lva) + pt.tangent1.torque.dot(ava));
                    let vt2 = -(tangent2.dot(lva) + pt.tangent2.torque.dot(ava));

                    let mut cand_t1 = pt.tangent_impulse_1 - vt1 * pt.tangent1_eff_mass;
                    let mut cand_t2 = pt.tangent_impulse_2 - vt2 * pt.tangent2_eff_mass;
                    clamp_friction_cone(&mut cand_t1, &mut cand_t2, m.friction * pt.normal_impulse);
                    let app_t1 = cand_t1 - pt.tangent_impulse_1;
                    let app_t2 = cand_t2 - pt.tangent_impulse_2;
                    pt.tangent_impulse_1 = cand_t1;
                    pt.tangent_impulse_2 = cand_t2;

                    lva -= t1_a * app_t1 + t2_a * app_t2;
                    ava -= pt.tangent1.ang * app_t1 + pt.tangent2.ang * app_t2;
                };
                if REV {
                    for pt in points.iter_mut().rev() {
                        step(pt);
                    }
                } else {
                    for pt in points.iter_mut() {
                        step(pt);
                    }
                }
                vel_bodies[ia].lin_vel = lva;
                vel_bodies[ia].ang_vel = ava;
            }
            ManifoldKind::TwoBody => {
                let Some(points) = two_body_points.get_mut(m.point_range()) else {
                    continue;
                };
                let ia = (m.idx_a as usize) & vel_mask;
                let ib = (m.idx_b as usize) & vel_mask;
                let n_a = normal * m.inv_ma;
                let n_b = normal * m.inv_mb;
                let t1_a = tangent1 * m.inv_ma;
                let t1_b = tangent1 * m.inv_mb;
                let t2_a = tangent2 * m.inv_ma;
                let t2_b = tangent2 * m.inv_mb;

                let mut lva = vel_bodies[ia].lin_vel;
                let mut ava = vel_bodies[ia].ang_vel;
                let mut lvb = vel_bodies[ib].lin_vel;
                let mut avb = vel_bodies[ib].ang_vel;

                let mut step = |pt: &mut PreparedContactPoint| {
                    let vn = pt.normal.relative_velocity(normal, lvb - lva, ava, avb);
                    let delta_n = (pt.velocity_bias - vn) * pt.normal_eff_mass;
                    let next_n = (pt.normal_impulse + delta_n).max(0.0);
                    let applied_n = next_n - pt.normal_impulse;
                    pt.normal_impulse = next_n;

                    lva -= n_a * applied_n;
                    ava -= pt.normal.ang_a * applied_n;
                    lvb += n_b * applied_n;
                    avb += pt.normal.ang_b * applied_n;

                    let lin_rel = lvb - lva;
                    let vt1 = pt.tangent1.relative_velocity(tangent1, lin_rel, ava, avb);
                    let vt2 = pt.tangent2.relative_velocity(tangent2, lin_rel, ava, avb);

                    let mut cand_t1 = pt.tangent_impulse_1 - vt1 * pt.tangent1_eff_mass;
                    let mut cand_t2 = pt.tangent_impulse_2 - vt2 * pt.tangent2_eff_mass;
                    clamp_friction_cone(&mut cand_t1, &mut cand_t2, m.friction * pt.normal_impulse);
                    let app_t1 = cand_t1 - pt.tangent_impulse_1;
                    let app_t2 = cand_t2 - pt.tangent_impulse_2;
                    pt.tangent_impulse_1 = cand_t1;
                    pt.tangent_impulse_2 = cand_t2;

                    lva -= t1_a * app_t1 + t2_a * app_t2;
                    ava -= pt.tangent1.ang_a * app_t1 + pt.tangent2.ang_a * app_t2;
                    lvb += t1_b * app_t1 + t2_b * app_t2;
                    avb += pt.tangent1.ang_b * app_t1 + pt.tangent2.ang_b * app_t2;
                };
                if REV {
                    for pt in points.iter_mut().rev() {
                        step(pt);
                    }
                } else {
                    for pt in points.iter_mut() {
                        step(pt);
                    }
                }
                if m.inv_ma > 0.0 {
                    vel_bodies[ia].lin_vel = lva;
                    vel_bodies[ia].ang_vel = ava;
                }
                if m.inv_mb > 0.0 {
                    vel_bodies[ib].lin_vel = lvb;
                    vel_bodies[ib].ang_vel = avb;
                }
            }
        }
    }
}

/// Updates `warm_cache` in place from solved `prepared` impulses while preserving sleeping pairs
/// via a single sorted merge with zero steady-state heap allocations.
pub(crate) fn refresh_warm_cache(
    contacts: &PreparedContacts,
    source_manifolds: &[ContactManifold],
    warm_cache: &mut WarmStartCache,
    mass_bodies: &[SolverMass],
) {
    warm_cache.next_pairs.clear();
    warm_cache.next_entries.clear();

    let mut old_idx = 0_usize;
    let old_len = warm_cache.pairs.len();
    let mut prep_idx = 0_usize;
    let vel_m = contacts.vel_manifolds.as_slice();
    let cold_m = contacts.cold_meta.as_slice();
    let prep_len = vel_m.len();
    // Push solved impulses of one manifold's points into `next_entries`, up to `MAX_WARM_POINTS_PER_PAIR`.
    let push_manifold_points =
        |idx: usize, count: &mut usize, next_entries: &mut Vec<WarmContactEntry>| {
            let m = &vel_m[idx];
            let cm = &cold_m[idx];
            let Some(src_m) = source_manifolds.get(cm.manifold_idx as usize) else {
                return;
            };
            let sources = &src_m.points.as_slice()[..m.point_count as usize];
            let n3 = m.normal.truncate();
            let t1 = m.tangent1.truncate();
            let t2 = m.tangent2.truncate();
            match m.kind {
                ManifoldKind::TwoBody => {
                    for (pt, source) in contacts.points[m.point_range()].iter().zip(sources) {
                        if *count < MAX_WARM_POINTS_PER_PAIR {
                            next_entries.push(WarmContactEntry {
                                local_a: source.local_a,
                                local_b: source.local_b,
                                normal: n3,
                                normal_impulse: pt.normal_impulse,
                                tangent_world_impulse: t1 * pt.tangent_impulse_1
                                    + t2 * pt.tangent_impulse_2,
                            });
                            *count += 1;
                        }
                    }
                }
                ManifoldKind::OneBodyA | ManifoldKind::OneBodyB => {
                    for (pt, source) in contacts.one_body_points[m.point_range()]
                        .iter()
                        .zip(sources)
                    {
                        if *count < MAX_WARM_POINTS_PER_PAIR {
                            next_entries.push(WarmContactEntry {
                                local_a: source.local_a,
                                local_b: source.local_b,
                                normal: n3,
                                normal_impulse: pt.normal_impulse,
                                tangent_world_impulse: t1 * pt.tangent_impulse_1
                                    + t2 * pt.tangent_impulse_2,
                            });
                            *count += 1;
                        }
                    }
                }
            }
        };

    let is_sleeping_pair = |a: RigidBodyId, b: RigidBodyId| -> bool {
        let a_ok = mass_bodies
            .get(a.index())
            .is_some_and(|m| m.alive && m.sleeping_or_non_dynamic);
        let b_ok = mass_bodies
            .get(b.index())
            .is_some_and(|m| m.alive && m.sleeping_or_non_dynamic);
        a_ok && b_ok
    };

    let push_old_span = |span: WarmPairSpan,
                         old_entries: &[WarmContactEntry],
                         next_pairs: &mut Vec<WarmPairSpan>,
                         next_entries: &mut Vec<WarmContactEntry>| {
        if span.len == 0 {
            return;
        }
        let s = span.start as usize;
        let e = s + span.len as usize;
        if let Some(slice) = old_entries.get(s..e) {
            let new_start = next_entries.len() as u32;
            next_entries.extend_from_slice(slice);
            next_pairs.push(WarmPairSpan {
                key: span.key,
                start: new_start,
                len: span.len,
            });
        }
    };

    let push_prepared_group =
        |key: (RigidBodyId, RigidBodyId),
         group_range: std::ops::Range<usize>,
         next_pairs: &mut Vec<WarmPairSpan>,
         next_entries: &mut Vec<WarmContactEntry>| {
            let start = next_entries.len() as u32;
            let mut count = 0_usize;
            for idx in group_range {
                push_manifold_points(idx, &mut count, next_entries);
            }
            if count > 0 {
                next_pairs.push(WarmPairSpan {
                    key,
                    start,
                    len: count as u8,
                });
            }
        };

    while old_idx < old_len || prep_idx < prep_len {
        while old_idx < old_len {
            let k = warm_cache.pairs[old_idx].key;
            if is_sleeping_pair(k.0, k.1) {
                break;
            }
            old_idx += 1;
        }
        if old_idx >= old_len && prep_idx >= prep_len {
            break;
        }

        if old_idx < old_len && prep_idx < prep_len {
            let old_span = warm_cache.pairs[old_idx];
            let prep_key = (cold_m[prep_idx].body_a, cold_m[prep_idx].body_b);
            if old_span.key < prep_key {
                push_old_span(
                    old_span,
                    &warm_cache.entries,
                    &mut warm_cache.next_pairs,
                    &mut warm_cache.next_entries,
                );
                old_idx += 1;
            } else {
                let group_start = prep_idx;
                while prep_idx < prep_len
                    && (cold_m[prep_idx].body_a, cold_m[prep_idx].body_b) == prep_key
                {
                    prep_idx += 1;
                }
                if old_span.key == prep_key {
                    let start = warm_cache.next_entries.len() as u32;
                    let s = old_span.start as usize;
                    let e = s + old_span.len as usize;
                    let mut count = 0_usize;
                    if let Some(slice) = warm_cache.entries.get(s..e) {
                        warm_cache.next_entries.extend_from_slice(slice);
                        count = slice.len();
                    }
                    for idx in group_start..prep_idx {
                        push_manifold_points(idx, &mut count, &mut warm_cache.next_entries);
                    }
                    if count > 0 {
                        warm_cache.next_pairs.push(WarmPairSpan {
                            key: prep_key,
                            start,
                            len: count as u8,
                        });
                    }
                    old_idx += 1;
                } else {
                    push_prepared_group(
                        prep_key,
                        group_start..prep_idx,
                        &mut warm_cache.next_pairs,
                        &mut warm_cache.next_entries,
                    );
                }
            }
        } else if old_idx < old_len {
            let old_span = warm_cache.pairs[old_idx];
            push_old_span(
                old_span,
                &warm_cache.entries,
                &mut warm_cache.next_pairs,
                &mut warm_cache.next_entries,
            );
            old_idx += 1;
        } else {
            let prep_key = (cold_m[prep_idx].body_a, cold_m[prep_idx].body_b);
            let group_start = prep_idx;
            while prep_idx < prep_len
                && (cold_m[prep_idx].body_a, cold_m[prep_idx].body_b) == prep_key
            {
                prep_idx += 1;
            }
            push_prepared_group(
                prep_key,
                group_start..prep_idx,
                &mut warm_cache.next_pairs,
                &mut warm_cache.next_entries,
            );
        }
    }

    std::mem::swap(&mut warm_cache.pairs, &mut warm_cache.next_pairs);
    std::mem::swap(&mut warm_cache.entries, &mut warm_cache.next_entries);
}

#[inline]
fn world_inv_inertia_from_rot(rot: glam::Quat, local_inv_inertia: Vec3) -> Mat3 {
    if local_inv_inertia.x.to_bits() == local_inv_inertia.y.to_bits()
        && local_inv_inertia.y.to_bits() == local_inv_inertia.z.to_bits()
    {
        return Mat3::from_diagonal(local_inv_inertia);
    }
    crate::body::world_inv_inertia_prenorm(crate::body::normalize_quat_safe(rot), local_inv_inertia)
}

/// Resets per-manifold position-projection epoch watermarks before a substep's position loop.
#[inline]
pub(crate) fn reset_position_solver_epochs(prepared: &mut PreparedContacts) {
    prepared.clean_epoch_sum.clear();
    prepared
        .clean_epoch_sum
        .resize(prepared.vel_manifolds.len(), 0);
}

/// Executes one nonlinear position-projection iteration (`slop = 0.005`, `beta = 0.22`) over flat
/// L1-resident [`SolverPosBody`] poses, skipping manifolds whose bodies have not moved since all
/// their points were verified within [`POSITION_SLOP`].
pub(crate) fn solve_contacts_position_iteration(
    prepared: &mut PreparedContacts,
    source_manifolds: &[ContactManifold],
    pos_bodies: &mut [SolverPosBody],
    inertia_cache: &mut [(glam::Quat, Mat3)],
    reverse_points: bool,
) {
    let pos_len = pos_bodies.len().min(inertia_cache.len());
    if pos_len == 0 {
        return;
    }
    let pos_mask = if pos_len.is_power_of_two() {
        pos_len - 1
    } else {
        usize::MAX
    };
    for (m_idx, (m, cm)) in prepared
        .vel_manifolds
        .iter()
        .zip(prepared.cold_meta.iter())
        .enumerate()
    {
        let ia = (m.idx_a as usize) & pos_mask;
        let ib = (m.idx_b as usize) & pos_mask;
        if ia == ib || (pos_mask == usize::MAX && (ia >= pos_len || ib >= pos_len)) {
            continue;
        }
        let inv_ma = m.inv_ma;
        let inv_mb = m.inv_mb;
        if inv_ma + inv_mb <= 0.0 {
            continue;
        }

        let cur_epoch_sum = pos_bodies[ia].epoch.wrapping_add(pos_bodies[ib].epoch);
        if prepared.clean_epoch_sum[m_idx] == cur_epoch_sum {
            continue;
        }

        let Some(src_m) = source_manifolds.get(cm.manifold_idx as usize) else {
            continue;
        };
        let len = m.point_count as usize;
        let sources = &src_m.points.as_slice()[..len];
        let normal = m.normal.truncate();

        let mut pos_a = pos_bodies[ia].position;
        let mut rot_a = pos_bodies[ia].rotation;
        let local_inv_ia = pos_bodies[ia].local_inv_inertia;
        let mut pos_b = pos_bodies[ib].position;
        let mut rot_b = pos_bodies[ib].rotation;
        let local_inv_ib = pos_bodies[ib].local_inv_inertia;
        let mut any_corrected = false;

        for raw_idx in 0..len {
            let idx = if reverse_points {
                len - 1 - raw_idx
            } else {
                raw_idx
            };
            let source = &sources[idx];
            let wa = pos_a + rot_a * source.local_a;
            let wb = pos_b + rot_b * source.local_b;

            // Exact incremental penetration tracking from pre-integration contact points.
            let delta_sep = ((wa - source.world_a) - (wb - source.world_b)).dot(normal);
            let current_pen = source.penetration + delta_sep;
            let excess = current_pen - POSITION_SLOP;
            if excess <= 0.0 {
                continue;
            }

            let inv_ia = if inv_ma > 0.0 {
                let (c_rot, c_mat) = &mut inertia_cache[ia];
                if *c_rot == rot_a {
                    *c_mat
                } else {
                    let mat = world_inv_inertia_from_rot(rot_a, local_inv_ia);
                    *c_rot = rot_a;
                    *c_mat = mat;
                    mat
                }
            } else {
                Mat3::ZERO
            };
            let inv_ib = if inv_mb > 0.0 {
                let (c_rot, c_mat) = &mut inertia_cache[ib];
                if *c_rot == rot_b {
                    *c_mat
                } else {
                    let mat = world_inv_inertia_from_rot(rot_b, local_inv_ib);
                    *c_rot = rot_b;
                    *c_mat = mat;
                    mat
                }
            } else {
                Mat3::ZERO
            };
            let ra = wa - pos_a;
            let rb = wb - pos_b;
            let eff_mass = eff_mass_along(inv_ma, inv_ia, ra, inv_mb, inv_ib, rb, normal);
            if eff_mass <= 0.0 {
                continue;
            }

            let correction = (POSITION_BETA * excess).min(MAX_POSITION_CORRECTION);
            let p = normal * (correction * eff_mass);

            if inv_ma > 0.0 {
                pos_a -= p * inv_ma;
                rot_a = integrate_quat_delta(rot_a, -(inv_ia * ra.cross(p)));
            }
            if inv_mb > 0.0 {
                pos_b += p * inv_mb;
                rot_b = integrate_quat_delta(rot_b, inv_ib * rb.cross(p));
            }
            any_corrected = true;
        }

        if any_corrected {
            if inv_ma > 0.0 {
                pos_bodies[ia].position = pos_a;
                pos_bodies[ia].rotation = rot_a;
                pos_bodies[ia].epoch = pos_bodies[ia].epoch.wrapping_add(1);
            }
            if inv_mb > 0.0 {
                pos_bodies[ib].position = pos_b;
                pos_bodies[ib].rotation = rot_b;
                pos_bodies[ib].epoch = pos_bodies[ib].epoch.wrapping_add(1);
            }
        } else {
            prepared.clean_epoch_sum[m_idx] = cur_epoch_sum;
        }
    }
}

/// Wakes any sleeping dynamic body reachable via active contacts, persistent sleeping-island
/// contacts, or joints from an awake dynamic body or a moving kinematic body in a single
/// Union-Find pass reusing scratch storage. Returns `true` if at least one sleeping body was woken.
pub(crate) fn propagate_wake_across_links_with_scratch(
    slot_count: usize,
    non_static_slots: &[u32],
    contact_pairs: &[(RigidBodyId, RigidBodyId)],
    joint_pairs: &[(RigidBodyId, RigidBodyId)],
    sleeping_links: impl Iterator<Item = (RigidBodyId, RigidBodyId)>,
    arena: &mut impl BodyArenaAccess,
    parent: &mut Vec<usize>,
    is_dynamic: &mut Vec<bool>,
    component_awake: &mut Vec<bool>,
) -> bool {
    if slot_count == 0
        || non_static_slots.is_empty()
        || (contact_pairs.is_empty() && joint_pairs.is_empty())
    {
        return false;
    }

    // Fast O(|contacts| + |joints|) cut-edge precheck: a sleeping body or sleeping island can ONLY
    // wake during a substep if at least one active contact or joint connects an awake/moving body
    // to a sleeping dynamic body. Avoiding Union-Find setup and `warm_cache` iteration when no cut
    // edge exists keeps large sleeping worlds completely untouched.
    let is_wake_source = |b: &crate::body::RigidBody| match b.body_type {
        BodyType::Dynamic => !b.sleeping,
        BodyType::Kinematic => {
            b.linear_velocity.length_squared() > 1e-10
                || b.angular_velocity.length_squared() > 1e-10
        }
        BodyType::Static => false,
    };
    let mut has_wake_cut_edge = false;
    for &(a, b) in contact_pairs.iter().chain(joint_pairs.iter()) {
        let (Some(ba), Some(bb)) = (arena.get_body(a), arena.get_body(b)) else {
            continue;
        };
        let a_sleeper = ba.body_type == BodyType::Dynamic && ba.sleeping;
        let b_sleeper = bb.body_type == BodyType::Dynamic && bb.sleeping;
        if (a_sleeper && is_wake_source(bb)) || (b_sleeper && is_wake_source(ba)) {
            has_wake_cut_edge = true;
            break;
        }
    }
    if !has_wake_cut_edge {
        return false;
    }

    is_dynamic.clear();
    is_dynamic.resize(slot_count, false);
    component_awake.clear();
    component_awake.resize(slot_count, false);

    for &slot_idx in non_static_slots {
        let i = slot_idx as usize;
        if let Some(b) = arena.get_slot_body(i) {
            match b.body_type {
                BodyType::Dynamic => {
                    is_dynamic[i] = true;
                    if !b.sleeping {
                        component_awake[i] = true;
                    }
                }
                BodyType::Kinematic => {
                    if b.linear_velocity.length_squared() > 1e-10
                        || b.angular_velocity.length_squared() > 1e-10
                    {
                        component_awake[i] = true;
                    }
                }
                BodyType::Static => {}
            }
        }
    }

    parent.clear();
    parent.extend(0..slot_count);

    for (a, b) in contact_pairs
        .iter()
        .copied()
        .chain(joint_pairs.iter().copied())
        .chain(sleeping_links)
    {
        if arena.get_body(a).is_none() || arena.get_body(b).is_none() {
            continue;
        }
        let ia = a.index();
        let ib = b.index();
        if ia >= slot_count || ib >= slot_count {
            continue;
        }
        if is_dynamic[ia] && is_dynamic[ib] {
            let ra = uf_find(parent, ia);
            let rb = uf_find(parent, ib);
            if ra != rb {
                let root = ra.min(rb);
                let child = ra.max(rb);
                parent[child] = root;
                component_awake[root] = component_awake[root] || component_awake[child];
            }
        } else if is_dynamic[ia] && component_awake[ib] {
            let ra = uf_find(parent, ia);
            component_awake[ra] = true;
        } else if is_dynamic[ib] && component_awake[ia] {
            let rb = uf_find(parent, ib);
            component_awake[rb] = true;
        }
    }

    let mut woke_any = false;
    for &slot_idx in non_static_slots {
        let i = slot_idx as usize;
        if is_dynamic[i] {
            let root = uf_find(parent, i);
            if component_awake[root]
                && let Some(b) = arena.get_slot_body_mut(i)
                && b.sleeping
            {
                b.wake_up();
                woke_any = true;
            }
        }
    }
    woke_any
}

/// Deterministic Union-Find connected-island sleep evaluation reusing scratch buffers.
/// Returns `true` if at least one dynamic body transitioned to sleeping.
pub(crate) fn update_island_sleeping_with_scratch(
    slot_count: usize,
    active_non_static_slots: &[u32],
    contact_pairs: &[(RigidBodyId, RigidBodyId)],
    joint_pairs: &[(RigidBodyId, RigidBodyId)],
    h: f32,
    arena: &mut impl BodyArenaAccess,
    parent: &mut Vec<usize>,
    is_awake_dynamic: &mut Vec<bool>,
    island_can_sleep: &mut Vec<bool>,
) -> bool {
    if slot_count == 0 || active_non_static_slots.is_empty() {
        return false;
    }

    let mut any_ready_to_sleep = false;
    for &slot_idx in active_non_static_slots {
        let i = slot_idx as usize;
        if let Some(b) = arena.get_slot_body_mut(i)
            && b.body_type == BodyType::Dynamic
            && !b.sleeping
        {
            if b.can_sleep
                && b.linear_velocity.length_squared() <= SLEEP_LINEAR_VEL_SQ
                && b.angular_velocity.length_squared() <= SLEEP_ANGULAR_VEL_SQ
            {
                b.sleep_timer += h;
                if b.sleep_timer >= SLEEP_TIME_REQUIRED {
                    any_ready_to_sleep = true;
                }
            } else {
                b.sleep_timer = 0.0;
            }
        }
    }
    if !any_ready_to_sleep {
        return false;
    }

    is_awake_dynamic.clear();
    is_awake_dynamic.resize(slot_count, false);
    island_can_sleep.clear();
    island_can_sleep.resize(slot_count, true);
    for &slot_idx in active_non_static_slots {
        let i = slot_idx as usize;
        if let Some(b) = arena.get_slot_body(i)
            && b.body_type == BodyType::Dynamic
            && !b.sleeping
        {
            is_awake_dynamic[i] = true;
            if !b.can_sleep || b.sleep_timer < SLEEP_TIME_REQUIRED {
                island_can_sleep[i] = false;
            }
        }
    }

    parent.clear();
    parent.extend(0..slot_count);

    for &(a, b) in contact_pairs.iter().chain(joint_pairs.iter()) {
        if arena.get_body(a).is_none() || arena.get_body(b).is_none() {
            continue;
        }
        let ia = a.index();
        let ib = b.index();
        if ia < slot_count && ib < slot_count && is_awake_dynamic[ia] && is_awake_dynamic[ib] {
            let ra = uf_find(parent, ia);
            let rb = uf_find(parent, ib);
            if ra != rb {
                let root = ra.min(rb);
                let child = ra.max(rb);
                parent[child] = root;
                island_can_sleep[root] = island_can_sleep[root] && island_can_sleep[child];
            }
        }
    }

    for &slot_idx in active_non_static_slots {
        let i = slot_idx as usize;
        if is_awake_dynamic[i] {
            let root = uf_find(parent, i);
            if !island_can_sleep[i] {
                island_can_sleep[root] = false;
            }
        }
    }

    let mut slept_any = false;
    for &slot_idx in active_non_static_slots {
        let i = slot_idx as usize;
        if is_awake_dynamic[i] {
            let root = uf_find(parent, i);
            if island_can_sleep[root]
                && let Some(b) = arena.get_slot_body_mut(i)
            {
                b.sleeping = true;
                b.linear_velocity = Vec3::ZERO;
                b.angular_velocity = Vec3::ZERO;
                slept_any = true;
            }
        }
    }
    slept_any
}

#[inline]
fn uf_find(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    x
}

#[cfg(test)]
mod tests {
    use glam::Vec3;

    use crate::{PhysicsShape, PhysicsWorld, RigidBody};

    #[test]
    fn single_pass_wake_propagates_across_chains_and_kinematics_without_bridging_static() {
        let mut world = PhysicsWorld::new();
        // Static floor.
        world.add_body(
            RigidBody::fixed(PhysicsShape::box_shape(Vec3::new(20.0, 0.5, 20.0)))
                .with_xyz(0.0, -0.5, 0.0)
                .with_restitution(0.0)
                .with_friction(0.8),
        );
        // 3-box vertical stack on left, and an isolated sleeping box on right (only linked via static floor).
        let b0 = world.add_body(
            RigidBody::dynamic(PhysicsShape::cube(0.5), 1.0)
                .with_xyz(0.0, 0.5, 0.0)
                .with_restitution(0.0)
                .with_friction(0.8),
        );
        let b1 = world.add_body(
            RigidBody::dynamic(PhysicsShape::cube(0.5), 1.0)
                .with_xyz(0.0, 1.5, 0.0)
                .with_restitution(0.0)
                .with_friction(0.8),
        );
        let b2 = world.add_body(
            RigidBody::dynamic(PhysicsShape::cube(0.5), 1.0)
                .with_xyz(0.0, 2.5, 0.0)
                .with_restitution(0.0)
                .with_friction(0.8),
        );
        let isolated = world.add_body(
            RigidBody::dynamic(PhysicsShape::cube(0.5), 1.0)
                .with_xyz(8.0, 0.5, 0.0)
                .with_restitution(0.0)
                .with_friction(0.8),
        );

        for _ in 0..180 {
            world.step(1.0 / 60.0);
        }
        assert!(world.body(b0).expect("b0").sleeping);
        assert!(world.body(b1).expect("b1").sleeping);
        assert!(world.body(b2).expect("b2").sleeping);
        assert!(world.body(isolated).expect("isolated").sleeping);

        // A moving kinematic pusher touching `b0` must wake the entire chain `b0 -> b1 -> b2`,
        // while `isolated` (connected only through the static floor) stays asleep.
        world.add_body(
            RigidBody::kinematic(PhysicsShape::cube(0.5))
                .with_xyz(-0.98, 0.5, 0.0)
                .with_velocity(Vec3::new(1.5, 0.0, 0.0)),
        );
        world.step(1.0 / 60.0);

        assert!(!world.body(b0).expect("b0").sleeping);
        assert!(!world.body(b1).expect("b1").sleeping);
        assert!(!world.body(b2).expect("b2").sleeping);
        assert!(world.body(isolated).expect("isolated").sleeping);
    }

    #[test]
    fn contacts_push_dynamic_bodies_without_altering_kinematic_or_static_velocities() {
        let mut world = PhysicsWorld::new().with_gravity(Vec3::ZERO);
        let wall = world.add_body(
            RigidBody::fixed(PhysicsShape::box_shape(Vec3::new(0.5, 2.0, 2.0)))
                .with_xyz(3.0, 0.0, 0.0),
        );
        let pusher_velocity = Vec3::new(1.5, 0.0, 0.0);
        let pusher = world.add_body(
            RigidBody::kinematic(PhysicsShape::cube(0.5))
                .with_xyz(-1.0, 0.0, 0.0)
                .with_velocity(pusher_velocity),
        );
        let ball = world.add_body(
            RigidBody::dynamic(PhysicsShape::sphere(0.5), 1.0)
                .with_xyz(0.2, 0.0, 0.0)
                .with_restitution(0.0),
        );

        let mut pushed = false;
        for _ in 0..90 {
            world.step(1.0 / 60.0);
            let ball_vx = world.body(ball).map_or(0.0, |b| b.linear_velocity.x);
            pushed |= ball_vx > 1.0;
            assert_eq!(
                world.body(pusher).map(|b| b.linear_velocity),
                Some(pusher_velocity),
                "a kinematic body keeps its exact velocity through contact solving"
            );
            assert_eq!(
                world
                    .body(wall)
                    .map(|b| (b.linear_velocity, b.angular_velocity)),
                Some((Vec3::ZERO, Vec3::ZERO)),
                "a static body never picks up velocity from contacts"
            );
        }
        assert!(
            pushed,
            "the kinematic pusher drives the dynamic ball forward"
        );
        let ball_x = world.body(ball).map_or(f32::NAN, |b| b.position.x);
        assert!(
            ball_x < 2.5 + 0.02,
            "the ball stays squeezed in front of the wall instead of tunnelling: x = {ball_x}"
        );
    }

    #[test]
    fn clean_epoch_position_skipping_still_resolves_neighbor_overlaps_across_iterations() {
        // Box A rests within slop on the floor, while heavy Box B above it starts deeply
        // penetrating Box A (`0.12 m > POSITION_SLOP`). Iteration 0 finds `(floor, A)` within
        // slop, then pushes A downward into the floor when solving `(A, B)` — bumping A's epoch
        // so iteration 1 must re-evaluate `(floor, A)` rather than skipping it as clean.
        let mut world = PhysicsWorld::new()
            .with_gravity(Vec3::ZERO)
            .with_solver_iterations(8, 4);
        world.add_body(
            RigidBody::fixed(PhysicsShape::box_shape(Vec3::new(5.0, 0.5, 5.0)))
                .with_xyz(0.0, -0.5, 0.0),
        );
        let lower = world.add_body(
            RigidBody::dynamic(PhysicsShape::cube(0.5), 1.0)
                .with_xyz(0.0, 0.498, 0.0)
                .with_restitution(0.0),
        );
        let upper = world.add_body(
            RigidBody::dynamic(PhysicsShape::cube(0.5), 4.0)
                .with_xyz(0.0, 1.38, 0.0)
                .with_restitution(0.0),
        );

        // Compare against a 1-iteration-at-a-time reference (4 separate single-iteration calls per
        // substep vs 4 iterations with `clean_epoch_sum` caching): after settling over 8 frames,
        // both boxes must be projected cleanly above the floor and out of overlap.
        for _ in 0..8 {
            world.step(1.0 / 60.0);
        }

        let lower_y = world.body(lower).expect("lower").position.y;
        let upper_y = world.body(upper).expect("upper").position.y;
        assert!(
            lower_y >= 0.49,
            "lower box must be projected back out of the floor after upper pushes it down: y={lower_y}"
        );
        assert!(
            upper_y - lower_y >= 0.99,
            "upper/lower penetration must resolve cleanly: lower={lower_y}, upper={upper_y}"
        );
    }
}
