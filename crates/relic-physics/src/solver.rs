//! Sequential-impulse (Projected Gauss–Seidel) contact constraint pre-step, deterministic
//! warm-starting, Coulomb friction cone solver, split-impulse / Baumgarte position projection, and
//! connected-island sleeping.

use glam::{Mat3, Vec3};

use crate::body::{BodyType, RigidBody, RigidBodyId};
use crate::collide::{ContactManifold, ContactPoint, MAX_MANIFOLD_POINTS, any_perpendicular_unit};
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

/// Per-body flat velocity & precomputed world inverse-inertia state for the PGS velocity solver.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct SolverVelBody {
    pub(crate) lin_vel: Vec3,
    pub(crate) ang_vel: Vec3,
    pub(crate) inv_mass: f32,
    pub(crate) inv_inertia: Mat3,
}

#[derive(Clone, Copy, Debug)]
struct PreparedContactPoint {
    source: ContactPoint,
    r_a: Vec3,
    r_b: Vec3,
    eff_mass_n: f32,
    eff_mass_t1: f32,
    eff_mass_t2: f32,
    velocity_bias: f32,
    normal_impulse: f32,
    tangent_impulse_1: f32,
    tangent_impulse_2: f32,
}

impl Default for PreparedContactPoint {
    fn default() -> Self {
        Self {
            source: ContactPoint {
                world_a: Vec3::ZERO,
                world_b: Vec3::ZERO,
                local_a: Vec3::ZERO,
                local_b: Vec3::ZERO,
                penetration: 0.0,
            },
            r_a: Vec3::ZERO,
            r_b: Vec3::ZERO,
            eff_mass_n: 0.0,
            eff_mass_t1: 0.0,
            eff_mass_t2: 0.0,
            velocity_bias: 0.0,
            normal_impulse: 0.0,
            tangent_impulse_1: 0.0,
            tangent_impulse_2: 0.0,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct PreparedManifold {
    pub(crate) body_a: RigidBodyId,
    pub(crate) body_b: RigidBodyId,
    idx_a: usize,
    idx_b: usize,
    inv_ma: f32,
    inv_mb: f32,
    inv_ia: Mat3,
    inv_ib: Mat3,
    pub(crate) normal: Vec3,
    pub(crate) tangent1: Vec3,
    pub(crate) tangent2: Vec3,
    pub(crate) friction: f32,
    points: [PreparedContactPoint; MAX_MANIFOLD_POINTS],
    point_count: usize,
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
    let rna = ra.cross(u);
    let rnb = rb.cross(u);
    let k = inv_ma + inv_mb + rna.dot(inv_ia * rna) + rnb.dot(inv_ib * rnb);
    if k > 1e-12 { 1.0 / k } else { 0.0 }
}

/// Safe arena accessor allowing simultaneous mutable borrows of distinct rigid bodies.
pub(crate) trait BodyArenaAccess {
    fn get_body(&self, id: RigidBodyId) -> Option<&RigidBody>;
    fn get_slot_body(&self, index: usize) -> Option<&RigidBody>;
    fn get_slot_body_mut(&mut self, index: usize) -> Option<&mut RigidBody>;
    fn get_pair_mut(
        &mut self,
        a: RigidBodyId,
        b: RigidBodyId,
    ) -> Option<(&mut RigidBody, &mut RigidBody)>;
}

/// Pre-computes effective normal and tangent masses, restitution velocity biases, and warm-starts
/// persistent contact impulses across all `manifolds` into `prepared` with zero heap allocations.
pub(crate) fn pre_step_contacts_into(
    manifolds: &[ContactManifold],
    warm_cache: &WarmStartCache,
    arena: &impl BodyArenaAccess,
    vel_bodies: &mut [SolverVelBody],
    prepared: &mut Vec<PreparedManifold>,
) {
    prepared.clear();
    prepared.reserve(manifolds.len());

    let mut warm_cursor = 0_usize;
    for m in manifolds {
        let ia = m.body_a.index();
        let ib = m.body_b.index();
        if ia == ib || ia >= vel_bodies.len() || ib >= vel_bodies.len() {
            continue;
        }
        let (Some(ba), Some(bb)) = (arena.get_body(m.body_a), arena.get_body(m.body_b)) else {
            continue;
        };
        let inv_ma = vel_bodies[ia].inv_mass;
        let inv_mb = vel_bodies[ib].inv_mass;
        if inv_ma + inv_mb <= 0.0 {
            continue;
        }
        let inv_ia = vel_bodies[ia].inv_inertia;
        let inv_ib = vel_bodies[ib].inv_inertia;

        let restitution = combine_restitution(ba.restitution, bb.restitution);
        let friction = combine_friction(ba.friction, bb.friction);
        let normal = m.normal.normalize_or(Vec3::Y);
        let tangent1 = any_perpendicular_unit(normal);
        let tangent2 = normal.cross(tangent1).normalize_or(Vec3::Z);

        let cached_list = warm_cache.get_with_cursor((m.body_a, m.body_b), &mut warm_cursor);
        let mut pts = [PreparedContactPoint::default(); MAX_MANIFOLD_POINTS];
        let mut point_count = 0_usize;

        let mut lva = vel_bodies[ia].lin_vel;
        let mut ava = vel_bodies[ia].ang_vel;
        let mut lvb = vel_bodies[ib].lin_vel;
        let mut avb = vel_bodies[ib].ang_vel;

        for pt in m.points.iter().take(MAX_MANIFOLD_POINTS) {
            let contact_world = 0.5 * (pt.world_a + pt.world_b);
            let r_a = contact_world - ba.position;
            let r_b = contact_world - bb.position;

            let eff_mass_n = eff_mass_along(inv_ma, inv_ia, r_a, inv_mb, inv_ib, r_b, normal);
            let eff_mass_t1 = eff_mass_along(inv_ma, inv_ia, r_a, inv_mb, inv_ib, r_b, tangent1);
            let eff_mass_t2 = eff_mass_along(inv_ma, inv_ia, r_a, inv_mb, inv_ib, r_b, tangent2);

            let v_rel = (lvb + avb.cross(r_b)) - (lva + ava.cross(r_a));
            let vn = v_rel.dot(normal);
            let velocity_bias = if vn < RESTITUTION_VELOCITY_THRESHOLD {
                -restitution * vn
            } else {
                0.0
            };

            let mut normal_impulse = 0.0_f32;
            let mut tangent_impulse_1 = 0.0_f32;
            let mut tangent_impulse_2 = 0.0_f32;

            if let Some(cached_entries) = cached_list
                && let Some(prev) = cached_entries.iter().find(|c| {
                    c.normal.dot(normal) > 0.9
                        && (c.local_a - pt.local_a).length_squared() < WARM_START_MATCH_DIST_SQ
                        && (c.local_b - pt.local_b).length_squared() < WARM_START_MATCH_DIST_SQ
                })
            {
                normal_impulse = (prev.normal_impulse * WARM_START_FACTOR).max(0.0);
                let tw = prev.tangent_world_impulse * WARM_START_FACTOR;
                tangent_impulse_1 = tw.dot(tangent1);
                tangent_impulse_2 = tw.dot(tangent2);
                let max_f = friction * normal_impulse;
                let t_sq =
                    tangent_impulse_1 * tangent_impulse_1 + tangent_impulse_2 * tangent_impulse_2;
                if t_sq > max_f * max_f && t_sq > 1e-16 {
                    let s = max_f / t_sq.sqrt();
                    tangent_impulse_1 *= s;
                    tangent_impulse_2 *= s;
                }

                let warm_p = normal * normal_impulse
                    + tangent1 * tangent_impulse_1
                    + tangent2 * tangent_impulse_2;
                lva -= warm_p * inv_ma;
                ava -= inv_ia * r_a.cross(warm_p);
                lvb += warm_p * inv_mb;
                avb += inv_ib * r_b.cross(warm_p);
            }

            pts[point_count] = PreparedContactPoint {
                source: *pt,
                r_a,
                r_b,
                eff_mass_n,
                eff_mass_t1,
                eff_mass_t2,
                velocity_bias,
                normal_impulse,
                tangent_impulse_1,
                tangent_impulse_2,
            };
            point_count += 1;
        }

        vel_bodies[ia].lin_vel = lva;
        vel_bodies[ia].ang_vel = ava;
        vel_bodies[ib].lin_vel = lvb;
        vel_bodies[ib].ang_vel = avb;

        prepared.push(PreparedManifold {
            body_a: m.body_a,
            body_b: m.body_b,
            idx_a: ia,
            idx_b: ib,
            inv_ma,
            inv_mb,
            inv_ia,
            inv_ib,
            normal,
            tangent1,
            tangent2,
            friction,
            points: pts,
            point_count,
        });
    }
}

/// Executes one symmetric Projected Gauss–Seidel velocity iteration across all `prepared` manifolds
/// using precomputed world inverse-inertia tensors and flat contiguous body velocities.
pub(crate) fn solve_contacts_velocity_iteration(
    prepared: &mut [PreparedManifold],
    vel_bodies: &mut [SolverVelBody],
    reverse_points: bool,
) {
    for m in prepared.iter_mut() {
        let ia = m.idx_a;
        let ib = m.idx_b;
        let inv_ma = m.inv_ma;
        let inv_mb = m.inv_mb;
        let inv_ia = m.inv_ia;
        let inv_ib = m.inv_ib;

        let mut lva = vel_bodies[ia].lin_vel;
        let mut ava = vel_bodies[ia].ang_vel;
        let mut lvb = vel_bodies[ib].lin_vel;
        let mut avb = vel_bodies[ib].ang_vel;

        let len = m.point_count;
        for raw_idx in 0..len {
            let idx = if reverse_points {
                len - 1 - raw_idx
            } else {
                raw_idx
            };
            let pt = &mut m.points[idx];

            // 1. Non-negative normal impulse (`lambda_n >= 0`).
            let v_rel_n = (lvb + avb.cross(pt.r_b)) - (lva + ava.cross(pt.r_a));
            let vn = v_rel_n.dot(m.normal);
            let delta_n = (pt.velocity_bias - vn) * pt.eff_mass_n;
            let next_n = (pt.normal_impulse + delta_n).max(0.0);
            let applied_n = next_n - pt.normal_impulse;
            pt.normal_impulse = next_n;

            if applied_n.abs() > 0.0 {
                let pn = m.normal * applied_n;
                lva -= pn * inv_ma;
                ava -= inv_ia * pt.r_a.cross(pn);
                lvb += pn * inv_mb;
                avb += inv_ib * pt.r_b.cross(pn);
            }

            // 2. Isotropic 2D Coulomb friction cone (`|(lambda_t1, lambda_t2)| <= mu * lambda_n`).
            let v_rel_t = (lvb + avb.cross(pt.r_b)) - (lva + ava.cross(pt.r_a));
            let vt1 = v_rel_t.dot(m.tangent1);
            let vt2 = v_rel_t.dot(m.tangent2);

            let mut cand_t1 = pt.tangent_impulse_1 - vt1 * pt.eff_mass_t1;
            let mut cand_t2 = pt.tangent_impulse_2 - vt2 * pt.eff_mass_t2;
            let max_friction = m.friction * pt.normal_impulse;
            let mag_sq = cand_t1 * cand_t1 + cand_t2 * cand_t2;
            if mag_sq > max_friction * max_friction && mag_sq > 1e-16 {
                let scale = max_friction / mag_sq.sqrt();
                cand_t1 *= scale;
                cand_t2 *= scale;
            }
            let app_t1 = cand_t1 - pt.tangent_impulse_1;
            let app_t2 = cand_t2 - pt.tangent_impulse_2;
            pt.tangent_impulse_1 = cand_t1;
            pt.tangent_impulse_2 = cand_t2;

            if app_t1.abs() > 0.0 || app_t2.abs() > 0.0 {
                let pt_imp = m.tangent1 * app_t1 + m.tangent2 * app_t2;
                lva -= pt_imp * inv_ma;
                ava -= inv_ia * pt.r_a.cross(pt_imp);
                lvb += pt_imp * inv_mb;
                avb += inv_ib * pt.r_b.cross(pt_imp);
            }
        }

        vel_bodies[ia].lin_vel = lva;
        vel_bodies[ia].ang_vel = ava;
        vel_bodies[ib].lin_vel = lvb;
        vel_bodies[ib].ang_vel = avb;
    }
}

/// Updates `warm_cache` in place from solved `prepared` impulses while preserving sleeping pairs
/// via a single sorted merge with zero steady-state heap allocations.
pub(crate) fn refresh_warm_cache(
    prepared: &[PreparedManifold],
    warm_cache: &mut WarmStartCache,
    arena: &impl BodyArenaAccess,
) {
    warm_cache.next_pairs.clear();
    warm_cache.next_entries.clear();

    let mut old_idx = 0_usize;
    let old_len = warm_cache.pairs.len();
    let mut prep_idx = 0_usize;
    let prep_len = prepared.len();

    let is_sleeping_pair = |a: RigidBodyId, b: RigidBodyId| -> bool {
        let a_asleep_or_static = arena
            .get_body(a)
            .is_some_and(|ba| ba.sleeping || ba.body_type != BodyType::Dynamic);
        let b_asleep_or_static = arena
            .get_body(b)
            .is_some_and(|bb| bb.sleeping || bb.body_type != BodyType::Dynamic);
        a_asleep_or_static && b_asleep_or_static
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
         group: &[PreparedManifold],
         next_pairs: &mut Vec<WarmPairSpan>,
         next_entries: &mut Vec<WarmContactEntry>| {
            let start = next_entries.len() as u32;
            let mut count = 0_usize;
            for m in group {
                for pt in &m.points[..m.point_count] {
                    if count < MAX_WARM_POINTS_PER_PAIR {
                        next_entries.push(WarmContactEntry {
                            local_a: pt.source.local_a,
                            local_b: pt.source.local_b,
                            normal: m.normal,
                            normal_impulse: pt.normal_impulse,
                            tangent_world_impulse: m.tangent1 * pt.tangent_impulse_1
                                + m.tangent2 * pt.tangent_impulse_2,
                        });
                        count += 1;
                    }
                }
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
            let prep_key = (prepared[prep_idx].body_a, prepared[prep_idx].body_b);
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
                    && (prepared[prep_idx].body_a, prepared[prep_idx].body_b) == prep_key
                {
                    prep_idx += 1;
                }
                if old_span.key == prep_key {
                    // Sleeping pairs never have positive solver inverse mass, so this branch is
                    // unreachable in normal stepping, but preserve old entries first if ever hit.
                    let start = warm_cache.next_entries.len() as u32;
                    let s = old_span.start as usize;
                    let e = s + old_span.len as usize;
                    let mut count = 0_usize;
                    if let Some(slice) = warm_cache.entries.get(s..e) {
                        warm_cache.next_entries.extend_from_slice(slice);
                        count = slice.len();
                    }
                    for m in &prepared[group_start..prep_idx] {
                        for pt in &m.points[..m.point_count] {
                            if count < MAX_WARM_POINTS_PER_PAIR {
                                warm_cache.next_entries.push(WarmContactEntry {
                                    local_a: pt.source.local_a,
                                    local_b: pt.source.local_b,
                                    normal: m.normal,
                                    normal_impulse: pt.normal_impulse,
                                    tangent_world_impulse: m.tangent1 * pt.tangent_impulse_1
                                        + m.tangent2 * pt.tangent_impulse_2,
                                });
                                count += 1;
                            }
                        }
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
                        &prepared[group_start..prep_idx],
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
            let prep_key = (prepared[prep_idx].body_a, prepared[prep_idx].body_b);
            let group_start = prep_idx;
            while prep_idx < prep_len
                && (prepared[prep_idx].body_a, prepared[prep_idx].body_b) == prep_key
            {
                prep_idx += 1;
            }
            push_prepared_group(
                prep_key,
                &prepared[group_start..prep_idx],
                &mut warm_cache.next_pairs,
                &mut warm_cache.next_entries,
            );
        }
    }

    std::mem::swap(&mut warm_cache.pairs, &mut warm_cache.next_pairs);
    std::mem::swap(&mut warm_cache.entries, &mut warm_cache.next_entries);
}

/// Executes one nonlinear position-projection iteration (`slop = 0.005`, `beta = 0.22`) without
/// polluting linear or angular velocities.
pub(crate) fn solve_contacts_position_iteration(
    prepared: &[PreparedManifold],
    arena: &mut impl BodyArenaAccess,
    reverse_points: bool,
) {
    for m in prepared {
        let Some((ba, bb)) = arena.get_pair_mut(m.body_a, m.body_b) else {
            continue;
        };
        let inv_ma = m.inv_ma;
        let inv_mb = m.inv_mb;
        if inv_ma + inv_mb <= 0.0 {
            continue;
        }

        let len = m.point_count;
        for raw_idx in 0..len {
            let idx = if reverse_points {
                len - 1 - raw_idx
            } else {
                raw_idx
            };
            let pt = &m.points[idx];
            let wa = ba.position + ba.rotation * pt.source.local_a;
            let wb = bb.position + bb.rotation * pt.source.local_b;

            // Exact incremental penetration tracking from pre-integration contact points.
            let delta_sep = ((wa - pt.source.world_a) - (wb - pt.source.world_b)).dot(m.normal);
            let current_pen = pt.source.penetration + delta_sep;
            let excess = current_pen - POSITION_SLOP;
            if excess <= 0.0 {
                continue;
            }

            let inv_ia = ba.solver_world_inv_inertia();
            let inv_ib = bb.solver_world_inv_inertia();
            let ra = wa - ba.position;
            let rb = wb - bb.position;
            let eff_mass = eff_mass_along(inv_ma, inv_ia, ra, inv_mb, inv_ib, rb, m.normal);
            if eff_mass <= 0.0 {
                continue;
            }

            let correction = (POSITION_BETA * excess).min(MAX_POSITION_CORRECTION);
            let p = m.normal * (correction * eff_mass);

            ba.position -= p * inv_ma;
            if inv_ma > 0.0 {
                ba.rotation = integrate_quat_delta(ba.rotation, -(inv_ia * ra.cross(p)));
            }
            bb.position += p * inv_mb;
            if inv_mb > 0.0 {
                bb.rotation = integrate_quat_delta(bb.rotation, inv_ib * rb.cross(p));
            }
        }
    }
}

/// Wakes any sleeping dynamic body reachable via active contacts or joints from an awake dynamic
/// body or a moving kinematic body in a single Union-Find pass reusing scratch storage.
pub(crate) fn propagate_wake_across_links_with_scratch(
    slot_count: usize,
    contact_pairs: &[(RigidBodyId, RigidBodyId)],
    joint_pairs: &[(RigidBodyId, RigidBodyId)],
    arena: &mut impl BodyArenaAccess,
    parent: &mut Vec<usize>,
    is_dynamic: &mut Vec<bool>,
    component_awake: &mut Vec<bool>,
) {
    if slot_count == 0 || (contact_pairs.is_empty() && joint_pairs.is_empty()) {
        return;
    }

    is_dynamic.clear();
    is_dynamic.resize(slot_count, false);
    component_awake.clear();
    component_awake.resize(slot_count, false);

    let mut any_sleeping_dynamic = false;
    for i in 0..slot_count {
        if let Some(b) = arena.get_slot_body(i) {
            match b.body_type {
                BodyType::Dynamic => {
                    is_dynamic[i] = true;
                    if b.sleeping {
                        any_sleeping_dynamic = true;
                    } else {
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
    if !any_sleeping_dynamic {
        return;
    }

    parent.clear();
    parent.extend(0..slot_count);

    for &(a, b) in contact_pairs.iter().chain(joint_pairs.iter()) {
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

    for (i, &dyn_body) in is_dynamic.iter().enumerate() {
        if dyn_body {
            let root = uf_find(parent, i);
            if component_awake[root]
                && let Some(b) = arena.get_slot_body_mut(i)
                && b.sleeping
            {
                b.wake_up();
            }
        }
    }
}

/// Deterministic Union-Find connected-island sleep evaluation reusing scratch buffers.
pub(crate) fn update_island_sleeping_with_scratch(
    slot_count: usize,
    contact_pairs: &[(RigidBodyId, RigidBodyId)],
    joint_pairs: &[(RigidBodyId, RigidBodyId)],
    h: f32,
    arena: &mut impl BodyArenaAccess,
    parent: &mut Vec<usize>,
    is_awake_dynamic: &mut Vec<bool>,
    island_can_sleep: &mut Vec<bool>,
) {
    if slot_count == 0 {
        return;
    }

    parent.clear();
    parent.extend(0..slot_count);
    is_awake_dynamic.clear();
    is_awake_dynamic.resize(slot_count, false);
    island_can_sleep.clear();
    island_can_sleep.resize(slot_count, true);

    for i in 0..slot_count {
        if let Some(b) = arena.get_slot_body_mut(i)
            && b.body_type == BodyType::Dynamic
            && !b.sleeping
        {
            is_awake_dynamic[i] = true;
            if b.can_sleep
                && b.linear_velocity.length_squared() <= SLEEP_LINEAR_VEL_SQ
                && b.angular_velocity.length_squared() <= SLEEP_ANGULAR_VEL_SQ
            {
                b.sleep_timer += h;
            } else {
                b.sleep_timer = 0.0;
            }
            if !b.can_sleep || b.sleep_timer < SLEEP_TIME_REQUIRED {
                island_can_sleep[i] = false;
            }
        }
    }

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

    for i in 0..slot_count {
        if is_awake_dynamic[i] {
            let root = uf_find(parent, i);
            if !island_can_sleep[i] {
                island_can_sleep[root] = false;
            }
        }
    }

    for (i, &awake) in is_awake_dynamic.iter().enumerate() {
        if awake {
            let root = uf_find(parent, i);
            if island_can_sleep[root]
                && let Some(b) = arena.get_slot_body_mut(i)
            {
                b.sleeping = true;
                b.linear_velocity = Vec3::ZERO;
                b.angular_velocity = Vec3::ZERO;
            }
        }
    }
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
}
