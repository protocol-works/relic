//! Deterministic sweep-and-prune broadphase: which pairs of bodies are close enough to hand to the
//! narrowphase in [`crate::collide`].

use glam::Vec4;
use relic_core::Aabb;

use crate::body::{BodyType, RigidBodyId};

/// Speculative broadphase AABB padding so resting contacts remain tracked cleanly across substeps.
pub(crate) const BROADPHASE_AABB_MARGIN: f32 = 1e-3;

/// Lightweight broadphase proxy for deterministic `+X` sweep-and-prune.
#[derive(Clone, Copy, Debug)]
pub(crate) struct BroadphaseProxy {
    pub(crate) id: RigidBodyId,
    pub(crate) body_type: BodyType,
    pub(crate) sleeping: bool,
    pub(crate) aabb: Aabb,
}

/// Reusable Structure-of-Arrays AABB scratch buffers for 4-wide SIMD sweep-and-prune.
#[derive(Default)]
pub(crate) struct BroadphaseSoa {
    min_x: Vec<f32>,
    min_y: Vec<f32>,
    max_y: Vec<f32>,
    min_z: Vec<f32>,
    max_z: Vec<f32>,
}

/// Deterministic `+X` sweep-and-prune broadphase returning canonical `(min_id, max_id)` candidate
/// pairs sorted in lexicographical [`RigidBodyId`] order.
///
/// Uses 4-wide SoA `Vec4` overlap checks over sorted proxy bounds with zero steady-state
/// allocations. Skips non-dynamic pairs (`Static–Static`, `Static–Kinematic`,
/// `Kinematic–Kinematic`) as well as `Sleeping–Sleeping` and `Sleeping–Static` pairs.
pub(crate) fn sweep_and_prune(
    proxies: &mut [BroadphaseProxy],
    soa: &mut BroadphaseSoa,
    out_pairs: &mut Vec<(RigidBodyId, RigidBodyId)>,
) {
    out_pairs.clear();
    let n = proxies.len();
    if n < 2 {
        return;
    }

    proxies.sort_unstable_by(|a, b| {
        a.aabb
            .min
            .x
            .total_cmp(&b.aabb.min.x)
            .then_with(|| a.id.cmp(&b.id))
    });

    soa.min_x.clear();
    soa.min_y.clear();
    soa.max_y.clear();
    soa.min_z.clear();
    soa.max_z.clear();
    soa.min_x.reserve(n);
    soa.min_y.reserve(n);
    soa.max_y.reserve(n);
    soa.min_z.reserve(n);
    soa.max_z.reserve(n);
    for p in proxies.iter() {
        soa.min_x.push(p.aabb.min.x);
        soa.min_y.push(p.aabb.min.y);
        soa.max_y.push(p.aabb.max.y);
        soa.min_z.push(p.aabb.min.z);
        soa.max_z.push(p.aabb.max.z);
    }

    let min_x_s = soa.min_x.as_slice();
    let min_y_s = soa.min_y.as_slice();
    let max_y_s = soa.max_y.as_slice();
    let min_z_s = soa.min_z.as_slice();
    let max_z_s = soa.max_z.as_slice();

    for i in 0..n {
        let a = proxies[i];
        let max_x = a.aabb.max.x;
        let a_max_x = Vec4::splat(max_x);
        let a_min_y = Vec4::splat(a.aabb.min.y);
        let a_max_y = Vec4::splat(a.aabb.max.y);
        let a_min_z = Vec4::splat(a.aabb.min.z);
        let a_max_z = Vec4::splat(a.aabb.max.z);

        let mut j = i + 1;
        let mut hit_x_end = false;
        while j + 4 <= n {
            let b_min_x = Vec4::from_slice(&min_x_s[j..j + 4]);
            let x_ok = b_min_x.cmple(a_max_x);
            let x_mask = x_ok.bitmask();
            if x_mask == 0 {
                hit_x_end = true;
                break;
            }
            let b_min_y = Vec4::from_slice(&min_y_s[j..j + 4]);
            let b_max_y = Vec4::from_slice(&max_y_s[j..j + 4]);
            let b_min_z = Vec4::from_slice(&min_z_s[j..j + 4]);
            let b_max_z = Vec4::from_slice(&max_z_s[j..j + 4]);

            let hit = x_ok
                & a_min_y.cmple(b_max_y)
                & a_max_y.cmpge(b_min_y)
                & a_min_z.cmple(b_max_z)
                & a_max_z.cmpge(b_min_z);
            let mut mask = hit.bitmask();
            while mask != 0 {
                let lane = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let b = proxies[j + lane];
                if should_collide_pair(a.body_type, a.sleeping, b.body_type, b.sleeping) {
                    let pair = if a.id < b.id {
                        (a.id, b.id)
                    } else {
                        (b.id, a.id)
                    };
                    out_pairs.push(pair);
                }
            }
            if x_mask != 0b1111 {
                hit_x_end = true;
                break;
            }
            j += 4;
        }

        if !hit_x_end {
            for b in &proxies[j..n] {
                if b.aabb.min.x > max_x {
                    break;
                }
                let overlaps_yz = (a.aabb.min.y <= b.aabb.max.y)
                    & (a.aabb.max.y >= b.aabb.min.y)
                    & (a.aabb.min.z <= b.aabb.max.z)
                    & (a.aabb.max.z >= b.aabb.min.z);
                if !overlaps_yz {
                    continue;
                }
                if !should_collide_pair(a.body_type, a.sleeping, b.body_type, b.sleeping) {
                    continue;
                }
                let pair = if a.id < b.id {
                    (a.id, b.id)
                } else {
                    (b.id, a.id)
                };
                out_pairs.push(pair);
            }
        }
    }

    // Live bodies have unique slot indices, so ordering by the packed index pair is the same as
    // ordering by the full ids, with one integer comparison instead of four.
    out_pairs.sort_unstable_by_key(|(a, b)| (u64::from(a.raw()) << 32) | u64::from(b.raw()));
}

#[inline]
fn should_collide_pair(type_a: BodyType, sleep_a: bool, type_b: BodyType, sleep_b: bool) -> bool {
    // At least one body must be Dynamic for contact forces to have an effect.
    if type_a != BodyType::Dynamic && type_b != BodyType::Dynamic {
        return false;
    }
    if sleep_a && sleep_b {
        return false;
    }
    if (sleep_a && type_b == BodyType::Static) || (sleep_b && type_a == BodyType::Static) {
        return false;
    }
    true
}

#[cfg(test)]
mod tests {
    use glam::Vec3;

    use super::*;

    fn reference_pairs(proxies: &[BroadphaseProxy]) -> Vec<(RigidBodyId, RigidBodyId)> {
        let mut expected = Vec::new();
        for i in 0..proxies.len() {
            for j in (i + 1)..proxies.len() {
                let a = proxies[i];
                let b = proxies[j];
                let overlap = a.aabb.min.x <= b.aabb.max.x
                    && a.aabb.max.x >= b.aabb.min.x
                    && a.aabb.min.y <= b.aabb.max.y
                    && a.aabb.max.y >= b.aabb.min.y
                    && a.aabb.min.z <= b.aabb.max.z
                    && a.aabb.max.z >= b.aabb.min.z;
                if overlap && should_collide_pair(a.body_type, a.sleeping, b.body_type, b.sleeping)
                {
                    let pair = if a.id < b.id {
                        (a.id, b.id)
                    } else {
                        (b.id, a.id)
                    };
                    expected.push(pair);
                }
            }
        }
        expected.sort_unstable_by_key(|(a, b)| (u64::from(a.raw()) << 32) | u64::from(b.raw()));
        expected
    }

    #[test]
    fn simd_sweep_and_prune_matches_reference_across_counts_and_states() {
        let mut soa = BroadphaseSoa::default();
        let mut got = Vec::new();

        for count in [0_usize, 1, 2, 3, 4, 5, 7, 13, 37, 64] {
            let mut proxies: Vec<BroadphaseProxy> = (0..count)
                .map(|i| {
                    let f = i as f32;
                    let center = Vec3::new(
                        (f * 3.17).sin() * 4.0,
                        (f * 2.31).cos() * 3.0,
                        (f * 1.73).sin() * 4.0,
                    );
                    let half = Vec3::new(
                        0.4 + (i % 4) as f32 * 0.35,
                        0.4 + (i % 3) as f32 * 0.35,
                        0.4 + (i % 5) as f32 * 0.25,
                    );
                    let body_type = match i % 5 {
                        0 => BodyType::Static,
                        1 => BodyType::Kinematic,
                        _ => BodyType::Dynamic,
                    };
                    let sleeping = body_type == BodyType::Dynamic && (i % 4 == 3);
                    BroadphaseProxy {
                        id: RigidBodyId::from_parts(i as u32, 0),
                        body_type,
                        sleeping,
                        aabb: Aabb::from_center_half(center, half),
                    }
                })
                .collect();

            let expected = reference_pairs(&proxies);
            sweep_and_prune(&mut proxies, &mut soa, &mut got);
            assert_eq!(got, expected, "mismatch for count={count}");
        }
    }
}
