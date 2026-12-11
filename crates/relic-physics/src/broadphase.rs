//! Deterministic sweep-and-prune broadphase: which pairs of bodies are close enough to hand to the
//! narrowphase in [`crate::collide`].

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

/// Deterministic `+X` sweep-and-prune broadphase returning canonical `(min_id, max_id)` candidate
/// pairs sorted in lexicographical [`RigidBodyId`] order.
///
/// Skips non-dynamic pairs (`Static–Static`, `Static–Kinematic`, `Kinematic–Kinematic`) as well as
/// `Sleeping–Sleeping` and `Sleeping–Static` pairs.
pub(crate) fn sweep_and_prune(
    proxies: &mut [BroadphaseProxy],
    out_pairs: &mut Vec<(RigidBodyId, RigidBodyId)>,
) {
    out_pairs.clear();
    if proxies.len() < 2 {
        return;
    }

    proxies.sort_unstable_by(|a, b| {
        a.aabb
            .min
            .x
            .total_cmp(&b.aabb.min.x)
            .then_with(|| a.id.cmp(&b.id))
    });

    for i in 0..proxies.len() {
        let a = proxies[i];
        let max_x = a.aabb.max.x;
        for b in &proxies[(i + 1)..] {
            if b.aabb.min.x > max_x {
                break;
            }
            // Non-short-circuiting `&` keeps this a single, well-predicted branch per candidate.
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
