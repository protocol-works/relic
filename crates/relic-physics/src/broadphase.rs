//! Dynamic BVH + SAH Static BVH broadphase pair generation for [`crate::PhysicsWorld`].

use glam::{Vec3, Vec3A};
use relic_core::Aabb;

use crate::body::{BodyType, RigidBodyId};
use crate::dynamic_bvh::{DynamicBvh, DynamicBvhProxyId};

mod static_bvh;

/// Speculative broadphase AABB padding so resting contacts remain tracked cleanly across substeps.
pub(crate) const BROADPHASE_AABB_MARGIN: f32 = 1e-3;

/// Optional incremental filter for `DetectScope::MovedBodies`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct MovedBroadphaseFilter<'a> {
    pub(crate) moved_mask: &'a [bool],
    pub(crate) prev_contacts: &'a [(RigidBodyId, RigidBodyId)],
}

#[inline]
fn half_area_3a(min: Vec3A, max: Vec3A) -> f32 {
    let e = (max - min).max(Vec3A::ZERO);
    e.x * e.y + e.y * e.z + e.z * e.x
}

#[derive(Clone, Copy, Debug)]
struct StaticLeaf {
    min: Vec3A,
    max: Vec3A,
    id: RigidBodyId,
}

#[derive(Clone, Copy, Debug)]
struct StaticBvhNode {
    min: Vec3A,
    max: Vec3A,
    right_or_first: u32,
    count: u32,
}

#[derive(Clone, Copy, Debug)]
struct ActiveBroadphaseQuery {
    slot: u32,
    id: RigidBodyId,
    is_dynamic: bool,
    tmin: Vec3A,
    tmax: Vec3A,
}

/// Persistent broadphase state combining a [`DynamicBvh`] over dynamic/kinematic bodies with a
/// flat SIMD-aligned 12-bin SAH BVH over localized static geometry (plus a tiny `wide_statics`
/// table for arena-wide floors/walls).
#[derive(Clone, Debug)]
pub(crate) struct WorldDynamicBroadphase {
    pub(crate) dynamic_tree: DynamicBvh,
    slot_proxies: Vec<Option<(DynamicBvhProxyId, RigidBodyId, BodyType, bool)>>,
    static_slot_bounds: Vec<Option<(RigidBodyId, Vec3A, Vec3A)>>,
    active_queries: Vec<ActiveBroadphaseQuery>,
    bulk_items: Vec<(Aabb, u32)>,
    bulk_proxies: Vec<DynamicBvhProxyId>,
    static_raw_inputs: Vec<(RigidBodyId, Aabb)>,
    static_nodes: Vec<StaticBvhNode>,
    static_leaves: Vec<StaticLeaf>,
    wide_statics: Vec<StaticLeaf>,
    static_built: bool,
    max_raw_id: u32,
    counts: Vec<u32>,
    pair_scratch: Vec<(RigidBodyId, RigidBodyId)>,
}

impl Default for WorldDynamicBroadphase {
    fn default() -> Self {
        Self {
            dynamic_tree: DynamicBvh::with_fatten_margin(0.05),
            slot_proxies: Vec::new(),
            static_slot_bounds: Vec::new(),
            active_queries: Vec::new(),
            bulk_items: Vec::new(),
            bulk_proxies: Vec::new(),
            static_raw_inputs: Vec::new(),
            static_nodes: Vec::new(),
            static_leaves: Vec::new(),
            wide_statics: Vec::new(),
            static_built: false,
            max_raw_id: 0,
            counts: Vec::new(),
            pair_scratch: Vec::new(),
        }
    }
}

impl WorldDynamicBroadphase {
    pub(crate) fn clear_statics(&mut self) {
        self.static_raw_inputs.clear();
        self.static_slot_bounds.clear();
        self.static_nodes.clear();
        self.static_leaves.clear();
        self.wide_statics.clear();
        self.static_built = false;
        self.max_raw_id = 0;
    }

    #[inline]
    pub(crate) fn push_static(&mut self, id: RigidBodyId, padded_aabb: Aabb) {
        self.max_raw_id = self.max_raw_id.max(id.raw());
        let idx = id.index();
        if idx >= self.static_slot_bounds.len() {
            self.static_slot_bounds.resize(idx + 1, None);
        }
        self.static_slot_bounds[idx] = Some((
            id,
            Vec3A::from(padded_aabb.min),
            Vec3A::from(padded_aabb.max),
        ));
        self.static_raw_inputs.push((id, padded_aabb));
        self.static_built = false;
    }

    /// Synchronizes all arena slots into `dynamic_tree` via a single top-down 12-bin SAH bulk build.
    pub(crate) fn rebuild_dynamic_slots(
        &mut self,
        slot_count: usize,
        mut body_info: impl FnMut(usize) -> Option<(RigidBodyId, BodyType, bool, Aabb)>,
    ) {
        self.slot_proxies.clear();
        self.slot_proxies.resize(slot_count, None);
        self.bulk_items.clear();
        let margin = Vec3::splat(BROADPHASE_AABB_MARGIN);

        for slot_idx in 0..slot_count {
            let Some((id, body_type, sleeping, unpadded)) = body_info(slot_idx) else {
                continue;
            };
            self.max_raw_id = self.max_raw_id.max(id.raw());
            if body_type == BodyType::Static {
                continue;
            }
            let tight = Aabb {
                min: unpadded.min - margin,
                max: unpadded.max + margin,
            };
            self.bulk_items.push((tight, slot_idx as u32));
            // Temporarily store metadata with a placeholder proxy ID; filled right after bulk build.
            self.slot_proxies[slot_idx] =
                Some((DynamicBvhProxyId::SENTINEL, id, body_type, sleeping));
        }

        self.dynamic_tree
            .rebuild_optimal(&self.bulk_items, &mut self.bulk_proxies);
        for (&(_, slot_u32), &proxy) in self.bulk_items.iter().zip(self.bulk_proxies.iter()) {
            if let Some(Some((p, _, _, _))) = self.slot_proxies.get_mut(slot_u32 as usize) {
                *p = proxy;
            }
        }
    }

    /// Updates a live non-static slot's cached sleeping flag and optional tight AABB without
    /// scanning the entire body arena.
    #[inline]
    pub(crate) fn sync_single_slot(
        &mut self,
        slot_idx: usize,
        id: RigidBodyId,
        body_type: BodyType,
        sleeping: bool,
        unpadded_aabb: Option<Aabb>,
    ) {
        if let Some(Some((proxy, prev_id, prev_type, prev_sleeping))) =
            self.slot_proxies.get_mut(slot_idx)
            && *prev_id == id
        {
            *prev_type = body_type;
            *prev_sleeping = sleeping;
            if let Some(unpadded) = unpadded_aabb {
                let margin = Vec3::splat(BROADPHASE_AABB_MARGIN);
                let tight = Aabb {
                    min: unpadded.min - margin,
                    max: unpadded.max + margin,
                };
                let _ = self.dynamic_tree.update(*proxy, tight, Vec3::ZERO);
            }
        }
    }

    /// Visits every static body (both arena-wide and SAH-indexed) overlapping `(qmin, qmax)`.
    pub(crate) fn query_statics_3a(
        &mut self,
        qmin: Vec3A,
        qmax: Vec3A,
        mut visit: impl FnMut(RigidBodyId),
    ) {
        self.ensure_static_bvh_built();
        for w in &self.wide_statics {
            if (w.min.cmple(qmax) & w.max.cmpge(qmin)).all() {
                visit(w.id);
            }
        }
        self.query_static_bvh(qmin, qmax, visit);
    }

    /// Updates awake/moving (or freshly mutated sleeping) non-static bodies in `dynamic_tree`
    /// (`O(1)` when still within their fattened AABB) and emits canonical sorted `(min_id, max_id)`
    /// candidate pairs in `O(K log N)` time.
    ///
    /// When `moved_filter` is `Some((body_moved, prev_contacts))` (`DetectScope::MovedBodies`),
    /// only active bodies marked in `body_moved` traverse the BVHs (`O(M log N)` where `M` is the
    /// number of bodies exceeding `CONTACT_REFRESH_TRAVEL`), while unmoved contact pairs from the
    /// previous substep are validated in `O(1)` against their updated tight AABBs.
    pub(crate) fn update_and_generate_pairs(
        &mut self,
        non_static_slots: &[u32],
        mut inspect_non_static: impl FnMut(
            u32,
            bool,
        )
            -> Option<(RigidBodyId, BodyType, bool, Aabb, Vec3, bool)>,
        moved_filter: Option<MovedBroadphaseFilter<'_>>,
        out_pairs: &mut Vec<(RigidBodyId, RigidBodyId)>,
    ) {
        out_pairs.clear();
        self.ensure_static_bvh_built();
        self.active_queries.clear();

        let margin = Vec3::splat(BROADPHASE_AABB_MARGIN);
        let mut max_raw = self.max_raw_id;
        let moved_mask = moved_filter.map(|f| f.moved_mask);

        for &slot_idx in non_static_slots {
            let i = slot_idx as usize;
            let was_cached_sleeping = self
                .slot_proxies
                .get(i)
                .and_then(|entry| *entry)
                .is_some_and(|(_, _, pt, ps)| pt == BodyType::Dynamic && ps);

            let Some((id, body_type, sleeping, unpadded, disp, needs_tree_sync)) =
                inspect_non_static(slot_idx, was_cached_sleeping)
            else {
                continue;
            };
            max_raw = max_raw.max(id.raw());
            let is_active = match body_type {
                BodyType::Dynamic => !sleeping,
                BodyType::Kinematic => true,
                BodyType::Static => false,
            };
            let tight = Aabb {
                min: unpadded.min - margin,
                max: unpadded.max + margin,
            };

            if let Some(Some((proxy, prev_id, prev_type, prev_sleeping))) =
                self.slot_proxies.get_mut(i)
                && *prev_id == id
            {
                let was_sleeping = *prev_type == BodyType::Dynamic && *prev_sleeping;
                *prev_type = body_type;
                *prev_sleeping = sleeping;
                if is_active || !was_sleeping || needs_tree_sync {
                    let _ = self.dynamic_tree.update(*proxy, tight, disp);
                }
            } else {
                if i >= self.slot_proxies.len() {
                    self.slot_proxies.resize(i + 1, None);
                }
                let proxy = self
                    .dynamic_tree
                    .insert_with_displacement(tight, disp, slot_idx);
                self.slot_proxies[i] = Some((proxy, id, body_type, sleeping));
            }

            if is_active && moved_mask.is_none_or(|mask| mask.get(i).copied().unwrap_or(false)) {
                self.active_queries.push(ActiveBroadphaseQuery {
                    slot: slot_idx,
                    id,
                    is_dynamic: body_type == BodyType::Dynamic,
                    tmin: Vec3A::from(tight.min),
                    tmax: Vec3A::from(tight.max),
                });
            }
        }

        let has_statics = !self.static_nodes.is_empty() || !self.wide_statics.is_empty();
        let active_len = self.active_queries.len();
        let total_dyn = self.dynamic_tree.proxy_count();
        let use_dual_tree = active_len >= 64 && active_len.saturating_mul(3) >= total_dyn;

        // Emit arena-wide static pairs (`floor`, perimeter walls) first in ascending `(w.id, q.id)`
        // order so floor-dominated candidate pair lists start with a long pre-sorted run.
        let mut sorted_prefix_len = 0_usize;
        if has_statics && !self.wide_statics.is_empty() {
            for w in &self.wide_statics {
                let wmin = w.min;
                let wmax = w.max;
                let wid = w.id;
                for q in &self.active_queries {
                    if q.is_dynamic && (wmin.cmple(q.tmax) & wmax.cmpge(q.tmin)).all() {
                        let pair = if q.id < wid { (q.id, wid) } else { (wid, q.id) };
                        out_pairs.push(pair);
                    }
                }
            }
            if self.wide_statics.len() == 1 && self.wide_statics[0].id.raw() == 0 {
                sorted_prefix_len = out_pairs.len();
            }
        }

        if use_dual_tree {
            // 1. Coherent dual-tree self-overlap across `dynamic_tree` (`O(N + K)`).
            self.dynamic_tree
                .query_self_tight_raw(|slot_a_u32, slot_b_u32| {
                    let sa = slot_a_u32 as usize;
                    let sb = slot_b_u32 as usize;
                    let (Some((_, id_a, type_a, sleep_a)), Some((_, id_b, type_b, sleep_b))) =
                        (self.slot_proxies[sa], self.slot_proxies[sb])
                    else {
                        return;
                    };
                    if type_a != BodyType::Dynamic && type_b != BodyType::Dynamic {
                        return;
                    }
                    let a_active = match type_a {
                        BodyType::Dynamic => !sleep_a,
                        BodyType::Kinematic => true,
                        BodyType::Static => false,
                    };
                    let b_active = match type_b {
                        BodyType::Dynamic => !sleep_b,
                        BodyType::Kinematic => true,
                        BodyType::Static => false,
                    };
                    let a_queried = a_active
                        && moved_mask.is_none_or(|mask| mask.get(sa).copied().unwrap_or(false));
                    let b_queried = b_active
                        && moved_mask.is_none_or(|mask| mask.get(sb).copied().unwrap_or(false));
                    if !a_queried && !b_queried {
                        return;
                    }
                    let pair = if id_a < id_b {
                        (id_a, id_b)
                    } else {
                        (id_b, id_a)
                    };
                    out_pairs.push(pair);
                });

            // 2. Dual-Tree `dynamic_tree` vs `static_nodes`.
            if !self.static_nodes.is_empty() {
                self.query_dual_dynamic_vs_static_bvh(moved_mask, out_pairs);
            }
        } else {
            let has_static_bvh = !self.static_nodes.is_empty();
            for idx in 0..active_len {
                let q = self.active_queries[idx];
                let slot_a = q.slot as usize;
                let id_a = q.id;
                let a_is_dyn = q.is_dynamic;
                let (amin, amax) = (q.tmin, q.tmax);

                // 1. Query Dynamic/Kinematic tree (`O(log N_dyn)`).
                self.dynamic_tree
                    .query_tight_raw(amin, amax, |_raw_proxy_b, slot_b_u32| {
                        let slot_b = slot_b_u32 as usize;
                        if slot_b == slot_a {
                            return;
                        }
                        let Some((_, id_b, type_b, sleep_b)) = self.slot_proxies[slot_b] else {
                            return;
                        };
                        let b_is_dyn = type_b == BodyType::Dynamic;
                        if !a_is_dyn && !b_is_dyn {
                            return;
                        }
                        let b_is_active = match type_b {
                            BodyType::Dynamic => !sleep_b,
                            BodyType::Kinematic => true,
                            BodyType::Static => false,
                        };
                        let b_in_query_set = b_is_active
                            && moved_mask
                                .is_none_or(|mask| mask.get(slot_b).copied().unwrap_or(false));
                        if b_in_query_set && id_a >= id_b {
                            return;
                        }
                        let pair = if id_a < id_b {
                            (id_a, id_b)
                        } else {
                            (id_b, id_a)
                        };
                        out_pairs.push(pair);
                    });

                // 2. Active Dynamic vs localized Static BVH (`Kinematic` vs `Static` never collides).
                if a_is_dyn && has_static_bvh {
                    self.query_static_bvh(amin, amax, |stat_id| {
                        let pair = if id_a < stat_id {
                            (id_a, stat_id)
                        } else {
                            (stat_id, id_a)
                        };
                        out_pairs.push(pair);
                    });
                }
            }
        }

        // 3. In `MovedBodies` scope, retain unmoved-unmoved contact pairs from the previous pass
        //    whose exact tight AABBs still overlap (`O(|prev_contacts|)`).
        if let Some(filter) = moved_filter {
            let mask = filter.moved_mask;
            let mut last_pair = (RigidBodyId::SENTINEL, RigidBodyId::SENTINEL);
            for &(raw_a, raw_b) in filter.prev_contacts {
                let (id_a, id_b) = if raw_a < raw_b {
                    (raw_a, raw_b)
                } else {
                    (raw_b, raw_a)
                };
                if (id_a, id_b) == last_pair {
                    continue;
                }
                last_pair = (id_a, id_b);
                let sa = id_a.index();
                let sb = id_b.index();
                if mask.get(sa).copied().unwrap_or(false) || mask.get(sb).copied().unwrap_or(false)
                {
                    continue;
                }
                if self.unmoved_pair_still_active_and_overlapping(id_a, id_b) {
                    out_pairs.push((id_a, id_b));
                }
            }
        }

        if sorted_prefix_len == out_pairs.len() {
            return;
        }
        let sort_slice = if sorted_prefix_len > 0 {
            let pivot = out_pairs[sorted_prefix_len - 1];
            if out_pairs[sorted_prefix_len..].iter().all(|&p| p >= pivot) {
                &mut out_pairs[sorted_prefix_len..]
            } else {
                out_pairs.as_mut_slice()
            }
        } else {
            out_pairs.as_mut_slice()
        };
        sort_pairs_by_slot_indices(
            sort_slice,
            max_raw,
            &mut self.counts,
            &mut self.pair_scratch,
        );
    }

    #[inline]
    fn unmoved_pair_still_active_and_overlapping(
        &self,
        id_a: RigidBodyId,
        id_b: RigidBodyId,
    ) -> bool {
        let Some((type_a, sleep_a, amin, amax)) = self.slot_state_and_bounds(id_a) else {
            return false;
        };
        let Some((type_b, sleep_b, bmin, bmax)) = self.slot_state_and_bounds(id_b) else {
            return false;
        };
        if type_a != BodyType::Dynamic && type_b != BodyType::Dynamic {
            return false;
        }
        if sleep_a && sleep_b {
            return false;
        }
        if (sleep_a && type_b == BodyType::Static) || (sleep_b && type_a == BodyType::Static) {
            return false;
        }
        (amin.cmple(bmax) & amax.cmpge(bmin)).all()
    }

    #[inline]
    fn slot_state_and_bounds(&self, id: RigidBodyId) -> Option<(BodyType, bool, Vec3A, Vec3A)> {
        let idx = id.index();
        if let Some(Some((proxy, cur_id, bt, sleeping))) = self.slot_proxies.get(idx)
            && *cur_id == id
        {
            let (bmin, bmax) = self.dynamic_tree.tight_bounds_by_raw_index(proxy.index());
            return Some((*bt, *sleeping, bmin, bmax));
        }
        if let Some(Some((cur_id, bmin, bmax))) = self.static_slot_bounds.get(idx)
            && *cur_id == id
        {
            return Some((BodyType::Static, false, *bmin, *bmax));
        }
        None
    }
}

#[inline]
fn sort_pairs_by_slot_indices(
    out_pairs: &mut [(RigidBodyId, RigidBodyId)],
    max_raw: u32,
    counts: &mut Vec<u32>,
    scratch: &mut Vec<(RigidBodyId, RigidBodyId)>,
) {
    let pair_count = out_pairs.len();
    if pair_count <= 1 {
        return;
    }
    let bucket_len = (max_raw as usize).saturating_add(1);
    if pair_count < 256 || pair_count < bucket_len.saturating_mul(2) || bucket_len > 16_384 {
        out_pairs.sort_unstable_by_key(|(a, b)| (u64::from(a.raw()) << 32) | u64::from(b.raw()));
        return;
    }

    counts.clear();
    counts.resize(bucket_len, 0);
    for &(_, b) in out_pairs.iter() {
        counts[b.raw() as usize] += 1;
    }
    let mut sum = 0_u32;
    for c in &mut counts[..bucket_len] {
        let cur = *c;
        *c = sum;
        sum += cur;
    }
    scratch.resize(pair_count, (RigidBodyId::SENTINEL, RigidBodyId::SENTINEL));
    for &pair in out_pairs.iter() {
        let pos = &mut counts[pair.1.raw() as usize];
        scratch[*pos as usize] = pair;
        *pos += 1;
    }

    counts[..bucket_len].fill(0);
    for &(a, _) in scratch.iter() {
        counts[a.raw() as usize] += 1;
    }
    sum = 0;
    for c in &mut counts[..bucket_len] {
        let cur = *c;
        *c = sum;
        sum += cur;
    }
    for &pair in scratch.iter() {
        let pos = &mut counts[pair.0.raw() as usize];
        out_pairs[*pos as usize] = pair;
        *pos += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use relic_core::math::hash;

    #[derive(Clone, Copy)]
    struct TestBody {
        id: RigidBodyId,
        body_type: BodyType,
        sleeping: bool,
        unpadded: Aabb,
    }

    fn should_collide_pair(
        type_a: BodyType,
        sleep_a: bool,
        type_b: BodyType,
        sleep_b: bool,
    ) -> bool {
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

    fn reference_pairs(bodies: &[TestBody]) -> Vec<(RigidBodyId, RigidBodyId)> {
        let m = Vec3::splat(BROADPHASE_AABB_MARGIN);
        let mut expected = Vec::new();
        for i in 0..bodies.len() {
            let a = bodies[i];
            let aa = Aabb {
                min: a.unpadded.min - m,
                max: a.unpadded.max + m,
            };
            for b in &bodies[(i + 1)..] {
                let bb = Aabb {
                    min: b.unpadded.min - m,
                    max: b.unpadded.max + m,
                };
                let overlap = aa.min.x <= bb.max.x
                    && aa.max.x >= bb.min.x
                    && aa.min.y <= bb.max.y
                    && aa.max.y >= bb.min.y
                    && aa.min.z <= bb.max.z
                    && aa.max.z >= bb.min.z;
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

    fn run_bvh_broadphase(
        bp: &mut WorldDynamicBroadphase,
        bodies: &[TestBody],
        rebuild: bool,
    ) -> Vec<(RigidBodyId, RigidBodyId)> {
        let max_slot = bodies.iter().map(|b| b.id.index() + 1).max().unwrap_or(0);
        let mut by_slot: Vec<Option<TestBody>> = vec![None; max_slot];
        let mut non_static_slots = Vec::new();

        if rebuild {
            bp.clear_statics();
            let m = Vec3::splat(BROADPHASE_AABB_MARGIN);
            for &b in bodies {
                by_slot[b.id.index()] = Some(b);
                if b.body_type == BodyType::Static {
                    bp.push_static(
                        b.id,
                        Aabb {
                            min: b.unpadded.min - m,
                            max: b.unpadded.max + m,
                        },
                    );
                } else {
                    non_static_slots.push(b.id.raw());
                }
            }
            bp.rebuild_dynamic_slots(max_slot, |i| {
                by_slot[i].map(|b| (b.id, b.body_type, b.sleeping, b.unpadded))
            });
        } else {
            for &b in bodies {
                by_slot[b.id.index()] = Some(b);
                if b.body_type != BodyType::Static {
                    non_static_slots.push(b.id.raw());
                }
            }
        }

        let mut out = Vec::new();
        bp.update_and_generate_pairs(
            &non_static_slots,
            |slot_idx, _| {
                by_slot[slot_idx as usize]
                    .map(|b| (b.id, b.body_type, b.sleeping, b.unpadded, Vec3::ZERO, true))
            },
            None,
            &mut out,
        );
        out
    }

    #[test]
    fn dynamic_bvh_broadphase_matches_brute_force_across_1100_bodies_giants_and_motions() {
        let mut bp = WorldDynamicBroadphase::default();
        for axis in 0..3 {
            for giants in [0_u32, 1, 5] {
                for count in [0_u32, 1, 7, 64, 400, 1_100] {
                    let length = count as f32 * 0.4;
                    let mut bodies: Vec<TestBody> = (0..count)
                        .map(|i| {
                            let at = |salt: i32| hash(i as i32, (axis as i32) * 31 + salt) - 0.5;
                            let mut center = Vec3::new(at(0), at(1), at(2)) * 6.0;
                            center[axis] = at(3) * length;
                            let mut half = Vec3::splat(0.3 + 0.4 * (at(4) + 0.5));
                            let is_giant = giants > 0 && i % (count / giants.max(1)).max(1) == 2;
                            if is_giant {
                                half = Vec3::splat(3.0);
                                half[axis] = length * (0.2 + 0.5 * (at(5) + 0.5));
                            }
                            let body_type = match i % 8 {
                                _ if is_giant => BodyType::Static,
                                0 => BodyType::Dynamic,
                                1 => BodyType::Kinematic,
                                2 | 3 => BodyType::Dynamic,
                                _ => BodyType::Static,
                            };
                            let sleeping = !is_giant && matches!(i % 8, 2 | 3);
                            TestBody {
                                id: RigidBodyId::from_parts(i * 2, i % 3),
                                body_type,
                                sleeping,
                                unpadded: Aabb::from_center_half(center, half),
                            }
                        })
                        .collect();

                    let expected = reference_pairs(&bodies);
                    let got = run_bvh_broadphase(&mut bp, &bodies, true);
                    assert_eq!(got, expected, "initial mismatch count={count} axis={axis}");

                    // Move non-static bodies incrementally (exercising Unchanged, Refitted, Reinserted)
                    // and flip some sleeping flags, then verify exact parity without rebuild!
                    for (k, b) in bodies.iter_mut().enumerate() {
                        if b.body_type != BodyType::Static {
                            let delta = if k % 7 == 0 {
                                Vec3::new(3.5, -1.2, 2.0)
                            } else if k % 3 == 0 {
                                Vec3::new(0.14, 0.05, -0.09)
                            } else {
                                Vec3::splat(0.01)
                            };
                            b.unpadded.min += delta;
                            b.unpadded.max += delta;
                            if b.body_type == BodyType::Dynamic && k % 5 == 0 {
                                b.sleeping = !b.sleeping;
                            }
                        }
                    }
                    let expected_moved = reference_pairs(&bodies);
                    let got_moved = run_bvh_broadphase(&mut bp, &bodies, false);
                    assert_eq!(
                        got_moved, expected_moved,
                        "incremental move mismatch count={count} axis={axis}"
                    );
                }
            }
        }
    }
}
