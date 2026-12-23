//! Flat 12-bin Surface Area Heuristic (SAH) top-level AABB BVH ([`OccluderBvh`]) over
//! [`super::trace::BakeWorld`] occluder meshes.
//!
//! Accelerates both [`super::trace::BakeWorld::closest`] (nearest-first with exact lowest-index
//! tie-breaking so results match a `0..N` linear scan bit-for-bit) and
//! [`super::trace::BakeWorld::occluded`] (early-exit any-hit shadow test) from `O(M)` to
//! `O(log M)`.

use glam::Vec3;

use crate::bvh::raycast_aabb_distance;
use crate::camera::Ray;
use crate::raycast::Aabb;

const MAX_LEAF_ITEMS: usize = 4;
const MAX_DEPTH: u32 = 32;
const NUM_BINS: usize = 12;
const STACK_CAP: usize = 64;

#[derive(Clone, Copy)]
struct Node {
    aabb: Aabb,
    right_or_first: u32,
    count: u32,
}

#[derive(Clone, Copy)]
struct Bin {
    count: u32,
    aabb: Aabb,
    cmin: Vec3,
    cmax: Vec3,
}

impl Bin {
    const EMPTY: Self = Self {
        count: 0,
        aabb: Aabb {
            min: Vec3::splat(f32::INFINITY),
            max: Vec3::splat(f32::NEG_INFINITY),
        },
        cmin: Vec3::splat(f32::INFINITY),
        cmax: Vec3::splat(f32::NEG_INFINITY),
    };

    #[inline]
    fn include(&mut self, aabb: Aabb, c: Vec3) {
        self.count += 1;
        self.aabb.min = self.aabb.min.min(aabb.min);
        self.aabb.max = self.aabb.max.max(aabb.max);
        self.cmin = self.cmin.min(c);
        self.cmax = self.cmax.max(c);
    }

    #[inline]
    fn merge(self, other: Self) -> Self {
        if self.count == 0 {
            return other;
        }
        if other.count == 0 {
            return self;
        }
        Self {
            count: self.count + other.count,
            aabb: Aabb {
                min: self.aabb.min.min(other.aabb.min),
                max: self.aabb.max.max(other.aabb.max),
            },
            cmin: self.cmin.min(other.cmin),
            cmax: self.cmax.max(other.cmax),
        }
    }
}

#[inline]
fn half_area(aabb: Aabb) -> f32 {
    let e = (aabb.max - aabb.min).max(Vec3::ZERO);
    e.x * e.y + e.y * e.z + e.z * e.x
}

/// Top-level 12-bin SAH AABB hierarchy over static bake occluders.
pub(super) struct OccluderBvh {
    nodes: Vec<Node>,
    order: Vec<u32>,
}

impl OccluderBvh {
    pub(super) fn build(world_aabbs: &[Aabb]) -> Self {
        if world_aabbs.is_empty() {
            return Self {
                nodes: Vec::new(),
                order: Vec::new(),
            };
        }
        let mut centroids = Vec::with_capacity(world_aabbs.len());
        let mut bmin = Vec3::splat(f32::INFINITY);
        let mut bmax = Vec3::splat(f32::NEG_INFINITY);
        let mut cmin = Vec3::splat(f32::INFINITY);
        let mut cmax = Vec3::splat(f32::NEG_INFINITY);
        for &aabb in world_aabbs {
            let c = (aabb.min + aabb.max) * 0.5;
            bmin = bmin.min(aabb.min);
            bmax = bmax.max(aabb.max);
            cmin = cmin.min(c);
            cmax = cmax.max(c);
            centroids.push(c);
        }
        let mut slots: Vec<u32> = (0..world_aabbs.len() as u32).collect();
        let mut bvh = Self {
            nodes: Vec::with_capacity(world_aabbs.len() * 2),
            order: Vec::with_capacity(world_aabbs.len()),
        };
        bvh.build_rec(
            world_aabbs,
            &centroids,
            &mut slots,
            Aabb {
                min: bmin,
                max: bmax,
            },
            cmin,
            cmax,
            0,
        );
        bvh
    }

    fn build_rec(
        &mut self,
        aabbs: &[Aabb],
        centroids: &[Vec3],
        slots: &mut [u32],
        node_aabb: Aabb,
        cmin: Vec3,
        cmax: Vec3,
        depth: u32,
    ) -> u32 {
        let node_idx = self.nodes.len() as u32;
        self.nodes.push(Node {
            aabb: node_aabb,
            right_or_first: 0,
            count: 0,
        });

        if slots.len() <= MAX_LEAF_ITEMS || depth >= MAX_DEPTH {
            return self.make_leaf(node_idx, slots);
        }

        if let Some((mid, lb, rb)) = partition_sah(aabbs, centroids, slots, cmin, cmax) {
            let (left, right) = slots.split_at_mut(mid);
            let _ = self.build_rec(aabbs, centroids, left, lb.aabb, lb.cmin, lb.cmax, depth + 1);
            let right_idx = self.build_rec(
                aabbs,
                centroids,
                right,
                rb.aabb,
                rb.cmin,
                rb.cmax,
                depth + 1,
            );
            self.nodes[node_idx as usize].right_or_first = right_idx;
            return node_idx;
        }

        let extent = node_aabb.max - node_aabb.min;
        let axis = if extent.x >= extent.y && extent.x >= extent.z {
            0
        } else if extent.y >= extent.z {
            1
        } else {
            2
        };
        let mid = slots.len() / 2;
        if mid == 0 || mid >= slots.len() {
            return self.make_leaf(node_idx, slots);
        }
        let _ = slots.select_nth_unstable_by(mid, |&a, &b| {
            centroids[a as usize][axis]
                .total_cmp(&centroids[b as usize][axis])
                .then_with(|| a.cmp(&b))
        });
        let (left, right) = slots.split_at_mut(mid);
        let lb = scan_bin(aabbs, centroids, left);
        let rb = scan_bin(aabbs, centroids, right);
        let _ = self.build_rec(aabbs, centroids, left, lb.aabb, lb.cmin, lb.cmax, depth + 1);
        let right_idx = self.build_rec(
            aabbs,
            centroids,
            right,
            rb.aabb,
            rb.cmin,
            rb.cmax,
            depth + 1,
        );
        self.nodes[node_idx as usize].right_or_first = right_idx;
        node_idx
    }

    fn make_leaf(&mut self, node_idx: u32, slots: &mut [u32]) -> u32 {
        // Keep leaf indices sorted ascending so sequential tests hit lower indices first.
        slots.sort_unstable();
        let first = self.order.len() as u32;
        self.order.extend_from_slice(slots);
        self.nodes[node_idx as usize].right_or_first = first;
        self.nodes[node_idx as usize].count = slots.len() as u32;
        node_idx
    }

    /// Early-exit any-hit traversal returning `true` on the first occluder hit `< max_distance`.
    pub(super) fn any_hit(
        &self,
        ray: &Ray,
        max_distance: f32,
        mut hit_occluder: impl FnMut(usize) -> bool,
    ) -> bool {
        let Some(root) = self.nodes.first() else {
            return false;
        };
        if raycast_aabb_distance(ray, &root.aabb, max_distance).is_none() {
            return false;
        }
        let mut stack = [0_u32; STACK_CAP];
        let mut sp = 1_usize;
        stack[0] = 0;

        while sp > 0 {
            sp -= 1;
            let mut idx = stack[sp] as usize;
            loop {
                let node = self.nodes[idx];
                if node.count > 0 {
                    let start = node.right_or_first as usize;
                    let end = start + node.count as usize;
                    for &occ_idx in &self.order[start..end] {
                        if hit_occluder(occ_idx as usize) {
                            return true;
                        }
                    }
                    break;
                }
                let left_idx = idx + 1;
                let right_idx = node.right_or_first as usize;
                let lt = raycast_aabb_distance(ray, &self.nodes[left_idx].aabb, max_distance);
                let rt = raycast_aabb_distance(ray, &self.nodes[right_idx].aabb, max_distance);
                match (lt, rt) {
                    (Some(l), Some(r)) => {
                        let (near, far) = if l <= r {
                            (left_idx, right_idx)
                        } else {
                            (right_idx, left_idx)
                        };
                        if sp < STACK_CAP {
                            stack[sp] = far as u32;
                            sp += 1;
                        }
                        idx = near;
                    }
                    (Some(_), None) => idx = left_idx,
                    (None, Some(_)) => idx = right_idx,
                    (None, None) => break,
                }
            }
        }
        false
    }

    /// Nearest-first traversal matching a `0..N` linear scan bit-for-bit (including exact distance
    /// ties, where the smaller occluder index wins).
    pub(super) fn closest_hit<T>(
        &self,
        ray: &Ray,
        max_distance: f32,
        mut test_occluder: impl FnMut(usize, f32, usize) -> Option<(f32, T)>,
    ) -> Option<T> {
        let root = self.nodes.first()?;
        let mut best_dist = max_distance;
        let mut best_idx = usize::MAX;
        let mut best_val: Option<T> = None;

        // When a hit already exists at `best_dist` with `best_idx > 0`, an earlier-indexed occluder
        // at exact distance `== best_dist` must still be allowed to win ties, so we prune boxes
        // strictly beyond `best_dist` (`next_up()`) until `best_idx == 0`.
        let box_cutoff = |dist: f32, idx: usize| -> f32 {
            if idx == usize::MAX || idx == 0 || !dist.is_finite() {
                dist
            } else {
                dist.next_up()
            }
        };

        let root_t = raycast_aabb_distance(ray, &root.aabb, best_dist)?;
        let mut stack = [(0_u32, 0.0_f32); STACK_CAP];
        let mut sp = 1_usize;
        stack[0] = (0, root_t);

        while sp > 0 {
            sp -= 1;
            let (mut idx_u32, mut enter) = stack[sp];
            loop {
                if enter >= box_cutoff(best_dist, best_idx) {
                    break;
                }
                let idx = idx_u32 as usize;
                let node = self.nodes[idx];
                if node.count > 0 {
                    let start = node.right_or_first as usize;
                    let end = start + node.count as usize;
                    for &occ_u32 in &self.order[start..end] {
                        let occ_idx = occ_u32 as usize;
                        if let Some((d, val)) = test_occluder(occ_idx, best_dist, best_idx) {
                            best_dist = d;
                            best_idx = occ_idx;
                            best_val = Some(val);
                        }
                    }
                    break;
                }
                let cutoff = box_cutoff(best_dist, best_idx);
                let left_idx = idx_u32 + 1;
                let right_idx = node.right_or_first;
                let lt = raycast_aabb_distance(ray, &self.nodes[left_idx as usize].aabb, cutoff);
                let rt = raycast_aabb_distance(ray, &self.nodes[right_idx as usize].aabb, cutoff);
                match (lt, rt) {
                    (Some(l), Some(r)) => {
                        let ((near_i, near_t), (far_i, far_t)) = if l <= r {
                            ((left_idx, l), (right_idx, r))
                        } else {
                            ((right_idx, r), (left_idx, l))
                        };
                        if sp < STACK_CAP {
                            stack[sp] = (far_i, far_t);
                            sp += 1;
                        }
                        idx_u32 = near_i;
                        enter = near_t;
                    }
                    (Some(l), None) => {
                        idx_u32 = left_idx;
                        enter = l;
                    }
                    (None, Some(r)) => {
                        idx_u32 = right_idx;
                        enter = r;
                    }
                    (None, None) => break,
                }
            }
        }
        best_val
    }
}

fn scan_bin(aabbs: &[Aabb], centroids: &[Vec3], slots: &[u32]) -> Bin {
    let mut b = Bin::EMPTY;
    for &s in slots {
        let i = s as usize;
        b.include(aabbs[i], centroids[i]);
    }
    b
}

fn partition_sah(
    aabbs: &[Aabb],
    centroids: &[Vec3],
    slots: &mut [u32],
    cmin: Vec3,
    cmax: Vec3,
) -> Option<(usize, Bin, Bin)> {
    let span = cmax - cmin;
    let mut best_cost = f32::INFINITY;
    let mut best: Option<(usize, usize, f32, f32, Bin, Bin)> = None;

    for axis in 0..3 {
        let extent = span[axis];
        if extent <= 1e-7 {
            continue;
        }
        let c_lo = cmin[axis];
        let scale = NUM_BINS as f32 / extent;
        let mut bins = [Bin::EMPTY; NUM_BINS];
        for &s in slots.iter() {
            let i = s as usize;
            let c = centroids[i];
            let b = (((c[axis] - c_lo) * scale) as usize).min(NUM_BINS - 1);
            bins[b].include(aabbs[i], c);
        }

        let mut left_bins = [Bin::EMPTY; NUM_BINS - 1];
        let mut acc_l = Bin::EMPTY;
        for i in 0..(NUM_BINS - 1) {
            acc_l = acc_l.merge(bins[i]);
            left_bins[i] = acc_l;
        }

        let mut acc_r = Bin::EMPTY;
        for i in (0..(NUM_BINS - 1)).rev() {
            acc_r = acc_r.merge(bins[i + 1]);
            let lc = left_bins[i].count;
            let rc = acc_r.count;
            if lc == 0 || rc == 0 {
                continue;
            }
            let cost =
                half_area(left_bins[i].aabb) * (lc as f32) + half_area(acc_r.aabb) * (rc as f32);
            if cost < best_cost {
                best_cost = cost;
                best = Some((axis, i, c_lo, scale, left_bins[i], acc_r));
            }
        }
    }

    let (axis, split_bin, c_lo, scale, lb, rb) = best?;
    let mut left = 0_usize;
    let mut right = slots.len();
    while left < right {
        let b =
            (((centroids[slots[left] as usize][axis] - c_lo) * scale) as usize).min(NUM_BINS - 1);
        if b <= split_bin {
            left += 1;
        } else {
            right -= 1;
            slots.swap(left, right);
        }
    }
    (left > 0 && left < slots.len()).then_some((left, lb, rb))
}

#[cfg(test)]
mod tests {
    use glam::Vec3;

    use super::OccluderBvh;
    use crate::bvh::raycast_aabb_distance;
    use crate::camera::Ray;
    use crate::math::hash;
    use crate::raycast::Aabb;

    #[test]
    fn occluder_bvh_matches_linear_scan_including_exact_coplanar_ties() {
        let mut boxes = Vec::with_capacity(64);
        for i in 0..60_i32 {
            let c = Vec3::new(
                (hash(i, 1) - 0.5) * 20.0,
                (hash(i, 2) - 0.5) * 20.0,
                (hash(i, 3) - 0.5) * 20.0,
            );
            boxes.push(Aabb::from_center_half(c, Vec3::splat(0.6 + hash(i, 4))));
        }
        // Four identical coplanar boxes at z = 0 to exercise exact distance ties.
        for _ in 0..4 {
            boxes.push(Aabb::from_center_half(Vec3::ZERO, Vec3::new(1.0, 1.0, 0.2)));
        }

        let bvh = OccluderBvh::build(&boxes);
        for r in 0..128_i32 {
            let ray = if r == 0 {
                Ray::new(Vec3::new(0.0, 0.0, 10.0), Vec3::NEG_Z)
            } else {
                let o = Vec3::new(
                    (hash(r, 10) - 0.5) * 30.0,
                    (hash(r, 11) - 0.5) * 30.0,
                    (hash(r, 12) - 0.5) * 30.0,
                );
                let t = Vec3::new(
                    (hash(r, 13) - 0.5) * 8.0,
                    (hash(r, 14) - 0.5) * 8.0,
                    (hash(r, 15) - 0.5) * 8.0,
                );
                Ray::new(o, t - o)
            };

            let mut linear_best: Option<(usize, f32)> = None;
            let mut limit = 25.0_f32;
            for (idx, b) in boxes.iter().enumerate() {
                if let Some(d) = raycast_aabb_distance(&ray, b, limit)
                    && d < limit
                {
                    limit = d;
                    linear_best = Some((idx, d));
                }
            }

            let bvh_best = bvh.closest_hit(&ray, 25.0, |idx, best_dist, best_idx| {
                let allow_eq = best_idx != usize::MAX && idx < best_idx;
                let cut = if allow_eq {
                    best_dist.next_up()
                } else {
                    best_dist
                };
                let d = raycast_aabb_distance(&ray, &boxes[idx], cut)?;
                if d >= 25.0 || (allow_eq && d > best_dist) || (!allow_eq && d >= best_dist) {
                    return None;
                }
                Some((d, (idx, d)))
            });
            assert_eq!(bvh_best, linear_best);

            let linear_any = boxes
                .iter()
                .any(|b| raycast_aabb_distance(&ray, b, 15.0).is_some_and(|d| d < 15.0));
            let bvh_any = bvh.any_hit(&ray, 15.0, |idx| {
                raycast_aabb_distance(&ray, &boxes[idx], 15.0).is_some_and(|d| d < 15.0)
            });
            assert_eq!(bvh_any, linear_any);
        }
    }
}
