//! Flat 12-bin Surface Area Heuristic (SAH) Bounding Volume Hierarchy over [`PhysicsWorld`] rigid
//! bodies, accelerating `O(log N)` [`PhysicsWorld::raycast`], [`PhysicsWorld::sweep_sphere`], and
//! character AABB overlap queries.

use std::sync::OnceLock;

use glam::Vec3;
use relic_core::{Aabb, Ray};

use super::{BodyArenaEntry, PhysicsWorld};
use crate::body::{RigidBodyId, normalize_quat_safe};
use crate::query::{
    PhysicsRayHit, SweepHit, raycast_shape, sweep_capsule_shape, sweep_sphere_shape,
};

const NUM_SAH_BINS: usize = 12;
const MAX_LEAF_BODIES: usize = 4;
const MAX_TREE_DEPTH: u32 = 48;
const TRAVERSAL_STACK_CAP: usize = 64;
const SLAB_PAD_EPS: f32 = 2e-6;

/// Minimum live-body count above which [`PhysicsWorld`] builds a [`BodyBvh`] for spatial queries.
pub(super) const QUERY_BVH_MIN_BODIES: usize = 16;

/// Lazily populated, `Send + Sync` query-BVH cache owned by [`super::PhysicsWorld`].
///
/// Mutating world methods call [`Self::invalidate`] in `O(1)`; immutable query methods call
/// [`Self::get_or_build`] to build the SAH BVH once after the latest mutation.
#[derive(Default)]
pub(super) struct QueryBvhCache(OnceLock<BodyBvh>);

impl Clone for QueryBvhCache {
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl std::fmt::Debug for QueryBvhCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("QueryBvhCache").finish_non_exhaustive()
    }
}

impl QueryBvhCache {
    #[inline]
    pub(super) fn invalidate(&mut self) {
        let _ = self.0.take();
    }

    #[inline]
    pub(super) fn get_or_build(&self, slots: &[BodyArenaEntry]) -> &BodyBvh {
        self.0.get_or_init(|| BodyBvh::build(slots))
    }
}

/// Leaf entry referencing a live rigid body slot and its cached world-space [`Aabb`].
#[derive(Clone, Copy, Debug)]
pub(super) struct BodyBvhEntry {
    pub(super) slot_index: u32,
    pub(super) generation: u32,
    pub(super) aabb: Aabb,
}

#[derive(Clone, Copy, Debug)]
struct BodyBvhNode {
    aabb: Aabb,
    /// Internal (`count == 0`): right child index in `nodes` (left child is `idx + 1`).
    /// Leaf (`count > 0`): starting index in `entries`.
    right_or_first: u32,
    count: u32,
}

#[derive(Clone, Copy)]
struct BuildItem {
    entry: BodyBvhEntry,
    centroid: Vec3,
}

#[derive(Clone, Copy)]
struct SahBin {
    count: u32,
    aabb: Aabb,
}

impl SahBin {
    const EMPTY: Self = Self {
        count: 0,
        aabb: Aabb {
            min: Vec3::splat(f32::INFINITY),
            max: Vec3::splat(f32::NEG_INFINITY),
        },
    };

    #[inline]
    fn include(&mut self, aabb: Aabb) {
        self.count += 1;
        self.aabb.min = self.aabb.min.min(aabb.min);
        self.aabb.max = self.aabb.max.max(aabb.max);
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
        }
    }
}

#[inline]
fn aabb_half_area(aabb: Aabb) -> f32 {
    let e = (aabb.max - aabb.min).max(Vec3::ZERO);
    e.x * e.y + e.y * e.z + e.z * e.x
}

#[inline]
fn aabbs_overlap(a: &Aabb, b: &Aabb) -> bool {
    a.min.x <= b.max.x
        && a.max.x >= b.min.x
        && a.min.y <= b.max.y
        && a.max.y >= b.min.y
        && a.min.z <= b.max.z
        && a.max.z >= b.min.z
}

#[derive(Clone, Copy)]
struct RaySlabPrecomp {
    inv_dir_v: Vec3,
    min_bias_v: Vec3,
    max_bias_v: Vec3,
    origin: [f32; 3],
    inv_dir: [f32; 3],
    parallel: [bool; 3],
    has_parallel: bool,
    pad: [f32; 3],
}

impl RaySlabPrecomp {
    #[inline]
    fn new(ray: &Ray, pad: Vec3) -> Self {
        let origin = ray.origin.to_array();
        let dir = ray.dir.to_array();
        let mut inv_dir = [0.0_f32; 3];
        let mut parallel = [false; 3];
        let mut has_parallel = false;
        for axis in 0..3 {
            if dir[axis].abs() < 1e-12 {
                parallel[axis] = true;
                has_parallel = true;
            } else {
                inv_dir[axis] = 1.0 / dir[axis];
            }
        }
        let inv_dir_v = Vec3::from_array(inv_dir);
        let min_bias_v = -(ray.origin + pad) * inv_dir_v;
        let max_bias_v = -(ray.origin - pad) * inv_dir_v;
        Self {
            inv_dir_v,
            min_bias_v,
            max_bias_v,
            origin,
            inv_dir,
            parallel,
            has_parallel,
            pad: pad.to_array(),
        }
    }

    #[inline]
    fn intersect(&self, aabb: &Aabb, max_t: f32) -> Option<f32> {
        if !self.has_parallel {
            let t0 = aabb.min * self.inv_dir_v + self.min_bias_v;
            let t1 = aabb.max * self.inv_dir_v + self.max_bias_v;
            let near = t0.min(t1);
            let far = t0.max(t1);
            let t_enter = near.max_element();
            let t_exit = far.min_element();
            return if t_enter <= t_exit && t_exit >= 0.0 && t_enter <= max_t {
                Some(t_enter.max(0.0))
            } else {
                None
            };
        }

        let mut t_enter = f32::NEG_INFINITY;
        let mut t_exit = f32::INFINITY;
        for axis in 0..3 {
            let p_axis = self.pad[axis];
            let lo = aabb.min[axis] - p_axis;
            let hi = aabb.max[axis] + p_axis;
            let o = self.origin[axis];
            if self.parallel[axis] {
                if o < lo || o > hi {
                    return None;
                }
            } else {
                let inv = self.inv_dir[axis];
                let t0 = (lo - o) * inv;
                let t1 = (hi - o) * inv;
                let (near_t, far_t) = if t0 <= t1 { (t0, t1) } else { (t1, t0) };
                if near_t > t_enter {
                    t_enter = near_t;
                }
                if far_t < t_exit {
                    t_exit = far_t;
                }
                if t_enter > t_exit {
                    return None;
                }
            }
        }
        if t_enter <= t_exit && t_exit >= 0.0 && t_enter <= max_t {
            Some(t_enter.max(0.0))
        } else {
            None
        }
    }
}

/// Flat 12-bin SAH BVH over live rigid bodies in a [`super::PhysicsWorld`].
pub(super) struct BodyBvh {
    nodes: Vec<BodyBvhNode>,
    entries: Vec<BodyBvhEntry>,
}

impl BodyBvh {
    pub(super) fn build(slots: &[BodyArenaEntry]) -> Self {
        let mut items = Vec::with_capacity(slots.len());
        for (i, entry) in slots.iter().enumerate() {
            let Some(slot) = &entry.slot else {
                continue;
            };
            let aabb = slot.world_aabb_readonly();
            if !(aabb.min.is_finite() && aabb.max.is_finite()) {
                continue;
            }
            items.push(BuildItem {
                entry: BodyBvhEntry {
                    slot_index: i as u32,
                    generation: entry.generation,
                    aabb,
                },
                centroid: 0.5 * (aabb.min + aabb.max),
            });
        }
        if items.is_empty() {
            return Self {
                nodes: Vec::new(),
                entries: Vec::new(),
            };
        }
        let mut bvh = Self {
            nodes: Vec::with_capacity(items.len() * 2),
            entries: Vec::with_capacity(items.len()),
        };
        bvh.build_recursive(&mut items, 1);
        bvh
    }

    /// Front-to-back ray traversal over body [`Aabb`]s expanded by `pad`, invoking
    /// `test_body(entry, current_max_t) -> updated_max_t` so far subtrees prune in `O(log N)`.
    pub(super) fn traverse_ray_padded(
        &self,
        ray: &Ray,
        pad: Vec3,
        initial_max_t: f32,
        mut test_body: impl FnMut(BodyBvhEntry, f32) -> f32,
    ) {
        let Some(root) = self.nodes.first() else {
            return;
        };
        let pre = RaySlabPrecomp::new(ray, pad.abs() + Vec3::splat(SLAB_PAD_EPS));
        let Some(root_t) = pre.intersect(&root.aabb, initial_max_t) else {
            return;
        };

        let mut stack = [(0_u32, 0.0_f32); TRAVERSAL_STACK_CAP];
        stack[0] = (0, root_t);
        let mut sp = 1_usize;
        let mut best_t = initial_max_t;

        while sp > 0 {
            sp -= 1;
            let (node_idx, node_t_enter) = stack[sp];
            if node_t_enter > best_t {
                continue;
            }
            let Some(node) = self.nodes.get(node_idx as usize) else {
                continue;
            };
            if node.count > 0 {
                let start = node.right_or_first as usize;
                let end = start.saturating_add(node.count as usize);
                if let Some(leaf) = self.entries.get(start..end) {
                    for &entry in leaf {
                        if pre.intersect(&entry.aabb, best_t).is_some() {
                            best_t = test_body(entry, best_t);
                        }
                    }
                }
            } else {
                let left_idx = node_idx + 1;
                let right_idx = node.right_or_first;
                let left_t = self
                    .nodes
                    .get(left_idx as usize)
                    .and_then(|n| pre.intersect(&n.aabb, best_t));
                let right_t = self
                    .nodes
                    .get(right_idx as usize)
                    .and_then(|n| pre.intersect(&n.aabb, best_t));
                match (left_t, right_t) {
                    (Some(lt), Some(rt)) => {
                        let ((near_i, near_t), (far_i, far_t)) = if lt <= rt {
                            ((left_idx, lt), (right_idx, rt))
                        } else {
                            ((right_idx, rt), (left_idx, lt))
                        };
                        if sp < stack.len() {
                            stack[sp] = (far_i, far_t);
                            sp += 1;
                        }
                        if sp < stack.len() {
                            stack[sp] = (near_i, near_t);
                            sp += 1;
                        }
                    }
                    (Some(lt), None) => {
                        if sp < stack.len() {
                            stack[sp] = (left_idx, lt);
                            sp += 1;
                        }
                    }
                    (None, Some(rt)) => {
                        if sp < stack.len() {
                            stack[sp] = (right_idx, rt);
                            sp += 1;
                        }
                    }
                    (None, None) => {}
                }
            }
        }
    }

    /// Visits every body whose world [`Aabb`] overlaps `query_aabb` in `O(log N)`.
    pub(super) fn query_aabb(&self, query_aabb: &Aabb, mut visit: impl FnMut(BodyBvhEntry)) {
        let Some(root) = self.nodes.first() else {
            return;
        };
        if !aabbs_overlap(&root.aabb, query_aabb) {
            return;
        }
        let mut stack = [0_u32; TRAVERSAL_STACK_CAP];
        stack[0] = 0;
        let mut sp = 1_usize;

        while sp > 0 {
            sp -= 1;
            let node_idx = stack[sp];
            let Some(node) = self.nodes.get(node_idx as usize) else {
                continue;
            };
            if node.count > 0 {
                let start = node.right_or_first as usize;
                let end = start.saturating_add(node.count as usize);
                if let Some(leaf) = self.entries.get(start..end) {
                    for &entry in leaf {
                        if aabbs_overlap(&entry.aabb, query_aabb) {
                            visit(entry);
                        }
                    }
                }
            } else {
                let left_idx = node_idx + 1;
                let right_idx = node.right_or_first;
                if let Some(right) = self.nodes.get(right_idx as usize)
                    && aabbs_overlap(&right.aabb, query_aabb)
                    && sp < stack.len()
                {
                    stack[sp] = right_idx;
                    sp += 1;
                }
                if let Some(left) = self.nodes.get(left_idx as usize)
                    && aabbs_overlap(&left.aabb, query_aabb)
                    && sp < stack.len()
                {
                    stack[sp] = left_idx;
                    sp += 1;
                }
            }
        }
    }

    fn build_recursive(&mut self, items: &mut [BuildItem], depth: u32) -> u32 {
        let mut bounds_min = Vec3::splat(f32::INFINITY);
        let mut bounds_max = Vec3::splat(f32::NEG_INFINITY);
        let mut centroid_min = Vec3::splat(f32::INFINITY);
        let mut centroid_max = Vec3::splat(f32::NEG_INFINITY);
        for item in items.iter() {
            bounds_min = bounds_min.min(item.entry.aabb.min);
            bounds_max = bounds_max.max(item.entry.aabb.max);
            centroid_min = centroid_min.min(item.centroid);
            centroid_max = centroid_max.max(item.centroid);
        }
        let node_aabb = Aabb {
            min: bounds_min,
            max: bounds_max,
        };
        let node_idx = self.nodes.len() as u32;
        self.nodes.push(BodyBvhNode {
            aabb: node_aabb,
            right_or_first: 0,
            count: 0,
        });

        if items.len() <= MAX_LEAF_BODIES || depth >= MAX_TREE_DEPTH {
            return self.make_leaf(node_idx, node_aabb, items);
        }

        let mid = partition_sah_12(items, centroid_min, centroid_max)
            .unwrap_or_else(|| partition_median_fallback(items, bounds_max - bounds_min));
        if mid == 0 || mid >= items.len() {
            return self.make_leaf(node_idx, node_aabb, items);
        }

        let (left_items, right_items) = items.split_at_mut(mid);
        let _left_idx = self.build_recursive(left_items, depth + 1);
        let right_idx = self.build_recursive(right_items, depth + 1);
        if let Some(slot) = self.nodes.get_mut(node_idx as usize) {
            slot.right_or_first = right_idx;
            slot.count = 0;
        }
        node_idx
    }

    fn make_leaf(&mut self, node_idx: u32, aabb: Aabb, items: &[BuildItem]) -> u32 {
        let first = self.entries.len() as u32;
        for item in items {
            self.entries.push(item.entry);
        }
        if let Some(slot) = self.nodes.get_mut(node_idx as usize) {
            slot.aabb = aabb;
            slot.right_or_first = first;
            slot.count = items.len() as u32;
        }
        node_idx
    }
}

fn partition_sah_12(
    items: &mut [BuildItem],
    centroid_min: Vec3,
    centroid_max: Vec3,
) -> Option<usize> {
    let centroid_span = centroid_max - centroid_min;
    let mut best_cost = f32::INFINITY;
    let mut best_split: Option<(usize, usize, f32, f32)> = None;

    for axis in 0..3 {
        let extent = centroid_span[axis];
        if extent <= 1e-7 {
            continue;
        }
        let c_lo = centroid_min[axis];
        let scale = NUM_SAH_BINS as f32 / extent;
        let mut bins = [SahBin::EMPTY; NUM_SAH_BINS];
        for item in items.iter() {
            let b = (((item.centroid[axis] - c_lo) * scale) as usize).min(NUM_SAH_BINS - 1);
            bins[b].include(item.entry.aabb);
        }

        let mut left_area = [0.0_f32; NUM_SAH_BINS - 1];
        let mut left_count = [0_u32; NUM_SAH_BINS - 1];
        let mut acc_left = SahBin::EMPTY;
        for i in 0..(NUM_SAH_BINS - 1) {
            acc_left = acc_left.merge(bins[i]);
            left_count[i] = acc_left.count;
            left_area[i] = if acc_left.count > 0 {
                aabb_half_area(acc_left.aabb)
            } else {
                0.0
            };
        }

        let mut acc_right = SahBin::EMPTY;
        for i in (0..(NUM_SAH_BINS - 1)).rev() {
            acc_right = acc_right.merge(bins[i + 1]);
            let rc = acc_right.count;
            let lc = left_count[i];
            if lc == 0 || rc == 0 {
                continue;
            }
            let ra = aabb_half_area(acc_right.aabb);
            let cost = left_area[i] * (lc as f32) + ra * (rc as f32);
            if cost < best_cost {
                best_cost = cost;
                best_split = Some((axis, i, c_lo, scale));
            }
        }
    }

    let (axis, split_bin, c_lo, scale) = best_split?;
    let mid = partition_in_place(items, |item| {
        let b = (((item.centroid[axis] - c_lo) * scale) as usize).min(NUM_SAH_BINS - 1);
        b <= split_bin
    });
    (mid > 0 && mid < items.len()).then_some(mid)
}

fn partition_in_place<T>(slice: &mut [T], mut pred: impl FnMut(&T) -> bool) -> usize {
    let mut left = 0_usize;
    let mut right = slice.len();
    while left < right {
        if pred(&slice[left]) {
            left += 1;
        } else {
            right -= 1;
            slice.swap(left, right);
        }
    }
    left
}

fn partition_median_fallback(items: &mut [BuildItem], bounds_extent: Vec3) -> usize {
    let axis = if bounds_extent.x >= bounds_extent.y && bounds_extent.x >= bounds_extent.z {
        0
    } else if bounds_extent.y >= bounds_extent.z {
        1
    } else {
        2
    };
    items.sort_by(|a, b| {
        a.centroid[axis]
            .total_cmp(&b.centroid[axis])
            .then_with(|| a.entry.slot_index.cmp(&b.entry.slot_index))
    });
    items.len() / 2
}

impl PhysicsWorld {
    pub(super) fn raycast_bvh_filter<F>(
        &self,
        unit_ray: &Ray,
        max_distance: f32,
        mut accept: F,
    ) -> Option<PhysicsRayHit>
    where
        F: FnMut(RigidBodyId) -> bool,
    {
        let mut best_limit = max_distance;
        let mut best: Option<PhysicsRayHit> = None;
        let bvh = self.query_bvh.get_or_build(&self.slots);
        bvh.traverse_ray_padded(
            unit_ray,
            Vec3::splat(1e-4),
            max_distance + 1e-4,
            |bvh_entry, cur_best| {
                let id = RigidBodyId::from_parts(bvh_entry.slot_index, bvh_entry.generation);
                if !accept(id) {
                    return cur_best;
                }
                let Some(slot) = self
                    .slots
                    .get(bvh_entry.slot_index as usize)
                    .and_then(|e| e.slot.as_ref())
                else {
                    return cur_best;
                };
                if let Some((dist, point, normal)) = raycast_shape(
                    unit_ray,
                    best_limit,
                    &slot.body.shape,
                    slot.body.position,
                    slot.body.rotation,
                    slot.valid_cached_bvh(),
                    Some(bvh_entry.aabb),
                ) {
                    let wins = match best {
                        None => true,
                        Some(prev) => {
                            dist < prev.distance || (dist <= prev.distance && id < prev.body)
                        }
                    };
                    if wins {
                        best_limit = dist;
                        best = Some(PhysicsRayHit {
                            body: id,
                            distance: dist,
                            point,
                            normal,
                        });
                    }
                }
                best_limit + 1e-4
            },
        );
        best
    }

    pub(super) fn sweep_sphere_bvh_filter<F>(
        &self,
        origin: Vec3,
        r: f32,
        unit_dir: Vec3,
        max_distance: f32,
        mut accept: F,
    ) -> Option<SweepHit>
    where
        F: FnMut(RigidBodyId) -> bool,
    {
        let mut best_limit = max_distance;
        let mut best: Option<SweepHit> = None;
        let bvh = self.query_bvh.get_or_build(&self.slots);
        let ray = Ray {
            origin,
            dir: unit_dir,
        };
        bvh.traverse_ray_padded(
            &ray,
            Vec3::splat(r + 1e-4),
            max_distance + 1e-4,
            |bvh_entry, cur_best| {
                let id = RigidBodyId::from_parts(bvh_entry.slot_index, bvh_entry.generation);
                if !accept(id) {
                    return cur_best;
                }
                let Some(slot) = self
                    .slots
                    .get(bvh_entry.slot_index as usize)
                    .and_then(|e| e.slot.as_ref())
                else {
                    return cur_best;
                };
                if let Some((dist, point, normal)) = sweep_sphere_shape(
                    origin,
                    r,
                    unit_dir,
                    best_limit,
                    &slot.body.shape,
                    slot.body.position,
                    slot.body.rotation,
                    slot.valid_cached_bvh(),
                    Some(bvh_entry.aabb),
                ) {
                    let wins = match best {
                        None => true,
                        Some(prev) => {
                            dist < prev.distance || (dist <= prev.distance && id < prev.body)
                        }
                    };
                    if wins {
                        best_limit = dist;
                        let toi = if max_distance > 1e-8 {
                            (dist / max_distance).clamp(0.0, 1.0)
                        } else {
                            0.0
                        };
                        best = Some(SweepHit {
                            body: id,
                            distance: dist,
                            toi,
                            point,
                            normal,
                            center_at_hit: origin + unit_dir * dist,
                        });
                    }
                }
                best_limit + 1e-4
            },
        );
        best
    }

    pub(super) fn sweep_capsule_bvh(
        &self,
        origin: Vec3,
        cap_rot: glam::Quat,
        r: f32,
        hh: f32,
        unit_dir: Vec3,
        max_distance: f32,
        exclude: Option<RigidBodyId>,
    ) -> Option<SweepHit> {
        let mut best_limit = max_distance;
        let mut best: Option<SweepHit> = None;
        let bvh = self.query_bvh.get_or_build(&self.slots);
        let ray = Ray {
            origin,
            dir: unit_dir,
        };
        let q_cap = normalize_quat_safe(cap_rot);
        let half_seg = (q_cap * Vec3::Y) * hh;
        let pad = half_seg.abs() + Vec3::splat(r + 1e-4);
        bvh.traverse_ray_padded(&ray, pad, max_distance + 1e-4, |bvh_entry, cur_best| {
            let id = RigidBodyId::from_parts(bvh_entry.slot_index, bvh_entry.generation);
            if exclude == Some(id) {
                return cur_best;
            }
            let Some(slot) = self
                .slots
                .get(bvh_entry.slot_index as usize)
                .and_then(|e| e.slot.as_ref())
            else {
                return cur_best;
            };
            if let Some((dist, point, normal)) = sweep_capsule_shape(
                origin,
                q_cap,
                r,
                hh,
                unit_dir,
                best_limit,
                &slot.body.shape,
                slot.body.position,
                slot.body.rotation,
                slot.valid_cached_bvh(),
                Some(bvh_entry.aabb),
            ) {
                let wins = match best {
                    None => true,
                    Some(prev) => dist < prev.distance || (dist <= prev.distance && id < prev.body),
                };
                if wins {
                    best_limit = dist;
                    let toi = if max_distance > 1e-8 {
                        (dist / max_distance).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    best = Some(SweepHit {
                        body: id,
                        distance: dist,
                        toi,
                        point,
                        normal,
                        center_at_hit: origin + unit_dir * dist,
                    });
                }
            }
            best_limit + 1e-4
        });
        best
    }
}

#[cfg(test)]
mod tests {
    use glam::{Quat, Vec3};
    use relic_core::Ray;

    use crate::body::{PhysicsShape, RigidBody, RigidBodyId};
    use crate::query::{PhysicsRayHit, SweepHit, raycast_shape, sweep_sphere_shape};
    use crate::world::PhysicsWorld;

    fn linear_raycast(
        world: &PhysicsWorld,
        ray: &Ray,
        max_distance: f32,
        exclude: Option<RigidBodyId>,
    ) -> Option<PhysicsRayHit> {
        let unit_ray = Ray::new(ray.origin, ray.dir);
        let mut best_limit = max_distance;
        let mut best: Option<PhysicsRayHit> = None;
        for (i, entry) in world.slots.iter().enumerate() {
            let Some(slot) = &entry.slot else { continue };
            let id = RigidBodyId::from_parts(i as u32, entry.generation);
            if exclude == Some(id) {
                continue;
            }
            if let Some((dist, point, normal)) = raycast_shape(
                &unit_ray,
                best_limit,
                &slot.body.shape,
                slot.body.position,
                slot.body.rotation,
                slot.valid_cached_bvh(),
                slot.cached_unpadded_aabb(),
            ) {
                let wins = match best {
                    None => true,
                    Some(prev) => dist < prev.distance || (dist <= prev.distance && id < prev.body),
                };
                if wins {
                    best_limit = dist;
                    best = Some(PhysicsRayHit {
                        body: id,
                        distance: dist,
                        point,
                        normal,
                    });
                }
            }
        }
        best
    }

    fn linear_sweep_sphere(
        world: &PhysicsWorld,
        origin: Vec3,
        radius: f32,
        dir: Vec3,
        max_distance: f32,
        exclude: Option<RigidBodyId>,
    ) -> Option<SweepHit> {
        let unit_dir = dir / dir.length();
        let r = radius.abs();
        let mut best_limit = max_distance;
        let mut best: Option<SweepHit> = None;
        for (i, entry) in world.slots.iter().enumerate() {
            let Some(slot) = &entry.slot else { continue };
            let id = RigidBodyId::from_parts(i as u32, entry.generation);
            if exclude == Some(id) {
                continue;
            }
            if let Some((dist, point, normal)) = sweep_sphere_shape(
                origin,
                r,
                unit_dir,
                best_limit,
                &slot.body.shape,
                slot.body.position,
                slot.body.rotation,
                slot.valid_cached_bvh(),
                slot.cached_unpadded_aabb(),
            ) {
                let wins = match best {
                    None => true,
                    Some(prev) => dist < prev.distance || (dist <= prev.distance && id < prev.body),
                };
                if wins {
                    best_limit = dist;
                    let toi = if max_distance > 1e-8 {
                        (dist / max_distance).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    best = Some(SweepHit {
                        body: id,
                        distance: dist,
                        toi,
                        point,
                        normal,
                        center_at_hit: origin + unit_dir * dist,
                    });
                }
            }
        }
        best
    }

    #[test]
    fn body_bvh_raycast_and_sweep_match_linear_scan_and_invalidate_on_mutation() {
        let mut world = PhysicsWorld::new();
        let mut ids = Vec::new();
        for i in 0..80_u32 {
            let f = i as f32;
            let x = ((i % 10) as f32 - 4.5) * 2.2;
            let z = ((i / 10) as f32 - 3.5) * 2.2;
            let y = (f * 1.37).sin() * 1.5;
            let shape = match i % 3 {
                0 => PhysicsShape::sphere(0.45),
                1 => PhysicsShape::box_shape(Vec3::new(0.5, 0.4, 0.35)),
                _ => PhysicsShape::capsule(0.3, 0.4),
            };
            let rot = Quat::from_euler(glam::EulerRot::YXZ, f * 0.31, f * 0.19, f * 0.11);
            ids.push(
                world.add_body(
                    RigidBody::fixed(shape)
                        .with_position(Vec3::new(x, y, z))
                        .with_rotation(rot),
                ),
            );
        }

        // Cast 100 diverse rays + sphere sweeps and verify exact parity with linear scan.
        for k in 0..100_u32 {
            let fk = k as f32;
            let origin = Vec3::new((fk * 2.13).sin() * 14.0, 4.0, (fk * 1.71).cos() * 14.0);
            let target = Vec3::new((fk * 0.87).cos() * 6.0, -1.0, (fk * 1.29).sin() * 6.0);
            let dir = (target - origin).normalize();
            let ray = Ray::new(origin, dir);
            let exclude = (k % 5 == 0).then(|| ids[(k as usize) % ids.len()]);

            let got_ray = world.raycast(&ray, 30.0, exclude);
            let exp_ray = linear_raycast(&world, &ray, 30.0, exclude);
            assert_eq!(got_ray, exp_ray, "raycast mismatch at k={k}");

            let got_sweep = world.sweep_sphere(origin, 0.35, dir, 30.0, exclude);
            let exp_sweep = linear_sweep_sphere(&world, origin, 0.35, dir, 30.0, exclude);
            assert_eq!(got_sweep, exp_sweep, "sweep_sphere mismatch at k={k}");
        }

        // Mutate a body via `body_mut` and verify the BVH cache invalidates cleanly.
        let moved_id = ids[0];
        if let Some(b) = world.body_mut(moved_id) {
            b.position = Vec3::new(0.0, 20.0, 0.0);
        }
        let hit_moved = world
            .raycast(
                &Ray::new(Vec3::new(0.0, 25.0, 0.0), Vec3::NEG_Y),
                10.0,
                None,
            )
            .expect("hit moved body");
        assert_eq!(hit_moved.body, moved_id);

        // Remove the moved body and verify the BVH invalidates and misses.
        assert!(world.remove_body(moved_id).is_some());
        assert!(
            world
                .raycast(
                    &Ray::new(Vec3::new(0.0, 25.0, 0.0), Vec3::NEG_Y),
                    10.0,
                    None
                )
                .is_none()
        );
    }
}
