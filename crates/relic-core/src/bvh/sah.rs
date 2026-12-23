//! Index-indirect 12-bin Surface Area Heuristic (SAH) binary tree builder for [`Bvh`].
//!
//! Partitions 4-byte `u32` triangle slots over immutable SoA `(aabbs, centroids)` arrays and
//! forwards exact child `(aabb, centroid_min, centroid_max)` bounds directly from the winning SAH
//! bin prefix/suffix accumulators so recursive splits never re-scan triangle bounds.

use glam::{Vec2, Vec3, Vec3A};

use super::{Bvh, BvhNode, LeafTri, MAX_LEAF_TRIS, MAX_TREE_DEPTH, aabb_half_area};
use crate::geometry::Vertex;
use crate::raycast::Aabb;

const NUM_SAH_BINS: usize = 12;

pub(super) struct BuildData {
    pub(super) face_indices: Vec<u32>,
    pub(super) aabbs: Vec<Aabb>,
    pub(super) centroids: Vec<Vec3>,
    pub(super) order: Vec<u32>,
    pub(super) root_aabb: Aabb,
    pub(super) root_cmin: Vec3,
    pub(super) root_cmax: Vec3,
}

pub(super) struct BuildArrays<'a> {
    pub(super) vertices: &'a [Vertex],
    pub(super) indices: &'a [u16],
    pub(super) face_indices: &'a [u32],
    pub(super) aabbs: &'a [Aabb],
    pub(super) centroids: &'a [Vec3],
}

#[derive(Clone, Copy)]
struct ChildBounds {
    aabb: Aabb,
    cmin: Vec3,
    cmax: Vec3,
}

#[derive(Clone, Copy)]
struct SahBin {
    count: u32,
    aabb: Aabb,
    cmin: Vec3,
    cmax: Vec3,
}

impl SahBin {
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
    fn include(&mut self, tri_aabb: Aabb, centroid: Vec3) {
        self.count += 1;
        self.aabb.min = self.aabb.min.min(tri_aabb.min);
        self.aabb.max = self.aabb.max.max(tri_aabb.max);
        self.cmin = self.cmin.min(centroid);
        self.cmax = self.cmax.max(centroid);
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

    #[inline]
    fn into_bounds(self) -> ChildBounds {
        ChildBounds {
            aabb: self.aabb,
            cmin: self.cmin,
            cmax: self.cmax,
        }
    }
}

impl BuildData {
    pub(super) fn extract(vertices: &[Vertex], indices: &[u16]) -> Option<Self> {
        let cap = indices.len() / 3;
        let mut face_indices = Vec::with_capacity(cap);
        let mut aabbs = Vec::with_capacity(cap);
        let mut centroids = Vec::with_capacity(cap);
        let mut bmin = Vec3::splat(f32::INFINITY);
        let mut bmax = Vec3::splat(f32::NEG_INFINITY);
        let mut cmin = Vec3::splat(f32::INFINITY);
        let mut cmax = Vec3::splat(f32::NEG_INFINITY);

        for (face_idx, tri) in indices.as_chunks::<3>().0.iter().enumerate() {
            let (Some(va), Some(vb), Some(vc)) = (
                vertices.get(tri[0] as usize),
                vertices.get(tri[1] as usize),
                vertices.get(tri[2] as usize),
            ) else {
                continue;
            };
            let a = Vec3::from(va.pos);
            let b = Vec3::from(vb.pos);
            let c = Vec3::from(vc.pos);
            if !(a.is_finite() && b.is_finite() && c.is_finite()) {
                continue;
            }
            let lo = a.min(b).min(c);
            let hi = a.max(b).max(c);
            let centroid = (a + b + c) * (1.0 / 3.0);
            bmin = bmin.min(lo);
            bmax = bmax.max(hi);
            cmin = cmin.min(centroid);
            cmax = cmax.max(centroid);
            face_indices.push(face_idx as u32);
            aabbs.push(Aabb { min: lo, max: hi });
            centroids.push(centroid);
        }

        if face_indices.is_empty() {
            return None;
        }
        let order: Vec<u32> = (0..face_indices.len() as u32).collect();
        Some(Self {
            face_indices,
            aabbs,
            centroids,
            order,
            root_aabb: Aabb {
                min: bmin,
                max: bmax,
            },
            root_cmin: cmin,
            root_cmax: cmax,
        })
    }
}

impl Bvh {
    pub(super) fn build_recursive(
        &mut self,
        ctx: &BuildArrays<'_>,
        order: &mut [u32],
        node_aabb: Aabb,
        centroid_min: Vec3,
        centroid_max: Vec3,
        depth: u32,
    ) -> u32 {
        if depth > self.max_depth {
            self.max_depth = depth;
        }

        let node_idx = self.nodes.len() as u32;
        self.nodes.push(BvhNode {
            aabb: node_aabb,
            right_or_first: 0,
            tri_count: 0,
        });

        if order.len() <= MAX_LEAF_TRIS || depth >= MAX_TREE_DEPTH {
            return self.make_leaf(ctx, node_idx, node_aabb, order);
        }

        let split = partition_sah_12(ctx, order, centroid_min, centroid_max).unwrap_or_else(|| {
            partition_median_fallback(ctx, order, node_aabb.max - node_aabb.min)
        });
        let (mid, left_bounds, right_bounds) = split;

        if mid == 0 || mid >= order.len() {
            return self.make_leaf(ctx, node_idx, node_aabb, order);
        }

        let (left_order, right_order) = order.split_at_mut(mid);
        let _left_idx = self.build_recursive(
            ctx,
            left_order,
            left_bounds.aabb,
            left_bounds.cmin,
            left_bounds.cmax,
            depth + 1,
        );
        let right_idx = self.build_recursive(
            ctx,
            right_order,
            right_bounds.aabb,
            right_bounds.cmin,
            right_bounds.cmax,
            depth + 1,
        );
        if let Some(slot) = self.nodes.get_mut(node_idx as usize) {
            slot.right_or_first = right_idx;
            slot.tri_count = 0;
        }
        node_idx
    }

    fn make_leaf(
        &mut self,
        ctx: &BuildArrays<'_>,
        node_idx: u32,
        aabb: Aabb,
        order: &[u32],
    ) -> u32 {
        let first = self.tri_order.len() as u32;
        for &slot in order {
            let face_index = ctx.face_indices[slot as usize];
            let base = (face_index as usize) * 3;
            let va = ctx.vertices[ctx.indices[base] as usize];
            let vb = ctx.vertices[ctx.indices[base + 1] as usize];
            let vc = ctx.vertices[ctx.indices[base + 2] as usize];
            let a = Vec3A::from(va.pos);
            let e1 = Vec3A::from(vb.pos) - a;
            let e2 = Vec3A::from(vc.pos) - a;
            let normal = Vec3::from(e1).cross(Vec3::from(e2)).normalize_or(Vec3::Y);
            self.tri_order.push(face_index);
            self.leaf_tris.push(LeafTri {
                a,
                e1,
                e2,
                face_index,
                normal,
                uv_a: Vec2::from(va.uv),
                uv_b: Vec2::from(vb.uv),
                uv_c: Vec2::from(vc.uv),
            });
        }
        if let Some(slot) = self.nodes.get_mut(node_idx as usize) {
            slot.aabb = aabb;
            slot.right_or_first = first;
            slot.tri_count = order.len() as u32;
        }
        self.leaf_count += 1;
        node_idx
    }
}

fn partition_sah_12(
    ctx: &BuildArrays<'_>,
    order: &mut [u32],
    centroid_min: Vec3,
    centroid_max: Vec3,
) -> Option<(usize, ChildBounds, ChildBounds)> {
    let centroid_span = centroid_max - centroid_min;
    let mut best_cost = f32::INFINITY;
    let mut best_split: Option<(usize, usize, f32, f32, ChildBounds, ChildBounds)> = None;

    for axis in 0..3 {
        let extent = centroid_span[axis];
        if extent <= 1e-7 {
            continue;
        }
        let c_lo = centroid_min[axis];
        let scale = NUM_SAH_BINS as f32 / extent;
        let mut bins = [SahBin::EMPTY; NUM_SAH_BINS];
        for &slot in order.iter() {
            let idx = slot as usize;
            let c = ctx.centroids[idx];
            let b = (((c[axis] - c_lo) * scale) as usize).min(NUM_SAH_BINS - 1);
            bins[b].include(ctx.aabbs[idx], c);
        }

        let mut left_prefix = [SahBin::EMPTY; NUM_SAH_BINS - 1];
        let mut left_area = [0.0_f32; NUM_SAH_BINS - 1];
        let mut acc_left = SahBin::EMPTY;
        for i in 0..(NUM_SAH_BINS - 1) {
            acc_left = acc_left.merge(bins[i]);
            left_prefix[i] = acc_left;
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
            let lc = left_prefix[i].count;
            if lc == 0 || rc == 0 {
                continue;
            }
            let ra = aabb_half_area(acc_right.aabb);
            let cost = left_area[i] * (lc as f32) + ra * (rc as f32);
            if cost < best_cost {
                best_cost = cost;
                best_split = Some((
                    axis,
                    i,
                    c_lo,
                    scale,
                    left_prefix[i].into_bounds(),
                    acc_right.into_bounds(),
                ));
            }
        }
    }

    let (axis, split_bin, c_lo, scale, left_bounds, right_bounds) = best_split?;
    let centroids = ctx.centroids;
    let mid = partition_u32_in_place(order, |slot| {
        let b = (((centroids[slot as usize][axis] - c_lo) * scale) as usize).min(NUM_SAH_BINS - 1);
        b <= split_bin
    });
    (mid > 0 && mid < order.len()).then_some((mid, left_bounds, right_bounds))
}

#[inline]
fn partition_u32_in_place(slice: &mut [u32], mut pred: impl FnMut(u32) -> bool) -> usize {
    let mut left = 0_usize;
    let mut right = slice.len();
    while left < right {
        if pred(slice[left]) {
            left += 1;
        } else {
            right -= 1;
            slice.swap(left, right);
        }
    }
    left
}

fn scan_bounds(ctx: &BuildArrays<'_>, slice: &[u32]) -> ChildBounds {
    let mut bmin = Vec3::splat(f32::INFINITY);
    let mut bmax = Vec3::splat(f32::NEG_INFINITY);
    let mut cmin = Vec3::splat(f32::INFINITY);
    let mut cmax = Vec3::splat(f32::NEG_INFINITY);
    for &slot in slice {
        let idx = slot as usize;
        let a = ctx.aabbs[idx];
        let c = ctx.centroids[idx];
        bmin = bmin.min(a.min);
        bmax = bmax.max(a.max);
        cmin = cmin.min(c);
        cmax = cmax.max(c);
    }
    ChildBounds {
        aabb: Aabb {
            min: bmin,
            max: bmax,
        },
        cmin,
        cmax,
    }
}

fn partition_median_fallback(
    ctx: &BuildArrays<'_>,
    order: &mut [u32],
    bounds_extent: Vec3,
) -> (usize, ChildBounds, ChildBounds) {
    let axis = if bounds_extent.x >= bounds_extent.y && bounds_extent.x >= bounds_extent.z {
        0
    } else if bounds_extent.y >= bounds_extent.z {
        1
    } else {
        2
    };
    let mid = order.len() / 2;
    let centroids = ctx.centroids;
    let face_indices = ctx.face_indices;
    if mid > 0 && mid < order.len() {
        let _ = order.select_nth_unstable_by(mid, |&a, &b| {
            centroids[a as usize][axis]
                .total_cmp(&centroids[b as usize][axis])
                .then_with(|| face_indices[a as usize].cmp(&face_indices[b as usize]))
        });
    }
    let left = scan_bounds(ctx, &order[..mid]);
    let right = scan_bounds(ctx, &order[mid..]);
    (mid, left, right)
}
