//! Index-indirect 12-bin Surface Area Heuristic (SAH) binary tree builder for [`Bvh`].
//!
//! Partitions 4-byte `u32` triangle slots over immutable SoA `(aabbs, centroids)` arrays and
//! forwards exact child `(aabb, centroid_min, centroid_max)` bounds directly from the winning SAH
//! bin prefix/suffix accumulators so recursive splits never re-scan triangle bounds.

use glam::{UVec3, Vec2, Vec3, Vec3A};

use super::{Bvh, BvhNode, LeafTri, MAX_LEAF_TRIS, MAX_TREE_DEPTH};
use crate::geometry::Vertex;
use crate::raycast::Aabb;

const NUM_SAH_BINS: usize = 12;

#[derive(Clone, Copy)]
pub(super) struct BuildTri {
    bmin: Vec3A,
    bmax: Vec3A,
    centroid: Vec3A,
}

pub(super) struct BuildData {
    pub(super) face_indices: Vec<u32>,
    pub(super) tris: Vec<BuildTri>,
    pub(super) order: Vec<u32>,
    pub(super) root_aabb: Aabb,
    pub(super) root_cmin: Vec3A,
    pub(super) root_cmax: Vec3A,
}

pub(super) struct BuildArrays<'a> {
    pub(super) vertices: &'a [Vertex],
    pub(super) indices: &'a [u16],
    pub(super) face_indices: &'a [u32],
    pub(super) tris: &'a [BuildTri],
}

#[derive(Clone, Copy)]
struct ChildBounds {
    bmin: Vec3A,
    bmax: Vec3A,
    cmin: Vec3A,
    cmax: Vec3A,
}

#[inline]
fn half_area_vec3a(bmin: Vec3A, bmax: Vec3A) -> f32 {
    let e = (bmax - bmin).max(Vec3A::ZERO);
    e.x * e.y + e.y * e.z + e.z * e.x
}

#[derive(Clone, Copy)]
struct SahBin {
    bmin: Vec3A,
    bmax: Vec3A,
    cmin: Vec3A,
    cmax: Vec3A,
    count: u32,
}

impl SahBin {
    const EMPTY: Self = Self {
        bmin: Vec3A::splat(f32::INFINITY),
        bmax: Vec3A::splat(f32::NEG_INFINITY),
        cmin: Vec3A::splat(f32::INFINITY),
        cmax: Vec3A::splat(f32::NEG_INFINITY),
        count: 0,
    };

    #[inline(always)]
    fn include(&mut self, tri: BuildTri) {
        self.count += 1;
        self.bmin = self.bmin.min(tri.bmin);
        self.bmax = self.bmax.max(tri.bmax);
        self.cmin = self.cmin.min(tri.centroid);
        self.cmax = self.cmax.max(tri.centroid);
    }

    #[inline(always)]
    fn merge(self, other: Self) -> Self {
        if self.count == 0 {
            return other;
        }
        if other.count == 0 {
            return self;
        }
        Self {
            bmin: self.bmin.min(other.bmin),
            bmax: self.bmax.max(other.bmax),
            cmin: self.cmin.min(other.cmin),
            cmax: self.cmax.max(other.cmax),
            count: self.count + other.count,
        }
    }

    #[inline(always)]
    fn into_bounds(self) -> ChildBounds {
        ChildBounds {
            bmin: self.bmin,
            bmax: self.bmax,
            cmin: self.cmin,
            cmax: self.cmax,
        }
    }
}

impl BuildData {
    pub(super) fn extract(vertices: &[Vertex], indices: &[u16]) -> Option<Self> {
        let cap = indices.len() / 3;
        let mut face_indices = Vec::with_capacity(cap);
        let mut tris = Vec::with_capacity(cap);
        let mut bmin = Vec3A::splat(f32::INFINITY);
        let mut bmax = Vec3A::splat(f32::NEG_INFINITY);
        let mut cmin = Vec3A::splat(f32::INFINITY);
        let mut cmax = Vec3A::splat(f32::NEG_INFINITY);
        let inv_three = Vec3A::splat(1.0 / 3.0);

        for (face_idx, tri) in indices.as_chunks::<3>().0.iter().enumerate() {
            let (Some(va), Some(vb), Some(vc)) = (
                vertices.get(tri[0] as usize),
                vertices.get(tri[1] as usize),
                vertices.get(tri[2] as usize),
            ) else {
                continue;
            };
            let a = Vec3A::from(va.pos);
            let b = Vec3A::from(vb.pos);
            let c = Vec3A::from(vc.pos);
            if !(a.is_finite() && b.is_finite() && c.is_finite()) {
                continue;
            }
            let lo = a.min(b).min(c);
            let hi = a.max(b).max(c);
            let centroid = (a + b + c) * inv_three;
            bmin = bmin.min(lo);
            bmax = bmax.max(hi);
            cmin = cmin.min(centroid);
            cmax = cmax.max(centroid);
            face_indices.push(face_idx as u32);
            tris.push(BuildTri {
                bmin: lo,
                bmax: hi,
                centroid,
            });
        }

        if face_indices.is_empty() {
            return None;
        }
        let order: Vec<u32> = (0..face_indices.len() as u32).collect();
        Some(Self {
            face_indices,
            tris,
            order,
            root_aabb: Aabb {
                min: Vec3::from(bmin),
                max: Vec3::from(bmax),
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
        centroid_min: Vec3A,
        centroid_max: Vec3A,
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
        let left_aabb = Aabb {
            min: Vec3::from(left_bounds.bmin),
            max: Vec3::from(left_bounds.bmax),
        };
        let right_aabb = Aabb {
            min: Vec3::from(right_bounds.bmin),
            max: Vec3::from(right_bounds.bmax),
        };
        let _left_idx = self.build_recursive(
            ctx,
            left_order,
            left_aabb,
            left_bounds.cmin,
            left_bounds.cmax,
            depth + 1,
        );
        let right_idx = self.build_recursive(
            ctx,
            right_order,
            right_aabb,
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
    centroid_min: Vec3A,
    centroid_max: Vec3A,
) -> Option<(usize, ChildBounds, ChildBounds)> {
    let centroid_span = centroid_max - centroid_min;
    let active = [
        centroid_span.x > 1e-7,
        centroid_span.y > 1e-7,
        centroid_span.z > 1e-7,
    ];
    if !(active[0] || active[1] || active[2]) {
        return None;
    }

    let scales = Vec3A::new(
        if active[0] {
            NUM_SAH_BINS as f32 / centroid_span.x
        } else {
            0.0
        },
        if active[1] {
            NUM_SAH_BINS as f32 / centroid_span.y
        } else {
            0.0
        },
        if active[2] {
            NUM_SAH_BINS as f32 / centroid_span.z
        } else {
            0.0
        },
    );
    let max_bin = UVec3::splat((NUM_SAH_BINS - 1) as u32);
    let mut bins = [[SahBin::EMPTY; NUM_SAH_BINS]; 3];

    // Single memory pass over `order`: load each triangle's aligned bounds + centroid once and
    // scatter into all three axis histograms simultaneously.
    for &slot in order.iter() {
        let tri = ctx.tris[slot as usize];
        let b = ((tri.centroid - centroid_min) * scales)
            .max(Vec3A::ZERO)
            .as_uvec3()
            .min(max_bin);
        bins[0][b.x as usize].include(tri);
        bins[1][b.y as usize].include(tri);
        bins[2][b.z as usize].include(tri);
    }

    let mut best_cost = f32::INFINITY;
    let mut best_split: Option<(usize, usize, f32, f32, ChildBounds, ChildBounds)> = None;

    for axis in 0..3 {
        if !active[axis] {
            continue;
        }
        let axis_bins = &bins[axis];
        let mut left_prefix = [SahBin::EMPTY; NUM_SAH_BINS - 1];
        let mut left_area = [0.0_f32; NUM_SAH_BINS - 1];
        let mut acc_left = SahBin::EMPTY;
        for i in 0..(NUM_SAH_BINS - 1) {
            acc_left = acc_left.merge(axis_bins[i]);
            left_prefix[i] = acc_left;
            left_area[i] = if acc_left.count > 0 {
                half_area_vec3a(acc_left.bmin, acc_left.bmax)
            } else {
                0.0
            };
        }

        let mut acc_right = SahBin::EMPTY;
        for i in (0..(NUM_SAH_BINS - 1)).rev() {
            acc_right = acc_right.merge(axis_bins[i + 1]);
            let rc = acc_right.count;
            let lc = left_prefix[i].count;
            if lc == 0 || rc == 0 {
                continue;
            }
            let ra = half_area_vec3a(acc_right.bmin, acc_right.bmax);
            let cost = left_area[i] * (lc as f32) + ra * (rc as f32);
            if cost < best_cost {
                best_cost = cost;
                best_split = Some((
                    axis,
                    i,
                    centroid_min[axis],
                    scales[axis],
                    left_prefix[i].into_bounds(),
                    acc_right.into_bounds(),
                ));
            }
        }
    }

    let (axis, split_bin, c_lo, scale, left_bounds, right_bounds) = best_split?;
    let tris = ctx.tris;
    let mid = partition_u32_in_place(order, |slot| {
        let b =
            (((tris[slot as usize].centroid[axis] - c_lo) * scale) as usize).min(NUM_SAH_BINS - 1);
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
    let mut bmin = Vec3A::splat(f32::INFINITY);
    let mut bmax = Vec3A::splat(f32::NEG_INFINITY);
    let mut cmin = Vec3A::splat(f32::INFINITY);
    let mut cmax = Vec3A::splat(f32::NEG_INFINITY);
    for &slot in slice {
        let tri = ctx.tris[slot as usize];
        bmin = bmin.min(tri.bmin);
        bmax = bmax.max(tri.bmax);
        cmin = cmin.min(tri.centroid);
        cmax = cmax.max(tri.centroid);
    }
    ChildBounds {
        bmin,
        bmax,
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
    let tris = ctx.tris;
    let face_indices = ctx.face_indices;
    if mid > 0 && mid < order.len() {
        let _ = order.select_nth_unstable_by(mid, |&a, &b| {
            tris[a as usize].centroid[axis]
                .total_cmp(&tris[b as usize].centroid[axis])
                .then_with(|| face_indices[a as usize].cmp(&face_indices[b as usize]))
        });
    }
    let left = scan_bounds(ctx, &order[..mid]);
    let right = scan_bounds(ctx, &order[mid..]);
    (mid, left, right)
}
