//! 12-bin Surface Area Heuristic (SAH) binary tree builder for [`Bvh`].

use glam::{Vec2, Vec3, Vec3A};

use super::{Bvh, BvhNode, LeafTri, MAX_LEAF_TRIS, MAX_TREE_DEPTH, aabb_half_area};
use crate::geometry::Vertex;
use crate::raycast::Aabb;

const NUM_SAH_BINS: usize = 12;

#[derive(Clone, Copy)]
pub(super) struct TriBuildInfo {
    pub(super) face_index: u32,
    pub(super) a: Vec3,
    pub(super) e1: Vec3,
    pub(super) e2: Vec3,
    pub(super) normal: Vec3,
    pub(super) uv_a: Vec2,
    pub(super) uv_b: Vec2,
    pub(super) uv_c: Vec2,
    pub(super) aabb: Aabb,
    pub(super) centroid: Vec3,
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
    fn include(&mut self, tri_aabb: Aabb) {
        self.count += 1;
        self.aabb.min = self.aabb.min.min(tri_aabb.min);
        self.aabb.max = self.aabb.max.max(tri_aabb.max);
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

pub(super) fn extract_build_tris(vertices: &[Vertex], indices: &[u16]) -> Vec<TriBuildInfo> {
    let mut build_tris = Vec::with_capacity(indices.len() / 3);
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
        let e1 = b - a;
        let e2 = c - a;
        let lo = a.min(b).min(c);
        let hi = a.max(b).max(c);
        build_tris.push(TriBuildInfo {
            face_index: face_idx as u32,
            a,
            e1,
            e2,
            normal: e1.cross(e2).normalize_or(Vec3::Y),
            uv_a: Vec2::from(va.uv),
            uv_b: Vec2::from(vb.uv),
            uv_c: Vec2::from(vc.uv),
            aabb: Aabb { min: lo, max: hi },
            centroid: (a + b + c) * (1.0 / 3.0),
        });
    }
    build_tris
}

impl Bvh {
    pub(super) fn build_recursive(&mut self, tris: &mut [TriBuildInfo], depth: u32) -> u32 {
        if depth > self.max_depth {
            self.max_depth = depth;
        }

        let mut bounds_min = Vec3::splat(f32::INFINITY);
        let mut bounds_max = Vec3::splat(f32::NEG_INFINITY);
        let mut centroid_min = Vec3::splat(f32::INFINITY);
        let mut centroid_max = Vec3::splat(f32::NEG_INFINITY);
        for t in tris.iter() {
            bounds_min = bounds_min.min(t.aabb.min);
            bounds_max = bounds_max.max(t.aabb.max);
            centroid_min = centroid_min.min(t.centroid);
            centroid_max = centroid_max.max(t.centroid);
        }
        let node_aabb = Aabb {
            min: bounds_min,
            max: bounds_max,
        };

        let node_idx = self.nodes.len() as u32;
        self.nodes.push(BvhNode {
            aabb: node_aabb,
            right_or_first: 0,
            tri_count: 0,
        });

        if tris.len() <= MAX_LEAF_TRIS || depth >= MAX_TREE_DEPTH {
            return self.make_leaf(node_idx, node_aabb, tris);
        }

        let mid = partition_sah_12(tris, centroid_min, centroid_max)
            .unwrap_or_else(|| partition_median_fallback(tris, bounds_max - bounds_min));

        if mid == 0 || mid >= tris.len() {
            return self.make_leaf(node_idx, node_aabb, tris);
        }

        let (left_tris, right_tris) = tris.split_at_mut(mid);
        let _left_idx = self.build_recursive(left_tris, depth + 1);
        let right_idx = self.build_recursive(right_tris, depth + 1);
        if let Some(slot) = self.nodes.get_mut(node_idx as usize) {
            slot.right_or_first = right_idx;
            slot.tri_count = 0;
        }
        node_idx
    }

    fn make_leaf(&mut self, node_idx: u32, aabb: Aabb, tris: &[TriBuildInfo]) -> u32 {
        let first = self.tri_order.len() as u32;
        for t in tris {
            self.tri_order.push(t.face_index);
            self.leaf_tris.push(LeafTri {
                a: Vec3A::from(t.a),
                e1: Vec3A::from(t.e1),
                e2: Vec3A::from(t.e2),
                face_index: t.face_index,
                normal: t.normal,
                uv_a: t.uv_a,
                uv_b: t.uv_b,
                uv_c: t.uv_c,
            });
        }
        if let Some(slot) = self.nodes.get_mut(node_idx as usize) {
            slot.aabb = aabb;
            slot.right_or_first = first;
            slot.tri_count = tris.len() as u32;
        }
        self.leaf_count += 1;
        node_idx
    }
}

fn partition_sah_12(
    tris: &mut [TriBuildInfo],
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
        for t in tris.iter() {
            let b = (((t.centroid[axis] - c_lo) * scale) as usize).min(NUM_SAH_BINS - 1);
            bins[b].include(t.aabb);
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
    let mid = partition_in_place(tris, |t| {
        let b = (((t.centroid[axis] - c_lo) * scale) as usize).min(NUM_SAH_BINS - 1);
        b <= split_bin
    });
    (mid > 0 && mid < tris.len()).then_some(mid)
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

fn partition_median_fallback(tris: &mut [TriBuildInfo], bounds_extent: Vec3) -> usize {
    let axis = if bounds_extent.x >= bounds_extent.y && bounds_extent.x >= bounds_extent.z {
        0
    } else if bounds_extent.y >= bounds_extent.z {
        1
    } else {
        2
    };
    tris.sort_by(|a, b| {
        a.centroid[axis]
            .total_cmp(&b.centroid[axis])
            .then_with(|| a.face_index.cmp(&b.face_index))
    });
    tris.len() / 2
}
