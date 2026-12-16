//! Binary fallback slab and `Vec3A` leaf traversal for axis-parallel rays, deep hierarchies, and
//! in-place mutated meshes.

use glam::{Vec3, Vec3A};

use super::{
    BARY_EPS, Bvh, BvhTraverseStats, DET_EPS, SLAB_PAD_EPS, TRAVERSAL_STACK_CAP, clamp_barycentrics,
};
use crate::camera::Ray;
use crate::geometry::Vertex;
use crate::raycast::{Aabb, raycast_triangle};

#[derive(Clone, Copy)]
pub(super) struct RaySlabPrecomp {
    pub(super) origin_v: Vec3A,
    pub(super) inv_dir_v: Vec3A,
    origin: [f32; 3],
    inv_dir: [f32; 3],
    parallel: [bool; 3],
    has_parallel: bool,
}

impl RaySlabPrecomp {
    #[inline]
    pub(super) fn new(ray: &Ray) -> Self {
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
        Self {
            origin_v: Vec3A::from(ray.origin),
            inv_dir_v: Vec3A::from_array(inv_dir),
            origin,
            inv_dir,
            parallel,
            has_parallel,
        }
    }

    /// Returns raw unclamped `t_enter` when `t_enter <= t_exit && t_exit >= 0.0 && t_enter < max_t`.
    #[inline]
    pub(super) fn intersect_raw(&self, aabb: &Aabb, max_t: f32, pad: f32) -> Option<f32> {
        if !self.has_parallel {
            let pad_v = Vec3A::splat(pad);
            let t0 = (Vec3A::from(aabb.min) - pad_v - self.origin_v) * self.inv_dir_v;
            let t1 = (Vec3A::from(aabb.max) + pad_v - self.origin_v) * self.inv_dir_v;
            let near = t0.min(t1);
            let far = t0.max(t1);
            let t_enter = near.max_element();
            let t_exit = far.min_element();
            return if t_enter <= t_exit && t_exit >= 0.0 && t_enter < max_t {
                Some(t_enter)
            } else {
                None
            };
        }

        let mut t_enter = f32::NEG_INFINITY;
        let mut t_exit = f32::INFINITY;
        for axis in 0..3 {
            let lo = aabb.min[axis] - pad;
            let hi = aabb.max[axis] + pad;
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
        if t_enter <= t_exit && t_exit >= 0.0 && t_enter < max_t {
            Some(t_enter)
        } else {
            None
        }
    }
}

/// Non-fused `Vec3A` cross product matching scalar and 4-wide `Vec4` IEEE-754 rounding bit-for-bit.
#[inline(always)]
fn cross_vec3a_exact(a: Vec3A, b: Vec3A) -> Vec3A {
    let [ax, ay, az] = a.to_array();
    let [bx, by, bz] = b.to_array();
    Vec3A::new(ay * bz - by * az, az * bx - bz * ax, ax * by - bx * ay)
}

#[inline]
fn raycast_precomp_edges_vec3a(
    origin: Vec3A,
    dir: Vec3A,
    a: Vec3A,
    edge1: Vec3A,
    edge2: Vec3A,
    cull_backfaces: bool,
) -> Option<(f32, f32, f32)> {
    let pvec = cross_vec3a_exact(dir, edge2);
    let det = edge1.dot(pvec);
    let facing = if cull_backfaces {
        det > DET_EPS
    } else {
        det.abs() > DET_EPS
    };
    let inv_det = 1.0 / det;
    let tvec = origin - a;
    let raw_u = tvec.dot(pvec) * inv_det;
    let qvec = cross_vec3a_exact(tvec, edge1);
    let raw_v = dir.dot(qvec) * inv_det;
    let t = edge2.dot(qvec) * inv_det;
    let inside = (-BARY_EPS..=1.0 + BARY_EPS).contains(&raw_u)
        & (raw_v >= -BARY_EPS)
        & (raw_u + raw_v <= 1.0 + BARY_EPS);
    if !(facing & inside & (t >= 0.0)) {
        return None;
    }

    let (u, v) = clamp_barycentrics(raw_u, raw_v);
    Some((t, u, v))
}

/// Closest-hit accumulator for the binary fallback traversal (`axis-parallel`, deep, or mutated meshes).
pub(super) struct LeafTester<'a> {
    pub(super) bvh: &'a Bvh,
    pub(super) vertices: &'a [Vertex],
    pub(super) indices: &'a [u16],
    pub(super) ray: &'a Ray,
    pub(super) origin_a: Vec3A,
    pub(super) dir_a: Vec3A,
    pub(super) cull_backfaces: bool,
    pub(super) flip_winding: bool,
    pub(super) use_cached_leaf_tris: bool,
    pub(super) best_t: f32,
    pub(super) best_hit: Option<(f32, f32, usize)>,
    pub(super) triangles_tested: u32,
}

impl LeafTester<'_> {
    #[inline]
    fn test_leaf(&mut self, first: usize, count: usize) {
        let end = first.saturating_add(count);
        let flipped = self.flip_winding && self.cull_backfaces;
        if self.use_cached_leaf_tris {
            let Some(leaf) = self.bvh.leaf_tris.get(first..end) else {
                return;
            };
            for lt in leaf {
                self.triangles_tested += 1;
                let hit = if flipped {
                    raycast_precomp_edges_vec3a(self.origin_a, self.dir_a, lt.a, lt.e2, lt.e1, true)
                        .map(|(t, u_ac, v_ab)| (t, v_ab, u_ac))
                } else {
                    raycast_precomp_edges_vec3a(
                        self.origin_a,
                        self.dir_a,
                        lt.a,
                        lt.e1,
                        lt.e2,
                        self.cull_backfaces,
                    )
                };
                if let Some((t, u, v)) = hit {
                    self.consider(t, u, v, lt.face_index as usize);
                }
            }
            return;
        }

        let Some(leaf_faces) = self.bvh.tri_order.get(first..end) else {
            return;
        };
        for &face_u32 in leaf_faces {
            let face_index = face_u32 as usize;
            let base = face_index.saturating_mul(3);
            let Some(tri) = self.indices.get(base..base + 3) else {
                continue;
            };
            let (Some(va), Some(vb), Some(vc)) = (
                self.vertices.get(tri[0] as usize),
                self.vertices.get(tri[1] as usize),
                self.vertices.get(tri[2] as usize),
            ) else {
                continue;
            };
            self.triangles_tested += 1;
            let a = Vec3::from(va.pos);
            let b = Vec3::from(vb.pos);
            let c = Vec3::from(vc.pos);
            let hit = if flipped {
                raycast_triangle(self.ray, a, c, b, true).map(|(t, u_ac, v_ab)| (t, v_ab, u_ac))
            } else {
                raycast_triangle(self.ray, a, b, c, self.cull_backfaces)
            };
            if let Some((t, u, v)) = hit {
                self.consider(t, u, v, face_index);
            }
        }
    }

    #[inline]
    fn consider(&mut self, t: f32, u: f32, v: f32, face_index: usize) {
        let wins = match self.best_hit {
            None => t < self.best_t,
            Some((_, _, best_face)) => {
                t < self.best_t || (t <= self.best_t && face_index < best_face)
            }
        };
        if wins {
            self.best_t = t;
            self.best_hit = Some((u, v, face_index));
        }
    }
}

impl Bvh {
    pub(super) fn raycast_bounded_binary(
        &self,
        vertices: &[Vertex],
        indices: &[u16],
        ray: &Ray,
        max_t: f32,
        double_sided: bool,
        use_cached: bool,
    ) -> bool {
        let Some(root_aabb) = &self.root_bounds else {
            return false;
        };
        let pre = RaySlabPrecomp::new(ray);
        let Some(root_t) = pre.intersect_raw(root_aabb, max_t, SLAB_PAD_EPS) else {
            return false;
        };
        let mut tester = LeafTester {
            bvh: self,
            vertices,
            indices,
            ray,
            origin_a: pre.origin_v,
            dir_a: Vec3A::from(ray.dir),
            cull_backfaces: !double_sided,
            flip_winding: false,
            use_cached_leaf_tris: use_cached,
            best_t: max_t,
            best_hit: None,
            triangles_tested: 0,
        };
        let mut stats = BvhTraverseStats::default();
        self.traverse_binary(&pre, root_t, &mut tester, &mut stats);
        tester.best_hit.is_some()
    }

    /// Nearest-first traversal of the binary tree; handles axis-parallel rays, deep trees, and
    /// un-rebuilt mutated meshes.
    pub(super) fn traverse_binary(
        &self,
        pre: &RaySlabPrecomp,
        root_t: f32,
        tester: &mut LeafTester<'_>,
        stats: &mut BvhTraverseStats,
    ) {
        let mut stack = [(0_u32, 0.0_f32); TRAVERSAL_STACK_CAP];
        stack[0] = (0, root_t);
        let mut sp = 1_usize;

        while sp > 0 {
            sp -= 1;
            let (mut node_idx, mut node_t_enter) = stack[sp];
            loop {
                if node_t_enter >= tester.best_t {
                    break;
                }
                let Some(node) = self.nodes.get(node_idx as usize) else {
                    break;
                };

                if node.tri_count > 0 {
                    tester.test_leaf(node.right_or_first as usize, node.tri_count as usize);
                    break;
                }

                let left_idx = node_idx + 1;
                let right_idx = node.right_or_first;
                let left_t = self.nodes.get(left_idx as usize).and_then(|left| {
                    stats.nodes_visited += 1;
                    pre.intersect_raw(&left.aabb, tester.best_t, SLAB_PAD_EPS)
                });
                let right_t = self.nodes.get(right_idx as usize).and_then(|right| {
                    stats.nodes_visited += 1;
                    pre.intersect_raw(&right.aabb, tester.best_t, SLAB_PAD_EPS)
                });
                match (left_t, right_t) {
                    (Some(lt), Some(rt)) => {
                        let ((near_idx, near_t), (far_idx, far_t)) = if lt <= rt {
                            ((left_idx, lt), (right_idx, rt))
                        } else {
                            ((right_idx, rt), (left_idx, lt))
                        };
                        if sp < stack.len() {
                            stack[sp] = (far_idx, far_t);
                            sp += 1;
                        }
                        node_idx = near_idx;
                        node_t_enter = near_t;
                    }
                    (Some(lt), None) => {
                        node_idx = left_idx;
                        node_t_enter = lt;
                    }
                    (None, Some(rt)) => {
                        node_idx = right_idx;
                        node_t_enter = rt;
                    }
                    (None, None) => break,
                }
            }
        }
    }
}
