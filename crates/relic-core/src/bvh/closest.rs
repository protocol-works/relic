//! SAH-[`Bvh`] closest-point and signed-distance evaluation for arbitrary triangle meshes.

use glam::Vec3;

use super::{Bvh, TRAVERSAL_STACK_CAP};
use crate::camera::Ray;
use crate::geometry::Vertex;
use crate::raycast::Aabb;

/// Three non-coplanar, non-axis-aligned unit directions spanning distinct octants for closed-mesh
/// inside/outside voting via SIMD QBVH raycasting.
const SIGN_VOTE_DIRS: [Vec3; 3] = [
    Vec3::new(0.577_350_26, 0.591_608, 0.562_543_9),
    Vec3::new(-0.612_372_46, 0.554_700_2, -0.563_436_15),
    Vec3::new(0.041_204_2, -0.816_496_6, 0.575_880_8),
];

/// Squared Euclidean distance from `point` to the nearest point in or on `aabb` (`0.0` inside).
#[inline]
pub fn point_aabb_distance_sq(point: Vec3, aabb: &Aabb) -> f32 {
    let clamped = point.clamp(aabb.min, aabb.max);
    point.distance_squared(clamped)
}

/// Exact closest point on triangle `(a, b, c)` to `p` (Ericson, *Real-Time Collision Detection*
/// §5.1.5, handling all seven vertex/edge/face Voronoi regions without division by zero).
#[inline]
pub fn closest_point_on_triangle(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Vec3 {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }

    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let denom = d1 - d3;
        let v = if denom.abs() > 1.0e-12 {
            d1 / denom
        } else {
            0.0
        };
        return a + ab * v;
    }

    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let denom = d2 - d6;
        let w = if denom.abs() > 1.0e-12 {
            d2 / denom
        } else {
            0.0
        };
        return a + ac * w;
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let denom = (d4 - d3) + (d5 - d6);
        let w = if denom.abs() > 1.0e-12 {
            (d4 - d3) / denom
        } else {
            0.0
        };
        return b + (c - b) * w;
    }

    let denom = va + vb + vc;
    if denom.abs() <= 1.0e-12 {
        return a;
    }
    let inv = 1.0 / denom;
    let v = vb * inv;
    let w = vc * inv;
    a + ab * v + ac * w
}

#[inline]
fn triangle_outward_normal(vertices: &[Vertex], indices: &[u16], face_index: usize) -> Vec3 {
    let base = face_index.saturating_mul(3);
    let Some(tri) = indices.get(base..base + 3) else {
        return Vec3::Y;
    };
    let (Some(va), Some(vb), Some(vc)) = (
        vertices.get(tri[0] as usize),
        vertices.get(tri[1] as usize),
        vertices.get(tri[2] as usize),
    ) else {
        return Vec3::Y;
    };
    let a = Vec3::from(va.pos);
    let b = Vec3::from(vb.pos);
    let c = Vec3::from(vc.pos);
    (b - a).cross(c - a).normalize_or(Vec3::Y)
}

impl Bvh {
    /// Finds the nearest surface point on `(vertices, indices)` to `point` via branch-and-bound
    /// SAH-BVH traversal, returning `(closest_point, distance_squared, face_index)` or `None` when
    /// the hierarchy is empty.
    pub fn closest_point(
        &self,
        vertices: &[Vertex],
        indices: &[u16],
        point: Vec3,
    ) -> Option<(Vec3, f32, usize)> {
        if self.nodes.is_empty() || !point.is_finite() {
            return None;
        }
        let use_cached = self.matches_source(vertices, indices);
        let mut stack = [(0_u32, 0.0_f32); TRAVERSAL_STACK_CAP];
        let mut sp = 1_usize;
        let mut best_sq = f32::INFINITY;
        let mut best: Option<(Vec3, usize)> = None;

        while sp > 0 {
            sp -= 1;
            let (node_idx, node_dist_sq) = stack[sp];
            if node_dist_sq > best_sq {
                continue;
            }
            let Some(node) = self.nodes.get(node_idx as usize) else {
                continue;
            };
            if node.tri_count > 0 {
                let first = node.right_or_first as usize;
                let end = first.saturating_add(node.tri_count as usize);
                if use_cached {
                    let Some(tris) = self.leaf_tris.get(first..end) else {
                        continue;
                    };
                    for tri in tris {
                        let a = Vec3::from(tri.a);
                        let b = a + Vec3::from(tri.e1);
                        let c = a + Vec3::from(tri.e2);
                        let cp = closest_point_on_triangle(point, a, b, c);
                        let d2 = point.distance_squared(cp);
                        if d2 < best_sq {
                            best_sq = d2;
                            best = Some((cp, tri.face_index as usize));
                        }
                    }
                } else {
                    let Some(order) = self.tri_order.get(first..end) else {
                        continue;
                    };
                    for &fi in order {
                        let base = (fi as usize).saturating_mul(3);
                        let Some(idx_slice) = indices.get(base..base + 3) else {
                            continue;
                        };
                        let (Some(va), Some(vb), Some(vc)) = (
                            vertices.get(idx_slice[0] as usize),
                            vertices.get(idx_slice[1] as usize),
                            vertices.get(idx_slice[2] as usize),
                        ) else {
                            continue;
                        };
                        let cp = closest_point_on_triangle(
                            point,
                            Vec3::from(va.pos),
                            Vec3::from(vb.pos),
                            Vec3::from(vc.pos),
                        );
                        let d2 = point.distance_squared(cp);
                        if d2 < best_sq {
                            best_sq = d2;
                            best = Some((cp, fi as usize));
                        }
                    }
                }
            } else {
                let left_idx = node_idx + 1;
                let right_idx = node.right_or_first;
                let left_d2 = self
                    .nodes
                    .get(left_idx as usize)
                    .map_or(f32::INFINITY, |n| point_aabb_distance_sq(point, &n.aabb));
                let right_d2 = self
                    .nodes
                    .get(right_idx as usize)
                    .map_or(f32::INFINITY, |n| point_aabb_distance_sq(point, &n.aabb));

                let (near_idx, near_d2, far_idx, far_d2) = if left_d2 <= right_d2 {
                    (left_idx, left_d2, right_idx, right_d2)
                } else {
                    (right_idx, right_d2, left_idx, left_d2)
                };
                if far_d2 <= best_sq && sp < TRAVERSAL_STACK_CAP {
                    stack[sp] = (far_idx, far_d2);
                    sp += 1;
                }
                if near_d2 <= best_sq && sp < TRAVERSAL_STACK_CAP {
                    stack[sp] = (near_idx, near_d2);
                    sp += 1;
                }
            }
        }

        best.map(|(cp, fi)| (cp, best_sq, fi))
    }

    /// Evaluates the exact signed Euclidean distance from `point` to a triangle mesh
    /// `(vertices, indices)` (`< 0.0` inside a closed outward-CCW mesh, `0.0` on the surface,
    /// `> 0.0` outside), or `None` when the hierarchy is empty.
    ///
    /// Points outside [`Self::root_aabb`] skip ray-based sign determination completely; interior
    /// AABB candidates classify sign via 3-direction SIMD QBVH first-hit orientation voting so
    /// concave creases never invert sign and open single-sided sheets remain non-negative.
    pub fn signed_distance(
        &self,
        vertices: &[Vertex],
        indices: &[u16],
        point: Vec3,
    ) -> Option<f32> {
        let root_aabb = self.root_bounds?;
        let (_, dist_sq, _) = self.closest_point(vertices, indices, point)?;
        let dist = dist_sq.sqrt();
        if dist <= 1.0e-6 {
            return Some(0.0);
        }
        if !root_aabb.contains(point) {
            return Some(dist);
        }

        let mut inside_votes = 0_u32;
        for dir in SIGN_VOTE_DIRS {
            let ray = Ray::new(point, dir);
            let Some(hit) = self.raycast(vertices, indices, &ray, true) else {
                // Any ray escaping to infinity proves `point` is outside any closed solid.
                return Some(dist);
            };
            let outward_n = triangle_outward_normal(vertices, indices, hit.face_index);
            if dir.dot(outward_n) > 0.0 {
                inside_votes += 1;
            }
        }
        if inside_votes >= 2 {
            Some(-dist)
        } else {
            Some(dist)
        }
    }
}
