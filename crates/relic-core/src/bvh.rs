//! Flat, array-backed 12-bin Surface Area Heuristic (SAH) Bounding Volume Hierarchy ([`Bvh`])
//! collapsed into a 4-wide SoA QBVH (`glam::Vec4` / `glam::Vec3A`) for `O(log N)` exact
//! Möller–Trumbore triangle-mesh raycasting.
//!
//! [`MeshData`] builds and caches a [`Bvh`] lazily on demand for meshes with at
//! least 24 triangles, keeping small primitives (`BoxGeometry`, `PlaneGeometry`) allocation-free
//! while accelerating dense procedural and custom meshes by orders of magnitude.

use glam::{Vec2, Vec3, Vec3A};

use crate::camera::Ray;
use crate::geometry::{MeshData, Vertex};
use crate::raycast::{Aabb, TriangleHit};

mod binary;
mod closest;
mod sah;
mod wide;

pub use closest::{closest_point_on_triangle, point_aabb_distance_sq};

use binary::{LeafTester, RaySlabPrecomp};

const MAX_LEAF_TRIS: usize = 4;
const MAX_TREE_DEPTH: u32 = 48;
const TRAVERSAL_STACK_CAP: usize = 64;
const SLAB_PAD_EPS: f32 = 2e-6;

/// Structural summary of a built [`Bvh`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BvhStats {
    /// Total number of internal and leaf nodes in the flat BVH array.
    pub node_count: usize,
    /// Number of leaf nodes storing triangle ranges.
    pub leaf_count: usize,
    /// Maximum root-to-leaf depth (`0` for an empty BVH, `1` for a single root leaf).
    pub max_depth: u32,
}

/// Per-ray traversal counters returned by [`Bvh::raycast_with_stats`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BvhTraverseStats {
    /// Number of BVH node bounding boxes tested during traversal. The four-wide traversal tests
    /// boxes four at a time and counts all four, including lanes a node leaves unused.
    pub nodes_visited: u32,
    /// Number of leaf triangles tested with exact Möller–Trumbore intersection.
    pub triangles_tested: u32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct BvhNode {
    aabb: Aabb,
    /// For internal nodes (`tri_count == 0`): index of the right child in `Bvh::nodes`
    /// (the left child is always `node_index + 1` in pre-order layout).
    /// For leaf nodes (`tri_count > 0`): start offset into `Bvh::tri_order`.
    right_or_first: u32,
    /// Number of triangles in this leaf, or `0` for an internal split node.
    tri_count: u32,
}

/// Pre-packed 16-byte-aligned SIMD triangle (`Vec3A`) with cached surface normal and UVs.
#[derive(Clone, Copy, Debug, PartialEq)]
struct LeafTri {
    a: Vec3A,
    e1: Vec3A,
    e2: Vec3A,
    face_index: u32,
    normal: Vec3,
    uv_a: Vec2,
    uv_b: Vec2,
    uv_c: Vec2,
}

#[inline]
fn aabb_half_area(aabb: Aabb) -> f32 {
    let e = (aabb.max - aabb.min).max(Vec3::ZERO);
    e.x * e.y + e.y * e.z + e.z * e.x
}

/// Fast slab ray–[`Aabb`] entry distance test bounded by `max_t`.
///
/// Returns `Some(t_enter.max(0.0))` when `ray` intersects `aabb` with
/// `t_enter <= t_exit && t_exit >= 0.0 && t_enter < max_t`, or `None` on a miss.
#[inline]
pub fn raycast_aabb_distance(ray: &Ray, aabb: &Aabb, max_t: f32) -> Option<f32> {
    let dir_a = Vec3A::from(ray.dir);
    if dir_a.length_squared() < 1e-12 {
        return None;
    }
    if !dir_a.abs().cmplt(Vec3A::splat(1e-12)).any() {
        let origin_a = Vec3A::from(ray.origin);
        let inv_dir_a = Vec3A::ONE / dir_a;
        let t0 = (Vec3A::from(aabb.min) - origin_a) * inv_dir_a;
        let t1 = (Vec3A::from(aabb.max) - origin_a) * inv_dir_a;
        let t_enter = t0.min(t1).max_element();
        let t_exit = t0.max(t1).min_element();
        return if t_enter <= t_exit && t_exit >= 0.0 && t_enter < max_t {
            Some(t_enter.max(0.0))
        } else {
            None
        };
    }
    RaySlabPrecomp::new(ray)
        .intersect_raw(aabb, max_t, 0.0)
        .map(|t| t.max(0.0))
}

/// Determinants at or below this are treated as a ray parallel to the triangle.
const DET_EPS: f32 = 1e-8;
/// Slack on the barycentric bounds so rays through a shared edge hit one of its triangles.
const BARY_EPS: f32 = 1e-6;

/// Pulls barycentrics accepted within [`BARY_EPS`] of the triangle back onto it.
#[inline]
fn clamp_barycentrics(raw_u: f32, raw_v: f32) -> (f32, f32) {
    let mut u = raw_u.clamp(0.0, 1.0);
    let mut v = raw_v.clamp(0.0, 1.0);
    let sum = u + v;
    if sum > 1.0 {
        let inv_sum = 1.0 / sum;
        u *= inv_sum;
        v *= inv_sum;
    }
    (u, v)
}

/// Flat contiguous Bounding Volume Hierarchy built with 12-bin Surface Area Heuristic (SAH)
/// partitioning and collapsed into a 4-wide SoA QBVH for allocation-free SIMD triangle raycasting.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Bvh {
    nodes: Vec<BvhNode>,
    /// Four-wide SoA collapse of `nodes` used by raycasts; empty when the tree is too deep for it.
    wide: wide::WideTree,
    root_bounds: Option<Aabb>,
    root_min_pad: Vec3A,
    root_max_pad: Vec3A,
    tri_order: Vec<u32>,
    leaf_tris: Vec<LeafTri>,
    source_triangle_count: usize,
    source_vertex_count: usize,
    vertex_stamp: [[u32; 3]; 3],
    index_stamp: [u16; 3],
    leaf_count: usize,
    max_depth: u32,
}

#[inline]
fn sample_vertex_stamp(vertices: &[Vertex]) -> [[u32; 3]; 3] {
    if vertices.is_empty() {
        return [[0; 3]; 3];
    }
    let last = vertices.len() - 1;
    let mid = vertices.len() / 2;
    [
        vertices[0].pos.map(f32::to_bits),
        vertices[mid].pos.map(f32::to_bits),
        vertices[last].pos.map(f32::to_bits),
    ]
}

#[inline]
fn sample_index_stamp(indices: &[u16]) -> [u16; 3] {
    if indices.is_empty() {
        return [0; 3];
    }
    let last = indices.len() - 1;
    let mid = indices.len() / 2;
    [indices[0], indices[mid], indices[last]]
}

impl Bvh {
    /// Bytes the hierarchy occupies outside itself.
    pub(crate) fn heap_bytes(&self) -> usize {
        self.nodes.capacity() * size_of::<BvhNode>()
            + self.tri_order.capacity() * size_of::<u32>()
            + self.leaf_tris.capacity() * size_of::<LeafTri>()
            + self.wide.heap_bytes()
    }

    /// Builds a 12-bin SAH [`Bvh`] (plus its 4-wide SoA QBVH collapse) over indexed
    /// counter-clockwise triangles `(vertices, indices)`.
    pub fn build(vertices: &[Vertex], indices: &[u16]) -> Self {
        let source_triangle_count = indices.len() / 3;
        let source_vertex_count = vertices.len();
        let vertex_stamp = sample_vertex_stamp(vertices);
        let index_stamp = sample_index_stamp(indices);
        if vertices.is_empty() || source_triangle_count == 0 {
            return Self {
                source_triangle_count,
                source_vertex_count,
                vertex_stamp,
                index_stamp,
                ..Self::default()
            };
        }

        let Some(mut build) = sah::BuildData::extract(vertices, indices) else {
            return Self {
                source_triangle_count,
                source_vertex_count,
                vertex_stamp,
                index_stamp,
                ..Self::default()
            };
        };

        let tri_len = build.order.len();
        let root_aabb = build.root_aabb;
        let root_cmin = build.root_cmin;
        let root_cmax = build.root_cmax;
        let mut bvh = Self {
            nodes: Vec::with_capacity(tri_len * 2),
            wide: wide::WideTree::default(),
            root_bounds: None,
            root_min_pad: Vec3A::ZERO,
            root_max_pad: Vec3A::ZERO,
            tri_order: Vec::with_capacity(tri_len),
            leaf_tris: Vec::with_capacity(tri_len),
            source_triangle_count,
            source_vertex_count,
            vertex_stamp,
            index_stamp,
            leaf_count: 0,
            max_depth: 0,
        };
        let ctx = sah::BuildArrays {
            vertices,
            indices,
            face_indices: &build.face_indices,
            tris: &build.tris,
        };
        bvh.build_recursive(&ctx, &mut build.order, root_aabb, root_cmin, root_cmax, 1);
        if let Some(root) = bvh.nodes.first() {
            bvh.root_bounds = Some(root.aabb);
            let pad = Vec3A::splat(SLAB_PAD_EPS);
            bvh.root_min_pad = Vec3A::from(root.aabb.min) - pad;
            bvh.root_max_pad = Vec3A::from(root.aabb.max) + pad;
        }
        if bvh.max_depth <= wide::MAX_COLLAPSE_DEPTH {
            bvh.wide = wide::collapse(&bvh.nodes, &bvh.leaf_tris);
        }
        bvh
    }

    /// Builds a 12-bin SAH [`Bvh`] from a [`MeshData`].
    pub fn from_mesh(mesh: &MeshData) -> Self {
        Self::build(&mesh.vertices, &mesh.indices)
    }

    pub(crate) fn cooked_parts(&self) -> (Vec<(Aabb, u32, u32)>, &[u32]) {
        let nodes = self
            .nodes
            .iter()
            .map(|n| (n.aabb, n.right_or_first, n.tri_count))
            .collect();
        (nodes, &self.tri_order)
    }

    pub(crate) fn from_cooked_parts(
        raw_nodes: &[(Aabb, u32, u32)],
        tri_order: Vec<u32>,
        vertices: &[Vertex],
        indices: &[u16],
    ) -> Option<Self> {
        let source_triangle_count = indices.len() / 3;
        let source_vertex_count = vertices.len();
        let vertex_stamp = sample_vertex_stamp(vertices);
        let index_stamp = sample_index_stamp(indices);
        if raw_nodes.is_empty() {
            if !tri_order.is_empty() {
                return None;
            }
            return Some(Self {
                source_triangle_count,
                source_vertex_count,
                vertex_stamp,
                index_stamp,
                ..Self::default()
            });
        }
        if vertices.is_empty() || source_triangle_count == 0 {
            return None;
        }

        let mut visited = vec![false; raw_nodes.len()];
        let mut stack = Vec::with_capacity(MAX_TREE_DEPTH as usize + 1);
        stack.push((0_u32, 1_u32));
        let mut max_depth = 0_u32;
        let mut leaf_count = 0_usize;
        let mut next_leaf_offset = 0_usize;

        while let Some((node_idx, depth)) = stack.pop() {
            if depth > MAX_TREE_DEPTH {
                return None;
            }
            let idx = node_idx as usize;
            let &(aabb, right_or_first, tri_count) = raw_nodes.get(idx)?;
            if visited[idx] {
                return None;
            }
            visited[idx] = true;
            if !aabb.min.is_finite() || !aabb.max.is_finite() || !aabb.min.cmple(aabb.max).all() {
                return None;
            }
            if depth > max_depth {
                max_depth = depth;
            }
            if tri_count == 0 {
                let left = node_idx.checked_add(1)?;
                let right = right_or_first;
                if (left as usize) >= raw_nodes.len()
                    || (right as usize) >= raw_nodes.len()
                    || right <= left
                {
                    return None;
                }
                stack.push((right, depth + 1));
                stack.push((left, depth + 1));
            } else {
                leaf_count += 1;
                if right_or_first as usize != next_leaf_offset {
                    return None;
                }
                next_leaf_offset = next_leaf_offset.checked_add(tri_count as usize)?;
                if next_leaf_offset > tri_order.len() {
                    return None;
                }
            }
        }
        if next_leaf_offset != tri_order.len() || !visited.into_iter().all(|v| v) {
            return None;
        }

        let mut leaf_tris = Vec::with_capacity(tri_order.len());
        for &face_index in &tri_order {
            let fi = face_index as usize;
            if fi >= source_triangle_count {
                return None;
            }
            let base = fi * 3;
            let va = *vertices.get(*indices.get(base)? as usize)?;
            let vb = *vertices.get(*indices.get(base + 1)? as usize)?;
            let vc = *vertices.get(*indices.get(base + 2)? as usize)?;
            let a = Vec3A::from(va.pos);
            let e1 = Vec3A::from(vb.pos) - a;
            let e2 = Vec3A::from(vc.pos) - a;
            if !(a.is_finite() && e1.is_finite() && e2.is_finite()) {
                return None;
            }
            let normal = Vec3::from(e1).cross(Vec3::from(e2)).normalize_or(Vec3::Y);
            leaf_tris.push(LeafTri {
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

        let nodes: Vec<BvhNode> = raw_nodes
            .iter()
            .map(|&(aabb, right_or_first, tri_count)| BvhNode {
                aabb,
                right_or_first,
                tri_count,
            })
            .collect();
        let root_aabb = nodes[0].aabb;
        let pad = Vec3A::splat(SLAB_PAD_EPS);
        let wide = if max_depth <= wide::MAX_COLLAPSE_DEPTH {
            wide::collapse(&nodes, &leaf_tris)
        } else {
            wide::WideTree::default()
        };

        Some(Self {
            nodes,
            wide,
            root_bounds: Some(root_aabb),
            root_min_pad: Vec3A::from(root_aabb.min) - pad,
            root_max_pad: Vec3A::from(root_aabb.max) + pad,
            tri_order,
            leaf_tris,
            source_triangle_count,
            source_vertex_count,
            vertex_stamp,
            index_stamp,
            leaf_count,
            max_depth,
        })
    }

    /// Returns `true` when the hierarchy contains zero triangles.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.root_bounds.is_none()
    }

    /// Number of source triangles (`indices.len() / 3`) this BVH was built over.
    #[inline]
    pub fn triangle_count(&self) -> usize {
        self.source_triangle_count
    }

    #[inline]
    pub(crate) fn matches_source(&self, vertices: &[Vertex], indices: &[u16]) -> bool {
        self.source_triangle_count == indices.len() / 3
            && self.source_vertex_count == vertices.len()
            && self.vertex_stamp == sample_vertex_stamp(vertices)
            && self.index_stamp == sample_index_stamp(indices)
    }

    /// Root bounding box enclosing all valid triangles, or `None` if empty.
    #[inline]
    pub fn root_aabb(&self) -> Option<Aabb> {
        self.root_bounds
    }

    /// Structural node, leaf, and depth statistics for this hierarchy.
    #[inline]
    pub fn stats(&self) -> BvhStats {
        BvhStats {
            node_count: self.nodes.len(),
            leaf_count: self.leaf_count,
            max_depth: self.max_depth,
        }
    }

    /// Collects `(depth, local_aabb)` pairs for every internal and leaf node up to `max_depth`
    /// (with the root node at `depth == 0`) in pre-order, appending them to `out`.
    pub fn collect_node_aabbs(&self, max_depth: u32, out: &mut Vec<(u32, Aabb)>) {
        if self.nodes.is_empty() {
            return;
        }
        let mut stack = Vec::with_capacity(32);
        stack.push((0_u32, 0_u32));
        while let Some((node_idx, depth)) = stack.pop() {
            let Some(node) = self.nodes.get(node_idx as usize) else {
                continue;
            };
            out.push((depth, node.aabb));
            if node.tri_count == 0 && depth < max_depth {
                stack.push((node.right_or_first, depth + 1));
                stack.push((node_idx + 1, depth + 1));
            }
        }
    }

    /// Returns `(depth, local_aabb)` pairs for every BVH node with `depth <= max_depth`
    /// (`depth == 0` is the root bounding box).
    pub fn level_aabbs(&self, max_depth: u32) -> Vec<(u32, Aabb)> {
        let mut out = Vec::new();
        self.collect_node_aabbs(max_depth, &mut out);
        out
    }

    /// Appends zero-based source triangle indices (`0..triangle_count`) from every leaf node whose
    /// [`Aabb`] overlaps `query`.
    pub fn query_aabb(&self, query: &Aabb, out_faces: &mut Vec<u32>) {
        if self.nodes.is_empty() {
            return;
        }
        let q_min = query.min.min(query.max);
        let q_max = query.min.max(query.max);
        let mut stack = Vec::with_capacity(32);
        stack.push(0_u32);
        while let Some(node_idx) = stack.pop() {
            let Some(node) = self.nodes.get(node_idx as usize) else {
                continue;
            };
            if node.aabb.max.x < q_min.x
                || node.aabb.min.x > q_max.x
                || node.aabb.max.y < q_min.y
                || node.aabb.min.y > q_max.y
                || node.aabb.max.z < q_min.z
                || node.aabb.min.z > q_max.z
            {
                continue;
            }
            if node.tri_count > 0 {
                let first = node.right_or_first as usize;
                let end = first.saturating_add(node.tri_count as usize);
                if let Some(leaf_tris) = self.tri_order.get(first..end) {
                    out_faces.extend_from_slice(leaf_tris);
                }
            } else {
                stack.push(node.right_or_first);
                stack.push(node_idx + 1);
            }
        }
    }

    /// Exact Möller–Trumbore raycast accelerated by front-to-back 4-wide SIMD QBVH traversal.
    #[inline]
    pub fn raycast(
        &self,
        vertices: &[Vertex],
        indices: &[u16],
        ray: &Ray,
        double_sided: bool,
    ) -> Option<TriangleHit> {
        self.raycast_inner_tracked::<false>(vertices, indices, ray, double_sided, false)
            .0
    }

    /// Fast early-exit occlusion test returning `true` when `ray` hits any triangle at distance
    /// `0.0 <= t < max_t`.
    pub fn raycast_any(
        &self,
        vertices: &[Vertex],
        indices: &[u16],
        ray: &Ray,
        max_t: f32,
        double_sided: bool,
    ) -> bool {
        if self.root_bounds.is_none() || max_t <= 0.0 || max_t.is_nan() {
            return false;
        }
        let dir_a = Vec3A::from(ray.dir);
        if dir_a.length_squared() < 1e-12 {
            return false;
        }
        let use_cached = self.matches_source(vertices, indices);
        if !self.wide.is_empty() && use_cached && !dir_a.abs().cmplt(Vec3A::splat(1e-12)).any() {
            let origin_a = Vec3A::from(ray.origin);
            let inv_dir_a = Vec3A::ONE / dir_a;
            let neg_o_inv_a = -origin_a * inv_dir_a;
            if neg_o_inv_a.is_finite() {
                let t0 = (self.root_min_pad - origin_a) * inv_dir_a;
                let t1 = (self.root_max_pad - origin_a) * inv_dir_a;
                let t_enter = t0.min(t1).max_element();
                let t_exit = t0.max(t1).min_element();
                if !(t_enter <= t_exit && t_exit >= 0.0 && t_enter < max_t) {
                    return false;
                }
                return wide::traverse_any(
                    &self.wide,
                    ray,
                    Vec3::from(inv_dir_a),
                    Vec3::from(neg_o_inv_a),
                    max_t,
                    !double_sided,
                );
            }
        }
        self.raycast_bounded_binary(vertices, indices, ray, max_t, double_sided, use_cached)
    }

    /// Exact Möller–Trumbore raycast returning both the winning [`TriangleHit`] and [`BvhTraverseStats`].
    #[inline]
    pub fn raycast_with_stats(
        &self,
        vertices: &[Vertex],
        indices: &[u16],
        ray: &Ray,
        double_sided: bool,
    ) -> (Option<TriangleHit>, BvhTraverseStats) {
        self.raycast_inner_tracked::<true>(vertices, indices, ray, double_sided, false)
    }

    #[inline]
    pub(crate) fn raycast_inner(
        &self,
        vertices: &[Vertex],
        indices: &[u16],
        ray: &Ray,
        double_sided: bool,
        flip_winding: bool,
    ) -> (Option<TriangleHit>, BvhTraverseStats) {
        self.raycast_inner_tracked::<false>(vertices, indices, ray, double_sided, flip_winding)
    }

    pub(crate) fn raycast_inner_tracked<const TRACK_STATS: bool>(
        &self,
        vertices: &[Vertex],
        indices: &[u16],
        ray: &Ray,
        double_sided: bool,
        flip_winding: bool,
    ) -> (Option<TriangleHit>, BvhTraverseStats) {
        let mut stats = BvhTraverseStats::default();
        let Some(root_aabb) = &self.root_bounds else {
            return (None, stats);
        };
        let dir_a = Vec3A::from(ray.dir);
        if dir_a.length_squared() < 1e-12 {
            return (None, stats);
        }

        let use_cached = self.matches_source(vertices, indices);
        // Fast SIMD path: non-axis-parallel ray on an unmutated mesh with a 4-wide SoA QBVH.
        if !self.wide.is_empty() && use_cached && !dir_a.abs().cmplt(Vec3A::splat(1e-12)).any() {
            let origin_a = Vec3A::from(ray.origin);
            let inv_dir_a = Vec3A::ONE / dir_a;
            let neg_o_inv_a = -origin_a * inv_dir_a;
            if neg_o_inv_a.is_finite() {
                if TRACK_STATS {
                    stats.nodes_visited += 1;
                }
                let t0 = (self.root_min_pad - origin_a) * inv_dir_a;
                let t1 = (self.root_max_pad - origin_a) * inv_dir_a;
                let t_enter = t0.min(t1).max_element();
                let t_exit = t0.max(t1).min_element();
                if !(t_enter <= t_exit && t_exit >= 0.0) {
                    return (None, stats);
                }
                let hit = wide::traverse::<TRACK_STATS>(
                    &self.wide,
                    ray,
                    Vec3::from(inv_dir_a),
                    Vec3::from(neg_o_inv_a),
                    f32::INFINITY,
                    !double_sided,
                    flip_winding,
                    &mut stats,
                );
                return (hit, stats);
            }
        }

        let pre = RaySlabPrecomp::new(ray);
        stats.nodes_visited += 1;
        let Some(root_t) = pre.intersect_raw(root_aabb, f32::INFINITY, SLAB_PAD_EPS) else {
            return (None, stats);
        };

        let mut tester = LeafTester {
            bvh: self,
            vertices,
            indices,
            ray,
            origin_a: pre.origin_v,
            dir_a,
            cull_backfaces: !double_sided,
            flip_winding,
            use_cached_leaf_tris: use_cached,
            best_t: f32::INFINITY,
            best_hit: None,
            triangles_tested: 0,
        };
        self.traverse_binary(&pre, root_t, &mut tester, &mut stats);
        stats.triangles_tested = tester.triangles_tested;

        let Some((u, v, face_index)) = tester.best_hit else {
            return (None, stats);
        };
        let distance = tester.best_t;
        let w = (1.0 - u - v).max(0.0);
        let base = face_index.saturating_mul(3);
        let Some(tri) = indices.get(base..base + 3) else {
            return (None, stats);
        };
        let (Some(va), Some(vb), Some(vc)) = (
            vertices.get(tri[0] as usize),
            vertices.get(tri[1] as usize),
            vertices.get(tri[2] as usize),
        ) else {
            return (None, stats);
        };
        let a = Vec3::from(va.pos);
        let b = Vec3::from(vb.pos);
        let c = Vec3::from(vc.pos);
        let mut normal = (b - a).cross(c - a).normalize_or(Vec3::Y);
        if normal.dot(ray.dir) > 0.0 {
            normal = -normal;
        }
        let uv = Vec2::from(va.uv) * w + Vec2::from(vb.uv) * u + Vec2::from(vc.uv) * v;
        (
            Some(TriangleHit {
                distance,
                point: ray.at(distance),
                normal,
                uv,
                barycentric: Vec3::new(w, u, v),
                face_index,
            }),
            stats,
        )
    }
}

#[cfg(test)]
mod tests {
    use glam::Vec3;

    use super::*;
    use crate::geometry::TorusGeometry;
    use crate::math::hash;
    use crate::raycast::raycast_triangle;

    fn brute_force_raycast(mesh: &MeshData, ray: &Ray, double_sided: bool) -> Option<TriangleHit> {
        let cull_backfaces = !double_sided;
        let mut best: Option<(f32, f32, f32, usize, Vertex, Vertex, Vertex)> = None;
        for (face_index, tri) in mesh.indices.as_chunks::<3>().0.iter().enumerate() {
            let va = mesh.vertices[tri[0] as usize];
            let vb = mesh.vertices[tri[1] as usize];
            let vc = mesh.vertices[tri[2] as usize];
            let Some((t, u, v)) = raycast_triangle(
                ray,
                Vec3::from(va.pos),
                Vec3::from(vb.pos),
                Vec3::from(vc.pos),
                cull_backfaces,
            ) else {
                continue;
            };
            if best.is_none_or(|(bt, ..)| t < bt) {
                best = Some((t, u, v, face_index, va, vb, vc));
            }
        }
        let (distance, u, v, face_index, va, vb, vc) = best?;
        let w = (1.0 - u - v).max(0.0);
        let a = Vec3::from(va.pos);
        let b = Vec3::from(vb.pos);
        let c = Vec3::from(vc.pos);
        let mut normal = (b - a).cross(c - a).normalize_or(Vec3::Y);
        if normal.dot(ray.dir) > 0.0 {
            normal = -normal;
        }
        let uv = Vec2::from(va.uv) * w + Vec2::from(vb.uv) * u + Vec2::from(vc.uv) * v;
        Some(TriangleHit {
            distance,
            point: ray.at(distance),
            normal,
            uv,
            barycentric: Vec3::new(w, u, v),
            face_index,
        })
    }

    fn assert_hits_match(bvh_hit: Option<TriangleHit>, brute_hit: Option<TriangleHit>, idx: usize) {
        match (bvh_hit, brute_hit) {
            (None, None) => {}
            (Some(a), Some(b)) => {
                assert!(
                    (a.distance - b.distance).abs() < 1e-5,
                    "ray {idx}: distance mismatch bvh={} vs brute={}",
                    a.distance,
                    b.distance
                );
                assert!(
                    a.point.distance(b.point) < 1e-5,
                    "ray {idx}: point mismatch bvh={} vs brute={}",
                    a.point,
                    b.point
                );
                assert!(
                    a.normal.distance(b.normal) < 1e-5,
                    "ray {idx}: normal mismatch bvh={} vs brute={}",
                    a.normal,
                    b.normal
                );
                assert!(
                    a.uv.distance(b.uv) < 1e-5,
                    "ray {idx}: uv mismatch bvh={} vs brute={}",
                    a.uv,
                    b.uv
                );
                assert!(
                    a.barycentric.distance(b.barycentric) < 1e-5,
                    "ray {idx}: barycentric mismatch bvh={} vs brute={}",
                    a.barycentric,
                    b.barycentric
                );
                assert_eq!(a.face_index, b.face_index, "ray {idx}: face_index mismatch");
            }
            (a, b) => panic!("ray {idx}: hit presence mismatch bvh={a:?} vs brute={b:?}"),
        }
    }

    #[test]
    fn high_poly_torus_bvh_matches_brute_force_and_prunes_logarithmically() {
        let mesh = TorusGeometry::new(1.5, 0.45, 48, 96).to_mesh_data();
        let total_tris = mesh.triangle_count();
        assert_eq!(total_tris, 9_216);

        let bvh = Bvh::from_mesh(&mesh);
        let stats = bvh.stats();
        assert!(stats.node_count > stats.leaf_count);
        assert!(stats.leaf_count >= total_tris / MAX_LEAF_TRIS);
        assert!(stats.max_depth > 4 && stats.max_depth <= MAX_TREE_DEPTH);

        let max_allowed_tris = (total_tris / 15) as u32;
        let mut hit_count = 0_usize;
        let mut miss_count = 0_usize;

        for i in 0..256_i32 {
            let ray = match i {
                // Explicit torus-hole misses along Z and tilted angles through the inner hole (r < 1.05).
                0..=23 => {
                    let angle = (i as f32) * 0.27;
                    let r = 0.85 * hash(i, 1);
                    let origin = Vec3::new(r * angle.cos(), r * angle.sin(), 4.5);
                    let target = Vec3::new(r * 0.3 * angle.cos(), r * 0.3 * angle.sin(), -4.5);
                    Ray::new(origin, target - origin)
                }
                // Explicit outer & inner silhouette grazing rays (outer r = 1.95, inner r = 1.05).
                24..=55 => {
                    let eps = ((i - 39) as f32) * 2e-4;
                    let x = if i % 2 == 0 { 1.95 + eps } else { 1.05 + eps };
                    Ray::new(Vec3::new(x, 0.0, 4.0), Vec3::NEG_Z)
                }
                // Rays originating inside the torus tube (testing backface culling vs double_sided!).
                56..=79 => {
                    let theta = (i as f32) * 0.35;
                    let origin = Vec3::new(1.5 * theta.cos(), 1.5 * theta.sin(), 0.0);
                    let dir = Vec3::new(
                        hash(i, 2) * 2.0 - 1.0,
                        hash(i, 3) * 2.0 - 1.0,
                        hash(i, 4) * 2.0 - 1.0,
                    );
                    Ray::new(origin, dir)
                }
                // Deterministic general 3D rays spanning oblique hits, multi-wall crossings, and misses.
                _ => {
                    let ox = (hash(i, 11) * 2.0 - 1.0) * 3.5;
                    let oy = (hash(i, 17) * 2.0 - 1.0) * 3.5;
                    let oz = (hash(i, 23) * 2.0 - 1.0) * 3.5;
                    let tx = (hash(i, 29) * 2.0 - 1.0) * 2.3;
                    let ty = (hash(i, 37) * 2.0 - 1.0) * 2.3;
                    let tz = (hash(i, 43) * 2.0 - 1.0) * 0.9;
                    let origin = Vec3::new(ox, oy, oz);
                    let target = Vec3::new(tx, ty, tz);
                    Ray::new(origin, target - origin)
                }
            };

            for double_sided in [false, true] {
                let (bvh_hit, tstats) =
                    bvh.raycast_with_stats(&mesh.vertices, &mesh.indices, &ray, double_sided);
                let brute_hit = brute_force_raycast(&mesh, &ray, double_sided);
                assert_hits_match(bvh_hit, brute_hit, i as usize);
                assert!(
                    tstats.triangles_tested < max_allowed_tris,
                    "ray {i} (double_sided={double_sided}) tested {} triangles >= {}",
                    tstats.triangles_tested,
                    max_allowed_tris
                );

                // MeshData::raycast_sided delegates to the lazy BVH automatically for >= 24 tris.
                let mesh_hit = mesh.raycast_sided(&ray, double_sided);
                assert_hits_match(mesh_hit, brute_hit, i as usize);

                if let Some(hit) = bvh_hit {
                    hit_count += 1;
                    assert!(bvh.raycast_any(
                        &mesh.vertices,
                        &mesh.indices,
                        &ray,
                        hit.distance + 1e-3,
                        double_sided
                    ));
                    if hit.distance > 1e-3 {
                        assert!(!bvh.raycast_any(
                            &mesh.vertices,
                            &mesh.indices,
                            &ray,
                            hit.distance - 1e-3,
                            double_sided
                        ));
                    }
                } else {
                    miss_count += 1;
                    assert!(!bvh.raycast_any(
                        &mesh.vertices,
                        &mesh.indices,
                        &ray,
                        f32::INFINITY,
                        double_sided
                    ));
                }
            }
        }

        assert!(mesh.has_cached_bvh());
        assert!(hit_count > 120, "expected ample hits, got {hit_count}");
        assert!(miss_count > 60, "expected ample misses, got {miss_count}");
    }

    #[test]
    fn coincident_centroids_fall_back_to_median_split_with_bounded_leaves() {
        // 16 triangles all sharing the exact same centroid (0, 0, 0) trigger median fallback.
        let mut vertices = Vec::new();
        let mut indices = Vec::new();
        for k in 0..16_u16 {
            let z = -(k as f32) * 0.25;
            let base = vertices.len() as u16;
            vertices.push(Vertex::new([-1.0, -0.5, z], [0.0, 0.0, 1.0], [0.0, 0.0]));
            vertices.push(Vertex::new([1.0, -0.5, z], [0.0, 0.0, 1.0], [1.0, 0.0]));
            vertices.push(Vertex::new([0.0, 1.0, z], [0.0, 0.0, 1.0], [0.5, 1.0]));
            vertices[base as usize].pos[2] = 0.0;
            vertices[(base + 1) as usize].pos[2] = 0.0;
            vertices[(base + 2) as usize].pos[2] = 0.0;
            indices.extend_from_slice(&[base, base + 1, base + 2]);
        }
        let bvh = Bvh::build(&vertices, &indices);
        assert_eq!(bvh.stats().leaf_count, 4);
        let ray = Ray::new(Vec3::new(0.0, 0.0, 2.0), Vec3::NEG_Z);
        let hit = bvh
            .raycast(&vertices, &indices, &ray, false)
            .expect("coincident hit");
        assert_eq!(hit.face_index, 0);
    }

    #[test]
    fn mesh_data_mutation_and_rebuild_bvh_stay_safe_and_consistent() {
        let mut mesh = TorusGeometry::new(1.2, 0.35, 16, 24).to_mesh_data();
        assert!(!mesh.has_cached_bvh());

        let hit_ray = Ray::new(Vec3::new(1.2, 0.0, 4.0), Vec3::NEG_Z);
        assert!(mesh.raycast(&hit_ray).is_some());
        assert!(mesh.has_cached_bvh());

        // Clone preserves the already-built Arc<Bvh> and PartialEq ignores cache state.
        let fresh_unbuilt = TorusGeometry::new(1.2, 0.35, 16, 24).to_mesh_data();
        assert!(!fresh_unbuilt.has_cached_bvh());
        assert_eq!(mesh, fresh_unbuilt);
        let cloned = mesh.clone();
        assert!(cloned.has_cached_bvh());

        // Direct in-place vertex translation even BEFORE rebuild_bvh falls back safely via O(1) stamp check,
        // and calling rebuild_bvh refreshes the cached BVH to accelerate the new coordinates.
        for v in &mut mesh.vertices {
            v.pos[0] += 10.0;
        }
        let shifted_ray = Ray::new(Vec3::new(11.2, 0.0, 4.0), Vec3::NEG_Z);
        assert!(mesh.raycast(&hit_ray).is_none());
        assert!(mesh.raycast(&shifted_ray).is_some());
        mesh.rebuild_bvh();
        assert!(mesh.raycast(&hit_ray).is_none());
        assert!(mesh.raycast(&shifted_ray).is_some());

        // Direct mutation of indices/vertices WITHOUT calling rebuild_bvh never panics or uses stale indices.
        mesh.indices.truncate(9);
        let _ = mesh.raycast(&shifted_ray);
        mesh.vertices.truncate(2);
        assert!(mesh.raycast(&shifted_ray).is_none());
    }

    #[test]
    fn level_aabbs_and_query_aabb_prune_accurately() {
        let mesh = TorusGeometry::new(1.5, 0.4, 24, 48).to_mesh_data();
        let bvh = Bvh::from_mesh(&mesh);

        let root_level = bvh.level_aabbs(0);
        assert_eq!(root_level.len(), 1);
        assert_eq!(root_level[0].0, 0);
        assert_eq!(Some(root_level[0].1), bvh.root_aabb());

        let all_levels = bvh.level_aabbs(u32::MAX);
        assert_eq!(all_levels.len(), bvh.stats().node_count);

        // Query a small box around (+1.5, 0, 0): must include every overlapping triangle and prune > 85% of the mesh.
        let query = Aabb::from_center_half(Vec3::new(1.5, 0.0, 0.0), Vec3::splat(0.3));
        let mut candidates = Vec::new();
        bvh.query_aabb(&query, &mut candidates);
        assert!(!candidates.is_empty());
        assert!(candidates.len() < mesh.triangle_count() / 6);

        for (face_idx, tri) in mesh.indices.as_chunks::<3>().0.iter().enumerate() {
            let a = Vec3::from(mesh.vertices[tri[0] as usize].pos);
            let b = Vec3::from(mesh.vertices[tri[1] as usize].pos);
            let c = Vec3::from(mesh.vertices[tri[2] as usize].pos);
            let lo = a.min(b).min(c);
            let hi = a.max(b).max(c);
            let overlaps = hi.x >= query.min.x
                && lo.x <= query.max.x
                && hi.y >= query.min.y
                && lo.y <= query.max.y
                && hi.z >= query.min.z
                && lo.z <= query.max.z;
            if overlaps {
                assert!(
                    candidates.contains(&(face_idx as u32)),
                    "BVH query_aabb missed overlapping face {face_idx}"
                );
            }
        }
    }
}
