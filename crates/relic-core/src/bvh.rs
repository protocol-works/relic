//! Flat, array-backed 12-bin Surface Area Heuristic (SAH) Bounding Volume Hierarchy ([`Bvh`])
//! for `O(log N)` exact Möller–Trumbore triangle-mesh raycasting.
//!
//! [`MeshData`] builds and caches a [`Bvh`] lazily on demand for meshes with at
//! least 24 triangles, keeping small primitives (`BoxGeometry`, `PlaneGeometry`) allocation-free
//! while accelerating dense procedural and custom meshes by orders of magnitude.

use glam::{Vec2, Vec3};

use crate::camera::Ray;
use crate::geometry::{MeshData, Vertex};
use crate::raycast::{Aabb, TriangleHit, raycast_triangle};

mod wide;

const NUM_SAH_BINS: usize = 12;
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

#[derive(Clone, Copy)]
struct TriBuildInfo {
    face_index: u32,
    a: Vec3,
    e1: Vec3,
    e2: Vec3,
    aabb: Aabb,
    centroid: Vec3,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct LeafTri {
    a: Vec3,
    e1: Vec3,
    e2: Vec3,
    face_index: u32,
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
    if ray.dir.length_squared() < 1e-12 {
        return None;
    }
    RaySlabPrecomp::new(ray)
        .intersect_raw(aabb, max_t, 0.0)
        .map(|t| t.max(0.0))
}

#[derive(Clone, Copy)]
struct RaySlabPrecomp {
    origin_v: Vec3,
    inv_dir_v: Vec3,
    origin: [f32; 3],
    inv_dir: [f32; 3],
    parallel: [bool; 3],
    has_parallel: bool,
}

impl RaySlabPrecomp {
    #[inline]
    fn new(ray: &Ray) -> Self {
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
            origin_v: ray.origin,
            inv_dir_v: Vec3::from_array(inv_dir),
            origin,
            inv_dir,
            parallel,
            has_parallel,
        }
    }

    /// Returns raw unclamped `t_enter` when `t_enter <= t_exit && t_exit >= 0.0 && t_enter < max_t`.
    #[inline]
    fn intersect_raw(&self, aabb: &Aabb, max_t: f32, pad: f32) -> Option<f32> {
        if !self.has_parallel {
            let pad_v = Vec3::splat(pad);
            let t0 = (aabb.min - pad_v - self.origin_v) * self.inv_dir_v;
            let t1 = (aabb.max + pad_v - self.origin_v) * self.inv_dir_v;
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

#[inline]
fn raycast_precomp_edges(
    origin: Vec3,
    dir: Vec3,
    a: Vec3,
    edge1: Vec3,
    edge2: Vec3,
    cull_backfaces: bool,
) -> Option<(f32, f32, f32)> {
    // Every rejection test is evaluated and combined into one branch. Which test a ray fails
    // varies from triangle to triangle, but most triangles in a visited leaf are missed, so the
    // single combined branch predicts well where a chain of early returns would not.
    let pvec = dir.cross(edge2);
    let det = edge1.dot(pvec);
    let facing = if cull_backfaces {
        det > DET_EPS
    } else {
        det.abs() > DET_EPS
    };
    let inv_det = 1.0 / det;
    let tvec = origin - a;
    let raw_u = tvec.dot(pvec) * inv_det;
    let qvec = tvec.cross(edge1);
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

/// The closest triangle found so far for one ray, and how to test a leaf against it. Shared by
/// the binary and the four-wide traversal so both apply the same closest-hit and tie-break rule.
struct LeafTester<'a> {
    bvh: &'a Bvh,
    vertices: &'a [Vertex],
    indices: &'a [u16],
    ray: &'a Ray,
    cull_backfaces: bool,
    flip_winding: bool,
    use_cached_leaf_tris: bool,
    best_t: f32,
    /// `(u, v, face_index)` of the closest hit.
    best_hit: Option<(f32, f32, usize)>,
    triangles_tested: u32,
}

impl LeafTester<'_> {
    /// Tests the `count` leaf triangles starting at `first` in the tree's triangle order.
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
                let (origin, dir) = (self.ray.origin, self.ray.dir);
                let hit = if flipped {
                    raycast_precomp_edges(origin, dir, lt.a, lt.e2, lt.e1, true)
                        .map(|(t, u_ac, v_ab)| (t, v_ab, u_ac))
                } else {
                    raycast_precomp_edges(origin, dir, lt.a, lt.e1, lt.e2, self.cull_backfaces)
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

    /// Keeps a hit that is closer than the best so far, or equally close with a lower face index.
    #[inline]
    fn consider(&mut self, t: f32, u: f32, v: f32, face_index: usize) {
        let wins = match self.best_hit {
            None => true,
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

/// Flat contiguous Bounding Volume Hierarchy built with 12-bin Surface Area Heuristic (SAH)
/// partitioning for allocation-free front-to-back triangle raycasting.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Bvh {
    nodes: Vec<BvhNode>,
    /// Four-wide collapse of `nodes` used by raycasts; empty when the tree is too deep for it.
    wide: wide::WideTree,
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
    /// Builds a 12-bin SAH [`Bvh`] over indexed counter-clockwise triangles `(vertices, indices)`.
    pub fn build(vertices: &[Vertex], indices: &[u16]) -> Self {
        let source_triangle_count = indices.len() / 3;
        let source_vertex_count = vertices.len();
        let vertex_stamp = sample_vertex_stamp(vertices);
        let index_stamp = sample_index_stamp(indices);
        if vertices.is_empty() || source_triangle_count == 0 {
            return Self {
                nodes: Vec::new(),
                wide: wide::WideTree::default(),
                tri_order: Vec::new(),
                leaf_tris: Vec::new(),
                source_triangle_count,
                source_vertex_count,
                vertex_stamp,
                index_stamp,
                leaf_count: 0,
                max_depth: 0,
            };
        }

        let mut build_tris = Vec::with_capacity(source_triangle_count);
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
            build_tris.push(TriBuildInfo {
                face_index: face_idx as u32,
                a,
                e1: b - a,
                e2: c - a,
                aabb: Aabb { min: lo, max: hi },
                centroid: (a + b + c) * (1.0 / 3.0),
            });
        }

        if build_tris.is_empty() {
            return Self {
                nodes: Vec::new(),
                wide: wide::WideTree::default(),
                tri_order: Vec::new(),
                leaf_tris: Vec::new(),
                source_triangle_count,
                source_vertex_count,
                vertex_stamp,
                index_stamp,
                leaf_count: 0,
                max_depth: 0,
            };
        }

        let mut bvh = Self {
            nodes: Vec::with_capacity(build_tris.len() * 2),
            wide: wide::WideTree::default(),
            tri_order: Vec::with_capacity(build_tris.len()),
            leaf_tris: Vec::with_capacity(build_tris.len()),
            source_triangle_count,
            source_vertex_count,
            vertex_stamp,
            index_stamp,
            leaf_count: 0,
            max_depth: 0,
        };
        bvh.build_recursive(&mut build_tris, 1);
        if bvh.max_depth <= wide::MAX_COLLAPSE_DEPTH {
            bvh.wide = wide::collapse(&bvh.nodes, &bvh.leaf_tris);
        }
        bvh
    }

    /// Builds a 12-bin SAH [`Bvh`] from a [`MeshData`].
    pub fn from_mesh(mesh: &MeshData) -> Self {
        Self::build(&mesh.vertices, &mesh.indices)
    }

    /// Returns `true` when the hierarchy contains zero triangles.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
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
        self.nodes.first().map(|n| n.aabb)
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
                let left_idx = node_idx + 1;
                let right_idx = node.right_or_first;
                stack.push((right_idx, depth + 1));
                stack.push((left_idx, depth + 1));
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
                let left_idx = node_idx + 1;
                let right_idx = node.right_or_first;
                stack.push(right_idx);
                stack.push(left_idx);
            }
        }
    }

    /// Exact Möller–Trumbore raycast accelerated by front-to-back BVH traversal.
    #[inline]
    pub fn raycast(
        &self,
        vertices: &[Vertex],
        indices: &[u16],
        ray: &Ray,
        double_sided: bool,
    ) -> Option<TriangleHit> {
        self.raycast_inner(vertices, indices, ray, double_sided, false)
            .0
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
        self.raycast_inner(vertices, indices, ray, double_sided, false)
    }

    pub(crate) fn raycast_inner(
        &self,
        vertices: &[Vertex],
        indices: &[u16],
        ray: &Ray,
        double_sided: bool,
        flip_winding: bool,
    ) -> (Option<TriangleHit>, BvhTraverseStats) {
        let mut stats = BvhTraverseStats::default();
        if self.nodes.is_empty() || ray.dir.length_squared() < 1e-12 {
            return (None, stats);
        }

        let pre = RaySlabPrecomp::new(ray);
        let Some(root) = self.nodes.first() else {
            return (None, stats);
        };
        stats.nodes_visited += 1;
        let Some(root_t) = pre.intersect_raw(&root.aabb, f32::INFINITY, SLAB_PAD_EPS) else {
            return (None, stats);
        };

        let mut tester = LeafTester {
            bvh: self,
            vertices,
            indices,
            ray,
            cull_backfaces: !double_sided,
            flip_winding,
            use_cached_leaf_tris: self.matches_source(vertices, indices),
            best_t: f32::INFINITY,
            best_hit: None,
            triangles_tested: 0,
        };

        // The wide tree carries its own copy of the triangles, so it only stands in for the
        // source mesh while that mesh is unchanged.
        if !pre.has_parallel && !self.wide.is_empty() && tester.use_cached_leaf_tris {
            wide::traverse(
                &self.wide,
                pre.origin_v,
                pre.inv_dir_v,
                root_t,
                &mut tester,
                &mut stats,
            );
        } else {
            self.traverse_binary(&pre, root_t, &mut tester, &mut stats);
        }
        stats.triangles_tested = tester.triangles_tested;
        let best_t = tester.best_t;
        let best_hit = tester.best_hit;

        let Some((u, v, face_index)) = best_hit else {
            return (None, stats);
        };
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
        let distance = best_t;
        let w = (1.0 - u - v).max(0.0);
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

    /// Nearest-first traversal of the binary tree; handles every ray, including ones parallel
    /// to an axis.
    fn traverse_binary(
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

    fn build_recursive(&mut self, tris: &mut [TriBuildInfo], depth: u32) -> u32 {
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

        let mid = self
            .partition_sah_12(tris, centroid_min, centroid_max)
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
                a: t.a,
                e1: t.e1,
                e2: t.e2,
                face_index: t.face_index,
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

    fn partition_sah_12(
        &self,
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

#[cfg(test)]
mod tests {
    use glam::Vec3;

    use super::*;
    use crate::geometry::TorusGeometry;
    use crate::math::hash;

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
                //Rays originating inside the torus tube (testing backface culling vs double_sided!).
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

                if bvh_hit.is_some() {
                    hit_count += 1;
                } else {
                    miss_count += 1;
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
            // Offset a symmetric counterweight wouldn't keep centroid=0 on Z, so keep z=0 on all!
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
