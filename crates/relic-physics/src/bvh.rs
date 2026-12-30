//! Flat, array-backed 12-bin Surface Area Heuristic (SAH) Bounding Volume Hierarchy
//! ([`TriMeshBvh`]) accelerating `O(log N)` [`Aabb`] overlap, raycast, and sphere-sweep queries
//! against [`relic_core::MeshData`] triangle meshes.

use glam::{Vec3, Vec3A};
use relic_core::{Aabb, MeshData, Ray, raycast_triangle};

const NUM_SAH_BINS: usize = 12;
const MAX_LEAF_TRIS: usize = 4;
const MAX_TREE_DEPTH: u32 = 48;
const TRAVERSAL_STACK_CAP: usize = 64;
const SLAB_PAD_EPS: f32 = 2e-6;

/// Flat pre-order BVH node stored inside [`TriMeshBvh`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TriBvhNode {
    /// Tight bounding box enclosing all triangles in this subtree.
    pub aabb: Aabb,
    /// Internal node (`tri_count == 0`): right-child index in [`TriMeshBvh::nodes`]
    /// (left child is `node_idx + 1`).
    /// Leaf node (`tri_count > 0`): starting index in [`TriMeshBvh::triangles`].
    pub right_or_first: u32,
    /// Number of contiguous triangles in [`TriMeshBvh::triangles`] (`0` for internal nodes).
    pub tri_count: u32,
}

/// Pre-extracted local-space triangle stored in leaf order inside [`TriMeshBvh`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CachedTriangle {
    /// Original zero-based face index in [`MeshData::indices`].
    pub face_index: u32,
    /// First triangle vertex in unscaled mesh local space.
    pub a: Vec3,
    /// Second triangle vertex in unscaled mesh local space.
    pub b: Vec3,
    /// Third triangle vertex in unscaled mesh local space.
    pub c: Vec3,
}

/// Precomputed 16-byte-aligned local-space triangle bounds and unnormalized plane normal stored
/// alongside [`CachedTriangle`] inside [`TriMeshBvh`] for branchless SIMD narrowphase culling.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct TriPrecomp {
    pub(crate) min: Vec3A,
    pub(crate) max: Vec3A,
    pub(crate) cross: Vec3,
    pub(crate) cross_len_sq: f32,
}

#[derive(Clone, Copy)]
struct BuildTri {
    tri: CachedTriangle,
    aabb: Aabb,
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
        for (axis, &p_axis) in self.pad.iter().enumerate() {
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

/// Deterministic 12-bin SAH bounding volume hierarchy over [`MeshData`] supporting `O(log N)`
/// [`Aabb`]-overlap triangle enumeration, raycasting, and padded ray-slab traversal.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TriMeshBvh {
    nodes: Vec<TriBvhNode>,
    tris: Vec<CachedTriangle>,
    tri_meta: Vec<TriPrecomp>,
}

impl TriMeshBvh {
    /// Builds a 12-bin SAH hierarchy over all valid finite triangles of `mesh`.
    pub fn from_mesh(mesh: &MeshData) -> Self {
        let tri_cap = mesh.indices.len() / 3;
        if mesh.vertices.is_empty() || tri_cap == 0 {
            return Self::default();
        }
        let mut tris = Vec::with_capacity(tri_cap);
        for (face_idx, idx_tri) in mesh.indices.as_chunks::<3>().0.iter().enumerate() {
            let (Some(va), Some(vb), Some(vc)) = (
                mesh.vertices.get(idx_tri[0] as usize),
                mesh.vertices.get(idx_tri[1] as usize),
                mesh.vertices.get(idx_tri[2] as usize),
            ) else {
                continue;
            };
            let a = Vec3::from(va.pos);
            let b = Vec3::from(vb.pos);
            let c = Vec3::from(vc.pos);
            if !(a.is_finite() && b.is_finite() && c.is_finite()) {
                continue;
            }
            tris.push(CachedTriangle {
                face_index: face_idx as u32,
                a,
                b,
                c,
            });
        }
        Self::from_triangles(tris)
    }

    /// Builds a 12-bin SAH hierarchy directly from pre-extracted (local- or world-space)
    /// [`CachedTriangle`] records, skipping any triangle with non-finite vertex coordinates.
    pub fn from_triangles(tris: Vec<CachedTriangle>) -> Self {
        if tris.is_empty() {
            return Self::default();
        }
        let mut build_tris = Vec::with_capacity(tris.len());
        for tri in tris {
            if !(tri.a.is_finite() && tri.b.is_finite() && tri.c.is_finite()) {
                continue;
            }
            build_tris.push(BuildTri {
                tri,
                aabb: Aabb {
                    min: tri.a.min(tri.b).min(tri.c),
                    max: tri.a.max(tri.b).max(tri.c),
                },
                centroid: (tri.a + tri.b + tri.c) * (1.0 / 3.0),
            });
        }
        if build_tris.is_empty() {
            return Self::default();
        }
        let mut bvh = Self {
            nodes: Vec::with_capacity(build_tris.len() * 2),
            tris: Vec::with_capacity(build_tris.len()),
            tri_meta: Vec::with_capacity(build_tris.len()),
        };
        bvh.build_recursive(&mut build_tris, 1);
        bvh
    }

    /// Hydrates a [`TriMeshBvh`] directly from a pre-baked [`relic_core::CookedBvh`] and its
    /// matching [`MeshData`] in a single linear pass, skipping runtime 12-bin SAH construction.
    pub fn from_cooked(
        cooked: &relic_core::CookedBvh,
        mesh: &MeshData,
    ) -> Result<Self, relic_core::BundleError> {
        if cooked.is_empty() {
            return Ok(Self::default());
        }
        let tri_count = mesh.indices.len() / 3;
        let nodes: Vec<TriBvhNode> = cooked
            .nodes()
            .iter()
            .map(|n| TriBvhNode {
                aabb: n.aabb,
                right_or_first: n.right_or_first,
                tri_count: n.tri_count,
            })
            .collect();
        let mut tris = Vec::with_capacity(cooked.face_order().len());
        let mut tri_meta = Vec::with_capacity(cooked.face_order().len());
        for &face_index in cooked.face_order() {
            let fi = face_index as usize;
            if fi >= tri_count {
                return Err(relic_core::BundleError::CorruptPayload {
                    kind: relic_core::BundleEntryKind::Bvh,
                    detail: format!(
                        "CookedBvh face_index {face_index} out of bounds for {tri_count} mesh triangles"
                    ),
                });
            }
            let base = fi * 3;
            let (Some(va), Some(vb), Some(vc)) = (
                mesh.vertices.get(mesh.indices[base] as usize),
                mesh.vertices.get(mesh.indices[base + 1] as usize),
                mesh.vertices.get(mesh.indices[base + 2] as usize),
            ) else {
                return Err(relic_core::BundleError::CorruptPayload {
                    kind: relic_core::BundleEntryKind::Bvh,
                    detail: "MeshData index out of bounds during TriMeshBvh hydration".into(),
                });
            };
            let a = Vec3::from(va.pos);
            let b = Vec3::from(vb.pos);
            let c = Vec3::from(vc.pos);
            if !(a.is_finite() && b.is_finite() && c.is_finite()) {
                return Err(relic_core::BundleError::CorruptPayload {
                    kind: relic_core::BundleEntryKind::Bvh,
                    detail: "non-finite vertex position during TriMeshBvh hydration".into(),
                });
            }
            let cross = (b - a).cross(c - a);
            tris.push(CachedTriangle {
                face_index,
                a,
                b,
                c,
            });
            tri_meta.push(TriPrecomp {
                min: Vec3A::from(a.min(b).min(c)),
                max: Vec3A::from(a.max(b).max(c)),
                cross,
                cross_len_sq: cross.length_squared(),
            });
        }
        Ok(Self {
            nodes,
            tris,
            tri_meta,
        })
    }

    /// Flat pre-order SAH node array (`nodes[0]` is the root; internal left child is `idx + 1` and
    /// right child is [`TriBvhNode::right_or_first`]).
    #[inline]
    pub fn nodes(&self) -> &[TriBvhNode] {
        &self.nodes
    }

    /// Leaf-ordered [`CachedTriangle`] slice referenced by leaf [`TriBvhNode`] ranges.
    #[inline]
    pub fn triangles(&self) -> &[CachedTriangle] {
        &self.tris
    }

    /// Whether this hierarchy contains zero triangles.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Number of indexed triangles stored in this hierarchy.
    #[inline]
    pub fn triangle_count(&self) -> usize {
        self.tris.len()
    }

    /// Root local-space [`Aabb`] of the mesh, or `None` if empty.
    #[inline]
    pub fn root_aabb(&self) -> Option<Aabb> {
        self.nodes.first().map(|n| n.aabb)
    }

    /// Visits every triangle whose local-space bounding box overlaps `query_aabb` in `O(log N)`
    /// deterministic pre-order traversal.
    pub fn query_aabb(&self, query_aabb: &Aabb, mut visit: impl FnMut(CachedTriangle)) {
        self.query_aabb_with_meta(query_aabb, |tri, _| visit(tri));
    }

    /// Visits every overlapping triangle together with its precomputed local bounds and
    /// unnormalized face cross product.
    pub(crate) fn query_aabb_with_meta(
        &self,
        query_aabb: &Aabb,
        mut visit: impl FnMut(CachedTriangle, TriPrecomp),
    ) {
        let Some(root) = self.nodes.first() else {
            return;
        };
        let qmin = Vec3A::from(query_aabb.min);
        let qmax = Vec3A::from(query_aabb.max);
        let overlaps_q = |aabb: &Aabb| -> bool {
            (Vec3A::from(aabb.min).cmple(qmax) & Vec3A::from(aabb.max).cmpge(qmin)).all()
        };
        if !overlaps_q(&root.aabb) {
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
            if node.tri_count > 0 {
                let start = node.right_or_first as usize;
                let end = start.saturating_add(node.tri_count as usize);
                if let (Some(leaf), Some(meta_leaf)) =
                    (self.tris.get(start..end), self.tri_meta.get(start..end))
                {
                    for (&tri, &meta) in leaf.iter().zip(meta_leaf.iter()) {
                        if (meta.min.cmple(qmax) & meta.max.cmpge(qmin)).all() {
                            visit(tri, meta);
                        }
                    }
                }
            } else {
                let left_idx = node_idx + 1;
                let right_idx = node.right_or_first;
                // Push right first so left is popped first (deterministic pre-order).
                if let Some(right) = self.nodes.get(right_idx as usize)
                    && overlaps_q(&right.aabb)
                    && sp < stack.len()
                {
                    stack[sp] = right_idx;
                    sp += 1;
                }
                if let Some(left) = self.nodes.get(left_idx as usize)
                    && overlaps_q(&left.aabb)
                    && sp < stack.len()
                {
                    stack[sp] = left_idx;
                    sp += 1;
                }
            }
        }
    }

    /// Exact double-sided local-space Möller–Trumbore raycast bounded by `max_t`, returning
    /// `(t, face_index, local_point, local_normal)` in `O(log N)`.
    pub fn raycast_local(&self, ray: &Ray, max_t: f32) -> Option<(f32, u32, Vec3, Vec3)> {
        if self.nodes.is_empty() || ray.dir.length_squared() < 1e-12 || max_t < 0.0 {
            return None;
        }
        let mut best_t = max_t;
        let mut best_hit: Option<(u32, Vec3)> = None;

        self.traverse_ray_padded(ray, Vec3::splat(SLAB_PAD_EPS), max_t, |tri, cur_best| {
            let Some((t, _u, _v)) = raycast_triangle(ray, tri.a, tri.b, tri.c, false) else {
                return cur_best;
            };
            if t > cur_best {
                return cur_best;
            }
            let wins = match best_hit {
                None => true,
                Some((best_face, _)) => t < best_t || (t <= best_t && tri.face_index < best_face),
            };
            if wins {
                best_t = t;
                let mut n = (tri.b - tri.a).cross(tri.c - tri.a).normalize_or(Vec3::Y);
                if n.dot(ray.dir) > 0.0 {
                    n = -n;
                }
                best_hit = Some((tri.face_index, n));
            }
            best_t
        });

        best_hit.map(|(face_index, normal)| (best_t, face_index, ray.at(best_t), normal))
    }

    /// Front-to-back ray traversal over node [`Aabb`]s expanded by `local_pad`, invoking
    /// `test_tri(tri, current_max_t) -> updated_max_t` so sphere-casts prune far BVH subtrees in
    /// `O(log N)` as soon as a closer impact is discovered.
    pub(crate) fn traverse_ray_padded(
        &self,
        local_ray: &Ray,
        local_pad: Vec3,
        initial_max_t: f32,
        mut test_tri: impl FnMut(CachedTriangle, f32) -> f32,
    ) {
        let Some(root) = self.nodes.first() else {
            return;
        };
        if local_ray.dir.length_squared() < 1e-12 || initial_max_t < 0.0 {
            return;
        }
        let pad = local_pad.abs() + Vec3::splat(SLAB_PAD_EPS);
        let pre = RaySlabPrecomp::new(local_ray, pad);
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
            if node.tri_count > 0 {
                let start = node.right_or_first as usize;
                let end = start.saturating_add(node.tri_count as usize);
                if let Some(leaf) = self.tris.get(start..end) {
                    for &tri in leaf {
                        best_t = test_tri(tri, best_t);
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

    fn build_recursive(&mut self, tris: &mut [BuildTri], depth: u32) -> u32 {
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
        self.nodes.push(TriBvhNode {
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

    fn make_leaf(&mut self, node_idx: u32, aabb: Aabb, tris: &[BuildTri]) -> u32 {
        let first = self.tris.len() as u32;
        for t in tris {
            let cross = (t.tri.b - t.tri.a).cross(t.tri.c - t.tri.a);
            self.tris.push(t.tri);
            self.tri_meta.push(TriPrecomp {
                min: Vec3A::from(t.aabb.min),
                max: Vec3A::from(t.aabb.max),
                cross,
                cross_len_sq: cross.length_squared(),
            });
        }
        if let Some(slot) = self.nodes.get_mut(node_idx as usize) {
            slot.aabb = aabb;
            slot.right_or_first = first;
            slot.tri_count = tris.len() as u32;
        }
        node_idx
    }
}

fn partition_sah_12(
    tris: &mut [BuildTri],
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

fn partition_median_fallback(tris: &mut [BuildTri], bounds_extent: Vec3) -> usize {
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
            .then_with(|| a.tri.face_index.cmp(&b.tri.face_index))
    });
    tris.len() / 2
}

#[cfg(test)]
mod tests {
    use super::*;
    use relic_core::sphere_mesh;

    #[test]
    fn from_triangles_exposes_valid_preorder_nodes_and_leaf_ranges() {
        let mesh = sphere_mesh(1.25, 12, 24);
        let from_mesh = TriMeshBvh::from_mesh(&mesh);
        assert!(!from_mesh.is_empty());
        assert_eq!(from_mesh.triangles().len(), from_mesh.triangle_count());
        assert!(!from_mesh.nodes().is_empty());

        let extracted: Vec<CachedTriangle> = mesh
            .indices
            .as_chunks::<3>()
            .0
            .iter()
            .enumerate()
            .map(|(i, tri)| CachedTriangle {
                face_index: i as u32,
                a: Vec3::from(mesh.vertices[tri[0] as usize].pos),
                b: Vec3::from(mesh.vertices[tri[1] as usize].pos),
                c: Vec3::from(mesh.vertices[tri[2] as usize].pos),
            })
            .collect();
        let rebuilt = TriMeshBvh::from_triangles(extracted);
        assert_eq!(from_mesh.nodes(), rebuilt.nodes());
        assert_eq!(from_mesh.triangles(), rebuilt.triangles());

        let mut leaf_tri_total = 0_usize;
        for (idx, node) in rebuilt.nodes().iter().enumerate() {
            if node.tri_count > 0 {
                let start = node.right_or_first as usize;
                let end = start + node.tri_count as usize;
                assert!(end <= rebuilt.triangles().len());
                leaf_tri_total += node.tri_count as usize;
            } else {
                assert!(idx + 1 < rebuilt.nodes().len());
                assert!((node.right_or_first as usize) < rebuilt.nodes().len());
                assert!((node.right_or_first as usize) > idx + 1);
            }
        }
        assert_eq!(leaf_tri_total, rebuilt.triangle_count());
    }

    #[test]
    fn from_cooked_hydrates_identical_raycast_and_overlap_queries_without_sah_rebuild() {
        let mesh = sphere_mesh(1.5, 24, 36);
        let fresh = TriMeshBvh::from_mesh(&mesh);
        let cooked = relic_core::CookedBvh::from_mesh(&mesh);
        let hydrated = TriMeshBvh::from_cooked(&cooked, &mesh).expect("valid cooked TriMeshBvh");

        assert_eq!(hydrated.triangle_count(), fresh.triangle_count());
        assert_eq!(hydrated.root_aabb(), fresh.root_aabb());

        let ray = Ray::new(Vec3::new(0.25, 0.35, 4.0), Vec3::NEG_Z);
        let h1 = fresh.raycast_local(&ray, 20.0).expect("fresh hit");
        let h2 = hydrated.raycast_local(&ray, 20.0).expect("hydrated hit");
        assert!((h1.0 - h2.0).abs() < 1e-5);
        assert_eq!(h1.1, h2.1);

        let query = Aabb::new(Vec3::new(-0.4, -0.4, 0.8), Vec3::new(0.4, 0.4, 1.6));
        let mut f_faces = Vec::new();
        let mut h_faces = Vec::new();
        fresh.query_aabb(&query, |t| f_faces.push(t.face_index));
        hydrated.query_aabb(&query, |t| h_faces.push(t.face_index));
        f_faces.sort_unstable();
        h_faces.sort_unstable();
        assert_eq!(f_faces, h_faces);
    }
}
