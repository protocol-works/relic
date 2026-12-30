//! Core [`NavMesh`] types, polygon graph descriptors, `O(log N)` BVH nearest-point lookup, and
//! straight-line surface raycasting.

use std::f32::consts::FRAC_PI_2;

use glam::{Vec2, Vec3};
use relic_core::{Aabb, MeshData};

use super::bake::NavMeshBuilder;
use super::path::{NavGraph, NavPath};
use crate::bvh::TriMeshBvh;
use crate::collide::closest_point_on_triangle;

const BVH_STACK_CAP: usize = 64;

/// Identifier of a walkable navigation triangle/polygon inside a [`NavMesh`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct NavPolyId(pub u32);

impl NavPolyId {
    /// Creates a polygon identifier from a zero-based raw index.
    #[inline]
    pub const fn new(raw: u32) -> Self {
        Self(raw)
    }

    /// Raw zero-based polygon index.
    #[inline]
    pub const fn raw(self) -> u32 {
        self.0
    }

    /// Zero-based polygon index converted to `usize`.
    #[inline]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

/// Identifier of an [`OffMeshLink`] registered in a [`NavMesh`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct OffMeshLinkId(pub u32);

impl OffMeshLinkId {
    /// Creates an off-mesh link identifier from a zero-based raw index.
    #[inline]
    pub const fn new(raw: u32) -> Self {
        Self(raw)
    }

    /// Raw zero-based link index.
    #[inline]
    pub const fn raw(self) -> u32 {
        self.0
    }

    /// Zero-based link index converted to `usize`.
    #[inline]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

/// Explicit off-mesh traversal link connecting two [`NavMesh`] locations (e.g. jump pad,
/// drop-down ledge, ladder, or teleporter) that do not share a geometric triangle edge.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OffMeshLink {
    /// World-space entry point of the link.
    pub start: Vec3,
    /// World-space exit point of the link.
    pub end: Vec3,
    /// Whether traversal is permitted from `end` back to `start` as well as `start` to `end`
    /// (default `true`; set `false` for one-way drops or jump pads).
    pub bidirectional: bool,
    /// Traversal cost multiplier applied to `start.distance(end)` when `cost_override` is `None`
    /// (default `1.0`).
    pub cost_multiplier: f32,
    /// Optional explicit traversal cost in meters overriding `distance * cost_multiplier`
    /// (e.g. `Some(0.5)` for an instant long-range teleporter).
    pub cost_override: Option<f32>,
    /// Maximum 3D distance in meters within which `start` and `end` snap onto walkable polygons
    /// during [`NavMeshBuilder::build`] (default `2.0`).
    pub snap_radius: f32,
    /// Application-defined tag identifying link semantics (e.g. ladder vs jump vs teleporter).
    pub user_tag: u32,
}

impl OffMeshLink {
    /// Creates a bidirectional off-mesh link between `start` and `end`.
    #[inline]
    pub const fn new(start: Vec3, end: Vec3) -> Self {
        Self {
            start,
            end,
            bidirectional: true,
            cost_multiplier: 1.0,
            cost_override: None,
            snap_radius: 2.0,
            user_tag: 0,
        }
    }

    /// Creates a one-way off-mesh link from `start` to `end`.
    #[inline]
    pub const fn one_way(start: Vec3, end: Vec3) -> Self {
        Self::new(start, end).with_bidirectional(false)
    }

    /// Sets whether the link can be traversed in both directions.
    #[inline]
    #[must_use]
    pub const fn with_bidirectional(mut self, bidirectional: bool) -> Self {
        self.bidirectional = bidirectional;
        self
    }

    /// Sets the Euclidean distance cost multiplier (`>= 0.0`).
    #[inline]
    #[must_use]
    pub fn with_cost_multiplier(mut self, multiplier: f32) -> Self {
        if multiplier.is_finite() {
            self.cost_multiplier = multiplier.max(0.0);
        }
        self
    }

    /// Overrides the traversal cost with an explicit non-negative cost in meters.
    #[inline]
    #[must_use]
    pub fn with_cost_override(mut self, cost: f32) -> Self {
        if cost.is_finite() {
            self.cost_override = Some(cost.max(0.0));
        }
        self
    }

    /// Sets the maximum 3D snap radius to attach endpoints onto walkable polygons.
    #[inline]
    #[must_use]
    pub fn with_snap_radius(mut self, radius: f32) -> Self {
        if radius.is_finite() {
            self.snap_radius = radius.max(1e-4);
        }
        self
    }

    /// Attaches a user-defined tag value to this link.
    #[inline]
    #[must_use]
    pub const fn with_user_tag(mut self, user_tag: u32) -> Self {
        self.user_tag = user_tag;
        self
    }

    /// Effective non-negative traversal cost of this link between snapped endpoints `a` and `b`.
    #[inline]
    pub fn effective_cost_between(&self, a: Vec3, b: Vec3) -> f32 {
        match self.cost_override {
            Some(c) if c.is_finite() => c.max(0.0),
            _ => a.distance(b) * self.cost_multiplier.max(0.0),
        }
    }
}

/// Baking configuration for [`NavMeshBuilder`] and [`NavMesh`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NavMeshConfig {
    /// Maximum walkable surface slope angle from horizontal (`+Y`) in radians (default `45°`).
    pub max_slope_rad: f32,
    /// Spatial welding distance in meters used to merge coincident vertices and resolve
    /// collinear T-junctions across adjacent meshes (default `1e-3`).
    pub vertex_weld_epsilon: f32,
    /// Minimum triangle area in m² required for inclusion (default `1e-6`).
    pub min_triangle_area: f32,
    /// Whether downward-facing triangles within `max_slope_rad` of `-Y` should also be accepted
    /// and flipped to upward counter-clockwise winding (default `false`).
    pub double_sided: bool,
    /// Default boundary-corner clearance radius in meters applied during [`NavMesh::find_path`]
    /// (default `0.0` for exact corner-hugging string-pulling).
    pub agent_radius: f32,
}

impl Default for NavMeshConfig {
    fn default() -> Self {
        Self {
            max_slope_rad: 45.0_f32.to_radians(),
            vertex_weld_epsilon: 1e-3,
            min_triangle_area: 1e-6,
            double_sided: false,
            agent_radius: 0.0,
        }
    }
}

impl NavMeshConfig {
    /// Creates a configuration with default `45°` maximum walkable slope.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the maximum walkable slope angle from horizontal in radians (`0..=π/2`).
    #[inline]
    #[must_use]
    pub fn with_max_slope_rad(mut self, max_slope_rad: f32) -> Self {
        if max_slope_rad.is_finite() {
            self.max_slope_rad = max_slope_rad.clamp(0.0, FRAC_PI_2);
        }
        self
    }

    /// Sets the spatial vertex welding tolerance in meters.
    #[inline]
    #[must_use]
    pub fn with_vertex_weld_epsilon(mut self, eps: f32) -> Self {
        if eps.is_finite() {
            self.vertex_weld_epsilon = eps.max(1e-6);
        }
        self
    }

    /// Sets the minimum walkable triangle area in m².
    #[inline]
    #[must_use]
    pub fn with_min_triangle_area(mut self, min_area: f32) -> Self {
        if min_area.is_finite() {
            self.min_triangle_area = min_area.max(1e-9);
        }
        self
    }

    /// Enables or disables accepting downward-facing triangles by flipping their winding upward.
    #[inline]
    #[must_use]
    pub const fn with_double_sided(mut self, double_sided: bool) -> Self {
        self.double_sided = double_sided;
        self
    }

    /// Sets the default boundary-vertex clearance radius in meters used by [`NavMesh::find_path`].
    #[inline]
    #[must_use]
    pub fn with_agent_radius(mut self, radius: f32) -> Self {
        if radius.is_finite() {
            self.agent_radius = radius.max(0.0);
        }
        self
    }

    /// Cosine of [`Self::max_slope_rad`] (`normal.y >= max_slope_cos` for upward walkable faces).
    #[inline]
    pub fn max_slope_cos(&self) -> f32 {
        self.max_slope_rad.clamp(0.0, FRAC_PI_2).cos()
    }
}

/// Walkable counter-clockwise triangle polygon in a [`NavMesh`].
///
/// Vertices `vertices = [v0, v1, v2]` wind counter-clockwise when viewed from `+Y`
/// (`((p1 - p0) × (p2 - p0)).y > 0`). Edge `k` runs from `vertices[k]` to `vertices[(k + 1) % 3]`
/// and connects to `neighbors[k]` when shared with an adjacent walkable polygon.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NavPoly {
    /// Welded vertex indices `[v0, v1, v2]` into [`NavMesh::vertices`].
    pub vertices: [u32; 3],
    /// Adjacent walkable polygon across each directed edge `(v0->v1)`, `(v1->v2)`, `(v2->v0)`.
    pub neighbors: [Option<NavPolyId>; 3],
    /// 3D geometric centroid of the polygon.
    pub centroid: Vec3,
    /// Upward unit surface normal (`normal.y > 0`).
    pub normal: Vec3,
    /// 3D surface area in m².
    pub area: f32,
}

/// Nearest-point query hit returned by [`NavMesh::nearest_point`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NavNearestPoint {
    /// Walkable polygon containing `point`.
    pub poly: NavPolyId,
    /// Closest 3D world-space point on `poly` to the query position.
    pub point: Vec3,
    /// Euclidean 3D distance from the query position to `point` in meters.
    pub distance: f32,
}

/// Boundary obstruction hit returned by [`NavMesh::raycast_navmesh`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NavRayHit {
    /// Last walkable polygon traversed before striking the boundary edge.
    pub poly: NavPolyId,
    /// Local edge index (`0..3`) on `poly` that blocked the ray.
    pub edge_index: u8,
    /// Normalized segment parameter in `0.0..=1.0` along `start -> end` at impact.
    pub t: f32,
    /// Travel distance `start.distance(end) * t` at impact in meters.
    pub distance: f32,
    /// Exact 3D intersection point on the hit boundary edge.
    pub point: Vec3,
    /// Horizontal inward unit normal of the boundary edge facing back into the walkable mesh.
    pub normal: Vec3,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ResolvedOffMeshLink {
    pub(crate) id: OffMeshLinkId,
    pub(crate) start_poly: NavPolyId,
    pub(crate) start_pos: Vec3,
    pub(crate) end_poly: NavPolyId,
    pub(crate) end_pos: Vec3,
    pub(crate) bidirectional: bool,
    pub(crate) cost: f32,
}

/// Immutable walkable 3D navigation mesh backed by a [`TriMeshBvh`] spatial hierarchy and an
/// indexed portal + [`OffMeshLink`] graph.
#[derive(Clone, Debug, PartialEq)]
pub struct NavMesh {
    pub(crate) config: NavMeshConfig,
    pub(crate) vertices: Vec<Vec3>,
    pub(crate) is_boundary_vertex: Vec<bool>,
    pub(crate) polygons: Vec<NavPoly>,
    pub(crate) links: Vec<OffMeshLink>,
    pub(crate) resolved_links: Vec<ResolvedOffMeshLink>,
    pub(crate) bvh: TriMeshBvh,
    pub(crate) graph: NavGraph,
}

impl Default for NavMesh {
    fn default() -> Self {
        NavMeshBuilder::new().build()
    }
}

impl NavMesh {
    /// Starts a new [`NavMeshBuilder`] with default configuration.
    #[inline]
    pub fn builder() -> NavMeshBuilder {
        NavMeshBuilder::new()
    }

    /// Bakes a [`NavMesh`] directly from a world-space triangle soup and `config`.
    #[inline]
    pub fn from_triangles(tris: &[[Vec3; 3]], config: NavMeshConfig) -> Self {
        NavMeshBuilder::with_config(config)
            .with_triangles(tris)
            .build()
    }

    /// Bakes a [`NavMesh`] directly from a [`MeshData`] asset and `config`.
    #[inline]
    pub fn from_mesh(mesh: &MeshData, config: NavMeshConfig) -> Self {
        NavMeshBuilder::with_config(config).with_mesh(mesh).build()
    }

    /// Returns the configuration used to bake this navigation mesh.
    #[inline]
    pub const fn config(&self) -> &NavMeshConfig {
        &self.config
    }

    /// Whether the navigation mesh contains zero walkable polygons.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.polygons.is_empty()
    }

    /// Number of walkable polygons in the navigation mesh.
    #[inline]
    pub fn poly_count(&self) -> usize {
        self.polygons.len()
    }

    /// Number of welded vertices in the navigation mesh.
    #[inline]
    pub fn vertex_count(&self) -> usize {
        self.vertices.len()
    }

    /// Welded world-space vertex positions referenced by [`NavPoly::vertices`].
    #[inline]
    pub fn vertices(&self) -> &[Vec3] {
        &self.vertices
    }

    /// All walkable polygons in deterministic index order.
    #[inline]
    pub fn polygons(&self) -> &[NavPoly] {
        &self.polygons
    }

    /// Looks up a single walkable polygon by [`NavPolyId`].
    #[inline]
    pub fn poly(&self, id: NavPolyId) -> Option<&NavPoly> {
        self.polygons.get(id.index())
    }

    /// Returns the 3 world-space vertex coordinates `[p0, p1, p2]` of polygon `id`.
    #[inline]
    pub fn poly_vertices(&self, id: NavPolyId) -> Option<[Vec3; 3]> {
        let poly = self.polygons.get(id.index())?;
        Some([
            *self.vertices.get(poly.vertices[0] as usize)?,
            *self.vertices.get(poly.vertices[1] as usize)?,
            *self.vertices.get(poly.vertices[2] as usize)?,
        ])
    }

    /// All [`OffMeshLink`] descriptors supplied to the builder.
    #[inline]
    pub fn off_mesh_links(&self) -> &[OffMeshLink] {
        &self.links
    }

    /// Number of [`OffMeshLink`]s that snapped successfully onto walkable polygons.
    #[inline]
    pub fn active_off_mesh_link_count(&self) -> usize {
        self.resolved_links.len()
    }

    /// Underlying 12-bin SAH [`TriMeshBvh`] accelerating spatial queries over walkable polygons.
    #[inline]
    pub const fn bvh(&self) -> &TriMeshBvh {
        &self.bvh
    }

    /// Collects all unshared outer/wall boundary segments `[a, b]` across walkable polygons.
    pub fn boundary_segments(&self) -> Vec<[Vec3; 2]> {
        let mut out = Vec::new();
        for poly in &self.polygons {
            for edge in 0..3 {
                if poly.neighbors[edge].is_none() {
                    let ia = poly.vertices[edge] as usize;
                    let ib = poly.vertices[(edge + 1) % 3] as usize;
                    if let (Some(&a), Some(&b)) = (self.vertices.get(ia), self.vertices.get(ib)) {
                        out.push([a, b]);
                    }
                }
            }
        }
        out
    }

    /// Finds the closest 3D point and containing [`NavPolyId`] on the walkable surface to `pos`
    /// in `O(log N)` using branch-and-bound [`TriMeshBvh`] traversal.
    #[inline]
    pub fn nearest_point(&self, pos: Vec3) -> Option<NavNearestPoint> {
        nearest_point_on_bvh(&self.bvh, pos)
    }

    /// Computes a smooth, string-pulled 3D [`NavPath`] from `start` to `goal` using deterministic
    /// A* over the portal/off-mesh graph followed by Simple Stupid Funnel Algorithm (SSFA)
    /// string-pulling with [`NavMeshConfig::agent_radius`].
    #[inline]
    pub fn find_path(&self, start: Vec3, goal: Vec3) -> Option<NavPath> {
        self.find_path_with_radius(start, goal, self.config.agent_radius)
    }

    /// Computes a smooth, string-pulled 3D [`NavPath`] from `start` to `goal`, offsetting wall /
    /// boundary portal corners inward by `agent_radius` meters.
    pub fn find_path_with_radius(
        &self,
        start: Vec3,
        goal: Vec3,
        agent_radius: f32,
    ) -> Option<NavPath> {
        super::path::find_nav_path(self, start, goal, agent_radius)
    }

    /// Returns `true` when `start` and `end` lie on connected walkable surface polygons with an
    /// unobstructed straight horizontal path between them.
    #[inline]
    pub fn has_line_of_sight(&self, start: Vec3, end: Vec3) -> bool {
        !self.is_empty()
            && start.is_finite()
            && end.is_finite()
            && self.raycast_navmesh(start, end).is_none()
    }

    /// Marches the straight horizontal segment `start -> end` across connected walkable polygons,
    /// returning `Some(NavRayHit)` if an unwalkable boundary / cliff / wall edge is struck before
    /// reaching `end`, or `None` if `end` is reached unobstructed.
    pub fn raycast_navmesh(&self, start: Vec3, end: Vec3) -> Option<NavRayHit> {
        if self.polygons.is_empty() || !(start.is_finite() && end.is_finite()) {
            return None;
        }
        let start_snap = self.nearest_point(start)?;
        let total_dist = start.distance(end);
        let start_xz = Vec2::new(start.x, start.z);
        let snap_xz = Vec2::new(start_snap.point.x, start_snap.point.z);

        // If `start` is horizontally outside the walkable surface, report an immediate t = 0 hit
        // at the nearest boundary edge.
        if start_xz.distance_squared(snap_xz) > 1e-3 {
            let (edge_idx, normal) = self.closest_boundary_edge(start_snap.poly, start_xz);
            return Some(NavRayHit {
                poly: start_snap.poly,
                edge_index: edge_idx,
                t: 0.0,
                distance: 0.0,
                point: start_snap.point,
                normal,
            });
        }

        let dir_xz = Vec2::new(end.x - start_xz.x, end.z - start_xz.y);
        if dir_xz.length_squared() <= 1e-12 {
            return None;
        }

        let mut curr_poly = start_snap.poly;
        let mut prev_poly: Option<NavPolyId> = None;
        let mut t_cur = 0.0_f32;
        let max_steps = self.polygons.len().saturating_add(4);

        for _ in 0..max_steps {
            let poly = self.polygons.get(curr_poly.index())?;
            let verts = self.poly_vertices(curr_poly)?;

            // Outward horizontal normal of CCW directed edge `a -> b` is `(-(b.z - a.z), b.x - a.x)`.
            let mut best_t = f32::INFINITY;
            let mut best_edge = 0_usize;
            let mut found_exit = false;

            for edge in 0..3 {
                if prev_poly.is_some() && poly.neighbors[edge] == prev_poly {
                    continue;
                }
                let a = verts[edge];
                let b = verts[(edge + 1) % 3];
                let n_out = Vec2::new(-(b.z - a.z), b.x - a.x);
                let d_dir = dir_xz.dot(n_out);
                if d_dir <= 1e-12 {
                    continue;
                }
                let dist_start = (start_xz - Vec2::new(a.x, a.z)).dot(n_out);
                let t_edge = (-dist_start / d_dir).max(0.0);

                // On vertex ties (`|t_edge - best_t| <= 1e-5`), prefer an edge that transitions
                // into a walkable neighbor so rays crossing shared grid vertices never false-hit.
                let is_better = if !found_exit {
                    true
                } else if (t_edge - best_t).abs() <= 1e-5 {
                    poly.neighbors[edge].is_some() && poly.neighbors[best_edge].is_none()
                } else {
                    t_edge < best_t
                };

                if is_better {
                    best_t = t_edge;
                    best_edge = edge;
                    found_exit = true;
                }
            }

            if !found_exit || best_t >= 1.0 - 1e-6 {
                return None;
            }

            t_cur = best_t.max(t_cur).clamp(0.0, 1.0);
            if let Some(next_poly) = poly.neighbors[best_edge] {
                prev_poly = Some(curr_poly);
                curr_poly = next_poly;
            } else {
                let a = verts[best_edge];
                let b = verts[(best_edge + 1) % 3];
                let hit_xz = start_xz + dir_xz * t_cur;
                let ab_xz = Vec2::new(b.x - a.x, b.z - a.z);
                let ab_len_sq = ab_xz.length_squared();
                let u = if ab_len_sq > 1e-12 {
                    ((hit_xz - Vec2::new(a.x, a.z)).dot(ab_xz) / ab_len_sq).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let point = a.lerp(b, u);
                let inward = Vec3::new(b.z - a.z, 0.0, -(b.x - a.x)).normalize_or(Vec3::Z);
                return Some(NavRayHit {
                    poly: curr_poly,
                    edge_index: best_edge as u8,
                    t: t_cur,
                    distance: total_dist * t_cur,
                    point,
                    normal: inward,
                });
            }
        }

        None
    }

    fn closest_boundary_edge(&self, poly_id: NavPolyId, query_xz: Vec2) -> (u8, Vec3) {
        let (Some(poly), Some(verts)) = (self.poly(poly_id), self.poly_vertices(poly_id)) else {
            return (0, Vec3::Z);
        };
        let mut best_edge = 0_u8;
        let mut best_d2 = f32::INFINITY;
        let mut best_normal = Vec3::Z;
        for edge in 0..3 {
            if poly.neighbors[edge].is_some() {
                continue;
            }
            let a = verts[edge];
            let b = verts[(edge + 1) % 3];
            let a2 = Vec2::new(a.x, a.z);
            let ab = Vec2::new(b.x - a.x, b.z - a.z);
            let u = if ab.length_squared() > 1e-12 {
                ((query_xz - a2).dot(ab) / ab.length_squared()).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let d2 = query_xz.distance_squared(a2 + ab * u);
            if d2 < best_d2 {
                best_d2 = d2;
                best_edge = edge as u8;
                best_normal = Vec3::new(b.z - a.z, 0.0, -(b.x - a.x)).normalize_or(Vec3::Z);
            }
        }
        (best_edge, best_normal)
    }
}

#[inline]
fn point_aabb_dist_sq(p: Vec3, aabb: &Aabb) -> f32 {
    p.distance_squared(p.clamp(aabb.min, aabb.max))
}

pub(crate) fn nearest_point_on_bvh(bvh: &TriMeshBvh, pos: Vec3) -> Option<NavNearestPoint> {
    if bvh.is_empty() || !pos.is_finite() {
        return None;
    }
    let nodes = bvh.nodes();
    let tris = bvh.triangles();
    let root = nodes.first()?;

    let mut stack = [(0_u32, 0.0_f32); BVH_STACK_CAP];
    stack[0] = (0, point_aabb_dist_sq(pos, &root.aabb));
    let mut sp = 1_usize;

    let mut best_dist_sq = f32::INFINITY;
    let mut best_hit: Option<(u32, Vec3)> = None;

    while sp > 0 {
        sp -= 1;
        let (node_idx, node_d2) = stack[sp];
        if node_d2 > best_dist_sq {
            continue;
        }
        let Some(node) = nodes.get(node_idx as usize) else {
            continue;
        };
        if node.tri_count > 0 {
            let start = node.right_or_first as usize;
            let end = start.saturating_add(node.tri_count as usize);
            let Some(leaf) = tris.get(start..end) else {
                continue;
            };
            for tri in leaf {
                let pt = closest_point_on_triangle(pos, tri.a, tri.b, tri.c);
                let d2 = pos.distance_squared(pt);
                let wins = match best_hit {
                    None => true,
                    Some((best_poly, _)) => {
                        d2 < best_dist_sq
                            || ((d2 - best_dist_sq).abs() <= 1e-12 && tri.face_index < best_poly)
                    }
                };
                if wins {
                    best_dist_sq = d2;
                    best_hit = Some((tri.face_index, pt));
                }
            }
        } else {
            let left_idx = node_idx + 1;
            let right_idx = node.right_or_first;
            let left_d2 = nodes
                .get(left_idx as usize)
                .map(|n| point_aabb_dist_sq(pos, &n.aabb));
            let right_d2 = nodes
                .get(right_idx as usize)
                .map(|n| point_aabb_dist_sq(pos, &n.aabb));

            match (left_d2, right_d2) {
                (Some(ld), Some(rd)) => {
                    let ((near_i, near_d), (far_i, far_d)) = if ld <= rd {
                        ((left_idx, ld), (right_idx, rd))
                    } else {
                        ((right_idx, rd), (left_idx, ld))
                    };
                    if far_d <= best_dist_sq && sp < stack.len() {
                        stack[sp] = (far_i, far_d);
                        sp += 1;
                    }
                    if near_d <= best_dist_sq && sp < stack.len() {
                        stack[sp] = (near_i, near_d);
                        sp += 1;
                    }
                }
                (Some(ld), None) if ld <= best_dist_sq && sp < stack.len() => {
                    stack[sp] = (left_idx, ld);
                    sp += 1;
                }
                (None, Some(rd)) if rd <= best_dist_sq && sp < stack.len() => {
                    stack[sp] = (right_idx, rd);
                    sp += 1;
                }
                _ => {}
            }
        }
    }

    best_hit.map(|(poly_raw, point)| NavNearestPoint {
        poly: NavPolyId::new(poly_raw),
        point,
        distance: best_dist_sq.max(0.0).sqrt(),
    })
}
