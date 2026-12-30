//! Deterministic A* graph search over shared [`NavMesh`] portals and [`OffMeshLinkId`]s with
//! Floyd–Warshall shortcut-admissible Euclidean heuristic.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BinaryHeap};

use glam::Vec3;

use super::funnel::append_surface_span;
use super::mesh::{NavMesh, NavPoly, NavPolyId, OffMeshLinkId, ResolvedOffMeshLink};

const START_SENTINEL: u32 = u32::MAX;
const LINK_PORTAL_SENTINEL: u32 = u32::MAX;
const PORTAL_SUBDIV_SPACING: f32 = 3.0;
const MAX_PORTAL_SAMPLES: usize = 7;

/// Classification of a 3D waypoint along a [`NavPath`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum NavWaypointKind {
    /// Walkable surface waypoint (path start, obstacle corner, 3D slope crease, or path goal).
    Surface,
    /// Entry point onto an [`super::OffMeshLink`] (immediately followed by [`Self::OffMeshExit`]).
    OffMeshEntry(OffMeshLinkId),
    /// Landing / exit point of an [`super::OffMeshLink`].
    OffMeshExit(OffMeshLinkId),
}

/// Smooth, corner-hugging 3D waypoint path produced by [`NavMesh::find_path`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct NavPath {
    /// Ordered 3D world-space waypoints from snapped start to snapped goal.
    pub waypoints: Vec<Vec3>,
    /// Per-waypoint classification aligned 1-to-1 with [`Self::waypoints`].
    pub waypoint_kinds: Vec<NavWaypointKind>,
    /// Ordered sequence of walkable [`NavPolyId`]s traversed by the path.
    pub polygons: Vec<NavPolyId>,
    /// Total 3D Euclidean surface + link travel length along [`Self::waypoints`] in meters.
    pub total_length: f32,
}

impl NavPath {
    /// World-space 3D waypoints slice.
    #[inline]
    pub fn waypoints(&self) -> &[Vec3] {
        &self.waypoints
    }

    /// Number of waypoints in the path.
    #[inline]
    pub fn len(&self) -> usize {
        self.waypoints.len()
    }

    /// Whether the path contains zero waypoints.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.waypoints.is_empty()
    }

    /// Total 3D Euclidean length of [`Self::waypoints`] in meters.
    #[inline]
    pub const fn total_length(&self) -> f32 {
        self.total_length
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct GraphNode {
    pos: Vec3,
    portal_id: u32,
    polys: [NavPolyId; 2],
    poly_count: u8,
    link_out: Option<(u32, f32, OffMeshLinkId)>,
}

impl GraphNode {
    #[inline]
    fn touches_poly(&self, poly: NavPolyId) -> bool {
        self.polys[0] == poly || (self.poly_count > 1 && self.polys[1] == poly)
    }

    #[inline]
    fn poly_slice(&self) -> &[NavPolyId] {
        &self.polys[..(self.poly_count as usize)]
    }
}

/// Precomputed static portal-sample + off-mesh-link search graph owned by [`NavMesh`].
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct NavGraph {
    nodes: Vec<GraphNode>,
    poly_node_offsets: Vec<u32>,
    poly_node_indices: Vec<u32>,
    shortcut_points: Vec<Vec3>,
    shortcut_dist: Vec<f32>,
}

impl NavGraph {
    pub(crate) fn build(
        vertices: &[Vec3],
        polygons: &[NavPoly],
        resolved_links: &[ResolvedOffMeshLink],
    ) -> Self {
        let mut nodes = Vec::new();
        let mut per_poly_nodes: Vec<Vec<u32>> = vec![Vec::new(); polygons.len()];

        // 1. Sample shared internal portal edges (`poly_a < poly_b`).
        let mut portal_id = 0_u32;
        let mut visited_pairs: BTreeMap<(u32, u32), ()> = BTreeMap::new();
        for (pa_idx, poly) in polygons.iter().enumerate() {
            let pa = NavPolyId::new(pa_idx as u32);
            for edge in 0..3 {
                let Some(pb) = poly.neighbors[edge] else {
                    continue;
                };
                let pair_key = (pa.raw().min(pb.raw()), pa.raw().max(pb.raw()));
                if visited_pairs.insert(pair_key, ()).is_some() {
                    continue;
                }
                let va = vertices[poly.vertices[edge] as usize];
                let vb = vertices[poly.vertices[(edge + 1) % 3] as usize];
                let edge_len = va.distance(vb);

                let mut sample_ts = [0.0_f32; MAX_PORTAL_SAMPLES];
                let sample_count = if edge_len < 0.05 {
                    sample_ts[0] = 0.5;
                    1
                } else {
                    let extra_interior = ((edge_len / PORTAL_SUBDIV_SPACING).floor() as usize)
                        .clamp(1, MAX_PORTAL_SAMPLES - 2);
                    sample_ts[0] = 0.02;
                    for k in 0..extra_interior {
                        sample_ts[1 + k] = (k + 1) as f32 / (extra_interior + 1) as f32;
                    }
                    sample_ts[1 + extra_interior] = 0.98;
                    extra_interior + 2
                };

                for &t in &sample_ts[..sample_count] {
                    let node_idx = nodes.len() as u32;
                    nodes.push(GraphNode {
                        pos: va.lerp(vb, t),
                        portal_id,
                        polys: [pa, pb],
                        poly_count: 2,
                        link_out: None,
                    });
                    per_poly_nodes[pa.index()].push(node_idx);
                    per_poly_nodes[pb.index()].push(node_idx);
                }
                portal_id = portal_id.saturating_add(1);
            }
        }

        // 2. Add endpoint nodes for every resolved off-mesh link + collect shortcut hops.
        let mut shortcut_hops: Vec<(Vec3, Vec3, f32)> = Vec::new();
        for link in resolved_links {
            let start_node = nodes.len() as u32;
            let end_node = start_node + 1;
            nodes.push(GraphNode {
                pos: link.start_pos,
                portal_id: LINK_PORTAL_SENTINEL,
                polys: [link.start_poly, link.start_poly],
                poly_count: 1,
                link_out: Some((end_node, link.cost, link.id)),
            });
            nodes.push(GraphNode {
                pos: link.end_pos,
                portal_id: LINK_PORTAL_SENTINEL,
                polys: [link.end_poly, link.end_poly],
                poly_count: 1,
                link_out: link
                    .bidirectional
                    .then_some((start_node, link.cost, link.id)),
            });
            if let Some(list) = per_poly_nodes.get_mut(link.start_poly.index()) {
                list.push(start_node);
            }
            if let Some(list) = per_poly_nodes.get_mut(link.end_poly.index()) {
                list.push(end_node);
            }

            let euclid = link.start_pos.distance(link.end_pos);
            if link.cost + 1e-5 < euclid {
                shortcut_hops.push((link.start_pos, link.end_pos, link.cost));
                if link.bidirectional {
                    shortcut_hops.push((link.end_pos, link.start_pos, link.cost));
                }
            }
        }

        // 3. Flatten per-polygon node lists into CSR arrays.
        let mut poly_node_offsets = Vec::with_capacity(polygons.len() + 1);
        let mut poly_node_indices = Vec::new();
        poly_node_offsets.push(0);
        for list in &per_poly_nodes {
            poly_node_indices.extend_from_slice(list);
            poly_node_offsets.push(poly_node_indices.len() as u32);
        }

        // 4. Precompute all-pairs shortcut lower-bound table if discounted teleporters exist.
        let mut shortcut_points = Vec::with_capacity(shortcut_hops.len() * 2);
        for &(a, b, _) in &shortcut_hops {
            shortcut_points.push(a);
            shortcut_points.push(b);
        }
        let m = shortcut_points.len();
        let mut shortcut_dist = vec![0.0_f32; m * m];
        if m > 0 {
            for i in 0..m {
                for j in 0..m {
                    shortcut_dist[i * m + j] = shortcut_points[i].distance(shortcut_points[j]);
                }
            }
            for (k, &(_, _, cost)) in shortcut_hops.iter().enumerate() {
                let a = 2 * k;
                let b = 2 * k + 1;
                shortcut_dist[a * m + b] = shortcut_dist[a * m + b].min(cost);
            }
            for k in 0..m {
                for i in 0..m {
                    let dik = shortcut_dist[i * m + k];
                    for j in 0..m {
                        let cand = dik + shortcut_dist[k * m + j];
                        if cand < shortcut_dist[i * m + j] {
                            shortcut_dist[i * m + j] = cand;
                        }
                    }
                }
            }
        }

        Self {
            nodes,
            poly_node_offsets,
            poly_node_indices,
            shortcut_points,
            shortcut_dist,
        }
    }

    #[inline]
    fn nodes_in_poly(&self, poly: NavPolyId) -> &[u32] {
        let i = poly.index();
        let (Some(&start), Some(&end)) = (
            self.poly_node_offsets.get(i),
            self.poly_node_offsets.get(i + 1),
        ) else {
            return &[];
        };
        self.poly_node_indices
            .get((start as usize)..(end as usize))
            .unwrap_or(&[])
    }
}

#[derive(Clone, Copy, Debug)]
struct HeapEntry {
    f: f32,
    g: f32,
    node: u32,
}

impl PartialEq for HeapEntry {
    fn eq(&self, other: &Self) -> bool {
        self.f.to_bits() == other.f.to_bits() && self.node == other.node
    }
}

impl Eq for HeapEntry {}

impl PartialOrd for HeapEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for HeapEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .f
            .total_cmp(&self.f)
            .then_with(|| self.g.total_cmp(&other.g))
            .then_with(|| other.node.cmp(&self.node))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StepVia {
    None,
    Poly(NavPolyId),
    OffMesh(OffMeshLinkId),
}

pub(crate) fn find_nav_path(
    navmesh: &NavMesh,
    start: Vec3,
    goal: Vec3,
    agent_radius: f32,
) -> Option<NavPath> {
    if navmesh.is_empty() || !(start.is_finite() && goal.is_finite()) {
        return None;
    }
    let radius = if agent_radius.is_finite() {
        agent_radius.max(0.0)
    } else {
        0.0
    };

    let start_snap = navmesh.nearest_point(start)?;
    let goal_snap = navmesh.nearest_point(goal)?;
    let start_poly = start_snap.poly;
    let goal_poly = goal_snap.poly;
    let start_pt = start_snap.point;
    let goal_pt = goal_snap.point;

    let graph = &navmesh.graph;
    let has_shortcuts = !graph.shortcut_points.is_empty();

    if start_poly == goal_poly && !has_shortcuts {
        return Some(build_direct_single_poly_path(start_poly, start_pt, goal_pt));
    }

    let m = graph.shortcut_points.len();
    let mut shortcut_to_goal = Vec::new();
    if has_shortcuts {
        shortcut_to_goal.resize(m, f32::INFINITY);
        for (a, slot) in shortcut_to_goal.iter_mut().enumerate() {
            let mut best = f32::INFINITY;
            for b in 0..m {
                let c = graph.shortcut_dist[a * m + b] + graph.shortcut_points[b].distance(goal_pt);
                if c < best {
                    best = c;
                }
            }
            *slot = best;
        }
    }

    let heuristic = |p: Vec3| -> f32 {
        let mut h = p.distance(goal_pt);
        for (a, &sp) in graph.shortcut_points.iter().enumerate() {
            let cand = p.distance(sp) + shortcut_to_goal[a];
            if cand < h {
                h = cand;
            }
        }
        h
    };

    let n_nodes = graph.nodes.len();
    let mut best_g = vec![f32::INFINITY; n_nodes];
    let mut parent = vec![START_SENTINEL; n_nodes];
    let mut parent_via = vec![StepVia::None; n_nodes];
    let mut open = BinaryHeap::new();

    let mut best_goal_g = if start_poly == goal_poly {
        start_pt.distance(goal_pt)
    } else {
        f32::INFINITY
    };
    let mut goal_parent: Option<u32> = None;

    for &u_idx in graph.nodes_in_poly(start_poly) {
        let u = u_idx as usize;
        let g = start_pt.distance(graph.nodes[u].pos);
        if g < best_g[u] {
            best_g[u] = g;
            parent[u] = START_SENTINEL;
            parent_via[u] = StepVia::Poly(start_poly);
            open.push(HeapEntry {
                f: g + heuristic(graph.nodes[u].pos),
                g,
                node: u_idx,
            });
        }
    }

    while let Some(HeapEntry { f, g, node: u_idx }) = open.pop() {
        if f >= best_goal_g {
            break;
        }
        let u = u_idx as usize;
        if g > best_g[u] {
            continue;
        }
        let u_node = graph.nodes[u];

        if u_node.touches_poly(goal_poly) {
            let cand_goal = g + u_node.pos.distance(goal_pt);
            if cand_goal < best_goal_g {
                best_goal_g = cand_goal;
                goal_parent = Some(u_idx);
            }
        }

        for &poly_id in u_node.poly_slice() {
            for &v_idx in graph.nodes_in_poly(poly_id) {
                if v_idx == u_idx {
                    continue;
                }
                let v = v_idx as usize;
                let v_node = graph.nodes[v];
                if u_node.portal_id != LINK_PORTAL_SENTINEL && u_node.portal_id == v_node.portal_id
                {
                    continue;
                }
                let ng = g + u_node.pos.distance(v_node.pos);
                if ng + 1e-7 < best_g[v] {
                    best_g[v] = ng;
                    parent[v] = u_idx;
                    parent_via[v] = StepVia::Poly(poly_id);
                    open.push(HeapEntry {
                        f: ng + heuristic(v_node.pos),
                        g: ng,
                        node: v_idx,
                    });
                }
            }
        }

        if let Some((v_idx, link_cost, link_id)) = u_node.link_out {
            let v = v_idx as usize;
            let ng = g + link_cost;
            if ng + 1e-7 < best_g[v] {
                best_g[v] = ng;
                parent[v] = u_idx;
                parent_via[v] = StepVia::OffMesh(link_id);
                open.push(HeapEntry {
                    f: ng + heuristic(graph.nodes[v].pos),
                    g: ng,
                    node: v_idx,
                });
            }
        }
    }

    if !best_goal_g.is_finite() {
        return None;
    }

    let Some(last_node) = goal_parent else {
        return Some(build_direct_single_poly_path(start_poly, start_pt, goal_pt));
    };

    let mut rev_steps: Vec<(StepVia, Vec3)> = Vec::new();
    rev_steps.push((StepVia::Poly(goal_poly), goal_pt));
    let mut cur = last_node;
    for _ in 0..=n_nodes {
        let idx = cur as usize;
        rev_steps.push((parent_via[idx], graph.nodes[idx].pos));
        let p = parent[idx];
        if p == START_SENTINEL {
            break;
        }
        cur = p;
    }
    rev_steps.reverse();

    let mut waypoints: Vec<Vec3> = Vec::new();
    let mut waypoint_kinds: Vec<NavWaypointKind> = Vec::new();
    let mut all_polygons: Vec<NavPolyId> = Vec::new();

    let mut span_start = start_pt;
    let mut span_polys: Vec<NavPolyId> = Vec::new();

    for &(via, target_pos) in &rev_steps {
        match via {
            StepVia::Poly(poly_id) => {
                if span_polys.last().copied() != Some(poly_id) {
                    span_polys.push(poly_id);
                }
            }
            StepVia::OffMesh(link_id) => {
                let link_entry = navmesh
                    .resolved_links
                    .get(link_id.index())
                    .map(|l| {
                        if (l.end_pos - target_pos).length_squared()
                            <= (l.start_pos - target_pos).length_squared()
                        {
                            l.start_pos
                        } else {
                            l.end_pos
                        }
                    })
                    .unwrap_or(span_start);

                append_surface_span(
                    navmesh,
                    &span_polys,
                    span_start,
                    link_entry,
                    radius,
                    &mut waypoints,
                    &mut waypoint_kinds,
                    &mut all_polygons,
                );

                if let Some(last_kind) = waypoint_kinds.last_mut() {
                    *last_kind = NavWaypointKind::OffMeshEntry(link_id);
                } else {
                    waypoints.push(link_entry);
                    waypoint_kinds.push(NavWaypointKind::OffMeshEntry(link_id));
                }
                waypoints.push(target_pos);
                waypoint_kinds.push(NavWaypointKind::OffMeshExit(link_id));

                span_start = target_pos;
                span_polys.clear();
            }
            StepVia::None => {}
        }
    }

    append_surface_span(
        navmesh,
        &span_polys,
        span_start,
        goal_pt,
        radius,
        &mut waypoints,
        &mut waypoint_kinds,
        &mut all_polygons,
    );

    let total_length = waypoints
        .windows(2)
        .map(|w| w[0].distance(w[1]))
        .sum::<f32>();

    Some(NavPath {
        waypoints,
        waypoint_kinds,
        polygons: all_polygons,
        total_length,
    })
}

fn build_direct_single_poly_path(poly: NavPolyId, start_pt: Vec3, goal_pt: Vec3) -> NavPath {
    let dist = start_pt.distance(goal_pt);
    if dist <= 1e-6 {
        NavPath {
            waypoints: vec![start_pt],
            waypoint_kinds: vec![NavWaypointKind::Surface],
            polygons: vec![poly],
            total_length: 0.0,
        }
    } else {
        NavPath {
            waypoints: vec![start_pt, goal_pt],
            waypoint_kinds: vec![NavWaypointKind::Surface, NavWaypointKind::Surface],
            polygons: vec![poly],
            total_length: dist,
        }
    }
}
