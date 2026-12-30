//! Walkable [`NavMeshBuilder`] baking pipeline: slope filtering, deterministic spatial vertex
//! welding, collinear T-junction triangle splitting, shared-edge portal topology, and
//! [`OffMeshLink`] snapping.

use std::collections::BTreeMap;

use glam::{Mat4, Vec3};
use relic_core::MeshData;

use super::mesh::{
    NavMesh, NavMeshConfig, NavPoly, NavPolyId, OffMeshLink, OffMeshLinkId, ResolvedOffMeshLink,
    nearest_point_on_bvh,
};
use super::path::NavGraph;
use crate::bvh::{CachedTriangle, TriMeshBvh};

const MAX_TJUNCTION_PASSES: usize = 3;

/// Incremental builder that extracts walkable polygons from triangle soups and [`MeshData`]
/// assets, welds shared edges, resolves T-junctions, builds a spatial [`TriMeshBvh`], and indexes
/// A* portals and [`OffMeshLink`]s into a [`NavMesh`].
#[derive(Clone, Debug, Default)]
pub struct NavMeshBuilder {
    config: NavMeshConfig,
    raw_tris: Vec<[Vec3; 3]>,
    links: Vec<OffMeshLink>,
}

impl NavMeshBuilder {
    /// Creates an empty builder with [`NavMeshConfig::default`].
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates an empty builder with the given `config`.
    #[inline]
    pub fn with_config(config: NavMeshConfig) -> Self {
        Self {
            config,
            raw_tris: Vec::new(),
            links: Vec::new(),
        }
    }

    /// Replaces the builder's baking configuration.
    #[inline]
    #[must_use]
    pub const fn config(mut self, config: NavMeshConfig) -> Self {
        self.config = config;
        self
    }

    /// Appends an arbitrary world-space triangle soup slice.
    pub fn add_triangles(&mut self, tris: &[[Vec3; 3]]) -> &mut Self {
        self.raw_tris.extend_from_slice(tris);
        self
    }

    /// Chainable builder variant of [`Self::add_triangles`].
    #[inline]
    #[must_use]
    pub fn with_triangles(mut self, tris: &[[Vec3; 3]]) -> Self {
        self.add_triangles(tris);
        self
    }

    /// Extracts and appends all valid indexed triangles from `mesh` in its local coordinates.
    pub fn add_mesh(&mut self, mesh: &MeshData) -> &mut Self {
        self.add_mesh_transformed(mesh, Mat4::IDENTITY)
    }

    /// Chainable builder variant of [`Self::add_mesh`].
    #[inline]
    #[must_use]
    pub fn with_mesh(mut self, mesh: &MeshData) -> Self {
        self.add_mesh(mesh);
        self
    }

    /// Extracts and transforms all valid indexed triangles from `mesh` by `transform`.
    pub fn add_mesh_transformed(&mut self, mesh: &MeshData, transform: Mat4) -> &mut Self {
        let is_identity = transform == Mat4::IDENTITY;
        for idx_tri in mesh.indices.as_chunks::<3>().0 {
            let (Some(va), Some(vb), Some(vc)) = (
                mesh.vertices.get(idx_tri[0] as usize),
                mesh.vertices.get(idx_tri[1] as usize),
                mesh.vertices.get(idx_tri[2] as usize),
            ) else {
                continue;
            };
            let mut a = Vec3::from(va.pos);
            let mut b = Vec3::from(vb.pos);
            let mut c = Vec3::from(vc.pos);
            if !is_identity {
                a = transform.transform_point3(a);
                b = transform.transform_point3(b);
                c = transform.transform_point3(c);
            }
            self.raw_tris.push([a, b, c]);
        }
        self
    }

    /// Chainable builder variant of [`Self::add_mesh_transformed`].
    #[inline]
    #[must_use]
    pub fn with_mesh_transformed(mut self, mesh: &MeshData, transform: Mat4) -> Self {
        self.add_mesh_transformed(mesh, transform);
        self
    }

    /// Registers an [`OffMeshLink`] (ladder, jump pad, drop, or teleporter) and returns its ID.
    pub fn add_off_mesh_link(&mut self, link: OffMeshLink) -> OffMeshLinkId {
        let id = OffMeshLinkId::new(self.links.len() as u32);
        self.links.push(link);
        id
    }

    /// Chainable builder variant of [`Self::add_off_mesh_link`].
    #[inline]
    #[must_use]
    pub fn with_off_mesh_link(mut self, link: OffMeshLink) -> Self {
        let _id = self.add_off_mesh_link(link);
        self
    }

    /// Bakes all accumulated geometry and off-mesh links into an immutable, query-ready [`NavMesh`].
    pub fn build(self) -> NavMesh {
        let eps = self.config.vertex_weld_epsilon.max(1e-6);
        let inv_cell = 1.0 / eps;
        let eps_sq = eps * eps;
        let min_area = self.config.min_triangle_area.max(1e-9);
        let min_ny = self.config.max_slope_cos();

        let mut vertices: Vec<Vec3> = Vec::new();
        let mut weld_grid: BTreeMap<(i64, i64, i64), Vec<u32>> = BTreeMap::new();
        let mut welded_tris: Vec<[u32; 3]> = Vec::new();
        let mut seen_tri_keys: BTreeMap<[u32; 3], ()> = BTreeMap::new();

        for tri in &self.raw_tris {
            let [a, b_in, c_in] = *tri;
            if !(a.is_finite() && b_in.is_finite() && c_in.is_finite()) {
                continue;
            }
            let cross = (b_in - a).cross(c_in - a);
            let double_area = cross.length();
            if double_area * 0.5 < min_area {
                continue;
            }
            let normal = cross / double_area;
            let (b, c) = if normal.y >= min_ny && cross.y > 0.0 {
                (b_in, c_in)
            } else if self.config.double_sided && normal.y <= -min_ny && cross.y < 0.0 {
                (c_in, b_in)
            } else {
                continue;
            };

            let xz_cross_y = (b.z - a.z) * (c.x - a.x) - (b.x - a.x) * (c.z - a.z);
            if xz_cross_y.abs() * 0.5 < min_area * 1e-2 {
                continue;
            }

            let ia = weld_vertex(a, inv_cell, eps_sq, &mut vertices, &mut weld_grid);
            let ib = weld_vertex(b, inv_cell, eps_sq, &mut vertices, &mut weld_grid);
            let ic = weld_vertex(c, inv_cell, eps_sq, &mut vertices, &mut weld_grid);
            if ia == ib || ib == ic || ic == ia {
                continue;
            }

            let pa = vertices[ia as usize];
            let pb = vertices[ib as usize];
            let pc = vertices[ic as usize];
            let w_cross = (pb - pa).cross(pc - pa);
            let w_len = w_cross.length();
            if w_len * 0.5 < min_area || (w_cross.y / w_len) < min_ny - 1e-4 {
                continue;
            }
            let mut canonical = [ia, ib, ic];
            canonical.sort_unstable();
            if seen_tri_keys.insert(canonical, ()).is_none() {
                welded_tris.push([ia, ib, ic]);
            }
        }

        resolve_tjunctions(&vertices, eps, min_area, min_ny, &mut welded_tris);

        let mut polygons = Vec::with_capacity(welded_tris.len());
        let mut bvh_tris = Vec::with_capacity(welded_tris.len());
        for (poly_idx, &[i0, i1, i2]) in welded_tris.iter().enumerate() {
            let p0 = vertices[i0 as usize];
            let p1 = vertices[i1 as usize];
            let p2 = vertices[i2 as usize];
            let cross = (p1 - p0).cross(p2 - p0);
            let len = cross.length();
            let normal = if len > 1e-12 { cross / len } else { Vec3::Y };
            polygons.push(NavPoly {
                vertices: [i0, i1, i2],
                neighbors: [None, None, None],
                centroid: (p0 + p1 + p2) * (1.0 / 3.0),
                normal,
                area: len * 0.5,
            });
            bvh_tris.push(CachedTriangle {
                face_index: poly_idx as u32,
                a: p0,
                b: p1,
                c: p2,
            });
        }

        connect_shared_edges(&mut polygons);

        let mut is_boundary_vertex = vec![false; vertices.len()];
        for poly in &polygons {
            for edge in 0..3 {
                if poly.neighbors[edge].is_none() {
                    let va = poly.vertices[edge] as usize;
                    let vb = poly.vertices[(edge + 1) % 3] as usize;
                    if let Some(slot) = is_boundary_vertex.get_mut(va) {
                        *slot = true;
                    }
                    if let Some(slot) = is_boundary_vertex.get_mut(vb) {
                        *slot = true;
                    }
                }
            }
        }

        let bvh = TriMeshBvh::from_triangles(bvh_tris);

        let mut resolved_links = Vec::new();
        for (link_idx, link) in self.links.iter().enumerate() {
            let (Some(start_hit), Some(end_hit)) = (
                nearest_point_on_bvh(&bvh, link.start),
                nearest_point_on_bvh(&bvh, link.end),
            ) else {
                continue;
            };
            if start_hit.distance <= link.snap_radius && end_hit.distance <= link.snap_radius {
                let cost = link.effective_cost_between(start_hit.point, end_hit.point);
                resolved_links.push(ResolvedOffMeshLink {
                    id: OffMeshLinkId::new(link_idx as u32),
                    start_poly: start_hit.poly,
                    start_pos: start_hit.point,
                    end_poly: end_hit.poly,
                    end_pos: end_hit.point,
                    bidirectional: link.bidirectional,
                    cost,
                });
            }
        }

        let graph = NavGraph::build(&vertices, &polygons, &resolved_links);

        NavMesh {
            config: self.config,
            vertices,
            is_boundary_vertex,
            polygons,
            links: self.links,
            resolved_links,
            bvh,
            graph,
        }
    }
}

fn quantize_cell(p: Vec3, inv_cell: f32) -> (i64, i64, i64) {
    (
        (p.x * inv_cell).floor() as i64,
        (p.y * inv_cell).floor() as i64,
        (p.z * inv_cell).floor() as i64,
    )
}

fn weld_vertex(
    pos: Vec3,
    inv_cell: f32,
    eps_sq: f32,
    vertices: &mut Vec<Vec3>,
    grid: &mut BTreeMap<(i64, i64, i64), Vec<u32>>,
) -> u32 {
    let (cx, cy, cz) = quantize_cell(pos, inv_cell);
    let mut best: Option<(u32, f32)> = None;
    for dx in -1..=1 {
        for dy in -1..=1 {
            for dz in -1..=1 {
                if let Some(bucket) = grid.get(&(cx + dx, cy + dy, cz + dz)) {
                    for &idx in bucket {
                        let d2 = vertices[idx as usize].distance_squared(pos);
                        if d2 <= eps_sq
                            && best.is_none_or(|(b_idx, b_d2)| {
                                d2 < b_d2 || ((d2 - b_d2).abs() <= 1e-12 && idx < b_idx)
                            })
                        {
                            best = Some((idx, d2));
                        }
                    }
                }
            }
        }
    }
    if let Some((idx, _)) = best {
        return idx;
    }
    let idx = vertices.len() as u32;
    vertices.push(pos);
    grid.entry((cx, cy, cz)).or_default().push(idx);
    idx
}

fn resolve_tjunctions(
    vertices: &[Vec3],
    eps: f32,
    min_area: f32,
    min_ny: f32,
    tris: &mut Vec<[u32; 3]>,
) {
    if vertices.is_empty() || tris.is_empty() {
        return;
    }
    let eps_sq = eps * eps;
    let end_tol_sq = (eps * 1.5) * (eps * 1.5);

    let coarse_inv = 1.0 / (eps * 512.0).max(0.5);
    let mut coarse_grid: BTreeMap<(i64, i64, i64), Vec<u32>> = BTreeMap::new();
    for (idx, &v) in vertices.iter().enumerate() {
        coarse_grid
            .entry(quantize_cell(v, coarse_inv))
            .or_default()
            .push(idx as u32);
    }

    for _pass in 0..MAX_TJUNCTION_PASSES {
        let mut edge_counts: BTreeMap<(u32, u32), u32> = BTreeMap::new();
        for &[v0, v1, v2] in tris.iter() {
            for (a, b) in [(v0, v1), (v1, v2), (v2, v0)] {
                let key = (a.min(b), a.max(b));
                *edge_counts.entry(key).or_insert(0) += 1;
            }
        }

        let mut next_tris = Vec::with_capacity(tris.len());
        let mut any_split = false;

        for &[v0, v1, v2] in tris.iter() {
            let edges = [(v0, v1, v2), (v1, v2, v0), (v2, v0, v1)];
            let mut split_done = false;

            for (ea, eb, opp) in edges {
                let key = (ea.min(eb), ea.max(eb));
                if edge_counts.get(&key).copied().unwrap_or(0) != 1 {
                    continue;
                }
                let pa = vertices[ea as usize];
                let pb = vertices[eb as usize];
                let pc = vertices[opp as usize];
                let ab = pb - pa;
                let ab_len_sq = ab.length_squared();
                if ab_len_sq <= end_tol_sq * 4.0 {
                    continue;
                }

                let lo = quantize_cell(pa.min(pb) - Vec3::splat(eps), coarse_inv);
                let hi = quantize_cell(pa.max(pb) + Vec3::splat(eps), coarse_inv);

                let mut split_verts: Vec<(f32, u32)> = Vec::new();
                if (hi.0 - lo.0)
                    .saturating_add(1)
                    .saturating_mul((hi.1 - lo.1).saturating_add(1))
                    .saturating_mul((hi.2 - lo.2).saturating_add(1))
                    <= 4096
                {
                    for gx in lo.0..=hi.0 {
                        for gy in lo.1..=hi.1 {
                            for gz in lo.2..=hi.2 {
                                let Some(bucket) = coarse_grid.get(&(gx, gy, gz)) else {
                                    continue;
                                };
                                collect_collinear_splits(
                                    bucket,
                                    vertices,
                                    (ea, eb, opp),
                                    pa,
                                    ab,
                                    ab_len_sq,
                                    end_tol_sq,
                                    eps_sq,
                                    &mut split_verts,
                                );
                            }
                        }
                    }
                } else {
                    for cand_idx in 0..(vertices.len() as u32) {
                        collect_collinear_splits(
                            std::slice::from_ref(&cand_idx),
                            vertices,
                            (ea, eb, opp),
                            pa,
                            ab,
                            ab_len_sq,
                            end_tol_sq,
                            eps_sq,
                            &mut split_verts,
                        );
                    }
                }

                if split_verts.is_empty() {
                    continue;
                }
                split_verts.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

                let mut chain = Vec::with_capacity(split_verts.len() + 2);
                chain.push(ea);
                for &(_, vid) in &split_verts {
                    chain.push(vid);
                }
                chain.push(eb);

                let valid = chain.windows(2).all(|pair| {
                    let p0 = vertices[pair[0] as usize];
                    let p1 = vertices[pair[1] as usize];
                    let cr = (p1 - p0).cross(pc - p0);
                    let len = cr.length();
                    len * 0.5 >= min_area && (cr.y / len) >= min_ny - 1e-3
                });

                if valid {
                    for pair in chain.windows(2) {
                        next_tris.push([pair[0], pair[1], opp]);
                    }
                    split_done = true;
                    any_split = true;
                    break;
                }
            }

            if !split_done {
                next_tris.push([v0, v1, v2]);
            }
        }

        *tris = next_tris;
        if !any_split {
            break;
        }
    }
}

fn collect_collinear_splits(
    candidates: &[u32],
    vertices: &[Vec3],
    tri_verts: (u32, u32, u32),
    pa: Vec3,
    ab: Vec3,
    ab_len_sq: f32,
    end_tol_sq: f32,
    eps_sq: f32,
    out: &mut Vec<(f32, u32)>,
) {
    let pb = pa + ab;
    for &cand in candidates {
        if cand == tri_verts.0 || cand == tri_verts.1 || cand == tri_verts.2 {
            continue;
        }
        let pv = vertices[cand as usize];
        if pv.distance_squared(pa) <= end_tol_sq || pv.distance_squared(pb) <= end_tol_sq {
            continue;
        }
        let s = (pv - pa).dot(ab) / ab_len_sq;
        if !(0.0..=1.0).contains(&s) {
            continue;
        }
        let proj = pa + ab * s;
        if pv.distance_squared(proj) <= eps_sq && !out.iter().any(|&(_, id)| id == cand) {
            out.push((s, cand));
        }
    }
}

#[derive(Clone, Copy)]
struct EdgeIncidence {
    poly: u32,
    edge: u8,
    forward: bool,
}

fn connect_shared_edges(polygons: &mut [NavPoly]) {
    let mut edge_map: BTreeMap<(u32, u32), Vec<EdgeIncidence>> = BTreeMap::new();
    for (poly_idx, poly) in polygons.iter().enumerate() {
        for edge in 0..3_u8 {
            let va = poly.vertices[edge as usize];
            let vb = poly.vertices[((edge + 1) % 3) as usize];
            let key = (va.min(vb), va.max(vb));
            edge_map.entry(key).or_default().push(EdgeIncidence {
                poly: poly_idx as u32,
                edge,
                forward: va < vb,
            });
        }
    }

    for incidences in edge_map.values() {
        if incidences.len() < 2 {
            continue;
        }
        if incidences.len() == 2 {
            let a = incidences[0];
            let b = incidences[1];
            if a.poly != b.poly {
                polygons[a.poly as usize].neighbors[a.edge as usize] = Some(NavPolyId::new(b.poly));
                polygons[b.poly as usize].neighbors[b.edge as usize] = Some(NavPolyId::new(a.poly));
            }
            continue;
        }
        // Non-manifold (> 2 faces on one edge): pair opposing half-edges with best normal alignment.
        let mut used = vec![false; incidences.len()];
        for i in 0..incidences.len() {
            if used[i] {
                continue;
            }
            let inc_i = incidences[i];
            let ni = polygons[inc_i.poly as usize].normal;
            let mut best: Option<(usize, f32)> = None;
            for j in (i + 1)..incidences.len() {
                if used[j] {
                    continue;
                }
                let inc_j = incidences[j];
                if inc_j.poly == inc_i.poly || inc_i.forward == inc_j.forward {
                    continue;
                }
                let align = ni.dot(polygons[inc_j.poly as usize].normal);
                if best.is_none_or(|(_, b_align)| align > b_align) {
                    best = Some((j, align));
                }
            }
            if let Some((j, _)) = best {
                let inc_j = incidences[j];
                used[i] = true;
                used[j] = true;
                polygons[inc_i.poly as usize].neighbors[inc_i.edge as usize] =
                    Some(NavPolyId::new(inc_j.poly));
                polygons[inc_j.poly as usize].neighbors[inc_j.edge as usize] =
                    Some(NavPolyId::new(inc_i.poly));
            }
        }
    }
}
