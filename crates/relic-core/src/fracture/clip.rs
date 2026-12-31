//! Double-precision 3D half-space Sutherland–Hodgman convex polyhedron clipper, topological
//! boundary-loop face capper, short-edge manifold weld, and [`FractureShard`] mesh materializer.

use std::collections::{BTreeMap, BTreeSet};

use glam::{DVec3, Vec2, Vec3};

use super::FractureShard;
use super::polyhedron::ConvexPolyhedron;
use crate::geometry::{MeshData, Vertex};
use crate::raycast::Aabb;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Side {
    Inside,
    OnPlane,
    Outside,
}

#[derive(Clone, Debug)]
pub(super) struct ClipFace {
    pub(super) loop_verts: Vec<usize>,
    pub(super) loop_uvs: Vec<Vec2>,
    pub(super) normal: DVec3,
    pub(super) is_exterior: bool,
    pub(super) neighbor_shard: Option<usize>,
}

#[derive(Clone, Debug)]
pub(super) struct ContactPatch {
    pub(super) neighbor_shard: usize,
    pub(super) area: f64,
    pub(super) centroid: DVec3,
    pub(super) normal: DVec3,
}

#[derive(Clone, Debug)]
pub(super) struct ClipPolyhedron {
    pub(super) verts: Vec<DVec3>,
    pub(super) faces: Vec<ClipFace>,
    scale: f64,
}

impl ClipPolyhedron {
    pub(super) fn from_convex(poly: &ConvexPolyhedron) -> Self {
        let scale = poly
            .local_aabb()
            .map_or(1.0, |b| f64::from(b.size().max_element().max(1e-3)));
        let verts: Vec<DVec3> = poly.vertices.iter().map(|v| v.as_dvec3()).collect();
        let faces = poly
            .faces
            .iter()
            .filter(|f| f.indices.len() >= 3 && f.indices.len() == f.uvs.len())
            .map(|f| ClipFace {
                loop_verts: f.indices.clone(),
                loop_uvs: f.uvs.clone(),
                normal: f.normal.as_dvec3().normalize_or(DVec3::Y),
                is_exterior: true,
                neighbor_shard: None,
            })
            .collect();
        Self {
            verts,
            faces,
            scale,
        }
    }

    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        self.faces.len() < 4 || self.verts.len() < 4
    }

    /// Maximum squared distance from `center` to any vertex currently referenced by a face.
    pub(super) fn max_radius_sq_from(&self, center: DVec3) -> f64 {
        let mut max_r2 = 0.0_f64;
        for face in &self.faces {
            for &vi in &face.loop_verts {
                if let Some(&p) = self.verts.get(vi) {
                    max_r2 = max_r2.max((p - center).length_squared());
                }
            }
        }
        max_r2
    }

    /// Clips this convex polyhedron against the half-space `plane_normal.dot(x) - plane_offset <= 0.0`
    /// and caps the cut cross-section with a planar interior face tagged with `neighbor_shard`.
    pub(super) fn clip_half_space(
        &mut self,
        plane_normal: DVec3,
        plane_offset: f64,
        neighbor_shard: usize,
        interior_uv_scale: f32,
    ) {
        if self.is_empty() {
            return;
        }
        let eps = 1.5e-5 * self.scale;

        let mut dists = Vec::with_capacity(self.verts.len());
        let mut sides = Vec::with_capacity(self.verts.len());
        let mut has_inside = false;
        let mut has_outside = false;

        for &v in &self.verts {
            let d = plane_normal.dot(v) - plane_offset;
            dists.push(d);
            let side = if d < -eps {
                has_inside = true;
                Side::Inside
            } else if d > eps {
                has_outside = true;
                Side::Outside
            } else {
                Side::OnPlane
            };
            sides.push(side);
        }

        if !has_outside {
            return;
        }
        if !has_inside {
            self.faces.clear();
            return;
        }

        let mut edge_cuts: BTreeMap<(usize, usize), usize> = BTreeMap::new();
        let mut next_faces = Vec::with_capacity(self.faces.len() + 1);

        for face in &self.faces {
            let n = face.loop_verts.len();
            if n < 3 {
                continue;
            }
            let mut out_verts = Vec::with_capacity(n + 2);
            let mut out_uvs = Vec::with_capacity(n + 2);
            let mut face_has_inside = false;

            for k in 0..n {
                let curr = face.loop_verts[k];
                let next = face.loop_verts[(k + 1) % n];
                let uv_curr = face.loop_uvs[k];
                let uv_next = face.loop_uvs[(k + 1) % n];
                let s_curr = sides[curr];
                let s_next = sides[next];

                if s_curr != Side::Outside {
                    if s_curr == Side::Inside {
                        face_has_inside = true;
                    }
                    push_unique_corner(&mut out_verts, &mut out_uvs, curr, uv_curr);
                }

                if (s_curr == Side::Inside && s_next == Side::Outside)
                    || (s_curr == Side::Outside && s_next == Side::Inside)
                {
                    let key = if curr < next {
                        (curr, next)
                    } else {
                        (next, curr)
                    };
                    let cut_idx = *edge_cuts.entry(key).or_insert_with(|| {
                        let (a, b) = key;
                        let da = dists[a];
                        let db = dists[b];
                        let denom = da - db;
                        let t = if denom.abs() > 1e-30 {
                            (da / denom).clamp(0.0, 1.0)
                        } else {
                            0.5
                        };
                        let pos = self.verts[a] + (self.verts[b] - self.verts[a]) * t;
                        let idx = self.verts.len();
                        self.verts.push(pos);
                        dists.push(0.0);
                        sides.push(Side::OnPlane);
                        idx
                    });

                    let dc = dists[curr];
                    let dn = dists[next];
                    let denom = dc - dn;
                    let t_uv = if denom.abs() > 1e-30 {
                        (dc / denom).clamp(0.0, 1.0) as f32
                    } else {
                        0.5
                    };
                    let uv_cut = uv_curr.lerp(uv_next, t_uv);
                    push_unique_corner(&mut out_verts, &mut out_uvs, cut_idx, uv_cut);
                }
            }

            if out_verts.len() >= 2 && out_verts.first() == out_verts.last() {
                out_verts.pop();
                out_uvs.pop();
            }

            if face_has_inside && out_verts.len() >= 3 {
                next_faces.push(ClipFace {
                    loop_verts: out_verts,
                    loop_uvs: out_uvs,
                    normal: face.normal,
                    is_exterior: face.is_exterior,
                    neighbor_shard: face.neighbor_shard,
                });
            }
        }

        if next_faces.len() < 3 {
            self.faces.clear();
            return;
        }

        // Build the closing cap face from the unmatched directed edges of `next_faces`.
        if let Some(cap_loop) = build_cap_loop(&self.verts, &next_faces, plane_normal) {
            let cap_uvs =
                project_planar_uvs(&self.verts, &cap_loop, plane_normal, interior_uv_scale);
            next_faces.push(ClipFace {
                loop_verts: cap_loop,
                loop_uvs: cap_uvs,
                normal: plane_normal,
                is_exterior: false,
                neighbor_shard: Some(neighbor_shard),
            });
        }

        self.faces = next_faces;
    }

    /// Collapses any micro-edges shorter than `min_edge_factor * scale` simultaneously across all
    /// faces so `f32` conversion and position welding never collapse a triangle.
    pub(super) fn weld_short_edges(&mut self) {
        let min_len = 8e-5 * self.scale;
        let min_len_sq = min_len * min_len;

        for _pass in 0..8 {
            let mut remap: Option<(usize, usize)> = None;
            'search: for face in &self.faces {
                let n = face.loop_verts.len();
                for k in 0..n {
                    let a = face.loop_verts[k];
                    let b = face.loop_verts[(k + 1) % n];
                    if a != b && (self.verts[a] - self.verts[b]).length_squared() < min_len_sq {
                        let keep = a.min(b);
                        let drop_v = a.max(b);
                        remap = Some((keep, drop_v));
                        break 'search;
                    }
                }
            }

            let Some((keep, drop_v)) = remap else {
                break;
            };
            let mid = 0.5 * (self.verts[keep] + self.verts[drop_v]);
            self.verts[keep] = mid;

            for face in &mut self.faces {
                for vi in &mut face.loop_verts {
                    if *vi == drop_v {
                        *vi = keep;
                    }
                }
                dedup_face_loop(&mut face.loop_verts, &mut face.loop_uvs);
            }
            self.faces.retain(|f| f.loop_verts.len() >= 3);
        }
    }

    /// Materializes the clipped polyhedron into a shard-local [`FractureShard`] and collects all
    /// surviving interior Voronoi contact patches.
    pub(super) fn into_shard_and_contacts(
        mut self,
        interior_uv_scale: f32,
    ) -> Option<(FractureShard, Vec<ContactPatch>)> {
        self.weld_short_edges();
        if self.is_empty() {
            return None;
        }

        // Recompute planar UVs on surviving interior faces after any micro-edge welds.
        for face in &mut self.faces {
            if !face.is_exterior {
                face.loop_uvs = project_planar_uvs(
                    &self.verts,
                    &face.loop_verts,
                    face.normal,
                    interior_uv_scale,
                );
            }
        }

        // Compute polyhedral volume, centroid, and parent-local AABB over active vertices.
        let mut active_set = BTreeSet::new();
        for face in &self.faces {
            for &vi in &face.loop_verts {
                active_set.insert(vi);
            }
        }
        if active_set.len() < 4 {
            return None;
        }

        let mut lo = DVec3::splat(f64::INFINITY);
        let mut hi = DVec3::splat(f64::NEG_INFINITY);
        let mut p_ref = DVec3::ZERO;
        for &vi in &active_set {
            let p = self.verts[vi];
            lo = lo.min(p);
            hi = hi.max(p);
            p_ref += p;
        }
        p_ref /= active_set.len() as f64;

        let mut total_vol = 0.0_f64;
        let mut weighted_com = DVec3::ZERO;
        let mut contacts = Vec::new();
        let mut is_exterior = false;

        for face in &self.faces {
            if face.is_exterior {
                is_exterior = true;
            }
            let (face_area, face_centroid) =
                polygon_area_and_centroid(&self.verts, &face.loop_verts);
            if let Some(nbr) = face.neighbor_shard
                && !face.is_exterior
                && face_area > 1e-12
            {
                contacts.push(ContactPatch {
                    neighbor_shard: nbr,
                    area: face_area,
                    centroid: face_centroid,
                    normal: face.normal,
                });
            }

            let a = self.verts[face.loop_verts[0]] - p_ref;
            for pair in face.loop_verts[1..].windows(2) {
                let b = self.verts[pair[0]] - p_ref;
                let c = self.verts[pair[1]] - p_ref;
                let tet_vol = a.dot(b.cross(c)) / 6.0;
                total_vol += tet_vol;
                weighted_com += tet_vol * ((a + b + c) * 0.25);
            }
        }

        if total_vol <= 1e-12 {
            return None;
        }
        let centroid_d = p_ref + weighted_com / total_vol;
        let centroid = centroid_d.as_vec3();
        let local_bounds = Aabb::new(lo.as_vec3(), hi.as_vec3());
        let half_extents = local_bounds.half_extents().max(Vec3::splat(1e-5));

        // Emit split-normal triangles centered at `centroid_d`.
        let mut vertices: Vec<Vertex> = Vec::new();
        let mut indices: Vec<u16> = Vec::new();

        for face in &self.faces {
            let m = face.loop_verts.len();
            if m < 3 || vertices.len() + m + 1 >= usize::from(u16::MAX) {
                continue;
            }
            let normal_vec3 = face.normal.as_vec3().normalize_or(Vec3::Y);
            let normal_arr = normal_vec3.to_array();

            let local_positions: Vec<Vec3> = face
                .loop_verts
                .iter()
                .map(|&vi| (self.verts[vi] - centroid_d).as_vec3())
                .collect();

            if m == 3 {
                let cr = (local_positions[1] - local_positions[0])
                    .cross(local_positions[2] - local_positions[0]);
                if cr.length_squared() <= 1e-15 {
                    continue;
                }
                let base = vertices.len() as u16;
                for (&pos, &uv) in local_positions.iter().zip(&face.loop_uvs).take(3) {
                    vertices.push(Vertex::new(pos.to_array(), normal_arr, uv.to_array()));
                }
                if cr.dot(normal_vec3) >= 0.0 {
                    indices.extend_from_slice(&[base, base + 1, base + 2]);
                } else {
                    indices.extend_from_slice(&[base, base + 2, base + 1]);
                }
                continue;
            }

            // Check whether standard apex fan `(0, k, k+1)` produces well-conditioned `f32`
            // triangles aligned with `normal_vec3`; if a collinear boundary vertex exists on an
            // `m >= 4` polygon, use an interior centroid fan `(center, k, k+1)` so every boundary
            // edge is preserved with positive outward area.
            let mut apex_clean = true;
            let p0 = local_positions[0];
            for k in 1..(m - 1) {
                let e1 = local_positions[k] - p0;
                let e2 = local_positions[k + 1] - p0;
                let cr = e1.cross(e2);
                let sin_guard = 1e-4 * e1.length_squared() * e2.length_squared();
                if cr.dot(normal_vec3) <= 0.0 || cr.length_squared() <= sin_guard.max(1e-14) {
                    apex_clean = false;
                    break;
                }
            }

            let base = vertices.len() as u16;
            for (&pos, &uv) in local_positions.iter().zip(&face.loop_uvs).take(m) {
                vertices.push(Vertex::new(pos.to_array(), normal_arr, uv.to_array()));
            }

            if apex_clean {
                for k in 1..(m as u16 - 1) {
                    indices.extend_from_slice(&[base, base + k, base + k + 1]);
                }
            } else {
                let inv_m = 1.0 / (m as f64);
                let mut c_pos = DVec3::ZERO;
                let mut c_uv = Vec2::ZERO;
                for k in 0..m {
                    c_pos += self.verts[face.loop_verts[k]];
                    c_uv += face.loop_uvs[k];
                }
                c_pos *= inv_m;
                c_uv *= inv_m as f32;
                let center_local = (c_pos - centroid_d).as_vec3();
                let center_idx = vertices.len() as u16;
                vertices.push(Vertex::new(
                    center_local.to_array(),
                    normal_arr,
                    c_uv.to_array(),
                ));
                for k in 0..m {
                    let next_k = (k + 1) % m;
                    let cr = (local_positions[k] - center_local)
                        .cross(local_positions[next_k] - center_local);
                    if cr.length_squared() <= 1e-15 {
                        continue;
                    }
                    if cr.dot(normal_vec3) >= 0.0 {
                        indices.extend_from_slice(&[
                            center_idx,
                            base + k as u16,
                            base + next_k as u16,
                        ]);
                    } else {
                        indices.extend_from_slice(&[
                            center_idx,
                            base + next_k as u16,
                            base + k as u16,
                        ]);
                    }
                }
            }
        }

        if indices.len() < 12 {
            return None;
        }

        let shard = FractureShard {
            mesh: MeshData::new(vertices, indices),
            centroid,
            volume: total_vol as f32,
            half_extents,
            local_bounds,
            is_exterior,
        };
        Some((shard, contacts))
    }
}

#[inline]
fn push_unique_corner(verts: &mut Vec<usize>, uvs: &mut Vec<Vec2>, idx: usize, uv: Vec2) {
    if verts.last().copied() != Some(idx) {
        verts.push(idx);
        uvs.push(uv);
    }
}

fn dedup_face_loop(verts: &mut Vec<usize>, uvs: &mut Vec<Vec2>) {
    if verts.is_empty() {
        return;
    }
    let mut w = 1_usize;
    for r in 1..verts.len() {
        if verts[r] != verts[w - 1] {
            verts[w] = verts[r];
            uvs[w] = uvs[r];
            w += 1;
        }
    }
    verts.truncate(w);
    uvs.truncate(w);
    while verts.len() >= 2 && verts.first() == verts.last() {
        verts.pop();
        uvs.pop();
    }
}

/// Reconstructs the exact CCW cap polygon loop from unmatched directed boundary edges of the
/// clipped faces, falling back to planar angular sort if needed.
fn build_cap_loop(verts: &[DVec3], faces: &[ClipFace], plane_normal: DVec3) -> Option<Vec<usize>> {
    let mut edge_set = BTreeSet::new();
    for face in faces {
        let n = face.loop_verts.len();
        for k in 0..n {
            let u = face.loop_verts[k];
            let v = face.loop_verts[(k + 1) % n];
            if u != v {
                edge_set.insert((u, v));
            }
        }
    }

    // Every directed edge `(u, v)` without twin `(v, u)` requires `(v -> u)` on the cap face.
    let mut next_map: BTreeMap<usize, usize> = BTreeMap::new();
    let mut boundary_verts: BTreeSet<usize> = BTreeSet::new();
    let mut clean_degrees = true;
    for &(u, v) in &edge_set {
        if !edge_set.contains(&(v, u)) {
            boundary_verts.insert(u);
            boundary_verts.insert(v);
            if next_map.insert(v, u).is_some() {
                clean_degrees = false;
            }
        }
    }

    if boundary_verts.len() < 3 {
        return None;
    }

    if clean_degrees
        && next_map.len() == boundary_verts.len()
        && let Some(&start) = boundary_verts.iter().next()
    {
        let mut cycle = Vec::with_capacity(next_map.len());
        let mut curr = start;
        for _ in 0..next_map.len() {
            cycle.push(curr);
            let Some(&nxt) = next_map.get(&curr) else {
                break;
            };
            curr = nxt;
            if curr == start {
                break;
            }
        }
        if curr == start && cycle.len() == next_map.len() && cycle.len() >= 3 {
            // Verify CCW orientation around `plane_normal`.
            if signed_polygon_area_normal(verts, &cycle, plane_normal) < 0.0 {
                cycle.reverse();
            }
            return Some(cycle);
        }
    }

    // Defensive angular-sort fallback in `(tu, tv)` plane.
    let (tu, tv) = plane_tangent_basis(plane_normal);
    let mut center = DVec3::ZERO;
    for &vi in &boundary_verts {
        center += verts[vi];
    }
    center /= boundary_verts.len() as f64;

    let mut ordered: Vec<(f64, usize)> = boundary_verts
        .into_iter()
        .map(|vi| {
            let rel = verts[vi] - center;
            let angle = rel.dot(tv).atan2(rel.dot(tu));
            (angle, vi)
        })
        .collect();
    ordered.sort_by(|a, b| a.0.total_cmp(&b.0));
    let cycle: Vec<usize> = ordered.into_iter().map(|(_, vi)| vi).collect();
    (cycle.len() >= 3).then_some(cycle)
}

#[inline]
fn plane_tangent_basis(normal: DVec3) -> (DVec3, DVec3) {
    let ref_axis = if normal.y.abs() < 0.9 {
        DVec3::Y
    } else {
        DVec3::X
    };
    let tu = ref_axis.cross(normal).normalize_or(DVec3::X);
    let tv = normal.cross(tu).normalize_or(DVec3::Z);
    (tu, tv)
}

fn project_planar_uvs(
    verts: &[DVec3],
    loop_verts: &[usize],
    normal: DVec3,
    uv_scale: f32,
) -> Vec<Vec2> {
    let (tu, tv) = plane_tangent_basis(normal);
    let scale = f64::from(if uv_scale.is_finite() && uv_scale > 0.0 {
        uv_scale
    } else {
        1.0
    });
    let mut min_u = f64::INFINITY;
    let mut min_v = f64::INFINITY;
    let mut raw = Vec::with_capacity(loop_verts.len());
    for &vi in loop_verts {
        let p = verts[vi];
        let u = p.dot(tu);
        let v = p.dot(tv);
        min_u = min_u.min(u);
        min_v = min_v.min(v);
        raw.push((u, v));
    }
    raw.into_iter()
        .map(|(u, v)| Vec2::new(((u - min_u) * scale) as f32, ((v - min_v) * scale) as f32))
        .collect()
}

fn signed_polygon_area_normal(verts: &[DVec3], loop_verts: &[usize], normal: DVec3) -> f64 {
    if loop_verts.len() < 3 {
        return 0.0;
    }
    let p0 = verts[loop_verts[0]];
    let mut cross_sum = DVec3::ZERO;
    for pair in loop_verts[1..].windows(2) {
        let p1 = verts[pair[0]];
        let p2 = verts[pair[1]];
        cross_sum += (p1 - p0).cross(p2 - p0);
    }
    0.5 * cross_sum.dot(normal)
}

fn polygon_area_and_centroid(verts: &[DVec3], loop_verts: &[usize]) -> (f64, DVec3) {
    if loop_verts.len() < 3 {
        return (0.0, DVec3::ZERO);
    }
    let p0 = verts[loop_verts[0]];
    let mut area_sum = 0.0_f64;
    let mut centroid_sum = DVec3::ZERO;
    for pair in loop_verts[1..].windows(2) {
        let p1 = verts[pair[0]];
        let p2 = verts[pair[1]];
        let tri_area = 0.5 * (p1 - p0).cross(p2 - p0).length();
        area_sum += tri_area;
        centroid_sum += tri_area * ((p0 + p1 + p2) / 3.0);
    }
    if area_sum <= 1e-16 {
        (0.0, p0)
    } else {
        (area_sum, centroid_sum / area_sum)
    }
}
