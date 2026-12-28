//! Spatial meshlet clustering, tight bounding spheres, and geometric face-normal cones.

use glam::Vec3;

use crate::geometry::Vertex;
use crate::mesh_opt::optimize_vertex_cache_indices;

use super::{MAX_MESHLET_TRIANGLES, MAX_MESHLET_VERTICES};

/// Intermediate self-contained meshlet cluster produced by [`build_clusters`].
#[derive(Clone, Debug)]
pub(super) struct RawCluster {
    pub vertices: Vec<Vertex>,
    pub tris: Vec<[u8; 3]>,
    pub bound_center: [f32; 3],
    pub bound_radius: f32,
    pub cone_axis: [f32; 3],
    pub cone_cutoff: f32,
}

/// Canonicalizes `f32` bit representation so `-0.0` and `+0.0` compare and hash identically.
#[inline]
pub(super) fn canonical_f32_bits(v: f32) -> u32 {
    if v == 0.0 { 0 } else { v.to_bits() }
}

/// Canonical 3D position key used for topological adjacency across UV/normal seams.
#[inline]
pub(super) fn pos_key(pos: [f32; 3]) -> [u32; 3] {
    [
        canonical_f32_bits(pos[0]),
        canonical_f32_bits(pos[1]),
        canonical_f32_bits(pos[2]),
    ]
}

/// Canonical full vertex attribute key `(pos, normal, uv)`.
#[inline]
pub(super) fn vertex_key(v: &Vertex) -> [u32; 8] {
    [
        canonical_f32_bits(v.pos[0]),
        canonical_f32_bits(v.pos[1]),
        canonical_f32_bits(v.pos[2]),
        canonical_f32_bits(v.normal[0]),
        canonical_f32_bits(v.normal[1]),
        canonical_f32_bits(v.normal[2]),
        canonical_f32_bits(v.uv[0]),
        canonical_f32_bits(v.uv[1]),
    ]
}

/// Recursively partitions `tri_order` along the longest centroid AABB axis so triangles are
/// pre-ordered along a 3D spatial locality curve.
fn spatial_sort_triangles(tri_order: &mut [u32], centroids: &[Vec3]) {
    if tri_order.len() <= 32 {
        return;
    }
    let mut lo = Vec3::splat(f32::INFINITY);
    let mut hi = Vec3::splat(f32::NEG_INFINITY);
    for &t in tri_order.iter() {
        let c = centroids[t as usize];
        lo = lo.min(c);
        hi = hi.max(c);
    }
    let ext = hi - lo;
    let axis = if ext.x >= ext.y && ext.x >= ext.z {
        0
    } else if ext.y >= ext.z {
        1
    } else {
        2
    };
    if ext[axis] <= 1e-7 {
        return;
    }
    let mid = tri_order.len() / 2;
    tri_order.select_nth_unstable_by(mid, |&a, &b| {
        centroids[a as usize][axis].total_cmp(&centroids[b as usize][axis])
    });
    let (left, right) = tri_order.split_at_mut(mid);
    spatial_sort_triangles(left, centroids);
    spatial_sort_triangles(right, centroids);
}

/// Splits an indexed triangle list into compact `<= 64`-vertex, `<= 124`-triangle [`RawCluster`]s
/// with Forsyth-optimized local indices, tight bounding spheres, and geometric normal cones.
pub(super) fn build_clusters(
    vertices: &[Vertex],
    tris: &[[u32; 3]],
    pos_ids: &[u32],
    num_pos_ids: usize,
) -> Vec<RawCluster> {
    let tri_count = tris.len();
    if tri_count == 0 || vertices.is_empty() || num_pos_ids == 0 {
        return Vec::new();
    }

    let mut centroids = Vec::with_capacity(tri_count);
    let mut normals = Vec::with_capacity(tri_count);
    let mut global_lo = Vec3::splat(f32::INFINITY);
    let mut global_hi = Vec3::splat(f32::NEG_INFINITY);

    for &[i0, i1, i2] in tris {
        let p0 = Vec3::from(vertices[i0 as usize].pos);
        let p1 = Vec3::from(vertices[i1 as usize].pos);
        let p2 = Vec3::from(vertices[i2 as usize].pos);
        let c = (p0 + p1 + p2) * (1.0 / 3.0);
        global_lo = global_lo.min(c);
        global_hi = global_hi.max(c);
        centroids.push(c);
        let n = (p1 - p0).cross(p2 - p0).normalize_or_zero();
        normals.push(n);
    }

    let diag = (global_hi - global_lo).length().max(1e-4);
    let inv_diag = 1.0 / diag;

    let mut spatial_order: Vec<u32> = (0..tri_count as u32).collect();
    spatial_sort_triangles(&mut spatial_order, &centroids);

    // Build CSR adjacency from canonical `pos_id` -> incident triangles.
    let mut pos_deg = vec![0_u32; num_pos_ids];
    for &[i0, i1, i2] in tris {
        pos_deg[pos_ids[i0 as usize] as usize] += 1;
        pos_deg[pos_ids[i1 as usize] as usize] += 1;
        pos_deg[pos_ids[i2 as usize] as usize] += 1;
    }
    let mut adj_offsets = Vec::with_capacity(num_pos_ids + 1);
    let mut total_adj = 0_u32;
    for &d in &pos_deg {
        adj_offsets.push(total_adj);
        total_adj += d;
    }
    adj_offsets.push(total_adj);

    let mut adj_tris = vec![0_u32; total_adj as usize];
    let mut cursor = adj_offsets[..num_pos_ids].to_vec();
    // Insert in `spatial_order` so adjacency scans naturally prefer spatially coherent neighbors.
    for &t in &spatial_order {
        let [i0, i1, i2] = tris[t as usize];
        for v in [i0, i1, i2] {
            let pid = pos_ids[v as usize] as usize;
            let slot = cursor[pid] as usize;
            adj_tris[slot] = t;
            cursor[pid] += 1;
        }
    }

    let mut emitted = vec![false; tri_count];
    let mut vert_to_local = vec![u8::MAX; vertices.len()];
    let mut pos_in_cluster_epoch = vec![0_u32; num_pos_ids];
    let mut frontier_epoch = vec![0_u32; tri_count];
    let mut epoch = 0_u32;
    let mut scan_idx = 0_usize;

    let mut clusters = Vec::with_capacity(tri_count.div_ceil(96));
    let mut used_global_verts = Vec::with_capacity(MAX_MESHLET_VERTICES);
    let mut local_tris = Vec::with_capacity(MAX_MESHLET_TRIANGLES);
    let mut frontier = Vec::with_capacity(256);

    while scan_idx < tri_count {
        while scan_idx < tri_count && emitted[spatial_order[scan_idx] as usize] {
            scan_idx += 1;
        }
        if scan_idx >= tri_count {
            break;
        }

        epoch = epoch.wrapping_add(1).max(1);
        used_global_verts.clear();
        local_tris.clear();
        frontier.clear();

        let seed_t = spatial_order[scan_idx] as usize;
        let mut center_sum = Vec3::ZERO;
        let mut normal_sum = Vec3::ZERO;

        // Helper closure state: add one triangle to the active cluster.
        let mut next_tri = Some(seed_t);
        while let Some(t_idx) = next_tri {
            emitted[t_idx] = true;
            center_sum += centroids[t_idx];
            normal_sum += normals[t_idx];

            let [g0, g1, g2] = tris[t_idx];
            let mut lt = [0_u8; 3];
            for (k, g) in [g0, g1, g2].into_iter().enumerate() {
                let gi = g as usize;
                let mut loc = vert_to_local[gi];
                if loc == u8::MAX {
                    loc = used_global_verts.len() as u8;
                    vert_to_local[gi] = loc;
                    used_global_verts.push(g);

                    let pid = pos_ids[gi] as usize;
                    if pos_in_cluster_epoch[pid] != epoch {
                        pos_in_cluster_epoch[pid] = epoch;
                        let start = adj_offsets[pid] as usize;
                        let end = adj_offsets[pid + 1] as usize;
                        for &cand_u32 in &adj_tris[start..end] {
                            let cand = cand_u32 as usize;
                            if !emitted[cand] && frontier_epoch[cand] != epoch {
                                frontier_epoch[cand] = epoch;
                                frontier.push(cand_u32);
                            }
                        }
                    }
                }
                lt[k] = loc;
            }
            local_tris.push(lt);

            if local_tris.len() >= MAX_MESHLET_TRIANGLES {
                break;
            }

            // Pick best adjacent triangle from `frontier` that fits within 64 unique vertices.
            let cluster_center = center_sum / (local_tris.len() as f32);
            let cluster_dir = normal_sum.normalize_or_zero();
            let cur_v_len = used_global_verts.len();

            let mut best_cand: Option<usize> = None;
            let mut best_score = f32::NEG_INFINITY;
            let mut f_idx = 0_usize;
            while f_idx < frontier.len() {
                let cand = frontier[f_idx] as usize;
                if emitted[cand] {
                    frontier.swap_remove(f_idx);
                    continue;
                }
                let [c0, c1, c2] = tris[cand];
                let mut new_verts = 0_usize;
                if vert_to_local[c0 as usize] == u8::MAX {
                    new_verts += 1;
                }
                if c1 != c0 && vert_to_local[c1 as usize] == u8::MAX {
                    new_verts += 1;
                }
                if c2 != c0 && c2 != c1 && vert_to_local[c2 as usize] == u8::MAX {
                    new_verts += 1;
                }

                if cur_v_len + new_verts <= MAX_MESHLET_VERTICES {
                    let mut shared_pos = 0_u32;
                    for cv in [c0, c1, c2] {
                        if pos_in_cluster_epoch[pos_ids[cv as usize] as usize] == epoch {
                            shared_pos += 1;
                        }
                    }
                    let dist_norm = centroids[cand].distance(cluster_center) * inv_diag;
                    let normal_align = normals[cand].dot(cluster_dir);
                    let score = (shared_pos as f32) * 2.2 - (new_verts as f32) * 0.65
                        + normal_align * 0.55
                        - dist_norm * 3.0;
                    if score > best_score {
                        best_score = score;
                        best_cand = Some(cand);
                    }
                }
                f_idx += 1;
            }
            next_tri = best_cand;
        }

        // Reset `vert_to_local` in O(cluster_vertices).
        let mut cluster_verts = Vec::with_capacity(used_global_verts.len());
        for &g in &used_global_verts {
            vert_to_local[g as usize] = u8::MAX;
            cluster_verts.push(vertices[g as usize]);
        }

        // Forsyth post-transform vertex-cache ordering within the cluster.
        if local_tris.len() >= 2 {
            let mut idx16 = Vec::with_capacity(local_tris.len() * 3);
            for &[a, b, c] in &local_tris {
                idx16.push(u16::from(a));
                idx16.push(u16::from(b));
                idx16.push(u16::from(c));
            }
            optimize_vertex_cache_indices(&mut idx16, cluster_verts.len());
            for (dst, &[a, b, c]) in local_tris.iter_mut().zip(idx16.as_chunks::<3>().0) {
                *dst = [a as u8, b as u8, c as u8];
            }
        }

        let (bound_center, bound_radius) = compute_bounding_sphere(&cluster_verts);
        let (cone_axis, cone_cutoff) = compute_normal_cone(&cluster_verts, &local_tris);

        clusters.push(RawCluster {
            vertices: cluster_verts,
            tris: local_tris.clone(),
            bound_center,
            bound_radius,
            cone_axis,
            cone_cutoff,
        });
    }

    clusters
}

/// Computes a tight Ritter 2-pass bounding sphere over `vertices` with a tiny floating-point
/// containment margin.
pub(super) fn compute_bounding_sphere(vertices: &[Vertex]) -> ([f32; 3], f32) {
    let Some(first) = vertices.first() else {
        return ([0.0; 3], 0.0);
    };
    let p_first = Vec3::from(first.pos);
    let mut min_pt = [p_first; 3];
    let mut max_pt = [p_first; 3];
    for v in &vertices[1..] {
        let p = Vec3::from(v.pos);
        for axis in 0..3 {
            if p[axis] < min_pt[axis][axis] {
                min_pt[axis] = p;
            }
            if p[axis] > max_pt[axis][axis] {
                max_pt[axis] = p;
            }
        }
    }

    // Choose extremal pair with largest span.
    let mut best_a = min_pt[0];
    let mut best_b = max_pt[0];
    let mut best_d2 = best_a.distance_squared(best_b);
    for axis in 1..3 {
        let d2 = min_pt[axis].distance_squared(max_pt[axis]);
        if d2 > best_d2 {
            best_d2 = d2;
            best_a = min_pt[axis];
            best_b = max_pt[axis];
        }
    }

    let mut center = (best_a + best_b) * 0.5;
    let mut radius = best_d2.sqrt() * 0.5;

    for v in vertices {
        let p = Vec3::from(v.pos);
        let d = p.distance(center);
        if d > radius {
            let new_r = 0.5 * (radius + d);
            let shift = (new_r - radius) / d.max(1e-12);
            center += (p - center) * shift;
            radius = new_r;
        }
    }

    // Compare against AABB-center sphere and pick whichever has smaller radius.
    let aabb_lo = Vec3::new(min_pt[0].x, min_pt[1].y, min_pt[2].z);
    let aabb_hi = Vec3::new(max_pt[0].x, max_pt[1].y, max_pt[2].z);
    let aabb_center = (aabb_lo + aabb_hi) * 0.5;
    let mut aabb_r = 0.0_f32;
    for v in vertices {
        aabb_r = aabb_r.max(Vec3::from(v.pos).distance(aabb_center));
    }
    if aabb_r < radius {
        center = aabb_center;
        radius = aabb_r;
    }

    let padded_r = radius * (1.0 + 1e-5) + 1e-6;
    (center.to_array(), padded_r)
}

/// Computes a conservative geometric backface-culling cone `(cone_axis, cone_cutoff)` from the
/// cluster's counter-clockwise triangle face normals.
///
/// `cone_cutoff` equals `sin(half_angle)` in `0.0..=1.0`, where `1.0` marks a wide/degenerate cone
/// (`half_angle >= 90°`) that cannot backface-cull from any viewpoint.
pub(super) fn compute_normal_cone(vertices: &[Vertex], tris: &[[u8; 3]]) -> ([f32; 3], f32) {
    let mut face_normals = Vec::with_capacity(tris.len());
    let mut sum = Vec3::ZERO;
    for &[i0, i1, i2] in tris {
        let p0 = Vec3::from(vertices[usize::from(i0)].pos);
        let p1 = Vec3::from(vertices[usize::from(i1)].pos);
        let p2 = Vec3::from(vertices[usize::from(i2)].pos);
        let cross = (p1 - p0).cross(p2 - p0);
        let len_sq = cross.length_squared();
        if len_sq > 1e-20 {
            let n = cross * len_sq.sqrt().recip();
            sum += n;
            face_normals.push(n);
        }
    }
    if face_normals.is_empty() {
        return ([0.0, 1.0, 0.0], 1.0);
    }
    let Some(axis) = sum.try_normalize() else {
        return ([0.0, 1.0, 0.0], 1.0);
    };

    let mut min_dot = 1.0_f32;
    for &n in &face_normals {
        min_dot = min_dot.min(n.dot(axis));
    }
    if min_dot <= 1e-4 {
        return (axis.to_array(), 1.0);
    }

    // `sin(alpha) = sqrt(1 - cos^2(alpha))`, padded slightly upward for f32 conservativeness.
    let sin_alpha = (1.0 - (min_dot * min_dot).min(1.0)).max(0.0).sqrt();
    let cutoff = (sin_alpha + 1e-4).min(1.0);
    (axis.to_array(), cutoff)
}
