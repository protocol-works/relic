//! Linear-speed post-transform vertex-cache index optimization (Forsyth 2006).
//!
//! Reorders a triangle list's index buffer to maximize GPU post-transform vertex cache reuse
//! (minimizing Average Cache Miss Ratio, ACMR) without modifying vertex attributes or triangle
//! winding. All operations are deterministic, allocation-bounded, and 100% safe Rust.

/// Default post-transform LRU vertex cache size modeled by Forsyth's heuristic.
pub const FORSYTH_CACHE_SIZE: usize = 32;

const CACHE_DECAY_POWER: f32 = 1.5;
const LAST_TRI_SCORE: f32 = 0.75;
const VALENCE_BOOST_SCALE: f32 = 2.0;
const VALENCE_BOOST_POWER: f32 = 0.5;
const VALENCE_TABLE_LEN: usize = 64;
const NOT_IN_CACHE: i8 = -1;

/// Precomputed Forsyth cache-position and valence scoring tables.
struct ScoreTables {
    cache: [f32; FORSYTH_CACHE_SIZE],
    valence: [f32; VALENCE_TABLE_LEN],
}

impl ScoreTables {
    fn new() -> Self {
        let mut cache = [0.0_f32; FORSYTH_CACHE_SIZE];
        let mut pos = 0;
        while pos < FORSYTH_CACHE_SIZE {
            cache[pos] = if pos < 3 {
                LAST_TRI_SCORE
            } else {
                let scaler = 1.0 / (FORSYTH_CACHE_SIZE - 3) as f32;
                let s = (1.0 - (pos - 3) as f32 * scaler).max(0.0);
                s.powf(CACHE_DECAY_POWER)
            };
            pos += 1;
        }

        let mut valence = [0.0_f32; VALENCE_TABLE_LEN];
        let mut v = 1;
        while v < VALENCE_TABLE_LEN {
            valence[v] = VALENCE_BOOST_SCALE * (v as f32).powf(-VALENCE_BOOST_POWER);
            v += 1;
        }

        Self { cache, valence }
    }

    #[inline]
    fn vertex_score(&self, cache_pos: i8, active_tris: u32) -> f32 {
        if active_tris == 0 {
            return -1.0;
        }
        let mut score = if cache_pos < 0 {
            0.0
        } else {
            self.cache[cache_pos as usize]
        };
        let v = active_tris as usize;
        score += if v < VALENCE_TABLE_LEN {
            self.valence[v]
        } else {
            VALENCE_BOOST_SCALE * (active_tris as f32).powf(-VALENCE_BOOST_POWER)
        };
        score
    }
}

/// Reorders triangle list `indices` in place using Tom Forsyth's linear-speed vertex-cache
/// optimization algorithm to minimize post-transform vertex cache misses (ACMR).
///
/// * Preserves the exact multiset of triangles and each triangle's vertex winding order.
/// * Leaves meshes with fewer than 2 triangles unchanged.
/// * Safely expands the internal vertex table if any index exceeds `vertex_count`.
pub fn optimize_vertex_cache_indices(indices: &mut [u16], vertex_count: usize) {
    let tri_count = indices.len() / 3;
    if tri_count < 2 {
        return;
    }
    let used_len = tri_count * 3;
    let max_idx = indices[..used_len]
        .iter()
        .copied()
        .map(usize::from)
        .max()
        .unwrap_or(0);
    let v_count = vertex_count.max(max_idx + 1);
    if v_count == 0 {
        return;
    }

    // Pass 1: count incident triangles per vertex.
    let mut active_tris = vec![0_u32; v_count];
    for &idx in &indices[..used_len] {
        active_tris[usize::from(idx)] += 1;
    }

    // Prefix sum into CSR adjacency offsets.
    let mut adj_offsets = Vec::with_capacity(v_count + 1);
    let mut total_adj = 0_u32;
    for &deg in &active_tris {
        adj_offsets.push(total_adj);
        total_adj += deg;
    }
    adj_offsets.push(total_adj);

    // Pass 2: populate CSR triangle adjacency list.
    let mut adj_tris = vec![0_u32; total_adj as usize];
    let mut write_cursor = adj_offsets[..v_count].to_vec();
    for t in 0..tri_count {
        let base = t * 3;
        for k in 0..3 {
            let v = usize::from(indices[base + k]);
            let slot = write_cursor[v] as usize;
            adj_tris[slot] = t as u32;
            write_cursor[v] += 1;
        }
    }

    let tables = ScoreTables::new();
    let mut cache_pos = vec![NOT_IN_CACHE; v_count];
    let mut vert_score = vec![0.0_f32; v_count];
    for v in 0..v_count {
        vert_score[v] = tables.vertex_score(NOT_IN_CACHE, active_tris[v]);
    }

    let mut tri_score = vec![0.0_f32; tri_count];
    let mut best_tri = 0_usize;
    let mut best_score = f32::NEG_INFINITY;
    for (t, score_slot) in tri_score.iter_mut().enumerate().take(tri_count) {
        let base = t * 3;
        let s = vert_score[usize::from(indices[base])]
            + vert_score[usize::from(indices[base + 1])]
            + vert_score[usize::from(indices[base + 2])];
        *score_slot = s;
        if s > best_score {
            best_score = s;
            best_tri = t;
        }
    }

    let mut tri_added = vec![false; tri_count];
    let mut out = Vec::with_capacity(used_len);
    let mut cache = [0_u32; FORSYTH_CACHE_SIZE + 3];
    let mut cache_len = 0_usize;
    let mut scan_cursor = 0_usize;

    for _ in 0..tri_count {
        // If no cached candidate was found, scan forward for the next unadded triangle.
        if best_tri >= tri_count || tri_added[best_tri] {
            let mut found = None;
            let mut found_score = f32::NEG_INFINITY;
            while scan_cursor < tri_count && tri_added[scan_cursor] {
                scan_cursor += 1;
            }
            // Pick the highest-scoring unadded triangle in a bounded window from scan_cursor
            // so the algorithm stays strictly O(T) even on disconnected components.
            let window_end = (scan_cursor + 64).min(tri_count);
            for t in scan_cursor..window_end {
                if !tri_added[t] && tri_score[t] > found_score {
                    found_score = tri_score[t];
                    found = Some(t);
                }
            }
            match found {
                Some(t) => best_tri = t,
                None => break,
            }
        }

        tri_added[best_tri] = true;
        let base = best_tri * 3;
        let tri_verts = [indices[base], indices[base + 1], indices[base + 2]];
        out.extend_from_slice(&tri_verts);

        // Update vertex active lists and push the triangle's vertices to the front of the LRU cache.
        for &idx_u16 in &tri_verts {
            let v = usize::from(idx_u16);
            let start = adj_offsets[v] as usize;
            let active = active_tris[v] as usize;
            if active > 0 {
                // Remove one occurrence of `best_tri` from v's active adjacency slice.
                let last_pos = start + active - 1;
                for pos in start..=last_pos {
                    if adj_tris[pos] == best_tri as u32 {
                        adj_tris[pos] = adj_tris[last_pos];
                        break;
                    }
                }
                active_tris[v] -= 1;
            }

            // Move `v` to slot 0 of the LRU cache.
            let existing = cache_pos[v];
            let shift_end = if existing >= 0 {
                existing as usize
            } else {
                let end = cache_len;
                cache_len += 1;
                end
            };
            for slot in (1..=shift_end).rev() {
                let moved = cache[slot - 1];
                cache[slot] = moved;
                cache_pos[moved as usize] = slot as i8;
            }
            cache[0] = v as u32;
            cache_pos[v] = 0;
        }

        // Recompute scores for every vertex in the cache (including up to 3 evicted tail entries)
        // and select the best adjacent triangle for the next iteration.
        let mut next_best_tri = usize::MAX;
        let mut next_best_score = f32::NEG_INFINITY;
        for (slot, &cached_v) in cache.iter().enumerate().take(cache_len) {
            let v = cached_v as usize;
            let pos = if slot < FORSYTH_CACHE_SIZE {
                slot as i8
            } else {
                NOT_IN_CACHE
            };
            cache_pos[v] = pos;

            let new_score = tables.vertex_score(pos, active_tris[v]);
            let delta = new_score - vert_score[v];
            vert_score[v] = new_score;

            let start = adj_offsets[v] as usize;
            let end = start + active_tris[v] as usize;
            for &t_u32 in &adj_tris[start..end] {
                let t = t_u32 as usize;
                let s = tri_score[t] + delta;
                tri_score[t] = s;
                if s > next_best_score {
                    next_best_score = s;
                    next_best_tri = t;
                }
            }
        }
        cache_len = cache_len.min(FORSYTH_CACHE_SIZE);
        best_tri = next_best_tri;
    }

    if out.len() == used_len {
        indices[..used_len].copy_from_slice(&out);
    }
}

/// Computes the Average Cache Miss Ratio (ACMR) of triangle list `indices` against a FIFO
/// post-transform vertex cache of `cache_size` entries.
///
/// Lower is better (`3.0` is worst-case with zero reuse; well-optimized closed meshes approach
/// `~0.6–0.8`). Returns `0.0` for empty meshes or `cache_size == 0`.
pub fn compute_acmr(indices: &[u16], cache_size: usize) -> f32 {
    let tri_count = indices.len() / 3;
    if tri_count == 0 || cache_size == 0 {
        return 0.0;
    }
    let mut cache: Vec<u16> = Vec::with_capacity(cache_size);
    let mut head = 0_usize;
    let mut misses = 0_usize;
    for &idx in &indices[..tri_count * 3] {
        if !cache.contains(&idx) {
            misses += 1;
            if cache.len() < cache_size {
                cache.push(idx);
            } else {
                cache[head] = idx;
                head = (head + 1) % cache_size;
            }
        }
    }
    misses as f32 / tri_count as f32
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::{MeshData, Vertex};

    fn triangle_multiset(indices: &[u16]) -> Vec<[u16; 3]> {
        let mut tris: Vec<[u16; 3]> = indices.as_chunks::<3>().0.to_vec();
        tris.sort_unstable();
        tris
    }

    /// Builds a `n × n` grid mesh with deliberately cache-hostile (column-striped / strided)
    /// triangle ordering.
    fn scrambled_grid(n: u16) -> MeshData {
        let mut vertices = Vec::with_capacity(usize::from(n + 1) * usize::from(n + 1));
        for z in 0..=n {
            for x in 0..=n {
                vertices.push(Vertex::new(
                    [f32::from(x), 0.0, f32::from(z)],
                    [0.0, 1.0, 0.0],
                    [f32::from(x) / f32::from(n), f32::from(z) / f32::from(n)],
                ));
            }
        }
        let stride = n + 1;
        let mut tris: Vec<[u16; 3]> = Vec::with_capacity(usize::from(n) * usize::from(n) * 2);
        for z in 0..n {
            for x in 0..n {
                let a = z * stride + x;
                let b = a + 1;
                let c = a + stride;
                let d = c + 1;
                tris.push([a, c, b]);
                tris.push([b, c, d]);
            }
        }
        // Deterministically scramble triangle order with a coprime stride.
        let count = tris.len();
        let mut indices = Vec::with_capacity(count * 3);
        let mut idx = 0_usize;
        let step = 37_usize;
        for _ in 0..count {
            indices.extend_from_slice(&tris[idx]);
            idx = (idx + step) % count;
        }
        MeshData::new(vertices, indices)
    }

    #[test]
    fn forsyth_preserves_triangles_and_strictly_improves_acmr_on_grid() {
        let mut mesh = scrambled_grid(32);
        let before_tris = triangle_multiset(&mesh.indices);
        let acmr_before = compute_acmr(&mesh.indices, 16);

        mesh.optimize_vertex_cache();

        let after_tris = triangle_multiset(&mesh.indices);
        let acmr_after = compute_acmr(&mesh.indices, 16);
        println!("ACMR grid(32x32): {acmr_before:.3} -> {acmr_after:.3}");

        assert_eq!(
            before_tris, after_tris,
            "triangle multiset and winding must be preserved"
        );
        assert!(
            acmr_after < acmr_before * 0.5,
            "expected large ACMR reduction on scrambled grid: before={acmr_before:.3}, after={acmr_after:.3}"
        );
        assert!(
            acmr_after < 1.0,
            "expected optimized grid ACMR < 1.0, got {acmr_after:.3}"
        );
    }

    #[test]
    fn forsyth_improves_acmr_on_sphere_mesh() {
        let mut sphere = MeshData::unit_sphere(24, 32);
        let before_tris = triangle_multiset(&sphere.indices);
        let acmr_before = sphere.vertex_cache_acmr(16);

        sphere.optimize_vertex_cache();

        let after_tris = triangle_multiset(&sphere.indices);
        let acmr_after = sphere.vertex_cache_acmr(16);
        println!("ACMR sphere(24x32): {acmr_before:.3} -> {acmr_after:.3}");

        assert_eq!(before_tris, after_tris);
        assert!(
            acmr_after < acmr_before,
            "expected strictly improved ACMR on sphere: before={acmr_before:.3}, after={acmr_after:.3}"
        );
    }

    /// Builds a subdivided icosphere with scrambled triangle order.
    fn scrambled_icosphere(subdivisions: u32) -> MeshData {
        use glam::Vec3;
        use std::collections::HashMap;

        let phi = (1.0 + 5.0_f32.sqrt()) * 0.5;
        let mut verts = vec![
            Vec3::new(-1.0, phi, 0.0).normalize(),
            Vec3::new(1.0, phi, 0.0).normalize(),
            Vec3::new(-1.0, -phi, 0.0).normalize(),
            Vec3::new(1.0, -phi, 0.0).normalize(),
            Vec3::new(0.0, -1.0, phi).normalize(),
            Vec3::new(0.0, 1.0, phi).normalize(),
            Vec3::new(0.0, -1.0, -phi).normalize(),
            Vec3::new(0.0, 1.0, -phi).normalize(),
            Vec3::new(phi, 0.0, -1.0).normalize(),
            Vec3::new(phi, 0.0, 1.0).normalize(),
            Vec3::new(-phi, 0.0, -1.0).normalize(),
            Vec3::new(-phi, 0.0, 1.0).normalize(),
        ];
        let mut tris: Vec<[u16; 3]> = vec![
            [0, 11, 5],
            [0, 5, 1],
            [0, 1, 7],
            [0, 7, 10],
            [0, 10, 11],
            [1, 5, 9],
            [5, 11, 4],
            [11, 10, 2],
            [10, 7, 6],
            [7, 1, 8],
            [3, 9, 4],
            [3, 4, 2],
            [3, 2, 6],
            [3, 6, 8],
            [3, 8, 9],
            [4, 9, 5],
            [2, 4, 11],
            [6, 2, 10],
            [8, 6, 7],
            [9, 8, 1],
        ];
        for _ in 0..subdivisions {
            let mut midpoints: HashMap<(u16, u16), u16> = HashMap::new();
            let mut next_tris = Vec::with_capacity(tris.len() * 4);
            let mut midpoint = |a: u16, b: u16, verts: &mut Vec<Vec3>| -> u16 {
                let key = if a < b { (a, b) } else { (b, a) };
                *midpoints.entry(key).or_insert_with(|| {
                    let m = (verts[usize::from(a)] + verts[usize::from(b)]).normalize();
                    let idx = verts.len() as u16;
                    verts.push(m);
                    idx
                })
            };
            for [a, b, c] in tris {
                let ab = midpoint(a, b, &mut verts);
                let bc = midpoint(b, c, &mut verts);
                let ca = midpoint(c, a, &mut verts);
                next_tris.push([a, ab, ca]);
                next_tris.push([b, bc, ab]);
                next_tris.push([c, ca, bc]);
                next_tris.push([ab, bc, ca]);
            }
            tris = next_tris;
        }
        let vertices = verts
            .into_iter()
            .map(|p| Vertex::new(p.to_array(), p.to_array(), [0.0, 0.0]))
            .collect();
        let count = tris.len();
        let mut indices = Vec::with_capacity(count * 3);
        let mut idx = 0_usize;
        let step = 41_usize;
        for _ in 0..count {
            indices.extend_from_slice(&tris[idx]);
            idx = (idx + step) % count;
        }
        MeshData::new(vertices, indices)
    }

    #[test]
    fn forsyth_improves_acmr_on_icosphere_and_cylinder_and_is_deterministic() {
        let mut ico = scrambled_icosphere(3);
        let ico_tris_before = triangle_multiset(&ico.indices);
        let ico_acmr_before = ico.vertex_cache_acmr(16);
        let mut ico_clone = ico.clone();
        ico.optimize_vertex_cache();
        ico_clone.optimize_vertex_cache();
        let ico_acmr_after = ico.vertex_cache_acmr(16);
        println!("ACMR icosphere(subdiv=3): {ico_acmr_before:.3} -> {ico_acmr_after:.3}");
        assert_eq!(ico_tris_before, triangle_multiset(&ico.indices));
        assert_eq!(ico.indices, ico_clone.indices, "must be deterministic");
        assert!(
            ico_acmr_after < ico_acmr_before * 0.5,
            "expected large ACMR reduction on icosphere: before={ico_acmr_before:.3}, after={ico_acmr_after:.3}"
        );
        assert!(
            ico_acmr_after < 0.85,
            "expected optimized icosphere ACMR < 0.85, got {ico_acmr_after:.3}"
        );

        let mut cyl = crate::geometry::cylinder_mesh(0.5, 0.5, 2.0, 48, false);
        let cyl_tris_before = triangle_multiset(&cyl.indices);
        let cyl_acmr_before = cyl.vertex_cache_acmr(16);
        cyl.optimize_vertex_cache();
        let cyl_acmr_after = cyl.vertex_cache_acmr(16);
        assert_eq!(cyl_tris_before, triangle_multiset(&cyl.indices));
        assert!(
            cyl_acmr_after <= cyl_acmr_before,
            "expected non-regressing ACMR on cylinder: before={cyl_acmr_before:.3}, after={cyl_acmr_after:.3}"
        );

        // Scrambled cylinder indices should see a large ACMR reduction.
        let mut cyl_tris: Vec<[u16; 3]> = cyl.indices.as_chunks::<3>().0.to_vec();
        let n = cyl_tris.len();
        let mut scrambled = Vec::with_capacity(n * 3);
        let mut cur = 0_usize;
        for _ in 0..n {
            scrambled.extend_from_slice(&cyl_tris[cur]);
            cur = (cur + 29) % n;
        }
        cyl_tris.sort_unstable();
        cyl.indices = scrambled;
        let cyl_scram_before = cyl.vertex_cache_acmr(16);
        cyl.optimize_vertex_cache();
        let cyl_scram_after = cyl.vertex_cache_acmr(16);
        println!("ACMR cylinder(48, scrambled): {cyl_scram_before:.3} -> {cyl_scram_after:.3}");
        assert_eq!(cyl_tris, triangle_multiset(&cyl.indices));
        assert!(
            cyl_scram_after < cyl_scram_before * 0.65,
            "expected large ACMR reduction on scrambled cylinder: before={cyl_scram_before:.3}, after={cyl_scram_after:.3}"
        );
    }

    #[test]
    fn forsyth_handles_empty_and_single_triangle_meshes() {
        let mut empty = MeshData::default();
        empty.optimize_vertex_cache();
        assert!(empty.indices.is_empty());

        let mut single = MeshData::new(
            vec![
                Vertex::new([0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0]),
                Vertex::new([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0]),
                Vertex::new([0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [0.0, 1.0]),
            ],
            vec![0, 1, 2],
        );
        single.optimize_vertex_cache();
        assert_eq!(single.indices, vec![0, 1, 2]);
    }
}
