//! Surface weight smoothing, vertex geodesic reconstruction, and Euclidean fallback for
//! [`super::compute_geodesic_skin_weights`].

use glam::Vec3;
use relic_core::{Vertex, normalize_skin_weights};

use super::{
    BoneSegment, GeodesicBindConfig, INV_DIST_QUANT, Influences, NO_BONE, NO_INTERIOR, SkinBinding,
    Top4Slot,
};
use crate::parallel::for_each_chunk;
use crate::sdf::SdfGrid;

/// Smooths skin weights over the surface by `passes` of diffusion between mesh neighbours.
///
/// Each pass averages a vertex halfway with its neighbours and keeps the four strongest bones.
/// Creases left where one bone's territory ends widen into a bend that several bones share.
pub fn smooth_skin_weights(binding: &mut SkinBinding, indices: &[u16], passes: u32) {
    let n = binding.joints.len();
    if n == 0 || passes == 0 {
        return;
    }
    // Neighbour lists in one flat buffer; an interior edge appears once per direction.
    let edges = || {
        indices
            .as_chunks::<3>()
            .0
            .iter()
            .flat_map(|&[a, b, c]| [(a, b), (b, c), (c, a)])
    };
    let mut first = vec![0_u32; n + 1];
    for (a, _) in edges() {
        first[usize::from(a) + 1] += 1;
    }
    for i in 0..n {
        first[i + 1] += first[i];
    }
    let mut cursor = first.clone();
    let mut neighbours = vec![0_u16; first[n] as usize];
    for (a, b) in edges() {
        let slot = &mut cursor[usize::from(a)];
        neighbours[*slot as usize] = b;
        *slot += 1;
    }

    let mut now: Vec<Influences> = binding
        .joints
        .iter()
        .copied()
        .zip(binding.weights.iter().copied())
        .collect();
    let mut next = now.clone();
    const CHUNK: usize = 1024;
    for _ in 0..passes {
        for_each_chunk(&mut next, CHUNK, |at, next| {
            let mut mix: Vec<(u16, f32)> = Vec::with_capacity(64);
            for (v, slot) in (at * CHUNK..).zip(next) {
                let around = &neighbours[first[v] as usize..first[v + 1] as usize];
                if around.is_empty() {
                    *slot = now[v];
                    continue;
                }
                mix.clear();
                let mut add = |(joints, weights): &Influences, share: f32| {
                    for (&bone, &w) in joints.iter().zip(weights) {
                        if w <= 0.0 {
                            continue;
                        }
                        match mix.iter_mut().find(|(b, _)| *b == bone) {
                            Some((_, sum)) => *sum += w * share,
                            None => mix.push((bone, w * share)),
                        }
                    }
                };
                add(&now[v], 0.5);
                for &u in around {
                    add(&now[usize::from(u)], 0.5 / around.len() as f32);
                }
                *slot = strongest_four(&mut mix);
            }
        });
        std::mem::swap(&mut now, &mut next);
    }
    (binding.joints, binding.weights) = now.into_iter().unzip();
}

/// The four largest entries of `mix`, normalized; unused slots repeat the first bone.
pub(crate) fn strongest_four(mix: &mut [(u16, f32)]) -> Influences {
    mix.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    let lead = mix.first().map_or(0, |m| m.0);
    let mut joints = [lead; 4];
    let mut weights = [0.0; 4];
    for (k, &(bone, w)) in mix.iter().take(4).enumerate() {
        joints[k] = bone;
        weights[k] = w;
    }
    (joints, normalize_skin_weights(weights))
}

/// Reconstructs sub-voxel geodesic distances & `C^inf` softmax weights per surface vertex.
pub(super) fn reconstruct_vertex_weights(
    grid: &SdfGrid,
    voxel_to_in: &[u32],
    top4: &[Top4Slot],
    vertices: &[Vertex],
    vertex_cells: &[[u16; 3]],
    segments: &[BoneSegment],
    sigma: f32,
    min_w: f32,
) -> (Vec<[u16; 4]>, Vec<[f32; 4]>) {
    const CHUNK: usize = 1024;
    let mut bound: Vec<Influences> = vec![([0; 4], [0.0; 4]); vertices.len()];
    for_each_chunk(&mut bound, CHUNK, |at, bound| {
        for ((vi, vert), slot) in (at * CHUNK..).zip(&vertices[at * CHUNK..]).zip(bound) {
            *slot = vertex_influences(
                grid,
                voxel_to_in,
                top4,
                vi,
                vert,
                vertex_cells,
                segments,
                sigma,
                min_w,
            );
        }
    });
    bound.into_iter().unzip()
}

fn vertex_influences(
    grid: &SdfGrid,
    voxel_to_in: &[u32],
    top4: &[Top4Slot],
    vi: usize,
    vert: &Vertex,
    vertex_cells: &[[u16; 3]],
    segments: &[BoneSegment],
    sigma: f32,
    min_w: f32,
) -> Influences {
    let p = Vec3::from_array(vert.pos);
    let (mut cand_bones, mut cand_dists, cand_len) =
        collect_vertex_candidates(grid, voxel_to_in, top4, vi, p, vertex_cells);

    if cand_len == 0 {
        return nearest_segment_influence(p, segments);
    }

    // Sort candidates ascending by geodesic distance and pick top 4.
    let top_n = cand_len.min(4);
    for a in 0..top_n {
        for b in (a + 1)..cand_len {
            if cand_dists[b] < cand_dists[a] {
                cand_dists.swap(a, b);
                cand_bones.swap(a, b);
            }
        }
    }

    let d_min = cand_dists[0];
    let mut vj = [0_u16; 4];
    let mut vw = [0.0_f32; 4];
    for k in 0..top_n {
        vj[k] = cand_bones[k];
        let delta = (cand_dists[k] - d_min).max(0.0);
        let w = (-delta / sigma).exp();
        vw[k] = if k == 0 || w >= min_w { w } else { 0.0 };
    }
    let norm_w = normalize_skin_weights(vw);
    for k in 0..4 {
        if norm_w[k] <= 1e-6 {
            vj[k] = vj[0];
        }
    }
    (vj, norm_w)
}

fn collect_vertex_candidates(
    grid: &SdfGrid,
    voxel_to_in: &[u32],
    top4: &[Top4Slot],
    vi: usize,
    p: Vec3,
    vertex_cells: &[[u16; 3]],
) -> ([u16; 16], [f32; 16], usize) {
    let [nx, ny, nz] = grid.dims;
    let mut cand_bones = [NO_BONE; 16];
    let mut cand_dists = [f32::INFINITY; 16];
    let mut cand_len = 0_usize;

    let mut cells_to_probe = [[0_usize; 3]; 2];
    let mut probe_count = 0_usize;
    if let Some(&[ox, oy, oz]) = vertex_cells.get(vi)
        && (ox as usize) + 1 < nx
        && (oy as usize) + 1 < ny
        && (oz as usize) + 1 < nz
    {
        cells_to_probe[probe_count] = [ox as usize, oy as usize, oz as usize];
        probe_count += 1;
    }
    let cur_cell = grid.cell_of(p);
    if probe_count == 0 || cells_to_probe[0] != cur_cell {
        cells_to_probe[probe_count] = cur_cell;
        probe_count += 1;
    }

    for &[cx, cy, cz] in &cells_to_probe[..probe_count] {
        for dz in 0..=1 {
            for dy in 0..=1 {
                for dx in 0..=1 {
                    let (ix, iy, iz) = (cx + dx, cy + dy, cz + dz);
                    let in_id = voxel_to_in[grid.linear_index(ix, iy, iz)];
                    if in_id == NO_INTERIOR {
                        continue;
                    }
                    let slot = &top4[in_id as usize];
                    let hop = p.distance(grid.voxel_pos(ix, iy, iz));
                    for k in 0..4 {
                        let b = slot.bones[k];
                        if b == NO_BONE {
                            break;
                        }
                        let total_d = (slot.dists[k] as f32) * INV_DIST_QUANT + hop;
                        upsert_candidate(
                            &mut cand_bones,
                            &mut cand_dists,
                            &mut cand_len,
                            b,
                            total_d,
                        );
                    }
                }
            }
        }
    }
    (cand_bones, cand_dists, cand_len)
}

/// Disconnected micro-island fallback: nearest bone segment.
fn nearest_segment_influence(p: Vec3, segments: &[BoneSegment]) -> Influences {
    let mut best_b = segments[0].bone;
    let mut best_d = f32::INFINITY;
    for seg in segments {
        let d = seg.distance(p);
        if d < best_d {
            best_d = d;
            best_b = seg.bone;
        }
    }
    ([best_b, 0, 0, 0], [1.0, 0.0, 0.0, 0.0])
}

#[inline]
fn upsert_candidate(
    bones: &mut [u16; 16],
    dists: &mut [f32; 16],
    len: &mut usize,
    bone: u16,
    dist: f32,
) {
    for i in 0..*len {
        if bones[i] == bone {
            if dist < dists[i] {
                dists[i] = dist;
            }
            return;
        }
    }
    if *len < 16 {
        bones[*len] = bone;
        dists[*len] = dist;
        *len += 1;
    } else {
        let mut worst = 0;
        for i in 1..16 {
            if dists[i] > dists[worst] {
                worst = i;
            }
        }
        if dist < dists[worst] {
            bones[worst] = bone;
            dists[worst] = dist;
        }
    }
}

pub(super) fn euclidean_fallback_weights(
    vertices: &[Vertex],
    segments: &[BoneSegment],
    config: &GeodesicBindConfig,
) -> SkinBinding {
    let sigma = config.falloff_sigma.max(0.004);
    let mut joints = Vec::with_capacity(vertices.len());
    let mut weights = Vec::with_capacity(vertices.len());
    for v in vertices {
        let p = Vec3::from_array(v.pos);
        let mut best_b = [0_u16; 4];
        let mut best_d = [f32::INFINITY; 4];
        for seg in segments {
            let d = seg.distance(p);
            if d < best_d[3] {
                best_d[3] = d;
                best_b[3] = seg.bone;
                let mut cur = 3;
                while cur > 0 && best_d[cur] < best_d[cur - 1] {
                    best_d.swap(cur, cur - 1);
                    best_b.swap(cur, cur - 1);
                    cur -= 1;
                }
            }
        }
        let d0 = best_d[0];
        let mut vw = [0.0_f32; 4];
        for k in 0..4 {
            if best_d[k].is_finite() {
                let w = (-(best_d[k] - d0) / sigma).exp();
                vw[k] = if k == 0 || w >= config.min_weight {
                    w
                } else {
                    0.0
                };
            }
        }
        joints.push(best_b);
        weights.push(normalize_skin_weights(vw));
    }
    SkinBinding {
        joints,
        weights,
        interior_voxel_count: 0,
    }
}
