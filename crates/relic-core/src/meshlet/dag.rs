//! Bottom-up continuous simplification cluster DAG builder ([`build_meshlet_dag`],
//! [`build_meshlet_dag_indexed`]).

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

use glam::Vec3;

use crate::geometry::{MeshData, Vertex};
use crate::raycast::Aabb;

use super::cluster::{RawCluster, build_clusters, pos_key, vertex_key};
use super::simplify::simplify_group_interior;
use super::{MeshletCluster, MeshletDag, MeshletGroup};

static NEXT_MESHLET_DAG_ID: AtomicU64 = AtomicU64::new(1);

#[inline]
pub(crate) fn next_meshlet_dag_id() -> u64 {
    NEXT_MESHLET_DAG_ID.fetch_add(1, Ordering::Relaxed)
}

/// Maximum hierarchy levels built above LOD-0 leaf clusters (`4^14` > `250M` clusters).
const MAX_DAG_LEVELS: u32 = 14;
/// Target number of adjacent clusters merged into each [`MeshletGroup`] before interior QEM
/// simplification.
const TARGET_GROUP_CLUSTERS: usize = 4;
/// Maximum number of clusters in a single [`MeshletGroup`] (including absorbed singletons).
const MAX_GROUP_CLUSTERS: usize = 6;

/// Builds a crack-free, continuous-LOD [`MeshletDag`] from a CPU [`MeshData`].
pub fn build_meshlet_dag(mesh: &MeshData) -> MeshletDag {
    let indices_u32: Vec<u32> = mesh.indices.iter().map(|&i| u32::from(i)).collect();
    build_meshlet_dag_indexed(&mesh.vertices, &indices_u32)
}

/// Builds a crack-free, continuous-LOD [`MeshletDag`] from arbitrary `u32`-indexed [`Vertex`]
/// buffers (supporting meshes well beyond `65,535` vertices).
pub fn build_meshlet_dag_indexed(vertices: &[Vertex], indices: &[u32]) -> MeshletDag {
    let dag_id = NEXT_MESHLET_DAG_ID.fetch_add(1, Ordering::Relaxed);
    let tri_count = indices.len() / 3;
    if vertices.is_empty() || tri_count == 0 {
        return MeshletDag {
            id: dag_id,
            vertices: Vec::new(),
            indices: Vec::new(),
            clusters: Vec::new(),
            groups: Vec::new(),
            local_aabb: None,
            leaf_cluster_count: 0,
            leaf_triangle_count: 0,
            max_lod_level: 0,
        };
    }

    // 1. Deduplicate identical vertices and filter out-of-range / degenerate zero-area triangles.
    let mut vkey_map: HashMap<[u32; 8], u32> = HashMap::with_capacity(vertices.len());
    let mut pkey_map: HashMap<[u32; 3], u32> = HashMap::with_capacity(vertices.len());
    let mut clean_verts: Vec<Vertex> = Vec::with_capacity(vertices.len());
    let mut pos_ids: Vec<u32> = Vec::with_capacity(vertices.len());
    let mut clean_tris: Vec<[u32; 3]> = Vec::with_capacity(tri_count);

    let mut lo = Vec3::splat(f32::INFINITY);
    let mut hi = Vec3::splat(f32::NEG_INFINITY);

    for &[c0, c1, c2] in indices[..tri_count * 3].as_chunks::<3>().0 {
        let (Some(&v0), Some(&v1), Some(&v2)) = (
            vertices.get(c0 as usize),
            vertices.get(c1 as usize),
            vertices.get(c2 as usize),
        ) else {
            continue;
        };
        let p0 = Vec3::from(v0.pos);
        let p1 = Vec3::from(v1.pos);
        let p2 = Vec3::from(v2.pos);
        if !p0.is_finite() || !p1.is_finite() || !p2.is_finite() {
            continue;
        }
        if (p1 - p0).cross(p2 - p0).length_squared() <= 1e-24 {
            continue;
        }
        let mut map_vert = |v: Vertex| -> u32 {
            let vk = vertex_key(&v);
            if let Some(&idx) = vkey_map.get(&vk) {
                idx
            } else {
                let idx = clean_verts.len() as u32;
                let pk = pos_key(v.pos);
                let pid = if let Some(&existing_pid) = pkey_map.get(&pk) {
                    existing_pid
                } else {
                    let next_pid = pkey_map.len() as u32;
                    pkey_map.insert(pk, next_pid);
                    next_pid
                };
                let p = Vec3::from(v.pos);
                lo = lo.min(p);
                hi = hi.max(p);
                clean_verts.push(v);
                pos_ids.push(pid);
                vkey_map.insert(vk, idx);
                idx
            }
        };
        let i0 = map_vert(v0);
        let i1 = map_vert(v1);
        let i2 = map_vert(v2);
        if i0 != i1 && i1 != i2 && i2 != i0 {
            clean_tris.push([i0, i1, i2]);
        }
    }

    if clean_tris.is_empty() {
        return MeshletDag {
            id: dag_id,
            vertices: Vec::new(),
            indices: Vec::new(),
            clusters: Vec::new(),
            groups: Vec::new(),
            local_aabb: None,
            leaf_cluster_count: 0,
            leaf_triangle_count: 0,
            max_lod_level: 0,
        };
    }

    let local_aabb = Some(Aabb::new(lo, hi));
    let leaf_triangle_count = clean_tris.len() as u32;
    let num_pos_ids = pkey_map.len();

    // 2. Build LOD-0 leaf meshlet clusters (`lod_error = 0.0`).
    let leaf_raw = build_clusters(&clean_verts, &clean_tris, &pos_ids, num_pos_ids);
    let leaf_cluster_count = leaf_raw.len() as u32;

    let mut dag_vertices: Vec<Vertex> = Vec::with_capacity(clean_verts.len() * 3);
    let mut dag_indices: Vec<u32> = Vec::with_capacity(clean_tris.len() * 6);
    let mut dag_clusters: Vec<MeshletCluster> = Vec::with_capacity(leaf_raw.len() * 2);
    let mut dag_groups: Vec<MeshletGroup> = Vec::with_capacity(leaf_raw.len());

    // Create 1 initial leaf group containing each leaf cluster (or grouped cleanly) — actually,
    // recording leaf clusters with `group_id = cluster_idx` (or 1 leaf group per leaf cluster)
    // and parent groups in `dag_groups` keeps `MeshletGroup` crisp and exact! Let's record a
    // `MeshletGroup` for every LOD-0 leaf cluster AND every merged parent group so every
    // `cluster.group_id` indexes `dag.groups` validly!
    let mut active_cluster_ids: Vec<u32> = Vec::with_capacity(leaf_raw.len());
    for raw in leaf_raw {
        let group_id = dag_groups.len() as u32;
        let lod_bound = [
            raw.bound_center[0],
            raw.bound_center[1],
            raw.bound_center[2],
            raw.bound_radius,
        ];
        let cluster_id = append_raw_cluster(
            &raw,
            0,
            0.0,
            lod_bound,
            group_id,
            &mut dag_vertices,
            &mut dag_indices,
            &mut dag_clusters,
        );
        dag_groups.push(MeshletGroup {
            id: group_id,
            lod_level: 0,
            clusters: cluster_id..cluster_id + 1,
            children: Vec::new(),
            bound: lod_bound,
            error: 0.0,
        });
        active_cluster_ids.push(cluster_id);
    }

    // 3. Bottom-up hierarchical grouping -> boundary-locked QEM simplification -> re-clustering.
    let mut max_lod_level = 0_u32;
    for level in 1..=MAX_DAG_LEVELS {
        if active_cluster_ids.len() <= 1 {
            // Even for a single remaining cluster, if it still has > 32 triangles we can simplify
            // its interior once more to form a compact root cluster if profitable.
            if active_cluster_ids.len() == 1 {
                let only_cid = active_cluster_ids[0] as usize;
                if dag_clusters[only_cid].triangle_count <= 40 {
                    break;
                }
            } else {
                break;
            }
        }

        let partitions = partition_active_clusters(
            &active_cluster_ids,
            &dag_clusters,
            &dag_vertices,
            &dag_indices,
            level,
        );

        // Pool all active triangles at this level with global canonical `pos_id`s so we know
        // which `pos_id`s are shared across group boundaries!
        let (level_verts, level_pos_ids, num_level_pos, cluster_tri_pool, pos_total_uses) =
            pool_active_level_geometry(
                &active_cluster_ids,
                &dag_clusters,
                &dag_vertices,
                &dag_indices,
            );

        let mut next_active: Vec<u32> = Vec::with_capacity(partitions.len() * 2);
        let mut any_simplified = false;

        let mut outside_locked = vec![false; num_level_pos];
        let mut group_pos_uses = vec![0_u32; num_level_pos];
        let mut touched_pos = Vec::with_capacity(512);

        for part in partitions {
            // Gather triangles of all active clusters in `part`.
            let mut group_tris: Vec<[u32; 3]> = Vec::new();
            let mut child_cids: Vec<u32> = Vec::with_capacity(part.len());
            for &local_slot in &part {
                let cid = active_cluster_ids[local_slot];
                child_cids.push(cid);
                group_tris.extend_from_slice(&cluster_tri_pool[local_slot]);
            }

            if group_tris.len() < 4 {
                next_active.extend_from_slice(&child_cids);
                continue;
            }

            // Count `pos_id` uses inside this group; lock any `pos_id` that is ALSO referenced
            // by at least one active cluster outside this group (`pos_total_uses[p] > group_uses[p]`).
            touched_pos.clear();
            for &[a, b, c] in &group_tris {
                for v in [a, b, c] {
                    let pid = level_pos_ids[v as usize] as usize;
                    if group_pos_uses[pid] == 0 {
                        touched_pos.push(pid);
                    }
                    group_pos_uses[pid] += 1;
                }
            }
            for &pid in &touched_pos {
                outside_locked[pid] = pos_total_uses[pid] > group_pos_uses[pid];
            }

            let target_tris = (group_tris.len() / 2).max(2);
            let simplified = simplify_group_interior(
                &level_verts,
                &level_pos_ids,
                &outside_locked,
                &group_tris,
                target_tris,
            );

            // Reset `group_pos_uses` and `outside_locked` in O(touched).
            for &pid in &touched_pos {
                group_pos_uses[pid] = 0;
                outside_locked[pid] = false;
            }

            // Require meaningful geometric progress (`<= 85%` triangles) so the DAG terminates in
            // O(log N) levels without redundant 0%-reduction copies.
            if simplified.tris.is_empty() || simplified.tris.len() * 100 > group_tris.len() * 85 {
                next_active.extend_from_slice(&child_cids);
                continue;
            }

            // Split the simplified group mesh back into `<= 64`-vert / `<= 124`-tri parent clusters.
            let (simp_pids, num_simp_pids) = assign_pos_ids(&simplified.vertices);
            let parent_raw = build_clusters(
                &simplified.vertices,
                &simplified.tris,
                &simp_pids,
                num_simp_pids,
            );
            if parent_raw.is_empty() {
                next_active.extend_from_slice(&child_cids);
                continue;
            }
            // If a single cluster split into `>=` clusters without reducing cluster count AND
            // barely reduced triangles, stop.
            if child_cids.len() == 1 && parent_raw.len() > 1 {
                next_active.extend_from_slice(&child_cids);
                continue;
            }

            // Compute a single group bounding sphere `B(G)` strictly enclosing ALL child
            // `lod_bound` spheres AND ALL new parent cluster tight `bound` spheres!
            let mut spheres_to_enclose = Vec::with_capacity(child_cids.len() + parent_raw.len());
            let mut max_child_err = 0.0_f32;
            for &cid in &child_cids {
                let c = &dag_clusters[cid as usize];
                spheres_to_enclose.push(c.lod_bound);
                spheres_to_enclose.push([
                    c.bound_center[0],
                    c.bound_center[1],
                    c.bound_center[2],
                    c.bound_radius,
                ]);
                max_child_err = max_child_err.max(c.lod_error);
            }
            for raw in &parent_raw {
                spheres_to_enclose.push([
                    raw.bound_center[0],
                    raw.bound_center[1],
                    raw.bound_center[2],
                    raw.bound_radius,
                ]);
            }

            let group_bound = enclosing_sphere(&spheres_to_enclose);
            let min_step = (group_bound[3] * 1e-3).max(1e-5);
            let mut group_error = max_child_err + simplified.error.max(min_step);
            if group_error <= max_child_err {
                group_error = next_strictly_larger_f32(max_child_err);
            }

            let group_id = dag_groups.len() as u32;
            let first_parent_cid = dag_clusters.len() as u32;
            for raw in &parent_raw {
                let pcid = append_raw_cluster(
                    raw,
                    level,
                    group_error,
                    group_bound,
                    group_id,
                    &mut dag_vertices,
                    &mut dag_indices,
                    &mut dag_clusters,
                );
                next_active.push(pcid);
            }
            let end_parent_cid = dag_clusters.len() as u32;

            // Stamp every child cluster with this exact `(group_bound, group_error)` so
            // independent per-cluster cut evaluations agree 100% across parent and children!
            for &cid in &child_cids {
                let c = &mut dag_clusters[cid as usize];
                c.parent_bound = group_bound;
                c.parent_error = group_error;
                c.parent_group = Some(group_id);
            }

            dag_groups.push(MeshletGroup {
                id: group_id,
                lod_level: level,
                clusters: first_parent_cid..end_parent_cid,
                children: child_cids,
                bound: group_bound,
                error: group_error,
            });
            any_simplified = true;
            max_lod_level = level;
        }

        if !any_simplified || next_active.is_empty() {
            break;
        }
        active_cluster_ids = next_active;
    }

    MeshletDag {
        id: dag_id,
        vertices: dag_vertices,
        indices: dag_indices,
        clusters: dag_clusters,
        groups: dag_groups,
        local_aabb,
        leaf_cluster_count,
        leaf_triangle_count,
        max_lod_level,
    }
}

fn append_raw_cluster(
    raw: &RawCluster,
    lod_level: u32,
    lod_error: f32,
    lod_bound: [f32; 4],
    group_id: u32,
    dag_vertices: &mut Vec<Vertex>,
    dag_indices: &mut Vec<u32>,
    dag_clusters: &mut Vec<MeshletCluster>,
) -> u32 {
    let cid = dag_clusters.len() as u32;
    let vertex_offset = dag_vertices.len() as u32;
    let vertex_count = raw.vertices.len() as u32;
    dag_vertices.extend_from_slice(&raw.vertices);

    let index_offset = dag_indices.len() as u32;
    let triangle_count = raw.tris.len() as u32;
    for &[a, b, c] in &raw.tris {
        dag_indices.push(vertex_offset + u32::from(a));
        dag_indices.push(vertex_offset + u32::from(b));
        dag_indices.push(vertex_offset + u32::from(c));
    }

    dag_clusters.push(MeshletCluster {
        id: cid,
        lod_level,
        group_id,
        parent_group: None,
        vertex_offset,
        vertex_count,
        index_offset,
        triangle_count,
        bound_center: raw.bound_center,
        bound_radius: raw.bound_radius,
        cone_axis: raw.cone_axis,
        cone_cutoff: raw.cone_cutoff,
        lod_bound,
        lod_error,
        parent_bound: lod_bound,
        parent_error: f32::INFINITY,
    });
    cid
}

fn assign_pos_ids(vertices: &[Vertex]) -> (Vec<u32>, usize) {
    let mut map: HashMap<[u32; 3], u32> = HashMap::with_capacity(vertices.len());
    let mut out = Vec::with_capacity(vertices.len());
    for v in vertices {
        let pk = pos_key(v.pos);
        let next_id = map.len() as u32;
        let id = *map.entry(pk).or_insert(next_id);
        out.push(id);
    }
    (out, map.len())
}

type LevelPool = (Vec<Vertex>, Vec<u32>, usize, Vec<Vec<[u32; 3]>>, Vec<u32>);

fn pool_active_level_geometry(
    active_cids: &[u32],
    dag_clusters: &[MeshletCluster],
    dag_vertices: &[Vertex],
    dag_indices: &[u32],
) -> LevelPool {
    let mut vkey_map: HashMap<[u32; 8], u32> = HashMap::new();
    let mut pkey_map: HashMap<[u32; 3], u32> = HashMap::new();
    let mut verts: Vec<Vertex> = Vec::new();
    let mut pids: Vec<u32> = Vec::new();
    let mut per_cluster_tris: Vec<Vec<[u32; 3]>> = Vec::with_capacity(active_cids.len());
    let mut pos_uses: Vec<u32> = Vec::new();

    for &cid in active_cids {
        let c = &dag_clusters[cid as usize];
        let mut c_tris = Vec::with_capacity(c.triangle_count as usize);
        let start = c.index_offset as usize;
        let end = start + (c.triangle_count as usize) * 3;
        for tri_idx in dag_indices[start..end].as_chunks::<3>().0 {
            let mut t = [0_u32; 3];
            for (k, &gv) in tri_idx.iter().enumerate() {
                let v = dag_vertices[gv as usize];
                let vk = vertex_key(&v);
                let lv = if let Some(&existing) = vkey_map.get(&vk) {
                    existing
                } else {
                    let next_v = verts.len() as u32;
                    let pk = pos_key(v.pos);
                    let pid = if let Some(&existing_p) = pkey_map.get(&pk) {
                        existing_p
                    } else {
                        let np = pkey_map.len() as u32;
                        pkey_map.insert(pk, np);
                        pos_uses.push(0);
                        np
                    };
                    verts.push(v);
                    pids.push(pid);
                    vkey_map.insert(vk, next_v);
                    next_v
                };
                pos_uses[pids[lv as usize] as usize] += 1;
                t[k] = lv;
            }
            c_tris.push(t);
        }
        per_cluster_tris.push(c_tris);
    }

    let num_pos = pkey_map.len();
    (verts, pids, num_pos, per_cluster_tris, pos_uses)
}

/// Partitions `active_cids` (`0..N` local slots) into connected groups of `~4` clusters maximizing
/// shared geometric boundary edges (unlocking internal cluster seams on alternating levels!).
fn partition_active_clusters(
    active_cids: &[u32],
    dag_clusters: &[MeshletCluster],
    dag_vertices: &[Vertex],
    dag_indices: &[u32],
    level: u32,
) -> Vec<Vec<usize>> {
    let n = active_cids.len();
    if n <= 1 {
        return (0..n).map(|i| vec![i]).collect();
    }

    // Build edge -> cluster adjacency weights using canonical 3D position keys.
    let mut edge_owners: HashMap<([u32; 3], [u32; 3]), Vec<usize>> = HashMap::with_capacity(n * 32);
    for (slot, &cid) in active_cids.iter().enumerate() {
        let c = &dag_clusters[cid as usize];
        let start = c.index_offset as usize;
        let end = start + (c.triangle_count as usize) * 3;
        for tri in dag_indices[start..end].as_chunks::<3>().0 {
            let k0 = pos_key(dag_vertices[tri[0] as usize].pos);
            let k1 = pos_key(dag_vertices[tri[1] as usize].pos);
            let k2 = pos_key(dag_vertices[tri[2] as usize].pos);
            for (a, b) in [(k0, k1), (k1, k2), (k2, k0)] {
                let ekey = if a <= b { (a, b) } else { (b, a) };
                let owners = edge_owners.entry(ekey).or_default();
                if !owners.contains(&slot) {
                    owners.push(slot);
                }
            }
        }
    }

    let mut adj: Vec<HashMap<usize, u32>> = vec![HashMap::new(); n];
    for owners in edge_owners.values() {
        if owners.len() < 2 || owners.len() > 8 {
            continue;
        }
        for i in 0..owners.len() {
            for j in (i + 1)..owners.len() {
                let a = owners[i];
                let b = owners[j];
                *adj[a].entry(b).or_insert(0) += 1;
                *adj[b].entry(a).or_insert(0) += 1;
            }
        }
    }

    // Alternate spatial seed axis by `level % 3` so consecutive DAG levels shift group borders
    // instead of re-aligning along identical partition seams!
    let axis = (level as usize) % 3;
    let mut seed_order: Vec<usize> = (0..n).collect();
    seed_order.sort_by(|&a, &b| {
        let deg_a = adj[a].len();
        let deg_b = adj[b].len();
        let ca = dag_clusters[active_cids[a] as usize].bound_center[axis];
        let cb = dag_clusters[active_cids[b] as usize].bound_center[axis];
        (deg_a == 0)
            .cmp(&(deg_b == 0))
            .then_with(|| ca.total_cmp(&cb))
            .then_with(|| deg_a.cmp(&deg_b))
    });

    let mut group_of = vec![usize::MAX; n];
    let mut groups: Vec<Vec<usize>> = Vec::with_capacity(n.div_ceil(TARGET_GROUP_CLUSTERS));

    for seed in seed_order {
        if group_of[seed] != usize::MAX {
            continue;
        }
        let gid = groups.len();
        let mut g = Vec::with_capacity(TARGET_GROUP_CLUSTERS);
        g.push(seed);
        group_of[seed] = gid;

        while g.len() < TARGET_GROUP_CLUSTERS {
            let mut center = Vec3::ZERO;
            for &member in &g {
                center += Vec3::from(dag_clusters[active_cids[member] as usize].bound_center);
            }
            center /= g.len() as f32;

            let mut best_nb: Option<usize> = None;
            let mut best_score = f32::NEG_INFINITY;

            for &member in &g {
                for &cand in adj[member].keys() {
                    if group_of[cand] != usize::MAX {
                        continue;
                    }
                    // Sum shared edges between `cand` and all current members of `g`.
                    let shared: u32 = g.iter().filter_map(|&m| adj[cand].get(&m).copied()).sum();
                    let c_pos = Vec3::from(dag_clusters[active_cids[cand] as usize].bound_center);
                    let dist = c_pos.distance(center);
                    let score = (shared as f32) * 10.0 - dist;
                    if score > best_score {
                        best_score = score;
                        best_nb = Some(cand);
                    }
                }
            }

            match best_nb {
                Some(nb) => {
                    group_of[nb] = gid;
                    g.push(nb);
                }
                None => break,
            }
        }
        groups.push(g);
    }

    // Absorb stranded connected singletons into their strongest adjacent group (`len < MAX_GROUP_CLUSTERS`)
    // so no connected cluster stalls alone without simplifying across seams.
    for gid in 0..groups.len() {
        if groups[gid].len() != 1 {
            continue;
        }
        let solo = groups[gid][0];
        let mut best_target_gid: Option<usize> = None;
        let mut best_shared = 0_u32;
        for (&nb, &w) in &adj[solo] {
            let target_gid = group_of[nb];
            if target_gid != gid
                && target_gid < groups.len()
                && !groups[target_gid].is_empty()
                && groups[target_gid].len() < MAX_GROUP_CLUSTERS
                && w > best_shared
            {
                best_shared = w;
                best_target_gid = Some(target_gid);
            }
        }
        if let Some(tgid) = best_target_gid {
            groups[gid].clear();
            groups[tgid].push(solo);
            group_of[solo] = tgid;
        }
    }

    groups.retain(|g| !g.is_empty());
    groups
}

/// Computes a sphere `[cx, cy, cz, r]` strictly enclosing every sphere `[sx, sy, sz, sr]` in
/// `spheres` with IEEE-754 `f32` safety headroom.
fn enclosing_sphere(spheres: &[[f32; 4]]) -> [f32; 4] {
    let Some(&first) = spheres.first() else {
        return [0.0; 4];
    };
    let mut lo = Vec3::new(
        first[0] - first[3],
        first[1] - first[3],
        first[2] - first[3],
    );
    let mut hi = Vec3::new(
        first[0] + first[3],
        first[1] + first[3],
        first[2] + first[3],
    );
    let mut avg = Vec3::ZERO;
    for &[x, y, z, r] in spheres {
        let c = Vec3::new(x, y, z);
        lo = lo.min(c - Vec3::splat(r));
        hi = hi.max(c + Vec3::splat(r));
        avg += c;
    }
    let aabb_center = (lo + hi) * 0.5;
    let avg_center = avg / (spheres.len() as f32);

    let radius_from = |center: Vec3| -> f32 {
        spheres
            .iter()
            .map(|&[x, y, z, r]| center.distance(Vec3::new(x, y, z)) + r)
            .fold(0.0_f32, f32::max)
    };
    let r_aabb = radius_from(aabb_center);
    let r_avg = radius_from(avg_center);
    let (center, r) = if r_avg < r_aabb {
        (avg_center, r_avg)
    } else {
        (aabb_center, r_aabb)
    };
    let padded = r * (1.0 + 1e-4) + 1e-5;
    [center.x, center.y, center.z, padded]
}

#[inline]
fn next_strictly_larger_f32(v: f32) -> f32 {
    let pos = v.max(0.0);
    if pos == 0.0 {
        1e-5
    } else {
        f32::from_bits(pos.to_bits().saturating_add(64))
    }
}
