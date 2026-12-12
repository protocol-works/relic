//! Splitting of decoded glTF primitives into chunks a `u16` index can address.

use std::collections::HashMap;

use crate::assets::{ImportedMorphTarget, ImportedPrimitive, MAX_SUBMESH_VERTICES};
use crate::geometry::{MeshData, Vertex};

/// Turns one decoded glTF primitive into [`ImportedPrimitive`]s of at most
/// [`MAX_SUBMESH_VERTICES`] vertices each, keeping the per-vertex skinning and morph arrays
/// aligned with the vertices of their chunk.
pub(crate) fn split_imported_primitive(
    vertices: Vec<Vertex>,
    tri_indices: Vec<u32>,
    material: Option<usize>,
    skin_joints: Vec<[u16; 4]>,
    skin_weights: Vec<[f32; 4]>,
    morph_targets: Vec<ImportedMorphTarget>,
) -> Vec<ImportedPrimitive> {
    if vertices.is_empty() || tri_indices.is_empty() {
        return Vec::new();
    }
    if vertices.len() <= MAX_SUBMESH_VERTICES {
        let indices: Vec<u16> = tri_indices.into_iter().map(|i| i as u16).collect();
        return vec![ImportedPrimitive {
            mesh: MeshData::new(vertices, indices),
            material,
            skin_joints,
            skin_weights,
            morph_targets,
        }];
    }

    let mut out = Vec::new();
    let mut remap: HashMap<u32, u16> = HashMap::new();
    let mut chunk_src: Vec<u32> = Vec::new();
    let mut chunk_indices: Vec<u16> = Vec::new();

    let flush_chunk = |src_indices: &mut Vec<u32>,
                       indices: &mut Vec<u16>,
                       remap_map: &mut HashMap<u32, u16>,
                       out_prims: &mut Vec<ImportedPrimitive>| {
        if indices.is_empty() {
            return;
        }
        let chunk_verts: Vec<Vertex> = src_indices.iter().map(|&s| vertices[s as usize]).collect();
        let chunk_joints: Vec<[u16; 4]> = if skin_joints.is_empty() {
            Vec::new()
        } else {
            src_indices
                .iter()
                .map(|&s| skin_joints[s as usize])
                .collect()
        };
        let chunk_weights: Vec<[f32; 4]> = if skin_weights.is_empty() {
            Vec::new()
        } else {
            src_indices
                .iter()
                .map(|&s| skin_weights[s as usize])
                .collect()
        };
        let chunk_morphs: Vec<ImportedMorphTarget> = morph_targets
            .iter()
            .map(|mt| ImportedMorphTarget {
                name: mt.name.clone(),
                position_deltas: src_indices
                    .iter()
                    .map(|&s| mt.position_deltas[s as usize])
                    .collect(),
                normal_deltas: if mt.normal_deltas.is_empty() {
                    Vec::new()
                } else {
                    src_indices
                        .iter()
                        .map(|&s| mt.normal_deltas[s as usize])
                        .collect()
                },
            })
            .collect();

        out_prims.push(ImportedPrimitive {
            mesh: MeshData::new(chunk_verts, std::mem::take(indices)),
            material,
            skin_joints: chunk_joints,
            skin_weights: chunk_weights,
            morph_targets: chunk_morphs,
        });
        src_indices.clear();
        remap_map.clear();
    };

    for tri in tri_indices.as_chunks::<3>().0 {
        let mut needed = 0usize;
        for k in 0..3 {
            let dup = (0..k).any(|j| tri[j] == tri[k]);
            if !dup && !remap.contains_key(&tri[k]) {
                needed += 1;
            }
        }
        if chunk_src.len() + needed > MAX_SUBMESH_VERTICES {
            flush_chunk(&mut chunk_src, &mut chunk_indices, &mut remap, &mut out);
        }
        for &src_idx in tri {
            let local = if let Some(&existing) = remap.get(&src_idx) {
                existing
            } else {
                let next = chunk_src.len() as u16;
                chunk_src.push(src_idx);
                remap.insert(src_idx, next);
                next
            };
            chunk_indices.push(local);
        }
    }
    flush_chunk(&mut chunk_src, &mut chunk_indices, &mut remap, &mut out);
    out
}
