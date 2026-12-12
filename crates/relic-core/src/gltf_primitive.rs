//! Splitting of decoded glTF primitives into chunks a `u16` index can address.

use std::collections::HashMap;

use crate::assets::{ImportedMorphTarget, ImportedPrimitive, MAX_SUBMESH_VERTICES};
use crate::geometry::{MeshData, Vertex};

/// Turns one decoded glTF primitive into [`ImportedPrimitive`]s of at most
/// [`MAX_SUBMESH_VERTICES`] vertices each, keeping the per-vertex lightmap UV, skinning and
/// morph arrays aligned with the vertices of their chunk.
///
/// `lightmap_uvs` is the primitive's second UV set: one entry per vertex, or empty.
pub(crate) fn split_imported_primitive(
    vertices: Vec<Vertex>,
    lightmap_uvs: Vec<[f32; 2]>,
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
            mesh: MeshData::new(vertices, indices).with_lightmap_uvs(lightmap_uvs),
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
        let chunk_lightmap_uvs: Vec<[f32; 2]> = if lightmap_uvs.is_empty() {
            Vec::new()
        } else {
            src_indices
                .iter()
                .map(|&s| lightmap_uvs[s as usize])
                .collect()
        };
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
            mesh: MeshData::new(chunk_verts, std::mem::take(indices))
                .with_lightmap_uvs(chunk_lightmap_uvs),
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::assets::{AssetError, GlbBuilder, parse_glb, parse_gltf};
    use crate::geometry::plane_mesh;

    /// Lightmap UVs that differ from the first UV set at every vertex of a unit quad.
    const QUAD_LIGHTMAP_UVS: [[f32; 2]; 4] = [[0.5, 0.25], [0.75, 0.25], [0.75, 0.5], [0.5, 0.5]];

    fn lightmapped_quad() -> MeshData {
        plane_mesh(1.0, 1.0).with_lightmap_uvs(QUAD_LIGHTMAP_UVS.to_vec())
    }

    #[test]
    fn a_second_uv_set_round_trips_as_texcoord_1() {
        let mut builder = GlbBuilder::new();
        builder.add_mesh("baked", lightmapped_quad(), None);
        assert!(builder.build_gltf_embedded().contains("\"TEXCOORD_1\""));

        let asset = parse_glb(&builder.build()).expect("built .glb parses");
        let mesh = &asset.meshes[0].primitives[0].mesh;
        assert_eq!(mesh.lightmap_uvs, QUAD_LIGHTMAP_UVS);
        // The first UV set is still the quad's own, not a copy of the second.
        assert_eq!(mesh.vertices, plane_mesh(1.0, 1.0).vertices);
    }

    #[test]
    fn a_mesh_without_a_second_uv_set_writes_and_reads_none() {
        let mut builder = GlbBuilder::new();
        builder.add_mesh("plain", plane_mesh(1.0, 1.0), None);
        assert!(!builder.build_gltf_embedded().contains("TEXCOORD_1"));

        let asset = parse_glb(&builder.build()).expect("built .glb parses");
        let mesh = &asset.meshes[0].primitives[0].mesh;
        assert!(!mesh.has_lightmap_uvs());
        assert!(mesh.lightmap_uvs.is_empty());
    }

    #[test]
    fn a_second_uv_set_of_the_wrong_length_is_an_error() {
        let mut builder = GlbBuilder::new();
        builder.add_mesh("quad", lightmapped_quad(), None);
        let three = MeshData::new(plane_mesh(1.0, 1.0).vertices[..3].to_vec(), vec![0, 1, 2]);
        builder.add_mesh("triangle", three, None);
        // Accessors are written per mesh as POSITION, NORMAL, TEXCOORD_0, TEXCOORD_1, indices,
        // so accessor 7 is the triangle's three-entry TEXCOORD_0.
        let json = builder.build_gltf_embedded();
        assert!(json.contains("\"TEXCOORD_1\":3"), "accessor layout changed");
        let broken = json.replace("\"TEXCOORD_1\":3", "\"TEXCOORD_1\":7");

        match parse_gltf(&broken) {
            Err(AssetError::InvalidAccessor(message)) => {
                assert_eq!(message, "TEXCOORD_1 count 3 != POSITION count 4");
            }
            other => panic!("expected an accessor error, got {other:?}"),
        }
    }

    #[test]
    fn splitting_a_large_primitive_keeps_each_lightmap_uv_with_its_vertex() {
        // One triangle more than a `u16` index can address, each vertex tagged in both its
        // position and its lightmap UV so a misaligned chunk shows up as a mismatch.
        let triangles = MAX_SUBMESH_VERTICES / 3 + 1;
        let count = triangles * 3;
        let vertices: Vec<Vertex> = (0..count)
            .map(|i| Vertex::new([i as f32, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0]))
            .collect();
        let lightmap_uvs: Vec<[f32; 2]> = (0..count).map(|i| [i as f32, 1.0]).collect();
        let indices: Vec<u32> = (0..count as u32).collect();

        let chunks = split_imported_primitive(
            vertices,
            lightmap_uvs,
            indices,
            None,
            vec![],
            vec![],
            vec![],
        );

        assert_eq!(chunks.len(), 2);
        let mut seen = 0;
        for chunk in &chunks {
            assert!(chunk.mesh.has_lightmap_uvs());
            for (vertex, uv) in chunk.mesh.vertices.iter().zip(&chunk.mesh.lightmap_uvs) {
                assert_eq!(*uv, [vertex.pos[0], 1.0]);
            }
            seen += chunk.mesh.vertices.len();
        }
        assert_eq!(seen, count);
    }
}
