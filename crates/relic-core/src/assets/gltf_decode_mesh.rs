//! glTF 2.0 mesh, primitive, and morph-target decoders.

use std::borrow::Cow;

use glam::Vec3;

use super::AssetError;
use super::accessor::{
    AccessorDef, BufferViewDef, compute_smooth_normals, normalize_skin_weights,
    read_accessor_indices, read_accessor_joints, read_accessor_vec2, read_accessor_vec3,
    read_accessor_vec4, topology_to_triangle_list,
};
use super::json::{JsonValue, parse_json_f32_vec};
use super::types::{ImportedMesh, ImportedMorphTarget, ImportedPrimitive};
use crate::geometry::Vertex;
use crate::gltf_primitive::split_imported_primitive;

pub(super) fn decode_meshes(
    root: &JsonValue,
    buffers: &[Cow<'_, [u8]>],
    views: &[BufferViewDef],
    accessors: &[AccessorDef],
) -> Result<Vec<ImportedMesh>, AssetError> {
    let Some(meshes_val) = root.get("meshes") else {
        return Ok(Vec::new());
    };
    let meshes_arr = meshes_val
        .as_array()
        .ok_or_else(|| AssetError::MalformedJson(String::from("'meshes' must be an array")))?;
    let mut meshes = Vec::with_capacity(meshes_arr.len());
    for (mi, mesh_obj) in meshes_arr.iter().enumerate() {
        meshes.push(decode_mesh(mi, mesh_obj, buffers, views, accessors)?);
    }
    Ok(meshes)
}

fn decode_mesh(
    mi: usize,
    mesh_obj: &JsonValue,
    buffers: &[Cow<'_, [u8]>],
    views: &[BufferViewDef],
    accessors: &[AccessorDef],
) -> Result<ImportedMesh, AssetError> {
    let name = mesh_obj
        .get("name")
        .and_then(JsonValue::as_str)
        .unwrap_or("")
        .to_owned();
    let weights = match mesh_obj.get("weights") {
        Some(w_val) => parse_json_f32_vec(w_val, &format!("meshes[{mi}].weights"))?,
        None => Vec::new(),
    };
    let target_names: Vec<String> = mesh_obj
        .get("extras")
        .and_then(|e| e.get("targetNames"))
        .and_then(JsonValue::as_array)
        .map(|arr| {
            arr.iter()
                .map(|v| v.as_str().unwrap_or("").to_owned())
                .collect()
        })
        .unwrap_or_default();

    let prims_arr = mesh_obj
        .get("primitives")
        .and_then(JsonValue::as_array)
        .ok_or_else(|| {
            AssetError::MalformedJson(format!("meshes[{mi}] missing 'primitives' array"))
        })?;
    let mut primitives = Vec::with_capacity(prims_arr.len());
    for (pi, p_obj) in prims_arr.iter().enumerate() {
        let chunks = decode_primitive(mi, pi, p_obj, &target_names, buffers, views, accessors)?;
        primitives.extend(chunks);
    }

    Ok(ImportedMesh {
        name,
        primitives,
        weights,
    })
}

fn decode_primitive(
    mi: usize,
    pi: usize,
    p_obj: &JsonValue,
    target_names: &[String],
    buffers: &[Cow<'_, [u8]>],
    views: &[BufferViewDef],
    accessors: &[AccessorDef],
) -> Result<Vec<ImportedPrimitive>, AssetError> {
    let mode = p_obj.get("mode").and_then(JsonValue::as_u32).unwrap_or(4);
    let attrs = p_obj.get("attributes").ok_or_else(|| {
        AssetError::MalformedJson(format!(
            "meshes[{mi}].primitives[{pi}] missing 'attributes'"
        ))
    })?;
    let pos_acc = attrs
        .get("POSITION")
        .and_then(JsonValue::as_usize)
        .ok_or_else(|| {
            AssetError::InvalidAccessor(format!("meshes[{mi}].primitives[{pi}] missing POSITION"))
        })?;
    let positions = read_accessor_vec3(buffers, views, accessors, pos_acc)?;
    let v_count = positions.len();

    let tri_indices =
        decode_primitive_indices(mi, pi, p_obj, mode, v_count, buffers, views, accessors)?;
    let uvs = read_optional_vec2(attrs, "TEXCOORD_0", v_count, buffers, views, accessors)?
        .unwrap_or_else(|| vec![[0.0, 0.0]; v_count]);
    let lightmap_uvs = read_optional_vec2(attrs, "TEXCOORD_1", v_count, buffers, views, accessors)?
        .unwrap_or_default();
    let normals =
        decode_primitive_normals(attrs, &positions, &tri_indices, buffers, views, accessors)?;
    let skin_joints = decode_primitive_joints(attrs, v_count, buffers, views, accessors)?;
    let skin_weights = decode_primitive_weights(attrs, v_count, buffers, views, accessors)?;
    let morph_targets =
        decode_morph_targets(p_obj, v_count, target_names, buffers, views, accessors)?;

    let mut vertices = Vec::with_capacity(v_count);
    for i in 0..v_count {
        vertices.push(Vertex::new(positions[i], normals[i], uvs[i]));
    }
    let material = p_obj.get("material").and_then(JsonValue::as_usize);
    Ok(split_imported_primitive(
        vertices,
        lightmap_uvs,
        tri_indices,
        material,
        skin_joints,
        skin_weights,
        morph_targets,
    ))
}

fn decode_primitive_indices(
    mi: usize,
    pi: usize,
    p_obj: &JsonValue,
    mode: u32,
    v_count: usize,
    buffers: &[Cow<'_, [u8]>],
    views: &[BufferViewDef],
    accessors: &[AccessorDef],
) -> Result<Vec<u32>, AssetError> {
    let raw_indices = match p_obj.get("indices") {
        Some(idx_val) => {
            let idx_acc = idx_val.as_usize().ok_or_else(|| {
                AssetError::InvalidAccessor(format!(
                    "meshes[{mi}].primitives[{pi}].indices invalid"
                ))
            })?;
            read_accessor_indices(buffers, views, accessors, idx_acc)?
        }
        None => (0..(v_count as u32)).collect(),
    };
    for &idx in &raw_indices {
        if (idx as usize) >= v_count {
            return Err(AssetError::InvalidAccessor(format!(
                "meshes[{mi}].primitives[{pi}] index {idx} >= vertex count {v_count}"
            )));
        }
    }
    topology_to_triangle_list(mode, raw_indices)
}

fn read_optional_vec2(
    attrs: &JsonValue,
    key: &str,
    v_count: usize,
    buffers: &[Cow<'_, [u8]>],
    views: &[BufferViewDef],
    accessors: &[AccessorDef],
) -> Result<Option<Vec<[f32; 2]>>, AssetError> {
    let Some(acc) = attrs.get(key).and_then(JsonValue::as_usize) else {
        return Ok(None);
    };
    let decoded = read_accessor_vec2(buffers, views, accessors, acc)?;
    if decoded.len() != v_count {
        return Err(AssetError::InvalidAccessor(format!(
            "{key} count {} != POSITION count {v_count}",
            decoded.len()
        )));
    }
    Ok(Some(decoded))
}

fn decode_primitive_normals(
    attrs: &JsonValue,
    positions: &[[f32; 3]],
    tri_indices: &[u32],
    buffers: &[Cow<'_, [u8]>],
    views: &[BufferViewDef],
    accessors: &[AccessorDef],
) -> Result<Vec<[f32; 3]>, AssetError> {
    let v_count = positions.len();
    let Some(norm_acc) = attrs.get("NORMAL").and_then(JsonValue::as_usize) else {
        return Ok(compute_smooth_normals(positions, tri_indices));
    };
    let decoded = read_accessor_vec3(buffers, views, accessors, norm_acc)?;
    if decoded.len() != v_count {
        return Err(AssetError::InvalidAccessor(format!(
            "NORMAL count {} != POSITION count {v_count}",
            decoded.len()
        )));
    }
    Ok(decoded
        .into_iter()
        .map(|n| Vec3::from_array(n).normalize_or(Vec3::Y).to_array())
        .collect())
}

fn decode_primitive_joints(
    attrs: &JsonValue,
    v_count: usize,
    buffers: &[Cow<'_, [u8]>],
    views: &[BufferViewDef],
    accessors: &[AccessorDef],
) -> Result<Vec<[u16; 4]>, AssetError> {
    let Some(j_acc) = attrs.get("JOINTS_0").and_then(JsonValue::as_usize) else {
        return Ok(Vec::new());
    };
    let decoded = read_accessor_joints(buffers, views, accessors, j_acc)?;
    if decoded.len() != v_count {
        return Err(AssetError::InvalidAccessor(format!(
            "JOINTS_0 count {} != POSITION count {v_count}",
            decoded.len()
        )));
    }
    Ok(decoded)
}

fn decode_primitive_weights(
    attrs: &JsonValue,
    v_count: usize,
    buffers: &[Cow<'_, [u8]>],
    views: &[BufferViewDef],
    accessors: &[AccessorDef],
) -> Result<Vec<[f32; 4]>, AssetError> {
    let Some(w_acc) = attrs.get("WEIGHTS_0").and_then(JsonValue::as_usize) else {
        return Ok(Vec::new());
    };
    let decoded = read_accessor_vec4(buffers, views, accessors, w_acc)?;
    if decoded.len() != v_count {
        return Err(AssetError::InvalidAccessor(format!(
            "WEIGHTS_0 count {} != POSITION count {v_count}",
            decoded.len()
        )));
    }
    Ok(decoded.into_iter().map(normalize_skin_weights).collect())
}

fn decode_morph_targets(
    p_obj: &JsonValue,
    v_count: usize,
    target_names: &[String],
    buffers: &[Cow<'_, [u8]>],
    views: &[BufferViewDef],
    accessors: &[AccessorDef],
) -> Result<Vec<ImportedMorphTarget>, AssetError> {
    let Some(targets_arr) = p_obj.get("targets").and_then(JsonValue::as_array) else {
        return Ok(Vec::new());
    };
    let mut morph_targets = Vec::with_capacity(targets_arr.len());
    for (ti, t_obj) in targets_arr.iter().enumerate() {
        let position_deltas = match t_obj.get("POSITION").and_then(JsonValue::as_usize) {
            Some(acc) => {
                let d = read_accessor_vec3(buffers, views, accessors, acc)?;
                if d.len() != v_count {
                    return Err(AssetError::InvalidAccessor(format!(
                        "morph POSITION count {} != {v_count}",
                        d.len()
                    )));
                }
                d
            }
            None => vec![[0.0; 3]; v_count],
        };
        let normal_deltas = match t_obj.get("NORMAL").and_then(JsonValue::as_usize) {
            Some(acc) => {
                let d = read_accessor_vec3(buffers, views, accessors, acc)?;
                if d.len() != v_count {
                    return Err(AssetError::InvalidAccessor(format!(
                        "morph NORMAL count {} != {v_count}",
                        d.len()
                    )));
                }
                d
            }
            None => Vec::new(),
        };
        let t_name = target_names
            .get(ti)
            .filter(|s| !s.is_empty())
            .cloned()
            .unwrap_or_else(|| format!("target_{ti}"));
        morph_targets.push(ImportedMorphTarget {
            name: t_name,
            position_deltas,
            normal_deltas,
        });
    }
    Ok(morph_targets)
}
