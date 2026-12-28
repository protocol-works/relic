//! glTF 2.0 node-hierarchy and scene decoders.

use glam::{Mat4, Quat, Vec3};

use super::AssetError;
use super::json::{JsonValue, json_f32_array, parse_json_f32_vec};
use super::types::{ImportedNode, ImportedScene};
use crate::scene::Transform;

pub(super) fn decode_nodes(root: &JsonValue) -> Result<Vec<ImportedNode>, AssetError> {
    let Some(nodes_val) = root.get("nodes") else {
        return Ok(Vec::new());
    };
    let nodes_arr = nodes_val
        .as_array()
        .ok_or_else(|| AssetError::MalformedJson(String::from("'nodes' must be an array")))?;
    let node_count = nodes_arr.len();
    let mut nodes = Vec::with_capacity(node_count);
    for (ni, n_obj) in nodes_arr.iter().enumerate() {
        let name = n_obj
            .get("name")
            .and_then(JsonValue::as_str)
            .unwrap_or("")
            .to_owned();
        let transform = decode_node_transform(ni, n_obj)?;

        let mut children = Vec::new();
        if let Some(ch_val) = n_obj.get("children") {
            let ch_arr = ch_val.as_array().ok_or_else(|| {
                AssetError::MalformedJson(format!("nodes[{ni}].children must be an array"))
            })?;
            children.reserve(ch_arr.len());
            for c_val in ch_arr {
                let c_idx = c_val.as_usize().ok_or_else(|| {
                    AssetError::MalformedJson(format!("nodes[{ni}].children invalid index"))
                })?;
                if c_idx >= node_count || c_idx == ni {
                    return Err(AssetError::MalformedJson(format!(
                        "nodes[{ni}] invalid child node index {c_idx}"
                    )));
                }
                children.push(c_idx);
            }
        }

        let mesh = n_obj.get("mesh").and_then(JsonValue::as_usize);
        let skin = n_obj.get("skin").and_then(JsonValue::as_usize);
        let weights = match n_obj.get("weights") {
            Some(w_val) => parse_json_f32_vec(w_val, &format!("nodes[{ni}].weights"))?,
            None => Vec::new(),
        };

        nodes.push(ImportedNode {
            name,
            transform,
            children,
            mesh,
            skin,
            weights,
        });
    }
    Ok(nodes)
}

fn decode_node_transform(ni: usize, n_obj: &JsonValue) -> Result<Transform, AssetError> {
    if let Some(mat_val) = n_obj.get("matrix") {
        let cols = json_f32_array::<16>(mat_val, &format!("nodes[{ni}].matrix"))?;
        let mat = Mat4::from_cols_array(&cols);
        return Ok(if mat.determinant().abs() > 1e-12 {
            let (scale, rot, pos) = mat.to_scale_rotation_translation();
            Transform {
                position: pos,
                rotation: rot.normalize(),
                scale,
                visible: true,
            }
        } else {
            Transform::from_translation(mat.w_axis.truncate()).with_scale(Vec3::ZERO)
        });
    }

    let position = match n_obj.get("translation") {
        Some(t) => Vec3::from_array(json_f32_array::<3>(t, &format!("nodes[{ni}].translation"))?),
        None => Vec3::ZERO,
    };
    let rotation = match n_obj.get("rotation") {
        Some(r) => {
            let xyzw = json_f32_array::<4>(r, &format!("nodes[{ni}].rotation"))?;
            let q = Quat::from_xyzw(xyzw[0], xyzw[1], xyzw[2], xyzw[3]);
            if q.length_squared() > 1e-12 {
                q.normalize()
            } else {
                Quat::IDENTITY
            }
        }
        None => Quat::IDENTITY,
    };
    let scale = match n_obj.get("scale") {
        Some(s) => Vec3::from_array(json_f32_array::<3>(s, &format!("nodes[{ni}].scale"))?),
        None => Vec3::ONE,
    };
    Ok(Transform {
        position,
        rotation,
        scale,
        visible: true,
    })
}

pub(super) fn decode_scenes(
    root: &JsonValue,
    node_count: usize,
) -> Result<(Vec<ImportedScene>, Option<usize>), AssetError> {
    let mut scenes = Vec::new();
    if let Some(scenes_val) = root.get("scenes") {
        let scenes_arr = scenes_val
            .as_array()
            .ok_or_else(|| AssetError::MalformedJson(String::from("'scenes' must be an array")))?;
        scenes.reserve(scenes_arr.len());
        for (si, s_obj) in scenes_arr.iter().enumerate() {
            let name = s_obj
                .get("name")
                .and_then(JsonValue::as_str)
                .unwrap_or("")
                .to_owned();
            let mut scene_nodes = Vec::new();
            if let Some(ns_val) = s_obj.get("nodes") {
                let ns_arr = ns_val.as_array().ok_or_else(|| {
                    AssetError::MalformedJson(format!("scenes[{si}].nodes must be an array"))
                })?;
                scene_nodes.reserve(ns_arr.len());
                for n_val in ns_arr {
                    let idx = n_val.as_usize().ok_or_else(|| {
                        AssetError::MalformedJson(format!("scenes[{si}].nodes invalid index"))
                    })?;
                    if idx >= node_count {
                        return Err(AssetError::MalformedJson(format!(
                            "scenes[{si}] root node {idx} out of bounds"
                        )));
                    }
                    scene_nodes.push(idx);
                }
            }
            scenes.push(ImportedScene {
                name,
                nodes: scene_nodes,
            });
        }
    }
    let default_scene = match root.get("scene") {
        Some(v) => {
            let idx = v
                .as_usize()
                .ok_or_else(|| AssetError::MalformedJson(String::from("'scene' invalid index")))?;
            if idx >= scenes.len() {
                return Err(AssetError::MalformedJson(format!(
                    "default 'scene' {idx} >= scenes len {}",
                    scenes.len()
                )));
            }
            Some(idx)
        }
        None => (!scenes.is_empty()).then_some(0),
    };
    Ok((scenes, default_scene))
}
