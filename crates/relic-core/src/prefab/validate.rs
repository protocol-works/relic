//! Structural, numeric, and cycle-free hierarchy validation for [`PrefabDocument`].

use std::f32::consts::FRAC_PI_2;

use super::{
    MAX_PREFAB_DEPTH, PREFAB_FORMAT_VERSION, PrefabDocument, PrefabError, PrefabLight, PrefabNode,
    PrefabPrimitive,
};

pub(super) fn validate_document(doc: &PrefabDocument) -> Result<Vec<usize>, PrefabError> {
    if doc.version != PREFAB_FORMAT_VERSION {
        return Err(PrefabError::UnsupportedVersion(doc.version));
    }

    if let Some(cam) = doc.camera {
        if !(cam.eye.is_finite() && cam.target.is_finite() && cam.up.is_finite()) {
            return Err(PrefabError::InvalidField {
                field: String::from("camera"),
                reason: String::from("camera vectors must be finite"),
            });
        }
        if !cam.fov_y_rad.is_finite() || !(0.01..=3.10).contains(&cam.fov_y_rad) {
            return Err(PrefabError::InvalidField {
                field: String::from("camera.fov_y_rad"),
                reason: String::from("fov_y_rad must lie in 0.01..=3.10 radians"),
            });
        }
        if !cam.aspect.is_finite() || cam.aspect <= 0.0 {
            return Err(PrefabError::InvalidField {
                field: String::from("camera.aspect"),
                reason: String::from("aspect must be finite and > 0"),
            });
        }
        if !cam.near.is_finite() || cam.near <= 0.0 || !cam.far.is_finite() || cam.far <= cam.near {
            return Err(PrefabError::InvalidField {
                field: String::from("camera.near"),
                reason: String::from("clip planes must satisfy 0 < near < far"),
            });
        }
    }

    for (i, light) in doc.lights.iter().enumerate() {
        validate_light(light, i)?;
    }

    let n = doc.nodes.len();
    let mut children: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut in_degree: Vec<u8> = vec![0; n];
    let mut already_topological = true;

    for (i, node) in doc.nodes.iter().enumerate() {
        validate_node_fields(node, i)?;
        if let Some(p) = node.parent {
            if p >= n {
                return Err(PrefabError::InvalidHierarchy(format!(
                    "nodes[{i}].parent ({p}) exceeds node count ({n})"
                )));
            }
            if p == i {
                return Err(PrefabError::InvalidHierarchy(format!(
                    "nodes[{i}] cannot be its own parent"
                )));
            }
            if p > i {
                already_topological = false;
            }
            children[p].push(i);
            in_degree[i] = 1;
        }
    }

    let mut bfs_order = Vec::with_capacity(n);
    let mut depths = vec![0_usize; n];
    for (i, &deg) in in_degree.iter().enumerate() {
        if deg == 0 {
            bfs_order.push(i);
        }
    }

    let mut cursor = 0_usize;
    while let Some(&u) = bfs_order.get(cursor) {
        let next_depth = depths[u] + 1;
        for &v in &children[u] {
            if next_depth > MAX_PREFAB_DEPTH {
                return Err(PrefabError::InvalidHierarchy(format!(
                    "node nesting depth exceeds maximum limit ({MAX_PREFAB_DEPTH})"
                )));
            }
            depths[v] = next_depth;
            bfs_order.push(v);
        }
        cursor += 1;
    }

    if bfs_order.len() != n {
        return Err(PrefabError::InvalidHierarchy(String::from(
            "cycle detected in node parent links",
        )));
    }

    if already_topological {
        Ok((0..n).collect())
    } else {
        Ok(bfs_order)
    }
}

fn validate_light(light: &PrefabLight, idx: usize) -> Result<(), PrefabError> {
    let ctx = format!("lights[{idx}]");
    match *light {
        PrefabLight::Directional {
            direction,
            color,
            intensity,
            ..
        } => {
            if !direction.is_finite() || direction.length_squared() < 1e-10 {
                return Err(PrefabError::InvalidField {
                    field: format!("{ctx}.direction"),
                    reason: String::from("direction must be non-zero and finite"),
                });
            }
            if !color.iter().all(|c| c.is_finite() && *c >= 0.0)
                || !intensity.is_finite()
                || intensity < 0.0
            {
                return Err(PrefabError::InvalidField {
                    field: ctx,
                    reason: String::from("color and intensity must be finite and >= 0"),
                });
            }
        }
        PrefabLight::Point {
            position,
            color,
            intensity,
            range,
            ..
        } => {
            if !position.is_finite()
                || !color.iter().all(|c| c.is_finite() && *c >= 0.0)
                || !intensity.is_finite()
                || intensity < 0.0
                || !range.is_finite()
                || range <= 0.0
            {
                return Err(PrefabError::InvalidField {
                    field: ctx,
                    reason: String::from("point light parameters must be finite with range > 0"),
                });
            }
        }
        PrefabLight::Spot {
            position,
            direction,
            color,
            intensity,
            range,
            inner_angle,
            outer_angle,
            ..
        } => {
            if !position.is_finite()
                || !direction.is_finite()
                || direction.length_squared() < 1e-10
                || !color.iter().all(|c| c.is_finite() && *c >= 0.0)
                || !intensity.is_finite()
                || intensity < 0.0
                || !range.is_finite()
                || range <= 0.0
                || !inner_angle.is_finite()
                || !outer_angle.is_finite()
                || inner_angle < 0.0
                || outer_angle < inner_angle
                || outer_angle >= FRAC_PI_2
            {
                return Err(PrefabError::InvalidField {
                    field: ctx,
                    reason: String::from(
                        "spotlight parameters must satisfy range > 0 and 0 <= inner_angle <= outer_angle < pi/2",
                    ),
                });
            }
        }
    }
    Ok(())
}

fn validate_node_fields(node: &PrefabNode, idx: usize) -> Result<(), PrefabError> {
    let tf = node.transform;
    if !(tf.position.is_finite()
        && tf.rotation.is_finite()
        && tf.rotation.length_squared() > 1e-8
        && tf.scale.is_finite())
    {
        return Err(PrefabError::InvalidField {
            field: format!("nodes[{idx}].transform"),
            reason: String::from("transform components must be finite with non-zero quaternion"),
        });
    }
    let Some(mesh) = node.mesh else {
        return Ok(());
    };
    let prim_ok = match mesh.primitive {
        PrefabPrimitive::Box { size } => {
            size.is_finite() && size.x > 0.0 && size.y > 0.0 && size.z > 0.0
        }
        PrefabPrimitive::Sphere { radius, segments } => {
            radius.is_finite() && radius > 0.0 && (3..=512).contains(&segments)
        }
        PrefabPrimitive::Cylinder {
            radius_top,
            radius_bottom,
            height,
            radial_segments,
            ..
        } => {
            radius_top.is_finite()
                && radius_bottom.is_finite()
                && radius_top >= 0.0
                && radius_bottom >= 0.0
                && (radius_top > 0.0 || radius_bottom > 0.0)
                && height.is_finite()
                && height > 0.0
                && (3..=4096).contains(&radial_segments)
        }
        PrefabPrimitive::Capsule {
            radius,
            length,
            cap_segments,
            radial_segments,
        } => {
            radius.is_finite()
                && radius > 0.0
                && length.is_finite()
                && length >= 0.0
                && (2..=256).contains(&cap_segments)
                && (3..=512).contains(&radial_segments)
        }
        PrefabPrimitive::Cone {
            radius,
            height,
            radial_segments,
            ..
        } => {
            radius.is_finite()
                && radius > 0.0
                && height.is_finite()
                && height > 0.0
                && (3..=4096).contains(&radial_segments)
        }
        PrefabPrimitive::Plane { size } => size.is_finite() && size.x > 0.0 && size.y > 0.0,
        PrefabPrimitive::Torus {
            radius,
            tube,
            radial_segments,
            tubular_segments,
        } => {
            radius.is_finite()
                && radius > 0.0
                && tube.is_finite()
                && tube > 0.0
                && (3..=512).contains(&radial_segments)
                && (3..=512).contains(&tubular_segments)
        }
    };
    if !prim_ok {
        return Err(PrefabError::InvalidField {
            field: format!("nodes[{idx}].mesh.primitive"),
            reason: String::from("primitive dimensions or segment counts are out of range"),
        });
    }
    let mat = mesh.material;
    let mat_ok = mat.albedo.iter().all(|c| c.is_finite() && *c >= 0.0)
        && (0.0..=1.0).contains(&mat.metallic)
        && (0.0..=1.0).contains(&mat.roughness)
        && mat.emissive.is_finite()
        && mat.emissive >= 0.0
        && (0.0..=1.0).contains(&mat.opacity)
        && (0.0..=1.0).contains(&mat.clearcoat)
        && (0.0..=1.0).contains(&mat.clearcoat_roughness)
        && mat.rim.is_finite();
    if !mat_ok {
        return Err(PrefabError::InvalidField {
            field: format!("nodes[{idx}].mesh.material"),
            reason: String::from("material PBR factors are non-finite or out of range"),
        });
    }
    Ok(())
}
