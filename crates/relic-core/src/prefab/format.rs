//! Deterministic `.relicscene` JSON serializer and typed schema decoder.

use std::fmt::Write as _;

use glam::{Quat, Vec2, Vec3};

use super::json_lex::{JsonVal, StrictJsonParser, push_f32, push_f32_array, push_quoted};
use super::validate::validate_document;
use super::{
    PREFAB_FORMAT_VERSION, PrefabCamera, PrefabDocument, PrefabError, PrefabLight, PrefabMaterial,
    PrefabMesh, PrefabNode, PrefabPrimitive,
};
use crate::material::BlendMode;
use crate::scene::Transform;

const fn blend_mode_str(mode: BlendMode) -> &'static str {
    match mode {
        BlendMode::Opaque => "opaque",
        BlendMode::Alpha => "alpha",
        BlendMode::Additive => "additive",
    }
}

fn parse_blend_mode(raw: &str, field: &str) -> Result<BlendMode, PrefabError> {
    match raw {
        "opaque" => Ok(BlendMode::Opaque),
        "alpha" => Ok(BlendMode::Alpha),
        "additive" => Ok(BlendMode::Additive),
        other => Err(PrefabError::InvalidField {
            field: field.to_owned(),
            reason: format!("unknown blend_mode '{other}' (expected opaque, alpha, or additive)"),
        }),
    }
}

#[expect(
    clippy::let_underscore_must_use,
    reason = "fmt::Write on String is infallible"
)]
pub(super) fn serialize_document(doc: &PrefabDocument) -> String {
    let mut out = String::with_capacity(512 + doc.nodes.len() * 280 + doc.lights.len() * 140);
    out.push_str("{\n");
    out.push_str("  \"format\": \"relicscene\",\n");
    let _ = writeln!(out, "  \"version\": {},", doc.version);
    out.push_str("  \"name\": ");
    push_quoted(&mut out, &doc.name);
    out.push_str(",\n");
    let _ = writeln!(
        out,
        "  \"background_hex\": \"#{:06x}\",",
        doc.background_hex & 0xff_ffff
    );

    match doc.camera {
        Some(cam) => {
            out.push_str("  \"camera\": {\n");
            out.push_str("    \"eye\": ");
            push_f32_array(&mut out, &cam.eye.to_array());
            out.push_str(",\n    \"target\": ");
            push_f32_array(&mut out, &cam.target.to_array());
            out.push_str(",\n    \"up\": ");
            push_f32_array(&mut out, &cam.up.to_array());
            out.push_str(",\n    \"fov_y_rad\": ");
            push_f32(&mut out, cam.fov_y_rad);
            out.push_str(",\n    \"aspect\": ");
            push_f32(&mut out, cam.aspect);
            out.push_str(",\n    \"near\": ");
            push_f32(&mut out, cam.near);
            out.push_str(",\n    \"far\": ");
            push_f32(&mut out, cam.far);
            out.push_str("\n  },\n");
        }
        None => out.push_str("  \"camera\": null,\n"),
    }

    if doc.lights.is_empty() {
        out.push_str("  \"lights\": [],\n");
    } else {
        out.push_str("  \"lights\": [\n");
        for (i, light) in doc.lights.iter().enumerate() {
            serialize_light(&mut out, light);
            if i + 1 < doc.lights.len() {
                out.push_str(",\n");
            } else {
                out.push('\n');
            }
        }
        out.push_str("  ],\n");
    }

    if doc.nodes.is_empty() {
        out.push_str("  \"nodes\": []\n");
    } else {
        out.push_str("  \"nodes\": [\n");
        for (i, node) in doc.nodes.iter().enumerate() {
            serialize_node(&mut out, node);
            if i + 1 < doc.nodes.len() {
                out.push_str(",\n");
            } else {
                out.push('\n');
            }
        }
        out.push_str("  ]\n");
    }

    out.push_str("}\n");
    out
}

#[expect(
    clippy::let_underscore_must_use,
    reason = "fmt::Write on String is infallible"
)]
fn serialize_light(out: &mut String, light: &PrefabLight) {
    out.push_str("    {\n");
    match *light {
        PrefabLight::Directional {
            direction,
            color,
            intensity,
            cast_shadow,
        } => {
            out.push_str("      \"kind\": \"directional\",\n      \"direction\": ");
            push_f32_array(out, &direction.to_array());
            out.push_str(",\n      \"color\": ");
            push_f32_array(out, &color);
            out.push_str(",\n      \"intensity\": ");
            push_f32(out, intensity);
            let _ = write!(out, ",\n      \"cast_shadow\": {cast_shadow}\n    }}");
        }
        PrefabLight::Point {
            position,
            color,
            intensity,
            range,
            cast_shadow,
        } => {
            out.push_str("      \"kind\": \"point\",\n      \"position\": ");
            push_f32_array(out, &position.to_array());
            out.push_str(",\n      \"color\": ");
            push_f32_array(out, &color);
            out.push_str(",\n      \"intensity\": ");
            push_f32(out, intensity);
            out.push_str(",\n      \"range\": ");
            push_f32(out, range);
            let _ = write!(out, ",\n      \"cast_shadow\": {cast_shadow}\n    }}");
        }
        PrefabLight::Spot {
            position,
            direction,
            color,
            intensity,
            range,
            inner_angle,
            outer_angle,
            cast_shadow,
        } => {
            out.push_str("      \"kind\": \"spot\",\n      \"position\": ");
            push_f32_array(out, &position.to_array());
            out.push_str(",\n      \"direction\": ");
            push_f32_array(out, &direction.to_array());
            out.push_str(",\n      \"color\": ");
            push_f32_array(out, &color);
            out.push_str(",\n      \"intensity\": ");
            push_f32(out, intensity);
            out.push_str(",\n      \"range\": ");
            push_f32(out, range);
            out.push_str(",\n      \"inner_angle\": ");
            push_f32(out, inner_angle);
            out.push_str(",\n      \"outer_angle\": ");
            push_f32(out, outer_angle);
            let _ = write!(out, ",\n      \"cast_shadow\": {cast_shadow}\n    }}");
        }
    }
}

#[expect(
    clippy::let_underscore_must_use,
    reason = "fmt::Write on String is infallible"
)]
fn serialize_node(out: &mut String, node: &PrefabNode) {
    out.push_str("    {\n      \"name\": ");
    push_quoted(out, &node.name);
    match node.parent {
        Some(parent) => {
            let _ = writeln!(out, ",\n      \"parent\": {parent},");
        }
        None => out.push_str(",\n      \"parent\": null,\n"),
    }
    let tf = node.transform;
    out.push_str("      \"transform\": {\n        \"position\": ");
    push_f32_array(out, &tf.position.to_array());
    out.push_str(",\n        \"rotation\": ");
    push_f32_array(out, &tf.rotation.to_array());
    out.push_str(",\n        \"scale\": ");
    push_f32_array(out, &tf.scale.to_array());
    let _ = writeln!(out, ",\n        \"visible\": {}\n      }},", tf.visible);

    match node.mesh {
        None => out.push_str("      \"mesh\": null\n    }"),
        Some(mesh) => {
            out.push_str("      \"mesh\": {\n        \"primitive\": ");
            serialize_primitive(out, mesh.primitive);
            out.push_str(",\n        \"material\": ");
            serialize_material(out, &mesh.material);
            let _ = write!(
                out,
                ",\n        \"cast_shadow\": {},\n        \"receive_shadow\": {},\n        \"pickable\": {}\n      }}\n    }}",
                mesh.cast_shadow, mesh.receive_shadow, mesh.pickable
            );
        }
    }
}

#[expect(
    clippy::let_underscore_must_use,
    reason = "fmt::Write on String is infallible"
)]
fn serialize_primitive(out: &mut String, prim: PrefabPrimitive) {
    match prim {
        PrefabPrimitive::Box { size } => {
            out.push_str("{ \"kind\": \"box\", \"size\": ");
            push_f32_array(out, &size.to_array());
            out.push_str(" }");
        }
        PrefabPrimitive::Sphere { radius, segments } => {
            out.push_str("{ \"kind\": \"sphere\", \"radius\": ");
            push_f32(out, radius);
            let _ = write!(out, ", \"segments\": {segments} }}");
        }
        PrefabPrimitive::Cylinder {
            radius_top,
            radius_bottom,
            height,
            radial_segments,
            open_ended,
        } => {
            out.push_str("{ \"kind\": \"cylinder\", \"radius_top\": ");
            push_f32(out, radius_top);
            out.push_str(", \"radius_bottom\": ");
            push_f32(out, radius_bottom);
            out.push_str(", \"height\": ");
            push_f32(out, height);
            let _ = write!(
                out,
                ", \"radial_segments\": {radial_segments}, \"open_ended\": {open_ended} }}"
            );
        }
        PrefabPrimitive::Capsule {
            radius,
            length,
            cap_segments,
            radial_segments,
        } => {
            out.push_str("{ \"kind\": \"capsule\", \"radius\": ");
            push_f32(out, radius);
            out.push_str(", \"length\": ");
            push_f32(out, length);
            let _ = write!(
                out,
                ", \"cap_segments\": {cap_segments}, \"radial_segments\": {radial_segments} }}"
            );
        }
        PrefabPrimitive::Cone {
            radius,
            height,
            radial_segments,
            open_ended,
        } => {
            out.push_str("{ \"kind\": \"cone\", \"radius\": ");
            push_f32(out, radius);
            out.push_str(", \"height\": ");
            push_f32(out, height);
            let _ = write!(
                out,
                ", \"radial_segments\": {radial_segments}, \"open_ended\": {open_ended} }}"
            );
        }
        PrefabPrimitive::Plane { size } => {
            out.push_str("{ \"kind\": \"plane\", \"size\": ");
            push_f32_array(out, &size.to_array());
            out.push_str(" }");
        }
        PrefabPrimitive::Torus {
            radius,
            tube,
            radial_segments,
            tubular_segments,
        } => {
            out.push_str("{ \"kind\": \"torus\", \"radius\": ");
            push_f32(out, radius);
            out.push_str(", \"tube\": ");
            push_f32(out, tube);
            let _ = write!(
                out,
                ", \"radial_segments\": {radial_segments}, \"tubular_segments\": {tubular_segments} }}"
            );
        }
    }
}

#[expect(
    clippy::let_underscore_must_use,
    reason = "fmt::Write on String is infallible"
)]
fn serialize_material(out: &mut String, mat: &PrefabMaterial) {
    out.push_str("{\n          \"albedo\": ");
    push_f32_array(out, &mat.albedo);
    out.push_str(",\n          \"metallic\": ");
    push_f32(out, mat.metallic);
    out.push_str(",\n          \"roughness\": ");
    push_f32(out, mat.roughness);
    out.push_str(",\n          \"emissive\": ");
    push_f32(out, mat.emissive);
    out.push_str(",\n          \"opacity\": ");
    push_f32(out, mat.opacity);
    out.push_str(",\n          \"clearcoat\": ");
    push_f32(out, mat.clearcoat);
    out.push_str(",\n          \"clearcoat_roughness\": ");
    push_f32(out, mat.clearcoat_roughness);
    out.push_str(",\n          \"rim\": ");
    push_f32(out, mat.rim);
    let _ = write!(
        out,
        ",\n          \"blend_mode\": \"{}\",\n          \"double_sided\": {}\n        }}",
        blend_mode_str(mat.blend_mode),
        mat.double_sided
    );
}

fn req_f32_array<const N: usize>(
    obj: &JsonVal,
    key: &'static str,
    ctx: &str,
) -> Result<[f32; N], PrefabError> {
    let val = obj.get(key).ok_or(PrefabError::MissingField(key))?;
    let arr = val.as_array().ok_or_else(|| PrefabError::InvalidField {
        field: format!("{ctx}.{key}"),
        reason: format!("expected array of {N} numbers"),
    })?;
    if arr.len() != N {
        return Err(PrefabError::InvalidField {
            field: format!("{ctx}.{key}"),
            reason: format!("expected {N} numbers, found {}", arr.len()),
        });
    }
    let mut out = [0.0_f32; N];
    for (i, item) in arr.iter().enumerate() {
        out[i] = item.as_f32().ok_or_else(|| PrefabError::InvalidField {
            field: format!("{ctx}.{key}[{i}]"),
            reason: String::from("expected finite f32 number"),
        })?;
    }
    Ok(out)
}

fn req_f32(obj: &JsonVal, key: &'static str, ctx: &str) -> Result<f32, PrefabError> {
    let val = obj.get(key).ok_or(PrefabError::MissingField(key))?;
    val.as_f32().ok_or_else(|| PrefabError::InvalidField {
        field: format!("{ctx}.{key}"),
        reason: String::from("expected finite f32 number"),
    })
}

fn req_u32(obj: &JsonVal, key: &'static str, ctx: &str) -> Result<u32, PrefabError> {
    let val = obj.get(key).ok_or(PrefabError::MissingField(key))?;
    val.as_u32().ok_or_else(|| PrefabError::InvalidField {
        field: format!("{ctx}.{key}"),
        reason: String::from("expected non-negative u32 integer"),
    })
}

fn opt_bool(obj: &JsonVal, key: &str, default: bool, ctx: &str) -> Result<bool, PrefabError> {
    match obj.get(key) {
        None => Ok(default),
        Some(v) => v.as_bool().ok_or_else(|| PrefabError::InvalidField {
            field: format!("{ctx}.{key}"),
            reason: String::from("expected boolean"),
        }),
    }
}

fn parse_hex_color(val: &JsonVal, field: &str) -> Result<u32, PrefabError> {
    if let Some(n) = val.as_u32() {
        if n <= 0xff_ffff {
            return Ok(n);
        }
        return Err(PrefabError::InvalidField {
            field: field.to_owned(),
            reason: format!("hex color 0x{n:x} exceeds 0xffffff"),
        });
    }
    let Some(s) = val.as_str() else {
        return Err(PrefabError::InvalidField {
            field: field.to_owned(),
            reason: String::from("expected '#RRGGBB' hex string or 24-bit integer"),
        });
    };
    let hex_digits = s
        .strip_prefix('#')
        .or_else(|| s.strip_prefix("0x"))
        .or_else(|| s.strip_prefix("0X"))
        .unwrap_or(s);
    if hex_digits.len() != 6 || !hex_digits.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(PrefabError::InvalidField {
            field: field.to_owned(),
            reason: format!("invalid 6-digit hex color '{s}'"),
        });
    }
    u32::from_str_radix(hex_digits, 16).map_err(|_| PrefabError::InvalidField {
        field: field.to_owned(),
        reason: format!("invalid hex color '{s}'"),
    })
}

pub(super) fn parse_document(src: &str) -> Result<PrefabDocument, PrefabError> {
    let root = StrictJsonParser::new(src).parse_root()?;
    if root.as_object().is_none() {
        return Err(PrefabError::InvalidField {
            field: String::from("root"),
            reason: String::from(".relicscene root must be a JSON object"),
        });
    }
    if let Some(fmt_val) = root.get("format")
        && fmt_val.as_str() != Some("relicscene")
    {
        return Err(PrefabError::InvalidField {
            field: String::from("format"),
            reason: String::from("expected format \"relicscene\""),
        });
    }
    let version = root
        .get("version")
        .ok_or(PrefabError::MissingField("version"))?
        .as_u32()
        .ok_or_else(|| PrefabError::InvalidField {
            field: String::from("version"),
            reason: String::from("expected integer version"),
        })?;
    if version != PREFAB_FORMAT_VERSION {
        return Err(PrefabError::UnsupportedVersion(version));
    }

    let name = match root.get("name") {
        Some(v) => v
            .as_str()
            .ok_or_else(|| PrefabError::InvalidField {
                field: String::from("name"),
                reason: String::from("expected string"),
            })?
            .to_owned(),
        None => String::from("Relic Scene"),
    };

    let background_hex = match root.get("background_hex") {
        Some(v) => parse_hex_color(v, "background_hex")?,
        None => 0x07080b,
    };

    let camera = match root.get("camera") {
        None | Some(JsonVal::Null) => None,
        Some(cam_obj) => Some(parse_camera(cam_obj)?),
    };

    let lights = match root.get("lights") {
        None => Vec::new(),
        Some(val) => {
            let items = val.as_array().ok_or_else(|| PrefabError::InvalidField {
                field: String::from("lights"),
                reason: String::from("expected array of light objects"),
            })?;
            let mut out = Vec::with_capacity(items.len());
            for (i, item) in items.iter().enumerate() {
                out.push(parse_light(item, i)?);
            }
            out
        }
    };

    let nodes_val = root
        .get("nodes")
        .ok_or(PrefabError::MissingField("nodes"))?;
    let node_items = nodes_val
        .as_array()
        .ok_or_else(|| PrefabError::InvalidField {
            field: String::from("nodes"),
            reason: String::from("expected array of node objects"),
        })?;
    let mut nodes = Vec::with_capacity(node_items.len());
    for (i, item) in node_items.iter().enumerate() {
        nodes.push(parse_node(item, i)?);
    }

    let doc = PrefabDocument {
        version,
        name,
        background_hex,
        nodes,
        lights,
        camera,
    };
    let _ = validate_document(&doc)?;
    Ok(doc)
}

fn parse_camera(obj: &JsonVal) -> Result<PrefabCamera, PrefabError> {
    if obj.as_object().is_none() {
        return Err(PrefabError::InvalidField {
            field: String::from("camera"),
            reason: String::from("expected camera object or null"),
        });
    }
    Ok(PrefabCamera {
        eye: Vec3::from_array(req_f32_array(obj, "eye", "camera")?),
        target: Vec3::from_array(req_f32_array(obj, "target", "camera")?),
        up: match obj.get("up") {
            Some(_) => Vec3::from_array(req_f32_array(obj, "up", "camera")?),
            None => Vec3::Y,
        },
        fov_y_rad: req_f32(obj, "fov_y_rad", "camera")?,
        aspect: match obj.get("aspect") {
            Some(_) => req_f32(obj, "aspect", "camera")?,
            None => 16.0 / 9.0,
        },
        near: req_f32(obj, "near", "camera")?,
        far: req_f32(obj, "far", "camera")?,
    })
}

fn parse_light(obj: &JsonVal, idx: usize) -> Result<PrefabLight, PrefabError> {
    let ctx = format!("lights[{idx}]");
    if obj.as_object().is_none() {
        return Err(PrefabError::InvalidField {
            field: ctx,
            reason: String::from("expected light object"),
        });
    }
    let kind = obj
        .get("kind")
        .ok_or(PrefabError::MissingField("kind"))?
        .as_str()
        .ok_or_else(|| PrefabError::InvalidField {
            field: format!("{ctx}.kind"),
            reason: String::from("expected string light kind"),
        })?;
    let color = req_f32_array::<3>(obj, "color", &ctx)?;
    let intensity = req_f32(obj, "intensity", &ctx)?;
    let cast_shadow = opt_bool(obj, "cast_shadow", false, &ctx)?;
    match kind {
        "directional" => Ok(PrefabLight::Directional {
            direction: Vec3::from_array(req_f32_array(obj, "direction", &ctx)?),
            color,
            intensity,
            cast_shadow,
        }),
        "point" => Ok(PrefabLight::Point {
            position: Vec3::from_array(req_f32_array(obj, "position", &ctx)?),
            color,
            intensity,
            range: req_f32(obj, "range", &ctx)?,
            cast_shadow,
        }),
        "spot" => Ok(PrefabLight::Spot {
            position: Vec3::from_array(req_f32_array(obj, "position", &ctx)?),
            direction: Vec3::from_array(req_f32_array(obj, "direction", &ctx)?),
            color,
            intensity,
            range: req_f32(obj, "range", &ctx)?,
            inner_angle: req_f32(obj, "inner_angle", &ctx)?,
            outer_angle: req_f32(obj, "outer_angle", &ctx)?,
            cast_shadow,
        }),
        other => Err(PrefabError::InvalidField {
            field: format!("{ctx}.kind"),
            reason: format!("unknown light kind '{other}' (expected directional, point, or spot)"),
        }),
    }
}

fn parse_node(obj: &JsonVal, idx: usize) -> Result<PrefabNode, PrefabError> {
    let ctx = format!("nodes[{idx}]");
    if obj.as_object().is_none() {
        return Err(PrefabError::InvalidField {
            field: ctx,
            reason: String::from("expected node object"),
        });
    }
    let name = obj
        .get("name")
        .ok_or(PrefabError::MissingField("name"))?
        .as_str()
        .ok_or_else(|| PrefabError::InvalidField {
            field: format!("{ctx}.name"),
            reason: String::from("expected string node name"),
        })?
        .to_owned();

    let parent = match obj.get("parent") {
        None | Some(JsonVal::Null) => None,
        Some(v) => Some(v.as_usize().ok_or_else(|| PrefabError::InvalidField {
            field: format!("{ctx}.parent"),
            reason: String::from("expected non-negative parent index or null"),
        })?),
    };

    let transform = match obj.get("transform") {
        None => Transform::IDENTITY,
        Some(tf_obj) => parse_transform(tf_obj, &format!("{ctx}.transform"))?,
    };

    let mesh = match obj.get("mesh") {
        None | Some(JsonVal::Null) => None,
        Some(mesh_obj) => Some(parse_mesh(mesh_obj, &format!("{ctx}.mesh"))?),
    };

    Ok(PrefabNode {
        name,
        parent,
        transform,
        mesh,
    })
}

fn parse_transform(obj: &JsonVal, ctx: &str) -> Result<Transform, PrefabError> {
    if obj.as_object().is_none() {
        return Err(PrefabError::InvalidField {
            field: ctx.to_owned(),
            reason: String::from("expected transform object"),
        });
    }
    let position = match obj.get("position") {
        Some(_) => Vec3::from_array(req_f32_array(obj, "position", ctx)?),
        None => Vec3::ZERO,
    };
    let rotation = match obj.get("rotation") {
        Some(_) => Quat::from_array(req_f32_array(obj, "rotation", ctx)?),
        None => Quat::IDENTITY,
    };
    let scale = match obj.get("scale") {
        Some(_) => Vec3::from_array(req_f32_array(obj, "scale", ctx)?),
        None => Vec3::ONE,
    };
    let visible = opt_bool(obj, "visible", true, ctx)?;
    Ok(Transform {
        position,
        rotation,
        scale,
        visible,
    })
}

fn parse_mesh(obj: &JsonVal, ctx: &str) -> Result<PrefabMesh, PrefabError> {
    if obj.as_object().is_none() {
        return Err(PrefabError::InvalidField {
            field: ctx.to_owned(),
            reason: String::from("expected mesh object"),
        });
    }
    let prim_obj = obj
        .get("primitive")
        .ok_or(PrefabError::MissingField("primitive"))?;
    let primitive = parse_primitive(prim_obj, &format!("{ctx}.primitive"))?;
    let material = match obj.get("material") {
        Some(mat_obj) => parse_material(mat_obj, &format!("{ctx}.material"))?,
        None => PrefabMaterial::default(),
    };
    Ok(PrefabMesh {
        primitive,
        material,
        cast_shadow: opt_bool(obj, "cast_shadow", true, ctx)?,
        receive_shadow: opt_bool(obj, "receive_shadow", true, ctx)?,
        pickable: opt_bool(obj, "pickable", true, ctx)?,
    })
}

fn parse_primitive(obj: &JsonVal, ctx: &str) -> Result<PrefabPrimitive, PrefabError> {
    if obj.as_object().is_none() {
        return Err(PrefabError::InvalidField {
            field: ctx.to_owned(),
            reason: String::from("expected primitive object"),
        });
    }
    let kind = obj
        .get("kind")
        .ok_or(PrefabError::MissingField("kind"))?
        .as_str()
        .ok_or_else(|| PrefabError::InvalidField {
            field: format!("{ctx}.kind"),
            reason: String::from("expected string primitive kind"),
        })?;
    match kind {
        "box" => Ok(PrefabPrimitive::Box {
            size: Vec3::from_array(req_f32_array(obj, "size", ctx)?),
        }),
        "sphere" => Ok(PrefabPrimitive::Sphere {
            radius: req_f32(obj, "radius", ctx)?,
            segments: req_u32(obj, "segments", ctx)?,
        }),
        "cylinder" => Ok(PrefabPrimitive::Cylinder {
            radius_top: req_f32(obj, "radius_top", ctx)?,
            radius_bottom: req_f32(obj, "radius_bottom", ctx)?,
            height: req_f32(obj, "height", ctx)?,
            radial_segments: req_u32(obj, "radial_segments", ctx)?,
            open_ended: opt_bool(obj, "open_ended", false, ctx)?,
        }),
        "capsule" => Ok(PrefabPrimitive::Capsule {
            radius: req_f32(obj, "radius", ctx)?,
            length: req_f32(obj, "length", ctx)?,
            cap_segments: req_u32(obj, "cap_segments", ctx)?,
            radial_segments: req_u32(obj, "radial_segments", ctx)?,
        }),
        "cone" => Ok(PrefabPrimitive::Cone {
            radius: req_f32(obj, "radius", ctx)?,
            height: req_f32(obj, "height", ctx)?,
            radial_segments: req_u32(obj, "radial_segments", ctx)?,
            open_ended: opt_bool(obj, "open_ended", false, ctx)?,
        }),
        "plane" => Ok(PrefabPrimitive::Plane {
            size: Vec2::from_array(req_f32_array(obj, "size", ctx)?),
        }),
        "torus" => Ok(PrefabPrimitive::Torus {
            radius: req_f32(obj, "radius", ctx)?,
            tube: req_f32(obj, "tube", ctx)?,
            radial_segments: req_u32(obj, "radial_segments", ctx)?,
            tubular_segments: req_u32(obj, "tubular_segments", ctx)?,
        }),
        other => Err(PrefabError::InvalidField {
            field: format!("{ctx}.kind"),
            reason: format!("unknown primitive kind '{other}'"),
        }),
    }
}

fn parse_material(obj: &JsonVal, ctx: &str) -> Result<PrefabMaterial, PrefabError> {
    if obj.as_object().is_none() {
        return Err(PrefabError::InvalidField {
            field: ctx.to_owned(),
            reason: String::from("expected material object"),
        });
    }
    let def = PrefabMaterial::default();
    let albedo = match obj.get("albedo") {
        Some(_) => req_f32_array(obj, "albedo", ctx)?,
        None => def.albedo,
    };
    let opt_f32 = |key: &'static str, fallback: f32| -> Result<f32, PrefabError> {
        match obj.get(key) {
            Some(_) => req_f32(obj, key, ctx),
            None => Ok(fallback),
        }
    };
    let blend_mode = match obj.get("blend_mode") {
        None => def.blend_mode,
        Some(v) => {
            let s = v.as_str().ok_or_else(|| PrefabError::InvalidField {
                field: format!("{ctx}.blend_mode"),
                reason: String::from("expected string blend_mode"),
            })?;
            parse_blend_mode(s, &format!("{ctx}.blend_mode"))?
        }
    };
    Ok(PrefabMaterial {
        albedo,
        metallic: opt_f32("metallic", def.metallic)?,
        roughness: opt_f32("roughness", def.roughness)?,
        emissive: opt_f32("emissive", def.emissive)?,
        opacity: opt_f32("opacity", def.opacity)?,
        clearcoat: opt_f32("clearcoat", def.clearcoat)?,
        clearcoat_roughness: opt_f32("clearcoat_roughness", def.clearcoat_roughness)?,
        rim: opt_f32("rim", def.rim)?,
        blend_mode,
        double_sided: opt_bool(obj, "double_sided", def.double_sided, ctx)?,
    })
}
