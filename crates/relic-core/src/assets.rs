//! Zero-dependency 3D asset loaders and writers for Wavefront `.obj` / `.mtl` and glTF 2.0
//! (`.gltf` JSON + `.glb` binary containers), including hierarchy, PBR materials, textures,
//! morph targets, skeletal skinning attributes, keyframe animation channels, and [`GlbBuilder`].

use std::collections::HashMap;
use std::fmt::{self, Write as _};
use std::fs;
use std::path::Path;

use glam::{Mat4, Quat, Vec3};

use crate::animation::{
    AnimationClip, AnimationMixer, ClipId, Interpolation, KeyframeTrack, TrackTarget, TrackValues,
};
use crate::color::srgb_to_linear;
use crate::geometry::{Geometry, MeshData, Vertex};
use crate::material::{BlendMode, StandardMaterial};
use crate::scene::{NodeId, Transform};
use crate::skin::{MorphTarget, Skeleton, SkinnedMesh};
use crate::texture::{Texture2D, TextureFilter, TextureId, TextureWrap};
use crate::world::{Mesh, Scene};

/// Maximum vertex count per [`MeshData`] submesh chunk (`u16::MAX = 65535`).
pub const MAX_SUBMESH_VERTICES: usize = u16::MAX as usize;

const GLB_MAGIC: u32 = 0x4654_6C67;
const GLB_VERSION_2: u32 = 2;
const GLB_CHUNK_JSON: u32 = 0x4E4F_534A;
const GLB_CHUNK_BIN: u32 = 0x004E_4942;

const COMPONENT_I8: u32 = 5120;
const COMPONENT_U8: u32 = 5121;
const COMPONENT_I16: u32 = 5122;
const COMPONENT_U16: u32 = 5123;
const COMPONENT_U32: u32 = 5125;
const COMPONENT_F32: u32 = 5126;

const MAX_JSON_DEPTH: usize = 128;

// ============================================================================
// 1. AssetError
// ============================================================================

/// Error returned when parsing, resolving, or decoding a 3D asset fails.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AssetError {
    /// Filesystem I/O or external URI resolution error.
    Io(String),
    /// Binary container does not start with the expected magic signature (`glTF` `0x46546C67`).
    InvalidMagic,
    /// Binary or JSON container targets an unsupported specification version.
    UnsupportedVersion(u32),
    /// Malformed or schema-invalid JSON document.
    MalformedJson(String),
    /// Malformed Wavefront `.obj` or `.mtl` directive or out-of-range face index.
    MalformedObj(String),
    /// Malformed or truncated Radiance `.hdr` (`RGBE`) environment map.
    MalformedHdr(String),
    /// Referenced glTF buffer index is missing, unresolved, or truncated.
    MissingBuffer(usize),
    /// Referenced glTF `bufferView` or `accessor` is out of bounds or uses an invalid layout.
    InvalidAccessor(String),
    /// Malformed RFC-4648 base64 string or `data:` URI.
    Base64(String),
}

impl fmt::Display for AssetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(msg) => write!(f, "asset I/O error: {msg}"),
            Self::InvalidMagic => write!(f, "invalid binary glTF magic header"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported asset version: {v}"),
            Self::MalformedJson(msg) => write!(f, "malformed glTF JSON: {msg}"),
            Self::MalformedObj(msg) => write!(f, "malformed Wavefront OBJ/MTL: {msg}"),
            Self::MalformedHdr(msg) => write!(f, "malformed Radiance HDR: {msg}"),
            Self::MissingBuffer(idx) => write!(f, "missing or truncated glTF buffer {idx}"),
            Self::InvalidAccessor(msg) => write!(f, "invalid glTF accessor/bufferView: {msg}"),
            Self::Base64(msg) => write!(f, "invalid base64 data: {msg}"),
        }
    }
}

impl std::error::Error for AssetError {}

// ============================================================================
// 2. Wavefront OBJ + MTL Loader & Exporter
// ============================================================================

/// One `u16`-indexed triangle mesh chunk decoded from a Wavefront `.obj` object/group and material.
#[derive(Clone, Debug, PartialEq)]
pub struct ObjSubmesh {
    /// Object or group name (`o` / `g`, defaulting to `"default"`).
    pub name: String,
    /// Optional `.mtl` material identifier selected via `usemtl`.
    pub material_name: Option<String>,
    /// Indexed triangle mesh (`vertices.len() <= 65535`, outward counter-clockwise normals).
    pub mesh: MeshData,
}

/// Alias for [`ObjSubmesh`] representing a named object/group submesh in an [`ObjAsset`].
pub type ObjObject = ObjSubmesh;

/// Decoded Wavefront `.obj` asset with `u16`-safe submeshes and optional `.mtl` PBR materials.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ObjAsset {
    /// Decoded submeshes (split automatically whenever unique vertices exceed `65535`).
    pub submeshes: Vec<ObjSubmesh>,
    /// Material library filenames referenced via `mtllib`.
    pub material_libs: Vec<String>,
    /// Resolved PBR materials keyed by `newmtl` material name.
    pub materials: HashMap<String, StandardMaterial>,
}

impl ObjAsset {
    /// Slice of decoded [`ObjSubmesh`] objects in this asset.
    #[inline]
    pub fn objects(&self) -> &[ObjSubmesh] {
        &self.submeshes
    }

    /// Resolves the [`StandardMaterial`] for `submesh`, falling back to [`StandardMaterial::default`].
    pub fn material_for(&self, submesh: &ObjSubmesh) -> StandardMaterial {
        submesh
            .material_name
            .as_deref()
            .and_then(|name| self.materials.get(name))
            .copied()
            .unwrap_or_default()
    }

    /// Spawns all submeshes into `scene` with their matched [`StandardMaterial`]s, creating a
    /// shared root group when multiple submeshes are present, and returns the spawned mesh [`NodeId`]s.
    pub fn instantiate_into(&self, scene: &mut Scene) -> Vec<NodeId> {
        if self.submeshes.is_empty() {
            return Vec::new();
        }
        if self.submeshes.len() == 1 {
            let sub = &self.submeshes[0];
            let mat = self.material_for(sub);
            let id = scene.add_mesh(
                Mesh::new(Geometry::custom(sub.mesh.clone()), mat).with_name(sub.name.clone()),
            );
            return vec![id];
        }
        let root = scene.add_group("obj_asset", Transform::IDENTITY);
        self.instantiate_under(scene, root)
    }

    /// Spawns all submeshes as child [`Mesh`] nodes under `parent` and returns their [`NodeId`]s.
    pub fn instantiate_under(&self, scene: &mut Scene, parent: NodeId) -> Vec<NodeId> {
        let mut ids = Vec::with_capacity(self.submeshes.len());
        for sub in &self.submeshes {
            let mat = self.material_for(sub);
            let id = scene.add_mesh_to(
                parent,
                Mesh::new(Geometry::custom(sub.mesh.clone()), mat).with_name(sub.name.clone()),
            );
            ids.push(id);
        }
        ids
    }
}

#[inline]
fn canonical_f32_bits(v: f32) -> u32 {
    if v == 0.0 { 0 } else { v.to_bits() }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct ObjVertKey {
    pos_idx: usize,
    uv_bits: [u32; 2],
    norm_bits: [u32; 3],
}

struct ObjChunkBuilder {
    name: String,
    material_name: Option<String>,
    vertices: Vec<Vertex>,
    indices: Vec<u16>,
    dedup: HashMap<ObjVertKey, u16>,
}

impl ObjChunkBuilder {
    fn new(name: String, material_name: Option<String>) -> Self {
        Self {
            name,
            material_name,
            vertices: Vec::new(),
            indices: Vec::new(),
            dedup: HashMap::new(),
        }
    }

    fn is_empty(&self) -> bool {
        self.indices.is_empty()
    }

    fn reset_keep_group(&mut self) {
        self.vertices.clear();
        self.indices.clear();
        self.dedup.clear();
    }

    fn take_submesh(&mut self) -> Option<ObjSubmesh> {
        if self.is_empty() {
            return None;
        }
        let mesh = MeshData::new(
            std::mem::take(&mut self.vertices),
            std::mem::take(&mut self.indices),
        );
        self.dedup.clear();
        Some(ObjSubmesh {
            name: self.name.clone(),
            material_name: self.material_name.clone(),
            mesh,
        })
    }

    fn push_triangle(
        &mut self,
        tri: [(ObjVertKey, Vertex); 3],
        out_submeshes: &mut Vec<ObjSubmesh>,
    ) {
        let mut needed = 0usize;
        let keys = [tri[0].0, tri[1].0, tri[2].0];
        for i in 0..3 {
            let duplicate_in_tri = (0..i).any(|j| keys[j] == keys[i]);
            if !duplicate_in_tri && !self.dedup.contains_key(&keys[i]) {
                needed += 1;
            }
        }
        if self.vertices.len() + needed > MAX_SUBMESH_VERTICES {
            if let Some(sub) = self.take_submesh() {
                out_submeshes.push(sub);
            } else {
                self.reset_keep_group();
            }
        }
        for (key, vertex) in tri {
            let idx = if let Some(&existing) = self.dedup.get(&key) {
                existing
            } else {
                let next = self.vertices.len() as u16;
                self.vertices.push(vertex);
                self.dedup.insert(key, next);
                next
            };
            self.indices.push(idx);
        }
    }
}

#[derive(Clone, Copy)]
struct ObjFaceCorner {
    v: usize,
    vt: Option<usize>,
    vn: Option<usize>,
}

fn resolve_obj_index(
    raw: isize,
    len: usize,
    kind: &str,
    line_no: usize,
) -> Result<usize, AssetError> {
    if raw == 0 {
        return Err(AssetError::MalformedObj(format!(
            "line {line_no}: {kind} index cannot be 0"
        )));
    }
    let idx = if raw > 0 {
        (raw as usize).checked_sub(1)
    } else {
        let rel = raw.unsigned_abs();
        len.checked_sub(rel)
    };
    match idx {
        Some(i) if i < len => Ok(i),
        _ => Err(AssetError::MalformedObj(format!(
            "line {line_no}: {kind} index {raw} out of bounds (len {len})"
        ))),
    }
}

fn parse_obj_f32(tok: &str, line_no: usize) -> Result<f32, AssetError> {
    let val = tok
        .parse::<f32>()
        .map_err(|_| AssetError::MalformedObj(format!("line {line_no}: invalid float '{tok}'")))?;
    if !val.is_finite() {
        return Err(AssetError::MalformedObj(format!(
            "line {line_no}: non-finite float '{tok}'"
        )));
    }
    Ok(val)
}

fn parse_face_corner(
    tok: &str,
    v_len: usize,
    vt_len: usize,
    vn_len: usize,
    line_no: usize,
) -> Result<ObjFaceCorner, AssetError> {
    let mut parts = tok.split('/');
    let v_str = parts.next().unwrap_or("");
    if v_str.is_empty() {
        return Err(AssetError::MalformedObj(format!(
            "line {line_no}: missing vertex index in '{tok}'"
        )));
    }
    let v_raw = v_str.parse::<isize>().map_err(|_| {
        AssetError::MalformedObj(format!("line {line_no}: invalid vertex index '{v_str}'"))
    })?;
    let v = resolve_obj_index(v_raw, v_len, "vertex", line_no)?;

    let vt = match parts.next() {
        None | Some("") => None,
        Some(vt_str) => {
            let vt_raw = vt_str.parse::<isize>().map_err(|_| {
                AssetError::MalformedObj(format!("line {line_no}: invalid UV index '{vt_str}'"))
            })?;
            Some(resolve_obj_index(vt_raw, vt_len, "texcoord", line_no)?)
        }
    };

    let vn = match parts.next() {
        None | Some("") => None,
        Some(vn_str) => {
            let vn_raw = vn_str.parse::<isize>().map_err(|_| {
                AssetError::MalformedObj(format!("line {line_no}: invalid normal index '{vn_str}'"))
            })?;
            Some(resolve_obj_index(vn_raw, vn_len, "normal", line_no)?)
        }
    };

    if parts.next().is_some() {
        return Err(AssetError::MalformedObj(format!(
            "line {line_no}: too many '/' separators in face token '{tok}'"
        )));
    }

    Ok(ObjFaceCorner { v, vt, vn })
}

fn join_continued_lines(src: &str) -> Vec<(usize, String)> {
    let mut out = Vec::new();
    let mut acc = String::new();
    let mut start_line = 1usize;

    for (idx, raw_line) in src.lines().enumerate() {
        let line_no = idx + 1;
        let stripped = match raw_line.find('#') {
            Some(pos) => &raw_line[..pos],
            None => raw_line,
        }
        .trim_end();

        if acc.is_empty() {
            start_line = line_no;
        }

        if let Some(prefix) = stripped.strip_suffix('\\') {
            acc.push_str(prefix.trim_end());
            acc.push(' ');
        } else {
            acc.push_str(stripped);
            let trimmed = acc.trim();
            if !trimmed.is_empty() {
                out.push((start_line, trimmed.to_owned()));
            }
            acc.clear();
        }
    }
    let trailing = acc.trim();
    if !trailing.is_empty() {
        out.push((start_line, trailing.to_owned()));
    }
    out
}

/// Parses a Wavefront `.obj` text stream into an [`ObjAsset`].
///
/// Supports `v`, `vt`, `vn`, `f` (triangles, quads, and convex N-gons via triangle fan, with
/// positive 1-based and negative relative indices across `v`, `v/vt`, `v//vn`, and `v/vt/vn`),
/// `o` / `g` names, `mtllib`, `usemtl`, automatic outward CCW normal generation when `vn` is
/// omitted, and automatic submesh splitting at `65535` vertices.
pub fn parse_obj(obj_src: &str) -> Result<ObjAsset, AssetError> {
    let mut positions: Vec<[f32; 3]> = Vec::new();
    let mut texcoords: Vec<[f32; 2]> = Vec::new();
    let mut normals: Vec<[f32; 3]> = Vec::new();
    let mut material_libs: Vec<String> = Vec::new();
    let mut submeshes: Vec<ObjSubmesh> = Vec::new();

    let mut current_name = String::from("default");
    let mut current_mtl: Option<String> = None;
    let mut builder = ObjChunkBuilder::new(current_name.clone(), None);
    let mut corners: Vec<ObjFaceCorner> = Vec::new();

    for (line_no, line) in join_continued_lines(obj_src) {
        let mut split = line.split_whitespace();
        let Some(keyword) = split.next() else {
            continue;
        };

        match keyword {
            "v" => {
                let (Some(xs), Some(ys), Some(zs)) = (split.next(), split.next(), split.next())
                else {
                    return Err(AssetError::MalformedObj(format!(
                        "line {line_no}: 'v' expects at least 3 coordinates"
                    )));
                };
                let mut x = parse_obj_f32(xs, line_no)?;
                let mut y = parse_obj_f32(ys, line_no)?;
                let mut z = parse_obj_f32(zs, line_no)?;
                if let Some(ws) = split.next() {
                    let w = parse_obj_f32(ws, line_no)?;
                    if w.abs() > 1e-8 && (w - 1.0).abs() > 1e-6 {
                        x /= w;
                        y /= w;
                        z /= w;
                    }
                }
                positions.push([x, y, z]);
            }
            "vt" => {
                let Some(us) = split.next() else {
                    return Err(AssetError::MalformedObj(format!(
                        "line {line_no}: 'vt' expects at least 1 coordinate"
                    )));
                };
                let u = parse_obj_f32(us, line_no)?;
                let v = match split.next() {
                    Some(vs) => parse_obj_f32(vs, line_no)?,
                    None => 0.0,
                };
                texcoords.push([u, v]);
            }
            "vn" => {
                let (Some(xs), Some(ys), Some(zs)) = (split.next(), split.next(), split.next())
                else {
                    return Err(AssetError::MalformedObj(format!(
                        "line {line_no}: 'vn' expects 3 coordinates"
                    )));
                };
                let n = Vec3::new(
                    parse_obj_f32(xs, line_no)?,
                    parse_obj_f32(ys, line_no)?,
                    parse_obj_f32(zs, line_no)?,
                )
                .normalize_or(Vec3::Y);
                normals.push(n.to_array());
            }
            "o" | "g" => {
                let rest = line[keyword.len()..].trim();
                let next_name = if rest.is_empty() {
                    String::from("default")
                } else {
                    rest.to_owned()
                };
                if next_name != current_name {
                    if let Some(sub) = builder.take_submesh() {
                        submeshes.push(sub);
                    }
                    current_name = next_name;
                    builder = ObjChunkBuilder::new(current_name.clone(), current_mtl.clone());
                }
            }
            "mtllib" => {
                let rest = line["mtllib".len()..].trim();
                if rest.is_empty() {
                    return Err(AssetError::MalformedObj(format!(
                        "line {line_no}: 'mtllib' requires a filename"
                    )));
                }
                let tokens: Vec<&str> = rest.split_whitespace().collect();
                if tokens.len() > 1 && tokens.iter().all(|t| t.ends_with(".mtl")) {
                    for tok in tokens {
                        material_libs.push(tok.to_owned());
                    }
                } else {
                    material_libs.push(rest.to_owned());
                }
            }
            "usemtl" => {
                let rest = line["usemtl".len()..].trim();
                let next_mtl = (!rest.is_empty()).then(|| rest.to_owned());
                if next_mtl != current_mtl {
                    if let Some(sub) = builder.take_submesh() {
                        submeshes.push(sub);
                    }
                    current_mtl = next_mtl;
                    builder = ObjChunkBuilder::new(current_name.clone(), current_mtl.clone());
                }
            }
            "f" => {
                corners.clear();
                for tok in split {
                    corners.push(parse_face_corner(
                        tok,
                        positions.len(),
                        texcoords.len(),
                        normals.len(),
                        line_no,
                    )?);
                }
                if corners.len() < 3 {
                    return Err(AssetError::MalformedObj(format!(
                        "line {line_no}: face requires at least 3 vertices"
                    )));
                }

                let p0 = Vec3::from_array(positions[corners[0].v]);
                let mut normal_accum = Vec3::ZERO;
                for i in 1..(corners.len() - 1) {
                    let p1 = Vec3::from_array(positions[corners[i].v]);
                    let p2 = Vec3::from_array(positions[corners[i + 1].v]);
                    normal_accum += (p1 - p0).cross(p2 - p0);
                }
                let auto_normal = normal_accum.normalize_or(Vec3::Y).to_array();

                let corner_len = corners.len();
                let build_corner = |idx: usize, corner: ObjFaceCorner| -> (ObjVertKey, Vertex) {
                    let pos = positions[corner.v];
                    let uv = match corner.vt {
                        Some(ti) => texcoords[ti],
                        None => default_polygon_uv(idx, corner_len),
                    };
                    let normal = match corner.vn {
                        Some(ni) => normals[ni],
                        None => auto_normal,
                    };
                    let key = ObjVertKey {
                        pos_idx: corner.v,
                        uv_bits: [canonical_f32_bits(uv[0]), canonical_f32_bits(uv[1])],
                        norm_bits: [
                            canonical_f32_bits(normal[0]),
                            canonical_f32_bits(normal[1]),
                            canonical_f32_bits(normal[2]),
                        ],
                    };
                    (key, Vertex::new(pos, normal, uv))
                };

                let c0 = build_corner(0, corners[0]);
                for i in 1..(corner_len - 1) {
                    let c1 = build_corner(i, corners[i]);
                    let c2 = build_corner(i + 1, corners[i + 1]);
                    builder.push_triangle([c0, c1, c2], &mut submeshes);
                }
            }
            _ => {}
        }
    }

    if let Some(sub) = builder.take_submesh() {
        submeshes.push(sub);
    }

    Ok(ObjAsset {
        submeshes,
        material_libs,
        materials: HashMap::new(),
    })
}

#[inline]
fn default_polygon_uv(corner_index: usize, corner_count: usize) -> [f32; 2] {
    match corner_count {
        3 => match corner_index {
            0 => [0.0, 0.0],
            1 => [1.0, 0.0],
            _ => [0.0, 1.0],
        },
        4 => match corner_index {
            0 => [0.0, 0.0],
            1 => [1.0, 0.0],
            2 => [1.0, 1.0],
            _ => [0.0, 1.0],
        },
        _ => [0.0, 0.0],
    }
}

#[derive(Default)]
struct MtlDraft {
    kd_linear: Option<[f32; 3]>,
    pm: Option<f32>,
    ks: Option<[f32; 3]>,
    pr: Option<f32>,
    ns: Option<f32>,
    ke: Option<[f32; 3]>,
    opacity: Option<f32>,
}

impl MtlDraft {
    fn build(self) -> StandardMaterial {
        let color = self.kd_linear.unwrap_or([0.8, 0.8, 0.8]);
        let metallic = if let Some(pm) = self.pm {
            pm.clamp(0.0, 1.0)
        } else if let Some(ks) = self.ks {
            (0.2126 * ks[0] + 0.7152 * ks[1] + 0.0722 * ks[2]).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let roughness = if let Some(pr) = self.pr {
            pr.clamp(0.04, 1.0)
        } else if let Some(ns) = self.ns {
            (2.0 / (ns.max(0.0) + 2.0)).sqrt().clamp(0.04, 1.0)
        } else {
            0.38
        };
        let mut mat = StandardMaterial::new(color, metallic, roughness);
        if let Some(ke) = self.ke {
            mat.emissive = ke[0].max(ke[1]).max(ke[2]).max(0.0);
        }
        if let Some(opacity) = self.opacity {
            let clamped = opacity.clamp(0.0, 1.0);
            mat.opacity = clamped;
            if clamped < 0.999 {
                mat.blend_mode = BlendMode::Alpha;
                mat.depth_write = false;
            }
        }
        mat
    }
}

fn parse_mtl_rgb(
    mut split: std::str::SplitWhitespace<'_>,
    directive: &str,
    line_no: usize,
) -> Result<[f32; 3], AssetError> {
    let Some(r_str) = split.next() else {
        return Err(AssetError::MalformedObj(format!(
            "line {line_no}: '{directive}' expects RGB values"
        )));
    };
    let r = parse_obj_f32(r_str, line_no)?;
    let g = match split.next() {
        Some(gs) => parse_obj_f32(gs, line_no)?,
        None => r,
    };
    let b = match split.next() {
        Some(bs) => parse_obj_f32(bs, line_no)?,
        None => g,
    };
    Ok([r, g, b])
}

/// Parses a Wavefront `.mtl` material library into a map of [`StandardMaterial`]s.
///
/// Maps `Kd` (sRGB → linear `color`), `Pm` (or `Ks` luminance fallback → `metallic`),
/// `Pr` (or Phong shininess `Ns` `(2 / (Ns + 2))^0.5` → `roughness`), `Ke` (max channel →
/// `emissive`), and `d` / `Tr` (`opacity`, switching to [`BlendMode::Alpha`] with
/// `depth_write = false` when `< 0.999`).
pub fn parse_mtl(mtl_src: &str) -> Result<HashMap<String, StandardMaterial>, AssetError> {
    let mut materials = HashMap::new();
    let mut current: Option<(String, MtlDraft)> = None;

    for (line_no, line) in join_continued_lines(mtl_src) {
        let mut split = line.split_whitespace();
        let Some(keyword) = split.next() else {
            continue;
        };

        if keyword == "newmtl" {
            if let Some((name, draft)) = current.take() {
                materials.insert(name, draft.build());
            }
            let name = line["newmtl".len()..].trim();
            if name.is_empty() {
                return Err(AssetError::MalformedObj(format!(
                    "line {line_no}: 'newmtl' requires a material name"
                )));
            }
            current = Some((name.to_owned(), MtlDraft::default()));
            continue;
        }

        let Some((_, draft)) = current.as_mut() else {
            continue;
        };

        match keyword {
            "Kd" => {
                let rgb = parse_mtl_rgb(split, "Kd", line_no)?;
                draft.kd_linear = Some(srgb_to_linear([
                    rgb[0].clamp(0.0, 1.0),
                    rgb[1].clamp(0.0, 1.0),
                    rgb[2].clamp(0.0, 1.0),
                ]));
            }
            "Ks" => {
                draft.ks = Some(parse_mtl_rgb(split, "Ks", line_no)?);
            }
            "Ke" => {
                draft.ke = Some(parse_mtl_rgb(split, "Ke", line_no)?);
            }
            "Pm" => {
                let Some(tok) = split.next() else {
                    return Err(AssetError::MalformedObj(format!(
                        "line {line_no}: 'Pm' expects a scalar"
                    )));
                };
                draft.pm = Some(parse_obj_f32(tok, line_no)?);
            }
            "Pr" => {
                let Some(tok) = split.next() else {
                    return Err(AssetError::MalformedObj(format!(
                        "line {line_no}: 'Pr' expects a scalar"
                    )));
                };
                draft.pr = Some(parse_obj_f32(tok, line_no)?);
            }
            "Ns" => {
                let Some(tok) = split.next() else {
                    return Err(AssetError::MalformedObj(format!(
                        "line {line_no}: 'Ns' expects a scalar"
                    )));
                };
                draft.ns = Some(parse_obj_f32(tok, line_no)?);
            }
            "d" => {
                let tokens: Vec<&str> = split.collect();
                let Some(&last) = tokens.last() else {
                    return Err(AssetError::MalformedObj(format!(
                        "line {line_no}: 'd' expects an opacity value"
                    )));
                };
                draft.opacity = Some(parse_obj_f32(last, line_no)?);
            }
            "Tr" => {
                let Some(tok) = split.next() else {
                    return Err(AssetError::MalformedObj(format!(
                        "line {line_no}: 'Tr' expects a transparency value"
                    )));
                };
                draft.opacity = Some(1.0 - parse_obj_f32(tok, line_no)?);
            }
            _ => {}
        }
    }

    if let Some((name, draft)) = current.take() {
        materials.insert(name, draft.build());
    }

    Ok(materials)
}

/// Parses a Wavefront `.obj` stream together with an in-memory `.mtl` material library.
pub fn parse_obj_with_mtl(obj_src: &str, mtl_src: &str) -> Result<ObjAsset, AssetError> {
    let mut asset = parse_obj(obj_src)?;
    asset.materials = parse_mtl(mtl_src)?;
    Ok(asset)
}

/// Loads a Wavefront `.obj` file from `path`, automatically loading any sibling `.mtl` files
/// referenced by `mtllib` directives.
pub fn load_obj_from_path(path: impl AsRef<Path>) -> Result<ObjAsset, AssetError> {
    let path = path.as_ref();
    let obj_src =
        fs::read_to_string(path).map_err(|e| AssetError::Io(format!("{}: {e}", path.display())))?;
    let mut asset = parse_obj(&obj_src)?;
    let base_dir = path.parent().unwrap_or_else(|| Path::new("."));

    for lib in &asset.material_libs {
        let mtl_path = base_dir.join(lib);
        if mtl_path.is_file() {
            let mtl_src = fs::read_to_string(&mtl_path)
                .map_err(|e| AssetError::Io(format!("{}: {e}", mtl_path.display())))?;
            let parsed = parse_mtl(&mtl_src)?;
            asset.materials.extend(parsed);
        }
    }
    Ok(asset)
}

#[inline]
fn sanitize_f32(v: f32) -> f32 {
    if v.is_finite() { v } else { 0.0 }
}

/// Exports `mesh` to a Wavefront `.obj` text string (`v`, `vt`, `vn`, and 1-based `f v/vt/vn`).
pub fn write_obj(mesh: &MeshData) -> String {
    let mut out = String::with_capacity(mesh.vertices.len() * 80 + mesh.indices.len() * 12);
    out.push_str("# Exported by relic-core\n");
    for v in &mesh.vertices {
        let _ = writeln!(
            out,
            "v {} {} {}",
            sanitize_f32(v.pos[0]),
            sanitize_f32(v.pos[1]),
            sanitize_f32(v.pos[2])
        );
    }
    for v in &mesh.vertices {
        let _ = writeln!(
            out,
            "vt {} {}",
            sanitize_f32(v.uv[0]),
            sanitize_f32(v.uv[1])
        );
    }
    for v in &mesh.vertices {
        let _ = writeln!(
            out,
            "vn {} {} {}",
            sanitize_f32(v.normal[0]),
            sanitize_f32(v.normal[1]),
            sanitize_f32(v.normal[2])
        );
    }
    for tri in mesh.indices.as_chunks::<3>().0 {
        let a = u32::from(tri[0]) + 1;
        let b = u32::from(tri[1]) + 1;
        let c = u32::from(tri[2]) + 1;
        let _ = writeln!(out, "f {a}/{a}/{a} {b}/{b}/{b} {c}/{c}/{c}");
    }
    out
}

// ============================================================================
// 3. RFC-4648 Base64 Codec & RFC-8259 JSON Parser (Zero-Dependency)
// ============================================================================

const BASE64_ALPHABET: &[u8; 64] =
    b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

fn encode_base64(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    let mut i = 0usize;
    while i + 3 <= bytes.len() {
        let b0 = bytes[i];
        let b1 = bytes[i + 1];
        let b2 = bytes[i + 2];
        out.push(BASE64_ALPHABET[(b0 >> 2) as usize] as char);
        out.push(BASE64_ALPHABET[(((b0 & 0x03) << 4) | (b1 >> 4)) as usize] as char);
        out.push(BASE64_ALPHABET[(((b1 & 0x0f) << 2) | (b2 >> 6)) as usize] as char);
        out.push(BASE64_ALPHABET[(b2 & 0x3f) as usize] as char);
        i += 3;
    }
    let rem = bytes.len() - i;
    if rem == 1 {
        let b0 = bytes[i];
        out.push(BASE64_ALPHABET[(b0 >> 2) as usize] as char);
        out.push(BASE64_ALPHABET[((b0 & 0x03) << 4) as usize] as char);
        out.push('=');
        out.push('=');
    } else if rem == 2 {
        let b0 = bytes[i];
        let b1 = bytes[i + 1];
        out.push(BASE64_ALPHABET[(b0 >> 2) as usize] as char);
        out.push(BASE64_ALPHABET[(((b0 & 0x03) << 4) | (b1 >> 4)) as usize] as char);
        out.push(BASE64_ALPHABET[((b1 & 0x0f) << 2) as usize] as char);
        out.push('=');
    }
    out
}

fn decode_base64(input: &str) -> Result<Vec<u8>, AssetError> {
    let mut sextets: Vec<u8> = Vec::with_capacity(input.len());
    let mut seen_pad = 0usize;

    for b in input.bytes() {
        if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
            continue;
        }
        if b == b'=' {
            seen_pad += 1;
            if seen_pad > 2 {
                return Err(AssetError::Base64(String::from("excess '=' padding")));
            }
            continue;
        }
        if seen_pad > 0 {
            return Err(AssetError::Base64(String::from(
                "non-padding character after '='",
            )));
        }
        let val = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            _ => {
                return Err(AssetError::Base64(format!("invalid base64 byte 0x{b:02x}")));
            }
        };
        sextets.push(val);
    }

    if sextets.len() % 4 == 1 {
        return Err(AssetError::Base64(String::from(
            "invalid base64 length (mod 4 == 1)",
        )));
    }
    if seen_pad > 0 && !(sextets.len() + seen_pad).is_multiple_of(4) {
        return Err(AssetError::Base64(String::from(
            "misaligned base64 '=' padding",
        )));
    }

    let mut out = Vec::with_capacity((sextets.len() * 3) / 4);
    let mut i = 0usize;
    while i + 4 <= sextets.len() {
        let a = sextets[i];
        let b = sextets[i + 1];
        let c = sextets[i + 2];
        let d = sextets[i + 3];
        out.push((a << 2) | (b >> 4));
        out.push((b << 4) | (c >> 2));
        out.push((c << 6) | d);
        i += 4;
    }
    let rem = sextets.len() - i;
    if rem == 2 {
        let a = sextets[i];
        let b = sextets[i + 1];
        out.push((a << 2) | (b >> 4));
    } else if rem == 3 {
        let a = sextets[i];
        let b = sextets[i + 1];
        let c = sextets[i + 2];
        out.push((a << 2) | (b >> 4));
        out.push((b << 4) | (c >> 2));
    }
    Ok(out)
}

fn decode_data_uri(uri: &str) -> Result<(Option<String>, Vec<u8>), AssetError> {
    let Some(rest) = uri.get(5..) else {
        return Err(AssetError::Base64(String::from("truncated data: URI")));
    };
    if !uri[..5].eq_ignore_ascii_case("data:") {
        return Err(AssetError::Base64(String::from("URI lacks data: prefix")));
    }
    let Some(comma) = rest.find(',') else {
        return Err(AssetError::Base64(String::from(
            "data: URI missing ',' separator",
        )));
    };
    let header = &rest[..comma];
    let payload = &rest[comma + 1..];

    let mut is_base64 = false;
    let mut mime: Option<String> = None;
    for (idx, part) in header.split(';').enumerate() {
        let trimmed = part.trim();
        if idx == 0 && !trimmed.is_empty() && !trimmed.eq_ignore_ascii_case("base64") {
            mime = Some(trimmed.to_ascii_lowercase());
        } else if trimmed.eq_ignore_ascii_case("base64") {
            is_base64 = true;
        }
    }
    if !is_base64 {
        return Err(AssetError::Base64(String::from(
            "data: URI must specify ;base64 encoding",
        )));
    }
    let bytes = decode_base64(payload)?;
    Ok((mime, bytes))
}

#[derive(Clone, Debug)]
enum JsonValue {
    Null,
    Bool(bool),
    Number(f64),
    Str(String),
    Array(Vec<JsonValue>),
    Object(Vec<(String, JsonValue)>),
}

impl JsonValue {
    fn as_object(&self) -> Option<&[(String, JsonValue)]> {
        match self {
            Self::Object(entries) => Some(entries),
            _ => None,
        }
    }

    fn get(&self, key: &str) -> Option<&JsonValue> {
        let entries = self.as_object()?;
        entries.iter().rev().find(|(k, _)| k == key).map(|(_, v)| v)
    }

    fn as_array(&self) -> Option<&[JsonValue]> {
        match self {
            Self::Array(items) => Some(items),
            _ => None,
        }
    }

    fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s),
            _ => None,
        }
    }

    fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Number(n) => Some(*n),
            _ => None,
        }
    }

    fn as_f32(&self) -> Option<f32> {
        self.as_f64().map(|n| n as f32).filter(|n| n.is_finite())
    }

    fn as_usize(&self) -> Option<usize> {
        let n = self.as_f64()?;
        if n < 0.0 || n > (usize::MAX as f64) || (n.fract()).abs() > 0.0 {
            return None;
        }
        Some(n as usize)
    }

    fn as_u32(&self) -> Option<u32> {
        let n = self.as_f64()?;
        if n < 0.0 || n > f64::from(u32::MAX) || (n.fract()).abs() > 0.0 {
            return None;
        }
        Some(n as u32)
    }
}

struct JsonParser<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(src: &'a str) -> Self {
        let src = src.strip_prefix('\u{feff}').unwrap_or(src);
        Self {
            src,
            bytes: src.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while let Some(&b) = self.bytes.get(self.pos) {
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn err<T>(&self, msg: impl Into<String>) -> Result<T, AssetError> {
        Err(AssetError::MalformedJson(format!(
            "offset {}: {}",
            self.pos,
            msg.into()
        )))
    }

    fn parse_document(&mut self) -> Result<JsonValue, AssetError> {
        self.skip_ws();
        let root = self.parse_value(0)?;
        self.skip_ws();
        // Binary GLB JSON chunks allow trailing NUL padding in some exporters alongside 0x20.
        while self.bytes.get(self.pos) == Some(&0) {
            self.pos += 1;
            self.skip_ws();
        }
        if self.pos != self.bytes.len() {
            return self.err("trailing characters after JSON root value");
        }
        Ok(root)
    }

    fn parse_value(&mut self, depth: usize) -> Result<JsonValue, AssetError> {
        if depth > MAX_JSON_DEPTH {
            return self.err("JSON nesting depth limit exceeded");
        }
        self.skip_ws();
        let Some(&b) = self.bytes.get(self.pos) else {
            return self.err("unexpected end of JSON input");
        };
        match b {
            b'{' => self.parse_object(depth + 1),
            b'[' => self.parse_array(depth + 1),
            b'"' => self.parse_string().map(JsonValue::Str),
            b't' => {
                if self.bytes.get(self.pos..self.pos + 4) == Some(b"true") {
                    self.pos += 4;
                    Ok(JsonValue::Bool(true))
                } else {
                    self.err("invalid literal (expected 'true')")
                }
            }
            b'f' => {
                if self.bytes.get(self.pos..self.pos + 5) == Some(b"false") {
                    self.pos += 5;
                    Ok(JsonValue::Bool(false))
                } else {
                    self.err("invalid literal (expected 'false')")
                }
            }
            b'n' => {
                if self.bytes.get(self.pos..self.pos + 4) == Some(b"null") {
                    self.pos += 4;
                    Ok(JsonValue::Null)
                } else {
                    self.err("invalid literal (expected 'null')")
                }
            }
            b'-' | b'0'..=b'9' => self.parse_number(),
            _ => self.err(format!("unexpected byte 0x{b:02x}")),
        }
    }

    fn parse_object(&mut self, depth: usize) -> Result<JsonValue, AssetError> {
        self.pos += 1; // '{'
        self.skip_ws();
        let mut entries = Vec::new();
        if self.bytes.get(self.pos) == Some(&b'}') {
            self.pos += 1;
            return Ok(JsonValue::Object(entries));
        }
        loop {
            self.skip_ws();
            if self.bytes.get(self.pos) != Some(&b'"') {
                return self.err("expected '\"' object key");
            }
            let key = self.parse_string()?;
            self.skip_ws();
            if self.bytes.get(self.pos) != Some(&b':') {
                return self.err("expected ':' after object key");
            }
            self.pos += 1;
            let val = self.parse_value(depth)?;
            entries.push((key, val));
            self.skip_ws();
            match self.bytes.get(self.pos) {
                Some(&b',') => {
                    self.pos += 1;
                }
                Some(&b'}') => {
                    self.pos += 1;
                    return Ok(JsonValue::Object(entries));
                }
                _ => return self.err("expected ',' or '}' in object"),
            }
        }
    }

    fn parse_array(&mut self, depth: usize) -> Result<JsonValue, AssetError> {
        self.pos += 1; // '['
        self.skip_ws();
        let mut items = Vec::new();
        if self.bytes.get(self.pos) == Some(&b']') {
            self.pos += 1;
            return Ok(JsonValue::Array(items));
        }
        loop {
            let val = self.parse_value(depth)?;
            items.push(val);
            self.skip_ws();
            match self.bytes.get(self.pos) {
                Some(&b',') => {
                    self.pos += 1;
                }
                Some(&b']') => {
                    self.pos += 1;
                    return Ok(JsonValue::Array(items));
                }
                _ => return self.err("expected ',' or ']' in array"),
            }
        }
    }

    fn parse_hex4(&mut self) -> Result<u16, AssetError> {
        let Some(slice) = self.bytes.get(self.pos..self.pos + 4) else {
            return self.err("truncated \\uXXXX escape");
        };
        let mut val = 0u16;
        for &b in slice {
            let digit = match b {
                b'0'..=b'9' => u16::from(b - b'0'),
                b'a'..=b'f' => u16::from(b - b'a' + 10),
                b'A'..=b'F' => u16::from(b - b'A' + 10),
                _ => return self.err("invalid hex digit in \\uXXXX escape"),
            };
            val = (val << 4) | digit;
        }
        self.pos += 4;
        Ok(val)
    }

    fn parse_string(&mut self) -> Result<String, AssetError> {
        self.pos += 1; // opening '"'
        let mut out = String::new();
        let mut chunk_start = self.pos;

        while let Some(&b) = self.bytes.get(self.pos) {
            if b == b'"' {
                out.push_str(&self.src[chunk_start..self.pos]);
                self.pos += 1;
                return Ok(out);
            }
            if b < 0x20 {
                return self.err("unescaped control character in JSON string");
            }
            if b == b'\\' {
                out.push_str(&self.src[chunk_start..self.pos]);
                self.pos += 1;
                let Some(&esc) = self.bytes.get(self.pos) else {
                    return self.err("unterminated escape sequence");
                };
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000c}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let u1 = self.parse_hex4()?;
                        let codepoint = if (0xD800..=0xDBFF).contains(&u1) {
                            if self.bytes.get(self.pos..self.pos + 2) != Some(b"\\u") {
                                return self.err("unpaired UTF-16 high surrogate in JSON string");
                            }
                            self.pos += 2;
                            let u2 = self.parse_hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&u2) {
                                return self.err("invalid UTF-16 low surrogate in JSON string");
                            }
                            0x1_0000 + ((u32::from(u1 - 0xD800)) << 10) + u32::from(u2 - 0xDC00)
                        } else if (0xDC00..=0xDFFF).contains(&u1) {
                            return self.err("unpaired UTF-16 low surrogate in JSON string");
                        } else {
                            u32::from(u1)
                        };
                        let Some(ch) = char::from_u32(codepoint) else {
                            return self.err("invalid Unicode scalar value");
                        };
                        out.push(ch);
                    }
                    _ => return self.err("unknown string escape character"),
                }
                chunk_start = self.pos;
            } else {
                self.pos += 1;
            }
        }
        self.err("unterminated JSON string")
    }

    fn parse_number(&mut self) -> Result<JsonValue, AssetError> {
        let start = self.pos;
        if self.bytes.get(self.pos) == Some(&b'-') {
            self.pos += 1;
        }
        match self.bytes.get(self.pos) {
            Some(&b'0') => {
                self.pos += 1;
                if matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                    return self.err("leading zero in JSON number");
                }
            }
            Some(b'1'..=b'9') => {
                self.pos += 1;
                while matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return self.err("expected digit in JSON number"),
        }
        if self.bytes.get(self.pos) == Some(&b'.') {
            self.pos += 1;
            if !matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                return self.err("expected fractional digit after '.'");
            }
            while matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.bytes.get(self.pos), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.bytes.get(self.pos), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                return self.err("expected exponent digit in JSON number");
            }
            while matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        let slice = &self.src[start..self.pos];
        let val = slice
            .parse::<f64>()
            .map_err(|_| AssetError::MalformedJson(format!("invalid number '{slice}'")))?;
        if !val.is_finite() {
            return self.err("JSON number overflowed finite f64");
        }
        Ok(JsonValue::Number(val))
    }
}

fn parse_json(src: &str) -> Result<JsonValue, AssetError> {
    JsonParser::new(src).parse_document()
}

// ============================================================================
// 4. Built-in Image Decoding (raw RGBA8 + uncompressed BMP + uncompressed TGA)
// ============================================================================

/// Function pointer decoding encoded image bytes `(raw_bytes, mime_type)` into a [`Texture2D`].
pub type ImageDecoder = fn(&[u8], Option<&str>) -> Option<Texture2D>;

/// Options customizing glTF 2.0 / GLB loading behavior.
#[derive(Clone, Copy, Debug)]
pub struct GltfLoadOptions {
    /// Optional external image decoder (for compressed formats such as PNG or JPEG).
    pub image_decoder: Option<ImageDecoder>,
    /// When `true` (default), undecoded compressed images fall back to a `1 × 1` opaque white
    /// [`Texture2D`] so material texture bindings remain usable without an external image crate.
    pub fallback_white_texture: bool,
}

impl Default for GltfLoadOptions {
    fn default() -> Self {
        Self::new()
    }
}

impl GltfLoadOptions {
    /// Default options (`image_decoder = None`, `fallback_white_texture = true`).
    #[inline]
    pub const fn new() -> Self {
        Self {
            image_decoder: None,
            fallback_white_texture: true,
        }
    }

    /// Supplies a custom [`ImageDecoder`] callback for compressed PNG/JPEG textures.
    #[inline]
    #[must_use]
    pub const fn with_image_decoder(mut self, decoder: ImageDecoder) -> Self {
        self.image_decoder = Some(decoder);
        self
    }

    /// Controls whether undecoded compressed images produce a `1 × 1` white fallback [`Texture2D`].
    #[inline]
    #[must_use]
    pub const fn with_fallback_white_texture(mut self, enabled: bool) -> Self {
        self.fallback_white_texture = enabled;
        self
    }
}

#[inline]
fn read_u16_le(bytes: &[u8], offset: usize) -> Option<u16> {
    let s = bytes.get(offset..offset + 2)?;
    Some(u16::from_le_bytes([s[0], s[1]]))
}

#[inline]
fn read_u32_le(bytes: &[u8], offset: usize) -> Option<u32> {
    let s = bytes.get(offset..offset + 4)?;
    Some(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

#[inline]
fn read_i32_le(bytes: &[u8], offset: usize) -> Option<i32> {
    let s = bytes.get(offset..offset + 4)?;
    Some(i32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn decode_raw_rgba8(bytes: &[u8]) -> Option<Texture2D> {
    // Format A: "RGBA" + u32 width_le + u32 height_le + width * height * 4 bytes.
    if bytes.len() >= 12 && bytes.get(0..4) == Some(b"RGBA") {
        let w = read_u32_le(bytes, 4)?;
        let h = read_u32_le(bytes, 8)?;
        let payload = bytes.get(12..)?;
        if let Some(tex) = Texture2D::try_from_rgba8(w, h, payload.to_vec()) {
            return Some(tex);
        }
    }
    // Format B: u32 width_le + u32 height_le + width * height * 4 bytes.
    if bytes.len() >= 12 {
        let w = read_u32_le(bytes, 0)?;
        let h = read_u32_le(bytes, 4)?;
        let payload = bytes.get(8..)?;
        if let Some(tex) = Texture2D::try_from_rgba8(w, h, payload.to_vec()) {
            return Some(tex);
        }
    }
    // Format C: headerless square RGBA8 buffer (`side * side * 4 == bytes.len()`).
    if bytes.len() >= 4 && bytes.len().is_multiple_of(4) {
        let pixels = bytes.len() / 4;
        let side = (pixels as f64).sqrt().round() as usize;
        if side > 0 && side * side == pixels && side <= u32::MAX as usize {
            return Texture2D::try_from_rgba8(side as u32, side as u32, bytes.to_vec());
        }
    }
    None
}

fn decode_uncompressed_bmp(bytes: &[u8]) -> Option<Texture2D> {
    if bytes.len() < 54 || bytes.get(0..2) != Some(b"BM") {
        return None;
    }
    let data_offset = read_u32_le(bytes, 10)? as usize;
    let dib_size = read_u32_le(bytes, 14)?;
    if dib_size < 40 {
        return None;
    }
    let width_i = read_i32_le(bytes, 18)?;
    let height_i = read_i32_le(bytes, 22)?;
    if width_i <= 0 || height_i == 0 || height_i == i32::MIN {
        return None;
    }
    let top_down = height_i < 0;
    let width = width_i as u32;
    let height = height_i.unsigned_abs();
    let bpp = read_u16_le(bytes, 28)?;
    let compression = read_u32_le(bytes, 30)?;
    if !matches!((bpp, compression), (24, 0) | (32, 0)) {
        return None;
    }
    let bytes_per_px = (bpp / 8) as usize;
    let row_stride = ((width as usize).checked_mul(bytes_per_px)?).div_ceil(4) * 4;
    let total_needed = data_offset.checked_add(row_stride.checked_mul(height as usize)?)?;
    if bytes.len() < total_needed {
        return None;
    }

    let mut rgba = Vec::with_capacity(
        (width as usize)
            .checked_mul(height as usize)?
            .checked_mul(4)?,
    );
    for out_y in 0..height {
        let src_y = if top_down { out_y } else { height - 1 - out_y } as usize;
        let row_start = data_offset + src_y * row_stride;
        for x in 0..(width as usize) {
            let px = row_start + x * bytes_per_px;
            let b = *bytes.get(px)?;
            let g = *bytes.get(px + 1)?;
            let r = *bytes.get(px + 2)?;
            let a = if bytes_per_px == 4 {
                *bytes.get(px + 3)?
            } else {
                255
            };
            rgba.extend_from_slice(&[r, g, b, a]);
        }
    }
    Texture2D::try_from_rgba8(width, height, rgba)
}

fn decode_uncompressed_tga(bytes: &[u8]) -> Option<Texture2D> {
    if bytes.len() < 18 {
        return None;
    }
    let id_len = bytes[0] as usize;
    let color_map_type = bytes[1];
    let image_type = bytes[2];
    if color_map_type != 0 || image_type != 2 {
        return None;
    }
    let width = u32::from(read_u16_le(bytes, 12)?);
    let height = u32::from(read_u16_le(bytes, 14)?);
    let bpp = bytes[16];
    let descriptor = bytes[17];
    if width == 0 || height == 0 || !matches!(bpp, 24 | 32) {
        return None;
    }
    let top_origin = (descriptor & 0x20) != 0;
    let bytes_per_px = (bpp / 8) as usize;
    let data_offset = 18usize.checked_add(id_len)?;
    let row_bytes = (width as usize).checked_mul(bytes_per_px)?;
    let total_needed = data_offset.checked_add(row_bytes.checked_mul(height as usize)?)?;
    if bytes.len() < total_needed {
        return None;
    }

    let mut rgba = Vec::with_capacity(
        (width as usize)
            .checked_mul(height as usize)?
            .checked_mul(4)?,
    );
    for out_y in 0..height {
        let src_y = if top_origin {
            out_y as usize
        } else {
            (height - 1 - out_y) as usize
        };
        let row_start = data_offset + src_y * row_bytes;
        for x in 0..(width as usize) {
            let px = row_start + x * bytes_per_px;
            let b = *bytes.get(px)?;
            let g = *bytes.get(px + 1)?;
            let r = *bytes.get(px + 2)?;
            let a = if bytes_per_px == 4 {
                *bytes.get(px + 3)?
            } else {
                255
            };
            rgba.extend_from_slice(&[r, g, b, a]);
        }
    }
    Texture2D::try_from_rgba8(width, height, rgba)
}

fn decode_image_bytes(
    bytes: &[u8],
    mime_type: Option<&str>,
    options: GltfLoadOptions,
) -> Option<Texture2D> {
    if let Some(decoder) = options.image_decoder
        && let Some(tex) = decoder(bytes, mime_type)
    {
        return Some(tex);
    }
    if matches!(mime_type, Some("image/x-rgba8" | "application/x-rgba8"))
        && let Some(tex) = decode_raw_rgba8(bytes)
    {
        return Some(tex);
    }
    if bytes.get(0..4) == Some(b"RGBA")
        && let Some(tex) = decode_raw_rgba8(bytes)
    {
        return Some(tex);
    }
    if let Some(tex) = decode_uncompressed_bmp(bytes) {
        return Some(tex);
    }
    if (matches!(mime_type, Some("image/tga" | "image/x-tga")) || mime_type.is_none())
        && let Some(tex) = decode_uncompressed_tga(bytes)
    {
        return Some(tex);
    }
    if options.fallback_white_texture && !bytes.is_empty() {
        Some(Texture2D::solid_rgba8([255, 255, 255, 255], true))
    } else {
        None
    }
}

fn encode_raw_rgba8_image(tex: &Texture2D) -> Vec<u8> {
    let mut out = Vec::with_capacity(12 + tex.rgba().len());
    out.extend_from_slice(b"RGBA");
    out.extend_from_slice(&tex.width().to_le_bytes());
    out.extend_from_slice(&tex.height().to_le_bytes());
    out.extend_from_slice(tex.rgba());
    out
}

// ============================================================================
// 5. glTF 2.0 / GLB Data Model
// ============================================================================

/// Decoded glTF 2.0 image resource holding raw encoded bytes, optional MIME type, and an optional
/// decoded CPU [`Texture2D`].
#[derive(Clone, Debug, PartialEq)]
pub struct ImportedImage {
    /// Optional image name.
    pub name: String,
    /// Optional MIME type (`"image/png"`, `"image/jpeg"`, `"image/bmp"`, `"image/x-rgba8"`, etc.).
    pub mime_type: Option<String>,
    /// Raw encoded image payload bytes.
    pub bytes: Vec<u8>,
    /// Decoded [`Texture2D`] (populated by `GltfLoadOptions::image_decoder`, built-in raw/BMP/TGA
    /// decoding, or the `1 × 1` white fallback).
    pub texture: Option<Texture2D>,
}

/// Decoded glTF 2.0 texture pairing an [`ImportedImage`] with sampler [`TextureWrap`] and [`TextureFilter`].
#[derive(Clone, Debug, PartialEq)]
pub struct ImportedTexture {
    /// Optional texture name.
    pub name: String,
    /// Source image index in [`GltfAsset::images`].
    pub image: Option<usize>,
    /// UV wrapping mode mapped from the glTF sampler's `wrapS`.
    pub wrap: TextureWrap,
    /// Texel filter mapped from the glTF sampler's `magFilter` (or `minFilter`).
    pub filter: TextureFilter,
    /// Ready-to-register [`Texture2D`] configured with wrap, filter, and sRGB/linear color space.
    pub texture: Option<Texture2D>,
}

/// glTF 2.0 material alpha coverage mode (`OPAQUE`, `MASK`, or `BLEND`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ImportedAlphaMode {
    /// Fully opaque surface (`"OPAQUE"`).
    #[default]
    Opaque,
    /// Alpha-tested cutout surface (`"MASK"`).
    Mask,
    /// Translucent alpha-blended surface (`"BLEND"`).
    Blend,
}

/// Decoded glTF 2.0 `pbrMetallicRoughness` material descriptor.
#[derive(Clone, Debug, PartialEq)]
pub struct ImportedMaterial {
    /// Optional material name.
    pub name: String,
    /// **Linear** RGBA `baseColorFactor` (defaults to `[1.0, 1.0, 1.0, 1.0]`).
    pub base_color_factor: [f32; 4],
    /// Metallic factor in `0.0..=1.0` (defaults to `1.0` per glTF 2.0 spec).
    pub metallic_factor: f32,
    /// Perceptual roughness factor in `0.0..=1.0` (defaults to `1.0` per glTF 2.0 spec).
    pub roughness_factor: f32,
    /// Optional index into [`GltfAsset::textures`] for the sRGB `baseColorTexture`.
    pub base_color_texture: Option<usize>,
    /// Optional index into [`GltfAsset::textures`] for the linear `metallicRoughnessTexture`.
    pub metallic_roughness_texture: Option<usize>,
    /// Optional index into [`GltfAsset::textures`] for the linear tangent-space `normalTexture`.
    pub normal_texture: Option<usize>,
    /// Tangent-space normal perturbation multiplier (`normalTexture.scale`, defaults to `1.0`).
    pub normal_scale: f32,
    /// Optional index into [`GltfAsset::textures`] for the linear red-channel `occlusionTexture`.
    pub occlusion_texture: Option<usize>,
    /// Ambient occlusion strength multiplier (`occlusionTexture.strength`, defaults to `1.0`).
    pub occlusion_strength: f32,
    /// **Linear** RGB `emissiveFactor` (defaults to `[0.0, 0.0, 0.0]`).
    pub emissive_factor: [f32; 3],
    /// Optional index into [`GltfAsset::textures`] for the sRGB `emissiveTexture`.
    pub emissive_texture: Option<usize>,
    /// Alpha mode (`OPAQUE`, `MASK`, or `BLEND`).
    pub alpha_mode: ImportedAlphaMode,
    /// Cutoff threshold when [`Self::alpha_mode`] is [`ImportedAlphaMode::Mask`] (defaults to `0.5`).
    pub alpha_cutoff: f32,
    /// Disables backface culling when `true`.
    pub double_sided: bool,
    /// `KHR_materials_clearcoat` lacquer factor in `0.0..=1.0` (defaults to `0.0`).
    pub clearcoat_factor: f32,
    /// `KHR_materials_clearcoat` perceptual roughness in `0.0..=1.0` (defaults to `0.08`).
    pub clearcoat_roughness_factor: f32,
    /// `KHR_materials_transmission` refractive transmission factor in `0.0..=1.0` (defaults to `0.0`).
    pub transmission_factor: f32,
    /// `KHR_materials_ior` dielectric index of refraction (defaults to `1.5`).
    pub ior: f32,
    /// `KHR_materials_volume` `thicknessFactor` (`>= 0.0`, defaults to `0.5`).
    pub thickness_factor: f32,
    /// `KHR_materials_sheen` intensity factor in `0.0..=1.0` (defaults to `0.0`).
    pub sheen_factor: f32,
    /// `KHR_materials_sheen` **linear** RGB `sheenColorFactor` (defaults to `[1.0, 1.0, 1.0]`).
    pub sheen_color_factor: [f32; 3],
    /// `KHR_materials_sheen` perceptual `sheenRoughnessFactor` in `0.0..=1.0` (defaults to `0.5`).
    pub sheen_roughness_factor: f32,
}

impl Default for ImportedMaterial {
    fn default() -> Self {
        Self::new("")
    }
}

impl ImportedMaterial {
    /// Creates a default glTF 2.0 metallic-roughness material (`baseColorFactor = [1, 1, 1, 1]`,
    /// `metallicFactor = 1.0`, `roughnessFactor = 1.0`).
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            base_color_factor: [1.0, 1.0, 1.0, 1.0],
            metallic_factor: 1.0,
            roughness_factor: 1.0,
            base_color_texture: None,
            metallic_roughness_texture: None,
            normal_texture: None,
            normal_scale: 1.0,
            occlusion_texture: None,
            occlusion_strength: 1.0,
            emissive_factor: [0.0, 0.0, 0.0],
            emissive_texture: None,
            alpha_mode: ImportedAlphaMode::Opaque,
            alpha_cutoff: 0.5,
            double_sided: false,
            clearcoat_factor: 0.0,
            clearcoat_roughness_factor: 0.08,
            transmission_factor: 0.0,
            ior: 1.5,
            thickness_factor: 0.5,
            sheen_factor: 0.0,
            sheen_color_factor: [1.0, 1.0, 1.0],
            sheen_roughness_factor: 0.5,
        }
    }

    /// Sets the linear RGBA `baseColorFactor`.
    #[inline]
    #[must_use]
    pub const fn with_base_color(mut self, rgba: [f32; 4]) -> Self {
        self.base_color_factor = rgba;
        self
    }

    /// Sets `metallicFactor` and `roughnessFactor`.
    #[inline]
    #[must_use]
    pub const fn with_metallic_roughness(mut self, metallic: f32, roughness: f32) -> Self {
        self.metallic_factor = metallic;
        self.roughness_factor = roughness;
        self
    }

    /// Binds `baseColorTexture` to glTF texture `index`.
    #[inline]
    #[must_use]
    pub const fn with_base_color_texture(mut self, index: usize) -> Self {
        self.base_color_texture = Some(index);
        self
    }

    /// Binds `metallicRoughnessTexture` to glTF texture `index`.
    #[inline]
    #[must_use]
    pub const fn with_metallic_roughness_texture(mut self, index: usize) -> Self {
        self.metallic_roughness_texture = Some(index);
        self
    }

    /// Binds `normalTexture` to glTF texture `index` with perturbation `scale`.
    #[inline]
    #[must_use]
    pub const fn with_normal_texture(mut self, index: usize, scale: f32) -> Self {
        self.normal_texture = Some(index);
        self.normal_scale = scale;
        self
    }

    /// Sets linear RGB `emissiveFactor` and optional `emissiveTexture` index.
    #[inline]
    #[must_use]
    pub const fn with_emissive(mut self, factor: [f32; 3], texture: Option<usize>) -> Self {
        self.emissive_factor = factor;
        self.emissive_texture = texture;
        self
    }

    /// Sets [`ImportedAlphaMode`].
    #[inline]
    #[must_use]
    pub const fn with_alpha_mode(mut self, mode: ImportedAlphaMode) -> Self {
        self.alpha_mode = mode;
        self
    }

    /// Sets `alphaCutoff` for [`ImportedAlphaMode::Mask`].
    #[inline]
    #[must_use]
    pub const fn with_alpha_cutoff(mut self, cutoff: f32) -> Self {
        self.alpha_cutoff = cutoff;
        self
    }

    /// Enables or disables two-sided rendering and picking.
    #[inline]
    #[must_use]
    pub const fn with_double_sided(mut self, double_sided: bool) -> Self {
        self.double_sided = double_sided;
        self
    }

    /// Binds `occlusionTexture` to glTF texture `index` with AO `strength` (`0.0..=1.0`).
    #[inline]
    #[must_use]
    pub const fn with_occlusion_texture(mut self, index: usize, strength: f32) -> Self {
        self.occlusion_texture = Some(index);
        self.occlusion_strength = strength.clamp(0.0, 1.0);
        self
    }

    /// Sets `KHR_materials_clearcoat` factor and perceptual roughness.
    #[inline]
    #[must_use]
    pub const fn with_clearcoat(mut self, factor: f32, roughness: f32) -> Self {
        self.clearcoat_factor = factor.clamp(0.0, 1.0);
        self.clearcoat_roughness_factor = roughness.clamp(0.0, 1.0);
        self
    }

    /// Sets `KHR_materials_transmission` refractive transmission factor (`0.0..=1.0`).
    #[inline]
    #[must_use]
    pub const fn with_transmission(mut self, factor: f32) -> Self {
        self.transmission_factor = factor.clamp(0.0, 1.0);
        self
    }

    /// Sets `KHR_materials_ior` index of refraction (`1.0..=2.5`).
    #[inline]
    #[must_use]
    pub const fn with_ior(mut self, ior: f32) -> Self {
        self.ior = ior.clamp(1.0, 2.5);
        self
    }

    /// Sets `KHR_materials_volume` `thicknessFactor` (`>= 0.0`).
    #[inline]
    #[must_use]
    pub const fn with_thickness(mut self, thickness: f32) -> Self {
        self.thickness_factor = if thickness > 0.0 { thickness } else { 0.0 };
        self
    }

    /// Sets `KHR_materials_sheen` intensity, **linear** RGB color, and perceptual roughness.
    #[inline]
    #[must_use]
    pub const fn with_sheen(mut self, factor: f32, color: [f32; 3], roughness: f32) -> Self {
        self.sheen_factor = factor.clamp(0.0, 1.0);
        self.sheen_color_factor = color;
        self.sheen_roughness_factor = roughness.clamp(0.0, 1.0);
        self
    }

    /// Converts this glTF PBR material into Relic's [`StandardMaterial`], binding scene [`TextureId`]s.
    pub fn to_standard_material(&self, textures: &[Option<TextureId>]) -> StandardMaterial {
        let color = [
            self.base_color_factor[0].max(0.0),
            self.base_color_factor[1].max(0.0),
            self.base_color_factor[2].max(0.0),
        ];
        let metallic = self.metallic_factor.clamp(0.0, 1.0);
        let roughness = self.roughness_factor.clamp(0.04, 1.0);
        let emissive = self.emissive_factor[0]
            .max(self.emissive_factor[1])
            .max(self.emissive_factor[2])
            .max(0.0);

        let mut mat = StandardMaterial::new(color, metallic, roughness)
            .with_emissive(emissive)
            .with_double_sided(self.double_sided)
            .with_normal_scale(self.normal_scale)
            .with_ao_intensity(self.occlusion_strength)
            .with_clearcoat(self.clearcoat_factor, self.clearcoat_roughness_factor)
            .with_transmission(self.transmission_factor, self.ior)
            .with_thickness(self.thickness_factor)
            .with_sheen_linear(
                self.sheen_factor,
                self.sheen_roughness_factor,
                [
                    self.sheen_color_factor[0].max(0.0),
                    self.sheen_color_factor[1].max(0.0),
                    self.sheen_color_factor[2].max(0.0),
                ],
            );

        match self.alpha_mode {
            ImportedAlphaMode::Opaque => {}
            ImportedAlphaMode::Mask => {
                mat = mat.with_alpha_cutoff(self.alpha_cutoff);
            }
            ImportedAlphaMode::Blend => {
                mat = mat.transparent(self.base_color_factor[3].clamp(0.0, 1.0));
            }
        }

        if let Some(id) = self
            .base_color_texture
            .and_then(|i| textures.get(i).copied().flatten())
        {
            mat.albedo_map = Some(id);
        }
        if let Some(id) = self
            .metallic_roughness_texture
            .and_then(|i| textures.get(i).copied().flatten())
        {
            mat.roughness_map = Some(id);
        }
        if let Some(id) = self
            .normal_texture
            .and_then(|i| textures.get(i).copied().flatten())
        {
            mat.normal_map = Some(id);
        }
        if let Some(id) = self
            .occlusion_texture
            .and_then(|i| textures.get(i).copied().flatten())
        {
            mat.ao_map = Some(id);
        }
        if let Some(id) = self
            .emissive_texture
            .and_then(|i| textures.get(i).copied().flatten())
        {
            mat.emissive_map = Some(id);
        }
        mat
    }
}

/// Decoded glTF 2.0 morph target delta buffers aligned 1:1 with [`ImportedPrimitive::mesh`] vertices.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ImportedMorphTarget {
    /// Morph target name.
    pub name: String,
    /// Per-vertex local position deltas (`POSITION`).
    pub position_deltas: Vec<[f32; 3]>,
    /// Optional per-vertex normal deltas (`NORMAL`; empty if omitted).
    pub normal_deltas: Vec<[f32; 3]>,
}

impl ImportedMorphTarget {
    /// Creates a morph target from `name` and per-vertex `position_deltas`.
    pub fn new(name: impl Into<String>, position_deltas: Vec<[f32; 3]>) -> Self {
        Self {
            name: name.into(),
            position_deltas,
            normal_deltas: Vec::new(),
        }
    }

    /// Attaches per-vertex `normal_deltas`.
    #[must_use]
    pub fn with_normal_deltas(mut self, normal_deltas: Vec<[f32; 3]>) -> Self {
        self.normal_deltas = normal_deltas;
        self
    }
}

/// Decoded glTF 2.0 triangle primitive chunk (`<= 65535` vertices) with aligned skinning and morph attributes.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ImportedPrimitive {
    /// Indexed triangle mesh (`u16` indices).
    pub mesh: MeshData,
    /// Optional index into [`GltfAsset::materials`].
    pub material: Option<usize>,
    /// Optional 4-bone joint indices per vertex (`JOINTS_0`, empty when unskinned).
    pub skin_joints: Vec<[u16; 4]>,
    /// Optional normalized 4-bone skin weights per vertex (`WEIGHTS_0`, empty when unskinned).
    pub skin_weights: Vec<[f32; 4]>,
    /// Morph target delta arrays aligned 1:1 with `mesh.vertices`.
    pub morph_targets: Vec<ImportedMorphTarget>,
}

/// Decoded glTF 2.0 mesh containing `u16`-safe [`ImportedPrimitive`] chunks and default morph weights.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ImportedMesh {
    /// Optional mesh name.
    pub name: String,
    /// Decoded triangle primitives (including split chunks for `> 65535`-vertex primitives).
    pub primitives: Vec<ImportedPrimitive>,
    /// Default morph target weights declared on the mesh.
    pub weights: Vec<f32>,
}

/// Decoded glTF 2.0 scene-graph node (`matrix` or TRS `Transform`, children, mesh, skin, and morph weights).
#[derive(Clone, Debug, PartialEq)]
pub struct ImportedNode {
    /// Optional node name.
    pub name: String,
    /// Local transform decomposed from `matrix` or `translation`/`rotation`/`scale`.
    pub transform: Transform,
    /// Child node indices into [`GltfAsset::nodes`].
    pub children: Vec<usize>,
    /// Optional mesh index into [`GltfAsset::meshes`].
    pub mesh: Option<usize>,
    /// Optional skin index into [`GltfAsset::skins`].
    pub skin: Option<usize>,
    /// Optional node-level initial morph target weights overriding [`ImportedMesh::weights`].
    pub weights: Vec<f32>,
}

impl Default for ImportedNode {
    fn default() -> Self {
        Self::new("", Transform::IDENTITY)
    }
}

impl ImportedNode {
    /// Creates a node with `name` and local `transform`.
    pub fn new(name: impl Into<String>, transform: Transform) -> Self {
        Self {
            name: name.into(),
            transform,
            children: Vec::new(),
            mesh: None,
            skin: None,
            weights: Vec::new(),
        }
    }

    /// Attaches a mesh index.
    #[inline]
    #[must_use]
    pub const fn with_mesh(mut self, mesh: usize) -> Self {
        self.mesh = Some(mesh);
        self
    }

    /// Attaches a skin index.
    #[inline]
    #[must_use]
    pub const fn with_skin(mut self, skin: usize) -> Self {
        self.skin = Some(skin);
        self
    }

    /// Sets child node indices.
    #[must_use]
    pub fn with_children(mut self, children: Vec<usize>) -> Self {
        self.children = children;
        self
    }

    /// Sets node-level initial morph target weights.
    #[must_use]
    pub fn with_weights(mut self, weights: Vec<f32>) -> Self {
        self.weights = weights;
        self
    }
}

/// Decoded glTF 2.0 scene listing root node indices.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ImportedScene {
    /// Optional scene name.
    pub name: String,
    /// Root node indices into [`GltfAsset::nodes`].
    pub nodes: Vec<usize>,
}

/// Decoded glTF 2.0 skeletal skin binding joint nodes to inverse bind matrices.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ImportedSkin {
    /// Optional skin name.
    pub name: String,
    /// Optional skeleton root node index in [`GltfAsset::nodes`].
    pub skeleton: Option<usize>,
    /// Joint node indices in [`GltfAsset::nodes`].
    pub joints: Vec<usize>,
    /// Per-joint inverse bind matrices (`joints.len()` entries, defaulting to [`Mat4::IDENTITY`]).
    pub inverse_bind_matrices: Vec<Mat4>,
}

impl ImportedSkin {
    /// Creates a skin from joint node indices and inverse bind matrices (padding missing entries with [`Mat4::IDENTITY`]).
    pub fn new(
        name: impl Into<String>,
        joints: Vec<usize>,
        mut inverse_bind_matrices: Vec<Mat4>,
    ) -> Self {
        inverse_bind_matrices.resize(joints.len(), Mat4::IDENTITY);
        Self {
            name: name.into(),
            skeleton: None,
            joints,
            inverse_bind_matrices,
        }
    }

    /// Sets the optional skeleton root node index.
    #[inline]
    #[must_use]
    pub const fn with_skeleton(mut self, skeleton: usize) -> Self {
        self.skeleton = Some(skeleton);
        self
    }
}

/// Target node property animated by an [`ImportedAnimationChannel`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ImportedChannelProperty {
    /// Node local translation (`VEC3` `[x, y, z]`).
    Translation,
    /// Node local quaternion rotation (`VEC4` `[x, y, z, w]`).
    Rotation,
    /// Node local scale (`VEC3` `[x, y, z]`).
    Scale,
    /// Morph target blend weights (`SCALAR` × target count).
    MorphWeights,
}

/// Keyframe interpolation algorithm declared on a glTF 2.0 animation sampler.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ImportedInterpolation {
    /// Stepwise constant hold (`"STEP"`).
    Step,
    /// Linear (or spherical linear for quaternions) interpolation (`"LINEAR"`).
    #[default]
    Linear,
    /// Cubic Hermite spline with `[in_tangent, value, out_tangent]` triplets (`"CUBICSPLINE"`).
    CubicSpline,
}

/// One decoded keyframe channel targeting a glTF node property.
#[derive(Clone, Debug, PartialEq)]
pub struct ImportedAnimationChannel {
    /// Target node index in [`GltfAsset::nodes`].
    pub target_node: usize,
    /// Animated property (`Translation`, `Rotation`, `Scale`, or `MorphWeights`).
    pub property: ImportedChannelProperty,
    /// Sampler interpolation mode.
    pub interpolation: ImportedInterpolation,
    /// Monotonically increasing keyframe timestamps in seconds.
    pub times: Vec<f32>,
    /// Flattened keyframe output floats (`3` per keyframe for `Translation`/`Scale`, `4` for
    /// `Rotation`, `target_count` for `MorphWeights`; `3×` those counts for `CubicSpline`).
    pub values: Vec<f32>,
}

impl ImportedAnimationChannel {
    /// Creates an animation channel.
    pub fn new(
        target_node: usize,
        property: ImportedChannelProperty,
        interpolation: ImportedInterpolation,
        times: Vec<f32>,
        values: Vec<f32>,
    ) -> Self {
        Self {
            target_node,
            property,
            interpolation,
            times,
            values,
        }
    }
}

/// Decoded glTF 2.0 animation clip containing keyframe channels.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ImportedAnimation {
    /// Optional animation name.
    pub name: String,
    /// Decoded keyframe channels.
    pub channels: Vec<ImportedAnimationChannel>,
}

impl ImportedAnimation {
    /// Creates an animation clip from `name` and `channels`.
    pub fn new(name: impl Into<String>, channels: Vec<ImportedAnimationChannel>) -> Self {
        Self {
            name: name.into(),
            channels,
        }
    }
}

/// Result of instantiating a [`GltfAsset`] into a Relic [`Scene`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GltfSceneInstance {
    /// Scene-graph root [`NodeId`]s spawned for the instantiated glTF scene.
    pub root_nodes: Vec<NodeId>,
    /// Mapping from glTF node index (`0..asset.nodes.len()`) to its spawned [`NodeId`].
    pub node_map: Vec<Option<NodeId>>,
    /// Mapping from glTF texture index (`0..asset.textures.len()`) to its registered [`TextureId`].
    pub textures: Vec<Option<TextureId>>,
}

/// Result of instantiating a rigged, morphed, and animated [`GltfAsset`] into a [`Scene`] and
/// [`AnimationMixer`] via [`GltfAsset::instantiate_animated_into`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GltfAnimatedInstance {
    /// Spawned scene root [`NodeId`]s, glTF-to-scene node table, and registered [`TextureId`]s.
    pub scene: GltfSceneInstance,
    /// [`ClipId`] handles registered in the [`AnimationMixer`] (1:1 with [`GltfAsset::animations`]).
    pub clips: Vec<ClipId>,
    /// Scene [`NodeId`]s onto which [`SkinnedMesh`] primitives were spawned.
    pub skinned_nodes: Vec<NodeId>,
}

/// Complete decoded glTF 2.0 / GLB asset.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GltfAsset {
    /// Decoded image sources.
    pub images: Vec<ImportedImage>,
    /// Decoded texture + sampler descriptors.
    pub textures: Vec<ImportedTexture>,
    /// Decoded PBR metallic-roughness materials.
    pub materials: Vec<ImportedMaterial>,
    /// Decoded meshes and `u16`-safe primitives.
    pub meshes: Vec<ImportedMesh>,
    /// Decoded hierarchy nodes.
    pub nodes: Vec<ImportedNode>,
    /// Decoded scene root lists.
    pub scenes: Vec<ImportedScene>,
    /// Active default scene index in [`Self::scenes`].
    pub default_scene: Option<usize>,
    /// Decoded skeletal skins.
    pub skins: Vec<ImportedSkin>,
    /// Decoded keyframe animation clips.
    pub animations: Vec<ImportedAnimation>,
}

impl GltfAsset {
    /// Registers decoded [`Texture2D`]s in `scene`, builds the full parent/child [`crate::Group`] and
    /// [`Mesh`] hierarchy with PBR [`StandardMaterial`]s for the default scene, and returns the
    /// resulting [`GltfSceneInstance`] handle table.
    pub fn instantiate_into(&self, scene: &mut Scene) -> GltfSceneInstance {
        let textures: Vec<Option<TextureId>> = self
            .textures
            .iter()
            .map(|t| t.texture.clone().map(|tex2d| scene.add_texture(tex2d)))
            .collect();

        let mut node_map: Vec<Option<NodeId>> = vec![None; self.nodes.len()];
        let mut visited: Vec<bool> = vec![false; self.nodes.len()];

        let root_indices = self.default_root_indices();

        let mut root_nodes = Vec::with_capacity(root_indices.len());
        for root_idx in root_indices {
            if let Some(id) = self.instantiate_node_recursive(
                root_idx,
                None,
                scene,
                &textures,
                &mut node_map,
                &mut visited,
            ) {
                root_nodes.push(id);
            }
        }

        GltfSceneInstance {
            root_nodes,
            node_map,
            textures,
        }
    }

    /// Instantiates the full glTF 2.0 node hierarchy, [`Texture2D`] maps, [`SkinnedMesh`]es
    /// (with [`Skeleton`] joint [`NodeId`]s, inverse-bind matrices, and [`MorphTarget`]s),
    /// unskinned morphed [`Mesh`]es, and keyframe [`AnimationClip`]s (`Translation`, `Rotation`,
    /// `Scale`, and `MorphWeights` across `Step`, `Linear`, and `CubicSpline`) into `scene` and
    /// `mixer`.
    pub fn instantiate_animated_into(
        &self,
        scene: &mut Scene,
        mixer: &mut AnimationMixer,
    ) -> GltfAnimatedInstance {
        let textures: Vec<Option<TextureId>> = self
            .textures
            .iter()
            .map(|t| t.texture.clone().map(|tex2d| scene.add_texture(tex2d)))
            .collect();

        let mut node_map: Vec<Option<NodeId>> = vec![None; self.nodes.len()];
        let mut visited: Vec<bool> = vec![false; self.nodes.len()];
        let mut spawn_order: Vec<usize> = Vec::with_capacity(self.nodes.len());

        let root_indices = self.default_root_indices();
        let mut root_nodes = Vec::with_capacity(root_indices.len());
        for root_idx in root_indices {
            if let Some(id) = self.spawn_graph_node_recursive(
                root_idx,
                None,
                scene,
                &mut node_map,
                &mut visited,
                &mut spawn_order,
            ) {
                root_nodes.push(id);
            }
        }

        // Ensure any joint referenced by an active skin is spawned even if its armature root was
        // omitted from `scenes[default_scene].nodes`.
        let mut parent_of: Vec<Option<usize>> = vec![None; self.nodes.len()];
        for (pi, n) in self.nodes.iter().enumerate() {
            for &ci in &n.children {
                if let Some(slot) = parent_of.get_mut(ci) {
                    *slot = Some(pi);
                }
            }
        }
        let used_skins: Vec<usize> = spawn_order
            .iter()
            .filter_map(|&ni| self.nodes.get(ni).and_then(|n| n.skin))
            .collect();
        for skin_idx in used_skins {
            let Some(skin) = self.skins.get(skin_idx) else {
                continue;
            };
            for &joint_idx in &skin.joints {
                if joint_idx >= self.nodes.len() || visited[joint_idx] {
                    continue;
                }
                let mut top = joint_idx;
                let mut guard = 0usize;
                while let Some(p) = parent_of[top] {
                    if visited[p] || guard >= self.nodes.len() {
                        break;
                    }
                    top = p;
                    guard += 1;
                }
                let attach_parent = parent_of[top].and_then(|p| node_map[p]);
                if let Some(id) = self.spawn_graph_node_recursive(
                    top,
                    attach_parent,
                    scene,
                    &mut node_map,
                    &mut visited,
                    &mut spawn_order,
                ) && attach_parent.is_none()
                {
                    root_nodes.push(id);
                }
            }
        }

        // Stage 2: Attach SkinnedMesh / Mesh primitives now that all joint NodeIds exist.
        let mut skinned_nodes = Vec::new();
        let mut morph_nodes_for_gltf: Vec<Vec<NodeId>> = vec![Vec::new(); self.nodes.len()];

        for &node_idx in &spawn_order {
            let Some(node) = self.nodes.get(node_idx) else {
                continue;
            };
            let Some(node_id) = node_map[node_idx] else {
                continue;
            };
            let Some(imported_mesh) = node.mesh.and_then(|mi| self.meshes.get(mi)) else {
                continue;
            };
            if imported_mesh.primitives.is_empty() {
                continue;
            }

            let initial_weights = if !node.weights.is_empty() {
                node.weights.clone()
            } else {
                imported_mesh.weights.clone()
            };
            let node_name = if node.name.is_empty() {
                format!("gltf_node_{node_idx}")
            } else {
                node.name.clone()
            };
            let resolved_skin = node
                .skin
                .and_then(|si| self.skins.get(si))
                .filter(|sk| !sk.joints.is_empty())
                .and_then(|sk| {
                    let mut joint_ids = Vec::with_capacity(sk.joints.len());
                    let mut ibms = Vec::with_capacity(sk.joints.len());
                    for (k, &j_idx) in sk.joints.iter().enumerate() {
                        if let Some(j_id) = node_map.get(j_idx).copied().flatten() {
                            joint_ids.push(j_id);
                            ibms.push(
                                sk.inverse_bind_matrices
                                    .get(k)
                                    .copied()
                                    .unwrap_or(Mat4::IDENTITY),
                            );
                        }
                    }
                    (!joint_ids.is_empty()).then(|| Skeleton::new(joint_ids, ibms))
                });

            let single_prim = imported_mesh.primitives.len() == 1;
            for (pi, prim) in imported_mesh.primitives.iter().enumerate() {
                let mat = prim
                    .material
                    .and_then(|idx| self.materials.get(idx))
                    .map_or_else(StandardMaterial::default, |im| {
                        im.to_standard_material(&textures)
                    });
                let morph_targets = convert_imported_morph_targets(&prim.morph_targets);
                let has_morphs = !morph_targets.is_empty();
                let prim_name = if single_prim {
                    node_name.clone()
                } else {
                    format!("{node_name}_prim_{pi}")
                };

                if let Some(skeleton) = &resolved_skin
                    && !prim.skin_joints.is_empty()
                {
                    let mut skinned = SkinnedMesh::new(
                        prim.mesh.clone(),
                        prim.skin_joints.clone(),
                        prim.skin_weights.clone(),
                        skeleton.clone(),
                        mat,
                    )
                    .with_name(prim_name);
                    if has_morphs {
                        skinned =
                            skinned.with_morph_targets(morph_targets, initial_weights.clone());
                    }
                    let spawned_id = if single_prim {
                        scene.attach_skinned_mesh_on_node(node_id, skinned);
                        node_id
                    } else {
                        scene.add_skinned_mesh_to(node_id, skinned)
                    };
                    skinned_nodes.push(spawned_id);
                    if has_morphs {
                        morph_nodes_for_gltf[node_idx].push(spawned_id);
                    }
                } else {
                    let mut mesh_obj =
                        Mesh::new(Geometry::custom(prim.mesh.clone()), mat).with_name(prim_name);
                    if has_morphs {
                        mesh_obj =
                            mesh_obj.with_morph_targets(morph_targets, initial_weights.clone());
                    }
                    let spawned_id = if single_prim {
                        scene.attach_mesh_on_node(node_id, mesh_obj);
                        node_id
                    } else {
                        scene.add_mesh_to(node_id, mesh_obj)
                    };
                    if has_morphs {
                        morph_nodes_for_gltf[node_idx].push(spawned_id);
                    }
                }
            }
        }

        // Stage 3: Convert ImportedAnimation clips into KeyframeTracks registered in `mixer`.
        let mut clips = Vec::with_capacity(self.animations.len());
        for (ai, anim) in self.animations.iter().enumerate() {
            let clip_name = if anim.name.is_empty() {
                format!("gltf_clip_{ai}")
            } else {
                anim.name.clone()
            };
            let mut tracks = Vec::with_capacity(anim.channels.len());
            for ch in &anim.channels {
                let Some(target_node_id) = node_map.get(ch.target_node).copied().flatten() else {
                    continue;
                };
                let interp = match ch.interpolation {
                    ImportedInterpolation::Step => Interpolation::Step,
                    ImportedInterpolation::Linear => Interpolation::Linear,
                    ImportedInterpolation::CubicSpline => Interpolation::CubicSpline,
                };
                match ch.property {
                    ImportedChannelProperty::Translation => {
                        let vals: Vec<Vec3> = ch
                            .values
                            .as_chunks::<3>()
                            .0
                            .iter()
                            .map(|&[x, y, z]| Vec3::new(x, y, z))
                            .collect();
                        if !ch.times.is_empty() && !vals.is_empty() {
                            tracks.push(KeyframeTrack::new(
                                TrackTarget::Translation(target_node_id),
                                interp,
                                ch.times.clone(),
                                TrackValues::Vec3(vals),
                            ));
                        }
                    }
                    ImportedChannelProperty::Scale => {
                        let vals: Vec<Vec3> = ch
                            .values
                            .as_chunks::<3>()
                            .0
                            .iter()
                            .map(|&[x, y, z]| Vec3::new(x, y, z))
                            .collect();
                        if !ch.times.is_empty() && !vals.is_empty() {
                            tracks.push(KeyframeTrack::new(
                                TrackTarget::Scale(target_node_id),
                                interp,
                                ch.times.clone(),
                                TrackValues::Vec3(vals),
                            ));
                        }
                    }
                    ImportedChannelProperty::Rotation => {
                        let vals: Vec<Quat> = ch
                            .values
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .map(|&[x, y, z, w]| Quat::from_xyzw(x, y, z, w))
                            .collect();
                        if !ch.times.is_empty() && !vals.is_empty() {
                            tracks.push(KeyframeTrack::new(
                                TrackTarget::Rotation(target_node_id),
                                interp,
                                ch.times.clone(),
                                TrackValues::Quat(vals),
                            ));
                        }
                    }
                    ImportedChannelProperty::MorphWeights => {
                        if ch.times.is_empty() || ch.values.is_empty() {
                            continue;
                        }
                        let per_key: usize = match interp {
                            Interpolation::CubicSpline => 3,
                            Interpolation::Step | Interpolation::Linear => 1,
                        };
                        let mesh_stride = self
                            .nodes
                            .get(ch.target_node)
                            .and_then(|n| n.mesh)
                            .and_then(|mi| self.meshes.get(mi))
                            .and_then(|m| {
                                m.primitives
                                    .first()
                                    .map(|p| p.morph_targets.len())
                                    .filter(|&len| len > 0)
                                    .or_else(|| (!m.weights.is_empty()).then_some(m.weights.len()))
                            });
                        let stride = mesh_stride.unwrap_or_else(|| {
                            ch.values
                                .len()
                                .checked_div(per_key.saturating_mul(ch.times.len()))
                                .unwrap_or(0)
                        });
                        if stride == 0 {
                            continue;
                        }
                        let targets = morph_nodes_for_gltf
                            .get(ch.target_node)
                            .filter(|v| !v.is_empty());
                        if let Some(prim_nodes) = targets {
                            for &prim_id in prim_nodes {
                                tracks.push(KeyframeTrack::new(
                                    TrackTarget::MorphWeights(prim_id),
                                    interp,
                                    ch.times.clone(),
                                    TrackValues::MorphWeights {
                                        stride,
                                        values: ch.values.clone(),
                                    },
                                ));
                            }
                        } else {
                            tracks.push(KeyframeTrack::new(
                                TrackTarget::MorphWeights(target_node_id),
                                interp,
                                ch.times.clone(),
                                TrackValues::MorphWeights {
                                    stride,
                                    values: ch.values.clone(),
                                },
                            ));
                        }
                    }
                }
            }
            clips.push(mixer.add_clip(AnimationClip::new(clip_name, tracks)));
        }

        GltfAnimatedInstance {
            scene: GltfSceneInstance {
                root_nodes,
                node_map,
                textures,
            },
            clips,
            skinned_nodes,
        }
    }

    fn default_root_indices(&self) -> Vec<usize> {
        if let Some(scene_idx) = self
            .default_scene
            .filter(|&i| i < self.scenes.len())
            .or_else(|| (!self.scenes.is_empty()).then_some(0))
        {
            self.scenes[scene_idx].nodes.clone()
        } else {
            let mut has_parent = vec![false; self.nodes.len()];
            for n in &self.nodes {
                for &c in &n.children {
                    if let Some(slot) = has_parent.get_mut(c) {
                        *slot = true;
                    }
                }
            }
            (0..self.nodes.len()).filter(|&i| !has_parent[i]).collect()
        }
    }

    fn spawn_graph_node_recursive(
        &self,
        node_idx: usize,
        parent: Option<NodeId>,
        scene: &mut Scene,
        node_map: &mut [Option<NodeId>],
        visited: &mut [bool],
        spawn_order: &mut Vec<usize>,
    ) -> Option<NodeId> {
        let node = self.nodes.get(node_idx)?;
        if *visited.get(node_idx)? {
            return None;
        }
        visited[node_idx] = true;

        let node_name = if node.name.is_empty() {
            format!("gltf_node_{node_idx}")
        } else {
            node.name.clone()
        };
        let id = match parent {
            Some(p) => scene.add_group_to(p, node_name, node.transform),
            None => scene.add_group(node_name, node.transform),
        };
        node_map[node_idx] = Some(id);
        spawn_order.push(node_idx);

        for &child_idx in &node.children {
            let _ = self.spawn_graph_node_recursive(
                child_idx,
                Some(id),
                scene,
                node_map,
                visited,
                spawn_order,
            );
        }
        Some(id)
    }

    fn instantiate_node_recursive(
        &self,
        node_idx: usize,
        parent: Option<NodeId>,
        scene: &mut Scene,
        textures: &[Option<TextureId>],
        node_map: &mut [Option<NodeId>],
        visited: &mut [bool],
    ) -> Option<NodeId> {
        let node = self.nodes.get(node_idx)?;
        if *visited.get(node_idx)? {
            return None;
        }
        visited[node_idx] = true;

        let node_name = if node.name.is_empty() {
            format!("gltf_node_{node_idx}")
        } else {
            node.name.clone()
        };

        let imported_mesh = node.mesh.and_then(|mi| self.meshes.get(mi));
        let id = match imported_mesh {
            Some(m) if m.primitives.len() == 1 => {
                let prim = &m.primitives[0];
                let mat = prim
                    .material
                    .and_then(|idx| self.materials.get(idx))
                    .map_or_else(StandardMaterial::default, |im| {
                        im.to_standard_material(textures)
                    });
                let mut mesh_obj = Mesh::new(Geometry::custom(prim.mesh.clone()), mat)
                    .with_name(node_name)
                    .with_transform(node.transform);
                if !prim.morph_targets.is_empty() {
                    let initial_w = if !node.weights.is_empty() {
                        node.weights.clone()
                    } else {
                        m.weights.clone()
                    };
                    mesh_obj = mesh_obj.with_morph_targets(
                        convert_imported_morph_targets(&prim.morph_targets),
                        initial_w,
                    );
                }
                match parent {
                    Some(p) => scene.add_mesh_to(p, mesh_obj),
                    None => scene.add_mesh(mesh_obj),
                }
            }
            Some(m) if m.primitives.len() > 1 => {
                let group_id = match parent {
                    Some(p) => scene.add_group_to(p, node_name.clone(), node.transform),
                    None => scene.add_group(node_name.clone(), node.transform),
                };
                for (pi, prim) in m.primitives.iter().enumerate() {
                    let mat = prim
                        .material
                        .and_then(|idx| self.materials.get(idx))
                        .map_or_else(StandardMaterial::default, |im| {
                            im.to_standard_material(textures)
                        });
                    let prim_mesh = Mesh::new(Geometry::custom(prim.mesh.clone()), mat)
                        .with_name(format!("{node_name}_prim_{pi}"));
                    scene.add_mesh_to(group_id, prim_mesh);
                }
                group_id
            }
            _ => match parent {
                Some(p) => scene.add_group_to(p, node_name, node.transform),
                None => scene.add_group(node_name, node.transform),
            },
        };

        node_map[node_idx] = Some(id);
        for &child_idx in &node.children {
            let _ = self.instantiate_node_recursive(
                child_idx,
                Some(id),
                scene,
                textures,
                node_map,
                visited,
            );
        }
        Some(id)
    }
}

fn convert_imported_morph_targets(imported: &[ImportedMorphTarget]) -> Vec<MorphTarget> {
    imported
        .iter()
        .map(|mt| {
            let mut target = MorphTarget::new(mt.name.clone(), mt.position_deltas.clone());
            if !mt.normal_deltas.is_empty() {
                target = target.with_normal_deltas(mt.normal_deltas.clone());
            }
            target
        })
        .collect()
}

// ============================================================================
// 6. glTF 2.0 / GLB Decoder Implementation
// ============================================================================

#[derive(Clone, Copy)]
struct BufferViewDef {
    buffer: usize,
    byte_offset: usize,
    byte_length: usize,
    byte_stride: Option<usize>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum AccessorKind {
    Scalar,
    Vec2,
    Vec3,
    Vec4,
    Mat2,
    Mat3,
    Mat4,
}

impl AccessorKind {
    fn from_str(s: &str) -> Option<Self> {
        match s {
            "SCALAR" => Some(Self::Scalar),
            "VEC2" => Some(Self::Vec2),
            "VEC3" => Some(Self::Vec3),
            "VEC4" => Some(Self::Vec4),
            "MAT2" => Some(Self::Mat2),
            "MAT3" => Some(Self::Mat3),
            "MAT4" => Some(Self::Mat4),
            _ => None,
        }
    }

    const fn components(self) -> usize {
        match self {
            Self::Scalar => 1,
            Self::Vec2 => 2,
            Self::Vec3 => 3,
            Self::Vec4 | Self::Mat2 => 4,
            Self::Mat3 => 9,
            Self::Mat4 => 16,
        }
    }
}

#[derive(Clone, Copy)]
struct AccessorDef {
    buffer_view: Option<usize>,
    byte_offset: usize,
    component_type: u32,
    normalized: bool,
    count: usize,
    kind: AccessorKind,
}

fn component_byte_size(component_type: u32) -> Result<usize, AssetError> {
    match component_type {
        COMPONENT_I8 | COMPONENT_U8 => Ok(1),
        COMPONENT_I16 | COMPONENT_U16 => Ok(2),
        COMPONENT_U32 | COMPONENT_F32 => Ok(4),
        other => Err(AssetError::InvalidAccessor(format!(
            "unsupported componentType {other}"
        ))),
    }
}

fn buffer_view_slice<'a>(
    buffers: &'a [Vec<u8>],
    views: &[BufferViewDef],
    view_idx: usize,
) -> Result<(&'a [u8], Option<usize>), AssetError> {
    let view = views.get(view_idx).ok_or_else(|| {
        AssetError::InvalidAccessor(format!("bufferView {view_idx} out of bounds"))
    })?;
    let buf = buffers
        .get(view.buffer)
        .ok_or(AssetError::MissingBuffer(view.buffer))?;
    let end = view
        .byte_offset
        .checked_add(view.byte_length)
        .ok_or_else(|| AssetError::InvalidAccessor(String::from("bufferView offset overflow")))?;
    let slice = buf.get(view.byte_offset..end).ok_or_else(|| {
        AssetError::InvalidAccessor(format!(
            "bufferView {view_idx} ({}..{end}) exceeds buffer {} len {}",
            view.byte_offset,
            view.buffer,
            buf.len()
        ))
    })?;
    Ok((slice, view.byte_stride))
}

fn decode_component_f32(
    bytes: &[u8],
    component_type: u32,
    normalized: bool,
) -> Result<f32, AssetError> {
    match component_type {
        COMPONENT_F32 => {
            let s = bytes.get(0..4).ok_or_else(|| {
                AssetError::InvalidAccessor(String::from("truncated f32 component"))
            })?;
            Ok(f32::from_le_bytes([s[0], s[1], s[2], s[3]]))
        }
        COMPONENT_I8 => {
            let v = *bytes
                .first()
                .ok_or_else(|| AssetError::InvalidAccessor(String::from("truncated i8")))?
                as i8;
            Ok(if normalized {
                (f32::from(v) / 127.0).max(-1.0)
            } else {
                f32::from(v)
            })
        }
        COMPONENT_U8 => {
            let v = *bytes
                .first()
                .ok_or_else(|| AssetError::InvalidAccessor(String::from("truncated u8")))?;
            Ok(if normalized {
                f32::from(v) / 255.0
            } else {
                f32::from(v)
            })
        }
        COMPONENT_I16 => {
            let s = bytes.get(0..2).ok_or_else(|| {
                AssetError::InvalidAccessor(String::from("truncated i16 component"))
            })?;
            let v = i16::from_le_bytes([s[0], s[1]]);
            Ok(if normalized {
                (f32::from(v) / 32767.0).max(-1.0)
            } else {
                f32::from(v)
            })
        }
        COMPONENT_U16 => {
            let s = bytes.get(0..2).ok_or_else(|| {
                AssetError::InvalidAccessor(String::from("truncated u16 component"))
            })?;
            let v = u16::from_le_bytes([s[0], s[1]]);
            Ok(if normalized {
                f32::from(v) / 65535.0
            } else {
                f32::from(v)
            })
        }
        COMPONENT_U32 => {
            let s = bytes.get(0..4).ok_or_else(|| {
                AssetError::InvalidAccessor(String::from("truncated u32 component"))
            })?;
            let v = u32::from_le_bytes([s[0], s[1], s[2], s[3]]);
            Ok(if normalized {
                (f64::from(v) / 4_294_967_295.0) as f32
            } else {
                v as f32
            })
        }
        other => Err(AssetError::InvalidAccessor(format!(
            "unsupported componentType {other}"
        ))),
    }
}

fn decode_component_u32(bytes: &[u8], component_type: u32) -> Result<u32, AssetError> {
    match component_type {
        COMPONENT_U8 => bytes
            .first()
            .copied()
            .map(u32::from)
            .ok_or_else(|| AssetError::InvalidAccessor(String::from("truncated u8 index"))),
        COMPONENT_U16 => {
            let s = bytes
                .get(0..2)
                .ok_or_else(|| AssetError::InvalidAccessor(String::from("truncated u16 index")))?;
            Ok(u32::from(u16::from_le_bytes([s[0], s[1]])))
        }
        COMPONENT_U32 => {
            let s = bytes
                .get(0..4)
                .ok_or_else(|| AssetError::InvalidAccessor(String::from("truncated u32 index")))?;
            Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
        }
        other => Err(AssetError::InvalidAccessor(format!(
            "invalid integer componentType {other}"
        ))),
    }
}

fn accessor_layout(
    acc: AccessorDef,
    view_len: usize,
    view_stride: Option<usize>,
) -> Result<(usize, usize, usize), AssetError> {
    let comp_bytes = component_byte_size(acc.component_type)?;
    // Per glTF 2.0 §3.6.2.4, MAT2 and MAT3 pad each column to 4-byte boundaries when 1- or 2-byte components are used.
    let elem_bytes = match (acc.kind, comp_bytes) {
        (AccessorKind::Mat2, 1) => 8,
        (AccessorKind::Mat3, 1) => 12,
        (AccessorKind::Mat3, 2) => 24,
        _ => acc.kind.components() * comp_bytes,
    };
    let stride = view_stride.unwrap_or(elem_bytes);
    if stride < elem_bytes {
        return Err(AssetError::InvalidAccessor(format!(
            "byteStride {stride} smaller than element size {elem_bytes}"
        )));
    }
    if acc.count > 0 {
        let span = (acc.count - 1)
            .checked_mul(stride)
            .and_then(|s| s.checked_add(elem_bytes))
            .and_then(|s| acc.byte_offset.checked_add(s))
            .ok_or_else(|| AssetError::InvalidAccessor(String::from("accessor span overflow")))?;
        if span > view_len {
            return Err(AssetError::InvalidAccessor(format!(
                "accessor span {span} exceeds bufferView length {view_len}"
            )));
        }
    }
    Ok((comp_bytes, elem_bytes, stride))
}

fn read_accessor_floats(
    buffers: &[Vec<u8>],
    views: &[BufferViewDef],
    accessors: &[AccessorDef],
    acc_idx: usize,
    expected_kind: Option<AccessorKind>,
) -> Result<(AccessorDef, Vec<f32>), AssetError> {
    let acc = *accessors
        .get(acc_idx)
        .ok_or_else(|| AssetError::InvalidAccessor(format!("accessor {acc_idx} out of bounds")))?;
    if let Some(expected) = expected_kind
        && acc.kind != expected
    {
        return Err(AssetError::InvalidAccessor(format!(
            "accessor {acc_idx} kind mismatch"
        )));
    }
    let comps = acc.kind.components();
    let total = acc
        .count
        .checked_mul(comps)
        .ok_or_else(|| AssetError::InvalidAccessor(String::from("accessor count overflow")))?;
    let Some(view_idx) = acc.buffer_view else {
        return Ok((acc, vec![0.0; total]));
    };

    let (slice, view_stride) = buffer_view_slice(buffers, views, view_idx)?;
    let (comp_bytes, _elem_bytes, stride) = accessor_layout(acc, slice.len(), view_stride)?;
    let mut out = Vec::with_capacity(total);

    for i in 0..acc.count {
        let elem_base = acc.byte_offset + i * stride;
        match (acc.kind, comp_bytes) {
            (AccessorKind::Mat2, 1) => {
                for col in 0..2 {
                    for row in 0..2 {
                        let off = elem_base + col * 4 + row;
                        out.push(decode_component_f32(
                            &slice[off..],
                            acc.component_type,
                            acc.normalized,
                        )?);
                    }
                }
            }
            (AccessorKind::Mat3, 1 | 2) => {
                let col_stride = if comp_bytes == 1 { 4 } else { 8 };
                for col in 0..3 {
                    for row in 0..3 {
                        let off = elem_base + col * col_stride + row * comp_bytes;
                        out.push(decode_component_f32(
                            &slice[off..],
                            acc.component_type,
                            acc.normalized,
                        )?);
                    }
                }
            }
            _ => {
                for c in 0..comps {
                    let off = elem_base + c * comp_bytes;
                    out.push(decode_component_f32(
                        &slice[off..],
                        acc.component_type,
                        acc.normalized,
                    )?);
                }
            }
        }
    }
    Ok((acc, out))
}

fn read_accessor_vec2(
    buffers: &[Vec<u8>],
    views: &[BufferViewDef],
    accessors: &[AccessorDef],
    acc_idx: usize,
) -> Result<Vec<[f32; 2]>, AssetError> {
    let (_, raw) =
        read_accessor_floats(buffers, views, accessors, acc_idx, Some(AccessorKind::Vec2))?;
    Ok(raw.as_chunks::<2>().0.to_vec())
}

fn read_accessor_vec3(
    buffers: &[Vec<u8>],
    views: &[BufferViewDef],
    accessors: &[AccessorDef],
    acc_idx: usize,
) -> Result<Vec<[f32; 3]>, AssetError> {
    let (_, raw) =
        read_accessor_floats(buffers, views, accessors, acc_idx, Some(AccessorKind::Vec3))?;
    Ok(raw.as_chunks::<3>().0.to_vec())
}

fn read_accessor_vec4(
    buffers: &[Vec<u8>],
    views: &[BufferViewDef],
    accessors: &[AccessorDef],
    acc_idx: usize,
) -> Result<Vec<[f32; 4]>, AssetError> {
    let (_, raw) =
        read_accessor_floats(buffers, views, accessors, acc_idx, Some(AccessorKind::Vec4))?;
    Ok(raw.as_chunks::<4>().0.to_vec())
}

fn read_accessor_mat4(
    buffers: &[Vec<u8>],
    views: &[BufferViewDef],
    accessors: &[AccessorDef],
    acc_idx: usize,
) -> Result<Vec<Mat4>, AssetError> {
    let (_, raw) =
        read_accessor_floats(buffers, views, accessors, acc_idx, Some(AccessorKind::Mat4))?;
    Ok(raw
        .as_chunks::<16>()
        .0
        .iter()
        .map(Mat4::from_cols_array)
        .collect())
}

fn read_accessor_indices(
    buffers: &[Vec<u8>],
    views: &[BufferViewDef],
    accessors: &[AccessorDef],
    acc_idx: usize,
) -> Result<Vec<u32>, AssetError> {
    let acc = *accessors.get(acc_idx).ok_or_else(|| {
        AssetError::InvalidAccessor(format!("index accessor {acc_idx} out of bounds"))
    })?;
    if acc.kind != AccessorKind::Scalar {
        return Err(AssetError::InvalidAccessor(format!(
            "index accessor {acc_idx} must be SCALAR"
        )));
    }
    let Some(view_idx) = acc.buffer_view else {
        return Ok(vec![0; acc.count]);
    };
    let (slice, view_stride) = buffer_view_slice(buffers, views, view_idx)?;
    let (_comp_bytes, _elem_bytes, stride) = accessor_layout(acc, slice.len(), view_stride)?;
    let mut out = Vec::with_capacity(acc.count);
    for i in 0..acc.count {
        let off = acc.byte_offset + i * stride;
        out.push(decode_component_u32(&slice[off..], acc.component_type)?);
    }
    Ok(out)
}

fn read_accessor_joints(
    buffers: &[Vec<u8>],
    views: &[BufferViewDef],
    accessors: &[AccessorDef],
    acc_idx: usize,
) -> Result<Vec<[u16; 4]>, AssetError> {
    let acc = *accessors.get(acc_idx).ok_or_else(|| {
        AssetError::InvalidAccessor(format!("JOINTS_0 accessor {acc_idx} out of bounds"))
    })?;
    if acc.kind != AccessorKind::Vec4 {
        return Err(AssetError::InvalidAccessor(format!(
            "JOINTS_0 accessor {acc_idx} must be VEC4"
        )));
    }
    if !matches!(acc.component_type, COMPONENT_U8 | COMPONENT_U16) {
        return Err(AssetError::InvalidAccessor(format!(
            "JOINTS_0 accessor {acc_idx} must use u8 (5121) or u16 (5123)"
        )));
    }
    let Some(view_idx) = acc.buffer_view else {
        return Ok(vec![[0; 4]; acc.count]);
    };
    let (slice, view_stride) = buffer_view_slice(buffers, views, view_idx)?;
    let (comp_bytes, _elem_bytes, stride) = accessor_layout(acc, slice.len(), view_stride)?;
    let mut out = Vec::with_capacity(acc.count);
    for i in 0..acc.count {
        let base = acc.byte_offset + i * stride;
        let mut joints = [0u16; 4];
        for (c, slot) in joints.iter_mut().enumerate() {
            let v = decode_component_u32(&slice[base + c * comp_bytes..], acc.component_type)?;
            *slot = u16::try_from(v).unwrap_or(u16::MAX);
        }
        out.push(joints);
    }
    Ok(out)
}

#[inline]
fn normalize_skin_weights(w: [f32; 4]) -> [f32; 4] {
    let clamped = [w[0].max(0.0), w[1].max(0.0), w[2].max(0.0), w[3].max(0.0)];
    let sum = clamped[0] + clamped[1] + clamped[2] + clamped[3];
    if sum > 1e-8 {
        [
            clamped[0] / sum,
            clamped[1] / sum,
            clamped[2] / sum,
            clamped[3] / sum,
        ]
    } else {
        [0.0, 0.0, 0.0, 0.0]
    }
}

fn map_gltf_wrap(code: u32) -> TextureWrap {
    match code {
        33071 => TextureWrap::ClampToEdge,
        33648 => TextureWrap::MirrorRepeat,
        _ => TextureWrap::Repeat,
    }
}

fn map_gltf_filter(mag: Option<u32>, min: Option<u32>) -> TextureFilter {
    match mag.or(min) {
        Some(9728 | 9984 | 9986) => TextureFilter::Nearest,
        _ => TextureFilter::Linear,
    }
}

fn infer_mime_from_uri(uri: &str) -> Option<String> {
    let lower = uri.to_ascii_lowercase();
    if lower.ends_with(".png") {
        Some(String::from("image/png"))
    } else if lower.ends_with(".jpg") || lower.ends_with(".jpeg") {
        Some(String::from("image/jpeg"))
    } else if lower.ends_with(".bmp") {
        Some(String::from("image/bmp"))
    } else if lower.ends_with(".tga") {
        Some(String::from("image/tga"))
    } else if lower.ends_with(".rgba") {
        Some(String::from("image/x-rgba8"))
    } else {
        None
    }
}

fn json_f32_array<const N: usize>(val: &JsonValue, label: &str) -> Result<[f32; N], AssetError> {
    let arr = val.as_array().ok_or_else(|| {
        AssetError::MalformedJson(format!("{label} must be a JSON array of {N} numbers"))
    })?;
    if arr.len() != N {
        return Err(AssetError::MalformedJson(format!(
            "{label} expected {N} numbers, found {}",
            arr.len()
        )));
    }
    let mut out = [0.0_f32; N];
    for (i, item) in arr.iter().enumerate() {
        out[i] = item.as_f32().ok_or_else(|| {
            AssetError::MalformedJson(format!("{label}[{i}] is not a finite number"))
        })?;
    }
    Ok(out)
}

fn compute_smooth_normals(positions: &[[f32; 3]], tri_indices: &[u32]) -> Vec<[f32; 3]> {
    let mut acc = vec![Vec3::ZERO; positions.len()];
    for tri in tri_indices.as_chunks::<3>().0 {
        let (Some(&p0), Some(&p1), Some(&p2)) = (
            positions.get(tri[0] as usize),
            positions.get(tri[1] as usize),
            positions.get(tri[2] as usize),
        ) else {
            continue;
        };
        let a = Vec3::from_array(p0);
        let b = Vec3::from_array(p1);
        let c = Vec3::from_array(p2);
        let area_normal = (b - a).cross(c - a);
        acc[tri[0] as usize] += area_normal;
        acc[tri[1] as usize] += area_normal;
        acc[tri[2] as usize] += area_normal;
    }
    acc.into_iter()
        .map(|n| n.normalize_or(Vec3::Y).to_array())
        .collect()
}

fn topology_to_triangle_list(mode: u32, raw_indices: Vec<u32>) -> Result<Vec<u32>, AssetError> {
    match mode {
        4 => {
            if !raw_indices.len().is_multiple_of(3) {
                return Err(AssetError::InvalidAccessor(format!(
                    "TRIANGLES index count {} is not a multiple of 3",
                    raw_indices.len()
                )));
            }
            Ok(raw_indices)
        }
        5 => {
            if raw_indices.len() < 3 {
                return Ok(Vec::new());
            }
            let mut tris = Vec::with_capacity((raw_indices.len() - 2) * 3);
            for i in 0..(raw_indices.len() - 2) {
                let (a, b, c) = if i & 1 == 0 {
                    (raw_indices[i], raw_indices[i + 1], raw_indices[i + 2])
                } else {
                    (raw_indices[i + 1], raw_indices[i], raw_indices[i + 2])
                };
                tris.extend_from_slice(&[a, b, c]);
            }
            Ok(tris)
        }
        6 => {
            if raw_indices.len() < 3 {
                return Ok(Vec::new());
            }
            let mut tris = Vec::with_capacity((raw_indices.len() - 2) * 3);
            let v0 = raw_indices[0];
            for i in 1..(raw_indices.len() - 1) {
                tris.extend_from_slice(&[v0, raw_indices[i], raw_indices[i + 1]]);
            }
            Ok(tris)
        }
        other => Err(AssetError::InvalidAccessor(format!(
            "unsupported glTF primitive topology mode {other}"
        ))),
    }
}

fn split_imported_primitive(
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

fn decode_gltf_root(
    root: &JsonValue,
    glb_bin: Option<&[u8]>,
    options: GltfLoadOptions,
    mut resolver: impl FnMut(&str) -> Result<Vec<u8>, AssetError>,
) -> Result<GltfAsset, AssetError> {
    if root.as_object().is_none() {
        return Err(AssetError::MalformedJson(String::from(
            "glTF root must be a JSON object",
        )));
    }

    // Validate asset.version == "2.0" / "2.x".
    let asset_obj = root.get("asset").ok_or_else(|| {
        AssetError::MalformedJson(String::from("missing required glTF 'asset' header"))
    })?;
    let version_str = asset_obj
        .get("version")
        .and_then(JsonValue::as_str)
        .ok_or_else(|| AssetError::MalformedJson(String::from("missing 'asset.version' string")))?;
    let major_str = version_str.split('.').next().unwrap_or("");
    let major = major_str.parse::<u32>().map_err(|_| {
        AssetError::MalformedJson(format!("invalid 'asset.version': '{version_str}'"))
    })?;
    if major != 2 {
        return Err(AssetError::UnsupportedVersion(major));
    }

    // 1. Buffers
    let mut buffers: Vec<Vec<u8>> = Vec::new();
    if let Some(bufs_val) = root.get("buffers") {
        let bufs_arr = bufs_val
            .as_array()
            .ok_or_else(|| AssetError::MalformedJson(String::from("'buffers' must be an array")))?;
        for (bi, b_obj) in bufs_arr.iter().enumerate() {
            let byte_length = b_obj
                .get("byteLength")
                .and_then(JsonValue::as_usize)
                .ok_or_else(|| {
                    AssetError::MalformedJson(format!("buffers[{bi}] missing 'byteLength'"))
                })?;
            let data = if let Some(uri_val) = b_obj.get("uri") {
                let uri = uri_val.as_str().ok_or_else(|| {
                    AssetError::MalformedJson(format!("buffers[{bi}].uri must be a string"))
                })?;
                if uri.len() >= 5 && uri[..5].eq_ignore_ascii_case("data:") {
                    decode_data_uri(uri)?.1
                } else {
                    resolver(uri)?
                }
            } else if bi == 0 {
                glb_bin.ok_or(AssetError::MissingBuffer(0))?.to_vec()
            } else {
                return Err(AssetError::MissingBuffer(bi));
            };
            if data.len() < byte_length {
                return Err(AssetError::MissingBuffer(bi));
            }
            buffers.push(data);
        }
    }

    // 2. BufferViews
    let mut views: Vec<BufferViewDef> = Vec::new();
    if let Some(views_val) = root.get("bufferViews") {
        let views_arr = views_val.as_array().ok_or_else(|| {
            AssetError::MalformedJson(String::from("'bufferViews' must be an array"))
        })?;
        for (vi, v_obj) in views_arr.iter().enumerate() {
            let buffer = v_obj
                .get("buffer")
                .and_then(JsonValue::as_usize)
                .ok_or_else(|| {
                    AssetError::MalformedJson(format!("bufferViews[{vi}] missing 'buffer'"))
                })?;
            if buffer >= buffers.len() {
                return Err(AssetError::MissingBuffer(buffer));
            }
            let byte_offset = match v_obj.get("byteOffset") {
                Some(v) => v.as_usize().ok_or_else(|| {
                    AssetError::MalformedJson(format!("bufferViews[{vi}].byteOffset invalid"))
                })?,
                None => 0,
            };
            let byte_length = v_obj
                .get("byteLength")
                .and_then(JsonValue::as_usize)
                .ok_or_else(|| {
                    AssetError::MalformedJson(format!("bufferViews[{vi}] missing 'byteLength'"))
                })?;
            let byte_stride = match v_obj.get("byteStride") {
                Some(v) => {
                    let s = v.as_usize().ok_or_else(|| {
                        AssetError::MalformedJson(format!("bufferViews[{vi}].byteStride invalid"))
                    })?;
                    if !(4..=252).contains(&s) {
                        return Err(AssetError::InvalidAccessor(format!(
                            "bufferViews[{vi}].byteStride {s} out of [4, 252]"
                        )));
                    }
                    Some(s)
                }
                None => None,
            };
            let end = byte_offset.checked_add(byte_length).ok_or_else(|| {
                AssetError::InvalidAccessor(format!("bufferViews[{vi}] byte range overflow"))
            })?;
            if end > buffers[buffer].len() {
                return Err(AssetError::InvalidAccessor(format!(
                    "bufferViews[{vi}] range {byte_offset}..{end} exceeds buffer {buffer}"
                )));
            }
            views.push(BufferViewDef {
                buffer,
                byte_offset,
                byte_length,
                byte_stride,
            });
        }
    }

    // 3. Accessors
    let mut accessors: Vec<AccessorDef> = Vec::new();
    if let Some(accs_val) = root.get("accessors") {
        let accs_arr = accs_val.as_array().ok_or_else(|| {
            AssetError::MalformedJson(String::from("'accessors' must be an array"))
        })?;
        for (ai, a_obj) in accs_arr.iter().enumerate() {
            let buffer_view = match a_obj.get("bufferView") {
                Some(v) => Some(v.as_usize().ok_or_else(|| {
                    AssetError::MalformedJson(format!("accessors[{ai}].bufferView invalid"))
                })?),
                None => None,
            };
            let byte_offset = match a_obj.get("byteOffset") {
                Some(v) => v.as_usize().ok_or_else(|| {
                    AssetError::MalformedJson(format!("accessors[{ai}].byteOffset invalid"))
                })?,
                None => 0,
            };
            let component_type = a_obj
                .get("componentType")
                .and_then(JsonValue::as_u32)
                .ok_or_else(|| {
                    AssetError::MalformedJson(format!("accessors[{ai}] missing 'componentType'"))
                })?;
            let _ = component_byte_size(component_type)?;
            let normalized = a_obj
                .get("normalized")
                .and_then(JsonValue::as_bool)
                .unwrap_or(false);
            let count = a_obj
                .get("count")
                .and_then(JsonValue::as_usize)
                .ok_or_else(|| {
                    AssetError::MalformedJson(format!("accessors[{ai}] missing 'count'"))
                })?;
            let kind_str = a_obj
                .get("type")
                .and_then(JsonValue::as_str)
                .ok_or_else(|| {
                    AssetError::MalformedJson(format!("accessors[{ai}] missing 'type'"))
                })?;
            let kind = AccessorKind::from_str(kind_str).ok_or_else(|| {
                AssetError::InvalidAccessor(format!(
                    "accessors[{ai}] unknown accessor type '{kind_str}'"
                ))
            })?;
            accessors.push(AccessorDef {
                buffer_view,
                byte_offset,
                component_type,
                normalized,
                count,
                kind,
            });
        }
    }

    // 4. Images
    let mut images: Vec<ImportedImage> = Vec::new();
    if let Some(imgs_val) = root.get("images") {
        let imgs_arr = imgs_val
            .as_array()
            .ok_or_else(|| AssetError::MalformedJson(String::from("'images' must be an array")))?;
        for (ii, img_obj) in imgs_arr.iter().enumerate() {
            let name = img_obj
                .get("name")
                .and_then(JsonValue::as_str)
                .unwrap_or("")
                .to_owned();
            let mut mime_type = img_obj
                .get("mimeType")
                .and_then(JsonValue::as_str)
                .map(str::to_owned);

            let bytes = if let Some(bv_val) = img_obj.get("bufferView") {
                let bv = bv_val.as_usize().ok_or_else(|| {
                    AssetError::MalformedJson(format!("images[{ii}].bufferView invalid"))
                })?;
                buffer_view_slice(&buffers, &views, bv)?.0.to_vec()
            } else if let Some(uri_val) = img_obj.get("uri") {
                let uri = uri_val.as_str().ok_or_else(|| {
                    AssetError::MalformedJson(format!("images[{ii}].uri must be a string"))
                })?;
                if uri.len() >= 5 && uri[..5].eq_ignore_ascii_case("data:") {
                    let (uri_mime, decoded) = decode_data_uri(uri)?;
                    if mime_type.is_none() {
                        mime_type = uri_mime;
                    }
                    decoded
                } else {
                    if mime_type.is_none() {
                        mime_type = infer_mime_from_uri(uri);
                    }
                    resolver(uri)?
                }
            } else {
                Vec::new()
            };

            let texture = decode_image_bytes(&bytes, mime_type.as_deref(), options);
            images.push(ImportedImage {
                name,
                mime_type,
                bytes,
                texture,
            });
        }
    }

    // 5. Samplers & Textures
    let mut samplers: Vec<(TextureWrap, TextureFilter)> = Vec::new();
    if let Some(samps_val) = root.get("samplers") {
        let samps_arr = samps_val.as_array().ok_or_else(|| {
            AssetError::MalformedJson(String::from("'samplers' must be an array"))
        })?;
        for s_obj in samps_arr {
            let wrap = s_obj
                .get("wrapS")
                .or_else(|| s_obj.get("wrapT"))
                .and_then(JsonValue::as_u32)
                .map_or(TextureWrap::Repeat, map_gltf_wrap);
            let mag = s_obj.get("magFilter").and_then(JsonValue::as_u32);
            let min = s_obj.get("minFilter").and_then(JsonValue::as_u32);
            samplers.push((wrap, map_gltf_filter(mag, min)));
        }
    }

    let mut textures: Vec<ImportedTexture> = Vec::new();
    if let Some(texs_val) = root.get("textures") {
        let texs_arr = texs_val.as_array().ok_or_else(|| {
            AssetError::MalformedJson(String::from("'textures' must be an array"))
        })?;
        for t_obj in texs_arr {
            let name = t_obj
                .get("name")
                .and_then(JsonValue::as_str)
                .unwrap_or("")
                .to_owned();
            let image = t_obj.get("source").and_then(JsonValue::as_usize);
            let (wrap, filter) = t_obj
                .get("sampler")
                .and_then(JsonValue::as_usize)
                .and_then(|si| samplers.get(si).copied())
                .unwrap_or((TextureWrap::Repeat, TextureFilter::Linear));

            let texture = image
                .and_then(|ii| images.get(ii))
                .and_then(|img| img.texture.clone())
                .map(|tex| tex.with_wrap(wrap).with_filter(filter));

            if let Some(ii) = image
                && let Some(img_slot) = images.get_mut(ii)
                && let Some(existing) = img_slot.texture.take()
            {
                img_slot.texture = Some(existing.with_wrap(wrap).with_filter(filter));
            }

            textures.push(ImportedTexture {
                name,
                image,
                wrap,
                filter,
                texture,
            });
        }
    }

    // 6. Materials
    let mut materials: Vec<ImportedMaterial> = Vec::new();
    if let Some(mats_val) = root.get("materials") {
        let mats_arr = mats_val.as_array().ok_or_else(|| {
            AssetError::MalformedJson(String::from("'materials' must be an array"))
        })?;
        for (mi, m_obj) in mats_arr.iter().enumerate() {
            let mut mat =
                ImportedMaterial::new(m_obj.get("name").and_then(JsonValue::as_str).unwrap_or(""));
            if let Some(pbr) = m_obj.get("pbrMetallicRoughness") {
                if let Some(bcf) = pbr.get("baseColorFactor") {
                    mat.base_color_factor =
                        json_f32_array::<4>(bcf, &format!("materials[{mi}].baseColorFactor"))?;
                }
                if let Some(mf) = pbr.get("metallicFactor").and_then(JsonValue::as_f32) {
                    mat.metallic_factor = mf;
                }
                if let Some(rf) = pbr.get("roughnessFactor").and_then(JsonValue::as_f32) {
                    mat.roughness_factor = rf;
                }
                if let Some(bct) = pbr.get("baseColorTexture") {
                    mat.base_color_texture = bct.get("index").and_then(JsonValue::as_usize);
                }
                if let Some(mrt) = pbr.get("metallicRoughnessTexture") {
                    mat.metallic_roughness_texture = mrt.get("index").and_then(JsonValue::as_usize);
                }
            }
            if let Some(nt) = m_obj.get("normalTexture") {
                mat.normal_texture = nt.get("index").and_then(JsonValue::as_usize);
                if let Some(scale) = nt.get("scale").and_then(JsonValue::as_f32) {
                    mat.normal_scale = scale;
                }
            }
            if let Some(ot) = m_obj.get("occlusionTexture") {
                mat.occlusion_texture = ot.get("index").and_then(JsonValue::as_usize);
                if let Some(strength) = ot.get("strength").and_then(JsonValue::as_f32) {
                    mat.occlusion_strength = strength.clamp(0.0, 1.0);
                }
            }
            if let Some(ef) = m_obj.get("emissiveFactor") {
                mat.emissive_factor =
                    json_f32_array::<3>(ef, &format!("materials[{mi}].emissiveFactor"))?;
            }
            if let Some(et) = m_obj.get("emissiveTexture") {
                mat.emissive_texture = et.get("index").and_then(JsonValue::as_usize);
            }
            if let Some(mode_str) = m_obj.get("alphaMode").and_then(JsonValue::as_str) {
                mat.alpha_mode = match mode_str {
                    "OPAQUE" => ImportedAlphaMode::Opaque,
                    "MASK" => ImportedAlphaMode::Mask,
                    "BLEND" => ImportedAlphaMode::Blend,
                    other => {
                        return Err(AssetError::MalformedJson(format!(
                            "materials[{mi}] unknown alphaMode '{other}'"
                        )));
                    }
                };
            }
            if let Some(cutoff) = m_obj.get("alphaCutoff").and_then(JsonValue::as_f32) {
                mat.alpha_cutoff = cutoff;
            }
            if let Some(ds) = m_obj.get("doubleSided").and_then(JsonValue::as_bool) {
                mat.double_sided = ds;
            }
            if let Some(exts) = m_obj.get("extensions") {
                if let Some(cc) = exts.get("KHR_materials_clearcoat") {
                    mat.clearcoat_factor = cc
                        .get("clearcoatFactor")
                        .and_then(JsonValue::as_f32)
                        .unwrap_or(0.0)
                        .clamp(0.0, 1.0);
                    mat.clearcoat_roughness_factor = cc
                        .get("clearcoatRoughnessFactor")
                        .and_then(JsonValue::as_f32)
                        .unwrap_or(0.0)
                        .clamp(0.0, 1.0);
                }
                if let Some(tr) = exts.get("KHR_materials_transmission") {
                    mat.transmission_factor = tr
                        .get("transmissionFactor")
                        .and_then(JsonValue::as_f32)
                        .unwrap_or(0.0)
                        .clamp(0.0, 1.0);
                }
                if let Some(ior_ext) = exts.get("KHR_materials_ior") {
                    let parsed_ior = ior_ext
                        .get("ior")
                        .and_then(JsonValue::as_f32)
                        .unwrap_or(1.5);
                    mat.ior = parsed_ior.clamp(1.0, 2.5);
                }
                if let Some(vol) = exts.get("KHR_materials_volume") {
                    mat.thickness_factor = vol
                        .get("thicknessFactor")
                        .and_then(JsonValue::as_f32)
                        .unwrap_or(0.0)
                        .max(0.0);
                }
                if let Some(sh) = exts.get("KHR_materials_sheen") {
                    let explicit_factor = sh.get("sheenFactor").and_then(JsonValue::as_f32);
                    if let Some(scf_val) = sh.get("sheenColorFactor") {
                        let scf = json_f32_array::<3>(
                            scf_val,
                            &format!(
                                "materials[{mi}].extensions.KHR_materials_sheen.sheenColorFactor"
                            ),
                        )?;
                        let max_c = scf[0].max(scf[1]).max(scf[2]).max(0.0);
                        mat.sheen_color_factor = scf;
                        mat.sheen_factor = explicit_factor
                            .unwrap_or(if max_c > 1e-6 { 1.0 } else { 0.0 })
                            .clamp(0.0, 1.0);
                    } else {
                        mat.sheen_color_factor = [0.0, 0.0, 0.0];
                        if let Some(sf) = explicit_factor {
                            mat.sheen_factor = sf.clamp(0.0, 1.0);
                            if mat.sheen_factor > 1e-6 {
                                mat.sheen_color_factor = [1.0, 1.0, 1.0];
                            }
                        } else {
                            mat.sheen_factor = 0.0;
                        }
                    }
                    mat.sheen_roughness_factor = sh
                        .get("sheenRoughnessFactor")
                        .and_then(JsonValue::as_f32)
                        .unwrap_or(0.0)
                        .clamp(0.0, 1.0);
                }
            }
            materials.push(mat);
        }
    }

    // Mark textures referenced solely as linear data maps (normal / metallicRoughness / occlusion) with `srgb = false`.
    let mut used_srgb = vec![false; textures.len()];
    let mut used_linear = vec![false; textures.len()];
    for m in &materials {
        for idx in [m.base_color_texture, m.emissive_texture]
            .into_iter()
            .flatten()
        {
            if let Some(slot) = used_srgb.get_mut(idx) {
                *slot = true;
            }
        }
        for idx in [
            m.normal_texture,
            m.metallic_roughness_texture,
            m.occlusion_texture,
        ]
        .into_iter()
        .flatten()
        {
            if let Some(slot) = used_linear.get_mut(idx) {
                *slot = true;
            }
        }
    }
    for (ti, tex_entry) in textures.iter_mut().enumerate() {
        if used_linear[ti]
            && !used_srgb[ti]
            && let Some(t) = tex_entry.texture.take()
        {
            tex_entry.texture = Some(t.with_srgb(false));
        }
    }

    // 7. Meshes & Primitives
    let mut meshes: Vec<ImportedMesh> = Vec::new();
    if let Some(meshes_val) = root.get("meshes") {
        let meshes_arr = meshes_val
            .as_array()
            .ok_or_else(|| AssetError::MalformedJson(String::from("'meshes' must be an array")))?;
        for (mi, mesh_obj) in meshes_arr.iter().enumerate() {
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

            let mut primitives = Vec::new();
            let prims_arr = mesh_obj
                .get("primitives")
                .and_then(JsonValue::as_array)
                .ok_or_else(|| {
                    AssetError::MalformedJson(format!("meshes[{mi}] missing 'primitives' array"))
                })?;

            for (pi, p_obj) in prims_arr.iter().enumerate() {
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
                        AssetError::InvalidAccessor(format!(
                            "meshes[{mi}].primitives[{pi}] missing POSITION"
                        ))
                    })?;
                let positions = read_accessor_vec3(&buffers, &views, &accessors, pos_acc)?;
                let v_count = positions.len();

                let raw_indices = match p_obj.get("indices") {
                    Some(idx_val) => {
                        let idx_acc = idx_val.as_usize().ok_or_else(|| {
                            AssetError::InvalidAccessor(format!(
                                "meshes[{mi}].primitives[{pi}].indices invalid"
                            ))
                        })?;
                        read_accessor_indices(&buffers, &views, &accessors, idx_acc)?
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
                let tri_indices = topology_to_triangle_list(mode, raw_indices)?;

                let uvs = match attrs.get("TEXCOORD_0").and_then(JsonValue::as_usize) {
                    Some(uv_acc) => {
                        let decoded = read_accessor_vec2(&buffers, &views, &accessors, uv_acc)?;
                        if decoded.len() != v_count {
                            return Err(AssetError::InvalidAccessor(format!(
                                "TEXCOORD_0 count {} != POSITION count {v_count}",
                                decoded.len()
                            )));
                        }
                        decoded
                    }
                    None => vec![[0.0, 0.0]; v_count],
                };

                let normals = match attrs.get("NORMAL").and_then(JsonValue::as_usize) {
                    Some(norm_acc) => {
                        let decoded = read_accessor_vec3(&buffers, &views, &accessors, norm_acc)?;
                        if decoded.len() != v_count {
                            return Err(AssetError::InvalidAccessor(format!(
                                "NORMAL count {} != POSITION count {v_count}",
                                decoded.len()
                            )));
                        }
                        decoded
                            .into_iter()
                            .map(|n| Vec3::from_array(n).normalize_or(Vec3::Y).to_array())
                            .collect()
                    }
                    None => compute_smooth_normals(&positions, &tri_indices),
                };

                let skin_joints = match attrs.get("JOINTS_0").and_then(JsonValue::as_usize) {
                    Some(j_acc) => {
                        let decoded = read_accessor_joints(&buffers, &views, &accessors, j_acc)?;
                        if decoded.len() != v_count {
                            return Err(AssetError::InvalidAccessor(format!(
                                "JOINTS_0 count {} != POSITION count {v_count}",
                                decoded.len()
                            )));
                        }
                        decoded
                    }
                    None => Vec::new(),
                };

                let skin_weights = match attrs.get("WEIGHTS_0").and_then(JsonValue::as_usize) {
                    Some(w_acc) => {
                        let decoded = read_accessor_vec4(&buffers, &views, &accessors, w_acc)?;
                        if decoded.len() != v_count {
                            return Err(AssetError::InvalidAccessor(format!(
                                "WEIGHTS_0 count {} != POSITION count {v_count}",
                                decoded.len()
                            )));
                        }
                        decoded.into_iter().map(normalize_skin_weights).collect()
                    }
                    None => Vec::new(),
                };

                let mut morph_targets = Vec::new();
                if let Some(targets_arr) = p_obj.get("targets").and_then(JsonValue::as_array) {
                    for (ti, t_obj) in targets_arr.iter().enumerate() {
                        let position_deltas =
                            match t_obj.get("POSITION").and_then(JsonValue::as_usize) {
                                Some(acc) => {
                                    let d = read_accessor_vec3(&buffers, &views, &accessors, acc)?;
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
                        let normal_deltas = match t_obj.get("NORMAL").and_then(JsonValue::as_usize)
                        {
                            Some(acc) => {
                                let d = read_accessor_vec3(&buffers, &views, &accessors, acc)?;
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
                }

                let mut vertices = Vec::with_capacity(v_count);
                for i in 0..v_count {
                    vertices.push(Vertex::new(positions[i], normals[i], uvs[i]));
                }
                let material = p_obj.get("material").and_then(JsonValue::as_usize);
                let split_chunks = split_imported_primitive(
                    vertices,
                    tri_indices,
                    material,
                    skin_joints,
                    skin_weights,
                    morph_targets,
                );
                primitives.extend(split_chunks);
            }

            meshes.push(ImportedMesh {
                name,
                primitives,
                weights,
            });
        }
    }

    // 8. Nodes
    let mut nodes: Vec<ImportedNode> = Vec::new();
    if let Some(nodes_val) = root.get("nodes") {
        let nodes_arr = nodes_val
            .as_array()
            .ok_or_else(|| AssetError::MalformedJson(String::from("'nodes' must be an array")))?;
        let node_count = nodes_arr.len();
        for (ni, n_obj) in nodes_arr.iter().enumerate() {
            let name = n_obj
                .get("name")
                .and_then(JsonValue::as_str)
                .unwrap_or("")
                .to_owned();

            let transform = if let Some(mat_val) = n_obj.get("matrix") {
                let cols = json_f32_array::<16>(mat_val, &format!("nodes[{ni}].matrix"))?;
                let mat = Mat4::from_cols_array(&cols);
                if mat.determinant().abs() > 1e-12 {
                    let (scale, rot, pos) = mat.to_scale_rotation_translation();
                    Transform {
                        position: pos,
                        rotation: rot.normalize(),
                        scale,
                        visible: true,
                    }
                } else {
                    Transform::from_translation(mat.w_axis.truncate()).with_scale(Vec3::ZERO)
                }
            } else {
                let position = match n_obj.get("translation") {
                    Some(t) => Vec3::from_array(json_f32_array::<3>(
                        t,
                        &format!("nodes[{ni}].translation"),
                    )?),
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
                    Some(s) => {
                        Vec3::from_array(json_f32_array::<3>(s, &format!("nodes[{ni}].scale"))?)
                    }
                    None => Vec3::ONE,
                };
                Transform {
                    position,
                    rotation,
                    scale,
                    visible: true,
                }
            };

            let mut children = Vec::new();
            if let Some(ch_val) = n_obj.get("children") {
                let ch_arr = ch_val.as_array().ok_or_else(|| {
                    AssetError::MalformedJson(format!("nodes[{ni}].children must be an array"))
                })?;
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
    }

    // 9. Scenes & default_scene
    let mut scenes: Vec<ImportedScene> = Vec::new();
    if let Some(scenes_val) = root.get("scenes") {
        let scenes_arr = scenes_val
            .as_array()
            .ok_or_else(|| AssetError::MalformedJson(String::from("'scenes' must be an array")))?;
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
                for n_val in ns_arr {
                    let idx = n_val.as_usize().ok_or_else(|| {
                        AssetError::MalformedJson(format!("scenes[{si}].nodes invalid index"))
                    })?;
                    if idx >= nodes.len() {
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

    // 10. Skins
    let mut skins: Vec<ImportedSkin> = Vec::new();
    if let Some(skins_val) = root.get("skins") {
        let skins_arr = skins_val
            .as_array()
            .ok_or_else(|| AssetError::MalformedJson(String::from("'skins' must be an array")))?;
        for (si, sk_obj) in skins_arr.iter().enumerate() {
            let name = sk_obj
                .get("name")
                .and_then(JsonValue::as_str)
                .unwrap_or("")
                .to_owned();
            let skeleton = sk_obj.get("skeleton").and_then(JsonValue::as_usize);
            let joints_arr = sk_obj
                .get("joints")
                .and_then(JsonValue::as_array)
                .ok_or_else(|| {
                    AssetError::MalformedJson(format!("skins[{si}] missing 'joints' array"))
                })?;
            let mut joints = Vec::with_capacity(joints_arr.len());
            for j_val in joints_arr {
                let j_idx = j_val.as_usize().ok_or_else(|| {
                    AssetError::MalformedJson(format!("skins[{si}].joints invalid index"))
                })?;
                if j_idx >= nodes.len() {
                    return Err(AssetError::MalformedJson(format!(
                        "skins[{si}] joint {j_idx} out of bounds"
                    )));
                }
                joints.push(j_idx);
            }
            let mut inverse_bind_matrices = match sk_obj
                .get("inverseBindMatrices")
                .and_then(JsonValue::as_usize)
            {
                Some(ibm_acc) => read_accessor_mat4(&buffers, &views, &accessors, ibm_acc)?,
                None => Vec::new(),
            };
            inverse_bind_matrices.resize(joints.len(), Mat4::IDENTITY);
            skins.push(ImportedSkin {
                name,
                skeleton,
                joints,
                inverse_bind_matrices,
            });
        }
    }

    // 11. Animations
    let mut animations: Vec<ImportedAnimation> = Vec::new();
    if let Some(anims_val) = root.get("animations") {
        let anims_arr = anims_val.as_array().ok_or_else(|| {
            AssetError::MalformedJson(String::from("'animations' must be an array"))
        })?;
        for (ai, anim_obj) in anims_arr.iter().enumerate() {
            let name = anim_obj
                .get("name")
                .and_then(JsonValue::as_str)
                .unwrap_or("")
                .to_owned();
            let samplers_arr = anim_obj
                .get("samplers")
                .and_then(JsonValue::as_array)
                .ok_or_else(|| {
                    AssetError::MalformedJson(format!("animations[{ai}] missing 'samplers'"))
                })?;
            let channels_arr = anim_obj
                .get("channels")
                .and_then(JsonValue::as_array)
                .ok_or_else(|| {
                    AssetError::MalformedJson(format!("animations[{ai}] missing 'channels'"))
                })?;

            struct AnimSamplerDef {
                input: usize,
                output: usize,
                interpolation: ImportedInterpolation,
            }
            let mut anim_samplers = Vec::with_capacity(samplers_arr.len());
            for (smi, sm_obj) in samplers_arr.iter().enumerate() {
                let input = sm_obj
                    .get("input")
                    .and_then(JsonValue::as_usize)
                    .ok_or_else(|| {
                        AssetError::MalformedJson(format!(
                            "animations[{ai}].samplers[{smi}] missing 'input'"
                        ))
                    })?;
                let output = sm_obj
                    .get("output")
                    .and_then(JsonValue::as_usize)
                    .ok_or_else(|| {
                        AssetError::MalformedJson(format!(
                            "animations[{ai}].samplers[{smi}] missing 'output'"
                        ))
                    })?;
                let interpolation = match sm_obj
                    .get("interpolation")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("LINEAR")
                {
                    "STEP" => ImportedInterpolation::Step,
                    "LINEAR" => ImportedInterpolation::Linear,
                    "CUBICSPLINE" => ImportedInterpolation::CubicSpline,
                    other => {
                        return Err(AssetError::MalformedJson(format!(
                            "animations[{ai}].samplers[{smi}] unknown interpolation '{other}'"
                        )));
                    }
                };
                anim_samplers.push(AnimSamplerDef {
                    input,
                    output,
                    interpolation,
                });
            }

            let mut channels = Vec::new();
            for (chi, ch_obj) in channels_arr.iter().enumerate() {
                let sampler_idx = ch_obj
                    .get("sampler")
                    .and_then(JsonValue::as_usize)
                    .ok_or_else(|| {
                        AssetError::MalformedJson(format!(
                            "animations[{ai}].channels[{chi}] missing 'sampler'"
                        ))
                    })?;
                let sampler = anim_samplers.get(sampler_idx).ok_or_else(|| {
                    AssetError::MalformedJson(format!(
                        "animations[{ai}].channels[{chi}] sampler {sampler_idx} out of bounds"
                    ))
                })?;
                let target_obj = ch_obj.get("target").ok_or_else(|| {
                    AssetError::MalformedJson(format!(
                        "animations[{ai}].channels[{chi}] missing 'target'"
                    ))
                })?;
                let Some(target_node) = target_obj.get("node").and_then(JsonValue::as_usize) else {
                    // Per glTF 2.0 spec, channels without `target.node` are ignored.
                    continue;
                };
                if target_node >= nodes.len() {
                    return Err(AssetError::MalformedJson(format!(
                        "animations[{ai}].channels[{chi}] target node {target_node} out of bounds"
                    )));
                }
                let path_str = target_obj
                    .get("path")
                    .and_then(JsonValue::as_str)
                    .ok_or_else(|| {
                        AssetError::MalformedJson(format!(
                            "animations[{ai}].channels[{chi}] missing 'target.path'"
                        ))
                    })?;
                let property = match path_str {
                    "translation" => ImportedChannelProperty::Translation,
                    "rotation" => ImportedChannelProperty::Rotation,
                    "scale" => ImportedChannelProperty::Scale,
                    "weights" => ImportedChannelProperty::MorphWeights,
                    _ => continue,
                };

                let (_, times) = read_accessor_floats(
                    &buffers,
                    &views,
                    &accessors,
                    sampler.input,
                    Some(AccessorKind::Scalar),
                )?;
                let expected_out = match property {
                    ImportedChannelProperty::Translation | ImportedChannelProperty::Scale => {
                        Some(AccessorKind::Vec3)
                    }
                    ImportedChannelProperty::Rotation => Some(AccessorKind::Vec4),
                    ImportedChannelProperty::MorphWeights => Some(AccessorKind::Scalar),
                };
                let (_, values) = read_accessor_floats(
                    &buffers,
                    &views,
                    &accessors,
                    sampler.output,
                    expected_out,
                )?;
                channels.push(ImportedAnimationChannel {
                    target_node,
                    property,
                    interpolation: sampler.interpolation,
                    times,
                    values,
                });
            }
            animations.push(ImportedAnimation { name, channels });
        }
    }

    Ok(GltfAsset {
        images,
        textures,
        materials,
        meshes,
        nodes,
        scenes,
        default_scene,
        skins,
        animations,
    })
}

fn parse_json_f32_vec(val: &JsonValue, label: &str) -> Result<Vec<f32>, AssetError> {
    let arr = val
        .as_array()
        .ok_or_else(|| AssetError::MalformedJson(format!("{label} must be an array")))?;
    let mut out = Vec::with_capacity(arr.len());
    for (i, item) in arr.iter().enumerate() {
        out.push(item.as_f32().ok_or_else(|| {
            AssetError::MalformedJson(format!("{label}[{i}] must be a finite number"))
        })?);
    }
    Ok(out)
}

/// Parses a self-contained `.gltf` JSON document (using inline `data:` base64 URIs).
pub fn parse_gltf(json: &str) -> Result<GltfAsset, AssetError> {
    parse_gltf_with_options(json, GltfLoadOptions::default(), |uri| {
        Err(AssetError::Io(format!(
            "external URI '{uri}' requires parse_gltf_with_resolver or load_gltf_from_path"
        )))
    })
}

/// Parses a `.gltf` JSON document, resolving external `.bin` or image URIs through `resolver`.
pub fn parse_gltf_with_resolver(
    json: &str,
    resolver: impl FnMut(&str) -> Result<Vec<u8>, AssetError>,
) -> Result<GltfAsset, AssetError> {
    parse_gltf_with_options(json, GltfLoadOptions::default(), resolver)
}

/// Parses a `.gltf` JSON document with custom [`GltfLoadOptions`] and an external URI `resolver`.
pub fn parse_gltf_with_options(
    json: &str,
    options: GltfLoadOptions,
    resolver: impl FnMut(&str) -> Result<Vec<u8>, AssetError>,
) -> Result<GltfAsset, AssetError> {
    let root = parse_json(json)?;
    decode_gltf_root(&root, None, options, resolver)
}

/// Parses a binary `.glb` v2 byte buffer into a [`GltfAsset`].
pub fn parse_glb(bytes: &[u8]) -> Result<GltfAsset, AssetError> {
    parse_glb_with_options(bytes, GltfLoadOptions::default())
}

/// Parses a binary `.glb` v2 byte buffer with custom [`GltfLoadOptions`].
pub fn parse_glb_with_options(
    bytes: &[u8],
    options: GltfLoadOptions,
) -> Result<GltfAsset, AssetError> {
    if bytes.len() < 12 {
        return Err(AssetError::InvalidMagic);
    }
    let magic = read_u32_le(bytes, 0).ok_or(AssetError::InvalidMagic)?;
    if magic != GLB_MAGIC {
        return Err(AssetError::InvalidMagic);
    }
    let version = read_u32_le(bytes, 4).ok_or(AssetError::InvalidMagic)?;
    if version != GLB_VERSION_2 {
        return Err(AssetError::UnsupportedVersion(version));
    }
    let total_len = read_u32_le(bytes, 8).ok_or(AssetError::InvalidMagic)? as usize;
    if total_len < 20 || total_len > bytes.len() {
        return Err(AssetError::MalformedJson(format!(
            "GLB header length {total_len} invalid for {} input bytes",
            bytes.len()
        )));
    }
    let container = &bytes[..total_len];

    let mut offset = 12usize;
    let first_chunk_len = read_u32_le(container, offset)
        .ok_or_else(|| AssetError::MalformedJson(String::from("missing GLB JSON chunk header")))?
        as usize;
    let first_chunk_type = read_u32_le(container, offset + 4)
        .ok_or_else(|| AssetError::MalformedJson(String::from("missing GLB JSON chunk type")))?;
    if first_chunk_type != GLB_CHUNK_JSON {
        return Err(AssetError::MalformedJson(String::from(
            "first GLB chunk must be JSON (0x4E4F534A)",
        )));
    }
    offset += 8;
    let json_end = offset
        .checked_add(first_chunk_len)
        .ok_or_else(|| AssetError::MalformedJson(String::from("GLB JSON chunk length overflow")))?;
    let json_bytes = container.get(offset..json_end).ok_or_else(|| {
        AssetError::MalformedJson(String::from("truncated GLB JSON chunk payload"))
    })?;
    let json_str = std::str::from_utf8(json_bytes).map_err(|e| {
        AssetError::MalformedJson(format!("GLB JSON chunk is not valid UTF-8: {e}"))
    })?;
    offset = json_end;

    let mut bin_chunk: Option<&[u8]> = None;
    while offset < container.len() {
        if offset + 8 > container.len() {
            return Err(AssetError::MalformedJson(String::from(
                "truncated GLB chunk header",
            )));
        }
        let chunk_len = read_u32_le(container, offset).unwrap_or(0) as usize;
        let chunk_type = read_u32_le(container, offset + 4).unwrap_or(0);
        offset += 8;
        let chunk_end = offset
            .checked_add(chunk_len)
            .ok_or_else(|| AssetError::MalformedJson(String::from("GLB chunk length overflow")))?;
        let payload = container.get(offset..chunk_end).ok_or_else(|| {
            AssetError::MalformedJson(String::from("truncated GLB chunk payload"))
        })?;
        if chunk_type == GLB_CHUNK_BIN && bin_chunk.is_none() {
            bin_chunk = Some(payload);
        }
        offset = chunk_end;
    }

    let root = parse_json(json_str)?;
    decode_gltf_root(&root, bin_chunk, options, |uri| {
        Err(AssetError::Io(format!(
            "external URI '{uri}' unsupported in standalone parse_glb"
        )))
    })
}

/// Loads a `.gltf` (or `.glb`) file from `path`, resolving relative `.bin` and image files from
/// `path`'s parent directory.
pub fn load_gltf_from_path(path: impl AsRef<Path>) -> Result<GltfAsset, AssetError> {
    load_gltf_from_path_with_options(path, GltfLoadOptions::default())
}

/// Loads a `.gltf` (or `.glb`) file from `path` with custom [`GltfLoadOptions`].
pub fn load_gltf_from_path_with_options(
    path: impl AsRef<Path>,
    options: GltfLoadOptions,
) -> Result<GltfAsset, AssetError> {
    let path = path.as_ref();
    let bytes = fs::read(path).map_err(|e| AssetError::Io(format!("{}: {e}", path.display())))?;
    if bytes.len() >= 4 && read_u32_le(&bytes, 0) == Some(GLB_MAGIC) {
        return parse_glb_with_options(&bytes, options);
    }
    let json_str = std::str::from_utf8(&bytes).map_err(|e| {
        AssetError::MalformedJson(format!("{}: invalid UTF-8: {e}", path.display()))
    })?;
    let base_dir = path.parent().unwrap_or_else(|| Path::new("."));
    parse_gltf_with_options(json_str, options, |rel_uri| {
        let resolved = base_dir.join(rel_uri);
        fs::read(&resolved).map_err(|e| AssetError::Io(format!("{}: {e}", resolved.display())))
    })
}

/// Loads a binary `.glb` v2 file from `path`.
pub fn load_glb_from_path(path: impl AsRef<Path>) -> Result<GltfAsset, AssetError> {
    load_glb_from_path_with_options(path, GltfLoadOptions::default())
}

/// Loads a binary `.glb` v2 file from `path` with custom [`GltfLoadOptions`].
pub fn load_glb_from_path_with_options(
    path: impl AsRef<Path>,
    options: GltfLoadOptions,
) -> Result<GltfAsset, AssetError> {
    let path = path.as_ref();
    let bytes = fs::read(path).map_err(|e| AssetError::Io(format!("{}: {e}", path.display())))?;
    parse_glb_with_options(&bytes, options)
}

// ============================================================================
// 7. In-Memory Binary glTF 2.0 Container Builder (`GlbBuilder`)
// ============================================================================

#[derive(Clone, Debug)]
struct GlbNodeEntry {
    node: ImportedNode,
    raw_matrix: Option<Mat4>,
}

#[derive(Clone, Debug)]
struct GlbTextureEntry {
    name: String,
    mime_type: String,
    bytes: Vec<u8>,
    wrap: TextureWrap,
    filter: TextureFilter,
}

/// Ergonomic in-memory glTF 2.0 / `.glb` container synthesizer for meshes, PBR materials,
/// [`Texture2D`] maps, hierarchy nodes (TRS or column-major `matrix`), skins, morph targets, and
/// keyframe animations.
#[derive(Clone, Debug, Default)]
pub struct GlbBuilder {
    textures: Vec<GlbTextureEntry>,
    materials: Vec<ImportedMaterial>,
    meshes: Vec<ImportedMesh>,
    nodes: Vec<GlbNodeEntry>,
    root_nodes: Option<Vec<usize>>,
    skins: Vec<ImportedSkin>,
    animations: Vec<ImportedAnimation>,
}

impl GlbBuilder {
    /// Creates an empty `.glb` asset builder.
    pub fn new() -> Self {
        Self::default()
    }

    /// Encodes a CPU [`Texture2D`] (preserving pixel data, [`TextureWrap`], and [`TextureFilter`])
    /// into the binary buffer and returns its glTF texture index.
    pub fn add_texture(&mut self, texture: &Texture2D) -> usize {
        self.add_raw_texture(
            "",
            "image/x-rgba8",
            encode_raw_rgba8_image(texture),
            texture.wrap(),
            texture.filter(),
        )
    }

    /// Adds a raw encoded texture image with `mime_type`, `wrap`, and `filter`, returning its glTF texture index.
    pub fn add_raw_texture(
        &mut self,
        name: impl Into<String>,
        mime_type: impl Into<String>,
        bytes: Vec<u8>,
        wrap: TextureWrap,
        filter: TextureFilter,
    ) -> usize {
        let idx = self.textures.len();
        self.textures.push(GlbTextureEntry {
            name: name.into(),
            mime_type: mime_type.into(),
            bytes,
            wrap,
            filter,
        });
        idx
    }

    /// Appends a PBR [`ImportedMaterial`] and returns its material index.
    pub fn add_material(&mut self, material: ImportedMaterial) -> usize {
        let idx = self.materials.len();
        self.materials.push(material);
        idx
    }

    /// Converts a Relic [`StandardMaterial`] into an [`ImportedMaterial`] and returns its material index.
    pub fn add_standard_material(
        &mut self,
        name: impl Into<String>,
        mat: &StandardMaterial,
    ) -> usize {
        let alpha_mode = if mat.blend_mode == BlendMode::Alpha
            || (mat.opacity < 0.999 && !mat.is_alpha_masked())
        {
            ImportedAlphaMode::Blend
        } else if mat.is_alpha_masked() {
            ImportedAlphaMode::Mask
        } else {
            ImportedAlphaMode::Opaque
        };
        let mut imported = ImportedMaterial::new(name)
            .with_base_color([mat.color[0], mat.color[1], mat.color[2], mat.opacity])
            .with_metallic_roughness(mat.metallic, mat.roughness)
            .with_emissive(
                [
                    mat.color[0] * mat.emissive,
                    mat.color[1] * mat.emissive,
                    mat.color[2] * mat.emissive,
                ],
                None,
            )
            .with_alpha_mode(alpha_mode)
            .with_double_sided(mat.double_sided)
            .with_clearcoat(mat.clearcoat, mat.clearcoat_roughness)
            .with_transmission(mat.transmission)
            .with_ior(mat.ior)
            .with_thickness(mat.thickness)
            .with_sheen(mat.sheen, mat.sheen_color, mat.sheen_roughness);
        imported.occlusion_strength = mat.ao_intensity;
        if alpha_mode == ImportedAlphaMode::Mask {
            imported = imported.with_alpha_cutoff(mat.alpha_cutoff);
        }
        self.add_material(imported)
    }

    /// Appends a single-primitive static [`MeshData`] and returns its glTF mesh index.
    pub fn add_mesh(
        &mut self,
        name: impl Into<String>,
        mesh: MeshData,
        material: Option<usize>,
    ) -> usize {
        self.add_imported_mesh(ImportedMesh {
            name: name.into(),
            primitives: vec![ImportedPrimitive {
                mesh,
                material,
                skin_joints: Vec::new(),
                skin_weights: Vec::new(),
                morph_targets: Vec::new(),
            }],
            weights: Vec::new(),
        })
    }

    /// Appends a single-primitive mesh with optional skinning (`JOINTS_0`/`WEIGHTS_0`) and morph targets,
    /// returning its glTF mesh index.
    pub fn add_skinned_mesh(
        &mut self,
        name: impl Into<String>,
        mesh: MeshData,
        material: Option<usize>,
        skin_joints: Vec<[u16; 4]>,
        skin_weights: Vec<[f32; 4]>,
        morph_targets: Vec<ImportedMorphTarget>,
        morph_weights: Vec<f32>,
    ) -> usize {
        self.add_imported_mesh(ImportedMesh {
            name: name.into(),
            primitives: vec![ImportedPrimitive {
                mesh,
                material,
                skin_joints,
                skin_weights,
                morph_targets,
            }],
            weights: morph_weights,
        })
    }

    /// Appends an [`ImportedMesh`] (supporting multiple primitives, skinning, and morph targets)
    /// and returns its glTF mesh index.
    pub fn add_imported_mesh(&mut self, mesh: ImportedMesh) -> usize {
        let idx = self.meshes.len();
        self.meshes.push(mesh);
        idx
    }

    /// Appends a TRS [`ImportedNode`] and returns its glTF node index.
    pub fn add_node(&mut self, node: ImportedNode) -> usize {
        let idx = self.nodes.len();
        self.nodes.push(GlbNodeEntry {
            node,
            raw_matrix: None,
        });
        idx
    }

    /// Appends a node serialized with a 16-float column-major `"matrix"` property and returns its glTF node index.
    pub fn add_matrix_node(
        &mut self,
        name: impl Into<String>,
        matrix: Mat4,
        mesh: Option<usize>,
        children: Vec<usize>,
    ) -> usize {
        let idx = self.nodes.len();
        let mut node = ImportedNode::new(name, Transform::IDENTITY).with_children(children);
        node.mesh = mesh;
        self.nodes.push(GlbNodeEntry {
            node,
            raw_matrix: Some(matrix),
        });
        idx
    }

    /// Explicitly sets the root node indices for scene `0` (defaults to all parentless nodes).
    pub fn set_root_nodes(&mut self, root_nodes: Vec<usize>) {
        self.root_nodes = Some(root_nodes);
    }

    /// Appends a skeletal [`ImportedSkin`] and returns its glTF skin index.
    pub fn add_skin(&mut self, skin: ImportedSkin) -> usize {
        let idx = self.skins.len();
        self.skins.push(skin);
        idx
    }

    /// Appends an [`ImportedAnimation`] clip and returns its glTF animation index.
    pub fn add_animation(&mut self, animation: ImportedAnimation) -> usize {
        let idx = self.animations.len();
        self.animations.push(animation);
        idx
    }

    /// Serializes the configured asset into a standalone `.gltf` JSON string embedding its binary
    /// buffer as an RFC-4648 `data:application/octet-stream;base64,...` URI.
    pub fn build_gltf_embedded(&self) -> String {
        let (json, _) = self.serialize_parts(true);
        json
    }

    /// Serializes the configured asset into a spec-compliant binary `.glb` v2 byte buffer.
    pub fn build(&self) -> Vec<u8> {
        let (mut json, mut bin) = self.serialize_parts(false);
        while !json.len().is_multiple_of(4) {
            json.push(' ');
        }
        while !bin.len().is_multiple_of(4) {
            bin.push(0);
        }

        let has_bin = !bin.is_empty();
        let total_len = 12 + 8 + json.len() + if has_bin { 8 + bin.len() } else { 0 };
        let mut out = Vec::with_capacity(total_len);
        out.extend_from_slice(&GLB_MAGIC.to_le_bytes());
        out.extend_from_slice(&GLB_VERSION_2.to_le_bytes());
        out.extend_from_slice(&(total_len as u32).to_le_bytes());

        out.extend_from_slice(&(json.len() as u32).to_le_bytes());
        out.extend_from_slice(&GLB_CHUNK_JSON.to_le_bytes());
        out.extend_from_slice(json.as_bytes());

        if has_bin {
            out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
            out.extend_from_slice(&GLB_CHUNK_BIN.to_le_bytes());
            out.extend_from_slice(&bin);
        }
        out
    }

    fn serialize_parts(&self, embed_data_uri: bool) -> (String, Vec<u8>) {
        struct GlbBinWriter {
            bin: Vec<u8>,
            views_json: Vec<String>,
            accs_json: Vec<String>,
        }

        impl GlbBinWriter {
            fn new() -> Self {
                Self {
                    bin: Vec::new(),
                    views_json: Vec::new(),
                    accs_json: Vec::new(),
                }
            }

            fn push_view(&mut self, bytes: &[u8], target: Option<u32>) -> usize {
                while !self.bin.len().is_multiple_of(4) {
                    self.bin.push(0);
                }
                let offset = self.bin.len();
                self.bin.extend_from_slice(bytes);
                let idx = self.views_json.len();
                let entry = match target {
                    Some(t) => format!(
                        "{{\"buffer\":0,\"byteOffset\":{offset},\"byteLength\":{},\"target\":{t}}}",
                        bytes.len()
                    ),
                    None => format!(
                        "{{\"buffer\":0,\"byteOffset\":{offset},\"byteLength\":{}}}",
                        bytes.len()
                    ),
                };
                self.views_json.push(entry);
                idx
            }

            fn push_acc_raw(
                &mut self,
                bytes: &[u8],
                component_type: u32,
                count: usize,
                kind: &str,
                target: Option<u32>,
            ) -> usize {
                let bv = self.push_view(bytes, target);
                let idx = self.accs_json.len();
                self.accs_json.push(format!(
                    "{{\"bufferView\":{bv},\"componentType\":{component_type},\"count\":{count},\"type\":\"{kind}\"}}"
                ));
                idx
            }

            fn push_acc_f32(
                &mut self,
                floats: &[f32],
                kind: &str,
                comps: usize,
                include_bounds: bool,
                target: Option<u32>,
            ) -> usize {
                let mut raw = Vec::with_capacity(floats.len() * 4);
                for &v in floats {
                    raw.extend_from_slice(&sanitize_f32(v).to_le_bytes());
                }
                let bv = self.push_view(&raw, target);
                let count = floats.len().checked_div(comps).unwrap_or(0);
                let idx = self.accs_json.len();
                if include_bounds && count > 0 {
                    let mut lo = vec![f32::INFINITY; comps];
                    let mut hi = vec![f32::NEG_INFINITY; comps];
                    for elem in floats.chunks_exact(comps) {
                        for c in 0..comps {
                            let val = sanitize_f32(elem[c]);
                            lo[c] = lo[c].min(val);
                            hi[c] = hi[c].max(val);
                        }
                    }
                    self.accs_json.push(format!(
                        "{{\"bufferView\":{bv},\"componentType\":{COMPONENT_F32},\"count\":{count},\"type\":\"{kind}\",\"min\":{},\"max\":{}}}",
                        fmt_json_f32_slice(&lo),
                        fmt_json_f32_slice(&hi),
                    ));
                } else {
                    self.accs_json.push(format!(
                        "{{\"bufferView\":{bv},\"componentType\":{COMPONENT_F32},\"count\":{count},\"type\":\"{kind}\"}}"
                    ));
                }
                idx
            }
        }

        let mut writer = GlbBinWriter::new();

        // 1. Textures, Images & Samplers
        let mut images_json = Vec::with_capacity(self.textures.len());
        let mut samplers_json = Vec::with_capacity(self.textures.len());
        let mut textures_json = Vec::with_capacity(self.textures.len());
        for (ti, tex) in self.textures.iter().enumerate() {
            let bv = writer.push_view(&tex.bytes, None);
            images_json.push(format!(
                "{{\"name\":{},\"bufferView\":{bv},\"mimeType\":{}}}",
                json_quote(&tex.name),
                json_quote(&tex.mime_type),
            ));
            let wrap_code = match tex.wrap {
                TextureWrap::Repeat => 10497,
                TextureWrap::ClampToEdge => 33071,
                TextureWrap::MirrorRepeat => 33648,
            };
            let filter_code = match tex.filter {
                TextureFilter::Linear => 9729,
                TextureFilter::Nearest => 9728,
            };
            samplers_json.push(format!(
                "{{\"magFilter\":{filter_code},\"minFilter\":{filter_code},\"wrapS\":{wrap_code},\"wrapT\":{wrap_code}}}"
            ));
            textures_json.push(format!(
                "{{\"name\":{},\"sampler\":{ti},\"source\":{ti}}}",
                json_quote(&tex.name),
            ));
        }

        // 2. Materials
        let mut materials_json = Vec::with_capacity(self.materials.len());
        for mat in &self.materials {
            let mut pbr_fields = vec![
                format!(
                    "\"baseColorFactor\":{}",
                    fmt_json_f32_slice(&mat.base_color_factor)
                ),
                format!("\"metallicFactor\":{}", fmt_json_f32(mat.metallic_factor)),
                format!("\"roughnessFactor\":{}", fmt_json_f32(mat.roughness_factor)),
            ];
            if let Some(idx) = mat.base_color_texture {
                pbr_fields.push(format!("\"baseColorTexture\":{{\"index\":{idx}}}"));
            }
            if let Some(idx) = mat.metallic_roughness_texture {
                pbr_fields.push(format!("\"metallicRoughnessTexture\":{{\"index\":{idx}}}"));
            }

            let alpha_str = match mat.alpha_mode {
                ImportedAlphaMode::Opaque => "OPAQUE",
                ImportedAlphaMode::Mask => "MASK",
                ImportedAlphaMode::Blend => "BLEND",
            };
            let mut m_fields = vec![
                format!("\"name\":{}", json_quote(&mat.name)),
                format!("\"pbrMetallicRoughness\":{{{}}}", pbr_fields.join(",")),
                format!(
                    "\"emissiveFactor\":{}",
                    fmt_json_f32_slice(&mat.emissive_factor)
                ),
                format!("\"alphaMode\":\"{alpha_str}\""),
                format!("\"doubleSided\":{}", mat.double_sided),
            ];
            if mat.alpha_mode == ImportedAlphaMode::Mask {
                m_fields.push(format!(
                    "\"alphaCutoff\":{}",
                    fmt_json_f32(mat.alpha_cutoff)
                ));
            }
            if let Some(idx) = mat.normal_texture {
                m_fields.push(format!(
                    "\"normalTexture\":{{\"index\":{idx},\"scale\":{}}}",
                    fmt_json_f32(mat.normal_scale)
                ));
            }
            if let Some(idx) = mat.occlusion_texture {
                m_fields.push(format!(
                    "\"occlusionTexture\":{{\"index\":{idx},\"strength\":{}}}",
                    fmt_json_f32(mat.occlusion_strength)
                ));
            }
            if let Some(idx) = mat.emissive_texture {
                m_fields.push(format!("\"emissiveTexture\":{{\"index\":{idx}}}"));
            }
            let mut ext_fields = Vec::new();
            if mat.clearcoat_factor > 1e-6 {
                ext_fields.push(format!(
                    "\"KHR_materials_clearcoat\":{{\"clearcoatFactor\":{},\"clearcoatRoughnessFactor\":{}}}",
                    fmt_json_f32(mat.clearcoat_factor),
                    fmt_json_f32(mat.clearcoat_roughness_factor),
                ));
            }
            if mat.transmission_factor > 1e-6 {
                ext_fields.push(format!(
                    "\"KHR_materials_transmission\":{{\"transmissionFactor\":{}}}",
                    fmt_json_f32(mat.transmission_factor),
                ));
                ext_fields.push(format!(
                    "\"KHR_materials_volume\":{{\"thicknessFactor\":{}}}",
                    fmt_json_f32(mat.thickness_factor),
                ));
            }
            if (mat.ior - 1.5).abs() > 1e-5 {
                ext_fields.push(format!(
                    "\"KHR_materials_ior\":{{\"ior\":{}}}",
                    fmt_json_f32(mat.ior),
                ));
            }
            if mat.sheen_factor > 1e-6 {
                let scaled_sheen = [
                    mat.sheen_color_factor[0] * mat.sheen_factor,
                    mat.sheen_color_factor[1] * mat.sheen_factor,
                    mat.sheen_color_factor[2] * mat.sheen_factor,
                ];
                ext_fields.push(format!(
                    "\"KHR_materials_sheen\":{{\"sheenColorFactor\":{},\"sheenRoughnessFactor\":{}}}",
                    fmt_json_f32_slice(&scaled_sheen),
                    fmt_json_f32(mat.sheen_roughness_factor),
                ));
            }
            if !ext_fields.is_empty() {
                m_fields.push(format!("\"extensions\":{{{}}}", ext_fields.join(",")));
            }
            materials_json.push(format!("{{{}}}", m_fields.join(",")));
        }

        // 3. Meshes
        let mut meshes_json = Vec::with_capacity(self.meshes.len());
        for mesh in &self.meshes {
            let mut prims_json = Vec::with_capacity(mesh.primitives.len());
            let mut target_names: Vec<String> = Vec::new();
            for prim in &mesh.primitives {
                let mut pos_f = Vec::with_capacity(prim.mesh.vertices.len() * 3);
                let mut norm_f = Vec::with_capacity(prim.mesh.vertices.len() * 3);
                let mut uv_f = Vec::with_capacity(prim.mesh.vertices.len() * 2);
                for v in &prim.mesh.vertices {
                    pos_f.extend_from_slice(&v.pos);
                    norm_f.extend_from_slice(&v.normal);
                    uv_f.extend_from_slice(&v.uv);
                }
                let pos_acc = writer.push_acc_f32(&pos_f, "VEC3", 3, true, Some(34962));
                let norm_acc = writer.push_acc_f32(&norm_f, "VEC3", 3, false, Some(34962));
                let uv_acc = writer.push_acc_f32(&uv_f, "VEC2", 2, false, Some(34962));

                let mut attr_fields = vec![
                    format!("\"POSITION\":{pos_acc}"),
                    format!("\"NORMAL\":{norm_acc}"),
                    format!("\"TEXCOORD_0\":{uv_acc}"),
                ];

                if !prim.skin_joints.is_empty() {
                    let mut j_bytes = Vec::with_capacity(prim.skin_joints.len() * 8);
                    for j in &prim.skin_joints {
                        for &c in j {
                            j_bytes.extend_from_slice(&c.to_le_bytes());
                        }
                    }
                    let j_acc = writer.push_acc_raw(
                        &j_bytes,
                        COMPONENT_U16,
                        prim.skin_joints.len(),
                        "VEC4",
                        Some(34962),
                    );
                    attr_fields.push(format!("\"JOINTS_0\":{j_acc}"));
                }

                if !prim.skin_weights.is_empty() {
                    let mut w_f = Vec::with_capacity(prim.skin_weights.len() * 4);
                    for w in &prim.skin_weights {
                        w_f.extend_from_slice(&normalize_skin_weights(*w));
                    }
                    let w_acc = writer.push_acc_f32(&w_f, "VEC4", 4, false, Some(34962));
                    attr_fields.push(format!("\"WEIGHTS_0\":{w_acc}"));
                }

                let mut idx_bytes = Vec::with_capacity(prim.mesh.indices.len() * 2);
                for &idx in &prim.mesh.indices {
                    idx_bytes.extend_from_slice(&idx.to_le_bytes());
                }
                let idx_acc = writer.push_acc_raw(
                    &idx_bytes,
                    COMPONENT_U16,
                    prim.mesh.indices.len(),
                    "SCALAR",
                    Some(34963),
                );

                let mut p_fields = vec![
                    format!("\"attributes\":{{{}}}", attr_fields.join(",")),
                    format!("\"indices\":{idx_acc}"),
                ];
                if let Some(mat_idx) = prim.material {
                    p_fields.push(format!("\"material\":{mat_idx}"));
                }

                if !prim.morph_targets.is_empty() {
                    let mut targets_json = Vec::with_capacity(prim.morph_targets.len());
                    for (ti, mt) in prim.morph_targets.iter().enumerate() {
                        if target_names.len() <= ti {
                            target_names.push(mt.name.clone());
                        }
                        let mut mp = Vec::with_capacity(mt.position_deltas.len() * 3);
                        for d in &mt.position_deltas {
                            mp.extend_from_slice(d);
                        }
                        let mp_acc = writer.push_acc_f32(&mp, "VEC3", 3, true, Some(34962));
                        if mt.normal_deltas.is_empty() {
                            targets_json.push(format!("{{\"POSITION\":{mp_acc}}}"));
                        } else {
                            let mut mn = Vec::with_capacity(mt.normal_deltas.len() * 3);
                            for d in &mt.normal_deltas {
                                mn.extend_from_slice(d);
                            }
                            let mn_acc = writer.push_acc_f32(&mn, "VEC3", 3, false, Some(34962));
                            targets_json
                                .push(format!("{{\"POSITION\":{mp_acc},\"NORMAL\":{mn_acc}}}"));
                        }
                    }
                    p_fields.push(format!("\"targets\":[{}]", targets_json.join(",")));
                }

                prims_json.push(format!("{{{}}}", p_fields.join(",")));
            }

            let mut mesh_fields = vec![
                format!("\"name\":{}", json_quote(&mesh.name)),
                format!("\"primitives\":[{}]", prims_json.join(",")),
            ];
            if !mesh.weights.is_empty() {
                mesh_fields.push(format!("\"weights\":{}", fmt_json_f32_slice(&mesh.weights)));
            }
            if !target_names.is_empty() {
                let quoted: Vec<String> = target_names.iter().map(|s| json_quote(s)).collect();
                mesh_fields.push(format!(
                    "\"extras\":{{\"targetNames\":[{}]}}",
                    quoted.join(",")
                ));
            }
            meshes_json.push(format!("{{{}}}", mesh_fields.join(",")));
        }

        // 4. Skins
        let mut skins_json = Vec::with_capacity(self.skins.len());
        for skin in &self.skins {
            let mut ibm_f = Vec::with_capacity(skin.joints.len() * 16);
            for i in 0..skin.joints.len() {
                let m = skin
                    .inverse_bind_matrices
                    .get(i)
                    .copied()
                    .unwrap_or(Mat4::IDENTITY);
                ibm_f.extend_from_slice(&m.to_cols_array());
            }
            let ibm_acc = writer.push_acc_f32(&ibm_f, "MAT4", 16, false, None);
            let joints_str: Vec<String> = skin.joints.iter().map(usize::to_string).collect();
            let mut sk_fields = vec![
                format!("\"name\":{}", json_quote(&skin.name)),
                format!("\"inverseBindMatrices\":{ibm_acc}"),
                format!("\"joints\":[{}]", joints_str.join(",")),
            ];
            if let Some(skel) = skin.skeleton {
                sk_fields.push(format!("\"skeleton\":{skel}"));
            }
            skins_json.push(format!("{{{}}}", sk_fields.join(",")));
        }

        // 5. Animations
        let mut anims_json = Vec::with_capacity(self.animations.len());
        for anim in &self.animations {
            let mut samps = Vec::with_capacity(anim.channels.len());
            let mut chans = Vec::with_capacity(anim.channels.len());
            for (ci, ch) in anim.channels.iter().enumerate() {
                let in_acc = writer.push_acc_f32(&ch.times, "SCALAR", 1, true, None);
                let (out_kind, out_comps, path) = match ch.property {
                    ImportedChannelProperty::Translation => ("VEC3", 3, "translation"),
                    ImportedChannelProperty::Rotation => ("VEC4", 4, "rotation"),
                    ImportedChannelProperty::Scale => ("VEC3", 3, "scale"),
                    ImportedChannelProperty::MorphWeights => ("SCALAR", 1, "weights"),
                };
                let out_acc = writer.push_acc_f32(&ch.values, out_kind, out_comps, false, None);
                let interp = match ch.interpolation {
                    ImportedInterpolation::Step => "STEP",
                    ImportedInterpolation::Linear => "LINEAR",
                    ImportedInterpolation::CubicSpline => "CUBICSPLINE",
                };
                samps.push(format!(
                    "{{\"input\":{in_acc},\"interpolation\":\"{interp}\",\"output\":{out_acc}}}"
                ));
                chans.push(format!(
                    "{{\"sampler\":{ci},\"target\":{{\"node\":{},\"path\":\"{path}\"}}}}",
                    ch.target_node
                ));
            }
            anims_json.push(format!(
                "{{\"name\":{},\"samplers\":[{}],\"channels\":[{}]}}",
                json_quote(&anim.name),
                samps.join(","),
                chans.join(","),
            ));
        }

        // 6. Nodes & Scene
        let mut nodes_json = Vec::with_capacity(self.nodes.len());
        for entry in &self.nodes {
            let n = &entry.node;
            let mut fields = vec![format!("\"name\":{}", json_quote(&n.name))];
            if let Some(mat) = entry.raw_matrix {
                fields.push(format!(
                    "\"matrix\":{}",
                    fmt_json_f32_slice(&mat.to_cols_array())
                ));
            } else {
                let t = n.transform;
                fields.push(format!(
                    "\"translation\":{}",
                    fmt_json_f32_slice(&t.position.to_array())
                ));
                fields.push(format!(
                    "\"rotation\":{}",
                    fmt_json_f32_slice(&[t.rotation.x, t.rotation.y, t.rotation.z, t.rotation.w])
                ));
                fields.push(format!(
                    "\"scale\":{}",
                    fmt_json_f32_slice(&t.scale.to_array())
                ));
            }
            if let Some(m) = n.mesh {
                fields.push(format!("\"mesh\":{m}"));
            }
            if let Some(sk) = n.skin {
                fields.push(format!("\"skin\":{sk}"));
            }
            if !n.children.is_empty() {
                let ch: Vec<String> = n.children.iter().map(usize::to_string).collect();
                fields.push(format!("\"children\":[{}]", ch.join(",")));
            }
            if !n.weights.is_empty() {
                fields.push(format!("\"weights\":{}", fmt_json_f32_slice(&n.weights)));
            }
            nodes_json.push(format!("{{{}}}", fields.join(",")));
        }

        let roots: Vec<usize> = match &self.root_nodes {
            Some(explicit) => explicit.clone(),
            None => {
                let mut is_child = vec![false; self.nodes.len()];
                for entry in &self.nodes {
                    for &c in &entry.node.children {
                        if let Some(slot) = is_child.get_mut(c) {
                            *slot = true;
                        }
                    }
                }
                (0..self.nodes.len()).filter(|&i| !is_child[i]).collect()
            }
        };
        let roots_str: Vec<String> = roots.iter().map(usize::to_string).collect();

        // Assemble top-level JSON document
        let mut top = vec![String::from(
            "\"asset\":{\"version\":\"2.0\",\"generator\":\"relic-core\"}",
        )];
        if !writer.bin.is_empty() {
            if embed_data_uri {
                let b64 = encode_base64(&writer.bin);
                top.push(format!(
                    "\"buffers\":[{{\"byteLength\":{},\"uri\":\"data:application/octet-stream;base64,{b64}\"}}]",
                    writer.bin.len()
                ));
            } else {
                top.push(format!(
                    "\"buffers\":[{{\"byteLength\":{}}}]",
                    writer.bin.len()
                ));
            }
        }
        if !writer.views_json.is_empty() {
            top.push(format!("\"bufferViews\":[{}]", writer.views_json.join(",")));
        }
        if !writer.accs_json.is_empty() {
            top.push(format!("\"accessors\":[{}]", writer.accs_json.join(",")));
        }
        if !images_json.is_empty() {
            top.push(format!("\"images\":[{}]", images_json.join(",")));
            top.push(format!("\"samplers\":[{}]", samplers_json.join(",")));
            top.push(format!("\"textures\":[{}]", textures_json.join(",")));
        }
        if !materials_json.is_empty() {
            top.push(format!("\"materials\":[{}]", materials_json.join(",")));
        }
        if !meshes_json.is_empty() {
            top.push(format!("\"meshes\":[{}]", meshes_json.join(",")));
        }
        if !nodes_json.is_empty() {
            top.push(format!("\"nodes\":[{}]", nodes_json.join(",")));
            top.push(format!(
                "\"scenes\":[{{\"name\":\"default\",\"nodes\":[{}]}}]",
                roots_str.join(",")
            ));
            top.push(String::from("\"scene\":0"));
        }
        if !skins_json.is_empty() {
            top.push(format!("\"skins\":[{}]", skins_json.join(",")));
        }
        if !anims_json.is_empty() {
            top.push(format!("\"animations\":[{}]", anims_json.join(",")));
        }

        (format!("{{{}}}", top.join(",")), writer.bin)
    }
}

fn json_quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

#[inline]
fn fmt_json_f32(v: f32) -> String {
    let clean = sanitize_f32(v);
    format!("{clean}")
}

fn fmt_json_f32_slice(slice: &[f32]) -> String {
    let mut out = String::from("[");
    for (i, &v) in slice.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "{}", sanitize_f32(v));
    }
    out.push(']');
    out
}

// ============================================================================
// 8. Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use std::f32::consts::FRAC_PI_2;

    use glam::{Mat4, Quat, Vec3};

    use super::*;
    use crate::camera::Ray;
    use crate::color::srgb_to_linear;
    use crate::geometry::torus_mesh;

    #[test]
    fn obj_and_mtl_parse_quads_pentagons_negative_indices_auto_normals_and_materials() {
        let mtl_src = "\
            # PBR + Phong material test\n\
            newmtl BrushedGold\n\
            Kd 0.95 0.78 0.35\n\
            Pm 0.92\n\
            Pr 0.14\n\
            Ke 0.25 0.10 0.0\n\
            \n\
            newmtl FrostedGlass\n\
            Kd 0.60 0.85 1.00\n\
            Ks 0.20 0.20 0.20\n\
            Ns 98.0\n\
            d 0.45\n\
        ";

        // Quad on Z = 0 facing +Z (positive 1-based v/vt) + Pentagon on Y = 2 facing +Y (negative indices, omitted vn).
        let obj_src = "\
            mtllib test_studio.mtl\n\
            o QuadPanel\n\
            usemtl BrushedGold\n\
            v -1.0 -1.0 0.0\n\
            v  1.0 -1.0 0.0\n\
            v  1.0  1.0 0.0\n\
            v -1.0  1.0 0.0\n\
            vt 0.0 0.0\n\
            vt 1.0 0.0\n\
            vt 1.0 1.0\n\
            vt 0.0 1.0\n\
            f 1/1 2/2 3/3 4/4\n\
            \n\
            g CanopyPentagon\n\
            usemtl FrostedGlass\n\
            v  0.0 2.0 -1.0\n\
            v -1.0 2.0 -0.2\n\
            v -0.6 2.0  1.0\n\
            v  0.6 2.0  1.0\n\
            v  1.0 2.0 -0.2\n\
            f -5 -4 -3 -2 -1\n\
        ";

        let asset = parse_obj_with_mtl(obj_src, mtl_src).expect("parse OBJ+MTL");
        assert_eq!(asset.material_libs, vec!["test_studio.mtl"]);
        assert_eq!(asset.submeshes.len(), 2);

        let quad = &asset.submeshes[0];
        assert_eq!(quad.name, "QuadPanel");
        assert_eq!(quad.material_name.as_deref(), Some("BrushedGold"));
        assert_eq!(quad.mesh.vertices.len(), 4);
        assert_eq!(quad.mesh.triangle_count(), 2);
        for v in &quad.mesh.vertices {
            assert!((Vec3::from_array(v.normal) - Vec3::Z).length() < 1e-5);
        }

        let pent = &asset.submeshes[1];
        assert_eq!(pent.name, "CanopyPentagon");
        assert_eq!(pent.material_name.as_deref(), Some("FrostedGlass"));
        assert_eq!(pent.mesh.vertices.len(), 5);
        assert_eq!(pent.mesh.triangle_count(), 3);
        for v in &pent.mesh.vertices {
            assert!((Vec3::from_array(v.normal) - Vec3::Y).length() < 1e-5);
        }

        let gold = asset.materials.get("BrushedGold").expect("gold");
        let expected_gold_rgb = srgb_to_linear([0.95, 0.78, 0.35]);
        assert!((gold.color[0] - expected_gold_rgb[0]).abs() < 1e-5);
        assert!((gold.metallic - 0.92).abs() < 1e-5);
        assert!((gold.roughness - 0.14).abs() < 1e-5);
        assert!((gold.emissive - 0.25).abs() < 1e-5);
        assert_eq!(gold.blend_mode, BlendMode::Opaque);
        assert!(gold.depth_write);

        let glass = asset.materials.get("FrostedGlass").expect("glass");
        assert!((glass.metallic - 0.20).abs() < 1e-4);
        // Ns = 98 => sqrt(2 / (98 + 2)) = sqrt(0.02)
        let expected_rough = (2.0_f32 / 100.0).sqrt();
        assert!((glass.roughness - expected_rough).abs() < 1e-5);
        assert!((glass.opacity - 0.45).abs() < 1e-5);
        assert_eq!(glass.blend_mode, BlendMode::Alpha);
        assert!(!glass.depth_write);

        // Instantiate into Scene and raycast both imported objects.
        let mut scene = Scene::new();
        let ids = asset.instantiate_into(&mut scene);
        assert_eq!(ids.len(), 2);
        let hit_quad = scene
            .pick(&Ray::new(Vec3::new(0.0, 0.0, 4.0), Vec3::NEG_Z))
            .expect("hit quad");
        assert_eq!(hit_quad.tag, ids[0]);
        let hit_pent = scene
            .pick(&Ray::new(Vec3::new(0.0, 5.0, 0.0), Vec3::NEG_Y))
            .expect("hit pentagon");
        assert_eq!(hit_pent.tag, ids[1]);
    }

    #[test]
    fn write_obj_round_trips_mesh_geometry_losslessly() {
        let original = torus_mesh(1.25, 0.35, 16, 24);
        let exported = write_obj(&original);
        let reimported = parse_obj(&exported).expect("re-parse exported OBJ");
        assert_eq!(reimported.submeshes.len(), 1);
        let round = &reimported.submeshes[0].mesh;
        assert_eq!(round.triangle_count(), original.triangle_count());

        let orig_aabb = original.local_aabb().expect("orig aabb");
        let round_aabb = round.local_aabb().expect("round aabb");
        assert!((orig_aabb.min - round_aabb.min).length() < 1e-5);
        assert!((orig_aabb.max - round_aabb.max).length() < 1e-5);

        let ray = Ray::new(Vec3::new(1.25, 0.0, 3.0), Vec3::NEG_Z);
        let h1 = original.raycast(&ray).expect("orig hit");
        let h2 = round.raycast(&ray).expect("round hit");
        assert!((h1.distance - h2.distance).abs() < 1e-5);
        assert!((h1.normal - h2.normal).length() < 1e-4);
        assert!((h1.uv - h2.uv).length() < 1e-5);
    }

    #[test]
    fn obj_splits_submeshes_exceeding_u16_max_vertices_without_overflow() {
        // 22,000 disjoint triangles => 66,000 unique vertices (> 65,535).
        let tri_count = 22_000usize;
        let vert_count = tri_count * 3;
        let mut obj = String::with_capacity(vert_count * 28 + tri_count * 24);
        obj.push_str("o HugeTerrain\n");
        for i in 0..vert_count {
            let x = (i % 300) as f32 * 0.1;
            let y = (i / 300) as f32 * 0.1;
            let _ = writeln!(obj, "v {x} {y} 0.0");
        }
        for t in 0..tri_count {
            let a = t * 3 + 1;
            let b = a + 1;
            let c = a + 2;
            let _ = writeln!(obj, "f {a} {b} {c}");
        }

        let asset = parse_obj(&obj).expect("parse >65535 vertex OBJ");
        assert_eq!(asset.submeshes.len(), 2);
        assert!(asset.submeshes[0].mesh.vertices.len() <= MAX_SUBMESH_VERTICES);
        assert!(asset.submeshes[1].mesh.vertices.len() <= MAX_SUBMESH_VERTICES);

        let total_verts: usize = asset.submeshes.iter().map(|s| s.mesh.vertices.len()).sum();
        let total_tris: usize = asset
            .submeshes
            .iter()
            .map(|s| s.mesh.triangle_count())
            .sum();
        assert_eq!(total_verts, vert_count);
        assert_eq!(total_tris, tri_count);

        for sub in &asset.submeshes {
            let vlen = sub.mesh.vertices.len();
            for &idx in &sub.mesh.indices {
                assert!((idx as usize) < vlen);
            }
        }
    }

    fn build_featured_glb_builder() -> GlbBuilder {
        let mut builder = GlbBuilder::new();

        // Textures: sRGB albedo checkerboard (MirrorRepeat + Nearest) and linear wave normal map (ClampToEdge + Linear).
        let albedo_tex = Texture2D::checkerboard(4, 2, 0xff3300, 0x22cc88)
            .with_wrap(TextureWrap::MirrorRepeat)
            .with_filter(TextureFilter::Nearest);
        let normal_tex = Texture2D::normal_wave(4, 1.0, 0.5).with_wrap(TextureWrap::ClampToEdge);

        let albedo_idx = builder.add_texture(&albedo_tex);
        let normal_idx = builder.add_texture(&normal_tex);

        let mat_idx = builder.add_material(
            ImportedMaterial::new("HeroRigMat")
                .with_base_color([0.9, 0.8, 0.7, 0.65])
                .with_metallic_roughness(0.35, 0.25)
                .with_base_color_texture(albedo_idx)
                .with_normal_texture(normal_idx, 0.8)
                .with_emissive([0.4, 0.2, 0.0], None)
                .with_alpha_mode(ImportedAlphaMode::Blend)
                .with_double_sided(true),
        );

        // Skinned + morphed unit box mesh (24 vertices).
        let box_data = MeshData::unit_box();
        let v_len = box_data.vertices.len();
        let joints: Vec<[u16; 4]> = (0..v_len)
            .map(|i| {
                if i % 2 == 0 {
                    [0, 1, 0, 0]
                } else {
                    [1, 0, 0, 0]
                }
            })
            .collect();
        // Deliberately unnormalized [3.0, 1.0, 0.0, 0.0] to verify automatic weight normalization to [0.75, 0.25, 0, 0].
        let weights: Vec<[f32; 4]> = vec![[3.0, 1.0, 0.0, 0.0]; v_len];
        let morph = ImportedMorphTarget::new("StretchY", vec![[0.0, 0.5, 0.0]; v_len])
            .with_normal_deltas(vec![[0.0, 0.1, 0.0]; v_len]);

        let mesh_idx = builder.add_skinned_mesh(
            "RiggedCube",
            box_data,
            Some(mat_idx),
            joints,
            weights,
            vec![morph],
            vec![0.35],
        );

        // Hierarchy:
        // node 0: Root matrix node translated to (4, 0, 0) & scaled uniformly by 2.0
        // node 1: Child TRS mesh node translated locally by (0, 1.5, 0) => world (4, 3, 0)
        // node 2: Joint 0 bone at identity
        // node 3: Joint 1 bone at (0, 1, 0)
        let joint1 = builder.add_node(ImportedNode::new(
            "BoneTip",
            Transform::from_xyz(0.0, 1.0, 0.0),
        ));
        let joint0 = builder.add_node(
            ImportedNode::new("BoneRoot", Transform::IDENTITY).with_children(vec![joint1]),
        );

        let ibm0 = Mat4::IDENTITY;
        let ibm1 = Mat4::from_translation(Vec3::new(0.0, -1.0, 0.0));
        let skin_idx = builder.add_skin(
            ImportedSkin::new("Armature", vec![joint0, joint1], vec![ibm0, ibm1])
                .with_skeleton(joint0),
        );

        let child_mesh_node = builder.add_node(
            ImportedNode::new(
                "MeshChild",
                Transform::from_xyz(0.0, 1.5, 0.0).with_rotation(Quat::from_rotation_y(FRAC_PI_2)),
            )
            .with_mesh(mesh_idx)
            .with_skin(skin_idx)
            .with_weights(vec![0.5]),
        );

        let root_matrix = Mat4::from_scale_rotation_translation(
            Vec3::splat(2.0),
            Quat::IDENTITY,
            Vec3::new(4.0, 0.0, 0.0),
        );
        let root_node = builder.add_matrix_node(
            "MatrixRoot",
            root_matrix,
            None,
            vec![child_mesh_node, joint0],
        );
        builder.set_root_nodes(vec![root_node]);

        let q90 = Quat::from_rotation_z(FRAC_PI_2);
        builder.add_animation(ImportedAnimation::new(
            "IdleCycle",
            vec![
                ImportedAnimationChannel::new(
                    child_mesh_node,
                    ImportedChannelProperty::Translation,
                    ImportedInterpolation::Linear,
                    vec![0.0, 1.0],
                    vec![0.0, 1.5, 0.0, 0.0, 2.5, 0.0],
                ),
                ImportedAnimationChannel::new(
                    joint1,
                    ImportedChannelProperty::Rotation,
                    ImportedInterpolation::Step,
                    vec![0.0, 0.5],
                    vec![0.0, 0.0, 0.0, 1.0, q90.x, q90.y, q90.z, q90.w],
                ),
                ImportedAnimationChannel::new(
                    child_mesh_node,
                    ImportedChannelProperty::MorphWeights,
                    ImportedInterpolation::Linear,
                    vec![0.0, 1.0],
                    vec![0.0, 1.0],
                ),
            ],
        ));

        builder
    }

    #[test]
    fn glb_and_base64_gltf_round_trip_hierarchy_materials_textures_skin_morphs_and_animations() {
        let builder = build_featured_glb_builder();

        // Test BOTH binary `.glb` and standalone base64 `data:` URI `.gltf`!
        let glb_bytes = builder.build();
        let gltf_json = builder.build_gltf_embedded();

        let from_glb = parse_glb(&glb_bytes).expect("parse binary GLB");
        let from_gltf = parse_gltf(&gltf_json).expect("parse embedded base64 glTF");

        for asset in [&from_glb, &from_gltf] {
            assert_eq!(asset.images.len(), 2);
            assert_eq!(asset.textures.len(), 2);
            assert_eq!(asset.textures[0].wrap, TextureWrap::MirrorRepeat);
            assert_eq!(asset.textures[0].filter, TextureFilter::Nearest);
            assert!(
                asset.textures[0]
                    .texture
                    .as_ref()
                    .expect("albedo tex")
                    .srgb()
            );
            assert_eq!(asset.textures[1].wrap, TextureWrap::ClampToEdge);
            assert_eq!(asset.textures[1].filter, TextureFilter::Linear);
            assert!(
                !asset.textures[1]
                    .texture
                    .as_ref()
                    .expect("normal tex")
                    .srgb()
            );

            // PBR material factors & texture indices.
            assert_eq!(asset.materials.len(), 1);
            let mat = &asset.materials[0];
            assert_eq!(mat.name, "HeroRigMat");
            assert!((mat.base_color_factor[0] - 0.9).abs() < 1e-5);
            assert!((mat.base_color_factor[3] - 0.65).abs() < 1e-5);
            assert!((mat.metallic_factor - 0.35).abs() < 1e-5);
            assert!((mat.roughness_factor - 0.25).abs() < 1e-5);
            assert_eq!(mat.base_color_texture, Some(0));
            assert_eq!(mat.normal_texture, Some(1));
            assert!((mat.normal_scale - 0.8).abs() < 1e-5);
            assert_eq!(mat.alpha_mode, ImportedAlphaMode::Blend);
            assert!(mat.double_sided);

            // Mesh, skin weights normalization, and morph targets.
            assert_eq!(asset.meshes.len(), 1);
            let mesh = &asset.meshes[0];
            assert!((mesh.weights[0] - 0.35).abs() < 1e-5);
            let prim = &mesh.primitives[0];
            assert_eq!(prim.mesh.vertices.len(), 24);
            assert_eq!(prim.skin_joints.len(), 24);
            assert_eq!(prim.skin_joints[0], [0, 1, 0, 0]);
            assert_eq!(prim.skin_joints[1], [1, 0, 0, 0]);
            assert!((prim.skin_weights[0][0] - 0.75).abs() < 1e-5);
            assert!((prim.skin_weights[0][1] - 0.25).abs() < 1e-5);
            assert_eq!(prim.morph_targets.len(), 1);
            assert_eq!(prim.morph_targets[0].name, "StretchY");
            assert!((prim.morph_targets[0].position_deltas[0][1] - 0.5).abs() < 1e-5);
            assert!((prim.morph_targets[0].normal_deltas[0][1] - 0.1).abs() < 1e-5);

            // Skin & inverseBindMatrices.
            assert_eq!(asset.skins.len(), 1);
            let skin = &asset.skins[0];
            assert_eq!(skin.joints.len(), 2);
            assert!(
                skin.inverse_bind_matrices[1]
                    .abs_diff_eq(Mat4::from_translation(Vec3::new(0.0, -1.0, 0.0)), 1e-5)
            );

            // Animation channels (`Translation`, `Rotation`, `MorphWeights`).
            assert_eq!(asset.animations.len(), 1);
            let anim = &asset.animations[0];
            assert_eq!(anim.name, "IdleCycle");
            assert_eq!(anim.channels.len(), 3);
            assert_eq!(
                anim.channels[0].property,
                ImportedChannelProperty::Translation
            );
            assert_eq!(anim.channels[1].property, ImportedChannelProperty::Rotation);
            assert_eq!(anim.channels[1].interpolation, ImportedInterpolation::Step);
            assert_eq!(
                anim.channels[2].property,
                ImportedChannelProperty::MorphWeights
            );

            // Instantiate into Scene and verify composed matrix+TRS world position & raycast picking!
            let mut scene = Scene::new();
            let inst = asset.instantiate_into(&mut scene);
            assert_eq!(inst.root_nodes.len(), 1);
            assert_eq!(inst.textures.len(), 2);
            assert!(inst.textures[0].is_some());
            assert!(inst.textures[1].is_some());

            // Child mesh node (index 2) sits at local (0, 1.5, 0) under MatrixRoot (pos=(4,0,0), scale=2)
            // => world center (4, 3, 0) with half-extent 1.0 (box 1 * scale 2 => [-1..1] around center).
            let mesh_node_id = inst.node_map[2].expect("mesh node id");
            let world_pos = scene.world_position(mesh_node_id);
            assert!((world_pos - Vec3::new(4.0, 3.0, 0.0)).length() < 1e-4);

            let scene_mat = scene.material_mut(mesh_node_id).expect("scene material");
            assert_eq!(scene_mat.albedo_map, inst.textures[0]);
            assert_eq!(scene_mat.normal_map, inst.textures[1]);
            assert_eq!(scene_mat.blend_mode, BlendMode::Alpha);
            assert!(!scene_mat.depth_write);
            assert!(scene_mat.double_sided);

            let hit = scene
                .pick(&Ray::new(Vec3::new(4.0, 3.0, 8.0), Vec3::NEG_Z))
                .expect("raycast imported glTF mesh");
            assert_eq!(hit.tag, mesh_node_id);
            // Front face of 2x2x2 cube at (4, 3, 0) lies at z = +1.0 => distance from z = 8.0 is 7.0.
            assert!((hit.distance - 7.0).abs() < 1e-4);

            // A ray aimed away from (4, 3, 0) misses cleanly.
            assert!(
                scene
                    .pick(&Ray::new(Vec3::new(-5.0, 0.0, 8.0), Vec3::NEG_Z))
                    .is_none()
            );
        }
    }

    #[test]
    fn gltf_normalized_accessors_auto_normals_bmp_images_and_large_primitive_splitting_work() {
        // Test normalized u8 VEC2 UVs + u32 indices + missing NORMAL auto-computation + > 65535 vertex split!
        let v_count = 65_600usize;
        let tri_count = 21_866usize; // 21,866 * 3 = 65,598 <= 65,600
        let mut bin: Vec<u8> = Vec::new();

        // View 0: POSITION f32 VEC3
        let pos_off = 0usize;
        for i in 0..v_count {
            let x = (i % 256) as f32;
            let y = (i / 256) as f32;
            bin.extend_from_slice(&x.to_le_bytes());
            bin.extend_from_slice(&y.to_le_bytes());
            bin.extend_from_slice(&0.0_f32.to_le_bytes());
        }
        let pos_len = bin.len();

        // View 1: TEXCOORD_0 normalized u8 VEC2 (stride 4 padded)
        let uv_off = bin.len();
        for i in 0..v_count {
            bin.push((i % 256) as u8);
            bin.push(255u8);
            bin.push(0);
            bin.push(0);
        }
        let uv_len = bin.len() - uv_off;

        // View 2: indices u32 SCALAR referencing vertex 65,597 (> u16::MAX!)
        let idx_off = bin.len();
        for t in 0..tri_count {
            let base = (t * 3) as u32;
            bin.extend_from_slice(&base.to_le_bytes());
            bin.extend_from_slice(&(base + 1).to_le_bytes());
            bin.extend_from_slice(&(base + 2).to_le_bytes());
        }
        let idx_len = bin.len() - idx_off;

        // Tiny valid 1x1 24-bit uncompressed BMP image for built-in BMP decoder verification!
        let mut bmp = vec![0u8; 58];
        bmp[0..2].copy_from_slice(b"BM");
        bmp[2..6].copy_from_slice(&58u32.to_le_bytes());
        bmp[10..14].copy_from_slice(&54u32.to_le_bytes());
        bmp[14..18].copy_from_slice(&40u32.to_le_bytes());
        bmp[18..22].copy_from_slice(&1i32.to_le_bytes());
        bmp[22..26].copy_from_slice(&1i32.to_le_bytes());
        bmp[26..28].copy_from_slice(&1u16.to_le_bytes());
        bmp[28..30].copy_from_slice(&24u16.to_le_bytes());
        // BGR = (0x10, 0x80, 0xF0) + 1 pad byte
        bmp[54..58].copy_from_slice(&[0x10, 0x80, 0xF0, 0x00]);
        let bmp_b64 = encode_base64(&bmp);

        let json = format!(
            r#"{{
                "asset": {{"version": "2.0", "note": "unicode escape \u0041 \uD83D\uDE80"}},
                "buffers": [{{"byteLength": {total}, "uri": "external.bin"}}],
                "bufferViews": [
                    {{"buffer": 0, "byteOffset": {pos_off}, "byteLength": {pos_len}}},
                    {{"buffer": 0, "byteOffset": {uv_off}, "byteLength": {uv_len}, "byteStride": 4}},
                    {{"buffer": 0, "byteOffset": {idx_off}, "byteLength": {idx_len}}}
                ],
                "accessors": [
                    {{"bufferView": 0, "componentType": 5126, "count": {v_count}, "type": "VEC3"}},
                    {{"bufferView": 1, "componentType": 5121, "normalized": true, "count": {v_count}, "type": "VEC2"}},
                    {{"bufferView": 2, "componentType": 5125, "count": {idx_count}, "type": "SCALAR"}}
                ],
                "images": [{{"uri": "data:image/bmp;base64,{bmp_b64}"}}],
                "textures": [{{"source": 0}}],
                "meshes": [{{
                    "name": "BigGltfMesh",
                    "primitives": [{{
                        "attributes": {{"POSITION": 0, "TEXCOORD_0": 1}},
                        "indices": 2
                    }}]
                }}]
            }}"#,
            total = bin.len(),
            idx_count = tri_count * 3,
        );

        let asset = parse_gltf_with_resolver(&json, move |uri| {
            assert_eq!(uri, "external.bin");
            Ok(bin.clone())
        })
        .expect("parse >65535 glTF with resolver");

        // Verify 1x1 BMP decoded to exact RGB [0xF0, 0x80, 0x10, 255].
        let decoded_bmp = asset.images[0].texture.as_ref().expect("decoded bmp");
        assert_eq!((decoded_bmp.width(), decoded_bmp.height()), (1, 1));
        assert_eq!(decoded_bmp.rgba(), &[0xF0, 0x80, 0x10, 255]);

        // Verify >65535-vertex primitive split into 2 valid u16 chunks!
        let prims = &asset.meshes[0].primitives;
        assert_eq!(prims.len(), 2);
        assert!(prims[0].mesh.vertices.len() <= MAX_SUBMESH_VERTICES);
        assert!(prims[1].mesh.vertices.len() <= MAX_SUBMESH_VERTICES);
        assert_eq!(
            prims[0].mesh.triangle_count() + prims[1].mesh.triangle_count(),
            tri_count
        );
        // Normalized u8 UV second channel was 255 => 1.0!
        assert!((prims[0].mesh.vertices[0].uv[1] - 1.0).abs() < 1e-5);

        // Also verify split_imported_primitive keeps skin_joints, skin_weights, and morph_targets 1:1 aligned!
        let synth_verts: Vec<Vertex> = (0..v_count)
            .map(|i| Vertex::new([i as f32, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0]))
            .collect();
        let synth_tris: Vec<u32> = (0..(tri_count * 3) as u32).collect();
        let synth_joints: Vec<[u16; 4]> =
            (0..v_count).map(|i| [(i % 64) as u16, 0, 0, 0]).collect();
        let synth_weights: Vec<[f32; 4]> = vec![[1.0, 0.0, 0.0, 0.0]; v_count];
        let synth_morph = vec![ImportedMorphTarget::new(
            "IdxDelta",
            (0..v_count).map(|i| [i as f32, 1.0, 0.0]).collect(),
        )];
        let split_skinned = split_imported_primitive(
            synth_verts,
            synth_tris,
            Some(0),
            synth_joints,
            synth_weights,
            synth_morph,
        );
        assert_eq!(split_skinned.len(), 2);
        for chunk in &split_skinned {
            let n = chunk.mesh.vertices.len();
            assert_eq!(chunk.skin_joints.len(), n);
            assert_eq!(chunk.skin_weights.len(), n);
            assert_eq!(chunk.morph_targets[0].position_deltas.len(), n);
            for k in 0..n {
                let src_id = chunk.mesh.vertices[k].pos[0].round() as usize;
                assert_eq!(chunk.skin_joints[k][0], (src_id % 64) as u16);
                assert!(
                    (chunk.morph_targets[0].position_deltas[k][0] - src_id as f32).abs() < 1e-3
                );
            }
        }
    }

    #[test]
    fn custom_image_decoder_and_filesystem_loaders_work() {
        fn mock_png_decoder(bytes: &[u8], mime: Option<&str>) -> Option<Texture2D> {
            if mime == Some("image/png") && bytes == b"FAKEPNG" {
                Some(Texture2D::solid_rgba8([12, 34, 56, 255], true))
            } else {
                None
            }
        }

        let mut builder = GlbBuilder::new();
        let tex_idx = builder.add_raw_texture(
            "CustomPng",
            "image/png",
            b"FAKEPNG".to_vec(),
            TextureWrap::ClampToEdge,
            TextureFilter::Nearest,
        );
        let mat_idx =
            builder.add_material(ImportedMaterial::new("PngMat").with_base_color_texture(tex_idx));
        let mesh_idx = builder.add_mesh("Quad", MeshData::unit_plane(), Some(mat_idx));
        builder.add_node(ImportedNode::new("QuadNode", Transform::IDENTITY).with_mesh(mesh_idx));

        let glb_bytes = builder.build();
        let opts = GltfLoadOptions::new().with_image_decoder(mock_png_decoder);
        let decoded = parse_glb_with_options(&glb_bytes, opts).expect("custom image decoder");
        let tex = decoded.textures[0].texture.as_ref().expect("decoded png");
        assert_eq!(tex.rgba(), &[12, 34, 56, 255]);
        assert_eq!(tex.wrap(), TextureWrap::ClampToEdge);
        assert_eq!(tex.filter(), TextureFilter::Nearest);

        // Filesystem round-trip for OBJ+MTL, GLB, and glTF.
        let dir = std::env::temp_dir().join(format!("relic_assets_test_{}", std::process::id()));
        let _ = fs::create_dir_all(&dir);
        let obj_path = dir.join("mesh.obj");
        let mtl_path = dir.join("mesh.mtl");
        let glb_path = dir.join("scene.glb");
        let gltf_path = dir.join("scene.gltf");

        fs::write(&mtl_path, "newmtl MatA\nKd 1.0 0.0 0.0\nPm 0.8\nPr 0.2\n").expect("write mtl");
        fs::write(
            &obj_path,
            "mtllib mesh.mtl\nusemtl MatA\nv 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n",
        )
        .expect("write obj");
        fs::write(&glb_path, &glb_bytes).expect("write glb");
        fs::write(&gltf_path, builder.build_gltf_embedded()).expect("write gltf");

        let loaded_obj = load_obj_from_path(&obj_path).expect("load_obj_from_path");
        assert_eq!(loaded_obj.submeshes.len(), 1);
        assert!(loaded_obj.materials.contains_key("MatA"));

        let loaded_glb =
            load_glb_from_path_with_options(&glb_path, opts).expect("load_glb_from_path");
        assert_eq!(loaded_glb.meshes.len(), 1);

        let loaded_gltf =
            load_gltf_from_path_with_options(&gltf_path, opts).expect("load_gltf_from_path");
        assert_eq!(loaded_gltf.meshes.len(), 1);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn malformed_inputs_return_structured_asset_errors_without_panicking() {
        assert_eq!(
            parse_glb(b"NOPE123456789012"),
            Err(AssetError::InvalidMagic)
        );

        let mut v1_glb = Vec::new();
        v1_glb.extend_from_slice(&GLB_MAGIC.to_le_bytes());
        v1_glb.extend_from_slice(&1u32.to_le_bytes());
        v1_glb.extend_from_slice(&20u32.to_le_bytes());
        assert_eq!(parse_glb(&v1_glb), Err(AssetError::UnsupportedVersion(1)));

        assert!(matches!(
            parse_gltf("{ bad json }"),
            Err(AssetError::MalformedJson(_))
        ));
        assert!(matches!(
            parse_obj("f 99 100 101\n"),
            Err(AssetError::MalformedObj(_))
        ));
        assert!(matches!(
            parse_gltf(
                r#"{"asset":{"version":"2.0"},"buffers":[{"byteLength":4,"uri":"data:application/octet-stream;base64,%%%"}]}"#
            ),
            Err(AssetError::Base64(_))
        ));
    }

    #[test]
    fn instantiate_animated_into_roundtrips_rigged_morphed_animated_glb_and_deforms_pick() {
        use std::f32::consts::FRAC_PI_2;

        use crate::camera::Ray;
        use crate::geometry::box_mesh;

        // Build a vertical bar centered at (0, 1.0, 0) of size (0.4, 2.0, 0.4) -> y in [0.0, 2.0].
        let mut bar = box_mesh(Vec3::new(0.4, 2.0, 0.4));
        for v in &mut bar.vertices {
            v.pos[1] += 1.0;
        }
        let vert_count = bar.vertices.len();
        // Bottom vertices (y < 1.0) bound to joint 0 (base at origin); top vertices (y >= 1.0)
        // bound to joint 1 (elbow at (0, 1.0, 0)).
        let mut skin_joints = Vec::with_capacity(vert_count);
        let mut skin_weights = Vec::with_capacity(vert_count);
        let mut tip_expand_deltas = Vec::with_capacity(vert_count);
        for v in &bar.vertices {
            if v.pos[1] >= 1.0 {
                skin_joints.push([1, 0, 0, 0]);
                skin_weights.push([1.0, 0.0, 0.0, 0.0]);
                // Morph target stretches the upper tip further along +Y by +0.6 in bind space!
                tip_expand_deltas.push([0.0, 0.6, 0.0]);
            } else {
                skin_joints.push([0, 0, 0, 0]);
                skin_weights.push([1.0, 0.0, 0.0, 0.0]);
                tip_expand_deltas.push([0.0, 0.0, 0.0]);
            }
        }

        // Also build an unskinned morphed cube at (-3.0, 0.0, 0.0) to verify unskinned morph animation!
        let orb_base = box_mesh(Vec3::splat(0.6));
        let orb_deltas: Vec<[f32; 3]> = orb_base
            .vertices
            .iter()
            .map(|v| {
                if v.pos[1] > 0.0 {
                    [0.0, 1.0, 0.0]
                } else {
                    [0.0; 3]
                }
            })
            .collect();

        let mut builder = GlbBuilder::new();
        let mat_idx = builder.add_standard_material("arm_gold", &StandardMaterial::gold());
        let skinned_mesh_idx = builder.add_skinned_mesh(
            "rigged_arm_mesh",
            bar,
            Some(mat_idx),
            skin_joints,
            skin_weights,
            vec![ImportedMorphTarget::new("tip_extend", tip_expand_deltas)],
            vec![0.0],
        );
        let unskinned_morph_mesh_idx = builder.add_skinned_mesh(
            "breathing_cube",
            orb_base,
            Some(mat_idx),
            Vec::new(),
            Vec::new(),
            vec![ImportedMorphTarget::new("grow_y", orb_deltas)],
            vec![0.0],
        );

        // Intentionally add the skinned mesh node BEFORE the joint nodes to prove two-stage
        // order-independent joint resolution!
        let skinned_node_idx = builder.add_node(
            ImportedNode::new("arm_skin_node", Transform::IDENTITY)
                .with_mesh(skinned_mesh_idx)
                .with_skin(0),
        );
        let elbow_node_idx = builder.add_node(ImportedNode::new(
            "elbow",
            Transform::from_xyz(0.0, 1.0, 0.0),
        ));
        let base_joint_idx = builder.add_node(
            ImportedNode::new("base", Transform::IDENTITY).with_children(vec![elbow_node_idx]),
        );
        let unskinned_node_idx = builder.add_node(
            ImportedNode::new("orb_node", Transform::from_xyz(-3.0, 0.0, 0.0))
                .with_mesh(unskinned_morph_mesh_idx),
        );
        builder.set_root_nodes(vec![skinned_node_idx, base_joint_idx, unskinned_node_idx]);

        // Bind pose: base at (0,0,0) -> IBM = I; elbow at (0,1,0) -> IBM = translate(0, -1, 0).
        builder.add_skin(ImportedSkin::new(
            "arm_rig",
            vec![base_joint_idx, elbow_node_idx],
            vec![
                Mat4::IDENTITY,
                Mat4::from_translation(Vec3::new(0.0, -1.0, 0.0)),
            ],
        ));

        // At t = 0.5 (halfway through 0.0 -> 1.0):
        // - Linear rotation bends elbow by -90 deg around Z (full -180 deg at t=1.0, so -90 deg at t=0.5)!
        //   Wait: let's target -90 deg at t=0.5 directly by animating 0 deg at t=0.0 -> -90 deg at t=0.5 -> -90 deg at t=1.0!
        // - CubicSpline morph weight on skinned arm reaches 1.0 at t=0.5 (extending bind tip y from 2.0 to 2.6,
        //   which after -90 deg Z bend around elbow (0,1,0) puts tip X at 1.0..1.6 around y=1.0!).
        // - Step scale on unskinned node + Linear morph weight on unskinned node.
        let q0 = Quat::IDENTITY;
        let q_bend = Quat::from_rotation_z(-FRAC_PI_2);
        builder.add_animation(ImportedAnimation::new(
            "bend_and_extend",
            vec![
                ImportedAnimationChannel::new(
                    elbow_node_idx,
                    ImportedChannelProperty::Rotation,
                    ImportedInterpolation::Linear,
                    vec![0.0, 0.5, 1.0],
                    vec![
                        q0.x, q0.y, q0.z, q0.w, q_bend.x, q_bend.y, q_bend.z, q_bend.w, q_bend.x,
                        q_bend.y, q_bend.z, q_bend.w,
                    ],
                ),
                ImportedAnimationChannel::new(
                    skinned_node_idx,
                    ImportedChannelProperty::MorphWeights,
                    ImportedInterpolation::CubicSpline,
                    vec![0.0, 0.5],
                    // [in_0, val_0, out_0, in_1, val_1, out_1]
                    vec![0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                ),
                ImportedAnimationChannel::new(
                    unskinned_node_idx,
                    ImportedChannelProperty::Scale,
                    ImportedInterpolation::Step,
                    vec![0.0, 0.4],
                    vec![1.0, 1.0, 1.0, 1.0, 1.5, 1.0],
                ),
                ImportedAnimationChannel::new(
                    unskinned_node_idx,
                    ImportedChannelProperty::MorphWeights,
                    ImportedInterpolation::Linear,
                    vec![0.0, 0.5],
                    vec![0.0, 1.0],
                ),
            ],
        ));

        let glb_bytes = builder.build();
        let parsed = parse_glb(&glb_bytes).expect("parse rigged + morphed + animated GLB");

        let mut scene = Scene::new();
        let mut mixer = AnimationMixer::new();
        let inst = parsed.instantiate_animated_into(&mut scene, &mut mixer);

        assert_eq!(inst.clips.len(), 1);
        assert_eq!(inst.skinned_nodes.len(), 1);
        let skinned_id = inst.skinned_nodes[0];
        let orb_id = inst.scene.node_map[unskinned_node_idx].expect("orb node");

        // Before playback (bind pose): arm stands straight up along Y (x in [-0.2, 0.2], y in [0, 2.0]).
        // A ray aimed at the bent+extended tip (1.45, 1.0, 5.0) along -Z misses completely!
        let bent_tip_ray = Ray::new(Vec3::new(1.45, 1.0, 5.0), Vec3::NEG_Z);
        assert!(scene.pick(&bent_tip_ray).is_none());
        let upright_tip_ray = Ray::new(Vec3::new(0.0, 1.8, 5.0), Vec3::NEG_Z);
        assert_eq!(
            scene.pick(&upright_tip_ray).map(|h| h.tag),
            Some(skinned_id)
        );

        // Play the imported clip and advance 0.5s:
        // - Elbow bends -90 deg around Z AND morph target extends tip +0.6 (so bent horizontal segment
        //   now spans x in [0.0, 1.6], y in [0.8, 1.2])! Without morph extension it would stop at x=1.0,
        //   so hitting x=1.45 proves BOTH skeletal skinning AND morph deformation round-tripped!
        mixer.play(inst.clips[0]);
        mixer.update(0.5, &mut scene);

        assert!(scene.pick(&upright_tip_ray).is_none());
        let bent_hit = scene
            .pick(&bent_tip_ray)
            .expect("deformed skinned + morphed arm hit at x=1.45");
        assert_eq!(bent_hit.tag, skinned_id);
        assert!((bent_hit.point.z - 0.2).abs() < 1e-3);

        // Unskinned morphed + Step-scaled orb at x=-3.0 grew top face from y=0.3 -> (0.3 + 1.0)*1.5 = 1.95!
        let stretched_orb_ray = Ray::new(Vec3::new(-3.0, 1.7, 5.0), Vec3::NEG_Z);
        assert_eq!(scene.pick(&stretched_orb_ray).map(|h| h.tag), Some(orb_id));
    }

    #[test]
    fn gltf_mask_alpha_cutoff_occlusion_texture_and_physical_khr_extensions_parse_and_bind() {
        // Two 1x1 raw RGBA8 data-URI textures: index 0 = sRGB baseColor, index 1 = linear AO map.
        let tex_a = encode_raw_rgba8_image(&Texture2D::solid_rgba8([200, 220, 255, 255], true));
        let tex_ao = encode_raw_rgba8_image(&Texture2D::solid_rgba8([128, 128, 128, 255], false));
        let uri_a = format!("data:image/x-rgba8;base64,{}", encode_base64(&tex_a));
        let uri_ao = format!("data:image/x-rgba8;base64,{}", encode_base64(&tex_ao));

        let json = format!(
            r#"{{
                "asset": {{ "version": "2.0" }},
                "images": [
                    {{ "uri": "{uri_a}", "mimeType": "image/x-rgba8" }},
                    {{ "uri": "{uri_ao}", "mimeType": "image/x-rgba8" }}
                ],
                "textures": [
                    {{ "source": 0 }},
                    {{ "source": 1 }}
                ],
                "materials": [
                    {{
                        "name": "FoliageCutoutClearcoat",
                        "pbrMetallicRoughness": {{
                            "baseColorFactor": [0.4, 0.85, 0.35, 1.0],
                            "baseColorTexture": {{ "index": 0 }},
                            "metallicFactor": 0.0,
                            "roughnessFactor": 0.32
                        }},
                        "occlusionTexture": {{ "index": 1, "strength": 0.65 }},
                        "alphaMode": "MASK",
                        "alphaCutoff": 0.4,
                        "doubleSided": true,
                        "extensions": {{
                            "KHR_materials_clearcoat": {{
                                "clearcoatFactor": 0.9,
                                "clearcoatRoughnessFactor": 0.07
                            }}
                        }}
                    }},
                    {{
                        "name": "CrystalSheenGlass",
                        "pbrMetallicRoughness": {{
                            "baseColorFactor": [0.9, 0.95, 1.0, 1.0],
                            "metallicFactor": 0.0,
                            "roughnessFactor": 0.06
                        }},
                        "alphaMode": "MASK",
                        "extensions": {{
                            "KHR_materials_transmission": {{ "transmissionFactor": 0.95 }},
                            "KHR_materials_ior": {{ "ior": 1.62 }},
                            "KHR_materials_volume": {{ "thicknessFactor": 0.85 }},
                            "KHR_materials_sheen": {{
                                "sheenColorFactor": [0.75, 0.35, 0.55],
                                "sheenRoughnessFactor": 0.38
                            }}
                        }}
                    }}
                ]
            }}"#
        );

        let asset = parse_gltf(&json).expect("parse glTF physical + MASK materials");
        assert_eq!(asset.materials.len(), 2);

        // Texture 0 (`baseColorTexture`) stays sRGB; Texture 1 (`occlusionTexture`) is linear!
        assert!(asset.textures[0].texture.as_ref().expect("tex0").srgb());
        assert!(!asset.textures[1].texture.as_ref().expect("tex1").srgb());

        let tex_ids = [Some(TextureId::from_raw(10)), Some(TextureId::from_raw(11))];

        let m0 = asset.materials[0].to_standard_material(&tex_ids);
        assert_eq!(m0.blend_mode, BlendMode::Opaque);
        assert!(m0.depth_write);
        assert!(m0.double_sided);
        assert!(!m0.is_transparent());
        assert!(m0.is_alpha_masked());
        assert!((m0.alpha_cutoff - 0.4).abs() < 1e-6);
        assert_eq!(m0.albedo_map, Some(TextureId::from_raw(10)));
        assert_eq!(m0.ao_map, Some(TextureId::from_raw(11)));
        assert!((m0.ao_intensity - 0.65).abs() < 1e-6);
        assert!((m0.clearcoat - 0.9).abs() < 1e-6);
        assert!((m0.clearcoat_roughness - 0.07).abs() < 1e-6);

        let m1 = asset.materials[1].to_standard_material(&tex_ids);
        // Omitted `alphaCutoff` defaults to 0.5 per glTF 2.0 specification!
        assert!((m1.alpha_cutoff - 0.5).abs() < 1e-6);
        assert!(m1.is_transmissive());
        assert!((m1.transmission - 0.95).abs() < 1e-6);
        assert!((m1.ior - 1.62).abs() < 1e-6);
        assert!((m1.thickness - 0.85).abs() < 1e-6);
        assert!((m1.sheen - 1.0).abs() < 1e-6);
        assert!((m1.sheen_color[0] - 0.75).abs() < 1e-6);
        assert!((m1.sheen_color[1] - 0.35).abs() < 1e-6);
        assert!((m1.sheen_color[2] - 0.55).abs() < 1e-6);
        assert!((m1.sheen_roughness - 0.38).abs() < 1e-6);
    }
}
