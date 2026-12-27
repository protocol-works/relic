//! Wavefront `.obj` and `.mtl` loader and exporter.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use glam::Vec3;

use super::{AssetError, MAX_SUBMESH_VERTICES, sanitize_f32};
use crate::color::srgb_to_linear;
use crate::geometry::{Geometry, MeshData, Vertex};
use crate::material::{BlendMode, StandardMaterial};
use crate::scene::{NodeId, Transform};
use crate::world::{Mesh, Scene};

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

/// Visits logical (comment-stripped, backslash-continued) lines without allocating per line in
/// the common case where lines do not use backslash continuation.
fn for_each_continued_line(
    src: &str,
    mut visit: impl FnMut(usize, &str) -> Result<(), AssetError>,
) -> Result<(), AssetError> {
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
            if let Some(prefix) = stripped.strip_suffix('\\') {
                start_line = line_no;
                acc.push_str(prefix.trim_end());
                acc.push(' ');
            } else {
                let trimmed = stripped.trim();
                if !trimmed.is_empty() {
                    visit(line_no, trimmed)?;
                }
            }
        } else if let Some(prefix) = stripped.strip_suffix('\\') {
            acc.push_str(prefix.trim_end());
            acc.push(' ');
        } else {
            acc.push_str(stripped);
            let trimmed = acc.trim();
            if !trimmed.is_empty() {
                visit(start_line, trimmed)?;
            }
            acc.clear();
        }
    }
    let trailing = acc.trim();
    if !trailing.is_empty() {
        visit(start_line, trailing)?;
    }
    Ok(())
}

struct ObjParseState {
    positions: Vec<[f32; 3]>,
    texcoords: Vec<[f32; 2]>,
    normals: Vec<[f32; 3]>,
    material_libs: Vec<String>,
    submeshes: Vec<ObjSubmesh>,
    current_name: String,
    current_mtl: Option<String>,
    builder: ObjChunkBuilder,
    corners: Vec<ObjFaceCorner>,
}

impl ObjParseState {
    fn new() -> Self {
        let current_name = String::from("default");
        let builder = ObjChunkBuilder::new(current_name.clone(), None);
        Self {
            positions: Vec::new(),
            texcoords: Vec::new(),
            normals: Vec::new(),
            material_libs: Vec::new(),
            submeshes: Vec::new(),
            current_name,
            current_mtl: None,
            builder,
            corners: Vec::new(),
        }
    }

    fn handle_line(&mut self, line_no: usize, line: &str) -> Result<(), AssetError> {
        let mut split = line.split_whitespace();
        let Some(keyword) = split.next() else {
            return Ok(());
        };
        match keyword {
            "v" => self.handle_vertex(split, line_no),
            "vt" => self.handle_texcoord(split, line_no),
            "vn" => self.handle_normal(split, line_no),
            "o" | "g" => {
                self.handle_group(line[keyword.len()..].trim());
                Ok(())
            }
            "mtllib" => self.handle_mtllib(line["mtllib".len()..].trim(), line_no),
            "usemtl" => {
                self.handle_usemtl(line["usemtl".len()..].trim());
                Ok(())
            }
            "f" => self.handle_face(split, line_no),
            _ => Ok(()),
        }
    }

    fn handle_vertex(
        &mut self,
        mut split: std::str::SplitWhitespace<'_>,
        line_no: usize,
    ) -> Result<(), AssetError> {
        let (Some(xs), Some(ys), Some(zs)) = (split.next(), split.next(), split.next()) else {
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
        self.positions.push([x, y, z]);
        Ok(())
    }

    fn handle_texcoord(
        &mut self,
        mut split: std::str::SplitWhitespace<'_>,
        line_no: usize,
    ) -> Result<(), AssetError> {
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
        self.texcoords.push([u, v]);
        Ok(())
    }

    fn handle_normal(
        &mut self,
        mut split: std::str::SplitWhitespace<'_>,
        line_no: usize,
    ) -> Result<(), AssetError> {
        let (Some(xs), Some(ys), Some(zs)) = (split.next(), split.next(), split.next()) else {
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
        self.normals.push(n.to_array());
        Ok(())
    }

    fn handle_group(&mut self, rest: &str) {
        let next_name = if rest.is_empty() {
            String::from("default")
        } else {
            rest.to_owned()
        };
        if next_name != self.current_name {
            if let Some(sub) = self.builder.take_submesh() {
                self.submeshes.push(sub);
            }
            self.current_name = next_name;
            self.builder =
                ObjChunkBuilder::new(self.current_name.clone(), self.current_mtl.clone());
        }
    }

    fn handle_mtllib(&mut self, rest: &str, line_no: usize) -> Result<(), AssetError> {
        if rest.is_empty() {
            return Err(AssetError::MalformedObj(format!(
                "line {line_no}: 'mtllib' requires a filename"
            )));
        }
        let mut count = 0usize;
        let mut all_mtl = true;
        for tok in rest.split_whitespace() {
            count += 1;
            if !tok.ends_with(".mtl") {
                all_mtl = false;
            }
        }
        if count > 1 && all_mtl {
            for tok in rest.split_whitespace() {
                self.material_libs.push(tok.to_owned());
            }
        } else {
            self.material_libs.push(rest.to_owned());
        }
        Ok(())
    }

    fn handle_usemtl(&mut self, rest: &str) {
        let next_mtl = (!rest.is_empty()).then(|| rest.to_owned());
        if next_mtl != self.current_mtl {
            if let Some(sub) = self.builder.take_submesh() {
                self.submeshes.push(sub);
            }
            self.current_mtl = next_mtl;
            self.builder =
                ObjChunkBuilder::new(self.current_name.clone(), self.current_mtl.clone());
        }
    }

    fn handle_face(
        &mut self,
        split: std::str::SplitWhitespace<'_>,
        line_no: usize,
    ) -> Result<(), AssetError> {
        self.corners.clear();
        for tok in split {
            self.corners.push(parse_face_corner(
                tok,
                self.positions.len(),
                self.texcoords.len(),
                self.normals.len(),
                line_no,
            )?);
        }
        if self.corners.len() < 3 {
            return Err(AssetError::MalformedObj(format!(
                "line {line_no}: face requires at least 3 vertices"
            )));
        }

        let p0 = Vec3::from_array(self.positions[self.corners[0].v]);
        let mut normal_accum = Vec3::ZERO;
        for i in 1..(self.corners.len() - 1) {
            let p1 = Vec3::from_array(self.positions[self.corners[i].v]);
            let p2 = Vec3::from_array(self.positions[self.corners[i + 1].v]);
            normal_accum += (p1 - p0).cross(p2 - p0);
        }
        let auto_normal = normal_accum.normalize_or(Vec3::Y).to_array();

        let corner_len = self.corners.len();
        let build_corner = |idx: usize, corner: ObjFaceCorner| -> (ObjVertKey, Vertex) {
            let pos = self.positions[corner.v];
            let uv = match corner.vt {
                Some(ti) => self.texcoords[ti],
                None => default_polygon_uv(idx, corner_len),
            };
            let normal = match corner.vn {
                Some(ni) => self.normals[ni],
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

        let c0 = build_corner(0, self.corners[0]);
        for i in 1..(corner_len - 1) {
            let c1 = build_corner(i, self.corners[i]);
            let c2 = build_corner(i + 1, self.corners[i + 1]);
            self.builder
                .push_triangle([c0, c1, c2], &mut self.submeshes);
        }
        Ok(())
    }

    fn finish(mut self) -> ObjAsset {
        if let Some(sub) = self.builder.take_submesh() {
            self.submeshes.push(sub);
        }
        ObjAsset {
            submeshes: self.submeshes,
            material_libs: self.material_libs,
            materials: HashMap::new(),
        }
    }
}

/// Parses a Wavefront `.obj` text stream into an [`ObjAsset`].
///
/// Supports `v`, `vt`, `vn`, `f` (triangles, quads, and convex N-gons via triangle fan, with
/// positive 1-based and negative relative indices across `v`, `v/vt`, `v//vn`, and `v/vt/vn`),
/// `o` / `g` names, `mtllib`, `usemtl`, automatic outward CCW normal generation when `vn` is
/// omitted, and automatic submesh splitting at `65535` vertices.
pub fn parse_obj(obj_src: &str) -> Result<ObjAsset, AssetError> {
    let mut state = ObjParseState::new();
    for_each_continued_line(obj_src, |line_no, line| state.handle_line(line_no, line))?;
    Ok(state.finish())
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

fn parse_mtl_scalar(
    mut split: std::str::SplitWhitespace<'_>,
    directive: &str,
    line_no: usize,
) -> Result<f32, AssetError> {
    let Some(tok) = split.next() else {
        return Err(AssetError::MalformedObj(format!(
            "line {line_no}: '{directive}' expects a scalar"
        )));
    };
    parse_obj_f32(tok, line_no)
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

    for_each_continued_line(mtl_src, |line_no, line| {
        let mut split = line.split_whitespace();
        let Some(keyword) = split.next() else {
            return Ok(());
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
            return Ok(());
        }

        let Some((_, draft)) = current.as_mut() else {
            return Ok(());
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
            "Ks" => draft.ks = Some(parse_mtl_rgb(split, "Ks", line_no)?),
            "Ke" => draft.ke = Some(parse_mtl_rgb(split, "Ke", line_no)?),
            "Pm" => draft.pm = Some(parse_mtl_scalar(split, "Pm", line_no)?),
            "Pr" => draft.pr = Some(parse_mtl_scalar(split, "Pr", line_no)?),
            "Ns" => draft.ns = Some(parse_mtl_scalar(split, "Ns", line_no)?),
            "d" => {
                let Some(last) = split.last() else {
                    return Err(AssetError::MalformedObj(format!(
                        "line {line_no}: 'd' expects an opacity value"
                    )));
                };
                draft.opacity = Some(parse_obj_f32(last, line_no)?);
            }
            "Tr" => {
                draft.opacity = Some(1.0 - parse_mtl_scalar(split, "Tr", line_no)?);
            }
            _ => {}
        }
        Ok(())
    })?;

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

/// Exports `mesh` to a Wavefront `.obj` text string (`v`, `vt`, `vn`, and 1-based `f v/vt/vn`).
#[expect(clippy::let_underscore_must_use, reason = "String write is infallible")]
pub fn write_obj(mesh: &MeshData) -> String {
    let mut out = String::with_capacity(mesh.vertices.len() * 80 + mesh.indices.len() * 12);
    out.push_str("# Exported by relic-core\n");
    for v in &mesh.vertices {
        let [x, y, z] = v.pos.map(sanitize_f32);
        let _ = writeln!(out, "v {x} {y} {z}");
    }
    for v in &mesh.vertices {
        let [u, w] = v.uv.map(sanitize_f32);
        let _ = writeln!(out, "vt {u} {w}");
    }
    for v in &mesh.vertices {
        let [x, y, z] = v.normal.map(sanitize_f32);
        let _ = writeln!(out, "vn {x} {y} {z}");
    }
    for tri in mesh.indices.as_chunks::<3>().0 {
        let a = u32::from(tri[0]) + 1;
        let b = u32::from(tri[1]) + 1;
        let c = u32::from(tri[2]) + 1;
        let _ = writeln!(out, "f {a}/{a}/{a} {b}/{b}/{b} {c}/{c}/{c}");
    }
    out
}
