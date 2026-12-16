//! Stanford `.ply` polygon files: point clouds and triangle meshes, read and written without
//! dependencies.
//!
//! [`parse_ply`] accepts all three encodings (`ascii`, `binary_little_endian`,
//! `binary_big_endian`), every scalar type under both its classic (`uchar`, `float`) and sized
//! (`uint8`, `float32`) names, and elements in any order. From the `vertex` element it keeps
//! positions (`x y z`), normals (`nx ny nz`), colors (`red green blue [alpha]`), and texture
//! coordinates (`s t` / `u v`); from the `face` element it triangulates `vertex_indices` polygons
//! as fans. Everything else is skipped, and [`PlyAsset::header`] still lists it.
//!
//! Scans produced by 3D Gaussian Splatting use the same container with different vertex
//! properties; read those with [`crate::splat::parse_ply_splats`].
//!
//! ```
//! use relic_core::{PlyFormat, PointsMaterial, Scene, parse_ply};
//!
//! let source = "ply\nformat ascii 1.0\nelement vertex 3\n\
//!     property float x\nproperty float y\nproperty float z\n\
//!     property uchar red\nproperty uchar green\nproperty uchar blue\n\
//!     element face 1\nproperty list uchar int vertex_indices\nend_header\n\
//!     0 0 0 255 0 0\n1 0 0 0 255 0\n0 1 0 0 0 255\n3 0 1 2\n";
//! let ply = parse_ply(source.as_bytes())?;
//! assert_eq!(ply.positions.len(), 3);
//! assert_eq!(ply.indices, [0, 1, 2]);
//!
//! // As a point cloud, as triangle meshes, or back to bytes.
//! let mut scene = Scene::new();
//! scene.add_points(ply.to_points(PointsMaterial::new([1.0; 3], 0.05)));
//! assert_eq!(ply.to_meshes().len(), 1);
//! assert_eq!(parse_ply(&ply.to_bytes(PlyFormat::BinaryLittleEndian))?.positions, ply.positions);
//! # Ok::<(), relic_core::PlyError>(())
//! ```

mod body;
mod header;
#[cfg(test)]
mod tests;

use std::collections::HashMap;
use std::fmt::{self, Write as _};
use std::fs;
use std::path::Path;

use glam::Vec3;

use crate::assets::MAX_SUBMESH_VERTICES;
use crate::color::{linear_channel_to_srgb, srgb_channel_to_linear};
use crate::geometry::{MeshData, Vertex};
use crate::raycast::Aabb;
use crate::world::{Points, PointsMaterial};

pub(crate) use body::{BodyReader, Want};
pub(crate) use header::{has_magic, parse_header};

/// Error returned when reading a `.ply` or `.splat` file fails.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PlyError {
    /// Filesystem I/O error.
    Io(String),
    /// The file does not start with a `ply` line.
    InvalidMagic,
    /// The header is truncated, misordered, or uses an unknown keyword or type.
    MalformedHeader(String),
    /// The `format` line names an encoding or version other than the three PLY 1.0 encodings.
    UnsupportedFormat(String),
    /// The body ended before every declared row was read.
    UnexpectedEof {
        /// Element being read.
        element: String,
        /// Zero-based row that could not be completed.
        row: usize,
    },
    /// A body value is not a number, or a list length or vertex index is out of range.
    MalformedData(String),
    /// A `.splat` file whose length is not a whole number of 32-byte records.
    MalformedSplat(String),
}

impl fmt::Display for PlyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(msg) => write!(f, "PLY I/O error: {msg}"),
            Self::InvalidMagic => write!(f, "not a PLY file: missing `ply` magic line"),
            Self::MalformedHeader(msg) => write!(f, "malformed PLY header: {msg}"),
            Self::UnsupportedFormat(msg) => write!(f, "unsupported PLY format: {msg}"),
            Self::UnexpectedEof { element, row } => {
                write!(f, "PLY data ends inside element `{element}` at row {row}")
            }
            Self::MalformedData(msg) => write!(f, "malformed PLY data: {msg}"),
            Self::MalformedSplat(msg) => write!(f, "malformed .splat data: {msg}"),
        }
    }
}

impl std::error::Error for PlyError {}

/// Body encoding named by the header's `format` line.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum PlyFormat {
    /// Whitespace-separated decimal text.
    Ascii,
    /// Packed little-endian values (what almost every tool writes).
    #[default]
    BinaryLittleEndian,
    /// Packed big-endian values.
    BinaryBigEndian,
}

impl PlyFormat {
    /// The keyword used on the `format` line.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Ascii => "ascii",
            Self::BinaryLittleEndian => "binary_little_endian",
            Self::BinaryBigEndian => "binary_big_endian",
        }
    }
}

/// Scalar storage type of a property.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PlyScalarType {
    /// `char` / `int8`.
    I8,
    /// `uchar` / `uint8`.
    U8,
    /// `short` / `int16`.
    I16,
    /// `ushort` / `uint16`.
    U16,
    /// `int` / `int32`.
    I32,
    /// `uint` / `uint32`.
    U32,
    /// `float` / `float32`.
    F32,
    /// `double` / `float64`.
    F64,
}

impl PlyScalarType {
    /// Parses a classic (`uchar`) or sized (`uint8`) type name.
    pub fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "char" | "int8" => Self::I8,
            "uchar" | "uint8" => Self::U8,
            "short" | "int16" => Self::I16,
            "ushort" | "uint16" => Self::U16,
            "int" | "int32" => Self::I32,
            "uint" | "uint32" => Self::U32,
            "float" | "float32" => Self::F32,
            "double" | "float64" => Self::F64,
            _ => return None,
        })
    }

    /// Size of one binary value in bytes.
    pub const fn size(self) -> usize {
        match self {
            Self::I8 | Self::U8 => 1,
            Self::I16 | Self::U16 => 2,
            Self::I32 | Self::U32 | Self::F32 => 4,
            Self::F64 => 8,
        }
    }

    /// Whether this is `float` or `double`.
    pub const fn is_float(self) -> bool {
        matches!(self, Self::F32 | Self::F64)
    }

    /// Factor that maps a stored color channel to `0.0..=1.0`: integers are normalized by their
    /// maximum, floats are taken as they are.
    fn unit_scale(self) -> f64 {
        match self {
            Self::I8 => 1.0 / f64::from(i8::MAX),
            Self::U8 => 1.0 / f64::from(u8::MAX),
            Self::I16 => 1.0 / f64::from(i16::MAX),
            Self::U16 => 1.0 / f64::from(u16::MAX),
            Self::I32 => 1.0 / f64::from(i32::MAX),
            Self::U32 => 1.0 / f64::from(u32::MAX),
            Self::F32 | Self::F64 => 1.0,
        }
    }
}

/// Type of a property: one scalar per row, or a counted list per row.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PlyPropertyType {
    /// One value per row.
    Scalar(PlyScalarType),
    /// A length followed by that many items.
    List {
        /// Type of the length prefix (always an integer type).
        count: PlyScalarType,
        /// Type of each item.
        item: PlyScalarType,
    },
}

/// One `property` line of an element.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlyProperty {
    /// Property name, such as `x` or `vertex_indices`.
    pub name: String,
    /// Storage type.
    pub ty: PlyPropertyType,
}

/// One `element` declaration with its properties.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlyElement {
    /// Element name, such as `vertex` or `face`.
    pub name: String,
    /// Number of rows in the body.
    pub count: usize,
    /// Properties in file order.
    pub properties: Vec<PlyProperty>,
}

impl PlyElement {
    /// The property called `name`, if declared.
    pub fn property(&self, name: &str) -> Option<&PlyProperty> {
        self.properties.iter().find(|p| p.name == name)
    }
}

/// Everything before `end_header`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PlyHeader {
    /// Body encoding.
    pub format: PlyFormat,
    /// Elements in file order.
    pub elements: Vec<PlyElement>,
    /// Text of `comment` and `obj_info` lines.
    pub comments: Vec<String>,
}

impl PlyHeader {
    /// The first element called `name`, if declared.
    pub fn element(&self, name: &str) -> Option<&PlyElement> {
        self.elements.iter().find(|e| e.name == name)
    }

    /// Whether the vertices carry 3D Gaussian Splatting parameters (`scale_*` and `rot_*`), in
    /// which case [`crate::splat::parse_ply_splats`] is the right reader.
    pub fn is_gaussian_splat(&self) -> bool {
        self.element("vertex").is_some_and(|vertex| {
            vertex.property("scale_0").is_some() && vertex.property("rot_0").is_some()
        })
    }
}

/// Options for [`parse_ply_with_options`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PlyLoadOptions {
    linear_colors: bool,
}

impl PlyLoadOptions {
    /// Default options: vertex colors are sRGB-encoded.
    pub const fn new() -> Self {
        Self {
            linear_colors: false,
        }
    }

    /// Treats stored vertex colors as already linear instead of decoding them from sRGB.
    #[must_use]
    pub const fn with_linear_colors(mut self, linear: bool) -> Self {
        self.linear_colors = linear;
        self
    }
}

/// Geometry read from, or to be written to, a `.ply` file.
///
/// `normals`, `colors`, and `uvs` are either empty or exactly as long as `positions`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PlyAsset {
    /// Header of the parsed file (default for assets built in memory).
    pub header: PlyHeader,
    /// Vertex positions.
    pub positions: Vec<Vec3>,
    /// Per-vertex normals, if the file has `nx ny nz`.
    pub normals: Vec<Vec3>,
    /// Per-vertex **linear** RGBA colors, if the file has `red green blue`.
    pub colors: Vec<[f32; 4]>,
    /// Per-vertex texture coordinates, if the file has `s t` or `u v`.
    pub uvs: Vec<[f32; 2]>,
    /// Triangle list; polygons are split into fans. Empty for a pure point cloud.
    pub indices: Vec<u32>,
}

impl PlyAsset {
    /// A point cloud with the given positions and no other attributes.
    pub fn from_positions(positions: Vec<Vec3>) -> Self {
        Self {
            positions,
            ..Self::default()
        }
    }

    /// Sets per-vertex **linear** RGBA colors.
    #[must_use]
    pub fn with_colors(mut self, colors: Vec<[f32; 4]>) -> Self {
        self.colors = colors;
        self
    }

    /// Sets per-vertex normals.
    #[must_use]
    pub fn with_normals(mut self, normals: Vec<Vec3>) -> Self {
        self.normals = normals;
        self
    }

    /// Sets per-vertex texture coordinates.
    #[must_use]
    pub fn with_uvs(mut self, uvs: Vec<[f32; 2]>) -> Self {
        self.uvs = uvs;
        self
    }

    /// Sets the triangle list.
    #[must_use]
    pub fn with_indices(mut self, indices: Vec<u32>) -> Self {
        self.indices = indices;
        self
    }

    /// Number of triangles.
    pub const fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }

    /// Bounds of all finite positions, or `None` when there are none.
    pub fn aabb(&self) -> Option<Aabb> {
        bounds(self.positions.iter().copied())
    }

    /// The vertices as a [`Points`] cloud, tinted by the file's colors when it has them.
    pub fn to_points(&self, material: PointsMaterial) -> Points {
        let points = Points::new(self.positions.clone(), material).with_name("ply");
        if self.colors.len() == self.positions.len() {
            points.with_colors(self.colors.clone())
        } else {
            points
        }
    }

    /// The faces as triangle meshes, split wherever one mesh would exceed
    /// [`MAX_SUBMESH_VERTICES`]. Missing normals are computed by area-weighted averaging.
    ///
    /// Returns nothing for a pure point cloud. Vertex colors have no slot in [`Vertex`] and are
    /// not carried over.
    pub fn to_meshes(&self) -> Vec<MeshData> {
        let count = self.positions.len();
        let triangles = self.indices.as_chunks::<3>().0;
        if triangles.is_empty() || self.indices.iter().any(|&i| i as usize >= count) {
            return Vec::new();
        }
        let computed;
        let normals = if self.normals.len() == count {
            &self.normals
        } else {
            computed = smooth_normals(&self.positions, triangles);
            &computed
        };
        let vertex = |i: usize| Vertex {
            pos: self.positions[i].to_array(),
            normal: normals[i].to_array(),
            uv: self.uvs.get(i).copied().unwrap_or_default(),
        };

        if count <= MAX_SUBMESH_VERTICES {
            let vertices = (0..count).map(vertex).collect();
            let indices = self.indices.iter().map(|&i| i as u16).collect();
            return vec![MeshData::new(vertices, indices)];
        }

        let mut meshes = Vec::new();
        let mut remap: HashMap<u32, u16> = HashMap::new();
        let (mut vertices, mut indices) = (Vec::new(), Vec::new());
        for triangle in triangles {
            let new = triangle.iter().filter(|i| !remap.contains_key(i)).count();
            if vertices.len() + new > MAX_SUBMESH_VERTICES {
                meshes.push(MeshData::new(
                    std::mem::take(&mut vertices),
                    std::mem::take(&mut indices),
                ));
                remap.clear();
            }
            for &i in triangle {
                let local = *remap.entry(i).or_insert_with(|| {
                    vertices.push(vertex(i as usize));
                    (vertices.len() - 1) as u16
                });
                indices.push(local);
            }
        }
        if !indices.is_empty() {
            meshes.push(MeshData::new(vertices, indices));
        }
        meshes
    }

    /// Serializes positions, any complete attribute arrays, and the triangle list.
    ///
    /// Positions, normals, and texture coordinates are written as `float`, colors as sRGB
    /// `uchar red green blue alpha`, and faces as `list uchar uint vertex_indices`.
    pub fn to_bytes(&self, format: PlyFormat) -> Vec<u8> {
        let count = self.positions.len();
        let has = |len: usize| count > 0 && len == count;
        let (normals, colors, uvs) = (
            has(self.normals.len()),
            has(self.colors.len()),
            has(self.uvs.len()),
        );
        let triangles = self.indices.as_chunks::<3>().0;

        let mut head = format!(
            "ply\nformat {} 1.0\ncomment Exported by relic-core\nelement vertex {count}\n",
            format.name()
        );
        let mut declare = |ty: &str, names: &[&str]| {
            for name in names {
                #[expect(
                    clippy::let_underscore_must_use,
                    reason = "fmt::Write on String is infallible"
                )]
                let _ = writeln!(head, "property {ty} {name}");
            }
        };
        declare("float", &["x", "y", "z"]);
        if normals {
            declare("float", &["nx", "ny", "nz"]);
        }
        if colors {
            declare("uchar", &["red", "green", "blue", "alpha"]);
        }
        if uvs {
            declare("float", &["s", "t"]);
        }
        if !triangles.is_empty() {
            #[expect(
                clippy::let_underscore_must_use,
                reason = "fmt::Write on String is infallible"
            )]
            let _ = writeln!(head, "element face {}", triangles.len());
            head.push_str("property list uchar uint vertex_indices\n");
        }
        head.push_str("end_header\n");

        let mut rows = RowWriter::new(head.into_bytes(), format);
        for (i, position) in self.positions.iter().enumerate() {
            rows.floats(position.to_array());
            if normals {
                rows.floats(self.normals[i].to_array());
            }
            if colors {
                let [r, g, b, a] = self.colors[i];
                for channel in [r, g, b] {
                    rows.byte(unit_to_byte(linear_channel_to_srgb(channel)));
                }
                rows.byte(unit_to_byte(a));
            }
            if uvs {
                rows.floats(self.uvs[i]);
            }
            rows.end_row();
        }
        for triangle in triangles {
            rows.byte(3);
            for &index in triangle {
                rows.uint(index);
            }
            rows.end_row();
        }
        rows.finish()
    }
}

/// Parses a `.ply` point cloud or mesh with default options (sRGB vertex colors).
pub fn parse_ply(bytes: &[u8]) -> Result<PlyAsset, PlyError> {
    parse_ply_with_options(bytes, &PlyLoadOptions::new())
}

/// Parses only the header of a `.ply` file, to inspect its elements before decoding the body.
pub fn parse_ply_header(bytes: &[u8]) -> Result<PlyHeader, PlyError> {
    parse_header(bytes).map(|(header, _)| header)
}

/// Parses a `.ply` point cloud or mesh.
pub fn parse_ply_with_options(
    bytes: &[u8],
    options: &PlyLoadOptions,
) -> Result<PlyAsset, PlyError> {
    let (header, body_at) = parse_header(bytes)?;
    let mut reader = BodyReader::new(bytes.get(body_at..).unwrap_or_default(), header.format);
    let mut asset = PlyAsset::default();
    let (mut seen_vertex, mut seen_face) = (false, false);
    for element in &header.elements {
        match element.name.as_str() {
            "vertex" if !seen_vertex => {
                seen_vertex = true;
                read_vertices(&mut reader, element, options, &mut asset)?;
            }
            "face" if !seen_face => {
                seen_face = true;
                read_faces(&mut reader, element, &mut asset.indices)?;
            }
            _ => reader.skip_element(element)?,
        }
    }
    let count = asset.positions.len();
    if let Some(bad) = asset.indices.iter().find(|&&i| i as usize >= count) {
        return Err(PlyError::MalformedData(format!(
            "a face references vertex {bad}, but the file has {count} vertices"
        )));
    }
    asset.header = header;
    Ok(asset)
}

/// Reads and parses a `.ply` point cloud or mesh from `path`.
pub fn load_ply_from_path(path: impl AsRef<Path>) -> Result<PlyAsset, PlyError> {
    parse_ply(&read_file(path.as_ref())?)
}

pub(crate) fn read_file(path: &Path) -> Result<Vec<u8>, PlyError> {
    fs::read(path).map_err(|e| PlyError::Io(format!("{}: {e}", path.display())))
}

/// Accepted names for each vertex slot: position, normal, color, alpha, texture coordinates.
const VERTEX_SLOTS: [&[&str]; 12] = [
    &["x"],
    &["y"],
    &["z"],
    &["nx"],
    &["ny"],
    &["nz"],
    &["red", "r", "diffuse_red"],
    &["green", "g", "diffuse_green"],
    &["blue", "b", "diffuse_blue"],
    &["alpha", "a"],
    &["s", "u", "texture_u", "texture_s"],
    &["t", "v", "texture_v", "texture_t"],
];

/// Maps each scalar property of `element` to the first unclaimed slot that lists its name.
///
/// Returns the per-property plan and, for every slot, the type of the property bound to it.
pub(crate) fn bind_slots<const N: usize>(
    element: &PlyElement,
    slots: &[&[&str]; N],
) -> (Vec<Want>, [Option<PlyScalarType>; N]) {
    let mut bound = [None; N];
    let wants = element
        .properties
        .iter()
        .map(|property| {
            let PlyPropertyType::Scalar(ty) = property.ty else {
                return Want::Skip;
            };
            let slot = slots
                .iter()
                .position(|names| names.contains(&property.name.as_str()));
            match slot {
                Some(slot) if bound[slot].is_none() => {
                    bound[slot] = Some(ty);
                    Want::Slot(slot)
                }
                _ => Want::Skip,
            }
        })
        .collect();
    (wants, bound)
}

fn read_vertices(
    reader: &mut BodyReader<'_>,
    element: &PlyElement,
    options: &PlyLoadOptions,
    asset: &mut PlyAsset,
) -> Result<(), PlyError> {
    let (wants, bound) = bind_slots(element, &VERTEX_SLOTS);
    let has = |slots: std::ops::Range<usize>| bound[slots].iter().all(Option::is_some);
    if !has(0..3) {
        return Err(PlyError::MalformedHeader(
            "the `vertex` element has no `x`, `y`, `z` properties".to_owned(),
        ));
    }
    let (normals, colors, alpha, uvs) = (has(3..6), has(6..9), has(9..10), has(10..12));
    let channel_scale: [f64; 4] =
        std::array::from_fn(|i| bound[6 + i].map_or(1.0, PlyScalarType::unit_scale));
    let linear = options.linear_colors;

    let capacity = reader.row_capacity(element);
    asset.positions.reserve_exact(capacity);
    if normals {
        asset.normals.reserve_exact(capacity);
    }
    if colors {
        asset.colors.reserve_exact(capacity);
    }
    if uvs {
        asset.uvs.reserve_exact(capacity);
    }

    let mut slots = [0.0f64; 12];
    reader.read_element(element, &wants, &mut slots, |s, _| {
        asset
            .positions
            .push(Vec3::new(s[0] as f32, s[1] as f32, s[2] as f32));
        if normals {
            asset
                .normals
                .push(Vec3::new(s[3] as f32, s[4] as f32, s[5] as f32));
        }
        if colors {
            let unit = |i: usize| saturate((s[6 + i] * channel_scale[i]) as f32);
            let decode = |c: f32| if linear { c } else { srgb_channel_to_linear(c) };
            let a = if alpha { unit(3) } else { 1.0 };
            asset
                .colors
                .push([decode(unit(0)), decode(unit(1)), decode(unit(2)), a]);
        }
        if uvs {
            asset.uvs.push([s[10] as f32, s[11] as f32]);
        }
        Ok(())
    })
}

fn read_faces(
    reader: &mut BodyReader<'_>,
    element: &PlyElement,
    indices: &mut Vec<u32>,
) -> Result<(), PlyError> {
    let list_at = element.properties.iter().position(|property| {
        matches!(property.ty, PlyPropertyType::List { .. })
            && matches!(property.name.as_str(), "vertex_indices" | "vertex_index")
    });
    let Some(list_at) = list_at else {
        return reader.skip_element(element);
    };
    let mut wants = vec![Want::Skip; element.properties.len()];
    wants[list_at] = Want::List;
    indices.reserve(reader.row_capacity(element).saturating_mul(3));

    let mut polygon = Vec::new();
    reader.read_element(element, &wants, &mut [], |_, corners| {
        polygon.clear();
        for &corner in corners {
            if !(0.0..=f64::from(u32::MAX)).contains(&corner) || corner.fract().abs() > 0.0 {
                return Err(format!("invalid vertex index {corner}"));
            }
            polygon.push(corner as u32);
        }
        if let Some((&first, rest)) = polygon.split_first() {
            for pair in rest.windows(2) {
                indices.extend([first, pair[0], pair[1]]);
            }
        }
        Ok(())
    })
}

/// Area-weighted vertex normals; vertices without any non-degenerate triangle point up.
fn smooth_normals(positions: &[Vec3], triangles: &[[u32; 3]]) -> Vec<Vec3> {
    let mut normals = vec![Vec3::ZERO; positions.len()];
    for triangle in triangles {
        let [a, b, c] = triangle.map(|i| positions[i as usize]);
        let weighted = (b - a).cross(c - a);
        if weighted.is_finite() {
            for &i in triangle {
                normals[i as usize] += weighted;
            }
        }
    }
    for normal in &mut normals {
        *normal = normal.try_normalize().unwrap_or(Vec3::Y);
    }
    normals
}

/// Bounds of the finite points in `points`.
pub(crate) fn bounds(points: impl Iterator<Item = Vec3>) -> Option<Aabb> {
    points
        .filter(|p| p.is_finite())
        .fold(None, |acc: Option<(Vec3, Vec3)>, p| {
            Some(acc.map_or((p, p), |(min, max)| (min.min(p), max.max(p))))
        })
        .map(|(min, max)| Aabb::new(min, max))
}

/// Quantizes a `0.0..=1.0` channel to a byte.
pub(crate) fn unit_to_byte(value: f32) -> u8 {
    (saturate(value) * 255.0).round() as u8
}

/// Clamps to `0.0..=1.0`, mapping `NaN` to `0.0`.
pub(crate) fn saturate(value: f32) -> f32 {
    if value > 0.0 { value.min(1.0) } else { 0.0 }
}

/// Appends body rows in the chosen encoding.
pub(crate) struct RowWriter {
    out: Vec<u8>,
    format: PlyFormat,
    row_started: bool,
}

impl RowWriter {
    pub(crate) const fn new(out: Vec<u8>, format: PlyFormat) -> Self {
        Self {
            out,
            format,
            row_started: false,
        }
    }

    fn text(&mut self, value: impl fmt::Display) {
        if std::mem::replace(&mut self.row_started, true) {
            self.out.push(b' ');
        }
        self.out.extend_from_slice(value.to_string().as_bytes());
    }

    pub(crate) fn float(&mut self, value: f32) {
        match self.format {
            PlyFormat::Ascii => self.text(value),
            PlyFormat::BinaryLittleEndian => self.out.extend_from_slice(&value.to_le_bytes()),
            PlyFormat::BinaryBigEndian => self.out.extend_from_slice(&value.to_be_bytes()),
        }
    }

    pub(crate) fn floats(&mut self, values: impl IntoIterator<Item = f32>) {
        for value in values {
            self.float(value);
        }
    }

    pub(crate) fn uint(&mut self, value: u32) {
        match self.format {
            PlyFormat::Ascii => self.text(value),
            PlyFormat::BinaryLittleEndian => self.out.extend_from_slice(&value.to_le_bytes()),
            PlyFormat::BinaryBigEndian => self.out.extend_from_slice(&value.to_be_bytes()),
        }
    }

    pub(crate) fn byte(&mut self, value: u8) {
        match self.format {
            PlyFormat::Ascii => self.text(value),
            _ => self.out.push(value),
        }
    }

    pub(crate) fn end_row(&mut self) {
        if self.format == PlyFormat::Ascii {
            self.out.push(b'\n');
        }
        self.row_started = false;
    }

    pub(crate) fn finish(self) -> Vec<u8> {
        self.out
    }
}
