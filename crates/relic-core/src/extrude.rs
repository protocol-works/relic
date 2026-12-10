//! Extruded solids ([`ExtrudeGeometry`], [`extrude_mesh`], [`extrude_along_mesh`]): a
//! [`Shape2D`] cross-section (holes included) swept along `+Z` with optional beveled rims
//! ([`ExtrudeOptions`]), or along any space curve on parallel-transport frames
//! ([`SweepOptions`]) — `THREE.ExtrudeGeometry` parity.
//!
//! Unlike Three.js — which flat-shades every extruded face — side walls here carry crease-aware
//! normals: curved outline runs and rounded bevels shade smoothly while corners sharper than
//! [`ExtrudeOptions::crease_angle`] stay crisp.
//!
//! ```
//! use relic_core::{Bevel, ExtrudeGeometry, ExtrudeOptions, Mesh, Path2D, Shape2D, StandardMaterial};
//! use glam::Vec2;
//!
//! // A beveled gold washer.
//! let washer = Shape2D::circle(1.0).with_hole(Path2D::circle(Vec2::ZERO, 0.45));
//! let options = ExtrudeOptions::default()
//!     .with_depth(0.3)
//!     .with_bevel(Bevel::new(0.05, 0.05).with_segments(4));
//! let mesh = Mesh::new(ExtrudeGeometry::new(&washer, &options), StandardMaterial::gold());
//! assert!(mesh.geometry.local_aabb().is_some());
//! ```

use glam::{Vec2, Vec3};

use crate::curve::{Curve, CurveFrames};
use crate::geometry::{Geometry, MeshData, Vertex};
use crate::shape::columns::{Columns, polyline_columns, ring_miters};
use crate::shape::{
    DEFAULT_CURVE_SEGMENTS, MAX_MESH_VERTICES, Shape2D, ShapePoints, finish_mesh, unit_uv,
};

/// Default largest corner angle, in radians (`30°`), that extruded and lathed surfaces still
/// shade smoothly; sharper corners become hard edges.
pub const DEFAULT_CREASE_ANGLE: f32 = std::f32::consts::FRAC_PI_6;

/// Beveled rim of an [`ExtrudeGeometry`]: a quarter-ellipse (or chamfer) joining each cap to the
/// side walls.
///
/// As in Three.js the bevel grows *outward* from the extrusion: caps keep the shape's outline at
/// `z = -thickness` and `z = depth + thickness`, while the side walls sit `size` outside it.
///
/// Growing the solid outward narrows its holes and gaps by `size` from each side. Keep `size`
/// (plus a positive `offset`) below half the width of the narrowest hole or gap, and a negative
/// `offset` above minus half the width of the narrowest part of the outline; beyond that the
/// offset outline folds over itself and those faces turn inside out. A bevel with a non-finite
/// field is ignored.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bevel {
    /// How far the bevel extends along the extrusion axis beyond each end of the walls.
    pub thickness: f32,
    /// How far the side walls sit outside the shape's outline.
    pub size: f32,
    /// Extra outward offset applied to the whole outline, caps included (negative insets).
    pub offset: f32,
    /// Rings along the bevel profile: `1` is a flat chamfer, `2+` a smooth rounded edge.
    pub segments: u32,
}

impl Bevel {
    /// A rounded three-segment bevel `thickness` deep and `size` wide.
    pub const fn new(thickness: f32, size: f32) -> Self {
        Self {
            thickness,
            size,
            offset: 0.0,
            segments: 3,
        }
    }

    /// A flat single-segment chamfer `thickness` deep and `size` wide.
    pub const fn chamfer(thickness: f32, size: f32) -> Self {
        Self::new(thickness, size).with_segments(1)
    }

    /// Sets the number of rings along the bevel profile (`1` chamfers, `2+` rounds).
    #[must_use]
    pub const fn with_segments(mut self, segments: u32) -> Self {
        self.segments = segments;
        self
    }

    /// Offsets the whole outline outward (or inward when negative), caps included.
    #[must_use]
    pub const fn with_offset(mut self, offset: f32) -> Self {
        self.offset = offset;
        self
    }
}

impl Default for Bevel {
    /// Three.js' default bevel: `0.2` thick, `0.1` wide, three segments.
    fn default() -> Self {
        Self::new(0.2, 0.1)
    }
}

/// Parameters of a depth extrusion ([`ExtrudeGeometry::new`], [`extrude_mesh`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExtrudeOptions {
    /// Length of the straight side walls along `+Z`.
    pub depth: f32,
    /// Wall rings along the depth.
    pub steps: u32,
    /// Chords each curved outline segment is flattened into (at most
    /// [`MAX_CURVE_SEGMENTS`](crate::MAX_CURVE_SEGMENTS)).
    pub curve_segments: u32,
    /// Optional beveled rim.
    pub bevel: Option<Bevel>,
    /// Largest outline corner angle, in radians, that is still shaded smoothly.
    pub crease_angle: f32,
}

impl Default for ExtrudeOptions {
    /// A unit-depth, single-step, unbeveled extrusion.
    fn default() -> Self {
        Self {
            depth: 1.0,
            steps: 1,
            curve_segments: DEFAULT_CURVE_SEGMENTS,
            bevel: None,
            crease_angle: DEFAULT_CREASE_ANGLE,
        }
    }
}

impl ExtrudeOptions {
    /// Sets the wall length along `+Z`.
    #[must_use]
    pub const fn with_depth(mut self, depth: f32) -> Self {
        self.depth = depth;
        self
    }

    /// Sets the number of wall rings along the depth.
    #[must_use]
    pub const fn with_steps(mut self, steps: u32) -> Self {
        self.steps = steps;
        self
    }

    /// Sets the chords per curved outline segment.
    #[must_use]
    pub const fn with_curve_segments(mut self, curve_segments: u32) -> Self {
        self.curve_segments = curve_segments;
        self
    }

    /// Adds a beveled rim.
    #[must_use]
    pub const fn with_bevel(mut self, bevel: Bevel) -> Self {
        self.bevel = Some(bevel);
        self
    }

    /// Removes the beveled rim.
    #[must_use]
    pub const fn without_bevel(mut self) -> Self {
        self.bevel = None;
        self
    }

    /// Sets the largest outline corner angle, in radians, that is still shaded smoothly.
    #[must_use]
    pub const fn with_crease_angle(mut self, crease_angle: f32) -> Self {
        self.crease_angle = crease_angle;
        self
    }
}

/// Parameters of a path extrusion ([`ExtrudeGeometry::along`], [`extrude_along_mesh`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SweepOptions {
    /// Cross-sections along the path, sampled at equal arc-length intervals.
    pub steps: u32,
    /// Chords each curved outline segment is flattened into (at most
    /// [`MAX_CURVE_SEGMENTS`](crate::MAX_CURVE_SEGMENTS)).
    pub curve_segments: u32,
    /// Largest outline corner angle, in radians, that is still shaded smoothly.
    pub crease_angle: f32,
    /// Joins the last cross-section to the first into a seamless loop (for paths that end where
    /// they start) instead of capping both ends.
    pub closed: bool,
}

impl Default for SweepOptions {
    /// An open, capped sweep sampled at 64 cross-sections.
    fn default() -> Self {
        Self::new(64)
    }
}

impl SweepOptions {
    /// An open, capped sweep sampled at `steps` cross-sections.
    pub const fn new(steps: u32) -> Self {
        Self {
            steps,
            curve_segments: DEFAULT_CURVE_SEGMENTS,
            crease_angle: DEFAULT_CREASE_ANGLE,
            closed: false,
        }
    }

    /// Sets the number of cross-sections along the path.
    #[must_use]
    pub const fn with_steps(mut self, steps: u32) -> Self {
        self.steps = steps;
        self
    }

    /// Sets the chords per curved outline segment.
    #[must_use]
    pub const fn with_curve_segments(mut self, curve_segments: u32) -> Self {
        self.curve_segments = curve_segments;
        self
    }

    /// Sets the largest outline corner angle, in radians, that is still shaded smoothly.
    #[must_use]
    pub const fn with_crease_angle(mut self, crease_angle: f32) -> Self {
        self.crease_angle = crease_angle;
        self
    }

    /// Joins the sweep into a seamless loop (`true`) or caps both ends (`false`).
    #[must_use]
    pub const fn with_closed(mut self, closed: bool) -> Self {
        self.closed = closed;
        self
    }
}

/// Cosine of a crease angle, falling back to [`DEFAULT_CREASE_ANGLE`] for a non-finite one.
pub(crate) fn crease_cos(crease_angle: f32) -> f32 {
    if crease_angle.is_finite() {
        crease_angle.clamp(0.0, std::f32::consts::PI).cos()
    } else {
        DEFAULT_CREASE_ANGLE.cos()
    }
}

/// Three.js-style extruded solid builder.
#[derive(Clone, Copy, Debug)]
pub struct ExtrudeGeometry;

impl ExtrudeGeometry {
    /// Extrudes `shape` along `+Z` (see [`extrude_mesh`]).
    #[expect(
        clippy::new_ret_no_self,
        reason = "Three.js-style geometry constructor returning the unified Geometry enum"
    )]
    pub fn new(shape: &Shape2D, options: &ExtrudeOptions) -> Geometry {
        Geometry::custom(extrude_mesh(shape, options))
    }

    /// Sweeps `shape` along `path` (see [`extrude_along_mesh`]).
    pub fn along(shape: &Shape2D, path: &dyn Curve<Vec3>, options: &SweepOptions) -> Geometry {
        Geometry::custom(extrude_along_mesh(shape, path, options))
    }
}

/// One cross-section placement of the swept outline.
#[derive(Clone, Copy, Debug)]
struct Layer {
    origin: Vec3,
    /// Axes the shape's `X` and `Y` map onto.
    x: Vec3,
    y: Vec3,
    /// Extrusion axis at this layer (`x × y`).
    z: Vec3,
    /// Outward miter offset applied to the outline.
    inset: f32,
    /// Side-wall normal as `(along the outline normal, along z)`.
    normal: Vec2,
    /// Side-wall `v` texture coordinate.
    v: f32,
}

impl Layer {
    /// A layer in the shape's own `XY` plane at height `z`.
    fn planar(z: f32, inset: f32, normal: Vec2) -> Self {
        Self {
            origin: Vec3::new(0.0, 0.0, z),
            x: Vec3::X,
            y: Vec3::Y,
            z: Vec3::Z,
            inset,
            normal,
            v: 0.0,
        }
    }

    #[inline]
    fn place(&self, point: Vec2) -> Vec3 {
        self.origin + self.x * point.x + self.y * point.y
    }
}

/// A normalized ring with its bevel miters and crease-aware side columns.
struct Ring {
    points: Vec<Vec2>,
    miters: Vec<Vec2>,
    columns: Columns,
}

fn build_rings(points: &ShapePoints, crease_cos: f32) -> Vec<Ring> {
    points
        .rings()
        .map(|ring| Ring {
            points: ring.to_vec(),
            miters: ring_miters(ring),
            columns: polyline_columns(ring, true, crease_cos),
        })
        .collect()
}

/// Side-wall profile of a depth extrusion as normal-continuous strips of layers from the back cap
/// (`z = -thickness`) to the front cap (`z = depth + thickness`).
fn depth_strips(depth: f32, steps: u32, bevel: Option<Bevel>) -> Vec<Vec<Layer>> {
    let wall = |inset: f32| -> Vec<Layer> {
        (0..=steps)
            .map(|s| Layer::planar(depth * s as f32 / steps as f32, inset, Vec2::X))
            .collect()
    };
    let bevel =
        bevel.filter(|b| b.thickness.is_finite() && b.size.is_finite() && b.offset.is_finite());
    let Some(bevel) = bevel.filter(|b| b.segments > 0) else {
        return vec![wall(bevel.map_or(0.0, |b| b.offset))];
    };

    let (thickness, size, offset) = (bevel.thickness.abs(), bevel.size, bevel.offset);
    let wall_inset = offset + size;
    if bevel.segments == 1 {
        let slope = Vec2::new(thickness, size);
        let back = Vec2::new(slope.x, -slope.y).normalize_or(Vec2::X);
        let front = slope.normalize_or(Vec2::X);
        return vec![
            vec![
                Layer::planar(-thickness, offset, back),
                Layer::planar(0.0, wall_inset, back),
            ],
            wall(wall_inset),
            vec![
                Layer::planar(depth, wall_inset, front),
                Layer::planar(depth + thickness, offset, front),
            ],
        ];
    }

    // Rounded bevel: quarter-ellipse arcs flowing tangentially into the straight wall.
    let arc = |i: u32| -> (f32, f32, Vec2) {
        let theta = i as f32 / bevel.segments as f32 * std::f32::consts::FRAC_PI_2;
        let (sin, cos) = theta.sin_cos();
        let normal = Vec2::new(thickness * sin, size * cos).normalize_or(Vec2::X);
        (offset + size * sin, thickness * cos, normal)
    };
    let mut strip = Vec::with_capacity((bevel.segments * 2 + steps + 1) as usize);
    for i in 0..bevel.segments {
        let (inset, drop, normal) = arc(i);
        strip.push(Layer::planar(-drop, inset, Vec2::new(normal.x, -normal.y)));
    }
    strip.extend(wall(wall_inset));
    for i in (0..bevel.segments).rev() {
        let (inset, rise, normal) = arc(i);
        strip.push(Layer::planar(depth + rise, inset, normal));
    }
    vec![strip]
}

/// Assigns `v` along the profile's arc length (`0.0` at the back rim, `1.0` at the front rim).
fn assign_profile_v(strips: &mut [Vec<Layer>]) {
    let profile = |layer: &Layer| Vec2::new(layer.inset, layer.origin.z);
    let mut total = 0.0_f32;
    for strip in strips.iter() {
        for pair in strip.windows(2) {
            total += profile(&pair[0]).distance(profile(&pair[1]));
        }
    }
    let total = total.max(1e-12);
    let mut walked = 0.0_f32;
    for strip in strips.iter_mut() {
        for i in 0..strip.len() {
            if i > 0 {
                walked += profile(&strip[i - 1]).distance(profile(&strip[i]));
            }
            strip[i].v = (walked / total).clamp(0.0, 1.0);
        }
    }
}

/// Vertices of a capped depth extrusion: every column on every layer plus both caps.
fn vertex_count(points: &ShapePoints, rings: &[Ring], strips: &[Vec<Layer>]) -> usize {
    let columns: usize = rings.iter().map(|r| r.columns.columns.len()).sum();
    let rows: usize = strips.iter().map(Vec::len).sum();
    columns * rows + points.point_count() * 2
}

/// Thins an outline whose mesh would have `vertex_count` vertices toward the `u16` budget,
/// assuming vertices scale with outline points. Returns `false` if nothing could be removed.
fn thin_outline(points: &mut ShapePoints, vertex_count: usize) -> bool {
    let before = points.point_count();
    let target = (before as u64 * MAX_MESH_VERTICES as u64 / vertex_count.max(1) as u64) as usize;
    points.decimate_to(target.min(before.saturating_sub(1)));
    points.point_count() < before
}

/// Emits one cap: the triangulated outline placed on `layer`, facing along `+z` (`front`) or
/// `-z`.
fn push_cap(
    vertices: &mut Vec<Vertex>,
    indices: &mut Vec<u32>,
    rings: &[Ring],
    triangles: &[[u32; 3]],
    layer: &Layer,
    front: bool,
) {
    let inset_points: Vec<Vec2> = rings
        .iter()
        .flat_map(|ring| {
            ring.points
                .iter()
                .zip(&ring.miters)
                .map(|(&p, &m)| p + m * layer.inset)
        })
        .collect();
    let Some(&first) = inset_points.first() else {
        return;
    };
    let (min, max) = inset_points
        .iter()
        .fold((first, first), |(lo, hi), &p| (lo.min(p), hi.max(p)));

    let base = vertices.len() as u32;
    let normal = if front { layer.z } else { -layer.z };
    for &p in &inset_points {
        let mut uv = unit_uv(p, min, max);
        if !front {
            // Mirror so textures read correctly when the back cap is viewed from behind.
            uv[0] = 1.0 - uv[0];
        }
        vertices.push(Vertex::new(layer.place(p).into(), normal.into(), uv));
    }
    for &[a, b, c] in triangles {
        if front {
            indices.extend_from_slice(&[base + a, base + b, base + c]);
        } else {
            indices.extend_from_slice(&[base + a, base + c, base + b]);
        }
    }
}

/// Emits the side walls: every ring's columns instanced on every layer of every strip.
fn push_walls(
    vertices: &mut Vec<Vertex>,
    indices: &mut Vec<u32>,
    rings: &[Ring],
    strips: &[Vec<Layer>],
) {
    for strip in strips {
        for ring in rings {
            let base = vertices.len() as u32;
            let stride = ring.columns.columns.len() as u32;
            for layer in strip {
                for column in &ring.columns.columns {
                    let point = ring.points[column.point] + ring.miters[column.point] * layer.inset;
                    let outward = layer.x * column.normal.x + layer.y * column.normal.y;
                    let normal = (outward * layer.normal.x + layer.z * layer.normal.y)
                        .normalize_or(outward.normalize_or(Vec3::Z));
                    vertices.push(Vertex::new(
                        layer.place(point).into(),
                        normal.into(),
                        [column.u, layer.v],
                    ));
                }
            }
            for row in 0..strip.len().saturating_sub(1) as u32 {
                for &[start, end] in &ring.columns.edges {
                    let a = base + row * stride + start;
                    let b = base + row * stride + end;
                    let c = base + (row + 1) * stride + end;
                    let d = base + (row + 1) * stride + start;
                    indices.extend_from_slice(&[a, b, c, a, c, d]);
                }
            }
        }
    }
}

/// Extrudes `shape` along `+Z` into a closed solid: side walls from `z = 0` to
/// `z = options.depth`, capped front and back, with an optional beveled rim extending both caps
/// by the bevel thickness.
///
/// Faces wind counter-clockwise seen from outside. The mesh is watertight when the shape is
/// well-formed: an outline that does not cross itself, with holes strictly inside it that touch
/// neither the outline nor each other, and a bevel within the limits described on [`Bevel`].
/// Other shapes still extrude, with open or doubled edges where the rings meet.
///
/// Caps map their bounding box to `0..=1` UVs; side walls run `u` around each outline's
/// perimeter and `v` from the back rim to the front rim.
///
/// The vertex count has to fit `u16` indices, so an over-large request loses resolution in this
/// order: wall steps, bevel segments, and then the outline itself. There, every ring keeps every
/// other point while the contour holds most of the points. Otherwise the contour is left alone
/// and the holes lose detail and then, smallest first, are dropped, so a plate with thousands of
/// holes loses holes, not the shape of its rim. Only an empty shape yields an empty mesh.
pub fn extrude_mesh(shape: &Shape2D, options: &ExtrudeOptions) -> MeshData {
    let mut points = shape.extract_points(options.curve_segments);
    if points.is_empty() {
        return MeshData::default();
    }
    let depth = if options.depth.is_finite() {
        options.depth.abs().max(1e-5)
    } else {
        1e-5
    };
    let crease_cos = crease_cos(options.crease_angle);
    let mut steps = options.steps.clamp(1, 1024);
    let mut bevel = options.bevel.map(|b| b.with_segments(b.segments.min(64)));

    let (rings, mut strips) = loop {
        let rings = build_rings(&points, crease_cos);
        let strips = depth_strips(depth, steps, bevel);
        let count = vertex_count(&points, &rings, &strips);
        if count <= MAX_MESH_VERTICES {
            break (rings, strips);
        }
        // Trade resolution for the `u16` index budget: wall rings, then bevel rings, then outline.
        if steps > 1 {
            steps /= 2;
        } else if let Some(b) = bevel.filter(|b| b.segments > 1) {
            bevel = Some(b.with_segments(b.segments / 2));
        } else if !thin_outline(&mut points, count) {
            return MeshData::default();
        }
    };
    assign_profile_v(&mut strips);

    let triangles = points.triangulate();
    let mut vertices = Vec::with_capacity(vertex_count(&points, &rings, &strips));
    let mut indices = Vec::new();
    if let (Some(back), Some(front)) = (
        strips.first().and_then(|s| s.first()),
        strips.last().and_then(|s| s.last()),
    ) {
        push_cap(&mut vertices, &mut indices, &rings, &triangles, back, false);
        push_cap(&mut vertices, &mut indices, &rings, &triangles, front, true);
    }
    push_walls(&mut vertices, &mut indices, &rings, &strips);
    finish_mesh(vertices, &indices)
}

/// Sweeps `shape` along `path` on twist-free parallel-transport frames, sampling the path at
/// `options.steps` equal arc-length intervals.
///
/// The shape's `X` axis follows each frame's normal and its `Y` axis the binormal. An open path
/// is capped at both ends; with [`SweepOptions::closed`] the last cross-section joins the first
/// into a seamless loop. Either way faces wind outward, and the mesh is watertight for a
/// well-formed shape (see [`extrude_mesh`]) on a path gentle enough that neighboring
/// cross-sections do not run into each other.
///
/// An over-large request loses resolution to fit `u16` indices: path steps first, then outline
/// detail or the smallest holes, as for [`extrude_mesh`].
pub fn extrude_along_mesh(
    shape: &Shape2D,
    path: &dyn Curve<Vec3>,
    options: &SweepOptions,
) -> MeshData {
    let closed = options.closed;
    let mut points = shape.extract_points(options.curve_segments);
    if points.is_empty() {
        return MeshData::default();
    }
    let crease_cos = crease_cos(options.crease_angle);
    let min_steps = if closed { 3 } else { 1 };
    let mut steps = options.steps.clamp(min_steps, 4096);

    let rings = loop {
        let rings = build_rings(&points, crease_cos);
        let columns: usize = rings.iter().map(|r| r.columns.columns.len()).sum();
        let caps = if closed { 0 } else { points.point_count() * 2 };
        let count = columns * (steps as usize + 1) + caps;
        if count <= MAX_MESH_VERTICES {
            break rings;
        }
        if steps > min_steps.max(8) {
            steps = (steps / 2).max(min_steps);
        } else if !thin_outline(&mut points, count) {
            return MeshData::default();
        }
    };

    let frames = CurveFrames::compute(path, steps, closed);
    let strip: Vec<Layer> = (0..frames.len())
        .map(|i| Layer {
            origin: frames.points[i],
            x: frames.normals[i],
            y: frames.binormals[i],
            z: frames.tangents[i],
            inset: 0.0,
            normal: Vec2::X,
            v: i as f32 / steps as f32,
        })
        .collect();

    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    if !closed && let (Some(back), Some(front)) = (strip.first(), strip.last()) {
        let triangles = points.triangulate();
        push_cap(&mut vertices, &mut indices, &rings, &triangles, back, false);
        push_cap(&mut vertices, &mut indices, &rings, &triangles, front, true);
    }
    push_walls(&mut vertices, &mut indices, &rings, &[strip]);
    finish_mesh(vertices, &indices)
}

#[cfg(test)]
mod tests;
