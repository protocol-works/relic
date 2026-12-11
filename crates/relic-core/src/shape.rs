//! 2D vector paths and filled shapes ([`Path2D`], [`Shape2D`]) with hole-aware ear-clipping
//! triangulation ([`ShapePoints`], [`triangulate_polygon`]) and the flat [`ShapeGeometry`]
//! (`THREE.Path`, `THREE.Shape`, and `THREE.ShapeGeometry` parity).
//!
//! Shapes live in the `XY` plane with `+Y` up. A [`Shape2D`] is an outer outline plus any number
//! of interior holes; it is the cross-section consumed by [`crate::ExtrudeGeometry`].
//!
//! ```
//! use relic_core::{Path2D, Shape2D, shape_mesh};
//! use glam::Vec2;
//!
//! // A 2 × 2 plate with a round hole punched through its center.
//! let plate = Shape2D::rect(2.0, 2.0).with_hole(Path2D::circle(Vec2::ZERO, 0.5));
//! let mesh = shape_mesh(&plate, 16);
//!
//! let area: f32 = mesh
//!     .indices
//!     .chunks_exact(3)
//!     .map(|t| {
//!         let [a, b, c] = [t[0], t[1], t[2]].map(|i| glam::Vec3::from(mesh.vertices[i as usize].pos));
//!         (b - a).cross(c - a).length() * 0.5
//!     })
//!     .sum();
//! assert!((area - (4.0 - std::f32::consts::PI * 0.25)).abs() < 0.02);
//! ```

pub(crate) mod columns;
mod nesting;
mod triangulate;

use std::f32::consts::{FRAC_PI_2, PI, TAU};

use glam::Vec2;

use crate::assets::MAX_SUBMESH_VERTICES;
use crate::curve::{
    CatmullRomCurve2, CubicBezierCurve2, Curve, CurvePath, EllipseCurve, LineCurve2,
    QuadraticBezierCurve2, nearly_equal,
};
use crate::geometry::{Geometry, MeshData, Vertex};

pub use nesting::FillRule;
pub use triangulate::triangulate_polygon;

/// Default number of chords each curved segment is flattened into (`THREE` `curveSegments`).
pub const DEFAULT_CURVE_SEGMENTS: u32 = 12;

/// Most chords a curved segment is flattened into; larger `curve_segments` requests are clamped.
pub const MAX_CURVE_SEGMENTS: u32 = 1024;

/// Most corners [`Shape2D::regular_polygon`] and [`Shape2D::star`] generate.
const MAX_POLYGON_CORNERS: u32 = MAX_MESH_VERTICES as u32;

/// Largest vertex count the shape builders emit into one [`MeshData`] with `u16` indices.
pub(crate) const MAX_MESH_VERTICES: usize = MAX_SUBMESH_VERTICES;

/// Assembles a [`MeshData`] from `u32`-indexed triangles, yielding an empty mesh if the vertex
/// count does not fit `u16` indices (builders budget their resolution so this never triggers).
pub(crate) fn finish_mesh(vertices: Vec<Vertex>, indices: &[u32]) -> MeshData {
    if vertices.len() > MAX_MESH_VERTICES {
        return MeshData::default();
    }
    let indices = indices.iter().map(|&i| i as u16).collect();
    MeshData::new(vertices, indices)
}

/// A connected 2D outline built with pen-style commands (`THREE.Path`).
///
/// ```
/// use relic_core::Path2D;
/// use glam::Vec2;
///
/// let teardrop = Path2D::new()
///     .move_to(Vec2::new(0.0, 1.0))
///     .cubic_to(Vec2::new(1.2, -0.2), Vec2::new(0.6, -1.0), Vec2::new(0.0, -1.0))
///     .cubic_to(Vec2::new(-0.6, -1.0), Vec2::new(-1.2, -0.2), Vec2::new(0.0, 1.0));
/// assert!(teardrop.is_closed());
/// ```
#[derive(Clone, Debug, Default)]
pub struct Path2D {
    path: CurvePath<Vec2>,
    cursor: Vec2,
}

impl Path2D {
    /// An empty path with its pen at the origin.
    pub fn new() -> Self {
        Self::default()
    }

    /// A polyline through `points` in order (not closed automatically).
    pub fn from_points(points: &[Vec2]) -> Self {
        let mut iter = points.iter().copied();
        let Some(first) = iter.next() else {
            return Self::new();
        };
        iter.fold(Self::new().move_to(first), Self::line_to)
    }

    /// A full counter-clockwise circle of `radius` around `center`.
    pub fn circle(center: Vec2, radius: f32) -> Self {
        Self::new().arc(center, radius, 0.0, TAU, false)
    }

    /// A counter-clockwise axis-aligned rectangle of `size` centered on `center`.
    pub fn rect(center: Vec2, size: Vec2) -> Self {
        let half = size.abs() * 0.5;
        Self::from_points(&[
            center + Vec2::new(-half.x, -half.y),
            center + Vec2::new(half.x, -half.y),
            center + Vec2::new(half.x, half.y),
            center + Vec2::new(-half.x, half.y),
        ])
        .close()
    }

    /// Places the pen at `point` to start the outline.
    ///
    /// A path is one connected outline, so the pen cannot be lifted once something is drawn:
    /// from then on `move_to` draws a straight segment to `point`, exactly like
    /// [`Self::line_to`]. Build one path per outline instead (holes go through
    /// [`Shape2D::with_hole`]).
    #[must_use]
    pub fn move_to(mut self, point: Vec2) -> Self {
        if self.path.is_empty() {
            self.cursor = point;
            self
        } else {
            self.line_to(point)
        }
    }

    /// Draws a straight segment from the pen to `point`.
    #[must_use]
    pub fn line_to(mut self, point: Vec2) -> Self {
        self.path.push(LineCurve2::new(self.cursor, point));
        self.cursor = point;
        self
    }

    /// Draws a quadratic Bézier from the pen to `point` with one `control` point.
    #[must_use]
    pub fn quadratic_to(mut self, control: Vec2, point: Vec2) -> Self {
        self.path
            .push(QuadraticBezierCurve2::new(self.cursor, control, point));
        self.cursor = point;
        self
    }

    /// Draws a cubic Bézier from the pen to `point` with two control points.
    #[must_use]
    pub fn cubic_to(mut self, control1: Vec2, control2: Vec2, point: Vec2) -> Self {
        self.path.push(CubicBezierCurve2::new(
            self.cursor,
            control1,
            control2,
            point,
        ));
        self.cursor = point;
        self
    }

    /// Draws a smooth centripetal Catmull-Rom spline from the pen through every one of `points`.
    #[must_use]
    pub fn spline_through(mut self, points: &[Vec2]) -> Self {
        let Some(&last) = points.last() else {
            return self;
        };
        let mut control = Vec::with_capacity(points.len() + 1);
        control.push(self.cursor);
        control.extend_from_slice(points);
        self.path.push(CatmullRomCurve2::new(control));
        self.cursor = last;
        self
    }

    /// Draws a circular arc of `radius` around `center` from `start_angle` to `end_angle`
    /// (radians from `+X`), first joining the pen to the arc's start with a straight segment.
    #[must_use]
    pub fn arc(
        self,
        center: Vec2,
        radius: f32,
        start_angle: f32,
        end_angle: f32,
        clockwise: bool,
    ) -> Self {
        self.ellipse(EllipseCurve::arc(
            center,
            radius,
            start_angle,
            end_angle,
            clockwise,
        ))
    }

    /// Draws an elliptical arc, first joining the pen to the arc's start with a straight segment.
    #[must_use]
    pub fn ellipse(mut self, arc: EllipseCurve) -> Self {
        let first = arc.point(0.0);
        if !self.path.is_empty() && !nearly_equal(first, self.cursor) {
            self = self.line_to(first);
        }
        self.cursor = arc.point(1.0);
        self.path.push(arc);
        self
    }

    /// Appends an arbitrary planar curve, leaving the pen at its end point.
    #[must_use]
    pub fn curve(mut self, curve: impl Curve<Vec2> + 'static) -> Self {
        self.cursor = curve.point(1.0);
        self.path.push(curve);
        self
    }

    /// Draws a straight segment back to the first point unless the outline is already closed.
    #[must_use]
    pub fn close(mut self) -> Self {
        self.path.close();
        if let Some(start) = self.path.start() {
            self.cursor = start;
        }
        self
    }

    /// Current pen position.
    #[inline]
    pub fn cursor(&self) -> Vec2 {
        self.cursor
    }

    /// Whether nothing has been drawn yet.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.path.is_empty()
    }

    /// Whether the outline ends where it started.
    #[inline]
    pub fn is_closed(&self) -> bool {
        self.path.is_closed()
    }

    /// The underlying chain of curve segments.
    #[inline]
    pub fn curve_path(&self) -> &CurvePath<Vec2> {
        &self.path
    }

    /// Flattens the outline into a polyline with `curve_segments` chords per curved segment
    /// (clamped to [`MAX_CURVE_SEGMENTS`]).
    pub fn flatten(&self, curve_segments: u32) -> Vec<Vec2> {
        self.path.points(curve_segments.min(MAX_CURVE_SEGMENTS))
    }
}

impl Curve<Vec2> for Path2D {
    #[inline]
    fn point(&self, t: f32) -> Vec2 {
        self.path.point(t)
    }

    #[inline]
    fn tangent(&self, t: f32) -> Vec2 {
        self.path.tangent(t)
    }

    #[inline]
    fn resolution(&self, divisions: u32) -> u32 {
        self.path.resolution(divisions)
    }

    #[inline]
    fn points(&self, divisions: u32) -> Vec<Vec2> {
        self.path.points(divisions)
    }

    #[inline]
    fn length(&self) -> f32 {
        self.path.total_length()
    }

    #[inline]
    fn point_at(&self, u: f32) -> Vec2 {
        self.path.point(u)
    }

    #[inline]
    fn tangent_at(&self, u: f32) -> Vec2 {
        self.path.tangent(u)
    }

    #[inline]
    fn spaced_points(&self, divisions: u32) -> Vec<Vec2> {
        self.path.spaced_points(divisions)
    }
}

/// A filled planar region: one outer outline minus any number of holes (`THREE.Shape`).
///
/// Outlines are closed implicitly and may be wound in either direction; [`Self::extract_points`]
/// normalizes them.
#[derive(Clone, Debug, Default)]
pub struct Shape2D {
    outline: Path2D,
    holes: Vec<Path2D>,
}

impl Shape2D {
    /// A solid shape bounded by `outline`.
    pub fn new(outline: Path2D) -> Self {
        Self {
            outline,
            holes: Vec::new(),
        }
    }

    /// A solid polygon through `points`.
    pub fn from_points(points: &[Vec2]) -> Self {
        Self::new(Path2D::from_points(points))
    }

    /// Groups loose closed contours — glyph outlines, imported vector art — into filled shapes
    /// with holes, as decided by `rule`. Degenerate contours are dropped and shapes are
    /// returned largest outline first.
    ///
    /// ```
    /// use relic_core::{FillRule, Path2D, Shape2D};
    /// use glam::Vec2;
    ///
    /// // A ring with a dot floating in its middle: two solids, one hole.
    /// let shapes = Shape2D::from_contours(
    ///     [
    ///         Path2D::circle(Vec2::ZERO, 0.2),
    ///         Path2D::circle(Vec2::ZERO, 1.0),
    ///         Path2D::circle(Vec2::ZERO, 0.6),
    ///     ],
    ///     FillRule::EvenOdd,
    /// );
    /// assert_eq!(shapes.len(), 2);
    /// assert_eq!(shapes[0].holes().len(), 1);
    /// assert!(shapes[1].holes().is_empty());
    /// ```
    pub fn from_contours(contours: impl IntoIterator<Item = Path2D>, rule: FillRule) -> Vec<Self> {
        nesting::group_contours(contours, rule)
    }

    /// An axis-aligned `width × height` rectangle centered on the origin.
    pub fn rect(width: f32, height: f32) -> Self {
        Self::new(Path2D::rect(Vec2::ZERO, Vec2::new(width, height)))
    }

    /// A `width × height` rectangle centered on the origin with quarter-circle corners of
    /// `radius` (clamped to half the shorter side).
    pub fn rounded_rect(width: f32, height: f32, radius: f32) -> Self {
        let hw = width.abs() * 0.5;
        let hh = height.abs() * 0.5;
        let r = radius.abs().min(hw).min(hh);
        if r <= 1e-6 {
            return Self::rect(width, height);
        }
        let outline = Path2D::new()
            .move_to(Vec2::new(-hw + r, -hh))
            .line_to(Vec2::new(hw - r, -hh))
            .arc(Vec2::new(hw - r, -hh + r), r, -FRAC_PI_2, 0.0, false)
            .line_to(Vec2::new(hw, hh - r))
            .arc(Vec2::new(hw - r, hh - r), r, 0.0, FRAC_PI_2, false)
            .line_to(Vec2::new(-hw + r, hh))
            .arc(Vec2::new(-hw + r, hh - r), r, FRAC_PI_2, PI, false)
            .line_to(Vec2::new(-hw, -hh + r))
            .arc(Vec2::new(-hw + r, -hh + r), r, PI, PI + FRAC_PI_2, false);
        Self::new(outline)
    }

    /// A disc of `radius` centered on the origin.
    pub fn circle(radius: f32) -> Self {
        Self::new(Path2D::circle(Vec2::ZERO, radius.abs()))
    }

    /// An axis-aligned ellipse with radii `rx` and `ry` centered on the origin.
    pub fn ellipse(rx: f32, ry: f32) -> Self {
        Self::new(Path2D::new().ellipse(EllipseCurve::new(
            Vec2::ZERO,
            Vec2::new(rx.abs(), ry.abs()),
            0.0,
            TAU,
            false,
        )))
    }

    /// A regular polygon with `sides` corners (clamped to `3..=65_535`) on a circle of `radius`,
    /// first corner on `+Y`.
    pub fn regular_polygon(radius: f32, sides: u32) -> Self {
        let sides = sides.clamp(3, MAX_POLYGON_CORNERS);
        let points: Vec<Vec2> = (0..sides)
            .map(|i| {
                let angle = FRAC_PI_2 + i as f32 / sides as f32 * TAU;
                Vec2::from_angle(angle) * radius.abs()
            })
            .collect();
        Self::from_points(&points)
    }

    /// A star with `points` tips (clamped to `3..=32_767`) on `outer_radius` and inner corners on
    /// `inner_radius`, first tip on `+Y`.
    pub fn star(outer_radius: f32, inner_radius: f32, points: u32) -> Self {
        let tips = points.clamp(3, MAX_POLYGON_CORNERS / 2);
        let corners: Vec<Vec2> = (0..tips * 2)
            .map(|i| {
                let angle = FRAC_PI_2 + i as f32 / (tips * 2) as f32 * TAU;
                let radius = if i % 2 == 0 {
                    outer_radius
                } else {
                    inner_radius
                };
                Vec2::from_angle(angle) * radius.abs()
            })
            .collect();
        Self::from_points(&corners)
    }

    /// Punches `hole` out of the shape.
    #[must_use]
    pub fn with_hole(mut self, hole: Path2D) -> Self {
        self.holes.push(hole);
        self
    }

    /// Punches `hole` out of the shape in place.
    pub fn add_hole(&mut self, hole: Path2D) {
        self.holes.push(hole);
    }

    /// The outer outline.
    #[inline]
    pub fn outline(&self) -> &Path2D {
        &self.outline
    }

    /// The interior holes.
    #[inline]
    pub fn holes(&self) -> &[Path2D] {
        &self.holes
    }

    /// Flattens the outline and holes into normalized polygon rings with `curve_segments` chords
    /// per curved segment (clamped to [`MAX_CURVE_SEGMENTS`]).
    pub fn extract_points(&self, curve_segments: u32) -> ShapePoints {
        ShapePoints::new(
            self.outline.flatten(curve_segments),
            self.holes
                .iter()
                .map(|hole| hole.flatten(curve_segments))
                .collect(),
        )
    }
}

impl From<Path2D> for Shape2D {
    fn from(outline: Path2D) -> Self {
        Self::new(outline)
    }
}

/// Normalized polygon rings of a flattened [`Shape2D`].
///
/// Invariants established by [`Self::new`]: every ring has at least three distinct points with
/// no repeated closing point, the outer contour winds counter-clockwise, and holes wind
/// clockwise. A degenerate contour yields an empty value.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ShapePoints {
    contour: Vec<Vec2>,
    holes: Vec<Vec<Vec2>>,
}

impl ShapePoints {
    /// Normalizes raw polygon rings (either winding, optionally repeating their first point).
    pub fn new(contour: Vec<Vec2>, holes: Vec<Vec<Vec2>>) -> Self {
        let Some(contour) = clean_ring(contour, true) else {
            return Self::default();
        };
        let holes = holes
            .into_iter()
            .filter_map(|hole| clean_ring(hole, false))
            .collect();
        Self { contour, holes }
    }

    /// The counter-clockwise outer contour.
    #[inline]
    pub fn contour(&self) -> &[Vec2] {
        &self.contour
    }

    /// The clockwise hole rings.
    #[inline]
    pub fn holes(&self) -> &[Vec<Vec2>] {
        &self.holes
    }

    /// The contour followed by every hole.
    pub fn rings(&self) -> impl Iterator<Item = &[Vec2]> {
        std::iter::once(self.contour.as_slice()).chain(self.holes.iter().map(Vec::as_slice))
    }

    /// Whether the shape has no area.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.contour.is_empty()
    }

    /// Total number of points across the contour and all holes.
    pub fn point_count(&self) -> usize {
        self.contour.len() + self.holes.iter().map(Vec::len).sum::<usize>()
    }

    /// Every point in triangulation order: the contour followed by each hole.
    pub fn flattened(&self) -> Vec<Vec2> {
        let mut out = Vec::with_capacity(self.point_count());
        for ring in self.rings() {
            out.extend_from_slice(ring);
        }
        out
    }

    /// Enclosed area: the contour's area minus the area of every hole.
    pub fn area(&self) -> f32 {
        self.rings().map(ring_signed_area).sum::<f64>() as f32
    }

    /// Axis-aligned `(min, max)` corners of the contour (`None` when empty).
    pub fn bounds(&self) -> Option<(Vec2, Vec2)> {
        let first = *self.contour.first()?;
        Some(
            self.contour
                .iter()
                .fold((first, first), |(lo, hi), &p| (lo.min(p), hi.max(p))),
        )
    }

    /// Triangulates the region into counter-clockwise triangles indexing [`Self::flattened`].
    ///
    /// See [`triangulate_polygon`] for the cost on large outlines and the handling of rings that
    /// touch or cross.
    pub fn triangulate(&self) -> Vec<[u32; 3]> {
        triangulate_polygon(&self.contour, &self.holes)
    }

    /// Reduces the rings until at most `max_points` points remain.
    ///
    /// Each step sheds points where they are. While the contour holds at least half of them,
    /// every ring of six or more points keeps every other point: the outline is detailed, and
    /// halving that detail barely moves it. Otherwise the points are in the holes, and the
    /// contour is left alone so that no hole ends up outside a coarsened rim: the holes of six
    /// or more points are thinned while they hold at least half of the hole points, and once
    /// the holes are mostly too small to thin, the smallest one is dropped. The contour itself
    /// always survives, so only a `max_points` below its minimal form is missed.
    pub(crate) fn decimate_to(&mut self, max_points: usize) {
        fn halve(ring: &mut Vec<Vec2>) -> bool {
            if ring.len() < 6 {
                return false;
            }
            let mut keep = false;
            ring.retain(|_| {
                keep = !keep;
                keep
            });
            true
        }

        let mut holes_sorted = false;
        loop {
            let total = self.point_count();
            if total <= max_points {
                break;
            }
            let in_holes = total - self.contour.len();
            let in_thinnable_holes: usize = self
                .holes
                .iter()
                .map(Vec::len)
                .filter(|&len| len >= 6)
                .sum();
            if self.contour.len() >= in_holes && halve(&mut self.contour) {
                self.holes.iter_mut().for_each(|hole| {
                    halve(hole);
                });
            } else if in_thinnable_holes > 0 && in_thinnable_holes * 2 >= in_holes {
                self.holes.iter_mut().for_each(|hole| {
                    halve(hole);
                });
            } else {
                if !holes_sorted {
                    // Largest first, so the smallest is the cheapest to remove.
                    self.holes.sort_by(|a, b| {
                        ring_signed_area(b)
                            .abs()
                            .total_cmp(&ring_signed_area(a).abs())
                    });
                    holes_sorted = true;
                }
                if self.holes.pop().is_none() {
                    break;
                }
            }
        }
    }
}

/// Signed area of a ring (positive when counter-clockwise).
fn ring_signed_area(ring: &[Vec2]) -> f64 {
    let Some(mut prev) = ring.last().copied() else {
        return 0.0;
    };
    let mut sum = 0.0_f64;
    for &p in ring {
        sum += f64::from(prev.x) * f64::from(p.y) - f64::from(p.x) * f64::from(prev.y);
        prev = p;
    }
    sum * 0.5
}

/// Drops non-finite, repeated, and closing-duplicate points, then orients the ring.
fn clean_ring(points: Vec<Vec2>, counter_clockwise: bool) -> Option<Vec<Vec2>> {
    let mut ring: Vec<Vec2> = Vec::with_capacity(points.len());
    for p in points {
        if p.is_finite() && ring.last().is_none_or(|&last| !nearly_equal(last, p)) {
            ring.push(p);
        }
    }
    while ring.len() > 1 && nearly_equal(ring[0], ring[ring.len() - 1]) {
        ring.pop();
    }
    if ring.len() < 3 {
        return None;
    }
    let area = ring_signed_area(&ring);
    if area.abs() <= f64::from(f32::EPSILON) * 1e-3 {
        return None;
    }
    if (area > 0.0) != counter_clockwise {
        ring.reverse();
    }
    Some(ring)
}

/// Maps `point` into the `0.0..=1.0` square spanned by `min..=max`.
pub(crate) fn unit_uv(point: Vec2, min: Vec2, max: Vec2) -> [f32; 2] {
    let size = (max - min).max(Vec2::splat(1e-12));
    let uv = ((point - min) / size).clamp(Vec2::ZERO, Vec2::ONE);
    [uv.x, uv.y]
}

/// Builds a flat, single-sided triangulated mesh of `shape` in the `XY` plane facing `+Z`, with
/// UVs spanning the shape's bounding box.
///
/// An outline of more than 65,535 points is reduced to fit `u16` indices: every ring keeps
/// every other point while the contour holds most of the points; otherwise the contour is left
/// alone and the holes lose detail and then, smallest first, are dropped. Only an empty shape
/// yields an empty mesh.
pub fn shape_mesh(shape: &Shape2D, curve_segments: u32) -> MeshData {
    let mut points = shape.extract_points(curve_segments);
    points.decimate_to(MAX_MESH_VERTICES);
    let Some((min, max)) = points.bounds() else {
        return MeshData::default();
    };
    let vertices = points
        .flattened()
        .into_iter()
        .map(|p| Vertex::new([p.x, p.y, 0.0], [0.0, 0.0, 1.0], unit_uv(p, min, max)))
        .collect();
    let indices: Vec<u32> = points.triangulate().into_iter().flatten().collect();
    finish_mesh(vertices, &indices)
}

/// Three.js-style flat shape geometry builder (`ShapeGeometry::new(&shape, curve_segments)`).
#[derive(Clone, Copy, Debug)]
pub struct ShapeGeometry;

impl ShapeGeometry {
    /// A flat, single-sided triangulation of `shape` in the `XY` plane facing `+Z`.
    ///
    /// Pair it with a double-sided material to see it from behind, or use
    /// [`crate::ExtrudeGeometry`] for a closed solid.
    #[expect(
        clippy::new_ret_no_self,
        reason = "Three.js-style geometry constructor returning the unified Geometry enum"
    )]
    pub fn new(shape: &Shape2D, curve_segments: u32) -> Geometry {
        Geometry::custom(shape_mesh(shape, curve_segments))
    }
}

#[cfg(test)]
mod fallback_tests;
#[cfg(test)]
mod tests;
