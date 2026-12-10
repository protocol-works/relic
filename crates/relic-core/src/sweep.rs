//! Swept surfaces of revolution and translation: [`TubeGeometry`] (a circular cross-section
//! carried along any space curve on parallel-transport frames) and [`LatheGeometry`] (a 2D
//! profile revolved around `+Y`) — `THREE.TubeGeometry` / `THREE.LatheGeometry` parity.
//!
//! ```
//! use relic_core::{
//!     CatmullRomCurve3, LatheGeometry, LatheOptions, Mesh, StandardMaterial, TubeGeometry,
//!     TubeOptions,
//! };
//! use glam::{Vec2, Vec3};
//!
//! // A closed, seamless knot of pipe.
//! let knot = CatmullRomCurve3::new(vec![
//!     Vec3::new(1.0, 0.0, 0.0),
//!     Vec3::new(0.0, 0.6, 1.0),
//!     Vec3::new(-1.0, 0.0, 0.0),
//!     Vec3::new(0.0, -0.6, -1.0),
//! ])
//! .with_closed(true);
//! let options = TubeOptions::new(0.12)
//!     .with_tubular_segments(96)
//!     .with_radial_segments(12)
//!     .with_closed(true);
//! let pipe = Mesh::new(TubeGeometry::new(&knot, &options), StandardMaterial::gold());
//!
//! // A goblet profile as (radius, height) pairs from the bottom up.
//! let goblet = LatheGeometry::new(
//!     &[
//!         Vec2::new(0.0, 0.0),
//!         Vec2::new(0.5, 0.0),
//!         Vec2::new(0.08, 0.15),
//!         Vec2::new(0.08, 0.7),
//!         Vec2::new(0.45, 1.2),
//!         Vec2::new(0.0, 1.2),
//!     ],
//!     &LatheOptions::new(48),
//! );
//! assert!(pipe.geometry.local_aabb().is_some() && goblet.local_aabb().is_some());
//! ```

use std::f32::consts::TAU;

use glam::{Vec2, Vec3};

use crate::curve::{Curve, CurveFrames, nearly_equal};
use crate::extrude::{DEFAULT_CREASE_ANGLE, crease_cos};
use crate::geometry::{Geometry, MeshData, Vertex};
use crate::shape::columns::polyline_columns;
use crate::shape::{MAX_MESH_VERTICES, finish_mesh};

/// Parameters of a [`TubeGeometry`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TubeOptions {
    /// Rings along the path, sampled at equal arc-length intervals.
    pub tubular_segments: u32,
    /// Radius of the circular cross-section (its sign is ignored; a non-finite radius falls
    /// back to `1.0`).
    pub radius: f32,
    /// Sides around the tube.
    pub radial_segments: u32,
    /// Joins the last ring to the first into a seamless loop (for paths that end where they
    /// start).
    pub closed: bool,
    /// Seals an open tube with flat end discs so it is a closed solid (ignored when `closed`).
    pub capped: bool,
}

impl Default for TubeOptions {
    /// Three.js' defaults: 64 rings of 8 sides at radius `1.0`, open and capped.
    fn default() -> Self {
        Self::new(1.0)
    }
}

impl TubeOptions {
    /// An open, capped tube of `radius` with 64 rings of 8 sides.
    pub const fn new(radius: f32) -> Self {
        Self {
            tubular_segments: 64,
            radius,
            radial_segments: 8,
            closed: false,
            capped: true,
        }
    }

    /// Sets the number of rings along the path.
    #[must_use]
    pub const fn with_tubular_segments(mut self, tubular_segments: u32) -> Self {
        self.tubular_segments = tubular_segments;
        self
    }

    /// Sets the radius of the cross-section.
    #[must_use]
    pub const fn with_radius(mut self, radius: f32) -> Self {
        self.radius = radius;
        self
    }

    /// Sets the number of sides around the tube.
    #[must_use]
    pub const fn with_radial_segments(mut self, radial_segments: u32) -> Self {
        self.radial_segments = radial_segments;
        self
    }

    /// Joins the tube into a seamless loop (`true`) or leaves it open-ended (`false`).
    #[must_use]
    pub const fn with_closed(mut self, closed: bool) -> Self {
        self.closed = closed;
        self
    }

    /// Seals the ends of an open tube with flat discs (`true`), or leaves a hollow pipe to pair
    /// with a double-sided material (`false`).
    #[must_use]
    pub const fn with_capped(mut self, capped: bool) -> Self {
        self.capped = capped;
        self
    }
}

/// Three.js-style tube geometry builder.
#[derive(Clone, Copy, Debug)]
pub struct TubeGeometry;

impl TubeGeometry {
    /// A tube swept along `path` (see [`tube_mesh`]).
    #[expect(
        clippy::new_ret_no_self,
        reason = "Three.js-style geometry constructor returning the unified Geometry enum"
    )]
    pub fn new(path: &dyn Curve<Vec3>, options: &TubeOptions) -> Geometry {
        Geometry::custom(tube_mesh(path, options))
    }
}

/// Builds a tube swept along `path` on twist-free parallel-transport frames ([`CurveFrames`]).
///
/// Ring and side counts are clamped so the vertex count fits in `u16`. A closed or capped tube
/// is a watertight solid; an open, uncapped one is a hollow pipe. UVs run `u` along the path and
/// `v` around the tube.
pub fn tube_mesh(path: &dyn Curve<Vec3>, options: &TubeOptions) -> MeshData {
    let TubeOptions {
        tubular_segments,
        radius,
        radial_segments,
        closed,
        capped,
    } = *options;
    let radius = if radius.is_finite() {
        radius.abs().max(1e-5)
    } else {
        1.0
    };
    let radial = radial_segments.clamp(3, 250);
    let capped = capped && !closed;
    let cap_vertices = if capped { 2 * (radial + 2) } else { 0 };
    let max_tubular = (MAX_MESH_VERTICES as u32 - cap_vertices) / (radial + 1) - 1;
    let tubular = tubular_segments.clamp(if closed { 3 } else { 1 }, max_tubular);

    let frames = CurveFrames::compute(path, tubular, closed);
    let stride = radial + 1;
    let mut vertices = Vec::with_capacity((stride * (tubular + 1) + cap_vertices) as usize);
    let mut indices = Vec::with_capacity((radial * tubular * 6 + cap_vertices * 3) as usize);

    // Unit offset of side `j` within frame `i`; side `radial` repeats side `0` to close the seam.
    let spoke = |i: usize, j: u32| -> Vec3 {
        let angle = if j == radial {
            0.0
        } else {
            j as f32 / radial as f32 * TAU
        };
        let (sin, cos) = angle.sin_cos();
        (frames.normals[i] * -cos + frames.binormals[i] * sin).normalize_or(frames.normals[i])
    };

    for i in 0..=tubular as usize {
        let u = i as f32 / tubular as f32;
        for j in 0..=radial {
            let normal = spoke(i, j);
            vertices.push(Vertex::new(
                (frames.points[i] + normal * radius).into(),
                normal.into(),
                [u, j as f32 / radial as f32],
            ));
        }
    }
    for i in 0..tubular {
        for j in 0..radial {
            let a = i * stride + j;
            let b = (i + 1) * stride + j;
            let c = (i + 1) * stride + j + 1;
            let d = i * stride + j + 1;
            indices.extend_from_slice(&[a, b, d, b, c, d]);
        }
    }

    if capped {
        for (frame, front) in [(0_usize, false), (tubular as usize, true)] {
            let facing = if front {
                frames.tangents[frame]
            } else {
                -frames.tangents[frame]
            };
            let center = vertices.len() as u32;
            vertices.push(Vertex::new(
                frames.points[frame].into(),
                facing.into(),
                [0.5, 0.5],
            ));
            for j in 0..=radial {
                let offset = spoke(frame, j);
                let angle = j as f32 / radial as f32 * TAU;
                vertices.push(Vertex::new(
                    (frames.points[frame] + offset * radius).into(),
                    facing.into(),
                    [0.5 - 0.5 * angle.cos(), 0.5 + 0.5 * angle.sin()],
                ));
            }
            for j in 0..radial {
                let (p, q) = (center + 1 + j, center + 2 + j);
                if front {
                    indices.extend_from_slice(&[center, q, p]);
                } else {
                    indices.extend_from_slice(&[center, p, q]);
                }
            }
        }
    }

    finish_mesh(vertices, &indices)
}

/// Three.js-style lathe (surface of revolution) geometry builder.
#[derive(Clone, Copy, Debug)]
pub struct LatheGeometry;

impl LatheGeometry {
    /// Revolves `profile` around `+Y` (see [`lathe_mesh`]).
    #[expect(
        clippy::new_ret_no_self,
        reason = "Three.js-style geometry constructor returning the unified Geometry enum"
    )]
    pub fn new(profile: &[Vec2], options: &LatheOptions) -> Geometry {
        Geometry::custom(lathe_mesh(profile, options))
    }
}

/// Parameters of a [`LatheGeometry`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatheOptions {
    /// Steps around the axis.
    pub segments: u32,
    /// Angle the sweep starts at, in radians from `+Z` toward `+X`.
    pub phi_start: f32,
    /// Angle the sweep covers, in radians. A negative length sweeps the other way from
    /// `phi_start`; anything short of a full turn leaves an open surface to pair with a
    /// double-sided material.
    pub phi_length: f32,
    /// Largest profile corner angle, in radians, that is still shaded smoothly.
    pub crease_angle: f32,
}

impl Default for LatheOptions {
    /// A full turn in 32 steps with [`DEFAULT_CREASE_ANGLE`].
    fn default() -> Self {
        Self::new(32)
    }
}

impl LatheOptions {
    /// A full turn in `segments` steps with [`DEFAULT_CREASE_ANGLE`].
    pub const fn new(segments: u32) -> Self {
        Self {
            segments,
            phi_start: 0.0,
            phi_length: TAU,
            crease_angle: DEFAULT_CREASE_ANGLE,
        }
    }

    /// Sets the number of steps around the axis.
    #[must_use]
    pub const fn with_segments(mut self, segments: u32) -> Self {
        self.segments = segments;
        self
    }

    /// Sweeps only `phi_length` radians starting at `phi_start`.
    #[must_use]
    pub const fn with_arc(mut self, phi_start: f32, phi_length: f32) -> Self {
        self.phi_start = phi_start;
        self.phi_length = phi_length;
        self
    }

    /// Sets the largest profile corner angle, in radians, that is still shaded smoothly.
    #[must_use]
    pub const fn with_crease_angle(mut self, crease_angle: f32) -> Self {
        self.crease_angle = crease_angle;
        self
    }
}

/// Revolves a 2D `profile` of `(radius, height)` points around the `+Y` axis.
///
/// List the profile so the solid lies on its left as you walk along it in the `(radius, height)`
/// plane (bottom-up for an outer wall, top-down for the inside of a bowl); faces then wind
/// outward. Negative radii are clamped onto the axis and non-finite points are skipped.
///
/// Profile corners sharper than [`LatheOptions::crease_angle`] become hard edges; gentler ones
/// shade smoothly. A full turn whose profile starts and ends on the axis (`radius = 0`) is
/// watertight. UVs run `u` around the axis and `v` along the profile's arc length. The segment
/// count is clamped, and an over-long profile thinned, so the vertex count fits in `u16`.
pub fn lathe_mesh(profile: &[Vec2], options: &LatheOptions) -> MeshData {
    let crease_cos = crease_cos(options.crease_angle);
    let phi_start = if options.phi_start.is_finite() {
        options.phi_start
    } else {
        0.0
    };
    let phi_length = if options.phi_length.is_finite() {
        options.phi_length
    } else {
        TAU
    };
    // A negative sweep covers the same surface as a positive one started `phi_length` earlier.
    let phi_start = phi_start + phi_length.clamp(-TAU, 0.0);
    let mut points: Vec<Vec2> = Vec::with_capacity(profile.len());
    for p in profile.iter().filter(|p| p.is_finite()) {
        let p = Vec2::new(p.x.max(0.0), p.y);
        if points.last().is_none_or(|&last| !nearly_equal(last, p)) {
            points.push(p);
        }
    }
    if points.len() < 2 {
        return MeshData::default();
    }

    let phi_length = phi_length.abs().clamp(1e-4, TAU);
    let full_turn = phi_length >= TAU - 1e-5;
    let min_segments = if full_turn { 3 } else { 1 };

    // Fit the `u16` index budget: drop every other profile point until at least the minimum
    // number of segments fits, then clamp the segment count.
    let rows = loop {
        let rows = polyline_columns(&points, false, crease_cos);
        if rows.columns.len() * (min_segments + 1) <= MAX_MESH_VERTICES || points.len() <= 2 {
            break rows;
        }
        let last = points.len() - 1;
        let mut index = 0;
        points.retain(|_| {
            let keep = index % 2 == 0 || index == last;
            index += 1;
            keep
        });
    };
    let stride = rows.columns.len();
    if stride == 0 || stride * (min_segments + 1) > MAX_MESH_VERTICES {
        return MeshData::default();
    }
    let max_segments = MAX_MESH_VERTICES / stride - 1;
    let segments = (options.segments as usize).clamp(min_segments, max_segments);

    let mut vertices = Vec::with_capacity(stride * (segments + 1));
    for i in 0..=segments {
        let phi = if full_turn && i == segments {
            phi_start
        } else {
            phi_start + i as f32 / segments as f32 * phi_length
        };
        let (sin, cos) = phi.sin_cos();
        for row in &rows.columns {
            let p = points[row.point];
            let normal = Vec3::new(row.normal.x * sin, row.normal.y, row.normal.x * cos)
                .normalize_or(Vec3::Y);
            vertices.push(Vertex::new(
                [p.x * sin, p.y, p.x * cos],
                normal.into(),
                [i as f32 / segments as f32, row.u],
            ));
        }
    }

    let on_axis = |column: u32| points[rows.columns[column as usize].point].x <= 1e-7;
    let stride = stride as u32;
    let mut indices = Vec::with_capacity(segments * rows.edges.len() * 6);
    for i in 0..segments as u32 {
        for &[start, end] in &rows.edges {
            let a = i * stride + start;
            let b = (i + 1) * stride + start;
            let c = (i + 1) * stride + end;
            let d = i * stride + end;
            // A row on the axis collapses to a point: emit a single fan triangle there.
            if !on_axis(start) {
                indices.extend_from_slice(&[a, b, d]);
            }
            if !on_axis(end) {
                indices.extend_from_slice(&[c, d, b]);
            }
        }
    }

    finish_mesh(vertices, &indices)
}

#[cfg(test)]
mod tests;
