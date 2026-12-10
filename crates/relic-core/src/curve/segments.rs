//! Concrete curve segments: straight lines, quadratic / cubic Béziers, Catmull-Rom splines, and
//! elliptical arcs.

use std::f32::consts::TAU;

use glam::{Vec2, Vec3};

use super::{Curve, CurvePoint};

/// Straight segment from `a` to `b` (`THREE.LineCurve` / `LineCurve3`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LineCurve<V: CurvePoint> {
    /// Start point (`t = 0`).
    pub a: V,
    /// End point (`t = 1`).
    pub b: V,
}

/// Planar [`LineCurve`].
pub type LineCurve2 = LineCurve<Vec2>;
/// Spatial [`LineCurve`].
pub type LineCurve3 = LineCurve<Vec3>;

impl<V: CurvePoint> LineCurve<V> {
    /// A straight segment from `a` to `b`.
    #[inline]
    pub const fn new(a: V, b: V) -> Self {
        Self { a, b }
    }
}

impl<V: CurvePoint> Curve<V> for LineCurve<V> {
    #[inline]
    fn point(&self, t: f32) -> V {
        self.a + (self.b - self.a) * t
    }

    #[inline]
    fn tangent(&self, _t: f32) -> V {
        (self.b - self.a).unit_or_zero()
    }

    #[inline]
    fn resolution(&self, _divisions: u32) -> u32 {
        1
    }

    #[inline]
    fn length(&self) -> f32 {
        (self.b - self.a).norm()
    }

    #[inline]
    fn point_at(&self, u: f32) -> V {
        self.point(u.clamp(0.0, 1.0))
    }

    #[inline]
    fn tangent_at(&self, u: f32) -> V {
        self.tangent(u)
    }
}

/// Quadratic Bézier from `p0` to `p2` pulled toward the control point `p1`
/// (`THREE.QuadraticBezierCurve` / `QuadraticBezierCurve3`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QuadraticBezierCurve<V: CurvePoint> {
    /// Start point (`t = 0`).
    pub p0: V,
    /// Control point.
    pub p1: V,
    /// End point (`t = 1`).
    pub p2: V,
}

/// Planar [`QuadraticBezierCurve`].
pub type QuadraticBezierCurve2 = QuadraticBezierCurve<Vec2>;
/// Spatial [`QuadraticBezierCurve`].
pub type QuadraticBezierCurve3 = QuadraticBezierCurve<Vec3>;

impl<V: CurvePoint> QuadraticBezierCurve<V> {
    /// A quadratic Bézier through `p0` and `p2` with control point `p1`.
    #[inline]
    pub const fn new(p0: V, p1: V, p2: V) -> Self {
        Self { p0, p1, p2 }
    }
}

impl<V: CurvePoint> Curve<V> for QuadraticBezierCurve<V> {
    #[inline]
    fn point(&self, t: f32) -> V {
        let k = 1.0 - t;
        self.p0 * (k * k) + self.p1 * (2.0 * k * t) + self.p2 * (t * t)
    }

    fn tangent(&self, t: f32) -> V {
        let k = 1.0 - t;
        let d = (self.p1 - self.p0) * (2.0 * k) + (self.p2 - self.p1) * (2.0 * t);
        let unit = d.unit_or_zero();
        if unit == V::ZERO {
            // Control point coincides with an endpoint: fall back to the chord.
            (self.p2 - self.p0).unit_or_zero()
        } else {
            unit
        }
    }
}

/// Cubic Bézier from `p0` to `p3` with control points `p1` and `p2`
/// (`THREE.CubicBezierCurve` / `CubicBezierCurve3`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CubicBezierCurve<V: CurvePoint> {
    /// Start point (`t = 0`).
    pub p0: V,
    /// First control point.
    pub p1: V,
    /// Second control point.
    pub p2: V,
    /// End point (`t = 1`).
    pub p3: V,
}

/// Planar [`CubicBezierCurve`].
pub type CubicBezierCurve2 = CubicBezierCurve<Vec2>;
/// Spatial [`CubicBezierCurve`].
pub type CubicBezierCurve3 = CubicBezierCurve<Vec3>;

impl<V: CurvePoint> CubicBezierCurve<V> {
    /// A cubic Bézier through `p0` and `p3` with control points `p1` and `p2`.
    #[inline]
    pub const fn new(p0: V, p1: V, p2: V, p3: V) -> Self {
        Self { p0, p1, p2, p3 }
    }
}

impl<V: CurvePoint> Curve<V> for CubicBezierCurve<V> {
    #[inline]
    fn point(&self, t: f32) -> V {
        let k = 1.0 - t;
        self.p0 * (k * k * k)
            + self.p1 * (3.0 * k * k * t)
            + self.p2 * (3.0 * k * t * t)
            + self.p3 * (t * t * t)
    }

    fn tangent(&self, t: f32) -> V {
        let k = 1.0 - t;
        let d = (self.p1 - self.p0) * (3.0 * k * k)
            + (self.p2 - self.p1) * (6.0 * k * t)
            + (self.p3 - self.p2) * (3.0 * t * t);
        let unit = d.unit_or_zero();
        if unit != V::ZERO {
            return unit;
        }
        // Coincident control points zero the first derivative at an endpoint: step inward.
        let t0 = (t - 1e-3).max(0.0);
        let t1 = (t + 1e-3).min(1.0);
        (self.point(t1) - self.point(t0)).unit_or_zero()
    }
}

/// Knot parameterization of a [`CatmullRomCurve`] (`THREE.CatmullRomCurve3.curveType`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum CatmullRomKind {
    /// Centripetal (`α = 0.5`) knots: no cusps or self-intersections within a span. The default.
    #[default]
    Centripetal,
    /// Chordal (`α = 1.0`) knots: spans stretch with control-point distance.
    Chordal,
    /// Uniform knots scaled by a `tension` factor (`0.5` is the classic Catmull-Rom spline,
    /// `0.0` degenerates to straight lines).
    Uniform(f32),
}

/// Smooth interpolating spline passing through every control point
/// (`THREE.CatmullRomCurve3` parity, including closed loops).
#[derive(Clone, Debug, PartialEq)]
pub struct CatmullRomCurve<V: CurvePoint> {
    points: Vec<V>,
    closed: bool,
    kind: CatmullRomKind,
}

/// Planar [`CatmullRomCurve`].
pub type CatmullRomCurve2 = CatmullRomCurve<Vec2>;
/// Spatial [`CatmullRomCurve`].
pub type CatmullRomCurve3 = CatmullRomCurve<Vec3>;

impl<V: CurvePoint> CatmullRomCurve<V> {
    /// An open centripetal spline interpolating `points` in order.
    pub fn new(points: Vec<V>) -> Self {
        Self {
            points,
            closed: false,
            kind: CatmullRomKind::default(),
        }
    }

    /// Closes the spline into a smooth loop from the last control point back to the first.
    #[must_use]
    pub fn with_closed(mut self, closed: bool) -> Self {
        self.closed = closed;
        self
    }

    /// Selects the knot parameterization.
    #[must_use]
    pub fn with_kind(mut self, kind: CatmullRomKind) -> Self {
        self.kind = kind;
        self
    }

    /// The interpolated control points.
    #[inline]
    pub fn control_points(&self) -> &[V] {
        &self.points
    }

    /// Whether the spline wraps from its last control point back to its first.
    #[inline]
    pub fn is_closed(&self) -> bool {
        self.closed
    }

    /// The knot parameterization.
    #[inline]
    pub fn kind(&self) -> CatmullRomKind {
        self.kind
    }

    /// Cubic Hermite coefficients `(c0, c1, c2, c3)` of the span holding `t`, plus the local
    /// parameter within that span.
    fn span(&self, t: f32) -> Option<([V; 4], f32)> {
        let len = self.points.len();
        if len < 2 {
            return None;
        }
        let spans = if self.closed { len } else { len - 1 };
        let scaled = t.clamp(0.0, 1.0) * spans as f32;
        let mut index = scaled.floor() as usize;
        let mut weight = scaled - index as f32;
        if index >= spans {
            index = spans - 1;
            weight = 1.0;
        }

        let at = |i: usize| self.points[i % len];
        let p1 = at(index);
        let p2 = at(index + 1);
        let p0 = if self.closed || index > 0 {
            at(index + len - 1)
        } else {
            p1 + (p1 - p2)
        };
        let p3 = if self.closed || index + 2 < len {
            at(index + 2)
        } else {
            p2 + (p2 - p1)
        };

        let (m1, m2) = match self.kind {
            CatmullRomKind::Uniform(tension) => ((p2 - p0) * tension, (p3 - p1) * tension),
            CatmullRomKind::Centripetal | CatmullRomKind::Chordal => {
                let exponent = if self.kind == CatmullRomKind::Chordal {
                    1.0
                } else {
                    0.5
                };
                let mut dt1 = (p2 - p1).norm().powf(exponent);
                if dt1 < 1e-4 {
                    dt1 = 1.0;
                }
                let mut dt0 = (p1 - p0).norm().powf(exponent);
                if dt0 < 1e-4 {
                    dt0 = dt1;
                }
                let mut dt2 = (p3 - p2).norm().powf(exponent);
                if dt2 < 1e-4 {
                    dt2 = dt1;
                }
                let m1 = (p1 - p0) * (1.0 / dt0) - (p2 - p0) * (1.0 / (dt0 + dt1))
                    + (p2 - p1) * (1.0 / dt1);
                let m2 = (p2 - p1) * (1.0 / dt1) - (p3 - p1) * (1.0 / (dt1 + dt2))
                    + (p3 - p2) * (1.0 / dt2);
                (m1 * dt1, m2 * dt1)
            }
        };

        let c0 = p1;
        let c1 = m1;
        let c2 = (p2 - p1) * 3.0 - m1 * 2.0 - m2;
        let c3 = (p1 - p2) * 2.0 + m1 + m2;
        Some(([c0, c1, c2, c3], weight))
    }
}

impl<V: CurvePoint> Curve<V> for CatmullRomCurve<V> {
    fn point(&self, t: f32) -> V {
        match self.span(t) {
            Some(([c0, c1, c2, c3], w)) => c0 + c1 * w + c2 * (w * w) + c3 * (w * w * w),
            None => self.points.first().copied().unwrap_or(V::ZERO),
        }
    }

    fn tangent(&self, t: f32) -> V {
        let Some(([_, c1, c2, c3], w)) = self.span(t) else {
            return V::ZERO;
        };
        let unit = (c1 + c2 * (2.0 * w) + c3 * (3.0 * w * w)).unit_or_zero();
        if unit != V::ZERO {
            return unit;
        }
        let t0 = (t - 1e-3).max(0.0);
        let t1 = (t + 1e-3).min(1.0);
        (self.point(t1) - self.point(t0)).unit_or_zero()
    }

    fn resolution(&self, divisions: u32) -> u32 {
        divisions
            .max(1)
            .saturating_mul(self.points.len().max(1) as u32)
    }
}

/// Elliptical arc in the `XY` plane (`THREE.EllipseCurve`), swept from `start_angle` to
/// `end_angle` (radians, counter-clockwise from `+X` unless [`Self::clockwise`] is set).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EllipseCurve {
    /// Ellipse center.
    pub center: Vec2,
    /// Radii along the ellipse's local `X` and `Y` axes.
    pub radii: Vec2,
    /// Angle of the first point, in radians.
    pub start_angle: f32,
    /// Angle of the last point, in radians.
    pub end_angle: f32,
    /// Sweeps clockwise from `start_angle` to `end_angle` when `true`.
    pub clockwise: bool,
    /// Rotation of the ellipse's axes around [`Self::center`], in radians.
    pub rotation: f32,
}

impl EllipseCurve {
    /// An elliptical arc of `radii` around `center` from `start_angle` to `end_angle`.
    pub const fn new(
        center: Vec2,
        radii: Vec2,
        start_angle: f32,
        end_angle: f32,
        clockwise: bool,
    ) -> Self {
        Self {
            center,
            radii,
            start_angle,
            end_angle,
            clockwise,
            rotation: 0.0,
        }
    }

    /// A full counter-clockwise circle of `radius` around `center`, starting on `+X`.
    pub const fn circle(center: Vec2, radius: f32) -> Self {
        Self::new(center, Vec2::splat(radius), 0.0, TAU, false)
    }

    /// A circular arc of `radius` around `center` from `start_angle` to `end_angle`.
    pub const fn arc(
        center: Vec2,
        radius: f32,
        start_angle: f32,
        end_angle: f32,
        clockwise: bool,
    ) -> Self {
        Self::new(
            center,
            Vec2::splat(radius),
            start_angle,
            end_angle,
            clockwise,
        )
    }

    /// Rotates the ellipse's axes by `rotation` radians around its center.
    #[must_use]
    pub const fn with_rotation(mut self, rotation: f32) -> Self {
        self.rotation = rotation;
        self
    }

    /// Signed angular sweep in radians: positive counter-clockwise, negative clockwise, and a
    /// full `±TAU` turn when the start and end angles differ by a whole number of turns.
    pub fn sweep(&self) -> f32 {
        let raw = self.end_angle - self.start_angle;
        let same_point = raw.abs() < f32::EPSILON;
        let mut delta = raw.rem_euclid(TAU);
        if delta < f32::EPSILON {
            delta = if same_point { 0.0 } else { TAU };
        }
        if self.clockwise && !same_point {
            delta -= TAU;
            if delta.abs() < f32::EPSILON {
                delta = -TAU;
            }
        }
        delta
    }
}

impl Curve<Vec2> for EllipseCurve {
    fn point(&self, t: f32) -> Vec2 {
        let angle = self.start_angle + t * self.sweep();
        let (sin, cos) = angle.sin_cos();
        let local = Vec2::new(self.radii.x * cos, self.radii.y * sin);
        if self.rotation == 0.0 {
            self.center + local
        } else {
            self.center + Vec2::from_angle(self.rotation).rotate(local)
        }
    }

    fn resolution(&self, divisions: u32) -> u32 {
        divisions.max(1).saturating_mul(2)
    }
}
