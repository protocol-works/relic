//! Parametric 2D / 3D curves ([`Curve`], [`Curve2`], [`Curve3`]) with arc-length
//! parameterization ([`ArcLengthTable`]), composite [`CurvePath`]s, and twist-free
//! parallel-transport [`CurveFrames`] — the inputs of [`crate::Shape2D`], [`crate::ExtrudeGeometry`],
//! [`crate::TubeGeometry`], and [`crate::LatheGeometry`].
//!
//! Every curve is evaluated over the unit parameter `t ∈ 0.0..=1.0` ([`Curve::point`]) and,
//! through an arc-length lookup, over the normalized distance `u ∈ 0.0..=1.0`
//! ([`Curve::point_at`], [`Curve::spaced_points`]).
//!
//! ```
//! use relic_core::{CatmullRomCurve3, Curve, CurveFrames};
//! use glam::Vec3;
//!
//! let spine = CatmullRomCurve3::new(vec![
//!     Vec3::new(-1.0, 0.0, 0.0),
//!     Vec3::new(0.0, 0.8, 0.4),
//!     Vec3::new(1.0, 0.0, 0.0),
//! ]);
//! assert!(spine.length() > 2.0);
//!
//! let frames = CurveFrames::compute(&spine, 32, false);
//! assert_eq!(frames.len(), 33);
//! assert!(frames.tangents[0].dot(frames.normals[0]).abs() < 1e-4);
//! ```

mod frames;
mod path;
mod segments;

use std::fmt::Debug;
use std::ops::{Add, Mul, Sub};

use glam::{Vec2, Vec3};

pub use frames::CurveFrames;
pub use path::{CurvePath, CurvePath2, CurvePath3};
pub use segments::{
    CatmullRomCurve, CatmullRomCurve2, CatmullRomCurve3, CatmullRomKind, CubicBezierCurve,
    CubicBezierCurve2, CubicBezierCurve3, EllipseCurve, LineCurve, LineCurve2, LineCurve3,
    QuadraticBezierCurve, QuadraticBezierCurve2, QuadraticBezierCurve3,
};

/// Number of chords [`Curve::length`], [`Curve::point_at`], and [`Curve::spaced_points`] sample
/// when building their [`ArcLengthTable`].
pub const DEFAULT_ARC_DIVISIONS: u32 = 200;

/// Parameter step of the finite difference behind the default [`Curve::tangent`].
const TANGENT_DELTA: f32 = 1e-3;

/// Vector type a [`Curve`] evaluates to — [`Vec2`] for planar curves or [`Vec3`] for space curves.
pub trait CurvePoint:
    Copy
    + Debug
    + PartialEq
    + Send
    + Sync
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<f32, Output = Self>
    + 'static
{
    /// The zero vector.
    const ZERO: Self;

    /// Euclidean length of this vector.
    fn norm(self) -> f32;

    /// This vector scaled to unit length, or [`Self::ZERO`] when it is (nearly) zero.
    fn unit_or_zero(self) -> Self;
}

impl CurvePoint for Vec2 {
    const ZERO: Self = Vec2::ZERO;

    #[inline]
    fn norm(self) -> f32 {
        self.length()
    }

    #[inline]
    fn unit_or_zero(self) -> Self {
        self.normalize_or_zero()
    }
}

impl CurvePoint for Vec3 {
    const ZERO: Self = Vec3::ZERO;

    #[inline]
    fn norm(self) -> f32 {
        self.length()
    }

    #[inline]
    fn unit_or_zero(self) -> Self {
        self.normalize_or_zero()
    }
}

/// Whether two curve points coincide up to floating-point noise relative to their magnitude.
pub(crate) fn nearly_equal<V: CurvePoint>(a: V, b: V) -> bool {
    let scale = a.norm().max(b.norm()).max(1.0);
    (a - b).norm() <= scale * 1e-6
}

/// A parametric curve over `t ∈ 0.0..=1.0` (`THREE.Curve` parity).
///
/// Implementors only provide [`Self::point`]; tangents, lengths, and arc-length sampling are
/// derived. Custom curves (helices, knots, measured data) implement this trait directly and then
/// work with [`CurvePath`], [`CurveFrames`], and every sweep geometry.
///
/// ```
/// use relic_core::{Curve, Curve3};
/// use glam::Vec3;
/// use std::f32::consts::TAU;
///
/// #[derive(Debug)]
/// struct Helix {
///     turns: f32,
/// }
///
/// impl Curve<Vec3> for Helix {
///     fn point(&self, t: f32) -> Vec3 {
///         let a = t * self.turns * TAU;
///         Vec3::new(a.cos(), t * 2.0, a.sin())
///     }
/// }
///
/// fn takes_space_curve(_curve: &dyn Curve3) {}
///
/// let helix = Helix { turns: 3.0 };
/// takes_space_curve(&helix);
/// assert!(helix.length() > 3.0 * TAU);
/// ```
pub trait Curve<V: CurvePoint>: Debug + Send + Sync {
    /// Position at curve parameter `t ∈ 0.0..=1.0`.
    ///
    /// `t` is the curve's native parameter, so equal steps of `t` are generally *not* equal
    /// distances along the curve; use [`Self::point_at`] for that.
    fn point(&self, t: f32) -> V;

    /// Unit tangent at curve parameter `t` (zero only where the curve is stationary).
    ///
    /// The default is a second-order finite difference of [`Self::point`]: central in the
    /// interior and one-sided at the ends, so it never samples outside `0.0..=1.0`.
    fn tangent(&self, t: f32) -> V {
        let h = TANGENT_DELTA;
        let t = t.clamp(0.0, 1.0);
        let derivative = if t < h {
            self.point(t + h) * 4.0 - self.point(t) * 3.0 - self.point(t + 2.0 * h)
        } else if t > 1.0 - h {
            self.point(t) * 3.0 - self.point(t - h) * 4.0 + self.point(t - 2.0 * h)
        } else {
            self.point(t + h) - self.point(t - h)
        };
        derivative.unit_or_zero()
    }

    /// How many straight chords this curve needs when a caller asks for `divisions` chords per
    /// curved segment: straight lines answer `1`, composite paths sum their segments.
    fn resolution(&self, divisions: u32) -> u32 {
        divisions.max(1)
    }

    /// The curve flattened into a polyline with `divisions` chords per curved segment.
    ///
    /// A single curve yields `divisions + 1` points at equal steps of `t`. Composite curves
    /// ([`CurvePath`], [`crate::Path2D`]) flatten every segment at its own [`Self::resolution`]
    /// and merge coincident joints, so they yield at most `self.resolution(divisions) + 1`
    /// points (a straight segment contributes only its end points). Use [`Self::spaced_points`]
    /// when the count has to be exact.
    fn points(&self, divisions: u32) -> Vec<V> {
        let divisions = divisions.max(1);
        (0..=divisions)
            .map(|i| self.point(i as f32 / divisions as f32))
            .collect()
    }

    /// Samples the cumulative chord lengths of this curve over `divisions` equal steps of `t`.
    fn arc_lengths(&self, divisions: u32) -> ArcLengthTable {
        ArcLengthTable::sample(divisions, |t| self.point(t))
    }

    /// Total arc length, measured over [`DEFAULT_ARC_DIVISIONS`] chords.
    fn length(&self) -> f32 {
        self.arc_lengths(DEFAULT_ARC_DIVISIONS).total()
    }

    /// Position at normalized arc length `u ∈ 0.0..=1.0` (`u = 0.5` is halfway along the curve).
    ///
    /// This rebuilds an [`ArcLengthTable`] on every call; sample many positions with
    /// [`Self::spaced_points`], or keep one [`Self::arc_lengths`] table and map through
    /// [`ArcLengthTable::t_at`].
    fn point_at(&self, u: f32) -> V {
        self.point(self.arc_lengths(DEFAULT_ARC_DIVISIONS).t_at(u))
    }

    /// Unit tangent at normalized arc length `u ∈ 0.0..=1.0`.
    fn tangent_at(&self, u: f32) -> V {
        self.tangent(self.arc_lengths(DEFAULT_ARC_DIVISIONS).t_at(u))
    }

    /// `divisions + 1` points at equal arc-length spacing along the curve.
    fn spaced_points(&self, divisions: u32) -> Vec<V> {
        let divisions = divisions.max(1);
        let table = self.arc_lengths(DEFAULT_ARC_DIVISIONS.max(divisions));
        (0..=divisions)
            .map(|i| self.point(table.t_at(i as f32 / divisions as f32)))
            .collect()
    }
}

/// A planar [`Curve`] evaluating to [`Vec2`] (implemented automatically for every `Curve<Vec2>`).
pub trait Curve2: Curve<Vec2> {}

impl<T: Curve<Vec2> + ?Sized> Curve2 for T {}

/// A space [`Curve`] evaluating to [`Vec3`] (implemented automatically for every `Curve<Vec3>`).
pub trait Curve3: Curve<Vec3> {}

impl<T: Curve<Vec3> + ?Sized> Curve3 for T {}

/// Cumulative chord-length lookup mapping normalized arc length `u` back to the curve parameter
/// `t` (`THREE.Curve.getUtoTmapping`).
#[derive(Clone, Debug, PartialEq)]
pub struct ArcLengthTable {
    cumulative: Vec<f32>,
}

impl ArcLengthTable {
    /// Samples `point` at `divisions + 1` equal steps of `t ∈ 0.0..=1.0` and accumulates the
    /// chord lengths between consecutive samples.
    pub fn sample<V: CurvePoint>(divisions: u32, point: impl Fn(f32) -> V) -> Self {
        let divisions = divisions.max(1);
        let mut cumulative = Vec::with_capacity(divisions as usize + 1);
        let mut prev = point(0.0);
        let mut sum = 0.0_f32;
        cumulative.push(0.0);
        for i in 1..=divisions {
            let p = point(i as f32 / divisions as f32);
            sum += (p - prev).norm();
            cumulative.push(sum);
            prev = p;
        }
        Self { cumulative }
    }

    /// Total sampled arc length.
    #[inline]
    pub fn total(&self) -> f32 {
        self.cumulative.last().copied().unwrap_or(0.0)
    }

    /// Number of chords this table was sampled over.
    #[inline]
    pub fn divisions(&self) -> u32 {
        self.cumulative.len().saturating_sub(1) as u32
    }

    /// Curve parameter `t` at normalized arc length `u` (clamped to `0.0..=1.0`).
    ///
    /// Stationary curves of zero length map `u` straight through.
    pub fn t_at(&self, u: f32) -> f32 {
        let u = u.clamp(0.0, 1.0);
        let total = self.total();
        let divisions = self.divisions();
        if total <= 0.0 || divisions == 0 {
            return u;
        }
        let target = u * total;
        let hi = self
            .cumulative
            .partition_point(|&len| len < target)
            .min(divisions as usize);
        if hi == 0 {
            return 0.0;
        }
        let lo = hi - 1;
        let span = self.cumulative[hi] - self.cumulative[lo];
        let frac = if span > 0.0 {
            ((target - self.cumulative[lo]) / span).clamp(0.0, 1.0)
        } else {
            0.0
        };
        (lo as f32 + frac) / divisions as f32
    }
}

#[cfg(test)]
mod tests;
