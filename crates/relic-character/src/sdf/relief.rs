//! Sculpting strokes on a base volume ([`Relief`], [`Stroke`]): the implicit counterpart of
//! pushing and pulling clay.

use glam::{Vec3, Vec4};
use relic_core::Aabb;

use super::SdfPrimitive;
use super::lanes::{Sample4, Vec3x4, eval_primitive};
use super::strokes::StrokeSet;

/// Beyond this many widths a stroke has faded to nothing.
pub(super) const FADE: f32 = 2.6;

/// One point along a [`Stroke`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StrokePoint {
    /// Where the stroke passes.
    pub position: Vec3,
    /// Distance at which the stroke has faded to about a third.
    pub width: f32,
    /// How far the surface is raised; negative values press it in.
    pub height: f32,
}

impl StrokePoint {
    /// A stroke point at `position`.
    pub const fn new(position: Vec3, width: f32, height: f32) -> Self {
        Self {
            position,
            width,
            height,
        }
    }
}

/// Segments a [`Stroke`] is resampled into between two of its points.
const RESAMPLE: usize = 3;

/// A smooth ridge or groove along a curve through points, or a mound or dent at a single point.
///
/// Its distance is measured across the brush direction only, like a brush seen from the front,
/// so the points need not lie exactly on the surface.
#[derive(Clone, Debug, PartialEq)]
pub struct Stroke {
    pub(super) points: Vec<StrokePoint>,
    pub(super) power: f32,
    pub(super) direction: Vec3,
    pub(super) bounds: Aabb,
    pub(super) reach: f32,
}

impl Stroke {
    /// A stroke through `points`, seen along `direction`, which points out of the surface.
    ///
    /// It fades out from `reach` meters behind the points, so that a stroke on a face leaves the
    /// back of the head alone.
    pub fn new(points: Vec<StrokePoint>, direction: Vec3, reach: f32) -> Self {
        let direction = direction.try_normalize().unwrap_or(Vec3::Z);
        let points = smooth_curve(&points);
        let mut lo = Vec3::splat(f32::INFINITY);
        let mut hi = Vec3::splat(f32::NEG_INFINITY);
        // Unbounded towards the viewer; across, the stroke ends where it has faded.
        for p in &points {
            let pad = Vec3::splat(p.width.max(1e-5) * FADE) + direction.abs() * 10.0;
            lo = lo.min(p.position - pad);
            hi = hi.max(p.position + pad);
        }
        Self {
            points,
            power: 2.0,
            direction,
            bounds: Aabb::new(lo, hi),
            reach: reach.max(1e-4),
        }
    }

    /// Sets the exponent of the cross-section: `2.0` is a bell, larger values are flatter on top
    /// with steeper flanks (clamped to `1.0..=6.0`).
    #[must_use]
    pub const fn with_power(mut self, power: f32) -> Self {
        self.power = power.clamp(1.0, 6.0);
        self
    }

    /// Greatest amount this stroke raises the surface.
    fn highest(&self) -> f32 {
        self.points.iter().fold(0.0, |m, p| m.max(p.height))
    }
}

/// Resamples `points` along a Catmull-Rom curve, so that a stroke bends without corners.
fn smooth_curve(points: &[StrokePoint]) -> Vec<StrokePoint> {
    if points.len() < 3 {
        return points.to_vec();
    }
    let last = points.len() - 1;
    let mut out = Vec::with_capacity(last * RESAMPLE + 1);
    for i in 0..last {
        let [p0, p1, p2, p3] =
            [i.saturating_sub(1), i, i + 1, (i + 2).min(last)].map(|k| points[k]);
        for step in 0..RESAMPLE {
            let t = step as f32 / RESAMPLE as f32;
            let (t2, t3) = (t * t, t * t * t);
            let weights = [
                -0.5 * t3 + t2 - 0.5 * t,
                1.5 * t3 - 2.5 * t2 + 1.0,
                -1.5 * t3 + 2.0 * t2 + 0.5 * t,
                0.5 * t3 - 0.5 * t2,
            ];
            let knots = [p0, p1, p2, p3];
            let mix = |of: fn(&StrokePoint) -> f32| {
                weights
                    .iter()
                    .zip(&knots)
                    .map(|(w, k)| w * of(k))
                    .sum::<f32>()
            };
            let position = weights
                .iter()
                .zip(&knots)
                .fold(Vec3::ZERO, |sum, (w, k)| sum + k.position * *w);
            out.push(StrokePoint::new(
                position,
                mix(|k| k.width).max(1e-5),
                mix(|k| k.height),
            ));
        }
    }
    out.push(points[last]);
    out
}

/// A base volume whose surface is raised and pressed in by [`Stroke`]s.
///
/// The strokes add up, so a crease can run across a mound.
#[derive(Clone, Debug, PartialEq)]
pub struct Relief {
    base: SdfPrimitive,
    strokes: StrokeSet,
    /// Greatest amount all strokes together raise the surface.
    highest: f32,
}

impl Relief {
    /// Applies `strokes` to the surface of `base`.
    pub fn new(base: impl Into<SdfPrimitive>, strokes: Vec<Stroke>) -> Self {
        Self {
            base: base.into(),
            strokes: StrokeSet::new(&strokes),
            highest: strokes.iter().map(Stroke::highest).sum(),
        }
    }

    /// First-order signed distance and unit gradient at `p`. The zero level is exact.
    pub(super) fn eval_with_gradient(&self, p: Vec3) -> (f32, Vec3) {
        let (d, g) = self.strokes.raise(p, self.base.eval_with_gradient(p));
        flatten(d, g)
    }

    /// [`Self::eval_with_gradient`] at four points.
    pub(super) fn eval_lanes(&self, p: Vec3x4) -> Sample4 {
        let (d, g) = eval_primitive(&self.base, p);
        let (points, grads) = (p.to_vecs(), g.to_vecs());
        let raised: [(f32, Vec3); 4] = std::array::from_fn(|i| {
            let (d, g) = self.strokes.raise(points[i], (d[i], grads[i]));
            flatten(d, g)
        });
        (
            Vec4::from_array(raised.map(|r| r.0)),
            Vec3x4::new(raised.map(|r| r.1)),
        )
    }

    pub(super) fn aabb(&self) -> Aabb {
        let b = self.base.local_aabb();
        let pad = Vec3::splat(self.highest);
        Aabb::new(b.min - pad, b.max + pad)
    }
}

/// Distance and unit gradient from a raw value and its gradient. Steep flanks make the raw value
/// change faster than the distance does.
#[inline]
fn flatten(d: f32, g: Vec3) -> (f32, Vec3) {
    (d / g.length().max(1.0), g.normalize_or(Vec3::Y))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ball() -> SdfPrimitive {
        SdfPrimitive::ellipsoid(Vec3::ZERO, Vec3::splat(0.10))
    }

    #[test]
    fn a_stroke_raises_the_surface_by_its_height_on_its_own_side_only() {
        let nose = Stroke::new(
            vec![
                StrokePoint::new(Vec3::new(0.0, 0.02, 0.1), 0.01, 0.02),
                StrokePoint::new(Vec3::new(0.0, -0.02, 0.1), 0.01, 0.02),
            ],
            Vec3::Z,
            0.05,
        );
        let head = Relief::new(ball(), vec![nose]);
        let (front, _) = head.eval_with_gradient(Vec3::new(0.0, 0.0, 0.12));
        assert!(front.abs() < 1e-4, "tip is {front} off");
        let (back, _) = head.eval_with_gradient(Vec3::new(0.0, 0.0, -0.10));
        assert!(back.abs() < 1e-6, "back is {back} off");
    }

    /// Height of `strokes` at `p` and its gradient, seen from the front.
    fn height(strokes: &StrokeSet, p: Vec3) -> (f32, Vec3) {
        let (d, g) = strokes.raise(p, (0.0, Vec3::Z));
        (-d, Vec3::Z - g)
    }

    /// A jump in height would tear the surface open.
    #[test]
    fn a_bent_stroke_of_varying_width_is_continuous() {
        let at = |x: f32, y: f32, width: f32, height: f32| {
            StrokePoint::new(Vec3::new(x, y, 0.0), width, height)
        };
        let fold = Stroke::new(
            vec![
                at(0.0, 0.0, 0.004, 0.002),
                at(0.02, 0.012, 0.009, 0.006),
                at(0.04, 0.0, 0.005, 0.001),
            ],
            Vec3::Z,
            0.05,
        );
        let fold = StrokeSet::new(&[fold]);
        let step = 1e-4;
        for row in 0..60 {
            let mut before: Option<f32> = None;
            for col in 0..800 {
                let p = Vec3::new(col as f32 * step - 0.02, row as f32 * 1e-3 - 0.03, 0.0);
                let (h, _) = height(&fold, p);
                if let Some(last) = before {
                    assert!((h - last).abs() < 2.5 * step, "jump at {p}: {last} to {h}");
                }
                before = Some(h);
            }
        }
    }

    #[test]
    fn the_gradient_is_that_of_the_distance() {
        let dent = Stroke::new(
            vec![StrokePoint::new(Vec3::new(0.01, 0.0, 0.1), 0.02, -0.006)],
            Vec3::Z,
            0.05,
        )
        .with_power(3.0);
        let head = Relief::new(ball(), vec![dent]);
        let raw = |p: Vec3| {
            let (d, g) = head.base.eval_with_gradient(p);
            let (h, s) = height(&head.strokes, p);
            (d - h, g - s)
        };
        let p = Vec3::new(0.018, 0.012, 0.096);
        let e = 1e-3;
        let numeric = Vec3::new(
            raw(p + Vec3::X * e).0 - raw(p - Vec3::X * e).0,
            raw(p + Vec3::Y * e).0 - raw(p - Vec3::Y * e).0,
            raw(p + Vec3::Z * e).0 - raw(p - Vec3::Z * e).0,
        ) / (2.0 * e);
        assert!(numeric.distance(raw(p).1) < 0.02, "{numeric} {}", raw(p).1);
    }
}
