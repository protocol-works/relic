//! Sculpting strokes on a base volume ([`Relief`], [`Stroke`]): the implicit counterpart of
//! pushing and pulling clay.

use glam::Vec3;
use relic_core::Aabb;
use relic_core::math::smoothstep;

use super::SdfPrimitive;

/// Beyond this many widths a stroke has faded to nothing.
const FADE: f32 = 2.6;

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
    points: Vec<StrokePoint>,
    power: f32,
    direction: Vec3,
    bounds: Aabb,
    reach: f32,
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

    /// Height added at `p` and its gradient.
    #[inline]
    fn eval(&self, p: Vec3) -> (f32, Vec3) {
        if !self.bounds.contains(p) {
            return (0.0, Vec3::ZERO);
        }
        let across = |v: Vec3| v - self.direction * v.dot(self.direction);
        // The closest segments share the result. Taking only the closest one would tear the
        // surface open where a curved stroke is equally far on two sides.
        const SHARE: f32 = 0.12;
        let half = 0.5 * self.power;
        // Shifted so that the bell reaches zero exactly where it is cut off.
        let floor = (-(FADE * FADE).powf(half)).exp();
        let mut sum = (0.0_f32, 0.0_f32, Vec3::ZERO);
        let mut nearest = f32::INFINITY;
        let mut add = |a: &StrokePoint, b: &StrokePoint| {
            let rel = p - a.position;
            let (ap, ab) = (across(rel), across(b.position - a.position));
            let t = (ap.dot(ab) / ab.length_squared().max(1e-12)).clamp(0.0, 1.0);
            let away = ap - ab * t;
            let width = (a.width + (b.width - a.width) * t).max(1e-5);
            let q2 = away.length_squared() / (width * width);
            if q2 > nearest + 12.0 * SHARE {
                return;
            }
            // Shares are relative to the closest segment so far, which keeps them representable.
            if q2 < nearest {
                if nearest.is_finite() {
                    let fade = ((q2 - nearest) / SHARE).exp();
                    sum = (sum.0 * fade, sum.1 * fade, sum.2 * fade);
                }
                nearest = q2;
            }
            let share = ((nearest - q2) / SHARE).exp();
            sum.0 += share;
            if q2 >= FADE * FADE {
                return;
            }
            let depth = (rel - (b.position - a.position) * t).dot(self.direction);
            let height = (a.height + (b.height - a.height) * t)
                * smoothstep(-2.0 * self.reach, -self.reach, depth);
            let q = q2.powf(half);
            let bell = (-q).exp();
            sum.1 += share * height * (bell - floor).max(0.0);
            if q2 > 1e-10 {
                let slope = -height * bell * self.power * q / (q2 * width * width);
                sum.2 += away * (share * slope);
            }
        };
        match self.points.as_slice() {
            [] => return (0.0, Vec3::ZERO),
            [only] => add(only, only),
            points => points.windows(2).for_each(|pair| add(&pair[0], &pair[1])),
        }
        let inv = 1.0 / sum.0.max(1e-20);
        (sum.1 * inv, sum.2 * inv)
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
    strokes: Vec<Stroke>,
}

impl Relief {
    /// Applies `strokes` to the surface of `base`.
    pub fn new(base: impl Into<SdfPrimitive>, strokes: Vec<Stroke>) -> Self {
        Self {
            base: base.into(),
            strokes,
        }
    }

    /// First-order signed distance and unit gradient at `p`. The zero level is exact.
    pub(super) fn eval_with_gradient(&self, p: Vec3) -> (f32, Vec3) {
        let (mut d, mut g) = self.base.eval_with_gradient(p);
        let facing = g;
        for stroke in &self.strokes {
            // A tool only bites where the surface faces it; on a flank it would smear.
            let share = smoothstep(0.05, 0.50, facing.dot(stroke.direction));
            if share <= 0.0 {
                continue;
            }
            let (height, slope) = stroke.eval(p);
            d -= height * share;
            g -= slope * share;
        }
        // Steep flanks make the raw value change faster than the distance does.
        let steepness = g.length().max(1.0);
        (d / steepness, g.normalize_or(Vec3::Y))
    }

    pub(super) fn aabb(&self) -> Aabb {
        let b = self.base.local_aabb();
        let pad = Vec3::splat(self.strokes.iter().map(Stroke::highest).sum());
        Aabb::new(b.min - pad, b.max + pad)
    }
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
        let step = 1e-4;
        for row in 0..60 {
            let mut before: Option<f32> = None;
            for col in 0..800 {
                let p = Vec3::new(col as f32 * step - 0.02, row as f32 * 1e-3 - 0.03, 0.0);
                let (h, _) = fold.eval(p);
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
            let (h, s) = head.strokes[0].eval(p);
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
