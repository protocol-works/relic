//! Lofted anatomical volumes ([`Loft`], [`LoftSection`]): a straight axis carrying measured
//! cross-sections, which is how anthropometric tables describe a limb or a torso.

use glam::{Vec3, Vec4};
use relic_core::Aabb;

use super::lanes::{Sample4, Vec3x4};

/// Channels of a section that are interpolated along the axis.
const CHANNELS: usize = 7;

/// One measured cross-section of a [`Loft`].
///
/// The outline is a superellipse whose four half-widths are independent, so a calf can bulge
/// backwards and a ribcage can be deeper at the back than at the front.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LoftSection {
    /// Position along the axis, `0.0` at [`Loft::start`] and `1.0` at [`Loft::end`].
    pub t: f32,
    /// Offset of the outline's center from the axis along the loft's side axis, in meters.
    pub center_side: f32,
    /// Offset of the outline's center from the axis along the loft's front axis, in meters.
    pub center_front: f32,
    /// Half-width towards the positive side axis.
    pub side: f32,
    /// Half-width towards the negative side axis.
    pub anti_side: f32,
    /// Half-width towards the positive front axis.
    pub front: f32,
    /// Half-width towards the negative front axis.
    pub back: f32,
    /// Superellipse exponent: `2.0` is an ellipse, larger values are boxier.
    pub exponent: f32,
}

impl LoftSection {
    /// A centered elliptical section with half-widths `side` and `front`.
    pub const fn ellipse(t: f32, side: f32, front: f32) -> Self {
        Self::new(t, side, side, front, front)
    }

    /// A centered section with four independent half-widths.
    pub const fn new(t: f32, side: f32, anti_side: f32, front: f32, back: f32) -> Self {
        Self {
            t,
            center_side: 0.0,
            center_front: 0.0,
            side,
            anti_side,
            front,
            back,
            exponent: 2.0,
        }
    }

    /// Moves the outline's center off the axis.
    #[must_use]
    pub const fn with_center(mut self, side: f32, front: f32) -> Self {
        self.center_side = side;
        self.center_front = front;
        self
    }

    /// Sets the superellipse exponent (clamped to `2.0..=6.0`).
    #[must_use]
    pub const fn with_exponent(mut self, exponent: f32) -> Self {
        self.exponent = exponent.clamp(2.0, 6.0);
        self
    }

    fn channels(&self) -> [f32; CHANNELS] {
        [
            self.center_side,
            self.center_front,
            self.side.max(1e-4),
            self.anti_side.max(1e-4),
            self.front.max(1e-4),
            self.back.max(1e-4),
            self.exponent.clamp(2.0, 6.0),
        ]
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Knot {
    t: f32,
    value: [f32; CHANNELS],
    tangent: [f32; CHANNELS],
}

/// A volume swept along a straight axis through [`LoftSection`]s.
///
/// Widths are interpolated with monotone cubics, so the outline passes through every measured
/// section without bulging past it in between. Both ends close with an ellipsoidal cap.
#[derive(Clone, Debug, PartialEq)]
pub struct Loft {
    start: Vec3,
    axis: Vec3,
    length: f32,
    side_axis: Vec3,
    front_axis: Vec3,
    cap_start: f32,
    cap_end: f32,
    knots: Vec<Knot>,
}

impl Loft {
    /// Lofts `sections` (sorted by `t` here) along the axis from `start` to `end`, with the
    /// front half-widths pointing towards `front_hint`.
    ///
    /// The caps extend each end by the half-width of a round section of the same size; see
    /// [`Self::with_caps`].
    pub fn new(start: Vec3, end: Vec3, front_hint: Vec3, sections: &[LoftSection]) -> Self {
        let span = end - start;
        let length = span.length().max(1e-4);
        let axis = span.try_normalize().unwrap_or(Vec3::Y);
        let front_axis = (front_hint - axis * front_hint.dot(axis))
            .try_normalize()
            .unwrap_or_else(|| axis.any_orthonormal_vector());
        // `side x front = axis` for an upright loft with `front = +Z` gives `side = +X`.
        let mut side_axis = axis.cross(front_axis);
        if side_axis.dot(Vec3::X) < 0.0 {
            side_axis = -side_axis;
        }

        let mut knots: Vec<Knot> = sections
            .iter()
            .map(|s| Knot {
                t: s.t,
                value: s.channels(),
                tangent: [0.0; CHANNELS],
            })
            .collect();
        if knots.is_empty() {
            knots.push(Knot {
                t: 0.0,
                value: LoftSection::ellipse(0.0, 0.01, 0.01).channels(),
                tangent: [0.0; CHANNELS],
            });
        }
        knots.sort_by(|a, b| a.t.total_cmp(&b.t));
        fill_monotone_tangents(&mut knots);

        let round = |k: &Knot| (k.value[2] * k.value[3] * k.value[4] * k.value[5]).powf(0.25);
        let cap_start = knots.first().map_or(0.01, round);
        let cap_end = knots.last().map_or(0.01, round);
        Self {
            start,
            axis,
            length,
            side_axis,
            front_axis,
            cap_start,
            cap_end,
            knots,
        }
    }

    /// Sets how far the rounded caps reach beyond the start and the end, in meters.
    #[must_use]
    pub fn with_caps(mut self, start: f32, end: f32) -> Self {
        self.cap_start = start.max(1e-4);
        self.cap_end = end.max(1e-4);
        self
    }

    /// Start of the axis.
    pub fn start(&self) -> Vec3 {
        self.start
    }

    /// End of the axis.
    pub fn end(&self) -> Vec3 {
        self.start + self.axis * self.length
    }

    /// Unit direction the side half-widths are measured along.
    pub fn side_axis(&self) -> Vec3 {
        self.side_axis
    }

    fn sample(&self, t: f32) -> [f32; CHANNELS] {
        let first = &self.knots[0];
        let last = &self.knots[self.knots.len() - 1];
        if t <= first.t {
            return first.value;
        }
        if t >= last.t {
            return last.value;
        }
        let hi = self.knots.partition_point(|k| k.t <= t);
        let (a, b) = (&self.knots[hi - 1], &self.knots[hi]);
        let h = (b.t - a.t).max(1e-6);
        let s = (t - a.t) / h;
        let (s2, s3) = (s * s, s * s * s);
        let (h00, h10) = (2.0 * s3 - 3.0 * s2 + 1.0, (s3 - 2.0 * s2 + s) * h);
        let (h01, h11) = (3.0 * s2 - 2.0 * s3, (s3 - s2) * h);
        let mut out = [0.0; CHANNELS];
        for (c, slot) in out.iter_mut().enumerate() {
            *slot = h00 * a.value[c] + h10 * a.tangent[c] + h01 * b.value[c] + h11 * b.tangent[c];
        }
        out
    }

    /// First-order signed distance and unit gradient at `p`. The zero level is exact.
    pub(super) fn eval_with_gradient(&self, p: Vec3) -> (f32, Vec3) {
        let rel = p - self.start;
        let along = rel.dot(self.axis);
        let on_axis = along.clamp(0.0, self.length);
        let [cs, cf, side, anti_side, front, back, exponent] = self.sample(on_axis / self.length);

        let ds = rel.dot(self.side_axis) - cs;
        let df = rel.dot(self.front_axis) - cf;
        let ws = if ds >= 0.0 { side } else { anti_side };
        let wf = if df >= 0.0 { front } else { back };
        let (qs, qf) = ((ds / ws).abs(), (df / wf).abs());

        // Gauge of the superellipse and its gradient in the section plane.
        let (radial, gs, gf) = if exponent <= 2.001 {
            let k = (qs * qs + qf * qf).sqrt();
            let inv = 1.0 / k.max(1e-6);
            (k, qs * inv / ws, qf * inv / wf)
        } else {
            superellipse(exponent, [qs, qf], [ws, wf])
        };
        let mut grad = self.side_axis * (gs * ds.signum()) + self.front_axis * (gf * df.signum());

        let beyond = along - on_axis;
        let mut gauge = radial;
        if beyond != 0.0 {
            let cap = if beyond > 0.0 {
                self.cap_end
            } else {
                self.cap_start
            };
            let qa = beyond / cap;
            gauge = (radial * radial + qa * qa).sqrt().max(1e-6);
            grad = (grad * radial + self.axis * (qa / cap)) / gauge;
        }

        let slope = grad.length();
        let thinnest = side.min(anti_side).min(front).min(back);
        if slope <= 1e-6 {
            return (-thinnest, self.front_axis);
        }
        (((gauge - 1.0) / slope).max(-thinnest), grad / slope)
    }

    /// [`Self::eval_with_gradient`] at four points.
    pub(super) fn eval_lanes(&self, p: Vec3x4) -> Sample4 {
        let [axis, side_axis, front_axis] =
            [self.axis, self.side_axis, self.front_axis].map(Vec3x4::splat);
        let rel = p - Vec3x4::splat(self.start);
        let along = rel.dot(axis);
        let on_axis = along.clamp(Vec4::ZERO, Vec4::splat(self.length));
        let sections = (on_axis / self.length).to_array().map(|t| self.sample(t));
        let channel = |c: usize| Vec4::from_array(sections.map(|s| s[c]));

        let ds = rel.dot(side_axis) - channel(0);
        let df = rel.dot(front_axis) - channel(1);
        let [side, anti_side, front, back] = [2, 3, 4, 5].map(channel);
        let ws = Vec4::select(ds.cmpge(Vec4::ZERO), side, anti_side);
        let wf = Vec4::select(df.cmpge(Vec4::ZERO), front, back);
        let (qs, qf) = ((ds / ws).abs(), (df / wf).abs());

        let round = (qs * qs + qf * qf).sqrt();
        let inv = 1.0 / round.max(Vec4::splat(1e-6));
        let (mut radial, mut gs, mut gf) = (round, qs * inv / ws, qf * inv / wf);
        for (i, section) in sections.iter().enumerate() {
            if section[6] > 2.001 {
                (radial[i], gs[i], gf[i]) =
                    superellipse(section[6], [qs[i], qf[i]], [ws[i], wf[i]]);
            }
        }
        let mut grad = side_axis * (gs * ds.signum()) + front_axis * (gf * df.signum());

        let beyond = along - on_axis;
        let mut gauge = radial;
        let capped = beyond.cmpne(Vec4::ZERO);
        if capped.any() {
            let ahead = beyond.cmpgt(Vec4::ZERO);
            let cap = Vec4::select(
                ahead,
                Vec4::splat(self.cap_end),
                Vec4::splat(self.cap_start),
            );
            let qa = beyond / cap;
            let over = (radial * radial + qa * qa).sqrt().max(Vec4::splat(1e-6));
            gauge = Vec4::select(capped, over, gauge);
            grad = Vec3x4::select(capped, (grad * radial + axis * (qa / cap)) / over, grad);
        }

        let slope = grad.length();
        let thinnest = side.min(anti_side).min(front).min(back);
        let flat = slope.cmple(Vec4::splat(1e-6));
        (
            Vec4::select(flat, -thinnest, ((gauge - 1.0) / slope).max(-thinnest)),
            Vec3x4::select(flat, front_axis, grad / slope),
        )
    }

    pub(super) fn aabb(&self) -> Aabb {
        let mut lo = Vec3::splat(f32::INFINITY);
        let mut hi = Vec3::splat(f32::NEG_INFINITY);
        let mut grow = |p: Vec3| {
            lo = lo.min(p);
            hi = hi.max(p);
        };
        for k in &self.knots {
            let [cs, cf, side, anti_side, front, back, _] = k.value;
            let c = self.start
                + self.axis * (k.t.clamp(0.0, 1.0) * self.length)
                + self.side_axis * cs
                + self.front_axis * cf;
            for s in [side, -anti_side] {
                for f in [front, -back] {
                    let corner = c + self.side_axis * s + self.front_axis * f;
                    grow(corner);
                    if k.t <= self.knots[0].t {
                        grow(corner - self.axis * self.cap_start);
                    }
                    if k.t >= self.knots[self.knots.len() - 1].t {
                        grow(corner + self.axis * self.cap_end);
                    }
                }
            }
        }
        // Sections may stop short of the axis ends, where the last outline continues.
        for (end, knot, cap) in [
            (self.start, &self.knots[0], -self.cap_start),
            (self.end(), &self.knots[self.knots.len() - 1], self.cap_end),
        ] {
            let widest = knot.value[2..6].iter().fold(0.0_f32, |m, w| m.max(*w));
            let r = Vec3::splat(widest);
            let c = end + self.side_axis * knot.value[0] + self.front_axis * knot.value[1];
            grow(c - r);
            grow(c + r);
            grow(c + self.axis * cap);
        }
        Aabb::new(lo, hi)
    }
}

/// Gauge of a superellipse at `q` half-widths `w` from its center, and the gradient along both.
#[inline]
fn superellipse(exponent: f32, [qs, qf]: [f32; 2], [ws, wf]: [f32; 2]) -> (f32, f32, f32) {
    // `q^(e - 1)` is `q^e / q`, which saves half of the powers.
    let (ps, pf) = (qs.powf(exponent), qf.powf(exponent));
    let sum = ps + pf;
    let k = sum.powf(1.0 / exponent);
    let scale = if k > 1e-6 { k / sum.max(1e-20) } else { 0.0 };
    (
        k,
        scale * ps / (qs.max(1e-9) * ws),
        scale * pf / (qf.max(1e-9) * wf),
    )
}

/// Steffen (1990) tangents: no overshoot between knots.
fn fill_monotone_tangents(knots: &mut [Knot]) {
    let n = knots.len();
    if n < 3 {
        return;
    }
    for i in 1..n - 1 {
        let h0 = (knots[i].t - knots[i - 1].t).max(1e-6);
        let h1 = (knots[i + 1].t - knots[i].t).max(1e-6);
        for c in 0..CHANNELS {
            let s0 = (knots[i].value[c] - knots[i - 1].value[c]) / h0;
            let s1 = (knots[i + 1].value[c] - knots[i].value[c]) / h1;
            knots[i].tangent[c] = if s0 * s1 <= 0.0 {
                0.0
            } else {
                let p = (s0 * h1 + s1 * h0) / (h0 + h1);
                p.signum() * p.abs().min(2.0 * s0.abs().min(s1.abs()))
            };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn calf() -> Loft {
        Loft::new(
            Vec3::new(0.0, 0.5, 0.0),
            Vec3::new(0.0, 0.1, 0.0),
            Vec3::Z,
            &[
                LoftSection::new(0.0, 0.05, 0.05, 0.05, 0.05),
                LoftSection::new(0.3, 0.055, 0.052, 0.044, 0.068),
                LoftSection::new(1.0, 0.034, 0.036, 0.038, 0.042),
            ],
        )
    }

    #[test]
    fn the_surface_passes_through_every_measured_half_width() {
        let loft = calf();
        let y = 0.5 - 0.3 * 0.4;
        for (p, what) in [
            (Vec3::new(0.055, y, 0.0), "outer"),
            (Vec3::new(-0.052, y, 0.0), "inner"),
            (Vec3::new(0.0, y, 0.044), "shin"),
            (Vec3::new(0.0, y, -0.068), "calf"),
        ] {
            let (d, g) = loft.eval_with_gradient(p);
            assert!(d.abs() < 1e-5, "{what}: distance {d}");
            assert!(
                g.dot(Vec3::new(p.x, 0.0, p.z)) > 0.0,
                "{what}: gradient {g}"
            );
        }
    }

    #[test]
    fn widths_never_overshoot_between_sections() {
        let loft = calf();
        for i in 0..=100 {
            let v = loft.sample(i as f32 / 100.0);
            assert!(
                v[5] <= 0.068 + 1e-6 && v[5] >= 0.042 - 1e-6,
                "back {}",
                v[5]
            );
        }
    }

    #[test]
    fn the_bounds_contain_the_surface() {
        let loft = calf();
        let b = loft.aabb();
        for i in 0..4000 {
            let h = |k: i32| relic_core::math::hash(i, k);
            let p = b.min - Vec3::splat(0.03)
                + (b.max - b.min + Vec3::splat(0.06)) * Vec3::new(h(0), h(1), h(2));
            if loft.eval_with_gradient(p).0 <= 0.0 {
                assert!(p.cmpge(b.min).all() && p.cmple(b.max).all(), "{p} outside");
            }
        }
    }
}
