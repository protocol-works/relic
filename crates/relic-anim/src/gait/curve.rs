//! Smooth scalar curves through keyed values, for joint angles over a gait cycle.

/// Monotone cubic (Steffen) through `(time, value)` keys: no overshoot between keys, and flat
/// where neighbors are equal.
#[derive(Clone, Debug)]
pub(super) struct Curve {
    keys: Vec<[f32; 2]>,
    slopes: Vec<f32>,
}

impl Curve {
    /// Keys in ascending time within `0.0..1.0`; the curve repeats with period one.
    pub(super) fn periodic(keys: &[[f32; 2]]) -> Self {
        let n = keys.len();
        // One key beyond each end closes the loop.
        let mut wrapped = Vec::with_capacity(n + 2);
        if let (Some(first), Some(last)) = (keys.first(), keys.last()) {
            wrapped.push([last[0] - 1.0, last[1]]);
            wrapped.extend_from_slice(keys);
            wrapped.push([first[0] + 1.0, first[1]]);
        }
        let slope = |a: [f32; 2], b: [f32; 2]| (b[1] - a[1]) / (b[0] - a[0]).max(1e-5);
        let mut slopes = vec![0.0; wrapped.len()];
        for i in 1..wrapped.len().saturating_sub(1) {
            let (a, b, c) = (wrapped[i - 1], wrapped[i], wrapped[i + 1]);
            let (s0, s1) = (slope(a, b), slope(b, c));
            if s0 * s1 > 0.0 {
                let (h0, h1) = (b[0] - a[0], c[0] - b[0]);
                let mean = (s0 * h1 + s1 * h0) / (h0 + h1).max(1e-5);
                slopes[i] = mean.signum() * mean.abs().min(2.0 * s0.abs().min(s1.abs()));
            }
        }
        if n > 0 {
            slopes[0] = slopes[n];
            slopes[n + 1] = slopes[1];
        }
        Self {
            keys: wrapped,
            slopes,
        }
    }

    /// Value at `u`, which may lie outside `0.0..1.0`.
    pub(super) fn at(&self, u: f32) -> f32 {
        if self.keys.len() < 2 {
            return 0.0;
        }
        let u = u.rem_euclid(1.0);
        let hi = self
            .keys
            .partition_point(|k| k[0] <= u)
            .clamp(1, self.keys.len() - 1);
        let ([t0, v0], [t1, v1]) = (self.keys[hi - 1], self.keys[hi]);
        let h = (t1 - t0).max(1e-5);
        hermite(
            ((u - t0) / h).clamp(0.0, 1.0),
            [v0, self.slopes[hi - 1] * h],
            [v1, self.slopes[hi] * h],
        )
    }
}

/// Cubic from value and slope `a` at `0.0` to value and slope `b` at `1.0`.
pub(super) fn hermite(t: f32, a: [f32; 2], b: [f32; 2]) -> f32 {
    let (t2, t3) = (t * t, t * t * t);
    a[0] * (2.0 * t3 - 3.0 * t2 + 1.0)
        + a[1] * (t3 - 2.0 * t2 + t)
        + b[0] * (3.0 * t2 - 2.0 * t3)
        + b[1] * (t3 - t2)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn periodic_curves_hit_their_keys_and_close_smoothly() {
        let c = Curve::periodic(&[[0.0, 1.0], [0.3, 5.0], [0.4, 5.0], [0.8, -2.0]]);
        for (u, v) in [(0.0, 1.0), (0.3, 5.0), (0.35, 5.0), (0.8, -2.0), (1.3, 5.0)] {
            assert!((c.at(u) - v).abs() < 1e-4, "{u}: {}", c.at(u));
        }
        let e = 1e-3;
        let before = (c.at(1.0 - 1e-6) - c.at(1.0 - e)) / e;
        let after = (c.at(e) - c.at(0.0)) / e;
        assert!((before - after).abs() < 0.5, "{before} {after}");
    }
}
