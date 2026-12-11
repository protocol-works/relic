//! Small scalar helpers shared across Relic crates.

/// Clamps `v` into `0.0..=1.0`.
#[inline]
pub fn clamp01(v: f32) -> f32 {
    v.clamp(0.0, 1.0)
}

/// Hermite smoothstep between `edge0` and `edge1` (GLSL semantics, edges may be reversed).
#[inline]
pub fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let span = edge1 - edge0;
    if span.abs() < f32::EPSILON {
        return if x < edge0 { 0.0 } else { 1.0 };
    }
    let t = clamp01((x - edge0) / span);
    t * t * (3.0 - 2.0 * t)
}

/// Fractional part (`v - floor(v)`), always in `0.0..1.0`.
#[inline]
pub fn fract(v: f32) -> f32 {
    v - v.floor()
}

/// Cubic ease-out over `0..=1` (input is clamped).
#[inline]
pub fn ease_out_cubic(v: f32) -> f32 {
    1.0 - (1.0 - clamp01(v)).powi(3)
}

/// Deterministic pseudo-random number in `0.0..1.0` for an `(index, channel)` pair.
///
/// This is the classic `fract(sin(x) * 43758.5453)` shader hash: stable across
/// platforms for the small integer inputs Relic uses, and free of global state.
#[inline]
pub fn hash(index: i32, channel: i32) -> f32 {
    fract(((index as f32) * 127.1 + (channel as f32) * 311.7 + 0.5).sin() * 43_758.547)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smoothstep_is_clamped_and_monotonic() {
        assert!(smoothstep(0.0, 1.0, -1.0).abs() < 1e-6);
        assert!((smoothstep(0.0, 1.0, 2.0) - 1.0).abs() < 1e-6);
        assert!((smoothstep(0.0, 1.0, 0.5) - 0.5).abs() < 1e-6);
        assert!(smoothstep(0.0, 1.0, 0.3) < smoothstep(0.0, 1.0, 0.4));
        // Reversed edges fall instead of rise.
        assert!(smoothstep(1.0, 0.0, 0.2) > smoothstep(1.0, 0.0, 0.8));
    }

    #[test]
    fn hash_is_deterministic_and_in_unit_range() {
        for i in -64..64 {
            let h = hash(i, 7);
            assert!((0.0..1.0).contains(&h));
            assert!((h - hash(i, 7)).abs() < f32::EPSILON);
        }
    }
}
