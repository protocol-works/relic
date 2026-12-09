//! Morton-order spatial index used to keep ear tests local on large polygons.

use glam::Vec2;

/// Quantization of the polygon's bounding box onto a `32768 x 32768` Morton grid.
#[derive(Clone, Copy, Debug)]
pub(super) struct Grid {
    min_x: f64,
    min_y: f64,
    /// Grid cells per unit length.
    scale: f64,
}

impl Grid {
    pub(super) fn covering<'a>(rings: impl Iterator<Item = &'a [Vec2]>) -> Option<Self> {
        let (mut lo, mut hi) = (Vec2::INFINITY, Vec2::NEG_INFINITY);
        for &p in rings.flatten() {
            lo = lo.min(p);
            hi = hi.max(p);
        }
        let extent = f64::from((hi - lo).max_element());
        (extent.is_finite() && extent > 0.0).then(|| Self {
            min_x: f64::from(lo.x),
            min_y: f64::from(lo.y),
            scale: 32767.0 / extent,
        })
    }

    /// Interleaves the 15-bit cell coordinates of `(x, y)` into one Morton code. Monotonic in
    /// both axes, so every point inside a box has a code between those of the box's corners.
    pub(super) fn z_order(&self, x: f64, y: f64) -> u32 {
        let spread = |value: f64| -> u32 {
            let mut v = value.clamp(0.0, 32767.0) as u32;
            v = (v | (v << 8)) & 0x00FF_00FF;
            v = (v | (v << 4)) & 0x0F0F_0F0F;
            v = (v | (v << 2)) & 0x3333_3333;
            (v | (v << 1)) & 0x5555_5555
        };
        spread((x - self.min_x) * self.scale) | (spread((y - self.min_y) * self.scale) << 1)
    }
}
