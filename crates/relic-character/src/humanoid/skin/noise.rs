//! Value and cell noise that is quick to follow along a row of the map.
//!
//! Neighboring texels mostly fall into the same cell of a lattice, whose random values are what
//! noise costs most to work out. So each layer remembers those of the last cell it was asked for.

use glam::Vec3;

/// One layer of smooth value noise in `0.0..=1.0`.
#[derive(Clone, Default)]
pub(super) struct Noise {
    cell: Option<[i32; 3]>,
    /// Values at the corners with the lower `x`, by `y + 2 * z`, and the way to the upper ones.
    corners: [[f32; 2]; 4],
}

impl Noise {
    pub(super) fn at(&mut self, p: Vec3) -> f32 {
        let floor = p.floor();
        let f = p - floor;
        let f = f * f * (Vec3::splat(3.0) - 2.0 * f);
        let cell = floor.to_array().map(|c| c as i32);
        if self.cell != Some(cell) {
            self.enter(cell);
        }
        let along = self.corners.map(|[a, rise]| a + rise * f.x);
        let mix = |a: f32, b: f32, t: f32| a + (b - a) * t;
        mix(
            mix(along[0], along[1], f.y),
            mix(along[2], along[3], f.y),
            f.z,
        )
    }

    fn enter(&mut self, cell: [i32; 3]) {
        let [x, y, z] = cell;
        self.corners = [(0, 0), (1, 0), (0, 1), (1, 1)].map(|(dy, dz)| {
            let a = scramble(x, y + dy, z + dz);
            [a, scramble(x + 1, y + dy, z + dz) - a]
        });
        self.cell = Some(cell);
    }
}

/// [`Noise`] at a single point.
pub(in crate::humanoid) fn noise(p: Vec3) -> f32 {
    Noise::default().at(p)
}

/// Scattered points, one per unit cell of a plane.
#[derive(Clone)]
pub(super) struct Cells {
    seed: i32,
    cell: Option<[i32; 2]>,
    /// The points of the cell and of the eight around it.
    x: [f32; 9],
    y: [f32; 9],
}

impl Cells {
    pub(super) fn new(seed: i32) -> Self {
        Self {
            seed,
            cell: None,
            x: [0.0; 9],
            y: [0.0; 9],
        }
    }

    /// Distances from `(x, y)` to the closest and second closest point.
    pub(super) fn at(&mut self, x: f32, y: f32) -> [f32; 2] {
        let cell = [x.floor() as i32, y.floor() as i32];
        if self.cell != Some(cell) {
            self.enter(cell);
        }
        let mut squares = [0.0; 9];
        for (i, square) in squares.iter_mut().enumerate() {
            let (dx, dy) = (self.x[i] - x, self.y[i] - y);
            *square = dx * dx + dy * dy;
        }
        // Squares decide which points come into question at all, with room for their rounding.
        let mut near = [f32::INFINITY; 2];
        for square in squares {
            near = insert(near, square);
        }
        let limit = near[1] * 1.0001;
        let mut best = [f32::INFINITY; 2];
        for (i, square) in squares.into_iter().enumerate() {
            if square <= limit {
                best = insert(best, (self.x[i] - x).hypot(self.y[i] - y));
            }
        }
        best
    }

    fn enter(&mut self, cell: [i32; 2]) {
        let [cx, cy] = cell;
        for i in 0..9 {
            let (ix, iy) = (cx + i as i32 % 3 - 1, cy + i as i32 / 3 - 1);
            self.x[i] = ix as f32 + scramble(ix, iy, self.seed);
            self.y[i] = iy as f32 + scramble(ix, iy, self.seed + 1);
        }
        self.cell = Some(cell);
    }
}

/// The two smallest of `best` and `d`, in order.
fn insert([first, second]: [f32; 2], d: f32) -> [f32; 2] {
    [first.min(d), second.min(first.max(d))]
}

/// Uniform value in `0.0..1.0` of an integer cell.
///
/// Integer mixing: the sine hash of `relic_core` repeats visibly over the many cells of a map.
fn scramble(x: i32, y: i32, z: i32) -> f32 {
    let mut h = (x as u32)
        .wrapping_mul(0x8da6_b343)
        .wrapping_add((y as u32).wrapping_mul(0xd816_3841))
        .wrapping_add((z as u32).wrapping_mul(0xcb1a_b31f));
    h = (h ^ (h >> 15)).wrapping_mul(0x2c1b_3c6d);
    h = (h ^ (h >> 12)).wrapping_mul(0x297a_2d39);
    ((h ^ (h >> 15)) >> 8) as f32 / (1 << 24) as f32
}

#[cfg(test)]
mod tests {
    use relic_core::math::hash;

    use super::*;

    /// A walk in steps much smaller than a cell, across many cells and back.
    fn walk() -> impl Iterator<Item = Vec3> {
        (0..6000).map(|i| {
            let t = i as f32 * 0.013;
            Vec3::new(
                20.0 * (0.21 * t).sin(),
                0.9 * t - 30.0,
                9.0 * (0.4 * t).cos(),
            ) + Vec3::splat(0.1 * hash(i, 1))
        })
    }

    #[test]
    fn a_layer_does_not_depend_on_where_it_was_before() {
        let mut layer = Noise::default();
        for p in walk() {
            assert_eq!(layer.at(p).to_bits(), noise(p).to_bits(), "at {p}");
            let cell = p.floor();
            let corner = noise(cell);
            let [x, y, z] = cell.to_array().map(|c| c as i32);
            assert_eq!(corner.to_bits(), scramble(x, y, z).to_bits(), "at {cell}");
        }
    }

    #[test]
    fn cells_find_the_closest_of_all_points_around() {
        let mut layer = Cells::new(11);
        for p in walk() {
            let (cx, cy) = (p.x.floor() as i32, p.y.floor() as i32);
            let mut distances = vec![];
            for (dx, dy) in (0..9).map(|i| (i % 3 - 1, i / 3 - 1)) {
                let (ix, iy) = (cx + dx, cy + dy);
                let px = ix as f32 + scramble(ix, iy, 11);
                let py = iy as f32 + scramble(ix, iy, 12);
                distances.push((px - p.x).hypot(py - p.y));
            }
            distances.sort_by(f32::total_cmp);
            let closest = [distances[0], distances[1]].map(f32::to_bits);
            assert_eq!(layer.at(p.x, p.y).map(f32::to_bits), closest, "at {p}");
        }
    }
}
