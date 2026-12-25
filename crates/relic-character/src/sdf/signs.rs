//! Which nodes of an [`SdfGrid`] lie inside, one bit each, so that the few cells and faces the
//! surface passes through are found 64 at a time.

use std::ops::Range;

use super::SdfGrid;
use crate::parallel::for_each_chunk;

const BITS: usize = u64::BITS as usize;

/// Inside flags of a grid, in rows along X.
pub(crate) struct SignRows {
    /// Words per row.
    stride: usize,
    ny: usize,
    bits: Vec<u64>,
}

impl SignRows {
    /// Marks every node of `grid` whose value is not positive.
    pub(crate) fn new(grid: &SdfGrid) -> Self {
        let [nx, ny, nz] = grid.dims;
        let stride = nx.div_ceil(BITS).max(1);
        let mut bits = vec![0_u64; stride * ny * nz];
        let rows = ny.max(1) * 8;
        for_each_chunk(&mut bits, stride * rows, |at, bits| {
            let values = &grid.values[at * rows * nx..];
            for (row, values) in bits.chunks_mut(stride).zip(values.chunks(nx)) {
                for (word, values) in row.iter_mut().zip(values.chunks(BITS)) {
                    *word = values
                        .iter()
                        .rev()
                        .fold(0, |word, &v| word << 1 | u64::from(v <= 0.0));
                }
            }
        });
        Self { stride, ny, bits }
    }

    /// Words per row.
    pub(crate) const fn words(&self) -> usize {
        self.stride
    }

    /// Flags of 64 nodes of row `(iy, iz)`, the lowest bit first.
    #[inline]
    pub(crate) fn word(&self, w: usize, iy: usize, iz: usize) -> u64 {
        self.bits[(iz * self.ny + iy) * self.stride + w]
    }

    /// Like [`Self::word`] for the nodes one further along the row.
    #[inline]
    pub(crate) fn next(&self, w: usize, iy: usize, iz: usize) -> u64 {
        let beyond = if w + 1 < self.stride {
            self.word(w + 1, iy, iz) << (BITS - 1)
        } else {
            0
        };
        self.word(w, iy, iz) >> 1 | beyond
    }

    /// Marks the node with linear index `ix + nx * row` as inside.
    fn mark(&mut self, ix: usize, row: usize) {
        self.bits[row * self.stride + ix / BITS] |= 1 << (ix % BITS);
    }
}

/// The part of word `w` that stands for the positions in `range`.
#[inline]
pub(crate) fn within(w: usize, range: &Range<usize>) -> u64 {
    let start = w * BITS;
    let below = |end: usize| match end.saturating_sub(start) {
        n if n >= BITS => u64::MAX,
        n => (1 << n) - 1,
    };
    below(range.end) & !below(range.start)
}

/// Positions of the set bits of word `w`, ascending.
#[inline]
pub(crate) fn positions(w: usize, mut bits: u64) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        (bits != 0).then(|| {
            let at = w * BITS + bits.trailing_zeros() as usize;
            bits &= bits - 1;
            at
        })
    })
}

/// The plane a grid face lies in.
#[derive(Clone, Copy)]
enum Plane {
    Xy,
    Xz,
    Yz,
}

impl SdfGrid {
    /// Asymptotic-decider cleanup resolving 2D `(-, +, -, +)` checkerboard saddle faces on thin
    /// sub-voxel filaments so single-vertex-per-cell Dual Surface Nets never emits duplicate
    /// pinch half-edges.
    ///
    /// `signs` are those of this grid and stay so. Returns whether there was any such face.
    pub(super) fn resolve_saddles(&mut self, signs: &mut SignRows) -> bool {
        let [nx, ny, nz] = self.dims;
        if nx < 3 || ny < 3 || nz < 3 {
            return false;
        }
        let mut any = false;
        // Converges in <= 3 micro-passes over interior sign-changing faces.
        for _ in 0..4 {
            let mut changed = false;
            for (plane, x, y, z) in [
                (Plane::Xy, 1..nx - 2, 1..ny - 2, 1..nz - 1),
                (Plane::Xz, 1..nx - 2, 1..ny - 1, 1..nz - 2),
                (Plane::Yz, 1..nx - 1, 1..ny - 2, 1..nz - 2),
            ] {
                for iz in z {
                    for iy in y.clone() {
                        changed |= self.resolve_row(signs, plane, &x, iy, iz);
                    }
                }
            }
            if !changed {
                break;
            }
            any = true;
        }
        any
    }

    /// [`Self::resolve_saddles`] for a grid sampled by a test.
    #[cfg(test)]
    pub(crate) fn resolve_checkerboard_saddles(&mut self) {
        let mut signs = SignRows::new(self);
        self.resolve_saddles(&mut signs);
    }

    /// Resolves the faces of one row, in ascending order since each may change the next.
    fn resolve_row(
        &mut self,
        signs: &mut SignRows,
        plane: Plane,
        x: &Range<usize>,
        iy: usize,
        iz: usize,
    ) -> bool {
        let mut changed = false;
        for w in 0..signs.words() {
            let mut todo = within(w, x);
            loop {
                // Signs around the face, in order.
                let [a, b, c, d] = match plane {
                    Plane::Xy => [
                        signs.word(w, iy, iz),
                        signs.next(w, iy, iz),
                        signs.next(w, iy + 1, iz),
                        signs.word(w, iy + 1, iz),
                    ],
                    Plane::Xz => [
                        signs.word(w, iy, iz),
                        signs.next(w, iy, iz),
                        signs.next(w, iy, iz + 1),
                        signs.word(w, iy, iz + 1),
                    ],
                    Plane::Yz => [
                        signs.word(w, iy, iz),
                        signs.word(w, iy + 1, iz),
                        signs.word(w, iy + 1, iz + 1),
                        signs.word(w, iy, iz + 1),
                    ],
                };
                let saddles = (a ^ b) & !(a ^ c) & !(b ^ d) & todo;
                let Some(ix) = positions(w, saddles).next() else {
                    break;
                };
                let corners = match plane {
                    Plane::Xy => [
                        self.linear_index(ix, iy, iz),
                        self.linear_index(ix + 1, iy, iz),
                        self.linear_index(ix + 1, iy + 1, iz),
                        self.linear_index(ix, iy + 1, iz),
                    ],
                    Plane::Xz => [
                        self.linear_index(ix, iy, iz),
                        self.linear_index(ix + 1, iy, iz),
                        self.linear_index(ix + 1, iy, iz + 1),
                        self.linear_index(ix, iy, iz + 1),
                    ],
                    Plane::Yz => [
                        self.linear_index(ix, iy, iz),
                        self.linear_index(ix, iy + 1, iz),
                        self.linear_index(ix, iy + 1, iz + 1),
                        self.linear_index(ix, iy, iz + 1),
                    ],
                };
                let pick = self.connect_saddle(corners);
                signs.mark(pick % self.dims[0], pick / self.dims[0]);
                changed = true;
                // Everything up to this face is done.
                todo &= !within(w, &(0..ix + 1));
            }
        }
        changed
    }

    /// Flips the positive corner of a saddle that is closest to zero into `-1e-5`, which connects
    /// the thin filament cleanly, and returns its index.
    fn connect_saddle(&mut self, corners: [usize; 4]) -> usize {
        let (a, b) = if self.values[corners[0]] > 0.0 {
            (corners[0], corners[2])
        } else {
            (corners[1], corners[3])
        };
        let pick = if self.values[a] <= self.values[b] {
            a
        } else {
            b
        };
        self.values[pick] = -1e-5;
        pick
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use relic_core::math::hash;

    /// A grid of noise, wider than one word of flags.
    fn noise() -> SdfGrid {
        let dims = [131, 9, 8];
        SdfGrid {
            axes: dims.map(|n| (0..n).map(|i| i as f32).collect()),
            voxel_size: 1.0,
            dims,
            values: (0..dims.iter().product::<usize>())
                .map(|i| hash(i as i32, 3) - 0.4)
                .collect(),
        }
    }

    #[test]
    fn flags_follow_the_values_and_their_neighbors() {
        let grid = noise();
        let signs = SignRows::new(&grid);
        let [nx, ny, nz] = grid.dims;
        for iz in 0..nz {
            for iy in 0..ny {
                let inside = |ix: usize| ix < nx && grid.get(ix, iy, iz) <= 0.0;
                for ix in 0..nx {
                    let (w, bit) = (ix / BITS, ix % BITS);
                    let flag = |word: u64| word >> bit & 1 == 1;
                    assert_eq!(flag(signs.word(w, iy, iz)), inside(ix));
                    assert_eq!(flag(signs.next(w, iy, iz)), inside(ix + 1));
                }
                let row = (0..signs.words())
                    .flat_map(|w| positions(w, signs.word(w, iy, iz) & within(w, &(5..nx - 2))));
                assert!(row.eq((5..nx - 2).filter(|&ix| inside(ix))));
            }
        }
    }

    /// Each repaired face may create or mend the next one, so the order is part of the result.
    #[test]
    fn saddles_are_resolved_as_if_faces_were_visited_one_by_one() {
        let mut grid = noise();
        let mut expected = grid.clone();
        let [nx, ny, nz] = grid.dims;
        for _ in 0..4 {
            let mut changed = false;
            for (u, v, end) in [
                ([1, 0, 0], [0, 1, 0], [nx - 2, ny - 2, nz - 1]),
                ([1, 0, 0], [0, 0, 1], [nx - 2, ny - 1, nz - 2]),
                ([0, 1, 0], [0, 0, 1], [nx - 1, ny - 2, nz - 2]),
            ] {
                for iz in 1..end[2] {
                    for iy in 1..end[1] {
                        for ix in 1..end[0] {
                            let at = |a: usize, b: usize| {
                                expected.linear_index(
                                    ix + a * u[0] + b * v[0],
                                    iy + a * u[1] + b * v[1],
                                    iz + a * u[2] + b * v[2],
                                )
                            };
                            let corners = [at(0, 0), at(1, 0), at(1, 1), at(0, 1)];
                            let [a, b, c, d] = corners.map(|i| expected.values[i] <= 0.0);
                            if a == c && b == d && a != b {
                                expected.connect_saddle(corners);
                                changed = true;
                            }
                        }
                    }
                }
            }
            if !changed {
                break;
            }
        }
        let mut signs = SignRows::new(&grid);
        assert!(grid.resolve_saddles(&mut signs));
        assert_eq!(grid.values, expected.values);
        assert_eq!(signs.bits, SignRows::new(&grid).bits);
    }
}
