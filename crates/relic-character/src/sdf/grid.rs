//! Sampling of an [`SdfField`] on a rectilinear [`SdfGrid`], finer where detail is.

use glam::{Vec3, Vec4};
use relic_core::Aabb;

use super::lanes::Vec3x4;
use super::{FAR_SDF, SdfField, SignRows};
use crate::parallel::for_each_chunk;

/// Safety factor on how fast the blended field may change with the distance: its primitives are
/// only first-order approximations of a distance away from their surface.
const FAR_SLOPE: f32 = 1.7;

impl SdfField {
    /// Evaluates a padded uniform 3D [`SdfGrid`] at spacing `voxel_size` using `(iy, iz)` scanline
    /// bounding-box interval culling so empty space and non-overlapping limbs are skipped in `O(1)`.
    pub fn evaluate_grid(&self, voxel_size: f32) -> SdfGrid {
        self.evaluate_graded_grid(voxel_size, &[])
    }

    /// Like [`Self::evaluate_grid`], with finer spacing inside each of `regions`.
    ///
    /// The grid stays rectilinear: every region refines the grid lines of its three axis
    /// intervals, and the spacing grades smoothly back to `voxel_size` outside them. One closed
    /// mesh can so carry a face and fingers beside a coarse torso, with no seam to stitch.
    pub fn evaluate_graded_grid(&self, voxel_size: f32, regions: &[DetailRegion]) -> SdfGrid {
        self.evaluate_graded_grid_within(voxel_size, regions, None)
    }

    /// Like [`Self::evaluate_graded_grid`] for the part of the field inside `window` only. The
    /// surface is closed off where it leaves the window.
    pub fn evaluate_graded_grid_within(
        &self,
        voxel_size: f32,
        regions: &[DetailRegion],
        window: Option<Aabb>,
    ) -> SdfGrid {
        self.sample_grid_within(voxel_size, regions, window).0
    }

    /// [`Self::evaluate_graded_grid_within`], and which nodes lie inside.
    pub(crate) fn sample_grid_within(
        &self,
        voxel_size: f32,
        regions: &[DetailRegion],
        window: Option<Aabb>,
    ) -> (SdfGrid, SignRows) {
        let h = voxel_size.max(0.002);
        let bounds = match (self.bounds(), window) {
            (Some(b), Some(w)) => Some(Aabb::new(b.min.max(w.min), b.max.min(w.max)))
                .filter(|b| b.min.cmplt(b.max).all()),
            (b, _) => b,
        };
        let Some(bounds) = bounds else {
            let grid = SdfGrid {
                axes: std::array::from_fn(|_| vec![0.0, h]),
                voxel_size: h,
                dims: [2, 2, 2],
                values: vec![FAR_SDF; 8],
            };
            let signs = SignRows::new(&grid);
            return (grid, signs);
        };
        let margin = h * 2.25;
        let axes: [Vec<f32>; 3] = std::array::from_fn(|axis| {
            graded_axis(
                bounds.min[axis] - margin,
                bounds.max[axis] + margin,
                h,
                regions
                    .iter()
                    .map(|r| (r.bounds.min[axis], r.bounds.max[axis], r.voxel_size)),
            )
        });
        let [xs, ys, zs] = &axes;
        let (nx, ny, nz) = (xs.len(), ys.len(), zs.len());

        let band = h * 1.65;
        let padded_aabbs: Vec<Aabb> = self
            .entries()
            .iter()
            .map(|e| {
                Aabb::new(
                    e.influence_aabb.min - Vec3::splat(band),
                    e.influence_aabb.max + Vec3::splat(band),
                )
            })
            .collect();

        let sampler = BlockSampler {
            field: self,
            axes: &axes,
            band,
            padded_aabbs,
        };
        let mut values = vec![band; nx * ny * nz];
        let layer = nx * ny;
        // The outermost layer of nodes stays outside, which closes the surface.
        for_each_chunk(
            &mut values[layer..(nz - 1) * layer],
            BLOCK * layer,
            |slab, values| sampler.fill_slab(1 + slab * BLOCK, values),
        );

        let mut grid = SdfGrid {
            axes,
            voxel_size: h,
            dims: [nx, ny, nz],
            values,
        };
        let mut signs = SignRows::new(&grid);
        grid.resolve_saddles(&mut signs);
        (grid, signs)
    }
}

/// Nodes along each side of a block.
const BLOCK: usize = 4;

/// Fills a grid block by block. Most of it is far from the surface, where only the sign counts:
/// blocks whose center is farther away than the surface can be from any of their nodes are filled
/// at once.
struct BlockSampler<'a> {
    field: &'a SdfField,
    axes: &'a [Vec<f32>; 3],
    band: f32,
    /// Boxes outside of which an entry is farther than the band.
    padded_aabbs: Vec<Aabb>,
}

/// Consecutive grid lines of one axis.
#[derive(Clone, Copy)]
struct Span {
    from: usize,
    to: usize,
    lo: f32,
    hi: f32,
}

impl Span {
    /// Up to `len` lines from `from`, stopping short of `end`.
    #[inline]
    fn new(lines: &[f32], from: usize, len: usize, end: usize) -> Self {
        let to = (from + len).min(end);
        Self {
            from,
            to,
            lo: lines[from],
            hi: lines[to - 1],
        }
    }

    /// The entries of `ids` whose box overlaps the span along `axis`.
    fn overlapping(self, ids: &[usize], boxes: &[Aabb], axis: usize, out: &mut Vec<usize>) {
        out.clear();
        out.extend(
            ids.iter()
                .copied()
                .filter(|&i| boxes[i].min[axis] <= self.hi && boxes[i].max[axis] >= self.lo),
        );
    }
}

/// Half the diagonal of a box of grid lines.
fn half_diagonal([x, y, z]: [Span; 3]) -> f32 {
    0.5 * Vec3::new(x.lo, y.lo, z.lo).distance(Vec3::new(x.hi, y.hi, z.hi))
}

/// Center of a box of grid lines.
fn middle([x, y, z]: [Span; 3]) -> Vec3 {
    0.5 * (Vec3::new(x.lo, y.lo, z.lo) + Vec3::new(x.hi, y.hi, z.hi))
}

impl BlockSampler<'_> {
    /// Fills the layers of nodes from `z0` on, whose `values` are given.
    fn fill_slab(&self, z0: usize, values: &mut [f32]) {
        let [xs, ys, zs] = self.axes;
        let (nx, ny) = (xs.len(), ys.len());
        let z = Span::new(zs, z0, values.len() / (nx * ny), zs.len());
        let all: Vec<usize> = (0..self.padded_aabbs.len()).collect();
        let [mut in_slab, mut in_row, mut near] = [const { Vec::new() }; 3];
        z.overlapping(&all, &self.padded_aabbs, 2, &mut in_slab);
        for y0 in (1..ny - 1).step_by(BLOCK) {
            let y = Span::new(ys, y0, BLOCK, ny - 1);
            y.overlapping(&in_slab, &self.padded_aabbs, 1, &mut in_row);
            for x0 in (1..nx - 1).step_by(BLOCK) {
                let x = Span::new(xs, x0, BLOCK, nx - 1);
                x.overlapping(&in_row, &self.padded_aabbs, 0, &mut near);
                if !near.is_empty() {
                    self.fill_block([x, y, z], &near, values);
                }
            }
        }
    }

    /// Fills one block, which only the entries at `near` can reach.
    fn fill_block(&self, block: [Span; 3], near: &[usize], values: &mut [f32]) {
        let [xs, ys, zs] = self.axes;
        let [x, y, z] = block;
        let far = self.band + FAR_SLOPE * half_diagonal(block);
        let center = self.field.blend(middle(block), far, near);
        if center > far {
            return;
        }
        let inside = center < -far;
        // A block cut off by the border repeats its last node.
        let line = Vec4::from_array(std::array::from_fn(|i| xs[(x.from + i).min(x.to - 1)]));
        for (iz, &depth) in zs.iter().enumerate().take(z.to).skip(z.from) {
            for iy in y.from..y.to {
                let row = ((iz - z.from) * ys.len() + iy) * xs.len();
                let row = &mut values[row + x.from..row + x.to];
                if inside {
                    row.fill(center);
                    continue;
                }
                let p = Vec3x4 {
                    x: line,
                    y: Vec4::splat(ys[iy]),
                    z: Vec4::splat(depth),
                };
                let d = self
                    .field
                    .blend_lanes(p, self.band, near, &self.padded_aabbs);
                let d = d.min(Vec4::splat(self.band)).to_array();
                row.copy_from_slice(&d[..row.len()]);
            }
        }
    }
}

/// A box that [`SdfField::evaluate_graded_grid`] samples more finely than the rest of the grid.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DetailRegion {
    /// Model-space extent of the detail.
    pub bounds: Aabb,
    /// Grid spacing inside the box, in meters.
    pub voxel_size: f32,
}

impl DetailRegion {
    /// Refines the grid to `voxel_size` within `half_extent` of `center`.
    pub fn around(center: Vec3, half_extent: Vec3, voxel_size: f32) -> Self {
        Self {
            bounds: Aabb::new(center - half_extent, center + half_extent),
            voxel_size: voxel_size.max(0.0005),
        }
    }
}

/// Growth of the spacing per meter away from a refined interval.
const SPACING_GROWTH: f32 = 0.22;

/// Grid lines from `lo` to beyond `hi`, `h` apart, closer inside the refined intervals.
fn graded_axis(
    lo: f32,
    hi: f32,
    h: f32,
    refined: impl Iterator<Item = (f32, f32, f32)>,
) -> Vec<f32> {
    let refined: Vec<_> = refined.filter(|&(.., fine)| fine < h).collect();
    let spacing = |x: f32| {
        refined.iter().fold(h, |best, &(a, b, fine)| {
            let away = (a - x).max(x - b).max(0.0);
            best.min(fine + away * SPACING_GROWTH)
        })
    };
    let mut lines = vec![lo];
    let mut x = lo;
    while x < hi || lines.len() < 4 {
        // Midpoint rule, so that a line never steps over the edge of a refined interval.
        x += spacing(x + 0.5 * spacing(x)).min(spacing(x) * (1.0 + SPACING_GROWTH));
        lines.push(x);
    }
    // Symmetric intervals give symmetric lines, which keeps mirrored anatomy mirrored.
    if (lo + hi).abs() < h * 0.01 {
        // An even count puts a cell, and with it the vertices, on the plane of symmetry.
        if lines.len() % 2 == 1 {
            lines.push(x + spacing(x));
        }
        let n = lines.len();
        let mirrored: Vec<f32> = (0..n)
            .map(|i| 0.5 * (lines[i] - lines[n - 1 - i]))
            .collect();
        return mirrored;
    }
    lines
}

/// Rectilinear 3D grid of signed distances reused by Dual Surface Nets and Geodesic Voxel Binding.
#[derive(Clone, Debug)]
pub struct SdfGrid {
    /// Model-space coordinates of the grid lines along X, Y and Z, ascending.
    pub axes: [Vec<f32>; 3],
    /// Coarsest spacing between adjacent grid lines in meters.
    pub voxel_size: f32,
    /// Grid corner counts `[nx, ny, nz]`.
    pub dims: [usize; 3],
    /// Flat row-major (`(iz * ny + iy) * nx + ix`) signed distance samples.
    pub values: Vec<f32>,
}

impl SdfGrid {
    /// Linear index into [`Self::values`] for corner `(ix, iy, iz)`.
    #[inline]
    pub const fn linear_index(&self, ix: usize, iy: usize, iz: usize) -> usize {
        (iz * self.dims[1] + iy) * self.dims[0] + ix
    }

    /// Model-space coordinates of grid corner `(ix, iy, iz)`.
    #[inline]
    pub fn voxel_pos(&self, ix: usize, iy: usize, iz: usize) -> Vec3 {
        Vec3::new(self.axes[0][ix], self.axes[1][iy], self.axes[2][iz])
    }

    /// Size of the cell whose lowest corner is `(cx, cy, cz)`.
    #[inline]
    pub fn cell_size(&self, cx: usize, cy: usize, cz: usize) -> Vec3 {
        self.voxel_pos(cx + 1, cy + 1, cz + 1) - self.voxel_pos(cx, cy, cz)
    }

    /// Lowest corner of the cell that contains `p`, clamped to the grid.
    #[inline]
    pub fn cell_of(&self, p: Vec3) -> [usize; 3] {
        std::array::from_fn(|axis| {
            self.axes[axis]
                .partition_point(|&line| line <= p[axis])
                .saturating_sub(1)
                .min(self.dims[axis] - 2)
        })
    }

    /// The same samples with only as many grid lines as keep them `spacing` apart.
    pub(crate) fn thinned(&self, spacing: f32) -> Self {
        let kept: [Vec<usize>; 3] = std::array::from_fn(|axis| {
            let lines = &self.axes[axis];
            let mut kept = vec![0];
            let mut last = 0;
            for i in 1..lines.len() {
                // The next line would already be too far.
                let overshoots = lines.get(i + 1).is_none_or(|x| x - lines[last] > spacing);
                if overshoots {
                    kept.push(i);
                    last = i;
                }
            }
            kept
        });
        let dims = [0, 1, 2].map(|axis| kept[axis].len());
        let mut values = Vec::with_capacity(dims.iter().product());
        for &iz in &kept[2] {
            for &iy in &kept[1] {
                values.extend(
                    kept[0]
                        .iter()
                        .map(|&ix| self.values[self.linear_index(ix, iy, iz)]),
                );
            }
        }
        Self {
            axes: std::array::from_fn(|axis| {
                kept[axis].iter().map(|&i| self.axes[axis][i]).collect()
            }),
            voxel_size: self.voxel_size,
            dims,
            values,
        }
    }

    /// Signed distance at grid corner `(ix, iy, iz)` (`FAR_SDF` if out of bounds).
    #[inline]
    pub fn get(&self, ix: usize, iy: usize, iz: usize) -> f32 {
        if ix < self.dims[0] && iy < self.dims[1] && iz < self.dims[2] {
            self.values[self.linear_index(ix, iy, iz)]
        } else {
            FAR_SDF
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sdf::SdfPrimitive;

    /// Values next to the surface place its vertices, so filling blocks must leave them
    /// alone, also where a sharp dent makes the distance jump.
    #[test]
    fn nodes_next_to_the_surface_are_exact() {
        let mut field = SdfField::new();
        let ball = |x: f32, r: f32| SdfPrimitive::ellipsoid(Vec3::X * x, Vec3::splat(r));
        field.add_union(ball(-0.05, 0.10), 0.0);
        field.add_union(ball(0.09, 0.05), 0.03);
        field.add_subtract(ball(0.0, 0.03), 0.002);
        field.add_subtract(
            SdfPrimitive::capsule(
                Vec3::new(-0.05, 0.0, 0.0),
                Vec3::new(-0.05, 0.2, 0.0),
                0.006,
            ),
            0.0,
        );
        let detail = DetailRegion::around(Vec3::Y * 0.05, Vec3::splat(0.04), 0.002);
        let grid = field.evaluate_graded_grid(0.011, &[detail]);
        let band = grid.voxel_size * 1.65;
        let [nx, ny, nz] = grid.dims;
        let steps = [1, nx, nx * ny];
        let (mut next_to, mut filled) = (0, 0);
        for iz in 1..nz - 1 {
            for iy in 1..ny - 1 {
                for ix in 1..nx - 1 {
                    let i = grid.linear_index(ix, iy, iz);
                    let value = grid.values[i];
                    let p = grid.voxel_pos(ix, iy, iz);
                    let exact = field.eval_near_band(p, band).0.min(band);
                    let inside = |i: usize| grid.values[i] <= 0.0;
                    assert_eq!(inside(i), exact <= 0.0, "at {p}: {value} or {exact}");
                    if steps
                        .iter()
                        .any(|s| inside(i - s) != inside(i) || inside(i + s) != inside(i))
                    {
                        assert_eq!(value, exact, "at {p}");
                        next_to += 1;
                    } else {
                        filled += u32::from(value.to_bits() != exact.to_bits());
                    }
                }
            }
        }
        assert!(
            next_to > 1_000 && filled > 1_000,
            "{next_to} next to, {filled} filled"
        );
    }
}
