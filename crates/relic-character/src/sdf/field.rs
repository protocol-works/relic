//! Composite [`SdfField`] and scanline-culled uniform [`SdfGrid`] evaluation.

use glam::Vec3;
use relic_core::Aabb;

use crate::parallel::for_each_chunk;

use super::{FAR_SDF, SdfPrimitive, smax_poly, smin_gradient_controlled};

/// Boolean / smooth-blending operation combining an [`SdfPrimitive`] into an [`SdfField`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SdfBlendOp {
    /// Smooth `C^1` union with `blend_radius` and Gourmel gradient control (`0.0..=1.0`).
    SmoothUnion {
        /// Fillet blend radius in meters (`0.0` = sharp `min`).
        blend_radius: f32,
        /// Gradient opposition attenuation (`0.0` = isotropic `smin`, `1.0` = zero webbing across opposing faces).
        gradient_control: f32,
    },
    /// Smooth `C^1` subtraction carving cavities (eye sockets, clavicle hollows, grooves).
    SmoothSubtract {
        /// Fillet blend radius in meters.
        blend_radius: f32,
    },
}

/// One primitive entry inside an [`SdfField`], precomputing its padded influence bounding box.
#[derive(Clone, Debug, PartialEq)]
pub struct SdfEntry {
    /// Geometric SDF primitive.
    pub primitive: SdfPrimitive,
    /// Combination operator into the accumulated field.
    pub op: SdfBlendOp,
    pub(super) influence_aabb: Aabb,
}

/// Safety factor on how fast the blended field may change with the distance: its primitives are
/// only first-order approximations of a distance away from their surface.
const FAR_SLOPE: f32 = 1.7;

impl SdfEntry {
    /// Blends this entry into the distance and gradient `(d, g)` of those before it.
    #[inline]
    fn apply(&self, p: Vec3, (acc_d, acc_g): (f32, Vec3)) -> (f32, Vec3) {
        let (d, g) = self.primitive.eval_with_gradient(p);
        match self.op {
            SdfBlendOp::SmoothUnion {
                blend_radius,
                gradient_control,
            } => {
                if acc_d >= FAR_SDF * 0.5 {
                    (d, g)
                } else {
                    smin_gradient_controlled(acc_d, acc_g, d, g, blend_radius, gradient_control)
                }
            }
            SdfBlendOp::SmoothSubtract { blend_radius } => {
                if -d <= acc_d - blend_radius {
                    return (acc_d, acc_g);
                }
                let h = (0.5 - 0.5 * (acc_d + d) / blend_radius.max(1e-6)).clamp(0.0, 1.0);
                (
                    smax_poly(acc_d, -d, blend_radius),
                    (acc_g * (1.0 - h) - g * h).normalize_or(acc_g),
                )
            }
        }
    }
}

/// Composable implicit SDF volume built from skeletal sculpting primitives.
#[derive(Clone, Debug, Default)]
pub struct SdfField {
    entries: Vec<SdfEntry>,
    bounds: Option<Aabb>,
}

impl SdfField {
    /// Creates an empty SDF field.
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates an empty SDF field preallocated for `capacity` primitives.
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            entries: Vec::with_capacity(capacity),
            bounds: None,
        }
    }

    /// Number of sculpting primitives in the field.
    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the field contains zero primitives.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Slice of all sculpting entries.
    #[inline]
    pub fn entries(&self) -> &[SdfEntry] {
        &self.entries
    }

    /// Overall padded bounding box enclosing all union primitives (`None` if empty).
    #[inline]
    pub fn bounds(&self) -> Option<Aabb> {
        self.bounds
    }

    /// Appends a primitive with isotropic smooth union radius `blend_radius`.
    pub fn add_union(
        &mut self,
        primitive: impl Into<SdfPrimitive>,
        blend_radius: f32,
    ) -> &mut Self {
        self.add_entry(
            primitive,
            SdfBlendOp::SmoothUnion {
                blend_radius: blend_radius.max(0.0),
                gradient_control: 0.65,
            },
        )
    }

    /// Appends a primitive with explicit `blend_radius` and Gourmel `gradient_control` (`0.0..=1.0`).
    pub fn add_controlled_union(
        &mut self,
        primitive: impl Into<SdfPrimitive>,
        blend_radius: f32,
        gradient_control: f32,
    ) -> &mut Self {
        self.add_entry(
            primitive,
            SdfBlendOp::SmoothUnion {
                blend_radius: blend_radius.max(0.0),
                gradient_control: gradient_control.clamp(0.0, 1.0),
            },
        )
    }

    /// Appends a subtractive cavity primitive with smooth bevel `blend_radius`.
    pub fn add_subtract(
        &mut self,
        primitive: impl Into<SdfPrimitive>,
        blend_radius: f32,
    ) -> &mut Self {
        self.add_entry(
            primitive,
            SdfBlendOp::SmoothSubtract {
                blend_radius: blend_radius.max(0.0),
            },
        )
    }

    /// Appends a general `(primitive, op)` sculpting entry.
    pub fn add_entry(&mut self, primitive: impl Into<SdfPrimitive>, op: SdfBlendOp) -> &mut Self {
        let primitive = primitive.into();
        let base_aabb = primitive.local_aabb();
        let pad = match op {
            SdfBlendOp::SmoothUnion { blend_radius, .. } => Vec3::splat(blend_radius.max(0.0)),
            SdfBlendOp::SmoothSubtract { blend_radius } => Vec3::splat(blend_radius.max(0.0)),
        };
        let influence_aabb = Aabb::new(base_aabb.min - pad, base_aabb.max + pad);
        if matches!(op, SdfBlendOp::SmoothUnion { .. }) {
            self.bounds = Some(match self.bounds {
                Some(b) => Aabb::new(b.min.min(influence_aabb.min), b.max.max(influence_aabb.max)),
                None => influence_aabb,
            });
        }
        self.entries.push(SdfEntry {
            primitive,
            op,
            influence_aabb,
        });
        self
    }

    /// Evaluates the exact composite signed distance at `p` (`> 0` outside, `< 0` inside).
    pub fn sample(&self, p: Vec3) -> f32 {
        self.eval_near_band(p, FAR_SDF).0
    }

    /// Fast narrow-band `(signed_distance, unit_gradient)` evaluator around surface vertices (`|f| <= band`),
    /// skipping distant non-overlapping primitives via their precomputed influence AABBs.
    #[inline]
    pub fn eval_near_band(&self, p: Vec3, band: f32) -> (f32, Vec3) {
        let mut acc_d = FAR_SDF;
        let mut acc_g = Vec3::Y;
        for entry in &self.entries {
            let lo = entry.influence_aabb.min - Vec3::splat(band);
            let hi = entry.influence_aabb.max + Vec3::splat(band);
            if p.x < lo.x || p.x > hi.x || p.y < lo.y || p.y > hi.y || p.z < lo.z || p.z > hi.z {
                continue;
            }
            (acc_d, acc_g) = entry.apply(p, (acc_d, acc_g));
        }
        (acc_d, acc_g)
    }

    /// Distance at `p` to the blend of the entries at `indices`, exact below `band`.
    #[inline]
    fn blend<'a>(&self, p: Vec3, band: f32, indices: impl Iterator<Item = &'a usize>) -> f32 {
        let mut acc = (FAR_SDF, Vec3::Y);
        for &i in indices {
            let entry = &self.entries[i];
            // Carving out only matters where there is something.
            if matches!(entry.op, SdfBlendOp::SmoothSubtract { .. }) && acc.0 >= band {
                continue;
            }
            acc = entry.apply(p, acc);
        }
        acc.0
    }

    /// Evaluates the outward unit surface normal `∇f(p) / |∇f(p)|` via narrow-band AABB-culled
    /// symmetric tetrahedron finite differences.
    #[inline]
    pub fn normal_at(&self, p: Vec3, eps: f32) -> Vec3 {
        let h = eps.max(1e-4);
        let band = h * 4.0 + 0.06;
        let k0 = Vec3::new(1.0, -1.0, -1.0);
        let k1 = Vec3::new(-1.0, -1.0, 1.0);
        let k2 = Vec3::new(-1.0, 1.0, -1.0);
        let k3 = Vec3::new(1.0, 1.0, 1.0);
        let grad = k0 * self.eval_near_band(p + k0 * h, band).0
            + k1 * self.eval_near_band(p + k1 * h, band).0
            + k2 * self.eval_near_band(p + k2 * h, band).0
            + k3 * self.eval_near_band(p + k3 * h, band).0;
        grad.try_normalize().unwrap_or(Vec3::Y)
    }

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
        let h = voxel_size.max(0.002);
        let bounds = match (self.bounds, window) {
            (Some(b), Some(w)) => Some(Aabb::new(b.min.max(w.min), b.max.min(w.max)))
                .filter(|b| b.min.cmplt(b.max).all()),
            (b, _) => b,
        };
        let Some(bounds) = bounds else {
            return SdfGrid {
                axes: std::array::from_fn(|_| vec![0.0, h]),
                voxel_size: h,
                dims: [2, 2, 2],
                values: vec![FAR_SDF; 8],
            };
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
            .entries
            .iter()
            .map(|e| {
                Aabb::new(
                    e.influence_aabb.min - Vec3::splat(band),
                    e.influence_aabb.max + Vec3::splat(band),
                )
            })
            .collect();

        let mut values = vec![band; nx * ny * nz];
        // Most of the grid is far from the surface, where only the sign counts. Blocks of nodes
        // whose center is farther away than the surface can be from any of them are filled at once.
        const BLOCK: usize = 4;
        let layer = nx * ny;
        // The outermost layer of nodes stays outside, which closes the surface.
        for_each_chunk(
            &mut values[layer..(nz - 1) * layer],
            BLOCK * layer,
            |slab, values| {
                let z0 = 1 + slab * BLOCK;
                let z1 = z0 + values.len() / layer;
                let row_of = |iy: usize, iz: usize| ((iz - z0) * ny + iy) * nx;
                let mut near: Vec<usize> = Vec::with_capacity(self.entries.len());
                for y0 in (1..ny - 1).step_by(BLOCK) {
                    let y1 = (y0 + BLOCK).min(ny - 1);
                    for x0 in (1..nx - 1).step_by(BLOCK) {
                        let x1 = (x0 + BLOCK).min(nx - 1);
                        let lo = Vec3::new(xs[x0], ys[y0], zs[z0]);
                        let hi = Vec3::new(xs[x1 - 1], ys[y1 - 1], zs[z1 - 1]);
                        near.clear();
                        near.extend((0..self.entries.len()).filter(|&i| {
                            let bounds = &padded_aabbs[i];
                            bounds.min.cmple(hi).all() && bounds.max.cmpge(lo).all()
                        }));
                        if near.is_empty() {
                            continue;
                        }
                        let far = band + FAR_SLOPE * 0.5 * lo.distance(hi);
                        let center = self.blend(0.5 * (lo + hi), far, near.iter());
                        if center > far {
                            continue;
                        }
                        let inside = center < -far;
                        for (iz, &z) in (z0..z1).zip(&zs[z0..z1]) {
                            for (iy, &y) in (y0..y1).zip(&ys[y0..y1]) {
                                let row = row_of(iy, iz);
                                if inside {
                                    values[row + x0..row + x1].fill(center);
                                    continue;
                                }
                                for ix in x0..x1 {
                                    let p = Vec3::new(xs[ix], y, z);
                                    let here =
                                        near.iter().filter(|&&i| padded_aabbs[i].contains(p));
                                    values[row + ix] = self.blend(p, band, here).min(band);
                                }
                            }
                        }
                    }
                }
            },
        );

        let mut grid = SdfGrid {
            axes,
            voxel_size: h,
            dims: [nx, ny, nz],
            values,
        };
        grid.resolve_checkerboard_saddles();
        grid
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

    /// Asymptotic-decider cleanup resolving 2D `(-, +, -, +)` checkerboard saddle faces on thin
    /// sub-voxel filaments so single-vertex-per-cell Dual Surface Nets never emits duplicate
    /// pinch half-edges.
    pub(crate) fn resolve_checkerboard_saddles(&mut self) {
        let [nx, ny, nz] = self.dims;
        if nx < 3 || ny < 3 || nz < 3 {
            return;
        }
        // Converges in <= 3 micro-passes over interior sign-changing faces.
        for _ in 0..4 {
            let mut changed = false;
            // XY faces
            for iz in 1..(nz - 1) {
                for iy in 1..(ny - 2) {
                    for ix in 1..(nx - 2) {
                        changed |= self.fix_face_quad([
                            self.linear_index(ix, iy, iz),
                            self.linear_index(ix + 1, iy, iz),
                            self.linear_index(ix + 1, iy + 1, iz),
                            self.linear_index(ix, iy + 1, iz),
                        ]);
                    }
                }
            }
            // XZ faces
            for iz in 1..(nz - 2) {
                for iy in 1..(ny - 1) {
                    for ix in 1..(nx - 2) {
                        changed |= self.fix_face_quad([
                            self.linear_index(ix, iy, iz),
                            self.linear_index(ix + 1, iy, iz),
                            self.linear_index(ix + 1, iy, iz + 1),
                            self.linear_index(ix, iy, iz + 1),
                        ]);
                    }
                }
            }
            // YZ faces
            for iz in 1..(nz - 2) {
                for iy in 1..(ny - 2) {
                    for ix in 1..(nx - 1) {
                        changed |= self.fix_face_quad([
                            self.linear_index(ix, iy, iz),
                            self.linear_index(ix, iy + 1, iz),
                            self.linear_index(ix, iy + 1, iz + 1),
                            self.linear_index(ix, iy, iz + 1),
                        ]);
                    }
                }
            }
            if !changed {
                break;
            }
        }
    }

    #[inline]
    fn fix_face_quad(&mut self, idx: [usize; 4]) -> bool {
        let v0 = self.values[idx[0]];
        let v1 = self.values[idx[1]];
        if v0 > 0.0 && v1 > 0.0 {
            return false;
        }
        let s0 = v0 <= 0.0;
        let s1 = v1 <= 0.0;
        if s0 == s1 {
            return false;
        }
        let s2 = self.values[idx[2]] <= 0.0;
        if s0 != s2 {
            return false;
        }
        let s3 = self.values[idx[3]] <= 0.0;
        if s1 == s3 {
            // Flip the positive corner closest to 0 into `-1e-5` to connect the thin filament cleanly.
            let (p_a, p_b) = if !s0 {
                (idx[0], idx[2])
            } else {
                (idx[1], idx[3])
            };
            let pick = if self.values[p_a] <= self.values[p_b] {
                p_a
            } else {
                p_b
            };
            self.values[pick] = -1e-5;
            return true;
        }
        false
    }
}
