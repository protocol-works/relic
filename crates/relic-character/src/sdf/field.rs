//! Composite [`SdfField`] and scanline-culled uniform [`SdfGrid`] evaluation.

use glam::Vec3;
use relic_core::Aabb;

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
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SdfEntry {
    /// Geometric SDF primitive.
    pub primitive: SdfPrimitive,
    /// Combination operator into the accumulated field.
    pub op: SdfBlendOp,
    pub(super) influence_aabb: Aabb,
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
    pub fn add_union(&mut self, primitive: SdfPrimitive, blend_radius: f32) -> &mut Self {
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
        primitive: SdfPrimitive,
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
    pub fn add_subtract(&mut self, primitive: SdfPrimitive, blend_radius: f32) -> &mut Self {
        self.add_entry(
            primitive,
            SdfBlendOp::SmoothSubtract {
                blend_radius: blend_radius.max(0.0),
            },
        )
    }

    /// Appends a general `(primitive, op)` sculpting entry.
    pub fn add_entry(&mut self, primitive: SdfPrimitive, op: SdfBlendOp) -> &mut Self {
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
            match entry.op {
                SdfBlendOp::SmoothUnion {
                    blend_radius,
                    gradient_control,
                } => {
                    let (d, g) = entry.primitive.eval_with_gradient(p);
                    if acc_d >= FAR_SDF * 0.5 {
                        acc_d = d;
                        acc_g = g;
                    } else {
                        (acc_d, acc_g) = smin_gradient_controlled(
                            acc_d,
                            acc_g,
                            d,
                            g,
                            blend_radius,
                            gradient_control,
                        );
                    }
                }
                SdfBlendOp::SmoothSubtract { blend_radius } => {
                    let (d, g) = entry.primitive.eval_with_gradient(p);
                    let neg_d = -d;
                    if neg_d > acc_d - blend_radius {
                        let h = (0.5 - 0.5 * (acc_d + d) / blend_radius.max(1e-6)).clamp(0.0, 1.0);
                        acc_d = smax_poly(acc_d, neg_d, blend_radius);
                        acc_g = (acc_g * (1.0 - h) - g * h).normalize_or(acc_g);
                    }
                }
            }
        }
        (acc_d, acc_g)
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
        let h = voxel_size.max(0.002);
        let Some(bounds) = self.bounds else {
            return SdfGrid {
                origin: Vec3::ZERO,
                voxel_size: h,
                dims: [2, 2, 2],
                values: vec![FAR_SDF; 8],
            };
        };
        let margin = Vec3::splat(h * 2.25);
        let origin = bounds.min - margin;
        let span = (bounds.max + margin) - origin;
        let nx = ((span.x / h).ceil() as usize + 1).max(4);
        let ny = ((span.y / h).ceil() as usize + 1).max(4);
        let nz = ((span.z / h).ceil() as usize + 1).max(4);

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

        let total = nx * ny * nz;
        let mut values = vec![band; total];
        let mut active_indices: Vec<usize> = Vec::with_capacity(self.entries.len());

        for iz in 0..nz {
            let z = origin.z + (iz as f32) * h;
            for iy in 0..ny {
                let y = origin.y + (iy as f32) * h;
                active_indices.clear();
                let mut x_lo = f32::INFINITY;
                let mut x_hi = f32::NEG_INFINITY;

                for (idx, aabb) in padded_aabbs.iter().enumerate() {
                    if y >= aabb.min.y && y <= aabb.max.y && z >= aabb.min.z && z <= aabb.max.z {
                        active_indices.push(idx);
                        if matches!(self.entries[idx].op, SdfBlendOp::SmoothUnion { .. }) {
                            x_lo = x_lo.min(aabb.min.x);
                            x_hi = x_hi.max(aabb.max.x);
                        }
                    }
                }
                if active_indices.is_empty() || x_lo > x_hi {
                    continue;
                }

                let ix_start =
                    (((x_lo - origin.x) / h).floor() as isize).clamp(1, nx as isize - 2) as usize;
                let ix_end =
                    (((x_hi - origin.x) / h).ceil() as isize).clamp(1, nx as isize - 2) as usize;
                if iz == 0 || iz + 1 >= nz || iy == 0 || iy + 1 >= ny || ix_start > ix_end {
                    continue;
                }
                let row_offset = (iz * ny + iy) * nx;

                for ix in ix_start..=ix_end {
                    let x = origin.x + (ix as f32) * h;
                    let p = Vec3::new(x, y, z);
                    let mut acc_d = FAR_SDF;
                    let mut acc_g = Vec3::Y;

                    for &e_idx in &active_indices {
                        let aabb = &padded_aabbs[e_idx];
                        if x < aabb.min.x || x > aabb.max.x {
                            continue;
                        }
                        let entry = &self.entries[e_idx];
                        match entry.op {
                            SdfBlendOp::SmoothUnion {
                                blend_radius,
                                gradient_control,
                            } => {
                                let (d, g) = entry.primitive.eval_with_gradient(p);
                                if acc_d >= FAR_SDF * 0.5 {
                                    acc_d = d;
                                    acc_g = g;
                                } else {
                                    (acc_d, acc_g) = smin_gradient_controlled(
                                        acc_d,
                                        acc_g,
                                        d,
                                        g,
                                        blend_radius,
                                        gradient_control,
                                    );
                                }
                            }
                            SdfBlendOp::SmoothSubtract { blend_radius } => {
                                if acc_d < band {
                                    let (d, g) = entry.primitive.eval_with_gradient(p);
                                    let neg_d = -d;
                                    if neg_d > acc_d - blend_radius {
                                        let w = (0.5 - 0.5 * (acc_d + d) / blend_radius.max(1e-6))
                                            .clamp(0.0, 1.0);
                                        acc_d = smax_poly(acc_d, neg_d, blend_radius);
                                        acc_g = (acc_g * (1.0 - w) - g * w).normalize_or(acc_g);
                                    }
                                }
                            }
                        }
                    }
                    values[row_offset + ix] = acc_d.min(band);
                }
            }
        }

        let mut grid = SdfGrid {
            origin,
            voxel_size: h,
            dims: [nx, ny, nz],
            values,
        };
        grid.resolve_checkerboard_saddles();
        grid
    }
}

/// Sampled 3D uniform grid of signed distances reused by Dual Surface Nets and Geodesic Voxel Binding.
#[derive(Clone, Debug)]
pub struct SdfGrid {
    /// Model-space position of voxel `(0, 0, 0)`.
    pub origin: Vec3,
    /// Isotropic spacing between adjacent grid corners in meters.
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
        self.origin + Vec3::new(ix as f32, iy as f32, iz as f32) * self.voxel_size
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

    /// Continuous fractional grid coordinates `(fx, fy, fz)` for model-space point `p`.
    #[inline]
    pub fn to_grid_coords(&self, p: Vec3) -> Vec3 {
        (p - self.origin) / self.voxel_size.max(1e-6)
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
