//! Composite [`SdfField`] of blended primitives.

use glam::{BVec4A, Vec3, Vec4};
use relic_core::Aabb;

use super::lanes::{Sample4, Vec3x4, carve, carve_one, eval_primitive, unite};
use super::{FAR_SDF, SdfPrimitive, smin_gradient_controlled};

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
    guard: Guard,
}

/// Ball around a primitive that bounds its distance from below, by `slope * (r - radius)` at `r`
/// from the center. Where that is more than a blend can feel, the primitive is not evaluated.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Guard {
    center: Vec3,
    /// Infinite where no bound is known.
    radius: f32,
    inv_slope: f32,
}

/// Far above the rounding error of a distance within a character, in meters.
const GUARD_SLACK: f32 = 1e-4;

impl Guard {
    fn new(primitive: &SdfPrimitive) -> Self {
        let around = |a: Vec3, b: Vec3, radius: f32| Self {
            center: 0.5 * (a + b),
            radius: 0.5 * a.distance(b) + radius.max(1e-4),
            inv_slope: 1.0,
        };
        match *primitive {
            SdfPrimitive::Capsule { a, b, radius } => around(a, b, radius),
            SdfPrimitive::TaperedCapsule {
                a,
                b,
                radius_a,
                radius_b,
            } => around(a, b, radius_a.max(radius_b)),
            SdfPrimitive::Ellipsoid { center, radii, .. } => {
                let radii = radii.max(Vec3::splat(1e-4));
                let longest = radii.max_element();
                Self {
                    center,
                    radius: longest,
                    inv_slope: longest / radii.min_element(),
                }
            }
            SdfPrimitive::HornArc {
                origin,
                length,
                base_radius,
                tip_radius,
                ..
            } => Self {
                center: origin,
                radius: length.max(1e-4) + base_radius.max(tip_radius).max(1e-4),
                inv_slope: 1.0,
            },
            _ => Self {
                center: Vec3::ZERO,
                radius: f32::INFINITY,
                inv_slope: 1.0,
            },
        }
    }
}

/// Samples of a field without entries.
const NOTHING: Sample4 = (
    Vec4::splat(FAR_SDF),
    Vec3x4 {
        x: Vec4::ZERO,
        y: Vec4::ONE,
        z: Vec4::ZERO,
    },
);

impl SdfEntry {
    /// Least distance to the primitive at which it leaves `acc`, the distance to those before it,
    /// as it is.
    #[inline]
    fn indifferent_from(&self, acc: f32) -> f32 {
        match self.op {
            SdfBlendOp::SmoothUnion { .. } if acc >= FAR_SDF * 0.5 => f32::INFINITY,
            SdfBlendOp::SmoothUnion { blend_radius, .. } => acc + blend_radius,
            SdfBlendOp::SmoothSubtract { blend_radius } => blend_radius - acc,
        }
    }

    /// Whether the guard proves that this entry changes nothing at `p`.
    #[inline]
    fn is_indifferent(&self, p: Vec3, acc: f32) -> bool {
        let needed = (self.indifferent_from(acc) + GUARD_SLACK).max(0.0);
        let radius = self.guard.radius + needed * self.guard.inv_slope;
        p.distance_squared(self.guard.center) >= radius * radius
    }

    /// Lanes of [`Self::is_indifferent`].
    #[inline]
    fn indifferent_lanes(&self, p: Vec3x4, acc: Vec4) -> BVec4A {
        let needed = match self.op {
            SdfBlendOp::SmoothUnion { blend_radius, .. } => Vec4::select(
                acc.cmpge(Vec4::splat(FAR_SDF * 0.5)),
                Vec4::INFINITY,
                acc + blend_radius,
            ),
            SdfBlendOp::SmoothSubtract { blend_radius } => blend_radius - acc,
        };
        let needed = (needed + GUARD_SLACK).max(Vec4::ZERO);
        let radius = self.guard.radius + needed * self.guard.inv_slope;
        let away = p - Vec3x4::splat(self.guard.center);
        away.dot(away).cmpge(radius * radius)
    }

    /// Blends this entry into the distance and gradient `(d, g)` of those before it.
    #[inline]
    fn apply(&self, p: Vec3, (acc_d, acc_g): (f32, Vec3)) -> (f32, Vec3) {
        if self.is_indifferent(p, acc_d) {
            return (acc_d, acc_g);
        }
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
                carve_one((acc_d, acc_g), (d, g), blend_radius)
            }
        }
    }

    /// [`Self::apply`] at four points, leaving out the lanes that are not in `mask`.
    #[inline]
    fn apply_lanes(&self, p: Vec3x4, mask: BVec4A, acc: Sample4) -> Sample4 {
        let mask = mask & !self.indifferent_lanes(p, acc.0);
        if !mask.any() {
            return acc;
        }
        let sample = eval_primitive(&self.primitive, p);
        let (d, g) = match self.op {
            SdfBlendOp::SmoothUnion {
                blend_radius,
                gradient_control,
            } => unite(acc, sample, blend_radius, gradient_control),
            SdfBlendOp::SmoothSubtract { blend_radius } => carve(acc, sample, blend_radius),
        };
        (Vec4::select(mask, d, acc.0), Vec3x4::select(mask, g, acc.1))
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
            guard: Guard::new(&primitive),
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

    /// Distances of [`Self::eval_near_band`] at four points at once.
    #[inline]
    pub(crate) fn eval_near_band_lanes(&self, points: [Vec3; 4], band: f32) -> [f32; 4] {
        let p = Vec3x4::new(points);
        let mut acc = NOTHING;
        for entry in &self.entries {
            let lo = entry.influence_aabb.min - Vec3::splat(band);
            let hi = entry.influence_aabb.max + Vec3::splat(band);
            let mask = p.within(lo, hi);
            if mask.any() {
                acc = entry.apply_lanes(p, mask, acc);
            }
        }
        acc.0.to_array()
    }

    /// Distances at four points of a block to the blend of the entries at `indices`, whose reach
    /// is given by `bounds`.
    #[inline]
    pub(super) fn blend_lanes(
        &self,
        p: Vec3x4,
        band: f32,
        indices: &[usize],
        bounds: &[Aabb],
    ) -> Vec4 {
        let mut acc = NOTHING;
        for &i in indices {
            let entry = &self.entries[i];
            let mut mask = p.within(bounds[i].min, bounds[i].max);
            // Carving out only matters where there is something.
            if matches!(entry.op, SdfBlendOp::SmoothSubtract { .. }) {
                mask &= acc.0.cmplt(Vec4::splat(band));
            }
            if mask.any() {
                acc = entry.apply_lanes(p, mask, acc);
            }
        }
        acc.0
    }

    /// Distance at `p` to the blend of the entries at `indices`, exact below `band`.
    #[inline]
    pub(super) fn blend(&self, p: Vec3, band: f32, indices: &[usize]) -> f32 {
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
        let taps = [k0, k1, k2, k3].map(|k| p + k * h);
        let d = self.eval_near_band_lanes(taps, band);
        let grad = k0 * d[0] + k1 * d[1] + k2 * d[2] + k3 * d[3];
        grad.try_normalize().unwrap_or(Vec3::Y)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Quat;
    use relic_core::math::hash;

    /// Primitives of every kind that a guard bounds, crowded enough to blend.
    fn crowd() -> SdfField {
        let mut field = SdfField::new();
        for i in 0..40 {
            let r = |k: i32| hash(i, k);
            let at = |k: i32| 0.6 * (Vec3::new(r(k), r(k + 1), r(k + 2)) - 0.5);
            let radii = 0.01 + 0.06 * Vec3::new(r(6), r(7), r(8));
            let turn = Quat::from_rotation_x(6.0 * r(9)) * Quat::from_rotation_y(6.0 * r(10));
            let shape = match i % 4 {
                0 => SdfPrimitive::capsule(at(0), at(3), radii.x),
                1 => SdfPrimitive::tapered_capsule(at(0), at(3), radii.x, radii.y),
                2 => SdfPrimitive::oriented_ellipsoid(at(0), radii, turn),
                _ => SdfPrimitive::horn_arc(at(0), at(3), Vec3::X, 0.2, 9.0, radii.x, radii.y),
            };
            if i % 7 == 6 {
                field.add_subtract(shape, 0.01);
            } else {
                field.add_union(shape, 0.03 * r(11));
            }
        }
        field
    }

    /// Entries near `p`, all of them evaluated.
    fn reference(field: &SdfField, p: Vec3, band: f32) -> (f32, Vec3) {
        let mut acc = (FAR_SDF, Vec3::Y);
        for entry in field.entries() {
            let reach = Vec3::splat(band);
            let bounds = entry.influence_aabb;
            if !Aabb::new(bounds.min - reach, bounds.max + reach).contains(p) {
                continue;
            }
            let (d, g) = entry.primitive.eval_with_gradient(p);
            acc = match entry.op {
                SdfBlendOp::SmoothUnion { .. } if acc.0 >= FAR_SDF * 0.5 => (d, g),
                SdfBlendOp::SmoothUnion {
                    blend_radius,
                    gradient_control,
                } => smin_gradient_controlled(acc.0, acc.1, d, g, blend_radius, gradient_control),
                SdfBlendOp::SmoothSubtract { blend_radius } => carve_one(acc, (d, g), blend_radius),
            };
        }
        acc
    }

    #[test]
    fn passing_over_far_entries_changes_nothing() {
        let field = crowd();
        let mut passed = 0;
        for i in 0..20_000 {
            let r = |k: i32| hash(i, 500 + k) - 0.5;
            let p = Vec3::new(r(0), r(1), r(2));
            for band in [0.05, FAR_SDF] {
                let expected = reference(&field, p, band);
                assert_eq!(field.eval_near_band(p, band), expected, "at {p}");
                let lanes = field.eval_near_band_lanes([p, -p, 0.5 * p, p], band);
                assert_eq!([lanes[0], lanes[3]], [expected.0; 2], "at {p}");
                assert_eq!(lanes[1], reference(&field, -p, band).0, "at {p}");
                assert_eq!(lanes[2], reference(&field, 0.5 * p, band).0, "at {p}");
                let far = |e: &&SdfEntry| e.is_indifferent(p, expected.0);
                passed += field.entries().iter().filter(far).count();
            }
        }
        assert!(passed > 100_000, "only {passed} entries can be passed over");
    }
}
