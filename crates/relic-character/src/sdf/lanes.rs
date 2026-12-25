//! Evaluation of [`SdfPrimitive`]s and their blends at four points at once.
//!
//! Every lane goes through the same operations in the same order as the scalar evaluation, so the
//! results agree to the last bit and callers may mix both freely.

use std::array::from_fn;
use std::ops::{Add, Div, Mul, Sub};

use glam::{BVec4A, Quat, Vec3, Vec4};

use super::{FAR_SDF, SdfPrimitive, smax_poly};

/// Four vectors, by component.
#[derive(Clone, Copy, Debug)]
pub(super) struct Vec3x4 {
    pub(super) x: Vec4,
    pub(super) y: Vec4,
    pub(super) z: Vec4,
}

impl Vec3x4 {
    #[inline]
    pub(super) fn new(v: [Vec3; 4]) -> Self {
        let [a, b, c, d] = v;
        Self {
            x: Vec4::new(a.x, b.x, c.x, d.x),
            y: Vec4::new(a.y, b.y, c.y, d.y),
            z: Vec4::new(a.z, b.z, c.z, d.z),
        }
    }

    #[inline]
    pub(super) fn splat(v: Vec3) -> Self {
        Self {
            x: Vec4::splat(v.x),
            y: Vec4::splat(v.y),
            z: Vec4::splat(v.z),
        }
    }

    #[inline]
    pub(super) fn to_vecs(self) -> [Vec3; 4] {
        let (x, y, z) = (self.x.to_array(), self.y.to_array(), self.z.to_array());
        from_fn(|i| Vec3::new(x[i], y[i], z[i]))
    }

    #[inline]
    pub(super) fn dot(self, o: Self) -> Vec4 {
        self.x * o.x + self.y * o.y + self.z * o.z
    }

    #[inline]
    pub(super) fn length(self) -> Vec4 {
        self.dot(self).sqrt()
    }

    #[inline]
    pub(super) fn select(mask: BVec4A, yes: Self, no: Self) -> Self {
        Self {
            x: Vec4::select(mask, yes.x, no.x),
            y: Vec4::select(mask, yes.y, no.y),
            z: Vec4::select(mask, yes.z, no.z),
        }
    }

    /// Like [`Vec3::normalize_or`].
    #[inline]
    fn normalize_or(self, fallback: Self) -> Self {
        let inv = Vec4::ONE / self.length();
        let valid = inv.cmpgt(Vec4::ZERO) & inv.cmplt(Vec4::INFINITY);
        Self::select(valid, self * inv, fallback)
    }

    /// Which lanes lie within the box from `lo` to `hi`.
    #[inline]
    pub(super) fn within(self, lo: Vec3, hi: Vec3) -> BVec4A {
        let (lo, hi) = (Self::splat(lo), Self::splat(hi));
        self.x.cmpge(lo.x)
            & self.x.cmple(hi.x)
            & self.y.cmpge(lo.y)
            & self.y.cmple(hi.y)
            & self.z.cmpge(lo.z)
            & self.z.cmple(hi.z)
    }

    /// The rotation of a quaternion is left to `glam`, which rounds it differently per platform.
    #[inline]
    fn rotated_by(self, rotation: Quat) -> Self {
        if rotation == Quat::IDENTITY {
            return self;
        }
        Self::new(self.to_vecs().map(|v| rotation * v))
    }
}

impl Add for Vec3x4 {
    type Output = Self;
    #[inline]
    fn add(self, o: Self) -> Self {
        Self {
            x: self.x + o.x,
            y: self.y + o.y,
            z: self.z + o.z,
        }
    }
}

impl Sub for Vec3x4 {
    type Output = Self;
    #[inline]
    fn sub(self, o: Self) -> Self {
        Self {
            x: self.x - o.x,
            y: self.y - o.y,
            z: self.z - o.z,
        }
    }
}

impl Mul<Vec4> for Vec3x4 {
    type Output = Self;
    #[inline]
    fn mul(self, s: Vec4) -> Self {
        Self {
            x: self.x * s,
            y: self.y * s,
            z: self.z * s,
        }
    }
}

impl Div<Vec4> for Vec3x4 {
    type Output = Self;
    #[inline]
    fn div(self, s: Vec4) -> Self {
        Self {
            x: self.x / s,
            y: self.y / s,
            z: self.z / s,
        }
    }
}

/// Distances and gradients at four points.
pub(super) type Sample4 = (Vec4, Vec3x4);

#[inline]
pub(super) fn clamp01(v: Vec4) -> Vec4 {
    v.clamp(Vec4::ZERO, Vec4::ONE)
}

/// [`SdfPrimitive::eval_with_gradient`] at four points.
#[inline]
pub(super) fn eval_primitive(primitive: &SdfPrimitive, p: Vec3x4) -> Sample4 {
    match *primitive {
        SdfPrimitive::Loft(ref loft) => loft.eval_lanes(p),
        SdfPrimitive::Relief(ref relief) => relief.eval_lanes(p),
        SdfPrimitive::Capsule { a, b, radius } => eval_capsule(p, a, b, radius.max(1e-4)),
        SdfPrimitive::TaperedCapsule {
            a,
            b,
            radius_a,
            radius_b,
        } => eval_tapered_capsule(p, a, b, radius_a.max(1e-4), radius_b.max(1e-4)),
        SdfPrimitive::Ellipsoid {
            center,
            radii,
            rotation,
        } => eval_ellipsoid(p, center, radii.max(Vec3::splat(1e-4)), rotation),
        SdfPrimitive::HornArc { .. } | SdfPrimitive::Lens { .. } => {
            let samples = p.to_vecs().map(|p| primitive.eval_with_gradient(p));
            (
                Vec4::from_array(samples.map(|s| s.0)),
                Vec3x4::new(samples.map(|s| s.1)),
            )
        }
    }
}

/// Distance from a swept sphere whose center line is `diff` away.
#[inline]
fn from_center_line(diff: Vec3x4, radius: Vec4) -> Sample4 {
    let dist = diff.length();
    let grad = Vec3x4::select(
        dist.cmpgt(Vec4::splat(1e-8)),
        diff / dist,
        Vec3x4::splat(Vec3::Y),
    );
    (dist - radius, grad)
}

#[inline]
fn eval_capsule(p: Vec3x4, a: Vec3, b: Vec3, r: f32) -> Sample4 {
    let ba = b - a;
    let len_sq = ba.length_squared();
    let (a, ba) = (Vec3x4::splat(a), Vec3x4::splat(ba));
    let h = if len_sq > 1e-10 {
        clamp01((p - a).dot(ba) / len_sq)
    } else {
        Vec4::ZERO
    };
    from_center_line(p - (a + ba * h), Vec4::splat(r))
}

#[inline]
fn eval_tapered_capsule(p: Vec3x4, a: Vec3, b: Vec3, ra: f32, rb: f32) -> Sample4 {
    let ba = b - a;
    let l2 = ba.length_squared();
    if l2 <= 1e-10 {
        return eval_capsule(p, a, a, ra.max(rb));
    }
    let l = l2.sqrt();
    let sin_a = ((ra - rb) / l).clamp(-0.92, 0.92);
    let cos_a = (1.0 - sin_a * sin_a).sqrt();
    let axis = Vec3x4::splat(ba / l);
    let (a, ba) = (Vec3x4::splat(a), Vec3x4::splat(ba));
    let pa = p - a;
    let axial = pa.dot(axis);
    let radial = (pa - axis * axial).length();
    let h = clamp01((axial + radial * (sin_a / cos_a)) / l);
    from_center_line(p - (a + ba * h), Vec4::splat(ra) + (rb - ra) * h)
}

#[inline]
fn eval_ellipsoid(p: Vec3x4, center: Vec3, radii: Vec3, rotation: Quat) -> Sample4 {
    let q = (p - Vec3x4::splat(center)).rotated_by(rotation.conjugate());
    let over = |v: Vec3x4, r: Vec3| Vec3x4 {
        x: v.x / r.x,
        y: v.y / r.y,
        z: v.z / r.z,
    };
    let k0 = over(q, radii).length();
    let q_r2 = over(q, radii * radii);
    let k1 = q_r2.length().max(Vec4::splat(1e-8));
    let d = k0 * (k0 - 1.0) / k1;
    let up = Vec3x4::splat(Vec3::Y);
    let center = k0.cmple(Vec4::splat(1e-7));
    let local = Vec3x4::select(center, up, (q_r2 / k1).normalize_or(up));
    (
        Vec4::select(center, Vec4::splat(-radii.min_element()), d),
        local.rotated_by(rotation),
    )
}

/// [`super::smin_gradient_controlled`] at four points. While nothing is there yet, `b` is all.
#[inline]
pub(super) fn unite((a, grad_a): Sample4, (b, grad_b): Sample4, k: f32, control: f32) -> Sample4 {
    let first = a.cmpge(Vec4::splat(FAR_SDF * 0.5));
    let take_a = a.cmple(b) & !first;
    let sharp = (
        Vec4::select(take_a, a, b),
        Vec3x4::select(take_a, grad_a, grad_b),
    );
    if k <= 1e-6 {
        return sharp;
    }
    let apart = (a - b).abs();
    if (first | apart.cmpge(Vec4::splat(k))).all() {
        return sharp;
    }
    let gc = control.clamp(0.0, 1.0);
    let cos_theta = grad_a.dot(grad_b).clamp(Vec4::NEG_ONE, Vec4::ONE);
    let oppose = clamp01((-cos_theta - 0.12) / 0.88);
    let k_eff = k * (1.0 - gc * oppose);
    // `k_eff` never exceeds `k`, so this covers the first test of the scalar version as well.
    let blends = !(first
        | k_eff.cmple(Vec4::splat(1e-6))
        | apart.cmpge(k_eff)
        | apart.cmpge(Vec4::splat(k)));
    let h = clamp01(0.5 + 0.5 * (b - a) / k_eff);
    let rest = 1.0 - h;
    let d = b * rest + a * h - k_eff * h * rest;
    let g = (grad_b * rest + grad_a * h).normalize_or(grad_a);
    (
        Vec4::select(blends, d, sharp.0),
        Vec3x4::select(blends, g, sharp.1),
    )
}

/// Carves `b` out of `a` at four points. Cavities are few, so lanes are blended one by one.
#[inline]
pub(super) fn carve((a, grad_a): Sample4, (b, grad_b): Sample4, k: f32) -> Sample4 {
    let (grads_a, grads_b) = (grad_a.to_vecs(), grad_b.to_vecs());
    let out: [(f32, Vec3); 4] = from_fn(|i| carve_one((a[i], grads_a[i]), (b[i], grads_b[i]), k));
    (
        Vec4::from_array(out.map(|o| o.0)),
        Vec3x4::new(out.map(|o| o.1)),
    )
}

/// Carves a volume with distance `d` and gradient `g` out of the one before it.
#[inline]
pub(super) fn carve_one((acc_d, acc_g): (f32, Vec3), (d, g): (f32, Vec3), k: f32) -> (f32, Vec3) {
    if -d <= acc_d - k {
        return (acc_d, acc_g);
    }
    let h = (0.5 - 0.5 * (acc_d + d) / k.max(1e-6)).clamp(0.0, 1.0);
    (
        smax_poly(acc_d, -d, k),
        (acc_g * (1.0 - h) - g * h).normalize_or(acc_g),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sdf::{Loft, LoftSection, Relief, Stroke, StrokePoint, smin_gradient_controlled};
    use relic_core::math::hash;

    /// Callers mix scalar and four-lane evaluation, so a character would crack along the seam
    /// between them if they differed.
    #[test]
    fn four_lanes_agree_with_one_to_the_last_bit() {
        let tilted = Quat::from_rotation_x(0.7) * Quat::from_rotation_z(-0.4);
        let loft = Loft::new(
            Vec3::new(0.0, -0.1, 0.0),
            Vec3::new(0.02, 0.1, 0.0),
            Vec3::Z,
            &[
                LoftSection::new(0.0, 0.05, 0.04, 0.06, 0.05),
                LoftSection::new(0.4, 0.07, 0.05, 0.05, 0.06).with_center(0.01, -0.01),
                LoftSection::new(1.0, 0.03, 0.04, 0.05, 0.05).with_exponent(3.0),
            ],
        );
        let nose = Stroke::new(
            vec![StrokePoint::new(Vec3::new(0.0, 0.0, 0.06), 0.02, 0.01)],
            Vec3::Z,
            0.05,
        );
        let (a, b) = (Vec3::new(-0.05, 0.0, 0.01), Vec3::new(0.04, 0.03, 0.0));
        let shapes = [
            SdfPrimitive::capsule(a, b, 0.03),
            SdfPrimitive::capsule(a, a, 0.03),
            SdfPrimitive::tapered_capsule(a, b, 0.04, 0.01),
            SdfPrimitive::tapered_capsule(a, a, 0.04, 0.01),
            SdfPrimitive::ellipsoid(a, Vec3::new(0.02, 0.05, 0.03)),
            SdfPrimitive::oriented_ellipsoid(b, Vec3::new(0.02, 0.05, 0.03), tilted),
            SdfPrimitive::horn_arc(a, Vec3::Y, Vec3::X, 0.1, 8.0, 0.02, 0.005),
            SdfPrimitive::Lens {
                center: a,
                half_width_rise_drop: Vec3::new(0.03, 0.01, 0.008),
                half_depth: 0.02,
                rotation: tilted,
            },
            loft.clone().into(),
            Relief::new(loft, vec![nose]).into(),
        ];
        for (s, shape) in shapes.iter().enumerate() {
            let other = &shapes[(s + 3) % shapes.len()];
            for i in 0..2_000 {
                let points: [Vec3; 4] = from_fn(|lane| {
                    let r = |k: i32| 0.4 * (hash(4 * i + lane as i32, k) - 0.5);
                    // The centers are where directions degenerate.
                    if i == 0 {
                        a
                    } else {
                        Vec3::new(r(0), r(1), r(2))
                    }
                });
                let one = points.map(|p| shape.eval_with_gradient(p));
                let two = points.map(|p| other.eval_with_gradient(p));
                let p = Vec3x4::new(points);
                let four = (eval_primitive(shape, p), eval_primitive(other, p));
                let same = |(d, g): Sample4, expected: [(f32, Vec3); 4], what: &str| {
                    assert_eq!(
                        d.to_array(),
                        expected.map(|e| e.0),
                        "{what} {s} at {points:?}"
                    );
                    assert_eq!(
                        g.to_vecs(),
                        expected.map(|e| e.1),
                        "{what} {s} at {points:?}"
                    );
                };
                same(four.0, one, "shape");
                let k = [0.0, 0.01, 0.05][i as usize % 3];
                let united = from_fn(|l| {
                    let ((d, g), (e, h)) = (one[l], two[l]);
                    smin_gradient_controlled(d, g, e, h, k, 0.65)
                });
                same(unite(four.0, four.1, k, 0.65), united, "union");
                let carved = from_fn(|l| carve_one(one[l], two[l], k));
                same(carve(four.0, four.1, k), carved, "cavity");
            }
        }
    }
}
