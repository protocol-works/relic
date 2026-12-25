//! Skeleton-driven implicit Signed Distance Field ([`SdfField`], [`SdfGrid`]) primitives and
//! gradient-controlled smooth blending.
//!
//! Combines exact skeletal sculpting primitives ([`SdfPrimitive`]: [`SdfPrimitive::Capsule`],
//! [`SdfPrimitive::TaperedCapsule`], [`SdfPrimitive::Ellipsoid`], [`SdfPrimitive::HornArc`],
//! [`SdfPrimitive::Loft`], [`SdfPrimitive::Relief`]) with
//! polynomial `C^1` smooth-minimum blending (Bloomenthal & Shoemake, SIGGRAPH 1991) and
//! angle-modulated gradient blend attenuation (Gourmel et al., SIGGRAPH 2013, *A Gradient-Based
//! Implicit Blend*) so parallel limbs across narrow inner-thigh or armpit gaps never web together.

mod field;
mod grid;
mod lanes;
mod loft;
mod relief;
mod signs;
mod strokes;

use std::sync::Arc;

use glam::{Quat, Vec3};
use relic_core::Aabb;

pub use field::{SdfBlendOp, SdfEntry, SdfField};
pub use grid::{DetailRegion, SdfGrid};
pub use loft::{Loft, LoftSection};
pub use relief::{Relief, Stroke, StrokePoint};
pub(crate) use signs::{SignRows, positions, within};

/// Positive far-field sentinel distance outside all primitive influence regions.
pub(crate) const FAR_SDF: f32 = 10.0;

/// Smooth polynomial `C^1` minimum of `a` and `b` with blend radius `k` (`k >= 0.0`).
#[inline]
pub fn smin_poly(a: f32, b: f32, k: f32) -> f32 {
    if k <= 1e-6 {
        return a.min(b);
    }
    let h = (0.5 + 0.5 * (b - a) / k).clamp(0.0, 1.0);
    b * (1.0 - h) + a * h - k * h * (1.0 - h)
}

/// Smooth polynomial `C^1` maximum of `a` and `b` with blend radius `k` (`k >= 0.0`).
#[inline]
pub fn smax_poly(a: f32, b: f32, k: f32) -> f32 {
    -smin_poly(-a, -b, k)
}

/// Gourmel et al. (2013) gradient-controlled smooth union: attenuates the effective blend radius
/// `k` when primitive gradients `grad_a` and `grad_b` oppose one another (`cos θ < -0.12`),
/// preventing metaball bridging across narrow air gaps while preserving smooth joint fillets.
#[inline]
pub fn smin_gradient_controlled(
    a: f32,
    grad_a: Vec3,
    b: f32,
    grad_b: Vec3,
    k: f32,
    gradient_control: f32,
) -> (f32, Vec3) {
    if k <= 1e-6 || (a - b).abs() >= k {
        return if a <= b { (a, grad_a) } else { (b, grad_b) };
    }
    let gc = gradient_control.clamp(0.0, 1.0);
    let cos_theta = grad_a.dot(grad_b).clamp(-1.0, 1.0);
    let oppose = ((-cos_theta - 0.12) / 0.88).clamp(0.0, 1.0);
    let k_eff = k * (1.0 - gc * oppose);
    if k_eff <= 1e-6 || (a - b).abs() >= k_eff {
        return if a <= b { (a, grad_a) } else { (b, grad_b) };
    }
    let h = (0.5 + 0.5 * (b - a) / k_eff).clamp(0.0, 1.0);
    let d = b * (1.0 - h) + a * h - k_eff * h * (1.0 - h);
    let g = (grad_b * (1.0 - h) + grad_a * h).normalize_or(grad_a);
    (d, g)
}

/// Analytical skeletal sculpting SDF primitive.
#[derive(Clone, Debug, PartialEq)]
pub enum SdfPrimitive {
    /// Line-swept sphere between `a` and `b` with uniform `radius`.
    Capsule {
        /// Segment start in model space.
        a: Vec3,
        /// Segment end in model space.
        b: Vec3,
        /// Uniform cross-section radius (`> 0.0`).
        radius: f32,
    },
    /// Line-swept sphere tapering linearly from `radius_a` at `a` to `radius_b` at `b`.
    TaperedCapsule {
        /// Segment start in model space.
        a: Vec3,
        /// Segment end in model space.
        b: Vec3,
        /// Radius at `a` (`> 0.0`).
        radius_a: f32,
        /// Radius at `b` (`> 0.0`).
        radius_b: f32,
    },
    /// Oriented triaxial ellipsoid centered at `center` with half-axis `radii` and `rotation`.
    Ellipsoid {
        /// Center in model space.
        center: Vec3,
        /// Local `(rx, ry, rz)` semi-axis radii (`> 0.0`).
        radii: Vec3,
        /// Local-to-model orientation.
        rotation: Quat,
    },
    /// Curved circular-arc horn, antler, mandible, claw, or ear tapering from `base_radius` to `tip_radius`.
    HornArc {
        /// Base attachment point in model space.
        origin: Vec3,
        /// Initial unit tangent direction at `origin`.
        dir: Vec3,
        /// Curvature normal direction in the bend plane (orthogonalized against `dir`).
        bend_dir: Vec3,
        /// Arc length along the curved centerline (`> 0.0`).
        length: f32,
        /// Curvature `1 / R` in `1/m` (`0.0` = straight cone-capsule; positive bends toward `bend_dir`).
        curvature: f32,
        /// Cross-section radius at `origin` (`> 0.0`).
        base_radius: f32,
        /// Cross-section radius at the tip (`> 0.0`).
        tip_radius: f32,
    },
    /// Prism over the overlap of two circles: the shape of the opening between eyelids.
    Lens {
        /// Middle of the line that joins the two corners.
        center: Vec3,
        /// Half the distance between the corners, and how far the outline rises above and falls
        /// below the line between them (all `> 0.0`).
        half_width_rise_drop: Vec3,
        /// Half the length of the prism along its local `+Z` (`> 0.0`).
        half_depth: f32,
        /// Local-to-model orientation; the corners lie on local `X`.
        rotation: Quat,
    },
    /// Volume swept through measured cross-sections (see [`Loft`]).
    Loft(Arc<Loft>),
    /// Base volume with sculpting strokes on its surface (see [`Relief`]).
    Relief(Arc<Relief>),
}

impl From<Relief> for SdfPrimitive {
    fn from(relief: Relief) -> Self {
        Self::Relief(Arc::new(relief))
    }
}

impl From<Loft> for SdfPrimitive {
    fn from(loft: Loft) -> Self {
        Self::Loft(Arc::new(loft))
    }
}

impl SdfPrimitive {
    /// Creates a uniform capsule between `a` and `b`.
    #[inline]
    pub const fn capsule(a: Vec3, b: Vec3, radius: f32) -> Self {
        Self::Capsule { a, b, radius }
    }

    /// Creates a tapered capsule from `(a, radius_a)` to `(b, radius_b)`.
    #[inline]
    pub const fn tapered_capsule(a: Vec3, b: Vec3, radius_a: f32, radius_b: f32) -> Self {
        Self::TaperedCapsule {
            a,
            b,
            radius_a,
            radius_b,
        }
    }

    /// Creates an axis-aligned ellipsoid at `center` with semi-axes `radii`.
    #[inline]
    pub const fn ellipsoid(center: Vec3, radii: Vec3) -> Self {
        Self::Ellipsoid {
            center,
            radii,
            rotation: Quat::IDENTITY,
        }
    }

    /// Creates an oriented ellipsoid at `center` with semi-axes `radii` and `rotation`.
    #[inline]
    pub const fn oriented_ellipsoid(center: Vec3, radii: Vec3, rotation: Quat) -> Self {
        Self::Ellipsoid {
            center,
            radii,
            rotation,
        }
    }

    /// Creates a curved tapered horn/antler/ear arc starting at `origin`.
    #[inline]
    pub const fn horn_arc(
        origin: Vec3,
        dir: Vec3,
        bend_dir: Vec3,
        length: f32,
        curvature: f32,
        base_radius: f32,
        tip_radius: f32,
    ) -> Self {
        Self::HornArc {
            origin,
            dir,
            bend_dir,
            length,
            curvature,
            base_radius,
            tip_radius,
        }
    }

    /// Evaluates the signed distance at model-space point `p` (`< 0` inside, `0` on surface, `> 0` outside).
    #[inline]
    pub fn signed_distance(&self, p: Vec3) -> f32 {
        self.eval_with_gradient(p).0
    }

    /// Evaluates both `(signed_distance, unit_gradient)` at `p` in `O(1)`.
    #[inline]
    pub fn eval_with_gradient(&self, p: Vec3) -> (f32, Vec3) {
        match *self {
            Self::Loft(ref loft) => loft.eval_with_gradient(p),
            Self::Relief(ref relief) => relief.eval_with_gradient(p),
            Self::Lens {
                center,
                half_width_rise_drop,
                half_depth,
                rotation,
            } => eval_lens(p, center, half_width_rise_drop, half_depth, rotation),
            Self::Capsule { a, b, radius } => eval_capsule(p, a, b, radius.max(1e-4)),
            Self::TaperedCapsule {
                a,
                b,
                radius_a,
                radius_b,
            } => eval_tapered_capsule(p, a, b, radius_a.max(1e-4), radius_b.max(1e-4)),
            Self::Ellipsoid {
                center,
                radii,
                rotation,
            } => eval_ellipsoid(p, center, radii.max(Vec3::splat(1e-4)), rotation),
            Self::HornArc {
                origin,
                dir,
                bend_dir,
                length,
                curvature,
                base_radius,
                tip_radius,
            } => eval_horn_arc(
                p,
                origin,
                dir,
                bend_dir,
                length.max(1e-4),
                curvature,
                base_radius.max(1e-4),
                tip_radius.max(1e-4),
            ),
        }
    }

    /// Conservative model-space [`Aabb`] tightly enclosing the `0`-isosurface of this primitive.
    pub fn local_aabb(&self) -> Aabb {
        match *self {
            Self::Loft(ref loft) => loft.aabb(),
            Self::Relief(ref relief) => relief.aabb(),
            Self::Lens {
                center,
                half_width_rise_drop:
                    Vec3 {
                        x: w,
                        y: rise,
                        z: drop,
                    },
                half_depth,
                rotation,
            } => {
                let half = rotation * Vec3::new(w, 0.0, 0.0);
                let tall = rotation * Vec3::new(0.0, rise.max(drop), 0.0);
                let deep = rotation * Vec3::new(0.0, 0.0, half_depth);
                let ext = half.abs() + tall.abs() + deep.abs();
                Aabb::new(center - ext, center + ext)
            }
            Self::Capsule { a, b, radius } => {
                let r = Vec3::splat(radius.max(1e-4));
                Aabb::new(a.min(b) - r, a.max(b) + r)
            }
            Self::TaperedCapsule {
                a,
                b,
                radius_a,
                radius_b,
            } => {
                let ra = Vec3::splat(radius_a.max(1e-4));
                let rb = Vec3::splat(radius_b.max(1e-4));
                Aabb::new((a - ra).min(b - rb), (a + ra).max(b + rb))
            }
            Self::Ellipsoid {
                center,
                radii,
                rotation,
            } => {
                let r = radii.max(Vec3::splat(1e-4));
                let ax = (rotation * Vec3::new(r.x, 0.0, 0.0)).abs();
                let ay = (rotation * Vec3::new(0.0, r.y, 0.0)).abs();
                let az = (rotation * Vec3::new(0.0, 0.0, r.z)).abs();
                let ext = ax + ay + az;
                Aabb::new(center - ext, center + ext)
            }
            Self::HornArc {
                origin,
                dir,
                bend_dir,
                length,
                curvature,
                base_radius,
                tip_radius,
            } => {
                let (u_fwd, u_bend) = orthonormal_arc_axes(dir, bend_dir);
                let r_max = base_radius.max(tip_radius).max(1e-4);
                let mut lo = origin;
                let mut hi = origin;
                for step in 0..=8 {
                    let t = (step as f32) * 0.125;
                    let s = arc_spine_point(origin, u_fwd, u_bend, length.max(1e-4), curvature, t);
                    lo = lo.min(s);
                    hi = hi.max(s);
                }
                let pad = Vec3::splat(r_max);
                Aabb::new(lo - pad, hi + pad)
            }
        }
    }
}

#[inline]
fn eval_capsule(p: Vec3, a: Vec3, b: Vec3, r: f32) -> (f32, Vec3) {
    let ba = b - a;
    let len_sq = ba.length_squared();
    let h = if len_sq > 1e-10 {
        ((p - a).dot(ba) / len_sq).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let diff = p - (a + ba * h);
    let dist = diff.length();
    let grad = if dist > 1e-8 { diff / dist } else { Vec3::Y };
    (dist - r, grad)
}

#[inline]
fn eval_tapered_capsule(p: Vec3, a: Vec3, b: Vec3, ra: f32, rb: f32) -> (f32, Vec3) {
    let ba = b - a;
    let l2 = ba.length_squared();
    if l2 <= 1e-10 {
        return eval_capsule(p, a, a, ra.max(rb));
    }
    let pa = p - a;
    let r_diff = ra - rb;
    let l = l2.sqrt();
    let sin_a = (r_diff / l).clamp(-0.92, 0.92);
    let cos_a = (1.0 - sin_a * sin_a).sqrt();
    let axis = ba / l;
    let axial = pa.dot(axis);
    let radial = (pa - axis * axial).length();
    let h = ((axial + radial * (sin_a / cos_a)) / l).clamp(0.0, 1.0);
    let r_h = ra + (rb - ra) * h;
    let diff = p - (a + ba * h);
    let dist = diff.length();
    let grad = if dist > 1e-8 { diff / dist } else { Vec3::Y };
    (dist - r_h, grad)
}

#[inline]
fn eval_ellipsoid(p: Vec3, center: Vec3, radii: Vec3, rotation: Quat) -> (f32, Vec3) {
    let inv_rot = rotation.conjugate();
    let q = inv_rot * (p - center);
    let q_r = q / radii;
    let k0 = q_r.length();
    if k0 <= 1e-7 {
        return (-radii.min_element(), rotation * Vec3::Y);
    }
    let q_r2 = q / (radii * radii);
    let k1 = q_r2.length().max(1e-8);
    let d = k0 * (k0 - 1.0) / k1;
    let grad_local = (q_r2 / k1).normalize_or(Vec3::Y);
    (d, rotation * grad_local)
}

/// The outline is where a circle through both corners and the top overlaps one through both
/// corners and the bottom.
#[inline]
fn eval_lens(p: Vec3, center: Vec3, shape: Vec3, half_depth: f32, rotation: Quat) -> (f32, Vec3) {
    let q = rotation.conjugate() * (p - center);
    let shape = shape.max(Vec3::splat(1e-5));
    let arc = |height: f32, sign: f32| {
        let radius = (shape.x * shape.x + height * height) / (2.0 * height);
        let from = Vec3::new(q.x, q.y - sign * (height - radius), 0.0);
        let len = from.length().max(1e-8);
        (len - radius, from / len)
    };
    let cap = (q.z.abs() - half_depth, Vec3::Z * q.z.signum());
    let (d, g) = [arc(shape.y, 1.0), arc(shape.z, -1.0), cap]
        .into_iter()
        .max_by(|a, b| a.0.total_cmp(&b.0))
        .unwrap_or(cap);
    (d, rotation * g)
}

#[inline]
fn orthonormal_arc_axes(dir: Vec3, bend_dir: Vec3) -> (Vec3, Vec3) {
    let u_fwd = dir.try_normalize().unwrap_or(Vec3::Y);
    let raw_bend = bend_dir - u_fwd * bend_dir.dot(u_fwd);
    let u_bend = raw_bend.try_normalize().unwrap_or_else(|| {
        let fallback = if u_fwd.y.abs() < 0.9 {
            Vec3::Y
        } else {
            Vec3::X
        };
        (fallback - u_fwd * fallback.dot(u_fwd)).normalize_or(Vec3::Z)
    });
    (u_fwd, u_bend)
}

#[inline]
fn arc_spine_point(
    origin: Vec3,
    u_fwd: Vec3,
    u_bend: Vec3,
    length: f32,
    curvature: f32,
    t: f32,
) -> Vec3 {
    let s = length * t;
    if curvature.abs() < 1e-3 {
        origin + u_fwd * s + u_bend * (0.5 * curvature * s * s)
    } else {
        let r = 1.0 / curvature;
        let theta = s * curvature;
        origin + u_fwd * (r * theta.sin()) + u_bend * (r * (1.0 - theta.cos()))
    }
}

#[inline]
fn eval_horn_arc(
    p: Vec3,
    origin: Vec3,
    dir: Vec3,
    bend_dir: Vec3,
    length: f32,
    curvature: f32,
    base_r: f32,
    tip_r: f32,
) -> (f32, Vec3) {
    let (u_fwd, u_bend) = orthonormal_arc_axes(dir, bend_dir);
    if curvature.abs() < 1e-3 {
        let tip = origin + u_fwd * length;
        return eval_tapered_capsule(p, origin, tip, base_r, tip_r);
    }
    let u_side = u_fwd.cross(u_bend);
    let rel = p - origin;
    let x = rel.dot(u_fwd);
    let y = rel.dot(u_bend);
    let z = rel.dot(u_side);

    let sign = curvature.signum();
    let abs_k = curvature.abs();
    let r = 1.0 / abs_k;
    let y_signed = y * sign;
    let max_theta = (length * abs_k).min(std::f32::consts::TAU * 0.85);
    let phi = x.atan2(r - y_signed);
    let theta = if phi < -0.5 * (std::f32::consts::TAU - max_theta) {
        max_theta
    } else {
        phi.clamp(0.0, max_theta)
    };
    let t = (theta / max_theta.max(1e-6)).clamp(0.0, 1.0);
    let sx = r * theta.sin();
    let sy = sign * r * (1.0 - theta.cos());
    let dx = x - sx;
    let dy = y - sy;
    let dz = z;
    let dist = (dx * dx + dy * dy + dz * dz).sqrt();
    let r_t = base_r + (tip_r - base_r) * (t * (2.0 - t) * 0.5 + 0.5 * t);
    let grad_local = if dist > 1e-8 {
        (u_fwd * dx + u_bend * dy + u_side * dz) / dist
    } else {
        u_fwd
    };
    (dist - r_t, grad_local)
}
