//! Analytic narrowphase contact generation for sphere, capsule, and box primitive pairs.

use glam::{Quat, Vec3};

use super::{
    ContactManifold, ContactPoint, ManifoldPoints, any_perpendicular_unit, make_contact_point,
};
use crate::body::RigidBodyId;

// ---------------------------------------------------------------------------
// Sphere - Sphere
// ---------------------------------------------------------------------------

pub(super) fn collide_sphere_sphere(
    id_a: RigidBodyId,
    pos_a: Vec3,
    rot_a: Quat,
    ra: f32,
    id_b: RigidBodyId,
    pos_b: Vec3,
    rot_b: Quat,
    rb: f32,
) -> Option<ContactManifold> {
    let d = pos_b - pos_a;
    let dist_sq = d.length_squared();
    let r_sum = ra + rb;
    if dist_sq > r_sum * r_sum {
        return None;
    }
    let dist = dist_sq.sqrt();
    let normal = if dist > 1e-6 { d / dist } else { Vec3::Y };
    let penetration = (r_sum - dist).max(0.0);
    let world_a = pos_a + normal * ra;
    let world_b = pos_b - normal * rb;
    Some(ContactManifold {
        body_a: id_a,
        body_b: id_b,
        normal,
        points: ManifoldPoints::from_single(make_contact_point(
            pos_a,
            rot_a,
            pos_b,
            rot_b,
            world_a,
            world_b,
            penetration,
        )),
    })
}

// ---------------------------------------------------------------------------
// Sphere - Box (exterior + deep interior sphere centers)
// ---------------------------------------------------------------------------

pub(super) fn collide_sphere_box(
    id_a: RigidBodyId,
    pos_s: Vec3,
    rot_s: Quat,
    radius: f32,
    id_b: RigidBodyId,
    pos_b: Vec3,
    rot_b: Quat,
    he: Vec3,
) -> Option<ContactManifold> {
    let inv_qb = rot_b.conjugate();
    let local_s = inv_qb * (pos_s - pos_b);
    let closest = local_s.clamp(-he, he);
    let diff = local_s - closest;
    let dist_sq = diff.length_squared();

    if dist_sq > radius * radius {
        return None;
    }

    let (local_n, surface_local, penetration) = if dist_sq > 1e-12 {
        let dist = dist_sq.sqrt();
        // `diff` points Box -> Sphere (`B -> A`), so `A -> B` is `-diff / dist`.
        (-diff / dist, closest, radius - dist)
    } else {
        // Sphere center lies on or inside the OBB: find the nearest exit face of `[-he, +he]`.
        let faces = [
            (
                he.x - local_s.x,
                Vec3::X,
                Vec3::new(he.x, local_s.y, local_s.z),
            ),
            (
                he.x + local_s.x,
                Vec3::NEG_X,
                Vec3::new(-he.x, local_s.y, local_s.z),
            ),
            (
                he.y - local_s.y,
                Vec3::Y,
                Vec3::new(local_s.x, he.y, local_s.z),
            ),
            (
                he.y + local_s.y,
                Vec3::NEG_Y,
                Vec3::new(local_s.x, -he.y, local_s.z),
            ),
            (
                he.z - local_s.z,
                Vec3::Z,
                Vec3::new(local_s.x, local_s.y, he.z),
            ),
            (
                he.z + local_s.z,
                Vec3::NEG_Z,
                Vec3::new(local_s.x, local_s.y, -he.z),
            ),
        ];
        let mut best = faces[0];
        for cand in &faces[1..] {
            if cand.0 < best.0 {
                best = *cand;
            }
        }
        // `best.1` is outward from Box B toward Sphere A (`B -> A`), so `A -> B` is `-best.1`.
        (-best.1, best.2, radius + best.0.max(0.0))
    };

    let normal = (rot_b * local_n).normalize_or(Vec3::Y);
    let world_a = pos_s + normal * radius;
    let world_b = pos_b + rot_b * surface_local;
    Some(ContactManifold {
        body_a: id_a,
        body_b: id_b,
        normal,
        points: ManifoldPoints::from_single(make_contact_point(
            pos_s,
            rot_s,
            pos_b,
            rot_b,
            world_a,
            world_b,
            penetration,
        )),
    })
}

// ---------------------------------------------------------------------------
// Exact 3D Segment - Segment Closest Points & Capsule - Capsule
// ---------------------------------------------------------------------------

/// Exact closest points `(s, t, c1, c2)` between 3D line segments `[p1, q1]` and `[p2, q2]`,
/// where `c1 = p1 + s * (q1 - p1)` and `c2 = p2 + t * (q2 - p2)` with `s, t in 0.0..=1.0`.
pub fn closest_points_segment_segment(
    p1: Vec3,
    q1: Vec3,
    p2: Vec3,
    q2: Vec3,
) -> (f32, f32, Vec3, Vec3) {
    let d1 = q1 - p1;
    let d2 = q2 - p2;
    let r = p1 - p2;
    let a = d1.length_squared();
    let e = d2.length_squared();
    let f = d2.dot(r);

    if a <= 1e-12 && e <= 1e-12 {
        return (0.0, 0.0, p1, p2);
    }
    if a <= 1e-12 {
        let t = (f / e).clamp(0.0, 1.0);
        return (0.0, t, p1, p2 + d2 * t);
    }
    let c = d1.dot(r);
    if e <= 1e-12 {
        let s = (-c / a).clamp(0.0, 1.0);
        return (s, 0.0, p1 + d1 * s, p2);
    }

    let b = d1.dot(d2);
    let denom = a * e - b * b;

    let mut s = if denom > 1e-10 {
        ((b * f - c * e) / denom).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let mut t = (b * s + f) / e;
    if t < 0.0 {
        t = 0.0;
        s = (-c / a).clamp(0.0, 1.0);
    } else if t > 1.0 {
        t = 1.0;
        s = ((b - c) / a).clamp(0.0, 1.0);
    }

    (s, t, p1 + d1 * s, p2 + d2 * t)
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal pair test takes unpacked poses, precomputed axes, and capsule dimensions"
)]
pub(super) fn collide_capsule_capsule(
    id_a: RigidBodyId,
    pos_a: Vec3,
    rot_a: Quat,
    axis_a: Vec3,
    ra: f32,
    hha: f32,
    id_b: RigidBodyId,
    pos_b: Vec3,
    rot_b: Quat,
    axis_b: Vec3,
    rb: f32,
    hhb: f32,
) -> Option<ContactManifold> {
    let p1 = pos_a - axis_a * hha;
    let q1 = pos_a + axis_a * hha;
    let p2 = pos_b - axis_b * hhb;
    let q2 = pos_b + axis_b * hhb;

    let r_sum = ra + rb;

    // Check parallel non-degenerate capsules for stable 2-point contact support.
    if hha > 1e-4 && hhb > 1e-4 && axis_a.dot(axis_b).abs() > 0.999 {
        let len_a = 2.0 * hha;
        let proj_p2 = (p2 - p1).dot(axis_a) / len_a;
        let proj_q2 = (q2 - p1).dot(axis_a) / len_a;
        let s_lo = proj_p2.min(proj_q2).clamp(0.0, 1.0);
        let s_hi = proj_p2.max(proj_q2).clamp(0.0, 1.0);
        if s_hi - s_lo > 1e-3 {
            let ca0 = p1 + (q1 - p1) * s_lo;
            let cb0 = closest_point_on_segment(ca0, p2, q2);
            let ca1 = p1 + (q1 - p1) * s_hi;
            let cb1 = closest_point_on_segment(ca1, p2, q2);
            let d0 = cb0 - ca0;
            let dist0_sq = d0.length_squared();
            if dist0_sq <= r_sum * r_sum {
                let dist0 = dist0_sq.sqrt();
                let normal = if dist0 > 1e-6 {
                    d0 / dist0
                } else {
                    any_perpendicular_unit(axis_a)
                };
                let mut pts = ManifoldPoints::new();
                pts.push(make_contact_point(
                    pos_a,
                    rot_a,
                    pos_b,
                    rot_b,
                    ca0 + normal * ra,
                    cb0 - normal * rb,
                    r_sum - dist0,
                ));
                let dist1 = (cb1 - ca1).length();
                if dist1 <= r_sum {
                    pts.push(make_contact_point(
                        pos_a,
                        rot_a,
                        pos_b,
                        rot_b,
                        ca1 + normal * ra,
                        cb1 - normal * rb,
                        r_sum - dist1,
                    ));
                }
                return Some(ContactManifold {
                    body_a: id_a,
                    body_b: id_b,
                    normal,
                    points: pts,
                });
            }
        }
    }

    let (_s, _t, c1, c2) = closest_points_segment_segment(p1, q1, p2, q2);
    let d = c2 - c1;
    let dist_sq = d.length_squared();
    if dist_sq > r_sum * r_sum {
        return None;
    }
    let dist = dist_sq.sqrt();
    let normal = if dist > 1e-6 {
        d / dist
    } else if (pos_b - pos_a).length_squared() > 1e-8 {
        (pos_b - pos_a).normalize()
    } else {
        any_perpendicular_unit(axis_a)
    };
    let penetration = (r_sum - dist).max(0.0);
    Some(ContactManifold {
        body_a: id_a,
        body_b: id_b,
        normal,
        points: ManifoldPoints::from_single(make_contact_point(
            pos_a,
            rot_a,
            pos_b,
            rot_b,
            c1 + normal * ra,
            c2 - normal * rb,
            penetration,
        )),
    })
}

#[inline]
fn closest_point_on_segment(p: Vec3, a: Vec3, b: Vec3) -> Vec3 {
    let ab = b - a;
    let len_sq = ab.length_squared();
    if len_sq <= 1e-12 {
        return a;
    }
    let t = ((p - a).dot(ab) / len_sq).clamp(0.0, 1.0);
    a + ab * t
}

// ---------------------------------------------------------------------------
// Capsule - Box (Exact Piecewise-Quadratic Segment-OBB + 6-Axis Interior SAT)
// ---------------------------------------------------------------------------

/// Analytically minimizes `||S(t) - clamp(S(t), -he, +he)||²` for `S(t) = p0 + t * (p1 - p0)` on
/// `t in [0, 1]`, returning `(t_star, seg_point, box_point, dist_sq)`.
fn closest_point_segment_aabb(p0: Vec3, p1: Vec3, he: Vec3) -> (f32, Vec3, Vec3, f32) {
    let d = p1 - p0;
    let mut knots = [0.0_f32; 8];
    knots[0] = 0.0;
    knots[1] = 1.0;
    let mut count = 2_usize;

    for axis in 0..3 {
        let da = d[axis];
        if da.abs() > 1e-8 {
            for bound in [-he[axis], he[axis]] {
                let t = (bound - p0[axis]) / da;
                if t > 0.0 && t < 1.0 {
                    knots[count] = t;
                    count += 1;
                }
            }
        }
    }

    knots[..count].sort_by(f32::total_cmp);

    let mut best_t = 0.0_f32;
    let mut best_dist_sq = f32::INFINITY;

    for i in 0..(count - 1) {
        let t_lo = knots[i];
        let t_hi = knots[i + 1];
        if t_hi - t_lo <= 1e-9 {
            let pt = p0 + d * t_lo;
            let cl = pt.clamp(-he, he);
            let dsq = (pt - cl).length_squared();
            if dsq < best_dist_sq {
                best_dist_sq = dsq;
                best_t = t_lo;
            }
            continue;
        }
        let mid = 0.5 * (t_lo + t_hi);
        let p_mid = p0 + d * mid;
        // On `(t_lo, t_hi)`, `S(t) - clamp(S(t))` is strictly linear `u + t * v`.
        let mut u = Vec3::ZERO;
        let mut v = Vec3::ZERO;
        for axis in 0..3 {
            if p_mid[axis] < -he[axis] {
                u[axis] = p0[axis] + he[axis];
                v[axis] = d[axis];
            } else if p_mid[axis] > he[axis] {
                u[axis] = p0[axis] - he[axis];
                v[axis] = d[axis];
            }
        }
        let vv = v.length_squared();
        let t_cand = if vv > 1e-12 {
            (-u.dot(v) / vv).clamp(t_lo, t_hi)
        } else {
            t_lo
        };
        let pt = p0 + d * t_cand;
        let cl = pt.clamp(-he, he);
        let dsq = (pt - cl).length_squared();
        if dsq < best_dist_sq {
            best_dist_sq = dsq;
            best_t = t_cand;
        }
    }

    // Also explicitly check t = 1.0 in case the final interval collapsed.
    let pt1 = p1;
    let cl1 = pt1.clamp(-he, he);
    let dsq1 = (pt1 - cl1).length_squared();
    if dsq1 < best_dist_sq {
        best_dist_sq = dsq1;
        best_t = 1.0;
    }

    let seg_pt = p0 + d * best_t;
    let box_pt = seg_pt.clamp(-he, he);
    (best_t, seg_pt, box_pt, best_dist_sq)
}

/// 6-axis SAT between an interior segment `[lp0, lp1]` and `[-he, +he]`.
fn capsule_box_interior_sat(
    lp0: Vec3,
    lp1: Vec3,
    he: Vec3,
    radius: f32,
) -> (Vec3, Vec3, Vec3, f32) {
    let seg_dir = lp1 - lp0;
    let box_axes = [Vec3::X, Vec3::Y, Vec3::Z];
    let mut best_overlap = f32::INFINITY;
    let mut best_n = Vec3::NEG_Y;

    for (i, &ax) in box_axes.iter().enumerate() {
        let s_min = lp0[i].min(lp1[i]);
        let s_max = lp0[i].max(lp1[i]);
        let ov_pos = he[i] - s_min;
        let ov_neg = s_max + he[i];
        if ov_pos <= ov_neg && ov_pos < best_overlap {
            best_overlap = ov_pos;
            best_n = -ax;
        } else if ov_neg < best_overlap {
            best_overlap = ov_neg;
            best_n = ax;
        }
    }

    for ax in box_axes {
        let cross = seg_dir.cross(ax);
        let len_sq = cross.length_squared();
        if len_sq < 1e-8 {
            continue;
        }
        let u = cross / len_sq.sqrt();
        let r_box = he.x * u.x.abs() + he.y * u.y.abs() + he.z * u.z.abs();
        let p0 = lp0.dot(u);
        let p1 = lp1.dot(u);
        let ov_pos = r_box - p0.min(p1);
        let ov_neg = p0.max(p1) + r_box;
        let (ov, cand_n) = if ov_pos <= ov_neg {
            (ov_pos, -u)
        } else {
            (ov_neg, u)
        };
        if ov + 1e-3 < best_overlap {
            best_overlap = ov;
            best_n = cand_n;
        }
    }

    let mid_seg = find_segment_box_clipped_midpoint(lp0, lp1, he);
    let pen = radius + best_overlap.max(0.0);
    let b_pt = mid_seg + best_n * best_overlap.max(0.0);
    (best_n, mid_seg, b_pt, pen)
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal pair test takes unpacked poses, precomputed capsule axis, and dimensions"
)]
pub(super) fn collide_capsule_box(
    id_a: RigidBodyId,
    pos_c: Vec3,
    rot_c: Quat,
    cap_axis_world: Vec3,
    radius: f32,
    hh: f32,
    id_b: RigidBodyId,
    pos_b: Vec3,
    rot_b: Quat,
    he: Vec3,
) -> Option<ContactManifold> {
    if hh <= 1e-6 {
        return collide_sphere_box(id_a, pos_c, rot_c, radius, id_b, pos_b, rot_b, he);
    }

    let inv_qb = rot_b.conjugate();
    let lp0 = inv_qb * (pos_c - cap_axis_world * hh - pos_b);
    let lp1 = inv_qb * (pos_c + cap_axis_world * hh - pos_b);

    let (_t, seg_pt, box_pt, dist_sq) = closest_point_segment_aabb(lp0, lp1, he);
    if dist_sq > radius * radius {
        return None;
    }

    let (local_n, primary_seg, primary_box, primary_pen) = if dist_sq > 1e-10 {
        let dist = dist_sq.sqrt();
        // `seg_pt - box_pt` points Box B -> Capsule A (`B -> A`), so `A -> B` is `-(seg_pt - box_pt) / dist`.
        let ln = -(seg_pt - box_pt) / dist;
        (ln, seg_pt, box_pt, radius - dist)
    } else {
        capsule_box_interior_sat(lp0, lp1, he, radius)
    };

    let normal = (rot_b * local_n).normalize_or(Vec3::Y);
    let mut points = ManifoldPoints::new();

    // Check if the capsule lies parallel to a box face so both clipped endpoints form a 2-point manifold.
    let seg_unit = (lp1 - lp0).normalize_or_zero();
    if seg_unit.length_squared() > 0.5
        && local_n.dot(seg_unit).abs() < 0.08
        && let Some((c0, c1)) = clip_segment_to_box_slabs_perp(lp0, lp1, he, local_n)
    {
        for seg_end in [c0, c1] {
            let b_cl = seg_end.clamp(-he, he);
            let delta = seg_end - b_cl;
            let signed_d = -delta.dot(local_n);
            let dist_to_box = delta.length();
            let pen = if dist_to_box > 1e-7 {
                if delta.dot(-local_n) >= 0.0 {
                    radius - dist_to_box
                } else {
                    radius + dist_to_box
                }
            } else {
                radius + signed_d.max(0.0)
            };
            if pen >= 0.0 {
                let wa = pos_b + rot_b * (seg_end + local_n * radius);
                let wb = pos_b + rot_b * b_cl;
                if points
                    .iter()
                    .all(|p: &ContactPoint| p.world_b.distance_squared(wb) > 1e-4)
                {
                    points.push(make_contact_point(pos_c, rot_c, pos_b, rot_b, wa, wb, pen));
                }
            }
        }
    }

    if points.is_empty() {
        let wa = pos_b + rot_b * (primary_seg + local_n * radius);
        let wb = pos_b + rot_b * primary_box;
        points.push(make_contact_point(
            pos_c,
            rot_c,
            pos_b,
            rot_b,
            wa,
            wb,
            primary_pen,
        ));
    }

    Some(ContactManifold {
        body_a: id_a,
        body_b: id_b,
        normal,
        points,
    })
}

fn find_segment_box_clipped_midpoint(p0: Vec3, p1: Vec3, he: Vec3) -> Vec3 {
    let d = p1 - p0;
    let mut t0 = 0.0_f32;
    let mut t1 = 1.0_f32;
    for axis in 0..3 {
        if d[axis].abs() < 1e-8 {
            if p0[axis] < -he[axis] || p0[axis] > he[axis] {
                return (0.5 * (p0 + p1)).clamp(-he, he);
            }
        } else {
            let inv = 1.0 / d[axis];
            let a = (-he[axis] - p0[axis]) * inv;
            let b = (he[axis] - p0[axis]) * inv;
            let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
            t0 = t0.max(lo);
            t1 = t1.min(hi);
        }
    }
    if t0 <= t1 {
        p0 + d * (0.5 * (t0 + t1))
    } else {
        (0.5 * (p0 + p1)).clamp(-he, he)
    }
}

fn clip_segment_to_box_slabs_perp(
    p0: Vec3,
    p1: Vec3,
    he: Vec3,
    local_n: Vec3,
) -> Option<(Vec3, Vec3)> {
    let abs_n = local_n.abs();
    let dom = if abs_n.x >= abs_n.y && abs_n.x >= abs_n.z {
        0
    } else if abs_n.y >= abs_n.z {
        1
    } else {
        2
    };
    let d = p1 - p0;
    let mut t0 = 0.0_f32;
    let mut t1 = 1.0_f32;
    for axis in 0..3 {
        if axis == dom {
            continue;
        }
        if d[axis].abs() < 1e-8 {
            if p0[axis] < -he[axis] || p0[axis] > he[axis] {
                return None;
            }
        } else {
            let inv = 1.0 / d[axis];
            let a = (-he[axis] - p0[axis]) * inv;
            let b = (he[axis] - p0[axis]) * inv;
            let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
            t0 = t0.max(lo);
            t1 = t1.min(hi);
            if t0 > t1 {
                return None;
            }
        }
    }
    Some((p0 + d * t0, p0 + d * t1))
}
