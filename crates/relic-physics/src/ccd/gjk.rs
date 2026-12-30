//! Allocation-free 3D Core-Shape GJK closest-point distance solver for [`super::compute_ccd_toi`].

use glam::{Quat, Vec3};

use crate::body::{PhysicsShape, normalize_quat_safe};

const MAX_GJK_ITERS: usize = 20;

#[derive(Clone, Copy)]
pub(super) enum CoreConvex {
    Point {
        pos: Vec3,
        radius: f32,
    },
    Segment {
        p0: Vec3,
        p1: Vec3,
        radius: f32,
    },
    Obb {
        pos: Vec3,
        rot: Quat,
        inv_rot: Quat,
        he: Vec3,
    },
    Triangle {
        a: Vec3,
        b: Vec3,
        c: Vec3,
    },
}

impl CoreConvex {
    pub(super) fn from_shape(shape: &PhysicsShape, pos: Vec3, rot: Quat) -> Option<Self> {
        let q = normalize_quat_safe(rot);
        match shape {
            PhysicsShape::Sphere { radius } => Some(Self::Point {
                pos,
                radius: radius.abs(),
            }),
            PhysicsShape::Capsule {
                radius,
                half_height,
            } => {
                let hh = half_height.abs();
                if hh <= 1e-6 {
                    Some(Self::Point {
                        pos,
                        radius: radius.abs(),
                    })
                } else {
                    let off = (q * Vec3::Y) * hh;
                    Some(Self::Segment {
                        p0: pos - off,
                        p1: pos + off,
                        radius: radius.abs(),
                    })
                }
            }
            PhysicsShape::Box { half_extents } => Some(Self::Obb {
                pos,
                rot: q,
                inv_rot: q.conjugate(),
                he: half_extents.abs(),
            }),
            PhysicsShape::TriMesh { .. } => None,
        }
    }

    #[inline]
    fn rounding_radius(&self) -> f32 {
        match *self {
            Self::Point { radius, .. } | Self::Segment { radius, .. } => radius,
            Self::Obb { .. } | Self::Triangle { .. } => 0.0,
        }
    }

    #[inline]
    fn center(&self) -> Vec3 {
        match *self {
            Self::Point { pos, .. } | Self::Obb { pos, .. } => pos,
            Self::Segment { p0, p1, .. } => 0.5 * (p0 + p1),
            Self::Triangle { a, b, c } => (a + b + c) * (1.0 / 3.0),
        }
    }

    #[inline]
    fn support(&self, dir: Vec3) -> Vec3 {
        match *self {
            Self::Point { pos, .. } => pos,
            Self::Segment { p0, p1, .. } => {
                if (p1 - p0).dot(dir) >= 0.0 {
                    p1
                } else {
                    p0
                }
            }
            Self::Obb {
                pos,
                rot,
                inv_rot,
                he,
            } => {
                let ld = inv_rot * dir;
                let local_pt = Vec3::new(
                    if ld.x >= 0.0 { he.x } else { -he.x },
                    if ld.y >= 0.0 { he.y } else { -he.y },
                    if ld.z >= 0.0 { he.z } else { -he.z },
                );
                pos + rot * local_pt
            }
            Self::Triangle { a, b, c } => {
                let da = a.dot(dir);
                let db = b.dot(dir);
                let dc = c.dot(dir);
                if da >= db && da >= dc {
                    a
                } else if db >= dc {
                    b
                } else {
                    c
                }
            }
        }
    }
}

#[derive(Clone, Copy, Default)]
struct SimplexVert {
    v: Vec3,
    pa: Vec3,
    pb: Vec3,
}

pub(super) enum GjkSeparation {
    Separated {
        gap: f32,
        normal_a_to_b: Vec3,
        point_b: Vec3,
    },
    Overlapping,
}

pub(super) fn gjk_distance(a: &CoreConvex, b: &CoreConvex) -> GjkSeparation {
    let r_a = a.rounding_radius();
    let r_b = b.rounding_radius();
    let r_sum = r_a + r_b;

    let mut dir = b.center() - a.center();
    if dir.length_squared() <= 1e-12 {
        dir = Vec3::X;
    }

    let sample = |d: Vec3| -> SimplexVert {
        let pa = a.support(d);
        let pb = b.support(-d);
        SimplexVert { v: pa - pb, pa, pb }
    };

    let mut simplex = [SimplexVert::default(); 4];
    simplex[0] = sample(dir);
    let mut len = 1_usize;

    for _ in 0..MAX_GJK_ITERS {
        let (closest_v, _closest_pa, closest_pb) = reduce_simplex_to_origin(&mut simplex, &mut len);
        let dist_sq = closest_v.length_squared();
        if dist_sq <= 1e-12 || len == 4 {
            return GjkSeparation::Overlapping;
        }

        let search_dir = -closest_v;
        let cand = sample(search_dir);

        let improvement = (cand.v - closest_v).dot(search_dir);
        if improvement <= 1e-6 * dist_sq.sqrt().max(1.0)
            || simplex[..len]
                .iter()
                .any(|s| (s.v - cand.v).length_squared() <= 1e-12)
        {
            let core_dist = dist_sq.sqrt();
            let gap = core_dist - r_sum;
            if gap <= 0.0 {
                return GjkSeparation::Overlapping;
            }
            let normal_a_to_b = -closest_v / core_dist;
            let point_b = closest_pb - normal_a_to_b * r_b;
            return GjkSeparation::Separated {
                gap,
                normal_a_to_b,
                point_b,
            };
        }

        simplex[len] = cand;
        len += 1;
    }

    let (closest_v, _pa, closest_pb) = reduce_simplex_to_origin(&mut simplex, &mut len);
    let dist_sq = closest_v.length_squared();
    if dist_sq <= r_sum * r_sum {
        return GjkSeparation::Overlapping;
    }
    let core_dist = dist_sq.sqrt();
    let normal_a_to_b = -closest_v / core_dist;
    GjkSeparation::Separated {
        gap: core_dist - r_sum,
        normal_a_to_b,
        point_b: closest_pb - normal_a_to_b * r_b,
    }
}

fn reduce_simplex_to_origin(s: &mut [SimplexVert; 4], len: &mut usize) -> (Vec3, Vec3, Vec3) {
    match *len {
        1 => (s[0].v, s[0].pa, s[0].pb),
        2 => {
            let a = s[0];
            let b = s[1];
            let ab = b.v - a.v;
            let ab_sq = ab.length_squared();
            if ab_sq <= 1e-12 {
                *len = 1;
                return (a.v, a.pa, a.pb);
            }
            let t = -a.v.dot(ab) / ab_sq;
            if t <= 0.0 {
                *len = 1;
                (a.v, a.pa, a.pb)
            } else if t >= 1.0 {
                s[0] = b;
                *len = 1;
                (b.v, b.pa, b.pb)
            } else {
                (
                    a.v + ab * t,
                    a.pa + (b.pa - a.pa) * t,
                    a.pb + (b.pb - a.pb) * t,
                )
            }
        }
        3 => closest_on_triangle_simplex(s, len),
        _ => closest_on_tetra_simplex(s, len),
    }
}

fn closest_on_triangle_simplex(s: &mut [SimplexVert; 4], len: &mut usize) -> (Vec3, Vec3, Vec3) {
    let a = s[0];
    let b = s[1];
    let c = s[2];
    let ab = b.v - a.v;
    let ac = c.v - a.v;
    let ao = -a.v;

    let d1 = ab.dot(ao);
    let d2 = ac.dot(ao);
    if d1 <= 0.0 && d2 <= 0.0 {
        *len = 1;
        return (a.v, a.pa, a.pb);
    }

    let bo = -b.v;
    let d3 = ab.dot(bo);
    let d4 = ac.dot(bo);
    if d3 >= 0.0 && d4 <= d3 {
        s[0] = b;
        *len = 1;
        return (b.v, b.pa, b.pb);
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let w = d1 / (d1 - d3).max(1e-12);
        *len = 2;
        return (
            a.v + ab * w,
            a.pa + (b.pa - a.pa) * w,
            a.pb + (b.pb - a.pb) * w,
        );
    }

    let co = -c.v;
    let d5 = ab.dot(co);
    let d6 = ac.dot(co);
    if d6 >= 0.0 && d5 <= d6 {
        s[0] = c;
        *len = 1;
        return (c.v, c.pa, c.pb);
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6).max(1e-12);
        s[1] = c;
        *len = 2;
        return (
            a.v + ac * w,
            a.pa + (c.pa - a.pa) * w,
            a.pb + (c.pb - a.pb) * w,
        );
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6)).max(1e-12);
        s[0] = b;
        s[1] = c;
        *len = 2;
        return (
            b.v + (c.v - b.v) * w,
            b.pa + (c.pa - b.pa) * w,
            b.pb + (c.pb - b.pb) * w,
        );
    }

    let sum = va + vb + vc;
    if sum.abs() <= 1e-12 {
        *len = 2;
        return reduce_simplex_to_origin(s, len);
    }
    let inv = 1.0 / sum;
    let u = va * inv;
    let v = vb * inv;
    let w = vc * inv;
    (
        a.v * u + b.v * v + c.v * w,
        a.pa * u + b.pa * v + c.pa * w,
        a.pb * u + b.pb * v + c.pb * w,
    )
}

fn closest_on_tetra_simplex(s: &mut [SimplexVert; 4], len: &mut usize) -> (Vec3, Vec3, Vec3) {
    let verts = *s;
    let faces: [(usize, usize, usize, usize); 4] =
        [(0, 1, 2, 3), (0, 2, 3, 1), (0, 3, 1, 2), (1, 3, 2, 0)];

    let mut best_dist_sq = f32::INFINITY;
    let mut best_simplex = ([SimplexVert::default(); 4], 4_usize);
    let mut best_res = (Vec3::ZERO, verts[0].pa, verts[0].pb);
    let mut outside_any = false;

    for (i0, i1, i2, opp) in faces {
        let va = verts[i0].v;
        let vb = verts[i1].v;
        let vc = verts[i2].v;
        let vd = verts[opp].v;
        let n = (vb - va).cross(vc - va);
        let sign_o = (-va).dot(n);
        let sign_d = (vd - va).dot(n);
        if sign_o * sign_d < 0.0 || n.length_squared() <= 1e-12 {
            outside_any = true;
            let mut face_s = [verts[i0], verts[i1], verts[i2], SimplexVert::default()];
            let mut face_len = 3_usize;
            let res = closest_on_triangle_simplex(&mut face_s, &mut face_len);
            let d2 = res.0.length_squared();
            if d2 < best_dist_sq {
                best_dist_sq = d2;
                best_simplex = (face_s, face_len);
                best_res = res;
            }
        }
    }

    if !outside_any {
        *len = 4;
        return (Vec3::ZERO, verts[0].pa, verts[0].pb);
    }

    *s = best_simplex.0;
    *len = best_simplex.1;
    best_res
}
