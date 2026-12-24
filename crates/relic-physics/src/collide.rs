//! Exact narrowphase contact manifold generation
//! ([`ContactPoint`], [`ContactManifold`], [`collide_shapes`]) across spheres, oriented boxes,
//! capsules, and `O(log N)` BVH-accelerated concave triangle meshes.

use glam::{Mat3, Quat, Vec3};
use relic_core::Aabb;

use crate::body::{PhysicsShape, RigidBody, RigidBodyId, normalize_quat_safe};
use crate::bvh::TriMeshBvh;

mod trimesh;

pub use crate::manifold::{
    ContactManifold, ContactPoint, MAX_MANIFOLD_POINTS, ManifoldPoints, ManifoldPointsIntoIter,
};
pub use trimesh::closest_point_on_triangle;
use trimesh::{ConvexPose, RawTriContact, TriMeshPose, collide_convex_trimesh};

const MAX_NORMAL_CLUSTERS: usize = 6;

/// Lightweight pre-reduction world contact candidate (avoids computing local-anchor quaternion
/// transforms on clipped polygon/cluster points that get discarded during 4-point reduction).
#[derive(Clone, Copy, Default)]
pub(crate) struct WorldContactCandidate {
    pub(crate) world_a: Vec3,
    pub(crate) world_b: Vec3,
    pub(crate) penetration: f32,
}

/// Reusable scratch buffers for convex-vs-`TriMesh` narrowphase clustering without heap churn.
#[derive(Default)]
pub(crate) struct TriContactScratch {
    raw_contacts: Vec<RawTriContact>,
    clusters: [Vec<WorldContactCandidate>; MAX_NORMAL_CLUSTERS],
}

#[derive(Clone, Copy)]
pub(crate) struct ShapeQueryRef<'a> {
    pub(crate) id: RigidBodyId,
    pub(crate) shape: &'a PhysicsShape,
    pub(crate) pos: Vec3,
    pub(crate) rot: Quat,
    pub(crate) bvh: Option<&'a TriMeshBvh>,
    pub(crate) world_aabb: Option<Aabb>,
}

/// Computes contact manifold(s) between two [`PhysicsShape`]s at world poses `(pos_a, rot_a)` and
/// `(pos_b, rot_b)` without pre-cached BVHs (builds a temporary [`TriMeshBvh`] if needed).
pub fn collide_shapes(
    id_a: RigidBodyId,
    shape_a: &PhysicsShape,
    pos_a: Vec3,
    rot_a: Quat,
    id_b: RigidBodyId,
    shape_b: &PhysicsShape,
    pos_b: Vec3,
    rot_b: Quat,
) -> Vec<ContactManifold> {
    let mut out = Vec::new();
    collide_shapes_into(
        ShapeQueryRef {
            id: id_a,
            shape: shape_a,
            pos: pos_a,
            rot: rot_a,
            bvh: None,
            world_aabb: None,
        },
        ShapeQueryRef {
            id: id_b,
            shape: shape_b,
            pos: pos_b,
            rot: rot_b,
            bvh: None,
            world_aabb: None,
        },
        &mut out,
    );
    out
}

/// Computes narrowphase contact manifold(s) between two shape poses, appending them to `out`.
pub(crate) fn collide_shapes_into(
    a: ShapeQueryRef<'_>,
    b: ShapeQueryRef<'_>,
    out: &mut Vec<ContactManifold>,
) {
    let mut tri_scratch = TriContactScratch::default();
    collide_shapes_into_with_scratch(a, b, out, &mut tri_scratch);
}

/// Computes narrowphase contact manifold(s) reusing `tri_scratch` to avoid per-pair heap allocations.
#[inline]
pub(crate) fn collide_shapes_into_with_scratch(
    a: ShapeQueryRef<'_>,
    b: ShapeQueryRef<'_>,
    out: &mut Vec<ContactManifold>,
    tri_scratch: &mut TriContactScratch,
) {
    collide_shapes_inner(a, b, false, out, tri_scratch);
}

/// Computes narrowphase contact manifold(s) when `a.rot` and `b.rot` have already been normalized
/// via [`normalize_quat_safe`] once per body for the detection pass.
#[inline]
pub(crate) fn collide_shapes_prenormalized_into(
    a: ShapeQueryRef<'_>,
    b: ShapeQueryRef<'_>,
    out: &mut Vec<ContactManifold>,
    tri_scratch: &mut TriContactScratch,
) {
    collide_shapes_inner(a, b, true, out, tri_scratch);
}

fn collide_shapes_inner(
    a: ShapeQueryRef<'_>,
    b: ShapeQueryRef<'_>,
    rot_normalized: bool,
    out: &mut Vec<ContactManifold>,
    tri_scratch: &mut TriContactScratch,
) {
    let id_a = a.id;
    let shape_a = a.shape;
    let pos_a = a.pos;
    let bvh_a = a.bvh;
    let id_b = b.id;
    let shape_b = b.shape;
    let pos_b = b.pos;
    let bvh_b = b.bvh;
    let (qa, qb) = if rot_normalized {
        (a.rot, b.rot)
    } else {
        (normalize_quat_safe(a.rot), normalize_quat_safe(b.rot))
    };

    match (shape_a, shape_b) {
        (PhysicsShape::Sphere { radius: ra }, PhysicsShape::Sphere { radius: rb }) => {
            if let Some(m) =
                collide_sphere_sphere(id_a, pos_a, qa, ra.abs(), id_b, pos_b, qb, rb.abs())
            {
                out.push(m);
            }
        }
        (PhysicsShape::Sphere { radius }, PhysicsShape::Box { half_extents }) => {
            if let Some(m) = collide_sphere_box(
                id_a,
                pos_a,
                qa,
                radius.abs(),
                id_b,
                pos_b,
                qb,
                half_extents.abs(),
            ) {
                out.push(m);
            }
        }
        (PhysicsShape::Box { half_extents }, PhysicsShape::Sphere { radius }) => {
            if let Some(mut m) = collide_sphere_box(
                id_b,
                pos_b,
                qb,
                radius.abs(),
                id_a,
                pos_a,
                qa,
                half_extents.abs(),
            ) {
                flip_manifold_in_place(&mut m);
                out.push(m);
            }
        }
        (
            PhysicsShape::Sphere { radius: ra },
            PhysicsShape::Capsule {
                radius: rb,
                half_height: hhb,
            },
        ) => {
            if let Some(m) = collide_capsule_capsule(
                id_a,
                pos_a,
                qa,
                Vec3::Y,
                ra.abs(),
                0.0,
                id_b,
                pos_b,
                qb,
                qb * Vec3::Y,
                rb.abs(),
                hhb.abs(),
            ) {
                out.push(m);
            }
        }
        (
            PhysicsShape::Capsule {
                radius: ra,
                half_height: hha,
            },
            PhysicsShape::Sphere { radius: rb },
        ) => {
            if let Some(m) = collide_capsule_capsule(
                id_a,
                pos_a,
                qa,
                qa * Vec3::Y,
                ra.abs(),
                hha.abs(),
                id_b,
                pos_b,
                qb,
                Vec3::Y,
                rb.abs(),
                0.0,
            ) {
                out.push(m);
            }
        }
        (
            PhysicsShape::Capsule {
                radius: ra,
                half_height: hha,
            },
            PhysicsShape::Capsule {
                radius: rb,
                half_height: hhb,
            },
        ) => {
            if let Some(m) = collide_capsule_capsule(
                id_a,
                pos_a,
                qa,
                qa * Vec3::Y,
                ra.abs(),
                hha.abs(),
                id_b,
                pos_b,
                qb,
                qb * Vec3::Y,
                rb.abs(),
                hhb.abs(),
            ) {
                out.push(m);
            }
        }
        (
            PhysicsShape::Capsule {
                radius,
                half_height,
            },
            PhysicsShape::Box { half_extents },
        ) => {
            if let Some(m) = collide_capsule_box(
                id_a,
                pos_a,
                qa,
                qa * Vec3::Y,
                radius.abs(),
                half_height.abs(),
                id_b,
                pos_b,
                qb,
                half_extents.abs(),
            ) {
                out.push(m);
            }
        }
        (
            PhysicsShape::Box { half_extents },
            PhysicsShape::Capsule {
                radius,
                half_height,
            },
        ) => {
            if let Some(mut m) = collide_capsule_box(
                id_b,
                pos_b,
                qb,
                qb * Vec3::Y,
                radius.abs(),
                half_height.abs(),
                id_a,
                pos_a,
                qa,
                half_extents.abs(),
            ) {
                flip_manifold_in_place(&mut m);
                out.push(m);
            }
        }
        (PhysicsShape::Box { half_extents: hea }, PhysicsShape::Box { half_extents: heb }) => {
            if let Some(m) = collide_box_box(id_a, pos_a, qa, hea.abs(), id_b, pos_b, qb, heb.abs())
            {
                out.push(m);
            }
        }
        (convex, PhysicsShape::TriMesh { mesh, scale })
            if !matches!(convex, PhysicsShape::TriMesh { .. }) =>
        {
            let owned_bvh;
            let bvh = match bvh_b {
                Some(cached) => cached,
                None => {
                    owned_bvh = TriMeshBvh::from_mesh(mesh);
                    &owned_bvh
                }
            };
            collide_convex_trimesh(
                ConvexPose {
                    id: id_a,
                    shape: convex,
                    pos: pos_a,
                    rot: qa,
                    world_aabb: a.world_aabb,
                },
                TriMeshPose {
                    id: id_b,
                    bvh,
                    scale: *scale,
                    pos: pos_b,
                    rot: qb,
                },
                false,
                out,
                tri_scratch,
            );
        }
        (PhysicsShape::TriMesh { mesh, scale }, convex)
            if !matches!(convex, PhysicsShape::TriMesh { .. }) =>
        {
            let owned_bvh;
            let bvh = match bvh_a {
                Some(cached) => cached,
                None => {
                    owned_bvh = TriMeshBvh::from_mesh(mesh);
                    &owned_bvh
                }
            };
            collide_convex_trimesh(
                ConvexPose {
                    id: id_b,
                    shape: convex,
                    pos: pos_b,
                    rot: qb,
                    world_aabb: b.world_aabb,
                },
                TriMeshPose {
                    id: id_a,
                    bvh,
                    scale: *scale,
                    pos: pos_a,
                    rot: qa,
                },
                true,
                out,
                tri_scratch,
            );
        }
        (PhysicsShape::TriMesh { .. }, PhysicsShape::TriMesh { .. }) => {}
        _ => {}
    }
}

/// Convenience helper testing two [`RigidBody`] values directly.
pub fn collide_bodies(
    id_a: RigidBodyId,
    body_a: &RigidBody,
    id_b: RigidBodyId,
    body_b: &RigidBody,
) -> Vec<ContactManifold> {
    collide_shapes(
        id_a,
        &body_a.shape,
        body_a.position,
        body_a.rotation,
        id_b,
        &body_b.shape,
        body_b.position,
        body_b.rotation,
    )
}

#[inline]
fn make_contact_point(
    pos_a: Vec3,
    rot_a: Quat,
    pos_b: Vec3,
    rot_b: Quat,
    world_a: Vec3,
    world_b: Vec3,
    penetration: f32,
) -> ContactPoint {
    ContactPoint {
        world_a,
        world_b,
        local_a: rot_a.conjugate() * (world_a - pos_a),
        local_b: rot_b.conjugate() * (world_b - pos_b),
        penetration: penetration.max(0.0),
    }
}

#[inline]
fn flip_manifold_in_place(m: &mut ContactManifold) {
    std::mem::swap(&mut m.body_a, &mut m.body_b);
    m.normal = -m.normal;
    for pt in &mut m.points {
        std::mem::swap(&mut pt.world_a, &mut pt.world_b);
        std::mem::swap(&mut pt.local_a, &mut pt.local_b);
    }
}

// ---------------------------------------------------------------------------
// Sphere - Sphere
// ---------------------------------------------------------------------------

fn collide_sphere_sphere(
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

fn collide_sphere_box(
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
fn collide_capsule_capsule(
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

#[inline]
pub(crate) fn any_perpendicular_unit(v: Vec3) -> Vec3 {
    if v.x.abs() < 0.57735 {
        Vec3::new(0.0, -v.z, v.y).normalize_or(Vec3::Y)
    } else {
        Vec3::new(-v.y, v.x, 0.0).normalize_or(Vec3::Z)
    }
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

#[expect(
    clippy::too_many_arguments,
    reason = "internal pair test takes unpacked poses, precomputed capsule axis, and dimensions"
)]
fn collide_capsule_box(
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
        // Segment touches or penetrates `[-he, +he]`: run 6-axis SAT between segment `[lp0, lp1]` and `[-he, +he]`.
        let seg_dir = lp1 - lp0;
        let box_axes = [Vec3::X, Vec3::Y, Vec3::Z];
        let mut best_overlap = f32::INFINITY;
        let mut best_n = Vec3::NEG_Y;

        for (i, &ax) in box_axes.iter().enumerate() {
            let s_min = lp0[i].min(lp1[i]);
            let s_max = lp0[i].max(lp1[i]);
            // Push Capsule A in `+ax` (`normal` A->B = `-ax`): overlap = `he[i] - s_min`.
            let ov_pos = he[i] - s_min;
            // Push Capsule A in `-ax` (`normal` A->B = `+ax`): overlap = `s_max + he[i]`.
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
            let s_min = p0.min(p1);
            let s_max = p0.max(p1);
            let ov_pos = r_box - s_min;
            let ov_neg = s_max + r_box;
            // Bias slightly toward box face normals unless edge cross-axis is meaningfully shallower.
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
            // Distance above face along `-local_n`: if `<= radius`, valid support point.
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

// ---------------------------------------------------------------------------
// Box - Box (15-Axis Face-Biased SAT + Sutherland-Hodgman 4-Point Manifold)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
enum BoxAxisKind {
    FaceA(usize),
    FaceB(usize),
}

fn collide_box_box(
    id_a: RigidBodyId,
    pos_a: Vec3,
    rot_a: Quat,
    he_a: Vec3,
    id_b: RigidBodyId,
    pos_b: Vec3,
    rot_b: Quat,
    he_b: Vec3,
) -> Option<ContactManifold> {
    let ma = Mat3::from_quat(rot_a);
    let mb = Mat3::from_quat(rot_b);
    let axes_a = [ma.x_axis, ma.y_axis, ma.z_axis];
    let axes_b = [mb.x_axis, mb.y_axis, mb.z_axis];
    let he_a_arr = he_a.to_array();
    let he_b_arr = he_b.to_array();
    let t_world = pos_b - pos_a;

    let mut best_face_overlap = f32::INFINITY;
    let mut best_face_kind = BoxAxisKind::FaceA(0);
    let mut best_face_axis = axes_a[0];
    let mut abs_r = [Vec3::ZERO; 3];

    // 3 face axes of Box A (caches `|axes_a[i] · axes_b[j]|` for Box B).
    for (i, row) in abs_r.iter_mut().enumerate() {
        let axis = axes_a[i];
        *row = Vec3::new(
            axis.dot(axes_b[0]),
            axis.dot(axes_b[1]),
            axis.dot(axes_b[2]),
        )
        .abs();
        let overlap = he_a_arr[i] + he_b.dot(*row) - t_world.dot(axis).abs();
        if overlap < 0.0 {
            return None;
        }
        if overlap < best_face_overlap {
            best_face_overlap = overlap;
            best_face_kind = BoxAxisKind::FaceA(i);
            best_face_axis = axis;
        }
    }

    // 3 face axes of Box B (reuses cached `abs_r`).
    for (j, &axis) in axes_b.iter().enumerate() {
        let proj_a = he_a.dot(Vec3::new(abs_r[0][j], abs_r[1][j], abs_r[2][j]));
        let overlap = proj_a + he_b_arr[j] - t_world.dot(axis).abs();
        if overlap < 0.0 {
            return None;
        }
        // Deterministic tie-break: only beat FaceA when strictly shallower by epsilon.
        if overlap + 1e-5 < best_face_overlap {
            best_face_overlap = overlap;
            best_face_kind = BoxAxisKind::FaceB(j);
            best_face_axis = axis;
        }
    }

    // 9 edge-edge cross-product axes, reusing cached `abs_r` for unnormalized Gottschalk bounds
    // so separating or clearly non-winning edge axes skip `sqrt`, `div`, and 6 dot products.
    let face_win_limit = (best_face_overlap - 0.002) * (1.0 / 1.05);
    let mut best_edge_overlap = f32::INFINITY;
    let mut best_edge_pair: Option<(usize, usize, Vec3)> = None;

    for (i, &ax_a) in axes_a.iter().enumerate() {
        let i1 = (i + 1) % 3;
        let i2 = (i + 2) % 3;
        for (j, &ax_b) in axes_b.iter().enumerate() {
            let cross = ax_a.cross(ax_b);
            let len_sq = cross.length_squared();
            if len_sq < 1e-5 {
                // Parallel edges are already separated/measured by face axes.
                continue;
            }
            let j1 = (j + 1) % 3;
            let j2 = (j + 2) % 3;
            let proj_u = he_a_arr[i1] * abs_r[i2][j]
                + he_a_arr[i2] * abs_r[i1][j]
                + he_b_arr[j1] * abs_r[i][j2]
                + he_b_arr[j2] * abs_r[i][j1];
            let dist_u = t_world.dot(cross).abs();
            let slack = proj_u * 1e-4 + 1e-6;
            if dist_u > proj_u + slack {
                return None;
            }
            if dist_u + slack < proj_u {
                let thresh = best_edge_overlap.min(face_win_limit);
                if thresh <= 0.0 {
                    continue;
                }
                let ov_u = proj_u - dist_u;
                if ov_u * ov_u > (thresh * thresh) * len_sq * 1.002 {
                    continue;
                }
            }
            let axis = cross / len_sq.sqrt();
            let proj_a = he_a_arr[0] * axis.dot(axes_a[0]).abs()
                + he_a_arr[1] * axis.dot(axes_a[1]).abs()
                + he_a_arr[2] * axis.dot(axes_a[2]).abs();
            let proj_b = he_b_arr[0] * axis.dot(axes_b[0]).abs()
                + he_b_arr[1] * axis.dot(axes_b[1]).abs()
                + he_b_arr[2] * axis.dot(axes_b[2]).abs();
            let overlap = proj_a + proj_b - t_world.dot(axis).abs();
            if overlap < 0.0 {
                return None;
            }
            if overlap < best_edge_overlap {
                best_edge_overlap = overlap;
                best_edge_pair = Some((i, j, axis));
            }
        }
    }

    // Slight face-axis bias so stacked/resting boxes never jitter onto near-degenerate edge axes.
    if let Some((ei, ej, mut edge_axis)) = best_edge_pair
        && best_edge_overlap * 1.05 + 0.002 < best_face_overlap
    {
        if edge_axis.dot(t_world) < 0.0 {
            edge_axis = -edge_axis;
        }
        let (ea0, ea1) = support_box_edge(pos_a, &axes_a, &he_a_arr, ei, edge_axis);
        let (eb0, eb1) = support_box_edge(pos_b, &axes_b, &he_b_arr, ej, -edge_axis);
        let (_s, _t, world_a, world_b) = closest_points_segment_segment(ea0, ea1, eb0, eb1);
        return Some(ContactManifold {
            body_a: id_a,
            body_b: id_b,
            normal: edge_axis,
            points: ManifoldPoints::from_single(make_contact_point(
                pos_a,
                rot_a,
                pos_b,
                rot_b,
                world_a,
                world_b,
                best_edge_overlap,
            )),
        });
    }

    // Face contact: clip incident face against the 4 side planes of the reference face.
    let mut normal = best_face_axis;
    if normal.dot(t_world) < 0.0 {
        normal = -normal;
    }

    let frame_a = ObbFrame {
        pos: pos_a,
        rot: rot_a,
        axes: axes_a,
        he: he_a_arr,
    };
    let frame_b = ObbFrame {
        pos: pos_b,
        rot: rot_b,
        axes: axes_b,
        he: he_b_arr,
    };
    let points = match best_face_kind {
        BoxAxisKind::FaceA(ref_idx) => {
            build_face_clipped_contacts(frame_a, ref_idx, normal, frame_b, false)
        }
        BoxAxisKind::FaceB(ref_idx) => {
            build_face_clipped_contacts(frame_b, ref_idx, -normal, frame_a, true)
        }
    };

    if points.is_empty() {
        // Fallback deepest center-projected contact if numerical grazing left 0 clipped vertices.
        let mid = 0.5 * (pos_a + pos_b);
        let world_a = mid + normal * (0.5 * best_face_overlap);
        let world_b = mid - normal * (0.5 * best_face_overlap);
        return Some(ContactManifold {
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
                best_face_overlap,
            )),
        });
    }

    Some(ContactManifold {
        body_a: id_a,
        body_b: id_b,
        normal,
        points,
    })
}

fn support_box_edge(
    center: Vec3,
    axes: &[Vec3; 3],
    he: &[f32; 3],
    edge_axis_idx: usize,
    dir: Vec3,
) -> (Vec3, Vec3) {
    let mut base = center;
    for k in 0..3 {
        if k == edge_axis_idx {
            continue;
        }
        let sign = if axes[k].dot(dir) >= 0.0 { 1.0 } else { -1.0 };
        base += axes[k] * (he[k] * sign);
    }
    let delta = axes[edge_axis_idx] * he[edge_axis_idx];
    (base - delta, base + delta)
}

#[derive(Clone, Copy)]
struct ObbFrame {
    pos: Vec3,
    rot: Quat,
    axes: [Vec3; 3],
    he: [f32; 3],
}

fn build_face_clipped_contacts(
    reference: ObbFrame,
    ref_idx: usize,
    ref_outward_n: Vec3,
    incident: ObbFrame,
    ref_is_b: bool,
) -> ManifoldPoints {
    let ref_pos = reference.pos;
    let ref_rot = reference.rot;
    let ref_axes = &reference.axes;
    let ref_he = &reference.he;
    let inc_pos = incident.pos;
    let inc_rot = incident.rot;
    let inc_axes = &incident.axes;
    let inc_he = &incident.he;
    let ref_center = ref_pos + ref_outward_n * ref_he[ref_idx];
    let u_idx = (ref_idx + 1) % 3;
    let v_idx = (ref_idx + 2) % 3;
    let ref_u = ref_axes[u_idx];
    let ref_v = ref_axes[v_idx];
    let hu = ref_he[u_idx];
    let hv = ref_he[v_idx];

    // Pick incident face most anti-parallel to `ref_outward_n`.
    let mut inc_idx = 0_usize;
    let mut best_abs_dot = -1.0_f32;
    for (k, &ax) in inc_axes.iter().enumerate() {
        let ad = ax.dot(ref_outward_n).abs();
        if ad > best_abs_dot {
            best_abs_dot = ad;
            inc_idx = k;
        }
    }
    let inc_sign = if inc_axes[inc_idx].dot(ref_outward_n) > 0.0 {
        -1.0
    } else {
        1.0
    };
    let inc_n = inc_axes[inc_idx] * inc_sign;
    let inc_center = inc_pos + inc_n * inc_he[inc_idx];
    let iu_idx = (inc_idx + 1) % 3;
    let iv_idx = (inc_idx + 2) % 3;
    let iu = inc_axes[iu_idx] * inc_he[iu_idx];
    let iv = inc_axes[iv_idx] * inc_he[iv_idx];

    let mut poly_a = [Vec3::ZERO; 16];
    let mut poly_b = [Vec3::ZERO; 16];
    poly_a[0] = inc_center + iu + iv;
    poly_a[1] = inc_center - iu + iv;
    poly_a[2] = inc_center - iu - iv;
    poly_a[3] = inc_center + iu - iv;

    // Ping-pong Sutherland-Hodgman clip against the 4 side planes of the reference face.
    let len1 = clip_polygon_into(&poly_a, 4, &mut poly_b, ref_center, ref_u, hu);
    if len1 == 0 {
        return ManifoldPoints::new();
    }
    let len2 = clip_polygon_into(&poly_b, len1, &mut poly_a, ref_center, -ref_u, hu);
    if len2 == 0 {
        return ManifoldPoints::new();
    }
    let len3 = clip_polygon_into(&poly_a, len2, &mut poly_b, ref_center, ref_v, hv);
    if len3 == 0 {
        return ManifoldPoints::new();
    }
    let poly_len = clip_polygon_into(&poly_b, len3, &mut poly_a, ref_center, -ref_v, hv);
    if poly_len == 0 {
        return ManifoldPoints::new();
    }

    let mut raw_candidates = [WorldContactCandidate::default(); 16];
    let mut raw_len = 0_usize;
    for &p_inc in &poly_a[..poly_len] {
        // Depth of incident vertex below the reference face plane along `-ref_outward_n`.
        let pen = (ref_center - p_inc).dot(ref_outward_n);
        if pen >= -1e-4 {
            let clamped_pen = pen.max(0.0);
            let p_ref = p_inc + ref_outward_n * clamped_pen;
            let (world_a, world_b) = if !ref_is_b {
                (p_ref, p_inc)
            } else {
                (p_inc, p_ref)
            };
            if raw_len < raw_candidates.len()
                && raw_candidates[..raw_len]
                    .iter()
                    .all(|c| c.world_a.distance_squared(world_a) > 1e-6)
            {
                raw_candidates[raw_len] = WorldContactCandidate {
                    world_a,
                    world_b,
                    penetration: clamped_pen,
                };
                raw_len += 1;
            }
        }
    }

    if raw_len == 0 {
        return ManifoldPoints::new();
    }
    let (pos_a, rot_a, pos_b, rot_b) = if !ref_is_b {
        (ref_pos, ref_rot, inc_pos, inc_rot)
    } else {
        (inc_pos, inc_rot, ref_pos, ref_rot)
    };
    reduce_candidates_to_manifold(
        &mut raw_candidates[..raw_len],
        ref_outward_n,
        pos_a,
        rot_a,
        pos_b,
        rot_b,
    )
}

/// Clips `src[..len]` into `dst` against half-space `(p - origin) · plane_n <= limit` without
/// intermediate buffer copies.
#[inline]
pub(crate) fn clip_polygon_into(
    src: &[Vec3; 16],
    len: usize,
    dst: &mut [Vec3; 16],
    origin: Vec3,
    plane_n: Vec3,
    limit: f32,
) -> usize {
    if len == 0 {
        return 0;
    }
    let mut out_len = 0_usize;

    let mut prev = src[len - 1];
    let mut prev_d = (prev - origin).dot(plane_n) - limit;

    for &curr in &src[..len] {
        let curr_d = (curr - origin).dot(plane_n) - limit;
        let prev_in = prev_d <= 1e-6;
        let curr_in = curr_d <= 1e-6;

        if prev_in != curr_in {
            let denom = prev_d - curr_d;
            let t = if denom.abs() > 1e-12 {
                (prev_d / denom).clamp(0.0, 1.0)
            } else {
                0.5
            };
            if out_len < dst.len() {
                dst[out_len] = prev + (curr - prev) * t;
                out_len += 1;
            }
        }
        if curr_in && out_len < dst.len() {
            dst[out_len] = curr;
            out_len += 1;
        }
        prev = curr;
        prev_d = curr_d;
    }

    out_len
}

/// Deterministic 4-point support reduction over world-space contact candidates, computing
/// body-local anchors only for the `<= 4` surviving contact points.
pub(crate) fn reduce_candidates_to_manifold(
    pts: &mut [WorldContactCandidate],
    normal: Vec3,
    pos_a: Vec3,
    rot_a: Quat,
    pos_b: Vec3,
    rot_b: Quat,
) -> ManifoldPoints {
    let inv_qa = rot_a.conjugate();
    let inv_qb = rot_b.conjugate();
    let to_pt = |c: WorldContactCandidate| ContactPoint {
        world_a: c.world_a,
        world_b: c.world_b,
        local_a: inv_qa * (c.world_a - pos_a),
        local_b: inv_qb * (c.world_b - pos_b),
        penetration: c.penetration.max(0.0),
    };

    let mut len = pts.len();
    if len <= MAX_MANIFOLD_POINTS {
        let mut out = ManifoldPoints::new();
        for &c in &pts[..len] {
            out.push(to_pt(c));
        }
        return out;
    }

    // 1. Deepest penetration point.
    let mut idx0 = 0_usize;
    for i in 1..len {
        if pts[i].penetration > pts[idx0].penetration {
            idx0 = i;
        }
    }
    let p0 = pts[idx0];
    pts[idx0] = pts[len - 1];
    len -= 1;

    // 2. Point farthest from `p0`.
    let mut idx1 = 0_usize;
    let mut best_d2 = -1.0_f32;
    for (i, p) in pts[..len].iter().enumerate() {
        let d2 = (p.world_a - p0.world_a).length_squared();
        if d2 > best_d2 {
            best_d2 = d2;
            idx1 = i;
        }
    }
    let p1 = pts[idx1];
    pts[idx1] = pts[len - 1];
    len -= 1;

    // 3. Point maximizing triangle area with `(p0, p1)`.
    let e01 = p1.world_a - p0.world_a;
    let mut idx2 = 0_usize;
    let mut best_area = -1.0_f32;
    for (i, p) in pts[..len].iter().enumerate() {
        let area = e01.cross(p.world_a - p0.world_a).dot(normal).abs();
        if area > best_area {
            best_area = area;
            idx2 = i;
        }
    }
    let p2 = pts[idx2];
    pts[idx2] = pts[len - 1];
    len -= 1;

    // 4. Point maximizing exterior quad area across edges of triangle `(p0, p1, p2)`.
    let tri = [p0.world_a, p1.world_a, p2.world_a];
    let orient = (tri[1] - tri[0]).cross(tri[2] - tri[0]).dot(normal);
    let sign = if orient >= 0.0 { 1.0 } else { -1.0 };

    let mut idx3 = 0_usize;
    let mut best_ext = f32::NEG_INFINITY;
    for (i, p) in pts[..len].iter().enumerate() {
        let mut max_edge_area = f32::NEG_INFINITY;
        for e in 0..3 {
            let a = tri[e];
            let b = tri[(e + 1) % 3];
            let signed = -(b - a).cross(p.world_a - a).dot(normal) * sign;
            if signed > max_edge_area {
                max_edge_area = signed;
            }
        }
        if max_edge_area > best_ext {
            best_ext = max_edge_area;
            idx3 = i;
        }
    }
    let p3 = pts[idx3];

    ManifoldPoints::from_quad([to_pt(p0), to_pt(p1), to_pt(p2), to_pt(p3)])
}
