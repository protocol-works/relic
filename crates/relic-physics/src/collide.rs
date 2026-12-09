//! Deterministic sweep-and-prune broadphase and exact narrowphase contact manifold generation
//! ([`ContactPoint`], [`ContactManifold`], [`collide_shapes`]) across spheres, oriented boxes,
//! capsules, and `O(log N)` BVH-accelerated concave triangle meshes.

use glam::{Mat3, Mat4, Quat, Vec3};
use relic_core::{Aabb, transform_aabb};

use crate::body::{BodyType, PhysicsShape, RigidBody, RigidBodyId, normalize_quat_safe};
use crate::bvh::TriMeshBvh;

/// Speculative broadphase AABB padding so resting contacts remain tracked cleanly across substeps.
pub(crate) const BROADPHASE_AABB_MARGIN: f32 = 1e-3;

/// Maximum number of contact points stored in a single [`ContactManifold`].
pub const MAX_MANIFOLD_POINTS: usize = 4;

/// A single world- and local-space contact point on a [`ContactManifold`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContactPoint {
    /// Contact point on `body_a`'s surface in world space.
    pub world_a: Vec3,
    /// Contact point on `body_b`'s surface in world space.
    pub world_b: Vec3,
    /// Contact point in `body_a`'s local space.
    pub local_a: Vec3,
    /// Contact point in `body_b`'s local space.
    pub local_b: Vec3,
    /// Penetration depth (`>= 0.0`) measured along `ContactManifold::normal` (`A -> B`).
    pub penetration: f32,
}

/// Contact manifold between an ordered rigid-body pair `(body_a, body_b)`.
///
/// `normal` always points in world space from `body_a` toward `body_b` (`A -> B`), so applying a
/// positive normal separation impulse pushes `body_b` along `+normal` and `body_a` along `-normal`.
#[derive(Clone, Debug, PartialEq)]
pub struct ContactManifold {
    /// First body in the contacting pair.
    pub body_a: RigidBodyId,
    /// Second body in the contacting pair.
    pub body_b: RigidBodyId,
    /// Unit contact normal pointing from `body_a` toward `body_b` (`A -> B`).
    pub normal: Vec3,
    /// Up to [`MAX_MANIFOLD_POINTS`] reduced contact points sharing `normal`.
    pub points: Vec<ContactPoint>,
}

/// Lightweight broadphase proxy for deterministic `+X` sweep-and-prune.
#[derive(Clone, Copy, Debug)]
pub(crate) struct BroadphaseProxy {
    pub(crate) id: RigidBodyId,
    pub(crate) body_type: BodyType,
    pub(crate) sleeping: bool,
    pub(crate) aabb: Aabb,
}

/// Deterministic `+X` sweep-and-prune broadphase returning canonical `(min_id, max_id)` candidate
/// pairs sorted in lexicographical [`RigidBodyId`] order.
///
/// Skips non-dynamic pairs (`Static–Static`, `Static–Kinematic`, `Kinematic–Kinematic`) as well as
/// `Sleeping–Sleeping` and `Sleeping–Static` pairs.
pub(crate) fn sweep_and_prune(
    proxies: &mut [BroadphaseProxy],
    out_pairs: &mut Vec<(RigidBodyId, RigidBodyId)>,
) {
    out_pairs.clear();
    if proxies.len() < 2 {
        return;
    }

    proxies.sort_by(|a, b| {
        a.aabb
            .min
            .x
            .total_cmp(&b.aabb.min.x)
            .then_with(|| a.id.cmp(&b.id))
    });

    for i in 0..proxies.len() {
        let a = proxies[i];
        let max_x = a.aabb.max.x;
        for b in &proxies[(i + 1)..] {
            if b.aabb.min.x > max_x {
                break;
            }
            if a.aabb.min.y > b.aabb.max.y
                || a.aabb.max.y < b.aabb.min.y
                || a.aabb.min.z > b.aabb.max.z
                || a.aabb.max.z < b.aabb.min.z
            {
                continue;
            }
            if !should_collide_pair(a.body_type, a.sleeping, b.body_type, b.sleeping) {
                continue;
            }
            let pair = if a.id < b.id {
                (a.id, b.id)
            } else {
                (b.id, a.id)
            };
            out_pairs.push(pair);
        }
    }

    out_pairs.sort_unstable();
}

#[inline]
pub(crate) fn should_collide_pair(
    type_a: BodyType,
    sleep_a: bool,
    type_b: BodyType,
    sleep_b: bool,
) -> bool {
    // At least one body must be Dynamic for contact forces to have an effect.
    if type_a != BodyType::Dynamic && type_b != BodyType::Dynamic {
        return false;
    }
    if sleep_a && sleep_b {
        return false;
    }
    if (sleep_a && type_b == BodyType::Static) || (sleep_b && type_a == BodyType::Static) {
        return false;
    }
    true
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
    let mut tri_scratch = Vec::new();
    collide_shapes_into_with_scratch(a, b, out, &mut tri_scratch);
}

/// Computes narrowphase contact manifold(s) reusing `tri_scratch` to avoid per-pair heap allocations.
pub(crate) fn collide_shapes_into_with_scratch(
    a: ShapeQueryRef<'_>,
    b: ShapeQueryRef<'_>,
    out: &mut Vec<ContactManifold>,
    tri_scratch: &mut Vec<RawTriContact>,
) {
    let id_a = a.id;
    let shape_a = a.shape;
    let pos_a = a.pos;
    let bvh_a = a.bvh;
    let id_b = b.id;
    let shape_b = b.shape;
    let pos_b = b.pos;
    let bvh_b = b.bvh;
    let qa = normalize_quat_safe(a.rot);
    let qb = normalize_quat_safe(b.rot);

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
            if let Some(m) = collide_sphere_box(
                id_b,
                pos_b,
                qb,
                radius.abs(),
                id_a,
                pos_a,
                qa,
                half_extents.abs(),
            ) {
                out.push(flip_manifold(m));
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
                ra.abs(),
                0.0,
                id_b,
                pos_b,
                qb,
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
                ra.abs(),
                hha.abs(),
                id_b,
                pos_b,
                qb,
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
                ra.abs(),
                hha.abs(),
                id_b,
                pos_b,
                qb,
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
            if let Some(m) = collide_capsule_box(
                id_b,
                pos_b,
                qb,
                radius.abs(),
                half_height.abs(),
                id_a,
                pos_a,
                qa,
                half_extents.abs(),
            ) {
                out.push(flip_manifold(m));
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

fn flip_manifold(mut m: ContactManifold) -> ContactManifold {
    std::mem::swap(&mut m.body_a, &mut m.body_b);
    m.normal = -m.normal;
    for pt in &mut m.points {
        std::mem::swap(&mut pt.world_a, &mut pt.world_b);
        std::mem::swap(&mut pt.local_a, &mut pt.local_b);
    }
    m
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
        points: vec![make_contact_point(
            pos_a,
            rot_a,
            pos_b,
            rot_b,
            world_a,
            world_b,
            penetration,
        )],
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
        points: vec![make_contact_point(
            pos_s,
            rot_s,
            pos_b,
            rot_b,
            world_a,
            world_b,
            penetration,
        )],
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
    reason = "internal pair test takes unpacked poses and capsule dimensions directly"
)]
fn collide_capsule_capsule(
    id_a: RigidBodyId,
    pos_a: Vec3,
    rot_a: Quat,
    ra: f32,
    hha: f32,
    id_b: RigidBodyId,
    pos_b: Vec3,
    rot_b: Quat,
    rb: f32,
    hhb: f32,
) -> Option<ContactManifold> {
    let axis_a = rot_a * Vec3::Y;
    let axis_b = rot_b * Vec3::Y;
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
                let mut pts = Vec::with_capacity(2);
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
        points: vec![make_contact_point(
            pos_a,
            rot_a,
            pos_b,
            rot_b,
            c1 + normal * ra,
            c2 - normal * rb,
            penetration,
        )],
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

fn collide_capsule_box(
    id_a: RigidBodyId,
    pos_c: Vec3,
    rot_c: Quat,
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
    let cap_axis_world = rot_c * Vec3::Y;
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
    let mut points = Vec::with_capacity(2);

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

    // 3 face axes of Box A.
    for i in 0..3 {
        let axis = axes_a[i];
        let proj_a = he_a_arr[i];
        let proj_b = he_b_arr[0] * axis.dot(axes_b[0]).abs()
            + he_b_arr[1] * axis.dot(axes_b[1]).abs()
            + he_b_arr[2] * axis.dot(axes_b[2]).abs();
        let overlap = proj_a + proj_b - t_world.dot(axis).abs();
        if overlap < 0.0 {
            return None;
        }
        if overlap < best_face_overlap {
            best_face_overlap = overlap;
            best_face_kind = BoxAxisKind::FaceA(i);
            best_face_axis = axis;
        }
    }

    // 3 face axes of Box B.
    for j in 0..3 {
        let axis = axes_b[j];
        let proj_a = he_a_arr[0] * axis.dot(axes_a[0]).abs()
            + he_a_arr[1] * axis.dot(axes_a[1]).abs()
            + he_a_arr[2] * axis.dot(axes_a[2]).abs();
        let proj_b = he_b_arr[j];
        let overlap = proj_a + proj_b - t_world.dot(axis).abs();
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

    // 9 edge-edge cross-product axes.
    let mut best_edge_overlap = f32::INFINITY;
    let mut best_edge_pair: Option<(usize, usize, Vec3)> = None;

    for (i, &ax_a) in axes_a.iter().enumerate() {
        for (j, &ax_b) in axes_b.iter().enumerate() {
            let cross = ax_a.cross(ax_b);
            let len_sq = cross.length_squared();
            if len_sq < 1e-5 {
                // Parallel edges are already separated/measured by face axes.
                continue;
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
            points: vec![make_contact_point(
                pos_a,
                rot_a,
                pos_b,
                rot_b,
                world_a,
                world_b,
                best_edge_overlap,
            )],
        });
    }

    // Face contact: clip incident face against the 4 side planes of the reference face.
    let mut normal = best_face_axis;
    if normal.dot(t_world) < 0.0 {
        normal = -normal;
    }

    let points = match best_face_kind {
        BoxAxisKind::FaceA(ref_idx) => build_face_clipped_contacts(
            ObbFrame {
                pos: pos_a,
                rot: rot_a,
                axes: axes_a,
                he: he_a_arr,
            },
            ref_idx,
            normal,
            ObbFrame {
                pos: pos_b,
                rot: rot_b,
                axes: axes_b,
                he: he_b_arr,
            },
            false,
        ),
        BoxAxisKind::FaceB(ref_idx) => build_face_clipped_contacts(
            ObbFrame {
                pos: pos_b,
                rot: rot_b,
                axes: axes_b,
                he: he_b_arr,
            },
            ref_idx,
            -normal,
            ObbFrame {
                pos: pos_a,
                rot: rot_a,
                axes: axes_a,
                he: he_a_arr,
            },
            true,
        ),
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
            points: vec![make_contact_point(
                pos_a,
                rot_a,
                pos_b,
                rot_b,
                world_a,
                world_b,
                best_face_overlap,
            )],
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
) -> Vec<ContactPoint> {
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

    let mut poly = [Vec3::ZERO; 16];
    poly[0] = inc_center + iu + iv;
    poly[1] = inc_center - iu + iv;
    poly[2] = inc_center - iu - iv;
    poly[3] = inc_center + iu - iv;
    let mut poly_len = 4_usize;

    // Sutherland-Hodgman clip against the 4 side planes of the reference face.
    for (plane_n, limit) in [(ref_u, hu), (-ref_u, hu), (ref_v, hv), (-ref_v, hv)] {
        poly_len = clip_polygon_against_plane(&mut poly, poly_len, ref_center, plane_n, limit);
        if poly_len == 0 {
            return Vec::new();
        }
    }

    let zero_pt = ContactPoint {
        world_a: Vec3::ZERO,
        world_b: Vec3::ZERO,
        local_a: Vec3::ZERO,
        local_b: Vec3::ZERO,
        penetration: 0.0,
    };
    let mut raw_contacts = [zero_pt; 16];
    let mut raw_len = 0_usize;
    for &p_inc in &poly[..poly_len] {
        // Depth of incident vertex below the reference face plane along `-ref_outward_n`.
        let pen = (ref_center - p_inc).dot(ref_outward_n);
        if pen >= -1e-4 {
            let clamped_pen = pen.max(0.0);
            let p_ref = p_inc + ref_outward_n * clamped_pen;
            let pt = if !ref_is_b {
                // Ref = A, Inc = B: `world_a = p_ref`, `world_b = p_inc`.
                make_contact_point(
                    ref_pos,
                    ref_rot,
                    inc_pos,
                    inc_rot,
                    p_ref,
                    p_inc,
                    clamped_pen,
                )
            } else {
                // Ref = B, Inc = A: `world_a = p_inc`, `world_b = p_ref`.
                make_contact_point(
                    inc_pos,
                    inc_rot,
                    ref_pos,
                    ref_rot,
                    p_inc,
                    p_ref,
                    clamped_pen,
                )
            };
            if raw_len < raw_contacts.len()
                && raw_contacts[..raw_len]
                    .iter()
                    .all(|c: &ContactPoint| c.world_a.distance_squared(pt.world_a) > 1e-6)
            {
                raw_contacts[raw_len] = pt;
                raw_len += 1;
            }
        }
    }

    if raw_len == 0 {
        return Vec::new();
    }
    reduce_manifold_slice(&mut raw_contacts[..raw_len], ref_outward_n)
}

/// Clips `poly[..len]` in place against half-space `(p - origin) · plane_n <= limit`.
fn clip_polygon_against_plane(
    poly: &mut [Vec3; 16],
    len: usize,
    origin: Vec3,
    plane_n: Vec3,
    limit: f32,
) -> usize {
    if len == 0 {
        return 0;
    }
    let mut out = [Vec3::ZERO; 16];
    let mut out_len = 0_usize;

    let mut prev = poly[len - 1];
    let mut prev_d = (prev - origin).dot(plane_n) - limit;

    for &curr in &poly[..len] {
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
            if out_len < out.len() {
                out[out_len] = prev + (curr - prev) * t;
                out_len += 1;
            }
        }
        if curr_in && out_len < out.len() {
            out[out_len] = curr;
            out_len += 1;
        }
        prev = curr;
        prev_d = curr_d;
    }

    poly[..out_len].copy_from_slice(&out[..out_len]);
    out_len
}

/// Deterministic 4-point support reduction over a mutable stack/heap slice.
fn reduce_manifold_slice(pts: &mut [ContactPoint], normal: Vec3) -> Vec<ContactPoint> {
    let mut len = pts.len();
    if len <= MAX_MANIFOLD_POINTS {
        return pts.to_vec();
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

    vec![p0, p1, p2, p3]
}

/// Deterministic 4-point support reduction preserving the deepest point and maximizing quad area.
pub(crate) fn reduce_manifold_points(
    mut pts: Vec<ContactPoint>,
    normal: Vec3,
) -> Vec<ContactPoint> {
    if pts.len() <= MAX_MANIFOLD_POINTS {
        return pts;
    }
    reduce_manifold_slice(&mut pts, normal)
}

// ---------------------------------------------------------------------------
// Exact Closest Point on 3D Triangle & {Sphere, Capsule, Box} - TriMesh
// ---------------------------------------------------------------------------

/// Exact closest point on triangle `(a, b, c)` to query point `p` (Voronoi region method).
pub fn closest_point_on_triangle(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Vec3 {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }

    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let denom = d1 - d3;
        let v = if denom.abs() > 1e-12 { d1 / denom } else { 0.0 };
        return a + ab * v;
    }

    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let denom = d2 - d6;
        let w = if denom.abs() > 1e-12 { d2 / denom } else { 0.0 };
        return a + ac * w;
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let denom = (d4 - d3) + (d5 - d6);
        let w = if denom.abs() > 1e-12 {
            (d4 - d3) / denom
        } else {
            0.0
        };
        return b + (c - b) * w;
    }

    let sum = va + vb + vc;
    if sum.abs() <= 1e-12 {
        return (a + b + c) * (1.0 / 3.0);
    }
    let inv = 1.0 / sum;
    let v = vb * inv;
    let w = vc * inv;
    a + ab * v + ac * w
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct RawTriContact {
    /// Normal pointing Convex -> TriMesh.
    normal: Vec3,
    world_convex: Vec3,
    world_tri: Vec3,
    penetration: f32,
}

#[derive(Clone, Copy)]
struct ConvexPose<'a> {
    id: RigidBodyId,
    shape: &'a PhysicsShape,
    pos: Vec3,
    rot: Quat,
    world_aabb: Option<Aabb>,
}

#[derive(Clone, Copy)]
struct TriMeshPose<'a> {
    id: RigidBodyId,
    bvh: &'a TriMeshBvh,
    scale: Vec3,
    pos: Vec3,
    rot: Quat,
}

fn collide_convex_trimesh(
    convex: ConvexPose<'_>,
    trimesh: TriMeshPose<'_>,
    mesh_is_a: bool,
    out: &mut Vec<ContactManifold>,
    raw_contacts: &mut Vec<RawTriContact>,
) {
    let convex_id = convex.id;
    let convex_shape = convex.shape;
    let convex_pos = convex.pos;
    let convex_rot = convex.rot;
    let mesh_id = trimesh.id;
    let bvh = trimesh.bvh;
    let mesh_scale = trimesh.scale;
    let mesh_pos = trimesh.pos;
    let mesh_rot = trimesh.rot;
    if bvh.is_empty() {
        return;
    }
    let safe_scale = Vec3::new(
        if mesh_scale.x.abs() > 1e-6 {
            mesh_scale.x
        } else {
            1e-6_f32.copysign(mesh_scale.x)
        },
        if mesh_scale.y.abs() > 1e-6 {
            mesh_scale.y
        } else {
            1e-6_f32.copysign(mesh_scale.y)
        },
        if mesh_scale.z.abs() > 1e-6 {
            mesh_scale.z
        } else {
            1e-6_f32.copysign(mesh_scale.z)
        },
    );
    let convex_world_aabb = convex
        .world_aabb
        .unwrap_or_else(|| convex_shape.world_aabb(convex_pos, convex_rot));
    let identity_rot_unit_scale = mesh_rot == Quat::IDENTITY && safe_scale == Vec3::ONE;
    let query_local_aabb = if identity_rot_unit_scale {
        Aabb {
            min: convex_world_aabb.min - mesh_pos,
            max: convex_world_aabb.max - mesh_pos,
        }
    } else {
        let mesh_world = Mat4::from_scale_rotation_translation(safe_scale, mesh_rot, mesh_pos);
        transform_aabb(convex_world_aabb, mesh_world.inverse())
    };
    let flip_winding = safe_scale.x * safe_scale.y * safe_scale.z < 0.0;

    raw_contacts.clear();

    bvh.query_aabb(&query_local_aabb, |tri| {
        let (wa, wb, wc) = if identity_rot_unit_scale {
            (mesh_pos + tri.a, mesh_pos + tri.b, mesh_pos + tri.c)
        } else {
            let wa = mesh_pos + mesh_rot * (tri.a * safe_scale);
            let (wb, wc) = if flip_winding {
                (
                    mesh_pos + mesh_rot * (tri.c * safe_scale),
                    mesh_pos + mesh_rot * (tri.b * safe_scale),
                )
            } else {
                (
                    mesh_pos + mesh_rot * (tri.b * safe_scale),
                    mesh_pos + mesh_rot * (tri.c * safe_scale),
                )
            };
            (wa, wb, wc)
        };

        match convex_shape {
            PhysicsShape::Sphere { radius } => {
                collide_sphere_triangle(convex_pos, radius.abs(), wa, wb, wc, raw_contacts);
            }
            PhysicsShape::Capsule {
                radius,
                half_height,
            } => {
                collide_capsule_triangle(
                    convex_pos,
                    convex_rot,
                    radius.abs(),
                    half_height.abs(),
                    wa,
                    wb,
                    wc,
                    raw_contacts,
                );
            }
            PhysicsShape::Box { half_extents } => {
                collide_box_triangle(
                    convex_pos,
                    convex_rot,
                    half_extents.abs(),
                    wa,
                    wb,
                    wc,
                    raw_contacts,
                );
            }
            PhysicsShape::TriMesh { .. } => {}
        }
    });

    if raw_contacts.is_empty() {
        return;
    }

    // Cluster contacts by similar normal (`dot > 0.94`) so flat/gently curved triangle seams merge
    // without double-impulse bumps while concave bowl walls emit independent constraining normals!
    const MAX_NORMAL_CLUSTERS: usize = 6;
    let mut clusters: [Option<(Vec3, Vec<ContactPoint>)>; MAX_NORMAL_CLUSTERS] =
        [None, None, None, None, None, None];
    let mut cluster_count = 0_usize;

    // Process deeper contacts first so cluster representative normals anchor to primary hits.
    raw_contacts.sort_by(|a, b| b.penetration.total_cmp(&a.penetration));

    for &rc in raw_contacts.iter() {
        let pt = make_contact_point(
            convex_pos,
            convex_rot,
            mesh_pos,
            mesh_rot,
            rc.world_convex,
            rc.world_tri,
            rc.penetration,
        );

        let mut matched_cluster = None;
        for (ci, slot) in clusters[..cluster_count].iter().enumerate() {
            if let Some((cn, _)) = slot
                && cn.dot(rc.normal) > 0.94
            {
                matched_cluster = Some(ci);
                break;
            }
        }

        if let Some(ci) = matched_cluster {
            if let Some((_, pts)) = &mut clusters[ci] {
                if let Some(existing) = pts
                    .iter_mut()
                    .find(|p| p.world_b.distance_squared(pt.world_b) < 1e-4)
                {
                    if pt.penetration > existing.penetration {
                        *existing = pt;
                    }
                } else {
                    pts.push(pt);
                }
            }
        } else if cluster_count < MAX_NORMAL_CLUSTERS {
            clusters[cluster_count] = Some((rc.normal, vec![pt]));
            cluster_count += 1;
        }
    }

    for (cluster_normal, cluster_pts) in clusters.into_iter().flatten() {
        let reduced = reduce_manifold_points(cluster_pts, cluster_normal);
        let manifold = ContactManifold {
            body_a: convex_id,
            body_b: mesh_id,
            normal: cluster_normal,
            points: reduced,
        };
        if mesh_is_a {
            out.push(flip_manifold(manifold));
        } else {
            out.push(manifold);
        }
    }
}

fn collide_sphere_triangle(
    center: Vec3,
    radius: f32,
    wa: Vec3,
    wb: Vec3,
    wc: Vec3,
    out: &mut Vec<RawTriContact>,
) {
    let cross = (wb - wa).cross(wc - wa);
    if cross.length_squared() <= 1e-12 {
        return;
    }
    let tri_n = cross.normalize();
    let q = closest_point_on_triangle(center, wa, wb, wc);
    let diff = center - q;
    let dist_sq = diff.length_squared();
    if dist_sq > radius * radius {
        return;
    }
    let dist = dist_sq.sqrt();
    // `diff` points Triangle -> Sphere; we need `normal` pointing Sphere -> Triangle.
    let n_tri_to_sphere = if dist > 1e-6 {
        diff / dist
    } else if tri_n.dot(center - wa) >= 0.0 {
        tri_n
    } else {
        -tri_n
    };
    let normal = -n_tri_to_sphere;
    let penetration = (radius - dist).max(0.0);
    out.push(RawTriContact {
        normal,
        world_convex: center + normal * radius,
        world_tri: q,
        penetration,
    });
}

fn collide_capsule_triangle(
    pos: Vec3,
    rot: Quat,
    radius: f32,
    hh: f32,
    wa: Vec3,
    wb: Vec3,
    wc: Vec3,
    out: &mut Vec<RawTriContact>,
) {
    if hh <= 1e-6 {
        collide_sphere_triangle(pos, radius, wa, wb, wc, out);
        return;
    }
    let cross = (wb - wa).cross(wc - wa);
    if cross.length_squared() <= 1e-12 {
        return;
    }
    let tri_n = cross.normalize();
    let axis = rot * Vec3::Y;
    let p0 = pos - axis * hh;
    let p1 = pos + axis * hh;

    // Evaluate all closest-point candidates between segment `[p0, p1]` and triangle `(wa, wb, wc)`.
    let q0 = closest_point_on_triangle(p0, wa, wb, wc);
    let mut best_seg = p0;
    let mut best_tri = q0;
    let mut best_d2 = (p0 - q0).length_squared();

    let q1 = closest_point_on_triangle(p1, wa, wb, wc);
    let d2_1 = (p1 - q1).length_squared();
    if d2_1 < best_d2 {
        best_d2 = d2_1;
        best_seg = p1;
        best_tri = q1;
    }

    for (ea, eb) in [(wa, wb), (wb, wc), (wc, wa)] {
        let (_s, _t, cs, ct) = closest_points_segment_segment(p0, p1, ea, eb);
        let d2 = (cs - ct).length_squared();
        if d2 < best_d2 {
            best_d2 = d2;
            best_seg = cs;
            best_tri = ct;
        }
    }

    // Check segment piercing the triangle interior.
    let sd0 = (p0 - wa).dot(tri_n);
    let sd1 = (p1 - wa).dot(tri_n);
    if sd0 * sd1 <= 0.0 && (sd0 - sd1).abs() > 1e-8 {
        let t = (sd0 / (sd0 - sd1)).clamp(0.0, 1.0);
        let hit = p0 + (p1 - p0) * t;
        let q_hit = closest_point_on_triangle(hit, wa, wb, wc);
        if (hit - q_hit).length_squared() <= 1e-6 {
            best_d2 = 0.0;
            best_seg = hit;
            best_tri = hit;
        }
    }

    if best_d2 > radius * radius {
        return;
    }

    let dist = best_d2.sqrt();
    let diff = best_seg - best_tri;
    let n_tri_to_cap = if dist > 1e-6 {
        diff / dist
    } else if tri_n.dot(pos - wa) >= 0.0 {
        tri_n
    } else {
        -tri_n
    };
    let normal = -n_tri_to_cap;

    // If both capsule endpoints touch this triangle, emit both for stable 2-point support.
    let d0 = (p0 - q0).length();
    let d1 = (p1 - q1).length();
    if d0 <= radius && d1 <= radius && (q1 - q0).length_squared() > 1e-4 {
        out.push(RawTriContact {
            normal,
            world_convex: p0 + normal * radius,
            world_tri: q0,
            penetration: (radius - d0).max(0.0),
        });
        out.push(RawTriContact {
            normal,
            world_convex: p1 + normal * radius,
            world_tri: q1,
            penetration: (radius - d1).max(0.0),
        });
    } else {
        out.push(RawTriContact {
            normal,
            world_convex: best_seg + normal * radius,
            world_tri: best_tri,
            penetration: (radius - dist).max(0.0),
        });
    }
}

fn collide_box_triangle(
    box_pos: Vec3,
    box_rot: Quat,
    he: Vec3,
    wa: Vec3,
    wb: Vec3,
    wc: Vec3,
    out: &mut Vec<RawTriContact>,
) {
    let inv_q = box_rot.conjugate();
    let ta = inv_q * (wa - box_pos);
    let tb = inv_q * (wb - box_pos);
    let tc = inv_q * (wc - box_pos);

    let tri_min = ta.min(tb).min(tc);
    let tri_max = ta.max(tb).max(tc);
    if tri_min.x > he.x
        || tri_max.x < -he.x
        || tri_min.y > he.y
        || tri_max.y < -he.y
        || tri_min.z > he.z
        || tri_max.z < -he.z
    {
        return;
    }

    let e0 = tb - ta;
    let e1 = tc - tb;
    let e2 = ta - tc;
    let tri_cross = e0.cross(tc - ta);
    if tri_cross.length_squared() <= 1e-12 {
        return;
    }
    let tri_n = tri_cross.normalize();

    let mut best_overlap = f32::INFINITY;
    let mut best_local_n = -tri_n;

    let mut test_axis = |axis: Vec3, bias: f32| -> bool {
        let r_box = he.x * axis.x.abs() + he.y * axis.y.abs() + he.z * axis.z.abs();
        let p0 = ta.dot(axis);
        let p1 = tb.dot(axis);
        let p2 = tc.dot(axis);
        let t_min = p0.min(p1).min(p2);
        let t_max = p0.max(p1).max(p2);
        if t_min > r_box || t_max < -r_box {
            return false;
        }
        // `ov_pos`: Box pushed `-axis` -> normal (`Box -> Tri`) = `+axis`.
        let ov_pos = r_box - t_min;
        // `ov_neg`: Box pushed `+axis` -> normal (`Box -> Tri`) = `-axis`.
        let ov_neg = t_max + r_box;
        let (ov, cand_n) = if (ov_pos - ov_neg).abs() <= 1e-6 {
            // Tie: push box toward outward triangle normal `tri_n` (`Box -> Tri` = `-tri_n`).
            if axis.dot(tri_n) >= 0.0 {
                (ov_neg, -axis)
            } else {
                (ov_pos, axis)
            }
        } else if ov_pos < ov_neg {
            (ov_pos, axis)
        } else {
            (ov_neg, -axis)
        };
        if ov * bias < best_overlap {
            best_overlap = ov;
            best_local_n = cand_n;
        }
        true
    };

    // 1. Triangle face normal (slight preference so sliding along triangulated surfaces stays smooth).
    if !test_axis(tri_n, 0.96) {
        return;
    }
    // 2. 3 Box face normals.
    for ax in [Vec3::X, Vec3::Y, Vec3::Z] {
        if !test_axis(ax, 0.98) {
            return;
        }
    }
    // 3. 9 Box-edge x Triangle-edge cross axes.
    for bax in [Vec3::X, Vec3::Y, Vec3::Z] {
        for edge in [e0, e1, e2] {
            let cross = bax.cross(edge);
            let len_sq = cross.length_squared();
            if len_sq > 1e-8 && !test_axis(cross / len_sq.sqrt(), 1.0) {
                return;
            }
        }
    }

    let world_n = (box_rot * best_local_n).normalize_or(Vec3::NEG_Y);

    // Clip triangle `(ta, tb, tc)` against the 6 planes of `[-he, +he]` to obtain exact contact polygon.
    let mut poly = [Vec3::ZERO; 16];
    poly[0] = ta;
    poly[1] = tb;
    poly[2] = tc;
    let mut poly_len = 3_usize;
    for (plane_n, limit) in [
        (Vec3::X, he.x),
        (Vec3::NEG_X, he.x),
        (Vec3::Y, he.y),
        (Vec3::NEG_Y, he.y),
        (Vec3::Z, he.z),
        (Vec3::NEG_Z, he.z),
    ] {
        poly_len = clip_polygon_against_plane(&mut poly, poly_len, Vec3::ZERO, plane_n, limit);
        if poly_len == 0 {
            break;
        }
    }

    if poly_len > 0 {
        for &p_tri_local in &poly[..poly_len] {
            // Penetration of box support plane along `best_local_n` past `p_tri_local`.
            let box_support = he.x * best_local_n.x.abs()
                + he.y * best_local_n.y.abs()
                + he.z * best_local_n.z.abs();
            let pen = (box_support - p_tri_local.dot(best_local_n))
                .min(best_overlap)
                .max(0.0);
            let world_tri = box_pos + box_rot * p_tri_local;
            let world_box = world_tri + world_n * pen;
            out.push(RawTriContact {
                normal: world_n,
                world_convex: world_box,
                world_tri,
                penetration: pen,
            });
        }
    } else {
        let local_support = Vec3::new(
            if best_local_n.x >= 0.0 { he.x } else { -he.x },
            if best_local_n.y >= 0.0 { he.y } else { -he.y },
            if best_local_n.z >= 0.0 { he.z } else { -he.z },
        );
        let world_box = box_pos + box_rot * local_support;
        let world_tri = closest_point_on_triangle(world_box, wa, wb, wc);
        out.push(RawTriContact {
            normal: world_n,
            world_convex: world_box,
            world_tri,
            penetration: best_overlap.max(0.0),
        });
    }
}
