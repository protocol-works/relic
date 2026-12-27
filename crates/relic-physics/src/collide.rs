//! Exact narrowphase contact manifold generation
//! ([`ContactPoint`], [`ContactManifold`], [`collide_shapes`]) across spheres, oriented boxes,
//! capsules, and `O(log N)` BVH-accelerated concave triangle meshes.

use glam::{Quat, Vec3};
use relic_core::Aabb;

use crate::body::{PhysicsShape, RigidBody, RigidBodyId, normalize_quat_safe};
use crate::bvh::TriMeshBvh;

mod box_box;
mod primitives;
mod trimesh;

pub use crate::manifold::{
    ContactManifold, ContactPoint, MAX_MANIFOLD_POINTS, ManifoldPoints, ManifoldPointsIntoIter,
};
use box_box::collide_box_box;
pub use primitives::closest_points_segment_segment;
use primitives::{
    collide_capsule_box, collide_capsule_capsule, collide_sphere_box, collide_sphere_sphere,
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

#[inline]
pub(crate) fn any_perpendicular_unit(v: Vec3) -> Vec3 {
    if v.x.abs() < 0.57735 {
        Vec3::new(0.0, -v.z, v.y).normalize_or(Vec3::Y)
    } else {
        Vec3::new(-v.y, v.x, 0.0).normalize_or(Vec3::Z)
    }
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
