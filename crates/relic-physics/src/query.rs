//! Spatial world queries: exact raycasting ([`PhysicsRayHit`]), continuous sphere-cast time-of-impact
//! ([`SweepHit`]), collide-and-slide character motion ([`CharacterMoveResult`]), and raycast vehicle
//! suspension sampling ([`WheelSuspensionSample`]).

use glam::{IVec3, Mat4, Quat, Vec3};
use relic_core::{Aabb, Ray, raycast_aabb, raycast_aabb_distance, raycast_triangle};

use crate::body::{PhysicsShape, RigidBodyId, normalize_quat_safe};
use crate::bvh::TriMeshBvh;
use crate::collide::closest_point_on_triangle;

pub(crate) mod capsule_sweep;
pub(crate) use capsule_sweep::sweep_capsule_shape;

/// Result of a [`crate::PhysicsWorld::raycast`] query.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PhysicsRayHit {
    /// Rigid body hit by the ray.
    pub body: RigidBodyId,
    /// Distance along the unit ray direction from `ray.origin` (`0.0..=max_distance`).
    pub distance: f32,
    /// World-space intersection point (`ray.at(distance)`).
    pub point: Vec3,
    /// Unit world-space outward surface normal facing the incoming ray.
    pub normal: Vec3,
}

/// Result of a continuous [`crate::PhysicsWorld::sweep_sphere`] query.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SweepHit {
    /// Rigid body impacted by the swept sphere.
    pub body: RigidBodyId,
    /// Travel distance along unit sweep direction at impact (`0.0..=max_distance`).
    pub distance: f32,
    /// Normalized time of impact in `0.0..=1.0` (`distance / max_distance`, or `0.0` if initially overlapping).
    pub toi: f32,
    /// World-space contact point on the hit shape's surface.
    pub point: Vec3,
    /// Unit world-space surface normal pointing from the hit shape toward the swept sphere.
    pub normal: Vec3,
    /// World-space position of the swept sphere's center at impact (`origin + unit_dir * distance`).
    pub center_at_hit: Vec3,
}

/// Outcome of a collide-and-slide [`crate::PhysicsWorld::move_character`] or
/// [`crate::CharacterController::step`] update.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CharacterMoveResult {
    /// Resolved world-space position (capsule center for [`crate::PhysicsWorld::move_character`],
    /// feet position for [`crate::CharacterController::step`]).
    pub position: Vec3,
    /// Smoothed world-space eye position (equal to `position` for low-level
    /// [`crate::PhysicsWorld::move_character`]).
    pub eye_position: Vec3,
    /// Whether the character rests on a walkable surface (`ground_normal.y >= max_slope_cos`).
    pub grounded: bool,
    /// Unit world-space normal of the supporting ground (`Vec3::Y` when ungrounded).
    pub ground_normal: Vec3,
    /// Whether the character stepped up or snapped down across a stair/step during this update.
    pub stepped: bool,
}

/// Outcome of a raycast [`crate::PhysicsWorld::sample_vehicle_wheel`] suspension probe.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WheelSuspensionSample {
    /// Whether the wheel contacted ground within `rest_length + wheel_radius`.
    pub grounded: bool,
    /// Supporting rigid body hit by the wheel ray, if grounded.
    pub contact_body: Option<RigidBodyId>,
    /// World-space contact point on the ground surface.
    pub contact_point: Vec3,
    /// Unit world-space normal of the ground at `contact_point`.
    pub contact_normal: Vec3,
    /// Current suspension strut length (`0.0..=rest_length`).
    pub suspension_length: f32,
    /// Spring compression distance (`rest_length - suspension_length`, `>= 0.0`).
    pub compression: f32,
    /// Scalar normal suspension force magnitude (`>= 0.0`).
    pub force_magnitude: f32,
    /// World-space suspension force vector (`contact_normal * force_magnitude`) to apply at the wheel mount.
    pub force: Vec3,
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

/// Nearest entry intersection `(t, outward_normal)` of unit ray `(origin, unit_dir)` with a sphere
/// assuming `origin` is strictly outside the sphere.
#[inline]
fn ray_sphere_outside(
    origin: Vec3,
    unit_dir: Vec3,
    center: Vec3,
    radius: f32,
    max_t: f32,
) -> Option<(f32, Vec3)> {
    let oc = origin - center;
    let b = oc.dot(unit_dir);
    let c = oc.length_squared() - radius * radius;
    if c <= 0.0 {
        let n = oc.normalize_or(-unit_dir);
        return Some((0.0, n));
    }
    if b >= 0.0 {
        return None;
    }
    let disc = b * b - c;
    if disc < 0.0 {
        return None;
    }
    let t = -b - disc.sqrt();
    if t >= 0.0 && t <= max_t {
        let hit_pt = origin + unit_dir * t;
        let n = (hit_pt - center).normalize_or(-unit_dir);
        Some((t, n))
    } else {
        None
    }
}

/// Exact analytic intersection `(t, outward_normal)` of unit ray `(origin, unit_dir)` against an
/// arbitrary 3D capsule defined by segment `[seg_a, seg_b]` and `radius`, bounded by `max_t`.
pub(crate) fn raycast_arbitrary_capsule(
    origin: Vec3,
    unit_dir: Vec3,
    seg_a: Vec3,
    seg_b: Vec3,
    radius: f32,
    max_t: f32,
) -> Option<(f32, Vec3)> {
    let r = radius.max(0.0);
    let c0 = closest_point_on_segment(origin, seg_a, seg_b);
    let diff0 = origin - c0;
    let d0_sq = diff0.length_squared();
    if d0_sq <= r * r {
        let n = if d0_sq > 1e-12 {
            diff0 / d0_sq.sqrt()
        } else {
            (-unit_dir).normalize_or(Vec3::Y)
        };
        return Some((0.0, n));
    }

    let ab = seg_b - seg_a;
    let len_sq = ab.length_squared();
    if len_sq <= 1e-12 {
        return ray_sphere_outside(origin, unit_dir, seg_a, r, max_t);
    }

    let len_ab = len_sq.sqrt();
    let u = ab / len_ab;
    let m = origin - seg_a;
    let m_dot_u = m.dot(u);
    let d_dot_u = unit_dir.dot(u);
    let m_perp = m - u * m_dot_u;
    let d_perp = unit_dir - u * d_dot_u;

    let a_coef = d_perp.length_squared();
    let b_coef = m_perp.dot(d_perp);
    let c_coef = m_perp.length_squared() - r * r;

    let mut best: Option<(f32, Vec3)> = None;

    // Lateral cylinder wall entry (only possible when starting outside the infinite cylinder: `c_coef > 0`).
    if a_coef > 1e-12 && c_coef > 0.0 && b_coef < 0.0 {
        let disc = b_coef * b_coef - a_coef * c_coef;
        if disc >= 0.0 {
            let t_cyl = (-b_coef - disc.sqrt()) / a_coef;
            if t_cyl >= 0.0 && t_cyl <= max_t {
                let s = m_dot_u + d_dot_u * t_cyl;
                if (0.0..=len_ab).contains(&s) {
                    let hit_pt = origin + unit_dir * t_cyl;
                    let axis_pt = seg_a + u * s;
                    let n = (hit_pt - axis_pt).normalize_or(-unit_dir);
                    best = Some((t_cyl, n));
                }
            }
        }
    }

    // Endcap hemisphere spheres at `seg_a` and `seg_b`.
    let cap_limit = best.map_or(max_t, |(bt, _)| bt);
    for cap_center in [seg_a, seg_b] {
        if let Some((t_cap, n_cap)) = ray_sphere_outside(origin, unit_dir, cap_center, r, cap_limit)
            && best.is_none_or(|(bt, _)| t_cap < bt)
        {
            best = Some((t_cap, n_cap));
        }
    }

    best
}

/// Exact raycast against a single [`PhysicsShape`] at `(pos, rot)` bounded by `max_distance`,
/// returning `(distance, world_point, world_normal)`.
pub(crate) fn raycast_shape(
    ray: &Ray,
    max_distance: f32,
    shape: &PhysicsShape,
    pos: Vec3,
    rot: Quat,
    cached_bvh: Option<&TriMeshBvh>,
    cached_world_aabb: Option<Aabb>,
) -> Option<(f32, Vec3, Vec3)> {
    if ray.dir.length_squared() < 1e-12 || max_distance < 0.0 {
        return None;
    }
    let q = normalize_quat_safe(rot);
    let world_aabb =
        cached_world_aabb.unwrap_or_else(|| shape.world_aabb_with_bvh(pos, q, cached_bvh));
    raycast_aabb_distance(ray, &world_aabb, max_distance + 1e-4)?;

    match shape {
        PhysicsShape::Sphere { radius } => {
            let r = radius.abs();
            let diff = ray.origin - pos;
            if diff.length_squared() <= r * r {
                let n = diff.normalize_or(-ray.dir);
                return Some((0.0, ray.origin, n));
            }
            let t = ray.intersect_sphere(pos, r)?;
            if t > max_distance {
                return None;
            }
            let pt = ray.at(t);
            let mut n = (pt - pos).normalize_or(-ray.dir);
            if n.dot(ray.dir) > 0.0 {
                n = -n;
            }
            Some((t, pt, n))
        }
        PhysicsShape::Box { half_extents } => {
            let inv_q = q.conjugate();
            let local_ray = Ray {
                origin: inv_q * (ray.origin - pos),
                dir: inv_q * ray.dir,
            };
            let local_aabb = Aabb::from_center_half(Vec3::ZERO, half_extents.abs());
            let hit = raycast_aabb(&local_ray, &local_aabb)?;
            if hit.t > max_distance {
                return None;
            }
            let local_n = if hit.normal == IVec3::ZERO {
                (-local_ray.dir).normalize_or(Vec3::Y)
            } else {
                hit.normal.as_vec3()
            };
            let pt = ray.at(hit.t);
            let n = (q * local_n).normalize_or(-ray.dir);
            Some((hit.t, pt, n))
        }
        PhysicsShape::Capsule {
            radius,
            half_height,
        } => {
            let axis = q * Vec3::Y;
            let hh = half_height.abs();
            let (t, n) = raycast_arbitrary_capsule(
                ray.origin,
                ray.dir,
                pos - axis * hh,
                pos + axis * hh,
                radius.abs(),
                max_distance,
            )?;
            Some((t, ray.at(t), n))
        }
        PhysicsShape::TriMesh { mesh, scale } => {
            let safe_scale = safe_non_zero_scale(*scale);
            let world = Mat4::from_scale_rotation_translation(safe_scale, q, pos);
            let det = world.determinant();
            if det.abs() <= 1e-12 {
                return None;
            }
            let inv = world.inverse();
            let local_origin = inv.transform_point3(ray.origin);
            let local_dir_raw = inv.transform_vector3(ray.dir);
            let dir_scale = local_dir_raw.length();
            if dir_scale <= 1e-12 {
                return None;
            }
            let local_ray = Ray {
                origin: local_origin,
                dir: local_dir_raw / dir_scale,
            };
            // `t_local = t_world * dir_scale`.
            let local_max_t = max_distance * dir_scale;

            let owned_bvh;
            let bvh = match cached_bvh {
                Some(b) => b,
                None => {
                    owned_bvh = TriMeshBvh::from_mesh(mesh);
                    &owned_bvh
                }
            };
            let (_lt, _face, local_pt, local_n) = bvh.raycast_local(&local_ray, local_max_t)?;
            let world_pt = world.transform_point3(local_pt);
            let distance = (world_pt - ray.origin).dot(ray.dir).max(0.0);
            if distance > max_distance + 1e-5 {
                return None;
            }
            let mut normal = inv
                .transpose()
                .transform_vector3(local_n)
                .normalize_or(-ray.dir);
            if normal.dot(ray.dir) > 0.0 {
                normal = -normal;
            }
            Some((distance.min(max_distance), world_pt, normal))
        }
    }
}

/// Exact continuous sphere-cast time-of-impact against a single [`PhysicsShape`] at `(pos, rot)`,
/// returning `(distance, contact_point_on_shape, outward_normal)` for `distance in 0.0..=max_distance`.
pub(crate) fn sweep_sphere_shape(
    origin: Vec3,
    sweep_radius: f32,
    unit_dir: Vec3,
    max_distance: f32,
    shape: &PhysicsShape,
    pos: Vec3,
    rot: Quat,
    cached_bvh: Option<&TriMeshBvh>,
    cached_world_aabb: Option<Aabb>,
) -> Option<(f32, Vec3, Vec3)> {
    let r_sweep = sweep_radius.abs();
    if max_distance < 0.0 {
        return None;
    }
    let q = normalize_quat_safe(rot);

    // Broad AABB slab early-out on Minkowski-expanded shape AABB.
    let mut expanded_aabb =
        cached_world_aabb.unwrap_or_else(|| shape.world_aabb_with_bvh(pos, q, cached_bvh));
    expanded_aabb.min -= Vec3::splat(r_sweep + 1e-4);
    expanded_aabb.max += Vec3::splat(r_sweep + 1e-4);
    let ray = Ray {
        origin,
        dir: unit_dir,
    };
    raycast_aabb_distance(&ray, &expanded_aabb, max_distance + 1e-4)?;

    match shape {
        PhysicsShape::Sphere { radius } => {
            let rb = radius.abs();
            let r_sum = rb + r_sweep;
            let diff = origin - pos;
            let d0_sq = diff.length_squared();
            if d0_sq <= r_sum * r_sum {
                let n = if d0_sq > 1e-12 {
                    diff / d0_sq.sqrt()
                } else {
                    (-unit_dir).normalize_or(Vec3::Y)
                };
                return Some((0.0, pos + n * rb, n));
            }
            let (t, n) = ray_sphere_outside(origin, unit_dir, pos, r_sum, max_distance)?;
            let contact_pt = pos + n * rb;
            Some((t, contact_pt, n))
        }
        PhysicsShape::Capsule {
            radius,
            half_height,
        } => {
            let rb = radius.abs();
            let hh = half_height.abs();
            let axis = q * Vec3::Y;
            let sa = pos - axis * hh;
            let sb = pos + axis * hh;
            let (t, n) =
                raycast_arbitrary_capsule(origin, unit_dir, sa, sb, rb + r_sweep, max_distance)?;
            let center_hit = origin + unit_dir * t;
            let seg_pt = closest_point_on_segment(center_hit, sa, sb);
            let contact_pt = seg_pt + n * rb;
            Some((t, contact_pt, n))
        }
        PhysicsShape::Box { half_extents } => sweep_sphere_obb(
            origin,
            r_sweep,
            unit_dir,
            max_distance,
            pos,
            q,
            half_extents.abs(),
        ),
        PhysicsShape::TriMesh { mesh, scale } => {
            let owned_bvh;
            let bvh = match cached_bvh {
                Some(b) => b,
                None => {
                    owned_bvh = TriMeshBvh::from_mesh(mesh);
                    &owned_bvh
                }
            };
            sweep_sphere_trimesh(origin, r_sweep, unit_dir, max_distance, bvh, *scale, pos, q)
        }
    }
}

pub(super) fn sweep_sphere_obb(
    origin: Vec3,
    r: f32,
    unit_dir: Vec3,
    max_distance: f32,
    box_pos: Vec3,
    box_rot: Quat,
    he: Vec3,
) -> Option<(f32, Vec3, Vec3)> {
    let inv_q = box_rot.conjugate();
    let lo = inv_q * (origin - box_pos);
    let ld = inv_q * unit_dir;

    // 1. Check initial overlap at `t = 0`.
    let cl0 = lo.clamp(-he, he);
    let diff0 = lo - cl0;
    let d0_sq = diff0.length_squared();
    if d0_sq <= r * r {
        let local_n = if d0_sq > 1e-12 {
            diff0 / d0_sq.sqrt()
        } else {
            (-ld).normalize_or(Vec3::Y)
        };
        return Some((
            0.0,
            box_pos + box_rot * cl0,
            (box_rot * local_n).normalize_or(Vec3::Y),
        ));
    }

    let local_ray = Ray {
        origin: lo,
        dir: ld,
    };
    let mut best_t = max_distance;
    let mut best_local_n: Option<Vec3> = None;

    // 2. 3 Minkowski-expanded face slabs `[-he - r*e_k, +he + r*e_k]`.
    let slabs = [
        Aabb::from_center_half(Vec3::ZERO, Vec3::new(he.x + r, he.y, he.z)),
        Aabb::from_center_half(Vec3::ZERO, Vec3::new(he.x, he.y + r, he.z)),
        Aabb::from_center_half(Vec3::ZERO, Vec3::new(he.x, he.y, he.z + r)),
    ];
    for (axis_idx, slab) in slabs.iter().enumerate() {
        if let Some(hit) = raycast_aabb(&local_ray, slab)
            && hit.t <= best_t
            && hit.normal != IVec3::ZERO
            && hit.normal[axis_idx] != 0
        {
            best_t = hit.t;
            best_local_n = Some(hit.normal.as_vec3());
        }
    }

    // 3. 12 box-edge capsules of radius `r` (which include all 8 corner spheres of radius `r`).
    let edges: [(Vec3, Vec3); 12] = [
        // 4 X-parallel edges
        (
            Vec3::new(-he.x, -he.y, -he.z),
            Vec3::new(he.x, -he.y, -he.z),
        ),
        (Vec3::new(-he.x, -he.y, he.z), Vec3::new(he.x, -he.y, he.z)),
        (Vec3::new(-he.x, he.y, -he.z), Vec3::new(he.x, he.y, -he.z)),
        (Vec3::new(-he.x, he.y, he.z), Vec3::new(he.x, he.y, he.z)),
        // 4 Y-parallel edges
        (
            Vec3::new(-he.x, -he.y, -he.z),
            Vec3::new(-he.x, he.y, -he.z),
        ),
        (Vec3::new(-he.x, -he.y, he.z), Vec3::new(-he.x, he.y, he.z)),
        (Vec3::new(he.x, -he.y, -he.z), Vec3::new(he.x, he.y, -he.z)),
        (Vec3::new(he.x, -he.y, he.z), Vec3::new(he.x, he.y, he.z)),
        // 4 Z-parallel edges
        (
            Vec3::new(-he.x, -he.y, -he.z),
            Vec3::new(-he.x, -he.y, he.z),
        ),
        (Vec3::new(-he.x, he.y, -he.z), Vec3::new(-he.x, he.y, he.z)),
        (Vec3::new(he.x, -he.y, -he.z), Vec3::new(he.x, -he.y, he.z)),
        (Vec3::new(he.x, he.y, -he.z), Vec3::new(he.x, he.y, he.z)),
    ];
    for (ea, eb) in edges {
        if let Some((t_edge, n_edge)) = raycast_arbitrary_capsule(lo, ld, ea, eb, r, best_t)
            && (best_local_n.is_none() || t_edge < best_t)
        {
            best_t = t_edge;
            best_local_n = Some(n_edge);
        }
    }

    let local_n = best_local_n?;
    let local_center_hit = lo + ld * best_t;
    let local_contact = local_center_hit.clamp(-he, he);
    let world_n = (box_rot * local_n).normalize_or(-unit_dir);
    let world_contact = box_pos + box_rot * local_contact;
    Some((best_t, world_contact, world_n))
}

fn sweep_sphere_trimesh(
    origin: Vec3,
    r: f32,
    unit_dir: Vec3,
    max_distance: f32,
    bvh: &TriMeshBvh,
    mesh_scale: Vec3,
    mesh_pos: Vec3,
    mesh_rot: Quat,
) -> Option<(f32, Vec3, Vec3)> {
    if bvh.is_empty() {
        return None;
    }
    let safe_scale = safe_non_zero_scale(mesh_scale);
    let world = Mat4::from_scale_rotation_translation(safe_scale, mesh_rot, mesh_pos);
    if world.determinant().abs() <= 1e-12 {
        return None;
    }
    let inv = world.inverse();
    let local_origin = inv.transform_point3(origin);
    let local_dir_raw = inv.transform_vector3(unit_dir);
    let dir_scale = local_dir_raw.length();
    if dir_scale <= 1e-12 {
        return None;
    }
    let local_ray = Ray {
        origin: local_origin,
        dir: local_dir_raw / dir_scale,
    };
    let local_max_t = max_distance * dir_scale;
    // Per-axis local padding corresponding to world sphere radius `r`.
    let local_pad = Vec3::new(
        r / safe_scale.x.abs(),
        r / safe_scale.y.abs(),
        r / safe_scale.z.abs(),
    );
    let flip_winding = safe_scale.x * safe_scale.y * safe_scale.z < 0.0;

    let mut best_world_t = max_distance;
    let mut best_hit: Option<(u32, Vec3, Vec3)> = None;

    bvh.traverse_ray_padded(
        &local_ray,
        local_pad,
        local_max_t,
        |tri, _cur_local_best| {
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

            if let Some((wt, wpt, wn)) =
                sweep_sphere_single_triangle(origin, r, unit_dir, best_world_t, wa, wb, wc)
            {
                let wins = match best_hit {
                    None => true,
                    Some((best_face, ..)) => {
                        wt < best_world_t || (wt <= best_world_t && tri.face_index < best_face)
                    }
                };
                if wins {
                    best_world_t = wt;
                    best_hit = Some((tri.face_index, wpt, wn));
                }
            }
            best_world_t * dir_scale
        },
    );

    best_hit.map(|(_face, pt, n)| (best_world_t, pt, n))
}

pub(crate) fn sweep_sphere_single_triangle(
    origin: Vec3,
    r: f32,
    unit_dir: Vec3,
    max_t: f32,
    wa: Vec3,
    wb: Vec3,
    wc: Vec3,
) -> Option<(f32, Vec3, Vec3)> {
    let cross = (wb - wa).cross(wc - wa);
    if cross.length_squared() <= 1e-12 {
        return None;
    }
    let tri_n = cross.normalize();

    // 1. Initial overlap at `t = 0`.
    let q0 = closest_point_on_triangle(origin, wa, wb, wc);
    let diff0 = origin - q0;
    let d0_sq = diff0.length_squared();
    if d0_sq <= r * r {
        let n = if d0_sq > 1e-12 {
            diff0 / d0_sq.sqrt()
        } else if tri_n.dot(unit_dir) <= 0.0 {
            tri_n
        } else {
            -tri_n
        };
        return Some((0.0, q0, n));
    }

    let ray = Ray {
        origin,
        dir: unit_dir,
    };
    let mut best_t = max_t;
    let mut best: Option<(Vec3, Vec3)> = None;

    // 2. Two offset triangle faces `wa ± r * tri_n`.
    for sign in [1.0_f32, -1.0_f32] {
        let face_n = tri_n * sign;
        if face_n.dot(unit_dir) >= 0.0 {
            continue;
        }
        let offset = face_n * r;
        if let Some((t_face, _u, _v)) =
            raycast_triangle(&ray, wa + offset, wb + offset, wc + offset, false)
            && t_face <= best_t
        {
            best_t = t_face;
            let contact_pt = ray.at(t_face) - offset;
            best = Some((contact_pt, face_n));
        }
    }

    // 3. Three edge capsules of radius `r` (covering all 3 edges and 3 vertices).
    for (ea, eb) in [(wa, wb), (wb, wc), (wc, wa)] {
        if let Some((t_edge, n_edge)) =
            raycast_arbitrary_capsule(origin, unit_dir, ea, eb, r, best_t)
            && (best.is_none() || t_edge < best_t)
        {
            best_t = t_edge;
            let center_hit = origin + unit_dir * t_edge;
            let contact_pt = closest_point_on_segment(center_hit, ea, eb);
            best = Some((contact_pt, n_edge));
        }
    }

    best.map(|(pt, n)| (best_t, pt, n))
}

#[inline]
pub(crate) fn safe_non_zero_scale(scale: Vec3) -> Vec3 {
    Vec3::new(
        if scale.x.abs() > 1e-6 {
            scale.x
        } else {
            1e-6_f32.copysign(scale.x)
        },
        if scale.y.abs() > 1e-6 {
            scale.y
        } else {
            1e-6_f32.copysign(scale.y)
        },
        if scale.z.abs() > 1e-6 {
            scale.z
        } else {
            1e-6_f32.copysign(scale.z)
        },
    )
}
