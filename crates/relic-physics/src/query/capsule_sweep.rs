//! Exact closed-form continuous capsule-cast time-of-impact (`sweep_capsule_shape`) against
//! spheres, capsules, oriented boxes, and `O(log N)` BVH-accelerated triangle meshes.

use glam::{Mat4, Quat, Vec3};
use relic_core::{Aabb, Ray, raycast_aabb_distance};

use super::{
    raycast_arbitrary_capsule, safe_non_zero_scale, sweep_sphere_obb, sweep_sphere_shape,
    sweep_sphere_single_triangle,
};
use crate::body::{PhysicsShape, normalize_quat_safe};
use crate::bvh::TriMeshBvh;
use crate::collide::{closest_point_on_triangle, closest_points_segment_segment};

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

/// Exact continuous sweep of an oriented capsule (`origin`, `cap_rot`, `cap_radius`,
/// `cap_half_height`) along `unit_dir` up to `max_distance` against `shape` at `(pos, rot)`,
/// returning `(distance, contact_point_on_shape, outward_normal)` with `outward_normal` pointing
/// from `shape` toward the swept capsule.
#[expect(
    clippy::too_many_arguments,
    reason = "internal capsule-cast primitive unpacks both capsule and target poses/caches"
)]
pub(crate) fn sweep_capsule_shape(
    origin: Vec3,
    cap_rot: Quat,
    cap_radius: f32,
    cap_half_height: f32,
    unit_dir: Vec3,
    max_distance: f32,
    shape: &PhysicsShape,
    pos: Vec3,
    rot: Quat,
    cached_bvh: Option<&TriMeshBvh>,
    cached_world_aabb: Option<Aabb>,
) -> Option<(f32, Vec3, Vec3)> {
    let r_a = cap_radius.abs();
    let hh_a = cap_half_height.abs();
    if max_distance < 0.0 {
        return None;
    }
    if hh_a <= 1e-6 {
        return sweep_sphere_shape(
            origin,
            r_a,
            unit_dir,
            max_distance,
            shape,
            pos,
            rot,
            cached_bvh,
            cached_world_aabb,
        );
    }

    let q_cap = normalize_quat_safe(cap_rot);
    let u_a = q_cap * Vec3::Y;
    let half_seg_a = u_a * hh_a;
    let seg_a0 = origin - half_seg_a;
    let seg_a1 = origin + half_seg_a;

    let q_target = normalize_quat_safe(rot);
    let pad = half_seg_a.abs() + Vec3::splat(r_a + 1e-4);
    let mut expanded_aabb =
        cached_world_aabb.unwrap_or_else(|| shape.world_aabb_with_bvh(pos, q_target, cached_bvh));
    expanded_aabb.min -= pad;
    expanded_aabb.max += pad;
    let ray = Ray {
        origin,
        dir: unit_dir,
    };
    raycast_aabb_distance(&ray, &expanded_aabb, max_distance + 1e-4)?;

    match shape {
        PhysicsShape::Sphere { radius } => {
            let r_b = radius.abs();
            let r_sum = r_a + r_b;
            let c0 = closest_point_on_segment(pos, seg_a0, seg_a1);
            let diff0 = c0 - pos;
            let d0_sq = diff0.length_squared();
            if d0_sq <= r_sum * r_sum {
                let n = if d0_sq > 1e-12 {
                    diff0 / d0_sq.sqrt()
                } else {
                    (-unit_dir).normalize_or(Vec3::Y)
                };
                return Some((0.0, pos + n * r_b, n));
            }
            // Sweeping Capsule A by +unit_dir against point `pos` equals raycasting `pos` along
            // `-unit_dir` against stationary Capsule A inflated to `r_sum`.
            let (t, n_cap_out) =
                raycast_arbitrary_capsule(pos, -unit_dir, seg_a0, seg_a1, r_sum, max_distance)?;
            let n = (-n_cap_out).normalize_or(-unit_dir);
            Some((t, pos + n * r_b, n))
        }
        PhysicsShape::Capsule {
            radius,
            half_height,
        } => {
            let r_b = radius.abs();
            let hh_b = half_height.abs();
            let u_b = q_target * Vec3::Y;
            let seg_b0 = pos - u_b * hh_b;
            let seg_b1 = pos + u_b * hh_b;
            sweep_capsule_vs_segment_inflated(
                origin,
                half_seg_a,
                unit_dir,
                max_distance,
                seg_b0,
                seg_b1,
                r_a + r_b,
                r_b,
            )
        }
        PhysicsShape::Box { half_extents } => sweep_capsule_obb(
            origin,
            half_seg_a,
            r_a,
            unit_dir,
            max_distance,
            pos,
            q_target,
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
            sweep_capsule_trimesh(
                origin,
                half_seg_a,
                r_a,
                unit_dir,
                max_distance,
                bvh,
                *scale,
                pos,
                q_target,
            )
        }
    }
}

/// Exact TOI `(t, contact_on_b, normal_b_to_a)` of segment `[origin - half_seg_a, origin + half_seg_a]`
/// swept along `unit_dir` against stationary segment `[seg_b0, seg_b1]` with combined radius `r_sum`
/// and target surface radius `r_b`.
pub(crate) fn sweep_capsule_vs_segment_inflated(
    origin: Vec3,
    half_seg_a: Vec3,
    unit_dir: Vec3,
    max_t: f32,
    seg_b0: Vec3,
    seg_b1: Vec3,
    r_sum: f32,
    r_b: f32,
) -> Option<(f32, Vec3, Vec3)> {
    let seg_a0 = origin - half_seg_a;
    let seg_a1 = origin + half_seg_a;

    // 1. Check initial overlap at `t = 0`.
    let (_s0, _t0, ca0, cb0) = closest_points_segment_segment(seg_a0, seg_a1, seg_b0, seg_b1);
    let diff0 = ca0 - cb0;
    let d0_sq = diff0.length_squared();
    if d0_sq <= r_sum * r_sum {
        let n = if d0_sq > 1e-12 {
            diff0 / d0_sq.sqrt()
        } else {
            (-unit_dir).normalize_or(Vec3::Y)
        };
        return Some((0.0, cb0 + n * r_b, n));
    }

    let mid_b = 0.5 * (seg_b0 + seg_b1);
    let e_b = 0.5 * (seg_b1 - seg_b0);
    let e_a = half_seg_a;
    let rel_origin = origin - mid_b;

    let mut best_t = max_t;
    let mut best_hit: Option<(Vec3, Option<f32>)> = None;

    // 2. Two offset interior faces of Minkowski parallelogram `Q = { -e_a * s + e_b * v }`.
    let cross = e_a.cross(e_b);
    let cross_len_sq = cross.length_squared();
    if cross_len_sq > 1e-12 {
        let plane_n = cross / cross_len_sq.sqrt();
        for sign in [1.0_f32, -1.0_f32] {
            let face_n = plane_n * sign;
            let denom = unit_dir.dot(face_n);
            if denom >= -1e-8 {
                continue;
            }
            let t_plane = (r_sum - rel_origin.dot(face_n)) / denom;
            if t_plane >= 0.0 && t_plane <= best_t {
                let q = rel_origin + unit_dir * t_plane - face_n * r_sum;
                let s = -q.cross(e_b).dot(cross) / cross_len_sq;
                let v = e_a.cross(q).dot(cross) / cross_len_sq;
                if s.abs() <= 1.0 + 1e-5 && v.abs() <= 1.0 + 1e-5 {
                    best_t = t_plane;
                    best_hit = Some((face_n, Some(v.clamp(-1.0, 1.0))));
                }
            }
        }
    }

    // 3. Four perimeter edge capsules of `Q` (including all 4 corner spheres).
    let v00 = -e_a - e_b;
    let v01 = -e_a + e_b;
    let v11 = e_a + e_b;
    let v10 = e_a - e_b;
    for (p0, p1) in [(v00, v01), (v01, v11), (v11, v10), (v10, v00)] {
        if let Some((t_edge, n_edge)) =
            raycast_arbitrary_capsule(rel_origin, unit_dir, p0, p1, r_sum, best_t)
            && (best_hit.is_none() || t_edge < best_t)
        {
            best_t = t_edge;
            best_hit = Some((n_edge, None));
        }
    }

    let (n, plane_v) = best_hit?;
    let contact_b = if let Some(v) = plane_v {
        mid_b + e_b * v + n * r_b
    } else {
        let shift = unit_dir * best_t;
        let (_s, _t, _ca, cb) =
            closest_points_segment_segment(seg_a0 + shift, seg_a1 + shift, seg_b0, seg_b1);
        cb + n * r_b
    };
    Some((best_t, contact_b, n))
}

fn sweep_capsule_obb(
    origin: Vec3,
    half_seg_a: Vec3,
    r: f32,
    unit_dir: Vec3,
    max_distance: f32,
    box_pos: Vec3,
    box_rot: Quat,
    he: Vec3,
) -> Option<(f32, Vec3, Vec3)> {
    let inv_q = box_rot.conjugate();
    let lo = inv_q * (origin - box_pos);
    let l_half = inv_q * half_seg_a;
    let ld = inv_q * unit_dir;
    let lp0 = lo - l_half;
    let lp1 = lo + l_half;

    // 1. Initial overlap at `t = 0`: check existing narrowphase `collide_shapes` or segment-AABB distance.
    let (seg_pt, box_pt, d0_sq) = closest_segment_aabb_local(lp0, lp1, he);
    if d0_sq <= r * r {
        let local_n = if d0_sq > 1e-10 {
            (seg_pt - box_pt) / d0_sq.sqrt()
        } else {
            (-ld).normalize_or(Vec3::Y)
        };
        return Some((
            0.0,
            box_pos + box_rot * box_pt,
            (box_rot * local_n).normalize_or(-unit_dir),
        ));
    }

    let mut best_t = max_distance;
    let mut best: Option<(Vec3, Vec3)> = None;

    // 2. Endpoint spheres against the OBB (covers endpoint-vs-face, endpoint-vs-edge, endpoint-vs-corner).
    for end_world in [origin - half_seg_a, origin + half_seg_a] {
        if let Some((t_end, pt_end, n_end)) =
            sweep_sphere_obb(end_world, r, unit_dir, best_t, box_pos, box_rot, he)
            && (best.is_none() || t_end < best_t)
        {
            best_t = t_end;
            best = Some((pt_end, n_end));
        }
    }

    // 3. Cylindrical shaft against all 12 OBB edges in box-local space.
    let edges: [(Vec3, Vec3); 12] = [
        (
            Vec3::new(-he.x, -he.y, -he.z),
            Vec3::new(he.x, -he.y, -he.z),
        ),
        (Vec3::new(-he.x, -he.y, he.z), Vec3::new(he.x, -he.y, he.z)),
        (Vec3::new(-he.x, he.y, -he.z), Vec3::new(he.x, he.y, -he.z)),
        (Vec3::new(-he.x, he.y, he.z), Vec3::new(he.x, he.y, he.z)),
        (
            Vec3::new(-he.x, -he.y, -he.z),
            Vec3::new(-he.x, he.y, -he.z),
        ),
        (Vec3::new(-he.x, -he.y, he.z), Vec3::new(-he.x, he.y, he.z)),
        (Vec3::new(he.x, -he.y, -he.z), Vec3::new(he.x, he.y, -he.z)),
        (Vec3::new(he.x, -he.y, he.z), Vec3::new(he.x, he.y, he.z)),
        (
            Vec3::new(-he.x, -he.y, -he.z),
            Vec3::new(-he.x, -he.y, he.z),
        ),
        (Vec3::new(-he.x, he.y, -he.z), Vec3::new(-he.x, he.y, he.z)),
        (Vec3::new(he.x, -he.y, -he.z), Vec3::new(he.x, -he.y, he.z)),
        (Vec3::new(he.x, he.y, -he.z), Vec3::new(he.x, he.y, he.z)),
    ];
    for (ea, eb) in edges {
        if let Some((t_e, l_pt, l_n)) =
            sweep_capsule_vs_segment_inflated(lo, l_half, ld, best_t, ea, eb, r, 0.0)
            && (best.is_none() || t_e < best_t)
        {
            best_t = t_e;
            best = Some((
                box_pos + box_rot * l_pt,
                (box_rot * l_n).normalize_or(-unit_dir),
            ));
        }
    }

    best.map(|(pt, n)| (best_t, pt, n))
}

fn sweep_capsule_trimesh(
    origin: Vec3,
    half_seg_a: Vec3,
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
    let local_half_seg = inv.transform_vector3(half_seg_a).abs();
    let local_pad = local_half_seg
        + Vec3::new(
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

            if let Some((wt, wpt, wn)) = sweep_capsule_single_triangle(
                origin,
                half_seg_a,
                r,
                unit_dir,
                best_world_t,
                wa,
                wb,
                wc,
            ) {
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

pub(crate) fn sweep_capsule_single_triangle(
    origin: Vec3,
    half_seg_a: Vec3,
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
    let seg_a0 = origin - half_seg_a;
    let seg_a1 = origin + half_seg_a;

    // 1. Check initial overlap at `t = 0`.
    let (seg_pt, tri_pt, d0_sq) = closest_segment_triangle(seg_a0, seg_a1, wa, wb, wc, cross);
    if d0_sq <= r * r {
        let tri_n = cross.normalize();
        let n = if d0_sq > 1e-12 {
            (seg_pt - tri_pt) / d0_sq.sqrt()
        } else if tri_n.dot(unit_dir) <= 0.0 {
            tri_n
        } else {
            -tri_n
        };
        return Some((0.0, tri_pt, n));
    }

    let mut best_t = max_t;
    let mut best: Option<(Vec3, Vec3)> = None;

    // 2. Two endpoint spheres against the triangle (covers endpoint-vs-face, edge, vertex).
    for end_pt in [seg_a0, seg_a1] {
        if let Some((t_end, pt_end, n_end)) =
            sweep_sphere_single_triangle(end_pt, r, unit_dir, best_t, wa, wb, wc)
            && (best.is_none() || t_end < best_t)
        {
            best_t = t_end;
            best = Some((pt_end, n_end));
        }
    }

    // 3. Capsule shaft against all 3 triangle edges.
    for (ea, eb) in [(wa, wb), (wb, wc), (wc, wa)] {
        if let Some((t_e, pt_e, n_e)) =
            sweep_capsule_vs_segment_inflated(origin, half_seg_a, unit_dir, best_t, ea, eb, r, 0.0)
            && (best.is_none() || t_e < best_t)
        {
            best_t = t_e;
            best = Some((pt_e, n_e));
        }
    }

    best.map(|(pt, n)| (best_t, pt, n))
}

fn closest_segment_triangle(
    p0: Vec3,
    p1: Vec3,
    wa: Vec3,
    wb: Vec3,
    wc: Vec3,
    cross: Vec3,
) -> (Vec3, Vec3, f32) {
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

    let sd0 = (p0 - wa).dot(cross);
    let sd1 = (p1 - wa).dot(cross);
    if sd0 * sd1 <= 0.0 && (sd0 - sd1).abs() > 1e-10 {
        let t = (sd0 / (sd0 - sd1)).clamp(0.0, 1.0);
        let hit = p0 + (p1 - p0) * t;
        let q_hit = closest_point_on_triangle(hit, wa, wb, wc);
        if (hit - q_hit).length_squared() <= 1e-6 {
            best_d2 = 0.0;
            best_seg = hit;
            best_tri = hit;
        }
    }

    (best_seg, best_tri, best_d2)
}

fn closest_segment_aabb_local(p0: Vec3, p1: Vec3, he: Vec3) -> (Vec3, Vec3, f32) {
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
    let pt1 = p1;
    let cl1 = pt1.clamp(-he, he);
    if (pt1 - cl1).length_squared() < best_dist_sq {
        best_t = 1.0;
    }
    let seg_pt = p0 + d * best_t;
    let box_pt = seg_pt.clamp(-he, he);
    (seg_pt, box_pt, (seg_pt - box_pt).length_squared())
}
