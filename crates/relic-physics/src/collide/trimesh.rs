//! Exact narrowphase contact generation for convex shapes (`Sphere`, `Capsule`, `Box`) against
//! BVH-accelerated concave [`TriMeshBvh`] triangle meshes, with normal clustering and 4-point
//! manifold reduction.

use glam::{Mat3, Mat4, Quat, Vec3};
use relic_core::{Aabb, transform_aabb};

use super::{
    ContactManifold, MAX_NORMAL_CLUSTERS, TriContactScratch, WorldContactCandidate,
    clip_polygon_into, closest_points_segment_segment, flip_manifold_in_place,
    reduce_candidates_to_manifold,
};
use crate::body::{PhysicsShape, RigidBodyId};
use crate::bvh::{TriMeshBvh, TriPrecomp};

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
    pub(super) normal: Vec3,
    pub(super) world_convex: Vec3,
    pub(super) world_tri: Vec3,
    pub(super) penetration: f32,
}

#[derive(Clone, Copy)]
pub(super) struct ConvexPose<'a> {
    pub(super) id: RigidBodyId,
    pub(super) shape: &'a PhysicsShape,
    pub(super) pos: Vec3,
    pub(super) rot: Quat,
    pub(super) world_aabb: Option<Aabb>,
}

#[derive(Clone, Copy)]
pub(super) struct TriMeshPose<'a> {
    pub(super) id: RigidBodyId,
    pub(super) bvh: &'a TriMeshBvh,
    pub(super) scale: Vec3,
    pub(super) pos: Vec3,
    pub(super) rot: Quat,
}

#[inline]
fn world_tri_vertices(
    tri: crate::bvh::CachedTriangle,
    mesh_pos: Vec3,
    mesh_rot: Quat,
    safe_scale: Vec3,
    identity_rot_unit_scale: bool,
    flip_winding: bool,
) -> (Vec3, Vec3, Vec3) {
    if identity_rot_unit_scale {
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
    }
}

pub(super) fn collide_convex_trimesh(
    convex: ConvexPose<'_>,
    trimesh: TriMeshPose<'_>,
    mesh_is_a: bool,
    out: &mut Vec<ContactManifold>,
    scratch: &mut TriContactScratch,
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

    let raw_contacts = &mut scratch.raw_contacts;
    raw_contacts.clear();

    match convex_shape {
        PhysicsShape::Sphere { radius } => {
            let r = radius.abs();
            let r_sq_padded = (r * r) * 1.0005 + 1e-8;
            bvh.query_aabb_with_meta(&query_local_aabb, |tri, meta: TriPrecomp| {
                if identity_rot_unit_scale && meta.cross_len_sq > 1e-12 {
                    let pd = (convex_pos - (mesh_pos + tri.a)).dot(meta.cross);
                    if pd * pd > r_sq_padded * meta.cross_len_sq {
                        return;
                    }
                }
                let (wa, wb, wc) = world_tri_vertices(
                    tri,
                    mesh_pos,
                    mesh_rot,
                    safe_scale,
                    identity_rot_unit_scale,
                    flip_winding,
                );
                collide_sphere_triangle(convex_pos, r, wa, wb, wc, raw_contacts);
            });
        }
        PhysicsShape::Capsule {
            radius,
            half_height,
        } => {
            let r = radius.abs();
            let hh = half_height.abs();
            let r_sq_padded = (r * r) * 1.0005 + 1e-8;
            let mut seg_cache: Option<(Vec3, Vec3)> = None;
            bvh.query_aabb_with_meta(&query_local_aabb, |tri, meta: TriPrecomp| {
                let (p0, p1) = *seg_cache.get_or_insert_with(|| {
                    let off = (convex_rot * Vec3::Y) * hh;
                    (convex_pos - off, convex_pos + off)
                });
                if identity_rot_unit_scale && meta.cross_len_sq > 1e-12 {
                    let wa_approx = mesh_pos + tri.a;
                    if hh <= 1e-6 {
                        let pd = (convex_pos - wa_approx).dot(meta.cross);
                        if pd * pd > r_sq_padded * meta.cross_len_sq {
                            return;
                        }
                    } else {
                        let sd0 = (p0 - wa_approx).dot(meta.cross);
                        let sd1 = (p1 - wa_approx).dot(meta.cross);
                        if sd0 * sd1 > 0.0 {
                            let min_abs = sd0.abs().min(sd1.abs());
                            if min_abs * min_abs > r_sq_padded * meta.cross_len_sq {
                                return;
                            }
                        }
                    }
                }
                let (wa, wb, wc) = world_tri_vertices(
                    tri,
                    mesh_pos,
                    mesh_rot,
                    safe_scale,
                    identity_rot_unit_scale,
                    flip_winding,
                );
                collide_capsule_triangle(convex_pos, p0, p1, r, hh, wa, wb, wc, raw_contacts);
            });
        }
        PhysicsShape::Box { half_extents } => {
            let he = half_extents.abs();
            let mut box_cache: Option<([Vec3; 3], Quat)> = None;
            bvh.query_aabb_with_meta(&query_local_aabb, |tri, meta: TriPrecomp| {
                let (axes, inv_rot) = *box_cache.get_or_insert_with(|| {
                    let m = Mat3::from_quat(convex_rot);
                    ([m.x_axis, m.y_axis, m.z_axis], convex_rot.conjugate())
                });
                if identity_rot_unit_scale && meta.cross_len_sq > 1e-12 {
                    let r_box_u = he.x * axes[0].dot(meta.cross).abs()
                        + he.y * axes[1].dot(meta.cross).abs()
                        + he.z * axes[2].dot(meta.cross).abs();
                    let dist_u = ((mesh_pos + tri.a) - convex_pos).dot(meta.cross).abs();
                    if dist_u > r_box_u * 1.0005 + 1e-5 {
                        return;
                    }
                }
                let (wa, wb, wc) = world_tri_vertices(
                    tri,
                    mesh_pos,
                    mesh_rot,
                    safe_scale,
                    identity_rot_unit_scale,
                    flip_winding,
                );
                collide_box_triangle(
                    convex_pos,
                    convex_rot,
                    inv_rot,
                    he,
                    wa,
                    wb,
                    wc,
                    raw_contacts,
                );
            });
        }
        PhysicsShape::TriMesh { .. } => return,
    }

    if raw_contacts.is_empty() {
        return;
    }

    // Cluster contacts by similar normal (`dot > 0.94`) so flat/gently curved triangle seams merge
    // without double-impulse bumps while concave bowl walls emit independent constraining normals!
    let mut cluster_normals = [Vec3::ZERO; MAX_NORMAL_CLUSTERS];
    let mut cluster_count = 0_usize;

    // Process deeper contacts first so cluster representative normals anchor to primary hits.
    raw_contacts.sort_by(|a, b| b.penetration.total_cmp(&a.penetration));

    for &rc in raw_contacts.iter() {
        let cand = WorldContactCandidate {
            world_a: rc.world_convex,
            world_b: rc.world_tri,
            penetration: rc.penetration.max(0.0),
        };

        let mut matched_cluster = None;
        for (ci, &cn) in cluster_normals[..cluster_count].iter().enumerate() {
            if cn.dot(rc.normal) > 0.94 {
                matched_cluster = Some(ci);
                break;
            }
        }

        if let Some(ci) = matched_cluster {
            let pts = &mut scratch.clusters[ci];
            if let Some(existing) = pts
                .iter_mut()
                .find(|p| p.world_b.distance_squared(cand.world_b) < 1e-4)
            {
                if cand.penetration > existing.penetration {
                    *existing = cand;
                }
            } else {
                pts.push(cand);
            }
        } else if cluster_count < MAX_NORMAL_CLUSTERS {
            cluster_normals[cluster_count] = rc.normal;
            let pts = &mut scratch.clusters[cluster_count];
            pts.clear();
            pts.push(cand);
            cluster_count += 1;
        }
    }

    for (ci, &cluster_normal) in cluster_normals[..cluster_count].iter().enumerate() {
        let reduced = reduce_candidates_to_manifold(
            &mut scratch.clusters[ci],
            cluster_normal,
            convex_pos,
            convex_rot,
            mesh_pos,
            mesh_rot,
        );
        let mut manifold = ContactManifold {
            body_a: convex_id,
            body_b: mesh_id,
            normal: cluster_normal,
            points: reduced,
        };
        if mesh_is_a {
            flip_manifold_in_place(&mut manifold);
        }
        out.push(manifold);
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
    let cross_len_sq = cross.length_squared();
    if cross_len_sq <= 1e-12 {
        return;
    }
    let plane_dot = (center - wa).dot(cross);
    if plane_dot * plane_dot > (radius * radius) * cross_len_sq * 1.0005 + 1e-8 {
        return;
    }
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
    } else {
        let tri_n = cross.normalize();
        if tri_n.dot(center - wa) >= 0.0 {
            tri_n
        } else {
            -tri_n
        }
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
    p0: Vec3,
    p1: Vec3,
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
    let cross_len_sq = cross.length_squared();
    if cross_len_sq <= 1e-12 {
        return;
    }
    let u_sd0 = (p0 - wa).dot(cross);
    let u_sd1 = (p1 - wa).dot(cross);
    if u_sd0 * u_sd1 > 0.0 {
        let min_abs = u_sd0.abs().min(u_sd1.abs());
        if min_abs * min_abs > (radius * radius) * cross_len_sq * 1.0005 + 1e-8 {
            return;
        }
    }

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

    let mut tri_n_opt = None;
    // Check segment piercing the triangle interior.
    if u_sd0 * u_sd1 <= 0.0 {
        let tri_n = cross.normalize();
        tri_n_opt = Some(tri_n);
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
    }

    if best_d2 > radius * radius {
        return;
    }

    let dist = best_d2.sqrt();
    let diff = best_seg - best_tri;
    let n_tri_to_cap = if dist > 1e-6 {
        diff / dist
    } else {
        let tri_n = tri_n_opt.unwrap_or_else(|| cross.normalize());
        if tri_n.dot(pos - wa) >= 0.0 {
            tri_n
        } else {
            -tri_n
        }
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
    inv_q: Quat,
    he: Vec3,
    wa: Vec3,
    wb: Vec3,
    wc: Vec3,
    out: &mut Vec<RawTriContact>,
) {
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

    let test_axis =
        |axis: Vec3, bias: f32, best_overlap: &mut f32, best_local_n: &mut Vec3| -> bool {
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
            if ov * bias < *best_overlap {
                *best_overlap = ov;
                *best_local_n = cand_n;
            }
            true
        };

    // 1. Triangle face normal (slight preference so sliding along triangulated surfaces stays smooth).
    if !test_axis(tri_n, 0.96, &mut best_overlap, &mut best_local_n) {
        return;
    }
    // 2. 3 Box face normals.
    for ax in [Vec3::X, Vec3::Y, Vec3::Z] {
        if !test_axis(ax, 0.98, &mut best_overlap, &mut best_local_n) {
            return;
        }
    }
    // 3. 9 Box-edge x Triangle-edge cross axes, with unnormalized separation & overlap bounds
    //    skipping `sqrt` + `div` whenever an axis neither separates nor can beat `best_overlap`.
    for bax in [Vec3::X, Vec3::Y, Vec3::Z] {
        for edge in [e0, e1, e2] {
            let cross = bax.cross(edge);
            let len_sq = cross.length_squared();
            if len_sq <= 1e-8 {
                continue;
            }
            let r_box_u = he.x * cross.x.abs() + he.y * cross.y.abs() + he.z * cross.z.abs();
            let p0 = ta.dot(cross);
            let p1 = tb.dot(cross);
            let p2 = tc.dot(cross);
            let t_min = p0.min(p1).min(p2);
            let t_max = p0.max(p1).max(p2);
            let slack = r_box_u * 1e-4 + 1e-6;
            if t_min > r_box_u + slack || t_max < -(r_box_u + slack) {
                return;
            }
            if t_min + slack < r_box_u && t_max - slack > -r_box_u {
                let ov_u = (r_box_u - t_min).min(t_max + r_box_u);
                if ov_u > 0.0
                    && best_overlap.is_finite()
                    && ov_u * ov_u > (best_overlap * best_overlap) * len_sq * 1.002
                {
                    continue;
                }
            }
            if !test_axis(
                cross / len_sq.sqrt(),
                1.0,
                &mut best_overlap,
                &mut best_local_n,
            ) {
                return;
            }
        }
    }

    let world_n = (box_rot * best_local_n).normalize_or(Vec3::NEG_Y);

    // Ping-pong clip triangle `(ta, tb, tc)` against the 6 planes of `[-he, +he]`.
    let mut poly_a = [Vec3::ZERO; 16];
    let mut poly_b = [Vec3::ZERO; 16];
    poly_a[0] = ta;
    poly_a[1] = tb;
    poly_a[2] = tc;
    let mut poly_len = 3_usize;
    for (step, (plane_n, limit)) in [
        (Vec3::X, he.x),
        (Vec3::NEG_X, he.x),
        (Vec3::Y, he.y),
        (Vec3::NEG_Y, he.y),
        (Vec3::Z, he.z),
        (Vec3::NEG_Z, he.z),
    ]
    .into_iter()
    .enumerate()
    {
        poly_len = if step % 2 == 0 {
            clip_polygon_into(&poly_a, poly_len, &mut poly_b, Vec3::ZERO, plane_n, limit)
        } else {
            clip_polygon_into(&poly_b, poly_len, &mut poly_a, Vec3::ZERO, plane_n, limit)
        };
        if poly_len == 0 {
            break;
        }
    }

    if poly_len > 0 {
        let box_support =
            he.x * best_local_n.x.abs() + he.y * best_local_n.y.abs() + he.z * best_local_n.z.abs();
        for &p_tri_local in &poly_a[..poly_len] {
            // Penetration of box support plane along `best_local_n` past `p_tri_local`.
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
