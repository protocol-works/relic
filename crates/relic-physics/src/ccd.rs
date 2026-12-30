//! Continuous Collision Detection (CCD) time-of-impact solver combining exact closed-form
//! swept-sphere / swept-capsule queries with Core-Shape GJK Closest-Points + Bilgili/Catto
//! Conservative Advancement for translating and rotating convex shapes (`Sphere`, `Capsule`, `Box`)
//! against static, kinematic, and dynamic colliders (including concave `TriMesh`).

use glam::{Mat4, Quat, Vec3};
use relic_core::{Aabb, Ray, transform_aabb};

use crate::body::{PhysicsShape, RigidBodyId, normalize_quat_safe};
use crate::bvh::TriMeshBvh;
use crate::collide::collide_shapes;
use crate::query::capsule_sweep::sweep_capsule_single_triangle;
use crate::query::{
    safe_non_zero_scale, sweep_capsule_shape, sweep_sphere_shape, sweep_sphere_single_triangle,
};

mod gjk;

use gjk::{CoreConvex, GjkSeparation, gjk_distance};

const MAX_CA_ITERS: usize = 24;
/// Convergence gap (`0.5 mm`, well within `POSITION_SLOP = 5 mm`) for conservative advancement.
const CA_HIT_TOLERANCE: f32 = 5e-4;

/// Continuous time-of-impact hit between swept body `A` and target body `B`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct CcdToiHit {
    /// Normalized time of impact in `0.0..=1.0` within the substep slice `dt`.
    pub(crate) toi: f32,
    /// World-space contact point on target body `B` at `toi`.
    pub(crate) point: Vec3,
    /// Unit contact normal pointing from `A` toward `B` (`A -> B`, matching `ContactManifold::normal`).
    pub(crate) normal_a_to_b: Vec3,
}

/// Kinematic motion of a shape across a substep slice `dt`.
#[derive(Clone, Copy)]
pub(crate) struct SweptShape<'a> {
    pub(crate) shape: &'a PhysicsShape,
    pub(crate) bvh: Option<&'a TriMeshBvh>,
    pub(crate) start_pos: Vec3,
    pub(crate) start_rot: Quat,
    pub(crate) lin_vel: Vec3,
    pub(crate) ang_vel: Vec3,
    pub(crate) bound_radius: f32,
}

impl SweptShape<'_> {
    #[inline]
    pub(crate) fn pose_at(&self, t: f32, dt: f32) -> (Vec3, Quat) {
        let elapsed = t * dt;
        let pos = self.start_pos + self.lin_vel * elapsed;
        let w = self.ang_vel;
        let rot = if w.length_squared() <= 1e-12 {
            self.start_rot
        } else {
            let dq = Quat::from_xyzw(w.x, w.y, w.z, 0.0) * self.start_rot;
            normalize_quat_safe(self.start_rot + dq * (0.5 * elapsed))
        };
        (pos, rot)
    }

    /// World-space AABB enclosing both `t = 0` and `t = 1` poses (plus rotational sweep slack).
    pub(crate) fn swept_aabb(&self, dt: f32) -> Aabb {
        let a0 = self
            .shape
            .world_aabb_with_bvh(self.start_pos, self.start_rot, self.bvh);
        let (p1, r1) = self.pose_at(1.0, dt);
        let a1 = self.shape.world_aabb_with_bvh(p1, r1, self.bvh);
        let rot_pad = if self.ang_vel.length_squared() > 1e-10 {
            let theta = self.ang_vel.length() * dt;
            (0.5 * theta * self.bound_radius).min(self.bound_radius)
        } else {
            0.0
        };
        let pad = Vec3::splat(rot_pad + 2e-3);
        Aabb {
            min: a0.min.min(a1.min) - pad,
            max: a0.max.max(a1.max) + pad,
        }
    }
}

/// Computes continuous time of impact (`0.0 <= toi <= max_toi`) between dynamic CCD body `a` and
/// collider `b` over substep slice `dt`.
pub(crate) fn compute_ccd_toi(
    a: &SweptShape<'_>,
    b: &SweptShape<'_>,
    dt: f32,
    max_toi: f32,
) -> Option<CcdToiHit> {
    if dt <= 1e-8 || max_toi <= 0.0 {
        return None;
    }

    let a_rot_invariant =
        matches!(a.shape, PhysicsShape::Sphere { .. }) || a.ang_vel.length_squared() <= 1e-10;
    let b_rot_invariant =
        matches!(b.shape, PhysicsShape::Sphere { .. }) || b.ang_vel.length_squared() <= 1e-10;

    // Fast exact closed-form sweep for pure translational Sphere/Capsule against convex primitives
    // and TriMeshes (skipping non-approaching t=0 floor triangles inside TriMeshes).
    if a_rot_invariant && b_rot_invariant {
        let rel_vel = a.lin_vel - b.lin_vel;
        let rel_disp = rel_vel * dt;
        let total_dist = rel_disp.length();
        if total_dist <= 1e-6 {
            return None;
        }
        let unit_dir = rel_disp / total_dist;
        let limit_dist = total_dist * max_toi;

        if let PhysicsShape::TriMesh { mesh, scale } = b.shape {
            if matches!(
                a.shape,
                PhysicsShape::Sphere { .. } | PhysicsShape::Capsule { .. }
            ) {
                let owned_bvh;
                let bvh = match b.bvh {
                    Some(cached) => cached,
                    None => {
                        owned_bvh = TriMeshBvh::from_mesh(mesh);
                        &owned_bvh
                    }
                };
                return sweep_convex_vs_trimesh_ccd(
                    a, b, bvh, *scale, unit_dir, total_dist, limit_dist, dt, max_toi,
                );
            }
        } else {
            match a.shape {
                PhysicsShape::Sphere { radius } => {
                    let (dist, pt_rel, n_b_to_a) = sweep_sphere_shape(
                        a.start_pos,
                        radius.abs(),
                        unit_dir,
                        limit_dist,
                        b.shape,
                        b.start_pos,
                        b.start_rot,
                        b.bvh,
                        None,
                    )?;
                    if dist <= 1e-6 {
                        return (rel_vel.dot(-n_b_to_a) > 1e-3).then(|| CcdToiHit {
                            toi: 0.0,
                            point: pt_rel,
                            normal_a_to_b: -n_b_to_a,
                        });
                    }
                    let toi = (dist / total_dist).clamp(0.0, max_toi);
                    return Some(CcdToiHit {
                        toi,
                        point: pt_rel + b.lin_vel * (toi * dt),
                        normal_a_to_b: -n_b_to_a,
                    });
                }
                PhysicsShape::Capsule {
                    radius,
                    half_height,
                } => {
                    let (dist, pt_rel, n_b_to_a) = sweep_capsule_shape(
                        a.start_pos,
                        a.start_rot,
                        radius.abs(),
                        half_height.abs(),
                        unit_dir,
                        limit_dist,
                        b.shape,
                        b.start_pos,
                        b.start_rot,
                        b.bvh,
                        None,
                    )?;
                    if dist <= 1e-6 {
                        return (rel_vel.dot(-n_b_to_a) > 1e-3).then(|| CcdToiHit {
                            toi: 0.0,
                            point: pt_rel,
                            normal_a_to_b: -n_b_to_a,
                        });
                    }
                    let toi = (dist / total_dist).clamp(0.0, max_toi);
                    return Some(CcdToiHit {
                        toi,
                        point: pt_rel + b.lin_vel * (toi * dt),
                        normal_a_to_b: -n_b_to_a,
                    });
                }
                _ => {}
            }
        }
    }

    match b.shape {
        PhysicsShape::TriMesh { mesh, scale } => {
            let owned_bvh;
            let bvh = match b.bvh {
                Some(cached) => cached,
                None => {
                    owned_bvh = TriMeshBvh::from_mesh(mesh);
                    &owned_bvh
                }
            };
            conservative_advance_vs_trimesh(a, b, bvh, *scale, dt, max_toi)
        }
        _ => conservative_advance_convex_pair(a, b, dt, max_toi),
    }
}

fn sweep_convex_vs_trimesh_ccd(
    a: &SweptShape<'_>,
    mesh_body: &SweptShape<'_>,
    bvh: &TriMeshBvh,
    scale: Vec3,
    unit_dir: Vec3,
    total_dist: f32,
    limit_dist: f32,
    dt: f32,
    max_toi: f32,
) -> Option<CcdToiHit> {
    if bvh.is_empty() {
        return None;
    }
    let safe_scale = safe_non_zero_scale(scale);
    let q_mesh = normalize_quat_safe(mesh_body.start_rot);
    let world = Mat4::from_scale_rotation_translation(safe_scale, q_mesh, mesh_body.start_pos);
    if world.determinant().abs() <= 1e-12 {
        return None;
    }
    let inv = world.inverse();
    let local_origin = inv.transform_point3(a.start_pos);
    let local_dir_raw = inv.transform_vector3(unit_dir);
    let dir_scale = local_dir_raw.length();
    if dir_scale <= 1e-12 {
        return None;
    }
    let local_ray = Ray {
        origin: local_origin,
        dir: local_dir_raw / dir_scale,
    };
    let (r, half_seg) = match a.shape {
        PhysicsShape::Sphere { radius } => (radius.abs(), Vec3::ZERO),
        PhysicsShape::Capsule {
            radius,
            half_height,
        } => {
            let qa = normalize_quat_safe(a.start_rot);
            (radius.abs(), (qa * Vec3::Y) * half_height.abs())
        }
        _ => return None,
    };
    let local_pad = inv.transform_vector3(half_seg).abs()
        + Vec3::new(
            r / safe_scale.x.abs(),
            r / safe_scale.y.abs(),
            r / safe_scale.z.abs(),
        );
    let flip_winding = safe_scale.x * safe_scale.y * safe_scale.z < 0.0;
    let rel_vel = a.lin_vel - mesh_body.lin_vel;

    let mut best_dist = limit_dist;
    let mut best_hit: Option<(u32, Vec3, Vec3)> = None;

    bvh.traverse_ray_padded(
        &local_ray,
        local_pad,
        limit_dist * dir_scale,
        |tri, _cur_local_best| {
            let pm = mesh_body.start_pos;
            let wa = pm + q_mesh * (tri.a * safe_scale);
            let (wb, wc) = if flip_winding {
                (
                    pm + q_mesh * (tri.c * safe_scale),
                    pm + q_mesh * (tri.b * safe_scale),
                )
            } else {
                (
                    pm + q_mesh * (tri.b * safe_scale),
                    pm + q_mesh * (tri.c * safe_scale),
                )
            };
            let hit = if half_seg == Vec3::ZERO {
                sweep_sphere_single_triangle(a.start_pos, r, unit_dir, best_dist, wa, wb, wc)
            } else {
                sweep_capsule_single_triangle(
                    a.start_pos,
                    half_seg,
                    r,
                    unit_dir,
                    best_dist,
                    wa,
                    wb,
                    wc,
                )
            };
            if let Some((wt, wpt, n_b_to_a)) = hit {
                let n_a_to_b = -n_b_to_a;
                // Skip non-approaching t=0 resting floor triangles so upcoming walls aren't masked!
                if wt <= 1e-6 && rel_vel.dot(n_a_to_b) <= 1e-3 {
                    return best_dist * dir_scale;
                }
                let wins = match best_hit {
                    None => true,
                    Some((best_face, ..)) => {
                        wt < best_dist || (wt <= best_dist && tri.face_index < best_face)
                    }
                };
                if wins {
                    best_dist = wt;
                    best_hit = Some((tri.face_index, wpt, n_a_to_b));
                }
            }
            best_dist * dir_scale
        },
    );

    best_hit.map(|(_face, pt_rel, normal_a_to_b)| {
        let toi = (best_dist / total_dist).clamp(0.0, max_toi);
        CcdToiHit {
            toi,
            point: pt_rel + mesh_body.lin_vel * (toi * dt),
            normal_a_to_b,
        }
    })
}

fn conservative_advance_convex_pair(
    a: &SweptShape<'_>,
    b: &SweptShape<'_>,
    dt: f32,
    max_toi: f32,
) -> Option<CcdToiHit> {
    let ang_speed_bound = a.ang_vel.length() * a.bound_radius + b.ang_vel.length() * b.bound_radius;
    let rel_lin = a.lin_vel - b.lin_vel;
    if rel_lin.length_squared() <= 1e-12 && ang_speed_bound <= 1e-7 {
        return None;
    }

    let mut t = 0.0_f32;
    let mut last_witness: Option<(Vec3, Vec3)> = None;

    for iter in 0..MAX_CA_ITERS {
        let (pa, qa) = a.pose_at(t, dt);
        let (pb, qb) = b.pose_at(t, dt);
        let core_a = CoreConvex::from_shape(a.shape, pa, qa)?;
        let core_b = CoreConvex::from_shape(b.shape, pb, qb)?;

        match gjk_distance(&core_a, &core_b) {
            GjkSeparation::Overlapping => {
                if iter == 0 {
                    // Already touching/overlapping at `t = 0`: check exact narrowphase manifold to
                    // see if `a` is still actively approaching `b` (e.g. a rotated Box slapping its
                    // second corner into a thin wall right after its first corner hit).
                    let manifolds = collide_shapes(
                        RigidBodyId::SENTINEL,
                        a.shape,
                        pa,
                        qa,
                        RigidBodyId::SENTINEL,
                        b.shape,
                        pb,
                        qb,
                    );
                    for m in &manifolds {
                        for pt in &m.points {
                            let ra = pt.world_a - pa;
                            let rb = pt.world_b - pb;
                            let va = a.lin_vel + a.ang_vel.cross(ra);
                            let vb = b.lin_vel + b.ang_vel.cross(rb);
                            if (va - vb).dot(m.normal) > 1e-3 || rel_lin.dot(m.normal) > 1e-3 {
                                return Some(CcdToiHit {
                                    toi: 0.0,
                                    point: pt.world_b,
                                    normal_a_to_b: m.normal,
                                });
                            }
                        }
                    }
                    return None;
                }
                let (point, normal_a_to_b) =
                    last_witness.unwrap_or((0.5 * (pa + pb), rel_lin.normalize_or(Vec3::Y)));
                return Some(CcdToiHit {
                    toi: t,
                    point,
                    normal_a_to_b,
                });
            }
            GjkSeparation::Separated {
                gap,
                normal_a_to_b,
                point_b,
            } => {
                last_witness = Some((point_b, normal_a_to_b));
                let v_close = rel_lin.dot(normal_a_to_b) + ang_speed_bound;
                if gap <= CA_HIT_TOLERANCE && (iter > 0 || rel_lin.dot(normal_a_to_b) > 1e-3) {
                    return Some(CcdToiHit {
                        toi: t,
                        point: point_b,
                        normal_a_to_b,
                    });
                }
                if v_close <= 1e-6 {
                    return None;
                }
                t += (gap / v_close) / dt;
                if t > max_toi {
                    return None;
                }
            }
        }
    }
    None
}

fn conservative_advance_vs_trimesh(
    a: &SweptShape<'_>,
    mesh_body: &SweptShape<'_>,
    bvh: &TriMeshBvh,
    scale: Vec3,
    dt: f32,
    max_toi: f32,
) -> Option<CcdToiHit> {
    if bvh.is_empty() {
        return None;
    }
    let safe_scale = safe_non_zero_scale(scale);
    let flip_winding = safe_scale.x * safe_scale.y * safe_scale.z < 0.0;

    let mut rel_a = *a;
    rel_a.lin_vel -= mesh_body.lin_vel;
    let swept_world = rel_a.swept_aabb(dt * max_toi);
    let q_mesh = normalize_quat_safe(mesh_body.start_rot);
    let mesh_world = Mat4::from_scale_rotation_translation(safe_scale, q_mesh, mesh_body.start_pos);
    if mesh_world.determinant().abs() <= 1e-12 {
        return None;
    }
    let query_local = transform_aabb(swept_world, mesh_world.inverse());

    let ang_speed_bound =
        a.ang_vel.length() * a.bound_radius + mesh_body.ang_vel.length() * mesh_body.bound_radius;
    let rel_lin = a.lin_vel - mesh_body.lin_vel;

    let mut best_toi = max_toi;
    let mut best_hit: Option<CcdToiHit> = None;

    bvh.query_aabb(&query_local, |tri| {
        let mut t = 0.0_f32;
        let mut last_witness: Option<(Vec3, Vec3)> = None;
        for iter in 0..MAX_CA_ITERS {
            let (pa, qa) = a.pose_at(t, dt);
            let (pm, qm) = mesh_body.pose_at(t, dt);
            let Some(core_a) = CoreConvex::from_shape(a.shape, pa, qa) else {
                return;
            };
            let wa = pm + qm * (tri.a * safe_scale);
            let (wb, wc) = if flip_winding {
                (
                    pm + qm * (tri.c * safe_scale),
                    pm + qm * (tri.b * safe_scale),
                )
            } else {
                (
                    pm + qm * (tri.b * safe_scale),
                    pm + qm * (tri.c * safe_scale),
                )
            };
            let core_tri = CoreConvex::Triangle {
                a: wa,
                b: wb,
                c: wc,
            };

            match gjk_distance(&core_a, &core_tri) {
                GjkSeparation::Overlapping => {
                    if iter > 0 && t <= best_toi {
                        best_toi = t;
                        let tri_n = (wb - wa).cross(wc - wa).normalize_or(Vec3::Y);
                        let fallback_n = if tri_n.dot(rel_lin) <= 0.0 {
                            -tri_n
                        } else {
                            tri_n
                        };
                        let (point, normal_a_to_b) =
                            last_witness.unwrap_or(((wa + wb + wc) * (1.0 / 3.0), fallback_n));
                        best_hit = Some(CcdToiHit {
                            toi: t,
                            point,
                            normal_a_to_b,
                        });
                    }
                    break;
                }
                GjkSeparation::Separated {
                    gap,
                    normal_a_to_b,
                    point_b,
                } => {
                    last_witness = Some((point_b, normal_a_to_b));
                    let v_close = rel_lin.dot(normal_a_to_b) + ang_speed_bound;
                    if gap <= CA_HIT_TOLERANCE && (iter > 0 || rel_lin.dot(normal_a_to_b) > 1e-3) {
                        if t < best_toi || best_hit.is_none() {
                            best_toi = t;
                            best_hit = Some(CcdToiHit {
                                toi: t,
                                point: point_b,
                                normal_a_to_b,
                            });
                        }
                        break;
                    }
                    if v_close <= 1e-6 {
                        break;
                    }
                    t += (gap / v_close) / dt;
                    if t > best_toi {
                        break;
                    }
                }
            }
        }
    });

    best_hit
}
