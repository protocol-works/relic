//! Rays vs. spheres, axis-aligned and oriented boxes, finite quads, exact Möller–Trumbore
//! triangle meshes, and tagged prioritized collider sets ([`Raycaster`]).

use std::f32::consts::{PI, TAU};
use std::sync::Arc;

use glam::{IVec3, Mat4, Vec2, Vec3};

use crate::camera::Ray;
use crate::geometry::MeshData;
use crate::scene::NodeId;

/// An axis-aligned bounding box.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Aabb {
    /// Minimum corner.
    pub min: Vec3,
    /// Maximum corner.
    pub max: Vec3,
}

impl Aabb {
    /// Creates a box from its corners (components are re-ordered as needed).
    pub fn new(a: Vec3, b: Vec3) -> Self {
        Self {
            min: a.min(b),
            max: a.max(b),
        }
    }

    /// Creates a box from a center and half extents.
    pub fn from_center_half(center: Vec3, half: Vec3) -> Self {
        Self::new(center - half, center + half)
    }

    /// Box center.
    pub fn center(&self) -> Vec3 {
        (self.min + self.max) * 0.5
    }

    /// Box half extents (`(max - min) * 0.5`).
    pub fn half_extents(&self) -> Vec3 {
        (self.max - self.min) * 0.5
    }

    /// Full box dimensions (`max - min`).
    pub fn size(&self) -> Vec3 {
        self.max - self.min
    }

    /// Whether `point` lies inside or on the boundary of the box.
    pub fn contains(&self, point: Vec3) -> bool {
        point.cmpge(self.min).all() && point.cmple(self.max).all()
    }
}

/// Where a ray entered an [`Aabb`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AabbHit {
    /// Distance along the ray (`0` when the origin is inside the box).
    pub t: f32,
    /// Outward normal of the face that was entered (zero when the origin is inside).
    pub normal: IVec3,
}

/// Exact triangle intersection result from [`MeshData::raycast`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TriangleHit {
    /// Distance along the queried [`Ray`] (`>= 0.0`).
    pub distance: f32,
    /// Intersection point in the queried ray's coordinate space.
    pub point: Vec3,
    /// Unit surface normal facing the incoming ray.
    pub normal: Vec3,
    /// Barycentrically interpolated texture coordinates.
    pub uv: Vec2,
    /// Barycentric weights `(w, u, v)` (`w = 1 - u - v`) for triangle vertices `(a, b, c)`.
    pub barycentric: Vec3,
    /// Zero-based triangle index (`indices[face_index * 3 .. face_index * 3 + 3]`).
    pub face_index: usize,
}

/// Precomputed local-space ray and inverse-transpose normal basis for an affine (or general)
/// `local -> world` transform `world`.
///
/// Avoids full `4×4` projective [`Mat4::determinant`] + [`Mat4::inverse`] + [`Mat4::transpose`]
/// when `world` is a standard `3×4` affine transform (`[x.w, y.w, z.w, w.w] == [0, 0, 0, 1]`).
pub(crate) struct InverseWorldRay {
    pub(crate) local_origin: Vec3,
    pub(crate) local_dir_unnorm: Vec3,
    normal_col0: Vec3,
    normal_col1: Vec3,
    normal_col2: Vec3,
    pub(crate) det_negative: bool,
    max_param_t: f32,
}

impl InverseWorldRay {
    #[inline]
    pub(crate) fn new(ray: &Ray, world: Mat4, max_world_dist: f32) -> Option<Self> {
        let dir_len_sq = ray.dir.length_squared();
        if dir_len_sq < 1e-12 {
            return None;
        }
        let max_param_t = if !max_world_dist.is_finite() {
            f32::INFINITY
        } else if (dir_len_sq - 1.0).abs() <= 1e-5 {
            max_world_dist
        } else {
            max_world_dist / dir_len_sq
        };

        let is_affine = world.x_axis.w == 0.0
            && world.y_axis.w == 0.0
            && world.z_axis.w == 0.0
            && world.w_axis.w.to_bits() == 1.0_f32.to_bits();
        if is_affine {
            let c0 = world.x_axis.truncate();
            let c1 = world.y_axis.truncate();
            let c2 = world.z_axis.truncate();
            let r0 = c1.cross(c2);
            let det = c0.dot(r0);
            if !det.is_finite() || det.abs() <= 1e-12 {
                return None;
            }
            let r1 = c2.cross(c0);
            let r2 = c0.cross(c1);
            let inv_det = 1.0 / det;
            let n0 = r0 * inv_det;
            let n1 = r1 * inv_det;
            let n2 = r2 * inv_det;
            let rel = ray.origin - world.w_axis.truncate();
            let local_origin = Vec3::new(n0.dot(rel), n1.dot(rel), n2.dot(rel));
            let local_dir_unnorm = Vec3::new(n0.dot(ray.dir), n1.dot(ray.dir), n2.dot(ray.dir));
            if local_dir_unnorm.length_squared() <= 1e-24 {
                return None;
            }
            return Some(Self {
                local_origin,
                local_dir_unnorm,
                normal_col0: n0,
                normal_col1: n1,
                normal_col2: n2,
                det_negative: det < 0.0,
                max_param_t,
            });
        }

        let det = world.determinant();
        if !det.is_finite() || det.abs() <= 1e-12 {
            return None;
        }
        let inv = world.inverse();
        let local_origin = inv.transform_point3(ray.origin);
        let local_dir_unnorm = inv.transform_vector3(ray.dir);
        if local_dir_unnorm.length_squared() <= 1e-24 {
            return None;
        }
        let inv_t = inv.transpose();
        Some(Self {
            local_origin,
            local_dir_unnorm,
            normal_col0: inv_t.x_axis.truncate(),
            normal_col1: inv_t.y_axis.truncate(),
            normal_col2: inv_t.z_axis.truncate(),
            det_negative: det < 0.0,
            max_param_t,
        })
    }

    #[inline]
    pub(crate) fn world_normal(&self, local_n: Vec3, ray_dir: Vec3) -> Vec3 {
        let mut n = (self.normal_col0 * local_n.x
            + self.normal_col1 * local_n.y
            + self.normal_col2 * local_n.z)
            .normalize_or(Vec3::Y);
        if n.dot(ray_dir) > 0.0 {
            n = -n;
        }
        n
    }

    /// Tests whether `(local_origin, local_dir_unnorm)` pierces `local_aabb` within `max_world_dist`
    /// without normalizing `local_dir_unnorm` (`0` `sqrt` calls).
    #[inline]
    pub(crate) fn pierces_aabb(&self, local_aabb: &Aabb) -> bool {
        let d = self.local_dir_unnorm;
        if !d.abs().cmplt(Vec3::splat(1e-12)).any() {
            let inv_d = Vec3::ONE / d;
            let t0 = (local_aabb.min - self.local_origin) * inv_d;
            let t1 = (local_aabb.max - self.local_origin) * inv_d;
            let t_enter = t0.min(t1).max_element().max(0.0);
            let t_exit = t0.max(t1).min_element();
            return t_enter <= t_exit && t_enter <= self.max_param_t;
        }
        self.raycast_aabb_param(local_aabb).is_some()
    }

    /// Slab-test intersection of `(local_origin, local_dir_unnorm)` with `local_aabb` bounded by
    /// `max_param_t`, returning `(t_param, entered_face_normal)`.
    #[inline]
    pub(crate) fn raycast_aabb_param(&self, local_aabb: &Aabb) -> Option<(f32, IVec3)> {
        let d = self.local_dir_unnorm;
        if !d.abs().cmplt(Vec3::splat(1e-12)).any() {
            let inv_d = Vec3::ONE / d;
            let t0 = (local_aabb.min - self.local_origin) * inv_d;
            let t1 = (local_aabb.max - self.local_origin) * inv_d;
            let near = t0.min(t1);
            let far = t0.max(t1);
            let raw_enter = near.max_element();
            let t_enter = raw_enter.max(0.0);
            let t_exit = far.min_element();
            if t_enter > t_exit || t_enter > self.max_param_t {
                return None;
            }
            let normal = if raw_enter <= 0.0 {
                IVec3::ZERO
            } else if near.x >= near.y && near.x >= near.z {
                IVec3::new(if d.x > 0.0 { -1 } else { 1 }, 0, 0)
            } else if near.y >= near.z {
                IVec3::new(0, if d.y > 0.0 { -1 } else { 1 }, 0)
            } else {
                IVec3::new(0, 0, if d.z > 0.0 { -1 } else { 1 })
            };
            return Some((t_enter, normal));
        }

        let mut t_min = 0.0_f32;
        let mut t_max = f32::INFINITY;
        let mut normal = IVec3::ZERO;
        for axis in 0..3 {
            let o = self.local_origin[axis];
            let da = d[axis];
            let (lo, hi) = (local_aabb.min[axis], local_aabb.max[axis]);
            if da.abs() < 1e-12 {
                if o < lo || o > hi {
                    return None;
                }
                continue;
            }
            let inv = 1.0 / da;
            let a = (lo - o) * inv;
            let b = (hi - o) * inv;
            let (t1, t2) = if a <= b { (a, b) } else { (b, a) };
            if t1 > t_min {
                t_min = t1;
                normal = IVec3::ZERO;
                normal[axis] = if da > 0.0 { -1 } else { 1 };
            }
            t_max = t_max.min(t2);
            if t_min > t_max || t_min > self.max_param_t {
                return None;
            }
        }
        Some((t_min, normal))
    }
}

/// Slab-test intersection of `ray` with `aabb`.
pub fn raycast_aabb(ray: &Ray, aabb: &Aabb) -> Option<AabbHit> {
    let mut t_min = 0.0_f32;
    let mut t_max = f32::INFINITY;
    let mut normal = IVec3::ZERO;
    for axis in 0..3 {
        let o = ray.origin[axis];
        let d = ray.dir[axis];
        let (lo, hi) = (aabb.min[axis], aabb.max[axis]);
        if d.abs() < 1e-8 {
            if o < lo || o > hi {
                return None;
            }
            continue;
        }
        let inv = 1.0 / d;
        let (t1, t2) = {
            let a = (lo - o) * inv;
            let b = (hi - o) * inv;
            if a <= b { (a, b) } else { (b, a) }
        };
        if t1 > t_min {
            t_min = t1;
            // Entering through the min face when travelling +, the max face when travelling −.
            normal = IVec3::ZERO;
            normal[axis] = if d > 0.0 { -1 } else { 1 };
        }
        t_max = t_max.min(t2);
        if t_min > t_max {
            return None;
        }
    }
    Some(AabbHit { t: t_min, normal })
}

/// Nearest non-negative distance to a sphere (see [`Ray::intersect_sphere`]).
pub fn raycast_sphere(ray: &Ray, center: Vec3, radius: f32) -> Option<f32> {
    ray.intersect_sphere(center, radius)
}

/// Exact Möller–Trumbore ray–triangle intersection against counter-clockwise triangle `(a, b, c)`.
///
/// Returns `Some((t, u, v))` where `t >= 0.0`, `u >= 0.0`, `v >= 0.0`, `u + v <= 1.0`, and the
/// hit point is `(1 - u - v) * a + u * b + v * c`. When `cull_backfaces` is `true`, only front
/// faces (`((b - a) × (c - a)) · ray.dir < 0`) register hits.
pub fn raycast_triangle(
    ray: &Ray,
    a: Vec3,
    b: Vec3,
    c: Vec3,
    cull_backfaces: bool,
) -> Option<(f32, f32, f32)> {
    const DET_EPS: f32 = 1e-8;
    const BARY_EPS: f32 = 1e-6;

    let edge1 = b - a;
    let edge2 = c - a;
    let pvec = ray.dir.cross(edge2);
    let det = edge1.dot(pvec);
    if cull_backfaces {
        if det <= DET_EPS {
            return None;
        }
    } else if det.abs() <= DET_EPS {
        return None;
    }

    let inv_det = 1.0 / det;
    let tvec = ray.origin - a;
    let raw_u = tvec.dot(pvec) * inv_det;
    if !(-BARY_EPS..=1.0 + BARY_EPS).contains(&raw_u) {
        return None;
    }

    let qvec = tvec.cross(edge1);
    let raw_v = ray.dir.dot(qvec) * inv_det;
    if raw_v < -BARY_EPS || raw_u + raw_v > 1.0 + BARY_EPS {
        return None;
    }

    let t = edge2.dot(qvec) * inv_det;
    if t < 0.0 {
        return None;
    }

    let mut u = raw_u.clamp(0.0, 1.0);
    let mut v = raw_v.clamp(0.0, 1.0);
    let sum = u + v;
    if sum > 1.0 {
        let inv_sum = 1.0 / sum;
        u *= inv_sum;
        v *= inv_sum;
    }
    Some((t, u, v))
}

fn sphere_uv(outward: Vec3) -> Vec2 {
    let phi = outward.y.clamp(-1.0, 1.0).acos();
    let v = (phi / PI).clamp(0.0, 1.0);
    let theta = outward.z.atan2(outward.x);
    let wrapped = if theta < 0.0 { theta + TAU } else { theta };
    let u = (wrapped / TAU).clamp(0.0, 1.0);
    Vec2::new(u, v)
}

fn aabb_face_uv(point: Vec3, aabb: &Aabb, normal: IVec3) -> Vec2 {
    let span = aabb.size().max(Vec3::splat(1e-6));
    let rel = ((point - aabb.min) / span).clamp(Vec3::ZERO, Vec3::ONE);
    match (normal.x, normal.y, normal.z) {
        (0, 0, 1) => Vec2::new(rel.x, rel.y),
        (0, 0, -1) => Vec2::new(1.0 - rel.x, rel.y),
        (1, 0, 0) => Vec2::new(1.0 - rel.z, rel.y),
        (-1, 0, 0) => Vec2::new(rel.z, rel.y),
        (0, 1, 0) => Vec2::new(rel.x, 1.0 - rel.z),
        (0, -1, 0) => Vec2::new(rel.x, rel.z),
        _ => Vec2::new(rel.x, rel.z),
    }
}

/// Collider geometry tested by [`Raycaster`].
#[derive(Clone, Debug, PartialEq)]
pub enum ColliderShape {
    /// A world-space sphere.
    Sphere {
        /// Center in world space.
        center: Vec3,
        /// Sphere radius.
        radius: f32,
    },
    /// A transformed sphere (rotated and/or non-uniformly scaled into an ellipsoid) tested in `O(1)`.
    Ellipsoid {
        /// Local sphere radius before `world` transform.
        radius: f32,
        /// Local → world transform matrix.
        world: Mat4,
    },
    /// A world-space axis-aligned bounding box.
    Aabb(Aabb),
    /// An exact oriented (and optionally non-uniformly scaled) 3D box (`-half_extents..=+half_extents`
    /// in the local space of `world`).
    Obb {
        /// Local half-dimensions `(hx, hy, hz)`.
        half_extents: Vec3,
        /// Local → world transform matrix.
        world: Mat4,
    },
    /// An exact finite oriented horizontal quad on local `Y = 0` (`-hx..=hx`, `-hz..=hz`, front normal `+Y`).
    PlaneQuad {
        /// Local `(half_width, half_depth)` on `X` and `Z`.
        half_extents: Vec2,
        /// Local → world transform matrix.
        world: Mat4,
        /// When `true`, hits register from both `+Y` and `-Y` sides.
        double_sided: bool,
    },
    /// An exact indexed triangle mesh collider with `O(1)` local [`Aabb`] early-out and
    /// Möller–Trumbore triangle testing.
    Mesh {
        /// Shared CPU triangle mesh.
        mesh: Arc<MeshData>,
        /// Precomputed local-space bounding box of `mesh`.
        local_aabb: Aabb,
        /// Local → world transform matrix.
        world: Mat4,
        /// When `true`, back-facing triangles also register hits.
        double_sided: bool,
    },
}

impl ColliderShape {
    /// Distance along `ray` to the shape, if hit.
    pub fn raycast(&self, ray: &Ray) -> Option<f32> {
        self.raycast_hit(ray).map(|(distance, ..)| distance)
    }

    /// Full `(distance, world_normal, uv, face_index)` intersection against `ray`.
    pub fn raycast_hit(&self, ray: &Ray) -> Option<(f32, Vec3, Vec2, Option<usize>)> {
        self.raycast_hit_within(ray, f32::INFINITY)
    }

    /// Full `(distance, world_normal, uv, face_index)` intersection against `ray` up to
    /// `max_world_dist`, skipping normal/UV work when the entry distance exceeds `max_world_dist`.
    pub(crate) fn raycast_hit_within(
        &self,
        ray: &Ray,
        max_world_dist: f32,
    ) -> Option<(f32, Vec3, Vec2, Option<usize>)> {
        match self {
            Self::Sphere { center, radius } => {
                let t = ray.intersect_sphere(*center, *radius)?;
                if t > max_world_dist {
                    return None;
                }
                let hit_pt = ray.at(t);
                let outward = (hit_pt - *center).normalize_or(Vec3::Y);
                let uv = sphere_uv(outward);
                let normal = if outward.dot(ray.dir) > 0.0 {
                    -outward
                } else {
                    outward
                };
                Some((t, normal, uv, None))
            }
            Self::Ellipsoid { radius, world } => {
                let inv_ray = InverseWorldRay::new(ray, *world, max_world_dist)?;
                let local_dir_len = inv_ray.local_dir_unnorm.length();
                if local_dir_len <= 1e-12 {
                    return None;
                }
                let local_ray = Ray {
                    origin: inv_ray.local_origin,
                    dir: inv_ray.local_dir_unnorm / local_dir_len,
                };
                let local_t = local_ray.intersect_sphere(Vec3::ZERO, radius.abs())?;
                let local_pt = local_ray.at(local_t);
                let world_pt = world.transform_point3(local_pt);
                let distance = (world_pt - ray.origin).dot(ray.dir).max(0.0);
                if distance > max_world_dist {
                    return None;
                }
                let local_outward = local_pt.normalize_or(Vec3::Y);
                let uv = sphere_uv(local_outward);
                let normal = inv_ray.world_normal(local_outward, ray.dir);
                Some((distance, normal, uv, None))
            }
            Self::Aabb(aabb) => {
                let hit = raycast_aabb(ray, aabb)?;
                if hit.t > max_world_dist {
                    return None;
                }
                let pt = ray.at(hit.t);
                let uv = aabb_face_uv(pt, aabb, hit.normal);
                let normal = if hit.normal == IVec3::ZERO {
                    (-ray.dir).normalize_or(Vec3::Y)
                } else {
                    hit.normal.as_vec3()
                };
                Some((hit.t, normal, uv, None))
            }
            Self::Obb {
                half_extents,
                world,
            } => {
                let inv_ray = InverseWorldRay::new(ray, *world, max_world_dist)?;
                let he = half_extents.abs();
                let local_aabb = Aabb { min: -he, max: he };
                let (t_param, hit_normal) = inv_ray.raycast_aabb_param(&local_aabb)?;
                let local_pt = inv_ray.local_origin + inv_ray.local_dir_unnorm * t_param;
                let world_pt = world.transform_point3(local_pt);
                let distance = (world_pt - ray.origin).dot(ray.dir).max(0.0);
                if distance > max_world_dist {
                    return None;
                }
                let uv = aabb_face_uv(local_pt, &local_aabb, hit_normal);
                let local_n = if hit_normal == IVec3::ZERO {
                    (-inv_ray.local_dir_unnorm).normalize_or(Vec3::Y)
                } else {
                    hit_normal.as_vec3()
                };
                let normal = inv_ray.world_normal(local_n, ray.dir);
                Some((distance, normal, uv, None))
            }
            Self::PlaneQuad {
                half_extents,
                world,
                double_sided,
            } => {
                let inv_ray = InverseWorldRay::new(ray, *world, max_world_dist)?;
                let local_dir_len = inv_ray.local_dir_unnorm.length();
                if local_dir_len <= 1e-12 {
                    return None;
                }
                let local_dir = inv_ray.local_dir_unnorm / local_dir_len;
                if local_dir.y.abs() <= 1e-7 {
                    return None;
                }
                let front_sign = if inv_ray.det_negative { -1.0 } else { 1.0 };
                if !*double_sided && local_dir.y * front_sign >= 0.0 {
                    return None;
                }
                let local_t = -inv_ray.local_origin.y / local_dir.y;
                if local_t < 0.0 {
                    return None;
                }
                let local_pt = inv_ray.local_origin + local_dir * local_t;
                let hx = half_extents.x.abs();
                let hz = half_extents.y.abs();
                if local_pt.x.abs() > hx + 1e-6 || local_pt.z.abs() > hz + 1e-6 {
                    return None;
                }
                let world_pt = world.transform_point3(local_pt);
                let distance = (world_pt - ray.origin).dot(ray.dir).max(0.0);
                if distance > max_world_dist {
                    return None;
                }
                let u = if hx > 1e-7 {
                    (local_pt.x / (2.0 * hx) + 0.5).clamp(0.0, 1.0)
                } else {
                    0.5
                };
                let v = if hz > 1e-7 {
                    (0.5 - local_pt.z / (2.0 * hz)).clamp(0.0, 1.0)
                } else {
                    0.5
                };
                let local_n = Vec3::new(0.0, front_sign, 0.0);
                let normal = inv_ray.world_normal(local_n, ray.dir);
                Some((distance, normal, Vec2::new(u, v), None))
            }
            Self::Mesh {
                mesh,
                local_aabb,
                world,
                double_sided,
            } => {
                let hit = mesh.raycast_world_within(
                    ray,
                    local_aabb,
                    *world,
                    *double_sided,
                    max_world_dist,
                )?;
                Some((hit.distance, hit.normal, hit.uv, Some(hit.face_index)))
            }
        }
    }
}

/// A tagged, prioritized collider. Higher `priority` wins over nearer lower-priority hits,
/// which lets small interactive props sit inside a large ambient background collider.
#[derive(Clone, Debug, PartialEq)]
pub struct Collider<T> {
    /// Caller-defined tag returned on hit.
    pub tag: T,
    /// Geometry.
    pub shape: ColliderShape,
    /// Tie-break tier; hits are compared by `(priority desc, distance asc)`.
    pub priority: i32,
}

impl<T> Collider<T> {
    /// A sphere collider with priority `0`.
    pub fn sphere(tag: T, center: Vec3, radius: f32) -> Self {
        Self {
            tag,
            shape: ColliderShape::Sphere { center, radius },
            priority: 0,
        }
    }

    /// A transformed sphere / ellipsoid collider (`O(1)` local-space intersection) with priority `0`.
    pub fn ellipsoid(tag: T, radius: f32, world: Mat4) -> Self {
        Self {
            tag,
            shape: ColliderShape::Ellipsoid { radius, world },
            priority: 0,
        }
    }

    /// An axis-aligned box collider with priority `0`.
    pub fn aabb(tag: T, aabb: Aabb) -> Self {
        Self {
            tag,
            shape: ColliderShape::Aabb(aabb),
            priority: 0,
        }
    }

    /// An exact oriented box collider (`-half_extents..=+half_extents` transformed by `world`)
    /// with priority `0`.
    pub fn obb(tag: T, half_extents: Vec3, world: Mat4) -> Self {
        Self {
            tag,
            shape: ColliderShape::Obb {
                half_extents,
                world,
            },
            priority: 0,
        }
    }

    /// An exact finite oriented horizontal quad collider (`Y = 0`, `±half_extents` on `X`/`Z`)
    /// with priority `0`.
    pub fn plane_quad(tag: T, half_extents: Vec2, world: Mat4, double_sided: bool) -> Self {
        Self {
            tag,
            shape: ColliderShape::PlaneQuad {
                half_extents,
                world,
                double_sided,
            },
            priority: 0,
        }
    }

    /// An exact triangle-mesh collider with cached local [`Aabb`] early-out and priority `0`.
    pub fn mesh(tag: T, mesh: Arc<MeshData>, world: Mat4, double_sided: bool) -> Self {
        let local_aabb = mesh
            .local_aabb()
            .unwrap_or_else(|| Aabb::new(Vec3::ZERO, Vec3::ZERO));
        Self {
            tag,
            shape: ColliderShape::Mesh {
                mesh,
                local_aabb,
                world,
                double_sided,
            },
            priority: 0,
        }
    }

    /// Replaces the priority.
    #[must_use]
    pub fn with_priority(mut self, priority: i32) -> Self {
        self.priority = priority;
        self
    }
}

/// A raycast result from a [`Raycaster`] or [`crate::Scene::pick`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RayHit<T = NodeId> {
    /// Tag of the collider that won.
    pub tag: T,
    /// Distance along the ray.
    pub distance: f32,
    /// World-space hit point.
    pub point: Vec3,
    /// Unit world-space surface normal facing the incoming ray.
    pub normal: Vec3,
    /// Surface `[u, v]` coordinates at the hit point.
    pub uv: Vec2,
    /// Zero-based triangle index when [`ColliderShape::Mesh`] (or a triangle-tested [`crate::Geometry`]) was hit.
    pub face_index: Option<usize>,
    /// Index of the instance that was hit when the collider is a [`crate::InstancedMesh`] or a
    /// [`crate::BatchedMesh`] (whose [`crate::BatchedMesh::geometry_id_at`] names its geometry).
    pub instance_id: Option<u32>,
}

/// A reusable set of tagged colliders.
#[derive(Clone, Debug)]
pub struct Raycaster<T> {
    colliders: Vec<Collider<T>>,
}

impl<T> Default for Raycaster<T> {
    fn default() -> Self {
        Self {
            colliders: Vec::new(),
        }
    }
}

impl<T: Copy> Raycaster<T> {
    /// Creates an empty raycaster.
    pub fn new() -> Self {
        Self::default()
    }

    /// Removes every collider (keeps the allocation).
    pub fn clear(&mut self) {
        self.colliders.clear();
    }

    /// Adds a collider.
    pub fn push(&mut self, collider: Collider<T>) {
        self.colliders.push(collider);
    }

    /// Registered colliders.
    pub fn colliders(&self) -> &[Collider<T>] {
        &self.colliders
    }

    /// Returns the winning hit: highest priority first, then nearest.
    pub fn cast(&self, ray: &Ray) -> Option<RayHit<T>> {
        let mut best: Option<(i32, RayHit<T>)> = None;
        for c in &self.colliders {
            let Some((distance, normal, uv, face_index)) = c.shape.raycast_hit(ray) else {
                continue;
            };
            let better = best.is_none_or(|(bp, bh)| {
                c.priority > bp || (c.priority == bp && distance < bh.distance)
            });
            if better {
                best = Some((
                    c.priority,
                    RayHit {
                        tag: c.tag,
                        distance,
                        point: ray.at(distance),
                        normal,
                        uv,
                        face_index,
                        instance_id: None,
                    },
                ));
            }
        }
        best.map(|(_, hit)| hit)
    }
}

impl<T> Extend<Collider<T>> for Raycaster<T> {
    fn extend<I: IntoIterator<Item = Collider<T>>>(&mut self, iter: I) {
        self.colliders.extend(iter);
    }
}

#[cfg(test)]
mod tests {
    use glam::Quat;

    use super::*;
    use crate::geometry::{TorusGeometry, Vertex};

    #[test]
    fn aabb_entry_normal_faces_the_ray_and_queries_bounds() {
        let b = Aabb::from_center_half(Vec3::ZERO, Vec3::ONE);
        assert_eq!(b.center(), Vec3::ZERO);
        assert_eq!(b.half_extents(), Vec3::ONE);
        assert_eq!(b.size(), Vec3::splat(2.0));
        assert!(b.contains(Vec3::new(0.5, -0.5, 1.0)));
        assert!(!b.contains(Vec3::new(1.1, 0.0, 0.0)));

        let hit = raycast_aabb(&Ray::new(Vec3::new(0.0, 0.0, 5.0), Vec3::NEG_Z), &b).expect("hit");
        assert!((hit.t - 4.0).abs() < 1e-5);
        assert_eq!(hit.normal, IVec3::Z);
        let hit = raycast_aabb(&Ray::new(Vec3::new(-5.0, 0.2, 0.0), Vec3::X), &b).expect("hit");
        assert_eq!(hit.normal, IVec3::NEG_X);
        assert!(raycast_aabb(&Ray::new(Vec3::new(0.0, 3.0, 5.0), Vec3::NEG_Z), &b).is_none());
    }

    #[test]
    fn raycaster_prefers_priority_then_distance() {
        let mut rc = Raycaster::new();
        rc.push(Collider::sphere("ambient", Vec3::ZERO, 3.0));
        rc.push(Collider::sphere("prop", Vec3::new(0.0, 0.0, -1.0), 0.5).with_priority(1));
        let ray = Ray::new(Vec3::new(0.0, 0.0, 10.0), Vec3::NEG_Z);
        assert_eq!(rc.cast(&ray).map(|h| h.tag), Some("prop"));
        let miss_prop = Ray::new(Vec3::new(2.0, 0.0, 10.0), Vec3::NEG_Z);
        assert_eq!(rc.cast(&miss_prop).map(|h| h.tag), Some("ambient"));
    }

    #[test]
    fn moller_trumbore_interpolates_uvs_culls_backfaces_and_misses_torus_hole() {
        let tri = MeshData::new(
            vec![
                Vertex::new([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.1, 0.2]),
                Vertex::new([2.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.9, 0.2]),
                Vertex::new([0.0, 2.0, 0.0], [0.0, 0.0, 1.0], [0.1, 0.8]),
            ],
            vec![0, 1, 2],
        );

        // Exact hit at corner B (2, 0, 0) -> uv = (0.9, 0.2).
        let corner_ray = Ray::new(Vec3::new(2.0, 0.0, 3.0), Vec3::NEG_Z);
        let corner_hit = tri.raycast(&corner_ray).expect("corner B hit");
        assert!((corner_hit.distance - 3.0).abs() < 1e-5);
        assert!((corner_hit.normal - Vec3::Z).length() < 1e-5);
        assert!((corner_hit.uv - Vec2::new(0.9, 0.2)).length() < 1e-5);
        assert_eq!(corner_hit.face_index, 0);

        // Exact hit at interior (0.5, 0.5, 0) -> u = 0.25, v = 0.25, w = 0.5.
        let inner_ray = Ray::new(Vec3::new(0.5, 0.5, 4.0), Vec3::NEG_Z);
        let inner_hit = tri.raycast(&inner_ray).expect("interior hit");
        let expected_uv =
            Vec2::new(0.1, 0.2) * 0.5 + Vec2::new(0.9, 0.2) * 0.25 + Vec2::new(0.1, 0.8) * 0.25;
        assert!((inner_hit.uv - expected_uv).length() < 1e-5);
        assert!((inner_hit.barycentric - Vec3::new(0.5, 0.25, 0.25)).length() < 1e-5);

        // Backface ray misses when single-sided, hits when double_sided = true.
        let back_ray = Ray::new(Vec3::new(0.5, 0.5, -4.0), Vec3::Z);
        assert!(tri.raycast(&back_ray).is_none());
        let back_hit = tri
            .raycast_sided(&back_ray, true)
            .expect("double-sided hit");
        assert!((back_hit.normal - Vec3::NEG_Z).length() < 1e-5);

        // Torus hole miss vs ring hit.
        let torus = TorusGeometry::new(2.0, 0.4, 24, 48).to_mesh_data();
        let center_ray = Ray::new(Vec3::new(0.0, 0.0, 5.0), Vec3::NEG_Z);
        assert!(
            torus.raycast(&center_ray).is_none(),
            "ray through torus hole must miss"
        );
        let ring_ray = Ray::new(Vec3::new(2.0, 0.0, 5.0), Vec3::NEG_Z);
        let ring_hit = torus
            .raycast(&ring_ray)
            .expect("ray onto torus ring must hit");
        assert!((ring_hit.point.z - 0.4).abs() < 0.03);
        assert!(ring_hit.normal.z > 0.95);
    }

    #[test]
    fn obb_and_plane_quad_handle_rotation_and_non_uniform_scale() {
        let rot = Quat::from_rotation_z(std::f32::consts::FRAC_PI_4);
        let world =
            Mat4::from_scale_rotation_translation(Vec3::new(2.0, 0.5, 1.0), rot, Vec3::ZERO);
        let obb = Collider::obb(1_u32, Vec3::splat(0.5), world);

        // Corner of axis-aligned world AABB (1.0, 1.0) is outside the rotated thin OBB.
        let miss = Ray::new(Vec3::new(0.95, 0.95, 5.0), Vec3::NEG_Z);
        assert!(obb.shape.raycast(&miss).is_none());

        // Hit top rotated face from above and verify normal matches rotated +Y.
        let expected_n = (rot * Vec3::Y).normalize();
        let above = Ray::new(expected_n * 3.0, -expected_n);
        let (_, normal, uv, _) = obb.shape.raycast_hit(&above).expect("obb hit");
        assert!(
            (normal - expected_n).length() < 1e-5,
            "{normal} vs {expected_n}"
        );
        assert!((uv - Vec2::splat(0.5)).length() < 1e-5);

        // PlaneQuad culls backfaces unless double_sided is enabled.
        let quad_single = Collider::plane_quad(2_u32, Vec2::new(2.0, 1.0), Mat4::IDENTITY, false);
        let below = Ray::new(Vec3::new(1.0, -3.0, -0.5), Vec3::Y);
        assert!(quad_single.shape.raycast(&below).is_none());
        let quad_double = Collider::plane_quad(2_u32, Vec2::new(2.0, 1.0), Mat4::IDENTITY, true);
        let (dist, qn, quv, _) = quad_double.shape.raycast_hit(&below).expect("double quad");
        assert!((dist - 3.0).abs() < 1e-5);
        assert!((qn - Vec3::NEG_Y).length() < 1e-5);
        assert!((quv - Vec2::new(0.75, 0.75)).length() < 1e-5);
    }
}
