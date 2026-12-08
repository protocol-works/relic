//! Rays vs. axis-aligned boxes, spheres, and tagged prioritized collider sets ([`Raycaster`]).

use glam::{IVec3, Vec3};

use crate::camera::Ray;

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

/// Collider geometry.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ColliderShape {
    /// A sphere.
    Sphere {
        /// Center in world space.
        center: Vec3,
        /// Radius.
        radius: f32,
    },
    /// An axis-aligned box.
    Aabb(Aabb),
}

impl ColliderShape {
    /// Distance along `ray` to the shape, if hit.
    pub fn raycast(&self, ray: &Ray) -> Option<f32> {
        match *self {
            Self::Sphere { center, radius } => ray.intersect_sphere(center, radius),
            Self::Aabb(aabb) => raycast_aabb(ray, &aabb).map(|h| h.t),
        }
    }
}

/// A tagged, prioritized collider. Higher `priority` wins over nearer lower-priority hits,
/// which lets small interactive props sit inside a large ambient background collider.
#[derive(Clone, Copy, Debug, PartialEq)]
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

    /// A box collider with priority `0`.
    pub fn aabb(tag: T, aabb: Aabb) -> Self {
        Self {
            tag,
            shape: ColliderShape::Aabb(aabb),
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

/// A raycast result from a [`Raycaster`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RayHit<T> {
    /// Tag of the collider that won.
    pub tag: T,
    /// Distance along the ray.
    pub distance: f32,
    /// World-space hit point.
    pub point: Vec3,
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
        let mut best: Option<(i32, f32, T)> = None;
        for c in &self.colliders {
            let Some(t) = c.shape.raycast(ray) else {
                continue;
            };
            let better =
                best.is_none_or(|(bp, bt, _)| c.priority > bp || (c.priority == bp && t < bt));
            if better {
                best = Some((c.priority, t, c.tag));
            }
        }
        best.map(|(_, distance, tag)| RayHit {
            tag,
            distance,
            point: ray.at(distance),
        })
    }
}

impl<T> Extend<Collider<T>> for Raycaster<T> {
    fn extend<I: IntoIterator<Item = Collider<T>>>(&mut self, iter: I) {
        self.colliders.extend(iter);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
