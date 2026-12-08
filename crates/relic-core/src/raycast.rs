//! Rays vs. boxes, spheres, voxel grids, and tagged collider sets.

use glam::{IVec3, Mat4, Vec3};

use crate::camera::Ray;
use crate::voxel::{GRID_EDGE, GridOrigin, VoxelGrid};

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

/// A hit on a [`VoxelGrid`] (or on its floor plane).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VoxelHit {
    /// The occupied cell that was struck, or `None` for a floor hit.
    pub voxel: Option<[u8; 3]>,
    /// Outward face normal in the grid's **local Y-up render space**
    /// (`+X` right, `+Y` up, `+Z` towards the front).
    pub normal: IVec3,
    /// The cell in front of the struck face (or the floor cell), if it is on the grid.
    /// This is where an "add" tool places a new voxel.
    pub beside: Option<[u8; 3]>,
    /// World-space distance from the ray origin.
    pub distance: f32,
}

#[inline]
fn grid_cell(x: i32, y: i32, z: i32) -> Option<[u8; 3]> {
    let g = GRID_EDGE as i32;
    ((0..g).contains(&x) && (0..g).contains(&y) && (0..g).contains(&z))
        .then_some([x as u8, y as u8, z as u8])
}

/// Converts a local render-space normal into a grid-space step `(dx, dy, dz)`.
///
/// Render `+X` = grid `+x`, render `+Y` = grid `+z` (up), render `+Z` = grid `−y` (front).
#[inline]
pub fn render_normal_to_grid_step(normal: IVec3) -> IVec3 {
    IVec3::new(normal.x, -normal.z, normal.y)
}

/// Raycasts every occupied voxel of `grid` placed by `world * voxel_position(.., origin, unit)`
/// and returns the nearest struck face.
pub fn raycast_voxel_grid(
    ray: &Ray,
    grid: &VoxelGrid,
    world: Mat4,
    origin: GridOrigin,
    unit: f32,
) -> Option<VoxelHit> {
    let local = ray.to_local(world);
    if local.dir == Vec3::ZERO {
        return None;
    }
    let half = Vec3::splat(unit * 0.5);
    let mut best: Option<(f32, [u8; 3], IVec3)> = None;
    for voxel in grid.iter() {
        let c = origin.voxel_position(voxel.coord(), unit);
        if let Some(hit) = raycast_aabb(&local, &Aabb::from_center_half(c, half))
            && best.is_none_or(|(bt, _, _)| hit.t < bt)
        {
            best = Some((hit.t, voxel.coord(), hit.normal));
        }
    }
    let (t, voxel, normal) = best?;
    let world_pt = world.transform_point3(local.at(t));
    let step = render_normal_to_grid_step(normal);
    Some(VoxelHit {
        voxel: Some(voxel),
        normal,
        beside: grid_cell(
            voxel[0] as i32 + step.x,
            voxel[1] as i32 + step.y,
            voxel[2] as i32 + step.z,
        ),
        distance: world_pt.distance(ray.origin),
    })
}

/// Intersects the grid's local floor plane (`y = 0` in render space) and returns the
/// floor cell under the ray, if it is on the grid.
///
/// Assumes the floor is centered (`origin.x = origin.y = (GRID_EDGE - 1) / 2`).
pub fn raycast_grid_floor(ray: &Ray, world: Mat4, unit: f32) -> Option<VoxelHit> {
    let local = ray.to_local(world);
    let t = local.intersect_plane(Vec3::Y, 0.0)?;
    let p = local.at(t);
    let half = GRID_EDGE as f32 * 0.5;
    let beside = grid_cell(
        (p.x / unit + half).floor() as i32,
        (half - p.z / unit).floor() as i32,
        0,
    )?;
    Some(VoxelHit {
        voxel: None,
        normal: IVec3::Y,
        beside: Some(beside),
        distance: world.transform_point3(p).distance(ray.origin),
    })
}

/// Forgiving "pick the cube under the cursor" test used for small, moving instances.
///
/// Each entry is `[x, y, z, half_size]`; entries with `half_size <= 0` are skipped. A cube
/// is hit when the ray passes within `max(1.5 * half_size, 0.012 * distance)` of its center,
/// so distant tiny cubes stay clickable. Returns the nearest hit index.
pub fn pick_cube(ray: &Ray, cubes: &[[f32; 4]]) -> Option<usize> {
    let mut best = None;
    let mut nearest = f32::INFINITY;
    for (index, cube) in cubes.iter().enumerate() {
        let half = cube[3];
        if half <= 0.0 {
            continue;
        }
        let d = Vec3::new(cube[0], cube[1], cube[2]) - ray.origin;
        let along = d.dot(ray.dir);
        if along <= 0.0 || along >= nearest {
            continue;
        }
        let miss = d.length_squared() - along * along;
        let reach = (half * 1.5).max(along * 0.012);
        if miss <= reach * reach {
            nearest = along;
            best = Some(index);
        }
    }
    best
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
/// which lets small interactive props sit inside a large ambient "background" collider.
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
    fn aabb_entry_normal_faces_the_ray() {
        let b = Aabb::from_center_half(Vec3::ZERO, Vec3::ONE);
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
    fn pick_cube_returns_nearest() {
        let cubes = [
            [0.0, 0.0, -5.0, 0.1],
            [0.0, 0.0, -2.0, 0.1],
            [0.0, 0.0, -1.0, 0.0],
        ];
        let ray = Ray::new(Vec3::ZERO, Vec3::NEG_Z);
        assert_eq!(pick_cube(&ray, &cubes), Some(1));
    }
}
