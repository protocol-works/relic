//! Geometry collider, raycast AABB acceleration, morph-weight update, and world-AABB helpers
//! used internally by [`super::Scene`].

use std::sync::Arc;

use glam::{Mat4, Quat, Vec2, Vec3};

use crate::camera::Ray;
use crate::cull::transform_aabb;
use crate::geometry::{Geometry, MeshData};
use crate::raycast::{Aabb, Collider, ColliderShape, RayHit, Raycaster, raycast_aabb};
use crate::scene::{NodeId, SceneGraph};

use super::MeshEntry;

/// Result of projecting a 3D world-space anchor into a 2D logical pixel viewport via
/// [`super::Scene::project_anchor`] or [`super::Scene::project_node_anchor`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AnchorProjection {
    /// Projected `[x, y]` logical viewport coordinates in pixels from the top-left corner.
    pub screen: [f32; 2],
    /// Normalized device depth in `0.0..=1.0` (`0.0` = near plane, `1.0` = far plane).
    pub ndc_depth: f32,
    /// Euclidean world-space distance from `camera.eye` to the anchor point.
    pub distance: f32,
    /// `true` if an opaque, visible, pickable scene surface blocks the line-of-sight from
    /// `camera.eye` before reaching the anchor point.
    pub occluded: bool,
}

pub(super) fn push_geometry_collider(
    caster: &mut Raycaster<NodeId>,
    node: NodeId,
    geometry: &Geometry,
    world: Mat4,
    double_sided: bool,
) {
    match geometry {
        Geometry::Sphere { radius, .. } => {
            let (scale, rot, pos) = world.to_scale_rotation_translation();
            let abs_scale = scale.abs();
            let uniform = (abs_scale.max_element() - abs_scale.min_element()) <= 1e-5;
            let unrotated = rot.angle_between(Quat::IDENTITY) <= 1e-5;
            if uniform && unrotated {
                caster.push(Collider::sphere(node, pos, radius.abs() * abs_scale.x));
            } else {
                caster.push(Collider::ellipsoid(node, radius.abs(), world));
            }
        }
        Geometry::Box(size) => {
            caster.push(Collider::obb(node, size.abs() * 0.5, world));
        }
        Geometry::Plane(ext) => {
            caster.push(Collider::plane_quad(
                node,
                ext.abs() * 0.5,
                world,
                double_sided,
            ));
        }
        Geometry::Custom(mesh_arc) => {
            caster.push(Collider::mesh(
                node,
                Arc::clone(mesh_arc),
                world,
                double_sided,
            ));
        }
        Geometry::Cylinder { .. }
        | Geometry::Cone { .. }
        | Geometry::Torus { .. }
        | Geometry::Capsule { .. } => {
            caster.push(Collider::mesh(
                node,
                Arc::new(geometry.to_mesh_data()),
                world,
                double_sided,
            ));
        }
    }
}

pub(super) fn raycast_morphed_mesh_entry(
    entry: &MeshEntry,
    world: Mat4,
    double_sided: bool,
    ray: &Ray,
    max_world_dist: f32,
) -> Option<(f32, Vec3, Vec2, Option<usize>)> {
    let coarse_aabb = entry.coarse_local_aabb()?;
    if !pierces_local_aabb_within(ray, &coarse_aabb, world, max_world_dist) {
        return None;
    }
    let morphed = entry.morphed_mesh_data()?;
    let local_aabb = morphed.local_aabb()?;
    if !pierces_local_aabb_within(ray, &local_aabb, world, max_world_dist) {
        return None;
    }
    morphed
        .raycast_world_with_aabb(ray, &local_aabb, world, double_sided)
        .map(|h| (h.distance, h.normal, h.uv, Some(h.face_index)))
}

pub(super) fn raycast_geometry_entry(
    geometry: &Geometry,
    world: Mat4,
    double_sided: bool,
    ray: &Ray,
    best: Option<&RayHit<NodeId>>,
) -> Option<(f32, Vec3, Vec2, Option<usize>)> {
    match geometry {
        Geometry::Sphere { radius, .. } => {
            let (scale, rot, pos) = world.to_scale_rotation_translation();
            let abs_scale = scale.abs();
            let uniform = (abs_scale.max_element() - abs_scale.min_element()) <= 1e-5;
            let unrotated = rot.angle_between(Quat::IDENTITY) <= 1e-5;
            let shape = if uniform && unrotated {
                ColliderShape::Sphere {
                    center: pos,
                    radius: radius.abs() * abs_scale.x,
                }
            } else {
                ColliderShape::Ellipsoid {
                    radius: radius.abs(),
                    world,
                }
            };
            shape.raycast_hit(ray)
        }
        Geometry::Box(size) => ColliderShape::Obb {
            half_extents: size.abs() * 0.5,
            world,
        }
        .raycast_hit(ray),
        Geometry::Plane(ext) => ColliderShape::PlaneQuad {
            half_extents: ext.abs() * 0.5,
            world,
            double_sided,
        }
        .raycast_hit(ray),
        Geometry::Custom(mesh_arc) => {
            let local_aabb = mesh_arc.local_aabb()?;
            if !pierces_local_aabb_closer(ray, &local_aabb, world, best) {
                return None;
            }
            mesh_arc
                .raycast_world_with_aabb(ray, &local_aabb, world, double_sided)
                .map(|h| (h.distance, h.normal, h.uv, Some(h.face_index)))
        }
        Geometry::Cylinder { .. }
        | Geometry::Cone { .. }
        | Geometry::Torus { .. }
        | Geometry::Capsule { .. } => {
            let local_aabb = geometry.local_aabb()?;
            if !pierces_local_aabb_closer(ray, &local_aabb, world, best) {
                return None;
            }
            geometry
                .to_mesh_data()
                .raycast_world_with_aabb(ray, &local_aabb, world, double_sided)
                .map(|h| (h.distance, h.normal, h.uv, Some(h.face_index)))
        }
    }
}

pub(super) fn apply_morph_weights_update(
    target_count: usize,
    dst: &mut Vec<f32>,
    src: &[f32],
    generation: &mut u64,
) {
    let desired_len = if target_count > 0 {
        target_count
    } else {
        src.len()
    };
    let mut changed = dst.len() != desired_len;
    if !changed {
        for (i, &cur) in dst.iter().enumerate() {
            let raw = src.get(i).copied().unwrap_or(0.0);
            let next = if raw.is_finite() { raw + 0.0 } else { 0.0 };
            let prev = cur + 0.0;
            if prev.to_bits() != next.to_bits() {
                changed = true;
                break;
            }
        }
    }
    if changed {
        dst.clear();
        dst.reserve(desired_len);
        for i in 0..desired_len {
            let raw = src.get(i).copied().unwrap_or(0.0);
            dst.push(if raw.is_finite() { raw + 0.0 } else { 0.0 });
        }
        *generation = generation.wrapping_add(1);
    }
}

pub(super) fn pierces_local_aabb_closer(
    ray: &Ray,
    local_aabb: &Aabb,
    world: Mat4,
    best: Option<&RayHit<NodeId>>,
) -> bool {
    pierces_local_aabb_within(
        ray,
        local_aabb,
        world,
        best.map_or(f32::INFINITY, |bh| bh.distance),
    )
}

pub(super) fn pierces_local_aabb_within(
    ray: &Ray,
    local_aabb: &Aabb,
    world: Mat4,
    max_world_dist: f32,
) -> bool {
    if world.determinant().abs() <= 1e-12 {
        return false;
    }
    let inv = world.inverse();
    let local_origin = inv.transform_point3(ray.origin);
    let local_dir_unnorm = inv.transform_vector3(ray.dir);
    let local_dir_len = local_dir_unnorm.length();
    if local_dir_len <= 1e-12 {
        return false;
    }
    let local_ray = Ray {
        origin: local_origin,
        dir: local_dir_unnorm / local_dir_len,
    };
    let Some(aabb_hit) = raycast_aabb(&local_ray, local_aabb) else {
        return false;
    };
    let world_min_t = aabb_hit.t / local_dir_len;
    world_min_t < max_world_dist
}

#[inline]
pub(super) fn is_mesh_entry_opaque(entry: &MeshEntry) -> bool {
    match &entry.shader {
        Some(shader) => !shader.is_transparent() && shader.depth_write,
        None => {
            !entry.material.is_transparent()
                && !entry.material.is_transmissive()
                && !entry.material.wireframe
                && entry.material.depth_write
        }
    }
}

pub(super) fn is_node_or_descendant(
    graph: &SceneGraph,
    candidate: NodeId,
    ancestor: NodeId,
) -> bool {
    let mut cur = Some(candidate);
    while let Some(nid) = cur {
        if nid == ancestor {
            return true;
        }
        cur = graph.node(nid).and_then(|n| n.parent);
    }
    false
}

pub(super) fn exact_mesh_world_aabb(mesh: &MeshData, world: Mat4) -> Option<Aabb> {
    let first = mesh.vertices.first()?;
    let p0 = world.transform_point3(Vec3::from(first.pos));
    let mut lo = p0;
    let mut hi = p0;
    for v in &mesh.vertices[1..] {
        let wp = world.transform_point3(Vec3::from(v.pos));
        lo = lo.min(wp);
        hi = hi.max(wp);
    }
    Some(Aabb::new(lo, hi))
}

pub(super) fn exact_geometry_world_aabb(geometry: &Geometry, world: Mat4) -> Option<Aabb> {
    match geometry {
        Geometry::Box(size) => Some(transform_aabb(
            Aabb::from_center_half(Vec3::ZERO, size.abs() * 0.5),
            world,
        )),
        Geometry::Plane(ext) => Some(transform_aabb(
            Aabb::from_center_half(
                Vec3::ZERO,
                Vec3::new(ext.x.abs() * 0.5, 0.0, ext.y.abs() * 0.5),
            ),
            world,
        )),
        Geometry::Sphere { radius, .. } => {
            let r = radius.abs();
            let center = world.transform_point3(Vec3::ZERO);
            let rx = Vec3::new(world.x_axis.x, world.y_axis.x, world.z_axis.x).length() * r;
            let ry = Vec3::new(world.x_axis.y, world.y_axis.y, world.z_axis.y).length() * r;
            let rz = Vec3::new(world.x_axis.z, world.y_axis.z, world.z_axis.z).length() * r;
            Some(Aabb::from_center_half(center, Vec3::new(rx, ry, rz)))
        }
        Geometry::Custom(mesh_arc) => exact_mesh_world_aabb(mesh_arc, world),
        Geometry::Cylinder { .. }
        | Geometry::Cone { .. }
        | Geometry::Torus { .. }
        | Geometry::Capsule { .. } => exact_mesh_world_aabb(&geometry.to_mesh_data(), world),
    }
}
