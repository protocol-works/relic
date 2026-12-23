//! Geometry collider, raycast AABB acceleration, morph-weight update, and world-AABB helpers
//! used internally by [`super::Scene`].

use std::sync::Arc;

use glam::{Mat4, Quat, Vec2, Vec3};

use crate::camera::Ray;
use crate::cull::transform_aabb;
use crate::geometry::{Geometry, MeshData};
use crate::raycast::{Aabb, Collider, ColliderShape, InverseWorldRay, Raycaster};
use crate::scene::{NodeId, SceneGraph};
use crate::skin::next_morph_generation;

use super::{MeshEntry, Scene};

impl Scene {
    /// Replaces the set of selected [`NodeId`]s highlighted by post-processing selection outlines,
    /// preserving insertion order and deduplicating repeated handles in `O(k)`.
    pub fn set_outlined_nodes(&mut self, nodes: impl IntoIterator<Item = NodeId>) {
        self.clear_outlined_nodes();
        for node in nodes {
            self.add_outlined_node(node);
        }
    }

    /// Marks `node` for post-processing selection outline rendering in `O(1)` (no-op if already present).
    pub fn add_outlined_node(&mut self, node: NodeId) {
        let idx = node.index();
        if self.node_outlined_gen.get(idx).copied().flatten() == Some(node.generation()) {
            return;
        }
        if idx >= self.node_outlined_gen.len() {
            self.node_outlined_gen.resize(idx + 1, None);
        }
        self.node_outlined_gen[idx] = Some(node.generation());
        self.outlined_nodes.push(node);
    }

    /// Removes `node` from the selection outline list; returns `true` if it was present.
    pub fn remove_outlined_node(&mut self, node: NodeId) -> bool {
        let idx = node.index();
        if self.node_outlined_gen.get(idx).copied().flatten() != Some(node.generation()) {
            return false;
        }
        self.node_outlined_gen[idx] = None;
        if let Some(pos) = self.outlined_nodes.iter().position(|&n| n == node) {
            self.outlined_nodes.remove(pos);
            true
        } else {
            false
        }
    }

    /// Clears all nodes from the selection outline list in `O(outlined)`.
    pub fn clear_outlined_nodes(&mut self) {
        for &n in &self.outlined_nodes {
            if let Some(slot) = self.node_outlined_gen.get_mut(n.index()) {
                *slot = None;
            }
        }
        self.outlined_nodes.clear();
    }

    /// Ordered slice of [`NodeId`]s currently marked for selection outline rendering.
    pub fn outlined_nodes(&self) -> &[NodeId] {
        &self.outlined_nodes
    }

    /// Returns `true` if `node` is currently marked for selection outline rendering in `O(1)`.
    #[inline]
    pub fn is_outlined(&self, node: NodeId) -> bool {
        self.node_outlined_gen.get(node.index()).copied().flatten() == Some(node.generation())
    }
}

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
    morphed
        .raycast_world_within(ray, &local_aabb, world, double_sided, max_world_dist)
        .map(|h| (h.distance, h.normal, h.uv, Some(h.face_index)))
}

pub(super) fn raycast_geometry_entry_within(
    geometry: &Geometry,
    world: Mat4,
    double_sided: bool,
    ray: &Ray,
    max_world_dist: f32,
) -> Option<(f32, Vec3, Vec2, Option<usize>)> {
    match geometry {
        Geometry::Sphere { radius, .. } => {
            let sx = world.x_axis.truncate();
            let sy = world.y_axis.truncate();
            let sz = world.z_axis.truncate();
            let lx2 = sx.length_squared();
            let ly2 = sy.length_squared();
            let lz2 = sz.length_squared();
            let uniform = (lx2.max(ly2).max(lz2) - lx2.min(ly2).min(lz2)) <= 1e-4 * lx2.max(1e-6);
            if uniform
                && world.x_axis.w == 0.0
                && world.y_axis.w == 0.0
                && world.z_axis.w == 0.0
                && world.w_axis.w.to_bits() == 1.0_f32.to_bits()
                && sy.x.abs() <= 1e-5
                && sz.x.abs() <= 1e-5
                && sz.y.abs() <= 1e-5
                && sx.x > 0.0
                && sy.y > 0.0
                && sz.z > 0.0
            {
                return ColliderShape::Sphere {
                    center: world.w_axis.truncate(),
                    radius: radius.abs() * lx2.sqrt(),
                }
                .raycast_hit_within(ray, max_world_dist);
            }
            ColliderShape::Ellipsoid {
                radius: radius.abs(),
                world,
            }
            .raycast_hit_within(ray, max_world_dist)
        }
        Geometry::Box(size) => ColliderShape::Obb {
            half_extents: size.abs() * 0.5,
            world,
        }
        .raycast_hit_within(ray, max_world_dist),
        Geometry::Plane(ext) => ColliderShape::PlaneQuad {
            half_extents: ext.abs() * 0.5,
            world,
            double_sided,
        }
        .raycast_hit_within(ray, max_world_dist),
        Geometry::Custom(mesh_arc) => {
            let local_aabb = mesh_arc.local_aabb()?;
            mesh_arc
                .raycast_world_within(ray, &local_aabb, world, double_sided, max_world_dist)
                .map(|h| (h.distance, h.normal, h.uv, Some(h.face_index)))
        }
        Geometry::Cylinder { .. }
        | Geometry::Cone { .. }
        | Geometry::Torus { .. }
        | Geometry::Capsule { .. } => {
            let local_aabb = geometry.local_aabb()?;
            if !pierces_local_aabb_within(ray, &local_aabb, world, max_world_dist) {
                return None;
            }
            geometry
                .to_mesh_data()
                .raycast_world_within(ray, &local_aabb, world, double_sided, max_world_dist)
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
        *generation = next_morph_generation();
    }
}

#[inline]
pub(super) fn pierces_local_aabb_within(
    ray: &Ray,
    local_aabb: &Aabb,
    world: Mat4,
    max_world_dist: f32,
) -> bool {
    InverseWorldRay::new(ray, world, max_world_dist)
        .is_some_and(|inv_ray| inv_ray.pierces_aabb(local_aabb))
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

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use glam::{Mat4, Vec3};

    use crate::batched::BatchedMesh;
    use crate::camera::Ray;
    use crate::geometry::{BoxGeometry, Geometry, SphereGeometry};
    use crate::instanced::InstancedMesh;
    use crate::material::StandardMaterial;
    use crate::scene::Transform;
    use crate::view::Key3d;
    use crate::world::{Mesh, Scene};

    #[test]
    fn pick_within_respects_max_distance_and_tightens_best_hit() {
        let mut scene = Scene::new();
        let near = scene.add_mesh(
            Mesh::new(BoxGeometry::new(1.0, 1.0, 1.0), StandardMaterial::default())
                .with_name("near")
                .with_position(Vec3::new(0.0, 0.0, -5.0)),
        );
        let far_custom = scene.add_mesh(
            Mesh::new(
                Geometry::Custom(Arc::new(SphereGeometry::new(0.75, 16).to_mesh_data())),
                StandardMaterial::default(),
            )
            .with_name("far_custom")
            .with_position(Vec3::new(0.0, 0.0, -20.0)),
        );
        let mut inst = InstancedMesh::new(
            BoxGeometry::new(1.0, 1.0, 1.0),
            StandardMaterial::default(),
            1,
        );
        inst.set_matrix_at(0, Mat4::from_translation(Vec3::new(0.0, 0.0, -12.0)));
        let inst_node = scene.add_instanced_mesh(inst);

        let mut batch = BatchedMesh::new(StandardMaterial::default());
        let geo_id = batch.add_geometry(BoxGeometry::new(1.0, 1.0, 1.0));
        let _ = batch.add_instance(geo_id, Mat4::from_translation(Vec3::new(0.0, 0.0, -15.0)));
        let batch_node = scene.add_batched_mesh(batch);
        let _ = scene.graph_mut().world_matrices();

        let ray = Ray::new(Vec3::ZERO, Vec3::NEG_Z);

        // Negative / NaN / too-short cutoffs return None.
        assert!(scene.pick_within(&ray, -1.0).is_none());
        assert!(scene.pick_within(&ray, f32::NAN).is_none());
        assert!(scene.pick_within(&ray, 4.0).is_none());

        // Cutoff including `near` (front face at z = -4.5) hits `near`.
        let hit = scene.pick_within(&ray, 5.0).expect("should hit near box");
        assert_eq!(hit.tag, near);
        assert!((hit.distance - 4.5).abs() < 1e-4);

        // Hide `near` and verify instanced, batched, and far custom cutoffs step cleanly.
        scene.set_visible(near, false);
        assert!(scene.pick_within(&ray, 10.0).is_none());
        let hit_inst = scene
            .pick_within(&ray, 12.0)
            .expect("should hit instanced box");
        assert_eq!(hit_inst.tag, inst_node);

        scene.set_visible(inst_node, false);
        assert!(scene.pick_within(&ray, 14.0).is_none());
        let hit_batch = scene
            .pick_within(&ray, 15.0)
            .expect("should hit batched box");
        assert_eq!(hit_batch.tag, batch_node);

        scene.set_visible(batch_node, false);
        assert!(scene.pick_within(&ray, 18.0).is_none());
        let hit_far = scene
            .pick_within(&ray, 25.0)
            .expect("should hit far custom sphere");
        assert_eq!(hit_far.tag, far_custom);
    }

    #[test]
    fn dense_node_to_key_stays_synced_across_rebind_removal_and_slot_reuse() {
        let mut scene = Scene::new();
        let a = scene.add_group("a", Transform::IDENTITY);
        let b = scene.add_group("b", Transform::IDENTITY);
        let child = scene.add_group_to(a, "child", Transform::IDENTITY);

        let k_a = Key3d::from("k_a");
        let k_b = Key3d::from("k_b");
        let k_c = Key3d::from("k_c");

        assert!(scene.bind_key(k_a.clone(), a));
        assert!(scene.bind_key(k_b.clone(), b));
        assert!(scene.bind_key(k_c.clone(), child));
        assert_eq!(scene.key_of(a), Some(&k_a));
        assert_eq!(scene.node_id_of(k_a.clone()), Some(a));
        assert_eq!(scene.ancestor_keys(child), vec![k_c.clone(), k_a.clone()]);

        // Rebind existing key `k_a` onto `b` -> `a` loses its key, `k_b` is evicted.
        assert!(scene.bind_key(k_a.clone(), b));
        assert_eq!(scene.key_of(a), None);
        assert_eq!(scene.key_of(b), Some(&k_a));
        assert_eq!(scene.node_id_of(k_b.clone()), None);
        assert_eq!(scene.node_id_of(k_a.clone()), Some(b));

        // Remove `b` and allocate a new node that reuses `b`'s arena slot.
        assert!(scene.remove_node(b));
        assert_eq!(scene.key_of(b), None);
        assert_eq!(scene.node_id_of(k_a.clone()), None);

        let reused = scene.add_group("reused", Transform::IDENTITY);
        assert_eq!(scene.key_of(reused), None);
        let k_new = Key3d::from("k_new");
        assert!(scene.bind_key(k_new.clone(), reused));
        assert_eq!(scene.key_of(reused), Some(&k_new));
        // Stale NodeId `b` must never observe `reused`'s key.
        assert_eq!(scene.key_of(b), None);

        scene.clear();
        assert_eq!(scene.key_count(), 0);
        assert_eq!(scene.key_of(reused), None);
    }

    #[test]
    fn outlined_generational_guard_and_subtree_world_aabb_stay_exact() {
        let mut scene = Scene::new();
        let grp = scene.add_group("cluster", Transform::from_xyz(10.0, 0.0, 0.0));
        let empty_grp = scene.add_group("empty", Transform::IDENTITY);
        assert!(scene.node_world_aabb(empty_grp).is_none());

        let m0 = scene.add_mesh_to(
            grp,
            Mesh::new(BoxGeometry::cube(2.0), StandardMaterial::default()).with_xyz(-1.0, 0.0, 0.0),
        );
        let m1 = scene.add_mesh_to(
            grp,
            Mesh::new(BoxGeometry::cube(2.0), StandardMaterial::default()).with_xyz(3.0, 0.0, 0.0),
        );
        let aabb = scene.node_world_aabb(grp).expect("cluster aabb");
        assert!((aabb.min.x - 8.0).abs() < 1e-5);
        assert!((aabb.max.x - 14.0).abs() < 1e-5);

        // Outline m0, remove it, allocate a replacement that reuses m0's arena slot index,
        // and verify stale `m0` and the new node are both NOT outlined.
        scene.add_outlined_node(m0);
        scene.add_outlined_node(m1);
        assert!(scene.is_outlined(m0));
        assert!(scene.remove_node(m0));
        assert!(!scene.is_outlined(m0));
        let replacement = scene.add_group("replacement", Transform::IDENTITY);
        assert!(!scene.is_outlined(replacement));
        assert!(!scene.is_outlined(m0));
        assert_eq!(scene.outlined_nodes(), &[m1]);
    }
}
