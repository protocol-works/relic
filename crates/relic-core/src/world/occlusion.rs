//! Line-of-sight anchor occlusion testing for [`super::Scene`].

use glam::{Mat4, Vec3};

use crate::camera::{Camera, Projection, Ray};
use crate::material::{BlendMode, StandardMaterial};
use crate::raycast::ColliderShape;
use crate::scene::NodeId;

use super::{
    Scene, is_mesh_entry_opaque, is_node_or_descendant, pierces_local_aabb_within,
    raycast_geometry_entry_within, raycast_morphed_mesh_entry,
};

fn anchor_occlusion_ray(camera: &Camera, world_point: Vec3) -> Option<(Ray, f32)> {
    let (ray, max_ray_dist) = match camera.projection {
        Projection::Perspective { .. } | Projection::AsymmetricPerspective { .. } => {
            let delta = world_point - camera.eye;
            let dist = delta.length();
            if dist <= 1e-4 {
                return None;
            }
            (
                Ray {
                    origin: camera.eye,
                    dir: delta / dist,
                },
                dist,
            )
        }
        Projection::Orthographic { .. } => {
            let fwd = camera.forward();
            let depth_along_fwd = (world_point - camera.eye).dot(fwd);
            if depth_along_fwd <= 1e-4 {
                return None;
            }
            (
                Ray {
                    origin: world_point - fwd * depth_along_fwd,
                    dir: fwd,
                },
                depth_along_fwd,
            )
        }
    };
    let cutoff = max_ray_dist - 1e-4;
    (cutoff > 0.0).then_some((ray, cutoff))
}

#[inline]
fn is_opaque_occluder_material(material: &StandardMaterial) -> bool {
    !material.is_transparent()
        && !material.is_transmissive()
        && !material.wireframe
        && material.depth_write
}

impl Scene {
    #[inline]
    fn is_node_occluder(&self, node: NodeId, ignore_node: Option<NodeId>) -> bool {
        self.graph.world_visible(node)
            && !ignore_node.is_some_and(|ig| is_node_or_descendant(&self.graph, node, ig))
    }

    pub(super) fn is_anchor_occluded(
        &self,
        camera: &Camera,
        world_point: Vec3,
        ignore_node: Option<NodeId>,
    ) -> bool {
        let Some((ray, cutoff)) = anchor_occlusion_ray(camera, world_point) else {
            return false;
        };

        let worlds = self.graph.world_matrices_slice();
        let _ = self.graph.world_visibility_slice();
        self.instanced_occludes(&ray, cutoff, ignore_node)
            || self.batched_occludes(&ray, cutoff, ignore_node)
            || self.meshes_occlude(worlds, &ray, cutoff, ignore_node)
            || self.lods_occlude(worlds, &ray, cutoff, ignore_node)
            || self.skinned_meshes_occlude(worlds, &ray, cutoff, ignore_node)
            || self.vat_meshes_occlude(worlds, &ray, cutoff, ignore_node)
            || self.sprites_occlude(worlds, &ray, cutoff, ignore_node)
    }

    fn meshes_occlude(
        &self,
        worlds: &[Mat4],
        ray: &Ray,
        cutoff: f32,
        ignore_node: Option<NodeId>,
    ) -> bool {
        if self.meshes.len() < super::pick_tlas::TLAS_MIN_MESHES {
            return self.meshes_linearly_occlude(worlds, ray, cutoff, ignore_node);
        }
        let occluded = self.mesh_pick_tlas.with_valid(
            &self.graph,
            &self.node_attachments,
            self.meshes_tlas_revision,
            &self.meshes,
            worlds,
            |tlas| {
                tlas.traverse_any(ray, cutoff, |entry_idx| {
                    self.tlas_mesh_entry_occludes(tlas, worlds, entry_idx, ray, cutoff, ignore_node)
                })
            },
        );
        match occluded {
            Some(hit) => hit,
            None => self.meshes_linearly_occlude(worlds, ray, cutoff, ignore_node),
        }
    }

    fn tlas_mesh_entry_occludes(
        &self,
        tlas: &super::pick_tlas::MeshPickTlas,
        worlds: &[Mat4],
        entry_idx: usize,
        ray: &Ray,
        cutoff: f32,
        ignore_node: Option<NodeId>,
    ) -> bool {
        let entry = &self.meshes[entry_idx];
        if !entry.pickable
            || !is_mesh_entry_opaque(entry)
            || !self.is_node_occluder(entry.node, ignore_node)
        {
            return false;
        }
        let world = worlds
            .get(entry.node.index())
            .copied()
            .unwrap_or(Mat4::IDENTITY);
        let double_sided = entry.is_double_sided();
        let pslot = tlas
            .parametric_slot
            .get(entry_idx)
            .copied()
            .unwrap_or(u16::MAX);
        let hit_dist = if pslot != u16::MAX {
            let (mesh_data, local_aabb) = &tlas.parametric_meshes[pslot as usize];
            mesh_data
                .raycast_world_within(ray, local_aabb, world, double_sided, cutoff)
                .map(|h| h.distance)
        } else if entry.has_active_morphs() {
            raycast_morphed_mesh_entry(entry, world, double_sided, ray, cutoff).map(|(d, ..)| d)
        } else {
            raycast_geometry_entry_within(&entry.geometry, world, double_sided, ray, cutoff)
                .map(|(d, ..)| d)
        };
        hit_dist.is_some_and(|d| d >= 0.0 && d < cutoff)
    }

    fn lods_occlude(
        &self,
        worlds: &[Mat4],
        ray: &Ray,
        cutoff: f32,
        ignore_node: Option<NodeId>,
    ) -> bool {
        for lod in &self.lods {
            if !lod.pickable
                || !is_opaque_occluder_material(&lod.material)
                || !self.is_node_occluder(lod.node, ignore_node)
            {
                continue;
            }
            let world = worlds
                .get(lod.node.index())
                .copied()
                .unwrap_or(Mat4::IDENTITY);
            let world_pos = world.w_axis.truncate();
            let Some((_, geometry)) = lod.select_level(ray.origin, world_pos) else {
                continue;
            };
            if raycast_geometry_entry_within(
                geometry,
                world,
                lod.material.double_sided,
                ray,
                cutoff,
            )
            .is_some_and(|(d, ..)| d >= 0.0 && d < cutoff)
            {
                return true;
            }
        }
        false
    }

    fn skinned_meshes_occlude(
        &self,
        worlds: &[Mat4],
        ray: &Ray,
        cutoff: f32,
        ignore_node: Option<NodeId>,
    ) -> bool {
        for skinned in &self.skinned_meshes {
            if !skinned.pickable
                || !is_opaque_occluder_material(&skinned.material)
                || !self.is_node_occluder(skinned.node, ignore_node)
            {
                continue;
            }
            if skinned
                .raycast_deformed_world(worlds, ray, skinned.material.double_sided, cutoff, false)
                .is_some_and(|(d, ..)| d >= 0.0 && d < cutoff)
            {
                return true;
            }
        }
        false
    }

    fn vat_meshes_occlude(
        &self,
        worlds: &[Mat4],
        ray: &Ray,
        cutoff: f32,
        ignore_node: Option<NodeId>,
    ) -> bool {
        for vat in &self.vat_meshes {
            if !vat.pickable
                || !is_opaque_occluder_material(&vat.material)
                || !self.is_node_occluder(vat.node, ignore_node)
            {
                continue;
            }
            let world = worlds
                .get(vat.node.index())
                .copied()
                .unwrap_or(Mat4::IDENTITY);
            let local_aabb = vat.local_bounds();
            if !pierces_local_aabb_within(ray, &local_aabb, world, cutoff) {
                continue;
            }
            if let Some(deformed) = vat.decoded_control_mesh(&self.textures)
                && deformed
                    .raycast_world_with_aabb(ray, &local_aabb, world, vat.is_double_sided())
                    .is_some_and(|h| h.distance >= 0.0 && h.distance < cutoff)
            {
                return true;
            }
        }
        false
    }

    fn sprites_occlude(
        &self,
        worlds: &[Mat4],
        ray: &Ray,
        cutoff: f32,
        ignore_node: Option<NodeId>,
    ) -> bool {
        for sprite in &self.sprites {
            if !sprite.pickable
                || sprite.blend_mode != BlendMode::Opaque
                || sprite.color[3] < 1.0
                || !self.is_node_occluder(sprite.node, ignore_node)
            {
                continue;
            }
            let world = worlds
                .get(sprite.node.index())
                .copied()
                .unwrap_or(Mat4::IDENTITY);
            let (scale, _, pos) = world.to_scale_rotation_translation();
            let radius = 0.5 * sprite.size.abs().max_element() * scale.abs().max_element();
            if radius <= 0.0 {
                continue;
            }
            let shape = ColliderShape::Sphere {
                center: pos,
                radius,
            };
            if shape.raycast(ray).is_some_and(|d| d >= 0.0 && d < cutoff) {
                return true;
            }
        }
        false
    }

    fn meshes_linearly_occlude(
        &self,
        worlds: &[Mat4],
        ray: &Ray,
        cutoff: f32,
        ignore_node: Option<NodeId>,
    ) -> bool {
        for entry in self.meshes.iter() {
            if !entry.pickable
                || !is_mesh_entry_opaque(entry)
                || !self.is_node_occluder(entry.node, ignore_node)
            {
                continue;
            }
            let world = worlds
                .get(entry.node.index())
                .copied()
                .unwrap_or(Mat4::IDENTITY);
            let double_sided = entry.is_double_sided();
            let hit_dist = if entry.has_active_morphs() {
                raycast_morphed_mesh_entry(entry, world, double_sided, ray, cutoff).map(|(d, ..)| d)
            } else {
                raycast_geometry_entry_within(&entry.geometry, world, double_sided, ray, cutoff)
                    .map(|(d, ..)| d)
            };
            if hit_dist.is_some_and(|d| d >= 0.0 && d < cutoff) {
                return true;
            }
        }
        false
    }
}
