//! Line-of-sight anchor occlusion testing for [`super::Scene`].

use glam::{Mat4, Vec3};

use crate::camera::{Camera, Projection, Ray};
use crate::material::BlendMode;
use crate::raycast::ColliderShape;
use crate::scene::NodeId;

use super::{
    Scene, is_mesh_entry_opaque, is_node_or_descendant, pierces_local_aabb_within,
    raycast_geometry_entry_within, raycast_morphed_mesh_entry,
};

impl Scene {
    pub(super) fn is_anchor_occluded(
        &self,
        camera: &Camera,
        world_point: Vec3,
        ignore_node: Option<NodeId>,
    ) -> bool {
        let (ray, max_ray_dist) = match camera.projection {
            Projection::Perspective { .. } | Projection::AsymmetricPerspective { .. } => {
                let delta = world_point - camera.eye;
                let dist = delta.length();
                if dist <= 1e-4 {
                    return false;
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
                    return false;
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
        if cutoff <= 0.0 {
            return false;
        }

        let worlds = self.graph.world_matrices_slice();
        let _ = self.graph.world_visibility_slice();
        if self.instanced_occludes(&ray, cutoff, ignore_node)
            || self.batched_occludes(&ray, cutoff, ignore_node)
        {
            return true;
        }

        if self.meshes.len() >= super::pick_tlas::TLAS_MIN_MESHES {
            let occluded = self.mesh_pick_tlas.with_valid(
                &self.graph,
                &self.node_attachments,
                self.meshes_tlas_revision,
                &self.meshes,
                worlds,
                |tlas| {
                    tlas.traverse_any(&ray, cutoff, |entry_idx| {
                        let entry = &self.meshes[entry_idx];
                        if !entry.pickable
                            || !is_mesh_entry_opaque(entry)
                            || !self.graph.world_visible(entry.node)
                            || ignore_node.is_some_and(|ig| {
                                is_node_or_descendant(&self.graph, entry.node, ig)
                            })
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
                                .raycast_world_within(&ray, local_aabb, world, double_sided, cutoff)
                                .map(|h| h.distance)
                        } else if entry.has_active_morphs() {
                            raycast_morphed_mesh_entry(entry, world, double_sided, &ray, cutoff)
                                .map(|(d, ..)| d)
                        } else {
                            raycast_geometry_entry_within(
                                &entry.geometry,
                                world,
                                double_sided,
                                &ray,
                                cutoff,
                            )
                            .map(|(d, ..)| d)
                        };
                        hit_dist.is_some_and(|d| d >= 0.0 && d < cutoff)
                    })
                },
            );
            if let Some(hit) = occluded {
                if hit {
                    return true;
                }
            } else if self.meshes_linearly_occlude(worlds, &ray, cutoff, ignore_node) {
                return true;
            }
        } else if self.meshes_linearly_occlude(worlds, &ray, cutoff, ignore_node) {
            return true;
        }

        for lod in &self.lods {
            if !lod.pickable
                || lod.material.is_transparent()
                || lod.material.is_transmissive()
                || lod.material.wireframe
                || !lod.material.depth_write
                || !self.graph.world_visible(lod.node)
                || ignore_node.is_some_and(|ig| is_node_or_descendant(&self.graph, lod.node, ig))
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
                &ray,
                cutoff,
            )
            .is_some_and(|(d, ..)| d >= 0.0 && d < cutoff)
            {
                return true;
            }
        }

        for skinned in &self.skinned_meshes {
            if !skinned.pickable
                || skinned.material.is_transparent()
                || skinned.material.is_transmissive()
                || skinned.material.wireframe
                || !skinned.material.depth_write
                || !self.graph.world_visible(skinned.node)
                || ignore_node
                    .is_some_and(|ig| is_node_or_descendant(&self.graph, skinned.node, ig))
            {
                continue;
            }
            if skinned
                .raycast_deformed_world(worlds, &ray, skinned.material.double_sided, cutoff, false)
                .is_some_and(|(d, ..)| d >= 0.0 && d < cutoff)
            {
                return true;
            }
        }

        for vat in &self.vat_meshes {
            if !vat.pickable
                || vat.material.is_transparent()
                || vat.material.is_transmissive()
                || vat.material.wireframe
                || !vat.material.depth_write
                || !self.graph.world_visible(vat.node)
                || ignore_node.is_some_and(|ig| is_node_or_descendant(&self.graph, vat.node, ig))
            {
                continue;
            }
            let world = worlds
                .get(vat.node.index())
                .copied()
                .unwrap_or(Mat4::IDENTITY);
            let local_aabb = vat.local_bounds();
            if !pierces_local_aabb_within(&ray, &local_aabb, world, cutoff) {
                continue;
            }
            if let Some(deformed) = vat.decoded_control_mesh(&self.textures)
                && deformed
                    .raycast_world_with_aabb(&ray, &local_aabb, world, vat.is_double_sided())
                    .is_some_and(|h| h.distance >= 0.0 && h.distance < cutoff)
            {
                return true;
            }
        }

        for sprite in &self.sprites {
            if !sprite.pickable
                || sprite.blend_mode != BlendMode::Opaque
                || sprite.color[3] < 1.0
                || !self.graph.world_visible(sprite.node)
                || ignore_node.is_some_and(|ig| is_node_or_descendant(&self.graph, sprite.node, ig))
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
            if shape.raycast(&ray).is_some_and(|d| d >= 0.0 && d < cutoff) {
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
                || !self.graph.world_visible(entry.node)
                || ignore_node.is_some_and(|ig| is_node_or_descendant(&self.graph, entry.node, ig))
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
