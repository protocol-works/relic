//! World-space bounds of scene nodes.

use glam::Mat4;

use crate::cull::transform_aabb;
use crate::raycast::Aabb;
use crate::scene::NodeId;

use super::Scene;
use super::keyed::NodeAttachment;
use super::query::{exact_geometry_world_aabb, exact_mesh_world_aabb};

impl Scene {
    /// Computes the exact world-space [`Aabb`] of a [`crate::Mesh`], [`crate::SkinnedMesh`],
    /// [`crate::Lod`], [`crate::InstancedMesh`] or [`crate::BatchedMesh`] attached to `node` (or
    /// the union of descendant geometry bounds when `node` is a non-empty [`crate::Group`]).
    ///
    /// Returns `None` if `node` is unknown or has no attached or descendant geometry.
    pub fn node_world_aabb(&self, node: NodeId) -> Option<Aabb> {
        self.graph.node(node)?;
        let worlds = self.graph.world_matrices_slice();
        if let Some(aabb) = self.direct_node_world_aabb(node, worlds) {
            return Some(aabb);
        }
        if !self.graph.has_children(node) {
            return None;
        }

        let mut union: Option<Aabb> = None;
        self.graph.for_each_descendant(node, |cand_id| {
            if let Some(child_aabb) = self.direct_node_world_aabb(cand_id, worlds) {
                union = Some(match union {
                    None => child_aabb,
                    Some(acc) => {
                        Aabb::new(acc.min.min(child_aabb.min), acc.max.max(child_aabb.max))
                    }
                });
            }
        });
        union
    }

    pub(super) fn direct_node_world_aabb(&self, node: NodeId, worlds: &[Mat4]) -> Option<Aabb> {
        let world = worlds.get(node.index()).copied().unwrap_or(Mat4::IDENTITY);
        match self.node_attachment(node)? {
            NodeAttachment::Mesh(i) => {
                let mesh_entry = self.meshes.get(i)?;
                if let Some(morphed) = mesh_entry.morphed_mesh_data() {
                    return exact_mesh_world_aabb(&morphed, world);
                }
                exact_geometry_world_aabb(&mesh_entry.geometry, world)
            }
            NodeAttachment::SkinnedMesh(i) => self.skinned_meshes.get(i)?.world_aabb(worlds),
            NodeAttachment::VatMesh(i) => Some(transform_aabb(
                self.vat_meshes.get(i)?.local_bounds(),
                world,
            )),
            #[cfg(feature = "meshlets")]
            NodeAttachment::MeshletMesh(i) => Some(transform_aabb(
                self.meshlet_meshes.get(i)?.local_bounds()?,
                world,
            )),
            NodeAttachment::Lod(i) => {
                let lod = self.lods.get(i)?;
                let mut acc: Option<Aabb> = None;
                for lvl in &lod.levels {
                    let Some(lvl_aabb) = exact_geometry_world_aabb(&lvl.geometry, world) else {
                        continue;
                    };
                    acc = Some(match acc {
                        None => lvl_aabb,
                        Some(cur) => {
                            Aabb::new(cur.min.min(lvl_aabb.min), cur.max.max(lvl_aabb.max))
                        }
                    });
                }
                acc
            }
            NodeAttachment::InstancedMesh(i) => {
                let local = self.instanced_meshes.get(i)?.mesh.local_aabb()?;
                Some(transform_aabb(local, world))
            }
            NodeAttachment::BatchedMesh(i) => {
                let local = self.batched_meshes.get(i)?.mesh.local_aabb()?;
                Some(transform_aabb(local, world))
            }
            _ => None,
        }
    }
}
