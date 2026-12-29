//! [`BatchedMesh`] attachments of a [`Scene`]: storage, keyed upserts, and picking through the
//! spatial index of each geometry's instances.

use glam::Mat4;

use crate::batched::BatchedMesh;
use crate::camera::Ray;
use crate::geometry::Geometry;
use crate::material::StandardMaterial;
use crate::raycast::{InverseWorldRay, RayHit};
use crate::scene::{NodeId, Transform};
use crate::view::Key3d;

use super::super::keyed::NodeAttachment;
use super::super::query::is_node_or_descendant;
use super::super::{Group, NodeMut, Scene};
use super::{is_opaque, raycast_instances_local};

/// Stored [`BatchedMesh`] attachment for a node in [`Scene`].
#[derive(Clone, Debug)]
pub struct BatchedMeshEntry {
    /// Owning scene-graph node.
    pub node: NodeId,
    /// The geometries and their instances.
    pub mesh: BatchedMesh,
}

impl BatchedMeshEntry {
    /// Nearest instance of any geometry that `ray` hits closer than `max_distance`, with
    /// `world` the world matrix of [`Self::node`]. The hit names the instance by its id in the
    /// batch.
    fn raycast(&self, ray: &Ray, world: Mat4, max_distance: f32) -> Option<RayHit<NodeId>> {
        let geom_count = self.mesh.geometry_count();
        if geom_count == 0 {
            return None;
        }
        let is_identity = world == Mat4::IDENTITY;
        let (local_origin, local_dir) = if is_identity {
            (ray.origin, ray.dir)
        } else {
            let inv_ray = InverseWorldRay::new(ray, world, max_distance)?;
            (inv_ray.local_origin, inv_ray.local_dir_unnorm)
        };
        let double_sided = self.mesh.material.double_sided;

        if geom_count == 1 {
            let part = self.mesh.part(0)?;
            let mut hit = raycast_instances_local(
                self.node,
                part.instances(),
                double_sided,
                ray,
                world,
                is_identity,
                local_origin,
                local_dir,
                max_distance,
            )?;
            let ids = part.instance_ids();
            hit.instance_id = hit.instance_id.and_then(|i| ids.get(i as usize).copied());
            return Some(hit);
        }

        // Unified single-BVH traversal across all geometry parts (avoids traversing N overlapping
        // per-part BVHs on mixed scatters).
        let mut surface = None;
        let (instance_id, distance) = self.mesh.pick_spatial_index().raycast(
            local_origin,
            local_dir,
            max_distance,
            |instance_id, nearest| {
                let (geom_id, local_idx) = self.mesh.locate_instance(instance_id)?;
                let part = self.mesh.part(geom_id)?;
                let inst_mat = *part.matrices().get(local_idx)?;
                let matrix = if is_identity {
                    inst_mat
                } else {
                    world * inst_mat
                };
                let (distance, normal, uv, face_index) =
                    crate::world::raycast_geometry_entry_within(
                        part.instances().pick_geometry(),
                        matrix,
                        double_sided,
                        ray,
                        nearest,
                    )?;
                (distance < nearest).then(|| {
                    surface = Some((normal, uv, face_index));
                    distance
                })
            },
        )?;
        let (normal, uv, face_index) = surface?;
        Some(RayHit {
            tag: self.node,
            distance,
            point: ray.at(distance),
            normal,
            uv,
            face_index,
            instance_id: Some(instance_id),
        })
    }
}

impl Scene {
    /// Adds a root [`BatchedMesh`] and returns its [`NodeId`]. Move every instance at once with
    /// [`Self::transform_mut`].
    pub fn add_batched_mesh(&mut self, mesh: BatchedMesh) -> NodeId {
        let node = self.graph.add_root(&mesh.name, Transform::IDENTITY);
        self.attach_batched_mesh_on_node(node, mesh);
        node
    }

    /// Adds a [`BatchedMesh`] as a child of `parent` and returns its [`NodeId`].
    pub fn add_batched_mesh_to(&mut self, parent: Group, mesh: BatchedMesh) -> NodeId {
        let node = self
            .graph
            .add_child(parent, &mesh.name, Transform::IDENTITY);
        self.attach_batched_mesh_on_node(node, mesh);
        node
    }

    fn attach_batched_mesh_on_node(&mut self, node: NodeId, mesh: BatchedMesh) {
        self.note_added_material(&mesh.material);
        let idx = self.batched_meshes.len();
        self.batched_meshes.push(BatchedMeshEntry { node, mesh });
        self.set_node_attachment(node, Some(NodeAttachment::BatchedMesh(idx)));
    }

    /// Registered [`BatchedMesh`] attachments.
    pub fn batched_meshes(&self) -> &[BatchedMeshEntry] {
        &self.batched_meshes
    }

    /// Looks up the [`BatchedMesh`] attached to `id` in `O(1)`.
    pub fn batched_mesh(&self, id: NodeId) -> Option<&BatchedMesh> {
        match self.node_attachment(id) {
            Some(NodeAttachment::BatchedMesh(i)) => self.batched_meshes.get(i).map(|e| &e.mesh),
            _ => None,
        }
    }

    /// Mutable access to the [`BatchedMesh`] attached to `id` in `O(1)`.
    pub fn batched_mesh_mut(&mut self, id: NodeId) -> Option<&mut BatchedMesh> {
        self.invalidate_transmissive_materials();
        match self.node_attachment(id) {
            Some(NodeAttachment::BatchedMesh(i)) => {
                self.batched_meshes.get_mut(i).map(|e| &mut e.mesh)
            }
            _ => None,
        }
    }

    fn upsert_batched_mesh_inner(
        &mut self,
        parent: Option<NodeId>,
        key: Key3d,
        geometries: impl IntoIterator<Item = impl Into<Geometry>>,
        material: StandardMaterial,
        count: usize,
    ) -> NodeMut<'_> {
        let (id, is_new) = self.ensure_keyed_node(parent, key, Transform::IDENTITY);
        if !is_new
            && let Some(NodeAttachment::BatchedMesh(idx)) = self.node_attachment(id)
            && let Some(entry) = self.batched_meshes.get_mut(idx)
        {
            let trans_changed =
                (entry.mesh.material.transmission > 0.0) != (material.transmission > 0.0);
            entry.mesh.set_geometries(geometries);
            entry.mesh.material = material;
            entry.mesh.set_instance_count(count);
            if trans_changed {
                self.invalidate_transmissive_materials();
            }
            return NodeMut { scene: self, id };
        }
        if !is_new {
            self.detach_node_attachment(id);
        }
        let mut mesh = BatchedMesh::from_geometries(geometries, material);
        mesh.set_instance_count(count);
        self.attach_batched_mesh_on_node(id, mesh);
        NodeMut { scene: self, id }
    }

    /// Upserts a root [`BatchedMesh`] of `geometries` and `count` instances bound to `key`.
    ///
    /// An existing batch under `key` keeps its instances (grown or shrunk to `count`), so
    /// re-stating the same instances with [`BatchedMesh::set_instance_at`] uploads nothing.
    /// New instances draw the first geometry until they are placed. Reach the batch through
    /// [`NodeMut::batch`].
    pub fn upsert_batched_mesh(
        &mut self,
        key: impl Into<Key3d>,
        geometries: impl IntoIterator<Item = impl Into<Geometry>>,
        material: impl Into<StandardMaterial>,
        count: usize,
    ) -> NodeMut<'_> {
        self.upsert_batched_mesh_inner(None, key.into(), geometries, material.into(), count)
    }

    /// Upserts a child [`BatchedMesh`] bound to `key` under `parent_key` (see
    /// [`Self::upsert_batched_mesh`]).
    pub fn upsert_batched_mesh_in(
        &mut self,
        parent_key: impl Into<Key3d>,
        key: impl Into<Key3d>,
        geometries: impl IntoIterator<Item = impl Into<Geometry>>,
        material: impl Into<StandardMaterial>,
        count: usize,
    ) -> NodeMut<'_> {
        let parent = self.node_id_of(parent_key);
        self.upsert_batched_mesh_inner(parent, key.into(), geometries, material.into(), count)
    }

    fn batched_world(&self, entry: &BatchedMeshEntry) -> Mat4 {
        self.graph
            .world_matrices_slice()
            .get(entry.node.index())
            .copied()
            .unwrap_or(Mat4::IDENTITY)
    }

    /// Replaces `best` with the nearest batched instance `ray` hits within `max_distance`, if one is closer.
    pub(in super::super) fn pick_batched(
        &self,
        ray: &Ray,
        max_distance: f32,
        best: &mut Option<RayHit<NodeId>>,
    ) {
        for entry in &self.batched_meshes {
            if !entry.mesh.pickable || !self.graph.world_visible(entry.node) {
                continue;
            }
            let nearest = best.map_or(max_distance, |hit| hit.distance.min(max_distance));
            if let Some(hit) = entry.raycast(ray, self.batched_world(entry), nearest)
                && hit.distance <= max_distance
                && best.is_none_or(|bh| hit.distance < bh.distance)
            {
                *best = Some(hit);
            }
        }
    }

    /// Whether an opaque, pickable batched instance blocks `ray` before `cutoff`.
    pub(in super::super) fn batched_occludes(
        &self,
        ray: &Ray,
        cutoff: f32,
        ignore_node: Option<NodeId>,
    ) -> bool {
        self.batched_meshes.iter().any(|entry| {
            entry.mesh.pickable
                && is_opaque(&entry.mesh.material)
                && self.graph.world_visible(entry.node)
                && !ignore_node.is_some_and(|ig| is_node_or_descendant(&self.graph, entry.node, ig))
                && entry
                    .raycast(ray, self.batched_world(entry), cutoff)
                    .is_some_and(|hit| hit.distance >= 0.0)
        })
    }
}

impl NodeMut<'_> {
    /// The [`BatchedMesh`] attached to this node, to add, place and tint its instances.
    pub fn batch(&mut self) -> Option<&mut BatchedMesh> {
        self.scene.batched_mesh_mut(self.id)
    }
}
