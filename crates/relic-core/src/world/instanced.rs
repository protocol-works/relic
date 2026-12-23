//! [`InstancedMesh`] attachments of a [`Scene`]: storage, keyed upserts, and picking through the
//! per-instance [`crate::InstanceBvh`]. [`crate::BatchedMesh`] attachments live in `batched`.

use glam::Mat4;

use crate::camera::Ray;
use crate::geometry::Geometry;
use crate::instanced::InstancedMesh;
use crate::material::StandardMaterial;
use crate::raycast::RayHit;
use crate::scene::{NodeId, Transform};
use crate::view::Key3d;

use super::keyed::NodeAttachment;
use super::query::{is_node_or_descendant, raycast_geometry_entry_within};
use super::{Group, NodeMut, Scene};

mod batched;

pub use batched::BatchedMeshEntry;

/// Stored [`InstancedMesh`] attachment for a node in [`Scene`].
#[derive(Clone, Debug)]
pub struct InstancedMeshEntry {
    /// Owning scene-graph node.
    pub node: NodeId,
    /// The instances.
    pub mesh: InstancedMesh,
}

/// Nearest instance of `mesh` that `ray` hits closer than `max_distance`, with `world` the world
/// matrix of `node`. [`RayHit::instance_id`] is the instance's index in `mesh`.
pub(super) fn raycast_instances(
    node: NodeId,
    mesh: &InstancedMesh,
    double_sided: bool,
    ray: &Ray,
    world: Mat4,
    max_distance: f32,
) -> Option<RayHit<NodeId>> {
    let is_identity = world == Mat4::IDENTITY;
    let (local_origin, local_dir) = if is_identity {
        (ray.origin, ray.dir)
    } else {
        let inv_ray = crate::raycast::InverseWorldRay::new(ray, world, max_distance)?;
        (inv_ray.local_origin, inv_ray.local_dir_unnorm)
    };
    raycast_instances_local(
        node,
        mesh,
        double_sided,
        ray,
        world,
        is_identity,
        local_origin,
        local_dir,
        max_distance,
    )
}

pub(super) fn raycast_instances_local(
    node: NodeId,
    mesh: &InstancedMesh,
    double_sided: bool,
    ray: &Ray,
    world: Mat4,
    is_identity: bool,
    local_origin: glam::Vec3,
    local_dir: glam::Vec3,
    max_distance: f32,
) -> Option<RayHit<NodeId>> {
    let geometry = mesh.pick_geometry();
    let matrices = mesh.matrices();
    let mut surface = None;
    // The node's inverse is affine, so a distance along the local ray is the same distance
    // along the world ray.
    let (instance, distance) = mesh.spatial_index().raycast(
        local_origin,
        local_dir,
        max_distance,
        |instance, nearest| {
            let inst_mat = matrices[instance as usize];
            let matrix = if is_identity {
                inst_mat
            } else {
                world * inst_mat
            };
            let (distance, normal, uv, face_index) =
                raycast_geometry_entry_within(geometry, matrix, double_sided, ray, nearest)?;
            (distance < nearest).then(|| {
                surface = Some((normal, uv, face_index));
                distance
            })
        },
    )?;
    let (normal, uv, face_index) = surface?;
    Some(RayHit {
        tag: node,
        distance,
        point: ray.at(distance),
        normal,
        uv,
        face_index,
        instance_id: Some(instance),
    })
}

/// Whether a surface of material `m` hides what is behind it.
fn is_opaque(m: &StandardMaterial) -> bool {
    !m.is_transparent() && !m.is_transmissive() && !m.wireframe && m.depth_write
}

impl InstancedMeshEntry {
    /// Nearest instance `ray` hits closer than `max_distance`, with `world` the world matrix of
    /// [`Self::node`].
    fn raycast(&self, ray: &Ray, world: Mat4, max_distance: f32) -> Option<RayHit<NodeId>> {
        let double_sided = self.mesh.material.double_sided;
        raycast_instances(
            self.node,
            &self.mesh,
            double_sided,
            ray,
            world,
            max_distance,
        )
    }
}

impl Scene {
    /// Adds a root [`InstancedMesh`] and returns its [`NodeId`]. Move the whole set of instances
    /// with [`Self::transform_mut`].
    pub fn add_instanced_mesh(&mut self, mesh: InstancedMesh) -> NodeId {
        let node = self.graph.add_root(&mesh.name, Transform::IDENTITY);
        self.attach_instanced_mesh_on_node(node, mesh);
        node
    }

    /// Adds an [`InstancedMesh`] as a child of `parent` and returns its [`NodeId`].
    pub fn add_instanced_mesh_to(&mut self, parent: Group, mesh: InstancedMesh) -> NodeId {
        let node = self
            .graph
            .add_child(parent, &mesh.name, Transform::IDENTITY);
        self.attach_instanced_mesh_on_node(node, mesh);
        node
    }

    fn attach_instanced_mesh_on_node(&mut self, node: NodeId, mesh: InstancedMesh) {
        self.note_added_material(&mesh.material);
        let idx = self.instanced_meshes.len();
        self.instanced_meshes
            .push(InstancedMeshEntry { node, mesh });
        self.set_node_attachment(node, Some(NodeAttachment::InstancedMesh(idx)));
    }

    /// Registered [`InstancedMesh`] attachments.
    pub fn instanced_meshes(&self) -> &[InstancedMeshEntry] {
        &self.instanced_meshes
    }

    /// Looks up the [`InstancedMesh`] attached to `id` in `O(1)`.
    pub fn instanced_mesh(&self, id: NodeId) -> Option<&InstancedMesh> {
        match self.node_attachment(id) {
            Some(NodeAttachment::InstancedMesh(i)) => self.instanced_meshes.get(i).map(|e| &e.mesh),
            _ => None,
        }
    }

    /// Mutable access to the [`InstancedMesh`] attached to `id` in `O(1)`.
    pub fn instanced_mesh_mut(&mut self, id: NodeId) -> Option<&mut InstancedMesh> {
        self.invalidate_transmissive_materials();
        match self.node_attachment(id) {
            Some(NodeAttachment::InstancedMesh(i)) => {
                self.instanced_meshes.get_mut(i).map(|e| &mut e.mesh)
            }
            _ => None,
        }
    }

    fn upsert_instanced_mesh_inner(
        &mut self,
        parent: Option<NodeId>,
        key: Key3d,
        geometry: Geometry,
        material: StandardMaterial,
        count: usize,
    ) -> NodeMut<'_> {
        let (id, is_new) = self.ensure_keyed_node(parent, key, Transform::IDENTITY);
        if !is_new
            && let Some(NodeAttachment::InstancedMesh(idx)) = self.node_attachment(id)
            && let Some(entry) = self.instanced_meshes.get_mut(idx)
        {
            let trans_changed =
                (entry.mesh.material.transmission > 0.0) != (material.transmission > 0.0);
            entry.mesh.set_geometry(geometry);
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
        self.attach_instanced_mesh_on_node(id, InstancedMesh::new(geometry, material, count));
        NodeMut { scene: self, id }
    }

    /// Upserts a root [`InstancedMesh`] of `count` instances bound to `key`.
    ///
    /// An existing mesh under `key` keeps its instances (grown or shrunk to `count`), so
    /// re-stating the same matrices with [`InstancedMesh::set_matrix_at`] uploads nothing.
    /// Reach the instances through [`NodeMut::instances`].
    pub fn upsert_instanced_mesh(
        &mut self,
        key: impl Into<Key3d>,
        geometry: impl Into<Geometry>,
        material: impl Into<StandardMaterial>,
        count: usize,
    ) -> NodeMut<'_> {
        self.upsert_instanced_mesh_inner(None, key.into(), geometry.into(), material.into(), count)
    }

    /// Upserts a child [`InstancedMesh`] of `count` instances bound to `key` under `parent_key`
    /// (see [`Self::upsert_instanced_mesh`]).
    pub fn upsert_instanced_mesh_in(
        &mut self,
        parent_key: impl Into<Key3d>,
        key: impl Into<Key3d>,
        geometry: impl Into<Geometry>,
        material: impl Into<StandardMaterial>,
        count: usize,
    ) -> NodeMut<'_> {
        let parent = self.node_id_of(parent_key);
        self.upsert_instanced_mesh_inner(
            parent,
            key.into(),
            geometry.into(),
            material.into(),
            count,
        )
    }

    /// Replaces `best` with the nearest instance `ray` hits within `max_distance`, if one is closer.
    pub(super) fn pick_instanced(
        &self,
        ray: &Ray,
        max_distance: f32,
        best: &mut Option<RayHit<NodeId>>,
    ) {
        let worlds = self.graph.world_matrices_slice();
        for entry in &self.instanced_meshes {
            if !entry.mesh.pickable || !self.graph.world_visible(entry.node) {
                continue;
            }
            let world = worlds
                .get(entry.node.index())
                .copied()
                .unwrap_or(Mat4::IDENTITY);
            let nearest = best.map_or(max_distance, |hit| hit.distance.min(max_distance));
            if let Some(hit) = entry.raycast(ray, world, nearest)
                && hit.distance <= max_distance
                && best.is_none_or(|bh| hit.distance < bh.distance)
            {
                *best = Some(hit);
            }
        }
    }

    /// Whether an opaque, pickable instance blocks `ray` before `cutoff`.
    pub(super) fn instanced_occludes(
        &self,
        ray: &Ray,
        cutoff: f32,
        ignore_node: Option<NodeId>,
    ) -> bool {
        let worlds = self.graph.world_matrices_slice();
        self.instanced_meshes.iter().any(|entry| {
            entry.mesh.pickable
                && is_opaque(&entry.mesh.material)
                && self.graph.world_visible(entry.node)
                && !ignore_node.is_some_and(|ig| is_node_or_descendant(&self.graph, entry.node, ig))
                && entry
                    .raycast(
                        ray,
                        worlds
                            .get(entry.node.index())
                            .copied()
                            .unwrap_or(Mat4::IDENTITY),
                        cutoff,
                    )
                    .is_some_and(|hit| hit.distance >= 0.0)
        })
    }
}

impl NodeMut<'_> {
    /// The [`InstancedMesh`] attached to this node, to place and tint its instances.
    pub fn instances(&mut self) -> Option<&mut InstancedMesh> {
        self.scene.instanced_mesh_mut(self.id)
    }
}
