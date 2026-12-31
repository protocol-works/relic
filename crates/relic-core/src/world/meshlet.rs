//! [`crate::MeshletMesh`] registration and lookup methods on [`Scene`].

use crate::meshlet::{MeshletMesh, MeshletMeshEntry};
use crate::scene::NodeId;

use super::keyed::NodeAttachment;
use super::{Group, Scene};

impl Scene {
    /// Adds a root [`MeshletMesh`] virtualized-geometry object and returns its [`NodeId`].
    pub fn add_meshlet_mesh(&mut self, mesh: MeshletMesh) -> NodeId {
        self.push_meshlet_mesh_entry(None, mesh)
    }

    /// Adds a [`MeshletMesh`] as a child of `parent` and returns its [`NodeId`].
    pub fn add_meshlet_mesh_to(&mut self, parent: Group, mesh: MeshletMesh) -> NodeId {
        self.push_meshlet_mesh_entry(Some(parent), mesh)
    }

    fn push_meshlet_mesh_entry(&mut self, parent: Option<Group>, mesh: MeshletMesh) -> NodeId {
        self.note_added_material(&mesh.material);
        let node = match parent {
            Some(p) => self.graph.add_child(p, &mesh.name, mesh.transform),
            None => self.graph.add_root(&mesh.name, mesh.transform),
        };
        let idx = self.meshlet_meshes.len();
        self.meshlet_meshes.push(MeshletMeshEntry {
            node,
            dag: mesh.dag,
            material: mesh.material,
            instances: mesh.instances,
            lod_error_threshold_px: mesh.lod_error_threshold_px,
            debug_cluster_colors: mesh.debug_cluster_colors,
            cull_camera: mesh.cull_camera,
            double_sided: mesh.double_sided,
            cast_shadow: mesh.cast_shadow,
            receive_shadow: mesh.receive_shadow,
            frustum_culled: mesh.frustum_culled,
            visibility_mode: mesh.visibility_mode,
            material_index: mesh.material_index,
            materials: mesh.materials,
            debug_mode: mesh.debug_mode,
        });
        self.set_node_attachment(node, Some(NodeAttachment::MeshletMesh(idx)));
        node
    }

    /// Registered [`MeshletMeshEntry`] virtualized-geometry objects.
    #[inline]
    pub fn meshlet_meshes(&self) -> &[MeshletMeshEntry] {
        &self.meshlet_meshes
    }

    /// Mutable slice of registered [`MeshletMeshEntry`] virtualized-geometry objects.
    #[inline]
    pub fn meshlet_meshes_mut(&mut self) -> &mut [MeshletMeshEntry] {
        self.invalidate_transmissive_materials();
        &mut self.meshlet_meshes
    }

    /// Looks up the [`MeshletMeshEntry`] attached to `id` in `O(1)`.
    #[inline]
    pub fn meshlet_mesh(&self, id: NodeId) -> Option<&MeshletMeshEntry> {
        match self.node_attachment(id) {
            Some(NodeAttachment::MeshletMesh(i)) => self.meshlet_meshes.get(i),
            _ => None,
        }
    }

    /// Mutable access to the [`MeshletMeshEntry`] attached to `id` in `O(1)`.
    #[inline]
    pub fn meshlet_mesh_mut(&mut self, id: NodeId) -> Option<&mut MeshletMeshEntry> {
        self.invalidate_transmissive_materials();
        match self.node_attachment(id) {
            Some(NodeAttachment::MeshletMesh(i)) => self.meshlet_meshes.get_mut(i),
            _ => None,
        }
    }

    /// Removes all [`MeshletMeshEntry`] attachments (preserving vector capacity).
    pub fn clear_meshlet_meshes(&mut self) {
        if !self.meshlet_meshes.is_empty() {
            self.invalidate_transmissive_materials();
        }
        for entry in &self.meshlet_meshes {
            if let Some(slot) = self.node_attachments.get_mut(entry.node.index()) {
                *slot = None;
            }
        }
        self.meshlet_meshes.clear();
    }
}
