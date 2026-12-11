//! Which GPU skinning buffers belong to which [`SkinnedMeshEntry`], and when they are out of date.

use std::collections::HashMap;
use std::sync::Arc;

use relic_core::{MeshData, NodeId, SkinnedMeshEntry};

/// GPU work a [`SkinnedMeshEntry`] needs before it can be drawn this frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum SkinUpload {
    /// Nothing: the uploaded buffers match the entry.
    None,
    /// Morph weights changed: rewrite the vertex buffer, the index buffer still matches.
    Vertices,
    /// First draw, or the base mesh was replaced: upload vertices and indices.
    Mesh,
}

/// Where a [`SkinnedMeshEntry`] lives in the skinned pass and what has to be uploaded first.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct SkinSlot {
    /// Skinned-pass mesh id of the entry's buffers.
    pub(super) mesh_id: u64,
    /// Triangles in the entry's base mesh.
    pub(super) tri_count: u64,
    /// Upload owed before the buffers are drawn.
    pub(super) upload: SkinUpload,
}

/// Uploaded state of one skinned mesh, tagged with the frame it was last drawn in.
#[derive(Debug)]
struct Uploaded {
    mesh_id: u64,
    /// The mesh the buffers were built from. Holding it keeps its address taken, so a
    /// replacement mesh can never be mistaken for it by landing in the same allocation.
    base_mesh: Arc<MeshData>,
    morph_generation: u64,
    last_used: u64,
}

/// Cache of skinned-pass mesh ids keyed by the node a [`SkinnedMeshEntry`] is attached to.
#[derive(Debug)]
pub(super) struct SkinCache {
    entries: HashMap<NodeId, Uploaded>,
    next_mesh_id: u64,
}

impl Default for SkinCache {
    fn default() -> Self {
        Self {
            entries: HashMap::new(),
            next_mesh_id: 1,
        }
    }
}

impl SkinCache {
    /// The slot of `entry`, marked as drawn in `frame`, recording `entry`'s current mesh and
    /// morph weights as uploaded: the caller must perform [`SkinSlot::upload`].
    pub(super) fn sync(&mut self, entry: &SkinnedMeshEntry, frame: u64) -> SkinSlot {
        let tri_count = (entry.base_mesh.indices.len() / 3) as u64;
        if let Some(uploaded) = self.entries.get_mut(&entry.node) {
            uploaded.last_used = frame;
            let upload = if !Arc::ptr_eq(&uploaded.base_mesh, &entry.base_mesh) {
                uploaded.base_mesh = Arc::clone(&entry.base_mesh);
                SkinUpload::Mesh
            } else if uploaded.morph_generation != entry.morph_generation {
                SkinUpload::Vertices
            } else {
                SkinUpload::None
            };
            uploaded.morph_generation = entry.morph_generation;
            return SkinSlot {
                mesh_id: uploaded.mesh_id,
                tri_count,
                upload,
            };
        }

        let mesh_id = self.next_mesh_id;
        self.next_mesh_id += 1;
        self.entries.insert(
            entry.node,
            Uploaded {
                mesh_id,
                base_mesh: Arc::clone(&entry.base_mesh),
                morph_generation: entry.morph_generation,
                last_used: frame,
            },
        );
        SkinSlot {
            mesh_id,
            tri_count,
            upload: SkinUpload::Mesh,
        }
    }

    /// Drops every entry whose last-drawn frame fails `fresh`, and every entry whose mesh nothing
    /// but the cache still holds (its skinned mesh was removed or given another mesh, so these
    /// buffers cannot be drawn again). `released` receives the mesh id of each dropped entry.
    pub(super) fn retain_fresh(
        &mut self,
        fresh: impl Fn(u64) -> bool,
        mut released: impl FnMut(u64),
    ) {
        self.entries.retain(|_, uploaded| {
            let keep = fresh(uploaded.last_used) && Arc::strong_count(&uploaded.base_mesh) > 1;
            if !keep {
                released(uploaded.mesh_id);
            }
            keep
        });
    }

    /// Forgets every entry without reporting it (the skinned pass itself was dropped).
    pub(super) fn clear(&mut self) {
        self.entries.clear();
    }
}

#[cfg(test)]
mod tests {
    use relic_core::{Scene, Skeleton, SkinnedMesh, StandardMaterial, Vertex};

    use super::*;

    /// A strip of `triangles` triangles.
    fn strip(triangles: u16) -> MeshData {
        let vertices = (0..triangles + 2)
            .map(|i| Vertex {
                pos: [f32::from(i / 2), f32::from(i % 2), 0.0],
                normal: [0.0, 0.0, 1.0],
                uv: [0.0, 0.0],
            })
            .collect();
        let indices = (0..triangles).flat_map(|i| [i, i + 1, i + 2]).collect();
        MeshData::new(vertices, indices)
    }

    /// A scene holding one skinned mesh built from `mesh`.
    fn scene_with(mesh: MeshData) -> (Scene, NodeId) {
        let mut scene = Scene::new();
        let node = add_skin(&mut scene, mesh);
        (scene, node)
    }

    fn add_skin(scene: &mut Scene, mesh: MeshData) -> NodeId {
        let vertex_count = mesh.vertices.len();
        scene.add_skinned_mesh(SkinnedMesh::new(
            mesh,
            vec![[0; 4]; vertex_count],
            vec![[1.0, 0.0, 0.0, 0.0]; vertex_count],
            Skeleton::new(Vec::new(), Vec::new()),
            StandardMaterial::default(),
        ))
    }

    /// A weak handle to the mesh the scene's skinned mesh currently holds.
    fn base_mesh(scene: &Scene, node: NodeId) -> std::sync::Weak<MeshData> {
        scene
            .skinned_mesh(node)
            .map_or_else(std::sync::Weak::new, |entry| {
                Arc::downgrade(&entry.base_mesh)
            })
    }

    fn sync(cache: &mut SkinCache, scene: &Scene, node: NodeId, frame: u64) -> SkinSlot {
        let entry = scene.skinned_mesh(node);
        assert!(entry.is_some(), "the skinned mesh is attached");
        entry.map_or(
            SkinSlot {
                mesh_id: 0,
                tri_count: 0,
                upload: SkinUpload::None,
            },
            |entry| cache.sync(entry, frame),
        )
    }

    #[test]
    fn an_unchanged_mesh_is_uploaded_once() {
        let (scene, node) = scene_with(strip(3));
        let mut cache = SkinCache::default();
        let first = sync(&mut cache, &scene, node, 0);
        assert_eq!((first.upload, first.tri_count), (SkinUpload::Mesh, 3));
        let again = sync(&mut cache, &scene, node, 1);
        assert_eq!(again.upload, SkinUpload::None);
        assert_eq!(again.mesh_id, first.mesh_id);
    }

    #[test]
    fn changed_morph_weights_rewrite_only_the_vertices() {
        let (mut scene, node) = scene_with(strip(3));
        let mut cache = SkinCache::default();
        sync(&mut cache, &scene, node, 0);
        if let Some(entry) = scene.skinned_mesh_mut(node) {
            entry.morph_generation += 1;
        }
        assert_eq!(
            sync(&mut cache, &scene, node, 1).upload,
            SkinUpload::Vertices
        );
        assert_eq!(sync(&mut cache, &scene, node, 2).upload, SkinUpload::None);
    }

    #[test]
    fn the_uploaded_mesh_stays_alive_until_its_replacement_is_seen() {
        let (mut scene, node) = scene_with(strip(3));
        let alive = base_mesh(&scene, node);
        let mut cache = SkinCache::default();
        let first = sync(&mut cache, &scene, node, 0);

        // The scene swaps the mesh in place. Until the cache has compared against the
        // replacement, the address it uploaded from must stay taken. This is the deterministic
        // check of the fix; the test below depends on the allocator reusing an address.
        if let Some(entry) = scene.skinned_mesh_mut(node) {
            entry.base_mesh = Arc::new(strip(5));
        }
        assert!(alive.upgrade().is_some());

        let replaced = sync(&mut cache, &scene, node, 1);
        assert_eq!((replaced.upload, replaced.tri_count), (SkinUpload::Mesh, 5));
        assert_eq!(replaced.mesh_id, first.mesh_id, "the slot is reused");
        assert!(alive.upgrade().is_none(), "the replaced mesh is released");
    }

    #[test]
    fn a_replaced_base_mesh_is_always_uploaded_again() {
        let (mut scene, node) = scene_with(strip(2));
        let mut cache = SkinCache::default();
        sync(&mut cache, &scene, node, 0);
        for frame in 1..64 {
            // The old mesh is dropped before the new one is allocated, so the allocator is
            // free to hand the same address back.
            let triangles = 2 + (frame % 5) as u16;
            if let Some(entry) = scene.skinned_mesh_mut(node) {
                entry.base_mesh = Arc::new(MeshData::default());
                entry.base_mesh = Arc::new(strip(triangles));
            }
            let slot = sync(&mut cache, &scene, node, frame);
            assert_eq!(
                (slot.upload, slot.tri_count),
                (SkinUpload::Mesh, u64::from(triangles)),
                "frame {frame}"
            );
            cache.retain_fresh(|_| true, |_| {});
            assert_eq!(cache.entries.len(), 1, "frame {frame}");
        }
    }

    #[test]
    fn eviction_releases_idle_slots_and_slots_whose_mesh_the_scene_dropped() {
        let (mut scene, kept) = scene_with(strip(3));
        let idle = add_skin(&mut scene, strip(4));
        let dropped = add_skin(&mut scene, strip(5));
        let alive = base_mesh(&scene, dropped);
        let mut cache = SkinCache::default();
        let idle_id = sync(&mut cache, &scene, idle, 0).mesh_id;
        let kept_id = sync(&mut cache, &scene, kept, 10).mesh_id;
        let dropped_id = sync(&mut cache, &scene, dropped, 10).mesh_id;
        // The scene lets go of one mesh and never draws that skinned mesh again.
        if let Some(entry) = scene.skinned_mesh_mut(dropped) {
            entry.base_mesh = Arc::new(strip(6));
        }

        let mut released = Vec::new();
        cache.retain_fresh(|last_used| last_used >= 5, |id| released.push(id));
        released.sort_unstable();
        let mut expected = vec![idle_id, dropped_id];
        expected.sort_unstable();
        assert_eq!(released, expected);
        assert!(alive.upgrade().is_none(), "the dropped mesh is not pinned");

        let again = sync(&mut cache, &scene, kept, 11);
        assert_eq!((again.mesh_id, again.upload), (kept_id, SkinUpload::None));
    }
}
