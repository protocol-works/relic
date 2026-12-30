//! Which GPU skinning buffers belong to which [`SkinnedMeshEntry`], and when they are out of date.

use std::sync::Arc;

use glam::{Mat4, Vec3};
use relic_core::{
    DualQuat, Frustum, MAX_SKIN_JOINTS, MeshData, NodeId, Scene, SkinnedMeshEntry, SkinningMode,
    Vertex,
};

use super::material_cache::NO_TEXTURES;
use super::offscreen;
use super::pipeline_key::mesh_pipeline_key;
use super::scratch::{
    Bounds, PrepareScratch, SkinnedItem, SkinnedPaletteUniforms, SortedItem, SortedKind,
    TransmissiveItem, TransmissiveKind,
};
use super::{FastHashMap, Renderer};
use crate::skinned::{GpuSkinVertex, SkinnedDqsDrawUniforms, SkinnedDrawUniforms, SkinnedMeshPass};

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
    /// Number of the upload the buffers hold once [`Self::upload`] is done. Every upload gets a
    /// new one, so equal revisions mean equal vertices.
    pub(super) revision: u64,
    /// Triangles in the entry's base mesh.
    pub(super) tri_count: u64,
    /// Upload owed before the buffers are drawn.
    pub(super) upload: SkinUpload,
}

/// Uploaded state of one skinned mesh, tagged with the frame it was last drawn in.
#[derive(Debug)]
struct Uploaded {
    mesh_id: u64,
    revision: u64,
    /// The mesh the buffers were built from. Holding it keeps its address taken, so a
    /// replacement mesh can never be mistaken for it by landing in the same allocation. The same
    /// goes for the skin.
    base_mesh: Arc<MeshData>,
    joints: Arc<[[u16; 4]]>,
    weights: Arc<[[f32; 4]]>,
    morph_generation: u64,
    last_used: u64,
}

impl Uploaded {
    /// Whether the buffers were built from the mesh and skin of `entry`, whatever its morphs.
    fn is_mesh_of(&self, entry: &SkinnedMeshEntry) -> bool {
        Arc::ptr_eq(&self.base_mesh, &entry.base_mesh)
            && Arc::ptr_eq(&self.joints, &entry.joints)
            && Arc::ptr_eq(&self.weights, &entry.weights)
    }
}

/// Cache of skinned-pass mesh ids keyed by `(scene_id, node)` so multiple resident scenes never
/// collide on recycled [`NodeId`]s.
#[derive(Debug)]
pub(super) struct SkinCache {
    entries: FastHashMap<(u64, NodeId), Uploaded>,
    next_mesh_id: u64,
    next_revision: u64,
}

impl Default for SkinCache {
    fn default() -> Self {
        Self {
            entries: FastHashMap::default(),
            next_mesh_id: 1,
            next_revision: 1,
        }
    }
}

impl SkinCache {
    /// Returns `true` if `entry` is already uploaded and up to date (stamping `last_used = frame`).
    pub(super) fn touch_current(
        &mut self,
        scene_id: u64,
        entry: &SkinnedMeshEntry,
        frame: u64,
    ) -> bool {
        if let Some(uploaded) = self.entries.get_mut(&(scene_id, entry.node))
            && uploaded.is_mesh_of(entry)
            && uploaded.morph_generation == entry.morph_generation
        {
            uploaded.last_used = frame;
            return true;
        }
        false
    }

    /// Whether `(scene_id, node)` has buffers that were used in `frame`, whatever mesh they hold.
    pub(super) fn used_in(&self, scene_id: u64, node: NodeId, frame: u64) -> bool {
        self.entries
            .get(&(scene_id, node))
            .is_some_and(|uploaded| uploaded.last_used == frame)
    }

    /// The slot of `entry`, marked as drawn in `frame`, recording `entry`'s current mesh and
    /// morph weights as uploaded: the caller must perform [`SkinSlot::upload`].
    pub(super) fn sync(&mut self, scene_id: u64, entry: &SkinnedMeshEntry, frame: u64) -> SkinSlot {
        let tri_count = (entry.base_mesh.indices.len() / 3) as u64;
        if let Some(uploaded) = self.entries.get_mut(&(scene_id, entry.node)) {
            uploaded.last_used = frame;
            let upload = if !uploaded.is_mesh_of(entry) {
                uploaded.base_mesh = Arc::clone(&entry.base_mesh);
                uploaded.joints = Arc::clone(&entry.joints);
                uploaded.weights = Arc::clone(&entry.weights);
                SkinUpload::Mesh
            } else if uploaded.morph_generation != entry.morph_generation {
                SkinUpload::Vertices
            } else {
                SkinUpload::None
            };
            uploaded.morph_generation = entry.morph_generation;
            if upload != SkinUpload::None {
                uploaded.revision = self.next_revision;
                self.next_revision += 1;
            }
            return SkinSlot {
                mesh_id: uploaded.mesh_id,
                revision: uploaded.revision,
                tri_count,
                upload,
            };
        }

        let mesh_id = self.next_mesh_id;
        self.next_mesh_id += 1;
        let revision = self.next_revision;
        self.next_revision += 1;
        self.entries.insert(
            (scene_id, entry.node),
            Uploaded {
                mesh_id,
                revision,
                base_mesh: Arc::clone(&entry.base_mesh),
                joints: Arc::clone(&entry.joints),
                weights: Arc::clone(&entry.weights),
                morph_generation: entry.morph_generation,
                last_used: frame,
            },
        );
        SkinSlot {
            mesh_id,
            revision,
            tri_count,
            upload: SkinUpload::Mesh,
        }
    }

    /// Drops every entry whose last-drawn frame fails `fresh`, and every entry whose mesh nothing
    /// but the cache still holds (its skinned mesh was removed or given another mesh, so these
    /// buffers cannot be drawn again). A mesh something else still holds, such as a second
    /// skinned mesh sharing it or a loaded asset, waits for `fresh` instead. `released` receives the mesh id of each dropped entry.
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

    #[cfg(test)]
    pub(super) fn clear(&mut self) {
        self.entries.clear();
    }
}

impl Renderer {
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors collect_vat_meshes view-collection inputs"
    )]
    pub(super) fn collect_skinned_meshes(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene,
        worlds: &[Mat4],
        camera: &relic_core::Camera,
        camera_frustum: &Frustum,
        mirror_pass: bool,
        collect_shadow_casters: bool,
        max_draw_distance: Option<f32>,
        is_node_outlined: impl Fn(NodeId) -> bool,
        frame: u64,
        scratch: &mut PrepareScratch,
        caster_bounds: &mut Bounds,
    ) {
        let eye = camera.eye;
        let forward = camera.forward();
        let scene_id = scene.id();
        let world_of = |node: NodeId| worlds.get(node.index()).copied().unwrap_or(Mat4::IDENTITY);
        let visible_nodes = scene.graph().world_visibility_slice();
        let view_depth = |pos: Vec3| (pos - eye).dot(forward);
        for entry in scene.skinned_meshes() {
            if (mirror_pass && !entry.reflect_in_mirrors)
                || !visible_nodes
                    .get(entry.node.index())
                    .copied()
                    .unwrap_or(false)
                || entry.base_mesh.is_empty()
            {
                continue;
            }
            let world_aabb = entry.world_aabb(worlds);
            if !offscreen::within_draw_distance(
                eye,
                world_aabb,
                world_of(entry.node).w_axis.truncate(),
                max_draw_distance,
            ) {
                self.stats.culled_meshes += 1;
                continue;
            }
            let in_camera = !entry.frustum_culled
                || world_aabb.is_none_or(|b| camera_frustum.intersects_aabb(&b));

            if !in_camera {
                self.stats.culled_meshes += 1;
                if collect_shadow_casters
                    && !entry.material.wireframe
                    && !entry.material.is_transparent()
                    && !entry.material.is_transmissive()
                    && entry.cast_shadow
                {
                    if let Some(wb) = world_aabb {
                        caster_bounds.add_aabb(wb);
                    }
                    let slot = self.ensure_skinned_mesh(device, queue, scene_id, entry, frame);
                    let uniforms = match entry.skinning_mode {
                        SkinningMode::LinearBlend => {
                            let joint_matrices = entry.skeleton.compute_joint_matrices(worlds);
                            SkinnedPaletteUniforms::LinearBlend(
                                SkinnedDrawUniforms::from_standard_material(
                                    &joint_matrices,
                                    &entry.material,
                                )
                                .with_receive_shadow(entry.receive_shadow),
                            )
                        }
                        SkinningMode::DualQuaternion => {
                            let mut dq_stack = [DualQuat::IDENTITY; MAX_SKIN_JOINTS];
                            let count = entry
                                .skeleton
                                .compute_joint_dual_quats_stack(worlds, &mut dq_stack);
                            SkinnedPaletteUniforms::DualQuaternion(
                                SkinnedDqsDrawUniforms::from_standard_material(
                                    &dq_stack[..count],
                                    &entry.material,
                                )
                                .with_receive_shadow(entry.receive_shadow),
                            )
                        }
                    };
                    scratch.offscreen_skinned_casters.push(SkinnedItem {
                        mesh_id: slot.mesh_id,
                        revision: slot.revision,
                        tri_count: slot.tri_count,
                        uniforms,
                        pipeline: mesh_pipeline_key(&entry.material),
                        tex: NO_TEXTURES,
                        cast_shadow: true,
                        frustum_culled: entry.frustum_culled,
                        world_aabb,
                        outlined: false,
                    });
                }
                continue;
            }

            if entry.material.wireframe {
                let deformed = entry.deformed_world_mesh(worlds);
                self.push_mesh_data_wireframe(
                    &deformed,
                    &entry.material,
                    Mat4::IDENTITY,
                    Vec3::ONE,
                );
                continue;
            }

            self.stats.instances += 1;
            let slot = self.ensure_skinned_mesh(device, queue, scene_id, entry, frame);
            let mesh_id = slot.mesh_id;
            let (uniforms, tex) =
                self.skinned_surface(device, queue, scene, entry, worlds, mesh_id, frame);
            if self.textures.streaming().enabled && tex != NO_TEXTURES {
                let fp = match world_aabb.filter(|_| entry.frustum_culled) {
                    Some(wb) => {
                        let (c, r) = relic_core::bounding_sphere_of_aabb(wb);
                        relic_core::projected_texture_footprint_px(
                            camera,
                            c,
                            r,
                            self.effective_viewport_height_px(),
                        )
                    }
                    None => f32::INFINITY,
                };
                self.record_mat_tex_demand(tex, fp, frame);
            }
            let item = SkinnedItem {
                mesh_id,
                revision: slot.revision,
                tri_count: slot.tri_count,
                uniforms,
                pipeline: mesh_pipeline_key(&entry.material),
                tex,
                cast_shadow: entry.cast_shadow,
                frustum_culled: entry.frustum_culled,
                world_aabb,
                outlined: is_node_outlined(entry.node),
            };
            if entry.material.is_transmissive() {
                let center = world_aabb.map_or_else(
                    || world_of(entry.node).w_axis.truncate(),
                    |b| (b.min + b.max) * 0.5,
                );
                scratch.transmissive.push(TransmissiveItem {
                    depth: view_depth(center),
                    order: scratch.transmissive.len(),
                    needs_mips: super::water::material_needs_transmission_mips(&entry.material),
                    kind: TransmissiveKind::Skinned(Box::new(item)),
                });
            } else if entry.material.is_transparent() {
                let center = world_aabb.map_or_else(
                    || world_of(entry.node).w_axis.truncate(),
                    |b| (b.min + b.max) * 0.5,
                );
                scratch.sorted.push(SortedItem {
                    rank: 0,
                    depth: view_depth(center),
                    order: scratch.sorted.len(),
                    kind: SortedKind::Skinned(Box::new(item)),
                });
            } else {
                if entry.cast_shadow
                    && let Some(wb) = world_aabb
                {
                    caster_bounds.add_aabb(wb);
                }
                if !mirror_pass && self.offscreen.pass.is_none() && self.motion.is_enabled() {
                    let draw_index = scratch.skinned_items.len();
                    self.motion.record_skinned(
                        scene_id,
                        entry.node,
                        world_of(entry.node),
                        slot.revision,
                        &item.uniforms,
                        draw_index,
                    );
                }
                scratch.skinned_items.push(item);
            }
        }
    }

    fn collect_morphed_skin_verts(
        morph_scratch: &[Vertex],
        entry: &SkinnedMeshEntry,
    ) -> Vec<GpuSkinVertex> {
        morph_scratch
            .iter()
            .enumerate()
            .map(|(i, v)| {
                let j = entry.joints.get(i).copied().unwrap_or([0; 4]);
                let w = entry
                    .weights
                    .get(i)
                    .copied()
                    .unwrap_or([1.0, 0.0, 0.0, 0.0]);
                GpuSkinVertex::new(v.pos, v.normal, v.uv, j, w)
            })
            .collect()
    }

    pub(super) fn ensure_skinned_mesh(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene_id: u64,
        entry: &SkinnedMeshEntry,
        frame: u64,
    ) -> SkinSlot {
        let slot = self.skinned_meshes.sync(scene_id, entry, frame);
        if slot.upload != SkinUpload::None {
            let formats = self.formats;
            let multiview_mask = self.multiview_mask;
            let shared = Arc::clone(self.mesh_shared.resources());
            let pass = self.skinned_pass.get_or_insert_with(|| {
                SkinnedMeshPass::with_shared_resources_multiview(
                    device,
                    formats,
                    multiview_mask,
                    shared,
                )
            });
            let mesh = &entry.base_mesh;
            if slot.upload == SkinUpload::Mesh && !entry.has_active_morphs() {
                pass.upload_mesh_data(device, slot.mesh_id, mesh, &entry.joints, &entry.weights);
            } else {
                entry.evaluate_morphed_vertices(&mut self.morph_scratch);
                let verts = Self::collect_morphed_skin_verts(&self.morph_scratch, entry);
                if slot.upload == SkinUpload::Mesh {
                    pass.upload_mesh(device, slot.mesh_id, &verts, &mesh.indices);
                } else {
                    pass.update_mesh_vertices(device, queue, slot.mesh_id, &verts);
                }
            }
        }
        slot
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
                revision: 0,
                tri_count: 0,
                upload: SkinUpload::None,
            },
            |entry| cache.sync(scene.id(), entry, frame),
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

    /// The revision is what a shadow tile knows the vertices by.
    #[test]
    fn every_upload_has_a_revision_of_its_own() {
        let (mut scene, node) = scene_with(strip(3));
        let other = add_skin(&mut scene, strip(3));
        let mut cache = SkinCache::default();
        let first = sync(&mut cache, &scene, node, 0);
        let second = sync(&mut cache, &scene, other, 0);
        assert_eq!(sync(&mut cache, &scene, node, 1).revision, first.revision);

        if let Some(entry) = scene.skinned_mesh_mut(node) {
            entry.morph_generation += 1;
        }
        let morphed = sync(&mut cache, &scene, node, 2);
        if let Some(entry) = scene.skinned_mesh_mut(node) {
            entry.base_mesh = Arc::new(strip(3));
        }
        let replaced = sync(&mut cache, &scene, node, 3);
        let mut revisions = [first, second, morphed, replaced].map(|slot| slot.revision);
        revisions.sort_unstable();
        assert!(revisions.is_sorted_by(|a, b| a < b), "{revisions:?}");
    }

    /// The vertex buffer holds the joints and weights as well, so a mesh bound to another
    /// skin is uploaded again even if its shape is shared.
    #[test]
    fn another_skin_on_the_same_mesh_is_uploaded() {
        let (mut scene, node) = scene_with(strip(3));
        let mut cache = SkinCache::default();
        sync(&mut cache, &scene, node, 0);
        let vertex_count = strip(3).vertices.len();
        let changes: [fn(&mut SkinnedMeshEntry, usize); 2] = [
            |entry, count| entry.joints = vec![[1, 0, 0, 0]; count].into(),
            |entry, count| entry.weights = vec![[0.5, 0.5, 0.0, 0.0]; count].into(),
        ];
        let scene_id = scene.id();
        for change in changes {
            if let Some(entry) = scene.skinned_mesh_mut(node) {
                change(entry, vertex_count);
                assert!(!cache.touch_current(scene_id, entry, 1));
            }
            assert_eq!(sync(&mut cache, &scene, node, 1).upload, SkinUpload::Mesh);
            assert_eq!(sync(&mut cache, &scene, node, 2).upload, SkinUpload::None);
        }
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
        // `kept` was first drawn long ago too; being drawn again is what keeps it.
        let kept_id = sync(&mut cache, &scene, kept, 0).mesh_id;
        assert_eq!(sync(&mut cache, &scene, kept, 10).mesh_id, kept_id);
        let dropped_id = sync(&mut cache, &scene, dropped, 10).mesh_id;
        // Each skinned mesh has buffers of its own.
        assert!(idle_id != kept_id && kept_id != dropped_id && idle_id != dropped_id);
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

        // Clearing forgets everything: the next draw uploads again.
        cache.clear();
        assert_eq!(sync(&mut cache, &scene, kept, 12).upload, SkinUpload::Mesh);
    }

    /// What the renderer does with the cache's decisions, checked on a GPU frame.
    mod wiring {
        use relic_core::glam::Vec3;
        use relic_core::{AmbientLight, Camera, MorphTarget, PerspectiveCamera};

        use super::super::super::Renderer;
        use super::*;
        use crate::{GpuContext, OffscreenTarget, TargetFormats};

        const SIZE: (u32, u32) = (160, 96);

        fn gpu() -> Option<GpuContext> {
            GpuContext::headless()
                .inspect_err(|e| eprintln!("skipping GPU test: {e}"))
                .ok()
        }

        /// A quad from `x0` to `x1`, facing the camera.
        fn quad(x0: f32, x1: f32) -> MeshData {
            both(&[(x0, x1)])
        }

        /// One quad per `(x0, x1)` span in a single mesh.
        fn both(spans: &[(f32, f32)]) -> MeshData {
            let (mut vertices, mut indices) = (Vec::new(), Vec::new());
            for &(x0, x1) in spans {
                let first = vertices.len() as u16;
                for (x, y) in [(x0, -1.0), (x1, -1.0), (x1, 1.0), (x0, 1.0)] {
                    vertices.push(Vertex {
                        pos: [x, y, 0.0],
                        normal: [0.0, 0.0, 1.0],
                        uv: [0.0, 0.0],
                    });
                }
                indices.extend([0, 1, 2, 0, 2, 3].map(|i| first + i));
            }
            MeshData::new(vertices, indices)
        }

        const LEFT: (f32, f32) = (-2.0, -0.5);
        const RIGHT: (f32, f32) = (0.5, 2.0);

        fn lit_scene() -> Scene {
            Scene::new()
                .with_background(0x000000)
                .with_ambient_light(AmbientLight::new(0xffffff, 1.0))
        }

        fn add_unculled(scene: &mut Scene, skin: SkinnedMesh) -> NodeId {
            let node = scene.add_skinned_mesh(skin);
            if let Some(entry) = scene.skinned_mesh_mut(node) {
                entry.frustum_culled = false;
            }
            node
        }

        fn skin(mesh: MeshData) -> SkinnedMesh {
            let vertex_count = mesh.vertices.len();
            SkinnedMesh::new(
                mesh,
                vec![[0; 4]; vertex_count],
                vec![[1.0, 0.0, 0.0, 0.0]; vertex_count],
                Skeleton::new(Vec::new(), Vec::new()),
                StandardMaterial::default(),
            )
        }

        fn camera(target: &OffscreenTarget) -> Camera {
            PerspectiveCamera::new(0.75, target.aspect(), 0.1, 60.0)
                .look_at(Vec3::new(0.0, 0.0, 6.0), Vec3::ZERO)
                .into_camera()
        }

        /// Whether anything is drawn in the left and in the right half of the frame.
        fn lit_halves(
            gpu: &GpuContext,
            renderer: &mut Renderer,
            scene: &Scene,
            target: &OffscreenTarget,
        ) -> (bool, bool) {
            renderer.render(&gpu.device, &gpu.queue, scene, &camera(target), target);
            let rgba = target
                .read_rgba(&gpu.device, &gpu.queue)
                .unwrap_or_default();
            assert!(!rgba.is_empty(), "the frame could not be read back");
            let width = SIZE.0 as usize;
            let (mut left, mut right) = (0, 0);
            for (i, pixel) in rgba.as_chunks::<4>().0.iter().enumerate() {
                if pixel[..3].iter().any(|&channel| channel > 12) {
                    if i % width < width / 2 {
                        left += 1;
                    } else {
                        right += 1;
                    }
                }
            }
            (left > 50, right > 50)
        }

        fn replace_mesh(scene: &mut Scene, node: NodeId, mesh: MeshData) {
            if let Some(entry) = scene.skinned_mesh_mut(node) {
                // Dropped before the new one is allocated, so its address is free to reuse.
                entry.base_mesh = Arc::new(MeshData::default());
                entry.base_mesh = Arc::new(mesh);
            }
        }

        #[test]
        fn the_frame_after_a_base_mesh_is_replaced_draws_the_replacement() {
            let Some(gpu) = gpu() else { return };
            let formats = TargetFormats::default();
            let target = OffscreenTarget::new(&gpu.device, SIZE.0, SIZE.1, formats);
            let mut renderer = Renderer::new(&gpu.device, formats);
            let mut scene = lit_scene();
            let node = add_unculled(&mut scene, skin(quad(LEFT.0, LEFT.1)));
            assert_eq!(
                lit_halves(&gpu, &mut renderer, &scene, &target),
                (true, false)
            );
            for swap in 0..8 {
                let on_right = swap % 2 == 0;
                let span = if on_right { RIGHT } else { LEFT };
                replace_mesh(&mut scene, node, quad(span.0, span.1));
                assert_eq!(
                    lit_halves(&gpu, &mut renderer, &scene, &target),
                    (!on_right, on_right),
                    "swap {swap}"
                );
            }
            // A replacement with more vertices and indices gets buffers of its own size.
            replace_mesh(&mut scene, node, both(&[LEFT, RIGHT]));
            assert_eq!(
                lit_halves(&gpu, &mut renderer, &scene, &target),
                (true, true)
            );
        }

        /// A morph that moves every vertex of a `vertex_count` mesh by `dx`.
        fn slide(vertex_count: usize, dx: f32) -> Vec<MorphTarget> {
            vec![MorphTarget {
                name: "slide".into(),
                position_deltas: vec![[dx, 0.0, 0.0]; vertex_count],
                normal_deltas: Vec::new(),
            }]
        }

        #[test]
        fn a_morphed_mesh_is_drawn_morphed_from_its_first_frame_and_after_replacement() {
            let Some(gpu) = gpu() else { return };
            let formats = TargetFormats::default();
            let target = OffscreenTarget::new(&gpu.device, SIZE.0, SIZE.1, formats);
            let mut renderer = Renderer::new(&gpu.device, formats);
            let mut scene = lit_scene();
            // The base quad is on the left; the active morph slides it to the right.
            let morphed = skin(quad(LEFT.0, LEFT.1))
                .with_morph_targets(slide(4, RIGHT.0 - LEFT.0), vec![1.0]);
            let node = add_unculled(&mut scene, morphed);
            assert_eq!(
                lit_halves(&gpu, &mut renderer, &scene, &target),
                (false, true),
                "the first upload already carries the morph"
            );

            // Replaced while morphs are active by a mesh with twice the vertices and indices:
            // the old index buffer would draw only its first quad.
            if let Some(entry) = scene.skinned_mesh_mut(node) {
                entry.base_mesh = Arc::new(both(&[LEFT, RIGHT]));
                entry.morph_targets = Arc::from(slide(8, 0.01));
                entry.joints = vec![[0; 4]; 8].into();
                entry.weights = vec![[1.0, 0.0, 0.0, 0.0]; 8].into();
            }
            assert_eq!(
                lit_halves(&gpu, &mut renderer, &scene, &target),
                (true, true)
            );
        }

        #[test]
        fn buffers_of_a_removed_skinned_mesh_are_released_that_frame() {
            let Some(gpu) = gpu() else { return };
            let formats = TargetFormats::default();
            let target = OffscreenTarget::new(&gpu.device, SIZE.0, SIZE.1, formats);
            let mut renderer = Renderer::new(&gpu.device, formats);
            let mut scene = lit_scene();
            let kept = add_unculled(&mut scene, skin(quad(LEFT.0, LEFT.1)));
            let removed = add_unculled(&mut scene, skin(quad(RIGHT.0, RIGHT.1)));
            assert_eq!(
                lit_halves(&gpu, &mut renderer, &scene, &target),
                (true, true)
            );
            let scene_id = scene.id();
            let id_of = |renderer: &Renderer, node: NodeId| {
                renderer
                    .skinned_meshes
                    .entries
                    .get(&(scene_id, node))
                    .map(|e| e.mesh_id)
            };
            let has = |renderer: &Renderer, id: Option<u64>| {
                id.zip(renderer.skinned_pass.as_ref())
                    .is_some_and(|(id, pass)| pass.has_mesh(id))
            };
            let (kept_id, removed_id) = (id_of(&renderer, kept), id_of(&renderer, removed));
            assert!(has(&renderer, kept_id) && has(&renderer, removed_id));

            assert!(scene.remove_node(removed));
            assert_eq!(
                lit_halves(&gpu, &mut renderer, &scene, &target),
                (true, false)
            );
            assert!(
                has(&renderer, kept_id),
                "a mesh still drawn keeps its buffers"
            );
            assert!(
                !has(&renderer, removed_id),
                "the removed mesh's buffers are freed"
            );
            assert_eq!(id_of(&renderer, removed), None);
        }

        #[test]
        fn a_target_format_change_uploads_skinned_meshes_again() {
            let Some(gpu) = gpu() else { return };
            let formats = TargetFormats::default();
            let target = OffscreenTarget::new(&gpu.device, SIZE.0, SIZE.1, formats);
            let mut renderer = Renderer::new(&gpu.device, formats);
            let mut scene = lit_scene();
            add_unculled(&mut scene, skin(quad(LEFT.0, LEFT.1)));
            assert_eq!(
                lit_halves(&gpu, &mut renderer, &scene, &target),
                (true, false)
            );
            // Another sample count rebuilds the skinned pass, which starts with no buffers.
            let other = TargetFormats {
                samples: if formats.samples == 1 { 4 } else { 1 },
                ..formats
            };
            let retarget = OffscreenTarget::new(&gpu.device, SIZE.0, SIZE.1, other);
            assert_eq!(
                lit_halves(&gpu, &mut renderer, &scene, &retarget),
                (true, false)
            );
        }
    }
}
