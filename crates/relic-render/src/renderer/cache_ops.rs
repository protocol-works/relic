//! Frame-state reset, geometry/shader/primitive cache management, and stale GPU resource eviction
//! for [`super::Renderer`].

use std::sync::Arc;

use relic_core::{Geometry, MeshData, MeshEntry};

use super::atmosphere::ActiveBackdrop;
use super::batch_arena::{BatchId, GeoBatch};
use super::geo_key::{GeoKey, base_mesh};
use super::water::SceneCapture;
use super::{
    Cached, CachedMorphedMesh, EVICT_AFTER_FRAMES, RenderStats, Renderer,
    SHADER_PIPELINE_EVICT_FRAMES,
};
use crate::mesh::InstancedMeshPass;
use crate::points::PointsPass;
use crate::shader_pass::ShaderPass;
use crate::sprite::SpritePass;

impl Renderer {
    pub(super) fn reset_frame_state(&mut self) {
        for batch_id in self.batch_order.drain(..) {
            if let Some(batch) = self.batches.get_id_mut(batch_id) {
                batch.instances.clear();
                batch.camera_instance_len = 0;
                batch.carried_len = None;
                batch.written_bytes = 0;
                batch.order = usize::MAX;
            }
        }
        self.retained_prims.begin_view();
        self.motion.begin_view();
        self.lightmaps.begin_view();
        self.surface_details.begin_view();
        self.opaque_draws.clear();
        self.solid_opaque_count = 0;
        self.coverage_opaque_end = 0;
        self.bindless_opaque.reset_frame();
        #[cfg(feature = "skinned")]
        {
            self.opaque_skinned_count = 0;
        }
        self.opaque_shader_count = 0;
        self.transmissive_draws.clear();
        self.sorted_draws.clear();
        self.outline_mesh_draws.clear();
        #[cfg(feature = "skinned")]
        self.outline_skinned_draws.clear();
        self.backdrop = ActiveBackdrop::None;
        self.scene_capture = SceneCapture::None;
        self.decals.clear_draws();
        self.vfx.clear_frame();
        self.opaque_line_draws.clear();
        self.transparent_line_draws.clear();
        #[cfg(feature = "wide-lines")]
        self.wide_lines.clear_frame();
        #[cfg(feature = "terrain-clipmaps")]
        if let Some(terrain) = &mut self.terrain {
            terrain.clear_frame();
        }
        #[cfg(feature = "grass-blades")]
        if let Some(grass) = &mut self.grass {
            grass.clear_frame();
        }
        #[cfg(feature = "dust-motes")]
        if let Some(dust_motes) = &mut self.dust_motes {
            dust_motes.clear_frame();
        }
        #[cfg(feature = "meshlets")]
        if let Some(meshlet_pass) = &mut self.meshlet_pass {
            meshlet_pass.clear_frame();
        }
        #[cfg(feature = "dynamic-gi")]
        if let Some(dynamic_gi) = &mut self.dynamic_gi {
            dynamic_gi.clear_frame();
        }
        if let Some(restir_di) = &mut self.restir_di {
            restir_di.clear_frame();
        }
        if let Some(sdf_shadows) = &mut self.sdf_shadows {
            sdf_shadows.clear_frame();
        }
        #[cfg(feature = "water")]
        if let Some(caustics) = &mut self.spectral_caustics {
            caustics.clear_frame();
        }
        self.impostor_draws.clear();
        self.impostor_instance_count = 0;
        self.points_draws.clear();
        self.line_verts.clear();
        self.sprite_instances.clear();
        self.point_instances.clear();
        self.ribbon_verts.clear();
        self.shadow_count = 0;
        self.shadow_cache.reset_pending();
        for s in &mut self.shadow_draws {
            s.clear();
        }
        #[cfg(feature = "skinned")]
        for s in &mut self.skinned_shadow_draws {
            s.clear();
        }
        #[cfg(feature = "vat")]
        self.vat_state.reset();
        self.stats = RenderStats::default();
    }

    /// Evaluates or retrieves cached morph-deformed [`MeshData`] for `entry`, avoiding CPU
    /// recomputation on frames where `entry.morph_generation` has not changed.
    pub(super) fn resolve_morphed_mesh(
        &mut self,
        scene_id: u64,
        entry: &MeshEntry,
        frame: u64,
    ) -> Option<(u64, Arc<MeshData>)> {
        if !entry.has_active_morphs() {
            return None;
        }
        let key = (scene_id, entry.node);
        if let Some(cached) = self.morphed_meshes.get_mut(&key)
            && cached.value.generation == entry.morph_generation
        {
            cached.last_used = frame;
            return Some((cached.value.generation, Arc::clone(&cached.value.mesh)));
        }
        let morphed = Arc::new(entry.morphed_mesh_data()?);
        self.morphed_meshes.insert(
            key,
            Cached::new(
                CachedMorphedMesh {
                    generation: entry.morph_generation,
                    mesh: Arc::clone(&morphed),
                },
                frame,
            ),
        );
        Some((entry.morph_generation, morphed))
    }

    pub(super) fn ensure_batch(
        &mut self,
        device: &wgpu::Device,
        key: GeoKey,
        geometry: &Geometry,
        frame: u64,
    ) -> (BatchId, usize) {
        let initial_cap = match key {
            GeoKey::Box => self.box_capacity,
            GeoKey::Sphere => self.sphere_capacity,
            GeoKey::Plane => 128,
            _ => 64,
        };
        let mesh_shared = &self.mesh_shared;
        let batch = self.batches.get_or_insert_with(key, || {
            let geo_key = GeoKey::of(geometry);
            let mesh = base_mesh(geometry);
            GeoBatch::new(
                InstancedMeshPass::with_shared(device, Arc::clone(mesh_shared), &mesh, initial_cap),
                geo_key,
                mesh,
                key == GeoKey::Box,
                frame,
            )
        });
        batch.last_used = frame;
        if batch.order == usize::MAX {
            batch.order = self.batch_order.len();
            self.batch_order.push(batch.id);
        }
        (batch.id, batch.order)
    }

    pub(super) fn ensure_morphed_batch(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        key: GeoKey,
        morphed_mesh: &Arc<MeshData>,
        generation: u64,
        frame: u64,
    ) -> (BatchId, usize) {
        let _ = generation;
        // A batch is updated in place with the index buffer it has, so one whose triangles join
        // other vertices (another scene's mesh on this node, say) has to make way.
        let incompatible = self.batches.get(&key).is_some_and(|batch| {
            !Arc::ptr_eq(&batch.mesh, morphed_mesh) && batch.mesh.indices != morphed_mesh.indices
        });
        if incompatible {
            let pass = InstancedMeshPass::with_shared(
                device,
                Arc::clone(&self.mesh_shared),
                morphed_mesh,
                4,
            );
            let id = self.batches.insert(
                key,
                GeoBatch::new(pass, key, Arc::clone(morphed_mesh), false, frame),
            );
            let Some(batch) = self.batches.get_id_mut(id) else {
                unreachable!()
            };
            batch.order = self.batch_order.len();
            self.batch_order.push(batch.id);
            return (batch.id, batch.order);
        }
        let mesh_shared = &self.mesh_shared;
        let batch = match self.batches.get_mut(&key) {
            Some(batch) => {
                if !Arc::ptr_eq(&batch.mesh, morphed_mesh) {
                    batch.pass.update_vertices(device, queue, morphed_mesh);
                    batch.set_mesh(Arc::clone(morphed_mesh));
                }
                batch.last_used = frame;
                batch
            }
            None => self.batches.get_or_insert_with(key, || {
                let pass = InstancedMeshPass::with_shared(
                    device,
                    Arc::clone(mesh_shared),
                    morphed_mesh,
                    4,
                );
                GeoBatch::new(pass, key, Arc::clone(morphed_mesh), false, frame)
            }),
        };
        if batch.order == usize::MAX {
            batch.order = self.batch_order.len();
            self.batch_order.push(batch.id);
        }
        (batch.id, batch.order)
    }

    pub(super) fn ensure_shader_mesh(&mut self, key: GeoKey, geometry: &Geometry, frame: u64) {
        let next_id = &mut self.next_shader_mesh_id;
        let entry = self.shader_meshes.entry(key).or_insert_with(|| {
            let id = *next_id;
            *next_id += 1;
            Cached::new((id, 0, base_mesh(geometry)), frame)
        });
        entry.last_used = frame;
    }

    pub(super) fn ensure_morphed_shader_mesh(
        &mut self,
        device: &wgpu::Device,
        key: GeoKey,
        morphed_mesh: &Arc<MeshData>,
        generation: u64,
        frame: u64,
    ) {
        let formats = self.formats;
        match self.shader_meshes.get_mut(&key) {
            Some(cached) => {
                cached.last_used = frame;
                if cached.value.1 != generation {
                    let id = cached.value.0;
                    let cache = self.pipeline_cache.as_wgpu();
                    self.shader_pass
                        .get_or_insert_with(|| {
                            ShaderPass::with_hook(device, formats, None, self.color_hook.as_ref())
                                .with_pipeline_cache(cache)
                        })
                        .upload_mesh(device, id, morphed_mesh);
                    cached.value.1 = generation;
                    cached.value.2 = Arc::clone(morphed_mesh);
                }
            }
            None => {
                let id = self.next_shader_mesh_id;
                self.next_shader_mesh_id += 1;
                let cache = self.pipeline_cache.as_wgpu();
                self.shader_pass
                    .get_or_insert_with(|| {
                        ShaderPass::with_hook(device, formats, None, self.color_hook.as_ref())
                            .with_pipeline_cache(cache)
                    })
                    .upload_mesh(device, id, morphed_mesh);
                self.shader_meshes.insert(
                    key,
                    Cached::new((id, generation, Arc::clone(morphed_mesh)), frame),
                );
            }
        }
    }

    pub(super) fn ensure_prim_bind_group(
        &mut self,
        device: &wgpu::Device,
        key: u64,
        sprite: bool,
        frame: u64,
    ) {
        let Some(texture) = self.textures.get(Some(key)) else {
            return;
        };
        let formats = self.formats;
        if sprite {
            let sprites = self.sprites.get_or_insert_with(|| {
                SpritePass::with_hook(device, formats, 256, self.color_hook.as_ref())
            });
            let entry = self.sprite_bgs.entry(key).or_insert_with(|| {
                Cached::new(
                    sprites.bind_texture(device, texture.view(), texture.sampler()),
                    frame,
                )
            });
            entry.last_used = frame;
        } else {
            let mv = self.multiview_mask;
            let points = self.points.get_or_insert_with(|| {
                PointsPass::new_with_multiview(device, formats, 1024, mv, self.color_hook.as_ref())
            });
            let entry = self.points_bgs.entry(key).or_insert_with(|| {
                Cached::new(
                    points.bind_texture(device, texture.view(), texture.sampler()),
                    frame,
                )
            });
            entry.last_used = frame;
        }
    }

    pub(super) fn evict_stale(&mut self) {
        let frame = self.frame;
        let fresh = |last_used: u64| last_used + EVICT_AFTER_FRAMES >= frame;
        let before_batches = self.batches.len();
        self.batches
            .retain(|key, b| key.is_persistent() || fresh(b.last_used) || b.pass.destroy_buffers());
        if self.batches.len() != before_batches {
            self.instanced.evict_stale(&self.batches);
        }
        self.morphed_meshes.retain(|_, m| fresh(m.last_used));
        #[cfg(feature = "skinned")]
        {
            let skinned_pass = &mut self.skinned_pass;
            self.skinned_meshes.retain_fresh(fresh, |mesh_id| {
                if let Some(sp) = skinned_pass.as_mut() {
                    sp.remove_mesh(mesh_id);
                }
            });
        }
        let tex_evict_frames = if self.textures.streaming().enabled {
            self.textures.streaming().evict_after_frames
        } else {
            EVICT_AFTER_FRAMES
        };
        let tex_fresh = |last_used: u64| last_used.saturating_add(tex_evict_frames) >= frame;
        self.textures.evict(tex_fresh);
        self.offscreen.evict(fresh, &mut self.textures);
        self.decals.evict(fresh);
        self.vfx.evict(fresh);
        #[cfg(feature = "vat")]
        self.evict_vat_caches(frame);
        let before_mat_bgs = self.material_bgs.len();
        self.material_bgs.retain(tex_fresh);
        if self.material_bgs.len() != before_mat_bgs {
            self.material_bg_generation = self.material_bg_generation.wrapping_add(1);
        }
        self.lightmaps.evict(&self.material_bgs);
        self.surface_details.evict(&self.material_bgs);
        self.sprite_bgs.retain(|_, b| tex_fresh(b.last_used));
        self.points_bgs.retain(|_, b| tex_fresh(b.last_used));
        self.edge_cache.retain_fresh(fresh);
        let shader_pass = &mut self.shader_pass;
        self.shader_meshes.retain(|_, m| {
            let keep = fresh(m.last_used);
            if !keep && let Some(sp) = shader_pass.as_mut() {
                sp.remove_mesh(m.value.0);
            }
            keep
        });
        if self.shadow_atlas.has_atlas()
            && self.shadow_count == 0
            && !fresh(self.shadow_last_used_frame)
        {
            self.shadow_atlas.release_atlas();
        }
        #[cfg(feature = "virtual-shadows")]
        if let Some(vsm) = &mut self.virtual_shadows
            && vsm.has_pool()
            && !vsm.is_active()
            && !fresh(self.vsm_last_used_frame)
        {
            vsm.release_pool();
        }
        if self.transmission_grab.is_some()
            && !self.scene_capture.any()
            && !fresh(self.transmission_last_used_frame)
        {
            self.transmission_grab = None;
        }
        if let Some(wboit) = &mut self.wboit
            && wboit.targets.is_some()
            && !fresh(wboit.last_used_frame)
        {
            wboit.targets = None;
        }
        self.impostor_atlases.retain(|_, a| fresh(a.last_used));
        if let Some(ibl_cache) = self.ibl_cache.get_mut() {
            ibl_cache.evict_stale(frame, EVICT_AFTER_FRAMES);
        }
        self.atmosphere.evict_stale(frame, EVICT_AFTER_FRAMES);
        if let Some(shader_pass) = &mut self.shader_pass {
            shader_pass.evict_stale(frame, SHADER_PIPELINE_EVICT_FRAMES);
        }
        #[cfg(feature = "vat")]
        if let Some(vat_pass) = &mut self.vat_pass {
            vat_pass.evict_stale(frame, EVICT_AFTER_FRAMES, self.vat_state.sources.len());
        }
        #[cfg(feature = "meshlets")]
        if let Some(meshlet_pass) = &mut self.meshlet_pass {
            meshlet_pass.evict_stale(frame);
        }
        self.evict_stale_gpu_cull();
        self.bindless_opaque
            .evict_stale(frame, &self.batches, &self.textures);
    }

    /// Current [`crate::upload::StagingBelt`] chunk size in bytes used for batched per-frame dynamic
    /// buffer uploads.
    #[inline]
    pub fn staging_belt_chunk_size(&self) -> wgpu::BufferAddress {
        self.staging_belt_chunk_size
    }

    /// Sets the [`crate::upload::StagingBelt`] chunk size in bytes for future dynamic buffer uploads
    /// (clamped to at least 64 KiB and aligned to [`wgpu::COPY_BUFFER_ALIGNMENT`]).
    pub fn set_staging_belt_chunk_size(&mut self, chunk_size: wgpu::BufferAddress) {
        let sanitized = crate::upload::sanitize_chunk_size(chunk_size);
        if sanitized != self.staging_belt_chunk_size {
            self.staging_belt_chunk_size = sanitized;
            self.staging_belt = crate::upload::StagingBelt::new(self.device.clone(), sanitized);
        }
    }

    /// Recalls any finished staging-belt chunks back to the ring buffer.
    ///
    /// [`Self::encode_into`], [`Self::encode_with_composer`], [`Self::render`], and
    /// [`Self::render_with_composer`] schedule automatic recall on submission via
    /// `StagingBelt::finish_and_recall_on_submit`, so calling this explicitly is optional and
    /// harmless.
    pub fn recall_staging_belt(&mut self) {
        self.staging_belt.recall();
    }
}
