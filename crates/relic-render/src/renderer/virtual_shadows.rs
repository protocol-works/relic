//! [`Renderer`] integration for demand-paged toroidal clipmap Virtual Shadow Maps
//! (`--features virtual-shadows`).

use std::hash::{Hash, Hasher};

use glam::{Mat4, Quat, Vec3};
use relic_core::{Aabb, Camera, Frustum, Scene, VirtualShadowConfig};

use super::Renderer;
use super::batch_arena::BatchLookupCache;
use super::cull::decompose_world;
use super::geo_key::GeoKey;
use super::scratch::{
    CachedInstState, CachedTrs, OffscreenCasterKind, PrepareScratch, materialize_cached_instance,
    transform_aabb_center_half,
};
use super::shadow_cache::DeterministicHasher;
use crate::irradiance_volume::LitFrameBindings;
use crate::mesh::InstanceData;
use crate::upload::BufferUploader;
use crate::virtual_shadows::page_table::{CasterId, CasterSnapshot, LightFrame};
use crate::virtual_shadows::raster::VsmBatchDraw;
use crate::virtual_shadows::{MaterializedVsmCaster, VirtualShadowPass, VirtualShadowStats};

impl Renderer {
    /// Whether a [`VirtualShadowPass`] has been lazily compiled on this renderer (remains `false`
    /// with zero GPU buffers or pipelines when [`Scene::virtual_shadows`] is unused).
    #[inline]
    pub fn has_virtual_shadow_pass(&self) -> bool {
        self.virtual_shadows.is_some()
    }

    /// Read-only access to the active [`VirtualShadowPass`], if initialized.
    #[inline]
    pub fn virtual_shadow_pass(&self) -> Option<&VirtualShadowPass> {
        self.virtual_shadows.as_ref()
    }

    /// Mutable access to the active [`VirtualShadowPass`], if initialized.
    #[inline]
    pub fn virtual_shadow_pass_mut(&mut self) -> Option<&mut VirtualShadowPass> {
        self.virtual_shadows.as_mut()
    }

    /// Telemetry from the most recently prepared Virtual Shadow Map frame (all zeros when VSM is
    /// disabled on the active [`Scene`]).
    #[inline]
    pub fn virtual_shadow_stats(&self) -> VirtualShadowStats {
        self.virtual_shadows
            .as_ref()
            .map_or_else(VirtualShadowStats::default, VirtualShadowPass::stats)
    }

    /// Returns `true` when the active main view shades [`Scene::directional_light`] through
    /// [`VirtualShadowPass`] instead of standard [`crate::ShadowAtlas`] slots.
    #[inline]
    pub(super) fn uses_virtual_shadows_for_primary_sun(&self, scene: &Scene) -> bool {
        self.offscreen.pass.is_none()
            && Self::casts(&scene.directional_light)
            && scene
                .virtual_shadows()
                .is_some_and(VirtualShadowConfig::active)
    }

    /// Prepares the virtual clipmap page table, demand page mask, static-page cache lookup, and
    /// dirty-page caster draw lists for `scene`, binding [`VsmUniforms`](crate::VsmUniforms) onto
    /// `lit.vsm_buffer`.
    pub(super) fn prepare_virtual_shadows(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: Option<&mut wgpu::CommandEncoder>,
        scene: &Scene,
        shadow_camera: &Camera,
        frame: u64,
        lit: &mut LitFrameBindings,
        scratch: &mut PrepareScratch,
    ) {
        if !self.uses_virtual_shadows_for_primary_sun(scene) {
            if let Some(vsm) = &mut self.virtual_shadows {
                let mut uploader = BufferUploader::new(&mut self.staging_belt, encoder, queue);
                vsm.deactivate_for_frame(&mut uploader);
            }
            lit.vsm_buffer = None;
            return;
        }
        let Some(cfg) = scene.virtual_shadows().copied() else {
            return;
        };
        let sanitized = cfg.sanitized();
        let sun_dir = scene.directional_light.direction;
        let cohost_spot_shadows = self.shadow_count > 0;

        let prelim_lf =
            LightFrame::new(sun_dir, shadow_camera, sanitized.max_clipmap_half_extent());
        let visible_receivers = self.collect_vsm_visible_receivers(scene, shadow_camera, scratch);
        let casters_unchanged_fast = scratch.mesh_cache.active_this_view
            && scratch.mesh_cache.unchanged_this_view
            && scratch.mesh_cache.has_no_uncached_casters
            && scratch.offscreen_casters.is_empty()
            && scene.lods().is_empty()
            && scene.instanced_meshes().is_empty()
            && scene.batched_meshes().is_empty()
            && scene.skinned_meshes().is_empty()
            && scene.vat_meshes().is_empty();
        let caster_snapshots = self.collect_vsm_caster_snapshots(scene, &prelim_lf, scratch);

        let viewport = self.viewport;
        let vsm = self
            .virtual_shadows
            .get_or_insert_with(|| VirtualShadowPass::new(device));
        self.vsm_last_used_frame = frame;
        let (light_frame, outer_frustum) = vsm.begin_frame_page_table(
            device,
            &sanitized,
            scene.id(),
            frame,
            sun_dir,
            shadow_camera,
            viewport,
            cohost_spot_shadows,
            &visible_receivers,
            casters_unchanged_fast,
            &caster_snapshots,
        );

        let dirty_count = vsm.dirty_jobs().len();
        let (materialized_casters, extra_page_draws) = if dirty_count > 0 {
            self.materialize_casters_for_dirty_vsm_pages(
                device,
                queue,
                scene,
                frame,
                &light_frame,
                &outer_frustum,
                scratch,
            )
        } else {
            (Vec::new(), Vec::new())
        };

        let mut uploader = BufferUploader::new(&mut self.staging_belt, encoder, queue);
        if let Some(vsm) = &mut self.virtual_shadows {
            vsm.finalize_dirty_draws_and_upload(
                &mut uploader,
                materialized_casters,
                &extra_page_draws,
                &self.batches,
            );
            lit.vsm_buffer = Some(vsm.uniform_buffer().clone());
        }
    }

    fn collect_vsm_visible_receivers(
        &self,
        scene: &Scene,
        shadow_camera: &Camera,
        scratch: &PrepareScratch,
    ) -> Vec<Aabb> {
        let mut out = Vec::with_capacity(self.opaque_draws.len().max(16));
        if scratch.mesh_cache.active_this_view && !scratch.mesh_cache.entries.is_empty() {
            let n = scratch.mesh_cache.entries.len().min(scene.meshes().len());
            for ei in 0..n {
                if !scratch.mesh_cache.in_camera[ei] {
                    continue;
                }
                let entry = &scene.meshes()[ei];
                if !entry.receive_shadow {
                    continue;
                }
                let center = Vec3::new(
                    scratch.mesh_cache.cx[ei],
                    scratch.mesh_cache.cy[ei],
                    scratch.mesh_cache.cz[ei],
                );
                let half = Vec3::new(
                    scratch.mesh_cache.hx[ei],
                    scratch.mesh_cache.hy[ei],
                    scratch.mesh_cache.hz[ei],
                );
                if center.is_finite() && half.is_finite() {
                    out.push(Aabb::new(center - half, center + half));
                }
            }
        }
        for draw in &self.opaque_draws {
            if let Some(aabb) = draw.world_aabb
                && aabb.min.is_finite()
                && aabb.max.is_finite()
            {
                // Include draws not already covered by `mesh_cache` (LODs, InstancedMesh, BatchedMesh).
                if !scratch.mesh_cache.active_this_view
                    || matches!(
                        draw.key,
                        GeoKey::Instanced(_, _)
                            | GeoKey::InstancedLod(_, _, _)
                            | GeoKey::Batched(_, _, _)
                            | GeoKey::Morphed(_, _)
                    )
                {
                    out.push(aabb);
                }
            } else if draw.world_aabb.is_none() {
                let r = Vec3::splat(128.0);
                out.push(Aabb::new(shadow_camera.eye - r, shadow_camera.eye + r));
            }
        }
        if out.is_empty() && !self.opaque_draws.is_empty() {
            for draw in &self.opaque_draws {
                if let Some(aabb) = draw.world_aabb {
                    out.push(aabb);
                }
            }
        }
        out
    }

    fn collect_vsm_caster_snapshots(
        &self,
        scene: &Scene,
        lf: &LightFrame,
        scratch: &PrepareScratch,
    ) -> Vec<CasterSnapshot> {
        let worlds = scene.graph().world_matrices_slice();
        let visible_nodes = scene.graph().world_visibility_slice();
        let mut out = Vec::with_capacity(scene.meshes().len() + scene.instanced_meshes().len() + 8);

        let use_cache_bounds = scratch.mesh_cache.active_this_view
            && scratch.mesh_cache.entries.len() == scene.meshes().len();
        for (ei, entry) in scene.meshes().iter().enumerate() {
            if !entry.cast_shadow
                || entry.shader.is_some()
                || entry.material.wireframe
                || entry.material.is_transparent()
                || entry.material.is_transmissive()
            {
                continue;
            }
            if !visible_nodes
                .get(entry.node.index())
                .copied()
                .unwrap_or(false)
            {
                continue;
            }
            let world = worlds
                .get(entry.node.index())
                .copied()
                .unwrap_or(Mat4::IDENTITY);
            let light_aabb = if use_cache_bounds {
                let c = Vec3::new(
                    scratch.mesh_cache.cx[ei],
                    scratch.mesh_cache.cy[ei],
                    scratch.mesh_cache.cz[ei],
                );
                let h = Vec3::new(
                    scratch.mesh_cache.hx[ei],
                    scratch.mesh_cache.hy[ei],
                    scratch.mesh_cache.hz[ei],
                );
                lf.world_box_to_light(c, h)
            } else if let Some(local) = entry.geometry.local_aabb() {
                let (c, h) = transform_aabb_center_half(local, world);
                lf.world_box_to_light(c, h)
            } else {
                lf.world_box_to_light(world.w_axis.truncate(), Vec3::splat(64.0))
            };

            let mut h = DeterministicHasher::default();
            h.write_mat4(world);
            GeoKey::of(&entry.geometry).hash(&mut h);
            h.mix_u64(entry.morph_generation);
            h.write_f32_norm(entry.material.alpha_cutoff);
            h.write_bool(entry.material.double_sided);
            out.push(CasterSnapshot {
                id: CasterId::Mesh(entry.node),
                sig: h.finish(),
                light_aabb,
            });
        }

        for lod in scene.lods() {
            if !lod.cast_shadow
                || lod.levels.is_empty()
                || !visible_nodes
                    .get(lod.node.index())
                    .copied()
                    .unwrap_or(false)
            {
                continue;
            }
            let world = worlds
                .get(lod.node.index())
                .copied()
                .unwrap_or(Mat4::IDENTITY);
            let geo = &lod.levels[0].geometry;
            let light_aabb = if let Some(local) = geo.local_aabb() {
                let (c, h) = transform_aabb_center_half(local, world);
                lf.world_box_to_light(c, h)
            } else {
                lf.world_box_to_light(world.w_axis.truncate(), Vec3::splat(64.0))
            };
            let mut h = DeterministicHasher::default();
            h.write_mat4(world);
            GeoKey::of(geo).hash(&mut h);
            out.push(CasterSnapshot {
                id: CasterId::Lod(lod.node),
                sig: h.finish(),
                light_aabb,
            });
        }

        for inst in scene.instanced_meshes() {
            if !inst.mesh.cast_shadow
                || inst.mesh.matrices().is_empty()
                || !visible_nodes
                    .get(inst.node.index())
                    .copied()
                    .unwrap_or(false)
            {
                continue;
            }
            let world = worlds
                .get(inst.node.index())
                .copied()
                .unwrap_or(Mat4::IDENTITY);
            let key = GeoKey::Instanced(scene.id(), inst.node);
            let world_aabb = self
                .instanced
                .states
                .get(&key)
                .and_then(|s| s.world_aabb)
                .unwrap_or_else(|| Aabb::new(Vec3::splat(-128.0), Vec3::splat(128.0)));
            let mut h = DeterministicHasher::default();
            h.write_mat4(world);
            h.mix_u64(inst.mesh.version());
            GeoKey::of(inst.mesh.geometry()).hash(&mut h);
            out.push(CasterSnapshot {
                id: CasterId::Instanced(inst.node),
                sig: h.finish(),
                light_aabb: lf.aabb_to_light(world_aabb),
            });
        }

        for batched in scene.batched_meshes() {
            if !batched.mesh.cast_shadow
                || !visible_nodes
                    .get(batched.node.index())
                    .copied()
                    .unwrap_or(false)
            {
                continue;
            }
            let world = worlds
                .get(batched.node.index())
                .copied()
                .unwrap_or(Mat4::IDENTITY);
            for g in 0..batched.mesh.geometry_count() as u32 {
                let Some(part) = batched.mesh.part(g) else {
                    continue;
                };
                if part.matrices().is_empty() {
                    continue;
                }
                let key = GeoKey::Batched(scene.id(), batched.node, g);
                let world_aabb = self
                    .instanced
                    .states
                    .get(&key)
                    .and_then(|s| s.world_aabb)
                    .unwrap_or_else(|| Aabb::new(Vec3::splat(-128.0), Vec3::splat(128.0)));
                let mut h = DeterministicHasher::default();
                h.write_mat4(world);
                h.mix_u64(part.version());
                GeoKey::of(part.geometry()).hash(&mut h);
                out.push(CasterSnapshot {
                    id: CasterId::Batched(batched.node, g),
                    sig: h.finish(),
                    light_aabb: lf.aabb_to_light(world_aabb),
                });
            }
        }

        out
    }

    fn materialize_casters_for_dirty_vsm_pages(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene,
        frame: u64,
        lf: &LightFrame,
        outer_frustum: &Frustum,
        scratch: &mut PrepareScratch,
    ) -> (Vec<MaterializedVsmCaster>, Vec<Vec<VsmBatchDraw>>) {
        let mut casters = Vec::with_capacity(scratch.visible_casters.len() + 32);

        // 1. Camera-visible shadow casters already sitting in `batch.instances[..camera_instance_len]`.
        for vc in &scratch.visible_casters {
            let rect = if vc.bounded {
                let la = lf.world_box_to_light(vc.center, vc.half);
                [la.min.x, la.min.y, la.max.x, la.max.y]
            } else {
                [-1e6, -1e6, 1e6, 1e6]
            };
            let overlaps = self
                .virtual_shadows
                .as_ref()
                .is_some_and(|v| v.overlaps_any_dirty_page(rect));
            if overlaps {
                casters.push(MaterializedVsmCaster {
                    batch_id: vc.batch_id,
                    batch_order: vc.batch_order,
                    inst_idx: vc.inst_idx,
                    cutout: vc.cutout,
                    light_rect: rect,
                });
            }
        }

        // 2a. Cached off-camera casters from `scratch.mesh_cache` (`!in_camera[ei]`).
        let worlds = scene.graph().world_matrices_slice();
        if scratch.mesh_cache.active_this_view && !scratch.mesh_cache.entries.is_empty() {
            let n = scratch.mesh_cache.entries.len();
            let view_gen = scratch.mesh_cache.view_gen;
            for ei in 0..n {
                if scratch.mesh_cache.in_camera[ei] {
                    continue;
                }
                let meta = scratch.mesh_cache.entries[ei];
                if !meta.is_active()
                    || !meta.cast_shadow()
                    || !scratch.mesh_cache.mat_slots[meta.mat_slot as usize].is_opaque_caster_mat
                {
                    continue;
                }
                let center = Vec3::new(
                    scratch.mesh_cache.cx[ei],
                    scratch.mesh_cache.cy[ei],
                    scratch.mesh_cache.cz[ei],
                );
                let half = Vec3::new(
                    scratch.mesh_cache.hx[ei],
                    scratch.mesh_cache.hy[ei],
                    scratch.mesh_cache.hz[ei],
                );
                if meta.is_frustum_culled()
                    && !outer_frustum.intersects_aabb(&Aabb::new(center - half, center + half))
                {
                    continue;
                }
                let la = lf.world_box_to_light(center, half);
                let rect = [la.min.x, la.min.y, la.max.x, la.max.y];
                let overlaps = self
                    .virtual_shadows
                    .as_ref()
                    .is_some_and(|v| v.overlaps_any_dirty_page(rect));
                if !overlaps {
                    continue;
                }

                let entry = &scene.meshes()[ei];
                let (batch_id, batch_order) = self.touch_cached_geo_slot(
                    device,
                    &mut scratch.mesh_cache.geo_slots[meta.geo_slot as usize],
                    &entry.geometry,
                    view_gen,
                    frame,
                );
                let geom_scale = scratch.mesh_cache.geo_slots[meta.geo_slot as usize].geom_scale;
                let is_cutout = scratch.mesh_cache.mat_slots[meta.mat_slot as usize]
                    .material
                    .is_alpha_masked();
                let cutout = if is_cutout {
                    let res = self.touch_cached_mat_slot(
                        device,
                        queue,
                        scene,
                        &mut scratch.mesh_cache.mat_slots[meta.mat_slot as usize],
                        view_gen,
                        frame,
                    );
                    Some((res.tex, res.pipeline.double_sided))
                } else {
                    None
                };
                let world = worlds
                    .get(meta.node.index())
                    .copied()
                    .unwrap_or(Mat4::IDENTITY);
                if scratch.mesh_cache.inst_state[ei] != CachedInstState::Ready {
                    let (ws, wr, _) = decompose_world(scene, worlds, meta.node, world);
                    scratch.mesh_cache.trs[ei] = CachedTrs {
                        scale_geom: (ws * geom_scale).to_array(),
                        volume_scale: crate::mesh::instance_ext::volume_scale(ws),
                        rotation: wr.to_array(),
                    };
                    scratch.mesh_cache.inst_state[ei] = CachedInstState::Ready;
                }
                let wp = world.w_axis.truncate();
                let trs = scratch.mesh_cache.trs[ei];
                let inst = match scratch.mesh_cache.mat_slots[meta.mat_slot as usize].resolved {
                    Some(res) => materialize_cached_instance(&res, wp.to_array(), &trs),
                    None => InstanceData::for_shadow_caster(
                        wp,
                        Vec3::from_array(trs.scale_geom),
                        Quat::from_array(trs.rotation),
                    ),
                };
                if let Some(batch) = self.batches.get_id_mut(batch_id) {
                    let inst_idx = batch.instances.len() as u32;
                    batch.instances.push(inst);
                    casters.push(MaterializedVsmCaster {
                        batch_id,
                        batch_order: batch_order as u32,
                        inst_idx,
                        cutout,
                        light_rect: rect,
                    });
                }
            }
        }

        // 2b. Uncached / LOD off-camera casters.
        if !scratch.offscreen_casters.is_empty() {
            let mut batch_cache = BatchLookupCache::default();
            for idx in 0..scratch.offscreen_casters.len() {
                let off = scratch.offscreen_casters[idx];
                let rect = if off.bounded {
                    if !outer_frustum
                        .intersects_aabb(&Aabb::new(off.center - off.half, off.center + off.half))
                    {
                        continue;
                    }
                    let la = lf.world_box_to_light(off.center, off.half);
                    [la.min.x, la.min.y, la.max.x, la.max.y]
                } else {
                    [-1e6, -1e6, 1e6, 1e6]
                };
                let overlaps = self
                    .virtual_shadows
                    .as_ref()
                    .is_some_and(|v| v.overlaps_any_dirty_page(rect));
                if !overlaps {
                    continue;
                }
                let materialized = match off.kind {
                    OffscreenCasterKind::Mesh {
                        entry_index,
                        probe,
                        morph_idx,
                    } => self.materialize_offscreen_mesh_caster(
                        (device, queue),
                        (scene, worlds),
                        (entry_index, probe, morph_idx, frame),
                        scratch,
                        &mut batch_cache,
                    ),
                    OffscreenCasterKind::Lod {
                        lod_index,
                        primary_level,
                    } => self.materialize_offscreen_lod_caster(
                        (device, queue),
                        (scene, worlds),
                        (lod_index, primary_level, frame),
                        &mut batch_cache,
                    ),
                };
                if let Some((batch_id, batch_order, instance, cutout)) = materialized
                    && let Some(batch) = self.batches.get_id_mut(batch_id)
                {
                    let inst_idx = batch.instances.len() as u32;
                    batch.instances.push(instance);
                    casters.push(MaterializedVsmCaster {
                        batch_id,
                        batch_order: batch_order as u32,
                        inst_idx,
                        cutout,
                        light_rect: rect,
                    });
                }
            }
        }

        // 3. Retained `InstancedMesh` and `BatchedMesh` BVH chunk ranges per dirty page.
        let dirty_count = self
            .virtual_shadows
            .as_ref()
            .map_or(0, |v| v.dirty_jobs().len());
        let mut extra_page_draws = vec![Vec::new(); dirty_count];
        if !self.instanced.casters.is_empty() && dirty_count > 0 {
            let page_frustums: Vec<Frustum> = self
                .virtual_shadows
                .as_ref()
                .map(|v| {
                    v.dirty_jobs()
                        .iter()
                        .map(|j| Frustum::from_view_proj(j.view_proj).without_near_plane())
                        .collect()
                })
                .unwrap_or_default();
            let retained_casters = std::mem::take(&mut self.instanced.casters);
            let mut ranges = std::mem::take(&mut self.instanced.ranges);
            for rc in &retained_casters {
                let Some((mesh, frustum_culled)) = super::instanced::instances_of(scene, rc.key)
                else {
                    continue;
                };
                let world = worlds
                    .get(rc.node.index())
                    .copied()
                    .unwrap_or(Mat4::IDENTITY);
                for (page_i, frustum) in page_frustums.iter().enumerate() {
                    ranges.clear();
                    if frustum_culled {
                        mesh.index.visible_slots(frustum, world, &mut ranges);
                    } else {
                        ranges.push(0..mesh.count() as u32);
                    }
                    extra_page_draws[page_i].extend(ranges.iter().map(|r| VsmBatchDraw {
                        batch_id: rc.batch_id,
                        range: r.clone(),
                        cutout: rc.cutout,
                    }));
                }
            }
            self.instanced.ranges = ranges;
            self.instanced.casters = retained_casters;
        }

        (casters, extra_page_draws)
    }
}
