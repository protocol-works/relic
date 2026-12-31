//! SIMD multi-slot shadow-caster assignment, zero-allocation `O(N + B)` batch ordering, and
//! deterministic per-tile shadow-cache evaluation for [`super::Renderer`].

mod eval;

use glam::{Mat4, Quat, Vec3};
use relic_core::{Frustum, Scene};

use super::batch_arena::{BatchId, BatchLookupCache};
use super::cull::{CULL_TILE, decompose_world, eval_shadow_slot_masks_filtered_simd};
use super::geo_key::{GeoKey, base_scale};
use super::material_cache::MatTexId;
use super::scratch::{
    AssignedCaster, CachedInstState, CachedTrs, OffscreenCasterKind, PrepareScratch, mat4_bits_eq,
    materialize_cached_instance,
};
use super::{Renderer, ShadowBatchDraw};
#[cfg(feature = "skinned")]
use crate::mesh::GpuBlendMode;
use crate::mesh::InstanceData;
use crate::shadow::MAX_SHADOW_MAPS;

/// Stack-allocated SoA tile buffers reused across shadow-caster SIMD culling stages.
struct ShadowCullTile {
    cx: [f32; CULL_TILE],
    cy: [f32; CULL_TILE],
    cz: [f32; CULL_TILE],
    hx: [f32; CULL_TILE],
    hy: [f32; CULL_TILE],
    hz: [f32; CULL_TILE],
    batch_slots: [usize; CULL_TILE],
    masks: [u16; CULL_TILE],
}

impl ShadowCullTile {
    fn new() -> Self {
        Self {
            cx: [0.0; CULL_TILE],
            cy: [0.0; CULL_TILE],
            cz: [0.0; CULL_TILE],
            hx: [0.0; CULL_TILE],
            hy: [0.0; CULL_TILE],
            hz: [0.0; CULL_TILE],
            batch_slots: [0; CULL_TILE],
            masks: [0; CULL_TILE],
        }
    }

    #[inline]
    fn eval(&mut self, active_frustums: &[Frustum], candidate_mask: u16, batch_n: usize) {
        eval_shadow_slot_masks_filtered_simd(
            active_frustums,
            candidate_mask,
            (&self.cx, &self.cy, &self.cz),
            (&self.hx, &self.hy, &self.hz),
            &self.batch_slots[..batch_n],
            &mut self.masks,
        );
    }
}

/// Tracks whether assigned casters arrive in monotonic `(batch_order, inst_idx)` order.
struct CasterSortTracker {
    already_sorted: bool,
    prev_sort_key: u64,
}

impl CasterSortTracker {
    fn new() -> Self {
        Self {
            already_sorted: true,
            prev_sort_key: 0,
        }
    }

    #[inline]
    fn record(&mut self, batch_order: u32, inst_idx: u32) {
        let sort_key = (u64::from(batch_order) << 32) | u64::from(inst_idx);
        if sort_key < self.prev_sort_key {
            self.already_sorted = false;
        }
        self.prev_sort_key = sort_key;
    }
}

/// Materialized off-camera shadow caster ready to append to a geometry batch.
type MaterializedCaster = (BatchId, usize, InstanceData, Option<(MatTexId, bool)>);

/// Scene-level shadow-memo invariants gathered once per view.
struct ShadowMemoContext {
    main_view: bool,
    atlas_gen: u64,
    atlas_size: u32,
    layout_matches: bool,
    has_lod_casters: bool,
    has_skinned_casters: bool,
    has_vat_casters: bool,
    instanced_sig: u64,
    meshes_memoable: bool,
}

impl Renderer {
    fn emit_cached_offscreen_caster(
        &mut self,
        (device, queue): (&wgpu::Device, &wgpu::Queue),
        (scene, worlds): (&Scene, &[Mat4]),
        (ei, slot_mask, frame): (usize, u16, u64),
        scratch: &mut PrepareScratch,
        sort: &mut CasterSortTracker,
    ) {
        let view_gen = scratch.mesh_cache.view_gen;
        let meta = scratch.mesh_cache.entries[ei];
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
        let cutout: Option<(MatTexId, bool)> = if is_cutout {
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

        let Some(batch) = self.batches.get_id_mut(batch_id) else {
            return;
        };
        let inst_idx = batch.instances.len() as u32;
        batch.instances.push(inst);
        sort.record(batch_order as u32, inst_idx);
        scratch.assigned_casters.push(AssignedCaster::new(
            batch_id,
            batch_order as u32,
            inst_idx,
            slot_mask,
            cutout,
        ));
    }

    /// Assigns camera-visible and off-camera shadow casters to each active shadow-atlas slot and
    /// evaluates the deterministic per-tile shadow cache.
    pub(super) fn populate_shadow_draws_and_cache(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        (scene, worlds): (&Scene, &[Mat4]),
        frame: u64,
        shadow_frustums: &[Frustum; MAX_SHADOW_MAPS],
        scratch: &mut PrepareScratch,
    ) {
        self.snapshot_camera_instance_lens();
        let count = self.shadow_count.min(MAX_SHADOW_MAPS);
        if count == 0 {
            self.evaluate_shadow_cache_with_preclean(
                shadow_frustums,
                0,
                &scratch.shadow_memo,
                #[cfg(feature = "skinned")]
                &scratch.skinned_items,
            );
            return;
        }

        self.shadow_atlas.ensure_atlas(device);
        self.shadow_last_used_frame = frame;
        let memo_ctx = self.build_shadow_memo_context(scene, count, scratch);
        let pre_clean_mask = self.compute_shadow_pre_clean_mask(scene, count, &memo_ctx, scratch);
        let all_slots_mask = ((1_u32 << count) - 1) as u16;
        let candidate_mask = all_slots_mask & !pre_clean_mask;
        if candidate_mask == 0 {
            self.commit_all_clean_shadow_cache(shadow_frustums, count, memo_ctx.atlas_gen, scratch);
            return;
        }

        let active_frustums = &shadow_frustums[..count];
        let mut tile = ShadowCullTile::new();
        let mut sort = CasterSortTracker::new();

        let precomputed_cache_masks =
            scratch.mesh_cache.active_this_view && !scratch.mesh_cache.entries.is_empty();
        if precomputed_cache_masks {
            Self::precompute_cached_shadow_masks(active_frustums, candidate_mask, scratch);
        }

        // 1. SIMD multi-slot culling for camera-visible opaque shadow casters.
        Self::cull_visible_shadow_casters(
            active_frustums,
            candidate_mask,
            precomputed_cache_masks,
            scratch,
            &mut tile,
            &mut sort,
        );
        // 2a. Cached off-camera shadow casters directly from `MeshPrepCache` SoA arrays.
        if precomputed_cache_masks {
            self.cull_cached_offscreen_casters(
                (device, queue),
                (scene, worlds),
                frame,
                scratch,
                &mut sort,
            );
        }
        // 2b. SIMD multi-slot culling and lightweight packing for uncached/LOD off-camera casters.
        self.cull_uncached_offscreen_casters(
            device,
            queue,
            (scene, worlds),
            frame,
            active_frustums,
            candidate_mask,
            scratch,
            &mut tile,
            &mut sort,
        );

        // 3. Zero-allocation O(N + B) bucketed ordering by `(batch_order, inst_idx)` when needed.
        if !sort.already_sorted && self.batch_order.len() > 1 && scratch.assigned_casters.len() > 1
        {
            Self::bucket_sort_assigned_casters(self.batch_order.len(), scratch);
        }

        self.build_shadow_draw_lists(scratch);
        #[cfg(feature = "skinned")]
        self.build_skinned_shadow_draws(count, candidate_mask, shadow_frustums, scratch);

        self.assign_instanced_shadow_draws(scene, worlds, shadow_frustums);
        #[cfg(feature = "vat")]
        self.assign_vat_shadow_draws(
            &mut scratch.offscreen_vat_casters,
            &mut scratch.assigned_vat_casters,
            shadow_frustums,
        );
        self.evaluate_shadow_cache_with_preclean(
            shadow_frustums,
            pre_clean_mask,
            &scratch.shadow_memo,
            #[cfg(feature = "skinned")]
            &scratch.skinned_items,
        );
        self.update_shadow_memo_and_truncate_unused(scene, count, &memo_ctx, scratch);
    }

    fn snapshot_camera_instance_lens(&mut self) {
        for &batch_id in &self.batch_order {
            if let Some(batch) = self.batches.get_id_mut(batch_id) {
                batch.camera_instance_len = batch.instances.len();
            }
        }
    }

    fn build_shadow_memo_context(
        &self,
        scene: &Scene,
        count: usize,
        scratch: &PrepareScratch,
    ) -> ShadowMemoContext {
        let main_view = self.offscreen.pass.is_none();
        let atlas_gen = self.shadow_atlas.atlas_generation();
        let atlas_size = self.shadow_atlas.size();
        let layout_matches = self.shadow_cache.enabled
            && self.shadow_cache.atlas_generation == atlas_gen
            && self.shadow_cache.committed_count == count;
        let has_lod_casters = scene.lods().iter().any(|l| l.cast_shadow);
        #[cfg(feature = "skinned")]
        let has_skinned_casters = !scratch.offscreen_skinned_casters.is_empty()
            || scratch
                .skinned_items
                .iter()
                .any(|s| s.cast_shadow && s.pipeline.blend == GpuBlendMode::Opaque);
        #[cfg(not(feature = "skinned"))]
        let has_skinned_casters = false;
        #[cfg(feature = "vat")]
        let base_vat_casters = !scene.vat_meshes().is_empty();
        #[cfg(not(feature = "vat"))]
        let base_vat_casters = false;
        #[cfg(feature = "meshlets")]
        let has_vat_casters = base_vat_casters || !scene.meshlet_meshes().is_empty();
        #[cfg(not(feature = "meshlets"))]
        let has_vat_casters = base_vat_casters;
        let instanced_sig = if main_view {
            self.instanced_shadow_casters_signature(scene)
        } else {
            0
        };
        let meshes_memoable =
            scratch.mesh_cache.active_this_view && scratch.mesh_cache.has_no_uncached_casters;
        ShadowMemoContext {
            main_view,
            atlas_gen,
            atlas_size,
            layout_matches,
            has_lod_casters,
            has_skinned_casters,
            has_vat_casters,
            instanced_sig,
            meshes_memoable,
        }
    }

    fn compute_shadow_pre_clean_mask(
        &self,
        scene: &Scene,
        count: usize,
        ctx: &ShadowMemoContext,
        scratch: &PrepareScratch,
    ) -> u16 {
        let memo = &scratch.shadow_memo;
        let scene_casters_unchanged = ctx.main_view
            && ctx.layout_matches
            && memo.valid
            && memo.scene_id == scene.id()
            && memo.atlas_size == ctx.atlas_size
            && memo.slot_count == count
            && ctx.meshes_memoable
            && scratch.mesh_cache.unchanged_this_view
            && !ctx.has_lod_casters
            && !memo.had_lod_casters
            && !ctx.has_skinned_casters
            && !memo.had_skinned_casters
            && !ctx.has_vat_casters
            && !memo.had_vat_casters
            && ctx.instanced_sig == memo.instanced_casters_sig;
        if !scene_casters_unchanged {
            return 0;
        }
        let mut pre_clean_mask = 0_u16;
        for s in 0..count {
            if self.shadow_is_octa[s] == memo.slot_is_octa[s]
                && mat4_bits_eq(
                    &self.shadow_cache.slot_view_projs[s],
                    &memo.slot_view_projs[s],
                )
                && self.shadow_cache.committed_signatures[s] == Some(memo.slot_signatures[s])
            {
                pre_clean_mask |= 1_u16 << s;
            }
        }
        pre_clean_mask
    }

    fn commit_all_clean_shadow_cache(
        &mut self,
        shadow_frustums: &[Frustum; MAX_SHADOW_MAPS],
        count: usize,
        atlas_gen: u64,
        scratch: &PrepareScratch,
    ) {
        self.shadow_cache.pending_atlas_generation = atlas_gen;
        self.shadow_cache.pending_count = count;
        for (slot, &frustum) in shadow_frustums.iter().enumerate().take(count) {
            self.shadow_cache.pending_frustums[slot] = Some(frustum);
            self.shadow_cache.pending_signatures[slot] = scratch.shadow_memo.slot_signatures[slot];
            self.shadow_cache.dirty_slots[slot] = false;
        }
        self.shadow_cache.dirty_count = 0;
        self.shadow_cache.cached_count = count;
    }

    fn precompute_cached_shadow_masks(
        active_frustums: &[Frustum],
        candidate_mask: u16,
        scratch: &mut PrepareScratch,
    ) {
        let n = scratch.mesh_cache.entries.len();
        scratch.mesh_cache.in_shadow_scratch.resize(n, false);
        scratch.mesh_cache.shadow_mask_scratch.resize(n, 0);
        let mut first_slot = true;
        let mut rem = candidate_mask;
        while rem != 0 {
            let slot = rem.trailing_zeros() as usize;
            rem &= rem - 1;
            let Some(frustum) = active_frustums.get(slot) else {
                continue;
            };
            frustum.intersects_aabbs_batch(
                (
                    &scratch.mesh_cache.cx[..n],
                    &scratch.mesh_cache.cy[..n],
                    &scratch.mesh_cache.cz[..n],
                ),
                (
                    &scratch.mesh_cache.hx[..n],
                    &scratch.mesh_cache.hy[..n],
                    &scratch.mesh_cache.hz[..n],
                ),
                &mut scratch.mesh_cache.in_shadow_scratch[..n],
            );
            let bit = 1_u16 << slot;
            let hits = &scratch.mesh_cache.in_shadow_scratch[..n];
            let masks = &mut scratch.mesh_cache.shadow_mask_scratch[..n];
            if first_slot {
                for (m, &h) in masks.iter_mut().zip(hits) {
                    *m = if h { bit } else { 0 };
                }
                first_slot = false;
            } else {
                for (m, &h) in masks.iter_mut().zip(hits) {
                    if h {
                        *m |= bit;
                    }
                }
            }
        }
        if first_slot {
            scratch.mesh_cache.shadow_mask_scratch[..n].fill(0);
        }
        for &raw_idx in &scratch.mesh_cache.non_default_indices {
            let idx = raw_idx as usize;
            let meta = scratch.mesh_cache.entries[idx];
            if !meta.is_frustum_culled() {
                scratch.mesh_cache.shadow_mask_scratch[idx] =
                    if meta.is_active() { candidate_mask } else { 0 };
            }
        }
    }

    fn cull_visible_shadow_casters(
        active_frustums: &[Frustum],
        candidate_mask: u16,
        cache_masks_precomputed: bool,
        scratch: &mut PrepareScratch,
        tile: &mut ShadowCullTile,
        sort: &mut CasterSortTracker,
    ) {
        if cache_masks_precomputed {
            let vis_len = scratch.visible_casters.len();
            let mut has_uncached = false;
            for idx in 0..vis_len {
                let vc = scratch.visible_casters[idx];
                if vc.cache_entry_idx != u32::MAX {
                    let mask = if vc.bounded {
                        scratch.mesh_cache.shadow_mask_scratch[vc.cache_entry_idx as usize]
                    } else {
                        candidate_mask
                    };
                    if mask != 0 {
                        sort.record(vc.batch_order, vc.inst_idx);
                        scratch.assigned_casters.push(AssignedCaster::new(
                            vc.batch_id,
                            vc.batch_order,
                            vc.inst_idx,
                            mask,
                            vc.cutout,
                        ));
                    }
                } else {
                    has_uncached = true;
                }
            }
            if !has_uncached {
                return;
            }
        }

        let vis_casters = &scratch.visible_casters;
        let mut tile_base = 0;
        while tile_base < vis_casters.len() {
            let tile_len = (vis_casters.len() - tile_base).min(CULL_TILE);
            let mut batch_n = 0;
            for (i, (vc, mask_slot)) in vis_casters[tile_base..tile_base + tile_len]
                .iter()
                .zip(&mut tile.masks[..tile_len])
                .enumerate()
            {
                if cache_masks_precomputed && vc.cache_entry_idx != u32::MAX {
                    *mask_slot = 0;
                    continue;
                }
                if vc.bounded {
                    *mask_slot = 0;
                    tile.cx[batch_n] = vc.center.x;
                    tile.cy[batch_n] = vc.center.y;
                    tile.cz[batch_n] = vc.center.z;
                    tile.hx[batch_n] = vc.half.x;
                    tile.hy[batch_n] = vc.half.y;
                    tile.hz[batch_n] = vc.half.z;
                    tile.batch_slots[batch_n] = i;
                    batch_n += 1;
                } else {
                    *mask_slot = candidate_mask;
                }
            }
            tile.eval(active_frustums, candidate_mask, batch_n);
            for (vc, &mask) in vis_casters[tile_base..tile_base + tile_len]
                .iter()
                .zip(&tile.masks[..tile_len])
            {
                if mask != 0 {
                    sort.record(vc.batch_order, vc.inst_idx);
                    scratch.assigned_casters.push(AssignedCaster::new(
                        vc.batch_id,
                        vc.batch_order,
                        vc.inst_idx,
                        mask,
                        vc.cutout,
                    ));
                }
            }
            tile_base += tile_len;
        }
    }

    fn cull_cached_offscreen_casters(
        &mut self,
        (device, queue): (&wgpu::Device, &wgpu::Queue),
        (scene, worlds): (&Scene, &[Mat4]),
        frame: u64,
        scratch: &mut PrepareScratch,
        sort: &mut CasterSortTracker,
    ) {
        // Bounded standard casters + plane casters are pre-indexed in `caster_runs` /
        // `plane_caster_indices`; unbounded `!has_aabb` casters sit in `non_default_indices`.
        let run_len = scratch.mesh_cache.caster_runs.len();
        for r in 0..run_len {
            let (start, end) = scratch.mesh_cache.caster_runs[r];
            for ei_u32 in start..end {
                let ei = ei_u32 as usize;
                if !scratch.mesh_cache.in_camera[ei] {
                    let mask = scratch.mesh_cache.shadow_mask_scratch[ei];
                    if mask != 0 {
                        self.emit_cached_offscreen_caster(
                            (device, queue),
                            (scene, worlds),
                            (ei, mask, frame),
                            scratch,
                            sort,
                        );
                    }
                }
            }
        }
        let plane_len = scratch.mesh_cache.plane_caster_indices.len();
        for p in 0..plane_len {
            let ei = scratch.mesh_cache.plane_caster_indices[p] as usize;
            if !scratch.mesh_cache.in_camera[ei] {
                let mask = scratch.mesh_cache.shadow_mask_scratch[ei];
                if mask != 0 {
                    self.emit_cached_offscreen_caster(
                        (device, queue),
                        (scene, worlds),
                        (ei, mask, frame),
                        scratch,
                        sort,
                    );
                }
            }
        }
        let nd_len = scratch.mesh_cache.non_default_indices.len();
        for k in 0..nd_len {
            let ei = scratch.mesh_cache.non_default_indices[k] as usize;
            if scratch.mesh_cache.in_camera[ei] {
                continue;
            }
            let meta = scratch.mesh_cache.entries[ei];
            if !meta.has_aabb()
                && !meta.is_fallback()
                && meta.is_active()
                && meta.cast_shadow()
                && scratch.mesh_cache.mat_slots[meta.mat_slot as usize].is_opaque_caster_mat
            {
                let mask = scratch.mesh_cache.shadow_mask_scratch[ei];
                if mask != 0 {
                    self.emit_cached_offscreen_caster(
                        (device, queue),
                        (scene, worlds),
                        (ei, mask, frame),
                        scratch,
                        sort,
                    );
                }
            }
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "culls uncached and LOD off-camera shadow casters against active frustums"
    )]
    fn cull_uncached_offscreen_casters(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        (scene, worlds): (&Scene, &[Mat4]),
        frame: u64,
        active_frustums: &[Frustum],
        candidate_mask: u16,
        scratch: &mut PrepareScratch,
        tile: &mut ShadowCullTile,
        sort: &mut CasterSortTracker,
    ) {
        if scratch.offscreen_casters.is_empty() {
            return;
        }
        let mut batch_cache = BatchLookupCache::default();
        let mut off_base = 0;
        while off_base < scratch.offscreen_casters.len() {
            let tile_len = (scratch.offscreen_casters.len() - off_base).min(CULL_TILE);
            let mut batch_n = 0;
            for (i, (off, mask_slot)) in scratch.offscreen_casters[off_base..off_base + tile_len]
                .iter()
                .zip(&mut tile.masks[..tile_len])
                .enumerate()
            {
                if off.bounded {
                    *mask_slot = 0;
                    tile.cx[batch_n] = off.center.x;
                    tile.cy[batch_n] = off.center.y;
                    tile.cz[batch_n] = off.center.z;
                    tile.hx[batch_n] = off.half.x;
                    tile.hy[batch_n] = off.half.y;
                    tile.hz[batch_n] = off.half.z;
                    tile.batch_slots[batch_n] = i;
                    batch_n += 1;
                } else {
                    *mask_slot = candidate_mask;
                }
            }
            tile.eval(active_frustums, candidate_mask, batch_n);
            for (i, &slot_mask) in tile.masks[..tile_len].iter().enumerate() {
                if slot_mask == 0 {
                    continue;
                }
                let off = scratch.offscreen_casters[off_base + i];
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
                let Some((batch_id, batch_order, instance, cutout)) = materialized else {
                    continue;
                };
                let Some(batch) = self.batches.get_id_mut(batch_id) else {
                    continue;
                };
                let inst_idx = batch.instances.len() as u32;
                batch.instances.push(instance);
                sort.record(batch_order as u32, inst_idx);
                scratch.assigned_casters.push(AssignedCaster::new(
                    batch_id,
                    batch_order as u32,
                    inst_idx,
                    slot_mask,
                    cutout,
                ));
            }
            off_base += tile_len;
        }
    }

    pub(super) fn materialize_offscreen_mesh_caster(
        &mut self,
        (device, queue): (&wgpu::Device, &wgpu::Queue),
        (scene, worlds): (&Scene, &[Mat4]),
        (entry_index, probe, morph_idx, frame): (u32, Option<relic_core::CubeCameraId>, u32, u64),
        scratch: &PrepareScratch,
        batch_cache: &mut BatchLookupCache,
    ) -> Option<MaterializedCaster> {
        let entry = scene.meshes().get(entry_index as usize)?;
        let scene_id = scene.id();
        let morphed = (morph_idx != u32::MAX)
            .then(|| scratch.offscreen_morphed.get(morph_idx as usize))
            .flatten();
        let world = worlds
            .get(entry.node.index())
            .copied()
            .unwrap_or(Mat4::IDENTITY);
        let (raw_key, geom_scale) = match morphed {
            Some(_) => (GeoKey::Morphed(scene_id, entry.node), Vec3::ONE),
            None => (GeoKey::of(&entry.geometry), base_scale(&entry.geometry)),
        };
        let key = self.probed_key(scene_id, entry.node, probe, raw_key, morphed.is_none());
        let (world_scale, world_rot, world_pos) = decompose_world(scene, worlds, entry.node, world);
        let (instance, cutout) = self.build_offscreen_caster_instance(
            (device, queue),
            scene,
            &entry.material,
            entry.receive_shadow,
            (world_pos, world_scale, geom_scale, world_rot),
            frame,
        );
        let (batch_id, batch_order) = if let Some(&(morph_gen, ref mesh_arc)) = morphed {
            batch_cache.invalidate(&key);
            self.ensure_morphed_batch(device, queue, key, mesh_arc, morph_gen, frame)
        } else if let Some(hit) = batch_cache.get(&key) {
            hit
        } else {
            let res = self.ensure_batch(device, key, &entry.geometry, frame);
            batch_cache.insert(key, res.0, res.1);
            res
        };
        Some((batch_id, batch_order, instance, cutout))
    }

    pub(super) fn materialize_offscreen_lod_caster(
        &mut self,
        (device, queue): (&wgpu::Device, &wgpu::Queue),
        (scene, worlds): (&Scene, &[Mat4]),
        (lod_index, primary_level, frame): (u32, u32, u64),
        batch_cache: &mut BatchLookupCache,
    ) -> Option<MaterializedCaster> {
        let lod = scene.lods().get(lod_index as usize)?;
        let primary_geo = &lod.levels.get(primary_level as usize)?.geometry;
        let world = worlds
            .get(lod.node.index())
            .copied()
            .unwrap_or(Mat4::IDENTITY);
        let key = GeoKey::of(primary_geo);
        let geom_scale = base_scale(primary_geo);
        let (world_scale, world_rot, world_pos) = decompose_world(scene, worlds, lod.node, world);
        let (instance, cutout) = self.build_offscreen_caster_instance(
            (device, queue),
            scene,
            &lod.material,
            lod.receive_shadow,
            (world_pos, world_scale, geom_scale, world_rot),
            frame,
        );
        let (batch_id, batch_order) = if let Some(hit) = batch_cache.get(&key) {
            hit
        } else {
            let res = self.ensure_batch(device, key, primary_geo, frame);
            batch_cache.insert(key, res.0, res.1);
            res
        };
        Some((batch_id, batch_order, instance, cutout))
    }

    fn build_offscreen_caster_instance(
        &mut self,
        (device, queue): (&wgpu::Device, &wgpu::Queue),
        scene: &Scene,
        material: &relic_core::StandardMaterial,
        receive_shadow: bool,
        (world_pos, world_scale, geom_scale, world_rot): (Vec3, Vec3, Vec3, Quat),
        frame: u64,
    ) -> (InstanceData, Option<(MatTexId, bool)>) {
        if material.is_alpha_masked() {
            let inst = InstanceData::for_material(
                material,
                receive_shadow,
                world_pos,
                (world_scale, geom_scale),
                world_rot,
            );
            let tex = self.resolve_material_textures(device, queue, scene, material, frame);
            (inst, Some((tex, material.double_sided)))
        } else {
            (
                InstanceData::for_shadow_caster(world_pos, world_scale * geom_scale, world_rot),
                None,
            )
        }
    }

    fn bucket_sort_assigned_casters(batch_order_len: usize, scratch: &mut PrepareScratch) {
        let mut num_buckets = batch_order_len;
        for c in &scratch.assigned_casters {
            num_buckets = num_buckets.max(c.batch_order as usize + 1);
        }
        scratch.caster_batch_offsets.clear();
        scratch.caster_batch_offsets.resize(num_buckets + 1, 0);
        for c in &scratch.assigned_casters {
            scratch.caster_batch_offsets[c.batch_order as usize + 1] += 1;
        }
        for b in 1..=num_buckets {
            scratch.caster_batch_offsets[b] += scratch.caster_batch_offsets[b - 1];
        }
        scratch.assigned_casters_sorted.resize(
            scratch.assigned_casters.len(),
            AssignedCaster::new(BatchId(0), 0, 0, 0, None),
        );
        for &c in &scratch.assigned_casters {
            let dst = &mut scratch.caster_batch_offsets[c.batch_order as usize];
            scratch.assigned_casters_sorted[*dst as usize] = c;
            *dst += 1;
        }
        std::mem::swap(
            &mut scratch.assigned_casters,
            &mut scratch.assigned_casters_sorted,
        );
    }

    /// Single-pass scattering of sorted casters into per-slot coalesced draw ranges, visiting
    /// only the slots each caster actually intersects instead of scanning every caster per slot.
    fn build_shadow_draw_lists(&mut self, scratch: &PrepareScratch) {
        for &caster in &scratch.assigned_casters {
            let cutout = caster.cutout();
            let mut rem = caster.slot_mask;
            while rem != 0 {
                let slot = rem.trailing_zeros() as usize;
                rem &= rem - 1;
                let slot_list = &mut self.shadow_draws[slot];
                match slot_list.last_mut() {
                    Some(last)
                        if last.batch_id == caster.batch_id
                            && last.cutout == cutout
                            && last.range.end == caster.inst_idx =>
                    {
                        last.range.end = caster.inst_idx + 1;
                    }
                    _ => slot_list.push(ShadowBatchDraw {
                        batch_id: caster.batch_id,
                        range: caster.inst_idx..caster.inst_idx + 1,
                        cutout,
                    }),
                }
            }
        }
    }

    #[cfg(feature = "skinned")]
    fn build_skinned_shadow_draws(
        &mut self,
        count: usize,
        candidate_mask: u16,
        shadow_frustums: &[Frustum; MAX_SHADOW_MAPS],
        scratch: &mut PrepareScratch,
    ) {
        for off_skin in scratch.offscreen_skinned_casters.drain(..) {
            let any_slot = (0..count).any(|slot| {
                (candidate_mask & (1_u16 << slot)) != 0
                    && (!off_skin.frustum_culled
                        || off_skin
                            .world_aabb
                            .is_none_or(|b| shadow_frustums[slot].intersects_aabb(&b)))
            });
            if any_slot {
                scratch.skinned_items.push(off_skin);
            }
        }

        for (slot, slot_frustum) in shadow_frustums.iter().enumerate().take(count) {
            if (candidate_mask & (1_u16 << slot)) == 0 {
                continue;
            }
            let slot_list = &mut self.skinned_shadow_draws[slot];
            for (idx, item) in scratch.skinned_items.iter().enumerate() {
                if !item.cast_shadow || item.pipeline.blend != GpuBlendMode::Opaque {
                    continue;
                }
                let visible_in_slot = !item.frustum_culled
                    || item
                        .world_aabb
                        .is_none_or(|b| slot_frustum.intersects_aabb(&b));
                if !visible_in_slot {
                    continue;
                }
                match slot_list.last_mut() {
                    Some(last) if last.end == idx => {
                        last.end = idx + 1;
                    }
                    _ => slot_list.push(idx..idx + 1),
                }
            }
        }
    }

    fn update_shadow_memo_and_truncate_unused(
        &mut self,
        scene: &Scene,
        count: usize,
        ctx: &ShadowMemoContext,
        scratch: &mut PrepareScratch,
    ) {
        if ctx.main_view {
            let memo = &mut scratch.shadow_memo;
            memo.valid = self.shadow_cache.enabled
                && ctx.meshes_memoable
                && !ctx.has_lod_casters
                && !ctx.has_skinned_casters
                && !ctx.has_vat_casters
                // A cutout may cast the checkerboard's shadow: look again once its texture is back.
                && self.textures.missing() == 0;
            if memo.valid {
                memo.scene_id = scene.id();
                memo.atlas_size = ctx.atlas_size;
                memo.slot_count = count;
                memo.had_lod_casters = ctx.has_lod_casters;
                memo.had_skinned_casters = ctx.has_skinned_casters;
                memo.had_vat_casters = ctx.has_vat_casters;
                memo.instanced_casters_sig = ctx.instanced_sig;
                memo.slot_is_octa[..count].copy_from_slice(&self.shadow_is_octa[..count]);
                memo.slot_view_projs[..count]
                    .copy_from_slice(&self.shadow_cache.slot_view_projs[..count]);
                memo.slot_signatures[..count]
                    .copy_from_slice(&self.shadow_cache.pending_signatures[..count]);
            }
        }

        // Strip unused off-camera shadow-caster instances when every shadow-atlas tile hit cache,
        // avoiding multi-megabyte StagingBelt uploads for instances no GPU pass will read.
        if self.shadow_cache.dirty_count() == 0 {
            for &batch_id in &self.batch_order {
                if let Some(batch) = self.batches.get_id_mut(batch_id)
                    && batch.instances.len() > batch.camera_instance_len
                {
                    batch.instances.truncate(batch.camera_instance_len);
                }
            }
        }
    }
}
