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

impl Renderer {
    fn emit_cached_offscreen_caster(
        &mut self,
        (device, queue): (&wgpu::Device, &wgpu::Queue),
        (scene, worlds): (&Scene, &[Mat4]),
        (ei, slot_mask, frame): (usize, u16, u64),
        scratch: &mut PrepareScratch,
        (prev_sort_key, already_sorted): (&mut u64, &mut bool),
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
        let sort_key = ((batch_order as u64) << 32) | u64::from(inst_idx);
        if sort_key < *prev_sort_key {
            *already_sorted = false;
        }
        *prev_sort_key = sort_key;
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
        scene: &Scene,
        frame: u64,
        shadow_frustums: &[Frustum; MAX_SHADOW_MAPS],
        scratch: &mut PrepareScratch,
    ) {
        for &batch_id in &self.batch_order {
            if let Some(batch) = self.batches.get_id_mut(batch_id) {
                batch.camera_instance_len = batch.instances.len();
            }
        }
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
        let has_vat_casters = !scene.vat_meshes().is_empty();
        #[cfg(not(feature = "vat"))]
        let has_vat_casters = false;

        let instanced_sig = self.instanced_shadow_casters_signature(scene);
        let meshes_memoable =
            scratch.mesh_cache.active_this_view && scratch.mesh_cache.has_no_uncached_casters;
        let scene_casters_unchanged = main_view
            && layout_matches
            && scratch.shadow_memo.valid
            && scratch.shadow_memo.scene_id == scene.id()
            && scratch.shadow_memo.atlas_size == atlas_size
            && scratch.shadow_memo.slot_count == count
            && meshes_memoable
            && scratch.mesh_cache.unchanged_this_view
            && !has_lod_casters
            && !scratch.shadow_memo.had_lod_casters
            && !has_skinned_casters
            && !scratch.shadow_memo.had_skinned_casters
            && !has_vat_casters
            && !scratch.shadow_memo.had_vat_casters
            && instanced_sig == scratch.shadow_memo.instanced_casters_sig;

        let mut pre_clean_mask = 0_u16;
        if scene_casters_unchanged {
            for s in 0..count {
                if self.shadow_is_octa[s] == scratch.shadow_memo.slot_is_octa[s]
                    && mat4_bits_eq(
                        &self.shadow_cache.slot_view_projs[s],
                        &scratch.shadow_memo.slot_view_projs[s],
                    )
                    && self.shadow_cache.committed_signatures[s]
                        == Some(scratch.shadow_memo.slot_signatures[s])
                {
                    pre_clean_mask |= 1_u16 << s;
                }
            }
        }
        let all_slots_mask = ((1_u32 << count) - 1) as u16;
        let candidate_mask = all_slots_mask & !pre_clean_mask;
        if candidate_mask == 0 {
            self.shadow_cache.pending_atlas_generation = atlas_gen;
            self.shadow_cache.pending_count = count;
            for (slot, &frustum) in shadow_frustums.iter().enumerate().take(count) {
                self.shadow_cache.pending_frustums[slot] = Some(frustum);
                self.shadow_cache.pending_signatures[slot] =
                    scratch.shadow_memo.slot_signatures[slot];
                self.shadow_cache.dirty_slots[slot] = false;
            }
            self.shadow_cache.dirty_count = 0;
            self.shadow_cache.cached_count = count;
            return;
        }

        let active_frustums = &shadow_frustums[..count];
        let mut cx = [0.0_f32; CULL_TILE];
        let mut cy = [0.0_f32; CULL_TILE];
        let mut cz = [0.0_f32; CULL_TILE];
        let mut hx = [0.0_f32; CULL_TILE];
        let mut hy = [0.0_f32; CULL_TILE];
        let mut hz = [0.0_f32; CULL_TILE];
        let mut batch_slots = [0_usize; CULL_TILE];
        let mut masks = [0_u16; CULL_TILE];
        let mut already_sorted = true;
        let mut prev_sort_key = 0_u64;

        // 1. SIMD multi-slot culling for camera-visible opaque shadow casters.
        {
            let vis_casters = &scratch.visible_casters;
            let mut tile_base = 0;
            while tile_base < vis_casters.len() {
                let tile_len = (vis_casters.len() - tile_base).min(CULL_TILE);
                let mut batch_n = 0;
                for (i, (vc, mask_slot)) in vis_casters[tile_base..tile_base + tile_len]
                    .iter()
                    .zip(&mut masks[..tile_len])
                    .enumerate()
                {
                    if vc.bounded {
                        *mask_slot = 0;
                        cx[batch_n] = vc.center.x;
                        cy[batch_n] = vc.center.y;
                        cz[batch_n] = vc.center.z;
                        hx[batch_n] = vc.half.x;
                        hy[batch_n] = vc.half.y;
                        hz[batch_n] = vc.half.z;
                        batch_slots[batch_n] = i;
                        batch_n += 1;
                    } else {
                        *mask_slot = candidate_mask;
                    }
                }
                eval_shadow_slot_masks_filtered_simd(
                    active_frustums,
                    candidate_mask,
                    (&cx, &cy, &cz),
                    (&hx, &hy, &hz),
                    &batch_slots[..batch_n],
                    &mut masks,
                );
                for (vc, &mask) in vis_casters[tile_base..tile_base + tile_len]
                    .iter()
                    .zip(&masks[..tile_len])
                {
                    if mask != 0 {
                        let sort_key = ((u64::from(vc.batch_order)) << 32) | u64::from(vc.inst_idx);
                        if sort_key < prev_sort_key {
                            already_sorted = false;
                        }
                        prev_sort_key = sort_key;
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

        // 2a. Cached off-camera shadow casters directly from `MeshPrepCache` SoA arrays.
        if scratch.mesh_cache.active_this_view && !scratch.mesh_cache.entries.is_empty() {
            let worlds = scene.graph().world_matrices_slice();
            let n = scratch.mesh_cache.entries.len();
            if candidate_mask.count_ones() == 1 {
                let single_slot = candidate_mask.trailing_zeros() as usize;
                let single_bit = 1_u16 << single_slot;
                scratch.mesh_cache.in_shadow_scratch.resize(n, false);
                active_frustums[single_slot].intersects_aabbs_batch(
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
                for ei in 0..n {
                    if scratch.mesh_cache.in_camera[ei] {
                        continue;
                    }
                    let meta = scratch.mesh_cache.entries[ei];
                    if !meta.is_active()
                        || !meta.cast_shadow()
                        || !scratch.mesh_cache.mat_slots[meta.mat_slot as usize]
                            .is_opaque_caster_mat
                    {
                        continue;
                    }
                    if meta.is_frustum_culled() && !scratch.mesh_cache.in_shadow_scratch[ei] {
                        continue;
                    }
                    self.emit_cached_offscreen_caster(
                        (device, queue),
                        (scene, worlds),
                        (ei, single_bit, frame),
                        scratch,
                        (&mut prev_sort_key, &mut already_sorted),
                    );
                }
            } else {
                let mut tile_entries = [0_usize; CULL_TILE];
                let mut tile_len = 0_usize;
                let mut batch_n = 0_usize;
                let mut ei = 0_usize;
                while ei <= n {
                    let flush = ei == n || tile_len == CULL_TILE;
                    if flush && tile_len > 0 {
                        eval_shadow_slot_masks_filtered_simd(
                            active_frustums,
                            candidate_mask,
                            (&cx, &cy, &cz),
                            (&hx, &hy, &hz),
                            &batch_slots[..batch_n],
                            &mut masks,
                        );
                        for slot_i in 0..tile_len {
                            let slot_mask = masks[slot_i];
                            if slot_mask != 0 {
                                self.emit_cached_offscreen_caster(
                                    (device, queue),
                                    (scene, worlds),
                                    (tile_entries[slot_i], slot_mask, frame),
                                    scratch,
                                    (&mut prev_sort_key, &mut already_sorted),
                                );
                            }
                        }
                        tile_len = 0;
                        batch_n = 0;
                    }
                    if ei == n {
                        break;
                    }
                    if !scratch.mesh_cache.in_camera[ei] {
                        let meta = scratch.mesh_cache.entries[ei];
                        if meta.is_active()
                            && meta.cast_shadow()
                            && scratch.mesh_cache.mat_slots[meta.mat_slot as usize]
                                .is_opaque_caster_mat
                        {
                            let slot_i = tile_len;
                            tile_entries[slot_i] = ei;
                            tile_len += 1;
                            if meta.is_frustum_culled() {
                                masks[slot_i] = 0;
                                cx[batch_n] = scratch.mesh_cache.cx[ei];
                                cy[batch_n] = scratch.mesh_cache.cy[ei];
                                cz[batch_n] = scratch.mesh_cache.cz[ei];
                                hx[batch_n] = scratch.mesh_cache.hx[ei];
                                hy[batch_n] = scratch.mesh_cache.hy[ei];
                                hz[batch_n] = scratch.mesh_cache.hz[ei];
                                batch_slots[batch_n] = slot_i;
                                batch_n += 1;
                            } else {
                                masks[slot_i] = candidate_mask;
                            }
                        }
                    }
                    ei += 1;
                }
            }
        }

        // 2b. SIMD multi-slot culling and lightweight packing for uncached/LOD off-camera casters.
        if !scratch.offscreen_casters.is_empty() {
            let scene_id = scene.id();
            let meshes = scene.meshes();
            let lods = scene.lods();
            let worlds = scene.graph().world_matrices_slice();
            let mut batch_cache = BatchLookupCache::default();
            let mut off_base = 0;
            while off_base < scratch.offscreen_casters.len() {
                let tile_len = (scratch.offscreen_casters.len() - off_base).min(CULL_TILE);
                let mut batch_n = 0;
                for (i, (off, mask_slot)) in scratch.offscreen_casters
                    [off_base..off_base + tile_len]
                    .iter()
                    .zip(&mut masks[..tile_len])
                    .enumerate()
                {
                    if off.bounded {
                        *mask_slot = 0;
                        cx[batch_n] = off.center.x;
                        cy[batch_n] = off.center.y;
                        cz[batch_n] = off.center.z;
                        hx[batch_n] = off.half.x;
                        hy[batch_n] = off.half.y;
                        hz[batch_n] = off.half.z;
                        batch_slots[batch_n] = i;
                        batch_n += 1;
                    } else {
                        *mask_slot = candidate_mask;
                    }
                }
                eval_shadow_slot_masks_filtered_simd(
                    active_frustums,
                    candidate_mask,
                    (&cx, &cy, &cz),
                    (&hx, &hy, &hz),
                    &batch_slots[..batch_n],
                    &mut masks,
                );
                for (i, &slot_mask) in masks[..tile_len].iter().enumerate() {
                    if slot_mask == 0 {
                        continue;
                    }
                    let off = scratch.offscreen_casters[off_base + i];
                    let (batch_id, batch_order, instance, cutout) = match off.kind {
                        OffscreenCasterKind::Mesh {
                            entry_index,
                            probe,
                            morph_idx,
                        } => {
                            let Some(entry) = meshes.get(entry_index as usize) else {
                                continue;
                            };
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
                            let key = self.probed_key(
                                scene_id,
                                entry.node,
                                probe,
                                raw_key,
                                morphed.is_none(),
                            );
                            let (world_scale, world_rot, world_pos) =
                                decompose_world(scene, worlds, entry.node, world);
                            let (instance, cutout) = if entry.material.is_alpha_masked() {
                                let inst = InstanceData::for_material(
                                    &entry.material,
                                    entry.receive_shadow,
                                    world_pos,
                                    (world_scale, geom_scale),
                                    world_rot,
                                );
                                let tex = self.resolve_material_textures(
                                    device,
                                    queue,
                                    scene,
                                    &entry.material,
                                    frame,
                                );
                                (inst, Some((tex, entry.material.double_sided)))
                            } else {
                                (
                                    InstanceData::for_shadow_caster(
                                        world_pos,
                                        world_scale * geom_scale,
                                        world_rot,
                                    ),
                                    None,
                                )
                            };
                            let (batch_id, batch_order) = if let Some(&(morph_gen, ref mesh_arc)) =
                                morphed
                            {
                                batch_cache.invalidate(&key);
                                self.ensure_morphed_batch(
                                    device, queue, key, mesh_arc, morph_gen, frame,
                                )
                            } else if let Some(hit) = batch_cache.get(&key) {
                                hit
                            } else {
                                let res = self.ensure_batch(device, key, &entry.geometry, frame);
                                batch_cache.insert(key, res.0, res.1);
                                res
                            };
                            (batch_id, batch_order, instance, cutout)
                        }
                        OffscreenCasterKind::Lod {
                            lod_index,
                            primary_level,
                        } => {
                            let Some(lod) = lods.get(lod_index as usize) else {
                                continue;
                            };
                            let Some(level) = lod.levels.get(primary_level as usize) else {
                                continue;
                            };
                            let primary_geo = &level.geometry;
                            let world = worlds
                                .get(lod.node.index())
                                .copied()
                                .unwrap_or(Mat4::IDENTITY);
                            let key = GeoKey::of(primary_geo);
                            let geom_scale = base_scale(primary_geo);
                            let (world_scale, world_rot, w_pos) =
                                decompose_world(scene, worlds, lod.node, world);
                            let (instance, cutout) = if lod.material.is_alpha_masked() {
                                let inst = InstanceData::for_material(
                                    &lod.material,
                                    lod.receive_shadow,
                                    w_pos,
                                    (world_scale, geom_scale),
                                    world_rot,
                                );
                                let tex = self.resolve_material_textures(
                                    device,
                                    queue,
                                    scene,
                                    &lod.material,
                                    frame,
                                );
                                (inst, Some((tex, lod.material.double_sided)))
                            } else {
                                (
                                    InstanceData::for_shadow_caster(
                                        w_pos,
                                        world_scale * geom_scale,
                                        world_rot,
                                    ),
                                    None,
                                )
                            };
                            let (batch_id, batch_order) = if let Some(hit) = batch_cache.get(&key) {
                                hit
                            } else {
                                let res = self.ensure_batch(device, key, primary_geo, frame);
                                batch_cache.insert(key, res.0, res.1);
                                res
                            };
                            (batch_id, batch_order, instance, cutout)
                        }
                    };
                    let Some(batch) = self.batches.get_id_mut(batch_id) else {
                        continue;
                    };
                    let inst_idx = batch.instances.len() as u32;
                    batch.instances.push(instance);
                    let sort_key = ((batch_order as u64) << 32) | u64::from(inst_idx);
                    if sort_key < prev_sort_key {
                        already_sorted = false;
                    }
                    prev_sort_key = sort_key;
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

        // 3. Zero-allocation O(N + B) bucketed ordering by `(batch_order, inst_idx)` when needed.
        if !already_sorted && self.batch_order.len() > 1 && scratch.assigned_casters.len() > 1 {
            let mut num_buckets = self.batch_order.len();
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

        let mut rem_slots = candidate_mask;
        while rem_slots != 0 {
            let slot = rem_slots.trailing_zeros() as usize;
            rem_slots &= rem_slots - 1;
            let bit = 1_u16 << slot;
            let slot_list = &mut self.shadow_draws[slot];
            for &caster in &scratch.assigned_casters {
                if (caster.slot_mask & bit) == 0 {
                    continue;
                }
                let cutout = caster.cutout();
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

        #[cfg(feature = "skinned")]
        {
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

        self.assign_instanced_shadow_draws(scene, shadow_frustums);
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

        if main_view {
            let memo = &mut scratch.shadow_memo;
            memo.valid = self.shadow_cache.enabled
                && meshes_memoable
                && !has_lod_casters
                && !has_skinned_casters
                && !has_vat_casters;
            if memo.valid {
                memo.scene_id = scene.id();
                memo.atlas_size = atlas_size;
                memo.slot_count = count;
                memo.had_lod_casters = has_lod_casters;
                memo.had_skinned_casters = has_skinned_casters;
                memo.had_vat_casters = has_vat_casters;
                memo.instanced_casters_sig = instanced_sig;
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
