//! SIMD multi-slot shadow-caster assignment, zero-allocation `O(N + B)` batch ordering, and
//! deterministic per-tile shadow-cache evaluation for [`super::Renderer`].

use std::hash::{Hash, Hasher};

use glam::{Mat4, Vec3};
use relic_core::{Frustum, Scene};

use super::batch_arena::{BatchId, BatchLookupCache};
use super::cull::{CULL_TILE, decompose_world, eval_shadow_slot_masks_simd};
use super::geo_key::{GeoKey, base_scale};
use super::scratch::{AssignedCaster, OffscreenCasterKind, PrepareScratch};
#[cfg(feature = "skinned")]
use super::scratch::{SkinnedItem, SkinnedPaletteUniforms};
use super::shadow_cache::DeterministicHasher;
use super::{Renderer, ShadowBatchDraw};
#[cfg(feature = "skinned")]
use crate::mesh::GpuBlendMode;
use crate::mesh::InstanceData;
use crate::shadow::MAX_SHADOW_MAPS;

/// The signature of the casters in a shadow tile, whatever order they are drawn in.
#[derive(Clone, Copy, Debug, Default)]
struct CasterSet {
    count: u64,
    sum: u64,
}

impl CasterSet {
    #[inline]
    fn add(&mut self, caster: DeterministicHasher) {
        self.count += 1;
        self.sum = self.sum.wrapping_add(caster.finish());
    }
}

impl Renderer {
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
        if self.shadow_count > 0 {
            self.shadow_atlas.ensure_atlas(device);
            self.shadow_last_used_frame = frame;
            let active_frustums = &shadow_frustums[..self.shadow_count];
            let all_slots_mask = ((1_u32 << self.shadow_count) - 1) as u16;

            let mut cx = [0.0_f32; CULL_TILE];
            let mut cy = [0.0_f32; CULL_TILE];
            let mut cz = [0.0_f32; CULL_TILE];
            let mut hx = [0.0_f32; CULL_TILE];
            let mut hy = [0.0_f32; CULL_TILE];
            let mut hz = [0.0_f32; CULL_TILE];
            let mut batch_slots = [0_usize; CULL_TILE];
            let mut masks = [0_u16; CULL_TILE];

            // 1. SIMD multi-slot culling for camera-visible opaque shadow casters.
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
                        *mask_slot = all_slots_mask;
                    }
                }
                eval_shadow_slot_masks_simd(
                    active_frustums,
                    &cx,
                    &cy,
                    &cz,
                    &hx,
                    &hy,
                    &hz,
                    &batch_slots[..batch_n],
                    &mut masks,
                );
                for (vc, &mask) in vis_casters[tile_base..tile_base + tile_len]
                    .iter()
                    .zip(&masks[..tile_len])
                {
                    if mask != 0 {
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

            // 2. SIMD multi-slot culling and lightweight packing for off-camera shadow casters.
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
                            *mask_slot = all_slots_mask;
                        }
                    }
                    eval_shadow_slot_masks_simd(
                        active_frustums,
                        &cx,
                        &cy,
                        &cz,
                        &hx,
                        &hy,
                        &hz,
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
                                    None => {
                                        (GeoKey::of(&entry.geometry), base_scale(&entry.geometry))
                                    }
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
                                let (batch_id, batch_order) =
                                    if let Some(&(morph_gen, ref mesh_arc)) = morphed {
                                        batch_cache.invalidate(&key);
                                        self.ensure_morphed_batch(
                                            device, queue, key, mesh_arc, morph_gen, frame,
                                        )
                                    } else if let Some(hit) = batch_cache.get(&key) {
                                        hit
                                    } else {
                                        let res =
                                            self.ensure_batch(device, key, &entry.geometry, frame);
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
                                let (batch_id, batch_order) = if let Some(hit) =
                                    batch_cache.get(&key)
                                {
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

            // 3. Zero-allocation O(N + B) bucketed ordering by `(batch_order, inst_idx)`.
            // Within any single batch, `inst_idx` is already strictly ascending (`0, 1, 2, ...`).
            if self.batch_order.len() > 1 && scratch.assigned_casters.len() > 1 {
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

            for slot in 0..self.shadow_count {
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
                    let any_slot = (0..self.shadow_count).any(|slot| {
                        !off_skin.frustum_culled
                            || off_skin
                                .world_aabb
                                .is_none_or(|b| shadow_frustums[slot].intersects_aabb(&b))
                    });
                    if any_slot {
                        scratch.skinned_items.push(off_skin);
                    }
                }

                for (slot, slot_frustum) in
                    shadow_frustums.iter().enumerate().take(self.shadow_count)
                {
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
        }
        self.assign_instanced_shadow_draws(scene, shadow_frustums);
        #[cfg(feature = "vat")]
        self.assign_vat_shadow_draws(
            &mut scratch.offscreen_vat_casters,
            &mut scratch.assigned_vat_casters,
            shadow_frustums,
        );
        self.evaluate_shadow_cache(
            shadow_frustums,
            #[cfg(feature = "skinned")]
            &scratch.skinned_items,
        );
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

    /// Computes deterministic per-slot shadow signatures for the prepared frame and marks each
    /// active tile clean or dirty against the atlas's committed state.
    pub(super) fn evaluate_shadow_cache(
        &mut self,
        shadow_frustums: &[Frustum; MAX_SHADOW_MAPS],
        #[cfg(feature = "skinned")] skinned_items: &[SkinnedItem],
    ) {
        let count = self.shadow_count.min(MAX_SHADOW_MAPS);
        let atlas_gen = self.shadow_atlas.atlas_generation();
        let atlas_size = self.shadow_atlas.size();
        self.shadow_cache.pending_atlas_generation = atlas_gen;
        self.shadow_cache.pending_count = count;
        self.shadow_cache.dirty_count = 0;
        self.shadow_cache.cached_count = 0;
        if count == 0 {
            return;
        }
        for (slot, &frustum) in shadow_frustums.iter().enumerate().take(count) {
            self.shadow_cache.pending_frustums[slot] = Some(frustum);
        }
        if !self.shadow_cache.enabled {
            for slot in 0..count {
                self.shadow_cache.dirty_slots[slot] = true;
            }
            self.shadow_cache.dirty_count = count;
            return;
        }

        let layout_matches = self.shadow_cache.atlas_generation == atlas_gen
            && self.shadow_cache.committed_count == count;

        for slot in 0..count {
            let mut h = DeterministicHasher::default();
            h.mix_u64(u64::from(atlas_size));
            h.mix_u64(count as u64);
            h.mix_u64(slot as u64);
            h.write_mat4(self.shadow_cache.slot_view_projs[slot]);

            // The casters count as a set. What the camera sees comes first in the instance buffers,
            // so a viewer who turns round changes their order and their ranges, but not the tile.
            // VAT meshes are the exception: they are hashed as they are drawn, below.
            let mut casters = CasterSet::default();

            // 1. Static / LOD / morphed / retained-instanced mesh shadow draws.
            for draw in &self.shadow_draws[slot] {
                let Some(batch) = self.batches.get_id(draw.batch_id) else {
                    continue;
                };
                let draw_key = batch.key;
                let mut h = DeterministicHasher::default();
                h.mix_u64(1);
                draw_key.hash(&mut h);
                match draw.cutout {
                    None => h.mix_u64(0),
                    Some((tex_id, double_sided)) => {
                        h.mix_u64(1 + u64::from(double_sided));
                        self.material_bgs.albedo_content_id(tex_id).hash(&mut h);
                    }
                }

                if let GeoKey::Morphed(scene_id, node) = draw_key {
                    let morph_gen = self
                        .morphed_meshes
                        .get(&(scene_id, node))
                        .map_or(0, |c| c.value.generation);
                    h.mix_u64(morph_gen);
                }

                h.mix_u64(u64::from(batch.pass.index_count()));
                if batch.pass.is_retained() {
                    h.mix_u64(u64::from(draw.range.start));
                    h.mix_u64(u64::from(draw.range.end));
                    self.instanced.hash_retained_shadow(draw_key, &mut h);
                    casters.add(h);
                } else {
                    let start = (draw.range.start as usize).min(batch.instances.len());
                    let end = (draw.range.end as usize).min(batch.instances.len());
                    let is_cutout = draw.cutout.is_some();
                    for inst in &batch.instances[start..end] {
                        let mut h = h;
                        h.write_f32_pair(inst.pos_emissive[0], inst.pos_emissive[1]);
                        h.write_f32_pair(inst.pos_emissive[2], inst.scale_fog[0]);
                        h.write_f32_pair(inst.scale_fog[1], inst.scale_fog[2]);
                        h.write_f32_pair(inst.rotation[0], inst.rotation[1]);
                        h.write_f32_pair(inst.rotation[2], inst.rotation[3]);
                        if is_cutout {
                            h.write_f32_pair(inst.material_params[2], inst.shadow_flags[2]);
                            h.write_f32_pair(inst.uv_transform[0], inst.uv_transform[1]);
                            h.write_f32_pair(inst.uv_transform[2], inst.uv_transform[3]);
                        }
                        casters.add(h);
                    }
                }
            }

            // 2. Skinned mesh shadow draws.
            #[cfg(feature = "skinned")]
            {
                for range in &self.skinned_shadow_draws[slot] {
                    if let Some(items) = skinned_items.get(range.clone()) {
                        for item in items {
                            let mut h = DeterministicHasher::default();
                            h.mix_u64(2);
                            h.mix_u64(item.mesh_id);
                            h.mix_u64(item.revision);
                            h.mix_u64(item.tri_count);
                            match &item.uniforms {
                                SkinnedPaletteUniforms::LinearBlend(u) => {
                                    h.write(bytemuck::bytes_of(&u.joints));
                                }
                                SkinnedPaletteUniforms::DualQuaternion(u) => {
                                    h.mix_u64(0xd951_d951_u64);
                                    h.write(bytemuck::bytes_of(&u.joints));
                                }
                            }
                            casters.add(h);
                        }
                    }
                }
            }

            // 3. VAT mesh shadow draws.
            #[cfg(feature = "vat")]
            {
                h.mix_u64(self.vat_state.shadow_draws[slot].len() as u64);
                for d in &self.vat_state.shadow_draws[slot] {
                    // What the slot holds: slots are filled anew for every view.
                    if let Some((source, _)) = self.vat_state.sources.get(d.source_slot) {
                        source.hash(&mut h);
                    }
                    h.mix_u64(u64::from(d.carrier.sub_cols));
                    h.mix_u64(u64::from(d.carrier.sub_rows));
                    h.write_bool(d.double_sided);
                    h.write_bool(d.eval_mode.is_bilinear());
                    h.mix_u64(u64::from(d.range.start));
                    h.mix_u64(u64::from(d.range.end));
                    let start = (d.range.start as usize).min(self.vat_state.instances.len());
                    let end = (d.range.end as usize).min(self.vat_state.instances.len());
                    for inst in &self.vat_state.instances[start..end] {
                        h.write(bytemuck::bytes_of(inst));
                    }
                }
            }

            h.mix_u64(casters.count);
            h.mix_u64(casters.sum);
            let sig = h.finish();
            self.shadow_cache.pending_signatures[slot] = sig;
            let is_clean =
                layout_matches && self.shadow_cache.committed_signatures[slot] == Some(sig);
            self.shadow_cache.dirty_slots[slot] = !is_clean;
            if is_clean {
                self.shadow_cache.cached_count += 1;
            } else {
                self.shadow_cache.dirty_count += 1;
            }
        }
    }
}
