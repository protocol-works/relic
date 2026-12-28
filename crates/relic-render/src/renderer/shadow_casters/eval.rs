//! Deterministic per-slot shadow-cache signature evaluation for [`super`].

use std::hash::{Hash, Hasher};

use relic_core::Frustum;

use crate::renderer::Renderer;
use crate::renderer::geo_key::GeoKey;
use crate::renderer::scratch::ShadowSceneMemo;
#[cfg(feature = "skinned")]
use crate::renderer::scratch::{SkinnedItem, SkinnedPaletteUniforms};
use crate::renderer::shadow_cache::DeterministicHasher;
use crate::shadow::MAX_SHADOW_MAPS;

/// Order-independent commutative signature of the casters in a shadow tile.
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

/// Normalizes `-0.0` to `+0.0` purely in integer registers without FP-to-GPR crossings.
#[inline]
fn norm_f32_bits(v: f32) -> u64 {
    let b = v.to_bits();
    if (b & 0x7fff_ffff) == 0 {
        0
    } else {
        u64::from(b)
    }
}

#[inline]
fn pack_f32_pair_bits(a: f32, b: f32) -> u64 {
    norm_f32_bits(a) | (norm_f32_bits(b) << 32)
}

impl Renderer {
    /// Computes deterministic per-slot shadow signatures for the prepared frame and marks each
    /// active tile clean or dirty against the atlas's committed state, skipping slots already
    /// proven clean in `pre_clean_mask`.
    pub(super) fn evaluate_shadow_cache_with_preclean(
        &mut self,
        shadow_frustums: &[Frustum; MAX_SHADOW_MAPS],
        pre_clean_mask: u16,
        shadow_memo: &ShadowSceneMemo,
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
            if (pre_clean_mask & (1_u16 << slot)) != 0 {
                self.shadow_cache.pending_signatures[slot] = shadow_memo.slot_signatures[slot];
                self.shadow_cache.dirty_slots[slot] = false;
                self.shadow_cache.cached_count += 1;
                continue;
            }
            let mut h = DeterministicHasher::default();
            h.mix_u64(u64::from(atlas_size));
            h.mix_u64(count as u64);
            h.mix_u64(slot as u64);
            h.write_mat4(self.shadow_cache.slot_view_projs[slot]);

            let mut casters = CasterSet::default();

            // 1. Static / LOD / morphed / retained-instanced mesh shadow draws.
            for draw in &self.shadow_draws[slot] {
                let Some(batch) = self.batches.get_id(draw.batch_id) else {
                    continue;
                };
                let draw_key = batch.key;
                let mut base_h = DeterministicHasher::default();
                base_h.mix_u64(1);
                draw_key.hash(&mut base_h);
                match draw.cutout {
                    None => base_h.mix_u64(0),
                    Some((tex_id, double_sided)) => {
                        base_h.mix_u64(1 + u64::from(double_sided));
                        self.material_bgs
                            .albedo_content_id(tex_id)
                            .hash(&mut base_h);
                    }
                }

                if let GeoKey::Morphed(scene_id, node) = draw_key {
                    let morph_gen = self
                        .morphed_meshes
                        .get(&(scene_id, node))
                        .map_or(0, |c| c.value.generation);
                    base_h.mix_u64(morph_gen);
                }

                base_h.mix_u64(u64::from(batch.pass.index_count()));
                if batch.pass.is_retained() {
                    base_h.mix_u64(u64::from(draw.range.start));
                    base_h.mix_u64(u64::from(draw.range.end));
                    self.instanced.hash_retained_shadow(draw_key, &mut base_h);
                    casters.add(base_h);
                } else {
                    let start = (draw.range.start as usize).min(batch.instances.len());
                    let end = (draw.range.end as usize).min(batch.instances.len());
                    let slice = &batch.instances[start..end];
                    if draw.cutout.is_some() {
                        for inst in slice {
                            let mut ih = base_h;
                            ih.mix_u64(pack_f32_pair_bits(
                                inst.pos_emissive[0],
                                inst.pos_emissive[1],
                            ));
                            ih.mix_u64(pack_f32_pair_bits(inst.pos_emissive[2], inst.scale_fog[0]));
                            ih.mix_u64(pack_f32_pair_bits(inst.scale_fog[1], inst.scale_fog[2]));
                            ih.mix_u64(pack_f32_pair_bits(inst.rotation[0], inst.rotation[1]));
                            ih.mix_u64(pack_f32_pair_bits(inst.rotation[2], inst.rotation[3]));
                            ih.mix_u64(pack_f32_pair_bits(
                                inst.material_params[2],
                                inst.shadow_flags[2],
                            ));
                            ih.mix_u64(pack_f32_pair_bits(
                                inst.uv_transform[0],
                                inst.uv_transform[1],
                            ));
                            ih.mix_u64(pack_f32_pair_bits(
                                inst.uv_transform[2],
                                inst.uv_transform[3],
                            ));
                            casters.add(ih);
                        }
                    } else {
                        for inst in slice {
                            let mut ih = base_h;
                            ih.mix_u64(pack_f32_pair_bits(
                                inst.pos_emissive[0],
                                inst.pos_emissive[1],
                            ));
                            ih.mix_u64(pack_f32_pair_bits(inst.pos_emissive[2], inst.scale_fog[0]));
                            ih.mix_u64(pack_f32_pair_bits(inst.scale_fog[1], inst.scale_fog[2]));
                            ih.mix_u64(pack_f32_pair_bits(inst.rotation[0], inst.rotation[1]));
                            ih.mix_u64(pack_f32_pair_bits(inst.rotation[2], inst.rotation[3]));
                            casters.add(ih);
                        }
                    }
                }
            }

            // 2. Skinned mesh shadow draws.
            #[cfg(feature = "skinned")]
            {
                for range in &self.skinned_shadow_draws[slot] {
                    if let Some(items) = skinned_items.get(range.clone()) {
                        for item in items {
                            let mut sh = DeterministicHasher::default();
                            sh.mix_u64(2);
                            sh.mix_u64(item.mesh_id);
                            sh.mix_u64(item.revision);
                            sh.mix_u64(item.tri_count);
                            match &item.uniforms {
                                SkinnedPaletteUniforms::LinearBlend(u) => {
                                    sh.write(bytemuck::bytes_of(&u.joints));
                                }
                                SkinnedPaletteUniforms::DualQuaternion(u) => {
                                    sh.mix_u64(0xd951_d951_u64);
                                    sh.write(bytemuck::bytes_of(&u.joints));
                                }
                            }
                            casters.add(sh);
                        }
                    }
                }
            }

            // 3. VAT mesh shadow draws.
            #[cfg(feature = "vat")]
            {
                h.mix_u64(self.vat_state.shadow_draws[slot].len() as u64);
                for d in &self.vat_state.shadow_draws[slot] {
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
            #[cfg(feature = "meshlets")]
            if let Some(mp) = &self.meshlet_pass {
                h.write_bool(mp.has_draws());
            }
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
