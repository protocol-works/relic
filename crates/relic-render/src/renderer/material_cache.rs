//! Material texture resolution: the [`MatTexKey`] of a mesh's maps and lightmap, and the
//! `@group(1)` bind group cached under it.

use std::collections::HashMap;

use relic_core::{Lightmap, Scene, StandardMaterial};

use super::{Cached, GeoKey, Renderer};
use crate::mesh::InstanceData;
use crate::texture::{GpuTexture2D, LightmapBinding, LightmapParams};

/// Resolved GPU textures of one `@group(1)` material bind group.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(super) struct MatTexKey {
    /// `content_id`s of the albedo, normal, roughness, emissive, and AO slots.
    maps: [Option<u64>; 5],
    /// `content_id` of the lightmap and the [`LightmapCache`] slot of its intensity.
    lightmap: Option<(u64, u32)>,
}

/// Intensity uniforms of the lightmapped bind groups.
///
/// A bind group is keyed by its textures and a slot, not by its intensity, so a lightmap whose
/// intensity changes keeps its bind group and has its uniform rewritten in place. Meshes that
/// share every texture but differ in intensity take successive slots, in the order a view
/// meets them.
#[derive(Debug, Default)]
pub(super) struct LightmapCache {
    /// Intensity bits met in the view being prepared, per material maps and lightmap texture.
    seen: HashMap<([Option<u64>; 5], u64), Vec<u32>>,
    /// The uniform of each lightmapped bind group and the intensity bits it holds.
    params: HashMap<MatTexKey, (LightmapParams, u32)>,
}

impl LightmapCache {
    /// Starts a view: slots are handed out afresh, and textures the last view did not use are
    /// forgotten.
    pub(super) fn begin_view(&mut self) {
        self.seen.retain(|_, bits| {
            let used = !bits.is_empty();
            bits.clear();
            used
        });
    }

    /// Drops the uniforms of bind groups that are no longer in `live`.
    pub(super) fn evict<T>(&mut self, live: &HashMap<MatTexKey, T>) {
        self.params.retain(|key, _| live.contains_key(key));
    }

    /// The slot of `intensity` among the meshes of this view that share `maps` and `texture`.
    fn slot(&mut self, maps: [Option<u64>; 5], texture: u64, intensity: u32) -> u32 {
        let seen = self.seen.entry((maps, texture)).or_default();
        let slot = seen.iter().position(|bits| *bits == intensity);
        slot.unwrap_or_else(|| {
            seen.push(intensity);
            seen.len() - 1
        }) as u32
    }
}

pub(super) const NO_TEXTURES: MatTexKey = MatTexKey {
    maps: [None; 5],
    lightmap: None,
};

impl Renderer {
    /// Uploads the maps of `material` on first use and returns the key of their bind group.
    pub(super) fn resolve_material_textures(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene,
        material: &StandardMaterial,
        frame: u64,
    ) -> MatTexKey {
        self.resolve_mesh_textures(device, queue, scene, material, None, frame)
    }

    /// [`Self::resolve_material_textures`] for a mesh that may also be lit by `lightmap`.
    pub(super) fn resolve_mesh_textures(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene,
        material: &StandardMaterial,
        lightmap: Option<Lightmap>,
        frame: u64,
    ) -> MatTexKey {
        let ids = [
            material.albedo_map,
            material.normal_map,
            material.roughness_map,
            material.emissive_map,
            material.ao_map,
        ];
        let mut tex = NO_TEXTURES;
        for (slot, id) in tex.maps.iter_mut().zip(ids) {
            *slot = self.textures.resolve(device, queue, scene, id, frame);
        }
        if let Some(lightmap) = lightmap.filter(|l| l.intensity > 0.0)
            && let id = Some(lightmap.texture)
            && let Some(map) = self.textures.resolve(device, queue, scene, id, frame)
        {
            let bits = lightmap.intensity.to_bits();
            tex.lightmap = Some((map, self.lightmaps.slot(tex.maps, map, bits)));
            let (params, held) = self
                .lightmaps
                .params
                .entry(tex)
                .or_insert_with(|| (LightmapParams::new(device, lightmap.intensity), bits));
            if *held != bits {
                params.set_intensity(queue, lightmap.intensity);
                *held = bits;
            }
        }
        if tex == NO_TEXTURES {
            return tex;
        }
        let textures = &self.textures;
        let lightmap_params = &self.lightmaps.params;
        let defaults = &self.mesh_shared.resources().defaults;
        let entry = self.material_bgs.entry(tex).or_insert_with(|| {
            let sampler = tex
                .maps
                .iter()
                .find_map(|k| textures.get(*k))
                .map(GpuTexture2D::sampler);
            let maps = tex.maps.map(|k| textures.get(k).map(GpuTexture2D::view));
            let lightmap = tex.lightmap.and_then(|(key, _)| {
                let (params, _) = lightmap_params.get(&tex)?;
                Some(LightmapBinding::new(textures.get(Some(key))?, params))
            });
            Cached::new(
                defaults.create_lightmapped_material_bind_group(device, sampler, maps, lightmap),
                frame,
            )
        });
        entry.last_used = frame;
        tex
    }

    /// Places `instance` in its `lightmap` and gives the batch `key` the lightmap UV stream
    /// that instance reads.
    pub(super) fn lightmapped_instance(
        &mut self,
        device: &wgpu::Device,
        key: GeoKey,
        instance: InstanceData,
        lightmap: Option<Lightmap>,
    ) -> InstanceData {
        let Some(lightmap) = lightmap else {
            return instance;
        };
        if let Some(batch) = self.batches.get_mut(&key) {
            batch.pass.ensure_lightmap_uvs(device, &batch.mesh);
        }
        instance.with_lightmap_transform(lightmap.uv_scale, lightmap.uv_offset)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MAPS: [Option<u64>; 5] = [Some(7), None, None, None, None];

    #[test]
    fn a_changed_intensity_takes_the_same_slot_in_the_next_view() {
        let mut cache = LightmapCache::default();
        cache.begin_view();
        assert_eq!(cache.slot(MAPS, 1, 1.0_f32.to_bits()), 0);
        // Asked again within the view, an intensity keeps its slot.
        assert_eq!(cache.slot(MAPS, 1, 1.0_f32.to_bits()), 0);

        // A fading lightmap brings a new value every frame; it must reuse slot 0, and with it
        // the bind group and uniform of the frame before.
        for frame in 1..100_u32 {
            cache.begin_view();
            let faded = (1.0 + frame as f32 * 0.01).to_bits();
            assert_eq!(cache.slot(MAPS, 1, faded), 0, "frame {frame}");
        }
    }

    #[test]
    fn meshes_that_differ_only_in_intensity_take_successive_slots() {
        let mut cache = LightmapCache::default();
        cache.begin_view();
        assert_eq!(cache.slot(MAPS, 1, 1.0_f32.to_bits()), 0);
        assert_eq!(cache.slot(MAPS, 1, 4.0_f32.to_bits()), 1);
        assert_eq!(cache.slot(MAPS, 1, 1.0_f32.to_bits()), 0);
        // Another lightmap texture, or other material maps, count their own slots.
        assert_eq!(cache.slot(MAPS, 2, 4.0_f32.to_bits()), 0);
        assert_eq!(cache.slot([None; 5], 1, 4.0_f32.to_bits()), 0);
    }

    #[test]
    fn textures_a_view_did_not_use_are_forgotten() {
        let mut cache = LightmapCache::default();
        cache.begin_view();
        cache.slot(MAPS, 1, 1.0_f32.to_bits());
        cache.slot(MAPS, 2, 1.0_f32.to_bits());
        assert_eq!(cache.seen.len(), 2);

        // The next view uses only the first texture; the view after that starts without the
        // second, so the table follows the scene instead of growing with its history.
        cache.begin_view();
        cache.slot(MAPS, 1, 1.0_f32.to_bits());
        cache.begin_view();
        assert_eq!(cache.seen.len(), 1);
        assert!(cache.seen.contains_key(&(MAPS, 1)));
    }
}
