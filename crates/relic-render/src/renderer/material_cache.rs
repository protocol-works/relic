//! Material texture resolution: the [`MatTexKey`] of a mesh's maps and lightmap, and the
//! `@group(1)` bind group interned under a 4-byte [`MatTexId`] handle for `O(1)` draw-time lookup.

#[cfg(feature = "skinned")]
use glam::Mat4;
#[cfg(feature = "skinned")]
use relic_core::SkinnedMeshEntry;
use relic_core::{Lightmap, LightmapFilter, Scene, StandardMaterial, TextureFilter};

use super::batch_arena::BatchId;
use super::texture_cache::STAND_IN;
use super::{FastHashMap, FastHashSet, Renderer};
use crate::mesh::InstanceData;
#[cfg(feature = "skinned")]
use relic_core::{DualQuat, MAX_SKIN_JOINTS, SkinningMode};

#[cfg(feature = "skinned")]
use super::scratch::SkinnedPaletteUniforms;
#[cfg(feature = "skinned")]
use crate::skinned::{SkinnedDqsDrawUniforms, SkinnedDrawUniforms};
use crate::texture::{
    GpuTexture2D, LightmapBinding, LightmapParams, SurfaceDetailBinding, SurfaceDetailParams,
    SurfaceDetailUniform, create_surface_detail_bind_group,
};

/// Compact 32-bit handle for an interned `@group(1)` material bind group (and optional `@group(2)`
/// [`DetailKey`]) in [`MaterialBindCache`].
///
/// `MatTexId::NONE` (`0`, also exported as [`NO_TEXTURES`]) stands for the untextured default
/// material bind group (`MatTexKey::default()`) with zero slot table lookups.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) struct MatTexId(u32);

impl MatTexId {
    pub(super) const NONE: Self = Self(0);

    #[inline]
    pub(super) const fn raw(self) -> u32 {
        self.0
    }

    #[cfg(feature = "meshlets")]
    #[inline]
    pub(super) const fn from_raw(raw: u32) -> Self {
        Self(raw)
    }

    #[inline]
    const fn slot_index(self) -> Option<usize> {
        if self.0 == 0 {
            None
        } else {
            Some((self.0 - 1) as usize)
        }
    }
}

#[derive(Debug)]
struct MaterialBindSlot {
    key: MatTexKey,
    bind_group: wgpu::BindGroup,
    detail: Option<DetailKey>,
    last_used: u64,
}

/// Dense `O(1)` slot-indexed material `@group(1)` bind-group table replacing 152-byte
/// `MatTexKey` copies and per-draw hash lookups across [`Renderer`].
#[derive(Debug, Default)]
pub(crate) struct MaterialBindCache {
    slots: Vec<Option<MaterialBindSlot>>,
    free_slots: Vec<u32>,
    by_key: FastHashMap<MatTexKey, MatTexId>,
    eviction_generation: u64,
}

impl MaterialBindCache {
    /// Changes whenever slots were freed. A [`MatTexId`] held from before may stand for another
    /// material since.
    #[inline]
    pub(super) const fn eviction_generation(&self) -> u64 {
        self.eviction_generation
    }

    #[inline]
    pub(super) fn len(&self) -> usize {
        self.by_key.len()
    }

    #[inline]
    pub(crate) fn get(&self, id: MatTexId) -> Option<&wgpu::BindGroup> {
        let idx = id.slot_index()?;
        Some(&self.slots.get(idx)?.as_ref()?.bind_group)
    }

    #[inline]
    pub(super) fn detail_key(&self, id: MatTexId) -> Option<DetailKey> {
        let idx = id.slot_index()?;
        self.slots.get(idx)?.as_ref()?.detail
    }

    /// Content identifier of the albedo map bound at `@group(1) @binding(1)`, hashed by the
    /// shadow-atlas cache for alpha-cutout shadow casters.
    #[inline]
    pub(super) fn albedo_content_id(&self, id: MatTexId) -> Option<u64> {
        let idx = id.slot_index()?;
        self.slots.get(idx)?.as_ref()?.key.maps[0]
    }

    #[inline]
    pub(super) fn mat_key(&self, id: MatTexId) -> Option<&MatTexKey> {
        let idx = id.slot_index()?;
        Some(&self.slots.get(idx)?.as_ref()?.key)
    }

    /// Returns `Some((albedo_content_id, emissive_uses_albedo))` when `id` binds an uploaded
    /// albedo map (excluding the missing-texture stand-in), zero normal/roughness/AO maps, either
    /// no emissive map or `emissive_map == albedo_map`, no lightmap, and no `@group(2)` surface
    /// detail — qualifying for bindless texture-array routing.
    #[inline]
    pub(super) fn bindless_albedo_only(&self, id: MatTexId) -> Option<(u64, bool)> {
        let key = self.mat_key(id)?;
        let albedo = key.maps[0].filter(|&k| k != STAND_IN)?;
        if key.maps[1].is_some()
            || key.maps[2].is_some()
            || key.maps[4].is_some()
            || key.lightmap.is_some()
            || key.lightmap_off
            || key.detail.is_some()
        {
            return None;
        }
        let emissive_uses_albedo = match key.maps[3] {
            None => false,
            Some(em) if em == albedo => true,
            Some(_) => return None,
        };
        Some((albedo, emissive_uses_albedo))
    }

    #[cfg(any(feature = "skinned", feature = "vat"))]
    #[inline]
    pub(super) fn is_lightmapped(&self, id: MatTexId) -> bool {
        let Some(idx) = id.slot_index() else {
            return false;
        };
        self.slots
            .get(idx)
            .and_then(Option::as_ref)
            .is_some_and(|s| s.key.is_lightmapped())
    }

    #[inline]
    pub(super) fn contains_key(&self, key: &MatTexKey) -> bool {
        self.by_key.contains_key(key)
    }

    pub(super) fn keys(&self) -> impl Iterator<Item = &MatTexKey> {
        self.by_key.keys()
    }

    pub(super) fn touch(&mut self, key: &MatTexKey, frame: u64) -> Option<MatTexId> {
        let id = *self.by_key.get(key)?;
        if let Some(idx) = id.slot_index()
            && let Some(Some(slot)) = self.slots.get_mut(idx)
        {
            slot.last_used = frame;
        }
        Some(id)
    }

    /// Stamps `last_used = frame` on a cached non-lightmapped, non-detail [`MatTexId`] slot and
    /// all of its referenced 2D textures in `textures`. Returns `false` if the bind group or any
    /// underlying texture upload was evicted and must be re-resolved, and always if the
    /// checkerboard stands in for one of its textures: materials with different missing textures
    /// share that slot, so each has to ask for its own.
    #[inline]
    pub(super) fn touch_id_and_textures(
        &mut self,
        id: MatTexId,
        textures: &mut super::texture_cache::TextureCache,
        frame: u64,
    ) -> bool {
        let Some(idx) = id.slot_index() else {
            return true;
        };
        let Some(Some(slot)) = self.slots.get_mut(idx) else {
            return false;
        };
        if slot.key.has_stand_in() {
            return false;
        }
        if slot.last_used == frame {
            return true;
        }
        for &map_key in &slot.key.maps {
            if let Some(content_id) = map_key
                && !textures.stamp(content_id, frame)
            {
                return false;
            }
        }
        slot.last_used = frame;
        true
    }

    pub(super) fn insert(
        &mut self,
        key: MatTexKey,
        bind_group: wgpu::BindGroup,
        frame: u64,
    ) -> MatTexId {
        let slot_val = MaterialBindSlot {
            key,
            bind_group,
            detail: key.detail,
            last_used: frame,
        };
        let id = if let Some(raw_idx) = self.free_slots.pop() {
            self.slots[raw_idx as usize] = Some(slot_val);
            MatTexId(raw_idx + 1)
        } else {
            let raw_idx = self.slots.len() as u32;
            self.slots.push(Some(slot_val));
            MatTexId(raw_idx + 1)
        };
        self.by_key.insert(key, id);
        id
    }

    pub(super) fn clear(&mut self) {
        self.slots.clear();
        self.free_slots.clear();
        self.by_key.clear();
        self.eviction_generation = self.eviction_generation.wrapping_add(1);
    }

    pub(super) fn retain(&mut self, mut keep: impl FnMut(u64) -> bool) {
        let slots = &mut self.slots;
        let free_slots = &mut self.free_slots;
        let before = self.by_key.len();
        self.by_key.retain(|_, &mut id| {
            let Some(idx) = id.slot_index() else {
                return false;
            };
            let retain_entry = slots
                .get(idx)
                .and_then(Option::as_ref)
                .is_some_and(|s| keep(s.last_used));
            if !retain_entry {
                if let Some(slot) = slots.get_mut(idx) {
                    *slot = None;
                }
                free_slots.push(idx as u32);
            }
            retain_entry
        });
        if self.by_key.len() != before {
            self.eviction_generation = self.eviction_generation.wrapping_add(1);
        }
    }
}

/// Resolved GPU textures of one `@group(1)` material bind group.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(super) struct MatTexKey {
    /// `content_id`s of the albedo, normal, roughness, emissive, and AO slots.
    maps: [Option<u64>; 5],
    /// `content_id` of the lightmap and the [`LightmapCache`] slot of its uniform.
    lightmap: Option<(u64, u32)>,
    /// `content_id` of the lightmap's direction texture, when it has one and is bound.
    lightmap_direction: Option<u64>,
    /// The mesh has a lightmap that contributes nothing: its intensity is zero or its texture
    /// is gone. The bind group samples no lightmap texture, but tells the shader that the mesh
    /// is lightmapped, so it does not read the irradiance volume instead.
    lightmap_off: bool,
    /// The material's `@group(2)` surface detail, when it has any (see
    /// [`StandardMaterial::has_surface_detail`]). The `@group(1)` bind group does not read it,
    /// but it keeps the draws of different detail apart.
    detail: Option<DetailKey>,
}

/// The `@group(2)` surface detail of a draw: its packed detail texture and its slot in
/// [`SurfaceDetailCache`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(super) struct DetailKey {
    /// `content_id` of the detail texture, when one is bound.
    texture: Option<u64>,
    /// Which of the view's distinct parameter sets over this texture it holds.
    slot: u32,
}

/// The surface-detail bind group of a [`DetailKey`] and what its uniform holds.
#[derive(Debug)]
struct DetailGroup {
    params: SurfaceDetailParams,
    held: [u32; 44],
    bind_group: wgpu::BindGroup,
}

/// Small-vector + hash-map slot table: scans inline for small counts (<= 8) with zero extra
/// allocation and promotes to `O(1)` hashing when a texture has many distinct parameter sets.
#[derive(Debug)]
struct SlotTable<T> {
    inline: Vec<T>,
    overflow: Option<FastHashMap<T, u32>>,
}

impl<T> Default for SlotTable<T> {
    fn default() -> Self {
        Self {
            inline: Vec::new(),
            overflow: None,
        }
    }
}

impl<T: Copy + Eq + std::hash::Hash> SlotTable<T> {
    const INLINE_LIMIT: usize = 8;

    #[inline]
    fn is_empty(&self) -> bool {
        self.inline.is_empty() && self.overflow.as_ref().is_none_or(FastHashMap::is_empty)
    }

    fn clear(&mut self) {
        self.inline.clear();
        if let Some(map) = &mut self.overflow {
            map.clear();
        }
    }

    #[inline]
    fn slot_for(&mut self, value: T) -> u32 {
        if let Some(map) = &mut self.overflow {
            let next = map.len() as u32;
            return *map.entry(value).or_insert(next);
        }
        if let Some(pos) = self.inline.iter().position(|held| *held == value) {
            return pos as u32;
        }
        if self.inline.len() < Self::INLINE_LIMIT {
            let slot = self.inline.len() as u32;
            self.inline.push(value);
            return slot;
        }
        let mut map =
            FastHashMap::with_capacity_and_hasher(self.inline.len() * 2, Default::default());
        for (idx, item) in self.inline.drain(..).enumerate() {
            map.insert(item, idx as u32);
        }
        let slot = map.len() as u32;
        map.insert(value, slot);
        self.overflow = Some(map);
        slot
    }
}

/// Surface-detail bind groups.
///
/// Like [`LightmapCache`], a bind group is keyed by its texture and a slot, not by its
/// parameters, so a material whose detail or parallax parameters change (a scrolling offset,
/// a fade that follows the camera) keeps its bind group and has its uniform rewritten in place.
/// Materials that share a detail texture but differ in parameters take successive slots, in the
/// order a view meets them.
#[derive(Debug, Default)]
pub(super) struct SurfaceDetailCache {
    /// Uniforms met in the view being prepared, per detail texture.
    seen: FastHashMap<Option<u64>, SlotTable<[u32; 44]>>,
    groups: FastHashMap<DetailKey, DetailGroup>,
    generation: u64,
}

impl SurfaceDetailCache {
    /// Starts a view: slots are handed out afresh, and textures the last view did not use are
    /// forgotten.
    pub(super) fn begin_view(&mut self) {
        self.seen.retain(|_, table| {
            let used = !table.is_empty();
            table.clear();
            used
        });
    }

    /// The slot of `bits` among the draws of this view that share the detail `texture`.
    fn slot_bits(&mut self, texture: Option<u64>, bits: [u32; 44]) -> u32 {
        self.seen.entry(texture).or_default().slot_for(bits)
    }

    /// The slot of `uniform` among the draws of this view that share the detail `texture`.
    #[cfg(test)]
    fn slot(&mut self, texture: Option<u64>, uniform: &SurfaceDetailUniform) -> u32 {
        self.slot_bits(texture, uniform.bits())
    }

    /// The surface-detail bind group of `detail`, if present.
    #[inline]
    pub(super) fn bind_group_of(&self, detail: Option<DetailKey>) -> Option<&wgpu::BindGroup> {
        Some(&self.groups.get(&detail?)?.bind_group)
    }

    /// Drops the bind groups that no bind group in `live` uses any more.
    pub(super) fn evict(&mut self, live: &MaterialBindCache) {
        if self.groups.is_empty() {
            return;
        }
        let before = self.groups.len();
        let used: FastHashSet<DetailKey> = live.keys().filter_map(|key| key.detail).collect();
        self.groups.retain(|key, _| used.contains(key));
        if self.groups.len() != before {
            self.generation = self.generation.wrapping_add(1);
        }
    }

    /// Monotonic generation incremented whenever a detail bind group is created or evicted.
    #[inline]
    pub(super) fn generation(&self) -> u64 {
        self.generation
    }
}

/// What a lightmap uniform holds: the bits of its intensity and its filter.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct LightmapUniform {
    intensity: u32,
    filter: LightmapFilter,
}

/// Uniforms of the lightmapped bind groups.
///
/// A bind group is keyed by its textures and a slot, not by its intensity or filter, so a
/// lightmap whose intensity or filter changes keeps its bind group and has its uniform
/// rewritten in place. Meshes that share every texture but differ in either take successive
/// slots, in the order a view meets them.
#[derive(Debug, Default)]
pub(super) struct LightmapCache {
    /// Uniforms met in the view being prepared, per material maps and lightmap texture.
    seen: FastHashMap<([Option<u64>; 5], u64), SlotTable<LightmapUniform>>,
    /// The uniform of each lightmapped bind group and what it holds.
    params: FastHashMap<MatTexKey, (LightmapParams, LightmapUniform)>,
    /// The uniform shared by every bind group whose lightmap is switched off by its intensity.
    off: Option<LightmapParams>,
}

impl LightmapCache {
    /// Starts a view: slots are handed out afresh, and textures the last view did not use are
    /// forgotten.
    pub(super) fn begin_view(&mut self) {
        self.seen.retain(|_, table| {
            let used = !table.is_empty();
            table.clear();
            used
        });
    }

    /// Drops the uniforms of bind groups that are no longer in `live`.
    pub(super) fn evict(&mut self, live: &MaterialBindCache) {
        if self.params.is_empty() {
            return;
        }
        self.params.retain(|key, _| live.contains_key(key));
    }

    /// The slot of `uniform` among the meshes of this view that share `maps` and `texture`.
    fn slot(&mut self, maps: [Option<u64>; 5], texture: u64, uniform: LightmapUniform) -> u32 {
        self.seen
            .entry((maps, texture))
            .or_default()
            .slot_for(uniform)
    }
}

impl MatTexKey {
    /// Whether the checkerboard is bound for a missing texture among the material's maps.
    #[inline]
    fn has_stand_in(&self) -> bool {
        self.maps.contains(&Some(STAND_IN))
    }

    /// Whether any texture slot in this `@group(1)` key references one of `changed_keys`.
    #[inline]
    fn references_any(&self, changed_keys: &[u64]) -> bool {
        self.maps.iter().flatten().any(|k| changed_keys.contains(k))
            || self
                .lightmap
                .is_some_and(|(k, _)| changed_keys.contains(&k))
            || self
                .lightmap_direction
                .is_some_and(|k| changed_keys.contains(&k))
    }

    /// Whether the bind group samples a lightmap texture, and so needs lightmap UVs.
    #[cfg(any(feature = "skinned", feature = "vat"))]
    pub(super) fn is_lightmapped(&self) -> bool {
        self.lightmap.is_some()
    }
}

const NO_TEXTURES_KEY: MatTexKey = MatTexKey {
    maps: [None; 5],
    lightmap: None,
    lightmap_direction: None,
    lightmap_off: false,
    detail: None,
};

pub(super) const NO_TEXTURES: MatTexId = MatTexId::NONE;

impl Renderer {
    #[inline]
    pub(super) fn detail_bind_group(&self, id: MatTexId) -> Option<&wgpu::BindGroup> {
        self.surface_details
            .bind_group_of(self.material_bgs.detail_key(id))
    }

    /// Uploads the maps of `material` on first use and returns the interned id of their bind group.
    pub(super) fn resolve_material_textures(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene,
        material: &StandardMaterial,
        frame: u64,
    ) -> MatTexId {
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
    ) -> MatTexId {
        if material.albedo_map.is_none()
            && material.normal_map.is_none()
            && material.roughness_map.is_none()
            && material.emissive_map.is_none()
            && material.ao_map.is_none()
            && lightmap.is_none()
            && !material.has_surface_detail()
        {
            return NO_TEXTURES;
        }
        let ids = [
            material.albedo_map,
            material.normal_map,
            material.roughness_map,
            material.emissive_map,
            material.ao_map,
        ];
        let mut tex = NO_TEXTURES_KEY;
        for (i, (slot, id)) in tex.maps.iter_mut().zip(ids).enumerate() {
            *slot = if i == 1 {
                self.textures
                    .resolve_normal(device, queue, scene, id, frame)
            } else {
                self.textures.resolve(device, queue, scene, id, frame)
            };
        }
        // Surface detail is part of the key, so it is settled before the lightmap uniform is
        // stored under that key.
        if material.has_surface_detail() {
            tex.detail = Some(self.resolve_surface_detail(
                device,
                queue,
                scene,
                material,
                tex.maps[1].is_some(),
                frame,
            ));
        }
        if let Some(lightmap) = lightmap {
            self.resolve_lightmap(device, queue, scene, lightmap, frame, &mut tex);
        }
        if tex == NO_TEXTURES_KEY {
            return NO_TEXTURES;
        }
        if let Some(existing) = self.material_bgs.touch(&tex, frame) {
            return existing;
        }
        let bg = self.build_material_bind_group(device, &tex);
        self.material_bg_generation = self.material_bg_generation.wrapping_add(1);
        self.material_bgs.insert(tex, bg, frame)
    }

    fn resolve_surface_detail(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene,
        material: &StandardMaterial,
        has_normal_map: bool,
        frame: u64,
    ) -> DetailKey {
        let detail = material.detail_map.filter(|d| d.is_active());
        // The packed texels are data: read the stored bytes even from an sRGB-flagged
        // texture, so `DETAIL_NEUTRAL` stays neutral however the texture was built.
        let texture = detail.and_then(|d| {
            self.textures
                .resolve_linear(device, queue, scene, Some(d.texture), frame)
        });
        // Parallax reads the height from the normal map's alpha.
        let parallax = material.parallax.filter(|_| has_normal_map);
        let uniform = SurfaceDetailUniform::new(detail, texture.is_some(), parallax)
            .with_hex_tiling(material.hex_tiling)
            .with_weathering(material.weathering)
            .with_material_layer(material.layer);
        let bits = uniform.bits();
        let key = DetailKey {
            texture,
            slot: self.surface_details.slot_bits(texture, bits),
        };
        let resources = self.mesh_shared.resources();
        let detail_texture = self.textures.get(texture);
        let mut created_detail_bg = false;
        let group = self.surface_details.groups.entry(key).or_insert_with(|| {
            created_detail_bg = true;
            let params = SurfaceDetailParams::new(device, &uniform);
            let binding = SurfaceDetailBinding {
                detail: detail_texture,
                placeholder: &resources.defaults.white_linear,
                params: &params,
            };
            let bind_group =
                create_surface_detail_bind_group(device, &resources.detail_bgl, binding);
            DetailGroup {
                params,
                held: bits,
                bind_group,
            }
        });
        if group.held != bits {
            group.params.set(queue, &uniform);
            group.held = bits;
        }
        if created_detail_bg {
            self.surface_details.generation = self.surface_details.generation.wrapping_add(1);
        }
        key
    }

    fn resolve_lightmap(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene,
        lightmap: Lightmap,
        frame: u64,
        tex: &mut MatTexKey,
    ) {
        if lightmap.intensity > 0.0
            && let Some(map) =
                self.textures
                    .resolve(device, queue, scene, Some(lightmap.texture), frame)
        {
            // The bicubic read blends bilinear reads, which a nearest-filtered texture lacks.
            let nearest = scene
                .texture(lightmap.texture)
                .is_some_and(|texture| texture.filter() == TextureFilter::Nearest);
            let uniform = LightmapUniform {
                intensity: lightmap.intensity.to_bits(),
                filter: if nearest {
                    LightmapFilter::Texture
                } else {
                    lightmap.filter
                },
            };
            tex.lightmap = Some((map, self.lightmaps.slot(tex.maps, map, uniform)));
            tex.lightmap_direction = lightmap
                .direction
                .and_then(|id| self.textures.resolve(device, queue, scene, Some(id), frame));
            // Whether a direction is bound is part of the key, so it never changes for a uniform.
            let directional = tex.lightmap_direction.is_some();
            let same_emissive_albedo = tex.maps[0].is_some() && tex.maps[3] == tex.maps[0];
            let skip_mask = (u32::from(tex.maps[0].is_none()))
                | (u32::from(tex.maps[1].is_none()) << 1)
                | (u32::from(tex.maps[2].is_none()) << 2)
                | (u32::from(tex.maps[3].is_none()) << 3)
                | (u32::from(tex.maps[4].is_none()) << 4)
                | (u32::from(same_emissive_albedo) << 5);
            let (params, held) = self.lightmaps.params.entry(*tex).or_insert_with(|| {
                let params = LightmapParams::new(device, lightmap.intensity);
                params.set_filter_and_skip_mask(queue, uniform.filter, skip_mask);
                params.set_directional(queue, directional);
                (params, uniform)
            });
            if held.intensity != uniform.intensity {
                params.set_intensity(queue, lightmap.intensity);
            }
            if held.filter != uniform.filter {
                params.set_filter_and_skip_mask(queue, uniform.filter, skip_mask);
            }
            *held = uniform;
        }
        if tex.lightmap.is_none() {
            tex.lightmap_off = true;
            self.lightmaps
                .off
                .get_or_insert_with(|| LightmapParams::new(device, 0.0));
        }
    }

    fn build_material_bind_group(&self, device: &wgpu::Device, tex: &MatTexKey) -> wgpu::BindGroup {
        let textures = &self.textures;
        let lightmap_params = &self.lightmaps.params;
        let lightmap_off = self.lightmaps.off.as_ref().filter(|_| tex.lightmap_off);
        let defaults = &self.mesh_shared.resources().defaults;
        let sampler = tex
            .maps
            .iter()
            .find_map(|k| textures.get(*k))
            .map(GpuTexture2D::sampler);
        let maps = tex.maps.map(|k| textures.get(k).map(GpuTexture2D::view));
        let lightmap = tex.lightmap.and_then(|(key, _)| {
            let (params, _) = lightmap_params.get(tex)?;
            let binding = LightmapBinding::new(textures.get(Some(key))?, params);
            let direction = textures.get(tex.lightmap_direction);
            Some(direction.map_or(binding, |d| binding.with_direction(d)))
        });
        let off = lightmap_off.map(|p| LightmapBinding::new(&defaults.white_linear, p));
        defaults.create_lightmapped_material_bind_group(device, sampler, maps, lightmap.or(off))
    }

    /// Effective output viewport height in pixels (using the reconstructed output height when TAA
    /// upscaling is active).
    #[inline]
    pub(super) fn effective_viewport_height_px(&self) -> f32 {
        self.lit_frame
            .upscaled_output
            .map_or(self.viewport[1], |[_, h]| h)
            .max(1.0)
    }

    /// Records screen-space texel demand (`footprint_px`) for every 2D texture bound by `id`
    /// (`albedo`, `normal`, `roughness`, `emissive`, `ao`, `lightmap`, `lightmap_direction`, and
    /// `detail`). Zero-cost when mip streaming is disabled or `id` is untextured.
    #[inline]
    pub(super) fn record_mat_tex_demand(&mut self, id: MatTexId, footprint_px: f32, frame: u64) {
        if !self.textures.streaming().enabled || id == NO_TEXTURES {
            return;
        }
        let Some(&key) = self.material_bgs.mat_key(id) else {
            return;
        };
        for tex_key in key.maps.into_iter().flatten() {
            self.textures.record_demand(tex_key, footprint_px, frame);
        }
        if let Some((lm_key, _)) = key.lightmap {
            self.textures.record_demand(lm_key, footprint_px, frame);
        }
        if let Some(dir_key) = key.lightmap_direction {
            self.textures.record_demand(dir_key, footprint_px, frame);
        }
        if let Some(detail_tex) = key.detail.and_then(|d| d.texture) {
            self.textures.record_demand(detail_tex, footprint_px, frame);
        }
    }

    /// Rebuilds `@group(1)`, `@group(2)`, sprite, and point bind groups in place for every cached
    /// texture in `changed_keys` whose GPU view/sampler was replaced by mip promotion or demotion,
    /// preserving all existing [`MatTexId`] handles while bumping bind-group generations.
    pub(super) fn refresh_streamed_texture_bindings(
        &mut self,
        device: &wgpu::Device,
        changed_keys: &[u64],
    ) {
        if changed_keys.is_empty() {
            return;
        }
        let resources = self.mesh_shared.resources();
        let mut refreshed_detail = false;
        for (&detail_key, group) in &mut self.surface_details.groups {
            if detail_key
                .texture
                .is_some_and(|k| changed_keys.contains(&k))
            {
                let binding = SurfaceDetailBinding {
                    detail: self.textures.get(detail_key.texture),
                    placeholder: &resources.defaults.white_linear,
                    params: &group.params,
                };
                group.bind_group =
                    create_surface_detail_bind_group(device, &resources.detail_bgl, binding);
                refreshed_detail = true;
            }
        }
        if refreshed_detail {
            self.surface_details.generation = self.surface_details.generation.wrapping_add(1);
        }

        let keys_to_rebuild: Vec<(usize, MatTexKey)> = self
            .material_bgs
            .slots
            .iter()
            .enumerate()
            .filter_map(|(idx, slot_opt)| {
                let slot = slot_opt.as_ref()?;
                slot.key
                    .references_any(changed_keys)
                    .then_some((idx, slot.key))
            })
            .collect();
        if !keys_to_rebuild.is_empty() {
            for (idx, key) in keys_to_rebuild {
                let new_bg = self.build_material_bind_group(device, &key);
                if let Some(Some(slot)) = self.material_bgs.slots.get_mut(idx) {
                    slot.bind_group = new_bg;
                }
            }
            self.material_bg_generation = self.material_bg_generation.wrapping_add(1);
        }

        for &key in changed_keys {
            if let Some(cached) = self.sprite_bgs.get_mut(&key)
                && let Some(tex) = self.textures.get(Some(key))
                && let Some(sprites) = &self.sprites
            {
                cached.value = sprites.bind_texture(device, tex.view(), tex.sampler());
            }
            if let Some(cached) = self.points_bgs.get_mut(&key)
                && let Some(tex) = self.textures.get(Some(key))
                && let Some(points) = &self.points
            {
                cached.value = points.bind_texture(device, tex.view(), tex.sampler());
            }
        }

        self.lit_frame.invalidate_gobo_keys(changed_keys);
        self.shadow_cache.invalidate();
    }

    /// Places `instance` in its `lightmap` and gives the batch `batch_id` the lightmap UV stream
    /// that instance reads.
    pub(super) fn lightmapped_instance(
        &mut self,
        device: &wgpu::Device,
        batch_id: BatchId,
        instance: InstanceData,
        lightmap: Option<Lightmap>,
    ) -> InstanceData {
        let Some(lightmap) = lightmap else {
            return instance;
        };
        if let Some(batch) = self.batches.get_id_mut(batch_id) {
            batch.pass.ensure_lightmap_uvs(device, &batch.mesh);
        }
        instance.with_lightmap_transform(lightmap.uv_scale, lightmap.uv_offset)
    }

    /// The draw uniforms and material bind group id of the skinned mesh `entry`, uploaded as
    /// `mesh_id`. A lightmapped entry also gets its lightmap UV stream.
    #[cfg(feature = "skinned")]
    pub(super) fn skinned_surface(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene,
        entry: &SkinnedMeshEntry,
        worlds: &[Mat4],
        mesh_id: u64,
        frame: u64,
    ) -> (SkinnedPaletteUniforms, MatTexId) {
        let material = &entry.material;
        let mut uniforms = match entry.skinning_mode {
            SkinningMode::LinearBlend => {
                let joint_matrices = entry.skeleton.compute_joint_matrices(worlds);
                SkinnedPaletteUniforms::LinearBlend(
                    SkinnedDrawUniforms::from_standard_material(&joint_matrices, material)
                        .with_receive_shadow(entry.receive_shadow),
                )
            }
            SkinningMode::DualQuaternion => {
                let mut dq_stack = [DualQuat::IDENTITY; MAX_SKIN_JOINTS];
                let count = entry
                    .skeleton
                    .compute_joint_dual_quats_stack(worlds, &mut dq_stack);
                SkinnedPaletteUniforms::DualQuaternion(
                    SkinnedDqsDrawUniforms::from_standard_material(&dq_stack[..count], material)
                        .with_receive_shadow(entry.receive_shadow),
                )
            }
        };
        let tex = self.resolve_mesh_textures(device, queue, scene, material, entry.lightmap, frame);
        let Some(lightmap) = entry
            .lightmap
            .filter(|_| self.material_bgs.is_lightmapped(tex))
        else {
            return (uniforms, tex);
        };
        if let Some(pass) = &mut self.skinned_pass {
            pass.ensure_lightmap_uvs(device, mesh_id, &entry.base_mesh);
        }
        uniforms = match uniforms {
            SkinnedPaletteUniforms::LinearBlend(u) => SkinnedPaletteUniforms::LinearBlend(
                u.with_lightmap_transform(lightmap.uv_scale, lightmap.uv_offset),
            ),
            SkinnedPaletteUniforms::DualQuaternion(u) => SkinnedPaletteUniforms::DualQuaternion(
                u.with_lightmap_transform(lightmap.uv_scale, lightmap.uv_offset),
            ),
        };
        (uniforms, tex)
    }
}

/// Headless drawing shared by the GPU tests of this module and its siblings.
#[cfg(all(test, any(feature = "skinned", feature = "vat")))]
pub(super) mod test_support {
    use relic_core::glam::Vec3;
    use relic_core::{OrthographicCamera, Scene};

    use super::Renderer;
    use crate::{GpuContext, OffscreenTarget, TargetFormats};

    /// A headless GPU, or `None` (with a note) where there is no adapter.
    pub(in crate::renderer) fn gpu() -> Option<GpuContext> {
        GpuContext::headless()
            .inspect_err(|e| eprintln!("skipping GPU test: {e}"))
            .ok()
    }

    /// Renders `scene` once, looking straight down at the origin.
    pub(in crate::renderer) fn draw(gpu: &GpuContext, renderer: &mut Renderer, scene: &Scene) {
        let target = OffscreenTarget::new(&gpu.device, 64, 64, TargetFormats::default());
        let camera = OrthographicCamera::new(1.0, 1.0, 0.1, 25.0).look_at_with_up(
            Vec3::new(0.0, 6.0, 0.0),
            Vec3::ZERO,
            Vec3::NEG_Z,
        );
        renderer.render(&gpu.device, &gpu.queue, scene, &camera, &target);
    }
}

#[cfg(all(test, feature = "skinned"))]
mod tests {
    use relic_core::{Lightmap, Scene, Skeleton, SkinnedMesh, Texture2D, plane_mesh};

    use super::test_support::{draw, gpu};
    use super::*;

    #[test]
    fn a_skinned_mesh_gets_a_lightmap_uv_stream_only_once_it_is_lightmapped() {
        let Some(gpu) = gpu() else { return };
        let mut renderer = Renderer::new(&gpu.device, crate::TargetFormats::default());
        let mut scene = Scene::new();
        let map = Lightmap::new(scene.add_texture(Texture2D::from_rgba8(1, 1, vec![255; 4])));
        // A second UV set alone must not cost a stream.
        let mesh = plane_mesh(2.0, 2.0).with_lightmap_uvs(vec![[0.5, 0.5]; 4]);
        let node = scene.add_skinned_mesh(
            SkinnedMesh::new(
                mesh,
                vec![[0; 4]; 4],
                vec![[1.0, 0.0, 0.0, 0.0]; 4],
                Skeleton::new(Vec::new(), Vec::new()),
                StandardMaterial::default(),
            )
            .with_frustum_culled(false),
        );
        let streams = |renderer: &Renderer| {
            let pass = renderer.skinned_pass.as_ref();
            pass.map_or(0, crate::SkinnedMeshPass::lightmap_uv_stream_count)
        };

        draw(&gpu, &mut renderer, &scene);
        assert_eq!(streams(&renderer), 0, "no stream without a lightmap");

        // A lightmap switched off by its intensity is no lightmap either.
        for (intensity, expected) in [(0.0, 0), (1.0, 1)] {
            if let Some(mut node) = scene.node_mut_by_id(node) {
                node.set_lightmap(Some(map.with_intensity(intensity)));
            }
            draw(&gpu, &mut renderer, &scene);
            assert_eq!(streams(&renderer), expected, "intensity {intensity}");
        }
    }

    const MAPS: [Option<u64>; 5] = [Some(7), None, None, None, None];

    /// The uniform of a lightmap at `intensity` read through its texture's filter.
    fn uniform(intensity: f32) -> LightmapUniform {
        LightmapUniform {
            intensity: intensity.to_bits(),
            filter: LightmapFilter::Texture,
        }
    }

    #[test]
    fn a_changed_intensity_takes_the_same_slot_in_the_next_view() {
        let mut cache = LightmapCache::default();
        cache.begin_view();
        assert_eq!(cache.slot(MAPS, 1, uniform(1.0)), 0);
        // Asked again within the view, an intensity keeps its slot.
        assert_eq!(cache.slot(MAPS, 1, uniform(1.0)), 0);

        // A fading lightmap brings a new value every frame; it must reuse slot 0, and with it
        // the bind group and uniform of the frame before.
        for frame in 1..100_u32 {
            cache.begin_view();
            let faded = uniform(1.0 + frame as f32 * 0.01);
            assert_eq!(cache.slot(MAPS, 1, faded), 0, "frame {frame}");
        }
    }

    #[test]
    fn meshes_that_differ_only_in_intensity_take_successive_slots() {
        let mut cache = LightmapCache::default();
        cache.begin_view();
        assert_eq!(cache.slot(MAPS, 1, uniform(1.0)), 0);
        assert_eq!(cache.slot(MAPS, 1, uniform(4.0)), 1);
        assert_eq!(cache.slot(MAPS, 1, uniform(1.0)), 0);
        // Another lightmap texture, or other material maps, count their own slots.
        assert_eq!(cache.slot(MAPS, 2, uniform(4.0)), 0);
        assert_eq!(cache.slot([None; 5], 1, uniform(4.0)), 0);
        // So does a lightmap read with another filter, as the filter lives in the uniform too.
        let bicubic = LightmapUniform {
            filter: LightmapFilter::Bicubic,
            ..uniform(1.0)
        };
        assert_eq!(cache.slot(MAPS, 1, bicubic), 2);
    }

    fn parallax(scale: f32) -> SurfaceDetailUniform {
        SurfaceDetailUniform {
            parallax: [scale, 8.0, 32.0, 0.0],
            ..SurfaceDetailUniform::default()
        }
    }

    #[test]
    fn surface_detail_takes_slots_like_lightmaps() {
        let mut cache = SurfaceDetailCache::default();
        cache.begin_view();
        assert_eq!(cache.slot(None, &parallax(0.02)), 0);
        assert_eq!(cache.slot(None, &parallax(0.05)), 1);
        assert_eq!(cache.slot(None, &parallax(0.02)), 0);
        // Another detail texture counts its own slots.
        assert_eq!(cache.slot(Some(3), &parallax(0.05)), 0);
        // A material whose parameters change every frame keeps its slot.
        for frame in 1..100_u32 {
            cache.begin_view();
            assert_eq!(cache.slot(None, &parallax(frame as f32 * 1e-3)), 0);
        }
    }

    #[test]
    fn animated_surface_detail_keeps_one_bind_group_and_rewrites_its_uniform() {
        let Some(gpu) = gpu() else { return };
        let mut renderer = Renderer::new(&gpu.device, crate::TargetFormats::default());
        let mut scene = Scene::new();
        let grain = scene.add_texture(Texture2D::from_rgba8(1, 1, vec![128; 4]));
        let material = |offset: f32| {
            let detail = relic_core::DetailMap::new(grain).with_uv_offset(offset, 0.0);
            StandardMaterial::default().with_detail_map(detail)
        };
        let plane = relic_core::PlaneGeometry::new(2.0, 2.0);
        let node = scene.add_mesh(relic_core::Mesh::new(plane, material(0.0)));
        for frame in 0..30 {
            if let Some(mut node) = scene.node_mut_by_id(node) {
                node.set_material(material(frame as f32 * 0.01));
            }
            draw(&gpu, &mut renderer, &scene);
        }
        let groups = &renderer.surface_details.groups;
        assert_eq!(
            groups.len(),
            1,
            "a scrolling detail map must not churn bind groups"
        );
        assert_eq!(renderer.material_bgs.len(), 1);
        let held = groups.values().next().map(|g| g.held).unwrap_or([0; 44]);
        let held: SurfaceDetailUniform = bytemuck::cast(held);
        assert_eq!(
            held.detail_uv[2], 0.29,
            "the uniform follows the last offset"
        );
    }

    #[test]
    fn a_lightmapped_mesh_with_surface_detail_keeps_its_lightmap() {
        let Some(gpu) = gpu() else { return };
        let mut renderer = Renderer::new(&gpu.device, crate::TargetFormats::default());
        let mut scene = Scene::new();
        let map = Lightmap::new(scene.add_texture(Texture2D::from_rgba8(1, 1, vec![255; 4])));
        let grain = scene.add_texture(Texture2D::from_rgba8(1, 1, vec![128; 4]));
        let material =
            StandardMaterial::default().with_detail_map(relic_core::DetailMap::new(grain));
        let plane = relic_core::PlaneGeometry::new(2.0, 2.0);
        let node = scene.add_mesh(relic_core::Mesh::new(plane, material));
        if let Some(mut node) = scene.node_mut_by_id(node) {
            node.set_lightmap(Some(map));
        }
        for _ in 0..3 {
            draw(&gpu, &mut renderer, &scene);
            let lit: Vec<_> = renderer
                .material_bgs
                .keys()
                .filter(|key| key.is_lightmapped())
                .collect();
            assert_eq!(lit.len(), 1, "the mesh is drawn lightmapped");
            assert!(lit[0].detail.is_some(), "and with its detail");
            // Its bind group found its lightmap uniform, which survives eviction rather than
            // being built again every frame.
            assert!(
                renderer.lightmaps.params.contains_key(lit[0]),
                "the lightmap uniform is stored under the drawn key"
            );
        }
    }

    #[test]
    fn textures_a_view_did_not_use_are_forgotten() {
        let mut cache = LightmapCache::default();
        cache.begin_view();
        cache.slot(MAPS, 1, uniform(1.0));
        cache.slot(MAPS, 2, uniform(1.0));
        assert_eq!(cache.seen.len(), 2);

        // The next view uses only the first texture; the view after that starts without the
        // second, so the table follows the scene instead of growing with its history.
        cache.begin_view();
        cache.slot(MAPS, 1, uniform(1.0));
        cache.begin_view();
        assert_eq!(cache.seen.len(), 1);
        assert!(cache.seen.contains_key(&(MAPS, 1)));
    }

    #[test]
    fn slot_table_promotes_to_hash_map_beyond_inline_limit_and_resets_across_views() {
        let mut lightmaps = LightmapCache::default();
        let mut details = SurfaceDetailCache::default();
        lightmaps.begin_view();
        details.begin_view();
        for i in 0..32_u32 {
            let val = 1.0 + i as f32 * 0.25;
            assert_eq!(lightmaps.slot(MAPS, 1, uniform(val)), i);
            assert_eq!(details.slot(Some(9), &parallax(val)), i);
        }
        // Re-querying both inline-origin and overflow entries returns the same slots.
        for i in 0..32_u32 {
            let val = 1.0 + i as f32 * 0.25;
            assert_eq!(lightmaps.slot(MAPS, 1, uniform(val)), i);
            assert_eq!(details.slot(Some(9), &parallax(val)), i);
        }
        // Next view hands out slots afresh from 0.
        lightmaps.begin_view();
        details.begin_view();
        assert_eq!(lightmaps.slot(MAPS, 1, uniform(99.0)), 0);
        assert_eq!(details.slot(Some(9), &parallax(99.0)), 0);
    }
}
