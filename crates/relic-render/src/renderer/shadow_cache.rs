//! Deterministic per-tile shadow-atlas caching and opt-in amortized CSM cascade scheduling.
//!
//! Each active shadow-atlas tile receives a 64-bit signature derived from the atlas layout
//! `(size, active_count, slot)`, the tile's `light_view_proj` matrix, and every shadow caster
//! (instanced, retained, morphed, skinned, and VAT) assigned to that tile. When a tile's
//! signature matches what is already stored in [`crate::ShadowAtlas`], [`Renderer::encode_shadows`]
//! preserves that tile via `LoadOp::Load` and skips re-rendering it; when every active tile is
//! clean, the shadow render pass is skipped completely.

use std::hash::{Hash, Hasher};

use glam::{Mat4, Vec3};
use relic_core::{Aabb, Camera, Frustum, Scene};

use super::Renderer;
use super::cull::decompose_world;
use super::geo_key::{GeoKey, base_scale};
#[cfg(feature = "skinned")]
use super::scratch::SkinnedItem;
use super::scratch::{AssignedCaster, OffscreenCasterKind, PrepareScratch};
#[cfg(feature = "skinned")]
use crate::mesh::GpuBlendMode;
use crate::mesh::InstanceData;
use crate::shadow::MAX_SHADOW_MAPS;

/// Controls whether [`Renderer::prepare_for_mode`] runs as a normal monocular view or shares
/// lighting and shadow-atlas passes across the left and right eyes of a stereoscopic frame.
pub(super) enum PrepareEyeMode<'a> {
    /// Standard monocular or offscreen pass: builds lighting and shadows for `camera`.
    Monocular,
    /// Primary (left) eye of a stereoscopic pair: fits directional CSM shadow cascades to
    /// `center_camera`, builds [`crate::SceneLighting`] and [`crate::ShadowAtlas`] draw lists once
    /// for both eyes, and stores the shared lighting + frame bindings into `out_shared`.
    /// When `gpu_cull_right` is `Some(right_camera)`, prepares shared union-frustum draws for
    /// dual-eye conservative stereo GPU Hi-Z occlusion culling across both eyes.
    #[cfg(feature = "xr")]
    StereoPrimary {
        center_camera: &'a Camera,
        gpu_cull_right: Option<&'a Camera>,
        out_shared: &'a mut Option<(
            crate::mesh::SceneLighting,
            crate::irradiance_volume::LitFrameBindings,
        )>,
    },
    /// Secondary (right) eye of a stereoscopic pair: reuses `shared_lighting` and the already
    /// rendered [`crate::ShadowAtlas`] from `StereoPrimary` without rebuilding lights or shadows.
    #[cfg(feature = "xr")]
    StereoSecondary {
        shared_lighting: &'a crate::mesh::SceneLighting,
        shared_lit: &'a crate::irradiance_volume::LitFrameBindings,
    },
    /// Single-pass stereo multiview (`VK_KHR_multiview`): fits shadows to `center_camera`, culls
    /// with the union stereo frustum, and uploads both left (`camera`) and `right_camera` matrices
    /// into shared uniforms so one render pass outputs both eyes simultaneously.
    #[cfg(feature = "xr")]
    StereoMultiview {
        center_camera: &'a Camera,
        right_camera: &'a Camera,
    },
    #[cfg(not(feature = "xr"))]
    #[expect(
        dead_code,
        reason = "retains lifetime parameter `'a` when opt-in `xr` feature is disabled"
    )]
    Unused(std::marker::PhantomData<&'a ()>),
}

impl<'a> PrepareEyeMode<'a> {
    #[inline]
    pub(super) const fn flags(&self) -> (bool, bool) {
        match self {
            Self::Monocular => (false, false),
            #[cfg(feature = "xr")]
            Self::StereoPrimary { .. } | Self::StereoMultiview { .. } => (true, false),
            #[cfg(feature = "xr")]
            Self::StereoSecondary { .. } => (true, true),
            #[cfg(not(feature = "xr"))]
            Self::Unused(_) => (false, false),
        }
    }

    #[inline]
    pub(super) const fn shadow_camera<'c>(&self, view_camera: &'c Camera) -> &'c Camera
    where
        'a: 'c,
    {
        match self {
            #[cfg(feature = "xr")]
            Self::StereoPrimary { center_camera, .. }
            | Self::StereoMultiview { center_camera, .. } => center_camera,
            _ => view_camera,
        }
    }

    #[inline]
    pub(super) const fn right_camera(&self) -> Option<&'a Camera> {
        match self {
            #[cfg(feature = "xr")]
            Self::StereoMultiview { right_camera, .. } => Some(right_camera),
            _ => None,
        }
    }

    /// Returns `Some(None)` for monocular GPU culling, `Some(Some(right_camera))` for dual-eye
    /// stereo GPU culling (`StereoMultiview` or dual-target `StereoPrimary`), or `None` when GPU
    /// culling is disabled for this eye pass (`StereoSecondary` or single-target shared composer).
    #[inline]
    pub(super) const fn gpu_cull_secondary_camera(&self) -> Option<Option<&'a Camera>> {
        match self {
            Self::Monocular => Some(None),
            #[cfg(feature = "xr")]
            Self::StereoMultiview { right_camera, .. } => Some(Some(right_camera)),
            #[cfg(feature = "xr")]
            Self::StereoPrimary {
                gpu_cull_right: Some(right_camera),
                ..
            } => Some(Some(right_camera)),
            #[cfg(feature = "xr")]
            Self::StereoPrimary {
                gpu_cull_right: None,
                ..
            }
            | Self::StereoSecondary { .. } => None,
            #[cfg(not(feature = "xr"))]
            Self::Unused(_) => None,
        }
    }
}

/// Fast, deterministic 64-bit FNV-1a hasher used for shadow-tile and render-bundle signatures.
#[derive(Clone, Copy, Debug)]
pub(super) struct DeterministicHasher {
    state: u64,
}

impl Default for DeterministicHasher {
    #[inline]
    fn default() -> Self {
        Self {
            state: 0xcbf2_9ce4_8422_2325,
        }
    }
}

impl DeterministicHasher {
    const PRIME: u64 = 0x0000_0100_0000_01b3;

    #[inline]
    pub(super) fn mix_u64(&mut self, v: u64) {
        self.state ^= v;
        self.state = self.state.wrapping_mul(Self::PRIME);
    }

    #[inline]
    pub(super) fn write_f32_norm(&mut self, v: f32) {
        // Normalize `-0.0` to `+0.0` so signed zero never causes spurious cache misses.
        let bits = if v == 0.0 { 0 } else { v.to_bits() };
        self.mix_u64(u64::from(bits));
    }

    #[inline]
    pub(super) fn write_f32_slice(&mut self, vals: &[f32]) {
        for &v in vals {
            self.write_f32_norm(v);
        }
    }

    #[inline]
    pub(super) fn write_mat4(&mut self, m: Mat4) {
        let cols = m.to_cols_array();
        self.write_f32_slice(&cols);
    }

    #[inline]
    pub(super) fn write_bool(&mut self, b: bool) {
        self.mix_u64(u64::from(b));
    }
}

impl Hasher for DeterministicHasher {
    #[inline]
    fn finish(&self) -> u64 {
        // SplitMix64 finalizer for strong avalanche across all 64 bits.
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let (chunks, rem) = bytes.as_chunks::<8>();
        for &chunk in chunks {
            self.mix_u64(u64::from_le_bytes(chunk));
        }
        if !rem.is_empty() {
            let mut arr = [0u8; 8];
            arr[..rem.len()].copy_from_slice(rem);
            self.mix_u64(u64::from_le_bytes(arr));
        }
    }
}

/// Last rendered state of a distant CSM cascade tile for opt-in amortized cascade updates.
#[derive(Clone, Copy, Debug)]
struct CachedCascade {
    light_dir: Vec3,
    view_proj: Mat4,
    last_updated_frame: u64,
    camera_eye: Vec3,
    max_distance: f32,
}

/// Per-tile shadow-atlas cache state owned by [`Renderer`].
#[derive(Debug)]
pub(super) struct ShadowAtlasCache {
    enabled: bool,
    csm_far_cadence_override: Option<u8>,
    atlas_generation: u64,
    committed_count: usize,
    committed_signatures: [Option<u64>; MAX_SHADOW_MAPS],
    committed_cascades: [Option<CachedCascade>; MAX_SHADOW_MAPS],
    committed_frustums: [Option<Frustum>; MAX_SHADOW_MAPS],
    pending_atlas_generation: u64,
    pending_count: usize,
    pending_signatures: [u64; MAX_SHADOW_MAPS],
    pending_cascades: [Option<CachedCascade>; MAX_SHADOW_MAPS],
    pending_frustums: [Option<Frustum>; MAX_SHADOW_MAPS],
    slot_view_projs: [Mat4; MAX_SHADOW_MAPS],
    dirty_slots: [bool; MAX_SHADOW_MAPS],
    dirty_count: usize,
    cached_count: usize,
}

impl Default for ShadowAtlasCache {
    fn default() -> Self {
        Self {
            enabled: true,
            csm_far_cadence_override: None,
            atlas_generation: 0,
            committed_count: 0,
            committed_signatures: [None; MAX_SHADOW_MAPS],
            committed_cascades: [None; MAX_SHADOW_MAPS],
            committed_frustums: [None; MAX_SHADOW_MAPS],
            pending_atlas_generation: 0,
            pending_count: 0,
            pending_signatures: [0; MAX_SHADOW_MAPS],
            pending_cascades: [None; MAX_SHADOW_MAPS],
            pending_frustums: [None; MAX_SHADOW_MAPS],
            slot_view_projs: [Mat4::IDENTITY; MAX_SHADOW_MAPS],
            dirty_slots: [true; MAX_SHADOW_MAPS],
            dirty_count: 0,
            cached_count: 0,
        }
    }
}

impl ShadowAtlasCache {
    #[inline]
    pub(super) fn enabled(&self) -> bool {
        self.enabled
    }

    #[inline]
    pub(super) fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
        if !enabled {
            self.invalidate();
        }
    }

    #[inline]
    pub(super) fn set_csm_far_cadence_override(&mut self, frames: Option<u8>) {
        self.csm_far_cadence_override = frames.map(|f| f.clamp(1, 16));
    }

    #[inline]
    pub(super) fn csm_far_cadence_override(&self) -> Option<u8> {
        self.csm_far_cadence_override
    }

    #[inline]
    pub(super) fn effective_csm_far_cadence(&self, light_cadence: u8) -> u8 {
        self.csm_far_cadence_override
            .unwrap_or(light_cadence)
            .clamp(1, 16)
    }

    /// Drops all cached tile signatures and amortized cascade history so the next shadow pass
    /// redraws every active tile.
    pub(super) fn invalidate(&mut self) {
        self.committed_signatures = [None; MAX_SHADOW_MAPS];
        self.committed_cascades = [None; MAX_SHADOW_MAPS];
        self.committed_frustums = [None; MAX_SHADOW_MAPS];
        self.committed_count = 0;
    }

    /// Invalidates a single shadow-atlas tile `slot` so it re-renders on the next frame while
    /// keeping all other cached tiles intact.
    pub(super) fn invalidate_slot(&mut self, slot: usize) {
        if slot < MAX_SHADOW_MAPS {
            self.committed_signatures[slot] = None;
            self.committed_cascades[slot] = None;
        }
    }

    /// Invalidates every cached shadow-atlas tile whose frustum intersects `world_aabb`, leaving
    /// non-overlapping tiles cached. Returns the number of tiles invalidated.
    pub(super) fn invalidate_aabb(&mut self, world_aabb: Aabb) -> usize {
        let mut invalidated = 0usize;
        for slot in 0..self.committed_count.min(MAX_SHADOW_MAPS) {
            let intersects = self.committed_frustums[slot]
                .is_none_or(|frustum| frustum.intersects_aabb(&world_aabb));
            if intersects && self.committed_signatures[slot].is_some() {
                self.committed_signatures[slot] = None;
                self.committed_cascades[slot] = None;
                invalidated += 1;
            }
        }
        invalidated
    }

    pub(super) fn reset_pending(&mut self) {
        self.pending_count = 0;
        self.pending_cascades = [None; MAX_SHADOW_MAPS];
        self.pending_frustums = [None; MAX_SHADOW_MAPS];
        self.dirty_slots = [false; MAX_SHADOW_MAPS];
        self.dirty_count = 0;
        self.cached_count = 0;
    }

    #[inline]
    pub(super) fn set_slot_view_proj(&mut self, slot: usize, view_proj: Mat4) {
        if slot < MAX_SHADOW_MAPS {
            self.slot_view_projs[slot] = view_proj;
        }
    }

    /// Resolves a distant CSM cascade (`cascade_index >= 2`) against the amortized cascade
    /// schedule. Returns the `view_proj` matrix to use for `slot` (either the cached matrix when
    /// amortized or `fresh_vp` when due for refresh).
    #[expect(
        clippy::too_many_arguments,
        reason = "cascade amortization check takes slot, frame, atlas generation, light and camera parameters"
    )]
    pub(super) fn resolve_csm_cascade(
        &mut self,
        slot: usize,
        cascade_index: usize,
        frame: u64,
        atlas_generation: u64,
        light_dir: Vec3,
        camera_eye: Vec3,
        max_distance: f32,
        cadence: u8,
        fresh_vp: Mat4,
    ) -> Mat4 {
        let dir = light_dir.normalize_or(Vec3::Y);
        let cadence = cadence.clamp(1, 16);
        if self.enabled
            && cascade_index >= 2
            && cadence > 1
            && slot < MAX_SHADOW_MAPS
            && self.atlas_generation == atlas_generation
            && self.committed_signatures[slot].is_some()
            && let Some(cached) = self.committed_cascades[slot]
        {
            let same_light = (cached.light_dir - dir).length_squared() < 1e-8
                && (cached.max_distance - max_distance).abs() < 1e-4;
            let age = frame.saturating_sub(cached.last_updated_frame);
            let within_cadence = age < u64::from(cadence);
            // Stagger cascade 2 and cascade 3 across frames so both never refresh together.
            let staggered_skip = frame
                .wrapping_add(cascade_index as u64)
                .is_multiple_of(u64::from(cadence));
            let move_threshold = (max_distance * 0.05).max(0.5);
            let gentle_camera = (camera_eye - cached.camera_eye).length() <= move_threshold;

            if same_light && within_cadence && !staggered_skip && gentle_camera {
                self.pending_cascades[slot] = Some(cached);
                return cached.view_proj;
            }
        }

        if slot < MAX_SHADOW_MAPS {
            self.pending_cascades[slot] = Some(CachedCascade {
                light_dir: dir,
                view_proj: fresh_vp,
                last_updated_frame: frame,
                camera_eye,
                max_distance,
            });
        }
        fresh_vp
    }

    #[inline]
    pub(super) fn is_dirty(&self, slot: usize) -> bool {
        self.dirty_slots.get(slot).copied().unwrap_or(true)
    }

    #[inline]
    pub(super) fn dirty_count(&self) -> usize {
        self.dirty_count
    }

    #[inline]
    pub(super) fn cached_count(&self) -> usize {
        self.cached_count
    }

    /// Commits the pending signatures for all dirty tiles after [`Renderer::encode_shadows`]
    /// records them onto the command encoder.
    pub(super) fn commit_rendered(&mut self) {
        let count = self.pending_count.min(MAX_SHADOW_MAPS);
        self.atlas_generation = self.pending_atlas_generation;
        self.committed_count = count;
        for slot in 0..count {
            if self.dirty_slots[slot] {
                self.committed_signatures[slot] = Some(self.pending_signatures[slot]);
                self.committed_cascades[slot] = self.pending_cascades[slot];
                self.committed_frustums[slot] = self.pending_frustums[slot];
            }
        }
        for slot in count..MAX_SHADOW_MAPS {
            self.committed_signatures[slot] = None;
            self.committed_cascades[slot] = None;
            self.committed_frustums[slot] = None;
        }
    }
}

impl Renderer {
    /// Enables or disables deterministic per-tile static shadow-atlas caching (default `true`).
    ///
    /// When enabled, shadow-atlas tiles whose light matrix and caster geometry/transforms match the
    /// previously rendered tile are preserved via `LoadOp::Load` and skipped; when all active tiles
    /// match, the shadow render pass is skipped completely.
    pub fn set_shadow_caching(&mut self, enabled: bool) {
        self.shadow_cache.set_enabled(enabled);
    }

    /// Whether deterministic per-tile static shadow-atlas caching is enabled.
    #[inline]
    pub fn shadow_caching(&self) -> bool {
        self.shadow_cache.enabled()
    }

    /// Sets an optional renderer-wide override for distant CSM cascade (`cascade >= 2`) update
    /// cadence (`Some(frames)` clamped to `1..=16`, or `None` to defer to each
    /// [`relic_core::DirectionalLight::csm_far_cadence`]).
    pub fn set_csm_far_cascade_cadence(&mut self, frames: Option<u8>) {
        self.shadow_cache.set_csm_far_cadence_override(frames);
    }

    /// Active renderer-wide distant CSM cascade cadence override, if set.
    #[inline]
    pub fn csm_far_cascade_cadence(&self) -> Option<u8> {
        self.shadow_cache.csm_far_cadence_override()
    }

    /// Forces every active shadow-atlas tile to re-render on the next frame.
    pub fn invalidate_shadow_cache(&mut self) {
        self.shadow_cache.invalidate();
    }

    /// Invalidates a single shadow-atlas tile `slot` so it re-renders on the next frame while
    /// keeping all other cached tiles intact.
    pub fn invalidate_shadow_slot(&mut self, slot: usize) {
        self.shadow_cache.invalidate_slot(slot);
    }

    /// Invalidates every cached shadow-atlas tile whose light frustum intersects `world_aabb`,
    /// forcing an immediate refresh (including amortized far CSM cascades) for affected tiles
    /// while preserving unaffected static tiles. Returns the number of tiles invalidated.
    pub fn invalidate_shadow_region(&mut self, world_aabb: Aabb) -> usize {
        self.shadow_cache.invalidate_aabb(world_aabb)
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
        if self.shadow_count > 0 {
            self.shadow_atlas.ensure_atlas(device);
            self.shadow_last_used_frame = frame;
            if !scratch.offscreen_casters.is_empty() {
                let scene_id = scene.id();
                let meshes = scene.meshes();
                let lods = scene.lods();
                let worlds = scene.graph().world_matrices_slice();
                let mut last_batch_cache: Option<(GeoKey, usize)> = None;
                for off in scratch.offscreen_casters.drain(..) {
                    let any_slot = (0..self.shadow_count).any(|slot| {
                        !off.frustum_culled
                            || off
                                .world_aabb
                                .is_none_or(|b| shadow_frustums[slot].intersects_aabb(&b))
                    });
                    if !any_slot {
                        continue;
                    }
                    let (key, batch_order, instance, cutout) = match off.kind {
                        OffscreenCasterKind::Mesh {
                            entry_index,
                            probe,
                            morphed,
                        } => {
                            let Some(entry) = meshes.get(entry_index as usize) else {
                                continue;
                            };
                            let world = worlds
                                .get(entry.node.index())
                                .copied()
                                .unwrap_or(Mat4::IDENTITY);
                            let (raw_key, geom_scale) = match &morphed {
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
                            let instance = InstanceData::for_material(
                                &entry.material,
                                entry.receive_shadow,
                                world_pos,
                                (world_scale, geom_scale),
                                world_rot,
                            );
                            let cutout = entry.material.is_alpha_masked().then(|| {
                                let tex = self.resolve_material_textures(
                                    device,
                                    queue,
                                    scene,
                                    &entry.material,
                                    frame,
                                );
                                (tex, entry.material.double_sided)
                            });
                            let batch_order = if let Some((morph_gen, ref mesh_arc)) = morphed {
                                last_batch_cache = None;
                                self.ensure_morphed_batch(
                                    device, queue, key, mesh_arc, morph_gen, frame,
                                )
                            } else if let Some((cached_key, cached_order)) = last_batch_cache
                                && cached_key == key
                            {
                                cached_order
                            } else {
                                let order = self.ensure_batch(device, key, &entry.geometry, frame);
                                last_batch_cache = Some((key, order));
                                order
                            };
                            (key, batch_order, instance, cutout)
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
                                world.to_scale_rotation_translation();
                            let instance = InstanceData::for_material(
                                &lod.material,
                                lod.receive_shadow,
                                w_pos,
                                (world_scale, geom_scale),
                                world_rot,
                            );
                            let cutout = lod.material.is_alpha_masked().then(|| {
                                let tex = self.resolve_material_textures(
                                    device,
                                    queue,
                                    scene,
                                    &lod.material,
                                    frame,
                                );
                                (tex, lod.material.double_sided)
                            });
                            let batch_order = if let Some((cached_key, cached_order)) =
                                last_batch_cache
                                && cached_key == key
                            {
                                cached_order
                            } else {
                                let order = self.ensure_batch(device, key, primary_geo, frame);
                                last_batch_cache = Some((key, order));
                                order
                            };
                            (key, batch_order, instance, cutout)
                        }
                    };
                    let Some(batch) = self.batches.get_mut(&key) else {
                        continue;
                    };
                    let inst_idx = batch.instances.len() as u32;
                    batch.instances.push(instance);
                    scratch.assigned_casters.push(AssignedCaster {
                        key,
                        batch_order,
                        inst_idx,
                        cutout,
                        frustum_culled: off.frustum_culled,
                        world_aabb: off.world_aabb,
                    });
                }
            }

            scratch
                .assigned_casters
                .sort_by_key(|c| (c.batch_order, c.inst_idx));
            for (slot, slot_frustum) in shadow_frustums.iter().enumerate().take(self.shadow_count) {
                super::cull::append_shadow_draws_simd(
                    &scratch.assigned_casters,
                    slot_frustum,
                    &mut self.shadow_draws[slot],
                );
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

            // 1. Static / LOD / morphed / retained-instanced mesh shadow draws.
            h.mix_u64(self.shadow_draws[slot].len() as u64);
            for draw in &self.shadow_draws[slot] {
                draw.key.hash(&mut h);
                h.mix_u64(u64::from(draw.range.start));
                h.mix_u64(u64::from(draw.range.end));
                draw.cutout.hash(&mut h);

                if let GeoKey::Morphed(scene_id, node) = draw.key {
                    let morph_gen = self
                        .morphed_meshes
                        .get(&(scene_id, node))
                        .map_or(0, |c| c.value.generation);
                    h.mix_u64(morph_gen);
                }

                let Some(batch) = self.batches.get(&draw.key) else {
                    continue;
                };
                h.mix_u64(u64::from(batch.pass.index_count()));
                if batch.pass.is_retained() {
                    self.instanced.hash_retained_shadow(draw.key, &mut h);
                } else {
                    let start = (draw.range.start as usize).min(batch.instances.len());
                    let end = (draw.range.end as usize).min(batch.instances.len());
                    let is_cutout = draw.cutout.is_some();
                    for inst in &batch.instances[start..end] {
                        h.write_f32_slice(&inst.pos_emissive[..3]);
                        h.write_f32_slice(&inst.scale_fog[..3]);
                        h.write_f32_slice(&inst.rotation);
                        if is_cutout {
                            h.write_f32_norm(inst.material_params[2]);
                            h.write_f32_slice(&inst.uv_transform);
                            h.write_f32_norm(inst.shadow_flags[2]);
                        }
                    }
                }
            }

            // 2. Skinned mesh shadow draws.
            #[cfg(feature = "skinned")]
            {
                h.mix_u64(self.skinned_shadow_draws[slot].len() as u64);
                for range in &self.skinned_shadow_draws[slot] {
                    h.mix_u64(range.start as u64);
                    h.mix_u64(range.end as u64);
                    if let Some(items) = skinned_items.get(range.clone()) {
                        for item in items {
                            h.mix_u64(item.mesh_id);
                            h.mix_u64(item.revision);
                            h.mix_u64(item.tri_count);
                            h.write(bytemuck::bytes_of(&item.uniforms.joints));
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
