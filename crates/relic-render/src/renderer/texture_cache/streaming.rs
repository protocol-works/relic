//! Demand-driven async mip streaming and deterministic GPU VRAM residency budgeting for
//! [`super::TextureCache`] and [`crate::Renderer`].

mod upload;

use std::cmp::Reverse;

use relic_core::{
    Scene, Texture2D, TextureId, TextureStreamingConfig, TextureStreamingStats, desired_mip_level,
    mip_extent,
};

use self::upload::{
    estimated_tier_byte_size, promote_stream_tier_deferred, promotion_upload_bytes,
    upload_stream_tier_deferred,
};
use super::{PendingUpload, TextureCache, compute_cap_skip};
use crate::renderer::Renderer;

/// Transfer and filtering semantics of a streamed 2D texture entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum StreamTexKind {
    /// Standard color or linear texture following [`Texture2D::srgb`].
    Standard,
    /// Tangent-space normal map (`Rgba8Unorm`, re-normalized during mip downsampling).
    Normal,
    /// Linear-data copy of an sRGB-flagged source texture ([`TextureCache::resolve_linear`]).
    LinearOverride,
}

impl StreamTexKind {
    #[inline]
    fn effective_srgb(self, tex: &Texture2D) -> bool {
        match self {
            Self::Standard => tex.srgb(),
            Self::Normal | Self::LinearOverride => false,
        }
    }

    #[inline]
    const fn is_normal(self) -> bool {
        matches!(self, Self::Normal)
    }

    /// Whether precomputed RGBA8 mip levels stored on `tex` match this entry's transfer space.
    #[inline]
    fn can_reuse_stored_mips(self, tex: &Texture2D) -> bool {
        match self {
            Self::Standard => tex.mip_level_count() > 1,
            Self::Normal => false,
            // Supplied levels (from `with_mip_levels`) are preserved verbatim across sRGB flags;
            // `with_cpu_mipmaps` levels were averaged in `tex.srgb()` space.
            Self::LinearOverride => tex.mip_level_count() > 1 && !tex.has_cpu_mipmaps(),
        }
    }
}

/// Per-texture residency and demand tracking state in [`TextureCache`].
#[derive(Clone, Copy, Debug)]
pub(super) struct StreamEntry {
    pub(super) texture_id: TextureId,
    pub(super) source_content_id: u64,
    pub(super) full_size: (u32, u32),
    pub(super) min_skip: u32,
    pub(super) tail_skip: u32,
    pub(super) resident_skip: u32,
    pub(super) desired_skip: u32,
    pub(super) demanded_footprint_px: f32,
    /// Frame on which the texture's current continuous visibility streak at its resident tier
    /// began. Promotions wait for `sight_frame < frame` so both initial sightings and camera-cut
    /// re-sightings after off-camera demotion draw immediately from the resident tail.
    pub(super) sight_frame: u64,
    pub(super) last_demanded_frame: u64,
    pub(super) kind: StreamTexKind,
}

/// Summary of cache mutations performed by [`TextureCache::step_streaming`] so [`Renderer`] can
/// refresh only affected bind groups in place.
pub(in crate::renderer) struct StreamingStepOutcome {
    pub(in crate::renderer) evicted_any: bool,
    pub(in crate::renderer) changed_keys: Vec<u64>,
}

#[derive(Clone, Copy)]
struct DemoteCandidate {
    key: u64,
    tier: u8,
    last_demanded_frame: u64,
    footprint_px: f32,
    reclaimable_bytes: u64,
}

fn cmp_demote_coldest_first(a: &DemoteCandidate, b: &DemoteCandidate) -> std::cmp::Ordering {
    a.tier
        .cmp(&b.tier)
        .then_with(|| {
            if a.tier == 0 {
                a.last_demanded_frame.cmp(&b.last_demanded_frame)
            } else {
                a.footprint_px.total_cmp(&b.footprint_px)
            }
        })
        .then_with(|| Reverse(a.reclaimable_bytes).cmp(&Reverse(b.reclaimable_bytes)))
        .then_with(|| a.key.cmp(&b.key))
}

#[derive(Clone, Copy)]
struct PromoteCandidate {
    key: u64,
    footprint_px: f32,
    mip_deficit: u32,
}

fn find_scene_texture<'s>(scene: &'s Scene, entry: &StreamEntry) -> Option<&'s Texture2D> {
    if let Some(tex) = scene.texture(entry.texture_id)
        && tex.content_id() == entry.source_content_id
    {
        return Some(tex);
    }
    scene
        .textures()
        .iter()
        .find(|t| t.content_id() == entry.source_content_id)
}

impl TextureCache {
    /// Active mip-streaming and VRAM residency configuration.
    #[inline]
    pub(in crate::renderer) fn streaming(&self) -> TextureStreamingConfig {
        self.streaming
    }

    /// Updates the mip-streaming configuration. Returns `true` when cached textures and bind
    /// groups were cleared (toggling `enabled` or changing `min_resident_dim`), or `false` when
    /// budgets were updated in place without invalidating existing resident uploads.
    pub(in crate::renderer) fn set_streaming(&mut self, config: TextureStreamingConfig) -> bool {
        let normalized = config.normalized();
        if self.streaming == normalized {
            return false;
        }
        let reset_cache = self.streaming.enabled != normalized.enabled
            || (normalized.enabled
                && self.streaming.min_resident_dim != normalized.min_resident_dim);
        self.streaming = normalized;
        if reset_cache {
            let kept = &self.kept;
            self.map.retain(|key, _| kept.holds(*key));
            self.linear_copies.retain(|_, copy| kept.holds(*copy));
            self.stream_entries.retain(|key, _| kept.holds(*key));
            self.pending_mips.clear();
            self.streaming_changed_this_frame = false;
            self.streaming_stats = TextureStreamingStats::default();
            self.refresh_live_streaming_counts();
            return true;
        }
        self.refresh_live_streaming_counts();
        false
    }

    /// Most recent texture streaming and VRAM residency statistics.
    #[inline]
    pub(in crate::renderer) fn streaming_stats(&self) -> TextureStreamingStats {
        let mut stats = self.streaming_stats;
        stats.resident_bytes = self.map.values().map(|c| c.value.byte_size()).sum();
        stats.budget_bytes = if self.streaming.enabled {
            self.streaming.vram_budget_bytes
        } else {
            0
        };
        if !self.streaming.enabled {
            stats.pending_promotions = 0;
            stats.promoted_this_frame = 0;
            stats.demoted_this_frame = 0;
            stats.tail_only_textures = 0;
            stats.uploaded_bytes_this_frame = 0;
        }
        stats
    }

    /// Whether [`Self::step_streaming`] promoted or demoted any texture during the most recent
    /// frame (used to notify temporal anti-aliasing of sharpened texture detail).
    #[inline]
    pub(in crate::renderer) fn streaming_changed_this_frame(&self) -> bool {
        self.streaming_changed_this_frame
    }

    /// Recomputes live `resident_bytes`, `budget_bytes`, and `tail_only_textures` after cache
    /// operations outside [`Self::step_streaming`] (such as `warm_scene` or `evict`).
    pub(in crate::renderer) fn refresh_live_streaming_counts(&mut self) {
        self.streaming_stats.resident_bytes = self.map.values().map(|c| c.value.byte_size()).sum();
        self.streaming_stats.budget_bytes = if self.streaming.enabled {
            self.streaming.vram_budget_bytes
        } else {
            0
        };
        self.streaming_stats.tail_only_textures = if self.streaming.enabled {
            self.stream_entries
                .iter()
                .filter(|(k, e)| {
                    self.map.contains_key(k)
                        && e.tail_skip > e.min_skip
                        && e.resident_skip >= e.tail_skip
                })
                .count() as u32
        } else {
            0
        };
    }

    pub(super) fn upload_initial_stream_entry(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        texture_id: TextureId,
        tex: &Texture2D,
        cache_key: u64,
        kind: StreamTexKind,
        label: &str,
        frame: u64,
    ) {
        let (w, h) = (tex.width(), tex.height());
        let min_skip = self
            .budget
            .max_texture_dim
            .and_then(|cap| compute_cap_skip(w, h, cap))
            .map_or(0, |(s, _, _)| s);
        let raw_tail_skip =
            compute_cap_skip(w, h, self.streaming.min_resident_dim.max(1)).map_or(0, |(s, _, _)| s);
        let tail_skip = raw_tail_skip.max(min_skip);

        let (gpu, pending, _) =
            upload_stream_tier_deferred(device, queue, label, tex, tail_skip, kind);
        self.insert(cache_key, gpu, pending, frame);
        self.stream_entries.insert(
            cache_key,
            StreamEntry {
                texture_id,
                source_content_id: tex.content_id(),
                full_size: (w, h),
                min_skip,
                tail_skip,
                resident_skip: tail_skip,
                desired_skip: tail_skip,
                demanded_footprint_px: 0.0,
                sight_frame: frame,
                last_demanded_frame: 0,
                kind,
            },
        );
        self.refresh_live_streaming_counts();
    }

    /// Resets per-frame streaming demand accumulators at the start of a primary frame.
    pub(in crate::renderer) fn begin_streaming_frame(&mut self) {
        self.streaming_changed_this_frame = false;
        if !self.streaming.enabled {
            return;
        }
        for entry in self.stream_entries.values_mut() {
            entry.demanded_footprint_px = 0.0;
        }
    }

    /// Records screen-space texel demand (`footprint_px`) for the cached texture under `key` on
    /// `frame`. No-op when mip streaming is disabled.
    #[inline]
    pub(in crate::renderer) fn record_demand(&mut self, key: u64, footprint_px: f32, frame: u64) {
        if !self.streaming.enabled {
            return;
        }
        let Some(entry) = self.stream_entries.get_mut(&key) else {
            return;
        };
        let sanitized = if footprint_px.is_nan() {
            0.0
        } else {
            footprint_px.max(0.0)
        };
        if entry.last_demanded_frame != frame {
            if entry.last_demanded_frame == 0 || frame > entry.last_demanded_frame.saturating_add(1)
            {
                entry.sight_frame = frame;
            }
            entry.last_demanded_frame = frame;
            entry.demanded_footprint_px = sanitized;
        } else if sanitized > entry.demanded_footprint_px {
            entry.demanded_footprint_px = sanitized;
        }
        entry.desired_skip = desired_mip_level(
            entry.full_size.0,
            entry.full_size.1,
            entry.demanded_footprint_px,
        )
        .clamp(entry.min_skip, entry.tail_skip);
    }

    fn demote_entry_to_tail(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene,
        key: u64,
        frame: u64,
    ) -> Option<(u64, u64)> {
        let entry = *self.stream_entries.get(&key)?;
        if entry.resident_skip >= entry.tail_skip || self.kept.holds(key) {
            return None;
        }
        let old_last_used = self.map.get(&key)?.last_used;
        let old_bytes = self.map.get(&key)?.value.byte_size();
        let has_unflushed = self.pending_mips.iter().any(|item| item.key == key);
        let delta = entry.tail_skip - entry.resident_skip;

        let gpu_demoted = if !has_unflushed {
            self.map.get(&key).and_then(|cached| {
                let tail_gpu = cached.value.allocate_demoted_tail(
                    device,
                    "relic-scene-texture-tail",
                    delta,
                )?;
                let copy = PendingUpload::CopyMipRange {
                    source: cached.value.texture().clone(),
                    src_base_level: delta,
                    dst_base_level: 0,
                    level_count: tail_gpu.mip_level_count(),
                };
                Some((tail_gpu, Some(copy)))
            })
        } else {
            None
        };

        let (new_gpu, pending) = match gpu_demoted {
            Some(pair) => pair,
            None => {
                let tex = find_scene_texture(scene, &entry).filter(|t| t.has_pixels())?;
                let (g, p, _) = upload_stream_tier_deferred(
                    device,
                    queue,
                    "relic-scene-texture-tail",
                    tex,
                    entry.tail_skip,
                    entry.kind,
                );
                (g, p)
            }
        };

        let new_bytes = new_gpu.byte_size();
        self.insert(key, new_gpu, pending, old_last_used);
        if let Some(se) = self.stream_entries.get_mut(&key) {
            se.resident_skip = se.tail_skip;
            se.sight_frame = frame;
        }
        Some((old_bytes, new_bytes))
    }

    fn collect_demote_candidates(
        &self,
        frame: u64,
        exclude_key: Option<u64>,
        hot_footprint_ceiling: Option<f32>,
    ) -> Vec<DemoteCandidate> {
        let mut out = Vec::new();
        for (&key, entry) in &self.stream_entries {
            if Some(key) == exclude_key
                || entry.resident_skip >= entry.tail_skip
                || self.kept.holds(key)
            {
                continue;
            }
            let Some(cached) = self.map.get(&key) else {
                continue;
            };
            let tier = if entry.last_demanded_frame < frame {
                0
            } else if entry.resident_skip < entry.desired_skip {
                1
            } else {
                if let Some(hot_fp) = hot_footprint_ceiling
                    && (entry.demanded_footprint_px * 1.25)
                        .total_cmp(&hot_fp)
                        .is_ge()
                {
                    continue;
                }
                2
            };
            let cur_bytes = cached.value.byte_size();
            let (tw, th) = mip_extent(entry.full_size.0, entry.full_size.1, entry.tail_skip);
            let approx_tail = u64::from(tw) * u64::from(th) * 4;
            let reclaimable_bytes = cur_bytes.saturating_sub(approx_tail.min(cur_bytes));
            out.push(DemoteCandidate {
                key,
                tier,
                last_demanded_frame: entry.last_demanded_frame,
                footprint_px: entry.demanded_footprint_px,
                reclaimable_bytes,
            });
        }
        out.sort_by(cmp_demote_coldest_first);
        out
    }

    /// Executes one deterministic frame step of unused eviction, VRAM budget demotion, and
    /// upload-throttled high-resolution mip promotion.
    pub(in crate::renderer) fn step_streaming(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene,
        frame: u64,
    ) -> StreamingStepOutcome {
        if !self.streaming.enabled {
            self.streaming_changed_this_frame = false;
            return StreamingStepOutcome {
                evicted_any: false,
                changed_keys: Vec::new(),
            };
        }

        // Phase 0: Evict textures unused past `evict_after_frames` before budgeting VRAM.
        let horizon = self.streaming.evict_after_frames;
        let before_len = self.map.len();
        self.evict(|last_used| last_used.saturating_add(horizon) >= frame);
        let evicted_any = self.map.len() != before_len;

        let mut resident_bytes: u64 = self.map.values().map(|c| c.value.byte_size()).sum();
        let vram_budget = self.streaming.vram_budget_bytes;
        let upload_budget = self.streaming.max_upload_bytes_per_frame;
        let mut promoted_this_frame = 0_u32;
        let mut demoted_this_frame = 0_u32;
        let mut uploaded_bytes_this_frame = 0_u64;
        let mut changed_keys = Vec::new();

        // Phase 1: Enforce `resident_bytes <= vram_budget` by demoting coldest textures first.
        if resident_bytes > vram_budget {
            let candidates = self.collect_demote_candidates(frame, None, None);
            for cand in candidates {
                if resident_bytes <= vram_budget {
                    break;
                }
                if let Some((old_b, new_b)) =
                    self.demote_entry_to_tail(device, queue, scene, cand.key, frame)
                {
                    resident_bytes = resident_bytes.saturating_sub(old_b).saturating_add(new_b);
                    demoted_this_frame = demoted_this_frame.saturating_add(1);
                    changed_keys.push(cand.key);
                }
            }
        }

        // Phase 2: Promote visible textures (`sight_frame < frame`) in screen-footprint
        // priority order up to `max_upload_bytes_per_frame` and `vram_budget_bytes`.
        if upload_budget > 0 {
            let mut promotions: Vec<PromoteCandidate> = self
                .stream_entries
                .iter()
                .filter_map(|(&key, entry)| {
                    if entry.last_demanded_frame == frame
                        && entry.sight_frame < frame
                        && entry.desired_skip < entry.resident_skip
                        && self.map.contains_key(&key)
                        && find_scene_texture(scene, entry).is_some_and(Texture2D::has_pixels)
                    {
                        Some(PromoteCandidate {
                            key,
                            footprint_px: entry.demanded_footprint_px,
                            mip_deficit: entry.resident_skip - entry.desired_skip,
                        })
                    } else {
                        None
                    }
                })
                .collect();

            promotions.sort_by(|a, b| {
                b.footprint_px
                    .total_cmp(&a.footprint_px)
                    .then_with(|| b.mip_deficit.cmp(&a.mip_deficit))
                    .then_with(|| a.key.cmp(&b.key))
            });

            for promo in promotions {
                let Some(entry) = self.stream_entries.get(&promo.key).copied() else {
                    continue;
                };
                let Some(tex) = find_scene_texture(scene, &entry).filter(|t| t.has_pixels()) else {
                    continue;
                };
                let Some(old_vram) = self.map.get(&promo.key).map(|c| c.value.byte_size()) else {
                    continue;
                };

                for target_skip in entry.desired_skip..entry.resident_skip {
                    let upload_cost = promotion_upload_bytes(
                        device,
                        tex,
                        entry.resident_skip,
                        target_skip,
                        entry.kind,
                    );
                    let single_oversized_step = target_skip + 1 == entry.resident_skip
                        && uploaded_bytes_this_frame == 0
                        && upload_cost > upload_budget;
                    let fits_upload = uploaded_bytes_this_frame.saturating_add(upload_cost)
                        <= upload_budget
                        || single_oversized_step;
                    if !fits_upload {
                        continue;
                    }

                    let new_vram = estimated_tier_byte_size(device, tex, target_skip, entry.kind);
                    let needed_vram = new_vram.saturating_sub(old_vram);
                    if resident_bytes.saturating_add(needed_vram) > vram_budget {
                        let colder = self.collect_demote_candidates(
                            frame,
                            Some(promo.key),
                            Some(entry.demanded_footprint_px),
                        );
                        let max_reclaim: u64 = colder
                            .iter()
                            .map(|c| {
                                let cur = self.map.get(&c.key).map_or(0, |g| g.value.byte_size());
                                let tail = self
                                    .stream_entries
                                    .get(&c.key)
                                    .and_then(|ce| {
                                        find_scene_texture(scene, ce).map(|ct| {
                                            estimated_tier_byte_size(
                                                device,
                                                ct,
                                                ce.tail_skip,
                                                ce.kind,
                                            )
                                        })
                                    })
                                    .unwrap_or(0);
                                cur.saturating_sub(tail)
                            })
                            .sum();
                        if resident_bytes
                            .saturating_sub(max_reclaim)
                            .saturating_add(needed_vram)
                            > vram_budget
                        {
                            continue;
                        }
                        for cold in colder {
                            if resident_bytes.saturating_add(needed_vram) <= vram_budget {
                                break;
                            }
                            if let Some((old_b, new_b)) =
                                self.demote_entry_to_tail(device, queue, scene, cold.key, frame)
                            {
                                resident_bytes =
                                    resident_bytes.saturating_sub(old_b).saturating_add(new_b);
                                demoted_this_frame = demoted_this_frame.saturating_add(1);
                                if !changed_keys.contains(&cold.key) {
                                    changed_keys.push(cold.key);
                                }
                            }
                        }
                        if resident_bytes.saturating_add(needed_vram) > vram_budget {
                            continue;
                        }
                    }

                    // Execute promotion of `promo.key` from `entry.resident_skip` -> `target_skip`.
                    let has_unflushed = self.pending_mips.iter().any(|item| item.key == promo.key);
                    let label = match entry.kind {
                        StreamTexKind::LinearOverride => "relic-scene-texture-linear",
                        StreamTexKind::Standard | StreamTexKind::Normal => "relic-scene-texture",
                    };
                    let Some((old_last_used, promoted)) = self.map.get(&promo.key).map(|cached| {
                        (
                            cached.last_used,
                            promote_stream_tier_deferred(
                                device,
                                queue,
                                label,
                                tex,
                                &cached.value,
                                entry.resident_skip,
                                target_skip,
                                entry.kind,
                                has_unflushed,
                            ),
                        )
                    }) else {
                        break;
                    };
                    let (new_gpu, pending, actual_uploaded) = promoted;
                    let actual_new_vram = new_gpu.byte_size();
                    self.insert(promo.key, new_gpu, pending, old_last_used);
                    if let Some(se) = self.stream_entries.get_mut(&promo.key) {
                        se.resident_skip = target_skip;
                    }
                    resident_bytes = resident_bytes
                        .saturating_sub(old_vram)
                        .saturating_add(actual_new_vram);
                    uploaded_bytes_this_frame =
                        uploaded_bytes_this_frame.saturating_add(actual_uploaded);
                    promoted_this_frame = promoted_this_frame.saturating_add(1);
                    if !changed_keys.contains(&promo.key) {
                        changed_keys.push(promo.key);
                    }
                    break;
                }

                if uploaded_bytes_this_frame >= upload_budget {
                    break;
                }
            }
        }

        // Phase 3: Snapshot deterministic streaming stats for this frame.
        let final_resident: u64 = self.map.values().map(|c| c.value.byte_size()).sum();
        let mut pending_promotions = 0_u32;
        let mut tail_only_textures = 0_u32;
        for (&key, entry) in &self.stream_entries {
            if !self.map.contains_key(&key) {
                continue;
            }
            if entry.tail_skip > entry.min_skip && entry.resident_skip >= entry.tail_skip {
                tail_only_textures = tail_only_textures.saturating_add(1);
            }
            if entry.last_demanded_frame == frame && entry.desired_skip < entry.resident_skip {
                pending_promotions = pending_promotions.saturating_add(1);
            }
        }
        self.streaming_stats = TextureStreamingStats {
            resident_bytes: final_resident,
            budget_bytes: vram_budget,
            pending_promotions,
            promoted_this_frame,
            demoted_this_frame,
            tail_only_textures,
            uploaded_bytes_this_frame,
        };
        self.streaming_changed_this_frame = !changed_keys.is_empty();

        StreamingStepOutcome {
            evicted_any,
            changed_keys,
        }
    }
}

impl Renderer {
    /// Active demand-driven 2D texture mip-streaming and VRAM residency budget configuration
    /// (default: [`TextureStreamingConfig::default`], disabled).
    #[inline]
    pub fn texture_streaming(&self) -> TextureStreamingConfig {
        self.textures.streaming()
    }

    /// Configures demand-driven 2D texture mip streaming and VRAM residency budgeting.
    ///
    /// Toggling [`TextureStreamingConfig::enabled`] or changing
    /// [`TextureStreamingConfig::min_resident_dim`] clears cached non-kept texture uploads so
    /// subsequent frames upload at the new tail configuration; adjusting
    /// [`TextureStreamingConfig::vram_budget_bytes`],
    /// [`TextureStreamingConfig::max_upload_bytes_per_frame`], or
    /// [`TextureStreamingConfig::evict_after_frames`] updates budgets in place without
    /// invalidating resident textures.
    pub fn set_texture_streaming(&mut self, config: TextureStreamingConfig) {
        if self.textures.set_streaming(config) {
            self.forget_texture_bindings();
        }
    }

    /// Per-frame 2D texture residency and mip-streaming telemetry from the most recently prepared
    /// frame.
    #[inline]
    pub fn texture_streaming_stats(&self) -> TextureStreamingStats {
        self.textures.streaming_stats()
    }

    /// Runs unused-texture eviction, VRAM-budget demotion, and upload-throttled mip promotion for
    /// the current primary frame, refreshing any affected bind groups in place.
    pub(in crate::renderer) fn step_texture_streaming(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene,
    ) {
        if !self.textures.streaming().enabled {
            return;
        }
        let frame = self.frame;
        for light in scene.spot_lights() {
            if light.intensity > 0.0
                && let Some(gobo_id) = light.gobo
                && let Some(key) = self
                    .textures
                    .resolve(device, queue, scene, Some(gobo_id), frame)
            {
                self.textures.record_demand(key, f32::INFINITY, frame);
            }
        }
        let outcome = self.textures.step_streaming(device, queue, scene, frame);
        if outcome.evicted_any {
            let horizon = self.textures.streaming().evict_after_frames;
            let tex_fresh = |last_used: u64| last_used.saturating_add(horizon) >= frame;
            let before_mat_bgs = self.material_bgs.len();
            self.material_bgs.retain(tex_fresh);
            if self.material_bgs.len() != before_mat_bgs {
                self.material_bg_generation = self.material_bg_generation.wrapping_add(1);
            }
            self.lightmaps.evict(&self.material_bgs);
            self.surface_details.evict(&self.material_bgs);
            self.sprite_bgs.retain(|_, b| tex_fresh(b.last_used));
            self.points_bgs.retain(|_, b| tex_fresh(b.last_used));
        }
        if !outcome.changed_keys.is_empty() {
            self.refresh_streamed_texture_bindings(device, &outcome.changed_keys);
        }
    }
}

#[cfg(test)]
mod tests {
    use glam::Vec3;
    use relic_core::{
        BoxGeometry, DetailMap, Mesh, PerspectiveCamera, PlaneGeometry, StandardMaterial,
    };

    use super::*;
    use crate::{EmbeddedViewport, OffscreenTarget, TargetFormats, TextureBudget, ViewportPool};

    fn test_device() -> Option<(wgpu::Device, wgpu::Queue)> {
        crate::GpuContext::headless()
            .ok()
            .map(|gpu| (gpu.device, gpu.queue))
    }

    #[test]
    fn cpu_demote_ordering_and_pre_device_pool_config_are_deterministic() {
        // Tier 0 (off-camera, oldest first) < Tier 1 (visible over-provisioned) < Tier 2 (visible active).
        let mut cands = [
            DemoteCandidate {
                key: 10,
                tier: 2,
                last_demanded_frame: 5,
                footprint_px: 600.0,
                reclaimable_bytes: 1_000_000,
            },
            DemoteCandidate {
                key: 20,
                tier: 1,
                last_demanded_frame: 5,
                footprint_px: 90.0,
                reclaimable_bytes: 500_000,
            },
            DemoteCandidate {
                key: 30,
                tier: 0,
                last_demanded_frame: 4,
                footprint_px: 0.0,
                reclaimable_bytes: 1_000_000,
            },
            DemoteCandidate {
                key: 40,
                tier: 0,
                last_demanded_frame: 2,
                footprint_px: 0.0,
                reclaimable_bytes: 250_000,
            },
        ];
        cands.sort_by(cmp_demote_coldest_first);
        assert_eq!(cands.map(|c| c.key), [40, 30, 20, 10]);

        // Pre-device ViewportPool + TextureCache state transitions need no GPU adapter.
        let mut pool = ViewportPool::new();
        assert!(!pool.texture_streaming().enabled);
        assert_eq!(pool.slot_texture_streaming_stats(1), None);

        let cfg = TextureStreamingConfig::enabled()
            .with_vram_budget_bytes(32 * 1024 * 1024)
            .with_max_upload_bytes_per_frame(512 * 1024)
            .with_min_resident_dim(64)
            .with_evict_after_frames(90);
        pool.set_texture_streaming(cfg);
        assert_eq!(pool.texture_streaming(), cfg);

        let mut cache = TextureCache::default();
        assert!(!cache.streaming().enabled);
        assert_eq!(cache.streaming_stats().budget_bytes, 0);
        assert!(
            cache.set_streaming(cfg),
            "enabling streaming resets non-kept cache"
        );
        assert!(
            !cache.set_streaming(cfg),
            "unchanged config must be a no-op"
        );
        let adjusted = cfg
            .with_vram_budget_bytes(16 * 1024 * 1024)
            .with_max_upload_bytes_per_frame(256 * 1024)
            .with_evict_after_frames(45);
        assert!(
            !cache.set_streaming(adjusted),
            "in-place budget adjustments must not clear resident textures"
        );
        assert_eq!(cache.streaming_stats().budget_bytes, 16 * 1024 * 1024);
        assert!(
            cache.set_streaming(adjusted.with_min_resident_dim(128)),
            "changing min_resident_dim resets tail uploads"
        );
    }

    #[test]
    fn streaming_scheduler_uploads_tails_promotes_by_priority_demotes_cold_and_evicts() {
        let Some((device, queue)) = test_device() else {
            return;
        };
        let formats = TargetFormats::single_sample();
        let target = OffscreenTarget::new(&device, 256, 256, formats);
        let mut renderer = Renderer::new(&device, formats);

        // Two close `512 x 512` textures (`1,398,100` B each full mip chain; `87,380` B at 128 tail)
        // plus one far `512 x 512` texture (`z = -140 m`).
        // Upload budget `1,200,000` B allows 1 promotion/frame; VRAM budget `2,000,000` B holds
        // at most ONE full-res `512 x 512` texture + tails!
        renderer.set_texture_streaming(
            TextureStreamingConfig::enabled()
                .with_min_resident_dim(128)
                .with_max_upload_bytes_per_frame(1_200_000)
                .with_vram_budget_bytes(2_000_000)
                .with_evict_after_frames(2),
        );

        let mut scene = Scene::new();
        let t_a = scene.add_texture(Texture2D::checkerboard(512, 8, 0xffffff, 0x112233));
        let t_b = scene.add_texture(Texture2D::checkerboard(512, 8, 0xaabbcc, 0x332211));
        let t_far = scene.add_texture(Texture2D::checkerboard(512, 8, 0x556677, 0x101010));

        let node_a = scene.add_mesh(
            Mesh::new(
                BoxGeometry::cube(1.2),
                StandardMaterial::default().with_albedo_map(t_a),
            )
            .with_xyz(0.0, 0.0, -1.8),
        );
        let node_b = scene.add_mesh(
            Mesh::new(
                BoxGeometry::cube(1.2),
                StandardMaterial::default().with_albedo_map(t_b),
            )
            .with_xyz(25.0, 0.0, -1.8),
        );
        let node_far = scene.add_mesh(
            Mesh::new(
                BoxGeometry::cube(1.0),
                StandardMaterial::default().with_albedo_map(t_far),
            )
            .with_xyz(0.0, 1.0, -140.0),
        );

        let cam_at_a = PerspectiveCamera::new(60.0_f32.to_radians(), 1.0, 0.1, 300.0)
            .look_at(Vec3::ZERO, Vec3::NEG_Z)
            .into_camera();
        let cam_at_b = PerspectiveCamera::new(60.0_f32.to_radians(), 1.0, 0.1, 300.0)
            .look_at(Vec3::new(25.0, 0.0, 0.0), Vec3::new(25.0, 0.0, -5.0))
            .into_camera();

        // Frame 1 at A (A + far visible): both upload at 128x128 tail (`2 * 87,380 = 174,760` B).
        renderer.render(&device, &queue, &scene, &cam_at_a, &target);
        let s1 = renderer.texture_streaming_stats();
        assert_eq!(s1.tail_only_textures, 2);
        assert_eq!(s1.promoted_this_frame, 0);
        assert_eq!(s1.pending_promotions, 1, "only close A desires promotion");
        assert_eq!(s1.resident_bytes, 174_760);

        // Frame 2 at A (still camera, OpaqueReuse active): A promotes to 512x512; far stays tail!
        renderer.render(&device, &queue, &scene, &cam_at_a, &target);
        let s2 = renderer.texture_streaming_stats();
        assert_eq!(s2.promoted_this_frame, 1);
        assert_eq!(s2.pending_promotions, 0);
        assert_eq!(
            s2.tail_only_textures, 1,
            "far texture stays at 128x128 tail"
        );
        assert_eq!(s2.resident_bytes, 1_398_100 + 87_380);

        // Frame 3 at B: B uploads 128x128 tail (`1,398,100 + 2 * 87,380 = 1,572,860 <= 2,000,000`).
        renderer.render(&device, &queue, &scene, &cam_at_b, &target);
        let s3 = renderer.texture_streaming_stats();
        assert_eq!(s3.tail_only_textures, 2);
        assert_eq!(s3.pending_promotions, 1);

        // Frame 4 at B: promoting B to 512x512 would exceed 2,000,000, so cold A demotes to tail!
        renderer.render(&device, &queue, &scene, &cam_at_b, &target);
        let s4 = renderer.texture_streaming_stats();
        assert_eq!(s4.promoted_this_frame, 1);
        assert_eq!(s4.demoted_this_frame, 1);
        assert!(s4.resident_bytes <= 2_000_000);
        assert_eq!(s4.resident_bytes, renderer.stats().texture_bytes);

        // Hide all nodes and advance past `evict_after_frames = 2`: all textures evict to 0 bytes.
        scene.set_visible(node_a, false);
        scene.set_visible(node_b, false);
        scene.set_visible(node_far, false);
        for _ in 0..4 {
            renderer.render(&device, &queue, &scene, &cam_at_b, &target);
        }
        let s_evicted = renderer.texture_streaming_stats();
        assert_eq!(s_evicted.resident_bytes, 0);
        assert_eq!(s_evicted.tail_only_textures, 0);
    }

    #[test]
    fn embedded_viewport_and_pool_forward_streaming_and_compose_with_texture_budget() {
        let Some((device, queue)) = test_device() else {
            return;
        };
        let mut scene = Scene::new();
        let albedo = scene.add_texture(Texture2D::checkerboard(512, 8, 0xffffff, 0x000000));
        let normal = scene.add_texture(Texture2D::normal_wave(512, 4.0, 0.7));
        let detail = scene.add_texture(Texture2D::checkerboard(256, 4, 0x808080, 0x707070));
        scene.add_mesh(Mesh::new(
            PlaneGeometry::new(6.0, 6.0),
            StandardMaterial::default()
                .with_albedo_map(albedo)
                .with_normal_map(normal)
                .with_detail_map(DetailMap::new(detail)),
        ));
        let cam = PerspectiveCamera::new(60.0_f32.to_radians(), 1.0, 0.1, 50.0)
            .look_at(Vec3::new(0.0, 1.5, 2.0), Vec3::ZERO)
            .into_camera();

        let cfg = TextureStreamingConfig::enabled()
            .with_min_resident_dim(64)
            .with_vram_budget_bytes(8 * 1024 * 1024);

        let mut vp = EmbeddedViewport::new(&device);
        vp.set_texture_budget(TextureBudget::new().with_max_texture_dim(256));
        vp.set_texture_streaming(cfg);
        assert_eq!(vp.texture_streaming(), cfg);

        let fmt = vp.formats().color;
        let mut enc1 = device.create_command_encoder(&Default::default());
        vp.encode_frame(&device, &queue, &mut enc1, &scene, &cam, 128, 128, fmt);
        queue.submit([enc1.finish()]);
        assert_eq!(vp.texture_streaming_stats().tail_only_textures, 3);

        let mut enc2 = device.create_command_encoder(&Default::default());
        vp.encode_frame(&device, &queue, &mut enc2, &scene, &cam, 128, 128, fmt);
        queue.submit([enc2.finish()]);
        let st2 = vp.texture_streaming_stats();
        assert_eq!(st2.promoted_this_frame, 3);
        assert_eq!(st2.tail_only_textures, 0);
        // Each texture promoted up to the `256 x 256` TextureBudget ceiling (`3 * 349,524` B).
        assert_eq!(st2.resident_bytes, 3 * 349_524);

        let mut pool = ViewportPool::new();
        pool.set_texture_streaming(cfg);
        assert_eq!(pool.texture_streaming(), cfg);
        pool.begin_frame();
        let mut enc3 = device.create_command_encoder(&Default::default());
        pool.encode_slot(7, &device, &queue, &mut enc3, &scene, &cam, (128, 128), fmt);
        queue.submit([enc3.finish()]);
        assert_eq!(
            pool.slot_texture_streaming_stats(7)
                .map(|s| s.tail_only_textures),
            Some(3)
        );
    }
}
