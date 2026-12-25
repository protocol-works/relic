//! TBDR-aware opaque draw partitioning (`OpaqueTbdrTier`), coarse front-to-back depth bucketing,
//! static auto-instancing range assignment, and GPU occlusion-culling configuration (`GpuOcclusionConfig`).
//!
//! # TBDR Early-Z / Apple Silicon HSR / Quest 3 Adreno LRZ Contract
//!
//! Opaque draws in [`super::Renderer::opaque_draws`] are strictly partitioned into three monotonic
//! hardware tiers ([`OpaqueTbdrTier`]):
//! 1. [`OpaqueTbdrTier::Solid`] (`0..solid_opaque_count`): `depth_write = true`, zero fragment
//!    `discard`, no `alpha_to_coverage`. Populates and tests hardware Early-Z / HSR / Adreno LRZ
//!    before any fragment shader executes.
//! 2. [`OpaqueTbdrTier::AlphaToCoverage`] (`solid_opaque_count..coverage_opaque_end`): multisample
//!    coverage-edge cutouts (`depth_write = true`, `pipeline.covers(samples)`), shaded against the
//!    already-populated solid depth buffer.
//! 3. [`OpaqueTbdrTier::AlphaMaskDiscard`] (`coverage_opaque_end..`): hard fragment `discard`
//!    (`alpha_cutoff > 0` without MSAA coverage, IGN-dithered `Lod` cross-fades, foliage wind) or
//!    `depth_write = false` opaque draws, isolated strictly last so `discard` never stalls HSR
//!    visibility resolution or invalidates Adreno LRZ for solid occluders.
//!
//! Within each [`OpaqueTbdrTier`], draws sort by a **coarse logarithmic front-to-back depth bucket**
//! ([`coarse_opaque_depth_bucket`], `0..=7`), then `(pipeline_bucket, tex, fine_depth_bucket,
//! range.start)`, balancing front-to-back Early-Z rejection against pipeline/material state batching
//! while preserving 100% static auto-instancing and [`wgpu::RenderBundle`] hit stability.

use glam::Vec3;
use relic_core::Aabb;

use super::batch_arena::BatchId;
use super::material_cache::MatTexId;
use super::scratch::{
    CachedGeoSlot, CachedResolvedMat, PrepareScratch, VisibleCaster, materialize_cached_instance,
};
use super::{GeoBatch, MeshDraw, Renderer};
use crate::mesh::MeshPipelineKey;

/// Number of coarse logarithmic front-to-back depth zones (`0..=7`) in the opaque draw sort key.
pub(super) const COARSE_OPAQUE_DEPTH_BUCKETS: u8 = 8;

/// Hardware TBDR Early-Z / HSR / Adreno LRZ execution tier for opaque mesh draws.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub(super) enum OpaqueTbdrTier {
    /// Purely solid opaque draw (`depth_write = true`, zero `discard`, no `alpha_to_coverage`).
    #[default]
    Solid = 0,
    /// Multisample `alpha_to_coverage` cutout draw (`depth_write = true`, `pipeline.covers(samples)`).
    AlphaToCoverage = 1,
    /// Fragment-`discard` (`alpha_cutoff > 0` without MSAA coverage, IGN-dithered `lod_fade`,
    /// foliage wind) or `depth_write = false` opaque draw.
    AlphaMaskDiscard = 2,
}

/// Classifies an opaque draw into its [`OpaqueTbdrTier`] for a target with `samples` MSAA samples.
#[inline]
pub(super) const fn classify_opaque_tbdr_tier(
    solid: bool,
    pipeline: MeshPipelineKey,
    samples: u32,
) -> OpaqueTbdrTier {
    if solid {
        OpaqueTbdrTier::Solid
    } else if pipeline.depth_write && pipeline.covers(samples) {
        OpaqueTbdrTier::AlphaToCoverage
    } else {
        OpaqueTbdrTier::AlphaMaskDiscard
    }
}

/// Maps a fine monotonic view-space depth bucket ([`super::pipeline_key::quantized_front_to_back_depth`],
/// `floor(ln(depth + 1) * 64)`) to one of [`COARSE_OPAQUE_DEPTH_BUCKETS`] (`0..=7`) exponential
/// e-folding depth zones (`0..1.7 m`, `1.7..6.4 m`, `6.4..19.1 m`, `19.1..53.6 m`, `53.6..147 m`,
/// `147..402 m`, `402..1095 m`, `1095 m+`).
#[inline]
pub(super) const fn coarse_opaque_depth_bucket(fine_depth_bucket: u16) -> u8 {
    let zone = fine_depth_bucket >> 6;
    if zone >= (COARSE_OPAQUE_DEPTH_BUCKETS - 1) as u16 {
        COARSE_OPAQUE_DEPTH_BUCKETS - 1
    } else {
        zone as u8
    }
}

/// Conservative union of two optional world-space [`Aabb`]s: returns `None` if either operand has
/// unknown/unbounded bounds so unbounded draws are never falsely occlusion-culled.
#[inline]
pub(super) fn union_opt_aabb(a: Option<Aabb>, b: Option<Aabb>) -> Option<Aabb> {
    match (a, b) {
        (Some(x), Some(y)) => Some(Aabb::new(x.min.min(y.min), x.max.max(y.max))),
        _ => None,
    }
}

/// How an opaque [`MeshDraw`] submits its indexed draw command to the GPU.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(super) enum GpuIndirectKind {
    /// Direct CPU-encoded `draw_indexed(0..index_count, 0, range)`.
    #[default]
    Direct,
    /// Per-instance GPU frustum + two-phase Hi-Z compacted indirect draw for a retained
    /// [`relic_core::InstancedMesh`] or [`relic_core::BatchedMesh`] part.
    #[cfg_attr(
        not(feature = "compute"),
        expect(dead_code, reason = "constructed when `compute` is enabled")
    )]
    RetainedCompacted,
    /// Per-instance GPU two-phase Hi-Z compacted indirect draw for a large non-retained
    /// auto-instanced opaque batch (`slot` in `GpuInstanceCuller`'s auto-batch pool).
    #[cfg(feature = "compute")]
    AutoBatchCompacted(u32),
    /// Whole-draw GPU two-phase Hi-Z indirect draw writing `instance_count = 0 | N` into shared
    /// `DrawIndexedIndirectArgs` slot `u32` (binding `instance_buf.slice(start_bytes..end_bytes)`
    /// with `first_instance = 0`, requiring only `wgpu::Features::empty()`).
    #[cfg(feature = "compute")]
    WholeDrawIndirect(u32),
}

/// Configuration for GPU-driven compute frustum and two-phase hierarchical-Z (`Hi-Z`) indirect
/// occlusion culling on [`Renderer`] (`--features compute`, `wgpu::Features::empty()`).
///
/// Always available on all Cargo feature combinations; on builds without `--features compute` or
/// adapters without baseline WebGPU compute support, [`Renderer`] gracefully falls back to SIMD
/// CPU frustum culling.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuOcclusionConfig {
    /// Master toggle for GPU-driven compute frustum and Hi-Z indirect culling (default `true`).
    pub enabled: bool,
    /// Whether non-retained opaque mesh batches (`Scene::meshes`, `Scene::lods`, and multi-LOD
    /// `InstancedMesh` tiers) automatically participate in two-phase GPU Hi-Z indirect occlusion
    /// culling (default `true`).
    pub cull_opaque_batches: bool,
    /// Minimum eligible non-retained opaque draw calls required before constructing a full-screen
    /// `HiZPyramid` when no `InstancedMesh` or `BatchedMesh` is already active in the view
    /// (default `24`).
    pub min_opaque_draws: u32,
    /// Minimum total triangles across eligible non-retained opaque draws required before
    /// constructing a full-screen `HiZPyramid` when no `InstancedMesh` or `BatchedMesh` is already
    /// active in the view (default `64_000`).
    pub min_opaque_triangles: u64,
    /// Minimum instance count on a single non-retained opaque `MeshDraw` to promote it to
    /// per-instance GPU Hi-Z compaction rather than whole-draw 8-corner AABB culling (default `64`).
    pub min_auto_batch_instances: u32,
    /// Minimum total triangles (`instances * mesh_triangles`) on a single non-retained opaque
    /// `MeshDraw` to promote it to per-instance GPU Hi-Z compaction (default `200_000`).
    pub min_auto_batch_triangles: u64,
}

impl Default for GpuOcclusionConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            cull_opaque_batches: true,
            min_opaque_draws: 24,
            min_opaque_triangles: 64_000,
            min_auto_batch_instances: 64,
            min_auto_batch_triangles: 200_000,
        }
    }
}

impl GpuOcclusionConfig {
    /// Default automatic GPU frustum + two-phase Hi-Z occlusion-culling configuration.
    #[inline]
    pub const fn new() -> Self {
        Self {
            enabled: true,
            cull_opaque_batches: true,
            min_opaque_draws: 24,
            min_opaque_triangles: 64_000,
            min_auto_batch_instances: 64,
            min_auto_batch_triangles: 200_000,
        }
    }

    /// Aggressive GPU Hi-Z occlusion-culling preset testing every eligible opaque draw and
    /// auto-instanced batch (`>= 16` instances) regardless of triangle count.
    #[inline]
    pub const fn aggressive() -> Self {
        Self {
            enabled: true,
            cull_opaque_batches: true,
            min_opaque_draws: 1,
            min_opaque_triangles: 0,
            min_auto_batch_instances: 16,
            min_auto_batch_triangles: 0,
        }
    }

    /// Enables or disables GPU-driven indirect culling.
    #[inline]
    #[must_use]
    pub const fn with_enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }

    /// Enables or disables two-phase GPU Hi-Z occlusion culling for non-retained opaque batches.
    #[inline]
    #[must_use]
    pub const fn with_cull_opaque_batches(mut self, cull_opaque_batches: bool) -> Self {
        self.cull_opaque_batches = cull_opaque_batches;
        self
    }

    /// Sets [`Self::min_opaque_draws`].
    #[inline]
    #[must_use]
    pub const fn with_min_opaque_draws(mut self, min_opaque_draws: u32) -> Self {
        self.min_opaque_draws = min_opaque_draws;
        self
    }

    /// Sets [`Self::min_opaque_triangles`].
    #[inline]
    #[must_use]
    pub const fn with_min_opaque_triangles(mut self, min_opaque_triangles: u64) -> Self {
        self.min_opaque_triangles = min_opaque_triangles;
        self
    }

    /// Sets [`Self::min_auto_batch_instances`].
    #[inline]
    #[must_use]
    pub const fn with_min_auto_batch_instances(mut self, min_auto_batch_instances: u32) -> Self {
        self.min_auto_batch_instances = if min_auto_batch_instances == 0 {
            1
        } else {
            min_auto_batch_instances
        };
        self
    }

    /// Sets [`Self::min_auto_batch_triangles`].
    #[inline]
    #[must_use]
    pub const fn with_min_auto_batch_triangles(mut self, min_auto_batch_triangles: u64) -> Self {
        self.min_auto_batch_triangles = min_auto_batch_triangles;
        self
    }
}

/// Diagnostic GPU indirect draw and instance occlusion-culling telemetry read back on demand via
/// `Renderer::read_gpu_occlusion_stats` (requires `--features compute`; normal rendering performs
/// zero CPU readbacks).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GpuOcclusionStats {
    /// Total GPU-indirect opaque draw commands submitted to compute culling this frame.
    pub submitted_draws: u32,
    /// Whole-draw or batch commands with `early_instances > 0` in Phase 1.
    pub early_visible_draws: u32,
    /// Disoccluded whole-draw or batch commands caught and drawn in Phase 2.
    pub late_disoccluded_draws: u32,
    /// Whole-draw or batch commands completely skipped (`instance_count == 0` in both phases).
    pub culled_draws: u32,
    /// Total candidate instances submitted across all GPU-culled batches and draws this frame.
    pub submitted_instances: u32,
    /// Surviving instances drawn in Phase 1.
    pub early_visible_instances: u32,
    /// Newly disoccluded instances caught and drawn in Phase 2.
    pub late_disoccluded_instances: u32,
    /// Instances rejected by GPU frustum or Hi-Z occlusion culling this frame.
    pub culled_instances: u32,
}

/// Bit 31 tag distinguishing `scratch.opaque` indices from `scratch.opaque_cached` indices.
const OPAQUE_UNCACHED_TAG: u32 = 0x8000_0000;

/// Stable 2-pass 11-bit LSD counting sort (`O(N)`) when all keys share bits `22..64`.
fn radix_sort_22bit(items: &mut [(u64, u32)], alt: &mut Vec<(u64, u32)>) {
    const RADIX_BITS: usize = 11;
    const BUCKETS: usize = 1 << RADIX_BITS;
    const MASK: usize = BUCKETS - 1;

    let len = items.len();
    alt.resize(len, (0, 0));

    let mut counts0 = [0_u32; BUCKETS];
    let mut counts1 = [0_u32; BUCKETS];
    for &(k, _) in items.iter() {
        let low = k as usize;
        counts0[low & MASK] += 1;
        counts1[(low >> RADIX_BITS) & MASK] += 1;
    }

    let mut sum0 = 0_u32;
    let mut sum1 = 0_u32;
    for b in 0..BUCKETS {
        let c0 = counts0[b];
        counts0[b] = sum0;
        sum0 += c0;

        let c1 = counts1[b];
        counts1[b] = sum1;
        sum1 += c1;
    }

    for &pair in items.iter() {
        let b0 = (pair.0 as usize) & MASK;
        let dst = counts0[b0] as usize;
        counts0[b0] = dst as u32 + 1;
        alt[dst] = pair;
    }

    for &pair in alt.iter() {
        let b1 = ((pair.0 as usize) >> RADIX_BITS) & MASK;
        let dst = counts1[b1] as usize;
        counts1[b1] = dst as u32 + 1;
        items[dst] = pair;
    }
}

/// Canonical TBDR-aware opaque sort key for an already-coalesced [`MeshDraw`].
#[inline]
pub(super) const fn opaque_draw_sort_key(
    draw: &MeshDraw,
) -> (OpaqueTbdrTier, u8, u16, MatTexId, u16, BatchId, u32) {
    (
        draw.tbdr_tier,
        draw.coarse_depth_bucket,
        draw.pipeline_bucket,
        draw.tex,
        draw.depth_bucket,
        draw.batch_id,
        draw.range.start,
    )
}

/// What consecutive cached meshes of one geometry and material slot have in common, so that only
/// their placement is prepared one by one.
struct OpaqueRun {
    slots: (u32, u32),
    /// The draw of a single such mesh, without its range, depth and bounds.
    draw: MeshDraw,
    res: CachedResolvedMat,
    cutout: Option<(MatTexId, bool)>,
    /// Whether the last draw is of this run, and extends to the next instance.
    drawn: bool,
}

impl OpaqueRun {
    fn new(slots: (u32, u32), geo: &CachedGeoSlot, res: CachedResolvedMat, samples: u32) -> Self {
        Self {
            slots,
            draw: MeshDraw {
                batch_id: geo.view_batch.0,
                key: geo.raw_key,
                range: 0..0,
                pipeline: res.pipeline,
                profile: res.profile,
                pipeline_bucket: res.pipeline_bucket,
                tex: res.tex,
                tbdr_tier: classify_opaque_tbdr_tier(res.solid, res.pipeline, samples),
                coarse_depth_bucket: 0,
                depth_bucket: 0,
                solid: res.solid,
                world_aabb: None,
                gpu_indirect: GpuIndirectKind::Direct,
            },
            res,
            cutout: res
                .alpha_masked
                .then_some((res.tex, res.pipeline.double_sided)),
            drawn: false,
        }
    }
}

impl Renderer {
    /// Whether at least one `OpaqueTbdrTier::Solid` draw is queued for the prepared view (`O(1)`).
    #[inline]
    pub(super) const fn has_solid_opaque_draws(&self) -> bool {
        self.solid_opaque_count > 0
    }

    /// Contiguous slice of purely solid (`discard`-free, non-`alpha_to_coverage`) opaque draws.
    #[inline]
    pub(super) fn solid_opaque_draws(&self) -> &[MeshDraw] {
        &self.opaque_draws[..self.solid_opaque_count]
    }

    /// Contiguous slice of non-solid opaque draws (`AlphaToCoverage` strictly ahead of
    /// `AlphaMaskDiscard`).
    #[inline]
    pub(super) fn nonsolid_opaque_draws(&self) -> &[MeshDraw] {
        &self.opaque_draws[self.solid_opaque_count..]
    }

    /// Assigns contiguous per-batch instance ranges for `scratch.opaque` (preserving 100% static
    /// auto-instancing across identical `(tbdr_tier, pipeline_bucket, tex, batch_order)` items
    /// while ordering instances front-to-back within each batch), then sorts and partitions
    /// [`Self::opaque_draws`] by [`opaque_draw_sort_key`].
    pub(super) fn assign_and_sort_opaque_draws(
        &mut self,
        scratch: &mut PrepareScratch,
        collect_shadow_casters: bool,
    ) {
        let first_draw = self.opaque_draws.len();
        let first_outline = self.outline_mesh_draws.len();
        if self.carry_opaque_assignment(scratch)
            || (scratch.opaque.is_empty() && scratch.opaque_cached.is_empty())
        {
            self.opaque_draws.sort_unstable_by_key(opaque_draw_sort_key);
            self.solid_opaque_count = self
                .opaque_draws
                .partition_point(|d| d.tbdr_tier == OpaqueTbdrTier::Solid);
            self.coverage_opaque_end = self
                .opaque_draws
                .partition_point(|d| d.tbdr_tier <= OpaqueTbdrTier::AlphaToCoverage);
            return;
        }
        let samples = self.formats.samples;
        let all_untextured = !scratch.has_textured_opaque;
        let total_items = scratch.opaque_cached.len() + scratch.opaque.len();
        if all_untextured {
            scratch.opaque_order_fast.clear();
            scratch.opaque_order_fast.reserve(total_items);
            let mut first_key: Option<u64> = None;
            let mut or_diff = 0_u64;
            {
                let entries = &scratch.mesh_cache.entries;
                let mat_slots = &scratch.mesh_cache.mat_slots;
                for (i, cref) in scratch.opaque_cached.iter().enumerate() {
                    let meta = entries[cref.entry_idx as usize];
                    let Some(res) = mat_slots[meta.mat_slot as usize].resolved else {
                        continue;
                    };
                    let tier = classify_opaque_tbdr_tier(res.solid, res.pipeline, samples) as u64;
                    let batch_tail = ((u64::from(cref.batch_order) & 0x03ff_ffff) << 19)
                        | (u64::from(res.solid) << 18)
                        | (u64::from(res.pipeline.alpha_to_coverage) << 17)
                        | (u64::from(!meta.cast_shadow()) << 16)
                        | u64::from(cref.depth_bucket);
                    let key = (tier << 62)
                        | ((u64::from(res.pipeline_bucket) & 0x7fff) << 45)
                        | batch_tail;
                    let fk = *first_key.get_or_insert(key);
                    or_diff |= key ^ fk;
                    scratch.opaque_order_fast.push((key, i as u32));
                }
            }
            for (i, item) in scratch.opaque.iter().enumerate() {
                let tier = classify_opaque_tbdr_tier(item.solid, item.pipeline, samples) as u64;
                let batch_tail = ((item.batch_order as u64 & 0x03ff_ffff) << 19)
                    | (u64::from(item.solid) << 18)
                    | (u64::from(item.pipeline.alpha_to_coverage) << 17)
                    | (u64::from(!item.cast_shadow) << 16)
                    | u64::from(item.depth_bucket);
                let key =
                    (tier << 62) | ((u64::from(item.pipeline_bucket) & 0x7fff) << 45) | batch_tail;
                let fk = *first_key.get_or_insert(key);
                or_diff |= key ^ fk;
                scratch
                    .opaque_order_fast
                    .push((key, (i as u32) | OPAQUE_UNCACHED_TAG));
            }
            if scratch.opaque_order_fast.len() >= 128 && (or_diff >> 22) == 0 {
                radix_sort_22bit(
                    &mut scratch.opaque_order_fast,
                    &mut scratch.opaque_order_fast_alt,
                );
            } else {
                scratch.opaque_order_fast.sort_unstable_by_key(|&(k, _)| k);
            }
        } else {
            scratch.opaque_order_tex.clear();
            scratch.opaque_order_tex.reserve(total_items);
            {
                let entries = &scratch.mesh_cache.entries;
                let mat_slots = &scratch.mesh_cache.mat_slots;
                for (i, cref) in scratch.opaque_cached.iter().enumerate() {
                    let meta = entries[cref.entry_idx as usize];
                    let Some(res) = mat_slots[meta.mat_slot as usize].resolved else {
                        continue;
                    };
                    let tier = classify_opaque_tbdr_tier(res.solid, res.pipeline, samples) as u64;
                    let hi = (tier << 48)
                        | (u64::from(res.pipeline_bucket) << 32)
                        | u64::from(res.tex.raw());
                    let lo = ((u64::from(cref.batch_order) & 0x1fff_ffff) << 19)
                        | (u64::from(res.solid) << 18)
                        | (u64::from(res.pipeline.alpha_to_coverage) << 17)
                        | (u64::from(!meta.cast_shadow()) << 16)
                        | u64::from(cref.depth_bucket);
                    scratch.opaque_order_tex.push((hi, lo, i as u32));
                }
            }
            for (i, item) in scratch.opaque.iter().enumerate() {
                let tier = classify_opaque_tbdr_tier(item.solid, item.pipeline, samples) as u64;
                let hi = (tier << 48)
                    | (u64::from(item.pipeline_bucket) << 32)
                    | u64::from(item.tex.raw());
                let lo = ((item.batch_order as u64 & 0x1fff_ffff) << 19)
                    | (u64::from(item.solid) << 18)
                    | (u64::from(item.pipeline.alpha_to_coverage) << 17)
                    | (u64::from(!item.cast_shadow) << 16)
                    | u64::from(item.depth_bucket);
                scratch
                    .opaque_order_tex
                    .push((hi, lo, (i as u32) | OPAQUE_UNCACHED_TAG));
            }
            scratch
                .opaque_order_tex
                .sort_unstable_by_key(|&(hi, lo, _)| (hi, lo));
        }

        {
            let batches = &mut self.batches;
            let motion = &mut self.motion;
            let track_motion = motion.is_enabled();
            let outline_mesh_draws = &mut self.outline_mesh_draws;
            let opaque_draws = &mut self.opaque_draws;
            let graph_worlds = &scratch.mesh_cache.graph_worlds;
            let mut run: Option<OpaqueRun> = None;
            let mut active_id: Option<BatchId> = None;
            let mut active_batch: Option<&mut GeoBatch> = None;
            let count = if all_untextured {
                scratch.opaque_order_fast.len()
            } else {
                scratch.opaque_order_tex.len()
            };
            for ord in 0..count {
                let tagged = if all_untextured {
                    scratch.opaque_order_fast[ord].1
                } else {
                    scratch.opaque_order_tex[ord].2
                };
                if (tagged & OPAQUE_UNCACHED_TAG) == 0 {
                    let cref = scratch.opaque_cached[tagged as usize];
                    let ei = cref.entry_idx as usize;
                    let meta = scratch.mesh_cache.entries[ei];
                    let slots = (meta.geo_slot, meta.mat_slot);
                    let run = match &mut run {
                        Some(run) if run.slots == slots => run,
                        _ => {
                            let geo = &scratch.mesh_cache.geo_slots[meta.geo_slot as usize];
                            let Some(res) =
                                scratch.mesh_cache.mat_slots[meta.mat_slot as usize].resolved
                            else {
                                continue;
                            };
                            run.insert(OpaqueRun::new(slots, geo, res, samples))
                        }
                    };
                    let batch_id = run.draw.batch_id;
                    if active_id != Some(batch_id) {
                        active_id = Some(batch_id);
                        active_batch = batches.get_id_mut(batch_id);
                    }
                    let Some(batch) = active_batch.as_deref_mut() else {
                        continue;
                    };
                    let start = batch.instances.len() as u32;
                    let pos = graph_worlds
                        .get(meta.node.index())
                        .map_or([0.0; 3], |w| w.w_axis.truncate().to_array());
                    let inst =
                        materialize_cached_instance(&run.res, pos, &scratch.mesh_cache.trs[ei]);
                    batch.instances.push(inst);
                    if track_motion {
                        motion.record(run.draw.key, start, meta.node, &inst);
                    }
                    if cref.outlined {
                        Self::push_outline_mesh_draw(outline_mesh_draws, batch_id, start);
                    }
                    let bounded = meta.is_frustum_culled();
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
                    if collect_shadow_casters && meta.cast_shadow() {
                        scratch.visible_casters.push(VisibleCaster {
                            batch_id,
                            batch_order: cref.batch_order,
                            inst_idx: start,
                            cutout: run.cutout,
                            bounded,
                            center,
                            half,
                        });
                    }
                    let item_bounds = bounded.then(|| Aabb::new(center - half, center + half));
                    match opaque_draws.last_mut() {
                        Some(last)
                            if run.drawn
                                || (!last.is_gpu_indirect()
                                    && last.range.end == start
                                    && last.batch_id == batch_id
                                    && last.pipeline == run.draw.pipeline
                                    && last.profile == run.draw.profile
                                    && last.tex == run.draw.tex
                                    && last.tbdr_tier == run.draw.tbdr_tier
                                    && last.solid == run.draw.solid) =>
                        {
                            last.range.end = start + 1;
                            if cref.depth_bucket < last.depth_bucket {
                                last.depth_bucket = cref.depth_bucket;
                                last.coarse_depth_bucket =
                                    coarse_opaque_depth_bucket(cref.depth_bucket);
                            }
                            last.world_aabb = union_opt_aabb(last.world_aabb, item_bounds);
                        }
                        _ => opaque_draws.push(MeshDraw {
                            range: start..start + 1,
                            coarse_depth_bucket: coarse_opaque_depth_bucket(cref.depth_bucket),
                            depth_bucket: cref.depth_bucket,
                            world_aabb: item_bounds,
                            ..run.draw.clone()
                        }),
                    }
                    run.drawn = true;
                    continue;
                }

                run = None;
                let idx = (tagged & !OPAQUE_UNCACHED_TAG) as usize;
                let item = &scratch.opaque[idx];
                if active_id != Some(item.batch_id) {
                    active_id = Some(item.batch_id);
                    active_batch = batches.get_id_mut(item.batch_id);
                }
                let Some(batch) = active_batch.as_deref_mut() else {
                    continue;
                };
                let start = batch.instances.len() as u32;
                batch.instances.push(item.instance);
                if track_motion {
                    motion.record(item.key, start, item.node, &item.instance);
                }
                if item.outlined {
                    Self::push_outline_mesh_draw(outline_mesh_draws, item.batch_id, start);
                }
                if collect_shadow_casters && item.cast_shadow {
                    let (bounded, center, half) = match item.world_aabb {
                        Some(wb) if item.frustum_culled => {
                            (true, (wb.min + wb.max) * 0.5, (wb.max - wb.min) * 0.5)
                        }
                        _ => (false, Vec3::ZERO, Vec3::ZERO),
                    };
                    scratch.visible_casters.push(VisibleCaster {
                        batch_id: item.batch_id,
                        batch_order: item.batch_order as u32,
                        inst_idx: start,
                        cutout: item
                            .alpha_masked
                            .then_some((item.tex, item.pipeline.double_sided)),
                        bounded,
                        center,
                        half,
                    });
                }
                let tbdr_tier = classify_opaque_tbdr_tier(item.solid, item.pipeline, samples);
                let item_bounds = if item.frustum_culled {
                    item.world_aabb
                } else {
                    None
                };
                match opaque_draws.last_mut() {
                    Some(last)
                        if !last.is_gpu_indirect()
                            && last.range.end == start
                            && last.batch_id == item.batch_id
                            && last.pipeline == item.pipeline
                            && last.profile == item.profile
                            && last.tex == item.tex
                            && last.tbdr_tier == tbdr_tier
                            && last.solid == item.solid =>
                    {
                        last.range.end = start + 1;
                        last.depth_bucket = last.depth_bucket.min(item.depth_bucket);
                        last.coarse_depth_bucket = coarse_opaque_depth_bucket(last.depth_bucket);
                        last.world_aabb = union_opt_aabb(last.world_aabb, item_bounds);
                    }
                    _ => opaque_draws.push(MeshDraw {
                        batch_id: item.batch_id,
                        key: item.key,
                        range: start..start + 1,
                        pipeline: item.pipeline,
                        profile: item.profile,
                        pipeline_bucket: item.pipeline_bucket,
                        tex: item.tex,
                        tbdr_tier,
                        coarse_depth_bucket: coarse_opaque_depth_bucket(item.depth_bucket),
                        depth_bucket: item.depth_bucket,
                        solid: item.solid,
                        world_aabb: item_bounds,
                        gpu_indirect: GpuIndirectKind::Direct,
                    }),
                }
            }
        }

        self.record_opaque_assignment(first_draw, first_outline, scratch);
        self.opaque_draws.sort_unstable_by_key(opaque_draw_sort_key);
        self.solid_opaque_count = self
            .opaque_draws
            .partition_point(|d| d.tbdr_tier == OpaqueTbdrTier::Solid);
        self.coverage_opaque_end = self
            .opaque_draws
            .partition_point(|d| d.tbdr_tier <= OpaqueTbdrTier::AlphaToCoverage);
    }
}

#[cfg(test)]
mod tests {
    use glam::Vec3;
    use relic_core::{
        BoxGeometry, CylinderGeometry, DirectionalLight, Lod, Mesh, PerspectiveCamera, Scene,
        SphereGeometry, StandardMaterial, Texture2D, TorusGeometry,
    };

    use super::*;
    use crate::renderer::pipeline_key::quantized_front_to_back_depth;
    use crate::{GpuContext, OffscreenTarget, TargetFormats};

    #[test]
    fn radix_sort_22bit_matches_stable_std_sort() {
        let hi_prefix = 0x55aa_0000_0000_0000_u64;
        let mut items: Vec<(u64, u32)> = (0..1_024_u32)
            .map(|i| {
                let h = relic_core::math::hash(i as i32, 7);
                let low22 = ((h * ((1_u32 << 22) as f32)) as u64) & 0x003f_ffff;
                (hi_prefix | low22, i)
            })
            .collect();
        let mut expected = items.clone();
        expected.sort_by_key(|&(k, _)| k);

        let mut alt = Vec::new();
        radix_sort_22bit(&mut items, &mut alt);
        assert_eq!(items, expected);
    }

    #[test]
    fn coarse_depth_buckets_are_monotonic_and_bounded() {
        assert_eq!(coarse_opaque_depth_bucket(0), 0);
        let mut prev = 0_u8;
        for d_m in [
            0.0_f32, 0.5, 1.5, 3.0, 8.0, 22.0, 60.0, 180.0, 500.0, 2500.0,
        ] {
            let fine = quantized_front_to_back_depth(d_m);
            let coarse = coarse_opaque_depth_bucket(fine);
            assert!(coarse >= prev, "depth {d_m}: {coarse} < {prev}");
            assert!(coarse < COARSE_OPAQUE_DEPTH_BUCKETS);
            prev = coarse;
        }
        assert_eq!(prev, COARSE_OPAQUE_DEPTH_BUCKETS - 1);
    }

    #[test]
    fn tbdr_tiers_strictly_partition_solid_before_coverage_before_discard_and_keep_bundles_stable()
    {
        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let formats = TargetFormats {
            samples: 4,
            ..TargetFormats::default()
        };
        let mut scene = Scene::new()
            .with_directional_light(DirectionalLight::new(Vec3::new(-0.3, 0.9, 0.4), 1.5));
        let tex_a = scene.add_texture(Texture2D::solid_rgba8([220, 80, 80, 255], true));
        let tex_b = scene.add_texture(Texture2D::solid_rgba8([80, 180, 220, 255], true));

        // 1. Add a near hard-discard alpha-cutout mesh FIRST (`z = -1.5`, closest to eye at `z = +4`).
        scene.add_mesh(
            Mesh::new(
                BoxGeometry::cube(0.8),
                StandardMaterial::default()
                    .with_albedo_map(tex_a)
                    .with_alpha_cutoff(0.5),
            )
            .with_xyz(-1.2, 0.0, -1.5),
        );
        // 2. Add a near `alpha_to_coverage` cutout mesh (`z = -1.8`).
        scene.add_mesh(
            Mesh::new(
                SphereGeometry::new(0.5, 16),
                StandardMaterial::default()
                    .with_albedo_map(tex_b)
                    .with_alpha_cutoff(0.5)
                    .with_alpha_to_coverage(true),
            )
            .with_xyz(1.2, 0.0, -1.8),
        );
        // 3. Add a cross-fading dithered LOD (`discard`, `z = -5.5`).
        scene.add_lod(
            Lod::new(StandardMaterial::gold())
                .add_level(0.0, SphereGeometry::new(0.5, 16))
                .add_level(9.5, BoxGeometry::cube(0.8))
                .with_cross_fade(0.5)
                .with_xyz(0.0, 1.2, -5.5),
        );
        // 4. Add far and near SOLID meshes out of order (`z = -35.0`, `-11.0`, `-10.0`, `-1.2`).
        scene.add_mesh(
            Mesh::new(
                CylinderGeometry::uniform(0.5, 1.2, 16),
                StandardMaterial::default().with_albedo_map(tex_a),
            )
            .with_xyz(-0.8, 0.0, -35.0),
        );
        scene.add_mesh(
            Mesh::new(
                TorusGeometry::new(0.45, 0.15, 12, 24),
                StandardMaterial::default().with_albedo_map(tex_b),
            )
            .with_xyz(0.8, 0.0, -11.0),
        );
        scene.add_mesh(
            Mesh::new(
                SphereGeometry::new(0.55, 16),
                StandardMaterial::default().with_albedo_map(tex_a),
            )
            .with_xyz(-0.4, 0.0, -10.0),
        );
        scene.add_mesh(
            Mesh::new(
                BoxGeometry::new(2.0, 2.0, 0.5),
                StandardMaterial::clearcoat_paint(0xaa3322, 0.3, 0.06),
            )
            .with_xyz(0.0, 0.0, -1.2),
        );

        let cam_at = |z_eye: f32| {
            PerspectiveCamera::new(0.75, 16.0 / 9.0, 0.1, 150.0)
                .look_at(Vec3::new(0.0, 0.5, z_eye), Vec3::new(0.0, 0.5, -20.0))
                .into_camera()
        };
        let mut renderer = Renderer::new(&gpu.device, formats);
        renderer.prepare(&gpu.device, &gpu.queue, &scene, &cam_at(4.0));

        assert_eq!(
            renderer.solid_opaque_draws().len(),
            4,
            "all 4 solid draws must occupy prefix [0..solid_opaque_count]"
        );
        assert!(renderer.solid_opaque_draws().iter().all(|d| d.solid));
        assert!(renderer.nonsolid_opaque_draws().iter().all(|d| !d.solid));

        // Verify strict monotonic TBDR sort key across all opaque draws:
        // Solid (coarse front-to-back) -> AlphaToCoverage -> AlphaMaskDiscard.
        for pair in renderer.opaque_draws.windows(2) {
            assert!(
                opaque_draw_sort_key(&pair[0]) <= opaque_draw_sort_key(&pair[1]),
                "TBDR opaque order violated: {:?} > {:?}",
                opaque_draw_sort_key(&pair[0]),
                opaque_draw_sort_key(&pair[1]),
            );
        }
        // Even though the near foreground solid wall is CoatedSurface (higher pipeline_bucket),
        // coarse depth bucketing places it ahead of the distant LeanTextured solid cylinder!
        assert!(
            renderer.solid_opaque_draws()[0].coarse_depth_bucket
                < renderer.solid_opaque_draws()[3].coarse_depth_bucket
        );
        // AlphaToCoverage sits strictly between Solid and AlphaMaskDiscard.
        assert_eq!(
            renderer.nonsolid_opaque_draws()[0].tbdr_tier,
            OpaqueTbdrTier::AlphaToCoverage
        );
        assert_eq!(
            renderer.nonsolid_opaque_draws().last().map(|d| d.tbdr_tier),
            Some(OpaqueTbdrTier::AlphaMaskDiscard)
        );

        // Verify RenderBundle cache stays stable across gentle camera drift within coarse zones.
        let target = OffscreenTarget::new(&gpu.device, 64, 64, formats);
        renderer.render(&gpu.device, &gpu.queue, &scene, &cam_at(4.0), &target);
        renderer.render(&gpu.device, &gpu.queue, &scene, &cam_at(4.08), &target);
        assert_eq!(
            renderer.stats().render_bundle_replays,
            1,
            "coarse depth buckets must keep RenderBundle replay stable under gentle camera motion"
        );
    }
}
