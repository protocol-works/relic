//! Zero-allocation-at-rest performance, GPU pass timeline, CPU phase, and [`FrameTrace`] stall
//! snapshots ([`SlotPerfSnapshot`]) for 3D viewport slots.

use std::fmt;

use relic::prelude::{
    CpuFrameTimings, EmbeddedViewport, GpuTimingDetail, GpuTimings, RenderStats,
    supports_gpu_timings, wgpu,
};
pub use relic::render::{FrameTrace, PERF_TRACE_ENABLED, TraceCategory, TraceEvent};

/// Maximum number of top slowest GPU passes stored inline inside [`SlotPerfSnapshot`].
pub const MAX_PERF_TOP_PASSES: usize = 10;

/// Maximum byte capacity of an [`InlineLabel`] UTF-8 stall tag.
pub const INLINE_LABEL_CAPACITY: usize = 64;

/// Explicit GPU timestamp-query operating mode for a 3D viewport slot.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum GpuTimingMode {
    /// Per-pass GPU timestamp queries are disabled (or unsupported on the active adapter).
    #[default]
    Off,
    /// Compact stage-level GPU timings ([`GpuTimingDetail::Coarse`]).
    Coarse,
    /// Fine-grained sub-pass GPU timings ([`GpuTimingDetail::Detailed`]).
    Detailed,
}

impl GpuTimingMode {
    /// Constructs a [`GpuTimingMode`] from an enabled state and [`GpuTimingDetail`].
    #[inline]
    pub const fn from_detail(enabled: bool, detail: GpuTimingDetail) -> Self {
        if !enabled {
            Self::Off
        } else {
            match detail {
                GpuTimingDetail::Coarse => Self::Coarse,
                GpuTimingDetail::Detailed => Self::Detailed,
            }
        }
    }

    /// Returns `true` when GPU timestamp queries are active (`Coarse` or `Detailed`).
    #[inline]
    pub const fn is_enabled(self) -> bool {
        !matches!(self, Self::Off)
    }

    /// Returns `true` when [`Self::Detailed`] sub-pass granularity is active.
    #[inline]
    pub const fn is_detailed(self) -> bool {
        matches!(self, Self::Detailed)
    }

    /// Underlying [`GpuTimingDetail`] when enabled, or `None` when [`Self::Off`].
    #[inline]
    pub const fn detail(self) -> Option<GpuTimingDetail> {
        match self {
            Self::Off => None,
            Self::Coarse => Some(GpuTimingDetail::Coarse),
            Self::Detailed => Some(GpuTimingDetail::Detailed),
        }
    }

    /// Toggles between [`Self::Coarse`] and [`Self::Detailed`] (promoting [`Self::Off`] to
    /// [`Self::Detailed`]).
    #[inline]
    #[must_use]
    pub const fn toggled_detail(self) -> Self {
        match self {
            Self::Off | Self::Coarse => Self::Detailed,
            Self::Detailed => Self::Coarse,
        }
    }

    /// Human-readable short mode label (`"Off"`, `"Coarse"`, or `"Detailed"`).
    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::Coarse => "Coarse",
            Self::Detailed => "Detailed",
        }
    }
}

/// High-level GPU pipeline bucket used to color-code and stack [`GpuTimings`] passes in a live
/// flamegraph / timeline bar.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum GpuPassBucket {
    /// Shadow-atlas, virtual shadow map, cloud shadow, and contact shadow passes.
    Shadows,
    /// GPU culling, depth prepass, main opaque geometry, ReSTIR DI, offscreen views, and sky LUTs.
    #[default]
    Opaque,
    /// Screen-space transmission, spectral caustics, water, sorted transparent geometry, and rain.
    Transparent,
    /// Screen-space & volumetric lighting: SSAO, VBGI, SSR, light shafts, fog, clouds, DDGI, SSS.
    SsrVbgiShafts,
    /// Temporal & spatial anti-aliasing and upscaling: TAA, reactive/motion masks, SMAA, SGSR.
    Taa,
    /// Final HDR/LDR post-FX: dual-filter bloom, tone mapping, bokeh DoF, lens flare, outlines.
    BloomTonemap,
}

impl GpuPassBucket {
    /// All six timeline buckets in canonical frame-execution order.
    pub const ALL: [Self; 6] = [
        Self::Shadows,
        Self::Opaque,
        Self::Transparent,
        Self::SsrVbgiShafts,
        Self::Taa,
        Self::BloomTonemap,
    ];

    /// Dense `0..6` index into [`SlotPerfSnapshot::gpu_buckets_ms`].
    #[inline]
    pub const fn index(self) -> usize {
        match self {
            Self::Shadows => 0,
            Self::Opaque => 1,
            Self::Transparent => 2,
            Self::SsrVbgiShafts => 3,
            Self::Taa => 4,
            Self::BloomTonemap => 5,
        }
    }

    /// Descriptive HUD label for this pass bucket.
    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Shadows => "Shadows",
            Self::Opaque => "Opaque",
            Self::Transparent => "Transparent",
            Self::SsrVbgiShafts => "SSR/VBGI/Shafts",
            Self::Taa => "TAA",
            Self::BloomTonemap => "Bloom/Tonemap",
        }
    }

    /// Compact legend tag for narrow profiler bars.
    #[inline]
    pub const fn short_label(self) -> &'static str {
        match self {
            Self::Shadows => "Shad",
            Self::Opaque => "Opq",
            Self::Transparent => "Trn",
            Self::SsrVbgiShafts => "GI/SSR",
            Self::Taa => "TAA",
            Self::BloomTonemap => "Post",
        }
    }

    /// Suggested 24-bit `0xRRGGBB` sRGB accent color for flamegraph bars and legend dots.
    #[inline]
    pub const fn color_hex(self) -> u32 {
        match self {
            Self::Shadows => 0xf59e0b,
            Self::Opaque => 0x38bdf8,
            Self::Transparent => 0x2dd4bf,
            Self::SsrVbgiShafts => 0xa78bfa,
            Self::Taa => 0x34d399,
            Self::BloomTonemap => 0xfb7185,
        }
    }

    /// Classifies a coarse or detailed Relic [`GpuTimings`] pass name into its timeline bucket.
    pub fn classify(pass_name: &str) -> Self {
        let name = pass_name.trim();
        if name.starts_with("shadow")
            || name.starts_with("vsm")
            || name == "cloud shadow"
            || name == "clouds:shadow"
            || name == "contact shadows"
        {
            Self::Shadows
        } else if name == "scene transparent"
            || name == "scene water"
            || name == "transmission"
            || name == "spectral caustics"
            || name.starts_with("caustics:")
            || name == "rain"
        {
            Self::Transparent
        } else if name == "ssao"
            || name.starts_with("ssao:")
            || name == "vbgi"
            || name.starts_with("vbgi:")
            || name == "ssr"
            || name == "ssr surface"
            || name.starts_with("ssr:")
            || name == "light shafts"
            || name.starts_with("shafts:")
            || name == "froxel fog"
            || name.starts_with("froxel fog:")
            || name == "clouds"
            || name == "dynamic gi"
            || name.starts_with("ddgi:")
            || name == "radiance cascades"
            || name.starts_with("rc:")
            || name == "subsurface"
            || name.starts_with("sss:")
        {
            Self::SsrVbgiShafts
        } else if name == "taa resolve"
            || name.starts_with("taa:")
            || name == "reactive mask"
            || name == "motion vectors"
            || name == "smaa"
            || name.starts_with("smaa:")
            || name == "spatial upscale"
            || name.starts_with("upscale:")
            || name == "fxaa"
        {
            Self::Taa
        } else if name == "bloom"
            || name.starts_with("bloom:")
            || name == "tone map"
            || name == "depth of field"
            || name.starts_with("dof:")
            || name == "lens flare"
            || name.starts_with("lens flare:")
            || name == "outline"
            || name.starts_with("outline:")
            || name == "cinematic"
        {
            Self::BloomTonemap
        } else {
            Self::Opaque
        }
    }
}

/// One timed GPU pass entry in [`SlotPerfSnapshot::top_passes`], sorted descending by `ms`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GpuPassSample {
    /// Engine pass or sub-pass name (`"shadow maps"`, `"scene opaque"`, `"ssr:trace"`, ...).
    pub name: &'static str,
    /// Color-coded timeline bucket for this pass.
    pub bucket: GpuPassBucket,
    /// Elapsed GPU duration in milliseconds (`>= 0.0`).
    pub ms: f32,
}

/// Disjoint CPU frame-phase durations (in microseconds) derived from [`CpuFrameTimings`] so
/// stacked horizontal phase bars (`prepare`, `cull`, `upload`, `encode`) never double-count
/// `cull_us` or `upload_us` inside `prepare_us`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CpuPhaseBreakdown {
    /// Early `Renderer::prepare` setup outside `cull_us + upload_us` (IBL, atmosphere, uniforms).
    pub prepare_us: u64,
    /// Scene traversal, frustum culling, draw sorting, and light/shadow caster culling (`µs`).
    pub cull_us: u64,
    /// Dynamic GPU buffer uploads and GPU-cull / render-bundle preparation (`µs`).
    pub upload_us: u64,
    /// CPU command-buffer recording across shadows, depth prepass, main scene, and post-FX (`µs`).
    pub encode_us: u64,
    /// Sum of the four disjoint phases (`prepare_us + cull_us + upload_us + encode_us`) in `µs`.
    pub total_us: u64,
}

impl CpuPhaseBreakdown {
    /// Partitions `cpu` into four disjoint, non-overlapping phases (`prepare`, `cull`, `upload`,
    /// `encode`).
    #[inline]
    pub const fn from_timings(cpu: CpuFrameTimings) -> Self {
        let sub_us = cpu.cull_us.saturating_add(cpu.upload_us);
        let prepare_us = cpu.prepare_us.saturating_sub(sub_us);
        let total_us = prepare_us
            .saturating_add(cpu.cull_us)
            .saturating_add(cpu.upload_us)
            .saturating_add(cpu.encode_us);
        Self {
            prepare_us,
            cull_us: cpu.cull_us,
            upload_us: cpu.upload_us,
            encode_us: cpu.encode_us,
            total_us,
        }
    }

    /// Disjoint `prepare` setup duration in milliseconds.
    #[inline]
    pub fn prepare_ms(self) -> f32 {
        self.prepare_us as f32 * 1e-3
    }

    /// Disjoint `cull` duration in milliseconds.
    #[inline]
    pub fn cull_ms(self) -> f32 {
        self.cull_us as f32 * 1e-3
    }

    /// Disjoint `upload` duration in milliseconds.
    #[inline]
    pub fn upload_ms(self) -> f32 {
        self.upload_us as f32 * 1e-3
    }

    /// Disjoint `encode` duration in milliseconds.
    #[inline]
    pub fn encode_ms(self) -> f32 {
        self.encode_us as f32 * 1e-3
    }

    /// Total CPU renderer time across all four phases in milliseconds.
    #[inline]
    pub fn total_ms(self) -> f32 {
        self.total_us as f32 * 1e-3
    }
}

/// Fixed-capacity stack UTF-8 buffer (`64` bytes) keeping [`StallSummary`] and
/// [`SlotPerfSnapshot`] `Copy` with zero heap allocation.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct InlineLabel {
    bytes: [u8; INLINE_LABEL_CAPACITY],
    len: u8,
}

impl Default for InlineLabel {
    #[inline]
    fn default() -> Self {
        Self::empty()
    }
}

impl InlineLabel {
    /// Creates an empty inline label.
    #[inline]
    pub const fn empty() -> Self {
        Self {
            bytes: [0; INLINE_LABEL_CAPACITY],
            len: 0,
        }
    }

    /// Copies up to [`INLINE_LABEL_CAPACITY`] bytes from `s`, truncating cleanly on a UTF-8
    /// character boundary.
    pub fn from_str_trunc(s: &str) -> Self {
        let mut end = s.len().min(INLINE_LABEL_CAPACITY);
        while end > 0 && !s.is_char_boundary(end) {
            end -= 1;
        }
        let mut bytes = [0_u8; INLINE_LABEL_CAPACITY];
        bytes[..end].copy_from_slice(&s.as_bytes()[..end]);
        Self {
            bytes,
            len: end as u8,
        }
    }

    /// Borrowed UTF-8 string slice.
    #[inline]
    pub fn as_str(&self) -> &str {
        let end = usize::from(self.len).min(INLINE_LABEL_CAPACITY);
        std::str::from_utf8(&self.bytes[..end]).unwrap_or("")
    }

    /// Byte length of the stored UTF-8 string (`0..=64`).
    #[inline]
    pub const fn len(&self) -> usize {
        self.len as usize
    }

    /// Returns `true` when the stored label is empty.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl fmt::Debug for InlineLabel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self.as_str(), f)
    }
}

impl fmt::Display for InlineLabel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl AsRef<str> for InlineLabel {
    #[inline]
    fn as_ref(&self) -> &str {
        self.as_str()
    }
}

/// Zero-allocation summary of the most recent frame that recorded [`FrameTrace`] stall or GPU
/// resource-creation events.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StallSummary {
    /// Renderer frame number on which the stall events occurred.
    pub frame: u64,
    /// Total wall-clock CPU duration of that traced frame in microseconds.
    pub frame_total_us: u64,
    /// Number of [`TraceEvent`]s recorded on that frame.
    pub event_count: u32,
    /// Subsystem category of the single slowest [`TraceEvent`] on that frame.
    pub top_category: TraceCategory,
    /// Label of the single slowest [`TraceEvent`] on that frame.
    pub top_label: InlineLabel,
    /// Elapsed CPU duration of the slowest [`TraceEvent`] in microseconds.
    pub top_duration_us: u64,
    /// Associated byte payload of the slowest [`TraceEvent`] (`0` when not applicable).
    pub top_bytes: u64,
}

impl StallSummary {
    /// Extracts a zero-allocation [`StallSummary`] from `trace`, or returns `None` when `trace`
    /// recorded zero events (steady-state frame or default `--release` build without `perf-trace`).
    pub fn from_trace(trace: &FrameTrace) -> Option<Self> {
        let events = trace.events();
        let top = events.iter().max_by_key(|ev| (ev.duration_us, ev.bytes))?;
        Some(Self {
            frame: trace.frame(),
            frame_total_us: trace.total_us(),
            event_count: events.len().min(u32::MAX as usize) as u32,
            top_category: top.category,
            top_label: InlineLabel::from_str_trunc(&top.label),
            top_duration_us: top.duration_us,
            top_bytes: top.bytes,
        })
    }

    /// Duration of the slowest [`TraceEvent`] in milliseconds.
    #[inline]
    pub fn top_duration_ms(&self) -> f32 {
        self.top_duration_us as f32 * 1e-3
    }

    /// Total CPU duration of the stall frame in milliseconds.
    #[inline]
    pub fn frame_total_ms(&self) -> f32 {
        self.frame_total_us as f32 * 1e-3
    }
}

/// Zero-allocation, `Copy` per-slot telemetry snapshot combining [`RenderStats`],
/// [`CpuFrameTimings`], categorized [`GpuTimings`] pass breakdowns, and sticky [`FrameTrace`]
/// stall summaries.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SlotPerfSnapshot {
    /// Exact draw, triangle, instance, culling, lighting, shadow, bundle, and cache counters.
    pub stats: RenderStats,
    /// Per-frame CPU phase timings (`prepare`, `cull`, `upload`, `encode`) and bundle status.
    pub cpu: CpuFrameTimings,
    /// Active GPU timestamp-query mode (`Off`, `Coarse`, or `Detailed`).
    pub gpu_mode: GpuTimingMode,
    /// Whether the active `wgpu::Device` supports `wgpu::Features::TIMESTAMP_QUERY`.
    pub gpu_supported: bool,
    /// Timed frame number of the latest read-back [`GpuTimings`] (`0` before first readback).
    pub gpu_frame: u64,
    /// Sum of all timed GPU passes in milliseconds.
    pub gpu_total_ms: f32,
    /// End-to-end GPU timestamp span (first pass start to last pass end) in milliseconds.
    pub gpu_span_ms: f32,
    /// Passes left untimed because they exceeded the query pool capacity (`0` normally).
    pub gpu_untimed_passes: u32,
    /// Total GPU milliseconds accumulated per [`GpuPassBucket`] (`0..6` in [`GpuPassBucket::ALL`]
    /// order).
    pub gpu_buckets_ms: [f32; 6],
    top_passes: [GpuPassSample; MAX_PERF_TOP_PASSES],
    top_pass_count: u8,
    /// Whether [`FrameTrace`] CPU stall tracing is compiled into this binary
    /// ([`PERF_TRACE_ENABLED`]).
    pub trace_enabled: bool,
    /// Number of [`TraceEvent`]s recorded on the most recently encoded frame (`0` at steady state).
    pub current_trace_events: u32,
    /// Wall-clock CPU trace duration of the most recently encoded frame in microseconds.
    pub current_trace_us: u64,
    /// Most recent non-empty [`FrameTrace`] stall summary (retained across zero-event frames so
    /// transient pipeline/upload stalls remain readable on HUDs).
    pub last_stall: Option<StallSummary>,
}

impl SlotPerfSnapshot {
    /// Const-constructible zeroed snapshot with an explicit `trace_enabled` flag.
    #[inline]
    pub const fn empty_with_trace(trace_enabled: bool) -> Self {
        let empty_sample = GpuPassSample {
            name: "",
            bucket: GpuPassBucket::Opaque,
            ms: 0.0,
        };
        let empty_cpu = CpuFrameTimings {
            prepare_us: 0,
            graph_us: 0,
            collect_us: 0,
            sort_us: 0,
            shadow_cull_us: 0,
            cull_us: 0,
            upload_us: 0,
            encode_us: 0,
            opaque_bundle_hit: false,
            compiled_pipelines: 0,
        };
        Self {
            stats: RenderStats {
                draw_calls: 0,
                instances: 0,
                culled_meshes: 0,
                active_lods: 0,
                triangles: 0,
                active_lights: 0,
                clustered_lights: 0,
                shadow_tiles: 0,
                cached_shadow_tiles: 0,
                render_bundle_replays: 0,
                particles: 0,
                sprites: 0,
                lines: 0,
                cached_batches: 0,
                cached_textures: 0,
                compressed_textures: 0,
                texture_bytes: 0,
                missing_textures: 0,
                uploaded_instances: 0,
                offscreen_views: 0,
                cached_reflections: 0,
                pipeline_switches: 0,
                bind_group_switches: 0,
                vertex_buffer_switches: 0,
                reused_instances: 0,
                bytes_uploaded: 0,
                bindless_mdi_calls: 0,
                bindless_collapsed_draws: 0,
                cpu: empty_cpu,
            },
            cpu: empty_cpu,
            gpu_mode: GpuTimingMode::Off,
            gpu_supported: false,
            gpu_frame: 0,
            gpu_total_ms: 0.0,
            gpu_span_ms: 0.0,
            gpu_untimed_passes: 0,
            gpu_buckets_ms: [0.0; 6],
            top_passes: [empty_sample; MAX_PERF_TOP_PASSES],
            top_pass_count: 0,
            trace_enabled,
            current_trace_events: 0,
            current_trace_us: 0,
            last_stall: None,
        }
    }

    /// Builds a zero-allocation [`SlotPerfSnapshot`] directly from an [`EmbeddedViewport`] and an
    /// optional `prev_last_stall` carried forward when the current frame had zero trace events.
    pub fn from_viewport(
        viewport: &EmbeddedViewport,
        device: &wgpu::Device,
        prev_last_stall: Option<StallSummary>,
    ) -> Self {
        let renderer = viewport.renderer();
        let gpu_supported = supports_gpu_timings(device);
        let gpu_mode = GpuTimingMode::from_detail(
            renderer.gpu_timings_enabled(),
            renderer.gpu_timing_detail(),
        );
        Self::from_parts(
            viewport.stats(),
            gpu_mode,
            gpu_supported,
            renderer.gpu_timings(),
            Some(viewport.frame_trace()),
            prev_last_stall,
        )
    }

    /// Assembles a [`SlotPerfSnapshot`] from raw telemetry components without heap allocation.
    pub fn from_parts(
        stats: RenderStats,
        gpu_mode: GpuTimingMode,
        gpu_supported: bool,
        timings: Option<&GpuTimings>,
        trace: Option<&FrameTrace>,
        prev_last_stall: Option<StallSummary>,
    ) -> Self {
        let mut gpu_buckets_ms = [0.0_f32; 6];
        let mut top_passes = [GpuPassSample::default(); MAX_PERF_TOP_PASSES];
        let mut top_len = 0_usize;
        let (mut gpu_frame, mut gpu_total_ms, mut gpu_span_ms, mut gpu_untimed_passes) =
            (0_u64, 0.0_f32, 0.0_f32, 0_u32);

        if let Some(t) = timings {
            gpu_frame = t.frame();
            gpu_total_ms = (t.total_ms() as f32).max(0.0);
            gpu_span_ms = (t.span_ms() as f32).max(0.0);
            gpu_untimed_passes = t.untimed_passes();

            for &(name, raw_ms) in t.passes() {
                let ms = if raw_ms.is_finite() && raw_ms > 0.0 {
                    raw_ms as f32
                } else {
                    0.0
                };
                let bucket = GpuPassBucket::classify(name);
                gpu_buckets_ms[bucket.index()] += ms;

                let sample = GpuPassSample { name, bucket, ms };
                insert_top_pass(&mut top_passes, &mut top_len, sample);
            }
        }

        let (current_trace_events, current_trace_us, fresh_stall) = match trace {
            Some(tr) => (
                tr.events().len().min(u32::MAX as usize) as u32,
                tr.total_us(),
                StallSummary::from_trace(tr),
            ),
            None => (0, 0, None),
        };
        let last_stall = if PERF_TRACE_ENABLED {
            fresh_stall.or(prev_last_stall)
        } else {
            None
        };

        Self {
            stats,
            cpu: stats.cpu,
            gpu_mode,
            gpu_supported,
            gpu_frame,
            gpu_total_ms,
            gpu_span_ms,
            gpu_untimed_passes,
            gpu_buckets_ms,
            top_passes,
            top_pass_count: top_len as u8,
            trace_enabled: PERF_TRACE_ENABLED,
            current_trace_events,
            current_trace_us,
            last_stall,
        }
    }

    /// Disjoint CPU phase durations (`prepare`, `cull`, `upload`, `encode`) for stacked bars.
    #[inline]
    pub const fn cpu_phases(&self) -> CpuPhaseBreakdown {
        CpuPhaseBreakdown::from_timings(self.cpu)
    }

    /// Up to [`MAX_PERF_TOP_PASSES`] slowest GPU passes from the latest [`GpuTimings`], sorted in
    /// descending `ms` order.
    #[inline]
    pub fn top_passes(&self) -> &[GpuPassSample] {
        let len = usize::from(self.top_pass_count).min(MAX_PERF_TOP_PASSES);
        &self.top_passes[..len]
    }

    /// Total GPU milliseconds spent in `bucket` across all timed passes of the latest frame.
    #[inline]
    pub const fn bucket_ms(&self, bucket: GpuPassBucket) -> f32 {
        self.gpu_buckets_ms[bucket.index()]
    }

    /// Returns `true` when static opaque [`wgpu::RenderBundle`] replay was active on this frame.
    #[inline]
    pub const fn render_bundle_active(&self) -> bool {
        self.cpu.opaque_bundle_hit || self.stats.render_bundle_replays > 0
    }
}

/// Inserts `sample` into the descending-sorted fixed stack buffer `top[..*len]`.
fn insert_top_pass(
    top: &mut [GpuPassSample; MAX_PERF_TOP_PASSES],
    len: &mut usize,
    sample: GpuPassSample,
) {
    let cur_len = *len;
    if cur_len == MAX_PERF_TOP_PASSES && sample.ms.total_cmp(&top[cur_len - 1].ms).is_le() {
        return;
    }
    let mut pos = cur_len;
    while pos > 0 && sample.ms.total_cmp(&top[pos - 1].ms).is_gt() {
        if pos < MAX_PERF_TOP_PASSES {
            top[pos] = top[pos - 1];
        }
        pos -= 1;
    }
    top[pos] = sample;
    if cur_len < MAX_PERF_TOP_PASSES {
        *len = cur_len + 1;
    }
}

/// Applies `mode` to `viewport`'s underlying [`relic::prelude::Renderer`] without forcing extra
/// allocations when `mode` is [`GpuTimingMode::Off`], returning the effective [`GpuTimingMode`].
pub(crate) fn apply_viewport_gpu_timing_mode(
    viewport: &mut EmbeddedViewport,
    queue: &wgpu::Queue,
    mode: GpuTimingMode,
) -> GpuTimingMode {
    let renderer = viewport.renderer_mut();
    match mode.detail() {
        Some(detail) => {
            renderer.set_gpu_timing_detail(queue, detail);
            let active = renderer.set_gpu_timings(queue, true);
            GpuTimingMode::from_detail(active, renderer.gpu_timing_detail())
        }
        None => {
            if renderer.gpu_timings_enabled() {
                renderer.set_gpu_timings(queue, false);
            }
            GpuTimingMode::Off
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_pass_buckets_classify_coarse_and_detailed_passes() {
        assert_eq!(
            GpuPassBucket::classify("shadow maps"),
            GpuPassBucket::Shadows
        );
        assert_eq!(
            GpuPassBucket::classify("clouds:shadow"),
            GpuPassBucket::Shadows
        );
        assert_eq!(
            GpuPassBucket::classify("contact shadows"),
            GpuPassBucket::Shadows
        );
        assert_eq!(
            GpuPassBucket::classify("depth prepass"),
            GpuPassBucket::Opaque
        );
        assert_eq!(
            GpuPassBucket::classify("scene opaque"),
            GpuPassBucket::Opaque
        );
        assert_eq!(
            GpuPassBucket::classify("gpu_cull:frustum"),
            GpuPassBucket::Opaque
        );
        assert_eq!(
            GpuPassBucket::classify("restir:spatial0"),
            GpuPassBucket::Opaque
        );
        assert_eq!(
            GpuPassBucket::classify("scene transparent"),
            GpuPassBucket::Transparent
        );
        assert_eq!(
            GpuPassBucket::classify("caustics:splat"),
            GpuPassBucket::Transparent
        );
        assert_eq!(
            GpuPassBucket::classify("ssr:trace"),
            GpuPassBucket::SsrVbgiShafts
        );
        assert_eq!(
            GpuPassBucket::classify("vbgi:temporal"),
            GpuPassBucket::SsrVbgiShafts
        );
        assert_eq!(
            GpuPassBucket::classify("shafts:march"),
            GpuPassBucket::SsrVbgiShafts
        );
        assert_eq!(GpuPassBucket::classify("taa:resolve"), GpuPassBucket::Taa);
        assert_eq!(
            GpuPassBucket::classify("motion vectors"),
            GpuPassBucket::Taa
        );
        assert_eq!(
            GpuPassBucket::classify("upscale:sgsr-rcas"),
            GpuPassBucket::Taa
        );
        assert_eq!(
            GpuPassBucket::classify("bloom:up"),
            GpuPassBucket::BloomTonemap
        );
        assert_eq!(
            GpuPassBucket::classify("tone map"),
            GpuPassBucket::BloomTonemap
        );
    }

    #[test]
    fn cpu_phase_breakdown_partitions_prepare_without_double_counting_cull_or_upload() {
        let timings = CpuFrameTimings {
            prepare_us: 420,
            graph_us: 30,
            collect_us: 110,
            sort_us: 40,
            shadow_cull_us: 50,
            cull_us: 230,
            upload_us: 120,
            encode_us: 180,
            opaque_bundle_hit: true,
            compiled_pipelines: 9,
        };
        let phases = CpuPhaseBreakdown::from_timings(timings);
        assert_eq!(phases.prepare_us, 70);
        assert_eq!(phases.cull_us, 230);
        assert_eq!(phases.upload_us, 120);
        assert_eq!(phases.encode_us, 180);
        assert_eq!(phases.total_us, 420 + 180);
    }

    #[test]
    fn inline_label_truncates_safely_on_utf8_char_boundaries() {
        let ascii = InlineLabel::from_str_trunc("mesh-full-physical");
        assert_eq!(ascii.as_str(), "mesh-full-physical");

        // 21 × 3-byte UTF-8 glyphs ('×' is 2 bytes, '—' is 3 bytes): 22 × 3 = 66 > 64 -> 21 × 3 = 63 bytes.
        let multi = "—".repeat(25);
        let trunc = InlineLabel::from_str_trunc(&multi);
        assert_eq!(trunc.len(), 63);
        assert_eq!(trunc.as_str().chars().count(), 21);
    }
}
