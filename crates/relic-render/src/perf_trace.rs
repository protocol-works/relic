//! Zero-cost-in-release per-frame CPU stall and GPU resource-creation tracer
//! ([`FrameTrace`], [`TraceEvent`], [`TraceCategory`]).
//!
//! Active whenever `debug_assertions` is enabled or the `perf-trace` Cargo feature is turned on.
//! In default `--release` builds (without `perf-trace`), [`FrameTrace`] and its internal scope
//! guards compile down to zero-sized no-ops with zero runtime timing, allocation, or logging
//! overhead.
//!
//! When active, setting `RELIC_STALL_MS=<ms>` in the environment (for example `RELIC_STALL_MS=16`)
//! automatically logs a compact breakdown to `stderr` for any frame whose recorded trace exceeds
//! that threshold.

use std::borrow::Cow;

/// `true` when per-frame CPU stall tracing is compiled into this binary
/// (`cfg!(any(debug_assertions, feature = "perf-trace"))`).
pub const PERF_TRACE_ENABLED: bool = cfg!(any(debug_assertions, feature = "perf-trace"));

/// High-level category of a traced engine stall or resource-creation event.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TraceCategory {
    /// Synchronous WGSL shader compilation or `create_*_pipeline` call.
    PipelineCompile,
    /// 2D/3D texture creation, upload, or mipmap generation.
    TextureUpload,
    /// Geometry vertex/index/instance buffer creation or upload.
    MeshUpload,
    /// Offscreen render target, MSAA buffer, shadow atlas, or `EffectComposer` allocation/resize.
    TargetAlloc,
    /// PMREM / atmosphere / skybox IBL convolution bake.
    IblBake,
    /// Material, lighting, or scene bind-group creation/rebuilding.
    BindGroupRebuild,
    /// CPU command recording for a major render/post-FX pass.
    PassEncode,
    /// Staged scene pre-warming (`Renderer::warm_scene`).
    WarmScene,
    /// Caller- or subsystem-specific event.
    Custom,
}

impl TraceCategory {
    /// Short lowercase tag used in formatted stall summaries.
    #[inline]
    pub const fn tag(self) -> &'static str {
        match self {
            Self::PipelineCompile => "pipeline",
            Self::TextureUpload => "texture",
            Self::MeshUpload => "mesh",
            Self::TargetAlloc => "target",
            Self::IblBake => "ibl",
            Self::BindGroupRebuild => "bindgroup",
            Self::PassEncode => "encode",
            Self::WarmScene => "warm",
            Self::Custom => "custom",
        }
    }
}

/// One traced CPU stall or GPU resource-creation event recorded during a frame.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TraceEvent {
    /// Subsystem category.
    pub category: TraceCategory,
    /// Human-readable label (e.g., pipeline name or texture/stage tag).
    pub label: Cow<'static, str>,
    /// Elapsed wall-clock time on the CPU in microseconds.
    pub duration_us: u64,
    /// Associated allocation/upload payload in bytes (`0` when not applicable).
    pub bytes: u64,
}

#[cfg(any(debug_assertions, feature = "perf-trace"))]
mod imp {
    use std::borrow::Cow;
    use std::cell::RefCell;
    use std::fmt::Write as _;
    #[cfg(not(target_arch = "wasm32"))]
    use std::sync::OnceLock;

    use super::{TraceCategory, TraceEvent};

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn gpu_timings_env_enabled() -> bool {
        static ENABLED: OnceLock<bool> = OnceLock::new();
        *ENABLED.get_or_init(|| {
            std::env::var("RELIC_GPU_TIMINGS")
                .ok()
                .is_some_and(|v| matches!(v.trim(), "1" | "true" | "yes" | "on"))
        })
    }

    #[cfg(target_arch = "wasm32")]
    pub(crate) fn gpu_timings_env_enabled() -> bool {
        false
    }

    pub(crate) fn log_gpu_timings(
        frame: u64,
        stats: &crate::RenderStats,
        timings: &crate::GpuTimings,
    ) {
        let mut passes: Vec<(&'static str, f64)> = timings.passes().to_vec();
        passes.sort_by(|a, b| b.1.total_cmp(&a.1));
        let mut out = format!(
            "[relic-gpu] frame={} total={:.2}ms span={:.2}ms draws={} tris={} shadow_tiles={} lights={} cpu_prep={:.2}ms cpu_enc={:.2}ms |",
            frame,
            timings.total_ms(),
            timings.span_ms(),
            stats.draw_calls,
            stats.triangles,
            stats.shadow_tiles,
            stats.active_lights,
            stats.cpu.prepare_us as f64 / 1000.0,
            stats.cpu.encode_us as f64 / 1000.0,
        );
        for (name, ms) in passes.into_iter().take(10) {
            if ms >= 0.05 && write!(out, " {}:{:.2}ms", name, ms).is_err() {
                break;
            }
        }
        eprintln!("{out}");
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn stall_threshold_us() -> Option<u64> {
        static THRESHOLD: OnceLock<Option<u64>> = OnceLock::new();
        *THRESHOLD.get_or_init(|| {
            std::env::var("RELIC_STALL_MS")
                .ok()
                .and_then(|v| v.trim().parse::<f64>().ok())
                .filter(|ms| ms.is_finite() && *ms >= 0.0)
                .map(|ms| (ms * 1000.0).round() as u64)
        })
    }

    #[cfg(target_arch = "wasm32")]
    fn stall_threshold_us() -> Option<u64> {
        None
    }

    struct ActiveCapture {
        depth: u32,
        #[cfg(not(target_arch = "wasm32"))]
        started: Option<std::time::Instant>,
        events: Vec<TraceEvent>,
    }

    impl ActiveCapture {
        const fn new() -> Self {
            Self {
                depth: 0,
                #[cfg(not(target_arch = "wasm32"))]
                started: None,
                events: Vec::new(),
            }
        }
    }

    thread_local! {
        static ACTIVE: RefCell<ActiveCapture> = const { RefCell::new(ActiveCapture::new()) };
    }

    /// Captured stall and resource-creation events for one rendered frame.
    #[derive(Clone, Debug, Default, PartialEq, Eq)]
    pub struct FrameTrace {
        frame: u64,
        total_us: u64,
        events: Vec<TraceEvent>,
    }

    impl FrameTrace {
        /// Frame counter of the captured frame.
        #[inline]
        pub fn frame(&self) -> u64 {
            self.frame
        }

        /// Total wall-clock CPU duration of the captured frame in microseconds.
        #[inline]
        pub fn total_us(&self) -> u64 {
            self.total_us
        }

        /// All recorded events for this frame in completion order.
        #[inline]
        pub fn events(&self) -> &[TraceEvent] {
            &self.events
        }

        /// Sum of `duration_us` across all events in `category`.
        pub fn category_us(&self, category: TraceCategory) -> u64 {
            self.events
                .iter()
                .filter(|e| e.category == category)
                .map(|e| e.duration_us)
                .sum()
        }

        /// Number of recorded events in `category`.
        pub fn category_count(&self, category: TraceCategory) -> usize {
            self.events
                .iter()
                .filter(|e| e.category == category)
                .count()
        }

        /// Formats a single-line human-readable summary of the top `max_events` slowest events.
        pub fn format_summary(&self, max_events: usize) -> String {
            let mut sorted: Vec<&TraceEvent> = self.events.iter().collect();
            sorted.sort_by_key(|a| std::cmp::Reverse(a.duration_us));
            let mut out = format!(
                "frame={} total={:.2}ms events={}",
                self.frame,
                self.total_us as f64 / 1000.0,
                self.events.len()
            );
            for cat in [
                TraceCategory::PipelineCompile,
                TraceCategory::TextureUpload,
                TraceCategory::MeshUpload,
                TraceCategory::TargetAlloc,
                TraceCategory::IblBake,
                TraceCategory::BindGroupRebuild,
                TraceCategory::WarmScene,
            ] {
                let count = self.category_count(cat);
                if count > 0 {
                    let ms = self.category_us(cat) as f64 / 1000.0;
                    if write!(out, " {}:{}({:.2}ms)", cat.tag(), count, ms).is_err() {
                        break;
                    }
                }
            }
            let shown = max_events.min(sorted.len());
            if shown > 0 {
                out.push_str(" | top:");
                for ev in sorted.into_iter().take(shown) {
                    if write!(
                        out,
                        " [{} {} {:.2}ms",
                        ev.category.tag(),
                        ev.label,
                        ev.duration_us as f64 / 1000.0
                    )
                    .is_err()
                    {
                        break;
                    }
                    if ev.bytes > 0 && write!(out, " {}KiB", ev.bytes / 1024).is_err() {
                        break;
                    }
                    out.push(']');
                }
            }
            out
        }
    }

    /// RAII guard recording elapsed CPU time on drop into the active thread-local capture.
    pub(crate) struct TraceScope {
        category: TraceCategory,
        label: Cow<'static, str>,
        bytes: u64,
        #[cfg(not(target_arch = "wasm32"))]
        start: std::time::Instant,
    }

    impl Drop for TraceScope {
        fn drop(&mut self) {
            #[cfg(not(target_arch = "wasm32"))]
            let duration_us = self.start.elapsed().as_micros().min(u128::from(u64::MAX)) as u64;
            #[cfg(target_arch = "wasm32")]
            let duration_us = 0;
            let label = std::mem::replace(&mut self.label, Cow::Borrowed(""));
            record_event(self.category, label, duration_us, self.bytes);
        }
    }

    #[inline]
    pub(crate) fn begin_capture() {
        ACTIVE.with(|cell| {
            let mut active = cell.borrow_mut();
            if active.depth == 0 {
                active.events.clear();
                #[cfg(not(target_arch = "wasm32"))]
                {
                    active.started = Some(std::time::Instant::now());
                }
            }
            active.depth = active.depth.saturating_add(1);
        });
    }

    #[inline]
    pub(crate) fn finish_capture(frame: u64, out: &mut FrameTrace) {
        let mut completed = false;
        #[cfg(not(target_arch = "wasm32"))]
        let mut total_us = 0_u64;
        #[cfg(target_arch = "wasm32")]
        let total_us = 0_u64;
        ACTIVE.with(|cell| {
            let mut active = cell.borrow_mut();
            if active.depth == 0 {
                return;
            }
            active.depth -= 1;
            if active.depth == 0 {
                completed = true;
                #[cfg(not(target_arch = "wasm32"))]
                if let Some(started) = active.started.take() {
                    total_us = started.elapsed().as_micros().min(u128::from(u64::MAX)) as u64;
                }
                out.frame = frame;
                out.total_us = total_us;
                out.events.clear();
                out.events.append(&mut active.events);
            }
        });
        if completed
            && let Some(threshold_us) = stall_threshold_us()
            && out.total_us >= threshold_us
        {
            eprintln!("[relic-stall] {}", out.format_summary(8));
        }
    }

    #[inline]
    pub(crate) fn scope(
        category: TraceCategory,
        label: impl Into<Cow<'static, str>>,
    ) -> TraceScope {
        scope_bytes(category, label, 0)
    }

    #[inline]
    pub(crate) fn scope_bytes(
        category: TraceCategory,
        label: impl Into<Cow<'static, str>>,
        bytes: u64,
    ) -> TraceScope {
        TraceScope {
            category,
            label: label.into(),
            bytes,
            #[cfg(not(target_arch = "wasm32"))]
            start: std::time::Instant::now(),
        }
    }

    #[inline]
    pub(crate) fn record_event(
        category: TraceCategory,
        label: impl Into<Cow<'static, str>>,
        duration_us: u64,
        bytes: u64,
    ) {
        ACTIVE.with(|cell| {
            if let Ok(mut active) = cell.try_borrow_mut()
                && active.depth > 0
            {
                active.events.push(TraceEvent {
                    category,
                    label: label.into(),
                    duration_us,
                    bytes,
                });
            }
        });
    }
}

#[cfg(not(any(debug_assertions, feature = "perf-trace")))]
mod imp {
    use std::borrow::Cow;

    use super::{TraceCategory, TraceEvent};

    /// Zero-sized no-op frame trace in default `--release` builds (compiled out when
    /// `perf-trace` is disabled).
    #[derive(Clone, Debug, Default, PartialEq, Eq)]
    pub struct FrameTrace;

    impl FrameTrace {
        /// Always `0` when tracing is compiled out.
        #[inline(always)]
        pub const fn frame(&self) -> u64 {
            0
        }

        /// Always `0` when tracing is compiled out.
        #[inline(always)]
        pub const fn total_us(&self) -> u64 {
            0
        }

        /// Always empty when tracing is compiled out.
        #[inline(always)]
        pub const fn events(&self) -> &[TraceEvent] {
            &[]
        }

        /// Always `0` when tracing is compiled out.
        #[inline(always)]
        pub const fn category_us(&self, _category: TraceCategory) -> u64 {
            0
        }

        /// Always `0` when tracing is compiled out.
        #[inline(always)]
        pub const fn category_count(&self, _category: TraceCategory) -> usize {
            0
        }

        /// Always empty when tracing is compiled out.
        #[inline(always)]
        pub fn format_summary(&self, _max_events: usize) -> String {
            String::new()
        }
    }

    /// Zero-sized no-op scope guard in default `--release` builds.
    pub(crate) struct TraceScope;

    #[inline(always)]
    pub(crate) const fn gpu_timings_env_enabled() -> bool {
        false
    }

    #[inline(always)]
    pub(crate) fn log_gpu_timings(
        _frame: u64,
        _stats: &crate::RenderStats,
        _timings: &crate::GpuTimings,
    ) {
    }

    #[inline(always)]
    pub(crate) const fn begin_capture() {}

    #[inline(always)]
    pub(crate) const fn finish_capture(_frame: u64, _out: &mut FrameTrace) {}

    #[inline(always)]
    pub(crate) fn scope(
        _category: TraceCategory,
        _label: impl Into<Cow<'static, str>>,
    ) -> TraceScope {
        TraceScope
    }

    #[inline(always)]
    pub(crate) fn scope_bytes(
        _category: TraceCategory,
        _label: impl Into<Cow<'static, str>>,
        _bytes: u64,
    ) -> TraceScope {
        TraceScope
    }

    #[expect(
        dead_code,
        reason = "helper available for direct event recording when perf-trace is enabled"
    )]
    #[inline(always)]
    pub(crate) fn record_event(
        _category: TraceCategory,
        _label: impl Into<Cow<'static, str>>,
        _duration_us: u64,
        _bytes: u64,
    ) {
    }
}

pub use imp::FrameTrace;
#[expect(
    unused_imports,
    reason = "internal tracing helpers used across feature-gated render passes"
)]
pub(crate) use imp::{
    TraceScope, begin_capture, finish_capture, gpu_timings_env_enabled, log_gpu_timings,
    record_event, scope, scope_bytes,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_trace_records_scoped_events_in_debug() {
        let mut trace = FrameTrace::default();
        begin_capture();
        {
            let _s1 = scope(TraceCategory::PipelineCompile, "test-pipe");
            let _s2 = scope_bytes(TraceCategory::TextureUpload, "test-tex", 65_536);
        }
        finish_capture(7, &mut trace);
        const {
            assert!(PERF_TRACE_ENABLED);
        }
        assert_eq!(trace.frame(), 7);
        assert_eq!(trace.events().len(), 2);
        assert_eq!(trace.category_count(TraceCategory::PipelineCompile), 1);
        assert_eq!(trace.category_count(TraceCategory::TextureUpload), 1);
        let summary = trace.format_summary(4);
        assert!(summary.contains("frame=7"), "{summary}");
        assert!(summary.contains("test-pipe"), "{summary}");
        assert!(summary.contains("64KiB"), "{summary}");
    }
}
