//! Opt-in per-pass [`GpuTimings`] for [`Renderer`]: turning them on, opening and closing the
//! timed frame around each top-level encode, and the timestamp writes its passes take.

use super::Renderer;
use crate::post::EffectComposer;
#[cfg(feature = "compute")]
use crate::timing::compute_pass_writes;
use crate::timing::{GpuTimer, GpuTimingDetail, GpuTimings, pass_writes};

impl Renderer {
    /// Turns per-pass GPU timings on or off, returning whether they are on.
    ///
    /// Timings need a device created with [`crate::GPU_TIMING_FEATURES`]
    /// ([`crate::GpuContextOptions::with_gpu_timings`] or
    /// [`crate::supported_gpu_timing_features`]); without it, as in browsers that hide
    /// timestamps, this returns `false` and nothing changes. Turning them on allocates a small
    /// ring of timestamp queries and readback buffers once; turning them off frees them, and a
    /// renderer whose timings are off records no queries at all. `queue` supplies the timestamp
    /// period.
    pub fn set_gpu_timings(&mut self, queue: &wgpu::Queue, enabled: bool) -> bool {
        if !enabled {
            self.gpu_timer = None;
        } else if self.gpu_timer.is_none() {
            self.gpu_timer = GpuTimer::with_detail(&self.device, queue, self.gpu_timing_detail);
        }
        self.gpu_timer.is_some()
    }

    /// Sets the granularity of per-pass GPU timings ([`GpuTimingDetail::Coarse`] by default).
    ///
    /// When timings are already enabled and `detail` changes, reallocates the timestamp query pool
    /// for the new capacity (widening it for [`GpuTimingDetail::Detailed`]). When timings are off,
    /// remembers `detail` for the next [`Self::set_gpu_timings`] call without allocating anything.
    /// Returns whether GPU timings are currently enabled.
    pub fn set_gpu_timing_detail(&mut self, queue: &wgpu::Queue, detail: GpuTimingDetail) -> bool {
        self.gpu_timing_detail = detail;
        if self
            .gpu_timer
            .as_ref()
            .is_some_and(|t| t.detail() != detail)
        {
            self.gpu_timer = GpuTimer::with_detail(&self.device, queue, detail);
        }
        self.gpu_timer.is_some()
    }

    /// Convenience wrapper around [`Self::set_gpu_timing_detail`]: `true` selects
    /// [`GpuTimingDetail::Detailed`], `false` selects [`GpuTimingDetail::Coarse`].
    #[inline]
    pub fn set_detailed_gpu_timings(&mut self, queue: &wgpu::Queue, detailed: bool) -> bool {
        self.set_gpu_timing_detail(
            queue,
            if detailed {
                GpuTimingDetail::Detailed
            } else {
                GpuTimingDetail::Coarse
            },
        )
    }

    /// Current per-pass GPU timing granularity ([`Self::set_gpu_timing_detail`]).
    #[inline]
    pub fn gpu_timing_detail(&self) -> GpuTimingDetail {
        self.gpu_timing_detail
    }

    /// Whether per-pass GPU timings are on ([`Self::set_gpu_timings`]).
    #[inline]
    pub fn gpu_timings_enabled(&self) -> bool {
        self.gpu_timer.is_some()
    }

    /// Per-pass GPU time of the most recent frame read back, a few frames behind the one being
    /// encoded. `None` while timings are off, unsupported, or before the first frame comes
    /// back.
    ///
    /// Timed are the passes this renderer records in [`Self::encode_into`],
    /// [`Self::encode_with_composer`] and their variants (and through [`crate::EmbeddedViewport`]
    /// and [`crate::ViewportPool`]): shadow maps, the scene, offscreen views, TAA's reactive mask
    /// and motion vectors, the SSR surface and outline mask prepasses, and every
    /// [`EffectComposer`] stage. Passes the host records, such as blitting the result to a
    /// window, are not.
    #[inline]
    pub fn gpu_timings(&self) -> Option<&GpuTimings> {
        self.gpu_timer.as_ref().and_then(GpuTimer::latest)
    }

    /// Opens a timed frame recorded onto `encoder` (a no-op while timings are off) and hands
    /// `composer`, if any, the timer for its passes.
    pub(super) fn begin_timed_frame(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        composer: Option<&mut EffectComposer>,
    ) {
        if let Some(timer) = &mut self.gpu_timer {
            timer.begin_frame(&self.device, encoder);
        }
        if let Some(composer) = composer {
            composer.set_pass_timer(self.gpu_timer.as_ref().map(|t| t.passes().clone()));
        }
    }

    /// Closes the timed frame; the next one reads its timestamps back.
    pub(super) fn end_timed_frame(&mut self) {
        if let Some(timer) = &mut self.gpu_timer {
            timer.end_frame();
        }
    }

    /// Timestamp writes for one of this renderer's passes named `name`; every pass of an
    /// offscreen view counts as `"offscreen views"`.
    pub(super) fn pass_timestamps(
        &self,
        name: &'static str,
    ) -> Option<wgpu::RenderPassTimestampWrites<'_>> {
        let name = if self.offscreen.pass.is_some() {
            "offscreen views"
        } else {
            name
        };
        pass_writes(self.gpu_timer.as_ref().map(GpuTimer::passes), name)
    }

    /// Timestamp writes for one of this renderer's compute passes named `name` (split-borrow form).
    #[cfg(feature = "compute")]
    pub(super) fn compute_pass_timestamps_with<'a>(
        gpu_timer: Option<&'a GpuTimer>,
        in_offscreen: bool,
        name: &'static str,
    ) -> Option<wgpu::ComputePassTimestampWrites<'a>> {
        let name = if in_offscreen {
            "offscreen views"
        } else {
            name
        };
        compute_pass_writes(gpu_timer.map(GpuTimer::passes), name)
    }
}
