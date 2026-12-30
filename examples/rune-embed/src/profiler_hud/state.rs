//! State machine and telemetry conversion for [`super::build_perf_overlay_card`].

use relic_example_scenes::RenderStatsSnapshot;
use relic_rune::prelude::*;

/// Maximum warmup frames pumped after opening the profiler or toggling `Coarse <-> Detailed` on a
/// stationary scene so the 3-stage `GpuTimer` ring (`Record -> Resolve+Map -> Collect`) delivers a
/// fresh timestamp sample and then strictly rests at `0%` GPU.
const MAX_GPU_READBACK_WARM_FRAMES: u8 = 4;

/// Explicit state machine governing bounded GPU timestamp readback convergence when the profiler
/// opens or changes [`GpuTimingDetail`] on an idle scene.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum GpuReadbackState {
    /// Profiler overlay is closed; GPU timestamp queries are disabled.
    #[default]
    Closed,
    /// Profiler overlay is open; pumping up to `remaining` frames (`1..=4`) until the query ring
    /// delivers its first sample for `detail`.
    Warming {
        detail: GpuTimingDetail,
        remaining: u8,
    },
    /// Profiler overlay is open and readback for `detail` has converged (or the device does not
    /// support timestamp queries); requests zero frames while idle.
    Settled { detail: GpuTimingDetail },
}

/// Per-app profiler HUD state owned by [`crate::AppState`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct ProfilerHudState {
    detail: GpuTimingDetail,
    pub(super) readback: GpuReadbackState,
    pub(crate) snapshot: SlotPerfSnapshot,
}

impl Default for ProfilerHudState {
    fn default() -> Self {
        Self::new()
    }
}

impl ProfilerHudState {
    /// Creates a default profiler HUD state (`Coarse` GPU timing detail, settled at rest).
    pub(crate) const fn new() -> Self {
        Self {
            detail: GpuTimingDetail::Coarse,
            readback: GpuReadbackState::Closed,
            snapshot: SlotPerfSnapshot::empty_with_trace(PERF_TRACE_ENABLED),
        }
    }

    /// Returns `true` when [`GpuTimingDetail::Detailed`] sub-pass timing is selected.
    #[inline]
    pub(crate) const fn is_detailed(&self) -> bool {
        matches!(self.detail, GpuTimingDetail::Detailed)
    }

    /// Current readback convergence phase.
    #[cfg(test)]
    #[inline]
    pub(crate) const fn readback_state(&self) -> GpuReadbackState {
        self.readback
    }

    /// Toggles between [`GpuTimingDetail::Coarse`] and [`GpuTimingDetail::Detailed`].
    pub(crate) fn toggle_detail(&mut self) {
        self.detail = match self.detail {
            GpuTimingDetail::Coarse => GpuTimingDetail::Detailed,
            GpuTimingDetail::Detailed => GpuTimingDetail::Coarse,
        };
        self.snapshot.gpu_frame = 0;
    }

    /// Explicitly selects `detail`.
    pub(crate) fn set_detail(&mut self, detail: GpuTimingDetail) {
        if self.detail != detail {
            self.detail = detail;
            self.snapshot.gpu_frame = 0;
        }
    }

    /// Resolves the [`GpuTimingMode`] to configure on the renderer before encoding this frame and
    /// advances [`GpuReadbackState`] when `overlay_open` or `detail` changed.
    pub(crate) fn begin_frame(&mut self, overlay_open: bool) -> GpuTimingMode {
        if !overlay_open {
            self.readback = GpuReadbackState::Closed;
            return GpuTimingMode::Off;
        }
        let target = self.detail;
        match self.readback {
            GpuReadbackState::Closed => {
                self.snapshot.gpu_frame = 0;
                self.readback = GpuReadbackState::Warming {
                    detail: target,
                    remaining: MAX_GPU_READBACK_WARM_FRAMES,
                };
            }
            GpuReadbackState::Warming { detail, .. } | GpuReadbackState::Settled { detail }
                if detail != target =>
            {
                self.snapshot.gpu_frame = 0;
                self.readback = GpuReadbackState::Warming {
                    detail: target,
                    remaining: MAX_GPU_READBACK_WARM_FRAMES,
                };
            }
            GpuReadbackState::Warming { .. } | GpuReadbackState::Settled { .. } => {}
        }
        GpuTimingMode::from_detail(true, target)
    }

    /// Records the frame's [`SlotPerfSnapshot`] and steps [`GpuReadbackState`], returning
    /// `(keep_animating, invalidate_ui)`.
    ///
    /// Once `readback` reaches [`GpuReadbackState::Settled`] on an idle scene (`!scene_moving`),
    /// both booleans are `false` so `RelicCompositor::animating()` rests strictly at `0%` GPU.
    pub(crate) fn finish_frame(
        &mut self,
        overlay_open: bool,
        scene_moving: bool,
        perf: SlotPerfSnapshot,
    ) -> (bool, bool) {
        let prev_gpu_frame = self.snapshot.gpu_frame;
        self.snapshot = perf;

        if !overlay_open {
            self.readback = GpuReadbackState::Closed;
            return (false, false);
        }
        if !perf.gpu_mode.is_enabled() {
            let was_warming = matches!(self.readback, GpuReadbackState::Warming { .. });
            self.readback = GpuReadbackState::Settled {
                detail: self.detail,
            };
            return (false, scene_moving || was_warming);
        }
        match self.readback {
            GpuReadbackState::Closed => {
                self.readback = GpuReadbackState::Settled {
                    detail: self.detail,
                };
                (false, scene_moving)
            }
            GpuReadbackState::Settled { .. } => (false, scene_moving),
            GpuReadbackState::Warming { detail, remaining } => {
                if (perf.gpu_frame > 0 && perf.gpu_frame != prev_gpu_frame) || remaining <= 1 {
                    self.readback = GpuReadbackState::Settled { detail };
                    (false, true)
                } else {
                    self.readback = GpuReadbackState::Warming {
                        detail,
                        remaining: remaining - 1,
                    };
                    (true, scene_moving)
                }
            }
        }
    }
}

/// Converts GPU [`RenderStats`] into the example suite's [`RenderStatsSnapshot`].
pub(crate) fn snapshot_from_gpu_stats(s: RenderStats) -> RenderStatsSnapshot {
    RenderStatsSnapshot {
        draw_calls: s.draw_calls,
        instances: s.instances,
        culled_meshes: s.culled_meshes,
        active_lods: s.active_lods,
        triangles: s.triangles,
        active_lights: s.active_lights,
        shadow_tiles: s.shadow_tiles,
        particles: s.particles,
        sprites: s.sprites,
        lines: s.lines,
        cached_batches: s.cached_batches,
        cached_textures: s.cached_textures,
    }
}
