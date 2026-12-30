### Added

- **Zero-cost-in-release per-frame stall tracer (`perf-trace`):** added `FrameTrace`, `TraceEvent`,
  `TraceCategory`, `PERF_TRACE_ENABLED`, `Renderer::frame_trace`, and
  `EmbeddedViewport::frame_trace` in `relic-render` (re-exported via `relic` feature `perf-trace`).
  Always active in debug builds (`cfg(debug_assertions)`) and opt-in in release builds via
  `--features perf-trace`; compiles to a zero-sized no-op in default `--release` builds so shipping
  binaries pay zero timing, allocation, or logging overhead. Setting `RELIC_STALL_MS=<ms>` logs a
  single-line stall breakdown whenever a frame exceeds the threshold, and `RELIC_GPU_TIMINGS=1`
  enables periodic detailed GPU timestamp reports.
- **`EmbeddedViewport::warm_post_processing`:** pre-compiles post-processing pipelines for an
  explicit `PostProcessConfig` without changing the viewport's active post-processing state.

### Fixed

- **Post-FX pre-warming (`EffectComposer::warm_pipelines`):** `ShaftStage`, `SsrStage`, and
  `BokehStage` now compile their GPU pipelines during `warm_pipelines` instead of deferring
  compilation until the first rendered frame, and `CinematicStage` (`--features postfx-cinematic`)
  is now included in `warm_pipelines`, eliminating 88–696 ms mid-gameplay shader compile stalls.
- **Mesh pre-warming (`Renderer::warm_scene`):** scenes with planar water/mirror reflections now
  also pre-warm `OpaqueColorMode::Solid` alongside `SolidAfterPrepass`, and `WarmBudget::unlimited()`
  warms `OpaqueColorMode::Standard` for observed shading profiles in parallel, eliminating mid-game
  alpha-fade and reflection pipeline hitches.
