### Added

- **`SlotPerfSnapshot` & GPU timing telemetry (`relic-rune`):** added zero-allocation `Copy`
  `SlotPerfSnapshot`, `GpuTimingMode` (`Off`, `Coarse`, `Detailed`), `GpuPassBucket` (6 color-coded
  frame-stage buckets), `GpuPassSample`, `CpuPhaseBreakdown` (disjoint `prepare`, `cull`, `upload`,
  `encode` phases), `StallSummary` / `InlineLabel`, `scene_perf`, `set_scene_gpu_timing_mode`,
  `RelicConfig::with_gpu_timings`, `RelicFrame::set_slot_gpu_timing_mode`,
  `RelicFrame::slot_perf`, `RelicCompositor::slot_perf`, and opt-in `relic-rune/perf-trace` feature
  forwarding.
- **Live AAA Flamegraph & Telemetry Profiler HUD (`examples/rune-embed`):** upgraded the `F3`
  performance overlay (`--perf` / `--perf-detailed`) with a stacked horizontal color-coded GPU pass
  timeline bar (`Shadows`, `Opaque`, `Transparent`, `SSR/VBGI/Shafts`, `TAA`, `Bloom/Tonemap`),
  stacked horizontal CPU phase bar (`Prep`, `Cull`, `Upl`, `Enc`), compact scene budget grid with a
  `RenderBundle` replay badge, conditional `FrameTrace` last-stall readout (hidden cleanly in
  default `--release` builds), and clickable / `Shift+F3` `Coarse` ↔ `Detailed` GPU sub-pass timing
  mode that converges in `<= 4` readback frames and rests strictly at `Compositor::animating() == false`.
