# Temporal Super-Resolution (`TSR`) Upscaler

- **`relic-render` & `relic::prelude` (`TsrConfig`, `TsrPreset`, `TsrStage`):** Added an FSR 2 /
  UE5-TSR-grade motion-vector temporal super-resolution pipeline (`PostProcessConfig::with_tsr`)
  requiring only `wgpu::Features::empty()` across Metal, Vulkan, DX12, and WebGPU (`wasm32`).
  - **`TsrPreset`:** `Native` (`1.00×`), `Quality` (`0.67×`), `Balanced` (`0.58×`), `Performance`
    (`0.50×`), `UltraPerformance` (`0.40×`), and clamped `Custom(f32)` (`0.25..=1.00`), driving
    `EffectComposer`, `EmbeddedViewport`, and `ViewportPool` internal render resolution and
    `log2(scale)` PBR texture mip bias automatically.
  - **Full HDR TSR Reconstruction (`TsrStage`):** Auto-scales Halton(2, 3) sub-pixel camera jitter
    phase counts by `ceil(base / scale²)`, performs `3×3` closest-depth dynamic & static velocity
    dilation, `5`-tap bicubic Catmull-Rom native-resolution history reprojection, thin-edge ridge
    variance expansion + depth-discontinuity disocclusion tightening in YCoCg, `2×2` reactive-mask
    blending for transparents/water/particles, and a dedicated non-compounding reversible HDR
    Lottes `RCAS` sharpening finish pass that rests at `0%` GPU once converged.
- **Interactive Showcase (`examples/scenes` & `rune-embed`):** Added the `tsr-upscale`
  (**TSR Super-Resolution**) architectural atrium feature scene with perforated brass filigree
  gratings, sub-pixel vertical railings, marble-and-brass mosaic flooring, a rotating kinetic
  astrolabe, and live preset / `RCAS` / pixel-savings controls.
