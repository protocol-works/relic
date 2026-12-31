# Wave 33A: Curve-Driven VFX System — Flipbook Blending, Velocity-Stretched Billboards, Soft Depth-Fade & Lit Smoke

- **`relic-core::vfx` (`VfxConfig`, `VfxEmitter`, `VfxParticle`, `VfxColorCurve`, `VfxSizeCurve`, `VfxBlendMode::{Alpha, Additive, Premultiplied}`, `VfxAlignment::{CameraFacing, VelocityStretched}`, `FlipbookAtlas`):**
  - Deterministic, zero-steady-state-allocation CPU emitter simulation (`step(dt)` / `Scene::step_vfx(dt)` driven solely by `relic_core::math::hash`) with inline keyframed color/opacity and size-over-life curves, gravity, exponential air drag, 3D curl-like turbulence, and sprite-sheet flipbook frame progression.
  - Attachable to any node hierarchy via `Scene::add_vfx_emitter` / `Scene::add_vfx_emitter_to` with zero simulation or GPU overhead when empty.
- **`relic-render::vfx` (`VfxPass`, `VfxInstance`, `VfxUniforms`):**
  - Hardware-instanced camera-facing and velocity-stretched billboards on `wgpu::Features::empty()` with portable WGSL verified across Metal (MSL), Vulkan (SPIR-V), and DirectX 12 (HLSL).
  - Half-texel-clamped flipbook frame cross-fading (`floor(f)` ↔ `ceil(f)`), resolved `Depth32Float` soft depth-fade (`soft_fade_distance`) eliminating hard wall/floor intersection seams, and spherical-impostor directional wrap + hemisphere + Beer-Lambert backlighting (`lit_factor`) across direct LDR and `EffectComposer` HDR targets with `ColorHook` support.
- **`relic-example-scenes` & `rune-embed` (`--scene vfx-particles`):**
  - Interactive **VFX Particles** twilight forge courtyard feature scene (`VfxParticlesCourtyard`) showcasing `4×4` cross-faded additive flipbook fire flames, a rising Beer-Lambert directional-lit smoke plume soft depth-faded against stone arches, velocity-stretched hot sparks, and drifting low ground mist with live **Soft depth-fade**, **Smoke lighting**, **Wind & turbulence**, and **Emission rate** controls.
