# relic-render

The portable `rune-gpu` + `rune-wgsl` renderer (re-exported as `relic_render::wgpu`) for [Relic](https://github.com/protocol-works/relic). Default builds
request `wgpu::Features::empty()` and use only uniform buffers, so they run on Metal, Vulkan, DX12
and WebGPU, with `#![forbid(unsafe_code)]`.

- **`Renderer`:** draws a `relic_core::Scene` with sorted hardware-instanced batching, frustum
  culling, `Lod` selection (distance, screen-height, dithered cross-fade, per-instance), PBR
  lighting (multi-scattering GGX, wetness, stochastic glints, hex-tiling) with clustered light
  culling, skinned meshes and screen-space refraction. `InstancedMesh` and `BatchedMesh` nodes keep
  their instances on the GPU and re-upload only what changed. `Renderer::warm_scene` stages
  pre-warming ahead of frame 0, `TextureBudget` bounds texture memory, `RenderStats` reports each
  frame, and `GpuTimings` (`Renderer::set_gpu_timings`) reports per-pass GPU milliseconds without
  stalling.
- **`EmbeddedViewport` and `ViewportPool`:** offscreen 3D viewports that blit into a host's own
  render pass with no pixel readback, for windows and UI compositors.
- **Offscreen views:** `RenderTarget`s shown as material maps, planar `Reflector` mirrors and
  `CubeCamera` reflection probes, drawn ahead of the main view with no readback. `ShadowMaterial`
  catchers show only the shadow cast on them.
- **Water:** `Water` surfaces with scrolling ripples that distort a planar or environment
  reflection and the view of the bed, depth-based body colour, a soft shoreline and sun glitter.
- **Baked light:** a `Lightmap` per mesh, skinned mesh or VAT mesh, read through a second UV set
  (with a direction texture, normal maps keep their relief under it), and `Scene::irradiance_volume`, a grid of probes that lights everything without a lightmap
  (`InstancedMesh`, `BatchedMesh` and `Lod` nodes take the volume, never a lightmap). Fog, sprites,
  points and compute particles can opt in to the volume's light.
- **Surface detail:** `StandardMaterial::with_detail_map` tiles a finer grain over the base maps
  at its own scale, and `with_parallax` recesses the height in the normal map's alpha by
  parallax occlusion mapping, fading out with distance. Materials without either keep the plain
  lit shader.
- **Foliage and thin surfaces:** alpha-tested materials discard below their cutoff, with optional
  `with_cutout_mip_coverage` to preserve distant foliage density or `with_alpha_to_coverage` for
  multisampled edges. `with_translucency` lets light through leaves, paper and cloth lit from
  behind.
- **Shadows:** one IGN-rotated PCF atlas for cascaded directional, spot (with optional gobos) and
  six-face point-light shadows, with shadow-frustum culling and alpha-cutout casters.
- **Environment:** `IblCache` image-based lighting, procedural Rayleigh/Mie `AtmosphereConfig` sky
  and cached IBL, and a blurrable `SkyboxPass`.
- **`EffectComposer`:** HDR post-processing with SSAO (full or half resolution, multi-bounce
  coloring, or opt-in Visibility-Bitmask SSGI via `SsaoConfig::with_vbgi`), bloom, ACES / AgX /
  PBR Neutral / Reinhard tone mapping, FXAA and selection outlines. Contact shadows, screen-space
  Radiance Cascades dynamic GI (`RadianceCascadesConfig`, behind `compute`), screen-space
  reflections, sky-masked light shafts, froxel volumetric fog (`FroxelFogConfig`, behind `compute`),
  depth of field, SMAA, film grain and vignette are opt-in through `PostProcessConfig` and allocate
  nothing until enabled.
- **Temporal anti-aliasing and upscaling:** `PostProcessConfig::with_taa(TaaConfig::new())` (off by
  default) accumulates jittered frames until settled (`EffectComposer::taa_settling()`), then rests.
  With `with_upscaling(true)` and a render scale below `1` (`set_render_scale`), the scene runs at
  the lower resolution and TAA reconstructs the full output. Mark moving custom draws through
  `encode_with_composer_and_reactive_draws` or `note_taa_content_changed`; call `reset_taa_history`
  on scene cuts. See [ARCHITECTURE.md](../../ARCHITECTURE.md#temporal-anti-aliasing) for the
  change-detection table and pass resolutions.
- **`SplatPass`:** depth-sorted anisotropic Gaussian splats that depth-test against the scene.
- **`GpuContext`:** device setup, headless or windowed. Optional features (compressed textures,
  timestamp queries via `with_gpu_timings`) are opt-in through `GpuContextOptions` and masked by
  what the adapter offers.
- **`compute` feature:** `GpuParticleSystem`, `GpuSpringCloth`, `FroxelFogConfig` volumetric fog,
  and `RadianceCascadesConfig` screen-space dynamic GI, simulated in compute shaders with runtime
  fallback where compute is unavailable.

See [ARCHITECTURE.md](../../ARCHITECTURE.md#one-frame) for the pass order. Licensed under
MIT OR Apache-2.0.
