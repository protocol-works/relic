# relic-render

The portable `wgpu` renderer for [Relic](https://github.com/protocol-works/relic). Default builds
request `wgpu::Features::empty()` and use only uniform buffers, so they run on Metal, Vulkan, DX12
and WebGPU, with `#![forbid(unsafe_code)]`.

- **`Renderer`:** draws a `relic_core::Scene` with hardware-instanced batching, frustum culling,
  `Lod` selection, PBR lighting with clustered light culling, skinned meshes and screen-space
  refraction. `InstancedMesh` and `BatchedMesh` nodes keep their instances on the GPU and re-upload
  only what changed. `RenderStats` reports each frame, and with timings on
  (`Renderer::set_gpu_timings`) `GpuTimings` reports each pass's GPU time.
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
- **Foliage and thin surfaces:** alpha-tested materials discard below their cutoff, or with
  `StandardMaterial::with_alpha_to_coverage` write multisample coverage for anti-aliased edges.
  `with_translucency` lets light through leaves, paper and cloth lit from behind.
- **Shadows:** one PCF atlas for cascaded directional, spot and six-face point-light shadows,
  including alpha-cutout casters.
- **Environment:** `IblCache` image-based lighting and a blurrable `SkyboxPass`.
- **`EffectComposer`:** HDR post-processing with SSAO, bloom, ACES / AgX / Reinhard tone mapping,
  FXAA and selection outlines. Contact shadows, screen-space reflections, light shafts, depth of
  field, SMAA, film grain and a vignette are opt-in through `PostProcessConfig` and allocate
  nothing until enabled.
- **Temporal anti-aliasing:** `PostProcessConfig::with_taa(TaaConfig::new())`, off by default. It
  resolves thin wires, alpha-cut fences and small highlights that FXAA and SMAA leave crawling, at
  the cost of a resolve pass, a velocity target and two HDR textures for its output and history,
  plus a velocity prepass that redraws the meshes that moved, in frames where any did. It converges
  over one pass through its jitter sequence (16 frames by default) and then rests: hosts that keep
  drawing while `EffectComposer::taa_settling()` is `true` stop once it is `false`, a redraw with
  nothing changed keeps it `false`, and motion or an edit to the scene or to the post settings
  before the resolve starts one more pass (ARCHITECTURE.md tables what is compared). Call
  `note_taa_content_changed` when what custom draws, splats or compute particles draw changes,
  or mark moving ones through `encode_with_composer_and_reactive_draws`
  (`GpuParticleSystem::draw_taa_mask`, `GpuSpringCloth::draw_taa_mask`) so they leave no trails.
  `ViewportPool::settle_slot_taa` converges a viewport before a single-frame capture, and
  `reset_taa_history` drops the history on a cut the camera check cannot see, such as a scene
  switch. Limits: skinned, morphed, VAT, `InstancedMesh` and `BatchedMesh` geometry and custom
  shaders are reprojected by camera motion only, so their own motion relies on history clipping and
  may soften; custom draws (splats, compute particles) use the unjittered camera and get no
  anti-aliasing from TAA, and trail while they move unless marked or noted; and highlights thinner than a pixel come
  out dimmer than in a supersampled image.
- **Temporal upscaling:** `TaaConfig::new().with_upscaling(true)` with
  `EffectComposer::set_render_scale` (or `ViewportPool::set_render_scale`) renders the scene and
  the stages before the TAA resolve at the lower resolution and reconstructs the full one from
  the jittered frames, with a longer jitter sequence and mesh materials' textures sampled at the
  full resolution's sharpness. At 50% it comes close to native TAA, where stretching a half-resolution
  frame blurs thin detail. ARCHITECTURE.md lists which stages run at which resolution. Without
  TAA the flag does nothing.
- **GPU timings:** opt in with `GpuContextOptions::with_gpu_timings` (or
  `supported_gpu_timing_features` on your own device) and `Renderer::set_gpu_timings(queue, true)`;
  `Renderer::gpu_timings()` then lists the milliseconds of each pass by name (shadow maps,
  scene, SSAO, TAA resolve, bloom, tone map, ...) a few frames after they ran, read back without
  stalling. Each pass is charged only the time it ran past the passes before it, so passes that
  overlap on tiled GPUs are not counted twice. Where the adapter has no timestamp queries (many
  browsers) it reports nothing, and while off it records no queries and allocates nothing.
- **`SplatPass`:** depth-sorted anisotropic Gaussian splats that depth-test against the scene.
- **`GpuContext`:** device setup, headless or windowed. Optional features such as compressed
  textures are opt-in through `GpuContextOptions` and masked by what the adapter offers.
- **`compute` feature:** `GpuParticleSystem` and `GpuSpringCloth`, simulated in compute shaders,
  with a runtime fallback where compute is unavailable.

See [ARCHITECTURE.md](../../ARCHITECTURE.md#one-frame) for the pass order. Licensed under
MIT OR Apache-2.0.
