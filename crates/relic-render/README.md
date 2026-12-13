# relic-render

The portable `wgpu` renderer for [Relic](https://github.com/protocol-works/relic). Default builds
request `wgpu::Features::empty()` and use only uniform buffers, so they run on Metal, Vulkan, DX12
and WebGPU, with `#![forbid(unsafe_code)]`.

- **`Renderer`:** draws a `relic_core::Scene` with hardware-instanced batching, frustum culling,
  `Lod` selection, PBR lighting with clustered light culling, skinned meshes and screen-space
  refraction. An `InstancedMesh` or `BatchedMesh` keeps its instances on the GPU and re-uploads only what
  changed.
  `RenderStats` reports each frame.
- **`EmbeddedViewport` and `ViewportPool`:** offscreen 3D viewports that blit into a host's own
  render pass with no pixel readback, for windows and UI compositors.
- **Offscreen views:** `RenderTarget`s shown as material maps, planar `Reflector` mirrors with
  roughness blur, and `CubeCamera` reflection probes, drawn ahead of the main view with no
  readback and released when idle. `ShadowMaterial` catchers show only the shadow cast on them.
- **Lightmaps:** a baked `Lightmap` per mesh, skinned mesh or VAT mesh, read through a second
  UV set and placed in a shared atlas per instance, so lightmapped meshes of one geometry stay
  in one batch. `InstancedMesh`, `BatchedMesh` and `Lod` nodes do not read lightmaps.
- **Irradiance volume:** `Scene::irradiance_volume`, a grid of baked probes that lights every
  mesh without a lightmap: anything that moves, and the `InstancedMesh`, `BatchedMesh` and
  `Lod` nodes that cannot take one. It is stored in a 2D atlas, so it needs no 3D texture.
  Distance fog, sprites, point clouds and compute particles can opt in to the same light,
  averaged over all directions (`Fog::with_probe_light`, `Sprite::with_probe_light`,
  `PointsMaterial::with_probe_light`, `GpuParticleParams::with_probe_light`), and custom
  shaders read it through `SHADER_PROBE_LIGHT_WGSL`.
- **Shadows:** one PCF atlas for cascaded directional, spot and six-face point-light shadows,
  including alpha-cutout casters.
- **Environment:** `IblCache` image-based lighting and a blurrable `SkyboxPass`.
- **`EffectComposer`:** HDR post-processing with SSAO, bloom, ACES / AgX / Reinhard tone mapping,
  FXAA and selection outlines. Contact shadows, screen-space reflections, volumetric light
  shafts, depth of field and SMAA are opt-in through `PostProcessConfig` and allocate nothing
  until enabled. Film grain and a vignette are opt-in too, as part of the tone-mapping pass.
- **`SplatPass`:** depth-sorted anisotropic Gaussian splats that depth-test against the scene.
- **`GpuContext`:** device setup, headless or windowed. Optional features such as compressed
  textures are opt-in through `GpuContextOptions` and masked by what the adapter offers.
- **`compute` feature:** `GpuParticleSystem` and `GpuSpringCloth`, simulated in compute shaders,
  with a runtime fallback where compute is unavailable.

See [ARCHITECTURE.md](../../ARCHITECTURE.md#one-frame) for the pass order. Licensed under
MIT OR Apache-2.0.
