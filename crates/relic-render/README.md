# relic-render

The portable `wgpu` renderer for [Relic](https://github.com/protocol-works/relic). Default builds
request `wgpu::Features::empty()` and use only uniform buffers, so they run on Metal, Vulkan, DX12
and WebGPU, with `#![forbid(unsafe_code)]`.

- **`Renderer`:** draws a `relic_core::Scene` with hardware-instanced batching, frustum culling,
  `Lod` selection, PBR lighting with clustered light culling, skinned meshes and screen-space
  refraction. `InstancedMesh` and `BatchedMesh` nodes keep their instances on the GPU and re-upload
  only what changed. `RenderStats` reports each frame.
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
- **`SplatPass`:** depth-sorted anisotropic Gaussian splats that depth-test against the scene.
- **`GpuContext`:** device setup, headless or windowed. Optional features such as compressed
  textures are opt-in through `GpuContextOptions` and masked by what the adapter offers.
- **`compute` feature:** `GpuParticleSystem` and `GpuSpringCloth`, simulated in compute shaders,
  with a runtime fallback where compute is unavailable.

See [ARCHITECTURE.md](../../ARCHITECTURE.md#one-frame) for the pass order. Licensed under
MIT OR Apache-2.0.
