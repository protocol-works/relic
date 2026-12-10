# relic-render

Portable `wgpu` rendering passes, post-processing, and high-level `Renderer` for
[Relic](https://github.com/protocol-works/relic):

* `Renderer` & `RenderStats` — Three.js-style hardware-instanced batching, camera & shadow frustum
  culling, `Lod` selection, 128-light PBR, 2-pass screen-space refractive transmission, and
  `SkinnedMeshPass` skeletal animation over a `relic_core::Scene`.
* `EmbeddedViewport` — turnkey zero-copy offscreen 3D viewport (`encode_frame` + `blit` with
  auto-resize, 4× MSAA resolve, and optional HDR `EffectComposer`) for UI compositors and windows.
* `IblCache`, `SkyboxPass`, & `TransmissionGrabChain` — GPU split-sum GGX + Charlie sheen BRDF LUT,
  `128²` 6-mip prefiltered specular & `32²` diffuse irradiance cubemaps, HDR skybox blur, and 5-mip
  screen-space refraction pyramid (`1×` and `4×` MSAA).
* `ShadowAtlas` & `ShadowPass` — 16-tile `4096²` PCF shadow atlas supporting `1..=4` cascade CSM,
  spot cones, 6-face omnidirectional `PointLight` shadows, and `alpha_cutoff` cutout casters.
* `EffectComposer` — `Rgba16Float` HDR post-processing: SSAO, 5-mip Jimenez Bloom, ACES / AgX /
  Reinhard `ToneMapping`, FXAA 3.11, and `OutlineConfig` silhouette selection outlines.
* `SplatPass` & `SplatMesh` — anisotropic 3D Gaussian splats: depth-sorted instanced screen-space
  ellipses that depth-test against the scene (CPU radix sort, or a GPU sort with `compute`).
* Opt-in `compute` feature — zero-copy **1,000,000+ `GpuParticleSystem`** & **`GpuSpringCloth`**.

Requires only `wgpu::Features::empty()` (uniform-only default build; runtime `supports_compute`
fallback with `--features compute`) — runs on Metal, Vulkan, DX12, and WebGPU with
`#![forbid(unsafe_code)]`.

See the [crate docs](https://docs.rs/relic-render) and [ARCHITECTURE.md](../../ARCHITECTURE.md).
Licensed under MIT OR Apache-2.0.
