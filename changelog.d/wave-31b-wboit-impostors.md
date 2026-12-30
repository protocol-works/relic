# Wave 31B — Weighted Blended Order-Independent Transparency & Octahedral Foliage Impostors

- **Weighted Blended Order-Independent Transparency (`relic-core`, `relic-render`, `relic`):**
  added opt-in `OitMode` (`Sorted` default, `WeightedBlended`) on `Scene` and `Renderer`, using
  McGuire & Bavoil (2013) dual-target MRT (`WBOIT_ACCUM_FORMAT = Rgba16Float` with `(One, One)`
  additive blend and `WBOIT_REVEAL_FORMAT = R8Unorm` with `(Zero, OneMinusSrc)` multiplicative
  revealage, `LessEqual` depth test, `depth_write_enabled: false`, `1×` and `4×` MSAA resolve)
  followed by a fullscreen premultiplied-alpha composite pass across all 7 `MeshShadingProfile`
  variants and `SpritePass` so intersecting translucent glass, smoke, and foliage render with zero
  draw-order or camera-orbit sorting popping on `wgpu::Features::empty()`.
- **Octahedral & Hemioctahedral Impostors (`relic-core`, `relic-render`, `relic`):** added
  `oct_encode` / `oct_decode`, `hemi_oct_encode` / `hemi_oct_decode`, `OctahedralMode`,
  `OctahedralBlend` (3-cell simplex barycentric weights), deterministic CPU `2×` supersampled
  multi-view `ImpostorAtlas` baker (`ImpostorBakeConfig`, `ImpostorBakePart`) with 8-connected
  border dilation, scene attachments (`OctahedralImpostor`, `ImpostorInstance`,
  `Scene::add_impostor`), and hardware-instanced `ImpostorPass` (`GpuImpostorAtlas`,
  `GpuImpostorInstance`, `ImpostorUniforms`) rendering distant trees and props as single 4-vertex
  quads (`2` triangles/instance) with 3-cell barycentric view blending, ray-plane depth parallax,
  dynamic 3D normal PBR/translucency lighting, directional CSM shadows, and `@builtin(frag_depth)`
  depth perturbation.
- **Cross-backend WGSL & headless GPU verification (`relic-render`):** added WBOIT and octahedral
  impostor shaders to `wgsl_cross_backend_tests` (MSL + SPIR-V + HLSL) and added unit + headless
  GPU integration tests (`crates/relic-render/tests/wboit_impostors.rs`).
