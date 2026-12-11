# Architecture

Relic is four crates with strictly one-directional dependencies:

```mermaid
flowchart LR
    core["relic-core<br/>glam only"]
    physics["relic-physics<br/>glam + core"]
    render["relic-render<br/>wgpu + bytemuck + core"]
    facade["relic<br/>facade + prelude"]
    examples["examples/scenes, demo, hello, hero, rune-embed"]
    core --> physics
    core --> render
    core --> facade
    physics --> facade
    render --> facade
    facade --> examples
```

| Crate | Owns | Must not |
|-------|------|----------|
| `relic-core` | `Scene`, `Group`, `Mesh`, `SkinnedMesh`, `Lod`, `Sprite`, `LineSegments`, `Points`, `RibbonCurve`, `SceneGraph`, `Transform`, `Camera` (`PerspectiveCamera`, `OrthographicCamera`), `Ray`, `Raycaster` (`Aabb`, `Collider`, Möller–Trumbore `TriangleHit`, 12-bin SAH `Bvh`), `Frustum` & `bounding_sphere_of_aabb`, `MorphTarget`, `Skeleton` & `normalize_skin_weights`, `AnimationClip` / `KeyframeTrack` / `AnimationMixer`, Wavefront `.obj`/`.mtl`, glTF 2.0 / `.glb` (`GlbBuilder`), Stanford `.ply` (`PlyAsset`), 3D Gaussian Splatting `.ply` / `.splat` (`GaussianSplatCloud`, `SplatDepthSorter`), & Radiance `.hdr` (`RGBE`) loaders, `GltfExporter` / `write_glb` `Scene` → `.glb` export, zero-dependency PNG codec (`encode_png` / `decode_png`), HDR `EnvironmentMap` & `EnvironmentConfig`, `TransformControls` 3D gizmos, `BoxHelper` / `SkeletonHelper` / `LightHelper` / `BvhHelper`, BVH `DecalGeometry`, `AnchorProjection` 3D→2D pins, procedural `Geometry`, `Curve` / `CurvePath` / `CurveFrames`, `Path2D` / `Shape2D` (ear-clipping `triangulate_polygon`), `ExtrudeGeometry` / `TubeGeometry` / `LatheGeometry`, TrueType `Font` outlines with extruded `TextGeometry` & `SdfFontAtlas` labels, `Texture2D`, `StandardMaterial` / `PhysicalMaterial`, `ShaderMaterial`, `BlendMode`, `AmbientLight`, `HemisphereLight`, `DirectionalLight` (with CSM), `PointLight` (with 6-face shadows), `SpotLight`, `Fog`, color & math helpers | depend on a GPU or windowing crate |
| `relic-physics` | Deterministic `PhysicsWorld` (`RigidBody`, `PhysicsShape::{Sphere, Box, Capsule, TriMesh}`, sweep-and-prune, SAT/BVH `ContactManifold`s, PGS friction/Baumgarte solver, `DistanceJoint`, `HingeJoint`, raycast/sweep/character/vehicle queries, `sync_to_scene`), `SpringValue`, `SpringVec3`, `SpringCamera`, `MapControls` / `ArcballControls` / `FlyControls` camera rigs | depend on a GPU crate, read clocks, or use global RNG — `dt` is always an argument |
| `relic-render` | High-level `Renderer` & `RenderStats`, zero-copy `EmbeddedViewport`, GPU `IblCache` / `SkyboxPass`, 5-mip `TransmissionGrabChain` screen-space refraction, HDR `EffectComposer` (`PostProcessConfig`, `ToneMapping`, `BloomConfig`, `SsaoConfig`, `OutlineConfig`), 16-tile `4096²` `ShadowAtlas` / `ShadowPass` (CSM + spot + 6-face point shadows + cutout), `InstancedMeshPass`, `SkinnedMeshPass`, `ShaderPass`, `SpritePass`, `LinePass`, `PointsPass`, `SplatPass` / `SplatMesh` (depth-sorted anisotropic 3D Gaussian splats; CPU radix sort, or GPU counting sort with `--features compute`), `RibbonPass`, `GpuTexture2D` / `DefaultTextures`, `OffscreenTarget`, `BlitPass`, `GpuContext`, plus opt-in `#[cfg(feature = "compute")]` zero-copy `GpuParticleSystem` (1M+) & `GpuSpringCloth` | request optional `wgpu::Features`, use storage buffers in the default build, use push constants, or call backend-specific APIs |
| `relic` | re-exports + `prelude` | contain logic |

## Coordinate conventions

- **World:** right-handed, `+Y` up, cameras look down `-Z` by default. Clip depth is `0..=1`
  (wgpu / WebGPU). Screen pixels have a top-left origin.
- **Meshes:** all procedural geometries (`box_mesh`, `sphere_mesh`, `plane_mesh`) are centered at
  their local origin (`plane_mesh` lies on `Y = 0` with `+Y` normal) and wind front faces
  counter-clockwise outward.
- **Colors:** GPU passes shade in **linear** light. High-level builders (`Scene::with_background`,
  `StandardMaterial::from_hex`, `AmbientLight::new`, `Fog::new`) convert sRGB `0xRRGGBB` literals
  automatically via `color::srgb_to_linear`.

## Rendering & shading model

`Renderer` evaluates a `Scene`'s `SceneGraph` world matrices in one `O(n)` topological sweep,
extracts `Frustum::from_camera(camera)` to cull off-camera objects (`frustum_culled == true`),
evaluates visible `LodEntry` distance tiers directly into hardware-instanced `InstancedMeshPass`
draws, updates morphed mesh buffers only when `morph_generation` changes, and evaluates 64-joint
`Skeleton` palettes for `SkinnedMeshPass`. Boxes, spheres, and planes share unit meshes scaled per
instance; cylinders, cones, tori, and capsules share one batch per exact parameter set; custom
`MeshData` batches per `Arc`. Textures upload once per `Texture2D::content_id`, and material bind
groups are cached per texture combination (unused GPU resources are evicted after 240 frames). Every
frame populates `RenderStats` (`draw_calls`, `instances`, `culled_meshes`, `active_lods`,
`triangles`, `active_lights`, `shadow_tiles`, `particles`, `sprites`, `lines`, `cached_batches`,
`cached_textures`) and records:

1. **Shadow pass** (`ShadowAtlas` + `ShadowPass` + `SkinnedMeshPass`) — up to 16 shadow-map tiles
   (`MAX_SHADOW_MAPS = 16`) inside one `4096²` `Depth32Float` atlas (`1×1`, `2×2`, `3×3`, or `4×4`
   subdivision): `1..=4`-cascade practical-split Cascaded Shadow Maps (`csm_directional_matrices`,
   with smooth cross-cascade blending), spot-light perspective cones, and 6-face omnidirectional
   `PointLight` cubemap shadows (`point_light_shadow_matrices`). Alpha-masked casters
   (`material.alpha_cutoff > 0.0`) sample their albedo texture inside `ShadowPass`'s cutout
   pipeline so perforated lattices and decals cast exact cutout shadows.
2. **Opaque & skybox phase** into the `OffscreenTarget` (`Rgba8UnormSrgb` for direct LDR or
   `Rgba16Float` when driving `EffectComposer`, + `Depth32Float`, 4× MSAA by default): PBR and
   alpha-cutout batches grouped by `(geometry, MeshPipelineKey, 5-slot material textures)`, opaque
   `SkinnedMesh` draws, opaque `ShaderMaterial` meshes (`ShaderPass`), opaque `LineSegments`, and
   `SkyboxPass` (sampling the `IblCache` prefiltered HDR environment cubemap with configurable yaw,
   intensity, and mip blur).
3. **Screen-space refractive transmission & transparent phase** — when visible transmissive meshes
   (`material.transmission > 0.0`) exist, Pass 1 preserves MSAA attachments and resolves opaque +
   skybox color into `TransmissionGrabChain`'s 5-mip `Rgba16Float` pyramid; Pass 2 reloads MSAA
   color + depth (`LoadOp::Load`), draws back-to-front sorted refractive meshes (Snell's law +
   roughness-driven mip LOD + Beer-like tinting), and then draws back-to-front sorted translucent
   PBR/skinned/shader/sprite draws, translucent lines, `PointsPass` particles, `RibbonPass` curves,
   and optional zero-copy custom GPU draws (`GpuSpringCloth` & `GpuParticleSystem`).
4. **Optional HDR post-processing & selection outlines** (`EffectComposer` via
   `Renderer::render_with_composer` or `EmbeddedViewport::set_post_processing(Some(cfg))`) — renders
   in linear HDR (`hdr_output = true`), stamps any `Scene::outlined_nodes` (instanced and skinned)
   into `composer`'s `Rgba8Unorm` silhouette mask (`OUTLINE_MASK_FORMAT`), reconstructs view-space
   depth for 16-sample hemisphere **SSAO** + bilateral blur, extracts highlights across a 5-mip
   Jimenez **Bloom** pyramid, applies **Exposure** + **ToneMapping** (`Aces`, `AgX`, `Reinhard`, or
   `None`) + sRGB OETF, runs **FXAA 3.11**, and composites anti-aliased **Selection Outlines**
   (`OutlineConfig`).

Lighting supports up to 128 lights per frame (`MAX_LIGHTS = 128`): the primary and extra directional
lights and spot lights first (so shadow casters are never truncated), then the hemisphere light and
point lights.

### Cook-Torrance GGX & PhysicalMaterial shading

Each `InstanceData` carries its own 144-byte (`9 × 16 B`) transform + `StandardMaterial` /
`PhysicalMaterial` parameters (`color`, `metallic`, `roughness`, `emissive`, `rim`, `clearcoat`,
`clearcoat_roughness`, `transmission`, `ior`, `thickness`, `sheen`, `sheen_roughness`, `ao_intensity`,
`alpha_cutoff`). The fragment shader evaluates:

- **Direct & physical lobe lighting:** Cook-Torrance GGX (`D_GGX` + Smith Schlick-GGX + IOR-derived
  Schlick Fresnel `F0`), energy-conserving secondary `IOR 1.5` GGX clearcoat lacquer, and
  Charlie/Neubelt retro-reflective cloth sheen across up to 128 dynamic directional, spot, point,
  and hemisphere lights.
- **Split-sum GPU cubemap & fallback studio IBL:** samples `IblCache`'s `128×128` split-sum GGX +
  Charlie sheen BRDF LUT, `128²` 6-mip prefiltered specular cubemap, and `32²` diffuse irradiance
  cubemap when `Scene::environment` is configured, falling back automatically to an analytic
  hemisphere + softbox reflection model when no HDR environment map is set.
- **Screen-space refractive transmission:** 3D Snell refraction (`refract(-V, N, 1 / ior)` ×
  `thickness`) sampling `TransmissionGrabChain`'s 5-mip roughness-blurred `Rgba16Float` grab pyramid.
- **Material maps & alpha cutout:** sRGB albedo / emissive and linear roughness (green) + ambient
  occlusion (red) maps, cotangent-frame tangent-space normal maps (sampled unconditionally in uniform
  control flow), and `alpha_cutoff` fragment discard in both camera and shadow cutout passes.
- **Shadows:** 3×3 9-tap hardware PCF (`textureSampleCompareLevel`) across 1..=4 cascade CSM
  directional slots, perspective spot cones, and 6-face omnidirectional `PointLight` cubemap slots.
- **HDR / LDR output:** emits raw linear HDR radiance when driving `EffectComposer`, or built-in
  filmic highlight rolloff for direct LDR rendering, followed by linear distance fog.

To present into a window or UI framework (such as `winit` or Rune's `Compositor<S>`), use
`EmbeddedViewport` (`encode_frame` + `blit`, which owns `Renderer` + auto-resizing
`OffscreenTarget` + `BlitPass`) or bind `target.resolve_view()` directly to a `BlitPass`.

## Physics & opt-in WebGPU compute model

`PhysicsWorld` integrates rigid bodies (`Dynamic`, `Kinematic`, `Static`) deterministically with
fixed `≤ 1/240 s` sub-steps: `+X` sweep-and-prune broadphase, exact `Sphere` / 4-point SAT `Box` /
`Capsule` / `O(log N)` BVH concave `TriMesh` contact manifolds, warm-started Projected Gauss–Seidel
velocity & Baumgarte position solvers, `DistanceJoint` & `HingeJoint` constraints, island sleeping,
spatial queries (`raycast`, `sweep_sphere`, `move_character`, `sample_vehicle_wheel`), and
`sync_to_scene`. `SpringValue` and `SpringVec3` integrate 1D/3D damped springs with the same fixed
sub-step determinism.

When compiled with `--features compute` (opt-in on `relic-render` / `relic`, still requiring zero
optional `wgpu::Features`), `GpuParticleSystem` steps **1,000,000+** 3D curl-noise / depth-colliding
particles in `@workgroup_size(256)` compute and draws them zero-copy from the same
`STORAGE | VERTEX` buffer, while `GpuSpringCloth` simulates 12-neighbor Hooke cloth sheets and
reconstructs smooth normals on the GPU with zero CPU readback.

## Testing strategy

- CPU logic (`Scene` hierarchy, `Scene::pick`, 12-bin SAH `Bvh` equivalence with brute-force
  triangle picking, `Frustum` culling, `Lod` selection, `AnimationMixer` keyframes & crossfades,
  64-joint `SkinnedMesh` & `MorphTarget` deformation, `.obj`/`.mtl`, glTF 2.0 / `.glb`, `.ply` / `.splat` (all three PLY encodings,
  malformed and hostile input, splat depth ordering), and Radiance
  `.hdr` (`RGBE`) parsing/round-trips, `Scene` → `write_glb` → `parse_glb` export round-trips, PNG
  encode/decode, `TransformControls` gizmo math, BVH `DecalGeometry`,
  `project_anchor` occlusion, `PhysicsWorld` bit-exact determinism / 5-box SAT stacking / joints /
  queries, geometry winding, color/math, spring convergence) is unit tested in `relic-core` and
  `relic-physics` and runs everywhere without a GPU.
- GPU tests in `relic-render` create a `GpuContext::headless()` and **return early when no adapter
  exists**, so headless CI runners stay green while machines with GPUs exercise 1×/4× MSAA
  rendering, `BlitPass` compositing, opt-in `--features compute` 1M+ zero-copy particles & spring
  cloth, and pixel readback. `tests/gpu_smoke.rs` drives complete `Scene` + `Renderer` frames and
  asserts on pixels: split-sum IBL & blurred skyboxes, 1×/4× MSAA refractive glass & clearcoat,
  alpha-cutout shadows, 3-cascade CSM + 6-face omnidirectional `PointLight` shadows, gold selection
  outlines, BVH decals + `PhysicsWorld::sync_to_scene`, imported `.glb` skeletal animation + morph
  targets casting live PCF shadows, `EffectComposer` & `EmbeddedViewport` HDR Bloom / SSAO /
  ACES-vs-AgX ToneMapping / FXAA, camera frustum culling preserving off-camera shadow casters,
  3-tier `Lod` switching, back-to-front alpha ordering, custom WGSL shaders, texture maps, sprites,
  lines, wireframes, points, and Tier-1 primitives.
