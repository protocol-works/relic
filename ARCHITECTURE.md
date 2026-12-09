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
| `relic-core` | `Scene`, `Group`, `Mesh`, `SkinnedMesh`, `Lod`, `Sprite`, `LineSegments`, `Points`, `RibbonCurve`, `SceneGraph`, `Transform`, `Camera` (`PerspectiveCamera`, `OrthographicCamera`), `Ray`, `Raycaster` (`Aabb`, `Collider`, Möller–Trumbore `TriangleHit`, 12-bin SAH `Bvh`), `Frustum` & `bounding_sphere_of_aabb`, `MorphTarget`, `Skeleton` & `normalize_skin_weights`, `AnimationClip` / `KeyframeTrack` / `AnimationMixer`, Wavefront `.obj`/`.mtl` & glTF 2.0 / `.glb` loaders (`GlbBuilder`), procedural `Geometry` (`Box`, `Sphere`, `Plane`, `Cylinder`, `Cone`, `Torus`, `Capsule`, `MeshData`), `Texture2D`, `StandardMaterial`, `ShaderMaterial`, `BlendMode`, `AmbientLight`, `HemisphereLight`, `DirectionalLight`, `PointLight`, `SpotLight`, `Fog`, color & math helpers | depend on a GPU or windowing crate |
| `relic-physics` | `SpringValue`, `SpringVec3`, `SpringCamera` | read clocks or global RNG — `dt` is always an argument |
| `relic-render` | High-level `Renderer` & `RenderStats`, zero-copy `EmbeddedViewport`, HDR `EffectComposer` (`PostProcessConfig`, `ToneMapping`, `BloomConfig`, `SsaoConfig`), low-level `InstancedMeshPass`, `SkinnedMeshPass`, `ShadowAtlas` / `ShadowPass`, `ShaderPass`, `SpritePass`, `LinePass`, `PointsPass`, `RibbonPass`, `GpuTexture2D` / `DefaultTextures`, `CameraBinding`, `OffscreenTarget`, `BlitPass`, `GpuContext` | request optional `wgpu::Features`, use storage buffers or push constants, call backend-specific APIs |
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

1. **Shadow pass** (`ShadowAtlas` + `ShadowPass` + `SkinnedMeshPass`) — up to 4 shadow-casting
   directional/spot lights each get a tile of one 2048² `Depth32Float` atlas (full atlas for one
   caster, 2×2 quadrants for 2–4). Directional frusta auto-fit the bounding sphere of opaque casters
   (planes excluded, radius ≥ 2.5) unless `shadow_extent > 0`; spot lights use a perspective frustum
   over their cone. Shadow casters are culled against each slot's `Frustum::from_view_proj(light_vp)`
   rather than the camera frustum, so off-camera objects continue casting shadows into view.
2. **Opaque phase** into the `OffscreenTarget` (`Rgba8UnormSrgb` for direct LDR or `Rgba16Float`
   when driving `EffectComposer`, + `Depth32Float`, 4× MSAA by default): PBR batches grouped by
   `(geometry, MeshPipelineKey, material textures)`, opaque `SkinnedMesh` draws, opaque
   `ShaderMaterial` meshes (`ShaderPass`), then opaque `LineSegments` and wireframes (`LinePass`).
3. **Transparent phase** — translucent PBR meshes, translucent `SkinnedMesh` draws, translucent
   custom-shader meshes, and sprites (`SpritePass`) sorted back-to-front by
   `(center - eye) · forward` (stable index tie-break); adjacent draws sharing pass, batch,
   pipeline, and bind group coalesce into one call without reordering. Then translucent/additive
   lines, `PointsPass` particles, and `RibbonPass` curves.
4. **Optional HDR post-processing** (`EffectComposer` via `Renderer::render_with_composer` or
   `EmbeddedViewport::set_post_processing(Some(cfg))`) — renders the scene with linear HDR output
   (`hdr_output = true`, disabling in-shader filmic compression) into `composer.hdr_target()`,
   reconstructs view-space positions/normals from `Depth32Float` for 16-sample hemisphere **SSAO** +
   depth-aware bilateral blur, extracts soft-knee highlights across a 5-mip Jimenez 13-tap
   downsample / 9-tap tent upsample **Bloom** pyramid, applies **Exposure** + **ToneMapping**
   (`ToneMapping::Aces`, `AgX`, `Reinhard`, or `None`) + sRGB OETF, and finishes with **FXAA 3.11**.

Lighting supports up to 128 lights per frame (`MAX_LIGHTS = 128`): the primary and extra directional
lights and spot lights first (so shadow casters are never truncated), then the hemisphere light and
point lights.

### Cook-Torrance GGX material shading

Each `InstanceData` carries its own 80-byte transform + `StandardMaterial` (`color`, `metallic`,
`roughness`, `emissive`, `rim`). The fragment shader evaluates:

- **Direct lighting:** Cook-Torrance GGX (`D_GGX` + Smith Schlick-GGX + Schlick Fresnel, with
  `F0 = mix(0.045, albedo, metallic)`) across a warm directional key light and a cool counter-fill
  rim light.
- **Analytic studio IBL:** hemisphere diffuse irradiance + roughness-filtered softbox reflection
  along `reflect(-V, N)` so polished metals (`Liquid Gold`, `Brushed Chrome`, `Burnished Copper`)
  and glazed dielectrics (`Satin Ceramic`) read cleanly without external cubemap assets.
- **Material maps:** sRGB albedo / emissive and linear roughness (green channel) maps, plus
  tangent-space normal maps using screen-space derivative (cotangent-frame) tangents, so every
  geometry supports normal mapping without stored tangents.
- **Shadows:** 3×3 9-tap hardware PCF (`textureSampleCompareLevel`) with normal-offset and
  slope-scaled receiver bias; receivers outside a light's frustum are lit.
- **Filmic highlight rolloff** followed by linear distance fog.

To present into a window or UI framework (such as `winit` or Rune's `Compositor<S>`), use
`EmbeddedViewport` (`encode_frame` + `blit`, which owns `Renderer` + auto-resizing
`OffscreenTarget` + `BlitPass`) or bind `target.resolve_view()` directly to a `BlitPass`.

## Physics model

`SpringValue` and `SpringVec3` integrate damped Hooke's-law springs semi-implicitly with fixed
`≤ 1/240 s` sub-steps, supporting both critically damped motion (`SpringValue::critical`, zero
overshoot) and underdamped elastic bounce (`SpringValue::underdamped`). Identical `dt` sequences
produce identical results on every platform.

## Testing strategy

- CPU logic (`Scene` hierarchy, `Scene::pick`, 12-bin SAH `Bvh` equivalence with brute-force
  triangle picking, `Frustum` culling, `Lod` selection, `AnimationMixer` keyframes & crossfades,
  64-joint `SkinnedMesh` & `MorphTarget` deformation, `.obj`/`.mtl` and glTF 2.0 / `.glb` parsing &
  animated instantiation, geometry winding, color/math, spring convergence) is unit tested in
  `relic-core` and `relic-physics` and runs everywhere without a GPU.
- GPU tests in `relic-render` create a `GpuContext::headless()` and **return early when no adapter
  exists**, so headless CI runners stay green while machines with GPUs exercise 1×/4× MSAA
  rendering, `BlitPass` compositing, and pixel readback. `tests/gpu_smoke.rs` drives complete
  `Scene` + `Renderer` frames and asserts on pixels: PCF shadow darkening under multiple lights,
  imported `.glb` skeletal animation + morph targets casting live PCF shadows, `EffectComposer` &
  `EmbeddedViewport` HDR Bloom / SSAO / ACES-vs-AgX ToneMapping / FXAA, camera frustum culling
  preserving off-camera shadow casters, 3-tier `Lod` switching, view-dependent back-to-front alpha
  ordering, custom WGSL shaders, texture maps, sprites, lines, wireframes, points, and the Tier-1
  primitives.
