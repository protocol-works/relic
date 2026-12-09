# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added — Tier 2 (Scale, Animation, PostFX & Asset Loaders)

- `relic-core`: 12-bin Surface Area Heuristic `Bvh` (`MeshData::bvh`, `has_cached_bvh`,
  `rebuild_bvh`, O(log n) triangle raycasting); 6-plane Gribb–Hartmann `Frustum` (`from_camera`,
  `from_view_proj`, `intersects_aabb`, `intersects_sphere`), `transform_aabb`, and
  `bounding_sphere_of_aabb`; distance-switched `Lod` / `LodEntry` (`Lod::with_level`,
  `Scene::add_lod`, `add_lod_to`, `lods`, `lod_mut`, `clear_lods`, plus distance-aware `Scene::pick`
  and `Scene::raycaster`) and per-object `frustum_culled` flags; keyframe `AnimationClip` /
  `KeyframeTrack` (`Step`, `Linear`, `CubicSpline` across `Translation`, `Rotation`, `Scale`,
  `MorphWeights`, `MaterialOpacity`, and `MaterialEmissive`) and `AnimationMixer` (`play`,
  `play_once`, `play_ping_pong`, `crossfade`); `MorphTarget` (`evaluate_morph_vertices`,
  `Mesh::with_morph_targets`); 64-joint `Skeleton`, `normalize_skin_weights`, and `SkinnedMesh` /
  `SkinnedMeshEntry` (`deformed_world_mesh`, exact deformed picking); zero-dependency Wavefront
  `.obj` + `.mtl` (`parse_obj`, `parse_mtl`, `parse_obj_with_mtl`, `load_obj_from_path`,
  `ObjAsset::instantiate_into`) and glTF 2.0 / `.glb` (`parse_glb`, `parse_gltf`,
  `load_gltf_from_path`, `load_glb_from_path`, `GlbBuilder`, `GltfAsset::instantiate_into`,
  `GltfAsset::instantiate_animated_into`) loaders.
- `relic-render`: 128-light Cook-Torrance PBR (`MAX_LIGHTS = 128`); `SkinnedMeshPass` (4-bone
  linear-blend GPU vertex skinning, dynamic morph vertex updates, skeletal `ShadowAtlas` casting,
  and opaque + back-to-front transparent draws); `EffectComposer` + `PostProcessConfig` HDR
  post-processing pipeline (`Rgba16Float` 1×/4× MSAA HDR target, depth-reconstructed hemisphere
  `SsaoConfig` + depth-aware bilateral blur, 5-mip Jimenez dual-filter `BloomConfig`,
  `exposure` + `ToneMapping::{None, Reinhard, Aces, AgX}` + sRGB OETF, and quality
  `FXAA 3.11`); `Renderer` camera frustum culling & per-slot shadow frustum culling (keeping
  off-camera shadow casters active), `LodEntry` hardware-instanced batching, cached morphed mesh
  uploads, `RenderStats` frame counters (`Renderer::stats()`, `EmbeddedViewport::stats()`),
  `Renderer::{set_hdr_output, encode_with_composer, render_with_composer}`, and zero-copy
  `EmbeddedViewport::set_post_processing`.
- `relic::prelude` re-exports all Tier-2 `relic-core` and `relic-render` types.
- Examples: shared GPU/UI-free `relic-example-scenes` crate (`RelicSculpture`, `MaterialsStudio`,
  `Tier1Lab`, `Tier2Lab`, `0..=128` dynamic lights & `0..=250_000` GPU particle stress controls,
  60-frame rolling `FrameStats` & 1:1 `RenderStatsSnapshot`); new **Scene 4 `[4] Tier 2 Lab`** in
  `demo` (`4`, `--tier2`, `--scene 4`, `B` Bloom, `O` SSAO, `T` ToneMapping cycle, `F` FXAA, `C`
  animation clip crossfade, `[`/`]` exposure) and `rune-embed` (`[4] Tier 2 Lab` tab, **PostFX &
  Animation Studio** HUD card, `Lights` / `Particles` stress sliders, and `F3` 60-frame sparkline +
  live `RenderStats` overlay).

### Added — Tier 1 (Three.js parity)

- `relic-core`: `Texture2D` (procedural `checkerboard`, `uv_grid`, `radial_glow`, `normal_wave`,
  `roughness_checker`; `TextureWrap`, `TextureFilter`, O(1) `content_id`) registered via
  `Scene::add_texture`; `StandardMaterial` albedo / normal / roughness / emissive maps, UV
  transform, `opacity`, `BlendMode` (`glass`, `transparent`, `additive`), `double_sided`, and
  `wireframe`; custom WGSL `ShaderMaterial` (`from_fragment`, 16 `vec4` uniforms, 4 textures) via
  `Mesh::from_shader`; `PointLight`, `SpotLight`, `HemisphereLight`, and shadow-casting
  `DirectionalLight`; `CylinderGeometry`, `ConeGeometry`, `TorusGeometry`, `CapsuleGeometry`;
  `Sprite`, `LineSegments` (`grid`, `axes`, `wireframe`), and `Points` scene objects; exact
  Möller–Trumbore triangle picking (`TriangleHit`, `raycast_triangle`, `RayHit::{uv, normal,
  face_index}`).
- `relic-render`: multi-light (up to 16) Cook-Torrance PBR with a 2048² 2D PCF `ShadowAtlas` +
  `ShadowPass` (up to 4 shadow-casting directional/spot lights, 9-tap filtering), `GpuTexture2D` /
  `DefaultTextures` material bindings, 12 blend/depth/cull `MeshPipelineKey` permutations, custom
  WGSL `ShaderPass`, `SpritePass`, `LinePass`, and `PointsPass`.
- `Renderer` now renders the whole Tier-1 `Scene`: cached GPU textures and material bind groups,
  every geometry hardware-instanced (parametric shapes share batches per exact parameters),
  automatic shadow slot assignment with caster-fitted directional frusta, an opaque phase followed
  by a **back-to-front sorted** transparent phase (PBR, custom-shader meshes, and sprites, with
  adjacent draw coalescing), wireframes and line segments, point clouds, and ribbons. New
  `Renderer::encode_shadows` (for `prepare` + `draw` callers), `set_viewport_size`,
  `shadow_count`, `cached_batch_count`, and `cached_texture_count`.
- `relic::prelude` re-exports every Tier-1 type and pass.
- Examples: `hello` key light casts soft PCF shadows; new **Scene 3 `[3] Tier 1 Lab`** in `demo`
  (`3`, `--tier1`, `--scene 3`) and `rune-embed` (`[3] Tier 1 Lab` tab, live raycast inspector
  with face / UV / normal readout, Shadows / Wireframe / Glass & Shader / Particles toggles,
  `--snap PATH`).

### Added

- `relic-core`: Three.js-style `Scene` (`add`, `pick_screen`, `world_position`, `set_visible`,
  `with_environment_intensity`), `Group`, `Mesh` (`with_uniform_scale`), `RibbonCurve`
  (`bezier_hex`, `polyline_hex`), hierarchical `SceneGraph`, `PerspectiveCamera` /
  `OrthographicCamera`, zero-clone `Raycaster` (`Aabb` and `Sphere` colliders +
  `MeshData::local_aabb`), procedural `Geometry` builders (`BoxGeometry`, `SphereGeometry`,
  `PlaneGeometry`, `Geometry::custom`, `MeshData`), and PBR-style `StandardMaterial` presets
  (`gold`, `chrome`, `copper`, `obsidian`, `ceramic`, `amber_core`, `metal_hex`, `dielectric_hex`,
  `emissive_hex`) with tinted `AmbientLight`, `DirectionalLight`, and `Fog`.
- `relic-render`: high-level auto-growing hardware-instanced `Renderer` (`SceneRenderer`,
  `encode_into`), zero-copy `EmbeddedViewport` (`encode_frame` + `blit`) for UI compositors and
  window swapchains, Cook-Torrance GGX `InstancedMeshPass` (`ensure_capacity`, analytic studio
  reflection, directional + ambient RGB light tinting), `RibbonPass` (`ensure_capacity`, Bézier &
  polyline 3D curves), 4× MSAA `OffscreenTarget` (`ensure_size`, RGBA8 readback), `BlitPass`, and
  headless `GpuContext`.
- `relic-physics`: deterministic 1D/3D damped springs (`SpringValue`, `SpringVec3`) and
  spring-eased orbit/pan/zoom `SpringCamera` (`orbit_by`, `pan_pixels`, `zoom_by`, `fly_to`,
  `snap_to`, `with_distance_limits`, `with_fov_y`).
- `relic`: facade crate re-exporting `core`, `render`, `physics`, `glam`, `wgpu`, and `prelude`.
- Examples: `demo` (interactive 60–120fps `winit` + `wgpu` 492-ingot 3D liquid-gold `RELIC`
  sculpture with click-to-shatter / `[X]` shatter all / `[R]` spiral rebuild, 6-material PBR
  showcase, and `--snap`), `hello` (6-material studio showcase), `hero` (492-ingot 3D beveled
  liquid-gold `RELIC` poster sculpture), and `rune-embed` (standalone zero-copy Rune UI integration
  with floating obsidian-glass HUD and live PBR Material Studio sliders).

[Unreleased]: https://github.com/protocol-works/relic/commits/main
