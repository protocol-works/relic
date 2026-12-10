# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed

- `relic-render`: a wireframe mesh whose `Geometry::Custom` data was replaced could be drawn with
  the edges of a mesh that had been freed. The wireframe edge cache keys custom geometry by
  address and now keeps the mesh alive while its entry exists.

### Added — Curves, 2D Shapes & Swept / Extruded Geometry

- `relic-core` (GPU-free, `glam`-only): parametric `Curve<V>` trait (`Curve2` / `Curve3`) with
  `LineCurve`, `QuadraticBezierCurve`, `CubicBezierCurve`, `CatmullRomCurve` (centripetal / chordal
  / uniform, open or closed), `EllipseCurve`, composite `CurvePath`, `ArcLengthTable` arc-length
  parameterization (`point_at`, `spaced_points`), and twist-free parallel-transport `CurveFrames`.
- `Path2D` pen commands (`move_to`, `line_to`, `quadratic_to`, `cubic_to`, `arc`, `ellipse`,
  `spline_through`, `close`) and `Shape2D` outlines with holes (`rect`, `rounded_rect`, `circle`,
  `ellipse`, `regular_polygon`, `star`), triangulated by a boundary-conforming, spatially indexed
  ear-clipping `triangulate_polygon` (`ShapePoints`, `ShapeGeometry`, `shape_mesh`).
- `ExtrudeGeometry` / `extrude_mesh` (depth extrusion with `Bevel` chamfers or rounded rims and
  crease-angle smooth/hard normals) and `ExtrudeGeometry::along` / `extrude_along_mesh` (sweep along
  any `Curve3`, open-capped or closed), `TubeGeometry` / `tube_mesh`, and `LatheGeometry` /
  `lathe_mesh` — all watertight `MeshData` with `0..=1` UVs, outward winding, and `Bvh` picking.
- `examples/geometry` (`just geometry`): headless gallery of the new shapes rendered to PNG.

### Added — TrueType Fonts, Extruded 3D Text & SDF Labels

- `relic-core` (still `glam`-only, zero new dependencies): bounds-checked TrueType parser `Font`
  (`Font::from_bytes`, `load_font_from_path`; `.ttf` and the first face of a `.ttc`) covering
  simple and composite `glyf` outlines, Unicode `cmap` formats 0 / 4 / 6 / 12, `hmtx` advances, and
  legacy `kern` pairs. Truncated or corrupt data returns a `FontError`; `CFF` and `WOFF` fonts are
  reported as `FontError::UnsupportedOutlines`.
- `GlyphOutline` → `Path2D` / `Shape2D` conversion, and `Shape2D::from_contours` with `FillRule`
  (`EvenOdd` nesting or winding-directed `NonZero`) for grouping loose contours — glyphs or
  imported vector art — into solids with holes.
- `TextLayout` (kerning, letter spacing, line height, `TextAlign`, multi-line), `TextGeometry` /
  `text_mesh` (beveled `ExtrudeGeometry` lettering merged into one `u16`-budgeted mesh, or flat at
  zero depth) and `TextGeometry::glyphs` (one shared mesh per letter for per-letter animation).
- `SdfFontAtlas` (CPU-baked signed-distance-field glyph atlas as a `Texture2D`), `SdfTextGeometry`
  / `sdf_text_mesh` label quads, and `SdfFontAtlas::material` (alpha-tested at the outline, so
  labels stay crisp at any magnification and cast glyph-shaped shadows).
- `examples/geometry --font Font.ttf [--text TITLE]`: adds an extruded title and SDF captions.

### Added — glTF 2.0 Export & PNG Codec

- `relic-core` (`GltfExporter` / `write_glb`): serializes a `Scene`, or the subtrees selected with
  `GltfExporter::with_root`, into binary `.glb` (`write_glb`) or base64-embedded `.gltf`
  (`write_gltf`) — node hierarchy and TRS transforms, `Mesh` geometry, `MorphTarget`s and weights,
  `SkinnedMesh` + `Skeleton` skins, the finest `Lod` level, `StandardMaterial` /
  `PhysicalMaterial` with `KHR_materials_clearcoat` / `_transmission` / `_volume` / `_ior` /
  `_sheen` / `_emissive_strength`, embedded textures, and `AnimationClip` translation, rotation,
  scale, and morph-weight tracks (`with_clip` / `with_clips`). Identical materials, textures,
  skeletons, and geometry are written once; `uv_scale` / `uv_offset` are baked into texture
  coordinates; hidden nodes are skipped unless `with_only_visible(false)`.
  `parse_glb(&write_glb(&scene))` round-trips geometry, materials, hierarchy, skins, and animations.
- `relic-core` (`encode_png` / `decode_png`): zero-dependency, zero-`unsafe` PNG codec — an 8-bit
  RGB/RGBA encoder with adaptive scanline filters and LZ77 + fixed-Huffman DEFLATE, and a decoder
  for every non-interlaced color type and bit depth with bounded allocation (`MAX_PNG_PIXELS`).
  Exported `.glb` textures are standard `image/png` (`GltfImageFormat::Png`), and the glTF loader
  now decodes embedded PNG images without an external `ImageDecoder`.
- `ImportedMaterial::from_standard_material`, the inverse of `to_standard_material`.
- `relic-render` example `glb_round_trip`: renders a scene and its `.glb` round trip side by side.

### Added — Gaussian Splat Rendering

- `relic-render` (`SplatPass` / `SplatMesh`): anisotropic 3D Gaussian splat rendering. Each splat
  is one instanced quad stretched over the ellipse its 3D covariance projects to (perspective or
  orthographic), blended back to front, depth-tested against geometry already in the target, and
  never writing depth. `SplatPass::upload` packs a `GaussianSplatCloud` into a float texture once;
  the only per-view data is a `u32` draw order, rebuilt only when the view direction or the mesh
  transform changes. Runs on `wgpu::Features::empty()` with downlevel limits.
- Draw order comes from the CPU radix sort by default. With `--features compute` on a capable
  device, `SplatSortMode::Auto` sorts on the GPU (a 16-bit counting sort written straight into the
  instance buffer, no upload or readback); `SplatSortMode::Cpu` forces the exact CPU order.
- `SplatFootprint::project` mirrors the shader's projection on the CPU for picking and bounds.
  `SplatDepthSorter::sort_positions` sorts bare centers. `RenderError::SplatCapacity` reports a
  cloud too large for one mesh.
- `relic-render` example `splat_viewer`: renders a capture or a procedural cloud through
  `SplatPass` inside the `Renderer`'s pass, beside the isotropic point preview.

### Added — `.ply` & Gaussian Splat Loaders

- `relic-core` (`parse_ply` / `PlyAsset`): zero-dependency, zero-`unsafe` Stanford `.ply` reader
  and writer for `ascii`, `binary_little_endian`, and `binary_big_endian` files — positions,
  normals, sRGB or linear vertex colors, texture coordinates, and polygon faces (fan-triangulated),
  with every scalar type under its classic and sized names and unknown elements skipped.
  `PlyAsset::to_points` builds a colored `Points` cloud, `to_meshes` builds `MeshData` (computing
  normals when the file has none and splitting above 65 535 vertices), and `to_bytes` writes any
  of the three encodings. Header counts never drive allocation beyond what the file can hold.
- `relic-core` (`GaussianSplatCloud`): `parse_ply_splats` reads 3D Gaussian Splatting `.ply`
  captures (log-scale, opacity logit, and band-0 color decoded to scale, `0..=1` opacity, and
  linear RGB) and `parse_splat` reads 32-byte `.splat` records; `to_splat_bytes` / `to_ply_bytes`
  write both. `GaussianSplat::covariance`, a reusable back-to-front radix `SplatDepthSorter`, and
  `GaussianSplatCloud::to_points` (an isotropic soft-disc preview through the existing points
  pass) cover the CPU side of splat rendering.
- `relic-render` example `ply_viewer`: renders a `.ply` or `.splat` file headlessly to PNG.

### Added — Camera Rigs

- `relic-physics` (`MapControls`): ground-plane map camera. Primary drag pans with the grabbed
  ground point pinned under the cursor, `zoom_at` zooms toward the ground point under the cursor,
  secondary drag turns within pitch limits, and `pan_by` slides along the heading.
- `relic-physics` (`ArcballControls`): quaternion arcball about a focus point with no fixed up
  direction, so it turns through the poles without locking; the point grabbed at press follows
  the cursor, with `roll_by`, view-plane pan, and clamped zoom.
- `relic-physics` (`FlyControls`): free-flight camera driven by `FlyInput` thrust, look, roll, and
  boost, with closed-form integration (the path does not depend on frame rate) and an upright
  first-person mode (`with_upright`).
- All three take plain `PointerEvent` / axis input, ease toward their goal, and report
  `is_settled` so hosts can stop redrawing. Drags are explicit `MapDrag` / `ArcballDrag` state
  machines. `relic-render` example `camera_rigs` renders a scripted tour of all three.

### Fixed

- `SpringValue` / `SpringVec3` (and with them `SpringCamera`) now come to rest when their value is
  far from zero. Near the target a step became shorter than the float spacing, so the value
  stopped a few increments short with a velocity that never decayed and `is_settled` stayed
  false, which kept spring-driven views animating instead of idling.

### Changed

- glTF import derives `StandardMaterial::emissive` as peak `emissiveFactor` ÷ peak base color
  (Relic emits `color × emissive`), so dim-colored emitters keep their brightness, and honors
  `KHR_materials_emissive_strength`. `GlbBuilder` writes emitters brighter than `1.0` as a
  normalized `emissiveFactor` plus that extension, declares every material extension in
  `extensionsUsed`, and exports additive materials as `BLEND` instead of `OPAQUE`.
- `examples/rune-embed`: the top scene tab bar is replaced by a grouped scene menu on the left
  (**Engine** / **Features**). Scene menu element keys now follow `--scene` names
  (`tab-raycast`, `tab-postfx`, `tab-studio`, `tab-physics`).
- `examples/scenes`: `SceneKind` gains `Feature(FeatureId)`; `SceneKind::home_camera` and
  `home_camera_with_hud` are no longer `const fn`.
- Upgraded workspace `glam` dependency (and re-exported `relic::glam`) from `0.29` to `0.34` (`0.34.3`), migrating right-handed `[0, 1]` WebGPU/DirectX view and projection constructors to `glam::camera::rh::{view::look_at_mat4, proj::directx::{perspective, orthographic}}`.

### Added — Example scene registry

- `examples/scenes`: `feature` registry of single-topic scenes (`FeatureScene`, `FeatureInfo`,
  `FEATURES`, `FeatureDeck`) whose controls are declared as data (`Control`, `ControlInput`,
  `Readout`), a scene `catalog` (`SceneKind::all`, `group`, `name`, `digit`, `from_digit`,
  `SceneGroup`), `CameraPreset::beside_hud`, and a first registry scene, **Primitives**
  (`--scene primitives`, `[7]`).
- `examples/rune-embed`: right-hand panel generated from a feature scene's explanation, readouts,
  and controls. `examples/demo` renders feature scenes on `[7]`–`[9]`.

### Added — Feature scenes for geometry, text, glTF export, splats & camera rigs

- `examples/scenes`: five registry scenes with their own controls — **Geometry** (`geometry`:
  bevel style, extrusion depth, tessellation detail), **Text** (`text`: word, depth, letter
  spacing, bevel, SDF captions, per-letter wave), **glTF Export** (`gltf-export`: `.glb` or
  `.gltf`, whole scene or one subtree, decoded copy beside the source), **Splats** (`splats`:
  Gaussians or points, density, `.ply` or `.splat` codec, spin), and **Camera Rigs**
  (`camera-rigs`: Orbit, Map, Arcball, Fly).
- `FeatureScene` gains optional hooks: `configure(&HostSetup)` (HUD framing, splat support,
  lettering font), `camera` + `gesture(Gesture)` for scene-owned cameras, and `splats()`
  returning a `SplatLayer` for the host to draw. `FeatureDeck::for_host`, `with_system_font`,
  and `find_system_font`.
- `examples/rune-embed`: draws feature scenes' splat layers with `SplatPass` inside the scene
  pass, routes viewport gestures and the turntable to scene-owned cameras, and takes
  `--font FONT.ttf` for lettering. Choice controls show their hint line.
- Text scene: a text field for your own lettering (up to 24 characters, scaled to fit the stage),
  which now floats clear of the floor, descenders and bevel included.
- glTF Export scene: **Export file…** saves the selected export and **Import .glb / .gltf…** loads
  a file as the source, fitted onto its pad and round-tripped like the built-in scene.
- Feature registry: `Control::text`, `open_file`, and `save_file`, `ControlInput::Text` / `File`,
  `FeatureScene::export` and `status`. `rune-embed` renders them with a text field and the system
  file dialogs, and gains `--set CONTROL=VALUE` to operate any control from the command line.
- Scene shortcuts continue past `9` with the primary modifier and a letter (`⌘A`, `⌘B`, `⌘C`;
  `Ctrl` off macOS) in `rune-embed` and `demo` (`SceneShortcut`, `SceneKind::shortcut`,
  `from_letter`).

### Added — Declarative `SceneView`, `relic-rune` Crate, Engine Perf Hill-Climb & Repo Guardrails

- `relic-render` (opt-in `compute`, Geometry-Image Bicubic `GpuSpringCloth` & Anti-Kink Bending):
  compact `32 B` hot PBD ping-pong storage state (`50%` compute memory bandwidth reduction, `O(1)`
  adjacent-position aerodynamic wind normals, and `GpuSpringCloth::read_control_positions` for
  `GeometryVideo` baking), zero-storage-buffer `Rgba32Float` Geometry-Image Catmull-Rom bicubic
  vertex-shader upsampling (`ClothParams::render_subdivision` `1..=4`, default `2`, with analytical
  `∂P/∂v × ∂P/∂u` tangent normals and active-contact bilinear anti-dip clamping on
  `wgpu::Features::empty()`), and 2D Laplacian out-of-plane anti-kink bending
  (`ClothParams::bend_smoothing`) suppressing 1-vertex Nyquist sawtooth kinks without free-boundary
  shrinkage.
- `relic-core`, `relic-render` & `examples/rune-embed` (2D-DCT Geometry Videos & Zero-Compute
  Bicubic `VatMesh`): GPU-free 2D Type-II Orthonormal DCT + closed-loop temporal DPCM
  `GeometryVideo` codec (`GeometryVideoConfig`, `GeometryVideoError`, zig-zag RLE `.rgv`
  `to_bytes`/`from_bytes`, live `frequency_cutoff` spatial mode scrubbing, dual-tile 16-bit
  `(2 * cols) × rows` `Rgba8Unorm` VAT packing `decode_vat_texture`, plus `decode_rgb_preview_texture`,
  `decode_spectrum_texture`, and `vat_carrier_mesh`), declarative `VatSource` / `VatMesh` /
  `vat_mesh3d` & `Cx3d::dynamic_texture`, zero-compute hardware-instanced Catmull-Rom bicubic
  `VatMeshPass` (`wgpu::Features::empty()`, analytical `∂P/∂v × ∂P/∂u` tangent normals, 128-light
  Cook-Torrance + `PhysicalMaterial` + IBL + CSM shadow casting/receiving + selection outlines +
  in-place `Renderer` video VAT texture caching), and the interactive
  `examples/rune-embed/examples/geometry_video.rs` showcase.

- `relic-core` & `relic-render` (Declarative 3D & Multi-Slot Viewports): Rune-style declarative 3D
  view tree (`SceneView`, `El3d` / `Node3d`, `Cx3d`, `Key3d`, `CameraView`, `OrbitSpec`,
  `EnvPreset`, `HitEvent`, `scene3d`, `group3d`, `mesh3d`, `shader_mesh3d`, `lod3d`, `sprite3d`,
  `lines3d`, `points3d`, `point_light3d`, `spot_light3d`) and stateful `SceneReconciler` (`cx.time()`
  liveness tracking, `cx.mesh_with` / `cx.texture_with` / `cx.environment_with` `O(1)` memoization,
  hover/click bubbling, and `cx.anchor` 3D-to-2D projections), paired with multi-slot HiDPI
  `ViewportPool` in `relic-render`.
- `relic-rune` & `examples/rune-embed`: new modifier-based Rune integration crate
  (`relic_rune::prelude::*`, `RelicAppExt::{with_relic, with_relic_config,
  headless_relic_runtime, headless_relic_runtime_with_config}`, `RelicElExt::{with_scene3d, orbit,
  post_processing}`, `canvas3d`, `viewport_slot` explicit `GestureState` state machine,
  `occlude_orbit`, `scene_anchor` / `scene_window_anchor` + `anchor_pin`, `rune_srgb_color`), plus
  `examples/rune-embed/examples/minimal_view.rs` and native Rune CLI tooling forwarding
  (`--list-scenes`, `--scene`, `--tree`, `--at`, `--frames`, `--fire-cannon`) across `Sculpture`,
  `Materials`, `Raycast`, `PostFX`, `Studio`, and `Physics`.
- Performance hill-climb & `bench_engine`: accelerated `EffectComposer` HDR PostFX, 128-light PBR &
  `SkinnedMeshPass` light culling/uploads, PBD `GpuSpringCloth` & `GpuParticleSystem` compute passes
  with `PhysicsWorld` collider sync, `PhysicsWorld` broadphase/narrowphase/PGS solver, and 12-bin SAH
  `Bvh` traversal, validated by the self-contained `--release` `relic-render` `bench_engine` suite.
- Agent guidance & mechanical repo guardrails: added `crates/relic-rune/README.md`, expanded
  `crates/relic/README.md`, `README.md`, `examples/README.md`, and `AGENTS.md`, and wired
  `scripts/file-size.sh` (+ ratchet-down `scripts/file-size-exceptions.txt`),
  `scripts/check-hygiene.sh`, `scripts/check-rune-pins.sh`, and offline `relic-rune` + `rune-embed`
  `fmt`/`clippy`/`test`/`doc` checks into `scripts/check.sh` (`just check`).

### Added — Tier 4 (Rigid-Body Physics & Opt-In WebGPU Compute)

- `relic-physics`: deterministic fixed-substep (`<= 1/240 s`) `PhysicsWorld` rigid-body and
  collision engine (`BodyType::{Dynamic, Kinematic, Static}`, `RigidBody`, `RigidBodyId`,
  `ColliderMaterial`, `PhysicsShape::{Sphere, Box, Capsule, TriMesh}`) with `+X` sweep-and-prune
  broadphase, exact analytic `Sphere` / 4-point SAT `Box` / `Capsule` / `O(log N)` BVH concave
  `TriMesh` contact manifolds (`ContactManifold`, `ContactPoint`, `collide_shapes`,
  `collide_bodies`), warm-started sequential-impulse (PGS) Coulomb friction & nonlinear Baumgarte
  position projection, `DistanceJoint` (`rod`, `rope`, `spring`) & revolute `HingeJoint` (`limits`,
  `motor`), island sleeping & wake propagation, `raycast`, continuous `sweep_sphere`,
  collide-and-slide `move_character`, raycast `sample_vehicle_wheel` suspension, and
  `PhysicsWorld::sync_to_scene`.
- `relic-render` (opt-in `compute` Cargo feature, still `wgpu::Features::empty()`):
  `GpuContext::headless_compute` & `supports_compute`; zero-copy `GpuParticleSystem`
  (`GpuParticleParams`, `GpuSimParticle`) simulating and hardware-instancing **1,000,000+**
  3D divergence-free curl-noise / attractor / floor- & `1×`/`4×` MSAA depth-colliding particles from
  a single `STORAGE | VERTEX` buffer; zero-copy `GpuSpringCloth` (`ClothParams`, `ClothPins`)
  ping-ponging 12-neighbor Hooke mass-spring cloth integration, sphere-collider repulsion, and smooth
  area-weighted normal reconstruction directly into a double-sided Cook-Torrance GGX draw; plus
  `Renderer::{add_external_stats, encode_into_with_custom_draws,
  encode_with_composer_and_custom_draws}` and `EmbeddedViewport::{active_scene_formats,
  encode_frame_with_custom_draws}`.
- Examples: unified **Scene 6 `[6] Tier 4 Arena`** (`Tier4Arena` in `relic-example-scenes`) across
  `demo` (`6`, `--tier4`, `--features compute`) and `rune-embed` (`[6] Tier 4` tab, **Physics & 1M
  Compute Arena** HUD card with click-to-fire physical cannonballs, concave `TriMesh` basin, 4-point
  SAT masonry towers, `DistanceJoint` wrecking ball, `HingeJoint` gate, and live `1.05M` compute
  particle & wind sliders).

### Added — Tier 3 (IBL, Physical PBR, CSM & Point Shadows, Gizmos, Decals & Outlines)

- `relic-core`: equirectangular linear HDR `EnvironmentMap` (`studio_softbox`, `sunset_sky`,
  `nebula_studio`, `cubemap_face_direction`), Radiance `.hdr` (`32-bit_rle_rgbe`) `parse_hdr` /
  `write_hdr` / `load_hdr_from_path`, and `EnvironmentConfig` (`Scene::with_environment`,
  `set_environment`, `environment`); extended `PhysicalMaterial` / `MeshPhysicalMaterial` lobes on
  `StandardMaterial` (`clearcoat`, `clearcoat_roughness`, `transmission`, `ior`, `thickness`,
  `sheen`, `sheen_roughness`, `sheen_color`, `ao_map`, `ao_intensity`, `alpha_cutoff`, plus
  `clearcoat_paint`, `refractive_glass`, `diamond`, and `velvet` presets); `DirectionalLight::with_csm`
  (`1..=4` cascades) & `PointLight::with_cast_shadow` (6-face omnidirectional shadows); interactive
  3D `TransformControls` gizmo (`GizmoMode::{Translate, Rotate, Scale}`, `GizmoSpace::{World,
  Local}`, `GizmoAxis`, exact raycast handle picking, parent-aware drag math, `build_lines`, and
  `sync_to_scene`); `BoxHelper`, `SkeletonHelper`, `LightHelper`, and `BvhHelper` debug wireframes;
  6-plane Sutherland–Hodgman BVH `DecalGeometry` (`DecalProjector`, `decal_mesh`);
  `Scene::set_outlined_nodes` selection tracking; and 3D-to-2D `AnchorProjection`
  (`Scene::project_anchor`, `Scene::project_node_anchor`) with line-of-sight occlusion detection.
- `relic-render`: GPU `IblCache` & `IblEnvironment` (`128×128` split-sum GGX + Charlie sheen BRDF
  LUT, `128²` 6-mip GGX prefiltered specular cubemap, `32²` cosine irradiance cubemap)
  and fullscreen `SkyboxPass` (`background_blur`, `background_intensity`, `rotation_yaw`); 2-pass
  screen-space refractive transmission (`TransmissionGrabChain` 5-mip `Rgba16Float` grab pyramid +
  `OffscreenTarget::{begin_with_msaa_store, begin_load}` supporting `1×` and `4×` MSAA Snell
  refraction), clearcoat & Charlie velvet sheen lobes, 5-texture `ao_map` material bind groups, and
  `alpha_cutoff` opaque & shadow-map cutout (`ShadowPass::bind_cutout_pipeline`); 16-tile `4096²`
  `ShadowAtlas` supporting 1..=4 cascade practical-split CSM (`csm_directional_matrices`, smooth
  cross-cascade blend) and 6-face omnidirectional `PointLight` cubemap shadows
  (`point_light_shadow_matrices`); and `EffectComposer` `OutlineConfig` (`OutlineConfig::gold`,
  instanced & skinned silhouette mask stamping + occluded halo composite).
- `relic::prelude` re-exports all Tier-3 and Tier-4 types (including `#[cfg(feature = "compute")]`
  compute types when `relic/compute` is enabled).
- Examples: unified **Scene 5 `[5] Tier 3 Studio`** (`Tier3Studio` in `relic-example-scenes`) across
  `demo` (`5`, `--tier3`) and `rune-embed` (`[5] Tier 3` tab, **IBL & Physical PBR Studio** card,
  interactive 3D `TransformControls` gizmo dragging, gold selection outlines, and 3D-projected 2D
  Rune HUD anchor pins with occlusion dimming).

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
