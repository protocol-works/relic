# relic-core

The GPU-free core of [Relic](https://github.com/protocol-works/relic): everything about a 3D scene
that does not need a device. Depends only on `glam`, with `#![forbid(unsafe_code)]`.

- **Scene:** a retained keyed `Scene` (`Key3d` ↔ `NodeId`) and `SceneHost` / `Cx3d` with `init`
  once and in-place `sync`; `Group`, `Mesh`, `InstancedMesh`, `BatchedMesh`, `SkinnedMesh`, `Lod`,
  `Sprite`, `LineSegments`, `Points`, planar `Reflector` mirrors and rippling `Water`; perspective
  and orthographic cameras.
- **Geometry:** parametric solids, 2D and 3D curves, `Shape2D` triangulation with holes, beveled
  `ExtrudeGeometry`, `TubeGeometry`, `LatheGeometry`, `DecalGeometry`, 3D Voronoi convex mesh
  fracturing (`VoronoiFracturer`, `FracturePattern`), and a TrueType `Font` parser for extruded
  `TextGeometry` and SDF labels.
- **Materials and lights:** `StandardMaterial`, `PhysicalMaterial` (clearcoat, refraction, sheen,
  anisotropy, iridescence), wetness, stochastic glints, hex-tiling, coverage-preserving alpha
  cutouts, thin-surface translucency, `DetailMap` grain and `Parallax` occlusion, custom WGSL
  `ShaderMaterial`, `Texture2D`, HDR `EnvironmentMap` and procedural `AtmosphereConfig`; ambient,
  hemisphere, directional, point, spot (with gobos) and rectangular area lights; baked `Lightmap`s
  and an `IrradianceVolume`.
- **Animation:** `AnimationMixer` clips and crossfades, `MorphTarget`, `Skeleton`.
- **Picking and culling:** `Raycaster`, `Scene::pick_screen` and `Scene::pick_within` over an SAH
  `Bvh` down to single instances, `Frustum` culling, `Lod` (distance, screen-height and dithered
  cross-fade), `AnchorProjection` 3D-to-2D pins, `TransformControls` gizmos, debug helpers.
- **Light baking:** `bake_scene_lightmaps` path-traces a scene's lights into a `Lightmap` atlas,
  optionally with the direction the light comes from so normal maps keep their relief, and
  `bake_irradiance_volume` into `IrradianceVolume` probes, only when called.
- **Files:** glTF 2.0 / `.glb` import and export, `.obj` / `.mtl`, Stanford `.ply`, Gaussian splat
  `.ply` / `.splat`, Radiance `.hdr`, and a small PNG codec. Other image formats come from
  [`relic-image`](../relic-image).

See the [`relic` guide](../relic/README.md) for usage and
[ARCHITECTURE.md](../../ARCHITECTURE.md) for conventions. Licensed under MIT OR Apache-2.0.
