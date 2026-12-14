# relic-core

The GPU-free core of [Relic](https://github.com/protocol-works/relic): everything about a 3D scene
that does not need a device. Depends only on `glam`, with `#![forbid(unsafe_code)]`.

- **Scene:** a retained keyed `Scene` (`Key3d` ↔ `NodeId`) and `SceneHost` / `Cx3d` with `init`
  once and in-place `sync`; `Group`, `Mesh`, `InstancedMesh`, `BatchedMesh`, `SkinnedMesh`, `Lod`,
  `Sprite`, `LineSegments`, `Points`, planar `Reflector` mirrors and rippling `Water`; perspective
  and orthographic cameras.
- **Geometry:** parametric solids, 2D and 3D curves, `Shape2D` triangulation with holes, beveled
  `ExtrudeGeometry`, `TubeGeometry`, `LatheGeometry`, `DecalGeometry`, and a TrueType `Font` parser
  for extruded `TextGeometry` and SDF labels.
- **Materials and lights:** `StandardMaterial`, `PhysicalMaterial` (clearcoat, refraction, sheen,
  anisotropy, iridescence), alpha cutouts with smooth edges and thin-surface translucency for
  foliage, `DetailMap` grain and `Parallax` occlusion, custom WGSL `ShaderMaterial`, `Texture2D`,
  HDR `EnvironmentMap`;
  ambient, hemisphere, directional, point, spot and rectangular area lights; baked `Lightmap`s and
  an `IrradianceVolume`.
- **Animation:** `AnimationMixer` clips and crossfades, `MorphTarget`, `Skeleton`.
- **Picking and culling:** `Raycaster` and `Scene::pick_screen` over an SAH `Bvh`, down to single
  instances, `Frustum` culling, `AnchorProjection` 3D-to-2D pins, `TransformControls` gizmos, debug
  helpers.
- **Light baking:** `bake_scene_lightmaps` path-traces a scene's lights into a `Lightmap` atlas,
  optionally with the direction the light comes from so normal maps keep their relief, and
  `bake_irradiance_volume` into `IrradianceVolume` probes, only when called.
- **Files:** glTF 2.0 / `.glb` import and export, `.obj` / `.mtl`, Stanford `.ply`, Gaussian splat
  `.ply` / `.splat`, Radiance `.hdr`, and a small PNG codec. Other image formats come from
  [`relic-image`](../relic-image).

See the [`relic` guide](../relic/README.md) for usage and
[ARCHITECTURE.md](../../ARCHITECTURE.md) for conventions. Licensed under MIT OR Apache-2.0.
