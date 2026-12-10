# relic-core

The GPU-free core of [Relic](https://github.com/protocol-works/relic): a Three.js-style
`Scene` / `Group` / `Mesh` / `SkinnedMesh` / `Lod` / `Sprite` / `LineSegments` / `Points` hierarchy
built on `SceneGraph`, `PerspectiveCamera` & `OrthographicCamera` with `Frustum` culling, 12-bin
SAH `Bvh` picking (`Scene::pick_screen`), and depth-tested 3D-to-2D `AnchorProjection` pins,
`StandardMaterial` & `PhysicalMaterial` (`clearcoat_paint`, `refractive_glass`, `diamond`, `velvet`,
`ao_map`, `alpha_cutoff`), custom WGSL `ShaderMaterial`, HDR `EnvironmentMap` & Radiance `.hdr`
(`RGBE`) `parse_hdr` / `write_hdr`, `.obj`/`.mtl` & glTF 2.0 / `.glb` loaders, `GltfExporter` / `write_glb` `.glb` export, a
zero-dependency PNG codec (`encode_png` / `decode_png`), Stanford `.ply` (`parse_ply`) and 3D Gaussian
Splatting `.ply` / `.splat` readers (`GaussianSplatCloud`, `SplatDepthSorter`), `AnimationMixer` /
`MorphTarget` / 64-joint `Skeleton`, `TransformControls` 3D gizmos, `BoxHelper` / `SkeletonHelper` /
`LightHelper` / `BvhHelper`, BVH `DecalGeometry`, CSM `DirectionalLight` & shadow-casting
`PointLight` / `SpotLight`, procedural `Geometry` & `Texture2D`, 2D/3D `Curve`s (`CurvePath`,
`CatmullRomCurve3`, arc-length sampling, parallel-transport `CurveFrames`), hole-aware `Shape2D`
triangulation, beveled `ExtrudeGeometry`, `TubeGeometry` & `LatheGeometry`, a dependency-free
TrueType `Font` parser with extruded `TextGeometry` and `SdfFontAtlas` label quads, and sRGB/math
utilities. Depends only on `glam` with `#![forbid(unsafe_code)]`.

See the [crate docs](https://docs.rs/relic-core) and [ARCHITECTURE.md](../../ARCHITECTURE.md).
Licensed under MIT OR Apache-2.0.
