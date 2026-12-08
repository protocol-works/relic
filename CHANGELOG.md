# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `relic-core`: Three.js-style `Scene`, `Group`, `Mesh`, `RibbonCurve`, hierarchical `SceneGraph`,
  `PerspectiveCamera` / `OrthographicCamera`, `Raycaster` (`Aabb` and `Sphere` colliders),
  procedural `Geometry` builders (`BoxGeometry`, `SphereGeometry`, `PlaneGeometry`, `MeshData`),
  and PBR-style `StandardMaterial` presets (`gold`, `chrome`, `copper`, `obsidian`, `ceramic`,
  `amber_core`) with `AmbientLight`, `DirectionalLight`, and `Fog`.
- `relic-render`: high-level hardware-instanced `Renderer` (`SceneRenderer`), Cook-Torrance GGX
  `InstancedMeshPass` with analytic studio reflection, `RibbonPass` (Bézier & polyline 3D curves),
  4× MSAA `OffscreenTarget` with RGBA8 readback, `BlitPass` swapchain/UI compositor, and headless
  `GpuContext`.
- `relic-physics`: deterministic 1D/3D damped springs (`SpringValue`, `SpringVec3`) and
  spring-eased orbit/pan/zoom `SpringCamera`.
- `relic`: facade crate re-exporting `core`, `render`, `physics`, `glam`, `wgpu`, and `prelude`.
- Examples: `demo` (interactive 60–120fps `winit` + `wgpu` 3D sculpture & materials viewer with
  `--snap`), `hello` (6-material studio showcase), `hero` (3D metallic gold `RELIC` sculpture),
  and `rune-embed` (standalone zero-copy Rune UI integration).

[Unreleased]: https://github.com/protocol-works/relic/commits/main
