# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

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
