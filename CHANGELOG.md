# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `relic-core`: scene graph with hierarchical transforms, perspective camera,
  raycaster, and a 16³ voxel grid with a compact hex codec.
- `relic-render`: instanced voxel pass, studio floor pass, tube curve pass, and
  glass orb pass.
- `relic-render`: offscreen MSAA render target with resolve and blit to the
  output surface.
- `relic-render`: headless renderer for rendering frames to images without a
  window.
- `relic-physics`: spring simulation and voxel scatter/regrowth simulation.
- `relic`: facade crate re-exporting the core, render, and physics crates.
- Examples: `hello` and `hero`.

[Unreleased]: https://github.com/protocol-works/relic/commits/main
