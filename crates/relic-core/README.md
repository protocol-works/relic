# relic-core

The GPU-free core of [Relic](https://github.com/protocol-works/relic): a Three.js-style
`Scene` / `Group` / `Mesh` hierarchy built on an arena `SceneGraph`, `PerspectiveCamera` and
`OrthographicCamera` with 3D ↔ 2D projection and one-line `Scene::pick_screen` raycasting,
`StandardMaterial` PBR presets (`gold`, `chrome`, `copper`, `obsidian`, `ceramic`, `amber_core`,
`metal_hex`, `dielectric_hex`, `emissive_hex`), `AmbientLight` / `DirectionalLight` / `Fog`,
procedural 3D geometry builders (`BoxGeometry`, `SphereGeometry`, `PlaneGeometry`,
`Geometry::custom`), `RibbonCurve` splines, and sRGB/math utilities. Depends only on `glam` with
`#![forbid(unsafe_code)]`.

See the [crate docs](https://docs.rs/relic-core) and [ARCHITECTURE.md](../../ARCHITECTURE.md).
Licensed under MIT OR Apache-2.0.
