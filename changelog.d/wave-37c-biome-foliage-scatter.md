# Wave 37C — Procedural Biome & Foliage Scatterer + Automatic Impostor LOD Handoff

- **Deterministic PCG Biome & Foliage Scatterer (`relic-core`, `relic`):** added `scatter` module
  with `PoissonDisk2D` (`O(N)` Bridson fast Poisson-disk blue-noise sampler backed by an
  open-addressed spatial hash grid and seedable `math::hash` RNG), `ScatterRule` (elevation range
  + timberline feathering, slope range, rotated 2D FBM `scatter_fbm_2d` moisture threshold &
  frequency, scale/yaw/normal-alignment tilt blend, linear RGB tint variation), `ExclusionZone`
  (`Circle`, oriented `Box`, and winding polyline `Path`), `ScatterLayer` (`BiomeLayerKind` presets
  for `CanopyTrees`, `MossyBoulders`, `UnderstoryBushes`, `AlpineWildflowers`), and
  `BiomeScatterer` evaluating ordered layers against any `BiomeSurface` (`HeightSampler` closures,
  `HeightFieldSurface`, or `TerrainConfig`) with inter-layer physical trunk/footprint clearance.
- **Automatic Impostor LOD Handoff & Unified Wind (`relic-core`, `relic`):** added
  `LodHandoffSplit` partitioning scattered foliage around the camera into near full-3D
  `InstancedMesh` instances and far Wave 31B `ImpostorInstance` / `OctahedralImpostor` billboards
  with per-instance distance hysteresis (zero boundary popping or dropped/duplicated trees), plus
  `ScatterWindField` and `WindVortex` evaluating unified travelling gust fronts and localized
  radial swirling eddies into per-instance sway vectors and trunk-lean matrices.
- **Interactive Alpine Valley Feature Scene (`relic-example-scenes`, `rune-embed`):** registered
  `BiomeScatterVista` (`biome-scatter`) under `SceneCategory::Geometry`, featuring a golden-hour
  terraced alpine valley with a winding flagstone path `ExclusionZone`, dynamic snowline
  `MaterialLayer`, procedural Alpine Pines & Golden Birches seamlessly handing off to `OnceLock`-
  memoized `8×8` hemioctahedral impostors, mossy boulders, understory shrubs, wildflowers, and
  interactive `Tree Density`, `Timberline Elevation`, `Max Slope`, `Wind Gusts`,
  `Impostor Handoff`, `Highlight LOD Split`, and `Reseed Biome` controls.
