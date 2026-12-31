# Wave 39B: Tile-Classified Multi-Material Deferred Visibility-Buffer Shading

- **`relic-core` / `relic-render` / `relic` (`--features meshlets`):**
  - Added 64-byte 16-byte-aligned `GpuMeshletMaterial` (`Pod`, `Zeroable`), `MeshletMaterialClass`
    (`OpaquePbr`, `ClearcoatMetal`, `EmissiveDetail`), derivative-filtered procedural
    `MeshletMicroDetail` (`StoneVeins`, `FlutedMetal`, `EmissiveFiligree`), per-instance
    `MeshletInstance::material_index`, and `MeshletVisDebugMode` (`Shaded`, `Clusters`,
    `Triangles`, `MaterialTiles`).
  - Added `16×16` GPU compute visibility-buffer tile classification (`cs_visbuf_classify`,
    `--features compute`, using `subgroupOr` where supported or portable workgroup atomics) that
    skips empty sky tiles, compacts active `(tile_x, tile_y)` queues per material class, emits
    `DispatchIndirectArgs`, and reports `classified_tiles`, `skipped_empty_tiles`, and
    `material_tile_dispatches` on `MeshletStats`.
  - Added specialized `16×16` tile-binned deferred compute shading (`cs_visbuf_shade`) with
    analytical perspective-correct barycentric screen-space partial derivatives (eliminating `2×2`
    hardware quad overdraw on micro-triangles, `4.31×` faster at `1600×900` on `1.94M` drawn
    micro-triangles: `22.15 ms` -> `5.14 ms` median), paired with a 1:1 portable fullscreen
    fragment resolve fallback (`wgpu::Features::empty()` / `wasm32`, `68.30 dB` PSNR parity).
- **`relic-example-scenes` / `rune-embed` (`--scene nanite-visbuf`):**
  - Added `NaniteVisbufCourtyard`: a `685k`-micro-triangle classical colonnade and astrolabe
    monument courtyard across 7 PBR, clearcoat-metallic, and emissive-filigree materials with live
    `Debug View`, `Pipeline`, `LOD Error (px)`, and `Turntable` controls plus tile-classification
    telemetry readouts.
