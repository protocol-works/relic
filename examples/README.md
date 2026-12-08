# Examples

Every example is a standalone binary crate that renders **headlessly** (no window) and writes
PNG files, so it runs the same on a laptop, a CI box with a GPU, or an agent's sandbox.

| Example | Crate | Demonstrates | Command |
|---------|-------|--------------|---------|
| [`hello`](hello/src/main.rs) | `relic-example-hello` | `VoxelGrid` → `append_grid_instances` → `InstancedVoxelPass`, `SpringCamera`, MSAA `OffscreenTarget`, `read_rgba` | `cargo run -p relic-example-hello --release -- --out out/hello.png` |
| [`hero`](hero/src/main.rs) | `relic-example-hero` | `SceneGraph` hierarchy, `Raycaster` picking, `StudioFloorPass` membrane, beveled `InstancedVoxelPass` tiles, `GlassOrbPass`, `TubeCurvePass`, `VoxelScatterSim` (`--scatter`) | `cargo run -p relic-example-hero --release -- --out out/hero.png` |

Common flags:

- `--out PATH` — output PNG (directories are created).
- `--size WxH` — render size (hello default `960x540`, hero default `1600x900`).
- `hello --frames N` — writes `N` frames of a full orbit as `PATH_000.png …`.
- `hero --scatter` — strikes the "C" and renders its tiles mid-flight.

If no GPU adapter is available the examples exit with a clear `no GPU adapter available` error.

## Writing a new example

1. `cargo new --bin examples/<name>` and add it to the workspace `members`.
2. Depend on `relic.workspace = true` (and `png.workspace = true` if you write images).
3. Keep it deterministic: fixed camera, fixed time, `relic_core::math::hash` for variation.
4. Add a row to the table above and mention it in the root README.
