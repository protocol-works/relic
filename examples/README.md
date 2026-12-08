# Examples

Relic ships an interactive 60–120fps desktop demo, deterministic headless PNG renderers for CI and
coding agents, and a standalone zero-copy [Rune](https://github.com/anomalyco/rune) UI embedding
example.

| Example | Crate | Demonstrates | Command |
|---------|-------|--------------|---------|
| [`demo`](demo/src/main.rs) | `relic-example-demo` | Interactive `winit` + `wgpu` window: Scene 1 (gold **`RELIC`** sculpture) & Scene 2 (6-sphere PBR **Materials Showcase**), `SpringCamera` orbit/pan/zoom/fly-to, `Raycaster` picking, 4× MSAA `OffscreenTarget` → `BlitPass`, plus `--snap PATH` | `just demo` / `cargo run -p relic-example-demo --release` |
| [`hello`](hello/src/main.rs) | `relic-example-hello` | High-level Three.js-style `Scene` + `Renderer`: 6 signature `StandardMaterial` spheres (**Liquid Gold**, **Brushed Chrome**, **Burnished Copper**, **Matte Obsidian**, **Satin Ceramic**, **Emissive Amber Core**) + `RibbonCurve` trails → PNG | `just hello` / `cargo run -p relic-example-hello --release -- --out out/hello.png` |
| [`hero`](hero/src/main.rs) | `relic-example-hero` | `SceneGraph` hierarchy, `Raycaster` center-frame picking, `InstancedMeshPass` beveled metallic gold **`RELIC`** tiles & orbital spheres, `RibbonPass`, `--pulse` spring wave → PNG | `just hero` / `cargo run -p relic-example-hero --release -- --out out/hero.png` |
| [`rune-embed`](rune-embed) | `relic-example-rune-embed` | Standalone package embedding a 3D Relic viewport inside a 2D Rune UI via `Compositor<S>` + `rune::effect` + `BlitPass` | `just rune-embed` / `cargo run --manifest-path examples/rune-embed/Cargo.toml` |

## Interactive `demo` controls

- **Left-drag** — orbit (`SpringCamera` with damped inertia)
- **Right-drag / Shift + drag** — pixel-locked pan in camera plane
- **Scroll wheel / trackpad** — zoom
- **Click any 3D object** — cast a ray (`Raycaster`) to send an elastic `SpringValue` wave across the `RELIC` tiles (Scene 1) or fly `SpringCamera` to inspect a material sphere up close (Scene 2)
- **`R`** — trigger a full-scene spring wave
- **`Space`** — toggle gentle auto-turntable orbit
- **`1` / `2`** — switch between Scene 1 (Gold `RELIC` Sculpture) and Scene 2 (Signature Materials Showcase)
- **`0`** — reset camera smoothly to home framing
- **`Esc`** — quit

Headless flags on `demo`:

- `--snap PATH` — renders one 4× MSAA frame headlessly (no window) to `PATH` and exits.
- `--scene relic|materials` (`1` or `2`) — selects the initial or snapped scene.
- `--focus 0..5` — focuses a specific material sphere in Scene 2 before writing `--snap`.
- `--pulse` — triggers a spring wave and steps forward before writing `--snap`.
- `--size WxH` — window logical size or `--snap` pixel dimensions (default `1280x760`).

## Headless renderer flags (`hello` & `hero`)

- `--out PATH` — output PNG (directories are created).
- `--size WxH` — render size (`hello` default `1280x720`, `hero` default `1600x900`).
- `hello --frames N` — writes `N` frames of a full orbit as `PATH_000.png …`.
- `hero --pulse` — sends an elastic spring wave across the sculpture.

If no GPU adapter is available the examples exit with a clear `no GPU adapter available` error.
