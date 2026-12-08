# Examples

Relic ships an interactive 60–120fps desktop demo, deterministic headless PNG renderers for CI and
coding agents, and a standalone zero-copy [Rune](https://github.com/anomalyco/rune) UI embedding
example.

| Example | Crate | Demonstrates | Command |
|---------|-------|--------------|---------|
| [`demo`](demo/src/main.rs) | `relic-example-demo` | Interactive `winit` + `wgpu` window: Scene 1 (492-ingot 3D beveled liquid-gold **`RELIC`** sculpture with 24-ingot click-to-shatter, `[X]` shatter all, and `[R]` spiral rebuild), Scene 2 (6-sphere PBR **Materials Showcase**) & Scene 3 (**Tier 1 Lab**: textured / normal- / roughness-mapped torus, cylinder, cone & capsule with PCF shadows under directional, spot, point & hemisphere lights, sorted glass shells, custom WGSL plasma orb, sprite beacons, line grid + wireframe, additive particles), `SpringCamera` orbit/pan/zoom/fly-to, `EmbeddedViewport`, plus `--snap PATH` | `just demo` / `cargo run -p relic-example-demo --release` |
| [`hello`](hello/src/main.rs) | `relic-example-hello` | High-level Three.js-style `Scene` + `Renderer`: 6 signature `StandardMaterial` spheres (**Liquid Gold**, **Brushed Chrome**, **Burnished Copper**, **Matte Obsidian**, **Satin Ceramic**, **Emissive Amber Core**) casting PCF shadows from the studio key light + `RibbonCurve` trails → PNG | `just hello` / `cargo run -p relic-example-hello --release -- --out out/hello.png` |
| [`hero`](hero/src/main.rs) | `relic-example-hero` | Headless 4× MSAA render of the 492-ingot 3D beveled liquid-gold **`RELIC`** poster sculpture (`Scene::pick_screen` center raycast, `--pulse` 3D blast + `SpringValue` shockwave) → PNG | `just hero` / `cargo run -p relic-example-hero --release -- --out out/hero.png` |
| [`rune-embed`](rune-embed) | `relic-example-rune-embed` | Standalone package embedding a zero-copy 3D Relic `EmbeddedViewport` inside a full-bleed 2D Rune UI with floating obsidian-glass HUD and live 60–120fps PBR Material Studio sliders | `just rune-embed` / `cargo run --manifest-path examples/rune-embed/Cargo.toml` |

## Interactive `demo` controls

- **Hover any gold tile** — brighten its molten-gold specular glint (Scene 1) or sphere rim (Scene 2)
- **Click any 3D object** — shatter a 24-ingot 3D chunk across all 3 depth layers with spin, gravity, and elastic neighbor shockwaves (Scene 1; auto-regrows after `4.6s`), fly `SpringCamera` to inspect a material sphere up close (Scene 2), or print the exact raycast hit — mesh name, triangle `face_index`, `uv`, and world `normal` (Scene 3)
- **`X`** — shatter all 492 gold ingots of the `RELIC` sculpture outward at once (Scene 1)
- **`R`** — magnetically spiral-rebuild all scattered gold ingots from left to right with an elastic `SpringValue` snap (or trigger a full-scene spring wave when intact); in Scene 3, surge the plasma orb's `energy` uniform
- **`W`** — toggle wireframe rendering of the Tier 1 Lab sculptures (Scene 3)
- **Left-drag** — orbit (`SpringCamera::orbit_by` with damped inertia)
- **Right-drag / Shift + drag** — pixel-locked pan in camera plane (`SpringCamera::pan_pixels`)
- **Scroll wheel / trackpad** — zoom (`SpringCamera::zoom_by`)
- **`Space`** — toggle gentle auto-turntable orbit
- **`1` / `2` / `3`** — switch between Scene 1 (Liquid-Gold `RELIC` Sculpture), Scene 2 (Signature PBR Materials Showcase), and Scene 3 (Tier 1 Lab)
- **`0`** — reset camera smoothly to home framing (`SpringCamera::fly_to`)
- **`Esc`** — quit

Headless flags on `demo`:

- `--snap PATH` — renders one 4× MSAA frame headlessly (no window) to `PATH` and exits.
- `--scene relic|materials|tier1` (`1`, `2`, or `3`; `--tier1` is shorthand for `--scene 3`) — selects the initial or snapped scene.
- `--wireframe` — starts the Tier 1 Lab in wireframe mode (Scene 3).
- `--no-shadows` — disables the Tier 1 Lab's shadow-casting key and spot lights for A/B comparison (Scene 3).
- `--shatter` — strikes two 24-ingot 3D bites out of `RELIC` and steps physics mid-explosion before writing `--snap`.
- `--pulse` — triggers a spring wave and steps forward before writing `--snap`.
- `--focus 0..5` — focuses a specific material sphere in Scene 2 before writing `--snap`.
- `--size WxH` — window logical size or `--snap` pixel dimensions (default `1408x768`).

## Headless renderer flags (`hello` & `hero`)

- `--out PATH` — output PNG (directories are created).
- `--size WxH` — render size (`hello` default `1280x720`, `hero` default `1600x900`).
- `hello --frames N` — writes `N` frames of a full orbit as `PATH_000.png …`.
- `hello --no-shadows` — disables the key light's PCF shadows for A/B comparison.
- `hero --pulse` — blasts a 3D cluster of gold ingots outward with an underdamped `SpringValue` shockwave.

If no GPU adapter is available the examples exit with a clear `no GPU adapter available` error.
