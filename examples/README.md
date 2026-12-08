# Examples

Relic ships a shared GPU/UI-free scene library (`examples/scenes`), an interactive 60–120fps desktop
demo, deterministic headless PNG renderers for CI and coding agents, and a standalone zero-copy
[Rune](https://github.com/anomalyco/rune) UI embedding example.

| Example | Crate | Demonstrates | Command |
|---------|-------|--------------|---------|
| [`scenes`](scenes/src/lib.rs) | `relic-example-scenes` | Shared GPU- and UI-free showcase scenes (`RelicSculpture`, `MaterialsStudio`, unified `Tier1Lab`), exact `LabPickInfo` raycast inspector state, `0..=128` dynamic lights & `0..=250_000` `O(1)`-stepped GPU particle stress engine, and 60-frame rolling `FrameStats` + `RenderStatsSnapshot` | `cargo test -p relic-example-scenes` |
| [`demo`](demo/src/main.rs) | `relic-example-demo` | Thin `winit` + `wgpu` shell over `relic-example-scenes`: Scene 1 (492-ingot 3D beveled liquid-gold **`RELIC`** sculpture), Scene 2 (6-sphere PBR **Materials Showcase**) & Scene 3 (unified **Tier 1 Lab** with `[` / `]` `0..=128` lights & `-` / `=` `0..=250_000` particles), ~4 Hz live telemetry title, `F3` perf logging, and `--snap PATH` | `just demo` / `cargo run -p relic-example-demo --release` |
| [`hello`](hello/src/main.rs) | `relic-example-hello` | High-level Three.js-style `Scene` + `Renderer`: 6 signature `StandardMaterial` spheres (**Liquid Gold**, **Brushed Chrome**, **Burnished Copper**, **Matte Obsidian**, **Satin Ceramic**, **Emissive Amber Core**) casting PCF shadows from the studio key light + `RibbonCurve` trails → PNG | `just hello` / `cargo run -p relic-example-hello --release -- --out out/hello.png` |
| [`hero`](hero/src/main.rs) | `relic-example-hero` | Headless 4× MSAA render of the shared 492-ingot 3D beveled liquid-gold **`RELIC`** poster sculpture (`Scene::pick_screen` center raycast, `--pulse` 3D blast + `SpringValue` shockwave) → PNG | `just hero` / `cargo run -p relic-example-hero --release -- --out out/hero.png` |
| [`rune-embed`](rune-embed) | `relic-example-rune-embed` | Standalone zero-copy 3D Relic `EmbeddedViewport` inside a full-bleed 2D Rune UI with floating obsidian-glass HUD, live PBR Material Studio, Tier 1 Raycast Inspector, `Lights` (`0..=128`) & `Particles` (`0..=250k`) stress sliders, and `F3` 60-frame sparkline performance overlay | `just rune-embed` / `cargo run --manifest-path examples/rune-embed/Cargo.toml` |

## Interactive `demo` controls

- **Hover any gold tile** — brighten its molten-gold specular glint (Scene 1) or sphere rim (Scene 2)
- **Click any 3D object** — shatter a 24-ingot 3D chunk across all 3 depth layers with spin, gravity, and elastic neighbor shockwaves (Scene 1; auto-regrows after `4.6s`), fly `SpringCamera` to inspect a material sphere up close (Scene 2), or print the exact raycast hit — mesh name, triangle `face_index`, `uv`, and world `normal` (Scene 3)
- **`[` / `]`** — step active lights down / up across `0..=128` (`Shift` for fine `±1` step)
- **`-` / `=`** — step active GPU particles down / up across `0..=250_000` (`Shift` for fine step)
- **`F3`** — toggle live console performance telemetry (`FPS`, `avg/max ms`, `draws`, `tris`, `lights`, `particles`, caches)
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

Headless & stress flags on `demo` and `rune-embed`:

- `--snap PATH` — renders one 4× MSAA 3D frame headlessly (no window) to `PATH` and exits (`rune-embed --ui-snap PATH` renders the full composited 2D HUD + 3D viewport).
- `--scene relic|materials|tier1` (`1`, `2`, or `3`; `--tier1` is shorthand for `--scene 3`) — selects the initial or snapped scene.
- `--lights 0..128` — configures active dynamic lights in the Tier 1 Lab (`0` disables all dynamic lights; `4..=128` adds multi-ring orbiting colored point lights).
- `--particles 0..250000` — configures instanced GPU particle count across the counter-rotating orbital galaxy rings.
- `--perf` — enables the `F3` performance telemetry readout on launch.
- `--size WxH` — window logical size or `--snap` pixel dimensions (default `1408x768`).
- `demo`-only snapshot flags: `--wireframe`, `--no-shadows`, `--shatter`, `--pulse`, `--focus 0..5`.

## Headless renderer flags (`hello` & `hero`)

- `--out PATH` — output PNG (directories are created).
- `--size WxH` — render size (`hello` default `1280x720`, `hero` default `1600x900`).
- `hello --frames N` — writes `N` frames of a full orbit as `PATH_000.png …`.
- `hello --no-shadows` — disables the key light's PCF shadows for A/B comparison.
- `hero --pulse` — blasts a 3D cluster of gold ingots outward with an underdamped `SpringValue` shockwave.

If no GPU adapter is available the examples exit with a clear `no GPU adapter available` error.
