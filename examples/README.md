# Examples

Relic ships a shared GPU/UI-free scene library (`examples/scenes`), an interactive 60–120fps desktop
demo, deterministic headless PNG renderers for CI and coding agents, and a standalone zero-copy
[Rune](https://github.com/anomalyco/rune) UI embedding example.

| Example | Crate | Demonstrates | Command |
|---------|-------|--------------|---------|
| [`scenes`](scenes/src/lib.rs) | `relic-example-scenes` | Shared GPU- and UI-free showcase scenes (`RelicSculpture`, `MaterialsStudio`, `Tier1Lab`, `Tier2Lab`, `Tier3Studio`, `Tier4Arena`), exact `LabPickInfo` raycast state, 3D `TransformControls` & 2D anchor controllers, deterministic `PhysicsWorld` rigid-body arena, and 60-frame rolling `FrameStats` + 1:1 `RenderStatsSnapshot` | `cargo test -p relic-example-scenes` |
| [`demo`](demo/src/main.rs) | `relic-example-demo` | Thin `winit` + `wgpu` shell over `relic-example-scenes` across Scenes `1..=6` (`Sculpture`, `Materials`, `Raycast`, `PostFX`, `Studio` with HDR IBL skybox, clearcoat/refraction/velvet/cutout, CSM + 6-face point shadows, 3D gizmos & gold selection outlines, and `Physics` with `PhysicsWorld` towers/pendulum/gate/cannon + opt-in `--features compute` 1.05M curl-noise particles & PBD `GpuSpringCloth`), ~4 Hz telemetry title, `F3` perf logging, and `--snap PATH` | `just demo` / `cargo run -p relic-example-demo --features compute --release` |
| [`hello`](hello/src/main.rs) | `relic-example-hello` | High-level Three.js-style `Scene` + `Renderer`: 6 signature `StandardMaterial` spheres (**Liquid Gold**, **Brushed Chrome**, **Burnished Copper**, **Matte Obsidian**, **Satin Ceramic**, **Emissive Amber Core**) casting PCF shadows from the studio key light + `RibbonCurve` trails → PNG | `just hello` / `cargo run -p relic-example-hello --release -- --out out/hello.png` |
| [`hero`](hero/src/main.rs) | `relic-example-hero` | Headless 4× MSAA render of the shared 492-ingot 3D beveled liquid-gold **`RELIC`** poster sculpture (`Scene::pick_screen` center raycast, `--pulse` 3D blast + `SpringValue` shockwave) → PNG | `just hero` / `cargo run -p relic-example-hero --release -- --out out/hero.png` |
| [`rune-embed`](rune-embed) | `relic-example-rune-embed` | Zero-copy Relic × Rune UI studio built on [`crates/relic-rune`](../crates/relic-rune) (`App::with_relic_config`, `ViewportPool`, `viewport_slot`, `occlude_orbit`) across Scenes `1..=6` (`Sculpture`, `Materials`, `Raycast`, `PostFX`, `Studio`, and `Physics` 1.05M compute arena) + `F3` sparkline overlay | `just rune-embed` / `cargo run --manifest-path examples/rune-embed/Cargo.toml` |
| [`minimal_view`](rune-embed/examples/minimal_view.rs) | `relic-example-rune-embed` | Concise (~50-line) declarative `use relic_rune::prelude::*;` quickstart: `App::new(AppSpec::new(...)).with_relic().run()`, `.with_scene3d("main", ...)` + `.orbit(...)`, `cx.time()`, `EnvPreset::StudioSoftbox`, `.outlined(...)`, `.on_click(...)`, and 2D `scene_anchor` + `anchor_pin` HUD badge (supports `--snap PATH`) | `cargo run --manifest-path examples/rune-embed/Cargo.toml --example minimal_view` |

## Declarative 3D + Rune Quickstart (`crates/relic-rune`)

```rust
use relic_rune::prelude::*;

#[derive(Default)]
struct AppState {
    selected: usize,
}

fn view(s: &AppState, _cx: &mut Cx<AppState>) -> El {
    el().w_full()
        .h_full()
        .with_scene3d("main", |s: &AppState, cx| {
            let t = cx.time();
            scene3d()
                .environment_preset(EnvPreset::StudioSoftbox)
                .child(
                    mesh3d("orb", SphereGeometry::new(0.8, 48), StandardMaterial::gold())
                        .rotation_y(t)
                        .outlined(s.selected == 1)
                        .on_click(|s: &mut AppState, _| s.selected ^= 1),
                )
        })
        .orbit(Vec3::ZERO, 5.5)
}

fn main() {
    App::new(AppSpec::new("Relic × Rune", (1280.0, 720.0), AppState::default, view))
        .with_relic()
        .run();
}
```

## Interactive `demo` controls

- **Hover any gold tile** — brighten its molten-gold specular glint (Scene 1) or sphere rim (Scene 2)
- **Click any 3D object** — shatter a 24-ingot 3D chunk across all 3 depth layers with spin, gravity, and elastic neighbor shockwaves (Scene 1; auto-regrows after `4.6s`), fly `SpringCamera` to inspect a material sphere up close (Scene 2), or print the exact raycast hit — mesh name, triangle `face_index`, `uv`, and world `normal` (Scenes 3 & 4, including deformed `.glb` `SkinnedMesh`, active `Lod` tier, and SAH `Bvh` torus)
- **`[` / `]`** — step active lights down / up across `0..=128` in Scene 3 (`Shift` for fine `±1` step), or step HDR exposure down / up across `0.25..=2.50` in Scene 4 (or when PostFX is active)
- **`-` / `=`** — step active GPU particles down / up across `0..=250_000` (`Shift` for fine step)
- **`B` / `O` / `T` / `F` / `V`** — toggle HDR **Bloom** (`B`), **SSAO** (`O`), cycle **ToneMapping** `ACES → AgX → Reinhard → None` (`T`), toggle **FXAA** (`F`), or toggle the `EffectComposer` PostFX pipeline (`V`, enabled by default across all scenes `1..=6`)
- **`C`** — crossfade the `.glb` kinetic arm between `"Sweep"` and `"Pulse"` animation clips in Scene 4
- **`F3`** — toggle live console performance telemetry (`FPS`, `avg/max ms`, `draws`, `tris`, `culled`, `lods`, `lights`, `particles`, caches)
- **`X`** — shatter all 492 gold ingots of the `RELIC` sculpture outward at once (Scene 1)
- **`R`** — magnetically spiral-rebuild all scattered gold ingots from left to right with an elastic `SpringValue` snap (or trigger a full-scene spring wave when intact); in Scene 3, surge the plasma orb's `energy` uniform; in Scene 4, crossfade the `.glb` kinetic arm clip
- **`W`** — toggle wireframe rendering of the Raycast Lab sculptures (Scene 3)
- **Left-drag** — orbit (`SpringCamera::orbit_by` with damped inertia)
- **Right-drag / Shift + drag** — pixel-locked pan in camera plane (`SpringCamera::pan_pixels`)
- **Scroll wheel / trackpad** — zoom (`SpringCamera::zoom_by`)
- **`Space`** — toggle gentle auto-turntable orbit
- **`1` / `2` / `3` / `4` / `5` / `6`** — switch between Scene 1 (`Sculpture`), Scene 2 (`Materials`), Scene 3 (`Raycast`), Scene 4 (`PostFX`), Scene 5 (`Studio`), and Scene 6 (`Physics`)
- **Scene 5 (`Studio`) controls** — click any hero sculpture to select it, outline it in gold, and attach the 3D RGB `TransformControls` gizmo; drag any gizmo handle to transform (suppressing camera orbit); `W` / `E` / `S` (or `M`) switches `Translate` / `Rotate` / `Scale`; `L` toggles `World` / `Local` space; `I` (or `R`) cycles HDR `EnvironmentMap` (`Sunset Sky`, `Studio Softbox .hdr`, `Nebula Studio`); `[` / `]` adjusts skybox mip blur; `H` toggles `BoxHelper` / `LightHelper` / `BvhHelper` wireframes
- **Scene 6 (`Physics`) controls** — click anywhere in 3D (or press `Space`) to fire a gravity-compensated physical cannonball at the masonry towers or PBD banner; `R` resets the rigid-body arena; `G` toggles `1.05M` zero-copy WebGPU compute curl-noise particles (`-` / `=` steps particle count); `C` toggles the `48×32` `GpuSpringCloth` flagpole banner (`[` / `]` steps wind speed)
- **`0`** — reset camera smoothly to home framing (`SpringCamera::fly_to`)
- **`Esc`** — quit

Headless & stress flags on `demo` and `rune-embed`:

- `--snap PATH` — renders one 4× MSAA 3D frame headlessly (no window) to `PATH` and exits (`rune-embed --ui-snap PATH` renders the full composited 2D HUD + 3D viewport).
- `--scene sculpture|materials|raycast|postfx|studio|physics` (`1`..`6`; `--sculpture`, `--materials`, `--raycast`, `--animation`, `--studio`, `--physics` / `--arena`, plus legacy `tier1..tier4` / `--tier1..--tier4` aliases) — selects the initial or snapped scene.
- `--postfx` / `--no-postfx` — explicitly enables or disables the HDR `EffectComposer` PostFX pipeline (enabled by default across all scenes `1..=6` unless `--no-postfx` is passed or `[V]` is toggled).
- `--lights 0..128` — configures active dynamic lights in the Raycast scene (`0` disables all dynamic lights; `4..=128` adds multi-ring orbiting colored point lights).
- `--particles 0..250000` — configures instanced GPU particle count across the counter-rotating orbital galaxy rings.
- `--perf` — enables the `F3` performance telemetry readout on launch.
- `--size WxH` — window logical size or `--snap` pixel dimensions (default `1408x768`).
- `demo`-only snapshot flags: `--wireframe`, `--no-shadows`, `--shatter`, `--pulse`, `--focus 0..5`, `--fire-at-cloth`.

## Headless renderer flags (`hello` & `hero`)

- `--out PATH` — output PNG (directories are created).
- `--size WxH` — render size (`hello` default `1280x720`, `hero` default `1600x900`).
- `hello --frames N` — writes `N` frames of a full orbit as `PATH_000.png …`.
- `hello --no-shadows` — disables the key light's PCF shadows for A/B comparison.
- `hero --pulse` — blasts a 3D cluster of gold ingots outward with an underdamped `SpringValue` shockwave.

If no GPU adapter is available the examples exit with a clear `no GPU adapter available` error.
