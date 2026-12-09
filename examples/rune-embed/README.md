# `rune-embed` & `relic-rune` — Zero-Copy Relic × Rune Integration

Integrates `4×` MSAA + HDR **Relic** 3D scenes directly into **[Rune](https://github.com/anomalyco/rune)** desktop UIs via [`crates/relic-rune`](../../crates/relic-rune) with **zero CPU pixel readback**, automatic HiDPI `ViewportPool` slot management, damped `SpringCamera` orbit controls, declarative `SceneView<S>` reconciliation, and floating obsidian-glass 2D HUD overlays.

Because `examples/rune-embed/Cargo.toml` declares its own isolated `[workspace]`, Relic's root workspace remains 100% pure crates.io `wgpu` + `glam` with zero `[patch.crates-io]` overrides.

## 15-Line Declarative 3D Quickstart (`relic_rune::prelude::*`)

Upgrade any standard Rune `App::new(AppSpec::new(...))` to HDR 3D with **two modifiers** — `.with_relic()` on `rune::App` and `.with_scene3d(key, build)` (or `canvas3d(key, build)`) on any `rune::El` inside your single `view()` function (see [`examples/minimal_view.rs`](examples/minimal_view.rs)):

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

### What `relic-rune` Handles Automatically

1. **Multi-slot discovery & HiDPI `ViewportPool` compositing**:
   Each `.with_scene3d(key, ...)` / `canvas3d(key, ...)` maps `key` (`Key3d`) to a deterministic internal `El::effect` mark, resolves laid-out `[x, y, w, h]` + HiDPI scale automatically, renders `4×` MSAA + HDR `PostProcessConfig::default()` (Bloom, SSAO, ACES Tone Mapping, FXAA), and blits every active 3D slot in painter order inside Rune's UI pass.
2. **Zero-state-clutter damped `.orbit(target, distance)` & 3D pointer events**:
   `RelicCompositor<S>` owns per-slot damped `SpringCamera` rigs and `SceneReconciler<S>` trees — left-drag orbits, right/middle/Shift-drag pans, scroll wheel zooms, and short clicks raycast into `.on_click` / `.on_hover` / `.on_hover_enter` / `.on_hover_leave` / `.on_background_click` with zero camera or `last_drag` fields in `AppState`.
3. **2D-over-3D HUD occlusion & 3D-to-2D anchors**:
   `occlude_orbit(panel)` absorbs drag, hover, and scroll events over floating 2D glass cards; `scene_anchor("main", key, offset)` + `anchor_pin(...)` pins 2D Rune badges directly onto projected 3D nodes; and `cx.time()` automatically keeps the display link running at 60–120 FPS only when a mounted 3D view animates.
4. **Hybrid retained & GPU compute scaling (`with_relic_config`)**:
   Advanced editors (such as [`src/main.rs`](src/main.rs)'s 6-scene studio and `1.05M` WebGPU compute particle + PBD cloth arena) attach `.with_relic_config(RelicConfig::new().on_frame(...))` and `viewport_slot(slot)` without writing raw `Compositor` / `DeviceKey` / `f.ui.prepare` / `draw_with` boilerplate.

## Run

```bash
# Minimal ~50-line declarative 3D + 2D anchor example (interactive window or headless `--snap`):
cargo run --manifest-path examples/rune-embed/Cargo.toml --example minimal_view
cargo run --manifest-path examples/rune-embed/Cargo.toml --example minimal_view -- --snap out/minimal-view.png

# Full 6-scene Relic × Rune 3D Studio (interactive 60-120fps native window, or `just rune-embed`):
cargo run --manifest-path examples/rune-embed/Cargo.toml

# Headless 3D-viewport-only PNG (`--scene 1..6`, `--raycast`, `--studio`, `--physics`, `--size WxH`):
cargo run --manifest-path examples/rune-embed/Cargo.toml -- --snap out/rune-embed-sculpture.png
cargo run --manifest-path examples/rune-embed/Cargo.toml -- --raycast --snap out/rune-embed-raycast.png

# Headless full-window Rune snapshots (HUD + composited 3D) via Rune's tooling (`--ui-snap` maps to Rune's `--snap`):
cargo run --manifest-path examples/rune-embed/Cargo.toml -- --ui-snap out/rune-embed-sculpture-ui.png
cargo run --manifest-path examples/rune-embed/Cargo.toml -- --scene materials --ui-snap out/rune-embed-materials.png
cargo run --manifest-path examples/rune-embed/Cargo.toml -- --scene raycast --ui-snap out/rune-embed-raycast-ui.png
cargo run --manifest-path examples/rune-embed/Cargo.toml -- --scene postfx --perf --ui-snap out/rune-embed-postfx-perf.png
cargo run --manifest-path examples/rune-embed/Cargo.toml -- --scene studio --perf --ui-snap out/rune-embed-studio-perf.png
cargo run --manifest-path examples/rune-embed/Cargo.toml -- --scene physics --perf --ui-snap out/rune-embed-physics-perf.png

# Format check, lint, & headless tests across both `relic-rune` and `rune-embed`:
cargo fmt --manifest-path examples/rune-embed/Cargo.toml --check
cargo clippy --manifest-path examples/rune-embed/Cargo.toml --offline -p relic-rune -p relic-example-rune-embed --all-targets -- -D warnings
cargo test --manifest-path examples/rune-embed/Cargo.toml --offline -p relic-rune -p relic-example-rune-embed
```

## Controls

- **`1` / `Sculpture [1]`** — Full-bleed poster-accurate 3-layer-deep (`492`-ingot) rounded/beveled liquid-gold **`RELIC`** sculpture on pure `#000000`; hover any ingot to gleam, or **click any gold ingot** to blast 24 cubes outward with 3D spin, gravity, and elastic neighbor shockwaves (auto-regrows after `4.6s`)
- **`X` / `Shatter [X]`** — detonate all 492 gold ingots outward at once
- **`R` / `Rebuild [R]`** — magnetically spiral all scattered gold ingots back into their exact home slots from left to right with an elastic `SpringValue` snap (or send a gleaming spring wave when already intact)
- **`2` / `Materials [2]`** — Interactive 6-sphere Cook-Torrance GGX PBR Material Studio with live 60–120fps sliders (**Metallic** `0..1`, **Roughness** `0.04..1`, **Rim Fresnel** `0..1`, **Emissive Glow** `0..2`), 8 **Albedo Tint** swatches (**Gold**, **Chrome**, **Copper**, **Obsidian**, **Ceramic**, **Amber**, **Emerald**, **Cobalt**), **`Reset Preset`**, and click-to-focus `SpringCamera` fly-to
- **`3` / `Raycast [3]`** — Obsidian studio showcasing exact triangle raycasting, shadows, custom shaders, and lighting/particle stress: `Texture2D` albedo / normal / roughness-mapped `TorusGeometry`, `CylinderGeometry`, `ConeGeometry`, and `CapsuleGeometry` sculptures on a textured stage with PCF shadows (shadow-casting `DirectionalLight` + magenta `SpotLight`), three orbiting `PointLight`s, a `HemisphereLight`, `StandardMaterial::glass` shells, an animated `ShaderMaterial::from_fragment` plasma hologram driven by custom uniforms, a `LineSegments` grid + wireframe overlays, additive `Texture2D::radial_glow` `Sprite` beacons, and an orbiting additive `Points` field. The floating glass **Raycast Inspector** shows the exact `Scene::pick` hit under the pointer (mesh name, `face_index`, `UV (u, v)`, world `normal`, point, distance) — click through the torus hole and the ray misses the torus. **Shadows**, **Wireframe**, **Glass / Shader**, and **Particles** switches toggle the features live; **`R`** sends a plasma pulse
- **`4` / `PostFX [4]`** — HDR **PostFX & Animation Studio**: imported glTF/GLB 4-bone kinetic arm with live `Sweep` ↔ `Pulse` `AnimationMixer` crossfading, Wavefront `.obj`+`.mtl` crystal, morph-target sculpture, 3-tier `Lod` colonnade, `Frustum` culling ring, SAH `Bvh` torus, and live **ACES / AgX / Reinhard / None** tone mapping, **Exposure**, **Bloom**, **SSAO**, and **FXAA 3.11** controls
- **`5` / `Studio [5]`** — **IBL & Physical PBR Studio**: live HDR `EnvironmentMap` switcher (`Sunset`, `Softbox .hdr` RGBE round-trip, `Nebula`), **Skybox Blur** slider, clearcoat / refractive glass (`IOR 1.52`) / diamond (`IOR 2.42`) / velvet sheen / alpha-cutout shadow lineup, 3-cascade CSM + 6-face `PointLight` shadows, BVH `DecalGeometry`, interactive 3D RGB `TransformControls` gizmo (`Move` / `Rotate` / `Scale`, `World` / `Local`, suppressing orbit while dragging handles), gold selection outlines, debug helpers, and 3D-projected **2D Viewport Anchor Pins** (dimming when occluded)
- **`6` / `Physics [6]`** — **Physics & 1M Compute Arena**: deterministic `PhysicsWorld` concave `TriMesh` amphitheater, 4-point SAT masonry towers, `DistanceJoint` wrecking-ball pendulum, `HingeJoint` gate, click-to-fire gravity-compensated physical cannonballs (`Space` / `Fire Cannon`, `R` reset), plus zero-copy **`1.05M` WebGPU compute curl-noise particles** & **`48×32` PBD `GpuSpringCloth` banner** composited inside the HDR `EffectComposer` pass
- **`F3` / top-right telemetry pill (`--perf`)** — toggleable 60-frame sparkline + live `EmbeddedViewport::stats()` performance overlay
- **Drag** — smooth 1:1 linear damped orbit (`SpringCamera::orbit_by`); **`P` / `Orbit [P]`** — toggle pan mode (`SpringCamera::pan_pixels`)
- **Scroll wheel** — smooth zoom (`SpringCamera::zoom_by`)
- **`Space` / `Turntable [Space]`** — toggle continuous turntable orbit
- **`0` / `Reset [0]`** — return `SpringCamera` to home framing (`SpringCamera::fly_to`)
