# `rune-embed` — Zero-Copy Relic × Rune Integration

Embeds a full-bleed 4× MSAA **Relic** 3D viewport (`EmbeddedViewport`, `Scene`, custom molten-gold ingot `MeshData`, Cook-Torrance GGX `StandardMaterial` presets, `RibbonCurve`, `SpringCamera`, `SpringValue`, and `Scene::pick_screen` raycasting) inside a 2D **[Rune](https://github.com/anomalyco/rune)** desktop UI with a whisper-clean floating obsidian-glass HUD, live interactive PBR sliders, and **zero CPU pixel readback**.

Because `examples/rune-embed/Cargo.toml` declares its own empty `[workspace]`, Relic's root workspace remains 100% pure crates.io `wgpu` + `glam` with zero `[patch.crates-io]` overrides.

## How Zero-Copy Compositing Works

1. **Full-bleed 2D layout slot with `rune::effect(RELIC_SLOT)`**:
   The slot spans the entire window on pure `#000000` black and participates in Rune's pointer hover (`on_pointer_move_local`), 1:1 linear drag (`on_drag`), and scroll zoom (`on_wheel_handler`).
2. **Encode 3D directly onto Rune's GPU encoder via `EmbeddedViewport::encode_frame`**:
   Inside `Compositor::render(&mut self, f: &mut Frame<'_, AppState>)`, Relic queries `f.rt.presented(VIEWPORT_KEY)` for the laid-out pixel rectangle, steps `SpringCamera` + shatter/rebuild physics, and calls `viewport.encode_frame(f.device, f.queue, f.encoder, scene, &camera, px_w, px_h, f.format)` — auto-resizing the 4× MSAA `OffscreenTarget` when the window changes size.
3. **Blit in painter order with `EmbeddedViewport::blit` inside `f.ui.draw_with(...)`**:
   When Rune's UI painter reaches `site.mark == RELIC_SLOT`, `viewport.blit(...)` composites the MSAA-resolved texture straight into `site.instance.rect` so the floating top glass pill bar, bottom obsidian-glass dock, and Scene 2 interactive PBR Material Studio card paint crisply on top of the 3D scene.

## Rune × Relic Integration Tips

1. **Floating 2D HUD occlusion (`occlude_3d`)**:
   Because the `rune::effect(RELIC_SLOT)` canvas is full-bleed behind floating 2D glass panels, wrap floating cards/docks in `occlude_3d` (attaching move, drag, and wheel handlers) so pointer interactions over 2D controls never leak through to the 3D viewport.
2. **Cumulative `Drag.dx / dy` (`last_drag`)**:
   Rune's `on_drag` callback reports cumulative pointer displacement since `Phase::Down`. Diff `(drag.dx, drag.dy)` against `last_drag: [f32; 2]` (reset on `Phase::Down`) before calling `SpringCamera::orbit_by` or `SpringCamera::pan_pixels` so camera motion stays 1:1 linear.
3. **Linear sRGB colors (`srgb_decode`)**:
   `rune::Color` expects linear RGB floats (`rune::theme::srgb_decode`), matching Relic's linear GPU color pipeline (`srgb_to_linear` and `*_hex` builders).

## Run

```bash
# Interactive 60-120fps native window (or `just rune-embed` from repo root):
cargo run --manifest-path examples/rune-embed/Cargo.toml

# Headless 3D-viewport-only PNG (rendered before any window opens; `--scene 1..6`, `--raycast`, `--studio`, `--physics`, `--size WxH`):
cargo run --manifest-path examples/rune-embed/Cargo.toml -- --snap out/rune-embed-sculpture.png
cargo run --manifest-path examples/rune-embed/Cargo.toml -- --raycast --snap out/rune-embed-raycast.png

# Headless full-window Rune snapshots (HUD + composited 3D) via Rune's tooling (`--ui-snap` maps to Rune's `--snap`):
cargo run --manifest-path examples/rune-embed/Cargo.toml -- --ui-snap out/rune-embed-sculpture-ui.png
cargo run --manifest-path examples/rune-embed/Cargo.toml -- --scene materials --ui-snap out/rune-embed-materials.png
cargo run --manifest-path examples/rune-embed/Cargo.toml -- --scene raycast --ui-snap out/rune-embed-raycast-ui.png
cargo run --manifest-path examples/rune-embed/Cargo.toml -- --scene postfx --perf --ui-snap out/rune-embed-postfx-perf.png
cargo run --manifest-path examples/rune-embed/Cargo.toml -- --scene studio --perf --ui-snap out/rune-embed-studio-perf.png
cargo run --manifest-path examples/rune-embed/Cargo.toml -- --scene physics --perf --ui-snap out/rune-embed-physics-perf.png

# Format check, lint, & headless 3D raycast + PBR slider + Raycast inspector tests:
cargo fmt --manifest-path examples/rune-embed/Cargo.toml --check
cargo clippy --manifest-path examples/rune-embed/Cargo.toml --all-targets -- -D warnings
cargo test --manifest-path examples/rune-embed/Cargo.toml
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
