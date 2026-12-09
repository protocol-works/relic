# relic-rune

First-class, zero-copy integration between [Relic](https://github.com/protocol-works/relic) 3D
scenes and [Rune](https://github.com/anomalyco/rune) desktop UIs.

`relic-rune` upgrades any standard Rune application to `4×` MSAA + HDR 3D with two modifiers —
[`App::with_relic()`](src/compositor.rs) and [`.with_scene3d(key, |s, cx| ...)`](src/elements.rs)
(or [`canvas3d`](src/elements.rs)) inside your normal `view()` function — with zero CPU pixel
readback, automatic multi-slot HiDPI [`ViewportPool`](../relic-render) management, damped
[`SpringCamera`](../relic-physics) orbit controls, 3D raycast hover/click bubbling, and projected 2D
HUD anchor pins.

## Quickstart

Start from a single import: `use relic_rune::prelude::*;` (see
[`examples/rune-embed/examples/minimal_view.rs`](../../examples/rune-embed/examples/minimal_view.rs)
for a complete runnable app):

```rust
use relic_rune::prelude::*;

#[derive(Default)]
struct AppState {
    selected: bool,
}

fn view(s: &AppState, _cx: &mut Cx<AppState>) -> El {
    let mut stage = el()
        .w_full()
        .h_full()
        .with_scene3d("main", |s: &AppState, cx| {
            let t = cx.time();
            let checker = cx.texture_with("floor-tex", || {
                Texture2D::checkerboard(128, 8, 0x2a2f3a, 0x14171d)
            });
            scene3d()
                .environment_preset(EnvPreset::StudioSoftbox)
                .directional_light(
                    DirectionalLight::new(Vec3::new(-0.45, 0.85, 0.42), 1.35)
                        .with_cast_shadow(true),
                )
                .child(
                    mesh3d(
                        "floor",
                        PlaneGeometry::new(10.0, 10.0),
                        StandardMaterial::obsidian().with_albedo_map(checker),
                    )
                    .xyz(0.0, -0.8, 0.0),
                )
                .child(
                    mesh3d("orb", SphereGeometry::new(0.75, 48), StandardMaterial::gold())
                        .rotation_y(t)
                        .outlined(s.selected)
                        .on_click(|s: &mut AppState, _| s.selected = !s.selected),
                )
        })
        .orbit(Vec3::ZERO, 5.2);

    // Pin a 2D Rune badge onto the projected 3D orb (depth-tested for occlusion).
    if let Some(pin) = anchor_pin(
        scene_anchor("main", "orb", Vec3::new(0.0, 0.95, 0.0)),
        [-42.0, -26.0],
        |proj| {
            row()
                .key("orb-badge")
                .px(10.0)
                .py(4.0)
                .radius(999.0)
                .fill(rune_srgb_color(0x090b10, if proj.occluded { 0.40 } else { 0.88 }))
                .child(text("Gold Orb").color(rune_srgb_color(0xffe69c, 1.0)))
        },
    ) {
        stage = stage.child(pin);
    }

    // Wrap floating 2D HUD panels in `occlude_orbit` so pointer drags/scrolls don't move the 3D camera.
    stage.child(occlude_orbit(
        row()
            .key("hud-toolbar")
            .absolute(16.0, 16.0)
            .px(12.0)
            .py(6.0)
            .radius(999.0)
            .fill(rune_srgb_color(0x090b10, 0.84))
            .child(text("Click orb · Drag to orbit · Scroll to zoom")),
    ))
}

fn main() {
    App::new(AppSpec::new("Relic × Rune", (1280.0, 720.0), AppState::default, view))
        .with_relic()
        .run();
}
```

## Core API surface

- **`use relic_rune::prelude::*;`** — re-exports `relic::prelude::*` (`scene3d`, `group3d`,
  `mesh3d`, `lod3d`, `lines3d`, `points3d`, `sprite3d`, `point_light3d`, `spot_light3d`,
  `StandardMaterial`, `PhysicalMaterial`, `EnvPreset`, `Vec3`, `Quat`, ...), core Rune UI primitives
  (`App`, `AppSpec`, `Cx`, `El`, `Env`, `Runtime`, `col`, `row`, `el`, `text`, `Color`, `Cursor`),
  and `relic-rune` modifiers.
- **`App::with_relic()` / `App::with_relic_config(RelicConfig)`** — attaches `RelicCompositor<S>`
  (`4×` MSAA + HDR Bloom, SSAO, ACES Tone Mapping, FXAA, and gold selection outlines for
  `.outlined(true)` nodes). Use `RelicConfig::new().on_tick(...).is_animating(...).on_frame(...)`
  for simulation hooks or hybrid retained/compute passes (`viewport_slot(slot)`).
- **`.with_scene3d(key, |s, cx| ...)` & `canvas3d(key, |s, cx| ...)`** — mounts one or many
  independent 3D viewports inside any Rune flex/grid/split-pane layout with automatic slot allocation
  and HiDPI scaling.
- **`.orbit(target, distance)`** — attaches a damped interactive `SpringCamera` rig (left-drag
  orbits, right/middle/Shift-drag pans, scroll wheel zooms). Updating `target` or `distance` from
  `AppState` triggers a smooth damped `SpringCamera::fly_to` automatically.
- **`.environment_preset(EnvPreset)`** — configures split-sum GPU cubemap IBL and an optional
  blurred HDR skybox (`EnvPreset::StudioSoftbox`, `SunsetSky`, `NebulaStudio`, or custom `.hdr` maps
  via `cx.environment_with`).
- **`cx.time()`** — returns elapsed seconds for the slot and marks the view as actively animated for
  that frame. Scenes that do not call `cx.time()` automatically rest at `0%` GPU once camera springs
  settle.
- **`cx.anchor(node_key, local_offset)` & `scene_anchor` + `anchor_pin`** — projects a 3D node point
  into logical `[x, y]` coordinates with line-of-sight `occluded` detection. Inside a 3D builder,
  call `cx.anchor(node_key, offset)`; in your 2D Rune `view()`, pair
  `scene_anchor(viewport_key, node_key, offset)` (or `scene_window_anchor` for offset split panes)
  with `anchor_pin(anchor, [dx, dy], |proj| ...)`.
- **`occlude_orbit(panel)`** (and `occlude_orbit_and_hover`) — absorbs pointer move, drag, and wheel
  events on floating 2D HUD cards so interacting with 2D controls never orbits or zooms the 3D
  camera underneath.

## Three.js / R3F + Rune → Relic cheat sheet

| Three.js / React Three Fiber | Relic + `relic-rune` |
| --- | --- |
| `<Canvas shadows camera={...}>` | `el().w_full().h_full().with_scene3d("main", \|s, cx\| ...)` or `canvas3d("main", ...)` |
| `<OrbitControls target={...} />` | `.orbit(target, distance)` on the element, `Canvas3d`, or `scene3d()` |
| `<Environment preset="studio" />` | `scene3d().environment_preset(EnvPreset::StudioSoftbox).skybox_blur(0.25)` |
| `<group position={[x, y, z]}>` | `group3d("key").xyz(x, y, z).children(...)` |
| `<mesh onClick={...} onPointerOver={...}>` | `mesh3d("key", geom, mat).on_click(...).on_hover_enter(...).on_hover_leave(...)` |
| `new THREE.MeshStandardMaterial({ color: 0xffcb52 })` | `StandardMaterial::from_hex(0xffcb52).with_metallic(1.0).with_roughness(0.15)` |
| `new THREE.MeshPhysicalMaterial({ transmission: 1, ior: 1.52 })` | `PhysicalMaterial::refractive_glass(0xe0f2fe, 1.52, 0.05)` |
| `useFrame((state) => state.clock.elapsedTime)` | `let t = cx.time();` inside `with_scene3d` (or `RelicConfig::on_tick`) |
| `useMemo(() => buildGeometry(), [])` | `Geometry::custom(cx.mesh_with("terrain", \|\| build_mesh_data()))` |
| `useLoader(TextureLoader, ...)` / procedural texture | `cx.texture_with("albedo", \|\| Texture2D::from_rgba8(w, h, bytes))` |
| `<Html position={[0, 1, 0]}>` | `anchor_pin(scene_anchor("main", "node", Vec3::Y), [dx, dy], \|proj\| ...)` |
| `<EffectComposer><Bloom /><SSAO /></EffectComposer>` | Enabled by default (`4×` MSAA + HDR Bloom/SSAO/ACES/FXAA); override via `.post_processing(...)` |

## Coordinate & color invariants

- **Right-handed world coordinates:** `+X` right, `+Y` up, `+Z` toward the viewer (cameras look down
  `-Z` by default).
- **`wgpu` `[0, 1]` clip depth:** projection matrices map near..far to `0.0..=1.0`; 2D viewport and
  anchor coordinates use a top-left `[0.0, 0.0]` origin in logical layout points.
- **Linear RGB on the GPU vs sRGB hex helpers:** raw `Vec3` / `[f32; 3]` color fields on materials
  and lights are **linear RGB**. Pass `0xRRGGBB` sRGB literals to `*_hex` helpers
  (`StandardMaterial::from_hex`, `PhysicalMaterial::clearcoat_paint`, `Scene::with_background`,
  `AmbientLight::new`, `PointLight::new`) or convert with `srgb_to_linear(hex_rgb(0xRRGGBB))`. For
  2D `rune::Color` fills/borders, use **`rune_srgb_color(0xRRGGBB, alpha)`**.
- **Angles in radians:** all rotations (`.rotation_x/y/z`, `Quat::from_rotation_*`), vertical
  `fov_y`, `OrbitSpec` `yaw`/`pitch`, and `SpotLight` cone angles are in **radians**.

## 3 pitfalls to avoid

1. **Memoize procedural or loaded `MeshData` and `Texture2D` with `cx.mesh_with` / `cx.texture_with`:**
   Built-in parametric shapes (`SphereGeometry`, `BoxGeometry`, `TorusGeometry`, ...) automatically
   share cached GPU batches. For custom `MeshData`, `.glb`/`.obj` geometry, or procedural/decoded
   `Texture2D` maps, always wrap construction in `cx.mesh_with("key", || ...)` and
   `cx.texture_with("key", || ...)` (and `cx.environment_with` for custom HDR maps) so `init` runs
   once instead of rebuilding and re-uploading GPU buffers on every `view` commit.
2. **Use stable keys (`("tag", i)` or `Key3d::Indexed("tag", i)`) in loops:**
   `SceneReconciler` tracks hover chains, click targets, and scene-graph nodes by `Key3d`. Pass
   zero-allocation tuple keys like `mesh3d(("orb", i), ...)` (or domain IDs `("entity", item.id)`)
   rather than positional counters that shift when items are inserted or filtered.
3. **Copy Rune's exact `[patch.crates-io]` block at one matching `(git URL, rev)` into your root `Cargo.toml`:**
   Cargo ignores `[patch.crates-io]` sections declared inside dependencies, and treats any differing
   `(git URL, rev)` pair as a separate crate graph (either compiling two incompatible copies of Rune
   or warning `Patch ... was not used`). Pin `relic-rune`, `rune`, and every Rune patch to one
   identical `(git URL, rev)` in your application's workspace root `Cargo.toml`:

```toml
[dependencies]
relic = { git = "https://github.com/protocol-works/relic" }
relic-rune = { git = "https://github.com/protocol-works/relic" }
rune = { git = "https://github.com/anomalyco/rune", rev = "7f51fc9cb8a300eeba1a959a92e6afc4ef2f046c" }

[patch.crates-io]
wgpu-hal = { git = "https://github.com/anomalyco/rune", rev = "7f51fc9cb8a300eeba1a959a92e6afc4ef2f046c" }
naga = { git = "https://github.com/anomalyco/rune", rev = "7f51fc9cb8a300eeba1a959a92e6afc4ef2f046c" }
winit = { git = "https://github.com/anomalyco/rune", rev = "7f51fc9cb8a300eeba1a959a92e6afc4ef2f046c" }
sctk-adwaita = { git = "https://github.com/anomalyco/rune", rev = "7f51fc9cb8a300eeba1a959a92e6afc4ef2f046c" }
parley_engine = { git = "https://github.com/anomalyco/rune", rev = "7f51fc9cb8a300eeba1a959a92e6afc4ef2f046c" }
accesskit_windows = { git = "https://github.com/anomalyco/rune", rev = "7f51fc9cb8a300eeba1a959a92e6afc4ef2f046c" }
accesskit_atspi_common = { git = "https://github.com/anomalyco/rune", rev = "7f51fc9cb8a300eeba1a959a92e6afc4ef2f046c" }
accesskit_unix = { git = "https://github.com/anomalyco/rune", rev = "7f51fc9cb8a300eeba1a959a92e6afc4ef2f046c" }
accesskit_macos = { git = "https://github.com/anomalyco/rune", rev = "7f51fc9cb8a300eeba1a959a92e6afc4ef2f046c" }
```

## Closed-loop headless verification for coding agents

Agents building apps with `relic-rune` should verify both **interaction logic** (zero-GPU unit
tests) and **rendered pixels across time** (headless CLI snapshots):

### 1. Zero-GPU unit tests (`App::headless_relic_runtime` / `App::headless_runtime`)

Rune's `App::headless_runtime(size: (f32, f32), env: Env) -> Runtime<S>` builds the full layout,
accessibility, and input runtime without opening a window or touching a GPU. Pair it with
`RelicCompositor::step_headless(&mut rt, dt)` (or use `App::headless_relic_runtime` in one call) to
test 3D raycast clicks, hover enter/leave bubbling, `.orbit(...)` camera springs, `occlude_orbit`
HUD cards, and 2D `anchor_pin` layout rects in milliseconds:

```rust
use relic_rune::prelude::*;
use rune::compose::Compositor;

#[test]
fn clicking_3d_orb_selects_it_and_mounts_2d_anchor_badge() {
    let size = (800.0, 600.0);
    let (mut rt, mut comp) = App::new(AppSpec::new("Test", size, AppState::default, view))
        .headless_relic_runtime(size, Env::new(true, 2.0));

    comp.step_headless(&mut rt, 0.0);
    let cam = comp.slot_camera("main").expect("main slot mounted");
    let [x, y] = cam
        .project_to_screen(Vec3::ZERO, size.0, size.1)
        .expect("orb projects into viewport");

    rt.pointer_down(x, y);
    rt.pointer_up(x, y);
    comp.step_headless(&mut rt, 1.0 / 60.0);

    assert!(rt.state.selected);
    assert!(rt.find("orb-badge").is_some());
    assert!(!comp.animating() || rt.find("hud-toolbar").is_some());
}
```

### 2. Visual CLI verification & multi-timestamp snapshots

Every `App::new(...).with_relic().run()` binary inherits Rune's deterministic headless CLI in debug
builds (and in `--release` builds when `relic-rune/tooling` or `rune/tooling` is enabled):

```bash
# Discover registered AppSpec::scenes without opening a window:
cargo run --manifest-path examples/rune-embed/Cargo.toml -- --list-scenes

# Dump laid-out 2D + effect-slot rectangles and Accessibility JSON:
cargo run --manifest-path examples/rune-embed/Cargo.toml --example minimal_view -- --tree target/minimal-tree.json

# Multi-timestamp PNG snapshots — ALWAYS compare t = 0s and t = 3.0s when cx.time(),
# damped camera springs, rigid-body PhysicsWorld, or GPU cloth/particles are active:
cargo run --manifest-path examples/rune-embed/Cargo.toml --example minimal_view -- \
    --snap target/minimal-t0.png
cargo run --manifest-path examples/rune-embed/Cargo.toml --example minimal_view -- \
    --snap target/minimal-t3.png --at 3.0

# Replay timestamped pointer/key JSON scripts into a contact-sheet filmstrip:
#   my-app --script scripts/orbit.json --frames 24 --every 4 --strip target/orbit-strip.png
```

Capturing both `t0.png` and `t3.png --at 3.0` catches broken time plumbing, diverged physics/cloth
integration, clipped HUD badges during animation, and views that fail to settle cleanly.
