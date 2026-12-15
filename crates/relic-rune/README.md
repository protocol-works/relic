# relic-rune

Zero-copy [Relic](https://github.com/protocol-works/relic) 3D viewports inside
[Rune](https://github.com/anomalyco/rune) UIs.

Two modifiers upgrade a Rune app: [`App::with_relic()`](src/compositor.rs) and
[`.with_scene3d(key, ...)`](src/elements.rs) on any element in your `view()`. The viewport is
composited under Rune's 2D layer with no pixel readback, the scene is retained (`init` once, `sync`
in place), and the app rests at 0% GPU once motion settles.

## Quickstart

One import, `use relic_rune::prelude::*;`, brings in Relic's prelude, the Rune primitives and the
modifiers. [`minimal_view.rs`](../../examples/rune-embed/examples/minimal_view.rs) is this app,
runnable:

```rust
use relic_rune::prelude::*;

#[derive(Default)]
struct AppState {
    selected: bool,
}

fn view(_s: &AppState, _cx: &mut Cx<AppState>) -> El {
    let mut stage = el()
        .w_full()
        .h_full()
        .with_scene3d("main", |v: Scene3d<AppState>| {
            v.orbit(Vec3::ZERO, 5.2)
                .init(|cx| {
                    let checker = cx.texture_with("floor-tex", || {
                        Texture2D::checkerboard(128, 8, 0x2a2f3a, 0x14171d)
                    });
                    cx.set_environment_preset(EnvPreset::StudioSoftbox)
                        .set_directional_light(
                            DirectionalLight::new(Vec3::new(-0.45, 0.85, 0.42), 1.35)
                                .with_cast_shadow(true),
                        );
                    cx.upsert_mesh(
                        "floor",
                        PlaneGeometry::new(10.0, 10.0),
                        StandardMaterial::obsidian().with_albedo_map(checker),
                    )
                    .set_xyz(0.0, -0.8, 0.0);
                    cx.upsert_mesh("orb", SphereGeometry::new(0.75, 48), StandardMaterial::gold());
                })
                .sync(|s, cx| {
                    let t = cx.time();
                    if let Some(mut orb) = cx.node("orb") {
                        orb.set_rotation_y(t).set_outlined(s.selected);
                    }
                })
                .on_click(|s, hit| {
                    if hit.is_key("orb") {
                        s.selected = !s.selected;
                    }
                })
        });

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

## API

- **`App::with_relic()`** attaches the compositor with 4× MSAA and HDR post-processing on.
  `App::with_relic_config(RelicConfig::new()...)` adds `on_tick`, `is_animating` and `on_frame`
  hooks for simulations and custom GPU passes.
- **`.with_scene3d(key, |v| ...)`** / **`canvas3d(key)`** mounts a viewport in any Rune layout, as
  many as you like. `.init` runs once on mount; `.sync` updates nodes in place and is skipped on
  pure camera frames. `.on_click`, `.on_background_click`, `.on_hover` and `.on_hover_change`
  receive the key that was hit.
- **`.orbit(target, distance)`** adds a damped orbit camera: left-drag orbits, right-, middle- or
  Shift-drag pans, the wheel zooms. Changing `target` or `distance` from state flies there.
- **`cx.set_environment_preset(EnvPreset)`** sets image-based lighting and an optional skybox;
  `cx.environment_with` loads a custom `.hdr`.
- **`cx.time()`** returns the slot's elapsed seconds and marks it animating. A scene that never
  calls it stops drawing once the camera settles. With temporal anti-aliasing on
  (`.post_processing(Some(config.with_taa(TaaConfig::new())))`), a slot also draws until the
  jitter sequence has accumulated, then rests; a redraw for the UI alone does not restart it,
  while a scene edit does. An `on_frame` hook whose custom draws change calls
  `RelicFrame::note_taa_content_changed(slot)`, or marks moving ones (GPU particles, cloth)
  through `RelicFrame::present_scene_with_reactive_draws` so TAA leaves no trails behind them.
  With `TaaConfig::with_upscaling(true)`, a pool render scale below `1`
  (`ViewportPool::set_render_scale`) renders the scene smaller and TAA reconstructs the slot's
  full size instead of stretching it. Custom draws then take
  `RelicFrame::taa_jittered_camera(slot, &camera, postfx)` so they land where the scene does.
- **`anchor_pin(scene_anchor(viewport, node, offset), [dx, dy], |proj| ...)`** pins a 2D element to
  a 3D point, with `proj.occluded` telling you when the point is hidden. Use `scene_window_anchor`
  for viewports offset inside split panes.
- **`occlude_orbit(panel)`** (and `occlude_orbit_and_hover`) stops pointer input on a floating HUD
  panel from reaching the camera underneath.

## React Three Fiber → relic-rune

| Three.js / React Three Fiber | Relic + `relic-rune` |
| --- | --- |
| `<Canvas shadows camera={...}>` | `el().w_full().h_full().with_scene3d("main", \|v\| ...)` or `canvas3d("main")` |
| `<OrbitControls target={...} />` | `v.orbit(target, distance)` / `v.orbit_angles(yaw, pitch)` / `v.orbit_with(spec)` |
| `<Environment preset="studio" />` | `cx.set_environment_preset(EnvPreset::StudioSoftbox).set_skybox_blur(0.25)` in `.init` |
| `<group position={[x, y, z]}>` | `cx.upsert_group("key", Transform::from_xyz(x, y, z))` + `cx.upsert_mesh_in("key", ...)` |
| `<mesh onClick={...} onPointerOver={...}>` | `cx.upsert_mesh("key", geom, mat)` + slot `.on_click(\|s, hit\| ...)` / `.on_hover_change(...)` |
| `new THREE.MeshStandardMaterial({ color: 0xffcb52 })` | `StandardMaterial::from_hex(0xffcb52).with_metallic(1.0).with_roughness(0.15)` |
| `new THREE.MeshPhysicalMaterial({ transmission: 1, ior: 1.52 })` | `PhysicalMaterial::refractive_glass(0xe0f2fe, 1.52, 0.05)` |
| `useFrame((state) => state.clock.elapsedTime)` | `let t = cx.time();` inside `.sync` (or `RelicConfig::on_tick`) |
| `useMemo(() => buildGeometry(), [])` | `Geometry::from_shared(cx.mesh_with("terrain", \|\| build_mesh_data()))` |
| `useLoader(TextureLoader, ...)` / procedural texture | `cx.texture_with("albedo", \|\| Texture2D::from_rgba8(w, h, bytes))` |
| `<Html position={[0, 1, 0]}>` | `anchor_pin(scene_anchor("main", "node", Vec3::Y), [dx, dy], \|proj\| ...)` |
| `<EffectComposer><Bloom /><SSAO /></EffectComposer>` | Enabled by default (`4×` MSAA + HDR Bloom/SSAO/ACES/FXAA); override via `.post_processing(...)` |

Conventions (right-handed, `+Y` up, radians, linear RGB with sRGB-decoding `*_hex` constructors)
are in [ARCHITECTURE.md](../../ARCHITECTURE.md#conventions); for 2D Rune colors use
`rune_srgb_color(0xRRGGBB, alpha)`. The [two scene pitfalls](../relic/README.md#two-pitfalls)
(memoize assets, key dynamic lists) apply here unchanged.

## Depending on Rune

Cargo ignores `[patch.crates-io]` sections inside dependencies, and treats any differing
`(git URL, rev)` pair as a separate crate. Pin `rune` and every Rune patch to the one rev
`relic-rune` uses, in your workspace root `Cargo.toml`:

```toml
[dependencies]
relic = { git = "https://github.com/protocol-works/relic" }
relic-rune = { git = "https://github.com/protocol-works/relic" }
rune = { git = "https://github.com/anomalyco/rune", rev = "6f892d4753ebf2056ffe0ce273d0731e90bce1bf" }

[patch.crates-io]
wgpu-hal = { git = "https://github.com/anomalyco/rune", rev = "6f892d4753ebf2056ffe0ce273d0731e90bce1bf" }
naga = { git = "https://github.com/anomalyco/rune", rev = "6f892d4753ebf2056ffe0ce273d0731e90bce1bf" }
winit = { git = "https://github.com/anomalyco/rune", rev = "6f892d4753ebf2056ffe0ce273d0731e90bce1bf" }
sctk-adwaita = { git = "https://github.com/anomalyco/rune", rev = "6f892d4753ebf2056ffe0ce273d0731e90bce1bf" }
parley_engine = { git = "https://github.com/anomalyco/rune", rev = "6f892d4753ebf2056ffe0ce273d0731e90bce1bf" }
```

`scripts/check-rune-pins.sh` checks this for the repository's own manifests. Standalone `relic`
needs no patches.

## Optional GPU features: compressed textures

Relic runs on `wgpu::Features::empty()`, and that is what `RelicConfig` requests by default. Rune
owns the device, so optional features are requested through `RelicConfig::features(...)`; Rune
enables the subset its adapter offers, which means asking never fails. To keep block-compressed
textures (BC and ASTC, for example decoded from KTX2) compressed in GPU memory instead of uploading
them as RGBA8:

```rust
App::new(spec).with_relic_config(RelicConfig::new().features(TEXTURE_COMPRESSION_FEATURES))
```

**Cost on macOS:** Rune's native Metal backend (the default there) offers neither BC nor ASTC. When
a compositor wants a feature that backend lacks, Rune draws the whole app, 2D UI included, with
wgpu instead and reports a one-time `GpuBackendFeatureFallback` diagnostic. That is why the opt-in
is not on by default: enable it when texture memory matters more to your app than Rune's native
renderer. Where Rune already draws with wgpu the request is free. `scene_stats(key)` reports
`compressed_textures` and `texture_bytes`, so the saving can be measured.

## Testing without a GPU

`App::headless_relic_runtime` builds Rune's layout, accessibility and input runtime with the Relic
compositor attached, with no window and no device. Clicks, hover, camera springs and anchor pins
are testable in milliseconds:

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

## Headless snapshots

Every `App::new(...).with_relic().run()` binary inherits Rune's headless CLI (`--list-scenes`,
`--scene`, `--snap`, `--at`, `--tree`, `--script`, `--strip`) in debug builds, and in release with
the `tooling` feature. Compare `--snap t0.png` with `--snap t3.png --at 3.0` whenever `cx.time()`,
springs, physics or cloth are active: it catches broken time plumbing, diverging simulations and
views that never settle. Commands are in
[examples/README.md](../../examples/README.md#headless-verification).
