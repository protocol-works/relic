# relic

The standalone facade crate for [Relic](https://github.com/protocol-works/relic) — a small,
portable, Three.js-style embeddable 3D engine for Rust on `wgpu` + `glam`.

`relic` re-exports [`relic-core`](../relic-core) (`relic::core`),
[`relic-physics`](../relic-physics) (`relic::physics`), [`relic-render`](../relic-render)
(`relic::render`), `relic::glam`, `relic::wgpu`, and a single-import prelude:

```rust
use relic::prelude::*;
```

If you are embedding 3D viewports inside a **[Rune](https://github.com/anomalyco/rune)** desktop UI,
depend on [`relic-rune`](../relic-rune/README.md) (`use relic_rune::prelude::*;`,
`App::with_relic()`, and `.with_scene3d(key, |v: Scene3d<S>| ...)`) instead of wiring a custom
Rune `Compositor` by hand.

## Zero-Allocation Retained Keyed `Scene` + `SceneHost` (no GPU required for logic)

Populate static 3D geometry once in `host.init_with(|cx| ...)` and mutate only `O(k)` changing
nodes in place via `host.sync_with(&state, |s, cx| ...)` and the stack-only `NodeMut<'_>` cursor
(`cx.upsert_mesh`, `cx.upsert_group`, `cx.upsert_vat_mesh`, `cx.node(key)`, `cx.prune_scope`),
with `O(1)` memoized textures/meshes/environments, key-delegated `HitEvent` callbacks, and 3D→2D
`AnchorProjection` pins:

```rust
use relic::prelude::*;

#[derive(Default)]
struct ViewerState {
    selected: usize,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut state = ViewerState::default();
    let mut host = SceneHost::<ViewerState>::new();
    host.set_viewport_size(1280.0, 720.0);
    host.on_click(|st, hit| {
        if let Some(i) = hit.indexed_usize("orb") {
            st.selected = i;
        }
    });

    // Populate static scene geometry, lights, and memoized assets ONCE.
    host.init_with(|cx| {
        let checker = cx.texture_with("floor-tex", || {
            Texture2D::checkerboard(128, 8, 0x2a2f3a, 0x14171d)
        });
        let custom_pedestal = cx.mesh_with("pedestal-mesh", || {
            CylinderGeometry::new(2.2, 2.4, 0.25, 48).to_mesh_data()
        });

        cx.set_environment_preset(EnvPreset::StudioSoftbox)
            .set_directional_light(
                DirectionalLight::new(Vec3::new(-0.45, 0.85, 0.40), 1.3).with_cast_shadow(true),
            );
        cx.orbit(Vec3::new(0.0, 0.2, 0.0), 5.0);
        cx.upsert_mesh(
            "pedestal",
            Geometry::from_shared(custom_pedestal),
            StandardMaterial::obsidian().with_albedo_map(checker),
        )
        .set_xyz(0.0, -0.75, 0.0);

        for i in 0..3 {
            let x = (i as f32 - 1.0) * 1.6;
            cx.upsert_mesh(("orb", i), SphereGeometry::new(0.55, 48), StandardMaterial::gold())
                .set_xyz(x, 0.0, 0.0);
        }
    });

    // Mutate only the 3 moving orbs in place (0 heap allocations per frame).
    host.sync_with(&state, |s, cx| {
        let t = cx.time();
        for i in 0..3 {
            let x = (i as f32 - 1.0) * 1.6;
            if let Some(mut orb) = cx.node(("orb", i)) {
                orb.set_xyz(x, (t + i as f32).sin() * 0.12, 0.0)
                    .set_outlined(s.selected == i);
            }
        }
    });

    // Project a 3D node anchor into 2D logical [x, y] coordinates and test CPU raycast picking:
    let pin = host
        .project_anchor(("orb", 2), Vec3::ZERO)
        .expect("orb:2 projects into viewport");
    host.click(&mut state, pin.screen[0], pin.screen[1]);
    assert_eq!(state.selected, 2);

    // Render headlessly to an offscreen 4x MSAA + HDR PostFX target when a GPU adapter is present:
    if let Ok(gpu) = GpuContext::headless() {
        let target = OffscreenTarget::new_color_only(&gpu.device, 1280, 720, DEFAULT_COLOR_FORMAT);
        let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());
        let mut composer =
            EffectComposer::with_config(&gpu.device, 1280, 720, 4, PostProcessConfig::default());
        let camera = host.camera();
        renderer.render_with_composer(
            &mut composer,
            &gpu.device,
            &gpu.queue,
            host.scene(),
            &camera,
            &target,
        );
        let _rgba = target.read_rgba(&gpu.device, &gpu.queue)?;
    }
    Ok(())
}
```

For multi-viewport editors or custom window loops (`winit`, custom engines), `ViewportPool` and
`EmbeddedViewport` manage per-slot `OffscreenTarget`s (automatically using a lightweight `1×`
color-only LDR surface when HDR `EffectComposer` is active to avoid redundant outer `4×` MSAA +
depth allocations), `EffectComposer`s, and zero-copy `BlitPass` draws on your frame
`wgpu::CommandEncoder`. For Rune desktop apps, [`relic-rune`](../relic-rune/README.md) drives all
of this automatically via `App::with_relic()`, `.with_scene3d(key, |v| ...)` / `canvas3d(key)`,
`scene_anchor` + `anchor_pin`, and `occlude_orbit`.

## Three.js / R3F + Rune → Relic cheat sheet

| Three.js / R3F | Standalone `relic::prelude::*` | With Rune (`relic_rune::prelude::*`) |
| --- | --- | --- |
| `THREE.Scene` / `<Canvas>` | `Scene::new()` or `SceneHost::new()` | `.with_scene3d("main", \|v\| v.init(...).sync(...))` / `canvas3d("main")` |
| `OrbitControls` | `SpringCamera` or `cx.orbit(target, dist)` | `v.orbit(target, dist)` (auto pointer drag/wheel + `fly_to`) |
| `<Environment preset="..." />` | `scene.set_environment_preset(EnvPreset::StudioSoftbox)` | `cx.set_environment_preset(EnvPreset::StudioSoftbox)` in `.init` |
| `THREE.Group` / `<group>` | `scene.upsert_group(key, transform)` | `cx.upsert_group(key, transform)` |
| `THREE.Mesh` / `<mesh>` | `scene.upsert_mesh(key, geom, mat)` | `cx.upsert_mesh(key, geom, mat)` + `cx.node(key)` |
| `MeshStandardMaterial` | `StandardMaterial::from_hex(0xRRGGBB)` | `StandardMaterial::gold()` / `from_hex(...)` |
| `MeshPhysicalMaterial` | `PhysicalMaterial::refractive_glass(...)` / `clearcoat_paint(...)` | Same (`PhysicalMaterial::*`) |
| `Raycaster` | `scene.pick(&ray)` / `host.on_click(...)` | `v.on_click(\|s, hit\| ...)` / `v.on_hover_change(...)` / `cx.is_hovered(key)` |
| `clock.getElapsedTime()` | `host.advance_time(dt)` + `cx.time()` | `cx.time()` (auto-drives Rune display link) |
| 3D → 2D `<Html>` anchor | `cx.anchor(key, offset)` / `scene.project_key_anchor(...)` | `anchor_pin(scene_anchor("main", key, offset), [dx, dy], ...)` |
| `EffectComposer` (Bloom/SSAO) | `EffectComposer` + `PostProcessConfig::default()` | Enabled by default (`App::with_relic()`) |

## Coordinate & color invariants

- **Right-handed coordinates:** `+X` right, `+Y` up, `+Z` toward the viewer (default camera looks
  along `-Z`).
- **`[0, 1]` `wgpu` clip depth:** perspective and orthographic projections map `near..far` into
  `0.0..=1.0`; screen space `[x, y]` starts at top-left `[0.0, 0.0]`.
- **Linear RGB vs `*_hex(0xRRGGBB)` sRGB helpers:** raw `Vec3` / `[f32; 3]` color parameters on
  materials, lights, and uniforms are **linear RGB**. Use `*_hex(0xRRGGBB)` constructors
  (`StandardMaterial::from_hex`, `Scene::with_background`, `DirectionalLight::with_color_hex`) or
  `srgb_to_linear(hex_rgb(0xRRGGBB))` when authoring sRGB hex colors (and
  `relic_rune::rune_srgb_color(0xRRGGBB, alpha)` for 2D `rune::Color` values).
- **Angles in radians:** `fov_y`, Euler/axis rotations, `OrbitSpec` `yaw`/`pitch`, and `SpotLight`
  inner/outer cone angles are always in **radians**.

## 3 pitfalls to avoid

1. **Populate static geometry in `.init` and memoize custom `MeshData` / `Texture2D` via `cx.mesh_with` / `cx.texture_with`:**
   Do not rebuild static meshes, `.glb`/`.obj` assets, or `Texture2D` buffers from scratch in
   `.sync`. `cx.mesh_with(key, || ...)` keeps a stable `Arc<MeshData>` pointer so `Renderer`'s GPU
   vertex-buffer cache never re-uploads, and `cx.texture_with(key, || ...)` caches the `TextureId`
   in `O(1)`.
2. **Use stable keys (`Key3d::Indexed("tag", i)` or `("tag", i)`) and `cx.prune_scope` for dynamic lists:**
   Give dynamic children stable keys such as `("node", item.id)` inside `cx.prune_scope("items", |cx| ...)`
   so removed items are pruned automatically while retained nodes keep stable `NodeId`s, outlines,
   and hover state with zero tree allocations.
3. **Match Rune's `[patch.crates-io]` block at one `(git URL, rev)` in Rune workspaces:**
   Standalone `relic` needs zero `[patch.crates-io]` entries (`wgpu ~30.0.1` + `glam 0.34` from
   crates.io, `wgpu::Features::empty()`). When combining `relic` + `relic-rune` with `rune`, copy
   Rune's exact `[patch.crates-io]` table at the **exact same `(git URL, rev)`** into your consumer
   workspace root `Cargo.toml` (see [`crates/relic-rune/README.md`](../relic-rune/README.md)).

## Closed-loop headless verification

- **Zero-GPU unit tests:** `SceneHost`, `Scene::pick_screen`, `TransformControls`, and
  `PhysicsWorld` run entirely on the CPU (`cargo test -p relic-core -p relic-physics`). In
  `relic-rune` apps, pair Rune's `App::headless_runtime(size, env)` with `RelicCompositor` via
  `App::headless_relic_runtime(size, env)` + `comp.step_headless(&mut rt, dt)`.
- **Headless PNG & multi-timestamp CLI verification:** standalone binaries render deterministic PNGs
  via `GpuContext::headless()` + `OffscreenTarget::read_rgba` (`--out` / `--snap`), while
  `relic-rune` apps inherit Rune's `--list-scenes`, `--scene`, `--snap`, `--tree`, `--script`, and
  `--strip` flags. Whenever physics, cloth, damped springs, or `cx.time()` motion are involved,
  capture **multi-timestamp snapshots** (`--snap target/t0.png` and `--snap target/t3.png --at 3.0`)
  and inspect both images to verify motion and stability.

Enable optional zero-copy WebGPU compute (`1,000,000+` `GpuParticleSystem` & PBD `GpuSpringCloth`,
still `wgpu::Features::empty()`) with `relic = { ..., features = ["compute"] }`.

See the [root README](../../README.md), [`ARCHITECTURE.md`](../../ARCHITECTURE.md), and
[`examples/README.md`](../../examples/README.md). Licensed under MIT OR Apache-2.0.
