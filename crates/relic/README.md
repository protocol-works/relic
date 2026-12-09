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
`App::with_relic()`, and `.with_scene3d(key, |s, cx| ...)`) instead of wiring a custom Rune
`Compositor` by hand.

## Declarative `SceneView` + `SceneReconciler` (no GPU required for logic)

Author reactive 3D scenes as pure functions `fn(&S, &mut Cx3d<'_>) -> SceneView<S>` with keyed
`El3d` / `Node3d` builders (`scene3d`, `group3d`, `mesh3d`, `lod3d`, `lines3d`, `points3d`,
`sprite3d`, `point_light3d`, `spot_light3d`), `.orbit(target, distance)`,
`.environment_preset(...)`, `cx.time()`, `cx.anchor(node_key, offset)`, and `O(1)` memoized assets:

```rust
use relic::prelude::*;

#[derive(Default)]
struct ViewerState {
    selected: usize,
}

fn scene_view(s: &ViewerState, cx: &mut Cx3d<'_>) -> SceneView<ViewerState> {
    let t = cx.time();
    let checker = cx.texture_with("floor-tex", || {
        Texture2D::checkerboard(128, 8, 0x2a2f3a, 0x14171d)
    });
    let custom_pedestal = cx.mesh_with("pedestal-mesh", || {
        CylinderGeometry::new(2.2, 2.4, 0.25, 48).to_mesh_data()
    });

    scene3d()
        .environment_preset(EnvPreset::StudioSoftbox)
        .orbit(Vec3::new(0.0, 0.2, 0.0), 5.0)
        .directional_light(
            DirectionalLight::new(Vec3::new(-0.45, 0.85, 0.40), 1.3).with_cast_shadow(true),
        )
        .child(
            mesh3d(
                "pedestal",
                Geometry::from_shared(custom_pedestal),
                StandardMaterial::obsidian().with_albedo_map(checker),
            )
            .xyz(0.0, -0.75, 0.0),
        )
        .children((0..3).map(|i| {
            let x = (i as f32 - 1.0) * 1.6;
            mesh3d(("orb", i), SphereGeometry::new(0.55, 48), StandardMaterial::gold())
                .xyz(x, (t + i as f32).sin() * 0.12, 0.0)
                .outlined(s.selected == i)
                .on_click(move |st: &mut ViewerState, _| st.selected = i)
        }))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut state = ViewerState::default();
    let mut reconciler = SceneReconciler::new();
    reconciler.set_viewport_size(1280.0, 720.0);
    reconciler.reconcile_with(&state, scene_view);

    // Project a 3D node anchor into 2D logical [x, y] coordinates and test CPU raycast picking:
    let pin = reconciler
        .project_anchor(("orb", 2), Vec3::ZERO)
        .expect("orb:2 projects into viewport");
    reconciler.click(&mut state, pin.screen[0], pin.screen[1]);
    assert_eq!(state.selected, 2);

    // Render headlessly to an offscreen 4x MSAA + HDR PostFX target when a GPU adapter is present:
    if let Ok(gpu) = GpuContext::headless() {
        let target = OffscreenTarget::new(&gpu.device, 1280, 720, TargetFormats::default());
        let mut renderer = Renderer::new(&gpu.device, target.formats());
        let mut composer =
            EffectComposer::with_config(&gpu.device, 1280, 720, 4, PostProcessConfig::default());
        let camera = reconciler.camera();
        renderer.render_with_composer(
            &mut composer,
            &gpu.device,
            &gpu.queue,
            reconciler.scene(),
            &camera,
            &target,
        );
        let _rgba = target.read_rgba(&gpu.device, &gpu.queue)?;
    }
    Ok(())
}
```

For multi-viewport editors or custom window loops (`winit`, custom engines), `ViewportPool` and
`EmbeddedViewport` manage per-slot `OffscreenTarget`s, `EffectComposer`s, and zero-copy `BlitPass`
draws on your frame `wgpu::CommandEncoder`. For Rune desktop apps, [`relic-rune`](../relic-rune/README.md)
drives all of this automatically via `App::with_relic()`, `.with_scene3d(key, build)` /
`canvas3d(key, build)`, `scene_anchor` + `anchor_pin`, and `occlude_orbit`.

## Three.js / R3F + Rune → Relic cheat sheet

| Three.js / R3F | Standalone `relic::prelude::*` | With Rune (`relic_rune::prelude::*`) |
| --- | --- | --- |
| `THREE.Scene` / `<Canvas>` | `Scene::new()` or `scene3d()` + `SceneReconciler` | `.with_scene3d("main", \|s, cx\| scene3d()...)` / `canvas3d(...)` |
| `OrbitControls` | `SpringCamera` or `scene3d().orbit(target, dist)` | `.orbit(target, dist)` (auto pointer drag/wheel + `fly_to`) |
| `<Environment preset="..." />` | `EnvironmentMap::studio_softbox` / `EnvPreset` | `scene3d().environment_preset(EnvPreset::StudioSoftbox)` |
| `THREE.Group` / `<group>` | `scene.add_group(...)` / `group3d(key)` | `group3d(key).xyz(x, y, z)` |
| `THREE.Mesh` / `<mesh>` | `Mesh::new(geom, mat)` / `mesh3d(key, geom, mat)` | `mesh3d(key, geom, mat).on_click(...)` |
| `MeshStandardMaterial` | `StandardMaterial::from_hex(0xRRGGBB)` | `StandardMaterial::gold()` / `from_hex(...)` |
| `MeshPhysicalMaterial` | `PhysicalMaterial::refractive_glass(...)` / `clearcoat_paint(...)` | Same (`PhysicalMaterial::*`) |
| `Raycaster` | `scene.pick(&ray)` / `scene.pick_screen(...)` | `.on_click` / `.on_hover_enter` / `cx.is_hovered(key)` |
| `clock.getElapsedTime()` | `reconciler.advance_time(dt)` + `cx.time()` | `cx.time()` (auto-drives Rune display link) |
| 3D → 2D `<Html>` anchor | `cx.anchor(key, offset)` / `scene.project_node_anchor(...)` | `anchor_pin(scene_anchor("main", key, offset), [dx, dy], ...)` |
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

1. **Memoize custom `MeshData` and `Texture2D` via `cx.mesh_with` / `cx.texture_with`:**
   Do not rebuild custom `MeshData`, `.glb`/`.obj` assets, or `Texture2D` buffers from scratch on
   every `SceneView` pass. `cx.mesh_with(key, || ...)` keeps a stable `Arc<MeshData>` pointer so
   `Renderer`'s GPU vertex-buffer cache never re-uploads, and `cx.texture_with(key, || ...)` caches
   the `TextureId` in `O(1)`.
2. **Use stable keys (`Key3d::Indexed("tag", i)` or `("tag", i)`) in loops:**
   Give dynamic children stable keys such as `("node", i)` (or `("node", entity_id)`) so transforms,
   selection outlines, and hover state survive list edits without spurious hover-leave/enter churn.
3. **Match Rune's `[patch.crates-io]` block at one `(git URL, rev)` in Rune workspaces:**
   Standalone `relic` needs zero `[patch.crates-io]` entries (`wgpu ~30.0.1` + `glam 0.29` from
   crates.io, `wgpu::Features::empty()`). When combining `relic` + `relic-rune` with `rune`, copy
   Rune's exact `[patch.crates-io]` table at the **exact same `(git URL, rev)`** into your consumer
   workspace root `Cargo.toml` (see [`crates/relic-rune/README.md`](../relic-rune/README.md)).

## Closed-loop headless verification

- **Zero-GPU unit tests:** `SceneReconciler`, `Scene::pick_screen`, `TransformControls`, and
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
