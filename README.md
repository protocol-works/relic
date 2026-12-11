<p align="center">
  <img src="demo/relic-poster.png" alt="Relic — a 3D gold beveled-tile RELIC sculpture rendered with relic-render" width="100%">
</p>

<h1 align="center">Relic</h1>

<p align="center">
  <b>A small, portable, Three.js-style embeddable 3D engine for Rust — zero-allocation retained keyed <code>Scene</code> &amp; <code>SceneHost</code>, PBR &amp; IBL materials, raycasting, automatic instancing, rigid-body physics, and zero-copy Rune UI viewports on <code>wgpu</code> + <code>glam</code>.</b>
</p>

<p align="center">
  <a href="https://github.com/protocol-works/relic/actions/workflows/ci.yml"><img src="https://github.com/protocol-works/relic/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/rust-1.99.1-orange" alt="Rust 1.99.1">
  <img src="https://img.shields.io/badge/unsafe-forbidden-success" alt="unsafe forbidden">
  <img src="https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue" alt="License">
</p>

---

Relic gives Rust applications the pieces 3D viewports, UI compositors, editors, and interactive
scenes actually need — without an ECS, an asset pipeline, or a mandatory window loop:

| Crate | Role | GPU / UI? |
| --- | --- | --- |
| [`relic-core`](crates/relic-core) | Zero-allocation retained keyed `Scene` (`Key3d ↔ NodeId`, `NodeMut`, `upsert_mesh`, `upsert_vat_mesh`, `upsert_group`) + `SceneHost` / `Cx3d` (`.init_with`, `.sync_with`, `prune_scope`, key-delegated `HitEvent`), Three.js-style `Group`, `Mesh`, `SkinnedMesh`, `Lod`, `Sprite`, `LineSegments`, `Points`, parametric & custom `Geometry`, `Curve` / `CurvePath` / `Shape2D` paths with beveled `ExtrudeGeometry`, `TubeGeometry` & `LatheGeometry`, TrueType `Font` → extruded `TextGeometry` & SDF `SdfFontAtlas` labels, `StandardMaterial` & `PhysicalMaterial` (`clearcoat_paint`, `refractive_glass`, `diamond`, `velvet`, `alpha_cutoff`, `ao_map`), HDR `EnvironmentMap` (`EnvPreset`, `.hdr` RGBE), custom WGSL `ShaderMaterial`, `AnimationMixer`, `MorphTarget`, 64-joint `Skeleton`, `.obj`/`.mtl` & glTF 2.0 / `.glb` loaders, `TransformControls` 3D gizmos, debug helpers, BVH `DecalGeometry`, `AnchorProjection` 3D→2D pins, `Frustum` culling, and 12-bin SAH `Bvh` picking | No (`glam` only) |
| [`relic-physics`](crates/relic-physics) | Deterministic fixed-substep `PhysicsWorld` rigid-body engine (`Sphere`, 4-point SAT `Box`, `Capsule`, `O(log N)` BVH concave `TriMesh`, PGS friction solver, `DistanceJoint`, `HingeJoint`, raycast / sweep / character / vehicle queries, `sync_to_scene`), plus 1D/3D damped springs (`SpringValue`, `SpringVec3`) and `SpringCamera`, `MapControls` / `ArcballControls` / `FlyControls` camera rigs | No (`glam` + `relic-core`) |
| [`relic-render`](crates/relic-render) | Hardware-instanced `Renderer` & `EffectComposer` (SSAO, 5-mip Jimenez Bloom, ACES/AgX/Reinhard `ToneMapping`, FXAA 3.11, `OutlineConfig` selection silhouettes), multi-slot `ViewportPool` & zero-copy `EmbeddedViewport`, split-sum `IblCache` & `SkyboxPass`, 2-pass screen-space Snell refraction (`TransmissionGrabChain`), 128-light PBR, 16-tile `4096²` PCF `ShadowAtlas` (4-cascade CSM + spot + 6-face `PointLight` + cutout), `SkinnedMeshPass`, default `wgpu::Features::empty()`, and opt-in `compute` (**1,000,000+ `GpuParticleSystem`** & PBD **`GpuSpringCloth`**) | `wgpu` (`Features::empty()`) |
| [`relic`](crates/relic) | Standalone facade crate with `use relic::prelude::*;` ([guide](crates/relic/README.md)) | Re-exports above |
| [`relic-rune`](crates/relic-rune) | First-class modifier bridge for [Rune](https://github.com/anomalyco/rune) UIs: `use relic_rune::prelude::*;`, `App::with_relic()`, `.with_scene3d(key, \|v\| v.orbit(...).init(...).sync(...).on_click(...))` / `canvas3d(...)`, `scene_anchor` + `anchor_pin`, and `occlude_orbit` ([guide](crates/relic-rune/README.md)) | `relic` + `rune` |

Every default pass needs only `wgpu::Features::empty()` and plain uniform buffers (with opt-in
`--features compute` adding baseline WebGPU compute shaders & storage buffers — still
`wgpu::Features::empty()`, with graceful runtime fallback), so the same code runs on **Metal,
Vulkan, DX12, and WebGPU**. All crates are `#![forbid(unsafe_code)]`.

## Quick look (standalone `relic`)

```rust
use relic::prelude::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let gpu = GpuContext::headless()?;
    let target = OffscreenTarget::new(&gpu.device, 1280, 720, TargetFormats::default());
    let mut renderer = Renderer::new(&gpu.device, target.formats());

    let mut scene = Scene::new()
        .with_background(0x07080b)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.38))
        .with_directional_light(DirectionalLight::new(Vec3::new(-0.45, 0.82, 0.68), 1.15))
        .with_fog(Fog::new(0x07080b, 14.0, 36.0));

    let group = scene.add_group("pedestal", Transform::IDENTITY);
    scene.add_mesh_to(
        group,
        Mesh::new(BoxGeometry::new(1.4, 0.4, 1.4), StandardMaterial::obsidian())
            .with_xyz(0.0, 0.2, 0.0),
    );
    let orb = scene.add_mesh_to(
        group,
        Mesh::new(SphereGeometry::new(0.75, 64), StandardMaterial::gold())
            .with_xyz(0.0, 1.15, 0.0),
    );

    let camera = PerspectiveCamera::new(0.6, target.aspect(), 0.1, 100.0)
        .look_at(Vec3::new(0.0, 2.2, 5.5), scene.world_position(orb));
    renderer.render(&gpu.device, &gpu.queue, &scene, &camera, &target);

    // 3D picking works directly on the CPU scene — no GPU round-trip needed.
    assert_eq!(
        scene.pick_screen(&camera, 640.0, 360.0, 1280.0, 720.0).map(|hit| hit.tag),
        Some(orb),
    );

    let rgba = target.read_rgba(&gpu.device, &gpu.queue)?; // 1280 × 720 × 4 sRGB bytes
    println!("rendered {} bytes", rgba.len());
    Ok(())
}
```

## Using with Rune (`crates/relic-rune`)

Upgrade any [Rune](https://github.com/anomalyco/rune) app to zero-copy `4×` MSAA + HDR 3D with two
modifiers — `App::with_relic()` and `.with_scene3d(key, |v: Scene3d<S>| ...)` (`.init` once +
`O(k)` `.sync` + key-delegated `.on_click`) — while keeping `AppState` 100% pure domain state (no
`Compositor` boilerplate, manual `DeviceKey` tracking, per-frame tree allocations, or `last_drag`
fields):

```rust
use relic_rune::prelude::*;

#[derive(Default)]
struct AppState {
    selected: usize,
}

fn view(_s: &AppState, _cx: &mut Cx<AppState>) -> El {
    let mut stage = el()
        .w_full()
        .h_full()
        .with_scene3d("main", |v: Scene3d<AppState>| {
            v.orbit(Vec3::ZERO, 5.5)
                .init(|cx| {
                    cx.set_environment_preset(EnvPreset::StudioSoftbox)
                        .set_directional_light(
                            DirectionalLight::new(Vec3::new(-0.45, 0.85, 0.42), 1.35)
                                .with_cast_shadow(true),
                        );
                    cx.upsert_mesh("orb", SphereGeometry::new(0.8, 48), StandardMaterial::gold());
                })
                .sync(|s, cx| {
                    let t = cx.time();
                    if let Some(mut orb) = cx.node("orb") {
                        orb.set_rotation_y(t).set_outlined(s.selected == 1);
                    }
                })
                .on_click(|s, hit| {
                    if hit.is_key("orb") {
                        s.selected ^= 1;
                    }
                })
        });

    if let Some(badge) = anchor_pin(
        scene_anchor("main", "orb", Vec3::new(0.0, 1.0, 0.0)),
        [-44.0, -26.0],
        |_| {
            row()
                .px(10.0)
                .py(4.0)
                .radius(999.0)
                .fill(rune_srgb_color(0x090b10, 0.88))
                .child(text("Gold Orb").color(rune_srgb_color(0xffe69c, 1.0)))
        },
    ) {
        stage = stage.child(badge);
    }

    stage.child(occlude_orbit(
        row()
            .absolute(18.0, 18.0)
            .px(12.0)
            .py(6.0)
            .radius(999.0)
            .fill(rune_srgb_color(0x090b10, 0.82))
            .child(text("Click orb · Drag to orbit · Scroll to zoom")),
    ))
}

fn main() {
    App::new(AppSpec::new("Relic × Rune", (1280.0, 720.0), AppState::default, view))
        .with_relic()
        .run();
}
```

See [`crates/relic-rune/README.md`](crates/relic-rune/README.md) for multi-slot split-pane 3D
viewports, the Three.js / R3F → Relic cheat sheet, `[patch.crates-io]` setup, and hybrid
`App::with_relic_config(...)` GPU compute passes.

## Engine capabilities at a glance

- **Textures, shadows, transparency, custom WGSL, sprites, lines & points:** procedural & RGBA
  `Texture2D` maps, 16-tile `4096²` PCF `ShadowAtlas` (1..=4 cascade CSM directional, spot cones,
  6-face omnidirectional `PointLight`, and `alpha_cutoff` cutout shadows), back-to-front sorted
  glass & additive draws, fragment-only or full custom `ShaderMaterial`, `Sprite`, `LineSegments`,
  `Points`, and `RibbonCurve`.
- **Assets, skeletal animation, LOD & HDR PostFX:** zero-dependency `.glb` / glTF 2.0, `.obj`/`.mtl`,
  Stanford `.ply` (ASCII / binary meshes & point clouds), 3D Gaussian Splatting `.ply` / `.splat`
  (`GaussianSplatCloud`, `SplatDepthSorter`), and Radiance `.hdr` (`RGBE`) loaders, `GltfExporter` / `write_glb(&Scene)` `.glb` export with
  embedded PNG textures (`encode_png` / `decode_png`), 64-joint GPU `SkinnedMeshPass` & `MorphTarget`s,
  `AnimationMixer` crossfades, distance-switched `Lod` instancing, `Frustum` culling, and
  `EffectComposer` (SSAO, 5-mip Jimenez Bloom, ACES / AgX / Reinhard tone mapping, FXAA 3.11, and
  anti-aliased `OutlineConfig` selection silhouettes).
- **Physical PBR, 3D gizmos, decals & deterministic physics + 1M compute:** split-sum GPU cubemap
  IBL (`IblCache` + blurred `SkyboxPass`), `PhysicalMaterial` clearcoat / 2-pass screen-space Snell
  refraction (`TransmissionGrabChain`) / Charlie velvet sheen, interactive `TransformControls` 3D
  gizmos, BVH-clipped `DecalGeometry`, deterministic `PhysicsWorld` rigid-body & joint solver, and
  opt-in `--features compute` **1,000,000+ `GpuParticleSystem`** & PBD **`GpuSpringCloth`** collided
  against `PhysicsWorld`.

## Examples

Launch the interactive 60–120fps 3D demo (`just demo`) or the zero-copy Rune 3D studio
(`just rune-embed`):

```bash
cargo run -p relic-example-demo --features compute --release
cargo run --manifest-path examples/rune-embed/Cargo.toml --example minimal_view
```

Both [`examples/demo`](examples/demo) and [`examples/rune-embed`](examples/rune-embed) share 6 named
scenes from [`examples/scenes`](examples/scenes):

1. **`Sculpture`** (`[1]` / `--scene sculpture`) — 492-ingot 3D beveled liquid-gold **`RELIC`**
   sculpture; click to blast 24-cube chunks with elastic shockwaves (`[X]` shatter all, `[R]`
   magnetic spiral rebuild).
2. **`Materials`** (`[2]` / `--scene materials`) — 6-sphere Cook-Torrance GGX PBR studio (**Liquid
   Gold**, **Brushed Titanium**, **Burnished Copper**, **Matte Obsidian**, **Satin Ceramic**,
   **Emissive Amber Core**) with live sliders, albedo swatches, and click-to-focus `SpringCamera`
   fly-to.
3. **`Raycast`** (`[3]` / `--scene raycast`) — exact Möller–Trumbore triangle raycast inspector
   (`face_index`, `uv`, `normal`), `0..=128` dynamic lights, `0..=250k` instanced particles, PCF
   shadows, wireframe toggle, translucent glass, and custom WGSL plasma shader.
4. **`PostFX`** (`[4]` / `--scene postfx`) — animated 4-bone `.glb` kinetic arm (`[C]` clip
   crossfade), `.obj`+`.mtl` crystal, morph targets, 3-tier `Lod` colonnade, SAH `Bvh` torus, and
   live HDR SSAO, Jimenez Bloom, ACES/AgX/Reinhard tone mapping, exposure, and FXAA controls.
5. **`Studio`** (`[5]` / `--scene studio`) — HDR `.hdr` RGBE IBL skybox switcher, `PhysicalMaterial`
   clearcoat / refractive glass / diamond / velvet / alpha-cutout shadows, 3-cascade CSM + 6-face
   point shadows, BVH `DecalGeometry`, gold selection outlines, interactive 3D `TransformControls`
   gizmo, and projected 2D HUD anchor pins.
6. **`Physics`** (`[6]` / `--scene physics`) — deterministic `PhysicsWorld` concave `TriMesh`
   amphitheater, 4-point SAT masonry towers, `DistanceJoint` wrecking ball, `HingeJoint` gate,
   click-to-fire ballistic cannonballs, and **1.05M** zero-copy WebGPU compute curl-noise particles +
   `48×32` PBD `GpuSpringCloth` flagpole banner (`[F3]` toggles live `RenderStats`).

Single-topic **feature scenes** follow the six engine scenes in the scene menu (`--scene <id>`).
Shortcuts continue past the number keys: the first three are on `[7]`–`[9]`, the next ones on
`⌘A`, `⌘B`, `⌘C` (`Ctrl` off macOS):

| Scene | `--scene` | Shows | Controls |
|---|---|---|---|
| **Primitives** | `primitives` | The built-in parametric solids | Material, roughness, wireframe, spin |
| **Geometry** | `geometry` | Extruded and beveled outlines, lathe, tube, sweep | Bevel style, extrusion depth, detail, wireframe, spin |
| **Text** | `text` | TrueType lettering extruded per letter, SDF labels | Your own text, depth, letter spacing, bevel, captions, per-letter wave |
| **glTF Export** | `gltf-export` | A scene exported to glTF and decoded beside itself | `.glb` / `.gltf`, whole scene or one subtree, export to a file, import a `.glb` / `.gltf` as the source |
| **Splats** | `splats` | A Gaussian splat cloud through the `.ply` / `.splat` codec | Gaussians or points, density, file format, spin |
| **Camera Rigs** | `camera-rigs` | Orbit, Map, Arcball and Fly rigs over one plaza | Rig |

Each one is a module in [`examples/scenes/src/feature/`](examples/scenes/src/feature.rs) that
declares its explanation and controls as data; see
[Adding a feature scene](examples/README.md#adding-a-feature-scene). The Text scene needs a font:
`rune-embed --font FONT.ttf`, or the first common system font found.

| Example | What it shows | Run |
| --- | --- | --- |
| [`minimal_view`](examples/rune-embed/examples/minimal_view.rs) | ~50-line retained keyed-`Scene` `relic_rune::prelude::*` starter (`App::with_relic`, `.with_scene3d`, `.orbit`, `.init`, `.sync`, `.on_click`, `cx.time()`, `EnvPreset`, `set_outlined`, `scene_anchor` + `anchor_pin`, `occlude_orbit`, headless `--snap`) | `cargo run --manifest-path examples/rune-embed/Cargo.toml --example minimal_view` |
| [`rune-embed`](examples/rune-embed) | Relic × Rune 3D studio: 6 engine scenes (`Sculpture`, `Materials`, `Raycast`, `PostFX`, `Studio`, `Physics`) plus registry feature scenes, with a left scene menu, floating glass HUDs, `--list-scenes`, `--ui-snap`, and `--tree` | `just rune-embed` |
| [`demo`](examples/demo) | Native `winit` + `wgpu` 60–120fps viewer across all 6 engine scenes (`Sculpture`, `Materials`, `Raycast`, `PostFX`, `Studio`, `Physics`) and the feature scenes + `--snap PATH` | `just demo` |
| [`hello`](examples/hello) | Headless 6-material `Scene` + `Renderer` studio showcase (`StandardMaterial` presets, PCF shadows + `RibbonCurve`) → PNG | `just hello` |
| [`geometry`](examples/geometry) | Headless gallery of procedural curve, shape & sweep geometry (beveled `ExtrudeGeometry` star, gear & Bézier heart, `LatheGeometry` goblet, closed `TubeGeometry` trefoil knot, spline-swept rail; `--font Font.ttf` adds an extruded `TextGeometry` title and SDF captions) → PNG | `just geometry` |
| [`hero`](examples/hero) | Headless 4× MSAA render of the 492-ingot liquid-gold **`RELIC`** sculpture (`--pulse` blasts a 3D cluster) → PNG | `just hero` |
| [`scenes`](examples/scenes) | Shared GPU/UI-free showcase scene suite (`1..=6`), gizmo/anchor controllers, and 60-frame `FrameStats` + `RenderStatsSnapshot` | `cargo test -p relic-example-scenes` |
| [`bench_engine`](crates/relic-render/examples/bench_engine.rs) | Repeatable `--release` Retina (`2560×1440` 4× MSAA + HDR PostFX) GPU & CPU benchmark suite (PostFX, 128-light PBR, 250k points, 1.05M compute + PBD cloth, 200-body `PhysicsWorld`, 10k-ray SAH `Bvh`, 1M-splat `SplatPass`) | `cargo run -p relic-render --example bench_engine --features compute --release` |
| [`camera_rigs`](crates/relic-render/examples/camera_rigs.rs) | Headless tour of `MapControls`, `ArcballControls`, and `FlyControls`: one town rendered through each rig after a scripted 60 Hz input sequence (`--at SECONDS`) → PNG | `cargo run -p relic-render --example camera_rigs --release -- --out target/rigs.png --at 3.0` |
| [`glb_round_trip`](crates/relic-render/examples/glb_round_trip.rs) | Headless `GltfExporter` showcase: exports a textured, skinned, morphed, animated `Scene` to `.glb`, re-imports it with `parse_glb`, and renders original and round trip side by side → PNG | `cargo run -p relic-render --example glb_round_trip --release -- --out target/glb_round_trip.png` |
| [`ply_viewer`](crates/relic-render/examples/ply_viewer.rs) | Headless `.ply` / `.splat` viewer: renders a file as a lit mesh, a colored point cloud, or depth-sorted Gaussian splat discs; without a file it round-trips one of each through its format → PNG | `cargo run -p relic-render --example ply_viewer --release -- [FILE] --out target/ply_viewer.png` |
| [`splat_viewer`](crates/relic-render/examples/splat_viewer.rs) | Headless 3D Gaussian splat viewer: a `.ply` / `.splat` capture or a procedural cloud rendered through `SplatPass` (anisotropic, depth-sorted, depth-tested against meshes) beside the isotropic point preview → PNG | `cargo run -p relic-render --example splat_viewer --release -- --out target/splats.png` |

See [`examples/README.md`](examples/README.md) for every scene's headless `--snap` command and
keyboard controls.

## Add it

Relic is pre-release (`0.1.0-dev`). Depend on Git:

```toml
[dependencies]
relic = { git = "https://github.com/protocol-works/relic" }
# For Rune UI apps (plus Rune's matching [patch.crates-io] block — see crates/relic-rune/README.md):
relic-rune = { git = "https://github.com/protocol-works/relic" }
# Or pick only GPU-free crates:
relic-core = { git = "https://github.com/protocol-works/relic" }
relic-physics = { git = "https://github.com/protocol-works/relic" }
```

Relic pins `wgpu ~30.0` and `glam 0.34`; both are re-exported (`relic::wgpu`, `relic::glam`).

## Use it with your agent

Relic and `relic-rune` are built for closed-loop agent workflows — zero-GPU interaction unit tests
plus deterministic multi-timestamp headless PNG snapshots. Copy-paste this starter prompt into your
coding agent when building a 3D app or Rune viewport:

```text
Build this 3D feature with Relic + Rune (`relic_rune::prelude::*`).
Before writing code, read:
1. crates/relic-rune/README.md (or crates/relic/README.md for standalone wgpu apps) — single-import prelude, App::with_relic(), .with_scene3d(key, |v: Scene3d<S>| v.orbit(...).init(...).sync(...).on_click(...)), coordinate/sRGB invariants, and the 3 pitfalls (cx.mesh_with / cx.texture_with memoization, stable ("tag", i) keys + cx.prune_scope, and matching Rune [patch.crates-io] rev).
2. examples/rune-embed/examples/minimal_view.rs and examples/README.md — reference retained 3D + 2D anchor_pin + occlude_orbit patterns and headless CLI commands.

Verify your changes in a closed loop before finishing:
- Add a zero-GPU interaction test using `App::headless_relic_runtime` (built on Rune's `App::headless_runtime` + `RelicCompositor::step_headless`) covering 3D clicks/hover/anchors.
- Render headless snapshots (`--list-scenes`, `--tree target/tree.json`, `--snap target/t0.png`, and `--snap target/t3.png --at 3.0` whenever `cx.time()`, springs, physics, or cloth are involved) and inspect the PNGs visually.
```

Contributing to Relic itself? Read **[`AGENTS.md`](AGENTS.md)** and
**[`ARCHITECTURE.md`](ARCHITECTURE.md)**, and run **`./scripts/check.sh`** (`just check`) — it
enforces file-size ceilings, diff hygiene, Rune pin parity, and `fmt` / `clippy -D warnings` /
`test` / `doc` across the default workspace, `--features compute`, and offline `relic-rune` +
`rune-embed` (GPU tests skip cleanly when no adapter exists).

## Project

- [Architecture](ARCHITECTURE.md) · [`relic-rune` Guide](crates/relic-rune/README.md) ·
  [`relic` Guide](crates/relic/README.md) · [Examples](examples/README.md) ·
  [Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) ·
  [Code of Conduct](CODE_OF_CONDUCT.md) · [Third-party notices](THIRD_PARTY_NOTICES.md)

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT) at your option. Unless you explicitly state otherwise, any
contribution intentionally submitted for inclusion in Relic by you, as defined in the Apache-2.0
license, shall be dual licensed as above, without any additional terms or conditions.
