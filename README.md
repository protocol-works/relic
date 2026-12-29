# Relic

A small, portable, Three.js-style 3D engine for Rust on `rune-gpu` + `glam`: a retained keyed scene, PBR
and IBL materials, raycasting, automatic instancing, deterministic physics, and zero-copy viewports
inside [Rune](https://github.com/anomalyco/rune) UIs.

No ECS, no asset pipeline, no mandatory window loop. Every scene renders headless, so an agent can
write a PNG at any timestamp and check its own work.

<p align="center">
  <img src="demo/relic-poster.png" alt="A gold beveled-tile RELIC sculpture rendered with Relic" width="100%">
</p>

<p align="center">
  <a href="https://github.com/protocol-works/relic/actions/workflows/ci.yml"><img src="https://github.com/protocol-works/relic/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/rust-1.99.1-orange" alt="Rust 1.99.1">
  <img src="https://img.shields.io/badge/unsafe-forbidden-success" alt="unsafe forbidden">
  <img src="https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue" alt="License">
</p>

```rust
use relic::prelude::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let gpu = GpuContext::headless()?;
    let target = OffscreenTarget::new(&gpu.device, 1280, 720, TargetFormats::default());
    let mut renderer = Renderer::new(&gpu.device, target.formats());

    let mut scene = Scene::new()
        .with_background(0x07080b)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.38))
        .with_directional_light(DirectionalLight::new(Vec3::new(-0.45, 0.82, 0.68), 1.15));

    let orb = scene.add_mesh(
        Mesh::new(SphereGeometry::new(0.75, 64), StandardMaterial::gold()).with_xyz(0.0, 1.15, 0.0),
    );

    let camera = PerspectiveCamera::new(0.6, target.aspect(), 0.1, 100.0)
        .look_at(Vec3::new(0.0, 2.2, 5.5), scene.world_position(orb));
    renderer.render(&gpu.device, &gpu.queue, &scene, &camera, &target);

    // Picking runs on the CPU scene, with no GPU round trip.
    let hit = scene.pick_screen(&camera, 640.0, 360.0, 1280.0, 720.0);
    assert_eq!(hit.map(|hit| hit.tag), Some(orb));

    let rgba = target.read_rgba(&gpu.device, &gpu.queue)?; // 1280 × 720 × 4 sRGB bytes
    println!("rendered {} bytes", rgba.len());
    Ok(())
}
```

## Crates

| Crate | What it holds | Depends on |
| --- | --- | --- |
| [`relic-core`](crates/relic-core) | Keyed `Scene` and `SceneHost`, geometry, curves and 3D text, materials, lights, animation, picking, gizmos, and file loaders | `glam` |
| [`relic-physics`](crates/relic-physics) | Deterministic rigid bodies, joints and queries, damped springs, camera rigs | `relic-core` |
| [`relic-render`](crates/relic-render) | `Renderer`, shadows, IBL, refraction, post-processing, Gaussian splats, embeddable viewports | `relic-core`, `rune-gpu`, `rune-wgsl` |
| [`relic-image`](crates/relic-image) | PNG, JPEG, KTX2 and WebP decoding into `Texture2D` | `relic-core` |
| [`relic`](crates/relic) | Facade: `use relic::prelude::*;` ([guide](crates/relic/README.md)) | the four above |
| [`relic-rune`](crates/relic-rune) | Rune bridge: `App::with_relic()` and `.with_scene3d(...)` ([guide](crates/relic-rune/README.md)) | `relic`, `rune` |

Default builds request `wgpu::Features::empty()` and use only uniform buffers, so the same code
runs on Metal, Vulkan, DX12 and WebGPU. Compute shaders (GPU particles, cloth and froxel fog),
image decoding and compressed textures are opt-in. Every crate is `#![forbid(unsafe_code)]`.

## With Rune

Two modifiers put a 3D viewport in a Rune app: `App::with_relic()` and `.with_scene3d(key, ...)`.
State stays plain domain data; the scene is built once in `init` and updated in place in `sync`.

```rust
use relic_rune::prelude::*;

#[derive(Default)]
struct AppState {
    selected: bool,
}

fn view(_s: &AppState, _cx: &mut Cx<AppState>) -> El {
    el().w_full().h_full().with_scene3d("main", |v: Scene3d<AppState>| {
        v.orbit(Vec3::ZERO, 5.5)
            .init(|cx| {
                cx.set_environment_preset(EnvPreset::StudioSoftbox);
                cx.upsert_mesh("orb", SphereGeometry::new(0.8, 48), StandardMaterial::gold());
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
    })
}

fn main() {
    App::new(AppSpec::new("Relic × Rune", (1280.0, 720.0), AppState::default, view))
        .with_relic()
        .run();
}
```

The [`relic-rune` guide](crates/relic-rune/README.md) covers 2D badges pinned to 3D nodes, HUD
panels, split-pane viewports and the `[patch.crates-io]` block a Rune app needs.

## Examples

```bash
just demo         # interactive winit viewer with every scene
just rune-embed   # the same scenes in a Rune studio with a scene menu and HUD
just run-web      # that studio in the browser, on WebGPU
just hello        # headless render to a PNG
```

The [examples index](examples/README.md) lists every example and scene with its headless command
and keyboard controls.

## Feature gallery

| | | |
| :---: | :---: | :---: |
| ![Modern PBR Papers](demo/feature-pbr-papers.jpg)<br/>**Modern PBR Papers** — Multi-scattering GGX, PBR Neutral, glints & hex-tiling | ![VBGI, Procedural Sky & LOD](demo/feature-vbgi-atmosphere.jpg)<br/>**VBGI, Sky & LOD** — Visibility-bitmask SSGI, Rayleigh/Mie sky, froxel fog & LOD | ![Volumetric Light Shafts](demo/feature-light-shafts.jpg)<br/>**Volumetric Light Shafts** — Stained-glass gobo beams & room-AABB clipped shafts |
| ![Volumetric Clouds](demo/feature-sky-clouds.jpg)<br/>**Volumetric Clouds** — Temporal raymarched cumulus sky & silver-lining scattering | ![GPU Terrain (CDLOD)](demo/feature-terrain-cdlod.jpg)<br/>**GPU Terrain (CDLOD)** — Morphing clipmap rings, slope/altitude splat & fog | ![Wind & Water](demo/feature-living-water.jpg)<br/>**Wind & Water** — Analytic Snell refraction, underwater caustics & foliage wind |
| ![Wet Floor & SSR](demo/feature-wet-reflections.jpg)<br/>**Wet Floor & SSR** — Roughness- & normal-aware 1-spp stochastic GGX Hi-Z SSR | ![Neon Lines & CRT](demo/feature-neon-crt.jpg)<br/>**Neon Lines & CRT** — GPU AA wide emissive polylines & cinematic CRT post-FX | ![Audio Reactive](demo/feature-audio-pulse.jpg)<br/>**Audio Reactive** — Pure-Rust FFT spectrum driving custom WGSL & instanced bars |
| ![3D Gaussian Splats](demo/feature-splats.jpg)<br/>**3D Gaussian Splats** — Depth-sorted anisotropic splats via `.ply` / `.splat` | ![Area Lights & Reflections](demo/feature-area-lights.jpg)<br/>**Area Lights & Materials** — LTC rect lights, anisotropy, iridescence & glass | ![GPU Instancing](demo/feature-instancing.jpg)<br/>**GPU Instancing** — 50k–100k instances with BVH chunk culling & picking |

## Built with Relic

| | |
| :---: | :---: |
| [![Slidepark](demo/showcase-slidepark-greenhouse.jpg)](https://protocol-works.github.io/slidepark/)<br/>**[Slidepark](https://github.com/protocol-works/slidepark)** ([play](https://protocol-works.github.io/slidepark/)) — First-person walkthrough of a defunct 1930s hillside water park on Relic + Rune + WebGPU | [![Decadence](demo/showcase-decadence.jpg)](https://brxs.github.io/decadence-rune/)<br/>**[Decadence](https://github.com/brxs/decadence-rune)** ([play](https://brxs.github.io/decadence-rune/)) — Multiplayer cyber-occult card divination game with Relic + Rune + Iroh P2P phone controllers |

See the [Showcase](SHOWCASE.md) to browse projects or add your own.

## Add it

Relic is pre-release (`0.1.0-dev`). Depend on Git:

```toml
[dependencies]
relic = { git = "https://github.com/protocol-works/relic" }
# For Rune apps (no [patch.crates-io] overrides needed; see crates/relic-rune/README.md):
relic-rune = { git = "https://github.com/protocol-works/relic" }
```

`relic` features: `compute` (GPU particles, cloth and froxel fog), `image` (PNG and JPEG textures),
`ktx2` and `webp`. The GPU-free crates (`relic-core`, `relic-physics`, `relic-image`) can be used on
their own. Relic uses Rune's direct `rune-gpu` + `rune-wgsl` backend (re-exported as `relic::wgpu`
for API compatibility) and `glam 0.34` (`relic::glam`).

## Use it with your agent

Give your coding agent this repo. Have it start from
[`minimal_view.rs`](examples/rune-embed/examples/minimal_view.rs) for a Rune app or
[`examples/hello`](examples/hello) for standalone rendering, read the matching guide
([`relic-rune`](crates/relic-rune/README.md) or [`relic`](crates/relic/README.md)), then check its
own work: an interaction test that needs no GPU, and PNG snapshots at two timestamps.

> Build me a <thing> with Relic (github.com/protocol-works/relic). Start from
> examples/rune-embed/examples/minimal_view.rs, test clicks with `App::headless_relic_runtime`, and
> compare `--snap t0.png` with `--snap t3.png --at 3.0`.

[Architecture](ARCHITECTURE.md) · [`relic` guide](crates/relic/README.md) ·
[`relic-rune` guide](crates/relic-rune/README.md) · [Examples](examples/README.md) ·
[Showcase](SHOWCASE.md) · [Changesets](changelog.d/README.md) · [Security](SECURITY.md) ·
[Third-party notices](THIRD_PARTY_NOTICES.md)

## Contributing

Read [CONTRIBUTING.md](CONTRIBUTING.md) and [AGENTS.md](AGENTS.md); `./scripts/check.sh`
(`just check`) must pass before a pull request.

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT) at your option.
