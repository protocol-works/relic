<p align="center">
  <img src="demo/relic-poster.png" alt="Relic — a 3D gold beveled-tile RELIC sculpture rendered with relic-render" width="100%">
</p>

<h1 align="center">Relic</h1>

<p align="center">
  <b>A small, portable, Three.js-style embeddable 3D engine for Rust — scene graph, PBR materials, raycasting, automatic instanced rendering, and damped springs on <code>wgpu</code> + <code>glam</code>.</b>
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

- **`relic-core`** — Three.js-style `Scene`, `Group`, `Mesh`, `BoxGeometry` / `SphereGeometry` /
  `PlaneGeometry`, PBR-style `StandardMaterial` presets (`gold`, `chrome`, `copper`, `obsidian`,
  `ceramic`, `amber_core`), `AmbientLight` / `DirectionalLight` / `Fog`, `PerspectiveCamera` &
  `OrthographicCamera`, and `Raycaster` picking. **No GPU required.**
- **`relic-render`** — high-level hardware-instanced `Renderer` (`renderer.render(...)`), low-level
  Cook-Torrance GGX `InstancedMeshPass` and 3D `RibbonPass`, 4× MSAA `OffscreenTarget` with RGBA8
  readback, `BlitPass` for compositing into any swapchain or UI framework, and headless `GpuContext`.
- **`relic-physics`** — deterministic 1D/3D damped springs (`SpringValue`, `SpringVec3`) and a
  spring-eased orbit/pan/zoom `SpringCamera`. **No GPU required.**
- **`relic`** — one facade crate with `relic::prelude::*`.

Every pass needs only `wgpu::Features::empty()` and plain uniform buffers, so the same code runs
on **Metal, Vulkan, DX12, and WebGPU**. All crates are `#![forbid(unsafe_code)]`.

## Quick look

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
        .look_at(Vec3::new(0.0, 2.2, 5.5), Vec3::new(0.0, 0.9, 0.0));
    renderer.render(&gpu.device, &gpu.queue, &scene, &camera, &target);

    // 3D picking works directly on the CPU scene — no GPU round-trip needed.
    let ray = camera.screen_ray(640.0, 340.0, 1280.0, 720.0);
    assert_eq!(scene.pick(&ray).map(|hit| hit.tag), Some(orb));

    let rgba = target.read_rgba(&gpu.device, &gpu.queue)?; // 1280 × 720 × 4 sRGB bytes
    println!("rendered {} bytes", rgba.len());
    Ok(())
}
```

## Examples

Launch the interactive 60–120fps 3D demo window (`just demo`, or via Cargo):

```bash
cargo run -p relic-example-demo --release
```

Drag to orbit, right/Shift-drag to pan, scroll to zoom, **click any gold `RELIC` tile** to send an
elastic spring wave across the sculpture (`[1]`), or switch to the **6-Material Studio Showcase**
(`[2]`) and click any sphere (**Liquid Gold**, **Brushed Chrome**, **Burnished Copper**, **Matte
Obsidian**, **Satin Ceramic**, **Emissive Amber Core**) to fly `SpringCamera` into a close-up view.

| Example | What it shows | Run |
|---------|---------------|-----|
| [`demo`](examples/demo) | Interactive `winit` + `wgpu` 3D app: golden `RELIC` sculpture & 6-material showcase, `SpringCamera` orbit/pan/zoom/fly-to, `Raycaster` picking, plus `--snap PATH` | `just demo` / `cargo run -p relic-example-demo --release` |
| [`hello`](examples/hello) | High-level `Scene` + `Renderer` 6-material studio showcase (`StandardMaterial` presets + ribbons) → PNG | `just hello` / `cargo run -p relic-example-hello --release` |
| [`hero`](examples/hero) | The 3D metallic gold beveled-tile **RELIC** sculpture with orbital spheres, ribbons, and `--pulse` springs → PNG | `just hero` / `cargo run -p relic-example-hero --release` |
| [`rune-embed`](examples/rune-embed) | Zero-copy 3D Relic viewport embedded inside a 2D [Rune](https://github.com/anomalyco/rune) UI via `Compositor<S>` + `BlitPass` | `just rune-embed` |

See [`examples/README.md`](examples/README.md) for all controls and CLI flags.

## Using with Rune

Relic embeds directly into a [Rune](https://github.com/anomalyco/rune) UI with **zero CPU copies**:
render your `Scene` into a 4× MSAA `OffscreenTarget` using Rune's own `wgpu::Device` / `Queue`,
then composite it at any `rune::effect(SLOT)` element rectangle with `BlitPass`:

```rust
use relic::prelude::*;
use rune::compose::{Compositor, Frame};

const VIEWPORT_SLOT: u32 = 1;

impl Compositor<AppState> for RelicViewport {
    fn compose(&mut self, f: &mut Frame<'_, AppState>) {
        // 1. Render the 3D Relic scene into our 4x MSAA offscreen target on Rune's GPU queue.
        let camera = f.state.rig.camera(self.target.aspect());
        let scene_cmd = self.renderer.encode(f.device, f.queue, &f.state.scene, &camera, &self.target);
        f.queue.submit([scene_cmd]);

        // 2. Blit the resolved 3D texture straight into the `rune::effect(VIEWPORT_SLOT)` rect,
        //    allowing 2D Rune badges, toolbars, and labels to layer cleanly on top.
        self.blit.prepare(f.device, f.format);
        let viewport = [f.width as f32, f.height as f32];
        let encode_srgb = !f.format.is_srgb();
        f.ui.draw_with(f.encoder, f.view, f.clear, &mut |pass, site| {
            if site.slot == VIEWPORT_SLOT {
                let r = site.instance.rect;
                self.blit.draw(f.queue, pass, &self.source, r, viewport, f.format, encode_srgb);
            }
        });
    }
}
```

Run the standalone Rune integration example with `just rune-embed` (see
[`examples/rune-embed`](examples/rune-embed)).

## Add it

Relic is pre-release (`0.1.0-dev`). Until the first crates.io publish, depend on Git:

```toml
[dependencies]
relic = { git = "https://github.com/protocol-works/relic" }
# or pick only what you need:
relic-core = { git = "https://github.com/protocol-works/relic" }     # no GPU
relic-physics = { git = "https://github.com/protocol-works/relic" }  # no GPU
```

Relic pins `wgpu ~30.0` and `glam 0.29`; both are re-exported (`relic::wgpu`, `relic::glam`)
so your code always matches.

## Use it with your agent

Relic is designed to be driven by coding agents as well as people:

- **[`AGENTS.md`](AGENTS.md)** is the canonical guide: layout, invariants, commands, and the
  definition of done. `CLAUDE.md` simply includes it.
- **[`ARCHITECTURE.md`](ARCHITECTURE.md)** explains the crate boundaries, shading model, and
  coordinate conventions — read it before adding a pass or geometry type.
- **`scripts/check.sh`** runs exactly what CI runs: `fmt`, `clippy -D warnings`, `test`, `doc`.
- GPU tests **skip cleanly** when no adapter exists, so agents in sandboxes get green runs and
  real machines get real coverage.
- Every example supports deterministic headless PNG rendering (`--out` / `--snap`), so an agent can
  render, inspect the PNG, and verify visually.

A good first prompt: *"Read AGENTS.md and ARCHITECTURE.md, then add an anodized emerald preset to
`StandardMaterial` and showcase it in `examples/hello`."*

## Project

- [Architecture](ARCHITECTURE.md) · [Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) ·
  [Security](SECURITY.md) · [Code of Conduct](CODE_OF_CONDUCT.md) ·
  [Third-party notices](THIRD_PARTY_NOTICES.md)

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT) at your option. Unless you explicitly state otherwise, any
contribution intentionally submitted for inclusion in Relic by you, as defined in the Apache-2.0
license, shall be dual licensed as above, without any additional terms or conditions.
