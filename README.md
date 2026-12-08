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
  `PlaneGeometry` / `Geometry::custom`, PBR-style `StandardMaterial` presets (`gold`, `chrome`,
  `copper`, `obsidian`, `ceramic`, `amber_core`, `metal_hex`, `dielectric_hex`, `emissive_hex`),
  `AmbientLight` / `DirectionalLight` / `Fog`, `PerspectiveCamera` & `OrthographicCamera`, and
  one-line `Scene::pick_screen` / `Raycaster` picking. **No GPU required.**
- **`relic-render`** — high-level auto-growing hardware-instanced `Renderer` (`renderer.render(...)`),
  zero-copy `EmbeddedViewport` (`encode_frame` + `blit`) for UI compositors and window swapchains,
  low-level Cook-Torrance GGX `InstancedMeshPass` and 3D `RibbonPass`, 4× MSAA `OffscreenTarget`
  with `ensure_size` and RGBA8 readback, `BlitPass`, and headless `GpuContext`.
- **`relic-physics`** — deterministic 1D/3D damped springs (`SpringValue`, `SpringVec3`) and a
  spring-eased orbit/pan/zoom/fly-to `SpringCamera` (`orbit_by`, `pan_pixels`, `zoom_by`, `fly_to`).
  **No GPU required.**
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

## Examples

Launch the interactive 60–120fps 3D demo window (`just demo`, or via Cargo):

```bash
cargo run -p relic-example-demo --release
```

Drag to orbit, right/Shift-drag to pan, scroll to zoom, **hover or click any gold `RELIC` ingot**
to blast a 24-cube 3D chunk outward with spin, gravity, and elastic neighbor shockwaves (`[X]`
shatters all 492 ingots, `[R]` magnetically spiral-rebuilds them left-to-right), or press `[2]`
for the **6-Material PBR Showcase** and click any sphere (**Liquid Gold**, **Brushed Titanium**,
**Burnished Copper**, **Matte Obsidian**, **Satin Ceramic**, **Emissive Amber Core**) to fly
`SpringCamera` into a close-up inspection view.

| Example | What it shows | Run |
|---------|---------------|-----|
| [`demo`](examples/demo) | Interactive `winit` + `wgpu` 3D app: 492-ingot beveled liquid-gold **`RELIC`** sculpture with click-to-shatter / `[X]` shatter all / `[R]` spiral rebuild & 6-material PBR showcase, `SpringCamera` orbit/pan/zoom/fly-to, plus `--snap PATH` | `just demo` / `cargo run -p relic-example-demo --release` |
| [`hello`](examples/hello) | High-level `Scene` + `Renderer` 6-material studio showcase (`StandardMaterial` presets + ribbons) → PNG | `just hello` / `cargo run -p relic-example-hello --release` |
| [`hero`](examples/hero) | Headless 4× MSAA render of the 492-ingot 3D beveled liquid-gold **`RELIC`** poster sculpture (`--pulse` blasts a 3D cluster + spring shockwave) → PNG | `just hero` / `cargo run -p relic-example-hero --release` |
| [`rune-embed`](examples/rune-embed) | Zero-copy 3D Relic `EmbeddedViewport` inside a full-bleed 2D [Rune](https://github.com/anomalyco/rune) UI with floating obsidian-glass HUD and live 60–120fps PBR Material Studio sliders | `just rune-embed` |

See [`examples/README.md`](examples/README.md) for all controls and CLI flags.

## Using with Rune

Relic embeds directly into a [Rune](https://github.com/anomalyco/rune) UI with **zero CPU copies**
via `EmbeddedViewport`: record your 3D `Scene` onto Rune's own `f.encoder` before UI preparation,
then composite the 4× MSAA resolved texture into any `rune::effect(RELIC_SLOT)` element inside
`f.ui.draw_with(...)`:

```rust
use relic::prelude::*;
use rune::compose::{Compositor, DeviceKey, Frame};

const RELIC_SLOT: u32 = 1;
const VIEWPORT_KEY: &str = "relic-3d-viewport";

#[derive(Default)]
struct RelicCompositor {
    device_key: Option<DeviceKey>,
    viewport: Option<EmbeddedViewport>,
    active: bool,
}

impl Compositor<AppState> for RelicCompositor {
    fn features(&self) -> wgpu::Features {
        wgpu::Features::empty()
    }

    fn render(&mut self, f: &mut Frame<'_, AppState>) {
        if self.device_key != Some(f.device_key()) {
            self.device_key = Some(f.device_key());
            self.viewport = Some(EmbeddedViewport::new(f.device));
        }

        f.rt.state.step(f.dt as f32);
        self.active = f.rt.state.is_moving();

        let Some(viewport) = self.viewport.as_mut() else {
            return f.draw_ui();
        };

        // 1. Encode the 4x MSAA 3D pass directly onto Rune's frame CommandEncoder.
        let scale = f.rt.env.scale.max(1.0);
        if let Some((rect, _)) = f.rt.presented(VIEWPORT_KEY) {
            let px_w = ((rect[2] * scale).round() as u32).max(1);
            let px_h = ((rect[3] * scale).round() as u32).max(1);
            let camera = f.rt.state.rig.camera(px_w as f32 / px_h as f32);
            viewport.encode_frame(
                f.device,
                f.queue,
                f.encoder,
                &f.rt.state.scene,
                &camera,
                px_w,
                px_h,
                f.format,
            );
        }

        // 2. Blit in painter order at `RELIC_SLOT` so 2D Rune glass HUDs draw cleanly on top.
        let (device, queue, clear) = (f.device, f.queue, f.rt.clear_color());
        f.ui.set_fade_stops(f.rt.fade_stops());
        f.ui.prepare(device, queue, &mut f.rt.text.atlas, &f.rt.instances, f.size);
        f.ui.draw_with(f.encoder, f.target, clear, &mut |pass, site| {
            if site.mark == RELIC_SLOT {
                let [x, y, w, h] = site.instance.rect;
                viewport.blit(
                    queue,
                    pass,
                    [x - site.origin[0], y - site.origin[1], w, h],
                    [site.size[0] as f32, site.size[1] as f32],
                    site.format,
                    site.srgb_blend,
                );
            }
        });
    }

    fn release_gpu(&mut self) {
        self.device_key = None;
        self.viewport = None;
    }

    fn animating(&self) -> bool {
        self.active
    }
}
```

Three Rune × Relic tips worth knowing up front (all shown in
[`examples/rune-embed`](examples/rune-embed)):

1. **Block pointer pass-through on floating 2D HUDs (`occlude_3d`)** — when layering floating 2D
   glass cards or toolbars over a full-bleed `rune::effect(RELIC_SLOT)`, attach no-op move, drag,
   and wheel handlers to each floating card container so hovers, drags, and scroll wheels on 2D
   controls don't fall through to the 3D viewport underneath.
2. **Diff cumulative `Drag.dx / dy` (`last_drag`)** — Rune's `on_drag` reports total pointer offset
   since `Phase::Down`, not per-frame deltas. Store `last_drag: [f32; 2]` (reset to `[0.0, 0.0]` on
   `Phase::Down`) and pass the per-frame difference to `SpringCamera::orbit_by` or
   `SpringCamera::pan_pixels` for 1:1 linear camera response.
3. **Linear sRGB colors** — `rune::Color` expects linear floats (`rune::theme::srgb_decode`),
   matching Relic's linear color pipeline (`srgb_to_linear` and `*_hex` constructors).

Run the standalone Rune integration example with `just rune-embed`.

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
