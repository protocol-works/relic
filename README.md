<p align="center">
  <img src="demo/relic-poster.png" alt="Relic — a gold voxel RELIC sculpture rendered with relic-render" width="100%">
</p>

<h1 align="center">Relic</h1>

<p align="center">
  <b>A small, portable 3D voxel engine for Rust — scene graph, raycasting, instanced rendering, and spring physics on <code>wgpu</code> + <code>glam</code>.</b>
</p>

<p align="center">
  <a href="https://github.com/protocol-works/relic/actions/workflows/ci.yml"><img src="https://github.com/protocol-works/relic/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/rust-1.99.1-orange" alt="Rust 1.99.1">
  <img src="https://img.shields.io/badge/unsafe-forbidden-success" alt="unsafe forbidden">
  <img src="https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue" alt="License">
</p>

---

Relic is the 3D layer behind Protocol Works' Rabbithole desktop app, extracted into a
standalone, framework-agnostic library. It gives you the pieces most 3D UIs, editors, and toys
actually need — and nothing you have to fight:

- **`relic-core`** — an arena scene graph, perspective/orthographic cameras, picking rays,
  ray-vs-box/sphere/voxel raycasting with tagged, prioritized colliders, and a canonical
  `16³` voxel grid with a compact hex codec, slicing, mirroring, and `Add`/`Paint`/`Erase`
  editing. **No GPU required.**
- **`relic-render`** — portable `wgpu` passes: instanced lit voxels with fog, an analytic studio
  floor with light pools and a membrane contour, glowing ribbons, Fresnel glass orbs, MSAA
  offscreen targets with pixel readback, and a blit pass for compositing into any UI.
- **`relic-physics`** — stable damped springs, a spring-eased orbit camera, and a deterministic
  voxel scatter/regrowth simulation (knock cubes loose, regrow or rebuild them).
- **`relic`** — one facade crate with a `prelude`.

Every pass needs only `wgpu::Features::empty()` and plain uniform buffers, so the same code runs
on **Metal, Vulkan, DX12, and WebGPU**. All crates are `#![forbid(unsafe_code)]`.

## Quick look

```rust
use relic::prelude::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let gpu = GpuContext::headless()?;
    let target = OffscreenTarget::new(&gpu.device, 960, 540, TargetFormats::default());
    let mut voxels = InstancedVoxelPass::new(&gpu.device, target.formats(), 4096);

    // A tiny voxel figure: two stacked cells on the 16³ grid.
    let mut grid = VoxelGrid::new();
    grid.set([7, 7, 0], Some(0));
    grid.set([7, 7, 1], Some(1));

    let palette = [srgb_to_linear(hex_rgb(0xb78a48)), srgb_to_linear(hex_rgb(0xd9d4c7))];
    let mut instances = Vec::new();
    append_grid_instances(&mut instances, &grid, Mat4::IDENTITY, GridOrigin::CENTERED, 1.0, &palette, 0.04);

    let camera = SpringCamera::new(Vec3::new(0.0, 1.0, 0.0), 0.6, 0.4, 8.0).camera(target.aspect());
    voxels.upload(&gpu.queue, &camera, &VoxelLighting::default(), &instances);

    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    {
        let mut pass = target.begin(&mut encoder, wgpu::Color::BLACK);
        voxels.draw(&mut pass);
    }
    gpu.queue.submit([encoder.finish()]);
    let rgba = target.read_rgba(&gpu.device, &gpu.queue)?; // 960 × 540 × 4 sRGB bytes
    println!("rendered {} bytes", rgba.len());
    Ok(())
}
```

Picking is just as short — cast a ray from the cursor and edit the grid:

```rust
let ray = camera.screen_ray(cursor_x, cursor_y, width, height);
if let Some(edit) = grid.apply_ray_edit(&ray, Mat4::IDENTITY, GridOrigin::CENTERED, 1.0,
                                        VoxelTool::Add, tone, /* mirror */ true, SliceAxis::Front) {
    undo_stack.push(edit); // prev/next tones for both mirrored cells
}
```

## Examples

| Example | What it shows | Run |
|---------|---------------|-----|
| [`hello`](examples/hello) | A `16³` voxel idol, spring orbit camera, MSAA → PNG | `cargo run -p relic-example-hello --release` |
| [`hero`](examples/hero) | The gold beveled-tile **RELIC** sculpture: scene graph, floor membrane, glass orbs, ribbons, raycast picking, and `--scatter` physics | `cargo run -p relic-example-hero --release` |

Both render headlessly and write PNGs to `out/`. See [`examples/README.md`](examples/README.md).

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
- **[`ARCHITECTURE.md`](ARCHITECTURE.md)** explains the crate boundaries and coordinate
  conventions — read it before adding a pass or changing the voxel grid.
- **`scripts/check.sh`** runs exactly what CI runs: `fmt`, `clippy -D warnings`, `test`, `doc`.
- GPU tests **skip cleanly** when no adapter exists, so agents in sandboxes get green runs and
  real machines get real coverage.
- Examples are deterministic headless renderers: an agent can render, open the PNG, and verify
  visually.

A good first prompt: *"Read AGENTS.md and ARCHITECTURE.md, then add a `--angle` flag to the
hero example and verify the PNG."*

## Project

- [Architecture](ARCHITECTURE.md) · [Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) ·
  [Security](SECURITY.md) · [Code of Conduct](CODE_OF_CONDUCT.md) ·
  [Third-party notices](THIRD_PARTY_NOTICES.md)

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT) at your option. Unless you explicitly state otherwise, any
contribution intentionally submitted for inclusion in Relic by you, as defined in the Apache-2.0
license, shall be dual licensed as above, without any additional terms or conditions.
