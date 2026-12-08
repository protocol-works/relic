# AGENTS.md

Canonical guidance for coding agents (and humans) working in this repository. `CLAUDE.md`
includes this file; keep durable instructions here.

## What this is

Relic is a portable 3D voxel engine: `relic-core` (scene graph, cameras, raycasting, `16³`
voxel grid), `relic-render` (wgpu passes), `relic-physics` (springs, scatter/regrowth), and the
`relic` facade. Read [`ARCHITECTURE.md`](ARCHITECTURE.md) before changing crate boundaries,
coordinate conventions, the hex codec, or pass ordering.

## Layout

```text
crates/relic-core/      GPU-free core (glam only)
crates/relic-physics/   springs + VoxelScatterSim (glam + core)
crates/relic-render/    wgpu passes, targets, blit, headless context
crates/relic/           facade + prelude (no logic)
examples/hello/         minimal headless render → PNG
examples/hero/          full-feature RELIC sculpture → PNG
scripts/check.sh        fmt + clippy -D warnings + test + doc (same as CI)
demo/                   README imagery
```

## Commands

```bash
scripts/check.sh                                   # the definition of "green"
cargo test -p relic-core                           # fast, no GPU
cargo run -p relic-example-hero --release -- --out out/hero.png
cargo run -p relic-example-hero --release -- --scatter --out out/hero-scatter.png
cargo run -p relic-example-hello --release -- --frames 24 --out out/spin.png
```

The toolchain is pinned in `rust-toolchain.toml` (Rust 1.99.1, edition 2024).

## Invariants (do not break)

1. **No `unsafe`.** Every crate is `#![forbid(unsafe_code)]` and the workspace lint forbids it.
2. **Portable GPU only.** Passes use `wgpu::Features::empty()`, uniform buffers, and WGSL. No
   push constants/immediates, storage buffers, or backend-specific calls.
3. **`relic-core` and `relic-physics` never depend on a GPU crate.**
4. **Determinism.** Physics takes time as an argument; no clocks or global RNG. Use
   `relic_core::math::hash` for stable pseudo-randomness.
5. **Linear color on the GPU.** Convert authored sRGB with `color::srgb_to_linear`.
6. **Voxel grid conventions** (`x` right, `y` front→back, `z` up; canonical ascending hex) are
   a public contract. Changing them is a breaking change and needs a CHANGELOG entry.
7. **GPU tests skip without an adapter** (`GpuContext::headless()` → `Err` → return). Never make
   CI depend on a GPU.
8. **Uniform structs** stay `#[repr(C)]`, `Pod`, and 16-byte multiples, with a test asserting it.

## Definition of done

- `scripts/check.sh` passes with zero warnings.
- New public items have rustdoc (`missing_docs` is on); behavior changes have tests that would
  fail if the behavior regressed.
- Rendering changes: run the relevant example, open the PNG, and confirm it looks right.
- User-visible changes are recorded under `[Unreleased]` in `CHANGELOG.md`.

## Style

- Prefer small, explicit types over frameworks; keep shaders next to the Rust that feeds them.
- Avoid `unwrap`/`expect` in library code (`clippy::unwrap_used` warns); return errors or fall
  back explicitly. Tests may unwrap.
- Keep examples self-contained and deterministic; they are documentation.
