# AGENTS.md

Canonical guidance for coding agents (and humans) working in this repository. `CLAUDE.md`
includes this file; keep durable instructions here.

## What this is

Relic is a portable, Three.js-style embeddable 3D engine on `wgpu` + `glam`: `relic-core` (`Scene`,
`Group`, `Mesh`, `SkinnedMesh`, `Lod`, `Geometry`, `StandardMaterial` / `PhysicalMaterial`,
`EnvironmentMap`, `TransformControls`, `DecalGeometry`, cameras, `Raycaster` / `Bvh`), `relic-render`
(`Renderer`, `EmbeddedViewport`, `IblCache`, `EffectComposer`, `ShadowAtlas`, `InstancedMeshPass`,
`SkinnedMeshPass`, plus opt-in `compute` `GpuParticleSystem` & `GpuSpringCloth`), `relic-physics`
(`PhysicsWorld`, `RigidBody`, `SpringValue`, `SpringVec3`, `SpringCamera`), and the `relic` facade.
Read [`ARCHITECTURE.md`](ARCHITECTURE.md) before changing crate boundaries, coordinate conventions,
or pass ordering.

## Layout

```text
crates/relic-core/      GPU-free core: Scene, Mesh, PhysicalMaterial, IBL/.hdr, gizmos, decals, BVH
crates/relic-physics/   Deterministic PhysicsWorld rigid bodies/joints + damped springs + SpringCamera
crates/relic-render/    Renderer, IBL/PBR/CSM passes, EffectComposer, MSAA targets, opt-in compute
crates/relic/           facade + prelude (no logic)
examples/scenes/        shared GPU/UI-free showcase scenes (1..=6) & telemetry controllers
examples/demo/          interactive 60-120fps winit + wgpu demo across Scenes 1..=6 (plus --snap PNG)
examples/hello/         6-material studio showcase (Scene + Renderer) → PNG
examples/hero/          3D metallic gold RELIC sculpture → PNG
examples/rune-embed/    standalone Rune UI Compositor<S> integration package across Scenes 1..=6
scripts/check.sh        default + --features compute fmt, clippy -D warnings, test & doc (same as CI)
demo/                   README imagery
```

## Commands

```bash
scripts/check.sh                                                 # the definition of "green"
cargo test -p relic-core -p relic-physics                        # fast, no GPU
cargo run -p relic-example-demo --features compute --release     # interactive 3D window (or -- --snap out/demo.png)
cargo run -p relic-example-hello --release -- --out out/hello.png
cargo run -p relic-example-hero --release -- --out out/hero.png
```

The toolchain is pinned in `rust-toolchain.toml` (Rust 1.99.1, edition 2024).

## Invariants (do not break)

1. **No `unsafe`.** Every crate is `#![forbid(unsafe_code)]` and the workspace lint forbids it.
2. **Portable GPU only.** Default passes use `wgpu::Features::empty()`, `Limits::downlevel_defaults()`,
   uniform buffers, and WGSL (no push constants/immediates, storage buffers, compute shaders, or
   backend-specific calls). Opt-in `--features compute` adds baseline WebGPU compute shaders &
   storage buffers — still `wgpu::Features::empty()`, with runtime `supports_compute` graceful fallback.
3. **`relic-core` and `relic-physics` never depend on a GPU or windowing crate.**
4. **General-purpose 3D only.** Keep domain-specific application concepts out of Relic; Relic owns
   generic 3D scene, geometry, material, camera, raycasting, rendering, and spring primitives.
5. **Determinism.** Physics takes `dt` as an argument; no clocks or global RNG. Use
   `relic_core::math::hash` for stable pseudo-randomness.
6. **Linear color on the GPU.** Convert authored sRGB with `color::srgb_to_linear` (or use the
   `*_hex` constructors on `Scene`, `StandardMaterial`, `AmbientLight`, and `Fog`).
7. **GPU tests skip without an adapter** (`GpuContext::headless()` → `Err` → return). Never make
   CI depend on a GPU.
8. **GPU structs** stay `#[repr(C)]`, `Pod`, and 16-byte multiples, with a test asserting layout.

## Definition of done

- `scripts/check.sh` passes with zero warnings.
- New public items have rustdoc (`missing_docs` is on); behavior changes have tests that would
  fail if the behavior regressed.
- Rendering changes: run the relevant example (`--out` or `--snap`), inspect the PNG, and confirm
  it looks right.
- User-visible changes are recorded under `[Unreleased]` in `CHANGELOG.md`.

## Style

- Prefer small, explicit types over heavy abstractions; keep shaders next to the Rust that feeds them.
- Avoid `unwrap`/`expect` in library code (`clippy::unwrap_used` warns); return errors or fall
  back explicitly. Tests may unwrap.
- Keep headless example modes self-contained and deterministic; they double as visual tests.
