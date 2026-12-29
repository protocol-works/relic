# AGENTS.md

Canonical guidance for coding agents (and humans) contributing to `relic`. `CLAUDE.md` includes this
file via `@AGENTS.md`; keep durable repository rules here.

## Crate layering

```text
crates/relic-core/      GPU- & UI-free core (`glam` only): keyed Scene, NodeMut, SceneHost/Cx3d, PBR/IBL, loaders, gizmos, BVH, curves/shapes/sweeps, TrueType fonts & 3D text
crates/relic-physics/   GPU- & UI-free physics (`glam` + relic-core): deterministic PhysicsWorld, joints, queries, damped springs, SpringCamera, Map/Arcball/Fly camera rigs
crates/relic-image/     GPU- & UI-free image decoding (`relic-core` + `png`, `zune-jpeg`): PNG/JPEG and opt-in `ktx2` / `webp` into `Texture2D`
crates/relic-render/    rune-gpu (`wgpu`) + `rune-wgsl` renderer (`Features::empty()` default + opt-in `compute`): Renderer, ViewportPool, EffectComposer, IBL/CSM passes
crates/relic/           standalone facade + `relic::prelude::*` (no logic; opt-in `compute`, `image`, `ktx2`, `webp`)
crates/relic-rune/      sole Rune UI bridge: `relic_rune::prelude::*`, RelicAppExt, RelicCompositor, RelicElExt, Scene3d, Canvas3d, ViewportSlot
examples/scenes/        shared GPU- & UI-free showcase scenes (Sculpture, Materials, Raycast, PostFX, Studio, Physics) + `feature` scene registry
examples/demo|geometry|hello|hero/  standalone winit / headless wgpu binaries
examples/rune-embed/    isolated workspace hosting `rune-embed` (6 engine scenes + registry feature scenes) and `examples/minimal_view.rs`
scripts/                check.sh, file-size.sh (+ file-size-exceptions.txt), check-hygiene.sh, check-rune-pins.sh, web-build.sh
```

- **`relic-core`, `relic-physics`, and `relic-image` never depend on `wgpu`, `winit`, `rune`, or any GPU/UI crate.**
- **`relic-render` owns `rune-gpu` (re-exported as `wgpu`) + `rune-wgsl`:** default builds require
  only `wgpu::Features::empty()`, `Limits::downlevel_defaults()`, uniform buffers, and portable
  WGSL. Opt-in `--features compute` adds baseline WebGPU compute shaders & storage buffers
  (`GpuParticleSystem`, `GpuSpringCloth`) — still `wgpu::Features::empty()`, with runtime
  `supports_compute` graceful fallback.
- **Optional `wgpu` features are opt-in only.** Library defaults (`GpuContext::headless()`,
  `GpuContextOptions::default()`, `RelicConfig::new()`) always request `Features::empty()`. An
  application may opt in through an explicit API (for example
  `GpuContextOptions::with_texture_compression`); the request is masked with `adapter.features()`
  so device creation cannot fail on it, and the path without the feature stays tested.
- **`relic-rune` is the sole Rune UI bridge** (sharing the exact pinned `rune-gpu` revision with
  `relic-render` and `examples/rune-embed` with zero `[patch.crates-io]` overrides). Read
  [`ARCHITECTURE.md`](ARCHITECTURE.md) before changing pass ordering or coordinate conventions.

## Commands

```bash
./scripts/check.sh                                                               # full CI + guardrails + offline Rune checks (`just check`)
cargo test -p relic-core -p relic-physics                                        # fast CPU-only tests
cargo run -p relic-render --example bench_engine --features compute --release    # repeatable GPU + CPU benchmark suite
cargo run --manifest-path examples/rune-embed/Cargo.toml --example minimal_view -- --snap target/t0.png
cargo run --manifest-path examples/rune-embed/Cargo.toml --example minimal_view -- --snap target/t3.png --at 3.0
cargo run --manifest-path examples/rune-embed/Cargo.toml -- --list-scenes
just run-web                                                                    # build rune-embed for the browser (WebGPU), serve and open it (`scripts/web-build.sh`; deployed by `.github/workflows/pages.yml`)
```

Toolchain: Rust `1.99.1`, edition `2024` (`rust-toolchain.toml`).

## Architecture & code rules

1. **No `unsafe`, no panic shortcuts, no silent suppression.** Every crate enforces
   `#![forbid(unsafe_code)]`; library crates warn on `clippy::unwrap_used`, `clippy::expect_used`,
   and `clippy::panic` (return errors or fall back explicitly). Suppress a lint only with
   `#[expect(..., reason = "...")]` (`clippy::allow_attributes` and
   `clippy::allow_attributes_without_reason` are enforced), never `#[allow(...)]`.
2. **Core-fundamentals purity.** Fix and optimize general 3D, physics, and rendering primitives in
   `crates/**`. Never leak demo-scene heuristics, showcase magic numbers, or scene-specific
   workarounds into library crates.
3. **Explicit state machines & builder compatibility.** Model multi-phase interactions (3D gizmo
   drags, orbit/pan/dolly gestures, click-vs-drag promotion) as one `enum` state machine whose
   variants hold only phase-valid data, stepped by a pure transition function — never clusters of
   booleans, `Option`s, or magic floats. Evolve public config/descriptor structs via `with_*`
   builders and `Default` rather than breaking callers.
4. **Determinism, coordinates & linear color.** Physics and springs take `dt` explicitly (no clocks
   or global RNG; use `relic_core::math::hash`). World space is right-handed (`+X` right, `+Y` up,
   `+Z` toward viewer), clip depth `0..=1`, angles in radians. GPU shading is linear RGB (`*_hex`
   helpers and `rune_srgb_color` decode sRGB). GPU uniform/vertex structs stay `#[repr(C)]`, `Pod`,
   and 16-byte aligned with layout assertions.
5. **GPU-less safety.** GPU tests skip cleanly when `GpuContext::headless()` finds no adapter; zero-GPU
   Rune integration tests use `App::headless_relic_runtime` (`App::headless_runtime` +
   `RelicCompositor::step_headless`).

## Idle power, frame-loop discipline & benchmarks

- **Zero frame-loop churn:** never perform file I/O, shader/pipeline compilation, or unbounded allocations/caches
  during `render`, `step`, or pointer input. Evict unused GPU batches/slots on bounded frame horizons
  and memoize procedural/loaded assets via `cx.mesh_with` and `cx.texture_with`.
- **Rest at `0%` GPU when idle:** `relic-rune`'s `Compositor::animating()` must return `false` once
  damped camera springs, orbit inertia, `cx.time()` readers, and active simulations settle.
- **Evidence-backed performance:** performance changes require paired `--release` before/after
  numbers from `bench_engine` (`median` / `p90` `ms/frame`, `us/step`, `ns/ray`) and `RenderStats`.

## Mechanical guardrails & public-repo hygiene

`./scripts/check.sh` enforces three repo-wide mechanical checks in addition to Cargo checks:

- **File sizes (`scripts/file-size.sh`):** keep Rust files under `800` non-test lines (`1500` hard
  cap; `1000` test-module warning). Legacy >1500-line ceilings in `scripts/file-size-exceptions.txt`
  only ratchet down — split a submodule before adding to a capped file.
- **Rune pin parity (`scripts/check-rune-pins.sh`):** every Rune git dependency in
  `crates/relic-render/Cargo.toml`, `crates/relic-rune/Cargo.toml`, and
  `examples/rune-embed/Cargo.toml` must share one identical `(git URL, rev)` matching both
  `Cargo.lock` and `examples/rune-embed/Cargo.lock` with zero unused-patch warnings.
- **Clippy honesty guardrails (`Cargo.toml` + `clippy.toml`):** denies `let_underscore_must_use`,
  `unused_result_ok`, `cfg_not_test`, `ignore_without_reason`, `mem_forget`, `get_unwrap`, and
  fixed-duration sleeps / thread parks / `process::abort` via `disallowed_methods`; warns on
  `assertions_on_result_states`, `allow_attributes[_without_reason]`, `lossy_float_literal`,
  `fn_params_excessive_bools`, and `large_stack_arrays` across both workspaces.
- **Public-repo hygiene (`scripts/check-hygiene.sh`):** this repository is public. Keep secrets,
  local home or OS temp paths, tailnet hostnames (use `host.example.ts.net` in tests), private
  session IDs, and internal handoff notes out of tracked files and diffs.

## Definition of done

- `./scripts/check.sh` (`just check`) passes with zero warnings across default, `--features compute`,
  `image` / `ktx2` / `webp`, and offline `relic-rune` + `rune-embed`.
- Public items carry rustdoc (`missing_docs` is enabled) and behavior changes include intent-focused
  regression tests.
- Visual, physics, or animation changes are verified headlessly (`--out` / `--snap`, using
  multi-timestamp `--snap t0.png` and `--snap t3.png --at 3.0` whenever motion or physics is active).
- User-visible changes are recorded concisely in a dedicated changeset file under `changelog.d/`
  (one file per PR; see `changelog.d/README.md`).

## Documentation

Each fact has one home; link to it instead of repeating it.

- `README.md`: the pitch, one snippet per entry point, and pointers.
- `ARCHITECTURE.md`: layering, conventions, the frame, testing strategy.
- `crates/*/README.md`: that crate's guide. `crates/relic` and `crates/relic-rune` are the user guides.
- `examples/README.md`: every example, scene, headless command, and control.

Describe what a thing does rather than listing every type it touches, and leave out counts and
sizes that change with the code.
