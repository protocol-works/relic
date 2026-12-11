# Contributing to Relic

Thanks for your interest in Relic! Bug reports, fixes, docs, and new features
are all welcome. By participating you agree to follow our
[Code of Conduct](CODE_OF_CONDUCT.md).

## Getting started

Relic targets **Rust 1.99.1** (edition 2024), the same toolchain CI uses.

```bash
rustup toolchain install 1.99.1 --component rustfmt,clippy
git clone https://github.com/<you>/relic.git
cd relic
scripts/check.sh
```

Read [ARCHITECTURE.md](ARCHITECTURE.md) for an overview of the crates before
making larger changes.

## Workflow

1. **Discuss first** for anything non-trivial: open an issue (or comment on an
   existing one) so the design can be agreed before you invest time.
2. **Fork** the repository and create a topic branch from `main`
   (e.g. `feat/tube-caps`, `fix/raycast-backface`).
3. Make focused commits. Add or update tests and rustdoc for the behavior you
   change.
4. **Run `scripts/check.sh`.** It must pass before you open a pull request. It
   runs exactly what CI runs:
   - `cargo fmt --all --check`
   - `cargo clippy --workspace --all-targets -- -D warnings`
   - `cargo test --workspace`
   - `RUSTDOCFLAGS=-Dwarnings cargo doc --workspace --no-deps`
5. Add an entry under `[Unreleased]` in [CHANGELOG.md](CHANGELOG.md) for any
   user-visible change.
6. Open a pull request against `main` and fill in the template.

## Code rules

- **No unsafe code.** Every crate declares `#![forbid(unsafe_code)]`. Use
  `bytemuck` derives for GPU buffer layouts instead of manual transmutes.
- **Portable GPU usage.** Relic must run on every `wgpu` backend (Vulkan,
  Metal, DX12, GL/WebGPU). Library defaults request `wgpu::Features::empty()`
  and default limits; do not depend on optional features or raised limits. An
  optional feature may only be requested through an explicit opt-in API, masked
  with what the adapter offers, with a tested path for adapters without it
  (see `AGENTS.md`).
- **No platform-specific APIs.** No Metal-only (or Vulkan/DX12-only) code
  paths, extensions, or shader tricks. Shaders are portable WGSL.
- **No warnings.** Clippy runs with `-D warnings` and rustdoc with
  `-Dwarnings`; fix the cause rather than adding `#[allow]`.
- **Deterministic tests.** Tests must not depend on wall-clock time, a display,
  or a specific GPU. GPU-dependent tests should skip gracefully when no adapter
  is available.
- Keep the dependency footprint small. Discuss new dependencies in an issue
  first.

## Commit messages

We use [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/):

```text
feat(render): add GGX specular roughness rolloff
fix(core): handle zero-length ray direction in raycaster
docs: clarify SceneGraph topological world matrix sweep
```

Common types: `feat`, `fix`, `perf`, `refactor`, `test`, `docs`, `ci`,
`build`, `chore`. Scopes are crate names without the `relic-` prefix
(`core`, `render`, `physics`) or `examples`. Mark breaking changes with `!`
(e.g. `feat(core)!: ...`) and describe them in the commit body.

## Reporting bugs and requesting features

Use the [issue templates](https://github.com/protocol-works/relic/issues/new/choose).
For bugs, include your OS, GPU/driver, `wgpu` backend, Rust version, and a
minimal reproduction. Security issues must **not** be filed publicly; see
[SECURITY.md](SECURITY.md).

## License

Relic is dual-licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT license ([LICENSE-MIT](LICENSE-MIT))

at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted
for inclusion in the work by you, as defined in the Apache-2.0 license, shall be
dual licensed as above, without any additional terms or conditions.
