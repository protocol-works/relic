# Contributing to Relic

Bug reports, fixes, docs and features are all welcome. By participating you agree to follow the
[Code of Conduct](CODE_OF_CONDUCT.md).

## Getting started

Relic targets **Rust 1.99.1** (edition 2024), pinned in `rust-toolchain.toml`.

```bash
git clone https://github.com/<you>/relic.git
cd relic
./scripts/check.sh
```

[ARCHITECTURE.md](ARCHITECTURE.md) maps the crates. [AGENTS.md](AGENTS.md) holds the code rules,
for people as much as for agents: no `unsafe`, GPU-free core crates, `wgpu::Features::empty()` by
default, explicit `dt`, nothing costly in the frame loop.

## Workflow

1. **Discuss first** for anything non-trivial: open or comment on an issue so the design is agreed
   before you invest time. That includes new dependencies.
2. **Branch** from `main` in your fork (`feat/tube-caps`, `fix/raycast-backface`).
3. Make focused commits, with tests and rustdoc for the behavior you change.
4. **Run `./scripts/check.sh`** (`just check`). It covers what CI runs and more: the file-size,
   hygiene and Rune-pin guardrails, then `fmt`, `clippy -D warnings`, tests and docs across the
   default workspace, the `compute`, `image`, `ktx2` and `webp` features, and the Rune crates. GPU
   tests skip when no adapter exists.
5. Add a changeset file under [`changelog.d/`](changelog.d/README.md) (one file per PR) for any
   user-visible change.
6. Open a pull request against `main` and fill in the template.

## Commit messages

[Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/):

```text
feat(render): add GGX specular roughness rolloff
fix(core): handle zero-length ray direction in raycaster
docs: clarify SceneGraph topological world matrix sweep
```

Scopes are crate names without the `relic-` prefix (`core`, `render`, `physics`, `image`, `rune`)
or `examples`. Mark breaking changes with `!` and describe them in the body.

## Bugs and features

Use the [issue templates](https://github.com/protocol-works/relic/issues/new/choose). For bugs,
include your OS, GPU and driver, `wgpu` backend, Rust version and a minimal reproduction. Report
security issues privately; see [SECURITY.md](SECURITY.md).

## License

Relic is dual-licensed under [Apache-2.0](LICENSE-APACHE) or [MIT](LICENSE-MIT), at your option.
Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in
the work by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any
additional terms or conditions.
