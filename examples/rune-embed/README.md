# rune-embed

The Relic × Rune studio: every showcase scene composited under a Rune UI through
[`relic-rune`](../../crates/relic-rune/README.md), with a scene menu, floating HUD panels and a
generated control panel for feature scenes. To write your own app, start from
[`examples/minimal_view.rs`](examples/minimal_view.rs) and the `relic-rune` guide instead.

This crate declares its own `[workspace]`, which keeps Rune's `[patch.crates-io]` block out of
Relic's root workspace. `./scripts/check.sh` still lints and tests it, offline.

## Run

```bash
just rune-embed                                              # interactive window
cargo run --manifest-path examples/rune-embed/Cargo.toml -- --list-scenes                                        # Rune's scene list (engine scenes)
cargo run --manifest-path examples/rune-embed/Cargo.toml -- --scene studio --ui-snap target/studio.png           # whole window: HUD and 3D
cargo run --manifest-path examples/rune-embed/Cargo.toml -- --scene studio --snap target/studio-3d.png           # 3D viewport only
cargo run --manifest-path examples/rune-embed/Cargo.toml -- --scene studio --tree target/studio-tree.json        # element and accessibility tree
cargo run --manifest-path examples/rune-embed/Cargo.toml -- --scene physics --fire-cannon --ui-snap target/physics-t3.png --at 3.0
```

Scenes, shortcuts and keyboard controls are listed in the [examples index](../README.md#scenes).
`--perf` opens the live `F3` flamegraph & telemetry profiler HUD (`--perf-detailed` or `Shift+F3`
toggles detailed GPU sub-pass timings), and `--font FONT.ttf` picks the lettering font for the Text
and glTF Export scenes (default: the first common system font found).

## Phones and render quality

A phone-sized window gets a compact HUD: **Scenes**, **Controls** and **Quality** chips open one
panel at a time, drag orbits, pinch zooms, and the dock's Orbit / Pan button switches what a drag
does.

The quality pane (`Q`) sets render scale, MSAA, the post-processing effects and the Physics scene's
particle count while the scene runs. Its `Low`, `Balanced` and `High` presets fill those in, and
also size scenes whose cost does not shrink with resolution, such as Instancing. `Auto` picks a
preset from the device and steps down while frames stay slow. An effect draws when both the scene
and the pane have it on. The **Temporal anti-aliasing** group turns on TAA in place of FXAA, and
**Upscaling** under it has TAA rebuild the full resolution from the render scale instead of
stretching it. Both stay as set when a preset or `Auto` changes the scale.

```bash
just rune-embed --quality low                                 # auto (default) | low | balanced | high
cargo run --manifest-path examples/rune-embed/Cargo.toml -- --scene studio --size 390x844 --panel settings --ui-snap target/phone.png
```

`--panel scenes|controls|settings` opens a panel at startup. Runs that write an image or drive
Rune's tooling keep the full look unless `--quality` says otherwise, so their output does not
depend on the machine. In the browser, `?quality=low` in the address does what `--quality` does.

## Operating feature scenes from the command line

`--set CONTROL=VALUE` (repeatable, with `--scene <feature>`) operates a control at startup, in
order: a number for a slider, `on` / `off` for a toggle, an option's label or index for a choice,
the text for a text field, and a path for a file button.

```bash
cargo run --manifest-path examples/rune-embed/Cargo.toml -- --scene text --set "text=Hello" --set depth=0.5 --ui-snap target/text.png
cargo run --manifest-path examples/rune-embed/Cargo.toml -- --scene gltf-export --set export=scene.glb          # write the export without a dialog
```

A setting that names no control, or carries a value the control does not take, ends the run with a
non-zero status. The glTF Export scene's file buttons use the system file dialogs on desktop; the
browser build reports that no dialog is available. See
[Adding a feature scene](../README.md#adding-a-feature-scene) for how the panel is generated.

## Browser build (WebGPU) & GitHub Pages

The same studio runs in the browser through Rune's experimental web target: one `wasm32` module
drawing with WebGPU, served as plain static files.

```bash
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version 0.2.130 --locked   # the wasm-bindgen version in Cargo.lock
just run-web                                                # build, serve on http://localhost:8000 and open it
just run-web --dev                                          # faster, larger debug build (`PORT=9000` picks the port)
just build-web                                              # build only (`./scripts/web-build.sh`, needs Python 3.11+)
```

`scripts/web-build.sh [OUT_DIR] [--dev | --opt | --names]` runs the `scripts/web-build.sh` of the
pinned Rune revision and adds [`web/index.html`](web/index.html), which asks for a WebGPU adapter
before fetching the wasm and explains a missing one. A browser has no system fonts to read, so the
page also fetches Rune's `Inter-SemiBold.ttf` from beside it and hands the bytes to the app as the
lettering font. `.github/workflows/pages.yml` builds the site on every push and pull request and
deploys `main` to GitHub Pages (enable **Settings → Pages → Source: GitHub Actions** once). The
page needs WebGPU: a current Chrome, Edge or Safari.
