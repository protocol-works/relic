# `rune-embed` & `relic-rune` — Zero-Copy Relic × Rune Integration

Integrates `4×` MSAA + HDR **Relic** 3D scenes directly into
**[Rune](https://github.com/anomalyco/rune)** desktop UIs via
[`crates/relic-rune`](../../crates/relic-rune/README.md) with **zero CPU pixel readback**, automatic
HiDPI `ViewportPool` slot management, damped `SpringCamera` orbit controls, zero-allocation retained
keyed `Scene` slots (`.init` + `.sync` + key-delegated events), and floating obsidian-glass 2D HUD
overlays.

Because `examples/rune-embed/Cargo.toml` declares its own isolated `[workspace]`, Relic's root
workspace remains 100% pure crates.io `wgpu` + `glam` with zero `[patch.crates-io]` overrides, while
[`scripts/check.sh`](../../scripts/check.sh) and
[`scripts/check-rune-pins.sh`](../../scripts/check-rune-pins.sh) verify both crates offline on every
check run.

## Retained Keyed 3D Quickstart (`relic_rune::prelude::*`)

Upgrade any standard Rune `App::new(AppSpec::new(...))` to HDR 3D with **two modifiers** —
`.with_relic()` on `rune::App` and `.with_scene3d(key, |v: Scene3d<S>| ...)` (or
`canvas3d::<S>(key)`) on any `rune::El` inside your `view()` function (see
[`examples/minimal_view.rs`](examples/minimal_view.rs) and
[`crates/relic-rune/README.md`](../../crates/relic-rune/README.md)):

```rust
use relic_rune::prelude::*;

#[derive(Default)]
struct AppState {
    selected: usize,
}

fn view(_s: &AppState, _cx: &mut Cx<AppState>) -> El {
    el().w_full()
        .h_full()
        .with_scene3d("main", |v: Scene3d<AppState>| {
            v.orbit(Vec3::ZERO, 5.5)
                .init(|cx| {
                    cx.set_environment_preset(EnvPreset::StudioSoftbox);
                    cx.upsert_mesh("orb", SphereGeometry::new(0.8, 48), StandardMaterial::gold());
                })
                .sync(|s, cx| {
                    let t = cx.time();
                    if let Some(mut orb) = cx.node("orb") {
                        orb.set_rotation_y(t).set_outlined(s.selected == 1);
                    }
                })
                .on_click(|s, hit| {
                    if hit.is_key("orb") {
                        s.selected ^= 1;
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

## Run & headless agent verification

```bash
# Minimal ~50-line declarative 3D + 2D anchor starter (interactive or multi-timestamp `--snap`):
cargo run --manifest-path examples/rune-embed/Cargo.toml --example minimal_view
cargo run --manifest-path examples/rune-embed/Cargo.toml --example minimal_view -- --snap target/minimal-t0.png
cargo run --manifest-path examples/rune-embed/Cargo.toml --example minimal_view -- --snap target/minimal-t3.png --at 3.0
cargo run --manifest-path examples/rune-embed/Cargo.toml --example minimal_view -- --tree target/minimal-tree.json

# 2D-DCT Geometry Video & zero-compute bicubic VatMesh showcase (`t0`, `--at 2.0`, and `--scene cutoff-low|cutoff-full`):
cargo run --manifest-path examples/rune-embed/Cargo.toml --example geometry_video
cargo run --manifest-path examples/rune-embed/Cargo.toml --example geometry_video -- --snap target/geometry-video-t0.png
cargo run --manifest-path examples/rune-embed/Cargo.toml --example geometry_video -- --snap target/geometry-video-t2.png --at 2.0
cargo run --manifest-path examples/rune-embed/Cargo.toml --example geometry_video -- --scene cutoff-low --snap target/geometry-video-low.png --at 2.0
cargo run --manifest-path examples/rune-embed/Cargo.toml --example geometry_video -- --scene cutoff-full --snap target/geometry-video-full.png --at 2.0

# List all registered named scenes (`sculpture`, `materials`, `raycast`, `postfx`, `studio`, `physics`, ...):
cargo run --manifest-path examples/rune-embed/Cargo.toml -- --list-scenes

# Full 6-scene Relic × Rune 3D Studio (interactive 60–120fps native window, or `just rune-embed`):
cargo run --manifest-path examples/rune-embed/Cargo.toml

# Headless full-window Rune snapshots (2D glass HUD + composited 3D) across all 6 canonical scenes:
cargo run --manifest-path examples/rune-embed/Cargo.toml -- --scene sculpture --ui-snap target/rune-sculpture.png
cargo run --manifest-path examples/rune-embed/Cargo.toml -- --scene materials --ui-snap target/rune-materials.png
cargo run --manifest-path examples/rune-embed/Cargo.toml -- --scene raycast --ui-snap target/rune-raycast.png
cargo run --manifest-path examples/rune-embed/Cargo.toml -- --scene postfx --perf --ui-snap target/rune-postfx.png
cargo run --manifest-path examples/rune-embed/Cargo.toml -- --scene studio --perf --ui-snap target/rune-studio.png
cargo run --manifest-path examples/rune-embed/Cargo.toml -- --scene physics --fire-cannon --ui-snap target/rune-physics-t0.png
cargo run --manifest-path examples/rune-embed/Cargo.toml -- --scene physics --fire-cannon --ui-snap target/rune-physics-t3.png --at 3.0

# Headless 3D-viewport-only PNG (no 2D HUD chrome) and Rune JSON element/a11y tree dump:
cargo run --manifest-path examples/rune-embed/Cargo.toml -- --scene studio --snap target/rune-studio-3d.png
cargo run --manifest-path examples/rune-embed/Cargo.toml -- --scene studio --tree target/rune-studio-tree.json

# Full offline verification (also wired into `./scripts/check.sh` / `just check`):
./scripts/check-rune-pins.sh
cargo clippy --offline --manifest-path examples/rune-embed/Cargo.toml -p relic-rune -p relic-example-rune-embed --all-targets -- -D warnings
cargo test --offline --manifest-path examples/rune-embed/Cargo.toml -p relic-rune -p relic-example-rune-embed
```

See [`examples/README.md`](../README.md) for the complete scene table and interactive keyboard
controls across **`Sculpture`** (`[1]`), **`Materials`** (`[2]`), **`Raycast`** (`[3]`),
**`PostFX`** (`[4]`), **`Studio`** (`[5]`), and **`Physics`** (`[6]`).

The scene menu on the left lists those six under **Engine** and every registered feature scene
under **Features** (`[7]`–`[9]`, then `⌘A`, `⌘B`, `⌘C` — `Ctrl` off macOS — or `--scene <id>`
such as `--scene primitives`). A feature scene's
right-hand panel — title, explanation, readouts, and controls — is generated from what the scene
declares; see [Adding a feature scene](../README.md#adding-a-feature-scene). The registered
scenes are `primitives`, `geometry`, `text`, `gltf-export`, `splats`, and `camera-rigs`.
`--list-scenes` is Rune's own list and names the six engine scenes only.

`--set CONTROL=VALUE` (repeatable, with `--scene <feature>`) operates a control at startup, in
order: a number for a slider, `on` / `off` for a toggle, an option's label or index for a choice,
the text for a text field, and a path for a file button. For example
`--scene text --set "text=Hello" --set depth=0.5`, or
`--scene gltf-export --set export=scene.glb` to write the export without a dialog. The glTF Export
scene's **Export file…** and **Import .glb / .gltf…** buttons use the system file dialogs (Rune's
`native-file-dialog` feature, enabled on desktop only; the browser build reports that no dialog is
available).

Lettering (the Text scene and the glTF Export captions) needs a TrueType font, and the repository
ships none: pass `--font FONT.ttf`, or the first common system font found is used. Without one
those scenes show no lettering. The browser build has no font files to read, so its page fetches
Rune's `Inter-SemiBold.ttf` from beside it and hands the bytes to the app.

## Browser build (WebGPU) & GitHub Pages

The same studio runs in the browser through Rune's experimental web target: one `wasm32` module
drawing with WebGPU, served as plain static files.

```bash
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version 0.2.130 --locked   # the wasm-bindgen version in Cargo.lock
just run-web                                                # build, serve on http://localhost:8000 and open it
just run-web --dev                                          # faster, larger debug build (`PORT=9000` picks the port)
just build-web                                          # build only (`./scripts/web-build.sh`, needs Python 3.11+)
```

`scripts/web-build.sh [OUT_DIR] [--dev | --opt | --names]` runs the `scripts/web-build.sh` of the
pinned Rune revision and adds [`web/index.html`](web/index.html), which asks for a WebGPU adapter
before fetching the wasm and explains a missing one. `.github/workflows/pages.yml` builds the site
on every push and pull request and deploys `main` to GitHub Pages (enable **Settings → Pages →
Source: GitHub Actions** once). The page needs WebGPU: a current Chrome, Edge or Safari.
