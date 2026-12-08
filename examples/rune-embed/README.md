# `rune-embed` — Zero-Copy Relic × Rune Integration

Embeds a live 4× MSAA **Relic** 3D viewport (`Scene`, `Renderer`, Cook-Torrance GGX `StandardMaterial` presets, `BoxGeometry` / `SphereGeometry`, `RibbonCurve`, `SpringCamera`, `SpringValue`, and `Scene::pick` raycasting) inside a 2D **[Rune](https://github.com/anomalyco/rune)** desktop UI with **zero CPU pixel readback**.

Because `examples/rune-embed/Cargo.toml` declares its own empty `[workspace]`, Relic's root workspace remains 100% pure crates.io `wgpu` + `glam` with zero `[patch.crates-io]` overrides.

## How Zero-Copy Compositing Works

1. **Reserve a 2D layout slot with `rune::effect(RELIC_SLOT)`**:
   The slot participates in Rune's normal flex layout, pointer hover/drag (`on_pointer_move_local`, `on_drag`), and scroll handling (`on_wheel_handler`).
2. **Render 3D directly on Rune's GPU device & encoder (`Compositor<AppState>`)**:
   Inside `Compositor::render(&mut self, f: &mut Frame<'_, AppState>)`, Relic queries `f.rt.presented(VIEWPORT_KEY)` for the exact laid-out pixel rectangle, steps `SpringCamera` + shatter/rebuild physics, and records `Renderer::prepare` + `Renderer::draw` into a 4× MSAA `OffscreenTarget` directly on Rune's `f.encoder`.
3. **Blit in painter order with `BlitPass` inside `f.ui.draw_with(...)`**:
   When Rune's UI painter reaches `site.mark == RELIC_SLOT`, `BlitPass::draw` composites `target.resolve_view()` directly into `site.instance.rect` so crisp 2D Rune HUD pills, action buttons, and the right-hand PBR Material Inspector paint cleanly alongside and on top of the 3D viewport.

## Run

```bash
# Interactive 60-120fps native window (or `just rune-embed` from repo root):
cargo run --manifest-path examples/rune-embed/Cargo.toml

# Headless single-frame PNG snapshots:
cargo run --manifest-path examples/rune-embed/Cargo.toml -- --snap out/rune-embed-sculpture.png
cargo run --manifest-path examples/rune-embed/Cargo.toml -- --scene shattered --snap out/rune-embed-shattered.png
cargo run --manifest-path examples/rune-embed/Cargo.toml -- --scene materials --snap out/rune-embed-materials.png

# Format check, lint, & headless 3D raycast tests:
cargo fmt --manifest-path examples/rune-embed/Cargo.toml --check
cargo clippy --manifest-path examples/rune-embed/Cargo.toml --all-targets -- -D warnings
cargo test --manifest-path examples/rune-embed/Cargo.toml
```

## Controls

- **`1` / `[1] RELIC Sculpture`** — Poster-grade 3D extruded liquid-gold `RELIC` monolith (11-row × 3-layer deep beveled mosaic cubes on pitch-black `#000000`); hover any cube to gleam, or **click any gold cube** to blast a cluster of cubes loose with 3D spin & gravity
- **`X` / `Shatter [X]`** — shatter the entire `RELIC` sculpture at once
- **`R` / `Rebuild [R]`** — sweep all scattered gold cubes back into their exact home slots from left to right with an elastic `SpringValue` snap
- **`2` / `[2] Materials Studio`** — 6-sphere Cook-Torrance GGX PBR showcase (**Liquid Gold**, **Brushed Chrome**, **Burnished Copper**, **Matte Obsidian**, **Satin Ceramic**, **Emissive Amber Core**); click any 3D sphere or 2D sidebar card to fly `SpringCamera` into a close-up view
- **Drag** — smooth 1:1 linear damped orbit (`SpringCamera::orbit_by`); **`P` / `Drag: Pan [P]`** — toggle pan mode
- **Scroll wheel** — smooth zoom (`SpringCamera::zoom_by`)
- **`Space` / `Turntable`** — toggle continuous turntable orbit
- **`0` / `Reset View [0]`** — return `SpringCamera` to home framing
