# `rune-embed` — Zero-Copy Relic × Rune Integration

Embeds a full-bleed 4× MSAA **Relic** 3D viewport (`Scene`, `Renderer`, custom molten-gold ingot `MeshData`, Cook-Torrance GGX `StandardMaterial` presets, `RibbonCurve`, `SpringCamera`, `SpringValue`, and `Scene::pick` raycasting) inside a 2D **[Rune](https://github.com/anomalyco/rune)** desktop UI with a whisper-clean floating obsidian-glass HUD, live interactive PBR sliders, and **zero CPU pixel readback**.

Because `examples/rune-embed/Cargo.toml` declares its own empty `[workspace]`, Relic's root workspace remains 100% pure crates.io `wgpu` + `glam` with zero `[patch.crates-io]` overrides.

## How Zero-Copy Compositing Works

1. **Full-bleed 2D layout slot with `rune::effect(RELIC_SLOT)`**:
   The slot spans the entire window on pure `#000000` black and participates in Rune's pointer hover (`on_pointer_move_local`), 1:1 linear drag (`on_drag`), and scroll zoom (`on_wheel_handler`).
2. **Render 3D directly on Rune's GPU device & encoder (`Compositor<AppState>`)**:
   Inside `Compositor::render(&mut self, f: &mut Frame<'_, AppState>)`, Relic queries `f.rt.presented(VIEWPORT_KEY)` for the exact laid-out pixel rectangle, steps `SpringCamera` + shatter/rebuild physics, and records `Renderer::prepare` + `Renderer::draw` into a 4× MSAA `OffscreenTarget` directly on Rune's `f.encoder`.
3. **Blit in painter order with `BlitPass` inside `f.ui.draw_with(...)`**:
   When Rune's UI painter reaches `site.mark == RELIC_SLOT`, `BlitPass::draw` composites `target.resolve_view()` directly into `site.instance.rect` so the floating top glass pill bar, bottom obsidian-glass dock, and Scene 2 interactive PBR Material Studio card paint crisply on top of the 3D scene.

## Run

```bash
# Interactive 60-120fps native window (or `just rune-embed` from repo root):
cargo run --manifest-path examples/rune-embed/Cargo.toml

# Headless single-frame PNG snapshots:
cargo run --manifest-path examples/rune-embed/Cargo.toml -- --snap out/rune-embed-sculpture.png
cargo run --manifest-path examples/rune-embed/Cargo.toml -- --scene shattered --snap out/rune-embed-shattered.png
cargo run --manifest-path examples/rune-embed/Cargo.toml -- --scene materials --snap out/rune-embed-materials.png
cargo run --manifest-path examples/rune-embed/Cargo.toml -- --scene materials-custom --snap out/rune-embed-materials-custom.png

# Format check, lint, & headless 3D raycast + PBR slider tests:
cargo fmt --manifest-path examples/rune-embed/Cargo.toml --check
cargo clippy --manifest-path examples/rune-embed/Cargo.toml --all-targets -- -D warnings
cargo test --manifest-path examples/rune-embed/Cargo.toml
```

## Controls

- **`1` / `Sculpture [1]`** — Full-bleed poster-accurate 3-layer-deep (`492`-ingot) rounded/beveled liquid-gold **`RELIC`** sculpture on pure `#000000`; hover any ingot to gleam, or **click any gold ingot** to blast 24 cubes outward with 3D spin, gravity, and elastic neighbor shockwaves (auto-regrows after `4.6s`)
- **`X` / `Shatter [X]`** — detonate all 492 gold ingots outward at once
- **`R` / `Rebuild [R]`** — magnetically spiral all scattered gold ingots back into their exact home slots from left to right with an elastic `SpringValue` snap (or send a gleaming spring wave when already intact)
- **`2` / `Materials [2]`** — Interactive 6-sphere Cook-Torrance GGX PBR Material Studio with live 60–120fps sliders (**Metallic** `0..1`, **Roughness** `0.04..1`, **Rim Fresnel** `0..1`, **Emissive Glow** `0..2`), 8 **Albedo Tint** swatches (**Gold**, **Chrome**, **Copper**, **Obsidian**, **Ceramic**, **Amber**, **Emerald**, **Cobalt**), **`Reset Preset`**, and click-to-focus `SpringCamera` fly-to
- **Drag** — smooth 1:1 linear damped orbit (`SpringCamera::orbit_by`); **`P` / `Orbit / Pan [P]`** — toggle pan mode
- **Scroll wheel** — smooth zoom (`SpringCamera::zoom_by`)
- **`Space` / `Turntable [Space]`** — toggle continuous turntable orbit
- **`0` / `Reset [0]`** — return `SpringCamera` to home framing
