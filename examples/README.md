# Relic examples

Every runnable example, named scene, and benchmark in the repository, grouped by what it teaches.
All commands below run from the repository root.

Apps built with [`crates/relic-rune`](../crates/relic-rune) (`minimal_view`, `geometry_video`, and
`rune-embed`) include Rune's deterministic headless CLI (`--list-scenes`, `--scene`, `--snap`,
`--at`, `--tree`, `--script`, `--frames`, `--every`, `--strip`). Standalone `winit` / headless
examples (`demo`, `geometry`, `hello`, `hero`) render directly through `GpuContext::headless()` (`--snap` /
`--out`).

## Retained `relic-rune` & named studio scenes

| Example / Scene | What it teaches | Main APIs | Repo-root headless command |
| --- | --- | --- | --- |
| [`minimal_view`](rune-embed/examples/minimal_view.rs) | ~50-line retained keyed-`Scene` 3D + 2D Rune starter with pure domain `AppState`, `.init` + `O(k)` `.sync`, key-delegated `.on_click`, damped orbit camera, `cx.time()` bobbing orbs, gold selection outline, projected 2D `anchor_pin` badge, and `occlude_orbit` header pill | `relic_rune::prelude::*`, `App::with_relic`, `RelicElExt::with_scene3d`, `Scene3d::{orbit, init, sync, on_click}`, `Cx3d::time`, `EnvPreset::StudioSoftbox`, `NodeMut::set_outlined`, `scene_anchor`, `anchor_pin`, `occlude_orbit`, `rune_srgb_color` | `cargo run --manifest-path examples/rune-embed/Cargo.toml --example minimal_view -- --snap target/minimal-view.png` |
| [`geometry_video`](rune-embed/examples/geometry_video.rs) | Zero-compute 2D-DCT + closed-loop DPCM `GeometryVideo` (`.rgv`) codec & hardware-instanced Catmull-Rom bicubic `VatMesh` banners (`wgpu::Features::empty()`) with retained `.init`/`.sync` updates, 3-cascade CSM shadows, gold selection outlines, interactive **DCT Frequency Cutoff** slider (`5%..100%`, `--scene cutoff-low` vs `--scene cutoff-full`), and live 3D PiP `RGB=(X,Y,Z)` & 2D-DCT spectrum monitors | `GeometryVideo`, `GeometryVideoConfig`, `Cx3d::upsert_vat_mesh_in`, `NodeMut::set_vat_time`, `Cx3d::dynamic_texture`, `PhysicalMaterial::velvet`, `DirectionalLight::with_csm`, `OutlineConfig::gold`, `VatMeshPass` | `cargo run --manifest-path examples/rune-embed/Cargo.toml --example geometry_video -- --snap target/geometry-video-t0.png` (and `--at 2.0`) |
| [`rune-embed`](rune-embed) — **`Sculpture`** (`--scene sculpture`) | 492-ingot 3D beveled liquid-gold **`RELIC`** sculpture composited zero-copy beneath floating Rune glass chrome; click to blast 24-cube chunks with 3D spin, gravity, and elastic neighbor shockwaves (`--scene shattered` captures mid-blast) | `App::with_relic_config`, `RelicConfig::on_frame`, `ViewportSlot`, `Scene`, `InstancedMeshPass`, `SpringValue`, `SpringCamera`, `occlude_orbit_and_hover` | `cargo run --manifest-path examples/rune-embed/Cargo.toml -- --scene sculpture --ui-snap target/rune-sculpture.png` |
| [`rune-embed`](rune-embed) — **`Materials`** (`--scene materials`) | Interactive 6-sphere Cook-Torrance GGX PBR studio (**Liquid Gold**, **Brushed Titanium**, **Burnished Copper**, **Matte Obsidian**, **Satin Ceramic**, **Emissive Amber Core**) with live sliders, 8 albedo swatches, and click-to-focus `SpringCamera::fly_to` (`--scene materials-custom` previews custom emerald alloy) | `StandardMaterial` (`metallic`, `roughness`, `rim`, `emissive`), `SpringCamera::fly_to`, `Scene::pick_screen`, Rune `on_drag` sliders | `cargo run --manifest-path examples/rune-embed/Cargo.toml -- --scene materials --ui-snap target/rune-materials.png` |
| [`rune-embed`](rune-embed) — **`Raycast`** (`--scene raycast`) | Exact Möller–Trumbore triangle raycast inspector (`face_index`, `uv`, `normal`, `point`, `distance`) that misses through the torus hole, `0..=128` dynamic light & `0..=250k` particle stress sliders, PCF shadow atlas, translucent glass, and fragment WGSL plasma (`--scene raycast-wireframe` enables wireframe overlays) | `Scene::pick`, `RayHit`, `Texture2D`, `ShaderMaterial::from_fragment`, `DirectionalLight`, `SpotLight`, `PointLight`, `HemisphereLight`, `Sprite`, `LineSegments`, `Points` | `cargo run --manifest-path examples/rune-embed/Cargo.toml -- --scene raycast --ui-snap target/rune-raycast.png` |
| [`rune-embed`](rune-embed) — **`PostFX`** (`--scene postfx`) | Imported 4-bone `.glb` kinetic arm with `Sweep` ↔ `Pulse` `AnimationMixer` crossfading, `.obj`+`.mtl` crystal, `MorphTarget` orb, 3-tier `Lod` colonnade, `Frustum` culling, SAH `Bvh` torus, and live HDR SSAO, Jimenez Bloom, ACES/AgX/Reinhard `ToneMapping`, exposure, and FXAA controls | `parse_glb`, `AnimationMixer`, `SkinnedMesh`, `parse_obj_with_mtl`, `MorphTarget`, `Lod`, `Frustum`, `Bvh`, `EffectComposer`, `PostProcessConfig`, `ToneMapping` | `cargo run --manifest-path examples/rune-embed/Cargo.toml -- --scene postfx --ui-snap target/rune-postfx.png` |
| [`rune-embed`](rune-embed) — **`Studio`** (`--scene studio`) | Split-sum GPU cubemap IBL & `.hdr` (`RGBE`) skybox switcher with mip blur, `PhysicalMaterial` clearcoat / screen-space Snell refraction (`IOR 1.52` & `2.42`) / Charlie velvet sheen / `alpha_cutoff` shadows, 3-cascade CSM + 6-face `PointLight` shadows, BVH `DecalGeometry`, gold selection outlines, 3D `TransformControls` gizmo, and occlusion-aware 2D HUD anchor pins | `EnvironmentMap`, `parse_hdr`, `IblCache`, `PhysicalMaterial`, `TransmissionGrabChain`, `DirectionalLight::with_csm`, `TransformControls`, `GizmoMode`, `DecalGeometry`, `OutlineConfig`, `Scene::project_node_anchor` | `cargo run --manifest-path examples/rune-embed/Cargo.toml -- --scene studio --ui-snap target/rune-studio.png` |
| [`rune-embed`](rune-embed) — **`Physics`** (`--scene physics`) | Deterministic `PhysicsWorld` concave `TriMesh` amphitheater, 4-point SAT masonry towers, `DistanceJoint` wrecking ball, `HingeJoint` gate, ballistic cannonballs (`--fire-cannon`), plus zero-copy **1.05M** WebGPU compute curl-noise particles & `48×32` PBD `GpuSpringCloth` banner + `F3` `RenderStats` sparkline (`--perf`) | `PhysicsWorld`, `RigidBody`, `PhysicsShape`, `DistanceJoint`, `HingeJoint`, `GpuParticleSystem`, `GpuSpringCloth`, `RelicFrame::present_scene_with_custom_draws`, `RenderStats` | `cargo run --manifest-path examples/rune-embed/Cargo.toml -- --scene physics --perf --ui-snap target/rune-physics.png` |

## Standalone `wgpu` apps, scene suite & engine benchmarks

| Example | What it teaches | Main APIs | Repo-root headless command |
| --- | --- | --- | --- |
| [`demo`](demo/src/main.rs) | Standalone 60–120fps `winit` + `wgpu` viewer driving all 6 engine scenes (`Sculpture`, `Materials`, `Raycast`, `PostFX`, `Studio`, `Physics`) and the registry feature scenes without a 2D UI framework, plus ~4 Hz window-title telemetry and deterministic `--snap` renders | `relic::prelude::*`, `GpuContext`, `OffscreenTarget`, `Renderer`, `EffectComposer`, `SpringCamera`, `GpuParticleSystem`, `GpuSpringCloth` | `cargo run -p relic-example-demo --features compute --release -- --scene studio --snap target/demo-studio.png` |
| [`hello`](hello/src/main.rs) | Minimal standalone headless `Scene` + `Renderer` 6-material studio showcase (`StandardMaterial` presets, PCF key-light shadows, and 3D `RibbonCurve` trails) written to PNG | `GpuContext::headless`, `OffscreenTarget`, `Scene`, `Mesh`, `StandardMaterial`, `RibbonCurve`, `PerspectiveCamera`, `Renderer::render` | `cargo run -p relic-example-hello --release -- --out target/hello.png` |
| [`geometry`](geometry/src/main.rs) | Headless gallery of GPU-free procedural geometry: a beveled 5-point star, a chamfered gear plate with six bridged holes, a hollow lathed goblet, a seamless closed tube along a custom trefoil-knot `Curve`, a cubic-Bézier heart with an 8-segment rounded bevel, and a rounded rail swept along a Catmull-Rom spline on parallel-transport frames (`--yaw` orbits the camera). `--font Font.ttf [--text TITLE]` adds a beveled extruded title and a signed-distance-field caption per exhibit from any TrueType font | `Curve`, `CatmullRomCurve3`, `QuadraticBezierCurve2`, `Path2D`, `Shape2D`, `ShapeGeometry`, `ExtrudeGeometry`, `ExtrudeOptions`, `Bevel`, `TubeGeometry`, `LatheGeometry`, `Font`, `TextGeometry`, `TextOptions`, `SdfFontAtlas`, `SdfTextGeometry` | `cargo run -p relic-example-geometry --release -- --out target/geometry.png` |
| [`hero`](hero/src/main.rs) | Headless 4× MSAA render of the 492-ingot 3D beveled liquid-gold **`RELIC`** poster sculpture (`--pulse` triggers a 3D blast + underdamped `SpringValue` shockwave) | `RelicSculpture`, `Scene::pick_screen`, `Renderer`, `OffscreenTarget::read_rgba` | `cargo run -p relic-example-hero --release -- --pulse --out target/hero-pulse.png` |
| [`scenes`](scenes/src/lib.rs) | Shared GPU- and UI-free showcase scene library (`RelicSculpture`, `MaterialsStudio`, `Tier1Lab`, `Tier2Lab`, `Tier3Studio`, `Tier4Arena`), the `FeatureScene` registry and scene catalog, raycast/gizmo controllers, and rolling 60-frame `FrameStats` | `relic-core`, `relic-physics` (zero GPU or windowing dependencies) | `cargo test -p relic-example-scenes` |
| [`bench_engine`](../crates/relic-render/examples/bench_engine.rs) | Self-contained `--release` Retina (`2560×1440` 4× MSAA + HDR `EffectComposer`) GPU & CPU benchmark suite reporting median, mean, and p90 `ms/frame`, `us/step`, and `ns/ray` across PostFX, 128-light PBR, 250k points, 1.05M compute + PBD cloth, 200-body `PhysicsWorld`, 10k-ray SAH `Bvh`, and 1M-splat `SplatPass` frames and re-sorts | `EffectComposer`, `Renderer`, `PointsPass`, `GpuParticleSystem`, `GpuSpringCloth`, `PhysicsWorld`, `Bvh` | `cargo run -p relic-render --example bench_engine --features compute --release` |
| [`camera_rigs`](../crates/relic-render/examples/camera_rigs.rs) | Headless tour of the three camera rigs: one town rendered side by side through `MapControls` (ground drag, cursor-anchored zoom, turn), `ArcballControls` (ball drag over the top, roll), and `FlyControls` (banking low pass), each driven by a scripted 60 Hz input sequence sampled at `--at SECONDS` | `MapControls`, `ArcballControls`, `FlyControls`, `FlyInput`, `PointerEvent` | `cargo run -p relic-render --example camera_rigs --release -- --out target/rigs.png --at 3.0` |
| [`glb_round_trip`](../crates/relic-render/examples/glb_round_trip.rs) | Headless glTF export showcase: writes a textured, skinned, morphed, animated `Scene` to `.glb` with `GltfExporter`, loads it back with `parse_glb`, renders original and round trip side by side, and prints their pixel difference | `GltfExporter`, `write_glb`, `parse_glb`, `GltfAsset::instantiate_animated_into`, `AnimationMixer`, `encode_png` | `cargo run -p relic-render --example glb_round_trip --release -- --out target/glb_round_trip.png` |
| [`ply_viewer`](../crates/relic-render/examples/ply_viewer.rs) | Headless `.ply` / `.splat` viewer: a `.ply` with faces renders as a lit mesh, one without as a colored point cloud, and a 3D Gaussian Splatting `.ply` or `.splat` as depth-sorted soft discs; with no file it writes one of each in a different encoding, reads them back, and renders them side by side | `parse_ply`, `PlyAsset::to_meshes` / `to_points`, `parse_ply_splats`, `parse_splat`, `GaussianSplatCloud::to_points`, `SplatDepthSorter` | `cargo run -p relic-render --example ply_viewer --release -- [FILE] --out target/ply_viewer.png` |
| [`splat_viewer`](../crates/relic-render/examples/splat_viewer.rs) | Headless 3D Gaussian splat viewer: loads a `.ply` / `.splat` capture (or builds a torus knot of surface-aligned discs and a burst of needle splats around a gold sphere mesh) and renders it twice, as the isotropic point preview and through `SplatPass`, inside the `Renderer`'s own pass so splats depth-test against meshes; prints upload and sort times (`--sort cpu` forces the CPU sort, `--features compute` enables the GPU sort) | `SplatPass`, `SplatMesh`, `SplatSortMode`, `Renderer::encode_into_with_custom_draws` | `cargo run -p relic-render --example splat_viewer --release -- --out target/splats.png` |

## Multi-timestamp headless verification for motion & physics

Whenever a view uses `cx.time()`, damped `.orbit(...)` camera springs, `PhysicsWorld`, or GPU
cloth/particles, capture **at least two timestamps** (`t = 0s` and `--at 3.0`) alongside `--tree` so
coding agents verify motion, settling, and layout bounds rather than only frame 0:

```bash
# Discover all registered Rune scenes on rune-embed:
cargo run --manifest-path examples/rune-embed/Cargo.toml -- --list-scenes

# Minimal declarative view at t = 0s vs t = 3.0s (+ JSON element/a11y tree):
cargo run --manifest-path examples/rune-embed/Cargo.toml --example minimal_view -- --snap target/minimal-t0.png
cargo run --manifest-path examples/rune-embed/Cargo.toml --example minimal_view -- --snap target/minimal-t3.png --at 3.0
cargo run --manifest-path examples/rune-embed/Cargo.toml --example minimal_view -- --tree target/minimal-tree.json

# 2D-DCT Geometry Video & zero-compute bicubic VatMesh showcase at t = 0s, t = 2.0s, and low vs full DCT cutoff:
cargo run --manifest-path examples/rune-embed/Cargo.toml --example geometry_video -- --snap target/geometry-video-t0.png
cargo run --manifest-path examples/rune-embed/Cargo.toml --example geometry_video -- --snap target/geometry-video-t2.png --at 2.0
cargo run --manifest-path examples/rune-embed/Cargo.toml --example geometry_video -- --scene cutoff-low --snap target/geometry-video-low.png --at 2.0
cargo run --manifest-path examples/rune-embed/Cargo.toml --example geometry_video -- --scene cutoff-full --snap target/geometry-video-full.png --at 2.0

# Physics & 1.05M compute arena with cannonball impact at t = 0s vs t = 3.0s:
cargo run --manifest-path examples/rune-embed/Cargo.toml -- --scene physics --fire-cannon --ui-snap target/physics-t0.png
cargo run --manifest-path examples/rune-embed/Cargo.toml -- --scene physics --fire-cannon --ui-snap target/physics-t3.png --at 3.0
```

Note: on `rune-embed`, `--ui-snap PATH` captures the full Rune window (2D glass HUD + composited 3D
viewport via Rune's headless clock), whereas `--snap PATH` renders the raw 3D `OffscreenTarget`
without 2D UI chrome. On `minimal_view` (and any standard `App::with_relic()` binary), `--snap PATH`
is Rune's native full-window snapshot flag directly.

## Interactive keyboard & pointer controls (`demo` & `rune-embed`)

- **`1`..`6`** — switch between **`Sculpture`** (`1`), **`Materials`** (`2`), **`Raycast`** (`3`),
  **`PostFX`** (`4`), **`Studio`** (`5`), and **`Physics`** (`6`); **`7`..`9`** open the first
  three feature scenes in registry order (**`Primitives`** is `7`), and the scenes after the
  ninth open on the primary modifier with a letter (**`⌘A`**, **`⌘B`**, …; `Ctrl` off macOS).
- **Left-drag / Right-or-Shift-drag / Wheel** — damped `SpringCamera` orbit, pixel-locked pan (`P`
  toggles pan mode in `rune-embed`), and exponential zoom; **`0`** flies back to home framing;
  **`Space`** toggles turntable orbit (or fires a cannonball in **`Physics`**; **`U`** toggles
  turntable in `rune-embed` **`Physics`**).
- **`B` / `O` / `T` / `F` / `V`** — toggle HDR **Bloom**, **SSAO**, cycle **ToneMapping** (`ACES →
  AgX → Reinhard → None`), toggle **FXAA**, or toggle the HDR `EffectComposer` (`V`).
- **Scene actions:** **`X`** shatters all 492 gold ingots (`Sculpture`); **`R`** spiral-rebuilds
  (`Sculpture`), sends a spring/plasma wave (`Materials` / `Raycast`), crossfades clips (`demo`
  `PostFX`), cycles HDR skyboxes (`demo` `Studio`), or resets the rigid-body arena (`Physics`);
  **`C`** crossfades `.glb` clips (`PostFX`) or toggles PBD cloth (`Physics`); **`G`** toggles
  1.05M compute particles (`Physics`); **`W` / `E` / `S` (`M`)** & **`L`** & **`H`** & **`I`**
  control `TransformControls` gizmo mode, World/Local space, debug helpers, and HDR IBL presets
  (`Studio`); **`[` / `]`** steps dynamic lights (`Raycast`), exposure (`PostFX`), skybox blur
  (`Studio`), or wind (`Physics`); **`-` / `=`** steps particle counts; **`F3`** toggles live
  `RenderStats` telemetry.

## Adding a feature scene

Feature scenes are single-topic demos listed under **Features** in the `rune-embed` scene menu.
Adding one touches the scene crate only; neither host needs a change.

1. Create `scenes/src/feature/<name>.rs` with a type that implements
   [`FeatureScene`](scenes/src/feature.rs): return its `Scene`, and optionally `step(dt)`,
   `is_animating()` (return `false` once at rest so the viewport idles), `controls()`, `apply()`,
   and `readouts()`.
2. Give it a `const INFO: FeatureInfo` — id (the `--scene` name), title, a two- or three-sentence
   summary, background color, and home camera.
3. Add one `FeatureEntry` line to `FEATURES` in [`scenes/src/feature.rs`](scenes/src/feature.rs).

The menu entry, shortcut (`7`–`9` in registry order, then the primary modifier with `A`, `B`,
`C`, …), `--scene <id>`, camera framing, and the right-hand panel are derived from that. Controls
are declared as data (`Control::slider`, `toggle`, `choice`, `action`, `text`, `open_file`,
`save_file`) and arrive back through `apply(id, ControlInput)`. A scene never opens a dialog
itself: an `open_file` control receives the chosen path as `ControlInput::File`, a `save_file`
control saves whatever `export(id)` returns, `status()` reports the outcome in the panel, and
`file_failed()` tells an unattended host that the file was refused.
`rune-embed --scene <id> --set CONTROL=VALUE` (repeatable) operates any control from the command
line, which is how a control state is captured in a headless `--snap` / `--ui-snap`. A setting
that names no control, carries a value the control does not take, or cannot be carried out (a
file that cannot be written, or one the scene reports through `file_failed()`) ends the run with
a non-zero status before the snapshot is written; settings before it have already taken effect.
[`feature/primitives.rs`](scenes/src/feature/primitives.rs) is the reference scene. The registry
tests build every registered scene, check that each declared control is well formed, apply
every control, send sliders and choices out-of-range and non-finite input, text fields over-long
and control-character text, file controls unreadable paths, and every scene non-finite time
steps; the `rune-embed` panel test
operates every declared slider, toggle and choice through its widget and checks that each action
has a button. A new scene is covered by both without new
host tests.

Optional hooks, all with do-nothing defaults:

- `configure(&HostSetup)` — called at startup (and again if that changes) with what the host provides: whether it has a
  HUD (frame with `CameraPreset::beside_hud`), whether it draws splat layers, and a lettering
  font if one was found.
- `camera(aspect)` and `gesture(Gesture)` — a scene that owns its camera returns it and consumes
  the viewport's orbit / pan / zoom gestures; otherwise the host's orbit camera is used.
- `splats()` — a `SplatLayer` (cloud, transform, revision) for the host to draw with a
  `SplatPass` inside the scene pass. The scene stays GPU-free.

`rune-embed` implements all of these. The `winit` `demo` renders feature scenes and binds their
shortcuts, with lettering in a system font, but has no control panel, always uses its orbit
camera, and shows splats as their point preview.
