# Relic examples

Every runnable example, scene and benchmark in the repository. Commands run from the repository
root.

```bash
just demo         # interactive winit viewer (compute on)
just rune-embed   # Rune studio: scene menu, HUD panels, control panel
just run-web      # the Rune studio in the browser (WebGPU)
just hello        # also: just geometry, just hero — headless renders to PNG
```

## Scenes

`demo` and `rune-embed` draw the same scenes from [`examples/scenes`](scenes), a GPU- and UI-free
crate. Pick one with `--scene <id>` or its shortcut.

### Engine scenes

| Key | `--scene` | Shows |
| --- | --- | --- |
| `1` | `sculpture` | A 492-ingot gold **RELIC** sculpture on instanced meshes; click to blast chunks with spring shockwaves (`shattered` captures mid-blast) |
| `2` | `materials` | Six PBR spheres with live metallic, roughness and albedo controls and click-to-focus `SpringCamera::fly_to` (`materials-custom` previews a custom alloy) |
| `3` | `raycast` | A triangle-exact raycast inspector (face, UV, normal), dynamic-light and particle stress sliders, shadows, glass, and a custom WGSL shader (`raycast-wireframe` adds wireframes) |
| `4` | `postfx` | An imported skinned `.glb` arm with clip crossfades, an `.obj` crystal, morph targets and `Lod` tiers under live SSAO, bloom, tone mapping, exposure and FXAA |
| `5` | `studio` | HDR environments and skybox blur, `PhysicalMaterial` clearcoat, glass, diamond and velvet, cascaded and point-light shadows, decals, selection outlines, a `TransformControls` gizmo, and 2D anchor pins |
| `6` | `physics` | A `PhysicsWorld` arena with a concave mesh floor, stacked towers, a wrecking ball and a hinged gate; click to fire cannonballs. With `compute`: a million GPU particles and a cloth banner |

### Feature scenes

Single-topic scenes with a generated control panel in `rune-embed`. Shortcuts continue in registry
order: `7`–`9`, then `⌘A`, `⌘B`, … (`Ctrl` off macOS).

| `--scene` | Shows | Controls |
| --- | --- | --- |
| `primitives` | The built-in parametric solids | Material, roughness, wireframe, spin |
| `geometry` | Extruded and beveled outlines, lathe, tube, sweep | Bevel style, depth, detail, wireframe, spin |
| `text` | TrueType lettering extruded per letter, SDF labels | Your text, depth, letter spacing, bevel, captions, wave |
| `gltf-export` | A scene exported to glTF and decoded beside itself | `.glb` / `.gltf`, whole scene or subtree, export and import files |
| `splats` | A Gaussian splat cloud through the `.ply` / `.splat` codec | Gaussians or points, density, format, spin |
| `camera-rigs` | Orbit, Map, Arcball and Fly rigs over one plaza | Rig |
| `area-lights` | Rectangular area lights over brushed metal, thin-film iridescence and absorbing glass | Softbox width, intensity, floor roughness, anisotropy, brush angle, film thickness, tint distance, helpers, sway |
| `instancing` | An island of up to 100k columns in one `InstancedMesh` node; hover lifts the column under the pointer, click paints it | Instance count, ripple, culling, clear paint |
| `batching` | Up to 60k props of five shapes in one `BatchedMesh` node; hover marks the prop under the pointer, click turns it into the next shape | Instance count, arrangement, culling, reset shapes |
| `bindless-mdi` | 72 procedural mosaic, marble, ceramic and bronze textures across 136 plinths, medallions and artifacts drawn in one bindless `multi_draw_indexed_indirect` batch | Layout, texture variety, rotate, speed, reset |
| `world-partition` | A 2.4 km × 2.4 km (`12 × 12` grid of `200 m` cells) golden-hour archipelago anchored at `101.2 km` `DVec3` `WorldOrigin` coordinates with budgeted cell streaming and automatic mid-range HLOD proxy swaps | Camera view, load radius, HLOD distance, fly speed, pause, cell grid |
| `light-shafts` | Low sun and stained-glass cathedral rose projectors through a colonnade, with optional room-bounds AABB clipping | Shafts on / off, stained-glass gobo, room bounds clip, haze, sun height, sun shadow, sun sweep |
| `baked-light` | One room under its runtime lights, or lit only by a lightmap and irradiance volume baked from them on demand | Runtime or baked lighting, baked bounces, fog and dust, probe-lit haze, moving sphere |
| `reflections` | A mirror pool, a monitor showing a second camera through a render target, a chrome ball lit by a cube-camera probe, and a shadow catcher | Mirror roughness and reflectivity, shadow opacity, probe refresh, orbit |
| `fine-detail` | Cables thinner than a pixel, an alpha-cut chain-link fence, grass blades and polished beads | Anti-aliasing (off, FXAA, SMAA, TAA), turntable |
| `surface-detail` | A stone floor beside a brick wall from tiling textures, with a grain detail map and parallax occlusion | Detail map on / off and strength, parallax on / off and depth |
| `pbr-papers` | Rough gold and dielectric spheres, a metallic-flake torus, and a tiled stone floor | Multi-scattering GGX, tone mapping (`PBR Neutral` / `AgX` / `ACES`), stochastic glints, hex-tiling |
| `vbgi-atmosphere` | A sunlit terracotta/cobalt pavilion and receding LOD monument avenue | Visibility-bitmask GI, GI bounce, atmosphere sky (`Golden Hour` / `Daylight`), sun height, froxel fog, LOD cross-fade |
| `character-rig` | A cloaked wayfarer walks a courtyard loop, climbs stairs, idles and runs, with feet planted on the ground | Motion, dual-quaternion or linear skinning, foot IK, motion matching, speed, wind |
| `character-lab` | A procedural person or creature, rebuilt live from its parameters, walks over a rolling courtyard | Archetype, build, height, femininity, age, hair, outfit, speed, skinning |
| `navmesh-crowd` | Fifty-six opposing agents navigate a pillared courtyard and doorway bottlenecks on a baked `NavMesh` with A* + funnel paths and RVO2 / ORCA avoidance | Scenario, NavMesh wireframe, target paths, crowd speed, pause, reset |
| `spatial-audio` | Four orbiting harmonic emitters in an architectural gallery with binaural ITD/ILD panning, live BVH occlusion rays against a movable baffle wall, and `Cathedral` / `Tunnel` reverb volumes | Move wall, orbit emitters, occlusion raycasts, reverb preset |
| `destruction` | Travertine columns, a veined marble obelisk and a ruby-glass monolith fracture into watertight 3D Voronoi shards with BFS support-island collapse | Material, shard count, blast force, fire cannon, rebuild |

Lettering needs a TrueType font and the repository ships none: pass `--font FONT.ttf`, or the first
common system font found is used.

## Examples

| Example | Shows | Run |
| --- | --- | --- |
| [`minimal_view`](rune-embed/examples/minimal_view.rs) | The ~50-line `relic-rune` starter: retained scene, orbit camera, click selection, an anchor-pinned badge and a HUD pill | `cargo run --manifest-path examples/rune-embed/Cargo.toml --example minimal_view` |
| [`geometry_video`](rune-embed/examples/geometry_video.rs) | The `GeometryVideo` (`.rgv`) DCT codec decoded onto instanced `VatMesh` banners, with a frequency-cutoff slider (`--scene cutoff-low`, `cutoff-full`) | `cargo run --manifest-path examples/rune-embed/Cargo.toml --example geometry_video` |
| [`rune-embed`](rune-embed) | The Rune studio: every scene with a scene menu, HUDs and the feature control panel ([README](rune-embed/README.md)) | `just rune-embed` |
| [`demo`](demo/src/main.rs) | Every scene in a plain `winit` + `wgpu` window, no UI framework | `just demo` |
| [`hello`](hello/src/main.rs) | The smallest standalone program: a `Scene`, a `Renderer`, a PNG | `cargo run -p relic-example-hello --release -- --out target/hello.png` |
| [`geometry`](geometry/src/main.rs) | A gallery of curve, shape, extrude, lathe and tube geometry; `--font Font.ttf` adds 3D text | `cargo run -p relic-example-geometry --release -- --out target/geometry.png` |
| [`hero`](hero/src/main.rs) | The README poster render (`--pulse` blasts a cluster) | `cargo run -p relic-example-hero --release -- --pulse --out target/hero.png` |
| [`scenes`](scenes/src/lib.rs) | The shared scene library, the `FeatureScene` registry and its tests | `cargo test -p relic-example-scenes` |

Headless tools in [`crates/relic-render/examples`](../crates/relic-render/examples), each run as
`cargo run -p relic-render --release --example <name> -- --out target/<name>.png`:

| Example | Shows |
| --- | --- |
| [`bench_engine`](../crates/relic-render/examples/bench_engine/main.rs) | The benchmark suite: median and p90 `ms/frame`, `us/step` and `ns/ray` across the renderer, physics, raycasts and splats. Takes no `--out`; add `--features compute`. `-- --cpu-only`, `-- --skinned-vat-only` and `-- --upscale-only` run a subset; `-- --gpu-timings` adds each pass's median GPU time under the temporal upscaling rows |
| [`bench_bindless_mdi`](../crates/relic-render/examples/bench_bindless_mdi.rs) | Paired benchmark comparing the portable per-material draw loop (`Features::empty()`) against `Renderer::with_bindless_opaque(true)` across 256×32 and 512×64 multi-texture opaque scenes (takes no `--out`) |
| [`camera_rigs`](../crates/relic-render/examples/camera_rigs.rs) | One town through `MapControls`, `ArcballControls` and `FlyControls` after a scripted input sequence (`--at SECONDS`) |
| [`character_sheet`](../crates/relic-render/examples/character_sheet.rs) | The procedural humanoid in contact sheets: `--sheet body`, `anatomy`, `face`, `features`, `detail`, `poses`, `people` (`--seed N`), `walk`, `run`, `jump` or `sit` |
| [`glb_round_trip`](../crates/relic-render/examples/glb_round_trip.rs) | A textured, skinned, animated scene exported with `GltfExporter`, re-imported, and rendered beside the original |
| [`ply_viewer`](../crates/relic-render/examples/ply_viewer.rs) | A `.ply` / `.splat` file as a lit mesh, point cloud or splats (`[FILE]` optional) |
| [`splat_viewer`](../crates/relic-render/examples/splat_viewer.rs) | Gaussian splats through `SplatPass`, depth-tested against meshes, beside the point preview (`--sort cpu`; `--features compute` for the GPU sort) |
| [`image_textures`](../crates/relic-render/examples/image_textures.rs) | PNG, JPEG and KTX2 textures decoded by `relic-image`; `--decoded` forces RGBA8 over compressed upload |
| [`texture_filtering`](../crates/relic-render/examples/texture_filtering.rs) | No mips, trilinear, and 16× anisotropic filtering on one grazing-angle floor |
| [`cutout_edges`](../crates/relic-render/examples/cutout_edges.rs) | Foliage cards with a hard alpha cutout, then with alpha-to-coverage edges |
| [`water`](../crates/relic-render/examples/water.rs) | A pond as a planar mirror, as rippled water at two times, and as a stream reflecting the sky |
| [`translucency`](../crates/relic-render/examples/translucency.rs) | A tree against the sun and a paper screen in front of a lamp, with opaque and then translucent leaves and paper |
| [`light_shafts`](../crates/relic-render/examples/light_shafts.rs) | One hall with light shafts off, on, and on with the sun's shadow off, which leaves no shafts |
| [`lightmap`](../crates/relic-render/examples/lightmap.rs) | One room under a live light, then lit only by baked lightmaps, then with an irradiance volume for the meshes that have none, then with probe-lit fog, dust and smoke |
| [`lightmap_bake`](../crates/relic-render/examples/lightmap_bake.rs) | One room under its runtime lights, then lit only by a lightmap atlas and an irradiance volume from the CPU baker |
| [`directional_lightmap`](../crates/relic-render/examples/directional_lightmap.rs) | A normal-mapped brick wall lit only by a bake, without and then with the bake's light directions; `--bench FRAMES` times both |
| [`surface_detail`](../crates/relic-render/examples/surface_detail.rs) | A stone-tiled floor beside a brick wall: from a distance without and with a grain detail map, then close up at a grazing angle without and with parallax occlusion |
| [`ltc_fit`](../crates/relic-render/examples/ltc_fit.rs) | Not a render: regenerates the lookup table `relic-render` embeds for `RectAreaLight` shading |

## Headless verification

Standalone examples render through `GpuContext::headless()` and write a PNG (`--out`, or `--snap`
on `demo`). Rune apps inherit Rune's headless CLI: `--list-scenes`, `--scene`, `--snap`, `--at`,
`--tree`, `--script`, `--frames`, `--every`, `--strip`.

When a view uses `cx.time()`, camera springs, physics or GPU cloth and particles, capture **two
timestamps** so motion and settling are checked, not only frame 0:

```bash
cargo run --manifest-path examples/rune-embed/Cargo.toml --example minimal_view -- --snap target/t0.png
cargo run --manifest-path examples/rune-embed/Cargo.toml --example minimal_view -- --snap target/t3.png --at 3.0
cargo run --manifest-path examples/rune-embed/Cargo.toml --example minimal_view -- --tree target/tree.json

cargo run --manifest-path examples/rune-embed/Cargo.toml -- --list-scenes
cargo run --manifest-path examples/rune-embed/Cargo.toml -- --scene physics --fire-cannon --ui-snap target/physics-t0.png
cargo run --manifest-path examples/rune-embed/Cargo.toml -- --scene physics --fire-cannon --ui-snap target/physics-t3.png --at 3.0

cargo run -p relic-example-demo --features compute --release -- --scene studio --snap target/demo-studio.png
cargo run -p relic-example-demo -- --scene studio --snap target/demo-postfx.png --contact-shadows --ssr --smaa --bokeh 9
cargo run -p relic-example-demo --release -- --scene fine-detail --upscale 0.5 --snap target/fine-detail-upscaled.png
```

`demo` turns on the opt-in post-processing stages with `--contact-shadows`, `--ssr`, `--smaa`,
`--taa`, `--film-grain`, `--vignette` and `--bokeh FOCUS_DISTANCE` (the focus distance in world
units). `--upscale RENDER_SCALE` (`0.25` to `1`) turns on TAA and renders at that fraction of the
window or snapshot size, reconstructing the full size with temporal upscaling. With TAA on,
`--snap` renders the whole jitter sequence before it reads back, so the capture is the converged
image.

On `rune-embed`, `--ui-snap` captures the whole window (HUD and 3D) and `--snap` only the 3D
viewport. On `minimal_view` and any plain `App::with_relic()` binary, `--snap` is Rune's own
full-window snapshot.

## Controls (`demo` and `rune-embed`)

- **Camera:** left-drag orbits, right- or Shift-drag pans (`P` toggles pan mode in `rune-embed`),
  the wheel zooms, `0` flies home, `Space` toggles the turntable.
- **Post-processing:** `B` bloom, `O` SSAO, `T` cycles tone mapping, `F` FXAA, `V` the whole
  composer. `F3` toggles live `RenderStats` and, where the adapter has timestamp queries, each
  pass's GPU time; `-` / `=` steps particle counts.
- **Quality (`rune-embed`):** `Q` opens the quality pane: presets, render scale, MSAA and effects
  ([details](rune-embed/README.md#phones-and-render-quality)).
- **Sculpture:** `X` shatters, `R` rebuilds.
- **Materials / Raycast:** `R` sends a wave; `[` / `]` steps dynamic lights in Raycast.
- **PostFX:** `C` (or `R` in `demo`) crossfades clips; `[` / `]` steps exposure.
- **Studio:** `W` / `E` / `S` (or `M`) gizmo mode, `L` world or local space, `H` debug helpers, `I`
  (or `R` in `demo`) cycles environments, `[` / `]` skybox blur.
- **Physics:** `Space` fires a cannonball (`U` is the turntable in `rune-embed`), `R` resets, `C`
  toggles cloth, `G` particles, `[` / `]` wind.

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
[`feature/primitives.rs`](scenes/src/feature/primitives.rs) is the reference scene. Registry tests
and `rune-embed`'s panel tests cover every registered scene and control automatically (including
hostile/out-of-range inputs and non-finite `dt`), so adding a scene needs no new host tests.

Optional hooks, all with do-nothing defaults:

- `configure(&HostSetup)` — called at startup with what the host provides (HUD, splat pass, font).
- `camera(aspect)` and `gesture(Gesture)` — own the camera and consume viewport gestures.
- `splats()` — a `SplatLayer` drawn with `SplatPass` while keeping the scene GPU-free.
- `light_shafts()`, `anti_aliasing()`, `tone_mapping()`, `vbgi()`, `froxel_fog()` — request
  post-processing overrides from the host.

`rune-embed` implements all of these. The `winit` `demo` renders feature scenes and binds their
shortcuts, with lettering in a system font, but has no control panel, always uses its orbit
camera, and shows splats as their point preview.
