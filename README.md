<p align="center">
  <img src="demo/relic-poster.png" alt="Relic — a 3D gold beveled-tile RELIC sculpture rendered with relic-render" width="100%">
</p>

<h1 align="center">Relic</h1>

<p align="center">
  <b>A small, portable, Three.js-style embeddable 3D engine for Rust — scene graph, PBR materials, raycasting, automatic instanced rendering, and damped springs on <code>wgpu</code> + <code>glam</code>.</b>
</p>

<p align="center">
  <a href="https://github.com/protocol-works/relic/actions/workflows/ci.yml"><img src="https://github.com/protocol-works/relic/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/rust-1.99.1-orange" alt="Rust 1.99.1">
  <img src="https://img.shields.io/badge/unsafe-forbidden-success" alt="unsafe forbidden">
  <img src="https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue" alt="License">
</p>

---

Relic gives Rust applications the pieces 3D viewports, UI compositors, editors, and interactive
scenes actually need — without an ECS, an asset pipeline, or a mandatory window loop:

- **`relic-core`** — Three.js-style `Scene`, `Group`, `Mesh`, `SkinnedMesh`, `Lod`, `Sprite`,
  `LineSegments`, `Points`, parametric & custom `Geometry`, `StandardMaterial` & `PhysicalMaterial`
  (`clearcoat_paint`, `refractive_glass`, `diamond`, `velvet`, `alpha_cutoff`, `ao_map`), HDR
  `EnvironmentMap` & Radiance `.hdr` (`RGBE`) `parse_hdr` / `write_hdr`, custom WGSL
  `ShaderMaterial`, `AnimationMixer`, `MorphTarget`, 64-joint `Skeleton`, `.obj`/`.mtl` & glTF 2.0 /
  `.glb` loaders, `TransformControls` 3D gizmos, `BoxHelper` / `SkeletonHelper` / `LightHelper` /
  `BvhHelper`, BVH `DecalGeometry`, `AnchorProjection` 3D→2D pins, CSM `DirectionalLight` &
  shadow-casting `PointLight` / `SpotLight`, `Frustum` culling, and 12-bin SAH `Bvh` picking.
  **No GPU required.**
- **`relic-render`** — high-level hardware-instanced `Renderer` & `EffectComposer` with GPU
  `IblCache` split-sum cubemap IBL & `SkyboxPass`, 2-pass screen-space refractive transmission
  (`TransmissionGrabChain` at 1×/4× MSAA), clearcoat & Charlie velvet sheen, 128-light PBR, 16-tile
  `4096²` PCF `ShadowAtlas` (4-cascade CSM + spot + 6-face omnidirectional `PointLight` + alpha
  cutout shadows), `SkinnedMeshPass`, `Lod` batching, SSAO, 5-mip Jimenez Bloom, ACES / AgX /
  Reinhard `ToneMapping`, FXAA 3.11, `OutlineConfig` silhouette selection outlines, zero-copy
  `EmbeddedViewport`, and opt-in `--features compute` zero-copy **1,000,000+ `GpuParticleSystem`** &
  **`GpuSpringCloth`**.
- **`relic-physics`** — deterministic fixed-substep `PhysicsWorld` rigid-body engine (`Sphere`,
  4-point SAT `Box`, `Capsule`, `O(log N)` BVH concave `TriMesh`, PGS friction solver,
  `DistanceJoint`, `HingeJoint`, raycast / sweep / character / vehicle queries, `sync_to_scene`),
  plus 1D/3D damped springs (`SpringValue`, `SpringVec3`) and `SpringCamera`. **No GPU required.**
- **`relic`** — one facade crate with `relic::prelude::*`.

Every default pass needs only `wgpu::Features::empty()` and plain uniform buffers (with opt-in
`--features compute` adding baseline WebGPU compute shaders & storage buffers, still
`wgpu::Features::empty()`), so the same code runs on **Metal, Vulkan, DX12, and WebGPU**. All crates
are `#![forbid(unsafe_code)]`.

## Quick look

```rust
use relic::prelude::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let gpu = GpuContext::headless()?;
    let target = OffscreenTarget::new(&gpu.device, 1280, 720, TargetFormats::default());
    let mut renderer = Renderer::new(&gpu.device, target.formats());

    let mut scene = Scene::new()
        .with_background(0x07080b)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.38))
        .with_directional_light(DirectionalLight::new(Vec3::new(-0.45, 0.82, 0.68), 1.15))
        .with_fog(Fog::new(0x07080b, 14.0, 36.0));

    let group = scene.add_group("pedestal", Transform::IDENTITY);
    scene.add_mesh_to(
        group,
        Mesh::new(BoxGeometry::new(1.4, 0.4, 1.4), StandardMaterial::obsidian())
            .with_xyz(0.0, 0.2, 0.0),
    );
    let orb = scene.add_mesh_to(
        group,
        Mesh::new(SphereGeometry::new(0.75, 64), StandardMaterial::gold())
            .with_xyz(0.0, 1.15, 0.0),
    );

    let camera = PerspectiveCamera::new(0.6, target.aspect(), 0.1, 100.0)
        .look_at(Vec3::new(0.0, 2.2, 5.5), scene.world_position(orb));
    renderer.render(&gpu.device, &gpu.queue, &scene, &camera, &target);

    // 3D picking works directly on the CPU scene — no GPU round-trip needed.
    assert_eq!(
        scene.pick_screen(&camera, 640.0, 360.0, 1280.0, 720.0).map(|hit| hit.tag),
        Some(orb),
    );

    let rgba = target.read_rgba(&gpu.device, &gpu.queue)?; // 1280 × 720 × 4 sRGB bytes
    println!("rendered {} bytes", rgba.len());
    Ok(())
}
```

### Tier 1: textures, shadows, transparency, shaders, sprites, lines & points

```rust
use relic::prelude::*;

let mut scene = Scene::new()
    .with_hemisphere_light(HemisphereLight::new(0x9ab8ff, 0x1a1410, 0.35))
    .with_directional_light(
        DirectionalLight::new(Vec3::new(-0.5, 0.9, 0.4), 1.1).with_cast_shadow(true),
    );
scene.add_spot_light(
    SpotLight::look_at(Vec3::new(3.0, 5.0, 2.0), Vec3::ZERO, 0xff8a3d, 3.0, 14.0, 0.5)
        .with_cast_shadow(true),
);
scene.add_point_light(PointLight::new(Vec3::new(-2.0, 1.5, 1.0), 0x38bdf8, 2.0, 6.0));

let checker = scene.add_texture(Texture2D::checkerboard(256, 8, 0x2a2f3a, 0x14171d));
let bumps = scene.add_texture(Texture2D::normal_wave(256, 6.0, 0.8));
scene.add_mesh(Mesh::new(
    PlaneGeometry::new(12.0, 12.0),
    StandardMaterial::obsidian().with_albedo_map(checker).with_uv_scale(4.0, 4.0),
));
scene.add_mesh(
    Mesh::new(TorusGeometry::new(0.8, 0.28, 32, 96), StandardMaterial::gold().with_normal_map(bumps))
        .with_xyz(0.0, 1.3, 0.0),
);
scene.add_mesh(
    Mesh::new(SphereGeometry::new(1.6, 64), StandardMaterial::glass(0x9fd8ff, 0.25))
        .with_xyz(0.0, 1.3, 0.0),
);
scene.add_mesh(
    Mesh::from_shader(
        CapsuleGeometry::new(0.35, 0.8, 12, 32),
        ShaderMaterial::from_fragment(
            "@fragment fn fs_main(in: VertOut) -> @location(0) vec4<f32> {
                 let t = 0.5 + 0.5 * sin(in.world_pos.y * 8.0 + scene.time.x * 3.0);
                 return vec4<f32>(model.custom[0].rgb * t, 1.0);
             }",
        )
        .with_uniform_color_hex(0, 0xc084fc, 1.0),
    )
    .with_xyz(2.2, 1.0, 0.0),
);
let glow = scene.add_texture(Texture2D::radial_glow(128, 0xffc46b, 2.0));
scene.add_sprite(Sprite::from_hex(0.8, 0.8, 0xffffff, 1.0).with_texture(glow).additive().with_xyz(0.0, 3.0, 0.0));
scene.add_lines(LineSegments::grid(12.0, 24, 0x3a4150, 0.6));
scene.add_points(Points::new(
    (0..256).map(|i| Vec3::new((i as f32 * 0.37).sin() * 4.0, 0.5 + (i % 7) as f32 * 0.3, (i as f32 * 0.21).cos() * 4.0)).collect(),
    PointsMaterial::from_hex(0x7dd3fc, 0.06).additive(),
));
// renderer.render(&gpu.device, &gpu.queue, &scene, &camera, &target);
```

### Tier 2: glTF skeletal animation, LOD, frustum culling & HDR PostFX

```rust
use relic::prelude::*;

let mut scene = Scene::new()
    .with_directional_light(DirectionalLight::new(Vec3::new(-0.5, 0.9, 0.4), 1.3).with_cast_shadow(true));
let mut mixer = AnimationMixer::new();

// Load a rigged + animated glTF 2.0 binary (.glb) directly into Scene + AnimationMixer.
let gltf = parse_glb(&glb_bytes)?;
let instance = gltf.instantiate_animated_into(&mut scene, &mut mixer);
if let Some(&clip) = instance.clips.first() {
    mixer.play(clip);
}
mixer.update(1.0 / 60.0, &mut scene);

// Add a 3-tier distance-switched LOD sculpture (hardware-instanced per active level).
scene.add_lod(
    Lod::new(StandardMaterial::gold())
        .with_level(0.0, SphereGeometry::new(0.8, 64))
        .with_level(12.0, SphereGeometry::new(0.8, 24))
        .with_level(28.0, SphereGeometry::new(0.8, 10))
        .with_xyz(3.0, 1.0, 0.0),
);

// Render through the HDR EffectComposer: SSAO + 5-mip Jimenez Bloom + ACES/AgX ToneMapping + FXAA.
let mut composer =
    EffectComposer::with_config(&gpu.device, 1280, 720, 4, PostProcessConfig::default());
renderer.render_with_composer(&mut composer, &gpu.device, &gpu.queue, &scene, &camera, &target);
let stats = renderer.stats(); // draw_calls, triangles, culled_meshes, active_lods, active_lights, ...
```

### Tier 3 & Tier 4: HDR IBL, PhysicalMaterial refraction, 3D gizmos, PhysicsWorld & 1M compute

```rust
use relic::prelude::*;

let hdr = EnvironmentMap::sunset_sky(64, 32, Vec3::new(0.4, 0.3, 0.85));
let mut scene = Scene::new()
    .with_environment(EnvironmentConfig::new(hdr).with_background_blur(0.15))
    .with_directional_light(
        DirectionalLight::new(Vec3::new(-0.4, 0.85, 0.35), 1.4).with_csm(3, 45.0),
    );
scene.add_point_light(
    PointLight::new(Vec3::new(2.0, 2.5, 1.5), 0xffc46b, 4.0, 12.0).with_cast_shadow(true),
);

let glass_orb = scene.add_mesh(
    Mesh::new(
        SphereGeometry::new(0.75, 48),
        PhysicalMaterial::refractive_glass(0xe0f2fe, 1.52, 0.05),
    )
    .with_xyz(0.0, 2.0, 0.0),
);
scene.set_outlined_nodes([glass_orb]);

let camera = PerspectiveCamera::new(0.6, 16.0 / 9.0, 0.1, 80.0)
    .look_at(Vec3::new(0.0, 2.2, 6.0), Vec3::new(0.0, 1.2, 0.0));
let mut gizmo = TransformControls::new().with_target(glass_orb).with_mode(GizmoMode::Translate);
let _gizmo_group = gizmo.sync_to_scene(&mut scene, &camera);
let _anchor = scene.project_node_anchor(&camera, glass_orb, Vec3::Y * 0.9, 1280.0, 720.0);

let mut physics = PhysicsWorld::new();
physics.add_body(
    RigidBody::fixed(PhysicsShape::box_shape(Vec3::new(8.0, 0.5, 8.0))).with_xyz(0.0, -0.5, 0.0),
);
physics.add_body(
    RigidBody::dynamic(PhysicsShape::sphere(0.75), 1.5)
        .with_xyz(0.0, 2.0, 0.0)
        .with_scene_node(glass_orb),
);
physics.step(1.0 / 60.0);
physics.sync_to_scene(&mut scene);
// With `relic = { ..., features = ["compute"] }`: GpuParticleSystem (1M+) & GpuSpringCloth!
```

## Examples

Launch the interactive 60–120fps 3D demo window (`just demo`, or via Cargo):

```bash
cargo run -p relic-example-demo --features compute --release
```

Drag to orbit, right/Shift-drag to pan, scroll to zoom, **hover or click any gold `RELIC` ingot**
to blast a 24-cube 3D chunk outward with spin, gravity, and elastic neighbor shockwaves (`[X]`
shatters all 492 ingots, `[R]` magnetically spiral-rebuilds them left-to-right), or press `[2]`
for the **6-Material PBR Showcase** and click any sphere (**Liquid Gold**, **Brushed Titanium**,
**Burnished Copper**, **Matte Obsidian**, **Satin Ceramic**, **Emissive Amber Core**) to fly
`SpringCamera` into a close-up inspection view. Press `[3]` for the **Tier 1 Lab** (up to 128
dynamic lights & 250k GPU particles), `[4]` for the **Tier 2 Lab** (animated `.glb` 4-bone kinetic
arm, `.obj`+`.mtl` crystal, morph targets, 3-tier `Lod` pillars, SAH `Bvh` picking, and HDR
SSAO + Bloom + ACES/AgX PostFX), `[5]` for the **Tier 3 Studio** (HDR `.hdr` RGBE IBL skybox,
clearcoat / screen-space Snell refraction / velvet sheen / alpha-cutout shadows, 3-cascade CSM +
6-face `PointLight` shadows, BVH `DecalGeometry`, gold selection outlines, and interactive 3D
`TransformControls` gizmo dragging), or `[6]` for the **Tier 4 Arena** (deterministic
`PhysicsWorld` concave `TriMesh` amphitheater, 4-point SAT masonry towers, `DistanceJoint`
pendulum, `HingeJoint` gate, click-to-fire cannonballs, and **1.05M** zero-copy WebGPU compute
curl-noise particles + `48×32` `GpuSpringCloth` banner; `[F3]` toggles live `RenderStats`).

| Example | What it shows | Run |
|---------|---------------|-----|
| [`scenes`](examples/scenes) | Shared GPU/UI-free scene suite (`RelicSculpture`, `MaterialsStudio`, `Tier1Lab`, `Tier2Lab`, `Tier3Studio`, `Tier4Arena`), 3D gizmo/anchor controllers, deterministic rigid-body arena, and 60-frame `FrameStats` + `RenderStatsSnapshot` | `cargo test -p relic-example-scenes` |
| [`demo`](examples/demo) | Interactive `winit` + `wgpu` 3D app across all 6 scenes: **`RELIC`** sculpture, PBR Materials, **Tier 1 Lab** (`[3]`), **Tier 2 Lab** (`[4]`), **Tier 3 Studio** (`[5]` / `--tier3`: HDR IBL skybox, clearcoat/refraction/velvet/cutout, CSM & point shadows, 3D gizmos & outlines), and **Tier 4 Arena** (`[6]` / `--tier4`: `PhysicsWorld` towers/joints/cannon + 1.05M compute particles & cloth), plus `--snap PATH` | `just demo` / `cargo run -p relic-example-demo --features compute --release` |
| [`hello`](examples/hello) | High-level `Scene` + `Renderer` 6-material studio showcase (`StandardMaterial` presets, PCF shadows + ribbons) → PNG | `just hello` / `cargo run -p relic-example-hello --release` |
| [`hero`](examples/hero) | Headless 4× MSAA render of the 492-ingot 3D beveled liquid-gold **`RELIC`** poster sculpture (`--pulse` blasts a 3D cluster + spring shockwave) → PNG | `just hero` / `cargo run -p relic-example-hero --release` |
| [`rune-embed`](examples/rune-embed) | Zero-copy 3D Relic `EmbeddedViewport` inside a full-bleed 2D [Rune](https://github.com/anomalyco/rune) UI across all 6 scenes, including **Tier 3 Studio** (3D gizmo + 2D HUD anchor pins + gold selection outlines) and **Tier 4 Arena** (rigid-body cannon + 1.05M zero-copy compute particles & spring cloth + `F3` telemetry) | `just rune-embed` |

See [`examples/README.md`](examples/README.md) for all controls and CLI flags.

## Using with Rune

Relic embeds directly into a [Rune](https://github.com/anomalyco/rune) UI with **zero CPU copies**
via `EmbeddedViewport`: record your 3D `Scene` onto Rune's own `f.encoder` before UI preparation,
then composite the 4× MSAA resolved texture into any `rune::effect(RELIC_SLOT)` element inside
`f.ui.draw_with(...)`:

```rust
use relic::prelude::*;
use rune::compose::{Compositor, DeviceKey, Frame};

const RELIC_SLOT: u32 = 1;
const VIEWPORT_KEY: &str = "relic-3d-viewport";

#[derive(Default)]
struct RelicCompositor {
    device_key: Option<DeviceKey>,
    viewport: Option<EmbeddedViewport>,
    active: bool,
}

impl Compositor<AppState> for RelicCompositor {
    fn features(&self) -> wgpu::Features {
        wgpu::Features::empty()
    }

    fn render(&mut self, f: &mut Frame<'_, AppState>) {
        if self.device_key != Some(f.device_key()) {
            self.device_key = Some(f.device_key());
            self.viewport = Some(EmbeddedViewport::new(f.device));
        }

        f.rt.state.step(f.dt as f32);
        self.active = f.rt.state.is_moving();

        let Some(viewport) = self.viewport.as_mut() else {
            return f.draw_ui();
        };

        // 1. Encode the 4x MSAA 3D pass directly onto Rune's frame CommandEncoder.
        let scale = f.rt.env.scale.max(1.0);
        if let Some((rect, _)) = f.rt.presented(VIEWPORT_KEY) {
            let px_w = ((rect[2] * scale).round() as u32).max(1);
            let px_h = ((rect[3] * scale).round() as u32).max(1);
            let camera = f.rt.state.rig.camera(px_w as f32 / px_h as f32);
            viewport.encode_frame(
                f.device,
                f.queue,
                f.encoder,
                &f.rt.state.scene,
                &camera,
                px_w,
                px_h,
                f.format,
            );
        }

        // 2. Blit in painter order at `RELIC_SLOT` so 2D Rune glass HUDs draw cleanly on top.
        let (device, queue, clear) = (f.device, f.queue, f.rt.clear_color());
        f.ui.set_fade_stops(f.rt.fade_stops());
        f.ui.prepare(device, queue, &mut f.rt.text.atlas, &f.rt.instances, f.size);
        f.ui.draw_with(f.encoder, f.target, clear, &mut |pass, site| {
            if site.mark == RELIC_SLOT {
                let [x, y, w, h] = site.instance.rect;
                viewport.blit(
                    queue,
                    pass,
                    [x - site.origin[0], y - site.origin[1], w, h],
                    [site.size[0] as f32, site.size[1] as f32],
                    site.format,
                    site.srgb_blend,
                );
            }
        });
    }

    fn release_gpu(&mut self) {
        self.device_key = None;
        self.viewport = None;
    }

    fn animating(&self) -> bool {
        self.active
    }
}
```

Three Rune × Relic tips worth knowing up front (all shown in
[`examples/rune-embed`](examples/rune-embed)):

1. **Block pointer pass-through on floating 2D HUDs (`occlude_3d`)** — when layering floating 2D
   glass cards or toolbars over a full-bleed `rune::effect(RELIC_SLOT)`, attach no-op move, drag,
   and wheel handlers to each floating card container so hovers, drags, and scroll wheels on 2D
   controls don't fall through to the 3D viewport underneath.
2. **Diff cumulative `Drag.dx / dy` (`last_drag`)** — Rune's `on_drag` reports total pointer offset
   since `Phase::Down`, not per-frame deltas. Store `last_drag: [f32; 2]` (reset to `[0.0, 0.0]` on
   `Phase::Down`) and pass the per-frame difference to `SpringCamera::orbit_by` or
   `SpringCamera::pan_pixels` for 1:1 linear camera response.
3. **Linear sRGB colors** — `rune::Color` expects linear floats (`rune::theme::srgb_decode`),
   matching Relic's linear color pipeline (`srgb_to_linear` and `*_hex` constructors).

Run the standalone Rune integration example with `just rune-embed`.

## Add it

Relic is pre-release (`0.1.0-dev`). Until the first crates.io publish, depend on Git:

```toml
[dependencies]
relic = { git = "https://github.com/protocol-works/relic" }
# or pick only what you need:
relic-core = { git = "https://github.com/protocol-works/relic" }     # no GPU
relic-physics = { git = "https://github.com/protocol-works/relic" }  # no GPU
```

Relic pins `wgpu ~30.0` and `glam 0.29`; both are re-exported (`relic::wgpu`, `relic::glam`)
so your code always matches.

## Use it with your agent

Relic is designed to be driven by coding agents as well as people:

- **[`AGENTS.md`](AGENTS.md)** is the canonical guide: layout, invariants, commands, and the
  definition of done. `CLAUDE.md` simply includes it.
- **[`ARCHITECTURE.md`](ARCHITECTURE.md)** explains the crate boundaries, shading model, and
  coordinate conventions — read it before adding a pass or geometry type.
- **`scripts/check.sh`** runs exactly what CI runs: `fmt`, `clippy -D warnings`, `test`, `doc`.
- GPU tests **skip cleanly** when no adapter exists, so agents in sandboxes get green runs and
  real machines get real coverage.
- Every example supports deterministic headless PNG rendering (`--out` / `--snap`), so an agent can
  render, inspect the PNG, and verify visually.

A good first prompt: *"Read AGENTS.md and ARCHITECTURE.md, then add an anodized emerald preset to
`StandardMaterial` and showcase it in `examples/hello`."*

## Project

- [Architecture](ARCHITECTURE.md) · [Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) ·
  [Security](SECURITY.md) · [Code of Conduct](CODE_OF_CONDUCT.md) ·
  [Third-party notices](THIRD_PARTY_NOTICES.md)

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT) at your option. Unless you explicitly state otherwise, any
contribution intentionally submitted for inclusion in Relic by you, as defined in the Apache-2.0
license, shall be dual licensed as above, without any additional terms or conditions.
