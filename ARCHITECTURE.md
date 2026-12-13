# Architecture

How Relic works in code today: crate boundaries, conventions, the frame, and how it is tested. API
detail lives in rustdoc and the crate READMEs, and this document leaves out exhaustive type lists.

## Crates and layering

Dependencies point one way:

```mermaid
flowchart LR
    core["relic-core<br/>glam"]
    physics["relic-physics"]
    image["relic-image<br/>png, zune-jpeg"]
    render["relic-render<br/>wgpu"]
    facade["relic<br/>facade + prelude"]
    rune["relic-rune<br/>rune"]
    core --> physics
    core --> render
    core --> image
    physics --> facade
    render --> facade
    image -.->|image feature| facade
    facade --> rune
```

| Crate | Owns | Must not |
| --- | --- | --- |
| `relic-core` | The scene (`Scene`, `SceneGraph`, `SceneHost` / `Cx3d`), cameras, geometry, curves, fonts and text, materials, textures, lights, animation, raycasting and BVH, frustum culling, gizmos, and file formats (glTF, OBJ, PLY, splats, HDR, a small PNG codec) | depend on a GPU, windowing or UI crate |
| `relic-physics` | `PhysicsWorld` (bodies, shapes, joints, queries), damped springs, `SpringCamera`, and the map, arcball and fly rigs | depend on a GPU crate, read a clock, or use global RNG: `dt` is always an argument |
| `relic-image` | PNG, JPEG, KTX2 and WebP decoding into `Texture2D` | depend on a GPU crate |
| `relic-render` | `GpuContext`, `Renderer`, the render passes, `EffectComposer`, `EmbeddedViewport` and `ViewportPool`, and behind `compute` the GPU particle and cloth systems | request optional `wgpu::Features` by default, use storage buffers in the default build, use push constants, or call backend-specific APIs |
| `relic` | Re-exports and `prelude` | contain logic |
| `relic-rune` | The Rune bridge: `RelicCompositor`, `Scene3d` / `Canvas3d` elements, viewport slots, anchor pins | be depended on by the crates above |

`relic-rune` and `examples/rune-embed` are excluded from the root workspace, so the core crates
build from crates.io `wgpu` + `glam` with no `[patch.crates-io]` overrides. `examples/scenes` holds
the showcase scenes and is GPU- and UI-free like `relic-core`; the `demo` and `rune-embed` hosts
both draw them.

## Conventions

- **World:** right-handed, `+X` right, `+Y` up, `+Z` toward the viewer. Cameras look down `-Z` by
  default.
- **Clip and screen:** clip depth is `0..=1` (wgpu / WebGPU). Screen and anchor coordinates have a
  top-left origin, in logical points.
- **Angles:** radians everywhere (`fov_y`, rotations, orbit yaw and pitch, spot cones).
- **Meshes:** procedural geometry is centered on its local origin (`plane_mesh` lies on `Y = 0`
  with a `+Y` normal) and winds front faces counter-clockwise.
- **Color:** the GPU shades in linear RGB, and raw `Vec3` / `[f32; 3]` color fields are linear.
  Constructors that take a `0xRRGGBB` literal (`StandardMaterial::from_hex`,
  `Scene::with_background`, `AmbientLight::new`, `Fog::new`) decode sRGB for you;
  `srgb_to_linear(hex_rgb(..))` does it by hand, and `relic_rune::rune_srgb_color` builds 2D Rune
  colors.
- **Determinism:** physics and springs take `dt` explicitly and use `relic_core::math::hash` for
  randomness.
- **GPU structs:** uniform and vertex structs are `#[repr(C)]`, `Pod`, 16-byte aligned, with layout
  assertions.

## One frame

`Renderer` walks the `Scene` once: it resolves world matrices in a single topological sweep, culls
against the camera `Frustum`, picks `Lod` tiers, and groups what is left into hardware-instanced
batches. Boxes, spheres and planes share unit meshes scaled per instance; other parametric shapes
batch per parameter set; custom `MeshData` batches per `Arc`. Textures upload once per
`Texture2D::content_id`, morphed buffers update only when their generation changes, and GPU
resources unused for a bounded number of frames are evicted. `RenderStats` reports what each frame
drew.

An `InstancedMesh` is one node and one batch whose instance buffer persists across frames. The
mesh's `InstanceBvh` orders instances into spatial chunks: the renderer uploads only the chunks
written since the last frame, and culls chunks, not instances, against the camera and each shadow
view. The same index answers `Scene::pick`. A `BatchedMesh` is one node of several geometries
under one material: each geometry's instances are kept, uploaded, culled and picked this way, in a
batch of their own, and an instance keeps its id when it changes geometry.

Before the main view, the renderer draws the scene's offscreen views that are due. Each is a
complete frame of its own, submitted ahead of the main one and never read back:

- a `RenderTarget` draws another camera of the same scene, or a scene of its own through a nested
  renderer (to a bounded depth), into a texture any material map can show;
- a `CubeCamera` draws six faces from a point and convolves them into a local environment that
  lights the meshes bound to it instead of the scene's;
- each visible `Reflector` draws the scene from the camera reflected in its plane, with an oblique
  near plane so nothing behind the mirror shows, into a mip pyramid the mirror samples by
  roughness.

A `RefreshPolicy` decides how often a target or probe is redrawn, and a probe is captured only
while a mesh is bound to it. View state is kept per scene, and released when the view is removed
from the scene or has gone unused for the eviction horizon. Offscreen views shade without light
culling and do not draw mirrors. A target reads as black inside its own view and sees other
targets as they were last drawn, so two targets that film each other trail by a frame per
bounce instead of recursing within one.

The frame then records four phases:

1. **Shadows.** Up to `MAX_SHADOW_MAPS` tiles in one depth atlas: cascaded directional shadows with
   blended cascades, spot cones, and six-face point-light shadows. Alpha-cutout casters sample
   their albedo so perforated meshes cast exact shadows.
2. **Opaque and sky.** Into the `OffscreenTarget` (4× MSAA by default; `Rgba16Float` when an
   `EffectComposer` follows, `Rgba8UnormSrgb` otherwise): PBR and cutout batches, skinned meshes,
   opaque custom-shader meshes and lines, then the skybox from the prefiltered environment cubemap.
3. **Transmission and transparency.** If any visible mesh transmits light, the opaque result is
   resolved into a blurred mip pyramid, and refractive meshes sample it (Snell refraction with
   roughness-driven blur). Then, back to front: translucent meshes, sprites, lines, points and
   ribbons, and any custom draws the caller adds, such as Gaussian splats or GPU cloth and
   particles.
4. **Post-processing (optional).** `EffectComposer` takes the linear HDR frame through SSAO, bloom,
   exposure and tone mapping (ACES, AgX or Reinhard), FXAA, and selection outlines for
   `Scene::outlined_nodes`. Further opt-in stages allocate nothing until enabled. Four rewrite the
   HDR color between SSAO and bloom, in this order: contact shadows (which also fold SSAO into
   the color so later stages reflect and defocus it), screen-space reflections, light shafts,
   then depth of field. SSR receivers come from a surface prepass of the opaque instanced
   meshes, drawn right after the scene pass. Light shafts march view rays through a uniform haze
   at half resolution and read the shadow atlas the scene pass was lit with, so they need a
   directional or spot light that casts a shadow. The last stage, SMAA 1×, replaces FXAA on the
   tone-mapped image. Film grain and a vignette are opt-in parts of the tone-mapping pass
   itself. Grain depends only on pixel position and a seed the application sets, so it holds
   still between frames and never asks for a redraw.

Up to `MAX_LIGHTS` lights apply per frame. Directional and spot lights are taken first so a shadow
caster is never the one dropped.

Lights are culled per cluster. The renderer bins the range sphere of each point and spot light
into a grid of screen tiles and view-depth slices on the CPU and uploads one light bit mask per
cluster as an `Rgba32Uint` texture; a fragment loads the mask of its cluster and shades only those
lights. The masks are conservative and the shader keeps its exact range test, so culling never
changes the image. Lights without a cutoff range, directional lights and the hemisphere light are
in every cluster. Culling applies to frames encoded into an `OffscreenTarget`, whose size maps
fragment coordinates to tiles; `Renderer::prepare` + `draw` into your own pass shade unculled.

### Shading

Each instance carries its transform and material parameters. The fragment shader evaluates:

- **Direct light:** Cook-Torrance GGX with an IOR-derived Fresnel term, plus the `PhysicalMaterial`
  lobes: a clearcoat layer, a Charlie cloth sheen, anisotropic GGX, and thin-film iridescence.
  Each lobe is skipped when its factor is zero. `RectAreaLight` panels are integrated with
  linearly transformed cosines from a table embedded in `relic-render`
  (`examples/ltc_fit.rs` regenerates it); they cast no shadows.
- **Transmission:** refracted scene color, absorbed along `thickness` by the material's volume
  attenuation (Beer–Lambert).
- **Image-based light:** a split-sum BRDF lookup with prefiltered specular and diffuse irradiance
  cubemaps from `IblCache` when `Scene::environment` is set, and an analytic hemisphere and softbox
  model when it is not.
- **Baked light:** the mesh's `Lightmap`, or without one the scene's `IrradianceVolume`. Its
  ambient-cube probes sit in a 2D atlas of `Z` slices: the sampler blends along `X` and `Y`,
  and the shader blends the two nearest slices and the three faces the normal leans toward.
- **Probe light without a normal:** fog, sprites, points and compute particles that opt in are
  multiplied by the mean of a probe's six faces. Lit mesh shaders read it per fragment for the
  fog colour. Every other pass reads the atlas through a small bind group of its own, with one
  bind group for draws the probes light and one for draws they do not, so instances carry no
  flag. The sprite, point and particle passes read it once per billboard, at its centre, and
  the line pass at each end of a segment; only a second variant of their pipelines declares
  the group, so draws that use no probe light run the plain shader. The mirror and
  custom-shader passes read it per fragment. `GpuParticleSystem` is drawn by the application,
  so it uploads its own copy of the volume it is given.
- **Maps:** sRGB albedo and emissive; linear roughness, ambient occlusion and tangent-space normals.
- **Shadows:** 3×3 hardware PCF across every shadow slot.
- **Output:** raw linear HDR when a composer follows, otherwise a built-in filmic rolloff, then
  distance fog.

### Embedding

`EmbeddedViewport` owns a `Renderer`, an auto-resizing `OffscreenTarget` and a `BlitPass`:
`encode_frame` renders the scene and `blit` draws it into a pass the host already has open, with no
pixel readback. `ViewportPool` manages one per slot for multi-viewport hosts. `relic-rune` drives
that pool from Rune's compositor, and its `Compositor::animating()` returns `false` once springs,
inertia, `cx.time()` readers and simulations settle, so an idle app draws nothing.

## Physics and compute

`PhysicsWorld` steps rigid bodies in fixed sub-steps: sweep-and-prune broadphase, contact manifolds
for sphere, box, capsule and BVH-backed triangle-mesh shapes, a warm-started Projected Gauss-Seidel
velocity solver with Baumgarte position correction, distance and hinge joints, and island sleeping.
Contacts are detected in full at the start of a step; later sub-steps detect them again only for
bodies about to move more than a centimetre from where they were last detected
(`ContactRefresh`).
The same inputs give bit-identical results. Queries (`raycast`, `sweep_sphere`, `move_character`,
`sample_vehicle_wheel`) read the world, and `sync_to_scene` writes poses back to a `Scene`.

The `compute` feature adds `GpuParticleSystem` and `GpuSpringCloth`. Both simulate in compute
shaders and draw from the same buffer they simulate in, with no CPU readback. It needs no optional
`wgpu::Features`, and `supports_compute` lets a caller fall back at runtime.

## Testing

- **CPU logic** is unit tested in `relic-core`, `relic-physics` and `relic-image` and runs anywhere:
  scene hierarchy, picking (BVH against brute force), culling, animation, file-format round trips
  and hostile input, gizmo math, physics determinism, springs.
- **GPU tests** in `relic-render` create a `GpuContext::headless()` and return early when no adapter
  exists, so runners without a GPU stay green. `tests/gpu_smoke.rs` renders complete frames and
  asserts on pixels.
- **Rune integration** is tested without a GPU through `App::headless_relic_runtime`, which pairs
  Rune's headless runtime with `RelicCompositor::step_headless`.
- **Visual changes** are checked with headless snapshots, at two timestamps when anything moves.
  See [examples/README.md](examples/README.md#headless-verification).
