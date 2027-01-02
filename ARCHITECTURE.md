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
    render["relic-render<br/>rune-gpu + rune-wgsl"]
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
| `relic-render` | `GpuContext`, `Renderer`, the render passes, `EffectComposer`, `EmbeddedViewport` and `ViewportPool`, and behind `compute` the GPU particle, cloth and froxel fog passes | request optional `wgpu::Features` by default, use storage buffers in the default build, use push constants, or call backend-specific APIs |
| `relic` | Re-exports and `prelude` | contain logic |
| `relic-rune` | The Rune bridge: `RelicCompositor`, `Scene3d` / `Canvas3d` elements, viewport slots, anchor pins | be depended on by the crates above |

`relic-rune` and `examples/rune-embed` are excluded from the root workspace, so the core crates
build on `rune-gpu` + `rune-wgsl` + `glam` with no `[patch.crates-io]` overrides. `examples/scenes` holds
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
against the camera `Frustum`, picks `Lod` tiers (by distance or projected screen height, with
optional dithered cross-fade), and groups what is left into sorted, hardware-instanced batches.
Boxes, spheres and planes share unit meshes scaled per instance; other parametric shapes batch per
parameter set; custom `MeshData` batches per `Arc`. Textures upload once per `Texture2D::content_id`
and can be capped with `TextureBudget`; morphed buffers update only when their generation changes;
`Renderer::warm_scene` pre-warms pipelines and assets ahead of the first frame, with
`Renderer::set_background_compilation` on compile threads while frames go on; and unused GPU
resources are evicted after a bounded horizon. `RenderStats` reports what each frame drew.

An `InstancedMesh` is one node and one batch whose instance buffer persists across frames. Its
`InstanceBvh` orders instances into spatial chunks, so the renderer uploads only the chunks written
since the last frame, culls whole chunks against the camera and each shadow view, and supports
per-instance LOD tiers; the same index answers `Scene::pick`. A `BatchedMesh` does this per
geometry, for several geometries under one material.

Offscreen views that are due are drawn before the main view, each as a complete frame that is never
read back:

- a `RenderTarget` films the scene, or a scene of its own, from another camera into a texture any
  material map can show;
- a `CubeCamera` captures a local environment for the meshes bound to it;
- a visible `Reflector` draws the scene mirrored in its plane into a mip pyramid it samples by
  roughness;
- a visible `Water` that asks for a planar reflection draws the scene mirrored in its plane.

A `RefreshPolicy` sets how often each is redrawn, and its GPU state is released when the view leaves
the scene or goes unused. Offscreen views shade without light culling, draw no mirrors, and draw
water as an opaque surface (see `Water`). A target sees itself as black and other targets as last
drawn, so targets that film each other trail by a frame instead of recursing.

The frame then records four phases:

1. **Shadows.** Up to `MAX_SHADOW_MAPS` tiles in one depth atlas: cascaded directional shadows with
   blended cascades, spot cones (with optional projected gobo textures), and six-face point-light
   shadows. Shadow casters are culled against each light's frustum, and alpha-cutout casters sample
   their albedo so perforated meshes cast exact shadows. A receiver past a map's far side is
   compared at the far plane, so recorded casters still shadow it; one in front or beside it is lit.
2. **Opaque depth pre-pass, color and sky.** Into the `OffscreenTarget` (4× MSAA by default;
   `Rgba16Float` when an `EffectComposer` follows, `Rgba8UnormSrgb` otherwise): a fragment-free
   depth pre-pass (`Renderer::set_depth_prepass`, on by default) writes purely opaque instanced and
   LOD depth (`Less`), after which solid opaque batches shade at `Equal` without `discard` or depth
   writes; alpha-cutout and dithered-LOD batches, VAT and skinned meshes, and opaque custom-shader
   meshes and lines follow with `LessEqual` depth writes, then the skybox from `Scene::environment`
   or a procedural Rayleigh/Mie `AtmosphereConfig` (whose matching IBL cubemap is cached per sun
   direction).
3. **Transmission and transparency.** If any visible mesh transmits light, the opaque result is
   resolved into a blurred mip pyramid, and refractive meshes sample it (Snell refraction with
   roughness-driven blur). Water in view needs only the full-resolution copy and a copy of the
   opaque depth; it draws first and writes depth. If some of it is to be seen through refractive
   meshes (`WaterSurface::behind_glass`) and one is in view, decals and water get a pass of their own
   and the result is copied once more, with the mips that the first copy then goes without, before
   the refractive meshes draw; mirrored and stereo views keep to one copy. Then, by render order and
   back to front: translucent meshes, sprites, lines, points and ribbons, and any custom draws the
   caller adds, such as Gaussian splats or GPU cloth and particles. The translucent instances of one
   mesh with levels of detail are sorted among themselves, nearest first if they write depth.
4. **Post-processing (optional).** `EffectComposer` takes the linear HDR frame through SSAO (full
   or half resolution, with optional multi-bounce coloring or Visibility-Bitmask SSGI via
   `SsaoConfig::with_vbgi`), bloom, exposure and tone mapping (ACES, AgX, PBR Neutral or Reinhard),
   FXAA, and selection outlines for `Scene::outlined_nodes`. Opt-in stages allocate nothing until
   enabled: contact shadows, screen-space Radiance Cascades dynamic GI (`RadianceCascadesConfig`,
   behind `compute`), energy-conserving screen-space reflections, sky-masked light shafts,
   compute froxel volumetric fog (`FroxelFogConfig`, behind `compute`), and depth of field rewrite
   the HDR color between SSAO and bloom; SMAA replaces FXAA; film grain and a vignette run in the
   tone-mapping pass. Light shafts and froxel fog read the shadow atlas for occluded beams. A
   project's own passes (see [Project hooks](#project-hooks)) run after depth of field and before
   TAA (`RenderPassStage::BeforeTaa`), or after TAA and before bloom (`BeforeBloom`).

#### Temporal anti-aliasing

With `TaaConfig` enabled, every phase above draws with a sub-pixel jitter on the projection
(`Camera::jitter`, a Halton(2, 3) sequence); culling, shadow fitting and the selection outline use
the unjittered camera. After the opaque pass, a velocity prepass redraws the opaque instanced
meshes that moved since the last frame with their current and previous placements. The resolve is
the last stage of the HDR chain: it runs after the stages that rewrite HDR color, so screen-space
effects are accumulated over the jitter like the scene, and before bloom and tone mapping, so it
averages linear radiance and bloom spreads the anti-aliased result. It reprojects the history by
depth and the camera's motion, or by the stamped velocity where it matches the depth, clips it to
the current 3×3 neighbourhood in YCoCg, and blends. The matrix that reprojects by depth is formed
in double precision, where the camera's distance from the origin cancels, so a view hundreds of
metres out lands on its history as precisely as one at the origin. TAA supersedes FXAA and SMAA;
MSAA still resolves underneath.

A still view converges after one pass through the sequence (at most `MAX_TAA_SETTLE_FRAMES` frames)
and then reports settled (`EffectComposer::taa_settling`), so a host can rest; unchanged redraws
keep the converged image. Scene and pre-resolve post changes are detected automatically at cost
proportional to scene entries (nothing while TAA is off): camera motion reprojects history, while
scene edits restart the running average and blend smoothly from the previous frame so restarts
never flash an aliased frame. History clipping tightens under motion or deforming meshes and widens
at rest so sub-pixel detail and HDR highlights keep their energy.

| Input | How TAA sees it |
| --- | --- |
| Camera placement and projection (field of view, aspect, clip planes, orthographic size) | motion: reprojected, history kept |
| A camera cut, resize, render scale, MSAA sample count, TAA toggle or sample count | history reset |
| Scene time, every light and its shadow settings, fog, background, clear color, ambient and hemisphere light, environment map (content id) and its settings, irradiance volume, box bevel, morph weights | compared by value |
| Meshes, skinned, VAT and LOD meshes: geometry, material, lightmap, custom shader, morph targets and weights, environment probe, shadow and culling flags | compared by value; shared buffers (custom geometry, skin data, geometry videos) by identity |
| The placement and visibility of every entry's node and of every skeleton joint | compared |
| Sprites, ribbons (polylines point by point), reflectors, water surfaces, the outlined nodes | compared by value |
| Line and point vertices | `Scene::primitives_revision`; their other settings by value |
| `InstancedMesh` and `BatchedMesh` instances | each one's version; their other settings by value |
| Textures added or replaced | content ids |
| `Scene::color_hook` values | compared by their bits, only if the renderer has a `ColorHook` |
| A `RenderPassHook` at `BeforeTaa` | adding, removing, switching with `active()` and `render_pass_mut` count as an edit; what a pass changes by itself does not |
| Render targets and cube cameras | settings, camera, the identity of a separate scene, refresh requests |
| Post settings before the resolve: ambient occlusion, contact shadows, Radiance Cascades, SSR, light shafts, depth of field, TAA's own | compared by value |
| Post settings after the resolve: bloom, tone mapping, exposure, outline, FXAA, SMAA, film grain, vignette | cannot affect what TAA accumulates |
| Custom draws and compute particles or cloth marked in the reactive mask (`reactive_draws` reporting motion) | the current frame where they are and were; the frame counts as an edit |
| Custom draws, splats, compute particles, other GPU-side writes, a separate render-target scene changed in place, `Renderer::ibl_cache_mut` | `EffectComposer::note_taa_content_changed` |

What blends or flows has no motion vectors either. The renderer marks it in a reactive mask, where it
is not hidden, and TAA keeps less history there: water by `WaterSurface::taa_reactivity`, translucent
meshes by their opacity. Two kinds of surface are marked only in part, so that they do not flicker
while something else moves:

- **Cutouts** and other opaque meshes that are not solid write depth, and TAA finds their history as it
  does for solid ones. Marked are only instances that moved, since what shows through their gaps does
  not move along, and what sways in the wind or morphs, which has no motion vectors.
- **Translucent meshes without depth writes** that are drawn as in the last frame show what is behind
  them, whose history TAA follows. They are marked where a mesh with motion vectors moved behind them,
  and as far as the moving eye parts them from what they show: not at all if they lie on it, in full
  from a quarter of a pixel a frame on. What moves behind them without motion vectors or a mark of its
  own is as it is without them. Where one was that is gone or changed is marked in the mask of the last
  frame, which TAA reads too. Those that write depth hide what is behind them from TAA; they, morphed
  meshes and the instances of `InstancedMesh` and `BatchedMesh` keep their full mark.

Custom draws carry no motion vectors, so TAA neither reprojects nor anti-aliases them unless the
app marks moving content in the reactive mask pass (`Renderer::encode_with_composer_and_reactive_draws`,
with `GpuParticleSystem::draw_taa_mask` / `GpuSpringCloth::draw_taa_mask`) or calls
`EffectComposer::note_taa_content_changed`. Hosts call `reset_taa_history` on cuts the camera check
cannot see, such as a scene switch; it starts every effect that accumulates over frames over, not
only TAA, so it matters with TAA off too.

#### Temporal upscaling

With `TaaConfig::upscale` and a render scale below `1` (`EffectComposer::set_render_scale`, or
`ViewportPool::set_render_scale` for its slots), the frame above runs at two resolutions:

| Internal (scaled) size | Output size |
| --- | --- |
| Every scene phase (opaque, sky, transmission, transparency, custom draws; shadow maps keep their own size), the velocity prepass, the reactive masks, SSAO (at half of it), contact shadows, SSR, light shafts, depth of field, the selection outline's mask, bloom's pyramid (from half of it) | The TAA resolve's output, history and restart backdrop; the composite (tone mapping, exposure, film grain, vignette); the selection outline's ring, a separate pass over the composite |

Bloom stays after the resolve so it spreads the anti-aliased image, sized from half the internal
resolution. Pixel-sized effects (outline thickness, constant-size points) stay in output pixels,
and custom draws use the scene's jittered camera (`EffectComposer::taa_jittered_camera` or the
viewport/frame accessors) so they align with the reconstructed scene.

The resolve reconstructs each output pixel from the 3×3 internal neighbourhood using a longer
jitter sequence, reprojecting history at output resolution and falling back to Catmull-Rom
upsampling on disocclusions or resets. Mesh materials apply a `log2(scale)` texture mip bias so
surfaces stay sharp at output resolution. Without TAA, `upscale` does nothing and a scaled pool
slot stretches bilinearly.

Up to `MAX_LIGHTS` lights apply per frame. Directional and spot lights are taken first so a shadow
caster is never the one dropped.

Point and spot lights are culled per cluster: the renderer bins each light's range sphere into
screen tiles and depth slices on the CPU and uploads a bit mask per cluster, and a fragment shades
only the lights in its cluster. The masks are conservative and the shader keeps its exact range
test, so culling never changes the image. Culling needs an `OffscreenTarget`; `Renderer::prepare` +
`draw` into your own pass shade unculled.

### Shading

Each instance carries its transform and material parameters. The fragment shader evaluates:

- **Direct light:** Cook-Torrance GGX with Turquin multi-scattering energy compensation
  (`Scene::multi_scattering_ggx`), specular anti-aliasing, an IOR-derived Fresnel term, optional
  wetness darkening/sheen (`with_wetness`), O(1) stochastic microfacet glints (`with_glints`), and
  the `PhysicalMaterial` lobes (clearcoat, cloth sheen, anisotropy, thin-film iridescence), each
  skipped when zero. `RectAreaLight` panels are integrated with linearly transformed cosines and
  cast no shadows.
- **Transmission:** refracted scene color, absorbed along `thickness` by the material's volume
  attenuation.
- **Translucency:** a thin surface that opts in passes part of the diffuse light of directional,
  point and spot lights and of the ambient light to its far side, looking the shadow up from
  the side the light is on.
- **Image-based light:** a split-sum BRDF lookup with prefiltered specular and diffuse irradiance
  cubemaps from `IblCache` (from `Scene::environment` or `AtmosphereConfig`), and an analytic
  hemisphere and softbox model when neither is set.
- **Baked light:** the mesh's `Lightmap`, or without one the scene's `IrradianceVolume`, a grid of
  ambient-cube probes stored in a 2D atlas. A lightmap with a direction texture scales its light
  by the half-Lambert ratio of the normal-mapped to the unmapped normal toward the baked
  direction, so normal maps keep their relief. Fog, sprites, points and particles that opt in take
  the volume's light averaged over all directions.
- **Maps:** sRGB albedo and emissive; linear roughness, ambient occlusion and tangent-space normals.
  Opt-in zero-LUT hex-tiling (`with_hex_tiling`) breaks periodic UV repetition. A material with a
  detail map or parallax uses a dedicated shader variant that marches the normal map's alpha height
  and blends packed detail albedo and normals over the base.
- **Cutouts:** fragments below a material's alpha cutoff are discarded, with optional
  coverage-preserving mip scaling (`with_cutout_mip_coverage`) so distant foliage does not thin out.
  A material that opts in writes sharpened alpha as multisample coverage instead, so the resolve
  anti-aliases the edge.
- **Shadows:** IGN-rotated 3×3 hardware PCF across every shadow slot, plus optional spot gobos.
- **Output:** raw linear HDR when a composer follows, otherwise built-in AgX tone mapping, then
  distance fog.

### Project hooks

A look that only one project needs stays out of the engine and comes in through one of two hooks.
Without them every shader module, layout and buffer is the same as if they did not exist.

- **`ColorHook`** is WGSL that recolours everything a `Renderer` draws, from its linear colour and
  world position. The code belongs to the renderer (`Renderer::set_color_hook`), up to 32 `vec4`s of
  values to the scene (`Scene::set_color_hook_values`), and one without the other does nothing. The
  engine's shaders carry comment markers: `shader_module::create` drops the `//@hook:` lines when
  there is no hook, and otherwise activates them and appends the project's code and its uniform
  block (`@binding(15)` of group 0, or a group of its own in caller-drawn passes). Custom shaders
  get a wrapper around `fs_main`. Setting other code rebuilds the passes; new values only write the
  block. Caller-drawn passes (`SplatPass`, `GpuParticleSystem`, `GpuSpringCloth`) take the hook with
  `set_color_hook(renderer.color_hook_binding())`, and again whenever it changes.
- **`RenderPassHook`** is a full-screen pass of the project in the HDR chain, with colour and depth
  to read, added with `add_render_pass` on an `EffectComposer` or `EmbeddedViewport`. It runs only
  where a composer runs: not in direct output, multiview or a viewport's frames that show both
  eyes.

`Renderer::warm_scene` warms what a hook changes in the renderer's own passes, from the hook alone,
so a scene may get its values later. `EmbeddedViewport::warm_scene` also warms its composer. An
`EffectComposer` or `StereoComposer` of your own needs
`set_color_hook(renderer.color_hook_binding())` and then `warm_pipelines`.

Known gaps of the colour hook: light shafts, lens flares, froxel fog, rain, selection outlines, the
light spread by VBGI, Radiance Cascades and subsurface scattering, and `Scene::clear_color` keep
their colour; pictures of cube cameras and render targets are recoloured twice, when taken and when
shown; a `RefreshPolicy::Once` view is not redrawn for new values, and values of a scene inside a
render target are not noticed by TAA. A scene without values costs one comparison per call while a
hook is installed.

### Embedding

`EmbeddedViewport` owns a `Renderer`, an auto-resizing `OffscreenTarget` and a `BlitPass`:
`encode_frame` renders the scene and `blit` draws it into a pass the host already has open, with no
pixel readback. `ViewportPool` manages one per slot for multi-viewport hosts. `relic-rune` drives
that pool from Rune's compositor, and its `Compositor::animating()` returns `false` once springs,
inertia, `cx.time()` readers, simulations and temporal anti-aliasing settle, so an idle app draws
nothing.

## Physics and compute

`PhysicsWorld` steps rigid bodies in fixed sub-steps: sweep-and-prune broadphase, contact manifolds
for sphere, box, capsule and BVH-backed triangle-mesh shapes, a warm-started Projected Gauss-Seidel
velocity solver with Baumgarte position correction, distance and hinge joints, and island sleeping.
Contacts are detected in full at the start of a step; later sub-steps detect them again only for
bodies about to move more than a centimetre from where they were last detected
(`ContactRefresh`).
The same inputs give bit-identical results. Queries (`raycast`, `sweep_sphere`, `move_character`,
`sample_vehicle_wheel`) read the world, and `sync_to_scene` writes poses back to a `Scene`.

The `compute` feature adds `GpuParticleSystem`, `GpuSpringCloth`, opt-in froxel volumetric fog
(`FroxelFogConfig`), and opt-in screen-space Radiance Cascades dynamic GI
(`RadianceCascadesConfig`). All run in baseline WebGPU compute shaders with no CPU readback and no
optional `wgpu::Features`, and `supports_compute` lets a caller fall back at runtime.

## Testing

- **CPU logic** is unit tested in `relic-core`, `relic-physics` and `relic-image` and runs anywhere:
  scene hierarchy, picking (BVH against brute force), culling, animation, file-format round trips
  and hostile input, gizmo math, physics determinism, springs.
- **GPU tests** in `relic-render` create a `GpuContext::headless()` and return early when no adapter
  exists, so runners without a GPU stay green. `tests/gpu_smoke.rs` renders complete frames and
  asserts on pixels. CI's GPU jobs run them on lavapipe, a software Vulkan adapter, through
  `scripts/test-isolated.sh`; the few that need a real GPU are listed with reasons in
  `scripts/lavapipe-exceptions.txt`. `RELIC_REQUIRE_GPU=1` makes `tests/gpu_required.rs` fail
  where the others would skip.
- **Rune integration** is tested without a GPU through `App::headless_relic_runtime`, which pairs
  Rune's headless runtime with `RelicCompositor::step_headless`.
- **Visual changes** are checked with headless snapshots, at two timestamps when anything moves.
  See [examples/README.md](examples/README.md#headless-verification).
