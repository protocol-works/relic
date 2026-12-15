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

An `InstancedMesh` is one node and one batch whose instance buffer persists across frames. Its
`InstanceBvh` orders instances into spatial chunks, so the renderer uploads only the chunks written
since the last frame and culls whole chunks against the camera and each shadow view; the same index
answers `Scene::pick`. A `BatchedMesh` does this per geometry, for several geometries under one
material.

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
   blended cascades, spot cones, and six-face point-light shadows. Alpha-cutout casters sample
   their albedo so perforated meshes cast exact shadows. A receiver past a map's far side is
   compared at the far plane, so the casters the map recorded still shadow it; one in front of the
   map or beside it is lit.
2. **Opaque and sky.** Into the `OffscreenTarget` (4× MSAA by default; `Rgba16Float` when an
   `EffectComposer` follows, `Rgba8UnormSrgb` otherwise): PBR and cutout batches, skinned meshes,
   opaque custom-shader meshes and lines, then the skybox from the prefiltered environment cubemap.
3. **Transmission and transparency.** If any visible mesh transmits light, the opaque result is
   resolved into a blurred mip pyramid, and refractive meshes sample it (Snell refraction with
   roughness-driven blur). Water in view needs only the full-resolution copy and a copy of the
   opaque depth; it draws first and writes depth. Then, back to front: translucent meshes, sprites, lines, points and
   ribbons, and any custom draws the caller adds, such as Gaussian splats or GPU cloth and
   particles.
4. **Post-processing (optional).** `EffectComposer` takes the linear HDR frame through SSAO, bloom,
   exposure and tone mapping (ACES, AgX or Reinhard), FXAA, and selection outlines for
   `Scene::outlined_nodes`. Opt-in stages allocate nothing until enabled: contact shadows,
   screen-space reflections, light shafts and depth of field rewrite the HDR color between SSAO and
   bloom, in that order; SMAA replaces FXAA; film grain and a vignette are part of the tone-mapping
   pass. Light shafts read the shadow atlas, so they need a light that casts a shadow.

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

A still view converges after one pass through the sequence (after an edit, the frame that ends
it and one more pass, at most `MAX_TAA_SETTLE_FRAMES` frames) and then reports itself settled
(`EffectComposer::taa_settling`), so a host can rest; a later redraw in which nothing changed
keeps the converged image as it is. Every frame is compared with the last, independently of the
camera, at a cost that grows with the number of scene entries rather than vertices (ribbon
polylines, short and rebuilt every frame, are compared point by point), and nothing while TAA
is off. Camera motion reopens accumulation and the history follows it. Any other change
reopens it too and, once a frame passes without one, starts the running average over, so at rest
nothing of what came before survives; while the fresh pass accumulates, the image shown fades
into it from the one shown when it began, with the fresh share growing with its samples, so a
restart never shows one raw aliased frame (a camera cut, resize or explicit reset starts over
outright); meshes that move are kept sharp by the velocity prepass
meanwhile, but their shadows, reflections and what they uncover are not reprojected. History is
clipped as tightly as under motion while anything changes, and while skinned or VAT meshes are
present; with everything still, the clip widens and drops its firefly weighting, so detail
thinner than a pixel and HDR highlights keep their accumulated coverage and energy.

| Input | How TAA sees it |
| --- | --- |
| Camera placement and projection (field of view, aspect, clip planes, orthographic size) | motion: reprojected, history kept |
| A camera cut, resize, render scale, MSAA sample count, TAA toggle or sample count | history reset |
| Scene time, every light and its shadow settings, fog, background, ambient and hemisphere light, environment map (content id) and its settings, irradiance volume, box bevel, morph weights | compared by value |
| Meshes, skinned, VAT and LOD meshes: geometry, material, lightmap, custom shader, morph targets and weights, environment probe, shadow and culling flags | compared by value; shared buffers (custom geometry, skin data, geometry videos) by identity |
| The placement and visibility of every entry's node and of every skeleton joint | compared |
| Sprites, ribbons (polylines point by point), reflectors, water surfaces, the outlined nodes | compared by value |
| Line and point vertices | `Scene::primitives_revision`; their other settings by value |
| `InstancedMesh` and `BatchedMesh` instances | each one's version; their other settings by value |
| Textures added or replaced | content ids |
| Render targets and cube cameras | settings, camera, the identity of a separate scene, refresh requests |
| Post settings before the resolve: ambient occlusion, contact shadows, SSR, light shafts, depth of field, TAA's own | compared by value |
| Post settings after the resolve: bloom, tone mapping, exposure, outline, FXAA, SMAA, film grain, vignette | cannot affect what TAA accumulates |
| Custom draws and compute particles or cloth marked in the reactive mask (`reactive_draws` reporting motion) | the current frame where they are and were; the frame counts as an edit |
| Custom draws, splats, compute particles, other GPU-side writes, a separate render-target scene changed in place, `Renderer::ibl_cache_mut` | `EffectComposer::note_taa_content_changed` |

Custom draws carry no motion vectors and are drawn with the unjittered camera the app passes, so
TAA neither reprojects nor anti-aliases them. While TAA is on,
`Renderer::encode_with_composer_and_reactive_draws` opens a reactive mask pass after the scene
pass: a single-sample `TAA_REACTIVE_MASK_FORMAT` target with no depth, cleared each frame, into
which the app redraws what moved (`GpuParticleSystem::draw_taa_mask`,
`GpuSpringCloth::draw_taa_mask`, or its own pipeline writing coverage to red). Its closure reports
whether it marked moving content; if so, the resolve weights the current frame by the mask of this
frame and of the last, so the pixels the content covers now and the ones it just left show no old
copy, and the frame counts as an edit, so TAA keeps settling while the content moves and rests
once a frame reports none. The mask is not depth tested, so content behind geometry marks the
pixels in front of it too, which only costs them accumulation while it moves. The mask pass and
its closure are skipped while TAA is off, and the two masks are allocated and freed with TAA's
other targets. An app that draws without marking or noting gets trails on moving custom draws
until the next edit or camera motion.

Hosts reset the history themselves on cuts the camera check cannot see, such as a scene switch.
The image a restart fades from is kept in one more HDR texture, allocated on the first restart
and freed with TAA's other targets, so a view that converges and stays still never holds it.
The field-by-field comparisons live in `relic-core` as `#[doc(hidden)] pub` items
(`draws_like`, `copy_from`, `draw_settings`, `InstanceDraw`); they are renderer-internal and
not covered by semver.

#### Temporal upscaling

With `TaaConfig::upscale` and a render scale below `1` (`EffectComposer::set_render_scale`, or
`ViewportPool::set_render_scale` for its slots), the frame above runs at two resolutions:

| Internal (scaled) size | Output size |
| --- | --- |
| Every scene phase (opaque, sky, transmission, transparency, custom draws; shadow maps keep their own size), the velocity prepass, the reactive masks, SSAO (at half of it), contact shadows, SSR, light shafts, depth of field, the selection outline's mask, bloom's pyramid (from half of it) | The TAA resolve's output, history and restart backdrop; the composite (tone mapping, exposure, film grain, vignette); the selection outline's ring, a separate pass over the composite |

Bloom stays after the resolve, so it spreads the stable, anti-aliased image and a frame held at
rest keeps its glow; before it, it would flicker with the jitter, and redraws at rest would
change it. Its pyramid, though, keeps only the levels no larger than half the internal size,
as when the scene renders at that size without upscaling. Its first level is filtered straight
from the output, each texel the mean of the full pyramid's first-level texels it covers, and the
composite weighs it as heavily as the levels left out and itself together, so bloom keeps its
brightness and reach and only its tightest glow softens.

Sizes given in pixels stay in output pixels: the outline ring measures its thickness in output
pixels from the smaller mask, and constant-size points take the output's size as their viewport.
The resolve reads the reactive masks at the internal pixel that shows each output pixel's
centre. Custom draws given the unjittered camera land up to half an internal pixel off where
the resolve places the scene, so they draw with the scene's jittered camera
(`EffectComposer::taa_jittered_camera` after `ensure_output_size`, or the
`EmbeddedViewport`, `ViewportPool` slot and `RelicFrame` accessors, which size the composer for
the frame first); `demo` and `rune-embed` draw their GPU particles and cloth that way.

The resolve reconstructs each output pixel from the 3×3 internal pixels around it. Every
internal pixel is one sample of the scene at a position the jitter makes known, weighted by a
smooth bump one output pixel wide around the output pixel's centre; the history keeps the
weighted running mean and the weight gathered, which is capped at a pass's worth at rest and
at what the motion feedback allows while the pixel moves, so frames enter at the rate they do
without upscaling. The jitter sequence is lengthened by the inverse of the pixel ratio (a 50%
scale runs four times the samples) so that every output pixel is covered. History is
reprojected at the output resolution with the motion of the closest internal pixel, and
clipped to the internal neighbourhood while anything changes; at rest it is not clipped, since
detail thinner than an internal pixel is absent from the neighbourhood in most frames. Where
there is no history (a reset, or reprojection from off screen), the pixel starts from a
Catmull-Rom upsample of the current frame, which the samples replace. While anything moves or
changes, a pixel that moves or whose history the clip discarded also takes that upsample for
the part of a frame's average weight its own samples lack: a frame's samples miss some output
pixels, and those would otherwise keep their history while their neighbours jump to the new
frame, stepping moving edges on the internal grid. Mesh materials (standard,
skinned, VAT) sample their textures with a mip bias of `log2(scale)` (a uniform, `0` unless the
main view upscales; the detail and parallax variant scales its explicit gradients), so textures
resolve as sharply as at the output resolution; sprites, points, water and lightmaps are not
biased. Settling, the change detection above and restarts are unchanged; a
new render scale or output size resets the history.

An upscaling `ViewportPool` slot renders into a target of its laid-out size and blits it 1:1.
Without TAA, `upscale` does nothing: the composer renders at the output size, and a pool slot
renders at its scaled size and the blit stretches it bilinearly, as without upscaling.

Up to `MAX_LIGHTS` lights apply per frame. Directional and spot lights are taken first so a shadow
caster is never the one dropped.

Point and spot lights are culled per cluster: the renderer bins each light's range sphere into
screen tiles and depth slices on the CPU and uploads a bit mask per cluster, and a fragment shades
only the lights in its cluster. The masks are conservative and the shader keeps its exact range
test, so culling never changes the image. Culling needs an `OffscreenTarget`; `Renderer::prepare` +
`draw` into your own pass shade unculled.

### Shading

Each instance carries its transform and material parameters. The fragment shader evaluates:

- **Direct light:** Cook-Torrance GGX with an IOR-derived Fresnel term, plus the `PhysicalMaterial`
  lobes (clearcoat, cloth sheen, anisotropy, thin-film iridescence), each skipped when its factor
  is zero. `RectAreaLight` panels are integrated with linearly transformed cosines and cast no
  shadows.
- **Transmission:** refracted scene color, absorbed along `thickness` by the material's volume
  attenuation.
- **Translucency:** a thin surface that opts in passes part of the diffuse light of directional,
  point and spot lights and of the ambient light to its far side, looking the shadow up from
  the side the light is on.
- **Image-based light:** a split-sum BRDF lookup with prefiltered specular and diffuse irradiance
  cubemaps from `IblCache` when `Scene::environment` is set, and an analytic hemisphere and softbox
  model when it is not.
- **Baked light:** the mesh's `Lightmap`, or without one the scene's `IrradianceVolume`, a grid of
  ambient-cube probes stored in a 2D atlas. A lightmap with a direction texture scales its light
  by the half-Lambert ratio of the normal-mapped to the unmapped normal toward the baked
  direction, so normal maps keep their relief. Fog, sprites, points and particles that opt in take
  the volume's light averaged over all directions.
- **Maps:** sRGB albedo and emissive; linear roughness, ambient occlusion and tangent-space normals.
  A material with a detail map or parallax draws with a shader variant that first marches the
  height in the normal map's alpha, then reads every map at the shifted UV and lays the packed
  detail albedo and normal over the base. It binds the detail texture and parameters as its own
  `@group(2)`, so every other pipeline's material layout keeps its texture count.
- **Cutouts:** fragments below a material's alpha cutoff are discarded. A material that opts in
  writes the alpha, sharpened to one pixel around the cutoff, as multisample coverage instead,
  so the resolve anti-aliases the edge.
- **Shadows:** 3×3 hardware PCF across every shadow slot.
- **Output:** raw linear HDR when a composer follows, otherwise a built-in filmic rolloff, then
  distance fog.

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
