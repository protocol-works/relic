# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Features — Wave 24: Nanite-Lite Meshlet DAG LOD, 3D Froxel Volumetric Fog & Per-Object TAA Motion Vectors (`relic-core`, `relic-render`, `relic`, `relic-rune`, `examples/scenes`, `examples/rune-embed`)

- **Nanite-Lite Meshlet Clustering, QEM Continuous DAG LOD & GPU Two-Phase Hi-Z / Cone Cluster Culling (opt-in `--features meshlets`, default OFF, `0 KB` default WASM bloat):**
  - Added spatial KD-median + greedy frontier meshlet clustering (`<= 64` verts / `<= 124` tris, Forsyth vertex-cache ordering, Ritter tight spheres, conservative normal cones) and a bottom-up boundary-locked `f64` Garland–Heckbert QEM continuous simplification DAG (`build_meshlet_dag[_indexed]`, `MeshletDag`, `MeshletMesh`, `select_dag_cut`) with strictly monotonic `parent_error > lod_error` guaranteeing crack-free per-cluster LOD cuts.
  - Added `MeshletPass` (`crates/relic-render/src/meshlet/`) with `@invariant` depth prepass, shadow-atlas casting, full 128-light PBR, `ColorHook`, `warm_hook`, and two-phase GPU compute cluster culling (`cs_cull_clusters` + `cs_pack_indices` → `draw_indexed_indirect` under `--features compute`, with CPU fallback when `!supports_compute`; `wgpu::Features::empty()` + `Limits::downlevel_defaults()`).
  - Added `meshlet-lod` (`"Meshlet DAG LOD"`) showcase scene (`1,062,912` source triangles / `44,500` DAG clusters reduced 62.5% before Hi-Z at `1.5 px` error in 39 draws).
- **3D Froxel Volumetric Fog & Local-Light Volumetrics (opt-in `--features volumetric-fog`, default OFF, `0 KB` default WASM bloat):**
  - Added `VolumetricFogConfig` and local world-space `FogVolume` (box & sphere volumes) on `Scene`, plus `FroxelFogPass` (`160×90×64` frustum-aligned 3D volume: compute `inject` with CSM sunbeams + point/spot Henyey-Greenstein scattering + local volumes → `temporal` reprojection → Beer-Lambert `integrate` → premultiplied fullscreen `composite`, **`0.629 ms` median** @ `1600×900` on M5 Metal; analytical fallback when `!supports_compute`).
  - Added `froxel-fog` (`"Volumetric Fog"`) showcase scene in `rune-embed`.
- **Per-Object Motion Vectors & Reactive Mask for Zero-Ghosting TAA / TAAU (`crates/relic-render/src/motion*`, `post/taa*`):**
  - Added previous-frame world/instance/skeletal (LBS & DQS) transform tracking, lazy `1× Rg16Float` velocity + `Depth32Float` prepass (`0.000 ms` on still scenes), depth-tested `1× R8Unorm` reactive mask (water, glass, particles, splats, cutouts), and closest-depth `3×3` velocity dilation + disocclusion rejection in `f32`/`f16` TAA & TAAU resolve (**-87.6%** native TAA / **-54.9%** 50% TAAU / **-93.4%** instanced / **-82.8%** skinned trailing-wake ghosting RMSE).

### Performance — Wave 22: GPU Frame-Time Optimization across VAT, Cloth/Particles/Points, PostFX & Core PBR/POM (`relic-render`)

- **VAT GPU Specialization, Strip-Tiled `Uint16` Carriers & Bicubic ALU (`crates/relic-render/src/vat*`, `renderer/vat_encode.rs`):**
  - Added automatic `VatFragmentProfile` specialization (`LeanUntextured`, `LeanTexturedSolid`/`LeanTextured`, `FullPhysicalSolid`/`FullPhysical`, omitting `discard` for Apple TBDR Early-Z on solid draws), vertical 8-quad `Uint16` strip-tiled carrier grids, and hoisted/unrolled Catmull-Rom dequantization (`24 VAT sheets` `scene` GPU pass `6.61 → 2.49 ms`, **-62.4% / 2.66× faster**; full frame **-27.8%**, `PSNR >= 60 dB`).
- **GPU Particles, Cloth PBD/Draw, Points & Lines (`crates/relic-render/src/compute/{particles*,cloth*,colliders*}.rs`, `points.rs`, `line.rs`):**
  - Switched `GpuParticleSystem` billboards to 3-vertex circumscribing equilateral triangles (`-25%` VS invocations, `-50%` primitives, zero index buffer) + opt-in `f16` fragment math (`1.05M particles + cloth` **-5.4% med / -17.7% p90**).
  - Added squared-distance early-out + `inverseSqrt` across `cloth:pbd` (`-29.0% med / -44.1% p90`), exact integer-knot (`5` vs `16` loads) + branchless interior cell + `f16` fragment shader in `cloth:draw` (`subdiv=1/2/4` **-22.5% to -29.3%**), and lean vertex-fog `POINTS_DISC_LEAN_WGSL` + `f16` line/point variants (`250k PointsPass` **-9.1%**).
- **PostFX GPU Bandwidth & Shader Tightening (`crates/relic-render/src/post/**`):**
  - Switched FXAA 3.11 contrast early-out to `textureLoad` + 2 `textureGather` ops (**-21.0%** at 1440p, `-19.1%` at 67%), restructured wide `n=2` bloom prefilter into top/bottom strips (`91 → 28` live scalars, **-6.8%**), added TAA upscaling unbounded fast path, vectorized SGSR+RCAS Lanczos2, and switched SSAO bilateral blur to `exp2` (**-5.9%**).
- **Core PBR Direct BRDF, POM March, CSM Bias & Light-Cluster Loops (`crates/relic-render/src/mesh/**`, `light_clusters/**`):**
  - Applied analytical `(n·v)(n·l)` visibility cancellation + half-vector elimination in `f32` point-light BRDFs, unified culled/unculled cluster bitmask loops (~50% smaller `fs_main` light-loop footprint, `128 lights` `scene opaque` **-3.8%**), and precomputed per-pixel `pom_lod` with `textureSampleLevel` inside `parallax_march` (`11b. Floor + wall detail + POM` **-7.6%**, isolated detail+POM overhead **-27.6%**).

### Performance & Architecture — Wave 21: Physics Joints & 6k-Body Scaling, 3.58× Faster `1M SplatPass` CPU Sort & 50k-Mesh Cull/Opaque Tightening (`relic-physics`, `relic-render`, `relic-core`)

- **Physics Joints, 6k-Body Scaling & `collide.rs` Split (`crates/relic-physics/src/{joints*,solver,world*,broadphase,collide*}.rs`):**
  - Precomputed SIMD `Mat3A`/`Vec3A` joint Jacobians reusing `SolverMass`, added out-of-line `PreparedTwist`, `O(J)` dependency-preserving topological wave scheduling (bit-exact with creation order), and flat `PreparedPositionJoint` direct 3×3 cofactor solves (`5f. 1,400 joints in 100 chains`: `3.76 → 2.10 ms/step`, **-44.0% / 1.79× faster**).
  - Added `StaticBroadphaseCache` (sorted wide-split static SoA swept in `O(dynamic)` setup) and persistent static solver slots skipping all static bodies in steady state (`5d. 50 awake among 5,000 statics`: `821 → 87 µs/step`, **-89.4% / 9.4× faster**; `5e. 1,000 awake over 5,000 props`: `1,697 → 970 µs/step`, **-42.8% / 1.75× faster**, 100% bit-exact).
  - Split `collide.rs` (`1,516 → 571` lines) into `collide/{primitives,box_box,trimesh}.rs` (all `< 800` lines, removing the last library crate from `file-size-exceptions.txt`).
- **`1M SplatPass` CPU Re-Sort & `splat.rs` Decomposition (`crates/relic-render/src/splat*`):**
  - Switched CPU splat data to SoA with 4-wide `Vec4` SIMD projection, per-plane AABB `clip_mask`, fused 2-pass 10+12-bit LSD radix sort, and bit-exact native `std::thread::scope` parallel bucketing (`7. 1M SplatPass CPU re-sort + upload`: `5.98 → 1.67 ms/sort`, **-72.1% / 3.58× faster**), while decomposing `splat.rs` (`1,110 → 717` lines).
- **Top-CC Decomposition & 50k-Mesh Opaque/Cull Optimization (`crates/relic-render/src/renderer/{cull/cache,opaque}.rs`, `crates/relic-core/src/{environment,world/occlusion,font*}.rs`):**
  - Slashed cyclomatic complexity across `sync_and_cull_mesh_cache` (`64 → 20`), `assign_and_sort_opaque_draws` (`59 → 13`), `parse_hdr` (`63 → 9`), `is_anchor_occluded` (`62 → 8`), `parse_cmap` (`61 → 12`), and `Font::from_bytes` (`57 → 23`).
  - Cached `mat_slot` key prefixes, eliminated 17.5k/frame random `graph_worlds` cache misses for origin-centered geometries, and accumulated `OpaqueRun` bounds in registers (`50k mesh nodes, every prop`: **-16.1% frame / -35.5% sort**), plus added a branchless 256-entry `RGBE_SCALE_LUT` and planar RLE `slice::fill` in `parse_hdr`.

### Performance & Architecture — Wave 20: Complexity Reduction & Hot-Path Optimization (`relic-core`, `relic-render`, `relic-character`, `relic-anim`, `relic-rune`)

- **Core Assets & Animation (`crates/relic-core/src/assets/**`, `animation.rs`):**
  - Split the 5,106-line `assets.rs` into 11 cohesive submodules (all `< 800` non-test lines, removing `assets.rs` from `file-size-exceptions.txt`) and decomposed `decode_gltf_root` (CC `280 → 14`), `serialize_parts` (`81 → 1`), and `instantiate_animated_into` (`57 → 3`).
  - Replaced `O(N²)` generation-collision `blend_entries` linear lookup in `AnimationMixer::update` with an `O(1)` reusable scratch map (`-81.9%`, `5.51×` faster on 500 colliding nodes; `-11.5%` on 500 live nodes), streamed `GlbBuilder::build` directly into the binary chunk (`-39.6%`), removed per-line allocations in `parse_obj` (`-15.4%`), and switched `parse_glb` binary chunks to zero-copy `Cow::Borrowed`.
- **Renderer Orchestration & PostFX (`crates/relic-render/src/renderer/**`, `post/{warm,chain/**}`, `shader_pass/multiview.rs`):**
  - Decomposed `warm_scene_inner` (CC `172 → 4`), `prepare_for_mode` (`145 → 12`, dropping `renderer.rs` from `2,175` to `1,155` lines and removing it from `file-size-exceptions.txt`), `populate_shadow_draws_and_cache` (`118 → 6`), `finalize_stats` (`88 → 3`), `build_lighting_with_shadow_camera` (`78 → 2`), `post/warm.rs::warm_pipelines_inner` (`132 → 4`), and `post/chain.rs::prepare_hdr_chain` (`74 → 9`, splitting `chain/{hdr,ldr}.rs` all `< 800` lines).
  - Replaced linear scans in `SurfaceDetailCache::slot` / `LightmapCache::slot` with a hybrid inline/hash `SlotTable<T>`, flipped `build_shadow_draw_lists` from `O(S·N)` to a single `O(N)` pass scattering by `slot_mask`, and eliminated 4 per-frame clones in `prepare_hdr_chain`.
- **Character, Animation & Rune Compositor (`crates/relic-character/**`, `crates/relic-anim/**`, `crates/relic-rune/src/compositor/**`):**
  - Decomposed `compute_geodesic_skin_weights` (CC `66 → 5`), `step_multileg_creature` (`58 → 3`), `match_bone_score` (`59 → 6`, zero-alloc stack tokens), and `reconcile_mounted_slots` (`77 → 3`, splitting `compositor.rs` `1,433 → 429` lines across 4 `< 800`-line modules).
  - Precomputed quantized axial Dijkstra step costs, hoisted cloth/sheet scratch buffers + compact `SkinPin`, vectorized 4-wide SDF skin-openness queries (`bench_character` humanoid `-6.8%`, `paint skin -9.8%`, `garments -9.0%`), and replaced `O(C²)` clip dedup + `O(C)` lookup in `EntryTable` with sort+dedup + `binary_search_by_key` (`BestMatch` table build `-29.2%`).

### Fixed — Browser Studio in Safari (`relic-core`, `relic-physics`)

- Browser builds no longer contain relaxed SIMD instructions, which made Safari reject the whole
  module. They came from a default feature of `pulp` and were never used at runtime.
  `scripts/web-build.sh` now fails if such instructions get back in.

### Fixed — Removing Bodies in Flight (`relic-physics`)

- `PhysicsWorld::remove_body` forgets how fast the body was moving. Its empty slot used to make every
  later substep look for contacts again until a new body took the slot, which slowed the world down
  and let it drift from a clone of itself.

### Performance — Wave 19: Light Shafts & SSAO (`relic-render`)

- **Light shafts of spot lights** march only the samples that can lie inside the cone and range, and
  step the shadow coordinates along the ray instead of projecting every sample.
- **SSAO** projects its samples with sums of precomputed axes and rebuilds positions with fewer
  operations. This speeds up the default `f32` trace, not the `f16` or bent-normal variants. Both
  passes draw the same picture up to rounding.

### Changed — Lighting Fidelity: Sun Shadows, Environment Light & Terrain Slopes (`relic-render`)

- **Cascaded sun shadows** start where objects touch the ground: the depth bias follows the texel
  size of each cascade instead of being fixed. Soft suns keep a larger bias and gain little.
  Cascade edges move by whole texels with 5 to 9 shadow maps too.
- **Environment light** no longer applies the Fresnel term twice, which made a default dielectric
  return up to 14% more light than it receives. A clearcoat now takes from the layer below exactly
  what it reflects itself. The base layer and the clearcoat no longer add light; sheen still adds
  its own on top. Scenes lit by an environment look slightly darker, mostly on floors and at
  grazing angles.
- **Environment maps and reflection probes** are averaged down by solid angle before filtering, and
  rough reflections and diffuse light read those averages. Small bright lamps no longer speckle or
  vanish, and keep their light to within about 15%, also at the poles of a map, at cube corners and
  in probes whose size is not a power of two. At the roughest level a single small lamp can still
  be further off.
- **Terrain slopes** are stored in half floats, which removes steps in the shading of gentle hills
  for 6 instead of 4 bytes per height sample.

### Performance — Wave 19: Resting Worlds, Wide Colliders, Joints & Motion Search (`relic-physics`, `relic-anim`)

- `PhysicsWorld::step` returns at once while every dynamic body sleeps, no body is kinematic and
  nothing was edited. `sync_to_scene` leaves nodes alone that already hold their body's pose, so a
  resting world no longer invalidates the scene's world matrices.
- Very wide sleeping or static colliders, such as floors, are swept as a list of their own in the
  broadphase, so they no longer pair every body with every prop.
- Joints are prepared once per substep instead of in every solver iteration.
- Motion matching skips blocks of frames by their feature bounds, and `frame_at` finds its clip
  by binary search. All results are bit-identical.
- `bench_engine` has physics rows for these cases (`--physics-only`, `--row=<label>`).

### Performance — Wave 19: Keyed Meshes, Bakes, Font Atlases & Heightfields (`relic-core`)

- Re-stating an unchanged shared custom mesh in a keyed scene no longer reads its vertices, so the
  cost is the same for any mesh size. A mesh that holds NaN now equals itself, though not a copy.
- `bake_lightmaps` builds the hierarchies of dense occluder meshes on all cores, and
  `generate_lightmap_uvs` cuts each mesh into charts once instead of once per tried density.
- `SdfFontAtlas` and `HeightField::procedural` run on all cores with identical results.
- `bench_core` has rows for these cases and can run selected rows only.

### Performance — Wave 18: Characters, Splats & Still Scenes (`relic-character`, `relic-render`)

- **`build_humanoid`:** builds faster with bit-identical meshes and textures. Brush strokes are
  indexed, SDF grids are evaluated four points at a time and skip parts that cannot matter, skin
  weights run in parallel, and hair, skin and garments no longer repeat work per texel. The hair
  texture is built once and shared by all characters.
- **`SplatPass`:** with multisampling, splats blend a zero outside their edge instead of discarding,
  which was slow on tile-based GPUs. A colour hook that exceeds the half-float range is clamped.
- **Still scenes:** while neither the camera nor the meshes change, `Renderer` carries the prepared
  opaque draws over to the next frame, also through TAA (`RenderStats::reused_instances`).
  `bytes_uploaded` counts the bytes written instead of those resident, and changing only
  `receive_shadow` of a mesh takes effect.
- **Benchmarks:** `bench_engine` prints GPU passes and CPU phases per scene (`--scenes-only`,
  `--scene=<label>`, `--splats-only`), and `bench_character` prints build phases and checksums.
  Added `build_humanoid_timed`.

### Performance — Wave 17: Physics CPU/GPU, Splat/Points/Probe Heavyweights & Core `f16` Shaders (`relic-physics`, `relic-render`)

- **`relic-physics` CPU Solver, Narrowphase & SIMD Broadphase (`solver.rs`, `world.rs`, `collide.rs`, `collide/trimesh.rs`, `bvh.rs`, `broadphase.rs`):**
  - Replaced `Vec3A` dot chains with 16-byte-aligned `Vec4` (`w = 0.0`) paired loads in PGS velocity solver (`-26% to -34%`), added L1-resident `SolverPosBody` + `clean_epoch_sum` watermarks in the position solver (`-44% to -56%`), pre-normalized body quaternions + Gottschalk unnormalized SAT bounds + `TriPrecomp` leaf plane culling (`-38% to -41%` narrowphase), and fixed SIMD broadphase alignment + 2-pass `O(slots + P)` pair counting sort (`-26.4%` `MovedBodies` / `-29.0%` `EverySubstep` `us/step`, 100% bit-identical checksums).
- **GPU Compute `GpuSpringCloth` & `1.05M GpuParticleSystem` (`crates/relic-render/src/compute/{cloth*,particles*,colliders*}.rs`):**
  - Added lossless 29-bit substep broadphase tags, 2D `8×8` spatial workgroup PBD projection/relaxation, fixed-point polish early-out, fused `cs_finalize_and_predict`/`cs_finalize_and_pack`, and batched uniform uploads (`cloth:pbd` `-30.5% to -35.0%` GPU time).
  - Optimized `particles:sim` (`-40.1%` GPU time via partial pos/vel loads skipping `.color` on non-respawning particles and 1-hash-per-corner ILP curl noise) and `particles:draw` (`-7% to -18%` via `@builtin(vertex_index)` quads, frustum/faded degenerate culling, `pack2x16float` flat color varyings, and `exp2` falloff).
- **`SplatPass`, `PointsPass`, `LinePass` & `256px 6-View Probe` (`crates/relic-render/src/{splat*,points,line,ibl/probe,renderer/offscreen}.rs`):**
  - Switched `SplatPass` to a 6-vertex circumscribing hexagon (`-13.4%` corner area), `@interpolate(flat)` `pack2x16float` varyings, `exp2(-e2)` falloff, and opt-in `f16` (`1M SplatPass` `-10.4%`); switched untextured `PointsPass` discs to 3-vertex circumscribing triangles with vertex fog + lazy lean no-fog `LinePass` (`1M points + 500k lines` `-26.6% to -29.8%`); baked cubemap probes directly from cubemap-array faces on a dedicated 1× MSAA probe renderer (`-28.7%`).
- **Core `f16` Shaders (`crates/relic-render/src/mesh/**`, `post/shaders/{ssao_f16,vbgi_f16}.rs`, `post/taa_wgsl_f16.rs`):**
  - Trimmed Apple TBDR parameter-cache varyings and shortened `f32` live ranges in PBR shaders (`scene opaque` `-5% to -13%`), added streaming early-out `ssao:trace` (`-7% to -13%`), branchless quadrant-popcount `vbgi:trace` (`-2% to -6%`), and low-register streaming `taa:resolve` (`-9% to -13%`), all strictly `> 55 dB` PSNR parity (`wgpu::Features::empty()` default preserved).

### Features — Animation Graphs (`relic-anim`)

- Added `AnimGraph` with `TransitionRules` (conditions, triggers, phase windows, priorities, locks),
  `AnimLayer` for masked and additive graphs, and `MotionMatching` as a state
  (`AnimStateSource::Motion`).
- Transitions can start in the frame that fits best (`Entry::BestMatch`) and pick their own length
  (`TransitionKind::ADAPTIVE`). Clips stay in step by sync markers, and root motion and events go
  through blends (`AnimStateMachine::root_motion`, `collect_events`).
- Added `audit_transitions`, which measures pops, jolts and foot slide of every transition. Between
  idle, walk, run and jump, the mean jolt drops from `141` to `35 °/s` with the adaptive default.
- Inertialization counts the velocity of the target motion, a crossfade that interrupts another one
  no longer pops, and motion matching no longer ignores a change of speed when it has few clips.
- A step takes about `1 us` for a 19-bone humanoid, without allocations (`bench_graph`).
- `character-rig` runs on `AnimGraph`, with motion matching as one of its states.
- **Breaking:** `Inertializer::transition` and `DeadBlender::start` take `PoseMotion`s,
  `PoseClip::sample_with_root_motion` needs no scratch pose, `AnimStateSource` gained `Empty` and
  `Motion` and is no longer `PartialEq`, `AnimParams` gained `facing`, and
  `MotionFeatureWeights::trajectory_position` defaults to `8.0`.

### Features — Realistic Humanoids & Contact-Driven Animation Builders (`relic-character`, `relic-anim`)

- **`relic-character`:**
  - `build_humanoid` sculpts a face, hands and feet, and adds eyes that turn, on a rig with clavicles,
    fingers and toes. `HumanoidBodyParams` gains femininity, age, weight, facial features, `HairStyle`
    and `Outfit`, and `random(seed)`.
  - Skin has color, normal, occlusion and roughness maps with pores, wrinkles, stubble and lips. Hair,
    brows and lashes are strand cards. Clothes are simulated once as cloth, so that they fold, and have
    woven fabric, hems, seams and pockets. Skin deep below the clothes is left out.
  - **Breaking:** `GeneratedCharacter::body_maps` and `accent_maps` (`SurfaceMaps`) replace
    `body_texture` and `accent_textures`.
  - Added `Relief` with `Stroke`s, which raise and lower the surface of a primitive like a sculptor's
    tool, and `extract_graded_surface_nets_within` for a part of a field.
  - Added `Loft` sections and `DetailRegion`s, which sample parts of an `SdfField` more finely.
    `GeneratedCharacter::replace_in` swaps a rebuilt character into a scene and reuses its textures.
  - Creatures build about a fifth faster (hound: `25.8 -> 20.1 ms`). Humanoids carry about nineteen
    times the vertices and take `540` to `700 ms` instead of `25.7 ms` (`bench_character`, medians on
    a busy machine); a larger `with_voxel_size` lowers both.
- **`relic-anim`:**
  - Gaits derive from speed and leg length (`GaitParams::with_speed`, `GaitCycle`) and keep their
    stance feet in place. `LocomotionSet` builds idle to run with a blend space; `GaitGenerator` gains
    `jump`, `sit_down` and `stand_up`.
  - `PoseBuilder` poses fingers (`HandPose`), clavicles, toes and limb twist. `ClipBuilder` gains
    `with_foot_plant`, `with_planted_feet`, `with_foot_stance`, `with_flight` and `clamped`.
  - `HumanoidAnimator` locks planted feet to the world, looks with the eyes first and fades overlays.
    Added dead blending (`DeadBlender`, `TransitionKind::DeadBlend`).

### Features & Performance — Wave 15: `relic-character` Procedural SDF Character & Creature Builder, Geodesic Voxel Binding & `Character Lab`

- **`crates/relic-character` — GPU- & UI-Free Procedural Character & Creature Synthesis Crate (opt-in `--features character` on `relic`, default OFF, `0 KB` default WASM bloat):**
  - Added skeleton-driven implicit SDF sculpting (`SdfPrimitive::{Capsule, TaperedCapsule, Ellipsoid, HornArc}`, `SdfField`, scanline-culled `SdfGrid`) combining Bloomenthal & Shoemake polynomial smooth-min with Gourmel et al. (SIGGRAPH 2013) gradient-controlled blend attenuation so parallel inner thighs, armpits, and splayed multi-leg pairs never web across narrow air gaps, extracted into closed watertight outward-CCW `MeshData` (`<= 65,535` verts) via Dual Surface Nets with volume-preserving Taubin `(λ, μ)` smoothing, analytical SDF gradient normals, and Forsyth vertex-cache optimization.
  - Added automatic Geodesic Voxel Binding (`compute_geodesic_skin_weights`, `BoneSegment`, `GeodesicBindConfig`, `SkinBinding`; Baran & Popović *Pinocchio* 2007, Dionne & de Lasa 2013) propagating exact Top-4 Distinct-Source Geodesic Dijkstra distances strictly through interior (`sdf <= 0`) voxels for zero cross-gap weight bleed and `C^∞` logistic-softmax normalized 4-bone weights ready for `SkinningMode::DualQuaternion`.
  - Added parametric humanoid synthesis (`HumanoidBodyParams`, `build_humanoid`) and feature-driven non-human creature synthesis (`CreatureBlueprint::{quadruped_hound, hexapod_stalker, horned_biped}`, `build_creature`, `1..=4` leg pairs) plus morphology-agnostic `CreatureAnimator` driving humanoids (via `HumanoidAnimator` + `GaitGenerator`) and multi-legged creatures (phase-oscillator footfalls, predictive parabolic swing arcs, Center-of-Mass support-polygon body leveling, analytical `solve_two_bone_ik`, `SpringBoneChain` tail physics, and `solve_look_at_chain` head tracking) over arbitrary `ground_height(x, z)` terrain.
- **`character-lab` (`"Character Lab"`) Interactive Showcase (`examples/scenes/src/feature/character_lab/`, `examples/rune-embed`):**
  - Registered `character-lab` in the `Systems` category of `rune-embed` over a sculpted golden-hour rolling stone courtyard with live re-synthesizing controls for `Archetype` (`Humanoid` | `Quadruped` | `Hexapod` | `Horned Biped`), `Musculature / Bulk`, `Height / Scale`, `Leg Splay / Ratio`, `Speed`, `Dual-Quaternion Skinning`, and `Animate`.

### Features & Performance — Wave 13: `relic-anim` Character Animation Stack & CPU/GPU Dual-Quaternion Skinning (`DQS`)

- **`crates/relic-anim` — GPU- & UI-Free Character Animation Crate (opt-in `--features anim` on `relic`, default OFF, `0 KB` default WASM bloat):**
  - Added pure-CPU (`glam` + `relic-core` only, `#![forbid(unsafe_code)]`, `wasm32`-ready) skeletal animation stack: `Rig` / `RigBuilder`, `LocalPose`, `ModelPose` (with `apply_to_scene`, `write_joint_matrices`, and `write_joint_dual_quats`), `BoneMask`, `PoseClip`, `AnimEvent`, and `RootMotionDelta` (`12.38 us/character` for a full 64-bone character stack in `bench_anim`).
  - Added cubic-polynomial `Inertializer` for zero-pop arbitrary-pose transitions, `BlendSpace1D` / `BlendSpace2D` (delaunay/barycentric & polar blending), `AnimStateMachine` with inertialized/crossfade transitions, analytic `solve_two_bone_ik` (pole vector + soft-clamp), `solve_fabrik` with swing/twist cone limits, `solve_look_at_chain`, `apply_twist_bone` swing-twist redistribution, stride & orientation warping, deterministic `SpringBoneChain` secondary physics with sphere/capsule colliders, and `MotionDatabase` + `TrajectoryPredictor` motion matching.
  - Added high-level ergonomic character animation DSL & self-verification APIs: `HumanoidRig` (auto-mapping Relic/Mixamo/glTF/VRM/Blender/UE rigs + anatomical `JointLimits` safety clamping), degree-based `PoseBuilder` with sagittal `mirror_left_right`, pose-to-pose `ClipBuilder` (`Ease` curves, `.mirror_second_half()`, `.with_overlap()`, `.with_breathing()`), biomechanical `GaitGenerator` (`idle`, `walk`, `run`, `climb_stairs`, `wave`), one-call `HumanoidAnimator`, and `audit_clip` -> `ClipAuditReport`.
- **CPU & GPU Dual-Quaternion Skinning (`crates/relic-core/src/math.rs`, `skin.rs`, `crates/relic-render/src/skinned*`):**
  - Added `DualQuat` (32-byte `#[repr(C)]` unit dual quaternion with rigid `Mat4` / `Transform` conversions, antipodal hemisphere sign alignment, and `transform_point3` / `transform_vector3`) and `SkinningMode` (`LinearBlend` default, `DualQuaternion` opt-in via `SkinnedMesh::with_skinning_mode`).
  - Implemented volume-preserving GPU Dual-Quaternion Skinning in `relic-render` (`SkinnedMeshPass` + `SkinnedShadowPass` + `SkinnedDepthPass`), halving bone-palette storage bandwidth (`32 B` per joint vs `64 B` `Mat4`, `50%` reduction) with `-10.1%` median / `-27.4%` p90 frame time on a 24×64-bone Metal benchmark while preserving `wgpu::Features::empty()` and `Limits::downlevel_defaults()`.
- **`character-rig` (`"Character Rig"`) Interactive Showcase (`examples/scenes/src/feature/character_rig/`, `examples/rune-embed`):**
  - Added a multi-material 24-bone stylized Astral Wayfarer patrolling a closed twilight courtyard loop (`Walk` across flagstones, `Climb` up a 3-step stone-and-brass staircase with grounded Two-Bone Foot IK & damped pelvis tracking, `Idle` on an upper overlook gazing at an orbiting golden astrolabe wisp, and `Run` down a sloped return ramp with a 5-bone spring-physics crimson velvet cloak) driven by `AnimStateMachine` with live Inspector state-machine & Foot IK readouts, `Patrol`/`Idle`/`Walk`/`Climb`/`Run` mode selector, `DQS` vs `LBS`, Foot IK, Motion Matching, Speed, Wind, and Animate controls.

### Fixed — Black Picture With TAA in Browsers

- With temporal anti-aliasing on, a browser drew nothing: the resolve read the depth of moving
  meshes through a filtering sampler, which WebGPU forbids for depth and native drivers let pass.
  It has a sampler of its own now, and a test holds the shader to the browser's rule.

### Fixed — Textures of Materials That Were Out of View

- A mesh whose material was out of view for more than a few seconds, or drawn before
  `Renderer::set_texture_budget` changed the budget, could come back with the textures of another
  material: its cached bind group handle was used after the slot had gone to that one.

### Fixed — Instances in Stereo Without a Depth Pre-Pass

- Instanced and batched meshes were missing in stereo on an Adreno 740 (Quest 3): with
  `--features compute` they were drawn from counts the GPU writes in the same frame, and those draws
  showed nothing there. Without the depth pre-pass (`Renderer::set_depth_prepass(false)`) the GPU has
  no occlusion to test in stereo, only the frustum, so `encode_stereo_multiview_into` and
  `encode_stereo_into` now cull such meshes on the CPU and draw them directly. With the pre-pass
  nothing changes: on such a device turn GPU culling off with `Renderer::set_gpu_culling(false)`.

### Features — Compositor Sharpening by Choice (`relic-xr`)

- Added `XrLayerSharpening` (`Off`, `Normal`, `Quality`) and `XrConfig::with_layer_sharpening_mode`:
  the compositor's cheap filter can be chosen, which matters because it runs at the display's rate.
  `with_layer_sharpening(bool)` stays and asks for `Quality`. **Breaking:** the field
  `XrConfig::layer_sharpening` is an `XrLayerSharpening` now.

### Features — Textures Kept on the GPU Alone

- Added `Renderer::keep_textures` and `Renderer::keep_texture`: once a scene's textures are uploaded
  (`warm_scene`), the renderer keeps its copies for as long as the textures are in use and the
  scene drops their pixels from main memory, so a host with little of it, such as a browser with
  its 4 GiB for a 32-bit program, can load one scene after another. Kept textures are never evicted
  and cannot be uploaded again: a renderer without them, such as the one after a lost device, draws
  a magenta checkerboard and counts it in `RenderStats::missing_textures` and
  `Renderer::missing_textures`. A texture kept as colour that is later read as data, or the
  reverse, is copied on the GPU, and several renderers can each keep the copies they have.
  `ViewportPool` hands them on when it replaces a renderer on the same
  device; `Renderer::{take_kept_textures, adopt_kept_textures}` do the same by hand.
- Added `Texture2D::{release_pixels, has_pixels, has_cpu_mipmaps, life}`, `TextureLife` and
  `Scene::release_texture_pixels`, which the renderer builds on.
- Added `SceneFootprint` and `FootprintLedger`: the bytes scenes hold in main memory by kind,
  counting once what they share. The ledger borrows the scenes it has counted.

### Fixed — Memory of Instance Indices

- `SceneFootprint::instance_bvhs` counts the sort buffer that an index over instances keeps for its
  next build.

### Changed

- `InstancedMesh::set_geometry` takes over the given handle even when the geometry is equal, so
  equal meshes can be shared afterwards. The version still changes only with the content.

### Performance — Wave 16: Instrumentation, SoA Culling & Bind Dedup, GPU Pass Tightening & Incremental Core/Physics (`relic-core`, `relic-physics`, `relic-render`)

- **Instrumentation & Profiling (`crates/relic-render/src/renderer/{stats,stereo,viewport/pool}.rs`, `examples/bench_engine`):**
  - Expanded `CpuFrameTimings` with finer sub-phase wall-clock breakdown (`graph_us`, `collect_us`, `sort_us`, `shadow_cull_us`, `upload_us`, `encode_us`) and added `RenderStats` encoder/bandwidth counters (`pipeline_switches`, `bind_group_binds`, `vertex_buffer_binds`, `index_buffer_binds`, `uploaded_bytes`) propagated across stereo & multi-viewport pools and surfaced in `bench_engine` JSON/table output.
- **Persistent SoA Culling, Radix Draw Sort & Encoder Bind Deduplication (`crates/relic-render/src/renderer/{cull*,opaque,shadow_casters*,bundles,draw,batch_arena,material_cache,instanced}.rs`):**
  - Added `MeshPrepCache` with persistent SoA world AABBs (`cx/cy/cz/hx/hy/hz`), `CachedTrs`, and `O(1)` geometry/material slot memoization; frustum-first SIMD culling skips off-camera material comparisons; added 4-wide view-depth quantization + 2-pass 11-bit `radix_sort_22bit` on untextured opaque draws, `ShadowSceneMemo` for unchanged caster/light sets, and `TrackedMeshEncoder` eliminating redundant pipeline/bind-group/vertex/index binds (`-45% to -63%` `prepare_us`, `-29% to -61%` `encode_us`, `-14% to -19%` full frame on 50k/128-light scenes, `PSNR = inf`).
- **GPU Pass Tightening (`crates/relic-render/src/post/*`, `outline.rs`, `shafts.rs`, `shadow.rs`, `light_clusters/*`):**
  - Added screen-space AABB scissor clipping for `outline:overlay` (`-98%` GPU time), fixed `shafts:*` MSAA depth-thrash + in-place additive composite (`-42.5%` GPU time, `-29.5 MB` transient VRAM), switched `TaaStage` to zero-copy ping-pong history swapping, added `f16` shader variants for `SGSR+RCAS` (`sgsr_f16_wgsl.rs`) and `OcclusionStage`, vectorized SSAO/VBGI bilateral filters, and tightened shadow/light-cluster passes.
- **Incremental `SceneGraph` / `MeshPickTlas`, Fused SAH BVH & Compact 1-Body Solver (`crates/relic-core/src/{scene,world/pick_tlas,bvh/*}.rs`, `crates/relic-physics/src/{solver,world}.rs`):**
  - Added incremental dirty-subtree world-transform propagation in `SceneGraph`, incremental `MeshPickTlas` refit on local moves, fused 3-axis SAH BVH binning, and a compact 128-byte 1-body PGS contact path in `PhysicsWorld` preserving bit-exact determinism.

### Features — Project hooks: `ColorHook` & `RenderPassHook`

- **`ColorHook`:** a project's own WGSL recolours everything a `Renderer` draws, from its linear colour and world position: `Renderer::{set_color_hook, color_hook, color_hook_binding}` for the code, `Scene::{color_hook, set_color_hook_values, with_color_hook_values}` and `ColorHookValues` (up to 32 `vec4`s) for what it reads. Works in meshes, custom shaders, sky, water, reflections, decals, lines, particles, mono, stereo and multiview; `ViewportPool::set_color_hook` installs it in every slot; `SplatPass`, `GpuParticleSystem` and `GpuSpringCloth` take it with `set_color_hook`. Without a hook every shader module, layout and buffer is unchanged.
- **`RenderPassHook`:** a project's own full-screen passes in the HDR chain, before TAA or before bloom (`RenderPassStage`), with colour and depth to read: `add_render_pass`, `render_pass`, `render_pass_mut` and `remove_render_pass` on `EffectComposer` and `EmbeddedViewport`.
- **`Scene::clear_color`:** the linear colour a view is cleared to, where it differs from `Scene::background`.
- New values restart TAA and redraw cached reflections, and `Renderer::warm_scene` also warms the passes that a hook changes.

### Fixed — Glass in direct output

- Transmissive meshes no longer expose and tone map the scene behind them a second time when a `Renderer` draws without an `EffectComposer`; clear glass washed colours out.

### Fixed — Adapters without 2× MSAA or exact 8-bit decoding

- `supports_multiview_samples(device, 2)` and `normalize_multiview_samples` no longer report `2×` MSAA on adapters that offer only `4×` or more, where creating the pipelines failed validation.
- The SSAO blur, upsample and contact passes read the depth packed beside the occlusion exactly on GPUs that decode 8-bit channels with a rounding error.

### Fixed — Custom shaders in direct output

- A `ShaderMaterial` whose `fs_main` returns a struct now compiles with `Renderer::set_direct_exposure`; before, its module was invalid.

### Performance — Wave 12: Engine-Wide Algorithmic Complexity & Hot-Loop Audit (`relic-core`, `relic-physics`, `relic-render`, `relic-rune`, `relic-image`)

- **`relic-core` (`world/{pick_tlas,occlusion,bounds,keyed*}.rs`, `scene.rs`, `bvh/*`, `animation.rs`, `skin.rs`, `bake/*`):**
  - Replaced stale `OnceLock<MeshPickTlas>` with an in-place capacity-reusing `MeshPickTlasSlot` (`3`-pass `O(N)` Morton radix sort + `O(1)` parametric mesh/BVH cache) and wired `Scene::is_anchor_occluded` through `MeshPickTlas::traverse_any` (`10,432×` faster 50k `pick_screen` after `NodeMut::set_xyz`; `~72,150×` faster 50k `project_node_anchor`).
  - Added sorted intrusive doubly-linked child lists on `SceneGraph` (`children`: `O(N) -> O(degree)`, `remove_node` / `node_world_aabb`: `O(N) -> O(|subtree|)`, `65×–198×` faster), bit-exact idempotent `set_*_if_changed` keyed sync (`1.94×` faster), generational `O(1)` outlined-node membership (`3,575×` faster), single-inverse `InverseWorldRay`, dense reusable `AnimationMixer` blend slots (`1.81×` faster), stack-backed `Skeleton::compute_joint_matrices_stack`, and flat 12-bin SAH `OccluderBvh` + frontier `dilate` in `bake_lightmaps` (`4.89×` faster, bit-exact).
- **`relic-physics` (`world/body_bvh.rs`, `broadphase.rs`, `solver.rs`, `world.rs`, `collide.rs`, `bvh.rs`):**
  - Added lazy `Send + Sync` 12-bin SAH `BodyBvh` (`O(N) -> O(log N)` for `raycast`, `sweep_sphere`, and `depenetrate_character_capsule` with reused `TriContactScratch`), adaptive max-variance axis + active/passive partitioned SAP broadphase (`O(0)` passive-passive pairs), 32-byte hot `SolverVel` split + 224-byte `PreparedContactPoint` iterator loops, and zero-waste island-sleep / wake propagation while preserving bit-exact `PhysicsWorld` determinism checksums.
- **`relic-render` (`renderer/{batch_arena,material_cache,shadow_casters,prims,gpu_cull*}.rs`, `mesh.rs`, `motion.rs`, `taa_signature.rs`):**
  - Replaced per-draw `GeoKey`/`MatTexKey` `HashMap` lookups with dense `BatchId(u32)` + 32-way `BatchLookupCache` and 4-byte interned `MatTexId(u32)` (`opaque_order_tex` `168 B -> 24 B`), added 64-wide SIMD multi-slot shadow culling (`AssignedCaster` `216 B -> 20 B`) + zero-alloc `O(N + B)` caster distribution + static cached-shadow truncation, differential dirty-span `sync_dynamic_instances` uploads + `O(1)` GPU-cull signatures, and retained GPU `scene.lines()` / `scene.points()` buffers (`64 MB -> 336 B/frame`, `303×–328×` faster prep / `-35.8% to -44.7%` frame time on `1M points + 500k lines`; `-50.2%` frame time on 50k TAA rest; `-14% to -21%` on 50k mesh scenes; `PSNR = inf` exact parity).
- **`relic-rune` & `relic-image` (`mailbox.rs`, `compositor.rs`, `elements.rs`, `png.rs`, `jpeg.rs`, `webp.rs`, `ktx2.rs`):**
  - Added `O(1)` `hovered_slot_count` occluder hover clear (`16.7×` faster), zero-churn `pull_slot_frame_into` scratch reuse (`2.23×` faster `step_headless`), 256-entry `LazyLock` sRGB LUT (`11.8×` faster `rune_srgb_color`), single-borrow HUD queries, auto-vectorizable `as_chunks_mut::<4>()` pixel expansion (`2.87×` faster KTX2 RGB8, `2.13×` faster indexed PNG), direct-to-destination BC1/BC3/BC7 block decode with `O(1)` BC1 punch-through check, and safe 8-byte SWAR JPEG `0xff` scanning.

### Performance — Wave 11: `SGSR 1` + `FSR RCAS` Spatial Upscaler, Backface-Skipped Shadows, Forsyth Vertex-Cache & Compact 32B `f16` `SplatPass`

- **Single-Pass Directional Edge-Aware Spatial Upscaling & Contrast-Adaptive Sharpening (`crates/relic-render/src/post/{sgsr_wgsl,upscale,config,chain,warm}.rs`, `xr/composite.rs`):**
  - Added `UpscaleFilter` (`None`, `Bilinear`, `SpatialEdge`), `UpscaleConfig` (`DEFAULT_UPSCALE_SHARPNESS`, `new`, `spatial_edge`, `bilinear`, `sharpen_only`, `with_filter`, `with_sharpness`), `PostProcessConfig::{with_upscale, with_sharpness, upscales}`, and reusable `SpatialUpscalePass` (`wgpu::Features::empty()`, `Limits::downlevel_defaults()`).
  - Reconstructs full output resolution from `0.50×–0.75×` internal render scales in a single fragment pass (`12`-tap double-angle structure-tensor directional Lanczos2 + zero-extra-tap fused anti-ringing `FSR RCAS`, strictly clamped to `[min4, max4]` for zero ringing/overshoot, zero history buffers, zero motion vectors, and zero idle temporal settling) while running SSAO/VBGI, HDR post-FX, bloom, tone mapping, and FXAA/SMAA/TAA at the scaled internal resolution with `log2(scale)` material mip bias and output-pixel outlines/points.
  - Added VR stereo helpers across `SpatialUpscalePass::{encode_stereo_array_layers, encode_multiview_array, encode_stereo_texture}`, `StereoCompositePass::{with_upscale, set_upscale, encode_scaled_to_view}`, and `StereoComposer::set_render_scale`, plus a live `SGSR + RCAS` toggle and `RCAS Sharpness` slider in `rune-embed`'s Render Settings overlay.
- **Backface-Skipped Shadow Lookups (`crates/relic-render/src/mesh/{shadow_wgsl,lean_brdf_wgsl,coated_f16_wgsl,coated_wgsl,wgsl_f16,wgsl}.rs`):**
  - Guarded directional CSM, single-slot spot/directional, and octahedral point shadow map lookups behind `dot(geom_n, light_dir) > 0.0` (respecting `lit_side_normal` for thin-surface translucency) both inside `shadow_wgsl.rs` and at all PBR shader call sites, skipping cascade projections and 4–9 PCF taps on geometrically back-facing surfaces (`> 55 dB` PSNR parity, `-9.6%` `scene opaque` at `2560×1440` on Apple M5 Metal).
- **Forsyth Post-Transform Vertex-Cache Optimizer (`crates/relic-core/src/{mesh_opt,geometry}.rs`):**
  - Added `MeshData::vertex_cache_acmr(cache_size: usize) -> f32` alongside `MeshData::optimize_vertex_cache(&mut self)` (linear-speed Forsyth 2006 index reordering, `#![forbid(unsafe_code)]`, deterministic) with regression tests verifying exact triangle multiset, winding preservation, determinism, and ACMR reduction across grid, sphere, icosphere, and cylinder meshes.
- **Compact 32-Byte `f16`/`RGB9E5` `SplatPass` & Tighter Oriented-Ellipse Culling (`crates/relic-render/src/splat.rs`, `splat/{wgsl,gpu_sort,tests}.rs`):**
  - Packed `SplatPass` GPU attributes into two `Rgba32Uint` texels per splat (`32 B` vs `64 B`, `50%` memory/bandwidth reduction, `2×` device capacity, `wgpu::Features::empty()` compatible via core `unpack2x16float` + `RGB9E5` HDR color and `max_scale^2`-normalized `f16` covariance), enabling single-`textureLoad` `count_keys` GPU radix sort (`-15.1%` GPU sort time on 1M splats), and added exact oriented-ellipse AABB frustum culling (`extent_sigma * sqrt(a, c)`) ahead of eigendecomposition plus `d2 > 9.0` fragment early-discard.

### Features — Wave 11: Dynamic 1-Bounce GI (`dynamic-bounce`), Volumetric Dust Motes (`dust-motes`) & Anisotropic Velvet / Strand PBR (`pbr-strand`)

- **Real-Time Deterministic 1-Bounce Virtual Point Light GI (`--features dynamic-bounce`, default OFF):**
  - Added opt-in default-OFF `dynamic-bounce` Cargo feature across `relic-core`, `relic-render`, `relic`, `relic-rune`, `examples/scenes`, and `examples/rune-embed` (`0 KB` default/WASM bloat, `wgpu::Features::empty()`, zero extra GPU passes, identical across Desktop, WebGPU, and single-pass `VK_KHR_multiview` VR).
  - Added `DynamicBounceConfig`, `BounceEmitter`, `BounceLightSample`, and `DynamicBounceSolver` in `crates/relic-core/src/dynamic_bounce.rs`, tracing `1..=9` cone rays per active `SpotLight` (and registered `BounceEmitter`s) through `Scene`'s cached `MeshPickTlas` / SAH `Bvh` (`< 5 us` CPU, zero steady-state heap allocations), reading hit surface linear albedo + normal + incoming direct irradiance, and producing `dt`-damped, strictly `4π` energy-conserving colored bounce `PointLight`s offset along the hit normal via `Scene::step_dynamic_bounce` and `Renderer::step_dynamic_bounce`.
  - Added the `dynamic-bounce` (`"Dynamic Bounce"`) showcase scene (`examples/scenes/src/feature/dynamic_bounce.rs`) staging an articulated searchlight sweeping across a dark architectural vault of terracotta red brick, burnished gold relief, deep teal ceramic tile, and a white Carrara marble barrel vault with live controls for `bounce-enabled`, `bounce-strength`, `bounce-range`, `sweep-speed`, `beam-intensity`, and `sweep`.
- **GPU-Instanced Illuminated Volumetric Dust Motes (`--features dust-motes`, default OFF):**
  - Added opt-in default-OFF `dust-motes` Cargo feature across `relic-core`, `relic-render`, `relic`, `relic-rune`, `examples/scenes`, and `examples/rune-embed` (`0 KB` default/WASM bloat, `wgpu::Features::empty()`, `Limits::downlevel_defaults()`, zero texture assets).
  - Added `DustMotesConfig` (`enabled`, `bounds_min`/`bounds_max`, `count`, `mote_size`, `drift_speed`, `glow_intensity`, `tint`, deterministic `time`, `soft_fade_distance`, `shadow_floor`) on `Scene` and a lazy zero-buffer-churn GPU-instanced `DustMotesPass` (`crates/relic-render/src/dust_motes.rs`, `dust_motes_wgsl.rs`) hashing 3D positions and curl-like drift phases in `vs_main`, rendering soft radial-glow billboards with linear depth-buffer soft-fade, Henyey-Greenstein Mie forward-scatter sparkle, and CSM directional + spotlight shadow-map visibility modulation (`0` allocations / `0.000 ms` when disabled).
  - Added the `dust-motes` (`"Dust Motes"`) ruined stone atrium showcase scene (`examples/scenes/src/feature/dust_motes.rs`) with tall arched clerestory windows casting golden light shafts filled with drifting sparkling motes and live controls for `mote-count`, `drift-speed`, `mote-size`, `glow-intensity`, and `animate`.
- **Opt-In Dual-Lobe Anisotropic Strand & Charlie Microfiber Velvet Shading (`--features pbr-strand`, default OFF):**
  - Wired opt-in default-OFF `pbr-strand` Cargo feature across `relic-core`, `relic-render`, `relic`, `relic-rune`, `examples/scenes`, and `examples/rune-embed` (`0 KB` default WASM bloat, `wgpu::Features::empty()`, `Limits::downlevel_defaults()`).
  - Added `StrandParams` (`velvet`, `silk`, `hair` presets + primary/secondary tangent shift, gloss, strength, secondary tint, velvet fuzz, and tangent rotation builders) and `StandardMaterial::with_strand(...)`, packed into the existing 192-byte 16-byte-aligned `InstanceData` layout with zero extra bytes and routed exclusively to `MeshShadingProfile::FullPhysical` (zero overhead on `Lean*` / `CoatedSurface` materials).
  - Implemented `crates/relic-render/src/mesh/strand_wgsl.rs` for both `f32` and `f16` `FullPhysical` shaders with Metal GPU tests verifying dual-lobe shifted highlights, grazing Charlie velvet retro-reflection, and zero impact on standard PBR materials.
  - Added the `velvet-strand` (`"Velvet & Strand"`) showcase scene (`examples/scenes/src/feature/velvet_strand.rs`) staging Art Deco crimson theater velvet drapery & cushion, a brushed champagne silk torus, and a golden strand/hair sphere under raking warm + cool rim lights with live sliders for `strand-shift`, `primary-gloss`, `secondary-tint`, `velvet-fuzz`, and `rotate`.

### Performance — Wave 10: Stereo Multiview GPU Hi-Z Occlusion Culling, `scene opaque` ALU/VGPRs & `transmission_grab` DMA/Mip-Skip

- **Multiview Stereo `HiZPyramid` & Dual-Eye Conservative Two-Phase Occlusion Culling (`--features compute`, `crates/relic-render/src/compute/{hiz,cull*}.rs`, `renderer/{gpu_cull*,stereo_multiview,stereo}.rs`):**
  - Extended `HiZPyramid` (`layer_count`, `layer_view`, `array_view`, `encode_stereo`, `encode_stereo_array`) to reduce `2`-layer stereoscopic depth attachments (`1×`, `2×`, and `4×` MSAA `D2Array` or paired `D2` depth views) into independent per-eye `R32Float` max-Z mip pyramids inside a single interleaved SPD compute pass (`wgpu::Features::empty()`, `Limits::downlevel_defaults()`, zero cross-eye seam bleed across arbitrary odd dimensions).
  - Extended all three GPU indirect cullers (`cs_cull` retained `InstancedMesh` / `BatchedMesh`, `cs_cull_whole_draws` 8-corner world-AABB whole-draw culling, and `cs_cull_direct_instances` auto-instanced batch compaction) to test against both left and right eye frustums and per-eye `HiZPyramid` layers, culling an object or instance only when occluded or outside the frustum in **both** eyes (zero binocular rivalry) with full two-phase disocclusion (`Phase 1` prior stereo Hi-Z -> stereo depth pre-pass -> refresh stereo Hi-Z -> `Phase 2` candidate disocclusion) across `Renderer::encode_stereo_multiview_into`, `encode_space_warp_motion_into`, `encode_stereo_into`, and `encode_stereo_with_stereo_composer`.
- **Single-Reciprocal `f16` GGX, CPU-Packed Light Vectors & VGPR Reduction (`crates/relic-render/src/mesh/{lean_brdf_wgsl,lean_wgsl,coated_f16_wgsl,coated_wgsl,wgsl_f16,wgsl,lean_translucent_wgsl,lean_transmissive_wgsl,shadow_wgsl,uniforms}.rs`, `light_clusters/wgsl.rs`):**
  - Combined `f16` GGX NDF and Smith–Schlick visibility reciprocals into one `kl_raw = 0.2820948h / (d_root * g_l)` division across isotropic base and clearcoat lobes (halving per-light `f16` SFU `rcp` ops while staying within IEEE-754 `f16` normal range), hoisted Schlick-factored `(p_diff_k, p_spec0, p_ms, p_omk)` invariants outside the clustered unshadowed point-light tail loop, pre-normalized directional/spot/hemisphere vectors and pre-packed point-light `[max_dist2, inv_range_sq, intensity * 2.35, range]` in `MeshUniforms`, folded `pre_hdr` and `non_point_hdr` directly into `lo` (saving 6 `f32` VGPRs across light loops), and added a 4-tap outer-ring PCF lit/umbra early-out + direct NDC cascade margin test in `shadow_wgsl.rs` (`> 55 dB` PSNR parity, `-8%` to `-13%` `scene opaque` GPU time at `2560×1440`).
- **DMA `mip 0` Blit, Low-Roughness Mip Skip, 4-Tap Gaussian Downsample & Compact HDR `TransmissionGrabChain` (`crates/relic-render/src/ibl/{transmission,shaders}.rs`, `renderer/water.rs`, `renderer.rs`):**
  - Switched `TransmissionGrabChain` `mip 0` capture to a zero-shader hardware `copy_texture_to_texture` DMA blit whenever target and grab HDR formats match (`Rgba16Float` or compact `Rg11b10Ufloat`), skipped all 4 blurred mip-downsample passes and clamped `grab_max_mip = 0.0` when all visible transmissive draws are clear glass (`roughness < 0.08` without a roughness map; lazily upgrading from 1 mip to 5 mips only when rough transmissive surfaces enter view), replaced the 9-tap `3×3` downsample with a 4-tap `[1, 3, 3, 1]/8` cubic-binomial bilinear filter (`2.25×` fewer texture fetches), and matched compact `Rg11b10Ufloat` HDR targets for `50%` grab bandwidth (`> 55 dB` PSNR parity, `-18%` to `-33%` `scene transparent` GPU time at `2560×1440`).

### Features — Wave 10: Separable Screen-Space Subsurface Scattering (`pbr-sss`) & Weather Rain Streaks / Wetness Ripples (`weather-rain`)

- **Separable 2-Pass Screen-Space Subsurface Scattering (`--features pbr-sss`, default OFF):**
  - Added opt-in default-OFF `pbr-sss` Cargo feature across `relic-core`, `relic-render`, `relic`, `relic-rune`, `examples/scenes`, and `examples/rune-embed` (`0 KB` default WASM bloat, `wgpu::Features::empty()` + `Limits::downlevel_defaults()` compliant).
  - Added `SubsurfaceConfig` (`DEFAULT_SSS_FALLOFF`, `JADE_SSS_FALLOFF`, `MARBLE_SSS_FALLOFF`, `warm_wax`, `jade`, `marble`, `with_strength`, `with_radius`, `with_falloff`, `with_depth_threshold`) on `PostProcessConfig` and a lazy separable 2-pass (H + V) Jiménez / Burley diffusion stage (`crates/relic-render/src/post/sss.rs`, `sss_wgsl.rs`) inside `EffectComposer` with strict depth-discontinuity and sky rejection (zero silhouette bleed, zero pipelines/VRAM/ms when disabled).
  - Added the `subsurface-sss` (`"Subsurface & Wax"`) showcase scene (`examples/scenes/src/feature/subsurface_sss.rs`) staging backlit Carrara marble, warm beeswax candlelight, and translucent imperial jade sculptures with live controls for SSS strength, scatter radius, warm-to-jade diffusion profile, backlight intensity, and depth edge guard.
- **Single-Pass HDR Rain Streaks & World-Space Dynamic Wetness (`--features weather-rain`, default OFF):**
  - Added opt-in default-OFF `weather-rain` Cargo feature across `relic-core`, `relic-render`, `relic`, `relic-rune`, `examples/scenes`, and `examples/rune-embed` (`0 KB` default/WASM bloat, `wgpu::Features::empty()`, `Limits::downlevel_defaults()`).
  - Added `RainConfig` (`enabled`, `intensity`, `wind_slant`, `ripple_speed`, `wetness`, `streak_opacity`, deterministic `time`) on `PostProcessConfig` and a lazy single-pass HDR `RainStage` (`crates/relic-render/src/post/rain.rs`, `rain_wgsl.rs`) inside `EffectComposer`: discontinuity-safe depth-reconstructed world-space expanding raindrop ripples (`n_w.y > 0.65`) with porous albedo darkening and wet sky-sheen specular modulation (zero silhouette haloing), plus 3-layer depth-occluded parallax rain streaks with wind slant and warm local scene lighting pickup, with zero GPU allocations when disabled.
  - Added `rain-storm` (`"Rain & Wetness"`) twilight stone courtyard showcase scene in `examples/scenes/src/feature/rain_storm.rs` and `examples/rune-embed` with live sliders for rain intensity, wind slant, ripple speed, surface wetness, and streak opacity.

### Performance — Wave 9: Hi-Z Occlusion & TBDR Bucketing, Shadow Caching, `LeanTransmissive`, VAT LOD & Pre-Culled `SplatPass`

- **TBDR-Aware Opaque Tier Partitioning & Coarse Depth Bucketing (`crates/relic-render/src/renderer/opaque.rs`):**
  - Strictly partitioned `Renderer::opaque_draws` across all monocular, `RenderBundle`, `depth_prepass`-off, and stereo `VK_KHR_multiview` passes into `Solid` (`0..solid_opaque_count`, `discard`-free, keeping Apple Silicon HSR and Quest 3 Adreno LRZ active across all solid opaque draws), `AlphaToCoverage` (`solid_opaque_count..coverage_opaque_end`), and `AlphaMaskDiscard` (`coverage_opaque_end..`), and introduced `8` coarse exponential front-to-back depth buckets (`(fine >> 6).min(7)`) ahead of `(pipeline_bucket, tex)` in the opaque sort key so Early-Z rejects distant rooms before shading while preserving intra-band auto-instancing and `RenderBundle` cache hit stability.
- **GPU-Driven Two-Phase `HiZPyramid` Whole-Draw & Auto-Batch Occlusion Culling (`--features compute`, `wgpu::Features::empty()`):**
  - Added `GpuOcclusionConfig`, `GpuOcclusionStats`, `Renderer::{gpu_occlusion_config, set_gpu_occlusion_config, read_gpu_occlusion_stats}`, batched 8-corner world-AABB whole-draw indirect occlusion culling (`cs_cull_whole_draws`, `instance_count = 0 | N`, `first_instance = 0` via vertex-buffer sub-range slicing), automatic direct-`InstanceData` per-instance Hi-Z compaction for large `Scene::meshes` batches (`cs_cull_direct_instances`), telescoping indirect `dispatch_workgroups_indirect` workgroup counts for Phase-1/2 `cs_compact` and Phase-2 candidate-only `cs_cull`, static-frame convergence reuse across scenes with non-solid cutouts, unrolled `2×`/`4×` MSAA `HiZPyramid` reduction (`2.65×` faster `hiz:early` at `2560×1440` `4×` MSAA), and detailed sub-pass GPU timestamps (`gpu_cull:sync`, `gpu_cull:early`, `gpu_cull:late`, `hiz:early`, `hiz:refresh`).
- **Shadow Map Caching & Far-Cascade Amortization (`crates/relic-render/src/renderer/{shadow_cache,lighting}.rs`):**
  - Added surgical dirty-AABB shadow invalidation (`Renderer::invalidate_shadow_region(Aabb)` and `Renderer::invalidate_shadow_slot(usize)`) backed by cached per-tile light frustums so local edits refresh only overlapping shadow tiles while preserving unaffected static tiles and amortized far CSM cascades, added renderer-wide far-cascade cadence override (`Renderer::{set_csm_far_cascade_cadence, csm_far_cascade_cadence}`), and skipped per-caster signature hashing when `shadow_caching` is disabled.
- **Lean Refractive-Transmission PBR Profile (`crates/relic-render/src/mesh/lean_transmissive_wgsl.rs`, `mesh/{lean_wgsl,shared}.rs`, `renderer/{pipeline_key,warm}.rs`):**
  - Added `MeshShadingProfile::LeanTransmissive` (17-float `LeanBrdfSurface`, custom dielectric IOR, screen-space `transmission_grab` refraction, Beer–Lambert volume attenuation, `shader_f16` + `subgroupOr` support, 10 instance attributes instead of 12) for clean transmissive glass without clearcoat/sheen/anisotropy/iridescence/wetness/glints (`>= 50 dB` PSNR parity vs `FullPhysical`).
- **Distance-Adaptive VAT LOD (`crates/relic-render/src/vat.rs`, `vat/wgsl.rs`, `renderer/vat_encode.rs`):**
  - Added `VatEvalMode::{Bicubic, Bilinear}` (4-tap bilinear surface + analytical derivative evaluation using 8 `textureLoad`s vs 32+, plus interior fast path for bicubic) and automatic distance-adaptive angular cell-size LOD (`Renderer::{set_vat_bilinear_angular_threshold, vat_bilinear_angular_threshold}`, default `0.012` rad) dropping distant VAT sheets to bilinear evaluation and subdivision-1 carriers (`>= 45 dB` PSNR parity, ~2× faster on 24 VAT sheets).
- **Frustum + Min-Opacity Pre-Cull for `SplatPass` (`crates/relic-render/src/splat.rs`, `splat/{gpu_sort,wgsl}.rs`, `crates/relic-core/src/splat.rs`):**
  - Added conservative 3σ model-space frustum + `min_opacity` (`DEFAULT_SPLAT_MIN_OPACITY = 0.00392`) pre-culling ahead of both CPU radix sorting (`SplatDepthSorter::sort_indexed`, `SplatMesh::{frustum_cull, set_frustum_cull, with_frustum_cull, min_opacity, set_min_opacity, with_min_opacity, visible_count}`) and GPU 16-bit counting sort (compacting surviving splats and writing `DrawIndirectArgs` in the tail of `block_sums` to stay within `downlevel_defaults()` 4 storage buffers and `Features::empty()`), plus vertex-shader early-outs and exact opacity-tightened quad extents with bit-clean CPU parity.

### Features — Wave 9: Bent Normals & GTSO, Aerial Perspective Volume LUT (`aerial-perspective`), Spectral Dispersion (`pbr-dispersion`) & Weathering Decals

- **Bent Normals & Jiménez Ground-Truth Specular Occlusion (`SsaoConfig::with_bent_normals`, `SsaoConfig::with_specular_occlusion`, `specular_occlusion`, `bent_specular_occlusion`):**
  - Extended Relic's SSAO stage (`post/ssao*`, `post/shaders/ssao_bent.rs`, `post/contact*`, default `false` so default builds pay zero extra memory or ALU) to output a compact 16-bit octahedral view-space bent normal (`Rg8Unorm` raw trace + `Rgba8Unorm` depth-bilateral blur and camera-rotated temporal reprojection) with zero flat-surface IGN noise.
  - Added specialized `FullBentSsao` and `BilateralBentSsao` HDR occlusion variants applying Jiménez 2016 `specular_occlusion(NdotV, ao, roughness)`, spherical-cap reflection-vs-bent-normal cone visibility, and cubemap/hemisphere bent-normal IBL steering (`OcclusionIblSources`, fed automatically by `Renderer::encode_with_composer`) to eliminate glowing glossy crevices and ceiling/wall IBL light leaks in dark interiors while preserving direct sunlit highlights.
- **Physical Hillaire 2020 `32 × 32 × 32` Aerial Perspective Volume LUT (`--features aerial-perspective`, default OFF):**
  - Added `AerialPerspectiveConfig`, `AERIAL_PERSPECTIVE_LUT_SIZE`, `AtmosphereConfig::{with_aerial_perspective, without_aerial_perspective, aerial_cache_key, sample_aerial_perspective}`, `AerialPerspectiveSources`, `EffectComposer::{set_aerial_perspective, has_aerial_perspective_attachments}`, and `Renderer::aerial_perspective_bake_count` across `relic-core`, `relic-render`, `relic`, and `relic-rune` (`0 KB` default/WASM bloat when off; `wgpu::Features::empty()` + `Limits::downlevel_defaults()` compliant).
  - Bakes a sun-relative spherical `(azimuth, horizon_elevation, sqrt_distance)` `32 × 32 × 32` `Rgba16Float` Rayleigh + Mie 3D volume in one `32 × 1024` pass (`"aerial lut"`) only when quantized sun direction or atmosphere parameters change (`0` steady-state rebuilds even under active camera orbit) and applies it in 1 trilinear 3D fetch per non-sky fragment.
- **Spectral Glass Dispersion (`--features pbr-dispersion`, `KHR_materials_dispersion`):**
  - Added opt-in default-OFF `pbr-dispersion` Cargo feature across `relic-core`, `relic-render`, `relic`, and `relic-rune` (`0 KB` default WASM bloat, `wgpu::Features::empty()` compliant).
  - Added `StandardMaterial::dispersion` (`20 / V_d`, default `0.0`), `with_dispersion`, `has_dispersion`, `dispersion_iors`, and `InstanceData::with_dispersion`, backed by 3-tap RGB chromatic refraction (`half_spread = (ior - 1.0) * 0.025 * dispersion`) in `InstancedMeshPass` (`f32` and `f16` full-physical shaders) with a single-tap fast path when `dispersion == 0.0`.
- **Porosity & Wetness Weathering Decals (`crates/relic-core/src/decal.rs`, `crates/relic-render/src/decal*`):**
  - Added `DecalMode::Weathering` (`Decal::weathering`, `with_mode`, `with_porosity`, `with_stain_opacity`, `with_normal_map`, `with_normal_scale`) using TBDR-friendly premultiplied-alpha compositing in `DecalPass` (`fs_weathering`): darkens porous underlying surface albedo without overwriting its texture, lowers effective roughness for GGX wet specular and grazing Fresnel sky sheen, and supports optional tangent-space normal perturbation and translucent stain/moss tinting.
- **Showcase Scenes (`examples/scenes`, `examples/rune-embed`):**
  - Added `aerial-gtso` (`"Aerial & GTSO"`, `examples/scenes/src/feature/aerial_gtso.rs`) featuring a shadowed obsidian-and-bronze loggia opening onto a 1.5 km multi-ridge valley vista with live controls for Bent Normals & GTSO, GTSO strength, Aerial Perspective LUT toggle, sun elevation, turbidity, and aerial distance.
  - Added `dispersion-decals` (`"Dispersion & Decals"`, `examples/scenes/src/feature/dispersion_decals.rs`) pairing dispersive glass/crystal prisms against luminous backlight slits with porous damp-plaster, moss, puddle, and oil-slick weathering decals and live sliders for dispersion, IOR, roughness, wetness, and porosity.

### Performance — Wave 8: GPU Compute `LightClusters`, Specialized Post-FX & CPU `MeshPickTlas` / `QBVH` / `Physics`

- **GPU Compute Finer-Grid `LightClusters` & `scene opaque` (`--features compute`, `crates/relic-render/src/light_clusters/{gpu,gpu_wgsl,stereo,wgsl}.rs`, `mesh/*`):**
  - Added a baseline WebGPU compute light binner (`128 × 72 × 64` tiles + `512` Z-bins, `wgpu::Features::empty()`, `@workgroup_size(8, 4, 1)` cooperative super-tile frustum pre-cull, 16-slot `StagingBelt` dynamic UBO ring, and an 8-column `Rgba32Uint` storage texture eliminating CPU tile rasterization and the `1.34 MB` `queue.write_texture` upload), with monocular, stereo multiview, and offscreen planar reflection support plus automatic lazy CPU fallback when `compute` is disabled (`120.0 dB` exact / `61.82 dB` `f16+subgroups` parity).
  - Upgraded clustered light loops to `firstTrailingBit` scanning, hoisted tail-word masking, added `point_attenuation_inv` (`inverseSqrt`) deferring `color_intensity` loads past range/backface culling, guarded `sample_brdf_lut`, and added a 5-tap uniform lit/umbra early-out before `tap5..tap8` in `shadow_wgsl.rs`.
- **Specialized `OcclusionStage`, Depth-Packed `LightShafts` & Post-FX ALU (`crates/relic-render/src/post/*`):**
  - Specialized `OcclusionStage` by `(contact, ao_mode)` (`post/contact_wgsl.rs`) so contact-shadows-only, AO-only, and combined variants compile without dynamic branch divergence or dead bindings; packed `view_distance` into `Rgba16Float.a` across `LightShafts` (eliminating `18` strided `4×` MSAA depth reads across `blur-h`/`blur-v`/`composite`) and hoisted affine CSM stepping + spotlight sphere-ray culling; removed `discard` helper-lane stalls in `outline:overlay` and hoisted invariants in `ssao_f16` / `vbgi_f16`.
- **CPU `MeshPickTlas`, `QBVH` / `InstanceBvh`, `PhysicsWorld` & 50k Prep/Cull (`crates/relic-core`, `relic-physics`, `relic-render`):**
  - Added lazy Morton-sorted top-level AABB BVH (`world/pick_tlas.rs`, `~13,000×` faster 50k `Mesh` `pick_screen`), per-instance leaf pruning & 3-pass LSD radix sort in `InstanceBvh` (`12–14×` faster), cached `SceneGraph::world_visibility_slice()` & identity/translation parent fast paths, sign-indexed `WideNode` slab tests + deferred-division Möller–Trumbore in `bvh/wide.rs` (`-27.6%` `ns/ray`), static-body fast paths & SIMD early-skip in `relic-physics` (`-11%` to `-30%` `us/step`, bit-exact checksums), compact 16-byte `(u64, u32)` opaque sort indices, and `InstancedMesh`/`BatchedMesh` `Composer` fast paths (`-16%` to `-39%` on 50k moving scenes).

### Features — Android Headsets & Mobile XR Performance in `relic-xr` (`openxr`)

- `OpenXrBackend` runs on Android headsets (Meta Quest): it initializes the Android OpenXR loader with the JVM and activity registered in `ndk-context`, enables `XR_KHR_android_create_instance` where available, and holds last-tracked eye poses across brief tracking losses (`openxr_backend/poses.rs`).
- Added `XrConfig::with_render_scale(f32)` (`0.25..=2.0` of the runtime's recommended eye resolution, default `1.0`) and `XrConfig::with_optional_features(wgpu::Features)` (default none, masked by what the adapter offers) for `SHADER_F16_FEATURES` / `HDR_COMPACT_FEATURES` / `SUBGROUP_FEATURES` / `MULTIVIEW_FEATURES`.
- Added optional OpenXR extensions when supported by the runtime (`openxr_backend/{extensions,foveation,space_warp,visibility_mask}.rs`): `XR_EXT_performance_settings` (`XrPerformanceLevel`, `XrConfig::{with_performance_level, with_domain_performance_levels, domain_performance_levels}`, `OpenXrBackend::{performance_level, domain_performance_levels, set_performance_level, set_domain_performance_levels}`, default `SustainedHigh`, independent CPU/GPU `Boost` domain control), `XR_FB_display_refresh_rate` (`XrConfig::with_refresh_rate`, `OpenXrBackend::refresh_rate_hz`), `XR_FB_color_space` (`REC709` sRGB gamut), `XR_KHR_visibility_mask` (`VisibilityMaskMesh`, `OpenXrBackend::hidden_area_mask`), `XR_FB_composition_layer_settings` (`XrConfig::with_layer_sharpening`, `QUALITY_SHARPENING` compatible with `XR_FB_space_warp`, with automatic runtime fallback to `NORMAL_SHARPENING` / off), `XR_FB_space_warp` (`XrConfig::with_space_warp`, `SpaceWarpTarget`, `render_frame_with_space_warp`, `render_multiview_frame_with_space_warp`), and opt-in `openxr-foveation` hardware Fixed Foveated Rendering (`XR_FB_foveation` + `XR_FB_foveation_vulkan` + `XR_FB_swapchain_update_state[_vulkan]` + `VK_EXT_fragment_density_map[2]`, `XrFoveationLevel`, `XrConfig::with_foveation_level`, `OpenXrBackend::{is_foveated, foveation_level, set_foveation_level}`, OpenXR `1.0.34` header version).
- Switched `OpenXrBackend` to a single 2-layer `D2Array` stereo swapchain (`array_size = 2`, falling back to paired swapchains when eye extents differ) with `OpenXrBackend::{is_array_swapchain, render_multiview_frame_with, end_empty_frame, set_sub_extent, active_sub_extent}` (even-aligned `SwapchainSubImage::image_rect` Dynamic Resolution Scaling), `OpenXrBackend::{create_quad_layer, update_quad_layer_rgba, set_quad_layer, set_quad_layer_visible, quad_layer}` (`XrQuadLayer`, `XrQuadLayerId`, `XrQuadLayer::intersect_ray`, `openxr_backend/quad.rs` compositor-sampled `XrCompositionLayerQuad` overlays), `OpenXrBackend::{trigger_haptic_hz, stop_haptic}` (frequency-tuned LRA haptics), `MULTISAMPLE_ARRAY` + `TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES` auto-masking for `2×`/`4×` Multiview MSAA alongside `XR_FB_foveation_vulkan`, `max_multiview_view_count` limit propagation, and a zero-patch Vulkan `SHADER_F16` unlock on mobile GPUs exposing `shaderFloat16` + `storageBuffer16BitAccess` without 16-bit uniform buffers (such as Adreno 740).
- Fixed `XrSessionState::Ready` not counting as running: OpenXR leaves `READY` only once frames are submitted, so `XrSession::step_and_render` on a live runtime waited forever.
- Coalesced `XrQuadLayer` (`OpenXrBackend::update_quad_layer_rgba`) `COLOR_ATTACHMENT_OPTIMAL` layout-sync passes onto the main stereo/SpaceWarp frame `CommandEncoder` (reusing the acquired swapchain slot when an overlay updates multiple times before submit, and flushing standalone on `end_empty_frame` / non-rendering frames) so multi-overlay VR frames execute in a single `vkQueueSubmit`.

### Performance & Rendering — Single-Pass Multiview (`1×`/`2×`/`4×` MSAA), Mobile VR Shading Profiles, SpaceWarp Motion & Direct AgX (`relic-render`)

- Added single-pass stereo `VK_KHR_multiview` rendering (`StereoMultiviewAttachments`, `MultiviewTarget`, `MULTIVIEW_FEATURES`, `MULTISAMPLE_ARRAY_FEATURES`, `supports_multisample_array`, `supports_multiview_samples`, `normalize_multiview_samples`, `GpuContextOptions::with_multiview`, `Renderer::{can_encode_stereo_multiview, can_encode_stereo_multiview_with_samples, configure_stereo_multiview, encode_stereo_multiview_into}`, multiview-aware `Renderer::warm_scene`, `ShaderPass::new_with_multiview`, `ShaderPass::ensure_formats_with_multiview`) supporting `1×`, `2×`, and `4×` MSAA with on-chip `StoreOp::Discard` color resolve and depth discard across all 6 mesh shading profiles (including beveled `Scene::box_bevel` batches), `SkinnedMeshPass`, monocular `1×` offscreen `RenderTarget` pre-passes (inheriting parent `depth_prepass` and `shadow_quality`, and honoring `RefreshPolicy::Interval(n)` cadence even when the sub-scene camera animates), custom WGSL `ShaderPass` draws (both `ShaderMaterial::from_fragment` and full `ShaderMaterial::new` shaders via per-eye `@builtin(view_index)` `RelicScene` resolution), skybox, atmosphere, water, and `PointsPass`, plus conservative stereo union clustered light culling (`LightClusterGrid::bin_stereo`, gated at `>= 5` bounded lights) and sub-viewport Dynamic Resolution Scaling (`MultiviewTarget::with_viewport`, `StereoTarget::with_viewport`), with automatic 2-pass fallback when unsupported.
- Added dedicated `Unlit` (`mesh/unlit_wgsl.rs`) and `LeanTranslucent` (`mesh/lean_translucent_wgsl.rs`) mesh shading profiles so unlit/additive meshes skip PBR/light-cluster/shadow work and backlit translucent foliage avoids promotion to `FullPhysical`, `discard`-free `UnlitSolid` / `LeanSolid` (including `SHADER_F16` mixed-precision BRDF) / `PhysicalSolid` fragment permutations for `SkinnedMeshPass` (preserving unlit `emissive < 0.0` in `SkinnedDrawUniforms::from_standard_material`), single-block branchless `TEX`-clause `IrradianceVolume` evaluation with hoisted atlas reciprocal and a precomputed 7th mean face per slice (`2` fetches instead of `12` for omnidirectional `irradiance_volume_ambient` / `relic_probe_ambient` / `probe_tint` lookups, plus `fog > 0.0` short-circuiting before probe-tinted fog evaluation), 1-mip `RenderTarget` spotlight gobo derivative bypass (`textureNumLevels <= 1u` + static slot-0 indexing), single-cascade `csm_max_distance` camera-frustum shadow fitting when scene caster bounds exceed `csm_max_distance`, and a uniform 6-bit material texture skip/dedup mask across base, surface-detail/hex-tiled, and skinned passes to bypass dummy 1×1 texture fetches, cotangent-frame ALU, and duplicate `emissive_map == albedo_map` reads, plus mip-preserving `fwidth` `alpha_to_coverage` anti-aliasing (`StandardMaterial::with_alpha_to_coverage`) across `SkinnedMeshPass` (including `2×`/`4×` Multiview MSAA) and `VatMeshPass` alongside all textured `InstancedMeshPass` profiles.
- Added `Renderer::set_hidden_area_masks` (`xr/hidden_mask.rs`, `CompareFunction::LessEqual` early-Z / Adreno LRZ depth pre-fill for lens-occluded corners), `Renderer::encode_space_warp_motion_into` + `reset_space_warp_history` (`xr/space_warp.rs`, quarter-res `SpaceWarpMotionTarget` motion-vector + depth pass skipping alpha-cutout foliage and sub-texel static props, merging texture-split draws of one batch into single draws, with per-object dynamic instance velocity and far-plane sky motion), `ShadowQuality` (`Low` 4-tap PCF / `High` 9-tap PCSS), `ShadowAtlas::set_size` / `Renderer::set_shadow_atlas_size`, `Renderer::set_water_scene_capture`, `Renderer::set_direct_exposure`, `Renderer::set_texture_lod_bias`, lazy `O(1)` `MeshData::local_aabb` caching + `Geometry::is_empty` early culling of 0-triangle meshes (`relic-core::geometry`, `renderer/cull.rs`), `O(1)` memoized `Scene::has_transmissive_materials` fast-pathing `Renderer::can_encode_stereo_multiview_with_samples`, cyclopean union-frustum stereo CPU preparation, 1× MSAA planar reflector targets, and in-shader AgX filmic tone mapping (plus additive soft-shoulder rolloff) across PBR, `SkinnedMeshPass`, `Unlit`, `Water`, and custom WGSL `ShaderPass` draws on the `Direct` (`hdr_output == false`) output path.
- Eliminated render-thread pipeline recompilation stutters and per-frame CPU overhead across multi-scene VR streaming: cached all 23 patched `VK_KHR_multiview` `wgpu::ShaderModule`s on `SharedMeshResources` (without compiling unused monocular modules), extended `Renderer::warm_scene` to pre-convolve `scene.environment()` into `IblCache`, warm `SkyboxPass`, lazy per-variant `PointsPass`, `WaterPass` (+ ripple normal map & `WaterRippleSimPass`), `SpritePass`, `LinePass`, `HiddenAreaMask`, multiview `SpaceWarp` (`static`, `dynamic`, and `sky`), and `CoatedSurface` dynamic wetness/clearcoat transition pipelines alongside custom `ShaderMaterial`s under `shader_pipeline_key` (including vertex/index buffer uploads and `ShaderPass::touch_warm_pipeline` / IBL / atmosphere keepalive stamping so pre-warmed custom shaders never expire at the `240`-frame eviction horizon), scoped `Instanced` / `InstancedLod` / `Batched` / `Morphed` / `Probed` / `SkinCache` GPU buffers by `(scene.id(), NodeId)` so multiple resident scenes coexist without ping-pong re-uploads, gated and deferred off-camera shadow-caster transform decomposition and `GeoKey` batch lookups until an active shadow frustum is intersected, skipped per-instance `MotionHistory` batch allocations on static meshes, and replaced internal `SipHash-1-3` cache lookups with `DeterministicHasher`.

### Fixed

- Meshes that the renderer evicts free their GPU memory at once. In a browser it used to stay until
  the page collected garbage. `ShaderPass::remove_mesh` and `SkinnedMeshPass::remove_mesh` do the
  same, so call them only once the encoders that draw the mesh have been submitted.
- A shadow tile that is kept from an earlier frame no longer adds its draws to `RenderStats`.
- The shadow tile of a spot or point light is kept while the viewer turns round. It used to be drawn
  again whenever a mesh came into view or left it, although no shadow had changed. The cascades of a
  directional light still follow the view, and VAT meshes still redraw their tiles.
- Specular antialiasing follows the paper it is named for (Tokuyoshi & Kaplanyan): the shading
  normal's screen-space variance now widens the GGX lobe in `alpha²` space rather than in
  roughness, and it includes the normal map's relief, not only the surface curvature. Glossy
  normal-mapped tiles, wet floors and brass no longer shimmer when seen from afar or at a grazing
  angle, while close-up highlights stay sharp.
- After a cut from one scene to another that one renderer draws, water starts from still instead of
  carrying on with the waves of the scene before, and a mirror or water surface with a
  `redraw_interval` above 1 is drawn at once instead of showing that scene until its turn comes.
  The new `Scene::id` tells the scenes apart; clones share it, and `Scene::clear` keeps it.
- A morphed mesh is no longer drawn with the geometry, shadow or weights of another scene's mesh
  under the same `NodeId` when one renderer draws both. `MeshEntry::morph_generation` and
  `SkinnedMeshEntry::morph_generation` now come from one process-wide counter: compare them for
  equality, as they no longer start at 0 or go up by one.
- `reset_taa_history` (`EffectComposer`, `EmbeddedViewport`, `ViewportPool`, `RelicFrame`) now also
  starts temporal SSAO, VBGI, light shafts, froxel fog and volumetric clouds over, with TAA on or
  off. It used to drop only the TAA and SSR histories, so after a scene switch under a camera that
  did not move, occlusion, beams and fog from the frames before still showed.
- The shadow of a skinned mesh follows its morph weights, and that of a `VatMesh` follows its
  geometry video: shadow caching used to keep the old shadow while the light and the joints or
  transform held still. The same two no longer keep the shadow of another scene's mesh when one
  renderer draws both, and a skinned mesh given other joints or weights is uploaded again.
- Instanced meshes no longer vanish, keep an old camera or show another scene's geometry when a
  scene drawn or warmed (`Renderer::warm_scene`) by the same renderer holds a different mesh under
  the same `NodeId`. The GPU culler now writes a batch's instances again when its instance buffer
  was replaced, and an opaque render bundle recorded with a batch that is gone is never replayed.
- `Renderer::warm_scene` completes while another scene is on screen. With more instanced, batched or
  skinned meshes under the same `NodeId`s than the budget allows per call, each frame and each call
  took the other's buffers away, so it never finished and both were uploaded again every time. It
  now leaves what the last frame drew alone, and the meshes in its way are uploaded when the warmed
  scene is first drawn.
- With GPU culling on (`compute`), an instanced or batched mesh that was drawn on the CPU path for
  a while, as a translucent one is, gets its own color and placement back when it is opaque again.
  It used to keep the instances written in between, or those of another scene's mesh.

### Performance — Mixed-Precision `f16` PBR BRDF, `subgroupOr` Scalarized Light Loop & `CoatedSurface` Profile

- Extended adapter-masked `SHADER_F16` (`enable f16;`) into all four forward PBR fragment profiles (`mesh/lean_brdf_wgsl.rs`, `mesh/coated_f16_wgsl.rs`, `mesh/wgsl_f16.rs`) and `SkinnedMeshPass` (`skinned/lean_shaders.rs`), keeping `world_pos`, shadow coords, UVs, and the multi-light radiance accumulator in `f32` (`51.3–56.0 dB` PSNR parity vs `f32`).
- Added adapter-masked `SUBGROUP_FEATURES` (`wgpu::Features::SUBGROUP`), `supported_subgroup_features`, `supports_subgroups`, `GpuContextOptions::with_subgroups(bool)`, `RelicConfig::with_subgroups(bool)`, `RelicFrame::supports_subgroups`, and `bench_engine --subgroups` (`wgpu::Features::empty()` default), scalarizing clustered point-light bitmasks via uniform-control-flow `subgroupOr` (`99.0 dB` bit-identical parity).
- Automatically split `MeshShadingProfile::Physical` into `CoatedSurface` (`mesh/coated_wgsl.rs`, `10` instance attrs = `160 B`, `32`-float `VertOut` for `clearcoat`/`wetness`/`sheen`/`glints`/`DetailMap`/`Parallax`/`hex_tiling` without `transmission`/`translucency`/`anisotropy`/`iridescence`) vs `FullPhysical`, delivering `1.1837×` geomean full-frame speedup across all 19 `bench_engine` configs (`native 2560×1440 TAA`: `20.848 -> 16.743 ms`, `-19.69%`).

### Features — Opt-In Interactive 2D Shallow-Water Ripple Simulation (`water-ripples`)

- Added the opt-in `water-ripples` Cargo feature across `relic-core`, `relic-render`, `relic`, and `relic-rune` (default OFF so default and WASM builds add `0` bytes; implies `water` in `relic-render`).
- Added `WaterRippleImpulse { world_xz, radius, strength }`, `WaterSurface::with_ripples_sim(bool)`, `WaterSurface::with_ripple_damping(f32)`, and `Scene::push_water_ripple(impulse)` (`crates/relic-core/src/{water,world/water,world/offscreen}.rs`) with monotonic deterministic sequencing.
- Added a `256 × 256` ping-pong `Rgba16Float` 5-tap Laplacian shallow-water wave simulation fragment pass (`crates/relic-render/src/water/ripples.rs`, `Features::empty()`, `Limits::downlevel_defaults()`, zero pipelines/VRAM/`0.000 ms` when unused) whose simulated heightfield and tangent-space slopes feed directly into `WaterPass`'s analytic Snell refraction, specular reflections, and `water-caustics`.
- Updated the `living-water` showcase scene (`examples/scenes/src/feature/living_water.rs`, enabled in `examples/rune-embed/Cargo.toml`) with live **Interactive ripples** and **Raindrops** toggles plus click-on-pool concentric ripple dropping.

### Features — Opt-In Analytical Cubic-Bezier Grass Blades (`grass-blades`) & `grass-meadow` Showcase

- Added the opt-in `grass-blades` Cargo feature (default OFF, zero default WASM size impact) across `relic-core`, `relic-render`, `relic`, `relic-rune`, and `relic-example-scenes`, introducing `GrassFieldConfig` and `GrassInteractor` (up to 4 dynamic spherical trampling interactors) on `Scene` (`Scene::with_grass` / `set_grass` / `grass` / `grass_mut`).
- Added lazily allocated `GrassPass` (`crates/relic-render/src/grass.rs`, `grass/wgsl.rs`) rendering tens of thousands of 7-vertex tapered Cubic-Bezier grass blades in a single instanced draw call (`0` vertex/instance buffers, `0` per-frame CPU uploads, `0` alpha-cutout overdraw, `wgpu::Features::empty()` + `Limits::downlevel_defaults()`) with deterministic GPU hash scatter, layered travelling wind gusts, radial trampling bend, analytic Bezier normals, CSM sun shadows, backlit subsurface tip translucency, and smooth distance fade.
- Added the `grass-meadow` (`"Wind Meadow"`) showcase scene in `examples/scenes` and `examples/rune-embed` featuring 65,000 golden-hour analytical Bezier grass blades parted by an orbiting heavy bronze sphere with live Blade count, Wind strength, Blade height, Trample sphere, and Wind & orbit controls (`0%` GPU when paused).

### Features — Opt-In Screen-Space Anamorphic Lens Flare & Chromatic Ghosts (`--features lens-flare`)

- Added opt-in `lens-flare` Cargo feature (default OFF = `0` KB default WASM bloat) across `relic-core`, `relic-render`, `relic`, and `relic-rune` with `LensFlareConfig` (`enabled`, `intensity`, `threshold`, `ghost_count`, `ghost_dispersal`, `halo_width`, `anamorphic_stretch`, `chromatic_distortion`, `Default` disabled + `with_*` builders) exposed via `PostProcessConfig::with_lens_flare` (respected by `PostProcessConfig::is_noop()`).
- Added lazy `LensFlareStage` (`crates/relic-render/src/post/lens_flare.rs`, `#![forbid(unsafe_code)]`, `Features::empty()`, `Limits::downlevel_defaults()`) piggybacking directly on `EffectComposer`'s bloom downsample/upsample pyramid (reading quarter-res `bloom_mips[1]` into 1/8-res `bloom_mips[2]` with free tent upsampling into HDR before tone mapping — zero extra scene pass, zero extra VRAM when bloom is active, zero pipelines and `0.000 ms` when disabled, `~0.15 ms` median @ 1440p Metal).
- Wired live **Lens flare** toggle and **Flare intensity** slider into the `sky-clouds` showcase scene (`examples/scenes/src/feature/sky_clouds.rs`, `examples/rune-embed`).

### Performance — Opt-In Motion-Bounded Planar Reflector & Water Reflection Caching

- Added opt-in `.with_cache_motion_threshold(position_eps, angle_rad_eps)` (default `None` = always redraw) and `.with_redraw_interval(frames)` (default `1` = every frame) builders on both `Reflector` and `WaterSurface` (`crates/relic-core/src/{offscreen,water}.rs`), plus `RenderStats::cached_reflections` telemetry.
- Added per-slot mirrored-camera + deterministic scene-signature reflection caching (`crates/relic-render/src/renderer/reflector_cache.rs`, wired into `offscreen.rs` and `water.rs`) that skips the entire offscreen reflection pass (`0` reflection draws) on stationary/micro-jitter cache hits or amortized skip frames while reprojecting through the cached mirrored camera and forcing immediate redraws on camera cuts (`> 5×` threshold or large angular jumps), target resizes, scene edits, or plane/config changes.

### Features — Colored / Stained-Glass Volumetric Beams & Room-AABB Raymarch Clipping

- **Colored / stained-glass volumetric spotlight gobo transmission (`crates/relic-render/src/post/{shafts,shafts_config,shafts_wgsl,froxel,froxel_sources}.rs`, `post/shaders/froxel.rs`, `renderer/{lighting,postfx}.rs`):**
  - Wired `GoboAtlasCache` (`gobo_atlas` + `GpuSpotGobo` projection/tile matrices and `LightShaftSources::with_gobo` / `FroxelFogSources::with_gobo`) into both `ShaftStage` (`wgpu::Features::empty()`, `Limits::downlevel_defaults()`) and `FroxelStage` (`--features compute`), allowing any `SpotLight::with_gobo` to project multi-colored stained-glass and cookie volumetric beams through the air across single-gobo and packed multi-gobo atlases with zero texture fetches when `gobo_slot < 0`.
- **Analytic room / portal AABB volumetric clipping (`LightShaftConfig::with_bounds` & `FroxelFogConfig::with_bounds`):**
  - Added optional world-space `bounds: Option<([f32; 3], [f32; 3])>` (`with_bounds` / `without_bounds`, default `None`) to `LightShaftConfig` and `FroxelFogConfig`, performing division-by-zero-safe analytic ray-AABB slab clipping (`intersect_aabb`) in `shafts_wgsl.rs` and `froxel.rs` to clamp `[t_start, t_end]` strictly inside a room or portal volume (eliminating exterior wall/window shaft leakage and skipping raymarch/lighting steps on rays outside the room).
- **`light-shafts` showcase scene (`examples/scenes/src/feature/light_shafts.rs`, `examples/rune-embed`):**
  - Added live **Stained-glass gobo** (procedural `256 × 256` Gothic cathedral rose window projecting separated ruby, sapphire, emerald, gold, and amethyst beams through the colonnade) and **Room bounds clip** toggles.

### Features — Analytic Snell Water Refraction & Underwater Snell's-Window TIR

- **Analytic Snell's-law water refraction (`crates/relic-render/src/water.rs`, `water/wgsl.rs`, `water/wgsl_caustics.rs`, `depth_copy.rs`):**
  - Upgraded `WaterSurface` refraction from UV-offset perturbation to physically grounded air-to-water Snell's-law refraction (`refract(-view, normal, 1.0 / 1.333)`) projected through the water column depth with 1-step depth refinement and bilinear-footprint depth/height validation (`SceneDepthCopy` resolves the minimum depth across all MSAA samples so foreground reeds, pillars, and above-water rims never halo or bleed into refracted water).
- **Underwater viewing & Snell's-window Total Internal Reflection (TIR):**
  - Enabled double-sided water rendering (`cull_mode: None`) with `@builtin(front_facing)` underwater shading: inside the `48.6°` critical angle (`sin(theta_c) = 1 / 1.333`), rays refract cleanly out into the sky and above-water world (**Snell's window**); outside the critical angle, exact critical-angle Fresnel transitions smoothly into **Total Internal Reflection** reflecting the underwater floor and caustics with Beer-Lambert depth absorption.
- **`living-water` showcase (`examples/scenes/src/feature/living_water.rs`):**
  - Added a **Camera** (`Poolside` / `Underwater`) view selector and **Refraction** (`0.0..=1.0`) slider to inspect both above-water analytic mosaic floor refraction and underwater Snell's window + TIR.

### Performance — Parallel Native Pipeline Pre-Compilation

- Parallelized cold-start pipeline pre-compilation in `EffectComposer::warm_pipelines` (`crates/relic-render/src/post/warm.rs`) and `Renderer::warm_scene` (`crates/relic-render/src/renderer/warm.rs`) across `std::thread::scope` worker threads capped to `min(available_parallelism, 6)` on native targets (`crates/relic-render/src/parallel_compile.rs`, `#![forbid(unsafe_code)]`, zero new crates), while keeping `wasm32` sequential with zero extra overhead.
- Batched independent post-processing stage builds (Composite, FXAA, SSAO, VBGI, Bloom wide prefilter, Outline mask/overlay, Contact Shadows, Radiance Cascades, SSR, Light Shafts, Froxel Fog, Bokeh, TAA, SMAA) and mesh/depth/shadow/atmosphere pipelines (`~2.4×` faster uncached Metal cold start, `~2.8×` faster warm Metal cache on Apple M5 Metal).

### Fixes — Temporal & Spatial Stability Across Volumetric Clouds, SSAO, VBGI, SSR, Light Shafts & Terrain

- **SSAO & VBGI distant-slope diagonal hatching & bilateral depth scaling (`crates/relic-render/src/post/shaders/{ssao,ssao_f16,vbgi,vbgi_f16,composite}.rs`, `post/contact.rs`):**
  - Switched `ssao` depth-pyramid generation (`mip 0` and `mips 1..3`) from rotated-grid `min(d_a, d_b)` subsampling to exact `(0, 0)` sub-texel linear `view_z` (halving `mip 0` depth fetches) and evaluated occlusion in `fs_ssao` against each pyramid texel's exact unprojected 3D point `dot(p_s - p_c, n)` with self-texel skipping and distance-proportional bias (`bias + 5e-4 * |view_z|`), eliminating 45° diagonal checkerboard hatching and false self-occlusion on tilted distant terrain/slopes across both `f32` and `shader-f16` paths.
  - Scaled cross-bilateral depth `sigma` proportionally with view distance (`max(..., 0.025 * |view_z|)`) across `ssao:blur`, `vbgi:blur`, and half/quarter-res bilateral upsampling (`composite`, `contact`), and added energy-preserving Karis inverse-luminance firefly weighting on indirect diffuse radiance in `vbgi:blur`.
- **Volumetric clouds temporal & spatial stabilization (`crates/relic-render/src/post/{clouds,clouds_wgsl}.rs`):**
  - Replaced uncorrelated white-noise ray jitter, `80%` active-Bayer overwrites, and tight 5-tap `min/max` clamping with a temporally invariant per-subpixel stratified `4×4` Bayer blue-noise dither, de-biased Bayer `quarter_tex` UVs + 4-tap Gaussian tent prefiltering, variance-guided `mean ± 1.65 * stddev` neighborhood clamping, exponential active-subpixel blending (`0.22` active, variance-clamped history retention on inactive subpixels, resetting on camera cuts and lighting/cloud slider changes), and a 2-tap rotated bilinear post-temporal composite filter.
  - Bandlimited cumulus billow ridges against low-elevation ray step length, blended detail erosion continuously toward identity as `detail_weight -> 0`, and widened low-horizon shell traversal (`22 km` with smooth far-span fade and `4×4` silhouette-safe march depth masking), eliminating speckles, temporal boiling, archway silhouette halos, and mid-sky cutoff seams while staying well under `1.0 ms` at `2560×1440`.
- **SSR, light shafts & CDLOD terrain ridge shimmer (`crates/relic-render/src/post/{ssr_wgsl,shafts_wgsl}.rs`, `terrain/wgsl.rs`):**
  - Anchored half-res SSR receiver sub-pixel selection and 5-tap spatial filter parity deterministically in space, smoothly attenuated stochastic VNDF cone jitter to zero in the near-mirror regime, and restricted full-res mirror bypass to smooth surfaces (`roughness < 0.075`) so normal-mapped glossy floors never shimmer at 60 Hz.
  - Upgraded volumetric light-shaft temporal reprojection from raw 1D-unblurred `min/max` clamping to a `mean ± 1.5 * stddev` variance clamp, switched CDLOD terrain horizon self-shadow marching from nearest-texel to bilinear height sampling, and replaced axis-aligned `sin * cos` terrain macro/micro detail waves with aperiodic 3-wave rotated harmonics.

### Performance — Opt-In Adapter-Masked `SHADER_F16` (`enable f16;`) Fast Path & `ssao:blur` / `bloom:prefilter` Tuning

- Added opt-in adapter-masked `SHADER_F16_FEATURES` (`wgpu::Features::SHADER_F16`), `supported_shader_f16_features`, `supports_shader_f16`, `GpuContextOptions::with_shader_f16(bool)`, `RelicConfig::with_shader_f16(bool)`, `RelicFrame::supports_shader_f16`, and `bench_engine --shader-f16` while keeping `wgpu::Features::empty()` as the library default across `GpuContext::headless()`, `GpuContextOptions::default()`, and `RelicConfig::new()`.
- Added automatic `enable f16;` WGSL fast paths (`post/shaders/{ssao_f16,vbgi_f16,bloom_f16}.rs`, `post/taa_wgsl_f16.rs`, `55.2–60.1 dB` PSNR parity vs `f32`) when `SHADER_F16` is enabled on the device—keeping depth, linear view-Z, 3D positions, and texture coordinates in `f32` while running SSAO tangent/occlusion/bilateral/temporal math, VBGI slice/bitmask/radiance/bilateral math, TAA Catmull-Rom/YCoCg neighborhood clamping/upscaling, and Dual-Kawase bloom prefilter/downsample/upsample in `f16` (`ssao:trace` `-17.8%`, `ssao:temporal` `2.3×` faster, `taa:resolve` upscaling `-6.0%`, `vbgi:trace` `-4.7%` vs `f32` on Apple M5 Metal).
- Vectorized and unrolled `ssao:blur` (`post/shaders/ssao.rs`) with single-clause upfront texture loads, zero-integer-cast `dot`-product 24-bit depth unpacking, and hoisted non-oblique fast-path projection (`1.108 -> 0.375–0.665 ms` at native `2560×1440`, `0.348 -> 0.097 ms` / `3.59×` faster at `50%` TAA upscaling), and folded Karis weights into pre-multiplied `vec4(g * kw, kw)` FMA accumulators in `bloom:prefilter` (`0.514 -> 0.099–0.169 ms`).

### Performance — CPU `prepare`/`cull` Speedup & Static Mesh Auto-Instancing

- **Static mesh auto-instancing (`124 -> 62` draw calls on the 196-mesh 128-light PBR benchmark):**
  - Grouped opaque `Mesh` items by `(pipeline_bucket, mat_tex_key, batch_order, solid, alpha_to_coverage)` before `depth_bucket` during `Renderer::prepare_for_mode` so separate static `Mesh` nodes sharing geometry, material textures, and pipeline automatically merge into one contiguous hardware-instanced draw call (keeping front-to-back ordering both within each instanced batch and across merged draws), with a regression test verifying `N` separate `Mesh` nodes sharing `MeshData` + `StandardMaterial` collapse into 1 draw call.
- **CPU `prepare` & `cull` (`~12×` faster `prepare_us`, `~13×` faster `cull_us` on `bench_engine`):**
  - Added variable-width `pulp` SIMD `Frustum::intersects_aabbs_batch` (`crates/relic-core/src/cull.rs`) and tiled 64-wide SoA frustum culling for regular `Mesh` nodes and shadow-atlas casters (`crates/relic-render/src/renderer/cull.rs`, `shadow_cache.rs`), deferring `GeoKey`, texture resolution, and transform decomposition until after culling.
  - Skipped redundant `LightClusters` re-binning and `1.32 MB` `queue.write_texture` uploads when only TAA subpixel jitter changes, precomputed slice depth bounds once per `LightClusterGrid::bin`, and replaced the per-tile `tx` inner loop with an analytical span (`crates/relic-render/src/light_clusters.rs`).
  - Replaced `MotionHistory`'s per-node `HashMap<NodeId, InstanceData>` with dense stamp-indexed `Vec` storage (`crates/relic-render/src/renderer/motion.rs`), added an untextured fast path to `resolve_mesh_textures`, fast-pathed root/identity-parent world transform decomposition, and cached active `GeoBatch` lookups across contiguous opaque items.

### Features — Opt-In Audio-Reactive Spectrum (`audio-reactive`) & `audio-pulse` Showcase

- Added the opt-in `audio-reactive` Cargo feature (default OFF, `0` bytes added to default WASM builds) across `relic-core`, `relic-render`, `relic`, `relic-rune`, and `relic-example-scenes`.
- Implemented `AudioSpectrum` (`crates/relic-core/src/audio_spectrum.rs`, `#![forbid(unsafe_code)]`, zero external crates): deterministic 128-point Hann-windowed radix-2 FFT (`from_pcm_samples`), 64 normalized frequency bins, summary bands (`bass`, `low_mid`, `high_mid`, `treble`, `rms`, `peak`, `beat_pulse`), exponential attack/release smoothing (`step_smoothing` / `smooth_toward`), and `Scene::{with_audio_spectrum, set_audio_spectrum, audio_spectrum}`.
- Implemented `GpuAudioSpectrum` (`crates/relic-render/src/audio_spectrum.rs`, `wgpu::Features::empty()`): dirty-tracked zero-allocation upload to a `64 × 1` `Rgba8Unorm` texture + 32-byte `RelicAudioUniform` bound at `@group(0) @binding(1..=3)` in `ShaderPass` with `relic_audio_bands()`, `relic_audio_energy()`, and `relic_audio_bin(u)` WGSL helpers (100% backwards-compatible with existing `ShaderMaterial` shaders; zero GPU resources when disabled).
- Added the `audio-pulse` (`"Audio Reactive"`) feature showcase scene in `examples/scenes` and `examples/rune-embed`: a cyber-occult audio visualizer chamber with a deterministic multi-track synth feeding `AudioSpectrum::from_pcm_samples`, a custom WGSL pulsing frequency-ring monolith, 64 instanced equalizer pillars, glowing `wide-lines` waveform arcs, bloom, and live **BPM**, **Bass Gain**, **Smoothing**, **Pattern**, and **Animate** controls (`0%` GPU when paused).

### Features — Opt-In GPU Geometry Clipmaps / CDLOD Terrain (`terrain-clipmaps`) & `terrain-cdlod` Showcase

- Added the opt-in `terrain-clipmaps` Cargo feature (default OFF, zero default WASM size impact) across `relic-core`, `relic-render`, `relic`, `relic-rune`, and `relic-example-scenes`, introducing `HeightField` (with deterministic procedural FBM + ridged-multifractal generator `HeightField::procedural`, bilinear `sample_height`, and `sample_normal`), `TerrainPalette`, and `TerrainConfig` (`Scene::with_terrain` / `set_terrain` / `terrain`).
- Implemented `TerrainPass` (`crates/relic-render/src/terrain.rs`, `terrain/wgsl.rs`, `#![forbid(unsafe_code)]`, `wgpu::Features::empty()`, `Limits::downlevel_defaults()`): static reusable nested morphing clipmap grid rings + 4 static L-trim variants snapped to `2×` camera XZ grid steps (zero per-frame CPU vertex rebuilds, zero cracks/popping), 16-bit heightmap packed into `RG` with precomputed analytic central-difference gradients in `BA` of an `Rgba8Unorm` texture, PBR Cook-Torrance GGX slope/altitude splat shading (sand/grass/rock/snow), directional sun CSM shadow sampling + horizon ridge self-shadowing, and distance fog / atmospheric aerial perspective (`~0.51 ms` median at `2560×1440` on Apple Metal; `0` pipelines, `0 B` VRAM, and `0.000 ms` when disabled).
- Added the `terrain-cdlod` (`"GPU Terrain"`) showcase scene in `examples/scenes` and `examples/rune-embed` featuring a 2 km sunlit alpine valley and ridged mountain range under Relic's Rayleigh/Mie `AtmosphereConfig` sky with live Max height, Sun elevation, Snowline, and Flyover/Orbit controls (`0%` GPU when paused).

### Demo (`examples/rune-embed`) — Comprehensive Render Settings Overlay

- Upgraded the `examples/rune-embed` quality pane into a scrollable **Render Settings** overlay (`settings_panel.rs`, `quality.rs`, `hud.rs`, `relic_config.rs`) toggled by the top-right `Quality · ...` pill, a dedicated **Settings** button, or `,` / `Q` (and closed with `Esc`), applying live across all showcase scenes with `occlude_orbit_and_hover` pointer/scroll occlusion.
- Added **Preset** (`Auto` / `Low` / `Medium` / `High` / `Ultra`), **Rendering** (`1×` / `4×` MSAA, `Off` / `FXAA` / `SMAA` / `TAA` + TAA Upscaling, `50%` / `67%` / `75%` / `100%` Render Scale, Compact HDR `Rg11b10Ufloat`), **Tone Mapping & Color** (`ACES` / `AgX` / `PBR Neutral` / `Reinhard` / `None` + `0.4..=2.5` Exposure slider), **Post-Processing** (Bloom, SSAO + `Full` / `Half` / `Quarter` resolution, VBGI, SSR, Contact Shadows, Film Grain, Vignette, GPU particle budget), and **Diagnostics** (Performance / GPU Timings HUD toggle + **Reset Defaults**).

### Instrumentation — Fine-Grained GPU Sub-Pass Timings, CPU Frame-Phase Timings, JSON Bench Diff & WASM Budget

- Added opt-in `GpuTimingDetail::{Coarse, Detailed}` (`Renderer::set_gpu_timing_detail`, `Renderer::set_detailed_gpu_timings`, default `Coarse`) with widened timestamp query pool capacity in `Detailed` mode, emitting fine sub-pass names (`ssao:depth-mip`, `ssao:trace`, `ssao:blur`, `ssao:temporal`, `vbgi:normals`, `vbgi:depth-mip`, `vbgi:trace`, `vbgi:blur`, `vbgi:temporal`, `ssr:surface`, `ssr:hiz`, `ssr:pyramid`, `ssr:trace`, `ssr:filter`, `ssr:composite`, `bloom:prefilter`, `bloom:down`, `bloom:up`, `taa:resolve`, `taa:present`, `shafts:*`, `dof:*`, `smaa:*`, `outline:*`, `rc:*`) with zero overhead when disabled.
- Added zero-allocation `CpuFrameTimings` (`prepare_us`, `cull_us`, `upload_us`, `encode_us`, `opaque_bundle_hit`, `compiled_pipelines`) on `RenderStats::cpu` (`wasm32`-safe with `#[cfg(not(target_arch = "wasm32"))]` clock gating) and `Renderer::compiled_pipeline_count`.
- Added `--detailed-timings` and `--json <path>` to `bench_engine`, plus `scripts/bench-diff.py` (Markdown delta table, per-pass deltas, geometric-mean speedup, and regression flagging) and `scripts/wasm-budget.sh` (`wasm32-unknown-unknown --release` default vs `--no-default-features` raw/gzip `.rlib` and `.wasm` size budget reporter).

### Performance — 4-Mip Linear-Depth VBGI, Motion-Gated Register-Unrolled TAA Resolve & Zero-Blit-Ping-Pong Bloom

- **VBGI (`1.86–2.41×` faster `vbgi` + `1.34–1.95×` faster `contact shadows` VBGI fold on Apple M5 Metal):**
  - Replaced full-resolution `4×` MSAA `depth_tex` striding and full-resolution `hdr_resolve` (`29.5 MB` at `2560×1440`) fetches in `VbgiStage` (`crates/relic-render/src/post/vbgi.rs`, `post/shaders/vbgi.rs`) with an MRT 4-mip `R32Float` linear view-Z pyramid (`mip 0` written alongside `fs_vbgi_normals` after trimming finite-difference unprojection from 5 to 3 `reconstruct_view_pos` calls; `mip 1` fused with a 4-tap bilinear firefly-clamped half-AO `Rgba16Float` `gi_rad_tex` and compact `Rgba8Unorm` `norm_half_tex`; exact `(0, 0)` sub-texel `mips 2..3`), 4-FMA zero-division raymarch position reconstruction, hoisted slice-invariant thickness dot products, unrolled `exp2` separable bilateral blur, and zero-spill bilateral upsampling in `post/contact.rs` & `post/shaders/composite.rs` (`qtr VBGI`: `1.875 -> 0.778 ms`, `half VBGI`: `4.202 -> 2.260 ms` at `2560×1440 4×` MSAA).
- **TAA Resolve & Temporal Upscaling (`1.67–2.61×` faster `taa resolve` on Apple M5 Metal):**
  - Gated `4×` MSAA `depth_tex` `3×3` closest-depth dilation and `velocity_tex` fetches on `camera_reprojects` (`TaaUniforms::flags[3]`) + `1×` `motion_depth_tex`, short-circuited 5-tap bilinear `catmull_rom` history sampling to a single exact `textureLoad` when `|motion_px| < 1e-3`, unrolled `3×3` YCoCg neighborhood accumulation into register-resident SSA helpers (eliminating Naga/MSL local-array stack spills), and evaluated `fs_taa_upscale` `catmull_rom(color_tex)` lazily only on disoccluded/fresh pixels (`crates/relic-render/src/post/taa_stage.rs`, `post/taa_wgsl.rs`; `native 1440p TAA`: `1.433 -> 0.647 ms`, `Rg11b10`: `1.267 -> 0.587 ms`, `67% upscale`: `1.516 -> 0.783 ms`, `50% upscale`: `1.504 -> 0.899 ms`).
- **Dual-Kawase HDR Bloom (`2.09–2.30×` faster `bloom` on Apple M5 Metal):**
  - Consolidated bloom mip levels into a single multi-mip `wgpu::Texture`, cached `BloomUniformKey` on `BloomAttachments` so steady-state frames upload `0` UBO bytes instead of interleaving `MTLBlitCommandEncoder` staging writes between every mip render pass, specialized `fs_bloom_prefilter_wide` (`skipped == 1`) from 20 overlapping taps down to the 13 unique Dual-Kawase taps, and switched bloom sampling to explicit `textureSampleLevel(..., 0.0)` (`crates/relic-render/src/post/bloom.rs`, `post.rs`; `native 1440p`: `0.684 -> 0.308 ms`, `Rg11b10`: `0.578 -> 0.251 ms`, `67% upscale`: `0.450 -> 0.197 ms`, `50% upscale`: `0.467 -> 0.203 ms`).

### Features — Opt-In Temporal Volumetric Sky Clouds (`volumetric-clouds`) & `sky-clouds` Showcase

- Added the opt-in `volumetric-clouds` Cargo feature (default OFF, zero default WASM size impact) across `relic-core`, `relic-render`, `relic`, `relic-rune`, and `relic-example-scenes`, introducing `VolumetricCloudConfig` (`Scene::with_volumetric_clouds` / `set_volumetric_clouds`) and `VolumetricCloudSources` (`EffectComposer::set_volumetric_clouds`).
- Implemented `CloudStage` (`crates/relic-render/src/post/clouds.rs`, `post/clouds_wgsl.rs`, `wgpu::Features::empty()`, `Limits::downlevel_defaults()`, Chrome Tint WGSL paren-safe): a coherent 1/16th-pixel (`4×4` Bayer) `width/8 × height/8` volumetric cloud raymarcher with half-resolution `prev_view_proj * inv_view_proj` temporal reprojection (`is_camera_cut` reset), multi-octave billowy cloud shape + detail erosion, Beer–Lambert transmittance + powder attenuation + dual-lobe Henyey–Greenstein silver-lining scattering, and depth-masked sky-only compositing (`0.424 ms` median at `2560×1440` on Apple Metal; `0` pipelines, `0 B` VRAM, and `0.000 ms` when disabled).
- Added the `sky-clouds` (`"Volumetric Clouds"`) feature showcase scene in `examples/scenes` and `examples/rune-embed` with live Coverage, Density, Sun elevation, and Wind speed controls.

### Features — Stereoscopic XR Rendering (`xr`) & OpenXR Runtime Bridge (`relic-xr`)

- Added safe off-axis stereoscopic XR math and input primitives to `relic-core` (`#![forbid(unsafe_code)]`): `XrFov` (OpenXR radian tangent frustum bounds + right-handed `0..=1` depth projection matrix), `Projection::AsymmetricPerspective`, `Camera::from_xr_view`, `XrPose`, `XrEye`, `XrView`, `XrStereoViews`, `XrHand`, `XrButtons`, and `XrControllerState`, plus exact off-axis frustum support in clustered light culling (`LightClusters`) and Hi-Z occlusion culling.
- Added the opt-in `xr` Cargo feature (default OFF, zero default WASM size impact) across `relic-render`, `relic`, and `relic-rune`, introducing `EyeTarget`, `StereoTarget`, `StereoOffscreenTargets`, `StereoSwapchainAttachments`, `StereoComposer`, `StereoDisplayMode`, `StereoCompositePass` (Side-by-Side and Dubois Red-Cyan Anaglyph), `Renderer::{encode_stereo_into, encode_stereo_with_composer, encode_stereo_with_stereo_composer}`, `EmbeddedViewport::encode_stereo_frame`, `ViewportPool::encode_slot_stereo`, and `RelicFrame::present_stereo_scene` — preparing scene lighting and the `ShadowAtlas` **once per stereo frame** across both eyes inside a single `wgpu::CommandEncoder`.
- Added the standalone `crates/relic-xr` runtime bridge crate (`XrConfig`, `XrSession`, `XrFrame`, `XrBackend`, `XrReferenceSpace::{Local, Stage}`, `XrActions`), pairing a 100% safe CI-testable `HeadlessXrBackend` / `MockXrSession` with an opt-in `--features openxr` dynamic-loader `OpenXrBackend` (`XR_KHR_vulkan_enable2` + zero-copy `wgpu-hal` Vulkan swapchain wrapping).
- Added the `stereo-xr` ("Stereo & XR") showcase scene in `examples/scenes` and `examples/rune-embed` with an interactive **VR Simulator Mode** (default) alongside `Orbit Camera`: standing 6-DoF head pose (`1.65 m` `STAGE` height) with damped drag-to-look and `WASD`/arrow locomotion, pointer-driven 6-DoF left/right/mirrored hand controller laser aiming (with per-eye Side-by-Side ray unprojection), raycast target highlighting with surface-snapped reticle dots, click/`Space`/toggle trigger & grab interaction (`XrControllerState::trigger`, `squeeze`, `buttons`) on orbs, floating crystals, and the astrolabe core, live telemetry readouts, plus view mode (`Side-by-Side`, `Red-Cyan Anaglyph`, `Left Eye`, `Right Eye`), IPD (`0..=100 mm`), and temporal FOV asymmetry controls.

### Performance & Rendering — Roughness- & Normal-Map-Aware 1-spp Stochastic GGX Hi-Z Temporal SSR

- Upgraded `SsrSurfacePipeline` (`crates/relic-render/src/post/ssr_surface.rs`, `post/ssr_surface_wgsl.rs`, `renderer/postfx.rs`) to a compact `4 B/px` `Rgb10a2Unorm` octahedral-normal + roughness target (`-50%` normal-target bandwidth vs `Rgba16Float`) with full material parity (`normal_tex`, `roughness_tex`, `ao_tex`, physical material wetness/puddles `with_wetness`, `clearcoat`, `ior`, dithered `Lod` cross-fade, mip-coverage alpha cutout, backface culling, and a lazy `@group(2)` `DetailMap` / `Parallax` / `hex_tiling` variant), allocating `0 B` VRAM and `0` GPU passes when `ssr.enabled` is `false`.
- Upgraded `SsrStage` (`crates/relic-render/src/post/ssr.rs`, `post/ssr_wgsl.rs`, `SsrConfig::with_temporal`) to half-resolution (`1/4` rays) 1-spp Heitz 2018 GGX VNDF importance-sampled raymarching over a 4-mip half-res `R32Float` Hi-Z pyramid (eliminating the full-screen `Depth32Float` copy pass) + 5-tap checkerboard Spatial GGX BRDF ray reuse + virtual-depth / TAA-velocity temporal reprojection & variance-guided `3×3` YCoCg neighborhood clamping (`1.94–2.21×` faster `ssr` pass on Apple M5 Metal: `4.128 -> 2.092 ms` at `2560×1440 1×`, `4.559 -> 2.065 ms` at `2560×1440 1× + TAA`, and `1.196 -> 0.613 ms` at `1280×800 1×`), plus the `wet-reflections` (`"Wet Floor & SSR"`) feature showcase scene in `examples/scenes` and `examples/rune-embed`.

### `relic-rune` — Lean WASM Dependencies, Pinch-to-Zoom Parity, Zero-Rebuild Occlusion & Config Ergonomics

- Switched `crates/relic-rune/Cargo.toml` to `relic = { ..., default-features = false, features = ["physics"] }` with opt-in `postfx-extended`, `postfx-cinematic`, `wide-lines`, `foliage-wind`, and `water-caustics` feature pass-throughs so slim `wasm32` apps depending on `relic-rune` no longer pull `relic-render/postfx-extended` unconditionally via Cargo feature unification.
- Added trackpad/touchscreen pinch-to-zoom (`on_magnify_handler`) to retained `Scene3d` / `canvas3d` viewports (`live_only`, zero UI rebuilds), added `on_magnify_handler` absorption to `occlude_orbit` and `occlude_orbit_and_hover`, and fixed missing `tx.live_only()` on `occlude_orbit_and_hover` drag/wheel handlers so floating HUD panels never trigger spurious Rune UI tree rebuilds.
- Added `RelicConfig::with_hdr_compact(bool)`, `RelicConfig::render_scale(f32)`, and `RelicFrame::{layer_format, supports_hdr_compact, reset_taa_history}` helpers, coalesced consecutive `Orbit`/`Pan`/`Zoom` mailbox events to `O(1)` per frame, and reused a scratch buffer for hovered-key snapshot publishing.

### Performance — Granular Opt-In Cargo Features for Lean WASM Builds

- Gated seven optional GPU render passes and their embedded WGSL shaders in `relic-render` (forwarded by `relic`) behind **default-ON** Cargo features: `water`, `decals`, `splats`, `skinned`, `vat`, `atmosphere`, and `reflector` (extracting the shared `SceneDepthCopy` helper into `depth_copy.rs` so `water` and `decals` remain independent).
- Existing callers using default features experience zero API or behavior change, while lean WebGPU/WASM embedders using `default-features = false` drop unused render passes and WGSL shaders (`-1.84 MiB` / `-20.5%` on `librelic_render.rlib`, `-248.5 KB` raw / `-74.7 KB` gzipped on a linked WebGPU `wasm32` binary beyond `postfx-extended`, for `-327.8 KB` raw / `-100.2 KB` gzipped total vs default).

### Features — Opt-In GPU Foliage Wind (`foliage-wind`) & Underwater Caustics / Shoreline Foam (`water-caustics`)

- Added the opt-in `foliage-wind` Cargo feature (default OFF, zero default WASM size impact) across
  `relic-core`, `relic-render`, and `relic`, introducing `WindConfig` (`Scene::with_wind`) and
  `StandardMaterial::with_wind_sway(f32)` to animate both `Mesh` and `InstancedMesh` foliage
  directly in the vertex shader (root-anchored multi-frequency trunk sway, travelling world-space
  gust waves, and high-frequency leaf flutter at 0% CPU cost).
- Added the opt-in `water-caustics` Cargo feature (default OFF, zero default WASM size impact;
  implies `water`) across `relic-core`, `relic-render`, and `relic`, introducing
  `WaterSurface::with_caustics(f32)` and `WaterSurface::with_shoreline_foam(f32)` with dual-layer
  animated Voronoi/wave underwater caustics, spectral Beer-Lambert depth absorption, and depth-based
  shoreline contact foam in `WaterPass`.
- Added the `living-water` ("Wind & Water") showcase scene in `examples/scenes` and
  `examples/rune-embed` featuring instanced swaying foliage around a sunlit stone pool with live
  Rune UI sliders for wind strength, gust speed, caustics intensity, and shoreline foam.

### Performance — Specialized Tone-Mapping Composite & 4-Mip Linear-Depth Pyramid SSAO

- Specialized `EffectComposer`'s tone-mapping composite shader per `(CompositeAoMode, ToneMapping, bloom, write_luma, vignette, grain)` key (`crates/relic-render/src/post/shaders/composite.rs`, `post/composite.rs`), eliminating an eager `select(..., bilateral_upsample_ao(...), ...)` evaluation that ran full-screen `2×2` bilateral depth upsampling (`9` `textureLoad`s + `4` `exp()`s per pixel) even when native-resolution SSAO was active, dropping unused `ao_tex` / `bloom_tex` / `depth_tex` fetches and dead tone-mapper/VBGI branches, and switching AgX to Horner form (`2.5–2.8×` faster `tone map` pass: `0.459 -> 0.171 ms` at `2560×1440` and `1.009 -> 0.369 ms` at `3456×2234` Retina on Apple M5 Metal, `PSNR > 116 dB`).
- Added a half-resolution 4-mip `R32Float` linear view-Z pyramid (`SSAO_DEPTH_MIP0_BODY_WGSL` + `SSAO_DEPTH_DOWN_BODY_WGSL`, foreground-preserving diagonal mip-0 prefilter + rotated-grid downsampling under `wgpu::Features::empty()`) paired with a branchless `1 + 9`-tap screen-projected SSAO kernel, 2-winner normal reconstruction, and non-eager separable bilateral blur (`crates/relic-render/src/post/ssao.rs`, `post/shaders/ssao.rs`, `post/contact.rs`) so wide occlusion taps hit L1 cache instead of striding across full-res `4×` MSAA depth (`1.9–2.3×` faster `ssao` at `4×` MSAA and `2.0–2.2×` faster `ssao` on the `128-Light PBR Grid` benchmark on Apple M5 Metal).

### Performance & Rendering — Single-Tile Octahedral Point-Light Shadows & Opt-In PCSS

- Replaced 6-face cube point-light shadow maps with single-tile dual-hemisphere octahedral shadow
  maps in `ShadowAtlas`, `ShadowPass`, `SkinnedMeshPass`, `VatMeshPass`, `mesh/shadow_wgsl.rs`,
  and `post/shaders/froxel.rs`, freeing `5` of `16` atlas tiles per shadow-casting point light
  (allowing up to `16` simultaneous shadowed point lights, or `3` CSM cascades + `1` point light
  in a `2×2` `2048×2048`-per-tile grid instead of `3×3`) and cutting `bench_engine` shadow-map GPU
  time from `0.80–1.54 ms` (typical `1.12 ms`) to `0.64–0.68 ms` (`0.66 ms` median) on Apple M5
  Metal with zero cubemap face seams.
- Added opt-in PCSS contact-hardening soft shadows via `shadow_light_radius` (`0.0` default,
  `with_shadow_light_radius` builder on `DirectionalLight`, `PointLight`, and `SpotLight`) using
  an 8-tap IGN-rotated `textureLoad` blocker search in `mesh/shadow_wgsl.rs` with zero extra
  shader cost when disabled.

### Performance — Temporal Light Shafts, Planar Reflector Distance Culling, Opt-In `Rg11b10Ufloat` HDR & Zero-Cost HDR Bypass

- Added `LightShaftConfig::with_temporal(bool)` (`post/shafts.rs`, `post/shafts_wgsl.rs`) fusing
  per-frame IGN phase jitter, motion-reprojected half-res history accumulation, and `3×3`
  neighborhood clamping into the vertical blur pass (`-34%` to `-39%` `light shafts` GPU time with
  24 temporal steps matching 48-step smoothness).
- Added `Reflector::with_max_draw_distance(f32)` and `WaterSurface::with_max_draw_distance(f32)`
  distance culling for planar reflection passes plus a fast 4-tap Dual-Kawase rotated-quad filter
  in `ReflectorPass` for smoother rough/scaled reflections.
- Added opt-in `Rg11b10Ufloat` compact HDR (`HDR_COMPACT_FEATURES`,
  `GpuContextOptions::with_hdr_compact`, `TargetFormats::hdr_compact`,
  `PostProcessConfig::with_hdr_compact`) masked against `adapter.features()` with graceful
  `Rgba16Float` fallback (`-10%` to `-13%` bloom/TAA resolve bandwidth), and
  `PostProcessConfig::is_noop()` so `EmbeddedViewport` bypasses HDR/composite overhead when all
  post stages are disabled.

### Features — Lean Opt-In Graphical Primitives (`wide-lines`, `postfx-cinematic`, Double-Sided `ShaderDrawCall`)

- Added `ShaderDrawCall::with_double_sided(bool)` and GPU regression coverage verifying both
  `ShaderDrawCall` and `ShaderMaterial::with_double_sided(true)` render back faces and support
  `@builtin(front_facing)` in fragment-only WGSL in a single draw call.
- Added the opt-in `wide-lines` Cargo feature (default OFF, 0 bytes in default/WASM builds)
  providing `WideLinePass`, `WideLineSegment`, `WideLineUniforms`, `push_wide_polyline`,
  `push_wide_polyline_world`, and `LineSegments::{polyline, with_width_px, with_width_world, with_emissive}`
  — hardware-instanced screen-space anti-aliased capsule polylines with round caps and HDR emissive
  bloom radiance using only `wgpu::Features::empty()`.
- Added the opt-in `postfx-cinematic` Cargo feature (default OFF, 0 bytes in default/WASM builds)
  providing `CinematicPostConfig` (`PostProcessConfig::with_cinematic`) as a lazy display-space
  `EffectComposer` stage supporting radial 3-tap chromatic aberration, CRT scanlines / RGB phosphor
  triad grid / barrel curvature, and camera/velocity motion blur (reusing `taa_velocity`'s
  `Rg16Float` velocity buffer when TAA is active or depth-reprojected camera motion otherwise).
- Added the `neon-crt` (**Neon Lines & CRT**) interactive showcase scene to `examples/scenes` and
  `examples/rune-embed` demonstrating `wide-lines` GPU AA emissive polylines, a single-draw
  double-sided `ShaderMaterial` hologram (`@builtin(front_facing)`), `postfx-cinematic` controls,
  and a single-tile octahedral point light with PCSS contact-hardening shadows.

### Performance — Lean `StandardMaterial` PBR Shader Permutations, On-Demand `HiZPyramid` & `1×` Web Studio Default

- Added automatic lean `StandardMaterial` WGSL shader permutations (`MeshShadingProfile::LeanUntextured`
  and `MeshShadingProfile::LeanTextured` in `crates/relic-render/src/mesh/lean_wgsl.rs`) selected
  per draw by `Renderer` with zero public API changes whenever extended `PhysicalMaterial` lobes
  (`clearcoat`, `sheen`, `transmission`, custom `ior != 1.5`, `translucency`, `anisotropy`,
  `iridescence`, `wetness`, `glints`, `shadow_catcher`, and `surface_detail`) are inactive — shrinking
  `VertOut` from `12` locations (`44` floats) to `6` (`19` floats) / `8` (`26` floats), cutting the
  per-fragment BRDF surface from `34` to `17` floats, and eliminating `@group(1)` `1×1` fallback
  texture fetches and lightmap UV stream binds on untextured meshes (`2.4×` faster `scene` pass on
  `RelicSculpture` and `31–39%` faster `128-Light PBR Grid` / `scene opaque` on Apple M5 Metal).
- Skipped `HiZPyramid` allocation and full-screen compute reduction in `Renderer` (`gpu_cull.rs`)
  when no GPU-culled `InstancedMesh` / `BatchedMesh` batches are drawn in the camera view (saving
  `~1.0–2.1 ms/frame` on regular `Mesh`-only scenes at `4×` MSAA Retina resolutions).
- Updated `examples/rune-embed` (`relic_config.rs`, `quality.rs`) to start from `RelicConfig::web()`
  and `1×` single-sample HDR + `FXAA` on `wasm32` `QualityPreset::High` (keeping `4×` MSAA on native
  desktop and preserving the quality pane's manual MSAA switch).
- Fixed a cross-scene `GeoBatch` collision where `Renderer::warm_scene` pre-warmed
  `GeoKey::Instanced(NodeId)` batches (including unused base batches for LOD-enabled instanced
  meshes) without recording `instanced.states`, allowing a subsequent scene sharing the same
  `NodeId` to reuse the previous scene's vertex/index buffer: `GeoBatch` now stores its backing
  `geo_key` so `sync_instanced`, `sync_instanced_gpu`, `upload_instanced_lod_tier`, and
  `warm_geometry_batch` evict mismatched geometry, and `warm_scene` warms only `InstancedLod` tiers
  for LOD-enabled instanced meshes.

### Bug Fixes — Chrome/Dawn WebGPU Validation (`HiZPyramid` / `SpdMipGenerator` Aliasing & `RenderBundle` `StencilReadOnly`)

- Allocated a distinct 1×1 dummy tail texture per destination slot (`[wgpu::TextureView; 4]`) in
  `HiZPyramid` (`relic-hiz-dst-bg`) and `SpdMipGenerator` (`relic-spd-bg`) so partial tail passes
  (`num_mips < 4`) no longer bind the same texture subresource to multiple `WriteOnly` storage
  bindings.
- Set `stencil_read_only: !self.formats.depth.has_stencil_aspect()` on
  `relic-opaque-render-bundle` (`crates/relic-render/src/renderer/bundles.rs`) so depth-only
  targets (`Depth32Float`) match Chrome/Dawn's `StencilReadOnly (1)` render-pass state in
  `ExecuteBundles`. Both fixes resolve Chrome WebGPU `GPUValidationError`s that invalidated the
  frame's command buffer and rendered a black screen.

### Performance — Restore `opt-level=s` SIMD Vectorization in `scripts/web-build.sh`

- Stopped forcing Rune's `--size` (`opt-level=z`) by default in `scripts/web-build.sh`, which
  disabled LLVM loop vectorization (`+simd128`) and hurt per-frame 3D studio throughput on the
  web. Release web builds now keep Rune's default `opt-level=s` alongside `lto=fat` and
  `panic=abort` (callers can still pass `--size` explicitly).

### Performance — `postfx-extended` Feature Gate for Heavy Post-FX Stages

- Gated the extended lazy post-processing GPU stages (`BokehStage`, `ShaftStage`, `SmaaStage`,
  `SsrStage`) and their embedded WGSL shaders behind a default-on `postfx-extended` Cargo feature
  in `relic-render` (forwarded by `relic`). All public `*Config` types and `EffectComposer` methods
  remain unchanged; disabling `postfx-extended` via `default-features = false` omits those stages
  and WGSL strings from slim `wasm32` builds.

### Performance — Optional `relic-physics` Feature Gate

- Made `relic-physics` an optional `compute`-only dependency in `relic-render` and gated
  `relic::physics` behind a default-on `physics` feature in `relic` (`default = ["physics"]`), so
  non-physics applications (such as slim `wasm32` builds using `default-features = false`) skip
  compiling and linking `relic-physics` completely.

### Performance — `TargetFormats::single_sample()` & `RelicConfig::web()` Fast-Cold-Start Preset

- Added `TargetFormats::single_sample()` (`1×` MSAA) in `relic-render` and `RelicConfig::web()`
  in `relic-rune` (`1×` MSAA + HDR Bloom + `FXAA`, with `SSAO` and selection outlines disabled by
  default) to reduce WebGPU Frame-1 pipeline compilation and multisampled HDR target overhead.

### Performance — Web Cold Start (`--size` Release Builds & Parallel `index.html` Boot)

- Defaulted release builds in `scripts/web-build.sh` to Rune's `--size` preset (`opt-level=z`,
  fat LTO, single CGU, `panic=abort`, plus `wasm-opt -Oz` when installed) unless `--dev` or
  `--size` is already specified, shrinking the shipped `wasm32` bundle and browser compile time.
- Parallelized `examples/rune-embed/web/index.html` boot so `import('./app.js')`,
  `fetch('./app_bg.wasm')`, and `fetch('./Inter-SemiBold.ttf')` start immediately alongside
  `navigator.gpu.requestAdapter()` and stream-compile via `init({ module_or_path: wasmPromise })`.

### Performance — `relic-rune` Minimal `rune` Dependency Features

- Disabled `rune` default features on `relic-rune` (`default-features = false`) so downstream
  applications — especially size-sensitive `wasm32` builds — are no longer forced via Cargo feature
  unification to link Rune's optional codecs, SVG rasterizer (`resvg`), Hunspell spellchecker,
  media/video pipeline, or embedded fonts unless they opt in on their own `rune` dependency.

### Performance — GPU `TextureBudget` Downsampling, Single-Encoder Bakes & `StagingBelt` Uploads

- Replaced render-thread CPU texture downsampling for `TextureBudget::with_max_texture_dim` with
  GPU downsampling (`MipGenerator::encode_downsample_into` + normal-map re-normalizing fragment pass
  and `--features compute` SPD path) recorded onto the frame's shared `CommandEncoder` (keeping CPU
  fallback for compressed or over-limit textures).
- Wired IBL (`DummyIbl`, `IblCache`), procedural `AtmosphereState` IBL, LTC area-light LUT,
  fallback shadow/mesh init, and spot `GoboAtlasCache` blits onto the frame's shared
  `CommandEncoder` so frames triggering bakes still execute in a single `queue.submit`.
- Added `wgpu::util::StagingBelt` ring-buffer dynamic uploads owned by `Renderer`
  (`staging_belt_chunk_size`, `set_staging_belt_chunk_size`, `recall_staging_belt`) across scene
  and `EffectComposer` post-FX passes (`upload.rs`), finishing and recalling on submit cleanly
  across multi-viewport, offscreen, and headless paths.

### Performance — GPU-Driven Frustum & Hi-Z Indirect Instance Culling (`compute`)

- Added `HiZPyramid` (`crates/relic-render/src/compute/hiz.rs`, re-exported in `relic_render` and
  `relic::prelude` under `--features compute`): SPD-style workgroup shared-memory hierarchical
  max-Z compute depth pyramid (`R32Float`, `w/2 × h/2` down to `1 × 1`, up to 4 mip levels per
  dispatch within `wgpu::Features::empty()` and `Limits::downlevel_defaults()`, conservative odd
  border-texel folding, `1×` and `4×` MSAA `Depth32Float`, timed as `"hiz pyramid"` in `GpuTimings`).
- Added GPU-driven persistent instance transform composition, 6-plane frustum + Mara-McGuire 2D
  sphere silhouette `HiZPyramid` occlusion culling, atomic visibility-index compaction, and zero-readback
  `RenderPass::draw_indexed_indirect` rendering (`Renderer::set_gpu_culling` / `Renderer::gpu_culling`,
  default `true` when `compute` + `supports_compute` are available with seamless CPU SIMD frustum
  fallback otherwise; **13.3×** faster static and **2.33×** faster parent-moving 50k `InstancedMesh`
  occluded 3D+Shadow frames at `1920×1080` 4× MSAA on Apple M5, with two-phase zero-lag disocclusion).

### Performance — 20-Byte Compressed `GpuVertex`, Forsyth Vertex-Cache Optimizer & Single-Encoder Offscreen

- Compressed `GpuVertex` from `32 B` (`pos: [f32; 3]`, `normal: [f32; 3]`, `uv: [f32; 2]`) to `20 B`
  (`pos: [f32; 3]` `Float32x3`, `normal_oct: [i16; 2]` `Snorm16x2` octahedral normal, `uv_f16: [u16; 2]`
  `Float16x2` IEEE-754 half-float UV — `-37.5%` vertex fetch bandwidth, pure core WebGPU formats with
  `wgpu::Features::empty()` and no `shader-f16` required). Exposed deterministic CPU helpers
  `encode_oct_snorm16`, `decode_oct_snorm16`, `encode_f16`, and `decode_f16` in `relic-render`, and
  updated all mesh, shadow-cutout, SSR surface, and custom `ShaderPass` pipelines with branchless WGSL
  `decode_oct_normal`.
- Added Forsyth's linear-speed vertex-cache index optimizer in `relic_core::mesh_opt`
  (`MeshData::optimize_vertex_cache`, `optimize_vertex_cache_indices`, `compute_acmr`) to reorder
  triangle indices for GPU post-transform vertex cache locality while preserving triangle winding and
  invalidating cached BVHs.
- Consolidated offscreen rendering in `Renderer` to fold `CubeCamera` IBL convolution into the final
  face's command encoder and record nested-scene `RenderTarget`s into the frame's shared
  `CommandEncoder` where safe, eliminating redundant mid-frame `queue.submit` flushes.
- Added in-place chunk & hierarchy AABB refitting on `InstanceBvh` (`InstanceBvh::refit_all`,
  `InstancedMesh::refit_matrices`) so animating all instances without changing instance count updates
  bounds in `O(N)` without re-sorting or changing `InstanceBvh::id`.

### Added — Kinematic `CharacterController`, Projected `Decal` & 3DGS OIT + Compute SPD Mipgen

- **`relic-physics`: First-class kinematic `CharacterController`** (`CharacterController`,
  `CharacterControllerConfig`, `CharacterMoveInput`, extended `CharacterMoveResult` with
  `eye_position` and `stepped`, re-exported in `relic::prelude`): deterministic `dt`-driven
  capsule controller with exact-distance step-up (zero horizontal teleport lunge, flat-tread &
  walkable-slope support check), strictly vertical grounded settle and `step_height` step-down
  snap (zero lateral drift on sharp stair edges), and an analytic critically-damped vertical
  eye-height spring (zero horizontal lag, zero overshoot).
- **`relic-core` + `relic-render`: Projected `Decal` primitive & `DecalPass`** (`Decal`,
  `DecalEntry`, `Scene::add_decal` / `add_decal_to` / `decals` / `decal_mut`, `DecalPass` /
  `DecalUniforms` / `DecalGpu`, re-exported in `relic::prelude`): oriented `[-0.5, 0.5]^3`
  screen-space projected decal volumes with depth-buffer world reconstruction, box-edge and
  grazing-angle (`normal_fade`) falloffs, wetness sheen, `1×` and `4×` MSAA + HDR `EffectComposer`
  support (`Features::empty()`, `Limits::downlevel_defaults()`), TAA signature tracking, and lazy
  pipeline initialization (zero cost when `scene.decals().is_empty()`).
- **3DGS OIT / Hybrid Transparency & Compute SPD Mipgen**: added opt-in `SplatTransparencyMode`
  (`Sorted`, `WeightedOit`, `Hybrid`) and `SplatOitTargets` (skipping CPU/GPU radix sorting with
  zero camera-angle popping, pure `Features::empty()`), plus AMD FidelityFX SPD-style compute
  mipmap generation (`texture/spd.rs`, `--features compute`) for `Rgba8Unorm`/`Rgba16Float`.

### Added — Opt-in Screen-Space Radiance Cascades Dynamic GI (`--features compute`)

- Added `RadianceCascadesConfig` (`MIN_RADIANCE_CASCADES..=MAX_RADIANCE_CASCADES`, `3..=5` cascades,
  `intensity`, `probe_spacing`, `ray_step_scale`, `max_distance`, `sky_intensity`) and
  `PostProcessConfig::radiance_cascades` (`with_radiance_cascades`, `without_radiance_cascades`,
  default `None` = zero cost and zero GPU allocations), re-exported in `relic_render` and
  `relic::prelude`.
- Added a baseline-WebGPU compute hierarchical screen-space Radiance Cascades GI pipeline
  (`wgpu::Features::empty()`, graceful no-op fallback when `compute` is disabled or unsupported):
  builds a half-resolution HDR radiance + view-normal/depth pyramid (`1×` and `4×` MSAA), injects
  stateless coarse secondary bounce emission, dispatches coarse-to-fine direction-major cascades
  over disjoint 3D ray intervals with bilateral energy-preserving merging, projects cascade 0 into
  bilaterally filtered L1 Spherical Harmonics, and composites non-negative Geomerics L1
  clamped-cosine diffuse irradiance into linear HDR color before tone mapping (timed as
  `"radiance cascades"` in `GpuTimings`).

### Performance — Opaque Depth Pre-Pass & Z-Binned Clustered Forward+ Light Culling

- Added a fragment-free camera opaque depth pre-pass (`Renderer::set_depth_prepass` /
  `Renderer::depth_prepass`, default `true`, timed as `"depth prepass"` in `GpuTimings`) that writes
  purely opaque instanced/LOD depth with `CompareFunction::Less` (`@invariant` clip positions) and
  shades opaque color with `CompareFunction::Equal`, `depth_write_enabled: false`, and a
  `discard`-free WGSL variant (preserving hardware Early-Z and TBDR hidden-surface removal), while
  `AlphaMode::Mask`, dithered `Lod` cross-fades, `SkinnedMesh`, `VatMesh`, and `ShaderMaterial`
  draws execute cleanly in the color pass with `CompareFunction::LessEqual`.
- Upgraded clustered Forward+ culling (`LightClusterGrid` / `LightClusters`, `wgpu::Features::empty()`
  and `Limits::downlevel_defaults()` compatible) to a `48 × 27 × 64` 3D frustum-cell grid plus `512`
  fine 1D view-depth Z-bins (`Rgba32Uint` texture), exact 3D view-space frustum-cell vs sphere
  rejection, tight spot-cone minimum bounding spheres, view-depth sorting of unshadowed point
  lights, unrolled single-clause 9-tap Poisson PCF shadow sampling, and a two-phase SIMD-uniform
  prefix shadow loop + low-register isotropic point-light fast path (**2.3–2.6×** faster 128-light
  `scene opaque` GPU pass at `2560×1440` 4× MSAA on Apple M5).

### Performance — Non-Blocking Render & Main-Thread Fixes

- Decoupled 3D-only animation (TAA settling, `warm_scene`, `set_animating`, `is_animating`,
  `cx.time()`) from Rune 2D widget tree invalidation in `RelicCompositor` (adding opt-in
  `RelicFrame::invalidate_ui()`), eliminating redundant 60–120 Hz HUD tree rebuilds while
  preserving `0%` idle GPU once settled.
- Added `EffectComposer::warm_pipelines(...)` (`post/warm.rs`) and wired `Renderer::warm_scene` /
  `Viewport::warm_scene` to pre-compile active PostFX and procedural `Atmosphere` pipelines within
  `WarmBudget::max_pipelines`.
- Added `MipGenerator::encode_mips(...)` and batched `TextureCache` mip-chain generation into the
  active frame's `CommandEncoder` (or one shared command buffer during `prepare` / `warm_scene`),
  eliminating per-texture `queue.submit` flushes.
- Exposed `MeshData::warm_bvh(&self)` so callers can pre-build the SAH QBVH on a loading thread
  instead of stalling the first interactive raycast.

### Performance — Static Shadow Atlas Caching, Amortized CSM Cascades & `RenderBundle` Replay

- Added deterministic per-tile static shadow-atlas caching in `Renderer` (`Renderer::set_shadow_caching`,
  `Renderer::invalidate_shadow_cache`, enabled by default): unchanged shadow tiles are preserved via
  `LoadOp::Load` while only dirty tiles are cleared via a portable scissor-clipped depth-clear pass
  (`ShadowPass::clear_tile`); when every active tile is clean, the shadow render pass is skipped
  completely (`RenderStats::cached_shadow_tiles`).
- Added opt-in amortized CSM cascade scheduling (`DirectionalLight::with_csm_far_cadence`, default
  `1` = every frame, `1..=16`) so distant cascades (`2` and `3`) deterministically reuse cached
  shadow tiles across gentle camera motion and refresh immediately on camera cuts or light changes.
- Added [`wgpu::RenderBundle`] static opaque batch caching (`Renderer::set_render_bundles`,
  `Renderer::invalidate_render_bundles`, enabled by default, `RenderStats::render_bundle_replays`)
  keyed on target formats, draw list, and GPU buffer/bind-group generations with 2-frame stability
  hysteresis so unchanged static opaque draws replay in a single `RenderPass::execute_bundles` call.

### Performance — Quarter-Res Temporal VBGI/SSAO & Dual-Kawase Bloom

- Added opt-in `SsaoConfig::quarter_res` (`with_quarter_res`, `w/4 × h/4`) and
  `SsaoConfig::temporal` (`with_temporal`) for both classic SSAO and Visibility-Bitmask SSGI
  (`vbgi`): rotates per-pixel IGN slice angles per frame, denoises with separable bilateral blur,
  blends motion-reprojected history with depth/normal disocclusion rejection and camera-cut resets,
  and bilaterally upsamples in both `COMPOSITE_WGSL` and `OcclusionStage`.
- Upgraded `EffectComposer`'s HDR bloom prefilter, downsample, and upsample passes to Arm's
  bandwidth-efficient Dual-Kawase filter (5-tap half-pixel-offset downsample with Karis firefly
  weighting + 8-tap tent upsample).

### Tooling — Landmines-Inspired Clippy Guardrails

- Expanded `[workspace.lints.clippy]` (mirrored in `crates/relic-rune`, `examples/scenes`, and
  `examples/rune-embed`) and `clippy.toml` to keep code and tests honest: denies silent error
  swallowing (`let_underscore_must_use`, `unused_result_ok`), test-only production bypasses
  (`cfg_not_test`), unreasoned `#[ignore]` (`ignore_without_reason`), leaks/panics (`mem_forget`,
  `get_unwrap`, library-root `expect_used` / `panic`), and fixed-duration sleeps/parks/aborts via
  `disallowed-methods`.
- Enforced ratcheted `#[expect(..., reason = "...")]` over `#[allow(...)]`
  (`allow_attributes`, `allow_attributes_without_reason`), real assertion signals
  (`assertions_on_result_states`), and exact float literals (`lossy_float_literal`), removing 7
  stale `#[allow(clippy::too_many_arguments)]` attributes and fixing a lossy `f32` test literal.

### Performance — Portable SIMD (QBVH, Frustum Culling, Physics Broad-Phase & WASM `simd128`)

- Upgraded `Bvh` to a 4-wide SoA QBVH (`WideNode` + 4-triangle SoA `TriPacket` + pre-packed `Vec3A`
  leaves) with `Bvh::raycast_any` early-exit occlusion and hardware-aware `Vec4` slab traversal
  (-20% / `1.25×` faster `ns/ray` on Apple M5, `#![forbid(unsafe_code)]`).
- Added 4-wide `glam::Vec4` (`Frustum::intersects_spheres_x4[_mask]`, `intersects_aabbs_x4[_mask]`)
  and runtime-dispatched `pulp` batch SIMD (`Frustum::intersects_spheres_batch`) for 8/16-wide
  AVX2/AVX-512 on x86_64 and 4-wide NEON/WASM across `InstancedMesh` culling, `InstancedMesh` LOD
  bucketing (-34% to -38% moving 50k instances), and `relic-physics` broad-phase/solver (-11% to
  -26% `PhysicsWorld::step`).
- Enabled `-C target-feature=+simd128` for browser `wasm32-unknown-unknown` builds in
  `scripts/web-build.sh`.

### Added — Multi-Scattering GGX, Khronos PBR Neutral Tone Mapping, Stochastic Glints & Hex-Tiling

- `Scene::multi_scattering_ggx` (`Scene::with_multi_scattering_ggx`, `Scene::set_multi_scattering_ggx`,
  `SceneLighting::with_multi_scattering_ggx`, default `true`) applies Turquin's multi-scattering GGX
  energy-compensation factor (`1 + F0 * (1 / max(E_ss, 0.05) - 1)`) across instanced, VAT, and
  skinned mesh shaders by reusing the existing `brdf_ltc_lut` with zero extra textures or passes.
- `ToneMapping::PbrNeutral` adds the official Khronos PBR Neutral display transform to
  `EffectComposer`, preserving saturated midtone colors with zero hue shift and smooth highlight
  desaturation.
- `StandardMaterial::glint_strength` and `StandardMaterial::glint_density`
  (`StandardMaterial::with_glints`, `InstanceData::with_glints`, default `0.0` / `64.0`) add an
  O(1) memory-free screen-footprint stochastic microfacet glint lobe packed into existing instance
  attributes (still 16 vertex attributes, zero cost when disabled).
- `StandardMaterial::hex_tiling` (`StandardMaterial::with_hex_tiling`, default `false`) enables
  zero-LUT Mikkelsen 3-tap triangle/hex-grid stochastic UV sampling with rotated `textureSampleGrad`
  derivatives and tangent-space normal counter-rotation (zero cost when disabled).
- Added two interactive Relic+Rune feature showcase scenes in `relic-example-scenes` (`pbr-papers`
  and `vbgi-atmosphere`) with `FeatureScene` hooks for tone mapping, VBGI, and froxel fog wired in
  `rune-embed`.

### Added — Visibility-Bitmask Screen-Space Indirect Lighting (VBGI)

- `SsaoConfig::vbgi` (`SsaoConfig::with_vbgi`, `SsaoConfig::gi_intensity` /
  `with_gi_intensity`, `SsaoConfig::gi_thickness` / `with_gi_thickness`,
  `EffectComposer::has_vbgi_attachments`, `EffectComposer::has_vbgi_pipelines`, default `false`)
  upgrades SSAO to Visibility-Bitmask Screen-Space Indirect Lighting (Therrien et al. 2023) using
  32-bit `u32` cosine-weighted sector bitmasks across IGN-rotated slices for thin-geometry-accurate
  ambient occlusion, 4-octant popcount bent-normal alignment, 1-bounce colored diffuse global
  illumination, and separable `7+7` depth/normal-aware cross-bilateral denoising + upsampling across
  both direct tone-map compositing and HDR occlusion folding (`ContactShadowConfig` / `TaaConfig`),
  requiring only `wgpu::Features::empty()`.

### Added — Opt-in Temporally Filtered Froxel Volumetric Fog (`--features compute`)

- `FroxelFogConfig` (`PostProcessConfig::froxel_fog: Option<FroxelFogConfig>`,
  `PostProcessConfig::with_froxel_fog`, `PostProcessConfig::without_froxel_fog`, default `None` =
  zero-cost no-op; re-exported in `relic::prelude`) adds opt-in temporally filtered froxel
  volumetric fog over a frustum-aligned `96 × 54 × 48` `Rgba16Float` 3D grid under
  `--features compute` (with `Features::empty()` and graceful no-op fallback on non-compute
  devices or default builds).
- Three-pass compute + HDR composite pipeline (`FroxelFogLights`, `FroxelFogSources`,
  `EffectComposer::set_froxel_fog_sources`, `EffectComposer::has_froxel_fog_attachments`):
  Pass 1 evaluates exponential height-fog density, directional CSM shadows, point/spot light
  scattering, Henyey-Greenstein phase anisotropy, and previous-frame temporal reprojection;
  Pass 2 performs front-to-back analytical transmittance and in-scattering accumulation;
  Pass 3 composites via a single trilinear 3D texture lookup respecting scene depth.

### Added — Screen-Space Coverage LOD, IGN Dithered Cross-Fade & Per-Instance InstancedMesh LOD

- `Lod` and `LodEntry` support opt-in FOV- and resolution-independent screen-space coverage
  selection (`LodThreshold::ScreenHeight`, `Lod::add_screen_height_level`,
  `Lod::add_level_threshold`, `projected_screen_height`, `LodSelection`) alongside existing
  `LodThreshold::Distance` tiers, plus optional `Lod::with_cross_fade(f32)` (`0.0..=1.0`, default
  `0.0` = hard switch). Inside a transition band, `Renderer` draws both adjacent tiers with
  complementary interleaved-gradient-noise (IGN) screen-space dither fade factors
  (`InstanceData::with_lod_fade`) with zero extra passes, zero extra vertex attributes, and
  `Features::empty()`.
- `InstancedMesh` supports per-instance distance and screen-space coverage LOD tiers
  (`InstancedMesh::with_lod_level`, `InstancedMesh::with_screen_height_lod`,
  `InstancedMesh::lod_levels`, `InstancedMesh::clear_lod_levels`, default empty). When extra tiers
  are present, `Renderer` buckets visible BVH instances into per-tier GPU batches using persistent
  scratch buffers (zero per-frame allocations after warmup) while preserving shadow casting and
  offscreen views.

### Added — Multi-Bounce Colored SSAO, Coverage-Preserving Cutouts & Procedural Rayleigh/Mie Sky + IBL

- `SsaoConfig::multi_bounce` (`SsaoConfig::with_multi_bounce`, default `true`) applies Jiménez
  2016's cubic multi-bounce ambient occlusion polynomial during both direct tone-map compositing
  and HDR occlusion folding (`ContactShadowConfig` / `SsrConfig` / `TaaConfig`) so occluded
  crevices retain warm surface chroma instead of darkening to neutral grey, with zero extra passes.
- `StandardMaterial::alpha_mip_scale` (`StandardMaterial::with_alpha_mip_scale`,
  `StandardMaterial::with_cutout_mip_coverage`, `DEFAULT_ALPHA_MIP_SCALE`,
  `InstanceData::with_alpha_cutoff_and_mip_scale`,
  `SkinnedDrawUniforms::with_alpha_cutoff_and_mip_scale`, default `0.0`) preserves distant
  `AlphaMode::Mask` foliage and lattice silhouette density across mip levels with `fwidth`
  derivative sharpening across `1×`, MSAA, shadow-caster, SSR, VAT, and skinned passes.
- `AtmosphereConfig` (`AtmosphereConfig::daylight`, `AtmosphereConfig::golden_hour`,
  `Scene::atmosphere`, `Scene::with_atmosphere`, `Scene::set_atmosphere`,
  `Renderer::atmosphere_bake_count`) renders an analytical Rayleigh + Mie procedural sky dome
  driven by `Scene::directional_light.direction` (when no explicit HDRI skybox overrides it),
  synthesizes a matching GPU PMREM/IBL cubemap cached by quantized sun direction and configuration
  hash with zero stationary frame-loop churn, and feeds CPU lightmap/probe baking.

### Performance — Shadow Frustum Culling, Half-Res Bilateral SSAO & Fast Raycast/Key Lookup

- Directional and CSM shadow-slot frustum culling now uses `Frustum::without_near_plane()` (culling
  against the 4 side planes + far plane so upstream casters behind the near plane still cast shadows
  into the view), while spot- and point-light shadow slots cull against all 6 planes.
- `SsaoConfig::half_res` (`SsaoConfig::with_half_res(bool)`, default `false`) opts into half-res
  SSAO hemisphere sampling and separable `5+5` bilateral blur with a depth-aware `2×2` bilateral
  upsample during the tone-mapping composite.
- `Scene::pick_within(&ray, max_distance)` prunes meshes, LODs, skinned/VAT meshes, sprites,
  instanced meshes, and batched meshes beyond `max_distance` and tightens `best_t` as hits are
  found; `Scene::node_to_key` now uses dense `Vec<Option<Key3d>>` storage indexed by `NodeId`.

### Added — Projected Spotlight Gobos, Decoupled Studio Fill & Material Wetness

- `SpotLight::gobo` (`SpotLight::with_gobo`, `SpotLight::without_gobo`, `SpotLight::projection_matrix`,
  `SpotLight::project_uv`) projects RGBA gobo / cookie textures (`rgb * a`, `None` by default) in
  spotlight cone UV space across both real-time lit forward passes and CPU lightmap/probe baking,
  binding single-gobo views directly with zero extra passes and packing multi-gobo views into a
  cached 2D atlas.
- `Scene::studio_fill_intensity` (`Scene::with_studio_fill_intensity`,
  `Scene::set_studio_fill_intensity`, `SceneLighting::with_studio_fill_intensity`, default `1.0`)
  decouples the built-in cool counter-fill and grazing Fresnel rim light from
  `Scene::environment_intensity`, so `0.0` cleanly disables studio fill/rim for natural exteriors
  while preserving full HDR IBL reflections.
- `StandardMaterial::wetness` (`StandardMaterial::with_wetness`, `NodeMut::set_wetness`,
  `InstanceData::with_wetness`, `SkinnedDrawUniforms::with_wetness`, default `0.0`) adds
  height/AO/normal-cavity-modulated porous diffuse darkening, water-film roughness sharpening,
  micro-normal puddle leveling, and boosted grazing Fresnel reflectance.

### Added — PostFX Fidelity: Material-Mapped Energy-Conserving SSR & Sky-Masked Light Shafts

- `SsrSurfacePipeline` (`draw_instanced_material`) samples material albedo, normal, roughness, and
  emissive maps (with UV transforms, alpha cutout, and specular AA) instead of flat geometric
  normals, and `SSR_RESOLVE_WGSL` uses per-channel energy-conserving Fresnel blending that shields
  emissive surfaces and direct lighting from darkening.
- `LightShaftConfig::with_sky_mask(bool)` (default `false`) suppresses volumetric light-shaft
  scattering on unoccluded sky / far-plane pixels (`depth >= 0.99999`) during both the IGN-jittered
  march and upsample composite.

### Added — Staged Scene Pre-Warm, Draw Sorting/Culling & Texture Residency Budget

- `Renderer::warm_scene` (with `WarmBudget` and `WarmProgress`, plus `EmbeddedViewport::warm_scene`,
  `ViewportPool::warm_slot`, `RelicFrame::warm_scene`, `RelicFrame::warm_retained_scene`, and
  opt-in `RelicConfig::on_prewarm` / `RelicCompositor::set_prewarm_hook`) incrementally uploads 2D
  textures, creates geometry batches, and pre-compiles render pipelines across frames to avoid
  single-frame WebGPU hitches on scene cuts and seam crossings.
- Opaque PBR draw lists in `Renderer::prepare_for` sort in-place by
  `(pipeline_bucket, mat_tex_key, quantized_front_to_back_depth)` with zero per-frame allocations
  to minimize pipeline/bind-group switches and maximize early-Z rejection, and main-camera views
  apply per-batch and per-instance bounding-sphere frustum culling to `InstancedMesh` and
  `BatchedMesh` draws while preserving shadow-caster and offscreen/mirror passes.
- `TextureBudget` (`Renderer::set_texture_budget`, `Renderer::set_max_texture_dim`,
  `ViewportPool::set_texture_budget`, `RelicConfig::texture_budget`, default `None`) caps uploaded
  2D scene texture dimensions via deterministic mip halving (averaging sRGB textures in linear
  light, re-normalizing tangent-space normal maps, and avoiding re-uploads when unchanged).

### Added — Mirror Ripples, Reflection Culling, Specular AA & Cross-Faded CSM Shadows

- `Reflector::with_ripples` and `Reflector::with_ripple_strength` add opt-in animated multi-wave UV
  and Fresnel-normal ripple distortion driven deterministically by `Scene::time` (`0.0` by default,
  leaving existing mirrors unchanged).
- `Mesh`, `Lod`, `InstancedMesh`, `BatchedMesh`, `SkinnedMesh` and `VatMesh` gain
  `reflect_in_mirrors` (`with_reflect_in_mirrors`, `NodeMut::set_reflect_in_mirrors`, default
  `true`) so scenes can omit small clutter from planar `Reflector` and `Water` mirror passes while
  keeping them in main and `RenderTarget` views.
- `StandardMaterial::with_translucency_amount` sets untinted thin-surface backlit translucency
  without altering `translucency_color`.
- Lit fragment shaders apply screen-space geometric normal-variance specular anti-aliasing to
  base and clearcoat roughness, cross-fade Cascaded Shadow Map boundaries across adjacent cascades,
  and filter shadow-atlas tiles with a 9-tap IGN-rotated Poisson disk.

### Performance — Shared Scene Uniforms, O(1) Batch Prep & Separable SSAO Blur

- `Renderer` shares one `MeshUniforms` buffer and `@group(0)` bind group across standard lit
  geometry batches (retaining per-batch overrides only for active box bevels and `CubeCamera`
  probes), deduplicates pipeline, bind-group, and vertex/index buffer binds across opaque,
  transparent, and shadow passes, indexes batch order in `O(1)` on `GeoBatch`, and reuses
  persistent preparation scratch buffers across frames.
- Per-instance constant varyings on lit instanced, VAT, and skinned pipelines use
  `@interpolate(flat)`, and `EffectComposer`'s half-resolution SSAO bilateral filter is split from
  a 25-tap `5 × 5` kernel into a 10-tap (`5 + 5`) separable two-pass blur.

### Added — Per-Pass GPU Timings

- `Renderer::set_gpu_timings` turns on timestamp queries around every pass the renderer and its
  `EffectComposer` record, and `Renderer::gpu_timings` returns `GpuTimings`: the milliseconds of
  each pass by name (shadow maps, scene, motion vectors, SSAO, light shafts, depth of field, TAA
  resolve, bloom, tone map, SMAA, ...) and their sum, a few frames behind, read back through a
  small ring of buffers without stalling. Passes that overlap on tiled GPUs are not counted
  twice: each is charged only the time it ran past the passes before it.
- It needs `wgpu::Features::TIMESTAMP_QUERY`, requested only on opt-in
  (`GpuContextOptions::with_gpu_timings`, or `supported_gpu_timing_features` for your own device)
  and only where the adapter offers it. Without it, as in most browsers, timings report as
  unavailable. While off, nothing is created and frames are recorded as before.
- `demo` prints the passes under its `F3` / `--perf` readout, `rune-embed` lists them in its `F3`
  performance overlay, and `bench_engine --gpu-timings` prints each pass's median under the
  temporal upscaling rows (`--upscale-only` runs just those).

### Changed — Bloom at the Internal Resolution While Upscaling

- With temporal upscaling, bloom's pyramid now starts at half the internal (scaled) size instead
  of half the output size, as it does when the scene renders at that size natively; SSAO,
  contact shadows, SSR, light shafts and depth of field already ran there. Bloom still reads the
  TAA resolve's output, so it stays stable and held at rest. The finest level it leaves out is
  stood in for by the next one, so bloom keeps its brightness and reach and only its tightest
  glow softens. Without upscaling every pixel is unchanged.
- At 2560x1440 on an Apple M5 the saving is within run-to-run noise of `bench_engine`
  (`--upscale-only`, new: 14.66 against 14.78 ms/frame median at 50%, 15.75 against
  16.12 ms/frame with light shafts too); the pass skipped writes and re-reads a quarter-size
  HDR image, which counts for more on bandwidth-bound mobile GPUs.

### Fixed — Sunlight Past the Shadow Box

- A surface past the far side of a light's shadow map is now shadowed by the casters the map
  recorded above it instead of counting as lit. A directional `shadow_extent` box that held a
  building's roof but not its floor let the sun through onto the floor of a closed room, and
  light shafts glowed under the roof the same way. Surfaces in front of the box or beside it
  stay lit, and scenes the box already covers render as before.

### Added — Detail Maps and Parallax Occlusion

- `DetailMap` (`StandardMaterial::with_detail_map`) tiles a finer texture over a material at its
  own UV scale and offset: a grey albedo multiplied in around mid-grey and a normal blended over
  the base normal, optionally masked by the roughness map's alpha. It breaks up visible tiling
  at a distance and adds grain up close.
- `Parallax` (`StandardMaterial::with_parallax`) recesses a surface by the height in its normal
  map's alpha, marching more layers at grazing angles, refining the hit and fading out with
  distance. Silhouettes keep their shape and there is no self-shadowing.
- `Texture2D::pack_detail_map` and `Texture2D::with_height_in_alpha` build the textures they read.
- A detail texture is read as data whatever its sRGB flag, so a neutral one built with
  `Texture2D::from_rgba8` (sRGB by default) leaves the material as it was instead of darkening
  its albedo to about a third and tilting its normal. The renderer keeps a linear copy of such a
  texture, uploaded once.
- Materials without either draw exactly as before. Only those with one take a shader variant
  (`MeshPipelineKey::with_surface_detail`) that binds an extra `@group(2)`; the material layout
  every other pipeline uses is unchanged. Skinned and vertex-animated meshes ignore both.
- **Breaking:** `StandardMaterial::detail_map`, `StandardMaterial::parallax` and
  `MeshPipelineKey::surface_detail` are new public fields, so struct literals of those types
  must add them.
- Examples: the `surface-detail` feature scene puts the stone floor and brick wall of the
  `surface_detail` example in `rune-embed` and the web build, with the detail map and parallax
  occlusion on switches and sliders. Scene shortcuts continue on `⌘L`.

### Fixed — Normal Maps Up Close

- Normal maps, and detail normals, no longer switch off on surfaces close to the camera. The
  check for a degenerate UV mapping used fixed thresholds that the tiny per-pixel steps up close
  fell under, which left a flat band across the near part of a floor or wall.

### Fixed — TAA Far From the Origin and Upscaled Edges in Motion

- A still view far from the world origin no longer comes out softer under TAA. The matrix that
  reprojects the history was inverted in single precision, where the camera's distance from the
  origin rounded it most of a pixel off at 200 m (0.25 px on average for a 1600-pixel-wide view);
  it is now formed in double precision and lands within a thousandth of a pixel. Against a
  supersampled reference of thin wires 190 m out at 800×450, native TAA's error drops from
  0.00090 to 0.00050 and 50% upscaling's from 0.0045 (twice that of no anti-aliasing) to
  0.00060, the same as at the origin.
- With temporal upscaling, a high-contrast edge in motion no longer steps on the internal pixel
  grid. Output pixels that a frame's jittered samples missed kept their history while their
  neighbours jumped to the new frame; where a pixel moves or its history is clipped away, the
  current frame's Catmull-Rom upsample now makes up the weight its samples lack. A panning edge
  upscaled from 50% steps 0.087 px from row to row on average instead of 0.136 (no
  anti-aliasing 0.105, native TAA 0.056). Still views converge to exactly the same image as
  before; thin wires panning at three pixels a frame are slightly softer (error 0.0129 against
  0.0121, native TAA 0.0097).

### Added — Temporal Anti-Aliasing

- `TaaConfig` (`PostProcessConfig::with_taa`), off by default: the scene is drawn with a
  Halton(2, 3) sub-pixel jitter and the `EffectComposer` accumulates the frames, which resolves
  wires thinner than a pixel, alpha-cut fences and small highlights that FXAA and SMAA leave
  crawling. Camera motion is reprojected for every pixel and the motion of opaque meshes through
  a velocity prepass; history is clipped to each pixel's neighbourhood so motion leaves no
  trails. TAA supersedes FXAA and SMAA while on; MSAA still runs. ARCHITECTURE.md describes where
  it sits in the frame.
- It costs GPU only while it converges. A still view settles after one pass through the jitter
  sequence (`TaaConfig::samples`, 16 frames by default) and `EffectComposer::taa_settling()`
  turns `false`; `relic-rune` keeps drawing until then and then rests. A redraw in which nothing
  changed, such as one for the UI alone, keeps the converged image and stays settled. Camera
  motion starts one more pass, and so does any edit to the scene (an entry added, removed,
  moved, hidden or restyled, wherever it is drawn: main view, shadows, mirrors, water, render
  targets) or to the post settings before the resolve (ambient occlusion, contact shadows, SSR,
  light shafts, depth of field); after an edit the average starts over, so nothing of the old
  content remains, and the image fades into the fresh pass rather than dropping to one raw
  aliased frame. ARCHITECTURE.md tables what is compared and how; the check costs nothing
  while TAA is off and grows with the number of entries, not vertices, while it is on (ribbon
  polylines, rebuilt every frame, are compared point by point).
  `EffectComposer::note_taa_content_changed` (and `EmbeddedViewport`, `ViewportPool` and
  `RelicFrame` counterparts) covers what the renderer cannot see: custom draws, splats, compute
  particles and other GPU-side writes.
  Custom draws without motion vectors mark the pixels they cover in a reactive mask through
  `Renderer::encode_with_composer_and_reactive_draws` (and `EmbeddedViewport`, `ViewportPool`
  and `RelicFrame::present_scene_with_reactive_draws` counterparts), with
  `GpuParticleSystem::draw_taa_mask` and `GpuSpringCloth::draw_taa_mask` or any pipeline that
  writes `TAA_REACTIVE_MASK_FORMAT`: TAA takes the current frame where they are and were, so
  they leave no trails, and keeps settling while they report motion. `demo` and `rune-embed`
  mark the Physics arena's GPU particles and cloth.
  `ViewportPool::settle_slot_taa` converges a viewport before a single-frame capture and draws
  nothing once it has, within `MAX_TAA_SETTLE_FRAMES` frames even after an edit; `relic-rune`,
  `demo` and `rune-embed` converge before `--snap`.
  `EmbeddedViewport::reset_taa_history` and `ViewportPool::reset_slot_taa_history` drop the
  history on a cut the camera check cannot see; `demo` and `rune-embed` call them when switching
  scenes.
- While off nothing is compiled, allocated or jittered, and frames are unchanged. On, each frame
  costs about 1.5 ms more than FXAA at 2560×1440 with 4× MSAA on an Apple M5 while it
  converges or anything moves, including a velocity prepass that redraws only the meshes that
  moved (`bench_engine`, 15.63 against 14.21 ms/frame median with one object moving). A redraw
  at rest skips the resolve and costs about what FXAA does (14.01 ms/frame); the per-frame change
  check adds CPU time that grows with the number of scene entries (about 1.6 ms for 50,000 mesh
  nodes) but not with vertices (a still million-point cloud costs the same with TAA as without).
- Limits: skinned, morphed, VAT, `InstancedMesh` and `BatchedMesh` geometry and custom shaders
  are reprojected by camera motion only, and history is clipped tightly while they animate, so
  they may soften but leave no trails. Custom draws (`encode_with_composer_and_custom_draws`,
  splats, compute particles) use the camera the app passes, without jitter, so TAA does not
  anti-alias them; unless they are marked in the reactive mask or noted as changed, TAA blends
  in where they were, so moving ones trail. Highlights thinner than a pixel come out dimmer than in a supersampled image.
  Camera motion keeps the reprojected history, so after the camera stops a share of it stays in
  the image at rest, slightly softer than a fresh pass, with a few pixels along thin bright
  edges visibly off.
- `Scene::primitives_revision` changes whenever line or point data may have changed, so
  renderers can check a large cloud without reading it. Re-upserting identical lines or points
  leaves it.
- `Camera::jitter` (`Camera::with_jitter`) offsets the projection by a fraction of a pixel in
  NDC. `Camera` and `PostProcessConfig` (`taa`) have new public fields, which break struct
  literals of either.
- Examples: the `fine-detail` feature scene compares no anti-aliasing, FXAA, SMAA and TAA, and
  feature scenes can ask their host for an anti-aliasing mode (`FeatureScene::anti_aliasing`).
  `demo` takes `--taa`. Scene shortcuts continue on `⌘K`.

### Added — Temporal Upscaling

- `TaaConfig::with_upscaling(true)`, off by default, together with a render scale below `1`
  (`EffectComposer::set_render_scale`, or `ViewportPool::set_render_scale` for its slots):
  the scene, its depth and the stages before the TAA resolve render at the lower resolution, and
  the resolve reconstructs the full output resolution from the jittered frames instead of the
  image being stretched up afterwards. ARCHITECTURE.md lists which stages run at which size.
  The jitter sequence grows with the pixel ratio (64 frames at 50%) so every output pixel is
  covered, mesh materials (standard, skinned, VAT) sample their textures with a mip bias of
  `log2(scale)` so they keep their full-resolution sharpness, the selection outline's thickness
  and constant-size points stay in output pixels, and settling (within `MAX_TAA_SETTLE_FRAMES`),
  change detection, the reactive mask and restarts work as at full resolution. Custom draws
  take the scene's jittered camera from `EmbeddedViewport::taa_jittered_camera`,
  `ViewportPool::slot_taa_jittered_camera` or `RelicFrame::taa_jittered_camera` (new) so they
  land where the scene does; with the plain camera they land up to half an internal pixel off.
  `demo` and `rune-embed` draw their GPU particles and cloth with it. `EffectComposer::ensure_size`
  now honours the render scale like `ensure_output_size`. An upscaling `ViewportPool` slot keeps a full-size target and
  blits it 1:1.
- Against a supersampled reference of thin wires, 50% upscaling is within 30% of native TAA's
  error, where TAA at 50% stretched bilinearly has about ten times it; in the Fine Detail scene
  the cables and fence keep native sharpness (`demo/taa-upscale-comparison.png`).
- On the 128-light PBR frame at 2560×1440 with 4× MSAA and one object moving (`bench_engine`,
  Apple M5, median of three runs), native TAA takes 27.6 ms, upscaling from 67% 17.8 ms and from
  50% 13.9 ms; rendering at 50% and stretching takes 11.8 ms. The extra 2 ms over the stretch is
  the resolve, bloom and tone mapping at the full resolution.
- Without TAA, or at a render scale of `1`, the flag changes nothing: frames, allocations and
  frame times are as before (mesh materials take the mip-biased texture reads only while a
  frame is upscaled). `EffectComposer::output_size`, `taa_upscaling`, `texture_lod_bias` and
  `ensure_output_size`, `TaaConfig::sample_count_at` and `ViewportPool::slot_upscales` are new;
  `TaaConfig::upscale` is a new public field.
- Limits: below 50% the 64-frame cap on the sequence gives each output pixel fewer samples than
  native TAA, so at 25% the converged image has about twice native TAA's error (still a fifth of
  a 50% stretch's). Highlights thinner than an input pixel keep their energy at rest, like a
  supersampled image and unlike native TAA, which dims them, so bloom around them is stronger
  than with native TAA.
- `demo` takes `--upscale RENDER_SCALE`, and the `rune-embed` quality pane has TAA and
  upscaling switches that stay as set across presets and automatic tuning.

### Added — Directional Lightmaps

- Normal maps keep their relief under baked light. `BakeSettings::with_directional(true)` also
  bakes, per texel, the direction the light comes from (weighted by brightness) and how much of
  it comes from there, into a second atlas with the same layout as the light.
  `LightmapBake::apply` sets it as the new `Lightmap::direction` (`Lightmap::with_direction`);
  `LightmapBake::directions` and `to_direction_texture` expose it. The lit shaders then scale
  the baked light by the ratio of the half-Lambert terms of the normal-mapped and the unmapped
  normal toward that direction, less so where the light comes from all around. A surface
  without a normal map looks exactly as before, as does any lightmap without a direction.
- Off by default. A direction atlas is eight bits per channel (RGBA, four bytes a texel), so it
  doubles a lightmap's GPU memory, and a directional lightmap costs one more texture read per
  pixel (four with `LightmapFilter::Bicubic`). Lightmaps without a direction skip the read.
- `Lightmap::direction` and `BakeSettings::directional` are new public fields, and
  `LightmapBinding` has a new `direction` field (`LightmapBinding::with_direction`, with
  `LightmapParams::set_directional`); each breaks struct-literal construction of its type.
  The material bind group layout gains a texture at `binding 9`, so the lit shaders sample 15
  textures per fragment stage, within the downlevel limit of 16.

### Changed — Smoother Baked Light

- The lightmap baker spreads each texel's paths over the texel's area, four from each point,
  instead of tracing them all from its centre. A hard shadow edge that crosses a texel now
  leaves it partly lit, so baked shadows no longer step from texel to texel. The part of a
  texel buried inside another mesh is left out of its average, so floors stay lit up to the
  foot of a box. Bakes take about a tenth longer.
- `LightmapFilter` (`Lightmap::with_filter`): `Bicubic` reads a lightmap through a cubic
  B-spline in four bilinear reads, which hides the texel grid that bilinear filtering shows as
  creases and diamonds. `LightmapBake` uses it when `BakeSettings::padding` is at least `2`
  (the default); hand-made lightmaps keep the texture's own filter unless asked. A texture with
  nearest filtering is always read as it is. `Lightmap::filter` is a new public field, which
  breaks struct-literal construction of `Lightmap`.
- `LightmapParams::set_filter` for code that binds lightmaps itself.

### Added — Water Surfaces

- `Water` is a rectangle of water added with `Scene::add_water`. Two scrolling layers of a
  ripple normal map (`WaveLayer`: direction, wavelength, speed, strength) bend what the water
  reflects and scatter the sun into glitter; they move with `Scene::time`, and
  `WaterSurface::with_flow` carries them along a current. The surface reflects more at grazing
  angles; looking down into it shows the scene behind it, bent by the ripples, tinted and then
  replaced by the water's deep colour as it gets deeper, and the water fades out along its
  shore.
- `WaterSurface::with_planar_reflection(true)` reflects the scene itself, drawn once more from
  the mirrored camera like a `Reflector`; without it the water reflects the scene's environment
  map, or its background colour, at no extra view. `WaterSurface::lake()` and
  `WaterSurface::stream(flow)` are starting points, and `with_normal_map` replaces the built-in
  `ripple_normal_map`.
- Seeing through the water needs a frame drawn into a full target; other views draw it as an
  opaque surface in its deep colour (see `Water`). It costs a copy of the opaque scene and its
  depth, without the blurred mips refraction uses.
- `relic-render` example `water`: a pond as a mirror, as water at two times, and as a stream.

### Added — Thin-Surface Translucency

- `StandardMaterial::with_translucency(amount, color)` lets diffuse light cross a thin surface:
  a leaf, grass, paper or cloth lit from behind glows in its base color and tint, and reflects
  that much less from the front (the model of glTF's `KHR_materials_diffuse_transmission`).
  Directional, point and spot lights and ambient, hemisphere and probe light cross it; shadows
  cast from either side darken it and the surface does not shadow itself. It works on `Mesh`,
  `InstancedMesh`, `BatchedMesh`, skinned and vertex-animated meshes, with cutouts and
  `with_double_sided`. A refractive material (`with_transmission`) ignores it, and rectangular
  area lights are not transmitted.
- `InstanceData::with_translucency` and `SkinnedDrawUniforms::with_translucency` for code that
  fills the passes itself; translucency and the refractive volume builders (`with_transmission`,
  `with_thickness`, `with_volume_absorption`) replace each other, so the later call wins.
  `StandardMaterial` gained public `translucency` and
  `translucency_color` fields, which breaks struct-literal construction.
- `relic-render` example `translucency`: a tree against the sun and a paper screen in front of
  a lamp, opaque and translucent.

### Added — Smooth Cutout Edges

- `StandardMaterial::with_alpha_to_coverage(true)` anti-aliases the edges of an alpha cutout
  (`with_alpha_cutoff`): on a multisampled target the lit mesh shader sharpens the alpha to one
  pixel around the cutoff and writes it as coverage, and compensates the alpha a distant
  texture loses to its mips, so foliage cards are smooth up close and keep their density far
  away. It is off by default, costs nothing when off, and falls back to the hard discard on a
  single-sample target. Shadows keep the cutoff. Covers `Mesh`, `InstancedMesh` and
  `BatchedMesh`; skinned and vertex-animated meshes keep the discard.
- `MeshPipelineKey::with_alpha_to_coverage` for code that drives `InstancedMeshPass` itself.
  `MeshPipelineKey` and `StandardMaterial` gained a public `alpha_to_coverage` field, which
  breaks struct-literal construction of either.
- `relic-render` example `cutout_edges`: one foliage scene with the discard and with coverage.

### Added — CPU Lightmap Baker

- `bake_scene_lightmaps` (`relic-core`, no GPU): path-traces a scene's lights, sky, emissive
  surfaces and diffuse bounces over the mesh `Bvh`s into one lightmap atlas and applies it.
  Meshes without a second UV set get generated charts (`unwrap_lightmap_uvs`), packed with
  texel padding that the bake dilates into. `bake_lightmaps` and `LightmapBake` expose the
  steps and the unclipped texels.
- `bake_irradiance_volume` bakes `IrradianceVolume` probes with the same tracer.
- Bakes are deterministic for a scene and `BakeSettings`, whatever the thread count, and run
  only when called. Only opaque, shadow-casting `Mesh` nodes block and bounce light.
- `relic-render` example `lightmap_bake`: a room with runtime lights, then with the baked
  atlas and volume alone.
- Feature scene `baked-light` in `demo` and `rune-embed`: the same room, switched between
  runtime lights and a bake made on the spot, with optional fog and dust lit by the baked
  probes.
- The `lightmap` example bakes its lightmaps and probes with the baker in place of its own
  ray caster.

### Added — Probe Light on Fog, Sprites, Points and GPU Particles

- `Fog::with_probe_light`, `Sprite::with_probe_light` and `PointsMaterial::with_probe_light`
  opt in to the light of the scene's `IrradianceVolume`. The fog colour, or the sprite's or
  particle's own colour, is multiplied by the light of the probes around it, averaged over all
  directions, so fog and smoke are dark in shadow and take the colour of nearby surfaces. All
  three are off by default and unchanged without a volume.
- Probe-lit fog covers meshes, sprites, points, lines and reflectors. Ribbons draw no fog.
- Fragment-only custom shaders gained `relic_fog_color(world_pos)`, the fog colour as the
  built-in materials draw it, and `relic_probe_light(world_pos, normal)` and
  `relic_probe_ambient(world_pos)`, which read the volume (`SHADER_PROBE_LIGHT_WGSL`). These,
  and the names `probe`, `probe_sampler`, `probe_tint`, `ProbeLight`, `ProbeTint` and
  `irradiance_volume_*`, are now taken in a fragment-only shader. `ShaderPass` pipelines have a
  third bind group for the probes.
- `GpuParticleParams::with_probe_light` lights compute particles by the volume given to
  `GpuParticleSystem::set_irradiance_volume`. `GpuParticleParams` gained a public `probe_light`
  field.
- `IrradianceVolume::sample_ambient` and `AmbientCube::mean` read the same direction-less light
  on the CPU.
- The `lightmap` example gained two rows: fog over a floor grid and a mirror, dust and smoke,
  without and with probe light.
- `Fog`, `Sprite`, `SpriteEntry` and `PointsMaterial` gained a public `probe_light` field: code
  that builds them with a struct literal must set it.

### Added — WebP Decoding (`relic-image` `webp` Feature)

- Opt-in `webp` feature on `relic-image` (and on the `relic` facade): `decode_webp` /
  `Texture2D::from_webp_bytes` read lossy and lossless **WebP** files, with or without alpha,
  into sRGB RGBA8. `decode_image` and `image_decoder` recognize them by their magic bytes.
- `ImageFormat::WebP` and `ImageError::WebP`. Without the feature a WebP file is still
  recognized and reports `ImageError::Unsupported`.
- `DecodeLimits` applies before anything is allocated, to the canvas and to the bitstream's own
  frame size. Animations, truncated files, and files whose bitstream and canvas sizes differ are
  refused.

### Added — Volumetric Light Shafts

- `LightShaftConfig` (`PostProcessConfig::with_light_shafts`): an opt-in `EffectComposer` stage
  that marches view rays through a uniform haze and samples the shadow maps of directional
  lights (single map or cascades) and, unless `with_spot_lights(false)`, spot lights, so light
  passing an occluder with gaps forms visible beams. A light without a shadow forms none. The
  march runs at half resolution with dithered steps and a depth-aware blur, compiles and
  allocates only once enabled, and frees its targets when disabled.
- `Renderer` feeds the stage each frame; a standalone composer calls
  `EffectComposer::set_light_shaft_sources` with `LightShaftSources`.
- `PostProcessConfig` has a new public field (`light_shafts`); code that builds the struct with
  a literal needs it, `PostProcessConfig::new()` and the `with_*` builders do not.
- `relic-render` example `light_shafts`: one hall with the stage off, on, and on without a
  shadow. `bench_engine` times the 3-light PBR frame with light shafts on.
- Feature scene `light-shafts` in `demo` and `rune-embed`: a colonnade with a sweeping sun.
  `FeatureScene::light_shafts` lets a feature scene ask its host for the pass, and scene
  shortcuts gain an eighth letter (`I`) for it.

### Changed — Instancing Scene Follows the Quality Preset

- In `rune-embed` the `instancing` scene starts with 5k columns on the `Low` preset, 20k on
  `Balanced` and 50k on `High`, so a phone no longer draws the full island. Every column goes
  into the shadow map each frame whatever the camera sees, which lowering the render scale
  does not reduce. A count picked in the scene's controls is kept.
- `FeatureScene::set_detail` and `FeatureDeck::set_detail` tell a feature scene how much its
  host can afford (`Detail::Low`, `Balanced`, `High`).

### Added — Film Grain & Vignette

- `PostProcessConfig::with_film_grain(FilmGrainConfig)` adds monochrome grain to the tone-mapped
  image, which hides banding in dark gradients. The grain is hashed from pixel position and
  `FilmGrainConfig::seed`, so a headless render is repeatable and the grain holds still until
  the application changes the seed. It is added after the anti-aliasing luma is taken, so FXAA
  and SMAA do not mistake it for edges.
- `PostProcessConfig::with_vignette(VignetteConfig)` darkens the image toward the frame edges
  with a configurable intensity, start radius and falloff width.
- Both are off by default and leave the output unchanged while off. `demo` takes `--film-grain`
  and `--vignette`, and the `rune-embed` quality pane has a switch for each. The switches keep
  the chosen preset. The grain there changes 24 times a second while the scene moves and holds
  still at rest, so it never keeps an idle scene drawing.

### Added — Irradiance Volume

- `IrradianceVolume` (`Scene::with_irradiance_volume`, `Scene::irradiance_volume`): a grid of
  `AmbientCube` probes over a world-space box. Every lit mesh without a lightmap receives the
  light of the probes around it as diffuse light, so objects that move through a baked scene no
  longer look detached from it. Instanced, batched, skinned and VAT meshes all read it.
- `IrradianceVolume::from_fn` bakes the probes from a closure, `set_probe` edits one, and
  `sample` reads the same light on the CPU. Changing
  `intensity` uploads nothing. A mesh whose lightmap is faded to intensity `0.0` still counts
  as lightmapped and does not read the volume.
- The probes are stored in a 2D atlas, so the volume works within `downlevel_defaults` and
  needs no 3D texture.
- The `lightmap` example gained a third row: moving spheres lit by a volume baked in the example.
- Cost for scenes without a volume: one uniform test per fragment, within the run-to-run
  noise of a `bench_engine` PBR frame.

### Added — Lightmaps

- `Lightmap` (`Mesh::with_lightmap`, `NodeMut::set_lightmap`): light baked into a texture and
  added to the diffuse light a `StandardMaterial` mesh receives. `with_uv_rect` places a mesh
  inside a shared atlas, so meshes that share one geometry still batch into one draw, and
  `with_intensity` restores the range of an eight-bit bake. Changing the intensity rewrites one
  uniform in place.
- `MeshData::lightmap_uvs` (`with_lightmap_uvs`): a second UV set for the lightmap. It is
  uploaded as its own vertex stream once the mesh is lightmapped, so a second UV set costs
  nothing before that. A lightmapped mesh without one is read through its first UV set.
- glTF import reads a mesh's second UV set (`TEXCOORD_1`) into `MeshData::lightmap_uvs`, and
  `GlbBuilder`, `write_glb` and `GltfExporter` write it back, so a scene unwrapped for baking in
  another tool keeps its lightmap UVs. The lightmap texture is still attached in code.
- Skinned and VAT meshes take a lightmap too (`SkinnedMesh::with_lightmap`,
  `VatMesh::with_lightmap`; `NodeMut::set_lightmap` covers all three), lit the same way as a
  regular mesh. A skinned mesh reads the second UV set of its base mesh.
  `VatMesh::with_lightmap_uvs` gives a VAT surface one, with a UV per control point; without
  it the lightmap is read through the grid's own UVs. Neither kind uploads a UV stream until it
  is lightmapped. `InstancedMesh`, `BatchedMesh` and `Lod` nodes do not read lightmaps.
- `relic-render` example `lightmap`: one room lit at runtime and by baked lightmaps, with a
  skinned sphere and a VAT sheet among its meshes.
- `bench_engine` times a frame of skinned meshes and one of VAT sheets (`--skinned-vat-only`
  runs just those).
- Cost for scenes without lightmaps: the lit mesh shader reads one more texture per fragment,
  about 1–2% of a `bench_engine` PBR frame, and the same on the skinned frame. The VAT frame
  is unchanged.

### Changed — Mesh & Instance Layout (Breaking)

- `Mesh` and `MeshEntry` (`lightmap`) and `InstanceData` (`lightmap_transform`, now 192 bytes)
  gained a field; struct literals need it. A standalone `InstancedMeshPass` drawn with a
  lightmapped bind group needs `ensure_lightmap_uvs` first. The `@group(1)` material layout of
  `DefaultTextures` gained the lightmap texture, uniform and sampler at bindings `6..=8`
  (`DefaultTextures::create_lightmapped_material_bind_group`, `LightmapBinding`,
  `LightmapParams`).
- `SkinnedMesh`, `SkinnedMeshEntry`, `VatMesh` and `VatMeshEntry` (`lightmap`; the VAT pair
  also `lightmap_uvs`), `SkinnedDrawUniforms` (`lightmap_transform`) and
  `VatCarrierKey` (`lightmap_uvs`) gained a field. A standalone `SkinnedMeshPass` or
  `VatMeshPass` drawn with a lightmapped bind group needs its `ensure_lightmap_uvs` first.

### Added — InstancedMesh

- `InstancedMesh` (`Scene::add_instanced_mesh`, `Scene::upsert_instanced_mesh`,
  `NodeMut::instances`): one scene node that draws a geometry and material at many transforms,
  each with an optional linear RGB tint. `set_matrix_at`, `set_transform_at` and `set_color_at`
  change one instance; `update_matrices` rewrites them all.
- Picking reaches the instance: `Scene::pick` and `Scene::pick_screen` walk an `InstanceBvh`
  kept by the mesh and report the instance in `RayHit::instance_id`.
- The renderer keeps the instances in one GPU buffer and uploads only the chunks that changed
  (`RenderStats::uploaded_instances`); a still mesh uploads nothing. Chunks are culled against
  the camera and each shadow view, and the mesh draws in the main, shadow, outline and
  transmission passes on `wgpu::Features::empty()`.
- `NodeMut` setters (`set_material`, `set_geometry`, `set_pickable`, `set_cast_shadow`,
  `set_receive_shadow`, `set_frustum_culled`, `set_double_sided`) and `Scene::material_mut`
  reach an instanced mesh.
- `bench_engine` "50k scatter" (Apple M5, `--release`, 2560x1440 PBR frame with shadows and
  post-processing), one `InstancedMesh` against one `Mesh` node per prop, median (p90):
  - `Scene::pick_screen`: `2.4` µs/ray against `1712`, with the same hits;
  - still: `6.3` ms/frame (`6.3`) against `16.3` (`17.4`);
  - every prop moving each frame: `8.8` (`9.4`) against `16.2` (`16.5`);
  - their parent moving each frame: `7.9` (`8.7`) against `16.3` (`17.3`).
- Costs and limits: moving the node, changing its material, or rewriting all instances
  uploads every instance again. Culling is per chunk of instances, translucent instances are
  not sorted among themselves, shear in an instance matrix is dropped, wireframe and
  `ShaderMaterial` are not drawn, instances take no `CubeCamera` probe lighting, and
  `Scene::raycaster` does not include instanced meshes.
- Feature scene `instancing` in `demo` and `rune-embed`. `FeatureScene::hover` and
  `FeatureScene::click` give a feature scene the pointer ray; `rune-embed` calls them.

### Added — BatchedMesh

- `BatchedMesh` (`Scene::add_batched_mesh`, `Scene::upsert_batched_mesh`, `NodeMut::batch`): one
  scene node that draws several geometries under one material, each at many transforms with an
  optional tint. `add_geometry` and `add_instance` return ids; `set_matrix_at`, `set_color_at`
  and `set_geometry_id_at` change one instance, which keeps its id when it changes geometry.
- A pick reports the instance in `RayHit::instance_id`, counted across the whole batch, and
  `BatchedMesh::geometry_id_at` names the geometry it draws.
- The renderer keeps each geometry's instances in a retained buffer, as it does for an
  `InstancedMesh`: only changed chunks are uploaded, chunks are culled against the camera and
  each shadow view, and the batch draws in the main, shadow, outline and transmission passes on
  `wgpu::Features::empty()`. An instance that changes geometry re-uploads the two geometries
  involved.
- `bench_engine` "50k mixed" (Apple M5, `--release`), one `BatchedMesh` of four low-poly
  geometries against one `Mesh` node per prop: `Scene::pick_screen` median `17.9` µs/ray against
  `1706`, with the same hits; a 2560x1440 PBR frame with shadows and post-processing median
  `10.2` ms (p90 `10.2`) against `24.3` (p90 `24.7`) still, `12.7` ms against `24.5` with every
  prop moving each frame, and `12.1` ms against `24.2` with their parent moving.
- Limits: those of `InstancedMesh`, per geometry. Geometries keep separate vertex buffers and
  cost one draw each per visible range; they are not packed into one arena. A batch suits a few
  geometries with many instances each: with many geometries of a few instances each it draws,
  culls and picks no faster than separate meshes. Changing the geometry of an instance rebuilds
  the spatial index of both geometries, and instances are removed only from the end.
- Feature scene `batching` in `demo` and `rune-embed`.

### Changed — RayHit & RenderStats Fields (Breaking)

- `RayHit` (`instance_id`) and `RenderStats` (`uploaded_instances`) have new public fields; code
  building one with a struct literal must add them.

### Added — Phone Layout, Quality Pane & Device-Aware Presets

- `rune-embed` lays itself out for the window: a phone-sized one keeps the view clear and opens
  the scene menu, the scene's controls and the quality pane one at a time from a row of chips,
  scrolling when a panel is taller than the screen. The dock drops its keycaps, the HUD respects
  safe-area insets, and the lens widens so a scene fits an upright screen without receding into
  its distance fog. A scene at rest also draws on load instead of waiting for the first input. The desktop scene
  menu takes the width of its widest entry, so a long label no longer runs under its keycap.
- A quality pane (`Q`, or the Quality button) switches render scale, 4× MSAA, post-processing,
  bloom, SSAO, FXAA and the Physics scene's GPU particle count while the scene runs, with
  `Low`, `Balanced` and `High` presets.
- `Auto` picks the preset from the device (GPU class from the adapter, and in the browser the
  page's report of form factor, cores and memory) and steps down a preset while frames stay
  slow. `--quality auto|low|balanced|high` and `?quality=` in the browser override it; headless
  renders keep the full look.
- `ViewportPool::set_render_scale` renders slots below their laid-out size and filters them up
  (`render_size`, `RelicFrame::slot_render_size`), and `ViewportPool::set_samples` switches MSAA
  at run time.
- `ViewportSlot::on_zoom_factor` also answers a trackpad or touchscreen pinch.

### Added — Render Targets, Mirrors, Shadow Catchers & Reflection Probes

- `RenderTarget` (`Scene::add_render_target`): another camera of the scene, or a scene of its
  own (`with_scene`), drawn into a texture. `RenderTargetId::texture()` goes in any material map
  of a `StandardMaterial` or a `ShaderMaterial`, for monitors, portals and picture-in-picture.
  Nested targets stop at a fixed depth, and a target shows black inside its own view.
- `Reflector` (`Scene::add_reflector`): a planar mirror. The scene is drawn from the reflected
  camera (`mirror_camera`) with an oblique near plane, and `roughness` blurs the reflection.
  Up to `MAX_REFLECTORS` are drawn per frame; mirrors do not appear in other offscreen views.
- `ShadowMaterial` (`Mesh::shadow_catcher`, `StandardMaterial::shadow_catcher`): a surface that
  is invisible except for the directional, spot and point-light shadows cast on it, so the
  skybox or a UI backdrop shows through.
- `CubeCamera` (`Scene::add_cube_camera`, `Mesh::with_env_probe`): six views from a point,
  convolved into a local environment that lights the meshes bound to it.
- `RefreshPolicy` (`EveryFrame`, `Once`, `Interval`) sets how often a target or probe is redrawn;
  `request_refresh` forces one. All of it runs on `wgpu::Features::empty()` with no readback.
  `Scene::remove_render_target` and `Scene::remove_cube_camera` release a view's GPU target at
  once, `Scene::clear` drops them all, and views unused for the eviction horizon are released
  too (`Renderer::offscreen_view_count`, `RenderStats::offscreen_views`). One renderer can draw
  several scenes: each keeps its own captures.
- Each view is a further pass over the scene. `bench_engine` (2560x1440, 4x MSAA, Apple M5,
  `--release`) on its 3-light PBR frame, median `13.2` ms/frame: `18.7` with a ground mirror,
  `16.5` with a 1024² render target, `21.4` with a 256 px probe re-captured every frame. A
  scene without offscreen views is unchanged ("128-Light PBR Grid" `23.06` on `main`, `23.12`
  here).
- `Camera::clip_plane` (`with_clip_plane`) clips a view against a world-space plane through an
  oblique projection; `Camera::unclipped_proj_matrix` is the projection without it.
- Feature scene `reflections` in `demo` and `rune-embed`.

### Changed — Camera, Material & Mesh Fields (Breaking)

- `Camera` (`clip_plane`), `StandardMaterial` (`shadow_catcher`), `Mesh` and `MeshEntry`
  (`env_probe`) and `RenderStats` (`offscreen_views`) have new public fields; code building one
  with a struct literal must add them or start from a constructor.

### Added — Rectangular Area Lights & Physical Material Lobes

- `RectAreaLight` (`Scene::add_rect_area_light`, `LightHelper::rect_area`): a one-sided glowing
  panel shaded with linearly transformed cosines, so its highlight keeps the panel's shape and
  blurs with roughness. The LTC table is embedded in `relic-render` and regenerated by
  `examples/ltc_fit.rs`. Area lights share the existing light budget and cast no shadows.
- `StandardMaterial` gains three lobes, each skipped by the shader at its default:
  - volume attenuation (`with_attenuation`, `tinted_glass`): transmitted light is absorbed along
    `thickness` toward `attenuation_color`;
  - anisotropy (`with_anisotropy`, `brushed_metal`): highlights stretched along a rotatable
    tangent, for punctual lights and the environment (area-light highlights stay isotropic);
  - thin-film iridescence (`with_iridescence`, `with_iridescence_thickness`, `soap_bubble`).
- glTF import and export read and write `KHR_materials_volume` attenuation,
  `KHR_materials_anisotropy` and `KHR_materials_iridescence` factors (their textures are ignored).
- `InstanceData` and `SkinnedDrawUniforms` carry the new parameters, set with
  `with_volume_absorption`, `with_anisotropy` and `with_iridescence`.
- Feature scene `area-lights` in `demo` and `rune-embed`.

### Changed — Material & Instance Fields (Breaking)

- `StandardMaterial`, `ImportedMaterial`, `InstanceData` and `SkinnedDrawUniforms` have new public
  fields for the lobes above; code building one with a struct literal must add them or start from
  a constructor and the `with_*` builders. Instance records are larger.
- `StandardMaterial::thickness` is now a length in the mesh node's space: static, LOD and
  vertex-animated meshes multiply it by the mean of the node's world scale axes, so refraction and
  absorption follow a scaled model (as glTF defines `thicknessFactor`). Transmissive meshes under
  a scaled node refract differently than before; skinned meshes still use it unscaled.
- The extra shader inputs cost about 3% on light-heavy frames even with every lobe at its
  default. `bench_engine` "128-Light PBR Grid" (2560x1440, 4x MSAA, Apple M5, paired runs of 100
  frames): median `26.6` to `27.5` ms/frame; with culling off `39.2` to `40.2`; with three lights
  `14.8` to `15.3`. The other lines are unchanged. Most of it is the anisotropic distribution
  term, which runs for every light without a branch because a branch there cost more.

### Changed — Faster SSAO Blur

- `relic-render` (`EffectComposer`): the SSAO pass stores a scene depth beside each
  occlusion value, so the depth-aware blur reads one texel per tap instead of an occlusion texel
  and a scene depth sample (`bench_engine` post-processing at `2560×1440`: `4.68` → `4.05 ms/frame`
  median, `4.71` → `4.07` p90). Depths from `0.5` up are stored exactly, so those pixels are
  unchanged; nearer depths round down by less than `2^-24`, which can change a blurred pixel
  slightly, mostly under orthographic cameras. The unblurred occlusion target grows from one to four
  bytes per texel at half resolution, and `estimated_post_attachment_bytes` now counts it.

### Changed — Faster Selection Outline

- `relic-render` (`EffectComposer`): the selection outline finds each pixel's nearest silhouette
  pixel in two passes, along rows and then down columns, instead of searching the whole
  neighbourhood per pixel (`bench_engine` post-processing at `2560×1440`: `7.00` → `4.68 ms/frame`
  median, `7.06` → `4.72` p90). The ring is unchanged. While an outline is active the composer
  holds one more single-channel target at the HDR resolution.

### Changed — Physics Contacts Reused Within a Step

- `relic-physics` (`PhysicsWorld::step`): contacts are detected in full at the start of each step,
  and later substeps detect a body's contacts again only once it is about to have moved more than
  a centimetre since they were last detected, reusing the rest (`bench_engine` 200-body world:
  `846` → `763 us/step` median, `848` → `766` p90). A body that covers more than half a
  centimetre per substep is still checked every substep, so a contact that begins mid-step goes
  unseen for at most a centimetre plus one substep of travel. Geometry thinner than about a
  centimetre can be passed at low speed where `EverySubstep` stops the body. Simulations stay
  deterministic, but results differ from earlier versions.
- `PhysicsWorld::contact_manifolds` can now return a manifold detected earlier in the step than
  the last substep; its points then describe the bodies as they were when it was detected.
- `ContactRefresh` (`PhysicsWorld::contact_refresh`, `with_contact_refresh`) selects the behaviour:
  `MovedBodies` is the default, and `EverySubstep` restores the previous stepping bit for bit.
- `bench_engine` reports the physics world under both settings.

### Changed — Clustered Light Culling

- `relic-render`: forward shading no longer loops over every light for every fragment. Each frame
  the renderer bins the range sphere of every point and spot light with a cutoff range into screen
  tiles and view-depth slices on the CPU, uploads the per-cluster light masks as a small
  `Rgba32Uint` texture, and the mesh, skinned and VAT fragment shaders visit only the lights of
  their cluster. Directional, hemisphere and unbounded lights still reach every fragment, and the
  image is unchanged. It needs no optional `wgpu` feature, storage buffer or compute shader, and
  the masks are rebuilt only when the camera or the lights change.
  `bench_engine` "128-Light PBR Grid" (2560x1440, 4x MSAA, Apple M5): median `38.8` to `26.2`
  ms/frame, p90 `39.8` to `27.0`. Passes without cluster masks keep the plain loop over every
  light, so the same frame with culling off stays at `main`'s cost (`38.8` to `39.2`). With only
  three lights, two of them with a range and so still culled, the frame goes from `13.9` to
  `14.8`, at the edge of run-to-run noise. `bench_engine` reports both cases under line 2.
- `Renderer::set_light_culling(false)` turns it off; `prepare` + `draw` into a caller-owned render
  pass always shade unculled. `RenderStats::clustered_lights` reports how many lights a frame
  binned (`0` when it was shaded unculled).

### Added — Lazy Contact Shadows, SSR, Depth of Field & SMAA

- `EffectComposer` gains four opt-in stages, each off by default in `PostProcessConfig`. A stage
  compiles its pipelines and allocates its render targets only once enabled and frees the targets
  when disabled, so a config that never enables one costs no VRAM and no passes. All four keep
  `wgpu::Features::empty()`.
  - `ContactShadowConfig` (`with_contact_shadows`): a short screen-space depth raymarch toward the
    key light for the crevice shadows a shadow-map texel misses. `Renderer` supplies the scene's
    primary directional light unless its intensity is zero; standalone composers call
    `set_contact_shadow_light`.
  - `SsrConfig` (`with_ssr`): Hi-Z raymarched reflections, blurred by roughness through an HDR
    color pyramid and faded to the existing image-based specular at screen edges and above
    `max_roughness`. Receivers are opaque instanced meshes (`SsrSurfacePipeline` prepass, using
    per-instance roughness and metallic); skinned, vertex-animated and custom-shader geometry is
    reflected but does not reflect.
  - `BokehConfig` (`with_bokeh`): thin-lens depth of field from `focus_distance`, `focal_length`,
    `aperture_fstop` and `max_blur`, gathered at half resolution without bleeding a blurred
    background onto in-focus foreground.
  - `SmaaConfig` (`with_smaa`): SMAA 1× (luma edges, analytic coverage weights, neighborhood
    blend) replacing FXAA while enabled. Diagonal and corner pattern refinement is not included.
- `examples/demo`: `--contact-shadows`, `--ssr`, `--bokeh FOCUS_DISTANCE` and `--smaa`.

### Changed — `PostProcessConfig` Fields (Breaking)

- `PostProcessConfig` has four new public fields (`contact_shadows`, `ssr`, `bokeh`, `smaa`); code
  building it with a struct literal must add them or switch to `PostProcessConfig::new()` and the
  `with_*` builders.

### Changed — BVH Raycast Performance

- `relic-core` (`Bvh::raycast`, `MeshData::raycast`): rays now traverse a four-wide collapse of the
  SAH tree, testing four child boxes and up to four leaf triangles per SIMD step, so a ray takes
  far fewer unpredictable branches (`bench_engine` 10k rays against a 10k-triangle torus:
  `196` → `167 ns/ray` median, `202` → `175` p90). The binary traversal still serves
  axis-parallel rays and meshes edited since the tree was built.
  - Both traversals agree on hit or miss. When a ray hits two triangles at near-equal distance
    (overlapping coplanar triangles, or a ray through a shared edge or vertex) away from the
    origin, which one is reported can differ and the distance can differ by floating-point
    rounding.
  - The wide tree is kept alongside the binary one, so a built `Bvh` uses a little over twice the
    memory, and `Bvh::build` takes about 4% longer (`2.09` → `2.18 ms` median for that torus).
  - `BvhTraverseStats::nodes_visited` counts four boxes per wide node visited.

### Changed — Physics Step & Splat Sort Performance

- `relic-physics` (`PhysicsWorld::step`): the contact velocity solver keeps each contact
  direction's angular terms precomputed and applies impulses without data-dependent branches,
  prepared contacts are stored flat, and the broadphase sorts and tests pairs with cheaper
  comparisons (`bench_engine` 200-body world: `1187` → `836 us/step` median, `1188` → `837` p90).
  Simulations stay deterministic, but positions differ in the last bits from earlier versions.
- `relic-core` (`SplatDepthSorter`): one read of the keys fills all three radix histograms and the
  scratch buffer is no longer refilled between sorts (`bench_engine` 1M-splat CPU re-sort:
  `5.65` → `4.82 ms/sort` median, `5.76` → `4.91` p90).
- `bench_engine --cpu-only` runs just the physics and raycast workloads.

### Added — Browser (WebGPU) Build & GitHub Pages

- `examples/rune-embed` builds for `wasm32-unknown-unknown` and runs all twelve studio scenes in the
  browser on WebGPU. `scripts/web-build.sh` (`just build-web`) produces the static site with the pinned
  Rune revision's own web build script plus `examples/rune-embed/web/index.html`, which checks for
  a WebGPU adapter before fetching the wasm and explains a missing one. `just run-web` builds it,
  serves it on `localhost` and opens it.
- `.github/workflows/pages.yml` builds the site on every push and pull request and deploys `main`
  to GitHub Pages.
- `examples/rune-embed` enables Rune's `native-file-dialog` feature on desktop targets only (Rune
  rejects it on `wasm32`); in the browser the glTF Export file buttons report that no dialog is
  available.
- The browser page fetches Rune's `Inter-SemiBold.ttf` and hands it to the app at startup, so the
  Text scene and the glTF Export captions show lettering there too (a browser has no system font
  files to read).

### Added — Composable GPU Context Options

- `relic-render` (`GpuContextOptions` / `GpuContext::headless_with`): one builder for headless
  devices whose options combine, so `with_compute(true)` and `with_texture_compression(true)` can
  be set on the same device. `headless`, `headless_compute`, and
  `headless_with_texture_compression` remain as shorthands with unchanged behaviour, and
  `GpuContext::headless()` still requests `wgpu::Features::empty()`.
- `relic-render` (`RenderStats::compressed_textures` / `texture_bytes`,
  `GpuTexture2D::byte_size`): how many cached textures hold block-compressed levels and how much
  GPU memory the cached textures occupy, to measure what compressed upload saves.
- The windowed `relic-demo` requests the texture-compression features its adapter offers. Headless
  snapshots keep decoded textures so committed images match across machines.
- `relic-rune`: documented `RelicConfig::features(TEXTURE_COMPRESSION_FEATURES)` and its cost on
  macOS, where Rune falls back from its native Metal backend to wgpu for the whole app. It stays
  off by default.

### Added — Camera Rigs

- `relic-physics` (`MapControls`): ground-plane map camera. Primary drag pans with the grabbed
  ground point pinned under the cursor, `zoom_at` zooms toward the ground point under the cursor,
  secondary drag turns within pitch limits, and `pan_by` slides along the heading.
- `relic-physics` (`ArcballControls`): quaternion arcball about a focus point with no fixed up
  direction, so it turns through the poles without locking; the point grabbed at press follows
  the cursor, with `roll_by`, view-plane pan, and clamped zoom.
- `relic-physics` (`FlyControls`): free-flight camera driven by `FlyInput` thrust, look, roll, and
  boost, with closed-form velocity and position integration (a straight path under steady thrust
  does not depend on the step size) and an upright first-person mode (`with_upright`).
- All three take plain `PointerEvent` / axis input, ease toward their goal, and report
  `is_settled` so hosts can stop redrawing. Drags are explicit `MapDrag` / `ArcballDrag` state
  machines. `relic-render` example `camera_rigs` renders a scripted tour of all three.

### Added — glTF 2.0 Export & PNG Codec

- `relic-core` (`GltfExporter` / `write_glb`): serializes a `Scene`, or the subtrees selected with
  `GltfExporter::with_root`, into binary `.glb` (`write_glb`) or base64-embedded `.gltf`
  (`write_gltf`) — node hierarchy and TRS transforms, `Mesh` geometry, `MorphTarget`s and weights,
  `SkinnedMesh` + `Skeleton` skins, the finest `Lod` level, `StandardMaterial` /
  `PhysicalMaterial` with `KHR_materials_clearcoat` / `_transmission` / `_volume` / `_ior` /
  `_sheen` / `_emissive_strength`, embedded textures, and `AnimationClip` translation, rotation,
  scale, and morph-weight tracks (`with_clip` / `with_clips`). Materials, textures, skeletons,
  and geometry shared between nodes are written once; `uv_scale` / `uv_offset` are baked into
  texture coordinates; hidden nodes are skipped unless `with_only_visible(false)`. Joints outside
  the selection are exported as empty nodes so skins stay intact.
  `parse_glb(&write_glb(&scene))` round-trips geometry, materials, hierarchy, skins, and animations.
  Scene values glTF forbids (non-unit rotations, material factors outside `0..=1`, unsorted key
  times, out-of-range indices, repeated joints, skeletons without a common parent) are repaired
  or left out so the file stays valid; the module docs list each case.
- `relic-core` (`encode_png` / `decode_png`): zero-dependency, zero-`unsafe` PNG codec — an 8-bit
  RGB/RGBA encoder with adaptive scanline filters and LZ77 + fixed-Huffman DEFLATE, and a decoder
  for every non-interlaced color type and bit depth that refuses images of more than
  `MAX_PNG_PIXELS` pixels. Exported `.glb` textures are standard `image/png`
  (`GltfImageFormat::Png`), and the glTF loader now decodes embedded PNG images without an
  external `ImageDecoder`, up to `GltfLoadOptions::max_image_pixels` per asset (default `2^27`
  pixels, 512 MiB of RGBA8 kept; `with_max_image_pixels`). PNGs past that budget are handled
  like undecodable images. The budget covers PNG only.
- `ImportedMaterial::from_standard_material`, the inverse of `to_standard_material` up to
  rounding; values outside the ranges glTF allows are clamped.
- `relic-render` example `glb_round_trip`: renders a scene and its `.glb` round trip side by side.


### Added — Gaussian Splat Rendering

- `relic-render` (`SplatPass` / `SplatMesh`): anisotropic 3D Gaussian splat rendering. Each splat
  is one instanced quad stretched over the ellipse its 3D covariance projects to (perspective or
  orthographic), blended back to front, depth-tested against geometry already in the target, and
  never writing depth. `SplatPass::upload` packs a `GaussianSplatCloud` into a float texture once;
  the only per-view data is a `u32` draw order, which the CPU sort rebuilds only when the view
  direction or the mesh's rotation or scale changes. Runs on `wgpu::Features::empty()` with
  downlevel limits.
- Draw order comes from the CPU radix sort by default. With `--features compute` on a capable
  device, `SplatSortMode::Auto` sorts on the GPU (a 16-bit counting sort over the visible depth
  range, logarithmic in distance, written straight into the instance buffer with no upload or
  readback); `SplatSortMode::Cpu` forces the exact CPU order.
- `SplatFootprint::project` mirrors the shader's projection on the CPU for picking and bounds.
  `SplatDepthSorter::sort_positions` sorts bare centers. `RenderError::SplatCapacity` reports a
  cloud too large for one mesh.
- `relic-render` example `splat_viewer`: renders a capture or a procedural cloud through
  `SplatPass` inside the `Renderer`'s pass, beside the isotropic point preview.

### Added — Texture Mipmaps & Anisotropic Filtering

- `relic-core` & `relic-render` (automatic mipmaps, opt-in anisotropy): `TextureFilter::Linear`
  textures are now uploaded with a full mip chain and sampled trilinearly, removing Moiré aliasing
  on minified and grazing-angle surfaces (about a third more GPU memory for a square texture). SDF
  font atlases opt out. A render-pass `MipGenerator` builds missing levels on upload with render
  passes only (`wgpu::Features::empty()`, no compute or storage textures) and averages sRGB color in
  linear light with an area-weighted box filter, exact for odd sizes too. `Texture2D` gains
  `with_mip_levels` / `try_with_mip_levels` (precomputed chains, uploaded as-is), `with_cpu_mipmaps`
  (the same filter on the CPU, rebuilt when `with_srgb` changes), `with_generate_mipmaps(false)`
  (opt out), and `with_anisotropy(1..=16)` (default `1`, off; limited to adapter support).
  `GpuTextureDesc` gains `with_mip_level_count` / `with_full_mip_chain` / `with_anisotropy`, and
  `GpuTexture2D` gains `write_mip_level`. `TextureFilter::Nearest` textures and directly constructed
  `GpuTexture2D`s keep a single level. New `texture_filtering` example renders the comparison.

### Added — `.ply` & Gaussian Splat Loaders

- `relic-core` (`parse_ply` / `PlyAsset`): zero-dependency, zero-`unsafe` Stanford `.ply` reader
  and writer for `ascii`, `binary_little_endian`, and `binary_big_endian` files — positions,
  normals, sRGB or linear vertex colors, texture coordinates, and polygon faces (fan-triangulated),
  with every scalar type under its classic and sized names and unknown elements skipped.
  `PlyAsset::to_points` builds a colored `Points` cloud, `to_meshes` builds `MeshData` (computing
  normals when the file has none and splitting above 65 535 vertices), and `to_bytes` writes any
  of the three encodings. Header counts never drive allocation beyond what the file can hold.
- `relic-core` (`GaussianSplatCloud`): `parse_ply_splats` reads 3D Gaussian Splatting `.ply`
  captures (log-scale, opacity logit, and band-0 color decoded to scale, `0..=1` opacity, and
  linear RGB) and `parse_splat` reads 32-byte `.splat` records; `to_splat_bytes` / `to_ply_bytes`
  write both. `GaussianSplat::covariance`, a reusable back-to-front radix `SplatDepthSorter`, and
  `GaussianSplatCloud::to_points` (an isotropic soft-disc preview through the existing points
  pass) cover the CPU side of splat rendering.
- `relic-render` example `ply_viewer`: renders a `.ply` or `.splat` file headlessly to PNG.

### Added — Curves, 2D Shapes & Swept / Extruded Geometry

- `relic-core` (GPU-free, `glam`-only): parametric `Curve<V>` trait (`Curve2` / `Curve3`) with
  `LineCurve`, `QuadraticBezierCurve`, `CubicBezierCurve`, `CatmullRomCurve` (centripetal / chordal
  / uniform, open or closed), `EllipseCurve`, composite `CurvePath`, `ArcLengthTable` arc-length
  parameterization (`point_at`, `spaced_points`), and twist-free parallel-transport `CurveFrames`.
- `Path2D` pen commands (`move_to`, `line_to`, `quadratic_to`, `cubic_to`, `arc`, `ellipse`,
  `spline_through`, `close`) and `Shape2D` outlines with holes (`rect`, `rounded_rect`, `circle`,
  `ellipse`, `regular_polygon`, `star`), triangulated by a boundary-conforming, spatially indexed
  ear-clipping `triangulate_polygon` (`ShapePoints`, `ShapeGeometry`, `shape_mesh`).
- `ExtrudeGeometry` / `extrude_mesh` (depth extrusion with `ExtrudeOptions`: `Bevel` chamfers or
  rounded rims and crease-angle smooth/hard normals), `ExtrudeGeometry::along` /
  `extrude_along_mesh` (`SweepOptions`: sweep along any `Curve3`, open-capped or closed),
  `TubeGeometry` / `tube_mesh` (`TubeOptions`), and `LatheGeometry` / `lathe_mesh`
  (`LatheOptions`) — `MeshData` with `0..=1` UVs, outward winding, and `Bvh` picking; closed solids
  are watertight for well-formed shapes (holes inside the outline, touching nothing).
- Builders fit `MeshData`'s `u16` index budget by lowering their own resolution (steps, bevel
  segments, then outline detail, or hole detail and the smallest holes when the holes are what
  fills the budget) instead of failing, and clamp oversized segment counts
  (`MAX_CURVE_SEGMENTS`). `triangulate_polygon` does not bound its work on outlines that cross
  or touch themselves: see its module docs for measured costs and limits.
- `examples/geometry` (`just geometry`): headless gallery of the new shapes rendered to PNG.

### Added — TrueType Fonts, Extruded 3D Text & SDF Labels

- `relic-core` (still `glam`-only, zero new dependencies): bounds-checked TrueType parser `Font`
  (`Font::from_bytes`, `load_font_from_path`; `.ttf` and the first face of a `.ttc`) covering
  simple and composite `glyf` outlines, Unicode `cmap` formats 0 / 4 / 6 / 12, `hmtx` advances, and
  legacy `kern` pairs, with glyphs addressed by a `GlyphId` newtype. Truncated or corrupt data
  returns a `FontError`; `CFF` and `WOFF` fonts are reported as `FontError::UnsupportedOutlines`.
  Parsing and decoding are budgeted for untrusted fonts: one glyph holds at most 8 192 points,
  1 024 contours, and 512 components; `Font::try_outline` reports a glyph the font cannot supply,
  and `Font::outline` draws it as nothing.
- `GlyphOutline` → `Path2D` / `Shape2D` conversion, and `Shape2D::from_contours` with `FillRule`
  (`EvenOdd` nesting or winding-directed `NonZero`) for grouping loose contours — glyphs or
  imported vector art — into solids with holes.
- `TextLayout` (kerning, letter spacing, line height, `TextAlign`, multi-line), `TextGeometry` /
  `text_mesh` (beveled `ExtrudeGeometry` lettering merged into one `u16`-budgeted mesh, or flat at
  zero depth) and `TextGeometry::glyphs` (one shared mesh per letter for per-letter animation).
  `text_mesh` returns a `TextMesh` whose `omitted` counts the letters that did not fit.
- `SdfFontAtlas` (CPU-baked signed-distance-field glyph atlas as a `Texture2D` that keeps its
  `Font`), `SdfTextGeometry` / `sdf_text_mesh` label quads laid out from the atlas alone, and
  `SdfFontAtlas::material` (alpha-tested at the outline, so labels stay crisp at any magnification
  and cast glyph-shaped shadows). Only glyphs that found room in the atlas are rasterized, so
  rasterizing is bounded by the atlas size whatever character set is requested (up to about a
  minute for a default-size atlas of glyphs built to be as costly as allowed); sizing the cells
  still decodes every requested glyph once. `SdfFontAtlas::omitted`
  and `TextMesh::omitted` report glyphs and letters that were left out.
- `examples/geometry --font Font.ttf [--text TITLE]`: adds an extruded title and SDF captions.

### Added — Compressed Texture Upload (BC / ASTC)

- **Block-compressed textures stay compressed on the GPU when the device opts in.**
  `Texture2D::try_with_compressed` attaches `CompressedTexture` levels (`CompressedFormat`: BC1,
  BC3, BC4, BC5, BC7, ASTC LDR) next to the RGBA8 pixels, and `decode_ktx2` now keeps a KTX2
  file's original blocks that way. `GpuContext::headless_with_texture_compression()` (or
  `supported_texture_compression(&adapter)` for applications that create their own device)
  requests whichever of `TEXTURE_COMPRESSION_BC` / `TEXTURE_COMPRESSION_ASTC` the adapter offers;
  the renderer then uploads the blocks undecoded through `GpuTexture2D::from_compressed`, using a
  quarter of the GPU memory of RGBA8 for BC3 / BC7 and an eighth for BC1. Nothing is required:
  existing constructors still request `wgpu::Features::empty()`, and a device without the feature,
  an image size that is not a multiple of the block size, or a compressed chain with fewer mip
  levels than the RGBA8 path would produce all fall back to the RGBA8 pixels, as does BC4 / BC5
  on a texture flagged sRGB. For a decoded KTX2 file the two paths differ by at most 2/255.
  `with_mip_levels` and `with_cpu_mipmaps` drop the blocks, since they replace the chain the
  blocks hold. `Texture2D::without_compressed` drops them to save CPU memory.

### Added — KTX2 Texture Containers (`relic-image` `ktx2` Feature)

- Opt-in `ktx2` feature on `relic-image` (and on the `relic` facade): `decode_ktx2` /
  `Texture2D::from_ktx2_bytes` read 2D **KTX2** files holding `R8G8B8(A8)`, **BC1 / BC3 / BC4 /
  BC5 / BC7**, or **ASTC LDR** (all fourteen 2D block footprints) data, with optional **Zstandard**
  or **zlib** level supercompression. Blocks are decoded to RGBA8 in software, so the textures
  work on every GPU. The file's mip levels become the texture's precomputed mip chain
  (`levelCount = 0` leaves generation to the renderer) and its `VkFormat` selects sRGB or linear.
  `decode_image` and `image_decoder` recognize KTX2 by its magic bytes. Cube maps, arrays, 3D
  textures, HDR formats, and Basis Universal payloads return the new `ImageError::Unsupported`;
  malformed containers return `ImageError::Ktx2`. `ImageFormat` and `ImageError` are now
  `#[non_exhaustive]`.

### Added — `relic-image` Crate (PNG & JPEG Texture Decoding)

- New GPU-free `relic-image` crate decoding **PNG** (every color type and bit depth, palette,
  `tRNS`, Adam7 interlacing) and **JPEG** (baseline and progressive; grayscale, YCbCr, CMYK / YCCK)
  files into sRGB RGBA8 `Texture2D`s: `decode_png`, `decode_jpeg`, `decode_image` (format from magic
  bytes), the `Texture2DImageExt` trait (`Texture2D::from_png_bytes` / `from_jpeg_bytes` /
  `from_image_bytes`), and `image_decoder`, a drop-in `ImageDecoder` for
  `GltfLoadOptions::with_image_decoder` so glTF / GLB files with PNG or JPEG textures load without
  custom code. `#![forbid(unsafe_code)]`, built on `png` and `zune-jpeg` (SIMD features off);
  malformed input returns `ImageError` and `DecodeLimits` caps the decoded size (`8192 × 8192`
  pixels by default) before allocation. `relic-core` stays `glam`-only. Re-exported as
  `relic::image` and in the prelude behind the opt-in `image` feature of `relic`. New
  `image_textures` example in `relic-render`. Truncated JPEGs (no end-of-image marker after the
  scans), JPEGs whose first component is sampled more coarsely than another, and baseline JPEGs
  stored one component per scan with vertical subsampling are rejected; palette PNGs with malformed
  `PLTE` / `tRNS` chunks decode without panicking; `ImageFormat`, `ImageError` and `DecodeLimits`
  are `#[non_exhaustive]`. Peak memory while decoding is two to three times the decoded RGBA8 size.
  The prelude carries `decode_image`, `image_decoder`, `Texture2DImageExt` and the types;
  `decode_png` and `decode_jpeg` are reached as `relic::image::decode_png` / `decode_jpeg`, since
  the prelude's `decode_png` is `relic-core`'s own non-interlaced decoder.

### Added — Example scene registry

- `examples/scenes`: `feature` registry of single-topic scenes (`FeatureScene`, `FeatureInfo`,
  `FEATURES`, `FeatureDeck`) whose controls are declared as data (`Control`, `ControlInput`,
  `Readout`), a scene `catalog` (`SceneKind::all`, `group`, `name`, `digit`, `from_digit`,
  `SceneGroup`), `CameraPreset::beside_hud`, and a first registry scene, **Primitives**
  (`--scene primitives`, `[7]`).
- `examples/rune-embed`: right-hand panel generated from a feature scene's explanation, readouts,
  and controls. `examples/demo` renders feature scenes on `[7]`–`[9]`.
- `examples/scenes` (`CameraPreset::beside_menu`): with the HUD, each engine scene's home camera
  backs off 7% and shifts slightly right so nothing sits under the scene menu.

### Added — Feature scenes for geometry, text, glTF export, splats & camera rigs

- `examples/scenes`: five registry scenes with their own controls — **Geometry** (`geometry`:
  bevel style, extrusion depth, tessellation detail), **Text** (`text`: word, depth, letter
  spacing, bevel, SDF captions, per-letter wave), **glTF Export** (`gltf-export`: `.glb` or
  `.gltf`, whole scene or one subtree, decoded copy beside the source), **Splats** (`splats`:
  Gaussians or points, density, `.ply` or `.splat` codec, spin), and **Camera Rigs**
  (`camera-rigs`: Orbit, Map, Arcball, Fly).
- `FeatureScene` gains optional hooks: `configure(&HostSetup)` (HUD framing, splat support,
  lettering font), `camera` + `gesture(Gesture)` for scene-owned cameras, and `splats()`
  returning a `SplatLayer` for the host to draw. `FeatureDeck::for_host`, `with_system_font`,
  and `find_system_font`.
- `examples/rune-embed`: draws feature scenes' splat layers with `SplatPass` inside the scene
  pass, routes viewport gestures and the turntable to scene-owned cameras, and takes
  `--font FONT.ttf` for lettering. Choice controls show their hint line.
- Text scene: a text field for your own lettering (up to 24 characters, scaled to fit the stage),
  which now floats clear of the floor, descenders and bevel included.
- glTF Export scene: **Export file…** saves the selected export and **Import .glb / .gltf…** loads
  a file as the source, fitted onto its pad and round-tripped like the built-in scene.
- Feature registry: `Control::text`, `open_file`, and `save_file`, `ControlInput::Text` / `File`,
  `FeatureScene::export` and `status`. `rune-embed` renders them with a text field and the system
  file dialogs, and gains `--set CONTROL=VALUE` to operate any control from the command line; a
  setting that cannot be applied ends the run with a non-zero status. An imported file that
  nests its nodes more than 64 deep, or in a loop, is refused with a status line.
- Scene shortcuts continue past `9` with the primary modifier and a letter (`⌘A`, `⌘B`, `⌘C`;
  `Ctrl` off macOS) in `rune-embed` and `demo` (`SceneShortcut`, `SceneKind::shortcut`,
  `from_letter`).

### Fixed

- `relic-render`: a wireframe mesh whose `Geometry::Custom` data was replaced could be drawn with
  the edges of a mesh that had been freed. The wireframe edge cache keys custom geometry by
  address and now keeps the mesh alive while its entry exists, releasing it at the end of the
  first frame in which nothing else holds it.
- `relic-render`: a skinned mesh whose `SkinnedMeshEntry::base_mesh` was replaced could keep
  being drawn with the vertex and index buffers of the mesh it replaced. The renderer told the
  two apart by address, which the new mesh can inherit from the freed one; it now holds the
  uploaded mesh and compares handles. The GPU buffers of a skinned mesh whose base mesh nothing
  else holds any more are released at the end of that frame instead of 240 frames later.
- `relic-render` (`compute`): `GpuParticleSystem` / `GpuSpringCloth::sync_physics_world` could
  keep colliding against a removed `TriMesh` body's triangles when a body with a rebuilt mesh of
  the same size was added in its place, for the same address-reuse reason. The systems now hold
  the `TriMesh` meshes of the last sync until the next `sync_physics_world` or `clear_colliders`.
- `SpringValue` / `SpringVec3` (and with them `SpringCamera`) now come to rest when their value is
  far from zero. Near the target a step became shorter than the float spacing, so the value
  stopped a few increments short with a velocity that never decayed and `is_settled` stayed
  false, which kept spring-driven views animating instead of idling.

### Changed

- `examples/rune-embed`: the top scene tab bar is replaced by a grouped scene menu on the left
  (**Engine** / **Features**). Scene menu element keys now follow `--scene` names
  (`tab-raycast`, `tab-postfx`, `tab-studio`, `tab-physics`).
- `examples/scenes`: `SceneKind` gains `Feature(FeatureId)`; `SceneKind::home_camera` and
  `home_camera_with_hud` are no longer `const fn`.
- glTF import derives `StandardMaterial::emissive` as peak `emissiveFactor` ÷ peak base color
  (Relic emits `color × emissive`), so dim-colored emitters keep their brightness, and honors
  `KHR_materials_emissive_strength`. `GlbBuilder` writes emitters brighter than `1.0` as a
  normalized `emissiveFactor` plus that extension, declares every material extension in
  `extensionsUsed`, and exports additive materials as `BLEND` instead of `OPAQUE`.
- `relic-render` browser WebGPU portability: PBR and skinned mesh shaders index the shadow-slot
  uniform array directly instead of a 16-way `switch`, which Chrome's WGSL pipeline shaded ~6× slower
  (shadowed `2816×1546` 4× MSAA scenes: `2–6 FPS` → `60 FPS`; native `bench_engine` 128-light grid
  `45.0` → `38.7 ms/frame`), and the `GpuParticleSystem` lattice hash parenthesizes mixed `*` / `^`
  so strict WGSL parsers accept it. Rendered output is unchanged.
- **Engine Memory, Bandwidth & CPU Performance Pass (`relic-core`, `relic-render`):**
  - *TBDR MSAA + Depth Discard (`OffscreenTarget`, `Renderer`):* `begin_load` now discards
    transient `4×` MSAA color on resolve, and `begin_with_msaa_and_depth_store` /
    `begin_load_with_depth_store` allow `Renderer` to discard `4×` MSAA depth on Apple Silicon TBDR
    whenever SSAO and selection outlines are inactive (and in direct `EmbeddedViewport` rendering).
  - *Lazy PostFX & `R8Unorm` Outline Mask (`EffectComposer`):* switched `OUTLINE_MASK_FORMAT` from
    `Rgba8Unorm` to `R8Unorm` (`4×` smaller), made SSAO, Bloom, FXAA, and Outline attachments +
    SSAO/Outline pipelines strictly lazy (freed immediately when disabled or un-stamped).
  - *Lazy/Evictable GPU Targets & Pipelines (`ShadowAtlas`, `TransmissionGrabChain`, `SkinnedMeshPass`,
    `VatMeshPass`, `IblCache`, `ShaderPass`, `EmbeddedViewport`):* deferred `64 MiB` `ShadowAtlas`
    and `TransmissionGrabChain` allocation until first shadow/transmissive draw with LRU eviction
    and `Renderer::release_transient_targets()`, initialized PostFX-enabled `EmbeddedViewport`
    directly in HDR `Rgba16Float` format (zero Frame-1 pipeline discard/recompile), made
    `SkinnedMeshPass` and `VatMeshPass` shader/pipeline permutations lazy via `OnceLock`, cached
    bind groups in `SkyboxPass`, `TransmissionGrabChain`, and `ShaderPass` (zero `String` lookups),
    and hooked LRU frame-stamp eviction across `IblCache`, `ShaderPass`, and `VatMeshPass`.
  - *Zero-Alloc CPU Hot Paths & Generational `NodeId` (`relic-core`, `relic-render`):* added
    generational `u32` counters on `NodeId` (preventing ABA aliasing on slot reuse/`clear`),
    dirty-tracked cached `SceneGraph::world_matrices_slice()`, `O(bones)` precomputed joint-local
    AABBs + morph padding for `SkinnedMeshEntry::world_aabb` & AABB-gated positions-only skinned
    and morphed raycasts, reusable `GeometryVideoDecodeScratch` (`decode_vat_rgba8_into`) inside
    `Renderer`, reusable blend/morph scratch in `AnimationMixer`, and visual-state dirty gating in
    `TransformControls::sync_to_scene`.
- **Zero-Allocation Retained Keyed `Scene` Architecture (`relic-core`, `relic`, `relic-rune`):**
  replaced the virtual-DOM `SceneView` / `Node3d` / `El3d` / `SceneReconciler` tree builders with
  native bidirectional `Key3d ↔ NodeId` indexing and `O(1)` dense attachment lookups directly on
  `Scene`, a zero-allocation stack cursor `NodeMut<'a>`, keyed `upsert_*` / `upsert_*_in` mutators,
  epoch-based `Cx3d::prune_scope` dynamic lists, and the retained `SceneHost<S>` controller.
  In `relic-rune`, `.with_scene3d("main", |v: Scene3d<S>| ...)` and `canvas3d::<S>("main")`
  separate one-time `.init(|cx| ...)` setup from `O(k)` `.sync(|s, cx| ...)` delta updates and
  slot-level key-delegated `.on_click` / `.on_background_click` / `.on_hover` / `.on_hover_change`
  handlers — skipping `.sync` on pure `.orbit(...)` camera drag/inertia frames, skipping
  `PointerMove` raycasts when no hover observer is active, gating `needs_ui_sync` strictly on
  actual hover/callback changes, and lending `Scene` (including its native `Key3d` table) to
  `scene_anchor` with zero `HashMap` cloning.
- **`relic-render` (`EmbeddedViewport` & `OffscreenTarget` `~118 MB` VRAM Reduction):** added
  lightweight `1×` color-only `OffscreenTarget::new_color_only` / `ensure_color_only` /
  `ensure_full` modes (optional depth attachment, `has_msaa`, `has_depth`, `estimated_gpu_bytes`)
  so `EmbeddedViewport` no longer allocates unused outer `4×` MSAA color + `4×` MSAA depth buffers
  when HDR `EffectComposer` post-processing is active (saving `8/9` = `~118 MB` per `2560×1440`
  Retina viewport, lazily upgrading when PostFX is disabled and dropping unused HDR `EffectComposer`
  targets immediately).
- Upgraded workspace `glam` dependency (and re-exported `relic::glam`) from `0.29` to `0.34` (`0.34.3`), migrating right-handed `[0, 1]` WebGPU/DirectX view and projection constructors to `glam::camera::rh::{view::look_at_mat4, proj::directx::{perspective, orthographic}}`.

### Added — Declarative `SceneView`, `relic-rune` Crate, Engine Perf Hill-Climb & Repo Guardrails

- `relic-render` (opt-in `compute`, Geometry-Image Bicubic `GpuSpringCloth` & Anti-Kink Bending):
  compact `32 B` hot PBD ping-pong storage state (`50%` compute memory bandwidth reduction, `O(1)`
  adjacent-position aerodynamic wind normals, and `GpuSpringCloth::read_control_positions` for
  `GeometryVideo` baking), zero-storage-buffer `Rgba32Float` Geometry-Image Catmull-Rom bicubic
  vertex-shader upsampling (`ClothParams::render_subdivision` `1..=4`, default `2`, with analytical
  `∂P/∂v × ∂P/∂u` tangent normals and active-contact bilinear anti-dip clamping on
  `wgpu::Features::empty()`), and 2D Laplacian out-of-plane anti-kink bending
  (`ClothParams::bend_smoothing`) suppressing 1-vertex Nyquist sawtooth kinks without free-boundary
  shrinkage.
- `relic-core`, `relic-render` & `examples/rune-embed` (2D-DCT Geometry Videos & Zero-Compute
  Bicubic `VatMesh`): GPU-free 2D Type-II Orthonormal DCT + closed-loop temporal DPCM
  `GeometryVideo` codec (`GeometryVideoConfig`, `GeometryVideoError`, zig-zag RLE `.rgv`
  `to_bytes`/`from_bytes`, live `frequency_cutoff` spatial mode scrubbing, dual-tile 16-bit
  `(2 * cols) × rows` `Rgba8Unorm` VAT packing `decode_vat_texture`, plus `decode_rgb_preview_texture`,
  `decode_spectrum_texture`, and `vat_carrier_mesh`), declarative `VatSource` / `VatMesh` /
  `vat_mesh3d` & `Cx3d::dynamic_texture`, zero-compute hardware-instanced Catmull-Rom bicubic
  `VatMeshPass` (`wgpu::Features::empty()`, analytical `∂P/∂v × ∂P/∂u` tangent normals, 128-light
  Cook-Torrance + `PhysicalMaterial` + IBL + CSM shadow casting/receiving + selection outlines +
  in-place `Renderer` video VAT texture caching), and the interactive
  `examples/rune-embed/examples/geometry_video.rs` showcase.

- `relic-core` & `relic-render` (Declarative 3D & Multi-Slot Viewports): Rune-style declarative 3D
  view tree (`SceneView`, `El3d` / `Node3d`, `Cx3d`, `Key3d`, `CameraView`, `OrbitSpec`,
  `EnvPreset`, `HitEvent`, `scene3d`, `group3d`, `mesh3d`, `shader_mesh3d`, `lod3d`, `sprite3d`,
  `lines3d`, `points3d`, `point_light3d`, `spot_light3d`) and stateful `SceneReconciler` (`cx.time()`
  liveness tracking, `cx.mesh_with` / `cx.texture_with` / `cx.environment_with` `O(1)` memoization,
  hover/click bubbling, and `cx.anchor` 3D-to-2D projections), paired with multi-slot HiDPI
  `ViewportPool` in `relic-render`.
- `relic-rune` & `examples/rune-embed`: new modifier-based Rune integration crate
  (`relic_rune::prelude::*`, `RelicAppExt::{with_relic, with_relic_config,
  headless_relic_runtime, headless_relic_runtime_with_config}`, `RelicElExt::{with_scene3d, orbit,
  post_processing}`, `canvas3d`, `viewport_slot` explicit `GestureState` state machine,
  `occlude_orbit`, `scene_anchor` / `scene_window_anchor` + `anchor_pin`, `rune_srgb_color`), plus
  `examples/rune-embed/examples/minimal_view.rs` and native Rune CLI tooling forwarding
  (`--list-scenes`, `--scene`, `--tree`, `--at`, `--frames`, `--fire-cannon`) across `Sculpture`,
  `Materials`, `Raycast`, `PostFX`, `Studio`, and `Physics`.
- Performance hill-climb & `bench_engine`: accelerated `EffectComposer` HDR PostFX, 128-light PBR &
  `SkinnedMeshPass` light culling/uploads, PBD `GpuSpringCloth` & `GpuParticleSystem` compute passes
  with `PhysicsWorld` collider sync, `PhysicsWorld` broadphase/narrowphase/PGS solver, and 12-bin SAH
  `Bvh` traversal, validated by the self-contained `--release` `relic-render` `bench_engine` suite.
- Agent guidance & mechanical repo guardrails: added `crates/relic-rune/README.md`, expanded
  `crates/relic/README.md`, `README.md`, `examples/README.md`, and `AGENTS.md`, and wired
  `scripts/file-size.sh` (+ ratchet-down `scripts/file-size-exceptions.txt`),
  `scripts/check-hygiene.sh`, `scripts/check-rune-pins.sh`, and offline `relic-rune` + `rune-embed`
  `fmt`/`clippy`/`test`/`doc` checks into `scripts/check.sh` (`just check`).

### Added — Tier 4 (Rigid-Body Physics & Opt-In WebGPU Compute)

- `relic-physics`: deterministic fixed-substep (`<= 1/240 s`) `PhysicsWorld` rigid-body and
  collision engine (`BodyType::{Dynamic, Kinematic, Static}`, `RigidBody`, `RigidBodyId`,
  `ColliderMaterial`, `PhysicsShape::{Sphere, Box, Capsule, TriMesh}`) with `+X` sweep-and-prune
  broadphase, exact analytic `Sphere` / 4-point SAT `Box` / `Capsule` / `O(log N)` BVH concave
  `TriMesh` contact manifolds (`ContactManifold`, `ContactPoint`, `collide_shapes`,
  `collide_bodies`), warm-started sequential-impulse (PGS) Coulomb friction & nonlinear Baumgarte
  position projection, `DistanceJoint` (`rod`, `rope`, `spring`) & revolute `HingeJoint` (`limits`,
  `motor`), island sleeping & wake propagation, `raycast`, continuous `sweep_sphere`,
  collide-and-slide `move_character`, raycast `sample_vehicle_wheel` suspension, and
  `PhysicsWorld::sync_to_scene`.
- `relic-render` (opt-in `compute` Cargo feature, still `wgpu::Features::empty()`):
  `GpuContext::headless_compute` & `supports_compute`; zero-copy `GpuParticleSystem`
  (`GpuParticleParams`, `GpuSimParticle`) simulating and hardware-instancing **1,000,000+**
  3D divergence-free curl-noise / attractor / floor- & `1×`/`4×` MSAA depth-colliding particles from
  a single `STORAGE | VERTEX` buffer; zero-copy `GpuSpringCloth` (`ClothParams`, `ClothPins`)
  ping-ponging 12-neighbor Hooke mass-spring cloth integration, sphere-collider repulsion, and smooth
  area-weighted normal reconstruction directly into a double-sided Cook-Torrance GGX draw; plus
  `Renderer::{add_external_stats, encode_into_with_custom_draws,
  encode_with_composer_and_custom_draws}` and `EmbeddedViewport::{active_scene_formats,
  encode_frame_with_custom_draws}`.
- Examples: unified **Scene 6 `[6] Tier 4 Arena`** (`Tier4Arena` in `relic-example-scenes`) across
  `demo` (`6`, `--tier4`, `--features compute`) and `rune-embed` (`[6] Tier 4` tab, **Physics & 1M
  Compute Arena** HUD card with click-to-fire physical cannonballs, concave `TriMesh` basin, 4-point
  SAT masonry towers, `DistanceJoint` wrecking ball, `HingeJoint` gate, and live `1.05M` compute
  particle & wind sliders).

### Added — Tier 3 (IBL, Physical PBR, CSM & Point Shadows, Gizmos, Decals & Outlines)

- `relic-core`: equirectangular linear HDR `EnvironmentMap` (`studio_softbox`, `sunset_sky`,
  `nebula_studio`, `cubemap_face_direction`), Radiance `.hdr` (`32-bit_rle_rgbe`) `parse_hdr` /
  `write_hdr` / `load_hdr_from_path`, and `EnvironmentConfig` (`Scene::with_environment`,
  `set_environment`, `environment`); extended `PhysicalMaterial` / `MeshPhysicalMaterial` lobes on
  `StandardMaterial` (`clearcoat`, `clearcoat_roughness`, `transmission`, `ior`, `thickness`,
  `sheen`, `sheen_roughness`, `sheen_color`, `ao_map`, `ao_intensity`, `alpha_cutoff`, plus
  `clearcoat_paint`, `refractive_glass`, `diamond`, and `velvet` presets); `DirectionalLight::with_csm`
  (`1..=4` cascades) & `PointLight::with_cast_shadow` (6-face omnidirectional shadows); interactive
  3D `TransformControls` gizmo (`GizmoMode::{Translate, Rotate, Scale}`, `GizmoSpace::{World,
  Local}`, `GizmoAxis`, exact raycast handle picking, parent-aware drag math, `build_lines`, and
  `sync_to_scene`); `BoxHelper`, `SkeletonHelper`, `LightHelper`, and `BvhHelper` debug wireframes;
  6-plane Sutherland–Hodgman BVH `DecalGeometry` (`DecalProjector`, `decal_mesh`);
  `Scene::set_outlined_nodes` selection tracking; and 3D-to-2D `AnchorProjection`
  (`Scene::project_anchor`, `Scene::project_node_anchor`) with line-of-sight occlusion detection.
- `relic-render`: GPU `IblCache` & `IblEnvironment` (`128×128` split-sum GGX + Charlie sheen BRDF
  LUT, `128²` 6-mip GGX prefiltered specular cubemap, `32²` cosine irradiance cubemap)
  and fullscreen `SkyboxPass` (`background_blur`, `background_intensity`, `rotation_yaw`); 2-pass
  screen-space refractive transmission (`TransmissionGrabChain` 5-mip `Rgba16Float` grab pyramid +
  `OffscreenTarget::{begin_with_msaa_store, begin_load}` supporting `1×` and `4×` MSAA Snell
  refraction), clearcoat & Charlie velvet sheen lobes, 5-texture `ao_map` material bind groups, and
  `alpha_cutoff` opaque & shadow-map cutout (`ShadowPass::bind_cutout_pipeline`); 16-tile `4096²`
  `ShadowAtlas` supporting 1..=4 cascade practical-split CSM (`csm_directional_matrices`, smooth
  cross-cascade blend) and 6-face omnidirectional `PointLight` cubemap shadows
  (`point_light_shadow_matrices`); and `EffectComposer` `OutlineConfig` (`OutlineConfig::gold`,
  instanced & skinned silhouette mask stamping + occluded halo composite).
- `relic::prelude` re-exports all Tier-3 and Tier-4 types (including `#[cfg(feature = "compute")]`
  compute types when `relic/compute` is enabled).
- Examples: unified **Scene 5 `[5] Tier 3 Studio`** (`Tier3Studio` in `relic-example-scenes`) across
  `demo` (`5`, `--tier3`) and `rune-embed` (`[5] Tier 3` tab, **IBL & Physical PBR Studio** card,
  interactive 3D `TransformControls` gizmo dragging, gold selection outlines, and 3D-projected 2D
  Rune HUD anchor pins with occlusion dimming).

### Added — Tier 2 (Scale, Animation, PostFX & Asset Loaders)

- `relic-core`: 12-bin Surface Area Heuristic `Bvh` (`MeshData::bvh`, `has_cached_bvh`,
  `rebuild_bvh`, O(log n) triangle raycasting); 6-plane Gribb–Hartmann `Frustum` (`from_camera`,
  `from_view_proj`, `intersects_aabb`, `intersects_sphere`), `transform_aabb`, and
  `bounding_sphere_of_aabb`; distance-switched `Lod` / `LodEntry` (`Lod::with_level`,
  `Scene::add_lod`, `add_lod_to`, `lods`, `lod_mut`, `clear_lods`, plus distance-aware `Scene::pick`
  and `Scene::raycaster`) and per-object `frustum_culled` flags; keyframe `AnimationClip` /
  `KeyframeTrack` (`Step`, `Linear`, `CubicSpline` across `Translation`, `Rotation`, `Scale`,
  `MorphWeights`, `MaterialOpacity`, and `MaterialEmissive`) and `AnimationMixer` (`play`,
  `play_once`, `play_ping_pong`, `crossfade`); `MorphTarget` (`evaluate_morph_vertices`,
  `Mesh::with_morph_targets`); 64-joint `Skeleton`, `normalize_skin_weights`, and `SkinnedMesh` /
  `SkinnedMeshEntry` (`deformed_world_mesh`, exact deformed picking); zero-dependency Wavefront
  `.obj` + `.mtl` (`parse_obj`, `parse_mtl`, `parse_obj_with_mtl`, `load_obj_from_path`,
  `ObjAsset::instantiate_into`) and glTF 2.0 / `.glb` (`parse_glb`, `parse_gltf`,
  `load_gltf_from_path`, `load_glb_from_path`, `GlbBuilder`, `GltfAsset::instantiate_into`,
  `GltfAsset::instantiate_animated_into`) loaders.
- `relic-render`: 128-light Cook-Torrance PBR (`MAX_LIGHTS = 128`); `SkinnedMeshPass` (4-bone
  linear-blend GPU vertex skinning, dynamic morph vertex updates, skeletal `ShadowAtlas` casting,
  and opaque + back-to-front transparent draws); `EffectComposer` + `PostProcessConfig` HDR
  post-processing pipeline (`Rgba16Float` 1×/4× MSAA HDR target, depth-reconstructed hemisphere
  `SsaoConfig` + depth-aware bilateral blur, 5-mip Jimenez dual-filter `BloomConfig`,
  `exposure` + `ToneMapping::{None, Reinhard, Aces, AgX}` + sRGB OETF, and quality
  `FXAA 3.11`); `Renderer` camera frustum culling & per-slot shadow frustum culling (keeping
  off-camera shadow casters active), `LodEntry` hardware-instanced batching, cached morphed mesh
  uploads, `RenderStats` frame counters (`Renderer::stats()`, `EmbeddedViewport::stats()`),
  `Renderer::{set_hdr_output, encode_with_composer, render_with_composer}`, and zero-copy
  `EmbeddedViewport::set_post_processing`.
- `relic::prelude` re-exports all Tier-2 `relic-core` and `relic-render` types.
- Examples: shared GPU/UI-free `relic-example-scenes` crate (`RelicSculpture`, `MaterialsStudio`,
  `Tier1Lab`, `Tier2Lab`, `0..=128` dynamic lights & `0..=250_000` GPU particle stress controls,
  60-frame rolling `FrameStats` & 1:1 `RenderStatsSnapshot`); new **Scene 4 `[4] Tier 2 Lab`** in
  `demo` (`4`, `--tier2`, `--scene 4`, `B` Bloom, `O` SSAO, `T` ToneMapping cycle, `F` FXAA, `C`
  animation clip crossfade, `[`/`]` exposure) and `rune-embed` (`[4] Tier 2 Lab` tab, **PostFX &
  Animation Studio** HUD card, `Lights` / `Particles` stress sliders, and `F3` 60-frame sparkline +
  live `RenderStats` overlay).

### Added — Tier 1 (Three.js parity)

- `relic-core`: `Texture2D` (procedural `checkerboard`, `uv_grid`, `radial_glow`, `normal_wave`,
  `roughness_checker`; `TextureWrap`, `TextureFilter`, O(1) `content_id`) registered via
  `Scene::add_texture`; `StandardMaterial` albedo / normal / roughness / emissive maps, UV
  transform, `opacity`, `BlendMode` (`glass`, `transparent`, `additive`), `double_sided`, and
  `wireframe`; custom WGSL `ShaderMaterial` (`from_fragment`, 16 `vec4` uniforms, 4 textures) via
  `Mesh::from_shader`; `PointLight`, `SpotLight`, `HemisphereLight`, and shadow-casting
  `DirectionalLight`; `CylinderGeometry`, `ConeGeometry`, `TorusGeometry`, `CapsuleGeometry`;
  `Sprite`, `LineSegments` (`grid`, `axes`, `wireframe`), and `Points` scene objects; exact
  Möller–Trumbore triangle picking (`TriangleHit`, `raycast_triangle`, `RayHit::{uv, normal,
  face_index}`).
- `relic-render`: multi-light (up to 16) Cook-Torrance PBR with a 2048² 2D PCF `ShadowAtlas` +
  `ShadowPass` (up to 4 shadow-casting directional/spot lights, 9-tap filtering), `GpuTexture2D` /
  `DefaultTextures` material bindings, 12 blend/depth/cull `MeshPipelineKey` permutations, custom
  WGSL `ShaderPass`, `SpritePass`, `LinePass`, and `PointsPass`.
- `Renderer` now renders the whole Tier-1 `Scene`: cached GPU textures and material bind groups,
  every geometry hardware-instanced (parametric shapes share batches per exact parameters),
  automatic shadow slot assignment with caster-fitted directional frusta, an opaque phase followed
  by a **back-to-front sorted** transparent phase (PBR, custom-shader meshes, and sprites, with
  adjacent draw coalescing), wireframes and line segments, point clouds, and ribbons. New
  `Renderer::encode_shadows` (for `prepare` + `draw` callers), `set_viewport_size`,
  `shadow_count`, `cached_batch_count`, and `cached_texture_count`.
- `relic::prelude` re-exports every Tier-1 type and pass.
- Examples: `hello` key light casts soft PCF shadows; new **Scene 3 `[3] Tier 1 Lab`** in `demo`
  (`3`, `--tier1`, `--scene 3`) and `rune-embed` (`[3] Tier 1 Lab` tab, live raycast inspector
  with face / UV / normal readout, Shadows / Wireframe / Glass & Shader / Particles toggles,
  `--snap PATH`).

### Added

- `relic-core`: Three.js-style `Scene` (`add`, `pick_screen`, `world_position`, `set_visible`,
  `with_environment_intensity`), `Group`, `Mesh` (`with_uniform_scale`), `RibbonCurve`
  (`bezier_hex`, `polyline_hex`), hierarchical `SceneGraph`, `PerspectiveCamera` /
  `OrthographicCamera`, zero-clone `Raycaster` (`Aabb` and `Sphere` colliders +
  `MeshData::local_aabb`), procedural `Geometry` builders (`BoxGeometry`, `SphereGeometry`,
  `PlaneGeometry`, `Geometry::custom`, `MeshData`), and PBR-style `StandardMaterial` presets
  (`gold`, `chrome`, `copper`, `obsidian`, `ceramic`, `amber_core`, `metal_hex`, `dielectric_hex`,
  `emissive_hex`) with tinted `AmbientLight`, `DirectionalLight`, and `Fog`.
- `relic-render`: high-level auto-growing hardware-instanced `Renderer` (`SceneRenderer`,
  `encode_into`), zero-copy `EmbeddedViewport` (`encode_frame` + `blit`) for UI compositors and
  window swapchains, Cook-Torrance GGX `InstancedMeshPass` (`ensure_capacity`, analytic studio
  reflection, directional + ambient RGB light tinting), `RibbonPass` (`ensure_capacity`, Bézier &
  polyline 3D curves), 4× MSAA `OffscreenTarget` (`ensure_size`, RGBA8 readback), `BlitPass`, and
  headless `GpuContext`.
- `relic-physics`: deterministic 1D/3D damped springs (`SpringValue`, `SpringVec3`) and
  spring-eased orbit/pan/zoom `SpringCamera` (`orbit_by`, `pan_pixels`, `zoom_by`, `fly_to`,
  `snap_to`, `with_distance_limits`, `with_fov_y`).
- `relic`: facade crate re-exporting `core`, `render`, `physics`, `glam`, `wgpu`, and `prelude`.
- Examples: `demo` (interactive 60–120fps `winit` + `wgpu` 492-ingot 3D liquid-gold `RELIC`
  sculpture with click-to-shatter / `[X]` shatter all / `[R]` spiral rebuild, 6-material PBR
  showcase, and `--snap`), `hello` (6-material studio showcase), `hero` (492-ingot 3D beveled
  liquid-gold `RELIC` poster sculpture), and `rune-embed` (standalone zero-copy Rune UI integration
  with floating obsidian-glass HUD and live PBR Material Studio sliders).

[Unreleased]: https://github.com/protocol-works/relic/commits/main
