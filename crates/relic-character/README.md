# `relic-character`

Deterministic, GPU- and UI-free procedural character & creature synthesis, Dual Surface Nets
iso-surface extraction, Geodesic Voxel Binding skinning weights, and morphology-agnostic IK
locomotion for [Relic](../../README.md).

`relic-character` depends only on `glam`, `relic-core`, and `relic-anim` (`#![forbid(unsafe_code)]`,
`wasm32-unknown-unknown`-compatible, opt-in via `relic`'s default-off `character` Cargo feature so
applications that do not use procedural characters pay `0 KB` in default builds).

## Pipeline & Foundations

1. **Skeleton-Driven Implicit SDF + Gradient-Controlled Smooth-Min (`sdf`)**
   - Analytical skeletal sculpting primitives (`SdfPrimitive`: capsules, ellipsoids, horns, and `Loft`s
     through superelliptic sections for torsos, limbs and heads)
     combined via polynomial `C^1` smooth-minimum blending (*Bloomenthal & Shoemake, SIGGRAPH 1991*)
     and angle-modulated gradient opposition attenuation (*Gourmel et al., SIGGRAPH 2013,
     "A Gradient-Based Implicit Blend"*), preventing metaball webbing across narrow inner-thigh,
     armpit, or multi-leg gaps while preserving smooth organic joint fillets.
   - `SdfField::evaluate_graded_grid` samples `DetailRegion`s such as the face and hands more finely
     than the rest, in one grid and one closed mesh. Blocks of nodes far from the surface are skipped,
     and the work is spread over threads where the target has them, with the same result.
2. **Dual Surface Nets + Volume-Preserving Taubin Smoothing (`surface_nets`)**
   - Extracts closed, watertight, outward-CCW triangle manifolds (`<= 65,535` vertices, with
     automatic voxel coarsening and asymptotic saddle cleanup), regularized with volume-preserving
     Taubin `(λ, μ)` smoothing, damped iso-surface projection, analytical SDF gradient normals
     (`∇f / |∇f|`), and Forsyth vertex-cache optimization.
3. **Automatic Geodesic Voxel Binding (`skin_weights`)**
   - Inspired by *Baran & Popović (SIGGRAPH 2007, "Pinocchio")* and *Dionne & de Lasa (SCA 2013,
     "Geodesic Voxel Binding for Production Character Meshes")*: reuses the interior (`sdf <= 0`)
     voxel lattice to propagate exact **Top-4 Distinct-Source Geodesic Dijkstra** distances from
     bone segments strictly through the body interior, producing `C^∞` logistic-softmax normalized
     4-bone weights ready for `SkinningMode::DualQuaternion` with zero cross-gap weight bleed.
4. **Parametric Realistic Humanoid (`humanoid`) & Non-Human Creatures (`creature`)**
   - `HumanoidBodyParams` + `build_humanoid`: an adult with a sculpted face, hands and feet, and eyes
     that turn. The rig has clavicles, eyes, toes and every finger joint, mapped as a `HumanoidRig`.
   - The face is a lofted skull worked over with `Stroke`s (`Relief`). The head is sampled on its own
     and joined to the body at the neck. Its `SurfaceMaps` are painted on the sculpted surface.
   - Hair, brows and lashes are cards of strands that are grown from the scalp and combed.
   - Clothes are cut from the body with some excess and settle on it once as cloth (position-based
     dynamics, *Müller et al. 2007*), which gives them folds; after that they bend with the body.
   - Height, femininity, age, musculature, weight and the facial features shape the body together:
     age rounds the back and thins the muscles, for example. `HumanoidBodyParams::random(seed)`
     picks a plausible person.
   - `Outfit` and `HairStyle` choose clothes, shoes and hair. The body is always dressed.
   - `CreatureBlueprint` + `build_creature`: supports `1..=4` bilateral leg pairs (biped,
     quadruped, hexapod, arachnid), configurable spine pitch/arch, limb lengths & knee/hock bend
     polarity, tails, snouts, curved `HornArc` horns/mandibles/ears, dorsal ridges, and PBR surface
     presets (`quadruped_hound()`, `hexapod_stalker()`, `horned_biped()`).
5. **Morphology-Agnostic Procedural Locomotion (`locomotion`)**
   - `CreatureAnimator` drives any `GeneratedCharacter` over uneven `ground_height(x, z)` terrain:
     delegating humanoids to `relic_anim::HumanoidAnimator` + `GaitGenerator`, and driving
     multi-legged creatures via Froude-scaled phase oscillators (alternating biped, diagonal trot,
     alternating tripod, metachronal wave), predictive parabolic footsteps, Center-of-Mass (CoM)
     support-polygon body leveling (height, pitch, roll), Two-Bone leg IK, Look-At head tracking,
     and `SpringBoneChain` tail physics.

## Quick Start

```rust
use glam::Vec3;
use relic_character::{
    CreatureAnimator, CreatureBlueprint, HairStyle, HumanoidBodyParams, Outfit, build_creature,
    build_humanoid,
};
use relic_core::Scene;

let mut scene = Scene::new();

// 1. A person, by hand or `HumanoidBodyParams::random(seed)`:
let human = build_humanoid(
    &HumanoidBodyParams::new()
        .with_height(1.72)
        .with_femininity(0.9)
        .with_age(34.0)
        .with_hair(HairStyle::Bob, 0x3a2418)
        .with_outfit(Outfit::casual()),
);
let human_inst = human.instantiate_into(&mut scene);
let mut human_anim = CreatureAnimator::new(&human);
human_anim.step(1.0 / 60.0, 1.5, |_x, _z| 0.0);
human_anim.apply_to_scene(&human_inst.skeleton, &mut scene);

// 2. 6-legged iridescent hexapod stalker over uneven terrain:
let stalker = build_creature(&CreatureBlueprint::hexapod_stalker());
let stalker_inst = stalker.instantiate_into(&mut scene);
let mut stalker_anim = CreatureAnimator::new(&stalker);
stalker_anim.set_look_at(Some(Vec3::new(0.5, 1.1, 2.5)));
stalker_anim.step(1.0 / 60.0, 1.9, |x, z| 0.12 * (x * 0.8).sin() * (z * 0.8).cos());
stalker_anim.apply_to_scene(&stalker_inst.skeleton, &mut scene);
```

`GeneratedCharacter::replace_in` swaps a character in a scene for a rebuilt one and reuses its
textures, for example while a slider moves.

## Build time

A humanoid takes a noticeable fraction of a second, most of it for the head, its maps and the clothes,
so build it once and keep it. `with_voxel_size` trades detail for time and vertices, for people in the distance.

```bash
cargo run -p relic-character --example bench_character --release
```

`character_sheet` in the [examples](../../examples/README.md#examples) renders people, faces,
poses and gaits headlessly.
