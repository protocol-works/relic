# relic-anim

GPU- and UI-free character animation for [Relic](../../README.md), built purely on `glam` and
`relic-core`. Everything in `relic-anim` is a deterministic function of explicit `dt` inputs with
zero steady-state heap allocations in the frame loop.

## What is inside

- **Topological rigs & flat poses (`rig`, `pose`, `clip`):** `Rig` guarantees `parent < child` for
  single-sweep forward kinematics into `ModelPose`, masked and additive `LocalPose` blending via
  `BoneMask`, wrap-safe `RootMotionDelta` extraction, deterministic `[prev_t, cur_t)` `AnimEvent`
  timelines on `PoseClip`, and direct bridges from `relic_core::Skeleton`, `relic_core::Scene`,
  and `relic_core::AnimationClip`.
- **Spring inertialization (`inertialize`):** David Bollo / Daniel Holden critically-damped spring
  `Inertializer` captures `(pos_offset, pos_vel, rot_offset_axis_angle, rot_vel)` on an instant
  clip or state switch, evaluates only one target clip per frame, handles mid-transition
  re-interrupts without popping, and rests at zero work once settled.
- **State machines & blend spaces (`graph`):** `enum`-typed `AnimStateMachine<S>` with
  inertialized or crossfaded transitions, phase-synchronized `BlendSpace1D` (`Idle -> Walk -> Run`),
  and `BlendSpace2D` (`PolarGradientBand` directional locomotion and Shepard `InverseDistance`).
- **Inverse kinematics & locomotion warping (`ik`):** closed-form analytic `solve_two_bone_ik`
  (pole target, axial twist, soft hyper-extension cushion, end-effector rotation), multi-bone
  `solve_fabrik` with angular cone limits, distributed spine/neck/head `solve_look_at_chain`, and
  `apply_stride_warp` + `apply_orientation_warp`.
- **Secondary motion (`secondary`):** swing-twist roll distribution (`apply_twist_bone`,
  `apply_twist_chain`) and fixed-substep `SpringBoneChain` with gravity, wind, root-movement
  inertia, cone limits, and `SpringBoneCollider::{Sphere, Capsule}` push-out.
- **Lightweight motion matching (`motion_match`):** z-score normalized 27-float `MotionDatabase`
  (3-horizon future 2D trajectory positions & facings, foot positions/velocities, hip velocity),
  analytical spring-damped `TrajectoryPredictor`, and branch-and-bound `search_best_frame` paired
  directly with `Inertializer`.

## Usage

Enable directly with `relic-anim`, or through the `relic` facade via the opt-in `anim` feature:

```toml
relic = { version = "0.1.0-dev", features = ["anim"] }
```

```rust
use relic::prelude::*;

let mut builder = Rig::builder();
let hip = builder.add_root("hip", Transform::from_xyz(0.0, 0.95, 0.0));
let knee = builder.add_bone("knee", hip, Transform::from_xyz(0.0, -0.45, 0.03));
let ankle = builder.add_bone("ankle", knee, Transform::from_xyz(0.0, -0.45, 0.0));
let rig = builder.build()?;

let mut local = LocalPose::from_rig(&rig);
let mut model = ModelPose::from_rig(&rig);
model.compute_from(&rig, &local);

let ik = TwoBoneIkConfig::new(
    hip,
    knee,
    ankle,
    Vec3::new(0.0, 0.18, 0.20),
    Vec3::new(0.0, 0.55, 1.0),
);
solve_two_bone_ik(&rig, &mut local, &mut model, &ik);
# Ok::<(), RigError>(())
```

## Micro-benchmark

```bash
cargo run -p relic-anim --example bench_anim --release
```
