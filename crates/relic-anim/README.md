# relic-anim

GPU- and UI-free character animation for [Relic](../../README.md), built purely on `glam` and
`relic-core`. Everything in `relic-anim` is a deterministic function of explicit `dt` inputs with
zero steady-state heap allocations in the frame loop.

## Agent Quick-Start: Lifelike Character in 20 Lines

Drive an entire humanoid character — biomechanical gait clips, inertialized state transitions,
terrain Two-Bone Foot IK, damped pelvis height tracking, Look-At IK, forearm twist bones, and
self-verifying biomechanical auditing — with zero raw quaternion math:

```rust
use relic_anim::{
    AnimStateSource, GaitGenerator, GaitParams, HumanoidAnimator, HumanoidRig, IdleParams,
    audit_clip, glam::Vec3,
};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Loco { Idle, Walk, Run }

let humanoid = HumanoidRig::from_rig_by_name(&rig); // Relic, Mixamo, glTF/VRM, Blender, or UE names
let idle = GaitGenerator::idle(&humanoid, &IdleParams::default());
let walk = GaitGenerator::walk(&humanoid, &GaitParams::default());
let run  = GaitGenerator::run(&humanoid, &GaitParams::default());
assert!(audit_clip(&humanoid, &walk, 1.2).is_clean()); // self-verify seam, velocity, anatomy & stance

let mut animator = HumanoidAnimator::new(
    humanoid,
    vec![idle, walk, run],
    Loco::Idle,
    AnimStateSource::looping_clip(0),
)
.with_state(Loco::Walk, AnimStateSource::looping_clip(1))
.with_state(Loco::Run, AnimStateSource::looping_clip(2));

animator.set_state(Loco::Walk); // blends from whatever is on screen
animator.set_transform(Vec3::new(0.0, 0.0, 1.5), 0.0);
animator.set_look_at(Some(Vec3::new(0.6, 1.5, 3.0)));
animator.step(1.0 / 60.0, 1.2, |x, z| terrain_height(x, z)); // 0 steady-state heap allocations
// Apply directly: animator.apply_to_scene(&skeleton, &mut scene);
```

## Anatomical Axis & Degree Table (`PoseBuilder` / `ClipBuilder`)

`HumanoidRig` automatically calibrates bind-pose lateral sign (`Left` vs `Right` on `±X`), local
bone bind rotations, and T-pose / A-pose arm offsets into Relic's right-handed character space
(`+Y` up, `+Z` forward). All [`PoseBuilder`] verbs take **degrees** with intuitive anatomical signs:

| Verb / Field | Positive (`+ deg`) | Negative (`- deg`) | Mirror (`mirror_left_right`) |
|---|---|---|---|
| `hips_offset(Vec3)` | `+x` toward `Right`, `+y` up, `+z` forward | `-x` toward `Left`, `-y` crouch, `-z` back | `(-x, y, z)` |
| `pelvis_tilt_deg` | Anterior forward pelvic tilt (`+Z`) | Posterior backward pelvic tilt (`-Z`) | preserved |
| `hips_sway_deg` | Pelvis top tilts toward `Right` | Pelvis top tilts toward `Left` | negated |
| `hips_twist_deg` | Pelvis yaws right (left hip advances `+Z`) | Pelvis yaws left (right hip advances `+Z`) | negated |
| `lean_forward_deg` | Spine + chest lean forward (`+Z`) | Spine + chest lean backward (`-Z`) | preserved |
| `lean_side_deg` | Spine + chest lean toward `Right` | Spine + chest lean toward `Left` | negated |
| `chest_twist_deg` | Chest yaws toward `Right` | Chest yaws toward `Left` | negated |
| `head_look_deg(yaw, pitch, tilt)` | `+yaw` right, `+pitch` up, `+tilt` right ear down | `-yaw` left, `-pitch` down, `-tilt` left ear down | `(-yaw, pitch, -tilt)` |
| `LegPose::hip_swing_deg` | Swings thigh forward (`+Z`) | Extends thigh backward (`-Z`) | swaps `Left <-> Right` |
| `LegPose::hip_abduct_deg` | Abducts leg outward from midline | Adducts leg inward across midline | swaps `Left <-> Right` |
| `LegPose::knee_bend_deg` | Bends knee backward (`0°..145°`) | Clamped `>= 0°` (prevents hyper-extension) | swaps `Left <-> Right` |
| `LegPose::ankle_pitch_deg` | Dorsiflexion (lifts toes up) | Plantarflexion (points toes down) | swaps `Left <-> Right` |
| `ArmPose::shoulder_swing_deg` | Swings upper arm forward (`+Z`) | Swings upper arm backward (`-Z`) | swaps `Left <-> Right` |
| `ArmPose::shoulder_raise_deg` | Raises arm outward (`0°` down, `90°` T-pose) | Crosses arm inward across chest | swaps `Left <-> Right` |
| `ArmPose::elbow_bend_deg` | Flexes forearm forward (`0°..145°`) | Clamped `>= 0°` (prevents backward elbow) | swaps `Left <-> Right` |
| `ArmPose::forearm_twist_deg` | Supination (external palm-up roll) | Pronation (internal palm-down roll) | swaps `Left <-> Right` |
| `ArmPose::wrist_pitch_deg` | Dorsal wrist extension | Palmar wrist flexion | swaps `Left <-> Right` |

Hands take a [`HandPose`] (`relaxed()`, `open()`, `fist()`, `grip()`, `point()`, or a curl per
[`Finger`]) through `PoseBuilder::hand` and `hands`. `shoulder_lift_deg`, `toe_bend_deg`,
`hip_twist_deg`, `shoulder_twist_deg` and `wrist_roll_deg` cover the remaining joints.

Author custom cyclic clips in half the keyframes with [`ClipBuilder::mirror_second_half`], Disney
follow-through via [`.with_overlap(HumanoidBone, phase_lag)`], and subtle respiration via
[`.with_breathing(...)`], then run [`audit_clip`] to verify loop-seam continuity, angular-velocity
smoothness, anatomical [`JointLimits`], and stance-foot stability.

Feet stay where they belong without keying every knee: `with_foot_plant(side, from, to)` holds a foot
where it stands at the start of the range, `with_planted_feet()` holds both throughout,
`with_foot_stance(pose, from, to)` holds both as they stand in another pose, and
`with_flight(from, to)` lets the hips follow a ballistic arc in between.

## Gaits by speed

`GaitParams::with_speed(m/s)` derives step length, cadence, stance share, bounce and lean from the
speed and the leg length of the rig, by dynamic similarity. The feet follow contact paths that roll
from heel to toe and the legs are solved to reach them, so a clip does not slide when it plays at its
speed. `GaitCycle::plan` returns these numbers without a clip. [`LocomotionSet`] makes the idle, walks
and runs up to a top speed and a `BlendSpace1D` over them:

```rust
let set = LocomotionSet::new(&humanoid, 6.0, &IdleParams::default(), &GaitParams::default());
let source = AnimStateSource::Blend1D(set.blend_space(0));
let mut animator = HumanoidAnimator::new(humanoid, set.clips, Loco::Move, source);
```

## What is inside

- **Ergonomic humanoid DSL & auditing (`humanoid`, `pose_builder`, `clip_builder`, `gait`, `audit`):**
  [`HumanoidRig`] auto-mapper & [`JointLimits`] safety clamping, degree-based [`PoseBuilder`],
  pose-to-pose [`ClipBuilder`] with [`Ease`] curves + `.mirror_second_half()` + `.with_overlap()` +
  `.with_breathing()`, biomechanical [`GaitGenerator`] (`idle`, `walk`, `run`, `climb_stairs`,
  `jump`, `sit_down`, `stand_up`, `wave`), one-call [`HumanoidAnimator`], and self-verifying [`audit_clip`] -> [`ClipAuditReport`].
- **Topological rigs & flat poses (`rig`, `pose`, `clip`):** `Rig` guarantees `parent < child` for
  single-sweep forward kinematics into `ModelPose`, masked and additive `LocalPose` blending via
  `BoneMask`, wrap-safe `RootMotionDelta` extraction, deterministic `[prev_t, cur_t)` `AnimEvent`
  timelines on `PoseClip`, and direct bridges from `relic_core::Skeleton`, `relic_core::Scene`,
  and `relic_core::AnimationClip`.
- **Spring inertialization (`inertialize`):** David Bollo / Daniel Holden critically-damped spring
  `Inertializer` captures `(pos_offset, pos_vel, rot_offset_axis_angle, rot_vel)` on an instant
  clip or state switch, evaluates only one target clip per frame, handles mid-transition
  re-interrupts without popping, and rests at zero work once settled.
- **Contact and gaze (`HumanoidAnimator`):** a planted foot is locked to its spot in the world and
  steps free once it is too far away (`with_foot_lock`). Looking at a target moves the eyes first,
  then the head, then the spine. Overlays fade in and out.
- **Dead blending (`dead_blend`):** Daniel Holden's [dead blending](https://theorangeduck.com/page/dead-blending)
  carries the old motion on with fading velocity while blending into the new one, which suits
  transitions between very different motions (`TransitionKind::DeadBlend`).
- **State machines & blend spaces (`graph`):** `enum`-typed `AnimStateMachine<S>`, whose states play
  clips, `BlendSpace1D`, `BlendSpace2D` or motion matching. See [Animation graphs](#animation-graphs).
- **Inverse kinematics & locomotion warping (`ik`):** closed-form analytic `solve_two_bone_ik`
  (pole target, axial twist, soft hyper-extension cushion, end-effector rotation), multi-bone
  `solve_fabrik` with angular cone limits, distributed spine/neck/head `solve_look_at_chain`, and
  `apply_stride_warp` + `apply_orientation_warp`.
- **Secondary motion (`secondary`):** swing-twist roll distribution (`apply_twist_bone`,
  `apply_twist_chain`) and fixed-substep `SpringBoneChain` with gravity, wind, root-movement
  inertia, cone limits, and `SpringBoneCollider::{Sphere, Capsule}` push-out.
- **Lightweight motion matching (`motion_match`):** z-score normalized 27-float `MotionDatabase`,
  analytical spring-damped `TrajectoryPredictor`, and branch-and-bound `search_best_frame`. As a
  state of a graph it needs no more than the database.

## Animation graphs

`AnimGraph` is a state machine plus rules. The documentation of the `graph` module has a complete
example with a motion matching state and a jump.

- **Rules (`TransitionRules`)** say when to change the state: by a condition on your own input type,
  a trigger, the time or the place in a clip. They have priorities and can be locked against
  interruption. `AnimGraph::new` reports rules that name unknown states or would always fire.
- **Blends (`TransitionKind`)** start from what is on screen, so any transition may interrupt another.
  `ADAPTIVE` is the default of rules: it blends for longer the further apart the poses are, and lets
  the old motion last only where it leads towards the new one. Choose `Inertialized` for the
  quickest response, and `Crossfade` with `Entry::SamePhase` between gaits.
- **Entries (`Entry`)** say where the new clip starts. `BestMatch` finds the frame closest to the
  pose and its velocity in a table that `with_prepared_entries` makes in advance.
- **Layers (`AnimLayer`, `AnimPoseLayer`, `LayeredAnimGraph`, `LayerBlendMode`):** compose a full-body
  base locomotion graph with partial-body `Override` or reference-pose `Additive`
  (`base * (ref⁻¹ * additive)^weight`) layers masked via `BoneMask::from_subtree` and per-joint
  overrides.
- **Data-driven blackboard transitions (`AnimBlackboard`, `AnimParam`, `AnimTransition`,
  `TransitionCondition`):** drive `AnimStateMachine` or `LayeredAnimGraph::step(dt, &mut params) -> AnimStepOutput`
  purely from typed `Float`, `Bool`, and auto-consumed `Trigger` parameters with priority ordering,
  crossfades, spring inertialization handoff, and normalized exit times.
- **Sync markers, `EventTrack` notifies, and `RootMotionDelta`:** clips that share markers, such as
  the foot plants of all gaits, stay in step while they blend. `EventTrack` fires every `AnimEvent`
  crossed in `[prev_time, curr_time)` cleanly across single- and multi-loop wraps, and
  `RootMotionDelta` extracts wrap-safe planar XZ translation & Y-yaw while locking root XZ/yaw in
  the evaluated pose.
- **Motion matching (`AnimStateSource::Motion`)** picks its frames by pose and wanted path, and starts
  where the state before it has left off.
- **Audit (`audit_transitions`)** plays each transition from many moments and reports how far bones
  jump, how much their velocity does, and how far the standing foot slides, beyond what the two
  clips do by themselves. Assert `is_clean()` in a test of your own graph.

## Usage

Enable directly with `relic-anim`, or through the `relic` facade via the opt-in `anim` feature:

```toml
relic = { version = "0.1.0-dev", features = ["anim"] }
```

## Micro-benchmark

```bash
cargo run -p relic-anim --example bench_anim --release   # a whole character
cargo run -p relic-anim --example bench_graph --release  # states, transitions, rules and layers
```
