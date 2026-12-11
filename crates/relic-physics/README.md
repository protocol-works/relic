# relic-physics

Deterministic GPU-free rigid-body simulation and motion helpers for
[Relic](https://github.com/protocol-works/relic):

* `PhysicsWorld` — fixed-substep (`<= 1/240 s`) rigid-body & collision engine (`RigidBody`,
  `PhysicsShape::{Sphere, Box, Capsule, TriMesh}`, `+X` sweep-and-prune, exact 4-point SAT `Box` &
  `O(log N)` BVH concave `TriMesh` manifolds, warm-started PGS friction & Baumgarte position
  solvers, `DistanceJoint`, `HingeJoint`, `raycast`, `sweep_sphere`, `move_character`,
  `sample_vehicle_wheel`, and `sync_to_scene`).
* `SpringValue`, `SpringVec3`, and `SpringCamera` — 1D/3D damped springs and a spring-eased
  orbit/pan/zoom camera controller.
* `MapControls`, `ArcballControls`, and `FlyControls` — a ground-plane map camera with
  cursor-anchored pan and zoom, a free-rotation arcball with no pole to lock at, and a
  free-flight camera, all driven by plain pointer and axis input.

No clocks, no global RNG, no GPU required (`glam` + `relic-core` only, `#![forbid(unsafe_code)]`).

See the [crate docs](https://docs.rs/relic-physics) and [ARCHITECTURE.md](../../ARCHITECTURE.md).
Licensed under MIT OR Apache-2.0.
