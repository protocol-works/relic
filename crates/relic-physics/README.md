# relic-physics

Deterministic, GPU-free simulation and motion for
[Relic](https://github.com/protocol-works/relic). No clocks and no global RNG: `dt` is always an
argument. Depends on `glam` and `relic-core`, with `#![forbid(unsafe_code)]`.

- **`PhysicsWorld`:** fixed-substep rigid bodies with sphere, box, capsule and concave triangle-mesh
  shapes, a dynamic fattened-AABB BVH (`DynamicBvh` / `DynamicAabbTree`) + SAH static BVH broadphase,
  cohesive sleeping islands (`sleeping_island_count`, `wake_island`), opt-in per-body continuous
  collision detection (`RigidBody::with_ccd(true)`), a friction solver, `DistanceJoint` and
  `HingeJoint`, and queries (`raycast`, `sweep_sphere`, `sweep_capsule`, `move_character`,
  `sample_vehicle_wheel`). `ContactRefresh` sets how often contacts are re-detected within a step,
  and `sync_to_scene` writes poses to a `Scene`.
- **Character controllers:** `KinematicCharacterController` (`move_and_slide`) and
  `CharacterController` for deterministic capsule sweep-and-slide locomotion with walkable slope
  limits (`max_slope_rad`), auto stair step-up & step-down grounding, seam-free wall sliding,
  moving-platform velocity inheritance, and safe depenetration.
- **Springs:** `SpringValue` and `SpringVec3` damped springs, and `SpringCamera`, a spring-eased
  orbit, pan and zoom controller.
- **Camera rigs:** `MapControls` (ground-plane pan and cursor-anchored zoom), `ArcballControls`
  (free rotation with no pole), and `FlyControls`, all driven by plain pointer and axis input.
- **Navigation and crowd AI (`nav`):** `NavMeshBuilder` / `NavMesh` walkable slope extraction with
  BVH `nearest_point` and `raycast_navmesh`, A* + funnel string-pulling (`NavPath`) with
  `OffMeshLink` hops, and `CrowdSimulator` RVO2 / ORCA multi-agent local avoidance.
- **Structural destruction (`destructible`):** `DestructibleBody` (`Intact`, `PartiallyFractured`,
  `Shattered`) with anchored bottom-face support shards, `FractureBond` stress thresholds, and BFS
  connectivity checks that detach unsupported islands into dynamic `RigidBody` shards.

See [ARCHITECTURE.md](../../ARCHITECTURE.md#physics-and-compute). Licensed under MIT OR Apache-2.0.
