# relic-physics

Deterministic, GPU-free simulation and motion for
[Relic](https://github.com/protocol-works/relic). No clocks and no global RNG: `dt` is always an
argument. Depends on `glam` and `relic-core`, with `#![forbid(unsafe_code)]`.

- **`PhysicsWorld`:** fixed-substep rigid bodies with sphere, box, capsule and concave triangle-mesh
  shapes, a friction solver, `DistanceJoint` and `HingeJoint`, and queries (`raycast`,
  `sweep_sphere`, `move_character`, `sample_vehicle_wheel`). `ContactRefresh` sets how often
  contacts are re-detected within a step, and `sync_to_scene` writes poses to a `Scene`.
- **Springs:** `SpringValue` and `SpringVec3` damped springs, and `SpringCamera`, a spring-eased
  orbit, pan and zoom controller.
- **Camera rigs:** `MapControls` (ground-plane pan and cursor-anchored zoom), `ArcballControls`
  (free rotation with no pole), and `FlyControls`, all driven by plain pointer and axis input.
- **Navigation and crowd AI (`nav`):** `NavMeshBuilder` / `NavMesh` walkable slope extraction with
  BVH `nearest_point` and `raycast_navmesh`, A* + funnel string-pulling (`NavPath`) with
  `OffMeshLink` hops, and `CrowdSimulator` RVO2 / ORCA multi-agent local avoidance.

See [ARCHITECTURE.md](../../ARCHITECTURE.md#physics-and-compute). Licensed under MIT OR Apache-2.0.
