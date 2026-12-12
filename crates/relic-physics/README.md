# relic-physics

Deterministic, GPU-free simulation and motion for
[Relic](https://github.com/protocol-works/relic). No clocks and no global RNG: `dt` is always an
argument. Depends on `glam` and `relic-core`, with `#![forbid(unsafe_code)]`.

- **`PhysicsWorld`:** fixed-substep rigid bodies with sphere, box, capsule and concave triangle-mesh
  shapes, a friction solver, `DistanceJoint` and `HingeJoint`, `ContactRefresh` to trade collision
  detection cost against detecting every substep, and queries (`raycast`,
  `sweep_sphere`, `move_character`, `sample_vehicle_wheel`). `sync_to_scene` writes poses to a
  `Scene`.
- **Springs:** `SpringValue` and `SpringVec3` damped springs, and `SpringCamera`, a spring-eased
  orbit, pan and zoom controller.
- **Camera rigs:** `MapControls` (ground-plane pan and cursor-anchored zoom), `ArcballControls`
  (free rotation with no pole), and `FlyControls`, all driven by plain pointer and axis input.

See [ARCHITECTURE.md](../../ARCHITECTURE.md#physics-and-compute). Licensed under MIT OR Apache-2.0.
