### Fixed: light flat hulls no longer bob for ever on calm water (`relic-physics`)

- `apply_buoyancy_step` finds the buoyant force where the hull will be halfway through the step, and
  not where the step begins. The force is held for the whole step, so the old one lagged the motion
  and fed energy into it: a 190 kg raft of 1.0 x 0.4 x 2.7 m went on bobbing at 0.38 m/s on calm
  water, and neither it nor the water ever slept. It now settles and sleeps within 11 s, and a hull
  at rest floats exactly as deep as before.
