## Wave 35A — Ragdoll, Active Physical Animation & Foot-IK Grounding (`relic-physics`, `relic`, `relic-example-scenes`, `rune-embed`)

- **Articulated Ragdolls & Anatomical Swing-Twist / Hinge Limits (`relic-physics`, `relic`):**
  - Added `ConeTwistJoint` (`PhysicsWorld::add_cone_twist_joint`) providing 3-DOF ball-and-socket pivot constraints with NaN-free quaternion swing-twist decomposition, elliptical swing-cone stops, and axial twist limits solved in both the PGS velocity and nonlinear position solvers.
  - Added `Ragdoll`, `RagdollBuilder`, `RagdollBone`, `RagdollJointLimit` (`BallSocket`, `Hinge`, `ConeTwist`), `RagdollMode` (`Kinematic`, `ActivePd { stiffness, damping, max_torque }`, `FullRagdoll`, `Blending { alpha }`), `HumanoidRagdollBone`, and `HUMANOID_STANDING_PELVIS_HEIGHT`.
  - Added `Ragdoll::humanoid_preset(root_pos)` (and `Ragdoll::spawn_humanoid`) constructing a 14-segment articulated humanoid (`pelvis`, `torso`, `chest`, `head`, left/right `upper_arm` & `lower_arm`, left/right `upper_leg`, `lower_leg` & `foot`) from `PhysicsWorld` capsule rigid bodies connected by anatomical joints with adjacent-bone self-collision filtering.
- **Active PD Physical Animation & Hit-Reaction Impulses (`relic-physics`):**
  - Added `Ragdoll::step_active_motors(world, target_transforms, dt)` computing shortest-arc angular error quaternions and applying unconditionally stable inertia-clamped proportional-derivative world torques bounded by `max_torque`.
  - Added `Ragdoll::apply_hit_impulse(world, bone_index, impulse, world_point)` waking the connected ragdoll island and applying localized physical stagger / knockback impulses with extremity angular-speed clamping.
- **Deterministic Foot-IK Grounding (`FootGroundSolver`, `PhysicsWorld::raycast_filter`, `PhysicsWorld::sweep_sphere_filter`):**
  - Added `FootGroundSolver` (`FootGroundSample`, `FootGroundOutput`) combining filtered vertical raycasts and sole sphere-casts against `PhysicsWorld` colliders to return exponentially `dt`-smoothed foot target positions, sloped surface normals, foot-tilt rotations, and pelvis drop offsets.
  - Re-exported all Wave 35A ragdoll, joint, and Foot-IK types from `relic-physics` and `relic::prelude`.
- **Interactive Showcase Scene (`ragdoll-physics`):**
  - Added `RagdollPhysics` (`examples/scenes/src/feature/ragdoll_physics.rs`) and registered it in the feature catalog and `rune-embed` Systems scene picker, featuring an articulated ceramic-and-gold mannequin in a sunlit stepped travertine arena with live `Mode` (`Active PD`, `Full Ragdoll`, `Kinematic`), `PD Stiffness`, `Auto Spheres`, `Fire Impulse`, and `Reset` controls plus click-to-impulse raycasting.
