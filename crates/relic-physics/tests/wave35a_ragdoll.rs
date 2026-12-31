//! Wave 35A integration tests for [`Ragdoll`], active proportional-derivative (PD) motor tracking,
//! anatomical cone-twist & hinge joint limit stability, hit-reaction impulses, and
//! [`FootGroundSolver`] Foot-IK grounding.

use glam::{Quat, Vec3};
use relic_core::Transform;
use relic_physics::{
    FootGroundSolver, HUMANOID_STANDING_PELVIS_HEIGHT, HumanoidRagdollBone, PhysicsShape,
    PhysicsWorld, Ragdoll, RagdollMode, RigidBody,
};

fn vec3_bits(v: Vec3) -> [u32; 3] {
    [v.x.to_bits(), v.y.to_bits(), v.z.to_bits()]
}

fn quat_bits(q: Quat) -> [u32; 4] {
    [q.x.to_bits(), q.y.to_bits(), q.z.to_bits(), q.w.to_bits()]
}

fn add_flat_floor(world: &mut PhysicsWorld) {
    world.add_body(
        RigidBody::fixed(PhysicsShape::box_shape(Vec3::new(16.0, 0.5, 16.0)))
            .with_xyz(0.0, -0.5, 0.0)
            .with_friction(0.9)
            .with_restitution(0.05),
    );
}

#[test]
fn ragdoll_active_pd_and_hit_impulse_replay_is_bit_exact_over_120_steps() {
    let build_arena = || {
        let mut world = PhysicsWorld::new();
        add_flat_floor(&mut world);
        let root = Vec3::new(0.0, HUMANOID_STANDING_PELVIS_HEIGHT, 0.0);
        let ragdoll = Ragdoll::humanoid_preset(root)
            .with_mode(RagdollMode::default())
            .build(&mut world);
        let striker = world.add_body(
            RigidBody::dynamic(PhysicsShape::sphere(0.18), 3.2)
                .with_xyz(0.05, 1.38, 1.85)
                .with_velocity(Vec3::new(-0.15, 0.35, -7.2))
                .with_ccd(true),
        );
        (world, ragdoll, striker)
    };

    let (mut world_a, ragdoll_a, striker_a) = build_arena();
    let (mut world_b, ragdoll_b, striker_b) = build_arena();
    assert_eq!(ragdoll_a.bone_count(), 14);
    assert_eq!(ragdoll_a.body_ids(), ragdoll_b.body_ids());

    let bind = ragdoll_a.bind_transforms().to_vec();
    let mut targets = bind.clone();
    let mut t = 0.0_f32;

    for step_idx in 0..120_u32 {
        let dt = match step_idx % 4 {
            0 => 1.0 / 60.0,
            1 => 1.0 / 75.0,
            2 => 1.0 / 50.0,
            _ => 1.0 / 120.0,
        };
        t += dt;

        // Deterministic procedural torso/arm breathing & guard pose targets.
        let sway = (t * 2.4).sin() * 0.08;
        for (i, base) in bind.iter().enumerate() {
            let extra_rot = match i {
                1 | 2 => Quat::from_rotation_y(sway),
                4 | 5 => Quat::from_rotation_x(-0.25 + sway * 0.5),
                6 | 7 => Quat::from_rotation_x(-0.25 - sway * 0.5),
                _ => Quat::IDENTITY,
            };
            targets[i] = Transform {
                rotation: base.rotation * extra_rot,
                ..*base
            };
        }

        if step_idx == 45 {
            let chest_idx = HumanoidRagdollBone::Chest.index();
            let hit_pt = Vec3::new(0.08, 1.42, 0.12);
            let imp = Vec3::new(-4.5, 1.2, -11.0);
            assert!(ragdoll_a.apply_hit_impulse(&mut world_a, chest_idx, imp, hit_pt));
            assert!(ragdoll_b.apply_hit_impulse(&mut world_b, chest_idx, imp, hit_pt));
        }

        ragdoll_a.step_active_motors(&mut world_a, &targets, dt);
        ragdoll_b.step_active_motors(&mut world_b, &targets, dt);

        let sub_a = world_a.step(dt);
        let sub_b = world_b.step(dt);
        assert_eq!(sub_a, sub_b);
    }

    for &id in ragdoll_a
        .body_ids()
        .iter()
        .chain(std::iter::once(&striker_a))
    {
        let id_b = if id == striker_a { striker_b } else { id };
        let ba = world_a.body(id).expect("body in world_a");
        let bb = world_b.body(id_b).expect("body in world_b");
        assert_eq!(
            vec3_bits(ba.position),
            vec3_bits(bb.position),
            "position bit mismatch on {id:?}"
        );
        assert_eq!(
            quat_bits(ba.rotation),
            quat_bits(bb.rotation),
            "rotation bit mismatch on {id:?}"
        );
        assert_eq!(
            vec3_bits(ba.linear_velocity),
            vec3_bits(bb.linear_velocity),
            "linear_velocity bit mismatch on {id:?}"
        );
        assert_eq!(
            vec3_bits(ba.angular_velocity),
            vec3_bits(bb.angular_velocity),
            "angular_velocity bit mismatch on {id:?}"
        );
    }
}

#[test]
fn joint_limit_stability_under_strong_impulses_has_no_nan_explosion_or_self_collision() {
    let mut world = PhysicsWorld::new();
    add_flat_floor(&mut world);
    let ragdoll = Ragdoll::humanoid_preset(Vec3::new(0.0, HUMANOID_STANDING_PELVIS_HEIGHT, 0.0))
        .with_mode(RagdollMode::FullRagdoll)
        .with_ccd(true)
        .build(&mut world);

    // Collect connected `(parent_id, child_id)` body pairs to verify self-collision filtering.
    let connected_pairs: Vec<_> = ragdoll
        .bones()
        .iter()
        .filter_map(|bone| {
            let p_idx = bone.parent?;
            let p_id = ragdoll.bones()[p_idx].body_id;
            let c_id = bone.body_id;
            Some(if p_id < c_id {
                (p_id, c_id)
            } else {
                (c_id, p_id)
            })
        })
        .collect();
    assert_eq!(connected_pairs.len(), 13);

    for step in 0..180_u32 {
        match step {
            0 => {
                // Strong chest cannon blast!
                assert!(ragdoll.apply_hit_impulse(
                    &mut world,
                    HumanoidRagdollBone::Chest.index(),
                    Vec3::new(35.0, 12.0, -95.0),
                    Vec3::new(0.08, 1.44, 0.14),
                ));
            }
            20 => {
                // Whipping forearm & head cross-impulses to stress both Hinge and ConeTwist stops.
                assert!(ragdoll.apply_hit_impulse(
                    &mut world,
                    HumanoidRagdollBone::LowerArmL.index(),
                    Vec3::new(-28.0, 18.0, 24.0),
                    Vec3::new(-0.38, 1.10, 0.08),
                ));
                assert!(ragdoll.apply_hit_impulse(
                    &mut world,
                    HumanoidRagdollBone::Head.index(),
                    Vec3::new(16.0, -6.0, -32.0),
                    Vec3::new(0.0, 1.72, 0.04),
                ));
            }
            50 => {
                // Leg sweep impulse testing knee Hinge hyper-extension stop.
                assert!(ragdoll.apply_hit_impulse(
                    &mut world,
                    HumanoidRagdollBone::LowerLegR.index(),
                    Vec3::new(-12.0, 8.0, 42.0),
                    Vec3::new(0.16, 0.30, 0.0),
                ));
            }
            _ => {}
        }

        world.step(1.0 / 60.0);

        // 1. Verify connected parent-child pairs never generate self-collision contact manifolds.
        for m in world.contact_manifolds() {
            let pair = if m.body_a < m.body_b {
                (m.body_a, m.body_b)
            } else {
                (m.body_b, m.body_a)
            };
            assert!(
                !connected_pairs.contains(&pair),
                "adjacent ragdoll bones {pair:?} generated a self-collision manifold at step {step}"
            );
        }

        // 2. Verify all 14 bodies stay finite, bounded in speed, above floor, and tightly jointed.
        for bone in ragdoll.bones() {
            let b = world.body(bone.body_id).expect("ragdoll bone body");
            assert!(
                b.position.is_finite()
                    && b.rotation.is_finite()
                    && b.linear_velocity.is_finite()
                    && b.angular_velocity.is_finite(),
                "non-finite state on bone {} at step {step}: {b:?}",
                bone.name
            );
            assert!(
                b.linear_velocity.length() < 60.0 && b.angular_velocity.length() < 120.0,
                "velocity explosion on bone {} at step {step}: lin={:?}, ang={:?}",
                bone.name,
                b.linear_velocity,
                b.angular_velocity
            );
            assert!(
                b.position.y > -0.15,
                "bone {} tunneled below floor at step {step}: y={}",
                bone.name,
                b.position.y
            );

            if let Some(p_idx) = bone.parent {
                let pb = world
                    .body(ragdoll.bones()[p_idx].body_id)
                    .expect("parent bone");
                let world_anchor_p = pb.position + pb.rotation * bone.parent_anchor;
                let world_anchor_c = b.position + b.rotation * bone.child_anchor;
                let anchor_err = world_anchor_p.distance(world_anchor_c);
                assert!(
                    anchor_err < 0.08,
                    "joint anchor dislocated on {} at step {step}: err={anchor_err}",
                    bone.name
                );
            }
        }
    }

    // By step 180 (2+ seconds after final impulse), joints settle tightly (< 2 cm separation).
    for bone in ragdoll.bones() {
        if let Some(p_idx) = bone.parent {
            let b = world.body(bone.body_id).expect("child");
            let pb = world.body(ragdoll.bones()[p_idx].body_id).expect("parent");
            let sep = (pb.position + pb.rotation * bone.parent_anchor)
                .distance(b.position + b.rotation * bone.child_anchor);
            assert!(
                sep < 0.02,
                "settled joint separation {sep} on {}",
                bone.name
            );
        }
    }
}

#[test]
fn active_pd_holds_upright_posture_significantly_better_than_full_ragdoll_collapse() {
    let run_trial = |mode: RagdollMode| -> (f32, f32, f32) {
        let mut world = PhysicsWorld::new();
        add_flat_floor(&mut world);
        let root = Vec3::new(0.0, HUMANOID_STANDING_PELVIS_HEIGHT, 0.0);
        let ragdoll = Ragdoll::humanoid_preset(root)
            .with_mode(mode)
            .build(&mut world);
        let targets = ragdoll.bind_transforms().to_vec();

        // Give both modes the exact same moderate off-axis chest push at frame 5 so symmetry
        // cannot artificially prop up an unpowered ragdoll, AND so Active PD proves real stagger
        // recovery under gravity!
        for step in 0..150_u32 {
            if step == 5 {
                ragdoll.apply_hit_impulse(
                    &mut world,
                    HumanoidRagdollBone::Chest.index(),
                    Vec3::new(3.5, 0.0, -9.5),
                    Vec3::new(0.04, 1.40, 0.10),
                );
            }
            ragdoll.step_active_motors(&mut world, &targets, 1.0 / 60.0);
            world.step(1.0 / 60.0);
        }

        let pelvis = world
            .body(ragdoll.bones()[HumanoidRagdollBone::Pelvis.index()].body_id)
            .expect("pelvis");
        let chest = world
            .body(ragdoll.bones()[HumanoidRagdollBone::Chest.index()].body_id)
            .expect("chest");
        let head = world
            .body(ragdoll.bones()[HumanoidRagdollBone::Head.index()].body_id)
            .expect("head");
        let chest_up_y = (chest.rotation * Vec3::Y).y;
        (pelvis.position.y, head.position.y, chest_up_y)
    };

    let (pd_pelvis_y, pd_head_y, pd_chest_up) = run_trial(RagdollMode::default());
    let (rag_pelvis_y, rag_head_y, _rag_chest_up) = run_trial(RagdollMode::FullRagdoll);

    assert!(
        pd_pelvis_y > 0.82 && pd_head_y > 1.50 && pd_chest_up > 0.90,
        "ActivePd failed to stay upright and recover balance: pelvis_y={pd_pelvis_y}, head_y={pd_head_y}, chest_up={pd_chest_up}"
    );
    assert!(
        rag_head_y < 0.75 && rag_pelvis_y < 0.50,
        "FullRagdoll should collapse under gravity & nudge: pelvis_y={rag_pelvis_y}, head_y={rag_head_y}"
    );
    assert!(
        pd_head_y - rag_head_y > 0.85,
        "ActivePd head ({pd_head_y}) must stay significantly higher than FullRagdoll ({rag_head_y})"
    );

    // Also verify Kinematic tracking and Blending { alpha: 0.5 } interpolation.
    let mut world = PhysicsWorld::new();
    add_flat_floor(&mut world);
    let mut ragdoll =
        Ragdoll::humanoid_preset(Vec3::new(0.0, HUMANOID_STANDING_PELVIS_HEIGHT, 0.0))
            .with_mode(RagdollMode::Kinematic)
            .build(&mut world);
    let mut targets = ragdoll.bind_transforms().to_vec();
    for tf in &mut targets {
        tf.position += Vec3::new(0.4, 0.15, -0.2);
    }
    ragdoll.step_active_motors(&mut world, &targets, 1.0 / 60.0);
    world.step(1.0 / 60.0);
    let head_kin = world
        .body(ragdoll.bones()[HumanoidRagdollBone::Head.index()].body_id)
        .expect("kinematic head")
        .position;
    assert!(
        head_kin.distance(targets[HumanoidRagdollBone::Head.index()].position) < 1e-3,
        "Kinematic mode should track target pose: {head_kin:?}"
    );

    ragdoll.set_mode(&mut world, RagdollMode::Blending { alpha: 0.5 });
    for _ in 0..30 {
        ragdoll.step_active_motors(&mut world, &targets, 1.0 / 60.0);
        world.step(1.0 / 60.0);
    }
    let sim_tfs = ragdoll.current_transforms(&world);
    let blend_tfs = ragdoll.blended_transforms(&world, &targets);
    let mid_pos = targets[0].position.lerp(sim_tfs[0].position, 0.5);
    assert!(blend_tfs[0].position.distance(mid_pos) < 1e-4);
}

#[test]
fn foot_ground_solver_accurately_detects_stepped_and_sloped_ground_and_pelvis_drop() {
    let mut world = PhysicsWorld::new();
    // Base floor top at y = 0.0 covering x in [-4.0, 1.2].
    world.add_body(
        RigidBody::fixed(PhysicsShape::box_shape(Vec3::new(2.6, 0.5, 6.0)))
            .with_xyz(-1.4, -0.5, 0.0),
    );
    // Raised plinth step top at y = +0.28 covering x in [-1.2, -0.1], z in [-1.0, 1.0].
    world.add_body(
        RigidBody::fixed(PhysicsShape::box_shape(Vec3::new(0.55, 0.14, 1.0)))
            .with_xyz(-0.65, 0.14, 0.0),
    );
    // Sunken basin floor top at y = -0.22 covering x in [1.2, 4.0].
    world.add_body(
        RigidBody::fixed(PhysicsShape::box_shape(Vec3::new(1.4, 0.5, 6.0)))
            .with_xyz(2.6, -0.72, 0.0),
    );
    // Sloped ramp tilted +22 deg about +Z centered at (0.0, 0.40, -3.5).
    let slope_angle = 22.0_f32.to_radians();
    let slope_rot = Quat::from_rotation_z(slope_angle);
    let expected_slope_normal = (slope_rot * Vec3::Y).normalize();
    let ramp_center = Vec3::new(0.0, 0.40, -3.5);
    let ramp_half = Vec3::new(1.8, 0.20, 1.2);
    world.add_body(
        RigidBody::fixed(PhysicsShape::box_shape(ramp_half))
            .with_position(ramp_center)
            .with_rotation(slope_rot),
    );

    // Spawn a live 14-bone ragdoll standing straddling the raised +0.28m step so we also verify
    // `exclude_bodies` prevents the foot grounder from hitting any of the ragdoll's own capsules!
    let ragdoll = Ragdoll::spawn_humanoid(&mut world, Vec3::new(-0.1, 1.22, 0.0));

    let ankle_h = 0.048_f32;
    let mut solver = FootGroundSolver::new().with_ankle_height(ankle_h);

    // 1. Stepped ground: left foot over +0.28m plinth (`x = -0.45`), right foot over 0.0m floor (`x = 0.25`).
    let step_out = solver.solve(
        &world,
        Vec3::new(-0.45, ankle_h, 0.0),
        Vec3::new(0.25, ankle_h, 0.0),
        ragdoll.body_ids(),
        1.0 / 60.0,
    );
    assert!(step_out.left.grounded && step_out.right.grounded);
    assert!(
        (step_out.left.contact_point.y - 0.28).abs() < 2e-3,
        "left foot should hit +0.28m plinth, got {:?}",
        step_out.left
    );
    assert!(
        (step_out.left.target_position.y - (0.28 + ankle_h)).abs() < 2e-3,
        "left target_position.y mismatch: {}",
        step_out.left.target_position.y
    );
    assert!(
        (step_out.right.contact_point.y - 0.0).abs() < 2e-3,
        "right foot should hit 0.0m floor, got {:?}",
        step_out.right
    );
    assert!(step_out.left.surface_normal.dot(Vec3::Y) > 0.999);
    assert!(step_out.right.surface_normal.dot(Vec3::Y) > 0.999);

    // 2. Sunken step pelvis drop: character stands with left foot at y = 0.0 (`x = 0.9`) and right
    //    foot overhanging into the -0.22m sunken step (`x = 1.45`).
    solver.reset();
    let drop_out = solver.solve(
        &world,
        Vec3::new(0.90, ankle_h, 0.0),
        Vec3::new(1.45, ankle_h, 0.0),
        ragdoll.body_ids(),
        1.0 / 60.0,
    );
    assert!(drop_out.left.grounded && drop_out.right.grounded);
    assert!((drop_out.right.contact_point.y - (-0.22)).abs() < 2e-3);
    assert!(
        (drop_out.pelvis_offset - (-0.22)).abs() < 3e-3
            && (drop_out.pelvis_drop - 0.22).abs() < 3e-3,
        "expected pelvis drop of 0.22m for sunken right foot, got {drop_out:?}"
    );

    // 3. Sloped ramp height & tilted normal detection (with multi-step temporal smoothing!).
    let mut smooth_solver = FootGroundSolver::new()
        .with_ankle_height(ankle_h)
        .with_snap_first_sample(false)
        .with_smoothing(20.0, 16.0);
    let probe_x = 0.35_f32;
    let probe_z = -3.5_f32;
    // Analytic top surface of the rotated box: `n · (P - top_center) = 0`, where
    // `top_center = ramp_center + expected_slope_normal * ramp_half.y`.
    let top_center = ramp_center + expected_slope_normal * ramp_half.y;
    let expected_ramp_y = top_center.y
        - (expected_slope_normal.x * (probe_x - top_center.x)) / expected_slope_normal.y;

    let mut ramp_out = smooth_solver.solve(
        &world,
        Vec3::new(probe_x, 0.50 + ankle_h, probe_z),
        Vec3::new(-probe_x, 0.50 + ankle_h, probe_z),
        ragdoll.body_ids(),
        1.0 / 60.0,
    );
    for _ in 0..45 {
        ramp_out = smooth_solver.solve(
            &world,
            Vec3::new(probe_x, 0.50 + ankle_h, probe_z),
            Vec3::new(-probe_x, 0.50 + ankle_h, probe_z),
            ragdoll.body_ids(),
            1.0 / 60.0,
        );
    }
    assert!(ramp_out.left.grounded && ramp_out.right.grounded);
    assert!(
        (ramp_out.left.contact_point.y - expected_ramp_y).abs() < 3e-3,
        "sloped ramp contact height {}, expected {expected_ramp_y}",
        ramp_out.left.contact_point.y
    );
    assert!(
        ramp_out.left.surface_normal.dot(expected_slope_normal) > 0.999,
        "sloped ramp normal {:?}, expected {:?}",
        ramp_out.left.surface_normal,
        expected_slope_normal
    );
    let tilted_up = ramp_out.left.foot_tilt_rotation() * Vec3::Y;
    assert!(tilted_up.dot(expected_slope_normal) > 0.999);
}
