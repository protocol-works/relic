//! Wave 36A integration tests for structural 3D Voronoi destruction (`DestructibleBody`):
//! - intact stability below breaking threshold,
//! - partial and full shattering above threshold,
//! - unsupported top-half BFS detachment when the anchored base shatters,
//! - bit-identical deterministic 120-step simulation replay, and
//! - cohesive sleep-island settling on a bounded floor.

use glam::{Quat, Vec3};
use relic_core::{FractureConfig, VoronoiFracturer};
use relic_physics::{
    DestructibleBody, DestructibleConfig, DestructibleState, PhysicsShape, PhysicsWorld, RigidBody,
    ShardState,
};

const DT: f32 = 1.0 / 60.0;

fn floor_world() -> PhysicsWorld {
    let mut world = PhysicsWorld::new();
    // Wide static floor slab whose top surface lies at `y = 0.0`, surrounded by low containment curbs.
    world.add_body(
        RigidBody::fixed(PhysicsShape::box_shape(Vec3::new(30.0, 0.5, 30.0)))
            .with_xyz(0.0, -0.5, 0.0)
            .with_friction(0.75)
            .with_restitution(0.08),
    );
    for (x, z, hx, hz) in [
        (0.0, 14.0, 14.5, 0.5),
        (0.0, -14.0, 14.5, 0.5),
        (14.0, 0.0, 0.5, 14.5),
        (-14.0, 0.0, 0.5, 14.5),
    ] {
        world.add_body(
            RigidBody::fixed(PhysicsShape::box_shape(Vec3::new(hx, 1.5, hz))).with_xyz(x, 1.5, z),
        );
    }
    world
}

#[test]
fn sub_threshold_impacts_preserve_intact_stability() {
    let mut world = floor_world();
    let half_extents = Vec3::new(0.45, 1.4, 0.45);
    let pattern =
        VoronoiFracturer::fracture_box(half_extents, &FractureConfig::new(20).with_seed(101));
    let cfg = DestructibleConfig::marble().with_break_impulse(30.0);
    let mut column = DestructibleBody::new(
        &mut world,
        pattern,
        Vec3::new(0.0, half_extents.y, 0.0),
        Quat::IDENTITY,
        cfg,
    );

    assert_eq!(column.state(), DestructibleState::Intact);
    let initial_bonds = column.intact_bond_count();
    assert!(initial_bonds > 0);

    // Apply repeated weak impacts below the elastic threshold (`< 0.40 * 30.0 * 0.35 = 4.2`).
    for _ in 0..8 {
        let out = column.apply_impact(
            &mut world,
            Vec3::new(0.0, 1.2, 0.45),
            Vec3::new(0.0, 0.0, -2.5),
            1.2,
        );
        assert!(!out.any_damage());
        assert_eq!(out.broken_bonds, 0);
        assert!(out.spawned_shards.is_empty());
        assert_eq!(out.state, DestructibleState::Intact);
    }

    for _ in 0..120 {
        world.step(DT);
    }
    assert_eq!(column.state(), DestructibleState::Intact);
    assert_eq!(column.intact_bond_count(), initial_bonds);
    assert_eq!(column.detached_shard_count(), 0);
}

#[test]
fn impacts_above_threshold_transition_through_partial_fracture_to_shattered() {
    let mut world = floor_world();
    let half_extents = Vec3::new(0.5, 1.5, 0.5);
    let pattern = VoronoiFracturer::fracture_box(
        half_extents,
        &FractureConfig::new(24)
            .with_seed(42)
            .with_impact(Vec3::new(0.25, 1.2, 0.45), 0.5),
    );
    let cfg = DestructibleConfig::limestone().with_break_impulse(16.0);
    let mut column = DestructibleBody::new(
        &mut world,
        pattern,
        Vec3::new(0.0, half_extents.y, 0.0),
        Quat::IDENTITY,
        cfg,
    );

    // 1. Localized strike high near the top-front corner (`y = 2.75`, `radius = 1.05`) chips upper
    //    shards while leaving the anchored base standing (`PartiallyFractured`).
    let chip = column.apply_impact(
        &mut world,
        Vec3::new(0.25, 2.75, 0.50),
        Vec3::new(6.0, 8.0, -45.0),
        1.05,
    );
    assert!(chip.any_damage());
    assert!(chip.broken_bonds > 0);
    assert!(!chip.spawned_shards.is_empty());
    assert_eq!(chip.state, DestructibleState::PartiallyFractured);
    assert!(column.attached_shard_count() > 0);

    // Spawned dynamic shards received radial + directional blast velocity.
    let moving_shards = chip
        .spawned_shards
        .iter()
        .filter(|&&(_, id)| {
            world
                .body(id)
                .is_some_and(|b| b.linear_velocity.length() > 0.25)
        })
        .count();
    assert!(
        moving_shards > 0,
        "spawned shards must carry blast velocity"
    );

    // 2. Massive demolition blast across the remaining column shatters all remaining anchors/shards.
    let demolish = column.apply_impact(
        &mut world,
        Vec3::new(0.0, 0.6, 0.0),
        Vec3::new(15.0, 20.0, -140.0),
        4.0,
    );
    assert_eq!(demolish.state, DestructibleState::Shattered);
    assert_eq!(column.state(), DestructibleState::Shattered);
    assert_eq!(column.attached_shard_count(), 0);
    assert_eq!(column.detached_shard_count(), column.shard_count());
}

#[test]
fn shattering_base_detaches_unsupported_top_half_via_bfs_connectivity() {
    let mut world = floor_world();
    // Tall 4.0 m slender pillar (`half_extents = (0.35, 2.0, 0.35)` centered at `y = 2.0`, so
    // world `y` spans `0.0 ..= 4.0`).
    let half_extents = Vec3::new(0.35, 2.0, 0.35);
    let origin = Vec3::new(0.0, half_extents.y, 0.0);
    let pattern =
        VoronoiFracturer::fracture_box(half_extents, &FractureConfig::new(28).with_seed(303));

    // Identify shards strictly in the upper half (`world_y > 2.4`).
    let upper_shards: Vec<usize> = pattern
        .shards
        .iter()
        .enumerate()
        .filter_map(|(i, s)| ((origin.y + s.centroid.y) > 2.4).then_some(i))
        .collect();
    assert!(
        !upper_shards.is_empty(),
        "tall pillar must contain shards in its upper half"
    );

    let mut pillar = DestructibleBody::new(
        &mut world,
        pattern,
        origin,
        Quat::IDENTITY,
        DestructibleConfig::limestone().with_break_impulse(14.0),
    );

    // Strike ONLY the base (`y = 0.20`) with `blast_radius = 1.15` so every upper shard at
    // `y > 2.4` is `> 2.2 m` away (completely outside `blast_radius` -> zero direct blast damage!).
    let impact_pt = Vec3::new(0.0, 0.20, 0.0);
    let blast_radius = 1.15;
    for &idx in &upper_shards {
        let shard_world_y = origin.y + pillar.pattern().shards[idx].centroid.y;
        assert!(
            shard_world_y - impact_pt.y > blast_radius + 0.8,
            "upper shard {idx} at y={shard_world_y} must be well outside blast_radius"
        );
    }

    let outcome = pillar.apply_impact(
        &mut world,
        impact_pt,
        Vec3::new(80.0, 12.0, -60.0),
        blast_radius,
    );
    assert!(
        outcome.broken_anchors > 0,
        "base blast must break ground anchors"
    );

    // Because all base anchors shattered, BFS from remaining anchors cannot reach the upper half:
    // every upper-half shard must automatically detach into a dynamic RigidBody!
    let mut initial_upper_heights = Vec::with_capacity(upper_shards.len());
    for &idx in &upper_shards {
        let Some(ShardState::Detached { body_id }) = pillar.shard_state(idx) else {
            panic!("unsupported upper-half shard {idx} failed to detach after base shattered");
        };
        let y0 = world.body(body_id).expect("dynamic upper shard").position.y;
        initial_upper_heights.push((idx, body_id, y0));
    }
    assert_eq!(pillar.state(), DestructibleState::Shattered);

    // Step 90 frames (1.5 s): gravity pulls the unsupported top half downward onto the plinth.
    for _ in 0..90 {
        world.step(DT);
    }
    for (idx, body_id, y0) in initial_upper_heights {
        let y_now = world.body(body_id).expect("dynamic upper shard").position.y;
        assert!(
            y_now < y0 - 0.8,
            "detached upper shard {idx} should fall under gravity (y0={y0}, y_now={y_now})"
        );
    }
}

#[test]
fn deterministic_120_step_replay_and_eventual_sleep_settling() {
    let build_and_shatter = || {
        let mut world = floor_world();
        let pattern = VoronoiFracturer::fracture_box(
            Vec3::new(0.45, 1.3, 0.45),
            &FractureConfig::new(22)
                .with_seed(888)
                .with_impact(Vec3::new(0.0, -0.5, 0.45), 0.65),
        );
        let mut monolith = DestructibleBody::new(
            &mut world,
            pattern,
            Vec3::new(0.0, 1.3, 0.0),
            Quat::from_rotation_y(0.25),
            DestructibleConfig::glass(),
        );
        let out = monolith.apply_impact(
            &mut world,
            Vec3::new(0.05, 0.65, 0.42),
            Vec3::new(10.0, 6.0, -55.0),
            2.2,
        );
        assert_eq!(out.state, DestructibleState::Shattered);
        (world, monolith)
    };

    let (mut world_a, monolith_a) = build_and_shatter();
    let (mut world_b, monolith_b) = build_and_shatter();

    for _ in 0..120 {
        world_a.step(DT);
        world_b.step(DT);
    }

    let shards_a: Vec<_> = monolith_a.dynamic_shards().collect();
    let shards_b: Vec<_> = monolith_b.dynamic_shards().collect();
    assert_eq!(shards_a.len(), monolith_a.shard_count());
    assert_eq!(shards_a, shards_b);

    for ((idx, id_a), (_, id_b)) in shards_a.iter().zip(shards_b.iter()) {
        let ba = world_a.body(*id_a).expect("body a");
        let bb = world_b.body(*id_b).expect("body b");
        assert_eq!(
            ba.position.to_array().map(f32::to_bits),
            bb.position.to_array().map(f32::to_bits),
            "shard {idx} position diverged after 120 steps"
        );
        assert_eq!(
            ba.rotation.to_array().map(f32::to_bits),
            bb.rotation.to_array().map(f32::to_bits),
            "shard {idx} rotation diverged after 120 steps"
        );
        assert_eq!(
            ba.linear_velocity.to_array().map(f32::to_bits),
            bb.linear_velocity.to_array().map(f32::to_bits),
            "shard {idx} linear_velocity diverged after 120 steps"
        );
        assert_eq!(
            ba.angular_velocity.to_array().map(f32::to_bits),
            bb.angular_velocity.to_array().map(f32::to_bits),
            "shard {idx} angular_velocity diverged after 120 steps"
        );
        assert_eq!(ba.sleeping, bb.sleeping);
    }

    // Continue stepping `world_a` up to 8 seconds (`480` additional steps) and verify every
    // detached shard settles into a sleeping island on the floor (`y >= 0`).
    for _ in 0..480 {
        world_a.step(DT);
        if monolith_a.is_all_sleeping(&world_a) {
            break;
        }
    }
    assert!(
        monolith_a.is_all_sleeping(&world_a),
        "all dynamic Voronoi shards must settle into sleeping islands at rest"
    );
    for (idx, id) in monolith_a.dynamic_shards() {
        let b = world_a.body(id).expect("settled shard");
        assert!(b.sleeping, "shard {idx} not sleeping");
        assert!(
            b.position.is_finite() && b.position.y > -0.05,
            "shard {idx} settled at invalid position {:?}",
            b.position
        );
    }
}
