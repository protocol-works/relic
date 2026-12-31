use glam::{Quat, Vec2, Vec3};
use relic_core::{ShallowWaterConfig, ShallowWaterField};

use super::*;
use crate::body::{PhysicsShape, RigidBody};
use crate::world::PhysicsWorld;

#[test]
fn box_settles_to_exact_archimedes_density_ratio_across_light_medium_and_heavy_hulls() {
    let fluid_rho = 1000.0_f32;
    let he = Vec3::new(0.45, 0.30, 0.45); // total height H = 0.60 m
    let total_h = 2.0 * he.y;

    for target_ratio in [0.25_f32, 0.50, 0.75] {
        let body_rho = fluid_rho * target_ratio;
        let mut world = PhysicsWorld::new();
        let mut water = ShallowWaterField::new(
            ShallowWaterConfig::new()
                .with_grid(32, 32)
                .with_damping(2.5),
        );

        let id = world.add_body(
            RigidBody::dynamic_with_density(PhysicsShape::box_shape(he), body_rho)
                .with_xyz(0.0, 0.25, 0.0)
                .with_damping(0.25, 0.35),
        );
        let buoyant = [
            BuoyantBody::from_shape(id, &PhysicsShape::box_shape(he)).with_config(
                BuoyancyConfig::new()
                    .with_fluid_density(fluid_rho)
                    .with_linear_drag(4.5)
                    .with_angular_drag(3.5)
                    .with_wake_coupling(0.0),
            ),
        ];

        for _ in 0..420 {
            apply_buoyancy_step(&mut world, &mut water, &buoyant, 1.0 / 60.0);
            world.step(1.0 / 60.0);
        }

        let body = world.body(id).expect("buoyant box");
        let bottom_y = body.position.y - he.y;
        let submerged_frac = ((-bottom_y) / total_h).clamp(0.0, 1.0);
        assert!(
            (submerged_frac - target_ratio).abs() < 0.02,
            "box Archimedes ratio mismatch for rho_body/rho_fluid={target_ratio}: got {submerged_frac} (y={})",
            body.position.y
        );
    }
}

#[test]
fn sphere_settles_to_analytic_spherical_cap_archimedes_depth_and_denser_body_sinks() {
    let fluid_rho = 1000.0_f32;
    let r = 0.40_f32;

    // 1. Half-density sphere (500 kg/m^3) floats with center at y = 0.0 (50% volume submerged).
    let mut world = PhysicsWorld::new();
    let mut water = ShallowWaterField::default();
    let half_sphere = world.add_body(
        RigidBody::dynamic_with_density(PhysicsShape::sphere(r), 500.0)
            .with_xyz(-1.5, 0.35, 0.0)
            .with_rotation(Quat::from_euler(glam::EulerRot::YXZ, 0.7, 1.1, -0.5)),
    );
    // 2. Heavy stone sphere (2200 kg/m^3 > 1000 kg/m^3) sinks past the waterline to the floor!
    world.add_body(
        RigidBody::fixed(PhysicsShape::box_shape(Vec3::new(6.0, 0.25, 6.0)))
            .with_xyz(0.0, -2.25, 0.0),
    );
    let stone_sphere = world.add_body(
        RigidBody::dynamic_with_density(PhysicsShape::sphere(r), 2200.0).with_xyz(1.5, 0.2, 0.0),
    );

    let cfg = BuoyancyConfig::new()
        .with_fluid_density(fluid_rho)
        .with_linear_drag(4.0)
        .with_wake_coupling(0.0);
    let bodies = [
        BuoyantBody::from_shape(half_sphere, &PhysicsShape::sphere(r)).with_config(cfg.clone()),
        BuoyantBody::from_shape(stone_sphere, &PhysicsShape::sphere(r)).with_config(cfg),
    ];

    for _ in 0..360 {
        apply_buoyancy_step(&mut world, &mut water, &bodies, 1.0 / 60.0);
        world.step(1.0 / 60.0);
    }

    let y_half = world.body(half_sphere).expect("half sphere").position.y;
    assert!(
        y_half.abs() < 0.015,
        "50% density sphere should float with center at waterline y=0, got {y_half}"
    );
    let sub_half = evaluate_body_submergence(&world, &water, &bodies[0], None);
    assert!(
        (sub_half - 0.50).abs() < 0.02,
        "expected 50% submergence, got {sub_half}"
    );

    let y_stone = world.body(stone_sphere).expect("stone sphere").position.y;
    assert!(
        y_stone < -1.4,
        "body denser than fluid must sink below waterline onto basin bed, got {y_stone}"
    );
}

#[test]
fn tilted_boat_hull_and_wide_raft_self_right_in_pitch_and_roll() {
    let mut world = PhysicsWorld::new();
    let mut water = ShallowWaterField::new(ShallowWaterConfig::new().with_damping(2.0));

    // Form-stable wide oak raft (no ballast offset!) tilted in roll & pitch.
    let raft_he = Vec3::new(0.85, 0.16, 1.15);
    let raft_id = world.add_body(
        RigidBody::dynamic_with_density(PhysicsShape::box_shape(raft_he), 480.0)
            .with_xyz(-2.0, 0.15, 0.0)
            .with_rotation(Quat::from_euler(glam::EulerRot::YXZ, 0.2, 0.35, -0.45)),
    );

    // Ballasted wooden skiff tilted steeply by 62 degrees in roll and 28 degrees in pitch!
    let skiff_he = Vec3::new(0.55, 0.28, 1.35);
    let skiff_vol = PhysicsShape::box_shape(skiff_he).volume();
    let skiff_id = world.add_body(
        RigidBody::dynamic(PhysicsShape::box_shape(skiff_he), skiff_vol * 420.0)
            .with_xyz(2.0, 0.22, 0.0)
            .with_rotation(Quat::from_euler(glam::EulerRot::YXZ, -0.3, 0.48, 1.08)),
    );

    let bodies = [
        BuoyantBody::from_shape(raft_id, &PhysicsShape::box_shape(raft_he))
            .with_drag(3.5, 3.8)
            .with_config(
                BuoyancyConfig::new()
                    .with_linear_drag(3.5)
                    .with_angular_drag(3.8)
                    .with_wake_coupling(0.0),
            ),
        BuoyantBody::boat_hull(skiff_id, skiff_he, skiff_vol).with_config(
            BuoyancyConfig::new()
                .with_linear_drag(3.2)
                .with_angular_drag(4.2)
                .with_wake_coupling(0.0),
        ),
    ];

    for _ in 0..420 {
        apply_buoyancy_step(&mut world, &mut water, &bodies, 1.0 / 60.0);
        world.step(1.0 / 60.0);
    }

    let raft_up = world.body(raft_id).expect("raft").rotation * Vec3::Y;
    let skiff_up = world.body(skiff_id).expect("skiff").rotation * Vec3::Y;
    assert!(
        raft_up.y > 0.995,
        "wide raft failed to self-right via pontoon form stability: up={raft_up:?}"
    );
    assert!(
        skiff_up.y > 0.995,
        "ballasted skiff failed to self-right from 62-deg roll: up={skiff_up:?}"
    );
}

#[test]
fn two_way_wake_feedback_and_wave_rocking_couple_bodies_and_water_then_settle_to_sleep() {
    let mut world = PhysicsWorld::new();
    let mut water = ShallowWaterField::new(
        ShallowWaterConfig::new()
            .with_grid(64, 64)
            .with_world_size(Vec2::new(10.0, 10.0))
            .with_damping(1.8)
            .with_foam_decay(2.0),
    );

    // 1. Plunging crate dropped from y = 1.4 m carves live waves & foam into the initially calm water!
    let crate_shape = PhysicsShape::box_shape(Vec3::splat(0.32));
    let crate_id = world.add_body(
        RigidBody::dynamic_with_density(crate_shape.clone(), 520.0).with_xyz(-1.2, 1.4, 0.0),
    );
    // 2. Nearby floating skiff at x = +1.4 m starts calm and level, then gets rocked by the crate's wave!
    let skiff_he = Vec3::new(0.48, 0.22, 1.05);
    let skiff_vol = PhysicsShape::box_shape(skiff_he).volume();
    let skiff_id = world.add_body(
        RigidBody::dynamic(PhysicsShape::box_shape(skiff_he), skiff_vol * 500.0)
            .with_xyz(1.4, 0.0, 0.0),
    );

    let bodies = [
        BuoyantBody::from_shape(crate_id, &crate_shape),
        BuoyantBody::boat_hull(skiff_id, skiff_he, skiff_vol),
    ];

    assert!(water.is_at_rest());
    let mut peak_wave_seen = 0.0_f32;
    let mut max_skiff_tilt = 0.0_f32;

    for _ in 0..150 {
        apply_buoyancy_step(&mut world, &mut water, &bodies, 1.0 / 60.0);
        water.step(1.0 / 60.0);
        world.step(1.0 / 60.0);

        peak_wave_seen = peak_wave_seen.max(water.peak_wave_height());
        let skiff_up = world.body(skiff_id).expect("skiff").rotation * Vec3::Y;
        let tilt = skiff_up.x.hypot(skiff_up.z);
        max_skiff_tilt = max_skiff_tilt.max(tilt);
    }

    assert!(
        peak_wave_seen > 0.02,
        "dropped crate must carve live waves into ShallowWaterField, peak={peak_wave_seen}"
    );
    assert!(
        max_skiff_tilt > 0.01,
        "radiating splash wave should rock nearby skiff, max_tilt={max_skiff_tilt}"
    );

    // Continue stepping until damped water and floating bodies both settle to 0% idle sleep!
    for _ in 0..720 {
        apply_buoyancy_step(&mut world, &mut water, &bodies, 1.0 / 60.0);
        water.step(1.0 / 60.0);
        world.step(1.0 / 60.0);
        if water.is_at_rest() && world.awake_dynamic_body_count() == 0 {
            break;
        }
    }
    assert!(water.is_at_rest(), "water should settle to rest");
    assert_eq!(
        world.awake_dynamic_body_count(),
        0,
        "floating bodies in calm water should enter sleep for 0% CPU/GPU rest"
    );

    // Changing fluid density wakes sleeping floating bodies automatically!
    let dense_cfg = BuoyancyConfig::new().with_fluid_density(1450.0);
    apply_buoyancy_step_with_config(&mut world, &mut water, &bodies, &dense_cfg, 1.0 / 60.0);
    assert!(
        world.awake_dynamic_body_count() > 0,
        "increasing fluid density must wake sleeping bodies so they rise to shallower draft"
    );
}

#[test]
fn flow_current_drifts_floating_body_and_coupled_simulation_is_bit_exact() {
    let run = || {
        let mut world = PhysicsWorld::new();
        let mut water = ShallowWaterField::new(
            ShallowWaterConfig::new()
                .with_grid(48, 48)
                .with_world_size(Vec2::new(12.0, 12.0))
                .with_flow_velocity(Vec2::new(1.25, -0.4)),
        );
        let shape = PhysicsShape::box_shape(Vec3::new(0.35, 0.25, 0.35));
        let id = world.add_body(
            RigidBody::dynamic_with_density(shape.clone(), 480.0).with_xyz(-2.0, 0.4, 0.5),
        );
        let bodies = [BuoyantBody::from_shape(id, &shape)];
        for _ in 0..120 {
            apply_buoyancy_step(&mut world, &mut water, &bodies, 1.0 / 60.0);
            water.step(1.0 / 60.0);
            world.step(1.0 / 60.0);
        }
        let b = world.body(id).expect("drifting crate");
        assert!(
            b.position.x > -1.2,
            "expected +X flow drift, got {}",
            b.position.x
        );
        assert!(
            b.position.z < 0.35,
            "expected -Z flow drift, got {}",
            b.position.z
        );
        (
            b.position.to_array().map(f32::to_bits),
            b.rotation.to_array().map(f32::to_bits),
            water
                .heights()
                .iter()
                .map(|h| h.to_bits())
                .collect::<Vec<_>>(),
        )
    };
    assert_eq!(run(), run());
}

#[test]
fn light_flat_hull_dropped_on_calm_water_settles_to_sleep_with_and_without_wake_feedback() {
    let he = Vec3::new(0.5, 0.2, 1.35);
    for (wake_coupling, step_hz) in [(0.0_f32, 60.0_f32), (1.0, 60.0), (0.0, 30.0), (1.0, 120.0)] {
        let mut world = PhysicsWorld::new();
        let mut water = ShallowWaterField::new(
            ShallowWaterConfig::new()
                .with_world_size(Vec2::splat(12.0))
                .with_grid(48, 48),
        );
        let shape = PhysicsShape::box_shape(he);
        let id = world.add_body(RigidBody::dynamic(shape.clone(), 190.0).with_xyz(0.0, 0.1, 0.0));
        let hull = [BuoyantBody::from_shape(id, &shape)
            .with_config(BuoyancyConfig::new().with_wake_coupling(wake_coupling))];
        let dt = 1.0 / step_hz;
        for _ in 0..(20.0 * step_hz) as u32 {
            apply_buoyancy_step(&mut world, &mut water, &hull, dt);
            water.step(dt);
            world.step(dt);
        }
        let body = world.body(id).expect("raft");
        assert!(
            body.sleeping && water.is_at_rest(),
            "coupling {wake_coupling} at {step_hz} Hz still moves after 20 s: v={} peak={}",
            body.linear_velocity,
            water.peak_wave_height()
        );
    }
}
