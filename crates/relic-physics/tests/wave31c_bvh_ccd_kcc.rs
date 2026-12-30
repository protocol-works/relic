//! Wave 31C integration & regression suite:
//! 1. Dynamic fattened-AABB BVH (`DynamicBvh` / `DynamicAabbTree`) 1,000-body scaling, incremental
//!    refit vs SAH reinsertion, and sleeping-island cohesive wake on impulse/contact.
//! 2. Per-body `with_ccd(true)` Continuous Collision Detection (swept-sphere, swept-capsule, and
//!    GJK Conservative Advancement for `Box`, spinning blades, and `TriMesh` thin walls/floors).
//! 3. Built-in `KinematicCharacterController::move_and_slide` (walkable/unwalkable slopes, auto
//!    stair step-up & step-down grounding, seam-free wall sliding across multi-box & `TriMesh`
//!    seams, moving & rotating platform velocity inheritance, and safe depenetration).

use std::f32::consts::{FRAC_PI_4, PI};
use std::sync::Arc;

use relic_core::{Aabb, MeshData, Ray, Vertex};
use relic_physics::glam::{Quat, Vec3};
use relic_physics::{
    DynamicAabbTree, DynamicBvhUpdate, KinematicCharacterController, PhysicsShape, PhysicsWorld,
    RigidBody, RigidBodyId,
};

const DT: f32 = 1.0 / 60.0;

fn add_static_box(world: &mut PhysicsWorld, min: Vec3, max: Vec3) -> RigidBodyId {
    let center = 0.5 * (min + max);
    let half = 0.5 * (max - min);
    world.add_body(RigidBody::fixed(PhysicsShape::box_shape(half)).with_position(center))
}

fn thin_quad_trimesh_room() -> Arc<MeshData> {
    // Floor y=0 (x in [-10, 10], z in [-5, 5]) + zero-thickness vertical wall at x=2.0 (y in [0, 4]).
    let vertices = vec![
        // Floor quad
        Vertex::new([-10.0, 0.0, -5.0], [0.0, 1.0, 0.0], [0.0, 0.0]),
        Vertex::new([10.0, 0.0, -5.0], [0.0, 1.0, 0.0], [1.0, 0.0]),
        Vertex::new([10.0, 0.0, 5.0], [0.0, 1.0, 0.0], [1.0, 1.0]),
        Vertex::new([-10.0, 0.0, 5.0], [0.0, 1.0, 0.0], [0.0, 1.0]),
        // Paper-thin single-layer wall at x = 2.0
        Vertex::new([2.0, 0.0, -5.0], [-1.0, 0.0, 0.0], [0.0, 0.0]),
        Vertex::new([2.0, 4.0, -5.0], [-1.0, 0.0, 0.0], [0.0, 1.0]),
        Vertex::new([2.0, 4.0, 5.0], [-1.0, 0.0, 0.0], [1.0, 1.0]),
        Vertex::new([2.0, 0.0, 5.0], [-1.0, 0.0, 0.0], [1.0, 0.0]),
    ];
    let indices = vec![0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7];
    Arc::new(MeshData::new(vertices, indices))
}

#[test]
fn dynamic_bvh_1000_body_scaling_incremental_refit_and_query_pruning() {
    let mut tree = DynamicAabbTree::new();
    let mut proxies = Vec::with_capacity(1_000);
    let mut tight_boxes = Vec::with_capacity(1_000);

    // Insert 1,000 bodies in a 10x10x10 3D grid.
    for i in 0..1_000_u32 {
        let ix = (i % 10) as f32;
        let iy = ((i / 10) % 10) as f32;
        let iz = (i / 100) as f32;
        let center = Vec3::new(ix * 3.0, iy * 3.0, iz * 3.0);
        let aabb = Aabb::from_center_half(center, Vec3::splat(0.4));
        tight_boxes.push(aabb);
        proxies.push(tree.insert(aabb, i));
    }

    assert_eq!(tree.proxy_count(), 1_000);
    assert!(
        tree.height() <= 18,
        "1,000-leaf SAH + AVL DynamicBvh must stay logarithmic (height={})",
        tree.height()
    );

    // Sub-centimetre jitter stays inside fattened AABB -> O(1) `Unchanged`.
    let mut jittered = tight_boxes[42];
    jittered.min += Vec3::splat(0.02);
    jittered.max += Vec3::splat(0.02);
    assert_eq!(
        tree.update(proxies[42], jittered, Vec3::splat(0.02)),
        Some(DynamicBvhUpdate::Unchanged)
    );
    tight_boxes[42] = jittered;

    // Local neighborhood shift -> incremental `Refitted`.
    let mut local_shift = tight_boxes[100];
    local_shift.min += Vec3::new(0.14, 0.0, 0.0);
    local_shift.max += Vec3::new(0.14, 0.0, 0.0);
    assert_eq!(
        tree.update(proxies[100], local_shift, Vec3::new(0.03, 0.0, 0.0)),
        Some(DynamicBvhUpdate::Refitted)
    );
    tight_boxes[100] = local_shift;

    // Cross-arena migration -> SAH `Reinserted`.
    let migrated = Aabb::from_center_half(Vec3::new(120.0, -40.0, 85.0), Vec3::splat(0.4));
    assert_eq!(
        tree.update(proxies[500], migrated, Vec3::new(5.0, 0.0, 0.0)),
        Some(DynamicBvhUpdate::Reinserted)
    );
    tight_boxes[500] = migrated;

    // Verify `query_aabb` visits only O(log N) leaves and matches brute-force 100%.
    let probe = Aabb::from_center_half(Vec3::new(12.0, 12.0, 12.0), Vec3::splat(3.5));
    let mut visited = Vec::new();
    tree.query_aabb(&probe, |_proxy, payload| visited.push(payload));
    visited.sort_unstable();

    let mut expected: Vec<u32> = tight_boxes
        .iter()
        .enumerate()
        .filter_map(|(i, b)| {
            let overlaps = b.min.x <= probe.max.x
                && b.max.x >= probe.min.x
                && b.min.y <= probe.max.y
                && b.max.y >= probe.min.y
                && b.min.z <= probe.max.z
                && b.max.z >= probe.min.z;
            overlaps.then_some(i as u32)
        })
        .collect();
    expected.sort_unstable();
    assert_eq!(visited, expected);
    assert_eq!(visited.len(), 27, "3x3x3 neighborhood in 10x10x10 grid");

    // Verify front-to-back padded ray traversal prunes far subtrees in O(log N).
    let ray = Ray::new(Vec3::new(-5.0, 15.0, 15.0), Vec3::X);
    let mut ray_tested = 0_usize;
    let mut best_hit: Option<(u32, f32)> = None;
    tree.traverse_ray_padded(
        &ray,
        Vec3::splat(0.1),
        100.0,
        |_proxy, payload, aabb, cur| {
            ray_tested += 1;
            if let Some(hit) = relic_core::raycast_aabb(&ray, &aabb)
                && hit.t < cur
            {
                best_hit = Some((payload, hit.t));
                return hit.t;
            }
            cur
        },
    );
    assert!(best_hit.is_some());
    assert!(
        ray_tested < 25,
        "front-to-back ray traversal should prune 97%+ of 1,000 leaves, tested {ray_tested}"
    );
}

#[test]
fn sleeping_islands_1000_bodies_settle_and_wake_cohesively_on_impulse_and_contact() {
    // Use `max_substeps = 1` on wakeup check to prove an entire multi-body sleeping stack wakes in
    // a SINGLE substep without bridging through the shared static floor!
    let mut world = PhysicsWorld::new();
    add_static_box(
        &mut world,
        Vec3::new(-150.0, -1.0, -150.0),
        Vec3::new(150.0, 0.0, 150.0),
    );

    // 4 independent 5-box stacks + 980 resting single props = 1,000 dynamic bodies total!
    let mut stacks: Vec<Vec<RigidBodyId>> = Vec::new();
    for s in 0..4_u32 {
        let sx = -12.0 + s as f32 * 8.0;
        let mut stack_ids = Vec::new();
        for tier in 0..5_u32 {
            let id = world.add_body(
                RigidBody::dynamic(PhysicsShape::cube(0.4), 1.0)
                    .with_xyz(sx, 0.4 + tier as f32 * 0.8, 0.0)
                    .with_restitution(0.0)
                    .with_friction(0.85),
            );
            stack_ids.push(id);
        }
        stacks.push(stack_ids);
    }

    for i in 0..980_u32 {
        let gx = ((i % 35) as f32 - 17.0) * 3.2;
        let gz = 10.0 + (i / 35) as f32 * 3.2;
        let mut prop = RigidBody::dynamic(PhysicsShape::cube(0.35), 1.0)
            .with_xyz(gx, 0.35, gz)
            .with_restitution(0.0)
            .with_friction(0.85);
        prop.sleeping = true;
        world.add_body(prop);
    }

    assert_eq!(world.body_count(), 1_001);

    for _ in 0..180 {
        world.step(DT);
    }
    assert_eq!(world.sleeping_body_count(), 1_000);
    assert_eq!(world.awake_dynamic_body_count(), 0);
    assert_eq!(world.sleeping_island_count(), 4 + 980);

    // 1. Impulse on bottom box of stack 0 must wake ALL 5 boxes of stack 0 in a single substep,
    //    leaving stacks 1..3 and all 980 props asleep!
    world.max_substeps = 1;
    world
        .body_mut(stacks[0][0])
        .expect("stack 0 base")
        .apply_impulse(Vec3::new(3.5, 0.0, 0.0));
    world.step(1.0 / 240.0);

    for &id in &stacks[0] {
        assert!(
            !world.body(id).expect("stack 0 box").sleeping,
            "entire 5-box island 0 must wake immediately on base impulse"
        );
    }
    assert_eq!(world.awake_dynamic_body_count(), 5);
    assert_eq!(world.sleeping_body_count(), 995);

    // 2. Explicit `wake_island` on middle box of stack 1 wakes all 5 boxes of stack 1 and nothing else.
    let woken = world.wake_island(stacks[1][2]);
    assert_eq!(woken, 5);
    assert_eq!(world.awake_dynamic_body_count(), 10);

    // 3. Dropping a projectile onto top of sleeping stack 2 wakes all 5 boxes of stack 2 on impact,
    //    while stack 3 remains asleep!
    world.max_substeps = 8;
    let s2_x = -12.0 + 2.0 * 8.0;
    world.add_body(
        RigidBody::dynamic(PhysicsShape::sphere(0.3), 2.0)
            .with_xyz(s2_x, 4.6, 0.0)
            .with_velocity(Vec3::new(0.0, -8.0, 0.0)),
    );
    for _ in 0..15 {
        world.step(DT);
    }
    for &id in &stacks[2] {
        assert!(
            !world.body(id).expect("stack 2 box").sleeping,
            "impacting top of stack 2 must wake entire stack 2"
        );
    }
    for &id in &stacks[3] {
        assert!(
            world.body(id).expect("stack 3 box").sleeping,
            "untouched stack 3 sharing the static floor must stay asleep"
        );
    }
}

#[test]
fn ccd_prevents_high_speed_tunneling_across_thin_walls_floors_angles_and_dynamic_targets() {
    // 1. Control (`with_ccd(false)`) vs `with_ccd(true)` across Sphere, Capsule, and Box at 400 m/s
    //    against a 10 mm (`0.01 m`) paper-thin vertical wall at x = 0.0!
    for (shape_idx, shape) in [
        PhysicsShape::sphere(0.12),
        PhysicsShape::capsule(0.09, 0.16),
        PhysicsShape::box_shape(Vec3::new(0.12, 0.10, 0.11)),
    ]
    .into_iter()
    .enumerate()
    {
        for enable_ccd in [false, true] {
            let mut world = PhysicsWorld::new().with_gravity(Vec3::ZERO);
            // 10 mm thin wall at x = 0 (`hx = 0.005`).
            add_static_box(
                &mut world,
                Vec3::new(-0.005, -4.0, -4.0),
                Vec3::new(0.005, 4.0, 4.0),
            );
            let proj = world.add_body(
                RigidBody::dynamic(shape.clone(), 1.0)
                    .with_xyz(-1.5, 0.0, 0.0)
                    .with_rotation(Quat::from_euler(glam::EulerRot::YXZ, 0.3, 0.2, 0.4))
                    .with_velocity(Vec3::new(400.0, 0.0, 0.0))
                    .with_restitution(0.4)
                    .with_ccd(enable_ccd),
            );
            for _ in 0..4 {
                world.step(DT);
            }
            let x = world.body(proj).expect("projectile").position.x;
            if enable_ccd {
                assert!(
                    x < 0.0,
                    "CCD shape {shape_idx} tunneled through 10mm wall: x={x}"
                );
            } else {
                assert!(
                    x > 2.0,
                    "control non-CCD shape {shape_idx} at 400 m/s should tunnel 10mm wall: x={x}"
                );
            }
        }
    }

    // 2. Fast-falling inelastic sphere (-250 m/s) onto a 10 mm paper-thin inelastic floor comes to rest on top.
    {
        let mut world = PhysicsWorld::new();
        world.add_body(
            RigidBody::fixed(PhysicsShape::box_shape(Vec3::new(10.0, 0.005, 10.0)))
                .with_xyz(0.0, -0.005, 0.0)
                .with_restitution(0.0),
        );
        let ball = world.add_body(
            RigidBody::dynamic(PhysicsShape::sphere(0.2), 1.5)
                .with_xyz(0.0, 2.5, 0.0)
                .with_velocity(Vec3::new(0.0, -250.0, 0.0))
                .with_restitution(0.0)
                .with_ccd(true),
        );
        for _ in 0..45 {
            world.step(DT);
            let y = world.body(ball).expect("ball").position.y;
            assert!(
                y > 0.15,
                "fast-falling CCD sphere sank below thin floor: y={y}"
            );
        }
        let final_y = world.body(ball).expect("ball").position.y;
        assert!(
            (final_y - 0.2).abs() < 0.02,
            "expected sphere to rest at y=0.2 on thin floor, got {final_y}"
        );
    }

    // 3. Rolling at 350 m/s along a TriMesh floor into a zero-thickness TriMesh wall at x = 2.0.
    {
        let mut world = PhysicsWorld::new();
        world.add_body(RigidBody::fixed(PhysicsShape::trimesh(
            thin_quad_trimesh_room(),
        )));
        let roller = world.add_body(
            RigidBody::dynamic(PhysicsShape::sphere(0.2), 1.0)
                .with_xyz(-3.0, 0.2, 0.0)
                .with_velocity(Vec3::new(350.0, 0.0, 0.0))
                .with_restitution(0.5)
                .with_ccd(true),
        );
        for _ in 0..6 {
            world.step(DT);
            let p = world.body(roller).expect("roller").position;
            assert!(
                p.x < 2.0,
                "CCD sphere rolling on TriMesh floor tunneled TriMesh wall at x=2.0: {p:?}"
            );
        }
    }

    // 4. Multi-bounce substep CCD: 45° thin deflector redirects +X bullet (480 m/s -> 2.0 m/substep!)
    //    into +Z toward a second 10mm thin backstop only 0.45 m away (caught within the SAME substep!).
    {
        let mut world = PhysicsWorld::new().with_gravity(Vec3::ZERO);
        // 45° thin plate at (0, 0, 0) whose normal faces (-1, 0, +1)/sqrt(2), deflecting +X into +Z.
        world.add_body(
            RigidBody::fixed(PhysicsShape::box_shape(Vec3::new(0.005, 2.0, 2.0)))
                .with_rotation(Quat::from_rotation_y(-FRAC_PI_4))
                .with_restitution(1.0)
                .with_friction(0.0),
        );
        // Second 10mm thin backstop at z = +0.45.
        add_static_box(
            &mut world,
            Vec3::new(-3.0, -2.0, 0.445),
            Vec3::new(3.0, 2.0, 0.455),
        );
        let bullet = world.add_body(
            RigidBody::dynamic(PhysicsShape::sphere(0.08), 1.0)
                .with_xyz(-0.5, 0.0, 0.0)
                .with_velocity(Vec3::new(480.0, 0.0, 0.0))
                .with_restitution(1.0)
                .with_friction(0.0)
                .with_ccd(true),
        );
        world.step(DT);
        let p = world.body(bullet).expect("bullet").position;
        assert!(
            p.z < 0.45,
            "multi-bounce CCD bullet tunneled second thin wall at z=0.45: {p:?}"
        );
    }

    // 5. Spinning long Box blade (pure angular velocity Conservative Advancement) + CCD vs sleeping dynamic target.
    {
        let mut world = PhysicsWorld::new().with_gravity(Vec3::ZERO);
        let blade = world.add_body(
            RigidBody::dynamic(PhysicsShape::box_shape(Vec3::new(1.5, 0.04, 0.04)), 4.0)
                .with_xyz(0.0, 0.0, 0.0)
                .with_angular_velocity(Vec3::new(0.0, 140.0, 0.0))
                .with_restitution(0.5)
                .with_ccd(true),
        );
        // Thin target dynamic post sleeping along the blade's sweep path in quadrant (+X, -Z).
        let mut target =
            RigidBody::dynamic(PhysicsShape::box_shape(Vec3::new(0.04, 0.5, 0.04)), 1.0)
                .with_xyz(1.0, 0.0, -0.5)
                .with_restitution(0.5);
        target.sleeping = true;
        let target_id = world.add_body(target);

        world.step(DT);
        let tb = world.body(target_id).expect("target post");
        assert!(
            !tb.sleeping && tb.linear_velocity.length() > 0.5,
            "spinning CCD blade must catch, wake, and knock the thin dynamic post: {tb:?}"
        );
        let bb = world.body(blade).expect("blade");
        assert!(bb.angular_velocity.y < 140.0);
    }
}

#[test]
fn kcc_slopes_walkable_unwalkable_and_zero_stationary_downhill_creep() {
    let mut world = PhysicsWorld::new();
    // Flat starting landing at y = 0 (x in [-4, 0]).
    add_static_box(
        &mut world,
        Vec3::new(-4.0, -0.5, -3.0),
        Vec3::new(0.0, 0.0, 3.0),
    );
    // Walkable 30° ramp rising in +X starting near x = 0 (`max_slope_rad = 45°`).
    let angle_walk = 30.0_f32.to_radians();
    world.add_body(
        RigidBody::fixed(PhysicsShape::box_shape(Vec3::new(4.0, 0.25, 3.0)))
            .with_xyz(3.2, 1.6, 0.0)
            .with_rotation(Quat::from_rotation_z(angle_walk)),
    );
    // Unwalkable 60° cliff rising in -X starting near x = -3.0.
    let angle_steep = 60.0_f32.to_radians();
    world.add_body(
        RigidBody::fixed(PhysicsShape::box_shape(Vec3::new(4.0, 0.25, 3.0)))
            .with_xyz(-4.5, 2.5, 0.0)
            .with_rotation(Quat::from_rotation_z(-angle_steep)),
    );

    // 1. Climb the 30° walkable ramp at +3 m/s.
    let mut kcc = KinematicCharacterController::new(0.32, 0.55)
        .with_feet_position(Vec3::new(-1.0, 0.02, 0.0))
        .with_max_slope_rad(45.0_f32.to_radians())
        .with_step_height(0.30);

    for _ in 0..90 {
        kcc.move_and_slide(&world, DT, Vec3::new(3.0, -9.81 * DT, 0.0));
    }
    assert!(
        kcc.is_grounded(),
        "must remain grounded while climbing 30° ramp"
    );
    assert!(
        kcc.feet_position().y > 1.2,
        "expected KCC to climb 30° ramp above y=1.2, got {}",
        kcc.feet_position().y
    );

    // Stand completely still on the 30° ramp under downward pull for 120 frames: zero downhill creep!
    let parked = kcc.position();
    for _ in 0..120 {
        let res = kcc.move_and_slide(&world, DT, Vec3::new(0.0, -4.0, 0.0));
        assert!(res.grounded);
    }
    assert!(
        kcc.position().distance(parked) < 1e-4,
        "downhill creep on walkable 30° slope: {parked:?} -> {:?}",
        kcc.position()
    );

    // 2. Walk into the 60° unwalkable cliff: must NOT climb above step/floor height!
    kcc.teleport_feet(Vec3::new(-1.2, 0.02, 0.0));
    let _ = kcc.move_and_slide(&world, DT, Vec3::new(0.0, -2.0, 0.0));
    for _ in 0..120 {
        kcc.move_and_slide(&world, DT, Vec3::new(-3.5, 0.0, 0.0));
    }
    assert!(
        kcc.feet_position().y < 0.08,
        "KCC must not climb unwalkable 60° cliff: feet_y={}",
        kcc.feet_position().y
    );
    assert!(kcc.hit_wall());

    // 3. Drop from the air onto the middle of the 60° cliff: must stay ungrounded on the cliff and slide down!
    kcc.teleport_feet(Vec3::new(-4.2, 3.2, 0.0));
    let mut saw_cliff_slide = false;
    for _ in 0..90 {
        let prev_x = kcc.position().x;
        let res = kcc.move_and_slide(&world, DT, Vec3::new(0.0, -6.0, 0.0));
        if kcc.feet_position().y > 0.3 && kcc.position().x > prev_x + 1e-3 {
            assert!(!res.grounded, "60° slope must not report grounded");
            saw_cliff_slide = true;
        }
    }
    assert!(
        saw_cliff_slide,
        "KCC must slide downhill when dropped onto 60° cliff"
    );
}

#[test]
fn kcc_stairs_ascent_descent_tall_ledge_and_low_ceiling_headroom() {
    let mut world = PhysicsWorld::new();
    let steps = 10_usize;
    let riser = 0.20_f32;
    let tread = 0.32_f32;

    // Bottom landing z in [0, 3], top at y = 0.
    add_static_box(
        &mut world,
        Vec3::new(-1.5, -0.5, 0.0),
        Vec3::new(1.5, 0.0, 3.0),
    );
    for i in 0..steps {
        let z0 = -(i as f32 + 1.0) * tread;
        let z1 = -(i as f32) * tread;
        let top_y = (i + 1) as f32 * riser;
        add_static_box(
            &mut world,
            Vec3::new(-1.5, -0.5, z0),
            Vec3::new(1.5, top_y, z1),
        );
    }
    let top_y = steps as f32 * riser;
    let z_top = -(steps as f32) * tread;
    add_static_box(
        &mut world,
        Vec3::new(-1.5, -0.5, z_top - 3.0),
        Vec3::new(1.5, top_y, z_top),
    );

    let mut kcc = KinematicCharacterController::new(0.30, 0.55)
        .with_feet_position(Vec3::new(0.0, 0.02, 1.2))
        .with_step_height(0.32);

    // Settle onto bottom landing.
    let _ = kcc.move_and_slide(&world, DT, Vec3::new(0.0, -2.0, 0.0));
    assert!(kcc.is_grounded());

    // Ascend all 10 stairs.
    let mut step_ups = 0_u32;
    for _ in 0..180 {
        let res = kcc.move_and_slide(&world, DT, Vec3::new(0.0, 0.0, -2.8));
        assert!(res.grounded, "must stay grounded ascending stairs");
        if res.stepped {
            step_ups += 1;
        }
        if kcc.position().z <= z_top - 1.0 {
            break;
        }
    }
    assert!(
        step_ups >= 8,
        "expected step-up events across stairs, got {step_ups}"
    );
    assert!(
        (kcc.feet_position().y - top_y).abs() < 0.02,
        "expected top landing y={top_y}, got {}",
        kcc.feet_position().y
    );

    // Descend all 10 stairs back to y = 0 without losing ground contact on any frame.
    let mut step_downs = 0_u32;
    for _ in 0..180 {
        let res = kcc.move_and_slide(&world, DT, Vec3::new(0.0, 0.0, 2.8));
        assert!(
            res.grounded,
            "step-down grounding must prevent air-hopping on descent"
        );
        if res.stepped {
            step_downs += 1;
        }
        if kcc.position().z >= 1.2 {
            break;
        }
    }
    assert!(
        step_downs >= 8,
        "expected step-down events descending stairs, got {step_downs}"
    );
    assert!(kcc.feet_position().y.abs() < 0.02);

    // Reject tall 0.65m ledge (> step_height = 0.32m) AND reject 0.20m step blocked by low ceiling!
    let mut blocked_world = PhysicsWorld::new();
    add_static_box(
        &mut blocked_world,
        Vec3::new(-4.0, -0.5, -4.0),
        Vec3::new(4.0, 0.0, 4.0),
    );
    // Left lane (x = -2): 0.65m tall ledge at z <= 0.
    add_static_box(
        &mut blocked_world,
        Vec3::new(-3.5, 0.0, -3.0),
        Vec3::new(-0.5, 0.65, 0.0),
    );
    // Right lane (x = +2): 0.20m step at z <= 0, but low ceiling at y = 1.75 (capsule total height = 1.70, so 0.20 + 1.70 = 1.90 > 1.75!).
    add_static_box(
        &mut blocked_world,
        Vec3::new(0.5, 0.0, -3.0),
        Vec3::new(3.5, 0.20, 0.0),
    );
    add_static_box(
        &mut blocked_world,
        Vec3::new(0.5, 1.75, -3.0),
        Vec3::new(3.5, 2.25, 2.0),
    );

    kcc.teleport_feet(Vec3::new(-2.0, 0.01, 1.0));
    for _ in 0..45 {
        kcc.move_and_slide(&blocked_world, DT, Vec3::new(0.0, 0.0, -3.0));
    }
    assert!(kcc.feet_position().y < 0.05 && kcc.position().z > 0.28);

    kcc.teleport_feet(Vec3::new(2.0, 0.01, 1.0));
    for _ in 0..45 {
        kcc.move_and_slide(&blocked_world, DT, Vec3::new(0.0, 0.0, -3.0));
    }
    // At feet_y ≈ 0, a r=0.30 hemisphere contacts a 0.20m step lip at z = sqrt(0.30² - 0.10²) ≈ 0.2828m.
    assert!(
        kcc.feet_position().y < 0.02 && kcc.position().z > 0.27,
        "low ceiling must block step-up when capsule cannot fit on tread: {:?}",
        kcc.feet_position()
    );
}

#[test]
fn kcc_slides_across_multi_box_and_trimesh_wall_seams_and_acute_corners_without_snagging() {
    let mut world = PhysicsWorld::new();
    add_static_box(
        &mut world,
        Vec3::new(-10.0, -0.5, -10.0),
        Vec3::new(20.0, 0.0, 10.0),
    );

    // 1. Six flush adjacent wall boxes along z = 0 (`x` in `0..2`, `2..4`, ..., `10..12`).
    for seg in 0..6_i32 {
        let x0 = seg as f32 * 2.0;
        add_static_box(
            &mut world,
            Vec3::new(x0, 0.0, -1.0),
            Vec3::new(x0 + 2.0, 3.0, 0.0),
        );
    }

    // 2. Multi-triangle wall along z = 4.0 (`x` in `0..12`, facing `-Z`) with 12 diagonal triangle seams.
    let mut verts = Vec::new();
    let mut idxs = Vec::new();
    for seg in 0..6_u16 {
        let x0 = seg as f32 * 2.0;
        let x1 = x0 + 2.0;
        let base = seg * 4;
        verts.push(Vertex::new([x0, 0.0, 4.0], [0.0, 0.0, -1.0], [0.0, 0.0]));
        verts.push(Vertex::new([x1, 0.0, 4.0], [0.0, 0.0, -1.0], [1.0, 0.0]));
        verts.push(Vertex::new([x1, 3.0, 4.0], [0.0, 0.0, -1.0], [1.0, 1.0]));
        verts.push(Vertex::new([x0, 3.0, 4.0], [0.0, 0.0, -1.0], [0.0, 1.0]));
        idxs.extend_from_slice(&[base, base + 2, base + 1, base, base + 3, base + 2]);
    }
    world.add_body(RigidBody::fixed(PhysicsShape::trimesh(Arc::new(
        MeshData::new(verts, idxs),
    ))));

    let mut kcc =
        KinematicCharacterController::new(0.35, 0.55).with_feet_position(Vec3::new(0.3, 0.01, 0.6));
    let _ = kcc.move_and_slide(&world, DT, Vec3::new(0.0, -2.0, 0.0));

    // Press diagonally into the 6-box flush seam wall (`vx = 4.0, vz = -2.5`) across all 5 seams!
    for frame in 0..150 {
        let prev_x = kcc.position().x;
        kcc.move_and_slide(&world, DT, Vec3::new(4.0, 0.0, -2.5));
        if prev_x > 0.6 && kcc.position().x < 11.4 {
            let dx = kcc.position().x - prev_x;
            assert!(
                dx >= 4.0 * DT * 0.98,
                "snagged on box seam at frame {frame} (x={prev_x}): dx={dx} < {}",
                4.0 * DT
            );
        }
    }
    assert!(kcc.position().x > 10.0);

    // Press diagonally into the 12-triangle TriMesh seam wall (`vx = 4.0, vz = +2.5`)!
    kcc.teleport_feet(Vec3::new(0.3, 0.01, 3.4));
    let _ = kcc.move_and_slide(&world, DT, Vec3::new(0.0, -2.0, 0.0));
    for frame in 0..150 {
        let prev_x = kcc.position().x;
        kcc.move_and_slide(&world, DT, Vec3::new(4.0, 0.0, 2.5));
        if prev_x > 0.6 && kcc.position().x < 11.4 {
            let dx = kcc.position().x - prev_x;
            assert!(
                dx >= 4.0 * DT * 0.98,
                "snagged on TriMesh triangle seam at frame {frame} (x={prev_x}): dx={dx}"
            );
        }
    }
    assert!(kcc.position().x > 10.0);

    // 3. Acute 50° V-corner wedge: must come to a clean stop in the crease without jitter or backward bounce.
    let mut corner_world = PhysicsWorld::new();
    add_static_box(
        &mut corner_world,
        Vec3::new(-5.0, -0.5, -5.0),
        Vec3::new(5.0, 0.0, 5.0),
    );
    for sign in [-1.0_f32, 1.0_f32] {
        corner_world.add_body(
            RigidBody::fixed(PhysicsShape::box_shape(Vec3::new(3.0, 2.0, 0.2)))
                .with_xyz(0.0, 1.0, sign * 0.8)
                .with_rotation(Quat::from_rotation_y(sign * 25.0_f32.to_radians())),
        );
    }
    kcc.teleport_feet(Vec3::new(-1.5, 0.01, 0.0));
    for _ in 0..60 {
        let prev_x = kcc.position().x;
        kcc.move_and_slide(&corner_world, DT, Vec3::new(3.5, 0.0, 0.0));
        assert!(
            kcc.position().x >= prev_x - 1e-4,
            "acute corner bounced character backward: {prev_x} -> {}",
            kcc.position().x
        );
    }
}

#[test]
fn kcc_inherits_moving_and_rotating_platform_velocity_and_depenetrates_safely() {
    // 1. Horizontal moving kinematic platform (`vx = 2.5 m/s`) + jump-off momentum inheritance.
    let mut world = PhysicsWorld::new();
    let plat = world.add_body(
        RigidBody::kinematic(PhysicsShape::box_shape(Vec3::new(2.0, 0.25, 2.0)))
            .with_xyz(0.0, -0.25, 0.0)
            .with_velocity(Vec3::new(2.5, 0.0, 0.0)),
    );

    let mut kcc =
        KinematicCharacterController::new(0.35, 0.55).with_feet_position(Vec3::new(0.0, 0.01, 0.0));

    for _ in 0..60 {
        world.step(DT);
        let res = kcc.move_and_slide(&world, DT, Vec3::ZERO);
        assert!(res.grounded);
        assert_eq!(kcc.ground_body(), Some(plat));
    }
    let plat_x = world.body(plat).expect("platform").position.x;
    assert!(
        (kcc.position().x - plat_x).abs() < 0.02 && (plat_x - 2.5).abs() < 0.02,
        "KCC must ride horizontal platform at 2.5 m/s: kcc_x={}, plat_x={plat_x}",
        kcc.position().x
    );
    assert!((kcc.platform_velocity().x - 2.5).abs() < 0.05);

    // Jump straight up (`desired_velocity = (0, 4.0, 0)`): airborne momentum keeps KCC moving +X with platform!
    let x_before_jump = kcc.position().x;
    for _ in 0..12 {
        world.step(DT);
        kcc.move_and_slide(&world, DT, Vec3::new(0.0, 4.0, 0.0));
    }
    assert!(!kcc.is_grounded());
    assert!(
        (kcc.position().x - (x_before_jump + 2.5 * 12.0 * DT)).abs() < 0.06,
        "jumping off moving platform should preserve horizontal platform momentum: x={}",
        kcc.position().x
    );

    // 2. Rising & descending vertical elevator + rotating carousel (`ang_vel.y = PI/2 rad/s`).
    let mut carousel_world = PhysicsWorld::new();
    let carousel = carousel_world.add_body(
        RigidBody::kinematic(PhysicsShape::box_shape(Vec3::new(4.0, 0.25, 4.0)))
            .with_xyz(0.0, -0.25, 0.0)
            .with_velocity(Vec3::new(0.0, 1.0, 0.0))
            .with_angular_velocity(Vec3::new(0.0, PI * 0.5, 0.0)),
    );
    let mut rider =
        KinematicCharacterController::new(0.30, 0.50).with_feet_position(Vec3::new(2.0, 0.01, 0.0));

    // Ride for 1.0 second (60 frames): carousel rises +1.0m in Y and rotates +90° around +Y
    // (`+X = (2, 0)` rotates to `-Z = (0, -2)` in right-handed coordinates!).
    for _ in 0..60 {
        carousel_world.step(DT);
        let res = rider.move_and_slide(&carousel_world, DT, Vec3::ZERO);
        assert!(res.grounded);
        assert_eq!(rider.ground_body(), Some(carousel));
    }
    let feet = rider.feet_position();
    assert!(
        (feet.y - 1.0).abs() < 0.03,
        "rider must rise +1.0m with vertical elevator: feet={feet:?}"
    );
    assert!(
        feet.x.abs() < 0.08 && (feet.z - (-2.0)).abs() < 0.08,
        "rider at (2, 0) rotated 90° around +Y must follow arc to (0, -2): feet={feet:?}"
    );

    // 3. Deep initial overlap depenetration + bit-exact determinism.
    let run_depen = || {
        let mut w = PhysicsWorld::new();
        add_static_box(
            &mut w,
            Vec3::new(-5.0, -1.0, -5.0),
            Vec3::new(5.0, 0.0, 5.0),
        );
        add_static_box(&mut w, Vec3::new(-1.0, 0.0, -1.0), Vec3::new(0.0, 3.0, 5.0));
        // Embed capsule 0.22m into floor AND 0.20m into vertical wall!
        let mut c =
            KinematicCharacterController::new(0.35, 0.55).with_position(Vec3::new(0.15, 0.68, 0.0));
        let r = c.move_and_slide(&w, DT, Vec3::new(1.0, 0.0, 2.0));
        assert!(c.depenetrated());
        assert!(r.grounded);
        assert!(c.feet_position().y >= -0.005 && c.position().x >= 0.345);
        r.position
    };
    let p1 = run_depen();
    let p2 = run_depen();
    assert_eq!(
        p1.to_array().map(f32::to_bits),
        p2.to_array().map(f32::to_bits)
    );
}

fn build_3d_bench_scene(n: u32) -> PhysicsWorld {
    let mut world = PhysicsWorld::new();
    world.add_body(
        RigidBody::fixed(PhysicsShape::box_shape(Vec3::new(120.0, 0.5, 120.0)))
            .with_xyz(0.0, -0.5, 0.0),
    );
    let side = (n as f32).cbrt().ceil() as u32;
    let half = side as f32 * 0.5;
    for i in 0..n {
        let ix = i % side;
        let iz = (i / side) % side;
        let iy = i / (side * side);
        let x = (ix as f32 - half) * 2.4;
        let y = 1.2 + iy as f32 * 2.4;
        let z = (iz as f32 - half) * 2.4;
        let shape = match i % 3 {
            0 => PhysicsShape::sphere(0.3),
            1 => PhysicsShape::cube(0.28),
            _ => PhysicsShape::capsule(0.2, 0.25),
        };
        let a = i as f32 * 2.399_963;
        let mut body = RigidBody::dynamic(shape, 1.0)
            .with_xyz(x, y, z)
            .with_rotation(Quat::from_rotation_y(a * 0.3))
            .with_velocity(Vec3::new(a.cos() * 1.4, -0.4, a.sin() * 1.4));
        body.can_sleep = false;
        world.add_body(body);
    }
    world
}

fn build_sleeping_stacks_bench_scene(n: u32) -> PhysicsWorld {
    let mut world = PhysicsWorld::new();
    world.add_body(
        RigidBody::fixed(PhysicsShape::box_shape(Vec3::new(120.0, 0.5, 120.0)))
            .with_xyz(0.0, -0.5, 0.0),
    );
    let stacks = (n * 19 / 20) / 5;
    let active = n - stacks * 5;
    let grid = (stacks as f32).sqrt().ceil() as u32;
    let half = grid as f32 * 0.5;
    for s in 0..stacks {
        let gx = (s % grid) as f32 - half;
        let gz = (s / grid) as f32 - half;
        for tier in 0..5_u32 {
            let mut b = RigidBody::dynamic(PhysicsShape::cube(0.25), 1.0).with_xyz(
                gx * 2.5,
                0.25 + tier as f32 * 0.5,
                gz * 2.5,
            );
            b.sleeping = true;
            world.add_body(b);
        }
    }
    for i in 0..active {
        let a = i as f32 * 2.399_963;
        let mut b = RigidBody::dynamic(PhysicsShape::sphere(0.25), 1.0)
            .with_xyz(a.cos() * 8.0, 4.0 + (i % 5) as f32, a.sin() * 8.0)
            .with_velocity(Vec3::new(-a.sin() * 2.0, 0.0, a.cos() * 2.0));
        b.can_sleep = false;
        world.add_body(b);
    }
    world
}

fn measure_scene_us_per_step(mut build: impl FnMut() -> PhysicsWorld) -> (f64, f64) {
    let trials = 7_usize;
    let steps = 120_usize;
    let mut samples = Vec::with_capacity(trials);
    for _ in 0..trials {
        let mut world = build();
        world.step(DT);
        let t0 = std::time::Instant::now();
        for _ in 0..steps {
            world.step(DT);
        }
        samples.push(t0.elapsed().as_secs_f64() * 1e6 / steps as f64);
    }
    samples.sort_by(|a, b| a.total_cmp(b));
    let median = samples[trials / 2];
    let p90_idx = ((trials as f64 * 0.9).ceil() as usize)
        .saturating_sub(1)
        .min(trials - 1);
    (median, samples[p90_idx])
}

#[test]
#[ignore = "manual --release us/step benchmark"]
fn bench_wave31c_3d_broadphase_and_sleeping_stacks() {
    let (m500, p500) = measure_scene_us_per_step(|| build_3d_bench_scene(500));
    let (m1000, p1000) = measure_scene_us_per_step(|| build_3d_bench_scene(1_000));
    let (msleep, psleep) = measure_scene_us_per_step(|| build_sleeping_stacks_bench_scene(1_000));
    println!(
        "500-body 3D dynamic:              median {m500:7.2} us/step | p90 {p500:7.2} us/step"
    );
    println!(
        "1000-body 3D dynamic:             median {m1000:7.2} us/step | p90 {p1000:7.2} us/step"
    );
    println!(
        "1000-body 95% sleeping + 5% live: median {msleep:7.2} us/step | p90 {psleep:7.2} us/step"
    );
}
