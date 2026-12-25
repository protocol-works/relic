//! Where the two [`ContactRefresh`] settings must give the same physical behaviour. Reusing
//! contacts lets a contact go unseen for up to a centimetre of travel, so the settings can
//! differ for geometry thinner than that at low speed; these tests cover what must not differ.

use relic_core::math::hash;
use relic_physics::glam::{Quat, Vec3};
use relic_physics::{ContactRefresh, PhysicsShape, PhysicsWorld, RigidBody};

const FRAME: f32 = 1.0 / 60.0;
const MODES: [ContactRefresh; 2] = [ContactRefresh::MovedBodies, ContactRefresh::EverySubstep];

/// A world with a static slab whose top face is at `y = 0`.
fn world_with_slab(contact_refresh: ContactRefresh, thickness: f32) -> PhysicsWorld {
    let mut world = PhysicsWorld::new().with_contact_refresh(contact_refresh);
    world.add_body(
        RigidBody::fixed(PhysicsShape::box_shape(Vec3::new(
            10.0,
            thickness * 0.5,
            10.0,
        )))
        .with_xyz(0.0, -thickness * 0.5, 0.0)
        // Bouncy only for bodies that are bouncy themselves.
        .with_restitution(0.8)
        .with_friction(0.8),
    );
    world
}

#[test]
fn a_fast_falling_sphere_is_stopped_by_a_thin_slab_without_sinking_in() {
    // At 40 units/s the sphere covers 0.67 units per frame, more than its own size plus the
    // slab's thickness. Detecting contacts only once per frame would let it pass straight
    // through from most starting heights; it has to be caught within a substep of touching.
    for mode in MODES {
        for start in 0..8 {
            let mut world = world_with_slab(mode, 0.1);
            let sphere = world.add_body(
                RigidBody::dynamic(PhysicsShape::sphere(0.25), 1.0)
                    .with_xyz(0.0, 3.0 + 0.085 * start as f32, 0.0)
                    .with_restitution(0.0)
                    .with_velocity(Vec3::new(0.0, -40.0, 0.0)),
            );
            let mut lowest = f32::MAX;
            for _ in 0..120 {
                world.step(FRAME);
                lowest = lowest.min(world.body(sphere).expect("sphere").position.y);
            }
            let rest = world.body(sphere).expect("sphere").position.y;
            assert!(
                (rest - 0.25).abs() < 0.02,
                "{mode:?}, start {start}: came to rest at y = {rest}"
            );
            // It may sink by what it travels in one substep before the contact is seen, no more.
            let one_substep = 40.0 * FRAME / 4.0;
            assert!(
                lowest > 0.25 - one_substep - 0.01,
                "{mode:?}, start {start}: sank to y = {lowest}"
            );
        }
    }
}

#[test]
fn a_box_stack_settles_upright_and_still_under_both_settings() {
    for mode in MODES {
        let mut world = world_with_slab(mode, 1.0);
        let boxes: Vec<_> = (0..5)
            .map(|i| {
                world.add_body(
                    RigidBody::dynamic(PhysicsShape::cube(0.5), 1.0)
                        .with_xyz(0.0, 0.52 + i as f32 * 1.03, 0.0)
                        .with_restitution(0.0)
                        .with_friction(0.8),
                )
            })
            .collect();
        for _ in 0..180 {
            world.step(FRAME);
        }
        for (i, id) in boxes.iter().enumerate() {
            let body = world.body(*id).expect("stacked box");
            let expected_y = 0.5 + i as f32;
            assert!(
                (body.position.y - expected_y).abs() <= 0.05,
                "{mode:?}: box {i} settled at y = {}",
                body.position.y
            );
            assert!(
                body.position.x.abs() < 0.03 && body.position.z.abs() < 0.03,
                "{mode:?}: box {i} drifted to {:?}",
                body.position
            );
            assert!(
                (body.rotation * Vec3::Y).y > 0.995,
                "{mode:?}: box {i} tilted"
            );
            assert!(
                body.linear_velocity.length() < 0.05,
                "{mode:?}: box {i} still moving at {:?}",
                body.linear_velocity
            );
        }
    }
}

#[test]
fn friction_and_restitution_act_the_same_under_both_settings() {
    // A sliding box's stopping distance and a bouncing ball's rebound height depend on contacts
    // being solved every substep. Reusing them within a step must not change either.
    let outcome = |mode: ContactRefresh| {
        let mut world = world_with_slab(mode, 1.0);
        let slider = world.add_body(
            RigidBody::dynamic(PhysicsShape::cube(0.5), 1.0)
                .with_xyz(-5.0, 0.5, 0.0)
                .with_friction(0.5)
                .with_restitution(0.0)
                .with_velocity(Vec3::new(4.0, 0.0, 0.0)),
        );
        let ball = world.add_body(
            RigidBody::dynamic(PhysicsShape::sphere(0.25), 1.0)
                .with_xyz(5.0, 2.25, 0.0)
                .with_restitution(0.8),
        );
        let (mut bounced, mut rebound) = (false, 0.0_f32);
        for _ in 0..240 {
            world.step(FRAME);
            let ball = world.body(ball).expect("ball");
            bounced |= ball.linear_velocity.y > 0.0;
            if bounced {
                rebound = rebound.max(ball.position.y - 0.25);
            }
        }
        let slid = world.body(slider).expect("slider").position.x + 5.0;
        (slid, rebound)
    };

    let (slid_moved, rebound_moved) = outcome(ContactRefresh::MovedBodies);
    let (slid_every, rebound_every) = outcome(ContactRefresh::EverySubstep);
    assert!(
        slid_every > 0.5,
        "the box slides before stopping: {slid_every}"
    );
    assert!(rebound_every > 0.2, "the ball bounces: {rebound_every}");
    assert!(
        (slid_moved - slid_every).abs() < 0.02,
        "stopping distance {slid_moved} against {slid_every}"
    );
    assert!(
        (rebound_moved - rebound_every).abs() < 0.02,
        "rebound height {rebound_moved} against {rebound_every}"
    );
}

/// Where a sphere of `radius` ends up, and the deepest it got into the slab on the way, when it
/// approaches at `speed`. One entry per starting height, spread so that every phase of the
/// approach against the step boundaries is covered.
fn sphere_meets_slab(
    mode: ContactRefresh,
    radius: f32,
    slab_thickness: f32,
    speed: f32,
    gravity: Vec3,
) -> Vec<(f32, f32)> {
    (0..36)
        .map(|start| {
            let mut world = world_with_slab(mode, slab_thickness).with_gravity(gravity);
            let sphere = world.add_body(
                RigidBody::dynamic(PhysicsShape::sphere(radius), 1.0)
                    .with_xyz(0.0, radius + 0.2 + 0.001 * start as f32, 0.0)
                    .with_restitution(0.0)
                    .with_velocity(Vec3::new(0.0, -speed, 0.0)),
            );
            let mut deepest = 0.0_f32;
            for _ in 0..60 {
                world.step(FRAME);
                let y = world.body(sphere).expect("sphere").position.y;
                deepest = deepest.max(radius - y);
            }
            (world.body(sphere).expect("sphere").position.y, deepest)
        })
        .collect()
}

#[test]
fn a_small_sphere_near_the_refresh_speed_meets_a_thin_slab_as_with_detection_every_substep() {
    // A 10 mm sphere at 2.16 units/s covers 9 mm per substep: just under the refresh distance.
    // Refreshing only after that distance has been covered would sample its contacts every
    // 18 mm and let it through an 8 mm slab from starting heights where detecting every
    // substep stops it. Each run must end on the same side of the slab under both settings.
    let moved = sphere_meets_slab(ContactRefresh::MovedBodies, 0.005, 0.008, 2.16, Vec3::ZERO);
    let every = sphere_meets_slab(ContactRefresh::EverySubstep, 0.005, 0.008, 2.16, Vec3::ZERO);
    let stopped = every.iter().filter(|(rest, _)| *rest > 0.0).count();
    assert!(
        stopped > 10,
        "the slab stops the sphere in some runs: {stopped}"
    );
    for (start, (moved, every)) in moved.iter().zip(&every).enumerate() {
        assert_eq!(
            moved.0 > 0.0,
            every.0 > 0.0,
            "start {start}: ended at y = {} against {}",
            moved.0,
            every.0
        );
    }
}

#[test]
fn bodies_below_the_refresh_speed_sink_no_deeper_than_with_detection_every_substep() {
    // Speeds just under and just over the one at which a body is refreshed every substep.
    let gravity = Vec3::new(0.0, -9.81, 0.0);
    let deepest = |mode, speed| {
        sphere_meets_slab(mode, 0.25, 1.0, speed, gravity)
            .iter()
            .fold(0.0_f32, |deepest, (_, sink)| deepest.max(*sink))
    };
    for speed in [1.0, 2.0, 2.3, 2.5] {
        let moved = deepest(ContactRefresh::MovedBodies, speed);
        let every = deepest(ContactRefresh::EverySubstep, speed);
        assert!(
            moved <= every + 0.002,
            "at {speed} units/s it sank {moved} against {every}"
        );
    }
}

/// A small pile of mixed shapes dropped off-centre onto a floor, with one fast spinning box.
fn tumbling_pile(mode: ContactRefresh) -> PhysicsWorld {
    let mut world = world_with_slab(mode, 1.0);
    for i in 0..12 {
        let offset = i as f32;
        let shape = match i % 3 {
            0 => PhysicsShape::cube(0.3),
            1 => PhysicsShape::sphere(0.3),
            _ => PhysicsShape::capsule(0.2, 0.3),
        };
        world.add_body(
            RigidBody::dynamic(shape, 1.0)
                .with_xyz(
                    0.17 * (offset - 6.0),
                    0.6 + 0.7 * offset,
                    0.11 * ((i * 5) % 7) as f32,
                )
                .with_angular_velocity(Vec3::new(0.3 * offset, 1.0, -0.2 * offset)),
        );
    }
    world
}

/// Every body's position, rotation and velocities as raw bits.
fn state_bits(world: &PhysicsWorld) -> Vec<u32> {
    world
        .bodies()
        .flat_map(|(_, body)| {
            let mut bits = Vec::with_capacity(13);
            bits.extend(body.position.to_array().map(f32::to_bits));
            bits.extend(body.rotation.to_array().map(f32::to_bits));
            bits.extend(body.linear_velocity.to_array().map(f32::to_bits));
            bits.extend(body.angular_velocity.to_array().map(f32::to_bits));
            bits
        })
        .collect()
}

#[test]
fn both_settings_are_deterministic_and_a_cloned_world_continues_identically() {
    // Reused contacts live in scratch storage that a clone does not copy. A step never depends
    // on what an earlier step left there, so a clone taken mid-simulation must stay in step.
    for mode in MODES {
        let mut first = tumbling_pile(mode);
        let mut second = tumbling_pile(mode);
        for _ in 0..90 {
            first.step(FRAME);
            second.step(FRAME);
        }
        assert_eq!(
            state_bits(&first),
            state_bits(&second),
            "{mode:?}: two runs"
        );

        let mut clone = first.clone();
        for _ in 0..90 {
            first.step(FRAME);
            clone.step(FRAME);
        }
        assert_eq!(state_bits(&first), state_bits(&clone), "{mode:?}: clone");
    }
}

#[test]
fn a_ball_resting_on_a_triangle_mesh_keeps_its_contact_while_another_body_moves() {
    // The ball's pair with the mesh floor is reused while a fast slider forces partial passes
    // in every substep. Losing the reused contact for even a substep would let the ball sink.
    use relic_core::BoxGeometry;
    use std::sync::Arc;

    for mode in MODES {
        let mut world = PhysicsWorld::new().with_contact_refresh(mode);
        let mesh = Arc::new(BoxGeometry::new(20.0, 1.0, 20.0).to_mesh_data());
        world.add_body(RigidBody::fixed(PhysicsShape::trimesh(mesh)).with_xyz(0.0, -0.5, 0.0));
        let ball = world.add_body(
            RigidBody::dynamic(PhysicsShape::sphere(0.25), 1.0)
                .with_xyz(0.0, 0.25, 0.0)
                .with_restitution(0.0),
        );
        world.add_body(
            RigidBody::dynamic(PhysicsShape::cube(0.25), 1.0)
                .with_xyz(-8.0, 0.25, 4.0)
                .with_friction(0.0)
                .with_velocity(Vec3::new(6.0, 0.0, 0.0)),
        );
        for frame in 0..60 {
            world.step(FRAME);
            let y = world.body(ball).expect("ball").position.y;
            assert!(
                (y - 0.25).abs() < 0.01,
                "{mode:?}, frame {frame}: ball at y = {y}"
            );
        }
    }
}

#[test]
fn a_body_removed_in_flight_leaves_nothing_behind() {
    // A clone starts without the internal state of earlier steps. It carries on like the original
    // only if none of that state still speaks of the removed body.
    for seed in 5..8 {
        let mut world = world_with_slab(ContactRefresh::MovedBodies, 1.0);
        let r = |i, k| hash(seed, i * 16 + k);
        let boxes: Vec<_> = (0..10)
            .map(|i| {
                let half = Vec3::new(r(i, 0), r(i, 1), r(i, 2)) * 0.3 + Vec3::splat(0.1);
                world.add_body(
                    RigidBody::dynamic(PhysicsShape::box_shape(half), 0.5 + r(i, 3))
                        .with_xyz(1.2 * r(i, 4), 0.4 + 2.0 * r(i, 5), 1.2 * r(i, 6))
                        .with_rotation(Quat::from_rotation_x(6.0 * r(i, 7))),
                )
            })
            .collect();
        for _ in 0..150 {
            world.step(FRAME);
        }
        let bullet = world.add_body(
            RigidBody::dynamic(PhysicsShape::sphere(0.2), 1.0)
                .with_xyz(0.0, 30.0, 9.0)
                .with_velocity(Vec3::new(0.0, 0.0, 12.0)),
        );
        world.step(FRAME);
        world.remove_body(bullet);
        for &id in boxes.iter().step_by(3) {
            let body = world.body_mut(id).expect("body");
            body.apply_impulse(Vec3::new(0.3, 0.4, 0.2));
        }
        let mut copy = world.clone();
        for frame in 0..60 {
            world.step(FRAME);
            copy.step(FRAME);
            let when = format!("pile {seed}, frame {frame}");
            for ((id, a), (_, b)) in world.bodies().zip(copy.bodies()) {
                assert_eq!(a.position, b.position, "{when}, {id:?}");
                assert_eq!(a.rotation, b.rotation, "{when}, {id:?}");
            }
            assert_eq!(
                world.contact_manifolds(),
                copy.contact_manifolds(),
                "{when}"
            );
        }
    }
}
