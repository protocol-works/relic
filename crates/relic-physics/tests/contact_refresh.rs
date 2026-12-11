//! Both [`ContactRefresh`] settings must give the same physical behaviour: reusing contacts
//! within a step is an optimization, not a looser simulation.

use relic_physics::glam::Vec3;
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
