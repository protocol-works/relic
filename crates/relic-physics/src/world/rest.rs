//! What [`PhysicsWorld::step`] does when nothing in the world can move, and how poses reach a
//! [`Scene`].

use std::sync::atomic::Ordering;

use glam::Quat;
#[cfg(test)]
use glam::Vec3;
use relic_core::Scene;

use super::PhysicsWorld;
use crate::body::{BodyType, normalize_quat_safe};

#[inline]
fn quat_bits(q: Quat) -> [u32; 4] {
    q.to_array().map(f32::to_bits)
}

#[cfg(test)]
#[inline]
fn vec3_bits(v: Vec3) -> [u32; 3] {
    v.to_array().map(f32::to_bits)
}

impl PhysicsWorld {
    /// Whether no body can move or push another: every dynamic body sleeps and none is kinematic.
    pub(super) fn is_at_rest(&self) -> bool {
        #[cfg(test)]
        if self.scratch.always_simulate {
            return false;
        }
        self.slots
            .iter()
            .filter_map(|entry| entry.slot.as_ref())
            .all(|slot| match slot.body.body_type {
                BodyType::Dynamic => slot.body.sleeping,
                BodyType::Kinematic => false,
                BodyType::Static => true,
            })
    }

    /// Leaves a world that [`Self::is_at_rest`] exactly as `substeps` full substeps would: without
    /// contacts, with the impulses of sleeping pairs still cached for when they wake, and with the
    /// same orientations. Returns whether another such step would change nothing.
    pub(super) fn step_at_rest(&mut self, substeps: u32) -> bool {
        self.manifolds.clear();
        self.scratch.pair_spans.clear();
        self.scratch.contact_pairs.clear();
        let mut settled = true;
        let mut changed_any = false;
        for (i, entry) in self.slots.iter_mut().enumerate() {
            let Some(slot) = &mut entry.slot else {
                continue;
            };
            // A body stopped in flight no longer travels. The entry outlives the body, so it must
            // not keep the old distance if the body is removed next.
            if let Some(expected) = self.scratch.expected_travel.get_mut(i) {
                *expected = 0.0;
            }
            // Every substep normalizes every orientation. That usually changes nothing after the
            // first time, but it may still move the last bit.
            let mut normal = false;
            for _ in 0..substeps {
                let normalized = normalize_quat_safe(slot.body.rotation);
                if quat_bits(normalized) == quat_bits(slot.body.rotation) {
                    normal = true;
                    break;
                }
                slot.body.rotation = normalized;
                changed_any = true;
            }
            settled &= normal;
            // Bounds of a body that was edited in its sleep, for the queries that follow.
            slot.world_aabb();
        }
        if changed_any {
            *self.scratch.sync_clean.get_mut() = false;
        }
        settled
    }

    /// Synchronizes `transform.position` and `transform.rotation` in `scene` for every live
    /// [`crate::RigidBody`] whose [`crate::RigidBody::scene_node`] is `Some(node_id)`.
    ///
    /// Nodes that already hold their body's exact pose are left untouched, so bodies at rest do
    /// not invalidate the scene's cached world matrices or visibility.
    pub fn sync_to_scene(&self, scene: &mut Scene) {
        let scene_id = scene.id();
        let cur_stamp = scene.graph().placement_stamp();
        let can_fast_sync = self.scratch.sync_clean.load(Ordering::Relaxed)
            && self.scratch.synced_scene_id.load(Ordering::Relaxed) == scene_id
            && self.scratch.synced_placement_stamp.load(Ordering::Relaxed) == cur_stamp;

        if can_fast_sync {
            if self.scratch.sync_consumed.load(Ordering::Relaxed) {
                return;
            }
            for &slot_idx in &self.scratch.step_synced_slots {
                if let Some(entry) = self.slots.get(slot_idx as usize)
                    && let Some(slot) = &entry.slot
                    && let Some(node_id) = slot.body.scene_node
                {
                    scene.set_pose_if_changed(node_id, slot.body.position, slot.body.rotation);
                }
            }
        } else {
            for body in self
                .slots
                .iter()
                .filter_map(|entry| entry.slot.as_ref().map(|slot| &slot.body))
            {
                if let Some(node_id) = body.scene_node {
                    scene.set_pose_if_changed(node_id, body.position, body.rotation);
                }
            }
            self.scratch.sync_clean.store(true, Ordering::Relaxed);
            self.scratch
                .synced_scene_id
                .store(scene_id, Ordering::Relaxed);
        }
        self.scratch.sync_consumed.store(true, Ordering::Relaxed);
        self.scratch
            .synced_placement_stamp
            .store(scene.graph().placement_stamp(), Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use glam::{Quat, Vec3};
    use relic_core::{BoxGeometry, Mesh, Ray, Scene, StandardMaterial};

    use super::{quat_bits, vec3_bits};
    use crate::{
        BodyType, DistanceJoint, HingeJoint, JointId, PhysicsShape, PhysicsWorld, RigidBody,
        RigidBodyId,
    };

    const FRAME: f32 = 1.0 / 60.0;

    /// Two small stacks, a jointed pair and a loose box on a floor, stepped until all sleep.
    fn sleeping_world(always_simulate: bool) -> (PhysicsWorld, Vec<RigidBodyId>) {
        let mut world = PhysicsWorld::new();
        world.scratch.always_simulate = always_simulate;
        world.add_body(
            RigidBody::fixed(PhysicsShape::box_shape(Vec3::new(20.0, 0.5, 20.0)))
                .with_xyz(0.0, -0.5, 0.0)
                .with_rotation(Quat::from_rotation_y(0.3)),
        );
        let mut ids = Vec::new();
        for i in 0..9_u32 {
            let x = (i / 3) as f32 * 1.2;
            let y = 0.26 + 0.51 * (i % 3) as f32;
            ids.push(
                world.add_body(
                    RigidBody::dynamic(PhysicsShape::cube(0.25), 1.0)
                        .with_xyz(x, y, 0.1 * (i % 2) as f32)
                        .with_rotation(Quat::from_rotation_y(0.7 * i as f32))
                        .with_friction(0.7),
                ),
            );
        }
        world.add_distance_joint(DistanceJoint::rope(
            ids[2],
            Vec3::ZERO,
            ids[5],
            Vec3::ZERO,
            2.0,
        ));
        world.add_hinge_joint(HingeJoint::new(
            ids[6],
            Vec3::new(0.0, 0.25, 0.0),
            Vec3::Y,
            ids[7],
            Vec3::new(0.0, -0.26, 0.0),
            Vec3::Y,
        ));
        for _ in 0..600 {
            world.step(FRAME);
        }
        assert!(ids.iter().all(|&id| world.body(id).expect("body").sleeping));
        (world, ids)
    }

    fn assert_same_bodies(a: &PhysicsWorld, b: &PhysicsWorld, when: &str) {
        for ((id, ba), (_, bb)) in a.bodies().zip(b.bodies()) {
            assert_eq!(
                vec3_bits(ba.position),
                vec3_bits(bb.position),
                "{when} {id:?}"
            );
            assert_eq!(
                quat_bits(ba.rotation),
                quat_bits(bb.rotation),
                "{when} {id:?}"
            );
            assert_eq!(
                vec3_bits(ba.linear_velocity),
                vec3_bits(bb.linear_velocity),
                "{when} {id:?}"
            );
            assert_eq!(
                vec3_bits(ba.angular_velocity),
                vec3_bits(bb.angular_velocity),
                "{when} {id:?}"
            );
            assert_eq!(ba.sleeping, bb.sleeping, "{when} {id:?}");
            assert_eq!(ba.force_accum, bb.force_accum, "{when} {id:?}");
        }
        assert_eq!(a.contact_manifolds(), b.contact_manifolds(), "{when}");
    }

    #[test]
    fn a_rested_world_wakes_into_the_same_motion_as_one_that_never_skipped_a_step() {
        let (mut skipping, ids) = sleeping_world(false);
        let (mut full, _) = sleeping_world(true);
        assert_same_bodies(&skipping, &full, "asleep");
        // A turned sleeper and an unnormalized orientation are part of what a step cleans up.
        for world in [&mut skipping, &mut full] {
            let body = world.body_mut(ids[8]).expect("body");
            body.rotation = Quat::from_xyzw(0.1, 0.7, -0.2, 1.3);
            body.force_accum = Vec3::X;
        }
        for i in 0..200 {
            let dt = if i % 3 == 0 { FRAME } else { 1.0 / 144.0 };
            assert_eq!(skipping.step(dt), full.step(dt));
        }
        assert_same_bodies(&skipping, &full, "after a long rest");
        assert!(skipping.contact_manifolds().is_empty());

        for world in [&mut skipping, &mut full] {
            world
                .body_mut(ids[1])
                .expect("body")
                .apply_impulse(Vec3::new(2.0, 1.0, 0.3));
        }
        for i in 0..240 {
            skipping.step(FRAME);
            full.step(FRAME);
            assert_same_bodies(&skipping, &full, &format!("woken, step {i}"));
        }
    }

    #[test]
    fn every_way_to_touch_a_body_ends_the_rest() {
        let (rested, ids) = sleeping_world(false);
        let touched = |touch: &dyn Fn(&mut PhysicsWorld)| {
            let mut world = rested.clone();
            for _ in 0..3 {
                world.step(FRAME);
            }
            assert!(world.settled);
            let mut full = world.clone();
            full.scratch.always_simulate = true;
            for world in [&mut world, &mut full] {
                touch(world);
                assert!(!world.settled);
            }
            for i in 0..90 {
                world.step(FRAME);
                full.step(FRAME);
                assert_same_bodies(&world, &full, &format!("step {i}"));
            }
            assert!(world.bodies().zip(rested.bodies()).any(|(a, b)| {
                a.0 != b.0 || a.1.position != b.1.position || a.1.rotation != b.1.rotation
            }));
        };
        touched(&|world| {
            world
                .body_mut(ids[0])
                .expect("body")
                .apply_force(Vec3::X * 90.0)
        });
        touched(&|world| {
            for (_, body) in world.bodies_mut() {
                body.apply_impulse(Vec3::Z);
            }
        });
        touched(&|world| {
            world.remove_body(ids[0]);
        });
        touched(&|world| {
            let ball = RigidBody::dynamic(PhysicsShape::sphere(0.2), 1.0);
            world.add_body(ball.with_xyz(0.0, 2.5, 0.0));
        });
        touched(&|world| {
            world.add_distance_joint(DistanceJoint::rod(
                ids[0],
                Vec3::ZERO,
                ids[3],
                Vec3::ZERO,
                0.9,
            ));
        });
        touched(&|world| {
            // The hinge between boxes of the third stack, which holds them a centimetre apart.
            assert!(world.remove_joint(JointId::from_parts(1, 0)));
        });
    }

    #[test]
    fn a_body_stopped_in_flight_and_removed_at_rest_leaves_no_trace() {
        let random = relic_core::math::hash;
        for seed in 0..6 {
            let run = |always_simulate: bool| {
                let mut world = PhysicsWorld::new();
                world.scratch.always_simulate = always_simulate;
                world.add_body(
                    RigidBody::fixed(PhysicsShape::box_shape(Vec3::new(20.0, 0.5, 20.0)))
                        .with_xyz(0.0, -0.5, 0.0),
                );
                let ids: Vec<_> = (0..14)
                    .map(|i| {
                        let r = |k| random(seed, i * 16 + k);
                        let half = Vec3::new(r(0), r(1), r(2)) * 0.3 + Vec3::splat(0.1);
                        world.add_body(
                            RigidBody::dynamic(PhysicsShape::box_shape(half), 0.5 + r(3))
                                .with_xyz(1.2 * r(4), 0.4 + 2.0 * r(5), 1.2 * r(6))
                                .with_rotation(Quat::from_rotation_x(6.0 * r(7))),
                        )
                    })
                    .collect();
                for _ in 0..200 {
                    world.step(FRAME);
                }
                let bullet = world.add_body(
                    RigidBody::dynamic(PhysicsShape::sphere(0.2), 1.0)
                        .with_xyz(0.0, 30.0, 9.0)
                        .with_velocity(Vec3::new(0.0, 0.0, 12.0)),
                );
                world.step(FRAME);
                for (_, body) in world.bodies_mut() {
                    body.sleeping = body.body_type == BodyType::Dynamic;
                }
                world.step(FRAME);
                world.remove_body(bullet);
                for &id in ids.iter().step_by(3) {
                    let body = world.body_mut(id).expect("body");
                    body.apply_impulse(Vec3::new(0.3, 0.4, 0.2));
                }
                world
            };
            let (mut skipping, mut full) = (run(false), run(true));
            for i in 0..60 {
                skipping.step(FRAME);
                full.step(FRAME);
                assert_same_bodies(&skipping, &full, &format!("pile {seed}, step {i}"));
            }
        }
    }

    #[test]
    fn a_kinematic_body_still_reaches_a_sleeping_pile() {
        let (mut world, ids) = sleeping_world(false);
        world.add_body(
            RigidBody::kinematic(PhysicsShape::sphere(0.3))
                .with_xyz(-3.0, 0.4, 0.0)
                .with_velocity(Vec3::new(2.0, 0.0, 0.0)),
        );
        for _ in 0..120 {
            world.step(FRAME);
        }
        assert!(!world.body(ids[0]).expect("body").sleeping);
    }

    #[test]
    fn syncing_a_sleeping_world_leaves_the_scene_untouched() {
        let (mut world, ids) = sleeping_world(false);
        let mut scene = Scene::new();
        let mut nodes = Vec::new();
        for &id in &ids {
            let geometry = BoxGeometry::new(0.5, 0.5, 0.5);
            let node = scene.add_mesh(Mesh::new(
                geometry.to_mesh_data().into(),
                StandardMaterial::default(),
            ));
            world.body_mut(id).expect("body").scene_node = Some(node);
            nodes.push(node);
        }
        let ray = Ray::new(Vec3::new(0.0, 5.0, 0.0), Vec3::NEG_Y);
        let pick = |scene: &Scene| {
            assert!(scene.pick(&ray).is_some());
        };
        world.step(FRAME);
        world.sync_to_scene(&mut scene);
        pick(&scene);
        // The debug text covers the graph's version, its dirty lists and the pick hierarchy.
        let before = format!("{scene:?}");
        for _ in 0..3 {
            world.step(FRAME);
            world.sync_to_scene(&mut scene);
            pick(&scene);
        }
        assert!(before == format!("{scene:?}"), "a resting world touched it");

        // A node moved by hand is put back, and only that one changes.
        let moved = nodes[4];
        scene.transform_mut(moved).expect("node").position.x += 3.0;
        world.sync_to_scene(&mut scene);
        for (&node, &id) in nodes.iter().zip(&ids) {
            let transform = scene.graph().node(node).expect("node").transform;
            let body = world.body(id).expect("body");
            assert_eq!(transform.position, body.position);
            assert_eq!(transform.rotation, body.rotation);
        }
        assert!(before != format!("{scene:?}"));
    }
}
