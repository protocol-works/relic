//! Collision detection for [`PhysicsWorld::step`]: the broadphase and narrowphase pass over every
//! candidate pair, and the cheaper pass that re-detects only the pairs of bodies that have moved.

use glam::Vec3;

use super::{ContactRefresh, PhysicsWorld};
use crate::body::{BodyType, PhysicsShape, RigidBodyId, normalize_quat_safe};
use crate::broadphase::MovedBroadphaseFilter;
use crate::collide::{ShapeQueryRef, collide_shapes_prenormalized_into};
use crate::solver::POSITION_SLOP;

/// How far any point of a body may travel within a step before [`ContactRefresh::MovedBodies`]
/// detects that body's contacts again. A body is refreshed before the substep that would take
/// it past this distance, so a contact that begins mid-step goes unseen for at most this much
/// travel plus one substep's worth. The prediction uses the velocity before the solver runs, so
/// an impulse in that substep can add to it.
pub(super) const CONTACT_REFRESH_TRAVEL: f32 = 2.0 * POSITION_SLOP;

/// The manifolds one candidate pair produced: `manifolds[start..end]`.
#[derive(Clone, Copy, Debug)]
pub(super) struct PairSpan {
    key: u64,
    start: u32,
    end: u32,
}

/// Orders pairs the way the broadphase emits them.
#[inline]
fn pair_key(a: RigidBodyId, b: RigidBodyId) -> u64 {
    (u64::from(a.raw()) << 32) | u64::from(b.raw())
}

/// Which pairs a detection pass runs the narrowphase on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum DetectScope {
    /// Every candidate pair.
    AllPairs,
    /// Only pairs with a body that the coming substep would take more than
    /// [`CONTACT_REFRESH_TRAVEL`] from where its contacts were last detected; the other pairs
    /// keep the manifolds they have.
    MovedBodies,
}

impl super::PhysicsScratch {
    #[inline]
    fn manifolds_clear_prep(&mut self, scope: DetectScope) {
        if scope == DetectScope::AllPairs {
            for &slot_idx in &self.active_non_static_slots {
                self.travel[slot_idx as usize] = 0.0;
            }
        }
    }
}

impl PhysicsWorld {
    /// Whether body slot `index` is due for its contacts to be detected again: what it has
    /// travelled since they were, plus what the coming substep will add, passes the limit.
    #[inline]
    fn needs_contact_refresh(travel: &[f32], expected_travel: &[f32], index: usize) -> bool {
        let travelled = travel.get(index).copied().unwrap_or(0.0);
        let expected = expected_travel.get(index).copied().unwrap_or(0.0);
        travelled + expected > CONTACT_REFRESH_TRAVEL
    }

    /// Whether this substep needs a [`DetectScope::MovedBodies`] pass.
    pub(super) fn any_body_needs_contact_refresh(&self) -> bool {
        self.contact_refresh == ContactRefresh::MovedBodies
            && self
                .scratch
                .active_non_static_slots
                .iter()
                .any(|&slot_idx| {
                    Self::needs_contact_refresh(
                        &self.scratch.travel,
                        &self.scratch.expected_travel,
                        slot_idx as usize,
                    )
                })
    }

    /// Adds `distance` to how far body slot `index` has travelled since its contacts were last
    /// detected.
    #[inline]
    pub(super) fn add_travel(travel: &mut [f32], index: usize, distance: f32) {
        if let Some(total) = travel.get_mut(index) {
            *total += distance;
        }
    }

    /// Runs the broadphase, then the narrowphase on the pairs `scope` selects, replacing
    /// `self.manifolds` and the contact and joint pair lists the wake and sleep passes read.
    pub(super) fn detect_contacts(&mut self, scope: DetectScope, active_rots_normalized: bool) {
        self.scratch.manifolds_clear_prep(scope);
        let is_moved_scope = scope == DetectScope::MovedBodies;
        if is_moved_scope {
            for &slot_idx in &self.scratch.active_non_static_slots {
                let i = slot_idx as usize;
                self.scratch.body_moved[i] = Self::needs_contact_refresh(
                    &self.scratch.travel,
                    &self.scratch.expected_travel,
                    i,
                );
            }
        }

        // Incremental DynamicBvh + SAH StaticBvh broadphase: iterates only active (awake dynamic
        // and kinematic) slots; sleeping dynamic bodies remain untouched in place in `dynamic_tree`.
        let slots = &mut self.slots;
        let norm_rots = &mut self.scratch.norm_rots;
        let bound_radius = &mut self.scratch.bound_radius;
        let active_slots = &self.scratch.active_non_static_slots;
        let substep_dt = self.scratch.current_substep_dt;
        let moved_filter = is_moved_scope.then_some(MovedBroadphaseFilter {
            moved_mask: self.scratch.body_moved.as_slice(),
            prev_contacts: self.scratch.contact_pairs.as_slice(),
        });

        self.scratch.bvh_broadphase.update_and_generate_pairs(
            active_slots,
            |slot_idx, was_cached_sleeping| {
                let i = slot_idx as usize;
                let entry = &mut slots[i];
                let slot = entry.slot.as_mut()?;
                let id = RigidBodyId::from_parts(slot_idx, entry.generation);
                let body_type = slot.body.body_type;
                let sleeping = slot.body.sleeping;

                if was_cached_sleeping
                    && body_type == BodyType::Dynamic
                    && sleeping
                    && let Some(cached_aabb) = slot.cached_unpadded_aabb()
                {
                    return Some((id, body_type, true, cached_aabb, Vec3::ZERO, false));
                }

                let nr = if active_rots_normalized {
                    slot.body.rotation
                } else {
                    normalize_quat_safe(slot.body.rotation)
                };
                norm_rots[i] = nr;
                let aabb = slot.world_aabb_prenorm(nr);
                bound_radius[i] = match slot.body.shape {
                    PhysicsShape::Sphere { radius } => radius.abs() * 1.732_050_8,
                    _ => {
                        let pos = slot.body.position;
                        (aabb.max - pos).abs().max((pos - aabb.min).abs()).length()
                    }
                };
                let disp = if body_type == BodyType::Dynamic && sleeping {
                    Vec3::ZERO
                } else {
                    slot.body.linear_velocity * (substep_dt * 6.0)
                };
                Some((id, body_type, sleeping, aabb, disp, true))
            },
            moved_filter,
            &mut self.scratch.candidate_pairs,
        );

        if !self.scratch.joint_pairs_cached {
            self.scratch.disabled_joint_pairs.clear();
            self.scratch.joint_pairs.clear();
            if self.live_joints > 0 {
                for j in self.joints.iter().filter_map(|e| e.joint.as_ref()) {
                    let (ja, jb) = j.bodies();
                    self.scratch.joint_pairs.push((ja, jb));
                    if j.disables_collision() {
                        let pair = if ja < jb { (ja, jb) } else { (jb, ja) };
                        self.scratch.disabled_joint_pairs.push(pair);
                    }
                }
                if self.scratch.disabled_joint_pairs.len() > 1 {
                    self.scratch.disabled_joint_pairs.sort_unstable();
                    self.scratch.disabled_joint_pairs.dedup();
                }
            }
            self.scratch.joint_pairs_cached = true;
        }

        // Narrowphase. The previous pass's manifolds stay readable so unmoved pairs can keep
        // theirs; both passes list pairs in the same order, so one cursor finds them.
        std::mem::swap(&mut self.manifolds, &mut self.scratch.prev_manifolds);
        std::mem::swap(
            &mut self.scratch.pair_spans,
            &mut self.scratch.prev_pair_spans,
        );
        self.manifolds.clear();
        self.scratch.pair_spans.clear();
        let mut prev_cursor = 0_usize;
        let mut disabled_cursor = 0_usize;

        let has_disabled_joints = !self.scratch.disabled_joint_pairs.is_empty();
        for idx in 0..self.scratch.candidate_pairs.len() {
            let (id_a, id_b) = self.scratch.candidate_pairs[idx];
            if has_disabled_joints {
                let pair = (id_a, id_b);
                while self
                    .scratch
                    .disabled_joint_pairs
                    .get(disabled_cursor)
                    .is_some_and(|&dp| dp < pair)
                {
                    disabled_cursor += 1;
                }
                if self.scratch.disabled_joint_pairs.get(disabled_cursor) == Some(&pair) {
                    continue;
                }
            }
            let key = pair_key(id_a, id_b);
            let start = self.manifolds.len();

            if is_moved_scope
                && !self.scratch.body_moved[id_a.index()]
                && !self.scratch.body_moved[id_b.index()]
            {
                while self
                    .scratch
                    .prev_pair_spans
                    .get(prev_cursor)
                    .is_some_and(|span| span.key < key)
                {
                    prev_cursor += 1;
                }
                if let Some(span) = self.scratch.prev_pair_spans.get(prev_cursor)
                    && span.key == key
                    && let Some(kept) = self
                        .scratch
                        .prev_manifolds
                        .get(span.start as usize..span.end as usize)
                {
                    self.manifolds.extend_from_slice(kept);
                }
            } else {
                let (Some(sa), Some(sb)) = (
                    self.slots
                        .get(id_a.index())
                        .filter(|e| e.generation == id_a.generation())
                        .and_then(|e| e.slot.as_ref()),
                    self.slots
                        .get(id_b.index())
                        .filter(|e| e.generation == id_b.generation())
                        .and_then(|e| e.slot.as_ref()),
                ) else {
                    continue;
                };
                #[cfg(test)]
                {
                    self.scratch.narrowphase_pairs += 1;
                }
                collide_shapes_prenormalized_into(
                    ShapeQueryRef {
                        id: id_a,
                        shape: &sa.body.shape,
                        pos: sa.body.position,
                        rot: self.scratch.norm_rots[id_a.index()],
                        bvh: sa.valid_cached_bvh(),
                        world_aabb: sa.cached_unpadded_aabb(),
                    },
                    ShapeQueryRef {
                        id: id_b,
                        shape: &sb.body.shape,
                        pos: sb.body.position,
                        rot: self.scratch.norm_rots[id_b.index()],
                        bvh: sb.valid_cached_bvh(),
                        world_aabb: sb.cached_unpadded_aabb(),
                    },
                    &mut self.manifolds,
                    &mut self.scratch.tri_scratch,
                );
            }

            if self.manifolds.len() > start {
                self.scratch.pair_spans.push(PairSpan {
                    key,
                    start: start as u32,
                    end: self.manifolds.len() as u32,
                });
            }
        }

        // Every pair of a moved body was just detected, so its travel starts over.
        if is_moved_scope {
            for &slot_idx in &self.scratch.active_non_static_slots {
                let i = slot_idx as usize;
                if self.scratch.body_moved[i] {
                    self.scratch.travel[i] = 0.0;
                }
            }
        }

        self.scratch.contact_pairs.clear();
        self.scratch.contact_pairs.reserve(self.manifolds.len());
        for m in &self.manifolds {
            self.scratch.contact_pairs.push((m.body_a, m.body_b));
        }
    }
}

#[cfg(test)]
mod tests {
    use glam::{Mat3A, Vec3, Vec4};

    use super::super::{ContactRefresh, PhysicsWorld};
    use crate::body::{BodyType, PhysicsShape, RigidBody, RigidBodyId};
    use crate::collide::ContactManifold;
    use crate::joints::DistanceJoint;
    use crate::manifold::{ContactPoint, ManifoldPoints};
    use crate::solver::{
        PreparedContacts, SolverMass, SolverVel, WarmStartCache, pre_step_contacts_into,
        solve_contacts_velocity_iteration,
    };

    const FRAME: f32 = 1.0 / 60.0;

    /// A floor with three boxes stacked on it, already touching.
    fn stacked_boxes(contact_refresh: ContactRefresh) -> (PhysicsWorld, Vec<RigidBodyId>) {
        let mut world = PhysicsWorld::new().with_contact_refresh(contact_refresh);
        world.add_body(
            RigidBody::fixed(PhysicsShape::box_shape(Vec3::new(10.0, 0.5, 10.0)))
                .with_xyz(0.0, -0.5, 0.0)
                .with_restitution(0.0),
        );
        let boxes = (0..3)
            .map(|i| {
                world.add_body(
                    RigidBody::dynamic(PhysicsShape::cube(0.5), 1.0)
                        .with_xyz(0.0, 0.5 + i as f32, 0.0)
                        .with_restitution(0.0),
                )
            })
            .collect();
        (world, boxes)
    }

    /// Narrowphase pair tests one frame costs once the world has run for `warmup` frames.
    fn narrowphase_pairs_in_one_frame(world: &mut PhysicsWorld, warmup: usize) -> u64 {
        for _ in 0..warmup {
            world.step(FRAME);
        }
        let before = world.scratch.narrowphase_pairs;
        assert_eq!(world.step(FRAME), 4, "one frame is four substeps");
        world.scratch.narrowphase_pairs - before
    }

    #[test]
    fn a_resting_stack_is_detected_once_per_step_instead_of_once_per_substep() {
        // Three boxes on a floor are three touching pairs. While they rest and stay awake,
        // nothing moves far enough to need its contacts detected again within the step.
        let (mut moved_bodies, _) = stacked_boxes(ContactRefresh::MovedBodies);
        let (mut every_substep, _) = stacked_boxes(ContactRefresh::EverySubstep);
        assert_eq!(narrowphase_pairs_in_one_frame(&mut moved_bodies, 10), 3);
        assert_eq!(narrowphase_pairs_in_one_frame(&mut every_substep, 10), 12);
    }

    #[test]
    fn a_fast_body_has_its_contacts_detected_in_every_substep() {
        // A box sliding at 6 units/s covers 25 mm per substep, well past the refresh distance,
        // so its one pair with the floor is tested in all four substeps.
        let mut world = PhysicsWorld::new();
        world.add_body(
            RigidBody::fixed(PhysicsShape::box_shape(Vec3::new(50.0, 0.5, 10.0)))
                .with_xyz(0.0, -0.5, 0.0)
                .with_friction(0.0),
        );
        world.add_body(
            RigidBody::dynamic(PhysicsShape::cube(0.5), 1.0)
                .with_xyz(0.0, 0.5, 0.0)
                .with_friction(0.0)
                .with_velocity(Vec3::new(6.0, 0.0, 0.0)),
        );
        assert_eq!(narrowphase_pairs_in_one_frame(&mut world, 2), 4);
    }

    #[test]
    fn a_body_removed_in_flight_asks_for_no_further_detection() {
        let (mut world, _) = stacked_boxes(ContactRefresh::MovedBodies);
        let ball = RigidBody::dynamic(PhysicsShape::sphere(0.2), 1.0)
            .with_xyz(0.0, 30.0, 0.0)
            .with_velocity(Vec3::new(12.0, 0.0, 0.0));
        let ball = world.add_body(ball);
        for _ in 0..10 {
            world.step(FRAME);
        }
        assert!(world.any_body_needs_contact_refresh());
        world.remove_body(ball);
        world.step(FRAME);
        assert!(!world.any_body_needs_contact_refresh());
    }

    #[test]
    fn a_slow_body_is_still_refreshed_when_a_fast_one_shares_the_step() {
        // Two separate sliders on one floor. The fast one is detected in all four substeps. The
        // slow one covers 4 mm per substep, so it is due once more, before the third substep:
        // its travel must neither be cleared by the fast body's passes nor left to pile up.
        let mut world = PhysicsWorld::new();
        world.add_body(
            RigidBody::fixed(PhysicsShape::box_shape(Vec3::new(50.0, 0.5, 10.0)))
                .with_xyz(0.0, -0.5, 0.0)
                .with_friction(0.0),
        );
        for (z, speed) in [(-3.0, 6.0), (3.0, 1.0)] {
            world.add_body(
                RigidBody::dynamic(PhysicsShape::cube(0.5), 1.0)
                    .with_xyz(0.0, 0.5, z)
                    .with_friction(0.0)
                    .with_velocity(Vec3::new(speed, 0.0, 0.0)),
            );
        }
        assert_eq!(narrowphase_pairs_in_one_frame(&mut world, 2), 4 + 2);
    }

    #[test]
    fn a_fast_kinematic_body_has_its_contacts_detected_in_every_substep() {
        // A kinematic body is moved by its velocity, not by forces, and counts as moving too.
        // At 2 units/s it covers 8 mm per substep: due before every substep, but only if both
        // the travel it has made and the travel it is about to make are counted.
        let mut world = PhysicsWorld::new().with_gravity(Vec3::ZERO);
        world.add_body(RigidBody::dynamic(PhysicsShape::cube(0.5), 1.0));
        world.add_body(
            RigidBody::kinematic(PhysicsShape::cube(0.5))
                .with_xyz(0.0, 1.0005, 0.0)
                .with_velocity(Vec3::new(2.0, 0.0, 0.0)),
        );
        assert_eq!(narrowphase_pairs_in_one_frame(&mut world, 0), 4);
    }

    /// The pair of slot indices of every manifold the world currently holds, in solve order.
    fn contact_pairs(world: &PhysicsWorld) -> Vec<(usize, usize)> {
        world
            .contact_manifolds()
            .iter()
            .map(|m| (m.body_a.index(), m.body_b.index()))
            .collect()
    }

    #[test]
    fn only_the_pairs_of_a_moving_body_are_detected_again() {
        // Slots: floor 0, stacked boxes 1-3, a fast slider 4 well away from the stack, and a box
        // 5 resting a millimetre beside the bottom of the stack: near enough to be a candidate
        // pair with boxes 1 and 2, but not touching them, so those pairs hold no contacts.
        let (mut world, boxes) = stacked_boxes(ContactRefresh::MovedBodies);
        world.add_body(
            RigidBody::dynamic(PhysicsShape::cube(0.5), 1.0)
                .with_xyz(5.0, 0.5, 0.0)
                .with_friction(0.0)
                .with_velocity(Vec3::new(0.0, 0.0, 6.0)),
        );
        world.add_body(
            RigidBody::dynamic(PhysicsShape::cube(0.5), 1.0)
                .with_xyz(1.001, 0.5, 0.0)
                .with_restitution(0.0),
        );
        let touching = vec![(0, 1), (0, 4), (0, 5), (1, 2), (2, 3)];

        // One pass over all seven candidate pairs (the five touching ones and the two near
        // misses), then only the slider's pair in each of the three later substeps.
        assert_eq!(narrowphase_pairs_in_one_frame(&mut world, 2), 7 + 3);

        // The pairs that were not detected again kept exactly their own contacts: none lost,
        // and none handed to a neighbouring pair that has no contacts of its own.
        assert_eq!(contact_pairs(&world), touching);
        for (i, id) in boxes.iter().enumerate() {
            let body = world.body(*id).expect("stacked box");
            assert!(
                (body.position.y - (0.5 + i as f32)).abs() < 0.02,
                "box {i}: {body:?}"
            );
        }
    }

    #[test]
    fn a_spinning_body_has_its_contacts_detected_in_every_substep() {
        // A bar spinning flat on the floor does not travel, but its ends sweep 8 mm per substep:
        // under the refresh distance in one substep, over it in two, so the bar must be detected
        // again before each substep, and only its rotation says so.
        let mut world = PhysicsWorld::new();
        world.add_body(
            RigidBody::fixed(PhysicsShape::box_shape(Vec3::new(10.0, 0.5, 10.0)))
                .with_xyz(0.0, -0.5, 0.0)
                .with_friction(0.0),
        );
        world.add_body(
            RigidBody::dynamic(PhysicsShape::box_shape(Vec3::new(1.0, 0.1, 0.1)), 1.0)
                .with_xyz(0.0, 0.1, 0.0)
                .with_friction(0.0)
                .with_angular_velocity(Vec3::new(0.0, 2.0, 0.0)),
        );
        assert_eq!(narrowphase_pairs_in_one_frame(&mut world, 2), 4);
    }

    #[test]
    fn a_body_pushed_out_of_an_overlap_has_its_contacts_detected_again() {
        // A box starts 10 cm inside a wall with a second wall 3 cm behind it. It has no velocity:
        // only position correction moves it, by more than those 3 cm in the first substep. That
        // movement has to count, so the box is detected against the second wall within the step.
        let mut world = PhysicsWorld::new().with_gravity(Vec3::ZERO);
        let wall = PhysicsShape::box_shape(Vec3::new(0.5, 2.0, 2.0));
        world.add_body(RigidBody::fixed(wall.clone()).with_xyz(-0.9, 0.0, 0.0));
        world.add_body(RigidBody::dynamic(PhysicsShape::cube(0.5), 1.0));
        world.add_body(RigidBody::fixed(wall).with_xyz(1.03, 0.0, 0.0));

        world.step(FRAME);
        assert!(
            contact_pairs(&world).contains(&(1, 2)),
            "the box reached the second wall undetected: {:?}",
            contact_pairs(&world)
        );
    }

    #[test]
    fn jointed_bodies_that_must_not_collide_stay_contact_free_through_partial_passes() {
        // Two overlapping boxes joined with collisions between them switched off, falling fast
        // enough that every substep runs a partial pass. They must never get a contact.
        let mut world = PhysicsWorld::new();
        let a = world
            .add_body(RigidBody::dynamic(PhysicsShape::cube(0.5), 1.0).with_xyz(0.0, 20.0, 0.0));
        let b = world
            .add_body(RigidBody::dynamic(PhysicsShape::cube(0.5), 1.0).with_xyz(0.6, 20.0, 0.0));
        for body in [a, b] {
            if let Some(body) = world.body_mut(body) {
                body.linear_velocity = Vec3::new(0.0, -6.0, 0.0);
            }
        }
        world.add_distance_joint(
            DistanceJoint::new(a, Vec3::ZERO, b, Vec3::ZERO, 0.6, 0.6)
                .with_collide_connected(false),
        );
        for _ in 0..10 {
            world.step(FRAME);
            assert_eq!(world.active_contact_count(), 0);
        }
    }

    #[test]
    fn a_reused_contact_is_solved_where_its_bodies_are_now() {
        // A box was touching the floor at one corner when the contact was detected, and has
        // since slid 0.3 along it. Solving the old manifold as a reused one must give the same
        // result as solving a manifold detected at the box's current position, and not what
        // the old world-space contact point would give.
        let mut world = PhysicsWorld::new();
        let floor = world.add_body(
            RigidBody::fixed(PhysicsShape::box_shape(Vec3::new(10.0, 0.5, 10.0)))
                .with_xyz(0.0, -0.5, 0.0),
        );
        let slid = Vec3::new(0.3, 0.0, 0.0);
        let cube = world.add_body(
            RigidBody::dynamic(PhysicsShape::cube(0.5), 1.0)
                .with_xyz(slid.x, 0.5, 0.0)
                .with_velocity(Vec3::new(0.0, -1.0, 0.0)),
        );

        let floor_local = Vec3::new(0.5, 0.5, 0.0);
        let cube_local = Vec3::new(0.5, -0.5, 0.0);
        let manifold = |cube_offset: Vec3| ContactManifold {
            body_a: floor,
            body_b: cube,
            normal: Vec3::Y,
            points: ManifoldPoints::from_slice(&[ContactPoint {
                world_a: Vec3::new(0.5, 0.0, 0.0),
                world_b: Vec3::new(0.5, 0.0, 0.0) + cube_offset,
                local_a: floor_local,
                local_b: cube_local,
                penetration: 0.0,
            }]),
        };
        let detected_earlier = manifold(Vec3::ZERO);
        let detected_now = manifold(slid);

        let solve = |manifold: ContactManifold, fresh: bool| {
            let mut vel_bodies: Vec<SolverVel> = world
                .slots
                .iter()
                .filter_map(|entry| entry.slot.as_ref())
                .map(|slot| SolverVel {
                    lin_vel: Vec4::from((slot.body.linear_velocity, 0.0)),
                    ang_vel: Vec4::from((slot.body.angular_velocity, 0.0)),
                })
                .collect();
            let mass_bodies: Vec<SolverMass> = world
                .slots
                .iter()
                .filter_map(|entry| entry.slot.as_ref())
                .map(|slot| SolverMass {
                    position: slot.body.position,
                    inv_mass: slot.body.solver_inv_mass(),
                    rotation: slot.body.rotation,
                    restitution: slot.body.restitution,
                    friction: slot.body.friction,
                    sleeping_or_non_dynamic: slot.body.sleeping
                        || slot.body.body_type != BodyType::Dynamic,
                    alive: true,
                    inv_inertia: Mat3A::from(slot.body.solver_world_inv_inertia()),
                })
                .collect();
            let mut prepared = PreparedContacts::default();
            pre_step_contacts_into(
                &[manifold],
                fresh,
                &WarmStartCache::new(),
                &mass_bodies,
                &mut vel_bodies,
                &mut prepared,
            );
            solve_contacts_velocity_iteration(&mut prepared, &mut vel_bodies, false);
            vel_bodies[cube.index()].ang_vel.truncate()
        };

        let reused = solve(detected_earlier, false);
        let current = solve(detected_now, true);
        let stale = solve(detected_earlier, true);
        assert!(
            reused.length() > 0.1,
            "the corner contact spins the box: {reused:?}"
        );
        assert!(
            (reused - current).length() < 1e-5,
            "{reused:?} against {current:?}"
        );
        assert!(
            (reused - stale).length() > 0.05,
            "{reused:?} against {stale:?}"
        );
    }
}
