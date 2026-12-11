//! Collision detection for [`PhysicsWorld::step`]: the broadphase and narrowphase pass over every
//! candidate pair, and the cheaper pass that re-detects only the pairs of bodies that have moved.

use glam::Vec3;

use super::{ContactRefresh, PhysicsWorld};
use crate::body::{BodyType, RigidBodyId};
use crate::broadphase::{BROADPHASE_AABB_MARGIN, BroadphaseProxy, sweep_and_prune};
use crate::collide::{ShapeQueryRef, collide_shapes_into_with_scratch};
use crate::solver::POSITION_SLOP;

/// How far any point of a body may travel within a step before [`ContactRefresh::MovedBodies`]
/// detects that body's contacts again. It bounds how deep a contact that begins mid-step can get
/// before it is seen, so it is kept near the penetration the solver tolerates anyway.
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
    /// Only pairs with a body that travelled more than [`CONTACT_REFRESH_TRAVEL`] since its
    /// contacts were last detected; the other pairs keep the manifolds they have.
    MovedBodies,
}

impl PhysicsWorld {
    /// Whether this substep needs a [`DetectScope::MovedBodies`] pass.
    pub(super) fn any_body_needs_contact_refresh(&self) -> bool {
        self.contact_refresh == ContactRefresh::MovedBodies
            && self
                .scratch
                .travel
                .iter()
                .any(|&travel| travel > CONTACT_REFRESH_TRAVEL)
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
    pub(super) fn detect_contacts(&mut self, scope: DetectScope) {
        let slot_count = self.slots.len();
        if scope == DetectScope::AllPairs {
            self.scratch.travel.clear();
        }
        self.scratch.travel.resize(slot_count, 0.0);
        self.scratch.bound_radius.clear();
        self.scratch.bound_radius.resize(slot_count, 0.0);

        // Deterministic `+X` sweep-and-prune broadphase.
        self.scratch.proxies.clear();
        self.scratch.proxies.reserve(self.live_bodies);
        let margin = Vec3::splat(BROADPHASE_AABB_MARGIN);
        for (i, entry) in self.slots.iter_mut().enumerate() {
            let Some(slot) = &mut entry.slot else {
                continue;
            };
            let mut aabb = slot.world_aabb();
            if slot.body.body_type != BodyType::Static {
                // Farthest the box reaches from the body origin: how far a point of the body
                // can be carried by a unit of rotation.
                let pos = slot.body.position;
                let reach = (aabb.max - pos).abs().max((pos - aabb.min).abs());
                self.scratch.bound_radius[i] = reach.length();
            }
            aabb.min -= margin;
            aabb.max += margin;
            self.scratch.proxies.push(BroadphaseProxy {
                id: RigidBodyId::from_parts(i as u32, entry.generation),
                body_type: slot.body.body_type,
                sleeping: slot.body.sleeping,
                aabb,
            });
        }

        sweep_and_prune(&mut self.scratch.proxies, &mut self.scratch.candidate_pairs);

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

        let has_disabled_joints = !self.scratch.disabled_joint_pairs.is_empty();
        for idx in 0..self.scratch.candidate_pairs.len() {
            let (id_a, id_b) = self.scratch.candidate_pairs[idx];
            if has_disabled_joints
                && self
                    .scratch
                    .disabled_joint_pairs
                    .binary_search(&(id_a, id_b))
                    .is_ok()
            {
                continue;
            }
            let key = pair_key(id_a, id_b);
            let start = self.manifolds.len();

            let moved = |id: RigidBodyId| {
                self.scratch
                    .travel
                    .get(id.index())
                    .is_some_and(|&travel| travel > CONTACT_REFRESH_TRAVEL)
            };
            if scope == DetectScope::MovedBodies && !moved(id_a) && !moved(id_b) {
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
                self.scratch.narrowphase_pairs += 1;
                collide_shapes_into_with_scratch(
                    ShapeQueryRef {
                        id: id_a,
                        shape: &sa.body.shape,
                        pos: sa.body.position,
                        rot: sa.body.rotation,
                        bvh: sa.valid_cached_bvh(),
                        world_aabb: sa.cached_unpadded_aabb(),
                    },
                    ShapeQueryRef {
                        id: id_b,
                        shape: &sb.body.shape,
                        pos: sb.body.position,
                        rot: sb.body.rotation,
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
        for travel in &mut self.scratch.travel {
            if *travel > CONTACT_REFRESH_TRAVEL {
                *travel = 0.0;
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
    use glam::Vec3;

    use super::super::{ContactRefresh, PhysicsWorld};
    use crate::body::{PhysicsShape, RigidBody, RigidBodyId};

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
    fn only_the_pairs_of_a_moving_body_are_detected_again() {
        // A resting stack and, well away from it, a box sliding fast along the same floor. The
        // slider's pair is tested every substep; the stack's three pairs once.
        let (mut world, boxes) = stacked_boxes(ContactRefresh::MovedBodies);
        world.add_body(
            RigidBody::dynamic(PhysicsShape::cube(0.5), 1.0)
                .with_xyz(5.0, 0.5, 0.0)
                .with_friction(0.0)
                .with_velocity(Vec3::new(0.0, 0.0, 6.0)),
        );
        assert_eq!(narrowphase_pairs_in_one_frame(&mut world, 2), 3 + 4);

        // The stack kept the contacts it had: it is still standing where it was.
        for (i, id) in boxes.iter().enumerate() {
            let body = world.body(*id).expect("stacked box");
            assert!(
                (body.position.y - (0.5 + i as f32)).abs() < 0.02,
                "box {i}: {body:?}"
            );
        }
    }
}
