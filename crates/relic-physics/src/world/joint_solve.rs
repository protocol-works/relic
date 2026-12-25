//! The joint half of [`PhysicsWorld`]'s velocity solver: every joint is prepared once per substep,
//! then solved on the flat body velocities the contact solver uses.

use super::{BodySlot, PhysicsWorld};
use crate::body::RigidBodyId;
use crate::joints::PreparedJoint;

impl PhysicsWorld {
    /// Works out what each joint needs for the velocity iterations of a substep of `h` seconds.
    /// Nothing in it depends on velocities, and poses stay put until the iterations are over.
    pub(super) fn prepare_joints(&mut self, h: f32) {
        self.scratch.prepared_joints.clear();
        if self.live_joints == 0 {
            return;
        }
        let slots = &self.slots;
        let slot = |id: RigidBodyId| -> Option<&BodySlot> {
            slots
                .get(id.index())
                .filter(|entry| entry.generation == id.generation())
                .and_then(|entry| entry.slot.as_ref())
        };
        let prepared = self
            .joints
            .iter()
            .filter_map(|entry| entry.joint.as_ref())
            .filter_map(|joint| {
                let (a, b) = joint.bodies();
                PreparedJoint::new(joint, &slot(a)?.body, &slot(b)?.body, h)
            });
        self.scratch.prepared_joints.extend(prepared);
    }

    /// Runs one velocity iteration over the prepared joints, in the order they were added.
    pub(super) fn solve_joint_velocities(&mut self) {
        for joint in &mut self.scratch.prepared_joints {
            joint.solve(&mut self.scratch.vel_bodies);
        }
    }
}
