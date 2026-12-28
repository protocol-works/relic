//! The joint half of [`PhysicsWorld`]'s velocity and position solvers: every live joint is
//! prepared once per substep from the precomputed [`SolverMass`] array, scheduled into
//! dependency-preserving topological waves so independent chains avoid read-after-write stalls,
//! and solved on the flat velocity and position buffers shared with the contact solver.

use super::PhysicsWorld;
use crate::joints::PreparedPositionJoint;
use crate::solver::SolverMass;

impl PhysicsWorld {
    /// Works out what each joint needs for the velocity and position iterations of a substep of
    /// `h` seconds, reusing the world inverse inertia tensors already computed in `mass_bodies`.
    pub(super) fn prepare_joints(&mut self, h: f32) {
        self.scratch.prepared_joints.clear();
        self.scratch.prepared_pos_joints.clear();
        self.scratch.pos_joint_waves.clear();
        if self.live_joints == 0 {
            return;
        }
        let slot_count = self.slots.len();
        self.scratch.joint_body_wave.clear();
        self.scratch.joint_body_wave.resize(slot_count, 0);
        let mut max_wave = 0_u32;

        let slots = &self.slots;
        let mass_bodies = &self.scratch.mass_bodies;
        let mass_for = |id: crate::body::RigidBodyId| -> Option<&SolverMass> {
            let entry = slots.get(id.index())?;
            if entry.generation != id.generation() {
                return None;
            }
            let mass = mass_bodies.get(id.index())?;
            mass.alive.then_some(mass)
        };
        let prepare_pos = self.position_iterations > 0;
        for joint in self.joints.iter().filter_map(|entry| entry.joint.as_ref()) {
            let (a, b) = joint.bodies();
            let (Some(ma), Some(mb)) = (mass_for(a), mass_for(b)) else {
                continue;
            };
            let ia = a.index();
            let ib = b.index();
            let wa = if ma.inv_mass > 0.0 {
                self.scratch.joint_body_wave[ia]
            } else {
                0
            };
            let wb = if mb.inv_mass > 0.0 {
                self.scratch.joint_body_wave[ib]
            } else {
                0
            };
            let wave = wa.max(wb);
            max_wave = max_wave.max(wave);
            if ma.inv_mass > 0.0 {
                self.scratch.joint_body_wave[ia] = wave + 1;
            }
            if mb.inv_mass > 0.0 {
                self.scratch.joint_body_wave[ib] = wave + 1;
            }

            self.scratch
                .prepared_joints
                .push_from_mass(joint, ma, mb, h, wave);
            if prepare_pos && let Some(pos_joint) = PreparedPositionJoint::new(joint, ma, mb) {
                self.scratch.prepared_pos_joints.push(pos_joint);
                self.scratch.pos_joint_waves.push(wave);
            }
        }

        self.scratch.prepared_joints.finalize_waves(max_wave);
        let pos_len = self.scratch.prepared_pos_joints.len();
        if pos_len > 1 && max_wave > 0 {
            let buckets = (max_wave as usize) + 1;
            self.scratch.pos_wave_counts.clear();
            self.scratch.pos_wave_counts.resize(buckets, 0);
            for &w in &self.scratch.pos_joint_waves {
                self.scratch.pos_wave_counts[w as usize] += 1;
            }
            let mut sum = 0_u32;
            for c in &mut self.scratch.pos_wave_counts {
                let cur = *c;
                *c = sum;
                sum += cur;
            }
            self.scratch.pos_joint_order.resize(pos_len, 0);
            for (idx, &w) in self.scratch.pos_joint_waves.iter().enumerate() {
                let pos = &mut self.scratch.pos_wave_counts[w as usize];
                self.scratch.pos_joint_order[*pos as usize] = idx as u32;
                *pos += 1;
            }
        } else {
            self.scratch.pos_joint_order.clear();
        }
    }

    /// Runs one velocity iteration over the prepared joints, in dependency-preserving wave order.
    #[inline]
    pub(super) fn solve_joint_velocities(&mut self) {
        self.scratch
            .prepared_joints
            .solve_all(&mut self.scratch.vel_bodies);
    }

    /// Runs one position-projection iteration over the prepared joints directly on `pos_bodies`
    /// and the shared `pos_inertia_cache`, in dependency-preserving wave order.
    #[inline]
    pub(super) fn solve_joint_positions(&mut self) {
        if self.scratch.pos_joint_order.is_empty() {
            for joint in &self.scratch.prepared_pos_joints {
                joint.solve(
                    &mut self.scratch.pos_bodies,
                    &mut self.scratch.pos_inertia_cache,
                );
            }
        } else {
            let joints = self.scratch.prepared_pos_joints.as_slice();
            for &idx in &self.scratch.pos_joint_order {
                joints[idx as usize].solve(
                    &mut self.scratch.pos_bodies,
                    &mut self.scratch.pos_inertia_cache,
                );
            }
        }
    }
}
