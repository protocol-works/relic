//! The joint half of [`PhysicsWorld`]'s velocity and position solvers: every live joint is
//! scheduled into dependency-preserving topological waves, prepared once per substep directly in
//! contiguous wave order from the precomputed [`SolverMass`] array so independent chains avoid
//! read-after-write stalls and strided cache misses, and solved on the flat velocity and position
//! buffers shared with the contact solver.

use super::PhysicsWorld;
use crate::solver::SolverMass;

impl PhysicsWorld {
    /// Works out what each joint needs for the velocity and position iterations of a substep of
    /// `h` seconds, reusing the world inverse inertia tensors already computed in `mass_bodies`.
    pub(super) fn prepare_joints(&mut self, h: f32) {
        self.scratch.prepared_joints.clear();
        self.scratch.prepared_pos_joints.clear();
        self.scratch.joint_wave_items.clear();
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

        for (j_idx, entry) in self.joints.iter().enumerate() {
            let Some(joint) = entry.joint.as_ref() else {
                continue;
            };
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
            // Skip joints connecting two immovable/sleeping bodies after updating body wave depth.
            if ma.inv_mass + mb.inv_mass <= 0.0 {
                continue;
            }
            self.scratch.joint_wave_items.push((j_idx as u32, wave));
        }

        let item_len = self.scratch.joint_wave_items.len();
        if item_len == 0 {
            return;
        }

        let prepare_pos = self.position_iterations > 0;
        if item_len > 1 && max_wave > 0 {
            let buckets = (max_wave as usize) + 1;
            self.scratch.joint_wave_counts.clear();
            self.scratch.joint_wave_counts.resize(buckets, 0);
            for &(_, w) in &self.scratch.joint_wave_items {
                self.scratch.joint_wave_counts[w as usize] += 1;
            }
            let mut sum = 0_u32;
            for c in &mut self.scratch.joint_wave_counts {
                let cur = *c;
                *c = sum;
                sum += cur;
            }
            self.scratch.joint_wave_sorted.resize(item_len, 0);
            for &(j_idx, w) in &self.scratch.joint_wave_items {
                let pos = &mut self.scratch.joint_wave_counts[w as usize];
                self.scratch.joint_wave_sorted[*pos as usize] = j_idx;
                *pos += 1;
            }
            for idx in 0..item_len {
                let j_idx = self.scratch.joint_wave_sorted[idx] as usize;
                let Some(joint) = self.joints[j_idx].joint.as_ref() else {
                    continue;
                };
                let (a, b) = joint.bodies();
                let ma = &self.scratch.mass_bodies[a.index()];
                let mb = &self.scratch.mass_bodies[b.index()];
                self.scratch.prepared_joints.push_ordered(joint, ma, mb, h);
                if prepare_pos {
                    self.scratch.prepared_pos_joints.push(joint, ma, mb);
                }
            }
        } else {
            for idx in 0..item_len {
                let (j_idx, _) = self.scratch.joint_wave_items[idx];
                let Some(joint) = self.joints[j_idx as usize].joint.as_ref() else {
                    continue;
                };
                let (a, b) = joint.bodies();
                let ma = &self.scratch.mass_bodies[a.index()];
                let mb = &self.scratch.mass_bodies[b.index()];
                self.scratch.prepared_joints.push_ordered(joint, ma, mb, h);
                if prepare_pos {
                    self.scratch.prepared_pos_joints.push(joint, ma, mb);
                }
            }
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
        self.scratch.prepared_pos_joints.solve_all(
            &mut self.scratch.pos_bodies,
            &mut self.scratch.pos_inertia_cache,
        );
    }
}
