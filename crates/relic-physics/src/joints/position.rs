//! Wave-ordered contiguous nonlinear position solver for [`super::DistanceJoint`] and
//! [`super::HingeJoint`] constraints.

use glam::{Mat3, Quat, Vec2, Vec3};

use super::{
    StoredConeTwist, StoredJoint, Symmetric2, apply_position_impulse_raw, cached_joint_inv_inertia,
    effective_inv_mass_along, hinge_twist_inside_window, integrate_quat_delta,
    solve_cone_twist_position, solve_point_to_point_sym3,
};
use crate::collide::any_perpendicular_unit;
use crate::solver::{SolverMass, SolverPosBody};

#[derive(Clone, Copy, Debug)]
struct PreparedPosDistance {
    slot_a: u32,
    slot_b: u32,
    inv_ma: f32,
    inv_mb: f32,
    local_anchor_a: Vec3,
    local_anchor_b: Vec3,
    min_distance: f32,
    max_distance: f32,
    clean_epoch_sum: u32,
}

#[derive(Clone, Copy, Debug)]
struct PreparedPosHinge {
    slot_a: u32,
    slot_b: u32,
    inv_ma: f32,
    inv_mb: f32,
    local_anchor_a: Vec3,
    local_axis_a: Vec3,
    local_anchor_b: Vec3,
    local_axis_b: Vec3,
    limits: Option<(f32, f32)>,
    limit_tan_window: Option<(f32, f32)>,
    refs: [Vec3; 3],
    clean_epoch_sum: u32,
}

#[derive(Clone, Copy, Debug)]
struct PreparedPosConeTwist {
    slot_a: u32,
    slot_b: u32,
    inv_ma: f32,
    inv_mb: f32,
    stored: StoredConeTwist,
}

#[derive(Clone, Copy, Debug)]
enum PosJointRun {
    Distances(u32, u32),
    Hinges(u32, u32),
    ConeTwists(u32, u32),
}

/// Contiguous wave-ordered position joints split by kind so nonlinear position iterations stream
/// linearly without per-joint enum tag branching or indirect index tables, skipping already-clean
/// joints whose attached body epochs have not advanced.
#[derive(Debug, Default)]
pub(crate) struct PreparedPositionJoints {
    distances: Vec<PreparedPosDistance>,
    hinges: Vec<PreparedPosHinge>,
    cone_twists: Vec<PreparedPosConeTwist>,
    runs: Vec<PosJointRun>,
}

impl PreparedPositionJoints {
    #[inline]
    pub(crate) fn clear(&mut self) {
        self.distances.clear();
        self.hinges.clear();
        self.cone_twists.clear();
        self.runs.clear();
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.runs.is_empty()
    }

    /// Appends `joint` in its pre-sorted topological wave order if at least one body is movable
    /// and the joint participates in position projection (non-spring).
    #[inline]
    pub(crate) fn push(&mut self, joint: &StoredJoint, ma: &SolverMass, mb: &SolverMass) {
        let (a, b) = joint.bodies();
        let slot_a = a.index();
        let slot_b = b.index();
        if slot_a == slot_b {
            return;
        }
        let inv_ma = ma.inv_mass;
        let inv_mb = mb.inv_mass;
        if inv_ma + inv_mb <= 0.0 {
            return;
        }
        match joint {
            StoredJoint::Distance { spec } => {
                if spec.stiffness > 0.0 {
                    return;
                }
                let idx = self.distances.len() as u32;
                self.distances.push(PreparedPosDistance {
                    slot_a: slot_a as u32,
                    slot_b: slot_b as u32,
                    inv_ma,
                    inv_mb,
                    local_anchor_a: spec.local_anchor_a,
                    local_anchor_b: spec.local_anchor_b,
                    min_distance: spec.min_distance,
                    max_distance: spec.max_distance,
                    clean_epoch_sum: 0,
                });
                match self.runs.last_mut() {
                    Some(PosJointRun::Distances(_, end)) if *end == idx => *end = idx + 1,
                    _ => self.runs.push(PosJointRun::Distances(idx, idx + 1)),
                }
            }
            StoredJoint::Hinge {
                spec,
                ref_perp_a1,
                ref_perp_a2,
                ref_perp_b1,
                limit_tan_window,
            } => {
                let idx = self.hinges.len() as u32;
                self.hinges.push(PreparedPosHinge {
                    slot_a: slot_a as u32,
                    slot_b: slot_b as u32,
                    inv_ma,
                    inv_mb,
                    local_anchor_a: spec.local_anchor_a,
                    local_axis_a: spec.local_axis_a,
                    local_anchor_b: spec.local_anchor_b,
                    local_axis_b: spec.local_axis_b,
                    limits: spec.limits,
                    limit_tan_window: *limit_tan_window,
                    refs: [*ref_perp_a1, *ref_perp_a2, *ref_perp_b1],
                    clean_epoch_sum: 0,
                });
                match self.runs.last_mut() {
                    Some(PosJointRun::Hinges(_, end)) if *end == idx => *end = idx + 1,
                    _ => self.runs.push(PosJointRun::Hinges(idx, idx + 1)),
                }
            }
            StoredJoint::ConeTwist(stored) => {
                let idx = self.cone_twists.len() as u32;
                self.cone_twists.push(PreparedPosConeTwist {
                    slot_a: slot_a as u32,
                    slot_b: slot_b as u32,
                    inv_ma,
                    inv_mb,
                    stored: *stored,
                });
                match self.runs.last_mut() {
                    Some(PosJointRun::ConeTwists(_, end)) if *end == idx => *end = idx + 1,
                    _ => self.runs.push(PosJointRun::ConeTwists(idx, idx + 1)),
                }
            }
        }
    }

    /// Executes one nonlinear position-projection sweep across all prepared joints.
    pub(crate) fn solve_all(
        &mut self,
        pos_bodies: &mut [SolverPosBody],
        inertia_cache: &mut [(Quat, Mat3)],
    ) {
        let len = pos_bodies.len().min(inertia_cache.len());
        if self.runs.is_empty() || len == 0 {
            return;
        }
        let pos_mask = if len.is_power_of_two() {
            len - 1
        } else {
            usize::MAX
        };
        let distances = self.distances.as_mut_slice();
        let hinges = self.hinges.as_mut_slice();
        let cone_twists = self.cone_twists.as_slice();
        for &run in &self.runs {
            match run {
                PosJointRun::Distances(start, end) => {
                    for j in &mut distances[start as usize..end as usize] {
                        j.solve(pos_bodies, inertia_cache, len, pos_mask);
                    }
                }
                PosJointRun::Hinges(start, end) => {
                    for j in &mut hinges[start as usize..end as usize] {
                        j.solve(pos_bodies, inertia_cache, len, pos_mask);
                    }
                }
                PosJointRun::ConeTwists(start, end) => {
                    for j in &cone_twists[start as usize..end as usize] {
                        let ia = (j.slot_a as usize) & pos_mask;
                        let ib = (j.slot_b as usize) & pos_mask;
                        if pos_mask == usize::MAX && (ia >= len || ib >= len) {
                            continue;
                        }
                        solve_cone_twist_position(
                            &j.stored,
                            ia,
                            ib,
                            j.inv_ma,
                            j.inv_mb,
                            pos_bodies,
                            inertia_cache,
                        );
                    }
                }
            }
        }
    }
}

impl PreparedPosDistance {
    #[inline]
    fn solve(
        &mut self,
        pos_bodies: &mut [SolverPosBody],
        inertia_cache: &mut [(Quat, Mat3)],
        len: usize,
        pos_mask: usize,
    ) {
        let ia = (self.slot_a as usize) & pos_mask;
        let ib = (self.slot_b as usize) & pos_mask;
        if pos_mask == usize::MAX && (ia >= len || ib >= len) {
            return;
        }
        let pa = pos_bodies[ia];
        let pb = pos_bodies[ib];
        let epoch_sum = pa.epoch.wrapping_add(pb.epoch);
        if self.clean_epoch_sum == epoch_sum {
            return;
        }

        let mut pos_a = pa.position;
        let mut rot_a = pa.rotation;
        let mut pos_b = pb.position;
        let mut rot_b = pb.rotation;

        let ra = rot_a * self.local_anchor_a;
        let rb = rot_b * self.local_anchor_b;
        let d = (pos_b + rb) - (pos_a + ra);
        let dist = d.length();
        let c = if dist < self.min_distance {
            dist - self.min_distance
        } else if dist > self.max_distance {
            dist - self.max_distance
        } else {
            self.clean_epoch_sum = epoch_sum;
            return;
        };
        if c.abs() <= 5e-5 {
            self.clean_epoch_sum = epoch_sum;
            return;
        }

        let inv_ia = cached_joint_inv_inertia(
            self.inv_ma,
            rot_a,
            pa.local_inv_inertia,
            &mut inertia_cache[ia],
        );
        let inv_ib = cached_joint_inv_inertia(
            self.inv_mb,
            rot_b,
            pb.local_inv_inertia,
            &mut inertia_cache[ib],
        );
        let u = if dist > 1e-6 { d / dist } else { Vec3::Y };
        let k = effective_inv_mass_along(self.inv_ma, inv_ia, ra, self.inv_mb, inv_ib, rb, u);
        if k <= 1e-12 {
            self.clean_epoch_sum = epoch_sum;
            return;
        }
        let corr = (-0.65 * c).clamp(-0.25, 0.25) / k;
        let p = u * corr;
        apply_position_impulse_raw(
            &mut pos_a,
            &mut rot_a,
            self.inv_ma,
            inv_ia,
            ra,
            &mut pos_b,
            &mut rot_b,
            self.inv_mb,
            inv_ib,
            rb,
            p,
        );

        let mut changed = false;
        if self.inv_ma > 0.0 && (pos_a != pa.position || rot_a != pa.rotation) {
            pos_bodies[ia].position = pos_a;
            pos_bodies[ia].rotation = rot_a;
            pos_bodies[ia].epoch = pa.epoch.wrapping_add(1);
            changed = true;
        }
        if self.inv_mb > 0.0 && (pos_b != pb.position || rot_b != pb.rotation) {
            pos_bodies[ib].position = pos_b;
            pos_bodies[ib].rotation = rot_b;
            pos_bodies[ib].epoch = pb.epoch.wrapping_add(1);
            changed = true;
        }
        if !changed {
            self.clean_epoch_sum = epoch_sum;
        }
    }
}

impl PreparedPosHinge {
    #[inline]
    fn solve(
        &mut self,
        pos_bodies: &mut [SolverPosBody],
        inertia_cache: &mut [(Quat, Mat3)],
        len: usize,
        pos_mask: usize,
    ) {
        let ia = (self.slot_a as usize) & pos_mask;
        let ib = (self.slot_b as usize) & pos_mask;
        if pos_mask == usize::MAX && (ia >= len || ib >= len) {
            return;
        }
        let pa = pos_bodies[ia];
        let pb = pos_bodies[ib];
        let epoch_sum = pa.epoch.wrapping_add(pb.epoch);
        if self.clean_epoch_sum == epoch_sum {
            return;
        }

        let mut pos_a = pa.position;
        let mut rot_a = pa.rotation;
        let mut pos_b = pb.position;
        let mut rot_b = pb.rotation;
        let mut touched = false;

        // 1. 2-DOF hinge axis alignment (`b1 -> a1`). Both `rot` and `local_axis` are unit.
        let a1 = rot_a * self.local_axis_a;
        let b1 = rot_b * self.local_axis_b;
        let cross = a1.cross(b1);
        if cross.length_squared() > 1e-8 {
            let inv_ia = cached_joint_inv_inertia(
                self.inv_ma,
                rot_a,
                pa.local_inv_inertia,
                &mut inertia_cache[ia],
            );
            let inv_ib = cached_joint_inv_inertia(
                self.inv_mb,
                rot_b,
                pb.local_inv_inertia,
                &mut inertia_cache[ib],
            );
            let sum_inv_i = inv_ia + inv_ib;
            let t1 = any_perpendicular_unit(a1);
            let t2 = a1.cross(t1).normalize_or(Vec3::Z);
            let err2 = Vec2::new(cross.dot(t1), cross.dot(t2));
            let k11 = t1.dot(sum_inv_i * t1);
            let k12 = t1.dot(sum_inv_i * t2);
            let k22 = t2.dot(sum_inv_i * t2);
            let lam2 = Symmetric2::new(k11, k12, k22).solve(-0.75 * err2);
            let p_ang = t1 * lam2.x + t2 * lam2.y;
            if self.inv_ma > 0.0 {
                rot_a = integrate_quat_delta(rot_a, -(inv_ia * p_ang));
            }
            if self.inv_mb > 0.0 {
                rot_b = integrate_quat_delta(rot_b, inv_ib * p_ang);
            }
            touched = true;
        }

        // 2. Twist angle limit position projection (fast tangent-cone precheck skips `atan2` when safely inside).
        if let Some((lo, hi)) = self.limits {
            let angle_err =
                match hinge_twist_inside_window(rot_a, rot_b, self.refs, self.limit_tan_window) {
                    Ok(()) => 0.0,
                    Err(angle) => {
                        if angle < lo {
                            angle - lo
                        } else if angle > hi {
                            angle - hi
                        } else {
                            0.0
                        }
                    }
                };
            if angle_err.abs() > 1e-4 {
                let a1 = rot_a * self.local_axis_a;
                let inv_ia = cached_joint_inv_inertia(
                    self.inv_ma,
                    rot_a,
                    pa.local_inv_inertia,
                    &mut inertia_cache[ia],
                );
                let inv_ib = cached_joint_inv_inertia(
                    self.inv_mb,
                    rot_b,
                    pb.local_inv_inertia,
                    &mut inertia_cache[ib],
                );
                let k_ax = a1.dot((inv_ia + inv_ib) * a1);
                if k_ax > 1e-12 {
                    let p = a1 * ((-0.65 * angle_err).clamp(-0.35, 0.35) / k_ax);
                    if self.inv_ma > 0.0 {
                        rot_a = integrate_quat_delta(rot_a, -(inv_ia * p));
                    }
                    if self.inv_mb > 0.0 {
                        rot_b = integrate_quat_delta(rot_b, inv_ib * p);
                    }
                    touched = true;
                }
            }
        }

        // 3. 3-DOF anchor position projection (`wb -> wa`) solved last so any rotation
        // change above keeps the world pivot anchors tightly coincident.
        let ra = rot_a * self.local_anchor_a;
        let rb = rot_b * self.local_anchor_b;
        let err_pos = (pos_b + rb) - (pos_a + ra);
        if err_pos.length_squared() > 2.5e-9 {
            let inv_ia = cached_joint_inv_inertia(
                self.inv_ma,
                rot_a,
                pa.local_inv_inertia,
                &mut inertia_cache[ia],
            );
            let inv_ib = cached_joint_inv_inertia(
                self.inv_mb,
                rot_b,
                pb.local_inv_inertia,
                &mut inertia_cache[ib],
            );
            let target = (-0.8 * err_pos).clamp(Vec3::splat(-0.35), Vec3::splat(0.35));
            let p_pos =
                solve_point_to_point_sym3(self.inv_ma, inv_ia, ra, self.inv_mb, inv_ib, rb, target);
            apply_position_impulse_raw(
                &mut pos_a,
                &mut rot_a,
                self.inv_ma,
                inv_ia,
                ra,
                &mut pos_b,
                &mut rot_b,
                self.inv_mb,
                inv_ib,
                rb,
                p_pos,
            );
            touched = true;
        }

        if !touched {
            self.clean_epoch_sum = epoch_sum;
            return;
        }

        let mut changed = false;
        if self.inv_ma > 0.0 && (pos_a != pa.position || rot_a != pa.rotation) {
            pos_bodies[ia].position = pos_a;
            pos_bodies[ia].rotation = rot_a;
            pos_bodies[ia].epoch = pa.epoch.wrapping_add(1);
            changed = true;
        }
        if self.inv_mb > 0.0 && (pos_b != pb.position || rot_b != pb.rotation) {
            pos_bodies[ib].position = pos_b;
            pos_bodies[ib].rotation = rot_b;
            pos_bodies[ib].epoch = pb.epoch.wrapping_add(1);
            changed = true;
        }
        if !changed {
            self.clean_epoch_sum = epoch_sum;
        }
    }
}
