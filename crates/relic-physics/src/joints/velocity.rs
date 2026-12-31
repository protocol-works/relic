//! Velocity solving of joints. Everything that depends only on the poses and masses of the two
//! bodies is worked out once per substep, because velocity iterations do not move them.

#[cfg(test)]
use glam::{Mat3, Vec2};
use glam::{Mat3A, Quat, Vec3, Vec3A, Vec4};

use super::{
    DistanceJoint, HingeJoint, PreparedConeTwist, StoredJoint, Symmetric2Inv,
    effective_inv_mass_along, hinge_twist_inside_window, point_to_point_inv_and_responses,
};
#[cfg(test)]
use super::{hinge_twist_angle, point_to_point_mass_matrix};
#[cfg(test)]
use crate::body::RigidBody;
use crate::collide::any_perpendicular_unit;
use crate::solver::{SolverMass, SolverVel};

/// Velocities of the two bodies of a joint while it is solved.
struct PairVelocity {
    lin_a: Vec3A,
    ang_a: Vec3A,
    lin_b: Vec3A,
    ang_b: Vec3A,
}

/// How impulses at the two anchors change the velocities of the two bodies.
#[derive(Clone, Copy, Debug)]
struct PairResponse {
    inv_ma: f32,
    inv_mb: f32,
    inv_ia: Mat3A,
    inv_ib: Mat3A,
    ra: Vec3A,
    rb: Vec3A,
}

impl PairResponse {
    /// `None` when neither body can be moved.
    #[inline]
    fn from_mass(ma: &SolverMass, mb: &SolverMass, anchor_a: Vec3, anchor_b: Vec3) -> Option<Self> {
        let inv_ma = ma.inv_mass;
        let inv_mb = mb.inv_mass;
        if inv_ma + inv_mb <= 0.0 {
            return None;
        }
        Some(Self {
            inv_ma,
            inv_mb,
            inv_ia: ma.inv_inertia,
            inv_ib: mb.inv_inertia,
            ra: Vec3A::from(ma.rotation * anchor_a),
            rb: Vec3A::from(mb.rotation * anchor_b),
        })
    }

    #[cfg(test)]
    fn new(ba: &RigidBody, bb: &RigidBody, anchor_a: Vec3, anchor_b: Vec3) -> Option<Self> {
        let inv_ma = ba.solver_inv_mass();
        let inv_mb = bb.solver_inv_mass();
        if inv_ma + inv_mb <= 0.0 {
            return None;
        }
        Some(Self {
            inv_ma,
            inv_mb,
            inv_ia: Mat3A::from(ba.solver_world_inv_inertia()),
            inv_ib: Mat3A::from(bb.solver_world_inv_inertia()),
            ra: Vec3A::from(ba.rotation * anchor_a),
            rb: Vec3A::from(bb.rotation * anchor_b),
        })
    }

    /// Velocity of anchor `b` relative to anchor `a`.
    #[inline]
    fn from_mass_only(
        ma: &SolverMass,
        mb: &SolverMass,
        anchor_a: Vec3,
        anchor_b: Vec3,
    ) -> Option<Self> {
        Self::from_mass(ma, mb, anchor_a, anchor_b)
    }
}

/// What a distance joint does along its line this substep.
#[derive(Clone, Copy, Debug)]
enum DistanceMode {
    /// Implicit spring and damper.
    Soft { gamma: f32, bias: f32 },
    /// Keeps the exact distance.
    Rod,
    /// At the upper limit: may only pull together.
    Pull { bias: f32 },
    /// At the lower limit: may only push apart.
    Push { bias: f32 },
}

#[derive(Clone, Copy, Debug)]
struct PreparedDistance {
    /// Unit direction from anchor `a` to anchor `b`.
    direction: Vec3A,
    /// `r_a × dir` and `r_b × dir` for scalar-triple-product anchor velocity.
    rna: Vec3A,
    rnb: Vec3A,
    /// Pre-scaled linear and angular velocity deltas per unit impulse.
    lin_a: Vec3A,
    lin_b: Vec3A,
    ang_a: Vec3A,
    ang_b: Vec3A,
    inv_ma: f32,
    inv_mb: f32,
    eff_mass: f32,
    mode: DistanceMode,
    impulse: f32,
}

impl PreparedDistance {
    /// `None` when the joint exerts nothing this substep, such as a slack rope.
    fn from_response(
        spec: &DistanceJoint,
        response: PairResponse,
        pos_a: Vec3,
        pos_b: Vec3,
        h: f32,
    ) -> Option<Self> {
        let ra_v3 = Vec3::from(response.ra);
        let rb_v3 = Vec3::from(response.rb);
        let d = (pos_b + rb_v3) - (pos_a + ra_v3);
        let dist = d.length();
        let direction_v3 = if dist > 1e-6 { d / dist } else { Vec3::Y };
        let k = effective_inv_mass_along(
            response.inv_ma,
            glam::Mat3::from(response.inv_ia),
            ra_v3,
            response.inv_mb,
            glam::Mat3::from(response.inv_ib),
            rb_v3,
            direction_v3,
        );
        if k <= 1e-12 {
            return None;
        }

        let limit_bias = |limit: f32| {
            if h > 1e-8 {
                ((dist - limit) / h) * 0.2
            } else {
                0.0
            }
        };
        let (mode, eff_mass) = if spec.stiffness > 0.0 {
            // Unconditionally stable implicit soft constraint (Erin Catto formulation).
            let c = if dist < spec.min_distance {
                dist - spec.min_distance
            } else if dist > spec.max_distance {
                dist - spec.max_distance
            } else {
                0.0
            };
            let denom = h * (spec.damping + h * spec.stiffness);
            if denom <= 1e-12 {
                return None;
            }
            let gamma = 1.0 / denom;
            let beta = (h * h * spec.stiffness) * gamma;
            let bias = if h > 1e-8 { (beta / h) * c } else { 0.0 };
            (DistanceMode::Soft { gamma, bias }, 1.0 / (k + gamma))
        } else if (spec.max_distance - spec.min_distance).abs() <= 1e-6 {
            (DistanceMode::Rod, 1.0 / k)
        } else if dist >= spec.max_distance {
            let bias = limit_bias(spec.max_distance);
            (DistanceMode::Pull { bias }, 1.0 / k)
        } else if dist <= spec.min_distance {
            let bias = limit_bias(spec.min_distance);
            (DistanceMode::Push { bias }, 1.0 / k)
        } else {
            return None;
        };
        let direction = Vec3A::from(direction_v3);
        let rna = response.ra.cross(direction);
        let rnb = response.rb.cross(direction);
        Some(Self {
            direction,
            rna,
            rnb,
            lin_a: direction * response.inv_ma,
            lin_b: direction * response.inv_mb,
            ang_a: response.inv_ia * rna,
            ang_b: response.inv_ib * rnb,
            inv_ma: response.inv_ma,
            inv_mb: response.inv_mb,
            eff_mass,
            mode,
            impulse: 0.0,
        })
    }

    #[inline]
    fn solve(&mut self, v: &mut PairVelocity) {
        let vn =
            self.direction.dot(v.lin_b - v.lin_a) + self.rnb.dot(v.ang_b) - self.rna.dot(v.ang_a);
        let applied = match self.mode {
            DistanceMode::Soft { gamma, bias } => {
                let delta = -(vn + bias + gamma * self.impulse) * self.eff_mass;
                self.impulse += delta;
                delta
            }
            DistanceMode::Rod => -vn * self.eff_mass,
            DistanceMode::Pull { bias } => {
                let delta = -(vn + bias) * self.eff_mass;
                let next = (self.impulse + delta).min(0.0);
                let applied = next - self.impulse;
                self.impulse = next;
                applied
            }
            DistanceMode::Push { bias } => {
                let delta = -(vn + bias) * self.eff_mass;
                let next = (self.impulse + delta).max(0.0);
                let applied = next - self.impulse;
                self.impulse = next;
                applied
            }
        };
        v.lin_a -= self.lin_a * applied;
        v.ang_a -= self.ang_a * applied;
        v.lin_b += self.lin_b * applied;
        v.ang_b += self.ang_b * applied;
    }
}

/// Which twist limit a hinge has reached.
#[derive(Clone, Copy, Debug)]
enum HingeStop {
    Lower { bias: f32 },
    Upper { bias: f32 },
}

/// Motor and limits of a hinge about its axis, stored out-of-line so hinges with no active motor
/// or limit pay zero twist payload in the inner velocity loop.
#[derive(Clone, Copy, Debug)]
struct PreparedTwist {
    axis: Vec3A,
    ia_axis: Vec3A,
    ib_axis: Vec3A,
    eff_mass: f32,
    /// Target velocity and largest impulse.
    motor: Option<(f32, f32)>,
    motor_impulse: f32,
    stop: Option<HingeStop>,
    stop_impulse: f32,
}

impl PreparedTwist {
    #[inline]
    fn solve(&mut self, v: &mut PairVelocity) {
        if let Some((target_vel, max_impulse)) = self.motor {
            let w_ax = (v.ang_b - v.ang_a).dot(self.axis);
            let delta = (target_vel - w_ax) * self.eff_mass;
            let next = (self.motor_impulse + delta).clamp(-max_impulse, max_impulse);
            let applied = next - self.motor_impulse;
            self.motor_impulse = next;
            v.ang_a -= self.ia_axis * applied;
            v.ang_b += self.ib_axis * applied;
        }
        if let Some(stop) = self.stop {
            let w_ax = (v.ang_b - v.ang_a).dot(self.axis);
            let next = match stop {
                HingeStop::Lower { bias } => {
                    (self.stop_impulse + -(w_ax + bias) * self.eff_mass).max(0.0)
                }
                HingeStop::Upper { bias } => {
                    (self.stop_impulse + -(w_ax + bias) * self.eff_mass).min(0.0)
                }
            };
            let applied = next - self.stop_impulse;
            self.stop_impulse = next;
            v.ang_a -= self.ia_axis * applied;
            v.ang_b += self.ib_axis * applied;
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct PreparedHinge {
    /// Pre-multiplied 2-DOF angular lock dual vectors: `lambda_i = -(ang_b - ang_a) · j_i`.
    j1: Vec3A,
    j2: Vec3A,
    /// Pre-multiplied `I⁻¹ · t_i` angular responses for the 2-DOF axis lock.
    ia_t1: Vec3A,
    ia_t2: Vec3A,
    ib_t1: Vec3A,
    ib_t2: Vec3A,
    /// Lever arms for the 3-DOF anchor lock.
    ra: Vec3A,
    rb: Vec3A,
    /// Pre-inverted symmetric 3×3 anchor effective mass matrix.
    anchor_inv_mass: Mat3A,
    /// Pre-multiplied `I_a⁻¹ [r_a]×` and `I_b⁻¹ [r_b]×` angular responses for the 3-DOF anchor lock.
    inv_ia_x_ra: Mat3A,
    inv_ib_x_rb: Mat3A,
    inv_ma: f32,
    inv_mb: f32,
    /// Index into `PreparedJoints::twists`, or `u32::MAX` when no motor or stop is active.
    twist_idx: u32,
}

impl PreparedHinge {
    /// `refs` are the local reference directions of [`StoredJoint::Hinge`] that measure twist.
    fn from_response(
        spec: &HingeJoint,
        refs: [Vec3; 3],
        limit_tan_window: Option<(f32, f32)>,
        response: PairResponse,
        rot_a: Quat,
        rot_b: Quat,
        h: f32,
    ) -> Option<(Self, Option<PreparedTwist>)> {
        let sum_inv_i = response.inv_ia + response.inv_ib;
        let a1_v3 = (rot_a * spec.local_axis_a).normalize_or(Vec3::Y);
        let t1_v3 = any_perpendicular_unit(a1_v3);
        let t2_v3 = a1_v3.cross(t1_v3).normalize_or(Vec3::Z);
        let a1 = Vec3A::from(a1_v3);
        let t1 = Vec3A::from(t1_v3);
        let t2 = Vec3A::from(t2_v3);

        let k_ax = a1.dot(sum_inv_i * a1);
        let twist = (k_ax > 1e-12)
            .then(|| {
                let stop = spec.limits.and_then(|(lo, hi)| {
                    let Err(angle) =
                        hinge_twist_inside_window(rot_a, rot_b, refs, limit_tan_window)
                    else {
                        return None;
                    };
                    let bias = |err: f32| if h > 1e-8 { (err / h) * 0.2 } else { 0.0 };
                    if angle <= lo {
                        let bias = bias((angle - lo).min(0.0));
                        Some(HingeStop::Lower { bias })
                    } else if angle >= hi {
                        let bias = bias((angle - hi).max(0.0));
                        Some(HingeStop::Upper { bias })
                    } else {
                        None
                    }
                });
                let motor = (spec.motor_max_impulse > 0.0)
                    .then_some((spec.motor_target_vel, spec.motor_max_impulse));
                (motor.is_some() || stop.is_some()).then(|| PreparedTwist {
                    axis: a1,
                    ia_axis: response.inv_ia * a1,
                    ib_axis: response.inv_ib * a1,
                    eff_mass: 1.0 / k_ax,
                    motor,
                    motor_impulse: 0.0,
                    stop,
                    stop_impulse: 0.0,
                })
            })
            .flatten();

        let ia_t1 = response.inv_ia * t1;
        let ia_t2 = response.inv_ia * t2;
        let ib_t1 = response.inv_ib * t1;
        let ib_t2 = response.inv_ib * t2;
        let sum_t1 = ia_t1 + ib_t1;
        let sum_t2 = ia_t2 + ib_t2;
        let across_mass = Symmetric2Inv::new(t1.dot(sum_t1), t1.dot(sum_t2), t2.dot(sum_t2));
        let j1 = t1 * across_mass.m11 + t2 * across_mass.m12;
        let j2 = t1 * across_mass.m12 + t2 * across_mass.m22;

        let (anchor_inv_mass, inv_ia_x_ra, inv_ib_x_rb) = point_to_point_inv_and_responses(
            response.inv_ma,
            response.inv_ia,
            response.ra,
            response.inv_mb,
            response.inv_ib,
            response.rb,
        );

        Some((
            Self {
                j1,
                j2,
                ia_t1,
                ia_t2,
                ib_t1,
                ib_t2,
                ra: response.ra,
                rb: response.rb,
                anchor_inv_mass,
                inv_ia_x_ra,
                inv_ib_x_rb,
                inv_ma: response.inv_ma,
                inv_mb: response.inv_mb,
                twist_idx: u32::MAX,
            },
            twist,
        ))
    }

    #[inline]
    fn solve(&self, v: &mut PairVelocity, twists: &mut [PreparedTwist]) {
        // 1. 2-DOF angular axis lock perpendicular to the hinge axis (2 dots + 4 NEON FMAs).
        let w_rel = v.ang_b - v.ang_a;
        let l1 = -w_rel.dot(self.j1);
        let l2 = -w_rel.dot(self.j2);
        v.ang_a -= self.ia_t1 * l1 + self.ia_t2 * l2;
        v.ang_b += self.ib_t1 * l1 + self.ib_t2 * l2;

        // 2. 1-DOF axial angular motor & limits (only when active).
        if self.twist_idx != u32::MAX {
            twists[self.twist_idx as usize].solve(v);
        }

        // 3. 3-DOF point-to-point anchor velocity lock solved last in each sweep.
        let v_rel = (v.lin_b + v.ang_b.cross(self.rb)) - (v.lin_a + v.ang_a.cross(self.ra));
        let p = self.anchor_inv_mass * (-v_rel);
        v.lin_a -= p * self.inv_ma;
        v.ang_a -= self.inv_ia_x_ra * p;
        v.lin_b += p * self.inv_mb;
        v.ang_b += self.inv_ib_x_rb * p;
    }
}

#[derive(Clone, Copy, Debug)]
struct PreparedDistanceEntry {
    slot_a: u32,
    slot_b: u32,
    joint: PreparedDistance,
}

#[derive(Clone, Copy, Debug)]
struct PreparedHingeEntry {
    slot_a: u32,
    slot_b: u32,
    joint: PreparedHinge,
}

#[cfg(test)]
const KIND_MASK: u32 = 0b11 << 30;
#[cfg(test)]
const KIND_DISTANCE: u32 = 0 << 30;
#[cfg(test)]
const KIND_HINGE: u32 = 1 << 30;
#[cfg(test)]
const KIND_CONE_TWIST: u32 = 2 << 30;

#[derive(Clone, Copy, Debug)]
enum VelJointRun {
    Distances(u32, u32),
    Hinges(u32, u32),
    ConeTwists(u32, u32),
}

/// Prepared velocity joints split by kind and stored contiguously in topological wave order so
/// PGS velocity iterations stream linearly across coalesced runs without strided cache misses or
/// per-joint tag branches.
#[derive(Default)]
pub(crate) struct PreparedJoints {
    distances: Vec<PreparedDistanceEntry>,
    hinges: Vec<PreparedHingeEntry>,
    cone_twists: Vec<PreparedConeTwist>,
    twists: Vec<PreparedTwist>,
    runs: Vec<VelJointRun>,
    #[cfg(test)]
    order: Vec<u32>,
    #[cfg(test)]
    order_waves: Vec<u32>,
    #[cfg(test)]
    order_scratch: Vec<u32>,
    #[cfg(test)]
    wave_counts: Vec<u32>,
    #[cfg(test)]
    distances_scratch: Vec<PreparedDistanceEntry>,
    #[cfg(test)]
    hinges_scratch: Vec<PreparedHingeEntry>,
    #[cfg(test)]
    cone_twists_scratch: Vec<PreparedConeTwist>,
}

impl PreparedJoints {
    #[inline]
    pub(crate) fn clear(&mut self) {
        self.distances.clear();
        self.hinges.clear();
        self.cone_twists.clear();
        self.twists.clear();
        self.runs.clear();
        #[cfg(test)]
        {
            self.order.clear();
            self.order_waves.clear();
        }
    }

    #[inline]
    fn push_distance_run(&mut self, idx: u32) {
        match self.runs.last_mut() {
            Some(VelJointRun::Distances(_, end)) if *end == idx => *end = idx + 1,
            _ => self.runs.push(VelJointRun::Distances(idx, idx + 1)),
        }
    }

    #[inline]
    fn push_hinge_run(&mut self, idx: u32) {
        match self.runs.last_mut() {
            Some(VelJointRun::Hinges(_, end)) if *end == idx => *end = idx + 1,
            _ => self.runs.push(VelJointRun::Hinges(idx, idx + 1)),
        }
    }

    #[inline]
    fn push_cone_twist_run(&mut self, idx: u32) {
        match self.runs.last_mut() {
            Some(VelJointRun::ConeTwists(_, end)) if *end == idx => *end = idx + 1,
            _ => self.runs.push(VelJointRun::ConeTwists(idx, idx + 1)),
        }
    }

    /// Prepares `joint` from precomputed [`SolverMass`] entries in pre-sorted topological wave order.
    #[inline]
    pub(crate) fn push_ordered(
        &mut self,
        joint: &StoredJoint,
        ma: &SolverMass,
        mb: &SolverMass,
        h: f32,
    ) {
        let (a, b) = joint.bodies();
        let slot_a = a.index();
        let slot_b = b.index();
        if slot_a == slot_b {
            return;
        }
        match joint {
            StoredJoint::Distance { spec } => {
                let Some(response) =
                    PairResponse::from_mass_only(ma, mb, spec.local_anchor_a, spec.local_anchor_b)
                else {
                    return;
                };
                if let Some(prepared) =
                    PreparedDistance::from_response(spec, response, ma.position, mb.position, h)
                {
                    let idx = self.distances.len() as u32;
                    self.distances.push(PreparedDistanceEntry {
                        slot_a: slot_a as u32,
                        slot_b: slot_b as u32,
                        joint: prepared,
                    });
                    self.push_distance_run(idx);
                }
            }
            StoredJoint::Hinge {
                spec,
                ref_perp_a1,
                ref_perp_a2,
                ref_perp_b1,
                limit_tan_window,
            } => {
                let Some(response) =
                    PairResponse::from_mass_only(ma, mb, spec.local_anchor_a, spec.local_anchor_b)
                else {
                    return;
                };
                let refs = [*ref_perp_a1, *ref_perp_a2, *ref_perp_b1];
                if let Some((mut prepared, twist)) = PreparedHinge::from_response(
                    spec,
                    refs,
                    *limit_tan_window,
                    response,
                    ma.rotation,
                    mb.rotation,
                    h,
                ) {
                    if let Some(tw) = twist {
                        prepared.twist_idx = self.twists.len() as u32;
                        self.twists.push(tw);
                    }
                    let idx = self.hinges.len() as u32;
                    self.hinges.push(PreparedHingeEntry {
                        slot_a: slot_a as u32,
                        slot_b: slot_b as u32,
                        joint: prepared,
                    });
                    self.push_hinge_run(idx);
                }
            }
            StoredJoint::ConeTwist(stored) => {
                if let Some(prepared) =
                    PreparedConeTwist::from_mass(stored, slot_a as u32, slot_b as u32, ma, mb, h)
                {
                    let idx = self.cone_twists.len() as u32;
                    self.cone_twists.push(prepared);
                    self.push_cone_twist_run(idx);
                }
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn push_from_mass(
        &mut self,
        joint: &StoredJoint,
        ma: &SolverMass,
        mb: &SolverMass,
        h: f32,
        wave: u32,
    ) {
        let prev_d = self.distances.len();
        let prev_h = self.hinges.len();
        let prev_c = self.cone_twists.len();
        self.push_ordered(joint, ma, mb, h);
        if self.distances.len() > prev_d {
            self.order.push((prev_d as u32) | KIND_DISTANCE);
            self.order_waves.push(wave);
        } else if self.hinges.len() > prev_h {
            self.order.push((prev_h as u32) | KIND_HINGE);
            self.order_waves.push(wave);
        } else if self.cone_twists.len() > prev_c {
            self.order.push((prev_c as u32) | KIND_CONE_TWIST);
            self.order_waves.push(wave);
        }
    }

    /// Stable counting-sorts prepared joints by topological wave and compacts `distances` and
    /// `hinges` into contiguous wave order (test helper verifying parity with pre-sorted push).
    #[cfg(test)]
    pub(crate) fn finalize_waves(&mut self, max_wave: u32) {
        let n = self.order.len();
        if n <= 1 || max_wave == 0 {
            return;
        }
        let buckets = (max_wave as usize) + 1;
        self.wave_counts.clear();
        self.wave_counts.resize(buckets, 0);
        for &w in &self.order_waves {
            self.wave_counts[w as usize] += 1;
        }
        let mut sum = 0_u32;
        for c in &mut self.wave_counts {
            let cur = *c;
            *c = sum;
            sum += cur;
        }
        self.order_scratch.resize(n, 0);
        for (&tag, &w) in self.order.iter().zip(self.order_waves.iter()) {
            let pos = &mut self.wave_counts[w as usize];
            self.order_scratch[*pos as usize] = tag;
            *pos += 1;
        }
        std::mem::swap(&mut self.order, &mut self.order_scratch);

        self.distances_scratch.clear();
        self.distances_scratch.reserve(self.distances.len());
        self.hinges_scratch.clear();
        self.hinges_scratch.reserve(self.hinges.len());
        self.cone_twists_scratch.clear();
        self.cone_twists_scratch.reserve(self.cone_twists.len());
        self.runs.clear();
        for idx in 0..self.order.len() {
            let tag = self.order[idx];
            let kind = tag & KIND_MASK;
            let payload_idx = (tag & !KIND_MASK) as usize;
            if kind == KIND_HINGE {
                let new_idx = self.hinges_scratch.len() as u32;
                self.hinges_scratch.push(self.hinges[payload_idx]);
                self.push_hinge_run(new_idx);
            } else if kind == KIND_CONE_TWIST {
                let new_idx = self.cone_twists_scratch.len() as u32;
                self.cone_twists_scratch.push(self.cone_twists[payload_idx]);
                self.push_cone_twist_run(new_idx);
            } else {
                let new_idx = self.distances_scratch.len() as u32;
                self.distances_scratch.push(self.distances[payload_idx]);
                self.push_distance_run(new_idx);
            }
        }
        std::mem::swap(&mut self.distances, &mut self.distances_scratch);
        std::mem::swap(&mut self.hinges, &mut self.hinges_scratch);
        std::mem::swap(&mut self.cone_twists, &mut self.cone_twists_scratch);
    }

    /// Runs one velocity iteration across all prepared joints in contiguous wave runs.
    pub(crate) fn solve_all(&mut self, vel_bodies: &mut [SolverVel]) {
        let len = vel_bodies.len();
        if self.runs.is_empty() || len == 0 {
            return;
        }
        let vel_mask = if len.is_power_of_two() {
            len - 1
        } else {
            usize::MAX
        };
        let distances = self.distances.as_mut_slice();
        let hinges = self.hinges.as_slice();
        let cone_twists = self.cone_twists.as_mut_slice();
        let twists = self.twists.as_mut_slice();
        for &run in &self.runs {
            match run {
                VelJointRun::Hinges(start, end) => {
                    for entry in &hinges[start as usize..end as usize] {
                        let ia = (entry.slot_a as usize) & vel_mask;
                        let ib = (entry.slot_b as usize) & vel_mask;
                        if vel_mask == usize::MAX && (ia >= len || ib >= len) {
                            continue;
                        }
                        let mut v = PairVelocity {
                            lin_a: Vec3A::from_vec4(vel_bodies[ia].lin_vel),
                            ang_a: Vec3A::from_vec4(vel_bodies[ia].ang_vel),
                            lin_b: Vec3A::from_vec4(vel_bodies[ib].lin_vel),
                            ang_b: Vec3A::from_vec4(vel_bodies[ib].ang_vel),
                        };
                        entry.joint.solve(&mut v, twists);
                        if entry.joint.inv_ma > 0.0 {
                            vel_bodies[ia].lin_vel = Vec4::from((v.lin_a, 0.0));
                            vel_bodies[ia].ang_vel = Vec4::from((v.ang_a, 0.0));
                        }
                        if entry.joint.inv_mb > 0.0 {
                            vel_bodies[ib].lin_vel = Vec4::from((v.lin_b, 0.0));
                            vel_bodies[ib].ang_vel = Vec4::from((v.ang_b, 0.0));
                        }
                    }
                }
                VelJointRun::ConeTwists(start, end) => {
                    for entry in &mut cone_twists[start as usize..end as usize] {
                        let ia = (entry.slot_a as usize) & vel_mask;
                        let ib = (entry.slot_b as usize) & vel_mask;
                        if vel_mask == usize::MAX && (ia >= len || ib >= len) {
                            continue;
                        }
                        let mut lin_a = Vec3A::from_vec4(vel_bodies[ia].lin_vel);
                        let mut ang_a = Vec3A::from_vec4(vel_bodies[ia].ang_vel);
                        let mut lin_b = Vec3A::from_vec4(vel_bodies[ib].lin_vel);
                        let mut ang_b = Vec3A::from_vec4(vel_bodies[ib].ang_vel);
                        entry.solve(&mut lin_a, &mut ang_a, &mut lin_b, &mut ang_b);
                        if entry.inv_ma > 0.0 {
                            vel_bodies[ia].lin_vel = Vec4::from((lin_a, 0.0));
                            vel_bodies[ia].ang_vel = Vec4::from((ang_a, 0.0));
                        }
                        if entry.inv_mb > 0.0 {
                            vel_bodies[ib].lin_vel = Vec4::from((lin_b, 0.0));
                            vel_bodies[ib].ang_vel = Vec4::from((ang_b, 0.0));
                        }
                    }
                }
                VelJointRun::Distances(start, end) => {
                    for entry in &mut distances[start as usize..end as usize] {
                        let ia = (entry.slot_a as usize) & vel_mask;
                        let ib = (entry.slot_b as usize) & vel_mask;
                        if vel_mask == usize::MAX && (ia >= len || ib >= len) {
                            continue;
                        }
                        let mut v = PairVelocity {
                            lin_a: Vec3A::from_vec4(vel_bodies[ia].lin_vel),
                            ang_a: Vec3A::from_vec4(vel_bodies[ia].ang_vel),
                            lin_b: Vec3A::from_vec4(vel_bodies[ib].lin_vel),
                            ang_b: Vec3A::from_vec4(vel_bodies[ib].ang_vel),
                        };
                        entry.joint.solve(&mut v);
                        if entry.joint.inv_ma > 0.0 {
                            vel_bodies[ia].lin_vel = Vec4::from((v.lin_a, 0.0));
                            vel_bodies[ia].ang_vel = Vec4::from((v.ang_a, 0.0));
                        }
                        if entry.joint.inv_mb > 0.0 {
                            vel_bodies[ib].lin_vel = Vec4::from((v.lin_b, 0.0));
                            vel_bodies[ib].ang_vel = Vec4::from((v.ang_b, 0.0));
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
#[derive(Clone, Copy, Debug)]
enum PreparedKind {
    Distance(PreparedDistance),
    Hinge(PreparedHinge, Option<PreparedTwist>),
    ConeTwist(PreparedConeTwist),
}

/// One joint, ready for the velocity iterations of a substep (test helper).
#[cfg(test)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct PreparedJoint {
    slot_a: usize,
    slot_b: usize,
    kind: PreparedKind,
}

#[cfg(test)]
impl PreparedJoint {
    /// Prepares `joint` between the bodies `ba` and `bb` for a substep of `h` seconds. `None` when
    /// it cannot change a velocity: neither body can move, or the joint is slack.
    pub(crate) fn new(joint: &StoredJoint, ba: &RigidBody, bb: &RigidBody, h: f32) -> Option<Self> {
        let (a, b) = joint.bodies();
        if a.index() == b.index() {
            return None;
        }
        let kind = match joint {
            StoredJoint::Distance { spec } => {
                let response = PairResponse::new(ba, bb, spec.local_anchor_a, spec.local_anchor_b)?;
                PreparedKind::Distance(PreparedDistance::from_response(
                    spec,
                    response,
                    ba.position,
                    bb.position,
                    h,
                )?)
            }
            StoredJoint::Hinge {
                spec,
                ref_perp_a1,
                ref_perp_a2,
                ref_perp_b1,
                limit_tan_window,
            } => {
                let response = PairResponse::new(ba, bb, spec.local_anchor_a, spec.local_anchor_b)?;
                let refs = [*ref_perp_a1, *ref_perp_a2, *ref_perp_b1];
                let (mut hinge, twist) = PreparedHinge::from_response(
                    spec,
                    refs,
                    *limit_tan_window,
                    response,
                    ba.rotation,
                    bb.rotation,
                    h,
                )?;
                if twist.is_some() {
                    hinge.twist_idx = 0;
                }
                PreparedKind::Hinge(hinge, twist)
            }
            StoredJoint::ConeTwist(stored) => {
                let ma = SolverMass {
                    position: ba.position,
                    inv_mass: ba.solver_inv_mass(),
                    rotation: ba.rotation,
                    restitution: ba.restitution,
                    friction: ba.friction,
                    sleeping_or_non_dynamic: ba.sleeping,
                    alive: true,
                    inv_inertia: Mat3A::from(ba.solver_world_inv_inertia()),
                };
                let mb = SolverMass {
                    position: bb.position,
                    inv_mass: bb.solver_inv_mass(),
                    rotation: bb.rotation,
                    restitution: bb.restitution,
                    friction: bb.friction,
                    sleeping_or_non_dynamic: bb.sleeping,
                    alive: true,
                    inv_inertia: Mat3A::from(bb.solver_world_inv_inertia()),
                };
                PreparedKind::ConeTwist(PreparedConeTwist::from_mass(
                    stored,
                    a.index() as u32,
                    b.index() as u32,
                    &ma,
                    &mb,
                    h,
                )?)
            }
        };
        Some(Self {
            slot_a: a.index(),
            slot_b: b.index(),
            kind,
        })
    }

    /// Runs one velocity iteration of this joint on `vel_bodies`, indexed by body slot.
    #[inline]
    pub(crate) fn solve(&mut self, vel_bodies: &mut [SolverVel]) {
        let Ok([va, vb]) = vel_bodies.get_disjoint_mut([self.slot_a, self.slot_b]) else {
            return;
        };
        let mut v = PairVelocity {
            lin_a: Vec3A::from_vec4(va.lin_vel),
            ang_a: Vec3A::from_vec4(va.ang_vel),
            lin_b: Vec3A::from_vec4(vb.lin_vel),
            ang_b: Vec3A::from_vec4(vb.ang_vel),
        };
        match &mut self.kind {
            PreparedKind::Distance(joint) => joint.solve(&mut v),
            PreparedKind::Hinge(joint, twist) => {
                if let Some(tw) = twist.as_mut() {
                    joint.solve(&mut v, core::slice::from_mut(tw));
                } else {
                    joint.solve(&mut v, &mut []);
                }
            }
            PreparedKind::ConeTwist(joint) => {
                joint.solve(&mut v.lin_a, &mut v.ang_a, &mut v.lin_b, &mut v.ang_b);
            }
        }
        va.lin_vel = Vec4::from((v.lin_a, 0.0));
        va.ang_vel = Vec4::from((v.ang_a, 0.0));
        vb.lin_vel = Vec4::from((v.lin_b, 0.0));
        vb.ang_vel = Vec4::from((v.ang_b, 0.0));
    }
}

#[cfg(test)]
mod tests;
