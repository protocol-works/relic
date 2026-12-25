//! Velocity solving of joints. Everything that depends only on the poses and masses of the two
//! bodies is worked out once per substep, because velocity iterations do not move them.

use glam::{Mat3, Vec2, Vec3, Vec4};

use super::{
    DistanceJoint, HingeJoint, Linear3, StoredJoint, Symmetric2, effective_inv_mass_along,
    hinge_twist_angle, point_to_point_mass_matrix,
};
use crate::body::RigidBody;
use crate::collide::any_perpendicular_unit;
use crate::solver::SolverVel;

/// Velocities of the two bodies of a joint while it is solved.
struct PairVelocity {
    lin_a: Vec3,
    ang_a: Vec3,
    lin_b: Vec3,
    ang_b: Vec3,
}

/// How impulses at the two anchors change the velocities of the two bodies.
#[derive(Clone, Copy, Debug)]
struct PairResponse {
    inv_ma: f32,
    inv_mb: f32,
    inv_ia: Mat3,
    inv_ib: Mat3,
    ra: Vec3,
    rb: Vec3,
}

impl PairResponse {
    /// `None` when neither body can be moved.
    fn new(ba: &RigidBody, bb: &RigidBody, anchor_a: Vec3, anchor_b: Vec3) -> Option<Self> {
        let inv_ma = ba.solver_inv_mass();
        let inv_mb = bb.solver_inv_mass();
        if inv_ma + inv_mb <= 0.0 {
            return None;
        }
        Some(Self {
            inv_ma,
            inv_mb,
            inv_ia: ba.solver_world_inv_inertia(),
            inv_ib: bb.solver_world_inv_inertia(),
            ra: ba.rotation * anchor_a,
            rb: bb.rotation * anchor_b,
        })
    }

    /// Velocity of anchor `b` relative to anchor `a`.
    #[inline]
    fn anchor_velocity(&self, v: &PairVelocity) -> Vec3 {
        (v.lin_b + v.ang_b.cross(self.rb)) - (v.lin_a + v.ang_a.cross(self.ra))
    }

    #[inline]
    fn apply_at_anchors(&self, v: &mut PairVelocity, p: Vec3) {
        v.lin_a -= p * self.inv_ma;
        v.ang_a -= self.inv_ia * self.ra.cross(p);
        v.lin_b += p * self.inv_mb;
        v.ang_b += self.inv_ib * self.rb.cross(p);
    }

    #[inline]
    fn apply_angular(&self, v: &mut PairVelocity, p: Vec3) {
        v.ang_a -= self.inv_ia * p;
        v.ang_b += self.inv_ib * p;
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
    response: PairResponse,
    /// Unit direction from anchor `a` to anchor `b`.
    direction: Vec3,
    eff_mass: f32,
    mode: DistanceMode,
    impulse: f32,
}

impl PreparedDistance {
    /// `None` when the joint exerts nothing this substep, such as a slack rope.
    fn new(spec: &DistanceJoint, ba: &RigidBody, bb: &RigidBody, h: f32) -> Option<Self> {
        let response = PairResponse::new(ba, bb, spec.local_anchor_a, spec.local_anchor_b)?;
        let d = (bb.position + response.rb) - (ba.position + response.ra);
        let dist = d.length();
        let direction = if dist > 1e-6 { d / dist } else { Vec3::Y };
        let k = effective_inv_mass_along(
            response.inv_ma,
            response.inv_ia,
            response.ra,
            response.inv_mb,
            response.inv_ib,
            response.rb,
            direction,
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
        Some(Self {
            response,
            direction,
            eff_mass,
            mode,
            impulse: 0.0,
        })
    }

    #[inline]
    fn solve(&mut self, v: &mut PairVelocity) {
        let vn = self.response.anchor_velocity(v).dot(self.direction);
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
        self.response.apply_at_anchors(v, self.direction * applied);
    }
}

/// Which twist limit a hinge has reached.
#[derive(Clone, Copy, Debug)]
enum HingeStop {
    Lower { bias: f32 },
    Upper { bias: f32 },
}

/// Motor and limits of a hinge about its axis.
#[derive(Clone, Copy, Debug)]
struct PreparedTwist {
    eff_mass: f32,
    /// Target velocity and largest impulse.
    motor: Option<(f32, f32)>,
    motor_impulse: f32,
    stop: Option<HingeStop>,
    stop_impulse: f32,
}

#[derive(Clone, Copy, Debug)]
struct PreparedHinge {
    response: PairResponse,
    /// World hinge axis and two directions across it.
    axis: Vec3,
    across: [Vec3; 2],
    across_mass: Symmetric2,
    twist: Option<PreparedTwist>,
    anchor_mass: Linear3,
}

impl PreparedHinge {
    /// `refs` are the local reference directions of [`StoredJoint::Hinge`] that measure twist.
    fn new(
        spec: &HingeJoint,
        refs: [Vec3; 3],
        ba: &RigidBody,
        bb: &RigidBody,
        h: f32,
    ) -> Option<Self> {
        let response = PairResponse::new(ba, bb, spec.local_anchor_a, spec.local_anchor_b)?;
        let sum_inv_i = response.inv_ia + response.inv_ib;
        let a1 = (ba.rotation * spec.local_axis_a).normalize_or(Vec3::Y);
        let t1 = any_perpendicular_unit(a1);
        let t2 = a1.cross(t1).normalize_or(Vec3::Z);

        let k_ax = a1.dot(sum_inv_i * a1);
        let twist = (k_ax > 1e-12).then(|| {
            let stop = spec.limits.and_then(|(lo, hi)| {
                let [a1, a2, b1] = refs;
                let angle = hinge_twist_angle(ba.rotation, bb.rotation, a1, a2, b1);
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
            PreparedTwist {
                eff_mass: 1.0 / k_ax,
                motor: (spec.motor_max_impulse > 0.0)
                    .then_some((spec.motor_target_vel, spec.motor_max_impulse)),
                motor_impulse: 0.0,
                stop,
                stop_impulse: 0.0,
            }
        });

        Some(Self {
            response,
            axis: a1,
            across: [t1, t2],
            across_mass: Symmetric2::new(
                t1.dot(sum_inv_i * t1),
                t1.dot(sum_inv_i * t2),
                t2.dot(sum_inv_i * t2),
            ),
            twist,
            anchor_mass: Linear3::new(point_to_point_mass_matrix(
                response.inv_ma,
                response.inv_ia,
                response.ra,
                response.inv_mb,
                response.inv_ib,
                response.rb,
            )),
        })
    }

    #[inline]
    fn solve(&mut self, v: &mut PairVelocity) {
        // 1. 2-DOF angular axis lock perpendicular to the hinge axis (solved before the 3-DOF
        //    anchor so the final point-to-point solve compensates any linear anchor shift from
        //    angular impulses).
        let [t1, t2] = self.across;
        let w_rel = v.ang_b - v.ang_a;
        let rhs = Vec2::new(-w_rel.dot(t1), -w_rel.dot(t2));
        let lambda = self.across_mass.solve(rhs);
        self.response
            .apply_angular(v, t1 * lambda.x + t2 * lambda.y);

        // 2. 1-DOF axial angular motor & limits.
        if let Some(twist) = &mut self.twist {
            if let Some((target_vel, max_impulse)) = twist.motor {
                let w_ax = (v.ang_b - v.ang_a).dot(self.axis);
                let delta = (target_vel - w_ax) * twist.eff_mass;
                let next = (twist.motor_impulse + delta).clamp(-max_impulse, max_impulse);
                let applied = next - twist.motor_impulse;
                twist.motor_impulse = next;
                self.response.apply_angular(v, self.axis * applied);
            }
            if let Some(stop) = twist.stop {
                let w_ax = (v.ang_b - v.ang_a).dot(self.axis);
                let next = match stop {
                    HingeStop::Lower { bias } => {
                        (twist.stop_impulse + -(w_ax + bias) * twist.eff_mass).max(0.0)
                    }
                    HingeStop::Upper { bias } => {
                        (twist.stop_impulse + -(w_ax + bias) * twist.eff_mass).min(0.0)
                    }
                };
                let applied = next - twist.stop_impulse;
                twist.stop_impulse = next;
                self.response.apply_angular(v, self.axis * applied);
            }
        }

        // 3. 3-DOF point-to-point anchor velocity lock solved last in each sweep.
        let v_rel = self.response.anchor_velocity(v);
        let p = self.anchor_mass.solve(-v_rel);
        self.response.apply_at_anchors(v, p);
    }
}

#[derive(Clone, Copy, Debug)]
enum PreparedKind {
    Distance(PreparedDistance),
    Hinge(PreparedHinge),
}

/// One joint, ready for the velocity iterations of a substep.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PreparedJoint {
    slot_a: usize,
    slot_b: usize,
    kind: PreparedKind,
}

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
                PreparedKind::Distance(PreparedDistance::new(spec, ba, bb, h)?)
            }
            StoredJoint::Hinge {
                spec,
                ref_perp_a1,
                ref_perp_a2,
                ref_perp_b1,
            } => {
                let refs = [*ref_perp_a1, *ref_perp_a2, *ref_perp_b1];
                PreparedKind::Hinge(PreparedHinge::new(spec, refs, ba, bb, h)?)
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
            lin_a: va.lin_vel.truncate(),
            ang_a: va.ang_vel.truncate(),
            lin_b: vb.lin_vel.truncate(),
            ang_b: vb.ang_vel.truncate(),
        };
        match &mut self.kind {
            PreparedKind::Distance(joint) => joint.solve(&mut v),
            PreparedKind::Hinge(joint) => joint.solve(&mut v),
        }
        va.lin_vel = Vec4::from((v.lin_a, 0.0));
        va.ang_vel = Vec4::from((v.ang_a, 0.0));
        vb.lin_vel = Vec4::from((v.lin_b, 0.0));
        vb.ang_vel = Vec4::from((v.ang_b, 0.0));
    }
}

#[cfg(test)]
mod tests;
