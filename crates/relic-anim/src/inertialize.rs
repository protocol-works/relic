//! Critically-damped spring inertialization ([`Inertializer`], [`BoneInertialState`]).
//!
//! Implements David Bollo (GDC 2018) / Daniel Holden ("Spring-It-On") single-clip transition
//! blending: on an instant animation switch, [`Inertializer::transition`] captures the pose and
//! velocity discontinuity `(pos_offset, pos_vel, rot_offset_axis_angle, rot_vel)` between the
//! motion shown so far and the newly selected one, then analytically decays those offsets toward
//! zero using a critically-damped spring parameterized by `half_life`. The velocity of the new
//! motion counts: switching to a clip that does the same thing changes nothing.
//!
//! Only **one** target clip is evaluated per frame, and rapid mid-transition re-interrupts preserve
//! both `C^0` pose and `C^1` velocity continuity with zero popping and zero steady-state allocations.

use glam::Vec3;

use crate::math::{
    decay_spring_damper_exact_vec3, quat_abs, quat_from_scaled_angle_axis, quat_log,
    safe_normalize_quat,
};
use crate::pose::LocalPose;
use crate::pose_motion::{BoneMotion, PoseMotion};

/// Default inertialization decay half-life in seconds (`90 ms` — crisp locomotion/action transitions).
pub const DEFAULT_INERTIAL_HALF_LIFE: f32 = 0.09;

const SETTLE_OFFSET_SQ_EPS: f32 = 1e-10;
const SETTLE_VEL_SQ_EPS: f32 = 1e-8;

/// Per-bone decaying position, rotation (scaled axis-angle), and scale spring state.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BoneInertialState {
    /// Decaying local translation offset (`displayed_pos - target_pos`).
    pub pos_offset: Vec3,
    /// Rate of change of [`Self::pos_offset`] in units/second.
    pub pos_vel: Vec3,
    /// Decaying local rotation offset in scaled axis-angle form (`axis * angle_rad`).
    pub rot_offset_axis_angle: Vec3,
    /// Angular velocity of [`Self::rot_offset_axis_angle`] in radians/second.
    pub rot_vel: Vec3,
    /// Decaying local scale offset (`displayed_scale - target_scale`).
    pub scale_offset: Vec3,
    /// Rate of change of [`Self::scale_offset`] in scale-units/second.
    pub scale_vel: Vec3,
}

impl BoneInertialState {
    /// Returns `true` once all offsets and velocities have decayed below perceptual epsilon.
    #[inline]
    pub fn is_settled(&self) -> bool {
        self.pos_offset.length_squared() <= SETTLE_OFFSET_SQ_EPS
            && self.pos_vel.length_squared() <= SETTLE_VEL_SQ_EPS
            && self.rot_offset_axis_angle.length_squared() <= SETTLE_OFFSET_SQ_EPS
            && self.rot_vel.length_squared() <= SETTLE_VEL_SQ_EPS
            && self.scale_offset.length_squared() <= SETTLE_OFFSET_SQ_EPS
            && self.scale_vel.length_squared() <= SETTLE_VEL_SQ_EPS
    }
}

/// Critically-damped spring pose inertializer across all bones of a [`crate::Rig`].
#[derive(Clone, Debug, PartialEq)]
pub struct Inertializer {
    bones: Vec<BoneInertialState>,
    half_life: f32,
    active: bool,
}

impl Default for Inertializer {
    fn default() -> Self {
        Self::new(0, DEFAULT_INERTIAL_HALF_LIFE)
    }
}

impl Inertializer {
    /// Creates an inactive inertializer preallocated for `bone_count` bones with `half_life` seconds.
    pub fn new(bone_count: usize, half_life: f32) -> Self {
        Self {
            bones: vec![BoneInertialState::default(); bone_count],
            half_life: sanitize_half_life(half_life),
            active: false,
        }
    }

    /// Updates the decay `half_life` in seconds (`> 0.0`).
    #[inline]
    pub fn set_half_life(&mut self, half_life: f32) {
        self.half_life = sanitize_half_life(half_life);
    }

    /// Builder setting `half_life` in seconds (`> 0.0`).
    #[inline]
    #[must_use]
    pub fn with_half_life(mut self, half_life: f32) -> Self {
        self.set_half_life(half_life);
        self
    }

    /// Current decay half-life in seconds.
    #[inline]
    pub fn half_life(&self) -> f32 {
        self.half_life
    }

    /// Returns `true` when all spring offsets have settled to zero (`0%` idle overhead).
    #[inline]
    pub fn is_settled(&self) -> bool {
        !self.active
    }

    /// Per-bone inertial spring states.
    #[inline]
    pub fn bone_states(&self) -> &[BoneInertialState] {
        &self.bones
    }

    /// Immediately clears all active offsets and velocities.
    pub fn reset(&mut self) {
        for b in &mut self.bones {
            *b = BoneInertialState::default();
        }
        self.active = false;
    }

    /// Captures how far apart `from`, the motion shown so far, and `to`, the new one, are in pose
    /// and in velocity.
    ///
    /// Calling [`Self::apply`] right afterwards reproduces the pose of `from`, and the motion goes
    /// on at its velocity. Since what was shown includes any offset that is still decaying, a new
    /// transition may interrupt a running one.
    pub fn transition(&mut self, from: PoseMotion<'_>, to: PoseMotion<'_>) {
        self.bones.clear();
        self.bones
            .extend(from.bones().zip(to.bones()).map(|(from, to)| {
                let (rot_offset_axis_angle, rot_vel) = rotation_offset(&from, &to);
                BoneInertialState {
                    pos_offset: from.position - to.position,
                    pos_vel: from.velocity - to.velocity,
                    rot_offset_axis_angle,
                    rot_vel,
                    scale_offset: from.scale - to.scale,
                    scale_vel: from.scale_velocity - to.scale_velocity,
                }
            }));
        self.active = self.bones.iter().any(|b| !b.is_settled());
    }

    /// Analytically advances all active spring offsets by `dt` seconds without modifying a pose.
    pub fn update(&mut self, dt: f32) {
        if !self.active || !dt.is_finite() || dt <= 0.0 {
            return;
        }
        let hl = self.half_life;
        let mut any_active = false;
        for b in &mut self.bones {
            if b.is_settled() {
                *b = BoneInertialState::default();
                continue;
            }
            let (po, pv) = decay_spring_damper_exact_vec3(b.pos_offset, b.pos_vel, hl, dt);
            let (ro, rv) =
                decay_spring_damper_exact_vec3(b.rot_offset_axis_angle, b.rot_vel, hl, dt);
            let (so, sv) = decay_spring_damper_exact_vec3(b.scale_offset, b.scale_vel, hl, dt);
            b.pos_offset = po;
            b.pos_vel = pv;
            b.rot_offset_axis_angle = ro;
            b.rot_vel = rv;
            b.scale_offset = so;
            b.scale_vel = sv;
            if b.is_settled() {
                *b = BoneInertialState::default();
            } else {
                any_active = true;
            }
        }
        self.active = any_active;
    }

    /// Applies the current decaying offsets onto `pose` in place (`0` allocations; no-op when settled).
    pub fn apply(&self, pose: &mut LocalPose) {
        if !self.active {
            return;
        }
        let tfs = pose.transforms_mut();
        let n = tfs.len().min(self.bones.len());
        for (tf, b) in tfs.iter_mut().zip(self.bones.iter()).take(n) {
            tf.position += b.pos_offset;
            if b.rot_offset_axis_angle.length_squared() > SETTLE_OFFSET_SQ_EPS {
                let q_off = quat_from_scaled_angle_axis(b.rot_offset_axis_angle);
                tf.rotation = safe_normalize_quat(q_off * tf.rotation);
            }
            tf.scale += b.scale_offset;
        }
    }

    /// Advances the spring decay by `dt` seconds and applies the remaining offsets onto `pose`.
    #[inline]
    pub fn update_and_apply(&mut self, dt: f32, pose: &mut LocalPose) {
        self.update(dt);
        self.apply(pose);
    }
}

/// Turn that leads from `to` to `from`, as a scaled axis, and how fast it changes.
fn rotation_offset(from: &BoneMotion, to: &BoneMotion) -> (Vec3, Vec3) {
    /// Seconds over which the change is measured.
    const STEP: f32 = 0.01;
    let offset = quat_abs(from.rotation * to.rotation.conjugate());
    let next = quat_from_scaled_angle_axis(from.spin * STEP)
        * offset
        * quat_from_scaled_angle_axis(to.spin * STEP).conjugate();
    // The same side as before, or an offset of about half a turn would flip over.
    let next = if next.dot(offset) < 0.0 { -next } else { next };
    let start = quat_log(offset);
    (start, (quat_log(next) - start) / STEP)
}

#[inline]
fn sanitize_half_life(half_life: f32) -> f32 {
    if half_life.is_finite() {
        half_life.max(1e-4)
    } else {
        DEFAULT_INERTIAL_HALF_LIFE
    }
}
