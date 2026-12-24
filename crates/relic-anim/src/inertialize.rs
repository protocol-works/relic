//! Critically-damped spring inertialization ([`Inertializer`], [`BoneInertialState`]).
//!
//! Implements David Bollo (GDC 2018) / Daniel Holden ("Spring-It-On") single-clip transition
//! blending: on an instant animation switch, [`Inertializer::transition`] captures the pose and
//! velocity discontinuity `(pos_offset, pos_vel, rot_offset_axis_angle, rot_vel)` between the
//! outgoing displayed pose and the newly selected target pose, then analytically decays those
//! offsets toward zero using a critically-damped spring parameterized by `half_life`.
//!
//! Only **one** target clip is evaluated per frame, and rapid mid-transition re-interrupts preserve
//! both `C^0` pose and `C^1` velocity continuity with zero popping and zero steady-state allocations.

use glam::Vec3;

use crate::math::{
    decay_spring_damper_exact_vec3, quat_abs, quat_from_scaled_angle_axis,
    quat_to_scaled_angle_axis, safe_normalize_quat,
};
use crate::pose::LocalPose;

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

    /// Captures the pose and velocity discontinuity when transitioning instantaneously from
    /// `prev_pose` (the previous frame's displayed pose, preceded by `prev_prev_pose` `prev_dt`
    /// seconds earlier) to `new_pose` (the newly selected animation's pose at the transition instant).
    ///
    /// Calling [`Self::apply`] immediately after `transition` (at `dt = 0`) reproduces `prev_pose`
    /// without any discontinuity, including on rapid mid-transition re-interrupts.
    pub fn transition(
        &mut self,
        prev_pose: &LocalPose,
        prev_prev_pose: &LocalPose,
        prev_dt: f32,
        new_pose: &LocalPose,
    ) {
        let n = new_pose.bone_count();
        if self.bones.len() != n {
            self.bones.resize(n, BoneInertialState::default());
        }
        let inv_dt = if prev_dt.is_finite() && prev_dt > 1e-6 {
            1.0 / prev_dt
        } else {
            0.0
        };

        let prev_tfs = prev_pose.transforms();
        let prev2_tfs = prev_prev_pose.transforms();
        let new_tfs = new_pose.transforms();

        let mut any_active = false;
        for (i, &new_tf) in new_tfs.iter().enumerate().take(n) {
            let prev_tf = prev_tfs.get(i).copied().unwrap_or(new_tf);
            let prev2_tf = prev2_tfs.get(i).copied().unwrap_or(prev_tf);

            let pos_offset = prev_tf.position - new_tf.position;
            let pos_vel = (prev_tf.position - prev2_tf.position) * inv_dt;

            // Rotation offset q_off satisfies q_off * new_rot == prev_rot.
            let q_off =
                quat_abs(prev_tf.rotation * safe_normalize_quat(new_tf.rotation).conjugate());
            let rot_offset_axis_angle = quat_to_scaled_angle_axis(q_off);

            let q_vel_step =
                quat_abs(prev_tf.rotation * safe_normalize_quat(prev2_tf.rotation).conjugate());
            let rot_vel = quat_to_scaled_angle_axis(q_vel_step) * inv_dt;

            let scale_offset = prev_tf.scale - new_tf.scale;
            let scale_vel = (prev_tf.scale - prev2_tf.scale) * inv_dt;

            let state = BoneInertialState {
                pos_offset,
                pos_vel,
                rot_offset_axis_angle,
                rot_vel,
                scale_offset,
                scale_vel,
            };
            if !state.is_settled() {
                any_active = true;
            }
            self.bones[i] = state;
        }
        self.active = any_active;
    }

    /// Variant of [`Self::transition`] for callers passing **un-inertialized** raw source poses
    /// (`raw_prev_source`, `raw_prev_prev_source`): folds any still-active offset and velocity in
    /// `self` onto `raw_prev_source` before computing the new discontinuity against `new_pose`.
    pub fn transition_from_raw_source(
        &mut self,
        raw_prev_source: &LocalPose,
        raw_prev_prev_source: &LocalPose,
        prev_dt: f32,
        new_pose: &LocalPose,
    ) {
        if !self.active {
            self.transition(raw_prev_source, raw_prev_prev_source, prev_dt, new_pose);
            return;
        }
        let n = new_pose.bone_count();
        if self.bones.len() != n {
            self.bones.resize(n, BoneInertialState::default());
        }
        let inv_dt = if prev_dt.is_finite() && prev_dt > 1e-6 {
            1.0 / prev_dt
        } else {
            0.0
        };

        let prev_tfs = raw_prev_source.transforms();
        let prev2_tfs = raw_prev_prev_source.transforms();
        let new_tfs = new_pose.transforms();

        let mut any_active = false;
        for (i, &new_tf) in new_tfs.iter().enumerate().take(n) {
            let cur = self.bones[i];
            let prev_src = prev_tfs.get(i).copied().unwrap_or(new_tf);
            let prev2_src = prev2_tfs.get(i).copied().unwrap_or(prev_src);

            let displayed_pos = prev_src.position + cur.pos_offset;
            let pos_offset = displayed_pos - new_tf.position;
            let pos_vel = (prev_src.position - prev2_src.position) * inv_dt + cur.pos_vel;

            let cur_q_off = quat_from_scaled_angle_axis(cur.rot_offset_axis_angle);
            let displayed_rot = safe_normalize_quat(cur_q_off * prev_src.rotation);
            let q_off = quat_abs(displayed_rot * safe_normalize_quat(new_tf.rotation).conjugate());
            let rot_offset_axis_angle = quat_to_scaled_angle_axis(q_off);

            let q_src_step =
                quat_abs(prev_src.rotation * safe_normalize_quat(prev2_src.rotation).conjugate());
            let rot_vel = quat_to_scaled_angle_axis(q_src_step) * inv_dt + cur.rot_vel;

            let displayed_scale = prev_src.scale + cur.scale_offset;
            let scale_offset = displayed_scale - new_tf.scale;
            let scale_vel = (prev_src.scale - prev2_src.scale) * inv_dt + cur.scale_vel;

            let state = BoneInertialState {
                pos_offset,
                pos_vel,
                rot_offset_axis_angle,
                rot_vel,
                scale_offset,
                scale_vel,
            };
            if !state.is_settled() {
                any_active = true;
            }
            self.bones[i] = state;
        }
        self.active = any_active;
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

#[inline]
fn sanitize_half_life(half_life: f32) -> f32 {
    if half_life.is_finite() {
        half_life.max(1e-4)
    } else {
        DEFAULT_INERTIAL_HALF_LIFE
    }
}
