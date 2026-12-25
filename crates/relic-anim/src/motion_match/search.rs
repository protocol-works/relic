//! Spring-damped [`TrajectoryPredictor`], [`MotionQuery`], [`MotionMatchResult`], and
//! [`search_best_frame`].

use glam::Vec2;

use super::blocks::LANES;
use super::{
    MOTION_FEATURE_DIM, MotionDatabase, MotionFeature, world_to_root_local_point,
    world_to_root_local_vec,
};
use crate::math::{decay_spring_damper_exact_f32, wrap_angle_pi};
use crate::pose::ModelPose;
use crate::rig::Rig;

/// Critically-damped natural frequency multiplier matching [`crate::math`].
const SPRING_OMEGA: f32 = 1.678_347;

/// Daniel Holden spring-damped character trajectory predictor producing root-local future 2D
/// positions and facing vectors for [`MotionQuery`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrajectoryPredictor {
    /// Current world-space horizontal `(x, z)` position.
    pub position: Vec2,
    /// Current world-space horizontal `(vx, vz)` velocity.
    pub velocity: Vec2,
    /// Current horizontal `(ax, az)` acceleration state of the critically-damped velocity spring.
    pub acceleration: Vec2,
    /// Current world-space yaw angle in radians (`0` = `+Z`, `+pi/2` = `+X`).
    pub facing_yaw: f32,
    /// Current angular velocity in radians/second.
    pub yaw_velocity: f32,
    /// Velocity spring half-life in seconds (default `0.18`).
    pub velocity_half_life: f32,
    /// Facing-rotation spring half-life in seconds (default `0.14`).
    pub rotation_half_life: f32,
}

impl Default for TrajectoryPredictor {
    fn default() -> Self {
        Self {
            position: Vec2::ZERO,
            velocity: Vec2::ZERO,
            acceleration: Vec2::ZERO,
            facing_yaw: 0.0,
            yaw_velocity: 0.0,
            velocity_half_life: 0.18,
            rotation_half_life: 0.14,
        }
    }
}

impl TrajectoryPredictor {
    /// Creates a stationary predictor at the origin facing `+Z`.
    pub fn new() -> Self {
        Self::default()
    }

    /// Configures velocity and rotation spring half-lives in seconds.
    #[inline]
    #[must_use]
    pub fn with_half_lives(mut self, velocity_half_life: f32, rotation_half_life: f32) -> Self {
        self.velocity_half_life = velocity_half_life.max(1e-4);
        self.rotation_half_life = rotation_half_life.max(1e-4);
        self
    }

    /// Analytically advances the character controller's spring-damped trajectory by `dt` seconds
    /// toward `desired_world_velocity` (`(vx, vz)`) and `desired_facing_yaw` (radians).
    pub fn step(&mut self, dt: f32, desired_world_velocity: Vec2, desired_facing_yaw: f32) {
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }
        let (disp, next_vel, next_acc) = integrate_velocity_spring_exact(
            self.velocity,
            self.acceleration,
            desired_world_velocity,
            self.velocity_half_life,
            dt,
        );
        self.position += disp;
        self.velocity = next_vel;
        self.acceleration = next_acc;

        let yaw_err = wrap_angle_pi(desired_facing_yaw - self.facing_yaw);
        let (rem_err, next_yaw_vel) =
            decay_spring_damper_exact_f32(-yaw_err, self.yaw_velocity, self.rotation_half_life, dt);
        self.facing_yaw = wrap_angle_pi(self.facing_yaw + yaw_err + rem_err);
        self.yaw_velocity = next_yaw_vel;
    }

    /// Analytically predicts future root-local 2D positions and unit 2D facing directions at
    /// `horizons` under `desired_world_velocity` and `desired_facing_yaw` without mutating `self`.
    pub fn predict_root_local(
        &self,
        desired_world_velocity: Vec2,
        desired_facing_yaw: f32,
        horizons: [f32; 3],
    ) -> ([Vec2; 3], [Vec2; 3]) {
        let mut positions = [Vec2::ZERO; 3];
        let mut facings = [Vec2::Y; 3];
        let (sin_cur, cos_cur) = self.facing_yaw.sin_cos();
        let yaw_err = wrap_angle_pi(desired_facing_yaw - self.facing_yaw);

        for (k, &h) in horizons.iter().enumerate() {
            let t = h.max(0.0);
            let (world_disp, _, _) = integrate_velocity_spring_exact(
                self.velocity,
                self.acceleration,
                desired_world_velocity,
                self.velocity_half_life,
                t,
            );
            positions[k] = Vec2::new(
                world_disp.x * cos_cur - world_disp.y * sin_cur,
                world_disp.x * sin_cur + world_disp.y * cos_cur,
            );

            let (rem_err, _) = decay_spring_damper_exact_f32(
                -yaw_err,
                self.yaw_velocity,
                self.rotation_half_life,
                t,
            );
            let rel_yaw = yaw_err + rem_err;
            let (sr, cr) = rel_yaw.sin_cos();
            facings[k] = Vec2::new(sr, cr);
        }
        (positions, facings)
    }
}

#[inline]
fn integrate_velocity_spring_exact(
    v0: Vec2,
    a0: Vec2,
    v_goal: Vec2,
    half_life: f32,
    dt: f32,
) -> (Vec2, Vec2, Vec2) {
    if dt <= 0.0 || !dt.is_finite() {
        return (Vec2::ZERO, v0, a0);
    }
    if half_life <= 1e-5 || !half_life.is_finite() {
        return (v_goal * dt, v_goal, Vec2::ZERO);
    }
    let w = SPRING_OMEGA / half_life;
    let inv_w = 1.0 / w;
    let j0 = v0 - v_goal;
    let j1 = a0 + j0 * w;
    let e = (-w * dt).exp();

    let v_next = v_goal + e * (j0 + j1 * dt);
    let a_next = e * (a0 - j1 * (w * dt));
    let disp =
        v_goal * dt + j0 * (inv_w * (1.0 - e)) + j1 * (inv_w * inv_w * (1.0 - e * (1.0 + w * dt)));
    (disp, v_next, a_next)
}

/// Runtime query fed into [`search_best_frame`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MotionQuery {
    /// Unnormalized 27-dimensional feature vector in root-local coordinates.
    pub feature: MotionFeature,
    /// Optional currently playing database frame index (used for natural continuation bias).
    pub current_frame: Option<usize>,
    /// Cost reduction bonus granted to the sequential successor of `current_frame` (`>= 0.0`, default `0.15`).
    pub continuing_pose_bias: f32,
}

impl MotionQuery {
    /// Wraps an explicit [`MotionFeature`] with default continuation bias (`0.15`).
    #[inline]
    pub const fn new(feature: MotionFeature) -> Self {
        Self {
            feature,
            current_frame: None,
            continuing_pose_bias: 0.15,
        }
    }

    /// Sets the currently active frame index for continuation hysteresis so consecutive frames in
    /// the same clip are preferred over near-ties.
    #[inline]
    #[must_use]
    pub const fn with_current_frame(mut self, current_frame: usize) -> Self {
        self.current_frame = Some(current_frame);
        self
    }

    /// Overrides the squared-cost bias favoring sequential playback (`>= 0.0`).
    #[inline]
    #[must_use]
    pub const fn with_continuing_bias(mut self, bias: f32) -> Self {
        self.continuing_pose_bias = if bias > 0.0 { bias } else { 0.0 };
        self
    }

    /// Constructs a [`MotionQuery`] directly from the character's previous and current [`ModelPose`]s
    /// and a [`TrajectoryPredictor`] (`0` allocations).
    pub fn from_poses_and_predictor(
        db: &MotionDatabase,
        rig: &Rig,
        prev_model: &ModelPose,
        cur_model: &ModelPose,
        dt: f32,
        predictor: &TrajectoryPredictor,
        desired_world_velocity: Vec2,
        desired_facing_yaw: f32,
    ) -> Self {
        let (hips_bone, left_foot_bone, right_foot_bone) = db.tracked_bones();
        let root_bone = rig.root_motion_bone().unwrap_or(hips_bone);
        let root_tf = cur_model.transform(root_bone);
        let inv_dt = if dt.is_finite() && dt > 1e-6 {
            1.0 / dt
        } else {
            0.0
        };

        let lp_cur = cur_model.transform(left_foot_bone).position;
        let lp_prev = prev_model.transform(left_foot_bone).position;
        let rp_cur = cur_model.transform(right_foot_bone).position;
        let rp_prev = prev_model.transform(right_foot_bone).position;
        let hp_cur = cur_model.transform(hips_bone).position;
        let hp_prev = prev_model.transform(hips_bone).position;

        let (trajectory_positions, trajectory_facings) =
            predictor.predict_root_local(desired_world_velocity, desired_facing_yaw, db.horizons());

        Self::new(MotionFeature {
            trajectory_positions,
            trajectory_facings,
            left_foot_pos: world_to_root_local_point(root_tf, lp_cur),
            left_foot_vel: world_to_root_local_vec(root_tf, (lp_cur - lp_prev) * inv_dt),
            right_foot_pos: world_to_root_local_point(root_tf, rp_cur),
            right_foot_vel: world_to_root_local_vec(root_tf, (rp_cur - rp_prev) * inv_dt),
            hip_vel: world_to_root_local_vec(root_tf, (hp_cur - hp_prev) * inv_dt),
        })
    }
}

/// Winning frame selected by [`search_best_frame`], ready to drive clip playback and
/// [`crate::Inertializer::transition`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MotionMatchResult {
    /// Winning frame index in [`MotionDatabase`].
    pub frame_index: usize,
    /// Clip index of the winning frame.
    pub clip_index: usize,
    /// Timestamp in seconds inside `clip_index`.
    pub time: f32,
    /// Normalized squared Euclidean feature distance (`>= 0.0`).
    pub cost: f32,
    /// `true` when the winner jumped to a non-adjacent frame or different clip (triggering
    /// [`crate::Inertializer::transition`]).
    pub switched: bool,
}

/// Searches `db` for the lowest-cost frame matching `query` by squared Euclidean distance (`0` heap
/// allocations).
///
/// Of frames that cost the same, the one that continues the current frame wins, then the first in
/// the database.
pub fn search_best_frame(db: &MotionDatabase, query: &MotionQuery) -> Option<MotionMatchResult> {
    search_counted(db, query).map(|(found, _)| found)
}

/// [`search_best_frame`], and how many blocks of frames it had to read.
fn search_counted(db: &MotionDatabase, query: &MotionQuery) -> Option<(MotionMatchResult, usize)> {
    if db.is_empty() {
        return None;
    }
    let q = db.normalize_feature(&query.feature);
    let metas = db.metas();
    let features = db.features();

    let natural_next = query.current_frame.and_then(|cur| {
        let cur_meta = metas.get(cur)?;
        let next = cur + 1;
        let next_meta = metas.get(next)?;
        (next_meta.clip_index == cur_meta.clip_index).then_some(next)
    });

    let mut best_idx = 0_usize;
    let mut best_biased_cost = f32::INFINITY;
    let mut best_raw_cost = f32::INFINITY;

    if let Some(seed) = natural_next.or(query.current_frame)
        && let Some(feat) = features.feature(seed)
    {
        let raw = squared_distance_27(&q, &feat);
        let biased = (raw - query.continuing_pose_bias).max(0.0);
        best_idx = seed;
        best_raw_cost = raw;
        best_biased_cost = biased;
    }

    // Blocks with a frame that gets the continuation bias are always read.
    let is_continuing = |frame| Some(frame) == natural_next || Some(frame) == query.current_frame;
    let current_block = query.current_frame.map(|frame| frame / LANES);
    let next_block = natural_next.map(|frame| frame / LANES);
    let seed_cost = best_biased_cost;
    let mut blocks_read = 0;
    let mut visit = |block: usize, best_so_far: f32| {
        let continues = Some(block) == current_block || Some(block) == next_block;
        blocks_read += 1;
        let cutoff = if continues {
            f32::INFINITY
        } else {
            best_so_far
        };
        let Some(costs) = features.costs(block, &q, cutoff) else {
            return best_so_far;
        };
        let first = block * LANES;
        for (lane, (&leading, &full)) in costs.leading.iter().zip(&costs.full).enumerate() {
            let frame = first + lane;
            if frame >= features.len() {
                break;
            }
            let biased = if continues && is_continuing(frame) {
                if leading >= best_biased_cost + query.continuing_pose_bias {
                    continue;
                }
                (full - query.continuing_pose_bias).max(0.0)
            } else {
                full
            };
            if biased < best_biased_cost {
                best_biased_cost = biased;
                best_raw_cost = full;
                best_idx = frame;
            }
        }
        best_biased_cost
    };
    features.visit_below(&q, seed_cost, [current_block, next_block], &mut visit);

    let meta = metas[best_idx];
    let switched = match query.current_frame {
        None => true,
        Some(cur) => {
            best_idx != cur && Some(best_idx) != natural_next && best_idx.abs_diff(cur) > 1
        }
    };

    let found = MotionMatchResult {
        frame_index: best_idx,
        clip_index: meta.clip_index,
        time: meta.time,
        cost: best_raw_cost,
        switched,
    };
    Some((found, blocks_read))
}

#[inline]
fn squared_distance_27(a: &[f32; MOTION_FEATURE_DIM], b: &[f32; MOTION_FEATURE_DIM]) -> f32 {
    let mut sum = 0.0_f32;
    for d in 0..MOTION_FEATURE_DIM {
        let diff = a[d] - b[d];
        sum += diff * diff;
    }
    sum
}

#[cfg(test)]
mod tests;
