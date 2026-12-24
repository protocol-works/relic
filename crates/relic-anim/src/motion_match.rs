//! Lightweight pure-Rust Motion Matching ([`MotionDatabase`], [`MotionDatabaseBuilder`],
//! [`TrajectoryPredictor`], [`MotionQuery`], [`search_best_frame`]).
//!
//! Precomputes z-score normalized 27-dimensional feature vectors in root-local coordinates:
//! * Future 2D trajectory positions at 3 lookahead horizons (`3 × Vec2 = 6` floats)
//! * Future 2D trajectory facing directions at 3 lookahead horizons (`3 × Vec2 = 6` floats)
//! * Left and right foot 3D root-local positions (`2 × Vec3 = 6` floats)
//! * Left and right foot 3D root-local velocities (`2 × Vec3 = 6` floats)
//! * Hips 3D root-local velocity (`1 × Vec3 = 3` floats)
//!
//! [`search_best_frame`] scans the contiguous feature buffer with branch-and-bound early pruning
//! (`0` heap allocations) and returns a [`MotionMatchResult`] designed to trigger
//! [`crate::Inertializer::transition`] whenever [`MotionMatchResult::switched`] is `true`.

mod search;

use glam::{Vec2, Vec3};
use relic_core::{LoopMode, Transform};

use crate::clip::PoseClip;
use crate::math::swing_twist_decomposition;
use crate::pose::{LocalPose, ModelPose};
use crate::rig::Rig;

pub use search::{MotionMatchResult, MotionQuery, TrajectoryPredictor, search_best_frame};

/// Number of scalar dimensions in each [`MotionFeature`] vector (`6 + 6 + 6 + 6 + 3 = 27`).
pub const MOTION_FEATURE_DIM: usize = 27;

/// Default future trajectory lookahead timestamps in seconds (`200 ms`, `400 ms`, `600 ms`).
pub const DEFAULT_TRAJECTORY_HORIZONS: [f32; 3] = [0.20, 0.40, 0.60];

/// Unnormalized 27-float motion-matching feature vector in character root-local coordinates
/// (`+X` right, `+Y` up, `+Z` character forward).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MotionFeature {
    /// Future horizontal `(x, z)` root positions at the database's 3 lookahead horizons.
    pub trajectory_positions: [Vec2; 3],
    /// Future horizontal `(sin_yaw, cos_yaw)` unit facing vectors at the 3 lookahead horizons.
    pub trajectory_facings: [Vec2; 3],
    /// Left foot 3D position in root-local coordinates.
    pub left_foot_pos: Vec3,
    /// Left foot 3D velocity in root-local coordinates.
    pub left_foot_vel: Vec3,
    /// Right foot 3D position in root-local coordinates.
    pub right_foot_pos: Vec3,
    /// Right foot 3D velocity in root-local coordinates.
    pub right_foot_vel: Vec3,
    /// Hips / pelvis 3D velocity in root-local coordinates.
    pub hip_vel: Vec3,
}

impl Default for MotionFeature {
    fn default() -> Self {
        Self {
            trajectory_positions: [Vec2::ZERO; 3],
            trajectory_facings: [Vec2::Y; 3],
            left_foot_pos: Vec3::ZERO,
            left_foot_vel: Vec3::ZERO,
            right_foot_pos: Vec3::ZERO,
            right_foot_vel: Vec3::ZERO,
            hip_vel: Vec3::ZERO,
        }
    }
}

impl MotionFeature {
    /// Packs this feature struct into a flat `[f32; MOTION_FEATURE_DIM]` array.
    #[inline]
    pub fn to_array(&self) -> [f32; MOTION_FEATURE_DIM] {
        let p = self.trajectory_positions;
        let f = self.trajectory_facings;
        let lp = self.left_foot_pos;
        let lv = self.left_foot_vel;
        let rp = self.right_foot_pos;
        let rv = self.right_foot_vel;
        let hv = self.hip_vel;
        [
            p[0].x, p[0].y, p[1].x, p[1].y, p[2].x, p[2].y, f[0].x, f[0].y, f[1].x, f[1].y, f[2].x,
            f[2].y, lp.x, lp.y, lp.z, lv.x, lv.y, lv.z, rp.x, rp.y, rp.z, rv.x, rv.y, rv.z, hv.x,
            hv.y, hv.z,
        ]
    }
}

/// Relative importance weights applied per feature group during [`MotionDatabase`] normalization.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MotionFeatureWeights {
    /// Weight on future 2D trajectory positions (default `8.0`). If it is too low, a character with
    /// few clips keeps standing when it is asked to walk, because its feet match better.
    pub trajectory_position: f32,
    /// Weight on future 2D trajectory facing vectors (strafe/turn responsiveness; default `1.0`).
    pub trajectory_facing: f32,
    /// Weight on left/right foot positions (pose continuity; default `1.0`).
    pub foot_position: f32,
    /// Weight on left/right foot velocities (phase continuity; default `1.0`).
    pub foot_velocity: f32,
    /// Weight on hip velocity (momentum continuity; default `0.75`).
    pub hip_velocity: f32,
}

impl Default for MotionFeatureWeights {
    fn default() -> Self {
        Self {
            trajectory_position: 8.0,
            trajectory_facing: 1.0,
            foot_position: 1.0,
            foot_velocity: 1.0,
            hip_velocity: 0.75,
        }
    }
}

impl MotionFeatureWeights {
    fn per_dim_sqrt(&self) -> [f32; MOTION_FEATURE_DIM] {
        let wp = self.trajectory_position.max(0.0).sqrt();
        let wf = self.trajectory_facing.max(0.0).sqrt();
        let wfp = self.foot_position.max(0.0).sqrt();
        let wfv = self.foot_velocity.max(0.0).sqrt();
        let whv = self.hip_velocity.max(0.0).sqrt();
        [
            wp, wp, wp, wp, wp, wp, wf, wf, wf, wf, wf, wf, wfp, wfp, wfp, wfv, wfv, wfv, wfp, wfp,
            wfp, wfv, wfv, wfv, whv, whv, whv,
        ]
    }
}

/// Source clip and timestamp metadata for a single indexed frame in a [`MotionDatabase`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MotionFrameMeta {
    /// Index into the application's clip library.
    pub clip_index: usize,
    /// Playback timestamp in seconds within `clip_index`.
    pub time: f32,
}

/// Builder that samples [`PoseClip`]s (or accepts raw frames) and precomputes z-score normalized
/// feature arrays for [`MotionDatabase`].
#[derive(Clone, Debug)]
pub struct MotionDatabaseBuilder {
    hips_bone: usize,
    left_foot_bone: usize,
    right_foot_bone: usize,
    sample_fps: f32,
    horizons: [f32; 3],
    weights: MotionFeatureWeights,
    clips: Vec<(usize, LoopMode)>,
    metas: Vec<MotionFrameMeta>,
    raw_features: Vec<[f32; MOTION_FEATURE_DIM]>,
}

impl MotionDatabaseBuilder {
    /// Creates a builder referencing `hips_bone`, `left_foot_bone`, and `right_foot_bone` in [`Rig`].
    pub fn new(hips_bone: usize, left_foot_bone: usize, right_foot_bone: usize) -> Self {
        Self {
            hips_bone,
            left_foot_bone,
            right_foot_bone,
            sample_fps: 30.0,
            horizons: DEFAULT_TRAJECTORY_HORIZONS,
            weights: MotionFeatureWeights::default(),
            clips: Vec::new(),
            metas: Vec::new(),
            raw_features: Vec::new(),
        }
    }

    /// Sets database sampling frequency in frames/second (default `30.0`).
    #[inline]
    #[must_use]
    pub fn with_sample_fps(mut self, sample_fps: f32) -> Self {
        if sample_fps.is_finite() && sample_fps >= 1.0 {
            self.sample_fps = sample_fps;
        }
        self
    }

    /// Overrides the 3 future trajectory lookahead horizons in seconds.
    #[inline]
    #[must_use]
    pub const fn with_horizons(mut self, horizons: [f32; 3]) -> Self {
        self.horizons = horizons;
        self
    }

    /// Overrides feature group weights.
    #[inline]
    #[must_use]
    pub const fn with_weights(mut self, weights: MotionFeatureWeights) -> Self {
        self.weights = weights;
        self
    }

    /// Appends a pre-extracted `(meta, feature)` entry directly.
    pub fn add_raw_frame(&mut self, meta: MotionFrameMeta, feature: MotionFeature) {
        self.metas.push(meta);
        self.raw_features.push(feature.to_array());
    }

    /// Uniformly samples `clip` at [`Self::with_sample_fps`], extracting root-local future
    /// trajectories, foot positions/velocities, and hip velocity.
    pub fn add_clip(&mut self, clip_index: usize, clip: &PoseClip, loop_mode: LoopMode, rig: &Rig) {
        if clip.duration <= 1e-5 || rig.is_empty() {
            return;
        }
        self.clips.retain(|(clip, _)| *clip != clip_index);
        self.clips.push((clip_index, loop_mode));
        let dt = 1.0 / self.sample_fps;
        let frame_count = ((clip.duration * self.sample_fps).round() as usize).max(1);
        let fd_eps = (0.5 * dt).max(1e-3);

        let mut local_cur = LocalPose::from_rig(rig);
        let mut local_prev = LocalPose::from_rig(rig);
        let mut local_fut = LocalPose::from_rig(rig);
        let mut model_cur = ModelPose::from_rig(rig);
        let mut model_prev = ModelPose::from_rig(rig);
        let mut model_fut = ModelPose::from_rig(rig);

        let root_bone = rig.root_motion_bone().unwrap_or(self.hips_bone);

        for f in 0..frame_count {
            let t = (f as f32) * dt;
            if t >= clip.duration && loop_mode == LoopMode::Loop && frame_count > 1 {
                break;
            }
            let t_clamped = t.min(clip.duration);

            clip.sample_into(rig, t_clamped, loop_mode, &mut local_cur);
            model_cur.compute_from(rig, &local_cur);

            // Finite-difference pose slightly earlier (`t - fd_eps`) for velocities.
            let (t0, actual_dt) = if t_clamped >= fd_eps {
                (t_clamped - fd_eps, fd_eps)
            } else if loop_mode == LoopMode::Loop && clip.duration > fd_eps {
                (clip.duration + t_clamped - fd_eps, fd_eps)
            } else {
                // Forward difference at clip start for non-looping clips.
                let t_fwd = (t_clamped + fd_eps).min(clip.duration);
                clip.sample_into(rig, t_fwd, loop_mode, &mut local_prev);
                model_prev.compute_from(rig, &local_prev);
                let span = (t_fwd - t_clamped).max(1e-4);
                let root_tf = model_cur.transform(root_bone);
                let feature = extract_clip_feature_forward_diff(
                    clip,
                    loop_mode,
                    rig,
                    t_clamped,
                    span,
                    root_bone,
                    root_tf,
                    self.hips_bone,
                    self.left_foot_bone,
                    self.right_foot_bone,
                    self.horizons,
                    &model_cur,
                    &model_prev,
                    &mut local_fut,
                    &mut model_fut,
                );
                self.add_raw_frame(
                    MotionFrameMeta {
                        clip_index,
                        time: t_clamped,
                    },
                    feature,
                );
                continue;
            };

            clip.sample_into(rig, t0, loop_mode, &mut local_prev);
            model_prev.compute_from(rig, &local_prev);

            let root_tf = model_cur.transform(root_bone);
            let inv_dt = 1.0 / actual_dt;

            let lp_w = model_cur.transform(self.left_foot_bone).position;
            let lp_prev_w = model_prev.transform(self.left_foot_bone).position;
            let rp_w = model_cur.transform(self.right_foot_bone).position;
            let rp_prev_w = model_prev.transform(self.right_foot_bone).position;
            let hp_w = model_cur.transform(self.hips_bone).position;
            let hp_prev_w = model_prev.transform(self.hips_bone).position;

            let left_foot_pos = world_to_root_local_point(root_tf, lp_w);
            let right_foot_pos = world_to_root_local_point(root_tf, rp_w);
            let left_foot_vel = world_to_root_local_vec(root_tf, (lp_w - lp_prev_w) * inv_dt);
            let right_foot_vel = world_to_root_local_vec(root_tf, (rp_w - rp_prev_w) * inv_dt);
            let hip_vel = world_to_root_local_vec(root_tf, (hp_w - hp_prev_w) * inv_dt);

            let (trajectory_positions, trajectory_facings) = sample_future_trajectory(
                clip,
                loop_mode,
                rig,
                t_clamped,
                root_bone,
                root_tf,
                self.horizons,
                &mut local_fut,
                &mut model_fut,
            );

            self.add_raw_frame(
                MotionFrameMeta {
                    clip_index,
                    time: t_clamped,
                },
                MotionFeature {
                    trajectory_positions,
                    trajectory_facings,
                    left_foot_pos,
                    left_foot_vel,
                    right_foot_pos,
                    right_foot_vel,
                    hip_vel,
                },
            );
        }
    }

    /// Computes dataset mean and standard deviation per feature dimension and finalizes the
    /// cache-contiguous [`MotionDatabase`].
    pub fn build(self) -> MotionDatabase {
        let count = self.raw_features.len();
        let mut mean = [0.0_f32; MOTION_FEATURE_DIM];
        let mut scale = [1.0_f32; MOTION_FEATURE_DIM];
        if count == 0 {
            return MotionDatabase {
                horizons: self.horizons,
                hips_bone: self.hips_bone,
                left_foot_bone: self.left_foot_bone,
                right_foot_bone: self.right_foot_bone,
                mean,
                scale,
                clips: self.clips,
                metas: Vec::new(),
                normalized_features: Vec::new(),
            };
        }

        let inv_n = 1.0 / (count as f32);
        for feat in &self.raw_features {
            for d in 0..MOTION_FEATURE_DIM {
                mean[d] += feat[d] * inv_n;
            }
        }

        let mut variance = [0.0_f32; MOTION_FEATURE_DIM];
        for feat in &self.raw_features {
            for d in 0..MOTION_FEATURE_DIM {
                let diff = feat[d] - mean[d];
                variance[d] += diff * diff * inv_n;
            }
        }

        // Compute group-averaged standard deviations so 2D/3D vector axes remain isotropic!
        // Differences smaller than the last number, in meters, meters per second or as part of a
        // unit vector, are noise such as the sway of the pelvis. Clips that hardly differ in a
        // feature must not blow it up.
        let groups: &[(usize, usize, f32)] = &[
            (0, 6, 0.10),   // trajectory positions
            (6, 12, 0.25),  // trajectory facings
            (12, 15, 0.05), // left foot pos
            (15, 18, 0.25), // left foot vel
            (18, 21, 0.05), // right foot pos
            (21, 24, 0.25), // right foot vel
            (24, 27, 0.10), // hip vel
        ];
        let weight_sqrt = self.weights.per_dim_sqrt();
        for &(lo, hi, least) in groups {
            let group_len = (hi - lo) as f32;
            let avg_var: f32 = variance[lo..hi].iter().sum::<f32>() / group_len;
            let std = avg_var.sqrt().max(least);
            for d in lo..hi {
                scale[d] = weight_sqrt[d] / std;
            }
        }

        let mut normalized_features = Vec::with_capacity(count);
        for feat in &self.raw_features {
            normalized_features.push(normalize_raw_array(feat, &mean, &scale));
        }

        MotionDatabase {
            horizons: self.horizons,
            hips_bone: self.hips_bone,
            left_foot_bone: self.left_foot_bone,
            right_foot_bone: self.right_foot_bone,
            mean,
            scale,
            clips: self.clips,
            metas: self.metas,
            normalized_features,
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal clip-start forward-difference helper takes preallocated scratch buffers explicitly"
)]
fn extract_clip_feature_forward_diff(
    clip: &PoseClip,
    loop_mode: LoopMode,
    rig: &Rig,
    t_cur: f32,
    span: f32,
    root_bone: usize,
    root_tf: Transform,
    hips_bone: usize,
    left_foot_bone: usize,
    right_foot_bone: usize,
    horizons: [f32; 3],
    model_cur: &ModelPose,
    model_fwd: &ModelPose,
    local_fut: &mut LocalPose,
    model_fut: &mut ModelPose,
) -> MotionFeature {
    let inv_dt = 1.0 / span;
    let lp_w = model_cur.transform(left_foot_bone).position;
    let lp_fwd = model_fwd.transform(left_foot_bone).position;
    let rp_w = model_cur.transform(right_foot_bone).position;
    let rp_fwd = model_fwd.transform(right_foot_bone).position;
    let hp_w = model_cur.transform(hips_bone).position;
    let hp_fwd = model_fwd.transform(hips_bone).position;

    let (trajectory_positions, trajectory_facings) = sample_future_trajectory(
        clip, loop_mode, rig, t_cur, root_bone, root_tf, horizons, local_fut, model_fut,
    );

    MotionFeature {
        trajectory_positions,
        trajectory_facings,
        left_foot_pos: world_to_root_local_point(root_tf, lp_w),
        left_foot_vel: world_to_root_local_vec(root_tf, (lp_fwd - lp_w) * inv_dt),
        right_foot_pos: world_to_root_local_point(root_tf, rp_w),
        right_foot_vel: world_to_root_local_vec(root_tf, (rp_fwd - rp_w) * inv_dt),
        hip_vel: world_to_root_local_vec(root_tf, (hp_fwd - hp_w) * inv_dt),
    }
}

fn sample_future_trajectory(
    clip: &PoseClip,
    loop_mode: LoopMode,
    rig: &Rig,
    t_cur: f32,
    root_bone: usize,
    cur_root_tf: Transform,
    horizons: [f32; 3],
    local_fut: &mut LocalPose,
    model_fut: &mut ModelPose,
) -> ([Vec2; 3], [Vec2; 3]) {
    let mut positions = [Vec2::ZERO; 3];
    let mut facings = [Vec2::Y; 3];

    clip.sample_into(rig, 0.0, LoopMode::Once, local_fut);
    model_fut.compute_from(rig, local_fut);
    let start_tf = model_fut.transform(root_bone);

    clip.sample_into(rig, clip.duration, LoopMode::Once, local_fut);
    model_fut.compute_from(rig, local_fut);
    let end_tf = model_fut.transform(root_bone);
    let cycle_disp = Vec3::new(
        end_tf.position.x - start_tf.position.x,
        0.0,
        end_tf.position.z - start_tf.position.z,
    );

    for (k, &h) in horizons.iter().enumerate() {
        let raw_t = t_cur + h.max(0.0);
        let (fut_pos_w, fut_rot_w) = if loop_mode == LoopMode::Loop && clip.duration > 1e-5 {
            let wraps = (raw_t / clip.duration).floor();
            let wrapped_t = raw_t.rem_euclid(clip.duration);
            clip.sample_into(rig, wrapped_t, LoopMode::Once, local_fut);
            model_fut.compute_from(rig, local_fut);
            let tf = model_fut.transform(root_bone);
            (tf.position + cycle_disp * wraps, tf.rotation)
        } else {
            let clamped = raw_t.min(clip.duration);
            clip.sample_into(rig, clamped, loop_mode, local_fut);
            model_fut.compute_from(rig, local_fut);
            let tf = model_fut.transform(root_bone);
            (tf.position, tf.rotation)
        };

        // A clip that plays in place still leads somewhere.
        let played = if loop_mode == LoopMode::Loop {
            h.max(0.0)
        } else {
            raw_t.min(clip.duration) - t_cur
        };
        let local_p = world_to_root_local_point(cur_root_tf, fut_pos_w) + clip.travel() * played;
        positions[k] = Vec2::new(local_p.x, local_p.z);

        let fut_fwd_w = fut_rot_w * Vec3::Z;
        let local_fwd = world_to_root_local_vec(cur_root_tf, fut_fwd_w);
        facings[k] = Vec2::new(local_fwd.x, local_fwd.z)
            .try_normalize()
            .unwrap_or(Vec2::Y);
    }
    (positions, facings)
}

#[inline]
fn root_yaw_quat_inv(root_tf: Transform) -> glam::Quat {
    let (_, yaw_q) = swing_twist_decomposition(root_tf.rotation, Vec3::Y);
    yaw_q.conjugate()
}

#[inline]
pub(super) fn world_to_root_local_point(root_tf: Transform, world_pt: Vec3) -> Vec3 {
    let origin = Vec3::new(root_tf.position.x, 0.0, root_tf.position.z);
    root_yaw_quat_inv(root_tf) * (world_pt - origin)
}

#[inline]
pub(super) fn world_to_root_local_vec(root_tf: Transform, world_v: Vec3) -> Vec3 {
    root_yaw_quat_inv(root_tf) * world_v
}

#[inline]
fn normalize_raw_array(
    raw: &[f32; MOTION_FEATURE_DIM],
    mean: &[f32; MOTION_FEATURE_DIM],
    scale: &[f32; MOTION_FEATURE_DIM],
) -> [f32; MOTION_FEATURE_DIM] {
    let mut out = [0.0_f32; MOTION_FEATURE_DIM];
    for d in 0..MOTION_FEATURE_DIM {
        out[d] = (raw[d] - mean[d]) * scale[d];
    }
    out
}

/// Precomputed, z-score normalized motion-matching database.
#[derive(Clone, Debug, PartialEq)]
pub struct MotionDatabase {
    horizons: [f32; 3],
    hips_bone: usize,
    left_foot_bone: usize,
    right_foot_bone: usize,
    mean: [f32; MOTION_FEATURE_DIM],
    scale: [f32; MOTION_FEATURE_DIM],
    clips: Vec<(usize, LoopMode)>,
    metas: Vec<MotionFrameMeta>,
    normalized_features: Vec<[f32; MOTION_FEATURE_DIM]>,
}

impl MotionDatabase {
    /// Starts a [`MotionDatabaseBuilder`] for `(hips_bone, left_foot_bone, right_foot_bone)`.
    pub fn builder(
        hips_bone: usize,
        left_foot_bone: usize,
        right_foot_bone: usize,
    ) -> MotionDatabaseBuilder {
        MotionDatabaseBuilder::new(hips_bone, left_foot_bone, right_foot_bone)
    }

    /// Number of indexed frames in this database.
    #[inline]
    pub fn frame_count(&self) -> usize {
        self.normalized_features.len()
    }

    /// Whether this database contains zero frames.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.normalized_features.is_empty()
    }

    /// Future trajectory lookahead timestamps in seconds (`[t1, t2, t3]`).
    #[inline]
    pub const fn horizons(&self) -> [f32; 3] {
        self.horizons
    }

    /// Indexed hips, left-foot, and right-foot bone indices `(hips, left_foot, right_foot)`.
    #[inline]
    pub const fn tracked_bones(&self) -> (usize, usize, usize) {
        (self.hips_bone, self.left_foot_bone, self.right_foot_bone)
    }

    /// Looks up clip & timestamp metadata for `frame_index`.
    #[inline]
    pub fn frame_meta(&self, frame_index: usize) -> Option<MotionFrameMeta> {
        self.metas.get(frame_index).copied()
    }

    /// Clips added with [`MotionDatabaseBuilder::add_clip`] and how each of them is played.
    pub fn clips(&self) -> &[(usize, LoopMode)] {
        &self.clips
    }

    /// How a clip is played. Clips that are only known by raw frames loop.
    pub fn clip_mode(&self, clip_index: usize) -> LoopMode {
        self.clips
            .iter()
            .find(|(clip, _)| *clip == clip_index)
            .map_or(LoopMode::Loop, |(_, mode)| *mode)
    }

    /// Frame of a clip that is closest to `time` in seconds.
    pub fn frame_at(&self, clip_index: usize, time: f32) -> Option<usize> {
        let gap = |meta: &MotionFrameMeta| (meta.time - time).abs();
        self.metas
            .iter()
            .enumerate()
            .filter(|(_, meta)| meta.clip_index == clip_index)
            .min_by(|a, b| gap(a.1).total_cmp(&gap(b.1)))
            .map(|(frame, _)| frame)
    }

    /// Slice of all indexed frame metadata entries.
    #[inline]
    pub fn metas(&self) -> &[MotionFrameMeta] {
        &self.metas
    }

    /// Normalizes a raw [`MotionFeature`] using this database's precomputed z-score statistics.
    #[inline]
    pub fn normalize_feature(&self, feature: &MotionFeature) -> [f32; MOTION_FEATURE_DIM] {
        normalize_raw_array(&feature.to_array(), &self.mean, &self.scale)
    }

    /// Searches for the lowest-cost matching frame (`None` if the database is empty).
    #[inline]
    pub fn search(&self, query: &MotionQuery) -> Option<MotionMatchResult> {
        search_best_frame(self, query)
    }

    #[inline]
    pub(super) fn normalized_features_slice(&self) -> &[[f32; MOTION_FEATURE_DIM]] {
        &self.normalized_features
    }
}
