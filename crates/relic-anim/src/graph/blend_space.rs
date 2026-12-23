//! Phase-synchronized 1D and 2D (Polar Gradient-Band & Shepard Inverse-Distance) blend spaces.

use glam::Vec2;
use relic_core::LoopMode;

use crate::clip::PoseClip;
use crate::math::wrap_angle_pi;
use crate::pose::LocalPose;
use crate::rig::Rig;

/// Sample point along a 1D blend axis (such as `0.0 -> Idle`, `1.8 -> Walk`, `4.8 -> Run`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BlendSample1D {
    /// Coordinate along the 1D parameter axis.
    pub param: f32,
    /// Index into the caller's `&[PoseClip]` slice.
    pub clip_index: usize,
    /// Playback rate multiplier for this sample (`1.0` = authored clip speed).
    pub speed_scale: f32,
}

impl BlendSample1D {
    /// Creates a 1D blend sample at `param` referencing `clip_index` with `speed_scale = 1.0`.
    #[inline]
    pub const fn new(param: f32, clip_index: usize) -> Self {
        Self {
            param,
            clip_index,
            speed_scale: 1.0,
        }
    }

    /// Overrides the playback speed multiplier.
    #[inline]
    #[must_use]
    pub const fn with_speed(mut self, speed_scale: f32) -> Self {
        self.speed_scale = speed_scale;
        self
    }
}

/// Zero-allocation resolved 1D blend weights (at most two adjacent clips).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BlendWeights1D {
    /// Lower-bracket clip index.
    pub clip_a: usize,
    /// Upper-bracket clip index (equals `clip_a` when clamped).
    pub clip_b: usize,
    /// Interpolation weight in `0.0..=1.0` (`0.0` = 100% `clip_a`, `1.0` = 100% `clip_b`).
    pub alpha: f32,
    /// Blended playback speed multiplier.
    pub speed_scale: f32,
}

/// Phase-synchronized 1D continuous animation blend space (e.g. `Idle -> Walk -> Run`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct BlendSpace1D {
    samples: Vec<BlendSample1D>,
    phase: f32,
}

impl BlendSpace1D {
    /// Creates an empty 1D blend space.
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a 1D blend space from `samples` (automatically sorted by `param`).
    pub fn from_samples(mut samples: Vec<BlendSample1D>) -> Self {
        samples.sort_by(|a, b| a.param.total_cmp(&b.param));
        Self {
            samples,
            phase: 0.0,
        }
    }

    /// Inserts a sample and keeps the axis sorted by `param`.
    pub fn add_sample(&mut self, sample: BlendSample1D) {
        self.samples.push(sample);
        self.samples.sort_by(|a, b| a.param.total_cmp(&b.param));
    }

    /// Builder attaching a sample at `(param, clip_index)`.
    #[must_use]
    pub fn with_sample(mut self, param: f32, clip_index: usize) -> Self {
        self.add_sample(BlendSample1D::new(param, clip_index));
        self
    }

    /// Resets normalized playback phase (`[0.0, 1.0)`) to `0.0`.
    #[inline]
    pub fn reset_phase(&mut self) {
        self.phase = 0.0;
    }

    /// Current normalized cycle phase in `[0.0, 1.0)`.
    #[inline]
    pub fn phase(&self) -> f32 {
        self.phase
    }

    /// Registered samples sorted by `param`.
    #[inline]
    pub fn samples(&self) -> &[BlendSample1D] {
        &self.samples
    }

    /// Resolves the two bracketing clips and blend factor for `param` (`None` if empty).
    pub fn resolve_weights(&self, param: f32) -> Option<BlendWeights1D> {
        let first = *self.samples.first()?;
        if self.samples.len() == 1 || !param.is_finite() || param <= first.param {
            return Some(BlendWeights1D {
                clip_a: first.clip_index,
                clip_b: first.clip_index,
                alpha: 0.0,
                speed_scale: first.speed_scale,
            });
        }
        let last = self.samples[self.samples.len() - 1];
        if param >= last.param {
            return Some(BlendWeights1D {
                clip_a: last.clip_index,
                clip_b: last.clip_index,
                alpha: 0.0,
                speed_scale: last.speed_scale,
            });
        }
        let hi_idx = self
            .samples
            .partition_point(|s| s.param <= param)
            .min(self.samples.len() - 1);
        let lo = self.samples[hi_idx.saturating_sub(1)];
        let hi = self.samples[hi_idx];
        let span = hi.param - lo.param;
        let alpha = if span > 1e-7 {
            ((param - lo.param) / span).clamp(0.0, 1.0)
        } else {
            0.0
        };
        Some(BlendWeights1D {
            clip_a: lo.clip_index,
            clip_b: hi.clip_index,
            alpha,
            speed_scale: lo.speed_scale + (hi.speed_scale - lo.speed_scale) * alpha,
        })
    }

    /// Advances synchronized normalized phase by `dt` and evaluates the blended pose into `out`
    /// (`0` allocations).
    pub fn evaluate(
        &mut self,
        dt: f32,
        param: f32,
        rig: &Rig,
        clips: &[PoseClip],
        scratch: &mut LocalPose,
        out: &mut LocalPose,
    ) {
        let Some(w) = self.resolve_weights(param) else {
            out.reset_to_bind(rig);
            return;
        };
        let dur_a = clips.get(w.clip_a).map_or(1.0, |c| c.duration.max(1e-4));
        let dur_b = clips.get(w.clip_b).map_or(dur_a, |c| c.duration.max(1e-4));
        let eff_dur = dur_a + (dur_b - dur_a) * w.alpha;
        if dt.is_finite() && dt > 0.0 && eff_dur > 1e-5 {
            self.phase = (self.phase + (dt * w.speed_scale) / eff_dur).rem_euclid(1.0);
        }

        if let Some(ca) = clips.get(w.clip_a) {
            ca.sample_into(rig, self.phase * ca.duration, LoopMode::Loop, out);
        } else {
            out.reset_to_bind(rig);
        }
        if w.alpha > 1e-6
            && w.clip_b != w.clip_a
            && let Some(cb) = clips.get(w.clip_b)
        {
            cb.sample_into(rig, self.phase * cb.duration, LoopMode::Loop, scratch);
            out.blend_lerp(scratch, w.alpha);
        }
    }
}

/// Interpolation kernel used by [`BlendSpace2D`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum BlendMode2D {
    /// Skovbo Johansen Polar Gradient-Band interpolation (`speed` × `strafe_angle`), ideal for
    /// directional locomotion (`Idle` at origin surrounded by `Forward/Back/StrafeLeft/StrafeRight` rings).
    #[default]
    PolarGradientBand,
    /// Smooth Shepard inverse-distance weighting (`1 / d^power`) across the 4 nearest samples.
    InverseDistance {
        /// Distance exponent (`2.0` = standard inverse-square Shepard weighting).
        power: f32,
    },
}

/// Sample point in a 2D locomotion blend space (`x = strafe`, `y = forward`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BlendSample2D {
    /// 2D parameter coordinate (typically `(strafe_vel, forward_vel)`).
    pub position: Vec2,
    /// Index into `&[PoseClip]`.
    pub clip_index: usize,
    /// Playback speed multiplier (`1.0` = authored clip speed).
    pub speed_scale: f32,
}

impl BlendSample2D {
    /// Creates a 2D sample at `position` referencing `clip_index`.
    #[inline]
    pub const fn new(position: Vec2, clip_index: usize) -> Self {
        Self {
            position,
            clip_index,
            speed_scale: 1.0,
        }
    }

    /// Overrides the playback speed multiplier.
    #[inline]
    #[must_use]
    pub const fn with_speed(mut self, speed_scale: f32) -> Self {
        self.speed_scale = speed_scale;
        self
    }
}

/// Maximum active samples blended simultaneously by [`BlendSpace2D`].
pub const MAX_BLEND2D_ACTIVE: usize = 4;

/// Phase-synchronized 2D directional blend space (`directional speed × strafe angle`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct BlendSpace2D {
    samples: Vec<BlendSample2D>,
    mode: BlendMode2D,
    phase: f32,
}

impl BlendSpace2D {
    /// Creates an empty 2D blend space using [`BlendMode2D::PolarGradientBand`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Selects the 2D weight interpolation kernel.
    #[inline]
    #[must_use]
    pub const fn with_mode(mut self, mode: BlendMode2D) -> Self {
        self.mode = mode;
        self
    }

    /// Appends a 2D blend sample.
    pub fn add_sample(&mut self, sample: BlendSample2D) {
        self.samples.push(sample);
    }

    /// Builder attaching a 2D blend sample at `(position, clip_index)`.
    #[must_use]
    pub fn with_sample(mut self, position: Vec2, clip_index: usize) -> Self {
        self.add_sample(BlendSample2D::new(position, clip_index));
        self
    }

    /// Resets normalized playback phase to `0.0`.
    #[inline]
    pub fn reset_phase(&mut self) {
        self.phase = 0.0;
    }

    /// Current normalized cycle phase in `[0.0, 1.0)`.
    #[inline]
    pub fn phase(&self) -> f32 {
        self.phase
    }

    /// Registered 2D samples.
    #[inline]
    pub fn samples(&self) -> &[BlendSample2D] {
        &self.samples
    }

    /// Computes up to [`MAX_BLEND2D_ACTIVE`] normalized `(sample_index, weight)` pairs summing to `1.0`
    /// (`0` heap allocations).
    pub fn compute_weights(
        &self,
        query: Vec2,
        out: &mut [(usize, f32); MAX_BLEND2D_ACTIVE],
    ) -> usize {
        let n = self.samples.len();
        if n == 0 {
            return 0;
        }
        if n == 1 || !query.is_finite() {
            out[0] = (0, 1.0);
            return 1;
        }

        for (i, s) in self.samples.iter().enumerate() {
            if s.position.distance_squared(query) <= 1e-10 {
                out[0] = (i, 1.0);
                return 1;
            }
        }

        let mut top = [(0_usize, 0.0_f32); MAX_BLEND2D_ACTIVE];
        let mut count = 0_usize;

        match self.mode {
            BlendMode2D::InverseDistance { power } => {
                let half_p = 0.5 * power.max(0.5);
                for (i, s) in self.samples.iter().enumerate() {
                    let d2 = s.position.distance_squared(query).max(1e-10);
                    let w = d2.powf(-half_p);
                    insert_top_weight(&mut top, &mut count, i, w);
                }
            }
            BlendMode2D::PolarGradientBand => {
                let r_q = query.length();
                let theta_q = query.x.atan2(query.y);
                for (i, s_i) in self.samples.iter().enumerate() {
                    let r_i = s_i.position.length();
                    let theta_i = s_i.position.x.atan2(s_i.position.y);
                    let avg_r_qi = 0.5 * (r_q + r_i);
                    let d_ang_qi = if r_q <= 1e-4 || r_i <= 1e-4 {
                        0.0
                    } else {
                        wrap_angle_pi(theta_q - theta_i)
                    };
                    let v_qi = Vec2::new(r_q - r_i, d_ang_qi * avg_r_qi.max(0.25));

                    let mut min_band = 1.0_f32;
                    for (j, s_j) in self.samples.iter().enumerate() {
                        if i == j {
                            continue;
                        }
                        let r_j = s_j.position.length();
                        let theta_j = s_j.position.x.atan2(s_j.position.y);
                        let avg_r_ji = 0.5 * (r_j + r_i);
                        let d_ang_ji = if r_j <= 1e-4 || r_i <= 1e-4 {
                            0.0
                        } else {
                            wrap_angle_pi(theta_j - theta_i)
                        };
                        let v_ji = Vec2::new(r_j - r_i, d_ang_ji * avg_r_ji.max(0.25));
                        let denom = v_ji.length_squared();
                        if denom > 1e-8 {
                            let h = 1.0 - (v_qi.dot(v_ji) / denom);
                            if h < min_band {
                                min_band = h;
                            }
                            if min_band <= 0.0 {
                                break;
                            }
                        }
                    }
                    if min_band > 1e-6 {
                        insert_top_weight(&mut top, &mut count, i, min_band);
                    }
                }
                if count == 0 {
                    let mut best = 0;
                    let mut best_d2 = f32::INFINITY;
                    for (i, s) in self.samples.iter().enumerate() {
                        let d2 = s.position.distance_squared(query);
                        if d2 < best_d2 {
                            best_d2 = d2;
                            best = i;
                        }
                    }
                    out[0] = (best, 1.0);
                    return 1;
                }
            }
        }

        let sum: f32 = top[..count].iter().map(|&(_, w)| w).sum();
        if sum <= 1e-8 {
            out[0] = (top[0].0, 1.0);
            return 1;
        }
        let inv = 1.0 / sum;
        for k in 0..count {
            out[k] = (top[k].0, top[k].1 * inv);
        }
        count
    }

    /// Advances synchronized normalized phase by `dt` and evaluates up to 4 active directional
    /// clips into `out` (`0` allocations).
    pub fn evaluate(
        &mut self,
        dt: f32,
        query: Vec2,
        rig: &Rig,
        clips: &[PoseClip],
        scratch: &mut LocalPose,
        out: &mut LocalPose,
    ) {
        let mut active = [(0_usize, 0.0_f32); MAX_BLEND2D_ACTIVE];
        let count = self.compute_weights(query, &mut active);
        if count == 0 {
            out.reset_to_bind(rig);
            return;
        }

        let mut eff_dur = 0.0_f32;
        let mut eff_speed = 0.0_f32;
        for &(s_idx, w) in &active[..count] {
            let sample = self.samples[s_idx];
            let dur = clips
                .get(sample.clip_index)
                .map_or(1.0, |c| c.duration.max(1e-4));
            eff_dur += dur * w;
            eff_speed += sample.speed_scale * w;
        }
        if dt.is_finite() && dt > 0.0 && eff_dur > 1e-5 {
            self.phase = (self.phase + (dt * eff_speed) / eff_dur).rem_euclid(1.0);
        }

        let first_sample = self.samples[active[0].0];
        if let Some(c0) = clips.get(first_sample.clip_index) {
            c0.sample_into(rig, self.phase * c0.duration, LoopMode::Loop, out);
        } else {
            out.reset_to_bind(rig);
        }

        let mut accum_w = active[0].1;
        for &(s_idx, w) in &active[1..count] {
            if w <= 1e-6 {
                continue;
            }
            let sample = self.samples[s_idx];
            if let Some(ck) = clips.get(sample.clip_index) {
                ck.sample_into(rig, self.phase * ck.duration, LoopMode::Loop, scratch);
                accum_w += w;
                let alpha = (w / accum_w).clamp(0.0, 1.0);
                out.blend_lerp(scratch, alpha);
            }
        }
    }
}

#[inline]
fn insert_top_weight(
    top: &mut [(usize, f32); MAX_BLEND2D_ACTIVE],
    count: &mut usize,
    sample_idx: usize,
    weight: f32,
) {
    if !weight.is_finite() || weight <= 0.0 {
        return;
    }
    if *count < MAX_BLEND2D_ACTIVE {
        top[*count] = (sample_idx, weight);
        *count += 1;
        let mut k = *count - 1;
        while k > 0 && top[k].1 > top[k - 1].1 {
            top.swap(k, k - 1);
            k -= 1;
        }
    } else if weight > top[MAX_BLEND2D_ACTIVE - 1].1 {
        top[MAX_BLEND2D_ACTIVE - 1] = (sample_idx, weight);
        let mut k = MAX_BLEND2D_ACTIVE - 1;
        while k > 0 && top[k].1 > top[k - 1].1 {
            top.swap(k, k - 1);
            k -= 1;
        }
    }
}
