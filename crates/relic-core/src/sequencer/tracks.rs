//! Keyframed shot tracks, 6-DoF camera pose construction, timeline events, and analytic
//! smoothstep time-dilation integration for [`super::CineSequencer`].

use glam::{Mat3, Quat, Vec3};

use crate::camera::{PerspectiveCamera, Projection};
use crate::curve::{CatmullRomCurve3, Curve};
use crate::math::smoothstep;
use crate::scene::Transform;

use super::shake::CameraShakeSample;

/// Default vertical field of view in radians (`~45.8°`) when a [`CineShot`] declares no FoV keys.
pub const DEFAULT_CINE_FOV_RAD: f32 = 0.8;

/// Default lens aperture f-number (`f/2.8`) when a [`CineShot`] declares no aperture keys.
pub const DEFAULT_CINE_F_STOP: f32 = 2.8;

/// Minimum clamped vertical FoV in radians (`~5.7°`).
const MIN_FOV_RAD: f32 = 0.1;

/// Maximum clamped vertical FoV in radians (`~160°`).
const MAX_FOV_RAD: f32 = 2.8;

/// Minimum clamped focus plane distance in world units (meters).
const MIN_FOCUS_DISTANCE: f32 = 0.05;

/// Minimum clamped lens aperture f-number.
const MIN_F_STOP: f32 = 0.7;

#[inline]
pub(super) fn sanitize_non_neg(v: f32) -> f32 {
    if v.is_finite() && v > 0.0 { v } else { 0.0 }
}

#[inline]
fn sanitize_or(v: f32, fallback: f32) -> f32 {
    if v.is_finite() { v } else { fallback }
}

/// Scalar keyframe `(t, value)` evaluated over a [`CineShot`]'s normalized progress `t ∈ 0.0..=1.0`
/// using Hermite smoothstep interpolation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CineKeyframe {
    /// Normalized shot progress in `0.0..=1.0`.
    pub t: f32,
    /// Keyed scalar value (vertical FoV in radians, focus distance in meters, or aperture f-stop).
    pub value: f32,
}

impl CineKeyframe {
    /// Creates a scalar keyframe at normalized shot time `t` (`0.0..=1.0`).
    #[inline]
    #[must_use]
    pub fn new(t: f32, value: f32) -> Self {
        Self {
            t: sanitize_or(t, 0.0).clamp(0.0, 1.0),
            value: sanitize_or(value, 0.0),
        }
    }
}

pub(super) fn sample_keyframes(keys: &[CineKeyframe], local_t: f32, fallback: f32) -> f32 {
    let Some(first) = keys.first() else {
        return fallback;
    };
    let t = sanitize_or(local_t, 0.0).clamp(0.0, 1.0);
    if t <= first.t {
        return first.value;
    }
    if let Some(last) = keys.last()
        && t >= last.t
    {
        return last.value;
    }
    let hi = keys.partition_point(|k| k.t < t);
    if hi == 0 {
        return first.value;
    }
    let Some(k1) = keys.get(hi) else {
        return keys.last().map_or(fallback, |k| k.value);
    };
    let k0 = keys[hi - 1];
    let alpha = smoothstep(k0.t, k1.t, t);
    k0.value + (k1.value - k0.value) * alpha
}

fn insert_sorted_key(keys: &mut Vec<CineKeyframe>, key: CineKeyframe) {
    let pos = keys.partition_point(|k| k.t <= key.t);
    keys.insert(pos, key);
}

/// Evaluated 6-DoF world-space camera pose (eye position, look-at target, up vector, and
/// right-handed orientation where local `-Z` points forward and `+Y` points up).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CinePose {
    /// World-space camera eye position.
    pub position: Vec3,
    /// World-space look-at target point.
    pub target: Vec3,
    /// World-space camera up vector (incorporating optional Dutch-tilt roll and rotational shake).
    pub up: Vec3,
    /// Right-handed world-space camera orientation (`-Z` forward, `+Y` up, `+X` right).
    pub orientation: Quat,
}

impl Default for CinePose {
    fn default() -> Self {
        Self::look_at(Vec3::new(0.0, 0.0, 5.0), Vec3::ZERO, 0.0)
    }
}

impl CinePose {
    /// Constructs a right-handed look-at camera pose from `position` toward `target` with an
    /// optional optical-axis roll (`roll_rad`, counter-clockwise around the forward look ray).
    #[must_use]
    pub fn look_at(position: Vec3, target: Vec3, roll_rad: f32) -> Self {
        let clean_pos = if position.is_finite() {
            position
        } else {
            Vec3::new(0.0, 0.0, 5.0)
        };
        let clean_target = if target.is_finite() {
            target
        } else {
            Vec3::ZERO
        };
        let delta = clean_target - clean_pos;
        let dist = delta.length();
        let forward = if dist > 1e-5 {
            delta / dist
        } else {
            Vec3::NEG_Z
        };
        let world_up = if forward.y.abs() < 0.999 {
            Vec3::Y
        } else {
            Vec3::Z
        };
        let right0 = forward.cross(world_up).normalize_or(Vec3::X);
        let up0 = right0.cross(forward).normalize_or(Vec3::Y);
        let base_rot = Quat::from_mat3(&Mat3::from_cols(right0, up0, -forward));
        let clean_roll = sanitize_or(roll_rad, 0.0);
        let orientation = if clean_roll.abs() > 1e-7 {
            (Quat::from_axis_angle(forward, clean_roll) * base_rot).normalize()
        } else {
            base_rot.normalize()
        };
        let up = orientation * Vec3::Y;
        let resolved_target = if dist > 1e-5 {
            clean_target
        } else {
            clean_pos + forward
        };
        Self {
            position: clean_pos,
            target: resolved_target,
            up,
            orientation,
        }
    }

    /// Applies a 6-DoF camera-local [`CameraShakeSample`] on top of this pose, preserving target
    /// distance.
    #[must_use]
    pub fn with_shake(self, shake: CameraShakeSample) -> Self {
        if !shake.is_non_zero() {
            return self;
        }
        let look_dist = (self.target - self.position)
            .length()
            .max(MIN_FOCUS_DISTANCE);
        let position = self.position + self.orientation * shake.local_offset;
        let orientation = (self.orientation * shake.local_rotation).normalize();
        let forward = orientation * Vec3::NEG_Z;
        let up = orientation * Vec3::Y;
        let target = position + forward * look_dist;
        Self {
            position,
            target,
            up,
            orientation,
        }
    }

    /// Unit forward direction (`orientation * -Z`).
    #[inline]
    #[must_use]
    pub fn forward(&self) -> Vec3 {
        self.orientation * Vec3::NEG_Z
    }

    /// Unit right direction (`orientation * +X`).
    #[inline]
    #[must_use]
    pub fn right(&self) -> Vec3 {
        self.orientation * Vec3::X
    }

    /// Converts this camera pose into a scene-graph [`Transform`].
    #[inline]
    #[must_use]
    pub fn to_transform(&self) -> Transform {
        Transform::from_translation(self.position).with_rotation(self.orientation)
    }

    /// Writes this pose and vertical field of view (`fov_rad`) into `camera`.
    pub fn apply_to_perspective(&self, camera: &mut PerspectiveCamera, fov_rad: f32) {
        camera.eye = self.position;
        camera.target = self.target;
        camera.up = self.up;
        let clamped_fov =
            sanitize_or(fov_rad, DEFAULT_CINE_FOV_RAD).clamp(MIN_FOV_RAD, MAX_FOV_RAD);
        if let Projection::Perspective { fov_y_rad, .. } = &mut camera.projection {
            *fov_y_rad = clamped_fov;
        }
    }
}

/// Evaluated camera and optical parameters of a single [`CineShot`] before global camera shake.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct RawShotSample {
    pub(super) pose: CinePose,
    pub(super) fov_rad: f32,
    pub(super) focus_distance: f32,
    pub(super) f_stop: f32,
}

/// One cinematic camera cut spanning `[start_time, end_time]` along dual 3D Catmull-Rom splines
/// (camera eye rail + look-at target rail) with keyframed FoV, thin-lens DoF focus & aperture, and
/// optional Dutch-tilt roll.
#[derive(Clone, Debug, PartialEq)]
pub struct CineShot {
    /// Human-readable shot identifier (e.g. `"crane_establish"`, `"bullet_dolly"`).
    pub name: String,
    /// Timeline start timestamp in seconds (`>= 0.0`).
    pub start_time: f32,
    /// Timeline end timestamp in seconds (`>= start_time`).
    pub end_time: f32,
    /// World-space camera eye spline evaluated over normalized shot progress `0.0..=1.0`.
    pub position_spline: CatmullRomCurve3,
    /// World-space look-at target spline evaluated over normalized shot progress `0.0..=1.0`.
    pub target_spline: CatmullRomCurve3,
    /// Keyframed vertical FoV track in radians (sorted by `t ∈ 0.0..=1.0`).
    pub fov_keyframes: Vec<CineKeyframe>,
    /// Keyframed DoF focal-plane distance track in world units / meters (empty = auto follow-focus
    /// on `target_spline`).
    pub focus_keyframes: Vec<CineKeyframe>,
    /// Keyframed DoF lens aperture f-stop track (`f/N`; sorted by `t ∈ 0.0..=1.0`).
    pub aperture_keyframes: Vec<CineKeyframe>,
    /// Optional optical-axis Dutch-tilt roll angle in radians.
    pub roll_rad: Option<f32>,
}

impl CineShot {
    /// Creates a shot over `[start_time, end_time]` driven by `position_spline` and
    /// `target_spline`.
    #[must_use]
    pub fn new(
        name: impl Into<String>,
        start_time: f32,
        end_time: f32,
        position_spline: CatmullRomCurve3,
        target_spline: CatmullRomCurve3,
    ) -> Self {
        let start = sanitize_non_neg(start_time);
        let end = sanitize_non_neg(end_time).max(start);
        Self {
            name: name.into(),
            start_time: start,
            end_time: end,
            position_spline,
            target_spline,
            fov_keyframes: Vec::new(),
            focus_keyframes: Vec::new(),
            aperture_keyframes: Vec::new(),
            roll_rad: None,
        }
    }

    /// Sets a constant vertical field of view in radians across the shot.
    #[must_use]
    pub fn with_fov(mut self, fov_rad: f32) -> Self {
        self.fov_keyframes.clear();
        self.fov_keyframes.push(CineKeyframe::new(
            0.0,
            fov_rad.clamp(MIN_FOV_RAD, MAX_FOV_RAD),
        ));
        self
    }

    /// Inserts a vertical field-of-view keyframe `(t, fov_rad)` at normalized shot time
    /// `t ∈ 0.0..=1.0`.
    #[must_use]
    pub fn with_fov_key(mut self, t: f32, fov_rad: f32) -> Self {
        let clamped = sanitize_or(fov_rad, DEFAULT_CINE_FOV_RAD).clamp(MIN_FOV_RAD, MAX_FOV_RAD);
        insert_sorted_key(&mut self.fov_keyframes, CineKeyframe::new(t, clamped));
        self
    }

    /// Replaces the shot's vertical FoV track with `keyframes` (sorted chronologically).
    #[must_use]
    pub fn with_fov_keyframes(mut self, keyframes: impl IntoIterator<Item = CineKeyframe>) -> Self {
        self.fov_keyframes.clear();
        for key in keyframes {
            let clamped =
                sanitize_or(key.value, DEFAULT_CINE_FOV_RAD).clamp(MIN_FOV_RAD, MAX_FOV_RAD);
            insert_sorted_key(&mut self.fov_keyframes, CineKeyframe::new(key.t, clamped));
        }
        self
    }

    /// Sets a constant depth-of-field focus distance in world units (meters).
    #[must_use]
    pub fn with_focus_distance(mut self, focus_distance: f32) -> Self {
        self.focus_keyframes.clear();
        let d = sanitize_or(focus_distance, 5.0).max(MIN_FOCUS_DISTANCE);
        self.focus_keyframes.push(CineKeyframe::new(0.0, d));
        self
    }

    /// Inserts a depth-of-field focus-distance keyframe `(t, focus_distance)` at normalized shot
    /// time `t ∈ 0.0..=1.0`.
    #[must_use]
    pub fn with_focus_key(mut self, t: f32, focus_distance: f32) -> Self {
        let d = sanitize_or(focus_distance, 5.0).max(MIN_FOCUS_DISTANCE);
        insert_sorted_key(&mut self.focus_keyframes, CineKeyframe::new(t, d));
        self
    }

    /// Replaces the shot's DoF focus-distance track with `keyframes` (sorted chronologically).
    #[must_use]
    pub fn with_focus_keyframes(
        mut self,
        keyframes: impl IntoIterator<Item = CineKeyframe>,
    ) -> Self {
        self.focus_keyframes.clear();
        for key in keyframes {
            let d = sanitize_or(key.value, 5.0).max(MIN_FOCUS_DISTANCE);
            insert_sorted_key(&mut self.focus_keyframes, CineKeyframe::new(key.t, d));
        }
        self
    }

    /// Sets a constant depth-of-field lens aperture f-number (`f_stop`, e.g. `1.8` or `2.8`).
    #[must_use]
    pub fn with_aperture(mut self, f_stop: f32) -> Self {
        self.aperture_keyframes.clear();
        let f = sanitize_or(f_stop, DEFAULT_CINE_F_STOP).max(MIN_F_STOP);
        self.aperture_keyframes.push(CineKeyframe::new(0.0, f));
        self
    }

    /// Inserts a depth-of-field aperture f-stop keyframe `(t, f_stop)` at normalized shot time
    /// `t ∈ 0.0..=1.0`.
    #[must_use]
    pub fn with_aperture_key(mut self, t: f32, f_stop: f32) -> Self {
        let f = sanitize_or(f_stop, DEFAULT_CINE_F_STOP).max(MIN_F_STOP);
        insert_sorted_key(&mut self.aperture_keyframes, CineKeyframe::new(t, f));
        self
    }

    /// Replaces the shot's DoF aperture f-stop track with `keyframes` (sorted chronologically).
    #[must_use]
    pub fn with_aperture_keyframes(
        mut self,
        keyframes: impl IntoIterator<Item = CineKeyframe>,
    ) -> Self {
        self.aperture_keyframes.clear();
        for key in keyframes {
            let f = sanitize_or(key.value, DEFAULT_CINE_F_STOP).max(MIN_F_STOP);
            insert_sorted_key(&mut self.aperture_keyframes, CineKeyframe::new(key.t, f));
        }
        self
    }

    /// Sets an optical-axis roll (Dutch tilt) angle in radians.
    #[must_use]
    pub fn with_roll(mut self, roll_rad: f32) -> Self {
        self.roll_rad = Some(sanitize_or(roll_rad, 0.0));
        self
    }

    /// Sets or clears (`None`) the optical-axis roll angle in radians.
    #[must_use]
    pub fn with_optional_roll(mut self, roll_rad: Option<f32>) -> Self {
        self.roll_rad = roll_rad.map(|r| sanitize_or(r, 0.0));
        self
    }

    /// Duration of this shot in seconds (`end_time - start_time`, `>= 0.0`).
    #[inline]
    #[must_use]
    pub fn duration(&self) -> f32 {
        (self.end_time - self.start_time).max(0.0)
    }

    /// Maps a global `timeline_time` (in seconds) into normalized shot progress `0.0..=1.0`.
    #[inline]
    #[must_use]
    pub fn local_t(&self, timeline_time: f32) -> f32 {
        let dur = self.duration();
        if dur <= 1e-6 {
            return if timeline_time < self.start_time {
                0.0
            } else {
                1.0
            };
        }
        ((sanitize_or(timeline_time, 0.0) - self.start_time) / dur).clamp(0.0, 1.0)
    }

    pub(super) fn sample_at(&self, timeline_time: f32) -> RawShotSample {
        let u = self.local_t(timeline_time);
        let eye = self.position_spline.point(u);
        let target = self.target_spline.point(u);
        let roll = self.roll_rad.unwrap_or(0.0);
        let pose = CinePose::look_at(eye, target, roll);
        let fov_rad = sample_keyframes(&self.fov_keyframes, u, DEFAULT_CINE_FOV_RAD)
            .clamp(MIN_FOV_RAD, MAX_FOV_RAD);
        let auto_focus = (pose.target - pose.position)
            .length()
            .max(MIN_FOCUS_DISTANCE);
        let focus_distance =
            sample_keyframes(&self.focus_keyframes, u, auto_focus).max(MIN_FOCUS_DISTANCE);
        let f_stop =
            sample_keyframes(&self.aperture_keyframes, u, DEFAULT_CINE_F_STOP).max(MIN_F_STOP);
        RawShotSample {
            pose,
            fov_rad,
            focus_distance,
            f_stop,
        }
    }
}

/// Timeline time-dilation keyframe mapping timeline `time` (seconds) to a scene simulation speed
/// multiplier `scale` (`1.0` = real-time, `0.15` = bullet-time slow-mo, `0.0` = frozen world).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TimeDilationKey {
    /// Timeline timestamp in seconds (`>= 0.0`).
    pub time: f32,
    /// Scene simulation rate multiplier (`>= 0.0`).
    pub scale: f32,
}

impl TimeDilationKey {
    /// Creates a time-dilation keyframe at `time` seconds with simulation multiplier `scale`.
    #[inline]
    #[must_use]
    pub fn new(time: f32, scale: f32) -> Self {
        Self {
            time: sanitize_non_neg(time),
            scale: sanitize_non_neg(scale),
        }
    }
}

/// Evaluates the instantaneous smoothstep time-dilation curve at `time`.
pub(super) fn sample_time_dilation(keys: &[TimeDilationKey], time: f32) -> f32 {
    let Some(first) = keys.first() else {
        return 1.0;
    };
    let t = sanitize_non_neg(time);
    if t <= first.time {
        return first.scale;
    }
    if let Some(last) = keys.last()
        && t >= last.time
    {
        return last.scale;
    }
    let hi = keys.partition_point(|k| k.time < t);
    if hi == 0 {
        return first.scale;
    }
    let Some(k1) = keys.get(hi) else {
        return keys.last().map_or(1.0, |k| k.scale);
    };
    let k0 = keys[hi - 1];
    let alpha = smoothstep(k0.time, k1.time, t);
    k0.scale + (k1.scale - k0.scale) * alpha
}

/// Closed-form antiderivative of Hermite smoothstep `s0 + (s1 - s0) * (3u^2 - 2u^3)` over `u`.
#[inline]
fn smoothstep_antiderivative(s0: f32, s1: f32, u: f32) -> f32 {
    let u2 = u * u;
    let u3 = u2 * u;
    s0 * u + (s1 - s0) * (u3 - 0.5 * u2 * u2)
}

/// Exact piecewise analytic integral $\int_{t_0}^{t_1} \text{scale}(t)\,dt$ of the smoothstep
/// [`TimeDilationKey`] curve over `[t0, t1]` (`t1 >= t0`), guaranteeing step-size invariance
/// whether stepped at `1 Hz` or `240 Hz`.
pub(super) fn integrate_time_dilation_span(keys: &[TimeDilationKey], t0: f32, t1: f32) -> f32 {
    if t1 <= t0 {
        return 0.0;
    }
    let Some(first) = keys.first() else {
        return t1 - t0;
    };
    let mut sum = 0.0_f32;
    if t0 < first.time {
        let hi = t1.min(first.time);
        sum += first.scale * (hi - t0);
    }
    for pair in keys.windows(2) {
        let (a, b) = (pair[0], pair[1]);
        let lo = t0.max(a.time);
        let hi = t1.min(b.time);
        if hi <= lo {
            continue;
        }
        let span = b.time - a.time;
        if span <= 1e-6 {
            sum += 0.5 * (a.scale + b.scale) * (hi - lo);
        } else {
            let u0 = ((lo - a.time) / span).clamp(0.0, 1.0);
            let u1 = ((hi - a.time) / span).clamp(0.0, 1.0);
            sum += span
                * (smoothstep_antiderivative(a.scale, b.scale, u1)
                    - smoothstep_antiderivative(a.scale, b.scale, u0));
        }
    }
    if let Some(last) = keys.last()
        && t1 > last.time
    {
        let lo = t0.max(last.time);
        sum += last.scale * (t1 - lo);
    }
    sum.max(0.0)
}

/// Named timeline cue fired deterministically when [`super::CineSequencer::step`] crosses `time`.
#[derive(Clone, Debug, PartialEq)]
pub struct CineEvent {
    /// Event cue identifier (e.g. `"impact_shake"`, `"rack_focus"`).
    pub name: String,
    /// Timeline timestamp in seconds (`>= 0.0`).
    pub time: f32,
}

impl CineEvent {
    /// Creates a named timeline event cue at `time` seconds (`>= 0.0`).
    #[must_use]
    pub fn new(name: impl Into<String>, time: f32) -> Self {
        Self {
            name: name.into(),
            time: sanitize_non_neg(time),
        }
    }
}
