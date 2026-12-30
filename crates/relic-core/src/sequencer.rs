//! Deterministic multi-track cinematic camera sequencer ([`CineSequencer`]).
//!
//! Combines multi-shot dual-spline camera & look-at rails ([`CineShot`],
//! [`CatmullRomCurve3`](crate::CatmullRomCurve3)),
//! Hermite-interpolated field-of-view and thin-lens depth-of-field tracks ([`CineKeyframe`]),
//! optional Dutch-tilt camera roll, step-size-invariant bullet-time slow-motion curves
//! ([`TimeDilationKey`]), deterministic trauma-squared 6-DoF hash-noise camera shake
//! ([`CameraShake`]), chronological event cues ([`CineEvent`]), and 3D spline rail & frustum
//! wireframe visualizers ([`CineSequencer::rail_line_segments`], [`frustum_line_segments`]).
//!
//! ```
//! use relic_core::{
//!     CatmullRomCurve3, CineEvent, CinePlayback, CineSequencer, CineShot, PerspectiveCamera,
//!     TimeDilationKey, frustum_line_segments,
//! };
//! use glam::Vec3;
//!
//! let shot = CineShot::new(
//!     "establishing_crane",
//!     0.0,
//!     4.0,
//!     CatmullRomCurve3::new(vec![
//!         Vec3::new(-4.0, 3.5, 6.0),
//!         Vec3::new(0.0, 2.2, 5.0),
//!         Vec3::new(4.0, 1.8, 4.5),
//!     ]),
//!     CatmullRomCurve3::new(vec![Vec3::new(0.0, 1.0, 0.0), Vec3::new(0.0, 1.2, 0.0)]),
//! )
//! .with_fov_key(0.0, 0.85)
//! .with_fov_key(1.0, 0.65)
//! .with_focus_key(0.0, 7.0)
//! .with_focus_key(1.0, 4.8)
//! .with_aperture(2.0);
//!
//! let mut seq = CineSequencer::new()
//!     .with_shot(shot)
//!     .with_time_dilation(TimeDilationKey::new(0.0, 1.0))
//!     .with_time_dilation(TimeDilationKey::new(2.0, 0.2))
//!     .with_event(CineEvent::new("bullet_time_peak", 2.0));
//!
//! seq.play();
//! assert!(matches!(seq.playback(), CinePlayback::Playing { .. }));
//!
//! let out = seq.step(2.0);
//! assert_eq!(out.active_shot, Some(0));
//! assert_eq!(out.events.len(), 1);
//! assert!(out.scene_dt < 2.0);
//!
//! let mut cam = PerspectiveCamera::new(0.8, 16.0 / 9.0, 0.1, 50.0);
//! seq.apply_to_camera(&mut cam);
//! assert!(!seq.rail_line_segments(24).vertices.is_empty());
//! assert!(!frustum_line_segments(&cam).vertices.is_empty());
//! ```

mod preview;
mod shake;
mod tracks;

use crate::camera::{Camera, PerspectiveCamera};
use crate::world::LineSegments;

pub use preview::frustum_line_segments;
pub use shake::{
    CameraShake, CameraShakeSample, DEFAULT_SHAKE_DECAY_RATE, DEFAULT_SHAKE_FREQUENCY_HZ,
};
pub use tracks::{
    CineEvent, CineKeyframe, CinePose, CineShot, DEFAULT_CINE_F_STOP, DEFAULT_CINE_FOV_RAD,
    TimeDilationKey,
};
use tracks::{RawShotSample, integrate_time_dilation_span, sample_time_dilation, sanitize_non_neg};

/// Explicit playback state machine for a [`CineSequencer`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum CinePlayback {
    /// Sequencer is stopped at the origin of the timeline (`time == 0.0`).
    #[default]
    Stopped,
    /// Sequencer is actively advancing along the timeline at `speed` (`1.0` = real-time).
    Playing {
        /// Current timeline playhead position in seconds (`>= 0.0`).
        time: f32,
        /// Timeline playback rate multiplier (`>= 0.0`, `1.0` = real-time).
        speed: f32,
    },
    /// Sequencer is paused at an explicit timeline `time` in seconds.
    Paused {
        /// Paused timeline playhead position in seconds (`>= 0.0`).
        time: f32,
    },
}

impl CinePlayback {
    /// Current playhead timestamp in seconds (`0.0` when [`Self::Stopped`]).
    #[inline]
    #[must_use]
    pub const fn time(self) -> f32 {
        match self {
            Self::Stopped => 0.0,
            Self::Playing { time, .. } | Self::Paused { time } => time,
        }
    }

    /// Active playback speed multiplier (`0.0` when [`Self::Stopped`] or [`Self::Paused`]).
    #[inline]
    #[must_use]
    pub const fn speed(self) -> f32 {
        match self {
            Self::Playing { speed, .. } => speed,
            Self::Stopped | Self::Paused { .. } => 0.0,
        }
    }

    /// Returns `true` when in [`Self::Playing`].
    #[inline]
    #[must_use]
    pub const fn is_playing(self) -> bool {
        matches!(self, Self::Playing { .. })
    }

    /// Returns `true` when in [`Self::Paused`].
    #[inline]
    #[must_use]
    pub const fn is_paused(self) -> bool {
        matches!(self, Self::Paused { .. })
    }

    /// Returns `true` when in [`Self::Stopped`].
    #[inline]
    #[must_use]
    pub const fn is_stopped(self) -> bool {
        matches!(self, Self::Stopped)
    }
}

/// Deterministic output produced by a single [`CineSequencer::step`] advance.
#[derive(Clone, Debug, PartialEq)]
pub struct CineStepOutput {
    /// Evaluated 6-DoF world-space camera pose (including shot roll and 6-DoF camera shake).
    pub camera_pose: CinePose,
    /// Vertical field of view in radians.
    pub fov_rad: f32,
    /// Thin-lens depth-of-field focus plane distance in world units (meters).
    pub focus_distance: f32,
    /// Thin-lens depth-of-field aperture f-number (`f/N`).
    pub f_stop: f32,
    /// Time-dilated scene simulation delta-time in seconds integrated across `wall_dt`.
    pub scene_dt: f32,
    /// Index of the active [`CineShot`] in [`CineSequencer::shots`], or `None` when empty.
    pub active_shot: Option<usize>,
    /// Chronological [`CineEvent`] cues crossed during this step.
    pub events: Vec<CineEvent>,
    /// Normalized playhead progress across the sequence duration in `0.0..=1.0`.
    pub normalized_time: f32,
}

/// Deterministic multi-track cinematic camera sequencer driving multi-shot Catmull-Rom camera
/// rails, FoV & DoF racks, smoothstep bullet-time dilation, trauma-squared 6-DoF camera shake, and
/// timeline event cues.
#[derive(Clone, Debug, PartialEq)]
pub struct CineSequencer {
    playback: CinePlayback,
    shots: Vec<CineShot>,
    time_dilation: Vec<TimeDilationKey>,
    events: Vec<CineEvent>,
    shake: CameraShake,
    looping: bool,
    time_dilation_enabled: bool,
    default_speed: f32,
    /// Rearmed only at fresh cycle start (`0.0`) so cues authored at `time == 0.0` fire once on
    /// takeoff and once per loop wrap without ever double-firing across pause/resume.
    at_cycle_origin: bool,
}

impl Default for CineSequencer {
    fn default() -> Self {
        Self::new()
    }
}

impl CineSequencer {
    /// Creates an empty, stopped [`CineSequencer`] with real-time `1.0×` playback speed.
    #[must_use]
    pub fn new() -> Self {
        Self {
            playback: CinePlayback::Stopped,
            shots: Vec::new(),
            time_dilation: Vec::new(),
            events: Vec::new(),
            shake: CameraShake::new(),
            looping: false,
            time_dilation_enabled: true,
            default_speed: 1.0,
            at_cycle_origin: true,
        }
    }

    /// Appends a [`CineShot`] (kept sorted by `start_time`).
    #[must_use]
    pub fn with_shot(mut self, shot: CineShot) -> Self {
        self.add_shot(shot);
        self
    }

    /// Appends a [`CineShot`] in chronological `start_time` order and returns its sorted index.
    pub fn add_shot(&mut self, shot: CineShot) -> usize {
        let pos = self
            .shots
            .partition_point(|existing| existing.start_time <= shot.start_time);
        self.shots.insert(pos, shot);
        pos
    }

    /// Appends a [`TimeDilationKey`] to the bullet-time track (kept sorted by `time`).
    #[must_use]
    pub fn with_time_dilation(mut self, key: TimeDilationKey) -> Self {
        self.add_time_dilation(key);
        self
    }

    /// Appends a [`TimeDilationKey`] in chronological `time` order.
    pub fn add_time_dilation(&mut self, key: TimeDilationKey) {
        let pos = self
            .time_dilation
            .partition_point(|existing| existing.time <= key.time);
        self.time_dilation.insert(pos, key);
    }

    /// Appends a [`CineEvent`] cue (kept sorted by `time`).
    #[must_use]
    pub fn with_event(mut self, event: CineEvent) -> Self {
        self.add_event(event);
        self
    }

    /// Appends a [`CineEvent`] cue in chronological `time` order.
    pub fn add_event(&mut self, event: CineEvent) {
        let pos = self
            .events
            .partition_point(|existing| existing.time <= event.time);
        self.events.insert(pos, event);
    }

    /// Replaces the [`CameraShake`] configuration.
    #[must_use]
    pub fn with_shake(mut self, shake: CameraShake) -> Self {
        self.shake = shake;
        self
    }

    /// Configures whether playback loops seamlessly when reaching [`Self::duration`].
    #[must_use]
    pub const fn with_looping(mut self, looping: bool) -> Self {
        self.looping = looping;
        self
    }

    /// Sets the default playback speed multiplier (`>= 0.0`, `1.0` = real-time).
    #[must_use]
    pub fn with_speed(mut self, speed: f32) -> Self {
        self.set_speed(speed);
        self
    }

    /// Current [`CinePlayback`] state.
    #[inline]
    #[must_use]
    pub const fn playback(&self) -> CinePlayback {
        self.playback
    }

    /// Explicitly replaces the [`CinePlayback`] state (sanitizing timestamps and speeds).
    pub fn set_playback(&mut self, playback: CinePlayback) {
        let dur = self.duration();
        let clamp_t = |t: f32| {
            let clean = sanitize_non_neg(t);
            if dur > 0.0 { clean.min(dur) } else { clean }
        };
        match playback {
            CinePlayback::Stopped => {
                self.playback = CinePlayback::Stopped;
                self.at_cycle_origin = true;
            }
            CinePlayback::Playing { time, speed } => {
                let t = clamp_t(time);
                let spd = sanitize_non_neg(speed);
                self.default_speed = spd;
                self.at_cycle_origin = t <= 0.0;
                self.playback = CinePlayback::Playing {
                    time: t,
                    speed: spd,
                };
            }
            CinePlayback::Paused { time } => {
                let t = clamp_t(time);
                self.at_cycle_origin = t <= 0.0;
                self.playback = CinePlayback::Paused { time: t };
            }
        }
    }

    /// Chronologically ordered slice of [`CineShot`]s.
    #[inline]
    #[must_use]
    pub fn shots(&self) -> &[CineShot] {
        &self.shots
    }

    /// Chronologically ordered slice of [`TimeDilationKey`]s.
    #[inline]
    #[must_use]
    pub fn time_dilation_keys(&self) -> &[TimeDilationKey] {
        &self.time_dilation
    }

    /// Chronologically ordered slice of [`CineEvent`]s.
    #[inline]
    #[must_use]
    pub fn events(&self) -> &[CineEvent] {
        &self.events
    }

    /// Shared access to the 6-DoF [`CameraShake`] generator.
    #[inline]
    #[must_use]
    pub const fn shake(&self) -> &CameraShake {
        &self.shake
    }

    /// Mutable access to the 6-DoF [`CameraShake`] generator.
    #[inline]
    pub fn shake_mut(&mut self) -> &mut CameraShake {
        &mut self.shake
    }

    /// Injects `amount` (`0.0..=1.0`) of trauma into the camera shake generator.
    #[inline]
    pub fn add_trauma(&mut self, amount: f32) {
        self.shake.add_trauma(amount);
    }

    /// Whether playback wraps back to `0.0` upon reaching [`Self::duration`].
    #[inline]
    #[must_use]
    pub const fn is_looping(&self) -> bool {
        self.looping
    }

    /// Enables or disables seamless looping at [`Self::duration`].
    #[inline]
    pub fn set_looping(&mut self, looping: bool) {
        self.looping = looping;
    }

    /// Whether the [`TimeDilationKey`] bullet-time track is active (default `true`).
    #[inline]
    #[must_use]
    pub const fn time_dilation_enabled(&self) -> bool {
        self.time_dilation_enabled
    }

    /// Enables or bypasses (`1.0×` unity scene time) the [`TimeDilationKey`] bullet-time track.
    #[inline]
    pub fn set_time_dilation_enabled(&mut self, enabled: bool) {
        self.time_dilation_enabled = enabled;
    }

    /// Total sequence duration in seconds across all shots (or the latest event/dilation key when
    /// no shots are present).
    #[must_use]
    pub fn duration(&self) -> f32 {
        if !self.shots.is_empty() {
            return self
                .shots
                .iter()
                .map(|s| s.end_time)
                .fold(0.0_f32, f32::max);
        }
        let max_ev = self.events.iter().map(|e| e.time).fold(0.0_f32, f32::max);
        let max_td = self
            .time_dilation
            .iter()
            .map(|k| k.time)
            .fold(0.0_f32, f32::max);
        max_ev.max(max_td)
    }

    /// Current timeline playhead position in seconds.
    #[inline]
    #[must_use]
    pub const fn time(&self) -> f32 {
        self.playback.time()
    }

    /// Current normalized playhead progress in `0.0..=1.0`.
    #[inline]
    #[must_use]
    pub fn normalized_time(&self) -> f32 {
        let dur = self.duration();
        if dur <= 1e-6 {
            0.0
        } else {
            (self.playback.time() / dur).clamp(0.0, 1.0)
        }
    }

    /// Whether either timeline playback or decaying trauma camera shake is still in motion.
    #[inline]
    #[must_use]
    pub fn is_animating(&self) -> bool {
        (self.playback.is_playing() && self.playback.speed() > 0.0) || self.shake.is_active()
    }

    /// Updates playback speed (`>= 0.0`), updating the active speed immediately if currently
    /// [`CinePlayback::Playing`].
    pub fn set_speed(&mut self, speed: f32) {
        let spd = if speed.is_finite() {
            speed.max(0.0)
        } else {
            1.0
        };
        self.default_speed = spd;
        if let CinePlayback::Playing { time, .. } = self.playback {
            self.playback = CinePlayback::Playing { time, speed: spd };
        }
    }

    /// Starts or resumes playback at the configured speed (restarting from `0.0` if previously
    /// [`CinePlayback::Stopped`] or paused at the end of a non-looping sequence).
    pub fn play(&mut self) {
        let spd = self.default_speed;
        let dur = self.duration();
        match self.playback {
            CinePlayback::Stopped => {
                self.at_cycle_origin = true;
                self.playback = CinePlayback::Playing {
                    time: 0.0,
                    speed: spd,
                };
            }
            CinePlayback::Paused { time } => {
                if !self.looping && dur > 0.0 && time >= dur {
                    self.at_cycle_origin = true;
                    self.playback = CinePlayback::Playing {
                        time: 0.0,
                        speed: spd,
                    };
                } else {
                    self.playback = CinePlayback::Playing { time, speed: spd };
                }
            }
            CinePlayback::Playing { .. } => {}
        }
    }

    /// Starts or resumes playback at an explicit `speed` multiplier (`>= 0.0`).
    pub fn play_with_speed(&mut self, speed: f32) {
        self.set_speed(speed);
        self.play();
    }

    /// Pauses playback at the current playhead timestamp.
    pub fn pause(&mut self) {
        let t = self.playback.time();
        self.playback = CinePlayback::Paused { time: t };
    }

    /// Toggles between [`CinePlayback::Playing`] and [`CinePlayback::Paused`].
    pub fn toggle_play_pause(&mut self) {
        if self.playback.is_playing() {
            self.pause();
        } else {
            self.play();
        }
    }

    /// Stops playback and resets the playhead to `0.0` ([`CinePlayback::Stopped`]).
    pub fn stop(&mut self) {
        self.playback = CinePlayback::Stopped;
        self.at_cycle_origin = true;
    }

    /// Scrubs the playhead to `time` seconds (`0.0..=duration`) without firing intermediate events.
    ///
    /// Preserves [`CinePlayback::Playing`] when already playing, or transitions
    /// [`CinePlayback::Stopped`] into [`CinePlayback::Paused`].
    pub fn seek(&mut self, time: f32) {
        let dur = self.duration();
        let clean = sanitize_non_neg(time);
        let clamped = if dur > 0.0 { clean.min(dur) } else { 0.0 };
        self.at_cycle_origin = clamped <= 0.0;
        self.playback = match self.playback {
            CinePlayback::Playing { speed, .. } => CinePlayback::Playing {
                time: clamped,
                speed,
            },
            CinePlayback::Stopped | CinePlayback::Paused { .. } => {
                CinePlayback::Paused { time: clamped }
            }
        };
    }

    /// Scrubs the playhead to normalized timeline progress `u ∈ 0.0..=1.0`.
    pub fn seek_normalized(&mut self, u: f32) {
        let clean_u = if u.is_finite() {
            u.clamp(0.0, 1.0)
        } else {
            0.0
        };
        self.seek(clean_u * self.duration());
    }

    /// Instantaneous scene time-dilation multiplier (`scale >= 0.0`) at the current playhead.
    #[must_use]
    pub fn current_time_dilation(&self) -> f32 {
        if !self.time_dilation_enabled {
            return 1.0;
        }
        sample_time_dilation(&self.time_dilation, self.playback.time())
    }

    /// Index of the [`CineShot`] active at `timeline_time`, or `None` when [`Self::shots`] is empty.
    #[must_use]
    pub fn active_shot_at(&self, timeline_time: f32) -> Option<usize> {
        if self.shots.is_empty() {
            return None;
        }
        let t = sanitize_non_neg(timeline_time);
        if t < self.shots[0].start_time {
            return Some(0);
        }
        let mut active = 0_usize;
        for (idx, shot) in self.shots.iter().enumerate() {
            if t >= shot.start_time {
                active = idx;
            } else {
                break;
            }
        }
        Some(active)
    }

    fn evaluate_at(&self, timeline_time: f32) -> (Option<usize>, RawShotSample, CinePose) {
        let active_idx = self.active_shot_at(timeline_time);
        let raw = match active_idx.and_then(|i| self.shots.get(i)) {
            Some(shot) => shot.sample_at(timeline_time),
            None => RawShotSample {
                pose: CinePose::default(),
                fov_rad: DEFAULT_CINE_FOV_RAD,
                focus_distance: 5.0,
                f_stop: DEFAULT_CINE_F_STOP,
            },
        };
        let shaken_pose = raw.pose.with_shake(self.shake.sample());
        (active_idx, raw, shaken_pose)
    }

    fn integrate_dilation(&self, t0: f32, t1: f32) -> f32 {
        if t1 <= t0 {
            return 0.0;
        }
        if !self.time_dilation_enabled {
            return t1 - t0;
        }
        integrate_time_dilation_span(&self.time_dilation, t0, t1)
    }

    fn collect_events_in_span(
        &self,
        t0: f32,
        t1: f32,
        include_start: bool,
        out: &mut Vec<CineEvent>,
    ) {
        if t1 < t0 || (t1 <= t0 && !include_start) {
            return;
        }
        let start_idx = if include_start {
            self.events.partition_point(|e| e.time < t0)
        } else {
            self.events.partition_point(|e| e.time <= t0)
        };
        for ev in &self.events[start_idx..] {
            if ev.time > t1 {
                break;
            }
            out.push(ev.clone());
        }
    }

    /// Evaluates the current camera pose, lens parameters, and active shot without advancing time.
    #[must_use]
    pub fn evaluate(&self) -> CineStepOutput {
        let t = self.playback.time();
        let (active_shot, raw, camera_pose) = self.evaluate_at(t);
        CineStepOutput {
            camera_pose,
            fov_rad: raw.fov_rad,
            focus_distance: raw.focus_distance,
            f_stop: raw.f_stop,
            scene_dt: 0.0,
            active_shot,
            events: Vec::new(),
            normalized_time: self.normalized_time(),
        }
    }

    /// Advances the sequencer deterministically by `wall_dt` seconds, integrating time-dilated
    /// `scene_dt`, decaying 6-DoF trauma shake, firing crossed [`CineEvent`] cues once, and
    /// returning the evaluated [`CineStepOutput`].
    pub fn step(&mut self, wall_dt: f32) -> CineStepOutput {
        let dt = sanitize_non_neg(wall_dt);
        let _shake_sample = self.shake.step(dt);

        let mut scene_dt = 0.0_f32;
        let mut fired_events = Vec::new();

        if let CinePlayback::Playing {
            time: prev_time,
            speed,
        } = self.playback
        {
            let spd = sanitize_non_neg(speed);
            let timeline_dt = dt * spd;
            let dur = self.duration();

            if timeline_dt > 0.0 {
                if dur <= 1e-6 {
                    let scale = if self.time_dilation_enabled {
                        sample_time_dilation(&self.time_dilation, 0.0)
                    } else {
                        1.0
                    };
                    scene_dt = scale * timeline_dt;
                    if self.at_cycle_origin {
                        self.collect_events_in_span(0.0, 0.0, true, &mut fired_events);
                        self.at_cycle_origin = false;
                    }
                    if !self.looping {
                        self.playback = CinePlayback::Paused { time: 0.0 };
                    }
                } else if !self.looping {
                    let raw_next = prev_time + timeline_dt;
                    let next_time = raw_next.min(dur);
                    scene_dt = self.integrate_dilation(prev_time, next_time);
                    let include_start = self.at_cycle_origin && prev_time <= 0.0;
                    self.collect_events_in_span(
                        prev_time,
                        next_time,
                        include_start,
                        &mut fired_events,
                    );
                    self.at_cycle_origin = false;
                    if raw_next >= dur {
                        self.playback = CinePlayback::Paused { time: dur };
                    } else {
                        self.playback = CinePlayback::Playing {
                            time: next_time,
                            speed: spd,
                        };
                    }
                } else {
                    let raw_next = prev_time + timeline_dt;
                    if raw_next < dur {
                        scene_dt = self.integrate_dilation(prev_time, raw_next);
                        let include_start = self.at_cycle_origin && prev_time <= 0.0;
                        self.collect_events_in_span(
                            prev_time,
                            raw_next,
                            include_start,
                            &mut fired_events,
                        );
                        self.at_cycle_origin = false;
                        self.playback = CinePlayback::Playing {
                            time: raw_next,
                            speed: spd,
                        };
                    } else {
                        let include_start = self.at_cycle_origin && prev_time <= 0.0;
                        let mut total_dt = self.integrate_dilation(prev_time, dur);
                        self.collect_events_in_span(
                            prev_time,
                            dur,
                            include_start,
                            &mut fired_events,
                        );

                        let rem = raw_next - dur;
                        let full_cycles = (rem / dur).floor() as u32;
                        let wrapped = (rem - (full_cycles as f32) * dur).clamp(0.0, dur);
                        if full_cycles > 0 {
                            let cycle_dt = self.integrate_dilation(0.0, dur);
                            total_dt += cycle_dt * (full_cycles as f32);
                            for _ in 0..full_cycles {
                                self.collect_events_in_span(0.0, dur, true, &mut fired_events);
                            }
                        }
                        if wrapped > 0.0 {
                            total_dt += self.integrate_dilation(0.0, wrapped);
                            self.collect_events_in_span(0.0, wrapped, true, &mut fired_events);
                            self.at_cycle_origin = false;
                        } else {
                            self.at_cycle_origin = true;
                        }
                        scene_dt = total_dt;
                        self.playback = CinePlayback::Playing {
                            time: wrapped,
                            speed: spd,
                        };
                    }
                }
            }
        }

        let current_time = self.playback.time();
        let (active_shot, raw, camera_pose) = self.evaluate_at(current_time);
        CineStepOutput {
            camera_pose,
            fov_rad: raw.fov_rad,
            focus_distance: raw.focus_distance,
            f_stop: raw.f_stop,
            scene_dt,
            active_shot,
            events: fired_events,
            normalized_time: self.normalized_time(),
        }
    }

    /// Writes the sequencer's current evaluated 6-DoF camera pose and vertical field of view into
    /// `camera` (preserving `camera`'s aspect ratio and near/far clip distances).
    pub fn apply_to_camera(&self, camera: &mut PerspectiveCamera) {
        let (_, raw, camera_pose) = self.evaluate_at(self.playback.time());
        camera_pose.apply_to_perspective(camera, raw.fov_rad);
    }

    /// Builds world-space 3D [`LineSegments`] visualizing every [`CineShot`]'s Catmull-Rom camera
    /// rail (`samples_per_shot` chords per shot, control-point diamond markers, and look-at ticks).
    #[must_use]
    pub fn rail_line_segments(&self, samples_per_shot: usize) -> LineSegments {
        preview::build_rail_line_segments(&self.shots, samples_per_shot)
    }

    /// Builds world-space 3D [`LineSegments`] visualizing `camera`'s view frustum pyramid.
    #[inline]
    #[must_use]
    pub fn frustum_line_segments(camera: &Camera) -> LineSegments {
        preview::frustum_line_segments(camera)
    }
}

#[cfg(test)]
mod tests;
