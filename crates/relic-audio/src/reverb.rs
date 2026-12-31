//! Acoustic reverb zones (`Aabb` / `Sphere`), presets (`Room`, `Hall`, `Cathedral`, `Tunnel`),
//! and a pre-allocated Moorer/Schroeder stereo feedback reverb engine with smooth crossfading.

use glam::Vec3;
use relic_core::Aabb;
use relic_core::math::smoothstep;

/// Generational handle identifying a [`ReverbZone`] registered in an [`crate::AudioWorld`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ReverbZoneId {
    pub(crate) index: u32,
    pub(crate) generation: u32,
}

impl ReverbZoneId {
    /// Zero-based slot index inside [`crate::AudioWorld`].
    #[inline]
    #[must_use]
    pub const fn index(self) -> usize {
        self.index as usize
    }

    /// Generational counter preventing stale-handle aliasing after zone removal.
    #[inline]
    #[must_use]
    pub const fn generation(self) -> u32 {
        self.generation
    }
}

/// Low-level DSP tuning parameters for an acoustic reverberation space.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReverbParams {
    /// Comb-filter feedback coefficient in `0.0..=0.985` controlling RT60 decay duration.
    pub feedback: f32,
    /// One-pole high-frequency air/wall absorption in `0.0..=0.95` inside each comb loop.
    pub hf_damping: f32,
    /// Wet reverb output amplitude multiplier (`0.0..=1.5`).
    pub wet_level: f32,
    /// Early-reflection pre-delay in milliseconds (`0.0..=60.0`).
    pub pre_delay_ms: f32,
    /// Stereo decorrelation width in `0.0..=1.0` (`1.0` = full stereo spread).
    pub stereo_width: f32,
}

/// Built-in architectural acoustic reverb presets.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ReverbPreset {
    /// Compact furnished chamber (`RT60 ~ 0.45 s`, warm high-frequency absorption).
    #[default]
    Room,
    /// Medium concert or exhibition hall (`RT60 ~ 1.5 s`, balanced wood/stone reflections).
    Hall,
    /// Vast vaulted stone cathedral (`RT60 ~ 3.6 s`, long pre-delay and airy stone tail).
    Cathedral,
    /// Reflective concrete/tile tunnel (`RT60 ~ 2.2 s`, bright low-damping metallic sheen).
    Tunnel,
}

impl ReverbPreset {
    /// All four architectural presets in display order.
    pub const ALL: [Self; 4] = [Self::Room, Self::Hall, Self::Cathedral, Self::Tunnel];

    /// Human-readable display label.
    #[inline]
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Room => "Room",
            Self::Hall => "Hall",
            Self::Cathedral => "Cathedral",
            Self::Tunnel => "Tunnel",
        }
    }

    /// Physical Moorer/Schroeder tuning parameters for this preset.
    #[inline]
    #[must_use]
    pub const fn params(self) -> ReverbParams {
        match self {
            Self::Room => ReverbParams {
                feedback: 0.72,
                hf_damping: 0.46,
                wet_level: 0.24,
                pre_delay_ms: 7.5,
                stereo_width: 0.78,
            },
            Self::Hall => ReverbParams {
                feedback: 0.84,
                hf_damping: 0.31,
                wet_level: 0.36,
                pre_delay_ms: 19.0,
                stereo_width: 0.92,
            },
            Self::Cathedral => ReverbParams {
                feedback: 0.935,
                hf_damping: 0.19,
                wet_level: 0.54,
                pre_delay_ms: 32.0,
                stereo_width: 1.0,
            },
            Self::Tunnel => ReverbParams {
                feedback: 0.885,
                hf_damping: 0.11,
                wet_level: 0.46,
                pre_delay_ms: 11.0,
                stereo_width: 0.65,
            },
        }
    }
}

/// Spatial bounding volume of a [`ReverbZone`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ReverbShape {
    /// World-space axis-aligned box.
    Aabb(Aabb),
    /// World-space sphere with `center` and `radius` (`>= 0`).
    Sphere {
        /// Sphere center in world space.
        center: Vec3,
        /// Sphere radius in meters.
        radius: f32,
    },
}

impl ReverbShape {
    /// Unsigned exterior distance from `point` to the volume (`0.0` inside or on the boundary).
    #[inline]
    #[must_use]
    pub fn signed_exterior_distance(&self, point: Vec3) -> f32 {
        if !point.is_finite() {
            return f32::INFINITY;
        }
        match *self {
            Self::Aabb(aabb) => {
                let clamped = point.clamp(aabb.min, aabb.max);
                point.distance(clamped)
            }
            Self::Sphere { center, radius } => {
                let r = if radius.is_finite() {
                    radius.max(0.0)
                } else {
                    0.0
                };
                (point.distance(center) - r).max(0.0)
            }
        }
    }

    /// Returns `true` when `point` lies inside or on the boundary of this volume.
    #[inline]
    #[must_use]
    pub fn contains(&self, point: Vec3) -> bool {
        self.signed_exterior_distance(point) <= 0.0
    }
}

/// Spatial acoustic reverb volume blending a [`ReverbPreset`] into the listener's stereo mix.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReverbZone {
    /// Spatial volume (`Aabb` or `Sphere`).
    pub shape: ReverbShape,
    /// Acoustic preset active inside this volume.
    pub preset: ReverbPreset,
    /// Additional multiplier on the preset's wet level (`>= 0.0`, default `1.0`).
    pub wet_gain: f32,
    /// Smooth exterior transition margin in meters over which zone influence fades from `1.0` at
    /// the boundary to `0.0` (default `1.5`).
    pub falloff: f32,
    /// Priority tier when nested zones overlap; higher priority dominates.
    pub priority: i32,
    /// Whether this reverb zone is currently active.
    pub enabled: bool,
}

impl ReverbZone {
    /// Creates an axis-aligned box reverb zone with `1.5 m` smooth boundary falloff.
    #[must_use]
    pub const fn aabb(aabb: Aabb, preset: ReverbPreset) -> Self {
        Self {
            shape: ReverbShape::Aabb(aabb),
            preset,
            wet_gain: 1.0,
            falloff: 1.5,
            priority: 0,
            enabled: true,
        }
    }

    /// Creates a box reverb zone from `center` and `half_extents`.
    #[must_use]
    pub fn box_centered(center: Vec3, half_extents: Vec3, preset: ReverbPreset) -> Self {
        Self::aabb(Aabb::from_center_half(center, half_extents.abs()), preset)
    }

    /// Creates a spherical reverb zone with `1.5 m` smooth boundary falloff.
    #[must_use]
    pub fn sphere(center: Vec3, radius: f32, preset: ReverbPreset) -> Self {
        let r = if radius.is_finite() {
            radius.max(0.0)
        } else {
            0.0
        };
        Self {
            shape: ReverbShape::Sphere { center, radius: r },
            preset,
            wet_gain: 1.0,
            falloff: 1.5,
            priority: 0,
            enabled: true,
        }
    }

    /// Sets the smooth exterior crossfade margin in meters (`>= 0.0`).
    #[must_use]
    pub fn with_falloff(mut self, falloff: f32) -> Self {
        if falloff.is_finite() {
            self.falloff = falloff.max(0.0);
        }
        self
    }

    /// Sets the wet-level gain multiplier (`>= 0.0`).
    #[must_use]
    pub fn with_wet_gain(mut self, wet_gain: f32) -> Self {
        if wet_gain.is_finite() {
            self.wet_gain = wet_gain.clamp(0.0, 4.0);
        }
        self
    }

    /// Sets the overlap priority tier.
    #[must_use]
    pub const fn with_priority(mut self, priority: i32) -> Self {
        self.priority = priority;
        self
    }

    /// Enables or disables this reverb zone.
    #[must_use]
    pub const fn with_enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }

    /// Evaluates smooth spatial influence in `0.0..=1.0` at `listener_pos`.
    #[inline]
    #[must_use]
    pub fn influence_at(&self, listener_pos: Vec3) -> f32 {
        if !self.enabled {
            return 0.0;
        }
        let ext = self.shape.signed_exterior_distance(listener_pos);
        if ext <= 0.0 {
            return 1.0;
        }
        if self.falloff <= 1e-5 || ext >= self.falloff {
            return 0.0;
        }
        smoothstep(self.falloff, 0.0, ext)
    }
}

// --- Zero-Allocation Pre-Sized Moorer / Schroeder Stereo Feedback Reverb Engine ---

const NUM_COMBS: usize = 8;
const NUM_ALLPASS: usize = 4;

/// Mutually coprime Moorer comb delay lengths at `48 kHz` (`~25.3 ms .. 39.1 ms`).
const COMB_TUNINGS_48K: [usize; NUM_COMBS] = [1217, 1297, 1399, 1511, 1579, 1693, 1787, 1877];
/// Series Schroeder all-pass diffuser lengths at `48 kHz` (`~5.2 ms .. 12.6 ms`).
const ALLPASS_TUNINGS_48K: [usize; NUM_ALLPASS] = [607, 479, 367, 251];
/// Right-channel decorrelation spread at `48 kHz` (`~0.60 ms`).
const STEREO_SPREAD_48K: usize = 29;
/// Maximum supported sample-rate scale relative to `48 kHz` (`192 kHz` = `4x`).
const MAX_SR_SCALE: usize = 4;
/// Pre-delay ring buffer capacity (`16_384` samples > `85 ms` even at `192 kHz`).
const PREDELAY_CAP: usize = 16_384;
const PREDELAY_MASK: usize = PREDELAY_CAP - 1;
const ALLPASS_FEEDBACK: f32 = 0.5;
const INPUT_GAIN: f32 = 0.032;
const DENORMAL_EPS: f32 = 1e-20;

#[inline]
fn flush_denormal(x: f32) -> f32 {
    if x.abs() < DENORMAL_EPS { 0.0 } else { x }
}

#[derive(Clone, Debug)]
struct CombLine {
    buf: Vec<f32>,
    pos: usize,
    active_len: usize,
    filter_store: f32,
}

impl CombLine {
    fn new(max_len: usize) -> Self {
        let cap = max_len.max(16);
        Self {
            buf: vec![0.0; cap],
            pos: 0,
            active_len: cap,
            filter_store: 0.0,
        }
    }

    fn set_active_len(&mut self, len: usize) {
        let clamped = len.clamp(8, self.buf.len());
        if clamped != self.active_len {
            self.active_len = clamped;
            if self.pos >= self.active_len {
                self.pos = 0;
            }
        }
    }

    fn clear(&mut self) {
        self.buf.fill(0.0);
        self.pos = 0;
        self.filter_store = 0.0;
    }

    #[inline]
    fn process(&mut self, input: f32, feedback: f32, damp: f32) -> f32 {
        let output = self.buf[self.pos];
        self.filter_store = flush_denormal(output * (1.0 - damp) + self.filter_store * damp);
        self.buf[self.pos] = flush_denormal(input + self.filter_store * feedback);
        self.pos += 1;
        if self.pos >= self.active_len {
            self.pos = 0;
        }
        output
    }
}

#[derive(Clone, Debug)]
struct AllpassLine {
    buf: Vec<f32>,
    pos: usize,
    active_len: usize,
}

impl AllpassLine {
    fn new(max_len: usize) -> Self {
        let cap = max_len.max(16);
        Self {
            buf: vec![0.0; cap],
            pos: 0,
            active_len: cap,
        }
    }

    fn set_active_len(&mut self, len: usize) {
        let clamped = len.clamp(8, self.buf.len());
        if clamped != self.active_len {
            self.active_len = clamped;
            if self.pos >= self.active_len {
                self.pos = 0;
            }
        }
    }

    fn clear(&mut self) {
        self.buf.fill(0.0);
        self.pos = 0;
    }

    #[inline]
    fn process(&mut self, input: f32) -> f32 {
        let delayed = self.buf[self.pos];
        let v = flush_denormal(input + ALLPASS_FEEDBACK * delayed);
        let out = delayed - ALLPASS_FEEDBACK * v;
        self.buf[self.pos] = v;
        self.pos += 1;
        if self.pos >= self.active_len {
            self.pos = 0;
        }
        out
    }
}

/// Pre-allocated stereo Moorer/Schroeder reverb processor.
///
/// All comb, all-pass, and pre-delay buffers are allocated once in [`Self::new`]; [`Self::process`]
/// performs zero heap allocations across arbitrary sample rates.
#[derive(Clone, Debug)]
pub(crate) struct StereoReverbEngine {
    predelay: Vec<f32>,
    predelay_write: usize,
    combs_l: [CombLine; NUM_COMBS],
    combs_r: [CombLine; NUM_COMBS],
    allpass_l: [AllpassLine; NUM_ALLPASS],
    allpass_r: [AllpassLine; NUM_ALLPASS],
    last_sample_rate: u32,
    initialized: bool,
    cur_feedback: f32,
    cur_damping: f32,
    cur_wet: f32,
    cur_width: f32,
    cur_predelay_samples: f32,
    energy_estimate: f32,
}

impl Default for StereoReverbEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl StereoReverbEngine {
    pub(crate) fn new() -> Self {
        let combs_l = COMB_TUNINGS_48K.map(|n| CombLine::new(n * MAX_SR_SCALE + 16));
        let combs_r =
            COMB_TUNINGS_48K.map(|n| CombLine::new((n + STEREO_SPREAD_48K) * MAX_SR_SCALE + 16));
        let allpass_l = ALLPASS_TUNINGS_48K.map(|n| AllpassLine::new(n * MAX_SR_SCALE + 16));
        let allpass_r = ALLPASS_TUNINGS_48K
            .map(|n| AllpassLine::new((n + STEREO_SPREAD_48K) * MAX_SR_SCALE + 16));

        let mut engine = Self {
            predelay: vec![0.0; PREDELAY_CAP],
            predelay_write: 0,
            combs_l,
            combs_r,
            allpass_l,
            allpass_r,
            last_sample_rate: 0,
            initialized: false,
            cur_feedback: 0.75,
            cur_damping: 0.3,
            cur_wet: 0.0,
            cur_width: 1.0,
            cur_predelay_samples: 0.0,
            energy_estimate: 0.0,
        };
        engine.configure_sample_rate(48_000);
        engine
    }

    pub(crate) fn clear(&mut self) {
        self.predelay.fill(0.0);
        self.predelay_write = 0;
        for c in &mut self.combs_l {
            c.clear();
        }
        for c in &mut self.combs_r {
            c.clear();
        }
        for a in &mut self.allpass_l {
            a.clear();
        }
        for a in &mut self.allpass_r {
            a.clear();
        }
        self.initialized = false;
        self.energy_estimate = 0.0;
    }

    fn configure_sample_rate(&mut self, sample_rate: u32) {
        let sr = sample_rate.clamp(8_000, 48_000 * MAX_SR_SCALE as u32);
        if sr == self.last_sample_rate {
            return;
        }
        self.last_sample_rate = sr;
        let scale = sr as f32 / 48_000.0;
        for (i, &base) in COMB_TUNINGS_48K.iter().enumerate() {
            self.combs_l[i].set_active_len((base as f32 * scale).round() as usize);
            self.combs_r[i]
                .set_active_len(((base + STEREO_SPREAD_48K) as f32 * scale).round() as usize);
        }
        for (i, &base) in ALLPASS_TUNINGS_48K.iter().enumerate() {
            self.allpass_l[i].set_active_len((base as f32 * scale).round() as usize);
            self.allpass_r[i]
                .set_active_len(((base + STEREO_SPREAD_48K) as f32 * scale).round() as usize);
        }
    }

    /// Processes a mono `input` micro-block into stereo `wet_l` and `wet_r` with zero heap
    /// allocations, smoothly crossfading reverb parameters across the chunk.
    pub(crate) fn process(
        &mut self,
        sample_rate: u32,
        target: ReverbParams,
        input: &[f32],
        wet_l: &mut [f32],
        wet_r: &mut [f32],
    ) {
        let frames = input.len().min(wet_l.len()).min(wet_r.len());
        if frames == 0 {
            return;
        }
        self.configure_sample_rate(sample_rate);
        let sr = self.last_sample_rate as f32;

        let target_fb = target.feedback.clamp(0.0, 0.985);
        let target_damp = target.hf_damping.clamp(0.0, 0.95);
        let target_wet = target.wet_level.clamp(0.0, 2.0);
        let target_width = target.stereo_width.clamp(0.0, 1.0);
        let max_pd = (PREDELAY_CAP - 4) as f32;
        let target_pd = (target.pre_delay_ms.max(0.0) * 0.001 * sr).clamp(0.0, max_pd);

        if !self.initialized {
            self.cur_feedback = target_fb;
            self.cur_damping = target_damp;
            self.cur_wet = target_wet;
            self.cur_width = target_width;
            self.cur_predelay_samples = target_pd;
            self.initialized = true;
        }

        // Fast-skip DSP loop only when dry input, wet target, current wet, and stored tank energy
        // are all negligible.
        let has_input = input.iter().any(|&x| x.abs() > 1e-12);
        if !has_input && target_wet <= 1e-6 && self.cur_wet <= 1e-6 && self.energy_estimate <= 1e-12
        {
            wet_l[..frames].fill(0.0);
            wet_r[..frames].fill(0.0);
            return;
        }

        // Smooth parameter crossfade (~14 ms exponential time constant) so moving between reverb
        // zones never causes clicks or pitch glitches.
        let alpha = (1.0 - (-1.0 / (0.014 * sr)).exp()).clamp(0.0002, 0.25);

        for i in 0..frames {
            self.cur_feedback += alpha * (target_fb - self.cur_feedback);
            self.cur_damping += alpha * (target_damp - self.cur_damping);
            self.cur_wet += alpha * (target_wet - self.cur_wet);
            self.cur_width += alpha * (target_width - self.cur_width);
            self.cur_predelay_samples += alpha * (target_pd - self.cur_predelay_samples);

            self.predelay[self.predelay_write] = input[i];
            let pd = self.cur_predelay_samples.clamp(0.0, max_pd);
            let pd_int = pd.floor() as usize;
            let pd_frac = pd - pd_int as f32;
            let idx_a = self.predelay_write.wrapping_sub(pd_int) & PREDELAY_MASK;
            let idx_b = self.predelay_write.wrapping_sub(pd_int + 1) & PREDELAY_MASK;
            let pre_delayed =
                self.predelay[idx_a] * (1.0 - pd_frac) + self.predelay[idx_b] * pd_frac;
            self.predelay_write = (self.predelay_write + 1) & PREDELAY_MASK;

            let feed = pre_delayed * INPUT_GAIN;
            let fb = self.cur_feedback;
            let damp = self.cur_damping;

            let mut acc_l = 0.0_f32;
            let mut acc_r = 0.0_f32;
            for c in 0..NUM_COMBS {
                acc_l += self.combs_l[c].process(feed, fb, damp);
                acc_r += self.combs_r[c].process(feed, fb, damp);
            }

            let mut out_l = acc_l;
            let mut out_r = acc_r;
            for a in 0..NUM_ALLPASS {
                out_l = self.allpass_l[a].process(out_l);
                out_r = self.allpass_r[a].process(out_r);
            }

            let wet1 = self.cur_wet * (0.5 * (1.0 + self.cur_width));
            let wet2 = self.cur_wet * (0.5 * (1.0 - self.cur_width));
            let l = out_l * wet1 + out_r * wet2;
            let r = out_r * wet1 + out_l * wet2;
            self.energy_estimate = 0.995 * self.energy_estimate + 0.005 * (l.abs() + r.abs());
            wet_l[i] = l;
            wet_r[i] = r;
        }
    }
}
