//! Binaural ITD (interaural time delay) + ILD (interaural level difference & head-shadow
//! low-pass) + acoustic occlusion low-pass per-source DSP state.

use std::f32::consts::{FRAC_PI_2, TAU};

use glam::Vec3;

use crate::listener::AudioListener;
use crate::source::{AudioSource, PlaybackState};

/// Default speed of sound in dry air at 20 °C (`343.0 m/s`).
pub const DEFAULT_SPEED_OF_SOUND: f32 = 343.0;

/// Average human spherical-head radius in meters (`8.75 cm`), yielding a Woodworth maximum ITD
/// of `(0.0875 / 343.0) * (1 + pi/2) ≈ 0.6558 ms` at 90° lateral azimuth.
pub const HEAD_RADIUS_METERS: f32 = 0.0875;

/// Maximum Woodworth interaural time delay in seconds (`~0.6558 ms`).
pub const MAX_ITD_SECONDS: f32 = (HEAD_RADIUS_METERS / DEFAULT_SPEED_OF_SOUND) * (1.0 + FRAC_PI_2);

/// Power-of-two fractional-delay ring buffer capacity (`256` samples: supports `> 1.3 ms` even at
/// `192 kHz` with zero heap allocations).
const ITD_RING_LEN: usize = 256;
const ITD_RING_MASK: usize = ITD_RING_LEN - 1;

/// Open-air vs fully-occluded acoustic low-pass cutoff limits in Hz.
const OCCLUSION_OPEN_CUTOFF_HZ: f32 = 20_000.0;
const OCCLUSION_BLOCKED_CUTOFF_HZ: f32 = 380.0;

/// Head-shadow low-pass cutoff limits in Hz (near ear vs 90° contralateral shadow).
const HEAD_OPEN_CUTOFF_HZ: f32 = 20_000.0;
const HEAD_SHADOW_MIN_CUTOFF_HZ: f32 = 1_150.0;

/// Subnormal flush threshold keeping recursive IIR filters free of denormal CPU stalls.
const DENORMAL_EPS: f32 = 1e-20;

#[inline]
fn flush_denormal(x: f32) -> f32 {
    if x.abs() < DENORMAL_EPS { 0.0 } else { x }
}

/// Computes the one-pole low-pass coefficient `g` (`y += g * (x - y)`) for `cutoff_hz` at
/// `sample_rate`.
#[inline]
pub(crate) fn one_pole_lpf_coeff(cutoff_hz: f32, sample_rate: f32) -> f32 {
    let nyquist = 0.49 * sample_rate;
    let fc = cutoff_hz.clamp(20.0, nyquist.max(25.0));
    if fc >= nyquist * 0.96 {
        return 1.0;
    }
    (1.0 - (-TAU * fc / sample_rate).exp()).clamp(0.0005, 1.0)
}

/// Maps smoothed occlusion `occ` (`0.0..=1.0`) to acoustic low-pass cutoff frequency in Hz.
#[inline]
pub(crate) fn occlusion_cutoff_hz(occ: f32) -> f32 {
    let o = occ.clamp(0.0, 1.0);
    OCCLUSION_OPEN_CUTOFF_HZ * (OCCLUSION_BLOCKED_CUTOFF_HZ / OCCLUSION_OPEN_CUTOFF_HZ).powf(o)
}

/// Evaluated target spatial parameters for one emitter over a mixer micro-block.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SpatialTargets {
    pub(crate) gain_l: f32,
    pub(crate) gain_r: f32,
    pub(crate) delay_l_samples: f32,
    pub(crate) delay_r_samples: f32,
    pub(crate) head_g_l: f32,
    pub(crate) head_g_r: f32,
    pub(crate) occ_g: f32,
    pub(crate) reverb_send_gain: f32,
    pub(crate) doppler_ratio: f32,
    pub(crate) playback_step: f64,
}

/// Evaluates binaural ITD, ILD, head-shadow low-pass, distance attenuation, occlusion, and
/// classical Doppler shift for `source` relative to `listener`.
pub(crate) fn evaluate_spatial_targets(
    source: &AudioSource,
    listener: &AudioListener,
    smoothed_occlusion: f32,
    speed_of_sound: f32,
    output_sample_rate: u32,
) -> SpatialTargets {
    let sr = (output_sample_rate.max(1)) as f32;
    let c = if speed_of_sound.is_finite() {
        speed_of_sound.max(10.0)
    } else {
        DEFAULT_SPEED_OF_SOUND
    };

    let (right, up, forward) = listener.basis();
    let rel = source.position - listener.position;
    let dist = rel.length();

    // Near-field continuity radius (`18 cm` ~ head diameter): smoothly centers panning as an
    // emitter passes directly through the listener's head so azimuth never flips discontinuously.
    let dir = if dist > 1e-4 { rel / dist } else { forward };
    let near_field_blend = (dist / 0.18).clamp(0.0, 1.0);
    let lateral = (dir.dot(right) * near_field_blend).clamp(-1.0, 1.0);
    let elevation = (dir.dot(up) * near_field_blend).clamp(-1.0, 1.0);
    let front = (dir.dot(forward) * near_field_blend).clamp(-1.0, 1.0);

    // 1. Woodworth spherical-head Interaural Time Delay (ITD):
    //    tau(theta) = (a / c) * (|sin(theta)| + |theta|), max ~0.656 ms at |lateral| == 1.
    let abs_lat = lateral.abs();
    let theta = abs_lat.asin();
    let itd_secs = (HEAD_RADIUS_METERS / c) * (abs_lat + theta);
    let max_delay = (ITD_RING_LEN - 6) as f32;
    let itd_samples = (itd_secs * sr).clamp(0.0, max_delay);
    // Keep a 2-sample base offset so 4-point cubic Lagrange interpolation always has causal taps.
    let base_offset = 2.0_f32;
    let (delay_l_samples, delay_r_samples) = if lateral < 0.0 {
        // Source on listener's LEFT: left ear arrives first, right ear is delayed.
        (base_offset, base_offset + itd_samples)
    } else {
        // Source on listener's RIGHT: right ear arrives first, left ear is delayed.
        (base_offset + itd_samples, base_offset)
    };

    // 2. Binaural Interaural Level Difference (ILD) & Head-Shadow One-Pole Low-Pass:
    //    Unlike hard loudspeaker panning (which zeroes the far speaker), real binaural diffraction
    //    retains ~-9.5 dB low-frequency energy at the contralateral ear while rolling off high
    //    frequencies down to ~1.15 kHz.
    let pan_r = 0.5 * (lateral + 1.0); // 0 = hard left, 0.5 = center, 1 = hard right
    let pan_l = 1.0 - pan_r;
    let ear_weight_l = 0.34 + 0.66 * pan_l.powf(0.65);
    let ear_weight_r = 0.34 + 0.66 * pan_r.powf(0.65);
    // Normalize so a dead-ahead source (`lateral == 0`) has exact unity pan gain `(1.0, 1.0)`?
    // At `pan = 0.5`, `0.34 + 0.66 * 0.5^0.65 = 0.34 + 0.4207 = 0.7607`. Dividing by center
    // keeps center at `0.78` each (`-2.1 dB`, standard stereo center power) while hard-left gives
    // `L = 1.02`, `R = 0.347` (~3:1 broadband amplitude ratio + head-shadow LPF!).
    let pan_norm = 1.02;
    let ild_l = ear_weight_l * pan_norm;
    let ild_r = ear_weight_r * pan_norm;

    // Contralateral shadow factor in 0..=1 for each ear, plus subtle pinna rear/below roll-off.
    let rear_shadow = (0.5 * (1.0 - front)).clamp(0.0, 1.0) * 0.22;
    let below_shadow = (-elevation).clamp(0.0, 1.0) * 0.12;
    let shadow_l = (lateral.max(0.0) + rear_shadow + below_shadow).clamp(0.0, 1.0);
    let shadow_r = ((-lateral).max(0.0) + rear_shadow + below_shadow).clamp(0.0, 1.0);

    let cutoff_l =
        HEAD_OPEN_CUTOFF_HZ * (HEAD_SHADOW_MIN_CUTOFF_HZ / HEAD_OPEN_CUTOFF_HZ).powf(shadow_l);
    let cutoff_r =
        HEAD_OPEN_CUTOFF_HZ * (HEAD_SHADOW_MIN_CUTOFF_HZ / HEAD_OPEN_CUTOFF_HZ).powf(shadow_r);
    let head_g_l = one_pole_lpf_coeff(cutoff_l, sr);
    let head_g_r = one_pole_lpf_coeff(cutoff_r, sr);

    // 3. Distance attenuation & BVH acoustic occlusion:
    let dist_gain = source.attenuation.evaluate(
        dist,
        source.min_distance,
        source.max_distance,
        source.rolloff,
    );
    let occ = smoothed_occlusion.clamp(0.0, 1.0);
    let occ_gain = 1.0 - 0.72 * occ;
    let occ_g = one_pole_lpf_coeff(occlusion_cutoff_hz(occ), sr);

    let src_gain = if source.gain.is_finite() {
        source.gain.max(0.0)
    } else {
        0.0
    };
    let direct_base = src_gain * dist_gain * occ_gain;
    let gain_l = direct_base * ild_l;
    let gain_r = direct_base * ild_r;

    // Occluded sources still excite room reverberation (slightly attenuated), modelling indirect
    // diffraction around architectural baffles inside reverberant halls.
    let reverb_occ_scale = 1.0 - 0.42 * occ;
    let reverb_send_gain = src_gain * dist_gain * reverb_occ_scale * source.reverb_send.max(0.0);

    // 4. Classical Galilean-consistent Doppler shift:
    //    u = unit vector from source toward listener.
    let doppler_ratio = if dist > 1e-3 && source.doppler_factor > 0.0 {
        let u_s_to_l = -dir;
        let k = source.doppler_factor.clamp(0.0, 8.0);
        let max_radial = 0.88 * c;
        let v_l = (listener.velocity.dot(u_s_to_l) * k).clamp(-max_radial, max_radial);
        let v_s = (source.velocity.dot(u_s_to_l) * k).clamp(-max_radial, max_radial);
        ((c - v_l) / (c - v_s)).clamp(0.25, 4.0)
    } else {
        1.0
    };

    let base_pitch = if source.pitch.is_finite() {
        source.pitch.clamp(0.05, 16.0)
    } else {
        1.0
    };
    let clip_sr = f64::from(source.clip.sample_rate());
    let out_sr = f64::from(output_sample_rate.max(1));
    let playback_step = (clip_sr / out_sr) * f64::from(base_pitch * doppler_ratio);

    SpatialTargets {
        gain_l,
        gain_r,
        delay_l_samples,
        delay_r_samples,
        head_g_l,
        head_g_r,
        occ_g,
        reverb_send_gain,
        doppler_ratio,
        playback_step,
    }
}

/// Internal playback phase handling non-looping ITD fractional-delay drain before resting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DrainPhase {
    Active,
    Draining(u16),
}

/// Per-source zero-allocation DSP filter, playhead, and fractional-delay state.
#[derive(Clone, Debug)]
pub(crate) struct SourceDspState {
    pub(crate) playhead: f64,
    drain: DrainPhase,
    ring: [f32; ITD_RING_LEN],
    write_pos: usize,
    occ_lp1: f32,
    occ_lp2: f32,
    head_lp_l: f32,
    head_lp_r: f32,
    // Smoothed DSP parameters preventing block-boundary zipper noise.
    initialized: bool,
    cur_gain_l: f32,
    cur_gain_r: f32,
    cur_delay_l: f32,
    cur_delay_r: f32,
    cur_head_g_l: f32,
    cur_head_g_r: f32,
    cur_occ_g: f32,
    cur_reverb_send: f32,
    pub(crate) target_occlusion: f32,
    pub(crate) smoothed_occlusion: f32,
    pub(crate) last_doppler_ratio: f32,
    pub(crate) last_occluder_point: Option<Vec3>,
}

impl Default for SourceDspState {
    fn default() -> Self {
        Self::new()
    }
}

impl SourceDspState {
    pub(crate) fn new() -> Self {
        Self {
            playhead: 0.0,
            drain: DrainPhase::Active,
            ring: [0.0; ITD_RING_LEN],
            write_pos: 0,
            occ_lp1: 0.0,
            occ_lp2: 0.0,
            head_lp_l: 0.0,
            head_lp_r: 0.0,
            initialized: false,
            cur_gain_l: 0.0,
            cur_gain_r: 0.0,
            cur_delay_l: 2.0,
            cur_delay_r: 2.0,
            cur_head_g_l: 1.0,
            cur_head_g_r: 1.0,
            cur_occ_g: 1.0,
            cur_reverb_send: 0.0,
            target_occlusion: 0.0,
            smoothed_occlusion: 0.0,
            last_doppler_ratio: 1.0,
            last_occluder_point: None,
        }
    }

    pub(crate) fn reset(&mut self) {
        self.playhead = 0.0;
        self.drain = DrainPhase::Active;
        self.ring.fill(0.0);
        self.write_pos = 0;
        self.occ_lp1 = 0.0;
        self.occ_lp2 = 0.0;
        self.head_lp_l = 0.0;
        self.head_lp_r = 0.0;
        self.initialized = false;
    }

    /// Synthesizes `frames` samples for `source`, accumulating binaural dry L/R into `dry_l` and
    /// `dry_r` and mono reverb feed into `reverb_in` with zero heap allocations.
    pub(crate) fn mix_chunk(
        &mut self,
        source: &mut AudioSource,
        targets: &SpatialTargets,
        dry_l: &mut [f32],
        dry_r: &mut [f32],
        reverb_in: &mut [f32],
    ) {
        let frames = dry_l.len().min(dry_r.len()).min(reverb_in.len());
        if frames == 0 || source.state != PlaybackState::Playing {
            return;
        }
        if source.clip.is_empty() {
            source.state = PlaybackState::Stopped;
            return;
        }

        self.last_doppler_ratio = targets.doppler_ratio;

        if !self.initialized {
            self.cur_gain_l = targets.gain_l;
            self.cur_gain_r = targets.gain_r;
            self.cur_delay_l = targets.delay_l_samples;
            self.cur_delay_r = targets.delay_r_samples;
            self.cur_head_g_l = targets.head_g_l;
            self.cur_head_g_r = targets.head_g_r;
            self.cur_occ_g = targets.occ_g;
            self.cur_reverb_send = targets.reverb_send_gain;
            self.initialized = true;
        }

        let inv_n = 1.0 / frames as f32;
        let step_gain_l = (targets.gain_l - self.cur_gain_l) * inv_n;
        let step_gain_r = (targets.gain_r - self.cur_gain_r) * inv_n;
        let step_delay_l = (targets.delay_l_samples - self.cur_delay_l) * inv_n;
        let step_delay_r = (targets.delay_r_samples - self.cur_delay_r) * inv_n;
        let step_head_l = (targets.head_g_l - self.cur_head_g_l) * inv_n;
        let step_head_r = (targets.head_g_r - self.cur_head_g_r) * inv_n;
        let step_occ_g = (targets.occ_g - self.cur_occ_g) * inv_n;
        let step_rev = (targets.reverb_send_gain - self.cur_reverb_send) * inv_n;

        let clip_len = source.clip.len() as f64;
        if source.looping {
            self.drain = DrainPhase::Active;
        }

        for i in 0..frames {
            self.cur_gain_l += step_gain_l;
            self.cur_gain_r += step_gain_r;
            self.cur_delay_l += step_delay_l;
            self.cur_delay_r += step_delay_r;
            self.cur_head_g_l += step_head_l;
            self.cur_head_g_r += step_head_r;
            self.cur_occ_g += step_occ_g;
            self.cur_reverb_send += step_rev;

            let raw = match self.drain {
                DrainPhase::Active => {
                    if !source.looping && self.playhead >= clip_len {
                        self.drain = DrainPhase::Draining(ITD_RING_LEN as u16);
                        0.0
                    } else {
                        let s = source.clip.sample_hermite(self.playhead, source.looping);
                        self.playhead += targets.playback_step;
                        if source.looping && clip_len > 0.0 {
                            self.playhead = self.playhead.rem_euclid(clip_len);
                        }
                        s
                    }
                }
                DrainPhase::Draining(rem) => {
                    if rem <= 1 {
                        self.drain = DrainPhase::Active;
                        source.state = PlaybackState::Stopped;
                        break;
                    }
                    self.drain = DrainPhase::Draining(rem - 1);
                    0.0
                }
            };

            // Cascaded 2-pole (-12 dB/oct) acoustic wall occlusion low-pass filter.
            let occ_g = self.cur_occ_g.clamp(0.0005, 1.0);
            self.occ_lp1 = flush_denormal(self.occ_lp1 + occ_g * (raw - self.occ_lp1));
            self.occ_lp2 = flush_denormal(self.occ_lp2 + occ_g * (self.occ_lp1 - self.occ_lp2));
            let occluded = self.occ_lp2;

            // Feed mono reverb bus before binaural ear delays.
            reverb_in[i] += occluded * self.cur_reverb_send;

            // Write into fractional-delay ITD ring buffer.
            self.ring[self.write_pos] = occluded;

            let delayed_l = read_lagrange4(&self.ring, self.write_pos, self.cur_delay_l);
            let delayed_r = read_lagrange4(&self.ring, self.write_pos, self.cur_delay_r);

            self.write_pos = (self.write_pos + 1) & ITD_RING_MASK;

            // Contralateral head-shadow 1-pole low-pass filters per ear.
            let hg_l = self.cur_head_g_l.clamp(0.0005, 1.0);
            let hg_r = self.cur_head_g_r.clamp(0.0005, 1.0);
            self.head_lp_l = flush_denormal(self.head_lp_l + hg_l * (delayed_l - self.head_lp_l));
            self.head_lp_r = flush_denormal(self.head_lp_r + hg_r * (delayed_r - self.head_lp_r));

            dry_l[i] += self.head_lp_l * self.cur_gain_l;
            dry_r[i] += self.head_lp_r * self.cur_gain_r;
        }
    }
}

/// 4-point cubic Lagrange fractional-delay reader over a power-of-two ring buffer.
///
/// `delay_samples` is clamped to `1.0..(ITD_RING_LEN - 3)` so the 4 surrounding taps
/// `(d_int - 1, d_int, d_int + 1, d_int + 2)` are strictly valid historical samples.
#[inline]
fn read_lagrange4(ring: &[f32; ITD_RING_LEN], write_pos: usize, delay_samples: f32) -> f32 {
    let max_d = (ITD_RING_LEN - 4) as f32;
    let d = delay_samples.clamp(1.0, max_d);
    let d_int = d.floor() as usize;
    let mu = d - d_int as f32;

    let idx0 = write_pos.wrapping_sub(d_int - 1) & ITD_RING_MASK;
    let idx1 = write_pos.wrapping_sub(d_int) & ITD_RING_MASK;
    let idx2 = write_pos.wrapping_sub(d_int + 1) & ITD_RING_MASK;
    let idx3 = write_pos.wrapping_sub(d_int + 2) & ITD_RING_MASK;

    let y0 = ring[idx0];
    let y1 = ring[idx1];
    let y2 = ring[idx2];
    let y3 = ring[idx3];

    let mu_m1 = mu - 1.0;
    let mu_m2 = mu - 2.0;
    let mu_p1 = mu + 1.0;

    let c0 = -mu * mu_m1 * mu_m2 * (1.0 / 6.0);
    let c1 = mu_p1 * mu_m1 * mu_m2 * 0.5;
    let c2 = -mu_p1 * mu * mu_m2 * 0.5;
    let c3 = mu_p1 * mu * mu_m1 * (1.0 / 6.0);

    c0 * y0 + c1 * y1 + c2 * y2 + c3 * y3
}
