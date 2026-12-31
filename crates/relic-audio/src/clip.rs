//! Mono `f32` PCM audio clips, cubic Hermite sub-sample resampling, and deterministic procedural
//! test & synthesis sources.

use std::f32::consts::{PI, TAU};
use std::sync::Arc;

/// Default PCM sample rate in Hz (`48_000`).
pub const DEFAULT_SAMPLE_RATE: u32 = 48_000;

/// Maximum clip length produced by procedural generators (`10` minutes at `192 kHz`) to guard
/// against accidental unbounded allocations from hostile duration inputs.
const MAX_PROCEDURAL_SAMPLES: usize = 192_000 * 600;

/// Shared, immutable mono `f32` PCM audio clip with an associated sample rate in Hz.
///
/// Cloning an [`AudioClip`] is `O(1)` (reference-counted slice), allowing many [`crate::AudioSource`]
/// emitters to play the same clip concurrently at independent playheads and Doppler pitches.
#[derive(Clone, Debug, PartialEq)]
pub struct AudioClip {
    samples: Arc<[f32]>,
    sample_rate: u32,
}

impl AudioClip {
    /// Creates an [`AudioClip`] from mono `f32` PCM samples and `sample_rate` in Hz (`>= 1`).
    ///
    /// Non-finite samples are sanitized to `0.0` so downstream IIR filters and delay lines remain
    /// unconditionally finite.
    #[must_use]
    pub fn new(samples: impl Into<Vec<f32>>, sample_rate: u32) -> Self {
        let mut vec = samples.into();
        for s in &mut vec {
            if !s.is_finite() {
                *s = 0.0;
            }
        }
        Self {
            samples: Arc::from(vec),
            sample_rate: sample_rate.max(1),
        }
    }

    /// Creates an [`AudioClip`] directly from a pre-built `Arc<[f32]>` buffer.
    #[must_use]
    pub fn from_arc(samples: Arc<[f32]>, sample_rate: u32) -> Self {
        if samples.iter().any(|s| !s.is_finite()) {
            return Self::new(samples.as_ref().to_vec(), sample_rate);
        }
        Self {
            samples,
            sample_rate: sample_rate.max(1),
        }
    }

    /// Raw mono `f32` PCM samples.
    #[inline]
    #[must_use]
    pub fn samples(&self) -> &[f32] {
        &self.samples
    }

    /// Native sample rate in Hz (`>= 1`).
    #[inline]
    #[must_use]
    pub const fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Number of mono PCM sample frames in this clip.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.samples.len()
    }

    /// Returns `true` when the clip contains zero samples.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }

    /// Clip duration in seconds (`len / sample_rate`).
    #[inline]
    #[must_use]
    pub fn duration_secs(&self) -> f32 {
        self.samples.len() as f32 / self.sample_rate as f32
    }

    /// Evaluates the clip at fractional sample position `frame` using 4-point cubic Hermite
    /// (Catmull-Rom) interpolation.
    ///
    /// When `looping` is `true`, indices wrap modularly across `0..len`. When `looping` is
    /// `false`, positions outside `0.0..(len as f64)` return `0.0` and boundary neighbors clamp
    /// cleanly without out-of-bounds access.
    #[inline]
    #[must_use]
    pub fn sample_hermite(&self, frame: f64, looping: bool) -> f32 {
        let len = self.samples.len();
        if len == 0 || !frame.is_finite() {
            return 0.0;
        }
        if !looping && (frame < 0.0 || frame >= len as f64) {
            return 0.0;
        }
        let len_f = len as f64;
        let pos = if looping {
            frame.rem_euclid(len_f)
        } else {
            frame
        };
        let i1 = pos.floor() as usize;
        let frac = (pos - i1 as f64) as f32;

        let at = |offset: isize| -> f32 {
            if looping {
                let idx = (i1 as isize + offset).rem_euclid(len as isize) as usize;
                self.samples.get(idx).copied().unwrap_or(0.0)
            } else {
                let raw = i1 as isize + offset;
                if raw < 0 {
                    self.samples.first().copied().unwrap_or(0.0)
                } else if (raw as usize) >= len {
                    0.0
                } else {
                    self.samples.get(raw as usize).copied().unwrap_or(0.0)
                }
            }
        };

        let xm1 = at(-1);
        let x0 = at(0);
        let x1 = at(1);
        let x2 = at(2);

        // 4-point 3rd-order Hermite interpolation (Laurent de Soras formulation).
        let c = 0.5 * (x1 - xm1);
        let v = x0 - x1;
        let w = c + v;
        let a = w + v + 0.5 * (x2 - x0);
        let b_neg = w + a;
        (((a * frac) - b_neg) * frac + c) * frac + x0
    }

    /// Generates a deterministic pure sine wave at `freq_hz` for `duration_secs` at `sample_rate`.
    #[must_use]
    pub fn sine_tone(freq_hz: f32, duration_secs: f32, sample_rate: u32) -> Self {
        let sr = sample_rate.max(1);
        let count = sample_count(duration_secs, sr);
        let freq = if freq_hz.is_finite() {
            freq_hz.max(0.0)
        } else {
            0.0
        };
        let inv_sr = 1.0 / f64::from(sr);
        let omega = std::f64::consts::TAU * f64::from(freq);
        let mut buf = Vec::with_capacity(count);
        for n in 0..count {
            let phase = omega * (n as f64 * inv_sr);
            buf.push(phase.sin() as f32);
        }
        Self::new(buf, sr)
    }

    /// Generates a deterministic multi-harmonic tone (`fundamental_hz * (k + 1)` weighted by
    /// `harmonic_amps[k]`), normalized to peak amplitude `<= 0.95`.
    ///
    /// Useful for testing frequency-dependent head-shadow ILD and acoustic wall low-pass
    /// occlusion while keeping pitch and phase deterministic.
    #[must_use]
    pub fn harmonic_tone(
        fundamental_hz: f32,
        harmonic_amps: &[f32],
        duration_secs: f32,
        sample_rate: u32,
    ) -> Self {
        let sr = sample_rate.max(1);
        let count = sample_count(duration_secs, sr);
        let base_hz = if fundamental_hz.is_finite() {
            fundamental_hz.max(0.0)
        } else {
            0.0
        };
        let nyquist = 0.48 * sr as f32;
        let mut buf = vec![0.0_f32; count];
        let mut peak = 0.0_f32;

        for (n, slot) in buf.iter_mut().enumerate() {
            let t = n as f32 / sr as f32;
            let mut acc = 0.0_f32;
            for (k, &amp) in harmonic_amps.iter().enumerate() {
                if !amp.is_finite() || amp.abs() <= 1e-8 {
                    continue;
                }
                let f = base_hz * (k + 1) as f32;
                if f > nyquist {
                    break;
                }
                acc += amp * (TAU * f * t).sin();
            }
            peak = peak.max(acc.abs());
            *slot = acc;
        }
        if peak > 1e-6 {
            let scale = 0.92 / peak;
            for s in &mut buf {
                *s *= scale;
            }
        }
        Self::new(buf, sr)
    }

    /// Generates deterministic zero-mean broadband white noise in `-0.9..=0.9` from `seed`
    /// (SplitMix64 PRNG, zero global state).
    #[must_use]
    pub fn white_noise(seed: u64, duration_secs: f32, sample_rate: u32) -> Self {
        let sr = sample_rate.max(1);
        let count = sample_count(duration_secs, sr);
        let mut state = seed ^ 0x9e37_79b9_7f4a_7c15;
        let mut buf = Vec::with_capacity(count);
        for _ in 0..count {
            let u = splitmix64_unit_signed(&mut state);
            buf.push(u * 0.85);
        }
        Self::new(buf, sr)
    }

    /// Generates a short Hann-windowed tone/click burst lasting `burst_secs` followed by silence
    /// up to `total_secs`.
    ///
    /// Ideal for measuring interaural time-of-arrival differences (ITD) and acoustic reverb tails
    /// after the dry signal finishes.
    #[must_use]
    pub fn tone_burst(freq_hz: f32, burst_secs: f32, total_secs: f32, sample_rate: u32) -> Self {
        let sr = sample_rate.max(1);
        let total = sample_count(total_secs, sr);
        let burst = sample_count(burst_secs, sr).min(total);
        let freq = if freq_hz.is_finite() {
            freq_hz.max(0.0)
        } else {
            0.0
        };
        let mut buf = vec![0.0_f32; total];
        if burst > 0 {
            let denom = burst.max(2) as f32 - 1.0;
            for (n, slot) in buf.iter_mut().take(burst).enumerate() {
                let t = n as f32 / sr as f32;
                let window = 0.5 * (1.0 - (TAU * (n as f32 / denom)).cos());
                *slot = (TAU * freq * t).sin() * window * 0.95;
            }
        }
        Self::new(buf, sr)
    }

    /// Generates a single unit Dirac impulse (`1.0` at sample `0`, followed by `total_samples - 1`
    /// zeros).
    #[must_use]
    pub fn unit_impulse(total_samples: usize, sample_rate: u32) -> Self {
        let len = total_samples.clamp(1, MAX_PROCEDURAL_SAMPLES);
        let mut buf = vec![0.0_f32; len];
        if let Some(first) = buf.first_mut() {
            *first = 1.0;
        }
        Self::new(buf, sample_rate.max(1))
    }

    /// Generates a seamless looping resonant chime/pluck phrase at `fundamental_hz` with period
    /// `period_secs`, rich in upper harmonics so acoustic wall occlusion and reverb decay are
    /// clearly audible and measurable.
    #[must_use]
    pub fn chime_loop(fundamental_hz: f32, period_secs: f32, sample_rate: u32) -> Self {
        let sr = sample_rate.max(1);
        let count = sample_count(period_secs, sr).max(16);
        let f0 = if fundamental_hz.is_finite() {
            fundamental_hz.clamp(20.0, 8_000.0)
        } else {
            440.0
        };
        let nyquist = 0.46 * sr as f32;
        let partials: [(f32, f32, f32); 5] = [
            (1.0, 0.52, 3.8),
            (2.0, 0.30, 5.5),
            (3.0, 0.20, 7.5),
            (4.5, 0.14, 10.5),
            (6.0, 0.10, 14.0),
        ];

        let mut buf = Vec::with_capacity(count);
        for n in 0..count {
            let u = n as f32 / count as f32;
            let t = n as f32 / sr as f32;
            // Fast 3 ms raised-cosine attack + exponential decay + smooth loop-end fade.
            let attack = if u < 0.015 {
                0.5 * (1.0 - (PI * (u / 0.015)).cos())
            } else {
                1.0
            };
            let tail_fade = if u > 0.94 {
                0.5 * (1.0 + (PI * ((u - 0.94) / 0.06)).cos())
            } else {
                1.0
            };
            let mut acc = 0.0_f32;
            for &(mult, amp, decay) in &partials {
                let f = f0 * mult;
                if f <= nyquist {
                    acc += amp * (-decay * u).exp() * (TAU * f * t).sin();
                }
            }
            buf.push((acc * attack * tail_fade).clamp(-0.98, 0.98));
        }
        Self::new(buf, sr)
    }
}

#[inline]
fn sample_count(duration_secs: f32, sample_rate: u32) -> usize {
    if !duration_secs.is_finite() || duration_secs <= 0.0 {
        return 0;
    }
    let raw = (f64::from(duration_secs) * f64::from(sample_rate)).round();
    if raw <= 0.0 {
        0
    } else if raw >= MAX_PROCEDURAL_SAMPLES as f64 {
        MAX_PROCEDURAL_SAMPLES
    } else {
        raw as usize
    }
}

#[inline]
fn splitmix64_unit_signed(state: &mut u64) -> f32 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^= z >> 31;
    let unit = (z >> 40) as f32 * (1.0 / ((1_u32 << 24) as f32));
    unit * 2.0 - 1.0
}
