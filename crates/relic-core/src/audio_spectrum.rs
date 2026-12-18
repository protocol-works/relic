//! Opt-in CPU audio spectrum analyzer and smoothing state (`--features audio-reactive`).
//!
//! [`AudioSpectrum`] computes 64 normalized frequency-energy bins and summary bands (`bass`,
//! `low_mid`, `high_mid`, `treble`, `rms`, `peak`, `beat_pulse`) from arbitrary PCM audio slices
//! using a deterministic, zero-allocation 128-point Hann-windowed radix-2 FFT with zero external
//! dependencies.
//!
//! Configured per [`crate::Scene`] via [`crate::Scene::with_audio_spectrum`] or
//! [`crate::Scene::set_audio_spectrum`]. When `relic-render` is also compiled with
//! `--features audio-reactive`, the renderer uploads the active spectrum once per frame to a
//! compact `64 × 1` texture and uniform block accessible in custom WGSL [`crate::ShaderMaterial`]
//! shaders.

use std::f32::consts::TAU;

use crate::world::Scene;

/// Number of normalized frequency bins stored in [`AudioSpectrum::bins`].
pub const AUDIO_SPECTRUM_BINS: usize = 64;

/// Number of time-domain PCM samples analyzed per FFT frame (`2 × AUDIO_SPECTRUM_BINS`).
pub const AUDIO_FFT_SIZE: usize = 128;

/// Normalized 64-bin audio spectrum and smoothed summary energy bands for audio-reactive scenes
/// and custom WGSL shaders.
#[derive(Clone, Debug, PartialEq)]
pub struct AudioSpectrum {
    /// 64 normalized frequency-energy bins in `0.0..=1.0`, ordered from lowest to highest
    /// frequency (`0..Nyquist`).
    pub bins: [f32; AUDIO_SPECTRUM_BINS],
    /// Low-frequency / kick energy (`0.0..=1.0`).
    pub bass: f32,
    /// Lower-midrange energy (`0.0..=1.0`).
    pub low_mid: f32,
    /// Upper-midrange energy (`0.0..=1.0`).
    pub high_mid: f32,
    /// High-frequency / percussion shimmer energy (`0.0..=1.0`).
    pub treble: f32,
    /// Root-mean-square signal amplitude of the analyzed PCM window (`0.0..=1.0`).
    pub rms: f32,
    /// Peak absolute signal amplitude of the analyzed PCM window (`0.0..=1.0`).
    pub peak: f32,
    /// Transient beat-onset pulse (`0.0..=1.0`) boosted on bass transients and decayed smoothly.
    pub beat_pulse: f32,
    raw_bins: [f32; AUDIO_SPECTRUM_BINS],
    raw_bass: f32,
    raw_low_mid: f32,
    raw_high_mid: f32,
    raw_treble: f32,
    raw_rms: f32,
    raw_peak: f32,
    bass_baseline: f32,
}

impl Default for AudioSpectrum {
    fn default() -> Self {
        Self::new()
    }
}

impl AudioSpectrum {
    /// Creates a silent spectrum with all bins and summary bands zeroed.
    #[must_use]
    pub fn new() -> Self {
        Self {
            bins: [0.0; AUDIO_SPECTRUM_BINS],
            bass: 0.0,
            low_mid: 0.0,
            high_mid: 0.0,
            treble: 0.0,
            rms: 0.0,
            peak: 0.0,
            beat_pulse: 0.0,
            raw_bins: [0.0; AUDIO_SPECTRUM_BINS],
            raw_bass: 0.0,
            raw_low_mid: 0.0,
            raw_high_mid: 0.0,
            raw_treble: 0.0,
            raw_rms: 0.0,
            raw_peak: 0.0,
            bass_baseline: 0.0,
        }
    }

    /// Analyzes the latest [`AUDIO_FFT_SIZE`] PCM samples (`-1.0..=1.0` nominal) at `sample_rate`
    /// Hz using a deterministic Hann-windowed 128-point radix-2 FFT.
    ///
    /// Shorter slices are zero-padded; non-finite samples are treated as `0.0`.
    #[must_use]
    pub fn from_pcm_samples(samples: &[f32], sample_rate: f32) -> Self {
        let analyzed = analyze_pcm(samples, sample_rate);
        let beat_pulse = (analyzed.bass * 1.15 - 0.25).clamp(0.0, 1.0);
        Self {
            bins: analyzed.bins,
            bass: analyzed.bass,
            low_mid: analyzed.low_mid,
            high_mid: analyzed.high_mid,
            treble: analyzed.treble,
            rms: analyzed.rms,
            peak: analyzed.peak,
            beat_pulse,
            raw_bins: analyzed.bins,
            raw_bass: analyzed.bass,
            raw_low_mid: analyzed.low_mid,
            raw_high_mid: analyzed.high_mid,
            raw_treble: analyzed.treble,
            raw_rms: analyzed.rms,
            raw_peak: analyzed.peak,
            bass_baseline: analyzed.bass,
        }
    }

    /// Builds a spectrum directly from 64 normalized bin values (`0.0..=1.0`), deriving the
    /// summary bands automatically.
    #[must_use]
    pub fn from_bins(mut bins: [f32; AUDIO_SPECTRUM_BINS]) -> Self {
        for b in &mut bins {
            *b = if b.is_finite() {
                b.clamp(0.0, 1.0)
            } else {
                0.0
            };
        }
        let (bass, low_mid, high_mid, treble) = summarize_bands(&bins, 44_100.0);
        let sum_sq: f32 = bins.iter().map(|b| b * b).sum();
        let rms = (sum_sq / AUDIO_SPECTRUM_BINS as f32).sqrt().clamp(0.0, 1.0);
        let peak = bins.iter().copied().fold(0.0_f32, f32::max);
        let beat_pulse = (bass * 1.15 - 0.25).clamp(0.0, 1.0);
        Self {
            bins,
            bass,
            low_mid,
            high_mid,
            treble,
            rms,
            peak,
            beat_pulse,
            raw_bins: bins,
            raw_bass: bass,
            raw_low_mid: low_mid,
            raw_high_mid: high_mid,
            raw_treble: treble,
            raw_rms: rms,
            raw_peak: peak,
            bass_baseline: bass,
        }
    }

    /// Updates the internal target spectrum from a fresh PCM slice without snapping the smoothed
    /// outputs. Follow with [`Self::step_smoothing`] to advance the smoothed bins and beat pulse.
    pub fn ingest_pcm_samples(&mut self, samples: &[f32], sample_rate: f32) {
        let analyzed = analyze_pcm(samples, sample_rate);
        self.raw_bins = analyzed.bins;
        self.raw_bass = analyzed.bass;
        self.raw_low_mid = analyzed.low_mid;
        self.raw_high_mid = analyzed.high_mid;
        self.raw_treble = analyzed.treble;
        self.raw_rms = analyzed.rms;
        self.raw_peak = analyzed.peak;
    }

    /// Advances exponential attack/release smoothing and beat-onset tracking by `dt` seconds.
    ///
    /// * `attack` — rise time constant in seconds (smaller = snappier rise, e.g. `0.02`).
    /// * `release` — decay time constant in seconds (larger = smoother tail, e.g. `0.18`).
    pub fn step_smoothing(&mut self, dt: f32, attack: f32, release: f32) {
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }
        let attack_tau = if attack.is_finite() {
            attack.max(1e-4)
        } else {
            0.02
        };
        let release_tau = if release.is_finite() {
            release.max(1e-4)
        } else {
            0.18
        };
        let attack_k = 1.0 - (-dt / attack_tau).exp();
        let release_k = 1.0 - (-dt / release_tau).exp();

        for (cur, &raw) in self.bins.iter_mut().zip(self.raw_bins.iter()) {
            *cur = smooth_scalar(*cur, raw, attack_k, release_k);
        }
        self.bass = smooth_scalar(self.bass, self.raw_bass, attack_k, release_k);
        self.low_mid = smooth_scalar(self.low_mid, self.raw_low_mid, attack_k, release_k);
        self.high_mid = smooth_scalar(self.high_mid, self.raw_high_mid, attack_k, release_k);
        self.treble = smooth_scalar(self.treble, self.raw_treble, attack_k, release_k);
        self.rms = smooth_scalar(self.rms, self.raw_rms, attack_k, release_k);
        self.peak = smooth_scalar(self.peak, self.raw_peak, attack_k, release_k);

        // Beat-onset pulse: compare instantaneous bass against a slower rolling baseline.
        let baseline_k = 1.0 - (-dt / 0.32).exp();
        let onset = (self.raw_bass - self.bass_baseline * 1.12).max(0.0);
        self.bass_baseline += (self.raw_bass - self.bass_baseline) * baseline_k;
        let pulse_decay = (-dt / (release_tau * 1.15).max(0.05)).exp();
        self.beat_pulse *= pulse_decay;
        if onset > 0.04 {
            let impulse = (onset * 3.2).clamp(0.0, 1.0);
            self.beat_pulse = self.beat_pulse.max(impulse);
        }
        self.beat_pulse = self.beat_pulse.clamp(0.0, 1.0);
    }

    /// Sets `target` as the instantaneous raw spectrum and steps attack/release smoothing by `dt`.
    pub fn smooth_toward(&mut self, target: &Self, dt: f32, attack: f32, release: f32) {
        self.raw_bins = target.bins;
        self.raw_bass = target.bass;
        self.raw_low_mid = target.low_mid;
        self.raw_high_mid = target.high_mid;
        self.raw_treble = target.treble;
        self.raw_rms = target.rms;
        self.raw_peak = target.peak;
        self.step_smoothing(dt, attack, release);
    }

    /// Combined midrange energy (`0.5 * (low_mid + high_mid)`).
    #[inline]
    #[must_use]
    pub fn mid(&self) -> f32 {
        0.5 * (self.low_mid + self.high_mid)
    }

    /// Packs `(bass, mid, treble, beat_pulse)` into a 4-component vector matching the GPU
    /// `relic_audio.bands` uniform.
    #[inline]
    #[must_use]
    pub fn bands_vec4(&self) -> [f32; 4] {
        [self.bass, self.mid(), self.treble, self.beat_pulse]
    }
}

#[inline]
fn smooth_scalar(current: f32, target: f32, attack_k: f32, release_k: f32) -> f32 {
    let k = if target >= current {
        attack_k
    } else {
        release_k
    };
    (current + (target - current) * k).clamp(0.0, 1.0)
}

struct AnalyzedFrame {
    bins: [f32; AUDIO_SPECTRUM_BINS],
    bass: f32,
    low_mid: f32,
    high_mid: f32,
    treble: f32,
    rms: f32,
    peak: f32,
}

fn analyze_pcm(samples: &[f32], sample_rate: f32) -> AnalyzedFrame {
    let mut re = [0.0_f32; AUDIO_FFT_SIZE];
    let mut im = [0.0_f32; AUDIO_FFT_SIZE];

    let start = samples.len().saturating_sub(AUDIO_FFT_SIZE);
    let slice = &samples[start..];
    let mut sum_sq = 0.0_f32;
    let mut peak = 0.0_f32;
    let denom = (AUDIO_FFT_SIZE - 1) as f32;

    for (i, &raw) in slice.iter().enumerate() {
        let s = if raw.is_finite() { raw } else { 0.0 };
        sum_sq += s * s;
        peak = peak.max(s.abs());
        let hann = 0.5 * (1.0 - (TAU * i as f32 / denom).cos());
        re[i] = s * hann;
    }

    let rms = if slice.is_empty() {
        0.0
    } else {
        (sum_sq / slice.len() as f32).sqrt().clamp(0.0, 1.0)
    };
    let peak = peak.clamp(0.0, 1.0);

    fft_128_in_place(&mut re, &mut im);

    // Single-sided Hann-compensated amplitude scale: 2 / (N * 0.5) = 4 / N.
    let amp_scale = 4.0 / AUDIO_FFT_SIZE as f32;
    let log_norm = 8.0_f32.ln();
    let mut bins = [0.0_f32; AUDIO_SPECTRUM_BINS];
    for (k, bin) in bins.iter_mut().enumerate() {
        let mag = (re[k] * re[k] + im[k] * im[k]).sqrt() * amp_scale;
        // Perceptual log compression keeps both fundamentals and quieter overtones legible.
        *bin = ((1.0 + mag * 7.0).ln() / log_norm).clamp(0.0, 1.0);
    }

    let (bass, low_mid, high_mid, treble) = summarize_bands(&bins, sample_rate);
    AnalyzedFrame {
        bins,
        bass,
        low_mid,
        high_mid,
        treble,
        rms,
        peak,
    }
}

/// Deterministic in-place 128-point radix-2 Cooley-Tukey FFT (`log2(128) = 7`).
fn fft_128_in_place(re: &mut [f32; AUDIO_FFT_SIZE], im: &mut [f32; AUDIO_FFT_SIZE]) {
    // Bit-reversal permutation for 7-bit indices.
    for i in 0..AUDIO_FFT_SIZE {
        let j = (i as u8).reverse_bits() as usize >> 1;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }

    let mut len = 2_usize;
    while len <= AUDIO_FFT_SIZE {
        let half = len / 2;
        let step_angle = -TAU / len as f32;
        for base in (0..AUDIO_FFT_SIZE).step_by(len) {
            for j in 0..half {
                let (wi, wr) = (step_angle * j as f32).sin_cos();
                let u_re = re[base + j];
                let u_im = im[base + j];
                let t_re = wr * re[base + j + half] - wi * im[base + j + half];
                let t_im = wr * im[base + j + half] + wi * re[base + j + half];
                re[base + j] = u_re + t_re;
                im[base + j] = u_im + t_im;
                re[base + j + half] = u_re - t_re;
                im[base + j + half] = u_im - t_im;
            }
        }
        len <<= 1;
    }
}

fn summarize_bands(bins: &[f32; AUDIO_SPECTRUM_BINS], sample_rate: f32) -> (f32, f32, f32, f32) {
    let sr = if sample_rate.is_finite() && sample_rate > 1.0 {
        sample_rate
    } else {
        44_100.0
    };
    let bin_hz = sr / AUDIO_FFT_SIZE as f32;
    let bass_end = ((250.0 / bin_hz).round() as usize).clamp(4, 8);
    let low_mid_end = ((1_000.0 / bin_hz).round() as usize).clamp(bass_end + 4, 22);
    let high_mid_end = ((3_000.0 / bin_hz).round() as usize).clamp(low_mid_end + 6, 42);

    let bass = band_mean(&bins[1..bass_end]);
    let low_mid = band_mean(&bins[bass_end..low_mid_end]);
    let high_mid = band_mean(&bins[low_mid_end..high_mid_end]);
    let treble = band_mean(&bins[high_mid_end..AUDIO_SPECTRUM_BINS]);
    (bass, low_mid, high_mid, treble)
}

#[inline]
fn band_mean(slice: &[f32]) -> f32 {
    if slice.is_empty() {
        return 0.0;
    }
    let sum: f32 = slice.iter().copied().sum();
    (sum / slice.len() as f32).clamp(0.0, 1.0)
}

impl Scene {
    /// Attaches an initial [`AudioSpectrum`] to the scene (builder form).
    #[must_use]
    pub fn with_audio_spectrum(mut self, spectrum: AudioSpectrum) -> Self {
        self.audio_spectrum = Some(spectrum);
        self
    }

    /// Replaces or clears the scene's active [`AudioSpectrum`].
    pub fn set_audio_spectrum(&mut self, spectrum: Option<AudioSpectrum>) {
        self.audio_spectrum = spectrum;
    }

    /// Returns a reference to the scene's active [`AudioSpectrum`], if any.
    #[inline]
    #[must_use]
    pub fn audio_spectrum(&self) -> Option<&AudioSpectrum> {
        self.audio_spectrum.as_ref()
    }

    /// Returns a mutable reference to the scene's active [`AudioSpectrum`], if any.
    #[inline]
    pub fn audio_spectrum_mut(&mut self) -> Option<&mut AudioSpectrum> {
        self.audio_spectrum.as_mut()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pure_sine_peaks_at_expected_fft_bin_and_band() {
        let sample_rate = 8_192.0_f32;
        // Bin 3 -> 3 * 8192 / 128 = 192 Hz (bass band).
        let freq_bass = 3.0 * sample_rate / AUDIO_FFT_SIZE as f32;
        let pcm_bass: Vec<f32> = (0..AUDIO_FFT_SIZE)
            .map(|n| (TAU * freq_bass * n as f32 / sample_rate).sin())
            .collect();
        let spec_bass = AudioSpectrum::from_pcm_samples(&pcm_bass, sample_rate);
        let peak_bin = spec_bass
            .bins
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map_or(0, |(i, _)| i);
        assert_eq!(peak_bin, 3);
        assert!(spec_bass.bass > 0.35, "bass={}", spec_bass.bass);
        assert!(spec_bass.bass > spec_bass.treble * 4.0);
        assert!(spec_bass.rms > 0.6);
        assert!(spec_bass.peak > 0.95);

        // Bin 50 -> 50 * 8192 / 128 = 3200 Hz (treble band).
        let freq_treble = 50.0 * sample_rate / AUDIO_FFT_SIZE as f32;
        let pcm_treble: Vec<f32> = (0..AUDIO_FFT_SIZE)
            .map(|n| (TAU * freq_treble * n as f32 / sample_rate).sin())
            .collect();
        let spec_treble = AudioSpectrum::from_pcm_samples(&pcm_treble, sample_rate);
        let treble_bin = spec_treble
            .bins
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map_or(0, |(i, _)| i);
        assert_eq!(treble_bin, 50);
        assert!(spec_treble.treble > spec_treble.bass * 4.0);
    }

    #[test]
    fn smoothing_has_faster_attack_than_release_and_triggers_beat_pulse() {
        let mut spec = AudioSpectrum::new();
        let loud = AudioSpectrum::from_bins([0.9; AUDIO_SPECTRUM_BINS]);
        spec.smooth_toward(&loud, 1.0 / 60.0, 0.015, 0.25);
        assert!(
            spec.bass > 0.5,
            "fast attack should rise quickly: {}",
            spec.bass
        );
        assert!(
            spec.beat_pulse > 0.3,
            "sudden bass onset should trigger beat_pulse: {}",
            spec.beat_pulse
        );

        let after_rise = spec.bass;
        let silent = AudioSpectrum::new();
        spec.smooth_toward(&silent, 1.0 / 60.0, 0.015, 0.25);
        let drop = after_rise - spec.bass;
        assert!(
            drop < 0.15 && spec.bass > 0.4,
            "slow release should decay gently: before={after_rise}, after={}",
            spec.bass
        );
    }

    #[test]
    fn handles_empty_and_non_finite_samples_safely() {
        let empty = AudioSpectrum::from_pcm_samples(&[], 44_100.0);
        assert_eq!(empty.bins, [0.0; AUDIO_SPECTRUM_BINS]);
        assert_eq!(empty.rms, 0.0);

        let dirty = AudioSpectrum::from_pcm_samples(&[f32::NAN, f32::INFINITY, -0.5, 0.5], 0.0);
        assert!(
            dirty
                .bins
                .iter()
                .all(|v| v.is_finite() && (0.0..=1.0).contains(v))
        );
        assert!(dirty.bass.is_finite() && dirty.beat_pulse.is_finite());
    }

    #[test]
    fn scene_builder_and_setter_store_audio_spectrum() {
        let spec = AudioSpectrum::from_bins([0.25; AUDIO_SPECTRUM_BINS]);
        let mut scene = Scene::new().with_audio_spectrum(spec.clone());
        assert_eq!(scene.audio_spectrum(), Some(&spec));
        scene.set_audio_spectrum(None);
        assert!(scene.audio_spectrum().is_none());
    }
}
