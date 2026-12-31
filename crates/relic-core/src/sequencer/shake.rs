//! Deterministic trauma-squared 6-DoF translational and rotational camera shake driven by
//! [`crate::math::hash`] with exponential decay.

use glam::{EulerRot, Quat, Vec3};

use crate::math::hash;

/// Threshold below which exponentially decaying trauma snaps cleanly to `0.0` so idle viewports
/// settle strictly to rest.
const TRAUMA_SETTLE_EPS: f32 = 1e-4;

/// Default exponential trauma decay rate in `1/s`.
pub const DEFAULT_SHAKE_DECAY_RATE: f32 = 2.4;

/// Default continuous hash-noise frequency in Hz.
pub const DEFAULT_SHAKE_FREQUENCY_HZ: f32 = 15.0;

/// Evaluated 6-DoF camera-local translational and rotational shake offset.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CameraShakeSample {
    /// Camera-local `[right, up, forward]` positional offset in world units.
    pub local_offset: Vec3,
    /// Camera-local `[pitch, yaw, roll]` angular deflection in radians.
    pub euler_rad: Vec3,
    /// Composed camera-local rotational deflection quaternion.
    pub local_rotation: Quat,
}

impl CameraShakeSample {
    /// Zero displacement and identity rotation.
    pub const ZERO: Self = Self {
        local_offset: Vec3::ZERO,
        euler_rad: Vec3::ZERO,
        local_rotation: Quat::IDENTITY,
    };

    /// Whether either translation or rotation is non-zero.
    #[inline]
    #[must_use]
    pub fn is_non_zero(&self) -> bool {
        self.local_offset.length_squared() > 1e-12 || self.euler_rad.length_squared() > 1e-12
    }
}

/// Deterministic 1D smooth value noise in `-1.0..=1.0` evaluated from [`crate::math::hash`].
#[inline]
fn hash_noise_1d(coord: f32, channel: i32) -> f32 {
    let clean = if coord.is_finite() { coord } else { 0.0 };
    let base = clean.floor();
    let i0 = base as i32;
    let f = clean - base;
    // Quintic C2 smoothstep prevents derivative kinks on high-frequency camera motion.
    let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    let n0 = hash(i0, channel) * 2.0 - 1.0;
    let n1 = hash(i0.wrapping_add(1), channel) * 2.0 - 1.0;
    n0 + (n1 - n0) * u
}

/// Two-octave deterministic FBM noise normalized into `-1.0..=1.0`.
#[inline]
fn shake_fbm(phase: f32, seed: i32, axis_channel: i32) -> f32 {
    let ch0 = seed.wrapping_mul(37).wrapping_add(axis_channel);
    let ch1 = ch0.wrapping_add(19);
    let primary = hash_noise_1d(phase, ch0);
    let detail = hash_noise_1d(phase * 2.13 + 0.37, ch1);
    ((primary + 0.35 * detail) * (1.0 / 1.35)).clamp(-1.0, 1.0)
}

/// Trauma-squared (`trauma²`) deterministic 6-DoF camera shake generator with exponential decay.
///
/// Uses [`crate::math::hash`] exclusively (zero clocks or global RNG), producing identical
/// translational and rotational offsets on every replay for a given `dt` sequence and `seed`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CameraShake {
    trauma: f32,
    phase: f32,
    /// Exponential trauma decay rate in `1/s` (`trauma *= exp(-decay_rate * dt)`).
    pub decay_rate: f32,
    /// Continuous noise sampling frequency in Hz.
    pub frequency: f32,
    /// Peak camera-local `[right, up, forward]` translational offset at `trauma = 1.0`.
    pub max_offset: Vec3,
    /// Peak camera-local `[pitch, yaw, roll]` angles in radians at `trauma = 1.0`.
    pub max_angles_rad: Vec3,
    /// Deterministic hash channel seed.
    pub seed: i32,
}

impl Default for CameraShake {
    fn default() -> Self {
        Self::new()
    }
}

impl CameraShake {
    /// Creates an idle (`trauma = 0.0`) 6-DoF camera shake generator with balanced cinema defaults.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            trauma: 0.0,
            phase: 0.0,
            decay_rate: DEFAULT_SHAKE_DECAY_RATE,
            frequency: DEFAULT_SHAKE_FREQUENCY_HZ,
            max_offset: Vec3::new(0.16, 0.12, 0.07),
            max_angles_rad: Vec3::new(0.042, 0.042, 0.068),
            seed: 0,
        }
    }

    /// Sets the exponential trauma decay rate in `1/s` (`>= 0.0`).
    #[inline]
    #[must_use]
    pub fn with_decay_rate(mut self, decay_rate: f32) -> Self {
        self.decay_rate = if decay_rate.is_finite() {
            decay_rate.max(0.0)
        } else {
            DEFAULT_SHAKE_DECAY_RATE
        };
        self
    }

    /// Sets the noise oscillation frequency in Hz (`>= 0.0`).
    #[inline]
    #[must_use]
    pub fn with_frequency(mut self, frequency: f32) -> Self {
        self.frequency = if frequency.is_finite() {
            frequency.max(0.0)
        } else {
            DEFAULT_SHAKE_FREQUENCY_HZ
        };
        self
    }

    /// Sets the peak camera-local `[right, up, forward]` translational amplitude at `trauma = 1.0`.
    #[inline]
    #[must_use]
    pub fn with_max_offset(mut self, max_offset: Vec3) -> Self {
        if max_offset.is_finite() {
            self.max_offset = max_offset.abs();
        }
        self
    }

    /// Sets the peak camera-local `[pitch, yaw, roll]` rotational amplitude in radians at
    /// `trauma = 1.0`.
    #[inline]
    #[must_use]
    pub fn with_max_angles_rad(mut self, max_angles_rad: Vec3) -> Self {
        if max_angles_rad.is_finite() {
            self.max_angles_rad = max_angles_rad.abs();
        }
        self
    }

    /// Sets the deterministic hash seed.
    #[inline]
    #[must_use]
    pub const fn with_seed(mut self, seed: i32) -> Self {
        self.seed = seed;
        self
    }

    /// Current trauma level in `0.0..=1.0`.
    #[inline]
    #[must_use]
    pub const fn trauma(&self) -> f32 {
        self.trauma
    }

    /// Current quadratic shake intensity (`trauma * trauma`) in `0.0..=1.0`.
    #[inline]
    #[must_use]
    pub fn intensity(&self) -> f32 {
        self.trauma * self.trauma
    }

    /// Accumulated deterministic noise phase in cycles.
    #[inline]
    #[must_use]
    pub const fn phase(&self) -> f32 {
        self.phase
    }

    /// Whether trauma is currently active (`trauma > 0.0`).
    #[inline]
    #[must_use]
    pub fn is_active(&self) -> bool {
        self.trauma > 0.0
    }

    /// Adds `amount` (`>= 0.0`) to [`Self::trauma`], clamping the total into `0.0..=1.0`.
    pub fn add_trauma(&mut self, amount: f32) {
        if amount.is_finite() && amount > 0.0 {
            self.trauma = (self.trauma + amount).clamp(0.0, 1.0);
        }
    }

    /// Sets [`Self::trauma`] directly (clamped into `0.0..=1.0`).
    pub fn set_trauma(&mut self, trauma: f32) {
        let clean = if trauma.is_finite() {
            trauma.clamp(0.0, 1.0)
        } else {
            0.0
        };
        self.trauma = if clean < TRAUMA_SETTLE_EPS {
            0.0
        } else {
            clean
        };
    }

    /// Clears all trauma and resets the deterministic noise phase to `0.0`.
    pub fn reset(&mut self) {
        self.trauma = 0.0;
        self.phase = 0.0;
    }

    /// Evaluates the current 6-DoF [`CameraShakeSample`] at `(self.trauma, self.phase)` without
    /// advancing time.
    #[must_use]
    pub fn sample(&self) -> CameraShakeSample {
        if self.trauma <= 0.0 {
            return CameraShakeSample::ZERO;
        }
        let amp = self.trauma * self.trauma;
        let ox = shake_fbm(self.phase, self.seed, 0) * self.max_offset.x * amp;
        let oy = shake_fbm(self.phase, self.seed, 1) * self.max_offset.y * amp;
        let oz = shake_fbm(self.phase, self.seed, 2) * self.max_offset.z * amp;
        let pitch = shake_fbm(self.phase, self.seed, 3) * self.max_angles_rad.x * amp;
        let yaw = shake_fbm(self.phase, self.seed, 4) * self.max_angles_rad.y * amp;
        let roll = shake_fbm(self.phase, self.seed, 5) * self.max_angles_rad.z * amp;
        let euler_rad = Vec3::new(pitch, yaw, roll);
        let local_rotation = Quat::from_euler(EulerRot::YXZ, yaw, pitch, roll).normalize();
        CameraShakeSample {
            local_offset: Vec3::new(ox, oy, oz),
            euler_rad,
            local_rotation,
        }
    }

    /// Advances noise phase and exponential trauma decay by `dt` seconds (`>= 0.0`), returning the
    /// resulting 6-DoF [`CameraShakeSample`].
    pub fn step(&mut self, dt: f32) -> CameraShakeSample {
        if !(dt.is_finite() && dt > 0.0) || self.trauma <= 0.0 {
            return self.sample();
        }
        let freq = if self.frequency.is_finite() {
            self.frequency.max(0.0)
        } else {
            DEFAULT_SHAKE_FREQUENCY_HZ
        };
        let decay = if self.decay_rate.is_finite() {
            self.decay_rate.max(0.0)
        } else {
            DEFAULT_SHAKE_DECAY_RATE
        };
        // Keep phase bounded over multi-hour sessions without losing continuity.
        self.phase = (self.phase + dt * freq) % 65_536.0;
        self.trauma *= (-decay * dt).exp();
        if self.trauma < TRAUMA_SETTLE_EPS {
            self.trauma = 0.0;
            return CameraShakeSample::ZERO;
        }
        self.sample()
    }
}
