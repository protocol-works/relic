//! Unified global travelling gust wave + localized radial vortex wind evaluator
//! ([`ScatterWindField`], [`WindVortex`], [`InstanceWindSample`]) for cohesive forest canopy and
//! ground-cover motion.

use std::f32::consts::TAU;

use glam::{Mat4, Quat, Vec3};

use crate::math::{hash, smoothstep};

use super::ScatterInstance;

/// Localized radial swirling eddy or shockwave gust impulse evaluated inside [`ScatterWindField`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WindVortex {
    /// World-space center `(x, y, z)` of the vortex eye.
    pub center: Vec3,
    /// Outer influence radius in metres (`> 0.0`).
    pub radius: f32,
    /// Peak sway force amplitude in radians/world-units (`>= 0.0`).
    pub strength: f32,
    /// Angular swirl velocity in radians per second.
    pub angular_speed: f32,
    /// Radial vs tangential blend in `-1.0..=1.0` (`0.0` = pure tangential eddy, `+1.0` = outward
    /// radial blast, `-1.0` = inward updraft).
    pub radial_bias: f32,
    /// Exponential decay rate in `1/s` (`0.0` = persistent standing valley eddy).
    pub decay_rate: f32,
    /// Accumulated deterministic vortex age in seconds.
    pub age: f32,
}

impl WindVortex {
    /// Creates a swirling localized wind vortex centered at `center` with `radius` and `strength`.
    #[inline]
    #[must_use]
    pub fn new(center: Vec3, radius: f32, strength: f32) -> Self {
        Self {
            center: if center.is_finite() {
                center
            } else {
                Vec3::ZERO
            },
            radius: if radius.is_finite() && radius > 1e-3 {
                radius
            } else {
                8.0
            },
            strength: if strength.is_finite() {
                strength.max(0.0)
            } else {
                0.0
            },
            angular_speed: 2.4,
            radial_bias: 0.25,
            decay_rate: 0.0,
            age: 0.0,
        }
    }

    /// Sets the angular swirl velocity in radians per second.
    #[inline]
    #[must_use]
    pub const fn with_angular_speed(mut self, angular_speed: f32) -> Self {
        self.angular_speed = if angular_speed.is_finite() {
            angular_speed
        } else {
            0.0
        };
        self
    }

    /// Sets the radial push/pull blend in `-1.0..=1.0` (`0.0` = pure tangential swirl).
    #[inline]
    #[must_use]
    pub const fn with_radial_bias(mut self, radial_bias: f32) -> Self {
        self.radial_bias = if radial_bias.is_finite() {
            radial_bias.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        self
    }

    /// Sets the exponential decay rate in `1/s` (`0.0` keeps the vortex persistent).
    #[inline]
    #[must_use]
    pub const fn with_decay_rate(mut self, decay_rate: f32) -> Self {
        self.decay_rate = if decay_rate.is_finite() {
            decay_rate.max(0.0)
        } else {
            0.0
        };
        self
    }

    /// Evaluates the horizontal XZ force vector exerted by this vortex at `position`.
    #[must_use]
    pub fn evaluate_xz(&self, position: Vec3, global_time: f32) -> Vec3 {
        if !position.is_finite() || self.strength <= 0.0 {
            return Vec3::ZERO;
        }
        let r = self.radius.max(1e-3);
        let dx = position.x - self.center.x;
        let dz = position.z - self.center.z;
        let dist_sq = dx * dx + dz * dz;
        if dist_sq >= r * r {
            return Vec3::ZERO;
        }
        let dist = dist_sq.sqrt();
        // Smooth ring profile peaking at ~35% radius and vanishing smoothly at the eye & outer rim.
        let eye_ramp = smoothstep(0.0, r * 0.22, dist);
        let outer_falloff = 1.0 - smoothstep(r * 0.25, r, dist);
        let decay = if self.decay_rate > 0.0 {
            (-self.decay_rate * self.age.max(0.0)).exp()
        } else {
            1.0
        };
        let env = self.strength * eye_ramp * outer_falloff * decay;
        if env <= 1e-6 || dist <= 1e-6 {
            return Vec3::ZERO;
        }

        let inv_d = 1.0 / dist;
        let radial = Vec3::new(dx * inv_d, 0.0, dz * inv_d);
        let tangent = Vec3::new(-radial.z, 0.0, radial.x);
        let pulse = 0.82 + 0.18 * (global_time * self.angular_speed - dist * 0.45).sin();
        let bias = self.radial_bias.clamp(-1.0, 1.0);
        let swirl_w = (1.0 - bias * bias).max(0.0).sqrt();
        (tangent * swirl_w + radial * bias) * (env * pulse)
    }
}

/// Per-instance wind displacement, trunk/stem lean rotation, and gust telemetry returned by
/// [`ScatterWindField::sample`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InstanceWindSample {
    /// Horizontal + arc-shortened vertical sway vector at unit canopy height.
    pub sway_vector: Vec3,
    /// World-space lean quaternion tilting local `+Y` along the active wind & vortex vector.
    pub lean_rotation: Quat,
    /// Instantaneous local wind gust envelope (`>= 0.0`).
    pub gust_envelope: f32,
    /// High-frequency per-instance leaf/petal flutter oscillation in `-1.0..=1.0`.
    pub flutter: f32,
}

/// Unified global travelling gust wave and localized radial vortex evaluator driving cohesive
/// forest canopy and understory ground-cover motion.
///
/// Advances deterministically via [`Self::step`] (`dt` in seconds, zero wall-clock or global RNG
/// reads) and evaluates per-instance sway vectors and trunk-bend matrices in `O(V)` where `V` is
/// the active vortex count.
#[derive(Clone, Debug, PartialEq)]
pub struct ScatterWindField {
    /// Normalized world-space primary wind direction (projected onto XZ for sway).
    pub direction: Vec3,
    /// Steady baseline breeze amplitude (`>= 0.0`, default `0.18`).
    pub base_strength: f32,
    /// Travelling macro gust wave amplitude (`>= 0.0`, default `0.45`).
    pub gust_strength: f32,
    /// Propagation speed of travelling gust fronts in metres per second (`>= 0.0`, default `3.2`).
    pub gust_speed: f32,
    /// Spatial wave frequency of gust fronts in radians per metre (`>= 0.0`, default `0.085`).
    pub gust_frequency: f32,
    /// Cross-wind turbulence and leaf flutter multiplier in `0.0..=2.0` (default `0.42`).
    pub turbulence: f32,
    /// Accumulated deterministic simulation time in seconds.
    pub time: f32,
    /// Active localized radial swirling eddies and gust impulses.
    pub vortices: Vec<WindVortex>,
}

impl Default for ScatterWindField {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl ScatterWindField {
    /// Creates a gentle golden-hour alpine valley wind field.
    #[inline]
    #[must_use]
    pub fn new() -> Self {
        Self {
            direction: Vec3::new(0.86, 0.0, 0.51).normalize(),
            base_strength: 0.18,
            gust_strength: 0.45,
            gust_speed: 3.2,
            gust_frequency: 0.085,
            turbulence: 0.42,
            time: 0.0,
            vortices: Vec::new(),
        }
    }

    /// Sets the primary wind travel direction (falls back to `+X` if degenerate).
    #[inline]
    #[must_use]
    pub fn with_direction(mut self, direction: Vec3) -> Self {
        let horizontal = if direction.is_finite() {
            Vec3::new(direction.x, 0.0, direction.z)
        } else {
            Vec3::X
        };
        self.direction = horizontal.try_normalize().unwrap_or(Vec3::X);
        self
    }

    /// Sets the steady baseline breeze strength (`>= 0.0`).
    #[inline]
    #[must_use]
    pub fn with_base_strength(mut self, strength: f32) -> Self {
        self.base_strength = sanitize_nonneg(strength);
        self
    }

    /// Sets the travelling gust wave strength (`>= 0.0`).
    #[inline]
    #[must_use]
    pub fn with_gust_strength(mut self, gust_strength: f32) -> Self {
        self.gust_strength = sanitize_nonneg(gust_strength);
        self
    }

    /// Sets the gust wave speed in metres per second (`>= 0.0`).
    #[inline]
    #[must_use]
    pub fn with_gust_speed(mut self, gust_speed: f32) -> Self {
        self.gust_speed = sanitize_nonneg(gust_speed);
        self
    }

    /// Sets the spatial gust wave frequency in radians per metre (`>= 0.0`).
    #[inline]
    #[must_use]
    pub fn with_gust_frequency(mut self, gust_frequency: f32) -> Self {
        self.gust_frequency = sanitize_nonneg(gust_frequency);
        self
    }

    /// Sets the cross-wind turbulence and leaf flutter multiplier (`0.0..=2.0`).
    #[inline]
    #[must_use]
    pub fn with_turbulence(mut self, turbulence: f32) -> Self {
        self.turbulence = if turbulence.is_finite() {
            turbulence.clamp(0.0, 2.0)
        } else {
            0.0
        };
        self
    }

    /// Appends a localized [`WindVortex`] impulse or standing valley eddy.
    #[must_use]
    pub fn with_vortex(mut self, vortex: WindVortex) -> Self {
        self.vortices.push(vortex);
        self
    }

    /// Adds a localized [`WindVortex`] impulse in place.
    pub fn add_vortex(&mut self, vortex: WindVortex) {
        self.vortices.push(vortex);
    }

    /// Deterministically advances the wind field and any decaying vortices by `dt` seconds.
    pub fn step(&mut self, dt: f32) {
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }
        self.time += dt;
        for v in &mut self.vortices {
            v.age += dt;
        }
        self.vortices.retain(|v| {
            if v.decay_rate <= 0.0 {
                v.strength > 0.0
            } else {
                v.strength * (-v.decay_rate * v.age).exp() > 1e-4
            }
        });
    }

    /// Evaluates per-instance wind sway at `self.time` for `position`, deterministic `variant_hash`,
    /// and stem/trunk `flexibility` (`0.0` = rigid boulder, `0.15` = tall pine trunk, `0.45` = shrub
    /// or wildflower).
    #[must_use]
    pub fn sample(
        &self,
        position: Vec3,
        variant_hash: u32,
        flexibility: f32,
    ) -> InstanceWindSample {
        self.sample_at_time(position, variant_hash, flexibility, self.time)
    }

    /// Evaluates per-instance wind sway at an explicit deterministic timestamp `time`.
    #[must_use]
    pub fn sample_at_time(
        &self,
        position: Vec3,
        variant_hash: u32,
        flexibility: f32,
        time: f32,
    ) -> InstanceWindSample {
        let pos = if position.is_finite() {
            position
        } else {
            Vec3::ZERO
        };
        let t = if time.is_finite() { time } else { 0.0 };
        let flex = sanitize_nonneg(flexibility);
        let dir = Vec3::new(self.direction.x, 0.0, self.direction.z)
            .try_normalize()
            .unwrap_or(Vec3::X);
        let cross_dir = Vec3::new(-dir.z, 0.0, dir.x);

        let h_idx = ((variant_hash & 0x7ff) as i32) - 1024;
        let phase_jitter = hash(h_idx, 17) * TAU;
        let stiffness_jitter = 0.85 + 0.30 * hash(h_idx, 53);

        // Cohesive travelling gust fronts + secondary diagonal swell across the valley.
        let along = pos.dot(dir) * self.gust_frequency - t * self.gust_speed * 0.45;
        let cross_coord = pos.dot(cross_dir) * (self.gust_frequency * 0.65);
        let primary_wave = 0.5 + 0.5 * (along + 0.35 * cross_coord.sin()).sin();
        let secondary_wave = 0.5 + 0.5 * (along * 1.73 - t * 0.9 + phase_jitter * 0.25).sin();
        let gust_wave = primary_wave * (0.65 + 0.35 * secondary_wave);

        let gust_env = self.base_strength + self.gust_strength * gust_wave;
        let flutter = (t * (3.4 + self.gust_speed * 0.35) + phase_jitter).sin();
        let cross_sway =
            (t * 1.85 + cross_coord + phase_jitter * 0.7).sin() * self.turbulence * 0.32;

        let mut force_xz = dir * (gust_env * (0.88 + 0.12 * flutter * self.turbulence))
            + cross_dir * (gust_env * cross_sway);

        for vortex in &self.vortices {
            force_xz += vortex.evaluate_xz(pos, t);
        }

        let scaled_xz = force_xz * (flex * stiffness_jitter);
        // Clamp lean angle below 38 degrees so hurricane sliders never invert foliage geometry.
        let mag = scaled_xz.length();
        let max_lean = 0.66_f32;
        let clamped_xz = if mag > max_lean && mag > 1e-6 {
            scaled_xz * (max_lean / mag)
        } else {
            scaled_xz
        };
        let angle = clamped_xz.length();
        let lean_rotation = if angle > 1e-6 {
            let axis = Vec3::Y.cross(clamped_xz).try_normalize().unwrap_or(Vec3::Z);
            Quat::from_axis_angle(axis, angle)
        } else {
            Quat::IDENTITY
        };

        // Arc-preserving canopy tip displacement (`sin(angle)` horizontal, `cos(angle) - 1` vertical).
        let horiz_dir = clamped_xz.try_normalize().unwrap_or(Vec3::ZERO);
        let sway_vector = horiz_dir * angle.sin() + Vec3::Y * (angle.cos() - 1.0);

        InstanceWindSample {
            sway_vector,
            lean_rotation,
            gust_envelope: force_xz.length(),
            flutter,
        }
    }

    /// Evaluates wind sway directly for a [`ScatterInstance`].
    #[inline]
    #[must_use]
    pub fn sample_instance(&self, inst: &ScatterInstance, flexibility: f32) -> InstanceWindSample {
        self.sample(inst.position, inst.variant_hash, flexibility)
    }

    /// Computes the wind-bent local-to-world [`Mat4`] for `inst` pivoted at its ground root
    /// `inst.position` (ideal for zero-allocation [`crate::InstancedMesh::refit_matrices`]).
    #[inline]
    #[must_use]
    pub fn swayed_matrix(&self, inst: &ScatterInstance, flexibility: f32) -> Mat4 {
        let sample = self.sample_instance(inst, flexibility);
        let scale = if inst.scale.is_finite() && inst.scale > 1e-4 {
            inst.scale
        } else {
            1.0
        };
        // Pivot bend around ground contact `inst.position`; taller instances flex slightly less
        // angularly so trunk bases look heavy and grounded.
        let rot = (sample.lean_rotation * inst.rotation).normalize();
        Mat4::from_scale_rotation_translation(Vec3::splat(scale), rot, inst.position)
    }

    /// Converts the global wind wave parameters into Relic's GPU vertex-shader [`crate::WindConfig`]
    /// so GPU vertex flutter and CPU per-instance canopy/vortex sway remain phase-aligned.
    #[cfg(feature = "foliage-wind")]
    #[must_use]
    pub fn to_wind_config(&self) -> crate::WindConfig {
        crate::WindConfig::new()
            .with_direction(self.direction)
            .with_strength(self.base_strength + self.gust_strength * 0.65)
            .with_gust_speed(self.gust_speed)
            .with_gust_frequency(self.gust_frequency * 3.0)
            .with_turbulence(self.turbulence)
    }
}

#[inline]
fn sanitize_nonneg(v: f32) -> f32 {
    if v.is_finite() { v.max(0.0) } else { 0.0 }
}
