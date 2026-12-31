//! Configuration and boundary modes for [`super::ShallowWaterField`].

use glam::Vec2;

/// Minimum grid resolution along either horizontal axis.
pub const MIN_SHALLOW_WATER_GRID: u32 = 8;

/// Maximum grid resolution along either horizontal axis.
pub const MAX_SHALLOW_WATER_GRID: u32 = 512;

/// Default horizontal grid resolution (`96 × 96`).
pub const DEFAULT_SHALLOW_WATER_GRID: u32 = 96;

/// Default world-space extent (`12 m × 12 m`) of a [`ShallowWaterConfig`].
pub const DEFAULT_SHALLOW_WATER_WORLD_SIZE: Vec2 = Vec2::new(12.0, 12.0);

/// Default shallow-water phase wave speed in meters per second.
pub const DEFAULT_SHALLOW_WATER_WAVE_SPEED: f32 = 2.6;

/// Default exponential wave energy damping rate in `1/s`.
pub const DEFAULT_SHALLOW_WATER_DAMPING: f32 = 0.42;

/// Default displacement, velocity, and foam threshold below which a [`super::ShallowWaterField`] snaps to rest.
pub const DEFAULT_SHALLOW_WATER_REST_EPSILON: f32 = 2.5e-4;

/// Default exponential foam dissipation rate in `1/s`.
pub const DEFAULT_SHALLOW_WATER_FOAM_DECAY: f32 = 1.15;

/// Default safety clamp on surface displacement amplitude in meters.
pub const DEFAULT_SHALLOW_WATER_MAX_AMPLITUDE: f32 = 1.5;

/// Perimeter boundary condition of a [`super::ShallowWaterField`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ShallowWaterBoundary {
    /// Solid basin or harbor walls (`∂h/∂n = 0`): outgoing waves reflect cleanly off the perimeter.
    #[default]
    Reflective,
    /// Open-water radiation & sponge boundary absorbing outgoing wave energy at the perimeter.
    Absorbing,
}

/// Configuration for a 2D [`super::ShallowWaterField`] simulation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShallowWaterConfig {
    /// Number of heightfield samples along local `X` (clamped to [`MIN_SHALLOW_WATER_GRID`]`..=`[`MAX_SHALLOW_WATER_GRID`]).
    pub grid_x: u32,
    /// Number of heightfield samples along local `Z` (clamped to [`MIN_SHALLOW_WATER_GRID`]`..=`[`MAX_SHALLOW_WATER_GRID`]).
    pub grid_z: u32,
    /// World-space `(width_x, depth_z)` extent centered at `(0.0, 0.0)` in meters (`>= 0.1` per axis).
    pub world_size: Vec2,
    /// Wave propagation celerity $c = \sqrt{g H}$ in meters per second (`0.05..=50.0`).
    pub wave_speed: f32,
    /// Exponential wave damping rate in `1/s` (`0.0` conserves discrete wave energy; higher settles faster).
    pub damping: f32,
    /// Uniform horizontal current velocity `(vx, vz)` in world units per second.
    pub flow_velocity: Vec2,
    /// Displacement/velocity/foam threshold below which the field settles to `is_at_rest() == true`.
    pub rest_epsilon: f32,
    /// Perimeter boundary behavior ([`ShallowWaterBoundary::Reflective`] or [`ShallowWaterBoundary::Absorbing`]).
    pub boundary: ShallowWaterBoundary,
    /// Exponential decay rate of surface wake and wave-crest foam in `1/s`.
    pub foam_decay: f32,
    /// Maximum absolute surface elevation displacement in meters (`0.05..=20.0`).
    pub max_amplitude: f32,
}

impl Default for ShallowWaterConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl ShallowWaterConfig {
    /// Creates a `96 × 96` shallow-water configuration spanning `12 m × 12 m`.
    #[inline]
    pub const fn new() -> Self {
        Self {
            grid_x: DEFAULT_SHALLOW_WATER_GRID,
            grid_z: DEFAULT_SHALLOW_WATER_GRID,
            world_size: DEFAULT_SHALLOW_WATER_WORLD_SIZE,
            wave_speed: DEFAULT_SHALLOW_WATER_WAVE_SPEED,
            damping: DEFAULT_SHALLOW_WATER_DAMPING,
            flow_velocity: Vec2::ZERO,
            rest_epsilon: DEFAULT_SHALLOW_WATER_REST_EPSILON,
            boundary: ShallowWaterBoundary::Reflective,
            foam_decay: DEFAULT_SHALLOW_WATER_FOAM_DECAY,
            max_amplitude: DEFAULT_SHALLOW_WATER_MAX_AMPLITUDE,
        }
    }

    /// Sets both horizontal grid dimensions `(grid_x, grid_z)`.
    #[inline]
    #[must_use]
    pub fn with_grid(mut self, grid_x: u32, grid_z: u32) -> Self {
        self.grid_x = grid_x.clamp(MIN_SHALLOW_WATER_GRID, MAX_SHALLOW_WATER_GRID);
        self.grid_z = grid_z.clamp(MIN_SHALLOW_WATER_GRID, MAX_SHALLOW_WATER_GRID);
        self
    }

    /// Sets the `X` grid sample count.
    #[inline]
    #[must_use]
    pub fn with_grid_x(mut self, grid_x: u32) -> Self {
        self.grid_x = grid_x.clamp(MIN_SHALLOW_WATER_GRID, MAX_SHALLOW_WATER_GRID);
        self
    }

    /// Sets the `Z` grid sample count.
    #[inline]
    #[must_use]
    pub fn with_grid_z(mut self, grid_z: u32) -> Self {
        self.grid_z = grid_z.clamp(MIN_SHALLOW_WATER_GRID, MAX_SHALLOW_WATER_GRID);
        self
    }

    /// Sets the world-space `(width_x, depth_z)` extent in meters (`>= 0.1` on each axis).
    #[inline]
    #[must_use]
    pub fn with_world_size(mut self, world_size: Vec2) -> Self {
        self.world_size = sanitize_world_size(world_size);
        self
    }

    /// Sets the shallow-water wave propagation speed in meters per second (`0.05..=50.0`).
    #[inline]
    #[must_use]
    pub fn with_wave_speed(mut self, wave_speed: f32) -> Self {
        if wave_speed.is_finite() {
            self.wave_speed = wave_speed.clamp(0.05, 50.0);
        }
        self
    }

    /// Sets the exponential wave damping rate in `1/s` (`0.0..=25.0`).
    #[inline]
    #[must_use]
    pub fn with_damping(mut self, damping: f32) -> Self {
        if damping.is_finite() {
            self.damping = damping.clamp(0.0, 25.0);
        }
        self
    }

    /// Sets the horizontal surface current velocity `(vx, vz)` in meters per second.
    #[inline]
    #[must_use]
    pub fn with_flow_velocity(mut self, flow_velocity: Vec2) -> Self {
        self.flow_velocity = sanitize_flow(flow_velocity);
        self
    }

    /// Sets the rest-detection threshold (`1e-6..=0.05`).
    #[inline]
    #[must_use]
    pub fn with_rest_epsilon(mut self, rest_epsilon: f32) -> Self {
        if rest_epsilon.is_finite() {
            self.rest_epsilon = rest_epsilon.clamp(1e-6, 0.05);
        }
        self
    }

    /// Sets the perimeter boundary behavior.
    #[inline]
    #[must_use]
    pub const fn with_boundary(mut self, boundary: ShallowWaterBoundary) -> Self {
        self.boundary = boundary;
        self
    }

    /// Sets the exponential foam dissipation rate in `1/s` (`0.05..=20.0`).
    #[inline]
    #[must_use]
    pub fn with_foam_decay(mut self, foam_decay: f32) -> Self {
        if foam_decay.is_finite() {
            self.foam_decay = foam_decay.clamp(0.05, 20.0);
        }
        self
    }

    /// Sets the maximum surface elevation clamp in meters (`0.05..=20.0`).
    #[inline]
    #[must_use]
    pub fn with_max_amplitude(mut self, max_amplitude: f32) -> Self {
        if max_amplitude.is_finite() {
            self.max_amplitude = max_amplitude.clamp(0.05, 20.0);
        }
        self
    }

    #[inline]
    pub(crate) fn sanitized(self) -> Self {
        Self {
            grid_x: self
                .grid_x
                .clamp(MIN_SHALLOW_WATER_GRID, MAX_SHALLOW_WATER_GRID),
            grid_z: self
                .grid_z
                .clamp(MIN_SHALLOW_WATER_GRID, MAX_SHALLOW_WATER_GRID),
            world_size: sanitize_world_size(self.world_size),
            wave_speed: if self.wave_speed.is_finite() {
                self.wave_speed.clamp(0.05, 50.0)
            } else {
                DEFAULT_SHALLOW_WATER_WAVE_SPEED
            },
            damping: if self.damping.is_finite() {
                self.damping.clamp(0.0, 25.0)
            } else {
                DEFAULT_SHALLOW_WATER_DAMPING
            },
            flow_velocity: sanitize_flow(self.flow_velocity),
            rest_epsilon: if self.rest_epsilon.is_finite() {
                self.rest_epsilon.clamp(1e-6, 0.05)
            } else {
                DEFAULT_SHALLOW_WATER_REST_EPSILON
            },
            boundary: self.boundary,
            foam_decay: if self.foam_decay.is_finite() {
                self.foam_decay.clamp(0.05, 20.0)
            } else {
                DEFAULT_SHALLOW_WATER_FOAM_DECAY
            },
            max_amplitude: if self.max_amplitude.is_finite() {
                self.max_amplitude.clamp(0.05, 20.0)
            } else {
                DEFAULT_SHALLOW_WATER_MAX_AMPLITUDE
            },
        }
    }
}

#[inline]
pub(super) fn sanitize_world_size(v: Vec2) -> Vec2 {
    let x = if v.x.is_finite() {
        v.x.abs().max(0.1)
    } else {
        DEFAULT_SHALLOW_WATER_WORLD_SIZE.x
    };
    let y = if v.y.is_finite() {
        v.y.abs().max(0.1)
    } else {
        DEFAULT_SHALLOW_WATER_WORLD_SIZE.y
    };
    Vec2::new(x, y)
}

#[inline]
pub(super) fn sanitize_flow(v: Vec2) -> Vec2 {
    let x = if v.x.is_finite() {
        v.x.clamp(-25.0, 25.0)
    } else {
        0.0
    };
    let y = if v.y.is_finite() {
        v.y.clamp(-25.0, 25.0)
    } else {
        0.0
    };
    Vec2::new(x, y)
}
