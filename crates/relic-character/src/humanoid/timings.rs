//! Wall-clock time of the phases of a humanoid build ([`HumanoidBuildTimings`]).

use std::time::Instant;

/// Milliseconds spent in each phase of [`build_humanoid_timed`](super::build_humanoid_timed).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct HumanoidBuildTimings {
    /// Extracting the surface of the whole body.
    pub body_surface_ms: f64,
    /// Extracting the finer surface of the head.
    pub head_surface_ms: f64,
    /// Joining head and body at the neck.
    pub seam_ms: f64,
    /// Computing and smoothing the skin weights.
    pub skin_weights_ms: f64,
    /// Skin, hair and garments together, which run side by side.
    pub surface_detail_ms: f64,
    /// Painting the skin maps.
    pub paint_skin_ms: f64,
    /// Growing hair and lashes.
    pub hair_ms: f64,
    /// Draping, seaming and weaving the clothes.
    pub garments_ms: f64,
}

/// Starts [`Lap`]s, or does nothing where no one asked for timings or there is no clock.
#[derive(Clone, Copy)]
pub(super) struct Stopwatch(bool);

impl Stopwatch {
    pub(super) const fn off() -> Self {
        Self(false)
    }

    pub(super) const fn on() -> Self {
        Self(!cfg!(target_arch = "wasm32"))
    }

    pub(super) fn start(self) -> Lap {
        Lap(self.0.then(Instant::now))
    }
}

/// A running measurement.
pub(super) struct Lap(Option<Instant>);

impl Lap {
    /// Milliseconds since the start, or `0.0` when not measuring.
    pub(super) fn ms(&self) -> f64 {
        self.0
            .map_or(0.0, |start| start.elapsed().as_secs_f64() * 1e3)
    }
}
