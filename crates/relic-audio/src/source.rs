//! Spatial audio emitter descriptors, generational handles, playback states, and distance
//! attenuation models.

use glam::Vec3;
use relic_core::NodeId;

use crate::clip::AudioClip;

/// Generational handle identifying an [`AudioSource`] registered in an [`crate::AudioWorld`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct AudioSourceId {
    pub(crate) index: u32,
    pub(crate) generation: u32,
}

impl AudioSourceId {
    /// Zero-based slot index inside [`crate::AudioWorld`].
    #[inline]
    #[must_use]
    pub const fn index(self) -> usize {
        self.index as usize
    }

    /// Generational counter preventing stale-handle aliasing after source removal.
    #[inline]
    #[must_use]
    pub const fn generation(self) -> u32 {
        self.generation
    }
}

/// Explicit playback state of an [`AudioSource`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum PlaybackState {
    /// Advancing its playhead and emitting audio into [`crate::AudioWorld::mix_stereo`].
    #[default]
    Playing,
    /// Suspended at its current playhead without emitting new samples.
    Paused,
    /// Finished non-looping playback (or explicitly stopped) and resting at zero cost.
    Stopped,
}

/// Distance-based amplitude falloff curve for a 3D [`AudioSource`].
///
/// Matches the standard clamped WebAudio / OpenAL distance models parameterized by
/// `min_distance` (reference distance), `max_distance`, and `rolloff`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum AttenuationModel {
    /// Clamped inverse-distance falloff:
    /// `min_d / (min_d + rolloff * (clamp(d, min_d, max_d) - min_d))`.
    #[default]
    InverseDistance,
    /// Clamped linear falloff from `1.0` at `min_distance` to `0.0` at `max_distance` (for
    /// `rolloff == 1.0`).
    Linear,
    /// Clamped exponential power-law falloff:
    /// `(clamp(d, min_d, max_d) / min_d)^(-rolloff)`.
    Exponential,
    /// No distance attenuation (`1.0` at all distances); binaural panning and occlusion still
    /// apply when spatialization is active.
    None,
}

impl AttenuationModel {
    /// Evaluates the linear amplitude multiplier in `0.0..=1.0` at `distance` meters.
    #[inline]
    #[must_use]
    pub fn evaluate(
        self,
        distance: f32,
        min_distance: f32,
        max_distance: f32,
        rolloff: f32,
    ) -> f32 {
        if self == Self::None {
            return 1.0;
        }
        let min_d = if min_distance.is_finite() {
            min_distance.max(1e-4)
        } else {
            1.0
        };
        let max_d = if max_distance.is_finite() {
            max_distance.max(min_d)
        } else {
            min_d.max(10_000.0)
        };
        let roll = if rolloff.is_finite() {
            rolloff.max(0.0)
        } else {
            1.0
        };
        let d = if distance.is_finite() {
            distance.clamp(min_d, max_d)
        } else {
            max_d
        };

        let gain = match self {
            Self::InverseDistance => {
                let denom = min_d + roll * (d - min_d);
                if denom <= 1e-8 { 1.0 } else { min_d / denom }
            }
            Self::Linear => {
                let span = max_d - min_d;
                if span <= 1e-6 {
                    1.0
                } else {
                    1.0 - roll * (d - min_d) / span
                }
            }
            Self::Exponential => {
                let ratio = (d / min_d).max(1.0);
                ratio.powf(-roll)
            }
            Self::None => 1.0,
        };
        gain.clamp(0.0, 1.0)
    }
}

/// 3D spatial audio emitter playing an [`AudioClip`].
#[derive(Clone, Debug, PartialEq)]
pub struct AudioSource {
    /// Mono PCM audio buffer played by this emitter.
    pub clip: AudioClip,
    /// World-space emitter position in meters.
    pub position: Vec3,
    /// World-space emitter velocity (`m/s`), used for Doppler pitch shift.
    pub velocity: Vec3,
    /// Whether playback wraps seamlessly back to sample `0` at clip end.
    pub looping: bool,
    /// Linear source gain multiplier (`>= 0.0`, default `1.0`).
    pub gain: f32,
    /// Base pitch / playback rate multiplier (`> 0.0`, default `1.0`).
    pub pitch: f32,
    /// Distance attenuation curve (default [`AttenuationModel::InverseDistance`]).
    pub attenuation: AttenuationModel,
    /// Reference distance in meters below which distance gain clamps to `1.0` (default `1.0`).
    pub min_distance: f32,
    /// Outer clamp distance in meters for the attenuation curve (default `60.0`).
    pub max_distance: f32,
    /// Attenuation rolloff factor (`>= 0.0`, default `1.0`).
    pub rolloff: f32,
    /// Per-source Doppler shift strength (`0.0` disables Doppler, `1.0` physical default).
    pub doppler_factor: f32,
    /// Sensitivity (`0.0..=1.0`, default `1.0`) to BVH scene raycast occlusion.
    pub occlusion_sensitivity: f32,
    /// Wet send multiplier (`>= 0.0`, default `1.0`) feeding active [`crate::ReverbZone`]s.
    pub reverb_send: f32,
    /// Current playback state.
    pub state: PlaybackState,
    /// Optional [`NodeId`] representing this emitter's visual mesh in [`relic_core::Scene`],
    /// ignored during BVH occlusion raycasting so the emitter never self-occludes.
    pub ignore_node: Option<NodeId>,
}

impl AudioSource {
    /// Creates a playing spatial [`AudioSource`] at the origin with physical defaults.
    #[must_use]
    pub fn new(clip: AudioClip) -> Self {
        Self {
            clip,
            position: Vec3::ZERO,
            velocity: Vec3::ZERO,
            looping: false,
            gain: 1.0,
            pitch: 1.0,
            attenuation: AttenuationModel::InverseDistance,
            min_distance: 1.0,
            max_distance: 60.0,
            rolloff: 1.0,
            doppler_factor: 1.0,
            occlusion_sensitivity: 1.0,
            reverb_send: 1.0,
            state: PlaybackState::Playing,
            ignore_node: None,
        }
    }

    /// Sets the world-space emitter position.
    #[must_use]
    pub fn with_position(mut self, position: Vec3) -> Self {
        if position.is_finite() {
            self.position = position;
        }
        self
    }

    /// Sets the world-space `(x, y, z)` emitter position.
    #[must_use]
    pub fn with_xyz(self, x: f32, y: f32, z: f32) -> Self {
        self.with_position(Vec3::new(x, y, z))
    }

    /// Sets the world-space emitter velocity (`m/s`).
    #[must_use]
    pub fn with_velocity(mut self, velocity: Vec3) -> Self {
        if velocity.is_finite() {
            self.velocity = velocity;
        }
        self
    }

    /// Enables or disables seamless clip looping.
    #[must_use]
    pub const fn with_looping(mut self, looping: bool) -> Self {
        self.looping = looping;
        self
    }

    /// Sets the linear amplitude gain (`>= 0.0`).
    #[must_use]
    pub fn with_gain(mut self, gain: f32) -> Self {
        if gain.is_finite() {
            self.gain = gain.max(0.0);
        }
        self
    }

    /// Sets the base playback pitch ratio (`0.05..=16.0`).
    #[must_use]
    pub fn with_pitch(mut self, pitch: f32) -> Self {
        if pitch.is_finite() {
            self.pitch = pitch.clamp(0.05, 16.0);
        }
        self
    }

    /// Sets the distance [`AttenuationModel`].
    #[must_use]
    pub const fn with_attenuation(mut self, attenuation: AttenuationModel) -> Self {
        self.attenuation = attenuation;
        self
    }

    /// Sets the minimum (reference) attenuation distance in meters.
    #[must_use]
    pub fn with_min_distance(mut self, min_distance: f32) -> Self {
        if min_distance.is_finite() {
            self.min_distance = min_distance.max(1e-4);
            if self.max_distance < self.min_distance {
                self.max_distance = self.min_distance;
            }
        }
        self
    }

    /// Sets the maximum attenuation clamp distance in meters.
    #[must_use]
    pub fn with_max_distance(mut self, max_distance: f32) -> Self {
        if max_distance.is_finite() {
            self.max_distance = max_distance.max(self.min_distance);
        }
        self
    }

    /// Sets both `min_distance` and `max_distance` in meters.
    #[must_use]
    pub fn with_distance_range(self, min_distance: f32, max_distance: f32) -> Self {
        self.with_min_distance(min_distance)
            .with_max_distance(max_distance)
    }

    /// Sets the distance attenuation rolloff factor (`>= 0.0`).
    #[must_use]
    pub fn with_rolloff(mut self, rolloff: f32) -> Self {
        if rolloff.is_finite() {
            self.rolloff = rolloff.max(0.0);
        }
        self
    }

    /// Sets the Doppler shift factor (`0.0` disables Doppler, `1.0` physical default).
    #[must_use]
    pub fn with_doppler_factor(mut self, doppler_factor: f32) -> Self {
        if doppler_factor.is_finite() {
            self.doppler_factor = doppler_factor.clamp(0.0, 8.0);
        }
        self
    }

    /// Sets the BVH raycast occlusion sensitivity in `0.0..=1.0`.
    #[must_use]
    pub fn with_occlusion_sensitivity(mut self, sensitivity: f32) -> Self {
        if sensitivity.is_finite() {
            self.occlusion_sensitivity = sensitivity.clamp(0.0, 1.0);
        }
        self
    }

    /// Sets the wet reverb send multiplier (`>= 0.0`).
    #[must_use]
    pub fn with_reverb_send(mut self, reverb_send: f32) -> Self {
        if reverb_send.is_finite() {
            self.reverb_send = reverb_send.clamp(0.0, 4.0);
        }
        self
    }

    /// Sets the initial [`PlaybackState`].
    #[must_use]
    pub const fn with_state(mut self, state: PlaybackState) -> Self {
        self.state = state;
        self
    }

    /// Attaches an optional visual [`NodeId`] whose subtree is excluded from self-occlusion.
    #[must_use]
    pub const fn with_ignore_node(mut self, node: Option<NodeId>) -> Self {
        self.ignore_node = node;
        self
    }
}
