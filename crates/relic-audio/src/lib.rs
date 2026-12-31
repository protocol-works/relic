//! # relic-audio
//!
//! Deterministic, GPU-, UI-, and OS-free 3D spatial audio engine for Relic.
//!
//! `relic-audio` depends solely on [`glam`] and [`relic_core`] with `#![forbid(unsafe_code)]`,
//! synthesizing bit-identical interleaved stereo `f32` PCM across desktop, headless CI, and
//! `wasm32`:
//!
//! - [`AudioClip`] — shared mono `f32` PCM sample buffers with 4-point cubic Hermite fractional
//!   resampling and deterministic procedural generators (`sine_tone`, `harmonic_tone`,
//!   `white_noise`, `tone_burst`, `chime_loop`, `unit_impulse`).
//! - [`AudioListener`] — 3D listener pose (position, orthonormal `forward`/`up` basis) and world
//!   velocity for Doppler pitch shifting.
//! - [`AudioSource`] & [`AudioSourceId`] — 3D emitter with [`AttenuationModel`]
//!   (`InverseDistance`, `Linear`, `Exponential`, `None`), `min_distance` / `max_distance` /
//!   `rolloff`, `doppler_factor`, `occlusion_sensitivity`, and [`PlaybackState`].
//! - **Binaural ITD + ILD** — Woodworth spherical-head interaural time delay (up to `~0.65 ms` via
//!   sub-sample 4-point Lagrange fractional-delay lines) combined with azimuth/elevation panning
//!   and a far-ear head-shadow low-pass filter.
//! - **BVH acoustic occlusion** — [`AudioWorld::update_occlusion_from_scene`] casts rays through
//!   [`relic_core::Scene::pick_within`] (accelerated by Relic's SAH [`relic_core::Bvh`]) and
//!   exponentially smooths per-source gain and 2-pole low-pass cutoff frequency without zipper
//!   noise.
//! - **Acoustic reverb zones** — [`ReverbZone`] (`Aabb` or `Sphere`) with [`ReverbPreset`]
//!   (`Room`, `Hall`, `Cathedral`, `Tunnel`) driving a pre-allocated Moorer/Schroeder stereo
//!   feedback reverb with smooth wet/dry zone crossfading.
//! - **Zero-allocation mixer** — [`AudioWorld::mix_stereo`] mixes active emitters and stereo
//!   reverb into `&mut [f32]` with zero heap allocations.

#![forbid(unsafe_code)]
#![warn(missing_docs)]
#![warn(clippy::expect_used, clippy::panic)]

mod binaural;
mod clip;
mod listener;
mod reverb;
mod source;
mod world;

pub use binaural::{DEFAULT_SPEED_OF_SOUND, HEAD_RADIUS_METERS, MAX_ITD_SECONDS};
pub use clip::{AudioClip, DEFAULT_SAMPLE_RATE};
pub use listener::AudioListener;
pub use reverb::{ReverbParams, ReverbPreset, ReverbShape, ReverbZone, ReverbZoneId};
pub use source::{AttenuationModel, AudioSource, AudioSourceId, PlaybackState};
pub use world::{AudioMixStats, AudioWorld, OcclusionRay};
