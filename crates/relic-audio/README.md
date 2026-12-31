# relic-audio

Deterministic, GPU-, UI-, and OS-free 3D spatial audio engine for
[Relic](https://github.com/protocol-works/relic). Depends only on `glam` and `relic-core`, with
`#![forbid(unsafe_code)]`, so identical PCM stereo blocks render on desktop, headless CI, and
`wasm32` without FFI or audio-device coupling.

- **Clips & procedural generators (`AudioClip`):** shared mono `f32` PCM buffers with 4-point
  cubic Hermite resampling plus deterministic tone, harmonic, white-noise, pulse-burst, chime, and
  unit-impulse generators.
- **Spatial emitters & listener (`AudioListener`, `AudioSource`, `AttenuationModel`):**
  orthonormal listener basis + velocity, clamped `InverseDistance` / `Linear` / `Exponential` /
  `None` distance rolloff, and Galilean-consistent classical Doppler pitch shift.
- **Binaural ITD + ILD synthesis:** Woodworth spherical-head interaural time delay (up to
  `~0.65 ms` via 4-point cubic Lagrange fractional-delay lines) paired with azimuth/elevation
  interaural level differences and a head-shadow one-pole low-pass filter on the contralateral ear.
- **BVH-raycasted acoustic occlusion:** `AudioWorld::update_occlusion_from_scene` traces rays from
  the listener to active emitters through `Scene::pick_within` (backed by Relic's SAH `Bvh`),
  smoothly damping per-source occlusion gain and a cascaded 2-pole low-pass cutoff without zipper
  noise. A world mixed on the audio thread, away from its scene, takes the same from
  `AudioWorld::trace_occlusion` and `AudioWorld::set_source_occlusion`.
- **Acoustic reverb zones (`ReverbZone`, `ReverbShape`, `ReverbPreset`):** `Aabb` and `Sphere`
  spatial reverb volumes (`Room`, `Hall`, `Cathedral`, `Tunnel`) driving a pre-allocated
  8-comb / 4-allpass Moorer/Schroeder stereo feedback reverb with smooth wet/dry crossfading.
- **Zero-allocation block mixer:** `AudioWorld::mix_stereo` mixes active sources and stereo reverb
  into interleaved `f32` frames in fixed 64-frame micro-blocks with zero heap allocations.

Licensed under MIT OR Apache-2.0.
