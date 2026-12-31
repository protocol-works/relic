//! Top-level [`AudioWorld`] coordinator: emitter & reverb-zone arenas, BVH-raycasted scene
//! occlusion updates, and the zero-allocation [`AudioWorld::mix_stereo`] block mixer.

use glam::Vec3;
use relic_core::{NodeId, Ray, Scene};

use crate::binaural::{
    DEFAULT_SPEED_OF_SOUND, SourceDspState, evaluate_spatial_targets, occlusion_cutoff_hz,
};
use crate::listener::AudioListener;
use crate::reverb::{ReverbParams, ReverbPreset, ReverbZone, ReverbZoneId, StereoReverbEngine};
use crate::source::{AudioSource, AudioSourceId, PlaybackState};

/// Fixed micro-block size in stereo frames (`64` frames = `1.33 ms` at `48 kHz`).
/// Keeps stack scratch buffers tiny (`256` bytes each) and guarantees zero heap allocations inside
/// [`AudioWorld::mix_stereo`].
const MIX_CHUNK_FRAMES: usize = 64;

/// Maximum raycast hops traced along a listener-to-source segment to skip ignored listener/emitter
/// subtrees and detect multi-wall acoustic occlusion.
const MAX_OCCLUSION_HOPS: usize = 4;

/// Telemetry snapshot from the most recent [`AudioWorld::mix_stereo`] block (and live reverb-zone
/// evaluation).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AudioMixStats {
    /// Root-mean-square amplitude of the mixed left channel over the last block.
    pub left_rms: f32,
    /// Root-mean-square amplitude of the mixed right channel over the last block.
    pub right_rms: f32,
    /// Peak absolute sample amplitude on the left channel over the last block.
    pub left_peak: f32,
    /// Peak absolute sample amplitude on the right channel over the last block.
    pub right_peak: f32,
    /// Number of sources that were playing during the last block.
    pub active_sources: usize,
    /// Dominant [`ReverbZoneId`] influencing the listener, if inside any zone's influence radius.
    pub active_zone: Option<ReverbZoneId>,
    /// Dominant [`ReverbPreset`] currently applied to the stereo reverb bus, if any.
    pub active_preset: Option<ReverbPreset>,
    /// Effective blended wet reverb level (`0.0..=2.0`) at the listener position.
    pub reverb_wet: f32,
}

/// Diagnostic line-of-sight raycast result for one active [`AudioSource`] from the most recent
/// [`AudioWorld::update_occlusion_from_scene`] call.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OcclusionRay {
    /// Emitter handle.
    pub source_id: AudioSourceId,
    /// Listener ray origin in world space.
    pub listener_pos: Vec3,
    /// Emitter target position in world space.
    pub source_pos: Vec3,
    /// First occluding scene surface hit point along the ray, or `None` when line-of-sight is clear.
    pub hit_point: Option<Vec3>,
    /// Instantaneous raycasted target occlusion (`0.0..=1.0`).
    pub target_occlusion: f32,
    /// Exponentially smoothed occlusion (`0.0..=1.0`) currently driving the source's gain and LPF.
    pub smoothed_occlusion: f32,
    /// Current smoothed acoustic low-pass cutoff frequency in Hz.
    pub cutoff_hz: f32,
}

#[derive(Clone, Debug)]
struct SourceEntry {
    generation: u32,
    occupied: bool,
    source: AudioSource,
    dsp: SourceDspState,
}

#[derive(Clone, Copy, Debug)]
struct ZoneEntry {
    generation: u32,
    occupied: bool,
    zone: ReverbZone,
}

/// Deterministic, zero-OS-dependency 3D spatial audio world, BVH occlusion solver, reverb-zone
/// blender, and zero-allocation stereo block mixer.
#[derive(Clone, Debug)]
pub struct AudioWorld {
    listener: AudioListener,
    sources: Vec<SourceEntry>,
    zones: Vec<ZoneEntry>,
    reverb: StereoReverbEngine,
    speed_of_sound: f32,
    master_gain: f32,
    occlusion_smoothing_tau: f32,
    ambient_reverb: Option<(ReverbPreset, f32)>,
    last_stats: AudioMixStats,
}

impl Default for AudioWorld {
    fn default() -> Self {
        Self::new()
    }
}

impl AudioWorld {
    /// Creates an empty [`AudioWorld`] with pre-allocated stereo reverb buffers.
    #[must_use]
    pub fn new() -> Self {
        Self {
            listener: AudioListener::new(),
            sources: Vec::with_capacity(16),
            zones: Vec::with_capacity(8),
            reverb: StereoReverbEngine::new(),
            speed_of_sound: DEFAULT_SPEED_OF_SOUND,
            master_gain: 1.0,
            occlusion_smoothing_tau: 0.025,
            ambient_reverb: None,
            last_stats: AudioMixStats::default(),
        }
    }

    /// Current 3D [`AudioListener`].
    #[inline]
    #[must_use]
    pub const fn listener(&self) -> &AudioListener {
        &self.listener
    }

    /// Mutable reference to the 3D [`AudioListener`].
    #[inline]
    pub fn listener_mut(&mut self) -> &mut AudioListener {
        &mut self.listener
    }

    /// Replaces the 3D [`AudioListener`].
    pub fn set_listener(&mut self, listener: AudioListener) {
        self.listener = listener;
    }

    /// Master linear output gain (`>= 0.0`, default `1.0`).
    #[inline]
    #[must_use]
    pub const fn master_gain(&self) -> f32 {
        self.master_gain
    }

    /// Sets the master linear output gain (`>= 0.0`).
    pub fn set_master_gain(&mut self, gain: f32) {
        if gain.is_finite() {
            self.master_gain = gain.max(0.0);
        }
    }

    /// Speed of sound in meters per second (default `343.0`).
    #[inline]
    #[must_use]
    pub const fn speed_of_sound(&self) -> f32 {
        self.speed_of_sound
    }

    /// Sets the speed of sound in meters per second (`>= 10.0`).
    pub fn set_speed_of_sound(&mut self, speed_mps: f32) {
        if speed_mps.is_finite() {
            self.speed_of_sound = speed_mps.max(10.0);
        }
    }

    /// Sets the exponential time constant `tau_secs` (`>= 0.0`) used by
    /// [`Self::update_occlusion_from_scene`] when smoothing occlusion changes (`0.0` snaps
    /// instantaneously at the scene step while still ramping smoothly across the audio block).
    pub fn set_occlusion_smoothing_tau(&mut self, tau_secs: f32) {
        if tau_secs.is_finite() {
            self.occlusion_smoothing_tau = tau_secs.max(0.0);
        }
    }

    /// Sets an optional global fallback `(ReverbPreset, wet_scale)` active when the listener lies
    /// outside every [`ReverbZone`].
    pub fn set_ambient_reverb(&mut self, ambient: Option<(ReverbPreset, f32)>) {
        self.ambient_reverb = ambient.map(|(p, g)| {
            let safe_g = if g.is_finite() {
                g.clamp(0.0, 4.0)
            } else {
                1.0
            };
            (p, safe_g)
        });
    }

    /// Telemetry from the most recent [`Self::mix_stereo`] call.
    #[inline]
    #[must_use]
    pub const fn stats(&self) -> AudioMixStats {
        self.last_stats
    }

    /// Resets all internal reverb tanks, delay lines, and playheads (useful for deterministic
    /// replay / scene reset).
    pub fn reset_dsp(&mut self) {
        self.reverb.clear();
        for slot in &mut self.sources {
            if slot.occupied {
                slot.dsp.reset();
            }
        }
        self.last_stats = AudioMixStats::default();
    }

    /// Registers a spatial [`AudioSource`] and returns its generational [`AudioSourceId`].
    pub fn add_source(&mut self, source: AudioSource) -> AudioSourceId {
        for (idx, slot) in self.sources.iter_mut().enumerate() {
            if !slot.occupied {
                slot.occupied = true;
                slot.source = source;
                slot.dsp = SourceDspState::new();
                return AudioSourceId {
                    index: idx as u32,
                    generation: slot.generation,
                };
            }
        }
        let index = self.sources.len() as u32;
        self.sources.push(SourceEntry {
            generation: 0,
            occupied: true,
            source,
            dsp: SourceDspState::new(),
        });
        AudioSourceId {
            index,
            generation: 0,
        }
    }

    /// Removes the source at `id`, invalidating stale handles. Returns `false` if `id` was unknown.
    pub fn remove_source(&mut self, id: AudioSourceId) -> bool {
        let Some(slot) = self.sources.get_mut(id.index()) else {
            return false;
        };
        if !slot.occupied || slot.generation != id.generation {
            return false;
        }
        slot.occupied = false;
        slot.generation = slot.generation.wrapping_add(1);
        slot.dsp.reset();
        true
    }

    /// Immutable access to the [`AudioSource`] at `id`.
    #[must_use]
    pub fn source(&self, id: AudioSourceId) -> Option<&AudioSource> {
        let slot = self.sources.get(id.index())?;
        (slot.occupied && slot.generation == id.generation).then_some(&slot.source)
    }

    /// Mutable access to the [`AudioSource`] at `id`.
    pub fn source_mut(&mut self, id: AudioSourceId) -> Option<&mut AudioSource> {
        let slot = self.sources.get_mut(id.index())?;
        (slot.occupied && slot.generation == id.generation).then_some(&mut slot.source)
    }

    /// Current exponentially smoothed occlusion factor (`0.0..=1.0`) for `id`.
    #[must_use]
    pub fn source_occlusion(&self, id: AudioSourceId) -> Option<f32> {
        let slot = self.sources.get(id.index())?;
        (slot.occupied && slot.generation == id.generation).then_some(slot.dsp.smoothed_occlusion)
    }

    /// Current smoothed acoustic low-pass cutoff frequency in Hz for `id`.
    #[must_use]
    pub fn source_cutoff_hz(&self, id: AudioSourceId) -> Option<f32> {
        self.source_occlusion(id).map(occlusion_cutoff_hz)
    }

    /// Most recent Doppler pitch multiplier evaluated for `id`.
    #[must_use]
    pub fn source_doppler_pitch(&self, id: AudioSourceId) -> Option<f32> {
        let slot = self.sources.get(id.index())?;
        (slot.occupied && slot.generation == id.generation).then_some(slot.dsp.last_doppler_ratio)
    }

    /// Diagnostic line-of-sight occlusion ray state for `id` from the last
    /// [`Self::update_occlusion_from_scene`] call.
    #[must_use]
    pub fn source_occlusion_ray(&self, id: AudioSourceId) -> Option<OcclusionRay> {
        let slot = self.sources.get(id.index())?;
        if !slot.occupied || slot.generation != id.generation {
            return None;
        }
        Some(OcclusionRay {
            source_id: id,
            listener_pos: self.listener.position,
            source_pos: slot.source.position,
            hit_point: slot.dsp.last_occluder_point,
            target_occlusion: slot.dsp.target_occlusion,
            smoothed_occlusion: slot.dsp.smoothed_occlusion,
            cutoff_hz: occlusion_cutoff_hz(slot.dsp.smoothed_occlusion),
        })
    }

    /// Registers an acoustic [`ReverbZone`] and returns its generational [`ReverbZoneId`].
    pub fn add_reverb_zone(&mut self, zone: ReverbZone) -> ReverbZoneId {
        for (idx, slot) in self.zones.iter_mut().enumerate() {
            if !slot.occupied {
                slot.occupied = true;
                slot.zone = zone;
                return ReverbZoneId {
                    index: idx as u32,
                    generation: slot.generation,
                };
            }
        }
        let index = self.zones.len() as u32;
        self.zones.push(ZoneEntry {
            generation: 0,
            occupied: true,
            zone,
        });
        ReverbZoneId {
            index,
            generation: 0,
        }
    }

    /// Removes the reverb zone at `id`. Returns `false` if `id` was unknown.
    pub fn remove_reverb_zone(&mut self, id: ReverbZoneId) -> bool {
        let Some(slot) = self.zones.get_mut(id.index()) else {
            return false;
        };
        if !slot.occupied || slot.generation != id.generation {
            return false;
        }
        slot.occupied = false;
        slot.generation = slot.generation.wrapping_add(1);
        true
    }

    /// Immutable access to the [`ReverbZone`] at `id`.
    #[must_use]
    pub fn reverb_zone(&self, id: ReverbZoneId) -> Option<&ReverbZone> {
        let slot = self.zones.get(id.index())?;
        (slot.occupied && slot.generation == id.generation).then_some(&slot.zone)
    }

    /// Mutable access to the [`ReverbZone`] at `id`.
    pub fn reverb_zone_mut(&mut self, id: ReverbZoneId) -> Option<&mut ReverbZone> {
        let slot = self.zones.get_mut(id.index())?;
        (slot.occupied && slot.generation == id.generation).then_some(&mut slot.zone)
    }

    /// Raycasts from the [`AudioListener`] toward every active [`AudioSource`] through `scene`
    /// (using [`Scene::pick_within`] backed by Relic's TLAS & SAH [`relic_core::Bvh`]) and
    /// smoothly damps per-source occlusion gain and low-pass cutoff over `dt` seconds.
    pub fn update_occlusion_from_scene(&mut self, scene: &Scene, dt: f32) {
        let alpha = self.occlusion_alpha(dt);

        let listener_pos = self.listener.position;
        let listener_ignore = self.listener.ignore_node;

        for slot in &mut self.sources {
            if !slot.occupied || slot.source.state == PlaybackState::Stopped {
                continue;
            }
            let sensitivity = slot.source.occlusion_sensitivity.clamp(0.0, 1.0);
            let (raw_occ, first_hit) = if sensitivity <= 1e-6 {
                (0.0, None)
            } else {
                trace_acoustic_occlusion(
                    scene,
                    listener_pos,
                    slot.source.position,
                    listener_ignore,
                    slot.source.ignore_node,
                )
            };

            apply_occlusion(slot, raw_occ, first_hit, alpha);
        }
    }

    /// Occlusion (`0.0` in the clear, `1.0` behind several walls) between `listener` and `source`
    /// in `scene`: what [`Self::update_occlusion_from_scene`] traces for a source without an
    /// [`AudioSource::ignore_node`].
    ///
    /// For a world that is mixed on the audio thread while its scene stays on another: trace there
    /// and hand the result to [`Self::set_source_occlusion`].
    #[must_use]
    pub fn trace_occlusion(scene: &Scene, listener: Vec3, source: Vec3) -> f32 {
        trace_acoustic_occlusion(scene, listener, source, None, None).0
    }

    /// Moves the occlusion of `id` towards `occlusion` (`0.0..=1.0`, scaled by the source's
    /// sensitivity) over `dt` seconds, with the smoothing of
    /// [`Self::update_occlusion_from_scene`], for occlusion found outside this world.
    ///
    /// Returns `false` when `id` is unknown or `occlusion` is not finite. Never allocates.
    pub fn set_source_occlusion(&mut self, id: AudioSourceId, occlusion: f32, dt: f32) -> bool {
        let alpha = self.occlusion_alpha(dt);
        let Some(slot) = self.sources.get_mut(id.index()) else {
            return false;
        };
        if !slot.occupied || slot.generation != id.generation || !occlusion.is_finite() {
            return false;
        }
        apply_occlusion(slot, occlusion, None, alpha);
        true
    }

    /// Share of the way to its target that occlusion moves in `dt` seconds.
    fn occlusion_alpha(&self, dt: f32) -> f32 {
        if self.occlusion_smoothing_tau <= 1e-6 {
            1.0
        } else if dt.is_finite() && dt > 0.0 {
            (1.0 - (-dt / self.occlusion_smoothing_tau).exp()).clamp(0.0, 1.0)
        } else {
            0.0
        }
    }

    /// Evaluates the blended [`ReverbParams`], dominant [`ReverbZoneId`], and dominant
    /// [`ReverbPreset`] at the listener's current position without allocating.
    #[must_use]
    pub fn evaluate_listener_reverb(
        &self,
    ) -> (ReverbParams, Option<ReverbZoneId>, Option<ReverbPreset>) {
        let pos = self.listener.position;
        let mut weight_sum = 0.0_f32;
        let mut fb_acc = 0.0_f32;
        let mut damp_acc = 0.0_f32;
        let mut wet_acc = 0.0_f32;
        let mut pd_acc = 0.0_f32;
        let mut width_acc = 0.0_f32;

        let mut best_zone: Option<(i32, f32, ReverbZoneId, ReverbPreset)> = None;

        for (idx, slot) in self.zones.iter().enumerate() {
            if !slot.occupied || !slot.zone.enabled {
                continue;
            }
            let w = slot.zone.influence_at(pos);
            if w <= 1e-5 {
                continue;
            }
            let p = slot.zone.preset.params();
            let zone_wet = p.wet_level * slot.zone.wet_gain.max(0.0) * w;
            // Weight tank character by spatial influence (boosted cleanly for higher priority).
            let prio_scale = if slot.zone.priority > 0 {
                1.0 + slot.zone.priority.min(16) as f32
            } else {
                1.0
            };
            let blend_w = w * prio_scale;
            weight_sum += blend_w;
            fb_acc += p.feedback * blend_w;
            damp_acc += p.hf_damping * blend_w;
            pd_acc += p.pre_delay_ms * blend_w;
            width_acc += p.stereo_width * blend_w;
            wet_acc = wet_acc.max(zone_wet);

            let zid = ReverbZoneId {
                index: idx as u32,
                generation: slot.generation,
            };
            let is_better = best_zone.is_none_or(|(bp, bw, _, _)| {
                slot.zone.priority > bp || (slot.zone.priority == bp && w > bw)
            });
            if is_better {
                best_zone = Some((slot.zone.priority, w, zid, slot.zone.preset));
            }
        }

        if weight_sum > 1e-5 {
            let inv = 1.0 / weight_sum;
            let mut params = ReverbParams {
                feedback: fb_acc * inv,
                hf_damping: damp_acc * inv,
                wet_level: wet_acc,
                pre_delay_ms: pd_acc * inv,
                stereo_width: width_acc * inv,
            };
            if let Some((amb_preset, amb_scale)) = self.ambient_reverb {
                let amb = amb_preset.params();
                let zone_cover = weight_sum.clamp(0.0, 1.0);
                let amb_w = 1.0 - zone_cover;
                params.feedback = params.feedback * zone_cover + amb.feedback * amb_w;
                params.hf_damping = params.hf_damping * zone_cover + amb.hf_damping * amb_w;
                params.pre_delay_ms = params.pre_delay_ms * zone_cover + amb.pre_delay_ms * amb_w;
                params.stereo_width = params.stereo_width * zone_cover + amb.stereo_width * amb_w;
                params.wet_level = params.wet_level.max(amb.wet_level * amb_scale * amb_w);
            }
            let dom_id = best_zone.map(|(_, _, id, _)| id);
            let dom_preset = best_zone.map(|(_, _, _, pr)| pr);
            return (params, dom_id, dom_preset);
        }

        if let Some((amb_preset, amb_scale)) = self.ambient_reverb {
            let mut p = amb_preset.params();
            p.wet_level *= amb_scale;
            return (p, None, Some(amb_preset));
        }

        (
            ReverbParams {
                feedback: 0.72,
                hf_damping: 0.45,
                wet_level: 0.0,
                pre_delay_ms: 10.0,
                stereo_width: 0.85,
            },
            None,
            None,
        )
    }

    /// Mixes all active spatial sources and acoustic reverb zones into `out_interleaved`
    /// (`[L0, R0, L1, R1, ...]`) at `sample_rate` Hz with **zero heap allocations**.
    pub fn mix_stereo(&mut self, sample_rate: u32, out_interleaved: &mut [f32]) {
        out_interleaved.fill(0.0);
        let total_frames = out_interleaved.len() / 2;
        let (reverb_params, active_zone, active_preset) = self.evaluate_listener_reverb();

        if total_frames == 0 || sample_rate == 0 {
            self.last_stats = AudioMixStats {
                active_zone,
                active_preset,
                reverb_wet: reverb_params.wet_level,
                ..AudioMixStats::default()
            };
            return;
        }

        let active_sources = self
            .sources
            .iter()
            .filter(|s| s.occupied && s.source.state == PlaybackState::Playing)
            .count();

        let mut dry_l = [0.0_f32; MIX_CHUNK_FRAMES];
        let mut dry_r = [0.0_f32; MIX_CHUNK_FRAMES];
        let mut reverb_in = [0.0_f32; MIX_CHUNK_FRAMES];
        let mut wet_l = [0.0_f32; MIX_CHUNK_FRAMES];
        let mut wet_r = [0.0_f32; MIX_CHUNK_FRAMES];

        let mut sum_sq_l = 0.0_f64;
        let mut sum_sq_r = 0.0_f64;
        let mut peak_l = 0.0_f32;
        let mut peak_r = 0.0_f32;

        let mut frame_offset = 0;
        while frame_offset < total_frames {
            let chunk = (total_frames - frame_offset).min(MIX_CHUNK_FRAMES);
            dry_l[..chunk].fill(0.0);
            dry_r[..chunk].fill(0.0);
            reverb_in[..chunk].fill(0.0);

            for slot in &mut self.sources {
                if !slot.occupied || slot.source.state != PlaybackState::Playing {
                    continue;
                }
                let targets = evaluate_spatial_targets(
                    &slot.source,
                    &self.listener,
                    slot.dsp.smoothed_occlusion,
                    self.speed_of_sound,
                    sample_rate,
                );
                slot.dsp.mix_chunk(
                    &mut slot.source,
                    &targets,
                    &mut dry_l[..chunk],
                    &mut dry_r[..chunk],
                    &mut reverb_in[..chunk],
                );
            }

            self.reverb.process(
                sample_rate,
                reverb_params,
                &reverb_in[..chunk],
                &mut wet_l[..chunk],
                &mut wet_r[..chunk],
            );

            let master = self.master_gain;
            for i in 0..chunk {
                let l = (dry_l[i] + wet_l[i]) * master;
                let r = (dry_r[i] + wet_r[i]) * master;
                let out_idx = (frame_offset + i) * 2;
                out_interleaved[out_idx] = l;
                out_interleaved[out_idx + 1] = r;
                sum_sq_l += f64::from(l) * f64::from(l);
                sum_sq_r += f64::from(r) * f64::from(r);
                peak_l = peak_l.max(l.abs());
                peak_r = peak_r.max(r.abs());
            }

            frame_offset += chunk;
        }

        let inv_frames = 1.0 / total_frames as f64;
        self.last_stats = AudioMixStats {
            left_rms: (sum_sq_l * inv_frames).sqrt() as f32,
            right_rms: (sum_sq_r * inv_frames).sqrt() as f32,
            left_peak: peak_l,
            right_peak: peak_r,
            active_sources,
            active_zone,
            active_preset,
            reverb_wet: reverb_params.wet_level,
        };
    }
}

/// Moves the smoothed occlusion of `slot` by `alpha` towards `raw` scaled by its sensitivity.
fn apply_occlusion(slot: &mut SourceEntry, raw: f32, hit: Option<Vec3>, alpha: f32) {
    let sensitivity = slot.source.occlusion_sensitivity.clamp(0.0, 1.0);
    let target = (raw * sensitivity).clamp(0.0, 1.0);
    let dsp = &mut slot.dsp;
    dsp.target_occlusion = target;
    dsp.last_occluder_point = hit;
    dsp.smoothed_occlusion += alpha * (target - dsp.smoothed_occlusion);
    dsp.smoothed_occlusion = dsp.smoothed_occlusion.clamp(0.0, 1.0);
}

/// Casts up to [`MAX_OCCLUSION_HOPS`] segments from `listener_pos` to `source_pos` via
/// [`Scene::pick_within`], skipping ignored listener/emitter subtrees and counting occluding
/// walls.
fn trace_acoustic_occlusion(
    scene: &Scene,
    listener_pos: Vec3,
    source_pos: Vec3,
    listener_ignore: Option<NodeId>,
    source_ignore: Option<NodeId>,
) -> (f32, Option<Vec3>) {
    let to_source = source_pos - listener_pos;
    let total_dist = to_source.length();
    if !total_dist.is_finite() || total_dist <= 4e-3 {
        return (0.0, None);
    }
    let dir = to_source / total_dist;
    let mut traveled = 1e-3_f32;
    let end_dist = total_dist - 1e-3;
    let mut occluders = 0_u32;
    let mut first_hit_pt: Option<Vec3> = None;
    let mut last_occluder_node: Option<NodeId> = None;

    for _ in 0..MAX_OCCLUSION_HOPS {
        let remaining = end_dist - traveled;
        if remaining <= 1e-3 {
            break;
        }
        let ray = Ray::new(listener_pos + dir * traveled, dir);
        let Some(hit) = scene.pick_within(&ray, remaining) else {
            break;
        };
        let ignored = listener_ignore.is_some_and(|root| is_in_subtree(scene, root, hit.tag))
            || source_ignore.is_some_and(|root| is_in_subtree(scene, root, hit.tag));
        if !ignored {
            if last_occluder_node != Some(hit.tag) {
                occluders += 1;
                last_occluder_node = Some(hit.tag);
            }
            if first_hit_pt.is_none() {
                first_hit_pt = Some(hit.point);
            }
            // Advance past this surface to detect distinct downstream walls.
            traveled += hit.distance.max(0.0) + 0.25;
        } else {
            traveled += hit.distance.max(0.0) + 2e-3;
        }
    }

    let raw_occ = match occluders {
        0 => 0.0,
        1 => 0.85,
        _ => 1.0,
    };
    (raw_occ, first_hit_pt)
}

fn is_in_subtree(scene: &Scene, root: NodeId, candidate: NodeId) -> bool {
    let graph = scene.graph();
    let mut cur = Some(candidate);
    let mut guard = 0_usize;
    while let Some(id) = cur {
        if id == root {
            return true;
        }
        if guard > 256 {
            break;
        }
        guard += 1;
        cur = graph.node(id).and_then(|n| n.parent);
    }
    false
}
