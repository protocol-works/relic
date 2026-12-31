//! Feature scene `spatial-audio`: resonant architectural gallery showcasing `relic-audio`
//! 3D binaural ITD/ILD panning, Doppler pitch shift, BVH-raycasted acoustic wall occlusion against
//! a movable baffle wall, and `Cathedral` / `Tunnel` / `Hall` / `Room` stereo reverb zones.

mod stage;

use std::f32::consts::{FRAC_PI_2, TAU};

#[cfg(feature = "audio")]
use relic_audio::{
    AttenuationModel, AudioClip, AudioListener, AudioSource, AudioSourceId, AudioWorld,
    ReverbPreset, ReverbZone, ReverbZoneId,
};
#[cfg(not(feature = "audio"))]
use relic_core::Ray;
use relic_core::color::{hex_rgb, srgb_to_linear};
use relic_core::glam::{Quat, Vec3};
use relic_core::{
    Group, LineVertexData, Mesh, NodeId, Scene, SphereGeometry, StandardMaterial, TorusGeometry,
};

use super::{
    Control, ControlInput, FeatureInfo, FeatureScene, FeatureSsao, FeatureToneMapping, LightShafts,
    Readout,
};
use crate::perf::CameraPreset;
use stage::{
    BACKGROUND_HEX, build_gallery_stage, cathedral_zone_aabb, tunnel_zone_aabb,
    write_reverb_zone_vertices,
};

const EMITTER_COUNT: usize = 4;
const WALL_X_RANGE: (f32, f32) = (-4.2, 4.2);
const DEFAULT_WALL_X: f32 = -0.35;
const LISTENER_HEAD_Y: f32 = 1.32;
const LISTENER_Z: f32 = 2.65;

#[cfg(feature = "audio")]
const DEMO_SAMPLE_RATE: u32 = 24_000;
#[cfg(feature = "audio")]
const DEMO_BLOCK_FRAMES: usize = 400;

const REVERB_CHOICES: &[&str] = &["Cathedral", "Tunnel", "Hall", "Room"];

#[derive(Clone, Copy, Debug)]
struct EmitterSpec {
    name: &'static str,
    color_hex: u32,
    #[cfg(feature = "audio")]
    freq_hz: f32,
    #[cfg(feature = "audio")]
    period_secs: f32,
    radius_x: f32,
    radius_z: f32,
    base_y: f32,
    bob_amp: f32,
    phase0: f32,
    omega: f32,
}

const EMITTERS: [EmitterSpec; EMITTER_COUNT] = [
    EmitterSpec {
        name: "AmberChime",
        color_hex: 0xffb340,
        #[cfg(feature = "audio")]
        freq_hz: 220.0,
        #[cfg(feature = "audio")]
        period_secs: 0.42,
        radius_x: 3.85,
        radius_z: 2.75,
        base_y: 1.48,
        bob_amp: 0.22,
        phase0: 4.52,
        omega: 0.48,
    },
    EmitterSpec {
        name: "CyanPluck",
        color_hex: 0x2ae2ff,
        #[cfg(feature = "audio")]
        freq_hz: 329.63,
        #[cfg(feature = "audio")]
        period_secs: 0.34,
        radius_x: 4.35,
        radius_z: 2.55,
        base_y: 1.70,
        bob_amp: 0.26,
        phase0: 0.36,
        omega: 0.44,
    },
    EmitterSpec {
        name: "EmeraldBell",
        color_hex: 0x34f59a,
        #[cfg(feature = "audio")]
        freq_hz: 440.0,
        #[cfg(feature = "audio")]
        period_secs: 0.29,
        radius_x: 3.95,
        radius_z: 2.65,
        base_y: 1.38,
        bob_amp: 0.20,
        phase0: 2.78,
        omega: 0.52,
    },
    EmitterSpec {
        name: "CoralHarmonic",
        color_hex: 0xff5a7a,
        #[cfg(feature = "audio")]
        freq_hz: 523.25,
        #[cfg(feature = "audio")]
        period_secs: 0.37,
        radius_x: 2.45,
        radius_z: 2.50,
        base_y: 1.60,
        bob_amp: 0.18,
        phase0: 5.05,
        omega: -0.46,
    },
];

#[derive(Clone, Copy, Debug)]
struct EmitterNodes {
    orb_node: NodeId,
    halo_node: NodeId,
    #[cfg(feature = "audio")]
    source_id: AudioSourceId,
}

/// Interactive 3D spatial audio gallery showcasing binaural ITD/ILD panning, BVH-raycasted
/// acoustic baffle occlusion, and `Cathedral` / `Tunnel` / `Hall` / `Room` reverb volumes.
#[derive(Clone, Debug)]
pub struct SpatialAudioGallery {
    scene: Scene,
    baffle_group: Group,
    #[cfg(not(feature = "audio"))]
    baffle_core_node: NodeId,
    listener_group: Group,
    #[cfg(feature = "audio")]
    listener_head_node: NodeId,
    vu_left_node: NodeId,
    vu_right_node: NodeId,
    cathedral_wire_node: NodeId,
    tunnel_wire_node: NodeId,
    rays_node: NodeId,
    emitters: Vec<EmitterNodes>,
    #[cfg(feature = "audio")]
    audio: AudioWorld,
    #[cfg(feature = "audio")]
    cathedral_zone_id: ReverbZoneId,
    #[cfg(feature = "audio")]
    tunnel_zone_id: ReverbZoneId,
    #[cfg(feature = "audio")]
    pcm_scratch: Vec<f32>,
    wall_x: f32,
    orbit_emitters: bool,
    occlusion_raycasts: bool,
    preset_index: usize,
    sim_time: f32,
    left_rms: f32,
    right_rms: f32,
    mean_occlusion: f32,
    blocked_count: usize,
    min_cutoff_hz: f32,
    active_reverb_label: &'static str,
    reverb_wet: f32,
}

impl Default for SpatialAudioGallery {
    fn default() -> Self {
        Self::new()
    }
}

impl SpatialAudioGallery {
    /// Registry description of this scene.
    pub const INFO: FeatureInfo = FeatureInfo {
        id: "spatial-audio",
        title: "Spatial 3D Audio",
        summary: "Resonant architectural gallery driven by relic-audio: four orbiting harmonic \
                  emitters spatialized via Woodworth binaural ITD/ILD panning, live BVH-raycasted \
                  acoustic occlusion against a movable baffle wall, and Cathedral & Tunnel \
                  Schroeder/Moorer stereo reverb zones.",
        background_hex: BACKGROUND_HEX,
        home: CameraPreset {
            focus: Vec3::new(0.0, 1.48, -0.45),
            yaw: 0.30,
            pitch: 0.34,
            distance: 11.8,
            fov_y: 0.66,
        },
    };

    /// Builds the gallery, spatial emitters, reverb zones, and initial mixed telemetry frame.
    #[must_use]
    pub fn new() -> Self {
        let initial_lx = listener_x_for_preset(0);
        let built = build_gallery_stage(DEFAULT_WALL_X, initial_lx);
        let mut scene = built.scene;

        #[cfg(feature = "audio")]
        let mut audio = AudioWorld::new();
        #[cfg(feature = "audio")]
        let cathedral_zone_id = audio.add_reverb_zone(
            ReverbZone::aabb(cathedral_zone_aabb(), ReverbPreset::Cathedral).with_falloff(1.2),
        );
        #[cfg(feature = "audio")]
        let tunnel_zone_id = audio.add_reverb_zone(
            ReverbZone::aabb(tunnel_zone_aabb(), ReverbPreset::Tunnel).with_falloff(1.2),
        );

        let mut emitters = Vec::with_capacity(EMITTER_COUNT);
        for spec in EMITTERS {
            let (pos, vel) = emitter_kinematics(&spec, 0.0, true);
            let orb_mat = StandardMaterial::from_hex(spec.color_hex)
                .with_emissive(2.2)
                .with_metallic(0.20)
                .with_roughness(0.18);
            let halo_mat = StandardMaterial::from_hex(spec.color_hex)
                .with_emissive(1.4)
                .with_metallic(0.65)
                .with_roughness(0.22);

            let orb_node = scene.add(
                Mesh::new(SphereGeometry::new(0.26, 24), orb_mat)
                    .with_name(format!("{}Orb", spec.name))
                    .with_position(pos)
                    .with_pickable(false),
            );
            let halo_node = scene.add(
                Mesh::new(TorusGeometry::new(0.44, 0.026, 10, 36), halo_mat)
                    .with_name(format!("{}Halo", spec.name))
                    .with_position(pos)
                    .with_rotation(Quat::from_rotation_x(FRAC_PI_2))
                    .with_pickable(false),
            );

            #[cfg(feature = "audio")]
            let source_id = {
                let clip = AudioClip::chime_loop(spec.freq_hz, spec.period_secs, DEMO_SAMPLE_RATE);
                audio.add_source(
                    AudioSource::new(clip)
                        .with_position(pos)
                        .with_velocity(vel)
                        .with_looping(true)
                        .with_gain(0.85)
                        .with_attenuation(AttenuationModel::InverseDistance)
                        .with_distance_range(1.4, 28.0)
                        .with_rolloff(0.85)
                        .with_ignore_node(Some(orb_node)),
                )
            };
            #[cfg(not(feature = "audio"))]
            let _ = vel;

            emitters.push(EmitterNodes {
                orb_node,
                halo_node,
                #[cfg(feature = "audio")]
                source_id,
            });
        }

        let mut gallery = Self {
            scene,
            baffle_group: built.baffle_group,
            #[cfg(not(feature = "audio"))]
            baffle_core_node: built.baffle_core_node,
            listener_group: built.listener_group,
            #[cfg(feature = "audio")]
            listener_head_node: built.listener_head_node,
            vu_left_node: built.vu_left_node,
            vu_right_node: built.vu_right_node,
            cathedral_wire_node: built.cathedral_wire_node,
            tunnel_wire_node: built.tunnel_wire_node,
            rays_node: built.rays_node,
            emitters,
            #[cfg(feature = "audio")]
            audio,
            #[cfg(feature = "audio")]
            cathedral_zone_id,
            #[cfg(feature = "audio")]
            tunnel_zone_id,
            #[cfg(feature = "audio")]
            pcm_scratch: vec![0.0_f32; DEMO_BLOCK_FRAMES * 2],
            wall_x: DEFAULT_WALL_X,
            orbit_emitters: true,
            occlusion_raycasts: true,
            preset_index: 0,
            sim_time: 0.0,
            left_rms: 0.0,
            right_rms: 0.0,
            mean_occlusion: 0.0,
            blocked_count: 0,
            min_cutoff_hz: 20_000.0,
            active_reverb_label: "Cathedral",
            reverb_wet: 0.54,
        };
        // Prime initial occlusion & stereo audio block so frame 0 has live VU bars, ray lines, and telemetry.
        gallery.sync_world_and_mix(0.25);
        gallery
    }

    fn listener_world_head(&self) -> Vec3 {
        Vec3::new(
            listener_x_for_preset(self.preset_index),
            LISTENER_HEAD_Y,
            LISTENER_Z,
        )
    }

    fn sync_reverb_zone_highlights(&mut self) {
        let cath_active = self.preset_index == 0;
        let tun_active = self.preset_index == 1;
        if let Some(entry) = self.scene.lines_mut(self.cathedral_wire_node) {
            write_reverb_zone_vertices(
                &mut entry.vertices,
                cathedral_zone_aabb(),
                0xffbe44,
                if cath_active { 0.96 } else { 0.38 },
            );
            #[cfg(feature = "wide-lines")]
            {
                entry.emissive = if cath_active { 2.5 } else { 1.0 };
            }
        }
        if let Some(entry) = self.scene.lines_mut(self.tunnel_wire_node) {
            write_reverb_zone_vertices(
                &mut entry.vertices,
                tunnel_zone_aabb(),
                0x26dcff,
                if tun_active { 0.96 } else { 0.38 },
            );
            #[cfg(feature = "wide-lines")]
            {
                entry.emissive = if tun_active { 2.5 } else { 1.0 };
            }
        }
    }

    fn sync_world_and_mix(&mut self, dt: f32) {
        if let Some(tf) = self.scene.transform_mut(self.baffle_group) {
            tf.position.x = self.wall_x;
        }
        let lx = listener_x_for_preset(self.preset_index);
        if let Some(tf) = self.scene.transform_mut(self.listener_group) {
            tf.position.x = lx;
        }
        self.sync_reverb_zone_highlights();

        let listener_pos = self.listener_world_head();
        let mut positions = [Vec3::ZERO; EMITTER_COUNT];
        let mut velocities = [Vec3::ZERO; EMITTER_COUNT];

        for (i, spec) in EMITTERS.iter().enumerate() {
            let (pos, vel) = emitter_kinematics(spec, self.sim_time, self.orbit_emitters);
            positions[i] = pos;
            velocities[i] = vel;
            if let Some(em) = self.emitters.get(i) {
                if let Some(tf) = self.scene.transform_mut(em.orb_node) {
                    tf.position = pos;
                }
                if let Some(tf) = self.scene.transform_mut(em.halo_node) {
                    tf.position = pos;
                    let tilt = 0.25 * (self.sim_time * 1.4 + i as f32).sin();
                    tf.rotation = Quat::from_rotation_y(self.sim_time * 0.9 + i as f32)
                        * Quat::from_rotation_x(FRAC_PI_2 + tilt);
                }
            }
        }

        #[cfg(feature = "audio")]
        let ray_hits = self.step_audio_engine(listener_pos, &positions, &velocities, dt);

        #[cfg(not(feature = "audio"))]
        let ray_hits = self.step_fallback_rays(listener_pos, &positions, dt);

        // Update emitter orb & halo brightness/scale so occluded emitters visibly muffle behind the wall.
        for (i, &(occ, _)) in ray_hits.iter().enumerate() {
            let spec = EMITTERS[i];
            if let Some(em) = self.emitters.get(i) {
                let glow = 2.3 * (1.0 - 0.62 * occ);
                if let Some(mat) = self.scene.material_mut(em.orb_node) {
                    *mat = StandardMaterial::from_hex(spec.color_hex)
                        .with_emissive(glow)
                        .with_metallic(0.20)
                        .with_roughness(0.18 + 0.35 * occ);
                }
                let pulse = 1.0 + 0.14 * (1.0 - occ) * (self.sim_time * 5.0 + i as f32 * 1.5).sin();
                if let Some(tf) = self.scene.transform_mut(em.halo_node) {
                    tf.scale = Vec3::splat(pulse);
                }
            }
        }

        // Update live L/R stereo VU meter pillars flanking the listener rig.
        let vu_h_l = (0.14 + self.left_rms * 4.2).clamp(0.14, 1.55);
        let vu_h_r = (0.14 + self.right_rms * 4.2).clamp(0.14, 1.55);
        if let Some(tf) = self.scene.transform_mut(self.vu_left_node) {
            tf.scale = Vec3::new(1.0, vu_h_l, 1.0);
            tf.position.y = 0.12 + vu_h_l * 0.5;
        }
        if let Some(tf) = self.scene.transform_mut(self.vu_right_node) {
            tf.scale = Vec3::new(1.0, vu_h_r, 1.0);
            tf.position.y = 0.12 + vu_h_r * 0.5;
        }

        // Rebuild live Green (clear) / Red (occluded) raycast LineSegments.
        let _ = self
            .scene
            .set_visible(self.rays_node, self.occlusion_raycasts);
        if let Some(lines) = self.scene.lines_mut(self.rays_node) {
            write_occlusion_ray_segments(&mut lines.vertices, listener_pos, &positions, &ray_hits);
        }
    }

    #[cfg(feature = "audio")]
    fn step_audio_engine(
        &mut self,
        listener_pos: Vec3,
        positions: &[Vec3; EMITTER_COUNT],
        velocities: &[Vec3; EMITTER_COUNT],
        dt: f32,
    ) -> [(f32, Option<Vec3>); EMITTER_COUNT] {
        self.audio.set_listener(
            AudioListener::look_at(listener_pos, Vec3::new(0.0, 1.45, -1.5), Vec3::Y)
                .with_ignore_node(Some(self.listener_head_node)),
        );

        // Configure reverb zones vs explicit Hall / Room ambient preset override.
        match self.preset_index {
            0 => {
                if let Some(z) = self.audio.reverb_zone_mut(self.cathedral_zone_id) {
                    z.enabled = true;
                }
                if let Some(z) = self.audio.reverb_zone_mut(self.tunnel_zone_id) {
                    z.enabled = true;
                }
                self.audio.set_ambient_reverb(None);
            }
            1 => {
                if let Some(z) = self.audio.reverb_zone_mut(self.cathedral_zone_id) {
                    z.enabled = true;
                }
                if let Some(z) = self.audio.reverb_zone_mut(self.tunnel_zone_id) {
                    z.enabled = true;
                }
                self.audio.set_ambient_reverb(None);
            }
            2 => {
                if let Some(z) = self.audio.reverb_zone_mut(self.cathedral_zone_id) {
                    z.enabled = false;
                }
                if let Some(z) = self.audio.reverb_zone_mut(self.tunnel_zone_id) {
                    z.enabled = false;
                }
                self.audio
                    .set_ambient_reverb(Some((ReverbPreset::Hall, 1.0)));
            }
            _ => {
                if let Some(z) = self.audio.reverb_zone_mut(self.cathedral_zone_id) {
                    z.enabled = false;
                }
                if let Some(z) = self.audio.reverb_zone_mut(self.tunnel_zone_id) {
                    z.enabled = false;
                }
                self.audio
                    .set_ambient_reverb(Some((ReverbPreset::Room, 1.0)));
            }
        }

        let occ_sens = if self.occlusion_raycasts { 1.0 } else { 0.0 };
        for (i, em) in self.emitters.iter().enumerate() {
            if let Some(src) = self.audio.source_mut(em.source_id) {
                src.position = positions[i];
                src.velocity = velocities[i];
                src.occlusion_sensitivity = occ_sens;
            }
        }

        self.audio.update_occlusion_from_scene(&self.scene, dt);
        self.audio
            .mix_stereo(DEMO_SAMPLE_RATE, &mut self.pcm_scratch);

        let stats = self.audio.stats();
        self.left_rms = stats.left_rms;
        self.right_rms = stats.right_rms;
        self.active_reverb_label = stats
            .active_preset
            .map_or(REVERB_CHOICES[self.preset_index], ReverbPreset::label);
        self.reverb_wet = stats.reverb_wet;

        let mut ray_hits = [(0.0_f32, None); EMITTER_COUNT];
        let mut occ_sum = 0.0_f32;
        let mut blocked = 0_usize;
        let mut min_fc = 20_000.0_f32;

        for (i, em) in self.emitters.iter().enumerate() {
            if let Some(ray) = self.audio.source_occlusion_ray(em.source_id) {
                ray_hits[i] = (ray.smoothed_occlusion, ray.hit_point);
                occ_sum += ray.smoothed_occlusion;
                if ray.hit_point.is_some() {
                    blocked += 1;
                }
                min_fc = min_fc.min(ray.cutoff_hz);
            }
        }
        self.mean_occlusion = occ_sum / EMITTER_COUNT as f32;
        self.blocked_count = blocked;
        self.min_cutoff_hz = min_fc;
        ray_hits
    }

    #[cfg(not(feature = "audio"))]
    fn step_fallback_rays(
        &mut self,
        listener_pos: Vec3,
        positions: &[Vec3; EMITTER_COUNT],
        _dt: f32,
    ) -> [(f32, Option<Vec3>); EMITTER_COUNT] {
        let mut ray_hits = [(0.0_f32, None); EMITTER_COUNT];
        let mut blocked = 0_usize;
        for (i, &pos) in positions.iter().enumerate() {
            let delta = pos - listener_pos;
            let dist = delta.length();
            if self.occlusion_raycasts
                && dist > 1e-2
                && let Some(hit) = self
                    .scene
                    .pick_within(&Ray::new(listener_pos, delta / dist), dist - 1e-2)
                && hit.tag == self.baffle_core_node
            {
                ray_hits[i] = (0.88, Some(hit.point));
                blocked += 1;
            }
        }
        self.blocked_count = blocked;
        self.mean_occlusion = (blocked as f32 * 0.88) / EMITTER_COUNT as f32;
        self.min_cutoff_hz = if blocked > 0 { 615.0 } else { 20_000.0 };
        self.left_rms = 0.16;
        self.right_rms = 0.14;
        self.active_reverb_label = REVERB_CHOICES[self.preset_index];
        self.reverb_wet = match self.preset_index {
            0 => 0.54,
            1 => 0.46,
            2 => 0.36,
            _ => 0.24,
        };
        ray_hits
    }
}

const fn listener_x_for_preset(preset_index: usize) -> f32 {
    match preset_index {
        0 => -1.55, // Inside left-wing Cathedral volume
        1 => 1.55,  // Inside right-wing Tunnel volume
        _ => 0.0,   // Center aisle for Hall / Room presets
    }
}

fn emitter_kinematics(spec: &EmitterSpec, t: f32, orbiting: bool) -> (Vec3, Vec3) {
    let center_z = -1.25_f32;
    let angle = spec.phase0 + spec.omega * t;
    let (s, c) = angle.sin_cos();
    let bob_phase = t * 1.35 + spec.phase0 * 1.7;
    let pos = Vec3::new(
        c * spec.radius_x,
        spec.base_y + bob_phase.sin() * spec.bob_amp,
        center_z + s * spec.radius_z,
    );
    let vel = if orbiting {
        Vec3::new(
            -s * spec.radius_x * spec.omega,
            bob_phase.cos() * spec.bob_amp * 1.35,
            c * spec.radius_z * spec.omega,
        )
    } else {
        Vec3::ZERO
    };
    (pos, vel)
}

fn write_occlusion_ray_segments(
    dst: &mut Vec<LineVertexData>,
    listener_pos: Vec3,
    emitter_positions: &[Vec3; EMITTER_COUNT],
    hits: &[(f32, Option<Vec3>); EMITTER_COUNT],
) {
    let [gr, gg, gb] = srgb_to_linear(hex_rgb(0x26f582));
    let [rr, rg, rb] = srgb_to_linear(hex_rgb(0xff384e));
    let [ar, ag, ab] = srgb_to_linear(hex_rgb(0xff8442));

    let clear_start = [gr, gg, gb, 0.92];
    let clear_end = [gr, gg, gb, 0.98];
    let hit_beam = [rr, rg, rb, 0.98];
    let shadow_dash = [ar * 0.75, ag * 0.45, ab * 0.45, 0.55];

    dst.clear();
    for (i, &target_pos) in emitter_positions.iter().enumerate() {
        if let Some(hit_pt) = hits[i].1 {
            // Solid bright crimson beam from listener to exact BVH baffle impact point.
            dst.push(LineVertexData::new(listener_pos, hit_beam));
            dst.push(LineVertexData::new(hit_pt, hit_beam));

            // 3D cross reticle at the acoustic baffle impact point.
            let cross = 0.16_f32;
            for axis in [
                Vec3::new(cross, cross, 0.0),
                Vec3::new(-cross, cross, 0.0),
                Vec3::new(0.0, 0.0, cross * 0.8),
            ] {
                dst.push(LineVertexData::new(hit_pt - axis, hit_beam));
                dst.push(LineVertexData::new(hit_pt + axis, hit_beam));
            }

            // 4 dashed attenuated segments from wall impact point to the occluded orb behind it.
            let segs = 4_usize;
            for s in 0..segs {
                let u0 = (s as f32 + 0.15) / segs as f32;
                let u1 = (s as f32 + 0.72) / segs as f32;
                let p0 = hit_pt.lerp(target_pos, u0);
                let p1 = hit_pt.lerp(target_pos, u1);
                dst.push(LineVertexData::new(p0, shadow_dash));
                dst.push(LineVertexData::new(p1, shadow_dash));
            }
        } else {
            // Unoccluded emerald line-of-sight beam from listener directly to emitter orb.
            dst.push(LineVertexData::new(listener_pos, clear_start));
            dst.push(LineVertexData::new(target_pos, clear_end));
        }
    }
}

fn linear_to_db(rms: f32) -> f32 {
    20.0 * rms.max(1e-4).log10()
}

impl FeatureScene for SpatialAudioGallery {
    fn scene(&self) -> &Scene {
        &self.scene
    }

    fn step(&mut self, dt: f32) {
        if !self.orbit_emitters || !dt.is_finite() || dt <= 0.0 {
            return;
        }
        let clamped_dt = dt.min(0.1);
        self.sim_time = (self.sim_time + clamped_dt) % (TAU * 64.0);
        self.scene.time = self.sim_time;
        self.sync_world_and_mix(clamped_dt);
    }

    fn is_animating(&self) -> bool {
        self.orbit_emitters
    }

    fn controls(&self) -> Vec<Control> {
        vec![
            Control::slider(
                "move-wall",
                "Move Wall",
                self.wall_x,
                WALL_X_RANGE.0,
                WALL_X_RANGE.1,
            ),
            Control::toggle("orbit-emitters", "Orbit Emitters", self.orbit_emitters)
                .with_hint("Orbit the 4 harmonic emitter orbs around the gallery"),
            Control::toggle(
                "occlusion-raycasts",
                "Occlusion Raycasts",
                self.occlusion_raycasts,
            )
            .with_hint("BVH line-of-sight raycasts & acoustic wall low-pass"),
            Control::choice(
                "reverb-preset",
                "Reverb Preset",
                REVERB_CHOICES,
                self.preset_index,
            )
            .with_hint("Active acoustic reverb zone / Schroeder tank preset"),
        ]
    }

    fn apply(&mut self, control: &str, input: ControlInput<'_>) {
        match (control, input) {
            ("move-wall", ControlInput::Slider(v)) if v.is_finite() => {
                self.wall_x = v.clamp(WALL_X_RANGE.0, WALL_X_RANGE.1);
                self.sync_world_and_mix(0.08);
            }
            ("orbit-emitters", ControlInput::Toggle(on)) => {
                self.orbit_emitters = on;
                self.sync_world_and_mix(1.0 / 60.0);
            }
            ("occlusion-raycasts", ControlInput::Toggle(on)) => {
                self.occlusion_raycasts = on;
                self.sync_world_and_mix(0.12);
            }
            ("reverb-preset", ControlInput::Choice(idx)) if idx < REVERB_CHOICES.len() => {
                self.preset_index = idx;
                self.sync_world_and_mix(0.08);
            }
            _ => {}
        }
    }

    fn readouts(&self) -> Vec<Readout> {
        vec![
            Readout::new(
                "Left RMS",
                format!(
                    "{:.3} ({:.1} dB)",
                    self.left_rms,
                    linear_to_db(self.left_rms)
                ),
            ),
            Readout::new(
                "Right RMS",
                format!(
                    "{:.3} ({:.1} dB)",
                    self.right_rms,
                    linear_to_db(self.right_rms)
                ),
            ),
            Readout::new(
                "Occlusion",
                format!(
                    "{:.0}% ({}/{EMITTER_COUNT} blocked)",
                    self.mean_occlusion * 100.0,
                    self.blocked_count
                ),
            ),
            Readout::new("Min LPF Cutoff", format!("{:.0} Hz", self.min_cutoff_hz)),
            Readout::new(
                "Reverb Zone",
                format!(
                    "{} ({:.0}% wet)",
                    self.active_reverb_label,
                    self.reverb_wet * 100.0
                ),
            ),
        ]
    }

    fn light_shafts(&self) -> Option<LightShafts> {
        Some(LightShafts {
            intensity: 0.24,
            density: 0.04,
            max_distance: 22.0,
            anisotropy: 0.45,
            bounds: None,
        })
    }

    fn tone_mapping(&self) -> Option<FeatureToneMapping> {
        Some(FeatureToneMapping::AgX)
    }

    fn ssao(&self) -> Option<FeatureSsao> {
        Some(FeatureSsao {
            enabled: true,
            radius: 0.52,
            intensity: 1.05,
            bent_normals: true,
            specular_occlusion: 0.65,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::feature::FeatureId;

    #[test]
    fn spatial_audio_gallery_is_registered_deterministic_and_responds_to_baffle_wall() {
        assert!(FeatureId::parse("spatial-audio").is_some());

        let mut a = SpatialAudioGallery::new();
        let mut b = SpatialAudioGallery::new();
        for _ in 0..30 {
            a.step(1.0 / 60.0);
            b.step(1.0 / 60.0);
        }
        assert_eq!(a.left_rms.to_bits(), b.left_rms.to_bits());
        assert_eq!(a.right_rms.to_bits(), b.right_rms.to_bits());
        assert_eq!(a.mean_occlusion.to_bits(), b.mean_occlusion.to_bits());

        // Sliding the acoustic baffle wall far to the right clears rear-left emitters, while
        // centering it (-0.55) blocks the rear emitters directly behind the wall.
        let mut probe = SpatialAudioGallery::new();
        probe.apply("move-wall", ControlInput::Slider(WALL_X_RANGE.1));
        for _ in 0..8 {
            probe.sync_world_and_mix(0.05);
        }
        let far_blocked = probe.blocked_count;
        probe.apply("move-wall", ControlInput::Slider(-0.55));
        for _ in 0..8 {
            probe.sync_world_and_mix(0.05);
        }
        assert!(
            probe.blocked_count > far_blocked,
            "centering baffle wall must occlude rear emitters (center={}, far={far_blocked})",
            probe.blocked_count
        );

        // Switching reverb preset updates active reverb zone readout.
        a.apply("reverb-preset", ControlInput::Choice(1));
        assert_eq!(a.active_reverb_label, "Tunnel");
        a.apply("reverb-preset", ControlInput::Choice(2));
        assert_eq!(a.active_reverb_label, "Hall");

        // Disabling Orbit Emitters rests at 0% animation churn.
        a.apply("orbit-emitters", ControlInput::Toggle(false));
        assert!(!a.is_animating());
    }
}
