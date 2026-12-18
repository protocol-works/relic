//! Feature scene `audio-pulse`: cyber-occult audio visualizer chamber demonstrating opt-in
//! `--features audio-reactive` (`AudioSpectrum` 128-point Hann-windowed FFT + GPU `64 × 1`
//! spectrum texture & summary bands in custom WGSL `ShaderMaterial`), 64 instanced spectrum
//! equalizer pillars, glowing `wide-lines` waveform arcs, and bloom.

use std::f32::consts::{PI, TAU};

#[cfg(feature = "audio-reactive")]
use relic_core::AudioSpectrum;
use relic_core::color::{hex_rgb, srgb_to_linear};
use relic_core::glam::{Mat4, Quat, Vec3};
use relic_core::{
    AmbientLight, BoxGeometry, CylinderGeometry, DirectionalLight, Fog, HemisphereLight,
    InstancedMesh, LineSegments, LineVertexData, Mesh, NodeId, PlaneGeometry, PointLight, Scene,
    ShaderMaterial, StandardMaterial, TorusGeometry,
};

use super::{Control, ControlInput, FeatureInfo, FeatureScene, Readout};
use crate::perf::CameraPreset;

const BACKGROUND_HEX: u32 = 0x05060c;
const BIN_COUNT: usize = 64;
const PCM_SAMPLES: usize = 128;
const SYNTH_SAMPLE_RATE: f32 = 8_192.0;
const WAVE_SEGMENTS: usize = 96;

const BPM_RANGE: (f32, f32) = (60.0, 180.0);
const BASS_GAIN_RANGE: (f32, f32) = (0.4, 2.5);
const SMOOTHING_RANGE: (f32, f32) = (0.0, 0.95);

const DEFAULT_BPM: f32 = 124.0;
const DEFAULT_BASS_GAIN: f32 = 1.3;
const DEFAULT_SMOOTHING: f32 = 0.62;

const PATTERN_LABELS: &[&str] = &["Cyber Pulse", "Ambient Drone", "Breakbeat"];

/// Selectable deterministic synth pattern feeding the 128-point FFT analyzer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SynthPattern {
    /// Four-on-the-floor kick, dark minor-key 16th-note arpeggio, and off-beat metallic hi-hat.
    CyberPulse,
    /// Slow detuned cathedral drone chords, sub-bass swells, and crystalline overtones.
    AmbientDrone,
    /// Syncopated breakbeat kick/snare groove with resonant acid bassline and crisp percussion.
    Breakbeat,
}

impl SynthPattern {
    const fn index(self) -> usize {
        match self {
            Self::CyberPulse => 0,
            Self::AmbientDrone => 1,
            Self::Breakbeat => 2,
        }
    }

    const fn from_index(index: usize) -> Self {
        match index {
            1 => Self::AmbientDrone,
            2 => Self::Breakbeat,
            _ => Self::CyberPulse,
        }
    }

    const fn label(self) -> &'static str {
        match self {
            Self::CyberPulse => "Cyber Pulse",
            Self::AmbientDrone => "Ambient Drone",
            Self::Breakbeat => "Breakbeat",
        }
    }
}

/// Fragment-only custom WGSL for the central cyber-occult frequency-ring monolith.
/// Reads live 64-bin spectrum samples via `relic_audio_bin(u)` and summary bands via
/// `relic_audio_bands()` (`bass, mid, treble, beat_pulse`) directly on the GPU.
#[cfg(feature = "audio-reactive")]
const MONOLITH_WGSL: &str = r#"
@fragment
fn fs_main(in: VertOut) -> @location(0) vec4<f32> {
    let uv = in.uv;
    let p = uv * 2.0 - vec2<f32>(1.0, 1.0);
    let t = scene.time.x;
    let bands = relic_audio_bands();
    let bass = bands.x;
    let mid = bands.y;
    let treble = bands.z;
    let beat = bands.w;

    // Aspect-corrected coordinates for the tall crystal monolith face.
    let q = vec2<f32>(p.x, (p.y - 0.14) * 1.45);
    let r = length(q);
    let angle = atan2(q.y, q.x);
    let angle_u = abs(angle) / 3.14159265;
    let spec_radial = relic_audio_bin(angle_u);
    let spec_horiz = relic_audio_bin(clamp(abs(p.x), 0.0, 1.0));

    // Obsidian substrate with subtle occult lattice and gilded hairline border.
    let grid_x = smoothstep(0.47, 0.496, abs(fract(uv.x * 12.0) - 0.5));
    let grid_y = smoothstep(0.47, 0.496, abs(fract(uv.y * 20.0) - 0.5));
    let grid = max(grid_x, grid_y) * 0.20;
    let edge = max(abs(p.x), abs(p.y));
    let border = smoothstep(0.92, 0.97, edge);
    let inner_trim = smoothstep(0.86, 0.885, edge) * (1.0 - smoothstep(0.885, 0.91, edge));

    // Concentric pulsing frequency rings driven by bass + beat_pulse.
    let ring_phase = r * 7.5 - t * 1.6 - bass * 1.4;
    let rings = smoothstep(0.36, 0.49, abs(fract(ring_phase) - 0.5)) * exp(-r * 1.45);
    let halo_r = 0.36 + spec_radial * 0.32 + beat * 0.09;
    let halo_ring = exp(-pow((r - halo_r) * 26.0, 2.0));
    let core_r = 0.14 + bass * 0.10 + beat * 0.06;
    let core_glow = exp(-pow(r / max(core_r, 0.05), 2.0));

    // Geometric occult diamond sigil modulated by midrange energy.
    let diamond_d = abs(q.x) + abs(q.y);
    let sigil = exp(-pow((diamond_d - (0.58 + mid * 0.16)) * 34.0, 2.0));

    // Lower mirrored 64-bin equalizer bar wave directly from the GPU spectrum texture.
    let eq_y = (uv.y - 0.07) / 0.24;
    let eq_mask = select(0.0, 1.0, uv.y > 0.07 && uv.y < 0.33);
    let eq_fill = smoothstep(spec_horiz + 0.06, spec_horiz - 0.02, eq_y) * eq_mask;
    let eq_crest = exp(-pow((eq_y - spec_horiz) * 24.0, 2.0)) * eq_mask;

    let view_dir = normalize(scene.camera_pos.xyz - in.world_pos);
    let ndotv = clamp(abs(dot(normalize(in.world_normal), view_dir)), 0.0, 1.0);
    let fresnel = pow(1.0 - ndotv, 2.6);

    let obsidian = vec3<f32>(0.018, 0.020, 0.042);
    let magenta = vec3<f32>(1.00, 0.14, 0.56);
    let cyan = vec3<f32>(0.08, 0.90, 1.00);
    let gold = vec3<f32>(1.00, 0.72, 0.20);

    let col = obsidian
        + vec3<f32>(0.08, 0.16, 0.28) * grid
        + magenta * (rings * (0.65 + bass * 1.35) + core_glow * (1.2 + beat * 1.9) + eq_fill * 0.75)
        + cyan * (halo_ring * (1.35 + treble * 1.45) + eq_crest * 1.95 + fresnel * (0.7 + mid * 0.8))
        + gold * (border * (1.6 + beat * 1.2) + inner_trim * 0.95 + sigil * (1.1 + mid * 1.2));

    return vec4<f32>(col, 1.0);
}
"#;

#[cfg(not(feature = "audio-reactive"))]
const MONOLITH_WGSL: &str = r#"
@fragment
fn fs_main(in: VertOut) -> @location(0) vec4<f32> {
    let p = in.uv * 2.0 - vec2<f32>(1.0, 1.0);
    let r = length(vec2<f32>(p.x, p.y * 1.4));
    let ring = exp(-pow((r - 0.45) * 20.0, 2.0));
    let col = vec3<f32>(0.02, 0.02, 0.04) + vec3<f32>(0.1, 0.85, 1.0) * ring;
    return vec4<f32>(col, 1.0);
}
"#;

/// Cyber-occult audio-reactive visualizer chamber with a deterministic multi-track synth feeding
/// Relic's 64-bin FFT spectrum analyzer, a custom WGSL pulsing monolith, 64 instanced equalizer
/// pillars, and glowing `wide-lines` waveform arcs.
#[derive(Clone, Debug)]
pub struct AudioPulse {
    scene: Scene,
    pillars_node: NodeId,
    upper_arc_node: NodeId,
    lower_arc_node: NodeId,
    bpm: f32,
    bass_gain: f32,
    smoothing: f32,
    pattern: SynthPattern,
    animate: bool,
    sim_time: f32,
    #[cfg(feature = "audio-reactive")]
    spectrum: AudioSpectrum,
    last_pcm: [f32; PCM_SAMPLES],
    last_bins: [f32; BIN_COUNT],
    last_bands: [f32; 4],
}

impl Default for AudioPulse {
    fn default() -> Self {
        Self::new()
    }
}

impl AudioPulse {
    /// Registry description of this scene.
    pub const INFO: FeatureInfo = FeatureInfo {
        id: "audio-pulse",
        title: "Audio Reactive",
        summary: "Cyber-occult audio visualizer chamber driven by a deterministic multi-track \
                  synth feeding Relic's opt-in 64-bin Hann-windowed FFT (`AudioSpectrum`), a \
                  custom WGSL frequency-ring monolith sampling the GPU spectrum texture, 64 \
                  instanced equalizer pillars, and glowing wide-lines waveform arcs.",
        background_hex: BACKGROUND_HEX,
        home: CameraPreset {
            focus: Vec3::new(0.0, 2.35, -0.4),
            yaw: 0.24,
            pitch: 0.22,
            distance: 10.6,
            fov_y: 0.66,
        },
    };

    /// Builds the audio visualizer chamber and evaluates its initial beat frame.
    pub fn new() -> Self {
        let mut scene = Scene::new()
            .with_background(BACKGROUND_HEX)
            .with_ambient_light(AmbientLight::new(0x1a1e34, 0.28))
            .with_hemisphere_light(HemisphereLight::new(0x5c72c8, 0x160a14, 0.34))
            .with_directional_light(
                DirectionalLight::new(Vec3::new(0.45, 0.85, 0.55), 0.72)
                    .with_color_hex(0xc4d4ff)
                    .with_cast_shadow(true),
            )
            .with_fog(Fog::new(0x060711, 13.0, 36.0));
        scene.studio_fill_intensity = 0.25;

        // Chamber accent lights (magenta heart + cyan flank + warm gold altar bounce).
        scene.add_point_light(PointLight::new(
            Vec3::new(0.0, 3.2, 1.3),
            0xff2a88,
            3.4,
            14.0,
        ));
        scene.add_point_light(PointLight::new(
            Vec3::new(-4.6, 2.6, 1.8),
            0x18e0ff,
            2.8,
            14.0,
        ));
        scene.add_point_light(PointLight::new(
            Vec3::new(4.6, 2.6, 1.8),
            0xffb830,
            2.6,
            14.0,
        ));

        let obsidian = StandardMaterial::from_hex(0x0e1019)
            .with_metallic(0.35)
            .with_roughness(0.24);
        let dark_slate = StandardMaterial::from_hex(0x151824)
            .with_metallic(0.20)
            .with_roughness(0.38);
        let brushed_gold = StandardMaterial::from_hex(0xd9a24c)
            .with_metallic(0.92)
            .with_roughness(0.26);

        // Reflective obsidian chamber floor and stepped ritual altar dais.
        scene.add(
            Mesh::new(PlaneGeometry::new(34.0, 34.0), obsidian)
                .with_name("ChamberFloor")
                .with_xyz(0.0, 0.0, 0.0),
        );
        scene.add(
            Mesh::new(CylinderGeometry::new(5.4, 5.8, 0.24, 48), dark_slate)
                .with_name("OuterDais")
                .with_xyz(0.0, 0.12, -0.4),
        );
        scene.add(
            Mesh::new(CylinderGeometry::new(2.3, 2.6, 0.28, 32), obsidian)
                .with_name("MonolithAltar")
                .with_xyz(0.0, 0.36, -0.9),
        );
        scene.add(
            Mesh::new(TorusGeometry::new(5.35, 0.045, 12, 64), brushed_gold)
                .with_name("OuterRitualRing")
                .with_xyz(0.0, 0.25, -0.4)
                .with_rotation(Quat::from_rotation_x(PI * 0.5)),
        );
        scene.add(
            Mesh::new(TorusGeometry::new(2.38, 0.038, 12, 48), brushed_gold)
                .with_name("InnerRitualRing")
                .with_xyz(0.0, 0.50, -0.9)
                .with_rotation(Quat::from_rotation_x(PI * 0.5)),
        );

        // Background chamber framing columns for architectural depth.
        for i in 0..6 {
            let angle = -0.78 * PI + (i as f32 / 5.0) * 0.56 * PI;
            let r = 8.4;
            let x = angle.cos() * r;
            let z = angle.sin() * r - 0.6;
            scene.add(
                Mesh::new(CylinderGeometry::new(0.28, 0.34, 7.2, 12), dark_slate)
                    .with_name(format!("ChamberColumn{i}"))
                    .with_xyz(x, 3.6, z),
            );
            scene.add(
                Mesh::new(TorusGeometry::new(0.36, 0.04, 8, 20), brushed_gold)
                    .with_name(format!("ColumnCollar{i}"))
                    .with_xyz(x, 6.2, z)
                    .with_rotation(Quat::from_rotation_x(PI * 0.5)),
            );
        }

        // Flanking gold-trimmed crystal steles beside the central monolith.
        for (name, sign) in [("LeftStele", -1.0_f32), ("RightStele", 1.0_f32)] {
            scene.add(
                Mesh::new(BoxGeometry::new(0.24, 4.9, 0.42), obsidian)
                    .with_name(name)
                    .with_xyz(sign * 1.62, 2.85, -0.9),
            );
            scene.add(
                Mesh::new(BoxGeometry::new(0.07, 4.95, 0.46), brushed_gold)
                    .with_name(format!("{name}Trim"))
                    .with_xyz(sign * 1.48, 2.85, -0.9),
            );
        }

        // Centerpiece: custom WGSL pulsing frequency-ring monolith.
        let monolith_mat = ShaderMaterial::from_fragment(MONOLITH_WGSL);
        scene.add(
            Mesh::from_shader(BoxGeometry::new(2.75, 4.55, 0.32), monolith_mat)
                .with_name("FrequencyMonolith")
                .with_xyz(0.0, 2.78, -0.9),
        );

        // 64 instanced reactive spectrum equalizer pillars arranged in a 220° crescent arc.
        let pillar_mat = StandardMaterial::from_hex(0xffffff)
            .with_metallic(0.25)
            .with_roughness(0.22);
        let pillars = InstancedMesh::new(BoxGeometry::new(0.18, 1.0, 0.18), pillar_mat, BIN_COUNT)
            .with_name("SpectrumPillars");
        let pillars_node = scene.add_instanced_mesh(pillars);

        // Two glowing wide-lines waveform arcs arching above and in front of the monolith.
        let upper_pts = vec![Vec3::ZERO; WAVE_SEGMENTS + 1];
        let lower_pts = vec![Vec3::ZERO; WAVE_SEGMENTS + 1];
        let upper_arc_node = scene.add_lines(wide_arc_polyline(&upper_pts, 0x22e8ff, 3.6, 2.4));
        let lower_arc_node = scene.add_lines(wide_arc_polyline(&lower_pts, 0xff3694, 3.0, 2.2));

        let mut demo = Self {
            scene,
            pillars_node,
            upper_arc_node,
            lower_arc_node,
            bpm: DEFAULT_BPM,
            bass_gain: DEFAULT_BASS_GAIN,
            smoothing: DEFAULT_SMOOTHING,
            pattern: SynthPattern::CyberPulse,
            animate: true,
            sim_time: 0.0,
            #[cfg(feature = "audio-reactive")]
            spectrum: AudioSpectrum::new(),
            last_pcm: [0.0; PCM_SAMPLES],
            last_bins: [0.0; BIN_COUNT],
            last_bands: [0.0; 4],
        };
        // Prime the initial frame so t = 0.0s immediately displays a rich beat + spectrum.
        demo.evaluate_audio(0.0, 0.05);
        demo
    }

    /// Evaluates the deterministic multi-track synth at `time`, runs the 128-point FFT analyzer
    /// and attack/release smoother, uploads the spectrum to `Scene`, and updates the 64 instanced
    /// pillars + glowing waveform arcs in place.
    fn evaluate_audio(&mut self, time: f32, dt: f32) {
        synthesize_pcm(
            time,
            self.bpm,
            self.bass_gain,
            self.pattern,
            &mut self.last_pcm,
        );

        #[cfg(feature = "audio-reactive")]
        {
            let instant = AudioSpectrum::from_pcm_samples(&self.last_pcm, SYNTH_SAMPLE_RATE);
            let attack = 0.012 + self.smoothing * 0.035;
            let release = 0.04 + self.smoothing * 0.28;
            self.spectrum
                .smooth_toward(&instant, dt.max(1.0 / 120.0), attack, release);
            self.last_bins = self.spectrum.bins;
            self.last_bands = self.spectrum.bands_vec4();
            self.scene.set_audio_spectrum(Some(self.spectrum.clone()));
        }

        #[cfg(not(feature = "audio-reactive"))]
        {
            let _ = dt;
            for (i, slot) in self.last_bins.iter_mut().enumerate() {
                let s = self.last_pcm[(i * 2) % PCM_SAMPLES].abs();
                *slot = s.clamp(0.0, 1.0);
            }
            self.last_bands = [
                self.last_bins[2],
                self.last_bins[16],
                self.last_bins[44],
                self.last_bins[1],
            ];
        }

        self.sync_pillars();
        self.sync_waveform_arcs(time);
    }

    fn sync_pillars(&mut self) {
        let beat = self.last_bands[3];
        let arc_radius = 4.35_f32;
        let center_z = -0.45_f32;
        let start_angle = -1.12 * PI;
        let end_angle = 0.12 * PI;

        if let Some(inst) = self.scene.instanced_mesh_mut(self.pillars_node) {
            for i in 0..BIN_COUNT {
                let u = i as f32 / (BIN_COUNT - 1) as f32;
                let bin = self.last_bins[i];
                let angle = start_angle + u * (end_angle - start_angle);
                let x = angle.cos() * arc_radius;
                let z = angle.sin() * arc_radius + center_z;
                let height = 0.26 + bin * 3.15 + beat * 0.18 * (1.0 - u * 0.6);

                // Orient each pillar to face the center of the ritual dais.
                let yaw = (-x).atan2(center_z - z);
                let mat = Mat4::from_translation(Vec3::new(x, 0.24 + height * 0.5, z))
                    * Mat4::from_rotation_y(yaw)
                    * Mat4::from_scale(Vec3::new(1.0, height, 1.0));
                inst.set_matrix_at(i, mat);

                // HDR gradient: molten magenta (bass) -> warm gold-violet (mid) -> electric cyan (treble).
                let base_rgb = spectrum_gradient(u);
                let glow = 0.45 + bin * 2.55 + beat * 0.55;
                inst.set_color_at(
                    i,
                    [base_rgb[0] * glow, base_rgb[1] * glow, base_rgb[2] * glow],
                );
            }
        }
    }

    fn sync_waveform_arcs(&mut self, time: f32) {
        let bass = self.last_bands[0];
        let beat = self.last_bands[3];

        // Upper oscilloscope arc: displaced radially by the live 128-sample PCM waveform.
        let mut upper_pts = Vec::with_capacity(WAVE_SEGMENTS + 1);
        for i in 0..=WAVE_SEGMENTS {
            let u = i as f32 / WAVE_SEGMENTS as f32;
            let theta = PI * (0.10 + 0.80 * u);
            let pcm_idx = ((u * (PCM_SAMPLES - 1) as f32).round() as usize).min(PCM_SAMPLES - 1);
            let wave = self.last_pcm[pcm_idx];
            let r = 3.65 + wave * 0.58 + beat * 0.22;
            let x = -theta.cos() * r;
            let y = 2.95 + theta.sin() * (r * 0.72);
            let z = -0.48 + (u * TAU * 2.0 + time * 1.4).sin() * 0.14;
            upper_pts.push(Vec3::new(x, y, z));
        }
        if let Some(entry) = self.scene.lines_mut(self.upper_arc_node) {
            write_polyline_vertices(&mut entry.vertices, &upper_pts, 0x22e8ff);
        }

        // Lower ribbon arc: floating harmonic crest across the front of the dais driven by FFT bins.
        let mut lower_pts = Vec::with_capacity(WAVE_SEGMENTS + 1);
        for i in 0..=WAVE_SEGMENTS {
            let u = i as f32 / WAVE_SEGMENTS as f32;
            let angle = PI * (0.14 + 0.72 * u);
            let bin_idx = ((u * (BIN_COUNT - 1) as f32).round() as usize).min(BIN_COUNT - 1);
            let amp = self.last_bins[bin_idx];
            let r = 3.25 + bass * 0.20;
            let x = -angle.cos() * r;
            let z = angle.sin() * 2.15 + 0.65;
            let y = 0.68 + amp * 1.25 + beat * 0.15;
            lower_pts.push(Vec3::new(x, y, z));
        }
        if let Some(entry) = self.scene.lines_mut(self.lower_arc_node) {
            write_polyline_vertices(&mut entry.vertices, &lower_pts, 0xff3694);
        }
    }
}

/// Deterministic multi-track synth generating 128 PCM samples at [`SYNTH_SAMPLE_RATE`] Hz.
/// Combines a pitch-swept sub-bass kick, minor-key synth arpeggio / chord pad, and metallic
/// hi-hat so all 64 FFT bins receive musically coherent energy without audio-device access.
fn synthesize_pcm(
    time: f32,
    bpm: f32,
    bass_gain: f32,
    pattern: SynthPattern,
    out: &mut [f32; PCM_SAMPLES],
) {
    let beats_per_sec = bpm / 60.0;
    let arp_notes_hz: [f32; 8] = [196.0, 233.08, 293.66, 349.23, 392.0, 466.16, 587.33, 466.16];
    let break_notes_hz: [f32; 8] = [146.83, 146.83, 220.0, 261.63, 174.61, 293.66, 329.63, 220.0];

    for (n, sample) in out.iter_mut().enumerate() {
        let t = time + n as f32 / SYNTH_SAMPLE_RATE;
        let beat = t * beats_per_sec;
        let beat_frac = beat.fract();
        let step_16 = (beat * 4.0).floor() as usize;
        let step_frac = (beat * 4.0).fract();

        let val = match pattern {
            SynthPattern::CyberPulse => {
                // Punchy 4-on-the-floor kick with downward pitch envelope (175 Hz -> 58 Hz).
                let kick_env = (-beat_frac * 7.5).exp();
                let kick_freq = 58.0 + 118.0 * (-beat_frac * 18.0).exp();
                let kick = (TAU * kick_freq * beat_frac / beats_per_sec).sin()
                    * kick_env
                    * 0.72
                    * bass_gain;

                // 16th-note dark minor synth arpeggio with rich mid/upper harmonics.
                let note_hz = arp_notes_hz[step_16 % arp_notes_hz.len()];
                let arp_env = 0.25 + 0.75 * (-step_frac * 3.2).exp();
                let p1 = TAU * note_hz * t;
                let arp = (p1.sin() * 0.42
                    + (p1 * 2.0).sin() * 0.30
                    + (p1 * 3.0).sin() * 0.24
                    + (p1 * 5.0).sin() * 0.18)
                    * arp_env
                    * 0.48;

                // Sweeping resonant high-mid / treble cyber-choir harmonics (1.2..3.6 kHz).
                let sweep = 0.5 + 0.5 * (TAU * 0.5 * beat).sin();
                let shimmer = ((TAU * (1_180.0 + 380.0 * sweep) * t).sin() * 0.16
                    + (TAU * (2_120.0 + 460.0 * (1.0 - sweep)) * t).sin() * 0.14
                    + (TAU * 3_180.0 * t).sin() * 0.12)
                    * (0.45 + 0.55 * (-step_frac * 2.8).exp());

                // Crisp 8th-note metallic hi-hat cluster in the upper spectrum (2.4..3.8 kHz).
                let hat_phase = (beat * 2.0).fract();
                let hat_env = (-hat_phase * 14.0).exp();
                let hat = ((TAU * 2_480.0 * t).sin()
                    + (TAU * 3_110.0 * t).sin()
                    + (TAU * 3_690.0 * t).sin())
                    * (hat_env * 0.15);

                kick + arp + shimmer + hat
            }
            SynthPattern::AmbientDrone => {
                // Slow cathedral bass swell + detuned fifth/octave shimmer.
                let swell = 0.55 + 0.45 * (TAU * 0.25 * beat).sin();
                let sub = (TAU * 68.0 * t).sin() * 0.55 * swell * bass_gain;
                let pad = ((TAU * 204.0 * t).sin() * 0.34
                    + (TAU * 306.5 * t).sin() * 0.26
                    + (TAU * 612.0 * t).sin() * 0.18
                    + (TAU * 1_228.0 * t).sin() * 0.12)
                    * (0.65 + 0.35 * (TAU * 0.5 * beat).cos());
                let shimmer = ((TAU * 2_640.0 * t).sin() + (TAU * 3_320.0 * t).sin())
                    * 0.08
                    * (0.5 + 0.5 * (TAU * 1.0 * beat).sin());
                sub + pad + shimmer
            }
            SynthPattern::Breakbeat => {
                // Syncopated 8-step kick/snare pattern.
                let bar_step = (beat * 2.0).floor() as usize % 8;
                let sub_frac = (beat * 2.0).fract();
                let is_kick = matches!(bar_step, 0 | 3 | 5);
                let is_snare = matches!(bar_step, 2 | 6);
                let kick = if is_kick {
                    let env = (-sub_frac * 9.0).exp();
                    (TAU * (62.0 + 130.0 * (-sub_frac * 20.0).exp()) * sub_frac
                        / (beats_per_sec * 2.0))
                        .sin()
                        * env
                        * 0.78
                        * bass_gain
                } else {
                    0.0
                };
                let snare = if is_snare {
                    let env = (-sub_frac * 14.0).exp();
                    ((TAU * 240.0 * t).sin() * 0.4
                        + (TAU * 1_680.0 * t).sin() * 0.3
                        + (TAU * 2_890.0 * t).sin() * 0.28)
                        * env
                        * 0.55
                } else {
                    0.0
                };
                let note_hz = break_notes_hz[step_16 % break_notes_hz.len()];
                let acid = ((TAU * note_hz * t).sin() * 0.5
                    + (TAU * note_hz * 2.0 * t).sin() * 0.32)
                    * (-step_frac * 5.0).exp()
                    * 0.40;
                kick + snare + acid
            }
        };

        *sample = val.clamp(-1.0, 1.0);
    }
}

/// Linear RGB gradient across the 64 equalizer pillars: magenta (bass) -> gold-violet (mid) -> cyan (treble).
fn spectrum_gradient(u: f32) -> [f32; 3] {
    let t = u.clamp(0.0, 1.0);
    let magenta = [1.0_f32, 0.12, 0.52];
    let gold = [1.0_f32, 0.66, 0.16];
    let cyan = [0.08_f32, 0.88, 1.0];
    if t < 0.5 {
        let k = t * 2.0;
        [
            magenta[0] + (gold[0] - magenta[0]) * k,
            magenta[1] + (gold[1] - magenta[1]) * k,
            magenta[2] + (gold[2] - magenta[2]) * k,
        ]
    } else {
        let k = (t - 0.5) * 2.0;
        [
            gold[0] + (cyan[0] - gold[0]) * k,
            gold[1] + (cyan[1] - gold[1]) * k,
            gold[2] + (cyan[2] - gold[2]) * k,
        ]
    }
}

fn write_polyline_vertices(dst: &mut Vec<LineVertexData>, points: &[Vec3], hex_srgb: u32) {
    let [r, g, b] = srgb_to_linear(hex_rgb(hex_srgb));
    let rgba = [r, g, b, 1.0];
    dst.clear();
    for pair in points.windows(2) {
        dst.push(LineVertexData::new(pair[0], rgba));
        dst.push(LineVertexData::new(pair[1], rgba));
    }
}

fn wide_arc_polyline(points: &[Vec3], hex_srgb: u32, width_px: f32, emissive: f32) -> LineSegments {
    #[cfg(feature = "wide-lines")]
    {
        LineSegments::polyline(points, hex_srgb, 1.0)
            .with_width_px(width_px)
            .with_emissive(emissive)
    }
    #[cfg(not(feature = "wide-lines"))]
    {
        let _ = (width_px, emissive);
        let segs: Vec<[Vec3; 2]> = points.windows(2).map(|w| [w[0], w[1]]).collect();
        LineSegments::from_hex(&segs, hex_srgb, 1.0)
    }
}

impl FeatureScene for AudioPulse {
    fn scene(&self) -> &Scene {
        &self.scene
    }

    fn step(&mut self, dt: f32) {
        if !self.animate || !dt.is_finite() || dt <= 0.0 {
            return;
        }
        self.sim_time += dt;
        self.scene.time = self.sim_time;
        self.evaluate_audio(self.sim_time, dt);
    }

    fn is_animating(&self) -> bool {
        self.animate
    }

    fn controls(&self) -> Vec<Control> {
        vec![
            Control::slider("bpm", "BPM", self.bpm, BPM_RANGE.0, BPM_RANGE.1),
            Control::slider(
                "bass-gain",
                "Bass Gain",
                self.bass_gain,
                BASS_GAIN_RANGE.0,
                BASS_GAIN_RANGE.1,
            ),
            Control::slider(
                "smoothing",
                "Smoothing",
                self.smoothing,
                SMOOTHING_RANGE.0,
                SMOOTHING_RANGE.1,
            ),
            Control::choice("pattern", "Pattern", PATTERN_LABELS, self.pattern.index()),
            Control::toggle("animate", "Animate", self.animate),
        ]
    }

    fn apply(&mut self, id: &str, input: ControlInput<'_>) {
        match (id, input) {
            ("bpm", ControlInput::Slider(v)) if v.is_finite() => {
                self.bpm = v.clamp(BPM_RANGE.0, BPM_RANGE.1);
                self.evaluate_audio(self.sim_time, 1.0 / 60.0);
            }
            ("bass-gain", ControlInput::Slider(v)) if v.is_finite() => {
                self.bass_gain = v.clamp(BASS_GAIN_RANGE.0, BASS_GAIN_RANGE.1);
                self.evaluate_audio(self.sim_time, 1.0 / 60.0);
            }
            ("smoothing", ControlInput::Slider(v)) if v.is_finite() => {
                self.smoothing = v.clamp(SMOOTHING_RANGE.0, SMOOTHING_RANGE.1);
                self.evaluate_audio(self.sim_time, 1.0 / 60.0);
            }
            ("pattern", ControlInput::Choice(idx)) => {
                self.pattern = SynthPattern::from_index(idx);
                self.evaluate_audio(self.sim_time, 1.0 / 60.0);
            }
            ("animate", ControlInput::Toggle(on)) => {
                self.animate = on;
            }
            _ => {}
        }
    }

    fn readouts(&self) -> Vec<Readout> {
        vec![
            Readout::new("Pattern", self.pattern.label()),
            Readout::new("BPM", format!("{:.0}", self.bpm)),
            Readout::new("Bass", format!("{:.0}%", self.last_bands[0] * 100.0)),
            Readout::new("Mid", format!("{:.0}%", self.last_bands[1] * 100.0)),
            Readout::new("Treble", format!("{:.0}%", self.last_bands[2] * 100.0)),
            Readout::new("Beat", format!("{:.0}%", self.last_bands[3] * 100.0)),
        ]
    }
}
