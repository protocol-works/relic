//! Feature scene `neon-crt`: opt-in `wide-lines` GPU anti-aliased emissive polylines,
//! single-draw double-sided `ShaderMaterial` (`@builtin(front_facing)`), opt-in `postfx-cinematic`
//! (CRT scanlines / phosphor grid / chromatic aberration / camera motion blur), and single-tile
//! octahedral point-light shadows with opt-in PCSS contact-hardening.

use std::f32::consts::{FRAC_PI_2, TAU};

use relic_core::glam::{Quat, Vec3};
use relic_core::{
    AmbientLight, BoxGeometry, CylinderGeometry, HemisphereLight, LineSegments, Mesh, NodeId,
    PlaneGeometry, PointLight, Scene, ShaderMaterial, SphereGeometry, StandardMaterial,
    TorusGeometry,
};

use super::{Control, ControlInput, FeatureCinematic, FeatureInfo, FeatureScene};
use crate::perf::CameraPreset;

const BACKGROUND_HEX: u32 = 0x07080e;
const LINE_WIDTH_RANGE: (f32, f32) = (1.5, 8.0);
const DEFAULT_LINE_WIDTH_PX: f32 = 4.0;
const PCSS_RADIUS_RANGE: (f32, f32) = (0.0, 0.35);
const DEFAULT_PCSS_RADIUS: f32 = 0.14;
const SCANLINE_STRENGTH_RANGE: (f32, f32) = (0.0, 1.0);
const DEFAULT_SCANLINE_STRENGTH: f32 = 0.26;
const SCANLINE_DENSITY_RANGE: (f32, f32) = (0.25, 3.0);
const DEFAULT_SCANLINE_DENSITY: f32 = 1.0;
const CRT_CURVATURE_RANGE: (f32, f32) = (0.0, 0.25);
const DEFAULT_CRT_CURVATURE: f32 = 0.05;

/// Fragment-only custom WGSL for a double-sided holographic card:
/// front face (`is_front`) renders an electric cyan circuit grid + scanline,
/// back face (`!is_front`) renders a warm magenta-gold concentric emblem — both in 1 draw call.
const DOUBLE_SIDED_HOLO_WGSL: &str = r#"
@fragment
fn fs_main(in: VertOut, @builtin(front_facing) is_front: bool) -> @location(0) vec4<f32> {
    let uv = in.uv;
    let t = scene.time.x;
    let p = uv * 2.0 - vec2<f32>(1.0, 1.0);
    let edge_d = max(abs(p.x), abs(p.y));
    let border = smoothstep(0.90, 0.96, edge_d);
    let inner_frame = smoothstep(0.82, 0.85, edge_d) * (1.0 - smoothstep(0.85, 0.88, edge_d));

    let view_dir = normalize(scene.camera_pos.xyz - in.world_pos);
    let n = select(-in.world_normal, in.world_normal, is_front);
    let ndotv = clamp(abs(dot(normalize(n), view_dir)), 0.0, 1.0);
    let fresnel = pow(1.0 - ndotv, 2.4);

    if is_front {
        let grid_x = abs(fract(uv.x * 10.0) - 0.5);
        let grid_y = abs(fract(uv.y * 14.0) - 0.5);
        let grid = max(smoothstep(0.46, 0.495, grid_x), smoothstep(0.46, 0.495, grid_y));
        let sweep = exp(-pow(fract(uv.y - t * 0.28) - 0.5, 2.0) * 60.0);
        let r = length(p * vec2<f32>(1.0, 1.35));
        let diamond = smoothstep(0.03, 0.0, abs((abs(p.x) + abs(p.y) * 1.15) - (0.48 + 0.05 * sin(t * 2.0))));

        let base = vec3<f32>(0.02, 0.07, 0.12);
        let cyan = vec3<f32>(0.10, 0.92, 1.00);
        let teal = vec3<f32>(0.12, 0.55, 0.72);
        let col = base
            + teal * (grid * 0.55 + (1.0 - smoothstep(0.0, 0.75, r)) * 0.22)
            + cyan * (border * 2.4 + inner_frame * 0.9 + sweep * 1.1 + diamond * 1.8 + fresnel * 0.85);
        return vec4<f32>(col, 1.0);
    } else {
        let r = length(p * vec2<f32>(1.0, 1.32));
        let rings = smoothstep(0.42, 0.49, abs(fract(r * 5.0 - t * 0.35) - 0.5));
        let core = 1.0 - smoothstep(0.0, 0.32, r);

        let base = vec3<f32>(0.10, 0.02, 0.07);
        let magenta = vec3<f32>(1.00, 0.22, 0.62);
        let gold = vec3<f32>(1.00, 0.74, 0.24);
        let col = base
            + magenta * (rings * 0.85 + core * 0.75 + fresnel * 0.85)
            + gold * (border * 2.5 + inner_frame * 1.1);
        return vec4<f32>(col, 1.0);
    }
}
"#;

fn neon_polyline_world(
    points: &[Vec3],
    hex_srgb: u32,
    width_world: f32,
    emissive: f32,
) -> LineSegments {
    #[cfg(feature = "wide-lines")]
    {
        LineSegments::polyline(points, hex_srgb, 1.0)
            .with_width_world(width_world)
            .with_emissive(emissive)
    }
    #[cfg(not(feature = "wide-lines"))]
    {
        let _ = (width_world, emissive);
        let segs: Vec<[Vec3; 2]> = points.windows(2).map(|w| [w[0], w[1]]).collect();
        LineSegments::from_hex(&segs, hex_srgb, 1.0)
    }
}

fn neon_polyline_px(points: &[Vec3], hex_srgb: u32, width_px: f32, emissive: f32) -> LineSegments {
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

fn tilted_ring_points(radius: f32, segments: usize, tilt: Quat, center: Vec3) -> Vec<Vec3> {
    (0..=segments)
        .map(|i| {
            let a = (i as f32 / segments as f32) * TAU;
            center + tilt * Vec3::new(a.cos() * radius, 0.0, a.sin() * radius)
        })
        .collect()
}

fn oscilloscope_points(phase: f32) -> Vec<Vec3> {
    let steps = 72usize;
    (0..=steps)
        .map(|i| {
            let u = i as f32 / steps as f32;
            let x = (u - 0.5) * 6.8;
            let env = (u * std::f32::consts::PI).sin();
            let y = 0.62
                + env * 0.36 * (u * TAU * 3.0 - phase * 2.2).sin()
                + env * 0.14 * (u * TAU * 7.0 + phase * 3.6).cos();
            let z = 2.65 + env * 0.22 * (u * TAU * 2.0 + phase).cos();
            Vec3::new(x, y, z)
        })
        .collect()
}

/// Interactive showcase for PR #105 primitives: `wide-lines` GPU AA emissive polylines,
/// double-sided `ShaderMaterial` (`@builtin(front_facing)`), `postfx-cinematic` (CRT / CA /
/// motion blur), and single-tile octahedral point-light shadows with PCSS contact-hardening.
#[derive(Clone, Debug)]
pub struct NeonCrt {
    scene: Scene,
    holo_card: Option<NodeId>,
    orb_ring_a: Option<NodeId>,
    orb_ring_b: Option<NodeId>,
    osc_wave: Option<NodeId>,
    light_orb: Option<NodeId>,
    time: f32,
    animate: bool,
    crt_scanlines: bool,
    scanline_strength: f32,
    scanline_density: f32,
    crt_curvature: f32,
    chromatic_aberration: bool,
    motion_blur: bool,
    pcss_radius: f32,
    line_width_px: f32,
}

impl Default for NeonCrt {
    fn default() -> Self {
        Self::new()
    }
}

impl NeonCrt {
    /// Registry description of this scene.
    pub const INFO: FeatureInfo = FeatureInfo {
        id: "neon-crt",
        title: "Neon Lines & CRT",
        summary: "GPU anti-aliased emissive wide polylines (`wide-lines`) catching HDR bloom, \
                  a double-sided `ShaderMaterial` card rendering distinct cyan/magenta faces via \
                  `@builtin(front_facing)` in one draw call, opt-in `postfx-cinematic` CRT & \
                  chromatic aberration, and a single-tile octahedral point light with PCSS \
                  contact-hardening shadows.",
        background_hex: BACKGROUND_HEX,
        home: CameraPreset {
            focus: Vec3::new(0.0, 1.65, 0.0),
            yaw: 0.36,
            pitch: 0.24,
            distance: 9.6,
            fov_y: 0.72,
        },
    };

    /// Builds the neon wide-lines, double-sided hologram, and CRT post-processing showcase.
    pub fn new() -> Self {
        let mut demo = Self {
            scene: Scene::new(),
            holo_card: None,
            orb_ring_a: None,
            orb_ring_b: None,
            osc_wave: None,
            light_orb: None,
            time: 0.0,
            animate: true,
            crt_scanlines: true,
            scanline_strength: DEFAULT_SCANLINE_STRENGTH,
            scanline_density: DEFAULT_SCANLINE_DENSITY,
            crt_curvature: DEFAULT_CRT_CURVATURE,
            chromatic_aberration: true,
            motion_blur: false,
            pcss_radius: DEFAULT_PCSS_RADIUS,
            line_width_px: DEFAULT_LINE_WIDTH_PX,
        };
        demo.rebuild();
        demo
    }

    fn light_position(t: f32) -> Vec3 {
        let angle = t * 0.75 + 0.55;
        Vec3::new(
            angle.cos() * 3.1,
            2.55 + (t * 1.1).sin() * 0.35,
            angle.sin() * 3.1,
        )
    }

    fn rebuild(&mut self) {
        let mut scene = Scene::new()
            .with_background(BACKGROUND_HEX)
            .with_ambient_light(AmbientLight::new(0x1b2438, 0.28))
            .with_hemisphere_light(HemisphereLight::new(0x3a5888, 0x16101c, 0.32));

        // Dark matte obsidian floor & subtle back architectural walls to catch 360-degree
        // single-tile octahedral point-light shadows and PCSS contact-hardening penumbras.
        let floor_mat = StandardMaterial::dielectric_hex(0x161923, 0.62);
        let wall_mat = StandardMaterial::dielectric_hex(0x121520, 0.78);
        let pillar_mat = StandardMaterial::metal_hex(0x6e7b91, 0.34);
        let accent_mat = StandardMaterial::metal_hex(0xd4a65a, 0.28);

        scene.add_mesh(
            Mesh::new(BoxGeometry::new(14.0, 0.24, 14.0), floor_mat).with_xyz(0.0, -0.12, 0.0),
        );
        scene.add_mesh(
            Mesh::new(BoxGeometry::new(14.0, 4.6, 0.24), wall_mat).with_xyz(0.0, 2.3, -4.8),
        );
        scene.add_mesh(
            Mesh::new(BoxGeometry::new(0.24, 4.6, 10.0), wall_mat).with_xyz(-5.4, 2.3, -0.2),
        );

        // Pedestal under the floating hologram card.
        scene.add_mesh(
            Mesh::new(CylinderGeometry::uniform(1.35, 0.26, 36), pillar_mat)
                .with_xyz(0.0, 0.13, 0.0),
        );
        scene.add_mesh(
            Mesh::new(TorusGeometry::new(1.36, 0.045, 16, 48), accent_mat)
                .with_xyz(0.0, 0.26, 0.0)
                .with_rotation(Quat::from_rotation_x(FRAC_PI_2)),
        );

        // Surrounding shadow casters (pillars + floating metallic torus) so the single-tile
        // octahedral point light casts crisp-at-contact, soft-at-distance PCSS shadows radially.
        for &(x, z, h) in &[
            (-2.9, -1.6, 2.2),
            (2.8, -1.8, 2.5),
            (-2.6, 1.9, 1.35),
            (2.9, 1.5, 1.75),
        ] {
            scene.add_mesh(
                Mesh::new(CylinderGeometry::uniform(0.22, h, 24), pillar_mat).with_xyz(
                    x,
                    h * 0.5,
                    z,
                ),
            );
            scene.add_mesh(
                Mesh::new(SphereGeometry::new(0.26, 20), accent_mat).with_xyz(x, h + 0.26, z),
            );
        }

        // Single-tile octahedral shadow-casting PointLight with PCSS contact-hardening radius.
        let light_pos = Self::light_position(self.time);
        scene.add_point_light(
            PointLight::new(light_pos, 0xffbe66, 24.0, 18.0)
                .with_cast_shadow(true)
                .with_shadow_bias(0.0025)
                .with_shadow_light_radius(self.pcss_radius),
        );
        let light_orb = scene.add_mesh(
            Mesh::new(
                SphereGeometry::new(0.14, 16),
                StandardMaterial::emissive_hex(0xffcf7a, 4.5),
            )
            .with_position(light_pos)
            .with_cast_shadow(false),
        );

        // Double-sided ShaderMaterial hologram card: PlaneGeometry lies in XZ (+Y normal),
        // so rotating +90 deg around X stands it upright facing +Z, then yaw spins it so both
        // front (cyan) and back (magenta-gold) faces sweep across the camera in 1 draw call.
        let holo_mat =
            ShaderMaterial::from_fragment(DOUBLE_SIDED_HOLO_WGSL).with_double_sided(true);
        let holo_rot = Quat::from_rotation_y(self.time * 0.65) * Quat::from_rotation_x(FRAC_PI_2);
        let holo_card = scene.add_mesh(
            Mesh::new(PlaneGeometry::new(2.1, 2.9), StandardMaterial::default())
                .with_shader(holo_mat)
                .with_xyz(0.0, 2.05, 0.0)
                .with_rotation(holo_rot),
        );

        // World-width glowing neon orbital rings (`wide-lines`) catching HDR bloom.
        let ring_a_pts = tilted_ring_points(
            2.15,
            64,
            Quat::from_euler(relic_core::glam::EulerRot::XYZ, 0.42, 0.0, 0.28),
            Vec3::ZERO,
        );
        let orb_ring_a = scene.add_lines(
            neon_polyline_world(&ring_a_pts, 0x28f0ff, 0.055, 3.2)
                .with_xyz(0.0, 2.05, 0.0)
                .with_rotation(Quat::from_rotation_y(self.time * 0.45)),
        );

        let ring_b_pts = tilted_ring_points(
            2.55,
            64,
            Quat::from_euler(relic_core::glam::EulerRot::XYZ, -0.52, 0.3, -0.35),
            Vec3::ZERO,
        );
        let orb_ring_b = scene.add_lines(
            neon_polyline_world(&ring_b_pts, 0xff38a8, 0.05, 3.0)
                .with_xyz(0.0, 2.05, 0.0)
                .with_rotation(Quat::from_rotation_y(-self.time * 0.35)),
        );

        // Pixel-width animated neon oscilloscope polyline (`wide-lines`).
        let osc_pts = oscilloscope_points(self.time);
        let osc_wave = scene.add_lines(neon_polyline_px(
            &osc_pts,
            0x44ffbb,
            self.line_width_px,
            2.8,
        ));

        // Crisp pixel-width glowing amber floor perimeter guide rails.
        let rail_pts = [
            Vec3::new(-4.4, 0.03, -3.8),
            Vec3::new(4.4, 0.03, -3.8),
            Vec3::new(4.4, 0.03, 3.6),
            Vec3::new(-4.4, 0.03, 3.6),
            Vec3::new(-4.4, 0.03, -3.8),
        ];
        scene.add_lines(neon_polyline_px(
            &rail_pts,
            0xffb830,
            (self.line_width_px * 0.75).max(1.5),
            2.2,
        ));

        self.scene = scene;
        self.holo_card = Some(holo_card);
        self.orb_ring_a = Some(orb_ring_a);
        self.orb_ring_b = Some(orb_ring_b);
        self.osc_wave = Some(osc_wave);
        self.light_orb = Some(light_orb);
    }

    fn update_animation(&mut self) {
        let t = self.time;
        let holo_rot = Quat::from_rotation_y(t * 0.65) * Quat::from_rotation_x(FRAC_PI_2);
        if let Some(id) = self.holo_card
            && let Some(tf) = self.scene.transform_mut(id)
        {
            tf.rotation = holo_rot;
        }
        if let Some(id) = self.orb_ring_a
            && let Some(tf) = self.scene.transform_mut(id)
        {
            tf.rotation = Quat::from_rotation_y(t * 0.45);
        }
        if let Some(id) = self.orb_ring_b
            && let Some(tf) = self.scene.transform_mut(id)
        {
            tf.rotation = Quat::from_rotation_y(-t * 0.35);
        }
        let light_pos = Self::light_position(t);
        if let Some(light) = self.scene.point_lights_mut().first_mut() {
            light.position = light_pos;
            light.shadow_light_radius = self.pcss_radius;
        }
        if let Some(id) = self.light_orb
            && let Some(tf) = self.scene.transform_mut(id)
        {
            tf.position = light_pos;
        }
        let osc_pts = oscilloscope_points(t);
        let updated = neon_polyline_px(&osc_pts, 0x44ffbb, self.line_width_px, 2.8);
        if let Some(id) = self.osc_wave
            && let Some(entry) = self.scene.lines_mut(id)
        {
            entry.vertices = updated.vertices;
            #[cfg(feature = "wide-lines")]
            {
                entry.width = updated.width;
            }
        }
    }
}

impl FeatureScene for NeonCrt {
    fn scene(&self) -> &Scene {
        &self.scene
    }

    fn step(&mut self, dt: f32) {
        if !self.animate || !dt.is_finite() || dt <= 0.0 {
            return;
        }
        self.time += dt;
        self.update_animation();
    }

    fn is_animating(&self) -> bool {
        self.animate
    }

    fn cinematic(&self) -> Option<FeatureCinematic> {
        Some(FeatureCinematic {
            chromatic_aberration: if self.chromatic_aberration {
                0.0035
            } else {
                0.0
            },
            scanline_intensity: if self.crt_scanlines {
                self.scanline_strength
            } else {
                0.0
            },
            scanline_density: self.scanline_density,
            phosphor_grid: if self.crt_scanlines { 0.14 } else { 0.0 },
            crt_curvature: if self.crt_scanlines {
                self.crt_curvature
            } else {
                0.0
            },
            motion_blur: if self.motion_blur { 0.75 } else { 0.0 },
        })
    }

    fn controls(&self) -> Vec<Control> {
        vec![
            Control::toggle("crt", "CRT scanlines", self.crt_scanlines),
            Control::slider(
                "scanline-strength",
                "Scanline strength",
                self.scanline_strength,
                SCANLINE_STRENGTH_RANGE.0,
                SCANLINE_STRENGTH_RANGE.1,
            ),
            Control::slider(
                "scanline-density",
                "Scanline density",
                self.scanline_density,
                SCANLINE_DENSITY_RANGE.0,
                SCANLINE_DENSITY_RANGE.1,
            ),
            Control::slider(
                "crt-curvature",
                "CRT curvature",
                self.crt_curvature,
                CRT_CURVATURE_RANGE.0,
                CRT_CURVATURE_RANGE.1,
            ),
            Control::toggle(
                "chromatic-aberration",
                "Chromatic aberration",
                self.chromatic_aberration,
            ),
            Control::toggle("motion-blur", "Camera motion blur", self.motion_blur),
            Control::slider(
                "pcss-radius",
                "PCSS shadow radius",
                self.pcss_radius,
                PCSS_RADIUS_RANGE.0,
                PCSS_RADIUS_RANGE.1,
            ),
            Control::slider(
                "line-width",
                "Wide-line width (px)",
                self.line_width_px,
                LINE_WIDTH_RANGE.0,
                LINE_WIDTH_RANGE.1,
            ),
            Control::toggle("animate", "Animate", self.animate),
        ]
    }

    fn apply(&mut self, control: &str, input: ControlInput<'_>) {
        match (control, input) {
            ("crt", ControlInput::Toggle(on)) => self.crt_scanlines = on,
            ("scanline-strength", ControlInput::Slider(v)) if v.is_finite() => {
                self.scanline_strength =
                    v.clamp(SCANLINE_STRENGTH_RANGE.0, SCANLINE_STRENGTH_RANGE.1);
            }
            ("scanline-density", ControlInput::Slider(v)) if v.is_finite() => {
                self.scanline_density = v.clamp(SCANLINE_DENSITY_RANGE.0, SCANLINE_DENSITY_RANGE.1);
            }
            ("crt-curvature", ControlInput::Slider(v)) if v.is_finite() => {
                self.crt_curvature = v.clamp(CRT_CURVATURE_RANGE.0, CRT_CURVATURE_RANGE.1);
            }
            ("chromatic-aberration", ControlInput::Toggle(on)) => self.chromatic_aberration = on,
            ("motion-blur", ControlInput::Toggle(on)) => self.motion_blur = on,
            ("pcss-radius", ControlInput::Slider(v)) if v.is_finite() => {
                self.pcss_radius = v.clamp(PCSS_RADIUS_RANGE.0, PCSS_RADIUS_RANGE.1);
                if let Some(light) = self.scene.point_lights_mut().first_mut() {
                    light.shadow_light_radius = self.pcss_radius;
                }
            }
            ("line-width", ControlInput::Slider(v)) if v.is_finite() => {
                self.line_width_px = v.clamp(LINE_WIDTH_RANGE.0, LINE_WIDTH_RANGE.1);
                self.rebuild();
            }
            ("animate", ControlInput::Toggle(on)) => self.animate = on,
            _ => {}
        }
    }
}
