//! Feature scene `subsurface-sss`: backlit Carrara marble, warm beeswax candlelight, and
//! translucent imperial jade sculptures showcasing separable 2-pass (H + V) Jiménez / Burley
//! screen-space subsurface scattering (`--features pbr-sss`).

use std::f32::consts::{FRAC_PI_2, TAU};

use relic_core::glam::{EulerRot, Quat, Vec3};
use relic_core::math::hash;
use relic_core::{
    AmbientLight, BoxGeometry, CapsuleGeometry, ConeGeometry, CylinderGeometry, DirectionalLight,
    HemisphereLight, Mesh, NodeId, PlaneGeometry, PointLight, Scene, SphereGeometry,
    StandardMaterial, Texture2D, TorusGeometry, Transform,
};

use super::{
    AntiAliasing, Control, ControlInput, FeatureInfo, FeatureScene, FeatureSubsurface,
    FeatureToneMapping, Readout,
};
use crate::perf::CameraPreset;

const BACKGROUND_HEX: u32 = 0x0b0d12;
const SIDE: u32 = 256;

const STRENGTH_RANGE: (f32, f32) = (0.0, 1.0);
const RADIUS_RANGE: (f32, f32) = (0.005, 0.18);
const PROFILE_RANGE: (f32, f32) = (0.0, 1.0);
const BACKLIGHT_RANGE: (f32, f32) = (0.0, 10.0);
const DEPTH_THRESHOLD_RANGE: (f32, f32) = (0.005, 0.10);

const DEFAULT_STRENGTH: f32 = 0.82;
const DEFAULT_RADIUS: f32 = 0.045;
const DEFAULT_PROFILE: f32 = 0.15;
const DEFAULT_BACKLIGHT: f32 = 5.4;
const DEFAULT_DEPTH_THRESHOLD: f32 = 0.018;

/// Warm beeswax / skin linear RGB diffusion falloff.
const WARM_FALLOFF: [f32; 3] = [1.0, 0.37, 0.22];
/// Translucent emerald jade linear RGB diffusion falloff.
const JADE_FALLOFF: [f32; 3] = [0.20, 0.96, 0.48];

fn value_noise(x: f32, y: f32, period: i32, seed: i32) -> f32 {
    let (ix, iy) = (x.floor() as i32, y.floor() as i32);
    let (fx, fy) = (x - x.floor(), y - y.floor());
    let corner = |dx: i32, dy: i32| {
        let cx = (ix + dx).rem_euclid(period);
        let cy = (iy + dy).rem_euclid(period);
        hash(cx + cy * period, seed)
    };
    let (sx, sy) = (fx * fx * (3.0 - 2.0 * fx), fy * fy * (3.0 - 2.0 * fy));
    let top = corner(0, 0) + (corner(1, 0) - corner(0, 0)) * sx;
    let bottom = corner(0, 1) + (corner(1, 1) - corner(0, 1)) * sx;
    top + (bottom - top) * sy
}

fn fbm(x: u32, y: u32, base: i32, octaves: u32, seed: i32) -> f32 {
    let (mut sum, mut weight, mut total) = (0.0, 1.0, 0.0);
    for octave in 0..octaves {
        let cells = base << octave;
        let scale = cells as f32 / SIDE as f32;
        sum += value_noise(
            x as f32 * scale,
            y as f32 * scale,
            cells,
            seed + octave as i32,
        ) * weight;
        total += weight;
        weight *= 0.5;
    }
    sum / total
}

fn normal_map_from_height(height: &[f32], strength: f32) -> Texture2D {
    let side = SIDE as i64;
    let at = |x: i64, y: i64| height[(y.rem_euclid(side) * side + x.rem_euclid(side)) as usize];
    let mut rgba = Vec::with_capacity(height.len() * 4);
    for y in 0..side {
        for x in 0..side {
            let du = (at(x + 1, y) - at(x - 1, y)) * strength;
            let dv = (at(x, y + 1) - at(x, y - 1)) * strength;
            let n = Vec3::new(-du, -dv, 1.0).normalize();
            for axis in [n.x, n.y, n.z] {
                rgba.push(((axis * 0.5 + 0.5) * 255.0).round() as u8);
            }
            rgba.push(255);
        }
    }
    Texture2D::from_linear_rgba8(SIDE, SIDE, rgba).with_anisotropy(8)
}

/// Dark honed basalt gallery floor texture (albedo + subtle stone normal map).
fn basalt_floor_textures() -> (Texture2D, Texture2D) {
    let mut albedo = Vec::with_capacity((SIDE * SIDE * 4) as usize);
    let mut height = Vec::with_capacity((SIDE * SIDE) as usize);
    let tile = SIDE / 2;
    for y in 0..SIDE {
        for x in 0..SIDE {
            let seam = (x % tile) < 2 || (y % tile) < 2;
            let fine = fbm(x, y, 20, 3, 19);
            let broad = fbm(x, y, 4, 3, 37);
            let h = if seam {
                0.15
            } else {
                0.5 + fine * 0.18 + broad * 0.16
            };
            height.push(h);
            let base = if seam {
                20.0
            } else {
                34.0 + (broad - 0.5) * 14.0 + (fine - 0.5) * 10.0
            };
            albedo.extend_from_slice(&[
                (base * 0.96).clamp(0.0, 255.0) as u8,
                (base * 0.98).clamp(0.0, 255.0) as u8,
                (base * 1.06).clamp(0.0, 255.0) as u8,
                255,
            ]);
        }
    }
    (
        Texture2D::from_rgba8(SIDE, SIDE, albedo).with_anisotropy(8),
        normal_map_from_height(&height, 2.8),
    )
}

/// Carrara marble procedural veined albedo texture.
fn carrara_marble_texture() -> Texture2D {
    let mut rgba = Vec::with_capacity((SIDE * SIDE * 4) as usize);
    for y in 0..SIDE {
        let v = y as f32 / SIDE as f32;
        for x in 0..SIDE {
            let u = x as f32 / SIDE as f32;
            let warp = fbm(x, y, 6, 4, 53);
            let wave = ((u * 5.0 + v * 3.0 + warp * 2.8) * std::f32::consts::PI)
                .sin()
                .abs();
            let vein = (1.0 - wave).powf(5.0);
            let base = 236.0 - vein * 54.0 + (warp - 0.5) * 12.0;
            rgba.extend_from_slice(&[
                (base * 1.00).clamp(0.0, 255.0) as u8,
                (base * 0.98).clamp(0.0, 255.0) as u8,
                (base * 0.95).clamp(0.0, 255.0) as u8,
                255,
            ]);
        }
    }
    Texture2D::from_rgba8(SIDE, SIDE, rgba).with_anisotropy(8)
}

/// Translucent imperial jade mottled celadon-emerald texture.
fn imperial_jade_texture() -> Texture2D {
    let mut rgba = Vec::with_capacity((SIDE * SIDE * 4) as usize);
    for y in 0..SIDE {
        for x in 0..SIDE {
            let cloud = fbm(x, y, 5, 4, 71);
            let grain = fbm(x, y, 16, 3, 97);
            let r = 48.0 + cloud * 56.0 + (grain - 0.5) * 14.0;
            let g = 148.0 + cloud * 62.0 + (grain - 0.5) * 16.0;
            let b = 96.0 + cloud * 48.0 + (grain - 0.5) * 14.0;
            rgba.extend_from_slice(&[
                r.clamp(0.0, 255.0) as u8,
                g.clamp(0.0, 255.0) as u8,
                b.clamp(0.0, 255.0) as u8,
                255,
            ]);
        }
    }
    Texture2D::from_rgba8(SIDE, SIDE, rgba).with_anisotropy(8)
}

/// Interpolates the linear RGB Burley diffusion falloff from warm beeswax (`0.0`) to emerald jade
/// (`1.0`).
fn profile_falloff(profile: f32) -> [f32; 3] {
    let t = profile.clamp(0.0, 1.0);
    [
        WARM_FALLOFF[0] + (JADE_FALLOFF[0] - WARM_FALLOFF[0]) * t,
        WARM_FALLOFF[1] + (JADE_FALLOFF[1] - WARM_FALLOFF[1]) * t,
        WARM_FALLOFF[2] + (JADE_FALLOFF[2] - WARM_FALLOFF[2]) * t,
    ]
}

/// Showcase scene staging backlit Carrara marble, warm beeswax candlelight, and translucent
/// emerald jade sculptures with live controls for separable screen-space subsurface scattering.
pub struct SubsurfaceSss {
    scene: Scene,
    marble_ring: NodeId,
    jade_disc: NodeId,
    flame_node: NodeId,
    candle_light_idx: usize,
    backlight_indices: [usize; 3],
    strength: f32,
    radius: f32,
    profile: f32,
    backlight: f32,
    depth_threshold: f32,
    animate: bool,
    phase: f32,
}

impl Default for SubsurfaceSss {
    fn default() -> Self {
        Self::new()
    }
}

impl SubsurfaceSss {
    /// Static metadata and home camera framing for the feature registry.
    pub const INFO: FeatureInfo = FeatureInfo {
        id: "subsurface-sss",
        title: "Subsurface & Wax",
        summary: "Separable 2-pass (H + V) Jiménez / Burley screen-space subsurface scattering \
            across backlit Carrara marble, warm beeswax candlelight, and translucent jade, with \
            strict depth-discontinuity rejection.",
        background_hex: BACKGROUND_HEX,
        home: CameraPreset {
            focus: Vec3::new(0.55, 1.30, 0.0),
            yaw: 0.05,
            pitch: 0.14,
            distance: 6.7,
            fov_y: 0.54,
        },
    };

    /// Builds the backlit marble, beeswax candle, and translucent jade gallery.
    pub fn new() -> Self {
        let mut scene = Scene::new()
            .with_background(BACKGROUND_HEX)
            .with_ambient_light(AmbientLight::new(0x181c24, 0.30))
            .with_hemisphere_light(HemisphereLight::new(0x3e4a64, 0x241a14, 0.28))
            .with_directional_light(
                DirectionalLight::new(Vec3::new(-0.55, 0.65, 0.52), 1.45).with_color_hex(0xfff1dc),
            );
        scene.studio_fill_intensity = 0.14;

        // Basalt floor & dark gallery backdrop wall for crisp depth-discontinuity checks.
        let (floor_albedo, floor_normal) = basalt_floor_textures();
        let floor_albedo_id = scene.add_texture(floor_albedo);
        let floor_normal_id = scene.add_texture(floor_normal);
        let floor_mat = StandardMaterial::dielectric_hex(0xffffff, 0.56)
            .with_albedo_map(floor_albedo_id)
            .with_normal_map(floor_normal_id)
            .with_normal_scale(0.85)
            .with_uv_scale(6.0, 6.0);
        scene.add(Mesh::new(PlaneGeometry::new(22.0, 22.0), floor_mat).with_name("Basalt floor"));

        let wall_mat = StandardMaterial::dielectric_hex(0x14171e, 0.88);
        scene.add(
            Mesh::new(BoxGeometry::new(16.0, 6.5, 0.3), wall_mat)
                .with_name("Gallery backdrop")
                .with_xyz(0.0, 3.25, -4.6),
        );

        // Shared dark plinth and brushed brass collar materials.
        let plinth_mat = StandardMaterial::dielectric_hex(0x1c1f26, 0.44);
        let brass_mat = StandardMaterial::metal_hex(0xc8a464, 0.28);

        for (i, x) in [-1.95_f32, 0.0, 1.95].into_iter().enumerate() {
            scene.add(
                Mesh::new(CylinderGeometry::new(0.64, 0.70, 0.72, 40), plinth_mat)
                    .with_name(format!("Plinth {i}"))
                    .with_xyz(x, 0.36, 0.0),
            );
            scene.add(
                Mesh::new(CylinderGeometry::new(0.56, 0.58, 0.05, 40), brass_mat)
                    .with_name(format!("Brass collar {i}"))
                    .with_xyz(x, 0.745, 0.0),
            );
        }

        // 1. Left (-1.95): Backlit Carrara Marble sculpture (orb + sculpted orbiting marble ring).
        let marble_tex = scene.add_texture(carrara_marble_texture());
        let marble_mat =
            StandardMaterial::dielectric_hex(0xf5efe6, 0.32).with_albedo_map(marble_tex);
        scene.add(
            Mesh::new(SphereGeometry::new(0.52, 48), marble_mat)
                .with_name("Carrara marble orb")
                .with_xyz(-1.95, 1.44, 0.0),
        );
        let marble_ring = scene.add(
            Mesh::new(TorusGeometry::new(0.72, 0.10, 32, 64), marble_mat)
                .with_name("Carrara marble ring")
                .with_xyz(-1.95, 1.44, 0.0)
                .with_rotation(Quat::from_euler(EulerRot::XYZ, 0.55, 0.35, 0.0)),
        );

        // 2. Center (0.0): Warm Beeswax Pillar Candle + melted drip collar + warm flame.
        let wax_mat = StandardMaterial::dielectric_hex(0xf4cf92, 0.40);
        let wax_soft_mat = StandardMaterial::dielectric_hex(0xf7d8a4, 0.34);
        scene.add(
            Mesh::new(CylinderGeometry::new(0.42, 0.45, 1.24, 48), wax_mat)
                .with_name("Beeswax pillar")
                .with_xyz(0.0, 1.40, 0.0),
        );
        scene.add(
            Mesh::new(TorusGeometry::new(0.36, 0.095, 24, 48), wax_soft_mat)
                .with_name("Wax rim")
                .with_xyz(0.0, 2.00, 0.0)
                .with_rotation(Quat::from_rotation_x(FRAC_PI_2)),
        );
        scene.add(
            Mesh::new(CapsuleGeometry::new(0.085, 0.32, 16, 20), wax_soft_mat)
                .with_name("Wax drip right")
                .with_xyz(0.37, 1.72, 0.14),
        );
        scene.add(
            Mesh::new(CapsuleGeometry::new(0.075, 0.24, 16, 20), wax_soft_mat)
                .with_name("Wax drip left")
                .with_xyz(-0.34, 1.66, 0.20),
        );
        scene.add(
            Mesh::new(
                CylinderGeometry::new(0.015, 0.018, 0.14, 12),
                StandardMaterial::dielectric_hex(0x201814, 0.95),
            )
            .with_name("Candle wick")
            .with_xyz(0.0, 2.08, 0.0),
        );
        let flame_mat = StandardMaterial::emissive_hex(0xffa438, 12.0);
        let flame_node = scene.add(
            Mesh::new(ConeGeometry::new(0.068, 0.24, 24), flame_mat)
                .with_name("Candle flame")
                .with_xyz(0.0, 2.25, 0.0),
        );

        // Warm internal candlelight right at the wax crown so wax glows warmly from within.
        let candle_light_idx = scene.add_point_light(PointLight::new(
            Vec3::new(0.0, 2.28, 0.14),
            0xff9e3d,
            7.2,
            6.5,
        ));

        // 3. Right (+1.95): Translucent Imperial Jade bi-disc + core sphere.
        let jade_tex = scene.add_texture(imperial_jade_texture());
        let jade_mat = StandardMaterial::dielectric_hex(0x46b87c, 0.22).with_albedo_map(jade_tex);
        scene.add(
            Mesh::new(SphereGeometry::new(0.35, 48), jade_mat)
                .with_name("Imperial jade core")
                .with_xyz(1.95, 1.44, 0.0),
        );
        let jade_disc = scene.add(
            Mesh::new(TorusGeometry::new(0.65, 0.16, 32, 64), jade_mat)
                .with_name("Imperial jade bi-disc")
                .with_xyz(1.95, 1.44, 0.0)
                .with_rotation(Quat::from_euler(EulerRot::XYZ, 0.22, -0.35, 0.0)),
        );

        // Dedicated rim backlights behind each sculpture (intensity driven by Backlight slider).
        let back_marble = scene.add_point_light(PointLight::new(
            Vec3::new(-1.95, 1.65, -1.25),
            0xffe6c8,
            DEFAULT_BACKLIGHT * 2.2,
            7.5,
        ));
        let back_wax = scene.add_point_light(PointLight::new(
            Vec3::new(0.0, 1.55, -1.15),
            0xffad4c,
            DEFAULT_BACKLIGHT * 2.4,
            7.5,
        ));
        let back_jade = scene.add_point_light(PointLight::new(
            Vec3::new(1.95, 1.55, -1.20),
            0x94ffbc,
            DEFAULT_BACKLIGHT * 2.5,
            7.5,
        ));

        Self {
            scene,
            marble_ring,
            jade_disc,
            flame_node,
            candle_light_idx,
            backlight_indices: [back_marble, back_wax, back_jade],
            strength: DEFAULT_STRENGTH,
            radius: DEFAULT_RADIUS,
            profile: DEFAULT_PROFILE,
            backlight: DEFAULT_BACKLIGHT,
            depth_threshold: DEFAULT_DEPTH_THRESHOLD,
            animate: true,
            phase: 0.0,
        }
    }

    fn sync_lights(&mut self) {
        let flicker = if self.animate {
            1.0 + 0.08 * (self.phase * 7.3).sin() + 0.04 * (self.phase * 13.7).cos()
        } else {
            1.0
        };
        if let Some(light) = self.scene.point_lights_mut().get_mut(self.candle_light_idx) {
            light.intensity = 7.2 * flicker;
        }
        let scales = [2.2_f32, 2.4, 2.5];
        for (idx, scale) in self.backlight_indices.into_iter().zip(scales) {
            if let Some(light) = self.scene.point_lights_mut().get_mut(idx) {
                light.intensity = self.backlight * scale;
            }
        }
    }
}

impl FeatureScene for SubsurfaceSss {
    fn scene(&self) -> &Scene {
        &self.scene
    }

    fn step(&mut self, dt: f32) {
        if !self.animate || !dt.is_finite() || dt <= 0.0 {
            return;
        }
        self.phase = (self.phase + dt) % (TAU * 16.0);
        let angle = self.phase * 0.35;
        if let Some(t) = self.scene.transform_mut(self.marble_ring) {
            *t = Transform::from_translation(Vec3::new(-1.95, 1.44, 0.0)).with_rotation(
                Quat::from_euler(EulerRot::XYZ, 0.55 + 0.12 * angle.sin(), 0.35 + angle, 0.0),
            );
        }
        if let Some(t) = self.scene.transform_mut(self.jade_disc) {
            *t = Transform::from_translation(Vec3::new(1.95, 1.44, 0.0)).with_rotation(
                Quat::from_euler(EulerRot::XYZ, 0.22, -0.35 + 0.45 * angle.sin(), 0.0),
            );
        }
        if let Some(t) = self.scene.transform_mut(self.flame_node) {
            let sway = 0.012 * (self.phase * 5.2).sin();
            let stretch = 1.0 + 0.07 * (self.phase * 8.1).cos();
            *t = Transform::from_translation(Vec3::new(sway, 2.25, 0.0))
                .with_scale(Vec3::new(1.0, stretch, 1.0));
        }
        self.sync_lights();
    }

    fn is_animating(&self) -> bool {
        self.animate
    }

    fn controls(&self) -> Vec<Control> {
        vec![
            Control::slider(
                "strength",
                "SSS strength",
                self.strength,
                STRENGTH_RANGE.0,
                STRENGTH_RANGE.1,
            ),
            Control::slider(
                "radius",
                "Scatter radius",
                self.radius,
                RADIUS_RANGE.0,
                RADIUS_RANGE.1,
            ),
            Control::slider(
                "profile",
                "Warm ↔ Jade",
                self.profile,
                PROFILE_RANGE.0,
                PROFILE_RANGE.1,
            ),
            Control::slider(
                "backlight",
                "Backlight",
                self.backlight,
                BACKLIGHT_RANGE.0,
                BACKLIGHT_RANGE.1,
            ),
            Control::slider(
                "depth-threshold",
                "Edge guard",
                self.depth_threshold,
                DEPTH_THRESHOLD_RANGE.0,
                DEPTH_THRESHOLD_RANGE.1,
            ),
            Control::toggle("animate", "Gentle motion", self.animate),
        ]
    }

    fn apply(&mut self, control: &str, input: ControlInput<'_>) {
        match (control, input) {
            ("strength", ControlInput::Slider(v)) if v.is_finite() => {
                self.strength = v.clamp(STRENGTH_RANGE.0, STRENGTH_RANGE.1);
            }
            ("radius", ControlInput::Slider(v)) if v.is_finite() => {
                self.radius = v.clamp(RADIUS_RANGE.0, RADIUS_RANGE.1);
            }
            ("profile", ControlInput::Slider(v)) if v.is_finite() => {
                self.profile = v.clamp(PROFILE_RANGE.0, PROFILE_RANGE.1);
            }
            ("backlight", ControlInput::Slider(v)) if v.is_finite() => {
                self.backlight = v.clamp(BACKLIGHT_RANGE.0, BACKLIGHT_RANGE.1);
                self.sync_lights();
            }
            ("depth-threshold", ControlInput::Slider(v)) if v.is_finite() => {
                self.depth_threshold = v.clamp(DEPTH_THRESHOLD_RANGE.0, DEPTH_THRESHOLD_RANGE.1);
            }
            ("animate", ControlInput::Toggle(on)) => {
                self.animate = on;
                self.sync_lights();
            }
            _ => {}
        }
    }

    fn readouts(&self) -> Vec<Readout> {
        let falloff = profile_falloff(self.profile);
        let profile_label = if self.profile < 0.33 {
            "Warm Wax"
        } else if self.profile < 0.67 {
            "Marble Blend"
        } else {
            "Emerald Jade"
        };
        vec![
            Readout::new("Profile", profile_label),
            Readout::new(
                "Falloff",
                format!("{:.2} / {:.2} / {:.2}", falloff[0], falloff[1], falloff[2]),
            ),
            Readout::new("Backlight", format!("{:.1}×", self.backlight)),
        ]
    }

    fn anti_aliasing(&self) -> Option<AntiAliasing> {
        Some(AntiAliasing::Fxaa)
    }

    fn tone_mapping(&self) -> Option<FeatureToneMapping> {
        Some(FeatureToneMapping::AgX)
    }

    fn subsurface(&self) -> Option<FeatureSubsurface> {
        Some(FeatureSubsurface {
            enabled: self.strength > 0.0,
            strength: self.strength,
            radius: self.radius,
            falloff: profile_falloff(self.profile),
            depth_threshold: self.depth_threshold,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn subsurface_scene_controls_and_profile_work() {
        let mut s = SubsurfaceSss::new();
        let sss = s.subsurface().expect("subsurface config");
        assert!(sss.enabled);
        assert!(sss.falloff[0] > sss.falloff[1]);

        s.apply("profile", ControlInput::Slider(1.0));
        let jade = s.subsurface().expect("jade config");
        assert!(jade.falloff[1] > jade.falloff[0]);

        s.apply("strength", ControlInput::Slider(0.0));
        assert!(!s.subsurface().expect("disabled config").enabled);

        s.apply("animate", ControlInput::Toggle(false));
        assert!(!s.is_animating());
    }
}
