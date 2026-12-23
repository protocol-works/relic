//! Feature scene `rain-storm`: moody twilight stone courtyard with warm glowing lanterns,
//! dark slate flagstones, and sheltered stone arches demonstrating the opt-in single-pass HDR
//! `weather-rain` stage (`RainConfig`): world-space expanding raindrop ripples, porous albedo
//! darkening, wet sky-sheen specular, and multi-layer depth-occluded parallax rain streaks.

use std::f32::consts::{FRAC_PI_2, PI};

use relic_core::glam::{Quat, Vec3};
use relic_core::math::hash;
use relic_core::{
    AmbientLight, BoxGeometry, CylinderGeometry, DirectionalLight, Fog, HemisphereLight, Mesh,
    PlaneGeometry, PointLight, Scene, SphereGeometry, StandardMaterial, Texture2D,
};

use super::{
    Control, ControlInput, FeatureInfo, FeatureRain, FeatureScene, FeatureToneMapping, Readout,
};
use crate::perf::CameraPreset;

const BACKGROUND_HEX: u32 = 0x0a101b;
const SIDE: u32 = 256;

const INTENSITY_RANGE: (f32, f32) = (0.0, 1.6);
const WIND_SLANT_RANGE: (f32, f32) = (-0.6, 0.6);
const RIPPLE_SPEED_RANGE: (f32, f32) = (0.2, 2.5);
const WETNESS_RANGE: (f32, f32) = (0.0, 1.0);
const STREAK_OPACITY_RANGE: (f32, f32) = (0.0, 1.2);

const DEFAULT_INTENSITY: f32 = 1.0;
const DEFAULT_WIND_SLANT: f32 = 0.24;
const DEFAULT_RIPPLE_SPEED: f32 = 1.15;
const DEFAULT_WETNESS: f32 = 0.85;
const DEFAULT_STREAK_OPACITY: f32 = 0.72;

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

/// Procedural `4 × 4` dark slate courtyard flagstones with recessed mortar joints and grain.
fn slate_flagstone_textures() -> (Texture2D, Texture2D, Texture2D) {
    let tile = SIDE / 4;
    let mut albedo = Vec::with_capacity((SIDE * SIDE * 4) as usize);
    let mut roughness = Vec::with_capacity((SIDE * SIDE * 4) as usize);
    let mut height = Vec::with_capacity((SIDE * SIDE) as usize);

    for y in 0..SIDE {
        for x in 0..SIDE {
            let ty = (y / tile) as i32;
            let stagger = if ty % 2 == 0 { 0 } else { tile / 2 };
            let sx = (x + stagger) % SIDE;
            let stx = (sx / tile) as i32;
            let (lx, ly) = ((sx % tile) as f32 + 0.5, (y % tile) as f32 + 0.5);
            let to_joint = lx.min(tile as f32 - lx).min(ly.min(tile as f32 - ly)) - 2.2;
            let id = stx + ty * 7;

            let grain = fbm(x, y, 12, 3, 41);
            let basin = fbm(x, y, 3, 2, 17);
            let bevel = (to_joint / 4.5).clamp(0.0, 1.0);
            let h = if to_joint <= 0.0 {
                0.08
            } else {
                0.08 + bevel * (2.0 - bevel) * (0.45 + grain * 0.35 + basin * 0.2)
            };
            height.push(h);

            let tone = 0.80 + hash(id, 11) * 0.32;
            let slate = [84.0, 94.0, 110.0].map(|c| c * tone * (0.86 + grain * 0.28));
            let mortar = [34.0, 38.0, 46.0];
            let mix_t = ((h - 0.08) * 3.8).clamp(0.0, 1.0);
            for (s, m) in slate.into_iter().zip(mortar) {
                albedo.push((m + (s - m) * mix_t).clamp(0.0, 255.0) as u8);
            }
            albedo.push(255);

            let rough = (0.48 + (1.0 - mix_t) * 0.36 + grain * 0.22).clamp(0.28, 0.96);
            let r_byte = (rough * 255.0).round() as u8;
            roughness.extend_from_slice(&[255, r_byte, 255, 255]);
        }
    }

    (
        Texture2D::from_rgba8(SIDE, SIDE, albedo).with_anisotropy(8),
        normal_map_from_height(&height, 5.5),
        Texture2D::from_linear_rgba8(SIDE, SIDE, roughness).with_anisotropy(8),
    )
}

/// Procedural coursed weathered limestone ashlar for the sheltered courtyard arches.
fn weathered_stone_textures() -> (Texture2D, Texture2D) {
    let course_h = SIDE / 8;
    let block_w = SIDE / 4;
    let mut albedo = Vec::with_capacity((SIDE * SIDE * 4) as usize);
    let mut height = Vec::with_capacity((SIDE * SIDE) as usize);

    for y in 0..SIDE {
        let row = (y / course_h) as i32;
        let offset = if row % 2 == 0 { 0 } else { block_w / 2 };
        let ly = (y % course_h) as f32 + 0.5;
        for x in 0..SIDE {
            let sx = (x + offset) % SIDE;
            let col = (sx / block_w) as i32;
            let lx = (sx % block_w) as f32 + 0.5;
            let edge = lx
                .min(block_w as f32 - lx)
                .min(ly.min(course_h as f32 - ly))
                - 1.6;
            let id = col + row * 11;
            let n = fbm(x, y, 10, 3, 97);
            let edge_t = (edge / 3.5).clamp(0.0, 1.0);
            let h = 0.15 + edge_t * (0.55 + n * 0.30);
            height.push(h);

            let tone = 0.84 + hash(id, 23) * 0.28;
            let stone = [118.0, 114.0, 110.0].map(|c| c * tone * (0.84 + n * 0.30));
            let mortar = [48.0, 48.0, 52.0];
            for (s, m) in stone.into_iter().zip(mortar) {
                albedo.push((m + (s - m) * edge_t).clamp(0.0, 255.0) as u8);
            }
            albedo.push(255);
        }
    }

    (
        Texture2D::from_rgba8(SIDE, SIDE, albedo).with_anisotropy(8),
        normal_map_from_height(&height, 4.2),
    )
}

/// Moody twilight stone courtyard with warm lanterns, dark slate tiles, and sheltered arches.
#[derive(Clone, Debug)]
pub struct RainStorm {
    scene: Scene,
    enabled: bool,
    intensity: f32,
    wind_slant: f32,
    ripple_speed: f32,
    wetness: f32,
    streak_opacity: f32,
    time: f32,
}

impl Default for RainStorm {
    fn default() -> Self {
        Self::new()
    }
}

impl RainStorm {
    /// Registry description of this scene.
    pub const INFO: FeatureInfo = FeatureInfo {
        id: "rain-storm",
        title: "Rain & Wetness",
        summary: "A moody twilight stone courtyard with warm glowing lanterns, dark slate tiles, \
                  and sheltered stone arches showcasing opt-in single-pass HDR rain streaks \
                  (depth-occluded by foreground geometry) and world-space expanding raindrop \
                  ripples with porous darkening and wet sky-sheen.",
        background_hex: BACKGROUND_HEX,
        home: CameraPreset {
            focus: Vec3::new(0.0, 1.25, -1.4),
            yaw: 0.22,
            pitch: 0.19,
            distance: 7.4,
            fov_y: 0.74,
        },
    };

    /// Builds the twilight courtyard scene with default storm parameters.
    pub fn new() -> Self {
        let mut demo = Self {
            scene: Scene::new(),
            enabled: true,
            intensity: DEFAULT_INTENSITY,
            wind_slant: DEFAULT_WIND_SLANT,
            ripple_speed: DEFAULT_RIPPLE_SPEED,
            wetness: DEFAULT_WETNESS,
            streak_opacity: DEFAULT_STREAK_OPACITY,
            time: 0.0,
        };
        demo.build_scene();
        demo
    }

    fn build_scene(&mut self) {
        let mut scene = Scene::new()
            .with_background(BACKGROUND_HEX)
            .with_ambient_light(AmbientLight::new(0x1f2d45, 0.28))
            .with_hemisphere_light(HemisphereLight::new(0x2a3f66, 0x0f1522, 0.48))
            .with_directional_light(
                DirectionalLight::new(Vec3::new(-0.42, 0.72, -0.55).normalize(), 0.72)
                    .with_color_hex(0x9ab8e8)
                    .with_cast_shadow(true),
            )
            .with_fog(Fog::new(0x0b1220, 10.0, 42.0));
        scene.studio_fill_intensity = 0.0;

        let (slate_alb, slate_norm, slate_rough) = slate_flagstone_textures();
        let slate_alb_id = scene.add_texture(slate_alb);
        let slate_norm_id = scene.add_texture(slate_norm);
        let slate_rough_id = scene.add_texture(slate_rough);

        let (stone_alb, stone_norm) = weathered_stone_textures();
        let stone_alb_id = scene.add_texture(stone_alb);
        let stone_norm_id = scene.add_texture(stone_norm);

        let floor_mat = StandardMaterial::new([1.0; 3], 0.04, 0.65)
            .with_albedo_map(slate_alb_id)
            .with_normal_map(slate_norm_id)
            .with_normal_scale(1.1)
            .with_roughness_map(slate_rough_id)
            .with_uv_scale(6.0, 6.5)
            .with_rim(0.0);

        let stone_mat = StandardMaterial::new([0.85, 0.87, 0.92], 0.02, 0.76)
            .with_albedo_map(stone_alb_id)
            .with_normal_map(stone_norm_id)
            .with_normal_scale(0.95)
            .with_uv_scale(1.6, 2.2)
            .with_rim(0.0);

        let trim_stone_mat = StandardMaterial::dielectric_hex(0x7c8492, 0.68)
            .with_normal_map(stone_norm_id)
            .with_normal_scale(0.65)
            .with_uv_scale(2.0, 1.0)
            .with_rim(0.0);

        let dark_iron_mat = StandardMaterial::metal_hex(0x1f2329, 0.36);

        let lantern_glow_mat = StandardMaterial::emissive_hex(0xffa63d, 5.8);

        let puddle_slate_mat = StandardMaterial::dielectric_hex(0x647082, 0.28)
            .with_normal_map(slate_norm_id)
            .with_normal_scale(0.45)
            .with_uv_scale(2.0, 2.0)
            .with_rim(0.0);

        // 1. Courtyard slate floor.
        scene.add(
            Mesh::new(PlaneGeometry::new(28.0, 36.0), floor_mat)
                .with_name("Courtyard slate")
                .with_xyz(0.0, 0.0, -7.0),
        );

        // 2. Left & right sheltered stone colonnades with arches (foreground columns provide
        //    clear depth occlusion for mid/far rain streaks).
        let col_zs = [-5.4_f32, -2.4, 0.6, 3.6];
        for side in [-1.0_f32, 1.0_f32] {
            let x = side * 4.35;
            for &z in &col_zs {
                scene.add(
                    Mesh::new(BoxGeometry::new(0.72, 0.34, 0.72), trim_stone_mat)
                        .with_xyz(x, 0.17, z),
                );
                scene.add(
                    Mesh::new(CylinderGeometry::new(0.26, 0.26, 3.4, 16), stone_mat)
                        .with_xyz(x, 2.04, z),
                );
                scene.add(
                    Mesh::new(BoxGeometry::new(0.68, 0.24, 0.68), trim_stone_mat)
                        .with_xyz(x, 3.86, z),
                );
            }

            // Segmented semicircular arches spanning each 3.0 m bay along Z.
            for bay in 0..3 {
                let z_mid = (col_zs[bay] + col_zs[bay + 1]) * 0.5;
                let radius = 1.24_f32;
                let segments = 7_usize;
                for s in 0..segments {
                    let t = (s as f32 + 0.5) / segments as f32;
                    let angle = t * PI;
                    let az = z_mid - angle.cos() * radius;
                    let ay = 3.20 + angle.sin() * radius * 0.72;
                    let rot = Quat::from_rotation_x(angle - FRAC_PI_2);
                    scene.add(
                        Mesh::new(BoxGeometry::new(0.42, 0.36, 0.56), stone_mat)
                            .with_position(Vec3::new(x, ay, az))
                            .with_rotation(rot),
                    );
                }
            }

            // Continuous cornice lintel, sheltered roof overhang, and outer curtain wall.
            scene.add(
                Mesh::new(BoxGeometry::new(0.74, 0.42, 10.6), trim_stone_mat)
                    .with_xyz(x, 4.22, -0.9),
            );
            scene.add(
                Mesh::new(BoxGeometry::new(2.2, 0.18, 10.8), trim_stone_mat).with_xyz(
                    x + side * 0.75,
                    4.52,
                    -0.9,
                ),
            );
            scene.add(
                Mesh::new(BoxGeometry::new(0.45, 4.5, 10.6), stone_mat).with_xyz(
                    x + side * 1.65,
                    2.25,
                    -0.9,
                ),
            );

            // Warm wrought-iron wall lanterns mounted on two columns per side.
            for &lz in &[-2.4_f32, 0.6_f32] {
                let inward = -side;
                let lx = x + inward * 0.52;
                let ly = 2.68;
                scene.add(
                    Mesh::new(BoxGeometry::new(0.46, 0.06, 0.06), dark_iron_mat).with_xyz(
                        x + inward * 0.34,
                        ly + 0.24,
                        lz,
                    ),
                );
                scene.add(
                    Mesh::new(CylinderGeometry::new(0.18, 0.18, 0.08, 6), dark_iron_mat).with_xyz(
                        lx,
                        ly + 0.16,
                        lz,
                    ),
                );
                scene.add(
                    Mesh::new(CylinderGeometry::new(0.12, 0.12, 0.28, 6), lantern_glow_mat)
                        .with_xyz(lx, ly, lz),
                );
                scene.add(
                    Mesh::new(CylinderGeometry::new(0.18, 0.18, 0.08, 6), dark_iron_mat).with_xyz(
                        lx,
                        ly - 0.16,
                        lz,
                    ),
                );
                scene.add(
                    Mesh::new(SphereGeometry::new(0.06, 10), dark_iron_mat).with_xyz(
                        lx,
                        ly + 0.24,
                        lz,
                    ),
                );
                scene.add_point_light(PointLight::new(
                    Vec3::new(lx + inward * 0.12, ly - 0.04, lz),
                    0xffa448,
                    4.2,
                    11.5,
                ));
            }
        }

        // 3. Grand rear stone portal archway opening onto misty twilight distance.
        for side in [-1.0_f32, 1.0_f32] {
            scene.add(
                Mesh::new(BoxGeometry::new(3.2, 4.2, 0.72), stone_mat).with_xyz(
                    side * 3.4,
                    2.1,
                    -6.2,
                ),
            );
        }
        scene.add(
            Mesh::new(BoxGeometry::new(10.8, 0.68, 0.86), trim_stone_mat).with_xyz(0.0, 4.52, -6.2),
        );
        let portal_segments = 11_usize;
        for s in 0..portal_segments {
            let t = (s as f32 + 0.5) / portal_segments as f32;
            let angle = t * PI;
            let ax = -angle.cos() * 1.88;
            let ay = 2.74 + angle.sin() * 1.48;
            let rot = Quat::from_rotation_z(FRAC_PI_2 - angle);
            scene.add(
                Mesh::new(BoxGeometry::new(0.66, 0.42, 0.78), trim_stone_mat)
                    .with_position(Vec3::new(ax, ay, -6.2))
                    .with_rotation(rot),
            );
        }

        // Distant silhouette stone obelisks beyond the rear arch for depth contrast.
        for (mx, mz) in [(-2.6_f32, -13.5_f32), (2.4, -15.0), (0.2, -19.0)] {
            scene.add(
                Mesh::new(BoxGeometry::new(0.85, 6.2, 0.85), trim_stone_mat).with_xyz(mx, 3.1, mz),
            );
        }

        // 4. Central shallow wet stone courtyard basin & flanking bollard lanterns.
        scene.add(
            Mesh::new(CylinderGeometry::new(1.55, 1.62, 0.26, 8), trim_stone_mat)
                .with_xyz(0.0, 0.13, -1.8),
        );
        scene.add(
            Mesh::new(CylinderGeometry::new(1.32, 1.32, 0.04, 8), puddle_slate_mat)
                .with_xyz(0.0, 0.25, -1.8),
        );
        scene.add(
            Mesh::new(CylinderGeometry::new(0.24, 0.28, 0.92, 12), stone_mat)
                .with_xyz(0.0, 0.58, -1.8),
        );
        scene.add(
            Mesh::new(CylinderGeometry::new(0.54, 0.36, 0.14, 12), trim_stone_mat)
                .with_xyz(0.0, 1.08, -1.8),
        );

        for side in [-1.0_f32, 1.0_f32] {
            let bx = side * 2.15;
            let bz = -4.55;
            scene.add(
                Mesh::new(BoxGeometry::new(0.26, 0.72, 0.26), trim_stone_mat)
                    .with_xyz(bx, 0.36, bz),
            );
            scene.add(
                Mesh::new(CylinderGeometry::new(0.12, 0.12, 0.28, 6), lantern_glow_mat)
                    .with_xyz(bx, 0.86, bz),
            );
            scene.add(
                Mesh::new(CylinderGeometry::new(0.18, 0.18, 0.08, 6), dark_iron_mat)
                    .with_xyz(bx, 1.02, bz),
            );
            scene.add_point_light(PointLight::new(Vec3::new(bx, 0.90, bz), 0xff9b38, 3.2, 8.5));
        }

        // Low wet courtyard stone steps leading into the rear archway.
        scene.add(
            Mesh::new(BoxGeometry::new(3.8, 0.14, 0.75), trim_stone_mat).with_xyz(0.0, 0.07, -5.15),
        );

        self.scene = scene;
    }
}

impl FeatureScene for RainStorm {
    fn scene(&self) -> &Scene {
        &self.scene
    }

    fn step(&mut self, dt: f32) {
        if self.enabled && self.intensity > 0.0 && dt.is_finite() && dt > 0.0 {
            self.time += dt;
        }
    }

    fn is_animating(&self) -> bool {
        self.enabled && self.intensity > 0.0
    }

    fn controls(&self) -> Vec<Control> {
        vec![
            Control::toggle("enabled", "Rain & Wetness", self.enabled),
            Control::slider(
                "intensity",
                "Rain intensity",
                self.intensity,
                INTENSITY_RANGE.0,
                INTENSITY_RANGE.1,
            ),
            Control::slider(
                "wind-slant",
                "Wind slant",
                self.wind_slant,
                WIND_SLANT_RANGE.0,
                WIND_SLANT_RANGE.1,
            ),
            Control::slider(
                "ripple-speed",
                "Ripple speed",
                self.ripple_speed,
                RIPPLE_SPEED_RANGE.0,
                RIPPLE_SPEED_RANGE.1,
            ),
            Control::slider(
                "wetness",
                "Surface wetness",
                self.wetness,
                WETNESS_RANGE.0,
                WETNESS_RANGE.1,
            ),
            Control::slider(
                "streak-opacity",
                "Streak opacity",
                self.streak_opacity,
                STREAK_OPACITY_RANGE.0,
                STREAK_OPACITY_RANGE.1,
            ),
        ]
    }

    fn apply(&mut self, control: &str, input: ControlInput<'_>) {
        match (control, input) {
            ("enabled", ControlInput::Toggle(on)) => self.enabled = on,
            ("intensity", ControlInput::Slider(v)) if v.is_finite() => {
                self.intensity = v.clamp(INTENSITY_RANGE.0, INTENSITY_RANGE.1);
            }
            ("wind-slant", ControlInput::Slider(v)) if v.is_finite() => {
                self.wind_slant = v.clamp(WIND_SLANT_RANGE.0, WIND_SLANT_RANGE.1);
            }
            ("ripple-speed", ControlInput::Slider(v)) if v.is_finite() => {
                self.ripple_speed = v.clamp(RIPPLE_SPEED_RANGE.0, RIPPLE_SPEED_RANGE.1);
            }
            ("wetness", ControlInput::Slider(v)) if v.is_finite() => {
                self.wetness = v.clamp(WETNESS_RANGE.0, WETNESS_RANGE.1);
            }
            ("streak-opacity", ControlInput::Slider(v)) if v.is_finite() => {
                self.streak_opacity = v.clamp(STREAK_OPACITY_RANGE.0, STREAK_OPACITY_RANGE.1);
            }
            _ => {}
        }
    }

    fn readouts(&self) -> Vec<Readout> {
        vec![
            Readout::new("Stage", if self.enabled { "HDR Rain" } else { "Off" }),
            Readout::new("Intensity", format!("{:.0}%", self.intensity * 100.0)),
            Readout::new("Wetness", format!("{:.0}%", self.wetness * 100.0)),
        ]
    }

    fn tone_mapping(&self) -> Option<FeatureToneMapping> {
        Some(FeatureToneMapping::AgX)
    }

    fn rain(&self) -> Option<FeatureRain> {
        Some(FeatureRain {
            enabled: self.enabled,
            intensity: self.intensity,
            wind_slant: self.wind_slant,
            ripple_speed: self.ripple_speed,
            wetness: self.wetness,
            streak_opacity: self.streak_opacity,
            time: self.time,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rain_storm_scene_steps_and_updates_controls() {
        let mut demo = RainStorm::new();
        assert!(demo.is_animating());
        let r0 = demo.rain().expect("rain config");
        assert!(r0.enabled);
        assert_eq!(r0.time, 0.0);

        demo.step(2.0);
        let r2 = demo.rain().expect("rain config");
        assert!((r2.time - 2.0).abs() < 1e-6);

        demo.apply("intensity", ControlInput::Slider(1.4));
        demo.apply("wind-slant", ControlInput::Slider(-0.3));
        demo.apply("ripple-speed", ControlInput::Slider(1.8));
        demo.apply("wetness", ControlInput::Slider(0.65));
        demo.apply("streak-opacity", ControlInput::Slider(0.9));
        let r = demo.rain().expect("rain config");
        assert!((r.intensity - 1.4).abs() < 1e-6);
        assert!((r.wind_slant - (-0.3)).abs() < 1e-6);
        assert!((r.ripple_speed - 1.8).abs() < 1e-6);
        assert!((r.wetness - 0.65).abs() < 1e-6);
        assert!((r.streak_opacity - 0.9).abs() < 1e-6);

        demo.apply("enabled", ControlInput::Toggle(false));
        assert!(!demo.is_animating());
    }
}
