//! Feature scene `dust-motes`: sunlit ruined stone atrium with tall arched clerestory windows
//! casting golden light shafts filled with gently drifting, sparkling GPU-instanced volumetric
//! dust motes (`--features dust-motes`).

use std::f32::consts::PI;

#[cfg(feature = "dust-motes")]
use relic_core::DustMotesConfig;
use relic_core::glam::{Quat, Vec3};
use relic_core::{
    AmbientLight, BoxGeometry, CylinderGeometry, DirectionalLight, HemisphereLight, Mesh,
    PlaneGeometry, Scene, SphereGeometry, SpotLight, StandardMaterial, Texture2D, TextureFilter,
    TextureId, TextureWrap, TorusGeometry,
};

use super::{
    Control, ControlInput, FeatureInfo, FeatureScene, FeatureToneMapping, LightShafts, Readout,
};
use crate::perf::CameraPreset;

const BACKGROUND_HEX: u32 = 0x0b0e14;

const MOTE_COUNT_RANGE: (f32, f32) = (500.0, 25_000.0);
const DRIFT_SPEED_RANGE: (f32, f32) = (0.0, 2.0);
const MOTE_SIZE_RANGE: (f32, f32) = (0.010, 0.080);
const GLOW_INTENSITY_RANGE: (f32, f32) = (0.20, 4.00);

const DEFAULT_MOTE_COUNT: u32 = 6_500;
const DEFAULT_DRIFT_SPEED: f32 = 0.45;
const DEFAULT_MOTE_SIZE: f32 = 0.021;
const DEFAULT_GLOW_INTENSITY: f32 = 1.45;

/// Interior bounds of the ruined atrium volume for both volumetric light shafts and dust motes.
const ATRIUM_BOUNDS_MIN: [f32; 3] = [-4.9, 0.05, -6.2];
const ATRIUM_BOUNDS_MAX: [f32; 3] = [5.4, 5.8, 5.8];

/// Builds a deterministic `256 × 256` weathered ashlar limestone albedo + roughness texture pair
/// for the atrium walls, piers, and flagstone floor.
fn build_weathered_stone_textures(seed: u32, flagstone: bool) -> (Texture2D, Texture2D) {
    const N: usize = 256;
    let mut albedo = vec![0_u8; N * N * 4];
    let mut normal = vec![0_u8; N * N * 4];
    let mut height = vec![0.5_f32; N * N];

    let hash2 = |x: i32, y: i32, s: u32| -> f32 {
        let mut h = (x.wrapping_mul(374_761_393) as u32)
            ^ (y.wrapping_mul(668_265_263) as u32)
            ^ s.wrapping_mul(2_246_822_519);
        h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
        ((h ^ (h >> 16)) & 0x00ff_ffff) as f32 * (1.0 / 16_777_216.0)
    };

    let rows = if flagstone { 6.0_f32 } else { 8.0_f32 };
    let cols = 4.0_f32;

    for py in 0..N {
        let v = py as f32 / N as f32;
        let row_f = v * rows;
        let row_i = row_f.floor() as i32;
        let row_local = row_f.fract();

        for px in 0..N {
            let u = px as f32 / N as f32;
            let stagger = if (row_i & 1) != 0 { 0.5 } else { 0.0 };
            let col_f = u * cols + stagger;
            let col_i = col_f.floor() as i32;
            let col_local = col_f.fract();

            let mortar_y = (row_local.min(1.0 - row_local) * rows) < 0.06;
            let mortar_x = (col_local.min(1.0 - col_local) * cols) < 0.055;
            let is_mortar = mortar_x || mortar_y;

            let block_tone = hash2(col_i, row_i, seed);
            let grain_coarse = hash2(px as i32 / 4, py as i32 / 4, seed.wrapping_add(17));
            let grain_fine = hash2(px as i32, py as i32, seed.wrapping_add(91));
            let wear = (u * 12.566).sin() * (v * 9.424).cos() * 0.06;

            let h = if is_mortar {
                0.15 + 0.10 * grain_fine
            } else {
                (0.55 + 0.20 * block_tone + 0.14 * grain_coarse + 0.08 * grain_fine + wear)
                    .clamp(0.0, 1.0)
            };
            height[py * N + px] = h;

            let base_r = if flagstone { 0.34 } else { 0.42 };
            let base_g = if flagstone { 0.31 } else { 0.38 };
            let base_b = if flagstone { 0.27 } else { 0.32 };
            let shade = if is_mortar {
                0.42 + 0.14 * grain_fine
            } else {
                0.76 + 0.26 * block_tone + 0.12 * grain_coarse + 0.06 * grain_fine + wear
            };
            let idx = (py * N + px) * 4;
            albedo[idx] = ((base_r * shade).clamp(0.0, 1.0) * 255.0) as u8;
            albedo[idx + 1] = ((base_g * shade).clamp(0.0, 1.0) * 255.0) as u8;
            albedo[idx + 2] = ((base_b * shade).clamp(0.0, 1.0) * 255.0) as u8;
            albedo[idx + 3] = 255;
        }
    }

    for py in 0..N {
        let ym = (py + N - 1) % N;
        let yp = (py + 1) % N;
        for px in 0..N {
            let xm = (px + N - 1) % N;
            let xp = (px + 1) % N;
            let dx = (height[py * N + xp] - height[py * N + xm]) * 2.2;
            let dy = (height[yp * N + px] - height[ym * N + px]) * 2.2;
            let n = Vec3::new(-dx, -dy, 1.0).normalize();
            let idx = (py * N + px) * 4;
            normal[idx] = ((n.x * 0.5 + 0.5) * 255.0) as u8;
            normal[idx + 1] = ((n.y * 0.5 + 0.5) * 255.0) as u8;
            normal[idx + 2] = ((n.z * 0.5 + 0.5) * 255.0) as u8;
            normal[idx + 3] = 255;
        }
    }

    let albedo_tex = Texture2D::from_rgba8(N as u32, N as u32, albedo)
        .with_wrap(TextureWrap::Repeat)
        .with_filter(TextureFilter::Linear);
    let normal_tex = Texture2D::from_rgba8(N as u32, N as u32, normal)
        .with_wrap(TextureWrap::Repeat)
        .with_filter(TextureFilter::Linear);
    (albedo_tex, normal_tex)
}

/// Sunlit ruined stone atrium with tall arched clerestory windows casting golden light shafts
/// filled with drifting, Mie-sparkling volumetric dust motes.
#[derive(Clone, Debug)]
pub struct DustMotesAtrium {
    scene: Scene,
    mote_count: u32,
    drift_speed: f32,
    mote_size: f32,
    glow_intensity: f32,
    animate: bool,
}

impl Default for DustMotesAtrium {
    fn default() -> Self {
        Self::new()
    }
}

impl DustMotesAtrium {
    /// Registry description of this scene.
    pub const INFO: FeatureInfo = FeatureInfo {
        id: "dust-motes",
        title: "Dust Motes",
        summary: "Zero-buffer GPU-instanced illuminated volumetric dust motes drifting through \
                  golden afternoon sunbeams in a ruined stone atrium — featuring deterministic \
                  curl-like convection drift, depth-buffer soft-fade, Henyey-Greenstein Mie \
                  forward-scatter sparkle, and shadow-map visibility modulation.",
        background_hex: BACKGROUND_HEX,
        home: CameraPreset {
            focus: Vec3::new(-0.6, 2.20, -0.7),
            yaw: 0.34,
            pitch: 0.07,
            distance: 8.6,
            fov_y: 0.70,
        },
    };

    /// Builds the ruined stone atrium, clerestory arched wall, relic pedestal, golden afternoon
    /// sunlight, and volumetric dust motes configuration.
    pub fn new() -> Self {
        let mut demo = Self {
            scene: Scene::new(),
            mote_count: DEFAULT_MOTE_COUNT,
            drift_speed: DEFAULT_DRIFT_SPEED,
            mote_size: DEFAULT_MOTE_SIZE,
            glow_intensity: DEFAULT_GLOW_INTENSITY,
            animate: true,
        };
        demo.build_scene();
        demo
    }

    fn sync_dust_motes(&mut self) {
        #[cfg(feature = "dust-motes")]
        {
            let cfg = DustMotesConfig::new()
                .with_bounds(ATRIUM_BOUNDS_MIN, ATRIUM_BOUNDS_MAX)
                .with_count(self.mote_count)
                .with_mote_size(self.mote_size)
                .with_drift_speed(self.drift_speed)
                .with_glow_intensity(self.glow_intensity)
                .with_tint_hex(0xffe6b8)
                .with_soft_fade_distance(0.38)
                .with_shadow_floor(0.015)
                .with_time(self.scene.time);
            self.scene.set_dust_motes(Some(cfg));
        }
    }

    fn build_scene(&mut self) {
        let (wall_albedo, wall_normal) = build_weathered_stone_textures(0x41a7_0011, false);
        let (floor_albedo, floor_normal) = build_weathered_stone_textures(0x8821_3309, true);

        let wall_tex: TextureId = self.scene.add_texture(wall_albedo);
        let wall_nrm: TextureId = self.scene.add_texture(wall_normal);
        let floor_tex: TextureId = self.scene.add_texture(floor_albedo);
        let floor_nrm: TextureId = self.scene.add_texture(floor_normal);

        let stone_wall = StandardMaterial::default()
            .with_color_hex(0xd8ccb8)
            .with_map(wall_tex)
            .with_normal_map(wall_nrm)
            .with_normal_scale(0.85)
            .with_uv_scale(2.0, 2.0)
            .with_roughness(0.88)
            .with_metallic(0.02);

        let stone_pier = StandardMaterial::default()
            .with_color_hex(0xcfc2ac)
            .with_map(wall_tex)
            .with_normal_map(wall_nrm)
            .with_normal_scale(0.90)
            .with_uv_scale(1.0, 3.0)
            .with_roughness(0.86)
            .with_metallic(0.02);

        let flagstone_mat = StandardMaterial::default()
            .with_color_hex(0xbdb19e)
            .with_map(floor_tex)
            .with_normal_map(floor_nrm)
            .with_normal_scale(0.95)
            .with_uv_scale(5.0, 5.0)
            .with_roughness(0.78)
            .with_metallic(0.03);

        let bronze_mat = StandardMaterial::default()
            .with_color_hex(0x9a7846)
            .with_roughness(0.30)
            .with_metallic(0.88);

        let dark_slate = StandardMaterial::default()
            .with_color_hex(0x4a4d52)
            .with_map(wall_tex)
            .with_normal_map(wall_nrm)
            .with_normal_scale(0.65)
            .with_uv_scale(2.0, 1.0)
            .with_roughness(0.68)
            .with_metallic(0.08);

        // Low golden afternoon sun shining from the left (-X) through the 3 arched clerestory
        // windows into the shadowed atrium.
        let sun_dir = Vec3::new(-0.84, 0.50, -0.20).normalize();
        self.scene = std::mem::take(&mut self.scene)
            .with_background(BACKGROUND_HEX)
            .with_ambient_light(AmbientLight::new(0x222c3c, 0.16))
            .with_hemisphere_light(HemisphereLight::new(0x526b8c, 0x2a2219, 0.28))
            .with_directional_light(
                DirectionalLight::new(sun_dir, 4.6)
                    .with_color_hex(0xffd796)
                    .with_csm(3, 36.0)
                    .with_cast_shadow(true),
            );
        self.scene.environment_intensity = 0.25;
        self.scene.studio_fill_intensity = 0.08;

        // Subtle warm bounce spotlight grazing the central bronze relic inside the middle sunbeam.
        self.scene.add_spot_light(
            SpotLight::look_at(
                Vec3::new(-4.6, 4.5, -0.5),
                Vec3::new(0.4, 0.4, 0.1),
                0xffcf82,
                18.0,
                16.0,
                0.58,
            )
            .with_angles(0.24, 0.58)
            .with_cast_shadow(true),
        );

        // Flagstone atrium floor.
        self.scene.add_mesh(
            Mesh::new(PlaneGeometry::new(18.0, 18.0), flagstone_mat).with_xyz(0.0, 0.0, 0.0),
        );

        // Left clerestory wall at x = -5.2 with 3 tall arched window bays at z = -3.6, 0.0, +3.6.
        // Lower dado sill wall running the full length.
        self.scene.add_mesh(
            Mesh::new(BoxGeometry::new(0.95, 1.35, 14.0), stone_wall).with_xyz(-5.2, 0.675, -0.2),
        );
        // Upper entablature frieze closing the wall above the window arches.
        self.scene.add_mesh(
            Mesh::new(BoxGeometry::new(1.05, 1.55, 14.4), stone_wall).with_xyz(-5.2, 5.45, -0.2),
        );
        // Four heavy masonry piers separating the three window openings.
        let pier_zs = [-5.5, -1.85, 1.85, 5.5];
        for &pz in &pier_zs {
            self.scene.add_mesh(
                Mesh::new(BoxGeometry::new(1.05, 3.65, 1.55), stone_pier).with_xyz(-5.2, 3.15, pz),
            );
            // Capital moulding atop each pier.
            self.scene.add_mesh(
                Mesh::new(BoxGeometry::new(1.28, 0.24, 1.78), stone_pier).with_xyz(-5.2, 4.72, pz),
            );
        }
        // Semi-circular arch spandrel segments framing the top of each clerestory window.
        let window_zs = [-3.675, 0.0, 3.675];
        for &wz in &window_zs {
            // Left and right haunch voussoirs narrowing the top of each opening into an arch.
            for &side in &[-1.0_f32, 1.0_f32] {
                self.scene.add_mesh(
                    Mesh::new(BoxGeometry::new(0.96, 0.62, 0.55), stone_pier)
                        .with_xyz(-5.2, 4.46, wz + side * 0.88)
                        .with_rotation(Quat::from_rotation_x(side * 0.42)),
                );
            }
            // Sloped limestone window sill.
            self.scene.add_mesh(
                Mesh::new(BoxGeometry::new(1.16, 0.14, 2.2), stone_pier).with_xyz(-5.15, 1.38, wz),
            );
        }

        // Back apse wall (z = -6.8) with recessed pilasters and lintel.
        self.scene.add_mesh(
            Mesh::new(BoxGeometry::new(13.6, 6.6, 0.9), stone_wall).with_xyz(0.8, 3.3, -6.8),
        );
        for &px in &[-2.4, 2.4] {
            self.scene.add_mesh(
                Mesh::new(BoxGeometry::new(0.85, 6.2, 0.65), stone_pier).with_xyz(px, 3.1, -6.15),
            );
        }

        // Right enclosure wall (x = 6.2) keeping the far side shadowed for rich contrast.
        self.scene.add_mesh(
            Mesh::new(BoxGeometry::new(0.9, 6.4, 14.0), stone_wall).with_xyz(6.2, 3.2, -0.2),
        );

        // Coffered roof slabs covering the atrium (with one weathered skylight gap at the back
        // right so the roof reads as an ancient ruin while blocking direct top-down sun).
        self.scene.add_mesh(
            Mesh::new(BoxGeometry::new(12.8, 0.65, 14.8), stone_wall).with_xyz(0.5, 6.35, -0.2),
        );
        // Transverse stone ceiling beams casting crisp interior ribs.
        for &bz in &[-4.4, -1.6, 1.2, 4.0] {
            self.scene.add_mesh(
                Mesh::new(BoxGeometry::new(11.2, 0.48, 0.52), stone_pier).with_xyz(0.5, 5.88, bz),
            );
        }

        // Interior freestanding fluted colonnade along x = 3.8 framing the right side of the
        // atrium without obstructing the central sunlit bronze relic.
        for &cz in &[-3.6, 0.0, 3.6] {
            // Plinth base.
            self.scene.add_mesh(
                Mesh::new(BoxGeometry::new(0.92, 0.28, 0.92), stone_pier).with_xyz(3.8, 0.14, cz),
            );
            // Column shaft.
            self.scene.add_mesh(
                Mesh::new(CylinderGeometry::uniform(0.32, 5.3, 20), stone_pier)
                    .with_xyz(3.8, 2.93, cz),
            );
            // Column capital.
            self.scene.add_mesh(
                Mesh::new(BoxGeometry::new(0.88, 0.26, 0.88), stone_pier).with_xyz(3.8, 5.65, cz),
            );
        }

        // Central travertine altar pedestal sitting directly in the middle clerestory sunbeam.
        self.scene.add_mesh(
            Mesh::new(BoxGeometry::new(1.55, 0.22, 1.55), dark_slate).with_xyz(0.15, 0.11, -0.35),
        );
        self.scene.add_mesh(
            Mesh::new(BoxGeometry::new(1.05, 1.05, 1.05), stone_pier).with_xyz(0.15, 0.74, -0.35),
        );
        self.scene.add_mesh(
            Mesh::new(BoxGeometry::new(1.26, 0.16, 1.26), dark_slate).with_xyz(0.15, 1.34, -0.35),
        );

        // Ancient patinated bronze armillary relic resting on the sunlit pedestal.
        self.scene.add_mesh(
            Mesh::new(SphereGeometry::new(0.34, 32), bronze_mat).with_xyz(0.15, 1.98, -0.35),
        );
        self.scene.add_mesh(
            Mesh::new(TorusGeometry::new(0.62, 0.036, 16, 48), bronze_mat)
                .with_xyz(0.15, 1.98, -0.35)
                .with_rotation(Quat::from_rotation_x(0.65) * Quat::from_rotation_z(0.32)),
        );
        self.scene.add_mesh(
            Mesh::new(TorusGeometry::new(0.50, 0.028, 16, 48), bronze_mat)
                .with_xyz(0.15, 1.98, -0.35)
                .with_rotation(Quat::from_rotation_y(0.95) * Quat::from_rotation_x(-0.48)),
        );
        self.scene.add_mesh(
            Mesh::new(CylinderGeometry::uniform(0.06, 0.56, 16), bronze_mat)
                .with_xyz(0.15, 1.66, -0.35),
        );

        // Fallen column drum + stone rubble block on the foreground flagstone floor for scale
        // and crisp depth-buffer soft-fade testing right in the sunbeams.
        self.scene.add_mesh(
            Mesh::new(CylinderGeometry::uniform(0.34, 1.45, 20), stone_pier)
                .with_xyz(-1.9, 0.34, 2.35)
                .with_rotation(Quat::from_rotation_y(0.55) * Quat::from_rotation_z(PI * 0.5)),
        );
        self.scene.add_mesh(
            Mesh::new(BoxGeometry::new(0.75, 0.42, 0.62), stone_pier)
                .with_xyz(-2.85, 0.21, 1.35)
                .with_rotation(Quat::from_rotation_y(-0.35)),
        );

        self.sync_dust_motes();
    }
}

impl FeatureScene for DustMotesAtrium {
    fn scene(&self) -> &Scene {
        &self.scene
    }

    fn step(&mut self, dt: f32) {
        if !self.animate || !dt.is_finite() || dt <= 0.0 {
            return;
        }
        self.scene.time += dt;
        self.sync_dust_motes();
    }

    fn is_animating(&self) -> bool {
        self.animate
    }

    fn light_shafts(&self) -> Option<LightShafts> {
        Some(LightShafts {
            intensity: 0.85,
            density: 0.048,
            max_distance: 22.0,
            anisotropy: 0.72,
            bounds: Some((ATRIUM_BOUNDS_MIN, ATRIUM_BOUNDS_MAX)),
        })
    }

    fn tone_mapping(&self) -> Option<FeatureToneMapping> {
        Some(FeatureToneMapping::AgX)
    }

    fn controls(&self) -> Vec<Control> {
        vec![
            Control::slider(
                "mote-count",
                "Mote count",
                self.mote_count as f32,
                MOTE_COUNT_RANGE.0,
                MOTE_COUNT_RANGE.1,
            ),
            Control::slider(
                "drift-speed",
                "Drift speed",
                self.drift_speed,
                DRIFT_SPEED_RANGE.0,
                DRIFT_SPEED_RANGE.1,
            ),
            Control::slider(
                "mote-size",
                "Mote size",
                self.mote_size,
                MOTE_SIZE_RANGE.0,
                MOTE_SIZE_RANGE.1,
            ),
            Control::slider(
                "glow-intensity",
                "Glow intensity",
                self.glow_intensity,
                GLOW_INTENSITY_RANGE.0,
                GLOW_INTENSITY_RANGE.1,
            ),
            Control::toggle("animate", "Animate drift", self.animate),
        ]
    }

    fn readouts(&self) -> Vec<Readout> {
        vec![
            Readout::new("Motes", format!("{} active", self.mote_count)),
            Readout::new("Drift", format!("{:.2}×", self.drift_speed)),
        ]
    }

    fn apply(&mut self, id: &str, input: ControlInput<'_>) {
        match (id, input) {
            ("mote-count", ControlInput::Slider(v)) if v.is_finite() => {
                self.mote_count = v.clamp(MOTE_COUNT_RANGE.0, MOTE_COUNT_RANGE.1).round() as u32;
                self.sync_dust_motes();
            }
            ("drift-speed", ControlInput::Slider(v)) if v.is_finite() => {
                self.drift_speed = v.clamp(DRIFT_SPEED_RANGE.0, DRIFT_SPEED_RANGE.1);
                self.sync_dust_motes();
            }
            ("mote-size", ControlInput::Slider(v)) if v.is_finite() => {
                self.mote_size = v.clamp(MOTE_SIZE_RANGE.0, MOTE_SIZE_RANGE.1);
                self.sync_dust_motes();
            }
            ("glow-intensity", ControlInput::Slider(v)) if v.is_finite() => {
                self.glow_intensity = v.clamp(GLOW_INTENSITY_RANGE.0, GLOW_INTENSITY_RANGE.1);
                self.sync_dust_motes();
            }
            ("animate", ControlInput::Toggle(on)) => {
                self.animate = on;
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dust_motes_scene_steps_and_updates_controls() {
        let mut demo = DustMotesAtrium::new();
        assert_eq!(DustMotesAtrium::INFO.id, "dust-motes");
        assert!(demo.light_shafts().is_some());
        assert!(demo.is_animating());
        demo.step(0.5);
        assert!((demo.scene().time - 0.5).abs() < 1e-6);

        demo.apply("mote-count", ControlInput::Slider(12_000.0));
        demo.apply("drift-speed", ControlInput::Slider(0.90));
        demo.apply("mote-size", ControlInput::Slider(0.045));
        demo.apply("glow-intensity", ControlInput::Slider(2.40));
        demo.apply("animate", ControlInput::Toggle(false));
        assert!(!demo.is_animating());
        demo.step(0.5);
        assert!((demo.scene().time - 0.5).abs() < 1e-6);
        #[cfg(feature = "dust-motes")]
        {
            let cfg = demo.scene().dust_motes().expect("dust motes attached");
            assert_eq!(cfg.count, 12_000);
            assert!((cfg.drift_speed - 0.90).abs() < 1e-5);
            assert!((cfg.mote_size - 0.045).abs() < 1e-5);
            assert!((cfg.glow_intensity - 2.40).abs() < 1e-5);
        }
    }
}
