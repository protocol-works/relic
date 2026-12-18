//! Feature scene `sky-clouds`: sunlit cliffside stone overlook and archway silhouette framing
//! Relic's analytical Rayleigh+Mie golden-hour sky filled with drifting temporal volumetric
//! clouds (`--features volumetric-clouds`).

use std::f32::consts::PI;

#[cfg(feature = "volumetric-clouds")]
use relic_core::VolumetricCloudConfig;
#[cfg(feature = "volumetric-clouds")]
use relic_core::glam::Vec2;
use relic_core::glam::{Quat, Vec3};
use relic_core::{
    AmbientLight, AtmosphereConfig, BoxGeometry, CylinderGeometry, DirectionalLight,
    HemisphereLight, Mesh, Scene, SphereGeometry, StandardMaterial, TorusGeometry, Transform,
};

use super::{Control, ControlInput, FeatureInfo, FeatureLensFlare, FeatureScene, Readout};
use crate::perf::CameraPreset;

const BACKGROUND_HEX: u32 = 0x26344a;

const COVERAGE_RANGE: (f32, f32) = (0.15, 0.88);
const DENSITY_RANGE: (f32, f32) = (0.25, 2.20);
const SUN_ELEV_RANGE: (f32, f32) = (0.06, 0.90);
const WIND_SPEED_RANGE: (f32, f32) = (0.0, 60.0);
const FLARE_INTENSITY_RANGE: (f32, f32) = (0.0, 1.50);

const DEFAULT_COVERAGE: f32 = 0.54;
const DEFAULT_DENSITY: f32 = 1.05;
const DEFAULT_SUN_ELEV: f32 = 0.22;
const DEFAULT_WIND_SPEED: f32 = 24.0;
const DEFAULT_FLARE_INTENSITY: f32 = 0.28;

/// Sunlit overlook and carved stone archway silhouetted against a Rayleigh+Mie golden-hour sky
/// with drifting temporal volumetric clouds.
#[derive(Clone, Debug)]
pub struct SkyClouds {
    scene: Scene,
    coverage: f32,
    density: f32,
    sun_elevation: f32,
    wind_speed: f32,
    animate: bool,
    lens_flare: bool,
    flare_intensity: f32,
}

impl Default for SkyClouds {
    fn default() -> Self {
        Self::new()
    }
}

impl SkyClouds {
    /// Registry description of this scene.
    pub const INFO: FeatureInfo = FeatureInfo {
        id: "sky-clouds",
        title: "Volumetric Clouds",
        summary: "Temporal half-resolution procedural volumetric clouds (rotated cumulus billows, \
                  Beer-Lambert transmittance, powder attenuation, and dual-lobe \
                  Henyey-Greenstein silver lining) drifting behind a sunlit limestone overlook.",
        background_hex: BACKGROUND_HEX,
        home: CameraPreset {
            focus: Vec3::new(0.0, 2.9, -4.5),
            yaw: 0.06,
            pitch: -0.14,
            distance: 9.6,
            fov_y: 0.72,
        },
    };

    /// Builds the sunlit stone overlook, archway silhouette, golden-hour atmosphere, and clouds.
    pub fn new() -> Self {
        let mut demo = Self {
            scene: Scene::new(),
            coverage: DEFAULT_COVERAGE,
            density: DEFAULT_DENSITY,
            sun_elevation: DEFAULT_SUN_ELEV,
            wind_speed: DEFAULT_WIND_SPEED,
            animate: true,
            lens_flare: true,
            flare_intensity: DEFAULT_FLARE_INTENSITY,
        };
        demo.build_scene();
        demo
    }

    fn sun_direction(&self) -> Vec3 {
        let (sin_e, cos_e) = self.sun_elevation.sin_cos();
        // Place the sun peeking just inside the right side of the stone archway so golden-hour
        // light models the cloud billows in 3D, paints luminous silver-lining edges, and casts
        // crisp anamorphic lens flare & chromatic ghosts across the terrace.
        Vec3::new(0.32 * cos_e, sin_e, -0.95 * cos_e).normalize()
    }

    fn sync_sky_and_clouds(&mut self) {
        let elev_t = ((self.sun_elevation - SUN_ELEV_RANGE.0)
            / (SUN_ELEV_RANGE.1 - SUN_ELEV_RANGE.0))
            .clamp(0.0, 1.0);
        let atmo = if elev_t < 0.45 {
            AtmosphereConfig::golden_hour()
                .with_turbidity(2.8)
                .with_rayleigh(1.45)
                .with_mie_coefficient(0.0045)
                .with_mie_directional_g(0.76)
                .with_exposure(0.68)
        } else {
            AtmosphereConfig::daylight().with_exposure(0.72)
        };
        let sun_hex = if elev_t < 0.45 { 0xffbe74 } else { 0xfff5e4 };
        self.scene.directional_light = DirectionalLight::new(self.sun_direction(), 2.2)
            .with_color_hex(sun_hex)
            .with_csm(3, 48.0)
            .with_cast_shadow(true);
        self.scene.set_atmosphere(Some(atmo));

        #[cfg(feature = "volumetric-clouds")]
        self.scene.set_volumetric_clouds(Some(
            VolumetricCloudConfig::new()
                .with_coverage(self.coverage)
                .with_density(self.density)
                .with_wind_speed(self.wind_speed)
                .with_wind_direction(Vec2::new(0.88, 0.48))
                .with_silver_lining(1.05)
                .with_ambient_scale(1.05),
        ));
    }

    fn build_scene(&mut self) {
        let mut scene = Scene::new()
            .with_background(BACKGROUND_HEX)
            .with_ambient_light(AmbientLight::new(0xd8c8b8, 0.16))
            .with_hemisphere_light(HemisphereLight::new(0x9ec4f0, 0x5c4738, 0.28));
        scene.studio_fill_intensity = 0.0;

        let limestone = StandardMaterial::from_hex(0xcfc4b2).with_roughness(0.88);
        let dark_stone = StandardMaterial::from_hex(0x7c746a).with_roughness(0.92);
        let bronze = StandardMaterial::from_hex(0xc99652)
            .with_metallic(0.88)
            .with_roughness(0.32);

        // Elevated cliffside overlook terrace.
        scene.add(
            Mesh::new(BoxGeometry::new(16.0, 0.6, 12.0), limestone)
                .with_name("OverlookTerrace")
                .with_xyz(0.0, -0.3, -1.5),
        );
        // Stepping plinth border.
        scene.add(
            Mesh::new(BoxGeometry::new(16.8, 0.35, 12.8), dark_stone)
                .with_name("TerraceLip")
                .with_xyz(0.0, -0.68, -1.5),
        );

        // Grand stone archway piers framing the golden-hour cloud vista.
        let arch_z = -4.2_f32;
        let half_span = 3.1_f32;
        let pier_h = 3.9_f32;
        for (name, sign) in [("LeftPier", -1.0_f32), ("RightPier", 1.0_f32)] {
            let x = sign * half_span;
            scene.add(
                Mesh::new(BoxGeometry::new(1.15, 0.55, 1.35), dark_stone)
                    .with_name(format!("{name}Base"))
                    .with_xyz(x, 0.275, arch_z),
            );
            scene.add(
                Mesh::new(BoxGeometry::new(0.88, pier_h, 1.05), limestone)
                    .with_name(name)
                    .with_xyz(x, 0.55 + pier_h * 0.5, arch_z),
            );
            scene.add(
                Mesh::new(BoxGeometry::new(1.12, 0.28, 1.28), dark_stone)
                    .with_name(format!("{name}Capital"))
                    .with_xyz(x, 0.55 + pier_h + 0.14, arch_z),
            );
        }

        // Segmented semicircular stone arch voussoirs spanning between the two piers.
        let arch_center_y = 0.55 + pier_h + 0.28;
        let segs = 13_usize;
        for i in 0..segs {
            let t = (i as f32 + 0.5) / segs as f32;
            let angle = PI * (1.0 - t);
            let x = angle.cos() * half_span;
            let y = arch_center_y + angle.sin() * (half_span * 0.58);
            let tangent_angle = angle - PI * 0.5;
            scene.add(
                Mesh::new(BoxGeometry::new(0.84, 0.62, 1.02), limestone)
                    .with_name(format!("ArchVoussoir{i}"))
                    .with_transform(
                        Transform::from_xyz(x, y, arch_z)
                            .with_rotation(Quat::from_rotation_z(tangent_angle)),
                    ),
            );
        }

        // Low cliffside stone balustrade flanking the archway.
        for (side_name, sign) in [("Left", -1.0_f32), ("Right", 1.0_f32)] {
            let rail_x = sign * 5.65;
            scene.add(
                Mesh::new(BoxGeometry::new(4.1, 0.18, 0.42), dark_stone)
                    .with_name(format!("{side_name}BalustradeTop"))
                    .with_xyz(rail_x, 1.02, arch_z),
            );
            scene.add(
                Mesh::new(BoxGeometry::new(4.1, 0.20, 0.48), dark_stone)
                    .with_name(format!("{side_name}BalustradeBase"))
                    .with_xyz(rail_x, 0.10, arch_z),
            );
            for b in 0..5 {
                let bx = sign * (4.05 + b as f32 * 0.80);
                scene.add(
                    Mesh::new(CylinderGeometry::uniform(0.085, 0.78, 12), limestone)
                        .with_name(format!("{side_name}Baluster{b}"))
                        .with_xyz(bx, 0.58, arch_z),
                );
            }
        }

        // Bronze armillary sundial on a stone pedestal off-center on the terrace.
        let dial_x = -1.65_f32;
        let dial_z = -1.45_f32;
        scene.add(
            Mesh::new(CylinderGeometry::uniform(0.32, 1.05, 16), dark_stone)
                .with_name("SundialPedestal")
                .with_xyz(dial_x, 0.525, dial_z),
        );
        scene.add(
            Mesh::new(TorusGeometry::new(0.42, 0.028, 12, 32), bronze)
                .with_name("ArmillaryOuter")
                .with_transform(Transform::from_xyz(dial_x, 1.52, dial_z).with_rotation(
                    Quat::from_euler(relic_core::glam::EulerRot::YXZ, 0.4, 0.35, 0.0),
                )),
        );
        scene.add(
            Mesh::new(TorusGeometry::new(0.34, 0.024, 12, 28), bronze)
                .with_name("ArmillaryInner")
                .with_transform(Transform::from_xyz(dial_x, 1.52, dial_z).with_rotation(
                    Quat::from_euler(relic_core::glam::EulerRot::YXZ, -0.7, 1.15, 0.2),
                )),
        );
        scene.add(
            Mesh::new(SphereGeometry::new(0.07, 16), bronze)
                .with_name("ArmillaryCore")
                .with_xyz(dial_x, 1.52, dial_z),
        );

        self.scene = scene;
        self.sync_sky_and_clouds();
    }
}

impl FeatureScene for SkyClouds {
    fn scene(&self) -> &Scene {
        &self.scene
    }

    fn step(&mut self, dt: f32) {
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }
        if self.animate {
            self.scene.time += dt;
        }
    }

    fn is_animating(&self) -> bool {
        self.animate
    }

    fn controls(&self) -> Vec<Control> {
        vec![
            Control::slider(
                "coverage",
                "Coverage",
                self.coverage,
                COVERAGE_RANGE.0,
                COVERAGE_RANGE.1,
            ),
            Control::slider(
                "density",
                "Density",
                self.density,
                DENSITY_RANGE.0,
                DENSITY_RANGE.1,
            ),
            Control::slider(
                "sun-elevation",
                "Sun elevation",
                self.sun_elevation,
                SUN_ELEV_RANGE.0,
                SUN_ELEV_RANGE.1,
            ),
            Control::slider(
                "wind-speed",
                "Wind speed",
                self.wind_speed,
                WIND_SPEED_RANGE.0,
                WIND_SPEED_RANGE.1,
            ),
            Control::toggle("lens-flare", "Lens flare", self.lens_flare),
            Control::slider(
                "flare-intensity",
                "Flare intensity",
                self.flare_intensity,
                FLARE_INTENSITY_RANGE.0,
                FLARE_INTENSITY_RANGE.1,
            ),
            Control::toggle("animate", "Drift clouds", self.animate),
        ]
    }

    fn apply(&mut self, id: &str, input: ControlInput<'_>) {
        match (id, input) {
            ("coverage", ControlInput::Slider(v)) if v.is_finite() => {
                self.coverage = v.clamp(COVERAGE_RANGE.0, COVERAGE_RANGE.1);
                self.sync_sky_and_clouds();
            }
            ("density", ControlInput::Slider(v)) if v.is_finite() => {
                self.density = v.clamp(DENSITY_RANGE.0, DENSITY_RANGE.1);
                self.sync_sky_and_clouds();
            }
            ("sun-elevation", ControlInput::Slider(v)) if v.is_finite() => {
                self.sun_elevation = v.clamp(SUN_ELEV_RANGE.0, SUN_ELEV_RANGE.1);
                self.sync_sky_and_clouds();
            }
            ("wind-speed", ControlInput::Slider(v)) if v.is_finite() => {
                self.wind_speed = v.clamp(WIND_SPEED_RANGE.0, WIND_SPEED_RANGE.1);
                self.sync_sky_and_clouds();
            }
            ("lens-flare", ControlInput::Toggle(on)) => {
                self.lens_flare = on;
            }
            ("flare-intensity", ControlInput::Slider(v)) if v.is_finite() => {
                self.flare_intensity = v.clamp(FLARE_INTENSITY_RANGE.0, FLARE_INTENSITY_RANGE.1);
            }
            ("animate", ControlInput::Toggle(on)) => {
                self.animate = on;
            }
            _ => {}
        }
    }

    fn lens_flare(&self) -> Option<FeatureLensFlare> {
        Some(FeatureLensFlare {
            enabled: self.lens_flare,
            intensity: self.flare_intensity,
            threshold: 2.6,
            ghost_count: 5,
            ghost_dispersal: 0.38,
            halo_width: 0.44,
            anamorphic_stretch: 0.65,
            chromatic_distortion: 2.6,
        })
    }

    fn readouts(&self) -> Vec<Readout> {
        vec![
            Readout::new("Coverage", format!("{:.0}%", self.coverage * 100.0)),
            Readout::new("Sun", format!("{:.0}°", self.sun_elevation.to_degrees())),
            Readout::new("Wind", format!("{:.0} m/s", self.wind_speed)),
            Readout::new(
                "Flare",
                if self.lens_flare {
                    format!("{:.0}%", self.flare_intensity * 100.0)
                } else {
                    "Off".to_string()
                },
            ),
        ]
    }
}
