//! Feature scene `aerial-gtso`: vaulted obsidian-and-bronze observatory loggia opening onto a
//! 1.5 km mountain valley vista, showcasing compact octahedral Bent Normals + Jiménez 2016
//! Ground-Truth Specular Occlusion (`GTSO`) in the shadowed glossy foreground crevices and the
//! Hillaire 2020 `32 × 32 × 32` `Rgba16Float` Rayleigh + Mie Aerial Perspective Volume LUT across
//! the receding valley ridges (`--features aerial-perspective`).

#[cfg(feature = "aerial-perspective")]
use relic_core::AerialPerspectiveConfig;
use relic_core::glam::{Quat, Vec3};
use relic_core::{
    AmbientLight, AtmosphereConfig, BoxGeometry, Camera, CylinderGeometry, DirectionalLight, Mesh,
    Scene, SphereGeometry, StandardMaterial, TorusGeometry, Transform,
};

use super::{Control, ControlInput, FeatureInfo, FeatureScene, FeatureSsao, Gesture, Readout};
use crate::perf::CameraPreset;

const BACKGROUND_HEX: u32 = 0x182232;

const SUN_ELEV_RANGE: (f32, f32) = (0.05, 1.05);
const TURBIDITY_RANGE: (f32, f32) = (1.2, 12.0);
const AERIAL_DIST_RANGE: (f32, f32) = (250.0, 3200.0);
const GTSO_RANGE: (f32, f32) = (0.0, 1.0);

const DEFAULT_SUN_ELEV: f32 = 0.22;
const DEFAULT_TURBIDITY: f32 = 3.8;
const DEFAULT_AERIAL_DIST: f32 = 1200.0;
const DEFAULT_GTSO_STRENGTH: f32 = 1.0;

const DEFAULT_ORBIT_YAW: f32 = 0.0;
const DEFAULT_ORBIT_PITCH: f32 = 0.03;
const DEFAULT_ORBIT_DIST: f32 = 8.4;

/// Roofed glossy loggia with deep bronze/obsidian crevices framing a multi-ridge mountain vista.
#[derive(Clone, Debug)]
pub struct AerialGtso {
    scene: Scene,
    bent_gtso: bool,
    gtso_strength: f32,
    aerial_enabled: bool,
    sun_elevation: f32,
    turbidity: f32,
    aerial_distance: f32,
    orbit_yaw: f32,
    orbit_pitch: f32,
    orbit_distance: f32,
    orbit_focus: Vec3,
}

impl Default for AerialGtso {
    fn default() -> Self {
        Self::new()
    }
}

impl AerialGtso {
    /// Registry description of this scene.
    pub const INFO: FeatureInfo = FeatureInfo {
        id: "aerial-gtso",
        title: "Aerial & GTSO",
        summary: "A shadowed obsidian-and-bronze loggia demonstrates octahedral bent-normal IBL \
                  steering and Jiménez Ground-Truth Specular Occlusion in glossy crevices, \
                  opening onto layered valley ridges veiled by a cached 32×32×32 Hillaire 2020 \
                  Rayleigh+Mie aerial-perspective volume LUT.",
        background_hex: BACKGROUND_HEX,
        home: CameraPreset {
            focus: Vec3::new(0.0, 1.55, -5.8),
            yaw: DEFAULT_ORBIT_YAW,
            pitch: DEFAULT_ORBIT_PITCH,
            distance: DEFAULT_ORBIT_DIST,
            fov_y: 0.72,
        },
    };

    /// Builds the vaulted loggia crevices and 1.5 km receding valley vista.
    pub fn new() -> Self {
        let mut demo = Self {
            scene: Scene::new(),
            bent_gtso: true,
            gtso_strength: DEFAULT_GTSO_STRENGTH,
            aerial_enabled: true,
            sun_elevation: DEFAULT_SUN_ELEV,
            turbidity: DEFAULT_TURBIDITY,
            aerial_distance: DEFAULT_AERIAL_DIST,
            orbit_yaw: DEFAULT_ORBIT_YAW,
            orbit_pitch: DEFAULT_ORBIT_PITCH,
            orbit_distance: DEFAULT_ORBIT_DIST,
            orbit_focus: Self::INFO.home.focus,
        };
        demo.build_scene();
        demo
    }

    fn sun_direction(&self) -> Vec3 {
        let (sin_e, cos_e) = self.sun_elevation.sin_cos();
        // Oblique golden-hour sun raking across the valley ridges from outside the direct portal
        // window so the foreground loggia crevices stay shadowed and lit by sky IBL.
        Vec3::new(0.68 * cos_e, sin_e, -0.733 * cos_e).normalize()
    }

    fn sync_atmosphere(&mut self) {
        let elev_t = ((self.sun_elevation - SUN_ELEV_RANGE.0)
            / (SUN_ELEV_RANGE.1 - SUN_ELEV_RANGE.0))
            .clamp(0.0, 1.0);
        let base = if elev_t < 0.42 {
            AtmosphereConfig::golden_hour()
                .with_rayleigh(1.42)
                .with_mie_coefficient(0.0055)
                .with_mie_directional_g(0.76)
                .with_exposure(0.74)
        } else {
            AtmosphereConfig::daylight()
                .with_rayleigh(1.20)
                .with_mie_coefficient(0.0045)
                .with_mie_directional_g(0.75)
                .with_exposure(0.80)
        };
        let base_turbid = base.with_turbidity(self.turbidity);
        #[cfg(feature = "aerial-perspective")]
        let atmo = {
            // Scale optical density inversely with the user's chosen range so dragging
            // `aerial-distance` visibly sweeps the Rayleigh/Mie veil across the 55 m .. 1480 m ridges.
            let density_scale = (16_500.0 / self.aerial_distance.max(250.0)).clamp(3.0, 64.0);
            base_turbid.with_aerial_perspective(
                AerialPerspectiveConfig::new()
                    .with_enabled(self.aerial_enabled)
                    .with_max_distance(self.aerial_distance)
                    .with_density_scale(density_scale)
                    .with_observer_altitude(80.0)
                    .with_multi_scattering(0.45),
            )
        };
        #[cfg(not(feature = "aerial-perspective"))]
        let atmo = base_turbid;

        let sun_hex = if elev_t < 0.42 { 0xffc482 } else { 0xfff5e6 };
        self.scene.directional_light = DirectionalLight::new(self.sun_direction(), 2.4)
            .with_color_hex(sun_hex)
            .with_csm(4, 180.0)
            .with_cast_shadow(true);
        self.scene.set_atmosphere(Some(atmo));
    }

    fn build_scene(&mut self) {
        let mut scene = Scene::new()
            .with_background(BACKGROUND_HEX)
            .with_ambient_light(AmbientLight::new(0x1f2633, 0.08));
        scene.studio_fill_intensity = 0.0;

        let polished_obsidian = StandardMaterial::from_hex(0x1d2128)
            .with_metallic(0.15)
            .with_roughness(0.12);
        let dark_basalt = StandardMaterial::from_hex(0x2d3138).with_roughness(0.42);
        let gloss_bronze = StandardMaterial::from_hex(0xc99352)
            .with_metallic(0.92)
            .with_roughness(0.14);
        let brushed_steel = StandardMaterial::from_hex(0x9aa4b2)
            .with_metallic(0.88)
            .with_roughness(0.18);

        // Foreground roofed loggia floor (glossy obsidian slab showing grazing crevice reflections).
        scene.add(
            Mesh::new(BoxGeometry::new(14.0, 0.5, 13.0), polished_obsidian)
                .with_name("LoggiaFloor")
                .with_xyz(0.0, -0.25, -2.5),
        );

        // Deep coffered roof slab shading the entire foreground loggia from direct sunlight so
        // interior crevices are lit purely by sky IBL (exposing ceiling/wall sky leaks when GTSO is off).
        scene.add(
            Mesh::new(BoxGeometry::new(16.8, 0.65, 14.4), dark_basalt)
                .with_name("LoggiaRoof")
                .with_xyz(0.0, 4.55, -1.6),
        );
        for beam_i in 0..4 {
            let bz = 1.2 - beam_i as f32 * 2.4;
            scene.add(
                Mesh::new(BoxGeometry::new(13.6, 0.42, 0.48), dark_basalt)
                    .with_name(format!("RoofCofferBeam{beam_i}"))
                    .with_xyz(0.0, 4.08, bz),
            );
        }

        // Flanking recessed alcove walls, glossy plinth crevices, and fluted metallic columns.
        for (side_label, sign) in [("Left", -1.0_f32), ("Right", 1.0_f32)] {
            let wall_x = sign * 5.2;
            scene.add(
                Mesh::new(BoxGeometry::new(0.85, 4.35, 13.6), dark_basalt)
                    .with_name(format!("{side_label}LoggiaWall"))
                    .with_xyz(wall_x, 2.175, -1.5),
            );
            // Glossy stepped dado rail forming tight 90-degree floor-wall crevices.
            scene.add(
                Mesh::new(BoxGeometry::new(0.75, 0.42, 11.0), polished_obsidian)
                    .with_name(format!("{side_label}GlossDado"))
                    .with_xyz(sign * 4.52, 0.21, -2.3),
            );
            scene.add(
                Mesh::new(BoxGeometry::new(0.42, 0.24, 10.8), gloss_bronze)
                    .with_name(format!("{side_label}BronzeTrim"))
                    .with_xyz(sign * 4.12, 0.12, -2.3),
            );

            // Recessed glossy bronze & steel niches along each side wall.
            for idx in 0..3 {
                let nz = -0.6 - idx as f32 * 2.75;
                let col_x = sign * 3.55;
                scene.add(
                    Mesh::new(BoxGeometry::new(0.92, 0.36, 0.92), polished_obsidian)
                        .with_name(format!("{side_label}ColPlinth{idx}"))
                        .with_xyz(col_x, 0.18, nz),
                );
                scene.add(
                    Mesh::new(CylinderGeometry::uniform(0.30, 3.55, 28), gloss_bronze)
                        .with_name(format!("{side_label}BronzeColumn{idx}"))
                        .with_xyz(col_x, 2.12, nz),
                );
                // Tight collar ring & nestled metallic sphere inside the column-wall corner crease.
                scene.add(
                    Mesh::new(TorusGeometry::new(0.34, 0.08, 16, 32), brushed_steel)
                        .with_name(format!("{side_label}CollarRing{idx}"))
                        .with_transform(
                            Transform::from_xyz(col_x, 0.40, nz)
                                .with_rotation(Quat::from_rotation_x(std::f32::consts::FRAC_PI_2)),
                        ),
                );
                scene.add(
                    Mesh::new(SphereGeometry::new(0.34, 32), brushed_steel)
                        .with_name(format!("{side_label}CreviceOrb{idx}"))
                        .with_xyz(sign * 4.18, 0.56, nz + 1.15),
                );
            }
        }

        // Foreground grooved metallic instrument console on the shadowed center-left floor so
        // grazing glossy crevices sit right in the lower third of the camera frame.
        for side in [-1.0_f32, 1.0_f32] {
            let cx = side * 1.85;
            let cz = -3.4;
            scene.add(
                Mesh::new(BoxGeometry::new(1.15, 0.32, 1.55), polished_obsidian)
                    .with_name(format!("AltarBase_{}", if side < 0.0 { "L" } else { "R" }))
                    .with_xyz(cx, 0.16, cz),
            );
            for rib in 0..4 {
                let rx = cx - 0.36 + rib as f32 * 0.24;
                scene.add(
                    Mesh::new(BoxGeometry::new(0.13, 0.28, 1.32), gloss_bronze)
                        .with_name(format!(
                            "CreviceRib_{}_{rib}",
                            if side < 0.0 { "L" } else { "R" }
                        ))
                        .with_xyz(rx, 0.44, cz),
                );
            }
        }

        // Portal lintel framing the open valley vista at `z = -7.8`.
        for (name, sign) in [("PortalPierL", -4.05_f32), ("PortalPierR", 4.05_f32)] {
            scene.add(
                Mesh::new(BoxGeometry::new(0.95, 4.35, 1.05), dark_basalt)
                    .with_name(name)
                    .with_xyz(sign, 2.175, -7.8),
            );
        }
        scene.add(
            Mesh::new(BoxGeometry::new(9.4, 0.72, 1.15), dark_basalt)
                .with_name("PortalHeader")
                .with_xyz(0.0, 4.04, -7.8),
        );

        // Valley floor plane + 7 staggered mountain ridges & monolith watchtowers receding from
        // 55 m out to 1,480 m so the 32×32×32 Aerial Perspective LUT paints unmistakable physical
        // Rayleigh blue-shift and golden-hour Mie depth layering across the vista.
        let valley_stone = StandardMaterial::from_hex(0x303630).with_roughness(0.88);
        let ridge_rock = StandardMaterial::from_hex(0x282d35).with_roughness(0.84);
        let monument_stone = StandardMaterial::from_hex(0x5c564e).with_roughness(0.76);

        scene.add(
            Mesh::new(BoxGeometry::new(3200.0, 2.0, 2200.0), valley_stone)
                .with_name("ValleyFloor")
                .with_cast_shadow(false)
                .with_xyz(0.0, -18.0, -1100.0),
        );

        let ridges: [(f32, f32, f32, f32); 7] = [
            (-55.0, -24.0, 46.0, 19.0),
            (-130.0, 36.0, 96.0, 31.0),
            (-255.0, -58.0, 185.0, 52.0),
            (-455.0, 88.0, 330.0, 88.0),
            (-730.0, -125.0, 560.0, 142.0),
            (-1070.0, 145.0, 920.0, 215.0),
            (-1480.0, -35.0, 1650.0, 310.0),
        ];
        for (i, (rz, rx, width, height)) in ridges.into_iter().enumerate() {
            let yaw = (i as f32 - 3.0) * 0.09;
            scene.add(
                Mesh::new(
                    BoxGeometry::new(width, height * 0.68, width * 0.30),
                    ridge_rock,
                )
                .with_name(format!("ValleyRidge{i}"))
                .with_cast_shadow(false)
                .with_transform(
                    Transform::from_xyz(rx, -18.0 + height * 0.34, rz)
                        .with_rotation(Quat::from_rotation_y(yaw)),
                ),
            );
            // Tapered upper mountain crest + rotated gable peak for natural alpine ridge silhouettes.
            scene.add(
                Mesh::new(
                    BoxGeometry::new(width * 0.56, height * 0.48, width * 0.20),
                    ridge_rock,
                )
                .with_name(format!("ValleyCrest{i}"))
                .with_cast_shadow(false)
                .with_transform(
                    Transform::from_xyz(
                        rx + (if i % 2 == 0 { -0.11 } else { 0.11 }) * width,
                        -18.0 + height * 0.78,
                        rz - 4.0,
                    )
                    .with_rotation(
                        Quat::from_rotation_y(yaw)
                            * Quat::from_rotation_z(0.18 * if i % 2 == 0 { 1.0 } else { -1.0 }),
                    ),
                ),
            );
            // Secondary flanking peak + watchtower spire on each ridge tier for crisp silhouette
            // contrast against the atmospheric veil.
            let flank_x = -rx * 0.78 + if i % 2 == 0 { 18.0 } else { -18.0 };
            let flank_h = height * 0.82;
            scene.add(
                Mesh::new(
                    BoxGeometry::new(width * 0.54, flank_h * 0.72, width * 0.22),
                    ridge_rock,
                )
                .with_name(format!("ValleyFlank{i}"))
                .with_cast_shadow(false)
                .with_transform(
                    Transform::from_xyz(flank_x, -18.0 + flank_h * 0.38, rz - 22.0).with_rotation(
                        Quat::from_rotation_z(if i % 2 == 0 { -0.14 } else { 0.14 }),
                    ),
                ),
            );
            if i < 5 {
                let tower_h = 11.0 + i as f32 * 9.0;
                let tower_w = 2.4 + i as f32 * 1.3;
                scene.add(
                    Mesh::new(BoxGeometry::new(tower_w, tower_h, tower_w), monument_stone)
                        .with_name(format!("ValleyTower{i}"))
                        .with_cast_shadow(false)
                        .with_xyz(rx * 0.34, -17.0 + height * 0.68 + tower_h * 0.42, rz + 6.0),
                );
            }
        }

        self.scene = scene;
        self.sync_atmosphere();
    }
}

impl FeatureScene for AerialGtso {
    fn scene(&self) -> &Scene {
        &self.scene
    }

    fn camera(&self, aspect: f32) -> Option<Camera> {
        let cp = self.orbit_pitch.cos();
        let offset = Vec3::new(
            self.orbit_yaw.sin() * cp,
            self.orbit_pitch.sin(),
            self.orbit_yaw.cos() * cp,
        ) * self.orbit_distance;
        let mut eye = self.orbit_focus + offset;
        eye.y = eye.y.clamp(0.55, 3.65);
        Some(Camera::perspective(
            eye,
            self.orbit_focus,
            Vec3::Y,
            Self::INFO.home.fov_y,
            aspect.max(0.25),
            0.20,
            4000.0,
        ))
    }

    fn gesture(&mut self, gesture: Gesture) -> bool {
        match gesture {
            Gesture::Orbit { dx, dy } => {
                self.orbit_yaw = (self.orbit_yaw - dx * 0.006).clamp(-0.95, 0.95);
                self.orbit_pitch = (self.orbit_pitch + dy * 0.006).clamp(-0.22, 0.42);
                true
            }
            Gesture::Pan {
                dx,
                dy,
                viewport_height,
            } => {
                let right = Vec3::new(self.orbit_yaw.cos(), 0.0, -self.orbit_yaw.sin());
                let forward = Vec3::new(-self.orbit_yaw.sin(), 0.0, -self.orbit_yaw.cos());
                let scale = self.orbit_distance / viewport_height.max(1.0);
                self.orbit_focus += right * (-dx * scale) + forward * (dy * scale);
                self.orbit_focus.x = self.orbit_focus.x.clamp(-3.2, 3.2);
                self.orbit_focus.y = self.orbit_focus.y.clamp(0.6, 3.2);
                self.orbit_focus.z = self.orbit_focus.z.clamp(-14.0, -2.0);
                true
            }
            Gesture::Zoom { factor } => {
                self.orbit_distance = (self.orbit_distance * factor).clamp(2.8, 13.5);
                true
            }
            Gesture::Home => {
                self.orbit_yaw = DEFAULT_ORBIT_YAW;
                self.orbit_pitch = DEFAULT_ORBIT_PITCH;
                self.orbit_distance = DEFAULT_ORBIT_DIST;
                self.orbit_focus = Self::INFO.home.focus;
                true
            }
        }
    }

    fn ssao(&self) -> Option<FeatureSsao> {
        Some(FeatureSsao {
            enabled: true,
            radius: 1.10,
            intensity: 1.35,
            bent_normals: self.bent_gtso,
            specular_occlusion: self.gtso_strength,
        })
    }

    fn controls(&self) -> Vec<Control> {
        vec![
            Control::toggle("bent-gtso", "Bent normals & GTSO", self.bent_gtso).with_hint(
                "Octahedral bent-normal IBL steering and Jiménez specular occlusion in crevices",
            ),
            Control::slider(
                "gtso-strength",
                "GTSO strength",
                self.gtso_strength,
                GTSO_RANGE.0,
                GTSO_RANGE.1,
            ),
            Control::toggle("aerial", "Aerial perspective LUT", self.aerial_enabled)
                .with_hint("Cached 32×32×32 Rgba16Float Hillaire 2020 Rayleigh+Mie volume LUT"),
            Control::slider(
                "sun-elevation",
                "Sun elevation",
                self.sun_elevation,
                SUN_ELEV_RANGE.0,
                SUN_ELEV_RANGE.1,
            ),
            Control::slider(
                "turbidity",
                "Aerial turbidity",
                self.turbidity,
                TURBIDITY_RANGE.0,
                TURBIDITY_RANGE.1,
            ),
            Control::slider(
                "aerial-distance",
                "Aerial distance",
                self.aerial_distance,
                AERIAL_DIST_RANGE.0,
                AERIAL_DIST_RANGE.1,
            ),
        ]
    }

    fn apply(&mut self, control: &str, input: ControlInput<'_>) {
        match (control, input) {
            ("bent-gtso", ControlInput::Toggle(on)) => {
                self.bent_gtso = on;
            }
            ("gtso-strength", ControlInput::Slider(v)) if v.is_finite() => {
                self.gtso_strength = v.clamp(GTSO_RANGE.0, GTSO_RANGE.1);
            }
            ("aerial", ControlInput::Toggle(on)) => {
                self.aerial_enabled = on;
                self.sync_atmosphere();
            }
            ("sun-elevation", ControlInput::Slider(v)) if v.is_finite() => {
                self.sun_elevation = v.clamp(SUN_ELEV_RANGE.0, SUN_ELEV_RANGE.1);
                self.sync_atmosphere();
            }
            ("turbidity", ControlInput::Slider(v)) if v.is_finite() => {
                self.turbidity = v.clamp(TURBIDITY_RANGE.0, TURBIDITY_RANGE.1);
                self.sync_atmosphere();
            }
            ("aerial-distance", ControlInput::Slider(v)) if v.is_finite() => {
                self.aerial_distance = v.clamp(AERIAL_DIST_RANGE.0, AERIAL_DIST_RANGE.1);
                self.sync_atmosphere();
            }
            _ => {}
        }
    }

    fn readouts(&self) -> Vec<Readout> {
        vec![
            Readout::new("Sun", format!("{:.0}°", self.sun_elevation.to_degrees())),
            Readout::new("Turbidity", format!("{:.1}", self.turbidity)),
            Readout::new(
                "Aerial LUT",
                if self.aerial_enabled {
                    format!("{:.0} m", self.aerial_distance)
                } else {
                    "Off".to_string()
                },
            ),
            Readout::new(
                "GTSO",
                if self.bent_gtso {
                    format!("{:.0}%", self.gtso_strength * 100.0)
                } else {
                    "Off".to_string()
                },
            ),
        ]
    }
}
