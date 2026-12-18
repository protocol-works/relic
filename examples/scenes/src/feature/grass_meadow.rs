//! Feature scene `grass-meadow`: golden-hour sunlit meadow of 50,000+ analytical Cubic-Bezier
//! grass blades (`--features grass-blades`) swaying in layered travelling wind gusts with an
//! orbiting heavy bronze sphere visibly parting and trampling a trail through the grass.

use relic_core::glam::{Quat, Vec3};
use relic_core::{
    AmbientLight, AtmosphereConfig, BoxGeometry, DirectionalLight, HemisphereLight, Mesh, NodeId,
    PlaneGeometry, Scene, SphereGeometry, StandardMaterial,
};
#[cfg(feature = "grass-blades")]
use relic_core::{GrassFieldConfig, GrassInteractor};

use super::{Control, ControlInput, FeatureInfo, FeatureScene, Readout};
use crate::perf::CameraPreset;

const BACKGROUND_HEX: u32 = 0x3b4d63;

const BLADE_COUNT_RANGE: (f32, f32) = (10_000.0, 150_000.0);
const WIND_STRENGTH_RANGE: (f32, f32) = (0.0, 2.0);
const BLADE_HEIGHT_RANGE: (f32, f32) = (0.20, 1.20);

const DEFAULT_BLADE_COUNT: u32 = 75_000;
const DEFAULT_WIND_STRENGTH: f32 = 0.85;
const DEFAULT_BLADE_HEIGHT: f32 = 0.62;
#[cfg(feature = "grass-blades")]
const MEADOW_AREA: [f32; 2] = [36.0, 36.0];
const SPHERE_RADIUS: f32 = 1.10;
const ORBIT_RX: f32 = 5.2;
const ORBIT_RZ: f32 = 3.4;
const ORBIT_SPEED: f32 = 0.65;

/// Sunlit rolling meadow of analytical Cubic-Bezier grass blades with wind gusts and a rolling
/// bronze trampling sphere.
#[derive(Clone, Debug)]
pub struct GrassMeadow {
    scene: Scene,
    blade_count: u32,
    wind_strength: f32,
    blade_height: f32,
    trample_sphere: bool,
    animate: bool,
    sphere_node: Option<NodeId>,
}

impl Default for GrassMeadow {
    fn default() -> Self {
        Self::new()
    }
}

impl GrassMeadow {
    /// Registry description of this scene.
    pub const INFO: FeatureInfo = FeatureInfo {
        id: "grass-meadow",
        title: "Wind Meadow",
        summary: "50,000+ GPU-instanced analytical Cubic-Bezier grass blades (7-vertex tapered \
                  strips, zero alpha-cutout overdraw) with deterministic GPU hash scatter, layered \
                  travelling golden-hour wind gusts, backlit subsurface tip translucency, and a \
                  rolling bronze sphere dynamically parting and trampling the grass.",
        background_hex: BACKGROUND_HEX,
        home: CameraPreset {
            focus: Vec3::new(0.0, 0.78, -0.5),
            yaw: 0.34,
            pitch: 0.15,
            distance: 10.4,
            fov_y: 0.70,
        },
    };

    /// Builds the sunlit meadow ground, golden-hour sky dome, scale-cue stones/posts, rolling
    /// bronze trampling sphere, and 65,000 analytical Bezier grass blades.
    pub fn new() -> Self {
        let mut demo = Self {
            scene: Scene::new(),
            blade_count: DEFAULT_BLADE_COUNT,
            wind_strength: DEFAULT_WIND_STRENGTH,
            blade_height: DEFAULT_BLADE_HEIGHT,
            trample_sphere: true,
            animate: true,
            sphere_node: None,
        };
        demo.build_scene();
        demo
    }

    fn sphere_position(&self) -> Vec3 {
        let angle = self.scene.time * ORBIT_SPEED + 0.35;
        let x = angle.cos() * ORBIT_RX;
        let z = (angle * 2.0).sin() * 0.5 * ORBIT_RZ + angle.sin() * 1.4;
        Vec3::new(x, SPHERE_RADIUS * 0.96, z)
    }

    fn sync_dynamic_state(&mut self) {
        let pos = self.sphere_position();
        let roll = self.scene.time * ORBIT_SPEED * 2.4;
        if let Some(node) = self.sphere_node
            && let Some(tf) = self.scene.graph_mut().transform_mut(node)
        {
            tf.visible = self.trample_sphere;
            if self.trample_sphere {
                tf.position = pos;
                tf.rotation = Quat::from_rotation_z(-roll) * Quat::from_rotation_x(roll * 0.6);
                tf.scale = Vec3::ONE;
            }
        }

        #[cfg(feature = "grass-blades")]
        {
            let mut cfg = GrassFieldConfig::new()
                .with_center([0.0, 0.0, 0.0])
                .with_area_size(MEADOW_AREA)
                .with_blade_count(self.blade_count)
                .with_blade_height(self.blade_height)
                .with_blade_width(0.052)
                .with_wind_strength(self.wind_strength)
                .with_wind_speed(1.45)
                .with_wind_direction([0.84, 0.54])
                .with_base_color_hex(0x1c3a14)
                .with_tip_color_hex(0x9ac63e)
                .with_translucency(0.90)
                .with_fade_distance(42.0)
                .with_seed(42_071);
            if self.trample_sphere {
                cfg = cfg.with_interactor(GrassInteractor::new(
                    [pos.x, 0.25, pos.z],
                    SPHERE_RADIUS * 1.85,
                    1.40,
                ));
            }
            self.scene.set_grass(Some(cfg));
        }
    }

    fn build_scene(&mut self) {
        let sun_dir = Vec3::new(-0.64, 0.30, -0.71).normalize();
        let atmo = AtmosphereConfig::golden_hour()
            .with_turbidity(2.6)
            .with_rayleigh(1.35)
            .with_mie_coefficient(0.0045)
            .with_mie_directional_g(0.78)
            .with_exposure(0.74);

        let mut scene = Scene::new()
            .with_background(BACKGROUND_HEX)
            .with_ambient_light(AmbientLight::new(0xd2def0, 0.16))
            .with_hemisphere_light(HemisphereLight::new(0xa4c9f5, 0x3b3524, 0.52))
            .with_directional_light(
                DirectionalLight::new(sun_dir, 2.8)
                    .with_color_hex(0xffcc88)
                    .with_csm(3, 42.0)
                    .with_cast_shadow(true),
            );
        scene.studio_fill_intensity = 0.0;
        scene.set_atmosphere(Some(atmo));

        // Dark mossy-loam meadow soil beneath the grass blades so parted trails read clearly.
        let soil = StandardMaterial::from_hex(0x2c3c19).with_roughness(0.95);
        scene.add_mesh(
            Mesh::new(PlaneGeometry::new(140.0, 140.0), soil)
                .with_name("MeadowSoil")
                .with_xyz(0.0, 0.0, 0.0),
        );

        // Orbiting heavy weathered-bronze sphere that rolls through and tramples the grass.
        let bronze = StandardMaterial::from_hex(0xd49b54)
            .with_metallic(0.72)
            .with_roughness(0.32);
        let sphere_node = scene.add_mesh(
            Mesh::new(SphereGeometry::new(SPHERE_RADIUS, 40), bronze)
                .with_name("TrampleBronzeSphere")
                .with_xyz(ORBIT_RX, SPHERE_RADIUS * 0.96, 0.0),
        );

        // Weathered meadow boundary stones and timber fence posts for real-world scale cues.
        let stone = StandardMaterial::from_hex(0x6e6a62).with_roughness(0.92);
        let timber = StandardMaterial::from_hex(0x5c432c).with_roughness(0.88);
        let post_positions = [(-9.5, -8.5), (-4.5, -9.2), (1.0, -9.4), (6.5, -8.8)];
        for (idx, (px, pz)) in post_positions.iter().enumerate() {
            scene.add_mesh(
                Mesh::new(BoxGeometry::new(0.18, 1.35, 0.18), timber)
                    .with_name(format!("FencePost{idx}"))
                    .with_xyz(*px, 0.675, *pz),
            );
        }
        scene.add_mesh(
            Mesh::new(BoxGeometry::new(16.4, 0.10, 0.07), timber)
                .with_name("FenceRailTop")
                .with_xyz(-1.5, 1.05, -9.0),
        );
        scene.add_mesh(
            Mesh::new(BoxGeometry::new(16.4, 0.10, 0.07), timber)
                .with_name("FenceRailMid")
                .with_xyz(-1.5, 0.62, -9.0),
        );
        scene.add_mesh(
            Mesh::new(SphereGeometry::new(0.85, 18), stone)
                .with_name("MeadowBoulderA")
                .with_xyz(-7.4, 0.35, 4.2)
                .with_scale(Vec3::new(1.35, 0.68, 1.05)),
        );
        scene.add_mesh(
            Mesh::new(SphereGeometry::new(0.55, 16), stone)
                .with_name("MeadowBoulderB")
                .with_xyz(7.8, 0.22, -4.6)
                .with_scale(Vec3::new(1.2, 0.62, 1.1)),
        );

        self.sphere_node = Some(sphere_node);
        self.scene = scene;
        self.sync_dynamic_state();
    }
}

impl FeatureScene for GrassMeadow {
    fn scene(&self) -> &Scene {
        &self.scene
    }

    fn step(&mut self, dt: f32) {
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }
        if self.animate {
            self.scene.time += dt;
            self.sync_dynamic_state();
        }
    }

    fn is_animating(&self) -> bool {
        self.animate
    }

    fn controls(&self) -> Vec<Control> {
        vec![
            Control::slider(
                "blade-count",
                "Blade count",
                self.blade_count as f32,
                BLADE_COUNT_RANGE.0,
                BLADE_COUNT_RANGE.1,
            ),
            Control::slider(
                "wind-strength",
                "Wind strength",
                self.wind_strength,
                WIND_STRENGTH_RANGE.0,
                WIND_STRENGTH_RANGE.1,
            ),
            Control::slider(
                "blade-height",
                "Blade height",
                self.blade_height,
                BLADE_HEIGHT_RANGE.0,
                BLADE_HEIGHT_RANGE.1,
            ),
            Control::toggle("trample-sphere", "Trample sphere", self.trample_sphere),
            Control::toggle("animate", "Wind & orbit", self.animate),
        ]
    }

    fn apply(&mut self, id: &str, input: ControlInput<'_>) {
        match (id, input) {
            ("blade-count", ControlInput::Slider(v)) if v.is_finite() => {
                self.blade_count = v.clamp(BLADE_COUNT_RANGE.0, BLADE_COUNT_RANGE.1).round() as u32;
                self.sync_dynamic_state();
            }
            ("wind-strength", ControlInput::Slider(v)) if v.is_finite() => {
                self.wind_strength = v.clamp(WIND_STRENGTH_RANGE.0, WIND_STRENGTH_RANGE.1);
                self.sync_dynamic_state();
            }
            ("blade-height", ControlInput::Slider(v)) if v.is_finite() => {
                self.blade_height = v.clamp(BLADE_HEIGHT_RANGE.0, BLADE_HEIGHT_RANGE.1);
                self.sync_dynamic_state();
            }
            ("trample-sphere", ControlInput::Toggle(on)) => {
                self.trample_sphere = on;
                self.sync_dynamic_state();
            }
            ("animate", ControlInput::Toggle(on)) => {
                self.animate = on;
            }
            _ => {}
        }
    }

    fn readouts(&self) -> Vec<Readout> {
        vec![
            Readout::new("Blades", format!("{}K", self.blade_count / 1_000)),
            Readout::new("Tris", format!("{}K", (self.blade_count * 5) / 1_000)),
            Readout::new("Wind", format!("{:.2}", self.wind_strength)),
            Readout::new("Height", format!("{:.2} m", self.blade_height)),
        ]
    }
}
