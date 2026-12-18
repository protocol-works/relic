//! Feature scene `terrain-cdlod`: kilometre-scale sunlit alpine valley & ridged mountain range
//! rendered via opt-in GPU Geometry Clipmaps / CDLOD (`--features terrain-clipmaps`) under
//! Relic's analytical Rayleigh+Mie sky dome.

#[cfg(feature = "terrain-clipmaps")]
use std::sync::Arc;

use relic_core::glam::Vec3;
use relic_core::{
    AmbientLight, AtmosphereConfig, BoxGeometry, Camera, CylinderGeometry, DirectionalLight,
    HemisphereLight, Mesh, NodeId, Scene, StandardMaterial, Transform,
};
#[cfg(feature = "terrain-clipmaps")]
use relic_core::{HeightField, TerrainConfig, TerrainPalette};

use super::{Control, ControlInput, FeatureInfo, FeatureScene, Gesture, Readout};
use crate::perf::CameraPreset;

const BACKGROUND_HEX: u32 = 0x2a3b52;

const WORLD_SIZE: f32 = 2048.0;
const MAX_HEIGHT_RANGE: (f32, f32) = (80.0, 480.0);
const SUN_ELEV_RANGE: (f32, f32) = (0.08, 0.95);
const SNOWLINE_RANGE: (f32, f32) = (0.25, 0.90);

const DEFAULT_MAX_HEIGHT: f32 = 310.0;
const DEFAULT_SUN_ELEV: f32 = 0.26;
const DEFAULT_SNOWLINE: f32 = 0.54;

const DEFAULT_ORBIT_YAW: f32 = 0.14;
const DEFAULT_ORBIT_PITCH: f32 = 0.20;
const DEFAULT_ORBIT_DIST: f32 = 340.0;
const CAIRN_XZ: (f32, f32) = (26.0, 140.0);

/// Expansive sunlit alpine valley & ridge landscape driven by GPU Geometry Clipmaps / CDLOD.
#[derive(Clone, Debug)]
pub struct TerrainCdlod {
    scene: Scene,
    #[cfg(feature = "terrain-clipmaps")]
    heightmap: Arc<HeightField>,
    max_height: f32,
    sun_elevation: f32,
    snowline: f32,
    flyover: bool,
    flyover_time: f32,
    orbit_yaw: f32,
    orbit_pitch: f32,
    orbit_distance: f32,
    orbit_focus: Vec3,
    cairn_root: Option<NodeId>,
}

impl Default for TerrainCdlod {
    fn default() -> Self {
        Self::new()
    }
}

impl TerrainCdlod {
    /// Registry description of this scene.
    pub const INFO: FeatureInfo = FeatureInfo {
        id: "terrain-cdlod",
        title: "GPU Terrain",
        summary: "Kilometre-scale GPU Geometry Clipmaps / CDLOD alpine terrain: static nested \
                  morphing grid rings snapped to camera XZ steps, 16-bit heightmap bilinear \
                  sampling, analytic central-difference normals, PBR slope/altitude splatting, \
                  directional CSM shadows, and Rayleigh/Mie atmosphere.",
        background_hex: BACKGROUND_HEX,
        home: CameraPreset {
            focus: Vec3::new(0.0, 62.0, -40.0),
            yaw: DEFAULT_ORBIT_YAW,
            pitch: DEFAULT_ORBIT_PITCH,
            distance: DEFAULT_ORBIT_DIST,
            fov_y: 0.72,
        },
    };

    /// Builds the alpine terrain, Rayleigh/Mie sky, golden-hour directional sun, and foreground
    /// trailhead stone cairn placed via CPU heightfield sampling.
    pub fn new() -> Self {
        #[cfg(feature = "terrain-clipmaps")]
        let heightmap = Arc::new(HeightField::procedural(512, 104_729));
        let mut demo = Self {
            scene: Scene::new(),
            #[cfg(feature = "terrain-clipmaps")]
            heightmap,
            max_height: DEFAULT_MAX_HEIGHT,
            sun_elevation: DEFAULT_SUN_ELEV,
            snowline: DEFAULT_SNOWLINE,
            flyover: false,
            flyover_time: 0.0,
            orbit_yaw: DEFAULT_ORBIT_YAW,
            orbit_pitch: DEFAULT_ORBIT_PITCH,
            orbit_distance: DEFAULT_ORBIT_DIST,
            orbit_focus: Self::INFO.home.focus,
            cairn_root: None,
        };
        demo.build_scene();
        demo
    }

    fn sun_direction(&self) -> Vec3 {
        let (sin_e, cos_e) = self.sun_elevation.sin_cos();
        // Low raking sun from the front-right carves alpine ridge shadows across the valley.
        Vec3::new(0.76 * cos_e, sin_e, -0.65 * cos_e).normalize()
    }

    fn ground_height(&self, x: f32, z: f32) -> f32 {
        #[cfg(feature = "terrain-clipmaps")]
        {
            self.scene.terrain().map_or(0.0, |t| t.sample_height(x, z))
        }
        #[cfg(not(feature = "terrain-clipmaps"))]
        {
            let _ = (x, z);
            0.0
        }
    }

    fn sync_terrain_and_sky(&mut self) {
        let elev_t = ((self.sun_elevation - SUN_ELEV_RANGE.0)
            / (SUN_ELEV_RANGE.1 - SUN_ELEV_RANGE.0))
            .clamp(0.0, 1.0);
        let atmo = if elev_t < 0.45 {
            AtmosphereConfig::golden_hour()
                .with_turbidity(2.4)
                .with_rayleigh(1.35)
                .with_mie_coefficient(0.004)
                .with_mie_directional_g(0.76)
                .with_exposure(0.70)
        } else {
            AtmosphereConfig::daylight().with_exposure(0.74)
        };
        let sun_hex = if elev_t < 0.45 { 0xffc684 } else { 0xfff6e8 };
        self.scene.directional_light = DirectionalLight::new(self.sun_direction(), 2.6)
            .with_color_hex(sun_hex)
            .with_csm(3, 320.0)
            .with_cast_shadow(true);
        self.scene.set_atmosphere(Some(atmo));

        #[cfg(feature = "terrain-clipmaps")]
        {
            let cfg = TerrainConfig::new(Arc::clone(&self.heightmap))
                .with_world_size(WORLD_SIZE)
                .with_max_height(self.max_height)
                .with_grid_resolution(128)
                .with_ring_count(6)
                .with_morph_range(0.25)
                .with_palette(TerrainPalette::new().with_snowline(self.snowline));
            self.scene.set_terrain(Some(cfg));
        }

        // Keep the foreground alpine trailhead cairn seated cleanly on the terrain surface.
        if let Some(root) = self.cairn_root {
            let gy = self.ground_height(CAIRN_XZ.0, CAIRN_XZ.1);
            if let Some(tf) = self.scene.graph_mut().transform_mut(root) {
                *tf = Transform::from_xyz(CAIRN_XZ.0, gy, CAIRN_XZ.1);
            }
        }
    }

    fn build_scene(&mut self) {
        let mut scene = Scene::new()
            .with_background(BACKGROUND_HEX)
            .with_ambient_light(AmbientLight::new(0xcad9ef, 0.14))
            .with_hemisphere_light(HemisphereLight::new(0x9bc4f2, 0x4d4338, 0.42));
        scene.studio_fill_intensity = 0.0;

        // Alpine trailhead stone cairn & timber signpost demonstrating CPU height sampling and
        // mesh-to-terrain directional sun shadows.
        let root = scene.add_group("AlpineCairn", Transform::IDENTITY);
        let stone = StandardMaterial::from_hex(0x7c766d).with_roughness(0.90);
        let dark_stone = StandardMaterial::from_hex(0x5b564f).with_roughness(0.92);
        let timber = StandardMaterial::from_hex(0x6e4e34).with_roughness(0.86);

        scene.add_mesh_to(
            root,
            Mesh::new(CylinderGeometry::uniform(2.6, 1.4, 10), dark_stone)
                .with_name("CairnBase")
                .with_xyz(0.0, 0.5, 0.0),
        );
        scene.add_mesh_to(
            root,
            Mesh::new(CylinderGeometry::uniform(1.8, 1.6, 10), stone)
                .with_name("CairnMid")
                .with_xyz(0.0, 1.9, 0.0),
        );
        scene.add_mesh_to(
            root,
            Mesh::new(CylinderGeometry::uniform(1.0, 1.2, 8), dark_stone)
                .with_name("CairnCap")
                .with_xyz(0.0, 3.2, 0.0),
        );
        scene.add_mesh_to(
            root,
            Mesh::new(BoxGeometry::new(0.42, 6.2, 0.42), timber)
                .with_name("Signpost")
                .with_xyz(3.4, 2.9, -1.2),
        );
        scene.add_mesh_to(
            root,
            Mesh::new(BoxGeometry::new(2.6, 0.55, 0.22), timber)
                .with_name("SignBlade")
                .with_xyz(4.3, 5.1, -1.2),
        );

        self.cairn_root = Some(root);
        self.scene = scene;
        self.sync_terrain_and_sky();
    }
}

impl FeatureScene for TerrainCdlod {
    fn scene(&self) -> &Scene {
        &self.scene
    }

    fn step(&mut self, dt: f32) {
        if self.flyover {
            self.flyover_time += dt;
            self.scene.time += dt;
        }
    }

    fn is_animating(&self) -> bool {
        self.flyover
    }

    fn camera(&self, aspect: f32) -> Option<Camera> {
        let aspect = if aspect.is_finite() && aspect > 0.05 {
            aspect
        } else {
            16.0 / 9.0
        };
        let (eye, target) = if self.flyover {
            let phase = self.flyover_time * 0.14;
            let ex = (phase * 0.9).sin() * 140.0;
            let ez = 340.0 - (phase.sin() * 0.5 + 0.5) * 320.0;
            let ground_e = self.ground_height(ex, ez);
            let ey = ground_e + 58.0 + (phase * 0.7).cos() * 14.0;

            let tx = ((phase + 0.35) * 0.9).sin() * 110.0;
            let tz = ez - 240.0;
            let ground_t = self.ground_height(tx, tz);
            let ty = (ground_t + 26.0).max(ey - 42.0);
            (Vec3::new(ex, ey, ez), Vec3::new(tx, ty, tz))
        } else {
            let cp = self.orbit_pitch.cos();
            let offset = Vec3::new(
                self.orbit_yaw.sin() * cp,
                self.orbit_pitch.sin(),
                self.orbit_yaw.cos() * cp,
            ) * self.orbit_distance;
            let mut eye = self.orbit_focus + offset;
            let min_y = self.ground_height(eye.x, eye.z) + 12.0;
            if eye.y < min_y {
                eye.y = min_y;
            }
            (eye, self.orbit_focus)
        };
        Some(Camera::perspective(
            eye,
            target,
            Vec3::Y,
            Self::INFO.home.fov_y,
            aspect,
            2.5,
            3400.0,
        ))
    }

    fn gesture(&mut self, gesture: Gesture) -> bool {
        match gesture {
            Gesture::Orbit { dx, dy } => {
                self.flyover = false;
                self.orbit_yaw -= dx * 0.006;
                self.orbit_pitch = (self.orbit_pitch + dy * 0.006).clamp(-0.08, 1.35);
                true
            }
            Gesture::Pan {
                dx,
                dy,
                viewport_height,
            } => {
                self.flyover = false;
                let right = Vec3::new(self.orbit_yaw.cos(), 0.0, -self.orbit_yaw.sin());
                let forward = Vec3::new(-self.orbit_yaw.sin(), 0.0, -self.orbit_yaw.cos());
                let scale = self.orbit_distance / viewport_height.max(1.0);
                self.orbit_focus += right * (-dx * scale) + forward * (dy * scale);
                self.orbit_focus.x = self.orbit_focus.x.clamp(-700.0, 700.0);
                self.orbit_focus.z = self.orbit_focus.z.clamp(-700.0, 700.0);
                true
            }
            Gesture::Zoom { factor } => {
                self.flyover = false;
                self.orbit_distance = (self.orbit_distance * factor).clamp(40.0, 950.0);
                true
            }
            Gesture::Home => {
                self.flyover = false;
                self.flyover_time = 0.0;
                self.orbit_yaw = DEFAULT_ORBIT_YAW;
                self.orbit_pitch = DEFAULT_ORBIT_PITCH;
                self.orbit_distance = DEFAULT_ORBIT_DIST;
                self.orbit_focus = Self::INFO.home.focus;
                true
            }
        }
    }

    fn controls(&self) -> Vec<Control> {
        vec![
            Control::slider(
                "max-height",
                "Max height",
                self.max_height,
                MAX_HEIGHT_RANGE.0,
                MAX_HEIGHT_RANGE.1,
            ),
            Control::slider(
                "sun-elevation",
                "Sun elevation",
                self.sun_elevation,
                SUN_ELEV_RANGE.0,
                SUN_ELEV_RANGE.1,
            ),
            Control::slider(
                "snowline",
                "Snowline",
                self.snowline,
                SNOWLINE_RANGE.0,
                SNOWLINE_RANGE.1,
            ),
            Control::toggle("flyover", "Flyover", self.flyover),
        ]
    }

    fn apply(&mut self, id: &str, input: ControlInput<'_>) {
        match (id, input) {
            ("max-height", ControlInput::Slider(v)) if v.is_finite() => {
                self.max_height = v.clamp(MAX_HEIGHT_RANGE.0, MAX_HEIGHT_RANGE.1);
                self.sync_terrain_and_sky();
            }
            ("sun-elevation", ControlInput::Slider(v)) if v.is_finite() => {
                self.sun_elevation = v.clamp(SUN_ELEV_RANGE.0, SUN_ELEV_RANGE.1);
                self.sync_terrain_and_sky();
            }
            ("snowline", ControlInput::Slider(v)) if v.is_finite() => {
                self.snowline = v.clamp(SNOWLINE_RANGE.0, SNOWLINE_RANGE.1);
                self.sync_terrain_and_sky();
            }
            ("flyover", ControlInput::Toggle(on)) => {
                self.flyover = on;
            }
            _ => {}
        }
    }

    fn readouts(&self) -> Vec<Readout> {
        vec![
            Readout::new("Span", format!("{:.1} km", WORLD_SIZE * 0.001)),
            Readout::new("Max height", format!("{:.0} m", self.max_height)),
            Readout::new("Sun", format!("{:.0}°", self.sun_elevation.to_degrees())),
            Readout::new("Snowline", format!("{:.0}%", self.snowline * 100.0)),
        ]
    }
}
