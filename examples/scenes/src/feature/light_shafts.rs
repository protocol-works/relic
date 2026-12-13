//! Feature scene `light-shafts`: low sun through a colonnade, drawn as beams by the host's
//! volumetric light-shaft pass.

use relic_core::glam::Vec3;
use relic_core::{
    AmbientLight, BoxGeometry, CylinderGeometry, DirectionalLight, HemisphereLight, Mesh, Scene,
    SphereGeometry, StandardMaterial, TorusGeometry,
};

use super::{Control, ControlInput, FeatureInfo, FeatureScene, LightShafts};
use crate::perf::CameraPreset;

const BACKGROUND_HEX: u32 = 0x05070b;
/// The roof spans `ROOF_X.0..ROOF_X.1` and `-HALF_DEPTH..HALF_DEPTH`, wide enough that an
/// orbiting camera stays in its shade.
const ROOF_X: (f32, f32) = (-7.0, 21.0);
const HALF_DEPTH: f32 = 21.0;
const ROOF_HEIGHT: f32 = 5.0;
/// Columns stand along the roof's sunward edge, one every `COLUMN_PITCH`.
const COLUMN_PITCH: f32 = 2.4;
const COLUMN_RADIUS: f32 = 0.5;
/// Height of the beam closing the wall above the columns.
const LINTEL: f32 = 1.2;

/// Sun elevation above the horizon in radians.
const SUN_HEIGHT_RANGE: (f32, f32) = (0.25, 1.0);
const SUN_HEIGHT: f32 = 0.55;
/// The sun swings this far to either side of straight-on, in radians, at `SWEEP_RATE` rad/s.
const SWEEP_SPAN: f32 = 0.5;
const SWEEP_RATE: f32 = 0.35;
const HAZE_RANGE: (f32, f32) = (0.01, 0.16);
const HAZE: f32 = 0.05;
/// How far the haze is marched: across the hall, not far past it.
const HAZE_REACH: f32 = 24.0;

/// A roofed hall whose sunward side is a row of columns: the sun reaches the floor only between
/// them, and the haze shows each sheet of light on its way down.
#[derive(Clone, Debug)]
pub struct LightShaftHall {
    scene: Scene,
    shafts: bool,
    haze: f32,
    sun_height: f32,
    sun_shadow: bool,
    sweep: bool,
    phase: f32,
}

impl Default for LightShaftHall {
    fn default() -> Self {
        Self::new()
    }
}

impl LightShaftHall {
    /// Registry description of this scene.
    pub const INFO: FeatureInfo = FeatureInfo {
        id: "light-shafts",
        title: "Light Shafts",
        summary: "Low sun through a colonnade. The light-shaft pass marches each view ray \
                  through a haze and asks the sun's shadow map whether each step is lit, so the \
                  gaps between columns show as beams. Turn the sun's shadow off and they vanish.",
        background_hex: BACKGROUND_HEX,
        home: CameraPreset {
            focus: Vec3::new(-1.5, 1.7, 0.0),
            yaw: 0.95,
            pitch: 0.06,
            distance: 11.5,
            fov_y: 0.8,
        },
    };

    /// Builds the hall with shafts on and the sun sweeping.
    pub fn new() -> Self {
        let mut scene = Scene::new()
            .with_background(BACKGROUND_HEX)
            .with_ambient_light(AmbientLight::new(0xa8b8d8, 0.1))
            .with_hemisphere_light(HemisphereLight::new(0x8fa6d8, 0x14100c, 0.12));

        let stone = StandardMaterial::from_hex(0x8d8a84).with_roughness(0.85);
        let (width, depth) = (ROOF_X.1 - ROOF_X.0, HALF_DEPTH * 2.0);
        let center_x = (ROOF_X.0 + ROOF_X.1) * 0.5;
        scene.add(
            Mesh::new(
                BoxGeometry::new(width + 16.0, 0.2, depth),
                StandardMaterial::from_hex(0x6f6a62).with_roughness(0.7),
            )
            .with_name("Floor")
            .with_xyz(center_x - 8.0, -0.1, 0.0),
        );
        scene.add(
            Mesh::new(BoxGeometry::new(width, 0.4, depth), stone)
                .with_name("Roof")
                .with_xyz(center_x, ROOF_HEIGHT + 0.2, 0.0),
        );
        scene.add(
            Mesh::new(BoxGeometry::new(1.2, LINTEL, depth), stone)
                .with_name("Lintel")
                .with_xyz(ROOF_X.0, ROOF_HEIGHT - LINTEL * 0.5, 0.0),
        );
        let column_height = ROOF_HEIGHT - LINTEL;
        let columns = (depth / COLUMN_PITCH) as i32;
        for i in 0..=columns {
            let z = -HALF_DEPTH + i as f32 * COLUMN_PITCH;
            scene.add(
                Mesh::new(
                    CylinderGeometry::uniform(COLUMN_RADIUS, column_height, 32),
                    stone,
                )
                .with_name("Column")
                .with_xyz(ROOF_X.0, column_height * 0.5, z),
            );
        }

        // A few things for the beams to fall across.
        scene.add(
            Mesh::new(SphereGeometry::new(0.9, 48), StandardMaterial::gold())
                .with_name("Sphere")
                .with_xyz(-2.6, 0.9, -1.4),
        );
        scene.add(
            Mesh::new(BoxGeometry::new(1.3, 2.2, 1.3), StandardMaterial::ceramic())
                .with_name("Plinth")
                .with_xyz(-0.4, 1.1, 2.4),
        );
        scene.add(
            Mesh::new(
                TorusGeometry::new(0.8, 0.26, 24, 64),
                StandardMaterial::copper(),
            )
            .with_name("Ring")
            .with_xyz(-3.4, 2.0, 3.6),
        );

        let mut hall = Self {
            scene,
            shafts: true,
            haze: HAZE,
            sun_height: SUN_HEIGHT,
            sun_shadow: true,
            sweep: true,
            phase: 0.0,
        };
        hall.sync_sun();
        hall
    }

    /// Direction toward the sun: beyond the columns, swung sideways by the sweep.
    fn sun_direction(&self) -> Vec3 {
        let swing = SWEEP_SPAN * self.phase.sin();
        let (sin_h, cos_h) = self.sun_height.sin_cos();
        Vec3::new(-cos_h * swing.cos(), sin_h, cos_h * swing.sin())
    }

    fn sync_sun(&mut self) {
        self.scene.directional_light = DirectionalLight::new(self.sun_direction(), 3.2)
            .with_color_hex(0xffe2b0)
            .with_csm(3, 48.0)
            .with_cast_shadow(self.sun_shadow);
    }
}

impl FeatureScene for LightShaftHall {
    fn scene(&self) -> &Scene {
        &self.scene
    }

    fn step(&mut self, dt: f32) {
        if self.sweep && dt > 0.0 && dt.is_finite() {
            self.phase = (self.phase + dt * SWEEP_RATE).rem_euclid(std::f32::consts::TAU);
            self.sync_sun();
        }
    }

    fn is_animating(&self) -> bool {
        self.sweep
    }

    fn light_shafts(&self) -> Option<LightShafts> {
        self.shafts.then_some(LightShafts {
            intensity: 1.0,
            density: self.haze,
            max_distance: HAZE_REACH,
            anisotropy: 0.35,
        })
    }

    fn controls(&self) -> Vec<Control> {
        vec![
            Control::toggle("shafts", "Light shafts", self.shafts)
                .with_hint("Off shows the plain shadow-mapped hall"),
            Control::slider("haze", "Haze", self.haze, HAZE_RANGE.0, HAZE_RANGE.1),
            Control::slider(
                "sun-height",
                "Sun height",
                self.sun_height,
                SUN_HEIGHT_RANGE.0,
                SUN_HEIGHT_RANGE.1,
            ),
            Control::toggle("sun-shadow", "Sun shadow", self.sun_shadow)
                .with_hint("No shadow map, no shafts"),
            Control::toggle("sweep", "Sweep sun", self.sweep)
                .with_hint("Off lets the viewport rest at 0% GPU"),
            Control::action("reset", "Reset"),
        ]
    }

    fn apply(&mut self, control: &str, input: ControlInput<'_>) {
        match (control, input) {
            ("shafts", ControlInput::Toggle(on)) => self.shafts = on,
            ("haze", ControlInput::Slider(value)) if value.is_finite() => {
                self.haze = value.clamp(HAZE_RANGE.0, HAZE_RANGE.1);
            }
            ("sun-height", ControlInput::Slider(value)) if value.is_finite() => {
                self.sun_height = value.clamp(SUN_HEIGHT_RANGE.0, SUN_HEIGHT_RANGE.1);
            }
            ("sun-shadow", ControlInput::Toggle(on)) => self.sun_shadow = on,
            ("sweep", ControlInput::Toggle(on)) => self.sweep = on,
            ("reset", ControlInput::Action) => {
                *self = Self::new();
                return;
            }
            _ => return,
        }
        self.sync_sun();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_scene_asks_for_shafts_only_while_they_are_switched_on() {
        let mut hall = LightShaftHall::new();
        let shafts = hall.light_shafts().expect("shafts are on by default");
        assert_eq!(shafts.density.to_bits(), HAZE.to_bits());

        hall.apply("haze", ControlInput::Slider(9.0));
        let thick = hall.light_shafts().expect("still on");
        assert_eq!(thick.density.to_bits(), HAZE_RANGE.1.to_bits());

        hall.apply("shafts", ControlInput::Toggle(false));
        assert!(hall.light_shafts().is_none());
    }

    #[test]
    fn the_sun_stays_beyond_the_columns_and_above_the_horizon_through_a_whole_sweep() {
        let mut hall = LightShaftHall::new();
        for height in [SUN_HEIGHT_RANGE.0, SUN_HEIGHT_RANGE.1] {
            hall.apply("sun-height", ControlInput::Slider(height));
            for _ in 0..400 {
                hall.step(0.05);
                let sun = hall.scene.directional_light.direction;
                assert!((sun.length() - 1.0).abs() < 1e-4);
                assert!(sun.x < -0.4, "the sun must stay on the column side: {sun}");
                assert!(sun.y > 0.2, "the sun must stay up: {sun}");
            }
        }
    }

    #[test]
    fn the_shadow_toggle_reaches_the_light_and_a_stopped_sweep_lets_the_host_rest() {
        let mut hall = LightShaftHall::new();
        assert!(hall.scene.directional_light.cast_shadow);
        hall.apply("sun-shadow", ControlInput::Toggle(false));
        assert!(!hall.scene.directional_light.cast_shadow);

        assert!(hall.is_animating());
        hall.apply("sweep", ControlInput::Toggle(false));
        assert!(!hall.is_animating());
        let before = hall.scene.directional_light.direction;
        hall.step(0.5);
        for dt in [f32::NAN, f32::INFINITY, -1.0] {
            hall.step(dt);
        }
        assert_eq!(hall.scene.directional_light.direction, before);

        hall.apply("reset", ControlInput::Action);
        assert_eq!(hall.controls(), LightShaftHall::new().controls());
    }
}
