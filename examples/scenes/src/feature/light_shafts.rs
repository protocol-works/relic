//! Feature scene `light-shafts`: low sun and an optional stained-glass cathedral rose window
//! shining through a colonnade, with optional room-AABB raymarch clipping.

use std::f32::consts::{PI, TAU};

use relic_core::glam::Vec3;
use relic_core::{
    AmbientLight, BoxGeometry, CylinderGeometry, DirectionalLight, HemisphereLight, Mesh, Scene,
    SphereGeometry, SpotLight, StandardMaterial, Texture2D, TextureFilter, TextureId, TextureWrap,
    TorusGeometry,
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

/// World-space interior sanctuary AABB `[min, max]` flush with the inner face of the colonnade
/// (`x = -6.9`, below the lintel `y = 3.8`) so toggling **Room bounds clip** cleanly eliminates
/// exterior haze behind the columns and outside the central two-window nave.
const ROOM_BOUNDS_MIN: [f32; 3] = [-6.9, 0.0, -6.5];
const ROOM_BOUNDS_MAX: [f32; 3] = [4.5, ROOF_HEIGHT - LINTEL, 6.5];

/// Sun elevation above the horizon in radians.
const SUN_HEIGHT_RANGE: (f32, f32) = (0.25, 1.0);
const SUN_HEIGHT: f32 = 0.55;
/// The sun swings this far to either side of straight-on, in radians, at `SWEEP_RATE` rad/s.
const SWEEP_SPAN: f32 = 0.5;
const SWEEP_RATE: f32 = 0.35;
const HAZE_RANGE: (f32, f32) = (0.01, 0.16);
const HAZE: f32 = 0.06;
/// How far the haze is marched: across the hall, not far past it.
const HAZE_REACH: f32 = 24.0;
const ROSE_GOBO_SIZE: u32 = 256;

/// Builds a deterministic `256 × 256` Gothic cathedral stained-glass rose window gobo texture
/// (jewel-toned ruby, sapphire, emerald, amber-gold, amethyst, and cyan lancets separated by
/// dark lead cames inside a circular stone oculus).
fn build_stained_glass_rose_gobo() -> Texture2D {
    const JEWELS: [[u8; 3]; 6] = [
        [255, 28, 58],  // Ruby crimson
        [22, 112, 255], // Sapphire cobalt
        [255, 192, 24], // Cathedral amber-gold
        [16, 232, 114], // Emerald viridian
        [198, 44, 255], // Royal amethyst
        [18, 220, 255], // Cerulean turquoise
    ];
    let n = ROSE_GOBO_SIZE as usize;
    let inv = 1.0 / (ROSE_GOBO_SIZE as f32);
    let petals = 12.0_f32;
    let half_sector = PI / petals;
    let mut rgba = vec![0_u8; n * n * 4];

    for py in 0..n {
        let y = ((py as f32 + 0.5) * inv) * 2.0 - 1.0;
        for px in 0..n {
            let x = ((px as f32 + 0.5) * inv) * 2.0 - 1.0;
            let r = (x * x + y * y).sqrt();
            let dst_idx = (py * n + px) * 4;
            if r > 0.94 {
                rgba[dst_idx..dst_idx + 4].copy_from_slice(&[0, 0, 0, 255]);
                continue;
            }
            let theta = y.atan2(x).rem_euclid(TAU);
            let sector_f = theta * petals / TAU;
            let sector = (sector_f.floor() as usize) % 12;
            let frac = sector_f.fract();
            let local_a = (frac - 0.5).abs() * (TAU / petals);
            let spoke_dist = r * (half_sector - local_a).max(0.0).sin();
            let sub_spoke_dist = r * local_a.sin();
            let arch_r = 0.84 - 0.075 * (local_a * petals).cos();

            let is_lead = (r - 0.17).abs() < 0.017
                || (r - 0.51).abs() < 0.017
                || (r - arch_r).abs() < 0.018
                || r > 0.912
                || (r >= 0.17 && spoke_dist < 0.016)
                || (r >= 0.51 && r <= arch_r && sub_spoke_dist < 0.011);
            if is_lead {
                rgba[dst_idx..dst_idx + 4].copy_from_slice(&[0, 0, 0, 255]);
                continue;
            }

            let base = if r < 0.17 {
                [255, 204, 48]
            } else if r < 0.51 {
                JEWELS[sector % 6]
            } else if r < arch_r {
                let sub = usize::from(frac >= 0.5);
                JEWELS[(sector * 2 + sub + 1) % 6]
            } else {
                JEWELS[(sector + 3) % 6]
            };

            // Subtle hand-blown glass ripple and gentle lead-edge vignette.
            let ripple = 0.88 + 0.12 * ((x * 19.0).sin() * (y * 23.0).cos());
            let edge_warmth = (spoke_dist / 0.055).clamp(0.45, 1.0);
            let gain = (ripple * (0.72 + 0.28 * edge_warmth)).clamp(0.0, 1.15);
            rgba[dst_idx..dst_idx + 4].copy_from_slice(&[
                ((base[0] as f32 * gain).round().clamp(0.0, 255.0)) as u8,
                ((base[1] as f32 * gain).round().clamp(0.0, 255.0)) as u8,
                ((base[2] as f32 * gain).round().clamp(0.0, 255.0)) as u8,
                255,
            ]);
        }
    }

    Texture2D::from_rgba8(ROSE_GOBO_SIZE, ROSE_GOBO_SIZE, rgba)
        .with_wrap(TextureWrap::ClampToEdge)
        .with_filter(TextureFilter::Linear)
}

/// A roofed hall whose sunward side is a row of columns: sunlight and an optional cathedral
/// stained-glass rose projector enter between the columns, and the volumetric pass renders each
/// beam through the air (optionally clipped strictly to the room's AABB).
#[derive(Clone, Debug)]
pub struct LightShaftHall {
    scene: Scene,
    rose_gobo: TextureId,
    rose_spots: [usize; 2],
    shafts: bool,
    stained_glass: bool,
    room_bounds: bool,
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
        summary: "Volumetric beams through a colonnade, with a live stained-glass cathedral rose \
                  gobo projecting jewel-toned rays through the pillars and analytic room-bounds \
                  AABB clipping keeping the haze strictly inside the sanctuary.",
        background_hex: BACKGROUND_HEX,
        home: CameraPreset {
            focus: Vec3::new(-1.5, 1.7, 0.0),
            yaw: 0.95,
            pitch: 0.06,
            distance: 11.5,
            fov_y: 0.8,
        },
    };

    /// Builds the hall with stained-glass volumetric beams on and the sun sweeping.
    pub fn new() -> Self {
        let mut scene = Scene::new()
            .with_background(BACKGROUND_HEX)
            .with_ambient_light(AmbientLight::new(0xa8b8d8, 0.08))
            .with_hemisphere_light(HemisphereLight::new(0x8fa6d8, 0x14100c, 0.10));

        let rose_gobo = scene.add_texture(build_stained_glass_rose_gobo());
        let make_spot = |z: f32| {
            SpotLight::look_at(
                Vec3::new(ROOF_X.0 - 3.8, 5.2, z),
                Vec3::new(-1.0, 0.0, z),
                0xffffff,
                0.0,
                24.0,
                0.42,
            )
        };
        let rose_spots = [
            scene.add_spot_light(make_spot(1.8)),
            scene.add_spot_light(make_spot(-3.0)),
        ];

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

        // Objects inside the sanctuary for the colored beams to fall across.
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
            rose_gobo,
            rose_spots,
            shafts: true,
            stained_glass: true,
            room_bounds: false,
            haze: HAZE,
            sun_height: SUN_HEIGHT,
            sun_shadow: true,
            sweep: true,
            phase: 0.0,
        };
        hall.sync_lights();
        hall
    }

    /// Direction toward the sun: beyond the columns, swung sideways by the sweep.
    fn sun_direction(&self) -> Vec3 {
        let swing = SWEEP_SPAN * self.phase.sin();
        let (sin_h, cos_h) = self.sun_height.sin_cos();
        Vec3::new(-cos_h * swing.cos(), sin_h, cos_h * swing.sin())
    }

    fn sync_lights(&mut self) {
        let sun_intensity = if self.stained_glass { 0.95 } else { 3.2 };
        let sun_hex = if self.stained_glass {
            0xb8ccf0
        } else {
            0xffe2b0
        };
        self.scene.directional_light = DirectionalLight::new(self.sun_direction(), sun_intensity)
            .with_color_hex(sun_hex)
            .with_csm(3, 48.0)
            .with_cast_shadow(self.sun_shadow);

        // Twin cathedral rose projectors outside and above the colonnade aiming steeply down
        // across the foreground and midground bays so separated jewel-toned shafts sweep across
        // the copper ring, ceramic plinth, and gold sphere in crisp three-quarter profile.
        let lateral = 1.2 * self.phase.sin();
        let elev = 5.1 + 1.1 * ((self.sun_height - SUN_HEIGHT_RANGE.0) / 0.75).clamp(0.0, 1.0);
        let intensity = if self.stained_glass { 235.0 } else { 0.0 };
        for (slot_idx, base_z) in self.rose_spots.into_iter().zip([1.8_f32, -3.0_f32]) {
            let pos = Vec3::new(ROOF_X.0 - 3.8, elev, base_z + lateral);
            let aim = Vec3::new(-0.8, 0.0, base_z + 0.5 - 0.25 * lateral);
            let mut spot = SpotLight::look_at(pos, aim, 0xffffff, intensity, 24.0, 0.42)
                .with_angles(0.36, 0.42)
                .with_cast_shadow(self.stained_glass && self.sun_shadow);
            if self.stained_glass && self.sun_shadow {
                spot = spot.with_gobo(self.rose_gobo);
            }
            if let Some(dst) = self.scene.spot_lights_mut().get_mut(slot_idx) {
                *dst = spot;
            }
        }
    }
}

impl FeatureScene for LightShaftHall {
    fn scene(&self) -> &Scene {
        &self.scene
    }

    fn step(&mut self, dt: f32) {
        if self.sweep && dt > 0.0 && dt.is_finite() {
            self.phase = (self.phase + dt * SWEEP_RATE).rem_euclid(TAU);
            self.sync_lights();
        }
    }

    fn is_animating(&self) -> bool {
        self.sweep
    }

    fn light_shafts(&self) -> Option<LightShafts> {
        self.shafts.then_some(LightShafts {
            intensity: if self.stained_glass { 1.25 } else { 1.0 },
            density: self.haze,
            max_distance: HAZE_REACH,
            anisotropy: if self.stained_glass { 0.22 } else { 0.35 },
            bounds: self
                .room_bounds
                .then_some((ROOM_BOUNDS_MIN, ROOM_BOUNDS_MAX)),
        })
    }

    fn controls(&self) -> Vec<Control> {
        vec![
            Control::toggle("shafts", "Light shafts", self.shafts)
                .with_hint("Off shows the plain shadow-mapped hall"),
            Control::toggle("stained-glass", "Stained-glass gobo", self.stained_glass)
                .with_hint("Cathedral rose gobo projecting colored volumetric beams"),
            Control::toggle("room-bounds", "Room bounds clip", self.room_bounds)
                .with_hint("Clips volumetric raymarch strictly inside the sanctuary AABB"),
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
            ("stained-glass", ControlInput::Toggle(on)) => self.stained_glass = on,
            ("room-bounds", ControlInput::Toggle(on)) => self.room_bounds = on,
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
        self.sync_lights();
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
        assert_eq!(shafts.bounds, None);

        hall.apply("room-bounds", ControlInput::Toggle(true));
        let clipped = hall.light_shafts().expect("still on");
        assert_eq!(clipped.bounds, Some((ROOM_BOUNDS_MIN, ROOM_BOUNDS_MAX)));

        hall.apply("haze", ControlInput::Slider(9.0));
        let thick = hall.light_shafts().expect("still on");
        assert_eq!(thick.density.to_bits(), HAZE_RANGE.1.to_bits());

        hall.apply("shafts", ControlInput::Toggle(false));
        assert!(hall.light_shafts().is_none());
    }

    #[test]
    fn stained_glass_toggle_enables_and_disables_rose_gobo_spotlight() {
        let mut hall = LightShaftHall::new();
        assert_eq!(hall.scene.spot_lights().len(), 2);
        assert!(hall.scene.spot_lights().iter().all(|s| s.intensity > 0.0));
        assert!(
            hall.scene
                .spot_lights()
                .iter()
                .all(|s| s.gobo == Some(hall.rose_gobo))
        );

        hall.apply("stained-glass", ControlInput::Toggle(false));
        assert!(hall.scene.spot_lights().iter().all(|s| s.intensity == 0.0));
        assert!(hall.scene.spot_lights().iter().all(|s| s.gobo.is_none()));

        hall.apply("stained-glass", ControlInput::Toggle(true));
        assert!(hall.scene.spot_lights().iter().all(|s| s.intensity > 0.0));
        assert!(
            hall.scene
                .spot_lights()
                .iter()
                .all(|s| s.gobo == Some(hall.rose_gobo))
        );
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
        assert!(!hall.scene.spot_lights()[0].cast_shadow);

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
