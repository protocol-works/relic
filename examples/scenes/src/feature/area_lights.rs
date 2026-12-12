//! Feature scene `area-lights`: rectangular area lights over the physical material lobes
//! (anisotropy, thin-film iridescence, and volume attenuation).

use relic_core::glam::{Quat, Vec3};
use relic_core::helpers::LightHelper;
use relic_core::{
    AmbientLight, BoxGeometry, CylinderGeometry, DirectionalLight, HemisphereLight, Mesh, NodeId,
    RectAreaLight, Scene, SphereGeometry, StandardMaterial, TorusGeometry,
};

use super::{Control, ControlInput, FeatureInfo, FeatureScene, Readout};
use crate::perf::CameraPreset;

const BACKGROUND_HEX: u32 = 0x07080b;
/// Point every panel aims at.
const STAGE_CENTER: Vec3 = Vec3::new(0.0, 0.9, 0.0);
/// Radius and height of the arc the key softbox travels on.
const KEY_ORBIT_RADIUS: f32 = 2.2;
const KEY_HEIGHT: f32 = 4.1;
/// Resting azimuth of the key softbox (radians from `+Z` toward `+X`) and how far it swings.
const KEY_AZIMUTH: f32 = 0.0;
const KEY_SWING: f32 = 1.1;
/// Swing speed in radians of phase per second.
const SWING_RATE: f32 = 0.7;
const KEY_HEIGHT_EDGE: f32 = 1.5;
/// Depth of each glass slab; the material thickness matches it.
const SLAB_DEPTHS: [f32; 3] = [0.12, 0.4, 1.0];

const WIDTH_RANGE: (f32, f32) = (0.3, 4.0);
const INTENSITY_RANGE: (f32, f32) = (0.0, 12.0);
const FLOOR_ROUGHNESS_RANGE: (f32, f32) = (0.05, 1.0);
const ANISOTROPY_RANGE: (f32, f32) = (0.0, 1.0);
const BRUSH_ANGLE_RANGE: (f32, f32) = (0.0, std::f32::consts::PI);
const FILM_RANGE: (f32, f32) = (100.0, 900.0);
const TINT_DISTANCE_RANGE: (f32, f32) = (0.1, 2.0);

const DEFAULT_WIDTH: f32 = 2.4;
const DEFAULT_INTENSITY: f32 = 5.0;
const DEFAULT_FLOOR_ROUGHNESS: f32 = 0.28;
const DEFAULT_ANISOTROPY: f32 = 0.85;
const DEFAULT_FILM: f32 = 420.0;
const DEFAULT_TINT_DISTANCE: f32 = 0.5;

/// One light panel: its index in [`Scene::rect_area_lights`], the glowing mesh that stands in for
/// it, and its wireframe helper.
#[derive(Clone, Copy, Debug)]
struct Panel {
    light: usize,
    mesh: NodeId,
    helper: NodeId,
    /// Intensity relative to the key softbox, so one slider dims the whole rig.
    gain: f32,
}

/// Four [`RectAreaLight`] panels lighting a brushed-metal sphere, a soap bubble, a heat-tinted
/// metal ring, and glass slabs of increasing depth.
#[derive(Clone, Debug)]
pub struct AreaLights {
    scene: Scene,
    panels: [Panel; 4],
    floor: NodeId,
    brushed: [NodeId; 2],
    bubble: NodeId,
    ring: NodeId,
    slabs: [NodeId; 3],
    width: f32,
    intensity: f32,
    floor_roughness: f32,
    anisotropy: f32,
    brush_angle: f32,
    film: f32,
    tint_distance: f32,
    helpers: bool,
    sway: bool,
    phase: f32,
}

impl Default for AreaLights {
    fn default() -> Self {
        Self::new()
    }
}

fn floor_material(roughness: f32) -> StandardMaterial {
    StandardMaterial::from_hex(0x33363d).with_roughness(roughness)
}

impl AreaLights {
    /// Registry description of this scene.
    pub const INFO: FeatureInfo = FeatureInfo {
        id: "area-lights",
        title: "Area Lights",
        summary: "Rectangular area lights shaded with linearly transformed cosines, over the \
                  physical material lobes: an anisotropic brushed metal, thin-film iridescence \
                  on a soap bubble and a tempered ring, and glass that absorbs light with depth.",
        background_hex: BACKGROUND_HEX,
        home: CameraPreset {
            focus: Vec3::new(0.0, 0.85, 0.0),
            yaw: 0.0,
            pitch: 0.27,
            distance: 11.5,
            fov_y: 0.56,
        },
    };

    /// Builds the scene with the key softbox swaying.
    pub fn new() -> Self {
        // The panels carry the scene. A weak sun adds the one thing they cannot: a small source,
        // whose highlight shows the brushed metal's anisotropy, and cast shadows.
        let mut scene = Scene::new()
            .with_background(BACKGROUND_HEX)
            .with_ambient_light(AmbientLight::new(0xffffff, 0.03))
            .with_hemisphere_light(HemisphereLight::new(0x8090b0, 0x0c0a08, 0.06))
            .with_directional_light(
                DirectionalLight::new(Vec3::new(-0.35, 0.8, 0.5), 0.9)
                    .with_color_hex(0xfff4e6)
                    .with_cast_shadow(true),
            )
            .with_environment_intensity(0.4);

        let floor = scene.add(
            Mesh::new(
                BoxGeometry::new(40.0, 0.2, 40.0),
                floor_material(DEFAULT_FLOOR_ROUGHNESS),
            )
            .with_name("Floor")
            .with_xyz(0.0, -0.1, 0.0),
        );

        let lights = [
            (
                "Key softbox",
                RectAreaLight::look_at(
                    Vec3::new(0.0, KEY_HEIGHT, KEY_ORBIT_RADIUS),
                    STAGE_CENTER,
                    0xfff0dc,
                    DEFAULT_INTENSITY,
                    DEFAULT_WIDTH,
                    KEY_HEIGHT_EDGE,
                ),
                1.0,
            ),
            (
                "Cool strip",
                RectAreaLight::look_at(
                    Vec3::new(5.8, 1.45, -0.4),
                    Vec3::new(0.0, 1.0, 0.2),
                    0x6fb4ff,
                    DEFAULT_INTENSITY,
                    0.4,
                    2.7,
                ),
                1.4,
            ),
            (
                "Warm strip",
                RectAreaLight::look_at(
                    Vec3::new(-5.8, 1.45, -0.4),
                    Vec3::new(0.0, 1.0, 0.2),
                    0xff5a8c,
                    DEFAULT_INTENSITY,
                    0.4,
                    2.7,
                ),
                1.4,
            ),
            (
                "Back panel",
                RectAreaLight::look_at(
                    Vec3::new(0.0, 1.2, -3.8),
                    Vec3::new(0.0, 0.9, 0.0),
                    0xfff1e0,
                    DEFAULT_INTENSITY,
                    9.5,
                    1.0,
                ),
                0.45,
            ),
        ];
        let panels = lights.map(|(name, light, gain)| {
            let light = light.with_intensity(DEFAULT_INTENSITY * gain);
            let mesh = scene.add(
                Mesh::new(
                    BoxGeometry::new(1.0, 1.0, 0.02),
                    StandardMaterial::emissive(light.color, light.intensity),
                )
                .with_name(name),
            );
            let helper = scene.add_lines(LightHelper::rect_area(&light));
            Panel {
                light: scene.add_rect_area_light(light),
                mesh,
                helper,
                gain,
            }
        });

        // Station 1: brushed metal, where anisotropy stretches the panel reflections.
        let brushed = [
            scene.add(
                Mesh::new(SphereGeometry::new(0.72, 64), StandardMaterial::chrome())
                    .with_name("Brushed sphere")
                    .with_xyz(-3.7, 0.72, 0.3)
                    // Tip the pole of the UV sphere out of sight; the brushing circles it.
                    .with_rotation(Quat::from_rotation_x(-0.6)),
            ),
            scene.add(
                Mesh::new(
                    CylinderGeometry::uniform(0.62, 0.16, 64),
                    StandardMaterial::chrome(),
                )
                .with_name("Brushed disc")
                .with_xyz(-2.5, 0.08, 1.9),
            ),
        ];
        // Station 2: a soap bubble, pure thin-film interference.
        let bubble = scene.add(
            Mesh::new(
                SphereGeometry::new(0.78, 64),
                StandardMaterial::soap_bubble(),
            )
            .with_name("Soap bubble")
            .with_xyz(-1.3, 1.05, -0.2),
        );
        // Station 3: the same film on a conductor, as on tempered steel.
        let ring = scene.add(
            Mesh::new(
                TorusGeometry::new(0.62, 0.24, 32, 96),
                StandardMaterial::chrome(),
            )
            .with_name("Tempered ring")
            .with_xyz(1.0, 0.92, 0.2)
            .with_rotation(Quat::from_rotation_y(0.5) * Quat::from_rotation_x(0.35)),
        );
        // Station 4: one glass in three depths; deeper slabs absorb more.
        let mut slab_x = 2.75;
        let slabs = SLAB_DEPTHS.map(|depth| {
            let node = scene.add(
                Mesh::new(
                    BoxGeometry::new(0.62, 1.5, depth),
                    StandardMaterial::tinted_glass(0x2fd0a0, depth),
                )
                .with_name("Glass slab")
                .with_xyz(slab_x, 0.75, 0.4)
                .with_rotation(Quat::from_rotation_y(-0.3)),
            );
            slab_x += 0.8;
            node
        });

        let mut area_lights = Self {
            scene,
            panels,
            floor,
            brushed,
            bubble,
            ring,
            slabs,
            width: DEFAULT_WIDTH,
            intensity: DEFAULT_INTENSITY,
            floor_roughness: DEFAULT_FLOOR_ROUGHNESS,
            anisotropy: DEFAULT_ANISOTROPY,
            brush_angle: 0.0,
            film: DEFAULT_FILM,
            tint_distance: DEFAULT_TINT_DISTANCE,
            helpers: false,
            sway: true,
            phase: 0.0,
        };
        area_lights.sync_lights();
        area_lights.sync_materials();
        area_lights
    }

    /// Azimuth of the key softbox for the current swing phase.
    fn key_azimuth(&self) -> f32 {
        KEY_AZIMUTH + KEY_SWING * self.phase.sin()
    }

    /// Writes the control state into every light and moves its glowing mesh and helper onto it.
    fn sync_lights(&mut self) {
        for index in 0..self.panels.len() {
            self.sync_panel(index);
        }
    }

    /// Updates panel `index`: the key softbox (panel `0`) also follows the swing and the width
    /// slider.
    fn sync_panel(&mut self, index: usize) {
        let panel = self.panels[index];
        let azimuth = self.key_azimuth();
        let Some(light) = self.scene.rect_area_lights_mut().get_mut(panel.light) else {
            return;
        };
        let mut updated = light.with_intensity(self.intensity * panel.gain);
        if index == 0 {
            let position = Vec3::new(
                azimuth.sin() * KEY_ORBIT_RADIUS,
                KEY_HEIGHT,
                azimuth.cos() * KEY_ORBIT_RADIUS,
            );
            updated = updated
                .with_position(position)
                .with_size(self.width, KEY_HEIGHT_EDGE)
                .aimed_at(STAGE_CENTER);
        }
        *light = updated;

        if let Some(transform) = self.scene.transform_mut(panel.mesh) {
            // Just behind the emitting plane, so the mesh never shades itself.
            transform.position = updated.position - updated.direction() * 0.03;
            transform.rotation = updated.rotation;
            transform.scale = Vec3::new(updated.width, updated.height, 1.0);
        }
        if let Some(material) = self.scene.material_mut(panel.mesh) {
            *material = StandardMaterial::emissive(updated.color, updated.intensity);
        }
        // A hidden helper keeps its old outline; showing it goes through `sync_lights`.
        if self.helpers
            && let Some(lines) = self.scene.lines_mut(panel.helper)
        {
            lines.vertices = LightHelper::rect_area(&updated).vertices;
        }
        self.scene.set_visible(panel.helper, self.helpers);
    }

    fn sync_materials(&mut self) {
        let brushed = StandardMaterial::brushed_metal(0xc9ced6, 0.32, self.anisotropy)
            .with_anisotropy(self.anisotropy, self.brush_angle);
        let bubble =
            StandardMaterial::soap_bubble().with_iridescence_thickness(self.film * 0.5, self.film);
        let ring = StandardMaterial::metal_hex(0xc8ccd4, 0.16)
            .with_iridescence(1.0, 1.9)
            .with_iridescence_thickness(self.film * 0.5, self.film);
        let floor = floor_material(self.floor_roughness);

        let mut assign = |node: NodeId, material: StandardMaterial| {
            if let Some(slot) = self.scene.material_mut(node) {
                *slot = material;
            }
        };
        assign(self.floor, floor);
        for node in self.brushed {
            assign(node, brushed);
        }
        assign(self.bubble, bubble);
        assign(self.ring, ring);
        for (node, depth) in self.slabs.into_iter().zip(SLAB_DEPTHS) {
            assign(
                node,
                StandardMaterial::tinted_glass(0x2fd0a0, depth)
                    .with_attenuation(0x2fd0a0, self.tint_distance),
            );
        }
    }
}

impl FeatureScene for AreaLights {
    fn scene(&self) -> &Scene {
        &self.scene
    }

    fn step(&mut self, dt: f32) {
        if self.sway && dt > 0.0 && dt.is_finite() {
            self.phase = (self.phase + dt * SWING_RATE).rem_euclid(std::f32::consts::TAU);
            // Only the key softbox moves.
            self.sync_panel(0);
        }
    }

    fn is_animating(&self) -> bool {
        self.sway
    }

    fn controls(&self) -> Vec<Control> {
        let slider = |id, label, value, range: (f32, f32)| {
            Control::slider(id, label, value, range.0, range.1)
        };
        vec![
            slider("width", "Softbox width", self.width, WIDTH_RANGE)
                .with_hint("A wider panel gives softer highlights and shading"),
            slider("intensity", "Intensity", self.intensity, INTENSITY_RANGE),
            slider(
                "floor-roughness",
                "Floor roughness",
                self.floor_roughness,
                FLOOR_ROUGHNESS_RANGE,
            )
            .with_hint("Rougher floors blur the panel reflections"),
            slider(
                "anisotropy",
                "Anisotropy",
                self.anisotropy,
                ANISOTROPY_RANGE,
            ),
            slider(
                "brush-angle",
                "Brush angle",
                self.brush_angle,
                BRUSH_ANGLE_RANGE,
            ),
            slider("film", "Film thickness (nm)", self.film, FILM_RANGE)
                .with_hint("Thin-film thickness on the bubble and the ring"),
            slider(
                "tint-distance",
                "Tint distance",
                self.tint_distance,
                TINT_DISTANCE_RANGE,
            )
            .with_hint("Depth of glass at which the light reaches the tint colour"),
            Control::toggle("helpers", "Light helpers", self.helpers),
            Control::toggle("sway", "Sway key light", self.sway)
                .with_hint("Off lets the viewport rest at 0% GPU"),
            Control::action("reset", "Reset"),
        ]
    }

    fn apply(&mut self, control: &str, input: ControlInput<'_>) {
        let clamp = |value: f32, range: (f32, f32)| value.clamp(range.0, range.1);
        match (control, input) {
            ("width", ControlInput::Slider(v)) if v.is_finite() => {
                self.width = clamp(v, WIDTH_RANGE);
            }
            ("intensity", ControlInput::Slider(v)) if v.is_finite() => {
                self.intensity = clamp(v, INTENSITY_RANGE);
            }
            ("floor-roughness", ControlInput::Slider(v)) if v.is_finite() => {
                self.floor_roughness = clamp(v, FLOOR_ROUGHNESS_RANGE);
            }
            ("anisotropy", ControlInput::Slider(v)) if v.is_finite() => {
                self.anisotropy = clamp(v, ANISOTROPY_RANGE);
            }
            ("brush-angle", ControlInput::Slider(v)) if v.is_finite() => {
                self.brush_angle = clamp(v, BRUSH_ANGLE_RANGE);
            }
            ("film", ControlInput::Slider(v)) if v.is_finite() => {
                self.film = clamp(v, FILM_RANGE);
            }
            ("tint-distance", ControlInput::Slider(v)) if v.is_finite() => {
                self.tint_distance = clamp(v, TINT_DISTANCE_RANGE);
            }
            ("helpers", ControlInput::Toggle(on)) => self.helpers = on,
            ("sway", ControlInput::Toggle(on)) => self.sway = on,
            ("reset", ControlInput::Action) => {
                *self = Self::new();
                return;
            }
            _ => return,
        }
        self.sync_lights();
        self.sync_materials();
    }

    fn readouts(&self) -> Vec<Readout> {
        let lights = self.scene.rect_area_lights();
        let area: f32 = lights.iter().map(RectAreaLight::area).sum();
        vec![
            Readout::new("Area lights", lights.len().to_string()),
            Readout::new("Emitting area", format!("{area:.1} m²")),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn material_of(scene: &AreaLights, node: NodeId) -> StandardMaterial {
        scene
            .scene
            .meshes()
            .iter()
            .find(|mesh| mesh.node == node)
            .map(|mesh| mesh.material)
            .expect("mesh")
    }

    fn key(scene: &AreaLights) -> RectAreaLight {
        scene.scene.rect_area_lights()[scene.panels[0].light]
    }

    #[test]
    fn each_panel_mesh_sits_on_its_light_and_faces_the_stage() {
        let mut scene = AreaLights::new();
        scene.step(0.4);
        assert_eq!(scene.scene.rect_area_lights().len(), scene.panels.len());
        for panel in scene.panels {
            let light = scene.scene.rect_area_lights()[panel.light];
            let world = scene.scene.world_matrix(panel.mesh);
            let (scale, rotation, position) = world.to_scale_rotation_translation();
            assert!(position.distance(light.position) < 0.05);
            assert!(rotation.angle_between(light.rotation) < 1e-3);
            assert!((scale.x - light.width).abs() < 1e-4);
            assert!((scale.y - light.height).abs() < 1e-4);
            // Every panel shines toward the objects, not away from them.
            let to_stage = (STAGE_CENTER - light.position).normalize();
            assert!(light.direction().dot(to_stage) > 0.8);
        }
    }

    #[test]
    fn sliders_drive_the_lights_and_the_material_lobes() {
        let mut scene = AreaLights::new();
        scene.apply("width", ControlInput::Slider(3.5));
        scene.apply("intensity", ControlInput::Slider(2.0));
        assert_eq!(key(&scene).width, 3.5);
        assert_eq!(key(&scene).intensity, 2.0);
        let strip = scene.scene.rect_area_lights()[scene.panels[1].light];
        assert!(
            (strip.intensity - 2.0 * scene.panels[1].gain).abs() < 1e-5,
            "one slider dims the whole rig"
        );

        scene.apply("anisotropy", ControlInput::Slider(0.0));
        assert!(!material_of(&scene, scene.brushed[0]).has_anisotropy());
        scene.apply("anisotropy", ControlInput::Slider(0.6));
        scene.apply("brush-angle", ControlInput::Slider(1.0));
        let brushed = material_of(&scene, scene.brushed[1]);
        assert_eq!(brushed.anisotropy, 0.6);
        assert_eq!(brushed.anisotropy_rotation, 1.0);

        scene.apply("film", ControlInput::Slider(650.0));
        for node in [scene.bubble, scene.ring] {
            let material = material_of(&scene, node);
            assert!(material.has_iridescence());
            assert_eq!(material.iridescence_thickness(), 650.0);
        }

        // The slabs share one glass; only their depth differs, so the deepest absorbs the most.
        scene.apply("tint-distance", ControlInput::Slider(0.25));
        let absorbed: Vec<f32> = scene
            .slabs
            .iter()
            .map(|&node| {
                let material = material_of(&scene, node);
                assert_eq!(material.attenuation_distance, 0.25);
                material.attenuation_coefficient()[0] * material.thickness
            })
            .collect();
        assert!(absorbed[0] < absorbed[1] && absorbed[1] < absorbed[2]);

        scene.apply("floor-roughness", ControlInput::Slider(0.9));
        assert_eq!(material_of(&scene, scene.floor).roughness, 0.9);
    }

    #[test]
    fn the_key_light_sways_only_while_on_and_reset_restores_the_start() {
        let mut scene = AreaLights::new();
        let start = key(&scene);
        assert!(scene.is_animating());
        scene.step(0.5);
        let moved = key(&scene);
        assert!(moved.position.distance(start.position) > 0.1);
        for dt in [f32::NAN, f32::INFINITY, -1.0] {
            scene.step(dt);
        }
        assert_eq!(key(&scene), moved);

        scene.apply("sway", ControlInput::Toggle(false));
        assert!(!scene.is_animating(), "a still rig lets the host rest");
        scene.step(0.5);
        assert_eq!(key(&scene), moved);

        scene.apply("helpers", ControlInput::Toggle(true));
        scene.apply("reset", ControlInput::Action);
        assert_eq!(scene.controls(), AreaLights::new().controls());
        assert_eq!(key(&scene), start);
    }
}
