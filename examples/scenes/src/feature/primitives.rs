//! Feature scene `primitives`: the built-in parametric solids under one shared PBR material.

use relic_core::glam::{Quat, Vec3};
use relic_core::{
    AmbientLight, BoxGeometry, CapsuleGeometry, ConeGeometry, CylinderGeometry, DirectionalLight,
    Geometry, HemisphereLight, Mesh, NodeId, Scene, SphereGeometry, StandardMaterial,
    TorusGeometry,
};

use super::{Control, ControlInput, FeatureInfo, FeatureScene, Readout};
use crate::perf::{CameraPreset, format_compact_u64};

const BACKGROUND_HEX: u32 = 0x0b0d12;
/// Spacing between neighboring solids along X.
const SPACING: f32 = 1.9;
/// Height of every solid's center above the floor.
const HOVER_Y: f32 = 1.05;
/// Turntable speed in radians per second.
const SPIN_RATE: f32 = 0.6;
/// Fixed tilt so the spin shows each solid's caps and seams.
const TILT: f32 = 0.35;
const ROUGHNESS_RANGE: (f32, f32) = (0.04, 1.0);

const MATERIAL_NAMES: [&str; 5] = ["Gold", "Chrome", "Copper", "Ceramic", "Obsidian"];

fn material_preset(index: usize) -> StandardMaterial {
    match index {
        1 => StandardMaterial::chrome(),
        2 => StandardMaterial::copper(),
        3 => StandardMaterial::ceramic(),
        4 => StandardMaterial::obsidian(),
        _ => StandardMaterial::gold(),
    }
}

/// The built-in [`Geometry`] constructors side by side, sharing one material the controls edit.
#[derive(Clone, Debug)]
pub struct Primitives {
    scene: Scene,
    solids: Vec<NodeId>,
    triangles: usize,
    material: usize,
    roughness: f32,
    wireframe: bool,
    spin: bool,
    angle: f32,
}

impl Default for Primitives {
    fn default() -> Self {
        Self::new()
    }
}

impl Primitives {
    /// Registry description of this scene.
    pub const INFO: FeatureInfo = FeatureInfo {
        id: "primitives",
        title: "Primitives",
        summary: "The built-in parametric solids: box, sphere, cylinder, cone, torus, and \
                  capsule. Each is a Geometry descriptor the renderer tessellates once and \
                  instances, and all six share one StandardMaterial here.",
        background_hex: BACKGROUND_HEX,
        home: CameraPreset {
            focus: Vec3::new(0.0, 0.95, 0.0),
            yaw: 0.0,
            pitch: 0.22,
            distance: 14.5,
            fov_y: 0.56,
        },
    };

    /// Builds the scene with the gold preset and the turntable running.
    pub fn new() -> Self {
        let mut scene = Scene::new()
            .with_background(BACKGROUND_HEX)
            .with_ambient_light(AmbientLight::new(0xffffff, 0.28))
            .with_hemisphere_light(HemisphereLight::new(0xa9c4ff, 0x1a1410, 0.4))
            .with_directional_light(
                DirectionalLight::new(Vec3::new(-0.5, 0.75, 0.45), 2.2)
                    .with_color_hex(0xfff4e6)
                    .with_cast_shadow(true),
            );
        let floor = StandardMaterial::from_hex(0x2a2e37).with_roughness(0.85);
        scene.add(
            Mesh::new(BoxGeometry::new(13.5, 0.2, 5.0), floor)
                .with_name("Floor")
                .with_xyz(0.0, -0.1, 0.0),
        );

        let shapes: [(&str, Geometry); 6] = [
            ("Box", BoxGeometry::new(1.1, 1.1, 1.1)),
            ("Sphere", SphereGeometry::new(0.68, 48)),
            ("Cylinder", CylinderGeometry::uniform(0.52, 1.25, 48)),
            ("Cone", ConeGeometry::new(0.62, 1.3, 48)),
            ("Torus", TorusGeometry::new(0.5, 0.2, 24, 64)),
            ("Capsule", CapsuleGeometry::new(0.4, 0.7, 12, 32)),
        ];
        let first_x = -SPACING * (shapes.len() as f32 - 1.0) * 0.5;
        let mut triangles = 0;
        let solids = shapes
            .into_iter()
            .enumerate()
            .map(|(i, (name, geometry))| {
                triangles += geometry.to_mesh_data().triangle_count();
                scene.add(
                    Mesh::new(geometry, StandardMaterial::gold())
                        .with_name(name)
                        .with_xyz(first_x + SPACING * i as f32, HOVER_Y, 0.0),
                )
            })
            .collect();

        let mut primitives = Self {
            scene,
            solids,
            triangles,
            material: 0,
            roughness: material_preset(0).roughness,
            wireframe: false,
            spin: true,
            angle: 0.0,
        };
        primitives.sync_materials();
        primitives.sync_rotation();
        primitives
    }

    fn sync_materials(&mut self) {
        let mut material = material_preset(self.material);
        material.roughness = self.roughness;
        material.wireframe = self.wireframe;
        for &node in &self.solids {
            if let Some(slot) = self.scene.material_mut(node) {
                *slot = material;
            }
        }
    }

    fn sync_rotation(&mut self) {
        let rotation = Quat::from_rotation_y(self.angle) * Quat::from_rotation_x(TILT);
        for &node in &self.solids {
            if let Some(transform) = self.scene.transform_mut(node) {
                transform.rotation = rotation;
            }
        }
    }
}

impl FeatureScene for Primitives {
    fn scene(&self) -> &Scene {
        &self.scene
    }

    fn step(&mut self, dt: f32) {
        if self.spin && dt > 0.0 && dt.is_finite() {
            self.angle = (self.angle + dt * SPIN_RATE).rem_euclid(std::f32::consts::TAU);
            self.sync_rotation();
        }
    }

    fn is_animating(&self) -> bool {
        self.spin
    }

    fn controls(&self) -> Vec<Control> {
        vec![
            Control::choice("material", "Material", &MATERIAL_NAMES, self.material),
            Control::slider(
                "roughness",
                "Roughness",
                self.roughness,
                ROUGHNESS_RANGE.0,
                ROUGHNESS_RANGE.1,
            ),
            Control::toggle("wireframe", "Wireframe", self.wireframe)
                .with_hint("Draw triangle edges instead of filled faces"),
            Control::toggle("spin", "Spin", self.spin)
                .with_hint("Off lets the viewport rest at 0% GPU"),
            Control::action("reset", "Reset"),
        ]
    }

    fn apply(&mut self, control: &str, input: ControlInput<'_>) {
        match (control, input) {
            ("material", ControlInput::Choice(index)) if index < MATERIAL_NAMES.len() => {
                self.material = index;
                self.roughness = material_preset(index).roughness;
            }
            ("roughness", ControlInput::Slider(value)) if value.is_finite() => {
                self.roughness = value.clamp(ROUGHNESS_RANGE.0, ROUGHNESS_RANGE.1);
            }
            ("wireframe", ControlInput::Toggle(on)) => self.wireframe = on,
            ("spin", ControlInput::Toggle(on)) => self.spin = on,
            ("reset", ControlInput::Action) => {
                *self = Self::new();
                return;
            }
            _ => return,
        }
        self.sync_materials();
    }

    fn readouts(&self) -> Vec<Readout> {
        vec![
            Readout::new("Solids", self.solids.len().to_string()),
            Readout::new("Triangles", format_compact_u64(self.triangles as u64)),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn material_of(scene: &Primitives, index: usize) -> StandardMaterial {
        let node = scene.solids[index];
        scene
            .scene
            .meshes()
            .iter()
            .find(|mesh| mesh.node == node)
            .map(|mesh| mesh.material)
            .expect("solid mesh")
    }

    #[test]
    fn a_non_finite_time_step_or_roughness_leaves_the_scene_as_it_was() {
        let mut scene = Primitives::new();
        scene.step(0.25);
        let (angle, roughness) = (scene.angle, scene.roughness);
        for dt in [f32::INFINITY, f32::NAN, -1.0] {
            scene.step(dt);
        }
        assert_eq!(scene.angle.to_bits(), angle.to_bits());
        for value in [f32::NAN, f32::INFINITY] {
            scene.apply("roughness", ControlInput::Slider(value));
        }
        assert_eq!(scene.roughness.to_bits(), roughness.to_bits());
        for &node in &scene.solids {
            assert!(scene.scene.world_matrix(node).is_finite());
        }
        assert!(material_of(&scene, 0).roughness.is_finite());
    }

    #[test]
    fn material_choice_restyles_every_solid_and_roughness_overrides_the_preset() {
        let mut scene = Primitives::new();
        scene.apply("material", ControlInput::Choice(1));
        let chrome = StandardMaterial::chrome();
        for i in 0..scene.solids.len() {
            let material = material_of(&scene, i);
            assert_eq!(material.metallic.to_bits(), chrome.metallic.to_bits());
            assert_eq!(material.roughness.to_bits(), chrome.roughness.to_bits());
        }

        scene.apply("roughness", ControlInput::Slider(7.0));
        assert_eq!(material_of(&scene, 3).roughness.to_bits(), 1.0f32.to_bits());
        scene.apply("wireframe", ControlInput::Toggle(true));
        assert!(material_of(&scene, 5).wireframe);

        // An out-of-range option is ignored rather than wrapping to another preset.
        scene.apply("material", ControlInput::Choice(99));
        assert_eq!(scene.material, 1);
    }

    #[test]
    fn turntable_turns_only_while_on_and_reset_restores_the_start() {
        let mut scene = Primitives::new();
        let start = scene.scene.world_matrix(scene.solids[0]);
        assert!(scene.is_animating());
        scene.step(0.5);
        let turned = scene.scene.world_matrix(scene.solids[0]);
        assert!(!turned.abs_diff_eq(start, 1e-4));

        scene.apply("spin", ControlInput::Toggle(false));
        assert!(
            !scene.is_animating(),
            "a stopped turntable lets the host rest"
        );
        scene.step(0.5);
        assert!(
            scene
                .scene
                .world_matrix(scene.solids[0])
                .abs_diff_eq(turned, 1e-6)
        );

        scene.apply("material", ControlInput::Choice(4));
        scene.apply("reset", ControlInput::Action);
        assert_eq!(scene.controls(), Primitives::new().controls());
        assert!(
            scene
                .scene
                .world_matrix(scene.solids[0])
                .abs_diff_eq(start, 1e-6)
        );
    }
}
