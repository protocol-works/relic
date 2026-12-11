//! Feature scene `camera-rigs`: one plaza, four ways to move a camera through it.

mod rigs;

use relic_core::glam::{Quat, Vec3};
use relic_core::math::hash;
use relic_core::{
    BoxGeometry, Camera, CylinderGeometry, Fog, Mesh, Scene, SphereGeometry, StandardMaterial,
    Texture2D, TorusGeometry,
};

use super::{Control, ControlInput, FeatureInfo, FeatureScene, Gesture, HostSetup, Readout, stage};
use crate::perf::CameraPreset;

pub use rigs::RigKind;
use rigs::RigSet;

const BACKGROUND_HEX: u32 = 0x0a0c11;
/// Settle tolerance for the rigs' damped motion.
const REST_EPS: f32 = 1e-4;
/// Columns standing in a ring around the plaza, and the ring's radius.
const COLUMNS: i32 = 11;
const COLUMN_RING: f32 = 10.5;
/// Half-width in radians of the gap left in the ring where the home view looks in.
const RING_GAP: f32 = 1.15;

const RIG_NAMES: [&str; 4] = ["Orbit", "Map", "Arcball", "Fly"];

/// A plaza with landmarks at several distances, viewed through a selectable camera rig.
///
/// Under [`RigKind::Orbit`] the host's own orbit camera is used; the other rigs are owned by the
/// scene, which takes the host's gestures and supplies the camera.
#[derive(Clone, Debug)]
pub struct CameraRigs {
    scene: Scene,
    rigs: RigSet,
}

impl Default for CameraRigs {
    fn default() -> Self {
        Self::new()
    }
}

/// Lights, ground, and landmarks: a gate to pass through, a ring of columns, hoops overhead.
fn plaza(home_yaw: f32) -> Scene {
    let mut scene = stage::studio(BACKGROUND_HEX).with_fog(Fog::new(BACKGROUND_HEX, 26.0, 70.0));

    // A checkered ground makes panning and dollying readable.
    let tiles = scene.add_texture(Texture2D::checkerboard(64, 2, 0x2b303a, 0x1f232b));
    scene.add(
        Mesh::new(
            BoxGeometry::new(48.0, 0.2, 48.0),
            StandardMaterial::from_hex(0xffffff)
                .with_roughness(0.9)
                .with_map(tiles)
                .with_uv_scale(12.0, 12.0),
        )
        .with_name("Ground")
        .with_xyz(0.0, -0.1, 0.0),
    );

    // The landmark at the focus.
    scene.add(
        Mesh::new(BoxGeometry::new(0.8, 3.0, 0.8), StandardMaterial::gold())
            .with_name("Obelisk")
            .with_xyz(0.0, 1.5, 0.0)
            .with_rotation(Quat::from_rotation_y(0.6)),
    );
    scene.add(
        Mesh::new(SphereGeometry::new(0.42, 40), StandardMaterial::chrome())
            .with_name("Orb")
            .with_xyz(0.0, 3.45, 0.0),
    );

    // A gate beside the obelisk, wide enough to fly through.
    let stone = StandardMaterial::from_hex(0x596070).with_roughness(0.7);
    let gate_turn = Quat::from_rotation_y(0.2);
    let gate_at = Vec3::new(-5.4, 0.0, 1.2);
    for (name, size, local) in [
        (
            "Gate Post",
            Vec3::new(0.5, 3.2, 0.5),
            Vec3::new(-1.7, 1.6, 0.0),
        ),
        (
            "Gate Post",
            Vec3::new(0.5, 3.2, 0.5),
            Vec3::new(1.7, 1.6, 0.0),
        ),
        (
            "Gate Lintel",
            Vec3::new(4.4, 0.45, 0.6),
            Vec3::new(0.0, 3.42, 0.0),
        ),
    ] {
        scene.add(
            Mesh::new(BoxGeometry::new(size.x, size.y, size.z), stone)
                .with_name(name)
                .with_position(gate_at + gate_turn * local)
                .with_rotation(gate_turn),
        );
    }

    for i in 0..COLUMNS {
        // Spread over the ring except for the gap around the home view's heading.
        let arc = std::f32::consts::TAU - 2.0 * RING_GAP;
        let angle = home_yaw + RING_GAP + arc * i as f32 / (COLUMNS - 1) as f32;
        let height = 1.6 + hash(i, 7) * 2.6;
        let tint = if i % 3 == 0 {
            StandardMaterial::copper()
        } else {
            StandardMaterial::ceramic()
        };
        scene.add(
            Mesh::new(CylinderGeometry::uniform(0.34, height, 28), tint)
                .with_name("Column")
                .with_xyz(
                    angle.sin() * COLUMN_RING,
                    height * 0.5,
                    angle.cos() * COLUMN_RING,
                ),
        );
    }

    // Hoops at different heights and headings, for the free rigs to thread.
    for (i, position) in [
        Vec3::new(4.4, 2.2, 2.6),
        Vec3::new(5.6, 3.3, -2.4),
        Vec3::new(-2.4, 4.3, -5.2),
    ]
    .into_iter()
    .enumerate()
    {
        scene.add(
            Mesh::new(
                TorusGeometry::new(1.0, 0.09, 14, 56),
                StandardMaterial::from_hex(0x4fb3ff).with_emissive(1.4),
            )
            .with_name("Hoop")
            .with_position(position)
            .with_rotation(Quat::from_rotation_y(0.9 * i as f32 - 0.5)),
        );
    }
    scene
}

impl CameraRigs {
    /// Registry description of this scene.
    pub const INFO: FeatureInfo = FeatureInfo {
        id: "camera-rigs",
        title: "Camera Rigs",
        summary: "Four camera rigs over one plaza. Orbit circles a focus, Map slides the ground \
                  under a level horizon, Arcball tumbles with no fixed up axis, and Fly moves \
                  freely in first person. Drag and scroll in the viewport to compare them.",
        background_hex: BACKGROUND_HEX,
        home: CameraPreset {
            focus: Vec3::new(0.0, 1.5, 0.0),
            yaw: 0.42,
            pitch: 0.3,
            distance: 17.0,
            fov_y: 0.6,
        },
    };

    /// Builds the plaza with the host's orbit camera selected.
    pub fn new() -> Self {
        Self {
            scene: plaza(Self::INFO.home.yaw),
            rigs: RigSet::new(Self::INFO.home),
        }
    }

    /// The selected rig.
    pub const fn rig(&self) -> RigKind {
        self.rigs.kind()
    }
}

impl FeatureScene for CameraRigs {
    fn scene(&self) -> &Scene {
        &self.scene
    }

    fn configure(&mut self, host: &HostSetup<'_>) {
        let home = if host.hud {
            Self::INFO.home.beside_hud()
        } else {
            Self::INFO.home
        };
        let kind = self.rigs.kind();
        self.rigs = RigSet::new(home);
        self.rigs.select(kind);
    }

    fn step(&mut self, dt: f32) {
        self.rigs.step(dt);
    }

    fn is_animating(&self) -> bool {
        !self.rigs.is_settled(REST_EPS)
    }

    fn camera(&self, aspect: f32) -> Option<Camera> {
        self.rigs.camera(aspect)
    }

    fn gesture(&mut self, gesture: Gesture) -> bool {
        match gesture {
            Gesture::Orbit { dx, dy } => self.rigs.orbit_drag(dx, dy),
            Gesture::Pan {
                dx,
                dy,
                viewport_height,
            } => self.rigs.pan_drag(dx, dy, viewport_height),
            Gesture::Zoom { factor } => self.rigs.zoom(factor),
            Gesture::Home => {
                self.rigs.reset();
                false
            }
        }
    }

    fn controls(&self) -> Vec<Control> {
        let kind = self.rigs.kind();
        vec![Control::choice("rig", "Rig", &RIG_NAMES, kind as usize).with_hint(kind.hint())]
    }

    fn apply(&mut self, control: &str, input: ControlInput<'_>) {
        if let ("rig", ControlInput::Choice(index)) = (control, input)
            && let Some(&kind) = RigKind::ALL.get(index)
        {
            self.rigs.select(kind);
        }
    }

    fn readouts(&self) -> Vec<Readout> {
        vec![Readout::new("Type", self.rigs.kind().type_name())]
    }
}

#[cfg(test)]
mod tests {
    use relic_physics::SpringCamera;

    use super::*;

    /// Same pose and lens (the rigs choose their own clip planes, so depth rows may differ).
    fn close(a: &Camera, b: &Camera) -> bool {
        let (pa, pb) = (a.proj_matrix(), b.proj_matrix());
        a.view_matrix().abs_diff_eq(b.view_matrix(), 1e-3)
            && (pa.x_axis.x - pb.x_axis.x).abs() < 1e-4
            && (pa.y_axis.y - pb.y_axis.y).abs() < 1e-4
    }

    fn settle(scene: &mut CameraRigs) {
        for _ in 0..1200 {
            scene.step(1.0 / 60.0);
        }
    }

    #[test]
    fn rig_labels_match_the_choice_control() {
        for (kind, name) in RigKind::ALL.iter().zip(RIG_NAMES) {
            assert_eq!(kind.label(), name);
        }
    }

    #[test]
    fn every_rig_starts_at_the_hosts_home_view() {
        for hud in [false, true] {
            let mut scene = CameraRigs::new();
            scene.configure(&HostSetup {
                hud,
                ..HostSetup::default()
            });
            let home = if hud {
                CameraRigs::INFO.home.beside_hud()
            } else {
                CameraRigs::INFO.home
            };
            let orbit = SpringCamera::new(home.focus, home.yaw, home.pitch, home.distance)
                .with_fov_y(home.fov_y)
                .camera(1.6);
            assert!(scene.camera(1.6).is_none(), "orbit is the host's camera");
            for (index, name) in RIG_NAMES.iter().enumerate().skip(1) {
                scene.apply("rig", ControlInput::Choice(index));
                let camera = scene.camera(1.6).expect("a rig camera");
                assert!(close(&camera, &orbit), "{name} does not start at home");
            }
        }
    }

    #[test]
    fn rigs_take_gestures_then_come_to_rest_and_home_returns_them() {
        let mut scene = CameraRigs::new();
        let gestures = [
            Gesture::Orbit {
                dx: 60.0,
                dy: -25.0,
            },
            Gesture::Pan {
                dx: 30.0,
                dy: 12.0,
                viewport_height: 720.0,
            },
            Gesture::Zoom { factor: 0.85 },
        ];
        for gesture in gestures {
            assert!(!scene.gesture(gesture), "orbit leaves gestures to the host");
        }

        for (index, name) in RIG_NAMES.iter().enumerate().skip(1) {
            scene.apply("rig", ControlInput::Choice(index));
            assert!(!scene.is_animating(), "{name} starts at rest");
            let before = scene.camera(1.6).expect("a rig camera");
            for gesture in gestures {
                assert!(scene.gesture(gesture), "{name} ignored {gesture:?}");
            }
            assert!(scene.is_animating(), "{name} did not react");
            settle(&mut scene);
            assert!(!scene.is_animating(), "{name} never came to rest");
            let after = scene.camera(1.6).expect("a rig camera");
            assert!(!close(&before, &after), "{name} did not move the view");

            assert!(
                !scene.gesture(Gesture::Home),
                "the host resets its camera too"
            );
            let home = scene.camera(1.6).expect("a rig camera");
            assert!(close(&before, &home), "{name} did not return home");
        }
    }

    /// The scene with rig `index` selected, at home and at rest.
    fn with_rig(index: usize) -> (CameraRigs, Camera) {
        let mut scene = CameraRigs::new();
        scene.apply("rig", ControlInput::Choice(index));
        let home = scene.camera(1.6).expect("a rig camera");
        (scene, home)
    }

    fn right_of(camera: &Camera) -> Vec3 {
        (camera.target - camera.eye).cross(camera.up).normalize()
    }

    #[test]
    fn every_rig_answers_each_gesture_on_its_own() {
        let gestures = [
            Gesture::Orbit {
                dx: 60.0,
                dy: -25.0,
            },
            Gesture::Pan {
                dx: 30.0,
                dy: 12.0,
                viewport_height: 720.0,
            },
            Gesture::Zoom { factor: 0.85 },
        ];
        for (index, name) in RIG_NAMES.iter().enumerate().skip(1) {
            for gesture in gestures {
                let (mut scene, home) = with_rig(index);
                assert!(scene.gesture(gesture));
                settle(&mut scene);
                let after = scene.camera(1.6).expect("a rig camera");
                assert!(!close(&home, &after), "{name} ignored {gesture:?}");
            }
        }
    }

    #[test]
    fn a_pan_drag_to_the_right_slides_the_camera_left_and_zooming_in_moves_closer() {
        for (index, name) in RIG_NAMES.iter().enumerate().skip(1) {
            let (mut scene, home) = with_rig(index);
            scene.gesture(Gesture::Pan {
                dx: 40.0,
                dy: 0.0,
                viewport_height: 720.0,
            });
            settle(&mut scene);
            let after = scene.camera(1.6).expect("a rig camera");
            let slide = (after.eye - home.eye).dot(right_of(&home));
            assert!(slide < -1e-3, "{name}: the view follows the drag ({slide})");

            let (mut scene, home) = with_rig(index);
            scene.gesture(Gesture::Zoom { factor: 0.85 });
            settle(&mut scene);
            let after = scene.camera(1.6).expect("a rig camera");
            let forward = (home.target - home.eye).normalize();
            let advance = (after.eye - home.eye).dot(forward);
            assert!(
                advance > 1e-3,
                "{name}: zooming in moves forward ({advance})"
            );
        }
    }

    #[test]
    fn selecting_a_rig_or_going_home_discards_what_the_last_gesture_left() {
        // Map is moved, left for another rig, and comes back at home.
        let (mut scene, home) = with_rig(1);
        scene.gesture(Gesture::Zoom { factor: 0.6 });
        settle(&mut scene);
        scene.apply("rig", ControlInput::Choice(2));
        scene.apply("rig", ControlInput::Choice(1));
        assert!(close(&home, &scene.camera(1.6).expect("a rig camera")));

        // Fly collects a look drag until the next step; while it waits the scene is not at
        // rest, and Home drops it.
        let fly = RIG_NAMES.len() - 1;
        let (mut scene, home) = with_rig(fly);
        scene.gesture(Gesture::Orbit { dx: 80.0, dy: 0.0 });
        assert!(
            scene.is_animating(),
            "a pending look still has to be applied"
        );
        scene.gesture(Gesture::Home);
        assert!(!scene.is_animating());
        settle(&mut scene);
        assert!(close(&home, &scene.camera(1.6).expect("a rig camera")));
    }
}
