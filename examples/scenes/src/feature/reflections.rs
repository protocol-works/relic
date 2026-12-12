//! Feature scene `reflections`: the views a renderer draws ahead of the main one — a planar
//! mirror, a render target shown on a monitor, a cube-camera reflection probe, and a shadow
//! catcher.

use std::f32::consts::TAU;

use relic_core::glam::{Quat, Vec3};
use relic_core::{
    BoxGeometry, ConeGeometry, CubeCamera, CubeCameraId, CylinderGeometry, Geometry, Mesh,
    MeshData, NodeId, PerspectiveCamera, PlaneGeometry, Reflector, RefreshPolicy, RenderTarget,
    RenderTargetId, Scene, ShadowMaterial, SphereGeometry, StandardMaterial, TorusGeometry,
    Transform, Vertex,
};

use super::stage::studio;
use super::{Control, ControlInput, FeatureInfo, FeatureScene, Readout};
use crate::perf::CameraPreset;

const BACKGROUND_HEX: u32 = 0x1b2230;
/// Center of the chrome ball, and of the orbit the props travel on.
const BALL_CENTER: Vec3 = Vec3::new(0.0, 1.25, 0.0);
const BALL_RADIUS: f32 = 0.85;
const ORBIT_RADIUS: f32 = 2.3;
/// Orbit speed in radians per second.
const ORBIT_RATE: f32 = 0.6;
/// Where the monitor's camera stands.
const MONITOR_EYE: Vec3 = Vec3::new(4.2, 3.4, -5.0);
/// Center of the floating island that only a shadow catcher sits under.
const ISLAND: Vec3 = Vec3::new(5.4, 0.0, 0.6);

const ROUGHNESS_RANGE: (f32, f32) = (0.0, 1.0);
const REFLECTIVITY_RANGE: (f32, f32) = (0.0, 1.0);
const OPACITY_RANGE: (f32, f32) = (0.0, 1.0);

const DEFAULT_ROUGHNESS: f32 = 0.0;
const DEFAULT_REFLECTIVITY: f32 = 0.85;
const DEFAULT_OPACITY: f32 = 0.6;

const PROBE_MODES: &[&str] = &["Baked once", "Every 4 frames", "Every frame"];
const DEFAULT_PROBE_MODE: usize = 1;

/// An upright `width × height` quad facing `+Z` whose texture reads like a picture: `u` runs
/// right and `v` runs down.
fn screen_quad(width: f32, height: f32) -> Geometry {
    let (hw, hh) = (width * 0.5, height * 0.5);
    let n = [0.0, 0.0, 1.0];
    Geometry::custom(MeshData::new(
        vec![
            Vertex::new([-hw, -hh, 0.0], n, [0.0, 1.0]),
            Vertex::new([hw, -hh, 0.0], n, [1.0, 1.0]),
            Vertex::new([hw, hh, 0.0], n, [1.0, 0.0]),
            Vertex::new([-hw, hh, 0.0], n, [0.0, 0.0]),
        ],
        vec![0, 1, 2, 0, 2, 3],
    ))
}

fn probe_refresh(mode: usize) -> RefreshPolicy {
    match mode {
        0 => RefreshPolicy::Once,
        1 => RefreshPolicy::Interval(4),
        _ => RefreshPolicy::EveryFrame,
    }
}

/// A chrome ball lit by a [`CubeCamera`] probe over a [`Reflector`] pool, watched by a second
/// camera whose [`RenderTarget`] is the picture on a monitor, beside a prop whose shadow lands
/// on a [`ShadowMaterial`] catcher over the bare backdrop.
#[derive(Clone, Debug)]
pub struct Reflections {
    scene: Scene,
    mirror: NodeId,
    catcher: NodeId,
    props: [NodeId; 4],
    probe: CubeCameraId,
    monitor: RenderTargetId,
    roughness: f32,
    reflectivity: f32,
    opacity: f32,
    probe_mode: usize,
    orbit: bool,
    phase: f32,
}

impl Default for Reflections {
    fn default() -> Self {
        Self::new()
    }
}

impl Reflections {
    /// Registry description of this scene.
    pub const INFO: FeatureInfo = FeatureInfo {
        id: "reflections",
        title: "Mirrors & Portals",
        summary: "Views drawn ahead of the main one. A planar mirror pool, a monitor showing a \
                  second camera of the same scene through a render target, a chrome ball lit \
                  by a cube-camera probe of its surroundings, and a shadow catcher that shows \
                  only the shadow cast on it.",
        background_hex: BACKGROUND_HEX,
        home: CameraPreset {
            focus: Vec3::new(0.6, 1.0, 0.0),
            yaw: 0.25,
            pitch: 0.3,
            distance: 13.5,
            fov_y: 0.56,
        },
    };

    /// Builds the scene with the props orbiting.
    pub fn new() -> Self {
        let mut scene = studio(BACKGROUND_HEX);

        // A matte stage with the mirror pool lying on it.
        scene.add(
            Mesh::new(
                BoxGeometry::new(8.4, 0.3, 7.4),
                StandardMaterial::from_hex(0x2a2e37).with_roughness(0.85),
            )
            .with_name("Stage")
            .with_xyz(0.0, -0.17, 0.0),
        );
        let mirror = scene.add_reflector(
            Reflector::new(6.4, 5.4)
                .with_name("Mirror pool")
                .with_color_hex(0xdfe8f2)
                .with_reflectivity(DEFAULT_REFLECTIVITY)
                .with_roughness(DEFAULT_ROUGHNESS),
        );

        let probe = scene.add_cube_camera(
            CubeCamera::new(BALL_CENTER)
                .with_resolution(128)
                .with_refresh(probe_refresh(DEFAULT_PROBE_MODE)),
        );
        scene.add(
            Mesh::new(
                SphereGeometry::new(BALL_RADIUS, 64),
                StandardMaterial::metal_hex(0xf2f4f7, 0.04),
            )
            .with_name("Chrome ball")
            .with_position(BALL_CENTER)
            .with_env_probe(probe),
        );

        let props = [
            (BoxGeometry::new(0.8, 0.8, 0.8), 0xe5484d),
            (TorusGeometry::new(0.42, 0.17, 20, 40), 0xf2c14e),
            (SphereGeometry::new(0.45, 32), 0x2bb6a3),
            (CylinderGeometry::new(0.3, 0.3, 1.0, 32), 0x8e6ff0),
        ]
        .map(|(geometry, hex)| {
            scene.add(Mesh::new(
                geometry,
                StandardMaterial::dielectric_hex(hex, 0.35).with_emissive(0.25),
            ))
        });

        // The monitor: a second camera of this scene, drawn into a render target.
        let aspect = 16.0 / 10.0;
        let monitor = scene.add_render_target(RenderTarget::new(
            480,
            300,
            PerspectiveCamera::new(0.75, aspect, 0.1, 60.0).look_at(MONITOR_EYE, BALL_CENTER),
        ));
        let facing = Quat::from_rotation_y(0.5);
        let at = Vec3::new(-3.3, 1.75, -2.9);
        scene.add(
            Mesh::new(
                BoxGeometry::new(2.6, 1.7, 0.12),
                StandardMaterial::from_hex(0x15171c).with_roughness(0.5),
            )
            .with_name("Monitor")
            .with_position(at)
            .with_rotation(facing),
        );
        scene.add(
            Mesh::new(
                screen_quad(2.4, 2.4 / aspect),
                StandardMaterial::from_hex(0xffffff)
                    .with_roughness(0.9)
                    .with_albedo_map(monitor.texture())
                    .with_emissive_map(monitor.texture())
                    .with_emissive(0.9),
            )
            .with_name("Monitor screen")
            // Just in front of the casing.
            .with_position(at + facing * Vec3::new(0.0, 0.0, 0.07))
            .with_rotation(facing),
        );
        scene.add(
            Mesh::new(
                CylinderGeometry::new(0.08, 0.08, 0.9, 16),
                StandardMaterial::from_hex(0x15171c),
            )
            .with_position(Vec3::new(at.x, 0.45, at.z)),
        );

        // The island has no floor of its own: its shadow lands on a catcher, over the backdrop.
        let catcher = scene.add(
            Mesh::shadow_catcher(
                PlaneGeometry::new(3.4, 3.4),
                ShadowMaterial::new().with_opacity(DEFAULT_OPACITY),
            )
            .with_name("Shadow catcher")
            .with_position(ISLAND),
        );
        scene.add(
            Mesh::new(
                ConeGeometry::new(0.6, 1.3, 40),
                StandardMaterial::dielectric_hex(0xff8a3d, 0.4),
            )
            .with_name("Island cone")
            .with_position(ISLAND + Vec3::new(0.0, 1.25, 0.0)),
        );

        let mut this = Self {
            scene,
            mirror,
            catcher,
            props,
            probe,
            monitor,
            roughness: DEFAULT_ROUGHNESS,
            reflectivity: DEFAULT_REFLECTIVITY,
            opacity: DEFAULT_OPACITY,
            probe_mode: DEFAULT_PROBE_MODE,
            orbit: true,
            phase: 0.0,
        };
        this.sync_props();
        this
    }

    /// Places the props on their orbit for the current phase.
    fn sync_props(&mut self) {
        let count = self.props.len() as f32;
        for (i, node) in self.props.into_iter().enumerate() {
            let angle = self.phase + TAU * i as f32 / count;
            let bob = 0.25 * (angle * 2.0).sin();
            let position = BALL_CENTER + Vec3::new(angle.cos(), 0.0, angle.sin()) * ORBIT_RADIUS
                - Vec3::Y * 0.35
                + Vec3::Y * bob;
            if let Some(transform) = self.scene.transform_mut(node) {
                *transform = Transform::from_translation(position)
                    .with_rotation(Quat::from_rotation_y(-angle) * Quat::from_rotation_x(angle));
            }
        }
    }

    fn sync_surfaces(&mut self) {
        if let Some(mirror) = self.scene.reflector_mut(self.mirror) {
            mirror.roughness = self.roughness;
            mirror.reflectivity = self.reflectivity;
        }
        if let Some(material) = self.scene.material_mut(self.catcher) {
            *material = ShadowMaterial::new().with_opacity(self.opacity).into();
        }
    }

    fn set_probe_mode(&mut self, mode: usize) {
        self.probe_mode = mode;
        if let Some(probe) = self.scene.cube_camera_mut(self.probe) {
            probe.refresh = probe_refresh(self.probe_mode);
            probe.request_refresh();
        }
    }
}

impl FeatureScene for Reflections {
    fn scene(&self) -> &Scene {
        &self.scene
    }

    fn step(&mut self, dt: f32) {
        if self.orbit && dt > 0.0 && dt.is_finite() {
            self.phase = (self.phase + dt * ORBIT_RATE).rem_euclid(TAU);
            self.sync_props();
        }
    }

    fn is_animating(&self) -> bool {
        self.orbit
    }

    fn controls(&self) -> Vec<Control> {
        let slider = |id, label, value, range: (f32, f32)| {
            Control::slider(id, label, value, range.0, range.1)
        };
        vec![
            slider(
                "mirror-roughness",
                "Mirror roughness",
                self.roughness,
                ROUGHNESS_RANGE,
            )
            .with_hint("Rougher mirrors read blurrier levels of the reflection"),
            slider(
                "mirror-reflectivity",
                "Mirror reflectivity",
                self.reflectivity,
                REFLECTIVITY_RANGE,
            ),
            slider(
                "shadow-opacity",
                "Shadow opacity",
                self.opacity,
                OPACITY_RANGE,
            )
            .with_hint("How dark the caught shadow is over the backdrop"),
            Control::choice("probe", "Reflection probe", PROBE_MODES, self.probe_mode)
                .with_hint("How often the chrome ball's surroundings are re-captured"),
            Control::toggle("orbit", "Orbit props", self.orbit)
                .with_hint("Off lets the viewport rest at 0% GPU"),
            Control::action("reset", "Reset"),
        ]
    }

    fn apply(&mut self, control: &str, input: ControlInput<'_>) {
        let clamp = |value: f32, range: (f32, f32)| value.clamp(range.0, range.1);
        match (control, input) {
            ("mirror-roughness", ControlInput::Slider(v)) if v.is_finite() => {
                self.roughness = clamp(v, ROUGHNESS_RANGE);
            }
            ("mirror-reflectivity", ControlInput::Slider(v)) if v.is_finite() => {
                self.reflectivity = clamp(v, REFLECTIVITY_RANGE);
            }
            ("shadow-opacity", ControlInput::Slider(v)) if v.is_finite() => {
                self.opacity = clamp(v, OPACITY_RANGE);
            }
            ("probe", ControlInput::Choice(mode)) if mode < PROBE_MODES.len() => {
                self.set_probe_mode(mode);
            }
            ("orbit", ControlInput::Toggle(on)) => self.orbit = on,
            ("reset", ControlInput::Action) => {
                *self = Self::new();
                return;
            }
            _ => return,
        }
        self.sync_surfaces();
    }

    fn readouts(&self) -> Vec<Readout> {
        let target = self.scene.render_target(self.monitor);
        let size = target.map_or_else(String::new, |t| format!("{} × {}", t.width, t.height));
        let faces = self
            .scene
            .cube_camera(self.probe)
            .map_or(0, |probe| probe.resolution);
        vec![
            Readout::new("Monitor target", size),
            Readout::new("Probe face", format!("{faces} px")),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn position(scene: &Reflections, node: NodeId) -> Vec3 {
        scene.scene.world_matrix(node).w_axis.truncate()
    }

    #[test]
    fn the_scene_holds_one_of_each_offscreen_view() {
        let scene = Reflections::new();
        assert_eq!(scene.scene.reflectors().len(), 1);
        assert_eq!(scene.scene.cube_cameras().count(), 1);
        assert_eq!(scene.scene.render_targets().count(), 1);
        let catchers = scene
            .scene
            .meshes()
            .iter()
            .filter(|mesh| mesh.material.shadow_catcher)
            .count();
        assert_eq!(catchers, 1);
        // The ball the probe lights is the one mesh bound to it.
        let probed: Vec<_> = scene
            .scene
            .meshes()
            .iter()
            .filter(|mesh| mesh.env_probe == Some(scene.probe))
            .collect();
        assert_eq!(probed.len(), 1);
    }

    #[test]
    fn props_orbit_clear_of_the_ball_and_stop_when_switched_off() {
        let mut scene = Reflections::new();
        let start = position(&scene, scene.props[0]);
        assert!(scene.is_animating());
        scene.step(0.5);
        let moved = position(&scene, scene.props[0]);
        assert!(moved.distance(start) > 0.3);
        for node in scene.props {
            let p = position(&scene, node);
            assert!(p.distance(BALL_CENTER) > BALL_RADIUS + 0.8);
            assert!(p.y > 0.5, "props stay above the mirror");
        }
        for dt in [f32::NAN, f32::INFINITY, -1.0] {
            scene.step(dt);
        }
        assert_eq!(position(&scene, scene.props[0]), moved);

        scene.apply("orbit", ControlInput::Toggle(false));
        assert!(!scene.is_animating(), "a still scene lets the host rest");
        scene.step(0.5);
        assert_eq!(position(&scene, scene.props[0]), moved);
    }

    #[test]
    fn controls_drive_the_mirror_the_catcher_and_the_probe() {
        let mut scene = Reflections::new();
        scene.apply("mirror-roughness", ControlInput::Slider(0.7));
        scene.apply("mirror-reflectivity", ControlInput::Slider(0.4));
        let mirror = &scene.scene.reflectors()[0];
        assert_eq!(mirror.roughness, 0.7);
        assert_eq!(mirror.reflectivity, 0.4);

        scene.apply("shadow-opacity", ControlInput::Slider(0.3));
        let catcher = scene
            .scene
            .meshes()
            .iter()
            .find(|mesh| mesh.node == scene.catcher)
            .map(|mesh| mesh.material)
            .expect("catcher");
        assert!(catcher.shadow_catcher);
        assert_eq!(catcher.opacity, 0.3);

        let before = scene
            .scene
            .cube_camera(scene.probe)
            .map(CubeCamera::revision);
        scene.apply("probe", ControlInput::Choice(0));
        let probe = *scene.scene.cube_camera(scene.probe).expect("probe");
        assert_eq!(probe.refresh, RefreshPolicy::Once);
        assert_ne!(Some(probe.revision()), before, "a new mode re-captures");
        scene.apply("probe", ControlInput::Choice(99));
        let probe = scene.scene.cube_camera(scene.probe).expect("probe");
        assert_eq!(
            probe.refresh,
            RefreshPolicy::Once,
            "an unknown mode is ignored"
        );
        scene.apply("probe", ControlInput::Choice(2));
        let probe = scene.scene.cube_camera(scene.probe).expect("probe");
        assert_eq!(probe.refresh, RefreshPolicy::EveryFrame);

        scene.apply("reset", ControlInput::Action);
        assert_eq!(scene.controls(), Reflections::new().controls());
    }
}
