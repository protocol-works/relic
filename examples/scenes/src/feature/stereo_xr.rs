//! Feature scene `stereo-xr`: stereoscopic off-axis XR cameras, live IPD and temporal frustum
//! asymmetry controls, 6-DoF hand controller aim rays, and single-pass shared-shadow stereo views.

use relic_core::glam::{Quat, Vec3};
use relic_core::{
    BoxGeometry, Camera, CylinderGeometry, Fog, Mesh, NodeId, PointLight, Scene, SphereGeometry,
    StandardMaterial, Texture2D, TorusGeometry, Transform, XrPose, XrStereoViews,
};
use relic_physics::SpringCamera;

use super::{
    AntiAliasing, Control, ControlInput, FeatureInfo, FeatureScene, FeatureStereo,
    FeatureStereoMode, Gesture, HostSetup, Readout, stage,
};
use crate::perf::CameraPreset;

const BACKGROUND_HEX: u32 = 0x090c14;
const DEFAULT_IPD_MM: f32 = 64.0;
const MIN_IPD_MM: f32 = 0.0;
const MAX_IPD_MM: f32 = 100.0;
const DEFAULT_FOV_ASYMMETRY: f32 = 0.0;
const MIN_FOV_ASYMMETRY: f32 = -0.35;
const MAX_FOV_ASYMMETRY: f32 = 0.35;
const XR_NEAR: f32 = 0.08;
const XR_FAR: f32 = 90.0;
const ORBIT_SENSITIVITY: f32 = 0.0062;
const REST_EPS: f32 = 1.0e-4;

const VIEW_MODES: [&str; 4] = ["Side-by-Side", "Red-Cyan Anaglyph", "Left Eye", "Right Eye"];

impl FeatureStereoMode {
    const ALL: [Self; 4] = [
        Self::SideBySide,
        Self::RedCyanAnaglyph,
        Self::LeftEye,
        Self::RightEye,
    ];

    const fn index(self) -> usize {
        match self {
            Self::SideBySide => 0,
            Self::RedCyanAnaglyph => 1,
            Self::LeftEye => 2,
            Self::RightEye => 3,
        }
    }

    const fn label(self) -> &'static str {
        VIEW_MODES[self.index()]
    }

    fn eye_aspect(self, viewport_aspect: f32) -> f32 {
        let a = if viewport_aspect.is_finite() {
            viewport_aspect.max(1.0e-4)
        } else {
            1.0
        };
        match self {
            Self::SideBySide => (a * 0.5).max(1.0e-4),
            Self::RedCyanAnaglyph | Self::LeftEye | Self::RightEye => a,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct AnimatedNodes {
    outer_ring: NodeId,
    mid_ring: NodeId,
    inner_ring: NodeId,
    orbit_satellites: NodeId,
    left_hand: NodeId,
    right_hand: NodeId,
    left_reticle: NodeId,
    right_reticle: NodeId,
}

/// Depth-layered stereoscopic XR calibration chamber with foreground 6-DoF hand controllers, a
/// midground 3-axis gyroscopic astrolabe, and receding architectural depth arches.
#[derive(Clone, Debug)]
pub struct StereoXr {
    scene: Scene,
    nodes: AnimatedNodes,
    home: CameraPreset,
    rig: SpringCamera,
    mode: FeatureStereoMode,
    ipd_mm: f32,
    fov_asymmetry: f32,
    animate: bool,
    time: f32,
}

impl Default for StereoXr {
    fn default() -> Self {
        Self::new()
    }
}

fn make_rig(preset: CameraPreset) -> SpringCamera {
    let mut rig = SpringCamera::new(preset.focus, preset.yaw, preset.pitch, preset.distance)
        .with_fov_y(preset.fov_y)
        .with_distance_limits(1.6, 18.0);
    rig.snap_to(preset.focus, preset.yaw, preset.pitch, preset.distance);
    rig
}

fn rig_settled(rig: &SpringCamera) -> bool {
    rig.yaw.is_settled(REST_EPS)
        && rig.pitch.is_settled(REST_EPS)
        && rig.distance.is_settled(REST_EPS)
        && rig.focus.is_settled(REST_EPS)
}

fn build_hand_controller(scene: &mut Scene, name: &str, base_pos: Vec3, accent_hex: u32) -> NodeId {
    let root = scene.add_group(name, Transform::from_translation(base_pos));
    let body_mat = StandardMaterial::obsidian().with_roughness(0.32);
    let chrome = StandardMaterial::chrome().with_roughness(0.18);
    let accent = StandardMaterial::emissive_hex(accent_hex, 2.6);
    let beam = StandardMaterial::emissive_hex(accent_hex, 1.9);

    scene.add_mesh_to(
        root,
        Mesh::new(CylinderGeometry::new(0.024, 0.032, 0.17, 20), body_mat)
            .with_xyz(0.0, -0.04, 0.04)
            .with_rotation(Quat::from_rotation_x(0.85)),
    );
    scene.add_mesh_to(
        root,
        Mesh::new(TorusGeometry::new(0.072, 0.011, 14, 36), chrome)
            .with_xyz(0.0, 0.03, -0.02)
            .with_rotation(Quat::from_rotation_x(0.45)),
    );
    scene.add_mesh_to(
        root,
        Mesh::new(TorusGeometry::new(0.072, 0.0045, 10, 32), accent)
            .with_xyz(0.0, 0.034, -0.024)
            .with_rotation(Quat::from_rotation_x(0.45)),
    );
    scene.add_mesh_to(
        root,
        Mesh::new(CylinderGeometry::uniform(0.0045, 1.42, 12), beam)
            .with_xyz(0.0, 0.01, -0.78)
            .with_rotation(Quat::from_rotation_x(std::f32::consts::FRAC_PI_2)),
    );
    root
}

fn build_stage() -> (Scene, AnimatedNodes) {
    let mut scene = stage::studio(BACKGROUND_HEX).with_fog(Fog::new(BACKGROUND_HEX, 16.0, 40.0));

    // Accent lights on left (cyan) and right (amber) plus a warm astrolabe core light so stereo
    // specular highlights and off-axis clustered light culling are richly exercised.
    scene.add_point_light(PointLight::new(
        Vec3::new(-2.5, 2.2, 1.6),
        0x38bdf8,
        3.4,
        10.0,
    ));
    scene.add_point_light(PointLight::new(
        Vec3::new(2.5, 2.4, -1.1),
        0xffa940,
        3.8,
        10.5,
    ));
    scene.add_point_light(PointLight::new(
        Vec3::new(0.0, 1.62, 0.15),
        0xffcf6e,
        2.2,
        5.5,
    ));

    // High-contrast gridded calibration floor + receding depth-gauge rails.
    let checker = scene.add_texture(Texture2D::checkerboard(64, 2, 0x28303f, 0x161b24));
    scene.add(
        Mesh::new(
            BoxGeometry::new(30.0, 0.2, 30.0),
            StandardMaterial::from_hex(0xffffff)
                .with_roughness(0.76)
                .with_metallic(0.08)
                .with_map(checker)
                .with_uv_scale(10.0, 10.0),
        )
        .with_name("Calibration Floor")
        .with_xyz(0.0, -0.1, -1.0),
    );

    let rail_slate = StandardMaterial::from_hex(0x202736)
        .with_metallic(0.45)
        .with_roughness(0.35);
    for (side, accent_hex) in [(-1.0_f32, 0x38bdf8_u32), (1.0_f32, 0xfbbf24_u32)] {
        let x = side * 1.52;
        scene.add(
            Mesh::new(BoxGeometry::new(0.10, 0.025, 10.0), rail_slate).with_xyz(x, 0.012, -1.4),
        );
        let tick_mat = StandardMaterial::emissive_hex(accent_hex, 1.7);
        for step in 0..8 {
            let z = 2.6 - step as f32 * 1.15;
            scene
                .add(Mesh::new(BoxGeometry::new(0.24, 0.03, 0.05), tick_mat).with_xyz(x, 0.018, z));
        }
    }

    // Foreground near-field depth markers (z = +1.85) for strong positive stereo parallax.
    let slate = StandardMaterial::from_hex(0x343c4e)
        .with_metallic(0.25)
        .with_roughness(0.45);
    for (side, orb_mat, ring_hex) in [
        (-1.0_f32, StandardMaterial::chrome(), 0x38bdf8_u32),
        (1.0_f32, StandardMaterial::gold(), 0xfbbf24_u32),
    ] {
        let x = side * 1.18;
        scene.add(
            Mesh::new(CylinderGeometry::new(0.13, 0.17, 0.92, 24), slate).with_xyz(x, 0.46, 1.85),
        );
        scene.add(Mesh::new(SphereGeometry::new(0.19, 32), orb_mat).with_xyz(x, 1.16, 1.85));
        scene.add(
            Mesh::new(
                TorusGeometry::new(0.26, 0.014, 12, 36),
                StandardMaterial::emissive_hex(ring_hex, 2.0),
            )
            .with_xyz(x, 1.16, 1.85)
            .with_rotation(Quat::from_rotation_y(side * 0.45)),
        );
    }

    // Foreground simulated 6-DoF XR hand controllers + aim reticles.
    let left_hand = build_hand_controller(
        &mut scene,
        "Left XR Controller",
        Vec3::new(-0.56, 1.06, 2.25),
        0x38d6ff,
    );
    let right_hand = build_hand_controller(
        &mut scene,
        "Right XR Controller",
        Vec3::new(0.56, 1.06, 2.25),
        0xffbf3c,
    );
    let left_reticle = scene.add(
        Mesh::new(
            TorusGeometry::new(0.14, 0.011, 12, 36),
            StandardMaterial::emissive_hex(0x38d6ff, 2.4),
        )
        .with_name("Left Aim Reticle")
        .with_xyz(-0.28, 1.38, 0.85),
    );
    let right_reticle = scene.add(
        Mesh::new(
            TorusGeometry::new(0.14, 0.011, 12, 36),
            StandardMaterial::emissive_hex(0xffbf3c, 2.4),
        )
        .with_name("Right Aim Reticle")
        .with_xyz(0.28, 1.38, 0.85),
    );

    // Midground focal centerpiece (z = 0.0): stepped obsidian pedestal + 3-axis astrolabe.
    let obsidian = StandardMaterial::obsidian().with_roughness(0.24);
    let gold = StandardMaterial::gold();
    let copper = StandardMaterial::copper();
    let chrome = StandardMaterial::chrome();
    scene.add(
        Mesh::new(CylinderGeometry::new(1.02, 1.16, 0.18, 40), obsidian).with_xyz(0.0, 0.09, 0.0),
    );
    scene.add(
        Mesh::new(TorusGeometry::new(1.03, 0.026, 14, 48), gold)
            .with_xyz(0.0, 0.18, 0.0)
            .with_rotation(Quat::from_rotation_x(std::f32::consts::FRAC_PI_2)),
    );
    scene.add(
        Mesh::new(CylinderGeometry::new(0.42, 0.54, 0.44, 32), slate).with_xyz(0.0, 0.40, 0.0),
    );

    let center = Vec3::new(0.0, 1.62, 0.0);
    let outer_ring = scene.add(
        Mesh::new(TorusGeometry::new(0.98, 0.046, 18, 64), gold)
            .with_name("Astrolabe Outer Ring")
            .with_position(center),
    );
    let mid_ring = scene.add(
        Mesh::new(TorusGeometry::new(0.73, 0.038, 16, 56), copper)
            .with_name("Astrolabe Mid Ring")
            .with_position(center),
    );
    let inner_ring = scene.add(
        Mesh::new(TorusGeometry::new(0.49, 0.032, 16, 48), chrome)
            .with_name("Astrolabe Inner Ring")
            .with_position(center),
    );
    scene.add(
        Mesh::new(
            SphereGeometry::new(0.23, 36),
            StandardMaterial::emissive_hex(0xffc857, 2.4),
        )
        .with_name("Astrolabe Core")
        .with_position(center),
    );

    let orbit_satellites =
        scene.add_group("Astrolabe Satellites", Transform::from_translation(center));
    for (pos, mat) in [
        (Vec3::new(1.24, 0.12, 0.0), chrome),
        (Vec3::new(-1.24, -0.12, 0.0), gold),
        (Vec3::new(0.0, 0.18, 1.24), copper),
    ] {
        scene.add_mesh_to(
            orbit_satellites,
            Mesh::new(SphereGeometry::new(0.10, 24), mat).with_position(pos),
        );
    }

    // Background depth-reference arches & colonnade (z = -2.7 .. -6.1) for negative parallax.
    let arch_stone = StandardMaterial::from_hex(0x465066).with_roughness(0.62);
    for (idx, (z, half_w, height, accent_hex)) in [
        (-2.7_f32, 2.05_f32, 3.05_f32, 0x38bdf8_u32),
        (-4.4_f32, 2.55_f32, 3.45_f32, 0xffbf3c_u32),
        (-6.1_f32, 3.05_f32, 3.85_f32, 0x38bdf8_u32),
    ]
    .into_iter()
    .enumerate()
    {
        for side in [-1.0_f32, 1.0_f32] {
            scene.add(
                Mesh::new(BoxGeometry::new(0.36, height, 0.36), arch_stone).with_xyz(
                    side * half_w,
                    height * 0.5,
                    z,
                ),
            );
        }
        scene.add(
            Mesh::new(
                BoxGeometry::new(half_w * 2.0 + 0.56, 0.30, 0.42),
                arch_stone,
            )
            .with_xyz(0.0, height + 0.15, z),
        );
        scene.add(
            Mesh::new(
                BoxGeometry::new(half_w * 1.85, 0.055, 0.46),
                StandardMaterial::emissive_hex(accent_hex, 1.5 - idx as f32 * 0.25),
            )
            .with_xyz(0.0, height - 0.03, z),
        );
    }

    let nodes = AnimatedNodes {
        outer_ring,
        mid_ring,
        inner_ring,
        orbit_satellites,
        left_hand,
        right_hand,
        left_reticle,
        right_reticle,
    };
    (scene, nodes)
}

impl StereoXr {
    /// Registry description of this scene.
    pub const INFO: FeatureInfo = FeatureInfo {
        id: "stereo-xr",
        title: "Stereo & XR",
        summary: "Off-axis asymmetric OpenXR stereo frusta with single-pass shared shadows and \
                  lighting across both eyes. Adjust interpupillary distance (IPD), temporal \
                  frustum asymmetry, and Side-by-Side or Dubois Red-Cyan Anaglyph presentation.",
        background_hex: BACKGROUND_HEX,
        home: CameraPreset {
            focus: Vec3::new(0.0, 1.42, 0.0),
            yaw: 0.14,
            pitch: 0.14,
            distance: 5.6,
            fov_y: 0.72,
        },
    };

    /// Builds the stereoscopic XR calibration stage in its default `64 mm` Side-by-Side state.
    pub fn new() -> Self {
        let (scene, nodes) = build_stage();
        let home = Self::INFO.home;
        let mut this = Self {
            scene,
            nodes,
            home,
            rig: make_rig(home),
            mode: FeatureStereoMode::SideBySide,
            ipd_mm: DEFAULT_IPD_MM,
            fov_asymmetry: DEFAULT_FOV_ASYMMETRY,
            animate: true,
            time: 0.0,
        };
        this.sync_pose(0.0);
        this
    }

    /// Computes the current 6-DoF headset [`XrPose`] and asymmetric off-axis [`XrStereoViews`]
    /// converged on the focal target plane (plus user `fov_asymmetry`) for `aspect`.
    pub fn stereo_views(&self, aspect: f32) -> XrStereoViews {
        let eye_aspect = self.mode.eye_aspect(aspect);
        let center_cam = self.rig.camera(eye_aspect);
        let head_pose = XrPose::look_at(center_cam.eye, center_cam.target, Vec3::Y);
        let ipd_m = self.ipd_mm * 0.001;
        let focus_dist = (center_cam.eye - center_cam.target).length().max(0.25);
        let half_tan_x = ((self.rig.fov_y * 0.5).tan() * eye_aspect).max(1.0e-4);
        let convergence_asymmetry = -(ipd_m * 0.5) / (focus_dist * half_tan_x);
        XrStereoViews::from_head_pose_asymmetric(
            head_pose,
            ipd_m,
            self.rig.fov_y,
            eye_aspect,
            convergence_asymmetry + self.fov_asymmetry,
        )
        .with_clip_planes(XR_NEAR, XR_FAR)
    }

    fn sync_pose(&mut self, t: f32) {
        let outer_q = Quat::from_rotation_y(0.35 + t * 0.55) * Quat::from_rotation_z(0.22);
        let mid_q = Quat::from_rotation_x(0.65 + t * 0.82) * Quat::from_rotation_y(-t * 0.42);
        let inner_q =
            Quat::from_rotation_z(0.4 + t * 1.15) * Quat::from_rotation_x(-0.5 + t * 0.65);
        let sat_q = Quat::from_rotation_y(-t * 0.72) * Quat::from_rotation_z(0.18);

        for (node, rot) in [
            (self.nodes.outer_ring, outer_q),
            (self.nodes.mid_ring, mid_q),
            (self.nodes.inner_ring, inner_q),
            (self.nodes.orbit_satellites, sat_q),
        ] {
            if let Some(tf) = self.scene.transform_mut(node) {
                tf.rotation = rot;
            }
        }

        // Subtle deterministic 6-DoF hand controller sway aimed toward the astrolabe reticles.
        let left_bob = (t * 1.5).sin() * 0.035;
        let right_bob = (t * 1.5 + 1.2).sin() * 0.035;
        let left_pos = Vec3::new(-0.56, 1.06 + left_bob, 2.25);
        let right_pos = Vec3::new(0.56, 1.06 + right_bob, 2.25);
        let left_target = Vec3::new(-0.26, 1.42 + left_bob * 1.6, 0.85);
        let right_target = Vec3::new(0.26, 1.42 + right_bob * 1.6, 0.85);

        let left_aim = XrPose::look_at(left_pos, left_target, Vec3::Y);
        let right_aim = XrPose::look_at(right_pos, right_target, Vec3::Y);
        for (node, pos, rot) in [
            (
                self.nodes.left_hand,
                left_aim.position,
                left_aim.orientation,
            ),
            (
                self.nodes.right_hand,
                right_aim.position,
                right_aim.orientation,
            ),
            (
                self.nodes.left_reticle,
                left_target,
                Quat::from_rotation_z(t * 1.1),
            ),
            (
                self.nodes.right_reticle,
                right_target,
                Quat::from_rotation_z(-t * 1.1),
            ),
        ] {
            if let Some(tf) = self.scene.transform_mut(node) {
                tf.position = pos;
                tf.rotation = rot;
            }
        }
    }
}

impl FeatureScene for StereoXr {
    fn scene(&self) -> &Scene {
        &self.scene
    }

    fn configure(&mut self, _host: &HostSetup<'_>) {
        // Keep the stage centered in each eye's frustum so Side-by-Side halves and full-viewport
        // Dubois anaglyph remain symmetrically balanced around the central focal plane.
        self.home = Self::INFO.home;
        self.rig = make_rig(self.home);
    }

    fn step(&mut self, dt: f32) {
        if !(dt.is_finite() && dt > 0.0) {
            return;
        }
        self.rig.step(dt);
        if self.animate {
            self.time += dt;
            self.sync_pose(self.time);
        }
    }

    fn is_animating(&self) -> bool {
        self.animate || !rig_settled(&self.rig)
    }

    fn camera(&self, aspect: f32) -> Option<Camera> {
        let views = self.stereo_views(aspect);
        Some(match self.mode {
            FeatureStereoMode::LeftEye => views.left_camera(),
            FeatureStereoMode::RightEye => views.right_camera(),
            FeatureStereoMode::SideBySide | FeatureStereoMode::RedCyanAnaglyph => {
                views.center_camera()
            }
        })
    }

    fn stereo(&self, aspect: f32) -> Option<FeatureStereo> {
        Some(FeatureStereo {
            views: self.stereo_views(aspect),
            mode: self.mode,
        })
    }

    fn anti_aliasing(&self) -> Option<AntiAliasing> {
        Some(AntiAliasing::Fxaa)
    }

    fn gesture(&mut self, gesture: Gesture) -> bool {
        match gesture {
            Gesture::Orbit { dx, dy } => {
                self.rig
                    .orbit_by(-dx * ORBIT_SENSITIVITY, dy * ORBIT_SENSITIVITY);
                true
            }
            Gesture::Pan {
                dx,
                dy,
                viewport_height,
            } => {
                self.rig.pan_pixels(dx, dy, viewport_height.max(1.0));
                true
            }
            Gesture::Zoom { factor } => {
                self.rig.zoom_by(factor);
                true
            }
            Gesture::Home => {
                self.rig.fly_to(
                    self.home.focus,
                    self.home.yaw,
                    self.home.pitch,
                    self.home.distance,
                );
                false
            }
        }
    }

    fn controls(&self) -> Vec<Control> {
        vec![
            Control::choice("view-mode", "View mode", &VIEW_MODES, self.mode.index())
                .with_hint("Stereo composite or individual off-axis eye"),
            Control::slider("ipd-mm", "IPD (mm)", self.ipd_mm, MIN_IPD_MM, MAX_IPD_MM),
            Control::slider(
                "fov-asymmetry",
                "FOV asymmetry",
                self.fov_asymmetry,
                MIN_FOV_ASYMMETRY,
                MAX_FOV_ASYMMETRY,
            ),
            Control::toggle("animate", "Animate gyroscope & hands", self.animate)
                .with_hint("Rotate astrolabe rings and 6-DoF hand aim rays"),
        ]
    }

    fn apply(&mut self, control: &str, input: ControlInput<'_>) {
        match (control, input) {
            ("view-mode", ControlInput::Choice(index)) => {
                if let Some(&mode) = FeatureStereoMode::ALL.get(index) {
                    self.mode = mode;
                }
            }
            ("ipd-mm", ControlInput::Slider(v)) if v.is_finite() => {
                self.ipd_mm = v.clamp(MIN_IPD_MM, MAX_IPD_MM);
            }
            ("fov-asymmetry", ControlInput::Slider(v)) if v.is_finite() => {
                self.fov_asymmetry = v.clamp(MIN_FOV_ASYMMETRY, MAX_FOV_ASYMMETRY);
            }
            ("animate", ControlInput::Toggle(on)) => {
                self.animate = on;
            }
            _ => {}
        }
    }

    fn readouts(&self) -> Vec<Readout> {
        let views = self.stereo_views(16.0 / 9.0);
        let left_fov = views.left.fov;
        let right_fov = views.right.fov;
        vec![
            Readout::new("Mode", self.mode.label()),
            Readout::new("IPD", format!("{:.1} mm", self.ipd_mm)),
            Readout::new(
                "Left FOV",
                format!(
                    "{:.0}° .. +{:.0}°",
                    left_fov.angle_left.to_degrees(),
                    left_fov.angle_right.to_degrees()
                ),
            ),
            Readout::new(
                "Right FOV",
                format!(
                    "{:.0}° .. +{:.0}°",
                    right_fov.angle_left.to_degrees(),
                    right_fov.angle_right.to_degrees()
                ),
            ),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ipd_asymmetry_and_view_modes_produce_distinct_off_axis_eye_cameras() {
        let mut scene = StereoXr::new();
        let sbs = scene.stereo(16.0 / 9.0).expect("stereo config");
        assert_eq!(sbs.mode, FeatureStereoMode::SideBySide);
        assert!((sbs.views.ipd_meters() - 0.064).abs() < 1.0e-5);

        // Off-axis zero-parallax convergence makes both eyes asymmetric even at fov_asymmetry = 0;
        // positive temporal fov_asymmetry widens outer temporal frustum angles on each eye.
        assert!((sbs.views.left.fov.angle_left + sbs.views.left.fov.angle_right).abs() > 1.0e-4);
        scene.apply("fov-asymmetry", ControlInput::Slider(0.18));
        let canted = scene.stereo(16.0 / 9.0).expect("canted stereo config");
        assert!(canted.views.left.fov.angle_left.abs() > canted.views.left.fov.angle_right.abs());
        assert!(canted.views.right.fov.angle_right.abs() > canted.views.right.fov.angle_left.abs());

        // Switching to LeftEye vs RightEye exposes asymmetric off-axis cameras separated by IPD.
        scene.apply("ipd-mm", ControlInput::Slider(80.0));
        scene.apply("view-mode", ControlInput::Choice(2));
        let left_cam = scene.camera(16.0 / 9.0).expect("left eye camera");
        scene.apply("view-mode", ControlInput::Choice(3));
        let right_cam = scene.camera(16.0 / 9.0).expect("right eye camera");
        assert!(((right_cam.eye - left_cam.eye).length() - 0.080).abs() < 1.0e-4);

        // Disabling animation lets the scene rest once the camera spring settles.
        scene.apply("animate", ControlInput::Toggle(false));
        assert!(!scene.is_animating());
    }
}
