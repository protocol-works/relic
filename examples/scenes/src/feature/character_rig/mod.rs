//! Feature scene `character-rig`: stylized multi-material Astral Wayfarer walking across a
//! stepped twilight courtyard dais while tracking an orbiting golden astrolabe wisp, showcasing
//! `relic-anim` (`BlendSpace1D`, Bollo/Holden `Inertializer`, `MotionDatabase` matching, analytic
//! Two-Bone Foot IK, distributed Look-At IK, swing-twist forearm bones, and deterministic
//! `SpringBoneChain` velvet cloak) alongside GPU Dual-Quaternion Skinning
//! (`SkinningMode::DualQuaternion` vs `LinearBlend`).

#[cfg(feature = "anim")]
mod anim;
mod mesh;
mod stage;

use std::f32::consts::FRAC_PI_2;

use relic_core::glam::{EulerRot, Mat4, Quat, Vec3};
use relic_core::{
    AmbientLight, AtmosphereConfig, DirectionalLight, Fog, HemisphereLight, Mesh, NodeId,
    PointLight, Scene, Skeleton, SkinnedMesh, SkinningMode, SphereGeometry, StandardMaterial,
    TorusGeometry, Transform,
};

use super::{
    AntiAliasing, Control, ControlInput, FeatureInfo, FeatureScene, FeatureSsao,
    FeatureToneMapping, Readout,
};
use crate::perf::CameraPreset;

#[cfg(feature = "anim")]
use anim::{AnimRuntime, StepParams};
#[cfg(feature = "anim")]
use stage::{stage_height, stage_normal};

const BACKGROUND_HEX: u32 = 0x161e2e;
const SPEED_RANGE: (f32, f32) = (0.0, 3.8);
const WIND_RANGE: (f32, f32) = (0.0, 1.5);
const DEFAULT_SPEED: f32 = 1.65;
const DEFAULT_WIND: f32 = 0.55;

/// Vertical distance from ankle bone (`B_L_FOOT` / `B_R_FOOT`) down to the flat boot sole.
pub(super) const ANKLE_HEIGHT: f32 = 0.09;

// Bone indices in topological order (`parent < child`).
pub(super) const B_HIPS: usize = 0;
pub(super) const B_SPINE: usize = 1;
pub(super) const B_CHEST: usize = 2;
pub(super) const B_NECK: usize = 3;
pub(super) const B_HEAD: usize = 4;
pub(super) const B_L_THIGH: usize = 5;
pub(super) const B_L_CALF: usize = 6;
pub(super) const B_L_FOOT: usize = 7;
pub(super) const B_R_THIGH: usize = 8;
pub(super) const B_R_CALF: usize = 9;
pub(super) const B_R_FOOT: usize = 10;
pub(super) const B_L_UPPER_ARM: usize = 11;
pub(super) const B_L_FOREARM: usize = 12;
pub(super) const B_L_TWIST: usize = 13;
pub(super) const B_L_HAND: usize = 14;
pub(super) const B_R_UPPER_ARM: usize = 15;
pub(super) const B_R_FOREARM: usize = 16;
pub(super) const B_R_TWIST: usize = 17;
pub(super) const B_R_HAND: usize = 18;
pub(super) const B_CAPE_0: usize = 19;
pub(super) const B_CAPE_1: usize = 20;
pub(super) const B_CAPE_2: usize = 21;
pub(super) const B_CAPE_3: usize = 22;
pub(super) const B_CAPE_4: usize = 23;
pub(super) const BONE_COUNT: usize = 24;

pub(super) const BONE_SPECS: [(&str, Option<usize>, [f32; 3]); BONE_COUNT] = [
    ("hips", None, [0.0, 0.98, 0.0]),
    ("spine", Some(B_HIPS), [0.0, 0.16, 0.0]),
    ("chest", Some(B_SPINE), [0.0, 0.22, 0.0]),
    ("neck", Some(B_CHEST), [0.0, 0.18, 0.0]),
    ("head", Some(B_NECK), [0.0, 0.09, 0.01]),
    ("l_thigh", Some(B_HIPS), [-0.105, -0.04, 0.0]),
    ("l_calf", Some(B_L_THIGH), [0.0, -0.43, 0.018]),
    ("l_foot", Some(B_L_CALF), [0.0, -0.42, -0.018]),
    ("r_thigh", Some(B_HIPS), [0.105, -0.04, 0.0]),
    ("r_calf", Some(B_R_THIGH), [0.0, -0.43, 0.018]),
    ("r_foot", Some(B_R_CALF), [0.0, -0.42, -0.018]),
    ("l_upper_arm", Some(B_CHEST), [-0.205, 0.12, -0.01]),
    ("l_forearm", Some(B_L_UPPER_ARM), [0.0, -0.26, -0.015]),
    ("l_twist", Some(B_L_FOREARM), [0.0, -0.13, 0.008]),
    ("l_hand", Some(B_L_TWIST), [0.0, -0.12, 0.007]),
    ("r_upper_arm", Some(B_CHEST), [0.205, 0.12, -0.01]),
    ("r_forearm", Some(B_R_UPPER_ARM), [0.0, -0.26, -0.015]),
    ("r_twist", Some(B_R_FOREARM), [0.0, -0.13, 0.008]),
    ("r_hand", Some(B_R_TWIST), [0.0, -0.12, 0.007]),
    ("cape_0", Some(B_CHEST), [0.0, 0.14, -0.135]),
    ("cape_1", Some(B_CAPE_0), [0.0, -0.24, -0.045]),
    ("cape_2", Some(B_CAPE_1), [0.0, -0.25, -0.045]),
    ("cape_3", Some(B_CAPE_2), [0.0, -0.25, -0.040]),
    ("cape_4", Some(B_CAPE_3), [0.0, -0.24, -0.035]),
];

/// Bind-pose world position of every bone in [`BONE_SPECS`].
pub(super) fn bind_world_positions() -> [Vec3; BONE_COUNT] {
    let mut pos = [Vec3::ZERO; BONE_COUNT];
    for i in 0..BONE_COUNT {
        let (_, parent, offset) = BONE_SPECS[i];
        let local = Vec3::from_array(offset);
        pos[i] = match parent {
            Some(p) => pos[p] + local,
            None => local,
        };
    }
    pos
}

/// Interactive Wave 13 showcase for `relic-anim` + GPU Dual-Quaternion Skinning (`DQS`).
pub struct CharacterRig {
    scene: Scene,
    skeleton: Skeleton,
    skinned_nodes: Vec<NodeId>,
    orb_node: NodeId,
    orb_ring_a: NodeId,
    orb_ring_b: NodeId,
    orb_light: usize,
    #[cfg(feature = "anim")]
    anim: Option<AnimRuntime>,
    dqs: bool,
    foot_ik: bool,
    motion_match: bool,
    speed: f32,
    wind: f32,
    animate: bool,
    time: f32,
}

impl CharacterRig {
    /// Static registry metadata for `"character-rig"`.
    pub const INFO: FeatureInfo = FeatureInfo {
        id: "character-rig",
        title: "Character Rig",
        summary: "relic-anim IK, inertialization, spring cape & GPU Dual-Quaternion Skinning",
        background_hex: BACKGROUND_HEX,
        home: CameraPreset {
            focus: Vec3::new(0.0, 0.96, 0.0),
            distance: 3.30,
            yaw: 0.50,
            pitch: 0.18,
            fov_y: 41.0_f32.to_radians(),
        },
    };

    /// Builds the stylized multi-material character, twilight courtyard stage, astrolabe wisp,
    /// and animation runtime.
    pub fn new() -> Self {
        let twilight_sky = AtmosphereConfig::golden_hour()
            .with_turbidity(3.8)
            .with_rayleigh(1.85)
            .with_mie_coefficient(0.008)
            .with_ground_albedo_hex(0x22293a)
            .with_exposure(0.42);

        let mut scene = Scene::new()
            .with_background(BACKGROUND_HEX)
            .with_atmosphere(twilight_sky)
            .with_fog(Fog::new(0x1b2436, 13.0, 38.0))
            .with_ambient_light(AmbientLight::new(0x273148, 0.30))
            .with_hemisphere_light(HemisphereLight::new(0x8cb4ec, 0x2c221c, 0.42))
            .with_directional_light(
                DirectionalLight::new(Vec3::new(-0.56, 0.66, 0.50).normalize(), 2.35)
                    .with_color_hex(0xffe8c8)
                    .with_cast_shadow(true),
            );
        scene.studio_fill_intensity = 0.16;

        // Cool sapphire rim light from back-left to ignite the crimson velvet cloak & indigo folds.
        scene.add_point_light(PointLight::new(
            Vec3::new(-2.6, 2.35, -2.0),
            0x6eaaff,
            8.5,
            10.5,
        ));
        // Warm amber courtyard rim/fill from back-right catching the burnished gold armor & arch.
        scene.add_point_light(PointLight::new(
            Vec3::new(2.5, 2.05, -2.3),
            0xffb468,
            6.0,
            10.5,
        ));

        stage::build_courtyard_stage(&mut scene);

        // Build 24-bone scene hierarchy & bind matrices.
        let mut joints = Vec::with_capacity(BONE_COUNT);
        for &(name, parent, offset) in &BONE_SPECS {
            let tf = Transform::from_xyz(offset[0], offset[1], offset[2]);
            let nid = match parent {
                Some(p) => scene.add_group_to(joints[p], name, tf),
                None => scene.add_group(name, tf),
            };
            joints.push(nid);
        }
        let bind_pos = bind_world_positions();
        let inv_binds: Vec<Mat4> = bind_pos
            .iter()
            .map(|&p| Mat4::from_translation(-p))
            .collect();
        let skeleton = Skeleton::new(joints, inv_binds);

        // Assemble the 5 multi-material skinned sub-meshes sharing `skeleton`.
        let submeshes = mesh::build_character_submeshes(&mut scene, &bind_pos);
        let mut skinned_nodes = Vec::with_capacity(submeshes.len());
        for sub in submeshes {
            let node = scene.add_skinned_mesh(
                SkinnedMesh::new(
                    sub.data,
                    sub.joints,
                    sub.weights,
                    skeleton.clone(),
                    sub.material,
                )
                .with_name(sub.name)
                .with_skinning_mode(SkinningMode::DualQuaternion),
            );
            skinned_nodes.push(node);
        }

        // Sleek orbiting golden astrolabe wisp (`radius ~0.072`) for Look-At IK tracking.
        let orb_start = Self::orb_position(0.0);
        let orb_node = scene.add_group("look-at-wisp", Transform::from_translation(orb_start));
        scene.add_mesh_to(
            orb_node,
            Mesh::new(
                SphereGeometry::new(0.042, 20),
                StandardMaterial::from_hex(0xffcc66)
                    .with_emissive(2.6)
                    .with_roughness(0.15),
            )
            .with_name("wisp-core"),
        );
        let wisp_brass = StandardMaterial::metal_hex(0xf0c268, 0.22).with_emissive(0.35);
        let orb_ring_a = scene.add_mesh_to(
            orb_node,
            Mesh::new(TorusGeometry::new(0.072, 0.006, 10, 28), wisp_brass)
                .with_name("wisp-ring-a"),
        );
        let orb_ring_b = scene.add_mesh_to(
            orb_node,
            Mesh::new(TorusGeometry::new(0.060, 0.005, 10, 24), wisp_brass)
                .with_name("wisp-ring-b")
                .with_rotation(Quat::from_rotation_x(FRAC_PI_2)),
        );
        let orb_light = scene.add_point_light(PointLight::new(orb_start, 0xffc45c, 1.65, 3.6));

        #[cfg(feature = "anim")]
        let anim = AnimRuntime::new();

        let mut this = Self {
            scene,
            skeleton,
            skinned_nodes,
            orb_node,
            orb_ring_a,
            orb_ring_b,
            orb_light,
            #[cfg(feature = "anim")]
            anim,
            dqs: true,
            foot_ik: true,
            motion_match: false,
            speed: DEFAULT_SPEED,
            wind: DEFAULT_WIND,
            animate: true,
            time: 0.0,
        };
        this.advance_pose(1.0 / 60.0);
        this
    }

    /// Frontal-arc wisp trajectory keeping the wisp clearly separated from the character's
    /// silhouette while ensuring his face and glowing amber eyes remain visible to the camera
    /// across the entire orbit (`t = 0.0` front-left 3/4 view, `t = 2.5` front-right view).
    fn orb_position(time: f32) -> Vec3 {
        let ph = time * 1.08;
        let x = -0.46 * ph.cos() + 0.48 * (1.0 - ph.cos()) * 0.5;
        let center_lift = 1.0 - ph.cos().abs();
        let y = 1.54 + 0.26 * center_lift + (time * 1.7).sin() * 0.04;
        let z = 0.92 + 0.20 * ph.cos();
        Vec3::new(x, y, z)
    }

    fn sync_skinning_mode(&mut self) {
        let mode = if self.dqs {
            SkinningMode::DualQuaternion
        } else {
            SkinningMode::LinearBlend
        };
        for &node in &self.skinned_nodes {
            if let Some(entry) = self.scene.skinned_mesh_mut(node) {
                entry.set_skinning_mode(mode);
            }
        }
    }

    fn advance_pose(&mut self, dt: f32) {
        let orb_pos = Self::orb_position(self.time);
        if let Some(tf) = self.scene.graph_mut().transform_mut(self.orb_node) {
            tf.position = orb_pos;
        }
        let spin_a = Quat::from_euler(EulerRot::YXZ, self.time * 1.9, 0.45, self.time * 0.8);
        let spin_b = Quat::from_euler(
            EulerRot::XYZ,
            FRAC_PI_2 + self.time * 1.3,
            -self.time * 2.2,
            0.3,
        );
        if let Some(tf) = self.scene.graph_mut().transform_mut(self.orb_ring_a) {
            tf.rotation = spin_a;
        }
        if let Some(tf) = self.scene.graph_mut().transform_mut(self.orb_ring_b) {
            tf.rotation = spin_b;
        }
        if let Some(light) = self.scene.point_lights_mut().get_mut(self.orb_light) {
            light.position = orb_pos;
        }

        #[cfg(feature = "anim")]
        if let Some(anim) = &mut self.anim {
            anim.step(
                StepParams {
                    dt,
                    time: self.time,
                    speed: self.speed,
                    wind: self.wind,
                    foot_ik: self.foot_ik,
                    motion_match: self.motion_match,
                    orb_pos,
                },
                &self.skeleton,
                &mut self.scene,
            );
        }
        #[cfg(not(feature = "anim"))]
        {
            let _ = (dt, &self.skeleton);
        }
    }
}

impl Default for CharacterRig {
    fn default() -> Self {
        Self::new()
    }
}

impl FeatureScene for CharacterRig {
    fn scene(&self) -> &Scene {
        &self.scene
    }

    fn anti_aliasing(&self) -> Option<AntiAliasing> {
        Some(AntiAliasing::Taa)
    }

    fn tone_mapping(&self) -> Option<FeatureToneMapping> {
        Some(FeatureToneMapping::AgX)
    }

    fn ssao(&self) -> Option<FeatureSsao> {
        Some(FeatureSsao {
            enabled: true,
            radius: 0.36,
            intensity: 1.05,
            bent_normals: true,
            specular_occlusion: 0.65,
        })
    }

    fn step(&mut self, dt: f32) {
        if !self.animate || !dt.is_finite() || dt <= 0.0 {
            return;
        }
        let step_dt = dt.min(0.05);
        self.time += step_dt;
        self.advance_pose(step_dt);
    }

    fn is_animating(&self) -> bool {
        self.animate
    }

    fn controls(&self) -> Vec<Control> {
        vec![
            Control::toggle("dqs", "Dual-Quaternion Skinning", self.dqs),
            Control::toggle("foot-ik", "Foot IK", self.foot_ik),
            Control::toggle("motion-match", "Motion Matching", self.motion_match),
            Control::slider(
                "speed",
                "Speed (m/s)",
                self.speed,
                SPEED_RANGE.0,
                SPEED_RANGE.1,
            ),
            Control::slider("wind", "Wind", self.wind, WIND_RANGE.0, WIND_RANGE.1),
            Control::toggle("animate", "Animate", self.animate),
        ]
    }

    fn apply(&mut self, id: &str, input: ControlInput<'_>) {
        match (id, input) {
            ("dqs", ControlInput::Toggle(on)) => {
                self.dqs = on;
                self.sync_skinning_mode();
            }
            ("foot-ik", ControlInput::Toggle(on)) => {
                self.foot_ik = on;
                self.advance_pose(1.0 / 60.0);
            }
            ("motion-match", ControlInput::Toggle(on)) => {
                self.motion_match = on;
                self.advance_pose(1.0 / 60.0);
            }
            ("speed", ControlInput::Slider(v)) if v.is_finite() => {
                self.speed = v.clamp(SPEED_RANGE.0, SPEED_RANGE.1);
                self.advance_pose(1.0 / 60.0);
            }
            ("wind", ControlInput::Slider(v)) if v.is_finite() => {
                self.wind = v.clamp(WIND_RANGE.0, WIND_RANGE.1);
                self.advance_pose(1.0 / 60.0);
            }
            ("animate", ControlInput::Toggle(on)) => {
                self.animate = on;
            }
            _ => {}
        }
    }

    fn readouts(&self) -> Vec<Readout> {
        let skin = if self.dqs {
            "DQS (32 B/bone)"
        } else {
            "LBS (64 B/bone)"
        };
        let driver = if self.motion_match {
            "Motion Match + Inertial"
        } else {
            "BlendSpace1D + Inertial"
        };
        vec![
            Readout::new("Skinning", skin),
            Readout::new("Driver", driver),
            Readout::new("Rig", format!("{BONE_COUNT} bones")),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn controls_drive_dqs_mode_ik_and_locomotion_across_all_submeshes() {
        let mut s = CharacterRig::new();
        assert!(s.dqs);
        assert_eq!(s.scene().skinned_meshes().len(), 5);
        s.apply("dqs", ControlInput::Toggle(false));
        assert!(!s.dqs);
        for entry in s.scene().skinned_meshes() {
            assert_eq!(entry.skinning_mode(), SkinningMode::LinearBlend);
        }
        s.apply("dqs", ControlInput::Toggle(true));
        for entry in s.scene().skinned_meshes() {
            assert_eq!(entry.skinning_mode(), SkinningMode::DualQuaternion);
        }
        s.apply("motion-match", ControlInput::Toggle(true));
        s.apply("speed", ControlInput::Slider(3.2));
        s.apply("wind", ControlInput::Slider(1.1));
        for _ in 0..10 {
            s.step(1.0 / 60.0);
        }
        assert!(s.time > 0.15);
    }

    #[test]
    fn skinned_submeshes_have_outward_ccw_winding_and_normalized_weights() {
        let s = CharacterRig::new();
        for entry in s.scene().skinned_meshes() {
            let label = s
                .scene()
                .graph()
                .node(entry.node)
                .map_or("submesh", |n| n.name.as_str());
            let verts = &entry.base_mesh.vertices;
            let idx = &entry.base_mesh.indices;
            assert!(!verts.is_empty() && idx.len().is_multiple_of(3));
            for &w in entry.weights.iter() {
                let sum = w[0] + w[1] + w[2] + w[3];
                assert!(
                    (sum - 1.0).abs() < 1e-3,
                    "{label}: skin weight sum {sum} != 1.0"
                );
            }
            let mut aligned = 0usize;
            let mut checked = 0usize;
            for tri in idx.as_chunks::<3>().0 {
                let v0 = &verts[usize::from(tri[0])];
                let v1 = &verts[usize::from(tri[1])];
                let v2 = &verts[usize::from(tri[2])];
                let p0 = Vec3::from_array(v0.pos);
                let p1 = Vec3::from_array(v1.pos);
                let p2 = Vec3::from_array(v2.pos);
                let face_n = (p1 - p0).cross(p2 - p0);
                if face_n.length_squared() > 1e-10 {
                    let avg_n = Vec3::from_array(v0.normal)
                        + Vec3::from_array(v1.normal)
                        + Vec3::from_array(v2.normal);
                    checked += 1;
                    if face_n.dot(avg_n) > 0.0 {
                        aligned += 1;
                    }
                }
            }
            assert!(
                aligned * 100 >= checked * 98,
                "{label}: outward winding ratio {aligned}/{checked} too low"
            );
        }
    }
}
