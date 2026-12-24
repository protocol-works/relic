//! Feature scene `character-lab` ("Character Lab"): live paper-backed procedural character &
//! creature synthesis (`relic-character`) over an undulating golden-hour stone courtyard.
//!
//! Demonstrates:
//! * Skeleton-driven implicit SDF sculpting + Gourmel (2013) gradient-controlled smooth-min +
//!   Dual Surface Nets extraction with volume-preserving Taubin smoothing & analytical normals,
//! * Automatic Geodesic Voxel Binding (Dionne & de Lasa 2013) propagating top-4 skin weights
//!   strictly through interior body voxels,
//! * Live parametric re-synthesis across 4 distinct morphologies (`Humanoid`, `Quadruped`,
//!   `Hexapod`, `Horned Biped`),
//! * Morphology-agnostic `CreatureAnimator` multi-leg Two-Bone terrain IK, Center-of-Mass (CoM)
//!   support-polygon body leveling, `SpringBoneChain` tail physics, Look-At head tracking, and
//!   GPU Dual-Quaternion Skinning (`DQS`).

mod stage;

use std::f32::consts::FRAC_PI_2;

use relic_core::glam::{EulerRot, Quat, Vec3};
use relic_core::{
    AmbientLight, AtmosphereConfig, DirectionalLight, Fog, HemisphereLight, Mesh, NodeId,
    PointLight, Scene, SphereGeometry, StandardMaterial, TorusGeometry, Transform,
};

#[cfg(feature = "character")]
use relic_character::{
    CharacterSceneInstance, CreatureAnimator, CreatureBlueprint, GeneratedCharacter, HairStyle,
    HumanoidBodyParams, Outfit, build_creature, build_humanoid,
};
#[cfg(feature = "character")]
use relic_core::SkinningMode;

use super::{
    AntiAliasing, Control, ControlInput, FeatureInfo, FeatureScene, FeatureSsao,
    FeatureToneMapping, Readout,
};
use crate::perf::CameraPreset;
use stage::{build_character_lab_stage, patrol_point_and_yaw, terrain_height};

const BACKGROUND_HEX: u32 = 0x182132;
const ARCHETYPE_OPTIONS: &[&str] = &["Humanoid", "Quadruped", "Hexapod", "Horned Biped"];

const HAIR_OPTIONS: &[&str] = &["Bald", "Buzz", "Short", "Bob", "Bun", "Ponytail"];
const OUTFIT_OPTIONS: &[&str] = &["Casual", "Athletic"];

const FEMININITY_RANGE: (f32, f32) = (0.0, 1.0);
const AGE_RANGE: (f32, f32) = (18.0, 90.0);
const MUSCLE_RANGE: (f32, f32) = (0.0, 1.0);
const SCALE_RANGE: (f32, f32) = (0.80, 1.25);
const SPLAY_RANGE: (f32, f32) = (0.0, 1.0);
const SPEED_RANGE: (f32, f32) = (0.0, 3.2);

/// Selectable character / creature morphology in `character-lab`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CharacterArchetype {
    /// Dressed adult with hands, face and hair (`HumanoidBodyParams`).
    #[default]
    Humanoid,
    /// 4-legged lupine tracker hound (`CreatureBlueprint::quadruped_hound`).
    Quadruped,
    /// 6-legged iridescent obsidian carapace stalker (`CreatureBlueprint::hexapod_stalker`).
    Hexapod,
    /// Upright digitigrade horned sentinel (`CreatureBlueprint::horned_biped`).
    HornedBiped,
}

impl CharacterArchetype {
    const fn index(self) -> usize {
        match self {
            Self::Humanoid => 0,
            Self::Quadruped => 1,
            Self::Hexapod => 2,
            Self::HornedBiped => 3,
        }
    }

    const fn from_index(idx: usize) -> Option<Self> {
        match idx {
            0 => Some(Self::Humanoid),
            1 => Some(Self::Quadruped),
            2 => Some(Self::Hexapod),
            3 => Some(Self::HornedBiped),
            _ => None,
        }
    }

    const fn label(self) -> &'static str {
        match self {
            Self::Humanoid => "Realistic Humanoid",
            Self::Quadruped => "Quadruped Hound",
            Self::Hexapod => "Hexapod Stalker",
            Self::HornedBiped => "Horned Biped",
        }
    }
}

#[cfg(feature = "character")]
struct ActiveRiggedCreature {
    character: GeneratedCharacter,
    instance: CharacterSceneInstance,
    animator: CreatureAnimator,
}

/// Interactive Wave 15 procedural Character & Creature Lab showcase scene.
pub struct CharacterLab {
    scene: Scene,
    wisp_node: NodeId,
    wisp_ring_a: NodeId,
    wisp_ring_b: NodeId,
    wisp_light: usize,
    #[cfg(feature = "character")]
    active: Option<ActiveRiggedCreature>,
    archetype: CharacterArchetype,
    femininity: f32,
    age: f32,
    hair: usize,
    outfit: usize,
    musculature: f32,
    scale: f32,
    splay: f32,
    speed: f32,
    dqs: bool,
    animate: bool,
    patrol_theta: f32,
    time: f32,
}

impl CharacterLab {
    /// Static registry metadata for `"character-lab"`.
    pub const INFO: FeatureInfo = FeatureInfo {
        id: "character-lab",
        title: "Character Lab",
        summary: "Procedural SDF humanoids & multi-legged creatures with Geodesic Voxel Binding, terrain IK & DQS",
        background_hex: BACKGROUND_HEX,
        home: CameraPreset {
            focus: Vec3::new(-0.34, 0.88, 0.16),
            distance: 3.65,
            yaw: 0.42,
            pitch: 0.22,
            fov_y: 40.0_f32.to_radians(),
        },
    };

    /// Constructs the golden-hour sculpted terrain courtyard and synthesizes the initial humanoid.
    pub fn new() -> Self {
        let golden_sky = AtmosphereConfig::golden_hour()
            .with_turbidity(3.4)
            .with_rayleigh(1.75)
            .with_mie_coefficient(0.007)
            .with_ground_albedo_hex(0x282622)
            .with_exposure(0.46);

        let mut scene = Scene::new()
            .with_background(BACKGROUND_HEX)
            .with_atmosphere(golden_sky)
            .with_fog(Fog::new(0x1f2738, 15.0, 42.0))
            .with_ambient_light(AmbientLight::new(0x2b354b, 0.34))
            .with_hemisphere_light(HemisphereLight::new(0x9ac0f5, 0x382b20, 0.48))
            .with_directional_light(
                DirectionalLight::new(Vec3::new(0.56, 0.70, 0.44).normalize(), 2.55)
                    .with_color_hex(0xffebd0)
                    .with_cast_shadow(true),
            );
        scene.studio_fill_intensity = 0.18;

        // Cool azure rim from back-left + warm golden brazier bounce from back-right.
        scene.add_point_light(PointLight::new(
            Vec3::new(-2.8, 2.5, -1.9),
            0x6eb2ff,
            8.5,
            12.0,
        ));
        scene.add_point_light(PointLight::new(
            Vec3::new(2.7, 2.2, -1.8),
            0xffb86c,
            7.0,
            12.0,
        ));

        build_character_lab_stage(&mut scene);

        // Orbiting golden look-at tracking wisp.
        let wisp_start = Vec3::new(1.15, 1.48, 1.25);
        let wisp_node = scene.add_group("lab-look-wisp", Transform::from_translation(wisp_start));
        scene.add_mesh_to(
            wisp_node,
            Mesh::new(
                SphereGeometry::new(0.044, 18),
                StandardMaterial::from_hex(0xffd06b)
                    .with_emissive(2.8)
                    .with_roughness(0.14),
            )
            .with_name("lab-wisp-core"),
        );
        let wisp_brass = StandardMaterial::metal_hex(0xf2c56b, 0.22).with_emissive(0.35);
        let wisp_ring_a = scene.add_mesh_to(
            wisp_node,
            Mesh::new(TorusGeometry::new(0.076, 0.006, 10, 28), wisp_brass)
                .with_name("lab-wisp-ring-a"),
        );
        let wisp_ring_b = scene.add_mesh_to(
            wisp_node,
            Mesh::new(TorusGeometry::new(0.062, 0.005, 10, 24), wisp_brass)
                .with_name("lab-wisp-ring-b")
                .with_rotation(Quat::from_rotation_x(FRAC_PI_2)),
        );
        let wisp_light = scene.add_point_light(PointLight::new(wisp_start, 0xffc65e, 1.8, 3.8));

        let mut this = Self {
            scene,
            wisp_node,
            wisp_ring_a,
            wisp_ring_b,
            wisp_light,
            #[cfg(feature = "character")]
            active: None,
            archetype: CharacterArchetype::Humanoid,
            femininity: 0.0,
            age: 32.0,
            hair: 2,
            outfit: 0,
            musculature: 0.45,
            scale: 1.00,
            splay: 0.52,
            speed: 1.65,
            dqs: true,
            animate: true,
            // Start climbing across the foreground sloped knoll in a clean 3/4 hero angle!
            patrol_theta: -1.18,
            time: 0.0,
        };
        this.rebuild_character();
        this
    }

    /// Applies a setting that only people have.
    fn rebuild_humanoid(&mut self) {
        if self.archetype == CharacterArchetype::Humanoid {
            self.rebuild_character();
        }
    }

    fn rebuild_character(&mut self) {
        #[cfg(feature = "character")]
        {
            let character = match self.archetype {
                CharacterArchetype::Humanoid => {
                    let h = (1.76 * self.scale).clamp(1.40, 2.10);
                    let sh_ratio = 0.88 + 0.34 * self.splay;
                    let leg_ratio = 0.92 + 0.16 * self.splay;
                    let look = HumanoidBodyParams::new();
                    let hair = HairStyle::ALL[self.hair.min(HairStyle::ALL.len() - 1)];
                    let outfit = match self.outfit {
                        0 => Outfit::casual(),
                        _ => Outfit::athletic(),
                    };
                    build_humanoid(
                        &look
                            .with_height(h)
                            .with_femininity(self.femininity)
                            .with_age(self.age)
                            .with_hair(hair, look.hair_hex)
                            .with_outfit(outfit)
                            .with_musculature(self.musculature)
                            .with_weight(0.25 + 0.35 * self.musculature)
                            .with_shoulder_ratio(sh_ratio)
                            .with_leg_ratio(leg_ratio)
                            .with_jaw_width(0.42 + 0.30 * self.musculature),
                    )
                }
                CharacterArchetype::Quadruped => build_creature(
                    &CreatureBlueprint::quadruped_hound()
                        .with_bulk(self.musculature)
                        .with_scale(self.scale)
                        .with_leg_splay(0.12 + 0.38 * self.splay),
                ),
                CharacterArchetype::Hexapod => build_creature(
                    &CreatureBlueprint::hexapod_stalker()
                        .with_bulk(self.musculature)
                        .with_scale(self.scale)
                        .with_leg_splay(0.45 + 0.62 * self.splay),
                ),
                CharacterArchetype::HornedBiped => build_creature(
                    &CreatureBlueprint::horned_biped()
                        .with_bulk(self.musculature)
                        .with_scale(self.scale)
                        .with_leg_splay(0.14 + 0.42 * self.splay),
                ),
            };

            let instance = match self.active.take() {
                Some(previous) => character.replace_in(&mut self.scene, previous.instance),
                None => character.instantiate_into(&mut self.scene),
            };
            let mode = if self.dqs {
                SkinningMode::DualQuaternion
            } else {
                SkinningMode::LinearBlend
            };
            instance.set_skinning_mode(&mut self.scene, mode);
            let animator = CreatureAnimator::new(&character);
            self.active = Some(ActiveRiggedCreature {
                character,
                instance,
                animator,
            });

            // Settle 28 frames along the terrain track around `self.patrol_theta` so static
            // snapshots (`--ui-snap` / `--set archetype=...`) immediately show a dynamic mid-stride
            // pose with lifted swing legs, planted terrain IK, and CoM slope adaptation!
            let target_theta = self.patrol_theta;
            let warmup_steps = 28_usize;
            let dt = 1.0 / 60.0;
            let omega = self.angular_speed();
            self.patrol_theta = target_theta - omega * dt * (warmup_steps as f32);
            for _ in 0..warmup_steps {
                self.advance_simulation(dt, true);
            }
        }
    }

    #[inline]
    fn angular_speed(&self) -> f32 {
        // Approximate mean radius of the oval track `~1.14 m` -> `dtheta/dt = speed / 1.14`.
        self.speed / 1.14
    }

    fn sync_skinning_mode(&mut self) {
        #[cfg(feature = "character")]
        if let Some(active) = &self.active {
            let mode = if self.dqs {
                SkinningMode::DualQuaternion
            } else {
                SkinningMode::LinearBlend
            };
            active.instance.set_skinning_mode(&mut self.scene, mode);
        }
    }

    fn advance_simulation(&mut self, dt: f32, move_along_track: bool) {
        if move_along_track {
            self.patrol_theta =
                (self.patrol_theta + self.angular_speed() * dt) % std::f32::consts::TAU;
        }
        let (xz, yaw) = patrol_point_and_yaw(self.patrol_theta);
        let ground_y = terrain_height(xz.x, xz.y);
        let char_pos = Vec3::new(xz.x, ground_y, xz.y);

        // Position the golden wisp ahead and slightly toward the camera side so the head/neck
        // Look-At chain angles expressively toward the viewer!
        let fwd = Quat::from_rotation_y(yaw) * Vec3::Z;
        let right = Quat::from_rotation_y(yaw) * Vec3::X;
        let wisp_y_base = match self.archetype {
            CharacterArchetype::Humanoid | CharacterArchetype::HornedBiped => 1.52 * self.scale,
            CharacterArchetype::Quadruped | CharacterArchetype::Hexapod => 0.92 * self.scale,
        };
        let wisp_pos = char_pos
            + fwd * 1.35
            + right * (0.45 + 0.25 * (self.time * 1.3).sin())
            + Vec3::Y * (wisp_y_base + 0.10 * (self.time * 1.9).cos());

        #[cfg(feature = "character")]
        if let Some(active) = &mut self.active {
            active.animator.set_transform(char_pos, yaw);
            active.animator.set_look_at(Some(wisp_pos));
            active.animator.step(dt, self.speed, terrain_height);
            active
                .animator
                .apply_to_scene(&active.instance.skeleton, &mut self.scene);
        }

        if let Some(tf) = self.scene.graph_mut().transform_mut(self.wisp_node) {
            tf.position = wisp_pos;
        }
        if let Some(tf) = self.scene.graph_mut().transform_mut(self.wisp_ring_a) {
            tf.rotation = Quat::from_euler(EulerRot::YXZ, self.time * 2.0, 0.45, self.time * 0.8);
        }
        if let Some(tf) = self.scene.graph_mut().transform_mut(self.wisp_ring_b) {
            tf.rotation = Quat::from_euler(
                EulerRot::XYZ,
                FRAC_PI_2 + self.time * 1.4,
                -self.time * 2.1,
                0.3,
            );
        }
        if let Some(light) = self.scene.point_lights_mut().get_mut(self.wisp_light) {
            light.position = wisp_pos;
        }
    }
}

impl Default for CharacterLab {
    fn default() -> Self {
        Self::new()
    }
}

impl FeatureScene for CharacterLab {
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
            radius: 0.38,
            intensity: 1.08,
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
        self.advance_simulation(step_dt, true);
    }

    fn is_animating(&self) -> bool {
        self.animate
    }

    fn controls(&self) -> Vec<Control> {
        vec![
            Control::choice(
                "archetype",
                "Archetype",
                ARCHETYPE_OPTIONS,
                self.archetype.index(),
            ),
            Control::slider(
                "femininity",
                "Femininity",
                self.femininity,
                FEMININITY_RANGE.0,
                FEMININITY_RANGE.1,
            ),
            Control::slider("age", "Age", self.age, AGE_RANGE.0, AGE_RANGE.1),
            Control::choice("hair", "Hair", HAIR_OPTIONS, self.hair),
            Control::choice("outfit", "Outfit", OUTFIT_OPTIONS, self.outfit),
            Control::slider(
                "musculature",
                "Musculature / Bulk",
                self.musculature,
                MUSCLE_RANGE.0,
                MUSCLE_RANGE.1,
            ),
            Control::slider(
                "scale",
                "Height / Scale",
                self.scale,
                SCALE_RANGE.0,
                SCALE_RANGE.1,
            ),
            Control::slider(
                "splay",
                "Leg Splay / Ratio",
                self.splay,
                SPLAY_RANGE.0,
                SPLAY_RANGE.1,
            ),
            Control::slider(
                "speed",
                "Speed (m/s)",
                self.speed,
                SPEED_RANGE.0,
                SPEED_RANGE.1,
            ),
            Control::toggle("dqs", "Dual-Quaternion Skinning", self.dqs),
            Control::toggle("animate", "Animate", self.animate),
        ]
    }

    fn apply(&mut self, id: &str, input: ControlInput<'_>) {
        match (id, input) {
            ("archetype", ControlInput::Choice(idx)) => {
                if let Some(arch) = CharacterArchetype::from_index(idx)
                    && arch != self.archetype
                {
                    self.archetype = arch;
                    self.rebuild_character();
                }
            }
            ("femininity", ControlInput::Slider(v)) if v.is_finite() => {
                self.femininity = v.clamp(FEMININITY_RANGE.0, FEMININITY_RANGE.1);
                self.rebuild_humanoid();
            }
            ("age", ControlInput::Slider(v)) if v.is_finite() => {
                self.age = v.clamp(AGE_RANGE.0, AGE_RANGE.1);
                self.rebuild_humanoid();
            }
            ("hair", ControlInput::Choice(idx)) if idx < HAIR_OPTIONS.len() => {
                self.hair = idx;
                self.rebuild_humanoid();
            }
            ("outfit", ControlInput::Choice(idx)) if idx < OUTFIT_OPTIONS.len() => {
                self.outfit = idx;
                self.rebuild_humanoid();
            }
            ("musculature", ControlInput::Slider(v)) if v.is_finite() => {
                let clamped = v.clamp(MUSCLE_RANGE.0, MUSCLE_RANGE.1);
                if (clamped - self.musculature).abs() > 1e-4 {
                    self.musculature = clamped;
                    self.rebuild_character();
                }
            }
            ("scale", ControlInput::Slider(v)) if v.is_finite() => {
                let clamped = v.clamp(SCALE_RANGE.0, SCALE_RANGE.1);
                if (clamped - self.scale).abs() > 1e-4 {
                    self.scale = clamped;
                    self.rebuild_character();
                }
            }
            ("splay", ControlInput::Slider(v)) if v.is_finite() => {
                let clamped = v.clamp(SPLAY_RANGE.0, SPLAY_RANGE.1);
                if (clamped - self.splay).abs() > 1e-4 {
                    self.splay = clamped;
                    self.rebuild_character();
                }
            }
            ("speed", ControlInput::Slider(v)) if v.is_finite() => {
                self.speed = v.clamp(SPEED_RANGE.0, SPEED_RANGE.1);
                self.advance_simulation(1.0 / 60.0, false);
            }
            ("dqs", ControlInput::Toggle(on)) => {
                self.dqs = on;
                self.sync_skinning_mode();
            }
            ("animate", ControlInput::Toggle(on)) => {
                self.animate = on;
            }
            _ => {}
        }
    }

    fn readouts(&self) -> Vec<Readout> {
        let skin_mode = if self.dqs {
            "DQS (32 B/bone) · Top-4 Geodesic"
        } else {
            "LBS (64 B/bone) · Top-4 Geodesic"
        };

        #[cfg(feature = "character")]
        if let Some(active) = &self.active {
            let ch = &active.character;
            let rig_info = format!(
                "{} · {} bones · {} IK legs",
                self.archetype.label(),
                ch.rig.bone_count(),
                ch.limbs.len()
            );
            let mesh_info = format!(
                "{} verts · {} tris · {:.1} cm vox",
                ch.total_vertex_count(),
                ch.total_triangle_count(),
                ch.voxel_size * 100.0
            );
            let loco_info = format!(
                "{} · Pitch {:+.1}° / Roll {:+.1}°",
                active.animator.gait_label(),
                active.animator.body_pitch().to_degrees(),
                active.animator.body_roll().to_degrees()
            );
            return vec![
                Readout::new("Morphology", rig_info),
                Readout::new("SDF Surface Nets", mesh_info),
                Readout::new("Gait & CoM IK", loco_info),
                Readout::new("Voxel Binding", skin_mode),
            ];
        }

        vec![
            Readout::new("Morphology", self.archetype.label()),
            Readout::new("Voxel Binding", skin_mode),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn switching_all_four_archetypes_and_sliders_rebuilds_cleanly() {
        let mut lab = CharacterLab::new();
        for idx in [1, 2, 3, 0] {
            lab.apply("archetype", ControlInput::Choice(idx));
            lab.step(1.0 / 60.0);
            #[cfg(feature = "character")]
            {
                assert!(!lab.scene().skinned_meshes().is_empty());
                for entry in lab.scene().skinned_meshes() {
                    assert_eq!(entry.skinning_mode(), SkinningMode::DualQuaternion);
                }
            }
        }
        lab.apply("dqs", ControlInput::Toggle(false));
        #[cfg(feature = "character")]
        for entry in lab.scene().skinned_meshes() {
            assert_eq!(entry.skinning_mode(), SkinningMode::LinearBlend);
        }
        lab.apply("femininity", ControlInput::Slider(1.0));
        lab.apply("age", ControlInput::Slider(64.0));
        lab.apply("hair", ControlInput::Choice(5));
        lab.apply("outfit", ControlInput::Choice(1));
        lab.apply("musculature", ControlInput::Slider(0.82));
        lab.apply("scale", ControlInput::Slider(1.12));
        lab.apply("splay", ControlInput::Slider(0.75));
        for _ in 0..10 {
            lab.step(1.0 / 60.0);
        }
        assert!(lab.time > 0.10);
    }
}
