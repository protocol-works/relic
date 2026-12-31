//! Feature scene `ragdoll-physics`: sunlit travertine architectural arena showcasing a 14-segment
//! articulated humanoid [`Ragdoll`] driven by proportional-derivative (PD) angular motors,
//! anatomical swing-twist and revolute hinge joint limits, [`FootGroundSolver`] stepped-ground
//! adaptation, and localized ballistic hit reactions.

mod arena;

use std::f32::consts::FRAC_PI_2;

use relic_core::glam::{Quat, Vec3};
use relic_core::math::hash;
use relic_core::{
    AmbientLight, DirectionalLight, EnvironmentConfig, EnvironmentMap, HemisphereLight, Mesh,
    NodeId, PointLight, Ray, Scene, StandardMaterial, TorusGeometry, Transform,
};
use relic_physics::{
    FootGroundSolver, HUMANOID_STANDING_PELVIS_HEIGHT, HumanoidRagdollBone, PhysicsWorld, Ragdoll,
    RagdollMode, RigidBodyId,
};

use self::arena::{
    attach_mannequin_meshes, build_architectural_arena, initial_sphere_states, spawn_sphere_pool,
};
use super::{Control, ControlInput, FeatureInfo, FeatureScene, FeatureToneMapping, Readout};
use crate::perf::CameraPreset;

const BACKGROUND_HEX: u32 = 0x1b2434;
const DAIS_TOP_Y: f32 = 0.24;
const LEFT_STEP_HEIGHT: f32 = 0.055;
const SPHERE_POOL_LEN: usize = 6;
const SPHERE_RADIUS: f32 = 0.165;
const SPHERE_MASS: f32 = 6.2;

const STIFFNESS_RANGE: (f32, f32) = (20.0, 900.0);
const DEFAULT_PD_STIFFNESS: f32 = 340.0;
const AUTO_VOLLEY_PERIOD: f32 = 1.12;

const MODE_LABELS: &[&str] = &["Active PD", "Full Ragdoll", "Kinematic"];

/// Selectable control mode for the [`RagdollPhysics`] showcase mannequin.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RagdollDemoMode {
    /// Dynamic simulation with active proportional-derivative angular posture tracking.
    #[default]
    ActivePd,
    /// Unpowered physical ragdoll collapsing under gravity and incoming impacts.
    FullRagdoll,
    /// Velocity-driven kinematic tracking of the procedural guard pose.
    Kinematic,
}

impl RagdollDemoMode {
    const fn index(self) -> usize {
        match self {
            Self::ActivePd => 0,
            Self::FullRagdoll => 1,
            Self::Kinematic => 2,
        }
    }

    const fn from_index(idx: usize) -> Option<Self> {
        match idx {
            0 => Some(Self::ActivePd),
            1 => Some(Self::FullRagdoll),
            2 => Some(Self::Kinematic),
            _ => None,
        }
    }
}

/// Interactive active-ragdoll, hit-reaction, and Foot-IK grounding showcase scene.
#[derive(Clone, Debug)]
pub struct RagdollPhysics {
    scene: Scene,
    world: PhysicsWorld,
    ragdoll: Ragdoll,
    foot_ik: FootGroundSolver,
    foot_ring_left: NodeId,
    foot_ring_right: NodeId,
    sphere_bodies: [RigidBodyId; SPHERE_POOL_LEN],
    ik_exclude_bodies: Vec<RigidBodyId>,
    next_sphere_cursor: usize,
    shot_serial: i32,
    hit_count: u32,
    mode: RagdollDemoMode,
    pd_stiffness: f32,
    auto_volley: bool,
    elapsed: f32,
    volley_timer: f32,
    last_head_height: f32,
    last_pelvis_drop_cm: f32,
}

impl Default for RagdollPhysics {
    fn default() -> Self {
        Self::new()
    }
}

impl RagdollPhysics {
    /// Registry metadata for `ragdoll-physics`.
    pub const INFO: FeatureInfo = FeatureInfo {
        id: "ragdoll-physics",
        title: "Ragdoll & Active PD",
        summary: "Fourteen-segment articulated humanoid balancing in a sunlit stepped arena via \
                  proportional-derivative angular motors, anatomical swing-twist and hinge joint \
                  limits, Foot-IK ground adaptation, and ballistic hit impulses.",
        background_hex: BACKGROUND_HEX,
        home: CameraPreset {
            focus: Vec3::new(0.26, 1.08, -0.05),
            yaw: -0.24,
            pitch: 0.21,
            distance: 5.45,
            fov_y: 0.56,
        },
    };

    /// Builds the sunlit stepped travertine arena, 14-segment articulated mannequin, and pooled
    /// ballistic physics spheres.
    pub fn new() -> Self {
        let sun_dir = Vec3::new(-0.46, 0.74, 0.49).normalize();
        let hdr = EnvironmentMap::sunset_sky(48, 24, sun_dir);
        let mut scene = Scene::new()
            .with_background(BACKGROUND_HEX)
            .with_environment(
                EnvironmentConfig::new(hdr)
                    .with_intensity(0.88)
                    .with_background_blur(0.18),
            )
            .with_ambient_light(AmbientLight::new(0xfff6eb, 0.16))
            .with_hemisphere_light(HemisphereLight::new(0xa4c8ff, 0x33261a, 0.42))
            .with_directional_light(
                DirectionalLight::new(sun_dir, 2.35)
                    .with_color_hex(0xfff0da)
                    .with_cast_shadow(true)
                    .with_csm(3, 28.0),
            );
        scene.add_point_light(PointLight::new(
            Vec3::new(2.3, 2.4, 1.6),
            0xffb457,
            2.6,
            9.0,
        ));

        let mut world = PhysicsWorld::new();
        build_architectural_arena(&mut scene, &mut world);

        let root_pos = Vec3::new(
            0.0,
            DAIS_TOP_Y + LEFT_STEP_HEIGHT + HUMANOID_STANDING_PELVIS_HEIGHT,
            0.0,
        );
        let initial_pd = Self::pd_mode_for_stiffness(DEFAULT_PD_STIFFNESS);
        let mut builder = Ragdoll::humanoid_preset(root_pos)
            .with_mode(initial_pd)
            .with_ccd(true);
        attach_mannequin_meshes(&mut scene, &mut builder, root_pos);
        let ragdoll = builder.build(&mut world);

        let ring_mat = StandardMaterial::from_hex(0x38bdf8)
            .with_roughness(0.25)
            .with_emissive(1.35);
        let ring_rot = Quat::from_rotation_x(FRAC_PI_2);
        let foot_ring_left = scene.add(
            Mesh::new(TorusGeometry::new(0.125, 0.014, 12, 36), ring_mat)
                .with_name("FootIkLeft")
                .with_xyz(-0.16, DAIS_TOP_Y + LEFT_STEP_HEIGHT + 0.015, 0.04)
                .with_rotation(ring_rot)
                .with_cast_shadow(false)
                .with_pickable(false),
        );
        let foot_ring_right = scene.add(
            Mesh::new(TorusGeometry::new(0.125, 0.014, 12, 36), ring_mat)
                .with_name("FootIkRight")
                .with_xyz(0.16, DAIS_TOP_Y + 0.015, 0.04)
                .with_rotation(ring_rot)
                .with_cast_shadow(false)
                .with_pickable(false),
        );

        let sphere_bodies = spawn_sphere_pool(&mut scene, &mut world);
        let mut ik_exclude_bodies = Vec::with_capacity(ragdoll.body_ids().len() + SPHERE_POOL_LEN);
        ik_exclude_bodies.extend_from_slice(ragdoll.body_ids());
        ik_exclude_bodies.extend_from_slice(&sphere_bodies);

        let mut demo = Self {
            scene,
            world,
            ragdoll,
            foot_ik: FootGroundSolver::new(),
            foot_ring_left,
            foot_ring_right,
            sphere_bodies,
            ik_exclude_bodies,
            next_sphere_cursor: 2,
            shot_serial: 1,
            hit_count: 0,
            mode: RagdollDemoMode::ActivePd,
            pd_stiffness: DEFAULT_PD_STIFFNESS,
            auto_volley: true,
            elapsed: 0.0,
            volley_timer: 0.0,
            last_head_height: root_pos.y + 0.75,
            last_pelvis_drop_cm: 0.0,
        };
        demo.sync_foot_ik_and_telemetry(0.0);
        demo.world.sync_to_scene(&mut demo.scene);
        demo
    }

    fn pd_mode_for_stiffness(stiffness: f32) -> RagdollMode {
        let kp = stiffness.clamp(STIFFNESS_RANGE.0, STIFFNESS_RANGE.1);
        let max_torque = (140.0 + kp * 0.55).min(560.0);
        RagdollMode::active_pd_balanced(kp, max_torque)
    }

    fn apply_current_mode(&mut self) {
        let phys_mode = match self.mode {
            RagdollDemoMode::ActivePd => Self::pd_mode_for_stiffness(self.pd_stiffness),
            RagdollDemoMode::FullRagdoll => RagdollMode::FullRagdoll,
            RagdollDemoMode::Kinematic => RagdollMode::Kinematic,
        };
        self.ragdoll.set_mode(&mut self.world, phys_mode);
        if self.mode == RagdollDemoMode::FullRagdoll {
            let _ = self.ragdoll.apply_hit_impulse(
                &mut self.world,
                HumanoidRagdollBone::Chest.index(),
                Vec3::new(1.8, -0.5, -3.2),
                Vec3::new(0.03, DAIS_TOP_Y + 1.40, 0.08),
            );
        }
    }

    fn animated_target_transforms(&self) -> Vec<Transform> {
        let bind = self.ragdoll.bind_transforms();
        let breath = (self.elapsed * 2.1).sin();
        let guard_yaw = (self.elapsed * 1.15).sin() * 0.11;
        let bob = breath * 0.012;

        let mut out = Vec::with_capacity(bind.len());
        for (i, base) in bind.iter().enumerate() {
            let local_delta = match i {
                1 => Quat::from_euler(
                    relic_core::glam::EulerRot::YXZ,
                    guard_yaw * 0.45,
                    0.03 * breath,
                    0.0,
                ),
                2 => Quat::from_euler(
                    relic_core::glam::EulerRot::YXZ,
                    guard_yaw * 0.85,
                    0.04 * breath,
                    0.0,
                ),
                3 => Quat::from_rotation_y(-guard_yaw * 0.4),
                4 => Quat::from_rotation_x(-0.22 + 0.06 * breath),
                5 => Quat::from_rotation_x(-0.42 + 0.08 * breath),
                6 => Quat::from_rotation_x(-0.28 - 0.06 * breath),
                7 => Quat::from_rotation_x(-0.48 - 0.08 * breath),
                _ => Quat::IDENTITY,
            };
            out.push(Transform {
                position: base.position + Vec3::new(0.0, bob, 0.0),
                rotation: base.rotation * local_delta,
                ..*base
            });
        }
        out
    }

    fn launch_pooled_sphere(&mut self, direct_hit_impulse: bool) {
        let slot = self.next_sphere_cursor % SPHERE_POOL_LEN;
        self.next_sphere_cursor = (self.next_sphere_cursor + 1) % SPHERE_POOL_LEN;
        self.shot_serial = self.shot_serial.wrapping_add(1);
        let s = self.shot_serial;

        let chest_id = self.ragdoll.bones()[HumanoidRagdollBone::Chest.index()].body_id;
        let chest_pos = self
            .world
            .body(chest_id)
            .map_or(Vec3::new(0.0, DAIS_TOP_Y + 1.38, 0.0), |b| b.position);

        let jitter_x = (hash(s, 11) - 0.5) * 0.16;
        let jitter_y = (hash(s, 23) - 0.5) * 0.16;
        let aim_point = Vec3::new(
            (chest_pos.x + jitter_x).clamp(-0.45, 0.45),
            (chest_pos.y + jitter_y).clamp(DAIS_TOP_Y + 0.65, DAIS_TOP_Y + 1.58),
            chest_pos.z.clamp(-0.45, 0.45),
        );
        let muzzle = Vec3::new(
            1.58,
            1.42 + (hash(s, 37) - 0.5) * 0.10,
            0.84 + (hash(s, 53) - 0.5) * 0.22,
        );
        let dir = (aim_point - muzzle).normalize_or(Vec3::new(-0.88, 0.0, -0.47));
        let launch_vel = dir * 9.6 + Vec3::new(0.0, 0.72, 0.0);

        let sphere_id = self.sphere_bodies[slot];
        if let Some(sb) = self.world.body_mut(sphere_id) {
            sb.position = muzzle;
            sb.rotation = Quat::IDENTITY;
            sb.linear_velocity = launch_vel;
            sb.angular_velocity = Vec3::new(2.0, -3.5, 4.0);
            sb.wake_up();
        }

        if direct_hit_impulse {
            let target_bone = match (s.unsigned_abs() as usize) % 3 {
                0 => HumanoidRagdollBone::Chest.index(),
                1 => HumanoidRagdollBone::UpperArmR.index(),
                _ => HumanoidRagdollBone::Torso.index(),
            };
            let bone_pos = self
                .world
                .body(self.ragdoll.bones()[target_bone].body_id)
                .map_or(chest_pos, |b| b.position);
            let impulse = dir * 24.0 + Vec3::new(0.0, 3.2, 0.0);
            if self.ragdoll.apply_hit_impulse(
                &mut self.world,
                target_bone,
                impulse,
                bone_pos + Vec3::new(0.0, 0.05, 0.04),
            ) {
                self.hit_count = self.hit_count.saturating_add(1);
            }
        }
    }

    fn reset_arena(&mut self) {
        self.elapsed = 0.0;
        self.volley_timer = 0.0;
        self.next_sphere_cursor = 2;
        self.shot_serial = 1;
        self.hit_count = 0;
        self.foot_ik.reset();
        self.ragdoll.reset_to_bind(&mut self.world);
        self.apply_current_mode();

        let initial = initial_sphere_states();
        for (id, (pos, vel)) in self.sphere_bodies.iter().zip(initial.iter()) {
            if let Some(b) = self.world.body_mut(*id) {
                b.position = *pos;
                b.rotation = Quat::IDENTITY;
                b.linear_velocity = *vel;
                b.angular_velocity = Vec3::new(1.2, 2.1, -1.6);
                b.wake_up();
            }
        }
        self.sync_foot_ik_and_telemetry(0.0);
        self.world.sync_to_scene(&mut self.scene);
    }

    fn sync_foot_ik_and_telemetry(&mut self, dt: f32) {
        let left_id = self.ragdoll.bones()[HumanoidRagdollBone::FootL.index()].body_id;
        let right_id = self.ragdoll.bones()[HumanoidRagdollBone::FootR.index()].body_id;
        let head_id = self.ragdoll.bones()[HumanoidRagdollBone::Head.index()].body_id;

        let left_xz = self
            .world
            .body(left_id)
            .map_or(Vec3::new(-0.16, 0.0, 0.045), |b| b.position);
        let right_xz = self
            .world
            .body(right_id)
            .map_or(Vec3::new(0.16, 0.0, 0.045), |b| b.position);

        // Probe against the elevated reference sole (`DAIS_TOP_Y + LEFT_STEP_HEIGHT`) while
        // excluding both the ragdoll's own capsules and dynamic projectile spheres so Foot-IK
        // measures true architectural step height and pelvis drop!
        let ref_ankle_y = DAIS_TOP_Y + LEFT_STEP_HEIGHT + self.foot_ik.ankle_height;
        let left_probe = Vec3::new(left_xz.x, ref_ankle_y, left_xz.z);
        let right_probe = Vec3::new(right_xz.x, ref_ankle_y, right_xz.z);

        let ik_out = self.foot_ik.solve(
            &self.world,
            left_probe,
            right_probe,
            &self.ik_exclude_bodies,
            dt,
        );
        self.last_pelvis_drop_cm = ik_out.pelvis_drop * 100.0;
        self.last_head_height = self
            .world
            .body(head_id)
            .map_or(DAIS_TOP_Y + 1.69, |b| b.position.y);

        let flat_ring_rot = Quat::from_rotation_x(FRAC_PI_2);
        for (node, sample) in [
            (self.foot_ring_left, ik_out.left),
            (self.foot_ring_right, ik_out.right),
        ] {
            if let Some(tf) = self.scene.transform_mut(node) {
                tf.position = sample.contact_point + sample.surface_normal * 0.014;
                tf.rotation = sample.foot_tilt_rotation() * flat_ring_rot;
            }
        }
    }
}

impl FeatureScene for RagdollPhysics {
    fn scene(&self) -> &Scene {
        &self.scene
    }

    fn step(&mut self, dt: f32) {
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }
        let clamped_dt = dt.min(0.1);
        self.elapsed += clamped_dt;

        if self.auto_volley {
            self.volley_timer += clamped_dt;
            while self.volley_timer >= AUTO_VOLLEY_PERIOD {
                self.volley_timer -= AUTO_VOLLEY_PERIOD;
                self.launch_pooled_sphere(false);
            }
        }

        let targets = self.animated_target_transforms();
        self.ragdoll
            .step_active_motors(&mut self.world, &targets, clamped_dt);
        let prev_contacts = self.world.active_contact_count();
        self.world.step(clamped_dt);
        if self.world.active_contact_count() > prev_contacts + 1 {
            self.hit_count = self.hit_count.saturating_add(1);
        }

        self.sync_foot_ik_and_telemetry(clamped_dt);
        self.world.sync_to_scene(&mut self.scene);
    }

    fn is_animating(&self) -> bool {
        self.auto_volley
            || self.mode != RagdollDemoMode::FullRagdoll
            || self.world.awake_dynamic_body_count() > 0
    }

    fn tone_mapping(&self) -> Option<FeatureToneMapping> {
        Some(FeatureToneMapping::AgX)
    }

    fn click(&mut self, ray: &Ray) -> bool {
        let Some(hit) = self.world.raycast(ray, 32.0, None) else {
            return false;
        };
        let Some(bone_idx) = self
            .ragdoll
            .bones()
            .iter()
            .position(|b| b.body_id == hit.body)
        else {
            return false;
        };
        let impulse = ray.dir.normalize_or(Vec3::NEG_Z) * 22.0 + Vec3::new(0.0, 2.5, 0.0);
        if self
            .ragdoll
            .apply_hit_impulse(&mut self.world, bone_idx, impulse, hit.point)
        {
            self.hit_count = self.hit_count.saturating_add(1);
            true
        } else {
            false
        }
    }

    fn controls(&self) -> Vec<Control> {
        vec![
            Control::choice("mode", "Mode", MODE_LABELS, self.mode.index())
                .with_hint("Active PD balance, full ragdoll collapse, or kinematic pose"),
            Control::slider(
                "pd-stiffness",
                "PD Stiffness",
                self.pd_stiffness,
                STIFFNESS_RANGE.0,
                STIFFNESS_RANGE.1,
            ),
            Control::toggle("auto-volley", "Auto Spheres", self.auto_volley)
                .with_hint("Launch periodic ballistic spheres into the arena"),
            Control::action("fire-impulse", "Fire Impulse"),
            Control::action("reset", "Reset"),
        ]
    }

    fn apply(&mut self, control: &str, input: ControlInput<'_>) {
        match (control, input) {
            ("mode", ControlInput::Choice(idx)) => {
                if let Some(next_mode) = RagdollDemoMode::from_index(idx) {
                    self.mode = next_mode;
                    self.apply_current_mode();
                }
            }
            ("pd-stiffness", ControlInput::Slider(val)) if val.is_finite() => {
                self.pd_stiffness = val.clamp(STIFFNESS_RANGE.0, STIFFNESS_RANGE.1);
                if self.mode == RagdollDemoMode::ActivePd {
                    self.ragdoll.set_mode(
                        &mut self.world,
                        Self::pd_mode_for_stiffness(self.pd_stiffness),
                    );
                }
            }
            ("auto-volley", ControlInput::Toggle(on)) => {
                self.auto_volley = on;
            }
            ("fire-impulse", ControlInput::Action) => {
                self.launch_pooled_sphere(true);
            }
            ("reset", ControlInput::Action) => {
                self.reset_arena();
            }
            _ => {}
        }
    }

    fn readouts(&self) -> Vec<Readout> {
        vec![
            Readout::new("Skeleton", "14 capsules · 13 joints"),
            Readout::new("Head Height", format!("{:.2} m", self.last_head_height)),
            Readout::new(
                "Foot-IK Drop",
                format!("{:.1} cm", self.last_pelvis_drop_cm),
            ),
            Readout::new("Impacts", self.hit_count.to_string()),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ragdoll_physics_scene_steps_switches_modes_fires_impulses_and_resets() {
        let mut scene = RagdollPhysics::new();
        assert_eq!(scene.controls().len(), 5);
        assert!(scene.is_animating());

        for _ in 0..60 {
            scene.step(1.0 / 60.0);
        }
        assert!(
            scene.last_head_height > DAIS_TOP_Y + 1.35,
            "Active PD head height dropped unexpectedly: {}",
            scene.last_head_height
        );

        let hits_before = scene.hit_count;
        scene.apply("fire-impulse", ControlInput::Action);
        assert!(scene.hit_count > hits_before);
        for _ in 0..30 {
            scene.step(1.0 / 60.0);
        }

        scene.apply("auto-volley", ControlInput::Toggle(false));
        scene.apply("mode", ControlInput::Choice(1));
        for _ in 0..120 {
            scene.step(1.0 / 60.0);
        }
        assert!(
            scene.last_head_height < DAIS_TOP_Y + 0.90,
            "Full Ragdoll should collapse below upright height: {}",
            scene.last_head_height
        );

        scene.apply("mode", ControlInput::Choice(0));
        scene.apply("pd-stiffness", ControlInput::Slider(640.0));
        scene.apply("reset", ControlInput::Action);
        assert!(scene.last_head_height > DAIS_TOP_Y + 1.55);
    }
}
