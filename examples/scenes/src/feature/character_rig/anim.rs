//! Organic procedural locomotion clips, inertialized `BlendSpace1D` / `MotionDatabase` evaluation,
//! forearm twist redistribution, analytic Two-Bone Foot IK, distributed Look-At IK, and
//! deterministic 5-bone spring cloak simulation for `character-rig`.

use std::f32::consts::TAU;

use relic_anim::{
    BlendSpace1D, BoneTrack, Inertializer, LocalPose, LookAtBone, LookAtConfig, ModelPose,
    MotionDatabase, MotionQuery, PoseClip, Rig, SpringBoneChain, SpringBoneCollider,
    SpringBoneConfig, TrajectoryPredictor, TwoBoneIkConfig, apply_twist_bone, solve_look_at_chain,
    solve_two_bone_ik,
};
use relic_core::glam::{EulerRot, Quat, Vec2, Vec3};
use relic_core::{LoopMode, Scene, Skeleton, Transform};

use super::{
    ANKLE_HEIGHT, B_CAPE_0, B_CAPE_1, B_CAPE_2, B_CAPE_3, B_CAPE_4, B_CHEST, B_HEAD, B_HIPS,
    B_L_CALF, B_L_FOOT, B_L_FOREARM, B_L_THIGH, B_L_TWIST, B_L_UPPER_ARM, B_NECK, B_R_CALF,
    B_R_FOOT, B_R_FOREARM, B_R_THIGH, B_R_TWIST, B_R_UPPER_ARM, B_SPINE, BONE_COUNT, BONE_SPECS,
    stage_height, stage_normal,
};

#[derive(Clone, Copy)]
struct GaitSpec {
    duration: f32,
    stride_rad: f32,
    knee_lift_rad: f32,
    stance_knee_rad: f32,
    arm_swing_rad: f32,
    elbow_base_rad: f32,
    elbow_swing_rad: f32,
    bob_m: f32,
    sway_m: f32,
    lean_rad: f32,
    breath_rad: f32,
}

/// Builds a natural contra-lateral humanoid gait clip (`idle`, `walk`, or `run`).
///
/// Right-handed convention (`+X` right, `+Y` up, `+Z` forward, limbs pointing `-Y` in bind pose):
/// * `rot_x < 0` swings a downward limb forward (`+Z`); `rot_x > 0` swings it backward (`-Z`).
/// * Knee flexion (`calf`) folds the lower leg `-Z` (`rot_x > 0`).
/// * Elbow flexion (`forearm`) bends the forearm `+Z` (`rot_x < 0`).
/// * Upper-arm abduction (`rot_z < 0` on `-X` arm, `rot_z > 0` on `+X` arm) holds elbows clear of
///   the tunic waist for a natural athletic silhouette.
fn build_gait_clip(name: &str, rig: &Rig, spec: GaitSpec) -> PoseClip {
    const STEPS: usize = 24;
    let mut times = Vec::with_capacity(STEPS + 1);
    let mut hips_p = Vec::with_capacity(STEPS + 1);
    let mut hips_r = Vec::with_capacity(STEPS + 1);
    let mut spine_r = Vec::with_capacity(STEPS + 1);
    let mut chest_r = Vec::with_capacity(STEPS + 1);
    let mut l_thigh_r = Vec::with_capacity(STEPS + 1);
    let mut l_calf_r = Vec::with_capacity(STEPS + 1);
    let mut l_foot_r = Vec::with_capacity(STEPS + 1);
    let mut r_thigh_r = Vec::with_capacity(STEPS + 1);
    let mut r_calf_r = Vec::with_capacity(STEPS + 1);
    let mut r_foot_r = Vec::with_capacity(STEPS + 1);
    let mut l_arm_r = Vec::with_capacity(STEPS + 1);
    let mut l_fore_r = Vec::with_capacity(STEPS + 1);
    let mut r_arm_r = Vec::with_capacity(STEPS + 1);
    let mut r_fore_r = Vec::with_capacity(STEPS + 1);

    let hips_bind = rig.bind_transform(B_HIPS).position;
    // Offset initial phase by `-0.55 rad` so `t = 0.0` starts in a dynamic mid-stride pose rather
    // than feet side-by-side.
    let phase0 = -0.55_f32;

    for k in 0..=STEPS {
        let frac = k as f32 / STEPS as f32;
        let cyc = frac * TAU;
        let phase = cyc + phase0;
        times.push(frac * spec.duration);

        let s = phase.sin();
        let c = phase.cos();
        // Double-frequency vertical pelvis bounce: lowest at double-support (`|s| = 1`), highest
        // passing through single-leg mid-stance (`s = 0`).
        let bob = (phase * 2.0).cos() * spec.bob_m;
        // Weight shifts gently over the planted stance leg (`-X` leg is in stance when `c < 0`).
        let lateral_sway = c * spec.sway_m;
        hips_p.push(hips_bind + Vec3::new(lateral_sway, bob, 0.0));

        // Pelvis advances swinging hip (`+yaw` when `-X` thigh swings forward `s > 0`) plus subtle
        // Trendelenburg hip roll (`rot_z`).
        let pel_yaw = s * spec.stride_rad * 0.14;
        let pel_roll = -c * spec.stride_rad * 0.055;
        hips_r.push(Quat::from_euler(
            EulerRot::YXZ,
            pel_yaw,
            spec.lean_rad * 0.25,
            pel_roll,
        ));

        // Spine and chest counter-rotate smoothly against the pelvis + subtle breathing expansion.
        let breath = cyc.sin() * spec.breath_rad;
        spine_r.push(Quat::from_euler(
            EulerRot::YXZ,
            -pel_yaw * 0.65,
            spec.lean_rad * 0.45 + breath * 0.4,
            -pel_roll * 0.55,
        ));
        chest_r.push(Quat::from_euler(
            EulerRot::YXZ,
            -pel_yaw * 0.85,
            spec.lean_rad * 0.40 - breath * 0.6,
            -pel_roll * 0.45,
        ));

        // Leg helper: `u = sin(p)` (`+1` = front stride, `-1` = rear toe-off), `v = cos(p)`
        // (`> 0` = forward swing lifting off the floor, `< 0` = planted stance pushing back).
        let leg_angles = |u: f32, v: f32| -> (f32, f32, f32) {
            let swing = v.max(0.0);
            let stance = (-v).max(0.0);
            // Asymmetric thigh arc: slightly higher knee lift in front than hip extension behind,
            // plus extra thigh lift during mid-swing so the knee leads cleanly.
            let thigh_pitch = -u * spec.stride_rad - swing * swing * (spec.knee_lift_rad * 0.28);
            let knee_flex =
                spec.stance_knee_rad + swing.powf(1.35) * spec.knee_lift_rad + stance * 0.04;
            // Ankle pitch cancels residual leg inclination during stance and dorsiflexes on heel
            // strike (`u > 0`).
            let ankle_pitch = -(thigh_pitch + knee_flex) * 0.55 - u * spec.stride_rad * 0.16;
            (thigh_pitch, knee_flex, ankle_pitch)
        };

        let (lt_x, lc_x, lf_x) = leg_angles(s, c);
        let (rt_x, rc_x, rf_x) = leg_angles(-s, -c);

        l_thigh_r.push(Quat::from_euler(EulerRot::XYZ, lt_x, 0.0, -0.02));
        l_calf_r.push(Quat::from_rotation_x(lc_x));
        l_foot_r.push(Quat::from_rotation_x(lf_x));

        r_thigh_r.push(Quat::from_euler(EulerRot::XYZ, rt_x, 0.0, 0.02));
        r_calf_r.push(Quat::from_rotation_x(rc_x));
        r_foot_r.push(Quat::from_rotation_x(rf_x));

        // Contra-lateral arms: `-X` arm swings backward (`+rot_x`) when `-X` leg swings forward
        // (`s > 0`), abducted outward (`rot_z = -0.17` on `-X`, `+0.17` on `+X`) with natural
        // bent elbows and forearm twist (`rot_y`) to showcase DQS volume preservation!
        let l_fwd = (-s).max(0.0);
        let r_fwd = s.max(0.0);
        l_arm_r.push(Quat::from_euler(
            EulerRot::XYZ,
            s * spec.arm_swing_rad + 0.04,
            -0.06,
            -0.17 - breath * 0.25,
        ));
        l_fore_r.push(Quat::from_euler(
            EulerRot::XYZ,
            -(spec.elbow_base_rad + l_fwd * spec.elbow_swing_rad),
            0.22 + s * 0.72,
            0.05,
        ));

        r_arm_r.push(Quat::from_euler(
            EulerRot::XYZ,
            -s * spec.arm_swing_rad + 0.04,
            0.06,
            0.17 + breath * 0.25,
        ));
        r_fore_r.push(Quat::from_euler(
            EulerRot::XYZ,
            -(spec.elbow_base_rad + r_fwd * spec.elbow_swing_rad),
            -0.22 + s * 0.72,
            -0.05,
        ));
    }

    PoseClip::from_tracks(
        name,
        vec![
            BoneTrack::new(B_HIPS)
                .with_translations(times.clone(), hips_p)
                .with_rotations(times.clone(), hips_r),
            BoneTrack::new(B_SPINE).with_rotations(times.clone(), spine_r),
            BoneTrack::new(B_CHEST).with_rotations(times.clone(), chest_r),
            BoneTrack::new(B_L_THIGH).with_rotations(times.clone(), l_thigh_r),
            BoneTrack::new(B_L_CALF).with_rotations(times.clone(), l_calf_r),
            BoneTrack::new(B_L_FOOT).with_rotations(times.clone(), l_foot_r),
            BoneTrack::new(B_R_THIGH).with_rotations(times.clone(), r_thigh_r),
            BoneTrack::new(B_R_CALF).with_rotations(times.clone(), r_calf_r),
            BoneTrack::new(B_R_FOOT).with_rotations(times.clone(), r_foot_r),
            BoneTrack::new(B_L_UPPER_ARM).with_rotations(times.clone(), l_arm_r),
            BoneTrack::new(B_L_FOREARM).with_rotations(times.clone(), l_fore_r),
            BoneTrack::new(B_R_UPPER_ARM).with_rotations(times.clone(), r_arm_r),
            BoneTrack::new(B_R_FOREARM).with_rotations(times, r_fore_r),
        ],
    )
}

pub(super) struct StepParams {
    pub(super) dt: f32,
    pub(super) time: f32,
    pub(super) speed: f32,
    pub(super) wind: f32,
    pub(super) foot_ik: bool,
    pub(super) motion_match: bool,
    pub(super) orb_pos: Vec3,
}

pub(super) struct AnimRuntime {
    rig: Rig,
    clips: Vec<PoseClip>,
    blend_space: BlendSpace1D,
    motion_db: MotionDatabase,
    trajectory: TrajectoryPredictor,
    inertial: Inertializer,
    cape: SpringBoneChain,
    scratch_pose: LocalPose,
    raw_pose: LocalPose,
    prev_pose: LocalPose,
    prev_prev_pose: LocalPose,
    local_pose: LocalPose,
    prev_model: ModelPose,
    model_pose: ModelPose,
    mm_clip: usize,
    mm_time: f32,
    mm_search_accum: f32,
    last_motion_match: bool,
    last_dt: f32,
}

impl AnimRuntime {
    pub(super) fn new() -> Option<Self> {
        let mut builder = Rig::builder();
        for (i, &(name, parent, offset)) in BONE_SPECS.iter().enumerate() {
            let tf = Transform::from_xyz(offset[0], offset[1], offset[2]);
            let idx = match parent {
                None => builder.add_root(name, tf),
                Some(p) => builder.add_bone(name, p, tf),
            };
            if idx != i {
                return None;
            }
        }
        let rig = builder.build().ok()?;

        let idle = build_gait_clip(
            "idle",
            &rig,
            GaitSpec {
                duration: 2.4,
                stride_rad: 0.025,
                knee_lift_rad: 0.04,
                stance_knee_rad: 0.06,
                arm_swing_rad: 0.035,
                elbow_base_rad: 0.34,
                elbow_swing_rad: 0.04,
                bob_m: 0.008,
                sway_m: 0.012,
                lean_rad: 0.018,
                breath_rad: 0.032,
            },
        );
        let walk = build_gait_clip(
            "walk",
            &rig,
            GaitSpec {
                duration: 1.04,
                stride_rad: 0.38,
                knee_lift_rad: 0.62,
                stance_knee_rad: 0.08,
                arm_swing_rad: 0.38,
                elbow_base_rad: 0.36,
                elbow_swing_rad: 0.28,
                bob_m: 0.026,
                sway_m: 0.022,
                lean_rad: 0.055,
                breath_rad: 0.018,
            },
        );
        let run = build_gait_clip(
            "run",
            &rig,
            GaitSpec {
                duration: 0.66,
                stride_rad: 0.68,
                knee_lift_rad: 1.05,
                stance_knee_rad: 0.14,
                arm_swing_rad: 0.72,
                elbow_base_rad: 0.68,
                elbow_swing_rad: 0.42,
                bob_m: 0.048,
                sway_m: 0.024,
                lean_rad: 0.145,
                breath_rad: 0.024,
            },
        );
        let clips = vec![idle, walk, run];

        let blend_space = BlendSpace1D::new()
            .with_sample(0.0, 0)
            .with_sample(1.65, 1)
            .with_sample(3.8, 2);

        let mut db_builder =
            MotionDatabase::builder(B_HIPS, B_L_FOOT, B_R_FOOT).with_sample_fps(20.0);
        for (idx, clip) in clips.iter().enumerate() {
            db_builder.add_clip(idx, clip, LoopMode::Loop, &rig);
        }
        let motion_db = db_builder.build();

        let cape = SpringBoneChain::new(
            vec![B_CAPE_0, B_CAPE_1, B_CAPE_2, B_CAPE_3, B_CAPE_4],
            SpringBoneConfig::new()
                .with_stiffness(24.0)
                .with_damping(7.5)
                .with_gravity(Vec3::new(0.0, -9.2, -1.4))
                .with_max_cone_angle(1.05)
                .with_hit_radius(0.055),
        );

        let local_pose = LocalPose::from_rig(&rig);
        let mut model_pose = ModelPose::from_rig(&rig);
        model_pose.compute_from(&rig, &local_pose);

        Some(Self {
            scratch_pose: local_pose.clone(),
            raw_pose: local_pose.clone(),
            prev_pose: local_pose.clone(),
            prev_prev_pose: local_pose.clone(),
            local_pose,
            prev_model: model_pose.clone(),
            model_pose,
            rig,
            clips,
            blend_space,
            motion_db,
            trajectory: TrajectoryPredictor::new().with_half_lives(0.22, 0.14),
            inertial: Inertializer::new(BONE_COUNT, 0.10),
            cape,
            mm_clip: 1,
            mm_time: 0.0,
            mm_search_accum: 0.0,
            last_motion_match: false,
            last_dt: 1.0 / 60.0,
        })
    }

    pub(super) fn step(&mut self, p: StepParams, skeleton: &Skeleton, scene: &mut Scene) {
        let safe_dt = if p.dt.is_finite() && p.dt > 0.0 {
            p.dt.min(0.05)
        } else {
            1.0 / 60.0
        };

        if p.motion_match != self.last_motion_match {
            self.last_motion_match = p.motion_match;
            self.mm_search_accum = 1.0;
        }

        // 1. Base locomotion pose (BlendSpace1D or Motion Matching + Inertializer).
        if p.motion_match {
            let desired_vel = Vec2::new(0.0, p.speed);
            self.trajectory.step(safe_dt, desired_vel, 0.0);
            self.mm_search_accum += safe_dt;
            if self.mm_search_accum >= 0.18 {
                self.mm_search_accum = 0.0;
                let query = MotionQuery::from_poses_and_predictor(
                    &self.motion_db,
                    &self.rig,
                    &self.prev_model,
                    &self.model_pose,
                    self.last_dt,
                    &self.trajectory,
                    desired_vel,
                    0.0,
                );
                if let Some(hit) = self.motion_db.search(&query)
                    && (hit.clip_index != self.mm_clip || (hit.time - self.mm_time).abs() > 0.18)
                {
                    if let Some(clip) = self.clips.get(hit.clip_index) {
                        clip.sample_into(
                            &self.rig,
                            hit.time,
                            LoopMode::Loop,
                            &mut self.scratch_pose,
                        );
                        self.inertial.transition(
                            &self.prev_pose,
                            &self.prev_prev_pose,
                            self.last_dt,
                            &self.scratch_pose,
                        );
                    }
                    self.mm_clip = hit.clip_index;
                    self.mm_time = hit.time;
                }
            }
            if let Some(clip) = self.clips.get(self.mm_clip) {
                self.mm_time = (self.mm_time + safe_dt).rem_euclid(clip.duration.max(1e-4));
                clip.sample_into(&self.rig, self.mm_time, LoopMode::Loop, &mut self.raw_pose);
            }
        } else {
            self.blend_space.evaluate(
                safe_dt,
                p.speed,
                &self.rig,
                &self.clips,
                &mut self.scratch_pose,
                &mut self.raw_pose,
            );
        }

        self.local_pose.copy_from(&self.raw_pose);
        self.inertial
            .update_and_apply(safe_dt, &mut self.local_pose);
        self.prev_prev_pose.copy_from(&self.prev_pose);
        self.prev_pose.copy_from(&self.local_pose);
        self.last_dt = safe_dt;

        // 2. Forearm twist-bone redistribution (swing-twist).
        apply_twist_bone(
            &self.rig,
            &mut self.local_pose,
            B_L_FOREARM,
            B_L_TWIST,
            Vec3::NEG_Y,
            0.55,
        );
        apply_twist_bone(
            &self.rig,
            &mut self.local_pose,
            B_R_FOREARM,
            B_R_TWIST,
            Vec3::NEG_Y,
            0.55,
        );

        // 3. Forward kinematics.
        self.prev_model.clone_from(&self.model_pose);
        self.model_pose.compute_from(&self.rig, &self.local_pose);

        // 4. Analytic Two-Bone Foot IK onto the stepped/sloped stage floor with forward knee poles.
        if p.foot_ik {
            let l_tf = self.model_pose.transform(B_L_FOOT);
            let r_tf = self.model_pose.transform(B_R_FOOT);
            let l_pos = l_tf.position;
            let r_pos = r_tf.position;

            let l_terr = stage_height(l_pos.x, l_pos.z);
            let r_terr = stage_height(r_pos.x, r_pos.z);
            let l_clear = (l_pos.y - ANKLE_HEIGHT).max(0.0);
            let r_clear = (r_pos.y - ANKLE_HEIGHT).max(0.0);

            // Lift pelvis gently by the average terrain elevation minus a slight natural stance
            // cushion so the lower leg extends comfortably while the upper leg flexes cleanly onto
            // the terrace step.
            let hip_tf = self
                .local_pose
                .get(B_HIPS)
                .copied()
                .unwrap_or(Transform::IDENTITY);
            let hip_adj = (0.50 * (l_terr + r_terr) - 0.015).clamp(-0.04, 0.07);
            self.local_pose.set(
                B_HIPS,
                Transform {
                    position: hip_tf.position + Vec3::new(0.0, hip_adj, 0.0),
                    ..hip_tf
                },
            );
            self.model_pose.compute_from(&self.rig, &self.local_pose);

            let l_target = Vec3::new(l_pos.x, l_terr + ANKLE_HEIGHT + l_clear, l_pos.z);
            let r_target = Vec3::new(r_pos.x, r_terr + ANKLE_HEIGHT + r_clear, r_pos.z);

            let l_hip = self.model_pose.transform(B_L_THIGH).position;
            let r_hip = self.model_pose.transform(B_R_THIGH).position;

            let l_slope = Quat::from_rotation_arc(Vec3::Y, stage_normal(l_pos.x, l_pos.z));
            let r_slope = Quat::from_rotation_arc(Vec3::Y, stage_normal(r_pos.x, r_pos.z));
            let l_plant_w = (1.0 - l_clear / 0.06).clamp(0.0, 1.0);
            let r_plant_w = (1.0 - r_clear / 0.06).clamp(0.0, 1.0);
            let l_rot = l_tf.rotation.slerp(l_slope, l_plant_w * 0.75);
            let r_rot = r_tf.rotation.slerp(r_slope, r_plant_w * 0.75);

            // Pole targets strictly in front (`+Z`) of each hip so knees never splay sideways.
            let l_ik = TwoBoneIkConfig::new(
                B_L_THIGH,
                B_L_CALF,
                B_L_FOOT,
                l_target,
                l_hip + Vec3::new(-0.01, -0.36, 1.25),
            )
            .with_target_rotation(l_rot)
            .with_soft_extension(0.024);

            let r_ik = TwoBoneIkConfig::new(
                B_R_THIGH,
                B_R_CALF,
                B_R_FOOT,
                r_target,
                r_hip + Vec3::new(0.01, -0.36, 1.25),
            )
            .with_target_rotation(r_rot)
            .with_soft_extension(0.024);

            solve_two_bone_ik(&self.rig, &mut self.local_pose, &mut self.model_pose, &l_ik);
            solve_two_bone_ik(&self.rig, &mut self.local_pose, &mut self.model_pose, &r_ik);
        }

        // 5. Distributed Look-At IK across spine -> chest -> neck -> head tracking the wisp.
        let look_chain = [
            LookAtBone::new(B_SPINE, 0.14, 0.22, 0.14),
            LookAtBone::new(B_CHEST, 0.20, 0.28, 0.18),
            LookAtBone::new(B_NECK, 0.30, 0.42, 0.28),
            LookAtBone::new(B_HEAD, 0.36, 0.68, 0.44),
        ];
        let look_cfg = LookAtConfig::new().with_axes(Vec3::Z, Vec3::Y);
        solve_look_at_chain(
            &self.rig,
            &mut self.local_pose,
            &mut self.model_pose,
            &look_chain,
            p.orb_pos,
            &look_cfg,
        );

        // 6. Deterministic Spring Bones for the 5-bone pleated velvet cloak against torso & leg
        //    capsules so the cloak billows back without penetrating the tunic skirt or thighs.
        let gust = (p.time * 2.1).sin() * 0.32 + (p.time * 3.7).cos() * 0.18;
        let wind_vec = Vec3::new(
            p.wind * 2.8 * gust,
            p.wind * 0.85,
            -(0.9 + p.wind * (4.6 + p.speed * 1.15)),
        );
        self.cape.config_mut().wind = wind_vec;

        let torso_a = self.model_pose.transform(B_HIPS).position - Vec3::new(0.0, 0.08, 0.0);
        let torso_b = self.model_pose.transform(B_CHEST).position + Vec3::new(0.0, 0.10, 0.0);
        let l_th = self.model_pose.transform(B_L_THIGH).position;
        let l_kn = self.model_pose.transform(B_L_CALF).position;
        let r_th = self.model_pose.transform(B_R_THIGH).position;
        let r_kn = self.model_pose.transform(B_R_CALF).position;
        let colliders = [
            SpringBoneCollider::capsule(torso_a, torso_b, 0.18),
            SpringBoneCollider::capsule(l_th, l_kn, 0.105),
            SpringBoneCollider::capsule(r_th, r_kn, 0.105),
        ];
        self.cape.step(
            safe_dt,
            &self.rig,
            &mut self.local_pose,
            &mut self.model_pose,
            &colliders,
        );

        // 7. Write final solved pose into Scene's Skeleton nodes.
        self.model_pose.apply_to_scene(&self.rig, skeleton, scene);
    }
}
