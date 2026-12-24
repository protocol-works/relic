//! Inertialized `AnimStateMachine<LocomotionState>` + `BlendSpace1D` / `MotionDatabase`
//! evaluation, stride warping, forearm twist redistribution, analytic Two-Bone Foot IK onto stone
//! steps, distributed Look-At IK, and deterministic 5-bone spring cloak simulation.

mod clips;

use relic_anim::math::{decay_spring_damper_exact_f32, wrap_angle_pi};
use relic_anim::{
    AnimParams, AnimStateMachine, AnimStateSource, BlendSpace1D, Inertializer, LocalPose,
    LookAtBone, LookAtConfig, ModelPose, MotionDatabase, MotionQuery, PoseClip, Rig,
    SpringBoneChain, SpringBoneCollider, SpringBoneConfig, StrideWarpConfig, TrajectoryPredictor,
    TransitionKind, TwoBoneIkConfig, apply_stride_warp, apply_twist_bone, solve_look_at_chain,
    solve_two_bone_ik,
};
use relic_core::glam::{Quat, Vec2, Vec3};
use relic_core::{LoopMode, Scene, Skeleton, Transform};

use self::clips::{CLIP_CLIMB, CLIP_IDLE, CLIP_RUN, CLIP_WALK, build_locomotion_clips};
use super::path::{LocomotionState, PatrolPath, stage_height, stage_normal};
use super::{
    ANKLE_HEIGHT, B_CAPE_0, B_CAPE_1, B_CAPE_2, B_CAPE_3, B_CAPE_4, B_CHEST, B_HEAD, B_HIPS,
    B_L_CALF, B_L_FOOT, B_L_FOREARM, B_L_THIGH, B_L_TWIST, B_NECK, B_R_CALF, B_R_FOOT, B_R_FOREARM,
    B_R_THIGH, B_R_TWIST, B_SPINE, BONE_COUNT, BONE_SPECS, DEFAULT_SPEED, PatrolMode,
};

const NOMINAL_WALK_SPEED: f32 = 0.96;
const NOMINAL_CLIMB_SPEED: f32 = 0.61;
const NOMINAL_RUN_SPEED: f32 = 2.05;
const MAX_COMFORT_LEG_REACH: f32 = 0.834;

/// Computes the world-space position of the guiding golden astrolabe wisp slightly ahead, inward
/// toward the courtyard center, and cameraward of the character so Look-At IK frames his glowing
/// eyes naturally without ever occluding his shoulder pauldron or chest.
pub(super) fn wisp_world_pos(char_pos: Vec3, char_yaw: f32, time: f32) -> Vec3 {
    let fwd = Vec3::new(char_yaw.sin(), 0.0, char_yaw.cos());
    let inward = Vec3::new(-char_pos.x * 0.42, 0.0, 0.55);
    let lead_dir = (fwd * 0.72 + inward).try_normalize().unwrap_or(Vec3::Z);
    let orbit = Vec3::new(
        (time * 1.12).sin() * 0.18,
        0.14 + (time * 1.75).sin() * 0.06,
        (time * 0.92).cos() * 0.12,
    );
    char_pos + Vec3::new(0.0, 1.48, 0.0) + lead_dir * 0.96 + orbit
}

pub(super) struct StepParams {
    pub(super) dt: f32,
    pub(super) advance_patrol: bool,
    pub(super) time: f32,
    pub(super) speed: f32,
    pub(super) wind: f32,
    pub(super) foot_ik: bool,
    pub(super) motion_match: bool,
    pub(super) patrol_mode: PatrolMode,
}

/// Live telemetry surfaced directly in the Inspector readouts.
#[derive(Clone, Copy, Debug)]
pub(super) struct AnimTelemetry {
    pub(super) active_state: LocomotionState,
    pub(super) prev_state: LocomotionState,
    pub(super) transitioning: bool,
    pub(super) inertial_pct: f32,
    pub(super) ground_speed: f32,
    pub(super) terrain_y: f32,
    pub(super) left_sole_y: f32,
    pub(super) right_sole_y: f32,
    pub(super) orb_pos: Vec3,
}

impl Default for AnimTelemetry {
    fn default() -> Self {
        Self {
            active_state: LocomotionState::Walk,
            prev_state: LocomotionState::Idle,
            transitioning: false,
            inertial_pct: 0.0,
            ground_speed: NOMINAL_WALK_SPEED,
            terrain_y: 0.0,
            left_sole_y: 0.0,
            right_sole_y: 0.0,
            orb_pos: Vec3::new(0.8, 1.6, 0.9),
        }
    }
}

pub(super) struct AnimRuntime {
    rig: Rig,
    clips: Vec<PoseClip>,
    fsm: AnimStateMachine<LocomotionState>,
    motion_db: MotionDatabase,
    trajectory: TrajectoryPredictor,
    mm_inertial: Inertializer,
    cape: SpringBoneChain,
    path: PatrolPath,
    patrol_u: f32,
    manual_s: f32,
    character_pos: Vec3,
    character_yaw: f32,
    character_yaw_vel: f32,
    hips_y: f32,
    hips_y_vel: f32,
    last_from_state: LocomotionState,
    peak_transition_angle: f32,
    scratch_pose: LocalPose,
    raw_pose: LocalPose,
    prev_pose: LocalPose,
    prev_prev_pose: LocalPose,
    local_pose: LocalPose,
    prev_char_model: ModelPose,
    char_model: ModelPose,
    model_pose: ModelPose,
    mm_clip: usize,
    mm_time: f32,
    mm_search_accum: f32,
    last_motion_match: bool,
    last_dt: f32,
    telemetry: AnimTelemetry,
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
        let (_humanoid, clips) = build_locomotion_clips(&rig);

        let walk_blend = BlendSpace1D::new()
            .with_sample(0.0, CLIP_IDLE)
            .with_sample(NOMINAL_WALK_SPEED, CLIP_WALK)
            .with_sample(NOMINAL_RUN_SPEED, CLIP_RUN);
        let run_blend = BlendSpace1D::new()
            .with_sample(NOMINAL_WALK_SPEED * 0.7, CLIP_WALK)
            .with_sample(NOMINAL_RUN_SPEED, CLIP_RUN);

        let fsm = AnimStateMachine::new(
            &rig,
            LocomotionState::Walk,
            AnimStateSource::Blend1D(walk_blend),
        )
        .with_state(
            LocomotionState::Idle,
            AnimStateSource::looping_clip(CLIP_IDLE),
        )
        .with_state(
            LocomotionState::Climb,
            AnimStateSource::looping_clip(CLIP_CLIMB),
        )
        .with_state(LocomotionState::Run, AnimStateSource::Blend1D(run_blend));

        let mut db_builder =
            MotionDatabase::builder(B_HIPS, B_L_FOOT, B_R_FOOT).with_sample_fps(20.0);
        for (idx, clip) in clips.iter().enumerate() {
            db_builder.add_clip(idx, clip, LoopMode::Loop, &rig);
        }
        let motion_db = db_builder.build();

        let cape = SpringBoneChain::new(
            vec![B_CAPE_0, B_CAPE_1, B_CAPE_2, B_CAPE_3, B_CAPE_4],
            SpringBoneConfig::new()
                .with_stiffness(25.0)
                .with_damping(7.6)
                .with_gravity(Vec3::new(0.0, -9.2, 0.0))
                .with_max_cone_angle(1.05)
                .with_hit_radius(0.055),
        );

        let path = PatrolPath::new();
        let start = path.sample_schedule(0.0);
        let start_y = stage_height(start.xz.x, start.xz.y);
        let start_yaw = start.tangent.x.atan2(start.tangent.y);

        let local_pose = LocalPose::from_rig(&rig);
        let mut model_pose = ModelPose::from_rig(&rig);
        model_pose.compute_from(&rig, &local_pose);

        Some(Self {
            scratch_pose: local_pose.clone(),
            raw_pose: local_pose.clone(),
            prev_pose: local_pose.clone(),
            prev_prev_pose: local_pose.clone(),
            local_pose,
            prev_char_model: model_pose.clone(),
            char_model: model_pose.clone(),
            model_pose,
            rig,
            clips,
            fsm,
            motion_db,
            trajectory: TrajectoryPredictor::new().with_half_lives(0.20, 0.14),
            mm_inertial: Inertializer::new(BONE_COUNT, 0.11),
            cape,
            path,
            patrol_u: 0.0,
            manual_s: 0.0,
            character_pos: Vec3::new(start.xz.x, start_y, start.xz.y),
            character_yaw: start_yaw,
            character_yaw_vel: 0.0,
            hips_y: start_y,
            hips_y_vel: 0.0,
            last_from_state: LocomotionState::Idle,
            peak_transition_angle: 0.25,
            mm_clip: CLIP_WALK,
            mm_time: 0.0,
            mm_search_accum: 0.0,
            last_motion_match: false,
            last_dt: 1.0 / 60.0,
            telemetry: AnimTelemetry::default(),
        })
    }

    pub(super) fn telemetry(&self) -> AnimTelemetry {
        self.telemetry
    }

    pub(super) fn step(&mut self, p: StepParams, skeleton: &Skeleton, scene: &mut Scene) {
        let safe_dt = if p.dt.is_finite() && p.dt > 0.0 {
            p.dt.min(0.05)
        } else {
            1.0 / 60.0
        };
        let speed_scale = (p.speed / DEFAULT_SPEED).max(0.0);
        let patrol_dt = if p.advance_patrol { safe_dt } else { 0.0 };

        // 1. Advance closed courtyard patrol cursor & determine target LocomotionState.
        let (target_xz, target_tan, ground_speed, desired_state) = match p.patrol_mode {
            PatrolMode::AutoPatrol => {
                if speed_scale <= 0.03 {
                    let cur = self.path.sample_schedule(self.patrol_u);
                    (cur.xz, cur.tangent, 0.0, LocomotionState::Idle)
                } else {
                    self.patrol_u += patrol_dt * speed_scale;
                    let cur = self.path.sample_schedule(self.patrol_u);
                    (
                        cur.xz,
                        cur.tangent,
                        cur.ground_speed * speed_scale,
                        cur.state,
                    )
                }
            }
            PatrolMode::Manual(manual_state) => {
                let nominal = match manual_state {
                    LocomotionState::Idle => 0.0,
                    LocomotionState::Walk => NOMINAL_WALK_SPEED,
                    LocomotionState::Climb => NOMINAL_CLIMB_SPEED,
                    LocomotionState::Run => NOMINAL_RUN_SPEED,
                };
                let min_scale = if manual_state == LocomotionState::Idle {
                    0.0
                } else {
                    0.25
                };
                let spd = nominal * speed_scale.max(min_scale);
                self.manual_s = (self.manual_s + patrol_dt * spd).rem_euclid(self.path.total_len());
                let (xz, tan) = self.path.position_and_tangent(self.manual_s);
                (xz, tan, spd, manual_state)
            }
        };

        let goal_yaw = target_tan.x.atan2(target_tan.y);
        if patrol_dt > 0.0 {
            let yaw_err = wrap_angle_pi(self.character_yaw - goal_yaw);
            let (off, vel) =
                decay_spring_damper_exact_f32(yaw_err, self.character_yaw_vel, 0.085, patrol_dt);
            self.character_yaw = wrap_angle_pi(goal_yaw + off);
            self.character_yaw_vel = vel;
        } else if p.patrol_mode != PatrolMode::AutoPatrol {
            let (_, tan) = self.path.position_and_tangent(self.manual_s);
            self.character_yaw = tan.x.atan2(tan.y);
        }

        let base_terrain_y = stage_height(target_xz.x, target_xz.y);
        self.character_pos = Vec3::new(target_xz.x, base_terrain_y, target_xz.y);

        if p.patrol_mode == PatrolMode::AutoPatrol {
            self.manual_s = self.nearest_arc_s(target_xz);
        }

        // 2. Evaluate AnimStateMachine<LocomotionState> (or MotionDatabase + Inertializer).
        if desired_state != self.fsm.current_state() {
            self.last_from_state = self.fsm.current_state();
            let hl = match desired_state {
                LocomotionState::Idle => 0.14,
                LocomotionState::Climb => 0.12,
                LocomotionState::Walk | LocomotionState::Run => 0.11,
            };
            let _ = self.fsm.transition_to(
                desired_state,
                TransitionKind::Inertialized { half_life: hl },
            );
            self.peak_transition_angle = 0.05;
        }

        if p.motion_match != self.last_motion_match {
            self.last_motion_match = p.motion_match;
            self.mm_search_accum = 1.0;
        }

        let anim_dt = if p.advance_patrol {
            safe_dt * speed_scale.clamp(0.45, 1.85)
        } else {
            0.0
        };

        let displayed_state = if p.motion_match {
            self.evaluate_motion_matching(safe_dt, anim_dt, ground_speed, desired_state)
        } else {
            let step_dt = anim_dt.max(if self.fsm.is_transitioning() {
                safe_dt
            } else {
                0.0
            });
            self.fsm.step(
                step_dt,
                AnimParams::from_scalar(ground_speed),
                &self.rig,
                &self.clips,
                &mut self.local_pose,
            );
            let cur_ang = max_inertial_angle(self.fsm.inertializer());
            if cur_ang > self.peak_transition_angle {
                self.peak_transition_angle = cur_ang;
            }
            self.fsm.current_state()
        };

        self.prev_prev_pose.copy_from(&self.prev_pose);
        self.prev_pose.copy_from(&self.local_pose);
        self.last_dt = safe_dt;

        // 3. Forearm twist-bone redistribution (swing-twist) + character-local Stride Warping.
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

        self.prev_char_model.copy_from(&self.char_model);
        self.char_model.compute_from(&self.rig, &self.local_pose);

        if ground_speed > 0.06 {
            let nominal_spd = match displayed_state {
                LocomotionState::Idle | LocomotionState::Walk => NOMINAL_WALK_SPEED,
                LocomotionState::Climb => NOMINAL_CLIMB_SPEED,
                LocomotionState::Run => NOMINAL_RUN_SPEED,
            };
            let rate = speed_scale.clamp(0.45, 1.85);
            let stride_scale = (ground_speed / (nominal_spd * rate)).clamp(0.45, 1.30);
            let warp = StrideWarpConfig::new(
                B_HIPS,
                [B_L_THIGH, B_L_CALF, B_L_FOOT],
                [B_R_THIGH, B_R_CALF, B_R_FOOT],
                stride_scale,
            );
            apply_stride_warp(&self.rig, &mut self.local_pose, &mut self.char_model, &warp);
        }

        // 4. World-space root placement, damped `hips_y` pelvis tracking & Two-Bone Foot IK.
        let (left_sole_y, right_sole_y) =
            self.solve_world_placement_and_foot_ik(safe_dt, base_terrain_y, p.foot_ik);

        // 5. Distributed Look-At IK across spine -> chest -> neck -> head tracking the wisp.
        let orb_pos = wisp_world_pos(self.character_pos, self.character_yaw, p.time);
        let look_chain = [
            LookAtBone::new(B_SPINE, 0.14, 0.22, 0.14),
            LookAtBone::new(B_CHEST, 0.20, 0.28, 0.18),
            LookAtBone::new(B_NECK, 0.30, 0.42, 0.28),
            LookAtBone::new(B_HEAD, 0.36, 0.68, 0.44),
        ];
        solve_look_at_chain(
            &self.rig,
            &mut self.local_pose,
            &mut self.model_pose,
            &look_chain,
            orb_pos,
            &LookAtConfig::new().with_axes(Vec3::Z, Vec3::Y),
        );

        // 6. World-space deterministic Spring Bones for the 5-bone pleated velvet cloak.
        self.step_cloak_springs(safe_dt, p.time, p.wind, ground_speed);

        // 7. Write final solved world-space pose into Scene's Skeleton nodes & update telemetry.
        self.model_pose.apply_to_scene(&self.rig, skeleton, scene);

        let active_inertial = if p.motion_match {
            &self.mm_inertial
        } else {
            self.fsm.inertializer()
        };
        let cur_angle = max_inertial_angle(active_inertial);
        let inertial_pct = if active_inertial.is_settled() || self.peak_transition_angle <= 1e-4 {
            0.0
        } else {
            ((cur_angle / self.peak_transition_angle) * 100.0).clamp(0.0, 100.0)
        };

        self.telemetry = AnimTelemetry {
            active_state: displayed_state,
            prev_state: self.last_from_state,
            transitioning: inertial_pct >= 2.0,
            inertial_pct,
            ground_speed,
            terrain_y: base_terrain_y,
            left_sole_y,
            right_sole_y,
            orb_pos,
        };
    }

    fn evaluate_motion_matching(
        &mut self,
        safe_dt: f32,
        anim_dt: f32,
        ground_speed: f32,
        desired_state: LocomotionState,
    ) -> LocomotionState {
        let desired_vel = Vec2::new(0.0, ground_speed);
        self.trajectory.step(safe_dt, desired_vel, 0.0);
        self.mm_search_accum += safe_dt;
        if self.mm_search_accum >= 0.16 {
            self.mm_search_accum = 0.0;
            let query = MotionQuery::from_poses_and_predictor(
                &self.motion_db,
                &self.rig,
                &self.prev_char_model,
                &self.char_model,
                self.last_dt,
                &self.trajectory,
                desired_vel,
                0.0,
            );
            let target_hit = self.motion_db.search(&query).map(|mut h| {
                if desired_state == LocomotionState::Climb && ground_speed > 0.15 {
                    h.clip_index = CLIP_CLIMB;
                }
                h
            });
            if let Some(hit) = target_hit
                && (hit.clip_index != self.mm_clip || (hit.time - self.mm_time).abs() > 0.18)
            {
                self.last_from_state = state_for_clip(self.mm_clip);
                if let Some(clip) = self.clips.get(hit.clip_index) {
                    clip.sample_into(&self.rig, hit.time, LoopMode::Loop, &mut self.scratch_pose);
                    self.mm_inertial.transition(
                        &self.prev_pose,
                        &self.prev_prev_pose,
                        self.last_dt,
                        &self.scratch_pose,
                    );
                    self.peak_transition_angle = max_inertial_angle(&self.mm_inertial).max(0.05);
                }
                self.mm_clip = hit.clip_index;
                self.mm_time = hit.time;
            }
        }
        if let Some(clip) = self.clips.get(self.mm_clip) {
            self.mm_time = (self.mm_time + anim_dt).rem_euclid(clip.duration.max(1e-4));
            clip.sample_into(&self.rig, self.mm_time, LoopMode::Loop, &mut self.raw_pose);
        }
        self.local_pose.copy_from(&self.raw_pose);
        self.mm_inertial
            .update_and_apply(safe_dt, &mut self.local_pose);
        state_for_clip(self.mm_clip)
    }

    fn solve_world_placement_and_foot_ik(
        &mut self,
        safe_dt: f32,
        base_terrain_y: f32,
        foot_ik: bool,
    ) -> (f32, f32) {
        let root_rot = Quat::from_rotation_y(self.character_yaw);
        let fwd_world = root_rot * Vec3::Z;

        let l_local_foot = self.char_model.transform(B_L_FOOT).position;
        let r_local_foot = self.char_model.transform(B_R_FOOT).position;
        let l_clear = (l_local_foot.y - ANKLE_HEIGHT).max(0.0);
        let r_clear = (r_local_foot.y - ANKLE_HEIGHT).max(0.0);

        let root_xz = Vec3::new(self.character_pos.x, 0.0, self.character_pos.z);
        let l_world_xz = root_xz + root_rot * Vec3::new(l_local_foot.x, 0.0, l_local_foot.z);
        let r_world_xz = root_xz + root_rot * Vec3::new(r_local_foot.x, 0.0, r_local_foot.z);

        let l_terr = boot_support_height(l_world_xz, fwd_world, l_clear);
        let r_terr = boot_support_height(r_world_xz, fwd_world, r_clear);

        let l_stance = (1.0 - l_clear / 0.055).clamp(0.0, 1.0);
        let r_stance = (1.0 - r_clear / 0.055).clamp(0.0, 1.0);

        let target_hips_y = if foot_ik {
            let (low_t, low_w, high_t, high_w) = if l_terr <= r_terr {
                (l_terr, l_stance, r_terr, r_stance)
            } else {
                (r_terr, r_stance, l_terr, l_stance)
            };
            let step_diff = high_t - low_t;
            let climb_blend = if low_w > 0.08 {
                0.22 * high_w * (1.0 - 0.65 * low_w)
            } else {
                1.0 - low_w * 8.0
            }
            .clamp(0.0, 1.0);
            let stance_crouch = 0.018 + (step_diff * 0.22).min(0.036);
            low_t + step_diff * climb_blend - stance_crouch
        } else {
            base_terrain_y
        };

        let (off_y, vel_y) = decay_spring_damper_exact_f32(
            self.hips_y - target_hips_y,
            self.hips_y_vel,
            0.075,
            safe_dt,
        );
        self.hips_y = target_hips_y + off_y;
        self.hips_y_vel = vel_y;

        let hip_local = self
            .local_pose
            .get(B_HIPS)
            .copied()
            .unwrap_or(Transform::IDENTITY);
        self.local_pose.set(
            B_HIPS,
            Transform {
                position: Vec3::new(self.character_pos.x, self.hips_y, self.character_pos.z)
                    + root_rot * hip_local.position,
                rotation: (root_rot * hip_local.rotation).normalize(),
                ..hip_local
            },
        );
        self.model_pose.compute_from(&self.rig, &self.local_pose);

        if !foot_ik {
            return (
                self.model_pose.transform(B_L_FOOT).position.y - ANKLE_HEIGHT,
                self.model_pose.transform(B_R_FOOT).position.y - ANKLE_HEIGHT,
            );
        }

        let l_target = Vec3::new(l_world_xz.x, l_terr + ANKLE_HEIGHT + l_clear, l_world_xz.z);
        let r_target = Vec3::new(r_world_xz.x, r_terr + ANKLE_HEIGHT + r_clear, r_world_xz.z);

        let l_hip_pre = self.model_pose.transform(B_L_THIGH).position;
        let r_hip_pre = self.model_pose.transform(B_R_THIGH).position;
        let l_excess = ((l_hip_pre.distance(l_target) - MAX_COMFORT_LEG_REACH) * l_stance).max(0.0);
        let r_excess = ((r_hip_pre.distance(r_target) - MAX_COMFORT_LEG_REACH) * r_stance).max(0.0);
        let drop = l_excess.max(r_excess);
        if drop > 1e-4
            && let Some(hip_slot) = self.local_pose.get_mut(B_HIPS)
        {
            hip_slot.position.y -= drop;
            self.hips_y -= drop * 0.65;
            self.model_pose.compute_from(&self.rig, &self.local_pose);
        }

        let l_tf = self.model_pose.transform(B_L_FOOT);
        let r_tf = self.model_pose.transform(B_R_FOOT);
        let l_hip = self.model_pose.transform(B_L_THIGH).position;
        let r_hip = self.model_pose.transform(B_R_THIGH).position;

        let l_slope = Quat::from_rotation_arc(Vec3::Y, stage_normal(l_world_xz.x, l_world_xz.z));
        let r_slope = Quat::from_rotation_arc(Vec3::Y, stage_normal(r_world_xz.x, r_world_xz.z));
        let l_rot = l_tf.rotation.slerp(l_slope * root_rot, l_stance * 0.80);
        let r_rot = r_tf.rotation.slerp(r_slope * root_rot, r_stance * 0.80);

        let l_pole = l_hip + root_rot * Vec3::new(-0.02, -0.34, 1.25);
        let r_pole = r_hip + root_rot * Vec3::new(0.02, -0.34, 1.25);

        let l_ik = TwoBoneIkConfig::new(B_L_THIGH, B_L_CALF, B_L_FOOT, l_target, l_pole)
            .with_target_rotation(l_rot)
            .with_soft_extension(0.020);
        let r_ik = TwoBoneIkConfig::new(B_R_THIGH, B_R_CALF, B_R_FOOT, r_target, r_pole)
            .with_target_rotation(r_rot)
            .with_soft_extension(0.020);

        let _ = solve_two_bone_ik(&self.rig, &mut self.local_pose, &mut self.model_pose, &l_ik);
        let _ = solve_two_bone_ik(&self.rig, &mut self.local_pose, &mut self.model_pose, &r_ik);

        (
            self.model_pose.transform(B_L_FOOT).position.y - ANKLE_HEIGHT,
            self.model_pose.transform(B_R_FOOT).position.y - ANKLE_HEIGHT,
        )
    }

    fn step_cloak_springs(&mut self, safe_dt: f32, time: f32, wind: f32, ground_speed: f32) {
        let root_rot = Quat::from_rotation_y(self.character_yaw);
        let fwd_world = root_rot * Vec3::Z;
        let right_world = root_rot * Vec3::X;
        let gust = (time * 2.1).sin() * 0.32 + (time * 3.7).cos() * 0.18;
        let ambient_breeze = Vec3::new(-0.35, 0.18, -0.55) * wind;
        let trail_wind = -fwd_world * (0.75 + wind * 3.8 + ground_speed * 1.55)
            + right_world * (wind * 2.2 * gust);
        self.cape.config_mut().wind =
            ambient_breeze + trail_wind + Vec3::Y * (wind * 0.55 + ground_speed * 0.22);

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
    }

    fn nearest_arc_s(&self, target_xz: Vec2) -> f32 {
        let mut best_s = 0.0_f32;
        let mut best_d2 = f32::MAX;
        let steps = 96usize;
        let total = self.path.total_len();
        for i in 0..steps {
            let s = (i as f32 / steps as f32) * total;
            let (p, _) = self.path.position_and_tangent(s);
            let d2 = p.distance_squared(target_xz);
            if d2 < best_d2 {
                best_d2 = d2;
                best_s = s;
            }
        }
        best_s
    }
}

#[inline]
fn boot_support_height(ankle_xz: Vec3, fwd_world: Vec3, swing_clear: f32) -> f32 {
    let h_ankle = stage_height(ankle_xz.x, ankle_xz.z);
    if swing_clear > 0.045 {
        let toe = ankle_xz + fwd_world * 0.085;
        let h_toe = stage_height(toe.x, toe.z);
        let w = ((swing_clear - 0.045) / 0.040).clamp(0.0, 1.0);
        h_ankle + (h_toe.max(h_ankle) - h_ankle) * w
    } else {
        h_ankle
    }
}

#[inline]
const fn state_for_clip(clip_index: usize) -> LocomotionState {
    match clip_index {
        CLIP_IDLE => LocomotionState::Idle,
        CLIP_CLIMB => LocomotionState::Climb,
        CLIP_RUN => LocomotionState::Run,
        _ => LocomotionState::Walk,
    }
}

#[inline]
fn max_inertial_angle(inertial: &Inertializer) -> f32 {
    let mut max_sq = 0.0_f32;
    for b in inertial.bone_states() {
        max_sq = max_sq
            .max(b.rot_offset_axis_angle.length_squared() + b.pos_offset.length_squared() * 4.0);
    }
    max_sq.sqrt()
}
