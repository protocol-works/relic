//! One-call [`HumanoidAnimator`] controller combining [`HumanoidRig`], [`AnimStateMachine`],
//! [`Inertializer`], terrain Two-Bone Foot IK with damped pelvis height tracking, distributed
//! Look-At IK, automatic forearm twist redistribution, and optional [`SpringBoneChain`]s.

mod contact;
mod gaze;

use glam::{Mat4, Quat, Vec3};
use relic_core::math::smoothstep;
use relic_core::{DualQuat, LoopMode, Scene, Skeleton, Transform};

use crate::clip::PoseClip;
use crate::foot::Leg;
use crate::graph::{AnimParams, AnimStateMachine, AnimStateSource, TransitionKind};
use crate::humanoid::{HumanoidBone, HumanoidRig, Side};
use crate::ik::{TwoBoneIkConfig, solve_two_bone_ik};
use crate::inertialize::Inertializer;
use crate::math::{decay_spring_damper_exact_f32, safe_normalize_quat};
use crate::pose::{BoneMask, LocalPose, ModelPose};
use crate::rig::Rig;
use crate::secondary::{SpringBoneChain, SpringBoneCollider, apply_twist_bone};
use contact::FootContact;
use gaze::Gaze;

#[derive(Clone, Debug)]
struct UpperBodyOverlay {
    clip_index: usize,
    loop_mode: LoopMode,
    weight: f32,
    cursor_time: f32,
    fade: Fade,
}

/// Coming in or going out, with the current share of the overlay.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Fade {
    In(f32),
    Out(f32),
}

impl Fade {
    /// Seconds for a full fade.
    const TIME: f32 = 0.22;

    const fn level(self) -> f32 {
        match self {
            Self::In(level) | Self::Out(level) => level,
        }
    }

    /// Next step of the fade; `None` once the overlay is gone.
    fn advance(self, dt: f32) -> Option<Self> {
        let step = dt / Self::TIME;
        match self {
            Self::In(level) => Some(Self::In((level + step).min(1.0))),
            Self::Out(level) if level > step => Some(Self::Out(level - step)),
            Self::Out(_) => None,
        }
    }
}

/// High-level, zero-steady-state-allocation character animation controller wrapping
/// [`HumanoidRig`], [`AnimStateMachine`], [`Inertializer`], terrain Two-Bone Foot IK, distributed
/// Look-At IK, forearm twist helpers, and [`SpringBoneChain`] secondary dynamics.
#[derive(Clone, Debug)]
pub struct HumanoidAnimator<S> {
    humanoid: HumanoidRig,
    clips: Vec<PoseClip>,
    state_machine: AnimStateMachine<S>,
    upper_body_mask: BoneMask,
    overlay: Option<UpperBodyOverlay>,
    spring_chains: Vec<SpringBoneChain>,
    extra_colliders: Vec<SpringBoneCollider>,
    local_pose: LocalPose,
    overlay_pose: LocalPose,
    char_model_pose: ModelPose,
    model_pose: ModelPose,
    position: Vec3,
    prev_position: Vec3,
    yaw: f32,
    pelvis_y: f32,
    pelvis_y_vel: f32,
    pelvis_half_life: f32,
    ankle_height: f32,
    max_comfort_leg_reach: f32,
    twist_weight: f32,
    gaze: Gaze,
    foot_ik_enabled: bool,
    foot_lock_enabled: bool,
    legs: [Option<Leg>; 2],
    contacts: [FootContact; 2],
    clamp_anatomy: bool,
    has_stepped: bool,
}

impl<S: Copy + Eq> HumanoidAnimator<S> {
    /// Creates a new [`HumanoidAnimator`] starting in `(initial_state, initial_source)`.
    pub fn new(
        humanoid: HumanoidRig,
        clips: Vec<PoseClip>,
        initial_state: S,
        initial_source: AnimStateSource,
    ) -> Self {
        let rig = humanoid.rig();
        let state_machine = AnimStateMachine::new(rig, initial_state, initial_source);
        let local_pose = LocalPose::from_rig(rig);
        let overlay_pose = local_pose.clone();
        let char_model_pose = ModelPose::from_rig(rig);
        let model_pose = char_model_pose.clone();
        let upper_body_mask = humanoid.upper_body_mask();
        let ankle_height = humanoid.bind_ankle_height();
        let legs = Side::ALL.map(|side| Leg::measure(&humanoid, side));
        let max_comfort_leg_reach = compute_max_comfort_leg_reach(&humanoid);

        Self {
            humanoid,
            clips,
            state_machine,
            upper_body_mask,
            overlay: None,
            spring_chains: Vec::new(),
            extra_colliders: Vec::new(),
            local_pose,
            overlay_pose,
            char_model_pose,
            model_pose,
            position: Vec3::ZERO,
            prev_position: Vec3::ZERO,
            yaw: 0.0,
            pelvis_y: 0.0,
            pelvis_y_vel: 0.0,
            pelvis_half_life: 0.075,
            ankle_height,
            max_comfort_leg_reach,
            twist_weight: 0.55,
            gaze: Gaze::new(),
            foot_ik_enabled: true,
            foot_lock_enabled: true,
            legs,
            contacts: [FootContact::default(); 2],
            clamp_anatomy: true,
            has_stepped: false,
        }
    }

    /// Registers an additional locomotion/action state on the internal [`AnimStateMachine`].
    #[inline]
    #[must_use]
    pub fn with_state(mut self, state: S, source: AnimStateSource) -> Self {
        self.state_machine.add_state(state, source);
        self
    }

    /// Registers an automatic transition fired when a [`LoopMode::Once`] state finishes.
    #[inline]
    #[must_use]
    pub fn with_on_finish_transition(mut self, from: S, to: S, kind: TransitionKind) -> Self {
        self.state_machine.add_on_finish_transition(from, to, kind);
        self
    }

    /// Enables or disables Two-Bone terrain Foot IK (default `true`).
    #[inline]
    #[must_use]
    pub const fn with_foot_ik(mut self, enabled: bool) -> Self {
        self.foot_ik_enabled = enabled;
        self
    }

    /// Enables or disables holding standing feet at their place in the world (on by default).
    ///
    /// A planted foot stays where it landed even if the character moves faster or slower than its
    /// clip, and takes a small step once it would trail too far. Needs foot IK.
    #[inline]
    #[must_use]
    pub const fn with_foot_lock(mut self, enabled: bool) -> Self {
        self.foot_lock_enabled = enabled;
        self
    }

    /// Overrides the vertical ankle-to-sole height in meters (inferred from bind pose by default).
    #[inline]
    #[must_use]
    pub const fn with_ankle_height(mut self, ankle_height: f32) -> Self {
        self.ankle_height = if ankle_height > 0.0 {
            ankle_height
        } else {
            0.0
        };
        self
    }

    /// Enables or disables automatic anatomical [`crate::JointLimits`] clamping (default `true`).
    #[inline]
    #[must_use]
    pub const fn with_anatomical_clamp(mut self, enabled: bool) -> Self {
        self.clamp_anatomy = enabled;
        self
    }

    /// Sets forearm swing-twist distribution fraction onto `LeftTwist` / `RightTwist` (default `0.55`).
    #[inline]
    #[must_use]
    pub const fn with_twist_weight(mut self, weight: f32) -> Self {
        self.twist_weight = weight;
        self
    }

    /// Attaches a secondary-motion [`SpringBoneChain`] (such as hair, cloak, scarf, or belt strap).
    #[inline]
    #[must_use]
    pub fn with_spring_chain(mut self, chain: SpringBoneChain) -> Self {
        self.spring_chains.push(chain);
        self
    }

    /// Adds a custom [`SpringBoneCollider`] alongside the automatic torso and thigh capsules.
    #[inline]
    #[must_use]
    pub fn with_spring_collider(mut self, collider: SpringBoneCollider) -> Self {
        self.extra_colliders.push(collider);
        self
    }

    /// Updates the character's world-space root `position` and horizontal `yaw` (radians around `+Y`).
    #[inline]
    pub fn set_transform(&mut self, position: Vec3, yaw: f32) {
        if position.is_finite() {
            if !self.has_stepped {
                self.prev_position = position;
                self.pelvis_y = position.y;
            }
            self.position = position;
        }
        if yaw.is_finite() {
            self.yaw = yaw;
        }
    }

    /// Enables or clears the world-space Look-At IK target (distributed across `Spine -> Chest -> Neck -> Head`).
    #[inline]
    pub fn set_look_at(&mut self, target: Option<Vec3>) {
        self.gaze.target = target.filter(|v| v.is_finite());
    }

    /// Sets both the Look-At IK target and blend weight (`0.0..=1.0`).
    #[inline]
    pub fn set_look_at_weighted(&mut self, target: Option<Vec3>, weight: f32) {
        self.gaze.target = target.filter(|v| v.is_finite());
        self.gaze.weight = weight.clamp(0.0, 1.0);
    }

    /// Enables or disables Foot IK at runtime.
    #[inline]
    pub fn set_foot_ik(&mut self, enabled: bool) {
        self.foot_ik_enabled = enabled;
    }

    /// Requests an inertialized transition to `state` if not already targeting `state`.
    #[inline]
    pub fn set_state(&mut self, state: S) -> bool {
        self.state_machine
            .transition_to(state, TransitionKind::default())
    }

    /// Requests a transition to `state` using an explicit [`TransitionKind`].
    #[inline]
    pub fn set_state_with(&mut self, state: S, kind: TransitionKind) -> bool {
        self.state_machine.transition_to(state, kind)
    }

    /// Layers a masked upper-body gesture clip (such as [`crate::GaitGenerator::wave`]) over locomotion.
    pub fn play_upper_body_overlay(&mut self, clip_index: usize, loop_mode: LoopMode, weight: f32) {
        if clip_index < self.clips.len() && weight > 0.0 {
            // A gesture that replaces another one takes over at the level that was reached.
            let level = self.overlay.as_ref().map_or(0.0, |o| o.fade.level());
            self.overlay = Some(UpperBodyOverlay {
                clip_index,
                loop_mode,
                weight: weight.clamp(0.0, 1.0),
                cursor_time: 0.0,
                fade: Fade::In(level),
            });
        } else {
            self.clear_upper_body_overlay();
        }
    }

    /// Lets the active upper-body gesture fade out.
    #[inline]
    pub fn clear_upper_body_overlay(&mut self) {
        if let Some(overlay) = &mut self.overlay {
            overlay.fade = Fade::Out(overlay.fade.level());
        }
    }

    /// Advances the character animation pipeline by `dt` seconds on flat ground (`y = position.y`).
    pub fn step_flat(&mut self, dt: f32, ground_speed: f32) {
        let flat_y = self.position.y;
        self.step(dt, ground_speed, |_, _| flat_y);
    }

    /// Advances the full character animation pipeline by `dt` seconds (`0` steady-state allocations):
    /// state machine + inertialization, upper-body overlay, forearm twist redistribution, anatomical
    /// clamping, damped pelvis height + Two-Bone terrain Foot IK, Look-At IK, and spring bones.
    pub fn step(&mut self, dt: f32, ground_speed: f32, ground_height: impl Fn(f32, f32) -> f32) {
        self.step_with_params(dt, AnimParams::from_scalar(ground_speed), ground_height);
    }

    /// Variant of [`Self::step`] accepting full 1D/2D [`AnimParams`] for directional blend spaces.
    pub fn step_with_params(
        &mut self,
        dt: f32,
        params: AnimParams,
        ground_height: impl Fn(f32, f32) -> f32,
    ) {
        let safe_dt = if dt.is_finite() && dt > 0.0 {
            dt.min(0.1)
        } else {
            0.0
        };

        // 1. Evaluate AnimStateMachine (+ Inertializer) into `local_pose`.
        self.state_machine.step(
            safe_dt,
            params,
            self.humanoid.rig(),
            &self.clips,
            &mut self.local_pose,
        );

        // 2. Optional masked upper-body overlay (e.g. waving while walking).
        self.apply_overlay(safe_dt);

        // 3. Automatic forearm swing-twist redistribution.
        if self.twist_weight.abs() > 1e-4 {
            for side in Side::ALL {
                if let (Some(fore), Some(twist)) = (
                    self.humanoid.bone(HumanoidBone::forearm(side)),
                    self.humanoid.bone(HumanoidBone::twist(side)),
                ) {
                    apply_twist_bone(
                        self.humanoid.rig(),
                        &mut self.local_pose,
                        fore,
                        twist,
                        Vec3::NEG_Y,
                        self.twist_weight,
                    );
                }
            }
        }

        // 4. Anatomical JointLimits safety clamp.
        if self.clamp_anatomy {
            self.humanoid.clamp_pose_to_anatomy(&mut self.local_pose);
        }

        // 5. Character-local FK -> world placement + damped pelvis + Two-Bone Foot IK.
        self.char_model_pose
            .compute_from(self.humanoid.rig(), &self.local_pose);
        self.solve_world_and_foot_ik(safe_dt, &ground_height);

        // 6. Gaze: eyes first, then head, neck, chest and spine.
        self.gaze.apply(
            &self.humanoid,
            &mut self.local_pose,
            &mut self.model_pose,
            safe_dt,
        );

        // 7. Secondary spring-bone chains with automatic character-displacement inertia & body capsules.
        if !self.spring_chains.is_empty() {
            let root_delta = if self.has_stepped {
                self.position - self.prev_position
            } else {
                Vec3::ZERO
            };
            let mut auto_cols = [SpringBoneCollider::sphere(Vec3::ZERO, 0.0); 3];
            let auto_count = self.build_body_colliders(&mut auto_cols);
            for chain in &mut self.spring_chains {
                if root_delta.length_squared() > 1e-10 {
                    chain.apply_character_displacement(root_delta);
                }
                let colliders = if self.extra_colliders.is_empty() {
                    &auto_cols[..auto_count]
                } else {
                    self.extra_colliders.as_slice()
                };
                chain.step(
                    safe_dt,
                    self.humanoid.rig(),
                    &mut self.local_pose,
                    &mut self.model_pose,
                    colliders,
                );
            }
        }

        self.prev_position = self.position;
        self.has_stepped = true;
    }

    fn apply_overlay(&mut self, dt: f32) {
        let Some(overlay) = &mut self.overlay else {
            return;
        };
        let (Some(clip), Some(fade)) =
            (self.clips.get(overlay.clip_index), overlay.fade.advance(dt))
        else {
            self.overlay = None;
            return;
        };
        overlay.fade = fade;
        overlay.cursor_time += dt;
        if overlay.loop_mode == LoopMode::Once
            && matches!(fade, Fade::In(_))
            && overlay.cursor_time >= clip.duration - Fade::TIME
        {
            overlay.fade = Fade::Out(fade.level());
        }
        clip.sample_into(
            self.humanoid.rig(),
            overlay.cursor_time,
            overlay.loop_mode,
            &mut self.overlay_pose,
        );
        let level = smoothstep(0.0, 1.0, fade.level());
        self.local_pose.blend_masked(
            &self.overlay_pose,
            &self.upper_body_mask,
            overlay.weight * level,
        );
    }

    fn solve_world_and_foot_ik(&mut self, safe_dt: f32, ground_height: &impl Fn(f32, f32) -> f32) {
        let root_rot = Quat::from_rotation_y(self.yaw);
        let base_y = sanitize_y(
            ground_height(self.position.x, self.position.z),
            self.position.y,
        );

        let Some(hips_bone) = self.humanoid.bone(HumanoidBone::Hips) else {
            self.model_pose
                .compute_from(self.humanoid.rig(), &self.local_pose);
            return;
        };

        let leg_l = self.leg_triplet(Side::Left);
        let leg_r = self.leg_triplet(Side::Right);

        let (target_pelvis_y, foot_data) = if self.foot_ik_enabled
            && let (Some(ll), Some(rr)) = (leg_l, leg_r)
        {
            let l_loc = self.char_model_pose.transform(ll[2]).position;
            let r_loc = self.char_model_pose.transform(rr[2]).position;
            let l_clear = (l_loc.y - self.ankle_height).max(0.0);
            let r_clear = (r_loc.y - self.ankle_height).max(0.0);

            let root_xz = Vec3::new(self.position.x, 0.0, self.position.z);
            let (l_move, l_sole) = self.hold_foot(Side::Left, root_xz, root_rot, safe_dt);
            let (r_move, r_sole) = self.hold_foot(Side::Right, root_xz, root_rot, safe_dt);
            let l_wxz = root_xz + root_rot * l_loc.with_y(0.0) + l_move;
            let r_wxz = root_xz + root_rot * r_loc.with_y(0.0) + r_move;
            let l_terr = sanitize_y(ground_height(l_wxz.x, l_wxz.z), base_y);
            let r_terr = sanitize_y(ground_height(r_wxz.x, r_wxz.z), base_y);

            // A lifted heel still carries weight, so what counts is the lowest part of the foot.
            let l_stance = (1.0 - l_sole / 0.06).clamp(0.0, 1.0);
            let r_stance = (1.0 - r_sole / 0.06).clamp(0.0, 1.0);

            let (low_t, low_w, high_t, high_w) = if l_terr <= r_terr {
                (l_terr, l_stance, r_terr, r_stance)
            } else {
                (r_terr, r_stance, l_terr, l_stance)
            };
            let diff = high_t - low_t;
            let climb_blend = if low_w > 0.08 {
                0.22 * high_w * (1.0 - 0.65 * low_w)
            } else {
                1.0 - low_w * 8.0
            }
            .clamp(0.0, 1.0);
            let crouch = (diff * 0.20).min(0.035);
            (
                low_t + diff * climb_blend - crouch,
                Some((
                    ll, rr, l_wxz, r_wxz, l_terr, r_terr, l_clear, r_clear, l_stance, r_stance,
                )),
            )
        } else {
            (base_y, None)
        };

        if !self.has_stepped || safe_dt <= 0.0 {
            self.pelvis_y = target_pelvis_y;
            self.pelvis_y_vel = 0.0;
        } else {
            let (off, vel) = decay_spring_damper_exact_f32(
                self.pelvis_y - target_pelvis_y,
                self.pelvis_y_vel,
                self.pelvis_half_life,
                safe_dt,
            );
            self.pelvis_y = target_pelvis_y + off;
            self.pelvis_y_vel = vel;
        }

        let hip_tf = self
            .local_pose
            .get(hips_bone)
            .copied()
            .unwrap_or(Transform::IDENTITY);
        self.local_pose.set(
            hips_bone,
            Transform {
                position: Vec3::new(self.position.x, self.pelvis_y, self.position.z)
                    + root_rot * hip_tf.position,
                rotation: safe_normalize_quat(root_rot * hip_tf.rotation),
                ..hip_tf
            },
        );
        self.model_pose
            .compute_from(self.humanoid.rig(), &self.local_pose);

        let Some((ll, rr, l_wxz, r_wxz, l_terr, r_terr, l_clear, r_clear, l_stance, r_stance)) =
            foot_data
        else {
            return;
        };

        // `y` of the moved ankles holds the lift of a corrective step.
        let l_target = l_wxz + Vec3::Y * (l_terr + self.ankle_height + l_clear);
        let r_target = r_wxz + Vec3::Y * (r_terr + self.ankle_height + r_clear);

        let l_hip_p = self.model_pose.transform(ll[0]).position;
        let r_hip_p = self.model_pose.transform(rr[0]).position;
        let l_ex = ((l_hip_p.distance(l_target) - self.max_comfort_leg_reach) * l_stance).max(0.0);
        let r_ex = ((r_hip_p.distance(r_target) - self.max_comfort_leg_reach) * r_stance).max(0.0);
        let drop = l_ex.max(r_ex);
        if drop > 1e-4
            && let Some(hip_slot) = self.local_pose.get_mut(hips_bone)
        {
            hip_slot.position.y -= drop;
            self.pelvis_y -= drop * 0.65;
            self.model_pose
                .compute_from(self.humanoid.rig(), &self.local_pose);
        }

        let l_norm = sample_ground_normal(ground_height, l_wxz.x, l_wxz.z, l_terr);
        let r_norm = sample_ground_normal(ground_height, r_wxz.x, r_wxz.z, r_terr);
        let l_slope = Quat::from_rotation_arc(Vec3::Y, l_norm);
        let r_slope = Quat::from_rotation_arc(Vec3::Y, r_norm);

        let l_cur_rot = self.model_pose.transform(ll[2]).rotation;
        let r_cur_rot = self.model_pose.transform(rr[2]).rotation;
        // The foot tilts with the ground it stands on and keeps its own roll from heel to toe.
        let tilt = |slope: Quat, stance: f32| Quat::IDENTITY.slerp(slope, stance);
        let l_rot = safe_normalize_quat(tilt(l_slope, l_stance) * l_cur_rot);
        let r_rot = safe_normalize_quat(tilt(r_slope, r_stance) * r_cur_rot);

        let rx = self.humanoid.right_x_sign();
        let l_hip = self.model_pose.transform(ll[0]).position;
        let r_hip = self.model_pose.transform(rr[0]).position;
        let l_pole = l_hip + root_rot * Vec3::new(-0.02 * rx, -0.34, 1.20);
        let r_pole = r_hip + root_rot * Vec3::new(0.02 * rx, -0.34, 1.20);

        let l_ik = TwoBoneIkConfig::new(ll[0], ll[1], ll[2], l_target, l_pole)
            .with_target_rotation(l_rot)
            .with_soft_extension(0.02);
        let r_ik = TwoBoneIkConfig::new(rr[0], rr[1], rr[2], r_target, r_pole)
            .with_target_rotation(r_rot)
            .with_soft_extension(0.02);

        let _ = solve_two_bone_ik(
            self.humanoid.rig(),
            &mut self.local_pose,
            &mut self.model_pose,
            &l_ik,
        );
        let _ = solve_two_bone_ik(
            self.humanoid.rig(),
            &mut self.local_pose,
            &mut self.model_pose,
            &r_ik,
        );
    }

    /// Horizontal correction (plus step height) of the foot of `side` and the clearance of its sole.
    fn hold_foot(&mut self, side: Side, root: Vec3, turn: Quat, dt: f32) -> (Vec3, f32) {
        let at = side.index();
        let Some(leg) = self.legs[at] else {
            return (Vec3::ZERO, 0.0);
        };
        let (ball, clearance) = leg.sole(&self.char_model_pose, self.ankle_height);
        if !self.foot_lock_enabled {
            return (Vec3::ZERO, clearance);
        }
        let other_stands = !self.contacts[1 - at].is_stepping();
        let (contact, offset) =
            self.contacts[at].advance(root + turn * ball, clearance, leg.length, other_stands, dt);
        self.contacts[at] = contact;
        (offset, clearance)
    }

    fn leg_triplet(&self, side: Side) -> Option<[usize; 3]> {
        Some([
            self.humanoid.bone(HumanoidBone::thigh(side))?,
            self.humanoid.bone(HumanoidBone::calf(side))?,
            self.humanoid.bone(HumanoidBone::foot(side))?,
        ])
    }

    fn build_body_colliders(&self, out: &mut [SpringBoneCollider; 3]) -> usize {
        let mut n = 0_usize;
        if let (Some(hips), Some(chest)) = (
            self.humanoid.bone(HumanoidBone::Hips),
            self.humanoid.bone(HumanoidBone::Chest),
        ) {
            let a = self.model_pose.transform(hips).position - Vec3::new(0.0, 0.06, 0.0);
            let b = self.model_pose.transform(chest).position + Vec3::new(0.0, 0.10, 0.0);
            out[n] = SpringBoneCollider::capsule(a, b, 0.16);
            n += 1;
        }
        for side in Side::ALL {
            if let (Some(th), Some(ca)) = (
                self.humanoid.bone(HumanoidBone::thigh(side)),
                self.humanoid.bone(HumanoidBone::calf(side)),
            ) {
                out[n] = SpringBoneCollider::capsule(
                    self.model_pose.transform(th).position,
                    self.model_pose.transform(ca).position,
                    0.095,
                );
                n += 1;
            }
        }
        n
    }

    /// Underlying [`HumanoidRig`].
    #[inline]
    pub fn humanoid(&self) -> &HumanoidRig {
        &self.humanoid
    }

    /// Underlying topological [`Rig`].
    #[inline]
    pub fn rig(&self) -> &Rig {
        self.humanoid.rig()
    }

    /// Clip library managed by this animator.
    #[inline]
    pub fn clips(&self) -> &[PoseClip] {
        &self.clips
    }

    /// Currently active target state in the [`AnimStateMachine`].
    #[inline]
    pub fn current_state(&self) -> S {
        self.state_machine.current_state()
    }

    /// Returns `true` while a state transition (inertialization or crossfade) is settling.
    #[inline]
    pub fn is_transitioning(&self) -> bool {
        self.state_machine.is_transitioning()
    }

    /// Access to the state machine's [`Inertializer`].
    #[inline]
    pub fn inertializer(&self) -> &Inertializer {
        self.state_machine.inertializer()
    }

    /// Immutable access to the underlying [`AnimStateMachine`].
    #[inline]
    pub fn state_machine(&self) -> &AnimStateMachine<S> {
        &self.state_machine
    }

    /// Mutable access to the underlying [`AnimStateMachine`].
    #[inline]
    pub fn state_machine_mut(&mut self) -> &mut AnimStateMachine<S> {
        &mut self.state_machine
    }

    /// Mutable slice of attached [`SpringBoneChain`]s (e.g. for updating wind gusts per frame).
    #[inline]
    pub fn spring_chains_mut(&mut self) -> &mut [SpringBoneChain] {
        &mut self.spring_chains
    }

    /// Current parent-relative [`LocalPose`].
    #[inline]
    pub fn local_pose(&self) -> &LocalPose {
        &self.local_pose
    }

    /// Final solved world/model-space [`ModelPose`] (ready for skinning or scene sync).
    #[inline]
    pub fn model_pose(&self) -> &ModelPose {
        &self.model_pose
    }

    /// Writes the solved pose directly into `skeleton`'s [`Scene`] graph nodes (`0` allocations).
    #[inline]
    pub fn apply_to_scene(&self, skeleton: &Skeleton, scene: &mut Scene) {
        self.model_pose
            .apply_to_scene(self.humanoid.rig(), skeleton, scene);
    }

    /// Writes linear-blend skinning matrices (`model * ibm`) into `out` (`0` allocations).
    #[inline]
    pub fn write_joint_matrices(&self, out: &mut [Mat4]) -> usize {
        self.model_pose
            .write_joint_matrices(self.humanoid.rig(), out)
    }

    /// Writes dual-quaternion skinning transforms into `out` (`0` allocations).
    #[inline]
    pub fn write_joint_dual_quats(&self, out: &mut [DualQuat]) -> usize {
        self.model_pose
            .write_joint_dual_quats(self.humanoid.rig(), out)
    }
}

fn compute_max_comfort_leg_reach(humanoid: &HumanoidRig) -> f32 {
    let rig = humanoid.rig();
    for side in Side::ALL {
        if let (Some(th), Some(ca), Some(fo)) = (
            humanoid.bone(HumanoidBone::thigh(side)),
            humanoid.bone(HumanoidBone::calf(side)),
            humanoid.bone(HumanoidBone::foot(side)),
        ) {
            let p_th = rig.bind_model_matrix(th).w_axis.truncate();
            let p_ca = rig.bind_model_matrix(ca).w_axis.truncate();
            let p_fo = rig.bind_model_matrix(fo).w_axis.truncate();
            let len = p_th.distance(p_ca) + p_ca.distance(p_fo);
            if len > 0.1 {
                return len * 0.994;
            }
        }
    }
    0.80
}

#[inline]
fn sanitize_y(y: f32, fallback: f32) -> f32 {
    if y.is_finite() { y } else { fallback }
}

#[inline]
fn sample_ground_normal(
    ground_height: &impl Fn(f32, f32) -> f32,
    x: f32,
    z: f32,
    center_y: f32,
) -> Vec3 {
    const EPS: f32 = 0.06;
    let hx = sanitize_y(ground_height(x + EPS, z), center_y);
    let hz = sanitize_y(ground_height(x, z + EPS), center_y);
    // Clamp step-edge finite differences so sharp stair risers don't pitch the boot 80 degrees.
    let dx = ((hx - center_y) / EPS).clamp(-0.65, 0.65);
    let dz = ((hz - center_y) / EPS).clamp(-0.65, 0.65);
    Vec3::new(-dx, 1.0, -dz).try_normalize().unwrap_or(Vec3::Y)
}
