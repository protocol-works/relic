//! Data-driven multi-layer animation graph ([`AnimPoseLayer`], [`LayeredAnimGraph`]).
//!
//! Combines a base locomotion [`AnimStateMachine`] (optionally extracting wrap-safe
//! [`RootMotionDelta`]) with an ordered stack of masked [`LayerBlendMode::Override`] and
//! [`LayerBlendMode::Additive`] layers driven by a shared [`AnimBlackboard`].

use std::fmt;

use relic_core::math::smoothstep;

use super::{AnimBlackboard, AnimStateMachine, AnimStepOutput, LayerBlendMode};
use crate::clip::{AnimEvent, PoseClip};
use crate::pose::{BoneMask, LocalPose, RootMotionDelta};
use crate::rig::Rig;

/// Blackboard-driven animation layer combining an [`AnimStateMachine`], a [`BoneMask`], and a
/// [`LayerBlendMode`] (`Override` or reference-pose `Additive`).
#[derive(Clone, Debug)]
pub struct AnimPoseLayer<S = usize> {
    machine: AnimStateMachine<S>,
    mask: BoneMask,
    mode: LayerBlendMode,
    weight: f32,
    weight_param: Option<String>,
    fade_seconds: f32,
    level: f32,
    pose: LocalPose,
    reference: LocalPose,
    scratch_events: Vec<AnimEvent>,
}

impl<S: Copy + Eq> AnimPoseLayer<S> {
    /// Creates an [`LayerBlendMode::Override`] pose layer driven by `machine` over `mask`.
    pub fn new(rig: &Rig, machine: AnimStateMachine<S>, mask: BoneMask) -> Self {
        let bind = LocalPose::from_rig(rig);
        Self {
            level: if machine.is_empty() { 0.0 } else { 1.0 },
            machine,
            mask,
            mode: LayerBlendMode::Override,
            weight: 1.0,
            weight_param: None,
            fade_seconds: 0.18,
            pose: bind.clone(),
            reference: bind,
            scratch_events: Vec::new(),
        }
    }

    /// Configures [`LayerBlendMode::Additive`] relative to `reference`
    /// (`base * (reference⁻¹ * additive)^weight`).
    #[must_use]
    pub fn additive_to(mut self, reference: LocalPose) -> Self {
        self.mode = LayerBlendMode::Additive;
        self.reference = reference;
        self
    }

    /// Sets the [`LayerBlendMode`].
    #[must_use]
    pub const fn with_mode(mut self, mode: LayerBlendMode) -> Self {
        self.mode = mode;
        self
    }

    /// Sets the reference pose subtracted when [`LayerBlendMode::Additive`] is active.
    #[must_use]
    pub fn with_reference_pose(mut self, reference: LocalPose) -> Self {
        self.reference = reference;
        self
    }

    /// Replaces the per-joint [`BoneMask`].
    #[must_use]
    pub fn with_mask(mut self, mask: BoneMask) -> Self {
        self.mask = mask;
        self
    }

    /// Sets the constant layer blend weight (`1.0` by default).
    #[must_use]
    pub fn with_weight(mut self, weight: f32) -> Self {
        self.set_weight(weight);
        self
    }

    /// Mutates the constant layer blend weight.
    pub fn set_weight(&mut self, weight: f32) {
        self.weight = if weight.is_finite() { weight } else { 0.0 };
    }

    /// Binds a blackboard [`super::AnimParam::Float`] parameter that multiplies [`Self::weight`] on
    /// every step (useful for dynamic aim-offset pitch/yaw weights, recoil strength, or injury limp).
    #[must_use]
    pub fn with_weight_param(mut self, param: impl Into<String>) -> Self {
        self.weight_param = Some(param.into());
        self
    }

    /// Sets automatic fade-in / fade-out time in seconds when entering or leaving
    /// [`super::AnimStateSource::Empty`] (`0.0` disables fade smoothing).
    #[must_use]
    pub fn with_fade(mut self, seconds: f32) -> Self {
        self.fade_seconds = if seconds.is_finite() {
            seconds.max(0.0)
        } else {
            0.0
        };
        self
    }

    /// Configured [`LayerBlendMode`].
    #[inline]
    pub const fn mode(&self) -> LayerBlendMode {
        self.mode
    }

    /// Per-joint [`BoneMask`].
    #[inline]
    pub const fn mask(&self) -> &BoneMask {
        &self.mask
    }

    /// Mutable access to the per-joint [`BoneMask`].
    #[inline]
    pub const fn mask_mut(&mut self) -> &mut BoneMask {
        &mut self.mask
    }

    /// Constant blend weight multiplier.
    #[inline]
    pub const fn weight(&self) -> f32 {
        self.weight
    }

    /// Underlying [`AnimStateMachine`].
    #[inline]
    pub const fn machine(&self) -> &AnimStateMachine<S> {
        &self.machine
    }

    /// Mutable access to the underlying [`AnimStateMachine`].
    #[inline]
    pub const fn machine_mut(&mut self) -> &mut AnimStateMachine<S> {
        &mut self.machine
    }

    /// Evaluates this layer against `params` and composites onto `base_pose`, appending any fired
    /// layer events to `out_events`.
    pub fn step_onto(
        &mut self,
        dt: f32,
        params: &mut AnimBlackboard,
        rig: &Rig,
        clips: &[PoseClip],
        base_pose: &mut LocalPose,
        out_events: &mut Vec<AnimEvent>,
    ) -> Option<S> {
        let safe_dt = if dt.is_finite() && dt > 0.0 { dt } else { 0.0 };
        let changed = self.machine.evaluate_blackboard_transitions(params, clips);
        let empty = self.machine.is_empty();
        if self.level <= 0.0 {
            self.machine.forget();
            if empty {
                return changed;
            }
        }

        let anim_params = self.machine.resolve_anim_params(params);
        self.machine
            .step(safe_dt, anim_params, rig, clips, &mut self.pose);

        if self.fade_seconds <= 1e-5 {
            self.level = if empty { 0.0 } else { 1.0 };
        } else {
            let delta = safe_dt / self.fade_seconds;
            self.level = (self.level + if empty { -delta } else { delta }).clamp(0.0, 1.0);
        }

        let param_scale = self
            .weight_param
            .as_deref()
            .and_then(|name| params.get_float(name))
            .unwrap_or(1.0);
        let fade_gain = if self.fade_seconds <= 1e-5 {
            self.level
        } else {
            smoothstep(0.0, 1.0, self.level)
        };
        let effective_weight = self.weight * param_scale * fade_gain;

        if self.level > 0.0 && effective_weight.abs() > 1e-7 {
            match self.mode {
                LayerBlendMode::Override => {
                    base_pose.blend_masked(&self.pose, &self.mask, effective_weight);
                }
                LayerBlendMode::Additive => {
                    base_pose.blend_additive_masked(
                        &self.pose,
                        &self.reference,
                        &self.mask,
                        effective_weight,
                    );
                }
            }
            self.scratch_events.clear();
            self.machine
                .collect_events_owned(clips, &mut self.scratch_events);
            out_events.append(&mut self.scratch_events);
        }

        changed
    }
}

trait ErasedPoseLayer: fmt::Debug + Send + Sync {
    fn box_clone(&self) -> Box<dyn ErasedPoseLayer>;
    fn step_erased(
        &mut self,
        dt: f32,
        params: &mut AnimBlackboard,
        rig: &Rig,
        clips: &[PoseClip],
        base_pose: &mut LocalPose,
        out_events: &mut Vec<AnimEvent>,
    );
}

impl<S: Copy + Eq + fmt::Debug + Send + Sync + 'static> ErasedPoseLayer for AnimPoseLayer<S> {
    fn box_clone(&self) -> Box<dyn ErasedPoseLayer> {
        Box::new(self.clone())
    }

    fn step_erased(
        &mut self,
        dt: f32,
        params: &mut AnimBlackboard,
        rig: &Rig,
        clips: &[PoseClip],
        base_pose: &mut LocalPose,
        out_events: &mut Vec<AnimEvent>,
    ) {
        self.step_onto(dt, params, rig, clips, base_pose, out_events);
    }
}

impl Clone for Box<dyn ErasedPoseLayer> {
    fn clone(&self) -> Self {
        self.box_clone()
    }
}

/// Studio multi-layer character animation graph owning a [`Rig`], clip library, base locomotion
/// [`AnimStateMachine`], and an ordered stack of [`AnimPoseLayer`]s (`Override` and `Additive`).
#[derive(Clone, Debug)]
pub struct LayeredAnimGraph<S = usize> {
    rig: Rig,
    clips: Vec<PoseClip>,
    base: AnimStateMachine<S>,
    layers: Vec<Box<dyn ErasedPoseLayer>>,
    pose_cache: LocalPose,
}

impl<S: Copy + Eq> LayeredAnimGraph<S> {
    /// Creates a layered animation graph from `rig`, `clips`, and the base `base` state machine.
    pub fn new(rig: Rig, clips: Vec<PoseClip>, base: AnimStateMachine<S>) -> Self {
        let pose_cache = LocalPose::from_rig(&rig);
        Self {
            rig,
            clips,
            base,
            layers: Vec::new(),
            pose_cache,
        }
    }

    /// Appends an overlay [`AnimPoseLayer`] (which may use its own state identifier type `L`).
    pub fn add_layer<L>(&mut self, layer: AnimPoseLayer<L>)
    where
        L: Copy + Eq + fmt::Debug + Send + Sync + 'static,
    {
        self.layers.push(Box::new(layer));
    }

    /// Builder helper appending an overlay [`AnimPoseLayer`].
    #[must_use]
    pub fn with_layer<L>(mut self, layer: AnimPoseLayer<L>) -> Self
    where
        L: Copy + Eq + fmt::Debug + Send + Sync + 'static,
    {
        self.add_layer(layer);
        self
    }

    /// Underlying topological [`Rig`].
    #[inline]
    pub const fn rig(&self) -> &Rig {
        &self.rig
    }

    /// Clip table shared across the base machine and overlay layers.
    #[inline]
    pub fn clips(&self) -> &[PoseClip] {
        &self.clips
    }

    /// Base locomotion [`AnimStateMachine`].
    #[inline]
    pub const fn base(&self) -> &AnimStateMachine<S> {
        &self.base
    }

    /// Mutable access to the base locomotion [`AnimStateMachine`].
    #[inline]
    pub const fn base_mut(&mut self) -> &mut AnimStateMachine<S> {
        &mut self.base
    }

    /// Number of overlay layers stacked above the base state machine.
    #[inline]
    pub fn layer_count(&self) -> usize {
        self.layers.len()
    }

    /// Active state of the base state machine.
    #[inline]
    pub fn current_state(&self) -> S {
        self.base.current_state()
    }

    /// Last evaluated composite [`LocalPose`].
    #[inline]
    pub const fn pose(&self) -> &LocalPose {
        &self.pose_cache
    }

    /// Advances the base state machine and all overlay layers deterministically by `dt` seconds
    /// against `params`, returning the composite pose, extracted [`RootMotionDelta`], and all fired
    /// [`AnimEvent`]s.
    pub fn step(&mut self, dt: f32, params: &mut AnimBlackboard) -> AnimStepOutput<S> {
        let mut events = Vec::new();
        let mut pose = LocalPose::default();
        let (root_motion, transitioned_to) = self.step_into(dt, params, &mut pose, &mut events);
        AnimStepOutput {
            pose,
            root_motion,
            events,
            state: self.base.current_state(),
            transitioned_to,
        }
    }

    /// Zero-steady-state-allocation variant of [`Self::step`] writing directly into reusable
    /// `out_pose` and `out_events` buffers.
    pub fn step_into(
        &mut self,
        dt: f32,
        params: &mut AnimBlackboard,
        out_pose: &mut LocalPose,
        out_events: &mut Vec<AnimEvent>,
    ) -> (RootMotionDelta, Option<S>) {
        out_events.clear();
        let transitioned_to = self.base.step_blackboard_into(
            dt,
            params,
            &self.rig,
            &self.clips,
            &mut self.pose_cache,
            out_events,
        );
        let root_motion = self.base.root_motion();

        for layer in &mut self.layers {
            layer.step_erased(
                dt,
                params,
                &self.rig,
                &self.clips,
                &mut self.pose_cache,
                out_events,
            );
        }

        // Preserve strict root-bone XZ/yaw locking even if an additive overlay touched bone 0.
        if let Some(mode) = self.base.root_motion_mode() {
            self.pose_cache.lock_root_motion_bone(&self.rig, mode);
        }

        out_pose.copy_from(&self.pose_cache);
        (root_motion, transitioned_to)
    }
}
