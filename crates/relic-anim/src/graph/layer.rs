//! Motion that plays on top of another one ([`AnimLayer`], [`LayerBlendMode`]).

use relic_core::math::smoothstep;

use super::AnimGraph;
use crate::clip::{AnimEvent, PoseClip};
use crate::pose::{BoneMask, LocalPose};
use crate::rig::Rig;

/// How an animation layer blends its evaluated pose onto the pose below it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum LayerBlendMode {
    /// Masked linear/spherical override (`lerp` / `slerp` weighted by `layer_weight * mask[joint]`),
    /// such as an upper-body carry, reload, or wave gesture over lower-body locomotion.
    #[default]
    Override,
    /// Reference-pose additive delta blending (`base * (ref⁻¹ * additive)^(layer_weight * mask[joint])`),
    /// such as aim offsets, breathing, recoil, or hit reactions.
    Additive,
}

/// Alias for [`LayerBlendMode`] retained for source compatibility.
pub type LayerMode = LayerBlendMode;

/// A graph that plays on top of a pose, on some of its bones.
///
/// It fades in when it enters a state that plays something, and out when it enters one that is
/// [empty](super::AnimStateSource::Empty). Stack several of them by stepping one after the other
/// on the same pose; each may have its own types of states, inputs and triggers.
#[derive(Clone, Debug)]
pub struct AnimLayer<S, P, T = ()> {
    graph: AnimGraph<S, P, T>,
    mask: BoneMask,
    mode: LayerBlendMode,
    weight: f32,
    fade_seconds: f32,
    /// How far it has faded in, `0.0..=1.0`.
    level: f32,
    pose: LocalPose,
    reference: LocalPose,
}

impl<S: Copy + Eq, P, T: Copy + Eq> AnimLayer<S, P, T> {
    /// A layer that replaces the bones that `mask` selects.
    pub fn new(rig: &Rig, graph: AnimGraph<S, P, T>, mask: BoneMask) -> Self {
        let bind = LocalPose::from_rig(rig);
        Self {
            level: if graph.machine.is_empty() { 0.0 } else { 1.0 },
            graph,
            mask,
            mode: LayerBlendMode::Override,
            weight: 1.0,
            fade_seconds: 0.22,
            pose: bind.clone(),
            reference: bind,
        }
    }

    /// Makes it add the difference between its pose and `reference` instead. With the bind pose as
    /// the reference, bones that its clips do not move stay as they are.
    #[must_use]
    pub fn additive_to(mut self, reference: LocalPose) -> Self {
        self.mode = LayerBlendMode::Additive;
        self.reference = reference;
        self
    }

    /// Sets the [`LayerBlendMode`] (`Override` or `Additive`).
    #[must_use]
    pub const fn with_mode(mut self, mode: LayerBlendMode) -> Self {
        self.mode = mode;
        self
    }

    /// Mutates the [`LayerBlendMode`].
    pub fn set_mode(&mut self, mode: LayerBlendMode) {
        self.mode = mode;
    }

    /// Current [`LayerBlendMode`].
    #[inline]
    pub const fn mode(&self) -> LayerBlendMode {
        self.mode
    }

    /// Sets the reference pose subtracted when [`LayerBlendMode::Additive`] is active.
    #[must_use]
    pub fn with_reference_pose(mut self, reference: LocalPose) -> Self {
        self.reference = reference;
        self
    }

    /// Updates the additive reference pose.
    pub fn set_reference_pose(&mut self, reference: LocalPose) {
        self.reference = reference;
    }

    /// Reference pose used by [`LayerBlendMode::Additive`].
    #[inline]
    pub const fn reference_pose(&self) -> &LocalPose {
        &self.reference
    }

    /// Replaces the per-joint [`BoneMask`].
    #[must_use]
    pub fn with_mask(mut self, mask: BoneMask) -> Self {
        self.mask = mask;
        self
    }

    /// Updates the per-joint [`BoneMask`].
    pub fn set_mask(&mut self, mask: BoneMask) {
        self.mask = mask;
    }

    /// Active per-joint [`BoneMask`].
    #[inline]
    pub const fn mask(&self) -> &BoneMask {
        &self.mask
    }

    /// Mutable access to the per-joint [`BoneMask`].
    #[inline]
    pub const fn mask_mut(&mut self) -> &mut BoneMask {
        &mut self.mask
    }

    /// Sets how many seconds it takes to fade in and out.
    #[must_use]
    pub fn with_fade(mut self, seconds: f32) -> Self {
        self.fade_seconds = seconds.max(0.0);
        self
    }

    /// Sets how much of it is seen when it has faded in.
    #[must_use]
    pub fn with_weight(mut self, weight: f32) -> Self {
        self.set_weight(weight);
        self
    }

    /// Sets how much of it is seen when it has faded in.
    pub fn set_weight(&mut self, weight: f32) {
        self.weight = if weight.is_finite() { weight } else { 0.0 };
    }

    /// Configured layer blend weight.
    #[inline]
    pub const fn weight(&self) -> f32 {
        self.weight
    }

    /// Current automatic fade-in level (`0.0..=1.0`).
    #[inline]
    pub const fn level(&self) -> f32 {
        self.level
    }

    /// Reports that something has happened. One rule may use it up.
    pub fn trigger(&mut self, trigger: T) {
        self.graph.trigger(trigger);
    }

    /// Applies the rules, advances by `dt` seconds and changes `pose`. Returns the new state if a
    /// rule has fired.
    pub fn step(
        &mut self,
        dt: f32,
        input: &P,
        rig: &Rig,
        clips: &[PoseClip],
        pose: &mut LocalPose,
    ) -> Option<S> {
        let changed = self.graph.update(dt, input, clips);
        let empty = self.graph.machine.is_empty();
        if self.level <= 0.0 {
            // Nothing is seen that a transition could start from.
            self.graph.machine.forget();
            if empty {
                return changed;
            }
        }
        self.graph.advance(dt, input, rig, clips, &mut self.pose);
        let step = dt.max(0.0) / self.fade_seconds.max(1e-4);
        self.level = (self.level + if empty { -step } else { step }).clamp(0.0, 1.0);
        let weight = self.weight * smoothstep(0.0, 1.0, self.level);
        match self.mode {
            LayerBlendMode::Override => pose.blend_masked(&self.pose, &self.mask, weight),
            LayerBlendMode::Additive => {
                pose.blend_additive_masked(&self.pose, &self.reference, &self.mask, weight);
            }
        }
        changed
    }

    /// Whether it changes the pose at the moment.
    pub fn is_visible(&self) -> bool {
        self.level > 0.0
    }

    /// Appends the events of the last step to `out`, unless it is not to be seen.
    pub fn collect_events<'a>(&self, clips: &'a [PoseClip], out: &mut Vec<&'a AnimEvent>) {
        if self.is_visible() {
            self.graph.machine.collect_events(clips, out);
        }
    }

    /// The graph that it plays.
    pub const fn graph(&self) -> &AnimGraph<S, P, T> {
        &self.graph
    }

    /// The graph that it plays, for transitions that no rule covers.
    pub const fn graph_mut(&mut self) -> &mut AnimGraph<S, P, T> {
        &mut self.graph
    }
}
