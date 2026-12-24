//! Measures the transitions of a state machine ([`audit_transitions`]).

use std::fmt;

use glam::Vec3;

use crate::clip::PoseClip;
use crate::foot::Leg;
use crate::graph::{AnimParams, AnimStateMachine, Transition, TransitionKind};
use crate::humanoid::{HumanoidRig, Side};
use crate::math::quat_to_scaled_angle_axis;
use crate::pose::{LocalPose, ModelPose};

/// Sole height at which a foot no longer counts as standing, in meters. Below, it counts the more
/// the lower it is.
const STANDING: f32 = 0.015;

/// A state to audit, with the inputs it is played with.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AuditedState<S> {
    /// The state.
    pub state: S,
    /// Inputs of its blend space.
    pub params: AnimParams,
    /// Speed in meters per second at which the character moves forward in this state. Not used
    /// with [`GroundMotion::Root`].
    pub ground_speed: f32,
}

impl<S> AuditedState<S> {
    /// A state in which the character moves forward at `ground_speed`, which also drives its 1D
    /// blend space.
    pub const fn new(state: S, ground_speed: f32) -> Self {
        Self {
            state,
            params: AnimParams::from_scalar(ground_speed),
            ground_speed,
        }
    }

    /// Overrides the inputs of the blend space.
    #[must_use]
    pub const fn with_params(mut self, params: AnimParams) -> Self {
        self.params = params;
        self
    }
}

/// How the character moves over the ground during an audited transition.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum GroundMotion {
    /// Its speed changes evenly from that of one state to that of the other.
    Ramp {
        /// Seconds that this takes.
        seconds: f32,
    },
    /// It moves by [`AnimStateMachine::root_motion`].
    Root,
}

/// How [`audit_transitions`] plays the transitions.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TransitionAuditConfig {
    /// Moments of the first state at which the transition is tried.
    pub moments: usize,
    /// Seconds per frame.
    pub dt: f32,
    /// Seconds watched after each switch.
    pub window: f32,
    /// How the character moves meanwhile.
    pub ground: GroundMotion,
    /// Degrees that a bone may turn in one frame beyond what the clips do before it counts as a pop.
    pub max_extra_turn_deg: f32,
}

impl Default for TransitionAuditConfig {
    fn default() -> Self {
        Self {
            moments: 24,
            dt: 1.0 / 60.0,
            window: 0.7,
            ground: GroundMotion::Ramp { seconds: 0.12 },
            max_extra_turn_deg: 15.0,
        }
    }
}

/// The quality of the transition between two states, over all moments it was tried at.
///
/// Turns and jolts are what the transition adds to the most that each bone does in the two states
/// alone.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TransitionQuality<S> {
    /// State that is left.
    pub from: S,
    /// State that is entered.
    pub to: S,
    /// Furthest a bone turns in one frame beyond the clips, in degrees. Large values are pops.
    pub extra_turn_deg: f32,
    /// Bone that does so.
    pub worst_bone: usize,
    /// Share of the first state that had been played in the worst case, `0.0..1.0`.
    pub worst_moment: f32,
    /// Largest change in the speed of a bone from one frame to the next beyond the clips, in
    /// degrees per second. Averaged over the moments.
    pub jolt_deg_per_sec: f32,
    /// Distance that the standing foot slides over the ground in meters, averaged over the moments.
    pub foot_slide_m: f32,
    /// The same in the worst case.
    pub worst_foot_slide_m: f32,
}

/// The transitions measured by [`audit_transitions`].
#[derive(Clone, Debug, PartialEq)]
pub struct TransitionAuditReport<S> {
    /// One entry for each transition.
    pub transitions: Vec<TransitionQuality<S>>,
    /// The limit for [`TransitionQuality::extra_turn_deg`].
    pub max_extra_turn_deg: f32,
}

impl<S> TransitionAuditReport<S> {
    /// Transitions in which a bone pops.
    pub fn pops(&self) -> impl Iterator<Item = &TransitionQuality<S>> {
        self.transitions
            .iter()
            .filter(|t| t.extra_turn_deg > self.max_extra_turn_deg)
    }

    /// Whether no transition pops.
    pub fn is_clean(&self) -> bool {
        self.pops().next().is_none()
    }

    /// Slide of standing feet per transition in meters, averaged over all of them.
    pub fn mean_foot_slide_m(&self) -> f32 {
        self.mean(|t| t.foot_slide_m)
    }

    /// Jolt per transition in degrees per second, averaged over all of them.
    pub fn mean_jolt_deg_per_sec(&self) -> f32 {
        self.mean(|t| t.jolt_deg_per_sec)
    }

    fn mean(&self, value: impl Fn(&TransitionQuality<S>) -> f32) -> f32 {
        self.transitions.iter().map(value).sum::<f32>() / self.transitions.len().max(1) as f32
    }
}

impl<S: fmt::Debug> fmt::Display for TransitionAuditReport<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for t in &self.transitions {
            let name = format!("{:?} -> {:?}", t.from, t.to);
            write!(
                f,
                "{name:<24} extra turn {:5.1} deg, jolt {:5.0} deg/s, foot slide {:4.1} cm (worst {:4.1})",
                t.extra_turn_deg,
                t.jolt_deg_per_sec,
                t.foot_slide_m * 100.0,
                t.worst_foot_slide_m * 100.0,
            )?;
            if t.extra_turn_deg > self.max_extra_turn_deg {
                write!(
                    f,
                    "  POP of bone {} at {:.0} %",
                    t.worst_bone,
                    t.worst_moment * 100.0
                )?;
            }
            writeln!(f)?;
        }
        write!(
            f,
            "mean jolt {:.0} deg/s, mean foot slide {:.1} cm",
            self.mean_jolt_deg_per_sec(),
            self.mean_foot_slide_m() * 100.0
        )
    }
}

/// Plays every transition between `states` that `transition` allows, at many moments, and measures
/// what it adds to the two clips: pops, jolts and sliding feet.
///
/// `machine` is only copied. Its automatic transitions are left out.
pub fn audit_transitions<S: Copy + Eq, T: Into<Transition>>(
    humanoid: &HumanoidRig,
    clips: &[PoseClip],
    machine: &AnimStateMachine<S>,
    states: &[AuditedState<S>],
    config: &TransitionAuditConfig,
    transition: impl Fn(S, S) -> Option<T>,
) -> TransitionAuditReport<S> {
    let mut machine = machine.clone();
    machine.clear_on_finish_transitions();
    let audit = Audit {
        humanoid,
        clips,
        machine,
        config,
        legs: Side::ALL.map(|side| Leg::measure(humanoid, side)),
    };
    let own: Vec<Vec<Roughness>> = states.iter().map(|state| audit.alone(state)).collect();
    let mut transitions = Vec::new();
    for (from, from_own) in states.iter().zip(&own) {
        for (to, to_own) in states.iter().zip(&own) {
            if from.state != to.state
                && let Some(how) = transition(from.state, to.state)
            {
                let limits: Vec<Roughness> = from_own
                    .iter()
                    .zip(to_own)
                    .map(|(a, b)| a.max(*b))
                    .collect();
                transitions.push(audit.measure([from, to], &limits, how.into()));
            }
        }
    }
    TransitionAuditReport {
        transitions,
        max_extra_turn_deg: config.max_extra_turn_deg,
    }
}

struct Audit<'a, S> {
    humanoid: &'a HumanoidRig,
    clips: &'a [PoseClip],
    machine: AnimStateMachine<S>,
    config: &'a TransitionAuditConfig,
    legs: [Option<Leg>; 2],
}

/// A state machine with the poses of its last frames.
#[derive(Clone)]
struct Take<S> {
    machine: AnimStateMachine<S>,
    pose: LocalPose,
    before: LocalPose,
    /// Angular velocity of each bone in the last frame and in the one before, in degrees per second.
    spin: [Vec<Vec3>; 2],
}

impl<S: Copy + Eq> Take<S> {
    fn step(&mut self, dt: f32, params: AnimParams, humanoid: &HumanoidRig, clips: &[PoseClip]) {
        std::mem::swap(&mut self.pose, &mut self.before);
        self.machine
            .step(dt, params, humanoid.rig(), clips, &mut self.pose);
        self.spin.swap(0, 1);
        self.spin[0].clear();
        self.spin[0].extend(
            self.pose
                .transforms()
                .iter()
                .zip(self.before.transforms())
                .map(|(now, then)| {
                    let turn = now.rotation * then.rotation.conjugate();
                    quat_to_scaled_angle_axis(turn) * (1.0 / dt).to_degrees()
                }),
        );
    }

    fn roughness(&self) -> impl Iterator<Item = Roughness> + '_ {
        let [now, before] = &self.spin;
        now.iter().zip(before).map(|(now, before)| Roughness {
            spin: now.length(),
            jolt: now.distance(*before),
        })
    }
}

/// How fast a bone turns and how much its velocity changes from frame to frame, in degrees per
/// second.
#[derive(Clone, Copy, Debug, Default)]
struct Roughness {
    spin: f32,
    jolt: f32,
}

impl Roughness {
    fn max(self, other: Self) -> Self {
        Self {
            spin: self.spin.max(other.spin),
            jolt: self.jolt.max(other.jolt),
        }
    }
}

impl<S: Copy + Eq> Audit<'_, S> {
    /// The most that each bone does while a state plays from start to end.
    fn alone(&self, state: &AuditedState<S>) -> Vec<Roughness> {
        let mut take = self.start(state);
        let mut most = vec![Roughness::default(); self.humanoid.rig().bone_count()];
        for _ in 0..self.frames(state) {
            take.step(self.dt(), state.params, self.humanoid, self.clips);
            for (most, now) in most.iter_mut().zip(take.roughness()) {
                *most = most.max(now);
            }
        }
        most
    }

    fn measure(
        &self,
        [from, to]: [&AuditedState<S>; 2],
        limits: &[Roughness],
        how: Transition,
    ) -> TransitionQuality<S> {
        let mut out = TransitionQuality {
            from: from.state,
            to: to.state,
            extra_turn_deg: 0.0,
            worst_bone: 0,
            worst_moment: 0.0,
            jolt_deg_per_sec: 0.0,
            foot_slide_m: 0.0,
            worst_foot_slide_m: 0.0,
        };
        let moments = self.config.moments.max(1);
        let frames = self.frames(from);
        let mut source = self.start(from);
        let mut played = 0;
        for k in 0..moments {
            while played < k * frames / moments {
                source.step(self.dt(), from.params, self.humanoid, self.clips);
                played += 1;
            }
            let mut blend = source.clone();
            blend.machine.transition_to(to.state, how);
            let (jolt, slide) = self.watch(blend, [from, to], limits, |bone, extra| {
                if extra > out.extra_turn_deg {
                    out.extra_turn_deg = extra;
                    out.worst_bone = bone;
                    out.worst_moment = k as f32 / moments as f32;
                }
            });
            out.jolt_deg_per_sec += jolt / moments as f32;
            out.foot_slide_m += slide / moments as f32;
            out.worst_foot_slide_m = out.worst_foot_slide_m.max(slide);
        }
        out
    }

    fn dt(&self) -> f32 {
        self.config.dt.max(1e-4)
    }

    /// Frames for which a state is played.
    fn frames(&self, state: &AuditedState<S>) -> usize {
        let length = self
            .machine
            .length_of(state.state, state.params, self.clips);
        (length.clamp(0.0, 30.0) / self.dt()).ceil() as usize
    }

    /// Plays `state` for as many frames as it takes to measure its velocities.
    fn start(&self, state: &AuditedState<S>) -> Take<S> {
        let bones = self.humanoid.rig().bone_count();
        let bind = LocalPose::from_rig(self.humanoid.rig());
        let mut take = Take {
            machine: self.machine.clone(),
            pose: bind.clone(),
            before: bind,
            spin: [vec![Vec3::ZERO; bones], vec![Vec3::ZERO; bones]],
        };
        take.machine
            .transition_to(state.state, TransitionKind::Immediate);
        for _ in 0..3 {
            take.step(self.dt(), state.params, self.humanoid, self.clips);
        }
        take
    }

    /// Follows a transition. `extra_turn` is told how far each bone turns beyond the clips. Returns
    /// the largest jolt and the slide of the feet.
    fn watch(
        &self,
        mut blend: Take<S>,
        [from, to]: [&AuditedState<S>; 2],
        limits: &[Roughness],
        mut extra_turn: impl FnMut(usize, f32),
    ) -> (f32, f32) {
        let dt = self.dt();
        let mut models = [(); 2].map(|()| ModelPose::from_rig(self.humanoid.rig()));
        models[0].compute_from(self.humanoid.rig(), &blend.pose);
        let (mut jolt, mut slide) = (0.0_f32, 0.0_f32);
        for frame in 0..(self.config.window / dt) as usize {
            blend.step(dt, to.params, self.humanoid, self.clips);
            for (bone, (now, limit)) in blend.roughness().zip(limits).enumerate() {
                extra_turn(bone, (now.spin - limit.spin) * dt);
                jolt = jolt.max(now.jolt - limit.jolt);
            }
            let forward = match self.config.ground {
                GroundMotion::Root => blend.machine.root_motion().translation,
                GroundMotion::Ramp { seconds } => {
                    let t = ((frame as f32 + 0.5) * dt / seconds.max(dt)).min(1.0);
                    let speed = from.ground_speed + (to.ground_speed - from.ground_speed) * t;
                    Vec3::Z * speed * dt
                }
            };
            let [now, before] = &mut models;
            std::mem::swap(now, before);
            now.compute_from(self.humanoid.rig(), &blend.pose);
            slide += self.slide(now, before, forward);
        }
        (jolt, slide)
    }

    /// Distance by which the standing foot moves over the ground while the character moves
    /// `forward`. With both feet down, that is the one that moves less: the other one may be
    /// swinging just above the ground.
    fn slide(&self, now: &ModelPose, before: &ModelPose, forward: Vec3) -> f32 {
        let ankle = self.humanoid.bind_ankle_height();
        self.legs
            .iter()
            .flatten()
            .filter_map(|leg| {
                let [(ball, height), (then, height_then)] =
                    [now, before].map(|m| leg.sole(m, ankle));
                let weight = 1.0 - height.max(height_then) / STANDING;
                (weight > 0.0).then(|| weight * (ball - then + forward).with_y(0.0).length())
            })
            .reduce(f32::min)
            .unwrap_or(0.0)
    }
}
