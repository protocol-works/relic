//! Where a transition enters the next state ([`Entry`]) and the table that knows the best place
//! ([`EntryTable`]).

use glam::Vec3;
use relic_core::LoopMode;

use crate::clip::PoseClip;
use crate::foot::Leg;
use crate::humanoid::{HumanoidBone, HumanoidRig, Side};
use crate::pose::{LocalPose, ModelPose};

/// Where a transition enters the next state.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Entry {
    /// At the start.
    #[default]
    Start,
    /// At this share of its length, `0.0..=1.0`.
    Phase(f32),
    /// At the same place in the cycle that the last state has reached, if both of them loop, so
    /// that the feet stay in step; see [`PoseClip::with_sync_markers`]. Otherwise at the start.
    SamePhase,
    /// Where pose, velocity and foot contacts are closest to those of the last state, looked up in
    /// a table made by [`crate::AnimStateMachine::prepare_entries`]. Without it, like
    /// [`Self::SamePhase`].
    BestMatch,
}

/// Phases of a clip that the table tells apart.
const PHASES: usize = 48;
/// A clip that plays once is entered in this first part of it, or its action would be cut short.
const LATEST_ONE_SHOT_ENTRY: f32 = 0.25;
/// Seconds for which a difference in velocity counts, relative to one in position.
const VELOCITY_TIME: f32 = 0.05;
/// What a foot that is down in one clip and up in the other costs, in square meters.
const CONTACT_COST: f32 = 0.02;
/// Sole height below which a foot may be standing, in meters.
const STANDING: f32 = 0.03;

/// Bones that are compared, and how much each of them counts.
const COMPARED: [(HumanoidBone, f32); 11] = [
    (HumanoidBone::Hips, 1.0),
    (HumanoidBone::Head, 0.5),
    (HumanoidBone::Chest, 0.5),
    (HumanoidBone::LeftCalf, 1.0),
    (HumanoidBone::RightCalf, 1.0),
    (HumanoidBone::LeftFoot, 1.5),
    (HumanoidBone::RightFoot, 1.5),
    (HumanoidBone::LeftForearm, 0.3),
    (HumanoidBone::RightForearm, 0.3),
    (HumanoidBone::LeftHand, 0.3),
    (HumanoidBone::RightHand, 0.3),
];

/// A place in a state.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Place {
    /// Share of the length.
    Share(f32),
    /// Place in the cycle of a state that loops, counted from the first sync marker.
    Cycle(f32),
}

impl Place {
    pub(super) const fn value(self) -> f32 {
        let (Self::Share(value) | Self::Cycle(value)) = self;
        value
    }
}

/// A clip and how it is played.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Playing {
    pub(super) clip: usize,
    pub(super) mode: LoopMode,
}

impl Playing {
    #[inline]
    const fn sort_key(self) -> (usize, u8) {
        let mode = match self.mode {
            LoopMode::Once => 0,
            LoopMode::Loop => 1,
            LoopMode::PingPong => 2,
        };
        (self.clip, mode)
    }
}

/// For every clip and place in it, the best place to enter each other clip at.
///
/// Places are those of [`Place::Cycle`] in clips that loop and of [`Place::Share`] in others.
#[derive(Clone, Debug, Default)]
pub(super) struct EntryTable {
    clips: Vec<Playing>,
    /// Phases to enter at, by source clip, target clip and phase of the source.
    phases: Vec<f32>,
}

impl EntryTable {
    pub(super) fn build(
        humanoid: &HumanoidRig,
        clips: &[PoseClip],
        mut played: Vec<Playing>,
    ) -> Self {
        played.sort_unstable_by_key(|p| p.sort_key());
        played.dedup();
        let motions: Vec<Motion> = played
            .iter()
            .map(|playing| Motion::sample(humanoid, clips.get(playing.clip), playing.mode))
            .collect();
        let mut phases = Vec::with_capacity(motions.len() * motions.len() * PHASES);
        for from in &motions {
            for (to, playing) in motions.iter().zip(&played) {
                let last = match playing.mode {
                    LoopMode::Once => (PHASES as f32 * LATEST_ONE_SHOT_ENTRY) as usize,
                    LoopMode::Loop | LoopMode::PingPong => PHASES,
                };
                phases.extend(from.moments.iter().map(|now| to.closest(now, last)));
            }
        }
        Self {
            clips: played,
            phases,
        }
    }

    /// Where to enter `to` when `from` has reached `place`.
    pub(super) fn look_up(&self, from: Playing, place: Place, to: Playing) -> Option<Place> {
        let phase = place.value();
        let index = |wanted: Playing| {
            self.clips
                .binary_search_by_key(&wanted.sort_key(), |c| c.sort_key())
                .ok()
        };
        let row = (phase.clamp(0.0, 1.0) * PHASES as f32).round() as usize;
        let row = match from.mode {
            LoopMode::Loop | LoopMode::PingPong => row % PHASES,
            LoopMode::Once => row.min(PHASES - 1),
        };
        let start = (index(from)? * self.clips.len() + index(to)?) * PHASES;
        let phase = self.phases.get(start + row).copied()?;
        Some(match to.mode {
            LoopMode::Loop => Place::Cycle(phase),
            LoopMode::Once | LoopMode::PingPong => Place::Share(phase),
        })
    }
}

/// What a body does at one moment of a clip.
#[derive(Clone, Copy, Debug, Default)]
struct Moment {
    /// Position and velocity of the compared bones.
    bones: [(Vec3, Vec3); COMPARED.len()],
    standing: [bool; 2],
}

impl Moment {
    fn cost(&self, other: &Self) -> f32 {
        let bones: f32 = COMPARED
            .iter()
            .zip(self.bones.iter().zip(&other.bones))
            .map(|((_, weight), (a, b))| {
                let velocity = (a.1 - b.1) * VELOCITY_TIME;
                weight * (a.0.distance_squared(b.0) + velocity.length_squared())
            })
            .sum();
        let contacts = self.standing.iter().zip(&other.standing);
        bones + CONTACT_COST * contacts.filter(|(a, b)| a != b).count() as f32
    }
}

struct Motion {
    moments: Vec<Moment>,
}

impl Motion {
    fn sample(humanoid: &HumanoidRig, clip: Option<&PoseClip>, mode: LoopMode) -> Self {
        let Some(clip) = clip else {
            return Self {
                moments: vec![Moment::default(); PHASES],
            };
        };
        let rig = humanoid.rig();
        let legs = Side::ALL.map(|side| Leg::measure(humanoid, side));
        let ankle = humanoid.bind_ankle_height();
        let dt = (clip.duration / PHASES as f32).clamp(1e-3, 1.0 / 30.0);
        let mut pose = LocalPose::from_rig(rig);
        let mut models = [(); 2].map(|()| ModelPose::from_rig(rig));
        let mut soles = Vec::with_capacity(PHASES);
        let mut moments: Vec<Moment> = (0..PHASES)
            .map(|k| {
                let place = k as f32 / PHASES as f32;
                let time = match mode {
                    LoopMode::Loop => clip.time_at_cycle(place),
                    LoopMode::Once | LoopMode::PingPong => clip.duration * place,
                };
                for (model, t) in models.iter_mut().zip([time, time + dt]) {
                    clip.sample_into(rig, t, mode, &mut pose);
                    model.compute_from(rig, &pose);
                }
                let [now, next] = &models;
                soles.push(legs.map(|leg| {
                    leg.map(|leg| {
                        let (ball, height) = leg.sole(now, ankle);
                        ((leg.sole(next, ankle).0 - ball) / dt, height)
                    })
                }));
                let bones = COMPARED.map(|(bone, _)| {
                    humanoid.bone(bone).map_or((Vec3::ZERO, Vec3::ZERO), |b| {
                        let [a, b] = [now, next].map(|m| m.transform(b).position);
                        (a, (b - a) / dt)
                    })
                });
                Moment {
                    bones,
                    standing: [false; 2],
                }
            })
            .collect();
        // The ground passes below the character as fast as the feet that stand on it.
        let (sum, count) = soles
            .iter()
            .filter_map(|pair| {
                pair.iter()
                    .flatten()
                    .copied()
                    .reduce(|a, b| if b.1 < a.1 { b } else { a })
            })
            .filter(|(_, height)| *height < STANDING)
            .fold((Vec3::ZERO, 0), |(sum, n), (v, _)| (sum + v, n + 1));
        let ground = sum / count.max(1) as f32;
        let tolerance = 0.3 + 0.4 * ground.length();
        for (moment, pair) in moments.iter_mut().zip(&soles) {
            moment.standing = pair.map(|sole| {
                sole.is_some_and(|(v, height)| {
                    height < STANDING && v.with_y(0.0).distance(ground.with_y(0.0)) < tolerance
                })
            });
        }
        Self { moments }
    }

    /// Phase of the moment among the first `last` that is most like `now`.
    fn closest(&self, now: &Moment, last: usize) -> f32 {
        self.moments
            .iter()
            .take(last.max(1))
            .map(|moment| moment.cost(now))
            .enumerate()
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map_or(0.0, |(k, _)| k as f32 / PHASES as f32)
    }
}
