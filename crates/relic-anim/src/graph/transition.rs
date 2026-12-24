//! How a state machine gets from one state to the next ([`Transition`], [`TransitionKind`]).

use super::Entry;
use crate::inertialize::DEFAULT_INERTIAL_HALF_LIFE;

/// How [`crate::AnimStateMachine`] blends when switching between states.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TransitionKind {
    /// Instant single-clip switch smoothed via [`crate::Inertializer`] critically-damped springs.
    Inertialized {
        /// Spring decay half-life in seconds.
        half_life: f32,
    },
    /// Carries the old motion on with fading velocity while blending into the new clip; see
    /// [`crate::DeadBlender`]. Best between very different motions, where a spring would overshoot.
    DeadBlend {
        /// Time in seconds in which the velocity of the old motion halves.
        half_life: f32,
        /// Duration of the blend in seconds.
        duration: f32,
    },
    /// Like [`Self::DeadBlend`], but it takes longer the further the poses are apart, and picks
    /// for each bone how long its old motion lasts. A good choice whenever the states do not call
    /// for a certain duration.
    Adaptive {
        /// Shortest duration of the blend in seconds, for poses that are almost the same.
        shortest: f32,
        /// Longest duration of the blend in seconds.
        longest: f32,
    },
    /// Dual-evaluation linear crossfade ramp over `duration` seconds.
    Crossfade {
        /// Total crossfade duration in seconds.
        duration: f32,
    },
    /// Unblended hard cut on the next frame.
    Immediate,
}

impl Default for TransitionKind {
    fn default() -> Self {
        Self::Inertialized {
            half_life: DEFAULT_INERTIAL_HALF_LIFE,
        }
    }
}

impl TransitionKind {
    /// [`Self::Adaptive`] with durations that suit people.
    pub const ADAPTIVE: Self = Self::Adaptive {
        shortest: 0.2,
        longest: 0.5,
    };

    /// This blend, entering the next state at `entry`.
    pub const fn entering(self, entry: Entry) -> Transition {
        Transition { kind: self, entry }
    }
}

/// How to blend into the next state and where to enter it.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Transition {
    /// How to blend.
    pub kind: TransitionKind,
    /// Where to enter the next state.
    pub entry: Entry,
}

impl From<TransitionKind> for Transition {
    fn from(kind: TransitionKind) -> Self {
        kind.entering(Entry::Start)
    }
}

impl From<Entry> for Transition {
    fn from(entry: Entry) -> Self {
        TransitionKind::default().entering(entry)
    }
}
