//! Carries the movement of the character over a transition ([`RootBlend`]).

use relic_core::math::smoothstep;

use super::mix::Travel;

/// Blends the velocity of the last state into that of the new one, in step with the pose.
#[derive(Clone, Copy, Debug, Default)]
pub(super) enum RootBlend {
    #[default]
    Done,
    /// The difference in velocity halves every `half_life` seconds.
    Decay { offset: Travel, half_life: f32 },
    /// The old velocity is faded out.
    Fade {
        velocity: Travel,
        elapsed: f32,
        duration: f32,
    },
}

impl RootBlend {
    /// Movement in a step of `dt` seconds in which the new state alone moves by `new`.
    pub(super) fn apply(&mut self, dt: f32, new: Travel) -> Travel {
        match self {
            Self::Done => new,
            Self::Decay { offset, half_life } => {
                *offset = offset.scaled((-dt / half_life.max(1e-3)).exp2());
                let out = new.plus(offset.scaled(dt));
                if offset.shift.length() + offset.turn.length() < 1e-3 {
                    *self = Self::Done;
                }
                out
            }
            Self::Fade {
                velocity,
                elapsed,
                duration,
            } => {
                *elapsed += dt;
                if elapsed >= duration {
                    *self = Self::Done;
                    return new;
                }
                let share = smoothstep(0.0, *duration, *elapsed);
                velocity.scaled(dt).lerp(new, share)
            }
        }
    }
}
