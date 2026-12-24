//! Keeping feet where they stand: the per-foot contact state of the animator.

use glam::Vec3;
use relic_core::math::smoothstep;

use crate::math::decay_spring_damper_exact_vec3;

/// Below this clearance (over leg length) the sole counts as touching the ground.
const TOUCH: f32 = 0.014;
/// Above this clearance the foot has left it.
const LEAVE: f32 = 0.030;
/// How far a planted foot may trail the animation, over leg length, before it takes a step.
const PATIENCE: f32 = 0.13;
/// Farther off than this, over leg length, the character was moved, not animated.
const TELEPORT: f32 = 0.70;
/// Duration of a corrective step in seconds.
const STEP_TIME: f32 = 0.26;

/// What one foot is doing on the ground.
///
/// Offsets are horizontal, in world space, from where the animation puts the ball of the foot to
/// where it is shown.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum FootContact {
    /// In the air; a leftover offset fades out.
    Swing { offset: Vec3, velocity: Vec3 },
    /// Standing with the ball of the foot at `anchor`.
    Planted { anchor: Vec3 },
    /// Lifted to catch up with the animation while that says the foot is standing.
    Stepping { from: Vec3, elapsed: f32 },
}

impl Default for FootContact {
    fn default() -> Self {
        Self::Swing {
            offset: Vec3::ZERO,
            velocity: Vec3::ZERO,
        }
    }
}

impl FootContact {
    /// Next state and the displacement of the foot, for a foot whose animated ball is at `ball`
    /// (world space, height ignored) with its sole `clearance` meters above the ground.
    ///
    /// `may_step` is false while the other foot is stepping: one of the two has to stand.
    pub(super) fn advance(
        self,
        ball: Vec3,
        clearance: f32,
        leg: f32,
        may_step: bool,
        dt: f32,
    ) -> (Self, Vec3) {
        let ball = ball.with_y(0.0);
        let rest = |offset: Vec3| {
            let anchor = ball + offset;
            (Self::Planted { anchor }, offset)
        };
        match self {
            Self::Swing { offset, velocity } => {
                let (offset, velocity) = decay_spring_damper_exact_vec3(offset, velocity, 0.07, dt);
                if clearance < TOUCH * leg {
                    rest(offset)
                } else {
                    (Self::Swing { offset, velocity }, offset)
                }
            }
            Self::Planted { anchor } => {
                let offset = anchor - ball;
                let far = offset.length() / leg.max(1e-3);
                if far > TELEPORT {
                    (Self::default(), Vec3::ZERO)
                } else if clearance > LEAVE * leg {
                    let velocity = Vec3::ZERO;
                    (Self::Swing { offset, velocity }, offset)
                } else if far > PATIENCE && (may_step || far > 2.0 * PATIENCE) {
                    let from = offset;
                    (Self::Stepping { from, elapsed: 0.0 }, offset)
                } else {
                    (self, offset)
                }
            }
            Self::Stepping { from, elapsed } => {
                let elapsed = elapsed + dt;
                let t = elapsed / STEP_TIME;
                if t >= 1.0 {
                    return rest(Vec3::ZERO);
                }
                let height = (0.35 * from.length()).min(0.09 * leg);
                let offset = from * (1.0 - smoothstep(0.0, 1.0, t))
                    + Vec3::Y * (height * (std::f32::consts::PI * t).sin());
                if clearance > LEAVE * leg {
                    let velocity = Vec3::ZERO;
                    (Self::Swing { offset, velocity }, offset)
                } else {
                    (Self::Stepping { from, elapsed }, offset)
                }
            }
        }
    }

    pub(super) const fn is_stepping(&self) -> bool {
        matches!(self, Self::Stepping { .. })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const DT: f32 = 1.0 / 60.0;

    #[test]
    fn a_standing_foot_stays_until_it_is_too_far_and_then_steps() {
        let mut foot = FootContact::default();
        let mut drift = 0.0;
        let mut stepped = false;
        let mut last = Vec3::ZERO;
        for i in 0..120 {
            // The character is pushed forwards while the animation stands still.
            drift += 0.3 * DT;
            let ball = Vec3::Z * drift;
            let (next, offset) = foot.advance(ball, 0.0, 0.8, true, DT);
            let shown = ball + offset;
            if matches!(next, FootContact::Planted { .. })
                && matches!(foot, FootContact::Planted { .. })
            {
                assert!(shown.distance(last) < 1e-5, "slides at frame {i}");
            }
            assert!(shown.distance(last) < 0.03 || i == 0, "jumps at frame {i}");
            stepped |= next.is_stepping();
            foot = next;
            last = shown;
        }
        assert!(stepped);
    }

    #[test]
    fn moving_the_character_far_away_drops_the_anchor() {
        let (foot, _) = FootContact::default().advance(Vec3::ZERO, 0.0, 0.8, true, DT);
        let (_, offset) = foot.advance(Vec3::X * 5.0, 0.0, 0.8, true, DT);
        assert_eq!(offset, Vec3::ZERO);
    }
}
