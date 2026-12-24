//! A gesture of the upper body that fades in and out over the locomotion ([`UpperBodyOverlay`]).

use relic_core::LoopMode;
use relic_core::math::smoothstep;

use crate::clip::PoseClip;
use crate::pose::{BoneMask, LocalPose};
use crate::rig::Rig;

#[derive(Clone, Debug)]
pub(super) struct UpperBodyOverlay {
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

impl UpperBodyOverlay {
    /// Starts a gesture. One that replaces another takes over at the level that was reached.
    pub(super) fn start(
        last: Option<&Self>,
        clip_index: usize,
        loop_mode: LoopMode,
        weight: f32,
    ) -> Self {
        Self {
            clip_index,
            loop_mode,
            weight: weight.clamp(0.0, 1.0),
            cursor_time: 0.0,
            fade: Fade::In(last.map_or(0.0, |o| o.fade.level())),
        }
    }

    pub(super) const fn fade_out(&mut self) {
        self.fade = Fade::Out(self.fade.level());
    }

    /// Advances by `dt` and blends the gesture into `pose`. Returns whether it goes on.
    pub(super) fn apply(
        &mut self,
        dt: f32,
        rig: &Rig,
        clips: &[PoseClip],
        mask: &BoneMask,
        scratch: &mut LocalPose,
        pose: &mut LocalPose,
    ) -> bool {
        let (Some(clip), Some(fade)) = (clips.get(self.clip_index), self.fade.advance(dt)) else {
            return false;
        };
        self.fade = fade;
        self.cursor_time += dt;
        if self.loop_mode == LoopMode::Once
            && matches!(fade, Fade::In(_))
            && self.cursor_time >= clip.duration - Fade::TIME
        {
            self.fade_out();
        }
        clip.sample_into(rig, self.cursor_time, self.loop_mode, scratch);
        let level = smoothstep(0.0, 1.0, fade.level());
        pose.blend_masked(scratch, mask, self.weight * level);
        true
    }
}
