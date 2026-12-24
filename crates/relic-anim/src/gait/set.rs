//! A family of gaits from standing to running that blend by ground speed ([`LocomotionSet`]).

use super::{GaitCycle, GaitGenerator, GaitKind, GaitParams, IdleParams};
use crate::clip::PoseClip;
use crate::graph::{BlendSample1D, BlendSpace1D};
use crate::humanoid::HumanoidRig;

/// Idle, walks and runs of one character, each with the ground speed it is made for.
///
/// Neighboring clips are close enough in speed that the feet barely slide between them.
#[derive(Clone, Debug, PartialEq)]
pub struct LocomotionSet {
    /// Clips from slowest to fastest; the first one is the idle.
    pub clips: Vec<PoseClip>,
    /// Ground speed of each clip in meters per second.
    pub speeds: Vec<f32>,
}

impl LocomotionSet {
    /// Builds the set for `humanoid` up to `top_speed` meters per second.
    ///
    /// `style` sets everything but speed and cadence, which follow from the ground speed.
    pub fn new(
        humanoid: &HumanoidRig,
        top_speed: f32,
        idle: &IdleParams,
        style: &GaitParams,
    ) -> Self {
        let mut style = *style;
        style.cycle_duration = None;
        let mut out = Self {
            clips: vec![GaitGenerator::idle(humanoid, idle)],
            speeds: vec![0.0],
        };
        // Relative to a comfortable walk; the gait changes between the last walk and first run.
        const STEPS: [f32; 8] = [0.35, 0.7, 1.0, 1.4, 1.75, 2.4, 3.6, 5.2];
        let comfortable = GaitCycle::plan(humanoid, GaitKind::Walk, &GaitParams::new()).speed;
        let top = if top_speed.is_finite() {
            top_speed
        } else {
            comfortable
        };
        for step in STEPS {
            let speed = step * comfortable;
            // One clip at or above the top speed closes the range.
            if out.speeds.last().is_some_and(|last| *last >= top) {
                break;
            }
            let params = style.with_speed(speed);
            let kind = GaitCycle::natural_kind(humanoid, speed);
            let clip = match kind {
                GaitKind::Walk => GaitGenerator::walk(humanoid, &params),
                GaitKind::Run => GaitGenerator::run(humanoid, &params),
            };
            out.clips.push(clip);
            out.speeds
                .push(GaitCycle::plan(humanoid, kind, &params).speed);
        }
        out
    }

    /// Blend space over ground speed, for clips stored from index `first_clip` on.
    pub fn blend_space(&self, first_clip: usize) -> BlendSpace1D {
        BlendSpace1D::from_samples(
            self.speeds
                .iter()
                .enumerate()
                .map(|(i, speed)| BlendSample1D::new(*speed, first_clip + i))
                .collect(),
        )
    }
}
