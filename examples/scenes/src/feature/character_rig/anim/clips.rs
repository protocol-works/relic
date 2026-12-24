//! Biomechanical 4-state humanoid gait clips (`Idle`, `Walk`, `Climb`, `Run`) for `character-rig`,
//! synthesized via `relic_anim`'s degree-based [`HumanoidRig`] + [`GaitGenerator`] DSL with zero
//! raw quaternion math.

use relic_anim::{GaitGenerator, GaitParams, HumanoidRig, IdleParams, PoseClip, Rig, StairParams};

/// Ground speeds in meters per second that the clips are made for.
pub(super) const WALK_SPEED: f32 = 0.96;
pub(super) const CLIMB_SPEED: f32 = 0.61;
pub(super) const RUN_SPEED: f32 = 2.05;

pub(super) const CLIP_IDLE: usize = 0;
pub(super) const CLIP_WALK: usize = 1;
pub(super) const CLIP_CLIMB: usize = 2;
pub(super) const CLIP_RUN: usize = 3;

/// Builds the 4-clip library `[idle, walk, climb, run]` bound to `rig` using
/// [`HumanoidRig::from_rig_by_name`] and [`GaitGenerator`].
pub(super) fn build_locomotion_clips(rig: &Rig) -> (HumanoidRig, Vec<PoseClip>) {
    let humanoid = HumanoidRig::from_rig_by_name(rig);

    let idle = GaitGenerator::idle(
        &humanoid,
        &IdleParams::new()
            .with_duration(2.6)
            .with_weight_shift(0.014)
            .with_breathing_deg(1.8)
            .with_elbow_relax_deg(18.0)
            .with_head_scan_yaw_deg(6.5),
    );
    let walk = GaitGenerator::walk(
        &humanoid,
        &GaitParams::new()
            .with_speed(WALK_SPEED)
            .with_arm_swing_scale(1.05)
            .with_lean_forward_deg(3.5),
    );
    let climb = GaitGenerator::climb_stairs(
        &humanoid,
        &StairParams::new()
            .with_cycle_duration(0.88)
            .with_step_height(0.14)
            .with_lean_forward_deg(9.5)
            .with_arm_drive_scale(1.05),
    );
    let run = GaitGenerator::run(&humanoid, &GaitParams::new().with_speed(RUN_SPEED));

    (humanoid, vec![idle, walk, climb, run])
}

#[cfg(test)]
mod tests {
    use relic_anim::audit_clip;
    use relic_core::Transform;

    use super::*;
    use crate::feature::character_rig::BONE_SPECS;

    #[test]
    fn all_four_character_rig_clips_pass_biomechanical_audit() {
        let mut builder = Rig::builder();
        for &(name, parent, offset) in &BONE_SPECS {
            let tf = Transform::from_xyz(offset[0], offset[1], offset[2]);
            match parent {
                None => {
                    builder.add_root(name, tf);
                }
                Some(p) => {
                    builder.add_bone(name, p, tf);
                }
            }
        }
        let rig = builder.build().expect("valid 24-bone character rig");
        let (humanoid, clips) = build_locomotion_clips(&rig);
        let expected_speeds = [0.0, WALK_SPEED, CLIMB_SPEED, RUN_SPEED];
        for (clip, expected_speed) in clips.iter().zip(expected_speeds) {
            let report = audit_clip(&humanoid, clip, expected_speed);
            assert!(
                report.is_clean(),
                "clip `{}` failed biomechanical audit:\n{report}",
                clip.name
            );
        }
    }
}
