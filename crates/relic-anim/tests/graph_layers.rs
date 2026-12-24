//! Clips that stay in step, movement and events through transitions, and layers.

use relic_anim::{
    AnimEvent, AnimGraph, AnimLayer, AnimParams, AnimStateMachine, AnimStateSource, BlendSpace1D,
    BoneTrack, Entry, GaitGenerator, GaitParams, HumanoidBone, HumanoidRig, IdleParams, LocalPose,
    PoseClip, Rig, RootMotionMode, TransitionKind, TransitionRules,
};
use relic_core::Transform;
use relic_core::glam::{Quat, Vec3};

const DT: f32 = 1.0 / 60.0;
const PLANTS: [&str; 2] = ["l", "r"];

fn rig() -> Rig {
    let mut b = Rig::builder();
    let hips = b.add_root("hips", Transform::IDENTITY);
    b.add_bone("arm", hips, Transform::IDENTITY);
    b.build().expect("rig")
}

/// A limp: the height of the hips tells the place between the two plants.
fn limp(name: &str, duration: f32, left: f32, right: f32) -> PoseClip {
    let keys = [0.0, left, right, duration];
    let wrap = (duration - right) / (duration - right + left);
    let heights = [1.0 - wrap, 0.0, 1.0, 1.0 - wrap].map(|y| Vec3::Y * y);
    PoseClip::new(name, duration)
        .with_track(BoneTrack::new(0).with_translations(keys.to_vec(), heights.to_vec()))
        .with_event(AnimEvent::new(left, PLANTS[0]))
        .with_event(AnimEvent::new(right, PLANTS[1]))
        .with_sync_markers(&PLANTS)
}

#[test]
fn blended_clips_reach_their_markers_together() {
    let rig = rig();
    // The second foot follows after half a cycle in one clip and after a quarter in the other.
    let clips = [limp("even", 1.0, 0.1, 0.6), limp("uneven", 0.8, 0.3, 0.5)];
    let mut space = BlendSpace1D::new().with_sample(0.0, 0).with_sample(1.0, 1);
    let [mut pose, mut scratch] = [(); 2].map(|()| LocalPose::from_rig(&rig));
    for param in [0.3, 0.7] {
        for _ in 0..200 {
            space.evaluate(DT, param, &rig, &clips, &mut scratch, &mut pose);
            let height = pose.get(0).expect("hips").position.y;
            // Both clips are at the same place between the plants, so mixing them loses nothing.
            let cycle = space.phase();
            let expected = if cycle < 0.5 {
                2.0 * cycle
            } else {
                2.0 - 2.0 * cycle
            };
            assert!((height - expected).abs() < 1e-3, "{height} at {cycle}");
        }
    }
}

#[test]
fn a_single_clip_plays_evenly_whatever_its_markers() {
    let rig = rig();
    let clips = [limp("uneven", 1.0, 0.2, 0.4)];
    let mut space = BlendSpace1D::new().with_sample(0.0, 0);
    let [mut pose, mut scratch, mut expected] = [(); 3].map(|()| LocalPose::from_rig(&rig));
    for frame in 1..150 {
        space.evaluate(DT, 0.0, &rig, &clips, &mut scratch, &mut pose);
        let time = 0.2 + frame as f32 * DT;
        clips[0].sample_into(&rig, time, relic_core::LoopMode::Loop, &mut expected);
        let [a, b] = [&pose, &expected].map(|p| p.get(0).expect("hips").position.y);
        assert!((a - b).abs() < 2e-3, "{a} and {b} in frame {frame}");
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Act {
    Walk,
    Run,
    Idle,
}

fn gaits() -> (HumanoidRig, Vec<PoseClip>, AnimStateMachine<Act>) {
    let h = HumanoidRig::standard();
    let clips = vec![
        GaitGenerator::walk(&h, &GaitParams::default().with_speed(1.4)),
        GaitGenerator::run(&h, &GaitParams::default().with_speed(3.5)),
        GaitGenerator::idle(&h, &IdleParams::default()),
    ];
    let machine = AnimStateMachine::new(h.rig(), Act::Walk, AnimStateSource::looping_clip(0))
        .with_state(Act::Run, AnimStateSource::looping_clip(1))
        .with_state(Act::Idle, AnimStateSource::looping_clip(2));
    (h, clips, machine)
}

#[test]
fn the_feet_stay_in_step_and_each_plant_is_heard_once() {
    let (h, clips, machine) = gaits();
    let kinds = [
        TransitionKind::ADAPTIVE,
        TransitionKind::default(),
        TransitionKind::Crossfade { duration: 0.3 },
    ];
    for kind in kinds {
        for start in 0..20 {
            let mut machine = machine.clone();
            let mut pose = LocalPose::from_rig(h.rig());
            let mut events = Vec::new();
            for frame in 0..220 {
                if frame == 60 + start * 3 {
                    machine.transition_to(Act::Run, kind.entering(Entry::SamePhase));
                }
                machine.step(DT, AnimParams::default(), h.rig(), &clips, &mut pose);
                machine.collect_events(&clips, &mut events);
            }
            let plants: Vec<&str> = events.iter().map(|e| e.name.as_str()).collect();
            assert!(plants.len() > 6);
            for pair in plants.windows(2) {
                assert_ne!(pair[0], pair[1], "{kind:?} at {start}: {plants:?}");
            }
        }
    }
}

#[test]
fn the_character_changes_its_speed_smoothly_with_its_steps() {
    let (h, clips, machine) = gaits();
    for kind in [
        TransitionKind::ADAPTIVE,
        TransitionKind::default(),
        TransitionKind::Crossfade { duration: 0.3 },
    ] {
        let mut machine = machine.clone();
        let mut pose = LocalPose::from_rig(h.rig());
        let mut speeds = Vec::new();
        for frame in 0..180 {
            match frame {
                40 => assert!(machine.transition_to(Act::Run, kind)),
                110 => assert!(machine.transition_to(Act::Idle, kind)),
                _ => {}
            }
            machine.step(DT, AnimParams::default(), h.rig(), &clips, &mut pose);
            speeds.push(machine.root_motion().translation.z / DT);
        }
        for (frame, speed) in [(39, 1.4), (105, 3.5), (179, 0.0)] {
            let off = (speeds[frame] - speed).abs();
            assert!(off < 0.05, "{kind:?}: {} in frame {frame}", speeds[frame]);
        }
        let jump = speeds.windows(2).map(|w| (w[1] - w[0]).abs());
        let jump = jump.fold(0.0, f32::max);
        assert!(jump < 0.5, "{kind:?}: speed jumps by {jump} m/s");
    }
}

#[test]
fn movement_of_the_root_bone_leaves_the_pose_and_moves_the_character() {
    let rig = rig();
    let path = |name: &str, speed: f32| {
        let end = Quat::from_rotation_y(0.0);
        PoseClip::new(name, 1.0).with_track(
            BoneTrack::new(0)
                .with_translations(vec![0.0, 1.0], vec![Vec3::Y, Vec3::Y + Vec3::Z * speed])
                .with_rotations(vec![0.0, 1.0], vec![end; 2]),
        )
    };
    let clips = [path("slow", 1.0), path("fast", 3.0)];
    let space = BlendSpace1D::new().with_sample(0.0, 0).with_sample(1.0, 1);
    let mut machine = AnimStateMachine::new(&rig, 0, AnimStateSource::Blend1D(space))
        .with_state(1, AnimStateSource::looping_clip(1))
        .with_root_motion(RootMotionMode::PlanarXz);
    let mut pose = LocalPose::from_rig(&rig);
    let mut distance = 0.0;
    for _ in 0..120 {
        machine.step(DT, AnimParams::from_scalar(0.5), &rig, &clips, &mut pose);
        distance += machine.root_motion().translation.z;
        let hips = pose.get(0).expect("hips").position;
        assert!(hips.distance(Vec3::Y) < 1e-5, "in place: {hips}");
    }
    assert!((distance - 4.0).abs() < 0.02, "{distance} m in 2 s");
    machine.transition_to(1, TransitionKind::ADAPTIVE);
    for _ in 0..60 {
        machine.step(DT, AnimParams::default(), &rig, &clips, &mut pose);
    }
    let speed = machine.root_motion().translation.z / DT;
    assert!((speed - 3.0).abs() < 0.02, "{speed}");
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Arm {
    Free,
    Wave,
}

fn arm_layer(rig: &Rig, mask: relic_anim::BoneMask) -> AnimLayer<Arm, (), Arm> {
    let machine = AnimStateMachine::new(rig, Arm::Free, AnimStateSource::Empty)
        .with_state(Arm::Wave, AnimStateSource::one_shot_clip(1));
    let rules = TransitionRules::new()
        .rule(Arm::Free, Arm::Wave)
        .on(Arm::Wave)
        .rule(Arm::Wave, Arm::Free)
        .at_end();
    let graph = AnimGraph::new(machine, rules).expect("valid rules");
    AnimLayer::new(rig, graph, mask).with_fade(0.1)
}

fn still(name: &str, turn: f32) -> PoseClip {
    let turn = vec![Quat::from_rotation_x(turn); 2];
    let track = |bone| BoneTrack::new(bone).with_rotations(vec![0.0, 0.5], turn.clone());
    PoseClip::new(name, 0.5)
        .with_track(track(0))
        .with_track(track(1))
        .with_event(AnimEvent::new(0.25, "wave"))
}

#[test]
fn a_layer_fades_in_on_its_bones_and_out_again() {
    let rig = rig();
    let clips = [still("base", 0.5), still("wave", 1.5)];
    let mut mask = relic_anim::BoneMask::zeros(rig.bone_count());
    mask.set_branch_weight(&rig, 1, 1.0);
    for additive in [false, true] {
        let mut layer = arm_layer(&rig, mask.clone());
        if additive {
            layer = layer.additive_to(LocalPose::from_rig(&rig));
        }
        let mut events = Vec::new();
        let mut angles: Vec<[f32; 2]> = Vec::new();
        for frame in 0..80 {
            let mut pose = LocalPose::from_rig(&rig);
            clips[0].sample_into(&rig, 0.0, relic_core::LoopMode::Loop, &mut pose);
            if frame == 10 {
                layer.trigger(Arm::Wave);
            }
            layer.step(DT, &(), &rig, &clips, &mut pose);
            layer.collect_events(&clips, &mut events);
            angles.push([0, 1].map(|b| 2.0 * pose.get(b).expect("bone").rotation.x.asin()));
        }
        assert!(angles.iter().all(|a| (a[0] - 0.5).abs() < 1e-4), "masked");
        let arm: Vec<f32> = angles.iter().map(|a| a[1]).collect();
        let top = if additive { 2.0 } else { 1.5 };
        assert!((arm[9] - 0.5).abs() < 1e-4 && (arm[25] - top).abs() < 1e-3);
        assert!((arm[70] - 0.5).abs() < 1e-4, "gone again");
        let jump = arm.windows(2).map(|w| (w[1] - w[0]).abs());
        assert!(jump.fold(0.0, f32::max) < 0.4 * (top - 0.5));
        assert!(!layer.is_visible());
        assert_eq!(events.len(), 1, "heard once");
    }
}

#[test]
fn a_person_waves_while_walking() {
    let (h, mut clips, mut walk) = gaits();
    clips[1] = GaitGenerator::wave(&h);
    let mut layer = arm_layer(h.rig(), h.upper_body_mask());
    let hand = h.bone(HumanoidBone::RightForearm).expect("forearm");
    let foot = h.bone(HumanoidBone::LeftFoot).expect("foot");
    let mut changed = 0.0_f32;
    for frame in 0..90 {
        let mut pose = LocalPose::from_rig(h.rig());
        walk.step(DT, AnimParams::default(), h.rig(), &clips, &mut pose);
        let before = pose.clone();
        if frame == 5 {
            layer.trigger(Arm::Wave);
        }
        layer.step(DT, &(), h.rig(), &clips, &mut pose);
        assert_eq!(pose.get(foot), before.get(foot), "the legs walk on");
        let [a, b] = [&pose, &before].map(|p| p.get(hand).expect("forearm").rotation);
        changed = changed.max(a.angle_between(b));
    }
    assert!(changed > 0.5, "the arm waves");
}
