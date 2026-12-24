//! Motion matching as one state of a graph, next to states that play a clip.

use std::sync::Arc;

use relic_anim::{
    AnimGraph, AnimParams, AnimStateMachine, AnimStateSource, AuditedState, Entry, GaitGenerator,
    GaitParams, HumanoidBone, HumanoidRig, IdleParams, JumpParams, LocalPose, MotionDatabase,
    MotionMatching, PoseClip, Side, TransitionAuditConfig, TransitionKind, TransitionRules,
    audit_transitions,
};
use relic_core::LoopMode;
use relic_core::glam::Vec2;

const DT: f32 = 1.0 / 60.0;
const IDLE: usize = 0;
const WALK: usize = 1;
const RUN: usize = 2;
const JUMP: usize = 3;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Act {
    Move,
    Jump,
}

fn stage() -> (HumanoidRig, Vec<PoseClip>, AnimStateMachine<Act>) {
    let h = HumanoidRig::standard();
    let clips = vec![
        GaitGenerator::idle(&h, &IdleParams::default()),
        GaitGenerator::walk(&h, &GaitParams::default().with_speed(1.4)),
        GaitGenerator::run(&h, &GaitParams::default().with_speed(3.5)),
        GaitGenerator::jump(&h, &JumpParams::default()),
    ];
    let bone = |b| h.bone(b).expect("bone");
    let mut database = MotionDatabase::builder(
        bone(HumanoidBone::Hips),
        bone(HumanoidBone::foot(Side::Left)),
        bone(HumanoidBone::foot(Side::Right)),
    );
    for clip in [IDLE, WALK, RUN] {
        database.add_clip(clip, &clips[clip], LoopMode::Loop, h.rig());
    }
    let motion = MotionMatching::new(Arc::new(database.build()), h.rig());
    let source = AnimStateSource::Motion(Box::new(motion));
    let machine = AnimStateMachine::new(h.rig(), Act::Move, source)
        .with_state(Act::Jump, AnimStateSource::one_shot_clip(JUMP))
        .with_prepared_entries(&h, &clips);
    (h, clips, machine)
}

/// Largest turn of a bone between two poses, in degrees.
fn turn(a: &LocalPose, b: &LocalPose) -> f32 {
    a.transforms()
        .iter()
        .zip(b.transforms())
        .map(|(a, b)| a.rotation.angle_between(b.rotation).to_degrees())
        .fold(0.0, f32::max)
}

/// Largest turn of a bone from frame to frame that a clip has by itself, in degrees.
fn own_turn(h: &HumanoidRig, clip: &PoseClip) -> f32 {
    let at = |frame: usize| {
        let mut pose = LocalPose::from_rig(h.rig());
        clip.sample_into(h.rig(), frame as f32 * DT, LoopMode::Once, &mut pose);
        pose
    };
    let frames = (clip.duration / DT) as usize;
    (0..frames)
        .map(|k| turn(&at(k), &at(k + 1)))
        .fold(0.0, f32::max)
}

#[test]
fn it_picks_the_gait_for_the_speed_and_changes_it_without_a_pop() {
    let (h, clips, mut machine) = stage();
    let mut pose = LocalPose::from_rig(h.rig());
    let mut last: Option<LocalPose> = None;
    for (speed, moves) in [(0.0, 0.0), (1.4, 1.4), (3.5, 3.5), (1.4, 1.4), (0.0, 0.0)] {
        let mut distance = 0.0;
        for frame in 0..150 {
            let params = AnimParams::from_vec2(Vec2::new(0.0, speed));
            machine.step(DT, params, h.rig(), &clips, &mut pose);
            if let Some(last) = &last {
                let turn = turn(last, &pose);
                assert!(
                    turn < 16.0,
                    "{turn} degrees in frame {frame} at {speed} m/s"
                );
            }
            last = Some(pose.clone());
            if frame >= 90 {
                distance += machine.root_motion().translation.z;
            }
        }
        assert!(
            (distance - moves).abs() < 0.05,
            "{distance} m at {speed} m/s"
        );
    }
}

#[test]
fn it_does_not_fidget_when_nothing_changes() {
    let (h, clips, mut machine) = stage();
    let mut pose = LocalPose::from_rig(h.rig());
    for speed in [0.0, 1.4, 3.5] {
        let (mut jumps, mut last) = (0, None::<f32>);
        for frame in 0..300 {
            machine.step(
                DT,
                AnimParams::from_scalar(speed),
                h.rig(),
                &clips,
                &mut pose,
            );
            let phase = machine.current_phase(&clips);
            if let Some(last) = last
                && frame > 90
                && (phase - last).rem_euclid(1.0) > 0.1
            {
                jumps += 1;
            }
            last = Some(phase);
        }
        assert_eq!(jumps, 0, "at {speed} m/s");
    }
}

#[test]
fn steps_go_on_when_nothing_changes() {
    let (h, clips, mut machine) = stage();
    let mut pose = LocalPose::from_rig(h.rig());
    let mut events = Vec::new();
    for frame in 0..600 {
        machine.step(DT, AnimParams::from_scalar(1.4), h.rig(), &clips, &mut pose);
        if frame >= 60 {
            machine.collect_events(&clips, &mut events);
        }
    }
    let expected = 2.0 * 540.0 * DT / clips[WALK].duration;
    let off = (events.len() as f32 - expected).abs();
    assert!(off <= 1.5, "{} plants, not {expected}", events.len());
    assert!(events.windows(2).all(|w| w[0].name != w[1].name));
}

#[test]
fn a_graph_jumps_from_it_and_lands_in_it() {
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct Jump;
    let (h, clips, machine) = stage();
    let rules = TransitionRules::new()
        .rule(Act::Move, Act::Jump)
        .on(Jump)
        .rule(Act::Jump, Act::Move)
        .after_phase(0.85);
    let mut graph = AnimGraph::new(machine, rules)
        .expect("valid rules")
        .with_drive(|speed: &f32| AnimParams::from_scalar(*speed));
    let mut pose = LocalPose::from_rig(h.rig());
    let mut last: Option<LocalPose> = None;
    let limit = 2.0 + own_turn(&h, &clips[JUMP]).max(own_turn(&h, &clips[WALK]));
    let mut changes = vec![];
    for frame in 0..400 {
        if frame == 200 {
            graph.trigger(Jump);
        }
        changes.extend(graph.step(DT, &1.4, h.rig(), &clips, &mut pose));
        if let Some(last) = &last {
            let turn = turn(last, &pose);
            assert!(turn < limit, "{turn} degrees in frame {frame}, not {limit}");
        }
        last = Some(pose.clone());
    }
    assert_eq!(changes, [Act::Jump, Act::Move]);
    let speed = graph.machine().root_motion().translation.z / DT;
    assert!((speed - 1.4).abs() < 0.05, "walks on at {speed} m/s");
}

#[test]
fn transitions_into_and_out_of_it_do_not_pop() {
    let (h, clips, machine) = stage();
    for speed in [0.0, 1.4, 3.5] {
        let states = [
            AuditedState::new(Act::Move, speed),
            AuditedState::new(Act::Jump, 0.0),
        ];
        let config = TransitionAuditConfig::default();
        let report = audit_transitions(&h, &clips, &machine, &states, &config, |_, _| {
            Some(TransitionKind::ADAPTIVE.entering(Entry::BestMatch))
        });
        println!("{speed} m/s\n{report}\n");
        assert!(report.is_clean(), "{speed} m/s\n{report}");
    }
}
