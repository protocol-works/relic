//! Rules of an animation graph: conditions, triggers, windows, priorities and interruption.

use relic_anim::{
    AnimGraph, AnimParams, AnimStateMachine, AnimStateSource, BoneTrack, Entry, LocalPose,
    PoseClip, Rig, RuleError, TransitionKind, TransitionRules,
};
use relic_core::Transform;
use relic_core::glam::Vec3;

const DT: f32 = 1.0 / 60.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Act {
    Idle,
    Walk,
    Run,
    Jump,
    Hit,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Press {
    Jump,
    Hit,
}

#[derive(Clone, Copy, Debug, Default)]
struct Input {
    speed: f32,
}

type Rules = TransitionRules<Act, Input, Press>;

struct Stage {
    rig: Rig,
    clips: Vec<PoseClip>,
    graph: AnimGraph<Act, Input, Press>,
    pose: LocalPose,
}

fn machine(rig: &Rig) -> AnimStateMachine<Act> {
    AnimStateMachine::new(rig, Act::Idle, AnimStateSource::looping_clip(0))
        .with_state(Act::Walk, AnimStateSource::looping_clip(0))
        .with_state(Act::Run, AnimStateSource::looping_clip(0))
        .with_state(Act::Jump, AnimStateSource::one_shot_clip(1))
        .with_state(Act::Hit, AnimStateSource::one_shot_clip(1))
}

fn rig() -> Rig {
    let mut rig = Rig::builder();
    rig.add_root("hips", Transform::IDENTITY);
    rig.build().expect("rig")
}

impl Stage {
    fn new(rules: impl Into<Rules>) -> Self {
        let rig = rig();
        let clip = |name: &str, duration: f32| {
            let keys = vec![Vec3::ZERO, Vec3::Y];
            PoseClip::new(name, duration)
                .with_track(BoneTrack::new(0).with_translations(vec![0.0, duration], keys))
        };
        Self {
            clips: vec![clip("cycle", 1.0), clip("action", 0.5)],
            graph: AnimGraph::new(machine(&rig), rules).expect("valid rules"),
            pose: LocalPose::from_rig(&rig),
            rig,
        }
    }

    fn step(&mut self, speed: f32) -> Option<Act> {
        let input = Input { speed };
        self.graph
            .step(DT, &input, &self.rig, &self.clips, &mut self.pose)
    }

    /// Frames until the state changes, and the new state.
    fn until_change(&mut self, speed: f32) -> (u32, Act) {
        (1..600)
            .find_map(|frame| self.step(speed).map(|act| (frame, act)))
            .expect("a rule fires")
    }
}

const CUT: TransitionKind = TransitionKind::Immediate;

#[test]
fn conditions_decide_and_a_minimum_time_stops_flicker() {
    let mut stage = Stage::new(
        Rules::new()
            .rule_from([Act::Idle, Act::Run], Act::Walk)
            .when(|p| p.speed > 0.1)
            .when(|p| p.speed < 2.0)
            .after_seconds(0.5)
            .rule(Act::Walk, Act::Run)
            .when(|p| p.speed >= 2.0)
            .after_seconds(0.5),
    );
    for _ in 0..40 {
        assert_eq!(stage.step(0.0), None);
    }
    assert_eq!(stage.step(1.0), Some(Act::Walk));
    let mut changes = 0;
    for frame in 0..120 {
        let speed = if frame % 2 == 0 { 1.9 } else { 2.1 };
        changes += u32::from(stage.step(speed).is_some());
    }
    assert!((3..=4).contains(&changes), "{changes} changes in 2 s");
}

#[test]
fn a_trigger_waits_a_moment_and_is_used_once() {
    let rules = || {
        Rules::new()
            .rule(Act::Walk, Act::Jump)
            .on(Press::Jump)
            .rule(Act::Idle, Act::Walk)
            .when(|p| p.speed > 0.1)
            .rule(Act::Jump, Act::Walk)
            .at_end()
    };
    let mut stage = Stage::new(rules());
    stage.graph.trigger(Press::Jump);
    for _ in 0..6 {
        assert_eq!(stage.step(0.0), None, "nothing to do with it when idle");
    }
    assert_eq!(stage.step(1.0), Some(Act::Walk));
    assert_eq!(stage.step(1.0), Some(Act::Jump), "pressed a little early");
    let (frames, act) = stage.until_change(1.0);
    assert_eq!(act, Act::Walk);
    assert!((29..=33).contains(&frames), "the whole jump: {frames}");
    for _ in 0..60 {
        assert_eq!(stage.step(1.0), None, "used up");
    }

    let mut stage = Stage::new(rules());
    stage.graph.trigger(Press::Jump);
    for _ in 0..20 {
        stage.step(0.0);
    }
    stage.step(1.0);
    assert_eq!(stage.step(1.0), None, "pressed much too early");
}

#[test]
fn a_window_lets_a_state_go_at_its_time() {
    let mut stage = Stage::new(
        Rules::new()
            .rule(Act::Idle, Act::Walk)
            .within_phases(0.505, 0.51)
            .when(|p| p.speed > 0.0),
    );
    let (frames, _) = stage.until_change(1.0);
    assert!((30..=33).contains(&frames), "{frames}");

    let mut stage = Stage::new(Rules::new().rule(Act::Idle, Act::Walk).after_phase(0.8));
    let (frames, _) = stage.until_change(1.0);
    assert!((48..=50).contains(&frames), "{frames}");
}

#[test]
fn the_highest_priority_wins_then_the_first_rule() {
    let rules = |hit: i32| {
        Rules::new()
            .rule_from_any(Act::Jump)
            .on(Press::Jump)
            .rule_from_any(Act::Hit)
            .on(Press::Hit)
            .priority(hit)
    };
    for (priority, expected) in [(0, Act::Jump), (5, Act::Hit), (-5, Act::Jump)] {
        let mut stage = Stage::new(rules(priority));
        stage.graph.trigger(Press::Hit);
        stage.graph.trigger(Press::Jump);
        assert_eq!(stage.step(0.0), Some(expected));
    }
}

#[test]
fn a_locked_transition_yields_only_to_a_higher_priority() {
    let fade = TransitionKind::Crossfade { duration: 0.3 };
    let rules = |priority: i32| {
        Rules::new()
            .rule(Act::Idle, Act::Jump)
            .on(Press::Jump)
            .blend(fade)
            .locked()
            .rule_from_any(Act::Hit)
            .when(|p| p.speed > 1.0)
            .blend(CUT)
            .priority(priority)
    };
    for (priority, frames) in [(0, 18..=21), (1, 1..=1)] {
        let mut stage = Stage::new(rules(priority));
        assert_eq!(stage.step(0.0), None, "there is a pose to blend from");
        stage.graph.trigger(Press::Jump);
        assert_eq!(stage.step(0.0), Some(Act::Jump));
        let (waited, act) = stage.until_change(2.0);
        assert_eq!(act, Act::Hit);
        assert!(frames.contains(&waited), "{waited} at priority {priority}");
    }
}

#[test]
fn rules_that_cannot_work_are_refused() {
    let rig = rig();
    let small = || AnimStateMachine::new(&rig, Act::Idle, AnimStateSource::looping_clip(0));
    let unknown = Rules::new().rule(Act::Idle, Act::Run).after_seconds(1.0);
    let error = AnimGraph::new(small(), unknown).expect_err("no such state");
    assert_eq!(error, RuleError::UnknownState(Act::Run));
    let always = Rules::new().rule(Act::Idle, Act::Run).enter(Entry::Start);
    let error = AnimGraph::new(machine(&rig), always).expect_err("fires always");
    assert_eq!(error, RuleError::Unconditional(Act::Run));
}

#[test]
fn inputs_drive_blend_spaces() {
    use relic_anim::BlendSpace1D;
    let rig = rig();
    let still = |name: &str, y: f32| {
        PoseClip::new(name, 1.0)
            .with_track(BoneTrack::new(0).with_translations(vec![0.0, 1.0], vec![Vec3::Y * y; 2]))
    };
    let clips = [still("low", 0.0), still("high", 2.0)];
    let space = BlendSpace1D::new().with_sample(0.0, 0).with_sample(4.0, 1);
    let machine = AnimStateMachine::new(&rig, Act::Walk, AnimStateSource::Blend1D(space));
    let mut graph = AnimGraph::new(machine, Rules::new())
        .expect("no rules")
        .with_drive(|p| AnimParams::from_scalar(p.speed));
    let mut pose = LocalPose::from_rig(&rig);
    graph.step(DT, &Input { speed: 3.0 }, &rig, &clips, &mut pose);
    assert!((pose.get(0).expect("hips").position.y - 1.5).abs() < 1e-5);
}
