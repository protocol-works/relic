//! Transitions between states: they neither pop nor add speed, whatever interrupts them.

use relic_anim::{
    AnimParams, AnimStateMachine, AnimStateSource, AuditedState, BlendSpace1D, Entry,
    GaitGenerator, GaitParams, HumanoidRig, IdleParams, Inertializer, JumpParams, LocalPose,
    PoseClip, PoseMotion, Transition, TransitionAuditConfig, TransitionAuditReport, TransitionKind,
    audit_transitions,
};
use relic_core::LoopMode;

const DT: f32 = 1.0 / 60.0;

const DEAD_BLEND: TransitionKind = TransitionKind::DeadBlend {
    half_life: 0.1,
    duration: 0.25,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Act {
    Idle,
    Walk,
    Run,
    Jump,
}

const SPEEDS: [(Act, f32); 4] = [
    (Act::Idle, 0.0),
    (Act::Walk, 1.4),
    (Act::Run, 3.5),
    (Act::Jump, 0.0),
];

fn stage() -> (HumanoidRig, Vec<PoseClip>, AnimStateMachine<Act>) {
    let h = HumanoidRig::standard();
    let clips = vec![
        GaitGenerator::idle(&h, &IdleParams::default()),
        GaitGenerator::walk(&h, &GaitParams::default().with_speed(1.4)),
        GaitGenerator::run(&h, &GaitParams::default().with_speed(3.5)),
        GaitGenerator::jump(&h, &JumpParams::default()),
    ];
    let machine = AnimStateMachine::new(h.rig(), Act::Idle, AnimStateSource::looping_clip(0))
        .with_state(Act::Walk, AnimStateSource::looping_clip(1))
        .with_state(Act::Run, AnimStateSource::looping_clip(2))
        .with_state(Act::Jump, AnimStateSource::one_shot_clip(3));
    (h, clips, machine)
}

fn audit(how: impl Into<Transition>) -> TransitionAuditReport<Act> {
    let how = how.into();
    let (h, clips, machine) = stage();
    let machine = machine.with_prepared_entries(&h, &clips);
    let states = SPEEDS.map(|(state, speed)| AuditedState::new(state, speed));
    let config = TransitionAuditConfig::default();
    audit_transitions(&h, &clips, &machine, &states, &config, |_, _| Some(how))
}

/// Largest turn of a bone between two poses, in degrees.
fn turn(a: &LocalPose, b: &LocalPose) -> f32 {
    a.transforms()
        .iter()
        .zip(b.transforms())
        .map(|(a, b)| a.rotation.angle_between(b.rotation).to_degrees())
        .fold(0.0, f32::max)
}

#[test]
fn changing_to_a_clip_that_does_the_same_thing_changes_nothing() {
    let (h, clips, _) = stage();
    let walk = &clips[1];
    let at = |time: f32| {
        let mut pose = LocalPose::from_rig(h.rig());
        walk.sample_into(h.rig(), time, LoopMode::Loop, &mut pose);
        pose
    };
    for k in 0..12 {
        let start = walk.duration * k as f32 / 12.0;
        let mut inertial = Inertializer::new(h.rig().bone_count(), 0.12);
        inertial.transition(
            PoseMotion::since(&at(start), &at(start - DT), DT),
            PoseMotion::since(&at(start), &at(start - DT), DT),
        );
        for frame in 1..40 {
            let clip = at(start + frame as f32 * DT);
            let mut shown = clip.clone();
            inertial.update_and_apply(DT, &mut shown);
            let off = turn(&shown, &clip);
            assert!(off < 0.1, "{off} degrees off at moment {k}, frame {frame}");
        }
    }
}

fn assert_no_pops(kind: TransitionKind) {
    let report = audit(kind);
    assert_eq!(report.transitions.len(), 12);
    println!("{kind:?}\n{report}\n");
    assert!(report.is_clean(), "{kind:?}\n{report}");
}

#[test]
fn inertialized_transitions_between_all_states_do_not_pop() {
    assert_no_pops(TransitionKind::default());
}

#[test]
fn dead_blended_transitions_between_all_states_do_not_pop() {
    assert_no_pops(DEAD_BLEND);
}

#[test]
fn adaptive_transitions_between_all_states_do_not_pop() {
    assert_no_pops(TransitionKind::ADAPTIVE);
}

#[test]
fn adaptive_transitions_are_smoother_than_springs() {
    let springs = audit(Entry::BestMatch);
    let adaptive = audit(TransitionKind::ADAPTIVE.entering(Entry::BestMatch));
    assert!(adaptive.mean_jolt_deg_per_sec() < 0.6 * springs.mean_jolt_deg_per_sec());
    assert!(adaptive.mean_foot_slide_m() < 1.05 * springs.mean_foot_slide_m());
}

#[test]
fn crossfades_between_all_states_do_not_pop() {
    assert_no_pops(TransitionKind::Crossfade { duration: 0.25 });
}

#[test]
fn the_audit_notices_a_hard_cut() {
    assert!(!audit(TransitionKind::Immediate).is_clean());
}

#[test]
fn feet_slide_less_from_the_best_matching_entry() {
    let start = audit(TransitionKind::ADAPTIVE.entering(Entry::Start));
    let best = audit(TransitionKind::ADAPTIVE.entering(Entry::BestMatch));
    assert!(best.is_clean(), "{best}");
    assert!(best.mean_foot_slide_m() < 0.85 * start.mean_foot_slide_m());
    assert!(best.mean_jolt_deg_per_sec() < 1.15 * start.mean_jolt_deg_per_sec());
}

#[test]
fn only_the_last_of_several_requests_counts() {
    let (h, clips, machine) = stage();
    let play = |requests: &[(Act, TransitionKind)]| {
        let mut machine = machine.clone();
        let mut poses = vec![];
        let mut pose = LocalPose::from_rig(h.rig());
        machine.transition_to(Act::Walk, TransitionKind::Immediate);
        for frame in 0..60 {
            if frame == 25 {
                for (state, kind) in requests {
                    assert!(machine.transition_to(*state, *kind));
                    assert_eq!(machine.current_state(), *state);
                }
            }
            machine.step(DT, AnimParams::default(), h.rig(), &clips, &mut pose);
            poses.push(pose.clone());
        }
        poses
    };
    let fade = TransitionKind::Crossfade { duration: 0.3 };
    let run = (Act::Run, TransitionKind::default());
    let detour = play(&[run, (Act::Idle, fade)]);
    assert!(detour == play(&[(Act::Idle, fade)]), "no trace of the run");
    let back = play(&[run, (Act::Walk, fade)]);
    assert!(back == play(&[]), "back again before anything was shown");
}

#[test]
fn a_transition_may_interrupt_another_at_any_time() {
    let (h, clips, machine) = stage();
    let kinds = [
        TransitionKind::default(),
        DEAD_BLEND,
        TransitionKind::ADAPTIVE,
        TransitionKind::Crossfade { duration: 0.3 },
    ];
    let states = [Act::Walk, Act::Run, Act::Idle, Act::Jump];
    for gap in [1, 3, 7] {
        for shift in 0..kinds.len() {
            let mut machine = machine.clone();
            let mut pose = LocalPose::from_rig(h.rig());
            let mut last: Option<LocalPose> = None;
            for frame in 0..120 {
                if frame > 20 && frame % gap == 0 {
                    let n = frame / gap;
                    machine.transition_to(states[n % 4], kinds[(n + shift) % kinds.len()]);
                }
                machine.step(DT, AnimParams::default(), h.rig(), &clips, &mut pose);
                if let Some(last) = &last {
                    let turn = turn(last, &pose);
                    assert!(turn < 26.0, "{turn} degrees at frame {frame}, gap {gap}");
                }
                last = Some(pose.clone());
            }
        }
    }
}

/// A machine that walks and has two more states with the walk clip.
fn walking(entry: Entry) -> (HumanoidRig, Vec<PoseClip>, AnimStateMachine<Act>) {
    let (h, clips, _) = stage();
    let space = BlendSpace1D::new().with_sample(1.4, 1).with_sample(3.5, 2);
    let machine = AnimStateMachine::new(h.rig(), Act::Walk, AnimStateSource::looping_clip(1))
        .with_state(Act::Run, AnimStateSource::Blend1D(space))
        .with_state(Act::Jump, AnimStateSource::one_shot_clip(3))
        .with_on_finish_transition(Act::Jump, Act::Walk, entry)
        .with_prepared_entries(&h, &clips);
    (h, clips, machine)
}

#[test]
fn a_state_with_the_same_motion_is_entered_where_the_last_one_was() {
    let params = AnimParams::from_scalar(1.4);
    for entry in [Entry::SamePhase, Entry::BestMatch] {
        let (h, clips, mut machine) = walking(entry);
        let mut unchanged = machine.clone();
        let [mut pose, mut expected] = [(); 2].map(|()| LocalPose::from_rig(h.rig()));
        for frame in 0..90 {
            if frame == 40 {
                assert!(machine.transition_to(Act::Run, entry));
            }
            machine.step(DT, params, h.rig(), &clips, &mut pose);
            unchanged.step(DT, params, h.rig(), &clips, &mut expected);
            // The table knows 48 places in the cycle, so it is off by half of one at most.
            let off = turn(&pose, &expected);
            let limit = if entry == Entry::SamePhase { 0.2 } else { 5.0 };
            assert!(off < limit, "{entry:?}: {off} degrees off at frame {frame}");
        }
    }
}

#[test]
fn a_jump_is_entered_near_its_start_and_left_when_it_is_over() {
    let (h, clips, mut machine) = walking(Entry::BestMatch);
    let mut pose = LocalPose::from_rig(h.rig());
    let mut frames = 0;
    for frame in 0..400 {
        if frame == 37 {
            machine.transition_to(Act::Jump, Entry::BestMatch);
        }
        machine.step(DT, AnimParams::default(), h.rig(), &clips, &mut pose);
        frames += u32::from(machine.current_state() == Act::Jump);
    }
    assert_eq!(machine.current_state(), Act::Walk);
    let played = frames as f32 * DT / clips[3].duration;
    assert!((0.7..1.1).contains(&played), "{played} of the jump");
}
