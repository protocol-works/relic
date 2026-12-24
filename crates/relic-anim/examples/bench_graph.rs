//! Repeatable `--release` CPU benchmark of animation graphs on the standard humanoid: one step of a
//! state machine for each kind of state and transition, rules, layers and motion matching.

use std::error::Error;
use std::hint::black_box;
use std::sync::Arc;
use std::time::Instant;

use relic_anim::{
    AnimGraph, AnimLayer, AnimParams, AnimStateMachine, AnimStateSource, BlendSpace1D, BoneMask,
    Entry, GaitGenerator, GaitParams, HumanoidBone, HumanoidRig, IdleParams, JumpParams, LocalPose,
    MotionDatabase, MotionMatching, PoseClip, Side, Transition, TransitionKind, TransitionRules,
};
use relic_core::LoopMode;

const DT: f32 = 1.0 / 60.0;
/// Steps from one transition to the next.
const PERIOD: usize = 24;
const SAMPLES: usize = 24_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Act {
    Idle,
    Walk,
    Run,
    Jump,
    Blend,
    Matching,
}

struct Stage {
    humanoid: HumanoidRig,
    clips: Vec<PoseClip>,
    machine: AnimStateMachine<Act>,
}

fn stage() -> Option<Stage> {
    let h = HumanoidRig::standard();
    let clips = vec![
        GaitGenerator::idle(&h, &IdleParams::default()),
        GaitGenerator::walk(&h, &GaitParams::default().with_speed(1.4)),
        GaitGenerator::run(&h, &GaitParams::default().with_speed(3.5)),
        GaitGenerator::jump(&h, &JumpParams::default()),
    ];
    let mut database = MotionDatabase::builder(
        h.bone(HumanoidBone::Hips)?,
        h.bone(HumanoidBone::foot(Side::Left))?,
        h.bone(HumanoidBone::foot(Side::Right))?,
    );
    for (index, clip) in clips.iter().enumerate().take(3) {
        database.add_clip(index, clip, LoopMode::Loop, h.rig());
    }
    let matching = MotionMatching::new(Arc::new(database.build()), h.rig());
    let blend = BlendSpace1D::new()
        .with_sample(0.0, 0)
        .with_sample(1.4, 1)
        .with_sample(3.5, 2);
    let machine = AnimStateMachine::new(h.rig(), Act::Idle, AnimStateSource::looping_clip(0))
        .with_state(Act::Walk, AnimStateSource::looping_clip(1))
        .with_state(Act::Run, AnimStateSource::looping_clip(2))
        .with_state(Act::Jump, AnimStateSource::one_shot_clip(3))
        .with_state(Act::Blend, AnimStateSource::Blend1D(blend))
        .with_state(Act::Matching, AnimStateSource::Motion(Box::new(matching)));
    Some(Stage {
        humanoid: h,
        clips,
        machine,
    })
}

/// Runs `step` for each sample and prints how long it takes.
fn measure(name: &str, mut step: impl FnMut(usize)) {
    for k in 0..SAMPLES / 10 {
        step(k);
    }
    let mut times: Vec<u128> = Vec::with_capacity(SAMPLES);
    for k in 0..SAMPLES {
        let start = Instant::now();
        step(k);
        times.push(start.elapsed().as_nanos());
    }
    times.sort_unstable();
    let at = |share: f64| times[((SAMPLES - 1) as f64 * share) as usize] as f64 / 1000.0;
    println!(
        "{name:<44} median {:>6.2} us  p90 {:>6.2} us  max {:>7.2} us",
        at(0.5),
        at(0.9),
        at(1.0)
    );
}

fn main() -> Result<(), Box<dyn Error>> {
    let Stage {
        humanoid: h,
        clips,
        machine,
    } = stage().ok_or("the standard rig has hips and feet")?;
    let mut pose = LocalPose::from_rig(h.rig());
    println!("{} bones, one step of 1/60 s", h.rig().bone_count());

    let start = Instant::now();
    let machine = machine.with_prepared_entries(&h, &clips);
    println!(
        "table for BestMatch: {:.2} ms once",
        start.elapsed().as_secs_f64() * 1000.0
    );

    for (name, state) in [
        ("state: clip", Act::Walk),
        ("state: blend space", Act::Blend),
        ("state: motion matching", Act::Matching),
    ] {
        let mut machine = machine.clone();
        machine.transition_to(state, TransitionKind::Immediate);
        measure(name, |k| {
            let speed = 1.75 + 1.75 * (k as f32 * 0.02).sin();
            let params = AnimParams::from_scalar(speed);
            machine.step(DT, params, h.rig(), &clips, &mut pose);
            black_box(&pose);
        });
    }

    let transitions: [(&str, Transition); 4] = [
        (
            "transition: inertialized",
            TransitionKind::Inertialized { half_life: 0.09 }.into(),
        ),
        (
            "transition: crossfade in step",
            TransitionKind::Crossfade { duration: 0.35 }.entering(Entry::SamePhase),
        ),
        (
            "transition: adaptive",
            TransitionKind::ADAPTIVE.entering(Entry::Start),
        ),
        (
            "transition: adaptive, best match",
            TransitionKind::ADAPTIVE.entering(Entry::BestMatch),
        ),
    ];
    for (name, how) in transitions {
        let mut machine = machine.clone();
        measure(name, |k| {
            if k % PERIOD == 0 {
                let next = [Act::Walk, Act::Run][k / PERIOD % 2];
                machine.transition_to(next, how);
            }
            machine.step(DT, AnimParams::default(), h.rig(), &clips, &mut pose);
            black_box(&pose);
        });
    }

    let mut rules = TransitionRules::<Act, usize>::new();
    for (n, act) in [Act::Idle, Act::Walk, Act::Run, Act::Jump]
        .into_iter()
        .cycle()
        .take(32)
        .enumerate()
    {
        let when = move |k: &usize| k / PERIOD % 32 == n;
        rules = rules.rule_from_any(act).when(when).into();
    }
    let mut graph = AnimGraph::new(machine.clone(), rules)?;
    measure("graph: 32 rules", |k| {
        black_box(graph.step(DT, &k, h.rig(), &clips, &mut pose));
    });

    let waving = AnimStateMachine::new(h.rig(), Act::Idle, AnimStateSource::Empty)
        .with_state(Act::Walk, AnimStateSource::looping_clip(1));
    let rules = TransitionRules::<Act, usize>::new()
        .rule(Act::Idle, Act::Walk)
        .when(|k| k / 100 % 2 == 0)
        .rule(Act::Walk, Act::Idle)
        .when(|k| k / 100 % 2 == 1);
    let mask = BoneMask::ones(h.rig().bone_count());
    let mut layer = AnimLayer::new(h.rig(), AnimGraph::new(waving, rules)?, mask);
    measure("layer: one graph on top of a pose", |k| {
        layer.step(DT, &k, h.rig(), &clips, &mut pose);
        black_box(&pose);
    });
    Ok(())
}
