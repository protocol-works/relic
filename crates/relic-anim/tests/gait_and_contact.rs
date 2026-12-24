//! Ground contact, timing and gaze of generated motion and of the animator that plays it.

use glam::Vec3;
use relic_anim::{
    AnimStateSource, ClipAuditThresholds, GaitCycle, GaitGenerator, GaitKind, GaitParams,
    HumanoidAnimator, HumanoidBone, HumanoidRig, IdleParams, JumpParams, LocalPose, LocomotionSet,
    ModelPose, PoseClip, Rig, Side, SitParams, TransitionKind, audit_clip_with_thresholds,
};
use relic_core::{LoopMode, Transform};

/// The standard rig at `scale`, with toes and eyes.
fn person(scale: f32) -> HumanoidRig {
    let source = HumanoidRig::standard_rig();
    let mut b = Rig::builder();
    for i in 0..source.bone_count() {
        let mut tf = source.bind_transform(i);
        tf.position *= scale;
        let name = source.bone_name(i).unwrap_or("bone");
        match source.parent(i) {
            None => b.add_root(name, tf),
            Some(p) => b.add_bone(name, p, tf),
        };
    }
    for side in ["l", "r"] {
        let foot = source.bone_index(&format!("{side}_foot")).expect("foot");
        let toe = Transform::from_xyz(0.0, -0.065 * scale, 0.13 * scale);
        b.add_bone(format!("{side}_toe"), foot, toe);
    }
    let head = source.bone_index("head").expect("head");
    for (name, x) in [("l_eye", -0.032), ("r_eye", 0.032)] {
        b.add_bone(
            name,
            head,
            Transform::from_xyz(x * scale, 0.07 * scale, 0.08 * scale),
        );
    }
    HumanoidRig::from_rig_by_name(&b.build().expect("valid rig"))
}

fn model_at(h: &HumanoidRig, clip: &PoseClip, t: f32) -> ModelPose {
    let mut pose = LocalPose::from_rig(h.rig());
    clip.sample_into(h.rig(), t, LoopMode::Loop, &mut pose);
    let mut model = ModelPose::from_rig(h.rig());
    model.compute_from(h.rig(), &pose);
    model
}

/// Largest distance the ball of the left foot moves over the ground while it is flat, when the
/// character travels at `speed`.
fn slide(h: &HumanoidRig, clip: &PoseClip, cycle: &GaitCycle) -> f32 {
    let toe = h.toe(Side::Left).expect("toe");
    let spots: Vec<Vec3> = (0..=20)
        .map(|i| {
            let u = cycle.duty_factor * (0.16 + 0.80 * i as f32 / 20.0);
            let t = u * cycle.duration;
            model_at(h, clip, t).transform(toe).position + Vec3::Z * (cycle.speed * t)
        })
        .collect();
    spots
        .iter()
        .map(|p| p.distance(spots[0]))
        .fold(0.0, f32::max)
}

const GAITS: [(GaitKind, f32); 7] = [
    (GaitKind::Walk, 0.5),
    (GaitKind::Walk, 1.0),
    (GaitKind::Walk, 1.3),
    (GaitKind::Walk, 1.9),
    (GaitKind::Run, 2.4),
    (GaitKind::Run, 3.5),
    (GaitKind::Run, 6.0),
];

fn gait(h: &HumanoidRig, kind: GaitKind, speed: f32) -> (GaitCycle, PoseClip) {
    let params = GaitParams::new().with_speed(speed);
    let clip = match kind {
        GaitKind::Walk => GaitGenerator::walk(h, &params),
        GaitKind::Run => GaitGenerator::run(h, &params),
    };
    (GaitCycle::plan(h, kind, &params), clip)
}

/// Largest distance between `points` and the first of them.
fn spread(points: &[Vec3]) -> f32 {
    points
        .iter()
        .map(|p| p.distance(points[0]))
        .fold(0.0, f32::max)
}

fn feet(h: &HumanoidRig, model: &ModelPose) -> [Vec3; 2] {
    [HumanoidBone::LeftFoot, HumanoidBone::RightFoot]
        .map(|b| model.transform(h.bone(b).expect("foot")).position)
}

#[test]
fn stance_feet_do_not_slide_at_any_speed_or_size() {
    for scale in [0.6, 1.0, 1.15] {
        let h = person(scale);
        for (kind, speed) in GAITS {
            // Equal speeds relative to the leg length.
            let (cycle, clip) = gait(&h, kind, speed * f32::sqrt(scale));
            let slid = slide(&h, &clip, &cycle);
            assert!(slid < 0.01, "{kind:?} {speed} x{scale} slides {slid} m");

            // Joint speeds follow the cadence, so what is bounded is the turn per cycle.
            let thresholds = ClipAuditThresholds {
                max_angular_velocity_deg_per_sec: (620.0 / cycle.duration).max(900.0),
                ..ClipAuditThresholds::default()
            };
            let report = audit_clip_with_thresholds(&h, &clip, cycle.speed, &thresholds);
            assert!(report.is_clean(), "{kind:?} {speed} x{scale}: {report}");
        }
    }
}

#[test]
fn stride_and_contact_time_follow_speed_and_leg_length() {
    let adult = person(1.0);
    let cycles: Vec<GaitCycle> = GAITS.iter().map(|(k, v)| gait(&adult, *k, *v).0).collect();
    for (cycle, (_, speed)) in cycles.iter().zip(GAITS) {
        assert!((cycle.speed - speed).abs() < 1e-3);
        assert!((cycle.stride_length / cycle.duration - cycle.speed).abs() < 1e-3);
        // Only a walk has a phase with both feet on the ground.
        assert_eq!(cycle.duty_factor > 0.5, cycle.kind == GaitKind::Walk);
    }
    for pair in cycles.windows(2) {
        assert!(pair[1].stride_length > pair[0].stride_length);
        assert!(pair[1].duty_factor < pair[0].duty_factor);
    }
    let (child, _) = gait(&person(0.6), GaitKind::Walk, 1.0);
    assert!(
        child.duration < cycles[1].duration,
        "short legs step faster"
    );
}

#[test]
fn walking_legs_bend_like_legs() {
    let h = person(1.0);
    let (cycle, clip) = gait(&h, GaitKind::Walk, 1.3);
    let angles = |u: f32| {
        let mut pose = LocalPose::from_rig(h.rig());
        clip.sample_into(h.rig(), u * cycle.duration, LoopMode::Loop, &mut pose);
        [HumanoidBone::LeftThigh, HumanoidBone::LeftCalf]
            .map(|b| h.decode_bone_angles(b, &pose).expect("mapped")[0])
    };
    let [hip_strike, _] = angles(0.0);
    let [hip_late, knee_late] = angles(0.45);
    let [_, knee_swing] = angles(0.74);
    assert!(hip_strike > 20.0, "leg reaches forward: {hip_strike}");
    assert!(hip_late < -5.0, "hip extends behind the body: {hip_late}");
    assert!(
        knee_late < 25.0,
        "stance knee stays nearly straight: {knee_late}"
    );
    assert!(
        (50.0..75.0).contains(&knee_swing),
        "knee folds: {knee_swing}"
    );
}

#[test]
fn a_jump_follows_gravity_and_lands_where_it_started() {
    let h = person(1.0);
    let clip = GaitGenerator::jump(&h, &JumpParams::new().with_height(0.40));
    let hips = h.bone(HumanoidBone::Hips).expect("hips");
    let height = |t: f32| model_at_once(&h, &clip, t).transform(hips).position.y;
    let time = |name: &str| {
        clip.events()
            .iter()
            .find(|e| e.name == name)
            .expect("event")
            .time
    };
    let (takeoff, landing) = (time("jump_takeoff"), time("jump_land"));
    let apex = height(0.5 * (takeoff + landing));
    assert!((apex - height(0.0) - 0.40).abs() < 0.03, "apex {apex}");

    // Constant downwards acceleration in the air, away from the key poses at both ends.
    let e = 0.25 * (landing - takeoff);
    let mid = 0.5 * (takeoff + landing);
    let g = (2.0 * height(mid) - height(mid - e) - height(mid + e)) / (e * e);
    assert!((g - 9.81).abs() < 1.5, "falls with {g} m/s^2");

    for (a, b) in feet(&h, &model_at_once(&h, &clip, 0.0))
        .iter()
        .zip(feet(&h, &model_at_once(&h, &clip, clip.duration)))
    {
        assert!(a.distance(b) < 0.03, "lands off the spot: {a} {b}");
    }
}

fn model_at_once(h: &HumanoidRig, clip: &PoseClip, t: f32) -> ModelPose {
    let mut pose = LocalPose::from_rig(h.rig());
    clip.sample_into(h.rig(), t, LoopMode::Once, &mut pose);
    let mut model = ModelPose::from_rig(h.rig());
    model.compute_from(h.rig(), &pose);
    model
}

#[test]
fn standing_and_sitting_feet_stay_on_their_spot() {
    let h = person(1.0);
    let sit = GaitGenerator::sit_down(&h, &SitParams::new());
    let stand = GaitGenerator::stand_up(&h, &SitParams::new());
    let idle = GaitGenerator::idle(&h, &IdleParams::default());
    for clip in [&sit, &stand, &idle] {
        for foot in 0..2 {
            let spots: Vec<Vec3> = (0..=30)
                .map(|i| {
                    let t = clip.duration * i as f32 / 30.0;
                    feet(&h, &model_at_once(&h, clip, t))[foot]
                })
                .collect();
            let moved = spread(&spots);
            assert!(moved < 0.006, "'{}' moves a foot by {moved} m", clip.name);
        }
    }
    // Standing up starts exactly where sitting down ended.
    let hips = h.bone(HumanoidBone::Hips).expect("hips");
    let seated = model_at_once(&h, &sit, sit.duration)
        .transform(hips)
        .position;
    let rising = model_at_once(&h, &stand, 0.0).transform(hips).position;
    assert!(seated.distance(rising) < 1e-3);
    assert!(seated.y < 0.62, "sits on the chair: {seated}");
}

#[test]
fn a_locomotion_set_covers_the_speed_range_in_order() {
    let h = person(1.0);
    let set = LocomotionSet::new(&h, 4.0, &IdleParams::default(), &GaitParams::new());
    assert_eq!(set.clips.len(), set.speeds.len());
    assert_eq!(set.speeds[0], 0.0);
    assert!(
        set.speeds.windows(2).all(|w| w[1] > w[0]),
        "{:?}",
        set.speeds
    );
    assert!(set.speeds.last().is_some_and(|v| *v >= 4.0));
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Act {
    Move,
    Jump,
}

const DT: f32 = 1.0 / 60.0;

fn animator(h: &HumanoidRig) -> HumanoidAnimator<Act> {
    let set = LocomotionSet::new(h, 4.0, &IdleParams::default(), &GaitParams::new());
    let blend = set.blend_space(0);
    let mut clips = set.clips;
    clips.push(GaitGenerator::jump(h, &JumpParams::new()));
    clips.push(GaitGenerator::wave(h));
    let jump = clips.len() - 2;
    HumanoidAnimator::new(h.clone(), clips, Act::Move, AnimStateSource::Blend1D(blend))
        .with_state(Act::Jump, AnimStateSource::one_shot_clip(jump))
}

/// Total distance the balls of the feet travel over the ground while they touch it, per meter
/// walked by a character whose clip is played for `clip_speed`.
fn skating(
    h: &HumanoidRig,
    mut animator: HumanoidAnimator<Act>,
    speed: f32,
    clip_speed: f32,
) -> f32 {
    let toes = Side::ALL.map(|s| h.toe(s).expect("toe"));
    let mut last = [Vec3::ZERO; 2];
    let mut slid = 0.0;
    let mut z = 0.0;
    for i in 0..300 {
        z += speed * DT;
        animator.set_transform(Vec3::Z * z, 0.0);
        animator.step_flat(DT, clip_speed);
        for (toe, last) in toes.iter().zip(&mut last) {
            let now = animator.model_pose().transform(*toe).position;
            let floor = h.rig().bind_model_matrix(*toe).w_axis.y;
            if i > 60 && now.y < floor + 0.006 && last.y < floor + 0.006 {
                slid += (now - *last).with_y(0.0).length();
            }
            *last = now;
        }
    }
    slid / (speed * 240.0 * DT)
}

#[test]
fn the_animator_holds_feet_that_the_clip_would_slide() {
    let h = person(1.0);
    // The character moves a fifth slower than the clip it plays.
    let free = skating(&h, animator(&h).with_foot_lock(false), 1.0, 1.25);
    let held = skating(&h, animator(&h), 1.0, 1.25);
    assert!(free > 0.10, "the mismatch slides without the lock: {free}");
    assert!(held < 0.35 * free, "held {held}, free {free}");
}

#[test]
fn eyes_reach_a_target_before_the_head_does() {
    let h = person(1.0);
    let mut animator = animator(&h);
    let head = h.bone(HumanoidBone::Head).expect("head");
    let eye = h.eye(Side::Left).expect("eye");
    let yaw = |a: &HumanoidAnimator<Act>, bone: usize| {
        let ahead = a.model_pose().transform(bone).rotation * Vec3::Z;
        ahead.x.atan2(ahead.z)
    };
    for _ in 0..30 {
        animator.set_look_at(Some(Vec3::new(0.0, 1.6, 3.0)));
        animator.step_flat(DT, 0.0);
    }
    let target = Vec3::new(2.0, 1.6, 3.0);
    let mut last = yaw(&animator, head);
    let mut early = None;
    for i in 0..90 {
        animator.set_look_at(Some(target));
        animator.step_flat(DT, 0.0);
        let now = yaw(&animator, head);
        assert!((now - last).abs() < 0.08, "head snaps at frame {i}");
        last = now;
        if i == 6 {
            early = Some((yaw(&animator, eye), now));
        }
    }
    let (eye_early, head_early) = early.expect("sampled");
    let wanted = 2.0_f32.atan2(3.0);
    assert!(eye_early > 0.6 * wanted, "eyes lead: {eye_early}");
    assert!(head_early < 0.6 * eye_early, "head follows: {head_early}");
    assert!(
        (yaw(&animator, eye) - wanted).abs() < 0.08,
        "eyes end on target"
    );
}

#[test]
fn gestures_and_dead_blended_jumps_do_not_pop() {
    let h = person(1.0);
    let mut animator = animator(&h);
    let wave = animator.clips().len() - 1;
    let hand = h.bone(HumanoidBone::RightHand).expect("hand");
    let mut last = None;
    for i in 0..240 {
        match i {
            40 => animator.play_upper_body_overlay(wave, LoopMode::Loop, 1.0),
            120 => animator.clear_upper_body_overlay(),
            170 => {
                let kind = TransitionKind::DeadBlend {
                    half_life: 0.1,
                    duration: 0.25,
                };
                assert!(animator.set_state_with(Act::Jump, kind));
                assert!(animator.is_transitioning());
            }
            _ => {}
        }
        animator.step_flat(DT, 0.0);
        let now = animator.model_pose().transform(hand).position;
        if let Some(last) = last {
            let speed = now.distance(last) / DT;
            assert!(speed < 9.0, "hand jumps at frame {i}: {speed} m/s");
        }
        last = Some(now);
    }
}
