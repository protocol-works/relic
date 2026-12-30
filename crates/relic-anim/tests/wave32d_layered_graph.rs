//! Wave 32D integration tests for `BoneMask::from_subtree`, `LayerBlendMode::{Override, Additive}`,
//! `AnimParam` / `AnimBlackboard` / `AnimTransition` / `TransitionCondition`, `LayeredAnimGraph`,
//! `RootMotionDelta` loop-wrap & transition continuity, and deterministic `EventTrack` notifies.

use glam::{Quat, Vec3};
use relic_anim::{
    AnimBlackboard, AnimEvent, AnimParam, AnimPoseLayer, AnimStateMachine, AnimStateSource,
    AnimTransition, ArmPose, BoneMask, BoneTrack, EventTrack, FloatCompare, GaitGenerator,
    GaitParams, HumanoidBone, HumanoidRig, IdleParams, LayerBlendMode, LayeredAnimGraph, LocalPose,
    PoseClip, Rig, RootMotionDelta, RootMotionMode, Side, TransitionCondition,
};
use relic_core::{LoopMode, Transform};

const DT_60: f32 = 1.0 / 60.0;

#[test]
fn subtree_bone_masks_and_per_joint_overrides_isolate_branches() {
    let humanoid = HumanoidRig::standard();
    let rig = humanoid.rig();

    let spine = humanoid.bone(HumanoidBone::Spine).expect("spine");
    let head = humanoid.bone(HumanoidBone::Head).expect("head");
    let l_upper_arm = humanoid.bone(HumanoidBone::LeftUpperArm).expect("l_arm");
    let l_hand = humanoid.bone(HumanoidBone::LeftHand).expect("l_hand");
    let r_hand = humanoid.bone(HumanoidBone::RightHand).expect("r_hand");
    let hips = humanoid.bone(HumanoidBone::Hips).expect("hips");
    let l_thigh = humanoid.bone(HumanoidBone::LeftThigh).expect("l_thigh");
    let r_foot = humanoid.bone(HumanoidBone::RightFoot).expect("r_foot");

    let mask = BoneMask::from_subtree(rig, spine, 1.0)
        .with_weight(head, 0.35)
        .with_subtree(rig, l_upper_arm, 0.2);

    // Lower-body & pelvis joints outside the spine subtree stay at 0.0.
    assert!(mask.weight(hips).abs() < 1e-6);
    assert!(mask.weight(l_thigh).abs() < 1e-6);
    assert!(mask.weight(r_foot).abs() < 1e-6);

    // Upper-body subtree receives 1.0, except overridden head (0.35) and left-arm subtree (0.2).
    assert!((mask.weight(spine) - 1.0).abs() < 1e-6);
    assert!((mask.weight(r_hand) - 1.0).abs() < 1e-6);
    assert!((mask.weight(head) - 0.35).abs() < 1e-6);
    assert!((mask.weight(l_upper_arm) - 0.2).abs() < 1e-6);
    assert!((mask.weight(l_hand) - 0.2).abs() < 1e-6);

    // Complementary mask forms a partition of unity across every joint.
    let lower_complement = mask.inverted();
    for b in 0..rig.bone_count() {
        assert!(
            (mask.weight(b) + lower_complement.weight(b) - 1.0).abs() < 1e-6,
            "joint {b} weights did not sum to 1.0"
        );
    }
}

#[test]
fn additive_aim_offset_identity_negation_and_multi_layer_composition() {
    let humanoid = HumanoidRig::standard();
    let rig = humanoid.rig();
    let spine = humanoid.bone(HumanoidBone::Spine).expect("spine");
    let chest = humanoid.bone(HumanoidBone::Chest).expect("chest");
    let l_foot = humanoid.bone(HumanoidBone::LeftFoot).expect("l_foot");
    let r_arm = humanoid.bone(HumanoidBone::RightUpperArm).expect("r_arm");

    let reference = humanoid.pose().build();
    let aim_up_pose = humanoid.pose().lean_forward_deg(-30.0).build();
    let aim_right_pose = humanoid.pose().chest_twist_deg(40.0).build();

    // 1. Identity when additive == reference (for any weight) or when weight == 0.0.
    let walk_clip = GaitGenerator::walk(&humanoid, &GaitParams::default().with_speed(1.4));
    let mut base = LocalPose::from_rig(rig);
    walk_clip.sample_into(rig, 0.25, LoopMode::Loop, &mut base);

    let mut zero_delta = base.clone();
    zero_delta.blend_additive(&reference, &reference, 0.85);
    let mut zero_weight = base.clone();
    zero_weight.blend_additive(&aim_up_pose, &reference, 0.0);
    for b in 0..rig.bone_count() {
        let orig = base.get(b).expect("bone");
        let zd = zero_delta.get(b).expect("bone");
        let zw = zero_weight.get(b).expect("bone");
        assert!(orig.position.distance(zd.position) < 1e-6);
        assert!((1.0 - orig.rotation.dot(zd.rotation).abs()) < 1e-6);
        assert!(orig.position.distance(zw.position) < 1e-6);
        assert!((1.0 - orig.rotation.dot(zw.rotation).abs()) < 1e-6);
    }

    // 2. Unit weight onto reference reproduces the additive target pose; negative weight inverts delta.
    let mut unit = reference.clone();
    unit.blend_additive(&aim_up_pose, &reference, 1.0);
    assert!(
        unit.get(spine)
            .expect("spine")
            .rotation
            .angle_between(aim_up_pose.get(spine).expect("spine").rotation)
            < 1e-5
    );

    let mut pos_half = reference.clone();
    pos_half.blend_additive(&aim_up_pose, &reference, 0.5);
    let mut neg_half = reference.clone();
    neg_half.blend_additive(&aim_up_pose, &reference, -0.5);
    let ref_rot = reference.get(spine).expect("spine").rotation;
    let d_pos = ref_rot.conjugate() * pos_half.get(spine).expect("spine").rotation;
    let d_neg = ref_rot.conjugate() * neg_half.get(spine).expect("spine").rotation;
    // Opposite pitch deltas compose back to identity.
    assert!((d_pos * d_neg).angle_between(Quat::IDENTITY) < 1e-4);

    // 3. Multi-layer composition in `LayeredAnimGraph`:
    // Base locomotion (Walk) + Arm-carry Override layer + Aim-Pitch & Aim-Yaw Additive layers.
    let carry_pose = humanoid
        .pose()
        .arm(
            Side::Right,
            ArmPose::new()
                .with_shoulder_swing_deg(55.0)
                .with_elbow_bend_deg(75.0),
        )
        .build();
    let pose_to_clip = |name: &str, p: &LocalPose| {
        let mut c = PoseClip::new(name, 1.0);
        for (idx, tf) in p.transforms().iter().enumerate() {
            c.add_track(
                BoneTrack::new(idx)
                    .with_translations(vec![0.0, 1.0], vec![tf.position, tf.position])
                    .with_rotations(vec![0.0, 1.0], vec![tf.rotation, tf.rotation]),
            );
        }
        c
    };

    let clips = vec![
        walk_clip,
        pose_to_clip("carry", &carry_pose),
        pose_to_clip("aim_up", &aim_up_pose),
        pose_to_clip("aim_right", &aim_right_pose),
    ];

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum BaseState {
        Walk,
    }
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum OverlayState {
        Active,
    }

    let arm_mask = BoneMask::from_subtree(rig, r_arm, 1.0);
    let spine_mask = BoneMask::from_subtree(rig, spine, 1.0).with_subtree(rig, r_arm, 0.0);

    let base_sm = AnimStateMachine::new(rig, BaseState::Walk, AnimStateSource::looping_clip(0));
    let carry_layer = AnimPoseLayer::new(
        rig,
        AnimStateMachine::new(rig, OverlayState::Active, AnimStateSource::looping_clip(1)),
        arm_mask,
    )
    .with_mode(LayerBlendMode::Override)
    .with_fade(0.0);

    let aim_pitch_layer = AnimPoseLayer::new(
        rig,
        AnimStateMachine::new(rig, OverlayState::Active, AnimStateSource::looping_clip(2)),
        spine_mask.clone(),
    )
    .additive_to(reference.clone())
    .with_weight_param("aim_pitch")
    .with_fade(0.0);

    let aim_yaw_layer = AnimPoseLayer::new(
        rig,
        AnimStateMachine::new(rig, OverlayState::Active, AnimStateSource::looping_clip(3)),
        spine_mask,
    )
    .additive_to(reference)
    .with_weight_param("aim_yaw")
    .with_fade(0.0);

    let mut pure_walk_graph = LayeredAnimGraph::new(
        rig.clone(),
        clips.clone(),
        AnimStateMachine::new(rig, BaseState::Walk, AnimStateSource::looping_clip(0)),
    );
    let mut layered_graph = LayeredAnimGraph::new(rig.clone(), clips, base_sm)
        .with_layer(carry_layer)
        .with_layer(aim_pitch_layer)
        .with_layer(aim_yaw_layer);

    let mut params = AnimBlackboard::new()
        .with_float("aim_pitch", 0.75)
        .with_float("aim_yaw", 0.5);

    let pure_out = pure_walk_graph.step(DT_60, &mut params);
    let comp_out = layered_graph.step(DT_60, &mut params);

    // Lower-body leg joints match pure Walk untouched.
    assert_eq!(pure_out.pose.get(l_foot), comp_out.pose.get(l_foot));
    // Right arm is overridden to the carry pose.
    assert!(
        comp_out
            .pose
            .get(r_arm)
            .expect("r_arm")
            .rotation
            .angle_between(carry_pose.get(r_arm).expect("r_arm").rotation)
            < 1e-4
    );
    // Chest reflects the composed additive pitch + yaw offsets away from pure Walk.
    let chest_angle = pure_out
        .pose
        .get(chest)
        .expect("chest")
        .rotation
        .angle_between(comp_out.pose.get(chest).expect("chest").rotation);
    assert!(
        chest_angle > 0.25,
        "expected composed aim delta on chest, got {chest_angle}"
    );
}

#[test]
fn data_driven_state_machine_blackboard_priorities_triggers_handoff_and_exit_time() {
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Action {
        Idle,
        Run,
        Attack,
        Jump,
        HitReact,
    }

    let mut b = Rig::builder();
    let root = b.add_root("hips", Transform::from_xyz(0.0, 1.0, 0.0));
    let spine = b.add_bone("spine", root, Transform::from_xyz(0.0, 0.4, 0.0));
    let rig = b.build().expect("valid rig");

    let make_clip = |name: &str, dur: f32, angle_x: f32| {
        let q = Quat::from_rotation_x(angle_x);
        PoseClip::new(name, dur)
            .with_track(BoneTrack::new(spine).with_rotations(vec![0.0, dur], vec![q, q]))
    };

    let clips = vec![
        make_clip("idle", 1.0, 0.0),
        make_clip("run", 0.8, 0.35),
        make_clip("attack", 0.4, 0.9),
        make_clip("jump", 0.5, -0.5),
        make_clip("hit", 0.3, -1.0),
    ];

    let base = AnimStateMachine::new(&rig, Action::Idle, AnimStateSource::looping_clip(0))
        .with_state(Action::Run, AnimStateSource::looping_clip(1))
        .with_state(Action::Attack, AnimStateSource::one_shot_clip(2))
        .with_state(Action::Jump, AnimStateSource::one_shot_clip(3))
        .with_state(Action::HitReact, AnimStateSource::one_shot_clip(4))
        // Idle -> Run when speed > 0.2 AND grounded == true (0.2s crossfade + 0.06s inertial handoff)
        .with_transition(
            AnimTransition::new(Action::Idle, Action::Run)
                .with_condition(TransitionCondition::float_gt("speed", 0.2))
                .with_condition(TransitionCondition::bool_true("grounded"))
                .with_crossfade(0.2)
                .with_inertialization_handoff(0.06),
        )
        // Run -> Idle when speed <= 0.2
        .with_transition(
            AnimTransition::new(Action::Run, Action::Idle)
                .with_condition(TransitionCondition::Float {
                    param: "speed".into(),
                    op: FloatCompare::LessOrEqual,
                    threshold: 0.2,
                })
                .with_crossfade(0.15),
        )
        // Any -> Jump on trigger("jump"), priority 5, non-interruptible by lower/equal priority
        .with_transition(
            AnimTransition::from_any(Action::Jump)
                .with_priority(5)
                .with_condition(TransitionCondition::trigger("jump"))
                .with_inertialization(0.07)
                .with_interruptible(false),
        )
        // Any -> Attack on trigger("attack"), priority 3
        .with_transition(
            AnimTransition::from_any(Action::Attack)
                .with_priority(3)
                .with_condition(TransitionCondition::trigger("attack"))
                .with_crossfade(0.18)
                .with_inertialization_handoff(0.05),
        )
        // Any -> HitReact on trigger("hit"), priority 10 (highest!)
        .with_transition(
            AnimTransition::from_any(Action::HitReact)
                .with_priority(10)
                .with_condition(TransitionCondition::trigger("hit"))
                .with_inertialization(0.05),
        )
        // Exit-time auto-returns
        .with_transition(
            AnimTransition::new(Action::Attack, Action::Idle)
                .with_exit_time(0.75)
                .with_crossfade(0.1),
        )
        .with_transition(
            AnimTransition::new(Action::Jump, Action::Idle)
                .with_exit_time(1.0)
                .with_crossfade(0.1),
        )
        .with_transition(
            AnimTransition::new(Action::HitReact, Action::Idle)
                .with_exit_time(1.0)
                .with_crossfade(0.1),
        );

    let mut graph = LayeredAnimGraph::new(rig, clips, base);
    let mut params = AnimBlackboard::new()
        .with_param("speed", AnimParam::Float(0.0))
        .with_param("grounded", AnimParam::Bool(false));

    // Speed > 0.2 while grounded == false must NOT transition to Run.
    params.set_float("speed", 2.5);
    let out = graph.step(DT_60, &mut params);
    assert_eq!(out.state, Action::Idle);
    assert_eq!(out.transitioned_to, None);

    // Once grounded == true, Idle -> Run crossfade starts.
    params.set_bool("grounded", true);
    let out = graph.step(DT_60, &mut params);
    assert_eq!(out.state, Action::Run);
    assert_eq!(out.transitioned_to, Some(Action::Run));

    // Advance 3 frames into the 0.2s Idle->Run crossfade, then interrupt mid-crossfade with Attack!
    let mut prev_rot = out.pose.get(spine).expect("spine").rotation;
    for _ in 0..3 {
        prev_rot = graph
            .step(DT_60, &mut params)
            .pose
            .get(spine)
            .expect("spine")
            .rotation;
    }
    params.set_trigger("attack");
    let interrupt_out = graph.step(DT_60, &mut params);
    assert_eq!(interrupt_out.state, Action::Attack);
    assert_eq!(interrupt_out.transitioned_to, Some(Action::Attack));
    // Trigger was consumed automatically!
    assert!(!params.is_triggered("attack"));
    // Spring inertialization handoff guarantees C^0 continuity (no sudden jump to 0.9 rad on frame 0!).
    let new_rot = interrupt_out.pose.get(spine).expect("spine").rotation;
    assert!(
        prev_rot.angle_between(new_rot) < 0.12,
        "mid-crossfade inertial handoff popped by {} rad",
        prev_rot.angle_between(new_rot)
    );

    // Attack has duration 0.4s and exit_time = 0.75 (0.30s = 18 frames at 60 Hz).
    params.set_float("speed", 0.0);
    for _ in 0..15 {
        let step_out = graph.step(DT_60, &mut params);
        assert_eq!(step_out.state, Action::Attack, "must wait for exit_time");
    }
    // Within the next few frames (once 0.30s has elapsed), Attack exits automatically to Idle!
    let mut exited_to_idle = false;
    for _ in 0..6 {
        if graph.step(DT_60, &mut params).state == Action::Idle {
            exited_to_idle = true;
            break;
        }
    }
    assert!(
        exited_to_idle,
        "Attack should auto-exit to Idle at exit_time = 0.75"
    );

    // Settle, then fire BOTH "jump" (priority 5, locked) and "hit" (priority 10) on the same frame:
    // priority 10 ("hit") must win and leave "jump" unconsumed until later (or test locked priority)!
    for _ in 0..15 {
        graph.step(DT_60, &mut params);
    }
    params.set_trigger("jump");
    let jump_out = graph.step(DT_60, &mut params);
    assert_eq!(jump_out.state, Action::Jump);
    assert!(!params.is_triggered("jump"));

    // While Jump (priority 5, interruptible = false) is still inertializing, Attack (priority 3) is blocked:
    params.set_trigger("attack");
    let blocked_out = graph.step(DT_60, &mut params);
    assert_eq!(blocked_out.state, Action::Jump);
    assert!(
        params.is_triggered("attack"),
        "blocked transition must not consume trigger"
    );
    params.reset_trigger("attack");

    // Higher-priority HitReact (priority 10 > 5) DOES interrupt locked Jump immediately!
    params.set_trigger("hit");
    let hit_out = graph.step(DT_60, &mut params);
    assert_eq!(hit_out.state, Action::HitReact);
    assert!(!params.is_triggered("hit"));
}

#[test]
fn root_motion_loop_wrap_continuity_and_zeroed_root_pose_xz_yaw() {
    let bind_hips = Transform::from_xyz(0.0, 0.94, 0.0);
    let mut b = Rig::builder();
    let hips = b.add_root("hips", bind_hips);
    let _spine = b.add_bone("spine", hips, Transform::from_xyz(0.0, 0.2, 0.0));
    let rig = b.build().expect("rig");

    // Looping 1.0s clip that advances +1.5m along Z, strafes +0.2m along X, turns +0.4 rad in Y yaw,
    // and bounces vertically in Y with slight X pitch (which must remain on the hips!).
    let keys = vec![0.0, 0.5, 1.0];
    let positions = vec![
        Vec3::new(0.0, 0.94, 0.0),
        Vec3::new(0.1, 0.99, 0.75),
        Vec3::new(0.2, 0.94, 1.5),
    ];
    let rotations = vec![
        Quat::from_rotation_y(0.0) * Quat::from_rotation_x(0.06),
        Quat::from_rotation_y(0.2) * Quat::from_rotation_x(-0.06),
        Quat::from_rotation_y(0.4) * Quat::from_rotation_x(0.06),
    ];
    let turn_walk = PoseClip::new("turn_walk", 1.0).with_track(
        BoneTrack::new(hips)
            .with_translations(keys.clone(), positions)
            .with_rotations(keys, rotations),
    );

    // Compare integrating 3.0 seconds across 3 wraps at 60 Hz vs non-dividing 37 Hz.
    let simulate = |hz: u32| -> (Transform, f32) {
        let dt = 1.0 / (hz as f32);
        let steps = 3 * hz;
        let base = AnimStateMachine::new(&rig, 0_usize, AnimStateSource::looping_clip(0))
            .with_root_motion(RootMotionMode::PlanarXz);
        let mut graph = LayeredAnimGraph::new(rig.clone(), vec![turn_walk.clone()], base);
        let mut params = AnimBlackboard::new();
        let mut character = Transform::IDENTITY;
        let mut max_hip_y_bounce = 0.0_f32;

        for step_idx in 0..steps {
            let out = graph.step(dt, &mut params);
            // Forward progress in local character space must never snap backward across wrap!
            assert!(
                out.root_motion.translation.z > 0.0,
                "backward root motion at step {step_idx} ({hz} Hz): {:?}",
                out.root_motion
            );
            assert!(
                out.root_motion.yaw_delta() > 0.0,
                "negative yaw delta at step {step_idx} ({hz} Hz): {}",
                out.root_motion.yaw_delta()
            );

            // Root bone XZ and Y-yaw in evaluated pose MUST be zeroed to bind!
            let root_tf = out.pose.get(hips).expect("hips");
            assert!(
                (root_tf.position.x - bind_hips.position.x).abs() < 1e-6
                    && (root_tf.position.z - bind_hips.position.z).abs() < 1e-6,
                "root XZ leaked into pose: {:?}",
                root_tf.position
            );
            let pose_rm =
                RootMotionDelta::extract_between(bind_hips, *root_tf, RootMotionMode::PlanarXz);
            assert!(
                pose_rm.yaw_delta().abs() < 1e-5,
                "root yaw leaked into pose: {}",
                pose_rm.yaw_delta()
            );
            max_hip_y_bounce = max_hip_y_bounce.max(root_tf.position.y - bind_hips.position.y);

            out.root_motion.apply_to_transform(&mut character);
        }
        (character, max_hip_y_bounce)
    };

    let (tf_60, bounce_60) = simulate(60);
    let (tf_37, bounce_37) = simulate(37);
    assert!(
        bounce_60 > 0.04 && bounce_37 > 0.04,
        "vertical hip bounce preserved"
    );
    assert!(
        tf_60.position.distance(tf_37.position) < 0.03,
        "60 Hz ({:?}) vs 37 Hz ({:?}) root-motion trajectories diverged",
        tf_60.position,
        tf_37.position
    );
    assert!(
        tf_60.rotation.angle_between(Quat::from_rotation_y(1.2)) < 0.01,
        "expected 3 * 0.4 = 1.2 rad total yaw, got {:?}",
        tf_60.rotation
    );

    // Multi-loop single query (`0.85 -> 3.15` = 2.30 loops) matches 2.30 * 0.4 = 0.92 rad yaw.
    let multi =
        turn_walk.root_motion_between(&rig, 0.85, 3.15, LoopMode::Loop, RootMotionMode::PlanarXz);
    assert!(
        (multi.yaw_delta() - 0.92).abs() < 1e-3,
        "got {}",
        multi.yaw_delta()
    );
}

#[test]
fn deterministic_event_track_fires_exact_events_across_single_and_multi_loop_wraps() {
    let track = EventTrack::new()
        .with_event(AnimEvent::new(0.75, "footstep_r").with_payload(2))
        .with_event(AnimEvent::new(0.0, "cycle_start").with_payload(0))
        .with_event(AnimEvent::new(0.25, "footstep_l").with_payload(1))
        .with_event(AnimEvent::new(0.60, "weapon_swing").with_payload(9))
        .with_event(AnimEvent::new(1.0, "cycle_end").with_payload(3));

    // Events are automatically sorted chronologically.
    let ordered_names: Vec<&str> = track.events().iter().map(|e| e.name.as_str()).collect();
    assert_eq!(
        ordered_names,
        vec![
            "cycle_start",
            "footstep_l",
            "weapon_swing",
            "footstep_r",
            "cycle_end"
        ]
    );

    // Multi-loop single span `[0.80, 2.30)` crosses `1.0` (wrap 1), full loop `[0.0, 1.0]` (wrap 2),
    // and tail `[0.0, 0.30)`.
    let multi = track.fire_between(0.80, 2.30, 1.0, LoopMode::Loop);
    let multi_names: Vec<&str> = multi.iter().map(|e| e.name.as_str()).collect();
    assert_eq!(
        multi_names,
        vec![
            "cycle_end",
            "cycle_start",
            "footstep_l",
            "weapon_swing",
            "footstep_r",
            "cycle_end",
            "cycle_start",
            "footstep_l",
        ]
    );

    // Step across 4 full wraps (`0.0 -> 4.10`, well clear of the `4.0` boundary) at both
    // dividing `dt = 0.05` (hits `0.25, 0.60, 0.75, 1.00` boundaries) and non-dividing `dt = 0.037`
    // through `LayeredAnimGraph`: every single event fires its exact mathematical count with zero
    // boundary double-fires!
    let mut b = Rig::builder();
    let root = b.add_root("hips", Transform::IDENTITY);
    let arm = b.add_bone("arm", root, Transform::IDENTITY);
    let rig = b.build().expect("rig");

    let loco_clip = PoseClip::new("run", 1.0).with_event_track(track);
    let cast_clip = PoseClip::new("cast", 0.3)
        .with_track(
            BoneTrack::new(arm).with_rotations(vec![0.0, 0.3], vec![Quat::from_rotation_x(1.0); 2]),
        )
        .with_event(AnimEvent::new(0.03, "vfx_cue").with_payload(42));

    for &step_dt in &[0.05_f32, 0.037_f32] {
        let base = AnimStateMachine::new(&rig, 0_usize, AnimStateSource::looping_clip(0));
        let upper_sm = AnimStateMachine::new(&rig, 0_usize, AnimStateSource::Empty)
            .with_state(1_usize, AnimStateSource::one_shot_clip(1))
            .with_transition(
                AnimTransition::new(0_usize, 1_usize)
                    .with_condition(TransitionCondition::trigger("cast"))
                    .with_crossfade(0.15),
            )
            .with_transition(
                AnimTransition::new(1_usize, 0_usize)
                    .with_exit_time(1.0)
                    .with_crossfade(0.1),
            );
        let upper_layer =
            AnimPoseLayer::new(&rig, upper_sm, BoneMask::from_subtree(&rig, arm, 1.0));
        let mut graph = LayeredAnimGraph::new(
            rig.clone(),
            vec![loco_clip.clone(), cast_clip.clone()],
            base,
        )
        .with_layer(upper_layer);
        let mut params = AnimBlackboard::new();

        let mut fired_all = Vec::new();
        let mut elapsed = 0.0_f32;
        let mut cast_triggered = false;
        while elapsed < 4.10 - 1e-6 {
            let dt = (4.10 - elapsed).min(step_dt);
            if !cast_triggered && elapsed >= 1.1 {
                params.set_trigger("cast");
                cast_triggered = true;
            }
            let out = graph.step(dt, &mut params);
            fired_all.extend(out.events);
            elapsed += dt;
        }

        let count_of = |name: &str| fired_all.iter().filter(|e| e.name == name).count();
        // Over `[0.0, 4.10)`, `t = 0.0` is crossed 5 times (`0, 1, 2, 3, 4`) and all other markers
        // in `(0.0, 1.0]` are crossed 4 times (`+0, +1, +2, +3`).
        assert_eq!(count_of("cycle_start"), 5, "dt={step_dt}");
        assert_eq!(count_of("footstep_l"), 4, "dt={step_dt}");
        assert_eq!(count_of("weapon_swing"), 4, "dt={step_dt}");
        assert_eq!(count_of("footstep_r"), 4, "dt={step_dt}");
        assert_eq!(count_of("cycle_end"), 4, "dt={step_dt}");
        assert_eq!(
            count_of("vfx_cue"),
            1,
            "upper-layer event at 0.03s must fire during crossfade (dt={step_dt})"
        );
    }
}

#[test]
fn layered_anim_graph_is_purely_deterministic_across_replays() {
    let humanoid = HumanoidRig::standard();
    let rig = humanoid.rig().clone();
    let spine = humanoid.bone(HumanoidBone::Spine).expect("spine");
    let clips = vec![
        GaitGenerator::idle(&humanoid, &IdleParams::default()),
        GaitGenerator::walk(&humanoid, &GaitParams::default().with_speed(1.5)),
        GaitGenerator::wave(&humanoid),
    ];

    let build_graph = || {
        let base = AnimStateMachine::new(&rig, 0_usize, AnimStateSource::looping_clip(0))
            .with_state(1_usize, AnimStateSource::looping_clip(1))
            .with_root_motion(RootMotionMode::PlanarXz)
            .with_transition(
                AnimTransition::new(0_usize, 1_usize)
                    .with_condition(TransitionCondition::float_gt("speed", 0.5))
                    .with_crossfade(0.2),
            );
        let upper = AnimStateMachine::new(&rig, 0_usize, AnimStateSource::Empty)
            .with_state(1_usize, AnimStateSource::one_shot_clip(2))
            .with_transition(
                AnimTransition::new(0_usize, 1_usize)
                    .with_condition(TransitionCondition::trigger("wave"))
                    .with_inertialization(0.08),
            );
        LayeredAnimGraph::new(rig.clone(), clips.clone(), base).with_layer(AnimPoseLayer::new(
            &rig,
            upper,
            BoneMask::from_subtree(&rig, spine, 1.0),
        ))
    };

    let run = || {
        let mut g = build_graph();
        let mut params = AnimBlackboard::new().with_float("speed", 0.0);
        let mut out_pose = LocalPose::from_rig(&rig);
        let mut out_events = Vec::new();
        let mut history = Vec::new();
        for frame in 0..90 {
            if frame == 15 {
                params.set_float("speed", 1.5);
            }
            if frame == 30 {
                params.set_trigger("wave");
            }
            let (rm, tr) = g.step_into(DT_60, &mut params, &mut out_pose, &mut out_events);
            history.push((out_pose.clone(), rm, out_events.clone(), tr));
        }
        history
    };

    assert_eq!(
        run(),
        run(),
        "scripted animation replay must be bit-identical"
    );
}
