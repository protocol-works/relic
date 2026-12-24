//! Unit & integration tests for `Rig`, `LocalPose`, `ModelPose`, `BoneMask`, `RootMotionDelta`,
//! `PoseClip`, `AnimEvent`, `Inertializer`, `BlendSpace1D`, `BlendSpace2D`, and `AnimStateMachine`.

use glam::{Mat4, Quat, Vec2, Vec3};
use relic_anim::{
    AnimEvent, AnimParams, AnimStateMachine, AnimStateSource, BlendMode2D, BlendSpace1D,
    BlendSpace2D, BoneMask, BoneTrack, Inertializer, LocalPose, ModelPose, PoseClip, PoseMotion,
    Rig, RigError, RootMotionMode, TransitionKind,
};
use relic_core::{AnimationClip, KeyframeTrack, LoopMode, Scene, Skeleton, Transform};

fn make_simple_rig() -> Rig {
    let mut b = Rig::builder();
    let hips = b.add_root("hips", Transform::from_xyz(0.0, 1.0, 0.0));
    let spine = b.add_bone("spine", hips, Transform::from_xyz(0.0, 0.4, 0.0));
    let head = b.add_bone("head", spine, Transform::from_xyz(0.0, 0.3, 0.0));
    let l_arm = b.add_bone("l_arm", spine, Transform::from_xyz(-0.25, 0.25, 0.0));
    let _ = (head, l_arm);
    b.build().expect("valid rig")
}

#[test]
fn rig_enforces_topological_order_and_name_lookup() {
    let rig = make_simple_rig();
    assert_eq!(rig.bone_count(), 4);
    assert_eq!(rig.bone_index("hips"), Some(0));
    assert_eq!(rig.bone_index("spine"), Some(1));
    assert_eq!(rig.bone_index("head"), Some(2));
    assert_eq!(rig.bone_index("l_arm"), Some(3));
    assert_eq!(rig.bone_index("nonexistent"), None);
    assert!(rig.is_ancestor(0, 2));
    assert!(rig.is_ancestor(1, 3));
    assert!(!rig.is_ancestor(2, 3));
    assert_eq!(rig.chain_between(0, 2), Some(vec![0, 1, 2]));

    // Non-topological parent (`parent >= bone`) must return an explicit `RigError`.
    let bad = Rig::new(
        vec!["a".into(), "b".into()],
        vec![Some(1), None],
        vec![Transform::IDENTITY, Transform::IDENTITY],
    );
    assert_eq!(
        bad,
        Err(RigError::NonTopologicalParent { bone: 0, parent: 1 })
    );
}

#[test]
fn from_skeleton_and_apply_to_scene_round_trip() {
    let mut scene = Scene::new();
    let hips_node = scene.add_group("hips", Transform::from_xyz(0.0, 1.0, 0.0));
    let spine_node = scene.add_group_to(
        hips_node,
        "spine",
        Transform::from_xyz(0.0, 0.5, 0.0).with_rotation(Quat::from_rotation_y(0.25)),
    );
    let head_node = scene.add_group_to(spine_node, "head", Transform::from_xyz(0.0, 0.35, 0.1));

    let bind_worlds = scene.graph().world_matrices();
    let skeleton =
        Skeleton::from_bind_world_matrices(vec![hips_node, spine_node, head_node], &bind_worlds);

    // 1. Standalone `Rig::from_skeleton(&skeleton)` round-trip (without passing `&scene`).
    let flat_rig = Rig::from_skeleton(&skeleton);
    let flat_local = LocalPose::from_rig(&flat_rig);
    let mut flat_model = ModelPose::from_rig(&flat_rig);
    flat_model.compute_from(&flat_rig, &flat_local);
    let mut palette = [Mat4::ZERO; 3];
    assert_eq!(flat_model.write_joint_matrices(&flat_rig, &mut palette), 3);
    for m in &palette {
        for col in 0..4 {
            assert!((m.col(col) - Mat4::IDENTITY.col(col)).length() < 1e-5);
        }
    }

    // 2. Full hierarchical `Rig::from_skeleton_in_scene(&skeleton, &scene)` + animated pose -> scene.
    let mut rig = Rig::from_skeleton_in_scene(&skeleton, &scene);
    let _ = &mut rig;
    assert_eq!(rig.bone_index("spine"), Some(1));
    assert_eq!(rig.parent(1), Some(0));
    assert_eq!(rig.parent(2), Some(1));

    let mut local = LocalPose::from_rig(&rig);
    local.get_mut(1).expect("spine").rotation = Quat::from_rotation_z(0.4);
    let mut model = ModelPose::from_rig(&rig);
    model.compute_from(&rig, &local);
    model.apply_to_scene(&rig, &skeleton, &mut scene);

    let new_worlds = scene.graph().world_matrices();
    let scene_joint_mats = skeleton.compute_joint_matrices(&new_worlds);
    model.write_joint_matrices(&rig, &mut palette);
    for (a, b) in palette.iter().zip(scene_joint_mats.iter()) {
        for col in 0..4 {
            assert!((a.col(col) - b.col(col)).length() < 1e-4);
        }
    }
}

#[test]
fn pose_blending_masked_and_additive_identities() {
    let rig = make_simple_rig();
    let base = LocalPose::from_rig(&rig);
    let mut target = LocalPose::from_rig(&rig);
    target.get_mut(1).expect("spine").rotation = Quat::from_rotation_y(0.8);
    target.get_mut(2).expect("head").position = Vec3::new(0.1, 0.4, -0.05);
    target.get_mut(3).expect("l_arm").rotation = Quat::from_rotation_x(-1.1);

    // Branch mask starting at `head` (bone 2) leaves `spine` (1) and `l_arm` (3) untouched.
    let head_mask = BoneMask::from_branch(&rig, 2, 1.0, 0.0);
    let mut masked = base.clone();
    masked.blend_masked(&target, &head_mask, 1.0);
    assert_eq!(masked.get(1), base.get(1));
    assert_eq!(masked.get(3), base.get(3));
    assert!(
        (masked.get(2).expect("head").position - target.get(2).expect("head").position).length()
            < 1e-6
    );

    // Additive identity: `reference + 1.0 * (target - reference) == target`.
    let mut add_out = base.clone();
    add_out.blend_additive(&target, &base, 1.0);
    for i in 0..rig.bone_count() {
        let a = add_out.get(i).expect("bone");
        let b = target.get(i).expect("bone");
        assert!((a.position - b.position).length() < 1e-5);
        assert!(a.rotation.dot(b.rotation).abs() > 1.0 - 1e-5);
    }
}

#[test]
fn pose_clip_events_wrap_safe_and_animation_clip_bridge() {
    let mut scene = Scene::new();
    let n0 = scene.add_group("hips", Transform::IDENTITY);
    let skel = Skeleton::from_bind_world_matrices(vec![n0], &scene.graph().world_matrices());
    let rig = Rig::from_skeleton_in_scene(&skel, &scene);

    let core_clip = AnimationClip::new(
        "walk",
        vec![KeyframeTrack::translation(
            n0,
            vec![0.0, 0.5, 1.0],
            vec![
                Vec3::new(0.0, 1.0, 0.0),
                Vec3::new(0.0, 1.05, 0.5),
                Vec3::new(0.0, 1.0, 1.0),
            ],
        )],
    );
    let clip = PoseClip::from_animation_clip(&core_clip, &skel, &rig)
        .with_event(AnimEvent::new(0.15, "foot_l").with_payload(1))
        .with_event(AnimEvent::new(0.65, "foot_r").with_payload(2))
        .with_event(AnimEvent::new(1.0, "cycle_end").with_payload(3));

    // Half-open `[0.15, 0.65)` includes `0.15` and excludes `0.65`.
    let mut fired = Vec::new();
    clip.collect_events(0.15, 0.65, LoopMode::Loop, &mut fired);
    assert_eq!(fired.len(), 1);
    assert_eq!(fired[0].name, "foot_l");

    // Wrapped loop `[0.80, 0.25)` fires `cycle_end` (1.0) and `foot_l` (0.15) in exact order.
    fired.clear();
    clip.collect_events(0.80, 0.25, LoopMode::Loop, &mut fired);
    let names: Vec<&str> = fired.iter().map(|e| e.name.as_str()).collect();
    assert_eq!(names, vec!["cycle_end", "foot_l"]);

    // Wrap-safe root motion across `0.90 -> 0.10` moves forward (`+0.20` Z), never backward `-0.80`!
    let mut out = LocalPose::from_rig(&rig);
    let rm = clip.sample_with_root_motion(
        &rig,
        0.90,
        0.10,
        LoopMode::Loop,
        RootMotionMode::PlanarXz,
        &mut out,
    );
    assert!((rm.translation.z - 0.20).abs() < 1e-4);
    assert!(out.get(0).expect("hips").position.z.abs() < 1e-6);
}

#[test]
fn inertializer_zero_pop_mid_transition_reinterrupt_and_settle() {
    let rig = make_simple_rig();
    let mut prev2 = LocalPose::from_rig(&rig);
    let mut prev = LocalPose::from_rig(&rig);
    prev.get_mut(1).expect("spine").position = Vec3::new(0.2, 0.5, -0.1);
    prev.get_mut(1).expect("spine").rotation = Quat::from_rotation_y(0.6);
    prev2.get_mut(1).expect("spine").position = Vec3::new(0.18, 0.5, -0.1);
    prev2.get_mut(1).expect("spine").rotation = Quat::from_rotation_y(0.55);

    let mut target_a = LocalPose::from_rig(&rig);
    target_a.get_mut(1).expect("spine").position = Vec3::new(-0.3, 0.4, 0.25);
    target_a.get_mut(1).expect("spine").rotation = Quat::from_rotation_x(-0.7);

    let mut inertial = Inertializer::new(rig.bone_count(), 0.08);
    inertial.transition(
        PoseMotion::since(&prev, &prev2, 1.0 / 60.0),
        PoseMotion::still(&target_a),
    );
    assert!(!inertial.is_settled());

    // Zero pop at `dt = 0`: `apply` onto `target_a` must match `prev` exactly!
    let mut at_switch = target_a.clone();
    inertial.apply(&mut at_switch);
    let s_prev = prev.get(1).expect("spine");
    let s_sw = at_switch.get(1).expect("spine");
    assert!((s_prev.position - s_sw.position).length() < 1e-5);
    assert!(s_prev.rotation.dot(s_sw.rotation).abs() > 1.0 - 1e-5);

    // Advance 2 frames, then rapidly re-interrupt mid-transition to `target_b`!
    let dt = 1.0 / 60.0;
    let mut f1 = target_a.clone();
    inertial.update_and_apply(dt, &mut f1);
    let mut f2 = target_a.clone();
    inertial.update_and_apply(dt, &mut f2);

    let mut target_b = LocalPose::from_rig(&rig);
    target_b.get_mut(1).expect("spine").position = Vec3::new(0.4, 0.35, -0.4);
    target_b.get_mut(1).expect("spine").rotation = Quat::from_rotation_z(1.1);

    inertial.transition(
        PoseMotion::since(&f2, &f1, dt),
        PoseMotion::still(&target_b),
    );
    let mut at_reinterrupt = target_b.clone();
    inertial.apply(&mut at_reinterrupt);
    let s_f2 = f2.get(1).expect("spine");
    let s_re = at_reinterrupt.get(1).expect("spine");
    assert!((s_f2.position - s_re.position).length() < 1e-5);
    assert!(s_f2.rotation.dot(s_re.rotation).abs() > 1.0 - 1e-5);

    // Step-size invariance: two `dt/2` updates equal one `dt` update!
    let mut twin_a = inertial.clone();
    let mut twin_b = inertial.clone();
    twin_a.update(dt);
    twin_b.update(0.5 * dt);
    twin_b.update(0.5 * dt);
    assert!(
        (twin_a.bone_states()[1].pos_offset - twin_b.bone_states()[1].pos_offset).length() < 1e-5
    );

    // Settles cleanly back to `0%` idle overhead within 1.5 seconds.
    for _ in 0..90 {
        inertial.update(dt);
    }
    assert!(inertial.is_settled());
}

#[test]
fn state_machine_and_1d_2d_blend_spaces() {
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum State {
        Locomotion1D,
        Strafe2D,
        JumpOnce,
    }

    let rig = make_simple_rig();
    let idle = PoseClip::new("idle", 1.0)
        .with_track(BoneTrack::new(0).with_translations(vec![0.0, 1.0], vec![Vec3::Y, Vec3::Y]));
    let walk = PoseClip::new("walk", 1.0).with_track(BoneTrack::new(0).with_translations(
        vec![0.0, 1.0],
        vec![Vec3::new(0.0, 1.1, 0.0), Vec3::new(0.0, 1.1, 0.0)],
    ));
    let run = PoseClip::new("run", 0.6).with_track(BoneTrack::new(0).with_translations(
        vec![0.0, 0.6],
        vec![Vec3::new(0.0, 1.3, 0.0), Vec3::new(0.0, 1.3, 0.0)],
    ));
    let strafe_l = PoseClip::new("left", 0.8).with_track(BoneTrack::new(0).with_translations(
        vec![0.0, 0.8],
        vec![Vec3::new(-1.0, 1.0, 0.0), Vec3::new(-1.0, 1.0, 0.0)],
    ));
    let jump = PoseClip::new("jump", 0.2).with_track(BoneTrack::new(0).with_translations(
        vec![0.0, 0.2],
        vec![Vec3::new(0.0, 1.8, 0.0), Vec3::new(0.0, 1.8, 0.0)],
    ));
    let clips = vec![idle, walk, run, strafe_l, jump];

    let bs1d = BlendSpace1D::new()
        .with_sample(0.0, 0)
        .with_sample(2.0, 1)
        .with_sample(5.0, 2);
    let w_mid = bs1d.resolve_weights(3.5).expect("weights");
    assert_eq!((w_mid.clip_a, w_mid.clip_b), (1, 2));
    assert!((w_mid.alpha - 0.5).abs() < 1e-6);

    for mode in [
        BlendMode2D::PolarGradientBand,
        BlendMode2D::InverseDistance { power: 2.0 },
    ] {
        let bs2d = BlendSpace2D::new()
            .with_mode(mode)
            .with_sample(Vec2::ZERO, 0)
            .with_sample(Vec2::new(0.0, 2.0), 1)
            .with_sample(Vec2::new(-2.0, 0.0), 3);
        let mut weights = [(0, 0.0); 4];
        let count = bs2d.compute_weights(Vec2::new(-1.0, 1.0), &mut weights);
        assert!(count >= 2);
        let sum: f32 = weights[..count].iter().map(|w| w.1).sum();
        assert!((sum - 1.0).abs() < 1e-5);
    }

    let bs2d = BlendSpace2D::new()
        .with_sample(Vec2::ZERO, 0)
        .with_sample(Vec2::new(0.0, 2.0), 1)
        .with_sample(Vec2::new(-2.0, 0.0), 3);

    let mut sm = AnimStateMachine::new(&rig, State::Locomotion1D, AnimStateSource::Blend1D(bs1d))
        .with_state(State::Strafe2D, AnimStateSource::Blend2D(bs2d))
        .with_state(State::JumpOnce, AnimStateSource::one_shot_clip(4))
        .with_on_finish_transition(
            State::JumpOnce,
            State::Locomotion1D,
            TransitionKind::Inertialized { half_life: 0.06 },
        );

    let mut pose = LocalPose::from_rig(&rig);
    sm.step(
        1.0 / 60.0,
        AnimParams::from_scalar(3.5),
        &rig,
        &clips,
        &mut pose,
    );
    assert!((pose.get(0).expect("hips").position.y - 1.2).abs() < 1e-4);

    // Crossfade into Strafe2D, then trigger JumpOnce which auto-returns to Locomotion1D after 0.2s.
    assert!(sm.transition_to(State::Strafe2D, TransitionKind::Crossfade { duration: 0.1 }));
    sm.step(
        0.05,
        AnimParams::from_vec2(Vec2::new(-2.0, 0.0)),
        &rig,
        &clips,
        &mut pose,
    );
    assert!(pose.get(0).expect("hips").position.x < -0.2);

    assert!(sm.transition_to(
        State::JumpOnce,
        TransitionKind::Inertialized { half_life: 0.05 }
    ));
    for _ in 0..20 {
        sm.step(0.02, AnimParams::from_scalar(0.0), &rig, &clips, &mut pose);
    }
    assert_eq!(sm.current_state(), State::Locomotion1D);
}

#[test]
fn write_joint_dual_quats_matches_rigid_joint_matrices() {
    let rig = make_simple_rig();
    let mut local = LocalPose::from_rig(&rig);
    local.set(
        0,
        Transform::from_xyz(0.25, 1.1, -0.35).with_rotation(Quat::from_rotation_y(0.6)),
    );
    local.set(
        1,
        Transform::from_xyz(0.0, 0.4, 0.0).with_rotation(Quat::from_rotation_z(-0.7)),
    );
    local.set(
        2,
        Transform::from_xyz(0.0, 0.3, 0.0).with_rotation(Quat::from_rotation_x(1.1)),
    );
    local.set(
        3,
        Transform::from_xyz(-0.25, 0.25, 0.0).with_rotation(Quat::from_euler(
            glam::EulerRot::XYZ,
            0.4,
            -0.5,
            0.8,
        )),
    );
    let mut model = ModelPose::from_rig(&rig);
    model.compute_from(&rig, &local);

    let mut mats = [Mat4::IDENTITY; 4];
    let mut dqs = [relic_core::DualQuat::IDENTITY; 4];
    assert_eq!(model.write_joint_matrices(&rig, &mut mats), 4);
    assert_eq!(model.write_joint_dual_quats(&rig, &mut dqs), 4);

    let probe = Vec3::new(0.15, 0.72, -0.22);
    for (m, dq) in mats.iter().zip(dqs.iter()) {
        let p_mat = m.transform_point3(probe);
        let p_dq = dq.transform_point3(probe);
        assert!(
            p_mat.distance(p_dq) < 1e-4,
            "DualQuat transform diverged from Mat4: {p_mat:?} vs {p_dq:?}"
        );
    }
}
