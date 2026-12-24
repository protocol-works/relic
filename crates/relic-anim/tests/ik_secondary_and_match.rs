//! Unit & integration tests for Two-Bone IK, FABRIK, Distributed Look-At IK, Stride & Orientation
//! Warping, Twist Bones, Deterministic Spring Bones & Colliders, and Motion Matching.

use glam::{Quat, Vec2, Vec3};
use relic_anim::{
    BoneTrack, FabrikConfig, Inertializer, LocalPose, LookAtBone, LookAtConfig, ModelPose,
    MotionDatabase, MotionQuery, OrientationWarpConfig, PoseClip, PoseMotion, Rig, SpringBoneChain,
    SpringBoneCollider, SpringBoneConfig, StrideWarpConfig, TrajectoryPredictor, TwoBoneIkConfig,
    apply_orientation_warp, apply_stride_warp, apply_twist_bone, search_best_frame, solve_fabrik,
    solve_look_at_chain, solve_two_bone_ik,
};
use relic_core::{LoopMode, Transform};

#[test]
fn two_bone_ik_target_accuracy_pole_twist_and_soft_clamp() {
    let mut b = Rig::builder();
    let pelvis = b.add_root("pelvis", Transform::from_xyz(0.0, 1.0, 0.0));
    let thigh = b.add_bone("thigh", pelvis, Transform::from_xyz(-0.12, 0.0, 0.0));
    let calf = b.add_bone("calf", thigh, Transform::from_xyz(0.0, -0.45, 0.02));
    let foot = b.add_bone("foot", calf, Transform::from_xyz(0.0, -0.43, 0.0));
    let rig = b.build().expect("valid rig");

    let reachable_targets = [
        Vec3::new(-0.12, 0.25, 0.22),
        Vec3::new(-0.30, 0.42, -0.18),
        Vec3::new(0.08, 0.35, 0.30),
        Vec3::new(-0.12, 0.16, 0.05),
    ];

    for target in reachable_targets {
        let mut local = LocalPose::from_rig(&rig);
        let mut model = ModelPose::from_rig(&rig);
        model.compute_from(&rig, &local);

        let l1 = model
            .transform(thigh)
            .position
            .distance(model.transform(calf).position);
        let l2 = model
            .transform(calf)
            .position
            .distance(model.transform(foot).position);

        let desired_foot_rot = Quat::from_rotation_x(0.25);
        let pole = Vec3::new(-0.12, 0.6, 1.2);
        let cfg = TwoBoneIkConfig::new(thigh, calf, foot, target, pole)
            .with_target_rotation(desired_foot_rot);

        assert!(solve_two_bone_ik(&rig, &mut local, &mut model, &cfg));

        let solved_foot = model.transform(foot);
        let err = solved_foot.position.distance(target);
        assert!(
            err < 1e-4,
            "Two-Bone IK error {err} exceeded 1e-4 for target {target:?}"
        );
        assert!(solved_foot.rotation.dot(desired_foot_rot).abs() > 1.0 - 1e-5);

        // Exact segment length preservation.
        let sl1 = model
            .transform(thigh)
            .position
            .distance(model.transform(calf).position);
        let sl2 = model
            .transform(calf)
            .position
            .distance(model.transform(foot).position);
        assert!((sl1 - l1).abs() < 1e-5);
        assert!((sl2 - l2).abs() < 1e-5);

        // Knee bends toward `+Z` pole target rather than `-Z`.
        let root_p = model.transform(thigh).position;
        let knee_p = model.transform(calf).position;
        let line_dir = (target - root_p).normalize();
        let knee_perp = (knee_p - root_p) - line_dir * (knee_p - root_p).dot(line_dir);
        let pole_perp = (pole - root_p) - line_dir * (pole - root_p).dot(line_dir);
        assert!(knee_perp.dot(pole_perp) > 0.0);
    }

    // Twist rotates the elbow/knee around the root-to-target axis while keeping tip locked on target!
    let target = Vec3::new(-0.12, 0.35, 0.25);
    let pole = Vec3::new(-0.12, 0.6, 1.0);
    let mut local0 = LocalPose::from_rig(&rig);
    let mut model0 = ModelPose::from_rig(&rig);
    model0.compute_from(&rig, &local0);
    solve_two_bone_ik(
        &rig,
        &mut local0,
        &mut model0,
        &TwoBoneIkConfig::new(thigh, calf, foot, target, pole),
    );
    let knee_untwisted = model0.transform(calf).position;

    let mut local_tw = LocalPose::from_rig(&rig);
    let mut model_tw = ModelPose::from_rig(&rig);
    model_tw.compute_from(&rig, &local_tw);
    solve_two_bone_ik(
        &rig,
        &mut local_tw,
        &mut model_tw,
        &TwoBoneIkConfig::new(thigh, calf, foot, target, pole)
            .with_twist(std::f32::consts::FRAC_PI_2),
    );
    assert!(model_tw.transform(foot).position.distance(target) < 1e-4);
    assert!(model_tw.transform(calf).position.distance(knee_untwisted) > 0.1);

    // Soft-extension clamping smoothly cushions hyper-extended targets strictly short of full lock.
    let far_target = Vec3::new(-0.12, -2.0, 0.0);
    let mut local_soft = LocalPose::from_rig(&rig);
    let mut model_soft = ModelPose::from_rig(&rig);
    model_soft.compute_from(&rig, &local_soft);
    let max_len = model_soft
        .transform(thigh)
        .position
        .distance(model_soft.transform(calf).position)
        + model_soft
            .transform(calf)
            .position
            .distance(model_soft.transform(foot).position);
    solve_two_bone_ik(
        &rig,
        &mut local_soft,
        &mut model_soft,
        &TwoBoneIkConfig::new(thigh, calf, foot, far_target, pole).with_soft_extension(0.04),
    );
    let soft_reach = model_soft
        .transform(thigh)
        .position
        .distance(model_soft.transform(foot).position);
    assert!(soft_reach < max_len - 1e-4 && soft_reach > max_len - 0.04);
}

#[test]
fn fabrik_convergence_and_cone_limits() {
    let mut b = Rig::builder();
    let r0 = b.add_root("b0", Transform::IDENTITY);
    let b1 = b.add_bone("b1", r0, Transform::from_xyz(0.0, 0.3, 0.0));
    let b2 = b.add_bone("b2", b1, Transform::from_xyz(0.0, 0.3, 0.0));
    let b3 = b.add_bone("b3", b2, Transform::from_xyz(0.0, 0.3, 0.0));
    let b4 = b.add_bone("b4", b3, Transform::from_xyz(0.0, 0.3, 0.0));
    let rig = b.build().expect("valid rig");
    let chain = [r0, b1, b2, b3, b4];

    let target = Vec3::new(0.45, 0.72, 0.28);
    let mut local = LocalPose::from_rig(&rig);
    let mut model = ModelPose::from_rig(&rig);
    model.compute_from(&rig, &local);

    let err = solve_fabrik(
        &rig,
        &mut local,
        &mut model,
        &FabrikConfig::new(&chain, target)
            .with_max_iterations(16)
            .with_tolerance(1e-4),
    )
    .expect("solved");
    assert!(err < 1e-4, "FABRIK residual {err} exceeded tolerance");

    // With a tight 0.35 rad cone limit and a sharp backward target, every consecutive segment angle
    // must stay within `0.35 + 1e-3` rad!
    let mut local_c = LocalPose::from_rig(&rig);
    let mut model_c = ModelPose::from_rig(&rig);
    model_c.compute_from(&rig, &local_c);
    let max_cone = 0.35_f32;
    let _ = solve_fabrik(
        &rig,
        &mut local_c,
        &mut model_c,
        &FabrikConfig::new(&chain, Vec3::new(0.8, -0.5, 0.0))
            .with_max_iterations(12)
            .with_cone_limit(max_cone),
    );
    for k in 1..(chain.len() - 1) {
        let d_prev = (model_c.transform(chain[k]).position
            - model_c.transform(chain[k - 1]).position)
            .normalize();
        let d_cur = (model_c.transform(chain[k + 1]).position
            - model_c.transform(chain[k]).position)
            .normalize();
        let angle = d_prev.dot(d_cur).clamp(-1.0, 1.0).acos();
        assert!(
            angle <= max_cone + 1e-3,
            "joint {k} angle {angle} exceeded cone limit {max_cone}"
        );
    }
}

#[test]
fn distributed_look_at_chain_aims_and_respects_clamps() {
    let mut b = Rig::builder();
    let hips = b.add_root("hips", Transform::from_xyz(0.0, 1.0, 0.0));
    let spine = b.add_bone("spine", hips, Transform::from_xyz(0.0, 0.25, 0.0));
    let neck = b.add_bone("neck", spine, Transform::from_xyz(0.0, 0.2, 0.0));
    let head = b.add_bone("head", neck, Transform::from_xyz(0.0, 0.15, 0.0));
    let rig = b.build().expect("valid rig");

    // 1. Reachable target in front-right: head forward (`+Z`) aligns cleanly with target direction.
    let chain = [
        LookAtBone::new(spine, 0.2, 0.5, 0.4),
        LookAtBone::new(neck, 0.3, 0.6, 0.4),
        LookAtBone::new(head, 0.5, 0.8, 0.5),
    ];
    let target = Vec3::new(1.2, 1.9, 3.0);
    let mut local = LocalPose::from_rig(&rig);
    let mut model = ModelPose::from_rig(&rig);
    model.compute_from(&rig, &local);

    solve_look_at_chain(
        &rig,
        &mut local,
        &mut model,
        &chain,
        target,
        &LookAtConfig::new(),
    );
    let head_tf = model.transform(head);
    let head_fwd = (head_tf.rotation * Vec3::Z).normalize();
    let to_target = (target - head_tf.position).normalize();
    assert!(
        head_fwd.dot(to_target) > 0.998,
        "head forward {head_fwd:?} did not align with {to_target:?}"
    );

    // 2. Extreme rear target behind character: per-bone local angular change never exceeds clamp!
    let tight_chain = [
        LookAtBone::new(spine, 0.3, 0.15, 0.10),
        LookAtBone::new(neck, 0.3, 0.20, 0.10),
        LookAtBone::new(head, 0.4, 0.25, 0.15),
    ];
    let mut local_clamped = LocalPose::from_rig(&rig);
    let mut model_clamped = ModelPose::from_rig(&rig);
    model_clamped.compute_from(&rig, &local_clamped);
    solve_look_at_chain(
        &rig,
        &mut local_clamped,
        &mut model_clamped,
        &tight_chain,
        Vec3::new(2.0, 4.0, -3.0),
        &LookAtConfig::new(),
    );
    for spec in &tight_chain {
        let q = local_clamped.get(spec.bone).expect("bone").rotation;
        let total_angle = 2.0 * q.w.abs().clamp(0.0, 1.0).acos();
        let bound = (spec.max_yaw.hypot(spec.max_pitch)) + 1e-3;
        assert!(
            total_angle <= bound,
            "bone {} local angle {} exceeded clamp bound {}",
            spec.bone,
            total_angle,
            bound
        );
    }
}

#[test]
fn stride_and_orientation_warping_and_twist_bones() {
    let mut b = Rig::builder();
    let hips = b.add_root("hips", Transform::from_xyz(0.0, 0.95, 0.0));
    let spine0 = b.add_bone("spine0", hips, Transform::from_xyz(0.0, 0.2, 0.0));
    let spine1 = b.add_bone("spine1", spine0, Transform::from_xyz(0.0, 0.2, 0.0));
    let l_thigh = b.add_bone("l_thigh", hips, Transform::from_xyz(-0.1, 0.0, 0.0));
    let l_calf = b.add_bone("l_calf", l_thigh, Transform::from_xyz(0.0, -0.45, 0.02));
    let l_foot = b.add_bone("l_foot", l_calf, Transform::from_xyz(0.0, -0.45, 0.18));
    let r_thigh = b.add_bone("r_thigh", hips, Transform::from_xyz(0.1, 0.0, 0.0));
    let r_calf = b.add_bone("r_calf", r_thigh, Transform::from_xyz(0.0, -0.45, 0.02));
    let r_foot = b.add_bone("r_foot", r_calf, Transform::from_xyz(0.0, -0.45, -0.18));
    let wrist = b.add_bone("wrist", spine1, Transform::from_xyz(-0.5, 0.1, 0.0));
    let forearm_twist = b.add_bone(
        "forearm_twist",
        spine1,
        Transform::from_xyz(-0.25, 0.1, 0.0),
    );
    let rig = b.build().expect("valid rig");

    let mut local = LocalPose::from_rig(&rig);
    let mut model = ModelPose::from_rig(&rig);
    model.compute_from(&rig, &local);

    let orig_sep = (model.transform(l_foot).position.z - model.transform(r_foot).position.z).abs();
    apply_stride_warp(
        &rig,
        &mut local,
        &mut model,
        &StrideWarpConfig::new(
            hips,
            [l_thigh, l_calf, l_foot],
            [r_thigh, r_calf, r_foot],
            0.5,
        ),
    );
    let half_sep = (model.transform(l_foot).position.z - model.transform(r_foot).position.z).abs();
    assert!((half_sep - 0.5 * orig_sep).abs() < 1e-3);

    // Orientation warp rotates hips by +0.4 rad while keeping top spine facing +Z!
    apply_orientation_warp(
        &rig,
        &mut local,
        &mut model,
        &OrientationWarpConfig::new(hips, &[spine0, spine1], 0.4),
    );
    let hips_fwd = model.transform(hips).rotation * Vec3::Z;
    let chest_fwd = model.transform(spine1).rotation * Vec3::Z;
    assert!((hips_fwd.x.atan2(hips_fwd.z) - 0.4).abs() < 1e-4);
    assert!(chest_fwd.x.atan2(chest_fwd.z).abs() < 1e-4);

    // Twist bone receives exact 50% of wrist roll around `-X` while ignoring perpendicular swing!
    local.get_mut(wrist).expect("wrist").rotation =
        Quat::from_rotation_z(0.5) * Quat::from_rotation_x(0.8);
    apply_twist_bone(&rig, &mut local, wrist, forearm_twist, Vec3::X, 0.5);
    let twist_q = local.get(forearm_twist).expect("twist").rotation;
    let expected_half_roll = Quat::from_rotation_x(0.4);
    assert!(twist_q.dot(expected_half_roll).abs() > 0.995);
}

#[test]
fn spring_bone_determinism_stability_and_collider_pushout() {
    let mut b = Rig::builder();
    let anchor = b.add_root("anchor", Transform::from_xyz(0.0, 1.4, 0.0));
    let c1 = b.add_bone("c1", anchor, Transform::from_xyz(0.0, -0.25, 0.0));
    let c2 = b.add_bone("c2", c1, Transform::from_xyz(0.0, -0.25, 0.0));
    let c3 = b.add_bone("c3", c2, Transform::from_xyz(0.0, -0.25, 0.0));
    let rig = b.build().expect("valid rig");

    // Place a sphere collider directly intersecting the vertical rest hang of the cape!
    let sphere_center = Vec3::new(0.0, 1.0, -0.05);
    let sphere_radius = 0.22_f32;
    let hit_radius = 0.03_f32;
    let colliders = [
        SpringBoneCollider::sphere(sphere_center, sphere_radius),
        SpringBoneCollider::capsule(
            Vec3::new(-0.3, 0.7, -0.05),
            Vec3::new(0.3, 0.7, -0.05),
            0.12,
        ),
    ];
    let cfg = SpringBoneConfig::new()
        .with_stiffness(120.0)
        .with_damping(12.0)
        .with_wind(Vec3::new(0.0, 0.0, -4.0))
        .with_hit_radius(hit_radius)
        .with_max_cone_angle(1.1);

    let run_sim = || {
        let mut chain = SpringBoneChain::new(vec![anchor, c1, c2, c3], cfg);
        let mut local = LocalPose::from_rig(&rig);
        let mut model = ModelPose::from_rig(&rig);
        for frame in 0..90 {
            // Include a frame hitch (`dt = 0.08s`) to verify substepped unconditional stability.
            let dt = if frame == 30 { 0.08 } else { 1.0 / 60.0 };
            local.reset_to_bind(&rig);
            model.compute_from(&rig, &local);
            chain.step(dt, &rig, &mut local, &mut model, &colliders);
            for &tip in chain.simulated_tips() {
                assert!(tip.is_finite());
            }
        }
        (chain, model)
    };

    let (chain_a, model_a) = run_sim();
    let (chain_b, model_b) = run_sim();
    assert_eq!(chain_a.simulated_tips(), chain_b.simulated_tips());
    assert_eq!(model_a.transforms(), model_b.transforms());

    // After settling against the torso sphere collider, joints within reach of the sphere must not
    // penetrate inside `sphere_radius + hit_radius` (within cone/length kinematic feasibility).
    let dist_c1 = model_a.transform(c1).position.distance(sphere_center);
    assert!(
        dist_c1 >= (sphere_radius + hit_radius) - 1e-3,
        "spring joint penetrated sphere collider: dist={dist_c1}"
    );
}

#[test]
fn motion_matching_selects_nearest_locomotion_clip_and_pairs_with_inertializer() {
    let mut b = Rig::builder();
    let hips = b.add_root("hips", Transform::from_xyz(0.0, 0.95, 0.0));
    let l_foot = b.add_bone("l_foot", hips, Transform::from_xyz(-0.12, -0.90, 0.0));
    let r_foot = b.add_bone("r_foot", hips, Transform::from_xyz(0.12, -0.90, 0.0));
    let rig = b.build().expect("valid rig");

    // Clip 0: Stationary Idle
    let idle = PoseClip::new("idle", 1.0).with_track(BoneTrack::new(hips).with_translations(
        vec![0.0, 1.0],
        vec![Vec3::new(0.0, 0.95, 0.0), Vec3::new(0.0, 0.95, 0.0)],
    ));
    // Clip 1: Walk forward at 1.5 m/s
    let walk = PoseClip::new("walk", 1.0).with_track(BoneTrack::new(hips).with_translations(
        vec![0.0, 1.0],
        vec![Vec3::new(0.0, 0.95, 0.0), Vec3::new(0.0, 0.95, 1.5)],
    ));
    // Clip 2: Sprint forward at 5.0 m/s
    let sprint = PoseClip::new("sprint", 1.0).with_track(BoneTrack::new(hips).with_translations(
        vec![0.0, 1.0],
        vec![Vec3::new(0.0, 0.95, 0.0), Vec3::new(0.0, 0.95, 5.0)],
    ));
    let clips = [idle, walk, sprint];

    let mut builder = MotionDatabase::builder(hips, l_foot, r_foot).with_sample_fps(20.0);
    for (ci, c) in clips.iter().enumerate() {
        builder.add_clip(ci, c, LoopMode::Loop, &rig);
    }
    let db = builder.build();
    assert_eq!(db.frame_count(), 60);

    let local = LocalPose::from_rig(&rig);
    let mut model = ModelPose::from_rig(&rig);
    model.compute_from(&rig, &local);

    // 1. Stationary predictor -> selects Idle (clip 0).
    let pred_idle = TrajectoryPredictor::new();
    let q_idle = MotionQuery::from_poses_and_predictor(
        &db,
        &rig,
        &model,
        &model,
        1.0 / 60.0,
        &pred_idle,
        Vec2::ZERO,
        0.0,
    );
    let m_idle = search_best_frame(&db, &q_idle).expect("match");
    assert_eq!(m_idle.clip_index, 0);

    // 2. Predictor cruising at 5.0 m/s along `+Z` -> selects Sprint (clip 2) and pairs cleanly with Inertializer!
    let mut pred_sprint = TrajectoryPredictor::new();
    for _ in 0..60 {
        pred_sprint.step(1.0 / 60.0, Vec2::new(0.0, 5.0), 0.0);
    }
    let mut prev_model = model.clone();
    prev_model.transforms_mut()[hips].position.z -= 5.0 / 60.0;
    let q_sprint = MotionQuery::from_poses_and_predictor(
        &db,
        &rig,
        &prev_model,
        &model,
        1.0 / 60.0,
        &pred_sprint,
        Vec2::new(0.0, 5.0),
        0.0,
    )
    .with_current_frame(m_idle.frame_index);
    let m_sprint = search_best_frame(&db, &q_sprint).expect("match");
    assert_eq!(m_sprint.clip_index, 2);
    assert!(m_sprint.switched);

    let mut target_pose = LocalPose::from_rig(&rig);
    clips[m_sprint.clip_index].sample_into(&rig, m_sprint.time, LoopMode::Loop, &mut target_pose);
    let mut inertial = Inertializer::new(rig.bone_count(), 0.08);
    inertial.transition(PoseMotion::still(&local), PoseMotion::still(&target_pose));
    inertial.apply(&mut target_pose);
    assert!(
        (target_pose.get(hips).expect("hips").position - local.get(hips).expect("hips").position)
            .length()
            < 1e-5
    );
}
