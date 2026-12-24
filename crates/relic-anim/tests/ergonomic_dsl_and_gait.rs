use glam::{Mat4, Quat, Vec3};
use relic_anim::{
    AnimStateSource, ArmPose, BoneTrack, ClipAuditIssue, ClipBuilder, Ease, GaitGenerator,
    GaitParams, HumanoidAnimator, HumanoidBone, HumanoidRig, IdleParams, JointAxis, LegPose,
    LocalPose, ModelPose, PoseBuilder, PoseClip, Rig, Side, SpringBoneChain, SpringBoneConfig,
    StairParams, audit_clip,
};
use relic_core::{DualQuat, LoopMode, Scene, Skeleton, Transform};

fn build_named_rig(names: &[(&str, Option<usize>, [f32; 3])]) -> Rig {
    let mut b = Rig::builder();
    for &(name, parent, pos) in names {
        let tf = Transform::from_xyz(pos[0], pos[1], pos[2]);
        match parent {
            None => {
                b.add_root(name, tf);
            }
            Some(p) => {
                b.add_bone(name, p, tf);
            }
        }
    }
    b.build().expect("valid topological test rig")
}

#[test]
fn humanoid_rig_auto_maps_relic_mixamo_gltf_blender_and_unreal_names() {
    let standard = HumanoidRig::standard();
    assert_eq!(standard.mapped_bone_count(), HumanoidBone::COUNT);

    // Mixamo T-pose rig (arms extended horizontally along +/-X in bind pose!).
    let mixamo_specs: &[(&str, Option<usize>, [f32; 3])] = &[
        ("mixamorig:Hips", None, [0.0, 0.96, 0.0]),
        ("mixamorig:Spine", Some(0), [0.0, 0.14, 0.0]),
        ("mixamorig:Spine2", Some(1), [0.0, 0.22, 0.0]),
        ("mixamorig:Neck", Some(2), [0.0, 0.18, 0.0]),
        ("mixamorig:Head", Some(3), [0.0, 0.10, 0.0]),
        ("mixamorig:LeftUpLeg", Some(0), [0.10, -0.04, 0.0]),
        ("mixamorig:LeftLeg", Some(5), [0.0, -0.42, 0.01]),
        ("mixamorig:LeftFoot", Some(6), [0.0, -0.41, -0.01]),
        ("mixamorig:RightUpLeg", Some(0), [-0.10, -0.04, 0.0]),
        ("mixamorig:RightLeg", Some(8), [0.0, -0.42, 0.01]),
        ("mixamorig:RightFoot", Some(9), [0.0, -0.41, -0.01]),
        ("mixamorig:LeftArm", Some(2), [0.18, 0.12, 0.0]),
        ("mixamorig:LeftForeArm", Some(11), [0.26, 0.0, 0.0]),
        ("mixamorig:LeftHand", Some(12), [0.24, 0.0, 0.0]),
        ("mixamorig:RightArm", Some(2), [-0.18, 0.12, 0.0]),
        ("mixamorig:RightForeArm", Some(14), [-0.26, 0.0, 0.0]),
        ("mixamorig:RightHand", Some(15), [-0.24, 0.0, 0.0]),
    ];
    let mixamo_rig = build_named_rig(mixamo_specs);
    let mixamo = HumanoidRig::from_rig_by_name(&mixamo_rig);
    assert_eq!(mixamo.mapped_bone_count(), 17); // all 17 non-twist bones mapped
    assert!(mixamo.right_x_sign() < 0.0); // RightUpLeg is at -X, LeftUpLeg at +X

    // Verify T-pose neutralizes to hanging arms at 0 deg shoulder_raise_deg!
    let neutral_local = mixamo.pose().build();
    let mut neutral_model = ModelPose::from_rig(mixamo.rig());
    neutral_model.compute_from(mixamo.rig(), &neutral_local);
    let l_shoulder = neutral_model
        .transform(mixamo.bone(HumanoidBone::LeftUpperArm).expect("l_arm"))
        .position;
    let l_hand = neutral_model
        .transform(mixamo.bone(HumanoidBone::LeftHand).expect("l_hand"))
        .position;
    assert!(
        l_hand.y < l_shoulder.y - 0.45,
        "T-pose arm should calibrate to neutral hanging arm: shoulder={l_shoulder:?}, hand={l_hand:?}"
    );

    // Verify GaitGenerator::walk works cleanly on a Mixamo T-pose rig with +X=Left!
    let mixamo_walk = GaitGenerator::walk(&mixamo, &GaitParams::default());
    let mixamo_report = audit_clip(&mixamo, &mixamo_walk, 1.2);
    assert!(mixamo_report.is_clean(), "{mixamo_report}");

    // glTF / VRM camelCase naming.
    let gltf_specs: &[(&str, Option<usize>, [f32; 3])] = &[
        ("hips", None, [0.0, 0.94, 0.0]),
        ("spine", Some(0), [0.0, 0.16, 0.0]),
        ("upperChest", Some(1), [0.0, 0.22, 0.0]),
        ("neck", Some(2), [0.0, 0.18, 0.0]),
        ("head", Some(3), [0.0, 0.10, 0.0]),
        ("LeftUpperLeg", Some(0), [-0.10, -0.04, 0.0]),
        ("LeftLowerLeg", Some(5), [0.0, -0.41, 0.0]),
        ("LeftFoot", Some(6), [0.0, -0.40, 0.0]),
        ("RightUpperLeg", Some(0), [0.10, -0.04, 0.0]),
        ("RightLowerLeg", Some(8), [0.0, -0.41, 0.0]),
        ("RightFoot", Some(9), [0.0, -0.40, 0.0]),
        ("LeftUpperArm", Some(2), [-0.20, 0.12, 0.0]),
        ("LeftLowerArm", Some(11), [0.0, -0.26, 0.0]),
        ("LeftHand", Some(12), [0.0, -0.24, 0.0]),
        ("RightUpperArm", Some(2), [0.20, 0.12, 0.0]),
        ("RightLowerArm", Some(14), [0.0, -0.26, 0.0]),
        ("RightHand", Some(15), [0.0, -0.24, 0.0]),
    ];
    let gltf = HumanoidRig::from_rig_by_name(&build_named_rig(gltf_specs));
    assert_eq!(gltf.mapped_bone_count(), 17);

    // Blender `.L` / `.R` & Unreal `_l` / `_r` + manual builder override.
    let ue_specs: &[(&str, Option<usize>, [f32; 3])] = &[
        ("pelvis", None, [0.0, 0.94, 0.0]),
        ("spine_01", Some(0), [0.0, 0.16, 0.0]),
        ("spine_02", Some(1), [0.0, 0.22, 0.0]),
        ("neck_01", Some(2), [0.0, 0.18, 0.0]),
        ("head", Some(3), [0.0, 0.10, 0.0]),
        ("Thigh.L", Some(0), [-0.10, -0.04, 0.0]),
        ("Shin.L", Some(5), [0.0, -0.41, 0.0]),
        ("Foot.L", Some(6), [0.0, -0.40, 0.0]),
        ("thigh_r", Some(0), [0.10, -0.04, 0.0]),
        ("calf_r", Some(8), [0.0, -0.41, 0.0]),
        ("foot_r", Some(9), [0.0, -0.40, 0.0]),
        ("upperarm_l", Some(2), [-0.20, 0.12, 0.0]),
        ("lowerarm_l", Some(11), [0.0, -0.26, 0.0]),
        ("lowerarm_twist_01_l", Some(12), [0.0, -0.12, 0.0]),
        ("hand_l", Some(13), [0.0, -0.12, 0.0]),
        ("UpperArm.R", Some(2), [0.20, 0.12, 0.0]),
        ("Forearm.R", Some(15), [0.0, -0.26, 0.0]),
        ("Forearm_Roll.R", Some(16), [0.0, -0.12, 0.0]),
        ("Hand.R", Some(17), [0.0, -0.12, 0.0]),
    ];
    let ue_rig = build_named_rig(ue_specs);
    let ue = HumanoidRig::from_rig_by_name(&ue_rig);
    assert_eq!(ue.mapped_bone_count(), 19);

    let manual = HumanoidRig::builder(&ue_rig)
        .map(HumanoidBone::Hips, 0)
        .map_name(HumanoidBone::Head, "head")
        .build();
    assert_eq!(manual.bone(HumanoidBone::Hips), Some(0));
    assert_eq!(manual.bone(HumanoidBone::Head), Some(4));
}

#[test]
fn pose_builder_directions_and_sagittal_mirror_symmetry() {
    let h = HumanoidRig::standard();
    let rig = h.rig();
    let bind_model = ModelPose::from_rig(rig);

    let pose = PoseBuilder::new(&h)
        .hips_offset(Vec3::new(-0.025, -0.03, 0.01))
        .hips_sway_deg(4.0)
        .hips_twist_deg(6.5)
        .pelvis_tilt_deg(2.5)
        .lean_forward_deg(12.0)
        .lean_side_deg(-3.5)
        .chest_twist_deg(-8.0)
        .head_look_deg(18.0, 10.0, -4.0)
        .leg(
            Side::Left,
            LegPose {
                hip_swing_deg: 32.0,
                hip_abduct_deg: 8.0,
                knee_bend_deg: 10.0,
                ankle_pitch_deg: 12.0,
            },
        )
        .leg(
            Side::Right,
            LegPose {
                hip_swing_deg: -20.0,
                hip_abduct_deg: 4.0,
                knee_bend_deg: 65.0,
                ankle_pitch_deg: -15.0,
            },
        )
        .arm(
            Side::Left,
            ArmPose {
                shoulder_swing_deg: -24.0,
                shoulder_raise_deg: 18.0,
                elbow_bend_deg: 25.0,
                forearm_twist_deg: -15.0,
                wrist_pitch_deg: -5.0,
            },
        )
        .arm(
            Side::Right,
            ArmPose {
                shoulder_swing_deg: 35.0,
                shoulder_raise_deg: 42.0,
                elbow_bend_deg: 75.0,
                forearm_twist_deg: 25.0,
                wrist_pitch_deg: 12.0,
            },
        );

    let mut model_a = ModelPose::from_rig(rig);
    model_a.compute_from(rig, &pose.build());

    // Left leg swung +32 deg forward moves foot forward (+Z); Right knee bent 65 deg moves foot back (-Z) & up (+Y).
    let l_foot = model_a
        .transform(h.bone(HumanoidBone::LeftFoot).expect("lf"))
        .position;
    let r_foot = model_a
        .transform(h.bone(HumanoidBone::RightFoot).expect("rf"))
        .position;
    assert!(
        l_foot.z > 0.15,
        "forward hip swing must advance foot in +Z: {l_foot:?}"
    );
    assert!(
        r_foot.z < -0.20,
        "backward hip + knee bend must move foot in -Z: {r_foot:?}"
    );
    assert!(
        r_foot.y > 0.18,
        "65 deg knee flexion must lift foot in +Y: {r_foot:?}"
    );

    // Forward lean moves head forward (+Z) relative to bind.
    let head_bind = bind_model
        .transform(h.bone(HumanoidBone::Head).expect("hd"))
        .position;
    let head_a = model_a.transform(h.bone(HumanoidBone::Head).expect("hd"));
    assert!(head_a.position.z > head_bind.z + 0.04);

    // Exact sagittal mirror reflection across X = 0!
    let mirrored = pose.mirror_left_right();
    let mut model_b = ModelPose::from_rig(rig);
    model_b.compute_from(rig, &mirrored.build());

    for hb in HumanoidBone::ALL {
        let b_orig = h.bone(hb).expect("mapped");
        let b_mirr = h.bone(hb.mirrored()).expect("mapped mirror");
        let pa = model_a.transform(b_orig).position;
        let pb = model_b.transform(b_mirr).position;
        let reflected = Vec3::new(-pa.x, pa.y, pa.z);
        assert!(
            reflected.distance(pb) < 1e-5,
            "sagittal mirror mismatch for {hb:?}: expected {reflected:?}, got {pb:?}"
        );
    }
}

#[test]
fn anatomical_joint_limits_clamp_hyperextended_knees_and_elbows() {
    let h = HumanoidRig::standard();

    let broken = h
        .pose()
        .head_look_deg(150.0, 110.0, -90.0)
        .leg(Side::Left, LegPose::new().with_knee_bend_deg(-40.0))
        .arm(Side::Right, ArmPose::new().with_elbow_bend_deg(-55.0));

    let unclamped = broken.build();
    let knee_raw = h
        .decode_bone_angles(HumanoidBone::LeftCalf, &unclamped)
        .expect("calf")[0];
    let elbow_raw = h
        .decode_bone_angles(HumanoidBone::RightForearm, &unclamped)
        .expect("forearm")[0];
    assert!(knee_raw < -35.0);
    assert!(elbow_raw < -50.0);

    let clamped = broken.clamped().build();
    let knee_clamped = h
        .decode_bone_angles(HumanoidBone::LeftCalf, &clamped)
        .expect("calf")[0];
    let elbow_clamped = h
        .decode_bone_angles(HumanoidBone::RightForearm, &clamped)
        .expect("forearm")[0];
    assert!(
        knee_clamped.abs() < 1e-3,
        "hyper-extended -40 deg knee must clamp to 0 deg, got {knee_clamped}"
    );
    assert!(
        elbow_clamped.abs() < 1e-3,
        "backward -55 deg elbow must clamp to 0 deg, got {elbow_clamped}"
    );

    let head_yaw = h
        .decode_bone_angles(HumanoidBone::Head, &clamped)
        .expect("head")[2];
    assert!(head_yaw <= 65.0 + 1e-3);
}

#[test]
fn clip_builder_eases_overlapping_action_mirror_half_and_events() {
    assert!(
        Ease::Anticipate.eval(0.25) < 0.0,
        "Anticipate must wind up < 0"
    );
    assert!(
        Ease::Overshoot.eval(0.75) > 1.0,
        "Overshoot must exceed 1.0"
    );
    for ease in [
        Ease::Linear,
        Ease::Smooth,
        Ease::EaseIn,
        Ease::EaseOut,
        Ease::Anticipate,
        Ease::Overshoot,
        Ease::CubicBezier(0.42, 0.0, 0.58, 1.0),
    ] {
        assert!(ease.eval(0.0).abs() < 1e-5);
        assert!((ease.eval(1.0) - 1.0).abs() < 1e-5);
    }

    let h = HumanoidRig::standard();
    let p0 = h.pose().arm(
        Side::Right,
        ArmPose::new()
            .with_elbow_bend_deg(10.0)
            .with_wrist_pitch_deg(-20.0),
    );
    let p1 = h.pose().arm(
        Side::Right,
        ArmPose::new()
            .with_elbow_bend_deg(90.0)
            .with_wrist_pitch_deg(30.0),
    );

    let no_lag = ClipBuilder::new("no_lag", 1.0, &h)
        .key(0.0, p0)
        .key_eased(0.5, Ease::CubicBezier(0.25, 0.1, 0.25, 1.0), p1)
        .build_looping();

    let with_lag = ClipBuilder::new("with_lag", 1.0, &h)
        .key(0.0, p0)
        .key_eased(0.5, Ease::CubicBezier(0.25, 0.1, 0.25, 1.0), p1)
        .with_overlap(HumanoidBone::RightHand, 0.10)
        .event(0.25, "swing_mid")
        .build_looping();

    // At t = 0.35s, `with_lag` RightHand must match `no_lag` RightHand at t = 0.25s (0.10 phase lag).
    let mut pose_a = LocalPose::from_rig(h.rig());
    let mut pose_b = LocalPose::from_rig(h.rig());
    no_lag.sample_into(h.rig(), 0.25, LoopMode::Loop, &mut pose_a);
    with_lag.sample_into(h.rig(), 0.35, LoopMode::Loop, &mut pose_b);

    let hand_bone = h.bone(HumanoidBone::RightHand).expect("r_hand");
    let qa = pose_a.get(hand_bone).expect("tf").rotation;
    let qb = pose_b.get(hand_bone).expect("tf").rotation;
    assert!(
        qa.dot(qb).abs() > 0.9995,
        "overlapping action phase lag mismatch: qa={qa:?}, qb={qb:?}"
    );

    let mut fired = Vec::new();
    with_lag.collect_events(0.10, 0.40, LoopMode::Loop, &mut fired);
    assert_eq!(fired.len(), 1);
    assert_eq!(fired[0].name, "swing_mid");
}

#[test]
fn gait_generators_all_pass_audit_clip_cleanly_and_audit_catches_defects() {
    let h = HumanoidRig::standard();

    let idle = GaitGenerator::idle(&h, &IdleParams::default());
    let walk = GaitGenerator::walk(&h, &GaitParams::default());
    let run = GaitGenerator::run(&h, &GaitParams::default());
    let stairs = GaitGenerator::climb_stairs(&h, &StairParams::default());
    let wave = GaitGenerator::wave(&h);

    for (clip, expected_speed) in [
        (&idle, 0.0),
        (&walk, 1.2),
        (&run, 3.2),
        (&stairs, 0.7),
        (&wave, 0.0),
    ] {
        let report = audit_clip(&h, clip, expected_speed);
        assert!(report.is_clean(), "expected clean report:\n{report}");
        let formatted = format!("{report}");
        assert!(formatted.contains("status=CLEAN"));
    }

    // Verify foot_plant_l and foot_plant_r fire cleanly across a walk cycle.
    let mut walk_events = Vec::new();
    walk.collect_events(0.0, walk.duration, LoopMode::Loop, &mut walk_events);
    let names: Vec<&str> = walk_events.iter().map(|e| e.name.as_str()).collect();
    assert_eq!(names, vec!["foot_plant_l", "foot_plant_r"]);

    // Verify `wave` raises right hand high and masks cleanly over `walk` without altering feet.
    let mut walk_pose = LocalPose::from_rig(h.rig());
    let mut wave_pose = LocalPose::from_rig(h.rig());
    walk.sample_into(h.rig(), 0.20, LoopMode::Loop, &mut walk_pose);
    wave.sample_into(h.rig(), 0.25, LoopMode::Loop, &mut wave_pose);
    let walk_l_calf = *walk_pose
        .get(h.bone(HumanoidBone::LeftCalf).expect("lc"))
        .expect("tf");

    let mask = h.upper_body_mask();
    walk_pose.blend_masked(&wave_pose, &mask, 1.0);
    assert_eq!(
        *walk_pose
            .get(h.bone(HumanoidBone::LeftCalf).expect("lc"))
            .expect("tf"),
        walk_l_calf,
        "upper_body_mask must leave lower-body stride untouched"
    );
    let mut combined_model = ModelPose::from_rig(h.rig());
    combined_model.compute_from(h.rig(), &walk_pose);
    let r_hand_y = combined_model
        .transform(h.bone(HumanoidBone::RightHand).expect("rh"))
        .position
        .y;
    let chest_y = combined_model
        .transform(h.bone(HumanoidBone::Chest).expect("ch"))
        .position
        .y;
    assert!(
        r_hand_y > chest_y + 0.15,
        "waving right hand should lift well above chest height ({r_hand_y} vs {chest_y})"
    );

    // Negative test 1: Broken loop seam + backward knee hyper-extension in one-shot unclamped clip.
    let bad_clip = ClipBuilder::new("broken_knee_and_seam", 1.0, &h)
        .key(
            0.0,
            h.pose()
                .leg(Side::Left, LegPose::new().with_knee_bend_deg(0.0)),
        )
        .key(
            0.5,
            h.pose()
                .leg(Side::Left, LegPose::new().with_knee_bend_deg(-35.0)),
        )
        .key(
            1.0,
            h.pose()
                .leg(Side::Left, LegPose::new().with_knee_bend_deg(50.0)),
        )
        .build_once();
    let bad_report = audit_clip(&h, &bad_clip, 0.0);
    assert!(!bad_report.is_clean());
    assert!(
        bad_report
            .issues
            .iter()
            .any(|i| matches!(i, ClipAuditIssue::LoopSeamDiscontinuity { .. })),
        "must detect loop seam jump: {bad_report}"
    );
    assert!(
        bad_report.issues.iter().any(|i| matches!(
            i,
            ClipAuditIssue::AnatomicalLimitExceeded(v)
                if v.bone == HumanoidBone::LeftCalf && v.axis == JointAxis::Pitch
        )),
        "must detect hyper-extended LeftCalf pitch: {bad_report}"
    );

    // Negative test 2: 1-frame angular velocity pop.
    let calf_bone = h.bone(HumanoidBone::LeftCalf).expect("lc");
    let pop_clip = PoseClip::from_tracks(
        "pop",
        vec![BoneTrack::new(calf_bone).with_rotations(
            vec![0.0, 0.49, 0.50, 1.0],
            vec![
                Quat::IDENTITY,
                Quat::IDENTITY,
                Quat::from_rotation_x(1.3),
                Quat::IDENTITY,
            ],
        )],
    );
    let pop_report = audit_clip(&h, &pop_clip, 0.0);
    assert!(
        pop_report
            .issues
            .iter()
            .any(|i| matches!(i, ClipAuditIssue::AngularVelocityPop { .. })),
        "must detect angular velocity pop: {pop_report}"
    );

    // Negative test 3: Stationary idle audited with locomotion ground speed > 0.1.
    let slide_report = audit_clip(&h, &idle, 1.5);
    assert!(
        slide_report
            .issues
            .iter()
            .any(|i| matches!(i, ClipAuditIssue::InsufficientLocomotionStride { .. })),
        "must detect insufficient stride for locomotion speed: {slide_report}"
    );
}

#[test]
fn humanoid_animator_end_to_end_stepping_foot_ik_look_at_and_springs() {
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum State {
        Idle,
        Walk,
        Climb,
        Run,
    }

    // Build humanoid rig with an attached 3-bone cape chain under Chest.
    let mut b = Rig::builder();
    let hips = b.add_root("hips", Transform::from_xyz(0.0, 0.94, 0.0));
    let spine = b.add_bone("spine", hips, Transform::from_xyz(0.0, 0.16, 0.0));
    let chest = b.add_bone("chest", spine, Transform::from_xyz(0.0, 0.22, 0.0));
    let neck = b.add_bone("neck", chest, Transform::from_xyz(0.0, 0.18, 0.0));
    let _head = b.add_bone("head", neck, Transform::from_xyz(0.0, 0.10, 0.01));
    let lt = b.add_bone("l_thigh", hips, Transform::from_xyz(-0.105, -0.04, 0.0));
    let lc = b.add_bone("l_calf", lt, Transform::from_xyz(0.0, -0.41, 0.015));
    let _lf = b.add_bone("l_foot", lc, Transform::from_xyz(0.0, -0.40, -0.015));
    let rt = b.add_bone("r_thigh", hips, Transform::from_xyz(0.105, -0.04, 0.0));
    let rc = b.add_bone("r_calf", rt, Transform::from_xyz(0.0, -0.41, 0.015));
    let _rf = b.add_bone("r_foot", rc, Transform::from_xyz(0.0, -0.40, -0.015));
    let la = b.add_bone("l_upper_arm", chest, Transform::from_xyz(-0.20, 0.12, 0.0));
    let lfo = b.add_bone("l_forearm", la, Transform::from_xyz(0.0, -0.26, -0.01));
    let ltw = b.add_bone("l_twist", lfo, Transform::from_xyz(0.0, -0.13, 0.005));
    let _lh = b.add_bone("l_hand", ltw, Transform::from_xyz(0.0, -0.12, 0.005));
    let ra = b.add_bone("r_upper_arm", chest, Transform::from_xyz(0.20, 0.12, 0.0));
    let rfo = b.add_bone("r_forearm", ra, Transform::from_xyz(0.0, -0.26, -0.01));
    let rtw = b.add_bone("r_twist", rfo, Transform::from_xyz(0.0, -0.13, 0.005));
    let _rh = b.add_bone("r_hand", rtw, Transform::from_xyz(0.0, -0.12, 0.005));
    let c0 = b.add_bone("cape_0", chest, Transform::from_xyz(0.0, 0.12, -0.14));
    let c1 = b.add_bone("cape_1", c0, Transform::from_xyz(0.0, -0.25, -0.04));
    let c2 = b.add_bone("cape_2", c1, Transform::from_xyz(0.0, -0.25, -0.04));
    let rig = b.build().expect("valid rig");

    let humanoid = HumanoidRig::from_rig_by_name(&rig);
    let clips = vec![
        GaitGenerator::idle(&humanoid, &IdleParams::default()),
        GaitGenerator::walk(&humanoid, &GaitParams::default()),
        GaitGenerator::climb_stairs(&humanoid, &StairParams::default()),
        GaitGenerator::run(&humanoid, &GaitParams::default()),
        GaitGenerator::wave(&humanoid),
    ];

    let cape = SpringBoneChain::new(vec![c0, c1, c2], SpringBoneConfig::new());

    let mut animator = HumanoidAnimator::new(
        humanoid.clone(),
        clips,
        State::Idle,
        AnimStateSource::looping_clip(0),
    )
    .with_state(State::Walk, AnimStateSource::looping_clip(1))
    .with_state(State::Climb, AnimStateSource::looping_clip(2))
    .with_state(State::Run, AnimStateSource::looping_clip(3))
    .with_spring_chain(cape);

    let stair_ground = |_x: f32, z: f32| -> f32 {
        if z < 0.5 {
            0.0
        } else if z < 1.0 {
            0.18
        } else if z < 1.5 {
            0.36
        } else {
            0.54
        }
    };

    // Start in Idle on flat z = 0, then transition to Walk -> Climb up the 3-step staircase -> Run.
    animator.step(1.0 / 60.0, 0.0, stair_ground);
    let initial_hips_y = animator.model_pose().transform(hips).position.y;

    assert!(animator.set_state(State::Walk));
    assert_eq!(animator.current_state(), State::Walk);
    animator.play_upper_body_overlay(4, LoopMode::Loop, 0.85);
    animator.set_look_at(Some(Vec3::new(1.2, 1.8, 3.0)));

    let mut z = 0.0_f32;
    // Long enough for the trailing foot to leave the last stair, plus one stride on top.
    let mut lowest_on_top = f32::INFINITY;
    for step_idx in 0..150 {
        let dt = 1.0 / 60.0;
        if step_idx == 25 {
            animator.set_state(State::Climb);
        } else if step_idx == 65 {
            animator.set_state(State::Run);
        }
        z += 1.15 * dt;
        let gy = stair_ground(0.0, z);
        animator.set_transform(Vec3::new(0.0, gy, z), 0.0);
        animator.step(dt, 1.15, stair_ground);
        if step_idx >= 100 {
            lowest_on_top = lowest_on_top.min(animator.model_pose().transform(hips).position.y);
        }
    }

    assert!(
        lowest_on_top > initial_hips_y + 0.40,
        "character pelvis should climb the 0.54 m staircase smoothly: {initial_hips_y} -> {lowest_on_top}"
    );

    // Head should yaw rightward (+X) toward the Look-At target at x = +1.2.
    let head_bone = humanoid.bone(HumanoidBone::Head).expect("head");
    let head_fwd = animator.model_pose().transform(head_bone).rotation * Vec3::Z;
    assert!(
        head_fwd.x > 0.10,
        "Look-At IK should turn head toward +X target, got fwd={head_fwd:?}"
    );

    // Skinning matrix & dual-quaternion palettes + Scene sync must succeed cleanly.
    let mut mats = vec![Mat4::IDENTITY; rig.bone_count()];
    let mut dqs = vec![DualQuat::IDENTITY; rig.bone_count()];
    assert_eq!(animator.write_joint_matrices(&mut mats), rig.bone_count());
    assert_eq!(animator.write_joint_dual_quats(&mut dqs), rig.bone_count());

    let mut scene = Scene::new();
    let mut joints = Vec::with_capacity(rig.bone_count());
    for i in 0..rig.bone_count() {
        let tf = rig.bind_transform(i);
        let nid = match rig.parent(i) {
            None => scene.add_group(rig.bone_name(i).unwrap_or("b"), tf),
            Some(p) => scene.add_group_to(joints[p], rig.bone_name(i).unwrap_or("b"), tf),
        };
        joints.push(nid);
    }
    let skeleton = Skeleton::new(joints, rig.inverse_bind_matrices().to_vec());
    animator.apply_to_scene(&skeleton, &mut scene);
}
