//! Repeatable `--release` CPU micro-benchmark for a full 64-bone character evaluation pipeline:
//!
//! 1. Motion Matching (`TrajectoryPredictor` + 900-frame `MotionDatabase` search)
//! 2. `PoseClip` sampling + `Inertializer` critically-damped spring evaluation
//! 3. `ModelPose` forward kinematics (64 bones)
//! 4. Analytic Two-Bone IK (left & right legs + left & right arms)
//! 5. Multi-bone FABRIK (6-bone tail/coat chain with cone limits)
//! 6. Distributed Look-At IK (3-bone spine → neck → head chain)
//! 7. Deterministic Spring Bones (2 × 5-bone cape/hair chains against sphere + capsule colliders)
//! 8. Skinning palette output (`ModelPose::write_joint_matrices` for 64 `Mat4`s)

use std::hint::black_box;
use std::time::Instant;

use glam::{Mat4, Quat, Vec2, Vec3};
use relic_anim::{
    BoneTrack, FabrikConfig, Inertializer, LocalPose, LookAtBone, LookAtConfig, ModelPose,
    MotionDatabase, MotionQuery, PoseClip, PoseMotion, Rig, SpringBoneChain, SpringBoneCollider,
    SpringBoneConfig, TrajectoryPredictor, TwoBoneIkConfig, search_best_frame, solve_fabrik,
    solve_look_at_chain, solve_two_bone_ik,
};
use relic_core::{LoopMode, MAX_SKIN_JOINTS, Transform};

struct Humanoid64 {
    rig: Rig,
    hips: usize,
    spine: [usize; 3],
    neck: usize,
    head: usize,
    left_leg: [usize; 3],
    right_leg: [usize; 3],
    left_arm: [usize; 3],
    right_arm: [usize; 3],
    tail_chain: [usize; 6],
    cape_left: Vec<usize>,
    cape_right: Vec<usize>,
}

fn build_64_bone_humanoid() -> Result<Humanoid64, relic_anim::RigError> {
    let mut b = Rig::builder();
    let hips = b.add_root("hips", Transform::from_xyz(0.0, 0.95, 0.0));
    let s0 = b.add_bone("spine_0", hips, Transform::from_xyz(0.0, 0.14, 0.0));
    let s1 = b.add_bone("spine_1", s0, Transform::from_xyz(0.0, 0.15, 0.0));
    let s2 = b.add_bone("spine_2", s1, Transform::from_xyz(0.0, 0.15, 0.0));
    let neck = b.add_bone("neck", s2, Transform::from_xyz(0.0, 0.12, 0.0));
    let head = b.add_bone("head", neck, Transform::from_xyz(0.0, 0.11, 0.0));

    // Legs (2 × 4 = 8 bones -> total 14)
    let l_thigh = b.add_bone("l_thigh", hips, Transform::from_xyz(-0.11, -0.05, 0.0));
    let l_calf = b.add_bone("l_calf", l_thigh, Transform::from_xyz(0.0, -0.44, 0.02));
    let l_foot = b.add_bone("l_foot", l_calf, Transform::from_xyz(0.0, -0.44, 0.0));
    let _l_toe = b.add_bone("l_toe", l_foot, Transform::from_xyz(0.0, -0.02, 0.12));

    let r_thigh = b.add_bone("r_thigh", hips, Transform::from_xyz(0.11, -0.05, 0.0));
    let r_calf = b.add_bone("r_calf", r_thigh, Transform::from_xyz(0.0, -0.44, 0.02));
    let r_foot = b.add_bone("r_foot", r_calf, Transform::from_xyz(0.0, -0.44, 0.0));
    let _r_toe = b.add_bone("r_toe", r_foot, Transform::from_xyz(0.0, -0.02, 0.12));

    // Arms + fingers (2 × 12 = 24 bones -> total 38)
    let l_clav = b.add_bone("l_clav", s2, Transform::from_xyz(-0.08, 0.09, 0.0));
    let l_upper = b.add_bone("l_upper", l_clav, Transform::from_xyz(-0.10, 0.0, 0.0));
    let l_fore = b.add_bone("l_fore", l_upper, Transform::from_xyz(-0.28, 0.0, 0.02));
    let l_hand = b.add_bone("l_hand", l_fore, Transform::from_xyz(-0.26, 0.0, 0.0));
    for f in 0..4 {
        let p0 = b.add_bone(
            format!("l_finger_{f}_0"),
            l_hand,
            Transform::from_xyz(-0.05, 0.0, -0.03 + (f as f32) * 0.02),
        );
        let _p1 = b.add_bone(
            format!("l_finger_{f}_1"),
            p0,
            Transform::from_xyz(-0.04, 0.0, 0.0),
        );
    }

    let r_clav = b.add_bone("r_clav", s2, Transform::from_xyz(0.08, 0.09, 0.0));
    let r_upper = b.add_bone("r_upper", r_clav, Transform::from_xyz(0.10, 0.0, 0.0));
    let r_fore = b.add_bone("r_fore", r_upper, Transform::from_xyz(0.28, 0.0, 0.02));
    let r_hand = b.add_bone("r_hand", r_fore, Transform::from_xyz(0.26, 0.0, 0.0));
    for f in 0..4 {
        let p0 = b.add_bone(
            format!("r_finger_{f}_0"),
            r_hand,
            Transform::from_xyz(0.05, 0.0, -0.03 + (f as f32) * 0.02),
        );
        let _p1 = b.add_bone(
            format!("r_finger_{f}_1"),
            p0,
            Transform::from_xyz(0.04, 0.0, 0.0),
        );
    }

    // 6-bone tail/sash chain for FABRIK (total 44)
    let mut tail_chain = [0_usize; 6];
    let mut prev = hips;
    for (k, slot) in tail_chain.iter_mut().enumerate() {
        let idx = b.add_bone(
            format!("tail_{k}"),
            prev,
            Transform::from_xyz(0.0, -0.04, -0.11),
        );
        *slot = idx;
        prev = idx;
    }

    // Two 5-bone cape chains (10 bones -> total 54)
    let mut cape_left = Vec::with_capacity(5);
    prev = s2;
    for k in 0..5 {
        let idx = b.add_bone(
            format!("cape_l_{k}"),
            prev,
            Transform::from_xyz(if k == 0 { -0.12 } else { 0.0 }, -0.14, -0.04),
        );
        cape_left.push(idx);
        prev = idx;
    }

    let mut cape_right = Vec::with_capacity(5);
    prev = s2;
    for k in 0..5 {
        let idx = b.add_bone(
            format!("cape_r_{k}"),
            prev,
            Transform::from_xyz(if k == 0 { 0.12 } else { 0.0 }, -0.14, -0.04),
        );
        cape_right.push(idx);
        prev = idx;
    }

    // Facial/armor helper bones to reach exact 64 joints (`MAX_SKIN_JOINTS`).
    for k in 0..10 {
        let _ = b.add_bone(
            format!("face_helper_{k}"),
            head,
            Transform::from_xyz(0.01 * (k as f32 - 4.5), 0.02, 0.08),
        );
    }

    let rig = b.build()?;
    assert_eq!(rig.bone_count(), MAX_SKIN_JOINTS);

    Ok(Humanoid64 {
        rig,
        hips,
        spine: [s0, s1, s2],
        neck,
        head,
        left_leg: [l_thigh, l_calf, l_foot],
        right_leg: [r_thigh, r_calf, r_foot],
        left_arm: [l_upper, l_fore, l_hand],
        right_arm: [r_upper, r_fore, r_hand],
        tail_chain,
        cape_left,
        cape_right,
    })
}

fn build_locomotion_clips(h: &Humanoid64) -> Vec<PoseClip> {
    // 10 distinct 3-second locomotion clips -> 30 fps * 3s * 10 = 900 frames in MotionDatabase.
    let speeds = [0.0_f32, 1.2, 2.0, 3.2, 4.8, 1.8, -1.5, 2.5, 3.8, 5.4];
    let yaw_rates = [0.0_f32, 0.0, 0.3, -0.3, 0.0, 0.9, 0.0, -0.8, 0.45, -0.45];
    let duration = 3.0_f32;
    let keys = 31_usize;

    let mut clips = Vec::with_capacity(speeds.len());
    for (ci, (&spd, &yaw_rate)) in speeds.iter().zip(yaw_rates.iter()).enumerate() {
        let mut times = Vec::with_capacity(keys);
        let mut hip_pos = Vec::with_capacity(keys);
        let mut hip_rot = Vec::with_capacity(keys);
        let mut l_thigh_rot = Vec::with_capacity(keys);
        let mut r_thigh_rot = Vec::with_capacity(keys);
        let mut l_arm_rot = Vec::with_capacity(keys);
        let mut r_arm_rot = Vec::with_capacity(keys);

        let mut x = 0.0_f32;
        let mut z = 0.0_f32;
        let mut yaw = 0.0_f32;
        let dt = duration / ((keys - 1) as f32);
        for k in 0..keys {
            let t = (k as f32) * dt;
            times.push(t);
            let phase = t * std::f32::consts::TAU;
            let bob = 0.03 * (2.0 * phase).sin() * (spd.abs() / 4.0).min(1.0);
            hip_pos.push(Vec3::new(x, 0.95 + bob, z));
            hip_rot.push(Quat::from_rotation_y(yaw));

            let swing = 0.55 * phase.sin() * (spd / 4.0).clamp(-1.0, 1.2);
            l_thigh_rot.push(Quat::from_rotation_x(swing));
            r_thigh_rot.push(Quat::from_rotation_x(-swing));
            l_arm_rot.push(Quat::from_rotation_x(-0.7 * swing));
            r_arm_rot.push(Quat::from_rotation_x(0.7 * swing));

            yaw += yaw_rate * dt;
            x += yaw.sin() * spd * dt;
            z += yaw.cos() * spd * dt;
        }

        let mut clip = PoseClip::new(format!("loco_{ci}"), duration);
        clip.add_track(
            BoneTrack::new(h.hips)
                .with_translations(times.clone(), hip_pos)
                .with_rotations(times.clone(), hip_rot),
        );
        clip.add_track(BoneTrack::new(h.left_leg[0]).with_rotations(times.clone(), l_thigh_rot));
        clip.add_track(BoneTrack::new(h.right_leg[0]).with_rotations(times.clone(), r_thigh_rot));
        clip.add_track(BoneTrack::new(h.left_arm[0]).with_rotations(times.clone(), l_arm_rot));
        clip.add_track(BoneTrack::new(h.right_arm[0]).with_rotations(times, r_arm_rot));
        clips.push(clip);
    }
    clips
}

fn percentile_us(sorted_ns: &[u128], p: f64) -> f64 {
    if sorted_ns.is_empty() {
        return 0.0;
    }
    let idx = (((sorted_ns.len() - 1) as f64) * p).round() as usize;
    (sorted_ns[idx.min(sorted_ns.len() - 1)] as f64) / 1000.0
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let h = build_64_bone_humanoid()?;
    let clips = build_locomotion_clips(&h);

    let mut db_builder =
        MotionDatabase::builder(h.hips, h.left_leg[2], h.right_leg[2]).with_sample_fps(30.0);
    for (ci, clip) in clips.iter().enumerate() {
        db_builder.add_clip(ci, clip, LoopMode::Loop, &h.rig);
    }
    let db = db_builder.build();

    let mut local = LocalPose::from_rig(&h.rig);
    let mut prev_local = LocalPose::from_rig(&h.rig);
    let mut prev2_local = LocalPose::from_rig(&h.rig);
    let mut model = ModelPose::from_rig(&h.rig);
    let mut prev_model = ModelPose::from_rig(&h.rig);
    let mut inertial = Inertializer::new(h.rig.bone_count(), 0.09);
    let mut predictor = TrajectoryPredictor::new();

    let spring_cfg = SpringBoneConfig::new()
        .with_stiffness(180.0)
        .with_damping(15.0)
        .with_wind(Vec3::new(0.6, 0.0, -1.4));
    let mut cape_l = SpringBoneChain::new(h.cape_left.clone(), spring_cfg);
    let mut cape_r = SpringBoneChain::new(h.cape_right.clone(), spring_cfg);
    let colliders = [
        SpringBoneCollider::sphere(Vec3::new(0.0, 1.15, -0.02), 0.18),
        SpringBoneCollider::capsule(Vec3::new(0.0, 0.85, 0.0), Vec3::new(0.0, 1.35, 0.0), 0.15),
    ];
    let look_chain = [
        LookAtBone::new(h.spine[1], 0.2, 0.35, 0.25),
        LookAtBone::new(h.neck, 0.35, 0.55, 0.35),
        LookAtBone::new(h.head, 0.45, 0.85, 0.55),
    ];
    let look_cfg = LookAtConfig::new();
    let mut joint_palette = [Mat4::IDENTITY; MAX_SKIN_JOINTS];

    let dt = 1.0_f32 / 60.0;
    let mut current_frame: Option<usize> = None;
    let mut active_clip = 0_usize;
    let mut active_time = 0.0_f32;

    let warmup = 300_usize;
    let samples_count = 2_000_usize;
    let mut frame_times_ns = Vec::with_capacity(samples_count);

    for step_idx in 0..(warmup + samples_count) {
        let phase = (step_idx as f32) * 0.03;
        let desired_vel = Vec2::new(1.4 * phase.sin(), 3.2 * phase.cos());
        let desired_yaw = desired_vel.x.atan2(desired_vel.y.max(0.1));

        let t0 = Instant::now();

        // 1. Motion matching every frame (worst-case per-frame query over 900 frames).
        predictor.step(dt, desired_vel, desired_yaw);
        let mut query = MotionQuery::from_poses_and_predictor(
            &db,
            &h.rig,
            &prev_model,
            &model,
            dt,
            &predictor,
            desired_vel,
            desired_yaw,
        );
        if let Some(cf) = current_frame {
            query = query.with_current_frame(cf);
        }
        if let Some(matched) = search_best_frame(&db, &query) {
            current_frame = Some(matched.frame_index);
            if matched.switched {
                active_clip = matched.clip_index;
                active_time = matched.time;
                clips[active_clip].sample_into(&h.rig, active_time, LoopMode::Loop, &mut local);
                inertial.transition(
                    PoseMotion::since(&prev_local, &prev2_local, dt),
                    PoseMotion::still(&local),
                );
            }
        }

        // 2. Single-clip evaluation + analytical inertialization + 64-bone FK.
        active_time += dt;
        clips[active_clip].sample_into(&h.rig, active_time, LoopMode::Loop, &mut local);
        local.lock_root_motion_bone(&h.rig, relic_anim::RootMotionMode::PlanarXz);
        inertial.update_and_apply(dt, &mut local);
        prev2_local.copy_from(&prev_local);
        prev_local.copy_from(&local);

        prev_model.copy_from(&model);
        model.compute_from(&h.rig, &local);

        // 3. Four analytic Two-Bone IK limbs (2 feet + 2 VR/weapon hands).
        let l_foot_target = Vec3::new(-0.11, 0.06 + 0.02 * phase.sin(), 0.14 * phase.cos());
        let r_foot_target = Vec3::new(0.11, 0.06 - 0.02 * phase.sin(), -0.14 * phase.cos());
        let _ = solve_two_bone_ik(
            &h.rig,
            &mut local,
            &mut model,
            &TwoBoneIkConfig::new(
                h.left_leg[0],
                h.left_leg[1],
                h.left_leg[2],
                l_foot_target,
                Vec3::new(-0.11, 0.5, 0.8),
            )
            .with_soft_extension(0.02),
        );
        let _ = solve_two_bone_ik(
            &h.rig,
            &mut local,
            &mut model,
            &TwoBoneIkConfig::new(
                h.right_leg[0],
                h.right_leg[1],
                h.right_leg[2],
                r_foot_target,
                Vec3::new(0.11, 0.5, 0.8),
            )
            .with_soft_extension(0.02),
        );
        let _ = solve_two_bone_ik(
            &h.rig,
            &mut local,
            &mut model,
            &TwoBoneIkConfig::new(
                h.left_arm[0],
                h.left_arm[1],
                h.left_arm[2],
                Vec3::new(-0.34, 1.18, 0.32),
                Vec3::new(-0.4, 1.0, -0.5),
            ),
        );
        let _ = solve_two_bone_ik(
            &h.rig,
            &mut local,
            &mut model,
            &TwoBoneIkConfig::new(
                h.right_arm[0],
                h.right_arm[1],
                h.right_arm[2],
                Vec3::new(0.34, 1.22, 0.36),
                Vec3::new(0.4, 1.0, -0.5),
            ),
        );

        // 4. Multi-bone FABRIK (6-bone tail chain with cone limits) + 3-bone Look-At IK.
        let tail_target = Vec3::new(0.18 * phase.sin(), 0.62, -0.48);
        let _ = solve_fabrik(
            &h.rig,
            &mut local,
            &mut model,
            &FabrikConfig::new(&h.tail_chain, tail_target)
                .with_max_iterations(8)
                .with_cone_limit(0.65),
        );
        solve_look_at_chain(
            &h.rig,
            &mut local,
            &mut model,
            &look_chain,
            Vec3::new(1.5 * phase.sin(), 1.6, 3.0),
            &look_cfg,
        );

        // 5. Two 5-bone spring-bone cape chains against body colliders + 64-bone skinning palette.
        cape_l.step(dt, &h.rig, &mut local, &mut model, &colliders);
        cape_r.step(dt, &h.rig, &mut local, &mut model, &colliders);
        let written = model.write_joint_matrices(&h.rig, &mut joint_palette);
        black_box(written);
        black_box(&joint_palette);

        let elapsed_ns = t0.elapsed().as_nanos();
        if step_idx >= warmup {
            frame_times_ns.push(elapsed_ns);
        }
    }

    frame_times_ns.sort_unstable();
    let median_us = percentile_us(&frame_times_ns, 0.50);
    let p90_us = percentile_us(&frame_times_ns, 0.90);
    let p99_us = percentile_us(&frame_times_ns, 0.99);

    println!(
        "relic-anim bench_anim (64 bones, {} motion-db frames, 4x TwoBoneIK + 6-bone FABRIK + 3-bone LookAt + 2x5 SpringBones + 64 Mat4 skinning):",
        db.frame_count()
    );
    println!(
        "  full character eval: median = {:.2} us/character | p90 = {:.2} us/character | p99 = {:.2} us/character",
        median_us, p90_us, p99_us
    );
    Ok(())
}
