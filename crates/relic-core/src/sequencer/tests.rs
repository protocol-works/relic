//! Unit tests for [`super::CineSequencer`]: deterministic replay, shot transitions, Catmull-Rom
//! spline continuity, step-size-invariant bullet-time `scene_dt` integration, trauma-squared shake
//! exponential decay, event firing without double-triggers, and 3D rail / frustum geometry.

use glam::Vec3;

use crate::camera::PerspectiveCamera;
use crate::curve::{CatmullRomCurve3, Curve};

use super::*;

fn sample_three_shot_sequencer() -> CineSequencer {
    let shot_a = CineShot::new(
        "crane_in",
        0.0,
        3.0,
        CatmullRomCurve3::new(vec![
            Vec3::new(-6.0, 5.0, 8.0),
            Vec3::new(-3.0, 3.2, 6.0),
            Vec3::new(0.0, 1.8, 4.5),
        ]),
        CatmullRomCurve3::new(vec![Vec3::new(0.0, 1.2, 0.0), Vec3::new(0.0, 1.4, 0.0)]),
    )
    .with_fov_key(0.0, 0.92)
    .with_fov_key(1.0, 0.72)
    .with_focus_key(0.0, 9.5)
    .with_focus_key(1.0, 4.8)
    .with_aperture(2.8);

    let shot_b = CineShot::new(
        "bullet_dolly",
        3.0,
        7.0,
        CatmullRomCurve3::new(vec![
            Vec3::new(-3.5, 0.9, 2.8),
            Vec3::new(0.0, 1.0, 2.4),
            Vec3::new(3.5, 1.1, 2.8),
        ]),
        CatmullRomCurve3::new(vec![
            Vec3::new(-0.5, 1.5, 0.0),
            Vec3::new(0.0, 1.6, 0.0),
            Vec3::new(0.5, 1.5, 0.0),
        ]),
    )
    .with_fov(0.68)
    .with_aperture(1.8)
    .with_roll(0.14);

    let shot_c = CineShot::new(
        "rack_orbit",
        7.0,
        10.0,
        CatmullRomCurve3::new(vec![
            Vec3::new(4.2, 2.1, 3.8),
            Vec3::new(1.8, 2.4, 5.4),
            Vec3::new(-2.0, 2.6, 5.8),
        ]),
        CatmullRomCurve3::new(vec![Vec3::new(0.0, 1.5, 0.0), Vec3::new(0.0, 1.8, -1.2)]),
    )
    .with_fov_key(0.0, 0.64)
    .with_fov_key(1.0, 0.52)
    .with_focus_key(0.0, 2.2)
    .with_focus_key(1.0, 7.6)
    .with_aperture_key(0.0, 1.4)
    .with_aperture_key(1.0, 4.0);

    CineSequencer::new()
        .with_shot(shot_c)
        .with_shot(shot_a)
        .with_shot(shot_b)
        .with_time_dilation(TimeDilationKey::new(0.0, 1.0))
        .with_time_dilation(TimeDilationKey::new(3.0, 1.0))
        .with_time_dilation(TimeDilationKey::new(4.5, 0.15))
        .with_time_dilation(TimeDilationKey::new(6.5, 0.15))
        .with_time_dilation(TimeDilationKey::new(7.5, 1.0))
        .with_event(CineEvent::new("seq_start", 0.0))
        .with_event(CineEvent::new("cut_to_dolly", 3.0))
        .with_event(CineEvent::new("slow_mo_apex", 5.0))
        .with_event(CineEvent::new("cut_to_rack", 7.0))
        .with_event(CineEvent::new("seq_finish", 10.0))
}

#[test]
fn deterministic_replay_produces_bit_identical_outputs() {
    let dts = [
        1.0 / 60.0,
        1.0 / 120.0,
        0.033_333_3,
        0.011,
        0.05,
        1.0 / 90.0,
        0.025,
    ];

    let run = || {
        let mut seq = sample_three_shot_sequencer()
            .with_shake(CameraShake::new().with_seed(42).with_decay_rate(1.8));
        seq.play();
        seq.add_trauma(0.85);
        let mut trace = Vec::new();
        for i in 0..240 {
            if i == 110 {
                seq.add_trauma(0.5);
            }
            trace.push(seq.step(dts[i % dts.len()]));
        }
        trace
    };

    let first = run();
    let second = run();
    assert_eq!(first, second);
}

#[test]
fn playback_state_machine_and_shot_transitions_cover_timeline_cleanly() {
    let mut seq = sample_three_shot_sequencer();
    assert_eq!(seq.playback(), CinePlayback::Stopped);
    assert!((seq.duration() - 10.0).abs() < 1e-6);
    // Shots inserted out-of-order are sorted chronologically.
    assert_eq!(seq.shots()[0].name, "crane_in");
    assert_eq!(seq.shots()[1].name, "bullet_dolly");
    assert_eq!(seq.shots()[2].name, "rack_orbit");

    // Stepping while Stopped does not move playhead or emit scene_dt / events.
    let idle = seq.step(0.5);
    assert!((idle.scene_dt).abs() < 1e-7);
    assert!(idle.events.is_empty());
    assert_eq!(idle.active_shot, Some(0));

    seq.play();
    assert!(seq.playback().is_playing());

    let out_a = seq.step(1.5);
    assert_eq!(out_a.active_shot, Some(0));
    assert!((out_a.normalized_time - 0.15).abs() < 1e-5);

    // Cross into shot 1 (`bullet_dolly` at t = 3.0..7.0) with 0.14 rad Dutch-tilt roll.
    let out_b = seq.step(2.5);
    assert_eq!(out_b.active_shot, Some(1));
    assert!((seq.time() - 4.0).abs() < 1e-5);
    let unrolled = CinePose::look_at(out_b.camera_pose.position, out_b.camera_pose.target, 0.0);
    assert!((out_b.camera_pose.up.angle_between(unrolled.up) - 0.14).abs() < 1e-4);

    // Pause freezes playhead and scene_dt.
    seq.pause();
    assert!(seq.playback().is_paused());
    let paused = seq.step(1.0);
    assert!(paused.scene_dt.abs() < 1e-7);
    assert!((seq.time() - 4.0).abs() < 1e-5);

    // Resume into shot 2 (`rack_orbit` at t = 7.0..10.0) and verify rack-focus ramp.
    seq.play();
    let out_c_start = seq.step(3.05);
    assert_eq!(out_c_start.active_shot, Some(2));
    let near_focus = out_c_start.focus_distance;

    // Step past the end of a non-looping sequence: clamps to duration and settles to Paused.
    let out_c_end = seq.step(5.0);
    assert_eq!(out_c_end.active_shot, Some(2));
    assert!(out_c_end.focus_distance > near_focus + 4.0);
    assert!((out_c_end.normalized_time - 1.0).abs() < 1e-6);
    assert_eq!(seq.playback(), CinePlayback::Paused { time: 10.0 });
    assert!(!seq.is_animating());
}

#[test]
fn catmull_rom_shot_splines_interpolate_endpoints_and_stay_c1_continuous() {
    let pts = vec![
        Vec3::new(-4.0, 1.0, 5.0),
        Vec3::new(-1.2, 2.8, 3.0),
        Vec3::new(1.8, 1.6, 2.2),
        Vec3::new(4.5, 3.1, 4.4),
    ];
    let spline = CatmullRomCurve3::new(pts.clone());
    let shot = CineShot::new(
        "spline_check",
        0.0,
        4.0,
        spline.clone(),
        CatmullRomCurve3::new(vec![Vec3::ZERO, Vec3::Y]),
    );
    let mut seq = CineSequencer::new().with_shot(shot);
    seq.seek(0.0);
    assert!(seq.evaluate().camera_pose.position.distance(pts[0]) < 1e-5);
    seq.seek(4.0);
    assert!(seq.evaluate().camera_pose.position.distance(pts[3]) < 1e-5);

    // Interior knots (`t = 1/3` and `t = 2/3`) interpolate control points with smooth G1 tangent
    // continuity on Centripetal splines and exact C1 velocity continuity on Uniform splines.
    let uniform_spline =
        CatmullRomCurve3::new(pts.clone()).with_kind(crate::CatmullRomKind::Uniform(0.5));
    for (knot_idx, &expected_pt) in pts.iter().enumerate().take(3).skip(1) {
        let u = knot_idx as f32 / 3.0;
        assert!(spline.point(u).distance(expected_pt) < 1e-5);
        let h = 1e-3_f32;
        let dir_left = (spline.point(u) - spline.point(u - h)).normalize();
        let dir_right = (spline.point(u + h) - spline.point(u)).normalize();
        assert!(
            dir_left.dot(dir_right) > 0.9995,
            "Centripetal Catmull-Rom G1 tangent kink at knot {knot_idx}: left={dir_left:?}, right={dir_right:?}"
        );
        let v_left = (uniform_spline.point(u) - uniform_spline.point(u - h)) / h;
        let v_right = (uniform_spline.point(u + h) - uniform_spline.point(u)) / h;
        let rel_err = (v_right - v_left).length() / v_left.length().max(1.0);
        assert!(
            rel_err < 0.01,
            "Uniform Catmull-Rom C1 velocity jump at knot {knot_idx}: left={v_left:?}, right={v_right:?}"
        );
    }
}

#[test]
fn bullet_time_scene_dt_integration_is_smooth_and_step_size_invariant() {
    let build = || {
        let mut s = sample_three_shot_sequencer();
        s.play();
        s
    };

    // Integrate full 10.0s timeline in one 10.0s step vs 600 fine 60Hz steps vs irregular steps.
    let mut one_shot = build();
    let total_coarse = one_shot.step(10.0).scene_dt;

    let mut fine = build();
    let mut total_fine = 0.0_f32;
    let mut min_step_ratio = f32::INFINITY;
    for _ in 0..600 {
        let dt = 10.0 / 600.0;
        let out = fine.step(dt);
        total_fine += out.scene_dt;
        min_step_ratio = min_step_ratio.min(out.scene_dt / dt);
    }

    // During the bullet-time window (4.5s..6.5s at 0.15x), scene_dt slows down to 15% of wall_dt.
    assert!((min_step_ratio - 0.15).abs() < 1e-4);
    assert!(
        total_fine < 7.5 && total_fine > 6.5,
        "expected bullet-time dilated total ~7.025s, got {total_fine}"
    );
    assert!(
        (total_coarse - total_fine).abs() < 1e-4,
        "analytic smoothstep integration must match across step sizes ({total_coarse} vs {total_fine})"
    );

    // Disabling time dilation restores 1:1 scene_dt == wall_dt.
    let mut bypassed = build();
    bypassed.set_time_dilation_enabled(false);
    assert!((bypassed.step(10.0).scene_dt - 10.0).abs() < 1e-5);
}

#[test]
fn trauma_squared_camera_shake_decays_exponentially_and_settles_to_rest() {
    let decay_rate = 2.0_f32;
    let mut shake = CameraShake::new()
        .with_decay_rate(decay_rate)
        .with_frequency(18.0)
        .with_max_offset(Vec3::splat(0.25))
        .with_max_angles_rad(Vec3::splat(0.08))
        .with_seed(7);

    assert!(!shake.is_active());
    assert_eq!(shake.sample(), CameraShakeSample::ZERO);

    // Verify trauma-squared amplitude scaling at identical phase.
    shake.set_trauma(0.5);
    let half = shake.sample();
    shake.set_trauma(1.0);
    let full = shake.sample();
    assert!(full.is_non_zero());
    assert!(
        (full.local_offset - half.local_offset * 4.0).length() < 1e-5,
        "trauma-squared must scale amplitude by 4x when trauma doubles (0.5 -> 1.0)"
    );
    assert!((full.euler_rad - half.euler_rad * 4.0).length() < 1e-5);

    // Verify exponential decay `trauma(t) = trauma_0 * exp(-decay_rate * t)`.
    for _ in 0..30 {
        shake.step(1.0 / 60.0);
    }
    let expected = (-decay_rate * 0.5).exp();
    assert!(
        (shake.trauma() - expected).abs() < 1e-4,
        "expected trauma {expected}, got {}",
        shake.trauma()
    );

    // Eventually snaps cleanly to zero so `is_active()` / `is_animating()` rests at 0% GPU.
    for _ in 0..400 {
        shake.step(1.0 / 60.0);
    }
    assert!(!shake.is_active());
    assert!(shake.trauma().abs() < f32::EPSILON);
    assert_eq!(shake.sample(), CameraShakeSample::ZERO);
}

#[test]
fn events_fire_once_on_exact_boundaries_pause_resume_and_loop_wraps() {
    let mut seq = sample_three_shot_sequencer();
    seq.play();

    // Land directly on `t = 3.0` (`cut_to_dolly` boundary): must fire `seq_start` (0.0) and
    // `cut_to_dolly` (3.0) once.
    let out1 = seq.step(3.0);
    let names1: Vec<&str> = out1.events.iter().map(|e| e.name.as_str()).collect();
    assert_eq!(names1, vec!["seq_start", "cut_to_dolly"]);

    // Pause and step at `t = 3.0`, then resume: `cut_to_dolly` at `3.0` must NOT double-trigger!
    seq.pause();
    assert!(seq.step(0.25).events.is_empty());
    seq.play();
    let out2 = seq.step(2.0); // 3.0 -> 5.0 (lands right on `slow_mo_apex`)
    let names2: Vec<&str> = out2.events.iter().map(|e| e.name.as_str()).collect();
    assert_eq!(names2, vec!["slow_mo_apex"]);

    let out3 = seq.step(5.0); // 5.0 -> 10.0
    let names3: Vec<&str> = out3.events.iter().map(|e| e.name.as_str()).collect();
    assert_eq!(names3, vec!["cut_to_rack", "seq_finish"]);
    // Further steps at end of non-looping timeline fire nothing.
    assert!(seq.step(1.0).events.is_empty());

    // Verify looping sequence fires each of the 5 cues once per full 10.0s cycle across wraps
    // (`160 * 0.125 == 20.0` exact in IEEE-754 f32 -> 2 exact cycles -> 10 events).
    let mut looping = sample_three_shot_sequencer().with_looping(true);
    looping.play();
    let mut fired = Vec::new();
    for _ in 0..160 {
        fired.extend(looping.step(0.125).events.into_iter().map(|e| e.name));
    }
    assert_eq!(
        fired.len(),
        10,
        "expected 10 events across 2 cycles, got {fired:?}"
    );
    // Advancing into cycle 3 fires `seq_start` once at the start of cycle 3.
    let cycle3_takeoff: Vec<String> = looping
        .step(0.125)
        .events
        .into_iter()
        .map(|e| e.name)
        .collect();
    assert_eq!(cycle3_takeoff, vec!["seq_start"]);
}

#[test]
fn apply_to_camera_rail_and_frustum_line_segments_produce_valid_geometry() {
    let mut seq = sample_three_shot_sequencer();
    seq.seek(5.0);

    let mut cam = PerspectiveCamera::new(1.0, 16.0 / 9.0, 0.2, 4.0);
    seq.apply_to_camera(&mut cam);
    let eval = seq.evaluate();
    assert!(cam.eye.distance(eval.camera_pose.position) < 1e-6);
    assert!(cam.target.distance(eval.camera_pose.target) < 1e-6);
    assert!((cam.projection.vertical_fov_rad().unwrap_or(0.0) - eval.fov_rad).abs() < 1e-6);

    let rail = seq.rail_line_segments(20);
    assert!(!rail.vertices.is_empty());
    assert_eq!(rail.vertices.len() % 2, 0);
    assert!(rail.vertices.iter().all(|v| v.pos.is_finite()));

    let frustum = frustum_line_segments(&cam);
    assert!(!frustum.vertices.is_empty());
    assert_eq!(frustum.vertices.len() % 2, 0);
    assert!(frustum.vertices.iter().all(|v| v.pos.is_finite()));
}
