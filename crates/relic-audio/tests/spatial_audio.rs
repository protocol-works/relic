//! Integration tests for `relic-audio`: determinism, binaural ITD/ILD panning, distance
//! attenuation & Doppler pitch shift, BVH raycast occlusion, and Schroeder/Moorer reverb zones.

use relic_audio::{
    AttenuationModel, AudioClip, AudioListener, AudioSource, AudioWorld, DEFAULT_SAMPLE_RATE,
    MAX_ITD_SECONDS, PlaybackState, ReverbPreset, ReverbZone,
};
use relic_core::glam::Vec3;
use relic_core::{Aabb, BoxGeometry, Geometry, Mesh, Scene, SphereGeometry, StandardMaterial};

fn channel_rms(interleaved: &[f32], channel: usize) -> f32 {
    let frames = interleaved.len() / 2;
    if frames == 0 {
        return 0.0;
    }
    let sum_sq: f64 = interleaved
        .as_chunks::<2>()
        .0
        .iter()
        .map(|lr| {
            let s = f64::from(lr[channel]);
            s * s
        })
        .sum();
    (sum_sq / frames as f64).sqrt() as f32
}

/// First-difference high-pass RMS (`y[n] = x[n] - x[n - 1]`), measuring high-frequency energy.
fn channel_hf_rms(interleaved: &[f32], channel: usize) -> f32 {
    let frames = interleaved.len() / 2;
    if frames < 2 {
        return 0.0;
    }
    let mut prev = interleaved[channel];
    let mut sum_sq = 0.0_f64;
    for lr in interleaved.as_chunks::<2>().0.iter().skip(1) {
        let cur = lr[channel];
        let diff = f64::from(cur - prev);
        sum_sq += diff * diff;
        prev = cur;
    }
    (sum_sq / (frames - 1) as f64).sqrt() as f32
}

fn first_onset_frame(interleaved: &[f32], channel: usize, threshold: f32) -> Option<usize> {
    interleaved
        .as_chunks::<2>()
        .0
        .iter()
        .position(|lr| lr[channel].abs() >= threshold)
}

/// Estimates fundamental frequency in Hz from positive-going zero crossings over `skip..` frames.
fn estimate_zero_crossing_hz(
    interleaved: &[f32],
    channel: usize,
    sample_rate: u32,
    skip: usize,
) -> f32 {
    let samples: Vec<f32> = interleaved
        .as_chunks::<2>()
        .0
        .iter()
        .skip(skip)
        .map(|lr| lr[channel])
        .collect();
    let mut crossings = Vec::new();
    for i in 1..samples.len() {
        let a = samples[i - 1];
        let b = samples[i];
        if a <= 0.0 && b > 0.0 {
            let frac = if (b - a).abs() > 1e-12 {
                (-a / (b - a)).clamp(0.0, 1.0)
            } else {
                0.0
            };
            crossings.push((i - 1) as f64 + f64::from(frac));
        }
    }
    assert!(
        crossings.len() >= 8,
        "expected enough cycles to measure pitch"
    );
    let first = crossings[0];
    let last = *crossings.last().expect("non-empty crossings");
    let cycles = (crossings.len() - 1) as f64;
    (cycles * f64::from(sample_rate) / (last - first)) as f32
}

#[test]
fn determinism_bit_identical_across_runs() {
    let run_simulation = || -> Vec<f32> {
        let mut scene = Scene::new();
        let wall = scene.add(
            Mesh::new(
                BoxGeometry::new(3.5, 3.0, 0.4),
                StandardMaterial::obsidian(),
            )
            .with_xyz(0.0, 1.5, -1.5),
        );

        let mut world = AudioWorld::new();
        world.add_reverb_zone(ReverbZone::box_centered(
            Vec3::new(-2.0, 1.5, 0.0),
            Vec3::new(3.5, 2.5, 3.5),
            ReverbPreset::Cathedral,
        ));
        world.add_reverb_zone(ReverbZone::sphere(
            Vec3::new(2.5, 1.5, 0.0),
            3.2,
            ReverbPreset::Tunnel,
        ));

        let chime = AudioClip::chime_loop(330.0, 0.35, DEFAULT_SAMPLE_RATE);
        let noise = AudioClip::white_noise(0x5150_cafe, 0.4, DEFAULT_SAMPLE_RATE);

        let s1 = world.add_source(
            AudioSource::new(chime)
                .with_xyz(-2.2, 1.4, -3.2)
                .with_looping(true)
                .with_gain(0.85),
        );
        let s2 = world.add_source(
            AudioSource::new(noise)
                .with_xyz(2.0, 1.6, -2.5)
                .with_velocity(Vec3::new(-4.0, 0.0, 2.5))
                .with_looping(true)
                .with_gain(0.55),
        );

        let block_frames = 512;
        let steps = 12;
        let mut all_pcm = Vec::with_capacity(block_frames * 2 * steps);
        let mut block = vec![0.0_f32; block_frames * 2];

        for step in 0..steps {
            let t = step as f32 * (1.0 / 60.0);
            let lx = -1.5 + t * 12.0;
            world.set_listener(
                AudioListener::look_at(Vec3::new(lx, 1.5, 2.2), Vec3::new(0.0, 1.5, -2.0), Vec3::Y)
                    .with_velocity(Vec3::new(12.0, 0.0, 0.0)),
            );
            if let Some(src1) = world.source_mut(s1) {
                src1.position.x = -2.2 + (t * 8.0).sin() * 2.4;
            }
            if let Some(src2) = world.source_mut(s2) {
                src2.position.z = -2.5 + (t * 6.0).cos() * 1.1;
            }
            if let Some(tf) = scene.transform_mut(wall) {
                tf.position.x = t * 2.0 - 0.3;
            }

            world.update_occlusion_from_scene(&scene, 1.0 / 60.0);
            world.mix_stereo(DEFAULT_SAMPLE_RATE, &mut block);
            all_pcm.extend_from_slice(&block);
        }
        all_pcm
    };

    let run_a = run_simulation();
    let run_b = run_simulation();
    assert_eq!(run_a.len(), run_b.len());
    for (idx, (&a, &b)) in run_a.iter().zip(run_b.iter()).enumerate() {
        assert!(a.is_finite(), "non-finite sample at {idx}");
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "PCM mismatch at sample {idx}: {a} vs {b}"
        );
    }
}

#[test]
fn binaural_panning_itd_arrival_and_ild_rms() {
    let sr = DEFAULT_SAMPLE_RATE;
    // Sharp pulse + broadband harmonic burst so both onset timing (ITD) and head-shadow LPF (ILD)
    // are unambiguously exercised.
    let impulse = AudioClip::unit_impulse(256, sr);
    let broadband = AudioClip::white_noise(42, 0.25, sr);

    // 1. Source on listener's LEFT (-X): Left ear must arrive earlier (~0.65 ms) and have higher RMS.
    {
        let mut world = AudioWorld::new();
        world.set_listener(AudioListener::new());
        world.add_source(
            AudioSource::new(impulse.clone())
                .with_xyz(-3.0, 0.0, 0.0)
                .with_attenuation(AttenuationModel::None),
        );
        let mut pcm = vec![0.0_f32; 256 * 2];
        world.mix_stereo(sr, &mut pcm);

        let onset_l = first_onset_frame(&pcm, 0, 0.015).expect("left onset");
        let onset_r = first_onset_frame(&pcm, 1, 0.015).expect("right onset");
        assert!(
            onset_l < onset_r,
            "left source must arrive at left ear before right ear (L={onset_l}, R={onset_r})"
        );
        let expected_itd_frames = (MAX_ITD_SECONDS * sr as f32).round() as usize;
        let measured_itd = onset_r - onset_l;
        assert!(
            (24..=36).contains(&measured_itd),
            "expected ~{expected_itd_frames} ITD frames (~0.65 ms at 48 kHz), got {measured_itd}"
        );

        let mut noise_world = AudioWorld::new();
        noise_world.add_source(
            AudioSource::new(broadband.clone())
                .with_xyz(-3.0, 0.0, 0.0)
                .with_attenuation(AttenuationModel::None),
        );
        let mut noise_pcm = vec![0.0_f32; 4096 * 2];
        noise_world.mix_stereo(sr, &mut noise_pcm);
        let rms_l = channel_rms(&noise_pcm, 0);
        let rms_r = channel_rms(&noise_pcm, 1);
        let hf_ratio_l = channel_hf_rms(&noise_pcm, 0) / rms_l;
        let hf_ratio_r = channel_hf_rms(&noise_pcm, 1) / rms_r;

        assert!(
            rms_l > rms_r * 2.2,
            "left source must produce substantially higher L RMS ({rms_l}) than R ({rms_r})"
        );
        assert!(
            hf_ratio_l > hf_ratio_r * 1.8,
            "head-shadow ILD must low-pass the far right ear (hf_l={hf_ratio_l}, hf_r={hf_ratio_r})"
        );
    }

    // 2. Source on listener's RIGHT (+X): Right ear must arrive earlier and have higher RMS.
    {
        let mut world = AudioWorld::new();
        world.add_source(
            AudioSource::new(impulse)
                .with_xyz(3.0, 0.0, 0.0)
                .with_attenuation(AttenuationModel::None),
        );
        let mut pcm = vec![0.0_f32; 256 * 2];
        world.mix_stereo(sr, &mut pcm);

        let onset_l = first_onset_frame(&pcm, 0, 0.015).expect("left onset");
        let onset_r = first_onset_frame(&pcm, 1, 0.015).expect("right onset");
        assert!(
            onset_r < onset_l,
            "right source must arrive at right ear before left ear (R={onset_r}, L={onset_l})"
        );

        let mut noise_world = AudioWorld::new();
        noise_world.add_source(
            AudioSource::new(broadband.clone())
                .with_xyz(3.0, 0.0, 0.0)
                .with_attenuation(AttenuationModel::None),
        );
        let mut noise_pcm = vec![0.0_f32; 4096 * 2];
        noise_world.mix_stereo(sr, &mut noise_pcm);
        let rms_l = channel_rms(&noise_pcm, 0);
        let rms_r = channel_rms(&noise_pcm, 1);
        assert!(
            rms_r > rms_l * 2.2,
            "right source must produce substantially higher R RMS ({rms_r}) than L ({rms_l})"
        );
    }

    // 3. Dead-ahead center source (-Z): exact L/R symmetry.
    {
        let mut world = AudioWorld::new();
        world.add_source(
            AudioSource::new(broadband)
                .with_xyz(0.0, 0.0, -4.0)
                .with_attenuation(AttenuationModel::None),
        );
        let mut pcm = vec![0.0_f32; 2048 * 2];
        world.mix_stereo(sr, &mut pcm);
        let rms_l = channel_rms(&pcm, 0);
        let rms_r = channel_rms(&pcm, 1);
        assert!((rms_l - rms_r).abs() < 1e-6);
    }
}

#[test]
fn distance_attenuation_and_doppler_pitch_shift() {
    let sr = DEFAULT_SAMPLE_RATE;
    let tone = AudioClip::sine_tone(440.0, 0.5, sr);

    // 1. Distance attenuation curves decrease monotonically with distance (except None).
    for model in [
        AttenuationModel::InverseDistance,
        AttenuationModel::Linear,
        AttenuationModel::Exponential,
    ] {
        let mut rms_at = [0.0_f32; 3];
        for (i, dist) in [1.0_f32, 4.0, 12.0].into_iter().enumerate() {
            let mut world = AudioWorld::new();
            world.add_source(
                AudioSource::new(tone.clone())
                    .with_xyz(0.0, 0.0, -dist)
                    .with_attenuation(model)
                    .with_distance_range(1.0, 20.0)
                    .with_rolloff(1.0),
            );
            let mut pcm = vec![0.0_f32; 2048 * 2];
            world.mix_stereo(sr, &mut pcm);
            rms_at[i] = world.stats().left_rms;
        }
        assert!(
            rms_at[0] > rms_at[1] && rms_at[1] > rms_at[2],
            "{model:?} must attenuate monotonically with distance: {rms_at:?}"
        );
    }

    // AttenuationModel::None keeps amplitude invariant across distance.
    let g_near = AttenuationModel::None.evaluate(1.0, 1.0, 20.0, 1.0);
    let g_far = AttenuationModel::None.evaluate(100.0, 1.0, 20.0, 1.0);
    assert!((g_near - 1.0).abs() < 1e-6 && (g_far - 1.0).abs() < 1e-6);

    // 2. Doppler pitch shift: approaching source shifts frequency UP, receding shifts DOWN.
    let measure_pitch = |source_vel_z: f32, listener_vel_z: f32| -> f32 {
        let mut world = AudioWorld::new();
        world.set_listener(AudioListener::new().with_velocity(Vec3::new(0.0, 0.0, listener_vel_z)));
        world.add_source(
            AudioSource::new(tone.clone())
                .with_xyz(0.0, 0.0, -10.0)
                .with_velocity(Vec3::new(0.0, 0.0, source_vel_z))
                .with_attenuation(AttenuationModel::None)
                .with_looping(true),
        );
        let mut pcm = vec![0.0_f32; 8192 * 2];
        world.mix_stereo(sr, &mut pcm);
        estimate_zero_crossing_hz(&pcm, 0, sr, 256)
    };

    let hz_stationary = measure_pitch(0.0, 0.0);
    // Source at z = -10 moving +Z (+34.3 m/s = Mach 0.1) toward listener at z = 0:
    // f_obs = 440 * 343 / (343 - 34.3) = 488.9 Hz.
    let hz_approaching = measure_pitch(34.3, 0.0);
    // Source at z = -10 moving -Z (-34.3 m/s) away from listener at z = 0:
    // f_obs = 440 * 343 / (343 + 34.3) = 400.0 Hz.
    let hz_receding = measure_pitch(-34.3, 0.0);
    // Co-moving listener and source (+34.3 m/s both) -> zero relative Doppler shift!
    let hz_comoving = measure_pitch(34.3, 34.3);

    assert!(
        (hz_stationary - 440.0).abs() < 1.5,
        "stationary pitch expected ~440 Hz, got {hz_stationary}"
    );
    assert!(
        hz_approaching > hz_stationary * 1.09,
        "approaching source must shift pitch up (got {hz_approaching} vs {hz_stationary})"
    );
    assert!(
        hz_receding < hz_stationary * 0.93,
        "receding source must shift pitch down (got {hz_receding} vs {hz_stationary})"
    );
    assert!(
        (hz_comoving - hz_stationary).abs() < 1.5,
        "co-moving frame must have zero Doppler shift (got {hz_comoving} vs {hz_stationary})"
    );
}

#[test]
fn bvh_raycast_occlusion_attenuates_rms_and_high_frequencies() {
    let sr = DEFAULT_SAMPLE_RATE;
    let rich_clip = AudioClip::harmonic_tone(
        260.0,
        &[
            0.5, 0.4, 0.35, 0.3, 0.28, 0.25, 0.22, 0.2, 0.18, 0.16, 0.15, 0.14,
        ],
        0.5,
        sr,
    );

    let mut scene = Scene::new();
    // Add a visual orb mesh AT the emitter position and tag it as `ignore_node` to verify the
    // emitter's own geometry never self-occludes.
    let emitter_orb = scene.add(
        Mesh::new(SphereGeometry::new(0.45, 24), StandardMaterial::gold()).with_xyz(0.0, 1.5, -4.0),
    );

    let mut world = AudioWorld::new();
    world.set_listener(AudioListener::look_at(
        Vec3::new(0.0, 1.5, 4.0),
        Vec3::new(0.0, 1.5, -4.0),
        Vec3::Y,
    ));
    let src_id = world.add_source(
        AudioSource::new(rich_clip)
            .with_xyz(0.0, 1.5, -4.0)
            .with_looping(true)
            .with_ignore_node(Some(emitter_orb)),
    );

    // 1. Unoccluded baseline (no wall between z = 4 and z = -4).
    world.update_occlusion_from_scene(&scene, 0.2);
    assert!(
        world.source_occlusion(src_id).expect("occ") < 1e-5,
        "emitter's own ignored mesh must not self-occlude"
    );
    let mut open_pcm = vec![0.0_f32; 4096 * 2];
    world.mix_stereo(sr, &mut open_pcm);
    let rms_open = channel_rms(&open_pcm, 0);
    let hf_open = channel_hf_rms(&open_pcm, 0);

    // 2. Insert a high-triangle custom obstacle mesh (>= 24 triangles so Relic's SAH `Bvh` builds
    //    and accelerates the raycast!) directly between listener and emitter at z = 0.
    let dense_wall_data = relic_core::sphere_mesh(2.2, 24, 16);
    assert!(dense_wall_data.indices.len() / 3 > 100);
    let wall_node = scene.add(
        Mesh::new(
            Geometry::custom(dense_wall_data),
            StandardMaterial::obsidian(),
        )
        .with_xyz(0.0, 1.5, 0.0),
    );

    // Step occlusion across 12 frames (200 ms) verifying smooth, monotonic convergence.
    let mut prev_occ = 0.0_f32;
    for _ in 0..12 {
        world.update_occlusion_from_scene(&scene, 1.0 / 60.0);
        let cur_occ = world.source_occlusion(src_id).expect("occ");
        assert!(cur_occ >= prev_occ, "occlusion must ramp smoothly upward");
        prev_occ = cur_occ;
        let mut step_buf = vec![0.0_f32; 512 * 2];
        world.mix_stereo(sr, &mut step_buf);
    }
    assert!(
        prev_occ > 0.80,
        "expected converged occlusion > 0.80, got {prev_occ}"
    );
    let ray_info = world.source_occlusion_ray(src_id).expect("ray info");
    assert!(ray_info.hit_point.is_some());
    assert!(ray_info.cutoff_hz < 900.0);

    let mut occ_pcm = vec![0.0_f32; 4096 * 2];
    world.mix_stereo(sr, &mut occ_pcm);
    let rms_occluded = channel_rms(&occ_pcm, 0);
    let hf_occluded = channel_hf_rms(&occ_pcm, 0);

    assert!(
        rms_occluded < rms_open * 0.48,
        "wall occlusion must reduce broadband RMS (open={rms_open}, occluded={rms_occluded})"
    );
    let hf_share_open = hf_open / rms_open;
    let hf_share_occ = hf_occluded / rms_occluded;
    assert!(
        hf_share_occ < hf_share_open * 0.42,
        "wall low-pass must attenuate high frequencies disproportionately (open={hf_share_open}, occ={hf_share_occ})"
    );

    // 3. Hide the wall and confirm line-of-sight occlusion smoothly clears.
    assert!(scene.set_visible(wall_node, false));
    for _ in 0..16 {
        world.update_occlusion_from_scene(&scene, 1.0 / 60.0);
    }
    assert!(world.source_occlusion(src_id).expect("occ") < 0.02);
}

#[test]
fn occlusion_traced_elsewhere_sounds_exactly_like_occlusion_traced_in_the_world() {
    let sr = DEFAULT_SAMPLE_RATE;
    let (ear, at) = (Vec3::new(0.0, 1.5, 4.0), Vec3::new(0.0, 1.5, -4.0));
    let mut scene = Scene::new();
    scene.add(Mesh::new(
        BoxGeometry::new(6.0, 4.0, 0.2),
        StandardMaterial::obsidian(),
    ));

    let mut inside = AudioWorld::new();
    inside.set_listener(AudioListener::look_at(ear, at, Vec3::Y));
    let source = AudioSource::new(AudioClip::sine_tone(440.0, 0.5, sr))
        .with_position(at)
        .with_looping(true);
    let id = inside.add_source(source);
    let mut outside = inside.clone();

    let (mut a, mut b) = (vec![0.0_f32; 1600], vec![0.0_f32; 1600]);
    for _ in 0..12 {
        inside.update_occlusion_from_scene(&scene, 1.0 / 60.0);
        let traced = AudioWorld::trace_occlusion(&scene, ear, at);
        assert!(outside.set_source_occlusion(id, traced, 1.0 / 60.0));
        inside.mix_stereo(sr, &mut a);
        outside.mix_stereo(sr, &mut b);
        assert_eq!(a, b);
    }
    assert!(outside.source_occlusion(id).expect("occ") > 0.8);

    // What is not a number and what is gone change nothing.
    let before = outside.source_occlusion(id);
    assert!(!outside.set_source_occlusion(id, f32::NAN, 0.1));
    assert_eq!(outside.source_occlusion(id), before);
    assert!(outside.remove_source(id));
    assert!(!outside.set_source_occlusion(id, 1.0, 0.1));
}

#[test]
fn cathedral_reverb_zone_produces_decaying_stereo_tail() {
    let sr = DEFAULT_SAMPLE_RATE;
    // Short 40 ms burst inside a 0.05 s non-looping clip.
    let burst = AudioClip::tone_burst(520.0, 0.04, 0.05, sr);

    let run_with_reverb = |enable_zone: bool| -> Vec<f32> {
        let mut world = AudioWorld::new();
        world.set_listener(AudioListener::new());
        if enable_zone {
            world.add_reverb_zone(ReverbZone::aabb(
                Aabb::from_center_half(Vec3::ZERO, Vec3::splat(12.0)),
                ReverbPreset::Cathedral,
            ));
        }
        let sid = world.add_source(
            AudioSource::new(burst.clone())
                .with_xyz(0.0, 0.0, -2.0)
                .with_looping(false),
        );

        // Mix 1.25 seconds (60_000 stereo frames) in 1024-frame blocks.
        let total_frames = 60_000;
        let mut out = vec![0.0_f32; total_frames * 2];
        for chunk in out.chunks_mut(1024 * 2) {
            world.mix_stereo(sr, chunk);
        }
        assert_eq!(
            world.source(sid).expect("src").state,
            PlaybackState::Stopped
        );
        out
    };

    let dry_out = run_with_reverb(false);
    let wet_out = run_with_reverb(true);

    // Dry pulse (0.05 s = 2_400 frames) + 256-frame ITD drain is completely silent by frame 4_000.
    let dry_tail = &dry_out[4_000 * 2..20_000 * 2];
    assert!(
        channel_rms(dry_tail, 0) < 1e-7 && channel_rms(dry_tail, 1) < 1e-7,
        "dry world must be completely silent after pulse ends"
    );

    // Cathedral reverb tail windows after dry pulse ends:
    // Window 1: 0.10 s .. 0.35 s (frames 4_800 .. 16_800)
    // Window 2: 0.45 s .. 0.70 s (frames 21_600 .. 33_600)
    // Window 3: 0.85 s .. 1.15 s (frames 40_800 .. 55_200)
    let w1 = &wet_out[4_800 * 2..16_800 * 2];
    let w2 = &wet_out[21_600 * 2..33_600 * 2];
    let w3 = &wet_out[40_800 * 2..55_200 * 2];

    let rms_w1_l = channel_rms(w1, 0);
    let rms_w1_r = channel_rms(w1, 1);
    let rms_w2 = 0.5 * (channel_rms(w2, 0) + channel_rms(w2, 1));
    let rms_w3 = 0.5 * (channel_rms(w3, 0) + channel_rms(w3, 1));

    assert!(
        rms_w1_l > 2e-3 && rms_w1_r > 2e-3,
        "Cathedral tail must have audible energy after dry pulse ends (L={rms_w1_l}, R={rms_w1_r})"
    );
    // True stereo decorrelation: centered source still produces decorrelated L != R reverb tail!
    let stereo_diff_rms: f32 = {
        let frames = w1.len() / 2;
        let s: f64 = w1
            .as_chunks::<2>()
            .0
            .iter()
            .map(|lr| {
                let d = f64::from(lr[0] - lr[1]);
                d * d
            })
            .sum();
        (s / frames as f64).sqrt() as f32
    };
    assert!(
        stereo_diff_rms > rms_w1_l * 0.25,
        "Cathedral stereo comb spread must decorrelate L and R tails (diff={stereo_diff_rms})"
    );

    let rms_w1 = 0.5 * (rms_w1_l + rms_w1_r);
    assert!(
        rms_w1 > rms_w2 && rms_w2 > rms_w3 && rms_w3 > 1e-5,
        "Cathedral reverb tail must decay smoothly over time: w1={rms_w1}, w2={rms_w2}, w3={rms_w3}"
    );
}
