//! GPU tests for temporal anti-aliasing ([`TaaConfig`]): free while off, closer to a
//! supersampled reference than no anti-aliasing or SMAA once converged, keeping sub-pixel detail
//! and highlight energy at rest, no trails behind motion, and resting once the jitter sequence
//! has been accumulated, until something changes.
//!
//! Skips (passes) when no GPU adapter is available, e.g. on CI runners or in sandboxes.

use relic_core::glam::{Mat4, Quat, Vec3};
use relic_core::{BoxGeometry, InstancedMesh, Mesh, NodeId, Scene, StandardMaterial};
use relic_render::{
    CpuFrameTimings, PostProcessConfig, RenderStats, SmaaConfig, TaaConfig, ViewportPool,
};

mod taa_support;

use taa_support::*;

/// `stats` without its wall-clock times, which no two frames share.
fn untimed(mut stats: RenderStats) -> RenderStats {
    stats.cpu = CpuFrameTimings {
        opaque_bundle_hit: stats.cpu.opaque_bundle_hit,
        compiled_pipelines: stats.cpu.compiled_pipelines,
        ..CpuFrameTimings::default()
    };
    stats
}

#[test]
fn taa_off_allocates_nothing_and_leaves_frames_unchanged() {
    let Some(gpu) = gpu() else { return };
    let scene = wires();
    let cam = camera();
    let config = PostProcessConfig::new();

    let mut fresh = Rig::new(&gpu, W, H, 4);
    let expected = fresh.render(&scene, &cam, config);
    assert!(!fresh.composer.has_taa_attachments());
    assert!(
        !fresh.composer.has_lazy_stage_pipelines(),
        "TAA off compiles nothing"
    );
    assert_eq!(
        fresh.composer.taa_jittered_camera(&cam),
        cam,
        "no jitter while off"
    );
    assert!(!fresh.composer.taa_settling());

    // A composer that ran TAA and turned it off again returns to the same frame and footprint.
    let mut toggled = Rig::new(&gpu, W, H, 4);
    for _ in 0..3 {
        toggled.render(&scene, &cam, config.with_taa(TaaConfig::new()));
    }
    assert!(toggled.composer.has_taa_attachments());
    let after = toggled.render(&scene, &cam, config);
    assert!(!toggled.composer.has_taa_attachments());
    assert_eq!(
        toggled.composer.estimated_post_attachment_bytes(),
        fresh.composer.estimated_post_attachment_bytes()
    );
    // Same work per frame, once `fresh` has drawn as many frames and replays its bundles too.
    for _ in 0..3 {
        fresh.render(&scene, &cam, config);
    }
    assert_eq!(
        untimed(toggled.renderer.stats()),
        untimed(fresh.renderer.stats())
    );
    assert_eq!(
        after.max_error(&expected),
        0.0,
        "TAA off must not change a pixel"
    );
}

#[test]
fn converged_taa_is_closer_to_a_supersampled_reference_than_no_aa_and_smaa() {
    let Some(gpu) = gpu() else { return };
    let scene = wires();
    let cam = camera();
    let reference = Rig::new(&gpu, W * SS, H * SS, 1)
        .render(&scene, &cam, bare())
        .downsample(SS);

    let mut rig = Rig::new(&gpu, W, H, 1);
    let aliased = rig.render(&scene, &cam, bare());
    let smaa = rig.render(&scene, &cam, bare().with_smaa(SmaaConfig::new()));
    let (converged, frames) = rig.converge(&scene, &cam, taa());
    assert_eq!(
        frames,
        TaaConfig::new().samples,
        "one pass through the sequence"
    );

    let (e_none, e_smaa, e_taa) = (
        aliased.error(&reference),
        smaa.error(&reference),
        converged.error(&reference),
    );
    eprintln!(
        "mean error vs {SS}x{SS} supersampled: none {e_none:.5}, smaa {e_smaa:.5}, taa {e_taa:.5}"
    );
    assert!(e_taa < 0.6 * e_none, "TAA {e_taa} vs no AA {e_none}");
    assert!(e_taa <= e_smaa, "TAA {e_taa} vs SMAA {e_smaa}");
}

#[test]
fn taa_converges_then_rests_through_redraws_until_the_content_changes() {
    let Some(gpu) = gpu() else { return };
    let mut scene = wires();
    let cam = camera();
    let config = taa().with_taa(TaaConfig::new().with_samples(8));
    let mut rig = Rig::new(&gpu, W, H, 4);
    for frame in 1..8 {
        rig.render(&scene, &cam, config);
        assert!(rig.composer.taa_settling(), "frame {frame}: accumulating");
    }
    let converged = rig.render(&scene, &cam, config);
    assert!(!rig.composer.taa_settling(), "settled after one pass of 8");

    // An unrelated redraw blends one more sample into the history and stays at rest.
    let redraw = rig.render(&scene, &cam, config);
    assert!(
        !rig.composer.taa_settling(),
        "a redraw with nothing changed stays converged"
    );
    let shift = redraw.max_error(&converged);
    assert_eq!(shift, 0.0, "a redraw holds the converged image");

    // A content change reopens accumulation: one frame to see that it stopped, then a fresh
    // pass through the sequence.
    scene.directional_light.intensity *= 2.0;
    rig.render(&scene, &cam, config);
    assert!(
        rig.composer.taa_settling(),
        "a light edit reopens accumulation"
    );
    let (_, frames) = rig.converge(&scene, &cam, config);
    assert_eq!(frames, 1 + 8, "one quiet frame, then one more pass");
    scene.directional_light.intensity /= 2.0;

    // Same inputs, same pixels: a second composer replays the identical sequence.
    let (twin, _) = Rig::new(&gpu, W, H, 4).converge(&scene, &cam, config);
    assert_eq!(twin.max_error(&converged), 0.0, "deterministic");

    // A camera cut drops the history and starts over.
    let cut = cam.look_at(Vec3::new(3.0, 0.0, -3.0), Vec3::ZERO);
    rig.render(&scene, &cut, config);
    assert!(rig.composer.taa_settling());
}

/// Luma of pixels at least `margin` pixels away from anything bright in `reference`.
fn background_luma(frame: &Frame, reference: &Frame, margin: i32) -> f32 {
    let (w, h) = (
        reference.width as i32,
        reference.rgb.len() as i32 / reference.width as i32,
    );
    let mut worst: f32 = 0.0;
    for y in 0..h {
        for x in 0..w {
            let near_bright = (-margin..=margin).any(|dy| {
                (-margin..=margin).any(|dx| {
                    let (sx, sy) = ((x + dx).clamp(0, w - 1), (y + dy).clamp(0, h - 1));
                    reference.luma(sx as u32, sy as u32) > 0.02
                })
            });
            if !near_bright {
                worst = worst.max(frame.luma(x as u32, y as u32));
            }
        }
    }
    worst
}

/// A comb of bright bars two pixels wide with two-pixel gaps, under one movable group: detail
/// inside the object that only its own motion, not the camera's, reprojects correctly.
fn comb() -> (Scene, NodeId) {
    let mut scene = Scene::new().with_background(0x000000);
    let group = scene.add_group("comb", Default::default());
    for i in 0..8 {
        scene.add_mesh_to(
            group,
            Mesh::new(
                BoxGeometry::new(0.045, 0.8, 0.1),
                StandardMaterial::emissive_hex(0xffffff, 0.3),
            )
            .with_xyz(-0.315 + i as f32 * 0.09, 0.0, 0.0),
        );
    }
    (scene, group)
}

#[test]
fn a_panning_camera_leaves_no_ghost_trail() {
    let Some(gpu) = gpu() else { return };
    let (scene, _) = comb();
    let mut rig = Rig::new(&gpu, W, H, 1);
    let mut last = None;
    let mut cam = camera();
    for i in 0..24 {
        let x = -1.5 + i as f32 * 0.12;
        cam = camera().look_at(Vec3::new(x, 0.0, 4.0), Vec3::new(x, 0.0, 0.0));
        last = Some(rig.render(&scene, &cam, taa()));
        assert!(
            rig.composer.taa_settling(),
            "moving camera keeps accumulating"
        );
    }
    let Some(last) = last else { return };
    let reference = Rig::new(&gpu, W, H, 1).render(&scene, &cam, bare());
    let trail = background_luma(&last, &reference, 3);
    assert!(trail < 0.06, "ghost trail luma {trail}");
}

#[test]
fn a_moving_object_keeps_accumulation_open_leaves_no_trail_and_then_rests() {
    let Some(gpu) = gpu() else { return };
    let (mut scene, node) = comb();
    let cam = camera();
    let config = taa().with_taa(TaaConfig::new().with_samples(8));
    let mut rig = Rig::new(&gpu, W, H, 4);
    let mut last = None;
    for i in 0..30 {
        if let Some(transform) = scene.transform_mut(node) {
            transform.position = Vec3::new(-1.2 + i as f32 * 0.07, 0.0, 0.0);
            transform.rotation = Quat::from_rotation_z(i as f32 * 0.01);
        }
        last = Some(rig.render(&scene, &cam, config));
        assert!(
            rig.composer.taa_settling(),
            "frame {i}: motion keeps accumulating"
        );
    }
    let Some(last) = last else { return };
    let reference = Rig::new(&gpu, W, H, 4).render(&scene, &cam, bare());
    let trail = background_luma(&last, &reference, 3);
    assert!(trail < 0.06, "ghost trail luma {trail}");
    // The comb's own motion reprojects its bars onto themselves: reprojecting by the camera
    // alone smears them into the gaps (about 0.015 here).
    let error = last.error(&reference);
    assert!(error < 0.009, "moving comb error {error}");

    // Its shadow and what it uncovered are not reprojected: once it stops, one quiet frame,
    // then a fresh pass.
    for _ in 0..8 {
        rig.render(&scene, &cam, config);
    }
    assert!(rig.composer.taa_settling(), "a fresh pass after the motion");
    rig.render(&scene, &cam, config);
    assert!(
        !rig.composer.taa_settling(),
        "rests once the object stopped"
    );
}

#[test]
fn an_object_that_stops_fades_into_the_fresh_pass_without_a_raw_frame() {
    let Some(gpu) = gpu() else { return };
    let (mut scene, node) = comb();
    let cam = camera();
    let config = taa().with_taa(TaaConfig::new().with_samples(8));
    let place = |scene: &mut Scene, i: u32| {
        if let Some(transform) = scene.transform_mut(node) {
            transform.position = Vec3::new(-0.6 + i as f32 * 0.07, 0.0, 0.0);
            transform.rotation = Quat::from_rotation_z(0.3 + i as f32 * 0.01);
        }
    };
    // The image it ends on: a fresh pass with the comb where it stops.
    place(&mut scene, 3);
    let (fresh, _) = Rig::new(&gpu, W, H, 1).converge(&scene, &cam, config);
    let raw = Rig::new(&gpu, W, H, 1).render(&scene, &cam, config);
    place(&mut scene, 0);
    let mut rig = Rig::new(&gpu, W, H, 1);
    rig.converge(&scene, &cam, config);
    let mut moving = 0.0;
    for i in 1..=3 {
        place(&mut scene, i);
        moving = rig.render(&scene, &cam, config).error(&fresh);
    }
    let mut errors = Vec::new();
    while rig.composer.taa_settling() {
        assert!(errors.len() < 40, "never rested");
        errors.push(rig.render(&scene, &cam, config).error(&fresh));
    }
    let at_rest = rig.render(&scene, &cam, config);
    eprintln!(
        "raw {:.4}, last moving {moving:.4}, after the stop {errors:.4?}",
        raw.error(&fresh)
    );
    let bound = moving * 1.1 + 0.0005;
    assert!(
        raw.error(&fresh) > bound,
        "the bound would catch a raw frame: {} against {bound}",
        raw.error(&fresh)
    );
    let worst = errors.iter().copied().fold(0.0, f32::max);
    assert!(
        worst <= bound,
        "after the stop {worst} against {moving} while moving"
    );
    let (mean, max) = (at_rest.error(&fresh), at_rest.max_error(&fresh));
    assert!(mean < 0.001 && max < 0.02, "at rest {mean} / {max}");
}

/// The comb moved over three frames and stopped, under `rig`, rendered up to and including the
/// first frame of the fading restart; returns that frame and the bound on a frame-to-frame
/// change of the stop test (its last moving frame's error plus margin).
fn stop_into_a_fade(
    rig: &mut Rig<'_>,
    scene: &mut Scene,
    node: NodeId,
    cam: &relic_core::Camera,
    config: PostProcessConfig,
) -> (Frame, f32) {
    let place = |scene: &mut Scene, i: u32| {
        if let Some(transform) = scene.transform_mut(node) {
            transform.position = Vec3::new(-0.6 + i as f32 * 0.07, 0.0, 0.0);
            transform.rotation = Quat::from_rotation_z(0.3 + i as f32 * 0.01);
        }
    };
    place(scene, 3);
    let (fresh, _) = Rig::new(rig.gpu, W, H, 1).converge(scene, cam, config);
    place(scene, 0);
    rig.converge(scene, cam, config);
    let mut moving = 0.0;
    for i in 1..=3 {
        place(scene, i);
        moving = rig.render(scene, cam, config).error(&fresh);
    }
    // The quiet frame that ends the change, then the fade's first, youngest frame.
    rig.render(scene, cam, config);
    let first = rig.render(scene, cam, config);
    assert!(rig.composer.taa_settling(), "fading");
    (first, moving * 1.1 + 0.0005)
}

#[test]
fn a_change_during_a_fade_continues_from_the_image_shown() {
    let Some(gpu) = gpu() else { return };
    let config = taa().with_taa(TaaConfig::new().with_samples(8));
    let cam = camera();
    let nudged = cam.look_at(cam.eye + Vec3::new(0.002, 0.0, 0.0), cam.target);
    type Edit<'a> = &'a dyn Fn(&mut Scene) -> relic_core::Camera;
    let edits: [(&str, Edit<'_>); 2] = [
        ("content edit", &|scene| {
            scene.time += 0.5;
            cam
        }),
        ("camera nudge", &|_| nudged),
    ];
    let mut jumps = Vec::new();
    for (name, edit) in edits {
        let (mut scene, node) = comb();
        let mut rig = Rig::new(&gpu, W, H, 1);
        let (shown, bound) = stop_into_a_fade(&mut rig, &mut scene, node, &cam, config);
        let camera = edit(&mut scene);
        let next = rig.render(&scene, &camera, config);
        let jump = next.error(&shown);
        eprintln!("{name}: jump {jump:.4}, bound {bound:.4}");
        jumps.push((name, jump, bound));
    }
    for (name, jump, bound) in jumps {
        assert!(jump <= bound, "{name}: jumped {jump} from the image shown");
    }
}

#[test]
fn the_fade_backdrop_is_allocated_by_the_first_restart_only_and_freed_with_taa() {
    let Some(gpu) = gpu() else { return };
    let config = taa().with_taa(TaaConfig::new().with_samples(8));
    let cam = camera();
    let (mut scene, node) = comb();
    let mut rig = Rig::new(&gpu, W, H, 1);
    rig.converge(&scene, &cam, config);
    rig.render(&scene, &cam, config);
    let still = rig.composer.estimated_post_attachment_bytes();
    assert!(still > 0);
    stop_into_a_fade(&mut rig, &mut scene, node, &cam, config);
    let fading = rig.composer.estimated_post_attachment_bytes();
    assert_eq!(
        fading - still,
        u64::from(W * H) * 8,
        "a restart adds one Rgba16Float backdrop"
    );
    rig.converge(&scene, &cam, config);
    assert_eq!(
        rig.composer.estimated_post_attachment_bytes(),
        fading,
        "kept"
    );
    rig.render(&scene, &cam, bare());
    assert_eq!(
        rig.composer.estimated_post_attachment_bytes(),
        0,
        "TAA off frees it"
    );
    assert!(!rig.composer.has_taa_attachments());
}

#[test]
fn reactive_draws_are_not_invoked_and_change_nothing_while_taa_is_off() {
    let Some(gpu) = gpu() else { return };
    let scene = wires();
    let cam = camera();
    let mut plain = Rig::new(&gpu, W, H, 1);
    let reference = plain.render(&scene, &cam, bare());
    let mut rig = Rig::new(&gpu, W, H, 1);
    rig.composer.set_config(bare());
    let mut encoder = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    let mut invoked = false;
    rig.renderer.encode_with_composer_and_reactive_draws(
        &mut rig.composer,
        &gpu.device,
        &gpu.queue,
        &mut encoder,
        &scene,
        &cam,
        &rig.output,
        |_, _| {},
        |_, _| {
            invoked = true;
            true
        },
    );
    gpu.queue.submit([encoder.finish()]);
    let rgba = rig
        .output
        .read_rgba(&gpu.device, &gpu.queue)
        .expect("readback");
    let frame = Frame::from_rgba(W, &rgba);
    assert!(!invoked, "no mask pass while TAA is off");
    assert!(!rig.composer.has_taa_attachments(), "no mask target");
    assert_eq!(rig.composer.estimated_post_attachment_bytes(), 0);
    assert_eq!(frame.max_error(&reference), 0.0, "pixel-identical");
}

#[test]
fn a_viewport_slot_settles_before_a_single_frame_capture() {
    let Some(gpu) = gpu() else { return };
    let scene = wires();
    let cam = camera();
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let mut pool = ViewportPool::new();

    // Without TAA there is nothing to settle.
    pool.set_default_post_processing(Some(bare()));
    let frames = pool.settle_slot_taa(1, &gpu.device, &gpu.queue, &scene, &cam, (W, H), format);
    assert_eq!(frames, 0);
    assert!(!pool.slot_taa_settling(1));

    pool.set_slot_post_processing(1, Some(taa().with_taa(TaaConfig::new().with_samples(8))));
    let frames = pool.settle_slot_taa(1, &gpu.device, &gpu.queue, &scene, &cam, (W, H), format);
    assert_eq!(frames, 8, "one pass through the sequence");
    assert!(
        !pool.slot_taa_settling(1),
        "converged, so the host may rest"
    );
    let frames = pool.settle_slot_taa(1, &gpu.device, &gpu.queue, &scene, &cam, (W, H), format);
    assert_eq!(frames, 0, "an already converged slot draws nothing more");

    // A reset drops the history: the next capture accumulates a full pass again.
    pool.reset_slot_taa_history(1);
    assert!(pool.slot_taa_settling(1));
    let frames = pool.settle_slot_taa(1, &gpu.device, &gpu.queue, &scene, &cam, (W, H), format);
    assert_eq!(frames, 8, "a reset starts a fresh pass");
}

/// A wire about two thirds of a pixel wide and glints about a pixel across, both brighter than
/// display white, on black. Exposure brings them back into display range without clipping, so
/// the displayed mean is proportional to the HDR mean TAA accumulates.
fn glints() -> (Scene, PostProcessConfig) {
    let mut scene = Scene::new().with_background(0x000000);
    scene.add_mesh(
        Mesh::new(
            BoxGeometry::new(0.015, 2.4, 0.02),
            StandardMaterial::emissive_hex(0xffffff, 2.0),
        )
        .with_xyz(-0.7, 0.0, 0.0)
        .with_rotation(Quat::from_rotation_z(0.11)),
    );
    for i in 0..5 {
        scene.add_mesh(
            Mesh::new(
                BoxGeometry::new(0.02, 0.02, 0.02),
                StandardMaterial::emissive_hex(0xffffff, 8.0),
            )
            .with_xyz(0.2 + i as f32 * 0.3, -0.6 + i as f32 * 0.31, 0.0),
        );
    }
    (scene, bare().with_exposure(0.1))
}

#[test]
fn still_taa_keeps_sub_pixel_wires_and_hdr_highlights() {
    let Some(gpu) = gpu() else { return };
    let (scene, config) = glints();
    let cam = camera();
    let reference = Rig::new(&gpu, W * SS, H * SS, 1)
        .render(&scene, &cam, config)
        .downsample(SS);
    let mut rig = Rig::new(&gpu, W, H, 1);
    let aliased = rig.render(&scene, &cam, config);
    let (converged, _) = rig.converge(&scene, &cam, config.with_taa(TaaConfig::new()));
    let kept = converged.energy() / reference.energy();
    let (e_none, e_taa) = (aliased.error(&reference), converged.error(&reference));
    eprintln!("glints: energy kept {kept:.3}, error none {e_none:.5}, taa {e_taa:.5}");
    // The still clip keeps about 0.93 of the energy at a fifth of the aliased error. Clipping as
    // tightly as under motion, with firefly weights, keeps under half the energy of detail that
    // lands in a different pixel every jittered frame, at over 0.8 of the aliased error.
    assert!(kept > 0.8, "TAA kept {kept} of the highlights' energy");
    assert!(e_taa < 0.4 * e_none, "TAA {e_taa} vs no AA {e_none}");
}

#[test]
fn moving_instances_under_a_still_camera_keep_accumulating_without_a_trail() {
    let Some(gpu) = gpu() else { return };
    let mut scene = Scene::new().with_background(0x000000);
    let bars = scene.add_instanced_mesh(InstancedMesh::new(
        BoxGeometry::new(0.045, 0.8, 0.1),
        StandardMaterial::emissive_hex(0xffffff, 0.3),
        8,
    ));
    let place = |scene: &mut Scene, x: f32| {
        if let Some(mesh) = scene.instanced_mesh_mut(bars) {
            for i in 0..8 {
                let at = Vec3::new(x - 0.315 + i as f32 * 0.09, 0.0, 0.0);
                mesh.set_matrix_at(i, Mat4::from_translation(at));
            }
        }
    };
    let cam = camera();
    let config = taa().with_taa(TaaConfig::new().with_samples(8));
    let mut rig = Rig::new(&gpu, W, H, 4);
    place(&mut scene, 0.0);
    rig.converge(&scene, &cam, config);
    let mut last = None;
    for i in 1..=20 {
        place(&mut scene, i as f32 * 0.05);
        last = Some(rig.render(&scene, &cam, config));
        assert!(
            rig.composer.taa_settling(),
            "frame {i}: an instance update keeps accumulating"
        );
    }
    let Some(last) = last else { return };
    let reference = Rig::new(&gpu, W, H, 4).render(&scene, &cam, bare());
    let trail = background_luma(&last, &reference, 3);
    let error = last.error(&reference);
    eprintln!("moving instances: trail {trail:.4}, error {error:.5}");
    assert!(trail < 0.06, "ghost trail luma {trail}");
    // Clipped as at rest, the history drags the bars (about 0.0145 here).
    assert!(error < 0.0135, "moving instances error {error}");
    let (_, frames) = rig.converge(&scene, &cam, config);
    assert!(frames <= 9, "rests once the instances stopped");
}
