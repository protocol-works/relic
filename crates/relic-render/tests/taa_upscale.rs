//! GPU tests for temporal upscaling ([`TaaConfig::upscale`]): at half the output resolution the
//! converged image is far closer to a supersampled reference than a half-resolution frame
//! stretched up, and close to native TAA; thin cables and an alpha-cut fence reconstruct;
//! textures keep their full-resolution sharpness; a panning camera leaves no trail; with
//! upscaling off nothing changes; and history, settling and rest work as without upscaling.
//!
//! Skips (passes) when no GPU adapter is available, e.g. on CI runners or in sandboxes.

use relic_core::glam::{Quat, Vec3};
use relic_core::{
    AmbientLight, BoxGeometry, CylinderGeometry, DirectionalLight, Mesh, PlaneGeometry, Scene,
    StandardMaterial, Texture2D,
};
use relic_render::{
    GpuContext, OffscreenTarget, PostProcessConfig, TaaConfig, TargetFormats, ViewportPool,
};

mod taa_support;

use taa_support::*;

fn upscaled() -> PostProcessConfig {
    bare().with_taa(TaaConfig::new().with_upscaling(true))
}

/// A rig whose composer renders the scene at `scale` of its `W × H` output.
fn scaled_rig(gpu: &GpuContext, scale: f32) -> Rig<'_> {
    let mut rig = Rig::new(gpu, W, H, 1);
    rig.composer.set_render_scale(scale);
    rig
}

/// Mean errors against the `SS × SS` supersampled reference of: native TAA at the output
/// resolution, TAA at half resolution stretched bilinearly, no anti-aliasing at half
/// resolution stretched, and TAA upscaling from half resolution; and the frames the upscaling
/// took to converge.
struct Errors {
    native: f32,
    stretched_taa: f32,
    stretched_plain: f32,
    upscaled: f32,
    frames: u32,
}

fn errors(gpu: &GpuContext, scene: &Scene) -> Errors {
    let cam = camera();
    let reference = Rig::new(gpu, W * SS, H * SS, 1)
        .render(scene, &cam, bare())
        .downsample(SS);
    let (native, _) = Rig::new(gpu, W, H, 1).converge(scene, &cam, taa());
    let mut half = Rig::new(gpu, W / 2, H / 2, 1);
    let stretched_plain = half.render(scene, &cam, bare()).bilinear_up(2);
    let (stretched_taa, _) = half.converge(scene, &cam, taa());
    let (upscaled, frames) = scaled_rig(gpu, 0.5).converge(scene, &cam, upscaled());
    Errors {
        native: native.error(&reference),
        stretched_taa: stretched_taa.bilinear_up(2).error(&reference),
        stretched_plain: stretched_plain.error(&reference),
        upscaled: upscaled.error(&reference),
        frames,
    }
}

#[test]
fn half_resolution_upscaling_nears_native_taa_and_beats_a_bilinear_stretch() {
    let Some(gpu) = gpu() else { return };
    let e = errors(&gpu, &wires());
    eprintln!(
        "wires vs {SS}x{SS} supersampled: native TAA {:.5}, 50% stretched {:.5} (TAA) / {:.5} \
         (no AA), 50% upscaled {:.5} in {} frames",
        e.native, e.stretched_taa, e.stretched_plain, e.upscaled, e.frames
    );
    // A quarter of the pixels, so each output pixel needs four times the samples.
    assert_eq!(e.frames, 64, "a 64-sample sequence at half resolution");
    assert!(
        e.upscaled < 0.25 * e.stretched_taa,
        "upscaled {} vs stretched {}",
        e.upscaled,
        e.stretched_taa
    );
    assert!(
        e.upscaled < 1.5 * e.native,
        "upscaled {} vs native {}",
        e.upscaled,
        e.native
    );
}

/// What makes the Fine Detail scene alias, glowing on black so displayed means compare: cables
/// a third to two thirds of an output pixel across and an alpha-cut chain-link fence whose
/// wire is about half an output pixel wide.
fn fine_detail() -> Scene {
    let mut scene = Scene::new().with_background(0x000000);
    let glow = StandardMaterial::emissive_hex(0xffffff, 0.3);
    for i in 0..6 {
        let tilt = std::f32::consts::FRAC_PI_2 + 0.03 + 0.02 * i as f32;
        scene.add_mesh(
            Mesh::new(
                CylinderGeometry::uniform(0.008 - i as f32 * 0.001, 4.0, 8),
                glow,
            )
            .with_xyz(0.0, 0.9 - i as f32 * 0.12, 0.0)
            .with_rotation(Quat::from_rotation_z(tilt)),
        );
    }
    let n = 32_u32;
    let mut rgba = Vec::with_capacity((n * n * 4) as usize);
    for y in 0..n {
        for x in 0..n {
            let (u, v, size) = (x as f32 + 0.5, y as f32 + 0.5, n as f32);
            let near = |d: f32| d.min(size - d) / std::f32::consts::SQRT_2;
            let d = near((u - v).rem_euclid(size)).min(near((u + v).rem_euclid(size)));
            let coverage = (2.0 - d).clamp(0.0, 1.0);
            rgba.extend_from_slice(&[255, 255, 255, (coverage * 255.0) as u8]);
        }
    }
    let link = scene.add_texture(Texture2D::from_rgba8(n, n, rgba));
    let fence = StandardMaterial::emissive_hex(0xffffff, 0.3)
        .with_albedo_map(link)
        .with_uv_scale(14.0, 5.0)
        .with_alpha_cutoff(0.5)
        .with_double_sided(true);
    scene.add_mesh(
        Mesh::new(PlaneGeometry::new(3.6, 1.3), fence)
            .with_xyz(0.0, -0.55, 0.0)
            .with_rotation(Quat::from_rotation_x(std::f32::consts::FRAC_PI_2)),
    );
    scene
}

#[test]
fn cables_and_an_alpha_cut_fence_reconstruct_from_half_resolution() {
    let Some(gpu) = gpu() else { return };
    let e = errors(&gpu, &fine_detail());
    eprintln!(
        "fine detail: native TAA {:.5}, 50% stretched {:.5} (TAA) / {:.5} (no AA), 50% \
         upscaled {:.5}",
        e.native, e.stretched_taa, e.stretched_plain, e.upscaled
    );
    assert!(
        e.upscaled < 0.5 * e.stretched_taa,
        "upscaled {} vs stretched {}",
        e.upscaled,
        e.stretched_taa
    );
    assert!(
        e.upscaled < 1.6 * e.native,
        "upscaled {} vs native {}",
        e.upscaled,
        e.native
    );
}

/// Standard deviation of luma over `x0..x1 × y0..y1`: how much contrast a fine texture keeps.
fn contrast(frame: &Frame, (x0, x1): (u32, u32), (y0, y1): (u32, u32)) -> f32 {
    let lumas: Vec<f32> = (y0..y1)
        .flat_map(|y| (x0..x1).map(move |x| (x, y)))
        .map(|(x, y)| frame.luma(x, y))
        .collect();
    let mean = lumas.iter().sum::<f32>() / lumas.len() as f32;
    let var = lumas.iter().map(|l| (l - mean) * (l - mean)).sum::<f32>() / lumas.len() as f32;
    var.sqrt()
}

#[test]
fn a_fine_texture_is_as_sharp_upscaled_as_at_native_resolution() {
    let Some(gpu) = gpu() else { return };
    // A checkerboard with cells under three output pixels on a wall facing the camera under
    // flat light: a half-resolution frame picks a mip one level blurrier unless biased (the
    // contrast then drops to about 0.6 of native; biased it keeps about 0.9).
    let mut scene = Scene::new()
        .with_background(0x000000)
        .with_ambient_light(AmbientLight::new(0xffffff, 1.0))
        .with_directional_light(DirectionalLight::new(Vec3::new(0.0, 0.0, 1.0), 0.0));
    let checker = scene.add_texture(Texture2D::checkerboard(256, 64, 0xffffff, 0x000000));
    scene.add_mesh(Mesh::new(
        BoxGeometry::new(2.2, 2.2, 0.05),
        StandardMaterial::from_hex(0xffffff)
            .with_roughness(1.0)
            .with_albedo_map(checker)
            .with_uv_scale(0.55, 0.55),
    ));
    let cam = camera();
    let region = ((W / 2 - 30, W / 2 + 30), (H / 2 - 30, H / 2 + 30));
    let (native, _) = Rig::new(&gpu, W, H, 1).converge(&scene, &cam, taa());
    let (up, _) = scaled_rig(&gpu, 0.5).converge(&scene, &cam, upscaled());
    let (half, _) = Rig::new(&gpu, W / 2, H / 2, 1).converge(&scene, &cam, taa());
    let half = half.bilinear_up(2);
    let (c_native, c_up, c_half) = (
        contrast(&native, region.0, region.1),
        contrast(&up, region.0, region.1),
        contrast(&half, region.0, region.1),
    );
    eprintln!("checker contrast: native {c_native:.4}, upscaled {c_up:.4}, stretched {c_half:.4}");
    assert!(c_half < 0.5 * c_native, "the stretch blurs it: {c_half}");
    assert!(
        c_up > 0.85 * c_native,
        "upscaled {c_up} blurrier than native {c_native}"
    );
}

/// A comb of bright bars two output pixels wide with two-pixel gaps.
fn comb() -> Scene {
    let mut scene = Scene::new().with_background(0x000000);
    for i in 0..8 {
        scene.add_mesh(
            Mesh::new(
                BoxGeometry::new(0.045, 0.8, 0.1),
                StandardMaterial::emissive_hex(0xffffff, 0.3),
            )
            .with_xyz(-0.315 + i as f32 * 0.09, 0.0, 0.0),
        );
    }
    scene
}

/// Brightest luma of `frame` at least three pixels from anything bright in `reference`.
fn trail(frame: &Frame, reference: &Frame) -> f32 {
    let lit = |x: i32, y: i32| {
        x >= 0
            && y >= 0
            && (x as u32) < W
            && (y as u32) < H
            && reference.luma(x as u32, y as u32) > 0.02
    };
    let mut worst = 0.0_f32;
    for y in 0..H as i32 {
        for x in 0..W as i32 {
            let near = (-3..=3).any(|dy| (-3..=3).any(|dx| lit(x + dx, y + dy)));
            if !near {
                worst = worst.max(frame.luma(x as u32, y as u32));
            }
        }
    }
    worst
}

#[test]
fn a_panning_camera_leaves_no_ghost_trail_at_the_output_resolution() {
    let Some(gpu) = gpu() else { return };
    let scene = comb();
    let mut rig = scaled_rig(&gpu, 0.5);
    let mut last = None;
    let mut cam = camera();
    for i in 0..24 {
        let x = -1.5 + i as f32 * 0.12;
        cam = camera().look_at(Vec3::new(x, 0.0, 4.0), Vec3::new(x, 0.0, 0.0));
        last = Some(rig.render(&scene, &cam, upscaled()));
        assert!(rig.composer.taa_settling(), "frame {i}: still accumulating");
    }
    let Some(last) = last else { return };
    let reference = Rig::new(&gpu, W, H, 1).render(&scene, &cam, bare());
    let trail = trail(&last, &reference);
    let error = last.error(&reference);
    eprintln!("upscaled pan: trail luma {trail:.4}, error {error:.5}");
    assert!(trail < 0.06, "ghost trail luma {trail}");
}

#[test]
fn upscaling_changes_nothing_without_taa_or_at_full_resolution() {
    let Some(gpu) = gpu() else { return };
    let scene = wires();
    let cam = camera();

    // Upscaling at full resolution is TAA as before: same pixels, same targets.
    let mut plain = Rig::new(&gpu, W, H, 4);
    let (expected, frames) = plain.converge(&scene, &cam, taa());
    let mut flagged = Rig::new(&gpu, W, H, 4);
    let (same, same_frames) = flagged.converge(&scene, &cam, upscaled());
    assert_eq!(same.max_error(&expected), 0.0, "upscaling at scale 1");
    assert_eq!(same_frames, frames);
    assert!(!flagged.composer.taa_upscaling());
    assert_eq!(
        flagged.composer.estimated_post_attachment_bytes(),
        plain.composer.estimated_post_attachment_bytes()
    );

    // A render scale without upscaling is ignored: TAA as before.
    let mut ignored = Rig::new(&gpu, W, H, 4);
    ignored.composer.set_render_scale(0.5);
    let (same, _) = ignored.converge(&scene, &cam, taa());
    assert_eq!(
        same.max_error(&expected),
        0.0,
        "render scale without upscaling"
    );
    assert_eq!(
        (ignored.composer.width(), ignored.composer.height()),
        (W, H)
    );

    // Upscaling without TAA: the plain frame, at full size, with no TAA targets.
    let off = bare().with_taa(TaaConfig::disabled().with_upscaling(true));
    let expected = Rig::new(&gpu, W, H, 4).render(&scene, &cam, bare());
    let mut rig = Rig::new(&gpu, W, H, 4);
    rig.composer.set_render_scale(0.5);
    let frame = rig.render(&scene, &cam, off);
    assert_eq!(frame.max_error(&expected), 0.0, "upscaling without TAA");
    assert_eq!((rig.composer.width(), rig.composer.height()), (W, H));
    assert!(!rig.composer.has_taa_attachments());
    assert_eq!(rig.composer.texture_lod_bias(), 0.0);
}

#[test]
fn upscaled_taa_rests_once_converged_and_a_new_scale_or_size_starts_over() {
    let Some(gpu) = gpu() else { return };
    let scene = wires();
    let cam = camera();
    let mut rig = scaled_rig(&gpu, 0.5);
    let (converged, frames) = rig.converge(&scene, &cam, upscaled());
    assert_eq!(frames, 64);
    assert!(rig.composer.taa_upscaling());
    assert_eq!(
        (rig.composer.width(), rig.composer.height()),
        (W / 2, H / 2)
    );
    assert_eq!(rig.composer.output_size(), (W, H));
    assert_eq!(rig.composer.texture_lod_bias(), -1.0);

    // A redraw with nothing changed holds the converged image and stays at rest.
    let redraw = rig.render(&scene, &cam, upscaled());
    assert!(!rig.composer.taa_settling());
    assert_eq!(redraw.max_error(&converged), 0.0, "held at rest");

    // Same inputs, same pixels.
    let (twin, _) = scaled_rig(&gpu, 0.5).converge(&scene, &cam, upscaled());
    assert_eq!(twin.max_error(&converged), 0.0, "deterministic");

    // A new render scale resizes the scene and starts a sequence of its own length.
    rig.composer.set_render_scale(2.0 / 3.0);
    let (_, frames) = rig.converge(&scene, &cam, upscaled());
    let area = (rig.composer.width() * rig.composer.height()) as f32 / (W * H) as f32;
    let expected = TaaConfig::new().with_upscaling(true).sample_count_at(area);
    assert!(expected > 16 && expected < 64, "{expected}");
    assert_eq!(frames, expected, "a fresh pass at the new scale");

    // So does a new output size.
    rig.output = OffscreenTarget::new(
        &gpu.device,
        W + 32,
        H,
        TargetFormats {
            samples: 1,
            ..TargetFormats::default()
        },
    );
    let (_, frames) = rig.converge(&scene, &cam, upscaled());
    assert_eq!(rig.composer.output_size(), (W + 32, H));
    assert!(frames >= 32, "a resize drops the history ({frames} frames)");
}

#[test]
fn an_upscaling_slot_renders_its_scene_small_and_its_target_full_size() {
    let Some(gpu) = gpu() else { return };
    let scene = wires();
    let cam = camera();
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let settle = |pool: &mut ViewportPool, slot: u32| {
        pool.settle_slot_taa(slot, &gpu.device, &gpu.queue, &scene, &cam, (W, H), format)
    };
    let capture = |pool: &mut ViewportPool, slot: u32| {
        let frames = settle(pool, slot);
        let target = pool
            .viewport(slot)
            .and_then(|v| v.target())
            .expect("target");
        let rgba = target.read_rgba(&gpu.device, &gpu.queue).expect("readback");
        (frames, (target.width(), target.height()), rgba)
    };
    let mut pool = ViewportPool::new();
    pool.set_render_scale(0.5);
    pool.set_slot_post_processing(1, Some(upscaled()));
    pool.set_slot_post_processing(2, Some(taa()));
    assert!(pool.slot_upscales(1) && !pool.slot_upscales(2));

    let (frames, size, first) = capture(&mut pool, 1);
    assert_eq!(frames, 64, "settles one pass of the lengthened sequence");
    assert_eq!(size, (W, H), "the target is the laid-out size, blitted 1:1");
    assert!(!pool.slot_taa_settling(1), "at rest: no more frames wanted");
    assert_eq!(
        settle(&mut pool, 1),
        0,
        "a converged slot draws nothing more"
    );

    // Without upscaling the target itself is scaled and the blit stretches it.
    let (_, size, _) = capture(&mut pool, 2);
    assert_eq!(size, (W / 2, H / 2));

    // A second pool settles to the same pixels.
    let mut twin = ViewportPool::new();
    twin.set_render_scale(0.5);
    twin.set_slot_post_processing(1, Some(upscaled()));
    let (_, _, second) = capture(&mut twin, 1);
    assert!(first == second, "deterministic capture");

    // A new scale drops the history.
    pool.set_render_scale(0.75);
    let frames = settle(&mut pool, 1);
    assert!(
        frames > 1,
        "a new scale settles a fresh pass ({frames} frames)"
    );
}
