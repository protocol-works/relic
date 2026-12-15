//! GPU tests of how temporal upscaling ([`TaaConfig::upscale`]) treats its history: a new
//! render scale or output size starts it over, pixels without history start from the current
//! frame, and moving objects and a panning camera stay sharp without trails.
//!
//! Skips (passes) when no GPU adapter is available, e.g. on CI runners or in sandboxes.

use relic_core::glam::Vec3;
use relic_core::{BoxGeometry, Camera, Mesh, NodeId, PerspectiveCamera, Scene, StandardMaterial};
use relic_render::{
    BloomConfig, GpuContext, OffscreenTarget, PostProcessConfig, TaaConfig, TargetFormats,
};

mod taa_support;

use taa_support::*;

fn upscaled() -> PostProcessConfig {
    bare().with_taa(TaaConfig::new().with_upscaling(true))
}

/// A rig of `width × height` whose composer renders the scene at `scale` of it.
fn scaled_rig(gpu: &GpuContext, width: u32, height: u32, scale: f32) -> Rig<'_> {
    let mut rig = Rig::new(gpu, width, height, 1);
    rig.composer.set_render_scale(scale);
    rig
}

fn target(gpu: &GpuContext, width: u32, height: u32) -> OffscreenTarget {
    OffscreenTarget::new(
        &gpu.device,
        width,
        height,
        TargetFormats {
            samples: 1,
            ..TargetFormats::default()
        },
    )
}

#[test]
fn a_new_render_scale_or_output_size_restarts_the_history() {
    let Some(gpu) = gpu() else { return };
    let scene = wires();
    let cam = camera();
    let mut rig = scaled_rig(&gpu, W, H, 0.5);
    rig.converge(&scene, &cam, upscaled());

    // Both scales run the full 64-sample sequence, and the camera is the same, so only the new
    // size can tell the history to start over.
    let samples = |rig: &Rig<'_>, w: u32, h: u32| {
        let area = (rig.composer.width() * rig.composer.height()) as f32 / (w * h) as f32;
        TaaConfig::new().with_upscaling(true).sample_count_at(area)
    };
    assert_eq!(samples(&rig, W, H), 64);
    rig.composer.set_render_scale(0.45);
    rig.render(&scene, &cam, upscaled());
    assert_eq!(samples(&rig, W, H), 64);
    assert!(
        rig.composer.taa_settling(),
        "a new scale starts a fresh pass"
    );
    let (rescaled, _) = rig.converge(&scene, &cam, upscaled());
    let (fresh, _) = scaled_rig(&gpu, W, H, 0.45).converge(&scene, &cam, upscaled());
    let error = rescaled.max_error(&fresh);
    eprintln!("new scale: largest difference to a fresh render {error:.4}");
    assert!(error < 0.02, "new scale: {error}");

    // A larger output of the same aspect: the camera is unchanged, so no camera cut either.
    let (w, h) = (W * 3 / 2, H * 3 / 2);
    rig.output = target(&gpu, w, h);
    rig.render(&scene, &cam, upscaled());
    assert!(
        rig.composer.taa_settling(),
        "a new output size starts a fresh pass"
    );
    let (resized, _) = rig.converge(&scene, &cam, upscaled());
    let (fresh, _) = scaled_rig(&gpu, w, h, 0.45).converge(&scene, &cam, upscaled());
    let error = resized.max_error(&fresh);
    eprintln!("new output size: largest difference to a fresh render {error:.4}");
    assert!(error < 0.02, "new output size: {error}");
}

/// Grey everywhere, with a few bright bars: a dark pixel anywhere is a hole.
/// A host that calls the older `ensure_size` with the output size before every frame keeps the
/// scaled scene target, so TAA converges instead of restarting each frame.
#[test]
fn ensure_size_every_frame_keeps_the_scaled_target_and_converges() {
    let Some(gpu) = gpu() else { return };
    let scene = wires();
    let cam = camera();
    let mut rig = scaled_rig(&gpu, W, H, 0.5);
    let mut frames = 0;
    loop {
        rig.composer.ensure_size(&gpu.device, W, H);
        rig.render(&scene, &cam, upscaled());
        frames += 1;
        assert_eq!(
            rig.composer.width(),
            W / 2,
            "the scene renders at half size"
        );
        if !rig.composer.taa_settling() {
            break;
        }
        assert!(frames < 70, "never converged");
    }
    assert_eq!(frames, 64, "one pass of the jitter sequence");
}

/// A new output size that rounds to the same internal size still resizes what runs at the
/// output size, such as bloom: the result equals a fresh render at the new size.
#[test]
fn a_new_output_size_with_the_same_internal_size_resizes_the_output_stages() {
    let Some(gpu) = gpu() else { return };
    let scene = wires();
    let cam = camera();
    let bloom = BloomConfig {
        threshold: 0.05,
        ..BloomConfig::default()
    }
    .with_enabled(true);
    let post = upscaled().with_bloom(bloom);
    // 0.5 × 191 and 0.5 × 192 both round to 96.
    let mut rig = scaled_rig(&gpu, W - 1, H, 0.5);
    rig.converge(&scene, &cam, post);
    assert_eq!(rig.composer.width(), W / 2);
    rig.output = target(&gpu, W, H);
    let (resized, _) = rig.converge(&scene, &cam, post);
    assert_eq!(rig.composer.width(), W / 2, "the same internal size");
    let (fresh, _) = scaled_rig(&gpu, W, H, 0.5).converge(&scene, &cam, post);
    let error = resized.max_error(&fresh);
    eprintln!("same internal size, new output: largest difference to a fresh render {error:.4}");
    assert!(error < 0.02, "{error}");
}

fn grey_room() -> Scene {
    let mut scene = Scene::new().with_background(0x9a9a9a);
    for i in 0..5 {
        scene.add_mesh(
            Mesh::new(
                BoxGeometry::new(0.05, 1.6, 0.1),
                StandardMaterial::emissive_hex(0xffffff, 0.6),
            )
            .with_xyz(-1.2 + i as f32 * 0.6, 0.0, 0.0),
        );
    }
    scene
}

/// Share of pixels darker than half the background's luma.
fn holes(frame: &Frame) -> f32 {
    let background = srgb_to_linear(0x9a);
    let n = frame.rgb.len() as u32;
    let dark = (0..n)
        .filter(|i| frame.luma(i % frame.width, i / frame.width) < 0.5 * background)
        .count();
    dark as f32 / n as f32
}

fn looking_from(x: f32) -> Camera {
    PerspectiveCamera::new(0.7, W as f32 / H as f32, 0.1, 30.0)
        .look_at(Vec3::new(x, 0.0, 4.0), Vec3::new(x, 0.0, 0.0))
        .into_camera()
}

#[test]
fn pixels_without_history_start_from_the_current_frame() {
    let Some(gpu) = gpu() else { return };
    let scene = grey_room();
    let mut rig = scaled_rig(&gpu, W, H, 0.5);
    rig.converge(&scene, &looking_from(0.0), upscaled());

    // A camera cut drops the whole history: the first frame after it is all fresh pixels.
    let cut = rig.render(&scene, &looking_from(5.0), upscaled());
    let cut_holes = holes(&cut);

    // A pan brings in a band at the edge that the history never saw.
    let mut pan_holes = 0.0_f32;
    for i in 1..=6 {
        let frame = rig.render(&scene, &looking_from(5.0 + i as f32 * 0.12), upscaled());
        pan_holes = pan_holes.max(holes(&frame));
    }
    eprintln!("dark pixels: after a cut {cut_holes:.4}, while panning {pan_holes:.4}");
    assert!(
        cut_holes < 0.002,
        "{cut_holes} of the frame dark after a cut"
    );
    assert!(
        pan_holes < 0.002,
        "{pan_holes} of the frame dark while panning"
    );
}

/// Bright bars on a dark wall, as a group that can slide sideways.
fn bars() -> (Scene, NodeId) {
    let mut scene = Scene::new().with_background(0x101010);
    let group = scene.add_group("bars", relic_core::Transform::default());
    for i in 0..6 {
        scene.add_mesh_to(
            group,
            Mesh::new(
                BoxGeometry::new(0.07, 1.2, 0.1),
                StandardMaterial::emissive_hex(0xffffff, 0.5),
            )
            .with_xyz(-0.75 + i as f32 * 0.3, 0.0, 0.0),
        );
    }
    (scene, group)
}

/// Error of `frame` against an `SS × SS` supersampled render of `scene` from `cam`.
fn error_to_reference(gpu: &GpuContext, frame: &Frame, scene: &Scene, cam: &Camera) -> f32 {
    let reference = Rig::new(gpu, W * SS, H * SS, 1)
        .render(scene, cam, bare())
        .downsample(SS);
    frame.error(&reference)
}

/// Slides the bars by `step` world units a frame for `frames` frames under a still camera and
/// returns the last frame's error against a supersampled render of the bars where they are.
fn slide(gpu: &GpuContext, step: f32, frames: u32) -> f32 {
    let (mut scene, group) = bars();
    let cam = camera();
    let mut rig = scaled_rig(gpu, W, H, 0.5);
    rig.converge(&scene, &cam, upscaled());
    let mut last = None;
    for i in 1..=frames {
        if let Some(t) = scene.transform_mut(group) {
            t.position.x = step * i as f32;
        }
        last = Some(rig.render(&scene, &cam, upscaled()));
    }
    last.map_or(f32::MAX, |f| error_to_reference(gpu, &f, &scene, &cam))
}

#[test]
fn a_moving_object_under_a_still_camera_stays_where_it_is() {
    let Some(gpu) = gpu() else { return };
    // An output pixel is about 0.023 world units: a third of a pixel and three pixels a frame.
    let slow = slide(&gpu, 0.0075, 30);
    let fast = slide(&gpu, 0.07, 12);
    eprintln!("sliding bars: error {slow:.5} slow, {fast:.5} fast");
    assert!(slow < 0.018, "slow: {slow}");
    assert!(fast < 0.016, "fast: {fast}");
}

/// Pans across the wires by `step` world units a frame for `frames` frames with `post` and
/// returns the last frame's error against a supersampled render from where the camera ends.
fn pan(gpu: &GpuContext, scale: f32, post: PostProcessConfig, step: f32, frames: u32) -> f32 {
    let scene = wires();
    let mut rig = scaled_rig(gpu, W, H, scale);
    rig.converge(&scene, &looking_from(0.0), post);
    let mut cam = looking_from(0.0);
    let mut last = None;
    for i in 1..=frames {
        cam = looking_from(i as f32 * step);
        last = Some(rig.render(&scene, &cam, post));
    }
    last.map_or(f32::MAX, |f| error_to_reference(gpu, &f, &scene, &cam))
}

#[test]
fn a_panning_camera_keeps_the_scene_as_sharp_as_native_taa() {
    let Some(gpu) = gpu() else { return };
    // About three and a half output pixels a frame: the history may keep only what the motion
    // feedback allows, as at full resolution, or the image blurs under repeated resampling.
    let native = pan(&gpu, 1.0, taa(), 0.08, 20);
    let upscaled = pan(&gpu, 0.5, upscaled(), 0.08, 20);
    eprintln!("panning wires: error {upscaled:.5} upscaled from 50%, {native:.5} native");
    assert!(
        upscaled < 1.35 * native,
        "panning: upscaled {upscaled} vs native {native}"
    );
}
