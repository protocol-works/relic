//! GPU tests that compute particles marked in TAA's reactive mask leave no trail: they have no
//! motion vectors, so without the mask the resolve blends in where they were.
//!
//! Skips (passes) when no GPU adapter or no compute support is available.

#![cfg(feature = "compute")]

mod taa_support;

use relic_core::glam::Vec3;
use relic_core::{Camera, Scene};
use relic_render::{
    EffectComposer, GpuContext, GpuParticleParams, GpuParticleSystem, OffscreenTarget,
    PostProcessConfig, Renderer, TaaConfig, TargetFormats,
};
use taa_support::*;

/// A renderer and composer drawing into an offscreen target, with particles as custom draws.
struct ParticleRig<'a> {
    gpu: &'a GpuContext,
    renderer: Renderer,
    composer: EffectComposer,
    output: OffscreenTarget,
}

impl<'a> ParticleRig<'a> {
    /// A rig rendering the scene at `scale` times the output size; below `1` TAA upscales.
    fn new(gpu: &'a GpuContext, scale: f32) -> Self {
        let output = OffscreenTarget::new(
            &gpu.device,
            W,
            H,
            TargetFormats {
                samples: 1,
                ..TargetFormats::default()
            },
        );
        let mut composer = EffectComposer::with_config(&gpu.device, W, H, 1, bare());
        composer.set_render_scale(scale);
        Self {
            gpu,
            renderer: Renderer::new(&gpu.device, TargetFormats::default()),
            composer,
            output,
        }
    }

    /// Draws `particles` into `scene`, marking them in the reactive mask when `mark` is set.
    fn render(
        &mut self,
        scene: &Scene,
        camera: &Camera,
        config: PostProcessConfig,
        particles: &GpuParticleSystem,
        mark: bool,
    ) -> Frame {
        let (device, queue) = (&self.gpu.device, &self.gpu.queue);
        self.composer.set_config(config);
        // While TAA upscales, custom draws take the scene's jittered camera: the resolve places
        // every input pixel where the jitter put it. Natively they keep the plain camera.
        self.composer.ensure_output_size(device, W, H);
        let draw_camera = if self.composer.taa_upscaling() {
            self.composer.taa_jittered_camera(camera)
        } else {
            *camera
        };
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("taa-reactive-test"),
        });
        self.renderer.encode_with_composer_and_reactive_draws(
            &mut self.composer,
            device,
            queue,
            &mut encoder,
            scene,
            camera,
            &self.output,
            |_, pass| particles.draw(queue, pass, &draw_camera),
            |_, pass| mark && particles.draw_taa_mask(queue, pass, &draw_camera),
        );
        queue.submit([encoder.finish()]);
        let rgba = self.output.read_rgba(device, queue).expect("readback");
        Frame::from_rgba(W, &rgba)
    }
}

/// A plain grey backdrop (no edges, so jitter alone changes nothing) and particles streaming
/// sideways across it.
fn setup(gpu: &GpuContext, composer: &EffectComposer) -> Option<(Scene, GpuParticleSystem)> {
    let scene = Scene::new().with_background(0x303030);
    let params = GpuParticleParams {
        emitter_radius: 0.6,
        attractor_strength: 0.0,
        curl_strength: 0.0,
        drag: 0.0,
        gravity: Vec3::new(6.0, 0.0, 0.0),
        point_size: 0.09,
        additive: false,
        ..GpuParticleParams::new()
    };
    let particles = GpuParticleSystem::try_new(&gpu.device, composer.hdr_formats(), 96, params)?;
    Some((scene, particles))
}

/// Share of `shown`'s pixels that differ from the backdrop more than `0.03` where `fresh` shows
/// no particle within `3` pixels: what trails behind the particles rather than their own
/// (jitter-dependent) edges.
fn trail_share(shown: &Frame, fresh: &Frame) -> f32 {
    let backdrop = fresh.luma(0, 0);
    let off = |f: &Frame, x: u32, y: u32| (f.luma(x, y) - backdrop).abs() > 0.03;
    let mut trail = 0;
    for y in 0..H {
        for x in 0..W {
            let near = (y.saturating_sub(3)..(y + 4).min(H))
                .any(|v| (x.saturating_sub(3)..(x + 4).min(W)).any(|u| off(fresh, u, v)));
            if off(shown, x, y) && !near {
                trail += 1;
            }
        }
    }
    trail as f32 / (W * H) as f32
}

/// Mean and largest difference of each moving frame to a render of the same particles by a
/// composer with no history, after `frames` steps, at render `scale` (upscaled below `1`).
fn trail_errors(mark: bool, scale: f32) -> Option<(f32, f32, f32, f32)> {
    let gpu = gpu()?;
    let mut rig = ParticleRig::new(&gpu, scale);
    let (scene, mut particles) = setup(&gpu, &rig.composer)?;
    let cam = camera();
    let config = taa().with_taa(TaaConfig::new().with_samples(8).with_upscaling(scale < 1.0));
    rig.render(&scene, &cam, config, &particles, mark);
    let (mut mean, mut max, mut trail, mut coarse) = (0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32);
    for frame in 1..=12 {
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        particles.step(
            &gpu.queue,
            &mut encoder,
            1.0 / 60.0,
            frame as f32 / 60.0,
            None,
        );
        gpu.queue.submit([encoder.finish()]);
        let shown = rig.render(&scene, &cam, config, &particles, mark);
        assert!(
            rig.composer.taa_settling() || !mark,
            "frame {frame}: marked motion keeps TAA settling"
        );
        let fresh = ParticleRig::new(&gpu, scale).render(&scene, &cam, config, &particles, mark);
        mean = mean.max(shown.error(&fresh));
        max = max.max(shown.max_error(&fresh));
        trail = trail.max(trail_share(&shown, &fresh));
        coarse = coarse.max(shown.downsample(4).max_error(&fresh.downsample(4)));
    }
    Some((mean, max, trail, coarse))
}

#[test]
fn marked_particles_leave_no_trail_under_taa() {
    let Some((mean, max, _, _)) = trail_errors(true, 1.0) else {
        return;
    };
    let Some((unmarked_mean, unmarked_max, _, _)) = trail_errors(false, 1.0) else {
        return;
    };
    eprintln!(
        "marked: mean {mean:.5} max {max:.4}; unmarked: mean {unmarked_mean:.5} max {unmarked_max:.4}"
    );
    assert!(
        unmarked_max > 0.05,
        "without the mask they trail: {unmarked_max}"
    );
    assert!(mean < 0.001 && max < 0.02, "marked: mean {mean}, max {max}");
}

/// The mask is drawn at the internal size while TAA upscales, and the resolve reads it at the
/// internal pixel each output pixel is reconstructed from. The particles' edges depend on the
/// frame's jitter, so this measures what lies away from them and a coarse comparison.
#[test]
fn marked_particles_leave_no_trail_while_taa_upscales() {
    let Some((_, _, trail, coarse)) = trail_errors(true, 0.5) else {
        return;
    };
    let Some((_, _, unmarked, unmarked_coarse)) = trail_errors(false, 0.5) else {
        return;
    };
    eprintln!(
        "upscaled trail share: marked {trail:.4}, unmarked {unmarked:.4}; coarse max: marked {coarse:.4} unmarked {unmarked_coarse:.4}"
    );
    assert!(unmarked > 0.001, "without the mask they trail: {unmarked}");
    assert!(
        trail < 0.1 * unmarked,
        "marked: {trail} vs unmarked {unmarked}"
    );
    // At and around the particles, where the mask itself matters: compared 4x coarser, so the
    // particles' jitter-dependent edges cancel out but blending in where they were does not.
    assert!(
        coarse < 0.5 * unmarked_coarse,
        "marked particles smear: {coarse} vs unmarked {unmarked_coarse}"
    );
}

#[test]
fn taa_rests_once_marked_particles_stop_moving() {
    let Some(gpu) = gpu() else { return };
    let mut rig = ParticleRig::new(&gpu, 1.0);
    let Some((scene, mut particles)) = setup(&gpu, &rig.composer) else {
        return;
    };
    let cam = camera();
    let config = taa().with_taa(TaaConfig::new().with_samples(8));
    for frame in 1..=4 {
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        particles.step(
            &gpu.queue,
            &mut encoder,
            1.0 / 60.0,
            frame as f32 / 60.0,
            None,
        );
        gpu.queue.submit([encoder.finish()]);
        rig.render(&scene, &cam, config, &particles, true);
        assert!(rig.composer.taa_settling(), "frame {frame}: moving");
    }
    // Paused: still drawn, no longer marked as moving.
    let mut frames = 0;
    while rig.composer.taa_settling() {
        frames += 1;
        assert!(frames < 40, "never rested");
        rig.render(&scene, &cam, config, &particles, false);
    }
    assert!(frames <= 10, "one quiet frame and a fresh pass: {frames}");
}
