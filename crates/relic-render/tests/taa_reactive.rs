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

/// Mean and largest difference of each moving frame to a render of the same particles by a
/// composer with no history, after `frames` steps, at render `scale` (upscaled below `1`).
fn trail_errors(mark: bool, scale: f32) -> Option<(f32, f32)> {
    let gpu = gpu()?;
    let mut rig = ParticleRig::new(&gpu, scale);
    let (scene, mut particles) = setup(&gpu, &rig.composer)?;
    let cam = camera();
    let config = taa().with_taa(TaaConfig::new().with_samples(8).with_upscaling(scale < 1.0));
    rig.render(&scene, &cam, config, &particles, mark);
    let (mut mean, mut max) = (0.0_f32, 0.0_f32);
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
    }
    Some((mean, max))
}

#[test]
fn marked_particles_leave_no_trail_under_taa() {
    let Some((mean, max)) = trail_errors(true, 1.0) else {
        return;
    };
    let Some((unmarked_mean, unmarked_max)) = trail_errors(false, 1.0) else {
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

/// Large, fast particles in the lower right quadrant, away from the output coordinates' share
/// of an internal-size texture.
fn setup_upscaled(
    gpu: &GpuContext,
    composer: &EffectComposer,
) -> Option<(Scene, GpuParticleSystem)> {
    let scene = Scene::new().with_background(0x303030);
    let params = GpuParticleParams {
        emitter_origin: Vec3::new(0.7, -0.45, 0.0),
        emitter_radius: 0.35,
        attractor_strength: 0.0,
        curl_strength: 0.0,
        drag: 0.0,
        gravity: Vec3::new(40.0, 0.0, 0.0),
        point_size: 0.22,
        additive: false,
        ..GpuParticleParams::new()
    };
    let particles = GpuParticleSystem::try_new(&gpu.device, composer.hdr_formats(), 24, params)?;
    Some((scene, particles))
}

/// Largest difference, over moving frames, of an upscaled view to a reference at the same
/// jitter index: on the pixels the particles cover, and on those they covered the frame before
/// and have left. The reference is a fresh view that drew the current particles, marked, as
/// many frames as the moving view has drawn, so its marked pixels show this frame only.
fn upscaled_errors(mark: bool) -> Option<(f32, f32)> {
    let gpu = gpu()?;
    let mut rig = ParticleRig::new(&gpu, 0.5);
    let (scene, mut particles) = setup_upscaled(&gpu, &rig.composer)?;
    let cam = camera();
    let config = taa().with_taa(TaaConfig::new().with_samples(8).with_upscaling(true));
    let mut previous = rig.render(&scene, &cam, config, &particles, mark);
    let backdrop = previous.luma(0, 0);
    let covered = |f: &Frame, x: u32, y: u32| (f.luma(x, y) - backdrop).abs() > 0.02;
    let (mut on, mut left) = (0.0_f32, 0.0_f32);
    for frame in 1..=10_u32 {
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
        let mut fresh = ParticleRig::new(&gpu, 0.5);
        let mut reference = fresh.render(&scene, &cam, config, &particles, true);
        for _ in 0..frame {
            reference = fresh.render(&scene, &cam, config, &particles, true);
        }
        for y in 0..H {
            for x in 0..W {
                let i = (y * W + x) as usize;
                let error = (0..3)
                    .map(|c| (shown.rgb[i][c] - reference.rgb[i][c]).abs())
                    .fold(0.0, f32::max);
                if covered(&reference, x, y) {
                    on = on.max(error);
                } else if covered(&previous, x, y) {
                    left = left.max(error);
                }
            }
        }
        previous = reference;
    }
    Some((on, left))
}

/// The mask is drawn at the internal size while TAA upscales, and the resolve reads this
/// frame's and the last frame's at the internal pixel each output pixel is reconstructed from.
#[test]
fn marked_particles_leave_no_trail_while_taa_upscales() {
    let Some((on, left)) = upscaled_errors(true) else {
        return;
    };
    let Some((unmarked_on, unmarked_left)) = upscaled_errors(false) else {
        return;
    };
    eprintln!(
        "upscaled: marked on {on:.4} left {left:.4}; unmarked on {unmarked_on:.4} left {unmarked_left:.4}"
    );
    assert!(
        unmarked_on > 0.1 && unmarked_left > 0.1,
        "without the mask they trail: {unmarked_on}, {unmarked_left}"
    );
    assert!(on < 0.05, "the particles show this frame only: {on}");
    assert!(
        left < 0.055,
        "where they were shows what is there now: {left}"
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
