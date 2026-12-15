//! `--snap`: renders the 3D viewport headlessly (no window) and writes it as PNG.

use std::error::Error;
use std::path::Path;

use relic_example_scenes::SceneKind;
use relic_rune::prelude::*;

use super::compute_gpu::Tier4ComputeGpu;
use super::feature_host::FeatureSplats;
use super::{AppState, StartupConfig, encode_png};

/// Renders the 3D viewport of `cfg` headlessly (no window) and writes it to `out` as PNG.
pub(crate) fn run_headless_snap(
    out: &Path,
    cfg: StartupConfig,
    size: (u32, u32),
    sim_steps: u32,
) -> Result<(), Box<dyn Error>> {
    let gpu = GpuContext::headless_with(GpuContextOptions::new().with_compute(true))?;
    let formats = TargetFormats {
        samples: cfg.quality.quality().settings().samples(),
        ..TargetFormats::default()
    };
    let target = OffscreenTarget::new(&gpu.device, size.0, size.1, formats);
    let mut renderer = Renderer::new(&gpu.device, target.formats());
    let mut compute = Tier4ComputeGpu::default();
    let mut splats = FeatureSplats::default();

    let scene = cfg.scene.unwrap_or(SceneKind::Sculpture);
    let mut state = AppState {
        viewport_size: [size.0 as f32, size.1 as f32],
        ..AppState::default()
    };
    state.apply_startup(StartupConfig {
        scene: Some(scene),
        ..cfg
    });
    let mut composer = state.active_postfx().map(|postfx_cfg| {
        EffectComposer::with_config(
            &gpu.device,
            target.width(),
            target.height(),
            target.formats().samples,
            postfx_cfg,
        )
    });
    let scene_formats = composer
        .as_ref()
        .map_or_else(|| target.formats(), |c| c.hdr_target().formats());
    if state.scene == SceneKind::Tier4Arena {
        let mut init_enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("relic-rune-snap-compute-init"),
            });
        compute.prepare_and_step(
            &gpu.device,
            &gpu.queue,
            &mut init_enc,
            scene_formats,
            &state.tier4,
            0.0,
        );
        gpu.queue.submit([init_enc.finish()]);
    }
    for _ in 0..sim_steps {
        state.step(1.0 / 60.0);
        if state.scene == SceneKind::Tier4Arena {
            let mut step_enc = gpu
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("relic-rune-snap-compute-step"),
                });
            compute.prepare_and_step(
                &gpu.device,
                &gpu.queue,
                &mut step_enc,
                scene_formats,
                &state.tier4,
                1.0 / 60.0,
            );
            gpu.queue.submit([step_enc.finish()]);
        }
    }

    let camera = state.camera(target.aspect());
    if state.scene == SceneKind::Tier3Studio {
        state.tier3.sync_overlays(&camera);
    }
    // Temporal anti-aliasing converges over a sequence of jittered frames: render them all so
    // the capture is the settled image (one frame when TAA is off).
    for _ in 0..MAX_TAA_SETTLE_FRAMES {
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("relic-rune-headless-snap"),
            });

        if state.scene == SceneKind::Tier4Arena {
            compute.prepare_and_step(
                &gpu.device,
                &gpu.queue,
                &mut encoder,
                scene_formats,
                &state.tier4,
                0.0,
            );
        }
        let viewport = [size.0 as f32, size.1 as f32];
        splats.prepare(
            &gpu.device,
            &gpu.queue,
            &mut encoder,
            scene_formats,
            &mut state,
            &camera,
            viewport,
        );

        // Particles and cloth take the scene's jittered camera, so they land where it does.
        let draw_camera = match &mut composer {
            Some(composer) => {
                composer.ensure_output_size(&gpu.device, target.width(), target.height());
                composer.taa_jittered_camera(&camera)
            }
            None => camera,
        };
        if let Some(composer) = &mut composer {
            renderer.encode_with_composer_and_reactive_draws(
                composer,
                &gpu.device,
                &gpu.queue,
                &mut encoder,
                state.active_scene(),
                &camera,
                &target,
                |r, pass| {
                    if state.scene == SceneKind::Tier4Arena {
                        compute.draw_into(&gpu.queue, r, pass, &draw_camera, &state.tier4);
                    }
                    splats.draw_into(r, pass);
                },
                |_, pass| {
                    state.scene == SceneKind::Tier4Arena
                        && compute.draw_taa_mask(&gpu.queue, pass, &draw_camera, &state.tier4)
                },
            );
        } else {
            renderer.encode_into_with_custom_draws(
                &gpu.device,
                &gpu.queue,
                &mut encoder,
                state.active_scene(),
                &camera,
                &target,
                |r, pass| {
                    if state.scene == SceneKind::Tier4Arena {
                        compute.draw_into(&gpu.queue, r, pass, &draw_camera, &state.tier4);
                    }
                    splats.draw_into(r, pass);
                },
            );
        }
        gpu.queue.submit([encoder.finish()]);
        if !composer.as_ref().is_some_and(EffectComposer::taa_settling) {
            break;
        }
    }
    let rgba = target.read_rgba(&gpu.device, &gpu.queue)?;
    let png = encode_png(target.width(), target.height(), &rgba)?;
    if let Some(dir) = out.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir)?;
    }
    std::fs::write(out, png)?;
    println!(
        "wrote {} ({}x{}, scene={scene:?}, draws={}, particles={})",
        out.display(),
        target.width(),
        target.height(),
        renderer.stats().draw_calls,
        renderer.stats().particles,
    );
    Ok(())
}
