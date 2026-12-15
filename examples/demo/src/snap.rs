//! Headless `--snap PATH` / `--out PATH` capture: renders one frame of the selected scene
//! offscreen and writes it as a PNG.

use std::error::Error;
use std::path::Path;

use relic::prelude::*;
use relic_example_scenes::SceneKind;

#[cfg(feature = "compute")]
use super::Tier4ComputeGpu;
use super::stats::snapshot_from_gpu_stats;
use super::{Args, DemoWorld};

pub(crate) fn run_headless_snap(args: &Args, out: &Path) -> Result<(), Box<dyn Error>> {
    // No `with_texture_compression`: snapshots keep decoded textures to match across machines.
    let options = GpuContextOptions::new().with_compute(cfg!(feature = "compute"));
    let gpu = GpuContext::headless_with(options)?;

    let target = OffscreenTarget::new(
        &gpu.device,
        args.width,
        args.height,
        TargetFormats::default(),
    );
    let mut renderer = Renderer::new(&gpu.device, target.formats());
    let mut world = DemoWorld::new(args.scene, false);
    world.apply_cli(args);

    let mut composer = world.active_postfx().map(|cfg| {
        let mut composer = EffectComposer::with_config(
            &gpu.device,
            target.width(),
            target.height(),
            target.formats().samples,
            cfg,
        );
        composer.set_render_scale(args.fx.render_scale());
        composer
    });
    #[cfg(feature = "compute")]
    let scene_formats = composer
        .as_ref()
        .map_or_else(|| target.formats(), |c| c.hdr_target().formats());
    #[cfg(feature = "compute")]
    let mut compute_gpu = Tier4ComputeGpu::default();

    #[cfg(feature = "compute")]
    if world.scene == SceneKind::Tier4Arena {
        let mut init_enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("relic-demo-snap-compute-init"),
            });
        compute_gpu.prepare_and_step(
            &gpu.device,
            &gpu.queue,
            &mut init_enc,
            scene_formats,
            &world.tier4,
            0.0,
        );
        gpu.queue.submit([init_enc.finish()]);
    }

    let sim_frames = if args.shatter {
        let w = args.width as f32;
        let h = args.height as f32;
        let cam = world.rig.camera(w / h);
        for target_x in [-1.55_f32, 3.35_f32] {
            if let Some(tile_pos) = world
                .relic
                .tiles()
                .iter()
                .filter(|t| t.is_intact() && t.home_pos.z.abs() < 1e-4 && t.home_pos.y > 0.55)
                .min_by(|a, b| {
                    (a.home_pos.x - target_x)
                        .abs()
                        .total_cmp(&(b.home_pos.x - target_x).abs())
                })
                .map(|t| t.home_pos)
                && let Some([sx, sy]) = cam.project_to_screen(tile_pos, w, h)
            {
                let _ = world.click_at(sx, sy, w, h);
            }
        }
        Some(args.frames.unwrap_or(22))
    } else if args.pulse {
        world.trigger_rebuild_or_wave();
        Some(args.frames.unwrap_or(14))
    } else if let Some(n_frames) = args.frames {
        Some(n_frames)
    } else if world.scene == SceneKind::Tier4Arena {
        Some(38)
    } else {
        world.step(0.0, false);
        None
    };

    if let Some(count) = sim_frames {
        for frame_idx in 0..count {
            if args.fire_cannon && world.scene == SceneKind::Tier4Arena && frame_idx == 114 {
                let eye = world.rig.eye();
                let banner_aim = Vec3::new(-0.15, 0.91, 0.25);
                let dir = (banner_aim - eye).normalize_or(Vec3::NEG_Z);
                let _ = world.tier4.fire_cannon(Ray::new(eye, dir));
            }
            world.step(1.0 / 60.0, false);
            #[cfg(feature = "compute")]
            if world.scene == SceneKind::Tier4Arena {
                let mut step_enc =
                    gpu.device
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("relic-demo-snap-compute-step"),
                        });
                compute_gpu.prepare_and_step(
                    &gpu.device,
                    &gpu.queue,
                    &mut step_enc,
                    scene_formats,
                    &world.tier4,
                    1.0 / 60.0,
                );
                gpu.queue.submit([step_enc.finish()]);
            }
        }
    }

    world.sync_tier3_for_aspect(target.aspect());
    let camera = world.rig.camera(target.aspect());
    // Temporal anti-aliasing converges over a sequence of jittered frames: render them all so
    // the capture is the settled image (one frame when TAA is off).
    for _ in 0..MAX_TAA_SETTLE_FRAMES {
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("relic-demo-snap-encoder"),
            });

        #[cfg(feature = "compute")]
        if world.scene == SceneKind::Tier4Arena {
            compute_gpu.prepare_and_step(
                &gpu.device,
                &gpu.queue,
                &mut encoder,
                scene_formats,
                &world.tier4,
                0.0,
            );
        }

        // Particles and cloth take the scene's jittered camera, so they land where it does.
        #[cfg(feature = "compute")]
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
                world.active_scene(),
                &camera,
                &target,
                |_r, _pass| {
                    #[cfg(feature = "compute")]
                    if world.scene == SceneKind::Tier4Arena {
                        compute_gpu.draw_into(&gpu.queue, _r, _pass, &draw_camera, &world.tier4);
                    }
                },
                |_, _pass| {
                    #[cfg(feature = "compute")]
                    if world.scene == SceneKind::Tier4Arena {
                        return compute_gpu.draw_taa_mask(
                            &gpu.queue,
                            _pass,
                            &draw_camera,
                            &world.tier4,
                        );
                    }
                    false
                },
            );
        } else {
            renderer.encode_into_with_custom_draws(
                &gpu.device,
                &gpu.queue,
                &mut encoder,
                world.active_scene(),
                &camera,
                &target,
                |_r, _pass| {
                    #[cfg(feature = "compute")]
                    if world.scene == SceneKind::Tier4Arena {
                        compute_gpu.draw_into(&gpu.queue, _r, _pass, &draw_camera, &world.tier4);
                    }
                },
            );
        }

        gpu.queue.submit([encoder.finish()]);
        if !composer.as_ref().is_some_and(EffectComposer::taa_settling) {
            break;
        }
    }
    world.render_stats = snapshot_from_gpu_stats(renderer.stats());
    let rgba = target.read_rgba(&gpu.device, &gpu.queue)?;
    write_png(out, target.width(), target.height(), &rgba)?;
    println!(
        "wrote {} ({}x{}, scene={}, postfx={}, draws={}, tris={}, shadows={}, particles={})",
        out.display(),
        target.width(),
        target.height(),
        world.scene.label(),
        world.postfx_enabled,
        world.render_stats.draw_calls,
        world.render_stats.triangles,
        world.render_stats.shadow_tiles,
        world.render_stats.particles,
    );
    Ok(())
}

fn write_png(path: &Path, width: u32, height: u32, rgba: &[u8]) -> Result<(), Box<dyn Error>> {
    if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir)?;
    }
    let file = std::io::BufWriter::new(std::fs::File::create(path)?);
    let mut encoder = png::Encoder::new(file, width, height);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    encoder.write_header()?.write_image_data(rgba)?;
    Ok(())
}
