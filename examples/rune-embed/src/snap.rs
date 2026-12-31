//! `--snap`: renders the 3D viewport headlessly (no window) and writes it as PNG.

use std::error::Error;
use std::path::Path;

use relic_example_scenes::SceneKind;
use relic_rune::prelude::*;

use super::compute_gpu::Tier4ComputeGpu;
use super::feature_host::{FeatureDynamicBounceHost, FeatureSplats, sync_gpu_driven_bindless};
use super::{AppState, StartupConfig};

/// Renders the 3D viewport of `cfg` headlessly (no window) and writes it to `out` as PNG.
pub(crate) fn run_headless_snap(
    out: &Path,
    cfg: StartupConfig,
    size: (u32, u32),
    sim_steps: u32,
) -> Result<(), Box<dyn Error>> {
    let gpu = GpuContext::headless_with(
        GpuContextOptions::new()
            .with_compute(true)
            .with_bindless_textures(true)
            .with_multi_draw_indirect_count(true),
    )?;
    let formats = TargetFormats {
        samples: cfg.quality.quality().settings().samples(),
        ..TargetFormats::default()
    };
    let target = OffscreenTarget::new(&gpu.device, size.0, size.1, formats);
    let mut renderer = Renderer::new(&gpu.device, target.formats()).with_bindless_opaque(true);
    let mut compute = Tier4ComputeGpu::default();
    let mut splats = FeatureSplats::default();
    let mut bounce_host = FeatureDynamicBounceHost::default();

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
    bounce_host.sync(&state, &mut renderer, 0.0);
    sync_gpu_driven_bindless(&state, &mut renderer);
    if let Some((stereo_views, display_mode)) = state.stereo_view(target.aspect())
        && matches!(
            display_mode,
            StereoDisplayMode::SideBySide | StereoDisplayMode::RedCyanAnaglyph
        )
    {
        let eye_w = if display_mode == StereoDisplayMode::SideBySide {
            (target.width() / 2).max(1)
        } else {
            target.width()
        };
        let eye_h = target.height();
        let mut composite = StereoCompositePass::new(&gpu.device);
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("relic-rune-headless-stereo-snap"),
            });
        if let Some(mut postfx_cfg) = state.active_postfx() {
            if postfx_cfg.taa.enabled {
                postfx_cfg.taa.enabled = false;
                postfx_cfg.fxaa = true;
            }
            let eye_targets = StereoOffscreenTargets::new_color_only(
                &gpu.device,
                eye_w,
                eye_h,
                target.formats().color,
            );
            let mut stereo_composer = StereoComposer::with_config(
                &gpu.device,
                eye_w,
                eye_h,
                target.formats().samples,
                postfx_cfg,
            );
            renderer.encode_stereo_with_stereo_composer(
                &mut stereo_composer,
                &gpu.device,
                &gpu.queue,
                &mut encoder,
                state.active_scene(),
                &stereo_views,
                &eye_targets,
            );
            composite.encode(
                &gpu.device,
                &gpu.queue,
                &mut encoder,
                eye_targets.left.resolve_view(),
                eye_targets.right.resolve_view(),
                display_mode,
                &target,
            );
        } else {
            let eye_targets =
                StereoOffscreenTargets::new(&gpu.device, eye_w, eye_h, target.formats());
            renderer.encode_stereo_into(
                &gpu.device,
                &gpu.queue,
                &mut encoder,
                state.active_scene(),
                &stereo_views,
                &eye_targets,
            );
            composite.encode(
                &gpu.device,
                &gpu.queue,
                &mut encoder,
                eye_targets.left.resolve_view(),
                eye_targets.right.resolve_view(),
                display_mode,
                &target,
            );
        }
        gpu.queue.submit([encoder.finish()]);
    } else {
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

/// CRC-32 (IEEE) over the concatenation of `parts`, as required by PNG chunks.
fn crc32(parts: &[&[u8]]) -> u32 {
    let mut table = [0_u32; 256];
    for (n, slot) in table.iter_mut().enumerate() {
        let mut c = n as u32;
        for _ in 0..8 {
            c = if c & 1 == 1 {
                0xedb8_8320 ^ (c >> 1)
            } else {
                c >> 1
            };
        }
        *slot = c;
    }
    let mut crc = 0xffff_ffff_u32;
    for part in parts {
        for &byte in *part {
            crc = table[((crc ^ u32::from(byte)) & 0xff) as usize] ^ (crc >> 8);
        }
    }
    crc ^ 0xffff_ffff
}

/// Wraps `raw` in a zlib stream of uncompressed (stored) deflate blocks.
fn zlib_stored(raw: &[u8]) -> Vec<u8> {
    const BLOCK: usize = 65_535;
    let mut out = Vec::with_capacity(raw.len() + raw.len() / BLOCK * 5 + 16);
    out.extend_from_slice(&[0x78, 0x01]);
    if raw.is_empty() {
        out.extend_from_slice(&[1, 0, 0, 0xff, 0xff]);
    }
    let mut blocks = raw.chunks(BLOCK).peekable();
    while let Some(block) = blocks.next() {
        out.push(u8::from(blocks.peek().is_none()));
        let len = block.len() as u16;
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&(!len).to_le_bytes());
        out.extend_from_slice(block);
    }
    let (mut a, mut b) = (1_u32, 0_u32);
    for &byte in raw {
        a = (a + u32::from(byte)) % 65_521;
        b = (b + a) % 65_521;
    }
    out.extend_from_slice(&((b << 16) | a).to_be_bytes());
    out
}

/// Dependency-free 8-bit RGBA PNG encoder for `--snap` (tightly packed, top row first).
pub(crate) fn encode_png(width: u32, height: u32, rgba: &[u8]) -> Result<Vec<u8>, String> {
    let row = width as usize * 4;
    if row == 0 || rgba.len() != row * height as usize {
        return Err(format!(
            "expected {width}x{height} RGBA8 ({} bytes), got {}",
            row * height as usize,
            rgba.len()
        ));
    }
    let mut raw = Vec::with_capacity((row + 1) * height as usize);
    for line in rgba.chunks_exact(row) {
        raw.push(0);
        raw.extend_from_slice(line);
    }
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.extend_from_slice(&[8, 6, 0, 0, 0]);
    let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
    for (tag, data) in [
        (*b"IHDR", ihdr),
        (*b"IDAT", zlib_stored(&raw)),
        (*b"IEND", Vec::new()),
    ] {
        png.extend_from_slice(&(data.len() as u32).to_be_bytes());
        png.extend_from_slice(&tag);
        png.extend_from_slice(&data);
        png.extend_from_slice(&crc32(&[&tag, &data]).to_be_bytes());
    }
    Ok(png)
}
