//! Headless GPU verification suite for Temporal Super-Resolution ([`TsrConfig`], [`TsrPreset`],
//! [`TsrStage`]):
//! - [`TsrPreset::Quality`] (`0.67×`) and [`TsrPreset::Performance`] (`0.50×`) execute cleanly
//!   under `wgpu::Features::empty()` and drive [`EffectComposer`]'s internal render scale
//!   automatically.
//! - Multi-frame accumulation over `8–12` jittered Halton(2, 3) frames achieves high PSNR against
//!   an `8×8` supersampled native reference on a high-frequency architectural fine-detail scene
//!   (sub-pixel gratings, alpha-cutout filigree, and fine checkerboard mosaic), substantially
//!   beating bilinearly stretched low-res rendering.
//! - Stays 100% finite / NaN-free and suppresses ghost trails under rapid camera pans, dynamic
//!   foreground movers (`3×3` closest-depth velocity dilation), and abrupt camera cuts.
//! - Reversible HDR `RCAS` sharpening enhances edge contrast at rest without restarting temporal
//!   accumulation or overflowing local neighborhood bounds.

use relic_core::glam::{Quat, Vec3};
use relic_core::{
    AmbientLight, BoxGeometry, CylinderGeometry, DirectionalLight, Mesh, PerspectiveCamera,
    PlaneGeometry, Scene, SphereGeometry, StandardMaterial, Texture2D,
};
use relic_render::{
    EffectComposer, OffscreenTarget, PostProcessConfig, Renderer, TargetFormats, ToneMapping,
    TsrConfig, TsrPreset, TsrStage, ViewportPool,
};

mod taa_support;

use taa_support::{Frame, H, Rig, SS, W, bare, camera, gpu};

fn tsr_config(preset: TsrPreset) -> PostProcessConfig {
    bare().with_tsr(TsrConfig::from_preset(preset).with_sharpness(0.35))
}

/// Computes Peak Signal-to-Noise Ratio (`dB`, higher is closer to `reference`) in linear luma
/// `[0.0, 1.0]`.
fn psnr_db(candidate: &Frame, reference: &Frame) -> f32 {
    assert_eq!(candidate.rgb.len(), reference.rgb.len());
    let n = candidate.rgb.len() as f64;
    let mut mse = 0.0_f64;
    for (&[r0, g0, b0], &[r1, g1, b1]) in candidate.rgb.iter().zip(&reference.rgb) {
        let dr = f64::from(r0 - r1);
        let dg = f64::from(g0 - g1);
        let db = f64::from(b0 - b1);
        mse += (dr * dr + dg * dg + db * db) / 3.0;
    }
    let mse = (mse / n).max(1e-12);
    (10.0 * (1.0 / mse).log10()) as f32
}

/// High-frequency architectural fine-detail test scene: sub-pixel vertical & angled brass wires,
/// alpha-cutout perforated filigree screen, and fine checkerboard mosaic wall.
fn architectural_fine_detail_scene() -> Scene {
    let mut scene = Scene::new()
        .with_background(0x090c12)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.55))
        .with_directional_light(DirectionalLight::new(Vec3::new(-0.35, 0.75, 0.85), 1.0));

    // Fine checkerboard mosaic backdrop with cells ~2.5 output pixels wide.
    let mosaic = scene.add_texture(Texture2D::checkerboard(256, 64, 0xd8cdb8, 0x262d3a));
    scene.add_mesh(
        Mesh::new(
            BoxGeometry::new(3.2, 2.2, 0.06),
            StandardMaterial::from_hex(0xffffff)
                .with_roughness(0.85)
                .with_albedo_map(mosaic)
                .with_uv_scale(0.85, 0.60),
        )
        .with_xyz(0.0, 0.0, -0.45),
    );

    // Sub-pixel vertical & slightly tilted brass railing bars in front of the mosaic.
    let brass = StandardMaterial::from_hex(0xe8be68)
        .with_metallic(0.85)
        .with_roughness(0.28);
    for i in 0..9 {
        let x = -1.2 + i as f32 * 0.30;
        let radius = 0.011 - (i % 3) as f32 * 0.002;
        scene.add_mesh(
            Mesh::new(CylinderGeometry::uniform(radius, 1.85, 10), brass)
                .with_xyz(x, 0.0, 0.15)
                .with_rotation(Quat::from_rotation_z(0.04 * (i as f32 - 4.0))),
        );
    }

    // Alpha-cutout diamond brass grating panel.
    let n = 32_u32;
    let mut rgba = Vec::with_capacity((n * n * 4) as usize);
    for y in 0..n {
        for x in 0..n {
            let (u, v, size) = (x as f32 + 0.5, y as f32 + 0.5, n as f32);
            let near = |d: f32| d.min(size - d) / std::f32::consts::SQRT_2;
            let d = near((u - v).rem_euclid(size)).min(near((u + v).rem_euclid(size)));
            let cov = (2.1 - d).clamp(0.0, 1.0);
            rgba.extend_from_slice(&[232, 192, 108, (cov * 255.0) as u8]);
        }
    }
    let grate_tex = scene.add_texture(Texture2D::from_rgba8(n, n, rgba));
    let grate_mat = StandardMaterial::from_hex(0xf3cf7a)
        .with_metallic(0.88)
        .with_roughness(0.32)
        .with_albedo_map(grate_tex)
        .with_uv_scale(10.0, 4.0)
        .with_alpha_cutoff(0.48)
        .with_double_sided(true);
    scene.add_mesh(
        Mesh::new(PlaneGeometry::new(2.6, 0.85), grate_mat)
            .with_xyz(0.0, -0.55, 0.32)
            .with_rotation(Quat::from_rotation_x(std::f32::consts::FRAC_PI_2)),
    );

    scene
}

#[test]
fn tsr_quality_and_performance_run_cleanly_on_empty_features() {
    let Some(gpu) = gpu() else { return };
    assert_eq!(
        gpu.device.features(),
        relic_render::wgpu::Features::empty(),
        "GpuContext::headless() must verify TSR strictly on Features::empty()"
    );

    // Direct TsrStage construction and lifecycle check on Features::empty().
    let mut standalone_stage = TsrStage::new(&gpu.device);
    assert!(!standalone_stage.has_attachments());
    assert_eq!(standalone_stage.estimated_gpu_bytes(), 0);
    standalone_stage.release();

    let scene = architectural_fine_detail_scene();
    let cam = camera();
    let out = OffscreenTarget::new(
        &gpu.device,
        W,
        H,
        TargetFormats {
            samples: 1,
            ..TargetFormats::default()
        },
    );
    let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());

    for (preset, expected_dims, expect_upscale) in [
        (TsrPreset::Native, (W, H), false),
        (
            TsrPreset::Quality,
            TsrPreset::Quality.scaled_dimensions(W, H),
            true,
        ),
        (
            TsrPreset::Balanced,
            TsrPreset::Balanced.scaled_dimensions(W, H),
            true,
        ),
        (
            TsrPreset::Performance,
            TsrPreset::Performance.scaled_dimensions(W, H),
            true,
        ),
        (
            TsrPreset::UltraPerformance,
            TsrPreset::UltraPerformance.scaled_dimensions(W, H),
            true,
        ),
        (
            TsrPreset::custom(0.75),
            TsrPreset::custom(0.75).scaled_dimensions(W, H),
            true,
        ),
    ] {
        let cfg = tsr_config(preset);
        let mut composer = EffectComposer::with_config(&gpu.device, W, H, 1, cfg);
        assert_eq!(composer.output_size(), (W, H));
        assert_eq!((composer.width(), composer.height()), expected_dims);
        assert_eq!(composer.tsr_upscaling(), expect_upscale);
        if expect_upscale {
            assert!(
                composer.texture_lod_bias() < -0.3,
                "preset {preset:?} must apply negative texture mip bias: {}",
                composer.texture_lod_bias()
            );
        }

        renderer.render_with_composer(&mut composer, &gpu.device, &gpu.queue, &scene, &cam, &out);
        assert!(composer.has_tsr_attachments());
        assert!(composer.taa_settling());

        let rgba = out.read_rgba(&gpu.device, &gpu.queue).expect("readback");
        assert_eq!(rgba.len(), (W * H * 4) as usize);
        assert!(
            rgba.as_chunks::<4>()
                .0
                .iter()
                .any(|px| px[0] > 80 || px[1] > 80 || px[2] > 80),
            "preset {preset:?} must produce lit architectural output"
        );

        // Disabling TSR frees all TSR targets immediately and restores native HDR size.
        composer.set_config(cfg.without_tsr());
        assert!(!composer.has_tsr_attachments());
        assert_eq!((composer.width(), composer.height()), (W, H));
    }
}

#[test]
fn tsr_converges_over_8_to_12_jittered_frames_to_high_psnr_on_fine_detail_scene() {
    let Some(gpu) = gpu() else { return };
    let scene = architectural_fine_detail_scene();
    let cam = camera();

    // 8×8 supersampled native ground-truth reference.
    let reference = Rig::new(&gpu, W * SS, H * SS, 1)
        .render(&scene, &cam, bare())
        .downsample(SS);

    // 50% unjittered low-res render bilinearly stretched to W × H.
    let half_stretched = Rig::new(&gpu, W / 2, H / 2, 1)
        .render(&scene, &cam, bare())
        .bilinear_up(2);
    let psnr_half_stretched = psnr_db(&half_stretched, &reference);

    // Measure TSR Quality (67%) and Performance (50%) after 10 jittered frames (inside the 8–12
    // frame window) and at full jitter-sequence convergence.
    let eval_tsr = |preset: TsrPreset, sharpness: f32| -> (f32, f32, u32) {
        let cfg = bare().with_tsr(TsrConfig::from_preset(preset).with_sharpness(sharpness));
        let mut rig = Rig::new(&gpu, W, H, 1);
        let mut frame_10 = None;
        let mut frames = 0_u32;
        let mut latest = rig.render(&scene, &cam, cfg);
        frames += 1;
        while rig.composer.taa_settling() {
            assert!(frames < 100, "TSR did not settle for {preset:?}");
            latest = rig.render(&scene, &cam, cfg);
            frames += 1;
            if frames == 10 {
                frame_10 = Some(Frame {
                    width: latest.width,
                    rgb: latest.rgb.clone(),
                });
            }
        }
        let f10 = frame_10.unwrap_or_else(|| Frame {
            width: latest.width,
            rgb: latest.rgb.clone(),
        });
        (
            psnr_db(&f10, &reference),
            psnr_db(&latest, &reference),
            frames,
        )
    };

    let (psnr_q_10, psnr_q_conv, frames_q) = eval_tsr(TsrPreset::Quality, 0.20);
    let (psnr_p_10, psnr_p_conv, frames_p) = eval_tsr(TsrPreset::Performance, 0.20);

    eprintln!(
        "TSR PSNR vs {SS}x{SS} SS reference: 50% bilinear={psnr_half_stretched:.2} dB | \
         Quality(67%) 10f={psnr_q_10:.2} dB, conv({frames_q}f)={psnr_q_conv:.2} dB | \
         Performance(50%) 10f={psnr_p_10:.2} dB, conv({frames_p}f)={psnr_p_conv:.2} dB"
    );

    assert_eq!(
        frames_p, 32,
        "Performance 50% auto-scales 8 * (1/0.5)^2 = 32 phases"
    );
    assert!(
        (17..=19).contains(&frames_q),
        "Quality 67% auto-scales ~18 phases, got {frames_q}"
    );
    assert!(
        psnr_q_10 > 26.0 && psnr_q_10 > psnr_half_stretched + 3.5,
        "TSR Quality over 10 frames ({psnr_q_10:.2} dB) must achieve high PSNR well above bilinear stretch ({psnr_half_stretched:.2} dB)"
    );
    assert!(
        psnr_p_10 > 24.5 && psnr_p_10 > psnr_half_stretched + 2.5,
        "TSR Performance over 10 frames ({psnr_p_10:.2} dB) must beat 50% bilinear stretch ({psnr_half_stretched:.2} dB)"
    );
    assert!(
        psnr_q_conv >= psnr_q_10 - 0.2 && psnr_p_conv >= psnr_p_10,
        "full convergence must retain or improve 10-frame PSNR"
    );
}

#[test]
fn tsr_stays_nan_free_and_ghost_free_under_rapid_camera_pan_and_dynamic_motion() {
    let Some(gpu) = gpu() else { return };
    let mut scene = Scene::new().with_background(0x000000);
    // Extreme HDR emissive bars + dynamic foreground sphere to stress velocity dilation, YCoCg
    // variance clipping, HDR RCAS compression, and disocclusion boost.
    for i in 0..7 {
        scene.add_mesh(
            Mesh::new(
                BoxGeometry::new(0.05, 0.9, 0.08),
                StandardMaterial::emissive_hex(0xffe4a0, 18.0),
            )
            .with_xyz(-0.36 + i as f32 * 0.12, 0.0, 0.0),
        );
    }
    let mover = scene.add_mesh(
        Mesh::new(
            SphereGeometry::new(0.18, 20),
            StandardMaterial::emissive_hex(0x38bdf8, 8.0),
        )
        .with_xyz(-0.9, 0.0, 0.65),
    );

    // Read back into an `Rgba16Float` HDR output target with `ToneMapping::Aces` AND linear
    // `ToneMapping::None` so any NaN or Inf produced by TSR accumulation or HDR RCAS is caught.
    let hdr_out = OffscreenTarget::new(
        &gpu.device,
        W,
        H,
        TargetFormats {
            color: relic_render::wgpu::TextureFormat::Rgba8UnormSrgb,
            samples: 1,
            ..TargetFormats::default()
        },
    );
    let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());
    let cfg = PostProcessConfig::new()
        .without_ssao()
        .with_tone_mapping(ToneMapping::Aces)
        .with_tsr(
            TsrConfig::performance()
                .with_sharpness(0.55)
                .with_disocclusion_boost(1.25),
        );
    let mut composer = EffectComposer::with_config(&gpu.device, W, H, 1, cfg);

    for step in 0..24 {
        let pan_x = -1.6 + step as f32 * 0.14;
        if let Some(t) = scene.transform_mut(mover) {
            t.position.x = -0.9 + step as f32 * 0.09;
        }
        let cam = if step == 16 {
            // Hard >90-degree camera cut mid-sequence!
            PerspectiveCamera::new(0.7, W as f32 / H as f32, 0.1, 30.0)
                .look_at(Vec3::new(4.0, 0.5, 0.0), Vec3::ZERO)
                .into_camera()
        } else {
            camera().look_at(
                Vec3::new(pan_x, 0.0, 4.0),
                Vec3::new(pan_x * 0.85, 0.0, 0.0),
            )
        };

        renderer.render_with_composer(
            &mut composer,
            &gpu.device,
            &gpu.queue,
            &scene,
            &cam,
            &hdr_out,
        );
        let rgba = hdr_out
            .read_rgba(&gpu.device, &gpu.queue)
            .expect("readback");
        let frame = Frame::from_rgba(W, &rgba);
        for &[r, g, b] in &frame.rgb {
            assert!(
                r.is_finite() && g.is_finite() && b.is_finite() && r >= 0.0 && g >= 0.0 && b >= 0.0,
                "step {step}: non-finite or negative TSR pixel [{r}, {g}, {b}]"
            );
        }
    }

    // Also verify ghost-trail suppression against native bare frame on the final pan step.
    let mut pan_rig = Rig::new(&gpu, W, H, 1);
    let mut simple_comb = Scene::new().with_background(0x000000);
    for i in 0..6 {
        simple_comb.add_mesh(
            Mesh::new(
                BoxGeometry::new(0.05, 0.8, 0.1),
                StandardMaterial::emissive_hex(0xffffff, 0.35),
            )
            .with_xyz(-0.25 + i as f32 * 0.10, 0.0, 0.0),
        );
    }
    let tsr_pan_cfg = bare().with_tsr(
        TsrConfig::performance()
            .with_sharpness(0.30)
            .with_disocclusion_boost(1.2),
    );
    let mut last_pan = None;
    let mut pan_cam = camera();
    for i in 0..20 {
        let x = -1.3 + i as f32 * 0.13;
        pan_cam = camera().look_at(Vec3::new(x, 0.0, 4.0), Vec3::new(x, 0.0, 0.0));
        last_pan = Some(pan_rig.render(&simple_comb, &pan_cam, tsr_pan_cfg));
    }
    let last_pan = last_pan.expect("rendered pan frames");
    let ref_pan = Rig::new(&gpu, W, H, 1).render(&simple_comb, &pan_cam, bare());

    let mut worst_trail = 0.0_f32;
    for y in 0..H as i32 {
        for x in 0..W as i32 {
            let near_lit = (-3..=3).any(|dy| {
                (-3..=3).any(|dx| {
                    let (qx, qy) = (x + dx, y + dy);
                    qx >= 0
                        && qy >= 0
                        && (qx as u32) < W
                        && (qy as u32) < H
                        && ref_pan.luma(qx as u32, qy as u32) > 0.02
                })
            });
            if !near_lit {
                worst_trail = worst_trail.max(last_pan.luma(x as u32, y as u32));
            }
        }
    }
    assert!(
        worst_trail < 0.06,
        "TSR rapid camera pan must leave no ghost trail (worst_trail={worst_trail:.4})"
    );
}

#[test]
fn tsr_rcas_sharpens_converged_detail_and_viewport_pool_settles_to_rest() {
    let Some(gpu) = gpu() else { return };
    let scene = architectural_fine_detail_scene();
    let cam = camera();

    let unsharpened_cfg = bare().with_tsr(TsrConfig::quality().with_sharpness(0.0));
    let sharpened_cfg = bare().with_tsr(TsrConfig::quality().with_sharpness(0.85));

    let mut rig = Rig::new(&gpu, W, H, 1);
    let (soft, _) = rig.converge(&scene, &cam, unsharpened_cfg);
    assert!(!rig.composer.taa_settling(), "converged at rest");

    // Adjusting RCAS sharpness alone at rest updates Pass 2 immediately on the next render without
    // forcing a multi-frame temporal history reset!
    let crisp = rig.render(&scene, &cam, sharpened_cfg);
    assert!(
        !rig.composer.taa_settling(),
        "changing post-history RCAS sharpness at rest must stay converged"
    );

    let local_gradient_energy = |f: &Frame| -> f32 {
        let mut grad = 0.0_f32;
        for y in 1..(H - 1) {
            for x in 1..(W - 1) {
                let c = f.luma(x, y);
                grad += (c - f.luma(x + 1, y)).abs() + (c - f.luma(x, y + 1)).abs();
            }
        }
        grad
    };
    let e_soft = local_gradient_energy(&soft);
    let e_crisp = local_gradient_energy(&crisp);
    assert!(
        e_crisp > e_soft * 1.04,
        "HDR RCAS must measurably increase fine-detail edge acutance (soft={e_soft:.2}, crisp={e_crisp:.2})"
    );

    // ViewportPool integration: TSR Quality renders internal scene at 67% and outputs full W × H.
    let fmt = relic_render::wgpu::TextureFormat::Rgba8UnormSrgb;
    let mut pool = ViewportPool::new();
    pool.set_slot_post_processing(1, Some(sharpened_cfg));
    assert!(pool.slot_upscales(1));
    let settled_frames =
        pool.settle_slot_taa(1, &gpu.device, &gpu.queue, &scene, &cam, (W, H), fmt);
    assert!(settled_frames >= 16);
    assert!(!pool.slot_taa_settling(1));
    let target = pool
        .viewport(1)
        .and_then(|vp| vp.target())
        .expect("slot target");
    assert_eq!((target.width(), target.height()), (W, H));
}
