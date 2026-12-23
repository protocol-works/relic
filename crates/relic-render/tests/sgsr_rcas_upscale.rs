//! Metal / portable GPU verification for single-pass directional edge-aware spatial upscaling
//! (`SGSR 1`-style 12-tap structure-tensor Lanczos2) and anti-ringing contrast-adaptive sharpening
//! (`FSR RCAS`: [`UpscaleFilter`], [`UpscaleConfig`], [`SpatialUpscalePass`]).
//!
//! Skips cleanly when no headless GPU adapter is available.

use relic_core::glam::{Quat, Vec3};
use relic_core::{
    BoxGeometry, DirectionalLight, Mesh, OrthographicCamera, PerspectiveCamera, Points,
    PointsMaterial, Scene, StandardMaterial, Texture2D,
};
use relic_render::{
    BloomConfig, DEFAULT_UPSCALE_SHARPNESS, EffectComposer, GpuContext, OffscreenTarget,
    OutlineConfig, PostProcessConfig, Renderer, SpatialUpscalePass, SsaoConfig, TargetFormats,
    ToneMapping, UpscaleConfig, UpscaleFilter, ViewportPool,
};

fn luma_u8(px: &[u8]) -> f64 {
    0.2126 * f64::from(px[0]) + 0.7152 * f64::from(px[1]) + 0.0722 * f64::from(px[2])
}

/// Mean squared perceptual gradient energy (`gx^2 + gy^2`) measuring high-frequency edge acutance.
fn gradient_energy(rgba: &[u8], width: u32, height: u32) -> f64 {
    let (w, h) = (width as usize, height as usize);
    if w < 3 || h < 3 {
        return 0.0;
    }
    let mut sum = 0.0_f64;
    let mut count = 0_usize;
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let at =
                |px: usize, py: usize| luma_u8(&rgba[(py * w + px) * 4..(py * w + px) * 4 + 4]);
            let gx = at(x + 1, y) - at(x - 1, y);
            let gy = at(x, y + 1) - at(x, y - 1);
            sum += gx * gx + gy * gy;
            count += 1;
        }
    }
    sum / (count.max(1) as f64)
}

fn upload_rgba8_texture(
    gpu: &GpuContext,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
    pixels: &[u8],
) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("test-sgsr-src"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    gpu.queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        pixels,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(width * 4),
            rows_per_image: Some(height),
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    (tex, view)
}

#[test]
fn sgsr_rcas_beats_bilinear_sharpness_at_50_and_67_percent_with_zero_overshoot_or_nan() {
    let Ok(gpu) = GpuContext::headless() else {
        return;
    };
    let mut pass = SpatialUpscalePass::new(&gpu.device);
    let format = wgpu::TextureFormat::Rgba8Unorm;
    let (dst_w, dst_h) = (192_u32, 144_u32);
    let dst = OffscreenTarget::new_color_only(&gpu.device, dst_w, dst_h, format);

    for (scale_label, src_w, src_h) in [("50%", 96_u32, 72_u32), ("67%", 128_u32, 96_u32)] {
        // 1) Bounded diagonal step edge `[52, 204]`: verify STRICT zero ringing and zero overshoot
        //    across `sharpness = 0.0`, `DEFAULT_UPSCALE_SHARPNESS` (`0.45`), and `1.0`, while
        //    producing steeper edge gradient energy than bilinear interpolation.
        let (lo, hi) = (52_u8, 204_u8);
        let mut step_pixels = vec![0_u8; (src_w * src_h * 4) as usize];
        for y in 0..src_h {
            for x in 0..src_w {
                // Smooth 1-texel anti-aliased 32-degree diagonal step edge within [lo, hi].
                let signed = (x as f32) * 0.53 - (y as f32) * 0.85 + (src_h as f32) * 0.30;
                let t = (signed + 0.5).clamp(0.0, 1.0);
                let v = (f32::from(lo) + t * f32::from(hi - lo)).round() as u8;
                let i = ((y * src_w + x) * 4) as usize;
                step_pixels[i] = v;
                step_pixels[i + 1] = v;
                step_pixels[i + 2] = v;
                step_pixels[i + 3] = 255;
            }
        }
        let (_step_tex, step_view) = upload_rgba8_texture(&gpu, src_w, src_h, format, &step_pixels);

        let run_cfg =
            |pass: &mut SpatialUpscalePass, view: &wgpu::TextureView, cfg: UpscaleConfig| {
                let mut enc = gpu.device.create_command_encoder(&Default::default());
                pass.encode(
                    &gpu.device,
                    &gpu.queue,
                    &mut enc,
                    view,
                    (src_w, src_h),
                    cfg,
                    &dst,
                );
                gpu.queue.submit([enc.finish()]);
                dst.read_rgba(&gpu.device, &gpu.queue).expect("readback")
            };

        let bilin_step = run_cfg(&mut pass, &step_view, UpscaleConfig::bilinear());
        for sharpness in [0.0_f32, DEFAULT_UPSCALE_SHARPNESS, 1.0_f32] {
            let sgsr_step = run_cfg(
                &mut pass,
                &step_view,
                UpscaleConfig::spatial_edge(sharpness),
            );
            for px in sgsr_step.as_chunks::<4>().0 {
                for &ch in &px[..3] {
                    // Allow at most 1 LSB of 8-bit fixed-point target rounding, zero ringing!
                    assert!(
                        ch >= lo.saturating_sub(1) && ch <= hi.saturating_add(1),
                        "{scale_label} sharpness={sharpness}: overshoot/ringing channel={ch} outside [{lo}, {hi}]"
                    );
                }
                assert_eq!(px[3], 255);
            }
            let e_bilin = gradient_energy(&bilin_step, dst_w, dst_h);
            let e_sgsr = gradient_energy(&sgsr_step, dst_w, dst_h);
            eprintln!(
                "[Metal GPU] {scale_label} diagonal step sharpness={sharpness:.2}: bilinear={e_bilin:.2}, SGSR+RCAS={e_sgsr:.2} (+{:.1}%)",
                (e_sgsr / e_bilin - 1.0) * 100.0
            );
            assert!(
                e_sgsr > e_bilin * 1.12,
                "{scale_label} sharpness={sharpness}: SGSR+RCAS diagonal edge gradient energy ({e_sgsr:.2}) must beat bilinear ({e_bilin:.2})"
            );
        }

        // 2) High-frequency multi-orientation bars + fine diagonal stripes chart: verify markedly
        //    higher high-frequency sharpness than bilinear stretch with zero NaN/clipping.
        let mut hf_pixels = vec![0_u8; (src_w * src_h * 4) as usize];
        for y in 0..src_h {
            for x in 0..src_w {
                let diag = ((x as f32 * 0.9 + y as f32 * 0.7).sin() * 0.5 + 0.5).clamp(0.0, 1.0);
                let bars = if ((x / 2) + (y / 3)) % 2 == 0 {
                    0.82_f32
                } else {
                    0.22_f32
                };
                let v_f = (40.0 + 175.0 * (0.55 * diag + 0.45 * bars)).clamp(40.0, 215.0);
                let i = ((y * src_w + x) * 4) as usize;
                hf_pixels[i] = v_f.round() as u8;
                hf_pixels[i + 1] = (v_f * 0.92).round() as u8;
                hf_pixels[i + 2] = (v_f * 0.78).round() as u8;
                hf_pixels[i + 3] = 255;
            }
        }
        let (_hf_tex, hf_view) = upload_rgba8_texture(&gpu, src_w, src_h, format, &hf_pixels);
        let hf_bilin = run_cfg(&mut pass, &hf_view, UpscaleConfig::bilinear());
        let hf_sgsr = run_cfg(&mut pass, &hf_view, UpscaleConfig::new());

        let hf_e_bilin = gradient_energy(&hf_bilin, dst_w, dst_h);
        let hf_e_sgsr = gradient_energy(&hf_sgsr, dst_w, dst_h);
        assert!(
            hf_e_sgsr > hf_e_bilin * 1.25,
            "{scale_label}: SGSR+RCAS high-frequency detail sharpness ({hf_e_sgsr:.2}) must significantly exceed bilinear ({hf_e_bilin:.2})"
        );
    }

    // 3) End-to-end 3D Scene + EffectComposer verification at 50% and 67% render scale vs bilinear.
    let (out_w, out_h) = (240_u32, 180_u32);
    let mut scene = Scene::new()
        .with_background(0x0b0f18)
        .with_directional_light(DirectionalLight::new(Vec3::new(-0.5, 0.9, 0.6), 2.6));
    let tex_id = scene.add_texture(Texture2D::checkerboard(64, 16, 0xe1c680, 0x2e3a54));
    scene.add_mesh(
        Mesh::new(
            BoxGeometry::new(2.2, 1.5, 0.3),
            StandardMaterial::from_hex(0xffffff)
                .with_albedo_map(tex_id)
                .with_roughness(0.55),
        )
        .with_rotation(Quat::from_rotation_z(0.42)),
    );
    let camera = PerspectiveCamera::new(0.75, out_w as f32 / out_h as f32, 0.1, 30.0)
        .look_at(Vec3::new(0.0, 0.2, 3.3), Vec3::ZERO)
        .into_camera();

    let base_post = PostProcessConfig::new()
        .with_ssao(SsaoConfig::disabled())
        .with_bloom(BloomConfig::disabled())
        .with_tone_mapping(ToneMapping::Aces);
    let out_target =
        OffscreenTarget::new(&gpu.device, out_w, out_h, TargetFormats::single_sample());
    let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());

    for scale in [0.50_f32, 0.67_f32] {
        let mut comp_bilin = EffectComposer::with_config(
            &gpu.device,
            out_w,
            out_h,
            4,
            base_post.with_upscale(UpscaleConfig::bilinear()),
        );
        comp_bilin.set_render_scale(scale);
        renderer.render_with_composer(
            &mut comp_bilin,
            &gpu.device,
            &gpu.queue,
            &scene,
            &camera,
            &out_target,
        );
        let rgba_bilin = out_target
            .read_rgba(&gpu.device, &gpu.queue)
            .expect("readback");

        let mut comp_sgsr = EffectComposer::with_config(
            &gpu.device,
            out_w,
            out_h,
            4,
            base_post.with_upscale(UpscaleConfig::new()),
        );
        comp_sgsr.set_render_scale(scale);
        renderer.render_with_composer(
            &mut comp_sgsr,
            &gpu.device,
            &gpu.queue,
            &scene,
            &camera,
            &out_target,
        );
        assert!(comp_sgsr.spatial_upscaling());
        assert!(comp_sgsr.texture_lod_bias() < -0.5);
        let rgba_sgsr = out_target
            .read_rgba(&gpu.device, &gpu.queue)
            .expect("readback");

        let e_bilin = gradient_energy(&rgba_bilin, out_w, out_h);
        let e_sgsr = gradient_energy(&rgba_sgsr, out_w, out_h);
        eprintln!(
            "[Metal GPU] 3D EffectComposer scale={scale:.2}: bilinear={e_bilin:.2}, SGSR+RCAS={e_sgsr:.2} (+{:.1}%)",
            (e_sgsr / e_bilin - 1.0) * 100.0
        );
        assert!(
            e_sgsr > e_bilin * 1.18,
            "3D scene scale={scale}: EffectComposer SGSR+RCAS sharpness ({e_sgsr:.2}) must beat bilinear ({e_bilin:.2})"
        );
    }
}

#[test]
fn native_100_percent_scale_with_zero_sharpness_is_exact_passthrough_and_rcas_sharpens() {
    let Ok(gpu) = GpuContext::headless() else {
        return;
    };
    let (w, h) = (96_u32, 72_u32);
    let format = wgpu::TextureFormat::Rgba8Unorm;
    let mut src_pixels = vec![0_u8; (w * h * 4) as usize];
    for y in 0..h {
        for x in 0..w {
            let i = ((y * w + x) * 4) as usize;
            let pattern = if ((x / 2) + (y / 2)) % 2 == 0 {
                165_u8
            } else {
                90_u8
            };
            src_pixels[i] = pattern.wrapping_add((x % 17) as u8);
            src_pixels[i + 1] = pattern;
            src_pixels[i + 2] = pattern.saturating_sub((y % 13) as u8);
            src_pixels[i + 3] = 255;
        }
    }
    let (_src_tex, src_view) = upload_rgba8_texture(&gpu, w, h, format, &src_pixels);
    let dst = OffscreenTarget::new_color_only(&gpu.device, w, h, format);
    let mut pass = SpatialUpscalePass::new(&gpu.device);

    // 1) Standalone `SpatialUpscalePass` at 100% scale with `sharpness == 0.0` must be bit-exact.
    for filter in [
        UpscaleFilter::None,
        UpscaleFilter::Bilinear,
        UpscaleFilter::SpatialEdge,
    ] {
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        pass.encode(
            &gpu.device,
            &gpu.queue,
            &mut enc,
            &src_view,
            (w, h),
            UpscaleConfig::disabled()
                .with_filter(filter)
                .with_sharpness(0.0),
            &dst,
        );
        gpu.queue.submit([enc.finish()]);
        let got = dst.read_rgba(&gpu.device, &gpu.queue).expect("readback");
        assert_eq!(
            got, src_pixels,
            "100% native scale with sharpness == 0.0 ({filter:?}) must be exact bit-for-bit pass-through"
        );
    }

    // 2) Increasing `sharpness` at 100% native scale increases local contrast monotonically.
    let eval_sharp = |pass: &mut SpatialUpscalePass, s: f32| {
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        pass.encode(
            &gpu.device,
            &gpu.queue,
            &mut enc,
            &src_view,
            (w, h),
            UpscaleConfig::sharpen_only(s),
            &dst,
        );
        gpu.queue.submit([enc.finish()]);
        let rgba = dst.read_rgba(&gpu.device, &gpu.queue).expect("readback");
        gradient_energy(&rgba, w, h)
    };
    let e0 = eval_sharp(&mut pass, 0.0);
    let e_mid = eval_sharp(&mut pass, 0.45);
    let e_hi = eval_sharp(&mut pass, 0.95);
    assert!(
        e_mid > e0 * 1.15 && e_hi > e_mid * 1.10,
        "native RCAS must sharpen monotonically: e0={e0:.2}, e_mid={e_mid:.2}, e_hi={e_hi:.2}"
    );

    // 3) `EffectComposer` at 100% native scale (`render_scale == 1.0`, `sharpness == 0.0`) must
    //    skip the spatial upscale stage completely (zero extra targets, bit-identical output).
    let mut scene = Scene::new()
        .with_background(0x101824)
        .with_directional_light(DirectionalLight::new(Vec3::new(0.4, 0.8, 0.5), 2.2));
    scene.add_mesh(
        Mesh::new(
            BoxGeometry::cube(1.1),
            StandardMaterial::from_hex(0xe29743).with_roughness(0.35),
        )
        .with_rotation(Quat::from_rotation_y(0.6)),
    );
    let cam = PerspectiveCamera::new(0.8, w as f32 / h as f32, 0.1, 20.0)
        .look_at(Vec3::new(0.0, 0.8, 2.8), Vec3::ZERO)
        .into_camera();
    let out = OffscreenTarget::new(&gpu.device, w, h, TargetFormats::single_sample());
    let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());
    let base_cfg = PostProcessConfig::new();

    let mut comp_ref = EffectComposer::with_config(&gpu.device, w, h, 4, base_cfg);
    renderer.render_with_composer(&mut comp_ref, &gpu.device, &gpu.queue, &scene, &cam, &out);
    let ref_rgba = out.read_rgba(&gpu.device, &gpu.queue).expect("readback");

    let mut comp_native_sgsr = EffectComposer::with_config(
        &gpu.device,
        w,
        h,
        4,
        base_cfg.with_upscale(UpscaleConfig::spatial_edge(0.0)),
    );
    renderer.render_with_composer(
        &mut comp_native_sgsr,
        &gpu.device,
        &gpu.queue,
        &scene,
        &cam,
        &out,
    );
    let native_sgsr_rgba = out.read_rgba(&gpu.device, &gpu.queue).expect("readback");
    assert!(!comp_native_sgsr.upscaling());
    assert!(!comp_native_sgsr.has_spatial_upscale_attachments());
    assert_eq!(
        native_sgsr_rgba, ref_rgba,
        "EffectComposer at 100% scale with sharpness == 0.0 must be bit-identical to disabled"
    );
}

#[test]
fn viewport_pool_spatial_upscale_rests_immediately_and_preserves_pixel_outlines_and_points() {
    let Ok(gpu) = GpuContext::headless() else {
        return;
    };
    let (w, h) = (192_u32, 144_u32);
    let mut scene = Scene::new().with_background(0x000000);
    let slab = scene.add_mesh(
        Mesh::new(
            BoxGeometry::new(1.2, 0.8, 0.1),
            StandardMaterial::emissive_hex(0x000000, 0.0),
        )
        .with_rotation(Quat::from_rotation_z(0.28)),
    );
    scene.set_outlined_nodes([slab]);
    scene.add_points(Points::new(
        vec![Vec3::new(-0.9, 0.6, 0.0), Vec3::new(0.9, -0.6, 0.0)],
        PointsMaterial::new([1.0, 1.0, 1.0], 6.0).with_size_attenuation(false),
    ));
    let cam = OrthographicCamera::new(2.2, w as f32 / h as f32, 0.1, 10.0)
        .look_at(Vec3::new(0.0, 0.0, 4.0), Vec3::ZERO)
        .into_camera();

    let post_native = PostProcessConfig::new()
        .without_ssao()
        .without_bloom()
        .with_tone_mapping(ToneMapping::None)
        .with_outline(OutlineConfig::from_linear([1.0, 1.0, 1.0], 2.5));
    let post_sgsr = post_native.with_upscale(UpscaleConfig::new());

    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let mut pool = ViewportPool::new();
    pool.set_render_scale(0.5);
    pool.set_slot_post_processing(1, Some(post_sgsr));
    assert!(pool.slot_upscales(1));
    assert!(
        !pool.slot_taa_settling(1),
        "single-pass spatial upscaling must never request temporal settling frames (0% GPU at idle)"
    );

    pool.begin_frame();
    let mut enc = gpu.device.create_command_encoder(&Default::default());
    pool.encode_slot(
        1,
        &gpu.device,
        &gpu.queue,
        &mut enc,
        &scene,
        &cam,
        (w, h),
        format,
    );
    gpu.queue.submit([enc.finish()]);
    assert!(!pool.slot_taa_settling(1));

    let vp_up = pool
        .viewport(1)
        .and_then(|v| v.target())
        .expect("upscaled target");
    assert_eq!(
        (vp_up.width(), vp_up.height()),
        (w, h),
        "upscaling slot output target must be full resolution"
    );
    let up_rgba = vp_up.read_rgba(&gpu.device, &gpu.queue).expect("readback");

    // Compare total energy of pixel-sized selection outline + constant-size points vs native 100%.
    let mut native_pool = ViewportPool::new();
    native_pool.set_render_scale(1.0);
    native_pool.set_slot_post_processing(1, Some(post_native));
    native_pool.begin_frame();
    let mut enc2 = gpu.device.create_command_encoder(&Default::default());
    native_pool.encode_slot(
        1,
        &gpu.device,
        &gpu.queue,
        &mut enc2,
        &scene,
        &cam,
        (w, h),
        format,
    );
    gpu.queue.submit([enc2.finish()]);
    let native_rgba = native_pool
        .viewport(1)
        .and_then(|v| v.target())
        .expect("native target")
        .read_rgba(&gpu.device, &gpu.queue)
        .expect("readback");

    let energy = |rgba: &[u8]| -> f64 {
        rgba.as_chunks::<4>()
            .0
            .iter()
            .map(|p| luma_u8(p))
            .sum::<f64>()
    };
    let e_up = energy(&up_rgba);
    let e_nat = energy(&native_rgba);
    assert!(
        e_nat > 10_000.0 && (e_up / e_nat - 1.0).abs() < 0.22,
        "pixel-sized outline + points energy under 50% SGSR ({e_up:.1}) must match native ({e_nat:.1})"
    );

    // Disabling spatial upscaling frees its intermediate attachment immediately.
    let mut comp = EffectComposer::with_config(&gpu.device, w, h, 1, post_sgsr);
    comp.set_render_scale(0.5);
    let out = OffscreenTarget::new(&gpu.device, w, h, TargetFormats::single_sample());
    let mut renderer = Renderer::new(&gpu.device, TargetFormats::single_sample());
    renderer.render_with_composer(&mut comp, &gpu.device, &gpu.queue, &scene, &cam, &out);
    assert!(comp.has_spatial_upscale_attachments());
    comp.set_config(post_native);
    assert!(!comp.has_spatial_upscale_attachments());
}

#[cfg(feature = "xr")]
#[test]
fn stereo_vr_array_and_composite_pass_upscale_at_50_and_75_percent_scale() {
    use relic_core::{XrPose, XrStereoViews};
    use relic_render::{
        StereoComposer, StereoCompositePass, StereoDisplayMode, StereoOffscreenTargets,
    };

    let Ok(gpu) = GpuContext::headless() else {
        return;
    };
    let format = wgpu::TextureFormat::Rgba8Unorm;
    let (dst_w, dst_h) = (128_u32, 96_u32);
    let mut pass = SpatialUpscalePass::new(&gpu.device);

    // 1) Test `SpatialUpscalePass::encode_stereo_texture` over a 2-layer `D2Array` VR swapchain at
    //    both 50% (64×48) and 75% (96×72) internal render scales.
    for (src_w, src_h) in [(64_u32, 48_u32), (96_u32, 72_u32)] {
        let src_arr = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("test-vr-src-array"),
            size: wgpu::Extent3d {
                width: src_w,
                height: src_h,
                depth_or_array_layers: 2,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        // Layer 0 (left eye): red-dominant diagonal bars; Layer 1 (right eye): cyan-dominant bars.
        let mut layer_bytes = vec![0_u8; (src_w * src_h * 4 * 2) as usize];
        for layer in 0..2_u32 {
            for y in 0..src_h {
                for x in 0..src_w {
                    let stripe = if ((x + y + layer * 2) / 2) % 2 == 0 {
                        210_u8
                    } else {
                        45_u8
                    };
                    let idx = (((layer * src_h + y) * src_w + x) * 4) as usize;
                    if layer == 0 {
                        layer_bytes[idx] = stripe;
                        layer_bytes[idx + 1] = 40;
                        layer_bytes[idx + 2] = 30;
                    } else {
                        layer_bytes[idx] = 30;
                        layer_bytes[idx + 1] = stripe;
                        layer_bytes[idx + 2] = stripe;
                    }
                    layer_bytes[idx + 3] = 255;
                }
            }
        }
        gpu.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &src_arr,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &layer_bytes,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(src_w * 4),
                rows_per_image: Some(src_h),
            },
            wgpu::Extent3d {
                width: src_w,
                height: src_h,
                depth_or_array_layers: 2,
            },
        );
        let src_arr_view = src_arr.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            base_array_layer: 0,
            array_layer_count: Some(2),
            ..Default::default()
        });
        let dst_arr = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("test-vr-dst-array"),
            size: wgpu::Extent3d {
                width: dst_w,
                height: dst_h,
                depth_or_array_layers: 2,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });

        let read_layer = |tex: &wgpu::Texture, layer: u32| -> Vec<u8> {
            let bpr = (dst_w * 4).div_ceil(256) * 256;
            let buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("vr-layer-readback"),
                size: u64::from(bpr * dst_h),
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            enc.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    texture: tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d {
                        x: 0,
                        y: 0,
                        z: layer,
                    },
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyBufferInfo {
                    buffer: &buf,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(bpr),
                        rows_per_image: Some(dst_h),
                    },
                },
                wgpu::Extent3d {
                    width: dst_w,
                    height: dst_h,
                    depth_or_array_layers: 1,
                },
            );
            gpu.queue.submit([enc.finish()]);
            let slice = buf.slice(..);
            slice.map_async(wgpu::MapMode::Read, |_| {});
            gpu.device
                .poll(wgpu::PollType::wait_indefinitely())
                .expect("poll");
            let mapped = slice.get_mapped_range().expect("mapped");
            let mut out = Vec::with_capacity((dst_w * dst_h * 4) as usize);
            for row in 0..dst_h as usize {
                let start = row * bpr as usize;
                out.extend_from_slice(&mapped[start..start + (dst_w as usize * 4)]);
            }
            out
        };

        let mut enc_b = gpu.device.create_command_encoder(&Default::default());
        pass.encode_stereo_texture(
            &gpu.device,
            &gpu.queue,
            &mut enc_b,
            &src_arr_view,
            (src_w, src_h),
            UpscaleConfig::bilinear(),
            &dst_arr,
            format,
            (dst_w, dst_h),
            false,
        );
        gpu.queue.submit([enc_b.finish()]);
        let left_bilin = read_layer(&dst_arr, 0);

        let mut enc_s = gpu.device.create_command_encoder(&Default::default());
        pass.encode_stereo_texture(
            &gpu.device,
            &gpu.queue,
            &mut enc_s,
            &src_arr_view,
            (src_w, src_h),
            UpscaleConfig::new(),
            &dst_arr,
            format,
            (dst_w, dst_h),
            false,
        );
        gpu.queue.submit([enc_s.finish()]);
        let left_sgsr = read_layer(&dst_arr, 0);
        let right_sgsr = read_layer(&dst_arr, 1);

        assert!(
            gradient_energy(&left_sgsr, dst_w, dst_h)
                > gradient_energy(&left_bilin, dst_w, dst_h) * 1.20,
            "VR stereo array ({src_w}x{src_h} -> {dst_w}x{dst_h}): SGSR+RCAS must sharpen eye layers over bilinear"
        );
        // Verify zero cross-eye bleed: left eye stays red-dominant, right eye stays cyan-dominant.
        let left_r_avg: f64 = left_sgsr
            .as_chunks::<4>()
            .0
            .iter()
            .map(|p| f64::from(p[0]))
            .sum();
        let left_b_avg: f64 = left_sgsr
            .as_chunks::<4>()
            .0
            .iter()
            .map(|p| f64::from(p[2]))
            .sum();
        let right_r_avg: f64 = right_sgsr
            .as_chunks::<4>()
            .0
            .iter()
            .map(|p| f64::from(p[0]))
            .sum();
        let right_b_avg: f64 = right_sgsr
            .as_chunks::<4>()
            .0
            .iter()
            .map(|p| f64::from(p[2]))
            .sum();
        assert!(left_r_avg > left_b_avg * 2.5 && right_b_avg > right_r_avg * 2.5);
    }

    // 2) Test `StereoComposer` + `StereoCompositePass::with_upscale` at 50% render scale.
    let mut scene = Scene::new()
        .with_background(0x090e18)
        .with_directional_light(DirectionalLight::new(Vec3::new(-0.3, 0.9, 0.5), 2.5));
    scene.add_mesh(Mesh::new(
        BoxGeometry::cube(1.0),
        StandardMaterial::from_hex(0xf4b942).with_roughness(0.3),
    ));
    let views = XrStereoViews::from_head_pose(
        XrPose::from_position(Vec3::new(0.0, 0.0, 2.6)),
        0.064,
        dst_w as f32 / dst_h as f32,
        1.0,
    );
    let post = PostProcessConfig::new().with_upscale(UpscaleConfig::new());
    let mut composers = StereoComposer::with_config(&gpu.device, dst_w, dst_h, 1, post);
    composers.set_render_scale(0.5);
    let eye_targets = StereoOffscreenTargets::new_color_only(
        &gpu.device,
        dst_w,
        dst_h,
        wgpu::TextureFormat::Rgba8UnormSrgb,
    );
    let mut renderer = Renderer::new(&gpu.device, TargetFormats::single_sample());
    let mut enc = gpu.device.create_command_encoder(&Default::default());
    renderer.encode_stereo_with_stereo_composer(
        &mut composers,
        &gpu.device,
        &gpu.queue,
        &mut enc,
        &scene,
        &views,
        &eye_targets,
    );
    assert!(composers.upscaling());
    assert_eq!(
        (composers.left.width(), composers.left.height()),
        (dst_w / 2, dst_h / 2)
    );

    let sbs_out = OffscreenTarget::new(
        &gpu.device,
        dst_w * 2,
        dst_h,
        TargetFormats::single_sample(),
    );
    let mut stereo_comp = StereoCompositePass::new(&gpu.device).with_upscale(UpscaleConfig::new());
    stereo_comp.encode(
        &gpu.device,
        &gpu.queue,
        &mut enc,
        eye_targets.left.resolve_view(),
        eye_targets.right.resolve_view(),
        StereoDisplayMode::SideBySide,
        &sbs_out,
    );
    gpu.queue.submit([enc.finish()]);
    let sbs_rgba = sbs_out
        .read_rgba(&gpu.device, &gpu.queue)
        .expect("readback");
    assert_eq!(sbs_rgba.len(), (dst_w * 2 * dst_h * 4) as usize);
}
