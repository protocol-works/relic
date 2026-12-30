//! Headless GPU integration & visual parity tests for Wave 35C:
//! `Renderer::with_bindless_opaque` / `Renderer::set_bindless_opaque` collapsing N
//! differently-textured solid opaque `StandardMaterial` meshes into 1 bindless texture-array bind
//! group and 1 `multi_draw_indexed_indirect` (or `_count`) dispatch.

use glam::{Quat, Vec3};
use relic_core::{
    AmbientLight, BoxGeometry, CylinderGeometry, DirectionalLight, Geometry, HemisphereLight, Mesh,
    PerspectiveCamera, PlaneGeometry, PointLight, Scene, SphereGeometry, StandardMaterial,
    Texture2D, TorusGeometry, Transform, box_mesh,
};
use relic_render::{
    EffectComposer, GpuContext, GpuContextOptions, OffscreenTarget, PostProcessConfig, Renderer,
    TargetFormats, supports_bindless_textures, wgpu,
};

const DISTINCT_PALETTE: [u32; 36] = [
    0xe63946, 0xf4a261, 0xe9c46a, 0x2a9d8f, 0x3a86ff, 0x8338ec, // row 0
    0xff006e, 0xfb5607, 0xffbe0b, 0x06d6a0, 0x118ab2, 0x7209b7, // row 1
    0xef476f, 0xffd166, 0x80ed99, 0x38bdf8, 0x6366f1, 0xc084fc, // row 2
    0xf94144, 0xf3722c, 0xf8961e, 0x90be6d, 0x43aa8b, 0x577590, // row 3
    0xd62828, 0xf77f00, 0xfcbf49, 0x52b788, 0x00b4d8, 0x9b5de5, // row 4
    0xff4d6d, 0xff9e00, 0xc7f9cc, 0x4cc9f0, 0x4361ee, 0xb5179e, // row 5
];

fn psnr_rgba(a: &[u8], b: &[u8]) -> f64 {
    assert_eq!(a.len(), b.len(), "RGBA buffers must have equal byte length");
    let mut sum_sq = 0.0_f64;
    let mut count = 0_usize;
    for (pa, pb) in a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0) {
        for c in 0..3 {
            let diff = f64::from(pa[c]) - f64::from(pb[c]);
            sum_sq += diff * diff;
            count += 1;
        }
    }
    if sum_sq <= 1e-12 || count == 0 {
        return 99.0;
    }
    let mse = sum_sq / (count as f64);
    10.0 * ((255.0 * 255.0) / mse).log10()
}

fn px_rgb(rgba: &[u8], width: u32, x: u32, y: u32) -> [u8; 3] {
    let idx = ((y * width + x) * 4) as usize;
    [rgba[idx], rgba[idx + 1], rgba[idx + 2]]
}

fn build_36_texture_gallery_scene() -> (Scene, Vec<relic_core::TextureId>, Vec<relic_core::NodeId>)
{
    let mut scene = Scene::new()
        .with_background(0x090c14)
        .with_ambient_light(AmbientLight::new(0xdbeafe, 0.22))
        .with_hemisphere_light(HemisphereLight::new(0xc7d2fe, 0x1e1b18, 0.30))
        .with_directional_light(
            DirectionalLight::new(Vec3::new(-0.42, 0.88, 0.36), 1.55)
                .with_color_hex(0xfff4e0)
                .with_cast_shadow(true),
        );
    scene.add_point_light(PointLight::new(
        Vec3::new(0.0, 4.5, 4.0),
        0x93c5fd,
        3.2,
        24.0,
    ));

    let mut tex_ids = Vec::with_capacity(36);
    let mut node_ids = Vec::with_capacity(36);

    for (idx, &primary) in DISTINCT_PALETTE.iter().enumerate() {
        // Pair each vibrant primary color with a distinct dark/accent secondary pattern so every
        // texture has a unique content_id and distinct spatial texel signature.
        let accent = ((primary >> 1) & 0x7f7f7f) ^ ((idx as u32 * 0x13071b) & 0x3f3f3f);
        let tex = Texture2D::checkerboard(32, 2 + (idx as u32 % 3) * 2, primary, accent | 0x181818);
        let tex_id = scene.add_texture(tex);
        tex_ids.push(tex_id);

        let col = (idx % 6) as f32 - 2.5;
        let row = (idx / 6) as f32 - 2.5;
        let x = col * 1.65;
        let y = -row * 1.35;

        let geometry = match idx % 5 {
            0 => BoxGeometry::new(1.12, 1.02, 0.65),
            1 => SphereGeometry::new(0.58, 24),
            2 => CylinderGeometry::uniform(0.52, 1.0, 24),
            3 => TorusGeometry::new(0.42, 0.17, 16, 32),
            _ => Geometry::custom(box_mesh(Vec3::new(1.04, 0.96, 0.72))),
        };
        let roughness = 0.24 + (idx % 6) as f32 * 0.11;
        let metallic = if idx % 4 == 0 { 0.45 } else { 0.06 };
        let mat = StandardMaterial::from_hex(0xffffff)
            .with_albedo_map(tex_id)
            .with_roughness(roughness)
            .with_metallic(metallic)
            .with_rim(0.30);

        let rot = Quat::from_rotation_y((idx as f32 - 18.0) * 0.03) * Quat::from_rotation_x(0.22);
        let node = scene.add_mesh(
            Mesh::new(geometry, mat)
                .with_transform(Transform::from_xyz(x, y, 0.0).with_rotation(rot)),
        );
        node_ids.push(node);
    }

    (scene, tex_ids, node_ids)
}

#[test]
fn baseline_features_empty_keeps_bindless_opaque_inactive_and_bit_identical() {
    let gpu = match GpuContext::headless() {
        Ok(gpu) => gpu,
        Err(e) => {
            eprintln!("skipping renderer_bindless_mdi baseline test (no GPU adapter): {e}");
            return;
        }
    };
    assert_eq!(gpu.device.features(), wgpu::Features::empty());
    assert!(!supports_bindless_textures(&gpu.device));

    let (scene, _, _) = build_36_texture_gallery_scene();
    let formats = TargetFormats::single_sample();
    let (w, h) = (320_u32, 240_u32);
    let target_a = OffscreenTarget::new(&gpu.device, w, h, formats);
    let target_b = OffscreenTarget::new(&gpu.device, w, h, formats);
    let camera = PerspectiveCamera::new(0.78, target_a.aspect(), 0.1, 80.0)
        .look_at(Vec3::new(0.0, 0.0, 11.2), Vec3::ZERO)
        .into_camera();

    let scope = gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);
    let mut r_default = Renderer::new(&gpu.device, formats);
    assert!(!r_default.bindless_opaque());
    assert!(!r_default.bindless_opaque_active());
    r_default.render(&gpu.device, &gpu.queue, &scene, &camera, &target_a);

    let mut r_opted_in = Renderer::new(&gpu.device, formats).with_bindless_opaque(true);
    assert!(r_opted_in.bindless_opaque());
    assert!(
        !r_opted_in.bindless_opaque_active(),
        "Features::empty() device must report bindless_opaque_active() == false"
    );
    r_opted_in.render(&gpu.device, &gpu.queue, &scene, &camera, &target_b);
    let val_err = pollster::block_on(scope.pop());
    assert!(
        val_err.is_none(),
        "Features::empty() fallback must emit zero validation errors: {val_err:?}"
    );

    let stats_a = r_default.stats();
    let stats_b = r_opted_in.stats();
    assert_eq!(stats_a.bindless_mdi_calls, 0);
    assert_eq!(stats_a.bindless_collapsed_draws, 0);
    assert_eq!(stats_b.bindless_mdi_calls, 0);
    assert_eq!(stats_b.bindless_collapsed_draws, 0);
    assert_eq!(stats_a.draw_calls, stats_b.draw_calls);

    let rgba_a = target_a
        .read_rgba(&gpu.device, &gpu.queue)
        .expect("portable readback");
    let rgba_b = target_b
        .read_rgba(&gpu.device, &gpu.queue)
        .expect("opted-in fallback readback");
    assert_eq!(
        rgba_a, rgba_b,
        "Features::empty() portable path must remain 100% bit-identical"
    );
}

#[test]
fn bindless_opaque_collapses_36_textured_meshes_into_one_mdi_call_with_visual_parity() {
    let gpu_portable = match GpuContext::headless() {
        Ok(gpu) => gpu,
        Err(e) => {
            eprintln!("skipping renderer_bindless_mdi parity test (no GPU adapter): {e}");
            return;
        }
    };
    let gpu_bindless = match GpuContext::headless_with(
        GpuContextOptions::new()
            .with_bindless_textures(true)
            .with_multi_draw_indirect_count(true),
    ) {
        Ok(gpu) => gpu,
        Err(e) => {
            eprintln!("skipping renderer_bindless_mdi bindless device creation: {e}");
            return;
        }
    };
    if !supports_bindless_textures(&gpu_bindless.device) {
        eprintln!(
            "skipping bindless_opaque parity assertions: adapter {:?} lacks BINDLESS_TEXTURE_FEATURES",
            gpu_bindless.adapter.get_info().name
        );
        return;
    }

    let (scene, _, _) = build_36_texture_gallery_scene();
    let formats = TargetFormats::default();
    let (w, h) = (480_u32, 360_u32);
    let camera = PerspectiveCamera::new(0.78, w as f32 / h as f32, 0.1, 80.0)
        .look_at(Vec3::new(0.0, 0.0, 11.2), Vec3::ZERO)
        .into_camera();

    let target_portable = OffscreenTarget::new(&gpu_portable.device, w, h, formats);
    let target_bindless = OffscreenTarget::new(&gpu_bindless.device, w, h, formats);

    let val_scope = gpu_bindless
        .device
        .push_error_scope(wgpu::ErrorFilter::Validation);
    let int_scope = gpu_bindless
        .device
        .push_error_scope(wgpu::ErrorFilter::Internal);

    for depth_prepass in [true, false] {
        let mut r_portable = Renderer::new(&gpu_portable.device, formats);
        r_portable.set_depth_prepass(depth_prepass);
        r_portable.render(
            &gpu_portable.device,
            &gpu_portable.queue,
            &scene,
            &camera,
            &target_portable,
        );
        let portable_stats = r_portable.stats();
        let rgba_portable = target_portable
            .read_rgba(&gpu_portable.device, &gpu_portable.queue)
            .expect("readback portable target");

        let mut r_bindless = Renderer::new(&gpu_bindless.device, formats);
        r_bindless.set_depth_prepass(depth_prepass);
        r_bindless.set_bindless_opaque(true);
        assert!(r_bindless.bindless_opaque_active());
        r_bindless.render(
            &gpu_bindless.device,
            &gpu_bindless.queue,
            &scene,
            &camera,
            &target_bindless,
        );
        let bindless_stats = r_bindless.stats();
        let rgba_bindless = target_bindless
            .read_rgba(&gpu_bindless.device, &gpu_bindless.queue)
            .expect("readback bindless target");

        assert_eq!(
            bindless_stats.bindless_mdi_calls, 1,
            "depth_prepass={depth_prepass}: all 36 differently-textured meshes must collapse into 1 MDI call"
        );
        assert!(
            bindless_stats.bindless_collapsed_draws >= 36,
            "depth_prepass={depth_prepass}: expected >= 36 collapsed draws, got {}",
            bindless_stats.bindless_collapsed_draws
        );
        assert!(
            portable_stats.draw_calls >= 36
                && bindless_stats.draw_calls + 30 <= portable_stats.draw_calls,
            "depth_prepass={depth_prepass}: bindless draw_calls ({}) must be dramatically lower than portable ({})",
            bindless_stats.draw_calls,
            portable_stats.draw_calls,
        );
        assert!(
            bindless_stats.bind_group_switches + 30 <= portable_stats.bind_group_switches,
            "depth_prepass={depth_prepass}: bindless bind_group_switches ({}) must collapse vs portable ({})",
            bindless_stats.bind_group_switches,
            portable_stats.bind_group_switches,
        );
        assert_eq!(bindless_stats.instances, portable_stats.instances);
        assert_eq!(bindless_stats.triangles, portable_stats.triangles);

        let psnr = psnr_rgba(&rgba_portable, &rgba_bindless);
        eprintln!(
            "[depth_prepass={depth_prepass}] portable: draws={}, bg_switches={} -> bindless: draws={}, bg_switches={}, mdi_calls={}, collapsed={}, PSNR={psnr:.2} dB",
            portable_stats.draw_calls,
            portable_stats.bind_group_switches,
            bindless_stats.draw_calls,
            bindless_stats.bind_group_switches,
            bindless_stats.bindless_mdi_calls,
            bindless_stats.bindless_collapsed_draws,
        );
        assert!(
            psnr >= 42.0,
            "depth_prepass={depth_prepass}: expected high PSNR parity (>= 42 dB) vs portable path, got {psnr:.2} dB"
        );

        // Verify distinct non-background colors appear at projected mesh screen positions across
        // the 6x6 gallery and match the portable path closely. (For `idx % 5 == 3` TorusGeometry,
        // sample on the torus major-radius ring rather than through its center hole.)
        let mut distinct_buckets = std::collections::HashSet::new();
        for idx in [0_usize, 5, 8, 14, 21, 27, 30, 35] {
            let col = (idx % 6) as f32 - 2.5;
            let row = (idx / 6) as f32 - 2.5;
            let rot =
                Quat::from_rotation_y((idx as f32 - 18.0) * 0.03) * Quat::from_rotation_x(0.22);
            let local_sample = if idx % 5 == 3 {
                rot * Vec3::new(0.42, 0.0, 0.0)
            } else {
                Vec3::ZERO
            };
            let world_center = Vec3::new(col * 1.65, -row * 1.35, 0.0) + local_sample;
            let clip = camera.view_proj() * world_center.extend(1.0);
            let ndc = clip.truncate() / clip.w;
            let px = (((ndc.x * 0.5 + 0.5) * (w as f32)).round() as u32).clamp(2, w - 3);
            let py = (((0.5 - ndc.y * 0.5) * (h as f32)).round() as u32).clamp(2, h - 3);
            let rgb_b = px_rgb(&rgba_bindless, w, px, py);
            let rgb_p = px_rgb(&rgba_portable, w, px, py);
            assert!(
                rgb_b[0].max(rgb_b[1]).max(rgb_b[2]) > 35,
                "mesh {idx} at ({px},{py}) must render visible foreground texture, got {rgb_b:?}"
            );
            for c in 0..3 {
                assert!(
                    rgb_b[c].abs_diff(rgb_p[c]) <= 6,
                    "mesh {idx} channel {c} at ({px},{py}) diverged: bindless={rgb_b:?} vs portable={rgb_p:?}"
                );
            }
            distinct_buckets.insert([rgb_b[0] / 24, rgb_b[1] / 24, rgb_b[2] / 24]);
        }
        assert!(
            distinct_buckets.len() >= 5,
            "sampled meshes must exhibit distinct rendered texture colors, got {distinct_buckets:?}"
        );
    }

    // Also verify HDR EffectComposer post-processing parity!
    let mut post_cfg = PostProcessConfig::default();
    post_cfg.taa.enabled = false;
    let mut comp_portable =
        EffectComposer::with_config(&gpu_portable.device, w, h, formats.samples, post_cfg);
    let mut comp_bindless =
        EffectComposer::with_config(&gpu_bindless.device, w, h, formats.samples, post_cfg);
    let mut r_portable_hdr = Renderer::new(&gpu_portable.device, formats);
    let mut r_bindless_hdr =
        Renderer::new(&gpu_bindless.device, formats).with_bindless_opaque(true);
    r_portable_hdr.render_with_composer(
        &mut comp_portable,
        &gpu_portable.device,
        &gpu_portable.queue,
        &scene,
        &camera,
        &target_portable,
    );
    r_bindless_hdr.render_with_composer(
        &mut comp_bindless,
        &gpu_bindless.device,
        &gpu_bindless.queue,
        &scene,
        &camera,
        &target_bindless,
    );
    assert_eq!(r_bindless_hdr.stats().bindless_mdi_calls, 1);
    assert!(r_bindless_hdr.stats().bindless_collapsed_draws >= 36);
    let psnr_hdr = psnr_rgba(
        &target_portable
            .read_rgba(&gpu_portable.device, &gpu_portable.queue)
            .expect("portable HDR readback"),
        &target_bindless
            .read_rgba(&gpu_bindless.device, &gpu_bindless.queue)
            .expect("bindless HDR readback"),
    );
    assert!(
        psnr_hdr >= 42.0,
        "EffectComposer HDR PSNR parity should be >= 42 dB, got {psnr_hdr:.2} dB"
    );

    if let Some(err) = pollster::block_on(int_scope.pop()) {
        panic!("unexpected GPU internal error in bindless_opaque test: {err}");
    }
    if let Some(err) = pollster::block_on(val_scope.pop()) {
        panic!("unexpected GPU validation error in bindless_opaque test: {err}");
    }
}

#[test]
fn bindless_opaque_handles_mixed_materials_still_frames_and_live_texture_replacement() {
    let gpu_portable = match GpuContext::headless() {
        Ok(gpu) => gpu,
        Err(_) => return,
    };
    let gpu_bindless = match GpuContext::headless_with(
        GpuContextOptions::new()
            .with_bindless_textures(true)
            .with_multi_draw_indirect_count(true),
    ) {
        Ok(gpu) => gpu,
        Err(_) => return,
    };
    if !supports_bindless_textures(&gpu_bindless.device) {
        return;
    }

    let (mut scene, tex_ids, _) = build_36_texture_gallery_scene();
    // Add non-eligible draws (normal-mapped floor + translucent glass orb) to ensure hybrid
    // scenes collapse the 36 albedo-only meshes while rendering normal-mapped and transparent
    // draws seamlessly alongside them.
    let normal_id = scene.add_texture(Texture2D::normal_wave(32, 4.0, 0.6));
    scene.add_mesh(
        Mesh::new(
            PlaneGeometry::new(16.0, 14.0),
            StandardMaterial::dielectric_hex(0x2a3140, 0.55).with_normal_map(normal_id),
        )
        .with_rotation(Quat::from_rotation_x(std::f32::consts::FRAC_PI_2))
        .with_xyz(0.0, 0.0, -1.5)
        .with_cast_shadow(false),
    );
    scene.add_mesh(
        Mesh::new(
            SphereGeometry::new(0.65, 24),
            StandardMaterial::glass(0x7dd3fc, 0.35),
        )
        .with_xyz(0.0, 0.0, 1.8)
        .with_cast_shadow(false),
    );

    let formats = TargetFormats::single_sample();
    let (w, h) = (320_u32, 240_u32);
    let target_p = OffscreenTarget::new(&gpu_portable.device, w, h, formats);
    let target_b = OffscreenTarget::new(&gpu_bindless.device, w, h, formats);
    let camera = PerspectiveCamera::new(0.78, target_b.aspect(), 0.1, 80.0)
        .look_at(Vec3::new(0.0, 0.0, 11.2), Vec3::ZERO)
        .into_camera();

    let scope = gpu_bindless
        .device
        .push_error_scope(wgpu::ErrorFilter::Validation);

    let mut r_portable = Renderer::new(&gpu_portable.device, formats);
    let mut r_bindless = Renderer::new(&gpu_bindless.device, formats).with_bindless_opaque(true);

    // Frame 1: initial upload.
    r_bindless.render(
        &gpu_bindless.device,
        &gpu_bindless.queue,
        &scene,
        &camera,
        &target_b,
    );
    let frame1_stats = r_bindless.stats();
    assert_eq!(frame1_stats.bindless_mdi_calls, 1);
    assert_eq!(frame1_stats.bindless_collapsed_draws, 36);

    // Frame 2: still scene — bindless instance/geometry upload is skipped (`bytes_uploaded` drops).
    r_bindless.render(
        &gpu_bindless.device,
        &gpu_bindless.queue,
        &scene,
        &camera,
        &target_b,
    );
    let frame2_stats = r_bindless.stats();
    assert_eq!(frame2_stats.bindless_mdi_calls, 1);
    assert_eq!(frame2_stats.bindless_collapsed_draws, 36);
    assert!(
        frame2_stats.bytes_uploaded < frame1_stats.bytes_uploaded,
        "still Frame 2 should upload fewer bytes ({}) than Frame 1 ({})",
        frame2_stats.bytes_uploaded,
        frame1_stats.bytes_uploaded
    );

    // Frame 3: hot-swap texture 0 to bright solid cyan and verify parity against portable path!
    assert!(scene.replace_texture(tex_ids[0], Texture2D::solid_rgba8([0, 255, 255, 255], true)));
    r_portable.render(
        &gpu_portable.device,
        &gpu_portable.queue,
        &scene,
        &camera,
        &target_p,
    );
    r_bindless.render(
        &gpu_bindless.device,
        &gpu_bindless.queue,
        &scene,
        &camera,
        &target_b,
    );
    assert_eq!(r_bindless.stats().bindless_mdi_calls, 1);
    assert_eq!(r_bindless.stats().bindless_collapsed_draws, 36);

    let rgba_p = target_p
        .read_rgba(&gpu_portable.device, &gpu_portable.queue)
        .expect("portable hot-swap readback");
    let rgba_b = target_b
        .read_rgba(&gpu_bindless.device, &gpu_bindless.queue)
        .expect("bindless hot-swap readback");
    let psnr = psnr_rgba(&rgba_p, &rgba_b);
    assert!(
        psnr >= 42.0,
        "mixed-material + hot-swapped texture PSNR parity must be >= 42 dB, got {psnr:.2} dB"
    );

    let val_err = pollster::block_on(scope.pop());
    assert!(
        val_err.is_none(),
        "mixed scene & texture hot-swap must emit zero GPU validation errors: {val_err:?}"
    );
}
