//! GPU & CPU integration tests for Wave 33A: Curve-Driven VFX System (`relic_core::vfx`,
//! `relic_render::vfx::VfxPass`, flipbook cross-fade, soft depth-fade, velocity-stretched
//! billboards, volumetric lit smoke, `EffectComposer` HDR, and `ColorHook`).

use relic_core::glam::{Quat, Vec3};
use relic_core::math::hash;
use relic_core::{
    AmbientLight, BoxGeometry, ColorHookValues, DirectionalLight, FlipbookAtlas, HemisphereLight,
    Mesh, PerspectiveCamera, PlaneGeometry, Scene, StandardMaterial, Texture2D, VfxAlignment,
    VfxBlendMode, VfxColorCurve, VfxConfig, VfxEmitter, VfxParticle, VfxSizeCurve, encode_png,
};
use relic_render::{
    BloomConfig, ColorHook, EffectComposer, GpuContext, OffscreenTarget, PostProcessConfig,
    RenderError, Renderer, TargetFormats, ToneMapping,
};

#[test]
fn zero_cost_when_empty_and_deterministic_simulation_renders_identically() -> Result<(), RenderError>
{
    let gpu = match GpuContext::headless() {
        Ok(g) => g,
        Err(RenderError::NoAdapter(_)) => return Ok(()),
        Err(e) => return Err(e),
    };
    let target = OffscreenTarget::new(&gpu.device, 128, 128, TargetFormats::default());
    let mut renderer = Renderer::new(&gpu.device, target.formats());
    let camera = PerspectiveCamera::new(0.75, 1.0, 0.1, 50.0)
        .look_at(Vec3::new(0.0, 1.2, 4.5), Vec3::new(0.0, 1.0, 0.0));

    // Empty scene and scene with unstepped empty emitter must never compile VfxPass.
    let mut empty_scene = Scene::new().with_background(0x050608);
    renderer.render(&gpu.device, &gpu.queue, &empty_scene, &camera, &target);
    assert!(
        !renderer.has_vfx_pass(),
        "empty scene must not lazily compile VfxPass"
    );

    empty_scene.add_vfx_emitter(VfxEmitter::new(VfxConfig::lit_smoke()));
    renderer.render(&gpu.device, &gpu.queue, &empty_scene, &camera, &target);
    assert!(
        !renderer.has_vfx_pass(),
        "emitter with zero live particles must incur zero GPU pass allocation"
    );

    // Deterministic CPU simulation + identical GPU render across two independent runs.
    let cfg = VfxConfig::sparks()
        .with_seed(777)
        .with_burst_count(24)
        .with_spawn_rate(60.0);

    let build_stepped_scene = || {
        let mut s = Scene::new().with_background(0x050608);
        let id = s.add_vfx_emitter(VfxEmitter::new(cfg).with_xyz(0.0, 0.6, 0.0));
        for _ in 0..18 {
            s.step_vfx(1.0 / 60.0);
        }
        (s, id)
    };

    let (scene_a, id_a) = build_stepped_scene();
    let (scene_b, id_b) = build_stepped_scene();
    assert_eq!(
        scene_a.vfx_emitter(id_a).map(VfxEmitter::particles),
        scene_b.vfx_emitter(id_b).map(VfxEmitter::particles),
    );

    renderer.render(&gpu.device, &gpu.queue, &scene_a, &camera, &target);
    assert!(renderer.has_vfx_pass());
    assert!(renderer.stats().particles >= 24);
    let rgba_a = target.read_rgba(&gpu.device, &gpu.queue)?;

    renderer.render(&gpu.device, &gpu.queue, &scene_b, &camera, &target);
    let rgba_b = target.read_rgba(&gpu.device, &gpu.queue)?;
    assert_eq!(
        rgba_a, rgba_b,
        "identical deterministic VFX runs must render identically"
    );

    Ok(())
}

#[test]
fn flipbook_frame_cross_fade_blends_smoothly_between_grid_cells() -> Result<(), RenderError> {
    let gpu = match GpuContext::headless() {
        Ok(g) => g,
        Err(RenderError::NoAdapter(_)) => return Ok(()),
        Err(e) => return Err(e),
    };
    let target = OffscreenTarget::new(&gpu.device, 96, 96, TargetFormats::single_sample());
    let mut renderer = Renderer::new(&gpu.device, target.formats());
    let camera =
        PerspectiveCamera::new(0.7, 1.0, 0.1, 30.0).look_at(Vec3::new(0.0, 0.0, 3.0), Vec3::ZERO);

    // 2x2 flipbook (16x16 pixels, 8x8 per cell):
    // frame 0 (top-left)     = pure Red
    // frame 1 (top-right)    = pure Green
    // frame 2 (bottom-left)  = pure Blue
    // frame 3 (bottom-right) = pure White
    let mut pixels = vec![0_u8; 16 * 16 * 4];
    for y in 0..16_usize {
        for x in 0..16_usize {
            let cell = (y / 8) * 2 + (x / 8);
            let rgba = match cell {
                0 => [255, 0, 0, 255],
                1 => [0, 255, 0, 255],
                2 => [0, 0, 255, 255],
                _ => [255, 255, 255, 255],
            };
            let o = (y * 16 + x) * 4;
            pixels[o..o + 4].copy_from_slice(&rgba);
        }
    }
    let sheet = Texture2D::from_rgba8(16, 16, pixels);

    let sample_center = |renderer: &mut Renderer, frame: f32, cross_fade: bool| -> [u8; 4] {
        let mut scene = Scene::new().with_background(0x000000);
        let tex_id = scene.add_texture(sheet.clone());
        let cfg = VfxConfig::new()
            .with_spawn_rate(0.0)
            .with_texture(tex_id)
            .with_flipbook(FlipbookAtlas::new(2, 2).with_cross_fade(cross_fade))
            .with_soft_fade_distance(0.0)
            .with_lit_factor(0.0)
            .with_fog_weight(0.0);
        let mut emitter = VfxEmitter::new(cfg);
        emitter.spawn_particle(
            VfxParticle::new(Vec3::ZERO, Vec3::ZERO, 10.0)
                .with_size(1.6)
                .with_color([0.7, 0.7, 0.7, 1.0])
                .with_frame(frame),
        );
        scene.add_vfx_emitter(emitter);
        renderer.render(&gpu.device, &gpu.queue, &scene, &camera, &target);
        let rgba = target
            .read_rgba(&gpu.device, &gpu.queue)
            .unwrap_or_default();
        let o = (48 * 96 + 48) * 4;
        [rgba[o], rgba[o + 1], rgba[o + 2], rgba[o + 3]]
    };

    let c0 = sample_center(&mut renderer, 0.0, true);
    assert!(
        c0[0] > 180 && c0[1] < 10 && c0[2] < 10,
        "frame 0.0 must be pure Red, got {c0:?}"
    );

    let c_half = sample_center(&mut renderer, 0.5, true);
    assert!(
        c_half[0] > 110 && c_half[1] > 110 && c_half[0].abs_diff(c_half[1]) <= 6 && c_half[2] < 10,
        "frame 0.5 with cross_fade must smoothly blend 50/50 Red+Green, got {c_half:?}"
    );

    let c1 = sample_center(&mut renderer, 1.0, true);
    assert!(
        c1[1] > 180 && c1[0] < 10 && c1[2] < 10,
        "frame 1.0 must be pure Green, got {c1:?}"
    );

    let c_1_5 = sample_center(&mut renderer, 1.5, true);
    assert!(
        c_1_5[1] > 110 && c_1_5[2] > 110 && c_1_5[1].abs_diff(c_1_5[2]) <= 6 && c_1_5[0] < 10,
        "frame 1.5 with cross_fade must smoothly blend 50/50 Green+Blue, got {c_1_5:?}"
    );

    let c_no_fade = sample_center(&mut renderer, 0.45, false);
    assert!(
        c_no_fade[0] > 180 && c_no_fade[1] < 10,
        "frame 0.45 without cross_fade must stay on floor(f) Red, got {c_no_fade:?}"
    );

    Ok(())
}

#[test]
fn soft_depth_fade_produces_smooth_alpha_ramp_near_intersecting_wall_vs_hard_clip()
-> Result<(), RenderError> {
    let gpu = match GpuContext::headless() {
        Ok(g) => g,
        Err(RenderError::NoAdapter(_)) => return Ok(()),
        Err(e) => return Err(e),
    };
    let (w, h) = (192_u32, 96_u32);
    let target = OffscreenTarget::new(&gpu.device, w, h, TargetFormats::default());
    let mut renderer = Renderer::new(&gpu.device, target.formats());
    let camera = PerspectiveCamera::new(0.65, target.aspect(), 0.1, 40.0)
        .look_at(Vec3::new(0.0, 0.0, 4.0), Vec3::ZERO);

    // Solid white square texture so horizontal scanline intensity reflects ONLY depth soft-fade,
    // free of radial falloff variation.
    let solid_white = Texture2D::solid_rgba8([255, 255, 255, 255], true);

    let render_intersection = |renderer: &mut Renderer, soft_fade_dist: f32| -> Vec<u8> {
        let mut scene = Scene::new()
            .with_background(0x000000)
            .with_ambient_light(AmbientLight::new(0x000000, 0.0))
            .with_directional_light(DirectionalLight::new(Vec3::Y, 0.0))
            .with_environment_intensity(0.0)
            .with_studio_fill_intensity(0.0);

        // Angled dark matte wall intersecting Z = 0 along X = 0:
        // Plane normal originally +Y; rotated +90 deg around X -> faces +Z, then rotated +45 deg
        // around Y so left side (X < 0) is closer to camera (Z > 0, occluding Z = 0 billboard)
        // and right side (X > 0) recedes away (Z < 0, revealing increasing depth gap z_wall - z_part).
        let rot = Quat::from_rotation_y(std::f32::consts::FRAC_PI_4)
            * Quat::from_rotation_x(std::f32::consts::FRAC_PI_2);
        scene.add_mesh(
            Mesh::new(
                PlaneGeometry::new(10.0, 10.0),
                StandardMaterial::new([0.0, 0.0, 0.0], 0.0, 1.0).with_double_sided(true),
            )
            .with_rotation(rot),
        );

        let tex = scene.add_texture(solid_white.clone());
        let cfg = VfxConfig::new()
            .with_spawn_rate(0.0)
            .with_texture(tex)
            .with_soft_fade_distance(soft_fade_dist)
            .with_lit_factor(0.0)
            .with_fog_weight(0.0);
        let mut emitter = VfxEmitter::new(cfg);
        emitter.spawn_particle(
            VfxParticle::new(Vec3::ZERO, Vec3::ZERO, 10.0)
                .with_size(2.4)
                .with_color([0.75, 0.75, 0.75, 1.0]),
        );
        scene.add_vfx_emitter(emitter);

        renderer.render(&gpu.device, &gpu.queue, &scene, &camera, &target);
        let rgba = target
            .read_rgba(&gpu.device, &gpu.queue)
            .unwrap_or_default();
        let y = (h / 2) as usize;
        (0..w as usize)
            .map(|x| rgba[(y * w as usize + x) * 4])
            .collect()
    };

    let hard_row = render_intersection(&mut renderer, 0.0);
    let soft_row = render_intersection(&mut renderer, 0.85);

    let center_x = (w / 2) as usize;
    // Left of intersection (X < 0, wall in front of billboard): both occluded (0).
    assert!(
        hard_row[center_x - 20] <= 4 && soft_row[center_x - 20] <= 4,
        "wall in front of particle must occlude in both modes"
    );

    // Just to the right of the wall seam (`center_x + 4`):
    // Hard clip jumps immediately to full brightness (> 200), whereas soft depth-fade ramps gently!
    let near_seam_hard = hard_row[center_x + 4];
    let near_seam_soft = soft_row[center_x + 4];
    let mid_ramp_soft = soft_row[center_x + 11];
    let far_from_seam_soft = soft_row[center_x + 30];

    assert!(
        near_seam_hard > 190,
        "hard clip (soft_fade_distance = 0) should jump immediately near seam, got {near_seam_hard}"
    );
    assert!(
        near_seam_soft < 90,
        "soft depth-fade must attenuate alpha smoothly near intersecting wall, got {near_seam_soft}"
    );
    assert!(
        near_seam_soft < mid_ramp_soft && mid_ramp_soft < far_from_seam_soft,
        "soft depth-fade must ramp monotonically away from wall: near={near_seam_soft}, mid={mid_ramp_soft}, far={far_from_seam_soft}"
    );
    assert!(
        far_from_seam_soft > 190,
        "far from wall soft particle should reach full opacity, got {far_from_seam_soft}"
    );

    Ok(())
}

#[test]
fn lit_smoke_velocity_stretched_sparks_composer_hdr_and_color_hook()
-> Result<(), Box<dyn std::error::Error>> {
    let gpu = match GpuContext::headless() {
        Ok(g) => g,
        Err(RenderError::NoAdapter(_)) => return Ok(()),
        Err(e) => return Err(Box::new(e)),
    };
    let (w, h) = (160_u32, 120_u32);
    let target = OffscreenTarget::new(&gpu.device, w, h, TargetFormats::default());
    let mut renderer = Renderer::new(&gpu.device, target.formats());
    let camera = PerspectiveCamera::new(0.7, target.aspect(), 0.1, 50.0)
        .look_at(Vec3::new(0.0, 0.0, 4.0), Vec3::ZERO);

    // 1. Directional + hemisphere lighting relief on volumetric smoke puff (`lit_factor = 1.0`).
    let render_puff = |renderer: &mut Renderer, sun_dir: Vec3, sun_i: f32| -> Vec<u8> {
        let mut scene = Scene::new()
            .with_background(0x000000)
            .with_ambient_light(AmbientLight::new(0x10141c, 0.08))
            .with_hemisphere_light(HemisphereLight::new(0x6fa8ff, 0x24160c, 0.18))
            .with_directional_light(DirectionalLight::new(sun_dir, sun_i).with_color_hex(0xffe2b0));
        let cfg = VfxConfig::new()
            .with_spawn_rate(0.0)
            .with_lit_factor(1.0)
            .with_backlighting(0.85)
            .with_soft_fade_distance(0.0);
        let mut emitter = VfxEmitter::new(cfg);
        emitter.spawn_particle(
            VfxParticle::new(Vec3::ZERO, Vec3::ZERO, 10.0)
                .with_size(2.0)
                .with_color([0.85, 0.85, 0.85, 0.95]),
        );
        scene.add_vfx_emitter(emitter);
        renderer.render(&gpu.device, &gpu.queue, &scene, &camera, &target);
        target
            .read_rgba(&gpu.device, &gpu.queue)
            .unwrap_or_default()
    };

    // Side-lit from +X: right half of puff must be significantly brighter than shadowed left half.
    let side_lit = render_puff(&mut renderer, Vec3::new(1.0, 0.15, 0.2), 2.8);
    let mid_y = (h / 2) as usize;
    let left_luma = u32::from(side_lit[(mid_y * w as usize + (w as usize / 2 - 18)) * 4]);
    let right_luma = u32::from(side_lit[(mid_y * w as usize + (w as usize / 2 + 18)) * 4]);
    assert!(
        right_luma > left_luma + 25,
        "sun from +X must illuminate +X side of volumetric smoke puff more than -X side ({right_luma} vs {left_luma})"
    );

    // Backlit (`sun_dir = -Z`, shining through puff toward `+Z` camera) vs unlit (`sun_i = 0`):
    // Beer-Lambert backlighting must visibly brighten the puff!
    let backlit = render_puff(&mut renderer, Vec3::new(0.0, 0.1, -1.0), 3.0);
    let dark = render_puff(&mut renderer, Vec3::Y, 0.0);
    let sum_rgb = |buf: &[u8]| -> u64 {
        buf.as_chunks::<4>()
            .0
            .iter()
            .map(|p| u64::from(p[0]) + u64::from(p[1]) + u64::from(p[2]))
            .sum()
    };
    assert!(
        sum_rgb(&backlit) > sum_rgb(&dark) * 2,
        "Beer-Lambert backlighting must illuminate backlit smoke puff"
    );

    // 2. Velocity-stretched additive spark elongates horizontally along high +X velocity.
    let measure_horizontal_span = |renderer: &mut Renderer, vx: f32| -> (usize, usize) {
        let mut scene = Scene::new().with_background(0x000000);
        let cfg = VfxConfig::new()
            .with_spawn_rate(0.0)
            .with_blend_mode(VfxBlendMode::Additive)
            .with_alignment(VfxAlignment::VelocityStretched)
            .with_velocity_stretch(0.25)
            .with_max_velocity_stretch(6.0)
            .with_soft_fade_distance(0.0);
        let mut emitter = VfxEmitter::new(cfg);
        emitter.spawn_particle(
            VfxParticle::new(Vec3::ZERO, Vec3::new(vx, 0.0, 0.0), 5.0)
                .with_size(0.35)
                .with_color([2.0, 1.2, 0.4, 1.0]),
        );
        scene.add_vfx_emitter(emitter);
        renderer.render(&gpu.device, &gpu.queue, &scene, &camera, &target);
        let rgba = target
            .read_rgba(&gpu.device, &gpu.queue)
            .unwrap_or_default();
        let (mut min_x, mut max_x, mut min_y, mut max_y) = (w as usize, 0, h as usize, 0);
        for y in 0..h as usize {
            for x in 0..w as usize {
                let p = &rgba[(y * w as usize + x) * 4..];
                if p[0] > 25 || p[1] > 25 {
                    min_x = min_x.min(x);
                    max_x = max_x.max(x);
                    min_y = min_y.min(y);
                    max_y = max_y.max(y);
                }
            }
        }
        (
            max_x.saturating_sub(min_x) + 1,
            max_y.saturating_sub(min_y) + 1,
        )
    };

    let (still_w, still_h) = measure_horizontal_span(&mut renderer, 0.0);
    let (fast_w, fast_h) = measure_horizontal_span(&mut renderer, 14.0);
    assert!(
        fast_w >= still_w * 2 && fast_w >= fast_h * 2,
        "velocity-stretched spark must elongate along velocity: still=({still_w}x{still_h}), fast=({fast_w}x{fast_h})"
    );

    // 3. EffectComposer HDR + Premultiplied + ColorHook verification.
    let mut composer = EffectComposer::with_config(
        &gpu.device,
        w,
        h,
        4,
        PostProcessConfig::default()
            .with_bloom(BloomConfig::default())
            .with_tone_mapping(ToneMapping::AgX),
    );
    let mut hook_scene = Scene::new()
        .with_background(0x000000)
        .with_color_hook_values(ColorHookValues::EMPTY);
    let mut premul_emitter = VfxEmitter::new(
        VfxConfig::new()
            .with_spawn_rate(0.0)
            .with_blend_mode(VfxBlendMode::Premultiplied)
            .with_soft_fade_distance(0.25),
    );
    premul_emitter.spawn_particle(
        VfxParticle::new(Vec3::ZERO, Vec3::ZERO, 5.0)
            .with_size(1.5)
            .with_color([1.4, 1.4, 1.4, 0.9]),
    );
    hook_scene.add_vfx_emitter(premul_emitter);

    // Baseline render without ColorHook: neutral grey puff has R ≈ G ≈ B.
    renderer.render_with_composer(
        &mut composer,
        &gpu.device,
        &gpu.queue,
        &hook_scene,
        &camera,
        &target,
    );
    let plain_rgba = target.read_rgba(&gpu.device, &gpu.queue)?;
    let plain_c = &plain_rgba[((h as usize / 2) * w as usize + (w as usize / 2)) * 4..];
    assert!(
        plain_c[0].abs_diff(plain_c[1]) <= 4 && plain_c[0] > 180,
        "unhooked Premultiplied puff in EffectComposer must be neutral bright white, got {:?}",
        &plain_c[..4]
    );

    // Install cyan-only ColorHook (`r = 0`) and confirm VFX respects it inside EffectComposer
    // (AgX inset matrix lifts bright HDR cyan's R channel slightly while G & B dominate by > 80).
    let hook = ColorHook::new(
        "fn color_hook(rgb: vec3<f32>, _at: vec4<f32>) -> vec3<f32> { return vec3<f32>(0.0, rgb.g, rgb.b); }",
    )?;
    renderer.set_color_hook(Some(hook));
    composer.set_color_hook(renderer.color_hook_binding());
    renderer.render_with_composer(
        &mut composer,
        &gpu.device,
        &gpu.queue,
        &hook_scene,
        &camera,
        &target,
    );
    let hooked_rgba = target.read_rgba(&gpu.device, &gpu.queue)?;
    let center = &hooked_rgba[((h as usize / 2) * w as usize + (w as usize / 2)) * 4..];
    assert!(
        center[1] > center[0] + 75 && center[2] > center[0] + 75 && center[0] + 60 < plain_c[0],
        "ColorHook inside EffectComposer must recolor VfxPass output from {:?} to cyan, got {:?}",
        &plain_c[..4],
        &center[..4]
    );
    renderer.set_color_hook(None);
    composer.set_color_hook(None);

    if let Some(out_path) = std::env::var_os("RELIC_VFX_SCREENSHOT_OUT") {
        capture_showcase_screenshot(&gpu, std::path::Path::new(&out_path))?;
    }

    Ok(())
}

fn build_wispy_smoke_flipbook(cols: u32, rows: u32, cell_px: u32) -> Texture2D {
    let w = cols * cell_px;
    let h = rows * cell_px;
    let total_frames = (cols * rows).max(1);
    let mut data = vec![0_u8; (w * h * 4) as usize];
    for fy in 0..rows {
        for fx in 0..cols {
            let f_idx = fy * cols + fx;
            let phase = f_idx as f32 / total_frames as f32;
            let swirl = phase * std::f32::consts::TAU;
            for py in 0..cell_px {
                for px in 0..cell_px {
                    let u = (px as f32 + 0.5) / cell_px as f32 * 2.0 - 1.0;
                    let v = (py as f32 + 0.5) / cell_px as f32 * 2.0 - 1.0;
                    let r = (u * u + v * v).sqrt();
                    let angle = v.atan2(u);
                    let lobe1 = 0.5 + 0.5 * (angle * 3.0 + swirl + r * 3.5).sin();
                    let lobe2 = 0.5 + 0.5 * (angle * 5.0 - swirl * 1.4 - r * 5.0).cos();
                    let noise = 0.62 + 0.24 * lobe1 + 0.14 * lobe2;
                    let radial = (1.0 - (r / (0.82 + 0.16 * noise)).clamp(0.0, 1.0)).powi(2);
                    let alpha = (radial * (0.75 + 0.25 * lobe1)).clamp(0.0, 1.0);
                    let shade = (215.0 + 40.0 * lobe2).clamp(0.0, 255.0) as u8;
                    let gx = fx * cell_px + px;
                    let gy = fy * cell_px + py;
                    let o = ((gy * w + gx) * 4) as usize;
                    data[o] = shade;
                    data[o + 1] = shade;
                    data[o + 2] = shade;
                    data[o + 3] = (alpha * 255.0).round() as u8;
                }
            }
        }
    }
    Texture2D::from_rgba8(w, h, data)
}

fn capture_showcase_screenshot(
    gpu: &GpuContext,
    path: &std::path::Path,
) -> Result<(), Box<dyn std::error::Error>> {
    let (w, h) = (1280_u32, 720_u32);
    let target = OffscreenTarget::new(&gpu.device, w, h, TargetFormats::single_sample());
    let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());
    let mut composer = EffectComposer::with_config(
        &gpu.device,
        w,
        h,
        4,
        PostProcessConfig::default()
            .with_bloom(BloomConfig::default())
            .with_tone_mapping(ToneMapping::AgX)
            .with_exposure(1.15),
    );

    let mut scene = Scene::new()
        .with_background(0x0b0e14)
        .with_ambient_light(AmbientLight::new(0x1e293b, 0.22))
        .with_hemisphere_light(HemisphereLight::new(0x8ec5ff, 0x3b2314, 0.45))
        .with_directional_light(
            DirectionalLight::new(Vec3::new(-0.55, 0.65, -0.52), 3.2)
                .with_color_hex(0xffcf87)
                .with_cast_shadow(true),
        );

    let stone_tex = scene.add_texture(Texture2D::checkerboard(256, 16, 0x2b303b, 0x1e222b));
    let floor_mat = StandardMaterial::dielectric_hex(0xc8d0dc, 0.62)
        .with_albedo_map(stone_tex)
        .with_uv_scale(3.0, 3.0);
    scene.add_mesh(Mesh::new(PlaneGeometry::new(16.0, 16.0), floor_mat));

    // Intersecting rear/side stone wall & brazier pedestal to showcase soft depth-fade (zero hard seams!).
    let wall_mat = StandardMaterial::dielectric_hex(0x394150, 0.75);
    scene
        .add_mesh(Mesh::new(BoxGeometry::new(7.5, 4.2, 0.45), wall_mat).with_xyz(-0.4, 2.1, -0.65));
    scene.add_mesh(
        Mesh::new(
            BoxGeometry::new(1.1, 0.55, 1.1),
            StandardMaterial::obsidian(),
        )
        .with_xyz(-0.6, 0.275, 0.0),
    );

    // 1. Billowing backlit 4x4 flipbook volumetric smoke plume intersecting both wall and floor.
    let smoke_tex = scene.add_texture(build_wispy_smoke_flipbook(4, 4, 48));
    let smoke_cfg = VfxConfig::lit_smoke()
        .with_seed(101)
        .with_max_particles(160)
        .with_spawn_rate(34.0)
        .with_texture(smoke_tex)
        .with_flipbook(FlipbookAtlas::new(4, 4).with_cross_fade(true))
        .with_soft_fade_distance(0.85)
        .with_lit_factor(0.95)
        .with_backlighting(0.95)
        .with_initial_velocity(Vec3::new(0.22, 1.25, 0.05))
        .with_size_curve(VfxSizeCurve::from_keys(&[
            (0.0, 0.48),
            (0.35, 1.05),
            (1.0, 1.85),
        ]))
        .with_color_curve(VfxColorCurve::from_keys(&[
            (0.0, [0.92, 0.88, 0.84, 0.0]),
            (0.15, [0.92, 0.90, 0.88, 0.68]),
            (0.6, [0.76, 0.78, 0.84, 0.48]),
            (1.0, [0.62, 0.66, 0.74, 0.0]),
        ]));
    scene.add_vfx_emitter(VfxEmitter::new(smoke_cfg).with_xyz(-0.6, 0.55, -0.15));

    // 2. Premultiplied warm fire-core puffs at the brazier mouth.
    let fire_cfg = VfxConfig::new()
        .with_seed(202)
        .with_max_particles(72)
        .with_spawn_rate(42.0)
        .with_emitter_radius(0.16)
        .with_lifetime_range(0.45, 0.85)
        .with_initial_velocity(Vec3::new(0.08, 1.5, 0.0))
        .with_velocity_spread(Vec3::new(0.35, 0.3, 0.35))
        .with_turbulence(1.8, 2.5)
        .with_blend_mode(VfxBlendMode::Premultiplied)
        .with_soft_fade_distance(0.45)
        .with_size_curve(VfxSizeCurve::bell(0.28, 0.35, 0.58, 0.18))
        .with_color_curve(VfxColorCurve::from_keys(&[
            (0.0, [5.0, 2.8, 0.9, 0.25]),
            (0.35, [3.2, 1.0, 0.18, 0.55]),
            (0.75, [0.35, 0.28, 0.26, 0.45]),
            (1.0, [0.18, 0.18, 0.20, 0.0]),
        ]));
    scene.add_vfx_emitter(VfxEmitter::new(fire_cfg).with_xyz(-0.6, 0.58, 0.0));

    // 3. Velocity-stretched HDR additive sparks arcing across the courtyard.
    let sparks_cfg = VfxConfig::sparks()
        .with_seed(303)
        .with_max_particles(220)
        .with_spawn_rate(110.0)
        .with_burst_count(36)
        .with_initial_velocity(Vec3::new(1.8, 4.6, 0.6))
        .with_velocity_spread(Vec3::new(2.2, 1.6, 1.8))
        .with_velocity_stretch(0.22)
        .with_max_velocity_stretch(7.5)
        .with_size_curve(VfxSizeCurve::linear(0.09, 0.03));
    scene.add_vfx_emitter(VfxEmitter::new(sparks_cfg).with_xyz(0.85, 0.35, 0.45));

    // Warm simulation for 3.2 seconds at 60 Hz using deterministic dt steps.
    for step in 0..192_i32 {
        let jitter_dt = (1.0 / 60.0) * (0.98 + 0.04 * hash(step, 3));
        scene.step_vfx(jitter_dt);
    }

    let camera = PerspectiveCamera::new(0.62, w as f32 / h as f32, 0.1, 80.0)
        .look_at(Vec3::new(0.4, 1.85, 5.4), Vec3::new(-0.1, 1.45, 0.0));

    renderer.render_with_composer(
        &mut composer,
        &gpu.device,
        &gpu.queue,
        &scene,
        &camera,
        &target,
    );
    let rgba = target.read_rgba(&gpu.device, &gpu.queue)?;
    let png = encode_png(&Texture2D::from_rgba8(w, h, rgba));
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(path, png)?;
    Ok(())
}
