//! Unit and Metal / WebGPU regression tests for Visibility-Bitmask Screen-Space Indirect Lighting
//! (`SsaoConfig::vbgi`, Therrien et al. 2023):
//!
//! 1. `vbgi: false` leaves baseline SSAO bit-identical and allocates zero VBGI pipelines/targets.
//! 2. `vbgi: true` bounces 1-bounce colored diffuse radiance from bright colored surfaces onto
//!    adjacent neutral receivers (scaling with `gi_intensity`, respecting emitter orientation).
//! 3. `vbgi: true` with `gi_thickness` reduces false over-darkening behind thin railings/slats
//!    compared to classic SSAO and thick-blocker horizons while preserving 90° solid corner AO.
//! 4. Direct composite and `OcclusionStage` HDR chain (`ContactShadowConfig`, `BokehConfig`,
//!    `TaaConfig`) fold both AO and indirect RGB bounce once without double-darkening.

use relic_core::glam::Vec3;
use relic_core::{
    AmbientLight, BoxGeometry, DirectionalLight, Mesh, PerspectiveCamera, PlaneGeometry, Scene,
    StandardMaterial,
};
use relic_render::{
    BokehConfig, ContactShadowConfig, EffectComposer, EmbeddedViewport, GpuContext,
    GpuContextOptions, OffscreenTarget, PostProcessConfig, Renderer, SsaoConfig, TaaConfig,
    TargetFormats, ToneMapping, supports_gpu_timings,
};

fn gpu() -> Option<GpuContext> {
    match GpuContext::headless() {
        Ok(ctx) => Some(ctx),
        Err(err) => {
            eprintln!("skipping GPU test: {err}");
            None
        }
    }
}

fn avg_rgb(rgba: &[u8], w: u32, h: u32, pt: [f32; 2], radius: i32) -> [f32; 3] {
    let cx = pt[0].floor() as i32;
    let cy = pt[1].floor() as i32;
    let mut sum = [0.0_f32; 3];
    let mut count = 0.0_f32;
    for dy in -radius..=radius {
        for dx in -radius..=radius {
            let x = (cx + dx).clamp(0, w as i32 - 1) as u32;
            let y = (cy + dy).clamp(0, h as i32 - 1) as u32;
            let idx = ((y * w + x) * 4) as usize;
            sum[0] += f32::from(rgba[idx]);
            sum[1] += f32::from(rgba[idx + 1]);
            sum[2] += f32::from(rgba[idx + 2]);
            count += 1.0;
        }
    }
    sum.map(|s| s / count)
}

fn luma(rgb: [f32; 3]) -> f32 {
    0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
}

fn max_diff(a: &[u8], b: &[u8]) -> u8 {
    a.iter()
        .zip(b)
        .map(|(x, y)| x.abs_diff(*y))
        .max()
        .unwrap_or(0)
}

#[test]
fn ssao_config_vbgi_defaults_and_builders_preserve_backwards_compatibility() {
    let def = SsaoConfig::default();
    assert!(def.enabled);
    assert!(!def.vbgi);
    assert!((def.gi_intensity - 1.0).abs() < 1e-6);
    assert!((def.gi_thickness - 0.35).abs() < 1e-6);

    let dis = SsaoConfig::disabled();
    assert!(!dis.enabled);
    assert!(!dis.vbgi);

    let custom = SsaoConfig::default()
        .with_vbgi(true)
        .with_gi_intensity(1.4)
        .with_gi_thickness(0.22)
        .with_half_res(true);
    assert!(custom.vbgi);
    assert!(custom.half_res);
    assert!((custom.gi_intensity - 1.4).abs() < 1e-6);
    assert!((custom.gi_thickness - 0.22).abs() < 1e-6);
}

#[test]
fn vbgi_false_matches_baseline_ssao_and_toggling_releases_attachments_cleanly() {
    let Some(gpu) = gpu() else { return };
    let (w, h) = (160_u32, 120_u32);
    let out = OffscreenTarget::new(
        &gpu.device,
        w,
        h,
        TargetFormats {
            samples: 1,
            ..TargetFormats::default()
        },
    );

    let mut scene = Scene::new()
        .with_background(0x080a0e)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.6))
        .with_directional_light(DirectionalLight::new(Vec3::new(-0.5, 1.0, 0.6), 1.2))
        .with_studio_fill_intensity(0.0);
    scene.add_mesh(Mesh::new(
        PlaneGeometry::new(10.0, 10.0),
        StandardMaterial::dielectric([0.8, 0.8, 0.8], 0.9),
    ));
    scene.add_mesh(
        Mesh::new(
            BoxGeometry::new(1.4, 1.4, 1.4),
            StandardMaterial::dielectric([0.9, 0.2, 0.15], 0.7),
        )
        .with_xyz(0.0, 0.7, 0.0),
    );
    let cam = PerspectiveCamera::new(0.75, w as f32 / h as f32, 0.1, 40.0)
        .look_at(Vec3::new(1.8, 2.0, 3.4), Vec3::new(0.0, 0.5, 0.0))
        .into_camera();

    for (samples, half_res) in [(1_u32, false), (1, true), (4, false), (4, true)] {
        let base_cfg = PostProcessConfig::new()
            .without_bloom()
            .without_fxaa()
            .with_ssao(SsaoConfig::default().with_half_res(half_res));

        // Fresh baseline composer that never enables VBGI.
        let mut ref_renderer = Renderer::new(&gpu.device, out.formats());
        let mut ref_composer = EffectComposer::with_config(&gpu.device, w, h, samples, base_cfg);
        ref_renderer.render_with_composer(
            &mut ref_composer,
            &gpu.device,
            &gpu.queue,
            &scene,
            &cam,
            &out,
        );
        assert!(!ref_composer.has_vbgi_attachments());
        assert!(!ref_composer.has_vbgi_pipelines());
        assert!(ref_composer.has_ssao_attachments());
        let ref_bytes = ref_composer.estimated_post_attachment_bytes();
        let ref_rgba = out.read_rgba(&gpu.device, &gpu.queue).expect("readback");

        // Second composer: enable VBGI, render, then toggle `vbgi` back to `false` and verify
        // bit-identical output and exact attachment byte parity with baseline SSAO.
        let mut toggle_composer = EffectComposer::with_config(
            &gpu.device,
            w,
            h,
            samples,
            base_cfg.with_ssao(base_cfg.ssao.with_vbgi(true)),
        );
        ref_renderer.render_with_composer(
            &mut toggle_composer,
            &gpu.device,
            &gpu.queue,
            &scene,
            &cam,
            &out,
        );
        assert!(toggle_composer.has_vbgi_attachments());
        assert!(toggle_composer.has_vbgi_pipelines());

        toggle_composer.set_config(base_cfg);
        assert!(!toggle_composer.has_vbgi_attachments());
        ref_renderer.render_with_composer(
            &mut toggle_composer,
            &gpu.device,
            &gpu.queue,
            &scene,
            &cam,
            &out,
        );
        let restored_rgba = out.read_rgba(&gpu.device, &gpu.queue).expect("readback");
        assert_eq!(
            toggle_composer.estimated_post_attachment_bytes(),
            ref_bytes,
            "samples={samples}, half_res={half_res}: SSAO bytes must match after disabling VBGI"
        );
        assert_eq!(
            max_diff(&ref_rgba, &restored_rgba),
            0,
            "samples={samples}, half_res={half_res}: vbgi=false must produce bit-identical output to baseline SSAO"
        );
    }
}

#[test]
fn vbgi_bounces_colored_light_from_bright_wall_onto_adjacent_neutral_floor() {
    let Some(gpu) = gpu() else { return };
    let (w, h) = (192_u32, 144_u32);
    let out = OffscreenTarget::new(
        &gpu.device,
        w,
        h,
        TargetFormats {
            samples: 1,
            ..TargetFormats::default()
        },
    );
    let mut renderer = Renderer::new(&gpu.device, out.formats());

    let build_scene = |wall_rgb: [f32; 3]| -> Scene {
        let mut scene = Scene::new()
            .with_background(0x000000)
            .with_ambient_light(AmbientLight::new(0xffffff, 0.22))
            .with_directional_light(DirectionalLight::new(Vec3::Y, 0.0))
            .with_environment_intensity(0.0)
            .with_studio_fill_intensity(0.0)
            .with_box_bevel(0.0);
        // Neutral matte grey floor.
        scene.add_mesh(
            Mesh::new(
                BoxGeometry::new(8.0, 0.4, 8.0),
                StandardMaterial::dielectric([0.82, 0.82, 0.82], 0.95).with_rim(0.0),
            )
            .with_xyz(0.0, -0.2, 2.0),
        );
        // Bright colored back wall along `z = 0`.
        scene.add_mesh(
            Mesh::new(
                BoxGeometry::new(6.0, 3.2, 0.4),
                StandardMaterial::emissive(wall_rgb, 2.4),
            )
            .with_xyz(0.0, 1.6, -0.2),
        );
        scene
    };

    let red_scene = build_scene([1.0, 0.03, 0.02]);
    let green_scene = build_scene([0.03, 1.0, 0.05]);
    let cam = PerspectiveCamera::new(0.75, w as f32 / h as f32, 0.1, 30.0)
        .look_at(Vec3::new(0.0, 2.1, 4.2), Vec3::new(0.0, 0.35, 0.4))
        .into_camera();

    let near_floor_px = cam
        .project_to_screen(Vec3::new(0.0, 0.0, 0.45), w as f32, h as f32)
        .expect("near floor in view");
    let far_floor_px = cam
        .project_to_screen(Vec3::new(0.0, 0.0, 2.65), w as f32, h as f32)
        .expect("far floor in view");

    for (samples, half_res) in [(1_u32, false), (1, true), (4, true)] {
        let mut composer = EffectComposer::new(&gpu.device, w, h, samples);
        let mut eval = |scene: &Scene, ssao: SsaoConfig| -> ([f32; 3], [f32; 3]) {
            composer.set_config(
                PostProcessConfig::new()
                    .without_bloom()
                    .without_fxaa()
                    .with_tone_mapping(ToneMapping::Aces)
                    .with_ssao(ssao.with_half_res(half_res)),
            );
            renderer.render_with_composer(
                &mut composer,
                &gpu.device,
                &gpu.queue,
                scene,
                &cam,
                &out,
            );
            let rgba = out.read_rgba(&gpu.device, &gpu.queue).expect("readback");
            (
                avg_rgb(&rgba, w, h, near_floor_px, 2),
                avg_rgb(&rgba, w, h, far_floor_px, 2),
            )
        };

        let base_ssao = SsaoConfig::default().with_radius(0.85).with_intensity(1.1);
        let (near_ssao, _far_ssao) = eval(&red_scene, base_ssao.with_vbgi(false));
        let (near_zero_gi, _) = eval(&red_scene, base_ssao.with_vbgi(true).with_gi_intensity(0.0));
        let (near_red_1x, far_red_1x) =
            eval(&red_scene, base_ssao.with_vbgi(true).with_gi_intensity(1.0));
        let (near_red_2x, _) = eval(&red_scene, base_ssao.with_vbgi(true).with_gi_intensity(1.8));
        let (near_green, _) = eval(
            &green_scene,
            base_ssao.with_vbgi(true).with_gi_intensity(1.0),
        );

        // Classic SSAO and `gi_intensity = 0` add zero red bounce from the red wall
        // (analytic sky hemisphere ambient on the upward floor is slightly cool: R <= G <= B).
        let base_red_excess = near_ssao[0] - 0.5 * (near_ssao[1] + near_ssao[2]);
        let zero_gi_red_excess = near_zero_gi[0] - 0.5 * (near_zero_gi[1] + near_zero_gi[2]);
        assert!(
            base_red_excess < 2.0,
            "samples={samples}, half={half_res}: baseline SSAO must not tint neutral floor red: {near_ssao:?}"
        );
        assert!(
            zero_gi_red_excess < 2.0,
            "samples={samples}, half={half_res}: gi_intensity=0 must add zero red color bounce: {near_zero_gi:?}"
        );

        // VBGI with red wall warms the adjacent neutral floor strongly in R over G and B, and over baseline SSAO.
        let red_excess_1x = near_red_1x[0] - 0.5 * (near_red_1x[1] + near_red_1x[2]);
        let red_excess_2x = near_red_2x[0] - 0.5 * (near_red_2x[1] + near_red_2x[2]);
        assert!(
            red_excess_1x > 18.0 && near_red_1x[0] > near_ssao[0] + 15.0,
            "samples={samples}, half={half_res}: red wall must cast warm red bounce onto floor (vbgi={near_red_1x:?}, ssao={near_ssao:?})"
        );
        assert!(
            red_excess_2x > red_excess_1x + 8.0,
            "samples={samples}, half={half_res}: higher gi_intensity must boost colored bounce ({red_excess_1x:.1} -> {red_excess_2x:.1})"
        );

        // Distant floor beyond `r_gi` stays essentially neutral.
        let far_excess = far_red_1x[0] - 0.5 * (far_red_1x[1] + far_red_1x[2]);
        assert!(
            far_excess < red_excess_1x * 0.25 && far_excess < 6.0,
            "samples={samples}, half={half_res}: GI bounce must decay cleanly with distance (near={red_excess_1x:.1}, far={far_excess:.1})"
        );

        // Green wall bounces green onto the exact same floor pixels instead of red.
        assert!(
            near_green[1] > near_green[0] + 18.0 && near_green[1] > near_green[2] + 15.0,
            "samples={samples}, half={half_res}: green wall must cast green bounce onto floor: {near_green:?}"
        );
    }
}

#[test]
fn vbgi_reduces_thin_occluder_over_darkening_while_darkening_solid_90_degree_corners() {
    let Some(gpu) = gpu() else { return };
    let (w, h) = (192_u32, 144_u32);
    let out = OffscreenTarget::new(
        &gpu.device,
        w,
        h,
        TargetFormats {
            samples: 1,
            ..TargetFormats::default()
        },
    );
    let mut renderer = Renderer::new(&gpu.device, out.formats());
    let mut composer = EffectComposer::new(&gpu.device, w, h, 1);

    // Part A: Thin railing bars (`0.05m` thick) suspended `0.45m` in front of a matte receiver wall.
    let mut railing_scene = Scene::new()
        .with_background(0x000000)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.90))
        .with_directional_light(DirectionalLight::new(Vec3::Y, 0.0))
        .with_environment_intensity(0.0)
        .with_studio_fill_intensity(0.0)
        .with_box_bevel(0.0);
    let wall_mat = StandardMaterial::dielectric([0.85, 0.85, 0.85], 0.95).with_rim(0.0);
    let bar_mat = StandardMaterial::dielectric([0.25, 0.25, 0.25], 0.95).with_rim(0.0);
    // Receiver back wall front face at `z = 0.0`.
    railing_scene
        .add_mesh(Mesh::new(BoxGeometry::new(6.0, 4.0, 0.4), wall_mat).with_xyz(0.0, 0.0, -0.2));
    // Thin vertical railing bars at `z = +0.45`, leaving visible wall strips between them (`x = 0.0` is open wall!).
    for bx in [-0.48_f32, -0.16, 0.16, 0.48] {
        railing_scene.add_mesh(
            Mesh::new(BoxGeometry::new(0.05, 3.0, 0.05), bar_mat).with_xyz(bx, 0.0, 0.45),
        );
    }
    let rail_cam = PerspectiveCamera::new(0.7, w as f32 / h as f32, 0.1, 25.0)
        .look_at(Vec3::new(0.0, 0.0, 2.8), Vec3::ZERO)
        .into_camera();
    // Sample the open receiver wall directly behind the gap between bars `x = -0.16` and `x = +0.16`.
    let gap_wall_px = rail_cam
        .project_to_screen(Vec3::new(0.0, 0.0, 0.0), w as f32, h as f32)
        .expect("wall gap in view");

    let mut eval_wall = |ssao: SsaoConfig| -> f32 {
        composer.set_config(
            PostProcessConfig::new()
                .without_bloom()
                .without_fxaa()
                .with_tone_mapping(ToneMapping::None)
                .with_ssao(ssao),
        );
        renderer.render_with_composer(
            &mut composer,
            &gpu.device,
            &gpu.queue,
            &railing_scene,
            &rail_cam,
            &out,
        );
        let rgba = out.read_rgba(&gpu.device, &gpu.queue).expect("readback");
        luma(avg_rgb(&rgba, w, h, gap_wall_px, 1))
    };

    let luma_no_ao = eval_wall(SsaoConfig::disabled());
    let common_ao = SsaoConfig::default()
        .with_radius(0.85)
        .with_bias(0.02)
        .with_intensity(1.8)
        .with_multi_bounce(false)
        .with_gi_intensity(0.0);
    let luma_classic_ssao = eval_wall(common_ao.with_vbgi(false));
    let luma_vbgi_thick = eval_wall(common_ao.with_vbgi(true).with_gi_thickness(3.5));
    let luma_vbgi_thin = eval_wall(common_ao.with_vbgi(true).with_gi_thickness(0.18));

    assert!(
        luma_vbgi_thin > luma_classic_ssao + 12.0 && luma_vbgi_thin > luma_vbgi_thick + 12.0,
        "thin-occluder VBGI must avoid over-darkening behind thin railings (no_ao={luma_no_ao:.1}, vbgi_thin={luma_vbgi_thin:.1}, vbgi_thick={luma_vbgi_thick:.1}, classic_ssao={luma_classic_ssao:.1})"
    );

    // Part B: Solid 90° floor-wall architectural corner still darkens crisply under default VBGI.
    let mut corner_scene = Scene::new()
        .with_background(0x000000)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.90))
        .with_directional_light(DirectionalLight::new(Vec3::Y, 0.0))
        .with_environment_intensity(0.0)
        .with_studio_fill_intensity(0.0)
        .with_box_bevel(0.0);
    corner_scene
        .add_mesh(Mesh::new(BoxGeometry::new(8.0, 0.4, 6.0), wall_mat).with_xyz(0.0, -0.2, 2.0));
    corner_scene
        .add_mesh(Mesh::new(BoxGeometry::new(8.0, 4.0, 0.4), wall_mat).with_xyz(0.0, 1.8, -0.2));
    let corner_cam = PerspectiveCamera::new(0.75, w as f32 / h as f32, 0.1, 30.0)
        .look_at(Vec3::new(0.0, 2.2, 2.5), Vec3::new(0.0, 0.15, 0.15))
        .into_camera();
    let crease_px = corner_cam
        .project_to_screen(Vec3::new(0.0, 0.06, 0.06), w as f32, h as f32)
        .expect("crease in view");
    let open_px = corner_cam
        .project_to_screen(Vec3::new(0.0, 0.0, 1.45), w as f32, h as f32)
        .expect("open floor in view");

    let mut eval_corner = |ssao: SsaoConfig| -> (f32, f32) {
        composer.set_config(
            PostProcessConfig::new()
                .without_bloom()
                .without_fxaa()
                .with_tone_mapping(ToneMapping::None)
                .with_ssao(ssao),
        );
        renderer.render_with_composer(
            &mut composer,
            &gpu.device,
            &gpu.queue,
            &corner_scene,
            &corner_cam,
            &out,
        );
        let rgba = out.read_rgba(&gpu.device, &gpu.queue).expect("readback");
        (
            luma(avg_rgb(&rgba, w, h, crease_px, 1)),
            luma(avg_rgb(&rgba, w, h, open_px, 1)),
        )
    };
    let (crease_off, open_off) = eval_corner(SsaoConfig::disabled());
    let (crease_vbgi, open_vbgi) = eval_corner(
        SsaoConfig::default()
            .with_vbgi(true)
            .with_radius(0.65)
            .with_intensity(1.6)
            .with_gi_intensity(0.0),
    );
    assert!(
        crease_vbgi + 18.0 < crease_off && crease_vbgi + 18.0 < open_vbgi,
        "VBGI must darken solid 90-deg corner crease (off={crease_off:.1}, vbgi={crease_vbgi:.1}, open={open_vbgi:.1})"
    );
    assert!(
        (open_off - open_vbgi).abs() < 6.0,
        "VBGI must keep flat open floor un-darkened (off={open_off:.1}, vbgi={open_vbgi:.1})"
    );
}

#[test]
fn vbgi_folds_once_across_occlusion_stage_contact_shadows_and_taa() {
    let Some(gpu) = gpu() else { return };
    let (w, h) = (160_u32, 120_u32);
    let out = OffscreenTarget::new(
        &gpu.device,
        w,
        h,
        TargetFormats {
            samples: 1,
            ..TargetFormats::default()
        },
    );
    let mut renderer = Renderer::new(&gpu.device, out.formats());

    let mut scene = Scene::new()
        .with_background(0x000000)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.25))
        .with_directional_light(DirectionalLight::new(Vec3::new(0.4, 0.9, 0.3), 0.5))
        .with_environment_intensity(0.0)
        .with_studio_fill_intensity(0.0)
        .with_box_bevel(0.0);
    scene.add_mesh(
        Mesh::new(
            BoxGeometry::new(8.0, 0.4, 8.0),
            StandardMaterial::dielectric([0.82, 0.82, 0.82], 0.95).with_rim(0.0),
        )
        .with_xyz(0.0, -0.2, 2.0),
    );
    scene.add_mesh(
        Mesh::new(
            BoxGeometry::new(6.0, 3.0, 0.4),
            StandardMaterial::emissive([1.0, 0.04, 0.02], 2.2),
        )
        .with_xyz(0.0, 1.5, -0.2),
    );
    let cam = PerspectiveCamera::new(0.75, w as f32 / h as f32, 0.1, 30.0)
        .look_at(Vec3::new(0.0, 2.0, 4.0), Vec3::new(0.0, 0.3, 0.4))
        .into_camera();
    let probe_px = cam
        .project_to_screen(Vec3::new(0.0, 0.0, 0.45), w as f32, h as f32)
        .expect("probe on screen");

    for half_res in [false, true] {
        let vbgi_cfg = PostProcessConfig::new()
            .without_bloom()
            .without_fxaa()
            .with_tone_mapping(ToneMapping::Aces)
            .with_ssao(
                SsaoConfig::default()
                    .with_vbgi(true)
                    .with_half_res(half_res)
                    .with_radius(0.85)
                    .with_gi_intensity(1.2),
            );

        // 1) Direct composite (`OcclusionStage` inactive).
        let mut comp_direct = EffectComposer::with_config(&gpu.device, w, h, 1, vbgi_cfg);
        renderer.render_with_composer(
            &mut comp_direct,
            &gpu.device,
            &gpu.queue,
            &scene,
            &cam,
            &out,
        );
        let direct_rgba = out.read_rgba(&gpu.device, &gpu.queue).expect("readback");
        let direct_rgb = avg_rgb(&direct_rgba, w, h, probe_px, 2);

        // 2) `OcclusionStage` active via pinhole `BokehConfig` (no blur, moves VBGI from composite into HDR chain).
        let pinhole = BokehConfig::new()
            .with_focus_distance(4.0)
            .with_aperture_fstop(512.0);
        let mut comp_chain =
            EffectComposer::with_config(&gpu.device, w, h, 1, vbgi_cfg.with_bokeh(pinhole));
        renderer.render_with_composer(&mut comp_chain, &gpu.device, &gpu.queue, &scene, &cam, &out);
        let chain_rgba = out.read_rgba(&gpu.device, &gpu.queue).expect("readback");
        let chain_rgb = avg_rgb(&chain_rgba, w, h, probe_px, 2);

        for c in 0..3 {
            assert!(
                (direct_rgb[c] - chain_rgb[c]).abs() <= 3.5,
                "half_res={half_res}: HDR chain fold must match direct VBGI composite without double-applying (direct={direct_rgb:?}, chain={chain_rgb:?})"
            );
        }

        // 3) Combined with Contact Shadows + TAA: warm red GI bounce remains strong after settling.
        let mut comp_taa = EffectComposer::with_config(
            &gpu.device,
            w,
            h,
            1,
            vbgi_cfg
                .with_contact_shadows(ContactShadowConfig::new().with_intensity(0.4))
                .with_taa(TaaConfig::new()),
        );
        for _ in 0..4 {
            renderer.render_with_composer(
                &mut comp_taa,
                &gpu.device,
                &gpu.queue,
                &scene,
                &cam,
                &out,
            );
        }
        let taa_rgba = out.read_rgba(&gpu.device, &gpu.queue).expect("readback");
        let taa_rgb = avg_rgb(&taa_rgba, w, h, probe_px, 2);
        assert!(
            taa_rgb[0] > taa_rgb[1] + 15.0 && taa_rgb[0] > taa_rgb[2] + 15.0,
            "half_res={half_res}: VBGI + ContactShadows + TAA must preserve warm red indirect bounce: {taa_rgb:?}"
        );
    }
}

#[test]
fn vbgi_half_res_gpu_pass_timings_report_cleanly_at_1080p_and_1440p() {
    let Ok(gpu) = GpuContext::headless_with(GpuContextOptions::new().with_gpu_timings(true)) else {
        return;
    };
    if !supports_gpu_timings(&gpu.device) {
        return;
    }

    let mut scene = Scene::new()
        .with_background(0x0c1017)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.2))
        .with_directional_light(
            DirectionalLight::new(Vec3::new(-0.5, 0.9, 0.4), 2.0).with_cast_shadow(true),
        );
    scene.add_mesh(Mesh::new(
        PlaneGeometry::new(16.0, 16.0),
        StandardMaterial::dielectric([0.75, 0.75, 0.78], 0.85),
    ));
    for i in 0..9_i32 {
        let x = ((i % 3) - 1) as f32 * 2.2;
        let z = ((i / 3) - 1) as f32 * 2.2;
        let color = match i % 3 {
            0 => [0.9, 0.15, 0.1],
            1 => [0.15, 0.8, 0.25],
            _ => [0.2, 0.45, 0.95],
        };
        scene.add_mesh(
            Mesh::new(
                BoxGeometry::new(1.1, 1.6, 1.1),
                StandardMaterial::dielectric(color, 0.6),
            )
            .with_xyz(x, 0.8, z),
        );
    }

    for half_res in [true, false] {
        for (w, h, budget_ms) in [(1920_u32, 1080_u32, 1.2_f64), (2560_u32, 1440_u32, 2.0_f64)] {
            let cam = PerspectiveCamera::new(0.75, w as f32 / h as f32, 0.1, 60.0)
                .look_at(Vec3::new(0.0, 3.8, 7.2), Vec3::new(0.0, 0.6, 0.0))
                .into_camera();
            let mut viewport = EmbeddedViewport::new(&gpu.device);
            viewport.set_post_processing(Some(
                PostProcessConfig::new().with_ssao(
                    SsaoConfig::default()
                        .with_vbgi(true)
                        .with_half_res(half_res)
                        .with_radius(0.75)
                        .with_gi_intensity(1.0),
                ),
            ));
            assert!(viewport.renderer_mut().set_gpu_timings(&gpu.queue, true));

            let mut samples = Vec::new();
            let mut last_frame = 0;
            for f in 0..24 {
                let mut enc = gpu.device.create_command_encoder(&Default::default());
                viewport.encode_frame(
                    &gpu.device,
                    &gpu.queue,
                    &mut enc,
                    &scene,
                    &cam,
                    w,
                    h,
                    wgpu::TextureFormat::Rgba8UnormSrgb,
                );
                gpu.queue.submit([enc.finish()]);
                gpu.device
                    .poll(wgpu::PollType::wait_indefinitely())
                    .expect("poll");
                if f >= 6
                    && let Some(t) = viewport.renderer().gpu_timings()
                    && t.frame() > last_frame
                {
                    last_frame = t.frame();
                    if let Some(ms) = t.pass_ms("vbgi") {
                        samples.push(ms);
                    }
                }
            }
            assert!(
                !samples.is_empty(),
                "{w}x{h} (half_res={half_res}): expected timed `vbgi` GPU pass samples"
            );
            samples.sort_by(f64::total_cmp);
            let median_ms = samples[samples.len() / 2];
            let mode = if half_res { "half-res" } else { "full-res" };
            eprintln!(
                "{w}x{h} {mode} VBGI GPU pass median: {median_ms:.3} ms (target < {budget_ms:.1} ms)"
            );
            assert!(
                median_ms.is_finite() && median_ms >= 0.0,
                "{w}x{h} ({mode}): invalid VBGI GPU time {median_ms:.3} ms"
            );
            if half_res {
                assert!(
                    median_ms < budget_ms * 4.0,
                    "{w}x{h} ({mode}): unexpected VBGI GPU time {median_ms:.3} ms"
                );
            }
        }
    }
}
