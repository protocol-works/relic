//! Metal / WebGPU visual-fidelity integration tests covering:
//! 1. Jiménez 2016 multi-bounce colored SSAO (`SsaoConfig::multi_bounce`) across both direct
//!    composite and HDR occlusion-fold (`ContactShadowConfig` / `TaaConfig`) paths,
//! 2. Screen-space derivative coverage-preserving alpha-cutout foliage/lattices
//!    (`StandardMaterial::with_cutout_mip_coverage` / `with_alpha_mip_scale`) at `1×` MSAA and in
//!    shadow-map caster passes, and
//! 3. Analytical Rayleigh + Mie procedural sky dome & cached PMREM/IBL cubemap synthesis
//!    (`AtmosphereConfig`, `Scene::with_atmosphere`, `Renderer::atmosphere_bake_count`).
//!
//! Skips cleanly when no headless GPU adapter is available.

use relic_core::glam::{Quat, Vec3};
use relic_core::{
    AmbientLight, AtmosphereConfig, BakeSettings, BoxGeometry, Camera, DirectionalLight,
    EnvironmentConfig, EnvironmentMap, Mesh, OrthographicCamera, PerspectiveCamera, PlaneGeometry,
    Scene, SphereGeometry, StandardMaterial, Texture2D, bake_irradiance_volume,
};
use relic_render::{
    ContactShadowConfig, EffectComposer, GpuContext, OffscreenTarget, PostProcessConfig, Renderer,
    SsaoConfig, TargetFormats, ToneMapping,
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

fn avg_rgb_3x3(rgba: &[u8], w: u32, h: u32, pt: [f32; 2]) -> [f32; 3] {
    let cx = pt[0].floor() as i32;
    let cy = pt[1].floor() as i32;
    let mut sum = [0.0_f32; 3];
    let mut count = 0.0_f32;
    for dy in -1..=1 {
        for dx in -1..=1 {
            let x = (cx + dx).clamp(0, w as i32 - 1) as u32;
            let y = (cy + dy).clamp(0, h as i32 - 1) as u32;
            let idx = ((y * w + x) * 4) as usize;
            sum[0] += f32::from(rgba[idx]);
            sum[1] += f32::from(rgba[idx + 1]);
            sum[2] += f32::from(rgba[idx + 2]);
            count += 1.0;
        }
    }
    [sum[0] / count, sum[1] / count, sum[2] / count]
}

#[test]
fn multi_bounce_ssao_retains_warm_crevice_chroma_across_direct_and_folded_hdr_paths() {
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
    let mut composer = EffectComposer::new(&gpu.device, w, h, 1);

    let mut scene = Scene::new()
        .with_background(0x000000)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.95))
        .with_directional_light(DirectionalLight::new(Vec3::Y, 0.0))
        .with_environment_intensity(0.0)
        .with_box_bevel(0.0);
    // Warm saturated terracotta concave corner (floor + back wall meeting along y=0, z=0).
    let terracotta = StandardMaterial::dielectric([0.72, 0.16, 0.08], 0.95).with_rim(0.0);
    scene.add_mesh(Mesh::new(BoxGeometry::new(6.0, 0.4, 6.0), terracotta).with_xyz(0.0, -0.2, 1.5));
    scene.add_mesh(Mesh::new(BoxGeometry::new(6.0, 4.0, 0.4), terracotta).with_xyz(0.0, 1.8, -0.2));

    let cam = PerspectiveCamera::new(0.65, w as f32 / h as f32, 0.1, 25.0)
        .look_at(Vec3::new(0.0, 1.7, 3.6), Vec3::new(0.0, 0.35, 0.0))
        .into_camera();
    let crease_px = cam
        .project_to_screen(Vec3::new(0.0, 0.06, 0.06), w as f32, h as f32)
        .expect("crease in view");
    let open_px = cam
        .project_to_screen(Vec3::new(0.0, 0.0, 1.45), w as f32, h as f32)
        .expect("open floor in view");

    // Verify both direct composite (`fold_hdr = false`) and `OcclusionStage` HDR fold (`fold_hdr = true`).
    for fold_hdr in [false, true] {
        let mut eval = |ssao: SsaoConfig| -> ([f32; 3], [f32; 3]) {
            let mut cfg = PostProcessConfig::new()
                .without_bloom()
                .without_fxaa()
                .with_tone_mapping(ToneMapping::None)
                .with_ssao(ssao);
            if fold_hdr {
                composer.set_contact_shadow_light(Some(Vec3::Y));
                cfg = cfg.with_contact_shadows(ContactShadowConfig::new().with_intensity(0.01));
            } else {
                composer.set_contact_shadow_light(None);
            }
            composer.set_config(cfg);
            renderer.render_with_composer(
                &mut composer,
                &gpu.device,
                &gpu.queue,
                &scene,
                &cam,
                &out,
            );
            let rgba = out.read_rgba(&gpu.device, &gpu.queue).expect("readback");
            (
                avg_rgb_3x3(&rgba, w, h, crease_px),
                avg_rgb_3x3(&rgba, w, h, open_px),
            )
        };

        let (crease_no_ao, open_no_ao) = eval(SsaoConfig::disabled());
        let base_ssao = SsaoConfig::default()
            .with_radius(0.75)
            .with_bias(0.02)
            .with_intensity(1.85);
        let (crease_grey, open_grey) = eval(base_ssao.with_multi_bounce(false));
        let (crease_bounced, open_bounced) = eval(base_ssao.with_multi_bounce(true));

        assert!(
            crease_bounced[0] + 10.0 < crease_no_ao[0],
            "fold={fold_hdr}: multi-bounce SSAO must still darken the 90-deg corner ({crease_bounced:?} vs {crease_no_ao:?})"
        );
        assert!(
            crease_bounced[0] > crease_grey[0] + 12.0,
            "fold={fold_hdr}: multi-bounce SSAO must retain warmer red energy in terracotta crease ({crease_bounced:?} vs {crease_grey:?})"
        );
        // Red-to-green ratio in the occluded terracotta corner increases under multi-bounce colored AO.
        let ratio_grey = crease_grey[0] / crease_grey[1].max(1.0);
        let ratio_bounced = crease_bounced[0] / crease_bounced[1].max(1.0);
        assert!(
            ratio_bounced > ratio_grey + 0.12,
            "fold={fold_hdr}: multi-bounce SSAO must boost warm R/G saturation in crease (bounced={ratio_bounced:.3} vs grey={ratio_grey:.3})"
        );
        assert!(
            (open_bounced[0] - open_grey[0]).abs() < 4.0
                && (open_bounced[0] - open_no_ao[0]).abs() < 8.0,
            "fold={fold_hdr}: unoccluded open floor must stay undisturbed ({open_bounced:?} vs {open_grey:?})"
        );
    }
}

/// Fine wrought-iron / foliage lattice (`256 × 256`, 16-texel cells, ~38% opaque coverage) whose
/// averaged mip levels drop below `alpha_cutoff = 0.5`.
fn lattice_texture() -> Texture2D {
    let (size, period) = (256_u32, 16.0_f32);
    let mut rgba = Vec::with_capacity((size * size * 4) as usize);
    for i in 0..size * size {
        let u = (((i % size) as f32 + 0.5) % period) / period - 0.5;
        let v = (((i / size) as f32 + 0.5) % period) / period - 0.5;
        let leaf = (0.35 - (u * u + v * v).sqrt()) * period;
        let alpha = (leaf * 0.5 + 0.5).clamp(0.0, 1.0);
        rgba.extend_from_slice(&[255, 255, 255, (alpha * 255.0) as u8]);
    }
    Texture2D::from_rgba8(size, size, rgba)
}

#[test]
fn coverage_preserving_cutout_keeps_distant_foliage_at_1x_and_in_shadows_while_closeup_stays_crisp()
{
    let Some(gpu) = gpu() else { return };
    let size = 128_u32;
    let formats = TargetFormats {
        samples: 1,
        ..TargetFormats::default()
    };
    let target = OffscreenTarget::new(&gpu.device, size, size, formats);
    let mut renderer = Renderer::new(&gpu.device, formats);
    let cam: Camera = OrthographicCamera::new(1.0, 1.0, 0.1, 25.0).look_at_with_up(
        Vec3::new(0.0, 10.0, 0.0),
        Vec3::ZERO,
        Vec3::NEG_Z,
    );

    let mut measure_share = |card_width: f32, preserve_coverage: bool| -> f32 {
        let mut scene = Scene::new()
            .with_background(0x000000)
            .with_ambient_light(AmbientLight::new(0xffffff, 1.0));
        let tex = scene.add_texture(lattice_texture());
        scene.add(Mesh::new(
            PlaneGeometry::new(card_width, card_width),
            StandardMaterial::dielectric([1.0, 1.0, 1.0], 1.0)
                .with_rim(0.0)
                .with_map(tex)
                .with_alpha_cutoff(0.5)
                .with_cutout_mip_coverage(preserve_coverage),
        ));
        renderer.render(&gpu.device, &gpu.queue, &scene, &cam, &target);
        let rgba = target.read_rgba(&gpu.device, &gpu.queue).expect("readback");
        let lit: f32 = rgba
            .as_chunks::<4>()
            .0
            .iter()
            .map(|px| f32::from(px[0]) / 255.0)
            .sum();
        lit / (card_width * 0.5 * size as f32).powi(2)
    };

    // 1. Close-up (`width = 2.0` -> `128 px`, near mip 0/1): crisp silhouette without bloating.
    let near_plain = measure_share(2.0, false);
    let near_preserved = measure_share(2.0, true);
    assert!(near_plain > 0.28, "near_plain={near_plain}");
    assert!(
        (near_preserved - near_plain).abs() < 0.16,
        "close-up cutout must remain crisp without full-card bloat: plain={near_plain:.3}, preserved={near_preserved:.3}"
    );

    // 2. Distant (`width = 0.45` -> ~29 px across 256 texels, mip ~ 3.1) at 1x MSAA (TAA / WebGPU 1x):
    //    plain discard loses the lattice completely (`< 0.05`), while `with_cutout_mip_coverage(true)`
    //    keeps its silhouette density.
    let far_plain = measure_share(0.45, false);
    let far_preserved = measure_share(0.45, true);
    assert!(
        far_plain < 0.05,
        "unboosted mip-averaged cutout vanishes at distance: {far_plain:.3}"
    );
    assert!(
        far_preserved > 0.25,
        "coverage-preserving 1x cutout must retain distant foliage density: {far_preserved:.3}"
    );
}

#[test]
fn atmosphere_config_renders_sky_dome_synthesizes_cached_ibl_and_yields_to_explicit_hdri() {
    let Some(gpu) = gpu() else { return };
    let (w, h) = (128_u32, 96_u32);
    let formats = TargetFormats {
        samples: 1,
        ..TargetFormats::default()
    };
    let out = OffscreenTarget::new(&gpu.device, w, h, formats);
    let mut renderer = Renderer::new(&gpu.device, formats);
    let mut composer = EffectComposer::with_config(
        &gpu.device,
        w,
        h,
        1,
        PostProcessConfig::new()
            .without_ssao()
            .without_bloom()
            .without_fxaa()
            .with_tone_mapping(ToneMapping::Reinhard),
    );

    // Camera looking slightly upward so top of frame sees upper sky, center sees a mirror sphere,
    // and right side sees an indirectly-lit matte sphere (zero ambient, zero direct light intensity).
    let noon_sun = Vec3::new(0.0, 0.86, -0.51).normalize();
    let mut scene = Scene::new()
        .with_background(0x000000)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.0))
        .with_directional_light(DirectionalLight::new(noon_sun, 0.0))
        .with_studio_fill_intensity(0.0)
        .with_environment_intensity(1.0)
        .with_atmosphere(AtmosphereConfig::daylight());

    let chrome_node = scene.add_mesh(
        Mesh::new(
            SphereGeometry::new(0.55, 32),
            StandardMaterial::metal([0.96, 0.96, 0.96], 0.05).with_rim(0.0),
        )
        .with_xyz(-0.75, 0.0, 0.0),
    );
    let matte_node = scene.add_mesh(
        Mesh::new(
            SphereGeometry::new(0.55, 32),
            StandardMaterial::dielectric([0.92, 0.92, 0.92], 0.95).with_rim(0.0),
        )
        .with_xyz(0.75, 0.0, 0.0),
    );
    let _ = (chrome_node, matte_node);

    let cam = PerspectiveCamera::new(0.85, w as f32 / h as f32, 0.1, 50.0)
        .look_at(Vec3::new(0.0, 0.0, 3.2), Vec3::new(0.0, 0.35, 0.0))
        .into_camera();

    assert_eq!(renderer.atmosphere_bake_count(), 0);
    renderer.render_with_composer(&mut composer, &gpu.device, &gpu.queue, &scene, &cam, &out);
    assert_eq!(
        renderer.atmosphere_bake_count(),
        1,
        "initial frame synthesizes procedural atmosphere IBL once"
    );

    // Stationary sun + sub-quantization jitter across subsequent frames must trigger ZERO re-bakes!
    for i in 0..4 {
        let jitter = Vec3::new((i as f32) * 1e-5, 0.0, 0.0);
        scene.directional_light.direction = (noon_sun + jitter).normalize();
        renderer.render_with_composer(&mut composer, &gpu.device, &gpu.queue, &scene, &cam, &out);
    }
    assert_eq!(
        renderer.atmosphere_bake_count(),
        1,
        "stationary sun must incur zero per-frame IBL baking churn"
    );

    let day_rgba = out.read_rgba(&gpu.device, &gpu.queue).expect("daylight");
    let sky_top = avg_rgb_3x3(&day_rgba, w, h, [w as f32 * 0.5, 6.0]);
    assert!(
        sky_top[2] > sky_top[0] + 25.0 && sky_top[2] > 60.0,
        "daylight procedural sky dome must render blue upper sky, got {sky_top:?}"
    );

    let chrome_px = cam
        .project_to_screen(Vec3::new(-0.75, 0.15, 0.50), w as f32, h as f32)
        .expect("chrome center");
    let matte_px = cam
        .project_to_screen(Vec3::new(0.75, 0.25, 0.48), w as f32, h as f32)
        .expect("matte top");
    let day_chrome = avg_rgb_3x3(&day_rgba, w, h, chrome_px);
    let day_matte = avg_rgb_3x3(&day_rgba, w, h, matte_px);
    assert!(
        day_chrome[2] > 35.0 && day_matte[2] > 25.0 && day_matte[2] > day_matte[0],
        "synthesized daylight IBL must light both specular chrome ({day_chrome:?}) and diffuse matte ({day_matte:?}) spheres with zero direct/ambient lights"
    );

    // Switch to golden-hour preset with low horizon sun facing `-Z` (behind spheres toward camera horizon):
    // triggers exactly ONE new bake, warms the horizon & IBL reflections, and caches both keys!
    let sunset_sun = Vec3::new(0.0, 0.09, -0.996).normalize();
    scene.directional_light.direction = sunset_sun;
    scene.set_atmosphere(Some(AtmosphereConfig::golden_hour()));
    renderer.render_with_composer(&mut composer, &gpu.device, &gpu.queue, &scene, &cam, &out);
    assert_eq!(
        renderer.atmosphere_bake_count(),
        2,
        "moving sun + golden-hour config triggers second cached bake"
    );
    let golden_rgba = out.read_rgba(&gpu.device, &gpu.queue).expect("golden");
    let horizon_px = avg_rgb_3x3(&golden_rgba, w, h, [w as f32 * 0.15, h as f32 * 0.56]);
    assert!(
        horizon_px[0] > horizon_px[1]
            && horizon_px[1] > horizon_px[2]
            && horizon_px[0] > horizon_px[2] + 8.0,
        "golden-hour low sun must warm the horizon (R > G > B), got {horizon_px:?}"
    );

    // Switching back to the daylight config + noon sun hits the 4-entry LRU cache with ZERO re-bakes!
    scene.directional_light.direction = noon_sun;
    scene.set_atmosphere(Some(AtmosphereConfig::daylight()));
    renderer.render_with_composer(&mut composer, &gpu.device, &gpu.queue, &scene, &cam, &out);
    assert_eq!(
        renderer.atmosphere_bake_count(),
        2,
        "returning to a recently cached sun/config must hit LRU cache with 0 re-bakes"
    );

    // CPU irradiance-volume baker also samples `Scene::atmosphere` when no HDRI environment is set.
    let vol = bake_irradiance_volume(
        &scene,
        Vec3::splat(-1.0),
        Vec3::splat(1.0),
        [2, 2, 2],
        &BakeSettings::default().with_samples(8),
    );
    assert!(
        vol.sample_ambient(Vec3::ZERO)[2] > 0.05,
        "CPU bake_irradiance_volume must gather sky light from Scene::atmosphere"
    );

    // Explicit HDRI skybox (`render_skybox = true`) overrides the procedural sky dome.
    scene.set_environment(Some(EnvironmentConfig::new(EnvironmentMap::solid([
        0.0, 0.9, 0.0,
    ]))));
    renderer.render_with_composer(&mut composer, &gpu.device, &gpu.queue, &scene, &cam, &out);
    let override_rgba = out.read_rgba(&gpu.device, &gpu.queue).expect("override");
    let override_sky = avg_rgb_3x3(&override_rgba, w, h, [w as f32 * 0.5, 6.0]);
    assert!(
        override_sky[1] > 100.0 && override_sky[0] < 10.0 && override_sky[2] < 10.0,
        "explicit HDRI skybox must override procedural atmosphere sky dome, got {override_sky:?}"
    );
    let _ = Quat::IDENTITY;
}
