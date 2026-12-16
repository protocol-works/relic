//! Unit and GPU regression tests for opt-in temporally filtered froxel volumetric fog
//! ([`FroxelFogConfig`]). Runs under both default builds (proving zero-cost no-op fallback) and
//! `--features compute` (proving directional CSM scattering, point/spot scattering, depth-aware
//! transmittance attenuation, temporal reprojection, and attachment lifecycle).

use glam::Vec3;
use relic_core::{AmbientLight, BoxGeometry, Mesh, PerspectiveCamera, Scene, StandardMaterial};
#[cfg(feature = "compute")]
use relic_core::{DirectionalLight, PointLight, SpotLight};
use relic_render::{
    EffectComposer, FroxelFogConfig, GpuContext, OffscreenTarget, PostProcessConfig, Renderer,
    TargetFormats, ToneMapping,
};

#[cfg(feature = "compute")]
fn avg_rgb_3x3(rgba: &[u8], w: u32, h: u32, cx: u32, cy: u32) -> [f32; 3] {
    let mut sum = [0.0_f32; 3];
    let mut n = 0.0_f32;
    for dy in -1..=1_i32 {
        for dx in -1..=1_i32 {
            let x = (cx as i32 + dx).clamp(0, w as i32 - 1) as u32;
            let y = (cy as i32 + dy).clamp(0, h as i32 - 1) as u32;
            let i = ((y * w + x) * 4) as usize;
            sum[0] += f32::from(rgba[i]);
            sum[1] += f32::from(rgba[i + 1]);
            sum[2] += f32::from(rgba[i + 2]);
            n += 1.0;
        }
    }
    [sum[0] / n, sum[1] / n, sum[2] / n]
}

#[cfg(feature = "compute")]
fn luma(rgb: [f32; 3]) -> f32 {
    0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
}

fn minimal_post() -> PostProcessConfig {
    PostProcessConfig::new()
        .without_ssao()
        .without_bloom()
        .without_fxaa()
        .with_tone_mapping(ToneMapping::None)
}

#[test]
fn froxel_fog_none_is_zero_cost_noop() {
    let cfg = minimal_post();
    assert!(cfg.froxel_fog.is_none());

    let Ok(gpu) = GpuContext::headless() else {
        return;
    };
    let (w, h) = (96_u32, 64_u32);
    let out = OffscreenTarget::new(
        &gpu.device,
        w,
        h,
        TargetFormats {
            samples: 1,
            ..TargetFormats::default()
        },
    );
    let mut composer = EffectComposer::with_config(&gpu.device, w, h, 1, cfg);
    let mut renderer = Renderer::new(&gpu.device, composer.hdr_formats());

    let mut scene = Scene::new()
        .with_background(0x05070a)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.4));
    scene.add_mesh(
        Mesh::new(BoxGeometry::new(1.5, 1.5, 1.5), StandardMaterial::gold())
            .with_xyz(0.0, 0.0, -4.0),
    );
    let cam = PerspectiveCamera::new(0.8, w as f32 / h as f32, 0.1, 60.0)
        .look_at(Vec3::ZERO, Vec3::new(0.0, 0.0, -4.0));

    renderer.render_with_composer(&mut composer, &gpu.device, &gpu.queue, &scene, &cam, &out);
    let pixels_none = out.read_rgba(&gpu.device, &gpu.queue).expect("readback");

    assert!(!composer.has_froxel_fog_attachments());
    assert!(!composer.has_lazy_stage_pipelines());
    assert!(!composer.needs_scene_depth());
    assert_eq!(composer.estimated_post_attachment_bytes(), 0);

    // Without the `compute` feature, enabling `froxel_fog` must gracefully fall back to a
    // zero-cost no-op producing bit-identical pixels.
    #[cfg(not(feature = "compute"))]
    {
        composer.set_config(cfg.with_froxel_fog(FroxelFogConfig::new().with_density(0.1)));
        renderer.render_with_composer(&mut composer, &gpu.device, &gpu.queue, &scene, &cam, &out);
        let pixels_fallback = out.read_rgba(&gpu.device, &gpu.queue).expect("readback");
        assert!(!composer.has_froxel_fog_attachments());
        assert!(!composer.has_lazy_stage_pipelines());
        assert_eq!(composer.estimated_post_attachment_bytes(), 0);
        assert_eq!(pixels_none, pixels_fallback);
    }
    let _ = pixels_none;
}

#[cfg(feature = "compute")]
#[test]
fn froxel_fog_scatters_directional_light_and_respects_csm_shadows() {
    let Ok(gpu) = GpuContext::headless_compute() else {
        return;
    };
    let (w, h) = (128_u32, 96_u32);
    let out = OffscreenTarget::new(
        &gpu.device,
        w,
        h,
        TargetFormats {
            samples: 1,
            ..TargetFormats::default()
        },
    );
    let base_cfg = minimal_post();
    let mut composer = EffectComposer::with_config(&gpu.device, w, h, 1, base_cfg);
    let mut renderer = Renderer::new(&gpu.device, composer.hdr_formats());

    // Dark empty room with a bright sun shining from above-right, and a tall roof slab blocking
    // the sun over the left half of the view frustum while the right half stays sunlit.
    let mut scene = Scene::new()
        .with_background(0x000000)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.0))
        .with_environment_intensity(0.0)
        .with_directional_light(
            DirectionalLight::new(Vec3::new(0.05, 1.0, 0.05), 1.2)
                .with_cast_shadow(true)
                .with_csm(2, 30.0),
        );
    // Wide roof slab above the left half (x in [-16, -0.5], y = 4.0, z in [-30, 2]) so the entire
    // left froxel column sits in shadow while the right half stays sunlit.
    scene.add_mesh(
        Mesh::new(
            BoxGeometry::new(15.5, 0.6, 32.0),
            StandardMaterial::obsidian(),
        )
        .with_xyz(-8.25, 4.0, -14.0)
        .with_cast_shadow(true),
    );
    // Floor below so shadow frustum fits the scene volume cleanly.
    scene.add_mesh(
        Mesh::new(
            BoxGeometry::new(32.0, 0.4, 32.0),
            StandardMaterial::obsidian(),
        )
        .with_xyz(0.0, -4.0, -14.0),
    );

    let cam = PerspectiveCamera::new(0.85, w as f32 / h as f32, 0.2, 50.0)
        .look_at(Vec3::new(0.0, 0.5, 0.0), Vec3::new(0.0, 0.5, -10.0));

    renderer.render_with_composer(&mut composer, &gpu.device, &gpu.queue, &scene, &cam, &out);
    let off = out.read_rgba(&gpu.device, &gpu.queue).expect("readback");

    let fog_cfg = FroxelFogConfig::new()
        .with_density(0.08)
        .with_height_falloff(0.0)
        .with_anisotropy(0.2)
        .with_max_distance(25.0)
        .with_temporal_blend(0.0)
        .with_scattering_color([1.0, 0.95, 0.85])
        .with_ambient_intensity(0.0);
    composer.set_config(base_cfg.with_froxel_fog(fog_cfg));
    renderer.render_with_composer(&mut composer, &gpu.device, &gpu.queue, &scene, &cam, &out);
    let on = out.read_rgba(&gpu.device, &gpu.queue).expect("readback");

    let right_off = luma(avg_rgb_3x3(&off, w, h, w * 3 / 4, h / 2));
    let right_on = luma(avg_rgb_3x3(&on, w, h, w * 3 / 4, h / 2));
    let left_on = luma(avg_rgb_3x3(&on, w, h, w / 4, h / 2));

    assert!(
        right_off < 2.0,
        "empty dark air without froxel fog must be black, got {right_off:.1}"
    );
    assert!(
        right_on > 45.0,
        "sunlit froxel volume must visibly scatter directional light, got {right_on:.1}"
    );
    assert!(
        left_on + 15.0 < right_on,
        "CSM-shadowed left volume must be darker than sunlit right volume (left={left_on:.1}, right={right_on:.1})"
    );
}

#[cfg(feature = "compute")]
#[test]
fn froxel_fog_scatters_point_and_spot_lights_into_volume() {
    let Ok(gpu) = GpuContext::headless_compute() else {
        return;
    };
    let (w, h) = (128_u32, 96_u32);
    let out = OffscreenTarget::new(
        &gpu.device,
        w,
        h,
        TargetFormats {
            samples: 1,
            ..TargetFormats::default()
        },
    );
    let base_cfg = minimal_post();
    let mut composer = EffectComposer::with_config(&gpu.device, w, h, 1, base_cfg);
    let mut renderer = Renderer::new(&gpu.device, composer.hdr_formats());

    let mut scene = Scene::new()
        .with_background(0x000000)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.0))
        .with_environment_intensity(0.0)
        .with_directional_light(DirectionalLight::new(Vec3::Y, 0.0));

    // Warm red point light on the left (bounded range so it stays on the left half); cool blue
    // spot light shining into the right half.
    scene.add_point_light(PointLight::new(
        Vec3::new(-2.4, 0.0, -5.0),
        0xff3010,
        12.0,
        3.2,
    ));
    scene.add_spot_light(SpotLight::look_at(
        Vec3::new(2.4, 2.5, -5.0),
        Vec3::new(2.4, -1.5, -5.0),
        0x1080ff,
        24.0,
        8.0,
        0.55,
    ));

    let cam = PerspectiveCamera::new(0.85, w as f32 / h as f32, 0.2, 40.0)
        .look_at(Vec3::ZERO, Vec3::new(0.0, 0.0, -5.0));

    renderer.render_with_composer(&mut composer, &gpu.device, &gpu.queue, &scene, &cam, &out);
    let off = out.read_rgba(&gpu.device, &gpu.queue).expect("readback");

    let fog_cfg = FroxelFogConfig::new()
        .with_density(0.12)
        .with_height_falloff(0.0)
        .with_anisotropy(0.0)
        .with_max_distance(20.0)
        .with_temporal_blend(0.0)
        .with_scattering_color([1.0, 1.0, 1.0])
        .with_ambient_intensity(0.0);
    composer.set_config(base_cfg.with_froxel_fog(fog_cfg));
    renderer.render_with_composer(&mut composer, &gpu.device, &gpu.queue, &scene, &cam, &out);
    let on = out.read_rgba(&gpu.device, &gpu.queue).expect("readback");

    let pt_screen = cam
        .project_to_screen(Vec3::new(-2.4, 0.0, -5.0), w as f32, h as f32)
        .expect("point light in view");
    let spot_screen = cam
        .project_to_screen(Vec3::new(2.4, 0.5, -5.0), w as f32, h as f32)
        .expect("spot cone in view");

    let pt_off = avg_rgb_3x3(&off, w, h, pt_screen[0] as u32, pt_screen[1] as u32);
    let pt_on = avg_rgb_3x3(&on, w, h, pt_screen[0] as u32, pt_screen[1] as u32);
    let spot_on = avg_rgb_3x3(&on, w, h, spot_screen[0] as u32, spot_screen[1] as u32);

    assert!(luma(pt_off) < 1.0, "air without fog must be black");
    assert!(
        pt_on[0] > 30.0 && pt_on[0] > pt_on[2] * 2.0,
        "point light must scatter warm red glow into froxel volume, got {pt_on:?}"
    );
    assert!(
        spot_on[2] > 25.0 && spot_on[2] > spot_on[0] * 2.0,
        "spot light must scatter cool blue cone into froxel volume, got {spot_on:?}"
    );
}

#[cfg(feature = "compute")]
#[test]
fn froxel_fog_attenuates_distant_objects_cleanly_by_depth() {
    let Ok(gpu) = GpuContext::headless_compute() else {
        return;
    };
    let (w, h) = (128_u32, 96_u32);
    let out = OffscreenTarget::new(
        &gpu.device,
        w,
        h,
        TargetFormats {
            samples: 1,
            ..TargetFormats::default()
        },
    );
    let base_cfg = minimal_post();
    let mut composer = EffectComposer::with_config(&gpu.device, w, h, 1, base_cfg);
    let mut renderer = Renderer::new(&gpu.device, composer.hdr_formats());

    let mut scene = Scene::new()
        .with_background(0x000000)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.0))
        .with_environment_intensity(0.0)
        .with_directional_light(DirectionalLight::new(Vec3::Y, 0.0));

    let emissive_white = StandardMaterial::new([0.9, 0.9, 0.9], 0.0, 1.0).with_emissive(1.0);
    // Near bright slab on the left (distance 2.0) and far bright slab on the right (distance 18.0).
    scene.add_mesh(
        Mesh::new(BoxGeometry::new(0.8, 0.8, 0.2), emissive_white).with_xyz(-0.7, 0.0, -2.0),
    );
    scene.add_mesh(
        Mesh::new(BoxGeometry::new(6.0, 6.0, 0.2), emissive_white).with_xyz(6.0, 0.0, -18.0),
    );

    let cam = PerspectiveCamera::new(0.85, w as f32 / h as f32, 0.2, 40.0)
        .look_at(Vec3::ZERO, Vec3::new(0.0, 0.0, -10.0));

    let near_px = cam
        .project_to_screen(Vec3::new(-0.7, 0.0, -2.0), w as f32, h as f32)
        .expect("near box in view");
    let far_px = cam
        .project_to_screen(Vec3::new(6.0, 0.0, -18.0), w as f32, h as f32)
        .expect("far box in view");

    renderer.render_with_composer(&mut composer, &gpu.device, &gpu.queue, &scene, &cam, &out);
    let off = out.read_rgba(&gpu.device, &gpu.queue).expect("readback");

    // Pure extinction (no lights, zero ambient) so transmittance strictly attenuates by depth.
    let fog_cfg = FroxelFogConfig::new()
        .with_density(0.12)
        .with_height_falloff(0.0)
        .with_max_distance(25.0)
        .with_temporal_blend(0.0)
        .with_ambient_intensity(0.0);
    composer.set_config(base_cfg.with_froxel_fog(fog_cfg));
    renderer.render_with_composer(&mut composer, &gpu.device, &gpu.queue, &scene, &cam, &out);
    let on = out.read_rgba(&gpu.device, &gpu.queue).expect("readback");

    let near_off = luma(avg_rgb_3x3(
        &off,
        w,
        h,
        near_px[0] as u32,
        near_px[1] as u32,
    ));
    let far_off = luma(avg_rgb_3x3(&off, w, h, far_px[0] as u32, far_px[1] as u32));
    let near_on = luma(avg_rgb_3x3(&on, w, h, near_px[0] as u32, near_px[1] as u32));
    let far_on = luma(avg_rgb_3x3(&on, w, h, far_px[0] as u32, far_px[1] as u32));

    assert!(
        (near_off - far_off).abs() < 4.0 && near_off > 200.0,
        "without fog both emissive boxes must be equally bright (near={near_off:.1}, far={far_off:.1})"
    );
    assert!(
        near_on > 170.0,
        "near box must remain mostly unattenuated (near_on={near_on:.1})"
    );
    assert!(
        far_on + 80.0 < near_on && far_on < 130.0,
        "far box must be strongly attenuated by depth transmittance (near_on={near_on:.1}, far_on={far_on:.1})"
    );
}

#[cfg(feature = "compute")]
#[test]
fn froxel_fog_temporal_reprojection_and_attachment_lifecycle() {
    let Ok(gpu) = GpuContext::headless_compute() else {
        return;
    };
    let (w, h) = (96_u32, 64_u32);
    let out = OffscreenTarget::new(
        &gpu.device,
        w,
        h,
        TargetFormats {
            samples: 1,
            ..TargetFormats::default()
        },
    );
    let base_cfg = minimal_post();
    let fog_cfg = FroxelFogConfig::new()
        .with_density(0.06)
        .with_temporal_blend(0.85)
        .with_max_distance(30.0);
    let mut composer =
        EffectComposer::with_config(&gpu.device, w, h, 1, base_cfg.with_froxel_fog(fog_cfg));
    let mut renderer = Renderer::new(&gpu.device, composer.hdr_formats());

    let scene = Scene::new()
        .with_background(0x000000)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.3))
        .with_directional_light(DirectionalLight::new(Vec3::new(0.2, 0.9, 0.3), 2.0));

    // Render 4 consecutive frames with camera translation so temporal reprojection runs across
    // both ping-pong history volumes.
    for frame in 0..4_u32 {
        let x = frame as f32 * 0.2;
        let cam = PerspectiveCamera::new(0.8, w as f32 / h as f32, 0.2, 50.0)
            .look_at(Vec3::new(x, 0.5, 0.0), Vec3::new(x, 0.5, -10.0));
        renderer.render_with_composer(&mut composer, &gpu.device, &gpu.queue, &scene, &cam, &out);
    }

    let pixels = out.read_rgba(&gpu.device, &gpu.queue).expect("readback");
    let center = luma(avg_rgb_3x3(&pixels, w, h, w / 2, h / 2));
    assert!(
        center > 10.0,
        "temporally accumulated froxel fog must visibly illuminate the frame, got {center:.1}"
    );
    assert!(composer.has_froxel_fog_attachments());
    assert!(composer.estimated_post_attachment_bytes() > 4_000_000);

    // Disabling froxel fog must immediately free all 3D volumes and composite target.
    composer.set_config(base_cfg.without_froxel_fog());
    assert!(!composer.has_froxel_fog_attachments());
    assert_eq!(composer.estimated_post_attachment_bytes(), 0);
}
