//! Unit and GPU regression tests for opt-in froxel volumetric fog (`FroxelFogConfig` and
//! `VolumetricFogConfig` / `FogVolume`).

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
    for dy in -1..=1_i32 {
        for dx in -1..=1_i32 {
            let x = (cx as i32 + dx).clamp(0, w as i32 - 1) as u32;
            let y = (cy as i32 + dy).clamp(0, h as i32 - 1) as u32;
            let i = ((y * w + x) * 4) as usize;
            for c in 0..3 {
                sum[c] += f32::from(rgba[i + c]);
            }
        }
    }
    sum.map(|v| v / 9.0)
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
    let out = OffscreenTarget::new(&gpu.device, w, h, TargetFormats::single_sample());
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
    let out = OffscreenTarget::new(&gpu.device, w, h, TargetFormats::single_sample());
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
    let out = OffscreenTarget::new(&gpu.device, w, h, TargetFormats::single_sample());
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
    let out = OffscreenTarget::new(&gpu.device, w, h, TargetFormats::single_sample());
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
    let out = OffscreenTarget::new(&gpu.device, w, h, TargetFormats::single_sample());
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

#[cfg(feature = "volumetric-fog")]
mod volumetric_fog_pass_tests {
    use super::*;
    use relic_core::{
        ColorHookValues, DirectionalLight, FogVolume, PointLight, SpotLight, VolumetricFogConfig,
    };
    use relic_render::{
        ColorHook, EmbeddedViewport, GpuContextOptions, GpuTimingDetail, RenderPassFrame,
        RenderPassHook, RenderPassSetup, RenderPassStage, VOLUMETRIC_FROXEL_X, VOLUMETRIC_FROXEL_Y,
        VOLUMETRIC_FROXEL_Z, WarmBudget, supports_gpu_timings,
    };

    fn avg_rgb_5x5(rgba: &[u8], w: u32, h: u32, cx: u32, cy: u32) -> [f32; 3] {
        let mut s = [0.0_f32; 3];
        for dy in -2..=2_i32 {
            for dx in -2..=2_i32 {
                let x = (cx as i32 + dx).clamp(0, w as i32 - 1) as u32;
                let y = (cy as i32 + dy).clamp(0, h as i32 - 1) as u32;
                let i = ((y * w + x) * 4) as usize;
                for c in 0..3 {
                    s[c] += f32::from(rgba[i + c]);
                }
            }
        }
        s.map(|v| v / 25.0)
    }

    fn lum(rgb: [f32; 3]) -> f32 {
        0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
    }

    fn spread(rgb: [f32; 3]) -> f32 {
        rgb[0].max(rgb[1]).max(rgb[2]) - rgb[0].min(rgb[1]).min(rgb[2])
    }

    #[test]
    fn froxel_fog_pass_sunbeam_csm_shadow_occlusion_and_transmittance() {
        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        assert_eq!(
            [
                VOLUMETRIC_FROXEL_X,
                VOLUMETRIC_FROXEL_Y,
                VOLUMETRIC_FROXEL_Z
            ],
            [200, 112, 80]
        );
        let (w, h) = (160_u32, 96_u32);
        let out = OffscreenTarget::new(&gpu.device, w, h, TargetFormats::single_sample());
        let mut composer = EffectComposer::with_config(&gpu.device, w, h, 1, minimal_post());
        let mut renderer = Renderer::new(&gpu.device, composer.hdr_formats());

        let mut scene = Scene::new()
            .with_background(0x000000)
            .with_ambient_light(AmbientLight::new(0x000000, 0.0))
            .with_environment_intensity(0.0)
            .with_studio_fill_intensity(0.0)
            .with_directional_light(
                DirectionalLight::new(Vec3::new(0.04, 1.0, 0.04).normalize(), 1.6)
                    .with_color_hex(0xffdca8)
                    .with_cast_shadow(true)
                    .with_csm(2, 32.0),
            );
        // Roof slab blocking the sun across the left half of the frustum (`x < -0.4`).
        scene.add_mesh(
            Mesh::new(
                BoxGeometry::new(16.0, 0.6, 32.0),
                StandardMaterial::obsidian(),
            )
            .with_xyz(-8.4, 4.2, -14.0)
            .with_cast_shadow(true),
        );
        scene.add_mesh(
            Mesh::new(
                BoxGeometry::new(32.0, 0.4, 32.0),
                StandardMaterial::obsidian(),
            )
            .with_xyz(0.0, -4.0, -14.0),
        );

        let cam = PerspectiveCamera::new(0.85, w as f32 / h as f32, 0.2, 50.0)
            .look_at(Vec3::new(0.0, 0.5, 0.0), Vec3::new(0.0, 0.5, -10.0));

        // Disabled by default: zero 3D froxel volumes allocated.
        renderer.render_with_composer(&mut composer, &gpu.device, &gpu.queue, &scene, &cam, &out);
        assert!(!composer.has_volumetric_fog_attachments());
        let off = out.read_rgba(&gpu.device, &gpu.queue).expect("readback");

        scene.set_volumetric_fog(Some(
            VolumetricFogConfig::new()
                .with_density(0.085)
                .with_height_falloff(0.0)
                .with_anisotropy(0.25)
                .with_max_distance(26.0)
                .with_temporal_blend(0.0)
                .with_ambient_scatter(0.0)
                .with_sun_scatter(1.0),
        ));
        renderer.render_with_composer(&mut composer, &gpu.device, &gpu.queue, &scene, &cam, &out);
        assert!(composer.has_volumetric_fog_attachments());
        let on = out.read_rgba(&gpu.device, &gpu.queue).expect("readback");

        let right_off = lum(avg_rgb_5x5(&off, w, h, w * 3 / 4, h / 2));
        let right_sunlit = lum(avg_rgb_5x5(&on, w, h, w * 3 / 4, h / 2));
        let left_shadowed = lum(avg_rgb_5x5(&on, w, h, w / 4, h / 2));

        assert!(
            right_off < 2.0,
            "dark air without fog must be black: {right_off:.1}"
        );
        assert!(
            right_sunlit > 55.0,
            "sunlit froxel beam must scatter warm radiance: {right_sunlit:.1}"
        );
        assert!(
            left_shadowed + 25.0 < right_sunlit,
            "CSM-occluded left volume must be dramatically darker than sunlit right beam (left={left_shadowed:.1}, right={right_sunlit:.1})"
        );

        // Disabling `Scene::volumetric_fog` frees the 3D volumes on the next frame.
        scene.set_volumetric_fog(None);
        renderer.render_with_composer(&mut composer, &gpu.device, &gpu.queue, &scene, &cam, &out);
        assert!(!composer.has_volumetric_fog_attachments());
    }

    #[test]
    fn froxel_fog_pass_local_fog_volumes_and_colored_point_spot_scattering() {
        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let (w, h) = (160_u32, 96_u32);
        let out = OffscreenTarget::new(&gpu.device, w, h, TargetFormats::single_sample());
        let mut composer = EffectComposer::with_config(&gpu.device, w, h, 1, minimal_post());
        let mut renderer = Renderer::new(&gpu.device, composer.hdr_formats());

        // Zero global density (`density = 0.0`): ONLY the two local `FogVolume`s exist in the air!
        let mut scene = Scene::new()
            .with_background(0x000000)
            .with_ambient_light(AmbientLight::new(0x000000, 0.0))
            .with_environment_intensity(0.0)
            .with_studio_fill_intensity(0.0)
            .with_directional_light(DirectionalLight::new(Vec3::Y, 0.0))
            .with_volumetric_fog(
                VolumetricFogConfig::new()
                    .with_density(0.0)
                    .with_max_distance(24.0)
                    .with_temporal_blend(0.0)
                    .with_ambient_scatter(0.0)
                    .with_light_scatter(1.4),
            );

        // Left local box volume lit by a warm amber-red PointLight; right local sphere volume lit
        // by a cool cyan-blue SpotLight. Center of the room has neither volume nor light.
        scene.add_fog_volume(
            FogVolume::box_volume(Vec3::new(-2.5, 0.0, -5.5), Vec3::new(1.2, 1.2, 1.5))
                .with_density(0.45)
                .with_albedo([1.0, 1.0, 1.0])
                .with_edge_falloff(0.35),
        );
        scene.add_fog_volume(
            FogVolume::sphere(Vec3::new(2.5, 0.0, -5.5), 1.35)
                .with_density(0.45)
                .with_albedo([1.0, 1.0, 1.0])
                .with_edge_falloff(0.35),
        );
        scene.add_point_light(PointLight::new(
            Vec3::new(-2.5, 0.0, -5.5),
            0xff2808,
            1.8,
            3.0,
        ));
        scene.add_spot_light(SpotLight::look_at(
            Vec3::new(2.5, 2.2, -5.5),
            Vec3::new(2.5, -1.5, -5.5),
            0x0890ff,
            6.5,
            7.0,
            0.60,
        ));

        let cam = PerspectiveCamera::new(0.85, w as f32 / h as f32, 0.2, 40.0)
            .look_at(Vec3::ZERO, Vec3::new(0.0, 0.0, -5.5));
        renderer.render_with_composer(&mut composer, &gpu.device, &gpu.queue, &scene, &cam, &out);
        let px = out.read_rgba(&gpu.device, &gpu.queue).expect("readback");

        let left_pt = cam
            .project_to_screen(Vec3::new(-2.5, 0.0, -5.5), w as f32, h as f32)
            .expect("left volume in view");
        let right_spot = cam
            .project_to_screen(Vec3::new(2.5, 0.0, -5.5), w as f32, h as f32)
            .expect("right volume in view");

        let left_rgb = avg_rgb_5x5(&px, w, h, left_pt[0] as u32, left_pt[1] as u32);
        let center_rgb = avg_rgb_5x5(&px, w, h, w / 2, h / 2);
        let right_rgb = avg_rgb_5x5(&px, w, h, right_spot[0] as u32, right_spot[1] as u32);

        assert!(
            lum(center_rgb) < 2.0,
            "empty space between local FogVolumes must stay dark, got {center_rgb:?}"
        );
        assert!(
            left_rgb[0] > 45.0 && left_rgb[0] > left_rgb[2] * 2.5,
            "left box FogVolume must scatter warm red-amber point light, got {left_rgb:?}"
        );
        assert!(
            right_rgb[2] > 40.0 && right_rgb[2] > right_rgb[0] * 2.5,
            "right sphere FogVolume must scatter cool blue-cyan spotlight, got {right_rgb:?}"
        );
    }

    #[test]
    fn froxel_fog_pass_temporal_convergence_reset_and_non_compute_fallback() {
        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let (w, h) = (160_u32, 96_u32);
        let out = OffscreenTarget::new(&gpu.device, w, h, TargetFormats::single_sample());
        let mut composer = EffectComposer::with_config(&gpu.device, w, h, 1, minimal_post());
        let mut renderer = Renderer::new(&gpu.device, composer.hdr_formats());

        let mut scene = Scene::new()
            .with_background(0x000000)
            .with_ambient_light(AmbientLight::new(0x000000, 0.0))
            .with_environment_intensity(0.0)
            .with_studio_fill_intensity(0.0)
            .with_directional_light(
                DirectionalLight::new(Vec3::new(-0.35, 0.90, -0.26).normalize(), 2.2)
                    .with_color_hex(0xffe0b2),
            )
            .with_volumetric_fog(
                VolumetricFogConfig::new()
                    .with_density(0.07)
                    .with_height_falloff(0.45)
                    .with_base_height(0.0)
                    .with_max_distance(28.0)
                    .with_temporal_blend(0.88),
            );
        scene.add_point_light(PointLight::new(
            Vec3::new(0.0, 0.6, -4.5),
            0xff9838,
            18.0,
            6.0,
        ));
        let cam = PerspectiveCamera::new(0.8, w as f32 / h as f32, 0.2, 50.0)
            .look_at(Vec3::new(0.0, 1.0, 0.0), Vec3::new(0.0, 0.6, -6.0));

        // Frame 1 (unjittered / initial) vs settled stationary frames 15 & 16: temporal
        // integration must converge smoothly without drift or runaway accumulation.
        let mut frame15 = Vec::new();
        for f in 0..16 {
            renderer.render_with_composer(
                &mut composer,
                &gpu.device,
                &gpu.queue,
                &scene,
                &cam,
                &out,
            );
            if f == 14 {
                frame15 = out.read_rgba(&gpu.device, &gpu.queue).expect("readback 15");
            }
        }
        let frame16 = out.read_rgba(&gpu.device, &gpu.queue).expect("readback 16");
        let mean_diff: f64 = frame15
            .iter()
            .zip(&frame16)
            .map(|(&a, &b)| f64::from(a.abs_diff(b)))
            .sum::<f64>()
            / frame16.len() as f64;
        assert!(
            mean_diff < 1.5,
            "temporal froxel accumulation must converge cleanly at rest (mean_diff={mean_diff:.3})"
        );

        // `reset_taa_history()` invalidates froxel temporal history immediately so dark scene has
        // zero ghosting from the bright scene.
        scene.directional_light.intensity = 0.0;
        scene.clear_extra_lights();
        composer.reset_taa_history();
        renderer.render_with_composer(&mut composer, &gpu.device, &gpu.queue, &scene, &cam, &out);
        let after_reset = out
            .read_rgba(&gpu.device, &gpu.queue)
            .expect("readback reset");
        assert!(
            lum(avg_rgb_5x5(&after_reset, w, h, w / 2, h / 2)) < 1.0,
            "reset_taa_history must purge previous froxel fog history with zero lag"
        );

        // Non-compute fallback (`!supports_compute` simulation) renders clean analytical height
        // fog without panicking and frees 3D volumes (`estimated_post_attachment_bytes == 0`).
        scene.directional_light.intensity = 2.2;
        composer.set_volumetric_fog_force_fallback(true);
        renderer.render_with_composer(&mut composer, &gpu.device, &gpu.queue, &scene, &cam, &out);
        let fallback_px = out
            .read_rgba(&gpu.device, &gpu.queue)
            .expect("readback fallback");
        assert!(
            lum(avg_rgb_5x5(&fallback_px, w, h, w / 2, h / 2)) > 15.0,
            "non-compute fallback must still render illuminated analytical height fog"
        );
        assert_eq!(composer.estimated_post_attachment_bytes(), 0);

        // Deterministic 3D gyroid mist turbulence modulates density cleanly across `Scene::time`
        // and replays bit-identically for the same timestamp.
        composer.set_volumetric_fog_force_fallback(false);
        scene.set_volumetric_fog(Some(
            VolumetricFogConfig::new()
                .with_density(0.08)
                .with_height_falloff(0.0)
                .with_max_distance(24.0)
                .with_temporal_blend(0.0)
                .with_turbulence(0.45)
                .with_turbulence_scale(0.85)
                .with_turbulence_speed(0.60),
        ));
        scene.time = 1.25;
        renderer.render_with_composer(&mut composer, &gpu.device, &gpu.queue, &scene, &cam, &out);
        let turb_t0_a = out.read_rgba(&gpu.device, &gpu.queue).expect("turb t0 a");
        renderer.render_with_composer(&mut composer, &gpu.device, &gpu.queue, &scene, &cam, &out);
        let turb_t0_b = out.read_rgba(&gpu.device, &gpu.queue).expect("turb t0 b");
        assert_eq!(
            turb_t0_a, turb_t0_b,
            "3D mist turbulence must replay deterministically for identical Scene::time"
        );
        scene.time = 3.75;
        renderer.render_with_composer(&mut composer, &gpu.device, &gpu.queue, &scene, &cam, &out);
        let turb_t1 = out.read_rgba(&gpu.device, &gpu.queue).expect("turb t1");
        assert_ne!(
            turb_t0_a, turb_t1,
            "advancing Scene::time must drift 3D mist turbulence wisps"
        );
    }

    /// Simple `RenderPassHook` multiplying HDR RGB by `2.0` to verify `RenderPassHook` composes
    /// cleanly after `FroxelFogPass`'s premultiplied-alpha HDR composite.
    #[derive(Default)]
    struct DoubleHdrPass {
        pipeline: Option<wgpu::RenderPipeline>,
    }

    const DOUBLE_WGSL: &str = r#"
@group(0) @binding(0) var src_color: texture_2d<f32>;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    return vec4<f32>(f32((i << 1u) & 2u) * 2.0 - 1.0, 1.0 - f32(i & 2u) * 2.0, 0.0, 1.0);
}
@fragment fn fs(@builtin(position) at: vec4<f32>) -> @location(0) vec4<f32> {
    let c = textureLoad(src_color, vec2<i32>(at.xy), 0);
    return vec4<f32>(c.rgb * 2.0, c.a);
}
"#;

    impl RenderPassHook for DoubleHdrPass {
        fn label(&self) -> &'static str {
            "double-hdr"
        }
        fn build(&mut self, device: &wgpu::Device, setup: &RenderPassSetup<'_>) {
            let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("double-hdr"),
                source: wgpu::ShaderSource::Wgsl(DOUBLE_WGSL.into()),
            });
            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("double-hdr-pl"),
                bind_group_layouts: &[Some(setup.input_layout)],
                immediate_size: 0,
            });
            self.pipeline = Some(
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("double-hdr-pipe"),
                    layout: Some(&pl),
                    vertex: wgpu::VertexState {
                        module: &shader,
                        entry_point: Some("vs"),
                        compilation_options: Default::default(),
                        buffers: &[],
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &shader,
                        entry_point: Some("fs"),
                        compilation_options: Default::default(),
                        targets: &[Some(setup.color_format.into())],
                    }),
                    primitive: Default::default(),
                    depth_stencil: None,
                    multisample: Default::default(),
                    multiview_mask: None,
                    cache: None,
                }),
            );
        }
        fn encode(&mut self, frame: &mut RenderPassFrame<'_>) {
            if let Some(pipe) = &self.pipeline {
                let mut pass = frame.begin();
                pass.set_pipeline(pipe);
                pass.draw(0..3, 0..1);
            }
        }
        fn reads_depth(&self) -> bool {
            false
        }
    }

    #[test]
    fn froxel_fog_pass_preserves_color_hook_render_pass_hook_warm_hook_and_measures_metal_ms() {
        const GREY_OUTSIDE: &str = "
fn color_hook_at(p: vec3<f32>) -> vec4<f32> {
    let kept = color_hook_data.values[0];
    return vec4<f32>(select(1.0, 0.0, distance(p, kept.xyz) < kept.w), 0.0, 0.0, 0.0);
}
fn color_hook(rgb: vec3<f32>, at: vec4<f32>) -> vec3<f32> {
    if (at.x == 0.0) { return rgb; }
    let l = max(dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722)), 0.0);
    return vec3<f32>(l);
}";
        let Ok(gpu) = GpuContext::headless_with(
            GpuContextOptions::new()
                .with_compute(true)
                .with_gpu_timings(true),
        ) else {
            return;
        };

        let (w, h) = (160_u32, 96_u32);
        let out = OffscreenTarget::new(&gpu.device, w, h, TargetFormats::single_sample());
        let mut composer = EffectComposer::with_config(&gpu.device, w, h, 1, minimal_post());
        let mut renderer = Renderer::new(&gpu.device, composer.hdr_formats());
        renderer.set_color_hook(Some(ColorHook::new(GREY_OUTSIDE).expect("valid hook")));

        // Two identical self-emissive cyan FogVolumes: left at (-2.4, 0, -5.5), right at (+2.4, 0, -5.5).
        // ColorHook patch keeps color ONLY inside a 1.8 m sphere around the RIGHT volume!
        let left_center = Vec3::new(-2.4, 0.0, -5.5);
        let right_center = Vec3::new(2.4, 0.0, -5.5);
        let mut scene = Scene::new()
            .with_background(0x000000)
            .with_ambient_light(AmbientLight::new(0x000000, 0.0))
            .with_environment_intensity(0.0)
            .with_studio_fill_intensity(0.0)
            .with_directional_light(DirectionalLight::new(Vec3::Y, 0.0))
            .with_volumetric_fog(
                VolumetricFogConfig::new()
                    .with_density(0.0)
                    .with_max_distance(20.0)
                    .with_temporal_blend(0.0)
                    .with_ambient_scatter(0.0),
            )
            .with_fog_volume(
                FogVolume::sphere(left_center, 1.3)
                    .with_density(0.5)
                    .with_emission([0.02, 0.22, 0.48]),
            )
            .with_fog_volume(
                FogVolume::sphere(right_center, 1.3)
                    .with_density(0.5)
                    .with_emission([0.02, 0.22, 0.48]),
            )
            .with_color_hook_values(ColorHookValues::new([[
                right_center.x,
                right_center.y,
                right_center.z,
                1.8,
            ]]));

        let cam = PerspectiveCamera::new(0.85, w as f32 / h as f32, 0.2, 40.0)
            .look_at(Vec3::ZERO, Vec3::new(0.0, 0.0, -5.5));
        renderer.render_with_composer(&mut composer, &gpu.device, &gpu.queue, &scene, &cam, &out);
        let hooked_px = out.read_rgba(&gpu.device, &gpu.queue).expect("readback");

        let l_pt = cam
            .project_to_screen(left_center, w as f32, h as f32)
            .expect("left");
        let r_pt = cam
            .project_to_screen(right_center, w as f32, h as f32)
            .expect("right");
        let left_rgb = avg_rgb_5x5(&hooked_px, w, h, l_pt[0] as u32, l_pt[1] as u32);
        let right_rgb = avg_rgb_5x5(&hooked_px, w, h, r_pt[0] as u32, r_pt[1] as u32);

        assert!(
            lum(left_rgb) > 15.0 && spread(left_rgb) <= 2.5,
            "FogVolume outside ColorHook patch must be desaturated to greyscale, got {left_rgb:?}"
        );
        assert!(
            right_rgb[2] > 40.0 && spread(right_rgb) > 25.0,
            "FogVolume inside ColorHook patch must keep vivid cyan color, got {right_rgb:?}"
        );

        let r_x = r_pt[0] as u32;
        let r_y = r_pt[1] as u32;
        // `RenderPassHook` at `BeforeTaa` sees the composited froxel fog radiance and doubles it.
        scene.set_color_hook_values(None);
        renderer.render_with_composer(&mut composer, &gpu.device, &gpu.queue, &scene, &cam, &out);
        let px0 = out.read_rgba(&gpu.device, &gpu.queue).expect("readback");
        let base_lin = (lum(avg_rgb_5x5(&px0, w, h, r_x, r_y)) / 255.0).powf(2.2);
        let pass_id =
            composer.add_render_pass(RenderPassStage::BeforeTaa, DoubleHdrPass::default());
        renderer.render_with_composer(&mut composer, &gpu.device, &gpu.queue, &scene, &cam, &out);
        let px1 = out.read_rgba(&gpu.device, &gpu.queue).expect("readback");
        let doubled_lin = (lum(avg_rgb_5x5(&px1, w, h, r_x, r_y)) / 255.0).powf(2.2);
        assert!(
            doubled_lin > base_lin * 1.75,
            "RenderPassHook must double FroxelFogPass linear HDR ({base_lin:.3} -> {doubled_lin:.3})"
        );
        let _ = composer.remove_render_pass(pass_id);

        // `EmbeddedViewport::warm_scene` with `ColorHook` pre-warms `FroxelFogPass` (`warm_hook` parity).
        let formats = TargetFormats::default();
        let mut viewport =
            EmbeddedViewport::with_formats_and_post(&gpu.device, formats, Some(minimal_post()));
        viewport
            .renderer_mut()
            .set_color_hook(Some(ColorHook::new(GREY_OUTSIDE).expect("valid hook")));
        assert!(
            viewport
                .warm_scene(&gpu.device, &gpu.queue, &scene, WarmBudget::unlimited())
                .complete
        );
        let camera_any = cam.into_camera();
        let mut enc0 = gpu.device.create_command_encoder(&Default::default());
        viewport.encode_frame(
            &gpu.device,
            &gpu.queue,
            &mut enc0,
            &scene,
            &camera_any,
            64,
            64,
            formats.color,
        );
        gpu.queue.submit([enc0.finish()]);
        let compiled_after_first = viewport.renderer().compiled_pipeline_count();
        scene.set_color_hook_values(Some(ColorHookValues::EMPTY));
        let mut enc1 = gpu.device.create_command_encoder(&Default::default());
        viewport.encode_frame(
            &gpu.device,
            &gpu.queue,
            &mut enc1,
            &scene,
            &camera_any,
            64,
            64,
            formats.color,
        );
        gpu.queue.submit([enc1.finish()]);
        assert_eq!(
            viewport.renderer().compiled_pipeline_count(),
            compiled_after_first,
            "toggling ColorHookValues on a warmed viewport must compile 0 pipelines"
        );

        // Measure 1600×900 Metal GPU timing (`froxel fog` total + detailed sub-passes).
        if supports_gpu_timings(&gpu.device) {
            let (tw, th) = (1600_u32, 900_u32);
            let tout = OffscreenTarget::new(&gpu.device, tw, th, TargetFormats::single_sample());
            let mut tcomp = EffectComposer::with_config(&gpu.device, tw, th, 1, minimal_post());
            let mut trend = Renderer::new(&gpu.device, tcomp.hdr_formats());
            trend.set_gpu_timings(&gpu.queue, true);
            trend.set_gpu_timing_detail(&gpu.queue, GpuTimingDetail::Coarse);

            let mut bench_scene = Scene::new()
                .with_background(0x070a10)
                .with_ambient_light(AmbientLight::new(0x1a2434, 0.18))
                .with_directional_light(
                    DirectionalLight::new(Vec3::new(-0.78, 0.49, -0.39).normalize(), 5.0)
                        .with_color_hex(0xffcb80)
                        .with_csm(3, 36.0)
                        .with_cast_shadow(true),
                )
                .with_volumetric_fog(
                    VolumetricFogConfig::new()
                        .with_density(0.035)
                        .with_anisotropy(0.62)
                        .with_max_distance(36.0)
                        .with_temporal_blend(0.88)
                        .with_bounds([-5.35, 0.02, -8.20], [5.55, 6.20, 5.40]),
                );
            for i in 0..6 {
                let z = -2.0 - i as f32 * 1.5;
                bench_scene.add_fog_volume(
                    FogVolume::sphere(Vec3::new((i % 2) as f32 * 2.0 - 1.0, 0.8, z), 1.6)
                        .with_density(0.24),
                );
            }
            bench_scene.add_point_light(PointLight::new(
                Vec3::new(-2.0, 1.0, -3.5),
                0x28dcff,
                10.0,
                7.0,
            ));
            bench_scene.add_spot_light(
                SpotLight::look_at(
                    Vec3::new(3.5, 3.6, -3.0),
                    Vec3::new(1.5, 0.0, -3.0),
                    0xff9636,
                    24.0,
                    11.0,
                    0.65,
                )
                .with_cast_shadow(true),
            );
            let tcam = PerspectiveCamera::new(0.72, tw as f32 / th as f32, 0.1, 60.0)
                .look_at(Vec3::new(0.0, 2.2, 8.2), Vec3::new(0.0, 1.8, -2.0));

            let run_bench = |trend: &mut Renderer,
                             tcomp: &mut EffectComposer,
                             tout: &OffscreenTarget,
                             scene: &Scene,
                             cam: &PerspectiveCamera,
                             label: &str| {
                trend.set_gpu_timing_detail(&gpu.queue, GpuTimingDetail::Coarse);
                for _ in 0..12 {
                    trend.render_with_composer(tcomp, &gpu.device, &gpu.queue, scene, cam, tout);
                }
                let mut samples = Vec::with_capacity(24);
                for _ in 0..24 {
                    trend.render_with_composer(tcomp, &gpu.device, &gpu.queue, scene, cam, tout);
                    gpu.device
                        .poll(wgpu::PollType::wait_indefinitely())
                        .expect("poll");
                    if let Some(t) = trend.gpu_timings()
                        && let Some(ms) = t.pass_ms("froxel fog")
                    {
                        samples.push(ms);
                    }
                }
                if !samples.is_empty() {
                    samples.sort_by(f64::total_cmp);
                    let median = samples[samples.len() / 2];
                    let p90 = samples[(samples.len() * 9) / 10];
                    eprintln!(
                        "[{label}] median={median:.3} ms, p90={p90:.3} ms (n={})",
                        samples.len()
                    );
                }
                trend.set_gpu_timing_detail(&gpu.queue, GpuTimingDetail::Detailed);
                for _ in 0..8 {
                    trend.render_with_composer(tcomp, &gpu.device, &gpu.queue, scene, cam, tout);
                }
                let mut sub = [Vec::with_capacity(16), Vec::new(), Vec::new(), Vec::new()];
                for _ in 0..16 {
                    trend.render_with_composer(tcomp, &gpu.device, &gpu.queue, scene, cam, tout);
                    gpu.device
                        .poll(wgpu::PollType::wait_indefinitely())
                        .expect("poll");
                    if let Some(t) = trend.gpu_timings() {
                        for (dst, name) in sub.iter_mut().zip([
                            "froxel fog:inject",
                            "froxel fog:temporal",
                            "froxel fog:integrate",
                            "froxel fog:composite",
                        ]) {
                            if let Some(ms) = t.pass_ms(name) {
                                dst.push(ms);
                            }
                        }
                    }
                }
                let med = |v: &mut Vec<f64>| {
                    if v.is_empty() {
                        0.0
                    } else {
                        v.sort_by(f64::total_cmp);
                        v[v.len() / 2]
                    }
                };
                eprintln!(
                    "[{label} subpasses] inject={:.3} ms, temporal={:.3} ms, integrate={:.3} ms, composite={:.3} ms",
                    med(&mut sub[0]),
                    med(&mut sub[1]),
                    med(&mut sub[2]),
                    med(&mut sub[3]),
                );
            };

            // 1. Bounded conservatory scene @ 1600×900 (matches `froxel-fog` showcase).
            run_bench(
                &mut trend,
                &mut tcomp,
                &tout,
                &bench_scene,
                &tcam,
                "froxel-fog bounded 200x112x80 @ 1600x900 Metal",
            );

            // 2. Unbounded outdoor scene @ 1600×900 (exact apples-to-apples with original bench_scene).
            if let Some(cfg) = bench_scene.volumetric_fog_mut() {
                *cfg = cfg.without_bounds();
            }
            run_bench(
                &mut trend,
                &mut tcomp,
                &tout,
                &bench_scene,
                &tcam,
                "froxel-fog unbounded 200x112x80 @ 1600x900 Metal",
            );

            // 3. Bounded conservatory scene @ 2560×1440 QHD.
            if let Some(cfg) = bench_scene.volumetric_fog_mut() {
                *cfg = cfg.with_bounds([-5.35, 0.02, -8.20], [5.55, 6.20, 5.40]);
            }
            let (qw, qh) = (2560_u32, 1440_u32);
            let qout = OffscreenTarget::new(&gpu.device, qw, qh, TargetFormats::single_sample());
            tcomp.ensure_output_size(&gpu.device, qw, qh);
            let qcam = PerspectiveCamera::new(0.72, qw as f32 / qh as f32, 0.1, 60.0)
                .look_at(Vec3::new(0.0, 2.2, 8.2), Vec3::new(0.0, 1.8, -2.0));
            run_bench(
                &mut trend,
                &mut tcomp,
                &qout,
                &bench_scene,
                &qcam,
                "froxel-fog bounded 200x112x80 @ 2560x1440 Metal",
            );
        }
    }
}
