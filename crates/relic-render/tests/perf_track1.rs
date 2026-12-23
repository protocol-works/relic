//! GPU regression tests for per-cascade / per-spot shadow frustum culling and
//! half-resolution SSAO with bilateral depth-aware upsample.

use glam::Vec3;
use relic_core::{
    AmbientLight, BoxGeometry, DirectionalLight, Mesh, PerspectiveCamera, PlaneGeometry, Scene,
    SpotLight, StandardMaterial,
};
use relic_render::{
    EffectComposer, GpuContext, OffscreenTarget, PostProcessConfig, Renderer, SsaoConfig,
    TargetFormats, ToneMapping,
};

fn luma(px: &[u8]) -> f32 {
    0.2126 * f32::from(px[0]) + 0.7152 * f32::from(px[1]) + 0.0722 * f32::from(px[2])
}

#[test]
fn csm_shadow_culling_skips_out_of_frustum_and_keeps_behind_camera_near_caster() {
    let Ok(gpu) = GpuContext::headless() else {
        return;
    };
    let (w, h) = (160, 120);
    let target = OffscreenTarget::new(&gpu.device, w, h, TargetFormats::default());
    let mut renderer = Renderer::new(&gpu.device, target.formats());
    // Every frame draws its shadow tiles again, so that the counts of two frames compare.
    renderer.set_shadow_caching(false);

    let camera = PerspectiveCamera::new(0.8, w as f32 / h as f32, 0.5, 40.0)
        .look_at(Vec3::new(0.0, 3.0, 5.0), Vec3::new(0.0, 0.0, -4.0))
        .into_camera();

    let build_scene = |with_far_outlier: bool| {
        let mut scene = Scene::new()
            .with_ambient_light(AmbientLight::new(0xffffff, 0.15))
            .with_directional_light(
                DirectionalLight::new(Vec3::new(0.0, 0.45, 0.9), 3.0)
                    .with_cascades(3)
                    .with_csm_max_distance(35.0),
            );
        scene.studio_fill_intensity = 0.0;
        // Ground plane visible in front of the camera.
        scene.add_mesh(
            Mesh::new(
                PlaneGeometry::new(30.0, 30.0),
                StandardMaterial::new([0.85, 0.85, 0.85], 0.0, 0.9),
            )
            .with_name("ground")
            .with_position(Vec3::new(0.0, 0.0, -5.0)),
        );
        // Tall blocker behind the camera near plane (camera at z=5 looking toward -Z),
        // upstream along the sun ray (0, 0.45, 0.9), casting a shadow onto z ~ -3..-5.
        scene.add_mesh(
            Mesh::new(
                BoxGeometry::new(2.0, 6.0, 1.0),
                StandardMaterial::new([0.5, 0.5, 0.5], 0.0, 0.8),
            )
            .with_name("behind_near_caster")
            .with_position(Vec3::new(0.0, 3.0, 9.0)),
        );
        if with_far_outlier {
            // Far outside every CSM cascade's side planes.
            scene.add_mesh(
                Mesh::new(
                    BoxGeometry::new(2.0, 2.0, 2.0),
                    StandardMaterial::new([0.5, 0.5, 0.5], 0.0, 0.8),
                )
                .with_name("far_outlier")
                .with_position(Vec3::new(400.0, 2.0, -5.0)),
            );
        }
        scene
    };

    let base_scene = build_scene(false);
    let mut enc = gpu.device.create_command_encoder(&Default::default());
    renderer.encode_into(
        &gpu.device,
        &gpu.queue,
        &mut enc,
        &base_scene,
        &camera,
        &target,
    );
    gpu.queue.submit([enc.finish()]);
    let base_stats = renderer.stats();
    let rgba = target
        .read_rgba(&gpu.device, &gpu.queue)
        .expect("readback succeeds");

    // Adding the far out-of-frustum caster must not add any shadow draw calls or triangles.
    let outlier_scene = build_scene(true);
    let mut enc2 = gpu.device.create_command_encoder(&Default::default());
    renderer.encode_into(
        &gpu.device,
        &gpu.queue,
        &mut enc2,
        &outlier_scene,
        &camera,
        &target,
    );
    gpu.queue.submit([enc2.finish()]);
    let outlier_stats = renderer.stats();
    assert_eq!(outlier_stats.draw_calls, base_stats.draw_calls);
    assert_eq!(outlier_stats.triangles, base_stats.triangles);

    // Center of the ground plane (shadowed by the behind-camera-near caster) must be darker
    // than the sunlit ground off to the left/right.
    let pixel = |x: u32, y: u32| -> f32 {
        let i = ((y * w + x) * 4) as usize;
        luma(&rgba[i..i + 4])
    };
    let shadowed = pixel(w / 2, h / 2 + 12);
    let sunlit = pixel(w / 6, h / 2 + 12);
    assert!(
        shadowed + 15.0 < sunlit,
        "behind-camera-near caster must cast shadow onto visible ground (shadowed={shadowed:.1}, sunlit={sunlit:.1})"
    );
}

#[test]
fn spot_shadow_culling_skips_out_of_cone_and_behind_light_casters() {
    let Ok(gpu) = GpuContext::headless() else {
        return;
    };
    let (w, h) = (128, 96);
    let target = OffscreenTarget::new(&gpu.device, w, h, TargetFormats::default());
    let mut renderer = Renderer::new(&gpu.device, target.formats());
    // Every frame draws its shadow tiles again, so that the counts of two frames compare.
    renderer.set_shadow_caching(false);

    let camera = PerspectiveCamera::new(0.8, w as f32 / h as f32, 0.2, 60.0)
        .look_at(Vec3::new(0.0, 5.0, 8.0), Vec3::new(0.0, 0.0, 0.0))
        .into_camera();

    let build_scene = |with_culled_casters: bool| {
        let mut scene = Scene::new()
            .with_ambient_light(AmbientLight::new(0xffffff, 0.1))
            .with_directional_light(DirectionalLight::new(Vec3::Y, 0.0));
        scene.studio_fill_intensity = 0.0;
        scene.add_spot_light(
            SpotLight::new(
                Vec3::new(0.0, 8.0, 0.0),
                Vec3::NEG_Y,
                0xffffff,
                120.0,
                16.0,
                0.45,
            )
            .with_cast_shadow(true),
        );
        scene.add_mesh(
            Mesh::new(
                PlaneGeometry::new(20.0, 20.0),
                StandardMaterial::new([0.85, 0.85, 0.85], 0.0, 0.9),
            )
            .with_name("floor"),
        );
        scene.add_mesh(
            Mesh::new(
                BoxGeometry::new(1.2, 1.2, 1.2),
                StandardMaterial::new([0.5, 0.5, 0.5], 0.0, 0.8),
            )
            .with_name("in_cone")
            .with_position(Vec3::new(0.0, 2.0, 0.0)),
        );
        if with_culled_casters {
            // Outside spot cone (far off to the side) and behind the spot light (above y=8).
            scene.add_mesh(
                Mesh::new(
                    BoxGeometry::new(1.5, 1.5, 1.5),
                    StandardMaterial::new([0.5, 0.5, 0.5], 0.0, 0.8),
                )
                .with_name("outside_cone")
                .with_position(Vec3::new(120.0, 2.0, 0.0)),
            );
            scene.add_mesh(
                Mesh::new(
                    BoxGeometry::new(1.5, 1.5, 1.5),
                    StandardMaterial::new([0.5, 0.5, 0.5], 0.0, 0.8),
                )
                .with_name("behind_spot")
                .with_position(Vec3::new(0.0, 30.0, 0.0)),
            );
        }
        scene
    };

    let base_scene = build_scene(false);
    let mut enc = gpu.device.create_command_encoder(&Default::default());
    renderer.encode_into(
        &gpu.device,
        &gpu.queue,
        &mut enc,
        &base_scene,
        &camera,
        &target,
    );
    gpu.queue.submit([enc.finish()]);
    let base_stats = renderer.stats();

    let culled_scene = build_scene(true);
    let mut enc2 = gpu.device.create_command_encoder(&Default::default());
    renderer.encode_into(
        &gpu.device,
        &gpu.queue,
        &mut enc2,
        &culled_scene,
        &camera,
        &target,
    );
    gpu.queue.submit([enc2.finish()]);
    let culled_stats = renderer.stats();

    assert_eq!(culled_stats.draw_calls, base_stats.draw_calls);
    assert_eq!(culled_stats.triangles, base_stats.triangles);
}

#[test]
fn half_res_ssao_with_bilateral_upsample_darkens_creases_and_uses_quarter_memory() {
    let Ok(gpu) = GpuContext::headless() else {
        return;
    };
    let (w, h) = (160, 120);
    let out = OffscreenTarget::new(&gpu.device, w, h, TargetFormats::default());
    let camera = PerspectiveCamera::new(0.8, w as f32 / h as f32, 0.1, 40.0)
        .look_at(Vec3::new(0.0, 1.5, 4.5), Vec3::new(0.0, 0.6, 0.0))
        .into_camera();

    let mut scene = Scene::new()
        .with_ambient_light(AmbientLight::new(0xffffff, 0.9))
        .with_directional_light(DirectionalLight::new(Vec3::Y, 0.0));
    scene.studio_fill_intensity = 0.0;
    // Concave 90-degree wall + floor corner.
    scene.add_mesh(
        Mesh::new(
            BoxGeometry::new(8.0, 0.2, 8.0),
            StandardMaterial::new([0.85, 0.85, 0.85], 0.0, 1.0),
        )
        .with_name("floor")
        .with_position(Vec3::new(0.0, -0.1, 0.0)),
    );
    scene.add_mesh(
        Mesh::new(
            BoxGeometry::new(8.0, 6.0, 0.2),
            StandardMaterial::new([0.85, 0.85, 0.85], 0.0, 1.0),
        )
        .with_name("back_wall")
        .with_position(Vec3::new(0.0, 3.0, -1.0)),
    );

    for samples in [1_u32, 4_u32] {
        let mut composer = EffectComposer::with_config(
            &gpu.device,
            w,
            h,
            samples,
            PostProcessConfig::default()
                .without_bloom()
                .without_fxaa()
                .with_tone_mapping(ToneMapping::None)
                .with_ssao(SsaoConfig::disabled()),
        );
        let mut renderer = Renderer::new(&gpu.device, composer.hdr_formats());

        let mut render = |ssao: SsaoConfig| -> (Vec<u8>, u64) {
            composer.config_mut().ssao = ssao;
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            renderer.encode_with_composer(
                &mut composer,
                &gpu.device,
                &gpu.queue,
                &mut enc,
                &scene,
                &camera,
                &out,
            );
            gpu.queue.submit([enc.finish()]);
            let bytes = composer.estimated_post_attachment_bytes();
            let rgba = out
                .read_rgba(&gpu.device, &gpu.queue)
                .expect("readback succeeds");
            (rgba, bytes)
        };

        let (off_img, off_bytes) = render(SsaoConfig::disabled());
        let (full_img, full_bytes) = render(
            SsaoConfig::default()
                .with_radius(0.75)
                .with_intensity(1.8)
                .with_half_res(false),
        );
        let (half_img, half_bytes) = render(
            SsaoConfig::default()
                .with_radius(0.75)
                .with_intensity(1.8)
                .with_half_res(true),
        );

        let pyr_bytes = |aw: u32, ah: u32| -> u64 {
            let w0 = aw.div_ceil(2).max(1);
            let h0 = ah.div_ceil(2).max(1);
            let mips = (1 + w0.max(h0).ilog2()).min(4);
            (0..mips)
                .map(|m| u64::from((w0 >> m).max(1)) * u64::from((h0 >> m).max(1)) * 4)
                .sum()
        };
        assert_eq!(off_bytes, 0);
        assert_eq!(
            full_bytes,
            u64::from(w * h) * 6 + pyr_bytes(w, h),
            "{samples}x full-res bytes"
        );
        let (hw, hh) = (w.div_ceil(2), h.div_ceil(2));
        assert_eq!(
            half_bytes,
            u64::from(hw * hh) * 6 + pyr_bytes(hw, hh),
            "{samples}x half-res bytes"
        );

        // Both native and half-res bilateral SSAO must darken the concave corner crease
        // relative to SSAO-off while keeping the open upper wall close to SSAO-off.
        let avg_row = |img: &[u8], y: u32| -> f32 {
            let mut sum = 0.0;
            for x in (w / 3)..(2 * w / 3) {
                let i = ((y * w + x) * 4) as usize;
                sum += luma(&img[i..i + 4]);
            }
            sum / ((w / 3) as f32)
        };
        // Project the exact 3D floor-wall crease (0, 0.05, -0.85) and open upper wall (0, 2.2, -0.9).
        let project_y = |world_pt: Vec3| -> u32 {
            let clip = camera.view_proj() * world_pt.extend(1.0);
            let ndc_y = clip.y / clip.w;
            (((0.5 - 0.5 * ndc_y) * h as f32).round() as i32).clamp(0, (h - 1) as i32) as u32
        };
        let crease_y = project_y(Vec3::new(0.0, 0.05, -0.85));
        let wall_y = project_y(Vec3::new(0.0, 2.2, -0.9));

        let off_crease = avg_row(&off_img, crease_y);
        let full_crease = avg_row(&full_img, crease_y);
        let half_crease = avg_row(&half_img, crease_y);
        assert!(
            full_crease + 10.0 < off_crease,
            "{samples}x native SSAO should darken crease (full={full_crease:.1}, off={off_crease:.1})"
        );
        assert!(
            half_crease + 10.0 < off_crease,
            "{samples}x half-res bilateral SSAO should darken crease (half={half_crease:.1}, off={off_crease:.1})"
        );

        let off_wall = avg_row(&off_img, wall_y);
        let half_wall = avg_row(&half_img, wall_y);
        assert!(
            (off_wall - half_wall).abs() < 12.0,
            "{samples}x half-res bilateral SSAO should keep open wall bright (half={half_wall:.1}, off={off_wall:.1})"
        );
    }
}
