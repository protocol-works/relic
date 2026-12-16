//! Unit and Metal / WebGPU regression tests for Performance Sprint Track 3:
//!
//! 1. `SsaoConfig::quarter_res` and `SsaoConfig::temporal` defaults and builders.
//! 2. Quarter-resolution temporal VBGI (`quarter_res + temporal + vbgi`) produces clean 1-bounce
//!    colored diffuse bounce, reduces attachment VRAM dramatically, and cleanly resets temporal
//!    history on hard camera cuts with zero ghosting.
//! 3. Quarter-resolution temporal classic SSAO (`quarter_res + temporal`) darkens crevices cleanly
//!    and resets history on camera cuts without ghosting.
//! 4. Arm Dual-Kawase bloom preserves smooth HDR highlight halos around emissive geometry without
//!    firefly artifacts.

use relic_core::glam::Vec3;
use relic_core::{
    AmbientLight, BoxGeometry, DirectionalLight, Mesh, PerspectiveCamera, PlaneGeometry, Scene,
    SphereGeometry, StandardMaterial,
};
use relic_render::{
    BloomConfig, EffectComposer, GpuContext, OffscreenTarget, PostProcessConfig, Renderer,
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
fn ssao_config_quarter_res_and_temporal_defaults_and_builders() {
    let def = SsaoConfig::default();
    assert!(!def.quarter_res);
    assert!(!def.temporal);

    let dis = SsaoConfig::disabled();
    assert!(!dis.quarter_res);
    assert!(!dis.temporal);

    let custom = SsaoConfig::default()
        .with_quarter_res(true)
        .with_temporal(true)
        .with_vbgi(true);
    assert!(custom.quarter_res);
    assert!(custom.temporal);
    assert!(custom.vbgi);
}

fn render_frames(
    gpu: &GpuContext,
    renderer: &mut Renderer,
    composer: &mut EffectComposer,
    out: &OffscreenTarget,
    scene: &Scene,
    camera: &relic_core::Camera,
    frames: usize,
) -> Vec<u8> {
    for _ in 0..frames {
        renderer.render_with_composer(composer, &gpu.device, &gpu.queue, scene, camera, out);
    }
    out.read_rgba(&gpu.device, &gpu.queue)
        .expect("readback must succeed")
}

#[test]
fn quarter_res_temporal_vbgi_produces_clean_colored_bounce_and_resets_on_camera_cut() {
    let Some(gpu) = gpu() else { return };
    let (w, h) = (320_u32, 240_u32);
    let out = OffscreenTarget::new(
        &gpu.device,
        w,
        h,
        TargetFormats {
            samples: 1,
            ..TargetFormats::default()
        },
    );

    // Scene with a blazing red wall on -X and a neutral floor, plus a separate cool blue wall far
    // behind the camera for testing hard camera-cut disocclusion reset.
    let mut scene = Scene::new()
        .with_background(0x06080c)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.35))
        .with_directional_light(DirectionalLight::new(Vec3::new(0.6, 0.8, 0.3), 1.4))
        .with_studio_fill_intensity(0.0);
    scene.add_mesh(Mesh::new(
        PlaneGeometry::new(24.0, 24.0),
        StandardMaterial::dielectric([0.75, 0.75, 0.75], 0.9),
    ));
    scene.add_mesh(
        Mesh::new(
            BoxGeometry::new(0.4, 3.0, 6.0),
            StandardMaterial::dielectric([1.0, 0.04, 0.04], 0.85).with_emissive(2.5),
        )
        .with_xyz(-1.6, 1.5, 0.0),
    );
    scene.add_mesh(
        Mesh::new(
            BoxGeometry::new(0.4, 3.0, 6.0),
            StandardMaterial::dielectric([0.04, 0.15, 1.0], 0.85).with_emissive(2.5),
        )
        .with_xyz(1.6, 1.5, 8.0),
    );

    let aspect = w as f32 / h as f32;
    let cam_red = PerspectiveCamera::new(0.75, aspect, 0.1, 40.0)
        .look_at(Vec3::new(1.5, 1.6, 3.0), Vec3::new(-0.8, 0.35, 0.0))
        .into_camera();
    let cam_cut = PerspectiveCamera::new(0.75, aspect, 0.1, 40.0)
        .look_at(Vec3::new(-1.5, 1.6, 5.0), Vec3::new(0.8, 0.35, 8.0))
        .into_camera();

    let floor_pt = cam_red
        .project_to_screen(Vec3::new(-0.9, 0.0, 0.0), w as f32, h as f32)
        .expect("floor point must project");

    for samples in [1_u32, 4] {
        let qtr_cfg = PostProcessConfig::new()
            .with_bloom(BloomConfig::disabled())
            .with_fxaa(false)
            .with_tone_mapping(ToneMapping::Reinhard)
            .with_ssao(
                SsaoConfig::default()
                    .with_vbgi(true)
                    .with_quarter_res(true)
                    .with_temporal(true)
                    .with_radius(1.6)
                    .with_gi_intensity(1.8),
            );
        let full_cfg = PostProcessConfig {
            ssao: SsaoConfig::default().with_vbgi(true),
            ..qtr_cfg
        };

        let mut composer = EffectComposer::with_config(&gpu.device, w, h, samples, qtr_cfg);
        let mut renderer = Renderer::new(&gpu.device, composer.hdr_formats());
        let rgba_red = render_frames(
            &gpu,
            &mut renderer,
            &mut composer,
            &out,
            &scene,
            &cam_red,
            6,
        );
        let qtr_bytes = composer.estimated_post_attachment_bytes();

        let floor_rgb = avg_rgb(&rgba_red, w, h, floor_pt, 4);
        assert!(
            floor_rgb[0] > floor_rgb[2] + 6.0,
            "samples={samples}: quarter-res temporal VBGI must bounce warm red onto neutral floor: {floor_rgb:?}"
        );

        // Verify memory savings vs full-res VBGI.
        let mut full_composer = EffectComposer::with_config(&gpu.device, w, h, samples, full_cfg);
        let _ = render_frames(
            &gpu,
            &mut renderer,
            &mut full_composer,
            &out,
            &scene,
            &cam_red,
            1,
        );
        let full_bytes = full_composer.estimated_post_attachment_bytes();
        assert!(
            qtr_bytes * 4 < full_bytes,
            "samples={samples}: quarter-res temporal VBGI ({qtr_bytes} B) must use <25% of full-res VBGI ({full_bytes} B)"
        );

        // Hard camera cut (>90 deg turn) must reset temporal history immediately with zero red ghosting.
        let after_cut = render_frames(
            &gpu,
            &mut renderer,
            &mut composer,
            &out,
            &scene,
            &cam_cut,
            1,
        );

        let mut cold_composer = EffectComposer::with_config(&gpu.device, w, h, samples, qtr_cfg);
        let cold_cut = render_frames(
            &gpu,
            &mut renderer,
            &mut cold_composer,
            &out,
            &scene,
            &cam_cut,
            1,
        );

        // On a camera cut, temporal reset discards history; the only difference vs a cold composer
        // is the per-frame IGN angle offset, which stays tightly bounded and carries zero red ghosting.
        let blue_floor_pt = cam_cut
            .project_to_screen(Vec3::new(0.9, 0.0, 8.0), w as f32, h as f32)
            .expect("blue floor point must project");
        let cut_rgb = avg_rgb(&after_cut, w, h, blue_floor_pt, 4);
        let cold_rgb = avg_rgb(&cold_cut, w, h, blue_floor_pt, 4);
        assert!(
            cut_rgb[2] > cut_rgb[0] + 4.0,
            "samples={samples}: post-cut view must show cool blue bounce with zero red ghosting: {cut_rgb:?}"
        );
        assert!(
            (cut_rgb[0] - cold_rgb[0]).abs() < 6.0 && (cut_rgb[2] - cold_rgb[2]).abs() < 6.0,
            "samples={samples}: camera cut must match cold frame closely (cut={cut_rgb:?}, cold={cold_rgb:?})"
        );
    }
}

#[test]
fn quarter_res_temporal_ssao_darkens_creases_and_resets_on_camera_cut() {
    let Some(gpu) = gpu() else { return };
    let (w, h) = (320_u32, 240_u32);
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
        .with_background(0x10141c)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.9))
        .with_studio_fill_intensity(0.0);
    scene.add_mesh(Mesh::new(
        PlaneGeometry::new(16.0, 16.0),
        StandardMaterial::dielectric([0.78, 0.78, 0.78], 0.9),
    ));
    scene.add_mesh(
        Mesh::new(
            BoxGeometry::new(2.0, 2.0, 2.0),
            StandardMaterial::dielectric([0.78, 0.78, 0.78], 0.9),
        )
        .with_xyz(0.0, 1.0, 0.0),
    );

    let aspect = w as f32 / h as f32;
    let cam_a = PerspectiveCamera::new(0.75, aspect, 0.1, 40.0)
        .look_at(Vec3::new(0.0, 2.2, 4.5), Vec3::new(0.0, 0.4, 0.0))
        .into_camera();
    let cam_b = PerspectiveCamera::new(0.75, aspect, 0.1, 40.0)
        .look_at(Vec3::new(0.0, 2.2, -4.5), Vec3::new(0.0, 0.4, 0.0))
        .into_camera();

    let crease_pt = cam_a
        .project_to_screen(Vec3::new(0.0, 0.0, 1.12), w as f32, h as f32)
        .expect("crease point must project");
    let open_pt = cam_a
        .project_to_screen(Vec3::new(2.4, 0.0, 2.4), w as f32, h as f32)
        .expect("open floor point must project");

    let cfg = PostProcessConfig::new()
        .with_bloom(BloomConfig::disabled())
        .with_fxaa(false)
        .with_tone_mapping(ToneMapping::None)
        .with_ssao(
            SsaoConfig::default()
                .with_quarter_res(true)
                .with_temporal(true)
                .with_radius(0.85)
                .with_intensity(1.6),
        );

    let mut composer = EffectComposer::with_config(&gpu.device, w, h, 4, cfg);
    let mut renderer = Renderer::new(&gpu.device, composer.hdr_formats());
    let rgba = render_frames(&gpu, &mut renderer, &mut composer, &out, &scene, &cam_a, 6);

    let crease_luma = luma(avg_rgb(&rgba, w, h, crease_pt, 3));
    let open_luma = luma(avg_rgb(&rgba, w, h, open_pt, 3));
    assert!(
        crease_luma + 4.0 < open_luma,
        "quarter-res temporal SSAO must darken box-floor crease (crease={crease_luma:.1}, open={open_luma:.1})"
    );

    // Hard 180-degree camera cut must cleanly reset history.
    let after_cut = render_frames(&gpu, &mut renderer, &mut composer, &out, &scene, &cam_b, 1);
    let mut cold = EffectComposer::with_config(&gpu.device, w, h, 4, cfg);
    let cold_cut = render_frames(&gpu, &mut renderer, &mut cold, &out, &scene, &cam_b, 1);
    assert!(
        max_diff(&after_cut, &cold_cut) <= 18,
        "quarter-res temporal SSAO camera cut must closely match cold frame (max_diff={})",
        max_diff(&after_cut, &cold_cut)
    );
}

#[test]
fn dual_kawase_bloom_preserves_hdr_highlight_glow_without_fireflies() {
    let Some(gpu) = gpu() else { return };
    let (w, h) = (256_u32, 256_u32);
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
        .with_background(0x000000)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.0))
        .with_studio_fill_intensity(0.0);
    scene.add_mesh(Mesh::new(
        SphereGeometry::new(0.45, 24),
        StandardMaterial::dielectric([1.0, 0.75, 0.35], 0.9).with_emissive(6.0),
    ));

    let cam = PerspectiveCamera::new(0.75, 1.0, 0.1, 20.0)
        .look_at(Vec3::new(0.0, 0.0, 4.0), Vec3::ZERO)
        .into_camera();

    let cfg_off = PostProcessConfig::new()
        .with_ssao(SsaoConfig::disabled())
        .with_bloom(BloomConfig::disabled())
        .with_fxaa(false)
        .with_tone_mapping(ToneMapping::Aces);
    let cfg_on = cfg_off.with_bloom(
        BloomConfig::default()
            .with_threshold(0.85)
            .with_knee(0.35)
            .with_intensity(0.55)
            .with_radius(0.95),
    );

    let mut comp_off = EffectComposer::with_config(&gpu.device, w, h, 1, cfg_off);
    let mut renderer = Renderer::new(&gpu.device, comp_off.hdr_formats());
    let rgba_off = render_frames(&gpu, &mut renderer, &mut comp_off, &out, &scene, &cam, 1);

    let mut comp_on = EffectComposer::with_config(&gpu.device, w, h, 1, cfg_on);
    let rgba_on = render_frames(&gpu, &mut renderer, &mut comp_on, &out, &scene, &cam, 1);

    // Sample four symmetric halo ring points outside the sphere silhouette (~48 px from center).
    let offsets = [
        [127.5 + 48.0, 127.5],
        [127.5 - 48.0, 127.5],
        [127.5, 127.5 + 48.0],
        [127.5, 127.5 - 48.0],
    ];
    let mut ring_lumas = Vec::with_capacity(4);
    for pt in offsets {
        let l_off = luma(avg_rgb(&rgba_off, w, h, pt, 2));
        let l_on = luma(avg_rgb(&rgba_on, w, h, pt, 2));
        assert!(
            l_off < 1.0 && l_on > 12.0,
            "Dual-Kawase bloom must produce visible HDR halo at {pt:?} (off={l_off:.1}, on={l_on:.1})"
        );
        ring_lumas.push(l_on);
    }
    let min_ring = ring_lumas.iter().copied().fold(f32::INFINITY, f32::min);
    let max_ring = ring_lumas.iter().copied().fold(0.0_f32, f32::max);
    assert!(
        max_ring - min_ring < 6.0,
        "Dual-Kawase halo must be radially symmetric (ring lumas={ring_lumas:?})"
    );

    // Firefly stability: a tiny extreme HDR spark must stay smooth and non-explosive (Karis weight).
    let mut spark_scene = Scene::new()
        .with_background(0x000000)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.0))
        .with_studio_fill_intensity(0.0);
    spark_scene.add_mesh(Mesh::new(
        SphereGeometry::new(0.03, 12),
        StandardMaterial::dielectric([1.0, 1.0, 1.0], 0.9).with_emissive(80.0),
    ));
    let spark_rgba = render_frames(
        &gpu,
        &mut renderer,
        &mut comp_on,
        &out,
        &spark_scene,
        &cam,
        1,
    );
    let far_luma = luma(avg_rgb(&spark_rgba, w, h, [128.0 + 56.0, 128.0], 2));
    assert!(
        far_luma < 40.0,
        "Karis-weighted Dual-Kawase prefilter must suppress single-pixel firefly blowup (far_luma={far_luma:.1})"
    );
}
