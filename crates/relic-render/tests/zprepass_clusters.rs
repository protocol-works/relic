//! Opaque depth pre-pass and Z-binned clustered Forward+ equivalence tests.
//!
//! Verifies that enabling or disabling the camera opaque Z-prepass (`Renderer::set_depth_prepass`)
//! and Z-binned `48×28×32` + `256`-Z-bin light culling (`Renderer::set_light_culling`) produces
//! pixel-equivalent lighting across:
//! - `1×` and `4×` MSAA targets,
//! - perspective and orthographic cameras,
//! - heavy front-to-back and back-to-front opaque overdraw (`Mesh`, `InstancedMesh`, `Lod`),
//! - perforated `AlphaMode::Mask` (`with_alpha_cutoff`) and `with_alpha_to_coverage` cutouts
//!   placed in front of, coplanar with, and behind solid opaque geometry,
//! - dithered `Lod` cross-fade bands,
//! - `SkinnedMesh`, `VatMesh`, and custom `ShaderMaterial` opaque draws (`LessEqual` + depth write),
//! - `EffectComposer` post-processing reading the depth attachment (SSAO + bloom + tone mapping),
//! - and caller-owned `Renderer::prepare` + `Renderer::draw` render passes.
//!
//! Skips cleanly when no GPU adapter is available.

use std::sync::Arc;

use relic_core::glam::{Mat4, Quat, Vec3};
use relic_core::{
    AmbientLight, BoxGeometry, Camera, CylinderGeometry, DetailMap, DirectionalLight,
    GeometryVideo, GeometryVideoConfig, HemisphereLight, InstancedMesh, Lod, Mesh,
    OrthographicCamera, PerspectiveCamera, PhysicalMaterial, PlaneGeometry, PointLight, Scene,
    ShaderMaterial, Skeleton, SkinnedMesh, SphereGeometry, SpotLight, StandardMaterial, Texture2D,
    TorusGeometry, VatMesh, box_mesh,
};
use relic_render::{
    BloomConfig, EffectComposer, GpuContext, GpuContextOptions, OffscreenTarget, PostProcessConfig,
    Renderer, SsaoConfig, TargetFormats, supports_gpu_timings,
};

const WIDTH: u32 = 320;
const HEIGHT: u32 = 200;

fn gpu() -> Option<GpuContext> {
    match GpuContext::headless() {
        Ok(gpu) => Some(gpu),
        Err(e) => {
            eprintln!("skipping GPU test: {e}");
            None
        }
    }
}

/// Perforated lattice texture with crisp transparent windows so solid objects behind a cutout card
/// must remain visible through the holes while opaque bars occlude what lies behind them.
fn perforated_lattice_texture() -> Texture2D {
    let size = 64_u32;
    let mut rgba = Vec::with_capacity((size * size * 4) as usize);
    for y in 0..size {
        for x in 0..size {
            let bar_x = (x % 16) < 6;
            let bar_y = (y % 16) < 6;
            let solid = bar_x || bar_y;
            let color = if bar_x && bar_y {
                [235, 195, 90]
            } else {
                [90, 210, 175]
            };
            rgba.extend_from_slice(&[color[0], color[1], color[2], if solid { 255 } else { 0 }]);
        }
    }
    Texture2D::from_rgba8(size, size, rgba)
}

fn wave_video() -> Arc<GeometryVideo> {
    let (cols, rows) = (8_u32, 6_u32);
    let frame = |lift: f32| -> Vec<Vec3> {
        (0..rows)
            .flat_map(|r| (0..cols).map(move |c| (c as f32, r as f32)))
            .map(|(c, r)| Vec3::new(c * 0.35 - 1.2, lift * (c * 0.8).sin(), r * 0.35 - 0.9))
            .collect()
    };
    let frames = [frame(0.18), frame(0.24)];
    Arc::new(
        GeometryVideo::encode(cols, rows, &frames, GeometryVideoConfig::new())
            .expect("encode test VAT video"),
    )
}

/// Builds a 128-light scene with heavy overlapping opaque layers, cutouts (hard discard +
/// alpha-to-coverage) in front of and behind solid props, double-sided surfaces, detail maps,
/// `InstancedMesh`, dithered `Lod`, `SkinnedMesh`, `VatMesh`, custom `ShaderMaterial`,
/// refractive glass, and translucent meshes.
fn complex_zprepass_scene() -> Scene {
    let mut scene = Scene::new()
        .with_background(0x060911)
        .with_ambient_light(AmbientLight::new(0xb8c8ff, 0.06))
        .with_hemisphere_light(HemisphereLight::new(0x8898c0, 0x241a12, 0.10))
        .with_directional_light(
            DirectionalLight::new(Vec3::new(-0.52, 0.80, 0.28), 1.4).with_csm(3, 40.0),
        );

    let lattice_tex = scene.add_texture(perforated_lattice_texture());
    let detail_tex = scene.add_texture(Texture2D::checkerboard(16, 4, 0x999999, 0x777777));

    // Floor drawn first (large plane whose centroid is behind foreground props and in front of
    // background props, exercising back-to-front overdraw without Z-prepass).
    scene.add_mesh(
        Mesh::new(
            PlaneGeometry::new(36.0, 36.0),
            StandardMaterial::dielectric_hex(0x283042, 0.72)
                .with_detail_map(DetailMap::new(detail_tex)),
        )
        .with_cast_shadow(false),
    );

    // Dense overlapping rows of opaque PBR and physical-material props (single- & double-sided).
    for gz in 0..8_i32 {
        for gx in 0..8_i32 {
            let idx = (gz * 8 + gx) as u32;
            let x = (gx as f32 - 3.5) * 1.45;
            let z = (gz as f32 - 3.5) * 1.55;
            let mat = match idx % 7 {
                0 => PhysicalMaterial::clearcoat_paint(0xd93829, 0.25, 0.06),
                1 => PhysicalMaterial::velvet(0x4f359b, 0xb89cff, 0.42).with_double_sided(true),
                2 => StandardMaterial::metal_hex(0xd8a24a, 0.18),
                3 => PhysicalMaterial::refractive_glass(0xd8f3ff, 1.5, 0.05),
                4 => StandardMaterial::dielectric_hex(0x4f8cff, 0.45).with_opacity(0.62),
                _ => StandardMaterial::dielectric_hex(0x9ab0c8, 0.36),
            };
            let mesh = match idx % 4 {
                0 => Mesh::new(SphereGeometry::new(0.58, 20), mat),
                1 => Mesh::new(BoxGeometry::new(0.92, 1.35, 0.92), mat),
                2 => Mesh::new(CylinderGeometry::uniform(0.48, 1.3, 20), mat),
                _ => Mesh::new(TorusGeometry::new(0.48, 0.18, 16, 28), mat),
            };
            scene.add_mesh(mesh.with_xyz(x, 0.68, z));
        }
    }

    // Solid bright backdrop wall behind perforated cutout screens + foreground solid occluder in
    // front of part of the cutout screen.
    scene.add_mesh(
        Mesh::new(
            BoxGeometry::new(7.5, 3.0, 0.35),
            StandardMaterial::dielectric_hex(0xe04f3e, 0.35),
        )
        .with_xyz(0.0, 1.5, -1.6),
    );
    // Hard-discard `AlphaMode::Mask` perforated screen in front of the red wall.
    scene.add_mesh(
        Mesh::new(
            BoxGeometry::new(3.2, 2.4, 0.08),
            StandardMaterial::dielectric_hex(0xffffff, 0.45)
                .with_albedo_map(lattice_tex)
                .with_alpha_cutoff(0.5)
                .with_double_sided(true),
        )
        .with_xyz(-1.7, 1.3, 0.6),
    );
    // `alpha_to_coverage` perforated screen on the right half.
    scene.add_mesh(
        Mesh::new(
            BoxGeometry::new(3.2, 2.4, 0.08),
            StandardMaterial::dielectric_hex(0xffffff, 0.45)
                .with_albedo_map(lattice_tex)
                .with_alpha_cutoff(0.5)
                .with_alpha_to_coverage(true)
                .with_double_sided(true),
        )
        .with_xyz(1.7, 1.3, 0.6),
    );
    // Solid gold sphere in front of the cutout screens (must occlude the cutouts cleanly).
    scene.add_mesh(
        Mesh::new(SphereGeometry::new(0.75, 22), StandardMaterial::gold()).with_xyz(-1.1, 1.2, 2.1),
    );

    // Retained `InstancedMesh` cluster overlapping foreground and midground.
    let mut instanced = InstancedMesh::new(
        BoxGeometry::new(0.45, 1.6, 0.45),
        StandardMaterial::metal_hex(0xc4d0e0, 0.24),
        16,
    );
    for i in 0..16 {
        let a = (i as f32) * 0.39;
        let pos = Vec3::new(a.cos() * 3.4, 0.8, a.sin() * 3.4);
        instanced.set_matrix_at(
            i,
            Mat4::from_rotation_translation(Quat::from_rotation_y(a), pos),
        );
    }
    scene.add_instanced_mesh(instanced);

    // Dithered cross-fade `Lod` placed inside its transition band (`distance ~ 11.5`).
    scene.add_lod(
        Lod::new(StandardMaterial::dielectric_hex(0xf5c26b, 0.32))
            .add_level(0.0, SphereGeometry::new(0.7, 20))
            .add_level(11.5, BoxGeometry::cube(1.2))
            .with_cross_fade(0.35)
            .with_xyz(2.2, 1.1, 2.4),
    );

    // Opaque `SkinnedMesh`, `VatMesh`, and custom `ShaderMaterial` draws (`LessEqual` + depth write).
    let pillar = box_mesh(Vec3::new(0.75, 2.3, 0.75));
    let vcount = pillar.vertices.len();
    scene.add_skinned_mesh(
        SkinnedMesh::new(
            pillar,
            vec![[0; 4]; vcount],
            vec![[1.0, 0.0, 0.0, 0.0]; vcount],
            Skeleton::new(Vec::new(), Vec::new()),
            StandardMaterial::dielectric_hex(0xebe4d4, 0.42),
        )
        .with_xyz(-2.8, 1.15, 2.2),
    );
    scene.add_vat_mesh(
        VatMesh::new(
            wave_video(),
            StandardMaterial::dielectric_hex(0xd4cbb8, 0.55),
        )
        .with_subdivision(2)
        .with_xyz(0.2, 1.9, 2.5),
    );
    scene.add_mesh(
        Mesh::new(SphereGeometry::new(0.55, 18), StandardMaterial::default())
            .with_shader(ShaderMaterial::from_fragment(
                r#"
                @fragment
                fn fs_main(in: VertOut) -> @location(0) vec4<f32> {
                    let n = normalize(in.world_normal);
                    return vec4<f32>(n * 0.5 + vec3<f32>(0.5), 1.0);
                }
                "#,
            ))
            .with_xyz(3.1, 0.9, 2.7),
    );

    // 128 total active lights: 1 CSM directional + 1 spot + 1 shadowed point + 125 ranged points.
    scene.add_point_light(
        PointLight::new(Vec3::new(0.4, 3.2, 1.0), 0xffb347, 4.8, 13.0).with_cast_shadow(true),
    );
    scene.add_spot_light(
        SpotLight::look_at(
            Vec3::new(5.5, 7.0, 5.5),
            Vec3::ZERO,
            0x56e4ff,
            16.0,
            20.0,
            0.44,
        )
        .with_cast_shadow(true),
    );
    for k in 0..125_u32 {
        let ring = (k % 5) as f32;
        let angle = k as f32 * 0.255 + ring * 0.65;
        let radius = 1.8 + ring * 2.1;
        let color = [0x38bdf8, 0xffb347, 0x5ef2a8, 0xf472b6][(k % 4) as usize];
        scene.add_point_light(PointLight::new(
            Vec3::new(
                angle.cos() * radius,
                1.1 + 0.28 * ring,
                angle.sin() * radius,
            ),
            color,
            1.45,
            3.2 + (k % 3) as f32 * 0.75,
        ));
    }

    scene
}

fn formats(samples: u32) -> TargetFormats {
    TargetFormats {
        samples,
        ..TargetFormats::default()
    }
}

fn max_and_differing_pixels(a: &[u8], b: &[u8], threshold: u8) -> (u8, usize) {
    assert_eq!(a.len(), b.len());
    let mut max_diff = 0_u8;
    let mut count = 0_usize;
    for (pa, pb) in a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0) {
        let d = (0..4).map(|c| pa[c].abs_diff(pb[c])).max().unwrap_or(0);
        max_diff = max_diff.max(d);
        count += usize::from(d > threshold);
    }
    (max_diff, count)
}

fn render_direct(
    gpu: &GpuContext,
    samples: u32,
    scene: &Scene,
    camera: &Camera,
    depth_prepass: bool,
    light_culling: bool,
) -> Vec<u8> {
    let target = OffscreenTarget::new(&gpu.device, WIDTH, HEIGHT, formats(samples));
    let mut renderer = Renderer::new(&gpu.device, formats(samples));
    assert!(renderer.depth_prepass(), "depth prepass defaults to true");
    assert!(renderer.light_culling(), "light culling defaults to true");
    renderer.set_depth_prepass(depth_prepass);
    renderer.set_light_culling(light_culling);
    assert_eq!(renderer.depth_prepass(), depth_prepass);
    assert_eq!(renderer.light_culling(), light_culling);

    for _ in 0..2 {
        renderer.render(&gpu.device, &gpu.queue, scene, camera, &target);
    }
    target
        .read_rgba(&gpu.device, &gpu.queue)
        .expect("readback resolved target")
}

#[test]
fn zprepass_and_zbinned_clusters_match_unculled_single_pass_across_msaa_and_cutouts() {
    let Some(gpu) = gpu() else { return };
    let scene = complex_zprepass_scene();
    let aspect = WIDTH as f32 / HEIGHT as f32;
    let cameras = [
        (
            "perspective overview",
            PerspectiveCamera::new(0.80, aspect, 0.15, 90.0)
                .look_at(Vec3::new(0.0, 4.6, 11.2), Vec3::new(0.0, 1.0, 0.0))
                .into_camera(),
        ),
        (
            "close-up through cutout lattice",
            PerspectiveCamera::new(0.92, aspect, 0.1, 60.0)
                .look_at(Vec3::new(-1.8, 1.45, 3.6), Vec3::new(-1.4, 1.3, -1.6))
                .into_camera(),
        ),
        (
            "orthographic oblique",
            OrthographicCamera::new(5.5, aspect, -10.0, 70.0)
                .look_at(Vec3::new(7.0, 8.0, 10.0), Vec3::new(0.0, 0.8, 0.0))
                .into_camera(),
        ),
    ];

    for samples in [1_u32, 4_u32] {
        for (cam_name, camera) in &cameras {
            let baseline = render_direct(&gpu, samples, &scene, camera, false, false);
            let prepass_only = render_direct(&gpu, samples, &scene, camera, true, false);
            let clusters_only = render_direct(&gpu, samples, &scene, camera, false, true);
            let both_on = render_direct(&gpu, samples, &scene, camera, true, true);

            // Z-binned clusters alone must be bit-equivalent everywhere (`<= 1` LSB rounding).
            let (cluster_max, cluster_over_one) =
                max_and_differing_pixels(&baseline, &clusters_only, 1);
            assert_eq!(
                cluster_over_one, 0,
                "{cam_name} @ {samples}x MSAA (z-binned clusters only): {cluster_over_one} pixels differed by > 1 LSB (max_diff={cluster_max})"
            );

            // With Z-prepass (`CompareFunction::Equal`), >99.99% of pixels match within `<= 1`
            // LSB; at most a handful of degenerate shared-pole/seam pixels (`<= 8` of `64,000`)
            // may pick the last vs first equal-depth triangle with tiny interpolation delta.
            for (mode_name, actual) in [
                ("zprepass only", &prepass_only),
                ("zprepass + z-binned clusters", &both_on),
            ] {
                let (max_diff, over_one) = max_and_differing_pixels(&baseline, actual, 1);
                assert!(
                    over_one <= 8 && max_diff <= 16,
                    "{cam_name} @ {samples}x MSAA ({mode_name}): {over_one} pixels differed by > 1 LSB (max_diff={max_diff})"
                );
            }
        }
    }
}

#[test]
fn zprepass_preserves_composer_ssao_depth_and_caller_owned_draw_passes() {
    let Some(gpu) = gpu() else { return };
    let scene = complex_zprepass_scene();
    let aspect = WIDTH as f32 / HEIGHT as f32;
    let camera = PerspectiveCamera::new(0.80, aspect, 0.15, 90.0)
        .look_at(Vec3::new(0.0, 4.2, 10.5), Vec3::new(0.0, 1.0, 0.0))
        .into_camera();

    // 1. HDR EffectComposer (SSAO + Bloom + ToneMapping) must read identical depth with Z-prepass
    //    on vs off.
    let post = PostProcessConfig::new()
        .with_ssao(SsaoConfig::default().with_radius(0.6).with_intensity(1.3))
        .with_bloom(BloomConfig::default().with_intensity(0.3));
    let run_composer = |depth_prepass: bool| -> Vec<u8> {
        let out = OffscreenTarget::new_color_only(
            &gpu.device,
            WIDTH,
            HEIGHT,
            wgpu::TextureFormat::Rgba8UnormSrgb,
        );
        let mut composer = EffectComposer::with_config(&gpu.device, WIDTH, HEIGHT, 4, post);
        let mut renderer = Renderer::new(&gpu.device, composer.hdr_target().formats());
        renderer.set_depth_prepass(depth_prepass);
        renderer.render_with_composer(
            &mut composer,
            &gpu.device,
            &gpu.queue,
            &scene,
            &camera,
            &out,
        );
        out.read_rgba(&gpu.device, &gpu.queue)
            .expect("composer readback")
    };
    let comp_off = run_composer(false);
    let comp_on = run_composer(true);
    let (max_diff, over_one) = max_and_differing_pixels(&comp_off, &comp_on, 1);
    assert!(
        over_one <= 8 && max_diff <= 16,
        "EffectComposer SSAO/HDR output differed with Z-prepass on vs off (over_one={over_one}, max_diff={max_diff})"
    );

    // 2. Caller-owned `prepare` + `encode_shadows` + `draw` (without `encode_into`) must render
    //    cleanly even while `renderer.depth_prepass()` is `true`.
    let mut simple_scene = Scene::new()
        .with_background(0x0a0e18)
        .with_directional_light(DirectionalLight::new(Vec3::new(-0.4, 0.8, 0.4), 1.8));
    simple_scene.add_mesh(Mesh::new(
        SphereGeometry::new(1.1, 24),
        StandardMaterial::gold(),
    ));
    let target_a = OffscreenTarget::new(&gpu.device, 128, 128, formats(1));
    let target_b = OffscreenTarget::new(&gpu.device, 128, 128, formats(1));
    let mut renderer = Renderer::new(&gpu.device, formats(1));
    renderer.render(&gpu.device, &gpu.queue, &simple_scene, &camera, &target_a);

    renderer.prepare(&gpu.device, &gpu.queue, &simple_scene, &camera);
    let mut enc = gpu.device.create_command_encoder(&Default::default());
    renderer.encode_shadows(&mut enc);
    {
        let mut pass = target_b.begin(&mut enc, wgpu::Color::BLACK);
        renderer.draw(&mut pass);
    }
    gpu.queue.submit([enc.finish()]);
    let px_a = target_a.read_rgba(&gpu.device, &gpu.queue).expect("read a");
    let px_b = target_b.read_rgba(&gpu.device, &gpu.queue).expect("read b");
    // Background color differs only where `target_b.begin` cleared to BLACK; center sphere pixels
    // must match.
    let center = ((64 * 128 + 64) * 4) as usize;
    for c in 0..3 {
        assert!(
            px_a[center + c].abs_diff(px_b[center + c]) <= 1,
            "caller-owned draw pass differed at center channel {c}: {} vs {}",
            px_a[center + c],
            px_b[center + c]
        );
    }
}

#[test]
fn gpu_timings_record_depth_prepass_when_enabled() {
    let Ok(gpu) = GpuContext::headless_with(GpuContextOptions::new().with_gpu_timings(true)) else {
        return;
    };
    if !supports_gpu_timings(&gpu.device) {
        return;
    }
    let mut scene = Scene::new().with_directional_light(DirectionalLight::new(Vec3::Y, 1.0));
    scene.add_mesh(Mesh::new(BoxGeometry::cube(1.0), StandardMaterial::gold()));
    let camera = PerspectiveCamera::new(0.8, 1.0, 0.1, 50.0)
        .look_at(Vec3::new(0.0, 1.5, 4.0), Vec3::ZERO)
        .into_camera();
    let target = OffscreenTarget::new(&gpu.device, 128, 128, formats(4));
    let mut renderer = Renderer::new(&gpu.device, formats(4));
    assert!(renderer.set_gpu_timings(&gpu.queue, true));

    for _ in 0..6 {
        renderer.render(&gpu.device, &gpu.queue, &scene, &camera, &target);
        gpu.device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("GPU poll succeeded");
    }
    let timings = renderer.gpu_timings().expect("gpu timings readback");
    assert!(
        timings.pass_ms("depth prepass").is_some(),
        "expected 'depth prepass' in timed passes: {:?}",
        timings.passes()
    );

    // Turning depth prepass off omits it from subsequent timed frames.
    renderer.set_depth_prepass(false);
    for _ in 0..6 {
        renderer.render(&gpu.device, &gpu.queue, &scene, &camera, &target);
        gpu.device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("GPU poll succeeded");
    }
    let timings_off = renderer.gpu_timings().expect("gpu timings readback");
    assert!(
        timings_off.pass_ms("depth prepass").is_none(),
        "expected no 'depth prepass' when disabled: {:?}",
        timings_off.passes()
    );
}
