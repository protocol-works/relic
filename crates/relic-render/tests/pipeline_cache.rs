//! Headless GPU integration tests for opt-in safe driver pipeline caching
//! ([`PIPELINE_CACHE_FEATURES`], [`GpuContextOptions::with_pipeline_cache`],
//! [`RelicPipelineCache`], and [`Renderer`]).

#![forbid(unsafe_code)]

use relic_core::glam::Vec3;
use relic_core::{
    AmbientLight, BoxGeometry, Camera, DirectionalLight, Mesh, MeshData, PerspectiveCamera,
    PlaneGeometry, PointLight, Scene, ShaderMaterial, SphereGeometry, StandardMaterial,
};
use relic_render::{
    EffectComposer, GpuContext, GpuContextOptions, InstancedMeshPass, OffscreenTarget,
    OutlineConfig, PIPELINE_CACHE_FEATURES, PostProcessConfig, RelicPipelineCache, Renderer,
    ShaderPass, ShadowPass, TargetFormats, supported_pipeline_cache_features,
    supports_pipeline_cache, wgpu,
};

const WIDTH: u32 = 160;
const HEIGHT: u32 = 96;

fn build_lit_pbr_scene() -> (Scene, Camera) {
    let mut scene = Scene::new()
        .with_background(0x0a0e17)
        .with_ambient_light(AmbientLight::new(0x9fb6ff, 0.14))
        .with_directional_light(
            DirectionalLight::new(Vec3::new(-0.45, 0.84, 0.36), 2.2)
                .with_color_hex(0xfff1dc)
                .with_cast_shadow(true),
        );

    scene.add_point_light(
        PointLight::new(Vec3::new(1.6, 2.0, 1.4), 0xffa654, 4.0, 10.0).with_cast_shadow(true),
    );

    scene.add_mesh(Mesh::new(
        PlaneGeometry::new(10.0, 10.0),
        StandardMaterial::dielectric_hex(0x8e99a8, 0.68),
    ));

    let hero = scene.add_mesh(
        Mesh::new(
            SphereGeometry::new(0.7, 32),
            StandardMaterial::gold().with_roughness(0.18),
        )
        .with_xyz(-0.45, 0.7, 0.0),
    );
    scene.set_outlined_nodes([hero]);

    scene.add_mesh(
        Mesh::new(
            BoxGeometry::new(0.8, 1.1, 0.8),
            StandardMaterial::dielectric_hex(0xd0523b, 0.42),
        )
        .with_xyz(0.8, 0.55, -0.3),
    );

    scene.add_mesh(
        Mesh::from_shader(
            SphereGeometry::new(0.28, 20),
            ShaderMaterial::from_fragment(
                "@fragment fn fs_main(in: VertOut) -> @location(0) vec4<f32> {
                     let n = normalize(in.world_normal);
                     let rim = pow(clamp(1.0 - abs(n.z), 0.0, 1.0), 2.0);
                     return vec4<f32>(model.custom[0].rgb * (0.45 + 0.85 * rim), 1.0);
                 }",
            )
            .with_uniform_color_hex(0, 0x60a5fa, 1.0),
        )
        .with_xyz(0.1, 1.55, 0.35),
    );

    let camera = PerspectiveCamera::new(0.72, WIDTH as f32 / HEIGHT as f32, 0.1, 50.0)
        .look_at(Vec3::new(0.0, 1.85, 4.2), Vec3::new(0.0, 0.7, 0.0))
        .into_camera();
    (scene, camera)
}

fn assert_lit_non_black(rgba: &[u8], label: &str) {
    assert_eq!(rgba.len(), (WIDTH * HEIGHT * 4) as usize);
    let bright_pixels = rgba
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|px| u16::from(px[0]) + u16::from(px[1]) + u16::from(px[2]) > 80)
        .count();
    assert!(
        bright_pixels > 200,
        "{label}: expected lit PBR geometry in rendered image, got only {bright_pixels} bright pixels"
    );
}

#[test]
fn headless_default_keeps_pipeline_cache_off_and_renders_normally() {
    let gpu = match GpuContext::headless() {
        Ok(gpu) => gpu,
        Err(err) => {
            eprintln!("skipping GPU test: {err}");
            return;
        }
    };

    assert_eq!(gpu.device.features(), wgpu::Features::empty());
    assert!(!supports_pipeline_cache(&gpu.device));

    let cache = RelicPipelineCache::new(&gpu.device);
    assert!(!cache.is_active());
    assert!(cache.as_wgpu().is_none());
    assert!(cache.get_data().is_none());

    let disabled = RelicPipelineCache::disabled();
    assert!(!disabled.is_active());
    assert!(disabled.as_wgpu().is_none());

    let target = OffscreenTarget::new(&gpu.device, WIDTH, HEIGHT, TargetFormats::default());
    let mut renderer = Renderer::new(&gpu.device, target.formats());
    assert!(!renderer.has_pipeline_cache());
    assert!(renderer.pipeline_cache_data().is_none());

    let (scene, camera) = build_lit_pbr_scene();
    let scope = gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);
    renderer.render(&gpu.device, &gpu.queue, &scene, &camera, &target);
    let err = pollster::block_on(scope.pop());
    assert!(
        err.is_none(),
        "unexpected validation error on baseline render: {err:?}"
    );

    let rgba = target
        .read_rgba(&gpu.device, &gpu.queue)
        .expect("baseline read_rgba");
    assert_lit_non_black(&rgba, "baseline Features::empty() render");
}

#[test]
fn opt_in_pipeline_cache_creates_safe_driver_cache_and_renders_lit_pbr_scene() {
    let options = GpuContextOptions::new().with_pipeline_cache(true);
    assert!(options.pipeline_cache());

    let gpu = match GpuContext::headless_with(options) {
        Ok(gpu) => gpu,
        Err(err) => {
            eprintln!("skipping GPU test: {err}");
            return;
        }
    };

    let adapter_features = supported_pipeline_cache_features(&gpu.adapter);
    assert_eq!(
        adapter_features,
        gpu.adapter.features() & PIPELINE_CACHE_FEATURES
    );
    let expected_active = adapter_features.contains(PIPELINE_CACHE_FEATURES);
    assert_eq!(supports_pipeline_cache(&gpu.device), expected_active);

    let scope = gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);

    let standalone_cache = RelicPipelineCache::new(&gpu.device);
    assert_eq!(
        standalone_cache.is_active(),
        supports_pipeline_cache(&gpu.device)
    );
    assert_eq!(
        standalone_cache.as_wgpu().is_some(),
        supports_pipeline_cache(&gpu.device)
    );

    // Verify core standalone pass constructors accept the safe driver pipeline cache cleanly.
    let formats = TargetFormats::default();
    let _mesh_pass = InstancedMeshPass::with_cache(
        &gpu.device,
        formats,
        &MeshData::unit_box(),
        8,
        standalone_cache.as_wgpu(),
    );
    let _shadow_pass = ShadowPass::with_cache(&gpu.device, standalone_cache.as_wgpu());
    let shader_pass =
        ShaderPass::new(&gpu.device, formats).with_pipeline_cache(standalone_cache.as_wgpu());
    assert_eq!(
        shader_pass.pipeline_cache().is_some(),
        standalone_cache.is_active()
    );

    let target = OffscreenTarget::new(&gpu.device, WIDTH, HEIGHT, formats);
    let mut renderer = Renderer::new(&gpu.device, target.formats());
    assert_eq!(
        renderer.has_pipeline_cache(),
        supports_pipeline_cache(&gpu.device)
    );
    assert_eq!(
        renderer.pipeline_cache().is_active(),
        supports_pipeline_cache(&gpu.device)
    );

    let (scene, camera) = build_lit_pbr_scene();
    renderer.render(&gpu.device, &gpu.queue, &scene, &camera, &target);
    let direct_rgba = target
        .read_rgba(&gpu.device, &gpu.queue)
        .expect("direct cached read_rgba");
    assert_lit_non_black(&direct_rgba, "opt-in pipeline-cache direct PBR render");

    let post_cfg = PostProcessConfig::default().with_outline(OutlineConfig::gold(2.0));
    let mut composer = EffectComposer::with_config_and_cache(
        &gpu.device,
        WIDTH,
        HEIGHT,
        target.formats().samples,
        post_cfg,
        renderer.pipeline_cache().as_wgpu(),
    );
    assert_eq!(
        composer.pipeline_cache().is_some(),
        renderer.has_pipeline_cache()
    );
    renderer.render_with_composer(
        &mut composer,
        &gpu.device,
        &gpu.queue,
        &scene,
        &camera,
        &target,
    );
    let post_rgba = target
        .read_rgba(&gpu.device, &gpu.queue)
        .expect("composer cached read_rgba");
    assert_lit_non_black(&post_rgba, "opt-in pipeline-cache EffectComposer render");

    let cache_bytes = renderer.pipeline_cache_data();
    if !renderer.has_pipeline_cache() {
        assert!(cache_bytes.is_none());
    }

    let err = pollster::block_on(scope.pop());
    assert!(
        err.is_none(),
        "unexpected validation error with opt-in pipeline cache: {err:?}"
    );
}
