//! Unit and headless Metal/Vulkan GPU regression tests for the four toggleable PBR & color
//! features:
//! 1. Multi-scattering GGX energy compensation (OpenPBR / Turquin).
//! 2. Khronos PBR Neutral tone mapping (`ToneMapping::PbrNeutral`).
//! 3. Constant-time stochastic microfacet glints (Kemppinen et al., SIGGRAPH Asia 2025).
//! 4. Practical real-time 3-tap hex-tiling anti-repetition (Mikkelsen, JCGT).
//!
//! GPU tests skip cleanly when no adapter is available.

use std::f32::consts::FRAC_PI_2;

use relic_core::glam::{Quat, Vec2, Vec3};
use relic_core::{
    AmbientLight, DirectionalLight, Geometry, Mesh, OrthographicCamera, PerspectiveCamera, Scene,
    StandardMaterial, Texture2D, TextureWrap, Transform,
};
use relic_render::{
    EffectComposer, GpuContext, InstanceData, InstancedMeshPass, Lighting, OffscreenTarget,
    PostProcessConfig, Renderer, TargetFormats, ToneMapping,
};

const W: u32 = 96;
const H: u32 = 96;

fn gpu() -> Option<GpuContext> {
    match GpuContext::headless() {
        Ok(gpu) => Some(gpu),
        Err(e) => {
            eprintln!("skipping GPU test: {e}");
            None
        }
    }
}

fn render_scene(gpu: &GpuContext, scene: &Scene, camera: &relic_core::Camera) -> Vec<u8> {
    let target = OffscreenTarget::new(
        &gpu.device,
        W,
        H,
        TargetFormats {
            samples: 1,
            ..TargetFormats::default()
        },
    );
    let mut renderer = Renderer::new(&gpu.device, target.formats());
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    renderer.encode_into(
        &gpu.device,
        &gpu.queue,
        &mut encoder,
        scene,
        camera,
        &target,
    );
    gpu.queue.submit([encoder.finish()]);
    target.read_rgba(&gpu.device, &gpu.queue).expect("readback")
}

fn render_hdr_quad(gpu: &GpuContext, rgb: [f32; 3], tone_mapping: ToneMapping) -> [u8; 4] {
    let target = OffscreenTarget::new(
        &gpu.device,
        32,
        32,
        TargetFormats {
            samples: 1,
            ..TargetFormats::default()
        },
    );
    let config = PostProcessConfig::new()
        .without_ssao()
        .without_bloom()
        .without_fxaa()
        .with_tone_mapping(tone_mapping);
    let camera =
        OrthographicCamera::new(1.0, 1.0, 0.1, 10.0).look_at(Vec3::new(0.0, 0.0, 5.0), Vec3::ZERO);
    let mut composer = EffectComposer::with_config(&gpu.device, 32, 32, 1, config);
    let mut planes = InstancedMeshPass::planes(&gpu.device, composer.hdr_formats(), 1);
    let quad = [InstanceData::new(
        Vec3::ZERO,
        Vec3::splat(8.0),
        Quat::from_rotation_x(FRAC_PI_2),
        rgb,
    )
    .emissive()
    .unfogged()];
    planes.upload(&gpu.queue, &camera, &Lighting::default(), &quad);

    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    {
        let mut pass = composer.begin_hdr(&mut encoder, wgpu::Color::BLACK);
        planes.draw(&mut pass);
    }
    composer.encode_post(&gpu.device, &gpu.queue, &mut encoder, &camera, &target);
    gpu.queue.submit([encoder.finish()]);
    let rgba = target.read_rgba(&gpu.device, &gpu.queue).expect("readback");
    let center = ((16 * 32 + 16) * 4) as usize;
    [
        rgba[center],
        rgba[center + 1],
        rgba[center + 2],
        rgba[center + 3],
    ]
}

fn mean_luma(rgba: &[u8]) -> f32 {
    let px = rgba.as_chunks::<4>().0;
    let sum: f32 = px
        .iter()
        .map(|p| 0.2126 * f32::from(p[0]) + 0.7152 * f32::from(p[1]) + 0.0722 * f32::from(p[2]))
        .sum();
    sum / px.len().max(1) as f32
}

#[test]
fn scene_and_material_builders_have_backwards_compatible_defaults() {
    let mut scene = Scene::new();
    assert!(scene.multi_scattering_ggx);
    scene.set_multi_scattering_ggx(false);
    assert!(!scene.multi_scattering_ggx);
    let scene = scene.with_multi_scattering_ggx(true);
    assert!(scene.multi_scattering_ggx);

    let plain = StandardMaterial::default();
    assert_eq!(plain.glint_strength, 0.0);
    assert_eq!(plain.glint_density, 64.0);
    assert!(!plain.hex_tiling);
    assert!(!plain.has_surface_detail());

    let glinted = plain.with_glints(1.5, 128.0);
    assert_eq!(glinted.glint_strength, 1.5);
    assert_eq!(glinted.glint_density, 128.0);
    assert!(!glinted.has_surface_detail());

    let clamped = plain.with_glints(f32::NAN, -10.0);
    assert_eq!(clamped.glint_strength, 0.0);
    assert_eq!(clamped.glint_density, 1.0);

    let tiled = plain.with_hex_tiling(true);
    assert!(tiled.hex_tiling);
    assert!(tiled.has_surface_detail());

    // InstanceData packing preserves AO when glints are off (non-negative) and when on.
    let base_inst =
        InstanceData::new(Vec3::ZERO, Vec3::ONE, Quat::IDENTITY, [1.0; 3]).with_ao_intensity(0.65);
    assert_eq!(base_inst.shadow_flags[1], 0.65);
    assert_eq!(base_inst.with_glints(0.0, 64.0).shadow_flags[1], 0.65);
    let packed = base_inst.with_glints(1.5, 128.0);
    assert!(packed.shadow_flags[1] < 0.0);
    // Changing AO after enabling glints keeps glints active (still negative packed).
    assert!(packed.with_ao_intensity(0.4).shadow_flags[1] < 0.0);
}

#[test]
fn multi_scattering_ggx_restores_energy_on_rough_metals() {
    let Some(gpu) = gpu() else { return };

    let make_scene = |ms_ggx: bool| {
        let mut scene = Scene::new()
            .with_background(0x000000)
            .with_ambient_light(AmbientLight::new(0x000000, 0.0))
            .with_directional_light(DirectionalLight::new(Vec3::new(0.2, 0.35, 1.0), 2.5))
            .with_environment_intensity(0.0)
            .with_studio_fill_intensity(0.0)
            .with_multi_scattering_ggx(ms_ggx);
        let rough_gold = StandardMaterial::metal([0.95, 0.78, 0.35], 0.85).with_rim(0.0);
        scene.add_mesh(Mesh::new(
            Geometry::Sphere {
                radius: 1.0,
                segments: 24,
            },
            rough_gold,
        ));
        scene
    };

    let camera = PerspectiveCamera::new(40.0_f32.to_radians(), 1.0, 0.1, 20.0)
        .look_at(Vec3::new(0.0, 0.0, 3.2), Vec3::ZERO);
    let img_off = render_scene(&gpu, &make_scene(false), &camera);
    let img_on = render_scene(&gpu, &make_scene(true), &camera);

    let luma_off = mean_luma(&img_off);
    let luma_on = mean_luma(&img_on);
    assert!(
        luma_on > luma_off + 3.0,
        "multi-scattering GGX must recover lost specular energy on rough metal (off={luma_off:.2}, on={luma_on:.2})"
    );
}

#[test]
fn pbr_neutral_tone_mapping_preserves_midtone_hue_and_compresses_highlights() {
    let Some(gpu) = gpu() else { return };

    // Mid-range saturated crimson: PBR Neutral should stay close to linear with zero hue shift,
    // unlike ACES which noticeably shifts red/orange hues.
    let mid_none = render_hdr_quad(&gpu, [0.55, 0.08, 0.02], ToneMapping::None);
    let mid_pbr = render_hdr_quad(&gpu, [0.55, 0.08, 0.02], ToneMapping::PbrNeutral);
    assert!(
        (i32::from(mid_none[0]) - i32::from(mid_pbr[0])).abs() <= 14,
        "midtone red should stay near linear under PBR Neutral (none={mid_none:?}, pbr={mid_pbr:?})"
    );
    assert!(
        mid_pbr[0] > mid_pbr[1] * 2 && mid_pbr[1] > mid_pbr[2],
        "midtone channel ordering must be preserved (pbr={mid_pbr:?})"
    );

    // Blazing HDR orange: PBR Neutral compresses peak smoothly and desaturates toward white,
    // lifting green & blue relative to clipped ToneMapping::None.
    let hi_none = render_hdr_quad(&gpu, [8.0, 0.5, 0.02], ToneMapping::None);
    let hi_pbr = render_hdr_quad(&gpu, [8.0, 0.5, 0.02], ToneMapping::PbrNeutral);
    let hi_aces = render_hdr_quad(&gpu, [8.0, 0.5, 0.02], ToneMapping::Aces);
    assert_eq!(hi_none[0], 255);
    assert!(
        hi_pbr[2] > hi_none[2] + 30,
        "PBR Neutral should desaturate blazing highlights (none={hi_none:?}, pbr={hi_pbr:?})"
    );
    assert_ne!(
        hi_pbr, hi_aces,
        "PBR Neutral output should be distinct from ACES (pbr={hi_pbr:?}, aces={hi_aces:?})"
    );
}

#[test]
fn stochastic_microfacet_glints_toggle_cleanly_and_add_sparkles() {
    let Some(gpu) = gpu() else { return };

    let make_scene = |glints: Option<(f32, f32)>| {
        let mut scene = Scene::new()
            .with_background(0x000000)
            .with_ambient_light(AmbientLight::new(0x000000, 0.0))
            .with_directional_light(DirectionalLight::new(Vec3::new(0.45, 0.35, 0.85), 1.0))
            .with_environment_intensity(0.0)
            .with_studio_fill_intensity(0.0);
        let mut mat = StandardMaterial::metal([0.4, 0.4, 0.45], 0.5).with_rim(0.0);
        if let Some((strength, density)) = glints {
            mat = mat.with_glints(strength, density);
        }
        scene.add_mesh(
            Mesh::new(Geometry::Plane(Vec2::new(2.5, 2.5)), mat).with_transform(
                Transform::IDENTITY.with_rotation(Quat::from_rotation_x(FRAC_PI_2)),
            ),
        );
        scene
    };

    let camera = PerspectiveCamera::new(40.0_f32.to_radians(), 1.0, 0.1, 20.0)
        .look_at(Vec3::new(0.0, 0.0, 3.0), Vec3::ZERO);

    let img_default = render_scene(&gpu, &make_scene(None), &camera);
    let img_zero = render_scene(&gpu, &make_scene(Some((0.0, 128.0))), &camera);
    assert_eq!(
        img_default, img_zero,
        "glint_strength == 0.0 must be byte-identical to disabled default"
    );

    let img_glint = render_scene(&gpu, &make_scene(Some((2.5, 48.0))), &camera);
    let luma_off = mean_luma(&img_default);
    let luma_on = mean_luma(&img_glint);
    let max_diff = img_default
        .iter()
        .zip(img_glint.iter())
        .map(|(&a, &b)| (i32::from(a) - i32::from(b)).abs())
        .max()
        .unwrap_or(0);
    assert!(
        luma_on > luma_off + 0.5 && max_diff >= 15,
        "enabled glints must add visible specular sparkles (off={luma_off:.2}, on={luma_on:.2}, max_diff={max_diff})"
    );
}

#[test]
fn hex_tiling_breaks_periodic_texture_repetition() {
    let Some(gpu) = gpu() else { return };

    // Build a high-contrast asymmetric periodic pattern (a bright diagonal bar + dot) so regular
    // tiling repeats identically every cell while hex-tiling rotates/offsets tiles stochastically.
    let size = 64u32;
    let mut rgba = vec![0u8; (size * size * 4) as usize];
    for y in 0..size {
        for x in 0..size {
            let idx = ((y * size + x) * 4) as usize;
            let bar = (x as i32 - y as i32).abs() < 6;
            let dot = x > 42 && x < 54 && y > 10 && y < 22;
            let (r, g, b) = if dot {
                (240, 60, 40)
            } else if bar {
                (230, 220, 180)
            } else {
                (35, 55, 85)
            };
            rgba[idx] = r;
            rgba[idx + 1] = g;
            rgba[idx + 2] = b;
            rgba[idx + 3] = 255;
        }
    }

    let make_scene = |hex_tiling: bool| {
        let mut scene = Scene::new()
            .with_background(0x000000)
            .with_ambient_light(AmbientLight::new(0xffffff, 1.0))
            .with_directional_light(DirectionalLight::new(Vec3::new(0.0, 0.0, 1.0), 0.8))
            .with_environment_intensity(0.0)
            .with_studio_fill_intensity(0.0);
        let tex = Texture2D::from_rgba8(size, size, rgba.clone()).with_wrap(TextureWrap::Repeat);
        let tex_id = scene.add_texture(tex);
        let mat = StandardMaterial::dielectric([1.0, 1.0, 1.0], 0.9)
            .with_albedo_map(tex_id)
            .with_uv_scale(6.0, 6.0)
            .with_hex_tiling(hex_tiling)
            .with_rim(0.0);
        scene.add_mesh(
            Mesh::new(Geometry::Plane(Vec2::new(2.0, 2.0)), mat).with_transform(
                Transform::IDENTITY.with_rotation(Quat::from_rotation_x(FRAC_PI_2)),
            ),
        );
        scene
    };

    let camera =
        OrthographicCamera::new(1.0, 1.0, 0.1, 10.0).look_at(Vec3::new(0.0, 0.0, 5.0), Vec3::ZERO);
    let img_regular = render_scene(&gpu, &make_scene(false), &camera);
    let img_hex = render_scene(&gpu, &make_scene(true), &camera);

    // Measure periodicity at the exact 1-tile shift (`W / 6 = 16` pixels): regular tiling repeats
    // almost identically across adjacent tiles, while hex-tiling breaks the repetition.
    let shift = 16usize;
    let periodic_mad = |img: &[u8]| -> f32 {
        let mut sum = 0.0f32;
        let mut count = 0u32;
        for y in 8..(H as usize - 8) {
            for x in 8..(W as usize - 8 - shift) {
                let a = (y * W as usize + x) * 4;
                let b = (y * W as usize + x + shift) * 4;
                sum += (f32::from(img[a]) - f32::from(img[b])).abs()
                    + (f32::from(img[a + 1]) - f32::from(img[b + 1])).abs()
                    + (f32::from(img[a + 2]) - f32::from(img[b + 2])).abs();
                count += 3;
            }
        }
        sum / count.max(1) as f32
    };

    let mad_regular = periodic_mad(&img_regular);
    let mad_hex = periodic_mad(&img_hex);
    assert!(
        mad_regular < 12.0 && mad_hex > mad_regular + 15.0,
        "hex-tiling must break 1-tile periodic repetition (regular_mad={mad_regular:.2}, hex_mad={mad_hex:.2})"
    );
}
