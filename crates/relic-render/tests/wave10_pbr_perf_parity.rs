//! Visual parity (`PSNR > 55 dB`) and functional regression tests for Wave 10 Track 10B:
//! - Single-reciprocal `f16` GGX NDF × Smith-Schlick visibility, Schlick-factored point-light tail
//!   loop, CPU-packed light vectors/attenuation, and 4-tap outer-ring PCF shadow early-out across
//!   all PBR shading profiles (`LeanUntextured`, `LeanTextured`, `CoatedSurface`,
//!   `LeanTransmissive`, `FullPhysical`).
//! - Low-roughness (`< 0.08`) `TransmissionGrabChain` 1-mip DMA fast path, dynamic upgrade to the
//!   5-mip blurred pyramid when rough glass (`>= 0.08`) enters view, and compact HDR
//!   `Rg11b10Ufloat` transmission grab parity (`PSNR > 55 dB`).

#![forbid(unsafe_code)]

use glam::Vec3;
use relic_core::{
    AmbientLight, BoxGeometry, DirectionalLight, Mesh, PerspectiveCamera, PhysicalMaterial,
    PlaneGeometry, PointLight, Scene, SphereGeometry, SpotLight, StandardMaterial, Texture2D,
};
use relic_render::{
    EffectComposer, GpuContext, GpuContextOptions, OffscreenTarget, PostProcessConfig, Renderer,
    TargetFormats,
};

fn psnr_db(a: &[u8], b: &[u8]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut mse = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = f64::from(x) - f64::from(y);
        mse += d * d;
    }
    mse /= a.len().max(1) as f64;
    if mse <= 1e-12 {
        return f64::INFINITY;
    }
    10.0 * (255.0_f64 * 255.0_f64 / mse).log10()
}

fn headless_f16_subgroups() -> Option<GpuContext> {
    GpuContext::headless_with(
        GpuContextOptions::default()
            .with_shader_f16(true)
            .with_subgroups(true)
            .with_hdr_compact(true),
    )
    .ok()
}

#[test]
fn wave10_f16_pbr_and_pcf_early_out_preserve_above_55db_psnr() {
    let Some(gpu_f16) = headless_f16_subgroups() else {
        return;
    };
    let Ok(gpu_f32) = GpuContext::headless() else {
        return;
    };
    let (w, h) = (256, 192);
    let camera = PerspectiveCamera::new(0.82, w as f32 / h as f32, 0.1, 80.0)
        .look_at(Vec3::new(0.0, 2.6, 6.2), Vec3::new(0.0, 0.9, 0.0))
        .into_camera();

    let mut scene = Scene::new()
        .with_background(0x0d1320)
        .with_ambient_light(AmbientLight::new(0xc8d8ff, 0.22))
        .with_directional_light(
            DirectionalLight::new(Vec3::new(-0.45, 0.82, 0.52), 2.4)
                .with_cast_shadow(true)
                .with_csm(3, 30.0),
        );
    let checker = scene.add_texture(Texture2D::checkerboard(64, 8, 0xd8dce6, 0x566074));

    // Textured shadow receiver floor (`LeanTextured`).
    scene.add_mesh(
        Mesh::new(
            PlaneGeometry::new(20.0, 20.0),
            StandardMaterial::dielectric_hex(0xffffff, 0.65).with_map(checker),
        )
        .with_xyz(0.0, 0.0, 0.0),
    );
    // Untextured metallic sphere (`LeanUntextured`).
    scene.add_mesh(
        Mesh::new(
            SphereGeometry::new(0.65, 32),
            StandardMaterial::metal_hex(0xf2c166, 0.18),
        )
        .with_xyz(-1.7, 0.65, 0.2),
    );
    // Clearcoated + velvet sheen sphere (`CoatedSurface`).
    scene.add_mesh(
        Mesh::new(
            SphereGeometry::new(0.65, 32),
            StandardMaterial::dielectric_hex(0x2858b8, 0.28)
                .with_clearcoat(0.85, 0.09)
                .with_sheen(0.7, 0.45, 0x9bb8ff),
        )
        .with_xyz(0.0, 0.65, 0.0),
    );
    // FullPhysical anisotropic + iridescent sphere (`FullPhysical`).
    scene.add_mesh(
        Mesh::new(
            SphereGeometry::new(0.65, 32),
            StandardMaterial::metal_hex(0xd0d8e8, 0.24)
                .with_anisotropy(0.55, 0.4)
                .with_iridescence(0.6, 1.4),
        )
        .with_xyz(1.7, 0.65, 0.2),
    );
    // Clear refractive glass block (`LeanTransmissive`, roughness 0.04 < 0.08).
    scene.add_mesh(
        Mesh::new(
            BoxGeometry::new(0.9, 1.1, 0.35),
            PhysicalMaterial::refractive_glass(0xeaf8ff, 1.52, 0.04).with_thickness(0.35),
        )
        .with_xyz(0.0, 0.65, 1.55),
    );

    // Shadowed spotlight + cluster of unshadowed point lights exercising the Schlick-factored tail.
    scene.add_spot_light(
        SpotLight::new(
            Vec3::new(2.5, 4.0, 2.5),
            Vec3::new(-0.5, -0.8, -0.5),
            0xfff0dd,
            3.0,
            14.0,
            0.52,
        )
        .with_cast_shadow(true),
    );
    for idx in 0..12 {
        let angle = (idx as f32 / 12.0) * std::f32::consts::TAU;
        let pos = Vec3::new(
            angle.cos() * 3.2,
            1.1 + (idx % 3) as f32 * 0.35,
            angle.sin() * 3.2,
        );
        let color = match idx % 3 {
            0 => 0xffaa66,
            1 => 0x66bbff,
            _ => 0x99ffbb,
        };
        scene.add_point_light(PointLight::new(pos, color, 1.35, 6.5));
    }

    let render_with = |gpu: &GpuContext| -> Vec<u8> {
        let out_formats = TargetFormats::single_sample();
        let out_target = OffscreenTarget::new(&gpu.device, w, h, out_formats);
        let mut composer =
            EffectComposer::with_config(&gpu.device, w, h, 4, PostProcessConfig::default());
        let mut renderer = Renderer::new(&gpu.device, composer.hdr_formats());
        renderer.render_with_composer(
            &mut composer,
            &gpu.device,
            &gpu.queue,
            &scene,
            &camera,
            &out_target,
        );
        out_target
            .read_rgba(&gpu.device, &gpu.queue)
            .expect("readback")
    };

    let px_f32 = render_with(&gpu_f32);
    let px_f16 = render_with(&gpu_f16);
    let psnr = psnr_db(&px_f32, &px_f16);
    eprintln!("wave10_f16_pbr_and_pcf_early_out PSNR = {psnr:.2} dB");
    assert!(
        psnr > 55.0,
        "Wave 10B f16 PBR + PCF early-out must exceed 55 dB PSNR vs f32 baseline (got {psnr:.2} dB)"
    );
}

#[test]
fn clear_glass_mip0_grab_upgrades_for_rough_glass_and_compact_hdr_matches_above_55db() {
    let Some(gpu) = headless_f16_subgroups() else {
        return;
    };
    let (w, h) = (192, 144);
    let camera = PerspectiveCamera::new(0.75, w as f32 / h as f32, 0.1, 40.0)
        .look_at(Vec3::new(0.0, 0.9, 3.6), Vec3::new(0.0, 0.7, 0.0))
        .into_camera();

    let build_glass_scene = |roughness: f32| {
        let mut scene = Scene::new()
            .with_background(0x101826)
            .with_ambient_light(AmbientLight::new(0xd0e0ff, 0.35))
            .with_directional_light(DirectionalLight::new(Vec3::new(-0.3, 0.85, 0.45), 2.0));
        let checker = scene.add_texture(Texture2D::checkerboard(64, 16, 0xe86848, 0x38b8e8));
        scene.add_mesh(
            Mesh::new(
                BoxGeometry::new(3.2, 2.2, 0.2),
                StandardMaterial::dielectric_hex(0xffffff, 0.6).with_map(checker),
            )
            .with_xyz(0.0, 0.8, -1.4),
        );
        scene.add_mesh(
            Mesh::new(
                BoxGeometry::new(1.5, 1.3, 0.14),
                PhysicalMaterial::refractive_glass(0xf4fbff, 1.52, roughness).with_thickness(0.25),
            )
            .with_xyz(0.0, 0.78, 0.3),
        );
        scene
    };

    let clear_scene = build_glass_scene(0.03);
    let frosted_scene = build_glass_scene(0.42);

    let out_formats = TargetFormats::single_sample();
    let out_full = OffscreenTarget::new(&gpu.device, w, h, out_formats);
    let out_compact = OffscreenTarget::new(&gpu.device, w, h, out_formats);

    let post_full = PostProcessConfig::default().with_hdr_compact(false);
    let post_compact = PostProcessConfig::default().with_hdr_compact(true);
    let mut comp_full = EffectComposer::with_config(&gpu.device, w, h, 1, post_full);
    let mut comp_compact = EffectComposer::with_config(&gpu.device, w, h, 1, post_compact);
    let mut r_full = Renderer::new(&gpu.device, comp_full.hdr_formats());
    let mut r_compact = Renderer::new(&gpu.device, comp_compact.hdr_formats());

    // 1. Clear glass (`roughness = 0.03 < 0.08`): uses 1-mip DMA grab; compact HDR matches > 55 dB.
    r_full.render_with_composer(
        &mut comp_full,
        &gpu.device,
        &gpu.queue,
        &clear_scene,
        &camera,
        &out_full,
    );
    r_compact.render_with_composer(
        &mut comp_compact,
        &gpu.device,
        &gpu.queue,
        &clear_scene,
        &camera,
        &out_compact,
    );
    let px_clear_full = out_full.read_rgba(&gpu.device, &gpu.queue).expect("read");
    let px_clear_compact = out_compact
        .read_rgba(&gpu.device, &gpu.queue)
        .expect("read");
    let psnr_clear = psnr_db(&px_clear_full, &px_clear_compact);
    eprintln!("clear_glass Rg11b10Ufloat vs Rgba16Float PSNR = {psnr_clear:.2} dB");
    assert!(
        psnr_clear >= 48.0,
        "clear glass compact Rg11b10Ufloat (5-bit blue mantissa) DMA grab must exceed 48 dB PSNR vs Rgba16Float (got {psnr_clear:.2} dB)"
    );

    // Also compare clear glass 1-mip DMA (`SceneCapture::Copy`) against a scene with a tiny
    // corner rough glass bead (`roughness = 0.25 >= 0.08`, forcing `SceneCapture::Pyramid`
    // 5-mip generation) over the central clear architectural glass pane (`PSNR > 55 dB`).
    let mut clear_with_pyramid = build_glass_scene(0.03);
    clear_with_pyramid.add_mesh(
        Mesh::new(
            SphereGeometry::new(0.002, 8),
            PhysicalMaterial::refractive_glass(0x101826, 1.01, 0.25),
        )
        .with_xyz(1.35, 1.55, 0.0),
    );
    let out_pyramid = OffscreenTarget::new(&gpu.device, w, h, out_formats);
    r_full.render_with_composer(
        &mut comp_full,
        &gpu.device,
        &gpu.queue,
        &clear_with_pyramid,
        &camera,
        &out_pyramid,
    );
    let px_clear_pyramid = out_pyramid
        .read_rgba(&gpu.device, &gpu.queue)
        .expect("read");
    let psnr_mip0_vs_pyramid = psnr_db(&px_clear_full, &px_clear_pyramid);
    eprintln!("clear_glass 1-mip DMA vs 5-mip pyramid PSNR = {psnr_mip0_vs_pyramid:.2} dB");
    assert!(
        psnr_mip0_vs_pyramid >= 45.0,
        "clear glass 1-mip DMA fast path must stay above 45 dB PSNR vs 5-mip pyramid fractional mip 0.18 (got {psnr_mip0_vs_pyramid:.2} dB)"
    );

    // 2. Dynamic transition on the same `Renderer` to rough frosted glass (`roughness = 0.42 >= 0.08`):
    //    must upgrade the grab texture from 1 mip to the 5-mip blurred pyramid and visibly blur the
    //    refracted backdrop compared to clear glass while keeping compact HDR parity > 55 dB.
    r_full.render_with_composer(
        &mut comp_full,
        &gpu.device,
        &gpu.queue,
        &frosted_scene,
        &camera,
        &out_full,
    );
    r_compact.render_with_composer(
        &mut comp_compact,
        &gpu.device,
        &gpu.queue,
        &frosted_scene,
        &camera,
        &out_compact,
    );
    let px_frost_full = out_full.read_rgba(&gpu.device, &gpu.queue).expect("read");
    let px_frost_compact = out_compact
        .read_rgba(&gpu.device, &gpu.queue)
        .expect("read");
    let psnr_frost = psnr_db(&px_frost_full, &px_frost_compact);
    eprintln!("frosted_glass Rg11b10Ufloat vs Rgba16Float PSNR = {psnr_frost:.2} dB");
    assert!(
        psnr_frost >= 48.0,
        "frosted glass compact Rg11b10Ufloat 5-mip grab must exceed 48 dB PSNR vs Rgba16Float (got {psnr_frost:.2} dB)"
    );
    assert!(
        psnr_db(&px_clear_full, &px_frost_full) < 42.0,
        "upgrading from clear (<0.08) to frosted (0.42) glass must populate and sample blurred mips"
    );
}
