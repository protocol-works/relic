//! GPU tests of the texture mip bias while TAA upscales ([`TaaConfig::upscale`]): standard,
//! detail-mapped and skinned materials keep the sharpness of the output resolution, views drawn
//! into render targets keep sampling at their own resolution, and the bias goes away with
//! upscaling or post-processing.
//!
//! Skips (passes) when no GPU adapter is available, e.g. on CI runners or in sandboxes.

use relic_core::glam::{Quat, Vec3};
use relic_core::{
    AmbientLight, BoxGeometry, DETAIL_NEUTRAL, DetailMap, DirectionalLight, Mesh,
    PerspectiveCamera, PlaneGeometry, RenderTarget, Scene, Skeleton, SkinnedMesh, StandardMaterial,
    Texture2D, TextureId,
};
use relic_render::{
    GpuContext, OffscreenTarget, PostProcessConfig, Renderer, TaaConfig, TargetFormats,
};

mod taa_support;

use taa_support::*;

fn upscaled() -> PostProcessConfig {
    bare().with_taa(TaaConfig::new().with_upscaling(true))
}

/// Flat white light from the front and nothing else, on black.
fn lit_stage() -> Scene {
    Scene::new()
        .with_background(0x000000)
        .with_ambient_light(AmbientLight::new(0xffffff, 1.0))
        .with_directional_light(DirectionalLight::new(Vec3::new(0.0, 0.0, 1.0), 0.0))
}

/// A black and white checkerboard whose cells, on the surfaces below, come out under three
/// output pixels: a half-resolution frame picks a mip one level blurrier unless biased.
fn checker(scene: &mut Scene) -> TextureId {
    scene.add_texture(Texture2D::checkerboard(256, 64, 0xffffff, 0x000000))
}

fn matte(checker: TextureId) -> StandardMaterial {
    StandardMaterial::from_hex(0xffffff)
        .with_roughness(1.0)
        .with_albedo_map(checker)
}

/// Standard deviation of luma over the central `60 × 60` pixels.
fn contrast(frame: &Frame) -> f32 {
    let (x0, y0) = (
        frame.width / 2 - 30,
        frame.rgb.len() as u32 / frame.width / 2 - 30,
    );
    let lumas: Vec<f32> = (y0..y0 + 60)
        .flat_map(|y| (x0..x0 + 60).map(move |x| (x, y)))
        .map(|(x, y)| frame.luma(x, y))
        .collect();
    let mean = lumas.iter().sum::<f32>() / lumas.len() as f32;
    let var = lumas.iter().map(|l| (l - mean) * (l - mean)).sum::<f32>() / lumas.len() as f32;
    var.sqrt()
}

/// Converged contrast of `scene`, natively and upscaled from half resolution.
fn contrasts(gpu: &GpuContext, scene: &Scene) -> (f32, f32) {
    let cam = camera();
    let (native, _) = Rig::new(gpu, W, H, 1).converge(scene, &cam, taa());
    let mut rig = Rig::new(gpu, W, H, 1);
    rig.composer.set_render_scale(0.5);
    let (up, _) = rig.converge(scene, &cam, upscaled());
    (contrast(&native), contrast(&up))
}

/// A `2 × 2` card facing the camera as a skinned mesh bound to no joints, its UVs repeated
/// `repeat` times.
fn skinned_card(material: StandardMaterial, repeat: f32) -> SkinnedMesh {
    let mut data = PlaneGeometry::new(2.0, 2.0).to_mesh_data();
    let face_camera = Quat::from_rotation_x(std::f32::consts::FRAC_PI_2);
    for v in &mut data.vertices {
        v.pos = (face_camera * Vec3::from(v.pos)).into();
        v.normal = (face_camera * Vec3::from(v.normal)).into();
        v.uv = v.uv.map(|c| c * repeat);
    }
    let count = data.vertices.len();
    SkinnedMesh::new(
        data,
        vec![[0; 4]; count],
        vec![[1.0, 0.0, 0.0, 0.0]; count],
        Skeleton::new(Vec::new(), Vec::new()),
        material,
    )
}

#[test]
fn detail_mapped_and_skinned_textures_are_as_sharp_upscaled_as_natively() {
    let Some(gpu) = gpu() else { return };

    // A uniform detail map draws through the detail shader variant. Built this way it darkens
    // the albedo uniformly (to about a third) rather than leaving it unchanged, which the
    // native-to-upscaled comparison does not depend on.
    let mut detailed = lit_stage();
    let map = checker(&mut detailed);
    let n = DETAIL_NEUTRAL;
    let neutral = detailed.add_texture(Texture2D::from_rgba8(1, 1, vec![n, n, n, 255]));
    detailed.add_mesh(Mesh::new(
        BoxGeometry::new(2.2, 2.2, 0.05),
        matte(map)
            .with_uv_scale(0.55, 0.55)
            .with_detail_map(DetailMap::new(neutral)),
    ));

    let mut skinned = lit_stage();
    let map = checker(&mut skinned);
    skinned.add_skinned_mesh(skinned_card(matte(map), 0.5));

    for (what, scene) in [("detail-mapped", detailed), ("skinned", skinned)] {
        let (native, up) = contrasts(&gpu, &scene);
        eprintln!("{what} checker contrast: native {native:.4}, upscaled {up:.4}");
        assert!(
            native > 0.05,
            "{what}: the checker shows natively ({native})"
        );
        assert!(
            up > 0.85 * native,
            "{what}: upscaled {up} blurrier than native {native}"
        );
    }
}

#[test]
fn a_render_target_view_samples_textures_at_its_own_resolution() {
    let Some(gpu) = gpu() else { return };
    // A checker wall far off, filmed by a small render target whose screen fills the main
    // view: the screen is magnified, so the main view reads the target's top mip either way,
    // and what it shows is what the target's own view sampled.
    let mut scene = lit_stage();
    let map = checker(&mut scene);
    let far = Vec3::new(0.0, 40.0, 0.0);
    scene.add_mesh(
        Mesh::new(
            BoxGeometry::new(2.2, 2.2, 0.05),
            matte(map).with_uv_scale(0.55, 0.55),
        )
        .with_position(far),
    );
    let filming = PerspectiveCamera::new(0.7, 1.0, 0.1, 30.0)
        .look_at(far + Vec3::new(0.0, 0.0, 4.0), far)
        .into_camera();
    let target = scene.add_render_target(RenderTarget::new(48, 48, filming));
    scene.add_mesh(Mesh::new(
        BoxGeometry::new(2.6, 2.6, 0.05),
        StandardMaterial::emissive([1.0, 1.0, 1.0], 1.0)
            .with_rim(0.0)
            .with_emissive_map(target.texture()),
    ));
    let (native, up) = contrasts(&gpu, &scene);
    eprintln!("render target contrast: native {native:.4}, upscaled {up:.4}");
    assert!(native > 0.02, "the screen shows the checker ({native})");
    assert!(
        (up - native).abs() < 0.15 * native,
        "the target's view changed with the main view's scale: {up} vs {native}"
    );
}

#[test]
fn the_bias_ends_with_upscaling_or_post_processing() {
    let Some(gpu) = gpu() else { return };
    let mut scene = lit_stage();
    let map = checker(&mut scene);
    scene.add_mesh(Mesh::new(
        BoxGeometry::new(2.2, 2.2, 0.05),
        matte(map).with_uv_scale(0.55, 0.55),
    ));
    let cam = camera();

    // Upscaled first, then the same composer without upscaling: TAA as if never upscaled.
    let mut rig = Rig::new(&gpu, W, H, 1);
    rig.composer.set_render_scale(0.5);
    rig.converge(&scene, &cam, upscaled());
    assert!(rig.composer.texture_lod_bias() < 0.0);
    let (after, _) = rig.converge(&scene, &cam, taa());
    let (fresh, _) = Rig::new(&gpu, W, H, 1).converge(&scene, &cam, taa());
    assert_eq!(rig.composer.texture_lod_bias(), 0.0);
    assert_eq!(after.max_error(&fresh), 0.0, "upscaling turned off");

    // Then the same renderer without post-processing: the plain frame, unbiased.
    let target = OffscreenTarget::new(&gpu.device, W, H, TargetFormats::default());
    rig.converge(&scene, &cam, upscaled());
    rig.renderer
        .render(&gpu.device, &gpu.queue, &scene, &cam, &target);
    let after = target.read_rgba(&gpu.device, &gpu.queue).expect("readback");
    Renderer::new(&gpu.device, TargetFormats::default()).render(
        &gpu.device,
        &gpu.queue,
        &scene,
        &cam,
        &target,
    );
    let fresh = target.read_rgba(&gpu.device, &gpu.queue).expect("readback");
    assert!(after == fresh, "post-processing turned off");
}
