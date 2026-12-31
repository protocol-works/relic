//! GPU regression tests for Wave 39C AAA Character Shading:
//! - Physically-based Marschner / Chiang 2016 dual-specular (`R / TT / TRT`) hair shading
//!   (`MarschnerHairParams`, cuticle tilt highlight shift, eumelanin/pheomelanin TRT chroma,
//!   and forward-scattered TT backlit halo).
//! - Physically-based Snell-refracted cornea/iris eye shading (`EyeParams`, anterior-chamber
//!   recessed iris parallax, pupil dilation, and concave iris bowl caustic illumination).
//! - Zero leak / bit-identical parity on standard and physical non-character materials.

use std::f32::consts::FRAC_PI_2;

use relic_core::glam::{EulerRot, Quat, Vec3};
use relic_core::{
    AmbientLight, Camera, DirectionalLight, EyeParams, MarschnerHairParams, Mesh,
    PerspectiveCamera, PhysicalMaterial, Scene, SphereGeometry, StandardMaterial, Transform,
};
use relic_render::{GpuContext, OffscreenTarget, Renderer, TargetFormats};

fn gpu() -> Option<GpuContext> {
    match GpuContext::headless() {
        Ok(gpu) => Some(gpu),
        Err(e) => {
            eprintln!("skipping GPU test: {e}");
            None
        }
    }
}

fn render_rgba(
    gpu: &GpuContext,
    renderer: &mut Renderer,
    target: &OffscreenTarget,
    scene: &Scene,
    camera: &Camera,
) -> Vec<u8> {
    renderer.render(&gpu.device, &gpu.queue, scene, camera, target);
    target
        .read_rgba(&gpu.device, &gpu.queue)
        .expect("read character shading test framebuffer")
}

#[test]
fn marschner_hair_cuticle_tilt_separates_highlights_and_pheomelanin_tints_trt_and_tt() {
    let Some(gpu) = gpu() else { return };
    let (w, h) = (180, 180);
    let target = OffscreenTarget::new(&gpu.device, w, h, TargetFormats::default());
    let mut renderer = Renderer::new(&gpu.device, target.formats());
    let camera: Camera = PerspectiveCamera::new(0.62, target.aspect(), 0.1, 40.0)
        .look_at(Vec3::new(0.0, 0.0, 3.8), Vec3::ZERO)
        .into();

    // Vertical strand tangent (`FRAC_PI_2` on UV sphere) so cuticle tilt shifts longitudinal
    // specular bands vertically across the sphere.
    let make_scene = |hair: MarschnerHairParams, light_dir: Vec3| -> Scene {
        let mut scene = Scene::new()
            .with_background(0x020204)
            .with_ambient_light(AmbientLight::new(0xffffff, 0.06))
            .with_directional_light(DirectionalLight::new(light_dir, 1.8));
        scene.studio_fill_intensity = 0.0;
        let mat = PhysicalMaterial::dielectric_hex(0xffffff, 0.22)
            .with_anisotropy(1.0, FRAC_PI_2)
            .with_rim(0.0)
            .with_marschner_hair(hair);
        scene.add_mesh(Mesh::new(SphereGeometry::new(1.12, 56), mat));
        scene
    };

    let pos_tilt = MarschnerHairParams::obsidian()
        .with_roughness(0.16)
        .with_cuticle_tilt(0.12);
    let neg_tilt = MarschnerHairParams::obsidian()
        .with_roughness(0.16)
        .with_cuticle_tilt(-0.12);
    let front_key = Vec3::new(0.12, 0.65, 0.75);

    let rgba_pos = render_rgba(
        &gpu,
        &mut renderer,
        &target,
        &make_scene(pos_tilt, front_key),
        &camera,
    );
    let rgba_neg = render_rgba(
        &gpu,
        &mut renderer,
        &target,
        &make_scene(neg_tilt, front_key),
        &camera,
    );

    let highlight_y_centroid = |rgba: &[u8]| -> f64 {
        let mut wy = 0.0_f64;
        let mut wsum = 0.0_f64;
        for y in 20..(h - 20) {
            for x in 30..(w - 30) {
                let idx = ((y * w + x) * 4) as usize;
                let lum = 0.2126 * rgba[idx] as f64
                    + 0.7152 * rgba[idx + 1] as f64
                    + 0.0722 * rgba[idx + 2] as f64;
                if lum > 45.0 {
                    let excess = lum - 45.0;
                    wy += y as f64 * excess;
                    wsum += excess;
                }
            }
        }
        wy / wsum.max(1.0)
    };

    let y_pos = highlight_y_centroid(&rgba_pos);
    let y_neg = highlight_y_centroid(&rgba_neg);
    assert!(
        (y_pos - y_neg).abs() > 6.0,
        "expected Marschner cuticle_tilt to shift longitudinal R specular band vertically: y_pos={y_pos:.2} y_neg={y_neg:.2}"
    );

    // Pheomelanin-rich Auburn hair adds warm copper-red TRT + dual-scattering energy (`R - B`)
    // compared to high-eumelanin Obsidian hair under identical front lighting.
    let rgba_auburn = render_rgba(
        &gpu,
        &mut renderer,
        &target,
        &make_scene(MarschnerHairParams::auburn(), front_key),
        &camera,
    );
    let warm_excess = |rgba: &[u8]| -> i64 {
        let mut sum = 0_i64;
        for y in 25..(h - 25) {
            for x in 25..(w - 25) {
                let idx = ((y * w + x) * 4) as usize;
                sum += rgba[idx] as i64 - rgba[idx + 2] as i64;
            }
        }
        sum
    };
    let warm_obsidian = warm_excess(&rgba_pos);
    let warm_auburn = warm_excess(&rgba_auburn);
    assert!(
        warm_auburn > warm_obsidian + 120_000,
        "expected Auburn pheomelanin TRT + multi-scatter to produce strong warm copper chroma: obsidian={warm_obsidian} auburn={warm_auburn}"
    );

    // Backlighting (`z < 0`, shining through hair toward camera) ignites the forward-scattered TT
    // halo strongly on low-melanin Silver-Blonde vs high-absorption Obsidian.
    let back_rim = Vec3::new(0.0, 0.25, -0.96);
    let rgba_back_blonde = render_rgba(
        &gpu,
        &mut renderer,
        &target,
        &make_scene(MarschnerHairParams::silver_blonde(), back_rim),
        &camera,
    );
    let rgba_back_obsidian = render_rgba(
        &gpu,
        &mut renderer,
        &target,
        &make_scene(MarschnerHairParams::obsidian(), back_rim),
        &camera,
    );
    let total_luma = |rgba: &[u8]| -> f64 {
        rgba.as_chunks::<4>()
            .0
            .iter()
            .map(|px| 0.2126 * px[0] as f64 + 0.7152 * px[1] as f64 + 0.0722 * px[2] as f64)
            .sum()
    };
    assert!(
        total_luma(&rgba_back_blonde) > total_luma(&rgba_back_obsidian) * 2.4,
        "expected backlit TT forward scattering on silver_blonde to strongly outshine obsidian"
    );
}

#[test]
fn eye_snell_cornea_refraction_shifts_oblique_pupil_and_dilation_scales_aperture() {
    let Some(gpu) = gpu() else { return };
    let (w, h) = (200, 200);
    let target = OffscreenTarget::new(&gpu.device, w, h, TargetFormats::default());
    let mut renderer = Renderer::new(&gpu.device, target.formats());
    let camera: Camera = PerspectiveCamera::new(0.55, target.aspect(), 0.1, 40.0)
        .look_at(Vec3::new(0.0, 0.0, 3.6), Vec3::ZERO)
        .into();

    let build_eye_scene = |eye: EyeParams, yaw: f32| -> Scene {
        let mut scene = Scene::new()
            .with_background(0x050608)
            .with_ambient_light(AmbientLight::new(0xffffff, 0.55))
            .with_directional_light(DirectionalLight::new(Vec3::new(0.35, 0.55, 0.75), 1.4));
        scene.studio_fill_intensity = 0.0;
        // Disable specular clearcoat wetness in the pupil-centroid measurement so corneal
        // catchlights never mask dark pupil pixels.
        let mat = PhysicalMaterial::default()
            .with_rim(0.0)
            .with_eye(eye.with_wetness(0.0));
        scene.add_mesh(
            Mesh::new(SphereGeometry::new(1.05, 64), mat).with_transform(
                Transform::IDENTITY.with_rotation(Quat::from_euler(EulerRot::YXZ, yaw, 0.0, 0.0)),
            ),
        );
        scene
    };

    // 1. Oblique eye (`yaw = +40°` toward `+X`): increasing `iris_depth` with `cornea_ior = 1.376`
    // recesses the pupil along the eye's `-Z` optical axis, shifting its screen X centroid left
    // (`-X`) relative to a flat `iris_depth = 0.0` surface!
    let oblique_yaw = 0.70_f32;
    let flat_eye = EyeParams::emerald()
        .with_pupil_radius(0.24)
        .with_iris_radius(0.50)
        .with_iris_depth(0.0)
        .with_cornea_ior(1.376);
    let deep_refracted_eye = flat_eye.with_iris_depth(0.26).with_cornea_ior(1.376);
    let deep_unrefracted_eye = flat_eye.with_iris_depth(0.26).with_cornea_ior(1.0);

    let rgba_flat = render_rgba(
        &gpu,
        &mut renderer,
        &target,
        &build_eye_scene(flat_eye, oblique_yaw),
        &camera,
    );
    let rgba_refr = render_rgba(
        &gpu,
        &mut renderer,
        &target,
        &build_eye_scene(deep_refracted_eye, oblique_yaw),
        &camera,
    );
    let rgba_no_ior = render_rgba(
        &gpu,
        &mut renderer,
        &target,
        &build_eye_scene(deep_unrefracted_eye, oblique_yaw),
        &camera,
    );

    // Locate dark pupil pixels inside the lit eyeball silhouette (`radius < 90 px` around center).
    let pupil_stats = |rgba: &[u8]| -> (f64, usize) {
        let cx = w as f64 * 0.5;
        let cy = h as f64 * 0.5;
        let mut sum_x = 0.0_f64;
        let mut count = 0_usize;
        for y in 0..h {
            for x in 0..w {
                let dx = x as f64 - cx;
                let dy = y as f64 - cy;
                if dx * dx + dy * dy > 90.0 * 90.0 {
                    continue;
                }
                let idx = ((y * w + x) * 4) as usize;
                let lum = 0.2126 * rgba[idx] as f64
                    + 0.7152 * rgba[idx + 1] as f64
                    + 0.0722 * rgba[idx + 2] as f64;
                if lum < 26.0 {
                    sum_x += x as f64;
                    count += 1;
                }
            }
        }
        (sum_x / count.max(1) as f64, count)
    };

    let (x_flat, n_flat) = pupil_stats(&rgba_flat);
    let (x_refr, n_refr) = pupil_stats(&rgba_refr);
    let (x_no_ior, n_no_ior) = pupil_stats(&rgba_no_ior);
    assert!(
        n_flat > 40 && n_refr > 40 && n_no_ior > 40,
        "expected visible dark pupil in all oblique views: n_flat={n_flat}, n_refr={n_refr}, n_no_ior={n_no_ior}"
    );
    assert!(
        (x_flat - x_refr).abs() > 3.5,
        "expected anterior-chamber iris_depth parallax to shift pupil centroid: x_flat={x_flat:.2} x_refr={x_refr:.2}"
    );
    assert!(
        (x_refr - x_no_ior).abs() > 2.0,
        "expected Snell corneal refraction (IOR 1.376 vs 1.0) to bend apparent pupil position: x_refr={x_refr:.2} x_no_ior={x_no_ior:.2}"
    );

    // 2. Frontal pupil dilation (`0.12` constricted vs `0.42` dilated).
    let rgba_constricted = render_rgba(
        &gpu,
        &mut renderer,
        &target,
        &build_eye_scene(EyeParams::amber().with_pupil_radius(0.12), 0.0),
        &camera,
    );
    let rgba_dilated = render_rgba(
        &gpu,
        &mut renderer,
        &target,
        &build_eye_scene(EyeParams::amber().with_pupil_radius(0.42), 0.0),
        &camera,
    );
    let (_, count_small) = pupil_stats(&rgba_constricted);
    let (_, count_large) = pupil_stats(&rgba_dilated);
    assert!(
        count_large > count_small * 4,
        "expected dilated pupil (0.42) to cover >4x area of constricted pupil (0.12): small={count_small} large={count_large}"
    );
}

#[test]
fn non_character_materials_stay_bit_identical_alongside_hair_and_eye_draws() {
    let Some(gpu) = gpu() else { return };
    let (w, h) = (128, 128);
    let target = OffscreenTarget::new(&gpu.device, w, h, TargetFormats::default());
    let mut renderer = Renderer::new(&gpu.device, target.formats());
    let camera: Camera = PerspectiveCamera::new(0.6, target.aspect(), 0.1, 40.0)
        .look_at(Vec3::new(0.0, 0.0, 4.0), Vec3::ZERO)
        .into();

    let make_base = || {
        let mut s = Scene::new()
            .with_background(0x040406)
            .with_ambient_light(AmbientLight::new(0xffffff, 0.25))
            .with_directional_light(DirectionalLight::new(Vec3::new(0.3, 0.7, 0.6), 1.4));
        s.add_mesh(Mesh::new(
            SphereGeometry::new(1.0, 40),
            StandardMaterial::clearcoat_paint(0xb82436, 0.30, 0.06),
        ));
        s
    };

    let solo = render_rgba(&gpu, &mut renderer, &target, &make_base(), &camera);

    let mut mixed = make_base();
    mixed.add_mesh(
        Mesh::new(
            SphereGeometry::new(0.4, 24),
            PhysicalMaterial::default().with_marschner_hair(MarschnerHairParams::auburn()),
        )
        .with_xyz(14.0, 0.0, 0.0),
    );
    mixed.add_mesh(
        Mesh::new(
            SphereGeometry::new(0.4, 24),
            PhysicalMaterial::default().with_eye(EyeParams::sapphire()),
        )
        .with_xyz(-14.0, 0.0, 0.0),
    );
    let with_character = render_rgba(&gpu, &mut renderer, &target, &mixed, &camera);

    assert_eq!(
        solo, with_character,
        "pipeline-specialized hair/eye draws must leave non-character materials bit-identical"
    );
}
