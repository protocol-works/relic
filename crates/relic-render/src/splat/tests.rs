use glam::{Mat3, Mat4, Quat, Vec2, Vec3};
use relic_core::math::hash;
use relic_core::{
    Camera, GaussianSplat, GaussianSplatCloud, OrthographicCamera, PerspectiveCamera,
};

use super::*;
use crate::{GpuContext, OffscreenTarget, PointInstance, PointsPass};

mod cutoff;

const SIZE: (u32, u32) = (256, 192);
const VIEWPORT: Vec2 = Vec2::new(256.0, 192.0);

fn camera_at(eye: Vec3) -> PerspectiveCamera {
    PerspectiveCamera::new(0.8, VIEWPORT.x / VIEWPORT.y, 0.1, 50.0).look_at(eye, Vec3::ZERO)
}

fn footprint(camera: &Camera, model: Mat4, splat: &GaussianSplat) -> SplatFootprint {
    SplatFootprint::project(
        &(camera.view_matrix() * model),
        &camera.proj_matrix(),
        VIEWPORT,
        splat.position,
        splat.covariance(),
    )
    .unwrap()
}

/// Prepares and draws `meshes` over a transparent target and reads the result back.
fn render(
    gpu: &GpuContext,
    pass: &SplatPass,
    target: &OffscreenTarget,
    meshes: &mut [&mut SplatMesh],
    camera: &Camera,
) -> Vec<u8> {
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    for mesh in meshes.iter_mut() {
        pass.prepare(&gpu.queue, &mut encoder, mesh, camera, VIEWPORT.to_array());
    }
    {
        let mut frame = target.begin(&mut encoder, wgpu::Color::TRANSPARENT);
        for mesh in meshes.iter() {
            pass.draw(&mut frame, mesh);
        }
    }
    gpu.queue.submit([encoder.finish()]);
    target.read_rgba(&gpu.device, &gpu.queue).unwrap()
}

fn pixel(rgba: &[u8], x: u32, y: u32) -> [u8; 4] {
    let at = (y * SIZE.0 + x) as usize * 4;
    [rgba[at], rgba[at + 1], rgba[at + 2], rgba[at + 3]]
}

/// Centroid and principal one-sigma half-axes (long, then short) of the alpha channel.
fn alpha_moments(rgba: &[u8]) -> (Vec2, Vec2, Vec2) {
    let weights = || {
        rgba.as_chunks::<4>().0.iter().zip(0u32..).map(|(px, i)| {
            let at = Vec2::new((i % SIZE.0) as f32 + 0.5, (i / SIZE.0) as f32 + 0.5);
            (at, f32::from(px[3]))
        })
    };
    let total: f32 = weights().map(|(_, w)| w).sum();
    let mean = weights().map(|(at, w)| at * w).sum::<Vec2>() / total;
    let (mut xx, mut xy, mut yy) = (0.0, 0.0, 0.0);
    for (at, w) in weights() {
        let d = at - mean;
        xx += d.x * d.x * w;
        xy += d.x * d.y * w;
        yy += d.y * d.y * w;
    }
    let (a, b, c) = (xx / total, xy / total, yy / total);
    let mid = 0.5 * (a + c);
    let radius = Vec2::new(0.5 * (a - c), b).length();
    let axis = Vec2::new(b, mid + radius - a)
        .try_normalize()
        .unwrap_or(Vec2::X);
    (
        mean,
        axis * (mid + radius).sqrt(),
        axis.perp() * (mid - radius).max(0.0).sqrt(),
    )
}

/// Asserts the rendered alpha is the Gaussian `expected` describes. A quad cut off at three
/// sigma loses about 5% of the variance, so lengths are compared with a matching allowance.
fn assert_matches_footprint(rgba: &[u8], expected: &SplatFootprint) {
    let (center, major, minor) = alpha_moments(rgba);
    assert!(
        center.distance(expected.center) < 0.6,
        "center {center} vs {}",
        expected.center
    );
    for (seen, want) in [(major, expected.major), (minor, expected.minor)] {
        let ratio = seen.length() / want.length();
        assert!(
            (0.93..1.02).contains(&ratio),
            "axis {seen} vs {want} ({ratio})"
        );
    }
    let alignment = major.normalize().dot(expected.major.normalize()).abs();
    assert!(alignment > 0.995, "long axis {major} vs {}", expected.major);
}

fn random_cloud(count: i32) -> GaussianSplatCloud {
    GaussianSplatCloud::from_splats(
        (0..count)
            .map(|i| {
                let unit = |channel| hash(i, channel) * 2.0 - 1.0;
                let position = Vec3::new(unit(1), unit(2) * 0.6, unit(3)) * 1.4;
                let scale = Vec3::new(0.02 + 0.08 * hash(i, 4), 0.02, 0.01 + 0.04 * hash(i, 5));
                let rotation =
                    Quat::from_euler(glam::EulerRot::XYZ, unit(6) * 3.0, unit(7) * 3.0, unit(8));
                GaussianSplat::new(position, scale, rotation)
                    .with_color([hash(i, 9), hash(i, 10), hash(i, 11)])
                    .with_opacity(0.3 + 0.6 * hash(i, 12))
            })
            .collect(),
    )
}

// ---------------------------------------------------------------------------------------------
// CPU: projection and packing
// ---------------------------------------------------------------------------------------------

#[test]
fn footprint_of_a_sphere_on_the_view_axis_is_a_circle_of_the_projected_radius() {
    let camera = camera_at(Vec3::new(0.0, 0.0, 4.0));
    let splat = GaussianSplat::new(Vec3::ZERO, Vec3::splat(0.25), Quat::IDENTITY);
    let seen = footprint(&camera, Mat4::IDENTITY, &splat);

    let focal = 0.5 * VIEWPORT.y / 0.4f32.tan();
    let sigma = (0.25 * focal / 4.0).hypot(LOW_PASS.sqrt());
    assert!(seen.center.abs_diff_eq(VIEWPORT * 0.5, 1e-3));
    assert!(
        (seen.major.length() - sigma).abs() < 1e-3,
        "{seen:?} vs {sigma}"
    );
    assert!((seen.minor.length() - sigma).abs() < 1e-3);
    assert!(seen.major.dot(seen.minor).abs() < 1e-3);

    // Twice as far away is half the size (before the sub-pixel blur).
    let far = footprint(&camera_at(Vec3::new(0.0, 0.0, 8.0)), Mat4::IDENTITY, &splat);
    let unblurred = |f: &SplatFootprint| (f.major.length_squared() - LOW_PASS).sqrt();
    assert!((unblurred(&far) * 2.0 - unblurred(&seen)).abs() < 1e-3);
}

#[test]
fn footprint_follows_the_splat_shape_its_position_and_the_model_transform() {
    let camera = camera_at(Vec3::new(0.0, 0.0, 4.0));
    let focal = 0.5 * VIEWPORT.y / 0.4f32.tan();

    // Long along world X, seen head on: long along screen X.
    let bar = GaussianSplat::new(Vec3::ZERO, Vec3::new(0.4, 0.1, 0.02), Quat::IDENTITY);
    let seen = footprint(&camera, Mat4::IDENTITY, &bar);
    assert!(seen.major.x.abs() > 0.999 * seen.major.length(), "{seen:?}");
    assert!((seen.major.length() - (0.4 * focal / 4.0).hypot(LOW_PASS.sqrt())).abs() < 1e-2);
    assert!((seen.minor.length() - (0.1 * focal / 4.0).hypot(LOW_PASS.sqrt())).abs() < 1e-2);

    // Its own rotation and the mesh transform turn it the same way: a quarter turn about the
    // view axis makes it tall, and +Y in the world is up on screen (smaller pixel y).
    let turn = Quat::from_rotation_z(std::f32::consts::FRAC_PI_2);
    let turned = GaussianSplat::new(Vec3::ZERO, bar.scale, turn);
    let model = Mat4::from_translation(Vec3::new(0.0, 0.5, 0.0)) * Mat4::from_quat(turn);
    for seen in [
        footprint(&camera, Mat4::IDENTITY, &turned),
        footprint(&camera, model, &bar),
    ] {
        assert!(seen.major.y.abs() > 0.999 * seen.major.length(), "{seen:?}");
    }
    let lifted = footprint(&camera, model, &bar);
    assert!(
        (lifted.center.y - (96.0 - 0.5 * focal / 4.0)).abs() < 1e-2,
        "{lifted:?}"
    );

    // The center agrees with the camera's own projection anywhere on screen.
    let off_axis = GaussianSplat::new(Vec3::new(1.1, -0.6, -2.0), Vec3::splat(0.1), turn);
    let seen = footprint(&camera, Mat4::IDENTITY, &off_axis);
    let [x, y] = camera
        .project_to_screen(off_axis.position, VIEWPORT.x, VIEWPORT.y)
        .unwrap();
    assert!(seen.center.abs_diff_eq(Vec2::new(x, y), 1e-3));

    // Scaling the mesh scales every splat with it.
    let doubled = footprint(&camera, Mat4::from_scale(Vec3::splat(2.0)), &bar);
    let seen = footprint(&camera, Mat4::IDENTITY, &bar);
    assert!((doubled.major.length() / seen.major.length() - 2.0).abs() < 0.01);
}

#[test]
fn footprint_handles_orthographic_cameras_and_rejects_points_outside_the_depth_range() {
    let near = OrthographicCamera::new(2.0, VIEWPORT.x / VIEWPORT.y, 0.1, 50.0)
        .look_at(Vec3::new(0.0, 0.0, 4.0), Vec3::ZERO);
    let far = near.look_at(Vec3::new(0.0, 0.0, 30.0), Vec3::ZERO);
    let splat = GaussianSplat::new(Vec3::new(0.7, 0.2, 0.0), Vec3::splat(0.25), Quat::IDENTITY);

    // No perspective: 192 px span 4 world units at any distance.
    let sigma = (0.25 * 48.0f32).hypot(LOW_PASS.sqrt());
    for camera in [&near, &far] {
        let seen = footprint(camera, Mat4::IDENTITY, &splat);
        assert!((seen.major.length() - sigma).abs() < 1e-3, "{seen:?}");
        assert!(
            seen.center
                .abs_diff_eq(Vec2::new(128.0 + 0.7 * 48.0, 96.0 - 0.2 * 48.0), 1e-3)
        );
    }

    let camera = camera_at(Vec3::new(0.0, 0.0, 4.0));
    let project = |z: f32| {
        SplatFootprint::project(
            &camera.view_matrix(),
            &camera.proj_matrix(),
            VIEWPORT,
            Vec3::new(0.0, 0.0, z),
            Mat3::IDENTITY,
        )
    };
    assert!(project(0.0).is_some());
    assert_eq!(project(5.0), None, "behind the camera");
    assert_eq!(project(3.95), None, "in front of the near plane");
    assert_eq!(project(-60.0), None, "beyond the far plane");
}

#[test]
fn data_texture_layout_packs_two_texels_per_splat_without_straddling_rows() {
    assert_eq!(data_extent(0, 8192), Some((2, 1)));
    assert_eq!(data_extent(1, 8192), Some((2, 1)));
    assert_eq!(data_extent(5, 8192), Some((4, 3)));
    for count in [3usize, 77, 1000, 65_537, 1_000_000] {
        let (width, height) = data_extent(count, 2048).unwrap();
        assert_eq!(width % 2, 0);
        assert!(width <= 2048 && height <= 2048);
        assert!(width as usize * height as usize >= count * 2);
    }
    // Downlevel devices: 2048 texels a side holds two million compact splats and no more.
    assert_eq!(capacity_for(2048), 2_097_152);
    assert_eq!(data_extent(2_097_152, 2048), Some((2048, 2048)));
    assert_eq!(data_extent(2_097_153, 2048), None);
    assert_eq!(data_extent(1, 0), None);

    let unpack_f16x2 = |bits: u32| -> [f32; 2] {
        [
            crate::decode_f16((bits & 0xffff) as u16),
            crate::decode_f16((bits >> 16) as u16),
        ]
    };
    let unpack_rgb9e5 = |bits: u32| -> [f32; 3] {
        let e = ((bits >> 27) & 31) as i32;
        let scale = 2.0_f32.powi(e - 24);
        [
            (bits & 511) as f32 * scale,
            ((bits >> 9) & 511) as f32 * scale,
            ((bits >> 18) & 511) as f32 * scale,
        ]
    };

    let rotation = Quat::from_rotation_y(0.7);
    let mut cloud = GaussianSplatCloud::from_splats(vec![
        GaussianSplat::new(Vec3::new(1.0, 2.0, 3.0), Vec3::new(0.5, 0.2, 0.1), rotation)
            .with_color([0.1, 0.2, 0.3])
            .with_opacity(0.75),
        GaussianSplat::new(Vec3::new(f32::NAN, 0.0, 0.0), Vec3::ONE, Quat::IDENTITY),
    ]);
    cloud.splats[1].opacity = 1.0;
    let texels = pack_splats(&cloud, 4, 1);
    assert_eq!(texels.len(), 16);
    assert_eq!(
        [
            f32::from_bits(texels[0]),
            f32::from_bits(texels[1]),
            f32::from_bits(texels[2]),
        ],
        [1.0, 2.0, 3.0]
    );
    let [s_max, opacity] = unpack_f16x2(texels[3]);
    assert!((s_max - 0.5).abs() < 1e-3);
    assert!((opacity - 0.75).abs() < 1e-3);
    let rgb = unpack_rgb9e5(texels[7]);
    assert!((rgb[0] - 0.1).abs() < 1e-3);
    assert!((rgb[1] - 0.2).abs() < 1e-3);
    assert!((rgb[2] - 0.3).abs() < 1e-3);
    let s2 = s_max * s_max;
    let [n_xx, n_xy] = unpack_f16x2(texels[4]);
    let [n_xz, n_yy] = unpack_f16x2(texels[5]);
    let [n_yz, n_zz] = unpack_f16x2(texels[6]);
    let cov = cloud.splats[0].covariance();
    let unpacked = Mat3::from_cols_array(&[
        n_xx * s2,
        n_xy * s2,
        n_xz * s2,
        n_xy * s2,
        n_yy * s2,
        n_yz * s2,
        n_xz * s2,
        n_yz * s2,
        n_zz * s2,
    ]);
    assert!(unpacked.abs_diff_eq(cov, 5e-4), "{unpacked:?} vs {cov:?}");
    assert!(
        texels[8..].iter().all(|&v| v == 0),
        "a NaN splat is stored invisible"
    );
}

// ---------------------------------------------------------------------------------------------
// GPU: rendering
// ---------------------------------------------------------------------------------------------

#[test]
fn a_splat_renders_as_the_ellipse_its_covariance_projects_to() {
    let Ok(gpu) = GpuContext::headless() else {
        return;
    };
    let rotation = Quat::from_euler(glam::EulerRot::XYZ, 0.2, -0.3, 0.6);
    let splat = GaussianSplat::new(
        Vec3::new(0.3, -0.1, 0.2),
        Vec3::new(0.34, 0.12, 0.05),
        rotation,
    )
    .with_color([1.0, 0.5, 0.1]);
    let cloud = GaussianSplatCloud::from_splats(vec![splat]);
    let camera = camera_at(Vec3::new(1.5, 1.0, 3.5));
    let model =
        Mat4::from_rotation_translation(Quat::from_rotation_z(1.1), Vec3::new(-0.4, 0.3, 0.0))
            * Mat4::from_scale(Vec3::splat(1.3));

    // With and without multisampling, and with a mesh transform.
    for samples in [1, 4] {
        let formats = TargetFormats {
            samples,
            ..TargetFormats::default()
        };
        let target = OffscreenTarget::new(&gpu.device, SIZE.0, SIZE.1, formats);
        let pass = SplatPass::new(&gpu.device, formats);
        let mut mesh = pass.upload(&gpu.device, &gpu.queue, &cloud).unwrap();
        assert_eq!((mesh.len(), mesh.is_empty()), (1, false));

        let rgba = render(&gpu, &pass, &target, &mut [&mut mesh], &camera);
        let expected = footprint(&camera, Mat4::IDENTITY, &splat);
        assert!(
            expected.major.length() > 1.8 * expected.minor.length(),
            "a real ellipse: {expected:?}"
        );
        assert_matches_footprint(&rgba, &expected);
        let peak = pixel(&rgba, expected.center.x as u32, expected.center.y as u32);
        assert!(
            peak[3] > 240 && peak[0] > 240 && peak[2] < peak[1],
            "{peak:?}"
        );
        assert_eq!(pixel(&rgba, 2, 2), [0, 0, 0, 0]);

        mesh.set_transform(model);
        let rgba = render(&gpu, &pass, &target, &mut [&mut mesh], &camera);
        assert_matches_footprint(&rgba, &footprint(&camera, model, &splat));
    }
}

/// One round splat of `sigma` world units at `center`, seen from four units up the z axis.
fn round_splat(
    gpu: &GpuContext,
    center: Vec3,
    sigma: f32,
    opacity: f32,
) -> (Vec<u8>, SplatFootprint) {
    let target = OffscreenTarget::new(&gpu.device, SIZE.0, SIZE.1, TargetFormats::default());
    let pass = SplatPass::new(&gpu.device, target.formats());
    let splat =
        GaussianSplat::new(center, Vec3::splat(sigma), Quat::IDENTITY).with_opacity(opacity);
    let cloud = GaussianSplatCloud::from_splats(vec![splat]);
    let mut mesh = pass.upload(&gpu.device, &gpu.queue, &cloud).unwrap();
    let camera = camera_at(Vec3::new(0.0, 0.0, 4.0));
    let rgba = render(gpu, &pass, &target, &mut [&mut mesh], &camera);
    (rgba, footprint(&camera, Mat4::IDENTITY, &splat))
}

#[test]
fn a_splat_peaks_at_its_opacity_and_falls_off_by_its_projected_sigma() {
    let Ok(gpu) = GpuContext::headless() else {
        return;
    };
    let (rgba, expected) = round_splat(&gpu, Vec3::ZERO, 0.4, 0.5);
    let sigma = expected.major.length();
    assert!((15.0..40.0).contains(&sigma), "{sigma}");
    let (cx, cy) = (expected.center.x as u32, expected.center.y as u32);
    let peak = f32::from(pixel(&rgba, cx, cy)[3]);
    assert!((peak - 127.5).abs() < 3.0, "peak alpha {peak}");
    // One and two sigma to the right of the center.
    for k in [1.0f32, 2.0] {
        let x = (expected.center.x + k * sigma) as u32;
        let offset = (x as f32 + 0.5 - expected.center.x) / sigma;
        let want = 127.5 * (-0.5 * offset * offset).exp();
        let seen = f32::from(pixel(&rgba, x, cy)[3]);
        assert!((seen - want).abs() < 4.0, "{k} sigma: {seen} vs {want}");
    }
}

#[test]
fn a_splat_larger_than_the_target_keeps_its_shape_everywhere_on_it() {
    let Ok(gpu) = GpuContext::headless() else {
        return;
    };
    // Coming close to a splat, or a large background splat: its sigma is far wider than the
    // target, so every pixel is near the peak. The quad is cut where it can no longer reach
    // the target; that must neither squeeze the Gaussian nor end it inside the picture.
    // Centered, and with its center near the left edge, where the far corners are farther
    // away than the target's half diagonal.
    for center in [Vec3::ZERO, Vec3::new(-1.8, 0.0, 0.0)] {
        let (rgba, expected) = round_splat(&gpu, center, 30.0, 0.9);
        let sigma = expected.major.length();
        assert!(sigma > 1500.0, "{sigma}");
        for (x, y) in [(128, 96), (4, 4), (251, 187), (128, 4), (0, 191), (255, 0)] {
            let d = Vec2::new(x as f32 + 0.5, y as f32 + 0.5).distance(expected.center);
            let want = 0.9 * 255.0 * (-0.5 * (d / sigma).powi(2)).exp();
            let seen = f32::from(pixel(&rgba, x, y)[3]);
            assert!(
                want > 225.0 && (seen - want).abs() < 3.0,
                "{center} ({x}, {y}): {seen} vs {want}"
            );
        }
    }

    // Long in one direction only, tilted, and off-center: the long axis is cut, the short one
    // is not, and each keeps its own falloff.
    let target = OffscreenTarget::new(&gpu.device, SIZE.0, SIZE.1, TargetFormats::default());
    let pass = SplatPass::new(&gpu.device, target.formats());
    let splat = GaussianSplat::new(
        Vec3::new(0.5, 0.3, 0.0),
        Vec3::new(6.0, 0.35, 0.05),
        Quat::from_rotation_z(0.5),
    )
    .with_opacity(0.9);
    let cloud = GaussianSplatCloud::from_splats(vec![splat]);
    let mut mesh = pass.upload(&gpu.device, &gpu.queue, &cloud).unwrap();
    let camera = camera_at(Vec3::new(0.0, 0.0, 4.0));
    let rgba = render(&gpu, &pass, &target, &mut [&mut mesh], &camera);
    let expected = footprint(&camera, Mat4::IDENTITY, &splat);
    let (long, short) = (expected.major.length(), expected.minor.length());
    assert!(long * 3.0 > 640.0 && short * 3.0 < 100.0, "{long} {short}");
    let alpha_at = |at: Vec2| {
        let d = at - expected.center;
        let u = d.dot(expected.major) / (long * long);
        let v = d.dot(expected.minor) / (short * short);
        0.9 * 255.0 * (-0.5 * (u * u + v * v)).exp()
    };
    let mut lit = 0;
    for (along, across) in [
        (0.0, 0.0),
        (0.15, 2.5),
        (-0.2, -2.5),
        (0.25, 1.0),
        (-0.15, 2.0),
    ] {
        let at = expected.center + expected.major * along + expected.minor * across;
        let (x, y) = (at.x as u32, at.y as u32);
        assert!(
            x < SIZE.0 && y < SIZE.1,
            "({along}, {across}) is off the target"
        );
        let want = alpha_at(Vec2::new(x as f32 + 0.5, y as f32 + 0.5));
        let seen = f32::from(pixel(&rgba, x, y)[3]);
        assert!(
            (seen - want).abs() < 4.0,
            "({along}, {across}): {seen} vs {want}"
        );
        lit += usize::from(want > 5.0);
    }
    assert_eq!(lit, 5, "every probe is inside the splat");
}

#[test]
fn a_splat_smaller_than_a_pixel_is_blurred_to_the_low_pass_width() {
    let Ok(gpu) = GpuContext::headless() else {
        return;
    };
    // The CPU footprint and the shader must add the same blur.
    assert!(
        wgsl::splat_wgsl(false, SplatCutoff::Discard)
            .contains(&format!("const LOW_PASS: f32 = {LOW_PASS:?};"))
    );

    let (rgba, expected) = round_splat(&gpu, Vec3::ZERO, 1e-4, 1.0);
    let sigma = expected.major.length();
    assert!((sigma - LOW_PASS.sqrt()).abs() < 1e-3, "{sigma}");
    // The alpha summed over the target is the Gaussian's area, 2π·σ², whatever the pixel grid
    // does to its shape. Without the blur the splat would cover almost nothing.
    let total: f32 = rgba
        .as_chunks::<4>()
        .0
        .iter()
        .map(|px| f32::from(px[3]))
        .sum::<f32>()
        / 255.0;
    let area = std::f32::consts::TAU * sigma * sigma;
    assert!((total / area - 1.0).abs() < 0.15, "{total} vs {area}");
}

#[test]
fn splats_blend_back_to_front_whatever_their_order_in_the_cloud() {
    let Ok(gpu) = GpuContext::headless() else {
        return;
    };
    let target = OffscreenTarget::new(&gpu.device, SIZE.0, SIZE.1, TargetFormats::default());
    let pass = SplatPass::new(&gpu.device, target.formats());
    let ball = |z: f32, color: [f32; 3]| {
        GaussianSplat::new(Vec3::new(0.0, 0.0, z), Vec3::splat(0.3), Quat::IDENTITY)
            .with_color(color)
            .with_opacity(0.9)
    };
    let red_front = ball(0.5, [1.0, 0.0, 0.0]);
    let blue_back = ball(-0.5, [0.0, 0.0, 1.0]);
    let from_front = camera_at(Vec3::new(0.0, 0.0, 4.0));
    let from_behind = camera_at(Vec3::new(0.0, 0.0, -4.0));

    let mut images = Vec::new();
    for splats in [vec![red_front, blue_back], vec![blue_back, red_front]] {
        let cloud = GaussianSplatCloud::from_splats(splats);
        let mut mesh = pass
            .upload(&gpu.device, &gpu.queue, &cloud)
            .unwrap()
            .with_sort_mode(SplatSortMode::Cpu);

        let rgba = render(&gpu, &pass, &target, &mut [&mut mesh], &from_front);
        let [r, _, b, _] = pixel(&rgba, 128, 96);
        assert!(
            r > 200 && b < 110,
            "red is nearer and covers blue: r {r}, b {b}"
        );
        images.push(rgba);

        // Walk around to the other side and blue is in front.
        let rgba = render(&gpu, &pass, &target, &mut [&mut mesh], &from_behind);
        let [r, _, b, _] = pixel(&rgba, 128, 96);
        assert!(
            b > 200 && r < 110,
            "blue is nearer from behind: r {r}, b {b}"
        );
    }
    assert_eq!(
        images[0], images[1],
        "cloud order does not show in the image"
    );
}

#[test]
fn the_cpu_order_is_rebuilt_only_when_it_can_have_changed() {
    let Ok(gpu) = GpuContext::headless() else {
        return;
    };
    let pass = SplatPass::new(&gpu.device, TargetFormats::default());
    let mut mesh = pass
        .upload(&gpu.device, &gpu.queue, &random_cloud(64))
        .unwrap()
        .with_sort_mode(SplatSortMode::Cpu)
        .with_frustum_cull(false);
    let prepare = |mesh: &mut SplatMesh, camera: &Camera| {
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        let sort = pass.prepare(&gpu.queue, &mut encoder, mesh, camera, VIEWPORT.to_array());
        gpu.queue.submit([encoder.finish()]);
        sort
    };

    let camera = camera_at(Vec3::new(0.0, 0.0, 4.0));
    assert_eq!(prepare(&mut mesh, &camera), SplatSort::Cpu);
    assert_eq!(
        prepare(&mut mesh, &camera),
        SplatSort::Unchanged,
        "a still camera costs nothing"
    );

    // Sliding sideways keeps every splat's depth, and moving along the view axis shifts all
    // depths equally; neither can reorder them. Turning can.
    let slid = PerspectiveCamera::new(0.8, 4.0 / 3.0, 0.1, 50.0)
        .look_at(Vec3::new(1.0, 0.0, 4.0), Vec3::new(1.0, 0.0, 0.0));
    assert_eq!(prepare(&mut mesh, &slid), SplatSort::Unchanged);
    for z in [5.0, 7.5, 2.0] {
        let dollied = PerspectiveCamera::new(0.8, 4.0 / 3.0, 0.1, 50.0)
            .look_at(Vec3::new(0.0, 0.0, z), Vec3::new(0.0, 0.0, z - 4.0));
        assert_eq!(prepare(&mut mesh, &dollied), SplatSort::Unchanged, "z {z}");
    }
    mesh.set_transform(Mat4::from_translation(Vec3::new(0.5, -1.0, 2.0)));
    assert_eq!(prepare(&mut mesh, &camera), SplatSort::Unchanged);
    mesh.set_transform(Mat4::IDENTITY);
    // Mirrored in z, the view axis differs in its z term alone, and the order changes.
    assert_eq!(
        prepare(&mut mesh, &camera_at(Vec3::new(1.0, 1.0, 2.0))),
        SplatSort::Cpu
    );
    assert_eq!(
        prepare(&mut mesh, &camera_at(Vec3::new(1.0, 1.0, -2.0))),
        SplatSort::Cpu
    );
    assert_eq!(
        prepare(&mut mesh, &camera_at(Vec3::new(3.0, 0.0, 3.0))),
        SplatSort::Cpu
    );

    mesh.set_transform(Mat4::from_rotation_y(0.3));
    assert_eq!(
        prepare(&mut mesh, &camera_at(Vec3::new(3.0, 0.0, 3.0))),
        SplatSort::Cpu
    );
    mesh.set_sort_mode(SplatSortMode::Cpu);
    assert_eq!(
        prepare(&mut mesh, &camera_at(Vec3::new(3.0, 0.0, 3.0))),
        SplatSort::Unchanged
    );
    // Changing the mode drops the order, even when the new mode sorts the same way here.
    mesh.set_sort_mode(SplatSortMode::Auto);
    assert_ne!(
        prepare(&mut mesh, &camera_at(Vec3::new(3.0, 0.0, 3.0))),
        SplatSort::Unchanged
    );

    // A mesh that was never prepared has no view to draw from.
    let target = OffscreenTarget::new(&gpu.device, SIZE.0, SIZE.1, TargetFormats::default());
    let fresh = pass
        .upload(&gpu.device, &gpu.queue, &random_cloud(64))
        .unwrap();
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    pass.draw(
        &mut target.begin(&mut encoder, wgpu::Color::TRANSPARENT),
        &fresh,
    );
    gpu.queue.submit([encoder.finish()]);
    let rgba = target.read_rgba(&gpu.device, &gpu.queue).unwrap();
    assert!(rgba.iter().all(|&v| v == 0));

    // An empty cloud uploads, prepares, and draws nothing.
    let mut empty = pass
        .upload(&gpu.device, &gpu.queue, &GaussianSplatCloud::new())
        .unwrap();
    assert!(empty.is_empty() && empty.bounds().is_none());
    assert_eq!(prepare(&mut empty, &camera), SplatSort::Unchanged);
    let rgba = render(&gpu, &pass, &target, &mut [&mut empty], &camera);
    assert!(rgba.iter().all(|&v| v == 0));
}

#[test]
fn splats_are_hidden_behind_opaque_geometry_and_do_not_write_depth() {
    let Ok(gpu) = GpuContext::headless() else {
        return;
    };
    let target = OffscreenTarget::new(&gpu.device, SIZE.0, SIZE.1, TargetFormats::default());
    let pass = SplatPass::new(&gpu.device, target.formats());
    let mut points = PointsPass::new(&gpu.device, target.formats(), 4);
    let camera = camera_at(Vec3::new(0.0, 0.0, 4.0));
    let green = GaussianSplat::new(Vec3::ZERO, Vec3::splat(0.5), Quat::IDENTITY)
        .with_color([0.0, 1.0, 0.0]);
    let cloud = GaussianSplatCloud::from_splats(vec![green]);
    let mut mesh = pass.upload(&gpu.device, &gpu.queue, &cloud).unwrap();

    // An opaque white disc drawn first, depth-writing; then the splat; then a second disc
    // behind the splat, which must still pass the depth test where the splat was drawn.
    let mut draw = |disc_z: f32| {
        let discs = [
            PointInstance::world(Vec3::new(0.0, 0.0, disc_z), 0.4, [1.0; 4]),
            PointInstance::world(Vec3::new(0.6, 0.0, -1.0), 0.4, [1.0, 0.0, 1.0, 1.0]),
        ];
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        pass.prepare(
            &gpu.queue,
            &mut encoder,
            &mut mesh,
            &camera,
            VIEWPORT.to_array(),
        );
        points.upload(&gpu.queue, &camera, VIEWPORT.to_array(), None, &discs);
        {
            let mut frame = target.begin(&mut encoder, wgpu::Color::TRANSPARENT);
            points.draw_range(&mut frame, 0..1, None, false, true);
            pass.draw(&mut frame, &mesh);
            points.draw_range(&mut frame, 1..2, None, false, true);
        }
        gpu.queue.submit([encoder.finish()]);
        target.read_rgba(&gpu.device, &gpu.queue).unwrap()
    };

    let in_front = draw(1.0);
    assert_eq!(
        pixel(&in_front, 128, 96),
        [255, 255, 255, 255],
        "the disc hides the splat"
    );
    let [r, g, b, _] = pixel(&in_front, 128, 60);
    assert!(
        g > 150 && r < 20 && b < 20,
        "beside the disc the splat shows: {r} {g} {b}"
    );

    let behind = draw(-1.0);
    let [r, g, b, _] = pixel(&behind, 128, 96);
    assert!(
        g > 240 && r < 60 && b < 60,
        "the splat covers a disc behind it: {r} {g} {b}"
    );

    // The magenta disc is behind the splat but drawn after it: it appears, so the splat left
    // the depth buffer alone.
    let [r, g, b, _] = pixel(&behind, 155, 96);
    assert!(
        r > 240 && b > 240 && g < 20,
        "later geometry is not depth-rejected: {r} {g} {b}"
    );
}

// ---------------------------------------------------------------------------------------------
// GPU sort (`--features compute`)
// ---------------------------------------------------------------------------------------------

#[cfg(feature = "compute")]
fn read_order(gpu: &GpuContext, mesh: &SplatMesh) -> Vec<u32> {
    let size = mesh.len() as u64 * 4;
    let staging = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(&mesh.order_buf, 0, &staging, 0, size);
    gpu.queue.submit([encoder.finish()]);
    staging.map_async(wgpu::MapMode::Read, .., |result| result.unwrap());
    gpu.device
        .poll(wgpu::PollType::wait_indefinitely())
        .unwrap();
    let order = bytemuck::cast_slice(&staging.get_mapped_range(..).unwrap()).to_vec();
    staging.unmap();
    order
}

#[cfg(feature = "compute")]
#[test]
fn gpu_sort_orders_every_splat_far_to_near_without_leaving_the_gpu() {
    let Ok(gpu) = GpuContext::headless_compute() else {
        return;
    };
    let target = OffscreenTarget::new(&gpu.device, SIZE.0, SIZE.1, TargetFormats::default());
    let pass = SplatPass::new(&gpu.device, target.formats());
    if !pass.supports_gpu_sort() {
        return;
    }
    // Not a multiple of the workgroup size, so the last group is partly empty.
    let cloud = random_cloud(20_011);
    let mut gpu_mesh = pass.upload(&gpu.device, &gpu.queue, &cloud).unwrap();
    let mut cpu_mesh = pass
        .upload(&gpu.device, &gpu.queue, &cloud)
        .unwrap()
        .with_sort_mode(SplatSortMode::Cpu);
    let model = Mat4::from_rotation_x(0.4) * Mat4::from_translation(Vec3::new(0.2, 0.0, -0.3));
    gpu_mesh.set_transform(model);
    cpu_mesh.set_transform(model);

    // Several views in a row: each sort must start from clean buckets.
    for eye in [
        Vec3::new(0.0, 1.0, 5.0),
        Vec3::new(-4.0, 0.5, -2.0),
        Vec3::new(0.3, 5.0, 0.2),
    ] {
        let camera = camera_at(eye);
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        let viewport = VIEWPORT.to_array();
        assert_eq!(
            pass.prepare(&gpu.queue, &mut encoder, &mut gpu_mesh, &camera, viewport),
            SplatSort::Gpu
        );
        assert_eq!(
            pass.prepare(&gpu.queue, &mut encoder, &mut gpu_mesh, &camera, viewport),
            SplatSort::Unchanged
        );
        gpu.queue.submit([encoder.finish()]);

        let order = read_order(&gpu, &gpu_mesh);
        let mut seen = vec![false; cloud.len()];
        for &index in &order {
            assert!(
                !std::mem::replace(&mut seen[index as usize], true),
                "{index} twice"
            );
        }
        assert!(seen.iter().all(|&s| s), "every splat is drawn exactly once");

        // View z never decreases by more than one 16-bit bucket of the cloud's depth range.
        let depth_row = (camera.view_matrix() * model).row(2);
        let depths: Vec<f32> = order
            .iter()
            .map(|&i| depth_row.dot(cloud.splats[i as usize].position.extend(1.0)))
            .collect();
        let span = depths.iter().copied().fold(f32::MIN, f32::max)
            - depths.iter().copied().fold(f32::MAX, f32::min);
        let bucket = span * 4.0 / 65535.0;
        let worst = depths.windows(2).map(|w| w[0] - w[1]).fold(0.0, f32::max);
        assert!(worst <= bucket, "out of order by {worst}, bucket {bucket}");
        assert!(
            depths[0] + span * 0.5 < depths[depths.len() - 1],
            "far first, near last"
        );

        // And the picture is the one the exact CPU order gives.
        let from_gpu = render(&gpu, &pass, &target, &mut [&mut gpu_mesh], &camera);
        let from_cpu = render(&gpu, &pass, &target, &mut [&mut cpu_mesh], &camera);
        let total: u64 = from_gpu
            .iter()
            .zip(&from_cpu)
            .map(|(a, b)| u64::from(a.abs_diff(*b)))
            .sum();
        let mean = total as f64 / from_gpu.len() as f64;
        assert!(
            mean < 0.25,
            "GPU- and CPU-sorted images differ by {mean} levels on average"
        );
        assert!(from_cpu.iter().filter(|&&v| v > 0).count() > from_cpu.len() / 8);
    }
}

#[cfg(feature = "compute")]
#[test]
fn gpu_sort_keeps_its_precision_when_stray_splats_lie_far_away_or_behind_the_camera() {
    let Ok(gpu) = GpuContext::headless_compute() else {
        return;
    };
    let target = OffscreenTarget::new(&gpu.device, SIZE.0, SIZE.1, TargetFormats::default());
    let pass = SplatPass::new(&gpu.device, target.formats());
    if !pass.supports_gpu_sort() {
        return;
    }
    // A dense cloud of overlapping splats, where a wrong order shows, plus two strays that
    // stretch the cloud's bounds by four orders of magnitude: one far ahead of the camera and
    // inside its depth range, one far behind it.
    let eye = Vec3::new(0.0, 1.0, 5.0);
    let ahead = -eye.normalize();
    let mut cloud = random_cloud(3_000);
    for position in [ahead * 9_000.0, ahead * -9_000.0] {
        cloud.splats.push(GaussianSplat::new(
            position,
            Vec3::splat(0.05),
            Quat::IDENTITY,
        ));
    }
    let camera_with = |near: f32, far: f32| -> Camera {
        PerspectiveCamera::new(0.8, VIEWPORT.x / VIEWPORT.y, near, far)
            .look_at(eye, Vec3::ZERO)
            .into()
    };
    let mut gpu_mesh = pass.upload(&gpu.device, &gpu.queue, &cloud).unwrap();
    let mut cpu_mesh = pass
        .upload(&gpu.device, &gpu.queue, &cloud)
        .unwrap()
        .with_sort_mode(SplatSortMode::Cpu);

    // Both strays inside the depth range; the far one beyond the far plane; and a depth range
    // so wide that the projection matrix no longer holds its far plane.
    for (near, far) in [(0.1, 20_000.0), (0.1, 50.0), (0.01, 1.0e6)] {
        let camera = camera_with(near, far);
        let from_gpu = render(&gpu, &pass, &target, &mut [&mut gpu_mesh], &camera);
        let from_cpu = render(&gpu, &pass, &target, &mut [&mut cpu_mesh], &camera);
        assert!(from_cpu.iter().filter(|&&v| v > 0).count() > from_cpu.len() / 8);
        let off = from_gpu
            .iter()
            .zip(&from_cpu)
            .filter(|(a, b)| a.abs_diff(**b) > 8)
            .count();
        assert!(
            off * 1000 < from_cpu.len(),
            "near {near}, far {far}: {off} of {} values differ from the exactly sorted picture",
            from_cpu.len()
        );
    }
    let camera = camera_with(0.1, 20_000.0);
    render(&gpu, &pass, &target, &mut [&mut gpu_mesh], &camera);

    // The keys are spread over the visible depth range, so moving along the view axis or
    // changing that range sorts again; an unchanged view does not.
    let prepare = |mesh: &mut SplatMesh, camera: &Camera| {
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        let sort = pass.prepare(&gpu.queue, &mut encoder, mesh, camera, VIEWPORT.to_array());
        gpu.queue.submit([encoder.finish()]);
        sort
    };
    assert_eq!(prepare(&mut gpu_mesh, &camera), SplatSort::Unchanged);
    // Straight down the z axis, so the two views differ in nothing but the distance.
    let on_axis = |z: f32| -> Camera {
        PerspectiveCamera::new(0.8, VIEWPORT.x / VIEWPORT.y, 0.1, 20_000.0)
            .look_at(Vec3::new(0.0, 0.0, z), Vec3::new(0.0, 0.0, z - 4.0))
            .into()
    };
    assert_eq!(prepare(&mut gpu_mesh, &on_axis(5.0)), SplatSort::Gpu);
    assert_eq!(prepare(&mut gpu_mesh, &on_axis(5.0)), SplatSort::Unchanged);
    assert_eq!(prepare(&mut gpu_mesh, &on_axis(6.0)), SplatSort::Gpu);
    let dollied: Camera = PerspectiveCamera::new(0.8, VIEWPORT.x / VIEWPORT.y, 0.1, 20_000.0)
        .look_at(eye - ahead, -ahead)
        .into();
    assert_eq!(prepare(&mut gpu_mesh, &dollied), SplatSort::Gpu);
    let shorter: Camera = PerspectiveCamera::new(0.8, VIEWPORT.x / VIEWPORT.y, 0.1, 50.0)
        .look_at(eye - ahead, -ahead)
        .into();
    assert_eq!(prepare(&mut gpu_mesh, &shorter), SplatSort::Gpu);
}

#[test]
fn frustum_and_min_opacity_pre_cull_matches_unculled_pixels() {
    let Ok(gpu) = GpuContext::headless() else {
        return;
    };
    let target = OffscreenTarget::new(&gpu.device, SIZE.0, SIZE.1, TargetFormats::default());
    let pass = SplatPass::new(&gpu.device, target.formats());

    // Mix of visible splats, sub-threshold opacity splats, behind-camera splats, and far off-axis
    // splats outside the view frustum.
    let mut cloud = random_cloud(256);
    for i in 0..128 {
        cloud.splats.push(
            GaussianSplat::new(
                Vec3::new(0.0, 0.0, (i as f32) * 0.01 - 0.6),
                Vec3::splat(0.1),
                Quat::IDENTITY,
            )
            .with_color([1.0, 0.2, 0.2])
            .with_opacity(0.001),
        );
        cloud.splats.push(
            GaussianSplat::new(
                Vec3::new(0.0, 0.0, 12.0 + i as f32 * 0.1),
                Vec3::splat(0.1),
                Quat::IDENTITY,
            )
            .with_color([0.2, 1.0, 0.2])
            .with_opacity(0.8),
        );
        cloud.splats.push(
            GaussianSplat::new(
                Vec3::new(25.0 + i as f32 * 0.2, 0.0, 0.0),
                Vec3::splat(0.1),
                Quat::IDENTITY,
            )
            .with_color([0.2, 0.2, 1.0])
            .with_opacity(0.8),
        );
    }

    let camera = camera_at(Vec3::new(0.0, 0.0, 4.0));
    let mut culled_cpu = pass
        .upload(&gpu.device, &gpu.queue, &cloud)
        .unwrap()
        .with_sort_mode(SplatSortMode::Cpu);
    let mut unculled_cpu = pass
        .upload(&gpu.device, &gpu.queue, &cloud)
        .unwrap()
        .with_sort_mode(SplatSortMode::Cpu)
        .with_frustum_cull(false)
        .with_min_opacity(0.0);

    let img_culled = render(&gpu, &pass, &target, &mut [&mut culled_cpu], &camera);
    let img_unculled = render(&gpu, &pass, &target, &mut [&mut unculled_cpu], &camera);
    assert_eq!(
        img_culled, img_unculled,
        "CPU frustum + min-opacity pre-cull must be bit-identical to unculled render"
    );
    let visible = culled_cpu.visible_count().expect("CPU visible count");
    assert!(
        visible <= 256 && visible > 0,
        "expected <= 256 visible splats out of {}, got {visible}",
        cloud.len()
    );

    #[cfg(feature = "compute")]
    if pass.supports_gpu_sort() {
        let mut culled_gpu = pass.upload(&gpu.device, &gpu.queue, &cloud).unwrap();
        let img_gpu = render(&gpu, &pass, &target, &mut [&mut culled_gpu], &camera);
        let max_diff = img_gpu
            .iter()
            .zip(&img_unculled)
            .map(|(a, b)| a.abs_diff(*b))
            .max()
            .unwrap_or(0);
        assert!(
            max_diff <= 4,
            "GPU pre-culled indirect draw must match unculled render (max channel diff={max_diff})"
        );
    }
}
