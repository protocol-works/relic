use std::f32::consts::{FRAC_PI_2, PI};

use glam::{Mat3, Mat4, Quat, Vec3};

use super::*;
use crate::camera::PerspectiveCamera;
use crate::math::hash;
use crate::ply::{parse_ply, parse_ply_header};

fn sample_cloud() -> GaussianSplatCloud {
    GaussianSplatCloud::from_splats(vec![
        GaussianSplat::new(
            Vec3::new(1.0, 2.0, 3.0),
            Vec3::new(0.1, 0.2, 0.3),
            Quat::IDENTITY,
        )
        .with_color([1.0, 0.25, 0.0])
        .with_opacity(0.8),
        GaussianSplat::new(
            Vec3::new(-4.5, 0.0, 1e-3),
            Vec3::new(2.0, 0.01, 0.5),
            Quat::from_rotation_y(1.1),
        )
        .with_color([0.02, 0.5, 0.9])
        .with_opacity(0.1),
        GaussianSplat::new(
            Vec3::ZERO,
            Vec3::splat(1.0),
            Quat::from_euler(glam::EulerRot::XYZ, 0.3, -2.0, 0.7),
        ),
    ])
}

/// Largest per-field difference between two clouds; rotations compare as orientations.
fn assert_close(a: &GaussianSplatCloud, b: &GaussianSplatCloud, tolerance: f32) {
    assert_eq!(a.len(), b.len());
    for (a, b) in a.splats.iter().zip(&b.splats) {
        assert!(a.position.abs_diff_eq(b.position, 1e-6), "{a:?} vs {b:?}");
        assert!(
            (a.scale - b.scale).abs().max_element() <= 1e-5 * a.scale.max_element(),
            "{a:?} vs {b:?}"
        );
        assert!(
            a.rotation.dot(b.rotation).abs() > 1.0 - tolerance,
            "{a:?} vs {b:?}"
        );
        for channel in 0..3 {
            assert!(
                (a.color[channel] - b.color[channel]).abs() < tolerance,
                "{a:?} vs {b:?}"
            );
        }
        assert!((a.opacity - b.opacity).abs() < tolerance, "{a:?} vs {b:?}");
    }
}

#[test]
fn splat_records_round_trip_within_8_bit_quantization() {
    let cloud = sample_cloud();
    let bytes = cloud.to_splat_bytes();
    assert_eq!(bytes.len(), cloud.len() * SPLAT_RECORD_BYTES);

    let restored = parse_splat(&bytes).unwrap();
    for (restored, original) in restored.splats.iter().zip(&cloud.splats) {
        assert_eq!(
            restored.position, original.position,
            "positions are stored as f32"
        );
        assert_eq!(restored.scale, original.scale, "scales are stored as f32");
    }
    assert_close(&restored, &cloud, 0.01);
    assert!(parse_splat(&[]).unwrap().is_empty());
}

#[test]
fn decodes_a_record_laid_out_by_hand() {
    let mut record = Vec::new();
    for value in [1.5f32, -2.0, 3.25, 0.5, 0.25, 0.125] {
        record.extend_from_slice(&value.to_le_bytes());
    }
    record.extend_from_slice(&[255, 0, 188, 51]);
    // (w, x, y, z) = (0, 0, 0, 1) after re-normalization: half a turn about Z.
    record.extend_from_slice(&[128, 128, 128, 255]);

    let cloud = parse_splat(&record).unwrap();
    let splat = cloud.splats[0];
    assert_eq!(splat.position, Vec3::new(1.5, -2.0, 3.25));
    assert_eq!(splat.scale, Vec3::new(0.5, 0.25, 0.125));
    assert!((splat.color[0] - 1.0).abs() < 1e-6 && splat.color[1].abs() < 1e-6);
    assert!(
        (splat.color[2] - 0.5).abs() < 0.01,
        "sRGB 188 is about linear 0.5, got {}",
        splat.color[2]
    );
    assert!((splat.opacity - 0.2).abs() < 1e-6);
    assert!((splat.rotation * Vec3::X).abs_diff_eq(Vec3::NEG_X, 1e-6));

    // A record whose rotation bytes are all 128 has no direction; it falls back to identity.
    record[28..].copy_from_slice(&[128; 4]);
    assert_eq!(
        parse_splat(&record).unwrap().splats[0].rotation,
        Quat::IDENTITY
    );
}

#[test]
fn partial_records_are_rejected() {
    let bytes = sample_cloud().to_splat_bytes();
    assert_eq!(
        parse_splat(&bytes[..bytes.len() - 1]),
        Err(PlyError::MalformedSplat(
            "95 bytes is not a whole number of 32-byte records".to_owned()
        ))
    );
}

#[test]
fn trainer_ply_values_go_through_their_activations() {
    let white = 0.5 / SH_C0;
    let source = format!(
        "ply\nformat ascii 1.0\nelement vertex 2\n\
         property float x\nproperty float y\nproperty float z\n\
         property float nx\nproperty float ny\nproperty float nz\n\
         property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n\
         property float f_rest_0\nproperty float opacity\n\
         property float scale_0\nproperty float scale_1\nproperty float scale_2\n\
         property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\n\
         end_header\n\
         1 2 3  0 0 0  0 {white} -9  0.7  0  0 {ln2} -{ln2}  2 0 0 0\n\
         4 5 6  0 0 0  0 0 0  0.7  2.1972246  0 0 0  0 0 0 3\n",
        ln2 = std::f32::consts::LN_2
    );
    assert!(
        parse_ply_header(source.as_bytes())
            .unwrap()
            .is_gaussian_splat()
    );
    let cloud = parse_ply_splats(source.as_bytes()).unwrap();
    let [first, second] = cloud.splats[..] else {
        panic!("expected two splats");
    };

    assert_eq!(first.position, Vec3::new(1.0, 2.0, 3.0));
    // Band-0 color: 0 → mid-gray in sRGB, 0.5 / C0 → white, large negatives clamp to black.
    assert!((first.color[0] - srgb_channel_to_linear(0.5)).abs() < 1e-6);
    assert!((first.color[1] - 1.0).abs() < 1e-5);
    assert!(first.color[2].abs() < 1e-6);
    assert!(
        (first.opacity - 0.5).abs() < 1e-6,
        "sigmoid(0) = 0.5, got {}",
        first.opacity
    );
    assert!(
        first.scale.abs_diff_eq(Vec3::new(1.0, 2.0, 0.5), 1e-6),
        "exp of the stored log-scale"
    );
    assert!(
        first.rotation.abs_diff_eq(Quat::IDENTITY, 1e-6),
        "rot_0 is the real part and the quaternion is normalized"
    );

    assert!(
        (second.opacity - 0.9).abs() < 1e-5,
        "sigmoid(ln 9) = 0.9, got {}",
        second.opacity
    );
    assert!(second.rotation.abs_diff_eq(Quat::from_rotation_z(PI), 1e-6));
}

#[test]
fn trainer_ply_round_trips_and_also_reads_as_a_plain_point_cloud() {
    let cloud = sample_cloud();
    let bytes = cloud.to_ply_bytes();
    let restored = parse_ply_splats(&bytes).unwrap();
    assert_close(&restored, &cloud, 1e-4);
    for (restored, original) in restored.splats.iter().zip(&cloud.splats) {
        assert_eq!(restored.position, original.position);
    }

    // Fully opaque and fully transparent splats keep finite logits.
    let extremes = GaussianSplatCloud::from_splats(vec![
        GaussianSplat::new(Vec3::ZERO, Vec3::ONE, Quat::IDENTITY).with_opacity(1.0),
        GaussianSplat::new(Vec3::ONE, Vec3::ONE, Quat::IDENTITY).with_opacity(0.0),
    ]);
    let restored = parse_ply_splats(&extremes.to_ply_bytes()).unwrap();
    assert_close(&restored, &extremes, 1e-4);

    let points = parse_ply(&bytes).unwrap();
    assert_eq!(points.positions.len(), cloud.len());
    assert_eq!(points.positions[0], cloud.splats[0].position);
    assert!(
        points.colors.is_empty(),
        "f_dc_* are not plain vertex colors"
    );
}

#[test]
fn optional_properties_default_and_plain_point_clouds_are_refused() {
    let minimal = "ply\nformat ascii 1.0\nelement camera 1\nproperty float fov\n\
                   element vertex 1\nproperty float x\nproperty float y\nproperty float z\n\
                   property float scale_0\nproperty float scale_1\nproperty float scale_2\n\
                   property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\n\
                   end_header\n0.9\n1 2 3 0 0 0 1 0 0 0\n";
    let cloud = parse_ply_splats(minimal.as_bytes()).unwrap();
    let splat = cloud.splats[0];
    assert_eq!(splat.scale, Vec3::ONE);
    assert!(
        (splat.opacity - 1.0).abs() < f32::EPSILON,
        "no opacity means opaque"
    );
    assert!((splat.color[0] - srgb_channel_to_linear(0.5)).abs() < 1e-6);

    let plain = "ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\nproperty float y\n\
                 property float z\nend_header\n0 0 0\n";
    for source in [plain, "ply\nformat ascii 1.0\nend_header\n"] {
        assert!(matches!(
            parse_ply_splats(source.as_bytes()),
            Err(PlyError::MalformedHeader(reason)) if reason.starts_with("not a Gaussian splat file")
        ));
    }
    assert_eq!(parse_ply_splats(b"RIFF"), Err(PlyError::InvalidMagic));
    assert!(matches!(
        load_splats_from_path("no/such/capture.splat"),
        Err(PlyError::Io(reason)) if reason.contains("capture.splat")
    ));
}

#[test]
fn splats_with_non_finite_geometry_are_dropped() {
    let mut cloud = sample_cloud();
    cloud.splats[1].position.x = f32::NAN;
    assert_eq!(parse_splat(&cloud.to_splat_bytes()).unwrap().len(), 2);
    assert_eq!(parse_ply_splats(&cloud.to_ply_bytes()).unwrap().len(), 2);

    // exp() of a huge stored log-scale overflows to infinity.
    let overflow = "ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\nproperty float y\n\
                    property float z\nproperty float scale_0\nproperty float scale_1\n\
                    property float scale_2\nproperty float rot_0\nproperty float rot_1\n\
                    property float rot_2\nproperty float rot_3\nend_header\n0 0 0 900 0 0 1 0 0 0\n";
    assert!(parse_ply_splats(overflow.as_bytes()).unwrap().is_empty());
}

/// One trainer-style splat with the given opacity logit and `rot_0..3`.
fn stored_splat(opacity: &str, rotation: &str) -> GaussianSplat {
    let source = format!(
        "ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\nproperty float y\n\
         property float z\nproperty float opacity\nproperty float scale_0\n\
         property float scale_1\nproperty float scale_2\nproperty float rot_0\n\
         property float rot_1\nproperty float rot_2\nproperty float rot_3\nend_header\n\
         0 0 0 {opacity} 0 0 0 {rotation}\n"
    );
    let cloud = parse_ply_splats(source.as_bytes()).unwrap();
    assert_eq!(cloud.len(), 1);
    cloud.splats[0]
}

#[test]
fn stored_values_outside_their_range_still_give_a_drawable_splat() {
    // Trained captures occasionally hold such values; a renderer relies on opacity in 0..=1 and
    // a unit rotation, and would draw NaN alpha or a zero covariance otherwise.
    assert_eq!(stored_splat("nan", "1 0 0 0").opacity, 0.0);
    assert_eq!(stored_splat("inf", "1 0 0 0").opacity, 1.0);
    assert_eq!(stored_splat("-inf", "1 0 0 0").opacity, 0.0);

    let half_turn_x = Quat::from_rotation_x(PI);
    // Squaring 1e30 overflows and squaring 1e-7 falls below any sensible threshold, yet both
    // quaternions have a clear direction.
    for rotation in ["1e30 0 0 0", "3e19 3e19 0 0", "0 1e-7 0 0", "0 1e-30 0 0"] {
        let splat = stored_splat("0", rotation);
        assert!(
            (splat.rotation.length() - 1.0).abs() < 1e-6,
            "{rotation}: {:?}",
            splat.rotation
        );
    }
    assert!(
        stored_splat("0", "0 1e-7 0 0")
            .rotation
            .abs_diff_eq(half_turn_x, 1e-6)
    );
    assert!(
        stored_splat("0", "1e30 0 0 0")
            .rotation
            .abs_diff_eq(Quat::IDENTITY, 1e-6)
    );
    let diagonal = stored_splat("0", "3e19 3e19 0 0").rotation;
    assert!(diagonal.abs_diff_eq(Quat::from_rotation_x(PI / 2.0), 1e-6));
    // No direction at all: the identity.
    assert_eq!(stored_splat("0", "0 0 0 0").rotation, Quat::IDENTITY);
    for rotation in [
        "nan 1 0 0",
        "1 nan 0 0",
        "1 0 0 nan",
        "inf 0 0 0",
        "1 -inf 0 0",
    ] {
        assert_eq!(
            stored_splat("0", rotation).rotation,
            Quat::IDENTITY,
            "{rotation}"
        );
    }
    // The largest component is found by magnitude: a quaternion with no positive component is
    // as valid as any other.
    assert!(
        stored_splat("0", "0 -1 0 0")
            .rotation
            .abs_diff_eq(-half_turn_x, 1e-6)
    );
}

#[test]
fn band_zero_color_uses_the_reference_constant() {
    // 0.5 + C0 with C0 = 1 / (2·√π) = 0.2820948: a literal, so a wrong constant cannot hide
    // behind expectations derived from it.
    assert!((SH_C0 - 0.282_094_8).abs() < 1e-7);
    let source = "ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\nproperty float y\n\
                  property float z\nproperty float f_dc_0\nproperty float f_dc_1\n\
                  property float f_dc_2\nproperty float scale_0\nproperty float scale_1\n\
                  property float scale_2\nproperty float rot_0\nproperty float rot_1\n\
                  property float rot_2\nproperty float rot_3\nend_header\n\
                  0 0 0 1 -1 0 0 0 0 1 0 0 0\n";
    let splat = parse_ply_splats(source.as_bytes()).unwrap().splats[0];
    assert!((splat.color[0] - srgb_channel_to_linear(0.782_094_8)).abs() < 1e-6);
    assert!((splat.color[1] - srgb_channel_to_linear(0.217_905_2)).abs() < 1e-6);
}

#[test]
fn a_splat_file_whose_first_bytes_spell_ply_is_still_read_as_splat_records() {
    // x = 0.9743109 is stored as the bytes `p l y ?`.
    let mut cloud = sample_cloud();
    cloud.splats.truncate(1);
    cloud.splats[0].position.x = f32::from_le_bytes(*b"ply?");
    let bytes = cloud.to_splat_bytes();
    assert!(bytes.starts_with(b"ply"));
    assert_eq!(super::parse_splats_by_content(&bytes).unwrap().len(), 1);
    // Every magic line the PLY parser accepts still selects the PLY reader.
    let ply = sample_cloud().to_ply_bytes();
    assert!(ply.starts_with(b"ply\n"));
    for magic in ["ply\n", "ply\r\n", "ply \n", "ply\t\r\n"] {
        let file = [magic.as_bytes(), &ply[4..]].concat();
        assert_eq!(parse_ply_splats(&file).unwrap().len(), 3, "{magic:?}");
        assert_eq!(
            super::parse_splats_by_content(&file).unwrap().len(),
            3,
            "{magic:?}"
        );
    }
}

#[test]
fn covariance_stretches_along_the_rotated_axes() {
    let close = |a: Mat3, b: Mat3| a.abs_diff_eq(b, 1e-5);
    let scale = Vec3::new(1.0, 2.0, 3.0);

    let aligned = GaussianSplat::new(Vec3::ZERO, scale, Quat::IDENTITY);
    assert!(close(
        aligned.covariance(),
        Mat3::from_diagonal(Vec3::new(1.0, 4.0, 9.0))
    ));

    // A quarter turn about Z swaps the X and Y variances.
    let turned = GaussianSplat::new(Vec3::ZERO, scale, Quat::from_rotation_z(FRAC_PI_2));
    assert!(close(
        turned.covariance(),
        Mat3::from_diagonal(Vec3::new(4.0, 1.0, 9.0))
    ));

    let tilted = GaussianSplat::new(Vec3::ZERO, scale, Quat::from_rotation_x(0.6)).covariance();
    assert!(close(tilted, tilted.transpose()), "covariance is symmetric");
    assert!(
        (tilted.determinant() - 36.0).abs() < 1e-3,
        "rotation preserves volume"
    );
    assert!((aligned.mean_scale() - 6.0f32.cbrt()).abs() < 1e-6);
}

#[test]
fn depth_sort_orders_far_to_near_for_any_camera() {
    let splats = (0..5000)
        .map(|i| {
            let p = Vec3::new(hash(i, 1), hash(i, 2), hash(i, 3)) * 40.0 - 20.0;
            GaussianSplat::new(p, Vec3::splat(0.1), Quat::IDENTITY)
        })
        .collect();
    let cloud = GaussianSplatCloud::from_splats(splats);
    let mut sorter = SplatDepthSorter::new();

    for (eye, target) in [
        (Vec3::new(0.0, 0.0, 60.0), Vec3::ZERO),
        (Vec3::new(35.0, 12.0, -8.0), Vec3::new(1.0, -2.0, 3.0)),
        (Vec3::new(0.5, 0.5, 0.5), Vec3::new(-4.0, 9.0, 2.0)),
    ] {
        let camera = PerspectiveCamera::new(0.8, 1.5, 0.1, 500.0).look_at(eye, target);
        let view = camera.view_matrix();
        let order = sorter.sort(&cloud, &view).to_vec();

        let mut seen = vec![false; cloud.len()];
        for &index in &order {
            assert!(!std::mem::replace(&mut seen[index as usize], true));
        }
        assert!(seen.iter().all(|&s| s), "the order is a permutation");

        let distance = |index: u32| {
            let position = cloud.splats[index as usize].position;
            -view.transform_point3(position).z
        };
        for pair in order.windows(2) {
            assert!(
                // The sorter and this check sum the same products in a different order.
                distance(pair[0]) >= distance(pair[1]) - 1e-4,
                "splat {} is drawn before the farther splat {}",
                pair[0],
                pair[1]
            );
        }
    }
}

#[test]
fn depth_sort_is_stable_reusable_and_total() {
    let at = |z: f32| GaussianSplat::new(Vec3::new(0.0, 0.0, z), Vec3::ONE, Quat::IDENTITY);
    let mut sorter = SplatDepthSorter::new();

    // Looking down -Z from the origin: z = -9 is farthest; ties keep cloud order; splats behind
    // the camera (positive z) sort as nearest.
    let cloud = GaussianSplatCloud::from_splats(vec![
        at(-1.0),
        at(-9.0),
        at(4.0),
        at(-1.0),
        at(-0.0),
        at(0.0),
    ]);
    assert_eq!(sorter.sort(&cloud, &Mat4::IDENTITY), [1, 0, 3, 4, 5, 2]);

    // A smaller cloud afterwards does not see stale entries.
    let small = GaussianSplatCloud::from_splats(vec![at(-2.0), at(-3.0)]);
    assert_eq!(sorter.sort(&small, &Mat4::IDENTITY), [1, 0]);
    assert!(
        sorter
            .sort(&GaussianSplatCloud::new(), &Mat4::IDENTITY)
            .is_empty()
    );

    // Extreme and non-finite depths still produce every index exactly once.
    let depths = [
        f32::NAN,
        f32::INFINITY,
        -1e30,
        1e-40,
        f32::NEG_INFINITY,
        0.5,
    ];
    assert_eq!(sorter.sort_by_depth(depths.into_iter()), [0, 4, 2, 3, 5, 1]);
}

#[test]
fn point_preview_uses_color_opacity_and_mean_extent() {
    let cloud = sample_cloud();
    let points = cloud.to_points(PointsMaterial::new([1.0; 3], 1.0));
    assert_eq!(points.positions.len(), 3);
    assert_eq!(points.positions[1], cloud.splats[1].position);
    assert_eq!(
        points.colors[0].map(f32::to_bits),
        [1.0f32, 0.25, 0.0, 0.8].map(f32::to_bits)
    );
    // Scale (2, 0.01, 0.5) has a mean of cbrt(0.01); the disc spans four of those.
    assert!((points.sizes[1] - 4.0 * 0.01f32.cbrt()).abs() < 1e-5);
    assert!((points.sizes[2] - 4.0).abs() < 1e-6);

    let aabb = cloud.aabb().unwrap();
    assert_eq!(aabb.min, Vec3::new(-4.5, 0.0, 0.0));
    assert_eq!(aabb.max, Vec3::new(1.0, 2.0, 3.0));
    assert!(GaussianSplatCloud::new().aabb().is_none());
}

#[test]
fn sorting_bare_positions_matches_sorting_the_cloud() {
    let cloud = GaussianSplatCloud::from_splats(
        (0..500)
            .map(|i| {
                let p = Vec3::new(hash(i, 1), hash(i, 2), hash(i, 3)) * 20.0 - Vec3::splat(10.0);
                GaussianSplat::new(p, Vec3::splat(0.1), Quat::IDENTITY)
            })
            .collect(),
    );
    let positions: Vec<Vec3> = cloud.splats.iter().map(|s| s.position).collect();
    let view = PerspectiveCamera::new(0.8, 1.5, 0.1, 100.0)
        .look_at(Vec3::new(3.0, 7.0, -12.0), Vec3::ZERO)
        .view_matrix();

    let mut sorter = SplatDepthSorter::new();
    let from_cloud = sorter.sort(&cloud, &view).to_vec();
    assert_eq!(sorter.sort_positions(&positions, &view), from_cloud);
    assert!(sorter.sort_positions(&[], &view).is_empty());
}
