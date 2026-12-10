use std::f32::consts::{PI, TAU};

use glam::{Vec2, Vec3};

use super::*;
use crate::camera::Ray;
use crate::curve::{CatmullRomCurve3, CubicBezierCurve3, LineCurve3};
use crate::mesh_tests::{
    assert_close, assert_faces_match_normals, assert_watertight, assert_well_formed,
    boundary_edge_count, signed_volume,
};

fn assert_closed_solid(mesh: &MeshData) {
    assert_well_formed(mesh);
    assert_faces_match_normals(mesh);
    assert_watertight(mesh);
    assert!(signed_volume(mesh) > 0.0, "faces must wind outward");
}

/// Area of a regular `sides`-gon inscribed in a circle of `radius`.
fn polygon_area(radius: f32, sides: u32) -> f32 {
    0.5 * sides as f32 * radius * radius * (TAU / sides as f32).sin()
}

#[derive(Debug)]
struct Ring {
    radius: f32,
}

impl Curve<Vec3> for Ring {
    fn point(&self, t: f32) -> Vec3 {
        let (sin, cos) = (t * TAU).sin_cos();
        Vec3::new(cos, sin, 0.0) * self.radius
    }
}

#[test]
fn straight_capped_tube_is_a_closed_prism() {
    let path = LineCurve3::new(Vec3::new(0.0, -1.0, 0.0), Vec3::new(0.0, 2.0, 0.0));
    let mesh = tube_mesh(
        &path,
        &TubeOptions::new(0.5)
            .with_tubular_segments(4)
            .with_radial_segments(16),
    );
    assert_closed_solid(&mesh);
    assert_eq!(mesh.vertices.len(), 5 * 17 + 2 * 18);
    assert_close(signed_volume(&mesh), polygon_area(0.5, 16) * 3.0, 1e-4);
    let aabb = mesh.local_aabb().expect("bounds");
    assert_close(aabb.min.y, -1.0, 1e-5);
    assert_close(aabb.max.y, 2.0, 1e-5);

    for v in &mesh.vertices {
        let (pos, n) = (Vec3::from(v.pos), Vec3::from(v.normal));
        if n.y.abs() < 0.5 {
            let radial = Vec3::new(pos.x, 0.0, pos.z).normalize();
            assert!(n.dot(radial) > 0.9999, "side normals are radial");
        } else {
            assert_close(n.y.abs(), 1.0, 1e-5);
            assert_close(n.y.signum(), if pos.y > 0.0 { 1.0 } else { -1.0 }, 0.0);
        }
    }
}

#[test]
fn open_ended_tube_leaves_two_boundary_loops() {
    let path = LineCurve3::new(Vec3::ZERO, Vec3::X);
    let mesh = tube_mesh(
        &path,
        &TubeOptions::new(0.25)
            .with_tubular_segments(2)
            .with_radial_segments(12)
            .with_capped(false),
    );
    assert_well_formed(&mesh);
    assert_faces_match_normals(&mesh);
    assert_eq!(mesh.vertices.len(), 3 * 13);
    assert_eq!(
        boundary_edge_count(&mesh),
        24,
        "one open rim of 12 edges per end"
    );

    let Geometry::Custom(open) = TubeGeometry::new(
        &path,
        &TubeOptions::new(0.25)
            .with_tubular_segments(2)
            .with_radial_segments(12)
            .with_capped(false),
    ) else {
        panic!("tubes are custom meshes");
    };
    assert_eq!(*open, mesh);
    let Geometry::Custom(capped) = TubeGeometry::new(
        &path,
        &TubeOptions::new(0.25)
            .with_tubular_segments(2)
            .with_radial_segments(12),
    ) else {
        panic!("tubes are custom meshes");
    };
    assert_watertight(&capped);
}

#[test]
fn closed_tube_around_a_circle_is_a_torus() {
    let mesh = tube_mesh(
        &Ring { radius: 2.0 },
        &TubeOptions::new(0.5)
            .with_tubular_segments(128)
            .with_radial_segments(24)
            .with_closed(true),
    );
    assert_closed_solid(&mesh);
    assert_eq!(mesh.vertices.len(), 129 * 25, "closed tubes carry no caps");
    let torus = 2.0 * PI * PI * 2.0 * 0.25;
    let volume = signed_volume(&mesh);
    assert!(
        volume < torus && volume > torus * 0.98,
        "volume {volume} vs {torus}"
    );

    for v in &mesh.vertices {
        let (pos, n) = (Vec3::from(v.pos), Vec3::from(v.normal));
        let spine = Vec3::new(pos.x, pos.y, 0.0).normalize() * 2.0;
        assert!(
            n.dot((pos - spine).normalize()) > 0.999,
            "normals point away from the spine"
        );
    }

    let ray = Ray {
        origin: Vec3::new(2.0, 0.0, 5.0),
        dir: Vec3::NEG_Z,
    };
    let hit = mesh.raycast(&ray).expect("ray hits the top of the tube");
    assert_close(hit.point.z, 0.5, 2e-3);
}

#[test]
fn tubes_do_not_twist_through_inflections() {
    let s_curve = CubicBezierCurve3::new(
        Vec3::new(-2.0, 0.0, 0.0),
        Vec3::new(0.0, 3.0, 0.0),
        Vec3::new(0.0, -3.0, 0.0),
        Vec3::new(2.0, 0.0, 0.0),
    );
    let (tubular, radial) = (60_usize, 8_usize);
    let mesh = tube_mesh(
        &s_curve,
        &TubeOptions::new(0.2)
            .with_tubular_segments(tubular as u32)
            .with_radial_segments(radial as u32),
    );
    assert_closed_solid(&mesh);
    // The first spoke of every ring keeps pointing the same way relative to its neighbor.
    for ring in 0..tubular {
        let a = Vec3::from(mesh.vertices[ring * (radial + 1)].normal);
        let b = Vec3::from(mesh.vertices[(ring + 1) * (radial + 1)].normal);
        assert!(a.dot(b) > 0.9, "ring {ring} twisted: {a} vs {b}");
    }
}

#[test]
fn closed_tube_along_a_space_knot_is_seamless() {
    let knot = CatmullRomCurve3::new(vec![
        Vec3::new(1.5, 0.0, 0.0),
        Vec3::new(0.0, 0.8, 1.5),
        Vec3::new(-1.5, 0.0, 0.0),
        Vec3::new(0.0, -0.8, -1.5),
    ])
    .with_closed(true);
    let mesh = tube_mesh(
        &knot,
        &TubeOptions::new(0.15)
            .with_tubular_segments(96)
            .with_radial_segments(10)
            .with_closed(true)
            .with_capped(false),
    );
    assert_closed_solid(&mesh);
    assert_close(
        signed_volume(&mesh),
        polygon_area(0.15, 10) * knot.length(),
        2e-2,
    );
}

#[test]
fn tube_resolution_is_clamped_to_fit_u16_indices() {
    let path = LineCurve3::new(Vec3::ZERO, Vec3::Z);
    let huge = tube_mesh(
        &path,
        &TubeOptions::new(1.0)
            .with_tubular_segments(1_000_000)
            .with_radial_segments(1_000),
    );
    assert!(huge.vertices.len() <= usize::from(u16::MAX));
    assert!(huge.vertices.len() > 60_000);
    assert_watertight(&huge);

    let tiny = tube_mesh(
        &path,
        &TubeOptions::new(0.5)
            .with_tubular_segments(0)
            .with_radial_segments(0),
    );
    assert_closed_solid(&tiny);
    assert_eq!(
        tiny.vertices.len(),
        2 * 4 + 2 * 5,
        "clamped up to one segment of three sides"
    );
}

#[test]
fn lathed_rectangle_is_a_hard_edged_cylinder() {
    let profile = [
        Vec2::new(0.0, 0.0),
        Vec2::new(1.0, 0.0),
        Vec2::new(1.0, 2.0),
        Vec2::new(0.0, 2.0),
    ];
    let mesh = lathe_mesh(&profile, &LatheOptions::new(32));
    assert_closed_solid(&mesh);
    assert_close(signed_volume(&mesh), polygon_area(1.0, 32) * 2.0, 1e-4);
    // Three profile edges x two rows each (all corners are 90° creases) x 33 meridians.
    assert_eq!(mesh.vertices.len(), 6 * 33);
    // Each cap is a fan of 32 triangles; the wall is 32 quads.
    assert_eq!(mesh.triangle_count(), 32 + 64 + 32);

    for v in &mesh.vertices {
        let (pos, n) = (Vec3::from(v.pos), Vec3::from(v.normal));
        if n.y.abs() > 0.5 {
            assert_close(n.y, if pos.y > 1.0 { 1.0 } else { -1.0 }, 1e-6);
        } else if pos.x.hypot(pos.z) > 0.5 {
            assert!(n.dot(Vec3::new(pos.x, 0.0, pos.z).normalize()) > 0.9999);
        }
    }
    let Geometry::Custom(shared) = LatheGeometry::new(&profile, &LatheOptions::new(32)) else {
        panic!("lathes are custom meshes");
    };
    assert_eq!(*shared, mesh);
}

#[test]
fn lathed_semicircle_is_a_smooth_sphere() {
    let stacks = 24;
    let profile: Vec<Vec2> = (0..=stacks)
        .map(|i| {
            let angle = -PI / 2.0 + i as f32 / stacks as f32 * PI;
            let (sin, cos) = angle.sin_cos();
            // Pin the poles exactly onto the axis.
            Vec2::new(if i == 0 || i == stacks { 0.0 } else { cos }, sin)
        })
        .collect();
    let mesh = lathe_mesh(&profile, &LatheOptions::new(48));
    assert_closed_solid(&mesh);
    assert_eq!(
        mesh.vertices.len(),
        25 * 49,
        "one shared row per smooth profile point"
    );
    let sphere = 4.0 / 3.0 * PI;
    let volume = signed_volume(&mesh);
    assert!(volume < sphere && volume > sphere * 0.98);
    for v in &mesh.vertices {
        let (pos, n) = (Vec3::from(v.pos), Vec3::from(v.normal));
        assert!(
            n.dot(pos.normalize()) > 0.99,
            "sphere normals are radial: {n} at {pos}"
        );
    }
}

#[test]
fn partial_lathe_sweeps_from_plus_z_toward_plus_x() {
    let profile = [Vec2::new(0.5, 0.0), Vec2::new(1.0, 1.0)];
    let mesh = lathe_mesh(&profile, &LatheOptions::new(16).with_arc(0.0, PI));
    assert_well_formed(&mesh);
    assert_faces_match_normals(&mesh);
    assert!(
        boundary_edge_count(&mesh) > 0,
        "a half turn is an open surface"
    );
    assert!(
        mesh.vertices.iter().all(|v| v.pos[0] >= -1e-6),
        "half turn stays on +X"
    );
    let first = Vec3::from(mesh.vertices[0].pos);
    assert!(
        (first - Vec3::new(0.0, 0.0, 0.5)).length() < 1e-6,
        "sweep starts on +Z"
    );
    assert_eq!(mesh.vertices.len(), 2 * 17);
    assert_eq!(mesh.vertices[0].uv, [0.0, 0.0]);
    assert_eq!(mesh.vertices[2 * 17 - 1].uv, [1.0, 1.0]);

    let Geometry::Custom(shared) =
        LatheGeometry::new(&profile, &LatheOptions::new(16).with_arc(0.0, PI))
    else {
        panic!("lathes are custom meshes");
    };
    assert_eq!(*shared, mesh);
}

#[test]
fn lathe_sanitizes_degenerate_profiles() {
    assert!(lathe_mesh(&[], &LatheOptions::new(16)).is_empty());
    assert!(lathe_mesh(&[Vec2::ONE], &LatheOptions::new(16)).is_empty());
    assert!(lathe_mesh(&[Vec2::ONE, Vec2::ONE], &LatheOptions::new(16)).is_empty());

    // Negative radii clamp onto the axis, repeats collapse, and too few segments clamp up.
    let profile = [
        Vec2::new(-3.0, 0.0),
        Vec2::new(1.0, 0.0),
        Vec2::new(1.0, 0.0),
        Vec2::new(0.0, 1.5),
    ];
    let cone = lathe_mesh(&profile, &LatheOptions::new(1));
    assert_closed_solid(&cone);
    assert_close(signed_volume(&cone), polygon_area(1.0, 3) * 1.5 / 3.0, 1e-4);
}

#[test]
fn lathe_resolution_is_clamped_to_fit_u16_indices() {
    let profile: Vec<Vec2> = (0..=40_000)
        .map(|i| {
            let t = i as f32 / 40_000.0;
            Vec2::new((t * PI).sin(), t)
        })
        .collect();
    let mesh = lathe_mesh(&profile, &LatheOptions::new(1_000_000));
    assert!(mesh.vertices.len() <= usize::from(u16::MAX));
    assert!(mesh.vertices.len() > 30_000);
    assert_watertight(&mesh);
}

#[test]
fn tube_caps_map_the_disc_onto_the_unit_square() {
    let path = LineCurve3::new(Vec3::ZERO, Vec3::new(0.0, 0.0, 2.0));
    let mesh = tube_mesh(&path, &TubeOptions::new(0.5).with_radial_segments(16));
    let cap: Vec<&Vertex> = mesh
        .vertices
        .iter()
        .filter(|v| v.normal[2] > 0.999)
        .collect();
    assert_eq!(cap.len(), 16 + 2);
    assert_eq!(
        cap[0].uv,
        [0.5, 0.5],
        "the hub sits in the middle of the texture"
    );
    for rim in &cap[1..] {
        let uv = Vec2::from(rim.uv) - Vec2::splat(0.5);
        assert_close(uv.length(), 0.5, 1e-5);
        // The texture is laid flat on the cap: UV offsets follow the rim's own direction.
        let across = Vec2::new(rim.pos[0], rim.pos[1]) / 0.5;
        assert!(
            uv.normalize().dot(across).abs() > 0.999
                || uv.normalize().perp_dot(across).abs() > 0.999
        );
    }
}

#[test]
fn tube_options_default_to_three_js_parameters() {
    let options = TubeOptions::default();
    assert_eq!(options, TubeOptions::new(1.0));
    assert_eq!((options.tubular_segments, options.radial_segments), (64, 8));
    assert!(options.capped && !options.closed);
    assert_eq!(options.with_radius(2.0).radius, 2.0);
}

#[test]
fn lathe_sweeps_backward_for_a_negative_arc_and_ignores_non_finite_input() {
    let profile = [Vec2::new(0.5, 0.0), Vec2::new(1.0, 1.0)];
    // A quarter turn back from +X covers the same surface as a quarter turn forward from +Z.
    let forward = lathe_mesh(&profile, &LatheOptions::new(8).with_arc(0.0, PI / 2.0));
    let backward = lathe_mesh(
        &profile,
        &LatheOptions::new(8).with_arc(PI / 2.0, -PI / 2.0),
    );
    assert_eq!(forward.vertices.len(), backward.vertices.len());
    for (a, b) in forward.vertices.iter().zip(&backward.vertices) {
        assert!((Vec3::from(a.pos) - Vec3::from(b.pos)).length() < 1e-5);
    }
    assert_eq!(forward.indices, backward.indices);

    let default = lathe_mesh(&profile, &LatheOptions::default());
    let sanitized = lathe_mesh(
        &[profile[0], Vec2::new(f32::NAN, 0.5), profile[1]],
        &LatheOptions::default()
            .with_arc(f32::NAN, f32::INFINITY)
            .with_crease_angle(f32::NAN),
    );
    assert_eq!(sanitized, default);
    assert_eq!(default.vertices.len(), 2 * 33, "32 steps by default");
    for arc in [f32::NAN, f32::NEG_INFINITY] {
        let options = LatheOptions::default().with_arc(0.0, arc);
        assert_eq!(lathe_mesh(&profile, &options), default);
    }
}

#[test]
fn tube_falls_back_to_a_unit_radius_for_a_non_finite_one() {
    let path = LineCurve3::new(Vec3::ZERO, Vec3::Y);
    let unit = tube_mesh(&path, &TubeOptions::new(1.0));
    for radius in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert_eq!(tube_mesh(&path, &TubeOptions::new(radius)), unit);
    }
}

#[test]
fn lathe_crease_angle_decides_which_profile_corners_stay_sharp() {
    // A 45 degree bend in the profile: hard under the default 30 degree crease, smooth at 60.
    let profile = [
        Vec2::new(1.0, 0.0),
        Vec2::new(1.0, 1.0),
        Vec2::new(2.0, 2.0),
    ];
    let hard = lathe_mesh(&profile, &LatheOptions::new(8));
    let smooth = lathe_mesh(
        &profile,
        &LatheOptions::new(8).with_crease_angle(60.0_f32.to_radians()),
    );
    assert_eq!(
        hard.vertices.len(),
        4 * 9,
        "the bend is split into two rows"
    );
    assert_eq!(smooth.vertices.len(), 3 * 9, "the bend shares one row");
}
