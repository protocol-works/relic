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
    let mesh = tube_mesh(&path, 4, 0.5, 16, false, true);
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
    let mesh = tube_mesh(&path, 2, 0.25, 12, false, false);
    assert_well_formed(&mesh);
    assert_faces_match_normals(&mesh);
    assert_eq!(mesh.vertices.len(), 3 * 13);
    assert_eq!(
        boundary_edge_count(&mesh),
        24,
        "one open rim of 12 edges per end"
    );

    let Geometry::Custom(open) = TubeGeometry::open(&path, 2, 0.25, 12) else {
        panic!("tubes are custom meshes");
    };
    assert_eq!(*open, mesh);
    let Geometry::Custom(capped) = TubeGeometry::new(&path, 2, 0.25, 12, false) else {
        panic!("tubes are custom meshes");
    };
    assert_watertight(&capped);
}

#[test]
fn closed_tube_around_a_circle_is_a_torus() {
    let mesh = tube_mesh(&Ring { radius: 2.0 }, 128, 0.5, 24, true, true);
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
    let mesh = tube_mesh(&s_curve, tubular as u32, 0.2, radial as u32, false, true);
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
    let mesh = tube_mesh(&knot, 96, 0.15, 10, true, false);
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
    let huge = tube_mesh(&path, 1_000_000, 1.0, 1_000, false, true);
    assert!(huge.vertices.len() <= usize::from(u16::MAX));
    assert!(huge.vertices.len() > 60_000);
    assert_watertight(&huge);

    let tiny = tube_mesh(&path, 0, 0.5, 0, false, true);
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
    let mesh = lathe_mesh(&profile, 32, 0.0, TAU);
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
    let Geometry::Custom(shared) = LatheGeometry::new(&profile, 32) else {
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
    let mesh = lathe_mesh(&profile, 48, 0.0, TAU);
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
    let mesh = lathe_mesh(&profile, 16, 0.0, PI);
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

    let Geometry::Custom(shared) = LatheGeometry::partial(&profile, 16, 0.0, PI) else {
        panic!("lathes are custom meshes");
    };
    assert_eq!(*shared, mesh);
}

#[test]
fn lathe_sanitizes_degenerate_profiles() {
    assert!(lathe_mesh(&[], 16, 0.0, TAU).is_empty());
    assert!(lathe_mesh(&[Vec2::ONE], 16, 0.0, TAU).is_empty());
    assert!(lathe_mesh(&[Vec2::ONE, Vec2::ONE], 16, 0.0, TAU).is_empty());

    // Negative radii clamp onto the axis, repeats collapse, and too few segments clamp up.
    let profile = [
        Vec2::new(-3.0, 0.0),
        Vec2::new(1.0, 0.0),
        Vec2::new(1.0, 0.0),
        Vec2::new(0.0, 1.5),
    ];
    let cone = lathe_mesh(&profile, 1, 0.0, TAU);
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
    let mesh = lathe_mesh(&profile, 1_000_000, 0.0, TAU);
    assert!(mesh.vertices.len() <= usize::from(u16::MAX));
    assert!(mesh.vertices.len() > 30_000);
    assert_watertight(&mesh);
}
