use std::f32::consts::{PI, TAU};

use glam::{Vec2, Vec3};

use super::*;
use crate::camera::Ray;
use crate::curve::{CatmullRomCurve3, CubicBezierCurve3, LineCurve3};
use crate::mesh_tests::{
    assert_close, assert_faces_match_normals, assert_watertight, assert_well_formed, signed_volume,
};
use crate::shape::Path2D;
use crate::{Mesh, PerspectiveCamera, Scene, StandardMaterial};

fn assert_closed_solid(mesh: &MeshData) {
    assert_well_formed(mesh);
    assert_faces_match_normals(mesh);
    assert_watertight(mesh);
    assert!(signed_volume(mesh) > 0.0, "faces must wind outward");
}

fn bounds(mesh: &MeshData) -> (Vec3, Vec3) {
    let aabb = mesh.local_aabb().expect("bounds");
    (aabb.min, aabb.max)
}

#[derive(Debug)]
struct Ring {
    radius: f32,
}

impl Curve<Vec3> for Ring {
    fn point(&self, t: f32) -> Vec3 {
        let (sin, cos) = (t * TAU).sin_cos();
        Vec3::new(cos, 0.0, sin) * self.radius
    }
}

#[test]
fn extruded_rectangle_is_a_hard_edged_box() {
    let mesh = extrude_mesh(
        &Shape2D::rect(2.0, 1.0),
        &ExtrudeOptions::default().with_depth(3.0),
    );
    assert_closed_solid(&mesh);
    assert_eq!(
        mesh.vertices.len(),
        24,
        "8 cap + 4 walls x 4 split-normal vertices"
    );
    assert_eq!(mesh.triangle_count(), 12);
    let (min, max) = bounds(&mesh);
    assert!((min - Vec3::new(-1.0, -0.5, 0.0)).length() < 1e-6);
    assert!((max - Vec3::new(1.0, 0.5, 3.0)).length() < 1e-6);
    assert_close(signed_volume(&mesh), 6.0, 1e-5);
    for v in &mesh.vertices {
        let n = Vec3::from(v.normal).abs();
        assert!(
            (n.max_element() - 1.0).abs() < 1e-6,
            "axis-aligned normal, got {n}"
        );
    }
}

#[test]
fn curved_outlines_shade_smoothly_while_caps_stay_flat() {
    let options = ExtrudeOptions::default()
        .with_depth(2.0)
        .with_curve_segments(24);
    let mesh = extrude_mesh(&Shape2D::circle(1.0), &options);
    assert_closed_solid(&mesh);
    let polygon_area = Shape2D::circle(1.0).extract_points(24).area();
    assert_close(signed_volume(&mesh), polygon_area * 2.0, 1e-4);
    assert_close(polygon_area, PI, 5e-3);

    let mut walls = 0;
    for v in &mesh.vertices {
        let (pos, n) = (Vec3::from(v.pos), Vec3::from(v.normal));
        if n.z.abs() > 0.5 {
            assert!(
                (n.z.abs() - 1.0).abs() < 1e-6,
                "cap normals are exactly +-Z"
            );
        } else {
            walls += 1;
            let radial = Vec3::new(pos.x, pos.y, 0.0).normalize();
            assert!(
                n.dot(radial) > 0.9999,
                "wall normal {n} is not radial at {pos}"
            );
        }
    }
    // 48 outline points -> 49 columns (one seam duplicate) x 2 rings.
    assert_eq!(walls, 98);
}

#[test]
fn crease_angle_controls_smooth_versus_faceted_walls() {
    let hexagon = Shape2D::regular_polygon(1.0, 6);
    let faceted = extrude_mesh(&hexagon, &ExtrudeOptions::default());
    let smooth = extrude_mesh(&hexagon, &ExtrudeOptions::default().with_crease_angle(1.2));
    assert_closed_solid(&faceted);
    assert_closed_solid(&smooth);
    // 60° corners exceed the 30° default: 12 split columns vs. 7 shared ones, on 2 rings.
    assert_eq!(faceted.vertices.len(), 12 + 24);
    assert_eq!(smooth.vertices.len(), 12 + 14);
    assert_close(signed_volume(&faceted), signed_volume(&smooth), 1e-6);
}

#[test]
fn holes_are_cut_through_with_inward_facing_walls() {
    let washer = Shape2D::circle(1.0).with_hole(Path2D::circle(Vec2::ZERO, 0.4));
    let options = ExtrudeOptions::default()
        .with_depth(0.5)
        .with_curve_segments(16);
    let mesh = extrude_mesh(&washer, &options);
    assert_closed_solid(&mesh);
    assert_close(
        signed_volume(&mesh),
        washer.extract_points(16).area() * 0.5,
        1e-4,
    );
    for v in &mesh.vertices {
        let (pos, n) = (Vec3::from(v.pos), Vec3::from(v.normal));
        let radius = pos.truncate().length();
        if n.z.abs() < 0.5 && radius < 0.7 {
            assert!(
                n.dot(pos.truncate().extend(0.0)) < 0.0,
                "hole walls face the axis"
            );
        }
    }

    let through = Ray {
        origin: Vec3::new(0.0, 0.0, 5.0),
        dir: Vec3::NEG_Z,
    };
    assert!(
        mesh.raycast(&through).is_none(),
        "a ray down the bore passes through"
    );
    let rim = Ray {
        origin: Vec3::new(0.7, 0.0, 5.0),
        dir: Vec3::NEG_Z,
    };
    let hit = mesh.raycast(&rim).expect("the rim is solid");
    assert!((hit.point.z - 0.5).abs() < 1e-4);
    assert!(hit.normal.z > 0.999);
    assert!(mesh.has_cached_bvh(), "picking goes through the cached BVH");
}

#[test]
fn caps_weld_to_walls_when_holes_align_with_bridges() {
    // Hole edges collinear with the bridges that stitch holes into the outline once produced
    // cap triangles spanning two boundary edges (a T-junction against the wall quads).
    let mut plate = Shape2D::rect(10.0, 4.0);
    for x in [-3.0, 0.0, 3.0] {
        plate.add_hole(Path2D::rect(Vec2::new(x, 0.0), Vec2::splat(2.0)));
    }
    let mesh = extrude_mesh(&plate, &ExtrudeOptions::default().with_depth(0.5));
    assert_closed_solid(&mesh);
    assert_close(signed_volume(&mesh), (40.0 - 12.0) * 0.5, 1e-5);

    // Collinear midpoints along straight outline edges stay welded too.
    let segmented: Vec<Vec2> = (0..4)
        .flat_map(|side| {
            let corner = |i: i32| Vec2::from_angle(i as f32 * std::f32::consts::FRAC_PI_2);
            (0..5).map(move |i| corner(side).lerp(corner(side + 1), i as f32 / 5.0))
        })
        .collect();
    let mesh = extrude_mesh(
        &Shape2D::from_points(&segmented),
        &ExtrudeOptions::default(),
    );
    assert_closed_solid(&mesh);
}

#[test]
fn chamfered_square_matches_its_frustum_volume() {
    let (side, depth, thickness, size) = (2.0_f32, 1.0_f32, 0.25_f32, 0.5_f32);
    let options = ExtrudeOptions::default()
        .with_depth(depth)
        .with_bevel(Bevel::chamfer(thickness, size));
    let mesh = extrude_mesh(&Shape2D::rect(side, side), &options);
    assert_closed_solid(&mesh);

    let (min, max) = bounds(&mesh);
    assert!((min - Vec3::new(-1.5, -1.5, -0.25)).length() < 1e-5);
    assert!((max - Vec3::new(1.5, 1.5, 1.25)).length() < 1e-5);

    let (small, large) = (side * side, (side + 2.0 * size).powi(2));
    let frustum = thickness / 3.0 * (small + large + (small * large).sqrt());
    assert_close(signed_volume(&mesh), large * depth + 2.0 * frustum, 1e-5);

    // Chamfer faces are flat: their normals tilt by the chamfer slope and never blend with the walls.
    let slope = Vec2::new(thickness, size).normalize();
    let tilted = mesh
        .vertices
        .iter()
        .filter(|v| (v.normal[2].abs() - slope.y).abs() < 1e-5)
        .count();
    assert_eq!(
        tilted,
        2 * 4 * 4,
        "two chamfer bands of four faces with four corners each"
    );
}

#[test]
fn rounded_bevel_blends_caps_into_walls() {
    let options = ExtrudeOptions::default()
        .with_depth(1.0)
        .with_curve_segments(16)
        .with_bevel(Bevel::new(0.2, 0.2).with_segments(6));
    let mesh = extrude_mesh(&Shape2D::circle(1.0), &options);
    assert_closed_solid(&mesh);
    let (min, max) = bounds(&mesh);
    assert_close(min.z, -0.2, 1e-5);
    assert_close(max.z, 1.2, 1e-5);
    // Mitered corners push each outline vertex far enough that the *edges* move out by `size`.
    assert_close(max.x, 1.0 + 0.2 / (PI / 32.0).cos(), 1e-4);

    // The rim normal starts along the cap normal and rotates continuously onto the wall normal.
    let mut rim_seen = false;
    for v in &mesh.vertices {
        let (pos, n) = (Vec3::from(v.pos), Vec3::from(v.normal));
        if (pos.z - min.z).abs() < 1e-6 {
            assert!(n.z < -0.999, "back rim normal {n}");
            rim_seen = true;
        }
        if pos.z > 0.0 && pos.z < 1.0 {
            assert!(n.z.abs() < 1e-5, "wall normals are horizontal");
        }
    }
    assert!(rim_seen);

    let volume = signed_volume(&mesh);
    let core = Shape2D::circle(1.0).extract_points(16).area() * 1.4;
    assert!(volume > core && volume < PI * 1.2 * 1.2 * 1.4);
}

#[test]
fn bevel_offset_and_inward_bevels_stay_closed() {
    let star = Shape2D::star(1.0, 0.5, 5);
    for bevel in [
        Bevel::new(0.1, 0.05).with_offset(0.05),
        Bevel::new(0.1, -0.05),
        Bevel::chamfer(0.1, -0.05).with_offset(-0.02),
        Bevel::default().with_segments(0),
    ] {
        let mesh = extrude_mesh(&star, &ExtrudeOptions::default().with_bevel(bevel));
        assert_well_formed(&mesh);
        assert_watertight(&mesh);
        assert!(signed_volume(&mesh) > 0.0, "{bevel:?}");
    }
    assert_eq!(Bevel::default(), Bevel::new(0.2, 0.1));
    assert_eq!(
        ExtrudeOptions::default()
            .with_bevel(Bevel::default())
            .without_bevel(),
        ExtrudeOptions::default()
    );
}

#[test]
fn steps_subdivide_walls_without_changing_the_solid() {
    let shape = Shape2D::rounded_rect(2.0, 1.0, 0.25);
    let coarse = extrude_mesh(&shape, &ExtrudeOptions::default());
    let fine = extrude_mesh(&shape, &ExtrudeOptions::default().with_steps(8));
    assert_closed_solid(&fine);
    assert!(fine.vertices.len() > coarse.vertices.len());
    assert_close(signed_volume(&fine), signed_volume(&coarse), 1e-5);
    let mut heights: Vec<i32> = fine
        .vertices
        .iter()
        .map(|v| (v.pos[2] * 8.0).round() as i32)
        .collect();
    heights.sort_unstable();
    heights.dedup();
    assert_eq!(heights, (0..=8).collect::<Vec<_>>());
}

#[test]
fn side_uvs_run_around_the_outline_and_up_the_profile() {
    let mesh = extrude_mesh(
        &Shape2D::rect(1.0, 1.0),
        &ExtrudeOptions::default().with_bevel(Bevel::new(0.1, 0.1)),
    );
    assert_well_formed(&mesh);
    let walls: Vec<_> = mesh
        .vertices
        .iter()
        .filter(|v| v.normal[2].abs() < 0.999)
        .collect();
    let v_at = |z: f32| {
        walls
            .iter()
            .filter(|v| (v.pos[2] - z).abs() < 1e-5)
            .map(|v| v.uv[1])
            .fold(f32::NAN, f32::max)
    };
    assert!(v_at(0.0) > 0.0 && v_at(0.0) < v_at(1.0) && v_at(1.0) < 1.0);
    let us: Vec<f32> = walls.iter().map(|v| v.uv[0]).collect();
    assert!(us.contains(&0.0) && us.iter().any(|&u| (u - 1.0).abs() < 1e-6));
}

#[test]
fn oversized_requests_degrade_to_fit_u16_indices() {
    let options = ExtrudeOptions::default()
        .with_steps(100_000)
        .with_curve_segments(4_000)
        .with_bevel(Bevel::new(0.1, 0.1).with_segments(10_000));
    let mesh = extrude_mesh(&Shape2D::circle(1.0), &options);
    assert!(mesh.vertices.len() <= usize::from(u16::MAX));
    assert!(
        mesh.vertices.len() > 30_000,
        "budget is used, not abandoned"
    );
    assert_watertight(&mesh);
    assert!(signed_volume(&mesh) > 3.0);

    let path = LineCurve3::new(Vec3::ZERO, Vec3::Z);
    let sweep = SweepOptions::new(1_000_000).with_curve_segments(4_000);
    let swept = extrude_along_mesh(&Shape2D::circle(1.0), &path, &sweep);
    assert!(swept.vertices.len() <= usize::from(u16::MAX));
    assert_watertight(&swept);
}

#[test]
fn degenerate_input_produces_an_empty_mesh() {
    let options = ExtrudeOptions::default();
    assert!(extrude_mesh(&Shape2D::default(), &options).is_empty());
    let line = Shape2D::from_points(&[Vec2::ZERO, Vec2::X, Vec2::X * 2.0]);
    assert!(extrude_mesh(&line, &options).is_empty());
    let path = LineCurve3::new(Vec3::ZERO, Vec3::Z);
    assert!(extrude_along_mesh(&line, &path, &SweepOptions::default()).is_empty());

    // Zero depth is nudged to a sliver rather than emitting collapsed walls.
    let flat = extrude_mesh(&Shape2D::rect(1.0, 1.0), &options.with_depth(0.0));
    assert_eq!(flat.triangle_count(), 12);
    assert!(signed_volume(&flat) > 0.0);
}

#[test]
fn sweeping_along_a_straight_path_matches_a_depth_extrusion() {
    let shape = Shape2D::star(1.0, 0.45, 6).with_hole(Path2D::circle(Vec2::ZERO, 0.2));
    let path = LineCurve3::new(Vec3::new(1.0, 2.0, 3.0), Vec3::new(1.0, 2.0, 7.0));
    let swept = extrude_along_mesh(&shape, &path, &SweepOptions::new(5));
    assert_closed_solid(&swept);
    let options = ExtrudeOptions::default().with_steps(5);
    let depth = extrude_mesh(&shape, &options.with_depth(4.0));
    assert_eq!(swept.vertices.len(), depth.vertices.len());
    assert_close(signed_volume(&swept), signed_volume(&depth), 1e-4);
    let (min, max) = bounds(&swept);
    assert_close(min.z, 3.0, 1e-5);
    assert_close(max.z, 7.0, 1e-5);
}

#[test]
fn sweeping_along_a_curved_path_caps_both_ends_squarely() {
    let path = CubicBezierCurve3::new(
        Vec3::ZERO,
        Vec3::new(0.0, 0.0, 2.0),
        Vec3::new(2.0, 0.0, 2.0),
        Vec3::new(2.0, 0.0, 4.0),
    );
    let options = SweepOptions::new(40);
    let mesh = extrude_along_mesh(&Shape2D::rounded_rect(0.4, 0.2, 0.05), &path, &options);
    assert_closed_solid(&mesh);
    // Pappus: a constant cross-section swept along its centroid encloses area x path length.
    let area = Shape2D::rounded_rect(0.4, 0.2, 0.05)
        .extract_points(12)
        .area();
    assert_close(signed_volume(&mesh), area * path.length(), 2e-3);

    let start_cap = mesh
        .vertices
        .iter()
        .filter(|v| Vec3::from(v.normal).dot(Vec3::NEG_Z) > 0.999)
        .count();
    assert!(start_cap >= 4, "the start cap faces back along the path");

    let Geometry::Custom(shared) =
        ExtrudeGeometry::along(&Shape2D::rounded_rect(0.4, 0.2, 0.05), &path, &options)
    else {
        panic!("extrusions are custom meshes");
    };
    assert_eq!(*shared, mesh);
}

#[test]
fn closed_path_sweeps_join_into_a_seamless_ring() {
    let ring = Ring { radius: 2.0 };
    let options = SweepOptions::new(96)
        .with_curve_segments(8)
        .with_closed(true);
    let mesh = extrude_along_mesh(&Shape2D::circle(0.5), &ring, &options);
    assert_closed_solid(&mesh);
    // Torus volume 2 π² R r², approached from below by the inscribed polygons.
    let torus = 2.0 * PI * PI * 2.0 * 0.25;
    let volume = signed_volume(&mesh);
    assert!(
        volume < torus && volume > torus * 0.97,
        "volume {volume} vs {torus}"
    );
    assert!(
        mesh.vertices
            .iter()
            .all(|v| v.normal[1].abs() < 0.9999 || v.pos[1].abs() > 0.49),
        "no flat end caps on a closed sweep"
    );

    let knot = CatmullRomCurve3::new(vec![
        Vec3::new(1.5, 0.0, 0.0),
        Vec3::new(0.0, 0.8, 1.5),
        Vec3::new(-1.5, 0.0, 0.0),
        Vec3::new(0.0, -0.8, -1.5),
    ])
    .with_closed(true);
    let twisted = extrude_along_mesh(&Shape2D::rect(0.3, 0.15), &knot, &options);
    assert_closed_solid(&twisted);
}

#[test]
fn extruded_meshes_are_pickable_through_the_scene_graph() {
    let mut scene = Scene::new();
    let washer = Shape2D::circle(1.0).with_hole(Path2D::circle(Vec2::ZERO, 0.4));
    let node = scene.add_mesh(
        Mesh::new(
            ExtrudeGeometry::new(&washer, &ExtrudeOptions::default().with_depth(0.5)),
            StandardMaterial::gold(),
        )
        .with_xyz(0.0, 0.0, -0.25),
    );
    let camera =
        PerspectiveCamera::new(0.6, 1.0, 0.1, 50.0).look_at(Vec3::new(0.0, 0.0, 6.0), Vec3::ZERO);

    // Dead center looks straight down the bore and misses; the rim beside it is hit.
    assert!(
        scene
            .pick_screen(&camera, 200.0, 200.0, 400.0, 400.0)
            .is_none()
    );
    let hit = scene
        .pick_screen(&camera, 245.0, 200.0, 400.0, 400.0)
        .expect("the washer rim is under the cursor");
    assert_eq!(hit.tag, node);
    assert!(
        (hit.point.z - 0.25).abs() < 1e-3,
        "front cap at z = 0.25, got {}",
        hit.point
    );
}

#[test]
fn a_plate_with_too_many_holes_keeps_as_many_as_fit() {
    // 60 x 60 square holes need about 86,000 vertices at the lowest resolution, and squares
    // cannot be thinned: the extrusion has to drop holes rather than come back empty.
    let side = 60;
    let mut plate = Shape2D::rect(side as f32 * 2.0, side as f32 * 2.0);
    for i in 0..side {
        for j in 0..side {
            let center = Vec2::new(i as f32, j as f32) * 2.0 - Vec2::splat(side as f32 - 1.0);
            plate.add_hole(Path2D::rect(center, Vec2::splat(1.0)));
        }
    }
    let mesh = extrude_mesh(&plate, &ExtrudeOptions::default());
    assert!(mesh.vertices.len() <= usize::from(u16::MAX));
    assert!(
        mesh.vertices.len() > 60_000,
        "budget is used, not abandoned"
    );
    assert_watertight(&mesh);
    // 24 vertices per square hole (8 cap + 16 wall), as for the outline.
    let holes = mesh.vertices.len() / 24 - 1;
    assert_close(signed_volume(&mesh), 120.0 * 120.0 - holes as f32, 1.0);
}

/// A disc of radius 90 with 60 x 60 holes on a grid of pitch 2, each made by `hole(index, center)`.
fn holed_disc(hole: impl Fn(usize, Vec2) -> Path2D) -> Shape2D {
    let side = 60;
    let mut plate = Shape2D::circle(90.0);
    for i in 0..side {
        for j in 0..side {
            let center = Vec2::new(i as f32, j as f32) * 2.0 - Vec2::splat(side as f32 - 1.0);
            plate.add_hole(hole(i * side + j, center));
        }
    }
    plate
}

#[test]
fn a_round_plate_with_too_many_holes_keeps_its_outline() {
    // 3 600 holes in a disc need far more vertices than fit. The outline could be thinned, but
    // that would save a dozen points where tens of thousands are over: ground down to a
    // triangle it would leave most holes outside the plate. Whatever the holes are made of,
    // the reduction has to come out of them, and the rim stays round.
    let options = ExtrudeOptions::default();
    let rim = extrude_mesh(&Shape2D::circle(90.0), &options);
    let square = |center| Path2D::rect(center, Vec2::splat(1.0));
    let round = |center| Path2D::circle(center, 0.5);
    let plates = [
        ("square holes", holed_disc(|_, center| square(center))),
        ("round holes", holed_disc(|_, center| round(center))),
        (
            "mixed holes",
            holed_disc(|i, center| {
                if i % 2 == 0 {
                    square(center)
                } else {
                    round(center)
                }
            }),
        ),
    ];
    for (name, plate) in plates {
        let mesh = extrude_mesh(&plate, &options);
        assert!(
            mesh.vertices.len() > 50_000,
            "{name}: budget is used, not abandoned"
        );
        assert_closed_solid(&mesh);
        assert_eq!(
            mesh.local_aabb(),
            rim.local_aabb(),
            "{name}: the outline is the full disc"
        );
        // No hole is larger than a unit square, and thousands of them are kept.
        let removed = (signed_volume(&rim) - signed_volume(&mesh)) / options.depth;
        assert!(
            removed > 700.0 && removed < 3_600.0,
            "{name}: {removed} cut out"
        );
    }
}

#[test]
fn back_cap_uvs_are_mirrored_so_textures_read_from_behind() {
    let mesh = extrude_mesh(&Shape2D::rect(2.0, 2.0), &ExtrudeOptions::default());
    let cap_u_at_right_edge = |normal_z: f32| -> f32 {
        let vertex = mesh
            .vertices
            .iter()
            .find(|v| (v.normal[2] - normal_z).abs() < 1e-6 && v.pos[0] > 0.0)
            .expect("cap vertex");
        vertex.uv[0]
    };
    assert_eq!(cap_u_at_right_edge(1.0), 1.0);
    // Seen from behind, +X is on the viewer's left.
    assert_eq!(cap_u_at_right_edge(-1.0), 0.0);
}

#[test]
fn non_finite_options_fall_back_instead_of_poisoning_vertices() {
    let shape = Shape2D::circle(1.0);
    let plain = extrude_mesh(&shape, &ExtrudeOptions::default());
    let options = ExtrudeOptions::default()
        .with_bevel(Bevel::new(f32::NAN, 0.1))
        .with_crease_angle(f32::NAN);
    let mesh = extrude_mesh(&shape, &options);
    assert_closed_solid(&mesh);
    assert_eq!(
        mesh, plain,
        "a NaN bevel is ignored and a NaN crease is the default"
    );

    // A non-finite depth is treated like a zero one: nudged to a sliver.
    let sliver = extrude_mesh(&shape, &ExtrudeOptions::default().with_depth(f32::INFINITY));
    assert_eq!(sliver.vertices.len(), plain.vertices.len());
    assert!(
        sliver
            .vertices
            .iter()
            .all(|v| Vec3::from(v.pos).is_finite())
    );
}

#[test]
fn sweep_options_default_to_a_smooth_open_capped_sweep() {
    let options = SweepOptions::default();
    assert_eq!(options, SweepOptions::new(64));
    assert!(!options.closed);
    assert_eq!(options.with_steps(8).with_crease_angle(0.2).steps, 8);

    // A curved path is followed with the default options, not cut short into one prism.
    let path = CubicBezierCurve3::new(
        Vec3::ZERO,
        Vec3::new(0.0, 0.0, 2.0),
        Vec3::new(2.0, 0.0, 2.0),
        Vec3::new(2.0, 0.0, 4.0),
    );
    let shape = Shape2D::rect(0.2, 0.2);
    let mesh = extrude_along_mesh(&shape, &path, &options);
    assert_closed_solid(&mesh);
    assert_close(signed_volume(&mesh), 0.04 * path.length(), 2e-3);
}
