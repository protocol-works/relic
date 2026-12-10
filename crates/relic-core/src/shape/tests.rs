use std::f32::consts::{PI, TAU};

use glam::{Vec2, Vec3};

use super::columns::{polyline_columns, ring_miters};
use super::*;
use crate::camera::Ray;
use crate::math::hash;
use crate::mesh_tests::{assert_close, assert_well_formed, surface_area};

fn triangle_area(points: &[Vec2], tri: [u32; 3]) -> f32 {
    let [a, b, c] = tri.map(|i| points[i as usize]);
    (b - a).perp_dot(c - a) * 0.5
}

/// Checks a triangulation is counter-clockwise, covers exactly the shape's area, has the
/// combinatorially expected triangle count, and keeps out of every hole.
fn assert_exact_cover(points: &ShapePoints) -> Vec<[u32; 3]> {
    let flat = points.flattened();
    let triangles = points.triangulate();
    let mut total = 0.0;
    for &tri in &triangles {
        let area = triangle_area(&flat, tri);
        assert!(
            area > 0.0,
            "triangle {tri:?} is not counter-clockwise ({area})"
        );
        total += area;
        let centroid = tri.iter().map(|&i| flat[i as usize]).sum::<Vec2>() / 3.0;
        for hole in points.holes() {
            assert!(!contains(hole, centroid), "triangle {tri:?} covers a hole");
        }
    }
    assert_close(total, points.area(), 1e-4);
    assert_eq!(
        triangles.len(),
        points.point_count() + 2 * points.holes().len() - 2,
        "a polygon with n vertices and h holes has n + 2h - 2 triangles"
    );
    triangles
}

/// Even-odd point-in-polygon test.
fn contains(ring: &[Vec2], p: Vec2) -> bool {
    let mut inside = false;
    let mut prev = ring[ring.len() - 1];
    for &cur in ring {
        if (cur.y > p.y) != (prev.y > p.y)
            && p.x < (prev.x - cur.x) * (p.y - cur.y) / (prev.y - cur.y) + cur.x
        {
            inside = !inside;
        }
        prev = cur;
    }
    inside
}

#[test]
fn triangulates_convex_and_concave_polygons_exactly() {
    let square = ShapePoints::new(vec![Vec2::ZERO, Vec2::X, Vec2::ONE, Vec2::Y], Vec::new());
    assert_eq!(assert_exact_cover(&square).len(), 2);
    assert_close(square.area(), 1.0, 1e-6);

    let l_shape = ShapePoints::new(
        vec![
            Vec2::new(0.0, 0.0),
            Vec2::new(2.0, 0.0),
            Vec2::new(2.0, 1.0),
            Vec2::new(1.0, 1.0),
            Vec2::new(1.0, 2.0),
            Vec2::new(0.0, 2.0),
        ],
        Vec::new(),
    );
    assert_close(l_shape.area(), 3.0, 1e-6);
    assert_exact_cover(&l_shape);

    assert_exact_cover(&Shape2D::star(1.0, 0.35, 7).extract_points(1));
}

#[test]
fn triangulation_is_independent_of_input_winding() {
    let ccw = vec![
        Vec2::new(0.0, 0.0),
        Vec2::new(3.0, 0.0),
        Vec2::new(3.0, 3.0),
        Vec2::new(1.5, 1.0),
        Vec2::new(0.0, 3.0),
    ];
    let mut cw = ccw.clone();
    cw.reverse();
    for ring in [ccw, cw] {
        let triangles = triangulate_polygon(&ring, &[]);
        assert_eq!(triangles.len(), 3);
        let total: f32 = triangles.iter().map(|&t| triangle_area(&ring, t)).sum();
        assert_close(total, 6.0, 1e-5);
        assert!(triangles.iter().all(|&t| triangle_area(&ring, t) > 0.0));
    }
}

#[test]
fn bridges_holes_into_the_outer_ring() {
    let frame = Shape2D::rect(4.0, 4.0)
        .with_hole(Path2D::rect(Vec2::ZERO, Vec2::splat(2.0)))
        .extract_points(1);
    assert_close(frame.area(), 12.0, 1e-5);
    assert_eq!(assert_exact_cover(&frame).len(), 8);

    // Holes supplied counter-clockwise are re-oriented, and several holes bridge in sequence.
    let plate = ShapePoints::new(
        vec![
            Vec2::new(0.0, 0.0),
            Vec2::new(10.0, 0.0),
            Vec2::new(10.0, 4.0),
            Vec2::new(0.0, 4.0),
        ],
        vec![
            vec![
                Vec2::new(1.0, 1.0),
                Vec2::new(3.0, 1.0),
                Vec2::new(3.0, 3.0),
                Vec2::new(1.0, 3.0),
            ],
            vec![
                Vec2::new(7.0, 1.0),
                Vec2::new(7.0, 3.0),
                Vec2::new(9.0, 3.0),
                Vec2::new(9.0, 1.0),
            ],
            vec![
                Vec2::new(4.5, 1.5),
                Vec2::new(5.5, 1.5),
                Vec2::new(5.0, 2.5),
            ],
        ],
    );
    assert_close(plate.area(), 40.0 - 4.0 - 4.0 - 0.5, 1e-5);
    assert_exact_cover(&plate);
}

#[test]
fn triangulates_a_dense_grid_of_round_holes() {
    let mut shape = Shape2D::rounded_rect(12.0, 12.0, 1.0);
    for row in 0..5 {
        for col in 0..5 {
            let center = Vec2::new(col as f32 * 2.0 - 4.0, row as f32 * 2.0 - 4.0);
            shape.add_hole(Path2D::circle(center, 0.6));
        }
    }
    let points = shape.extract_points(6);
    assert_eq!(points.holes().len(), 25);
    assert_exact_cover(&points);
}

#[test]
fn triangulates_jagged_pseudo_random_polygons() {
    for seed in 0..40_i32 {
        let corners = 5 + (seed % 23) as usize;
        let ring: Vec<Vec2> = (0..corners)
            .map(|i| {
                let radius = 0.3 + hash(i as i32, seed) * 1.7;
                Vec2::from_angle(i as f32 / corners as f32 * TAU) * radius
            })
            .collect();
        let points = ShapePoints::new(ring, Vec::new());
        assert!(!points.is_empty());
        assert_exact_cover(&points);
    }
}

#[test]
fn spatially_indexed_triangulation_matches_small_ring_behavior() {
    // Rings above the indexing threshold take the Morton-order path; it must cover exactly too.
    for (seed, corners) in [(3, 81_usize), (7, 400), (11, 3_000)] {
        let ring: Vec<Vec2> = (0..corners)
            .map(|i| {
                let radius = 1.0 + hash(i as i32, seed) * 1.5;
                Vec2::from_angle(i as f32 / corners as f32 * TAU) * radius
            })
            .collect();
        let hole: Vec<Vec2> = (0..corners / 4)
            .map(|i| {
                let radius = 0.2 + hash(i as i32, seed + 100) * 0.6;
                Vec2::from_angle(i as f32 / (corners / 4) as f32 * TAU) * radius
            })
            .collect();
        let points = ShapePoints::new(ring, vec![hole]);
        assert_eq!(points.holes().len(), 1);
        assert_exact_cover(&points);
    }
}

#[test]
fn near_collinear_points_do_not_become_sliver_triangles() {
    // Points that are collinear in exact arithmetic but perturbed by f32 rounding.
    let corner = |i: i32| Vec2::from_angle(i as f32 * std::f32::consts::FRAC_PI_2) * 0.7;
    let ring: Vec<Vec2> = (0..4)
        .flat_map(|side| (0..7).map(move |i| corner(side).lerp(corner(side + 1), i as f32 / 7.0)))
        .collect();
    let points = ShapePoints::new(ring, Vec::new());
    let flat = points.flattened();
    for tri in assert_exact_cover(&points) {
        assert!(triangle_area(&flat, tri) > 1e-4, "sliver triangle {tri:?}");
    }
}

#[test]
fn triangulation_keeps_collinear_boundary_points() {
    // Midpoints along straight edges must stay triangle corners so adjoining walls stay welded.
    let ring = vec![
        Vec2::new(0.0, 0.0),
        Vec2::new(1.0, 0.0),
        Vec2::new(2.0, 0.0),
        Vec2::new(2.0, 1.0),
        Vec2::new(2.0, 2.0),
        Vec2::new(1.0, 2.0),
        Vec2::new(0.0, 2.0),
        Vec2::new(0.0, 1.0),
    ];
    let points = ShapePoints::new(ring, Vec::new());
    let triangles = assert_exact_cover(&points);
    let mut used = [false; 8];
    for tri in triangles {
        for i in tri {
            used[i as usize] = true;
        }
    }
    assert!(used.iter().all(|&u| u));
}

#[test]
fn degenerate_rings_yield_nothing() {
    assert!(triangulate_polygon(&[], &[]).is_empty());
    assert!(triangulate_polygon(&[Vec2::ZERO, Vec2::X], &[]).is_empty());
    assert!(ShapePoints::new(vec![Vec2::ZERO, Vec2::X, Vec2::X * 2.0], Vec::new()).is_empty());
    assert!(ShapePoints::new(vec![Vec2::ONE; 5], Vec::new()).is_empty());
    assert!(ShapePoints::default().triangulate().is_empty());
    assert!(ShapePoints::default().bounds().is_none());
    assert!(shape_mesh(&Shape2D::default(), 12).is_empty());

    // A degenerate hole is dropped without disturbing the outer contour.
    let with_sliver = ShapePoints::new(
        vec![Vec2::ZERO, Vec2::X, Vec2::ONE, Vec2::Y],
        vec![vec![Vec2::splat(0.4), Vec2::splat(0.6)]],
    );
    assert!(with_sliver.holes().is_empty());
    assert_eq!(with_sliver.triangulate().len(), 2);
}

#[test]
fn shape_points_normalize_winding_and_closing_duplicates() {
    let clockwise_with_repeat = vec![
        Vec2::new(0.0, 0.0),
        Vec2::new(0.0, 1.0),
        Vec2::new(0.0, 1.0),
        Vec2::new(1.0, 1.0),
        Vec2::new(1.0, 0.0),
        Vec2::new(0.0, 0.0),
    ];
    let hole_ccw = vec![
        Vec2::new(0.25, 0.25),
        Vec2::new(0.75, 0.25),
        Vec2::new(0.75, 0.75),
        Vec2::new(0.25, 0.75),
    ];
    let points = ShapePoints::new(clockwise_with_repeat, vec![hole_ccw]);
    assert_eq!(points.contour().len(), 4);
    assert_eq!(points.point_count(), 8);
    assert!(
        ring_signed_area(points.contour()) > 0.0,
        "contour must be CCW"
    );
    assert!(
        ring_signed_area(&points.holes()[0]) < 0.0,
        "holes must be CW"
    );
    assert_close(points.area(), 0.75, 1e-6);
    assert_eq!(points.bounds(), Some((Vec2::ZERO, Vec2::ONE)));
    assert_eq!(points.rings().count(), 2);
}

#[test]
fn decimation_halves_dense_rings_until_the_budget_fits() {
    let mut points = Shape2D::circle(1.0)
        .with_hole(Path2D::circle(Vec2::ZERO, 0.5))
        .extract_points(64);
    assert_eq!(points.point_count(), 256);
    points.decimate_to(100);
    assert_eq!(points.point_count(), 64);
    assert_exact_cover(&points);

    let mut tiny = Shape2D::rect(1.0, 1.0).extract_points(1);
    tiny.decimate_to(1);
    assert_eq!(
        tiny.point_count(),
        4,
        "rings too small to halve are left intact"
    );
}

#[test]
fn path_commands_chain_into_one_outline() {
    let path = Path2D::new()
        .move_to(Vec2::new(-1.0, 0.0))
        .line_to(Vec2::new(1.0, 0.0))
        .quadratic_to(Vec2::new(2.0, 1.0), Vec2::new(1.0, 2.0))
        .cubic_to(
            Vec2::new(0.5, 3.0),
            Vec2::new(-0.5, 3.0),
            Vec2::new(-1.0, 2.0),
        );
    assert_eq!(path.curve_path().len(), 3);
    assert_eq!(path.cursor(), Vec2::new(-1.0, 2.0));
    assert!(!path.is_closed());
    let closed = path.close();
    assert!(closed.is_closed());
    assert_eq!(closed.curve_path().len(), 4);
    assert_eq!(closed.cursor(), Vec2::new(-1.0, 0.0));
    // Line (1) + quadratic (6) + cubic (6) + closing line (1) chords, minus the repeated start.
    assert_eq!(closed.flatten(6).len(), 15);
    assert!((closed.point(0.0) - Vec2::new(-1.0, 0.0)).length() < 1e-6);
    assert!((closed.length() - closed.curve_path().total_length()).abs() < 1e-6);
    assert!(Path2D::new().is_empty());
    assert!(Path2D::from_points(&[]).is_empty());
}

#[test]
fn moving_the_pen_after_drawing_keeps_the_outline_connected() {
    // A path is one outline, so a later `move_to` draws: flattening, length, and sampling must
    // all agree on where the outline runs.
    let path = Path2D::new()
        .move_to(Vec2::ZERO)
        .line_to(Vec2::X)
        .move_to(Vec2::new(1.0, 3.0))
        .line_to(Vec2::new(5.0, 3.0));
    assert_eq!(path.curve_path().len(), 3);
    assert_eq!(
        path.flatten(1),
        [
            Vec2::ZERO,
            Vec2::X,
            Vec2::new(1.0, 3.0),
            Vec2::new(5.0, 3.0)
        ]
    );
    assert_close(path.length(), 1.0 + 3.0 + 4.0, 1e-5);
    assert!((path.point_at(0.5) - Vec2::new(1.0, 3.0)).length() < 1e-4);

    // Before anything is drawn it only places the pen.
    let start = Path2D::new()
        .move_to(Vec2::ONE)
        .move_to(Vec2::new(2.0, 0.0));
    assert!(start.is_empty());
    assert_eq!(start.cursor(), Vec2::new(2.0, 0.0));
}

#[test]
fn arcs_join_the_pen_with_a_straight_segment() {
    let path = Path2D::new()
        .move_to(Vec2::ZERO)
        .line_to(Vec2::new(1.0, 0.0))
        .arc(Vec2::new(2.0, 1.0), 1.0, PI, PI * 1.5, false);
    // line, joining line to the arc start at (1, 1), then the arc itself.
    assert_eq!(path.curve_path().len(), 3);
    assert!((path.cursor() - Vec2::new(2.0, 0.0)).length() < 1e-5);

    let first = Path2D::new().arc(Vec2::ZERO, 1.0, 0.0, PI, false);
    assert_eq!(
        first.curve_path().len(),
        1,
        "a leading arc needs no joining line"
    );

    let spline = Path2D::new()
        .move_to(Vec2::ZERO)
        .spline_through(&[Vec2::new(1.0, 1.0), Vec2::new(2.0, 0.0)])
        .spline_through(&[]);
    assert_eq!(spline.curve_path().len(), 1);
    assert_eq!(spline.cursor(), Vec2::new(2.0, 0.0));
    assert!((spline.point_at(1.0) - Vec2::new(2.0, 0.0)).length() < 1e-4);
}

#[test]
fn primitive_shapes_have_their_analytic_areas() {
    assert_close(Shape2D::rect(3.0, 2.0).extract_points(1).area(), 6.0, 1e-6);
    assert_close(
        Shape2D::circle(1.5).extract_points(64).area(),
        PI * 2.25,
        2e-3,
    );
    assert_close(
        Shape2D::ellipse(2.0, 0.5).extract_points(64).area(),
        PI,
        2e-3,
    );
    let rounded = Shape2D::rounded_rect(4.0, 2.0, 0.5).extract_points(32);
    assert_close(rounded.area(), 8.0 - (4.0 - PI) * 0.25, 1e-3);
    assert_eq!(
        Shape2D::rounded_rect(4.0, 2.0, 0.0)
            .extract_points(8)
            .point_count(),
        4
    );
    // A regular hexagon of circumradius 1 has area 3√3 / 2.
    let hexagon = Shape2D::regular_polygon(1.0, 6).extract_points(1);
    assert_eq!(hexagon.point_count(), 6);
    assert_close(hexagon.area(), 1.5 * 3.0_f32.sqrt(), 1e-5);
    assert_eq!(
        Shape2D::star(1.0, 0.5, 5).extract_points(1).point_count(),
        10
    );
    assert_eq!(
        Shape2D::from(Path2D::circle(Vec2::ZERO, 1.0)).holes().len(),
        0
    );
    assert!(!Shape2D::circle(1.0).outline().is_empty());
}

#[test]
fn shape_mesh_is_flat_front_facing_and_respects_holes() {
    let shape = Shape2D::rect(2.0, 2.0).with_hole(Path2D::circle(Vec2::ZERO, 0.5));
    let mesh = shape_mesh(&shape, 16);
    assert_well_formed(&mesh);
    assert!(
        mesh.vertices
            .iter()
            .all(|v| v.pos[2] == 0.0 && Vec3::from(v.normal) == Vec3::Z)
    );
    assert_close(surface_area(&mesh), shape.extract_points(16).area(), 1e-4);

    let down = |x: f32, y: f32| Ray {
        origin: Vec3::new(x, y, 5.0),
        dir: Vec3::NEG_Z,
    };
    let hit = mesh.raycast(&down(0.8, 0.8)).expect("solid corner is hit");
    assert!((hit.distance - 5.0).abs() < 1e-4);
    assert!(
        (hit.uv - Vec2::new(0.9, 0.9)).length() < 1e-4,
        "uv spans the bounding box"
    );
    assert!(mesh.raycast(&down(0.0, 0.0)).is_none(), "the hole is open");
    assert!(mesh.raycast(&down(1.5, 0.0)).is_none());

    let Geometry::Custom(shared) = ShapeGeometry::new(&shape, 16) else {
        panic!("shape geometry is a custom mesh");
    };
    assert_eq!(*shared, mesh);
}

#[test]
fn shape_mesh_decimates_to_fit_u16_indices() {
    let ring: Vec<Vec2> = (0..100_000)
        .map(|i| Vec2::from_angle(i as f32 / 100_000.0 * TAU))
        .collect();
    let mesh = shape_mesh(&Shape2D::from_points(&ring), 1);
    assert!(mesh.vertices.len() <= usize::from(u16::MAX));
    assert!(mesh.vertices.len() > 20_000);
    assert_close(surface_area(&mesh), PI, 1e-3);
}

#[test]
fn oversized_resolution_requests_are_clamped() {
    // Unclamped, these would try to allocate billions of points (or overflow the corner count).
    let circle = Shape2D::circle(1.0);
    let clamped = circle.extract_points(MAX_CURVE_SEGMENTS);
    assert_eq!(circle.extract_points(u32::MAX), clamped);
    assert!(clamped.point_count() <= 2 * MAX_CURVE_SEGMENTS as usize);
    assert_eq!(
        circle.outline().flatten(u32::MAX),
        circle.outline().flatten(MAX_CURVE_SEGMENTS)
    );

    let star = Shape2D::star(1.0, 0.5, u32::MAX).extract_points(1);
    assert_eq!(star.point_count(), 65_534);
    let polygon = Shape2D::regular_polygon(1.0, u32::MAX).extract_points(1);
    assert_eq!(polygon.point_count(), 65_535);
}

#[test]
fn decimation_drops_the_smallest_holes_once_no_ring_can_spare_a_point() {
    // Square holes cannot be thinned (half a square is a line), so the only way to shed points
    // is to give up holes, smallest first.
    let mut plate = Shape2D::rect(10.0, 4.0);
    for (x, side) in [(-3.0, 0.5), (-1.0, 2.0), (1.0, 1.0), (3.0, 1.5)] {
        plate.add_hole(Path2D::rect(Vec2::new(x, 0.0), Vec2::splat(side)));
    }
    let mut points = plate.extract_points(1);
    assert_eq!(points.point_count(), 20);

    points.decimate_to(13);
    assert_eq!(points.contour().len(), 4);
    let mut kept: Vec<f32> = points
        .holes()
        .iter()
        .map(|hole| -ring_signed_area(hole) as f32)
        .collect();
    kept.sort_by(f32::total_cmp);
    assert_eq!(kept, [2.25, 4.0], "the two largest holes survive");
    assert_exact_cover(&points);

    points.decimate_to(0);
    assert_eq!(
        points.point_count(),
        4,
        "the contour itself is never dropped"
    );
}

#[test]
fn decimation_drops_small_holes_rather_than_coarsen_the_few_detailed_ones() {
    // Ten small square holes and one large round one. Most hole points are in the squares,
    // which cannot be thinned, so the points have to come from dropping squares: grinding the
    // one round hole down would change its shape for the sake of a handful of points.
    let mut plate = Shape2D::rect(30.0, 4.0);
    plate.add_hole(Path2D::circle(Vec2::new(-13.0, 0.0), 1.0));
    for i in 0..10 {
        let center = Vec2::new(-9.0 + 2.0 * i as f32, 0.0);
        plate.add_hole(Path2D::rect(center, Vec2::splat(0.5)));
    }
    let mut points = plate.extract_points(3);
    let round = points.holes().iter().map(Vec::len).max().expect("holes");
    assert!(
        (6..40).contains(&round),
        "the round hole has {round} points"
    );

    points.decimate_to(points.point_count() - 8);
    assert_eq!(points.holes().len(), 9, "two squares are dropped");
    assert_eq!(points.holes().iter().map(Vec::len).max(), Some(round));
    assert_eq!(points.contour().len(), 4);
    assert_exact_cover(&points);
}

#[test]
fn columns_split_hard_corners_and_share_smooth_ones() {
    let crease = 30.0_f32.to_radians().cos();

    // A square: four hard corners, so every edge owns both of its columns.
    let square = [Vec2::ZERO, Vec2::X, Vec2::ONE, Vec2::Y];
    let cols = polyline_columns(&square, true, crease);
    assert_eq!(cols.edges.len(), 4);
    assert_eq!(cols.columns.len(), 8);
    assert_eq!(
        cols.columns[0].normal,
        Vec2::NEG_Y,
        "outward of the bottom edge"
    );
    assert_eq!(cols.columns[2].normal, Vec2::X);
    assert_close(cols.columns[7].u, 1.0, 1e-6);

    // A 32-gon: every corner is smooth, so neighbors share columns except at the UV seam.
    let circle: Vec<Vec2> = (0..32)
        .map(|i| Vec2::from_angle(i as f32 / 32.0 * TAU))
        .collect();
    let cols = polyline_columns(&circle, true, crease);
    assert_eq!(cols.columns.len(), 33);
    for column in &cols.columns {
        assert!(
            column.normal.dot(circle[column.point]) > 0.999,
            "radial normals"
        );
    }
    assert_eq!(cols.columns[0].normal, cols.columns[32].normal);
    assert_eq!((cols.columns[0].u, cols.columns[32].u), (0.0, 1.0));

    // An open polyline has no wrap-around edge.
    let open = polyline_columns(&square, false, crease);
    assert_eq!((open.edges.len(), open.columns.len()), (3, 6));
    assert!(
        polyline_columns(&[Vec2::ZERO], true, crease)
            .columns
            .is_empty()
    );
}

#[test]
fn miters_offset_both_adjacent_edges_and_clamp_spikes() {
    let square = [Vec2::ZERO, Vec2::X, Vec2::ONE, Vec2::Y];
    let miters = ring_miters(&square);
    assert!((miters[0] - Vec2::new(-1.0, -1.0)).length() < 1e-6);
    assert!((miters[2] - Vec2::new(1.0, 1.0)).length() < 1e-6);

    // A needle-sharp tip would shoot to infinity unclamped.
    let needle = [
        Vec2::new(0.0, -0.01),
        Vec2::new(10.0, 0.0),
        Vec2::new(0.0, 0.01),
    ];
    let miters = ring_miters(&needle);
    assert!((miters[1].length() - 2.0_f32.sqrt()).abs() < 1e-4);
    assert!(miters[1].x > 0.0);
}

#[test]
fn loose_contours_group_by_even_odd_nesting_regardless_of_winding() {
    let ring = |radius: f32, clockwise: bool| {
        let mut points: Vec<Vec2> = (0..24)
            .map(|i| Vec2::from_angle(i as f32 / 24.0 * TAU) * radius)
            .collect();
        if clockwise {
            points.reverse();
        }
        Path2D::from_points(&points).close()
    };
    // A bullseye given innermost-first with mixed winding, plus a separate island and debris.
    let contours = [
        ring(1.0, true),
        ring(4.0, true),
        ring(2.0, true),
        ring(3.0, false),
        Path2D::rect(Vec2::new(10.0, 0.0), Vec2::splat(2.0)),
        Path2D::from_points(&[Vec2::ZERO, Vec2::X]),
        Path2D::new(),
    ];
    let shapes = Shape2D::from_contours(contours.clone(), FillRule::EvenOdd);
    assert_eq!(shapes.len(), 3);
    // Largest outline first: the outer band (4 minus 3), the inner band (2 minus 1), the island.
    let areas: Vec<f32> = shapes
        .iter()
        .map(|shape| shape.extract_points(1).area())
        .collect();
    let disc = |r: f32| 12.0 * (TAU / 24.0).sin() * r * r;
    assert!(
        (areas[0] - (disc(4.0) - disc(3.0))).abs() < 1e-3,
        "{areas:?}"
    );
    assert!(
        (areas[1] - (disc(2.0) - disc(1.0))).abs() < 1e-3,
        "{areas:?}"
    );
    assert!((areas[2] - 4.0).abs() < 1e-4, "{areas:?}");
    assert_eq!(
        shapes.iter().map(|s| s.holes().len()).collect::<Vec<_>>(),
        [1, 1, 0]
    );
    assert!(Shape2D::from_contours(Vec::new(), FillRule::EvenOdd).is_empty());

    // By winding instead, only the lone counter-clockwise ring is a hole — of the smallest
    // clockwise ring around it — and the nested clockwise rings are overlapping solids.
    let wound = Shape2D::from_contours(contours, FillRule::NonZero);
    assert_eq!(
        wound.iter().map(|s| s.holes().len()).collect::<Vec<_>>(),
        [1, 0, 0, 0]
    );
    assert!((wound[0].extract_points(1).area() - (disc(4.0) - disc(3.0))).abs() < 1e-3);
}

#[test]
fn sibling_holes_and_touching_contours_stay_with_the_right_parent() {
    // Two windows side by side in one frame, sharing nothing but the frame.
    let shapes = Shape2D::from_contours(
        [
            Path2D::rect(Vec2::ZERO, Vec2::new(10.0, 4.0)),
            Path2D::rect(Vec2::new(-2.5, 0.0), Vec2::splat(2.0)),
            Path2D::rect(Vec2::new(2.5, 0.0), Vec2::splat(2.0)),
        ],
        FillRule::EvenOdd,
    );
    assert_eq!(shapes.len(), 1);
    assert_eq!(shapes[0].holes().len(), 2);
    assert!((shapes[0].extract_points(1).area() - 32.0).abs() < 1e-4);

    // Squares meeting at a corner are neighbors, not parent and child.
    let touching = Shape2D::from_contours(
        [
            Path2D::rect(Vec2::splat(1.0), Vec2::splat(2.0)),
            Path2D::rect(Vec2::splat(-0.5), Vec2::splat(1.0)),
        ],
        FillRule::EvenOdd,
    );
    assert_eq!(touching.len(), 2);
    assert!(touching.iter().all(|shape| shape.holes().is_empty()));
}

#[test]
fn winding_rule_keeps_overlapping_strokes_solid() {
    // A slashed zero: a clockwise ring with a counter-clockwise counter, plus a clockwise bar
    // crossing the counter from rim to rim. Even-odd nesting would punch the bar out.
    let clockwise = |center: Vec2, size: Vec2| {
        let half = size * 0.5;
        Path2D::from_points(&[
            center + Vec2::new(-half.x, -half.y),
            center + Vec2::new(-half.x, half.y),
            center + Vec2::new(half.x, half.y),
            center + Vec2::new(half.x, -half.y),
        ])
        .close()
    };
    let contours = [
        clockwise(Vec2::ZERO, Vec2::new(4.0, 6.0)),
        Path2D::rect(Vec2::ZERO, Vec2::new(2.0, 4.0)),
        clockwise(Vec2::ZERO, Vec2::new(3.0, 0.5)),
    ];
    let shapes = Shape2D::from_contours(contours.clone(), FillRule::NonZero);
    assert_eq!(
        shapes.iter().map(|s| s.holes().len()).collect::<Vec<_>>(),
        [1, 0]
    );
    assert!((shapes[0].extract_points(1).area() - 16.0).abs() < 1e-4);
    assert!((shapes[1].extract_points(1).area() - 1.5).abs() < 1e-4);

    // The solid direction follows the largest contour, so mirrored art groups identically.
    let mirrored = contours.map(|path| {
        let mut points = path.flatten(1);
        points.reverse();
        Path2D::from_points(&points).close()
    });
    let shapes = Shape2D::from_contours(mirrored, FillRule::NonZero);
    assert_eq!(
        shapes.iter().map(|s| s.holes().len()).collect::<Vec<_>>(),
        [1, 0]
    );

    // A reverse-wound contour outside every solid is still filled.
    let stray = Shape2D::from_contours(
        [
            clockwise(Vec2::ZERO, Vec2::splat(2.0)),
            Path2D::rect(Vec2::new(5.0, 0.0), Vec2::splat(1.0)),
        ],
        FillRule::NonZero,
    );
    assert_eq!(stray.len(), 2);
    assert!(stray.iter().all(|shape| shape.holes().is_empty()));
}
