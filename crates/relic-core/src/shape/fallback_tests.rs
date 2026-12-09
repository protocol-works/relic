//! Degenerate and crossing input that only the triangulator's fallback passes can resolve.

use glam::Vec2;

use super::triangulate::{split_work_limit, triangulate_counting};
use super::*;
use crate::math::hash;
use crate::mesh_tests::assert_close;

fn area(points: &[Vec2], tri: [u32; 3]) -> f32 {
    let [a, b, c] = tri.map(|i| points[i as usize]);
    (b - a).perp_dot(c - a) * 0.5
}

/// Triangulates and checks every triangle is counter-clockwise with in-range corners, returning
/// the triangles and the area they cover.
fn triangulate_valid(contour: &[Vec2], holes: &[Vec<Vec2>]) -> (Vec<[u32; 3]>, f32) {
    let mut points = contour.to_vec();
    holes.iter().for_each(|hole| points.extend_from_slice(hole));
    let triangles = triangulate_polygon(contour, holes);
    let mut total = 0.0;
    for &tri in &triangles {
        assert!(tri.iter().all(|&i| (i as usize) < points.len()));
        let area = area(&points, tri);
        assert!(area > 0.0, "triangle {tri:?} is not counter-clockwise");
        total += area;
    }
    (triangles, total)
}

fn square(size: f32) -> [Vec2; 4] {
    [
        Vec2::ZERO,
        Vec2::new(size, 0.0),
        Vec2::splat(size),
        Vec2::new(0.0, size),
    ]
}

#[test]
fn zero_width_spike_is_dropped_but_boundary_points_stay_corners() {
    // A 4 x 4 square whose right edge runs out to (6, 2) and straight back.
    let ring = [
        Vec2::new(0.0, 0.0),
        Vec2::new(4.0, 0.0),
        Vec2::new(4.0, 2.0),
        Vec2::new(6.0, 2.0),
        Vec2::new(4.0, 2.0),
        Vec2::new(4.0, 4.0),
        Vec2::new(0.0, 4.0),
    ];
    let (triangles, total) = triangulate_valid(&ring, &[]);
    assert_close(total, 16.0, 1e-5);
    // The spike's base at (4, 2) splits the right edge, so it must remain a triangle corner
    // (five boundary points make three triangles) or an extruded wall there would not weld.
    assert_eq!(triangles.len(), 3);
    assert!(triangles.iter().flatten().any(|&i| i == 2 || i == 4));
    assert!(triangles.iter().flatten().all(|&i| i != 3));
}

#[test]
fn locally_crossing_edges_are_cut_off_at_the_crossing() {
    // A 10 x 10 square whose top edge makes a small bow-tie: (6,10)-(4,11) crosses (6,11)-(4,10).
    let ring = [
        Vec2::new(0.0, 0.0),
        Vec2::new(10.0, 0.0),
        Vec2::new(10.0, 10.0),
        Vec2::new(6.0, 10.0),
        Vec2::new(4.0, 11.0),
        Vec2::new(6.0, 11.0),
        Vec2::new(4.0, 10.0),
        Vec2::new(0.0, 10.0),
    ];
    let (_, total) = triangulate_valid(&ring, &[]);
    // The square plus the bow-tie's lower lobe; nothing is lost and nothing is covered twice.
    assert_close(total, 101.0, 1e-4);
}

#[test]
fn ring_touching_itself_at_a_vertex_is_split_into_both_lobes() {
    // Two 2 x 2 squares joined at the single point (2, 2): no ear can be clipped across the
    // pinch, so the ring has to be split along a zero-length diagonal.
    let ring = [
        Vec2::new(0.0, 0.0),
        Vec2::new(2.0, 0.0),
        Vec2::new(2.0, 2.0),
        Vec2::new(4.0, 2.0),
        Vec2::new(4.0, 4.0),
        Vec2::new(2.0, 4.0),
        Vec2::new(2.0, 2.0),
        Vec2::new(0.0, 2.0),
    ];
    let (triangles, total) = triangulate_valid(&ring, &[]);
    assert_close(total, 8.0, 1e-5);
    assert_eq!(triangles.len(), 4);
}

#[test]
fn ring_that_touches_and_crosses_itself_still_yields_its_lobes() {
    // (4,5) lies on the top edge (0,5)-(5,5), (2,3) lies on the edge (4,5)-(0,1), and the edge
    // (5,5)-(2,3) crosses (4,2)-(4,5). No corner is a clean ear, so without cutting the local
    // crossing off first nothing at all would come back.
    let ring = [
        Vec2::new(4.0, 5.0),
        Vec2::new(0.0, 1.0),
        Vec2::new(0.0, 5.0),
        Vec2::new(5.0, 5.0),
        Vec2::new(2.0, 3.0),
        Vec2::new(4.0, 2.0),
    ];
    let triangles = triangulate_polygon(&ring, &[]);
    assert_eq!(triangles.len(), 3);
    // Touching points make one triangle flat, but none may come out clockwise.
    let areas: Vec<f32> = triangles.iter().map(|&tri| area(&ring, tri)).collect();
    assert!(areas.iter().all(|&area| area >= 0.0), "{areas:?}");
    // The large left triangle (area 8) plus the lobe beyond the crossing.
    assert_close(areas.iter().sum(), 9.0, 1e-5);
}

#[test]
fn triangles_pinched_on_a_straight_edge_are_both_covered() {
    // Two triangles meeting at (2, 4), which also lies on the straight top edge from (0, 4) to
    // (5, 4). Neither copy of the pinch is a proper corner, so no ear and no diagonal exists
    // until collinear points are given up as a last resort.
    let ring = [
        Vec2::new(5.0, 4.0),
        Vec2::new(3.0, 0.0),
        Vec2::new(2.0, 4.0),
        Vec2::new(2.0, 1.0),
        Vec2::new(0.0, 4.0),
        Vec2::new(2.0, 4.0),
    ];
    let (triangles, total) = triangulate_valid(&ring, &[]);
    assert_eq!(triangles.len(), 2);
    assert_close(total, 6.0 + 3.0, 1e-5);
}

#[test]
fn holes_sharing_an_edge_bridge_through_the_copy_facing_them() {
    // The first two holes share the edge (6,2)-(8,-1), which leaves coincident nodes in the ring
    // once they are bridged. The next bridge landing on such a vertex must take the copy whose
    // corner opens toward the hole, or it cuts straight through a hole.
    let outer = [
        Vec2::new(0.0, 0.0),
        Vec2::new(12.0, -6.0),
        Vec2::new(12.0, 6.0),
    ];
    let holes = [
        vec![
            Vec2::new(6.0, 2.0),
            Vec2::new(10.0, -1.0),
            Vec2::new(8.0, -1.0),
        ],
        vec![
            Vec2::new(8.0, -1.0),
            Vec2::new(6.0, -1.0),
            Vec2::new(6.0, 2.0),
        ],
        vec![
            Vec2::new(10.0, 2.0),
            Vec2::new(8.0, 2.0),
            Vec2::new(10.0, 0.0),
        ],
    ];
    let (_, total) = triangulate_valid(&outer, &holes);
    assert_close(total, 72.0 - 3.0 - 3.0 - 2.0, 1e-4);
}

#[test]
fn holes_bridged_to_one_shared_outer_vertex_do_not_cross() {
    // Both holes see the triangle's left tip first; after the first bridge that tip exists twice
    // in the ring, and the second bridge has to pick the copy on its own side.
    let outer = [
        Vec2::new(0.0, 0.0),
        Vec2::new(10.0, -5.0),
        Vec2::new(10.0, 5.0),
    ];
    let above = vec![
        Vec2::new(6.0, 1.0),
        Vec2::new(8.0, 1.0),
        Vec2::new(8.0, 2.0),
    ];
    let below = vec![
        Vec2::new(7.0, -1.0),
        Vec2::new(8.0, -2.0),
        Vec2::new(8.0, -1.0),
    ];
    for holes in [
        [above.clone(), below.clone()],
        [below.clone(), above.clone()],
    ] {
        let (triangles, total) = triangulate_valid(&outer, &holes);
        assert_close(total, 50.0 - 1.0 - 0.5, 1e-4);
        assert_eq!(triangles.len(), 9 + 2 * 2 - 2);
    }
}

#[test]
fn holes_touching_the_contour_or_each_other_are_still_cut_out() {
    let outer = square(10.0);
    let on_edge = vec![
        Vec2::new(0.0, 5.0),
        Vec2::new(3.0, 3.0),
        Vec2::new(3.0, 7.0),
    ];
    assert_close(triangulate_valid(&outer, &[on_edge]).1, 100.0 - 6.0, 1e-4);

    let on_corner = vec![
        Vec2::new(0.0, 0.0),
        Vec2::new(3.0, 1.0),
        Vec2::new(1.0, 3.0),
    ];
    assert_close(triangulate_valid(&outer, &[on_corner]).1, 100.0 - 4.0, 1e-4);

    let left = vec![
        Vec2::new(2.0, 2.0),
        Vec2::new(5.0, 2.0),
        Vec2::new(5.0, 5.0),
        Vec2::new(2.0, 5.0),
    ];
    let sharing_an_edge = left.iter().map(|&p| p + Vec2::new(3.0, 0.0)).collect();
    let sharing_a_corner = left.iter().map(|&p| p + Vec2::splat(3.0)).collect();
    for neighbor in [sharing_an_edge, sharing_a_corner] {
        let (_, total) = triangulate_valid(&outer, &[left.clone(), neighbor]);
        assert_close(total, 100.0 - 9.0 - 9.0, 1e-4);
    }
}

#[test]
fn crossing_rings_terminate_with_in_range_triangles() {
    // Random point soup: every edge crosses many others. There is no right answer, only the
    // promise that the triangulator comes back with indices the caller can use.
    for (seed, count) in [(1, 12_usize), (2, 40), (3, 200), (4, 1_000)] {
        let ring: Vec<Vec2> = (0..count)
            .map(|i| Vec2::new(hash(i as i32, seed), hash(i as i32, seed + 50)) * 10.0)
            .collect();
        let triangles = triangulate_polygon(&ring, &[]);
        assert!(
            triangles.len() <= count - 2,
            "{} triangles",
            triangles.len()
        );
        assert!(triangles.iter().flatten().all(|&i| (i as usize) < count));
    }
}

#[test]
fn splitting_fallback_stops_at_its_work_budget() {
    // A zig-zag whose every edge crosses its neighbors' neighbors: no ear and no valid diagonal
    // exists, so an unbudgeted search would validate all ~n² candidate diagonals at O(n) each.
    let count = 1_200_usize;
    let zigzag: Vec<Vec2> = (0..count)
        .map(|i| {
            let side = if i % 2 == 0 { 1.0 } else { -1.0 };
            Vec2::new(i as f32 * 0.01 * side, (i % 7) as f32)
        })
        .collect();
    let (triangles, work) = triangulate_counting(&zigzag, &[]);
    let limit = split_work_limit(count);
    assert!(work <= limit, "spent {work} of {limit}");
    assert!(
        work > limit / 2,
        "the budget was meant to bind here ({work})"
    );
    assert!(triangles.iter().flatten().all(|&i| (i as usize) < count));
    // The budget grows linearly, so doubling the input cannot more than double the allowance.
    assert!(split_work_limit(count * 2) <= limit * 2);
}
