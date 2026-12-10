//! Degenerate and crossing input that only the triangulator's fallback passes can resolve.

use glam::Vec2;

use super::triangulate::{split_work_limit, triangulate_within};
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
    // exists, so an unbudgeted search would validate all ~n² candidate diagonals, walking the
    // ring for each.
    let count = 1_200_usize;
    let zigzag: Vec<Vec2> = (0..count)
        .map(|i| {
            let side = if i % 2 == 0 { 1.0 } else { -1.0 };
            Vec2::new(i as f32 * 0.01 * side, (i % 7) as f32)
        })
        .collect();
    let limit = 500_000_u64;
    let (triangles, work) = triangulate_within(&zigzag, &[], limit);
    // The check that finds the budget spent may itself walk the ring twice more.
    assert!(work <= limit + 2 * count as u64, "spent {work} of {limit}");
    assert!(work >= limit, "the budget was meant to bind here ({work})");
    assert!(triangles.iter().flatten().all(|&i| (i as usize) < count));

    // The default budget binds on this input too, and grows linearly: doubling the input
    // cannot more than double it.
    let default = split_work_limit(count);
    let (_, work) = triangulate_within(&zigzag, &[], default);
    assert!(work >= default && work <= default + 2 * count as u64);
    assert!(split_work_limit(count * 2) <= default * 2);

    // The budget counts the ring nodes a search walks, not the diagonals it tries: a full
    // search of a short zig-zag walks many nodes for each of its fewer than n² candidates.
    let short = &zigzag[..200];
    let (_, work) = triangulate_within(short, &[], u64::MAX);
    assert!(work > 10 * 200 * 200, "walked {work} nodes");
}

/// `count` unit squares joined corner to corner along a diagonal, drawn as one ring that passes
/// through every shared corner twice without crossing itself.
fn chain_of_squares(count: usize) -> Vec<Vec2> {
    let mut ring = Vec::with_capacity(count * 4);
    for i in 0..count {
        let i = i as f32;
        ring.extend([Vec2::splat(i), Vec2::new(i + 1.0, i)]);
    }
    ring.push(Vec2::splat(count as f32));
    for i in (0..count).rev() {
        let i = i as f32;
        ring.push(Vec2::new(i, i + 1.0));
        if i > 0.0 {
            ring.push(Vec2::splat(i));
        }
    }
    ring
}

#[test]
fn a_ring_pinched_at_many_vertices_is_covered_completely() {
    // Every square's free corners are blocked as ears by the copies of its shared corners, so
    // the whole chain goes through the fallback. It touches itself but never crosses, so not a
    // single square may be lost, however long the chain is.
    for count in [2_usize, 30, 1_000] {
        let ring = chain_of_squares(count);
        assert_eq!(ring.len(), count * 4);
        let (triangles, covered) = triangulate_valid(&ring, &[]);
        assert_eq!(triangles.len(), count * 2, "{count} squares");
        assert_close(covered, count as f32, 1e-3);
    }

    // The same chain started elsewhere, running the other way, and mirrored: whichever side of
    // a shared corner is the shorter loop, both come out whole.
    let chain = chain_of_squares(30);
    let mut rotated = chain.clone();
    rotated.rotate_left(47);
    let reversed: Vec<Vec2> = chain.iter().rev().copied().collect();
    let mirrored: Vec<Vec2> = chain.iter().map(|p| Vec2::new(-p.x, p.y)).collect();
    for ring in [rotated, reversed, mirrored] {
        let (triangles, covered) = triangulate_valid(&ring, &[]);
        assert_eq!(triangles.len(), 60);
        assert_close(covered, 30.0, 1e-3);
    }
}

#[test]
fn squares_pinched_into_a_closed_loop_leave_the_hole_between_them_open() {
    // Four unit squares on the edge cells of a 3 x 3 board, touching corner to corner around
    // the empty center cell, as one ring: around the outside, then from (1, 1) around the
    // center the other way. Every corner of the center is a pinch, but at whichever of them
    // the ring enters the center the loop behind it is the hole: cutting there would fill it.
    let board = [
        [1.0, 0.0],
        [2.0, 0.0],
        [2.0, 1.0],
        [3.0, 1.0],
        [3.0, 2.0],
        [2.0, 2.0],
        [2.0, 3.0],
        [1.0, 3.0],
        [1.0, 2.0],
        [0.0, 2.0],
        [0.0, 1.0],
        [1.0, 1.0],
        [1.0, 2.0],
        [2.0, 2.0],
        [2.0, 1.0],
        [1.0, 1.0],
    ]
    .map(Vec2::from);
    for start in 0..board.len() {
        let mut ring = board.to_vec();
        ring.rotate_left(start);
        let (triangles, covered) = triangulate_valid(&ring, &[]);
        assert_eq!(triangles.len(), 8, "started at point {start}");
        assert_close(covered, 4.0, 1e-4);
        for tri in triangles {
            let center = tri.iter().map(|&i| ring[i as usize]).sum::<Vec2>() / 3.0;
            let in_hole = (center - Vec2::splat(1.5)).abs().max_element() < 0.5;
            assert!(!in_hole, "triangle {tri:?} covers the center");
        }
    }
}

/// A square hole of side 0.5 in the middle of the unit cell at `(x, y)`.
fn cell_hole(x: f32, y: f32) -> Vec<Vec2> {
    [[0.25, 0.25], [0.75, 0.25], [0.75, 0.75], [0.25, 0.75]]
        .map(|[dx, dy]| Vec2::new(x + dx, y + dy))
        .to_vec()
}

#[test]
fn pinched_squares_keep_the_holes_cut_into_them() {
    // A hole is bridged to the nearest corner of its square, which here is a corner the next
    // square shares. Three passes of the ring then meet in that point: the two sides of the
    // bridge and the other square. Pulling them apart must keep the bridge with its own square,
    // or the hole ends up attached to the neighbor and is filled in.
    let two_squares = chain_of_squares(2);
    let (triangles, covered) = triangulate_valid(&two_squares, &[cell_hole(1.0, 1.0)]);
    assert_eq!(triangles.len(), 10);
    assert_close(covered, 2.0 - 0.25, 1e-5);

    for count in [3_usize, 100, 1_000] {
        let ring = chain_of_squares(count);
        let holes: Vec<Vec<Vec2>> = (0..count).map(|i| cell_hole(i as f32, i as f32)).collect();
        let (triangles, covered) = triangulate_valid(&ring, &holes);
        assert_eq!(triangles.len(), count * 8, "{count} squares");
        assert_close(covered, count as f32 * 0.75, 1e-3);
    }
}

#[test]
fn holes_reaching_into_a_pinch_are_still_cut_out() {
    // Each square has a triangular hole with one corner on the point it shares with the next
    // square, so that point is passed by two squares and a hole at once.
    for count in [1_usize, 2, 30] {
        let ring = chain_of_squares(count);
        let holes: Vec<Vec<Vec2>> = (0..count)
            .map(|i| {
                let corner = Vec2::splat(i as f32 + 1.0);
                vec![
                    corner,
                    corner - Vec2::new(0.5, 0.25),
                    corner - Vec2::new(0.25, 0.5),
                ]
            })
            .collect();
        let (_, covered) = triangulate_valid(&ring, &holes);
        assert_close(covered, count as f32 * (1.0 - 0.09375), 1e-3);
    }
}

#[test]
fn a_ring_crossing_itself_in_a_shared_point_is_uncrossed_there() {
    // A chain of three squares whose second junction is drawn straight through instead of
    // around: the ring crosses itself in that point, which winds the third square backward.
    // Uncrossed there, the two squares wound forward come out whole and nothing spans the
    // crossing; left crossed, a triangle reaches from one side of it to the other.
    let ring = [
        [0.0, 0.0],
        [1.0, 0.0],
        [1.0, 1.0],
        [2.0, 1.0],
        [2.0, 2.0],
        [2.0, 3.0],
        [3.0, 3.0],
        [3.0, 2.0],
        [2.0, 2.0],
        [1.0, 2.0],
        [1.0, 1.0],
        [0.0, 1.0],
    ]
    .map(Vec2::from);
    let (triangles, covered) = triangulate_valid(&ring, &[]);
    assert_eq!(triangles.len(), 4);
    assert_close(covered, 2.0, 1e-5);
    for tri in triangles {
        let corners = tri.map(|i| ring[i as usize]);
        assert!(
            corners.iter().all(|p| p.max_element() <= 2.0),
            "{corners:?} reaches into the backward square"
        );
    }
}

#[test]
fn a_ring_running_twice_along_one_edge_terminates() {
    // The edge (1, 1)-(2, 0) is drawn twice in the same direction, so at both of its ends two
    // passes leave or arrive along the very same line and nothing says which belongs to which.
    // Whatever comes out of such input, separating the passes must not keep undoing itself.
    let ring = [
        [1.0, 1.0],
        [2.0, 0.0],
        [1.0, 0.0],
        [1.0, 1.0],
        [2.0, 0.0],
        [1.0, 2.0],
        [0.0, 2.0],
        [0.0, 1.0],
    ]
    .map(Vec2::from);
    let triangles = triangulate_polygon(&ring, &[]);
    assert!(
        triangles
            .iter()
            .flatten()
            .all(|&i| (i as usize) < ring.len())
    );
    let covered: f32 = triangles.iter().map(|&t| area(&ring, t).abs()).sum();
    assert!(
        covered > 0.0 && covered <= 4.0,
        "covered {covered} of a 2 x 2 box"
    );
}

#[test]
fn a_plate_with_many_holes_is_clipped_without_the_splitting_fallback() {
    // 484 triangular holes of five sizes in a square plate; nothing touches anything. Every
    // hole is stitched in through a bridge, so the ring passes each bridge end twice. If the
    // far pass of a bridge blocked the ears next to it, no ear would be left long before the
    // plate is done, and the hunt for diagonals that follows costs more than its budget on a
    // plate this size: half the plate went missing.
    let side = 22_usize;
    let mut holes = Vec::new();
    let mut open = 0.0;
    for i in 0..side {
        for j in 0..side {
            let center = Vec2::new(i as f32, j as f32) * 4.0 + Vec2::splat(2.0);
            let radius = 1.0 + 0.8 * ((i * 7 + j * 3) % 5) as f32 / 5.0;
            let corner = |k: usize| center + Vec2::from_angle(k as f32 / 3.0 * TAU) * radius;
            holes.push((0..3).map(corner).collect::<Vec<_>>());
            open += 0.75 * 3.0_f32.sqrt() * radius * radius;
        }
    }
    let width = side as f32 * 4.0;
    let plate = [
        Vec2::ZERO,
        Vec2::new(width, 0.0),
        Vec2::splat(width),
        Vec2::new(0.0, width),
    ];
    let points = 4 + 3 * holes.len();

    let (triangles, covered) = triangulate_valid(&plate, &holes);
    assert_eq!(triangles.len(), points + 2 * holes.len() - 2);
    assert_close(covered, width * width - open, 0.05);
    let (_, work) = triangulate_within(&plate, &holes, split_work_limit(points));
    assert_eq!(
        work, 0,
        "ear clipping alone finishes a plate of separate holes"
    );
}

#[test]
fn a_hole_bridged_along_an_outline_edge_stays_open() {
    // Three holes stand with a corner on the bottom edge of the plate. The first is bridged to
    // the outline along that edge, which puts three edges on one line at the point (2, 0):
    // nothing there says which two are the faces of one cut, so the passes through that point
    // must be left as they are. Paired up wrongly, the second hole was triangulated over.
    let plate = [
        [0.0, 0.0],
        [2.0, 0.0],
        [4.0, 0.0],
        [6.0, 0.0],
        [8.0, 0.0],
        [8.0, 8.0],
        [0.0, 8.0],
    ]
    .map(Vec2::from);
    let holes = [
        [[1.0, 1.0], [2.0, 2.0], [2.0, 0.0]],
        [[4.0, 0.0], [4.0, 2.0], [5.0, 1.0]],
        [[6.0, 0.0], [6.0, 2.0], [7.0, 1.0]],
    ]
    .map(|hole| hole.map(Vec2::from).to_vec());
    let (triangles, covered) = triangulate_valid(&plate, &holes);
    assert_eq!(triangles.len(), 14);
    assert_close(covered, 61.0, 1e-4);
}

#[test]
fn points_differing_only_in_the_sign_of_zero_are_one_pinch() {
    // Diamonds stacked corner to corner on the y axis, as mirroring one half of a shape
    // produces them: the shared corners read `0.0` on the way up and `-0.0` on the way down.
    let count = 200_usize;
    let mut ring = Vec::new();
    for i in 0..count {
        ring.push(Vec2::new(0.0, 2.0 * i as f32));
        ring.push(Vec2::new(1.0, 2.0 * i as f32 + 1.0));
    }
    ring.push(Vec2::new(0.0, 2.0 * count as f32));
    for i in (0..count).rev() {
        ring.push(Vec2::new(-1.0, 2.0 * i as f32 + 1.0));
        if i > 0 {
            ring.push(Vec2::new(-0.0, 2.0 * i as f32));
        }
    }
    let (triangles, covered) = triangulate_valid(&ring, &[]);
    assert_eq!(triangles.len(), 2 * count);
    assert_close(covered, 2.0 * count as f32, 1e-2);
}

#[test]
fn forced_points_and_edges_next_to_holes_are_covered_exactly_once() {
    // A plate with a forced point, two forced edges and five holes. Two of the cuts that stitch
    // them in meet other cuts at a shared vertex, so some ears there have another pass of the
    // ring on one of their corners. Such a pass must block the ear when it runs into the
    // triangle, and when it leaves nothing but the triangle open; either rule missing, a
    // triangle is laid over a neighbor.
    let plate = [
        [0.0, 0.0],
        [6.0, 0.0],
        [12.0, 0.0],
        [12.0, 6.0],
        [12.0, 12.0],
        [0.0, 12.0],
    ]
    .map(Vec2::from);
    let holes: Vec<Vec<Vec2>> = [
        vec![[1.0, 1.0]],
        vec![[5.5, 0.5], [6.5, 3.5]],
        vec![[10.5, 0.75], [10.75, 3.25], [8.5, 2.25]],
        vec![[1.5, 5.75], [2.5, 5.75], [2.0, 6.5]],
        vec![[7.0, 7.0], [5.0, 5.0]],
        vec![[9.0, 6.75], [9.25, 5.0], [11.0, 5.25], [10.75, 7.0]],
        vec![[1.5, 10.25], [2.0, 9.5], [2.5, 10.25]],
        vec![[10.75, 10.25], [9.75, 10.75], [9.25, 9.75], [10.25, 9.25]],
    ]
    .into_iter()
    .map(|hole| hole.into_iter().map(Vec2::from).collect())
    .collect();
    let (triangles, covered) = triangulate_valid(&plate, &holes);
    assert_eq!(triangles.len(), 39);
    assert_close(covered, 136.1875, 1e-4);
}

#[test]
fn forced_points_stitched_through_each_other_keep_blocking_ears() {
    // Four forced points, one of them stitched in through another. The two copies a cut leaves
    // of a forced point sit side by side in the ring, so there is no edge between them to tell
    // which way the cut runs: every copy has to block, or a triangle is laid across the point.
    let plate = square(8.0);
    let points = [
        [5.018_671, 2.543_372_2],
        [2.953_495_3, 6.376_545],
        [4.705_328, 6.362_289_4],
        [2.085_486, 3.200_480_2],
    ]
    .map(|point| vec![Vec2::from(point)]);
    let (triangles, covered) = triangulate_valid(&plate, &points);
    assert_eq!(triangles.len(), 10);
    assert_close(covered, 64.0, 1e-4);
}
