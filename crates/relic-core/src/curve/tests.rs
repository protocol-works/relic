use std::f32::consts::{FRAC_PI_2, PI, TAU};

use glam::{Vec2, Vec3};

use super::*;

fn assert_vec2(actual: Vec2, expected: Vec2, eps: f32) {
    assert!(
        actual.distance(expected) <= eps,
        "expected {expected}, got {actual}"
    );
}

fn assert_vec3(actual: Vec3, expected: Vec3, eps: f32) {
    assert!(
        actual.distance(expected) <= eps,
        "expected {expected}, got {actual}"
    );
}

fn wiggle() -> CatmullRomCurve3 {
    CatmullRomCurve3::new(vec![
        Vec3::new(-2.0, 0.0, 0.0),
        Vec3::new(-1.0, 1.0, 0.5),
        Vec3::new(0.0, 0.0, -0.5),
        Vec3::new(1.0, -1.0, 0.25),
        Vec3::new(2.0, 0.0, 0.0),
    ])
}

#[test]
fn line_curve_is_exact_and_arc_length_parameterized() {
    let line = LineCurve3::new(Vec3::new(1.0, 2.0, 3.0), Vec3::new(4.0, 6.0, 3.0));
    assert_vec3(line.point(0.0), line.a, 0.0);
    assert_vec3(line.point(1.0), line.b, 0.0);
    assert!((line.length() - 5.0).abs() < 1e-6);
    assert_vec3(line.tangent(0.3), Vec3::new(0.6, 0.8, 0.0), 1e-6);
    assert_vec3(line.point_at(0.5), Vec3::new(2.5, 4.0, 3.0), 1e-6);
    assert_eq!(line.resolution(12), 1, "a straight line needs one chord");
}

#[test]
fn bezier_curves_interpolate_endpoints_and_match_de_casteljau() {
    let quad = QuadraticBezierCurve2::new(Vec2::ZERO, Vec2::new(1.0, 2.0), Vec2::new(2.0, 0.0));
    assert_vec2(quad.point(0.0), quad.p0, 0.0);
    assert_vec2(quad.point(1.0), quad.p2, 0.0);
    assert_vec2(quad.point(0.5), Vec2::new(1.0, 1.0), 1e-6);

    let cubic = CubicBezierCurve3::new(
        Vec3::ZERO,
        Vec3::new(0.0, 1.0, 0.0),
        Vec3::new(1.0, 1.0, 1.0),
        Vec3::new(1.0, 0.0, 1.0),
    );
    assert_vec3(cubic.point(0.0), cubic.p0, 0.0);
    assert_vec3(cubic.point(1.0), cubic.p3, 0.0);
    let lerp = |a: Vec3, b: Vec3| a.lerp(b, 0.5);
    let (q0, q1, q2) = (
        lerp(cubic.p0, cubic.p1),
        lerp(cubic.p1, cubic.p2),
        lerp(cubic.p2, cubic.p3),
    );
    assert_vec3(cubic.point(0.5), lerp(lerp(q0, q1), lerp(q1, q2)), 1e-6);
}

#[test]
fn analytic_bezier_tangents_agree_with_finite_differences() {
    let quad = QuadraticBezierCurve3::new(
        Vec3::ZERO,
        Vec3::new(1.0, 2.0, -1.0),
        Vec3::new(3.0, 0.0, 1.0),
    );
    let cubic = CubicBezierCurve2::new(
        Vec2::ZERO,
        Vec2::new(0.0, 2.0),
        Vec2::new(3.0, 2.0),
        Vec2::new(3.0, 0.0),
    );
    for i in 1..10 {
        let t = i as f32 / 10.0;
        let numeric = (quad.point(t + 1e-3) - quad.point(t - 1e-3)).normalize();
        assert_vec3(quad.tangent(t), numeric, 2e-3);
        let numeric = (cubic.point(t + 1e-3) - cubic.point(t - 1e-3)).normalize();
        assert_vec2(cubic.tangent(t), numeric, 2e-3);
    }
    assert_vec2(cubic.tangent(0.0), Vec2::Y, 1e-6);
    assert_vec2(cubic.tangent(1.0), Vec2::NEG_Y, 1e-6);
}

#[test]
fn bezier_tangent_survives_coincident_control_points() {
    let cubic = CubicBezierCurve3::new(Vec3::ZERO, Vec3::ZERO, Vec3::X, Vec3::X);
    assert_vec3(cubic.tangent(0.0), Vec3::X, 1e-4);
    assert_vec3(cubic.tangent(1.0), Vec3::X, 1e-4);
    let quad = QuadraticBezierCurve2::new(Vec2::ZERO, Vec2::ZERO, Vec2::Y);
    assert_vec2(quad.tangent(0.0), Vec2::Y, 1e-6);
}

#[test]
fn arc_length_matches_a_quarter_circle() {
    let arc = EllipseCurve::arc(Vec2::ZERO, 2.0, 0.0, FRAC_PI_2, false);
    assert!((arc.length() - PI).abs() < 1e-3);
    assert_vec2(arc.point_at(0.5), Vec2::from_angle(PI / 4.0) * 2.0, 1e-3);
}

#[test]
fn spaced_points_are_equidistant_where_uniform_parameter_steps_are_not() {
    // Bunched control points make equal `t` steps cover very unequal distances.
    let cubic = CubicBezierCurve2::new(
        Vec2::ZERO,
        Vec2::new(0.05, 0.0),
        Vec2::new(0.1, 0.0),
        Vec2::new(10.0, 0.0),
    );
    let spread = |points: &[Vec2]| {
        let chords: Vec<f32> = points.windows(2).map(|w| w[0].distance(w[1])).collect();
        let max = chords.iter().copied().fold(f32::MIN, f32::max);
        let min = chords.iter().copied().fold(f32::MAX, f32::min);
        max / min
    };
    assert!(spread(&cubic.points(16)) > 20.0);
    let spaced = cubic.spaced_points(16);
    assert_eq!(spaced.len(), 17);
    assert!(spread(&spaced) < 1.05, "spread {}", spread(&spaced));
    assert_vec2(spaced[0], cubic.p0, 1e-6);
    assert_vec2(spaced[16], cubic.p3, 1e-4);
}

#[test]
fn arc_length_table_inverts_monotonically_and_clamps() {
    let table = wiggle().arc_lengths(64);
    assert_eq!(table.divisions(), 64);
    assert!(table.t_at(-1.0).abs() < 1e-6);
    assert!((table.t_at(2.0) - 1.0).abs() < 1e-6);
    let mut prev = 0.0;
    for i in 0..=100 {
        let t = table.t_at(i as f32 / 100.0);
        assert!(t >= prev, "t_at must be monotonic");
        prev = t;
    }

    let still = ArcLengthTable::sample(8, |_| Vec3::ONE);
    assert!(still.total().abs() < 1e-9);
    assert!((still.t_at(0.25) - 0.25).abs() < 1e-6);
}

#[test]
fn catmull_rom_passes_through_every_control_point() {
    let controls = wiggle().control_points().to_vec();
    for kind in [
        CatmullRomKind::Centripetal,
        CatmullRomKind::Chordal,
        CatmullRomKind::Uniform(0.5),
    ] {
        let open = CatmullRomCurve3::new(controls.clone()).with_kind(kind);
        let last = controls.len() - 1;
        for (i, &p) in controls.iter().enumerate() {
            assert_vec3(open.point(i as f32 / last as f32), p, 1e-4);
        }

        let closed = open.clone().with_closed(true);
        assert!(closed.is_closed());
        for (i, &p) in controls.iter().enumerate() {
            assert_vec3(closed.point(i as f32 / controls.len() as f32), p, 1e-4);
        }
        assert_vec3(closed.point(1.0), closed.point(0.0), 1e-4);
        assert_vec3(closed.tangent(1.0), closed.tangent(0.0), 1e-3);
    }
}

#[test]
fn catmull_rom_kinds_space_uneven_control_points_differently() {
    // One short and one long span: chordal knots follow the chord lengths, centripetal knots
    // their square roots, so the two splines leave the shared control points on different arcs.
    let controls = vec![
        Vec2::new(0.0, 0.0),
        Vec2::new(1.0, 0.0),
        Vec2::new(1.0, 4.0),
        Vec2::new(5.0, 4.0),
    ];
    let centripetal = CatmullRomCurve2::new(controls.clone());
    let chordal = CatmullRomCurve2::new(controls).with_kind(CatmullRomKind::Chordal);
    assert!(centripetal.point(0.5).distance(chordal.point(0.5)) > 1e-2);
}

#[test]
fn composite_curves_flatten_each_segment_at_its_own_resolution() {
    // The documented contract of `Curve::points`: exactly `divisions + 1` for a single curve,
    // at most `resolution(divisions) + 1` for a chain, and `spaced_points` always exact.
    let arc = QuadraticBezierCurve2::new(Vec2::ZERO, Vec2::new(1.0, 2.0), Vec2::new(2.0, 0.0));
    assert_eq!(arc.points(10).len(), 11);

    let path = CurvePath::new()
        .with(LineCurve2::new(Vec2::new(-1.0, 0.0), Vec2::ZERO))
        .with(arc);
    assert_eq!(
        path.resolution(10),
        11,
        "one chord for the line, ten for the arc"
    );
    assert_eq!(path.points(10).len(), 12);
    assert_eq!(path.spaced_points(10).len(), 11);
}

#[test]
fn catmull_rom_zero_tension_degenerates_to_straight_spans() {
    let spline = CatmullRomCurve2::new(vec![Vec2::ZERO, Vec2::X, Vec2::new(1.0, 1.0)])
        .with_kind(CatmullRomKind::Uniform(0.0));
    // Hermite spans with zero tangents stay on the chord between control points.
    assert!(spline.point(0.2).y.abs() < 1e-6);
    assert!((spline.point(0.8).x - 1.0).abs() < 1e-6);
}

#[test]
fn catmull_rom_handles_degenerate_control_sets() {
    let empty = CatmullRomCurve3::new(Vec::new());
    assert_vec3(empty.point(0.5), Vec3::ZERO, 0.0);
    assert_vec3(empty.tangent(0.5), Vec3::ZERO, 0.0);
    let single = CatmullRomCurve3::new(vec![Vec3::ONE]);
    assert_vec3(single.point(0.7), Vec3::ONE, 0.0);
    let pair = CatmullRomCurve3::new(vec![Vec3::ZERO, Vec3::X]);
    assert_vec3(pair.point(0.5), Vec3::new(0.5, 0.0, 0.0), 1e-5);
    assert_vec3(pair.tangent(0.5), Vec3::X, 1e-5);
}

#[test]
fn ellipse_sweeps_counter_clockwise_clockwise_and_full_turns() {
    let ccw = EllipseCurve::arc(Vec2::ZERO, 1.0, 0.0, FRAC_PI_2, false);
    assert!((ccw.sweep() - FRAC_PI_2).abs() < 1e-6);
    assert_vec2(ccw.point(1.0), Vec2::Y, 1e-6);

    // Clockwise from 0 to π/2 goes the long way round through -Y.
    let cw = EllipseCurve::arc(Vec2::ZERO, 1.0, 0.0, FRAC_PI_2, true);
    assert!((cw.sweep() + 3.0 * FRAC_PI_2).abs() < 1e-5);
    assert_vec2(cw.point(1.0 / 3.0), Vec2::NEG_Y, 1e-5);

    let full = EllipseCurve::circle(Vec2::new(1.0, 1.0), 0.5);
    assert!((full.sweep() - TAU).abs() < 1e-6);
    assert!((full.length() - PI).abs() < 1e-3);
    let full_cw = EllipseCurve::arc(Vec2::ZERO, 1.0, 0.0, TAU, true);
    assert!((full_cw.sweep() + TAU).abs() < 1e-6);

    let nothing = EllipseCurve::arc(Vec2::ZERO, 1.0, 1.0, 1.0, false);
    assert!(nothing.sweep().abs() < 1e-9);
}

#[test]
fn ellipse_rotation_turns_its_axes() {
    let ellipse = EllipseCurve::new(Vec2::ZERO, Vec2::new(2.0, 1.0), 0.0, TAU, false)
        .with_rotation(FRAC_PI_2);
    assert_vec2(ellipse.point(0.0), Vec2::new(0.0, 2.0), 1e-5);
    assert_vec2(ellipse.point(0.25), Vec2::new(-1.0, 0.0), 1e-5);
    assert_eq!(ellipse.resolution(12), 24);
}

#[test]
fn curve_path_parameter_is_proportional_to_distance() {
    let path = CurvePath2::new()
        .with(LineCurve2::new(Vec2::ZERO, Vec2::new(3.0, 0.0)))
        .with(LineCurve2::new(Vec2::new(3.0, 0.0), Vec2::new(3.0, 1.0)));
    assert_eq!(path.len(), 2);
    assert!((path.length() - 4.0).abs() < 1e-6);
    assert_vec2(path.point(0.0), Vec2::ZERO, 1e-6);
    assert_vec2(path.point(0.5), Vec2::new(2.0, 0.0), 1e-5);
    assert_vec2(path.point(0.75), Vec2::new(3.0, 0.0), 1e-5);
    assert_vec2(path.point(1.0), Vec2::new(3.0, 1.0), 1e-5);
    assert_vec2(path.tangent(0.25), Vec2::X, 1e-6);
    assert_vec2(path.tangent(0.9), Vec2::Y, 1e-6);
    assert!(!path.is_closed());
}

#[test]
fn curve_path_flattens_each_segment_at_its_own_resolution() {
    let mut path = CurvePath2::new()
        .with(LineCurve2::new(Vec2::new(-1.0, 0.0), Vec2::new(1.0, 0.0)))
        .with(EllipseCurve::arc(Vec2::ZERO, 1.0, 0.0, PI, false));
    // One chord for the line, 2 * 4 for the half circle, sharing the joint at (1, 0).
    assert_eq!(path.resolution(4), 9);
    let points = path.points(4);
    assert_eq!(points.len(), 10);
    assert!(path.is_closed(), "the arc returns to the line's start");
    let before = path.len();
    path.close();
    assert_eq!(path.len(), before, "closing a closed path adds nothing");

    let mut open = CurvePath3::new()
        .with(LineCurve3::new(Vec3::ZERO, Vec3::X))
        .with(LineCurve3::new(Vec3::X, Vec3::new(1.0, 1.0, 0.0)));
    open.close();
    assert_eq!(open.len(), 3);
    assert!(open.is_closed());
    assert_vec3(open.end().expect("end"), open.start().expect("start"), 1e-6);
}

#[test]
fn empty_curve_path_is_inert() {
    let path = CurvePath3::default();
    assert!(path.is_empty());
    assert_vec3(path.point(0.5), Vec3::ZERO, 0.0);
    assert!(path.length().abs() < 1e-9);
    assert!(path.points(8).is_empty());
    assert!(path.start().is_none() && !path.is_closed());
}

fn assert_orthonormal_right_handed(frames: &CurveFrames) {
    for i in 0..frames.len() {
        let (t, n, b) = (frames.tangents[i], frames.normals[i], frames.binormals[i]);
        for v in [t, n, b] {
            assert!(
                (v.length() - 1.0).abs() < 1e-4,
                "frame {i}: non-unit axis {v}"
            );
        }
        assert!(t.dot(n).abs() < 1e-4 && t.dot(b).abs() < 1e-4 && n.dot(b).abs() < 1e-4);
        assert_vec3(n.cross(b), t, 1e-3);
    }
}

#[test]
fn frames_are_orthonormal_and_right_handed_along_a_space_curve() {
    let frames = CurveFrames::compute(&wiggle(), 64, false);
    assert_eq!(frames.len(), 65);
    assert!(!frames.is_empty());
    assert_orthonormal_right_handed(&frames);
    let spacing: Vec<f32> = frames
        .points
        .windows(2)
        .map(|w| w[0].distance(w[1]))
        .collect();
    let max = spacing.iter().copied().fold(f32::MIN, f32::max);
    let min = spacing.iter().copied().fold(f32::MAX, f32::min);
    assert!(max / min < 1.05, "frames must be spaced by arc length");
}

#[test]
fn parallel_transport_does_not_flip_through_an_inflection() {
    // A planar S-curve: the Frenet normal flips sign at the inflection, parallel transport must not.
    let s_curve = CubicBezierCurve3::new(
        Vec3::new(-2.0, 0.0, 0.0),
        Vec3::new(0.0, 3.0, 0.0),
        Vec3::new(0.0, -3.0, 0.0),
        Vec3::new(2.0, 0.0, 0.0),
    );
    let frames = CurveFrames::compute(&s_curve, 100, false);
    assert_orthonormal_right_handed(&frames);
    for pair in frames.normals.windows(2) {
        assert!(pair[0].dot(pair[1]) > 0.95, "normal flipped: {pair:?}");
    }
    // In-plane curve: the frame axis seeded along the plane normal stays there the whole way.
    let n0 = frames.normals[0];
    assert!(n0.z.abs() > 0.999);
    for n in &frames.normals {
        assert!(n.dot(n0) > 0.999);
    }
}

#[test]
fn straight_and_stationary_curves_keep_a_constant_frame() {
    let line = LineCurve3::new(Vec3::ZERO, Vec3::new(0.0, 5.0, 0.0));
    let frames = CurveFrames::compute(&line, 8, false);
    assert_orthonormal_right_handed(&frames);
    for i in 0..frames.len() {
        assert_vec3(frames.tangents[i], Vec3::Y, 1e-6);
        assert_vec3(frames.normals[i], frames.normals[0], 1e-6);
    }

    let point = LineCurve3::new(Vec3::ONE, Vec3::ONE);
    let frames = CurveFrames::compute(&point, 4, false);
    assert_orthonormal_right_handed(&frames);
}

#[derive(Debug)]
struct TiltedCircle;

impl Curve<Vec3> for TiltedCircle {
    fn point(&self, t: f32) -> Vec3 {
        let (sin, cos) = (t * TAU).sin_cos();
        Vec3::new(cos * 2.0, sin * 1.2, sin * 1.6)
    }
}

#[test]
fn closed_frames_meet_without_a_seam() {
    let curve: &dyn Curve3 = &TiltedCircle;
    let frames = CurveFrames::compute(curve, 48, true);
    assert_orthonormal_right_handed(&frames);
    let last = frames.len() - 1;
    assert_vec3(frames.points[last], frames.points[0], 0.0);
    assert_vec3(frames.normals[last], frames.normals[0], 0.0);
    assert_vec3(frames.binormals[last], frames.binormals[0], 0.0);
    // The distributed twist keeps neighboring frames continuous across the whole loop,
    // including the wrap from the second-to-last frame back to the first.
    for pair in frames.normals.windows(2) {
        assert!(
            pair[0].dot(pair[1]) > 0.97,
            "discontinuous normals {pair:?}"
        );
    }
}

/// A (2, 3) torus knot: a closed space curve around which a parallel-transported frame comes
/// back rotated, unlike planar or mirror-symmetric loops.
#[derive(Debug)]
struct TrefoilKnot;

impl Curve<Vec3> for TrefoilKnot {
    fn point(&self, t: f32) -> Vec3 {
        let a = t * TAU;
        Vec3::new(
            a.sin() + 2.0 * (2.0 * a).sin(),
            a.cos() - 2.0 * (2.0 * a).cos(),
            -(3.0 * a).sin(),
        )
    }
}

#[test]
fn closed_frames_distribute_holonomy_twist() {
    let segments = 220;
    // Carried once around the knot without correction, the normal arrives more than a quarter
    // turn away from where it started: joined as-is, a tube would show a hard kink at the seam.
    let open = CurveFrames::compute(&TrefoilKnot, segments as u32, false);
    assert_vec3(open.tangents[segments], open.tangents[0], 1e-3);
    assert!(open.normals[segments].dot(open.normals[0]) < 0.0);

    // Closing the loop spreads that twist over every frame instead.
    let closed = CurveFrames::compute(&TrefoilKnot, segments as u32, true);
    assert_orthonormal_right_handed(&closed);
    assert_vec3(closed.normals[segments], closed.normals[0], 0.0);
    for (i, pair) in closed.normals.windows(2).enumerate() {
        assert!(
            pair[0].dot(pair[1]) > 10.0_f32.to_radians().cos(),
            "normals {i} and {} are more than 10 degrees apart",
            i + 1
        );
    }
}

#[test]
fn custom_curves_get_derived_tangents_lengths_and_sampling() {
    let circle = TiltedCircle;
    // Ellipse with semi-axes 2 and 2 (|(1.2, 1.6)| = 2): a radius-2 circle.
    assert!((circle.length() - 2.0 * TAU).abs() < 2e-2);
    let tangent = circle.tangent(0.0);
    assert_vec3(tangent, Vec3::new(0.0, 0.6, 0.8), 1e-3);
    assert_eq!(circle.points(10).len(), 11);
    assert_vec3(circle.point_at(0.5), Vec3::new(-2.0, 0.0, 0.0), 1e-2);
    assert_vec3(circle.tangent_at(0.5), Vec3::new(0.0, -0.6, -0.8), 1e-2);
}
