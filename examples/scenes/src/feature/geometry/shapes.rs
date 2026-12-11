//! Outlines, profiles, and centerlines the [`ProceduralGeometry`](super::ProceduralGeometry)
//! solids are built from.

use std::f32::consts::TAU;

use relic_core::glam::{Vec2, Vec3};
use relic_core::{CatmullRomCurve3, Curve, Path2D, QuadraticBezierCurve2, Shape2D};

/// A trefoil knot centerline.
#[derive(Debug)]
pub(super) struct TrefoilKnot {
    pub(super) scale: f32,
}

impl Curve<Vec3> for TrefoilKnot {
    fn point(&self, t: f32) -> Vec3 {
        let a = t * TAU;
        Vec3::new(
            a.sin() + 2.0 * (2.0 * a).sin(),
            a.cos() - 2.0 * (2.0 * a).cos(),
            -(3.0 * a).sin(),
        ) * self.scale
    }
}

/// A spur gear outline with a keyed bore and lightening holes.
pub(super) fn gear_shape(teeth: u32) -> Shape2D {
    let (root, tip) = (0.62, 0.78);
    let outline: Vec<Vec2> = (0..teeth * 4)
        .map(|i| {
            let radius = if i % 4 < 2 { tip } else { root };
            // Narrow the tooth crest relative to its root for a trapezoidal flank.
            let nudge = match i % 4 {
                0 => 0.18,
                1 => -0.18,
                _ => 0.0,
            };
            let angle = (i as f32 + nudge) / (teeth * 4) as f32 * TAU;
            Vec2::from_angle(angle) * radius
        })
        .collect();
    let mut gear = Shape2D::from_points(&outline).with_hole(Path2D::circle(Vec2::ZERO, 0.16));
    for i in 0..5 {
        let center = Vec2::from_angle(i as f32 / 5.0 * TAU + 0.3) * 0.39;
        gear.add_hole(Path2D::circle(center, 0.1));
    }
    gear
}

/// A heart drawn with four cubic Béziers.
pub(super) fn heart_shape() -> Shape2D {
    Shape2D::new(
        Path2D::new()
            .move_to(Vec2::new(0.0, -0.55))
            .cubic_to(
                Vec2::new(-0.2, -0.3),
                Vec2::new(-0.75, 0.0),
                Vec2::new(-0.75, 0.3),
            )
            .cubic_to(
                Vec2::new(-0.75, 0.75),
                Vec2::new(-0.15, 0.8),
                Vec2::new(0.0, 0.42),
            )
            .cubic_to(
                Vec2::new(0.15, 0.8),
                Vec2::new(0.75, 0.75),
                Vec2::new(0.75, 0.3),
            )
            .cubic_to(
                Vec2::new(0.75, 0.0),
                Vec2::new(0.2, -0.3),
                Vec2::new(0.0, -0.55),
            ),
    )
}

/// A goblet profile as `(radius, height)` pairs: a quadratic-Bézier bowl on a stepped stem, with
/// `curve_points` samples along each Bézier.
pub(super) fn goblet_profile(curve_points: u32) -> Vec<Vec2> {
    let mut profile = vec![
        Vec2::new(0.0, 0.0),
        Vec2::new(0.42, 0.0),
        Vec2::new(0.42, 0.05),
        Vec2::new(0.1, 0.14),
        Vec2::new(0.07, 0.62),
    ];
    let bowl = QuadraticBezierCurve2::new(
        Vec2::new(0.07, 0.62),
        Vec2::new(0.52, 0.72),
        Vec2::new(0.4, 1.3),
    );
    profile.extend(bowl.points(curve_points).into_iter().skip(1));
    // Rim thickness, then back down the inside of the bowl to the axis.
    profile.push(Vec2::new(0.36, 1.3));
    let inner = QuadraticBezierCurve2::new(
        Vec2::new(0.36, 1.3),
        Vec2::new(0.46, 0.78),
        Vec2::new(0.0, 0.7),
    );
    profile.extend(inner.points(curve_points).into_iter().skip(1));
    profile
}

/// The rising spline the rail profile is swept along.
pub(super) fn rail_spine() -> CatmullRomCurve3 {
    CatmullRomCurve3::new(vec![
        Vec3::new(-0.7, 0.12, 0.5),
        Vec3::new(-0.2, 0.5, -0.4),
        Vec3::new(0.35, 0.95, 0.4),
        Vec3::new(0.2, 1.45, -0.3),
        Vec3::new(-0.3, 1.75, 0.1),
    ])
}
