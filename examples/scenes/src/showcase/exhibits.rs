//! Procedural geometry exhibits for the [`Showcase`](super::Showcase) runway: curves, 2D shapes,
//! and the extruded, lathed, and swept solids built from them.

use std::f32::consts::{FRAC_PI_2, TAU};

use relic_core::glam::{Quat, Vec2, Vec3};
use relic_core::{
    Bevel, BoxGeometry, CatmullRomCurve3, Curve, ExtrudeGeometry, ExtrudeOptions, Geometry,
    LatheGeometry, Mesh, NodeId, Path2D, QuadraticBezierCurve2, Scene, Shape2D, ShapeGeometry,
    StandardMaterial, TubeGeometry,
};

/// One labeled solid on the showcase runway.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Exhibit {
    /// Display name, also used for its caption.
    pub name: &'static str,
    /// Scene node holding the mesh.
    pub node: NodeId,
    /// World-space X of the exhibit on the runway.
    pub x: f32,
    /// Triangles in the generated mesh.
    pub triangles: usize,
}

/// A trefoil knot centerline.
#[derive(Debug)]
struct TrefoilKnot {
    scale: f32,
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
fn gear_shape(teeth: u32) -> Shape2D {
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
fn heart_shape() -> Shape2D {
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

/// A goblet profile as `(radius, height)` pairs: a quadratic-Bézier bowl on a stepped stem.
fn goblet_profile() -> Vec<Vec2> {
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
    profile.extend(bowl.points(16).into_iter().skip(1));
    // Rim thickness, then back down the inside of the bowl to the axis.
    profile.push(Vec2::new(0.36, 1.3));
    let inner = QuadraticBezierCurve2::new(
        Vec2::new(0.36, 1.3),
        Vec2::new(0.46, 0.78),
        Vec2::new(0.0, 0.7),
    );
    profile.extend(inner.points(16).into_iter().skip(1));
    profile
}

/// Adds the runway slab and returns its node.
pub(super) fn add_runway(scene: &mut Scene) -> NodeId {
    let runway = StandardMaterial::from_hex(0x50555f)
        .with_metallic(0.05)
        .with_roughness(0.78);
    scene.add(
        Mesh::new(BoxGeometry::new(11.6, 0.16, 4.2), runway)
            .with_name("Runway")
            .with_xyz(0.0, -0.08, 0.0),
    )
}

/// Adds a gold inlay strip along the front of the runway (a flat triangulated [`Shape2D`]).
pub(super) fn add_inlay(scene: &mut Scene) {
    let inlay = StandardMaterial::metal_hex(0xf4c75c, 0.35).with_double_sided(true);
    scene.add(
        Mesh::new(
            ShapeGeometry::new(&Shape2D::rounded_rect(11.0, 0.12, 0.06), 8),
            inlay,
        )
        .with_xyz(0.0, 0.004, 1.6)
        .with_rotation(Quat::from_rotation_x(-FRAC_PI_2)),
    );
}

/// Adds the six procedural solids to `scene`, left to right along the runway.
pub(super) fn add_exhibits(scene: &mut Scene) -> Vec<Exhibit> {
    let mut exhibits = Vec::with_capacity(6);
    let mut place = |name: &'static str,
                     geometry: Geometry,
                     material: StandardMaterial,
                     position: Vec3,
                     yaw: f32| {
        let triangles = geometry.to_mesh_data().triangle_count();
        let node = scene.add(
            Mesh::new(geometry, material)
                .with_name(name)
                .with_position(position)
                .with_rotation(Quat::from_rotation_y(yaw)),
        );
        exhibits.push(Exhibit {
            name,
            node,
            x: position.x,
            triangles,
        });
    };

    // Beveled star: hard 72° tips, rounded rim.
    place(
        "Beveled Star",
        ExtrudeGeometry::new(
            &Shape2D::star(0.8, 0.36, 5),
            &ExtrudeOptions::default()
                .with_depth(0.22)
                .with_bevel(Bevel::new(0.06, 0.05).with_segments(4)),
        ),
        StandardMaterial::gold(),
        Vec3::new(-4.45, 0.92, -0.1),
        0.35,
    );

    // Gear plate: six holes bridged into one outline, chamfered edges.
    place(
        "Gear Plate",
        ExtrudeGeometry::new(
            &gear_shape(14),
            &ExtrudeOptions::default()
                .with_depth(0.2)
                .with_curve_segments(10)
                .with_bevel(Bevel::chamfer(0.025, 0.025)),
        ),
        StandardMaterial::chrome(),
        Vec3::new(-2.65, 0.84, 0.1),
        -0.25,
    );

    // Lathed goblet with a hollow bowl.
    place(
        "Lathed Goblet",
        LatheGeometry::new(&goblet_profile(), 64),
        StandardMaterial::copper(),
        Vec3::new(-0.9, 0.0, 0.2),
        0.0,
    );

    // Closed tube along a trefoil knot on twist-free frames.
    place(
        "Trefoil Tube",
        TubeGeometry::new(&TrefoilKnot { scale: 0.27 }, 220, 0.085, 14, true),
        StandardMaterial::ceramic(),
        Vec3::new(0.95, 0.98, 0.0),
        0.2,
    );

    // Bézier heart with a deep rounded bevel.
    place(
        "Bezier Heart",
        ExtrudeGeometry::new(
            &heart_shape(),
            &ExtrudeOptions::default()
                .with_depth(0.12)
                .with_curve_segments(20)
                .with_bevel(Bevel::new(0.14, 0.12).with_segments(8)),
        ),
        StandardMaterial::from_hex(0xc62f3f)
            .with_metallic(0.15)
            .with_roughness(0.28),
        Vec3::new(2.8, 0.85, 0.1),
        -0.3,
    );

    // A rounded rail profile swept along a rising spline.
    let spine = CatmullRomCurve3::new(vec![
        Vec3::new(-0.7, 0.12, 0.5),
        Vec3::new(-0.2, 0.5, -0.4),
        Vec3::new(0.35, 0.95, 0.4),
        Vec3::new(0.2, 1.45, -0.3),
        Vec3::new(-0.3, 1.75, 0.1),
    ]);
    place(
        "Swept Rail",
        ExtrudeGeometry::along(
            &Shape2D::rounded_rect(0.34, 0.12, 0.05),
            &spine,
            false,
            &ExtrudeOptions::default()
                .with_steps(120)
                .with_curve_segments(6),
        ),
        StandardMaterial::obsidian(),
        Vec3::new(4.5, 0.0, 0.0),
        0.0,
    );

    exhibits
}
