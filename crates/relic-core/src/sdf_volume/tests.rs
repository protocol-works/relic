use std::sync::Arc;

use glam::{Quat, Vec3};

use super::*;
use crate::geometry::{BoxGeometry, SphereGeometry, TorusGeometry, box_mesh, sphere_mesh};
use crate::material::StandardMaterial;
use crate::world::Mesh;

#[test]
fn analytic_and_bvh_mesh_primitives_have_exact_interior_surface_and_exterior_signs() {
    let box_prim = SdfPrimitive::identity(SdfPrimitiveShape::Box {
        half_extents: Vec3::new(1.0, 2.0, 1.5),
    });
    assert!((box_prim.signed_distance(Vec3::ZERO) - (-1.0)).abs() < 1.0e-5);
    assert!(box_prim.signed_distance(Vec3::new(1.0, 0.0, 0.0)).abs() < 1.0e-5);
    assert!((box_prim.signed_distance(Vec3::new(3.0, 0.0, 0.0)) - 2.0).abs() < 1.0e-5);

    let sphere_prim = SdfPrimitive::identity(SdfPrimitiveShape::Sphere { radius: 1.25 });
    assert!((sphere_prim.signed_distance(Vec3::ZERO) - (-1.25)).abs() < 1.0e-5);
    assert!(sphere_prim.signed_distance(Vec3::new(0.0, 1.25, 0.0)).abs() < 1.0e-5);
    assert!((sphere_prim.signed_distance(Vec3::new(0.0, 3.25, 0.0)) - 2.0).abs() < 1.0e-5);

    let cap_prim = SdfPrimitive::identity(SdfPrimitiveShape::Capsule {
        radius: 0.5,
        half_height: 1.0,
    });
    assert!((cap_prim.signed_distance(Vec3::new(0.0, 0.5, 0.0)) - (-0.5)).abs() < 1.0e-5);
    assert!(cap_prim.signed_distance(Vec3::new(0.0, 1.5, 0.0)).abs() < 1.0e-5);
    assert!((cap_prim.signed_distance(Vec3::new(0.0, 2.5, 0.0)) - 1.0).abs() < 1.0e-5);

    let cyl_prim = SdfPrimitive::identity(SdfPrimitiveShape::Cylinder {
        radius: 0.8,
        half_height: 1.5,
    });
    assert!(cyl_prim.signed_distance(Vec3::ZERO) < -0.79);
    assert!(cyl_prim.signed_distance(Vec3::new(0.8, 0.0, 0.0)).abs() < 1.0e-5);
    assert!((cyl_prim.signed_distance(Vec3::new(1.8, 0.0, 0.0)) - 1.0).abs() < 1.0e-5);

    let torus_prim = SdfPrimitive::identity(SdfPrimitiveShape::Torus {
        major_radius: 2.0,
        minor_radius: 0.5,
    });
    // Center hole of the XY torus is outside (+1.5 m), while inside the ring at (2, 0, 0) is -0.5 m!
    assert!((torus_prim.signed_distance(Vec3::ZERO) - 1.5).abs() < 1.0e-5);
    assert!((torus_prim.signed_distance(Vec3::new(2.0, 0.0, 0.0)) - (-0.5)).abs() < 1.0e-5);
    assert!(torus_prim.signed_distance(Vec3::new(2.5, 0.0, 0.0)).abs() < 1.0e-5);

    // SAH-BVH arbitrary triangle mesh: verify negative inside, zero on surface, positive outside
    // on both convex (box/sphere) and concave (torus with hole!) meshes.
    let mesh_box = SdfPrimitive::identity(SdfPrimitiveShape::from_mesh(Arc::new(box_mesh(
        Vec3::splat(2.0),
    ))));
    assert!((mesh_box.signed_distance(Vec3::ZERO) - (-1.0)).abs() < 1.0e-4);
    assert!(mesh_box.signed_distance(Vec3::new(1.0, 0.2, -0.3)).abs() < 1.0e-4);
    assert!((mesh_box.signed_distance(Vec3::new(2.5, 0.0, 0.0)) - 1.5).abs() < 1.0e-4);

    let mesh_sphere = SdfPrimitive::identity(SdfPrimitiveShape::from_mesh(Arc::new(sphere_mesh(
        1.5, 24, 32,
    ))));
    assert!(mesh_sphere.signed_distance(Vec3::new(0.2, -0.1, 0.3)) < -1.0);
    assert!(mesh_sphere.signed_distance(Vec3::new(0.0, 1.5, 0.0)).abs() < 0.02);
    assert!((mesh_sphere.signed_distance(Vec3::new(0.0, 3.5, 0.0)) - 2.0).abs() < 0.03);

    let torus_data = TorusGeometry::new(2.0, 0.5, 20, 36).to_mesh_data();
    let mesh_torus = SdfPrimitive::identity(SdfPrimitiveShape::from_mesh(Arc::new(torus_data)));
    // Origin is inside the root AABB of the torus mesh, yet in empty space inside the torus hole!
    assert!(
        mesh_torus.signed_distance(Vec3::ZERO) > 1.4,
        "torus hole must classify as positive exterior distance"
    );
    assert!(
        mesh_torus.signed_distance(Vec3::new(2.0, 0.0, 0.0)) < -0.42,
        "point inside torus tube must classify as negative interior distance"
    );
}

#[test]
fn baked_global_sdf_volume_interpolates_accurately_and_roundtrips_r16f_and_rgba8() {
    let cfg = GlobalSdfConfig::new()
        .with_bounds(Vec3::splat(-4.0), Vec3::splat(4.0))
        .with_resolution([48, 48, 48]);
    let prim = SdfPrimitive::identity(SdfPrimitiveShape::Sphere { radius: 1.6 })
        .with_rotation(Quat::from_rotation_y(0.4));
    let vol_a = GlobalSdfVolume::bake(cfg, std::slice::from_ref(&prim));
    let vol_b = GlobalSdfVolume::bake(cfg, std::slice::from_ref(&prim));

    // Bit-identical deterministic baking.
    assert_eq!(vol_a.volume_f32(), vol_b.volume_f32());

    let half_diag = vol_a.voxel_size().length() * 0.5;
    assert!((vol_a.sample_distance(Vec3::ZERO) - (-1.6)).abs() <= half_diag + 1.0e-3);
    assert!((vol_a.sample_distance(Vec3::new(0.6, 0.0, 0.0)) - (-1.0)).abs() < 0.03);
    assert!(vol_a.sample_distance(Vec3::new(1.6, 0.0, 0.0)).abs() < 0.03);
    assert!((vol_a.sample_distance(Vec3::new(3.1, 0.0, 0.0)) - 1.5).abs() < 0.03);

    let r16 = vol_a.volume_r16f();
    assert_eq!(r16.len(), 48 * 48 * 48);
    for (&exact, &half) in vol_a.volume_f32().iter().zip(&r16) {
        assert!((decode_sdf_f16(half) - exact).abs() <= 0.01);
    }

    let rgba8 = vol_a.volume_rgba8();
    assert_eq!(rgba8.len(), 48 * 48 * 48 * 4);
}

#[test]
fn dfss_penumbra_widens_monotonically_with_distance_from_occluder() {
    // Vertical wall/pillar edge at `x <= 0` (`x in [-3.0, 0.0]`, `y in [-2.0, 8.0]`, `z in [-1.5, 0.0]`)
    // blocking light coming straight along `-Z -> +Z` (`light_dir = (0, 0, -1)` toward occluder).
    let cfg = GlobalSdfConfig::new()
        .with_bounds(Vec3::new(-5.0, -3.0, -4.0), Vec3::new(5.0, 5.0, 8.0))
        .with_resolution([80, 40, 80])
        .with_penumbra_softness(0.18)
        .with_max_trace_steps(32);
    let wall = SdfPrimitive::identity(SdfPrimitiveShape::Box {
        half_extents: Vec3::new(1.5, 3.5, 0.6),
    })
    .with_xyz(-1.5, 1.0, -0.6);
    let volume = GlobalSdfVolume::bake(cfg, &[wall]);

    let light_dir = Vec3::NEG_Z;
    // Measure the 10%..90% penumbra transition width along X at four increasing receiver distances
    // `z_recv` from the occluder's back face (`z = 0.0`).
    let receiver_distances = [0.45_f32, 1.5, 3.0, 4.8];
    let mut widths = Vec::new();

    for &z_recv in &receiver_distances {
        let umbra = volume.trace_soft_shadow(Vec3::new(-0.9, 1.0, z_recv), light_dir);
        let lit = volume.trace_soft_shadow(Vec3::new(2.4, 1.0, z_recv), light_dir);
        assert!(umbra < 0.05, "deep umbra at z={z_recv} got {umbra}");
        assert!(lit > 0.95, "open sunlit at z={z_recv} got {lit}");

        let mut x_lo = None;
        let mut x_hi = None;
        for step in 0..=400 {
            let x = -0.8 + (step as f32 / 400.0) * 3.2;
            let s = volume.trace_soft_shadow(Vec3::new(x, 1.0, z_recv), light_dir);
            if x_lo.is_none() && s >= 0.15 {
                x_lo = Some(x);
            }
            if x_hi.is_none() && s >= 0.85 {
                x_hi = Some(x);
            }
        }
        let width = x_hi.unwrap_or(2.4) - x_lo.unwrap_or(-0.8);
        widths.push(width);
    }

    for pair in widths.windows(2) {
        assert!(
            pair[1] > pair[0] + 0.05,
            "penumbra width must widen strictly monotonically with occluder distance: {widths:?}"
        );
    }
}

#[test]
fn dfao_darkens_under_arch_and_overhang_relative_to_open_sky() {
    let mut scene = Scene::new();
    let mat = StandardMaterial::dielectric_hex(0xd8c3a5, 0.72);
    // Courtyard floor (`y in [-0.4, 0.0]`).
    scene.add_mesh(Mesh::new(BoxGeometry::new(16.0, 0.4, 16.0), mat).with_xyz(0.0, -0.2, 0.0));
    // Stone arch / portico centered at `(0, 0, 0)`: two thick piers at `x = ±1.35` and a low
    // overhead stone lintel roof at `y in [1.5, 2.2]`.
    scene.add_mesh(Mesh::new(BoxGeometry::new(0.7, 2.0, 3.0), mat).with_xyz(-1.35, 1.0, 0.0));
    scene.add_mesh(Mesh::new(BoxGeometry::new(0.7, 2.0, 3.0), mat).with_xyz(1.35, 1.0, 0.0));
    scene.add_mesh(Mesh::new(BoxGeometry::new(3.4, 0.7, 3.0), mat).with_xyz(0.0, 1.85, 0.0));
    // Decorative sphere well away from our open-sky test point.
    scene.add_mesh(Mesh::new(SphereGeometry::new(0.6, 16), mat).with_xyz(-5.0, 0.6, -5.0));

    let cfg = GlobalSdfConfig::new()
        .with_bounds(Vec3::new(-9.0, -1.0, -9.0), Vec3::new(9.0, 5.0, 9.0))
        .with_resolution([64, 32, 64])
        .with_dfao_radius(3.2)
        .with_dfao_strength(1.0)
        .with_dfao_steps(5);
    let volume = GlobalSdfVolume::bake_scene(cfg, &scene);

    let under_arch = volume.sample_dfao(Vec3::new(0.0, 0.02, 0.0), Vec3::Y);
    let arch_corner = volume.sample_dfao(Vec3::new(-0.85, 0.02, 0.0), Vec3::Y);
    let open_courtyard = volume.sample_dfao(Vec3::new(5.5, 0.02, 5.5), Vec3::Y);

    assert!(
        open_courtyard > 0.94,
        "open-sky courtyard floor must remain unoccluded (got {open_courtyard})"
    );
    assert!(
        under_arch < 0.70,
        "floor beneath low stone arch must show strong DFAO darkening (got {under_arch})"
    );
    assert!(
        arch_corner < under_arch,
        "inner pier/arch corner ({arch_corner}) should occlude even more than center ({under_arch})"
    );
}
