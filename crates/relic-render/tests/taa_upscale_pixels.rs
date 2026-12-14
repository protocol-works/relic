//! GPU tests that sizes given in pixels mean output pixels while TAA upscales
//! ([`TaaConfig::upscale`]): the selection outline's thickness and constant-size points come out
//! as large upscaled from half resolution as natively.
//!
//! Skips (passes) when no GPU adapter is available, e.g. on CI runners or in sandboxes.

use relic_core::glam::{Quat, Vec3};
use relic_core::{BoxGeometry, Mesh, Points, PointsMaterial, Scene, StandardMaterial};
use relic_render::{OutlineConfig, PostProcessConfig, TaaConfig};

mod taa_support;

use taa_support::*;

/// Converged energy of `scene` drawn with `post` natively and upscaled from half resolution.
fn energies(gpu: &relic_render::GpuContext, scene: &Scene, post: PostProcessConfig) -> (f32, f32) {
    let cam = camera();
    let (native, _) = Rig::new(gpu, W, H, 1).converge(scene, &cam, post.with_taa(TaaConfig::new()));
    let mut rig = Rig::new(gpu, W, H, 1);
    rig.composer.set_render_scale(0.5);
    let upscaling = TaaConfig::new().with_upscaling(true);
    let (up, _) = rig.converge(scene, &cam, post.with_taa(upscaling));
    assert!(rig.composer.taa_upscaling());
    (native.energy(), up.energy())
}

#[test]
fn the_selection_outline_is_as_thick_upscaled_as_natively() {
    let Some(gpu) = gpu() else { return };
    // A black slab on black: only its white ring shows.
    let mut scene = Scene::new().with_background(0x000000);
    let slab = scene.add_mesh(
        Mesh::new(
            BoxGeometry::new(1.4, 0.9, 0.1),
            StandardMaterial::emissive_hex(0x000000, 0.0),
        )
        .with_rotation(Quat::from_rotation_z(0.3)),
    );
    scene.set_outlined_nodes([slab]);
    for thickness in [1.0, 2.5] {
        let post = bare().with_outline(OutlineConfig::from_linear([1.0, 1.0, 1.0], thickness));
        let (native, up) = energies(&gpu, &scene, post);
        eprintln!("outline {thickness} px: energy native {native:.1}, upscaled {up:.1}");
        assert!(native > 50.0, "the ring shows ({native})");
        assert!(
            (up / native - 1.0).abs() < 0.2,
            "{thickness} px ring: upscaled {up} vs native {native}"
        );
    }
}

#[test]
fn constant_size_points_are_as_large_upscaled_as_natively() {
    let Some(gpu) = gpu() else { return };
    let mut scene = Scene::new().with_background(0x000000);
    let positions = (0..5)
        .map(|i| Vec3::new(-1.2 + i as f32 * 0.6, 0.0, 0.0))
        .collect();
    scene.add_points(Points::new(
        positions,
        PointsMaterial::new([1.0, 1.0, 1.0], 6.0).with_size_attenuation(false),
    ));
    let (native, up) = energies(&gpu, &scene, bare());
    eprintln!("6 px points: energy native {native:.1}, upscaled {up:.1}");
    assert!(native > 20.0, "the points show ({native})");
    assert!(
        (up / native - 1.0).abs() < 0.2,
        "points: upscaled {up} vs native {native}"
    );
}
