//! GPU test that TAA resolves a still view far from the world origin as sharply as the same view
//! at the origin: the history must be reprojected onto the pixel it came from wherever the
//! camera is, natively and while upscaling ([`TaaConfig::upscale`]).
//!
//! Skips (passes) when no GPU adapter is available, e.g. on CI runners or in sandboxes.

use relic_core::glam::{Quat, Vec3};
use relic_core::{BoxGeometry, Camera, Mesh, PerspectiveCamera, Scene, StandardMaterial};
use relic_render::{GpuContext, PostProcessConfig, TaaConfig};

mod taa_support;

use taa_support::*;

/// Output size: large enough that the reprojection's rounding far from the origin, a fraction
/// of a pixel at 1600 pixels across, shows in the image.
const WIDTH: u32 = 800;
const HEIGHT: u32 = 450;

/// Thin tilted emissive wires and a slab on black, moved by `offset`, with a camera 4 m in
/// front of them that has a near plane of 5 cm and a far plane of 900 m.
fn wires_at(offset: Vec3) -> (Scene, Camera) {
    let mut scene = Scene::new().with_background(0x000000);
    let white = StandardMaterial::emissive_hex(0xffffff, 0.3);
    for i in 0..7 {
        let width = 0.025 - i as f32 * 0.0025;
        scene.add_mesh(
            Mesh::new(BoxGeometry::new(width, 2.4, 0.02), white)
                .with_xyz(offset.x - 1.6 + i as f32 * 0.5, offset.y, offset.z)
                .with_rotation(Quat::from_rotation_z(0.06 + i as f32 * 0.05)),
        );
    }
    scene.add_mesh(
        Mesh::new(BoxGeometry::new(1.2, 0.6, 0.05), white)
            .with_xyz(offset.x + 0.9, offset.y - 0.9, offset.z)
            .with_rotation(Quat::from_rotation_z(0.21)),
    );
    let camera = PerspectiveCamera::new(1.082, WIDTH as f32 / HEIGHT as f32, 0.05, 900.0)
        .look_at(offset + Vec3::new(0.0, 0.0, 4.0), offset)
        .into_camera();
    (scene, camera)
}

/// Mean luma difference between the scene converged with `post` at the origin and 190 m from
/// it, rendered at `scale` of the output.
fn far_difference(gpu: &GpuContext, post: PostProcessConfig, scale: f32) -> f32 {
    let [near, far] = [Vec3::ZERO, Vec3::new(25.7, 7.5, 188.0)].map(|offset| {
        let (scene, camera) = wires_at(offset);
        let mut rig = Rig::new(gpu, WIDTH, HEIGHT, 1);
        rig.composer.set_render_scale(scale);
        rig.converge(&scene, &camera, post).0
    });
    far.error(&near)
}

#[test]
fn a_still_view_far_from_the_origin_converges_like_the_same_view_at_the_origin() {
    let Some(gpu) = gpu() else { return };
    // Without TAA the two differ only by how the rasterizer rounds the far positions.
    let plain = far_difference(&gpu, bare(), 1.0);
    let native = far_difference(&gpu, taa(), 1.0);
    let upscaled = far_difference(
        &gpu,
        bare().with_taa(TaaConfig::new().with_upscaling(true)),
        0.5,
    );
    eprintln!(
        "far from the origin vs at it: no AA {plain:.5}, native TAA {native:.5}, 50% upscaled \
         {upscaled:.5}"
    );
    assert!(native < 1e-4, "native TAA: {native}");
    assert!(upscaled < 1e-4, "upscaled: {upscaled}");
}
