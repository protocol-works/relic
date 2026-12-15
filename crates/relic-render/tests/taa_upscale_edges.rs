//! GPU test that a high-contrast edge in motion stays straight under temporal upscaling
//! ([`TaaConfig::upscale`]): pixels that a frame's jittered samples miss must still follow the
//! frame, or the edge steps on the input grid row by row.
//!
//! Skips (passes) when no GPU adapter is available, e.g. on CI runners or in sandboxes.

use relic_core::glam::{Quat, Vec3};
use relic_core::{BoxGeometry, Camera, Mesh, Scene, StandardMaterial};
use relic_render::{GpuContext, PostProcessConfig, TaaConfig};

mod taa_support;

use taa_support::*;

/// A bright plate filling the left of the view on black, its right edge a few degrees off
/// vertical: a long silhouette that crosses the pixel columns slowly.
fn plate() -> Scene {
    let mut scene = Scene::new().with_background(0x000000);
    scene.add_mesh(
        Mesh::new(
            BoxGeometry::new(4.0, 8.0, 0.05),
            StandardMaterial::emissive_hex(0xffffff, 0.3),
        )
        .with_xyz(-2.0, 0.0, 0.0)
        .with_rotation(Quat::from_rotation_z(0.06)),
    );
    scene
}

/// The camera `frame` frames into a pan to the right of about two output pixels a frame.
fn panning(frame: u32) -> Camera {
    let x = -0.4 + frame as f32 * 0.045;
    camera().look_at(Vec3::new(x, 0.0, 4.0), Vec3::new(x, 0.0, 0.0))
}

/// How stepped the plate's edge is, in output pixels: each row's edge position from its
/// coverage (the row's luma over the plate's), less a straight line fitted through them, and the
/// mean jump of that residual from one row to the next.
fn jaggedness(frame: &Frame) -> f32 {
    let rows: Vec<(f32, f32)> = (8..H - 8)
        .map(|y| {
            let plate = frame.luma(2, y).max(1e-4);
            let covered: f32 = (0..W).map(|x| frame.luma(x, y)).sum();
            (y as f32, covered / plate)
        })
        .collect();
    let n = rows.len() as f32;
    let (my, mx) = rows
        .iter()
        .fold((0.0, 0.0), |(a, b), (y, x)| (a + y / n, b + x / n));
    let (cov, var) = rows.iter().fold((0.0, 0.0), |(a, b), (y, x)| {
        (a + (y - my) * (x - mx), b + (y - my) * (y - my))
    });
    let slope = cov / var;
    let residual: Vec<f32> = rows
        .iter()
        .map(|(y, x)| x - mx - slope * (y - my))
        .collect();
    residual
        .windows(2)
        .map(|w| (w[1] - w[0]).abs())
        .sum::<f32>()
        / (residual.len() - 1) as f32
}

/// The edge's mean jaggedness over the second half of a 24-frame pan, drawn with `post` into a
/// `W × H` output that the scene renders at `scale` of.
fn panned_jaggedness(gpu: &GpuContext, post: PostProcessConfig, scale: f32) -> f32 {
    let scene = plate();
    let mut rig = Rig::new(gpu, W, H, 1);
    rig.composer.set_render_scale(scale);
    let mut sum = 0.0;
    for i in 0..24 {
        let frame = rig.render(&scene, &panning(i), post);
        if i >= 12 {
            sum += jaggedness(&frame) / 12.0;
        }
    }
    sum
}

#[test]
fn a_moving_edge_upscaled_from_half_resolution_steps_no_more_than_without_anti_aliasing() {
    let Some(gpu) = gpu() else { return };
    let upscaled = bare().with_taa(TaaConfig::new().with_upscaling(true));
    let off = panned_jaggedness(&gpu, bare(), 1.0);
    let native = panned_jaggedness(&gpu, taa(), 1.0);
    let up67 = panned_jaggedness(&gpu, upscaled, 2.0 / 3.0);
    let up50 = panned_jaggedness(&gpu, upscaled, 0.5);
    eprintln!(
        "moving edge, mean row-to-row jump: no AA {off:.3} px, native TAA {native:.3} px, \
         upscaled from 67% {up67:.3} px, from 50% {up50:.3} px"
    );
    // A straight edge aliased at the output resolution steps about a tenth of a pixel a row
    // on average, and native TAA about half that. Upscaled from half resolution, the pixels a
    // frame's samples miss must not let the edge step on the input grid (it did by more than
    // without anti-aliasing, at about two and a half times native TAA).
    assert!(
        up50 < off && up50 < 2.0 * native,
        "50%: {up50} px against {off} px without AA and {native} px native"
    );
    assert!(up67 < off, "67%: {up67} px against {off} px without AA");
}
