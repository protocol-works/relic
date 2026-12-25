//! Part of benchmark 2: what temporal anti-aliasing costs a frame at rest in scenes with many vertices
//! or many entries, against the same frame without it.

use relic_core::{LineSegments, Points, PointsMaterial};

use super::*;

const CLOUD_POINTS: usize = 1_000_000;
const CLOUD_SEGMENTS: usize = 500_000;

/// A still scene of a million points and half a million line segments in a box.
pub(super) fn cloud_scene() -> (Scene, Camera) {
    let mut scene = Scene::new().with_background(0x000000);
    let at = |i: usize, salt: i32| {
        let h = |k: i32| hash(i as i32, salt + k) - 0.5;
        Vec3::new(h(0) * 8.0, h(1) * 4.0, h(2) * 8.0)
    };
    let positions = (0..CLOUD_POINTS).map(|i| at(i, 0)).collect();
    scene.add_points(Points::new(
        positions,
        PointsMaterial::new([0.8, 0.9, 1.0], 0.02),
    ));
    let segments: Vec<[Vec3; 2]> = (0..CLOUD_SEGMENTS)
        .map(|i| {
            let a = at(i, 17);
            [a, a + at(i, 31) * 0.05]
        })
        .collect();
    scene.add_lines(LineSegments::new(&segments, [1.0, 0.6, 0.2, 1.0]));
    let camera = PerspectiveCamera::new(0.9, RETINA_WIDTH as f32 / RETINA_HEIGHT as f32, 0.1, 60.0)
        .look_at(Vec3::new(0.0, 3.0, 12.0), Vec3::ZERO)
        .into_camera();
    (scene, camera)
}

/// Prints the still cloud and the still `50,000`-mesh scatter with and without TAA.
pub(crate) fn bench_taa_at_rest(
    gpu: &GpuContext,
    target: &OffscreenTarget,
) -> Result<(), Box<dyn Error>> {
    let scenes = [
        ("1M points + 500k line segments", cloud_scene()),
        ("50k mesh nodes, still         ", {
            let (scene, camera, _) = scatter_scene(Scatter::Meshes { mixed: false });
            (scene, camera)
        }),
    ];
    for (name, (mut scene, camera)) in scenes {
        for (fx, post) in [
            ("FXAA      ", pbr_bench_postfx()),
            ("TAA, rest ", pbr_bench_postfx().with_taa(TaaConfig::new())),
        ] {
            let ms =
                bench_animated_frame(gpu, target, &mut &mut scene, &camera, true, post, |_, _| {})?;
            println!(
                "   · {name}, {fx}        : median {:8.3} ms/frame | mean {:8.3} ms/frame | p90 {:8.3} ms/frame",
                ms.median, ms.mean, ms.p90
            );
        }
    }
    Ok(())
}
