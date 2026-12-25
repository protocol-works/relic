//! The two fragment cutoffs of the sorted splat shader are a matter of speed only.

use super::*;

/// Peak signal-to-noise ratio in decibels between two 8-bit images; infinite when identical.
fn psnr(a: &[u8], b: &[u8]) -> f64 {
    let squared: u64 = a
        .iter()
        .zip(b)
        .map(|(a, b)| u64::from(a.abs_diff(*b)).pow(2))
        .sum();
    10.0 * (255.0 * 255.0 * a.len() as f64 / squared as f64).log10()
}

/// `count` splats with sizes and colors from `hash`, `scale` times an anisotropic base shape.
fn anisotropic_cloud(count: i32, scale: Vec3) -> GaussianSplatCloud {
    GaussianSplatCloud::from_splats(
        (0..count)
            .map(|i| {
                let unit = |channel| hash(i, channel) * 2.0 - 1.0;
                let shape = Vec3::new(0.01 + 0.03 * hash(i, 4), 0.01, 0.01 + 0.02 * hash(i, 5));
                GaussianSplat::new(
                    Vec3::new(unit(1), unit(2), unit(3)) * 1.5,
                    shape * scale,
                    Quat::from_euler(glam::EulerRot::XYZ, unit(6) * 3.0, unit(7), 0.0),
                )
                .with_color([hash(i, 8), hash(i, 9), hash(i, 10)])
                .with_opacity(0.02 + 0.98 * hash(i, 11))
            })
            .collect(),
    )
}

#[test]
fn both_fragment_cutoffs_draw_the_same_picture() {
    let mut contexts: Vec<GpuContext> = GpuContext::headless().into_iter().collect();
    let half = crate::GpuContextOptions::default().with_shader_f16(true);
    contexts.extend(
        GpuContext::headless_with(half)
            .ok()
            .filter(|gpu| crate::supports_shader_f16(&gpu.device)),
    );
    let views = [
        ("small", Vec3::ONE, 4.0),
        ("tiny", Vec3::splat(0.1), 4.0),
        ("large", Vec3::splat(20.0), 4.0),
        ("elongated", Vec3::new(8.0, 0.1, 0.05), 4.0),
        ("across the near plane", Vec3::splat(4.0), 0.5),
    ];
    for (gpu, samples) in contexts.iter().flat_map(|gpu| [(gpu, 1), (gpu, 4)]) {
        let formats = TargetFormats {
            samples,
            ..TargetFormats::default()
        };
        let target = OffscreenTarget::new(&gpu.device, SIZE.0, SIZE.1, formats);
        let passes = [SplatCutoff::Discard, SplatCutoff::BlendZero]
            .map(|cutoff| SplatPass::with_cutoff(&gpu.device, formats, cutoff));
        for (name, scale, distance) in views {
            let cloud = anisotropic_cloud(4_000, scale);
            let camera = camera_at(Vec3::new(0.0, 0.0, distance));
            let [discarded, blended] = passes.each_ref().map(|pass| {
                let mut mesh = pass
                    .upload(&gpu.device, &gpu.queue, &cloud)
                    .unwrap()
                    .with_sort_mode(SplatSortMode::Cpu);
                render(gpu, pass, &target, &mut [&mut mesh], &camera)
            });
            assert!(
                discarded.iter().filter(|&&v| v > 0).count() > 1_000,
                "{name}: the view shows splats"
            );
            let psnr = psnr(&discarded, &blended);
            assert!(psnr > 55.0, "{name}, {samples}x: {psnr:.1} dB");
        }
    }
}
