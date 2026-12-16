//! The sizes of [`super::EffectComposer`]'s bloom pyramid, and the prefilter that starts it
//! below half the image it reads.
//!
//! Bloom reads the HDR image that reaches the composite: the scene, or the TAA resolve's
//! output. Its pyramid halves that image's size level by level ([`MAX_BLOOM_MIPS`] levels at
//! most). While TAA upscales, that image is the output, larger than the scene the frame
//! rendered; the pyramid then keeps only the levels no larger than half the scene's size, as
//! when the scene renders at that size without upscaling, and its first level is filtered
//! straight from the output with [`BLOOM_WIDE_PREFILTER_WGSL`]. The levels it leaves out were
//! finer copies of the first one it keeps, so that level stands in for them: the composite
//! weighs it as heavily as the left-out levels and itself together, and bloom keeps its reach
//! and brightness; only its tightest glow softens.

use super::shaders::BLOOM_WGSL;
use super::{HDR_COLOR_FORMAT, MAX_BLOOM_MIPS, create_fullscreen_pipeline};

/// The levels of the bloom pyramid over a `source`-sized image whose scene rendered at
/// `scene` size: each half the size of the one before, from half the source size down to
/// `1 × 1` or [`MAX_BLOOM_MIPS`] levels, less the leading levels larger than half the scene's
/// size (at least one level is kept). Returns the sizes kept and how many were left out.
pub(super) fn bloom_levels(source: (u32, u32), scene: (u32, u32)) -> (Vec<(u32, u32)>, u32) {
    let mut levels = Vec::with_capacity(MAX_BLOOM_MIPS);
    let (mut w, mut h) = ((source.0 / 2).max(1), (source.1 / 2).max(1));
    for _ in 0..MAX_BLOOM_MIPS {
        levels.push((w, h));
        if w == 1 && h == 1 {
            break;
        }
        (w, h) = ((w / 2).max(1), (h / 2).max(1));
    }
    let limit = (scene.0.div_ceil(2), scene.1.div_ceil(2));
    let skipped = levels
        .iter()
        .take(levels.len() - 1)
        .take_while(|(w, h)| *w > limit.0 || *h > limit.1)
        .count();
    levels.drain(..skipped);
    (levels, skipped as u32)
}

/// How the composite and the last upsample weigh a pyramid that left out its `skipped` finest
/// levels, for the upsample weight `weight` between levels.
///
/// The full pyramid adds level `i` with weight `weight^i`. Standing in for the levels left
/// out, the first level kept is weighted by their sum and its own,
/// `G = Σ_{i ≤ skipped} weight^(i − skipped)` relative to the levels after it. The last
/// upsample adds the coarser levels with `weight / G` and the composite scales the result by
/// `weight^skipped · G`, so every level kept carries its full-pyramid weight. Returns
/// `(last upsample weight, composite gain)`: `(weight, 1)` when nothing was left out.
pub(super) fn skipped_level_weights(weight: f32, skipped: u32) -> (f32, f32) {
    if skipped == 0 {
        return (weight, 1.0);
    }
    let gain = (0..=skipped).map(|i| weight.powi(i as i32)).sum::<f32>();
    let kept = weight.powi(skipped as i32);
    (weight * kept / gain, gain)
}

/// Texels of the full pyramid's first level per axis of a first level kept after `skipped`
/// levels were left out.
pub(super) fn wide_prefilter_steps(skipped: u32) -> u32 {
    1_u32 << skipped.min(8)
}

/// The prefilter of a pyramid that starts more than twice below its source, a copy of
/// `fs_bloom_prefilter` (which stays as it is, so frames without upscaling keep their pixels)
/// run at several points per texel.
///
/// `texel_threshold.xy` is a source texel, as for `fs_bloom_prefilter`, and `params.z` the
/// texels of the full pyramid's first level (half the source) per axis of a texel written. Each
/// of those is filtered from the source exactly as `fs_bloom_prefilter` filters it, and the
/// texel written is their mean: the level the full pyramid would reach by box filtering, from
/// the same thresholded, firefly-weighted texels, so bloom is as bright as it is natively.
pub(super) const BLOOM_WIDE_PREFILTER_WGSL: &str = r#"
fn prefilter_at(uv: vec2<f32>, dt: vec2<f32>) -> vec3<f32> {
    let a = textureSampleLevel(src_tex, lin_sampler, uv + vec2<f32>(-1.0, -1.0) * dt, 0.0).rgb;
    let b = textureSampleLevel(src_tex, lin_sampler, uv + vec2<f32>( 1.0, -1.0) * dt, 0.0).rgb;
    let c = textureSampleLevel(src_tex, lin_sampler, uv + vec2<f32>(-1.0,  1.0) * dt, 0.0).rgb;
    let d = textureSampleLevel(src_tex, lin_sampler, uv + vec2<f32>( 1.0,  1.0) * dt, 0.0).rgb;
    let e = textureSampleLevel(src_tex, lin_sampler, uv + vec2<f32>(-2.0, -2.0) * dt, 0.0).rgb;
    let f = textureSampleLevel(src_tex, lin_sampler, uv + vec2<f32>( 2.0, -2.0) * dt, 0.0).rgb;
    let g = textureSampleLevel(src_tex, lin_sampler, uv + vec2<f32>(-2.0,  2.0) * dt, 0.0).rgb;
    let h = textureSampleLevel(src_tex, lin_sampler, uv + vec2<f32>( 2.0,  2.0) * dt, 0.0).rgb;
    let i = textureSampleLevel(src_tex, lin_sampler, uv + vec2<f32>( 0.0, -2.0) * dt, 0.0).rgb;
    let j = textureSampleLevel(src_tex, lin_sampler, uv + vec2<f32>(-2.0,  0.0) * dt, 0.0).rgb;
    let k = textureSampleLevel(src_tex, lin_sampler, uv + vec2<f32>( 2.0,  0.0) * dt, 0.0).rgb;
    let l = textureSampleLevel(src_tex, lin_sampler, uv + vec2<f32>( 0.0,  2.0) * dt, 0.0).rgb;
    let m = textureSampleLevel(src_tex, lin_sampler, uv, 0.0).rgb;

    let th = u.texel_threshold.z;
    let kn = u.texel_threshold.w;
    let g0 = soft_threshold((a + b + c + d) * 0.25, th, kn);
    let g1 = soft_threshold((e + i + j + m) * 0.25, th, kn);
    let g2 = soft_threshold((i + f + m + k) * 0.25, th, kn);
    let g3 = soft_threshold((j + m + g + l) * 0.25, th, kn);
    let g4 = soft_threshold((m + k + l + h) * 0.25, th, kn);

    let w0 = karis_weight(g0) * 0.5;
    let w1 = karis_weight(g1) * 0.125;
    let w2 = karis_weight(g2) * 0.125;
    let w3 = karis_weight(g3) * 0.125;
    let w4 = karis_weight(g4) * 0.125;
    let w_sum = max(w0 + w1 + w2 + w3 + w4, 1e-5);
    return max((g0 * w0 + g1 * w1 + g2 * w2 + g3 * w3 + g4 * w4) / w_sum, vec3<f32>(0.0));
}

@fragment
fn fs_bloom_prefilter_wide(in: FsOut) -> @location(0) vec4<f32> {
    let dt = u.texel_threshold.xy;
    let n = max(i32(u.params.z), 1);
    // Texels of the first full level are two source texels wide.
    let first = 2.0 * dt;
    let corner = in.uv - 0.5 * f32(n) * first;
    var sum = vec3<f32>(0.0);
    for (var y = 0; y < n; y = y + 1) {
        for (var x = 0; x < n; x = x + 1) {
            sum = sum + prefilter_at(corner + (vec2<f32>(f32(x), f32(y)) + 0.5) * first, dt);
        }
    }
    return vec4<f32>(sum / f32(n * n), 1.0);
}
"#;

/// Compiles the prefilter of [`BLOOM_WIDE_PREFILTER_WGSL`] against the bloom bind group layout.
pub(super) fn wide_prefilter_pipeline(
    device: &wgpu::Device,
    bgl: &wgpu::BindGroupLayout,
) -> wgpu::RenderPipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("relic-bloom-wide-prefilter-shader"),
        source: wgpu::ShaderSource::Wgsl(
            format!("{BLOOM_WGSL}\n{BLOOM_WIDE_PREFILTER_WGSL}").into(),
        ),
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("relic-bloom-wide-prefilter-pl"),
        bind_group_layouts: &[Some(bgl)],
        immediate_size: 0,
    });
    create_fullscreen_pipeline(
        device,
        "relic-bloom-wide-prefilter-pipeline",
        &layout,
        &shader,
        "fs_bloom_prefilter_wide",
        HDR_COLOR_FORMAT,
        None,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_pyramid_halves_its_source_and_skips_levels_larger_than_half_the_scene() {
        // Native: every level, from half the source.
        let (levels, skipped) = bloom_levels((2560, 1440), (2560, 1440));
        assert_eq!(skipped, 0);
        assert_eq!(
            levels,
            [(1280, 720), (640, 360), (320, 180), (160, 90), (80, 45)]
        );
        // Half-resolution scene: the first level is half the scene, the coarsest unchanged.
        let (levels, skipped) = bloom_levels((2560, 1440), (1280, 720));
        assert_eq!(skipped, 1);
        assert_eq!(levels, [(640, 360), (320, 180), (160, 90), (80, 45)]);
        // Two thirds: half the scene is 858 × 483, so the 1280 × 720 level goes.
        assert_eq!(bloom_levels((2560, 1440), (1715, 965)).1, 1);
        // A quarter: two levels go.
        let (levels, skipped) = bloom_levels((2560, 1440), (640, 360));
        assert_eq!((levels[0], skipped), ((320, 180), 2));
        // A tiny image keeps its last level.
        let (levels, skipped) = bloom_levels((4, 4), (1, 1));
        assert_eq!((levels.as_slice(), skipped), (&[(1, 1)][..], 1));
    }

    #[test]
    fn the_first_kept_level_carries_the_weight_of_the_levels_left_out() {
        assert_eq!(skipped_level_weights(0.85, 0), (0.85, 1.0));
        for skipped in 1..=3 {
            let w = 0.85_f32;
            let (last, gain) = skipped_level_weights(w, skipped);
            // The first kept level: every left-out level's weight and its own.
            let first: f32 = (0..=skipped).map(|i| w.powi(i as i32)).sum();
            assert!((gain - first).abs() < 1e-6);
            // The level after it: its full-pyramid weight `w^(skipped + 1)`.
            let next = gain * last;
            assert!(
                (next - w.powi(skipped as i32 + 1)).abs() < 1e-6,
                "{skipped}"
            );
        }
    }

    #[test]
    fn a_kept_level_covers_two_to_the_skipped_first_level_texels_per_axis() {
        assert_eq!(wide_prefilter_steps(0), 1);
        assert_eq!(wide_prefilter_steps(1), 2);
        assert_eq!(wide_prefilter_steps(2), 4);
    }
}
