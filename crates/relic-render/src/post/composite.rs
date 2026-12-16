//! Uniform block of [`super::EffectComposer`]'s tone-mapping composite pass.

use bytemuck::{Pod, Zeroable};

use super::config::PostProcessConfig;

/// Uniform block of the tone-mapping composite pass.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(super) struct CompositeUniforms {
    /// `[exposure, bloom_intensity, ssao_enabled, bloom_enabled]`.
    params: [f32; 4],
    /// `[tone_mapping_code, write_luma_to_alpha, 0.0, 0.0]`.
    mode: [f32; 4],
    /// `[intensity, radius, softness, 0.0]`; an `intensity` of `0.0` skips the vignette.
    vignette: [f32; 4],
    /// `[intensity, size_px, 0.0, 0.0]`; an `intensity` of `0.0` skips the grain.
    grain: [f32; 4],
    /// `[grain_seed, 0, 0, 0]`.
    seed: [u32; 4],
}

impl CompositeUniforms {
    /// Packs `config` for a frame whose composite applies ambient occlusion (`apply_ao`) and
    /// bloom (`apply_bloom`) and writes anti-aliasing luma to alpha (`write_luma`).
    pub(super) fn new(
        config: &PostProcessConfig,
        apply_ao: bool,
        apply_bloom: bool,
        write_luma: bool,
    ) -> Self {
        let flag = |on: bool| if on { 1.0 } else { 0.0 };
        let (vignette, grain) = (config.vignette, config.film_grain);
        Self {
            params: [
                config.exposure.max(0.0),
                config.bloom.intensity.max(0.0),
                flag(apply_ao),
                flag(apply_bloom),
            ],
            mode: [config.tone_mapping.code(), flag(write_luma), 0.0, 0.0],
            vignette: if vignette.active() {
                [
                    vignette.intensity.min(1.0),
                    vignette.radius.max(0.0),
                    vignette.softness.max(1e-4),
                    0.0,
                ]
            } else {
                [0.0; 4]
            },
            grain: if grain.active() {
                [grain.intensity, grain.size_px.max(1.0), 0.0, 0.0]
            } else {
                [0.0; 4]
            },
            seed: [grain.seed, 0, 0, 0],
        }
    }

    /// Scales the bloom intensity by `gain`: the weight of a bloom pyramid that left out its
    /// finest levels (`post/bloom.rs`).
    pub(super) fn with_bloom_gain(mut self, gain: f32) -> Self {
        self.params[1] *= gain;
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::post::{FilmGrainConfig, VignetteConfig};

    #[test]
    fn composite_uniforms_are_16_byte_aligned() {
        assert_eq!(std::mem::size_of::<CompositeUniforms>(), 80);
        assert_eq!(std::mem::size_of::<CompositeUniforms>() % 16, 0);
    }

    #[test]
    fn grain_and_vignette_are_off_by_default_and_upload_nothing_while_off() {
        let config = PostProcessConfig::new();
        assert!(!config.film_grain.enabled && !config.vignette.enabled);
        assert_eq!(FilmGrainConfig::default(), FilmGrainConfig::disabled());
        assert_eq!(VignetteConfig::default(), VignetteConfig::disabled());

        let off = CompositeUniforms::new(&config, true, true, true);
        assert_eq!(off.vignette, [0.0; 4]);
        assert_eq!(off.grain, [0.0; 4]);

        // Zero strength counts as off even when enabled.
        let zero = config
            .with_film_grain(FilmGrainConfig::new().with_intensity(0.0))
            .with_vignette(VignetteConfig::new().with_intensity(0.0));
        let zero = CompositeUniforms::new(&zero, true, true, true);
        assert_eq!((zero.vignette, zero.grain), ([0.0; 4], [0.0; 4]));
    }

    #[test]
    fn enabled_grain_and_vignette_upload_sanitized_parameters() {
        let config = PostProcessConfig::new()
            .with_film_grain(
                FilmGrainConfig::new()
                    .with_intensity(0.1)
                    .with_size_px(0.25)
                    .with_seed(7),
            )
            .with_vignette(
                VignetteConfig::new()
                    .with_intensity(3.0)
                    .with_radius(-1.0)
                    .with_softness(0.0),
            );
        let u = CompositeUniforms::new(&config, false, false, false);
        assert_eq!(u.grain, [0.1, 1.0, 0.0, 0.0]);
        assert_eq!(u.seed, [7, 0, 0, 0]);
        assert_eq!(u.vignette, [1.0, 0.0, 1e-4, 0.0]);
    }
}
