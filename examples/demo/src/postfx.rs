//! Per-scene post-processing presets and the CLI switches for the opt-in effects.

use relic::prelude::*;
use relic_example_scenes::{
    AntiAliasing, DEFAULT_TIER2_EXPOSURE, FeatureSdfReflections, FeatureSsr, FeatureTsr,
    FeatureTsrPreset, LightShafts, SceneKind,
};

use super::DemoWorld;

/// Opt-in post-processing effects requested on the command line.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct LazyFx {
    /// `--contact-shadows`
    pub(crate) contact_shadows: bool,
    /// `--ssr`
    pub(crate) ssr: bool,
    /// `--smaa`
    pub(crate) smaa: bool,
    /// `--taa`
    pub(crate) taa: bool,
    /// `--bokeh FOCUS_DISTANCE`
    pub(crate) bokeh_focus: Option<f32>,
    /// `--film-grain`
    pub(crate) film_grain: bool,
    /// `--vignette`
    pub(crate) vignette: bool,
    /// `--upscale RENDER_SCALE`: TAA upscaling from this fraction of the output resolution.
    pub(crate) upscale: Option<f32>,
}

impl LazyFx {
    /// Turns on the effect named by a value-less command-line `switch`. Returns `false` when
    /// the switch names no effect.
    pub(crate) fn set_switch(&mut self, switch: &str) -> bool {
        let effect = match switch {
            "--contact-shadows" => &mut self.contact_shadows,
            "--ssr" => &mut self.ssr,
            "--smaa" => &mut self.smaa,
            "--taa" => &mut self.taa,
            "--film-grain" => &mut self.film_grain,
            "--vignette" => &mut self.vignette,
            _ => return false,
        };
        *effect = true;
        true
    }

    /// Reads the value of a command-line `flag` that takes one (`--bokeh`, `--upscale`).
    /// Returns `Ok(false)` when the flag names no effect.
    pub(crate) fn set_value(&mut self, flag: &str, raw: &str) -> Result<bool, String> {
        let value = raw
            .trim()
            .parse::<f32>()
            .map_err(|_| format!("{flag} expects a number, got '{raw}'"))?;
        match flag {
            "--bokeh" => self.bokeh_focus = Some(value),
            "--upscale" if (EffectComposer::MIN_RENDER_SCALE..=1.0).contains(&value) => {
                self.upscale = Some(value);
            }
            "--upscale" => {
                let min = EffectComposer::MIN_RENDER_SCALE;
                return Err(format!("--upscale expects {min}..=1.0, got {raw}"));
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    /// The fraction of the output resolution the scene renders at: below `1.0` only with
    /// `--upscale`, which reconstructs the full resolution with TAA.
    pub(crate) fn render_scale(self) -> f32 {
        self.upscale.unwrap_or(1.0)
    }

    /// Enables the requested effects on top of a scene preset.
    pub(crate) fn apply(self, mut config: PostProcessConfig) -> PostProcessConfig {
        if self.contact_shadows {
            config = config.with_contact_shadows(ContactShadowConfig::new());
        }
        if self.ssr {
            config = config.with_ssr(SsrConfig::new());
        }
        if self.smaa {
            config = config.with_smaa(SmaaConfig::new());
        }
        if self.taa {
            config = config.with_taa(TaaConfig::new());
        }
        if self.upscale.is_some() {
            config = config.with_taa(TaaConfig::new().with_upscaling(true));
        }
        if let Some(focus) = self.bokeh_focus {
            config = config.with_bokeh(
                BokehConfig::new()
                    .with_focus_distance(focus)
                    .with_aperture_fstop(1.4)
                    .with_focal_length(85.0)
                    .with_max_blur(0.02),
            );
        }
        if self.film_grain {
            config = config.with_film_grain(FilmGrainConfig::new());
        }
        if self.vignette {
            config = config.with_vignette(VignetteConfig::new());
        }
        config
    }
}

/// `config` with the light shafts a feature scene asks for switched on.
pub(crate) fn with_light_shafts(
    config: PostProcessConfig,
    shafts: Option<LightShafts>,
) -> PostProcessConfig {
    let Some(shafts) = shafts else {
        return config;
    };
    let mut ls = LightShaftConfig::new()
        .with_intensity(shafts.intensity)
        .with_density(shafts.density)
        .with_max_distance(shafts.max_distance)
        .with_anisotropy(shafts.anisotropy);
    if let Some((min, max)) = shafts.bounds {
        ls = ls.with_bounds(min, max);
    }
    config.with_light_shafts(ls)
}

/// `config` with the anti-aliasing a feature scene asks for, unless the command line already
/// chose SMAA or TAA (`--smaa`, `--taa`).
pub(crate) fn with_anti_aliasing(
    config: PostProcessConfig,
    mode: Option<AntiAliasing>,
) -> PostProcessConfig {
    let Some(mode) = mode else {
        return config;
    };
    if config.smaa.enabled || config.taa.enabled {
        return config;
    }
    let config = config.with_fxaa(mode == AntiAliasing::Fxaa);
    match mode {
        AntiAliasing::Smaa => config.with_smaa(SmaaConfig::new()),
        AntiAliasing::Taa => config.with_taa(TaaConfig::new()),
        AntiAliasing::Off | AntiAliasing::Fxaa => config,
    }
}

pub(crate) fn with_tsr(config: PostProcessConfig, tsr: Option<FeatureTsr>) -> PostProcessConfig {
    let Some(tsr) = tsr else {
        return config;
    };
    let preset = match tsr.preset {
        FeatureTsrPreset::Native => TsrPreset::Native,
        FeatureTsrPreset::Quality => TsrPreset::Quality,
        FeatureTsrPreset::Balanced => TsrPreset::Balanced,
        FeatureTsrPreset::Performance => TsrPreset::Performance,
    };
    config.with_tsr(TsrConfig::from_preset(preset).with_sharpness(tsr.sharpness))
}

/// `config` with the screen-space reflections a feature scene asks for.
fn with_feature_ssr(config: PostProcessConfig, ssr: Option<FeatureSsr>) -> PostProcessConfig {
    let Some(ssr) = ssr else {
        return config;
    };
    if config.ssr.enabled {
        return config;
    }
    config.with_ssr(
        SsrConfig::new()
            .with_enabled(ssr.intensity > 0.0)
            .with_intensity(ssr.intensity)
            .with_max_distance(ssr.max_distance)
            .with_max_roughness(ssr.max_roughness)
            .with_temporal(ssr.temporal),
    )
}

/// `config` with the World-Space SDF reflections a feature scene asks for.
fn with_feature_sdf_reflections(
    config: PostProcessConfig,
    sdf: Option<FeatureSdfReflections>,
) -> PostProcessConfig {
    let Some(sdf) = sdf else {
        return config;
    };
    config.with_sdf_reflections(
        SdfReflectionsConfig::new()
            .with_enabled(sdf.enabled && sdf.intensity > 0.0)
            .with_intensity(sdf.intensity)
            .with_max_distance(sdf.max_distance)
            .with_max_steps(sdf.max_steps)
            .with_roughness_cutoff(sdf.roughness_cutoff)
            .with_sky_fallback(sdf.sky_fallback),
    )
}

impl DemoWorld {
    /// `config` with the effects the active scene itself asks for.
    pub(crate) fn scene_postfx(&self, config: PostProcessConfig) -> PostProcessConfig {
        match self.scene {
            SceneKind::Feature(id) => {
                let scene = self.features.get(id);
                let config = with_tsr(
                    with_anti_aliasing(
                        with_light_shafts(config, scene.light_shafts()),
                        scene.anti_aliasing(),
                    ),
                    scene.tsr(),
                );
                let config = with_feature_ssr(config, scene.ssr());
                with_feature_sdf_reflections(config, scene.sdf_reflections())
            }
            _ => config,
        }
    }

    pub(crate) fn toggle_postfx(&mut self) -> bool {
        self.postfx_enabled = !self.postfx_enabled;
        self.postfx_enabled
    }

    pub(crate) fn toggle_bloom(&mut self) -> bool {
        self.postfx_enabled = true;
        self.postfx_config.bloom.enabled = !self.postfx_config.bloom.enabled;
        self.postfx_config.bloom.enabled
    }

    pub(crate) fn toggle_ssao(&mut self) -> bool {
        self.postfx_enabled = true;
        self.postfx_config.ssao.enabled = !self.postfx_config.ssao.enabled;
        self.postfx_config.ssao.enabled
    }

    pub(crate) fn toggle_fxaa(&mut self) -> bool {
        self.postfx_enabled = true;
        self.postfx_config.fxaa = !self.postfx_config.fxaa;
        self.postfx_config.fxaa
    }

    pub(crate) fn cycle_tone_mapping(&mut self) -> ToneMapping {
        self.postfx_enabled = true;
        self.postfx_config.tone_mapping = next_tone_mapping(self.postfx_config.tone_mapping);
        self.postfx_config.tone_mapping
    }
}

pub(crate) fn default_postfx_for_scene(scene: SceneKind) -> PostProcessConfig {
    match scene {
        SceneKind::Sculpture => PostProcessConfig::new()
            .with_exposure(1.04)
            .with_bloom(
                BloomConfig::default()
                    .with_threshold(0.90)
                    .with_intensity(0.28),
            )
            .with_ssao(SsaoConfig::default().with_radius(0.42).with_intensity(0.95))
            .with_fxaa(true),
        SceneKind::Materials => PostProcessConfig::new()
            .with_exposure(1.05)
            .with_bloom(
                BloomConfig::default()
                    .with_threshold(0.95)
                    .with_intensity(0.26),
            )
            .with_ssao(SsaoConfig::default().with_radius(0.50).with_intensity(1.05))
            .with_fxaa(true),
        SceneKind::Tier1Lab => PostProcessConfig::new()
            .with_exposure(1.05)
            .with_bloom(
                BloomConfig::default()
                    .with_threshold(0.84)
                    .with_intensity(0.38),
            )
            .with_ssao(SsaoConfig::default().with_radius(0.55).with_intensity(1.10))
            .with_fxaa(true),
        SceneKind::Tier2Lab => PostProcessConfig::new()
            .with_exposure(DEFAULT_TIER2_EXPOSURE)
            .with_bloom(
                BloomConfig::default()
                    .with_threshold(0.82)
                    .with_intensity(0.46),
            )
            .with_ssao(SsaoConfig::default().with_radius(0.62).with_intensity(1.30))
            .with_fxaa(true),
        SceneKind::Tier3Studio => PostProcessConfig::new()
            .with_exposure(1.02)
            .with_bloom(
                BloomConfig::default()
                    .with_threshold(0.92)
                    .with_intensity(0.32),
            )
            .with_ssao(SsaoConfig::default().with_radius(0.55).with_intensity(1.15))
            .with_outline(OutlineConfig::gold(2.5))
            .with_fxaa(true),
        SceneKind::Tier4Arena => PostProcessConfig::new()
            .with_exposure(1.04)
            .with_bloom(
                BloomConfig::default()
                    .with_threshold(0.76)
                    .with_intensity(0.42),
            )
            .with_ssao(SsaoConfig::default().with_radius(0.58).with_intensity(1.12))
            .with_fxaa(true),
        SceneKind::Feature(_) => PostProcessConfig::new()
            .with_bloom(
                BloomConfig::default()
                    .with_threshold(0.95)
                    .with_intensity(0.2),
            )
            .with_ssao(SsaoConfig::default().with_radius(0.45).with_intensity(0.9))
            .with_fxaa(true),
    }
}

pub(crate) const fn scene_uses_postfx_by_default(_scene: SceneKind) -> bool {
    true
}

pub(crate) const fn next_tone_mapping(tm: ToneMapping) -> ToneMapping {
    match tm {
        ToneMapping::Aces => ToneMapping::AgX,
        ToneMapping::AgX => ToneMapping::PbrNeutral,
        ToneMapping::PbrNeutral => ToneMapping::Reinhard,
        ToneMapping::Reinhard => ToneMapping::None,
        ToneMapping::None => ToneMapping::Aces,
    }
}

pub(crate) const fn tone_mapping_label(tm: ToneMapping) -> &'static str {
    match tm {
        ToneMapping::Aces => "ACES",
        ToneMapping::AgX => "AgX",
        ToneMapping::PbrNeutral => "PBR Neutral",
        ToneMapping::Reinhard => "Reinhard",
        ToneMapping::None => "None",
    }
}
