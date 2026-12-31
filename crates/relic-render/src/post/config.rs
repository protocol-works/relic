//! Post-processing configuration for [`super::EffectComposer`]: tone mapping, SSAO, bloom,
//! selection outline, and the aggregate [`PostProcessConfig`].

use super::bokeh::BokehConfig;
#[cfg(feature = "postfx-cinematic")]
use super::cinematic::CinematicPostConfig;
use super::contact::ContactShadowConfig;
use super::film::{FilmGrainConfig, VignetteConfig};
use super::sdf_reflections::SdfReflectionsConfig;
use super::shafts::LightShaftConfig;
use super::smaa::SmaaConfig;
use super::ssr::SsrConfig;
use super::taa::TaaConfig;
use super::tsr::TsrConfig;
use super::upscale::UpscaleConfig;
#[cfg(feature = "lens-flare")]
use relic_core::LensFlareConfig;
#[cfg(feature = "weather-rain")]
use relic_core::RainConfig;
#[cfg(feature = "pbr-sss")]
use relic_core::SubsurfaceConfig;

/// Default Relic selection-outline gold in linear RGB (`srgb_to_linear([0.96, 0.78, 0.36])`).
const RELIC_GOLD_LINEAR: [f32; 3] = [0.911_407_6, 0.570_481_9, 0.106_539_24];

/// HDR-to-LDR display tone-mapping operator applied by [`super::EffectComposer`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ToneMapping {
    /// Linear clamp to `[0.0, 1.0]` with no dynamic-range compression.
    None,
    /// Global Reinhard curve (`hdr / (1.0 + hdr)`).
    Reinhard,
    /// Stephen Hill's RRT + ODT fitted ACES Filmic tone-mapping curve.
    #[default]
    Aces,
    /// Troy Sobotka / Benjamin Wrensch AgX display transform with smooth highlight desaturation.
    AgX,
    /// Khronos PBR Neutral display transform preserving saturated base colors with zero hue shift.
    PbrNeutral,
}

impl ToneMapping {
    pub(super) const fn code(self) -> f32 {
        match self {
            Self::None => 0.0,
            Self::Reinhard => 1.0,
            Self::Aces => 2.0,
            Self::AgX => 3.0,
            Self::PbrNeutral => 4.0,
        }
    }
}

/// Screen-space ambient occlusion settings for [`super::EffectComposer`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SsaoConfig {
    /// Whether depth-reconstructed SSAO and bilateral blur execute each frame.
    pub enabled: bool,
    /// View-space hemisphere sampling radius in world units (default `0.55`).
    pub radius: f32,
    /// View-space depth bias preventing flat-surface self-occlusion acne (default `0.025`).
    pub bias: f32,
    /// Ambient occlusion contrast multiplier (default `1.15`).
    pub intensity: f32,
    /// Whether SSAO sampling and separable bilateral blur run at half resolution
    /// (`width/2 × height/2`) with a bilateral depth-aware `2×2` upsample during composite
    /// (default `false` = full resolution).
    pub half_res: bool,
    /// Whether SSAO/VBGI sampling and separable bilateral blur run at quarter resolution
    /// (`width/4 × height/4`) with a bilateral depth+normal-aware `2×2` upsample during composite
    /// (default `false`). Takes precedence over [`Self::half_res`] when both are `true`.
    pub quarter_res: bool,
    /// Whether per-frame IGN angle rotation and motion-reprojected temporal accumulation with
    /// depth/normal disocclusion rejection are enabled (default `false`).
    pub temporal: bool,
    /// Approximates colored inter-reflection bounce in occluded crevices using Jiménez 2016's
    /// cubic multi-bounce polynomial so corners retain surface chroma instead of turning grey
    /// (default `true`).
    pub multi_bounce: bool,
    /// Computes a compact octahedral view-space bent normal (average unoccluded hemisphere
    /// direction) alongside ambient occlusion and applies Jiménez 2016 Ground-Truth Specular
    /// Occlusion (`specular_occlusion(NdotV, ao, roughness)`) with bent-normal IBL steering to
    /// eliminate glowing glossy crevices and interior IBL light leaks (default `false`).
    pub bent_normals: bool,
    /// Strength (`0.0..=1.0`, default `1.0`) of Jiménez Ground-Truth Specular Occlusion and
    /// bent-normal IBL steering applied when [`Self::bent_normals`] is enabled.
    pub specular_occlusion: f32,
    /// Upgrades SSAO to Visibility-Bitmask Screen-Space Indirect Lighting (Therrien et al. 2023),
    /// computing thin-geometry-accurate 32-bit sector ambient occlusion, bent normals, and
    /// 1-bounce colored diffuse global illumination (default `false` = classic SSAO unchanged).
    pub vbgi: bool,
    /// Linear radiance multiplier for 1-bounce indirect diffuse bounce when [`Self::vbgi`] is
    /// enabled (default `1.0`).
    pub gi_intensity: f32,
    /// Assumed world-space depth thickness of screen-space occluders when [`Self::vbgi`] is
    /// enabled, preventing thin railings and foliage from over-darkening surfaces behind them
    /// (default `0.35`).
    pub gi_thickness: f32,
}

impl Default for SsaoConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            radius: 0.55,
            bias: 0.025,
            intensity: 1.15,
            half_res: false,
            quarter_res: false,
            temporal: false,
            multi_bounce: true,
            bent_normals: false,
            specular_occlusion: 1.0,
            vbgi: false,
            gi_intensity: 1.0,
            gi_thickness: 0.35,
        }
    }
}

impl SsaoConfig {
    /// Returns an [`SsaoConfig`] with SSAO disabled (`enabled = false`).
    #[inline]
    #[must_use]
    pub const fn disabled() -> Self {
        Self {
            enabled: false,
            radius: 0.55,
            bias: 0.025,
            intensity: 1.15,
            half_res: false,
            quarter_res: false,
            temporal: false,
            multi_bounce: true,
            bent_normals: false,
            specular_occlusion: 1.0,
            vbgi: false,
            gi_intensity: 1.0,
            gi_thickness: 0.35,
        }
    }

    /// Enables or disables SSAO.
    #[inline]
    #[must_use]
    pub const fn with_enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }

    /// Sets the view-space hemisphere sampling radius (clamped to `>= 0.01` on upload).
    #[inline]
    #[must_use]
    pub const fn with_radius(mut self, radius: f32) -> Self {
        self.radius = radius;
        self
    }

    /// Sets the view-space depth self-occlusion bias.
    #[inline]
    #[must_use]
    pub const fn with_bias(mut self, bias: f32) -> Self {
        self.bias = bias;
        self
    }

    /// Sets the ambient occlusion intensity multiplier.
    #[inline]
    #[must_use]
    pub const fn with_intensity(mut self, intensity: f32) -> Self {
        self.intensity = intensity;
        self
    }

    /// Runs SSAO hemisphere sampling and separable bilateral blur at half resolution
    /// (`width/2 × height/2`) with a bilateral depth-aware `2×2` upsample during composite.
    #[inline]
    #[must_use]
    pub const fn with_half_res(mut self, half_res: bool) -> Self {
        self.half_res = half_res;
        self
    }

    /// Runs SSAO/VBGI sampling and separable bilateral blur at quarter resolution
    /// (`width/4 × height/4`) with a bilateral depth+normal-aware `2×2` upsample during composite.
    ///
    /// Takes precedence over [`Self::half_res`] when both are enabled. Pair with
    /// [`Self::with_temporal`] for temporally stable quarter-resolution indirect lighting.
    #[inline]
    #[must_use]
    pub const fn with_quarter_res(mut self, quarter_res: bool) -> Self {
        self.quarter_res = quarter_res;
        self
    }

    /// Enables or disables per-frame IGN slice rotation and motion-reprojected temporal
    /// accumulation with depth/normal disocclusion rejection and camera-cut reset.
    #[inline]
    #[must_use]
    pub const fn with_temporal(mut self, temporal: bool) -> Self {
        self.temporal = temporal;
        self
    }

    /// Enables or disables Jiménez 2016 multi-bounce colored ambient occlusion during composite.
    #[inline]
    #[must_use]
    pub const fn with_multi_bounce(mut self, multi_bounce: bool) -> Self {
        self.multi_bounce = multi_bounce;
        self
    }

    /// Enables or disables compact octahedral view-space bent-normal output, Jiménez 2016
    /// Ground-Truth Specular Occlusion (`GTSO`), and bent-normal IBL steering.
    #[inline]
    #[must_use]
    pub const fn with_bent_normals(mut self, bent_normals: bool) -> Self {
        self.bent_normals = bent_normals;
        self
    }

    /// Sets the strength (`0.0..=1.0`, clamped on upload) of Jiménez Ground-Truth Specular
    /// Occlusion and bent-normal IBL steering when [`Self::bent_normals`] is enabled.
    #[inline]
    #[must_use]
    pub const fn with_specular_occlusion(mut self, specular_occlusion: f32) -> Self {
        self.specular_occlusion = specular_occlusion;
        self
    }

    /// Enables or disables Visibility-Bitmask Screen-Space Indirect Lighting (VBGI: 32-bit
    /// sector bitmask AO + bent normals + 1-bounce colored diffuse GI).
    #[inline]
    #[must_use]
    pub const fn with_vbgi(mut self, vbgi: bool) -> Self {
        self.vbgi = vbgi;
        self
    }

    /// Sets the 1-bounce indirect diffuse GI radiance multiplier used when [`Self::vbgi`] is
    /// enabled (clamped to `>= 0.0` on upload).
    #[inline]
    #[must_use]
    pub const fn with_gi_intensity(mut self, gi_intensity: f32) -> Self {
        self.gi_intensity = gi_intensity;
        self
    }

    /// Sets the assumed world-space occluder depth thickness used by [`Self::vbgi`] so thin
    /// geometry only occludes its true angular sector (clamped to `>= 0.005` on upload).
    #[inline]
    #[must_use]
    pub const fn with_gi_thickness(mut self, gi_thickness: f32) -> Self {
        self.gi_thickness = gi_thickness;
        self
    }

    /// Resolution divisor for SSAO/VBGI targets (`4` for quarter-res, `2` for half-res, `1` for
    /// native full resolution).
    #[inline]
    pub(crate) const fn resolution_divisor(&self) -> u32 {
        if self.quarter_res {
            4
        } else if self.half_res {
            2
        } else {
            1
        }
    }

    /// Whether SSAO/VBGI executes below native resolution and requires bilateral upsampling.
    #[inline]
    pub(crate) const fn is_downsampled(&self) -> bool {
        self.quarter_res || self.half_res
    }

    /// Whether the classic depth-only SSAO stage should execute this frame.
    #[inline]
    pub(crate) const fn ssao_only_active(&self) -> bool {
        self.enabled && !self.vbgi && self.intensity > 0.0
    }

    /// Whether compact octahedral bent normals, Jiménez GTSO, and bent-normal IBL steering execute
    /// this frame.
    #[inline]
    pub(crate) const fn bent_normals_active(&self) -> bool {
        self.ssao_only_active() && self.bent_normals
    }

    /// Whether the Visibility-Bitmask SSGI (VBGI) stage should execute this frame.
    #[inline]
    pub(crate) const fn vbgi_active(&self) -> bool {
        self.enabled && self.vbgi && (self.intensity > 0.0 || self.gi_intensity > 0.0)
    }

    /// Whether either classic SSAO or VBGI executes this frame and reads scene depth.
    #[inline]
    pub(crate) const fn active(&self) -> bool {
        if self.vbgi {
            self.vbgi_active()
        } else {
            self.ssao_only_active()
        }
    }
}

/// Dual-filter HDR bloom settings for [`super::EffectComposer`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BloomConfig {
    /// Whether the HDR bloom downsample/upsample chain executes each frame.
    pub enabled: bool,
    /// Linear HDR luminance threshold above which pixels contribute to bloom (default `0.85`).
    pub threshold: f32,
    /// Soft-knee transition width around [`Self::threshold`] (default `0.35`).
    pub knee: f32,
    /// Final additive bloom composite strength (default `0.38`).
    pub intensity: f32,
    /// Tent-filter upsample spread & inter-mip accumulation radius (default `0.85`).
    pub radius: f32,
}

impl Default for BloomConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            threshold: 0.85,
            knee: 0.35,
            intensity: 0.38,
            radius: 0.85,
        }
    }
}

impl BloomConfig {
    /// Returns a [`BloomConfig`] with bloom disabled (`enabled = false`).
    #[inline]
    #[must_use]
    pub const fn disabled() -> Self {
        Self {
            enabled: false,
            threshold: 0.85,
            knee: 0.35,
            intensity: 0.38,
            radius: 0.85,
        }
    }

    /// Enables or disables HDR bloom.
    #[inline]
    #[must_use]
    pub const fn with_enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }

    /// Sets the linear HDR brightness threshold.
    #[inline]
    #[must_use]
    pub const fn with_threshold(mut self, threshold: f32) -> Self {
        self.threshold = threshold;
        self
    }

    /// Sets the soft-knee transition width around [`Self::threshold`].
    #[inline]
    #[must_use]
    pub const fn with_knee(mut self, knee: f32) -> Self {
        self.knee = knee;
        self
    }

    /// Sets the final bloom composite intensity multiplier.
    #[inline]
    #[must_use]
    pub const fn with_intensity(mut self, intensity: f32) -> Self {
        self.intensity = intensity;
        self
    }

    /// Sets the tent-filter upsample spread radius.
    #[inline]
    #[must_use]
    pub const fn with_radius(mut self, radius: f32) -> Self {
        self.radius = radius;
        self
    }
}

/// Post-processing silhouette selection outline configuration for [`super::EffectComposer`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OutlineConfig {
    /// Whether the selection outline composite executes (`false` by default).
    pub enabled: bool,
    /// **Linear** RGB outline tint (defaults to Relic gold `srgb_to_linear([0.96, 0.78, 0.36])`).
    pub color: [f32; 3],
    /// Anti-aliased ring width outside the silhouette in pixels (default `2.5`).
    pub thickness_px: f32,
    /// Outline opacity (`0.0..=1.0`) where scene geometry occludes the selected silhouette
    /// (default `0.22`).
    pub occluded_opacity: f32,
}

impl Default for OutlineConfig {
    fn default() -> Self {
        Self::disabled()
    }
}

impl OutlineConfig {
    /// Disabled selection outline configuration with default Relic gold styling.
    #[inline]
    #[must_use]
    pub const fn disabled() -> Self {
        Self {
            enabled: false,
            color: RELIC_GOLD_LINEAR,
            thickness_px: 2.5,
            occluded_opacity: 0.22,
        }
    }

    /// Enabled Relic gold (`srgb_to_linear([0.96, 0.78, 0.36])`) selection outline of
    /// `thickness_px` pixels.
    #[inline]
    #[must_use]
    pub const fn gold(thickness_px: f32) -> Self {
        Self {
            enabled: true,
            color: RELIC_GOLD_LINEAR,
            thickness_px,
            occluded_opacity: 0.22,
        }
    }

    /// Enabled selection outline from a **linear** RGB color and `thickness_px`.
    #[inline]
    #[must_use]
    pub const fn from_linear(color: [f32; 3], thickness_px: f32) -> Self {
        Self {
            enabled: true,
            color,
            thickness_px,
            occluded_opacity: 0.22,
        }
    }

    /// Enabled selection outline from an sRGB `0xRRGGBB` hex color and `thickness_px`.
    #[inline]
    #[must_use]
    pub fn from_hex(hex_srgb: u32, thickness_px: f32) -> Self {
        let linear = relic_core::color::srgb_to_linear(relic_core::color::hex_rgb(hex_srgb));
        Self::from_linear(linear, thickness_px)
    }

    /// Enables or disables the selection outline pass.
    #[inline]
    #[must_use]
    pub const fn with_enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }

    /// Sets the **linear** RGB outline color.
    #[inline]
    #[must_use]
    pub const fn with_color(mut self, color: [f32; 3]) -> Self {
        self.color = color;
        self
    }

    /// Sets the outline color from an sRGB `0xRRGGBB` hex literal.
    #[inline]
    #[must_use]
    pub fn with_color_hex(mut self, hex_srgb: u32) -> Self {
        self.color = relic_core::color::srgb_to_linear(relic_core::color::hex_rgb(hex_srgb));
        self
    }

    /// Sets the outline ring thickness in pixels.
    #[inline]
    #[must_use]
    pub const fn with_thickness_px(mut self, thickness_px: f32) -> Self {
        self.thickness_px = thickness_px;
        self
    }

    /// Sets the opacity (`0.0..=1.0`) applied to occluded silhouette edges.
    #[inline]
    #[must_use]
    pub const fn with_occluded_opacity(mut self, occluded_opacity: f32) -> Self {
        self.occluded_opacity = occluded_opacity;
        self
    }
}

/// Complete post-processing configuration consumed by [`super::EffectComposer`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PostProcessConfig {
    /// Depth-reconstructed screen-space ambient occlusion configuration.
    pub ssao: SsaoConfig,
    /// Jimenez dual-filter HDR bloom configuration.
    pub bloom: BloomConfig,
    /// HDR-to-LDR display tone-mapping curve (default [`ToneMapping::Aces`]).
    pub tone_mapping: ToneMapping,
    /// Linear pre-tonemap exposure multiplier (default `1.0`).
    pub exposure: f32,
    /// Whether FXAA 3.11 edge anti-aliasing runs after tone mapping (default `true`).
    pub fxaa: bool,
    /// Optional silhouette selection outline configuration (`enabled = false` by default).
    pub outline: OutlineConfig,
    /// Screen-space contact shadows (`enabled = false` by default).
    pub contact_shadows: ContactShadowConfig,
    /// Screen-space reflections (`enabled = false` by default).
    pub ssr: SsrConfig,
    /// World-Space SDF + Surface Radiance Cache specular reflections (`enabled = false` by
    /// default).
    pub sdf_reflections: SdfReflectionsConfig,
    /// Volumetric light shafts from shadow-casting lights (`enabled = false` by default).
    pub light_shafts: LightShaftConfig,
    /// Physical depth-of-field bokeh (`enabled = false` by default).
    pub bokeh: BokehConfig,
    /// SMAA 1× morphological anti-aliasing (`enabled = false` by default; replaces FXAA when
    /// enabled).
    pub smaa: SmaaConfig,
    /// Temporal anti-aliasing (`enabled = false` by default; replaces FXAA and SMAA when
    /// enabled).
    pub taa: TaaConfig,
    /// Temporal Super-Resolution (`TSR` / `FSR 2`-grade motion-vector temporal upscaler + HDR
    /// `RCAS` sharpening; `enabled = false` by default, supersedes TAA, SMAA, and FXAA when
    /// enabled).
    pub tsr: TsrConfig,
    /// Single-pass directional edge-aware spatial upscaling (`SGSR 1`) and anti-ringing
    /// contrast-adaptive sharpening (`FSR RCAS`; disabled by default).
    pub upscale: UpscaleConfig,
    /// Film grain added after tone mapping (`enabled = false` by default).
    pub film_grain: FilmGrainConfig,
    /// Vignette applied after tone mapping (`enabled = false` by default).
    pub vignette: VignetteConfig,
    /// Opt-in temporally filtered froxel volumetric fog (`None` by default = completely off,
    /// zero cost; executes on compute-capable devices when compiled with `--features compute`,
    /// and is a graceful no-op otherwise).
    pub froxel_fog: Option<FroxelFogConfig>,
    /// Opt-in hierarchical screen-space Radiance Cascades dynamic global illumination (`None` by
    /// default = completely off, zero cost and zero allocations; executes on compute-capable
    /// devices when compiled with `--features compute`, and is a graceful no-op otherwise).
    pub radiance_cascades: Option<RadianceCascadesConfig>,
    /// Opt-in 32-bit packed `Rg11b10Ufloat` HDR color/bloom/post-FX format (default `false` =
    /// `Rgba16Float`). Falls back gracefully to `Rgba16Float` when the device does not enable
    /// [`crate::HDR_COMPACT_FEATURES`].
    pub hdr_compact: bool,
    /// Opt-in cinematic display post-processing (chromatic aberration, CRT scanlines / phosphor
    /// grid, and camera motion blur; disabled by default).
    #[cfg(feature = "postfx-cinematic")]
    pub cinematic: CinematicPostConfig,
    /// Opt-in screen-space anamorphic lens flare, diffraction halo, and chromatic ghosts
    /// (`enabled = false` by default).
    #[cfg(feature = "lens-flare")]
    pub lens_flare: LensFlareConfig,
    /// Opt-in separable 2-pass (H + V) Jiménez / Burley screen-space subsurface scattering
    /// (`enabled = false` by default).
    #[cfg(feature = "pbr-sss")]
    pub subsurface: SubsurfaceConfig,
    /// Opt-in single-pass HDR weather rain streaks and world-space dynamic wetness ripples
    /// (`enabled = false` by default).
    #[cfg(feature = "weather-rain")]
    pub rain: RainConfig,
}

impl Default for PostProcessConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl PostProcessConfig {
    /// Default cinematic post-processing preset (SSAO + Bloom + ACES + Exposure `1.0` + FXAA,
    /// selection outline disabled until [`Self::with_outline`] is configured).
    #[inline]
    pub const fn new() -> Self {
        Self {
            ssao: SsaoConfig {
                enabled: true,
                radius: 0.55,
                bias: 0.025,
                intensity: 1.15,
                half_res: false,
                quarter_res: false,
                temporal: false,
                multi_bounce: true,
                vbgi: false,
                gi_intensity: 1.0,
                gi_thickness: 0.35,
                bent_normals: false,
                specular_occlusion: 1.0,
            },
            bloom: BloomConfig {
                enabled: true,
                threshold: 0.85,
                knee: 0.35,
                intensity: 0.38,
                radius: 0.85,
            },
            tone_mapping: ToneMapping::Aces,
            exposure: 1.0,
            fxaa: true,
            outline: OutlineConfig::disabled(),
            contact_shadows: ContactShadowConfig::disabled(),
            ssr: SsrConfig::disabled(),
            sdf_reflections: SdfReflectionsConfig::disabled(),
            light_shafts: LightShaftConfig::disabled(),
            bokeh: BokehConfig::disabled(),
            smaa: SmaaConfig::disabled(),
            taa: TaaConfig::disabled(),
            tsr: TsrConfig::disabled(),
            upscale: UpscaleConfig::disabled(),
            film_grain: FilmGrainConfig::disabled(),
            vignette: VignetteConfig::disabled(),
            froxel_fog: None,
            radiance_cascades: None,
            hdr_compact: false,
            #[cfg(feature = "postfx-cinematic")]
            cinematic: CinematicPostConfig::disabled(),
            #[cfg(feature = "lens-flare")]
            lens_flare: LensFlareConfig::disabled(),
            #[cfg(feature = "pbr-sss")]
            subsurface: SubsurfaceConfig::disabled(),
            #[cfg(feature = "weather-rain")]
            rain: RainConfig::disabled(),
        }
    }

    /// Replaces the [`SsaoConfig`].
    #[inline]
    #[must_use]
    pub const fn with_ssao(mut self, ssao: SsaoConfig) -> Self {
        self.ssao = ssao;
        self
    }

    /// Replaces the [`BloomConfig`].
    #[inline]
    #[must_use]
    pub const fn with_bloom(mut self, bloom: BloomConfig) -> Self {
        self.bloom = bloom;
        self
    }

    /// Sets the display [`ToneMapping`] operator.
    #[inline]
    #[must_use]
    pub const fn with_tone_mapping(mut self, tone_mapping: ToneMapping) -> Self {
        self.tone_mapping = tone_mapping;
        self
    }

    /// Sets the linear exposure multiplier applied prior to tone mapping.
    #[inline]
    #[must_use]
    pub const fn with_exposure(mut self, exposure: f32) -> Self {
        self.exposure = exposure;
        self
    }

    /// Enables or disables FXAA 3.11 anti-aliasing.
    #[inline]
    #[must_use]
    pub const fn with_fxaa(mut self, fxaa: bool) -> Self {
        self.fxaa = fxaa;
        self
    }

    /// Disables SSAO (`ssao.enabled = false`).
    #[inline]
    #[must_use]
    pub const fn without_ssao(mut self) -> Self {
        self.ssao.enabled = false;
        self
    }

    /// Disables HDR bloom (`bloom.enabled = false`).
    #[inline]
    #[must_use]
    pub const fn without_bloom(mut self) -> Self {
        self.bloom.enabled = false;
        self
    }

    /// Disables FXAA (`fxaa = false`).
    #[inline]
    #[must_use]
    pub const fn without_fxaa(mut self) -> Self {
        self.fxaa = false;
        self
    }

    /// Replaces the [`OutlineConfig`].
    #[inline]
    #[must_use]
    pub const fn with_outline(mut self, outline: OutlineConfig) -> Self {
        self.outline = outline;
        self
    }

    /// Disables the selection outline pass (`outline.enabled = false`).
    #[inline]
    #[must_use]
    pub const fn without_outline(mut self) -> Self {
        self.outline.enabled = false;
        self
    }

    /// Replaces the [`ContactShadowConfig`].
    #[inline]
    #[must_use]
    pub const fn with_contact_shadows(mut self, contact_shadows: ContactShadowConfig) -> Self {
        self.contact_shadows = contact_shadows;
        self
    }

    /// Replaces the [`SsrConfig`].
    #[inline]
    #[must_use]
    pub const fn with_ssr(mut self, ssr: SsrConfig) -> Self {
        self.ssr = ssr;
        self
    }

    /// Replaces the World-Space SDF + Surface Radiance Cache [`SdfReflectionsConfig`].
    #[inline]
    #[must_use]
    pub const fn with_sdf_reflections(mut self, sdf_reflections: SdfReflectionsConfig) -> Self {
        self.sdf_reflections = sdf_reflections;
        self
    }

    /// Disables World-Space SDF + Surface Radiance Cache reflections
    /// (`sdf_reflections.enabled = false`).
    #[inline]
    #[must_use]
    pub const fn without_sdf_reflections(mut self) -> Self {
        self.sdf_reflections.enabled = false;
        self
    }

    /// Replaces the [`LightShaftConfig`].
    #[inline]
    #[must_use]
    pub const fn with_light_shafts(mut self, light_shafts: LightShaftConfig) -> Self {
        self.light_shafts = light_shafts;
        self
    }

    /// Replaces the [`BokehConfig`].
    #[inline]
    #[must_use]
    pub const fn with_bokeh(mut self, bokeh: BokehConfig) -> Self {
        self.bokeh = bokeh;
        self
    }

    /// Replaces the [`SmaaConfig`] (SMAA takes over from FXAA while enabled).
    #[inline]
    #[must_use]
    pub const fn with_smaa(mut self, smaa: SmaaConfig) -> Self {
        self.smaa = smaa;
        self
    }

    /// Replaces the [`TaaConfig`] (TAA takes over from FXAA and SMAA while enabled).
    #[inline]
    #[must_use]
    pub const fn with_taa(mut self, taa: TaaConfig) -> Self {
        self.taa = taa;
        self
    }

    /// Replaces the Temporal Super-Resolution [`TsrConfig`] (TSR drives internal render resolution
    /// and supersedes TAA, SMAA, and FXAA while enabled).
    #[inline]
    #[must_use]
    pub const fn with_tsr(mut self, tsr: TsrConfig) -> Self {
        self.tsr = tsr;
        self
    }

    /// Disables Temporal Super-Resolution (`tsr.enabled = false`).
    #[inline]
    #[must_use]
    pub const fn without_tsr(mut self) -> Self {
        self.tsr.enabled = false;
        self
    }

    /// Whether either Temporal Super-Resolution ([`TsrConfig::enabled`]) or Temporal Anti-Aliasing
    /// ([`TaaConfig::enabled`]) is active.
    #[inline]
    #[must_use]
    pub const fn temporal_active(&self) -> bool {
        self.tsr.enabled || self.taa.enabled
    }

    /// Replaces the single-pass spatial upscaling and `RCAS` sharpening [`UpscaleConfig`].
    #[inline]
    #[must_use]
    pub const fn with_upscale(mut self, upscale: UpscaleConfig) -> Self {
        self.upscale = upscale;
        self
    }

    /// Sets the anti-ringing `RCAS` sharpening strength (`0.0..=1.0`) on [`Self::upscale`].
    #[inline]
    #[must_use]
    pub const fn with_sharpness(mut self, sharpness: f32) -> Self {
        self.upscale.sharpness = sharpness;
        self
    }

    /// Whether Temporal Super-Resolution ([`TsrConfig::upscales`]), TAA temporal upscaling
    /// ([`TaaConfig::upscales`]), or single-pass spatial upscaling ([`UpscaleConfig::upscales`])
    /// is enabled.
    #[inline]
    #[must_use]
    pub const fn upscales(&self) -> bool {
        self.tsr.upscales() || self.taa.upscales() || self.upscale.upscales()
    }

    /// Whether SMAA runs: enabled, and not superseded by TAA or TSR.
    #[inline]
    #[must_use]
    pub const fn smaa_active(&self) -> bool {
        self.smaa.enabled && !self.temporal_active()
    }

    /// Whether FXAA runs: enabled, and not superseded by SMAA, TAA, or TSR.
    #[inline]
    #[must_use]
    pub const fn fxaa_active(&self) -> bool {
        self.fxaa && !self.smaa.enabled && !self.temporal_active()
    }

    /// Replaces the [`FilmGrainConfig`].
    #[inline]
    #[must_use]
    pub const fn with_film_grain(mut self, film_grain: FilmGrainConfig) -> Self {
        self.film_grain = film_grain;
        self
    }

    /// Replaces the [`VignetteConfig`].
    #[inline]
    #[must_use]
    pub const fn with_vignette(mut self, vignette: VignetteConfig) -> Self {
        self.vignette = vignette;
        self
    }

    /// Enables opt-in temporally filtered froxel volumetric fog with `froxel_fog`.
    #[inline]
    #[must_use]
    pub const fn with_froxel_fog(mut self, froxel_fog: FroxelFogConfig) -> Self {
        self.froxel_fog = Some(froxel_fog);
        self
    }

    /// Disables froxel volumetric fog (`froxel_fog = None`).
    #[inline]
    #[must_use]
    pub const fn without_froxel_fog(mut self) -> Self {
        self.froxel_fog = None;
        self
    }

    /// Enables opt-in hierarchical screen-space Radiance Cascades dynamic global illumination.
    #[inline]
    #[must_use]
    pub const fn with_radiance_cascades(
        mut self,
        radiance_cascades: RadianceCascadesConfig,
    ) -> Self {
        self.radiance_cascades = Some(radiance_cascades);
        self
    }

    /// Disables screen-space Radiance Cascades dynamic global illumination
    /// (`radiance_cascades = None`, freeing any allocated GPU targets).
    #[inline]
    #[must_use]
    pub const fn without_radiance_cascades(mut self) -> Self {
        self.radiance_cascades = None;
        self
    }

    /// Requests 32-bit packed `Rg11b10Ufloat` HDR attachments (halving HDR color/bloom/stage
    /// bandwidth on devices created with [`crate::GpuContextOptions::with_hdr_compact`], falling
    /// back gracefully to `Rgba16Float` otherwise).
    #[inline]
    #[must_use]
    pub const fn with_hdr_compact(mut self, hdr_compact: bool) -> Self {
        self.hdr_compact = hdr_compact;
        self
    }

    /// Replaces the [`CinematicPostConfig`] (chromatic aberration, CRT scanlines / phosphor grid,
    /// and camera motion blur).
    #[cfg(feature = "postfx-cinematic")]
    #[inline]
    #[must_use]
    pub const fn with_cinematic(mut self, cinematic: CinematicPostConfig) -> Self {
        self.cinematic = cinematic;
        self
    }

    /// Whether the opt-in cinematic post-processing stage is active.
    #[cfg(feature = "postfx-cinematic")]
    #[inline]
    #[must_use]
    pub fn cinematic_active(&self) -> bool {
        self.cinematic.active()
    }

    /// Replaces the [`LensFlareConfig`] (screen-space anamorphic starburst, diffraction halo, and
    /// radial chromatic ghosts).
    #[cfg(feature = "lens-flare")]
    #[inline]
    #[must_use]
    pub const fn with_lens_flare(mut self, lens_flare: LensFlareConfig) -> Self {
        self.lens_flare = lens_flare;
        self
    }

    /// Whether the opt-in screen-space lens flare pass is active.
    #[cfg(feature = "lens-flare")]
    #[inline]
    #[must_use]
    pub fn lens_flare_active(&self) -> bool {
        self.lens_flare.active()
    }

    /// Replaces the [`SubsurfaceConfig`] (separable 2-pass Jiménez / Burley screen-space
    /// subsurface scattering).
    #[cfg(feature = "pbr-sss")]
    #[inline]
    #[must_use]
    pub const fn with_subsurface(mut self, subsurface: SubsurfaceConfig) -> Self {
        self.subsurface = subsurface;
        self
    }

    /// Whether the opt-in screen-space subsurface scattering stage is active.
    #[cfg(feature = "pbr-sss")]
    #[inline]
    #[must_use]
    pub fn subsurface_active(&self) -> bool {
        self.subsurface.active()
    }

    /// Replaces the [`RainConfig`] (single-pass HDR weather rain streaks and world-space dynamic
    /// wetness ripples).
    #[cfg(feature = "weather-rain")]
    #[inline]
    #[must_use]
    pub const fn with_rain(mut self, rain: RainConfig) -> Self {
        self.rain = rain;
        self
    }

    /// Whether the opt-in single-pass HDR weather rain & wetness stage is active.
    #[cfg(feature = "weather-rain")]
    #[inline]
    #[must_use]
    pub fn rain_active(&self) -> bool {
        self.rain.active()
    }

    /// Returns `true` when every post-processing stage is disabled, [`Self::tone_mapping`] is
    /// [`ToneMapping::None`], and [`Self::exposure`] is identity (`1.0`), so rendering directly
    /// into an LDR target produces the same result with zero HDR or fullscreen composite overhead.
    #[inline]
    #[must_use]
    pub fn is_noop(&self) -> bool {
        #[cfg(feature = "postfx-cinematic")]
        let cinematic_off = !self.cinematic_active();
        #[cfg(not(feature = "postfx-cinematic"))]
        let cinematic_off = true;
        #[cfg(feature = "lens-flare")]
        let lens_flare_off = !self.lens_flare_active();
        #[cfg(not(feature = "lens-flare"))]
        let lens_flare_off = true;
        #[cfg(feature = "pbr-sss")]
        let subsurface_off = !self.subsurface_active();
        #[cfg(not(feature = "pbr-sss"))]
        let subsurface_off = true;
        #[cfg(feature = "weather-rain")]
        let rain_off = !self.rain_active();
        #[cfg(not(feature = "weather-rain"))]
        let rain_off = true;
        !self.ssao.active()
            && !(self.bloom.enabled && self.bloom.intensity > 0.0)
            && self.tone_mapping == ToneMapping::None
            && (self.exposure - 1.0).abs() <= 1e-4
            && !self.fxaa_active()
            && !self.smaa_active()
            && !self.taa.enabled
            && !self.tsr.enabled
            && !self.upscale.active()
            && !(self.outline.enabled && self.outline.thickness_px > 0.0)
            && !self.contact_shadows.active()
            && !self.ssr.active()
            && !self.sdf_reflections.active()
            && !self.light_shafts.active()
            && !self.bokeh.active()
            && !self.film_grain.active()
            && !self.vignette.active()
            && self.froxel_fog.as_ref().is_none_or(|c| !c.active())
            && self.radiance_cascades.as_ref().is_none_or(|c| !c.active())
            && cinematic_off
            && lens_flare_off
            && subsurface_off
            && rain_off
    }
}

/// Opt-in temporally filtered froxel volumetric fog settings for [`super::EffectComposer`].
///
/// Uses a frustum-aligned 3D froxel grid (`96 × 54 × 48` `Rgba16Float`) evaluated by compute
/// shaders when compiled with `--features compute` on a compute-capable device, and falls back
/// to a zero-cost no-op otherwise.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FroxelFogConfig {
    /// Base volumetric extinction/scattering density per world unit at [`Self::base_height`]
    /// (default `0.025`).
    pub density: f32,
    /// Exponential vertical falloff rate above [`Self::base_height`]
    /// (`density * exp(-height_falloff * max(y - base_height, 0.0))`, default `0.15`;
    /// `0.0` produces uniform height density).
    pub height_falloff: f32,
    /// World-space `Y` height at which the fog reaches full [`Self::density`] (default `0.0`).
    pub base_height: f32,
    /// Henyey-Greenstein phase anisotropy `g` in `-0.95..=0.95`: positive values bias forward
    /// scattering toward the light, `0.0` scatters isotropically (default `0.5`).
    pub anisotropy: f32,
    /// Far distance of the froxel volume from the camera in world units (default `80.0`).
    pub max_distance: f32,
    /// Temporal reprojection blend weight in `0.0..=0.95` (`0.0` disables temporal history
    /// blending; default `0.85`).
    pub temporal_blend: f32,
    /// **Linear** RGB scattering albedo / tint of the participating medium
    /// (default `[0.85, 0.90, 0.96]`).
    pub scattering_color: [f32; 3],
    /// Multiplier on scene ambient irradiance scattered through the volume (default `0.25`).
    pub ambient_intensity: f32,
    /// Optional world-space axis-aligned bounding box `(min, max)` clamping froxel density and
    /// ray accumulation strictly inside a room or portal volume (default `None`).
    pub bounds: Option<([f32; 3], [f32; 3])>,
}

impl Default for FroxelFogConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl FroxelFogConfig {
    /// Default froxel volumetric fog preset (gentle golden-hour / atmospheric haze).
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            density: 0.025,
            height_falloff: 0.15,
            base_height: 0.0,
            anisotropy: 0.5,
            max_distance: 80.0,
            temporal_blend: 0.85,
            scattering_color: [0.85, 0.90, 0.96],
            ambient_intensity: 0.25,
            bounds: None,
        }
    }

    /// Sets the base volumetric density per world unit.
    #[inline]
    #[must_use]
    pub const fn with_density(mut self, density: f32) -> Self {
        self.density = density;
        self
    }

    /// Sets the exponential vertical density falloff rate above [`Self::base_height`].
    #[inline]
    #[must_use]
    pub const fn with_height_falloff(mut self, height_falloff: f32) -> Self {
        self.height_falloff = height_falloff;
        self
    }

    /// Sets the world-space `Y` base height of the fog layer.
    #[inline]
    #[must_use]
    pub const fn with_base_height(mut self, base_height: f32) -> Self {
        self.base_height = base_height;
        self
    }

    /// Sets the Henyey-Greenstein phase anisotropy `g` (clamped to `-0.95..=0.95` on upload).
    #[inline]
    #[must_use]
    pub const fn with_anisotropy(mut self, anisotropy: f32) -> Self {
        self.anisotropy = anisotropy;
        self
    }

    /// Sets the maximum distance of the froxel volume in world units.
    #[inline]
    #[must_use]
    pub const fn with_max_distance(mut self, max_distance: f32) -> Self {
        self.max_distance = max_distance;
        self
    }

    /// Sets the temporal history blend factor (clamped to `0.0..=0.95` on upload).
    #[inline]
    #[must_use]
    pub const fn with_temporal_blend(mut self, temporal_blend: f32) -> Self {
        self.temporal_blend = temporal_blend;
        self
    }

    /// Sets the **linear** RGB scattering tint.
    #[inline]
    #[must_use]
    pub const fn with_scattering_color(mut self, scattering_color: [f32; 3]) -> Self {
        self.scattering_color = scattering_color;
        self
    }

    /// Sets the scattering tint from an sRGB `0xRRGGBB` hex literal.
    #[inline]
    #[must_use]
    pub fn with_scattering_color_hex(mut self, hex_srgb: u32) -> Self {
        self.scattering_color =
            relic_core::color::srgb_to_linear(relic_core::color::hex_rgb(hex_srgb));
        self
    }

    /// Sets the ambient in-scattering intensity multiplier.
    #[inline]
    #[must_use]
    pub const fn with_ambient_intensity(mut self, ambient_intensity: f32) -> Self {
        self.ambient_intensity = ambient_intensity;
        self
    }

    /// Clips froxel volumetric scattering and ray accumulation strictly inside the world-space
    /// axis-aligned box `[min, max]`, preventing volumetric fog and light beams from leaking
    /// outside room walls/portals and skipping lighting evaluation on froxels outside the box.
    #[inline]
    #[must_use]
    pub const fn with_bounds(mut self, min: [f32; 3], max: [f32; 3]) -> Self {
        self.bounds = Some((min, max));
        self
    }

    /// Clears any world-space AABB clip set by [`Self::with_bounds`].
    #[inline]
    #[must_use]
    pub const fn without_bounds(mut self) -> Self {
        self.bounds = None;
        self
    }

    /// Whether this configuration would attenuate or scatter any light.
    #[inline]
    #[must_use]
    pub fn active(&self) -> bool {
        self.density > 0.0 && self.max_distance > 0.0
    }
}

/// Minimum supported number of hierarchical cascades in [`RadianceCascadesConfig::cascade_count`].
pub const MIN_RADIANCE_CASCADES: u32 = 3;

/// Maximum supported number of hierarchical cascades in [`RadianceCascadesConfig::cascade_count`].
pub const MAX_RADIANCE_CASCADES: u32 = 5;

/// Opt-in hierarchical screen-space Radiance Cascades dynamic global illumination settings for
/// [`super::EffectComposer`].
///
/// Traces deterministic, disjoint ray intervals coarse-to-fine against a half-resolution depth,
/// view-normal, and HDR radiance pyramid using WebGPU compute shaders when compiled with
/// `--features compute` on a compute-capable device, and falls back to a zero-cost no-op
/// otherwise. Requires zero ray-tracing hardware and zero temporal denoising.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RadianceCascadesConfig {
    /// Linear indirect diffuse irradiance multiplier composited before tone mapping
    /// (default `1.0`).
    pub intensity: f32,
    /// Number of coarse-to-fine radiance cascades, clamped to
    /// [`MIN_RADIANCE_CASCADES`]`..=`[`MAX_RADIANCE_CASCADES`] (`3..=5`, default `4`).
    pub cascade_count: u32,
    /// Base cascade-0 spatial probe spacing in full-resolution pixels, clamped to `2.0..=16.0`
    /// on upload (default `8.0`, i.e. `4` half-resolution pyramid texels).
    pub probe_spacing: f32,
    /// Multiplier on the raymarch step stride within each cascade interval, clamped to
    /// `0.25..=4.0` on upload (`1.0` default; smaller values march denser steps).
    pub ray_step_scale: f32,
    /// Far end of the coarsest cascade's world-space ray interval in world units
    /// (default `12.0`).
    pub max_distance: f32,
    /// Multiplier applied to unoccluded sky / far-plane radiance when coarsest-cascade rays escape
    /// into open sky (`depth >= 0.99999`, default `0.15`; `0.0` restricts GI strictly to on-screen
    /// surface inter-reflection).
    pub sky_intensity: f32,
}

impl Default for RadianceCascadesConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl RadianceCascadesConfig {
    /// Default screen-space Radiance Cascades preset (`4` cascades, `8 px` base probe spacing,
    /// `12.0` world-unit reach, `1.0` intensity).
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            intensity: 1.0,
            cascade_count: 4,
            probe_spacing: 8.0,
            ray_step_scale: 1.0,
            max_distance: 12.0,
            sky_intensity: 0.15,
        }
    }

    /// Sets the linear indirect diffuse irradiance multiplier (clamped to `>= 0.0` on upload).
    #[inline]
    #[must_use]
    pub const fn with_intensity(mut self, intensity: f32) -> Self {
        self.intensity = intensity;
        self
    }

    /// Sets the number of coarse-to-fine cascades (clamped to `3..=5` on upload).
    #[inline]
    #[must_use]
    pub const fn with_cascade_count(mut self, cascade_count: u32) -> Self {
        self.cascade_count = cascade_count;
        self
    }

    /// Sets the cascade-0 spatial probe spacing in full-resolution pixels (clamped to
    /// `2.0..=16.0` on upload).
    #[inline]
    #[must_use]
    pub const fn with_probe_spacing(mut self, probe_spacing: f32) -> Self {
        self.probe_spacing = probe_spacing;
        self
    }

    /// Sets the raymarch step-stride multiplier within each cascade interval (clamped to
    /// `0.25..=4.0` on upload).
    #[inline]
    #[must_use]
    pub const fn with_ray_step_scale(mut self, ray_step_scale: f32) -> Self {
        self.ray_step_scale = ray_step_scale;
        self
    }

    /// Sets the maximum world-space reach of the coarsest cascade in world units.
    #[inline]
    #[must_use]
    pub const fn with_max_distance(mut self, max_distance: f32) -> Self {
        self.max_distance = max_distance;
        self
    }

    /// Sets the sky radiance multiplier for rays escaping into unoccluded sky (`>= 0.0`).
    #[inline]
    #[must_use]
    pub const fn with_sky_intensity(mut self, sky_intensity: f32) -> Self {
        self.sky_intensity = sky_intensity;
        self
    }

    /// Clamped cascade count in [`MIN_RADIANCE_CASCADES`]`..=`[`MAX_RADIANCE_CASCADES`].
    #[inline]
    #[must_use]
    pub const fn sanitized_cascade_count(&self) -> u32 {
        if self.cascade_count < MIN_RADIANCE_CASCADES {
            MIN_RADIANCE_CASCADES
        } else if self.cascade_count > MAX_RADIANCE_CASCADES {
            MAX_RADIANCE_CASCADES
        } else {
            self.cascade_count
        }
    }

    /// Whether this configuration would contribute any indirect illumination.
    #[inline]
    #[must_use]
    pub fn active(&self) -> bool {
        self.intensity > 0.0 && self.max_distance > 0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn post_process_is_noop_only_when_all_effects_off_and_identity_tonemap() {
        let noop = PostProcessConfig::new()
            .without_ssao()
            .without_bloom()
            .without_fxaa()
            .with_tone_mapping(ToneMapping::None);
        assert!(noop.is_noop());
        assert!(!noop.with_tone_mapping(ToneMapping::Aces).is_noop());
        assert!(!noop.with_exposure(1.2).is_noop());
        assert!(!noop.with_fxaa(true).is_noop());
        assert!(!noop.with_light_shafts(LightShaftConfig::new()).is_noop());
        assert!(!PostProcessConfig::default().is_noop());
        assert!(!noop.hdr_compact);
        assert!(noop.with_hdr_compact(true).hdr_compact);
        assert!(!noop.upscales());
        assert!(!noop.with_upscale(UpscaleConfig::new()).is_noop());
        assert!(noop.with_upscale(UpscaleConfig::new()).upscales());
        assert!(!noop.with_sharpness(0.35).is_noop());
    }
}
