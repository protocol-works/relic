//! Physically-based character shading material descriptors: Marschner / Chiang 2016 dual-specular
//! hair ([`MarschnerHairParams`]) and Snell-refracted cornea/iris eye ([`EyeParams`]).
//!
//! Attached to [`StandardMaterial`] / [`crate::PhysicalMaterial`] via
//! [`StandardMaterial::with_marschner_hair`] and [`StandardMaterial::with_eye`]. `relic-render`
//! compiles dedicated pipeline-specialized WGSL permutations for each so standard, coated, and
//! general physical materials pay zero ALU or register overhead.

use super::StandardMaterial;
use crate::color::{hex_rgb, srgb_to_linear};

/// Physically-based Marschner (2003) / d'Eon (2011) / Chiang (2016) hair fiber shading parameters.
///
/// Models three primary scattering modes of a keratin cylinder with tilted overlapping cuticle
/// scales (`ior ≈ 1.55`, `cuticle_tilt ≈ 3°`) plus Zinke (2008) dual-scattering energy
/// compensation:
/// - **R** (primary surface reflection): unabsorbed dielectric Fresnel reflection shifted toward
///   the hair root by `-2 * cuticle_tilt`.
/// - **TT** (transmitted forward scattering): single-chord internal Beer–Lambert pigment
///   filtering shifted by `+cuticle_tilt`, creating the backlit golden/auburn rim halo.
/// - **TRT** (internal reflection): two-chord pigment-saturated reflection shifted toward the hair
///   tip by `+4 * cuticle_tilt`, with twin azimuthal caustic glints.
///
/// Fiber absorption `sigma_a` is derived physically from [`Self::melanin`] (`0..=1`, blonde to
/// jet black), [`Self::melanin_redness`] (`0..=1`, eumelanin brown/black to pheomelanin
/// copper/auburn), and optional linear [`Self::dye_color`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MarschnerHairParams {
    /// Perceptual melanin concentration in `0.0..=1.0` (`0.0` = white/platinum, `0.25` = blonde,
    /// `0.55` = chestnut/auburn, `0.95` = jet obsidian; default `0.55`).
    pub melanin: f32,
    /// Ratio of red/gold pheomelanin to brown/black eumelanin in `0.0..=1.0` (`0.0` = pure
    /// eumelanin, `1.0` = fiery pheomelanin auburn; default `0.35`).
    pub melanin_redness: f32,
    /// **Linear** RGB multiplicative dye transmittance tint in `0.0..=1.0` (`[1.0, 1.0, 1.0]` =
    /// undyed natural hair).
    pub dye_color: [f32; 3],
    /// Longitudinal roughness `beta_M` along the strand axis in `0.04..=1.0` (default `0.25`).
    pub roughness: f32,
    /// Azimuthal roughness `beta_N` across the fiber cross-section in `0.04..=1.0`
    /// (default `0.28`).
    pub azimuthal_roughness: f32,
    /// Cuticle scale tilt angle `alpha` in radians (`-0.35..=0.35`, default `0.052` / `~3°`),
    /// shifting `R` by `-2 * alpha` (toward root), `TT` by `+alpha`, and `TRT` by `+4 * alpha`
    /// (toward tip).
    pub cuticle_tilt: f32,
    /// Keratin index of refraction in `1.1..=2.2` (default `1.55`).
    pub ior: f32,
    /// Dual-scattering multiple-bounce plumage energy compensation in `0.0..=2.0`
    /// (default `0.80`).
    pub multi_scatter: f32,
}

impl Default for MarschnerHairParams {
    fn default() -> Self {
        Self::new()
    }
}

impl MarschnerHairParams {
    /// Default natural chestnut-brown hair (`melanin = 0.55`, `melanin_redness = 0.35`,
    /// `roughness = 0.25`, `azimuthal_roughness = 0.28`, `cuticle_tilt = 0.052`, `ior = 1.55`).
    #[inline]
    pub const fn new() -> Self {
        Self {
            melanin: 0.55,
            melanin_redness: 0.35,
            dye_color: [1.0, 1.0, 1.0],
            roughness: 0.25,
            azimuthal_roughness: 0.28,
            cuticle_tilt: 0.052,
            ior: 1.55,
            multi_scatter: 0.80,
        }
    }

    /// Preset: glossy jet-black **Obsidian** hair with high eumelanin absorption and a crisp
    /// white-gold primary `R` cuticle band.
    #[inline]
    pub const fn obsidian() -> Self {
        Self {
            melanin: 0.95,
            melanin_redness: 0.06,
            dye_color: [1.0, 1.0, 1.0],
            roughness: 0.20,
            azimuthal_roughness: 0.24,
            cuticle_tilt: 0.052,
            ior: 1.55,
            multi_scatter: 0.48,
        }
    }

    /// Preset: fiery copper-red **Auburn** hair rich in pheomelanin (`melanin = 0.50`,
    /// `melanin_redness = 0.88`), separating a white-gold `R` highlight from a saturated copper
    /// `TRT` band and glowing backlit `TT` rim.
    #[inline]
    pub const fn auburn() -> Self {
        Self {
            melanin: 0.50,
            melanin_redness: 0.88,
            dye_color: [1.0, 1.0, 1.0],
            roughness: 0.24,
            azimuthal_roughness: 0.27,
            cuticle_tilt: 0.055,
            ior: 1.55,
            multi_scatter: 0.95,
        }
    }

    /// Preset: luminous **Silver-Blonde** platinum/champagne hair with low melanin absorption,
    /// strong forward-scattered `TT` backlit glow, and high dual-scattering brightness.
    #[inline]
    pub const fn silver_blonde() -> Self {
        Self {
            melanin: 0.09,
            melanin_redness: 0.22,
            dye_color: [1.0, 0.98, 0.94],
            roughness: 0.23,
            azimuthal_roughness: 0.26,
            cuticle_tilt: 0.050,
            ior: 1.55,
            multi_scatter: 1.15,
        }
    }

    /// Preset: warm mahogany **Chestnut** hair balancing eumelanin depth with golden-brown
    /// pheomelanin `TRT` highlights.
    #[inline]
    pub const fn chestnut() -> Self {
        Self {
            melanin: 0.62,
            melanin_redness: 0.44,
            dye_color: [1.0, 1.0, 1.0],
            roughness: 0.26,
            azimuthal_roughness: 0.29,
            cuticle_tilt: 0.052,
            ior: 1.55,
            multi_scatter: 0.82,
        }
    }

    /// Sets perceptual melanin concentration (`0.0..=1.0`, blonde to jet black).
    #[inline]
    #[must_use]
    pub const fn with_melanin(mut self, melanin: f32) -> Self {
        self.melanin = clamp_finite(melanin, 0.0, 1.0, 0.55);
        self
    }

    /// Sets pheomelanin redness ratio (`0.0..=1.0`, eumelanin brown/black to pheomelanin auburn).
    #[inline]
    #[must_use]
    pub const fn with_melanin_redness(mut self, redness: f32) -> Self {
        self.melanin_redness = clamp_finite(redness, 0.0, 1.0, 0.35);
        self
    }

    /// Sets the **linear** RGB dye transmittance tint (`[1.0, 1.0, 1.0]` = undyed).
    #[inline]
    #[must_use]
    pub const fn with_dye_color(mut self, linear_rgb: [f32; 3]) -> Self {
        self.dye_color = clamp_rgb(linear_rgb, [1.0, 1.0, 1.0]);
        self
    }

    /// Sets the dye transmittance tint from an sRGB `0xRRGGBB` hex literal.
    #[inline]
    #[must_use]
    pub fn with_dye_color_hex(self, hex_srgb: u32) -> Self {
        self.with_dye_color(srgb_to_linear(hex_rgb(hex_srgb)))
    }

    /// Sets longitudinal roughness `beta_M` along the fiber tangent (`0.04..=1.0`).
    #[inline]
    #[must_use]
    pub const fn with_roughness(mut self, roughness: f32) -> Self {
        self.roughness = clamp_finite(roughness, 0.04, 1.0, 0.25);
        self
    }

    /// Sets azimuthal roughness `beta_N` across the fiber cross-section (`0.04..=1.0`).
    #[inline]
    #[must_use]
    pub const fn with_azimuthal_roughness(mut self, azimuthal_roughness: f32) -> Self {
        self.azimuthal_roughness = clamp_finite(azimuthal_roughness, 0.04, 1.0, 0.28);
        self
    }

    /// Sets cuticle scale tilt angle `alpha` in radians (`-0.35..=0.35`, default `~0.052` / `~3°`).
    #[inline]
    #[must_use]
    pub const fn with_cuticle_tilt(mut self, radians: f32) -> Self {
        self.cuticle_tilt = clamp_finite(radians, -0.35, 0.35, 0.052);
        self
    }

    /// Sets keratin dielectric index of refraction (`1.1..=2.2`, default `1.55`).
    #[inline]
    #[must_use]
    pub const fn with_ior(mut self, ior: f32) -> Self {
        self.ior = clamp_finite(ior, 1.1, 2.2, 1.55);
        self
    }

    /// Sets dual-scattering energy compensation multiplier (`0.0..=2.0`, default `0.80`).
    #[inline]
    #[must_use]
    pub const fn with_multi_scatter(mut self, multi_scatter: f32) -> Self {
        self.multi_scatter = clamp_finite(multi_scatter, 0.0, 2.0, 0.80);
        self
    }

    /// Returns a sanitized copy with every field clamped to its valid physical shader range.
    #[inline]
    pub const fn clamped(self) -> Self {
        Self {
            melanin: clamp_finite(self.melanin, 0.0, 1.0, 0.55),
            melanin_redness: clamp_finite(self.melanin_redness, 0.0, 1.0, 0.35),
            dye_color: clamp_rgb(self.dye_color, [1.0, 1.0, 1.0]),
            roughness: clamp_finite(self.roughness, 0.04, 1.0, 0.25),
            azimuthal_roughness: clamp_finite(self.azimuthal_roughness, 0.04, 1.0, 0.28),
            cuticle_tilt: clamp_finite(self.cuticle_tilt, -0.35, 0.35, 0.052),
            ior: clamp_finite(self.ior, 1.1, 2.2, 1.55),
            multi_scatter: clamp_finite(self.multi_scatter, 0.0, 2.0, 0.80),
        }
    }

    /// Evaluates the linear RGB fiber interior absorption coefficient `sigma_a` from
    /// `(melanin, melanin_redness, dye_color)`, matching `marschner_hair_sigma_a` in WGSL.
    pub fn absorption_sigma_a(&self) -> [f32; 3] {
        let p = self.clamped();
        let conc = p.melanin * p.melanin * 10.5;
        let eu = [0.419_f32, 0.697, 1.370];
        let pheo = [0.160_f32, 0.540, 1.320];
        let r = p.melanin_redness;
        [0, 1, 2].map(|i| {
            let pigment = conc * (eu[i] * (1.0 - r) + pheo[i] * r);
            let dye = -(p.dye_color[i].clamp(0.001, 1.0).ln()) * 0.75;
            (pigment + dye).max(0.0)
        })
    }

    /// Approximates these Marschner hair parameters as a dual-lobe [`super::StrandParams`]
    /// descriptor for compatibility with Kajiya–Kay strand/velvet workflows.
    #[cfg(feature = "pbr-strand")]
    pub fn to_strand_params(&self) -> super::StrandParams {
        let p = self.clamped();
        let sigma = p.absorption_sigma_a();
        let trt_tint = sigma.map(|s| (-2.2 * s).exp().clamp(0.0, 1.0));
        super::StrandParams::new()
            .with_primary_shift((-2.0 * p.cuticle_tilt).clamp(-1.0, 1.0))
            .with_primary_gloss((1.0 - p.roughness).clamp(0.0, 1.0))
            .with_primary_strength(1.05)
            .with_secondary_shift((4.0 * p.cuticle_tilt).clamp(-1.0, 1.0))
            .with_secondary_gloss((1.0 - (p.roughness * 1.4).min(1.0)).clamp(0.0, 1.0))
            .with_secondary_tint_linear(trt_tint)
            .with_secondary_strength(0.95)
            .with_velvet_fuzz(0.0)
    }
}

#[cfg(feature = "pbr-strand")]
impl From<MarschnerHairParams> for super::StrandParams {
    fn from(hair: MarschnerHairParams) -> Self {
        hair.to_strand_params()
    }
}

/// Physically-based anatomical cornea, anterior-chamber Snell refraction, dilated pupil, radial
/// iris stroma, caustic bowl, and wet sclera shading parameters.
///
/// The eyeball's optical axis faces local `+Z`:
/// - Within the corneal dome (`r < iris_radius` on the `+Z` hemisphere), view rays refract into
///   the aqueous humor (`cornea_ior = 1.376`) via Snell's law and intersect the recessed iris
///   plane at [`Self::iris_depth`] for true close-up parallax.
/// - The recessed iris masks the dilated pupil (`pupil_radius` normalized to the iris radius),
///   renders accordion-stretching radial collagen stroma fibers from [`Self::iris_color`] (inner
///   collarette) to [`Self::iris_outer_color`], darkens the corneoscleral junction via
///   [`Self::limbus_darkness`], and focuses an opposite-side concave caustic crescent from direct
///   lights ([`Self::caustic_intensity`]).
/// - A sharp tear-film corneal clearcoat specular highlight and wet limbal sclera meniscus are
///   composited over the outer dome according to [`Self::wetness`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EyeParams {
    /// **Linear** RGB inner peripupillary & collarette iris pigment.
    pub iris_color: [f32; 3],
    /// **Linear** RGB outer ciliary iris stroma pigment toward the limbus.
    pub iris_outer_color: [f32; 3],
    /// **Linear** RGB vascular ivory sclera base color.
    pub sclera_color: [f32; 3],
    /// Normalized pupil aperture radius relative to [`Self::iris_radius`] in `0.08..=0.45`
    /// (`0.12` = constricted bright-light pupil, `0.42` = dilated low-light pupil; default `0.22`).
    pub pupil_radius: f32,
    /// Corneal / iris dome radius on the unit eyeball front hemisphere in `0.15..=0.75`
    /// (default `0.46`, matching an ~11.5 mm human cornea on a 24.5 mm globe).
    pub iris_radius: f32,
    /// Aqueous humor / corneal index of refraction in `1.0..=1.8` (default `1.376`).
    pub cornea_ior: f32,
    /// Anterior-chamber parallax depth recessing the iris plane behind the corneal apex in
    /// `0.0..=0.45` (default `0.15`).
    pub iris_depth: f32,
    /// Corneoscleral limbal ring darkening strength in `0.0..=1.0` (default `0.80`).
    pub limbus_darkness: f32,
    /// Concave iris bowl opposite-side refractive caustic focus intensity in `0.0..=2.5`
    /// (default `1.10`).
    pub caustic_intensity: f32,
    /// Tear-film mirror clearcoat & wet sclera limbal meniscus gloss in `0.0..=1.0`
    /// (default `0.94`).
    pub wetness: f32,
}

impl Default for EyeParams {
    fn default() -> Self {
        Self::hazel()
    }
}

impl EyeParams {
    /// Creates default natural [`Self::hazel`] anatomical eye parameters.
    #[inline]
    pub const fn new() -> Self {
        Self::hazel()
    }

    /// Preset: warm golden-honey **Amber** iris with burnt-copper outer stroma.
    #[inline]
    pub const fn amber() -> Self {
        Self {
            iris_color: [0.84, 0.42, 0.06],
            iris_outer_color: [0.24, 0.07, 0.015],
            sclera_color: [0.88, 0.84, 0.81],
            pupil_radius: 0.22,
            iris_radius: 0.46,
            cornea_ior: 1.376,
            iris_depth: 0.15,
            limbus_darkness: 0.80,
            caustic_intensity: 1.15,
            wetness: 0.94,
        }
    }

    /// Preset: luminous jade-gold **Emerald** iris with deep forest-teal outer ciliary fibers.
    #[inline]
    pub const fn emerald() -> Self {
        Self {
            iris_color: [0.22, 0.66, 0.34],
            iris_outer_color: [0.025, 0.16, 0.11],
            sclera_color: [0.89, 0.85, 0.83],
            pupil_radius: 0.22,
            iris_radius: 0.46,
            cornea_ior: 1.376,
            iris_depth: 0.15,
            limbus_darkness: 0.82,
            caustic_intensity: 1.15,
            wetness: 0.94,
        }
    }

    /// Preset: icy cerulean **Sapphire** iris with deep cobalt-navy outer stroma and crisp limbus.
    #[inline]
    pub const fn sapphire() -> Self {
        Self {
            iris_color: [0.22, 0.56, 0.92],
            iris_outer_color: [0.03, 0.10, 0.32],
            sclera_color: [0.90, 0.86, 0.84],
            pupil_radius: 0.22,
            iris_radius: 0.46,
            cornea_ior: 1.376,
            iris_depth: 0.15,
            limbus_darkness: 0.85,
            caustic_intensity: 1.15,
            wetness: 0.94,
        }
    }

    /// Preset: natural **Hazel** iris blending a golden-amber collarette into olive-moss outer
    /// stroma fibers.
    #[inline]
    pub const fn hazel() -> Self {
        Self {
            iris_color: [0.64, 0.36, 0.10],
            iris_outer_color: [0.10, 0.16, 0.05],
            sclera_color: [0.88, 0.84, 0.81],
            pupil_radius: 0.22,
            iris_radius: 0.46,
            cornea_ior: 1.376,
            iris_depth: 0.15,
            limbus_darkness: 0.78,
            caustic_intensity: 1.08,
            wetness: 0.93,
        }
    }

    /// Sets the **linear** RGB inner collarette iris color (`0.0..=1.0`).
    #[inline]
    #[must_use]
    pub const fn with_iris_color(mut self, linear_rgb: [f32; 3]) -> Self {
        self.iris_color = clamp_rgb(linear_rgb, [0.64, 0.36, 0.10]);
        self
    }

    /// Sets the inner collarette iris color from an sRGB `0xRRGGBB` hex literal.
    #[inline]
    #[must_use]
    pub fn with_iris_color_hex(self, hex_srgb: u32) -> Self {
        self.with_iris_color(srgb_to_linear(hex_rgb(hex_srgb)))
    }

    /// Sets the **linear** RGB outer ciliary iris color (`0.0..=1.0`).
    #[inline]
    #[must_use]
    pub const fn with_iris_outer_color(mut self, linear_rgb: [f32; 3]) -> Self {
        self.iris_outer_color = clamp_rgb(linear_rgb, [0.10, 0.16, 0.05]);
        self
    }

    /// Sets the outer ciliary iris color from an sRGB `0xRRGGBB` hex literal.
    #[inline]
    #[must_use]
    pub fn with_iris_outer_color_hex(self, hex_srgb: u32) -> Self {
        self.with_iris_outer_color(srgb_to_linear(hex_rgb(hex_srgb)))
    }

    /// Sets the **linear** RGB sclera base color (`0.0..=1.0`).
    #[inline]
    #[must_use]
    pub const fn with_sclera_color(mut self, linear_rgb: [f32; 3]) -> Self {
        self.sclera_color = clamp_rgb(linear_rgb, [0.88, 0.84, 0.81]);
        self
    }

    /// Sets the sclera base color from an sRGB `0xRRGGBB` hex literal.
    #[inline]
    #[must_use]
    pub fn with_sclera_color_hex(self, hex_srgb: u32) -> Self {
        self.with_sclera_color(srgb_to_linear(hex_rgb(hex_srgb)))
    }

    /// Sets the normalized pupil dilation radius (`0.08..=0.45` of [`Self::iris_radius`]).
    #[inline]
    #[must_use]
    pub const fn with_pupil_radius(mut self, pupil_radius: f32) -> Self {
        self.pupil_radius = clamp_finite(pupil_radius, 0.08, 0.45, 0.22);
        self
    }

    /// Sets the corneal / iris dome radius on the unit eyeball hemisphere (`0.15..=0.75`).
    #[inline]
    #[must_use]
    pub const fn with_iris_radius(mut self, iris_radius: f32) -> Self {
        self.iris_radius = clamp_finite(iris_radius, 0.15, 0.75, 0.46);
        self
    }

    /// Sets the corneal aqueous-humor index of refraction (`1.0..=1.8`, default `1.376`).
    #[inline]
    #[must_use]
    pub const fn with_cornea_ior(mut self, cornea_ior: f32) -> Self {
        self.cornea_ior = clamp_finite(cornea_ior, 1.0, 1.8, 1.376);
        self
    }

    /// Sets the anterior-chamber parallax depth (`0.0..=0.45`, default `0.15`).
    #[inline]
    #[must_use]
    pub const fn with_iris_depth(mut self, iris_depth: f32) -> Self {
        self.iris_depth = clamp_finite(iris_depth, 0.0, 0.45, 0.15);
        self
    }

    /// Sets the limbal ring darkening intensity (`0.0..=1.0`, default `0.78`).
    #[inline]
    #[must_use]
    pub const fn with_limbus_darkness(mut self, limbus_darkness: f32) -> Self {
        self.limbus_darkness = clamp_finite(limbus_darkness, 0.0, 1.0, 0.78);
        self
    }

    /// Sets the concave iris bowl caustic illumination strength (`0.0..=2.5`, default `1.08`).
    #[inline]
    #[must_use]
    pub const fn with_caustic_intensity(mut self, caustic_intensity: f32) -> Self {
        self.caustic_intensity = clamp_finite(caustic_intensity, 0.0, 2.5, 1.08);
        self
    }

    /// Sets the tear-film corneal clearcoat & wet sclera meniscus gloss (`0.0..=1.0`).
    #[inline]
    #[must_use]
    pub const fn with_wetness(mut self, wetness: f32) -> Self {
        self.wetness = clamp_finite(wetness, 0.0, 1.0, 0.93);
        self
    }

    /// Returns a sanitized copy with every field clamped to its valid physical shader range.
    #[inline]
    pub const fn clamped(self) -> Self {
        Self {
            iris_color: clamp_rgb(self.iris_color, [0.64, 0.36, 0.10]),
            iris_outer_color: clamp_rgb(self.iris_outer_color, [0.10, 0.16, 0.05]),
            sclera_color: clamp_rgb(self.sclera_color, [0.88, 0.84, 0.81]),
            pupil_radius: clamp_finite(self.pupil_radius, 0.08, 0.45, 0.22),
            iris_radius: clamp_finite(self.iris_radius, 0.15, 0.75, 0.46),
            cornea_ior: clamp_finite(self.cornea_ior, 1.0, 1.8, 1.376),
            iris_depth: clamp_finite(self.iris_depth, 0.0, 0.45, 0.15),
            limbus_darkness: clamp_finite(self.limbus_darkness, 0.0, 1.0, 0.78),
            caustic_intensity: clamp_finite(self.caustic_intensity, 0.0, 2.5, 1.08),
            wetness: clamp_finite(self.wetness, 0.0, 1.0, 0.93),
        }
    }
}

#[inline]
const fn clamp_finite(v: f32, min: f32, max: f32, fallback: f32) -> f32 {
    if v.is_finite() {
        v.clamp(min, max)
    } else {
        fallback
    }
}

#[inline]
const fn clamp_rgb(rgb: [f32; 3], fallback: [f32; 3]) -> [f32; 3] {
    [
        clamp_finite(rgb[0], 0.0, 1.0, fallback[0]),
        clamp_finite(rgb[1], 0.0, 1.0, fallback[1]),
        clamp_finite(rgb[2], 0.0, 1.0, fallback[2]),
    ]
}

impl StandardMaterial {
    /// Attaches physically-based Marschner / Chiang 2016 dual-specular (`R / TT / TRT`) hair
    /// shading parameters to this material, routing draws to the specialized Marschner hair
    /// pipeline and clearing any [`Self::eye`] override.
    #[inline]
    #[must_use]
    pub const fn with_marschner_hair(mut self, hair: MarschnerHairParams) -> Self {
        self.marschner_hair = Some(hair.clamped());
        self.eye = None;
        self
    }

    /// Whether Marschner / Chiang 2016 dual-specular hair shading is active on this material.
    #[inline]
    pub const fn has_marschner_hair(&self) -> bool {
        self.marschner_hair.is_some()
    }

    /// Attaches physically-based Snell cornea refraction, iris stroma, dilated pupil, caustic
    /// bowl, and wet sclera shading parameters to this material, routing draws to the specialized
    /// eye pipeline and clearing any [`Self::marschner_hair`] override.
    #[inline]
    #[must_use]
    pub const fn with_eye(mut self, eye: EyeParams) -> Self {
        self.eye = Some(eye.clamped());
        self.marschner_hair = None;
        self
    }

    /// Whether physically-based cornea/iris eye shading is active on this material.
    #[inline]
    pub const fn has_eye(&self) -> bool {
        self.eye.is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hair_and_eye_are_disabled_by_default_and_mutually_exclusive_via_builders() {
        let base = StandardMaterial::default();
        assert!(!base.has_marschner_hair());
        assert!(!base.has_eye());

        let hair = base.with_marschner_hair(MarschnerHairParams::auburn());
        assert!(hair.has_marschner_hair());
        assert!(!hair.has_eye());

        let eye = hair.with_eye(EyeParams::emerald());
        assert!(eye.has_eye());
        assert!(!eye.has_marschner_hair());
    }

    #[test]
    fn marschner_hair_presets_and_absorption_follow_melanin_physics() {
        let blonde = MarschnerHairParams::silver_blonde().absorption_sigma_a();
        let auburn = MarschnerHairParams::auburn().absorption_sigma_a();
        let chestnut = MarschnerHairParams::chestnut().absorption_sigma_a();
        let obsidian = MarschnerHairParams::obsidian().absorption_sigma_a();

        // Higher melanin increases absorption across all channels.
        for ch in 0..3 {
            assert!(obsidian[ch] > chestnut[ch], "ch={ch}");
            assert!(chestnut[ch] > blonde[ch], "ch={ch}");
        }
        // Pheomelanin-rich auburn absorbs blue/green much more strongly than red, producing fiery
        // copper transmission (`sigma_a.b > sigma_a.g > sigma_a.r`).
        assert!(auburn[2] > auburn[1] && auburn[1] > auburn[0] * 2.2);

        // Dye tint increases absorption only in attenuated channels.
        let dyed_blue = MarschnerHairParams::silver_blonde()
            .with_dye_color([0.1, 0.4, 1.0])
            .absorption_sigma_a();
        assert!(dyed_blue[0] > dyed_blue[2] + 1.0);
    }

    #[test]
    fn marschner_hair_and_eye_builders_clamp_out_of_range_and_non_finite_inputs() {
        let h = MarschnerHairParams::default()
            .with_melanin(5.0)
            .with_melanin_redness(-1.0)
            .with_dye_color([-1.0, 2.0, f32::NAN])
            .with_roughness(0.0)
            .with_azimuthal_roughness(9.0)
            .with_cuticle_tilt(2.0)
            .with_ior(f32::INFINITY)
            .with_multi_scatter(-3.0);
        assert_eq!(h.melanin, 1.0);
        assert_eq!(h.melanin_redness, 0.0);
        assert_eq!(h.dye_color, [0.0, 1.0, 1.0]);
        assert_eq!(h.roughness, 0.04);
        assert_eq!(h.azimuthal_roughness, 1.0);
        assert_eq!(h.cuticle_tilt, 0.35);
        assert!((h.ior - 1.55).abs() < 1e-6);
        assert_eq!(h.multi_scatter, 0.0);

        let e = EyeParams::default()
            .with_pupil_radius(0.95)
            .with_iris_radius(0.02)
            .with_cornea_ior(9.0)
            .with_iris_depth(-1.0)
            .with_limbus_darkness(f32::NAN)
            .with_caustic_intensity(9.0)
            .with_wetness(-0.5);
        assert_eq!(e.pupil_radius, 0.45);
        assert_eq!(e.iris_radius, 0.15);
        assert_eq!(e.cornea_ior, 1.8);
        assert_eq!(e.iris_depth, 0.0);
        assert!((e.limbus_darkness - 0.78).abs() < 1e-6);
        assert_eq!(e.caustic_intensity, 2.5);
        assert_eq!(e.wetness, 0.0);

        for preset in [
            EyeParams::amber(),
            EyeParams::emerald(),
            EyeParams::sapphire(),
            EyeParams::hazel(),
        ] {
            assert_eq!(preset, preset.clamped());
            assert!((preset.cornea_ior - 1.376).abs() < 1e-6);
        }
    }
}
