//! Volume attenuation, anisotropy, and thin-film iridescence for [`StandardMaterial`]: the
//! `KHR_materials_volume`, `KHR_materials_anisotropy`, and `KHR_materials_iridescence` lobes.

use super::StandardMaterial;
use crate::color::{hex_rgb, srgb_to_linear};

/// Darkest attenuation channel that still yields a finite absorption coefficient.
const MIN_ATTENUATION_CHANNEL: f32 = 1e-4;
/// Shortest accepted attenuation distance in world units.
const MIN_ATTENUATION_DISTANCE: f32 = 1e-6;
/// Thickest thin film in nanometres that still produces visible interference colours.
const MAX_FILM_THICKNESS_NM: f32 = 5000.0;

impl StandardMaterial {
    /// Preset: clear **Tinted Glass** whose body absorbs light, reaching the sRGB `tint_hex` after
    /// `thickness` world units (`ior = 1.5`, `transmission = 0.96`).
    ///
    /// Thicker parts of the same material come out darker and more saturated, which plain
    /// base-color tinting cannot do.
    #[inline]
    pub fn tinted_glass(tint_hex: u32, thickness: f32) -> Self {
        Self::refractive_glass(0xffffff, 1.5, 0.05)
            .with_thickness(thickness)
            .with_attenuation(tint_hex, thickness)
    }

    /// Preset: **Brushed Metal** conductor from an sRGB `0xRRGGBB` tint whose highlight is
    /// stretched across the brushing direction by `anisotropy` (`0.0..=1.0`).
    #[inline]
    pub fn brushed_metal(hex_srgb: u32, roughness: f32, anisotropy: f32) -> Self {
        Self::metal_hex(hex_srgb, roughness.clamp(0.04, 1.0))
            .with_anisotropy(anisotropy, 0.0)
            .with_rim(0.25)
    }

    /// Preset: **Soap Bubble**, a clear double-sided film with full thin-film iridescence
    /// (`iridescence_ior = 1.33`, `200..=550` nm).
    #[inline]
    pub fn soap_bubble() -> Self {
        Self::dielectric_hex(0xffffff, 0.04)
            .with_transmission(1.0, 1.0)
            .with_thickness(0.0)
            .with_iridescence(1.0, 1.33)
            .with_iridescence_thickness(200.0, 550.0)
            .with_double_sided(true)
            .with_rim(0.2)
    }

    /// Preset: **Anodized Titanium**, a metallic titanium conductor coated in a high-index
    /// titanium-dioxide (`TiO₂`, `iridescence_ior = 2.15`) anodic oxide film of `thickness_nm`
    /// nanometres (`100..=1200` nm).
    #[inline]
    pub fn anodized_titanium(thickness_nm: f32, roughness: f32) -> Self {
        let nm = if thickness_nm.is_finite() {
            thickness_nm.clamp(100.0, MAX_FILM_THICKNESS_NM)
        } else {
            380.0
        };
        Self::metal_hex(0xb8bec8, roughness.clamp(0.04, 1.0))
            .with_iridescence(1.0, 2.15)
            .with_iridescence_thickness(100.0, nm)
            .with_rim(0.18)
    }

    /// Preset: **Bismuth Crystal**, a warm metallic bismuth conductor coated in a bismuth-oxide
    /// (`Bi₂O₃`, `iridescence_ior = 2.05`) interference film of `thickness_nm` nanometres.
    #[inline]
    pub fn bismuth_crystal(thickness_nm: f32, roughness: f32) -> Self {
        let nm = if thickness_nm.is_finite() {
            thickness_nm.clamp(100.0, MAX_FILM_THICKNESS_NM)
        } else {
            460.0
        };
        Self::metal_hex(0xc9bfb6, roughness.clamp(0.04, 1.0))
            .with_iridescence(1.0, 2.05)
            .with_iridescence_thickness(120.0, nm)
            .with_rim(0.20)
    }

    /// Preset: **Oil Slick**, a dark wet asphalt / water puddle substrate (`ior = 1.33`) under a
    /// glossy heavy hydrocarbon thin film (`iridescence_ior = 1.66`) of `thickness_nm` nanometres.
    #[inline]
    pub fn oil_slick(thickness_nm: f32, roughness: f32) -> Self {
        let nm = if thickness_nm.is_finite() {
            thickness_nm.clamp(100.0, MAX_FILM_THICKNESS_NM)
        } else {
            420.0
        };
        Self::dielectric_hex(0x06070a, roughness.clamp(0.04, 1.0))
            .with_ior(1.33)
            .with_iridescence(1.0, 1.66)
            .with_iridescence_thickness(100.0, nm)
            .with_rim(0.10)
    }

    /// Makes the transmissive volume absorb light, reaching the sRGB `0xRRGGBB` `color_hex_srgb`
    /// after `distance` world units (Beer–Lambert; see [`Self::attenuation_coefficient`]).
    ///
    /// Only visible on materials with [`Self::transmission`]; the path length through the volume
    /// is [`Self::thickness`].
    #[inline]
    #[must_use]
    pub fn with_attenuation(self, color_hex_srgb: u32, distance: f32) -> Self {
        self.with_attenuation_linear(srgb_to_linear(hex_rgb(color_hex_srgb)), distance)
    }

    /// [`Self::with_attenuation`] from an already-linear RGB colour. A non-finite `distance`
    /// disables absorption.
    #[inline]
    #[must_use]
    pub const fn with_attenuation_linear(mut self, color_linear: [f32; 3], distance: f32) -> Self {
        self.attenuation_color = [
            color_linear[0].clamp(0.0, 1.0),
            color_linear[1].clamp(0.0, 1.0),
            color_linear[2].clamp(0.0, 1.0),
        ];
        self.attenuation_distance = if distance.is_finite() {
            distance.max(MIN_ATTENUATION_DISTANCE)
        } else {
            f32::INFINITY
        };
        self
    }

    /// Stretches the specular highlight along the tangent by `anisotropy` (`0.0..=1.0`), with the
    /// stretch direction turned `rotation` radians counter-clockwise from the UV `+U` tangent.
    ///
    /// Brushed aluminium, vinyl grooves, and satin weave all show highlights stretched *across*
    /// their grain, so aim the stretch direction across the grain. The tangent frame comes from
    /// the mesh UVs, so the geometry needs a continuous UV layout.
    #[inline]
    #[must_use]
    pub const fn with_anisotropy(mut self, anisotropy: f32, rotation: f32) -> Self {
        self.anisotropy = anisotropy.clamp(0.0, 1.0);
        self.anisotropy_rotation = rotation;
        self
    }

    /// Adds thin-film interference of strength `iridescence` (`0.0..=1.0`) from a film with
    /// index of refraction `ior` (`1.0..=2.5`).
    #[inline]
    #[must_use]
    pub const fn with_iridescence(mut self, iridescence: f32, ior: f32) -> Self {
        self.iridescence = iridescence.clamp(0.0, 1.0);
        self.iridescence_ior = ior.clamp(1.0, 2.5);
        self
    }

    /// Sets the thin-film thickness range in nanometres (ordered and clamped to `0.0..=5000.0`).
    #[inline]
    #[must_use]
    pub const fn with_iridescence_thickness(mut self, minimum_nm: f32, maximum_nm: f32) -> Self {
        let low = minimum_nm.clamp(0.0, MAX_FILM_THICKNESS_NM);
        let high = maximum_nm.clamp(0.0, MAX_FILM_THICKNESS_NM);
        self.iridescence_thickness_range = if low <= high {
            [low, high]
        } else {
            [high, low]
        };
        self
    }

    /// Film thickness in nanometres the renderer shades with: the maximum of
    /// [`Self::iridescence_thickness_range`], as glTF specifies when no thickness map is bound.
    #[inline]
    pub const fn iridescence_thickness(&self) -> f32 {
        self.iridescence_thickness_range[1]
    }

    /// Enables constant-time stochastic microfacet glints (snow, car-paint metallic flakes,
    /// mineral sparkle) with sparkle `strength` (`0.0..=4.0`, `0.0` = off) and UV-space cell
    /// `density` (`1.0..=16384.0`, default `64.0`).
    #[inline]
    #[must_use]
    pub const fn with_glints(mut self, strength: f32, density: f32) -> Self {
        self.glint_strength = if strength.is_finite() {
            strength.clamp(0.0, 4.0)
        } else {
            0.0
        };
        self.glint_density = if density.is_finite() {
            density.clamp(1.0, 16_384.0)
        } else {
            64.0
        };
        self
    }

    /// Enables or disables real-time Mikkelsen 3-tap hex-tiling anti-repetition sampling on this
    /// material's base texture maps (default `false`).
    #[inline]
    #[must_use]
    pub const fn with_hex_tiling(mut self, enabled: bool) -> Self {
        self.hex_tiling = enabled;
        self
    }

    /// Sets the per-material GPU vertex-shader foliage wind sway multiplier (`0.0` = rigid,
    /// `0.0..=8.0`; see [`crate::WindConfig`]).
    #[cfg(feature = "foliage-wind")]
    #[inline]
    #[must_use]
    pub const fn with_wind_sway(mut self, sway: f32) -> Self {
        self.wind_sway = if sway.is_finite() {
            sway.clamp(0.0, 8.0)
        } else {
            0.0
        };
        self
    }

    /// Sets the spectral glass dispersion strength (`KHR_materials_dispersion`, defined as
    /// `20 / V_d` where `V_d` is the Abbe number; clamped to `0.0..=10.0`, default `0.0`).
    ///
    /// Only active on transmissive materials (`transmission > 0.0`): separates RGB refracted rays
    /// symmetrically around [`Self::ior`] by `±(ior - 1.0) * 0.025 * dispersion`. Typical values
    /// are `~0.33` for crown glass, `~0.55` for flint glass, and `~0.36..=1.5` for diamond /
    /// crystal prisms.
    #[cfg(feature = "pbr-dispersion")]
    #[inline]
    #[must_use]
    pub const fn with_dispersion(mut self, dispersion: f32) -> Self {
        self.dispersion = if dispersion.is_finite() {
            dispersion.clamp(0.0, 10.0)
        } else {
            0.0
        };
        self
    }

    /// Whether spectral chromatic dispersion is active (`dispersion > 1e-4`).
    #[cfg(feature = "pbr-dispersion")]
    #[inline]
    pub fn has_dispersion(&self) -> bool {
        self.dispersion > 1e-4
    }

    /// Computes the `(red, green, blue)` indices of refraction specified by
    /// `KHR_materials_dispersion` around [`Self::ior`].
    #[cfg(feature = "pbr-dispersion")]
    #[inline]
    pub const fn dispersion_iors(&self) -> [f32; 3] {
        let ior = if self.ior > 1.0 { self.ior } else { 1.0 };
        let half_spread = (ior - 1.0) * 0.025 * self.dispersion;
        let ior_r = if ior - half_spread > 1.0 {
            ior - half_spread
        } else {
            1.0
        };
        [ior_r, ior, ior + half_spread]
    }

    /// Beer–Lambert absorption coefficient `σₐ = -ln(attenuation_color) / attenuation_distance`
    /// per world unit and colour channel, so light that travels a distance `d` through the volume
    /// keeps `exp(-σₐ · d)` of its energy. All zero when the volume does not absorb.
    pub fn attenuation_coefficient(&self) -> [f32; 3] {
        if !self.has_volume_attenuation() {
            return [0.0; 3];
        }
        self.attenuation_color.map(|channel| {
            -channel.clamp(MIN_ATTENUATION_CHANNEL, 1.0).ln() / self.attenuation_distance
        })
    }

    /// Whether the transmissive volume absorbs light (a finite [`Self::attenuation_distance`] and
    /// a non-white [`Self::attenuation_color`]).
    #[inline]
    pub fn has_volume_attenuation(&self) -> bool {
        self.attenuation_distance.is_finite()
            && self.attenuation_distance > 0.0
            && self.attenuation_color.iter().any(|&c| c < 1.0)
    }

    /// Whether the specular highlight is stretched (`anisotropy > 1e-4`).
    #[inline]
    pub fn has_anisotropy(&self) -> bool {
        self.anisotropy > 1e-4
    }

    /// Whether thin-film interference is active (`iridescence > 1e-4`).
    #[inline]
    pub fn has_iridescence(&self) -> bool {
        self.iridescence > 1e-4
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_lobes_are_inactive_by_default() {
        let plain = StandardMaterial::default();
        assert!(!plain.has_volume_attenuation());
        assert!(!plain.has_anisotropy());
        assert!(!plain.has_iridescence());
        assert_eq!(plain.attenuation_coefficient(), [0.0; 3]);
    }

    #[test]
    fn attenuation_reaches_its_colour_at_the_attenuation_distance() {
        let glass = StandardMaterial::refractive_glass(0xffffff, 1.5, 0.05)
            .with_attenuation_linear([0.5, 0.25, 1.0], 2.0);
        assert!(glass.has_volume_attenuation());
        let sigma = glass.attenuation_coefficient();
        let transmittance = |distance: f32| sigma.map(|s| (-s * distance).exp());
        let at_distance = transmittance(2.0);
        assert!((at_distance[0] - 0.5).abs() < 1e-5);
        assert!((at_distance[1] - 0.25).abs() < 1e-5);
        assert!((at_distance[2] - 1.0).abs() < 1e-6, "white channels pass");
        // Twice the path squares the transmittance: thick glass is darker and more saturated.
        let twice = transmittance(4.0);
        assert!((twice[0] - 0.25).abs() < 1e-5);
        assert!((twice[1] - 0.0625).abs() < 1e-5);
    }

    #[test]
    fn black_and_unbounded_attenuation_stay_finite() {
        let opaque_core = StandardMaterial::default().with_attenuation_linear([0.0; 3], 1.0);
        assert!(
            opaque_core
                .attenuation_coefficient()
                .iter()
                .all(|s| s.is_finite() && *s > 0.0)
        );

        let unbounded = StandardMaterial::default().with_attenuation_linear([0.2; 3], f32::NAN);
        assert!(!unbounded.has_volume_attenuation());
        assert_eq!(unbounded.attenuation_coefficient(), [0.0; 3]);

        let tiny = StandardMaterial::default().with_attenuation_linear([0.2; 3], -3.0);
        assert!(tiny.attenuation_distance > 0.0);
    }

    #[test]
    fn anisotropy_and_iridescence_builders_clamp_and_order_their_inputs() {
        let metal = StandardMaterial::brushed_metal(0xc8ccd2, 0.3, 4.0);
        assert_eq!(metal.anisotropy, 1.0);
        assert!(metal.has_anisotropy());
        assert_eq!(metal.metallic, 1.0);

        let film = StandardMaterial::default()
            .with_iridescence(2.0, 9.0)
            .with_iridescence_thickness(800.0, -50.0);
        assert_eq!(film.iridescence, 1.0);
        assert_eq!(film.iridescence_ior, 2.5);
        assert_eq!(film.iridescence_thickness_range, [0.0, 800.0]);
        assert_eq!(film.iridescence_thickness(), 800.0);
    }

    #[test]
    fn presets_enable_the_lobes_they_are_named_for() {
        let glass = StandardMaterial::tinted_glass(0x2f8f5a, 0.8);
        assert!(glass.is_transmissive() && glass.has_volume_attenuation());
        assert_eq!(glass.thickness, 0.8);
        assert_eq!(glass.attenuation_distance, 0.8);

        let bubble = StandardMaterial::soap_bubble();
        assert!(bubble.has_iridescence() && bubble.is_transmissive());
        assert!(bubble.double_sided);
        assert_eq!(bubble.thickness, 0.0);

        let ti = StandardMaterial::anodized_titanium(360.0, 0.16);
        assert!(ti.has_iridescence());
        assert_eq!(ti.metallic, 1.0);
        assert_eq!(ti.iridescence_thickness(), 360.0);

        let bi = StandardMaterial::bismuth_crystal(480.0, 0.14);
        assert!(bi.has_iridescence());
        assert_eq!(bi.metallic, 1.0);
        assert_eq!(bi.iridescence_thickness(), 480.0);

        let oil = StandardMaterial::oil_slick(420.0, 0.06);
        assert!(oil.has_iridescence());
        assert_eq!(oil.metallic, 0.0);
        assert!(oil.iridescence_ior > oil.ior);
        assert_eq!(oil.iridescence_thickness(), 420.0);
    }

    #[cfg(feature = "pbr-dispersion")]
    #[test]
    fn dispersion_builder_clamps_and_computes_abbe_rgb_iors() {
        let plain = StandardMaterial::default();
        assert_eq!(plain.dispersion, 0.0);
        assert!(!plain.has_dispersion());
        assert_eq!(plain.dispersion_iors(), [1.5, 1.5, 1.5]);

        let flint = StandardMaterial::refractive_glass(0xffffff, 1.62, 0.04).with_dispersion(0.55);
        assert!(flint.has_dispersion());
        let [r, g, b] = flint.dispersion_iors();
        let expected_half = (1.62 - 1.0) * 0.025 * 0.55;
        assert!((g - 1.62).abs() < 1e-6);
        assert!((r - (1.62 - expected_half)).abs() < 1e-6);
        assert!((b - (1.62 + expected_half)).abs() < 1e-6);
        assert!(r < g && g < b);

        assert_eq!(
            StandardMaterial::default().with_dispersion(-2.0).dispersion,
            0.0
        );
        assert_eq!(
            StandardMaterial::default()
                .with_dispersion(f32::NAN)
                .dispersion,
            0.0
        );
        assert_eq!(
            StandardMaterial::default().with_dispersion(25.0).dispersion,
            10.0
        );
    }
}
