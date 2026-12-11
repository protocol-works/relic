//! Conversions between Relic's [`StandardMaterial`] and glTF 2.0 [`ImportedMaterial`] descriptors.

use crate::assets::{ImportedAlphaMode, ImportedMaterial};
use crate::material::{BlendMode, StandardMaterial};
use crate::texture::TextureId;

impl ImportedMaterial {
    /// Converts this glTF PBR material into Relic's [`StandardMaterial`], binding scene [`TextureId`]s.
    ///
    /// Relic emits `color × emissive`, so the scalar `emissive` is recovered as the brightest
    /// `emissiveFactor` channel divided by the brightest base-color channel (or the brightest
    /// `emissiveFactor` channel alone for a black base color, which Relic cannot make glow: the
    /// product stays zero). This inverts [`Self::from_standard_material`] up to rounding.
    pub fn to_standard_material(&self, textures: &[Option<TextureId>]) -> StandardMaterial {
        let color = [
            self.base_color_factor[0].max(0.0),
            self.base_color_factor[1].max(0.0),
            self.base_color_factor[2].max(0.0),
        ];
        let metallic = self.metallic_factor.clamp(0.0, 1.0);
        let roughness = self.roughness_factor.clamp(0.04, 1.0);
        // Relic emits `color * emissive`, so the scalar that reproduces the brightest emitted
        // channel is the peak emission relative to the peak base color.
        let peak_emission = self.emissive_factor[0]
            .max(self.emissive_factor[1])
            .max(self.emissive_factor[2])
            .max(0.0);
        let peak_color = color[0].max(color[1]).max(color[2]);
        let emissive = if peak_color > 1e-6 {
            peak_emission / peak_color
        } else {
            peak_emission
        };

        let mut mat = StandardMaterial::new(color, metallic, roughness)
            .with_emissive(emissive)
            .with_double_sided(self.double_sided)
            .with_normal_scale(self.normal_scale)
            .with_ao_intensity(self.occlusion_strength)
            .with_clearcoat(self.clearcoat_factor, self.clearcoat_roughness_factor)
            .with_transmission(self.transmission_factor, self.ior)
            .with_thickness(self.thickness_factor)
            .with_sheen_linear(
                self.sheen_factor,
                self.sheen_roughness_factor,
                [
                    self.sheen_color_factor[0].max(0.0),
                    self.sheen_color_factor[1].max(0.0),
                    self.sheen_color_factor[2].max(0.0),
                ],
            );

        match self.alpha_mode {
            ImportedAlphaMode::Opaque => {}
            ImportedAlphaMode::Mask => {
                mat = mat.with_alpha_cutoff(self.alpha_cutoff);
            }
            ImportedAlphaMode::Blend => {
                mat = mat.transparent(self.base_color_factor[3].clamp(0.0, 1.0));
            }
        }

        if let Some(id) = self
            .base_color_texture
            .and_then(|i| textures.get(i).copied().flatten())
        {
            mat.albedo_map = Some(id);
        }
        if let Some(id) = self
            .metallic_roughness_texture
            .and_then(|i| textures.get(i).copied().flatten())
        {
            mat.roughness_map = Some(id);
        }
        if let Some(id) = self
            .normal_texture
            .and_then(|i| textures.get(i).copied().flatten())
        {
            mat.normal_map = Some(id);
        }
        if let Some(id) = self
            .occlusion_texture
            .and_then(|i| textures.get(i).copied().flatten())
        {
            mat.ao_map = Some(id);
        }
        if let Some(id) = self
            .emissive_texture
            .and_then(|i| textures.get(i).copied().flatten())
        {
            mat.emissive_map = Some(id);
        }
        mat
    }

    /// Converts a Relic [`StandardMaterial`] into its glTF 2.0 description, leaving every texture
    /// slot unbound (glTF texture indices are assigned by the caller, e.g. [`crate::GltfExporter`]).
    ///
    /// `emissiveFactor` is `color × emissive`; translucent and additive materials become `BLEND`,
    /// alpha-tested ones `MASK`. Relic-only parameters without a glTF equivalent
    /// ([`StandardMaterial::rim`], `wireframe`, `depth_write`, and the additive blend equation) are
    /// not represented.
    ///
    /// Base color, opacity, metallic, roughness, occlusion strength, clearcoat, transmission, and
    /// sheen are clamped to the `0..=1` glTF allows, so a base color brighter than white loses its
    /// excess. Emission keeps it: `emissiveFactor` is computed from the unclamped color and may
    /// exceed `1.0`, which [`crate::GlbBuilder`] writes as `KHR_materials_emissive_strength`.
    pub fn from_standard_material(name: impl Into<String>, mat: &StandardMaterial) -> Self {
        let alpha_mode = if mat.blend_mode != BlendMode::Opaque
            || (mat.opacity < 0.999 && !mat.is_alpha_masked())
        {
            ImportedAlphaMode::Blend
        } else if mat.is_alpha_masked() {
            ImportedAlphaMode::Mask
        } else {
            ImportedAlphaMode::Opaque
        };
        let unit = |value: f32| value.clamp(0.0, 1.0);
        let [red, green, blue] = mat.color.map(unit);
        let mut imported = Self::new(name)
            .with_base_color([red, green, blue, unit(mat.opacity)])
            .with_metallic_roughness(unit(mat.metallic), unit(mat.roughness))
            .with_emissive(mat.color.map(|c| (c * mat.emissive).max(0.0)), None)
            .with_alpha_mode(alpha_mode)
            .with_double_sided(mat.double_sided)
            .with_clearcoat(unit(mat.clearcoat), unit(mat.clearcoat_roughness))
            .with_transmission(unit(mat.transmission))
            .with_ior(mat.ior)
            .with_thickness(mat.thickness.max(0.0))
            .with_sheen(
                unit(mat.sheen),
                mat.sheen_color.map(unit),
                unit(mat.sheen_roughness),
            );
        imported.normal_scale = mat.normal_scale;
        imported.occlusion_strength = unit(mat.ao_intensity);
        if alpha_mode == ImportedAlphaMode::Mask {
            imported = imported.with_alpha_cutoff(mat.alpha_cutoff);
        }
        imported
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn emissive_scalar_survives_export_and_import_for_dark_base_colors() {
        // A dim base color with a strong glow used to come back scaled by the base color's peak.
        let material = StandardMaterial::new([0.25, 0.5, 0.125], 0.0, 0.5).with_emissive(4.0);
        let gltf = ImportedMaterial::from_standard_material("glow", &material);
        assert_eq!(gltf.emissive_factor, [1.0, 2.0, 0.5]);
        assert_eq!(gltf.to_standard_material(&[]).emissive, 4.0);
    }

    #[test]
    fn foreign_emissive_colors_map_to_peak_brightness() {
        // glTF emission is independent of base color; Relic's is `color × emissive`.
        let mut gltf = ImportedMaterial::new("lamp").with_base_color([0.5, 0.5, 0.5, 1.0]);
        gltf.emissive_factor = [1.0, 0.8, 0.6];
        let material = gltf.to_standard_material(&[]);
        assert_eq!(
            material.emissive, 2.0,
            "0.5 × 2.0 reproduces the peak of 1.0"
        );

        // A black base color cannot be divided out. Relic has no way to make it glow, so all that
        // matters is that the division by zero does not leak into the material.
        let black = ImportedMaterial::new("void")
            .with_base_color([0.0, 0.0, 0.0, 1.0])
            .with_emissive([0.0, 3.0, 1.0], None);
        let material = black.to_standard_material(&[]);
        assert!(material.emissive.is_finite());
        assert_eq!(material.color.map(|c| c * material.emissive), [0.0; 3]);
    }

    #[test]
    fn values_outside_the_gltf_ranges_are_clamped_but_bright_emission_survives() {
        // Relic does not range-check these fields; glTF requires factors within 0..=1.
        let mut material = StandardMaterial::new([2.0, 0.5, -1.0], 3.0, 7.0).with_emissive(1.5);
        material.opacity = 4.0;
        material.ao_intensity = 5.0;
        material.clearcoat = 2.0;
        material.transmission = -0.5;
        material.sheen = 9.0;
        material.sheen_color = [3.0, 0.25, -2.0];
        material.clearcoat_roughness = 1.5;
        material.sheen_roughness = -0.5;
        material.thickness = -2.0;
        let gltf = ImportedMaterial::from_standard_material("hot", &material);
        assert_eq!(gltf.base_color_factor, [1.0, 0.5, 0.0, 1.0]);
        assert_eq!((gltf.metallic_factor, gltf.roughness_factor), (1.0, 1.0));
        assert_eq!(gltf.occlusion_strength, 1.0);
        assert_eq!(
            (gltf.clearcoat_factor, gltf.transmission_factor),
            (1.0, 0.0)
        );
        assert_eq!(gltf.sheen_factor, 1.0);
        assert_eq!(gltf.sheen_color_factor, [1.0, 0.25, 0.0]);
        assert_eq!(gltf.clearcoat_roughness_factor, 1.0);
        assert_eq!(gltf.sheen_roughness_factor, 0.0);
        assert_eq!(gltf.thickness_factor, 0.0);
        // Emission comes from the unclamped color: 2.0 × 1.5 on red, and never negative.
        assert_eq!(gltf.emissive_factor, [3.0, 0.75, 0.0]);
        // The peak emitted brightness is what an import has to reproduce.
        let back = gltf.to_standard_material(&[]);
        assert_eq!(back.color[0] * back.emissive, 3.0);
    }

    #[test]
    fn blend_mode_and_alpha_test_map_to_gltf_alpha_modes() {
        let opaque = StandardMaterial::gold();
        let cases = [
            (opaque, ImportedAlphaMode::Opaque),
            (opaque.transparent(0.4), ImportedAlphaMode::Blend),
            (opaque.additive(), ImportedAlphaMode::Blend),
            (opaque.with_alpha_cutoff(0.5), ImportedAlphaMode::Mask),
        ];
        for (material, expected) in cases {
            let gltf = ImportedMaterial::from_standard_material("m", &material);
            assert_eq!(gltf.alpha_mode, expected);
        }
        let masked = ImportedMaterial::from_standard_material("m", &opaque.with_alpha_cutoff(0.5));
        assert_eq!(masked.to_standard_material(&[]).alpha_cutoff, 0.5);
        let faded = ImportedMaterial::from_standard_material("m", &opaque.transparent(0.4));
        assert_eq!(faded.base_color_factor[3], 0.4);
        assert_eq!(faded.to_standard_material(&[]).opacity, 0.4);
    }
}
