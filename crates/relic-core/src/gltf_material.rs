//! Conversions between Relic's [`StandardMaterial`] and glTF 2.0 [`ImportedMaterial`] descriptors.

use crate::assets::{ImportedAlphaMode, ImportedMaterial};
use crate::material::{BlendMode, StandardMaterial};
use crate::texture::TextureId;

impl ImportedMaterial {
    /// Converts this glTF PBR material into Relic's [`StandardMaterial`], binding scene [`TextureId`]s.
    ///
    /// Relic emits `color × emissive`, so the scalar `emissive` is recovered as the brightest
    /// `emissiveFactor` channel divided by the brightest base-color channel (or the brightest
    /// `emissiveFactor` channel alone for a black base color). This is the exact inverse of
    /// [`Self::from_standard_material`].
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
        let mut imported = Self::new(name)
            .with_base_color([mat.color[0], mat.color[1], mat.color[2], mat.opacity])
            .with_metallic_roughness(mat.metallic, mat.roughness)
            .with_emissive(mat.color.map(|c| c * mat.emissive), None)
            .with_alpha_mode(alpha_mode)
            .with_double_sided(mat.double_sided)
            .with_clearcoat(mat.clearcoat, mat.clearcoat_roughness)
            .with_transmission(mat.transmission)
            .with_ior(mat.ior)
            .with_thickness(mat.thickness)
            .with_sheen(mat.sheen, mat.sheen_color, mat.sheen_roughness);
        imported.normal_scale = mat.normal_scale;
        imported.occlusion_strength = mat.ao_intensity;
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

        // A black base color cannot be divided out; the peak emission is kept as-is.
        let black = ImportedMaterial::new("void")
            .with_base_color([0.0, 0.0, 0.0, 1.0])
            .with_emissive([0.0, 3.0, 1.0], None);
        assert_eq!(black.to_standard_material(&[]).emissive, 3.0);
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
