//! Conversions between Relic's [`StandardMaterial`] and glTF 2.0 [`ImportedMaterial`] descriptors.

use crate::assets::{
    AssetError, ImportedAlphaMode, ImportedMaterial, JsonValue, fmt_json_f32, fmt_json_f32_slice,
    json_f32_array,
};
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
            )
            .with_attenuation_linear(self.attenuation_color, self.attenuation_distance)
            .with_anisotropy(self.anisotropy_strength, self.anisotropy_rotation)
            .with_iridescence(self.iridescence_factor, self.iridescence_ior)
            // glTF shades the maximum when no thickness map is bound, even below the minimum, so
            // the builder must not reorder the pair and promote the minimum.
            .with_iridescence_thickness(
                self.iridescence_thickness_range[0].min(self.iridescence_thickness_range[1]),
                self.iridescence_thickness_range[1],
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
    /// Base color, opacity, metallic, roughness, occlusion strength, clearcoat, transmission,
    /// sheen, anisotropy, and iridescence are clamped to the `0..=1` glTF allows, so a base color brighter than white loses its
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
        imported.attenuation_color = mat.attenuation_color.map(unit);
        imported.attenuation_distance = mat.attenuation_distance;
        imported.anisotropy_strength = unit(mat.anisotropy);
        imported.anisotropy_rotation = mat.anisotropy_rotation;
        imported.iridescence_factor = unit(mat.iridescence);
        imported.iridescence_ior = mat.iridescence_ior;
        imported.iridescence_thickness_range = mat.iridescence_thickness_range;
        if alpha_mode == ImportedAlphaMode::Mask {
            imported = imported.with_alpha_cutoff(mat.alpha_cutoff);
        }
        imported
    }
}

/// Reads the `KHR_materials_*` entries of `materials[mi].extensions` into `mat`.
pub(crate) fn parse_material_extensions(
    exts: &JsonValue,
    mi: usize,
    mat: &mut ImportedMaterial,
) -> Result<(), AssetError> {
    if let Some(cc) = exts.get("KHR_materials_clearcoat") {
        mat.clearcoat_factor = cc
            .get("clearcoatFactor")
            .and_then(JsonValue::as_f32)
            .unwrap_or(0.0)
            .clamp(0.0, 1.0);
        mat.clearcoat_roughness_factor = cc
            .get("clearcoatRoughnessFactor")
            .and_then(JsonValue::as_f32)
            .unwrap_or(0.0)
            .clamp(0.0, 1.0);
    }
    if let Some(tr) = exts.get("KHR_materials_transmission") {
        mat.transmission_factor = tr
            .get("transmissionFactor")
            .and_then(JsonValue::as_f32)
            .unwrap_or(0.0)
            .clamp(0.0, 1.0);
    }
    if let Some(ior_ext) = exts.get("KHR_materials_ior") {
        let parsed_ior = ior_ext
            .get("ior")
            .and_then(JsonValue::as_f32)
            .unwrap_or(1.5);
        mat.ior = parsed_ior.clamp(1.0, 2.5);
    }
    if let Some(vol) = exts.get("KHR_materials_volume") {
        mat.thickness_factor = vol
            .get("thicknessFactor")
            .and_then(JsonValue::as_f32)
            .unwrap_or(0.0)
            .max(0.0);
        if let Some(color) = vol.get("attenuationColor") {
            mat.attenuation_color = json_f32_array::<3>(
                color,
                &format!("materials[{mi}].extensions.KHR_materials_volume.attenuationColor"),
            )?;
        }
        // glTF requires a positive distance; anything else keeps the default of no absorption.
        mat.attenuation_distance = vol
            .get("attenuationDistance")
            .and_then(JsonValue::as_f32)
            .filter(|d| d.is_finite() && *d > 0.0)
            .unwrap_or(f32::INFINITY);
    }
    if let Some(es) = exts.get("KHR_materials_emissive_strength") {
        let strength = es.get("emissiveStrength").and_then(JsonValue::as_f32);
        let strength = strength.unwrap_or(1.0).max(0.0);
        mat.emissive_factor = mat.emissive_factor.map(|c| c * strength);
    }
    if let Some(sh) = exts.get("KHR_materials_sheen") {
        let explicit_factor = sh.get("sheenFactor").and_then(JsonValue::as_f32);
        if let Some(scf_val) = sh.get("sheenColorFactor") {
            let scf = json_f32_array::<3>(
                scf_val,
                &format!("materials[{mi}].extensions.KHR_materials_sheen.sheenColorFactor"),
            )?;
            let max_c = scf[0].max(scf[1]).max(scf[2]).max(0.0);
            mat.sheen_color_factor = scf;
            mat.sheen_factor = explicit_factor
                .unwrap_or(if max_c > 1e-6 { 1.0 } else { 0.0 })
                .clamp(0.0, 1.0);
        } else {
            mat.sheen_color_factor = [0.0, 0.0, 0.0];
            if let Some(sf) = explicit_factor {
                mat.sheen_factor = sf.clamp(0.0, 1.0);
                if mat.sheen_factor > 1e-6 {
                    mat.sheen_color_factor = [1.0, 1.0, 1.0];
                }
            } else {
                mat.sheen_factor = 0.0;
            }
        }
        mat.sheen_roughness_factor = sh
            .get("sheenRoughnessFactor")
            .and_then(JsonValue::as_f32)
            .unwrap_or(0.0)
            .clamp(0.0, 1.0);
    }
    if let Some(aniso) = exts.get("KHR_materials_anisotropy") {
        let field = |key: &str| aniso.get(key).and_then(JsonValue::as_f32).unwrap_or(0.0);
        mat.anisotropy_strength = field("anisotropyStrength").clamp(0.0, 1.0);
        mat.anisotropy_rotation = field("anisotropyRotation");
    }
    if let Some(irid) = exts.get("KHR_materials_iridescence") {
        let field =
            |key: &str, default: f32| irid.get(key).and_then(JsonValue::as_f32).unwrap_or(default);
        mat.iridescence_factor = field("iridescenceFactor", 0.0).clamp(0.0, 1.0);
        mat.iridescence_ior = field("iridescenceIor", 1.3).max(1.0);
        mat.iridescence_thickness_range = [
            field("iridescenceThicknessMinimum", 100.0).max(0.0),
            field("iridescenceThicknessMaximum", 400.0).max(0.0),
        ];
    }
    Ok(())
}

/// Serializes the `KHR_materials_*` extension members `mat` needs, one `"name":{...}` JSON
/// member per extension. `emissive_strength` is the factor already divided out of
/// `emissiveFactor`.
pub(crate) fn material_extension_fields(
    mat: &ImportedMaterial,
    emissive_strength: f32,
) -> Vec<String> {
    let mut ext_fields = Vec::new();
    if emissive_strength > 1.0 {
        ext_fields.push(format!(
            "\"KHR_materials_emissive_strength\":{{\"emissiveStrength\":{}}}",
            fmt_json_f32(emissive_strength),
        ));
    }
    if mat.clearcoat_factor > 1e-6 {
        ext_fields.push(format!(
            "\"KHR_materials_clearcoat\":{{\"clearcoatFactor\":{},\"clearcoatRoughnessFactor\":{}}}",
            fmt_json_f32(mat.clearcoat_factor),
            fmt_json_f32(mat.clearcoat_roughness_factor),
        ));
    }
    if mat.transmission_factor > 1e-6 {
        ext_fields.push(format!(
            "\"KHR_materials_transmission\":{{\"transmissionFactor\":{}}}",
            fmt_json_f32(mat.transmission_factor),
        ));
        let mut volume = format!("\"thicknessFactor\":{}", fmt_json_f32(mat.thickness_factor));
        // JSON has no infinity, and glTF requires a positive distance: anything else is the
        // default of no absorption and stays implicit.
        if mat.attenuation_distance.is_finite() && mat.attenuation_distance > 0.0 {
            volume.push_str(&format!(
                ",\"attenuationDistance\":{},\"attenuationColor\":{}",
                fmt_json_f32(mat.attenuation_distance),
                fmt_json_f32_slice(&mat.attenuation_color),
            ));
        }
        ext_fields.push(format!("\"KHR_materials_volume\":{{{volume}}}"));
    }
    if (mat.ior - 1.5).abs() > 1e-5 {
        ext_fields.push(format!(
            "\"KHR_materials_ior\":{{\"ior\":{}}}",
            fmt_json_f32(mat.ior),
        ));
    }
    if mat.sheen_factor > 1e-6 {
        let scaled_sheen = [
            mat.sheen_color_factor[0] * mat.sheen_factor,
            mat.sheen_color_factor[1] * mat.sheen_factor,
            mat.sheen_color_factor[2] * mat.sheen_factor,
        ];
        ext_fields.push(format!(
            "\"KHR_materials_sheen\":{{\"sheenColorFactor\":{},\"sheenRoughnessFactor\":{}}}",
            fmt_json_f32_slice(&scaled_sheen),
            fmt_json_f32(mat.sheen_roughness_factor),
        ));
    }
    if mat.anisotropy_strength > 1e-6 {
        ext_fields.push(format!(
            "\"KHR_materials_anisotropy\":{{\"anisotropyStrength\":{},\"anisotropyRotation\":{}}}",
            fmt_json_f32(mat.anisotropy_strength),
            fmt_json_f32(mat.anisotropy_rotation),
        ));
    }
    if mat.iridescence_factor > 1e-6 {
        ext_fields.push(format!(
            "\"KHR_materials_iridescence\":{{\"iridescenceFactor\":{},\"iridescenceIor\":{},\"iridescenceThicknessMinimum\":{},\"iridescenceThicknessMaximum\":{}}}",
            fmt_json_f32(mat.iridescence_factor),
            fmt_json_f32(mat.iridescence_ior),
            fmt_json_f32(mat.iridescence_thickness_range[0]),
            fmt_json_f32(mat.iridescence_thickness_range[1]),
        ));
    }
    ext_fields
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

    /// Writes `material` into a `.glb` and reads it back.
    fn through_glb(material: &StandardMaterial) -> (String, StandardMaterial) {
        let mut builder = crate::assets::GlbBuilder::new();
        builder.add_material(ImportedMaterial::from_standard_material("m", material));
        let json = builder.build_gltf_embedded();
        let asset = crate::assets::parse_glb(&builder.build()).expect("glb parses");
        (json, asset.materials[0].to_standard_material(&[]))
    }

    #[test]
    fn volume_anisotropy_and_iridescence_survive_a_glb_round_trip() {
        let material = StandardMaterial::refractive_glass(0xffffff, 1.5, 0.1)
            .with_thickness(0.75)
            .with_attenuation_linear([0.25, 0.5, 0.75], 2.5)
            .with_anisotropy(0.75, 0.5)
            .with_iridescence(0.5, 1.75)
            .with_iridescence_thickness(250.0, 650.0);
        let (json, back) = through_glb(&material);
        for extension in [
            "KHR_materials_volume",
            "KHR_materials_anisotropy",
            "KHR_materials_iridescence",
        ] {
            assert_eq!(
                json.matches(extension).count(),
                2,
                "{extension} is used and declared in extensionsUsed"
            );
        }
        assert_eq!(back.attenuation_color, [0.25, 0.5, 0.75]);
        assert_eq!(back.attenuation_distance, 2.5);
        assert_eq!((back.anisotropy, back.anisotropy_rotation), (0.75, 0.5));
        assert_eq!((back.iridescence, back.iridescence_ior), (0.5, 1.75));
        assert_eq!(back.iridescence_thickness_range, [250.0, 650.0]);
    }

    #[test]
    fn inactive_lobes_are_left_out_of_the_file_and_default_on_import() {
        // Unbounded attenuation has no JSON spelling; it must stay implicit and come back as none.
        let glass = StandardMaterial::refractive_glass(0xffffff, 1.5, 0.1);
        let (json, back) = through_glb(&glass);
        assert!(!json.contains("attenuationDistance"));
        assert!(!json.contains("KHR_materials_anisotropy"));
        assert!(!json.contains("KHR_materials_iridescence"));
        assert!(!back.has_volume_attenuation());
        assert!(!back.has_anisotropy() && !back.has_iridescence());
    }

    #[test]
    fn a_distance_gltf_forbids_is_never_written() {
        // The field is public, so a caller can set what the builders would refuse.
        for distance in [0.0, -2.0] {
            let mut glass = StandardMaterial::refractive_glass(0xffffff, 1.5, 0.1);
            glass.attenuation_distance = distance;
            let (json, _) = through_glb(&glass);
            assert!(!json.contains("attenuationDistance"), "wrote {distance}");
        }
    }

    #[test]
    fn extension_defaults_follow_the_gltf_specification() {
        let json = r#"{
            "asset": { "version": "2.0" },
            "materials": [{
                "extensions": {
                    "KHR_materials_volume": { "attenuationDistance": -1.0 },
                    "KHR_materials_anisotropy": { "anisotropyStrength": 3.0 },
                    "KHR_materials_iridescence": { "iridescenceFactor": 1.0 }
                }
            }]
        }"#;
        let asset = crate::assets::parse_gltf(json).expect("gltf parses");
        let material = &asset.materials[0];
        assert_eq!(
            material.attenuation_distance,
            f32::INFINITY,
            "a non-positive distance is invalid and means no absorption"
        );
        assert_eq!(material.attenuation_color, [1.0; 3]);
        assert_eq!(material.anisotropy_strength, 1.0);
        assert_eq!(material.anisotropy_rotation, 0.0);
        assert_eq!(material.iridescence_ior, 1.3);
        assert_eq!(material.iridescence_thickness_range, [100.0, 400.0]);
        // Without a thickness map the film is as thick as the maximum.
        let standard = material.to_standard_material(&[]);
        assert_eq!(standard.iridescence_thickness(), 400.0);

        // That holds even for a file whose maximum is below its minimum.
        let mut inverted = material.clone();
        inverted.iridescence_thickness_range = [400.0, 100.0];
        assert_eq!(
            inverted.to_standard_material(&[]).iridescence_thickness(),
            100.0
        );
    }
}
