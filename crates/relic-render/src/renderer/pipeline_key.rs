//! Pipeline permutations the renderer picks for the materials of a scene.

use relic_core::{BlendMode, ShaderMaterial, StandardMaterial};

use super::material_cache::{MatTexId, NO_TEXTURES};
use crate::line::LineBlend;
use crate::mesh::{GpuBlendMode, MeshPipelineKey, MeshShadingProfile};

/// The lit pipeline of `material`: its blend, depth writing and culling, with coverage edges
/// when it is a cutout that asked for them, and the surface-detail shader when it has a detail
/// map or parallax.
pub(super) fn mesh_pipeline_key(material: &StandardMaterial) -> MeshPipelineKey {
    let blend = match material.blend_mode {
        BlendMode::Additive => GpuBlendMode::Additive,
        BlendMode::Alpha => GpuBlendMode::Alpha,
        BlendMode::Opaque if material.opacity < 1.0 => GpuBlendMode::Alpha,
        BlendMode::Opaque => GpuBlendMode::Opaque,
    };
    MeshPipelineKey::new(blend, material.depth_write, material.double_sided)
        .with_alpha_to_coverage(material.uses_alpha_to_coverage())
        .with_surface_detail(material.has_surface_detail())
}

/// Whether an opaque draw never discards fragments (`alpha_cutoff == 0`, `lod_fade == 0`) and
/// writes depth without multisample coverage modification, making it eligible for the fragment-free
/// camera depth pre-pass and `discard`-free Early-Z color shading.
#[inline]
pub(super) fn is_solid_opaque(
    material: &StandardMaterial,
    pipeline: MeshPipelineKey,
    lod_fade: f32,
) -> bool {
    #[cfg(feature = "foliage-wind")]
    if material.wind_sway > 0.0 {
        return false;
    }
    pipeline.blend == GpuBlendMode::Opaque
        && pipeline.depth_write
        && !pipeline.alpha_to_coverage
        && !material.is_alpha_masked()
        && lod_fade.abs() < 1.0e-4
}

/// Whether an alpha-blended draw writes depth and never discards fragments, so that shading it without
/// `discard` keeps early depth tests and nothing it hides is shaded. Refractive draws have a phase of
/// their own.
#[inline]
pub(super) fn is_solid_blended(material: &StandardMaterial, pipeline: MeshPipelineKey) -> bool {
    #[cfg(feature = "foliage-wind")]
    if material.wind_sway > 0.0 {
        return false;
    }
    pipeline.blend == GpuBlendMode::Alpha
        && pipeline.depth_write
        && !material.is_alpha_masked()
        && !material.is_transmissive()
}

pub(super) fn shader_pipeline_key(shader: &ShaderMaterial) -> MeshPipelineKey {
    let blend = match shader.blend_mode {
        BlendMode::Additive => GpuBlendMode::Additive,
        BlendMode::Alpha => GpuBlendMode::Alpha,
        BlendMode::Opaque => GpuBlendMode::Opaque,
    };
    MeshPipelineKey::new(blend, shader.depth_write, shader.double_sided)
}

pub(super) fn line_blend(mode: BlendMode) -> LineBlend {
    match mode {
        BlendMode::Opaque => LineBlend::Opaque,
        BlendMode::Alpha => LineBlend::Alpha,
        BlendMode::Additive => LineBlend::Additive,
    }
}

/// Whether `material` draws flat unlit (`emissive < 0.0`) without surface detail, shadow-catcher
/// compositing, or refractive transmission, qualifying for [`MeshShadingProfile::Unlit`].
#[inline]
pub(super) fn is_unlit_material(material: &StandardMaterial) -> bool {
    material.emissive < 0.0
        && !material.has_surface_detail()
        && !material.shadow_catcher
        && material.transmission <= 0.0
}

/// Whether `material` uses standard metallic-roughness PBR plus thin-surface translucency
/// without other extended physical lobes (`clearcoat`, `sheen`, `transmission`, custom `ior`,
/// `anisotropy`, `iridescence`, `wetness`, `glints`, `shadow_catcher`, or `surface_detail`),
/// qualifying for [`MeshShadingProfile::LeanTranslucent`].
#[inline]
pub(super) fn is_lean_translucent_material(material: &StandardMaterial) -> bool {
    #[cfg(feature = "pbr-strand")]
    if material.has_strand() {
        return false;
    }
    if material.has_marschner_hair() || material.has_eye() {
        return false;
    }
    !material.has_surface_detail()
        && !material.shadow_catcher
        && (material.is_translucent() || material.translucency > 0.0)
        && material.clearcoat <= 0.0
        && material.transmission <= 0.0
        && material.ior.to_bits() == 1.5_f32.to_bits()
        && material.sheen <= 0.0
        && material.anisotropy <= 0.0
        && material.iridescence <= 0.0
        && material.wetness <= 0.0
        && material.glint_strength <= 0.0
}

/// Whether `material` uses standard metallic-roughness PBR plus refractive `transmission`
/// (custom dielectric IOR + optional Beer–Lambert volume attenuation) without extended coating or
/// micro-surface lobes (`clearcoat`, `sheen`, `translucency`, `anisotropy`, `iridescence`,
/// `wetness`, `glints`, `dispersion`, `shadow_catcher`, or `surface_detail`), qualifying for
/// [`MeshShadingProfile::LeanTransmissive`].
#[inline]
pub(super) fn is_lean_transmissive_material(material: &StandardMaterial) -> bool {
    #[cfg(feature = "pbr-dispersion")]
    if material.has_dispersion() {
        return false;
    }
    #[cfg(feature = "pbr-strand")]
    if material.has_strand() {
        return false;
    }
    if material.has_marschner_hair() || material.has_eye() {
        return false;
    }
    !material.has_surface_detail()
        && !material.shadow_catcher
        && !material.is_translucent()
        && material.translucency <= 0.0
        && material.transmission > 0.0
        && material.clearcoat <= 0.0
        && material.sheen <= 0.0
        && material.anisotropy <= 0.0
        && material.iridescence <= 0.0
        && material.wetness <= 0.0
        && material.glint_strength <= 0.0
}

/// Whether `material` uses pure standard metallic-roughness PBR shading without extended physical
/// lobes, shadow-catcher compositing, or `@group(2)` surface detail.
#[inline]
pub(super) fn is_lean_standard_material(material: &StandardMaterial) -> bool {
    #[cfg(feature = "pbr-strand")]
    if material.has_strand() {
        return false;
    }
    if material.has_marschner_hair() || material.has_eye() {
        return false;
    }
    !material.has_surface_detail()
        && !material.shadow_catcher
        && !material.is_translucent()
        && material.translucency <= 0.0
        && material.clearcoat <= 0.0
        && material.transmission <= 0.0
        && material.ior.to_bits() == 1.5_f32.to_bits()
        && material.sheen <= 0.0
        && material.anisotropy <= 0.0
        && material.iridescence <= 0.0
        && material.wetness <= 0.0
        && material.glint_strength <= 0.0
}

/// Whether a non-lean `material` only uses surface-coating or micro-surface layers (`clearcoat`,
/// `wetness`, `sheen`, `glints`, custom dielectric `ior`, or `@group(2)` `DetailMap` /
/// `Parallax` / `hex_tiling`) without refractive `transmission`, thin-surface `translucency`,
/// `anisotropy`, thin-film `iridescence`, or `shadow_catcher` compositing.
#[inline]
pub(super) fn is_coated_surface_material(material: &StandardMaterial) -> bool {
    #[cfg(feature = "pbr-strand")]
    if material.has_strand() {
        return false;
    }
    if material.has_marschner_hair() || material.has_eye() {
        return false;
    }
    !material.shadow_catcher
        && !material.is_translucent()
        && material.translucency <= 0.0
        && material.transmission <= 0.0
        && material.anisotropy <= 0.0
        && material.iridescence <= 0.0
}

/// Selects the internal PBR shader permutation for `material` and its resolved `tex` key.
#[inline]
pub(super) fn mesh_shading_profile(
    material: &StandardMaterial,
    pipeline: MeshPipelineKey,
    tex: MatTexId,
) -> MeshShadingProfile {
    if is_unlit_material(material) {
        MeshShadingProfile::Unlit
    } else if material.has_marschner_hair() {
        MeshShadingProfile::MarschnerHair
    } else if material.has_eye() {
        MeshShadingProfile::CorneaEye
    } else if is_lean_standard_material(material) {
        if tex == NO_TEXTURES
            && material.normal_map.is_none()
            && !pipeline.alpha_to_coverage
            && !material.is_alpha_masked()
        {
            MeshShadingProfile::LeanUntextured
        } else {
            MeshShadingProfile::LeanTextured
        }
    } else if is_lean_translucent_material(material) {
        MeshShadingProfile::LeanTranslucent
    } else if is_lean_transmissive_material(material) {
        MeshShadingProfile::LeanTransmissive
    } else if is_coated_surface_material(material) {
        MeshShadingProfile::CoatedSurface
    } else {
        MeshShadingProfile::FullPhysical
    }
}

/// Compact sort bucket identifying the exact [`wgpu::RenderPipeline`] permutation used for
/// `(key, profile)` at `samples`, ordering unlit draws first, then lean untextured, lean textured,
/// lean translucent, coated-surface, and full physical variants.
#[inline]
pub(super) const fn pipeline_bucket(
    key: MeshPipelineKey,
    profile: MeshShadingProfile,
    samples: u32,
) -> u16 {
    let prof = match profile {
        MeshShadingProfile::Unlit => 0_u16,
        MeshShadingProfile::LeanUntextured => 1_u16,
        MeshShadingProfile::LeanTextured => 2_u16,
        MeshShadingProfile::LeanTranslucent => 3_u16,
        MeshShadingProfile::LeanTransmissive => 4_u16,
        MeshShadingProfile::CoatedSurface => 5_u16,
        MeshShadingProfile::CorneaEye => 6_u16,
        MeshShadingProfile::MarschnerHair => 7_u16,
        MeshShadingProfile::FullPhysical => 8_u16,
    };
    let coverage = if key.covers(samples) { 1_u16 } else { 0_u16 };
    let detail = if key.surface_detail { 1_u16 } else { 0_u16 };
    (prof << 6) | (coverage << 5) | (detail << 4) | (key.index() as u16)
}

/// Quantizes view-space front-to-back `depth` into a monotonic `u16` bucket so nearby opaque
/// geometry sorts finely for early-Z rejection while distant draws at similar depth can coalesce.
#[inline]
pub(super) fn quantized_front_to_back_depth(depth: f32) -> u16 {
    if !depth.is_finite() || depth <= 0.0 {
        return 0;
    }
    let x = depth + 1.0;
    let bits = x.to_bits();
    let exp = ((bits >> 23) as i32 - 127) as f32;
    let m = f32::from_bits((bits & 0x007f_ffff) | 0x3f80_0000) - 1.0;
    // Continuous degree-3 log2(1 + m) polynomial exact at m = 0, 0.25, 0.75, 1.0 (< 0.06 bucket err).
    let log2_x = exp + m * (1.422_478_3 + m * (-0.577_925_5 + m * 0.155_447_17));
    (log2_x * (64.0 * core::f32::consts::LN_2)).clamp(0.0, f32::from(u16::MAX)) as u16
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pipeline_keys_follow_material_blend_opacity_depth_and_culling() {
        let opaque = mesh_pipeline_key(&StandardMaterial::gold());
        assert_eq!(opaque, MeshPipelineKey::OPAQUE);
        let glass = mesh_pipeline_key(&StandardMaterial::glass(0xff0000, 0.4));
        assert_eq!(glass, MeshPipelineKey::ALPHA);
        let faded = mesh_pipeline_key(&StandardMaterial::gold().with_opacity(0.5));
        assert_eq!(faded.blend, GpuBlendMode::Alpha);
        let additive = mesh_pipeline_key(
            &StandardMaterial::emissive_hex(0x33ccff, 1.0)
                .additive()
                .with_double_sided(true),
        );
        assert_eq!(
            additive,
            MeshPipelineKey::new(GpuBlendMode::Additive, false, true)
        );
        let shader = shader_pipeline_key(&ShaderMaterial::from_fragment("").transparent());
        assert_eq!(shader, MeshPipelineKey::ALPHA);
    }

    #[test]
    fn only_an_opaque_cutout_that_asks_for_it_gets_coverage_edges() {
        let leaf = StandardMaterial::default().with_alpha_cutoff(0.5);
        assert_eq!(mesh_pipeline_key(&leaf), MeshPipelineKey::OPAQUE);
        let smooth = mesh_pipeline_key(&leaf.with_alpha_to_coverage(true));
        assert!(smooth.alpha_to_coverage);
        // Coverage needs samples to cover: a single-sample target keeps the hard discard.
        assert!(smooth.covers(4));
        assert!(!smooth.covers(1));
        let solid = StandardMaterial::default().with_alpha_to_coverage(true);
        assert_eq!(mesh_pipeline_key(&solid), MeshPipelineKey::OPAQUE);
        let blended = MeshPipelineKey::ALPHA.with_alpha_to_coverage(true);
        assert!(!blended.covers(4));
    }

    #[test]
    fn mesh_shading_profile_splits_coated_surface_from_full_physical() {
        use relic_core::{DetailMap, Scene, Texture2D};

        let mut scene = Scene::new();
        let tex_id = scene.add_texture(Texture2D::solid_rgba8([128, 128, 255, 255], false));

        let check = |mat: &StandardMaterial| {
            let key = mesh_pipeline_key(mat);
            mesh_shading_profile(mat, key, NO_TEXTURES)
        };
        assert_eq!(
            check(&StandardMaterial::gold()),
            MeshShadingProfile::LeanUntextured
        );
        assert_eq!(
            check(&StandardMaterial::gold().with_normal_map(tex_id)),
            MeshShadingProfile::LeanTextured
        );

        // CoatedSurface materials: clearcoat, wetness, sheen, glints, custom IOR, detail maps.
        for coated in [
            StandardMaterial::clearcoat_paint(0xaa2233, 0.35, 0.06),
            StandardMaterial::dielectric_hex(0x667788, 0.5).with_wetness(0.65),
            StandardMaterial::velvet(0x882244, 0xffaac8, 0.75),
            StandardMaterial::dielectric_hex(0x555555, 0.35).with_glints(0.7, 180.0),
            StandardMaterial::dielectric_hex(0x8899aa, 0.4).with_ior(1.33),
            StandardMaterial::dielectric_hex(0x8899aa, 0.5)
                .with_detail_map(DetailMap::new(tex_id).with_uv_scale(8.0, 8.0)),
            StandardMaterial::dielectric_hex(0x8899aa, 0.5).with_hex_tiling(true),
        ] {
            assert_eq!(check(&coated), MeshShadingProfile::CoatedSurface);
        }

        // Unlit materials (`emissive < 0.0` without detail / shadow_catcher / transmission).
        assert_eq!(
            check(&StandardMaterial::dielectric_hex(0xffddaa, 1.0).with_emissive(-1.0)),
            MeshShadingProfile::Unlit
        );

        // LeanTranslucent materials: thin-surface translucency without extended coatings.
        assert_eq!(
            check(
                &StandardMaterial::dielectric_hex(0x66aa44, 0.55).with_translucency(0.5, 0x88dd66)
            ),
            MeshShadingProfile::LeanTranslucent
        );

        // LeanTransmissive materials: refractive glass without extended coatings (clearcoat == 0).
        assert_eq!(
            check(&StandardMaterial::dielectric_hex(0xcceeff, 0.06).with_transmission(0.96, 1.52)),
            MeshShadingProfile::LeanTransmissive
        );
        assert_eq!(
            check(
                &StandardMaterial::dielectric_hex(0x66ccaa, 0.08)
                    .with_transmission(0.9, 1.45)
                    .with_thickness(0.5)
                    .with_attenuation(0x66ccaa, 1.0)
            ),
            MeshShadingProfile::LeanTransmissive
        );

        // FullPhysical materials: coated refractive glass, anisotropy, iridescence,
        // shadow_catcher, or translucency combined with coatings.
        let catcher = StandardMaterial {
            shadow_catcher: true,
            ..StandardMaterial::default()
        };
        for full in [
            StandardMaterial::refractive_glass(0xcceeff, 1.52, 0.06),
            StandardMaterial::clearcoat_paint(0x66aa44, 0.55, 0.08)
                .with_translucency(0.5, 0x88dd66),
            StandardMaterial::brushed_metal(0xd8dde8, 0.22, 0.75),
            StandardMaterial::metal_hex(0xaabbcc, 0.2).with_iridescence(0.8, 1.3),
            catcher,
        ] {
            assert_eq!(check(&full), MeshShadingProfile::FullPhysical);
        }

        #[cfg(feature = "pbr-strand")]
        {
            let velvet = StandardMaterial::dielectric_hex(0x8a1020, 0.6)
                .with_strand(relic_core::StrandParams::velvet(1.1));
            assert_eq!(check(&velvet), MeshShadingProfile::FullPhysical);
            let hair = StandardMaterial::dielectric_hex(0xc89a40, 0.35)
                .with_strand(relic_core::StrandParams::hair(-0.15, 0.8, 0xffd070));
            assert_eq!(check(&hair), MeshShadingProfile::FullPhysical);
        }

        let marschner = StandardMaterial::default()
            .with_marschner_hair(relic_core::MarschnerHairParams::auburn());
        assert_eq!(check(&marschner), MeshShadingProfile::MarschnerHair);
        let eye = StandardMaterial::default().with_eye(relic_core::EyeParams::emerald());
        assert_eq!(check(&eye), MeshShadingProfile::CorneaEye);

        assert!(
            pipeline_bucket(
                MeshPipelineKey::OPAQUE,
                MeshShadingProfile::LeanUntextured,
                4
            ) < pipeline_bucket(MeshPipelineKey::OPAQUE, MeshShadingProfile::LeanTextured, 4)
        );
        assert!(
            pipeline_bucket(MeshPipelineKey::OPAQUE, MeshShadingProfile::LeanTextured, 4)
                < pipeline_bucket(
                    MeshPipelineKey::OPAQUE,
                    MeshShadingProfile::CoatedSurface,
                    4
                )
        );
        assert!(
            pipeline_bucket(
                MeshPipelineKey::OPAQUE,
                MeshShadingProfile::CoatedSurface,
                4
            ) < pipeline_bucket(MeshPipelineKey::OPAQUE, MeshShadingProfile::FullPhysical, 4)
        );
    }

    #[test]
    fn fast_quantized_depth_is_monotonic_and_matches_ln_buckets() {
        assert_eq!(quantized_front_to_back_depth(-5.0), 0);
        assert_eq!(quantized_front_to_back_depth(0.0), 0);
        assert_eq!(quantized_front_to_back_depth(f32::NAN), 0);
        assert_eq!(quantized_front_to_back_depth(f32::INFINITY), 0);
        let mut prev = 0_u16;
        for step in 0..=4_000_u32 {
            let d = (step as f32) * 0.05;
            let got = quantized_front_to_back_depth(d);
            let exact = ((d + 1.0).ln() * 64.0).clamp(0.0, f32::from(u16::MAX)) as u16;
            assert!(got >= prev, "non-monotonic at d={d}: {got} < {prev}");
            assert!(got.abs_diff(exact) <= 1, "d={d}: got={got}, exact={exact}");
            prev = got;
        }
    }
}
