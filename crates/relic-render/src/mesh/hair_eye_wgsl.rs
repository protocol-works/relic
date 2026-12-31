//! Pipeline-specialized WGSL shaders for AAA character shading:
//! - [`MeshShadingProfile::MarschnerHair`](super::MeshShadingProfile::MarschnerHair): physically-based
//!   Marschner (2003) / d'Eon (2011) / Chiang (2016) 3-lobe (`R / TT / TRT`) hair fiber shading
//!   with eumelanin/pheomelanin + dye absorption `sigma_a`, cuticle tilt shifts (`-2*alpha`,
//!   `+alpha`, `+4*alpha`), azimuthal TRT caustic glints, backlit TT forward-scattering, and Zinke
//!   dual-scattering energy compensation.
//! - [`MeshShadingProfile::CorneaEye`](super::MeshShadingProfile::CorneaEye): physically-based
//!   anatomical eye shading with Snell's law corneal dome refraction (`ior = 1.376`), anterior-chamber
//!   recessed iris ray-plane parallax (`iris_depth`), dilated pupil masking, accordion-stretching
//!   radial iris stroma fibers, limbus darkening ring, key-light concave iris bowl caustics, and
//!   tear-film corneal clearcoat + wet sclera meniscus reflections.
//!
//! Because both compile as dedicated lazy [`super::MeshShadingProfile`] permutations, all
//! non-hair and non-eye meshes (`Unlit`, `Lean*`, `CoatedSurface`, and `FullPhysical`) pay **zero**
//! ALU or register overhead.

mod cornea_eye;
mod marschner_hair;

use crate::irradiance_volume::lit_irradiance_volume_wgsl;
use crate::light_clusters::{
    LIGHT_CLUSTER_WGSL, MeshShaderCaps, custom_light_point_tail_loop_wgsl,
    light_cluster_uniform_init_wgsl, light_prefix_loop_wgsl_with, wgsl_enable_directives,
};

use super::glint_wgsl::GLINT_CORE_WGSL;
use super::lean_wgsl::brdf::{LEAN_PERTURB_NORMAL_WGSL, LEAN_SHARED_LTC_ENV_WGSL};
use super::lean_wgsl::coated::{
    COATED_CUTOUT_COVERAGE_WGSL, COATED_CUTOUT_DISCARD_WGSL, COATED_CUTOUT_HELPERS_WGSL,
    COATED_DITHER_SHADOW_FADE_WGSL, COATED_FRAGMENT_TAIL_WGSL, COATED_HEADER_WGSL,
    COATED_SOLID_ALPHA_WGSL, COATED_SOLID_SHADOW_FADE_WGSL, apply_foliage_wind_header_and_vertex,
};
use super::lighting_ext_wgsl::LIGHTING_EXT_WGSL;
use super::lightmap_wgsl::LIGHTMAP_WGSL;
use super::shadow_wgsl::SHADOW_SAMPLING_WGSL;
use super::surface_detail_wgsl::{
    BASE_ALBEDO_WGSL, BASE_NORMAL_WGSL, BASE_SAMPLES_WGSL, DETAIL_ALBEDO_WGSL, DETAIL_NORMAL_WGSL,
    DETAIL_SAMPLES_WGSL, SURFACE_DETAIL_WGSL,
};

use self::cornea_eye::{
    CORNEA_EYE_BRDF_WGSL, CORNEA_EYE_FRAGMENT_HEAD_WGSL, CORNEA_EYE_FRAGMENT_MID_WGSL,
    CORNEA_EYE_LIGHT_BODY_WGSL, CORNEA_EYE_POINT_BODY_WGSL, CORNEA_EYE_VERTEX_WGSL,
};
use self::marschner_hair::{
    MARSCHNER_HAIR_BRDF_WGSL, MARSCHNER_HAIR_FRAGMENT_HEAD_WGSL, MARSCHNER_HAIR_FRAGMENT_MID_WGSL,
    MARSCHNER_HAIR_LIGHT_BODY_WGSL, MARSCHNER_HAIR_POINT_BODY_WGSL, MARSCHNER_HAIR_VERTEX_WGSL,
};

#[expect(
    clippy::too_many_arguments,
    reason = "internal shader assembly helper combining vertex, BRDF, light-loop, and detail chunks"
)]
fn build_specialized_character_wgsl(
    solid: bool,
    coverage: bool,
    detail: bool,
    caps: MeshShaderCaps,
    base_vertex: &str,
    brdf_wgsl: &str,
    frag_head: &str,
    light_body: &str,
    frag_mid: &str,
    point_body: &str,
) -> String {
    let (cutout, shadow_fade, cutout_helpers) = if solid {
        (COATED_SOLID_ALPHA_WGSL, COATED_SOLID_SHADOW_FADE_WGSL, "")
    } else if coverage {
        (
            COATED_CUTOUT_COVERAGE_WGSL,
            COATED_DITHER_SHADOW_FADE_WGSL,
            COATED_CUTOUT_HELPERS_WGSL,
        )
    } else {
        (
            COATED_CUTOUT_DISCARD_WGSL,
            COATED_DITHER_SHADOW_FADE_WGSL,
            COATED_CUTOUT_HELPERS_WGSL,
        )
    };
    let (samples, albedo, normal, detail_helpers) = if detail {
        (
            DETAIL_SAMPLES_WGSL,
            DETAIL_ALBEDO_WGSL,
            DETAIL_NORMAL_WGSL,
            SURFACE_DETAIL_WGSL,
        )
    } else {
        (BASE_SAMPLES_WGSL, BASE_ALBEDO_WGSL, BASE_NORMAL_WGSL, "")
    };
    let (header, wind_helpers, vertex) =
        apply_foliage_wind_header_and_vertex(COATED_HEADER_WGSL, base_vertex);
    // Keep transcendental Marschner longitudinal angles (`asin`, `acos`) and Snell corneal
    // ray-plane parallax intersections in full `f32` precision while honoring `subgroupOr`.
    let enables = wgsl_enable_directives(MeshShaderCaps {
        shader_f16: false,
        subgroups: caps.subgroups,
    });
    let cluster_init = light_cluster_uniform_init_wgsl(caps.subgroups);
    format!(
        "{enables}{header}\n{LIGHTMAP_WGSL}\n{GLINT_CORE_WGSL}\n{wind_helpers}\n{vertex}\n{}\n{LEAN_SHARED_LTC_ENV_WGSL}\n{brdf_wgsl}\n{LEAN_PERTURB_NORMAL_WGSL}\n{SHADOW_SAMPLING_WGSL}\n{LIGHTING_EXT_WGSL}\n{LIGHT_CLUSTER_WGSL}\n{}\n{cutout_helpers}{detail_helpers}\n{}{}{frag_mid}{}{COATED_FRAGMENT_TAIL_WGSL}",
        crate::post::TONEMAP_AGX_WGSL,
        lit_irradiance_volume_wgsl(),
        frag_head
            .replace("/*MATERIAL_SAMPLES*/", samples)
            .replace("/*CLUSTER_MASK*/", cluster_init)
            .replace("/*ALBEDO*/", albedo)
            .replace("/*NORMAL*/", normal)
            .replace("/*CUTOUT*/", cutout)
            .replace("/*SHADOW_FADE*/", shadow_fade),
        light_prefix_loop_wgsl_with(light_body, caps.subgroups),
        custom_light_point_tail_loop_wgsl(point_body),
    )
}

/// Builds the complete pipeline-specialized WGSL module for
/// [`super::MeshShadingProfile::MarschnerHair`].
pub(crate) fn build_marschner_hair_mesh_wgsl_with(
    solid: bool,
    coverage: bool,
    detail: bool,
    caps: MeshShaderCaps,
) -> String {
    build_specialized_character_wgsl(
        solid,
        coverage,
        detail,
        caps,
        MARSCHNER_HAIR_VERTEX_WGSL,
        MARSCHNER_HAIR_BRDF_WGSL,
        MARSCHNER_HAIR_FRAGMENT_HEAD_WGSL,
        MARSCHNER_HAIR_LIGHT_BODY_WGSL,
        MARSCHNER_HAIR_FRAGMENT_MID_WGSL,
        MARSCHNER_HAIR_POINT_BODY_WGSL,
    )
}

/// Builds the complete pipeline-specialized WGSL module for
/// [`super::MeshShadingProfile::CorneaEye`].
pub(crate) fn build_cornea_eye_mesh_wgsl_with(
    solid: bool,
    coverage: bool,
    detail: bool,
    caps: MeshShaderCaps,
) -> String {
    build_specialized_character_wgsl(
        solid,
        coverage,
        detail,
        caps,
        CORNEA_EYE_VERTEX_WGSL,
        CORNEA_EYE_BRDF_WGSL,
        CORNEA_EYE_FRAGMENT_HEAD_WGSL,
        CORNEA_EYE_LIGHT_BODY_WGSL,
        CORNEA_EYE_FRAGMENT_MID_WGSL,
        CORNEA_EYE_POINT_BODY_WGSL,
    )
}

/// Returns baseline Marschner hair and cornea/iris eye WGSL permutations (`(label, wgsl)`) for
/// zero-GPU multi-backend (`MSL` / `SPIR-V` / `HLSL`) validation.
#[cfg(test)]
pub(crate) fn cross_backend_wgsl_sources() -> Vec<(&'static str, String)> {
    let caps = MeshShaderCaps::default();
    vec![
        (
            "mesh/marschner_hair_solid",
            build_marschner_hair_mesh_wgsl_with(true, false, false, caps),
        ),
        (
            "mesh/marschner_hair_cutout",
            build_marschner_hair_mesh_wgsl_with(false, false, false, caps),
        ),
        (
            "mesh/marschner_hair_coverage",
            build_marschner_hair_mesh_wgsl_with(false, true, false, caps),
        ),
        (
            "mesh/marschner_hair_detail",
            build_marschner_hair_mesh_wgsl_with(true, false, true, caps),
        ),
        (
            "mesh/cornea_eye_solid",
            build_cornea_eye_mesh_wgsl_with(true, false, false, caps),
        ),
        (
            "mesh/cornea_eye_cutout",
            build_cornea_eye_mesh_wgsl_with(false, false, false, caps),
        ),
        (
            "mesh/cornea_eye_detail",
            build_cornea_eye_mesh_wgsl_with(true, false, true, caps),
        ),
    ]
}
