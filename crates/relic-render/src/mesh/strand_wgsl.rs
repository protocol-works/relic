//! Opt-in dual-lobe anisotropic strand (Kajiya–Kay / Marschner) and grazing Charlie microfiber
//! velvet WGSL helpers and shader patching for [`InstancedMeshPass`](super::InstancedMeshPass).
//!
//! Full physically-based 3-lobe Marschner / Chiang 2016 (`R / TT / TRT`) hair and cornea/iris eye
//! shading live in [`super::hair_eye_wgsl`] under their own dedicated [`super::MeshShadingProfile`]
//! pipelines so standard and physical materials pay zero extra ALU or register cost.
//!
//! Compiled only when `--features pbr-strand` is enabled so default / slim `wasm32` builds pay
//! zero shader or code-size overhead. Strand materials are routed exclusively to
//! `MeshShadingProfile::FullPhysical`, so non-strand materials on `Lean*` / `CoatedSurface` pay
//! zero runtime overhead, and non-strand `FullPhysical` materials take the exact original GGX
//! branch (`volume_iridescence.w >= 0.0`, `surf.strand_exp2 == 0.0`).

/// Shared `f32` WGSL helpers unpacking per-instance strand parameters and evaluating dual-lobe
/// Kajiya–Kay / Marschner tangent-shifted specular + grazing Charlie microfiber velvet fuzz.
pub(super) const STRAND_HELPERS_WGSL: &str = r#"
fn unpack_strand_primary(packed: f32) -> vec3<f32> {
    let bits = u32(floor(max(packed, 0.0) + 0.5));
    let shift1 = f32((bits >> 15u) & 255u) * (2.0 / 255.0) - 1.0;
    let gloss1 = f32((bits >> 7u) & 255u) * (1.0 / 255.0);
    let str1 = f32(bits & 127u) * (2.0 / 127.0);
    return vec3<f32>(shift1, gloss1, str1);
}

fn unpack_strand_secondary(packed: f32) -> vec2<f32> {
    let bits = u32(floor(max(packed, 0.0) + 0.5));
    let shift2 = f32((bits >> 11u) & 2047u) * (2.0 / 2047.0) - 1.0;
    let gloss2 = f32(bits & 2047u) * (1.0 / 2047.0);
    return vec2<f32>(shift2, gloss2);
}

fn strand_gloss_to_exp(gloss: f32) -> f32 {
    return exp2(mix(3.0, 9.0, clamp(gloss, 0.0, 1.0)));
}

fn strand_shift_tangent(t: vec3<f32>, n: vec3<f32>, shift: f32) -> vec3<f32> {
    let shifted = t + n * shift;
    let len2 = dot(shifted, shifted);
    return select(t, shifted * inverseSqrt(len2), len2 > 1e-8);
}

fn strand_spec_lobe(t_shifted: vec3<f32>, h: vec3<f32>, exp_k: f32) -> f32 {
    let tdoth = clamp(dot(t_shifted, h), -1.0, 1.0);
    let sin_th = sqrt(max(1.0 - tdoth * tdoth, 0.0));
    let norm = min((exp_k + 2.0) / (8.0 * PI), 24.0);
    return pow(sin_th, exp_k) * norm;
}

fn strand_charlie_velvet(ndoth: f32, ndotv: f32, ndotl: f32, inv_alpha: f32) -> f32 {
    let sin2h = max(1.0 - ndoth * ndoth, 0.0078125);
    let d_c = (2.0 + inv_alpha) * pow(sin2h, inv_alpha * 0.5) / TAU;
    let v_n = 1.0 / max(4.0 * (ndotl + ndotv - ndotl * ndotv), 1e-4);
    return min(d_c * v_n, 64.0);
}

fn eval_strand_direct_brdf(
    n: vec3<f32>,
    v: vec3<f32>,
    l: vec3<f32>,
    ndotv: f32,
    ndotl: f32,
    albedo_diff: vec3<f32>,
    f0: vec3<f32>,
    sheen_scaled: vec3<f32>,
    sheen_inv_alpha: f32,
    t_strand: vec3<f32>,
    strand_p1: vec4<f32>,
    strand_p2: vec4<f32>,
    strand_exp2: f32,
    radiance: vec3<f32>,
) -> vec3<f32> {
    let h = normalize(v + l);
    let ndoth = max(dot(n, h), 0.0);
    let vdoth = max(dot(v, h), 0.0);

    let shift1 = strand_p1.x;
    let exp1 = strand_p1.y;
    let str1 = strand_p1.z;
    let velvet_fuzz = strand_p1.w;
    let secondary_tint = strand_p2.xyz;
    let shift2 = strand_p2.w;

    let t1 = strand_shift_tangent(t_strand, n, shift1);
    let t2 = strand_shift_tangent(t_strand, n, shift2);

    let fresnel = f_schlick(vdoth, max(f0, vec3<f32>(0.04)));
    let lobe1 = strand_spec_lobe(t1, h, exp1);
    let lobe2 = strand_spec_lobe(t2, h, strand_exp2);

    // Primary cuticle / fiber specular (achromatic Fresnel-weighted) + secondary colored TRT lobe.
    let primary_spec = mix(vec3<f32>(0.92, 0.94, 0.98), fresnel, 0.45) * (lobe1 * str1 * 0.32);
    let secondary_spec = secondary_tint * (lobe2 * 0.36);

    // Plush microfiber diffuse softening for velvet; crisp Kajiya-Kay diffuse for silk/hair.
    let grazing = clamp(1.0 - ndotv, 0.0, 1.0);
    let velvet_wrap = mix(1.0, 0.82 + 0.38 * grazing, clamp(velvet_fuzz, 0.0, 1.0));
    var base = (vec3<f32>(1.0) - fresnel * 0.5) * albedo_diff * velvet_wrap
        + primary_spec
        + secondary_spec;

    // Grazing Charlie microfiber velvet retro-reflection + optional authored sheen tint.
    if (velvet_fuzz > 1e-4) {
        let has_sheen = max(sheen_scaled.x, max(sheen_scaled.y, sheen_scaled.z)) > 1e-4;
        let velvet_tint = select(
            mix(albedo_diff * PI, vec3<f32>(1.0), 0.32),
            sheen_scaled,
            has_sheen,
        );
        let inv_a = select(4.5, sheen_inv_alpha, sheen_inv_alpha > 0.0);
        let retro = strand_charlie_velvet(ndoth, ndotv, ndotl, inv_a);
        let rim_boost = 0.35 + 0.85 * pow(grazing, 2.2);
        base += velvet_tint * (velvet_fuzz * retro * rim_boost * 0.65);
    } else if (sheen_inv_alpha > 0.0) {
        base += sheen_scaled * strand_charlie_velvet(ndoth, ndotv, ndotl, sheen_inv_alpha);
    }

    return base * (radiance * ndotl);
}

fn eval_strand_ambient_velvet(
    velvet_fuzz: f32,
    ndotv: f32,
    albedo: vec3<f32>,
    sheen_rgb: vec3<f32>,
    hemi_extra: vec3<f32>,
    ao: f32,
) -> vec3<f32> {
    if (velvet_fuzz <= 1e-4) {
        return vec3<f32>(0.0);
    }
    let has_sheen = max(sheen_rgb.x, max(sheen_rgb.y, sheen_rgb.z)) > 1e-4;
    let velvet_tint = select(mix(albedo, vec3<f32>(1.0), 0.35), sheen_rgb, has_sheen);
    let grazing = pow(clamp(1.0 - ndotv, 0.0, 1.0), 2.6);
    let env_irrad = max(u.ambient.rgb * max(u.ambient.w, 0.30) + hemi_extra, vec3<f32>(0.18));
    return velvet_tint * (velvet_fuzz * grazing * 0.72) * env_irrad * ao;
}
"#;

const STRAND_F32_SURFACE_HELPER: &str = r#"
fn brdf_with_strand(
    surf_in: BrdfSurface,
    t: vec3<f32>,
    p1: vec3<f32>,
    p2: vec2<f32>,
    secondary_tint: vec3<f32>,
    velvet_fuzz: f32,
) -> BrdfSurface {
    var surf = surf_in;
    surf.aniso_strength = 0.85;
    surf.aniso_t = t;
    surf.aniso_b = cross(surf.n, t);
    surf.strand_p1 = vec4<f32>(p1.x, strand_gloss_to_exp(p1.y), p1.z, velvet_fuzz);
    surf.strand_p2 = vec4<f32>(secondary_tint, p2.x);
    surf.strand_exp2 = strand_gloss_to_exp(p2.y);
    return surf;
}
"#;

const STRAND_F16_SURFACE_HELPER: &str = r#"
fn brdf_with_strand_h(
    surf_in: BrdfSurface,
    t: vec3<f32>,
    p1: vec3<f32>,
    p2: vec2<f32>,
    secondary_tint: vec3<f32>,
    velvet_fuzz: f32,
) -> BrdfSurface {
    var surf = surf_in;
    let t_h = vec3<f16>(t);
    surf.aniso_strength = 0.85h;
    surf.aniso_t = t_h;
    surf.aniso_b = cross(surf.n, t_h);
    surf.strand_p1 = vec4<f32>(p1.x, strand_gloss_to_exp(p1.y), p1.z, velvet_fuzz);
    surf.strand_p2 = vec4<f32>(secondary_tint, p2.x);
    surf.strand_exp2 = strand_gloss_to_exp(p2.y);
    return surf;
}
"#;

const F32_ANISO_BLOCK: &str = r#"        let aniso_strength = min(length(aniso_film.xy), 1.0);
        if aniso_strength > 1e-4 {
            let stretch = aniso_direction(n, dp1, dp2, duv1, duv2, aniso_film.xy / aniso_strength);
            surf = brdf_with_anisotropy(surf, stretch, aniso_strength, roughness);
        }"#;

const F32_STRAND_OR_ANISO_BLOCK: &str = r#"        if volume_iridescence.w < -0.5 {
            let strand_dir_len = length(aniso_film.xy);
            let strand_dir = select(
                vec2<f32>(1.0, 0.0),
                aniso_film.xy / max(strand_dir_len, 1e-5),
                strand_dir_len > 1e-4,
            );
            let t_strand = aniso_direction(n, dp1, dp2, duv1, duv2, strand_dir);
            let p1 = unpack_strand_primary(aniso_film.z);
            let p2 = unpack_strand_secondary(aniso_film.w);
            let velvet_fuzz = max(-volume_iridescence.w - 1.0, 0.0);
            let sec_tint = max(volume_iridescence.xyz, vec3<f32>(0.0));
            surf = brdf_with_strand(surf, t_strand, p1, p2, sec_tint, velvet_fuzz);
        } else {
            let aniso_strength = min(length(aniso_film.xy), 1.0);
            if aniso_strength > 1e-4 {
                let stretch = aniso_direction(n, dp1, dp2, duv1, duv2, aniso_film.xy / aniso_strength);
                surf = brdf_with_anisotropy(surf, stretch, aniso_strength, roughness);
            }
        }"#;

const F16_ANISO_BLOCK: &str = r#"        let aniso_strength = min(length(aniso_film.xy), 1.0);
        if (aniso_strength > 1e-4) {
            let stretch = aniso_direction(n, dp1, dp2, duv1, duv2, aniso_film.xy / aniso_strength);
            surf = brdf_with_anisotropy_h(surf, stretch, aniso_strength, roughness);
        }"#;

const F16_STRAND_OR_ANISO_BLOCK: &str = r#"        if (volume_iridescence.w < -0.5) {
            let strand_dir_len = length(aniso_film.xy);
            let strand_dir = select(
                vec2<f32>(1.0, 0.0),
                aniso_film.xy / max(strand_dir_len, 1e-5),
                strand_dir_len > 1e-4,
            );
            let t_strand = aniso_direction(n, dp1, dp2, duv1, duv2, strand_dir);
            let p1 = unpack_strand_primary(aniso_film.z);
            let p2 = unpack_strand_secondary(aniso_film.w);
            let velvet_fuzz = max(-volume_iridescence.w - 1.0, 0.0);
            let sec_tint = max(volume_iridescence.xyz, vec3<f32>(0.0));
            surf = brdf_with_strand_h(surf, t_strand, p1, p2, sec_tint, velvet_fuzz);
        } else {
            let aniso_strength = min(length(aniso_film.xy), 1.0);
            if (aniso_strength > 1e-4) {
                let stretch = aniso_direction(n, dp1, dp2, duv1, duv2, aniso_film.xy / aniso_strength);
                surf = brdf_with_anisotropy_h(surf, stretch, aniso_strength, roughness);
            }
        }"#;

const F32_DIRECT_BRDF_ANCHOR: &str = r#"fn eval_direct_brdf(
    surf: BrdfSurface,
    l: vec3<f32>,
    ndotl: f32,
    radiance: vec3<f32>,
) -> vec3<f32> {
    let h = normalize(surf.v + l);"#;

const F32_DIRECT_BRDF_PATCHED: &str = r#"fn eval_direct_brdf(
    surf: BrdfSurface,
    l: vec3<f32>,
    ndotl: f32,
    radiance: vec3<f32>,
) -> vec3<f32> {
    if (surf.strand_exp2 > 0.0) {
        return eval_strand_direct_brdf(
            surf.n,
            surf.v,
            l,
            surf.ndotv,
            ndotl,
            surf.albedo_diff,
            surf.f0,
            surf.sheen_scaled,
            surf.sheen_inv_alpha,
            surf.aniso_t,
            surf.strand_p1,
            surf.strand_p2,
            surf.strand_exp2,
            radiance,
        );
    }
    let h = normalize(surf.v + l);"#;

const F16_DIRECT_BRDF_ANCHOR: &str = r#"fn eval_direct_brdf_h(
    surf: BrdfSurface,
    l: vec3<f16>,
    ndotl: f16,
    radiance: vec3<f32>,
) -> vec3<f32> {
    let h = normalize(surf.v + l);"#;

const F16_DIRECT_BRDF_PATCHED: &str = r#"fn eval_direct_brdf_h(
    surf: BrdfSurface,
    l: vec3<f16>,
    ndotl: f16,
    radiance: vec3<f32>,
) -> vec3<f32> {
    if (surf.strand_exp2 > 0.0) {
        return eval_strand_direct_brdf(
            vec3<f32>(surf.n),
            vec3<f32>(surf.v),
            vec3<f32>(l),
            f32(surf.ndotv),
            f32(ndotl),
            vec3<f32>(surf.albedo_diff),
            vec3<f32>(surf.f0),
            vec3<f32>(surf.sheen_scaled),
            f32(surf.sheen_inv_alpha),
            vec3<f32>(surf.aniso_t),
            surf.strand_p1,
            surf.strand_p2,
            surf.strand_exp2,
            radiance,
        );
    }
    let h = normalize(surf.v + l);"#;

const AMBIENT_ACCUM_ANCHOR: &str = "        lo += ambient_diff + env_spec + bevel + post_direct;";

const AMBIENT_ACCUM_PATCHED: &str = r#"        if (surf.strand_p1.w > 1e-4) {
            ambient_diff += eval_strand_ambient_velvet(
                surf.strand_p1.w,
                ndotv,
                albedo,
                sheen_rgb,
                hemi_extra,
                ao,
            );
        }
        lo += ambient_diff + env_spec + bevel + post_direct;"#;

/// Rewrites a `FullPhysical` fragment shader (`f32` or `f16`) to unpack `StrandParams` from
/// `volume_iridescence` / `aniso_film` and evaluate dual-lobe Kajiya–Kay / Marschner anisotropic
/// specular + grazing Charlie microfiber velvet retro-reflection when `volume_iridescence.w < -0.5`.
pub(super) fn apply_strand_wgsl(wgsl: String) -> String {
    let is_f16 = wgsl.contains("fn eval_direct_brdf_h(");
    let patched = if is_f16 {
        wgsl.replace(
            "    ms_k: f16,\n};",
            "    ms_k: f16,\n    strand_p1: vec4<f32>,\n    strand_p2: vec4<f32>,\n    strand_exp2: f32,\n};",
        )
        .replace(
            "    surf.ms_k = ms_k;\n    return surf;",
            "    surf.ms_k = ms_k;\n    surf.strand_p1 = vec4<f32>(0.0);\n    surf.strand_p2 = vec4<f32>(0.0);\n    surf.strand_exp2 = 0.0;\n    return surf;",
        )
        .replace(F16_ANISO_BLOCK, F16_STRAND_OR_ANISO_BLOCK)
        .replace(F16_DIRECT_BRDF_ANCHOR, F16_DIRECT_BRDF_PATCHED)
        .replace(AMBIENT_ACCUM_ANCHOR, AMBIENT_ACCUM_PATCHED)
    } else {
        wgsl.replace(
            "    ms_k: f32,\n};",
            "    ms_k: f32,\n    strand_p1: vec4<f32>,\n    strand_p2: vec4<f32>,\n    strand_exp2: f32,\n};",
        )
        .replace(
            "    surf.ms_k = 0.0;\n    return surf;",
            "    surf.ms_k = 0.0;\n    surf.strand_p1 = vec4<f32>(0.0);\n    surf.strand_p2 = vec4<f32>(0.0);\n    surf.strand_exp2 = 0.0;\n    return surf;",
        )
        .replace(F32_ANISO_BLOCK, F32_STRAND_OR_ANISO_BLOCK)
        .replace(F32_DIRECT_BRDF_ANCHOR, F32_DIRECT_BRDF_PATCHED)
        .replace(AMBIENT_ACCUM_ANCHOR, AMBIENT_ACCUM_PATCHED)
    };
    let surface_helper = if is_f16 {
        STRAND_F16_SURFACE_HELPER
    } else {
        STRAND_F32_SURFACE_HELPER
    };
    format!("{patched}\n{STRAND_HELPERS_WGSL}\n{surface_helper}")
}

#[cfg(test)]
mod tests {
    use super::super::wgsl::build_mesh_wgsl_mode_with;
    use crate::light_clusters::MeshShaderCaps;

    #[test]
    fn strand_patches_both_f32_and_f16_full_physical_shaders() {
        for shader_f16 in [false, true] {
            let caps = MeshShaderCaps {
                shader_f16,
                subgroups: false,
            };
            let src = build_mesh_wgsl_mode_with(false, false, false, caps);
            assert!(
                src.contains("strand_p1: vec4<f32>"),
                "shader_f16={shader_f16} missing strand_p1 field on BrdfSurface"
            );
            assert!(
                src.contains("surf.strand_exp2 = 0.0;"),
                "shader_f16={shader_f16} missing strand_exp2 default init"
            );
            assert!(
                src.contains("unpack_strand_primary(aniso_film.z)"),
                "shader_f16={shader_f16} missing strand primary unpack"
            );
            assert!(
                src.contains("eval_strand_direct_brdf("),
                "shader_f16={shader_f16} missing eval_strand_direct_brdf dispatch"
            );
            assert!(
                src.contains("eval_strand_ambient_velvet("),
                "shader_f16={shader_f16} missing eval_strand_ambient_velvet call"
            );
        }
    }
}
