//! Opt-in spectral glass dispersion (`KHR_materials_dispersion`) WGSL helpers and shader
//! patching for [`InstancedMeshPass`](super::InstancedMeshPass).
//!
//! Compiled only when `--features pbr-dispersion` is enabled so default / slim `wasm32` builds
//! pay zero shader or code-size overhead.

/// WGSL helpers unpacking `(transmission, dispersion)` from `physical_params.z` and performing
/// physically-based 3-tap RGB chromatic refraction (`KHR_materials_dispersion`:
/// `half_spread = (ior - 1.0) * 0.025 * dispersion`) with a single-tap fast path when
/// `dispersion <= 1e-4`. Where the scene's film is grey the fringes lose their hue.
pub(super) const DISPERSION_HELPERS_WGSL: &str = r#"
fn unpack_transmission_dispersion(packed: f32) -> vec2<f32> {
    if packed >= 0.0 {
        return vec2<f32>(clamp(packed, 0.0, 1.0), 0.0);
    }
    let bits = u32(floor(-packed + 0.5));
    let t = f32(bits & 1023u) * (1.0 / 1023.0);
    let d = f32((bits >> 10u) & 4095u) * (10.0 / 4095.0);
    return vec2<f32>(t, d);
}

fn refracted_grab_uv(
    world_pos: vec3<f32>,
    v: vec3<f32>,
    n: vec3<f32>,
    ior_c: f32,
    thickness: f32,
) -> vec2<f32> {
    let eta = 1.0 / max(ior_c, 1.0);
    let raw_refr = refract(-v, n, eta);
    let refr_dir = select(-v, normalize(raw_refr), dot(raw_refr, raw_refr) > 1e-6);
    let exit_pos = world_pos + refr_dir * thickness;
    let refr_clip = u.view_proj * vec4<f32>(exit_pos, 1.0);
    let refr_ndc = refr_clip.xy / max(refr_clip.w, 1e-5);
    return clamp(
        vec2<f32>(refr_ndc.x * 0.5 + 0.5, 0.5 - refr_ndc.y * 0.5),
        vec2<f32>(0.001),
        vec2<f32>(0.999),
    );
}

fn sample_dispersed_transmission(
    world_pos: vec3<f32>,
    v: vec3<f32>,
    n: vec3<f32>,
    ior: f32,
    dispersion: f32,
    thickness: f32,
    grab_mip: f32,
) -> vec3<f32> {
    if dispersion <= 1e-4 {
        let uv_g = refracted_grab_uv(world_pos, v, n, ior, thickness);
        return max(
            textureSampleLevel(transmission_grab, ibl_sampler, uv_g, grab_mip).rgb,
            vec3<f32>(0.0),
        );
    }
    let ior_base = max(ior, 1.0);
    let half_spread = (ior_base - 1.0) * 0.025 * dispersion;
    let uv_r = refracted_grab_uv(world_pos, v, n, max(1.0, ior_base - half_spread), thickness);
    let uv_g = refracted_grab_uv(world_pos, v, n, ior_base, thickness);
    let uv_b = refracted_grab_uv(world_pos, v, n, ior_base + half_spread, thickness);
    let tap_r = textureSampleLevel(transmission_grab, ibl_sampler, uv_r, grab_mip).rgb;
    let tap_g = textureSampleLevel(transmission_grab, ibl_sampler, uv_g, grab_mip).rgb;
    let tap_b = textureSampleLevel(transmission_grab, ibl_sampler, uv_b, grab_mip).rgb;
    var rgb = vec3<f32>(tap_r.r, tap_g.g, tap_b.b);
    let film_here = film_at(world_pos);
    if film_here.x > 0.0 {
        // On grey film the spread only blurs: each tap counts whole, by how bright its channel
        // is, so that a grey edge stays grey and what keeps its colour behind the glass does too.
        rgb = mix(rgb, tap_r * 0.2126 + tap_g * 0.7152 + tap_b * 0.0722, film_here.x);
    }
    return max(rgb, vec3<f32>(0.0));
}
"#;

const SINGLE_TAP_BLOCK: &str = r#"            let eta = 1.0 / max(ior, 1.0);
            let raw_refr = refract(-v, n, eta);
            let refr_dir = select(-v, normalize(raw_refr), dot(raw_refr, raw_refr) > 1e-6);
            let exit_pos = in.world_pos + refr_dir * thickness;
            let refr_clip = u.view_proj * vec4<f32>(exit_pos, 1.0);
            let refr_ndc = refr_clip.xy / max(refr_clip.w, 1e-5);
            let refracted_uv = clamp(
                vec2<f32>(refr_ndc.x * 0.5 + 0.5, 0.5 - refr_ndc.y * 0.5),
                vec2<f32>(0.001),
                vec2<f32>(0.999),
            );
            let grab_mip = clamp(roughness, 0.0, 1.0) * u.ibl_params.w;
            let grab_rgb = max(
                textureSampleLevel(transmission_grab, ibl_sampler, refracted_uv, grab_mip).rgb,
                vec3<f32>(0.0),
            );"#;

const DISPERSED_TAP_BLOCK: &str = r#"            let grab_mip = clamp(roughness, 0.0, 1.0) * u.ibl_params.w;
            let grab_rgb = sample_dispersed_transmission(
                in.world_pos, v, n, ior, dispersion, thickness, grab_mip,
            );"#;

/// Rewrites a full-physical fragment shader (`f32` or `f16`) to unpack `dispersion` and evaluate
/// `sample_dispersed_transmission` when `transmission > 0.001`.
pub(super) fn apply_dispersion_wgsl(wgsl: String) -> String {
    let patched = wgsl
        .replace(
            "let transmission = clamp(in.physical_params.z, 0.0, 1.0);",
            "let transm_disp = unpack_transmission_dispersion(in.physical_params.z);\n        let transmission = transm_disp.x;\n        let dispersion = transm_disp.y;",
        )
        .replace(SINGLE_TAP_BLOCK, DISPERSED_TAP_BLOCK);
    format!("{patched}\n{DISPERSION_HELPERS_WGSL}")
}

#[cfg(test)]
mod tests {
    use super::super::wgsl::build_mesh_wgsl_mode_with;
    use crate::light_clusters::MeshShaderCaps;

    #[test]
    fn dispersion_patches_both_f32_and_f16_full_physical_shaders() {
        for shader_f16 in [false, true] {
            let caps = MeshShaderCaps {
                shader_f16,
                subgroups: false,
            };
            let src = build_mesh_wgsl_mode_with(false, false, false, caps);
            assert!(
                src.contains("unpack_transmission_dispersion(in.physical_params.z)"),
                "shader_f16={shader_f16} missing dispersion unpack"
            );
            assert!(
                src.contains("sample_dispersed_transmission("),
                "shader_f16={shader_f16} missing 3-tap dispersion call"
            );
            assert!(
                src.contains("let half_spread = (ior_base - 1.0) * 0.025 * dispersion;"),
                "shader_f16={shader_f16} missing KHR_materials_dispersion formula"
            );
        }
    }
}
