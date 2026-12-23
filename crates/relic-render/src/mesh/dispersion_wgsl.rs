//! Opt-in spectral glass dispersion (`KHR_materials_dispersion`) WGSL helpers and shader
//! patching for [`InstancedMeshPass`](super::InstancedMeshPass).
//!
//! Compiled only when `--features pbr-dispersion` is enabled so default / slim `wasm32` builds
//! pay zero shader or code-size overhead.

/// WGSL helpers unpacking `(transmission, dispersion)` from `physical_params.z` and performing
/// physically-based 3-tap RGB chromatic refraction (`KHR_materials_dispersion`:
/// `half_spread = (ior - 1.0) * 0.025 * dispersion`) with a single-tap fast path when
/// `dispersion <= 1e-4`.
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
    // Mirrored past the edge of the picture, as in the single tap.
    let past_uv = abs(vec2<f32>(refr_ndc.x * 0.5 + 0.5, 0.5 - refr_ndc.y * 0.5));
    return clamp(
        vec2<f32>(1.0) - abs(vec2<f32>(1.0) - past_uv),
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
//@hook:    if color_hook_data.eye.w != 0.0 {
//@hook:        // Each tap counts by what the hook makes of its channel, so that the fringes take the
//@hook:        // hue that everything else has here.
//@hook:        let at = _relic_hook_at(world_pos);
//@hook:        let fr = _relic_hook_filter(vec3<f32>(1.0, 0.0, 0.0), at);
//@hook:        let fg = _relic_hook_filter(vec3<f32>(0.0, 1.0, 0.0), at);
//@hook:        let fb = _relic_hook_filter(vec3<f32>(0.0, 0.0, 1.0), at);
//@hook:        let seen = textureSampleLevel(transmission_grab, ibl_sampler, uv_r, grab_mip).rgb * fr
//@hook:            + textureSampleLevel(transmission_grab, ibl_sampler, uv_g, grab_mip).rgb * fg
//@hook:            + textureSampleLevel(transmission_grab, ibl_sampler, uv_b, grab_mip).rgb * fb;
//@hook:        return max(seen / max(fr + fg + fb, vec3<f32>(1e-4)), vec3<f32>(0.0));
//@hook:    }
    let r = textureSampleLevel(transmission_grab, ibl_sampler, uv_r, grab_mip).r;
    let g = textureSampleLevel(transmission_grab, ibl_sampler, uv_g, grab_mip).g;
    let b = textureSampleLevel(transmission_grab, ibl_sampler, uv_b, grab_mip).b;
    return max(vec3<f32>(r, g, b), vec3<f32>(0.0));
}
"#;

const SINGLE_TAP_BLOCK: &str = r#"            let eta = 1.0 / max(ior, 1.0);
            let raw_refr = refract(-v, n, eta);
            let refr_dir = select(-v, normalize(raw_refr), dot(raw_refr, raw_refr) > 1e-6);
            let exit_pos = in.world_pos + refr_dir * thickness;
            let refr_clip = u.view_proj * vec4<f32>(exit_pos, 1.0);
            let refr_ndc = refr_clip.xy / max(refr_clip.w, 1e-5);
            // What lies past the edge of the picture was never drawn: the picture is mirrored there, for a clamp would
            // draw its last row out into streaks.
            let past_uv = abs(vec2<f32>(refr_ndc.x * 0.5 + 0.5, 0.5 - refr_ndc.y * 0.5));
            let refracted_uv = clamp(
                vec2<f32>(1.0) - abs(vec2<f32>(1.0) - past_uv),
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
                src.contains("let grab_rgb = sample_dispersed_transmission("),
                "shader_f16={shader_f16} missing 3-tap dispersion call"
            );
            assert!(
                src.contains("let half_spread = (ior_base - 1.0) * 0.025 * dispersion;"),
                "shader_f16={shader_f16} missing KHR_materials_dispersion formula"
            );
        }
    }
}
