//! WGSL packing header, fullscreen resolve shader, and `@fragment` MRT patcher for McGuire &
//! Bavoil (2013) Weighted Blended Order-Independent Transparency.

use crate::mesh::MeshShadingProfile;

/// WGSL struct and McGuire & Bavoil (2013) depth-weighted packing function injected ahead of
/// `@fragment` by [`patch_wgsl_for_wboit`].
pub(crate) const WBOIT_PACK_HEADER_WGSL: &str = r#"
struct WboitOut {
    @location(0) accum: vec4<f32>,
    @location(1) reveal: f32,
};

fn _wboit_pack(rgba: vec4<f32>, view_z: f32) -> WboitOut {
    let a = clamp(rgba.a, 0.0, 1.0);
    let z = max(view_z, 1e-4);
    let z_5 = z * 0.2;
    let z_200 = z * 0.005;
    let z_200_2 = z_200 * z_200;
    let z_200_6 = z_200_2 * z_200_2 * z_200_2;
    let w = clamp(a * (10.0 / (1e-5 + z_5 * z_5 + z_200_6)), 1e-2, 3e3);
    let aw = a * w;
    let max_c = 32768.0 / max(aw, 1.0);
    let safe_rgb = clamp(rgba.rgb, vec3<f32>(0.0), vec3<f32>(max_c));
    var out: WboitOut;
    out.accum = vec4<f32>(safe_rgb * aw, aw);
    out.reveal = a;
    return out;
}
"#;

/// Fullscreen WBOIT composite shader blending `(accum.rgb / accum.a) * (1 - reveal)` over the
/// destination color target with `PREMULTIPLIED_ALPHA_BLENDING`.
pub(crate) const WBOIT_RESOLVE_WGSL: &str = r#"
@group(0) @binding(0) var accum_tex: texture_2d<f32>;
@group(0) @binding(1) var reveal_tex: texture_2d<f32>;

@vertex
fn vs_resolve(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let uv = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
}

@fragment
fn fs_resolve(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let dims = textureDimensions(accum_tex);
    let px = min(vec2<u32>(pos.xy), dims - vec2<u32>(1u));
    let accum = textureLoad(accum_tex, px, 0);
    let reveal = clamp(textureLoad(reveal_tex, px, 0).r, 0.0, 1.0);
    let coverage = 1.0 - reveal;
    if (coverage < 1e-4 || accum.a <= 1e-6) {
        discard;
    }
    let avg_color = accum.rgb / max(accum.a, 1e-5);
    return vec4<f32>(avg_color * coverage, coverage);
}
"#;

/// Rewrites a woven single-target `@fragment fn fs_main(...) -> @location(0) vec4<f32>` WGSL
/// module (whose `in.world_pos` and `u.camera_pos.xyz` are in scope) into a two-target WBOIT MRT
/// module returning `WboitOut`.
pub(crate) fn patch_wgsl_for_wboit(src: &str) -> String {
    let Some(frag_idx) = src.find("@fragment") else {
        return src.to_owned();
    };
    let (before_frag, from_frag) = src.split_at(frag_idx);
    let sig_replaced = from_frag.replacen("-> @location(0) vec4<f32>", "-> WboitOut", 1);
    let Some(open_brace) = sig_replaced.find('{') else {
        return src.to_owned();
    };
    let (sig_head, after_open) = sig_replaced.split_at(open_brace + 1);

    // Locate the matching closing `}` of `fs_main` so trailing helper functions are untouched.
    let mut depth = 1_i32;
    let mut close_offset = None;
    for (idx, ch) in after_open.char_indices() {
        match ch {
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    close_offset = Some(idx);
                    break;
                }
            }
            _ => {}
        }
    }
    let Some(end_idx) = close_offset else {
        return src.to_owned();
    };
    let (fs_body, after_fs) = after_open.split_at(end_idx);
    let patched_body = rewrite_vec4_returns(fs_body);
    format!("{before_frag}{WBOIT_PACK_HEADER_WGSL}\n{sig_head}{patched_body}{after_fs}")
}

fn rewrite_vec4_returns(body: &str) -> String {
    const NEEDLE: &str = "return vec4<f32>(";
    let mut out = String::with_capacity(body.len() + 256);
    let mut rest = body;
    while let Some(pos) = rest.find(NEEDLE) {
        out.push_str(&rest[..pos]);
        let after_paren = &rest[pos + NEEDLE.len()..];
        let mut p_depth = 1_i32;
        let mut close_paren = None;
        for (idx, ch) in after_paren.char_indices() {
            match ch {
                '(' => p_depth += 1,
                ')' => {
                    p_depth -= 1;
                    if p_depth == 0 {
                        close_paren = Some(idx);
                        break;
                    }
                }
                _ => {}
            }
        }
        let Some(end_p) = close_paren else {
            out.push_str(&rest[pos..]);
            return out;
        };
        let args = &after_paren[..end_p];
        let tail = &after_paren[end_p + 1..];
        let semi = tail.find(';').unwrap_or(0);
        out.push_str("{ let _wboit_rgba = vec4<f32>(");
        out.push_str(args);
        out.push_str(
            "); if (_wboit_rgba.a < 1e-4) { discard; } return _wboit_pack(_wboit_rgba, distance(in.world_pos, u.camera_pos.xyz)); }",
        );
        rest = &tail[(semi + 1).min(tail.len())..];
    }
    out.push_str(rest);
    out
}

pub(super) fn build_raw_mesh_wgsl(
    profile: MeshShadingProfile,
    detail: bool,
    caps: crate::light_clusters::MeshShaderCaps,
) -> String {
    match profile {
        MeshShadingProfile::FullPhysical => {
            crate::mesh::wgsl::build_mesh_wgsl_mode_with(false, false, detail, caps)
        }
        MeshShadingProfile::MarschnerHair => {
            crate::mesh::hair_eye_wgsl::build_marschner_hair_mesh_wgsl_with(
                false, false, detail, caps,
            )
        }
        MeshShadingProfile::CorneaEye => {
            crate::mesh::hair_eye_wgsl::build_cornea_eye_mesh_wgsl_with(false, false, detail, caps)
        }
        MeshShadingProfile::CoatedSurface => {
            crate::mesh::lean_wgsl::coated::build_coated_surface_mesh_wgsl_with(
                false, false, detail, caps,
            )
        }
        MeshShadingProfile::LeanTextured => {
            crate::mesh::lean_wgsl::build_lean_textured_mesh_wgsl_with(false, false, caps)
        }
        MeshShadingProfile::LeanTranslucent => {
            crate::mesh::lean_wgsl::translucent::build_lean_translucent_mesh_wgsl_with(
                false, false, caps,
            )
        }
        MeshShadingProfile::LeanTransmissive => {
            crate::mesh::lean_wgsl::transmissive::build_lean_transmissive_mesh_wgsl_with(
                false, false, caps,
            )
        }
        MeshShadingProfile::LeanUntextured => {
            crate::mesh::lean_wgsl::build_lean_untextured_mesh_wgsl_with(false, caps)
        }
        MeshShadingProfile::Unlit => {
            crate::mesh::lean_wgsl::unlit::build_unlit_mesh_wgsl(false, false)
        }
    }
}

/// Returns every WBOIT WGSL shader module (`(label, wgsl)`) for cross-backend MSL/SPIR-V/HLSL
/// validation.
pub fn cross_backend_wgsl_sources() -> Vec<(&'static str, String)> {
    let f32_caps = crate::light_clusters::MeshShaderCaps::default();
    let f16_caps = crate::light_clusters::MeshShaderCaps {
        shader_f16: true,
        ..f32_caps
    };
    let patch = |raw: &str| {
        let woven = crate::shader_module::weave(raw, false);
        patch_wgsl_for_wboit(&woven)
    };
    vec![
        ("wboit/resolve", WBOIT_RESOLVE_WGSL.to_owned()),
        (
            "wboit/mesh_full_f32",
            patch(&build_raw_mesh_wgsl(
                MeshShadingProfile::FullPhysical,
                false,
                f32_caps,
            )),
        ),
        (
            "wboit/mesh_full_detail_f16",
            patch(&build_raw_mesh_wgsl(
                MeshShadingProfile::FullPhysical,
                true,
                f16_caps,
            )),
        ),
        (
            "wboit/mesh_coated_f32",
            patch(&build_raw_mesh_wgsl(
                MeshShadingProfile::CoatedSurface,
                false,
                f32_caps,
            )),
        ),
        (
            "wboit/mesh_marschner_hair_f32",
            patch(&build_raw_mesh_wgsl(
                MeshShadingProfile::MarschnerHair,
                false,
                f32_caps,
            )),
        ),
        (
            "wboit/mesh_cornea_eye_f32",
            patch(&build_raw_mesh_wgsl(
                MeshShadingProfile::CorneaEye,
                false,
                f32_caps,
            )),
        ),
        (
            "wboit/mesh_lean_untextured_f32",
            patch(&build_raw_mesh_wgsl(
                MeshShadingProfile::LeanUntextured,
                false,
                f32_caps,
            )),
        ),
        (
            "wboit/mesh_lean_textured_f16",
            patch(&build_raw_mesh_wgsl(
                MeshShadingProfile::LeanTextured,
                false,
                f16_caps,
            )),
        ),
        (
            "wboit/mesh_lean_translucent_f32",
            patch(&build_raw_mesh_wgsl(
                MeshShadingProfile::LeanTranslucent,
                false,
                f32_caps,
            )),
        ),
        (
            "wboit/mesh_lean_transmissive_f32",
            patch(&build_raw_mesh_wgsl(
                MeshShadingProfile::LeanTransmissive,
                false,
                f32_caps,
            )),
        ),
        (
            "wboit/mesh_unlit",
            patch(&build_raw_mesh_wgsl(
                MeshShadingProfile::Unlit,
                false,
                f32_caps,
            )),
        ),
        (
            "wboit/sprite",
            patch(&crate::sprite::sprite_wboit_raw_wgsl(false)),
        ),
        (
            "wboit/sprite_probe",
            patch(&crate::sprite::sprite_wboit_raw_wgsl(true)),
        ),
    ]
}
