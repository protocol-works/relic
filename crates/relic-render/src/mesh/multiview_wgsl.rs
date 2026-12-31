//! Single-pass stereoscopic (`VK_KHR_multiview`) WGSL transformation for the lit and unlit
//! instanced mesh shaders.
//!
//! Converts any monocular mesh WGSL module (`Unlit`, `LeanUntextured`, `LeanTextured`,
//! `LeanTranslucent`, `CoatedSurface`, `FullPhysical`) into its `multiview_mask = 0b11` variant:
//! - Adds `@builtin(view_index) view_index: u32` to `vs_main`.
//! - Selects `u.view_proj` (layer `0`) vs `u.view_proj_right` (layer `1`) for `out.clip_pos`.
//! - Forwards `@location(13) @interpolate(flat) view_index: u32` to `fs_main`.
//! - Selects `u.camera_pos.xyz` vs `u.camera_pos_right.xyz` inside `fs_main`.

/// Transforms a monocular instanced-mesh WGSL module into a `VK_KHR_multiview` stereo module.
pub(crate) fn patch_mesh_wgsl_for_multiview(src: &str) -> String {
    let patched = src
        .replacen(
            "struct VertOut {",
            "var<private> _mesh_view_index: u32 = 0u;\n\nstruct VertOut {",
            1,
        )
        .replacen(
            "@invariant @builtin(position) clip_pos: vec4<f32>,",
            "@invariant @builtin(position) clip_pos: vec4<f32>,\n    @location(13) @interpolate(flat) view_index: u32,",
            1,
        )
        .replacen(
            "fn vs_main(v: VertIn) -> VertOut",
            "fn vs_main(v: VertIn, @builtin(view_index) view_index: u32) -> VertOut",
            1,
        )
        .replacen(
            "out.clip_pos = u.view_proj * vec4<f32>(world_pos, 1.0);",
            "if (view_index == 0u) {\n        out.clip_pos = u.view_proj * vec4<f32>(world_pos, 1.0);\n    } else {\n        out.clip_pos = u.view_proj_right * vec4<f32>(world_pos, 1.0);\n    }\n    out.view_index = view_index;",
            1,
        );
    if let Some(frag_idx) = patched.find("@fragment") {
        let (head, tail) = patched.split_at(frag_idx);
        let tail_with_init = if let Some(brace) = tail.find('{') {
            let (sig, body) = tail.split_at(brace + 1);
            format!("{sig}\n    _mesh_view_index = in.view_index;{body}")
        } else {
            tail.to_owned()
        };
        let tail_patched = tail_with_init
            .replace(
                "u.camera_pos.xyz",
                "select(u.camera_pos.xyz, u.camera_pos_right.xyz, _mesh_view_index != 0u)",
            )
            // Keep `light_cluster_mask` depth addressed along `left_camera` (`u.camera_pos.xyz`)
            // across all mesh profiles so `LightClusterGrid::bin_stereo` matches every shader.
            .replace(
                "let depth = dot(world_pos - select(u.camera_pos.xyz, u.camera_pos_right.xyz, _mesh_view_index != 0u), u.camera_forward.xyz);",
                "let depth = dot(world_pos - u.camera_pos.xyz, u.camera_forward.xyz);",
            );
        format!("{head}{tail_patched}")
    } else {
        patched
    }
}

#[cfg(test)]
mod tests {
    use super::patch_mesh_wgsl_for_multiview;
    use crate::light_clusters::MeshShaderCaps;
    use crate::mesh::hair_eye_wgsl::{
        build_cornea_eye_mesh_wgsl_with, build_marschner_hair_mesh_wgsl_with,
    };
    use crate::mesh::lean_wgsl::{
        build_lean_textured_mesh_wgsl_with, build_lean_untextured_mesh_wgsl_with,
        coated::build_coated_surface_mesh_wgsl_with,
        translucent::build_lean_translucent_mesh_wgsl_with, unlit::build_unlit_mesh_wgsl,
    };
    use crate::mesh::wgsl::build_mesh_wgsl_mode_with;

    #[test]
    fn multiview_patch_transforms_every_mesh_shading_profile() {
        for caps in [
            MeshShaderCaps::default(),
            MeshShaderCaps {
                shader_f16: true,
                subgroups: false,
            },
            MeshShaderCaps {
                shader_f16: true,
                subgroups: true,
            },
        ] {
            let modules = [
                ("unlit", build_unlit_mesh_wgsl(true, false)),
                (
                    "lean_untextured",
                    build_lean_untextured_mesh_wgsl_with(true, caps),
                ),
                (
                    "lean_textured",
                    build_lean_textured_mesh_wgsl_with(true, false, caps),
                ),
                (
                    "lean_translucent",
                    build_lean_translucent_mesh_wgsl_with(false, false, caps),
                ),
                (
                    "coated",
                    build_coated_surface_mesh_wgsl_with(true, false, true, caps),
                ),
                (
                    "marschner_hair",
                    build_marschner_hair_mesh_wgsl_with(true, false, true, caps),
                ),
                (
                    "cornea_eye",
                    build_cornea_eye_mesh_wgsl_with(true, false, true, caps),
                ),
                (
                    "full_physical",
                    build_mesh_wgsl_mode_with(true, false, true, caps),
                ),
            ];
            for (name, src) in modules {
                let mv = patch_mesh_wgsl_for_multiview(&src);
                assert!(
                    mv.contains("@builtin(view_index) view_index: u32"),
                    "{name}: missing @builtin(view_index)"
                );
                assert!(
                    mv.contains("@location(13) @interpolate(flat) view_index: u32"),
                    "{name}: missing VertOut view_index"
                );
                assert!(
                    mv.contains("u.view_proj_right"),
                    "{name}: missing u.view_proj_right"
                );
                if name != "unlit" {
                    assert!(
                        mv.contains("u.camera_pos_right.xyz"),
                        "{name}: missing u.camera_pos_right.xyz in fragment stage"
                    );
                }
                let mut wgsl_caps = rune_wgsl::WgslCapabilities::MULTIVIEW;
                if caps.subgroups {
                    wgsl_caps = wgsl_caps | rune_wgsl::WgslCapabilities::SUBGROUPS;
                }
                rune_wgsl::parse_and_validate_with_caps(&mv, wgsl_caps).unwrap_or_else(|e| {
                    panic!("{name} (caps={caps:?}): failed to validate multiview WGSL: {e}")
                });
            }
        }
    }
}
