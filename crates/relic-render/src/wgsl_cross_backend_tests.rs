//! Zero-GPU multi-backend WGSL compilation guardrail.
//!
//! Parses and validates Relic's core and feature-gated WGSL shaders through `rune-wgsl` and
//! translates every one of them through **all three native GPU backends**:
//! - Apple Metal (**MSL** — `rune_wgsl::msl::emit_msl`),
//! - Vulkan / Linux / Android (**SPIR-V** — `rune_wgsl::spv::emit_spv`), and
//! - Windows DirectX 12 (**HLSL** — `rune_wgsl::hlsl::emit_hlsl`).
//!
//! Runs purely on the CPU in milliseconds with zero GPU adapter required, catching cross-backend
//! shader or compiler regressions locally before pushing to CI.

use crate::light_clusters::MeshShaderCaps;

fn check_wgsl_all_backends(label: &str, raw_src: &str) {
    let woven = crate::shader_module::weave(raw_src, false);
    let validated =
        rune_wgsl::parse_and_validate_with_caps(&woven, rune_wgsl::WgslCapabilities::empty())
            .unwrap_or_else(|e| panic!("[{label}] WGSL validation failed: {e}"));
    let shader_f16 = validated.enables_f16();

    rune_wgsl::msl::emit_msl(&validated, &rune_wgsl::msl::MslOptions::default())
        .unwrap_or_else(|e| panic!("[{label}] MSL emit failed: {e}"));

    rune_wgsl::spv::emit_spv(
        &validated,
        &rune_wgsl::spv::SpvOptions {
            shader_f16,
            ..Default::default()
        },
    )
    .unwrap_or_else(|e| panic!("[{label}] SPIR-V emit failed: {e}"));

    rune_wgsl::hlsl::emit_hlsl(&validated, &rune_wgsl::hlsl::HlslOptions::default())
        .unwrap_or_else(|e| panic!("[{label}] HLSL emit failed: {e}"));
}

#[test]
fn core_pbr_and_depth_shaders_compile_to_msl_spv_and_hlsl() {
    let f32_caps = MeshShaderCaps::default();
    let f16_caps = MeshShaderCaps {
        shader_f16: true,
        ..MeshShaderCaps::default()
    };

    // Standard full PBR variants (f32 + f16, solid / cutout / surface_detail).
    check_wgsl_all_backends(
        "mesh/full_solid_f32",
        &crate::mesh::wgsl::build_mesh_wgsl_mode_with(true, false, false, f32_caps),
    );
    check_wgsl_all_backends(
        "mesh/full_cutout_f32",
        &crate::mesh::wgsl::build_mesh_wgsl_mode_with(false, false, false, f32_caps),
    );
    check_wgsl_all_backends(
        "mesh/full_detail_f32",
        &crate::mesh::wgsl::build_mesh_wgsl_mode_with(true, false, true, f32_caps),
    );
    check_wgsl_all_backends(
        "mesh/full_solid_f16",
        &crate::mesh::wgsl::build_mesh_wgsl_mode_with(true, false, false, f16_caps),
    );
    check_wgsl_all_backends(
        "mesh/full_detail_f16",
        &crate::mesh::wgsl::build_mesh_wgsl_mode_with(true, false, true, f16_caps),
    );

    // Coated PBR variants (f32 + f16).
    check_wgsl_all_backends(
        "mesh/coated_solid_f32",
        &crate::mesh::lean_wgsl::coated::build_coated_surface_mesh_wgsl_with(
            true, false, false, f32_caps,
        ),
    );
    check_wgsl_all_backends(
        "mesh/coated_detail_f32",
        &crate::mesh::lean_wgsl::coated::build_coated_surface_mesh_wgsl_with(
            true, false, true, f32_caps,
        ),
    );
    check_wgsl_all_backends(
        "mesh/coated_detail_f16",
        &crate::mesh::lean_wgsl::coated::build_coated_surface_mesh_wgsl_with(
            true, false, true, f16_caps,
        ),
    );

    // Lean PBR variants (untextured, textured, translucent, transmissive).
    check_wgsl_all_backends(
        "mesh/lean_untextured_f32",
        &crate::mesh::lean_wgsl::build_lean_untextured_mesh_wgsl_with(true, f32_caps),
    );
    check_wgsl_all_backends(
        "mesh/lean_textured_f16",
        &crate::mesh::lean_wgsl::build_lean_textured_mesh_wgsl_with(true, false, f16_caps),
    );
    check_wgsl_all_backends(
        "mesh/lean_translucent_f32",
        &crate::mesh::lean_wgsl::translucent::build_lean_translucent_mesh_wgsl_with(
            false, false, f32_caps,
        ),
    );
    check_wgsl_all_backends(
        "mesh/lean_transmissive_f32",
        &crate::mesh::lean_wgsl::transmissive::build_lean_transmissive_mesh_wgsl_with(
            true, false, f32_caps,
        ),
    );

    // Unlit + depth prepass.
    check_wgsl_all_backends(
        "mesh/unlit_solid",
        &crate::mesh::lean_wgsl::unlit::build_unlit_mesh_wgsl(true, false),
    );
    check_wgsl_all_backends(
        "mesh/depth_prepass",
        crate::mesh::depth_wgsl::DEPTH_PREPASS_WGSL,
    );
}

#[test]
fn ibl_skybox_and_auxiliary_shaders_compile_to_msl_spv_and_hlsl() {
    for (label, src) in crate::ibl::cross_backend_wgsl_sources() {
        check_wgsl_all_backends(label, &src);
    }
    for (label, src) in crate::post::ssr_surface_wgsl_sources() {
        check_wgsl_all_backends(label, &src);
    }

    #[cfg(feature = "virtual-shadows")]
    {
        check_wgsl_all_backends(
            "vsm/demand_mark_1x",
            &crate::virtual_shadows::wgsl::build_demand_mark_wgsl(false),
        );
        check_wgsl_all_backends(
            "vsm/demand_mark_msaa",
            &crate::virtual_shadows::wgsl::build_demand_mark_wgsl(true),
        );
    }

    #[cfg(feature = "volumetric-fog")]
    for (label, src) in crate::post::froxel_fog_wgsl_sources() {
        check_wgsl_all_backends(label, &src);
    }

    #[cfg(feature = "water")]
    for (label, src) in crate::caustics::cross_backend_wgsl_sources() {
        check_wgsl_all_backends(label, &src);
    }

    for (label, src) in crate::wboit::cross_backend_wgsl_sources() {
        check_wgsl_all_backends(label, &src);
    }

    for (label, src) in crate::impostor::cross_backend_wgsl_sources() {
        check_wgsl_all_backends(label, &src);
    }
}

#[cfg(feature = "meshlets")]
#[test]
fn meshlet_shaders_compile_to_msl_spv_and_hlsl() {
    for (label, src) in crate::meshlet::cross_backend_wgsl_sources() {
        check_wgsl_all_backends(label, &src);
    }
}

#[cfg(feature = "dynamic-gi")]
#[test]
fn dynamic_gi_shaders_compile_to_msl_spv_and_hlsl() {
    for (label, src) in crate::dynamic_gi::cross_backend_wgsl_sources() {
        check_wgsl_all_backends(label, &src);
    }
}

#[cfg(feature = "compute")]
#[test]
fn compute_shaders_compile_to_msl_spv_and_hlsl() {
    for (label, src) in crate::compute::cross_backend_wgsl_sources() {
        check_wgsl_all_backends(label, &src);
    }
}

#[cfg(feature = "splats")]
#[test]
fn splat_shaders_compile_to_msl_spv_and_hlsl() {
    for (label, src) in crate::splat::cross_backend_wgsl_sources() {
        check_wgsl_all_backends(label, &src);
    }
}

#[test]
fn vfx_shaders_compile_to_msl_spv_and_hlsl() {
    for (label, src) in crate::vfx::cross_backend_wgsl_sources() {
        check_wgsl_all_backends(label, src);
    }
}
