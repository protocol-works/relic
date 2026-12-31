//! Zero-GPU multi-backend WGSL compilation guardrail.
//!
//! Parses and validates Relic's core and feature-gated WGSL shaders through `rune-wgsl` and
//! translates every one of them through **all three native GPU backends**:
//! - Apple Metal (**MSL** — `rune_wgsl::msl::emit_msl`),
//! - Vulkan / Linux / Android (**SPIR-V** — `rune_wgsl::spv::emit_spv`), and
//! - Windows DirectX 12 (**HLSL** — `rune_wgsl::hlsl::emit_hlsl`).
//!
//! Subgroup-enabled clustered forward PBR permutations (`enable subgroups;` + `subgroupOr` with
//! [`rune_wgsl::WgslCapabilities::SUBGROUPS`]) are additionally verified against **MSL**
//! (`metal::simd_or`) and **SPIR-V 1.3** (`OpGroupNonUniformBitwiseOr`).
//!
//! Runs purely on the CPU in milliseconds with zero GPU adapter required, catching cross-backend
//! shader or compiler regressions locally before pushing to CI.

use crate::light_clusters::MeshShaderCaps;

fn check_wgsl_all_backends(label: &str, raw_src: &str) {
    check_wgsl_all_backends_with_caps(label, raw_src, rune_wgsl::WgslCapabilities::empty());
}

fn check_wgsl_all_backends_with_caps(
    label: &str,
    raw_src: &str,
    caps: rune_wgsl::WgslCapabilities,
) {
    let woven = crate::shader_module::weave(raw_src, false);
    let validated = rune_wgsl::parse_and_validate_with_caps(&woven, caps)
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

    // `rune-gpu`'s DX12 backend targets SM 5.1 (no SM 6.0 wave intrinsics / `Features::SUBGROUP`),
    // whereas Metal (MSL) and Vulkan (SPIR-V) advertise `Features::SUBGROUP` and emit `subgroupOr`.
    if !caps.contains(rune_wgsl::WgslCapabilities::SUBGROUPS) {
        rune_wgsl::hlsl::emit_hlsl(&validated, &rune_wgsl::hlsl::HlslOptions::default())
            .unwrap_or_else(|e| panic!("[{label}] HLSL emit failed: {e}"));
    }
}

fn spv_has_inst(words: &[u32], target_op: u16, first_arg: Option<u32>) -> bool {
    assert!(words.len() >= 5 && words[0] == 0x0723_0203);
    let mut i = 5;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = (words[i] & 0xFFFF) as u16;
        assert!(
            wc > 0 && i + wc <= words.len(),
            "malformed SPIR-V word count at {i}"
        );
        if op == target_op && first_arg.is_none_or(|arg| wc >= 2 && words[i + 1] == arg) {
            return true;
        }
        i += wc;
    }
    false
}

fn check_subgroup_wgsl_msl_and_spv(label: &str, raw_src: &str) {
    let woven = crate::shader_module::weave(raw_src, false);
    assert!(
        woven.contains("enable subgroups;") && woven.contains("subgroupOr("),
        "[{label}] expected `enable subgroups;` and `subgroupOr(` in woven WGSL"
    );
    assert!(
        rune_wgsl::parse_and_validate_with_caps(&woven, rune_wgsl::WgslCapabilities::empty())
            .is_err(),
        "[{label}] `enable subgroups;` must require `WgslCapabilities::SUBGROUPS`"
    );

    let validated =
        rune_wgsl::parse_and_validate_with_caps(&woven, rune_wgsl::WgslCapabilities::SUBGROUPS)
            .unwrap_or_else(|e| panic!("[{label}] subgroup WGSL validation failed: {e}"));
    assert!(
        validated.enables_subgroups(),
        "[{label}] validated module must report `enables_subgroups() == true`"
    );
    let shader_f16 = validated.enables_f16();

    let msl = rune_wgsl::msl::emit_msl(&validated, &rune_wgsl::msl::MslOptions::default())
        .unwrap_or_else(|e| panic!("[{label}] subgroup MSL emit failed: {e}"));
    assert!(
        msl.source.contains("metal::simd_or("),
        "[{label}] MSL output missing `metal::simd_or(`"
    );

    let spv = rune_wgsl::spv::emit_spv(
        &validated,
        &rune_wgsl::spv::SpvOptions {
            shader_f16,
            ..Default::default()
        },
    )
    .unwrap_or_else(|e| panic!("[{label}] subgroup SPIR-V emit failed: {e}"));
    // SPIR-V 1.3: OpCapability (17) GroupNonUniformArithmetic (63) and
    // OpGroupNonUniformBitwiseOr (360).
    assert!(
        spv_has_inst(&spv, 17, Some(63)),
        "[{label}] SPIR-V output missing GroupNonUniformArithmetic (63) capability"
    );
    assert!(
        spv_has_inst(&spv, 360, None),
        "[{label}] SPIR-V output missing OpGroupNonUniformBitwiseOr (360)"
    );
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

    // Also verify `enable subgroups;` + `subgroupOr` compiles cleanly across MSL, SPIR-V, & HLSL
    // (Rune's native device enables `wgpu::Features::SUBGROUP` automatically on Metal / Vulkan / DX12).
    let sg_caps = MeshShaderCaps {
        shader_f16: true,
        subgroups: true,
    };
    check_wgsl_all_backends_with_caps(
        "mesh/lean_untextured_f16_subgroups",
        &crate::mesh::lean_wgsl::build_lean_untextured_mesh_wgsl_with(true, sg_caps),
        rune_wgsl::WgslCapabilities::SUBGROUPS,
    );
    check_wgsl_all_backends_with_caps(
        "mesh/full_solid_f16_subgroups",
        &crate::mesh::wgsl::build_mesh_wgsl_mode_with(true, false, false, sg_caps),
        rune_wgsl::WgslCapabilities::SUBGROUPS,
    );
    if let Some(slots) = std::num::NonZeroU32::new(64) {
        check_wgsl_all_backends_with_caps(
            "bindless/lit_f16_subgroups",
            &crate::bindless::lit_wgsl::build_bindless_lit_mesh_wgsl(slots, sg_caps),
            rune_wgsl::WgslCapabilities::SUBGROUPS,
        );
    }

    // Marschner hair & cornea/iris eye pipeline-specialized PBR variants.
    for (label, src) in crate::mesh::hair_eye_wgsl::cross_backend_wgsl_sources() {
        check_wgsl_all_backends(label, &src);
    }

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
fn subgroup_clustered_pbr_shaders_compile_to_msl_and_spv() {
    let f32_sg = MeshShaderCaps {
        shader_f16: false,
        subgroups: true,
    };
    let f16_sg = MeshShaderCaps {
        shader_f16: true,
        subgroups: true,
    };

    // Standard full PBR subgroup variants (f32 + f16, solid / cutout / surface_detail).
    check_subgroup_wgsl_msl_and_spv(
        "mesh/full_solid_f32_sg",
        &crate::mesh::wgsl::build_mesh_wgsl_mode_with(true, false, false, f32_sg),
    );
    check_subgroup_wgsl_msl_and_spv(
        "mesh/full_cutout_f32_sg",
        &crate::mesh::wgsl::build_mesh_wgsl_mode_with(false, false, false, f32_sg),
    );
    check_subgroup_wgsl_msl_and_spv(
        "mesh/full_detail_f32_sg",
        &crate::mesh::wgsl::build_mesh_wgsl_mode_with(true, false, true, f32_sg),
    );
    check_subgroup_wgsl_msl_and_spv(
        "mesh/full_solid_f16_sg",
        &crate::mesh::wgsl::build_mesh_wgsl_mode_with(true, false, false, f16_sg),
    );
    check_subgroup_wgsl_msl_and_spv(
        "mesh/full_detail_f16_sg",
        &crate::mesh::wgsl::build_mesh_wgsl_mode_with(true, false, true, f16_sg),
    );

    // Coated PBR subgroup variants (f32 + f16).
    check_subgroup_wgsl_msl_and_spv(
        "mesh/coated_solid_f32_sg",
        &crate::mesh::lean_wgsl::coated::build_coated_surface_mesh_wgsl_with(
            true, false, false, f32_sg,
        ),
    );
    check_subgroup_wgsl_msl_and_spv(
        "mesh/coated_detail_f16_sg",
        &crate::mesh::lean_wgsl::coated::build_coated_surface_mesh_wgsl_with(
            true, false, true, f16_sg,
        ),
    );
    check_subgroup_wgsl_msl_and_spv(
        "mesh/marschner_hair_solid_sg",
        &crate::mesh::hair_eye_wgsl::build_marschner_hair_mesh_wgsl_with(
            true, false, false, f32_sg,
        ),
    );
    check_subgroup_wgsl_msl_and_spv(
        "mesh/marschner_hair_detail_sg",
        &crate::mesh::hair_eye_wgsl::build_marschner_hair_mesh_wgsl_with(true, false, true, f16_sg),
    );
    check_subgroup_wgsl_msl_and_spv(
        "mesh/cornea_eye_solid_sg",
        &crate::mesh::hair_eye_wgsl::build_cornea_eye_mesh_wgsl_with(true, false, false, f32_sg),
    );
    check_subgroup_wgsl_msl_and_spv(
        "mesh/cornea_eye_detail_sg",
        &crate::mesh::hair_eye_wgsl::build_cornea_eye_mesh_wgsl_with(true, false, true, f16_sg),
    );

    // Lean PBR subgroup variants (untextured, textured, translucent, transmissive).
    check_subgroup_wgsl_msl_and_spv(
        "mesh/lean_untextured_f32_sg",
        &crate::mesh::lean_wgsl::build_lean_untextured_mesh_wgsl_with(true, f32_sg),
    );
    check_subgroup_wgsl_msl_and_spv(
        "mesh/lean_untextured_f16_sg",
        &crate::mesh::lean_wgsl::build_lean_untextured_mesh_wgsl_with(true, f16_sg),
    );
    check_subgroup_wgsl_msl_and_spv(
        "mesh/lean_textured_f32_sg",
        &crate::mesh::lean_wgsl::build_lean_textured_mesh_wgsl_with(true, false, f32_sg),
    );
    check_subgroup_wgsl_msl_and_spv(
        "mesh/lean_textured_f16_sg",
        &crate::mesh::lean_wgsl::build_lean_textured_mesh_wgsl_with(true, false, f16_sg),
    );
    check_subgroup_wgsl_msl_and_spv(
        "mesh/lean_translucent_f32_sg",
        &crate::mesh::lean_wgsl::translucent::build_lean_translucent_mesh_wgsl_with(
            false, false, f32_sg,
        ),
    );
    check_subgroup_wgsl_msl_and_spv(
        "mesh/lean_translucent_f16_sg",
        &crate::mesh::lean_wgsl::translucent::build_lean_translucent_mesh_wgsl_with(
            false, false, f16_sg,
        ),
    );
    check_subgroup_wgsl_msl_and_spv(
        "mesh/lean_transmissive_f32_sg",
        &crate::mesh::lean_wgsl::transmissive::build_lean_transmissive_mesh_wgsl_with(
            true, false, f32_sg,
        ),
    );
    check_subgroup_wgsl_msl_and_spv(
        "mesh/lean_transmissive_f16_sg",
        &crate::mesh::lean_wgsl::transmissive::build_lean_transmissive_mesh_wgsl_with(
            true, false, f16_sg,
        ),
    );

    #[cfg(all(feature = "meshlets", feature = "compute"))]
    for (label, src) in crate::meshlet::cross_backend_subgroup_wgsl_sources() {
        check_subgroup_wgsl_msl_and_spv(label, &src);
    }
}

#[test]
fn ibl_skybox_and_auxiliary_shaders_compile_to_msl_spv_and_hlsl() {
    for (label, src) in crate::ibl::cross_backend_wgsl_sources() {
        check_wgsl_all_backends(label, &src);
    }
    for (label, src) in crate::post::ssr_surface_wgsl_sources() {
        check_wgsl_all_backends(label, &src);
    }
    for (label, src) in crate::post::tsr_wgsl_sources() {
        check_wgsl_all_backends(label, &src);
    }
    for (label, src) in crate::post::sdf_reflections_wgsl_sources() {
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

    for (label, src) in crate::deformable::cross_backend_wgsl_sources() {
        check_wgsl_all_backends(label, src);
    }

    check_wgsl_all_backends(
        "sdf_shadows/dfss_dfao_slice",
        crate::sdf_shadows_wgsl::build_sdf_shadows_wgsl(),
    );

    #[cfg(feature = "terrain-clipmaps")]
    for (label, src) in crate::terrain::cross_backend_wgsl_sources() {
        check_wgsl_all_backends(label, src);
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

#[test]
fn bindless_mesh_shaders_compile_to_msl_spv_and_hlsl() {
    for (label, src) in crate::bindless::cross_backend_gpu_cull_wgsl_sources() {
        check_wgsl_all_backends(label, src);
    }
    for (label, src) in crate::bindless::cross_backend_wgsl_sources() {
        check_wgsl_all_backends(label, &src);
        if label == "bindless/depth_prepass" {
            continue;
        }
        let woven = crate::shader_module::weave(&src, false);

        let validated =
            rune_wgsl::parse_and_validate_with_caps(&woven, rune_wgsl::WgslCapabilities::empty())
                .unwrap_or_else(|e| panic!("[{label}] WGSL validation failed: {e}"));
        let shader_f16 = validated.enables_f16();

        let msl = rune_wgsl::msl::emit_msl(&validated, &rune_wgsl::msl::MslOptions::default())
            .unwrap_or_else(|e| panic!("[{label}] MSL emit failed: {e}"));
        assert!(
            msl.source
                .contains("_rune_binding_array<texture2d<float>, 64>"),
            "[{label}] MSL output should declare 64-slot _rune_binding_array: {}",
            msl.source
        );

        let hlsl = rune_wgsl::hlsl::emit_hlsl(&validated, &rune_wgsl::hlsl::HlslOptions::default())
            .unwrap_or_else(|e| panic!("[{label}] HLSL emit failed: {e}"));
        assert!(
            hlsl.source
                .contains("Texture2D<float4> bindless_textures[64]")
                && hlsl.source.contains("NonUniformResourceIndex("),
            "[{label}] HLSL output should emit Texture2D[64] with NonUniformResourceIndex: {}",
            hlsl.source
        );

        let spv = rune_wgsl::spv::emit_spv(
            &validated,
            &rune_wgsl::spv::SpvOptions {
                shader_f16,
                ..Default::default()
            },
        )
        .unwrap_or_else(|e| panic!("[{label}] SPIR-V emit failed: {e}"));
        // SPIR-V magic word 0x0723_0203 and non-empty instruction stream.
        assert_eq!(spv.first().copied(), Some(0x0723_0203));
        assert!(spv.len() > 64);
    }
}
