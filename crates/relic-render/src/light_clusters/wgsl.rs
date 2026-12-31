//! WGSL side of Z-binned clustered light culling, including `8`-column 2D slice-sheet +
//! power-of-two Z-bin lookup (zero runtime integer `/` or `%`), opt-in `subgroupOr` SIMDgroup
//! mask scalarization, `firstTrailingBit` bitmask scanning for both prefix and point-tail light
//! loops, and `enable f16;` mixed-precision point-light loop headers.

/// Adapter-masked shader capabilities (`enable f16;` mixed-precision BRDF and `subgroupOr`
/// clustered light-mask scalarization) selected for a [`wgpu::Device`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct MeshShaderCaps {
    pub shader_f16: bool,
    pub subgroups: bool,
}

/// Emits top-of-module WGSL `enable` directives for `(shader_f16, subgroups)` across native
/// `rune-wgsl` (`wasm_target = false`) and browser WebGPU / Chrome Tint (`wasm_target = true`).
///
/// Both `rune-wgsl` (`WgslCapabilities::SUBGROUPS` / `wgpu::Features::SUBGROUP` on Metal and
/// Vulkan) and browser WebGPU require standard WGSL `enable subgroups;` before calling
/// `subgroupOr`.
#[inline]
pub(crate) const fn wgsl_enable_directives_for_target(
    caps: MeshShaderCaps,
    _wasm_target: bool,
) -> &'static str {
    match (caps.shader_f16, caps.subgroups) {
        (false, false) => "",
        (true, false) => "enable f16;\n",
        (false, true) => "enable subgroups;\n",
        (true, true) => "enable f16;\nenable subgroups;\n",
    }
}

/// Emits top-of-module WGSL `enable` directives for the current compilation target.
#[inline]
pub(crate) const fn wgsl_enable_directives(caps: MeshShaderCaps) -> &'static str {
    wgsl_enable_directives_for_target(caps, cfg!(target_arch = "wasm32"))
}

/// Uniform-control-flow cluster mask load + `subgroupOr` SIMDgroup union placed at the top of
/// `fs_main` (ahead of any alpha-cutout `discard`, LOD dither `discard`, or per-instance branch)
/// when `subgroups` is enabled.
///
/// Calling `subgroupOr` in uniform control flow satisfies strict WGSL / Chrome Tint uniformity
/// analysis while promoting `cluster_mask` into SIMDgroup-uniform scalar registers so all active
/// lanes walk the union point-light bitmask in lockstep with uniform `u.lights[i]` loads.
#[inline]
pub(crate) const fn light_cluster_uniform_init_wgsl(subgroups: bool) -> &'static str {
    if subgroups {
        r#"    let culled_lights = u.light_slices.z >= 0.5;
    var cluster_mask = vec4<u32>(0xffffffffu);
    if (culled_lights) {
        let local_mask = light_cluster_mask(in.clip_pos.xy, in.world_pos);
        cluster_mask = vec4<u32>(
            subgroupOr(local_mask.x),
            subgroupOr(local_mask.y),
            subgroupOr(local_mask.z),
            subgroupOr(local_mask.w),
        );
    }
"#
    } else {
        ""
    }
}

/// Cluster (`8`-column 2D slice sheet) + 1D Z-bin (`256`-per-row) mask lookup shared by every lit
/// forward fragment shader (see [`super`]). The texture binding is [`super::LIGHT_CLUSTER_BINDING`].
pub(crate) const LIGHT_CLUSTER_WGSL: &str = r#"
@group(0) @binding(8) var light_clusters: texture_2d<u32>;

fn light_cluster_mask(frag_xy: vec2<f32>, world_pos: vec3<f32>) -> vec4<u32> {
    let grid = u.light_grid;
    let slices = u.light_slices;
    let depth = dot(world_pos - u.camera_pos.xyz, u.camera_forward.xyz);
    let key = select(depth, log2(max(depth, 1e-6)), slices.w > 0.5);
    let tile = vec2<u32>(clamp(frag_xy * grid.xy, vec2<f32>(0.0), grid.zw));
    let slice_pos = key * slices.x + slices.y;
    let slice = u32(clamp(slice_pos, 0.0, slices.z));
    let tiles_x = u32(grid.z) + 1u;
    let tiles_y = u32(grid.w) + 1u;
    let slice_count = u32(slices.z) + 1u;
    let tile_mask = textureLoad(
        light_clusters,
        vec2<u32>((slice & 7u) * tiles_x + tile.x, (slice >> 3u) * tiles_y + tile.y),
        0,
    );
    let z_max = f32((slice_count << 3u) - 1u);
    let z_bin = u32(clamp(slice_pos * 8.0, 0.0, z_max));
    let z_base_y = ((slice_count + 7u) >> 3u) * tiles_y;
    let z_mask = textureLoad(
        light_clusters,
        vec2<u32>(z_bin & 255u, z_base_y + (z_bin >> 8u)),
        0,
    );
    return tile_mask & z_mask;
}

fn cluster_mask_word(mask: vec4<u32>, word: u32) -> u32 {
    return select(
        select(mask.x, mask.y, word == 1u),
        select(mask.z, mask.w, word == 3u),
        word >= 2u,
    );
}

fn mask_light_word(word: u32, word_idx: u32, start_idx: u32, end_idx: u32) -> u32 {
    let base = word_idx << 5u;
    if (end_idx <= base || start_idx >= base + 32u) {
        return 0u;
    }
    var m = word;
    if (start_idx > base) {
        m = m & (0xffffffffu << (start_idx - base));
    }
    let rem = end_idx - base;
    if (rem < 32u) {
        m = m & ((1u << rem) - 1u);
    }
    return m;
}
"#;

/// WGSL that shades the prefix lights `0..pt_start` (`u.camera_pos.w`) in ascending slot order
/// (scanning only set bits of `cluster_mask` with `firstTrailingBit` when clustered culling is
/// active), covering all directional, spot, shadowed-point, area, and hemisphere lights before
/// non-direct surface/IBL terms are finalized and live registers are released.
#[cfg(feature = "skinned")]
pub(crate) fn light_prefix_loop_wgsl(general_body: &str) -> String {
    light_prefix_loop_wgsl_with(general_body, false)
}

/// [`light_prefix_loop_wgsl`] with optional `subgroups` pre-initialized `cluster_mask` from
/// [`light_cluster_uniform_init_wgsl`].
pub(crate) fn light_prefix_loop_wgsl_with(general_body: &str, subgroups: bool) -> String {
    let init = if subgroups {
        ""
    } else {
        r#"        let culled_lights = u.light_slices.z >= 0.5;
        var cluster_mask = vec4<u32>(0xffffffffu);
        if (culled_lights) {
            cluster_mask = light_cluster_mask(in.clip_pos.xy, in.world_pos);
        }
"#
    };
    format!(
        r"{init}        let light_count = min(u32(u.counts.x), 128u);
        let raw_pt_start = u.camera_pos.w;
        let has_area_lights = raw_pt_start < -0.5;
        let pt_start = min(u32(abs(raw_pt_start) + 0.5), light_count);
        if (pt_start > 0u) {{
            let prefix_words = (pt_start + 31u) >> 5u;
            for (var p_word: u32 = 0u; p_word < prefix_words; p_word = p_word + 1u) {{
                var p_pending = mask_light_word(cluster_mask_word(cluster_mask, p_word), p_word, 0u, pt_start);
                if (p_pending == 0u) {{
                    continue;
                }}
                let p_base = p_word << 5u;
                for (; p_pending != 0u; ) {{
                    let i = p_base + firstTrailingBit(p_pending);
                    p_pending = p_pending & (p_pending - 1u);
{general_body}                }}
            }}
        }}
"
    )
}

/// WGSL that shades the trailing unshadowed point-light slice `pt_start..light_count` for the
/// lean isotropic `StandardMaterial` shader permutations, selecting `f16` BRDF locals when
/// `shader_f16` is enabled.
pub(crate) fn lean_light_point_tail_loop_wgsl_with(plain_body: &str, shader_f16: bool) -> String {
    let plain_loop = build_point_tail_branch(plain_body);
    if shader_f16 {
        format!(
            r"        if (pt_start < light_count) {{
            let tail_mask = vec4<u32>(
                mask_light_word(cluster_mask.x, 0u, pt_start, light_count),
                mask_light_word(cluster_mask.y, 1u, pt_start, light_count),
                mask_light_word(cluster_mask.z, 2u, pt_start, light_count),
                mask_light_word(cluster_mask.w, 3u, pt_start, light_count),
            );
            if ((tail_mask.x | tail_mask.y | tail_mask.z | tail_mask.w) != 0u) {{
                let p_n = surf.n;
                let p_v = surf.v;
                let p_ms = vec3<f16>(1.0h) + surf.f0 * surf.ms_k;
                let p_spec0 = surf.f0 * p_ms;
                let p_spec_d = p_ms - p_spec0;
                let p_diff_k = (vec3<f16>(1.0h) - surf.f0) * surf.albedo_diff;
                let p_alpha = surf.alpha;
                let p_inv_alpha = surf.inv_alpha;
                let p_k = surf.k_direct;
                let p_omk = 1.0h - p_k;
                let p_vis_v = surf.vis_v;
{plain_loop}
            }}
        }}
"
        )
    } else {
        format!(
            r"        if (pt_start < light_count) {{
            let tail_mask = vec4<u32>(
                mask_light_word(cluster_mask.x, 0u, pt_start, light_count),
                mask_light_word(cluster_mask.y, 1u, pt_start, light_count),
                mask_light_word(cluster_mask.z, 2u, pt_start, light_count),
                mask_light_word(cluster_mask.w, 3u, pt_start, light_count),
            );
            if ((tail_mask.x | tail_mask.y | tail_mask.z | tail_mask.w) != 0u) {{
                let p_n = surf.n;
                let p_v = surf.v;
                let p_ndotv = surf.ndotv;
                let p_ms = vec3<f32>(1.0) + surf.f0 * surf.ms_k;
                let p_spec0 = surf.f0 * p_ms;
                let p_spec_d = p_ms - p_spec0;
                let p_diff_k = (vec3<f32>(1.0) - surf.f0) * surf.albedo_diff;
                let p_a2_m1 = surf.a2 - 1.0;
                let p_k = surf.k_direct;
                let p_omk = 1.0 - p_k;
                let p_vis_v = surf.vis_v;
{plain_loop}
            }}
        }}
"
        )
    }
}

fn build_point_tail_branch(body: &str) -> String {
    format!(
        r"                let start_word = pt_start >> 5u;
                let word_limit = (light_count + 31u) >> 5u;
                for (var mask_word: u32 = start_word; mask_word < word_limit; mask_word = mask_word + 1u) {{
                    var pending = cluster_mask_word(tail_mask, mask_word);
                    if (pending == 0u) {{
                        continue;
                    }}
                    let word_base = mask_word << 5u;
                    for (; pending != 0u; ) {{
                        let i = word_base + firstTrailingBit(pending);
                        pending = pending & (pending - 1u);
{body}                    }}
                }}"
    )
}

/// WGSL that shades the trailing unshadowed point-light slice `pt_start..light_count` using a
/// specialized per-light `body` (such as Marschner hair or cornea/iris eye shading).
pub(crate) fn custom_light_point_tail_loop_wgsl(body: &str) -> String {
    let tail_loop = build_point_tail_branch(body);
    format!(
        r"        if (pt_start < light_count) {{
            let tail_mask = vec4<u32>(
                mask_light_word(cluster_mask.x, 0u, pt_start, light_count),
                mask_light_word(cluster_mask.y, 1u, pt_start, light_count),
                mask_light_word(cluster_mask.z, 2u, pt_start, light_count),
                mask_light_word(cluster_mask.w, 3u, pt_start, light_count),
            );
            if ((tail_mask.x | tail_mask.y | tail_mask.z | tail_mask.w) != 0u) {{
{tail_loop}
            }}
        }}
"
    )
}

/// WGSL that shades the trailing unshadowed point-light slice `pt_start..light_count` for
/// [`crate::mesh::MeshShadingProfile::CoatedSurface`] (taking the isotropic `plain_body` fast path
/// when neither clearcoat nor sheen is active on the instance, e.g. `DetailMap` / `Parallax` /
/// `glints` draws, and `coated_body` otherwise).
pub(crate) fn coated_light_point_tail_loop_wgsl(
    plain_body: &str,
    coated_body: &str,
    shader_f16: bool,
) -> String {
    let plain_loop = build_point_tail_branch(plain_body);
    let coated_loop = build_point_tail_branch(coated_body);
    if shader_f16 {
        format!(
            r"        if (pt_start < light_count) {{
            let tail_mask = vec4<u32>(
                mask_light_word(cluster_mask.x, 0u, pt_start, light_count),
                mask_light_word(cluster_mask.y, 1u, pt_start, light_count),
                mask_light_word(cluster_mask.z, 2u, pt_start, light_count),
                mask_light_word(cluster_mask.w, 3u, pt_start, light_count),
            );
            if ((tail_mask.x | tail_mask.y | tail_mask.z | tail_mask.w) != 0u) {{
                let plain_pbr = (surf.sheen_inv_alpha <= 0.0h) && (surf.clearcoat <= 0.0h);
                if (plain_pbr) {{
                    let p_n = surf.n;
                    let p_v = surf.v;
                    let p_ms = vec3<f16>(1.0h) + surf.f0 * surf.ms_k;
                    let p_spec0 = surf.f0 * p_ms;
                    let p_spec_d = p_ms - p_spec0;
                    let p_diff_k = (vec3<f16>(1.0h) - surf.f0) * surf.albedo_diff;
                    let p_alpha = surf.alpha;
                    let p_inv_alpha = surf.inv_alpha;
                    let p_k = surf.k_direct;
                    let p_omk = 1.0h - p_k;
                    let p_vis_v = surf.vis_v;
{plain_loop}
                }} else {{
{coated_loop}
                }}
            }}
        }}
"
        )
    } else {
        format!(
            r"        if (pt_start < light_count) {{
            let tail_mask = vec4<u32>(
                mask_light_word(cluster_mask.x, 0u, pt_start, light_count),
                mask_light_word(cluster_mask.y, 1u, pt_start, light_count),
                mask_light_word(cluster_mask.z, 2u, pt_start, light_count),
                mask_light_word(cluster_mask.w, 3u, pt_start, light_count),
            );
            if ((tail_mask.x | tail_mask.y | tail_mask.z | tail_mask.w) != 0u) {{
                let plain_pbr = (surf.sheen_inv_alpha <= 0.0) && (surf.clearcoat <= 0.0);
                if (plain_pbr) {{
                    let p_n = surf.n;
                    let p_v = surf.v;
                    let p_ndotv = surf.ndotv;
                    let p_ms = vec3<f32>(1.0) + surf.f0 * surf.ms_k;
                    let p_spec0 = surf.f0 * p_ms;
                    let p_spec_d = p_ms - p_spec0;
                    let p_diff_k = (vec3<f32>(1.0) - surf.f0) * surf.albedo_diff;
                    let p_a2_m1 = surf.a2 - 1.0;
                    let p_k = surf.k_direct;
                    let p_omk = 1.0 - p_k;
                    let p_vis_v = surf.vis_v;
{plain_loop}
                }} else {{
{coated_loop}
                }}
            }}
        }}
"
        )
    }
}

/// WGSL that shades the trailing unshadowed point-light slice `pt_start..light_count`, taking an
/// isotropic standard-PBR fast path (`plain_body`, freeing all anisotropic/clearcoat/sheen/
/// translucency registers across the loop) when those per-instance `@interpolate(flat)` lobes are
/// inactive and falling back to `full_body` when any extended physical lobe is active.
#[cfg(feature = "skinned")]
pub(crate) fn light_point_tail_loop_wgsl(plain_body: &str, full_body: &str) -> String {
    light_point_tail_loop_wgsl_with(plain_body, full_body, false)
}

/// [`light_point_tail_loop_wgsl`] with optional `shader_f16` `f16` locals.
pub(crate) fn light_point_tail_loop_wgsl_with(
    plain_body: &str,
    full_body: &str,
    shader_f16: bool,
) -> String {
    let plain_loop = build_point_tail_branch(plain_body);
    let full_loop = build_point_tail_branch(full_body);
    if shader_f16 {
        format!(
            r"        if (pt_start < light_count) {{
            let tail_mask = vec4<u32>(
                mask_light_word(cluster_mask.x, 0u, pt_start, light_count),
                mask_light_word(cluster_mask.y, 1u, pt_start, light_count),
                mask_light_word(cluster_mask.z, 2u, pt_start, light_count),
                mask_light_word(cluster_mask.w, 3u, pt_start, light_count),
            );
            if ((tail_mask.x | tail_mask.y | tail_mask.z | tail_mask.w) != 0u) {{
                let plain_pbr = (!transl_on)
                    && (surf.aniso_strength <= 0.0h)
                    && (surf.sheen_inv_alpha <= 0.0h)
                    && (surf.clearcoat <= 0.0h)
                    && (surf.irid_factor <= 0.0h);
                if (plain_pbr) {{
                    let p_n = surf.n;
                    let p_v = surf.v;
                    let p_ms = vec3<f16>(1.0h) + surf.f0 * surf.ms_k;
                    let p_spec0 = surf.f0 * p_ms;
                    let p_spec_d = p_ms - p_spec0;
                    let p_diff_k = (vec3<f16>(1.0h) - surf.f0) * surf.albedo_diff;
                    let p_alpha = surf.aniso_ab;
                    let p_inv_alpha = 1.0h / surf.aniso_ab;
                    let p_k = surf.k_direct;
                    let p_omk = 1.0h - p_k;
                    let p_vis_v = surf.vis_v;
{plain_loop}
                }} else {{
{full_loop}
                }}
            }}
        }}
"
        )
    } else {
        format!(
            r"        if (pt_start < light_count) {{
            let tail_mask = vec4<u32>(
                mask_light_word(cluster_mask.x, 0u, pt_start, light_count),
                mask_light_word(cluster_mask.y, 1u, pt_start, light_count),
                mask_light_word(cluster_mask.z, 2u, pt_start, light_count),
                mask_light_word(cluster_mask.w, 3u, pt_start, light_count),
            );
            if ((tail_mask.x | tail_mask.y | tail_mask.z | tail_mask.w) != 0u) {{
                let plain_pbr = (!transl_on)
                    && (surf.aniso_strength <= 0.0)
                    && (surf.sheen_inv_alpha <= 0.0)
                    && (surf.clearcoat <= 0.0)
                    && (surf.irid_factor <= 0.0);
                if (plain_pbr) {{
                    let p_n = surf.n;
                    let p_v = surf.v;
                    let p_ndotv = surf.ndotv;
                    let p_ms = vec3<f32>(1.0) + surf.f0 * surf.ms_k;
                    let p_spec0 = surf.f0 * p_ms;
                    let p_spec_d = p_ms - p_spec0;
                    let p_diff_k = (vec3<f32>(1.0) - surf.f0) * surf.albedo_diff;
                    let p_a2_m1 = surf.aniso_iso - 1.0;
                    let p_k = surf.k_direct;
                    let p_omk = 1.0 - p_k;
                    let p_vis_v = (surf.aniso_iso * (0.25 / PI)) / max(surf.ndotv * p_omk + p_k, 1e-5);
{plain_loop}
                }} else {{
{full_loop}
                }}
            }}
        }}
"
        )
    }
}
