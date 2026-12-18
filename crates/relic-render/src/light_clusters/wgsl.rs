//! WGSL side of Z-binned clustered light culling, including opt-in `subgroupOr` SIMDgroup
//! mask scalarization and `enable f16;` mixed-precision point-light loop headers.

/// Adapter-masked shader capabilities (`enable f16;` mixed-precision BRDF and `subgroupOr`
/// clustered light-mask scalarization) selected for a [`wgpu::Device`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct MeshShaderCaps {
    pub shader_f16: bool,
    pub subgroups: bool,
}

/// Emits top-of-module WGSL `enable` directives for `(shader_f16, subgroups)` on either native
/// `wgpu` (`wasm_target = false`) or browser WebGPU / Chrome Tint (`wasm_target = true`).
///
/// Browser WebGPU requires `enable subgroups;` before calling `subgroupOr`, whereas `naga 30.0`
/// gates `subgroupOr` on `wgpu::Features::SUBGROUP` (`Capabilities::SUBGROUP`) and rejects the
/// `enable subgroups;` directive (`UnimplementedEnableExtension::Subgroups`, `naga#5555`).
#[inline]
pub(crate) const fn wgsl_enable_directives_for_target(
    caps: MeshShaderCaps,
    wasm_target: bool,
) -> &'static str {
    match (caps.shader_f16, caps.subgroups && wasm_target) {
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

/// Cluster + 1D Z-bin mask lookup shared by every lit forward fragment shader (see [`super`]).
/// The texture binding is [`super::LIGHT_CLUSTER_BINDING`].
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
        vec2<u32>(tile.x, tile.y + slice * tiles_y),
        0,
    );
    let z_max = f32(slice_count * 8u - 1u);
    let z_bin = u32(clamp(slice_pos * 8.0, 0.0, z_max));
    let z_base_y = slice_count * tiles_y;
    let z_mask = textureLoad(
        light_clusters,
        vec2<u32>(z_bin % tiles_x, z_base_y + z_bin / tiles_x),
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
"#;

/// WGSL that shades the prefix lights `0..pt_start` (`u.camera_pos.w`) in SIMD-uniform slot order
/// (skipping lights masked off in `cluster_mask` when clustered culling is active), covering all
/// directional, spot, shadowed-point, area, and hemisphere lights before non-direct surface/IBL
/// terms are finalized and live registers are released.
#[cfg(feature = "skinned")]
pub(crate) fn light_prefix_loop_wgsl(general_body: &str) -> String {
    light_prefix_loop_wgsl_with(general_body, false)
}

/// [`light_prefix_loop_wgsl`] with optional `subgroups` pre-initialized `cluster_mask` from
/// [`light_cluster_uniform_init_wgsl`].
pub(crate) fn light_prefix_loop_wgsl_with(general_body: &str, subgroups: bool) -> String {
    if subgroups {
        format!(
            r"        let light_count = min(u32(u.counts.x), 128u);
        let pt_start = min(u32(max(u.camera_pos.w, 0.0)), light_count);
        for (var i: u32 = 0u; i < pt_start; i = i + 1u) {{
            if (culled_lights && ((cluster_mask_word(cluster_mask, i >> 5u) & (1u << (i & 31u))) == 0u)) {{
                continue;
            }}
{general_body}        }}
"
        )
    } else {
        format!(
            r"        let light_count = min(u32(u.counts.x), 128u);
        let pt_start = min(u32(max(u.camera_pos.w, 0.0)), light_count);
        let culled_lights = u.light_slices.z >= 0.5;
        var cluster_mask = vec4<u32>(0xffffffffu);
        if culled_lights {{
            cluster_mask = light_cluster_mask(in.clip_pos.xy, in.world_pos);
        }}
        for (var i: u32 = 0u; i < pt_start; i = i + 1u) {{
            if culled_lights && (cluster_mask_word(cluster_mask, i >> 5u) & (1u << (i & 31u))) == 0u {{
                continue;
            }}
{general_body}        }}
"
        )
    }
}

/// WGSL that shades the trailing unshadowed point-light slice `pt_start..light_count` for the
/// lean isotropic `StandardMaterial` shader permutations, selecting `f16` BRDF locals when
/// `shader_f16` is enabled.
pub(crate) fn lean_light_point_tail_loop_wgsl_with(plain_body: &str, shader_f16: bool) -> String {
    let plain_loop = build_point_tail_branch(plain_body);
    if shader_f16 {
        format!(
            r"        if (pt_start < light_count) {{
            let p_n = surf.n;
            let p_v = surf.v;
            let p_diff = surf.albedo_diff;
            let p_f0 = surf.f0;
            let p_ms = vec3<f16>(1.0h) + surf.f0 * surf.ms_k;
            let p_alpha = surf.alpha;
            let p_inv_alpha = surf.inv_alpha;
            let p_k = surf.k_direct;
            let p_vis_v = surf.vis_v;
{plain_loop}
        }}
"
        )
    } else {
        format!(
            r"        if pt_start < light_count {{
            let p_n = surf.n;
            let p_v = surf.v;
            let p_diff = surf.albedo_diff;
            let p_f0 = surf.f0;
            let p_ms = vec3<f32>(1.0) + surf.f0 * surf.ms_k;
            let p_a2 = surf.a2;
            let p_k = surf.k_direct;
            let p_gv = surf.gv;
            let p_4nv = 4.0 * surf.ndotv;
{plain_loop}
        }}
"
        )
    }
}

fn build_point_tail_branch(body: &str) -> String {
    format!(
        r"                if !culled_lights {{
                    for (var i: u32 = pt_start; i < light_count; i = i + 1u) {{
{body}                    }}
                }} else {{
                    let start_word = pt_start >> 5u;
                    let word_limit = (light_count + 31u) >> 5u;
                    for (var mask_word: u32 = start_word; mask_word < word_limit; mask_word = mask_word + 1u) {{
                        var pending = cluster_mask_word(cluster_mask, mask_word);
                        if mask_word == start_word {{
                            pending = pending & (0xffffffffu << (pt_start & 31u));
                        }}
                        if pending == 0u {{
                            continue;
                        }}
                        let word_base = mask_word << 5u;
                        for (; pending != 0u; ) {{
                            let i = word_base + firstTrailingBit(pending);
                            pending = pending & (pending - 1u);
                            if i >= light_count {{
                                break;
                            }}
{body}                        }}
                    }}
                }}"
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
            let plain_pbr = (surf.sheen_inv_alpha <= 0.0h) && (surf.clearcoat <= 0.0h);
            if (plain_pbr) {{
                let p_n = surf.n;
                let p_v = surf.v;
                let p_diff = surf.albedo_diff;
                let p_f0 = surf.f0;
                let p_ms = vec3<f16>(1.0h) + surf.f0 * surf.ms_k;
                let p_alpha = surf.alpha;
                let p_inv_alpha = surf.inv_alpha;
                let p_k = surf.k_direct;
                let p_vis_v = surf.vis_v;
{plain_loop}
            }} else {{
{coated_loop}
            }}
        }}
"
        )
    } else {
        format!(
            r"        if (pt_start < light_count) {{
            let plain_pbr = (surf.sheen_inv_alpha <= 0.0) && (surf.clearcoat <= 0.0);
            if (plain_pbr) {{
                let p_n = surf.n;
                let p_v = surf.v;
                let p_diff = surf.albedo_diff;
                let p_f0 = surf.f0;
                let p_ms = vec3<f32>(1.0) + surf.f0 * surf.ms_k;
                let p_a2 = surf.a2;
                let p_k = surf.k_direct;
                let p_gv = surf.gv;
                let p_4nv = 4.0 * surf.ndotv;
{plain_loop}
            }} else {{
{coated_loop}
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
            let plain_pbr = (!transl_on)
                && (surf.aniso_strength <= 0.0h)
                && (surf.sheen_inv_alpha <= 0.0h)
                && (surf.clearcoat <= 0.0h);
            if (plain_pbr) {{
                let p_n = surf.n;
                let p_v = surf.v;
                let p_diff = surf.albedo_diff;
                let p_f0 = surf.f0;
                let p_ms = vec3<f16>(1.0h) + surf.f0 * surf.ms_k;
                let p_alpha = surf.aniso_ab;
                let p_inv_alpha = 1.0h / surf.aniso_ab;
                let p_k = surf.k_direct;
                let p_vis_v = surf.vis_v;
{plain_loop}
            }} else {{
{full_loop}
            }}
        }}
"
        )
    } else {
        format!(
            r"        if pt_start < light_count {{
            let plain_pbr = !transl_on
                && surf.aniso_strength <= 0.0
                && surf.sheen_inv_alpha <= 0.0
                && surf.clearcoat <= 0.0;
            if plain_pbr {{
                let p_n = surf.n;
                let p_v = surf.v;
                let p_diff = surf.albedo_diff;
                let p_f0 = surf.f0;
                let p_ms = vec3<f32>(1.0) + surf.f0 * surf.ms_k;
                let p_a2 = surf.aniso_iso;
                let p_k = surf.k_direct;
                let p_gv = surf.gv;
                let p_4nv = 4.0 * surf.ndotv;
{plain_loop}
            }} else {{
{full_loop}
            }}
        }}
"
        )
    }
}
