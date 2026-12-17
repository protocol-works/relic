//! WGSL side of Z-binned clustered light culling.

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
pub(crate) fn light_prefix_loop_wgsl(general_body: &str) -> String {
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

/// WGSL that shades the trailing unshadowed point-light slice `pt_start..light_count` for the
/// lean isotropic `StandardMaterial` shader permutations (emitting only the isotropic loop with no
/// extended-physical fallback branch).
pub(crate) fn lean_light_point_tail_loop_wgsl(plain_body: &str) -> String {
    let plain_loop = build_point_tail_branch(plain_body);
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

/// WGSL that shades the trailing unshadowed point-light slice `pt_start..light_count`, taking an
/// isotropic standard-PBR fast path (`plain_body`, freeing all anisotropic/clearcoat/sheen/
/// translucency registers across the loop) when those per-instance `@interpolate(flat)` lobes are
/// inactive and falling back to `full_body` when any extended physical lobe is active.
pub(crate) fn light_point_tail_loop_wgsl(plain_body: &str, full_body: &str) -> String {
    let plain_loop = build_point_tail_branch(plain_body);
    let full_loop = build_point_tail_branch(full_body);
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
