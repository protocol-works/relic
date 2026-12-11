//! WGSL side of clustered light culling.

/// Cluster-mask lookup shared by every lit forward fragment shader (see
/// [`super`]). The texture binding is [`super::LIGHT_CLUSTER_BINDING`].
pub(crate) const LIGHT_CLUSTER_WGSL: &str = r#"
@group(0) @binding(8) var light_clusters: texture_2d<u32>;

fn light_cluster_mask(frag_xy: vec2<f32>, world_pos: vec3<f32>) -> vec4<u32> {
    let grid = u.light_grid;
    let slices = u.light_slices;
    let depth = dot(world_pos - u.camera_pos.xyz, u.camera_forward.xyz);
    let key = select(depth, log2(max(depth, 1e-6)), slices.w > 0.5);
    let tile = vec2<u32>(clamp(frag_xy * grid.xy, vec2<f32>(0.0), grid.zw));
    let slice = u32(clamp(key * slices.x + slices.y, 0.0, slices.z));
    return textureLoad(light_clusters, vec2<u32>(tile.x, tile.y + slice * (u32(grid.w) + 1u)), 0);
}
"#;

/// WGSL that runs `body` (the shading of light slot `i`) for the lights of a fragment.
///
/// It emits two loops and picks one per fragment. A pass without cluster masks
/// (`light_slices.z == 0`) keeps the plain loop over every light, so it pays nothing for culling.
/// A culled pass visits only the set bits of its cluster mask, in ascending slot order.
pub(crate) fn light_loops_wgsl(body: &str) -> String {
    format!(
        r"        let light_count = min(u32(u.counts.x), 128u);
        if u.light_slices.z < 0.5 {{
        for (var i: u32 = 0u; i < light_count; i = i + 1u) {{
{body}        }}
        }} else {{
        let cluster_mask = light_cluster_mask(in.clip_pos.xy, in.world_pos);
        var mask_word = 0u;
        var pending = cluster_mask.x;
        loop {{
            if pending == 0u {{
                mask_word = mask_word + 1u;
                if mask_word >= 4u {{
                    break;
                }}
                pending = cluster_mask[mask_word];
                continue;
            }}
            let i = mask_word * 32u + firstTrailingBit(pending);
            pending = pending & (pending - 1u);
            if i >= light_count {{
                break;
            }}
{body}        }}
        }}
"
    )
}
