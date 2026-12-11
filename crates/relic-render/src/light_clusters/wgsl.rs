//! WGSL side of clustered light culling.

/// Cluster-mask lookup shared by every lit forward fragment shader (see
/// [`super`]). The texture binding is [`super::LIGHT_CLUSTER_BINDING`]; `light_slices.z == 0`
/// marks an unculled pass, which visits all lights.
pub(crate) const LIGHT_CLUSTER_WGSL: &str = r#"
@group(0) @binding(8) var light_clusters: texture_2d<u32>;

fn light_cluster_mask(frag_xy: vec2<f32>, world_pos: vec3<f32>) -> vec4<u32> {
    let grid = u.light_grid;
    let slices = u.light_slices;
    if slices.z < 0.5 {
        return vec4<u32>(0xffffffffu);
    }
    let depth = dot(world_pos - u.camera_pos.xyz, u.camera_forward.xyz);
    let key = select(depth, log2(max(depth, 1e-6)), slices.w > 0.5);
    let tile = vec2<u32>(clamp(frag_xy * grid.xy, vec2<f32>(0.0), grid.zw));
    let slice = u32(clamp(key * slices.x + slices.y, 0.0, slices.z));
    return textureLoad(light_clusters, vec2<u32>(tile.x, tile.y + slice * (u32(grid.w) + 1u)), 0);
}
"#;
