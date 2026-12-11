//! WGSL side of clustered light culling.

/// Cluster-mask lookup shared by every lit forward fragment shader (see
/// [`super`]). `light_slices.z == 0` marks an unculled pass, which visits all lights.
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

// Removes and returns the lowest light slot left in `pending`, or 128 when none remain.
fn pop_cluster_light(pending: ptr<function, vec4<u32>>) -> u32 {
    let m = *pending;
    if m.x != 0u {
        (*pending).x = m.x & (m.x - 1u);
        return firstTrailingBit(m.x);
    }
    if m.y != 0u {
        (*pending).y = m.y & (m.y - 1u);
        return 32u + firstTrailingBit(m.y);
    }
    if m.z != 0u {
        (*pending).z = m.z & (m.z - 1u);
        return 64u + firstTrailingBit(m.z);
    }
    if m.w != 0u {
        (*pending).w = m.w & (m.w - 1u);
        return 96u + firstTrailingBit(m.w);
    }
    return 128u;
}
"#;
