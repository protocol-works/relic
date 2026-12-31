//! `16×16` workgroup GPU compute tile classifier (`cs_visbuf_classify`, `--features compute`)
//! for Nanite-style multi-material deferred visibility-buffer shading.
//!
//! Reads the `R32Uint` visibility ID buffer once per pixel, reduces a per-tile active
//! [`relic_core::MeshletMaterialClass`] bitmask (`bit 0 = OpaquePbr`, `bit 1 = ClearcoatMetal`,
//! `bit 2 = EmissiveDetail`) via `subgroupOr` where supported or portable workgroup atomics,
//! skips empty sky/background tiles completely, and compacts active `(tile_y << 16) | tile_x`
//! lists + `DispatchIndirectArgs` counts for each material class with zero CPU readback.

use bytemuck::{Pod, Zeroable};

/// Side length in pixels of one visibility-buffer screen tile (`16 × 16 = 256` pixels).
pub(super) const VISBUF_TILE_SIZE: u32 = 16;

/// `32`-byte uniform block for `cs_visbuf_classify`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(super) struct VisClassifyUniforms {
    /// `[viewport_width, viewport_height, tiles_x, tiles_y]`.
    pub dims: [u32; 4],
    /// `[num_tiles, material_count, debug_mode, 0]`.
    pub params: [u32; 4],
}

const _: () = assert!(std::mem::size_of::<VisClassifyUniforms>() == 32);

/// Builds the `16×16` visibility-buffer tile classification compute shader.
///
/// When `subgroups` is `true` ([`crate::supports_subgroups`]), emits `enable subgroups;` and
/// reduces active material-class bits across SIMD lanes via `subgroupOr` before performing a
/// single elected workgroup atomic `atomicOr`; otherwise uses portable baseline WebGPU workgroup
/// atomics (`wgpu::Features::empty()`).
pub(super) fn build_visbuf_classify_wgsl(subgroups: bool) -> String {
    let enable_header = if subgroups { "enable subgroups;\n" } else { "" };
    let reduce_body = if subgroups {
        r#"    let sg_mask = subgroupOr(lane_mask);
    if subgroupElect() && sg_mask != 0u {
        atomicOr(&wg_class_mask, sg_mask);
    }"#
    } else {
        r#"    if lane_mask != 0u {
        atomicOr(&wg_class_mask, lane_mask);
    }"#
    };

    format!(
        r#"{enable_header}
struct GpuMeshletInstance {{
    pos_scale_x: vec4<f32>,
    scale_yz_max: vec4<f32>,
    rotation: vec4<f32>,
    tint_r: f32,
    tint_g: f32,
    tint_b: f32,
    material_index: u32,
}};

struct GpuMeshletMaterial {{
    albedo_roughness: vec4<f32>,
    emissive_metallic: vec4<f32>,
    coat_params: vec2<f32>,
    material_class: u32,
    detail_kind: u32,
    detail_params: vec4<f32>,
}};

struct VisClassifyUniforms {{
    // [width, height, tiles_x, tiles_y]
    dims: vec4<u32>,
    // [num_tiles, material_count, debug_mode, 0]
    params: vec4<u32>,
}};

@group(0) @binding(0) var<uniform> cu: VisClassifyUniforms;
@group(0) @binding(1) var vis_tex: texture_2d<u32>;
@group(0) @binding(2) var<storage, read> vis_pairs: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> vis_instances: array<GpuMeshletInstance>;
@group(0) @binding(4) var<storage, read> vis_materials: array<GpuMeshletMaterial>;
// Layout of `tile_work` (5 * num_tiles u32s):
//   [0 * num_tiles .. 1 * num_tiles): per-tile active class bitmask
//   [1 * num_tiles .. 2 * num_tiles): compacted (tile_y << 16 | tile_x) for class 0 (OpaquePbr)
//   [2 * num_tiles .. 3 * num_tiles): compacted (tile_y << 16 | tile_x) for class 1 (ClearcoatMetal)
//   [3 * num_tiles .. 4 * num_tiles): compacted (tile_y << 16 | tile_x) for class 2 (EmissiveDetail)
//   [4 * num_tiles .. 5 * num_tiles): compacted (tile_y << 16 | tile_x) for debug active tiles
@group(0) @binding(5) var<storage, read_write> tile_work: array<u32>;
// Layout of `ctrl_stats` (20 u32s = 80 B):
//   [0..4]   DispatchIndirectArgs class 0 (x, 1, 1, 0)  (byte offset 0)
//   [4..8]   DispatchIndirectArgs class 1 (x, 1, 1, 0)  (byte offset 16)
//   [8..12]  DispatchIndirectArgs class 2 (x, 1, 1, 0)  (byte offset 32)
//   [12..16] DispatchIndirectArgs debug   (x, 1, 1, 0)  (byte offset 48)
//   [16]     classified_tiles                           (byte offset 64)
//   [17]     skipped_empty_tiles                        (byte offset 68)
//   [18]     material_tile_dispatches                   (byte offset 72)
//   [19]     reserved                                   (byte offset 76)
@group(0) @binding(6) var<storage, read_write> ctrl_stats: array<atomic<u32>, 20>;

var<workgroup> wg_class_mask: atomic<u32>;

@compute @workgroup_size(16, 16, 1)
fn cs_visbuf_classify(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(local_invocation_index) local_idx: u32,
) {{
    if local_idx == 0u {{
        atomicStore(&wg_class_mask, 0u);
    }}
    workgroupBarrier();

    let px = wid.xy * 16u + lid.xy;
    var lane_mask = 0u;
    if px.x < cu.dims.x && px.y < cu.dims.y {{
        let packed = textureLoad(vis_tex, vec2<i32>(px), 0).r;
        if packed != 0u {{
            let pair_idx = (packed >> 7u) - 1u;
            let inst_idx = vis_pairs[pair_idx].z;
            let mat_count = max(cu.params.y, 1u);
            let mat_idx = min(vis_instances[inst_idx].material_index, mat_count - 1u);
            let cls = min(vis_materials[mat_idx].material_class, 2u);
            lane_mask = 1u << cls;
        }}
    }}

{reduce_body}
    workgroupBarrier();

    if local_idx != 0u {{
        return;
    }}

    if wid.x >= cu.dims.z || wid.y >= cu.dims.w {{
        return;
    }}

    let num_tiles = cu.params.x;
    let tile_linear = wid.y * cu.dims.z + wid.x;
    let mask = atomicLoad(&wg_class_mask);
    tile_work[tile_linear] = mask;

    if mask == 0u {{
        atomicAdd(&ctrl_stats[17u], 1u);
        return;
    }}

    atomicAdd(&ctrl_stats[16u], 1u);
    let packed_tile = (wid.y << 16u) | wid.x;

    let dbg_slot = atomicAdd(&ctrl_stats[12u], 1u);
    if dbg_slot < num_tiles {{
        tile_work[4u * num_tiles + dbg_slot] = packed_tile;
    }}

    if (mask & 1u) != 0u {{
        let s0 = atomicAdd(&ctrl_stats[0u], 1u);
        if s0 < num_tiles {{
            tile_work[1u * num_tiles + s0] = packed_tile;
        }}
        atomicAdd(&ctrl_stats[18u], 1u);
    }}
    if (mask & 2u) != 0u {{
        let s1 = atomicAdd(&ctrl_stats[4u], 1u);
        if s1 < num_tiles {{
            tile_work[2u * num_tiles + s1] = packed_tile;
        }}
        atomicAdd(&ctrl_stats[18u], 1u);
    }}
    if (mask & 4u) != 0u {{
        let s2 = atomicAdd(&ctrl_stats[8u], 1u);
        if s2 < num_tiles {{
            tile_work[3u * num_tiles + s2] = packed_tile;
        }}
        atomicAdd(&ctrl_stats[18u], 1u);
    }}
}}
"#
    )
}
