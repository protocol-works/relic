//! WGSL vertex, PBR fragment, and depth/shadow shaders for [`super::MeshletPass`].
//!
//! Uses only standard WebGPU vertex buffers, `u32` index buffers, and uniform buffers
//! (`wgpu::Features::empty()`, `wgpu::Limits::downlevel_defaults()` — zero vertex/fragment storage
//! buffers), sharing Relic's full 128-light PBR + IBL + CSM/octahedral shadow + [`crate::ColorHook`]
//! fragment pipeline (`MESH_COMMON_HEADER_WGSL` + `mesh_fragment_wgsl_mode`).

use crate::mesh::wgsl::{MESH_COMMON_HEADER_WGSL, mesh_fragment_wgsl, mesh_fragment_wgsl_mode};

const MESHLET_VERTEX_WGSL: &str = r#"
struct GpuInstanceBlock {
    pos_emissive: vec4<f32>,
    scale_fog: vec4<f32>,
    rotation: vec4<f32>,
    color_metallic: vec4<f32>,
    material_params: vec4<f32>,
    uv_transform: vec4<f32>,
    shadow_flags: vec4<f32>,
    physical_params: vec4<f32>,
    sheen_params: vec4<f32>,
    volume_iridescence: vec4<f32>,
    aniso_film: vec4<f32>,
    lightmap_transform: vec4<f32>,
};

struct MeshletDrawUniforms {
    inst: GpuInstanceBlock,
    // [debug_mode (0..=3), use_mat_table, mat_class, 0]
    debug_flags: vec4<f32>,
    _pad0: vec4<f32>,
    _pad1: vec4<f32>,
    _pad2: vec4<f32>,
};

@group(2) @binding(0) var<uniform> draw_u: MeshletDrawUniforms;

struct MeshletVertIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal_oct: vec2<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) cluster_meta: u32,
};

fn decode_oct_normal(e: vec2<f32>) -> vec3<f32> {
    var n = vec3<f32>(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
    let t = max(-n.z, 0.0);
    n.x += select(t, -t, n.x >= 0.0);
    n.y += select(t, -t, n.y >= 0.0);
    return normalize(n);
}

fn meshlet_hash_rgb(seed: u32) -> vec3<f32> {
    var h = seed * 747796405u + 2891336453u;
    h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
    h = (h >> 22u) ^ h;
    let hue = fract(f32(h & 0xffffu) * (1.0 / 65536.0));
    let sat = 0.68 + 0.22 * (f32((h >> 16u) & 0xffu) * (1.0 / 255.0));
    let val = 0.76 + 0.20 * (f32((h >> 24u) & 0xffu) * (1.0 / 255.0));
    let k = vec3<f32>(1.0, 2.0 / 3.0, 1.0 / 3.0);
    let p = abs(fract(vec3<f32>(hue) + k) * 6.0 - vec3<f32>(3.0));
    let srgb = val * mix(
        vec3<f32>(1.0),
        clamp(p - vec3<f32>(1.0), vec3<f32>(0.0), vec3<f32>(1.0)),
        sat,
    );
    return pow(srgb, vec3<f32>(2.2));
}

fn meshlet_debug_rgb(cluster_meta: u32) -> vec3<f32> {
    let cid = cluster_meta & 0x00ffffffu;
    let lod = (cluster_meta >> 24u) & 0xffu;
    return meshlet_hash_rgb(cid ^ (lod * 1013904223u));
}

fn meshlet_class_rgb(cls: u32) -> vec3<f32> {
    if cls == 1u {
        return vec3<f32>(0.96, 0.56, 0.06);
    }
    if cls == 2u {
        return vec3<f32>(0.92, 0.09, 0.52);
    }
    return vec3<f32>(0.06, 0.34, 0.94);
}

@vertex
fn vs_main(v: MeshletVertIn, @builtin(vertex_index) v_idx: u32) -> VertOut {
    let inst = draw_u.inst;
    let scaled = v.pos * inst.scale_fog.xyz;
    let world_pos = inst.pos_emissive.xyz + quat_rotate(inst.rotation, scaled);
    let safe_scale = max(abs(inst.scale_fog.xyz), vec3<f32>(1e-5));
    let local_normal = decode_oct_normal(v.normal_oct);
    let world_normal = normalize(quat_rotate(inst.rotation, local_normal / safe_scale));

    var out: VertOut;
    out.clip_pos = u.view_proj * vec4<f32>(world_pos, 1.0);
    out.world_pos = world_pos;
    out.world_normal = world_normal;
    out.uv = v.uv * inst.uv_transform.xy + inst.uv_transform.zw;
    out.emissive_fog_shadow_ao = vec4<f32>(
        inst.pos_emissive.w,
        inst.scale_fog.w,
        inst.shadow_flags.x,
        inst.shadow_flags.y,
    );
    out.cutoff_thickness = vec2<f32>(inst.shadow_flags.z, inst.shadow_flags.w);
    out.volume_iridescence = inst.volume_iridescence;
    out.aniso_film = inst.aniso_film;
    out.lightmap_uv = v.uv * inst.lightmap_transform.xy + inst.lightmap_transform.zw;

    let dbg = u32(draw_u.debug_flags.x + 0.5);
    if dbg == 1u {
        out.color_metallic = vec4<f32>(meshlet_debug_rgb(v.cluster_meta), 0.04);
        out.mat_params = vec4<f32>(0.52, 0.22, 1.0, 0.0);
        out.physical_params = vec4<f32>(0.0, 0.08, 0.0, 1.5);
        out.sheen_params = vec4<f32>(0.0, 0.0, 0.0, 0.5);
        out.emissive_fog_shadow_ao.x = 0.0;
    } else if dbg == 2u {
        out.color_metallic = vec4<f32>(meshlet_hash_rgb((v_idx / 3u) ^ (v.cluster_meta * 2654435761u)), 0.04);
        out.mat_params = vec4<f32>(0.52, 0.22, 1.0, 0.0);
        out.physical_params = vec4<f32>(0.0, 0.08, 0.0, 1.5);
        out.sheen_params = vec4<f32>(0.0, 0.0, 0.0, 0.5);
        out.emissive_fog_shadow_ao.x = 0.0;
    } else if dbg == 3u {
        let cls = u32(draw_u.debug_flags.z + 0.5);
        out.color_metallic = vec4<f32>(meshlet_class_rgb(cls), 0.04);
        out.mat_params = vec4<f32>(0.52, 0.22, 1.0, 0.0);
        out.physical_params = vec4<f32>(0.0, 0.08, 0.0, 1.5);
        out.sheen_params = vec4<f32>(0.0, 0.0, 0.0, 0.5);
        out.emissive_fog_shadow_ao.x = 0.0;
    } else {
        out.color_metallic = inst.color_metallic;
        out.mat_params = inst.material_params;
        out.physical_params = inst.physical_params;
        out.sheen_params = inst.sheen_params;
    }
    return out;
}
"#;

/// Depth-only vertex shader used for both camera depth pre-passes and directional/spot shadow
/// atlas tiles.
pub(super) const MESHLET_DEPTH_WGSL: &str = r#"
struct MeshletDepthUniforms {
    view_proj: mat4x4<f32>,
    pos_scale_x: vec4<f32>,
    scale_yz_pad: vec4<f32>,
    rotation: vec4<f32>,
};

@group(0) @binding(0) var<uniform> depth_u: MeshletDepthUniforms;

fn quat_rotate_depth(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

struct DepthVertOut {
    @invariant @builtin(position) clip_pos: vec4<f32>,
};

@vertex
fn vs_depth(@location(0) pos: vec3<f32>) -> DepthVertOut {
    let scale = vec3<f32>(depth_u.pos_scale_x.w, depth_u.scale_yz_pad.x, depth_u.scale_yz_pad.y);
    let world_pos = depth_u.pos_scale_x.xyz + quat_rotate_depth(depth_u.rotation, pos * scale);
    var out: DepthVertOut;
    out.clip_pos = depth_u.view_proj * vec4<f32>(world_pos, 1.0);
    return out;
}
"#;

/// Builds the lit meshlet WGSL module (`solid = true` omits `discard` for pure opaque draws).
pub(super) fn build_meshlet_lit_wgsl(solid: bool, coverage: bool) -> String {
    if solid {
        format!(
            "{MESH_COMMON_HEADER_WGSL}\n{MESHLET_VERTEX_WGSL}\n{}",
            mesh_fragment_wgsl_mode(true, false, false)
        )
    } else {
        format!(
            "{MESH_COMMON_HEADER_WGSL}\n{MESHLET_VERTEX_WGSL}\n{}",
            mesh_fragment_wgsl(coverage)
        )
    }
}
