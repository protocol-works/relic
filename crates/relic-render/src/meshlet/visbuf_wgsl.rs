//! WGSL shaders for the hardware `R32Uint` visibility-buffer geometry pass, GPU pair emitters,
//! and analytical-barycentric fullscreen deferred PBR material resolve pass (`--features meshlets`).
//!
//! Portable across `wgpu::Features::empty()` (no bindless arrays, no `@builtin(primitive_index)`,
//! no implicit `dpdx`/`dpdy` inside non-uniform control flow): the resolve pass reconstructs
//! exact perspective-correct barycentrics and analytical screen-space partial derivatives directly
//! from the three projected triangle clip-space vertices, samples PBR textures via
//! `textureSampleGrad`, and reuses Relic's full 128-light PBR + IBL + shadow + [`crate::ColorHook`]
//! fragment shader.

use crate::mesh::wgsl::{MESH_COMMON_HEADER_WGSL, mesh_fragment_wgsl_custom_samples};

/// Shared GPU vertex, instance, and visibility-pair structs matching `visbuf.rs`.
const VISBUF_TYPES_WGSL: &str = r#"
struct RawMeshletVert {
    px: f32,
    py: f32,
    pz: f32,
    normal_oct: u32,
    uv_f16: u32,
    cluster_meta: u32,
};

struct GpuMeshletInstance {
    pos_scale_x: vec4<f32>,
    scale_yz_max: vec4<f32>,
    rotation: vec4<f32>,
    tint_rgb_pad: vec4<f32>,
};

struct VisCameraUniforms {
    view_proj: mat4x4<f32>,
};

fn vis_quat_rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

fn vis_decode_oct_normal(e: vec2<f32>) -> vec3<f32> {
    var n = vec3<f32>(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
    let t = max(-n.z, 0.0);
    n.x += select(t, -t, n.x >= 0.0);
    n.y += select(t, -t, n.y >= 0.0);
    return normalize(n);
}
"#;

/// Ultra-thin `R32Uint` visibility-buffer geometry shader: zero PBR shading, zero texture reads,
/// emitting only packed `vis_id = ((pair_idx + 1u) << 7u) | (local_tri & 0x7fu)`.
pub(super) const VISBUF_GEOM_WGSL: &str = r#"
struct RawMeshletVert {
    px: f32,
    py: f32,
    pz: f32,
    normal_oct: u32,
    uv_f16: u32,
    cluster_meta: u32,
};

struct GpuMeshletInstance {
    pos_scale_x: vec4<f32>,
    scale_yz_max: vec4<f32>,
    rotation: vec4<f32>,
    tint_rgb_pad: vec4<f32>,
};

struct VisCameraUniforms {
    view_proj: mat4x4<f32>,
    pair_offset: vec4<u32>,
};

@group(0) @binding(0) var<uniform> cam: VisCameraUniforms;
@group(0) @binding(1) var<storage, read> arena_verts: array<RawMeshletVert>;
@group(0) @binding(2) var<storage, read> arena_indices: array<u32>;
// Each pair: [arena_idx_offset, arena_vert_base, instance_idx, (tri_count << 16) | draw_slot].
@group(0) @binding(3) var<storage, read> vis_pairs: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read> vis_instances: array<GpuMeshletInstance>;

fn vis_quat_rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

struct VisVertOut {
    @invariant @builtin(position) clip_pos: vec4<f32>,
    @location(0) @interpolate(flat) vis_id: u32,
};

@vertex
fn vs_visbuf(
    @builtin(vertex_index) v_idx: u32,
    @builtin(instance_index) inst_pair_idx: u32,
) -> VisVertOut {
    var out: VisVertOut;
    let pair_idx = cam.pair_offset.x + inst_pair_idx;
    let pair = vis_pairs[pair_idx];
    let tri_count = pair.w >> 16u;
    if v_idx >= tri_count * 3u {
        out.clip_pos = vec4<f32>(0.0, 0.0, 2.0, 1.0);
        out.vis_id = 0u;
        return out;
    }

    let vid = pair.y + arena_indices[pair.x + v_idx];
    let rv = arena_verts[vid];
    let inst = vis_instances[pair.z];
    let scale = vec3<f32>(inst.pos_scale_x.w, inst.scale_yz_max.x, inst.scale_yz_max.y);
    let world_pos = inst.pos_scale_x.xyz + vis_quat_rotate(inst.rotation, vec3<f32>(rv.px, rv.py, rv.pz) * scale);
    let local_tri = v_idx / 3u;
    out.clip_pos = cam.view_proj * vec4<f32>(world_pos, 1.0);
    out.vis_id = ((pair_idx + 1u) << 7u) | (local_tri & 0x7fu);
    return out;
}

@fragment
fn fs_visbuf(in: VisVertOut) -> @location(0) u32 {
    return in.vis_id;
}
"#;

/// Explicit-gradient material sampling block substituted into `mesh_fragment_wgsl_custom_samples`
/// so the deferred visibility-buffer resolve pass contains zero implicit `dpdx`/`dpdy` calls.
const VISBUF_SAMPLES_WGSL: &str = r#"    let mat_skip = u32(lightmap_params.z + 0.5);
    var albedo_sample = vec4<f32>(1.0);
    var normal_sample = vec4<f32>(128.0 / 255.0, 128.0 / 255.0, 1.0, 1.0);
    var roughness_sample = vec4<f32>(1.0);
    var emissive_sample = vec4<f32>(1.0);
    var ao_sample = vec4<f32>(1.0);
    var lod_scale = 1.0;
    if (u.irr_fog.y != 0.0) {
        lod_scale = exp2(u.irr_fog.y);
    }
    let gx = duv1 * lod_scale;
    let gy = duv2 * lod_scale;
    if ((mat_skip & 2u) == 0u) { albedo_sample = textureSampleGrad(albedo_tex, mat_sampler, in.uv, gx, gy); }
    if ((mat_skip & 4u) == 0u) { normal_sample = textureSampleGrad(normal_tex, mat_sampler, in.uv, gx, gy); }
    if ((mat_skip & 8u) == 0u) { roughness_sample = textureSampleGrad(roughness_tex, mat_sampler, in.uv, gx, gy); }
    if ((mat_skip & 80u) == 0u) { emissive_sample = textureSampleGrad(emissive_tex, mat_sampler, in.uv, gx, gy); }
    if ((mat_skip & 32u) == 0u) { ao_sample = textureSampleGrad(ao_tex, mat_sampler, in.uv, gx, gy); }
    if ((mat_skip & 64u) != 0u) { emissive_sample = albedo_sample; }
    let lightmap_sample = LightmapSample(vec3<f32>(0.0), vec4<f32>(0.0));
    let unit_world_n = normalize(in.world_normal);
    let dn1 = vec3<f32>(length(curve1), 0.0, 0.0);
    let dn2 = vec3<f32>(length(curve2), 0.0, 0.0);"#;

const VISBUF_RESOLVE_BINDINGS_AND_ENTRY_WGSL: &str = r#"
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

struct VisDrawEntry {
    inst: GpuInstanceBlock,
    debug_flags: vec4<f32>,
    // [mat_slot_plus_1, double_sided, 0, 0]
    mat_meta: vec4<u32>,
    _pad1: vec4<u32>,
    _pad2: vec4<u32>,
};

struct VisResolveUniforms {
    // [width, height, 1/width, 1/height]
    viewport: vec4<f32>,
    // [filter_enabled (0/1), target_mat_slot_plus_1, 0, 0]
    filter_params: vec4<u32>,
};

@group(2) @binding(0) var<uniform> vr_u: VisResolveUniforms;
@group(2) @binding(1) var vis_tex: texture_2d<u32>;
@group(2) @binding(2) var<storage, read> arena_verts: array<RawMeshletVert>;
@group(2) @binding(3) var<storage, read> arena_indices: array<u32>;
@group(2) @binding(4) var<storage, read> vis_pairs: array<vec4<u32>>;
@group(2) @binding(5) var<storage, read> vis_instances: array<GpuMeshletInstance>;
@group(2) @binding(6) var<storage, read> vis_draws: array<VisDrawEntry>;

fn vis_debug_rgb(cluster_meta: u32) -> vec3<f32> {
    let cid = cluster_meta & 0x00ffffffu;
    let lod = (cluster_meta >> 24u) & 0xffu;
    var h = cid * 747796405u + 2891336453u + lod * 1013904223u;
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

struct VisFsIn {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

struct VisResolveOut {
    @location(0) color: vec4<f32>,
    @builtin(frag_depth) depth: f32,
};

@vertex
fn vs_visbuf_resolve(@builtin(vertex_index) vi: u32) -> VisFsIn {
    let x = f32((vi << 1u) & 2u);
    let y = f32(vi & 2u);
    var out: VisFsIn;
    out.position = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    out.uv = vec2<f32>(x, y);
    return out;
}

@fragment
fn fs_visbuf_resolve(fs_in: VisFsIn) -> VisResolveOut {
    let max_px = max(vec2<i32>(vr_u.viewport.xy) - vec2<i32>(1), vec2<i32>(0));
    let px = clamp(vec2<i32>(fs_in.position.xy), vec2<i32>(0), max_px);
    let packed = textureLoad(vis_tex, px, 0).r;
    if packed == 0u {
        discard;
    }

    let pair_idx = (packed >> 7u) - 1u;
    let local_tri = packed & 0x7fu;
    let pair = vis_pairs[pair_idx];
    let draw_slot = pair.w & 0xffffu;
    let draw_entry = vis_draws[draw_slot];
    if vr_u.filter_params.x != 0u && draw_entry.mat_meta.x != vr_u.filter_params.y {
        discard;
    }

    let tri_base = pair.x + local_tri * 3u;
    let rv0 = arena_verts[pair.y + arena_indices[tri_base + 0u]];
    let rv1 = arena_verts[pair.y + arena_indices[tri_base + 1u]];
    let rv2 = arena_verts[pair.y + arena_indices[tri_base + 2u]];
    let inst = vis_instances[pair.z];
    let scale = vec3<f32>(inst.pos_scale_x.w, inst.scale_yz_max.x, inst.scale_yz_max.y);
    let safe_scale = max(abs(scale), vec3<f32>(1e-5));

    let wp0 = inst.pos_scale_x.xyz + vis_quat_rotate(inst.rotation, vec3<f32>(rv0.px, rv0.py, rv0.pz) * scale);
    let wp1 = inst.pos_scale_x.xyz + vis_quat_rotate(inst.rotation, vec3<f32>(rv1.px, rv1.py, rv1.pz) * scale);
    let wp2 = inst.pos_scale_x.xyz + vis_quat_rotate(inst.rotation, vec3<f32>(rv2.px, rv2.py, rv2.pz) * scale);

    let wn0 = normalize(vis_quat_rotate(inst.rotation, vis_decode_oct_normal(unpack2x16snorm(rv0.normal_oct)) / safe_scale));
    let wn1 = normalize(vis_quat_rotate(inst.rotation, vis_decode_oct_normal(unpack2x16snorm(rv1.normal_oct)) / safe_scale));
    let wn2 = normalize(vis_quat_rotate(inst.rotation, vis_decode_oct_normal(unpack2x16snorm(rv2.normal_oct)) / safe_scale));

    let base = draw_entry.inst;
    let uv0 = unpack2x16float(rv0.uv_f16) * base.uv_transform.xy + base.uv_transform.zw;
    let uv1 = unpack2x16float(rv1.uv_f16) * base.uv_transform.xy + base.uv_transform.zw;
    let uv2 = unpack2x16float(rv2.uv_f16) * base.uv_transform.xy + base.uv_transform.zw;

    let c0 = u.view_proj * vec4<f32>(wp0, 1.0);
    let c1 = u.view_proj * vec4<f32>(wp1, 1.0);
    let c2 = u.view_proj * vec4<f32>(wp2, 1.0);

    let inv_w = vec3<f32>(
        1.0 / select(c0.w, 1e-6, abs(c0.w) < 1e-6),
        1.0 / select(c1.w, 1e-6, abs(c1.w) < 1e-6),
        1.0 / select(c2.w, 1e-6, abs(c2.w) < 1e-6),
    );
    let ndc0 = c0.xy * inv_w.x;
    let ndc1 = c1.xy * inv_w.y;
    let ndc2 = c2.xy * inv_w.z;
    let pix_uv = (vec2<f32>(px) + vec2<f32>(0.5)) * vr_u.viewport.zw;
    let ndc_p = vec2<f32>(pix_uv.x * 2.0 - 1.0, 1.0 - pix_uv.y * 2.0);

    let a0 = (ndc1.x - ndc_p.x) * (ndc2.y - ndc_p.y) - (ndc2.x - ndc_p.x) * (ndc1.y - ndc_p.y);
    let a1 = (ndc2.x - ndc_p.x) * (ndc0.y - ndc_p.y) - (ndc0.x - ndc_p.x) * (ndc2.y - ndc_p.y);
    let a2 = (ndc0.x - ndc_p.x) * (ndc1.y - ndc_p.y) - (ndc1.x - ndc_p.x) * (ndc0.y - ndc_p.y);
    let signed_area = a0 + a1 + a2;
    let safe_area = select(signed_area, select(-1e-12, 1e-12, signed_area >= 0.0), abs(signed_area) < 1e-12);
    let inv_area = 1.0 / safe_area;
    let l = vec3<f32>(a0, a1, a2) * inv_area;
    let dl_dndcx = vec3<f32>(ndc1.y - ndc2.y, ndc2.y - ndc0.y, ndc0.y - ndc1.y) * inv_area;
    let dl_dndcy = vec3<f32>(ndc2.x - ndc1.x, ndc0.x - ndc2.x, ndc1.x - ndc0.x) * inv_area;

    let num = l * inv_w;
    let denom = dot(num, vec3<f32>(1.0));
    let inv_d = 1.0 / select(denom, select(-1e-12, 1e-12, denom >= 0.0), abs(denom) < 1e-12);
    let b = num * inv_d;

    let dnum_dx = dl_dndcx * inv_w;
    let dnum_dy = dl_dndcy * inv_w;
    let db_dndcx = (dnum_dx - b * dot(dnum_dx, vec3<f32>(1.0))) * inv_d;
    let db_dndcy = (dnum_dy - b * dot(dnum_dy, vec3<f32>(1.0))) * inv_d;
    let db_dx = db_dndcx * (2.0 * vr_u.viewport.z);
    let db_dy = db_dndcy * (-2.0 * vr_u.viewport.w);

    let world_pos = wp0 * b.x + wp1 * b.y + wp2 * b.z;
    let raw_n = wn0 * b.x + wn1 * b.y + wn2 * b.z;
    let raw_n_len = max(length(raw_n), 1e-6);
    let world_normal = raw_n / raw_n_len;
    let interp_uv = uv0 * b.x + uv1 * b.y + uv2 * b.z;
    let ndc_z0 = c0.z * inv_w.x;
    let ndc_z1 = c1.z * inv_w.y;
    let ndc_z2 = c2.z * inv_w.z;
    let clip_z = clamp(ndc_z0 * b.x + ndc_z1 * b.y + ndc_z2 * b.z, 0.0, 1.0);

    // Analytical screen-space partial derivatives (exact per-pixel gradients, zero quad artifacts).
    let dp1 = wp0 * db_dx.x + wp1 * db_dx.y + wp2 * db_dx.z;
    let dp2 = wp0 * db_dy.x + wp1 * db_dy.y + wp2 * db_dy.z;
    let duv1 = uv0 * db_dx.x + uv1 * db_dx.y + uv2 * db_dx.z;
    let duv2 = uv0 * db_dy.x + uv1 * db_dy.y + uv2 * db_dy.z;
    let dn_raw_dx = wn0 * db_dx.x + wn1 * db_dx.y + wn2 * db_dx.z;
    let dn_raw_dy = wn0 * db_dy.x + wn1 * db_dy.y + wn2 * db_dy.z;
    let curve1 = (dn_raw_dx - world_normal * dot(world_normal, dn_raw_dx)) / raw_n_len;
    let curve2 = (dn_raw_dy - world_normal * dot(world_normal, dn_raw_dy)) / raw_n_len;

    var v: VertOut;
    v.clip_pos = vec4<f32>(ndc_p, clip_z, 1.0);
    v.world_pos = world_pos;
    v.world_normal = world_normal;
    v.uv = interp_uv;
    v.emissive_fog_shadow_ao = vec4<f32>(
        base.pos_emissive.w,
        base.scale_fog.w,
        base.shadow_flags.x,
        base.shadow_flags.y,
    );
    v.cutoff_thickness = vec2<f32>(base.shadow_flags.z, base.shadow_flags.w);
    v.volume_iridescence = base.volume_iridescence;
    v.aniso_film = base.aniso_film;
    v.lightmap_uv = vec2<f32>(0.0);

    if draw_entry.debug_flags.x > 0.5 {
        v.color_metallic = vec4<f32>(vis_debug_rgb(rv0.cluster_meta), 0.04);
        v.mat_params = vec4<f32>(0.52, 0.22, 1.0, 0.0);
        v.physical_params = vec4<f32>(0.0, 0.08, 0.0, 1.5);
        v.sheen_params = vec4<f32>(0.0, 0.0, 0.0, 0.5);
        v.emissive_fog_shadow_ao.x = 0.0;
    } else {
        v.color_metallic = vec4<f32>(
            base.color_metallic.rgb * inst.tint_rgb_pad.rgb,
            base.color_metallic.a,
        );
        v.mat_params = base.material_params;
        v.physical_params = base.physical_params;
        v.sheen_params = base.sheen_params;
    }

    let front_facing = select(true, signed_area > 0.0, draw_entry.mat_meta.y != 0u);
    var out: VisResolveOut;
    out.color = shade_visbuf_pixel(v, front_facing, dp1, dp2, duv1, duv2, curve1, curve2);
    out.depth = clip_z;
    return out;
}
"#;

/// GPU compute shaders appending surviving non-instanced and instanced clusters into the unified
/// `vis_pairs` buffer for zero-readback indirect visibility-buffer rasterization.
#[cfg(feature = "compute")]
pub(super) const VISBUF_EMIT_WGSL: &str = r#"
struct GpuMeshletCluster {
    bound_sphere: vec4<f32>,
    cone_axis_cutoff: vec4<f32>,
    lod_bound: vec4<f32>,
    parent_bound: vec4<f32>,
    errors_and_indices: vec4<u32>,
};

struct VisEmitUniforms {
    // [arena_idx_base, arena_vert_base, inst_or_pair_base, draw_slot]
    bases: vec4<u32>,
    // [src_pair_offset, count_ctrl_word, pair_out_base, pair_out_cap]
    ctrl_info: vec4<u32>,
    // [args_ctrl_word_offset (0 = front, 4 = back), is_instanced (0/1), 0, 0]
    mode: vec4<u32>,
};

@group(0) @binding(0) var<uniform> eu: VisEmitUniforms;
@group(0) @binding(1) var<storage, read> clusters: array<GpuMeshletCluster>;
@group(0) @binding(2) var<storage, read> src_pairs: array<u32>;
@group(0) @binding(3) var<storage, read> src_ctrl: array<u32>;
@group(0) @binding(4) var<storage, read_write> out_pairs: array<vec4<u32>>;
@group(0) @binding(5) var<storage, read_write> out_ctrl: array<atomic<u32>, 8>;

@compute @workgroup_size(64, 1, 1)
fn cs_vis_emit_pairs(@builtin(global_invocation_id) gid: vec3<u32>) {
    let count = src_ctrl[eu.ctrl_info.y];
    if gid.x >= count {
        return;
    }

    let p_off = eu.ctrl_info.x + gid.x * 2u;
    let first = src_pairs[p_off];
    let second = src_pairs[p_off + 1u];
    var cid: u32;
    var inst_idx: u32;
    if eu.mode.y != 0u {
        inst_idx = eu.bases.z + first;
        cid = second;
    } else {
        inst_idx = eu.bases.z;
        cid = first;
    }

    let c = clusters[cid];
    let dst = atomicAdd(&out_ctrl[eu.mode.x + 1u], 1u);
    if dst < eu.ctrl_info.w {
        let idx_off = eu.bases.x + c.errors_and_indices.z;
        let packed_w = (c.errors_and_indices.w << 16u) | (eu.bases.w & 0xffffu);
        out_pairs[eu.ctrl_info.z + dst] = vec4<u32>(idx_off, eu.bases.y, inst_idx, packed_w);
    }
}
"#;

/// Builds the full deferred visibility-buffer PBR resolve WGSL module reusing Relic's forward
/// PBR + IBL + CSM/octahedral shadow + fog + AgX + [`crate::ColorHook`] pipeline.
pub(super) fn build_visbuf_resolve_wgsl() -> String {
    let frag_body = mesh_fragment_wgsl_custom_samples(true, VISBUF_SAMPLES_WGSL).replace(
        "@fragment\nfn fs_main(in: VertOut, @builtin(front_facing) front_facing: bool) -> @location(0) vec4<f32> {",
        "fn shade_visbuf_pixel(\n    in: VertOut,\n    front_facing: bool,\n    dp1: vec3<f32>,\n    dp2: vec3<f32>,\n    duv1: vec2<f32>,\n    duv2: vec2<f32>,\n    curve1: vec3<f32>,\n    curve2: vec3<f32>,\n) -> vec4<f32> {",
    );
    format!(
        "{MESH_COMMON_HEADER_WGSL}\n{VISBUF_TYPES_WGSL}\n{frag_body}\n{VISBUF_RESOLVE_BINDINGS_AND_ENTRY_WGSL}"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_wgsl_all_backends(label: &str, src: &str) {
        rune_wgsl::parse_and_validate_with_caps(src, rune_wgsl::WgslCapabilities::empty())
            .unwrap_or_else(|e| panic!("{label}: WGSL validation failed: {e}"));
        let _ = rune_wgsl::compile_to_msl(src, &rune_wgsl::MslOptions::default())
            .unwrap_or_else(|e| panic!("{label}: MSL compile failed: {e}"));
        let _ = rune_wgsl::compile_to_hlsl(src, &rune_wgsl::HlslOptions::default())
            .unwrap_or_else(|e| panic!("{label}: HLSL compile failed: {e}"));
        let _ = rune_wgsl::compile_to_spv(src, &rune_wgsl::SpvOptions::default())
            .unwrap_or_else(|e| panic!("{label}: SPIR-V compile failed: {e}"));
    }

    #[test]
    fn visbuf_shaders_compile_to_msl_hlsl_and_spirv() {
        assert_wgsl_all_backends("visbuf_geom", VISBUF_GEOM_WGSL);
        let resolve = build_visbuf_resolve_wgsl();
        assert_wgsl_all_backends("visbuf_resolve", &resolve);
        #[cfg(feature = "compute")]
        assert_wgsl_all_backends("visbuf_emit", VISBUF_EMIT_WGSL);
    }
}
