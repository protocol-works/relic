//! WGSL shaders for the hardware `R32Uint` visibility-buffer geometry pass, GPU pair emitters,
//! shared analytic-barycentric + [`relic_core::GpuMeshletMaterial`] evaluator, and portable
//! baseline (`wgpu::Features::empty()` / `wasm32`) fullscreen deferred PBR material resolve pass.

use crate::mesh::wgsl::{MESH_COMMON_HEADER_WGSL, mesh_fragment_wgsl_custom_samples};

/// Shared GPU vertex, instance, `GpuMeshletMaterial`, and draw structs matching `types.rs`.
pub(super) const VISBUF_TYPES_WGSL: &str = r#"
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
    tint_r: f32,
    tint_g: f32,
    tint_b: f32,
    material_index: u32,
};

struct GpuMeshletMaterial {
    albedo_roughness: vec4<f32>,
    emissive_metallic: vec4<f32>,
    coat_params: vec2<f32>,
    material_class: u32,
    detail_kind: u32,
    detail_params: vec4<f32>,
};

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
    // [debug_mode_code, use_mat_table (1/0), 0, 0]
    debug_flags: vec4<f32>,
    // [mat_slot_plus_1, double_sided, 0, 0]
    mat_meta: vec4<u32>,
    _pad1: vec4<u32>,
    _pad2: vec4<u32>,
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

/// Shared analytic perspective-correct barycentric partial-derivative reconstruction,
/// `GpuMeshletMaterial` procedural micro-detail evaluator, and debug visualizers shared 1:1
/// between the `16×16` compute tile-binned deferred shader and the portable fragment resolve pass.
pub(super) const VISBUF_BARY_AND_MAT_WGSL: &str = r#"
struct VisSurfaceEval {
    world_pos: vec3<f32>,
    world_normal: vec3<f32>,
    uv: vec2<f32>,
    bary: vec3<f32>,
    db_dx: vec3<f32>,
    db_dy: vec3<f32>,
    clip_z: f32,
    signed_area: f32,
    dp1: vec3<f32>,
    dp2: vec3<f32>,
    duv1: vec2<f32>,
    duv2: vec2<f32>,
    curve1: vec3<f32>,
    curve2: vec3<f32>,
    cluster_meta: u32,
};

struct VisMatEval {
    albedo: vec3<f32>,
    roughness: f32,
    metallic: f32,
    clearcoat: f32,
    clearcoat_roughness: f32,
    ior: f32,
    emissive_rgb: vec3<f32>,
    perturbed_normal: vec3<f32>,
    has_perturbed_normal: bool,
};

fn eval_vis_barycentrics(
    px: vec2<i32>,
    inv_viewport: vec2<f32>,
    rv0: RawMeshletVert,
    rv1: RawMeshletVert,
    rv2: RawMeshletVert,
    inst: GpuMeshletInstance,
    uv_transform: vec4<f32>,
) -> VisSurfaceEval {
    let scale = vec3<f32>(inst.pos_scale_x.w, inst.scale_yz_max.x, inst.scale_yz_max.y);
    let safe_scale = max(abs(scale), vec3<f32>(1e-5));

    let wp0 = inst.pos_scale_x.xyz + vis_quat_rotate(inst.rotation, vec3<f32>(rv0.px, rv0.py, rv0.pz) * scale);
    let wp1 = inst.pos_scale_x.xyz + vis_quat_rotate(inst.rotation, vec3<f32>(rv1.px, rv1.py, rv1.pz) * scale);
    let wp2 = inst.pos_scale_x.xyz + vis_quat_rotate(inst.rotation, vec3<f32>(rv2.px, rv2.py, rv2.pz) * scale);

    let wn0 = normalize(vis_quat_rotate(inst.rotation, vis_decode_oct_normal(unpack2x16snorm(rv0.normal_oct)) / safe_scale));
    let wn1 = normalize(vis_quat_rotate(inst.rotation, vis_decode_oct_normal(unpack2x16snorm(rv1.normal_oct)) / safe_scale));
    let wn2 = normalize(vis_quat_rotate(inst.rotation, vis_decode_oct_normal(unpack2x16snorm(rv2.normal_oct)) / safe_scale));

    let uv0 = unpack2x16float(rv0.uv_f16) * uv_transform.xy + uv_transform.zw;
    let uv1 = unpack2x16float(rv1.uv_f16) * uv_transform.xy + uv_transform.zw;
    let uv2 = unpack2x16float(rv2.uv_f16) * uv_transform.xy + uv_transform.zw;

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
    let pix_uv = (vec2<f32>(px) + vec2<f32>(0.5)) * inv_viewport;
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
    let db_dx = db_dndcx * (2.0 * inv_viewport.x);
    let db_dy = db_dndcy * (-2.0 * inv_viewport.y);

    let world_pos = wp0 * b.x + wp1 * b.y + wp2 * b.z;
    let raw_n = wn0 * b.x + wn1 * b.y + wn2 * b.z;
    let raw_n_len = max(length(raw_n), 1e-6);
    let world_normal = raw_n / raw_n_len;
    let interp_uv = uv0 * b.x + uv1 * b.y + uv2 * b.z;
    let ndc_z0 = c0.z * inv_w.x;
    let ndc_z1 = c1.z * inv_w.y;
    let ndc_z2 = c2.z * inv_w.z;
    let clip_z = clamp(ndc_z0 * b.x + ndc_z1 * b.y + ndc_z2 * b.z, 0.0, 1.0);

    var out: VisSurfaceEval;
    out.world_pos = world_pos;
    out.world_normal = world_normal;
    out.uv = interp_uv;
    out.bary = b;
    out.db_dx = db_dx;
    out.db_dy = db_dy;
    out.clip_z = clip_z;
    out.signed_area = signed_area;
    out.dp1 = wp0 * db_dx.x + wp1 * db_dx.y + wp2 * db_dx.z;
    out.dp2 = wp0 * db_dy.x + wp1 * db_dy.y + wp2 * db_dy.z;
    out.duv1 = uv0 * db_dx.x + uv1 * db_dx.y + uv2 * db_dx.z;
    out.duv2 = uv0 * db_dy.x + uv1 * db_dy.y + uv2 * db_dy.z;
    let dn_raw_dx = wn0 * db_dx.x + wn1 * db_dx.y + wn2 * db_dx.z;
    let dn_raw_dy = wn0 * db_dy.x + wn1 * db_dy.y + wn2 * db_dy.z;
    out.curve1 = (dn_raw_dx - world_normal * dot(world_normal, dn_raw_dx)) / raw_n_len;
    out.curve2 = (dn_raw_dy - world_normal * dot(world_normal, dn_raw_dy)) / raw_n_len;
    out.cluster_meta = rv0.cluster_meta;
    return out;
}

fn eval_gpu_meshlet_material(
    mat: GpuMeshletMaterial,
    tint: vec3<f32>,
    surf: VisSurfaceEval,
) -> VisMatEval {
    var out: VisMatEval;
    var albedo = max(mat.albedo_roughness.xyz * tint, vec3<f32>(0.0));
    var roughness = clamp(mat.albedo_roughness.w, 0.04, 1.0);
    let cls = min(mat.material_class, 2u);
    var emissive_rgb = select(vec3<f32>(0.0), max(mat.emissive_metallic.xyz, vec3<f32>(0.0)), cls == 2u);
    let metallic = clamp(mat.emissive_metallic.w, 0.0, 1.0);
    let clearcoat = select(0.0, clamp(mat.coat_params.x, 0.0, 1.0), cls == 1u || cls == 2u);
    let clearcoat_roughness = clamp(mat.coat_params.y, 0.04, 1.0);
    let ior = clamp(mat.detail_params.w, 1.0, 2.5);
    var n = surf.world_normal;
    var perturbed = false;

    if mat.detail_kind != 0u && mat.detail_params.y > 1e-4 {
        let px_footprint = max(length(surf.dp1), length(surf.dp2));
        let freq = max(mat.detail_params.x, 0.1);
        let fw = px_footprint * freq * 1.5;
        let nyquist = 1.0 / (1.0 + fw * fw);
        let strength = mat.detail_params.y * nyquist;
        let n_amp = mat.detail_params.z * nyquist;

        if mat.detail_kind == 1u {
            let p = surf.world_pos * freq;
            let warp = sin(p.x * 1.7 + sin(p.z * 1.3)) + cos(p.y * 2.1 + p.x * 0.9);
            let vein_phase = p.x * 2.4 + p.y * 1.8 + warp * 1.35;
            let vein = pow(0.5 + 0.5 * sin(vein_phase), 4.0);
            albedo = mix(albedo, albedo * 0.64 + vec3<f32>(0.025, 0.022, 0.020), vein * strength * 0.78);
            roughness = clamp(roughness + (vein - 0.28) * strength * 0.18, 0.04, 1.0);
            if n_amp > 1e-4 {
                let grad = vec3<f32>(cos(vein_phase), 0.65 * cos(vein_phase), sin(p.z * 1.9));
                let tang = grad - surf.world_normal * dot(surf.world_normal, grad);
                n = normalize(surf.world_normal + tang * ((vein - 0.5) * n_amp * 0.30));
                perturbed = true;
            }
        } else if mat.detail_kind == 2u {
            let u_coord = (surf.uv.x + surf.world_pos.y * 0.25) * freq * 5.0;
            let flute = sin(u_coord);
            let micro = cos(u_coord * 2.0 + surf.uv.y * freq * 3.0);
            albedo *= clamp(1.0 + (flute * 0.09 + micro * 0.04) * strength, 0.65, 1.35);
            roughness = clamp(roughness + (0.5 - 0.5 * flute) * strength * 0.14, 0.04, 1.0);
            if n_amp > 1e-4 {
                let ref_axis = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(surf.world_normal.y) > 0.92);
                let tang = normalize(cross(ref_axis, surf.world_normal));
                n = normalize(surf.world_normal + tang * (cos(u_coord) * n_amp * 0.22));
                perturbed = true;
            }
        } else if mat.detail_kind == 3u {
            let band_arg = (surf.uv.y * 2.5 + surf.world_pos.y * 0.85) * freq + sin(surf.uv.x * TAU * 3.0) * 0.55;
            let crest = smoothstep(0.38, 0.94, 0.5 + 0.5 * sin(band_arg * 3.0));
            let lattice = smoothstep(0.50, 0.94, 0.5 + 0.5 * cos(surf.uv.x * TAU * 6.0 + surf.world_pos.y * freq * 1.4));
            let fil = clamp(0.32 + 1.05 * max(crest, lattice * 0.78) * strength, 0.15, 1.90);
            emissive_rgb *= fil;
            albedo = mix(albedo, albedo * 1.4 + emissive_rgb * 0.06, crest * strength * 0.35);
        }
    }

    out.albedo = albedo;
    out.roughness = roughness;
    out.metallic = metallic;
    out.clearcoat = clearcoat;
    out.clearcoat_roughness = clearcoat_roughness;
    out.ior = ior;
    out.emissive_rgb = emissive_rgb;
    out.perturbed_normal = n;
    out.has_perturbed_normal = perturbed;
    return out;
}

fn vis_hash_rgb(seed: u32, sat_base: f32, val_base: f32) -> vec3<f32> {
    var h = seed * 747796405u + 2891336453u;
    h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
    h = (h >> 22u) ^ h;
    let hue = fract(f32(h & 0xffffu) * (1.0 / 65536.0));
    let sat = sat_base + 0.22 * (f32((h >> 16u) & 0xffu) * (1.0 / 255.0));
    let val = val_base + 0.18 * (f32((h >> 24u) & 0xffu) * (1.0 / 255.0));
    let k = vec3<f32>(1.0, 2.0 / 3.0, 1.0 / 3.0);
    let p = abs(fract(vec3<f32>(hue) + k) * 6.0 - vec3<f32>(3.0));
    let srgb = val * mix(
        vec3<f32>(1.0),
        clamp(p - vec3<f32>(1.0), vec3<f32>(0.0), vec3<f32>(1.0)),
        sat,
    );
    return pow(srgb, vec3<f32>(2.2));
}

fn vis_debug_cluster_rgb(cluster_meta: u32) -> vec3<f32> {
    let cid = cluster_meta & 0x00ffffffu;
    let lod = (cluster_meta >> 24u) & 0xffu;
    return vis_hash_rgb(cid ^ (lod * 1013904223u), 0.68, 0.76);
}

fn vis_debug_triangle_rgb(local_tri: u32, inst_idx: u32, surf: VisSurfaceEval) -> vec3<f32> {
    let seed = surf.cluster_meta * 747796405u + local_tri * 2246822519u + inst_idx * 3266489917u;
    let tri_hue = vis_hash_rgb(seed, 0.72, 0.78);
    let min_b = min(surf.bary.x, min(surf.bary.y, surf.bary.z));
    let grad_b = max(
        length(vec2<f32>(surf.db_dx.x, surf.db_dy.x)),
        max(
            length(vec2<f32>(surf.db_dx.y, surf.db_dy.y)),
            length(vec2<f32>(surf.db_dx.z, surf.db_dy.z)),
        ),
    );
    let edge = 1.0 - smoothstep(0.0, max(grad_b * 1.1, 0.02), min_b);
    let lit = 0.45 + 0.55 * clamp(dot(surf.world_normal, normalize(vec3<f32>(0.52, 0.74, 0.42))), 0.0, 1.0);
    return mix(tri_hue * lit, vec3<f32>(0.015, 0.018, 0.025), edge * 0.68);
}

fn vis_tile_palette_rgb(tile_mask: u32) -> vec3<f32> {
    switch (tile_mask & 7u) {
        case 1u: { return vec3<f32>(0.06, 0.34, 0.94); } // OpaquePbr only: sapphire blue
        case 2u: { return vec3<f32>(0.96, 0.56, 0.06); } // ClearcoatMetal only: burnished gold
        case 4u: { return vec3<f32>(0.92, 0.09, 0.52); } // EmissiveDetail only: vivid magenta
        case 3u: { return vec3<f32>(0.07, 0.78, 0.34); } // Opaque + Clearcoat: emerald green
        case 5u: { return vec3<f32>(0.05, 0.76, 0.88); } // Opaque + Emissive: electric cyan
        case 6u: { return vec3<f32>(0.98, 0.28, 0.05); } // Clearcoat + Emissive: tangerine
        case 7u: { return vec3<f32>(0.86, 0.76, 1.00); } // All 3 classes: radiant violet-white
        default: { return vec3<f32>(0.04, 0.05, 0.08); }
    }
}

fn vis_debug_material_tile_rgb(px: vec2<i32>, tile_mask: u32, pixel_class: u32, surf: VisSurfaceEval) -> vec3<f32> {
    let tile_col = vis_tile_palette_rgb(tile_mask);
    let px_col = vis_tile_palette_rgb(1u << min(pixel_class, 2u));
    let local_xy = vec2<u32>(px) & vec2<u32>(15u);
    let border = local_xy.x == 0u || local_xy.y == 0u;
    let corner_pip = local_xy.x >= 2u && local_xy.x <= 4u && local_xy.y >= 2u && local_xy.y <= 4u;
    let lit = 0.42 + 0.58 * clamp(dot(surf.world_normal, normalize(vec3<f32>(0.52, 0.74, 0.42))), 0.0, 1.0);
    var rgb = mix(tile_col, px_col, 0.22) * lit;
    if corner_pip {
        rgb = tile_col * 1.15;
    }
    if border {
        rgb = mix(rgb * 0.22, tile_col * 1.25, 0.55);
    }
    return rgb;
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
    tint_r: f32,
    tint_g: f32,
    tint_b: f32,
    material_index: u32,
};

struct VisCameraUniforms {
    view_proj: mat4x4<f32>,
    pair_offset: vec4<u32>,
};

@group(0) @binding(0) var<uniform> cam: VisCameraUniforms;
@group(0) @binding(1) var<storage, read> arena_verts: array<RawMeshletVert>;
@group(0) @binding(2) var<storage, read> arena_indices: array<u32>;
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
/// for the portable fragment resolve pass (zero implicit `dpdx`/`dpdy` calls).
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
    let unit_world_n = select(normalize(in.world_normal), vis_perturbed_n, use_perturbed_n);
    let dn1 = vec3<f32>(length(curve1), 0.0, 0.0);
    let dn2 = vec3<f32>(length(curve2), 0.0, 0.0);"#;

const VISBUF_RESOLVE_BINDINGS_AND_ENTRY_WGSL: &str = r#"
struct VisResolveUniforms {
    // [width, height, 1/width, 1/height]
    viewport: vec4<f32>,
    // [filter_enabled (0/1), target_mat_slot_plus_1, global_debug_mode, material_count]
    filter_params: vec4<u32>,
};

@group(2) @binding(0) var<uniform> vr_u: VisResolveUniforms;
@group(2) @binding(1) var vis_tex: texture_2d<u32>;
@group(2) @binding(2) var<storage, read> arena_verts: array<RawMeshletVert>;
@group(2) @binding(3) var<storage, read> arena_indices: array<u32>;
@group(2) @binding(4) var<storage, read> vis_pairs: array<vec4<u32>>;
@group(2) @binding(5) var<storage, read> vis_instances: array<GpuMeshletInstance>;
@group(2) @binding(6) var<storage, read> vis_draws: array<VisDrawEntry>;
@group(2) @binding(7) var<storage, read> vis_materials: array<GpuMeshletMaterial>;

fn portable_tile_class_mask(px: vec2<i32>, max_px: vec2<i32>, mat_count: u32) -> u32 {
    let tile_base = vec2<i32>(vec2<u32>(px) & vec2<u32>(0xfffffff0u));
    var mask = 0u;
    for (var dy = 0; dy < 16; dy = dy + 1) {
        let y = tile_base.y + dy;
        if y > max_px.y {
            break;
        }
        for (var dx = 0; dx < 16; dx = dx + 1) {
            let x = tile_base.x + dx;
            if x > max_px.x {
                break;
            }
            let p = textureLoad(vis_tex, vec2<i32>(x, y), 0).r;
            if p != 0u {
                let pidx = (p >> 7u) - 1u;
                let inst_idx = vis_pairs[pidx].z;
                let midx = min(vis_instances[inst_idx].material_index, max(mat_count, 1u) - 1u);
                let cls = min(vis_materials[midx].material_class, 2u);
                mask = mask | (1u << cls);
            }
        }
    }
    return mask;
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
    let base = draw_entry.inst;
    let surf = eval_vis_barycentrics(px, vr_u.viewport.zw, rv0, rv1, rv2, inst, base.uv_transform);

    var v: VertOut;
    v.clip_pos = vec4<f32>(vec2<f32>(px) + vec2<f32>(0.5), surf.clip_z, 1.0);
    v.world_pos = surf.world_pos;
    v.world_normal = surf.world_normal;
    v.uv = surf.uv;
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

    let draw_dbg = u32(draw_entry.debug_flags.x + 0.5);
    let dbg_mode = select(draw_dbg, vr_u.filter_params.z, vr_u.filter_params.z != 0u);
    let tint = vec3<f32>(inst.tint_r, inst.tint_g, inst.tint_b);
    let mat_count = max(vr_u.filter_params.w, 1u);
    let mat_idx = min(inst.material_index, mat_count - 1u);
    let gpu_mat = vis_materials[mat_idx];

    var vis_emissive_rgb = vec3<f32>(0.0);
    var vis_perturbed_n = surf.world_normal;
    var use_perturbed_n = false;

    if dbg_mode == 1u {
        v.color_metallic = vec4<f32>(vis_debug_cluster_rgb(surf.cluster_meta), 0.04);
        v.mat_params = vec4<f32>(0.52, 0.22, 1.0, 0.0);
        v.physical_params = vec4<f32>(0.0, 0.08, 0.0, 1.5);
        v.sheen_params = vec4<f32>(0.0, 0.0, 0.0, 0.5);
        v.emissive_fog_shadow_ao.x = 0.0;
    } else if dbg_mode == 2u {
        v.color_metallic = vec4<f32>(vis_debug_triangle_rgb(local_tri, pair.z, surf), 0.0);
        v.mat_params = vec4<f32>(1.0, 0.0, 1.0, 0.0);
        v.physical_params = vec4<f32>(0.0, 0.08, 0.0, 1.5);
        v.sheen_params = vec4<f32>(0.0, 0.0, 0.0, 0.5);
        v.emissive_fog_shadow_ao.x = -1.0;
    } else if dbg_mode == 3u {
        let tmask = portable_tile_class_mask(px, max_px, mat_count);
        let tile_rgb = vis_debug_material_tile_rgb(px, tmask, gpu_mat.material_class, surf);
        v.color_metallic = vec4<f32>(tile_rgb, 0.0);
        v.mat_params = vec4<f32>(1.0, 0.0, 1.0, 0.0);
        v.physical_params = vec4<f32>(0.0, 0.08, 0.0, 1.5);
        v.sheen_params = vec4<f32>(0.0, 0.0, 0.0, 0.5);
        v.emissive_fog_shadow_ao.x = -1.0;
    } else if draw_entry.debug_flags.y > 0.5 {
        let me = eval_gpu_meshlet_material(gpu_mat, tint, surf);
        v.color_metallic = vec4<f32>(me.albedo, me.metallic);
        v.mat_params = vec4<f32>(me.roughness, base.material_params.y, 1.0, base.material_params.w);
        v.physical_params = vec4<f32>(me.clearcoat, me.clearcoat_roughness, 0.0, me.ior);
        v.sheen_params = base.sheen_params;
        v.emissive_fog_shadow_ao.x = 0.0;
        vis_emissive_rgb = me.emissive_rgb;
        vis_perturbed_n = me.perturbed_normal;
        use_perturbed_n = me.has_perturbed_normal;
    } else {
        v.color_metallic = vec4<f32>(base.color_metallic.rgb * tint, base.color_metallic.a);
        v.mat_params = base.material_params;
        v.physical_params = base.physical_params;
        v.sheen_params = base.sheen_params;
    }

    let front_facing = select(true, surf.signed_area > 0.0, draw_entry.mat_meta.y != 0u);
    var out: VisResolveOut;
    out.color = shade_visbuf_pixel(
        v,
        front_facing,
        vis_emissive_rgb,
        vis_perturbed_n,
        use_perturbed_n,
        surf.dp1,
        surf.dp2,
        surf.duv1,
        surf.duv2,
        surf.curve1,
        surf.curve2,
    );
    out.depth = surf.clip_z;
    return out;
}
"#;

/// GPU compute shader appending surviving non-instanced and instanced clusters into the unified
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
    bases: vec4<u32>,
    ctrl_info: vec4<u32>,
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

/// Patches Relic's standard lit fragment stage into `shade_visbuf_pixel` with explicit analytical
/// partial derivatives, independent linear RGB `vis_emissive_rgb`, and procedural normal support.
pub(super) fn patch_lit_body_for_visbuf(raw_frag: String) -> String {
    debug_assert!(
        raw_frag.contains(") + in.color_metallic.rgb * emissive_sample.rgb * (glow * 1.15);"),
        "expected emissive accumulation term in mesh_fragment_wgsl_custom_samples"
    );
    raw_frag
        .replace(
            "@fragment\nfn fs_main(in: VertOut, @builtin(front_facing) front_facing: bool) -> @location(0) vec4<f32> {",
            "fn shade_visbuf_pixel(\n    in: VertOut,\n    front_facing: bool,\n    vis_emissive_rgb: vec3<f32>,\n    vis_perturbed_n: vec3<f32>,\n    use_perturbed_n: bool,\n    dp1: vec3<f32>,\n    dp2: vec3<f32>,\n    duv1: vec2<f32>,\n    duv2: vec2<f32>,\n    curve1: vec3<f32>,\n    curve2: vec3<f32>,\n) -> vec4<f32> {",
        )
        .replace(
            ") + in.color_metallic.rgb * emissive_sample.rgb * (glow * 1.15);",
            ") + in.color_metallic.rgb * emissive_sample.rgb * (glow * 1.15) + vis_emissive_rgb;",
        )
}

/// Builds the portable fullscreen deferred visibility-buffer PBR resolve WGSL module
/// (`wgpu::Features::empty()` / `wasm32`).
pub(super) fn build_visbuf_resolve_wgsl() -> String {
    let frag_body =
        patch_lit_body_for_visbuf(mesh_fragment_wgsl_custom_samples(true, VISBUF_SAMPLES_WGSL));
    format!(
        "{MESH_COMMON_HEADER_WGSL}\n{VISBUF_TYPES_WGSL}\n{VISBUF_BARY_AND_MAT_WGSL}\n{frag_body}\n{VISBUF_RESOLVE_BINDINGS_AND_ENTRY_WGSL}"
    )
}
