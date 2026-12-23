//! Zero-compute Dual-Tile 16-Bit Vertex Animation Texture (VAT) + Separable Catmull-Rom Bicubic
//! Surface + Analytical Tangent-Derivative WGSL shaders (`wgpu::Features::empty()`).

use crate::mesh::wgsl::{MESH_COMMON_HEADER_WGSL, mesh_fragment_wgsl};

const VAT_BICUBIC_CORE_WGSL: &str = r#"
struct VatUniforms {
    bounds_min_cols: vec4<f32>,
    bounds_ext_rows: vec4<f32>,
};

fn vat_load_valid_knot(tex: texture_2d<f32>, u_vat: VatUniforms, c: i32, r: i32, cols: i32) -> vec3<f32> {
    let hi = textureLoad(tex, vec2<i32>(c, r), 0).xyz;
    let lo = textureLoad(tex, vec2<i32>(c + cols, r), 0).xyz;
    let norm = (hi * 65280.0 + lo * 255.0) * (1.0 / 65535.0);
    return u_vat.bounds_min_cols.xyz + norm * u_vat.bounds_ext_rows.xyz;
}

fn vat_load_col_clamped(tex: texture_2d<f32>, u_vat: VatUniforms, c: i32, r_valid: i32, cols: i32) -> vec3<f32> {
    if c < 0 {
        return 2.0 * vat_load_valid_knot(tex, u_vat, 0, r_valid, cols)
            - vat_load_valid_knot(tex, u_vat, 1, r_valid, cols);
    }
    if c >= cols {
        return 2.0 * vat_load_valid_knot(tex, u_vat, cols - 1, r_valid, cols)
            - vat_load_valid_knot(tex, u_vat, cols - 2, r_valid, cols);
    }
    return vat_load_valid_knot(tex, u_vat, c, r_valid, cols);
}

fn vat_load_knot(tex: texture_2d<f32>, u_vat: VatUniforms, c: i32, r: i32, cols: i32, rows: i32) -> vec3<f32> {
    if r < 0 {
        return 2.0 * vat_load_col_clamped(tex, u_vat, c, 0, cols)
            - vat_load_col_clamped(tex, u_vat, c, 1, cols);
    }
    if r >= rows {
        return 2.0 * vat_load_col_clamped(tex, u_vat, c, rows - 1, cols)
            - vat_load_col_clamped(tex, u_vat, c, rows - 2, cols);
    }
    return vat_load_col_clamped(tex, u_vat, c, r, cols);
}

fn catmull_rom_weights(t: f32) -> array<f32, 4> {
    let t2 = t * t;
    let t3 = t2 * t;
    return array<f32, 4>(
        0.5 * (-t + 2.0 * t2 - t3),
        0.5 * (2.0 - 5.0 * t2 + 3.0 * t3),
        0.5 * (t + 4.0 * t2 - 3.0 * t3),
        0.5 * (-t2 + t3),
    );
}

fn catmull_rom_deriv_weights(t: f32) -> array<f32, 4> {
    let t2 = t * t;
    return array<f32, 4>(
        0.5 * (-1.0 + 4.0 * t - 3.0 * t2),
        0.5 * (-10.0 * t + 9.0 * t2),
        0.5 * (1.0 + 8.0 * t - 9.0 * t2),
        0.5 * (-2.0 * t + 3.0 * t2),
    );
}

struct VatSurfaceSample {
    pos: vec3<f32>,
    normal: vec3<f32>,
};

fn vat_eval_surface(tex: texture_2d<f32>, u_vat: VatUniforms, uv: vec2<f32>) -> VatSurfaceSample {
    let cols = max(i32(u_vat.bounds_min_cols.w + 0.5), 2);
    let rows = max(i32(u_vat.bounds_ext_rows.w + 0.5), 2);
    let gx = clamp(uv.x, 0.0, 1.0) * f32(cols - 1);
    let gy = clamp(uv.y, 0.0, 1.0) * f32(rows - 1);
    let ix = min(i32(floor(gx)), cols - 2);
    let iy = min(i32(floor(gy)), rows - 2);
    let tx = clamp(gx - f32(ix), 0.0, 1.0);
    let ty = clamp(gy - f32(iy), 0.0, 1.0);

    let wx = catmull_rom_weights(tx);
    let dwx = catmull_rom_deriv_weights(tx);
    let wy = catmull_rom_weights(ty);
    let dwy = catmull_rom_deriv_weights(ty);

    var local_pos = vec3<f32>(0.0);
    var dp_du = vec3<f32>(0.0);
    var dp_dv = vec3<f32>(0.0);
    let interior = ix >= 1 && ix <= cols - 3 && iy >= 1 && iy <= rows - 3;

    for (var j: i32 = 0; j < 4; j = j + 1) {
        let r_idx = iy - 1 + j;
        var p0: vec3<f32>;
        var p1: vec3<f32>;
        var p2: vec3<f32>;
        var p3: vec3<f32>;
        if interior {
            p0 = vat_load_valid_knot(tex, u_vat, ix - 1, r_idx, cols);
            p1 = vat_load_valid_knot(tex, u_vat, ix,     r_idx, cols);
            p2 = vat_load_valid_knot(tex, u_vat, ix + 1, r_idx, cols);
            p3 = vat_load_valid_knot(tex, u_vat, ix + 2, r_idx, cols);
        } else {
            p0 = vat_load_knot(tex, u_vat, ix - 1, r_idx, cols, rows);
            p1 = vat_load_knot(tex, u_vat, ix,     r_idx, cols, rows);
            p2 = vat_load_knot(tex, u_vat, ix + 1, r_idx, cols, rows);
            p3 = vat_load_knot(tex, u_vat, ix + 2, r_idx, cols, rows);
        }

        let row_p = wx[0] * p0 + wx[1] * p1 + wx[2] * p2 + wx[3] * p3;
        let row_du = dwx[0] * p0 + dwx[1] * p1 + dwx[2] * p2 + dwx[3] * p3;

        let wy_j = wy[j];
        let dwy_j = dwy[j];
        local_pos += wy_j * row_p;
        dp_du += wy_j * row_du;
        dp_dv += dwy_j * row_p;
    }

    let raw_n = cross(dp_dv, dp_du);
    let n_len2 = dot(raw_n, raw_n);
    let local_n = select(
        vec3<f32>(0.0, 0.0, 1.0),
        raw_n * inverseSqrt(max(n_len2, 1e-12)),
        n_len2 > 1e-12,
    );
    var out: VatSurfaceSample;
    out.pos = local_pos;
    out.normal = local_n;
    return out;
}

fn vat_eval_pos(tex: texture_2d<f32>, u_vat: VatUniforms, uv: vec2<f32>) -> vec3<f32> {
    let cols = max(i32(u_vat.bounds_min_cols.w + 0.5), 2);
    let rows = max(i32(u_vat.bounds_ext_rows.w + 0.5), 2);
    let gx = clamp(uv.x, 0.0, 1.0) * f32(cols - 1);
    let gy = clamp(uv.y, 0.0, 1.0) * f32(rows - 1);
    let ix = min(i32(floor(gx)), cols - 2);
    let iy = min(i32(floor(gy)), rows - 2);
    let tx = clamp(gx - f32(ix), 0.0, 1.0);
    let ty = clamp(gy - f32(iy), 0.0, 1.0);

    let wx = catmull_rom_weights(tx);
    let wy = catmull_rom_weights(ty);
    let interior = ix >= 1 && ix <= cols - 3 && iy >= 1 && iy <= rows - 3;

    var local_pos = vec3<f32>(0.0);
    for (var j: i32 = 0; j < 4; j = j + 1) {
        let r_idx = iy - 1 + j;
        var p0: vec3<f32>;
        var p1: vec3<f32>;
        var p2: vec3<f32>;
        var p3: vec3<f32>;
        if interior {
            p0 = vat_load_valid_knot(tex, u_vat, ix - 1, r_idx, cols);
            p1 = vat_load_valid_knot(tex, u_vat, ix,     r_idx, cols);
            p2 = vat_load_valid_knot(tex, u_vat, ix + 1, r_idx, cols);
            p3 = vat_load_valid_knot(tex, u_vat, ix + 2, r_idx, cols);
        } else {
            p0 = vat_load_knot(tex, u_vat, ix - 1, r_idx, cols, rows);
            p1 = vat_load_knot(tex, u_vat, ix,     r_idx, cols, rows);
            p2 = vat_load_knot(tex, u_vat, ix + 1, r_idx, cols, rows);
            p3 = vat_load_knot(tex, u_vat, ix + 2, r_idx, cols, rows);
        }
        let row_p = wx[0] * p0 + wx[1] * p1 + wx[2] * p2 + wx[3] * p3;
        local_pos += wy[j] * row_p;
    }
    return local_pos;
}
"#;

const VAT_BILINEAR_CORE_WGSL: &str = r#"
struct VatUniforms {
    bounds_min_cols: vec4<f32>,
    bounds_ext_rows: vec4<f32>,
};

struct VatSurfaceSample {
    pos: vec3<f32>,
    normal: vec3<f32>,
};

fn vat_load_valid_knot(tex: texture_2d<f32>, u_vat: VatUniforms, c: i32, r: i32, cols: i32) -> vec3<f32> {
    let hi = textureLoad(tex, vec2<i32>(c, r), 0).xyz;
    let lo = textureLoad(tex, vec2<i32>(c + cols, r), 0).xyz;
    let norm = (hi * 65280.0 + lo * 255.0) * (1.0 / 65535.0);
    return u_vat.bounds_min_cols.xyz + norm * u_vat.bounds_ext_rows.xyz;
}

fn vat_eval_surface(tex: texture_2d<f32>, u_vat: VatUniforms, uv: vec2<f32>) -> VatSurfaceSample {
    let cols = max(i32(u_vat.bounds_min_cols.w + 0.5), 2);
    let rows = max(i32(u_vat.bounds_ext_rows.w + 0.5), 2);
    let gx = clamp(uv.x, 0.0, 1.0) * f32(cols - 1);
    let gy = clamp(uv.y, 0.0, 1.0) * f32(rows - 1);
    let ix = min(i32(floor(gx)), cols - 2);
    let iy = min(i32(floor(gy)), rows - 2);
    let tx = clamp(gx - f32(ix), 0.0, 1.0);
    let ty = clamp(gy - f32(iy), 0.0, 1.0);

    let p00 = vat_load_valid_knot(tex, u_vat, ix,     iy,     cols);
    let p10 = vat_load_valid_knot(tex, u_vat, ix + 1, iy,     cols);
    let p01 = vat_load_valid_knot(tex, u_vat, ix,     iy + 1, cols);
    let p11 = vat_load_valid_knot(tex, u_vat, ix + 1, iy + 1, cols);

    let top = mix(p00, p10, tx);
    let bot = mix(p01, p11, tx);
    let dp_du = mix(p10 - p00, p11 - p01, ty);
    let dp_dv = bot - top;

    let raw_n = cross(dp_dv, dp_du);
    let n_len2 = dot(raw_n, raw_n);
    let local_n = select(
        vec3<f32>(0.0, 0.0, 1.0),
        raw_n * inverseSqrt(max(n_len2, 1e-12)),
        n_len2 > 1e-12,
    );
    var out: VatSurfaceSample;
    out.pos = mix(top, bot, ty);
    out.normal = local_n;
    return out;
}

fn vat_eval_pos(tex: texture_2d<f32>, u_vat: VatUniforms, uv: vec2<f32>) -> vec3<f32> {
    let cols = max(i32(u_vat.bounds_min_cols.w + 0.5), 2);
    let rows = max(i32(u_vat.bounds_ext_rows.w + 0.5), 2);
    let gx = clamp(uv.x, 0.0, 1.0) * f32(cols - 1);
    let gy = clamp(uv.y, 0.0, 1.0) * f32(rows - 1);
    let ix = min(i32(floor(gx)), cols - 2);
    let iy = min(i32(floor(gy)), rows - 2);
    let tx = clamp(gx - f32(ix), 0.0, 1.0);
    let ty = clamp(gy - f32(iy), 0.0, 1.0);

    let p00 = vat_load_valid_knot(tex, u_vat, ix,     iy,     cols);
    let p10 = vat_load_valid_knot(tex, u_vat, ix + 1, iy,     cols);
    let p01 = vat_load_valid_knot(tex, u_vat, ix,     iy + 1, cols);
    let p11 = vat_load_valid_knot(tex, u_vat, ix + 1, iy + 1, cols);
    return mix(mix(p00, p10, tx), mix(p01, p11, tx), ty);
}
"#;

const VAT_MAIN_VERTEX_WGSL: &str = r#"
@group(2) @binding(0) var<uniform> vat_u: VatUniforms;
@group(2) @binding(1) var vat_tex: texture_2d<f32>;

struct VatVertIn {
    @location(0) uv: vec2<f32>,
    @location(3) inst_pos_emissive: vec4<f32>,
    @location(4) inst_scale_fog: vec4<f32>,
    @location(5) inst_rot: vec4<f32>,
    @location(6) inst_color_metallic: vec4<f32>,
    @location(7) inst_material: vec4<f32>,
    @location(8) inst_uv_transform: vec4<f32>,
    @location(9) inst_shadow_flags: vec4<f32>,
    @location(10) inst_physical: vec4<f32>,
    @location(11) inst_sheen: vec4<f32>,
    @location(12) inst_volume_iridescence: vec4<f32>,
    @location(13) inst_aniso_film: vec4<f32>,
    @location(14) inst_lightmap: vec4<f32>,
    @location(15) lightmap_uv: vec2<f32>,
};

@vertex
fn vs_main(v: VatVertIn) -> VertOut {
    let surf = vat_eval_surface(vat_tex, vat_u, v.uv);
    let scaled = surf.pos * v.inst_scale_fog.xyz;
    let world_pos = v.inst_pos_emissive.xyz + quat_rotate(v.inst_rot, scaled);
    let safe_scale = max(abs(v.inst_scale_fog.xyz), vec3<f32>(1e-5));
    let world_normal = normalize(quat_rotate(v.inst_rot, surf.normal / safe_scale));

    var out: VertOut;
    out.clip_pos = u.view_proj * vec4<f32>(world_pos, 1.0);
    out.world_pos = world_pos;
    out.world_normal = world_normal;
    out.color_metallic = v.inst_color_metallic;
    out.uv = v.uv * v.inst_uv_transform.xy + v.inst_uv_transform.zw;
    out.emissive_fog_shadow_ao = vec4<f32>(
        v.inst_pos_emissive.w,
        v.inst_scale_fog.w,
        v.inst_shadow_flags.x,
        v.inst_shadow_flags.y,
    );
    out.mat_params = v.inst_material;
    out.physical_params = v.inst_physical;
    out.sheen_params = v.inst_sheen;
    out.cutoff_thickness = vec2<f32>(v.inst_shadow_flags.z, v.inst_shadow_flags.w);
    out.volume_iridescence = v.inst_volume_iridescence;
    out.aniso_film = v.inst_aniso_film;
    out.lightmap_uv = lightmap_atlas_uv(v.lightmap_uv, v.inst_lightmap);
    return out;
}
"#;

const VAT_AUX_STAGE_WGSL: &str = r#"
struct LightProjUniforms {
    view_proj: mat4x4<f32>,
};

@group(0) @binding(0) var<uniform> proj_u: LightProjUniforms;
@group(1) @binding(0) var<uniform> vat_u: VatUniforms;
@group(1) @binding(1) var vat_tex: texture_2d<f32>;

struct VatAuxVertIn {
    @location(0) uv: vec2<f32>,
    @location(3) inst_pos_emissive: vec4<f32>,
    @location(4) inst_scale_fog: vec4<f32>,
    @location(5) inst_rot: vec4<f32>,
};

fn quat_rotate_aux(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

@vertex
fn vs_aux(v: VatAuxVertIn) -> @builtin(position) vec4<f32> {
    let local_pos = vat_eval_pos(vat_tex, vat_u, v.uv);
    let scaled = local_pos * v.inst_scale_fog.xyz;
    let world_pos = v.inst_pos_emissive.xyz + quat_rotate_aux(v.inst_rot, scaled);
    return proj_u.view_proj * vec4<f32>(world_pos, 1.0);
}

@fragment
fn fs_outline_mask() -> @location(0) vec4<f32> {
    return vec4<f32>(1.0, 0.0, 0.0, 1.0);
}
"#;

fn vat_core_wgsl(bilinear: bool) -> &'static str {
    if bilinear {
        VAT_BILINEAR_CORE_WGSL
    } else {
        VAT_BICUBIC_CORE_WGSL
    }
}

pub(super) fn build_vat_pbr_wgsl(coverage: bool, bilinear: bool) -> String {
    format!(
        "{MESH_COMMON_HEADER_WGSL}\n{}\n{VAT_MAIN_VERTEX_WGSL}\n{}",
        vat_core_wgsl(bilinear),
        mesh_fragment_wgsl(coverage)
    )
}

pub(super) fn build_vat_aux_wgsl(bilinear: bool) -> String {
    format!("{}\n{VAT_AUX_STAGE_WGSL}", vat_core_wgsl(bilinear))
}

const VAT_OCTA_STAGE_WGSL: &str = r#"
struct OctaLightUniforms {
    light_pos_inv_far: vec4<f32>,
    hemi_params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> light: OctaLightUniforms;
@group(1) @binding(0) var<uniform> vat_u: VatUniforms;
@group(1) @binding(1) var vat_tex: texture_2d<f32>;

struct VatAuxVertIn {
    @location(0) uv: vec2<f32>,
    @location(3) inst_pos_emissive: vec4<f32>,
    @location(4) inst_scale_fog: vec4<f32>,
    @location(5) inst_rot: vec4<f32>,
};

struct OctaVertOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) rel_pos: vec3<f32>,
};

fn quat_rotate_aux(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

@vertex
fn vs_octa(v: VatAuxVertIn) -> OctaVertOut {
    let local_pos = vat_eval_pos(vat_tex, vat_u, v.uv);
    let scaled = local_pos * v.inst_scale_fog.xyz;
    let world_pos = v.inst_pos_emissive.xyz + quat_rotate_aux(v.inst_rot, scaled);
    let rel = world_pos - light.light_pos_inv_far.xyz;
    let hemi = light.hemi_params.x;
    let h = vec3<f32>(rel.x * hemi, rel.y, rel.z * hemi);
    let hw = abs(h.x) + abs(h.y) + h.z;
    var out: OctaVertOut;
    out.clip_pos = vec4<f32>(h.x + h.y, h.x - h.y, 0.5 * hw, hw);
    out.rel_pos = rel;
    return out;
}

@fragment
fn fs_octa(in: OctaVertOut) -> @builtin(frag_depth) f32 {
    let dist = length(in.rel_pos);
    if in.rel_pos.z * light.hemi_params.x < -0.35 * dist {
        discard;
    }
    return clamp(dist * light.light_pos_inv_far.w, 0.0, 1.0);
}
"#;

pub(super) fn build_vat_octa_wgsl(bilinear: bool) -> String {
    format!("{}\n{VAT_OCTA_STAGE_WGSL}", vat_core_wgsl(bilinear))
}
