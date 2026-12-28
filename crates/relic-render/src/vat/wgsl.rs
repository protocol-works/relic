//! Zero-compute Dual-Tile 16-Bit Vertex Animation Texture (VAT) + Separable Catmull-Rom Bicubic
//! Surface + Analytical Tangent-Derivative WGSL shaders (`wgpu::Features::empty()`).

use crate::light_clusters::MeshShaderCaps;
use crate::mesh::lean_wgsl::{
    build_lean_textured_mesh_wgsl_with, build_lean_untextured_mesh_wgsl_with,
};
use crate::mesh::wgsl::{MESH_COMMON_HEADER_WGSL, mesh_fragment_wgsl, mesh_fragment_wgsl_mode};

use super::VatFragmentProfile;

const VAT_BICUBIC_CORE_WGSL: &str = r#"
struct VatUniforms {
    bounds_min_cols: vec4<f32>,
    bounds_ext_rows: vec4<f32>,
};

fn vat_load_valid_raw(tex: texture_2d<f32>, c: i32, r: i32, cols: i32) -> vec3<f32> {
    let hi = textureLoad(tex, vec2<i32>(c, r), 0).xyz;
    let lo = textureLoad(tex, vec2<i32>(c + cols, r), 0).xyz;
    return hi * 256.0 + lo;
}

fn vat_load_col_clamped_raw(tex: texture_2d<f32>, c: i32, r_valid: i32, cols: i32) -> vec3<f32> {
    if c < 0 {
        return 2.0 * vat_load_valid_raw(tex, 0, r_valid, cols)
            - vat_load_valid_raw(tex, 1, r_valid, cols);
    }
    if c >= cols {
        return 2.0 * vat_load_valid_raw(tex, cols - 1, r_valid, cols)
            - vat_load_valid_raw(tex, cols - 2, r_valid, cols);
    }
    return vat_load_valid_raw(tex, c, r_valid, cols);
}

fn vat_load_knot_raw(tex: texture_2d<f32>, c: i32, r: i32, cols: i32, rows: i32) -> vec3<f32> {
    if r < 0 {
        return 2.0 * vat_load_col_clamped_raw(tex, c, 0, cols)
            - vat_load_col_clamped_raw(tex, c, 1, cols);
    }
    if r >= rows {
        return 2.0 * vat_load_col_clamped_raw(tex, c, rows - 1, cols)
            - vat_load_col_clamped_raw(tex, c, rows - 2, cols);
    }
    return vat_load_col_clamped_raw(tex, c, r, cols);
}

fn catmull_rom_weights(t: f32) -> vec4<f32> {
    let t2 = t * t;
    let t3 = t2 * t;
    return 0.5 * vec4<f32>(
        -t + 2.0 * t2 - t3,
        2.0 - 5.0 * t2 + 3.0 * t3,
        t + 4.0 * t2 - 3.0 * t3,
        -t2 + t3,
    );
}

fn catmull_rom_deriv_weights(t: f32) -> vec4<f32> {
    let t2 = t * t;
    return 0.5 * vec4<f32>(
        -1.0 + 4.0 * t - 3.0 * t2,
        -10.0 * t + 9.0 * t2,
        1.0 + 8.0 * t - 9.0 * t2,
        -2.0 * t + 3.0 * t2,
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

    var raw_pos = vec3<f32>(0.0);
    var raw_du = vec3<f32>(0.0);
    var raw_dv = vec3<f32>(0.0);
    let interior = ix >= 1 && ix <= cols - 3 && iy >= 1 && iy <= rows - 3;

    if interior {
        let r0 = iy - 1;
        let p00 = vat_load_valid_raw(tex, ix - 1, r0, cols);
        let p01 = vat_load_valid_raw(tex, ix,     r0, cols);
        let p02 = vat_load_valid_raw(tex, ix + 1, r0, cols);
        let p03 = vat_load_valid_raw(tex, ix + 2, r0, cols);
        let row0_p = wx.x * p00 + wx.y * p01 + wx.z * p02 + wx.w * p03;
        let row0_du = dwx.x * p00 + dwx.y * p01 + dwx.z * p02 + dwx.w * p03;

        let p10 = vat_load_valid_raw(tex, ix - 1, iy, cols);
        let p11 = vat_load_valid_raw(tex, ix,     iy, cols);
        let p12 = vat_load_valid_raw(tex, ix + 1, iy, cols);
        let p13 = vat_load_valid_raw(tex, ix + 2, iy, cols);
        let row1_p = wx.x * p10 + wx.y * p11 + wx.z * p12 + wx.w * p13;
        let row1_du = dwx.x * p10 + dwx.y * p11 + dwx.z * p12 + dwx.w * p13;

        let r2 = iy + 1;
        let p20 = vat_load_valid_raw(tex, ix - 1, r2, cols);
        let p21 = vat_load_valid_raw(tex, ix,     r2, cols);
        let p22 = vat_load_valid_raw(tex, ix + 1, r2, cols);
        let p23 = vat_load_valid_raw(tex, ix + 2, r2, cols);
        let row2_p = wx.x * p20 + wx.y * p21 + wx.z * p22 + wx.w * p23;
        let row2_du = dwx.x * p20 + dwx.y * p21 + dwx.z * p22 + dwx.w * p23;

        let r3 = iy + 2;
        let p30 = vat_load_valid_raw(tex, ix - 1, r3, cols);
        let p31 = vat_load_valid_raw(tex, ix,     r3, cols);
        let p32 = vat_load_valid_raw(tex, ix + 1, r3, cols);
        let p33 = vat_load_valid_raw(tex, ix + 2, r3, cols);
        let row3_p = wx.x * p30 + wx.y * p31 + wx.z * p32 + wx.w * p33;
        let row3_du = dwx.x * p30 + dwx.y * p31 + dwx.z * p32 + dwx.w * p33;

        raw_pos = wy.x * row0_p + wy.y * row1_p + wy.z * row2_p + wy.w * row3_p;
        raw_du = wy.x * row0_du + wy.y * row1_du + wy.z * row2_du + wy.w * row3_du;
        raw_dv = dwy.x * row0_p + dwy.y * row1_p + dwy.z * row2_p + dwy.w * row3_p;
    } else {
        for (var j: i32 = 0; j < 4; j = j + 1) {
            let r_idx = iy - 1 + j;
            let p0 = vat_load_knot_raw(tex, ix - 1, r_idx, cols, rows);
            let p1 = vat_load_knot_raw(tex, ix,     r_idx, cols, rows);
            let p2 = vat_load_knot_raw(tex, ix + 1, r_idx, cols, rows);
            let p3 = vat_load_knot_raw(tex, ix + 2, r_idx, cols, rows);

            let row_p = wx.x * p0 + wx.y * p1 + wx.z * p2 + wx.w * p3;
            let row_du = dwx.x * p0 + dwx.y * p1 + dwx.z * p2 + dwx.w * p3;

            let wy_j = wy[j];
            let dwy_j = dwy[j];
            raw_pos += wy_j * row_p;
            raw_du += wy_j * row_du;
            raw_dv += dwy_j * row_p;
        }
    }

    let ext = u_vat.bounds_ext_rows.xyz;
    let local_pos = u_vat.bounds_min_cols.xyz + raw_pos * (ext * (1.0 / 257.0));
    let dp_du = raw_du * ext;
    let dp_dv = raw_dv * ext;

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

    var raw_pos = vec3<f32>(0.0);
    if interior {
        let r0 = iy - 1;
        let row0 = wx.x * vat_load_valid_raw(tex, ix - 1, r0, cols)
            + wx.y * vat_load_valid_raw(tex, ix,     r0, cols)
            + wx.z * vat_load_valid_raw(tex, ix + 1, r0, cols)
            + wx.w * vat_load_valid_raw(tex, ix + 2, r0, cols);
        let row1 = wx.x * vat_load_valid_raw(tex, ix - 1, iy, cols)
            + wx.y * vat_load_valid_raw(tex, ix,     iy, cols)
            + wx.z * vat_load_valid_raw(tex, ix + 1, iy, cols)
            + wx.w * vat_load_valid_raw(tex, ix + 2, iy, cols);
        let r2 = iy + 1;
        let row2 = wx.x * vat_load_valid_raw(tex, ix - 1, r2, cols)
            + wx.y * vat_load_valid_raw(tex, ix,     r2, cols)
            + wx.z * vat_load_valid_raw(tex, ix + 1, r2, cols)
            + wx.w * vat_load_valid_raw(tex, ix + 2, r2, cols);
        let r3 = iy + 2;
        let row3 = wx.x * vat_load_valid_raw(tex, ix - 1, r3, cols)
            + wx.y * vat_load_valid_raw(tex, ix,     r3, cols)
            + wx.z * vat_load_valid_raw(tex, ix + 1, r3, cols)
            + wx.w * vat_load_valid_raw(tex, ix + 2, r3, cols);
        raw_pos = wy.x * row0 + wy.y * row1 + wy.z * row2 + wy.w * row3;
    } else {
        for (var j: i32 = 0; j < 4; j = j + 1) {
            let r_idx = iy - 1 + j;
            let p0 = vat_load_knot_raw(tex, ix - 1, r_idx, cols, rows);
            let p1 = vat_load_knot_raw(tex, ix,     r_idx, cols, rows);
            let p2 = vat_load_knot_raw(tex, ix + 1, r_idx, cols, rows);
            let p3 = vat_load_knot_raw(tex, ix + 2, r_idx, cols, rows);
            let row_p = wx.x * p0 + wx.y * p1 + wx.z * p2 + wx.w * p3;
            raw_pos += wy[j] * row_p;
        }
    }
    return u_vat.bounds_min_cols.xyz + raw_pos * (u_vat.bounds_ext_rows.xyz * (1.0 / 257.0));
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

fn vat_load_valid_raw(tex: texture_2d<f32>, c: i32, r: i32, cols: i32) -> vec3<f32> {
    let hi = textureLoad(tex, vec2<i32>(c, r), 0).xyz;
    let lo = textureLoad(tex, vec2<i32>(c + cols, r), 0).xyz;
    return hi * 256.0 + lo;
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

    let p00 = vat_load_valid_raw(tex, ix,     iy,     cols);
    let p10 = vat_load_valid_raw(tex, ix + 1, iy,     cols);
    let p01 = vat_load_valid_raw(tex, ix,     iy + 1, cols);
    let p11 = vat_load_valid_raw(tex, ix + 1, iy + 1, cols);

    let top = mix(p00, p10, tx);
    let bot = mix(p01, p11, tx);
    let ext = u_vat.bounds_ext_rows.xyz;
    let dp_du = mix(p10 - p00, p11 - p01, ty) * ext;
    let dp_dv = (bot - top) * ext;

    let raw_n = cross(dp_dv, dp_du);
    let n_len2 = dot(raw_n, raw_n);
    let local_n = select(
        vec3<f32>(0.0, 0.0, 1.0),
        raw_n * inverseSqrt(max(n_len2, 1e-12)),
        n_len2 > 1e-12,
    );
    var out: VatSurfaceSample;
    out.pos = u_vat.bounds_min_cols.xyz + mix(top, bot, ty) * (ext * (1.0 / 257.0));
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

    let p00 = vat_load_valid_raw(tex, ix,     iy,     cols);
    let p10 = vat_load_valid_raw(tex, ix + 1, iy,     cols);
    let p01 = vat_load_valid_raw(tex, ix,     iy + 1, cols);
    let p11 = vat_load_valid_raw(tex, ix + 1, iy + 1, cols);
    let raw_pos = mix(mix(p00, p10, tx), mix(p01, p11, tx), ty);
    return u_vat.bounds_min_cols.xyz + raw_pos * (u_vat.bounds_ext_rows.xyz * (1.0 / 257.0));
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

const VAT_LEAN_UNTEXTURED_VERT_IN_WGSL: &str = r#"
@group(1) @binding(0) var<uniform> vat_u: VatUniforms;
@group(1) @binding(1) var vat_tex: texture_2d<f32>;

struct VertIn {
    @location(0) uv: vec2<f32>,
    @location(3) inst_pos_emissive: vec4<f32>,
    @location(4) inst_scale_fog: vec4<f32>,
    @location(5) inst_rot: vec4<f32>,
    @location(6) inst_color_metallic: vec4<f32>,
    @location(7) inst_material: vec4<f32>,
    @location(8) inst_uv_transform: vec4<f32>,
    @location(9) inst_shadow_flags: vec4<f32>,
};
"#;

const VAT_LEAN_UNTEXTURED_VS_MAIN_WGSL: &str = r#"@vertex
fn vs_main(v: VertIn) -> VertOut {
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
    out.emissive_fog_shadow_ao = vec3<f32>(
        v.inst_pos_emissive.w,
        v.inst_scale_fog.w,
        v.inst_shadow_flags.x,
    );
    out.mat_params = v.inst_material.xyz;
    return out;
}"#;

const VAT_LEAN_TEXTURED_VERT_IN_WGSL: &str = r#"
@group(2) @binding(0) var<uniform> vat_u: VatUniforms;
@group(2) @binding(1) var vat_tex: texture_2d<f32>;

struct VertIn {
    @location(0) uv: vec2<f32>,
    @location(3) inst_pos_emissive: vec4<f32>,
    @location(4) inst_scale_fog: vec4<f32>,
    @location(5) inst_rot: vec4<f32>,
    @location(6) inst_color_metallic: vec4<f32>,
    @location(7) inst_material: vec4<f32>,
    @location(8) inst_uv_transform: vec4<f32>,
    @location(9) inst_shadow_flags: vec4<f32>,
    @location(14) inst_lightmap: vec4<f32>,
    @location(15) lightmap_uv: vec2<f32>,
};
"#;

const VAT_LEAN_TEXTURED_SOLID_VS_MAIN_WGSL: &str = r#"@vertex
fn vs_main(v: VertIn) -> VertOut {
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
    out.lightmap_uv = lightmap_atlas_uv(v.lightmap_uv, v.inst_lightmap);
    return out;
}"#;

const VAT_LEAN_TEXTURED_VS_MAIN_WGSL: &str = r#"@vertex
fn vs_main(v: VertIn) -> VertOut {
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
    out.packed_cutoff = v.inst_shadow_flags.z;
    out.lightmap_uv = lightmap_atlas_uv(v.lightmap_uv, v.inst_lightmap);
    return out;
}"#;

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

/// Replaces `struct VertIn { ... };` and `@vertex fn vs_main(v: VertIn) -> VertOut { ... }` in a
/// lean mesh WGSL module with the VAT surface evaluator and VAT vertex stage, keeping `VertOut`
/// and the lean fragment shader intact.
fn splice_vat_into_lean_wgsl(
    base_wgsl: &str,
    vat_core: &str,
    vat_vert_in: &str,
    vat_vs_main: &str,
) -> String {
    let Some(vi_start) = base_wgsl.find("struct VertIn {") else {
        return base_wgsl.to_owned();
    };
    let Some(vo_rel) = base_wgsl[vi_start..].find("struct VertOut {") else {
        return base_wgsl.to_owned();
    };
    let vo_start = vi_start + vo_rel;
    let Some(vs_rel) = base_wgsl[vo_start..].find("@vertex\nfn vs_main(v: VertIn) -> VertOut {")
    else {
        return base_wgsl.to_owned();
    };
    let vs_start = vo_start + vs_rel;
    let Some(vs_end_rel) = base_wgsl[vs_start..].find("return out;\n}") else {
        return base_wgsl.to_owned();
    };
    let vs_end = vs_start + vs_end_rel + "return out;\n}".len();

    let mut out = String::with_capacity(
        base_wgsl.len() + vat_core.len() + vat_vert_in.len() + vat_vs_main.len(),
    );
    out.push_str(&base_wgsl[..vi_start]);
    out.push_str(vat_core);
    out.push('\n');
    out.push_str(vat_vert_in);
    out.push('\n');
    out.push_str(&base_wgsl[vo_start..vs_start]);
    out.push_str(vat_vs_main);
    out.push_str(&base_wgsl[vs_end..]);
    out
}

pub(super) fn build_vat_pbr_wgsl(
    profile: VatFragmentProfile,
    coverage: bool,
    bilinear: bool,
) -> String {
    let core = vat_core_wgsl(bilinear);
    match profile {
        VatFragmentProfile::LeanUntextured => {
            let base = build_lean_untextured_mesh_wgsl_with(true, MeshShaderCaps::default());
            splice_vat_into_lean_wgsl(
                &base,
                core,
                VAT_LEAN_UNTEXTURED_VERT_IN_WGSL,
                VAT_LEAN_UNTEXTURED_VS_MAIN_WGSL,
            )
        }
        VatFragmentProfile::LeanTexturedSolid => {
            let base = build_lean_textured_mesh_wgsl_with(true, false, MeshShaderCaps::default());
            splice_vat_into_lean_wgsl(
                &base,
                core,
                VAT_LEAN_TEXTURED_VERT_IN_WGSL,
                VAT_LEAN_TEXTURED_SOLID_VS_MAIN_WGSL,
            )
        }
        VatFragmentProfile::LeanTextured => {
            let base =
                build_lean_textured_mesh_wgsl_with(false, coverage, MeshShaderCaps::default());
            splice_vat_into_lean_wgsl(
                &base,
                core,
                VAT_LEAN_TEXTURED_VERT_IN_WGSL,
                VAT_LEAN_TEXTURED_VS_MAIN_WGSL,
            )
        }
        VatFragmentProfile::FullPhysicalSolid => format!(
            "{MESH_COMMON_HEADER_WGSL}\n{core}\n{VAT_MAIN_VERTEX_WGSL}\n{}",
            mesh_fragment_wgsl_mode(true, false, false)
        ),
        VatFragmentProfile::FullPhysical => format!(
            "{MESH_COMMON_HEADER_WGSL}\n{core}\n{VAT_MAIN_VERTEX_WGSL}\n{}",
            mesh_fragment_wgsl(coverage)
        ),
    }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lean_and_solid_vat_shaders_splice_cleanly_without_discard() {
        for bilinear in [false, true] {
            let lu = build_vat_pbr_wgsl(VatFragmentProfile::LeanUntextured, false, bilinear);
            assert!(lu.contains("fn vat_eval_surface"));
            assert!(lu.contains("@group(1) @binding(0) var<uniform> vat_u: VatUniforms;"));
            assert!(!lu.contains("decode_oct_normal(v.normal_oct)"));
            assert!(
                !lu.contains("discard;"),
                "LeanUntextured must omit discard for Early-Z"
            );

            let lts = build_vat_pbr_wgsl(VatFragmentProfile::LeanTexturedSolid, false, bilinear);
            assert!(lts.contains("fn vat_eval_surface"));
            assert!(lts.contains("@group(2) @binding(0) var<uniform> vat_u: VatUniforms;"));
            assert!(!lts.contains("decode_oct_normal(v.normal_oct)"));
            assert!(
                !lts.contains("discard;"),
                "LeanTexturedSolid must omit discard for Early-Z"
            );

            let lt = build_vat_pbr_wgsl(VatFragmentProfile::LeanTextured, false, bilinear);
            assert!(lt.contains("fn vat_eval_surface"));
            assert!(lt.contains("out.packed_cutoff = v.inst_shadow_flags.z;"));

            let fps = build_vat_pbr_wgsl(VatFragmentProfile::FullPhysicalSolid, false, bilinear);
            assert!(
                !fps.contains("discard;"),
                "FullPhysicalSolid must omit discard for Early-Z"
            );
        }
    }
}
