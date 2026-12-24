//! Half-precision (`enable f16;`) WGSL variants for the SSAO trace, separable bilateral blur,
//! and temporal accumulation passes (`wgpu::Features::SHADER_F16`).
//!
//! Keeps all depth values, linear view-Z reconstruction, and texture coordinates strictly in
//! `f32`, while running tangent-frame basis math, occlusion smoothstep accumulation, bilateral
//! `exp2` weights, and temporal 3×3 neighborhood clamping in `f16`.

macro_rules! ao_depth_pack_f16_wgsl {
    () => {
        r#"
fn ao_with_depth(ao: f32, depth: f32) -> vec4<f32> {
    let bits = min(u32(clamp(depth, 0.0, 1.0) * 16777216.0), 16777215u);
    let channels = vec3<u32>(bits >> 16u, (bits >> 8u) & 255u, bits & 255u);
    return vec4<f32>(ao, vec3<f32>(channels) / 255.0);
}

fn unpack_depth(texel: vec4<f32>) -> f32 {
    let channels = floor(texel.gba * 255.0 + vec3<f32>(0.5));
    return dot(channels, vec3<f32>(1.0 / 256.0, 1.0 / 65536.0, 1.0 / 16777216.0));
}
"#
    };
}

pub(in crate::post) const SSAO_BODY_F16_WGSL: &str = concat!(
    ao_depth_pack_f16_wgsl!(),
    r#"
struct SsaoUniforms {
    proj: mat4x4<f32>,
    inv_proj: mat4x4<f32>,
    prev_proj: mat4x4<f32>,
    cur_to_prev_view: mat4x4<f32>,
    viewport: vec4<f32>,
    params: vec4<f32>,
    ao_dims: vec4<f32>,
    temporal: vec4<f32>,
    prev_depth_proj: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: SsaoUniforms;
@group(0) @binding(2) var depth_pyr_tex: texture_2d<f32>;

const KERNEL_NEAR_H: vec3<f16> = vec3<f16>(0.044h, 0.000h, 0.125h);

fn px_to_uv(px: vec2<i32>) -> vec2<f32> {
    return (vec2<f32>(px) + vec2<f32>(0.5)) * u.viewport.zw;
}

fn reconstruct_view_pos(uv: vec2<f32>, depth: f32) -> vec3<f32> {
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0);
    let v = u.inv_proj * ndc;
    return v.xyz / max(v.w, 1e-6);
}

fn has_oblique_ssao() -> bool {
    return (abs(u.inv_proj[0].z) + abs(u.inv_proj[1].z) + abs(u.inv_proj[0].w) + abs(u.inv_proj[1].w)) > 1e-7;
}

fn reconstruct_view_z_fast(px: vec2<i32>, depth: f32, oblique: bool) -> f32 {
    if !oblique {
        let vz = depth * u.inv_proj[2].z + u.inv_proj[3].z;
        let vw = depth * u.inv_proj[2].w + u.inv_proj[3].w;
        return vz / max(vw, 1e-6);
    }
    let uv = px_to_uv(px);
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0);
    let vz = dot(vec4<f32>(u.inv_proj[0].z, u.inv_proj[1].z, u.inv_proj[2].z, u.inv_proj[3].z), ndc);
    let vw = dot(vec4<f32>(u.inv_proj[0].w, u.inv_proj[1].w, u.inv_proj[2].w, u.inv_proj[3].w), ndc);
    return vz / max(vw, 1e-6);
}

fn reconstruct_view_pos_fast(
    px: vec2<i32>,
    depth: f32,
    oblique: bool,
    px_scale: vec2<f32>,
    px_bias: vec2<f32>,
    p2_xy: vec2<f32>,
    p3_xy: vec2<f32>,
) -> vec3<f32> {
    if !oblique {
        let z = (depth * u.inv_proj[2].z + u.inv_proj[3].z)
            / max(depth * u.inv_proj[2].w + u.inv_proj[3].w, 1e-6);
        let cw = z * u.proj[2].w + u.proj[3].w;
        let xy = (vec2<f32>(px) * px_scale + px_bias) * cw - z * p2_xy - p3_xy;
        return vec3<f32>(xy, z);
    }
    return reconstruct_view_pos(px_to_uv(px), depth);
}

fn accum_pyr_tap_h(
    k: vec3<f16>,
    p_c: vec3<f32>,
    n_f: vec3<f32>,
    t_r: vec3<f16>,
    b_r: vec3<f16>,
    n_r: vec3<f16>,
    px: vec2<i32>,
    ao_center: vec2<f32>,
    ao_dims_f: vec2<f32>,
    ao_to_vp: vec2<f32>,
    same_res: bool,
    max_ao_i: vec2<i32>,
    max_vp_i: vec2<i32>,
    pyr0_dims: vec2<i32>,
    max_pyr_mip: i32,
    radius: f32,
    eff_bias: f32,
    proj_ao_s: vec2<f32>,
    proj_ao_2: vec2<f32>,
    proj_ao_3: vec2<f32>,
    px_scale: vec2<f32>,
    px_bias: vec2<f32>,
    p2_xy: vec2<f32>,
    p3_xy: vec2<f32>,
    p23: f32,
    p33: f32,
) -> f16 {
    let sample_pos = p_c + vec3<f32>(t_r * k.x + b_r * k.y + n_r * k.z);
    let clip_w = sample_pos.z * p23 + p33;
    if clip_w <= 1e-5 {
        return 0.0h;
    }
    let s_ao = (sample_pos.xy * proj_ao_s + sample_pos.z * proj_ao_2 + proj_ao_3) * (1.0 / clip_w);
    if s_ao.x < 0.0 || s_ao.x > ao_dims_f.x || s_ao.y < 0.0 || s_ao.y > ao_dims_f.y {
        return 0.0h;
    }
    let d_ao = abs(s_ao - ao_center);
    let dist_ao_px = max(d_ao.x, d_ao.y);
    let raw_mip = select(
        select(0, 1, dist_ao_px >= 18.0),
        select(2, 3, dist_ao_px >= 78.0),
        dist_ao_px >= 38.0,
    );
    let mip = min(raw_mip, max_pyr_mip);
    let shift = vec2<u32>(u32(mip));
    let mip_max = max((pyr0_dims >> shift) - vec2<i32>(1), vec2<i32>(0));
    let inv_step_ao = f32(8u >> u32(mip)) * 0.0625;
    let s_mip_px = min(
        vec2<i32>((s_ao - vec2<f32>(0.5)) * inv_step_ao + vec2<f32>(0.5)),
        mip_max,
    );
    let orig_ao_px = min((s_mip_px << shift) * 2, max_ao_i);
    var s_px = orig_ao_px;
    if !same_res {
        s_px = clamp(
            vec2<i32>((vec2<f32>(orig_ao_px) + vec2<f32>(0.5)) * ao_to_vp),
            vec2<i32>(0),
            max_vp_i,
        );
    }
    if all(s_px == px) {
        return 0.0h;
    }
    let actual_z = textureLoad(depth_pyr_tex, s_mip_px, mip).r;
    if actual_z < 0.0 {
        let cw_s = actual_z * p23 + p33;
        let v = vec3<f32>(
            (vec2<f32>(s_px) * px_scale + px_bias) * cw_s - actual_z * p2_xy - p3_xy,
            actual_z,
        ) - p_c;
        if dot(v, n_f) >= f32(k.z) * radius + eff_bias {
            let ratio = f16(clamp(radius * inverseSqrt(max(dot(v, v), 1e-12)), 0.0, 1.0));
            return ratio * ratio * (3.0h - 2.0h * ratio);
        }
    }
    return 0.0h;
}

@fragment
fn fs_ssao(in: FsOut) -> @location(0) vec4<f32> {
    let ao_px = vec2<i32>(in.position.xy);
    let vp_dims_i = max(vec2<i32>(u.viewport.xy), vec2<i32>(1));
    let max_vp_i = vp_dims_i - vec2<i32>(1);
    let ao_dims_f = max(u.ao_dims.xy, vec2<f32>(1.0));
    let ao_dims_i = vec2<i32>(ao_dims_f);
    let same_res = all(ao_dims_i == vp_dims_i);
    let inv_ao_dims = u.ao_dims.zw;
    let ao_center = vec2<f32>(ao_px) + vec2<f32>(0.5);
    let ao_uv = ao_center * inv_ao_dims;
    let ao_to_vp = inv_ao_dims * u.viewport.xy;
    var px = clamp(ao_px, vec2<i32>(0), max_vp_i);
    if !same_res {
        px = clamp(vec2<i32>(ao_uv * u.viewport.xy), vec2<i32>(0), max_vp_i);
    }
    let d_c = load_depth(px);
    if d_c >= 0.99999 {
        return ao_with_depth(1.0, d_c);
    }

    let px_l = vec2<i32>(max(px.x - 1, 0), px.y);
    let px_r = vec2<i32>(min(px.x + 1, max_vp_i.x), px.y);
    let px_u = vec2<i32>(px.x, max(px.y - 1, 0));
    let px_d = vec2<i32>(px.x, min(px.y + 1, max_vp_i.y));

    let d_l = load_depth(px_l);
    let d_r = load_depth(px_r);
    let d_u = load_depth(px_u);
    let d_d = load_depth(px_d);

    let inv_p00 = 1.0 / u.proj[0].x;
    let inv_p11 = 1.0 / u.proj[1].y;
    let px_scale = vec2<f32>(2.0 * u.viewport.z * inv_p00, -2.0 * u.viewport.w * inv_p11);
    let px_bias = vec2<f32>((u.viewport.z - 1.0) * inv_p00, (1.0 - u.viewport.w) * inv_p11);
    let p2_xy = vec2<f32>(u.proj[2].x * inv_p00, u.proj[2].y * inv_p11);
    let p3_xy = vec2<f32>(u.proj[3].x * inv_p00, u.proj[3].y * inv_p11);
    let p23 = u.proj[2].w;
    let p33 = u.proj[3].w;
    let oblique = has_oblique_ssao();

    let p_c = reconstruct_view_pos_fast(px, d_c, oblique, px_scale, px_bias, p2_xy, p3_xy);

    let use_r = abs(d_r - d_c) < abs(d_c - d_l);
    let use_u = abs(d_u - d_c) < abs(d_c - d_d);
    let p_x = reconstruct_view_pos_fast(
        select(px_l, px_r, use_r),
        select(d_l, d_r, use_r),
        oblique,
        px_scale,
        px_bias,
        p2_xy,
        p3_xy,
    );
    let p_y = reconstruct_view_pos_fast(
        select(px_d, px_u, use_u),
        select(d_d, d_u, use_u),
        oblique,
        px_scale,
        px_bias,
        p2_xy,
        p3_xy,
    );

    let dp_dx = select(p_c - p_x, p_x - p_c, use_r);
    let dp_dy = select(p_c - p_y, p_y - p_c, use_u);

    let raw_n = cross(dp_dx, dp_dy);
    let n_len2 = dot(raw_n, raw_n);
    if n_len2 <= 1e-12 {
        return ao_with_depth(1.0, d_c);
    }
    var n_f = raw_n * inverseSqrt(n_len2);
    let is_persp = p33 < 0.5;
    let view_dir = select(
        vec3<f32>(0.0, 0.0, 1.0),
        -p_c * inverseSqrt(max(dot(p_c, p_c), 1e-12)),
        is_persp,
    );
    if dot(n_f, view_dir) < 0.0 {
        n_f = -n_f;
    }
    let n_h = vec3<f16>(n_f);

    let frame_f = u.temporal.x;
    let px_t = vec2<f32>(ao_px) + vec2<f32>(5.588238 * frame_f);
    let ign = fract(52.9829189 * fract(0.06711056 * px_t.x + 0.00583715 * px_t.y));
    let angle = f16(ign * 6.2831853);
    let ca = cos(angle);
    let sa = sin(angle);

    let ref_up = select(vec3<f16>(0.0h, 0.0h, 1.0h), vec3<f16>(0.0h, 1.0h, 0.0h), abs(n_h.z) > 0.9h);
    let t0 = normalize(cross(ref_up, n_h));
    let b0 = cross(n_h, t0);

    let radius = max(u.params.x, 0.01);
    let radius_h = f16(min(radius, 4096.0));
    let bias = max(u.params.y, 0.0);
    let eff_bias = bias + 5e-4 * abs(p_c.z);
    let intensity_h = f16(clamp(u.params.z, 0.0, 64.0));
    let t_r = (t0 * ca + b0 * sa) * radius_h;
    let b_r = (-t0 * sa + b0 * ca) * radius_h;
    let n_r = n_h * radius_h;
    let max_pyr_mip = max(i32(u.temporal.w), 0);
    let pyr0_dims = max(vec2<i32>(textureDimensions(depth_pyr_tex, 0)), vec2<i32>(1));
    let max_ao_i = ao_dims_i - vec2<i32>(1);
    let proj_s = vec2<f32>(u.proj[0].x * 0.5, -u.proj[1].y * 0.5);
    let proj_2 = vec2<f32>(u.proj[2].x * 0.5, -u.proj[2].y * 0.5);
    let proj_3 = vec2<f32>(u.proj[3].x * 0.5, -u.proj[3].y * 0.5);
    let proj_ao_s = proj_s * ao_dims_f;
    let proj_ao_2 = (proj_2 + vec2<f32>(0.5 * p23)) * ao_dims_f;
    let proj_ao_3 = (proj_3 + vec2<f32>(0.5 * p33)) * ao_dims_f;

    var occlusion: f16 = 0.0h;

    {
        let s_pos0 = p_c + vec3<f32>(t_r * KERNEL_NEAR_H.x + b_r * KERNEL_NEAR_H.y + n_r * KERNEL_NEAR_H.z);
        let cw0 = s_pos0.z * p23 + p33;
        if cw0 > 1e-5 {
            let iw0 = 1.0 / cw0;
            let s_uv0 = (s_pos0.xy * proj_s + s_pos0.z * proj_2 + proj_3) * iw0 + vec2<f32>(0.5);
            if s_uv0.x >= 0.0 && s_uv0.x <= 1.0 && s_uv0.y >= 0.0 && s_uv0.y <= 1.0 {
                let s_px0 = clamp(vec2<i32>(s_uv0 * u.viewport.xy), vec2<i32>(0), max_vp_i);
                if any(s_px0 != px) {
                    let s_d0 = load_depth(s_px0);
                    if s_d0 < 0.99999 {
                        let az0 = reconstruct_view_z_fast(s_px0, s_d0, oblique);
                        let cw_s0 = az0 * p23 + p33;
                        let p_s0 = vec3<f32>(
                            (vec2<f32>(s_px0) * px_scale + px_bias) * cw_s0 - az0 * p2_xy - p3_xy,
                            az0,
                        );
                        let v0 = p_s0 - p_c;
                        if dot(v0, n_f) >= f32(KERNEL_NEAR_H.z) * radius + eff_bias {
                            let r0 = f16(clamp(radius * inverseSqrt(max(dot(v0, v0), 1e-12)), 0.0, 1.0));
                            occlusion += r0 * r0 * (3.0h - 2.0h * r0);
                        }
                    }
                }
            }
        }
    }

    occlusion += accum_pyr_tap_h(vec3<f16>(-0.063h,  0.058h, 0.145h), p_c, n_f, t_r, b_r, n_r, px, ao_center, ao_dims_f, ao_to_vp, same_res, max_ao_i, max_vp_i, pyr0_dims, max_pyr_mip, radius, eff_bias, proj_ao_s, proj_ao_2, proj_ao_3, px_scale, px_bias, p2_xy, p3_xy, p23, p33);
    occlusion += accum_pyr_tap_h(vec3<f16>( 0.012h, -0.132h, 0.172h), p_c, n_f, t_r, b_r, n_r, px, ao_center, ao_dims_f, ao_to_vp, same_res, max_ao_i, max_vp_i, pyr0_dims, max_pyr_mip, radius, eff_bias, proj_ao_s, proj_ao_2, proj_ao_3, px_scale, px_bias, p2_xy, p3_xy, p23, p33);
    occlusion += accum_pyr_tap_h(vec3<f16>( 0.112h,  0.147h, 0.200h), p_c, n_f, t_r, b_r, n_r, px, ao_center, ao_dims_f, ao_to_vp, same_res, max_ao_i, max_vp_i, pyr0_dims, max_pyr_mip, radius, eff_bias, proj_ao_s, proj_ao_2, proj_ao_3, px_scale, px_bias, p2_xy, p3_xy, p23, p33);
    occlusion += accum_pyr_tap_h(vec3<f16>(-0.231h, -0.041h, 0.232h), p_c, n_f, t_r, b_r, n_r, px, ao_center, ao_dims_f, ao_to_vp, same_res, max_ao_i, max_vp_i, pyr0_dims, max_pyr_mip, radius, eff_bias, proj_ao_s, proj_ao_2, proj_ao_3, px_scale, px_bias, p2_xy, p3_xy, p23, p33);
    occlusion += accum_pyr_tap_h(vec3<f16>( 0.244h, -0.156h, 0.268h), p_c, n_f, t_r, b_r, n_r, px, ao_center, ao_dims_f, ao_to_vp, same_res, max_ao_i, max_vp_i, pyr0_dims, max_pyr_mip, radius, eff_bias, proj_ao_s, proj_ao_2, proj_ao_3, px_scale, px_bias, p2_xy, p3_xy, p23, p33);
    occlusion += accum_pyr_tap_h(vec3<f16>(-0.096h,  0.357h, 0.312h), p_c, n_f, t_r, b_r, n_r, px, ao_center, ao_dims_f, ao_to_vp, same_res, max_ao_i, max_vp_i, pyr0_dims, max_pyr_mip, radius, eff_bias, proj_ao_s, proj_ao_2, proj_ao_3, px_scale, px_bias, p2_xy, p3_xy, p23, p33);
    occlusion += accum_pyr_tap_h(vec3<f16>(-0.211h, -0.403h, 0.365h), p_c, n_f, t_r, b_r, n_r, px, ao_center, ao_dims_f, ao_to_vp, same_res, max_ao_i, max_vp_i, pyr0_dims, max_pyr_mip, radius, eff_bias, proj_ao_s, proj_ao_2, proj_ao_3, px_scale, px_bias, p2_xy, p3_xy, p23, p33);
    occlusion += accum_pyr_tap_h(vec3<f16>( 0.516h,  0.188h, 0.435h), p_c, n_f, t_r, b_r, n_r, px, ao_center, ao_dims_f, ao_to_vp, same_res, max_ao_i, max_vp_i, pyr0_dims, max_pyr_mip, radius, eff_bias, proj_ao_s, proj_ao_2, proj_ao_3, px_scale, px_bias, p2_xy, p3_xy, p23, p33);
    occlusion += accum_pyr_tap_h(vec3<f16>(-0.425h, -0.525h, 0.535h), p_c, n_f, t_r, b_r, n_r, px, ao_center, ao_dims_f, ao_to_vp, same_res, max_ao_i, max_vp_i, pyr0_dims, max_pyr_mip, radius, eff_bias, proj_ao_s, proj_ao_2, proj_ao_3, px_scale, px_bias, p2_xy, p3_xy, p23, p33);

    let ao = f32(clamp(1.0h - (occlusion * 0.1h) * intensity_h, 0.0h, 1.0h));
    return ao_with_depth(ao, d_c);
}
"#
);

pub(in crate::post) const SSAO_BLUR_BODY_F16_WGSL: &str = concat!(
    ao_depth_pack_f16_wgsl!(),
    r#"
struct SsaoUniforms {
    proj: mat4x4<f32>,
    inv_proj: mat4x4<f32>,
    prev_proj: mat4x4<f32>,
    cur_to_prev_view: mat4x4<f32>,
    viewport: vec4<f32>,
    params: vec4<f32>,
    ao_dims: vec4<f32>,
    temporal: vec4<f32>,
    prev_depth_proj: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: SsaoUniforms;
@group(0) @binding(1) var ao_depth_tex: texture_2d<f32>;
@group(0) @binding(2) var ao_src_tex: texture_2d<f32>;

const SPATIAL_4_H: vec4<f16> = vec4<f16>(0.20190h, 0.67032h, 0.67032h, 0.20190h);
const LOG2_E: f32 = 1.44269504;

fn clamp_px(px: vec2<i32>) -> vec2<i32> {
    let max_px = max(vec2<i32>(u.viewport.xy) - vec2<i32>(1), vec2<i32>(0));
    return clamp(px, vec2<i32>(0), max_px);
}

fn ao_ndc_xy(ao_px: vec2<i32>) -> vec2<f32> {
    let ao_uv = (vec2<f32>(ao_px) + vec2<f32>(0.5)) * u.ao_dims.zw;
    let vp_px = clamp_px(vec2<i32>(ao_uv * u.viewport.xy));
    let uv = (vec2<f32>(vp_px) + vec2<f32>(0.5)) * u.viewport.zw;
    return vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
}

fn has_oblique_proj() -> bool {
    return (abs(u.inv_proj[0].z) + abs(u.inv_proj[1].z) + abs(u.inv_proj[0].w) + abs(u.inv_proj[1].w)) > 1e-7;
}

@fragment
fn fs_ssao_blur_h(in: FsOut) -> @location(0) vec4<f32> {
    let ao_dims = max(vec2<i32>(u.ao_dims.xy), vec2<i32>(1));
    let max_ao_px = ao_dims - vec2<i32>(1);
    let ao_px = clamp(vec2<i32>(in.position.xy), vec2<i32>(0), max_ao_px);

    let c_packed = textureLoad(ao_depth_tex, ao_px, 0);
    let d_c = unpack_depth(c_packed);
    if d_c >= 0.99999 {
        return vec4<f32>(1.0, 0.0, 0.0, 1.0);
    }

    let x_m2 = max(ao_px.x - 2, 0);
    let x_m1 = max(ao_px.x - 1, 0);
    let x_p1 = min(ao_px.x + 1, max_ao_px.x);
    let x_p2 = min(ao_px.x + 2, max_ao_px.x);
    let t_m2 = textureLoad(ao_depth_tex, vec2<i32>(x_m2, ao_px.y), 0);
    let t_m1 = textureLoad(ao_depth_tex, vec2<i32>(x_m1, ao_px.y), 0);
    let t_p1 = textureLoad(ao_depth_tex, vec2<i32>(x_p1, ao_px.y), 0);
    let t_p2 = textureLoad(ao_depth_tex, vec2<i32>(x_p2, ao_px.y), 0);

    let p2z = u.inv_proj[2].z;
    let p3z = u.inv_proj[3].z;
    let p2w = u.inv_proj[2].w;
    let p3w = u.inv_proj[3].w;
    let tap_d = vec4<f32>(
        unpack_depth(t_m2),
        unpack_depth(t_m1),
        unpack_depth(t_p1),
        unpack_depth(t_p2),
    );
    var vz_off_c = p3z;
    var vw_off_c = p3w;
    var vz_off_4 = vec4<f32>(p3z);
    var vw_off_4 = vec4<f32>(p3w);
    if has_oblique_proj() {
        let p0z = u.inv_proj[0].z;
        let p1z = u.inv_proj[1].z;
        let p0w = u.inv_proj[0].w;
        let p1w = u.inv_proj[1].w;
        let nc = ao_ndc_xy(ao_px);
        let nm2 = ao_ndc_xy(vec2<i32>(x_m2, ao_px.y));
        let nm1 = ao_ndc_xy(vec2<i32>(x_m1, ao_px.y));
        let np1 = ao_ndc_xy(vec2<i32>(x_p1, ao_px.y));
        let np2 = ao_ndc_xy(vec2<i32>(x_p2, ao_px.y));
        let nx4 = vec4<f32>(nm2.x, nm1.x, np1.x, np2.x);
        vz_off_c += nc.x * p0z + nc.y * p1z;
        vw_off_c += nc.x * p0w + nc.y * p1w;
        vz_off_4 += nx4 * p0z + vec4<f32>(nc.y * p1z);
        vw_off_4 += nx4 * p0w + vec4<f32>(nc.y * p1w);
    }
    let z_c = (d_c * p2z + vz_off_c) / max(d_c * p2w + vw_off_c, 1e-6);
    let neg_inv_sigma_log2 = -LOG2_E / max(max(u.params.x * 0.15, 0.025), 0.025 * abs(z_c));
    let valid = tap_d < vec4<f32>(0.99999);
    let tap_z = (tap_d * p2z + vz_off_4) / max(tap_d * p2w + vw_off_4, vec4<f32>(1e-6));
    let dz_log2 = max(
        abs(tap_z - vec4<f32>(z_c)) * neg_inv_sigma_log2,
        vec4<f32>(-16.0),
    );
    let w = select(vec4<f16>(0.0h), SPATIAL_4_H * exp2(vec4<f16>(dz_log2)), valid);
    let tap_ao = vec4<f16>(f16(t_m2.r), f16(t_m1.r), f16(t_p1.r), f16(t_p2.r));
    let sum_ao = f16(c_packed.r) + dot(tap_ao, w);
    let sum_w = 1.0h + dot(w, vec4<f16>(1.0h));
    return vec4<f32>(f32(sum_ao / sum_w), 0.0, 0.0, 1.0);
}

@fragment
fn fs_ssao_blur_v(in: FsOut) -> @location(0) vec4<f32> {
    let ao_dims = max(vec2<i32>(u.ao_dims.xy), vec2<i32>(1));
    let max_ao_px = ao_dims - vec2<i32>(1);
    let ao_px = clamp(vec2<i32>(in.position.xy), vec2<i32>(0), max_ao_px);

    let c_packed = textureLoad(ao_depth_tex, ao_px, 0);
    let d_c = unpack_depth(c_packed);
    if d_c >= 0.99999 {
        return vec4<f32>(1.0, 0.0, 0.0, 1.0);
    }

    let y_m2 = max(ao_px.y - 2, 0);
    let y_m1 = max(ao_px.y - 1, 0);
    let y_p1 = min(ao_px.y + 1, max_ao_px.y);
    let y_p2 = min(ao_px.y + 2, max_ao_px.y);
    let t_m2 = textureLoad(ao_depth_tex, vec2<i32>(ao_px.x, y_m2), 0);
    let t_m1 = textureLoad(ao_depth_tex, vec2<i32>(ao_px.x, y_m1), 0);
    let t_p1 = textureLoad(ao_depth_tex, vec2<i32>(ao_px.x, y_p1), 0);
    let t_p2 = textureLoad(ao_depth_tex, vec2<i32>(ao_px.x, y_p2), 0);
    let c_ao = f16(textureLoad(ao_src_tex, ao_px, 0).r);
    let tap_ao = vec4<f16>(
        f16(textureLoad(ao_src_tex, vec2<i32>(ao_px.x, y_m2), 0).r),
        f16(textureLoad(ao_src_tex, vec2<i32>(ao_px.x, y_m1), 0).r),
        f16(textureLoad(ao_src_tex, vec2<i32>(ao_px.x, y_p1), 0).r),
        f16(textureLoad(ao_src_tex, vec2<i32>(ao_px.x, y_p2), 0).r),
    );

    let p2z = u.inv_proj[2].z;
    let p3z = u.inv_proj[3].z;
    let p2w = u.inv_proj[2].w;
    let p3w = u.inv_proj[3].w;
    let tap_d = vec4<f32>(
        unpack_depth(t_m2),
        unpack_depth(t_m1),
        unpack_depth(t_p1),
        unpack_depth(t_p2),
    );
    var vz_off_c = p3z;
    var vw_off_c = p3w;
    var vz_off_4 = vec4<f32>(p3z);
    var vw_off_4 = vec4<f32>(p3w);
    if has_oblique_proj() {
        let p0z = u.inv_proj[0].z;
        let p1z = u.inv_proj[1].z;
        let p0w = u.inv_proj[0].w;
        let p1w = u.inv_proj[1].w;
        let nc = ao_ndc_xy(ao_px);
        let nm2 = ao_ndc_xy(vec2<i32>(ao_px.x, y_m2));
        let nm1 = ao_ndc_xy(vec2<i32>(ao_px.x, y_m1));
        let np1 = ao_ndc_xy(vec2<i32>(ao_px.x, y_p1));
        let np2 = ao_ndc_xy(vec2<i32>(ao_px.x, y_p2));
        let ny4 = vec4<f32>(nm2.y, nm1.y, np1.y, np2.y);
        vz_off_c += nc.x * p0z + nc.y * p1z;
        vw_off_c += nc.x * p0w + nc.y * p1w;
        vz_off_4 += vec4<f32>(nc.x * p0z) + ny4 * p1z;
        vw_off_4 += vec4<f32>(nc.x * p0w) + ny4 * p1w;
    }
    let z_c = (d_c * p2z + vz_off_c) / max(d_c * p2w + vw_off_c, 1e-6);
    let neg_inv_sigma_log2 = -LOG2_E / max(max(u.params.x * 0.15, 0.025), 0.025 * abs(z_c));
    let valid = tap_d < vec4<f32>(0.99999);
    let tap_z = (tap_d * p2z + vz_off_4) / max(tap_d * p2w + vw_off_4, vec4<f32>(1e-6));
    let dz_log2 = max(
        abs(tap_z - vec4<f32>(z_c)) * neg_inv_sigma_log2,
        vec4<f32>(-16.0),
    );
    let w = select(vec4<f16>(0.0h), SPATIAL_4_H * exp2(vec4<f16>(dz_log2)), valid);
    let sum_ao = c_ao + dot(tap_ao, w);
    let sum_w = 1.0h + dot(w, vec4<f16>(1.0h));
    return vec4<f32>(f32(sum_ao / sum_w), 0.0, 0.0, 1.0);
}
"#
);

pub(in crate::post) const SSAO_TEMPORAL_BODY_F16_WGSL: &str = concat!(
    ao_depth_pack_f16_wgsl!(),
    r#"
struct SsaoUniforms {
    proj: mat4x4<f32>,
    inv_proj: mat4x4<f32>,
    prev_proj: mat4x4<f32>,
    cur_to_prev_view: mat4x4<f32>,
    viewport: vec4<f32>,
    params: vec4<f32>,
    ao_dims: vec4<f32>,
    temporal: vec4<f32>,
    prev_depth_proj: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: SsaoUniforms;
@group(0) @binding(1) var ao_depth_tex: texture_2d<f32>;
@group(0) @binding(2) var cur_ao_tex: texture_2d<f32>;
@group(0) @binding(3) var hist_ao_tex: texture_2d<f32>;
@group(0) @binding(4) var hist_depth_tex: texture_2d<f32>;
@group(0) @binding(5) var lin_sampler: sampler;

fn reconstruct_view_pos(uv: vec2<f32>, depth: f32) -> vec3<f32> {
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0);
    let v = u.inv_proj * ndc;
    return v.xyz / max(v.w, 1e-6);
}

fn prev_view_z(depth: f32) -> f32 {
    let vz = depth * u.prev_depth_proj.x + u.prev_depth_proj.y;
    let vw = depth * u.prev_depth_proj.z + u.prev_depth_proj.w;
    return vz / max(vw, 1e-6);
}

@fragment
fn fs_ssao_temporal(in: FsOut) -> @location(0) vec4<f32> {
    let ao_dims_i = max(vec2<i32>(textureDimensions(cur_ao_tex)), vec2<i32>(1));
    let max_ao = ao_dims_i - vec2<i32>(1);
    let ao_px = clamp(vec2<i32>(in.position.xy), vec2<i32>(0), max_ao);
    let cur_ao_f = textureLoad(cur_ao_tex, ao_px, 0).r;
    let d_c = unpack_depth(textureLoad(ao_depth_tex, ao_px, 0));

    if d_c >= 0.99999 || u.temporal.y > 0.5 {
        return vec4<f32>(cur_ao_f, 0.0, 0.0, 1.0);
    }

    let c_uv = (vec2<f32>(ao_px) + vec2<f32>(0.5)) * u.ao_dims.zw;
    let p_c = reconstruct_view_pos(c_uv, d_c);
    let p_prev = (u.cur_to_prev_view * vec4<f32>(p_c, 1.0)).xyz;
    let prev_clip = u.prev_proj * vec4<f32>(p_prev, 1.0);
    if prev_clip.w <= 1e-5 {
        return vec4<f32>(cur_ao_f, 0.0, 0.0, 1.0);
    }
    let prev_ndc = prev_clip.xy / prev_clip.w;
    let prev_uv = vec2<f32>(prev_ndc.x * 0.5 + 0.5, 0.5 - prev_ndc.y * 0.5);
    if prev_uv.x < 0.0 || prev_uv.x > 1.0 || prev_uv.y < 0.0 || prev_uv.y > 1.0 {
        return vec4<f32>(cur_ao_f, 0.0, 0.0, 1.0);
    }

    let prev_px = clamp(vec2<i32>(prev_uv * vec2<f32>(ao_dims_i)), vec2<i32>(0), max_ao);
    let prev_d = unpack_depth(textureLoad(hist_depth_tex, prev_px, 0));
    if prev_d >= 0.99999 {
        return vec4<f32>(cur_ao_f, 0.0, 0.0, 1.0);
    }
    let prev_z = prev_view_z(prev_d);
    let rel_dz = abs(prev_z - p_prev.z) / max(abs(p_prev.z), 0.1);
    if rel_dz > 0.06 {
        return vec4<f32>(cur_ao_f, 0.0, 0.0, 1.0);
    }

    let x0 = max(ao_px.x - 1, 0);
    let x2 = min(ao_px.x + 1, max_ao.x);
    let y0 = max(ao_px.y - 1, 0);
    let y2 = min(ao_px.y + 1, max_ao.y);
    let cur_ao = f16(cur_ao_f);
    let n00 = f16(textureLoad(cur_ao_tex, vec2<i32>(x0, y0), 0).r);
    let n10 = f16(textureLoad(cur_ao_tex, vec2<i32>(ao_px.x, y0), 0).r);
    let n20 = f16(textureLoad(cur_ao_tex, vec2<i32>(x2, y0), 0).r);
    let n01 = f16(textureLoad(cur_ao_tex, vec2<i32>(x0, ao_px.y), 0).r);
    let n21 = f16(textureLoad(cur_ao_tex, vec2<i32>(x2, ao_px.y), 0).r);
    let n02 = f16(textureLoad(cur_ao_tex, vec2<i32>(x0, y2), 0).r);
    let n12 = f16(textureLoad(cur_ao_tex, vec2<i32>(ao_px.x, y2), 0).r);
    let n22 = f16(textureLoad(cur_ao_tex, vec2<i32>(x2, y2), 0).r);

    let min_top = min(n00, min(n10, n20));
    let min_mid = min(n01, min(cur_ao, n21));
    let min_bot = min(n02, min(n12, n22));
    let min_ao = min(min_top, min(min_mid, min_bot));

    let max_top = max(n00, max(n10, n20));
    let max_mid = max(n01, max(cur_ao, n21));
    let max_bot = max(n02, max(n12, n22));
    let max_ao_v = max(max_top, max(max_mid, max_bot));

    let hist_ao = f16(textureSampleLevel(hist_ao_tex, lin_sampler, prev_uv, 0.0).r);
    let clamped_hist = clamp(hist_ao, max(min_ao - 0.025h, 0.0h), min(max_ao_v + 0.025h, 1.0h));
    let alpha = f16(clamp(u.temporal.z, 0.05, 1.0));
    return vec4<f32>(f32(mix(clamped_hist, cur_ao, alpha)), 0.0, 0.0, 1.0);
}
"#
);
