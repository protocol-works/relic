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
    depth_proj: vec4<f32>,
    unproj_z: vec4<f32>,
    unproj_c: vec4<f32>,
    proj_ao: vec4<f32>,
    proj_ao_3: vec4<f32>,
    pyr_info: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: SsaoUniforms;
@group(0) @binding(2) var depth_pyr_tex: texture_2d<f32>;

const KERNEL_0_H: vec3<f16> = vec3<f16>( 0.135h,  0.000h, 0.155h);
const KERNEL_1_H: vec3<f16> = vec3<f16>(-0.145h,  0.251h, 0.260h);
const KERNEL_2_H: vec3<f16> = vec3<f16>(-0.270h, -0.468h, 0.430h);

struct TapFrameH {
    p_c: vec3<f32>,
    n_f: vec3<f32>,
    px: vec2<i32>,
    pyr0_max: vec2<i32>,
    pyr1_max: vec2<i32>,
    max_vp_i: vec2<i32>,
    ao_center: vec2<f32>,
    eff_bias: f32,
    has_mip1: bool,
    px_shift: u32,
};

fn px_to_ndc(px: vec2<i32>) -> vec2<f32> {
    let uv = (vec2<f32>(px) + vec2<f32>(0.5)) * u.viewport.zw;
    return vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
}

fn reconstruct_view_z_fast(px: vec2<i32>, depth: f32) -> f32 {
    var vz = depth * u.depth_proj.x + u.depth_proj.y;
    var vw = depth * u.depth_proj.z + u.depth_proj.w;
    if u.pyr_info.z > 1.5 {
        let ndc = px_to_ndc(px);
        vz += dot(vec2<f32>(u.inv_proj[0].z, u.inv_proj[1].z), ndc);
        vw += dot(vec2<f32>(u.inv_proj[0].w, u.inv_proj[1].w), ndc);
    }
    return vz / max(vw, 1e-6);
}

fn unproject_px_fast(px: vec2<i32>, z: f32) -> vec3<f32> {
    let px_f = vec2<f32>(px);
    var xy = (px_f * u.unproj_z.xy + u.unproj_z.zw) * z;
    if u.pyr_info.z > 0.5 {
        xy += px_f * u.unproj_c.xy + u.unproj_c.zw;
    }
    return vec3<f32>(xy, z);
}

fn reconstruct_view_pos_fast(px: vec2<i32>, depth: f32) -> vec3<f32> {
    if u.pyr_info.z > 1.5 {
        let v = u.inv_proj * vec4<f32>(px_to_ndc(px), depth, 1.0);
        return v.xyz / max(v.w, 1e-6);
    }
    return unproject_px_fast(px, reconstruct_view_z_fast(px, depth));
}

fn pyr_sample_occlusion_h(s_ao: vec2<f32>, dist_ao_px: f32, kz: f32, f: TapFrameH) -> f16 {
    let use_m1 = (dist_ao_px >= 5.0) && f.has_mip1;
    let mip = select(0, 1, use_m1);
    let mip_u = select(0u, 1u, use_m1);
    let mip_max = select(f.pyr0_max, f.pyr1_max, use_m1);
    let inv_step_ao = select(0.5, 0.25, use_m1);
    let s_mip_px = min(
        vec2<i32>((s_ao - vec2<f32>(0.5)) * inv_step_ao + vec2<f32>(0.5)),
        mip_max,
    );
    var s_px: vec2<i32>;
    if f.px_shift > 0u {
        s_px = min(s_mip_px << vec2<u32>(mip_u + f.px_shift), f.max_vp_i);
    } else {
        let max_ao_i = max(vec2<i32>(u.ao_dims.xy), vec2<i32>(1)) - vec2<i32>(1);
        let ao_p = min(s_mip_px << vec2<u32>(mip_u + 1u), max_ao_i);
        let ao_uv = (vec2<f32>(ao_p) + vec2<f32>(0.5)) * u.ao_dims.zw;
        s_px = min(vec2<i32>(ao_uv * u.viewport.xy), f.max_vp_i);
    }
    if all(s_px == f.px) {
        return 0.0h;
    }
    let actual_z = textureLoad(depth_pyr_tex, s_mip_px, mip).r;
    if actual_z < 0.0 {
        let radius = u.params.x;
        let v = unproject_px_fast(s_px, actual_z) - f.p_c;
        if dot(v, f.n_f) >= kz * radius + f.eff_bias {
            let ratio = f16(clamp(radius * inverseSqrt(max(dot(v, v), 1e-12)), 0.0, 1.0));
            return ratio * ratio * (3.0h - 2.0h * ratio);
        }
    }
    return 0.0h;
}

fn accum_pyr_tap_h(s_h: vec3<f32>, kz: f16, f: TapFrameH) -> f16 {
    if s_h.z <= 1e-5 {
        return 0.0h;
    }
    let ao_dims_f = max(u.ao_dims.xy, vec2<f32>(1.0));
    let s_ao = s_h.xy * (1.0 / s_h.z);
    if s_ao.x < 0.0 || s_ao.x > ao_dims_f.x || s_ao.y < 0.0 || s_ao.y > ao_dims_f.y {
        return 0.0h;
    }
    let d_ao = abs(s_ao - f.ao_center);
    return pyr_sample_occlusion_h(s_ao, max(d_ao.x, d_ao.y), f32(kz), f);
}

@fragment
fn fs_ssao(in: FsOut) -> @location(0) vec4<f32> {
    let ao_px = vec2<i32>(in.position.xy);
    let vp_dims_i = max(vec2<i32>(u.viewport.xy), vec2<i32>(1));
    let max_vp_i = vp_dims_i - vec2<i32>(1);
    let ao_center = vec2<f32>(ao_px) + vec2<f32>(0.5);
    let px_shift = u32(max(i32(u.pyr_info.w + 0.5), 0));
    var px = min(ao_px, max_vp_i);
    if px_shift != 1u {
        let inv_ao = vec2<f32>(1.0) / max(vec2<f32>(vec2<i32>(u.ao_dims.xy)), vec2<f32>(1.0));
        px = clamp(vec2<i32>((ao_center * inv_ao) * u.viewport.xy), vec2<i32>(0), max_vp_i);
    }
    let d_c = load_depth(px);
    let is_sky = d_c >= 0.99999;
    let p_c = reconstruct_view_pos_fast(px, select(d_c, 0.5, is_sky));
    let quad_dx = dpdx(p_c);
    let quad_dy = -dpdy(p_c);
    let sky_f = select(0.0, 1.0, is_sky);
    let quad_sky_x = dpdx(sky_f);
    let quad_sky_y = dpdy(sky_f);
    if is_sky {
        return ao_with_depth(1.0, d_c);
    }

    let z_thr = 0.10 * abs(p_c.z);
    var dp_dx = quad_dx;
    var dp_dy = quad_dy;
    let dx_len2 = dot(quad_dx, quad_dx);
    let dy_len2 = dot(quad_dy, quad_dy);
    let bad_x = quad_sky_x != 0.0 || abs(quad_dx.z) > z_thr || dx_len2 <= 1e-10;
    let bad_y = quad_sky_y != 0.0 || abs(quad_dy.z) > z_thr || dy_len2 <= 1e-10;
    if bad_x || bad_y {
        if bad_x {
            let odd_x = (ao_px.x & 1) != 0;
            let opp_x = select(max(px.x - 1, 0), min(px.x + 1, max_vp_i.x), odd_x);
            let px_opp = vec2<i32>(opp_x, px.y);
            let d_opp = load_depth(px_opp);
            if d_opp < 0.99999 {
                let p_opp = reconstruct_view_pos_fast(px_opp, d_opp);
                let cand_dx = select(p_c - p_opp, p_opp - p_c, odd_x);
                if quad_sky_x != 0.0 || dx_len2 <= 1e-10 || abs(cand_dx.z) < abs(quad_dx.z) {
                    dp_dx = cand_dx;
                }
            }
        }
        if bad_y {
            let odd_y = (ao_px.y & 1) != 0;
            let opp_y = select(max(px.y - 1, 0), min(px.y + 1, max_vp_i.y), odd_y);
            let px_opp = vec2<i32>(px.x, opp_y);
            let d_opp = load_depth(px_opp);
            if d_opp < 0.99999 {
                let p_opp = reconstruct_view_pos_fast(px_opp, d_opp);
                let cand_dy = select(p_opp - p_c, p_c - p_opp, odd_y);
                if quad_sky_y != 0.0 || dy_len2 <= 1e-10 || abs(cand_dy.z) < abs(quad_dy.z) {
                    dp_dy = cand_dy;
                }
            }
        }
    }

    let raw_n = cross(dp_dx, dp_dy);
    let n_len2 = dot(raw_n, raw_n);
    if n_len2 <= 1e-12 {
        return ao_with_depth(1.0, d_c);
    }
    var n_f = raw_n * inverseSqrt(n_len2);
    let p23 = u.proj_ao_3.z;
    let p33 = u.proj_ao_3.w;
    if select(n_f.z < 0.0, dot(n_f, p_c) > 0.0, p33 < 0.5) {
        n_f = -n_f;
    }
    let n_h = vec3<f16>(n_f);

    let px_t = vec2<f32>(ao_px) + vec2<f32>(5.588238 * u.temporal.x);
    let ign = fract(52.9829189 * fract(0.06711056 * px_t.x + 0.00583715 * px_t.y));
    let s_rot = select(-1.0, 1.0, ign >= 0.5);
    let t_rot = fract(ign * 2.0) * 2.0 - 1.0;
    let t2_rot = t_rot * t_rot;
    let inv_rot = s_rot / (1.0 + t2_rot);
    let ca = f16((1.0 - t2_rot) * inv_rot);
    let sa = f16((2.0 * t_rot) * inv_rot);

    let sgn = select(-1.0, 1.0, n_f.z >= 0.0);
    let a_onb = -1.0 / (sgn + n_f.z);
    let b_onb = n_f.x * n_f.y * a_onb;
    let t0 = vec3<f16>(vec3<f32>(1.0 + sgn * n_f.x * n_f.x * a_onb, sgn * b_onb, -sgn * n_f.x));
    let b0 = vec3<f16>(vec3<f32>(b_onb, sgn + n_f.y * n_f.y * a_onb, -n_f.y));

    let radius = u.params.x;
    let radius_h = f16(min(radius, 4096.0));
    let eff_bias = u.params.y + 5e-4 * abs(p_c.z);
    let intensity_h = f16(clamp(u.params.z, 0.0, 64.0));
    let t_r = vec3<f32>((t0 * ca + b0 * sa) * radius_h);
    let b_r = vec3<f32>((-t0 * sa + b0 * ca) * radius_h);
    let n_r = vec3<f32>(n_h * radius_h);

    let ao_s = u.proj_ao.xy;
    let ao_2 = u.proj_ao.zw;
    let c_ao_h = vec3<f32>(p_c.xy * ao_s + p_c.z * ao_2 + u.proj_ao_3.xy, p_c.z * p23 + p33);
    let t_ao_h = vec3<f32>(t_r.xy * ao_s + t_r.z * ao_2, t_r.z * p23);
    let b_ao_h = vec3<f32>(b_r.xy * ao_s + b_r.z * ao_2, b_r.z * p23);
    let n_ao_h = vec3<f32>(n_r.xy * ao_s + n_r.z * ao_2, n_r.z * p23);
    let s_h0 = c_ao_h + t_ao_h * f32(KERNEL_0_H.x) + n_ao_h * f32(KERNEL_0_H.z);
    let s_h1 = c_ao_h + t_ao_h * f32(KERNEL_1_H.x) + b_ao_h * f32(KERNEL_1_H.y) + n_ao_h * f32(KERNEL_1_H.z);
    let s_h2 = c_ao_h + t_ao_h * f32(KERNEL_2_H.x) + b_ao_h * f32(KERNEL_2_H.y) + n_ao_h * f32(KERNEL_2_H.z);
    let pyr0_dims = max(vec2<i32>(u.pyr_info.xy), vec2<i32>(1));
    let f = TapFrameH(
        p_c,
        n_f,
        px,
        pyr0_dims - vec2<i32>(1),
        max((pyr0_dims >> vec2<u32>(1u)) - vec2<i32>(1), vec2<i32>(0)),
        max_vp_i,
        ao_center,
        eff_bias,
        i32(u.temporal.w) > 0,
        px_shift,
    );

    let occlusion = accum_pyr_tap_h(s_h0, KERNEL_0_H.z, f)
        + accum_pyr_tap_h(s_h1, KERNEL_1_H.z, f)
        + accum_pyr_tap_h(s_h2, KERNEL_2_H.z, f);

    let ao = f32(clamp(1.0h - (occlusion * 0.33333334h) * intensity_h, 0.0h, 1.0h));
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
    depth_proj: vec4<f32>,
    unproj_z: vec4<f32>,
    unproj_c: vec4<f32>,
    proj_ao: vec4<f32>,
    proj_ao_3: vec4<f32>,
    pyr_info: vec4<f32>,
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
    let tap_ao = vec4<f16>(f16(t_m2.r), f16(t_m1.r), f16(t_p1.r), f16(t_p2.r));
    let c_ao = f16(c_packed.r);
    let min_ao_h = min(c_ao, min(min(tap_ao.x, tap_ao.y), min(tap_ao.z, tap_ao.w)));
    let max_ao_h = max(c_ao, max(max(tap_ao.x, tap_ao.y), max(tap_ao.z, tap_ao.w)));
    if min_ao_h == max_ao_h {
        return vec4<f32>(c_packed.r, 0.0, 0.0, 1.0);
    }

    let p2z = u.depth_proj.x;
    let p3z = u.depth_proj.y;
    let p2w = u.depth_proj.z;
    let p3w = u.depth_proj.w;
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
    if u.pyr_info.z > 1.5 {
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
    let sum_ao = c_ao + dot(tap_ao, w);
    let sum_w = 1.0h + dot(w, vec4<f16>(1.0h));
    return vec4<f32>(f32(sum_ao / sum_w), 0.0, 0.0, 1.0);
}

@fragment
fn fs_ssao_blur_v(in: FsOut) -> @location(0) vec4<f32> {
    let ao_dims = max(vec2<i32>(u.ao_dims.xy), vec2<i32>(1));
    let max_ao_px = ao_dims - vec2<i32>(1);
    let ao_px = clamp(vec2<i32>(in.position.xy), vec2<i32>(0), max_ao_px);

    let y_m2 = max(ao_px.y - 2, 0);
    let y_m1 = max(ao_px.y - 1, 0);
    let y_p1 = min(ao_px.y + 1, max_ao_px.y);
    let y_p2 = min(ao_px.y + 2, max_ao_px.y);
    let c_ao_f = textureLoad(ao_src_tex, ao_px, 0).r;
    let c_ao = f16(c_ao_f);
    let tap_ao = vec4<f16>(
        f16(textureLoad(ao_src_tex, vec2<i32>(ao_px.x, y_m2), 0).r),
        f16(textureLoad(ao_src_tex, vec2<i32>(ao_px.x, y_m1), 0).r),
        f16(textureLoad(ao_src_tex, vec2<i32>(ao_px.x, y_p1), 0).r),
        f16(textureLoad(ao_src_tex, vec2<i32>(ao_px.x, y_p2), 0).r),
    );
    let min_ao_v = min(c_ao, min(min(tap_ao.x, tap_ao.y), min(tap_ao.z, tap_ao.w)));
    let max_ao_v = max(c_ao, max(max(tap_ao.x, tap_ao.y), max(tap_ao.z, tap_ao.w)));
    if min_ao_v == max_ao_v {
        return vec4<f32>(c_ao_f, 0.0, 0.0, 1.0);
    }

    let c_packed = textureLoad(ao_depth_tex, ao_px, 0);
    let d_c = unpack_depth(c_packed);
    if d_c >= 0.99999 {
        return vec4<f32>(1.0, 0.0, 0.0, 1.0);
    }

    let t_m2 = textureLoad(ao_depth_tex, vec2<i32>(ao_px.x, y_m2), 0);
    let t_m1 = textureLoad(ao_depth_tex, vec2<i32>(ao_px.x, y_m1), 0);
    let t_p1 = textureLoad(ao_depth_tex, vec2<i32>(ao_px.x, y_p1), 0);
    let t_p2 = textureLoad(ao_depth_tex, vec2<i32>(ao_px.x, y_p2), 0);

    let p2z = u.depth_proj.x;
    let p3z = u.depth_proj.y;
    let p2w = u.depth_proj.z;
    let p3w = u.depth_proj.w;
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
    if u.pyr_info.z > 1.5 {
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
    depth_proj: vec4<f32>,
    unproj_z: vec4<f32>,
    unproj_c: vec4<f32>,
    proj_ao: vec4<f32>,
    proj_ao_3: vec4<f32>,
    pyr_info: vec4<f32>,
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
