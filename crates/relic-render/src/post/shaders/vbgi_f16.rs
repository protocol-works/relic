//! Half-precision (`enable f16;`) WGSL variants for Visibility-Bitmask Screen-Space Indirect
//! Lighting (VBGI) mip1 radiance prefilter, visibility-bitmask raymarch, cross-bilateral blur,
//! and temporal accumulation (`wgpu::Features::SHADER_F16`).
//!
//! Keeps all depth values, linear view-Z pyramid values, 3D view-space positions, and texture
//! coordinates strictly in `f32`, while executing unit slice/normal vectors, horizon angles,
//! radiance accumulation, and bilateral blur weights in `f16`.

const VBGI_COMMON_F16_WGSL: &str = r#"
struct VbgiUniforms {
    proj: mat4x4<f32>,
    inv_proj: mat4x4<f32>,
    prev_proj: mat4x4<f32>,
    cur_to_prev_view: mat4x4<f32>,
    viewport: vec4<f32>,
    params: vec4<f32>,
    params2: vec4<f32>,
    temporal: vec4<f32>,
    inv_dims: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: VbgiUniforms;

fn clamp_px(px: vec2<i32>) -> vec2<i32> {
    let max_px = max(vec2<i32>(u.viewport.xy) - vec2<i32>(1), vec2<i32>(0));
    return clamp(px, vec2<i32>(0), max_px);
}

fn clamp_ao_px(px: vec2<i32>) -> vec2<i32> {
    let max_px = max(vec2<i32>(u.params2.zw) - vec2<i32>(1), vec2<i32>(0));
    return clamp(px, vec2<i32>(0), max_px);
}

fn px_to_uv(px: vec2<i32>) -> vec2<f32> {
    return (vec2<f32>(px) + vec2<f32>(0.5)) * u.viewport.zw;
}

fn ao_px_to_uv(ao_px: vec2<i32>) -> vec2<f32> {
    return (vec2<f32>(ao_px) + vec2<f32>(0.5)) * u.inv_dims.xy;
}
"#;

pub(in crate::post) fn vbgi_mip1_gi_f16_wgsl() -> String {
    format!(
        "{VBGI_COMMON_F16_WGSL}\n{}",
        r#"
@group(0) @binding(1) var depth_mip0_tex: texture_2d<f32>;
@group(0) @binding(2) var norm_tex: texture_2d<f32>;
@group(0) @binding(3) var hdr_tex: texture_2d<f32>;
@group(0) @binding(4) var lin_sampler: sampler;

struct Mip1GiOut {
    @location(0) view_z: vec4<f32>,
    @location(1) gi_rad: vec4<f32>,
    @location(2) norm_half: vec4<f32>,
};

fn clamp_firefly_h(raw: vec3<f32>) -> vec3<f16> {
    let safe = vec3<f16>(clamp(raw, vec3<f32>(0.0), vec3<f32>(32768.0)));
    let luma = dot(safe, vec3<f16>(0.2126h, 0.7152h, 0.0722h));
    return safe * (6.0h / max(luma, 6.0h));
}

@fragment
fn fs_vbgi_mip1_gi(in: FsOut) -> Mip1GiOut {
    let mip_px = vec2<i32>(in.position.xy);
    let src_px = clamp_ao_px(mip_px * 2);
    var out: Mip1GiOut;
    out.view_z = vec4<f32>(textureLoad(depth_mip0_tex, src_px, 0).r, 0.0, 0.0, 1.0);

    if u.params2.x > 1e-5 {
        let sn = textureLoad(norm_tex, src_px, 0);
        if sn.w < -1e-4 {
            let nh = vec3<f16>(sn.xyz) * 0.5h + vec3<f16>(0.5h);
            out.norm_half = vec4<f32>(vec3<f32>(nh), 1.0);
        } else {
            out.norm_half = vec4<f32>(0.5, 0.5, 1.0, 0.0);
        }
        let off = u.inv_dims.zw * 0.25;
        let r0 = textureSampleLevel(hdr_tex, lin_sampler, in.uv + vec2<f32>(-off.x, -off.y), 0.0).rgb;
        let r1 = textureSampleLevel(hdr_tex, lin_sampler, in.uv + vec2<f32>( off.x, -off.y), 0.0).rgb;
        let r2 = textureSampleLevel(hdr_tex, lin_sampler, in.uv + vec2<f32>(-off.x,  off.y), 0.0).rgb;
        let r3 = textureSampleLevel(hdr_tex, lin_sampler, in.uv + vec2<f32>( off.x,  off.y), 0.0).rgb;
        let avg = (clamp_firefly_h(r0) + clamp_firefly_h(r1) + clamp_firefly_h(r2) + clamp_firefly_h(r3)) * 0.25h;
        out.gi_rad = vec4<f32>(vec3<f32>(avg), 1.0);
    } else {
        out.norm_half = vec4<f32>(0.5, 0.5, 1.0, 0.0);
        out.gi_rad = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    return out;
}
"#
    )
}

pub(in crate::post) fn vbgi_raymarch_f16_wgsl() -> String {
    format!(
        "{VBGI_COMMON_F16_WGSL}\n{}",
        r#"
@group(0) @binding(1) var depth_pyr_tex: texture_2d<f32>;
@group(0) @binding(2) var norm_tex: texture_2d<f32>;
@group(0) @binding(3) var gi_rad_tex: texture_2d<f32>;
@group(0) @binding(4) var lin_sampler: sampler;
@group(0) @binding(5) var norm_half_tex: texture_2d<f32>;

const N_SLICES: u32 = 3u;
const N_STEPS: u32 = 4u;

fn hemisphere_u_pos_h(dx: f16, dy: f16) -> f16 {
    return clamp(0.5h - (0.5h * dx) * inverseSqrt(max(dx * dx + dy * dy, 1e-6h)), 0.0h, 1.0h);
}

fn hemisphere_u_h(dx: f16, dy: f16, neg_side_u: f16) -> f16 {
    return select(neg_side_u, hemisphere_u_pos_h(dx, dy), dy > 0.0h);
}

fn u_sector_bitmask_h(u_min: f16, u_max: f16) -> u32 {
    let b_start = min(u32(max(f32(u_min) * 32.0 + 0.5, 0.0)), 32u);
    let b_end = min(u32(max(f32(u_max) * 32.0 + 0.5, 0.0)), 32u);
    let count = b_end - b_start;
    return select(
        0u,
        (0xffffffffu >> ((32u - count) & 31u)) << (b_start & 31u),
        b_end > b_start,
    );
}

@fragment
fn fs_vbgi_raymarch(in: FsOut) -> @location(0) vec4<f32> {
    let vp_dims_i = max(vec2<i32>(u.viewport.xy), vec2<i32>(1));
    let max_vp_i = vp_dims_i - vec2<i32>(1);
    let ao_dims_f = max(u.params2.zw, vec2<f32>(1.0));
    let ao_dims_i = max(vec2<i32>(ao_dims_f), vec2<i32>(1));
    let max_ao_i = ao_dims_i - vec2<i32>(1);
    let ao_px = clamp(vec2<i32>(in.position.xy), vec2<i32>(0), max_ao_i);
    let n_packed = textureLoad(norm_tex, ao_px, 0);
    if n_packed.w >= -1e-4 {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    let z_c = textureLoad(depth_pyr_tex, ao_px, 0).r;
    if z_c >= 0.0 {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }

    let inv_p00 = 1.0 / u.proj[0].x;
    let inv_p11 = 1.0 / u.proj[1].y;
    let px_scale = vec2<f32>(2.0 * u.viewport.z * inv_p00, -2.0 * u.viewport.w * inv_p11);
    let px_bias = vec2<f32>((u.viewport.z - 1.0) * inv_p00, (1.0 - u.viewport.w) * inv_p11);
    let p2_xy = vec2<f32>(u.proj[2].x * inv_p00, u.proj[2].y * inv_p11);
    let p3_xy = vec2<f32>(u.proj[3].x * inv_p00, u.proj[3].y * inv_p11);
    let p23 = u.proj[2].w;
    let p33 = u.proj[3].w;

    let same_res = all(ao_dims_i == vp_dims_i);
    let ao_to_vp = u.inv_dims.xy * u.viewport.xy;
    let c_uv = ao_px_to_uv(ao_px);
    var c_px = clamp(ao_px, vec2<i32>(0), max_vp_i);
    if !same_res {
        c_px = clamp(vec2<i32>(c_uv * u.viewport.xy), vec2<i32>(0), max_vp_i);
    }
    let c_cw = z_c * p23 + p33;
    let p_c = vec3<f32>(
        (vec2<f32>(c_px) * px_scale + px_bias) * c_cw - z_c * p2_xy - p3_xy,
        z_c,
    );
    let n_c_f = n_packed.xyz;
    let n_c = vec3<f16>(n_c_f);
    let is_persp = p33 < 0.5;
    let view_dir = vec3<f16>(
        select(vec3<f32>(0.0, 0.0, 1.0), -p_c * inverseSqrt(max(dot(p_c, p_c), 1e-12)), is_persp),
    );

    let r_ao = max(u.params.x, 0.01);
    let r_ao_fade = r_ao * 1.15;
    let inv_r_ao_fade = 1.0 / r_ao_fade;
    let r_gi = r_ao * 2.6;
    let r_gi2 = r_gi * r_gi;
    let r_gi_fade_start = r_gi * 0.60;
    let inv_r_gi_fade_span = 1.0 / max(r_gi - r_gi_fade_start, 1e-5);
    let bias = max(u.params.y, 0.0) + 5e-4 * abs(z_c);
    let ao_intensity_h = f16(clamp(u.params.z, 0.0, 64.0));
    let gi_enabled = u.params2.x > 1e-5;
    let thickness = clamp(u.params2.y, 0.005, 64.0);
    let max_half_i = max((ao_dims_i >> vec2<u32>(1u)) - vec2<i32>(1), vec2<i32>(0));
    let max_pyr_mip = max(i32(u.temporal.w), 0);
    let use_half_norm = max_pyr_mip > 0;

    let z_dist = select(1.0, max(-z_c, 1e-3), is_persp);
    let raw_uv_rad = vec2<f32>(
        r_gi * abs(u.proj[0].x),
        r_gi * abs(u.proj[1].y),
    ) / (2.0 * z_dist);
    let max_comp = max(raw_uv_rad.x, raw_uv_rad.y);
    let uv_scale = min(1.0, 0.30 / max(max_comp, 1e-5));
    let uv_rad_gi = raw_uv_rad * uv_scale;
    let min_step_uv = u.viewport.zw * 1.25;

    let frame_f = u.temporal.x;
    let px_f = vec2<f32>(ao_px);
    let px_t = px_f + vec2<f32>(5.588238 * frame_f);
    let ign_phi = fract(52.9829189 * fract(0.06711056 * px_t.x + 0.00583715 * px_t.y));
    let ign_step = fract(0.754877666 * px_f.x + 0.569840291 * px_f.y + 0.618033989 * frame_f);

    let base_j = 0.35 + 0.50 * ign_step;
    let t0 = base_j * 0.25;
    let t1 = (1.0 + base_j) * 0.25;
    let t2 = (2.0 + base_j) * 0.25;
    let t3 = (3.0 + base_j) * 0.25;
    let step_rad = array<vec2<f32>, 4>(
        max(uv_rad_gi * (t0 * t0), min_step_uv),
        max(uv_rad_gi * (t1 * t1), min_step_uv * 2.0),
        max(uv_rad_gi * (t2 * t2), min_step_uv * 3.0),
        max(uv_rad_gi * (t3 * t3), min_step_uv * 4.0),
    );

    let phi0 = ign_phi * 1.04719755;
    let c60_f = cos(phi0);
    let s60_f = sin(phi0);
    let omegas = array<vec2<f16>, 3>(
        vec2<f16>(f16(c60_f), f16(s60_f)),
        vec2<f16>(f16(0.5 * c60_f - 0.8660254 * s60_f), f16(0.8660254 * c60_f + 0.5 * s60_f)),
        vec2<f16>(f16(-0.5 * c60_f - 0.8660254 * s60_f), f16(0.8660254 * c60_f - 0.5 * s60_f)),
    );

    var occ_accum: f16 = 0.0h;
    var weight_accum: f16 = 0.0h;
    var gi_accum = vec3<f16>(0.0h);
    var bent_accum = vec3<f16>(0.0h);

    for (var slice: u32 = 0u; slice < N_SLICES; slice = slice + 1u) {
        let omega = omegas[slice];
        let dir_v = vec3<f16>(omega.x, omega.y, 0.0h);
        let screen_dir = vec2<f32>(f32(omega.x), -f32(omega.y));
        let abs_dir_ao = abs(screen_dir) * ao_dims_f;

        let ortho_dir = dir_v - dot(dir_v, view_dir) * view_dir;
        let ortho_len2 = dot(ortho_dir, ortho_dir);
        if ortho_len2 <= 1e-6h {
            continue;
        }
        let t_slice = ortho_dir * inverseSqrt(ortho_len2);
        let slice_n = cross(t_slice, view_dir);
        let proj_n_vec = n_c - dot(n_c, slice_n) * slice_n;
        let proj_n_len2 = dot(proj_n_vec, proj_n_vec);
        if proj_n_len2 <= 1e-6h {
            continue;
        }
        let inv_proj_n_len = inverseSqrt(proj_n_len2);
        let proj_n_len = proj_n_len2 * inv_proj_n_len;
        let proj_n = proj_n_vec * inv_proj_n_len;
        let pn_t = dot(proj_n, t_slice);
        let vd_pn = dot(proj_n, view_dir);
        let pn_v = max(vd_pn, 0.0h);
        let s_tangent = pn_v * t_slice - pn_t * view_dir;

        var ao_bitmask: u32 = 0u;
        var gi_bitmask: u32 = 0u;

        for (var side: u32 = 0u; side < 2u; side = side + 1u) {
            let positive_side = side == 0u;
            let neg_side_u = select(1.0h, 0.0h, positive_side);
            let step_dir_uv = select(-screen_dir, screen_dir, positive_side);

            for (var step: u32 = 0u; step < N_STEPS; step = step + 1u) {
                if ao_bitmask == 0xffffffffu && (!gi_enabled || gi_bitmask == 0xffffffffu) {
                    break;
                }
                let rad_uv = step_rad[step];
                let s_uv = c_uv + step_dir_uv * rad_uv;
                if s_uv.x < 0.0 || s_uv.x > 1.0 || s_uv.y < 0.0 || s_uv.y > 1.0 {
                    break;
                }

                let d_ao = abs_dir_ao * rad_uv;
                let dist_ao_px = max(d_ao.x, d_ao.y);
                let raw_mip = select(
                    select(0, 1, dist_ao_px >= 8.0),
                    select(2, 3, dist_ao_px >= 44.0),
                    dist_ao_px >= 20.0,
                );
                let mip = min(raw_mip, max_pyr_mip);
                let shift = vec2<u32>(u32(mip));
                let mip_dims = max(ao_dims_i >> shift, vec2<i32>(1));
                let s_mip_px = clamp(
                    vec2<i32>(s_uv * vec2<f32>(mip_dims)),
                    vec2<i32>(0),
                    mip_dims - vec2<i32>(1),
                );
                let orig_ao_px = min(s_mip_px << shift, max_ao_i);
                var s_px = orig_ao_px;
                if !same_res {
                    s_px = clamp(
                        vec2<i32>((vec2<f32>(orig_ao_px) + vec2<f32>(0.5)) * ao_to_vp),
                        vec2<i32>(0),
                        max_vp_i,
                    );
                }
                if all(s_px == c_px) {
                    continue;
                }
                let z_s = textureLoad(depth_pyr_tex, s_mip_px, mip).r;
                if z_s >= 0.0 {
                    continue;
                }

                let s_cw = z_s * p23 + p33;
                let p_s = vec3<f32>(
                    (vec2<f32>(s_px) * px_scale + px_bias) * s_cw - z_s * p2_xy - p3_xy,
                    z_s,
                );
                let v_f = p_s - p_c;
                let v_dot_n = dot(v_f, n_c_f);
                if v_dot_n <= bias {
                    continue;
                }
                let dist2 = dot(v_f, v_f);
                if dist2 <= 1e-8 || dist2 >= r_gi2 {
                    continue;
                }
                let inv_dist = inverseSqrt(dist2);
                let dist = dist2 * inv_dist;
                if v_dot_n <= bias + dist * 0.015 {
                    continue;
                }

                let v_dir_h = vec3<f16>(v_f * inv_dist);
                let dx_f = dot(v_dir_h, s_tangent);
                let dy_f = dot(v_dir_h, proj_n);
                if dy_f <= 0.0h {
                    continue;
                }
                let thick_scale = f16(min(thickness * inv_dist, 1024.0));
                let dx_b = dx_f + pn_t * thick_scale;
                let dy_b = dy_f - vd_pn * thick_scale;

                let u_f = hemisphere_u_pos_h(dx_f, dy_f);
                let u_b = hemisphere_u_h(dx_b, dy_b, neg_side_u);
                let u_min = min(u_f, u_b);
                let u_max = max(u_f, u_b);

                if dist < r_ao_fade {
                    let q = f16(dist * inv_r_ao_fade);
                    let ao_w = clamp(1.0h - q * q, 0.0h, 1.0h);
                    let u_mid = 0.5h * (u_min + u_max);
                    let half_span = 0.5h * (u_max - u_min) * ao_w;
                    ao_bitmask |= u_sector_bitmask_h(u_mid - half_span, u_mid + half_span);
                }

                if gi_enabled {
                    let gi_mask = u_sector_bitmask_h(u_min, u_max);
                    let new_bits = gi_mask & (~gi_bitmask);
                    if new_bits != 0u {
                        var n_s: vec3<f16>;
                        var valid_emitter: bool;
                        if use_half_norm {
                            let half_px = min(orig_ao_px >> vec2<u32>(1u), max_half_i);
                            let sn_h = textureLoad(norm_half_tex, half_px, 0);
                            n_s = vec3<f16>(sn_h.xyz) * 2.0h - vec3<f16>(1.0h);
                            valid_emitter = sn_h.a > 0.5;
                        } else {
                            let sn = textureLoad(norm_tex, orig_ao_px, 0);
                            n_s = vec3<f16>(sn.xyz);
                            valid_emitter = sn.w < -1e-4;
                        }
                        if valid_emitter {
                            let emitter_facing = smoothstep(-0.05h, 0.25h, -dot(n_s, v_dir_h));
                            if emitter_facing > 1e-3h {
                                let s_full_uv = px_to_uv(s_px);
                                let safe_hdr = max(
                                    vec3<f16>(textureSampleLevel(gi_rad_tex, lin_sampler, s_full_uv, 0.0).rgb),
                                    vec3<f16>(0.0h),
                                );
                                let t_fade = f16(clamp((dist - r_gi_fade_start) * inv_r_gi_fade_span, 0.0, 1.0));
                                let dist_fade = 1.0h - t_fade * t_fade * (3.0h - 2.0h * t_fade);
                                let sector_w = (f16(countOneBits(new_bits)) * (1.0h / 32.0h))
                                    * proj_n_len
                                    * emitter_facing
                                    * dist_fade;
                                gi_accum += safe_hdr * sector_w;
                            }
                        }
                    }
                    gi_bitmask |= gi_mask;
                }
            }
        }

        let open_q = vec4<f16>(
            countOneBits(
                vec4<u32>(~ao_bitmask)
                    & vec4<u32>(0x000000ffu, 0x0000ff00u, 0x00ff0000u, 0xff000000u),
            ),
        );
        let open_total = open_q.x + open_q.y + open_q.z + open_q.w;
        let slice_occ = 1.0h - open_total * (1.0h / 32.0h);
        occ_accum += slice_occ * proj_n_len;
        weight_accum += proj_n_len;

        let bent_s = (0.75h * (open_q.x - open_q.w) + 0.25h * (open_q.y - open_q.z)) * (1.0h / 32.0h);
        let bent_n = (0.62h * (open_q.x + open_q.w) + 0.96h * (open_q.y + open_q.z)) * (1.0h / 32.0h);
        bent_accum += (s_tangent * bent_s + proj_n * bent_n) * proj_n_len;
    }

    let inv_w = 1.0h / max(weight_accum, 1e-4h);
    let mean_occ = clamp(occ_accum * inv_w, 0.0h, 1.0h);
    let bent_normal = normalize(bent_accum + n_c * 1e-3h);
    let bent_align = mix(1.0h, clamp(dot(bent_normal, n_c), 0.35h, 1.0h), 0.25h);
    let raw_vis = clamp(1.0h - mean_occ * ao_intensity_h, 0.0h, 1.0h);
    let ao = select(1.0h, clamp(raw_vis * bent_align, 0.0h, 1.0h), ao_intensity_h > 0.0h);
    let gi = max(gi_accum * inv_w, vec3<f16>(0.0h));
    return vec4<f32>(vec3<f32>(gi), f32(ao));
}
"#
    )
}

pub(in crate::post) fn vbgi_blur_f16_wgsl() -> String {
    format!(
        "{VBGI_COMMON_F16_WGSL}\n{}",
        r#"
@group(0) @binding(1) var norm_tex: texture_2d<f32>;
@group(0) @binding(2) var src_tex: texture_2d<f32>;

const SPATIAL_4_H: vec4<f16> = vec4<f16>(0.882497h, 0.882497h, 0.606531h, 0.606531h);
const SPATIAL_2_H: vec2<f16> = vec2<f16>(0.324652h, 0.324652h);
const LOG2_E: f32 = 1.442695;

fn gi_karis_weight_h(rgb: vec3<f16>) -> f16 {
    let luma = dot(max(rgb, vec3<f16>(0.0h)), vec3<f16>(0.2126h, 0.7152h, 0.0722h));
    return 1.0h / (1.0h + luma * 3.5h);
}

fn blur_vbgi_1d_h(in_pos: vec2<f32>, step_dir: vec2<i32>) -> vec4<f32> {
    let ao_px = clamp_ao_px(vec2<i32>(in_pos));
    let c_norm_packed = textureLoad(norm_tex, ao_px, 0);
    if c_norm_packed.w >= -1e-4 {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }

    let n_c = vec3<f16>(c_norm_packed.xyz);
    let z_c = c_norm_packed.w;
    let neg_inv_sigma_log2 = -LOG2_E / max(max(u.params.x * 0.14, 0.025), 0.025 * abs(z_c));

    let p_m1 = clamp_ao_px(ao_px - step_dir);
    let p_p1 = clamp_ao_px(ao_px + step_dir);
    let p_m2 = clamp_ao_px(ao_px - step_dir * 2);
    let p_p2 = clamp_ao_px(ao_px + step_dir * 2);
    let p_m3 = clamp_ao_px(ao_px - step_dir * 3);
    let p_p3 = clamp_ao_px(ao_px + step_dir * 3);

    let nm1 = textureLoad(norm_tex, p_m1, 0);
    let np1 = textureLoad(norm_tex, p_p1, 0);
    let nm2 = textureLoad(norm_tex, p_m2, 0);
    let np2 = textureLoad(norm_tex, p_p2, 0);
    let nm3 = textureLoad(norm_tex, p_m3, 0);
    let np3 = textureLoad(norm_tex, p_p3, 0);

    let c_val = max(vec4<f16>(textureLoad(src_tex, ao_px, 0)), vec4<f16>(0.0h));
    let sm1 = max(vec4<f16>(textureLoad(src_tex, p_m1, 0)), vec4<f16>(0.0h));
    let sp1 = max(vec4<f16>(textureLoad(src_tex, p_p1, 0)), vec4<f16>(0.0h));
    let sm2 = max(vec4<f16>(textureLoad(src_tex, p_m2, 0)), vec4<f16>(0.0h));
    let sp2 = max(vec4<f16>(textureLoad(src_tex, p_p2, 0)), vec4<f16>(0.0h));
    let sm3 = max(vec4<f16>(textureLoad(src_tex, p_m3, 0)), vec4<f16>(0.0h));
    let sp3 = max(vec4<f16>(textureLoad(src_tex, p_p3, 0)), vec4<f16>(0.0h));

    let valid4 = vec4<bool>(nm1.w < -1e-4, np1.w < -1e-4, nm2.w < -1e-4, np2.w < -1e-4);
    let valid2 = vec2<bool>(nm3.w < -1e-4, np3.w < -1e-4);

    let nd4 = clamp(
        vec4<f16>(
            dot(vec3<f16>(nm1.xyz), n_c),
            dot(vec3<f16>(np1.xyz), n_c),
            dot(vec3<f16>(nm2.xyz), n_c),
            dot(vec3<f16>(np2.xyz), n_c),
        ),
        vec4<f16>(0.0h),
        vec4<f16>(1.0h),
    );
    let nd2 = clamp(
        vec2<f16>(
            dot(vec3<f16>(nm3.xyz), n_c),
            dot(vec3<f16>(np3.xyz), n_c),
        ),
        vec2<f16>(0.0h),
        vec2<f16>(1.0h),
    );
    let nd4_2 = nd4 * nd4;
    let nd2_2 = nd2 * nd2;
    let wn4 = nd4_2 * nd4_2;
    let wn2 = nd2_2 * nd2_2;

    let dz4 = max(
        abs(vec4<f32>(nm1.w, np1.w, nm2.w, np2.w) - vec4<f32>(z_c)) * neg_inv_sigma_log2,
        vec4<f32>(-16.0),
    );
    let dz2 = max(
        abs(vec2<f32>(nm3.w, np3.w) - vec2<f32>(z_c)) * neg_inv_sigma_log2,
        vec2<f32>(-16.0),
    );
    let w4 = select(vec4<f16>(0.0h), SPATIAL_4_H * exp2(vec4<f16>(dz4)) * wn4, valid4);
    let w2 = select(vec2<f16>(0.0h), SPATIAL_2_H * exp2(vec2<f16>(dz2)) * wn2, valid2);

    let kw4 = vec4<f16>(
        gi_karis_weight_h(sm1.rgb),
        gi_karis_weight_h(sp1.rgb),
        gi_karis_weight_h(sm2.rgb),
        gi_karis_weight_h(sp2.rgb),
    );
    let kw2 = vec2<f16>(gi_karis_weight_h(sm3.rgb), gi_karis_weight_h(sp3.rgb));
    let wgi4 = w4 * kw4;
    let wgi2 = w2 * kw2;

    let c_w_gi = f32(gi_karis_weight_h(c_val.rgb));
    let wgi4_f = vec4<f32>(wgi4);
    let wgi2_f = vec2<f32>(wgi2);
    let w4_f = vec4<f32>(w4);
    let w2_f = vec2<f32>(w2);
    let sum_gi = vec3<f32>(c_val.rgb) * c_w_gi
        + vec3<f32>(sm1.rgb) * wgi4_f.x + vec3<f32>(sp1.rgb) * wgi4_f.y
        + vec3<f32>(sm2.rgb) * wgi4_f.z + vec3<f32>(sp2.rgb) * wgi4_f.w
        + vec3<f32>(sm3.rgb) * wgi2_f.x + vec3<f32>(sp3.rgb) * wgi2_f.y;
    let sum_w_gi = c_w_gi + dot(wgi4_f, vec4<f32>(1.0)) + wgi2_f.x + wgi2_f.y;
    let sum_ao = f32(c_val.a)
        + dot(vec4<f32>(f32(sm1.a), f32(sp1.a), f32(sm2.a), f32(sp2.a)), w4_f)
        + f32(sm3.a) * w2_f.x + f32(sp3.a) * w2_f.y;
    let sum_w_ao = 1.0 + dot(w4_f, vec4<f32>(1.0)) + w2_f.x + w2_f.y;

    return vec4<f32>(sum_gi / max(sum_w_gi, 1e-5), sum_ao / sum_w_ao);
}

@fragment
fn fs_vbgi_blur_h(in: FsOut) -> @location(0) vec4<f32> {
    return blur_vbgi_1d_h(in.position.xy, vec2<i32>(1, 0));
}

@fragment
fn fs_vbgi_blur_v(in: FsOut) -> @location(0) vec4<f32> {
    return blur_vbgi_1d_h(in.position.xy, vec2<i32>(0, 1));
}
"#
    )
}

pub(in crate::post) fn vbgi_temporal_f16_wgsl() -> String {
    format!(
        "{VBGI_COMMON_F16_WGSL}\n{}",
        r#"
@group(0) @binding(1) var depth_pyr_tex: texture_2d<f32>;
@group(0) @binding(2) var norm_tex: texture_2d<f32>;
@group(0) @binding(3) var cur_gi_tex: texture_2d<f32>;
@group(0) @binding(4) var hist_gi_tex: texture_2d<f32>;
@group(0) @binding(5) var hist_meta_tex: texture_2d<f32>;
@group(0) @binding(6) var lin_sampler: sampler;

fn load_gi_h(px: vec2<i32>) -> vec4<f16> {
    return max(vec4<f16>(textureLoad(cur_gi_tex, px, 0)), vec4<f16>(0.0h));
}

@fragment
fn fs_vbgi_temporal(in: FsOut) -> @location(0) vec4<f32> {
    let ao_px = clamp_ao_px(vec2<i32>(in.position.xy));
    let n_packed = textureLoad(norm_tex, ao_px, 0);
    if n_packed.w >= -1e-4 {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    let cur_val_f = textureLoad(cur_gi_tex, ao_px, 0);
    if u.temporal.y > 0.5 {
        return cur_val_f;
    }

    let z_c = textureLoad(depth_pyr_tex, ao_px, 0).r;
    if z_c >= 0.0 {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }

    let c_px = clamp_px(vec2<i32>(ao_px_to_uv(ao_px) * u.viewport.xy));
    let c_full_uv = px_to_uv(c_px);
    let c_cw = z_c * u.proj[2].w + u.proj[3].w;
    let p_c = vec3<f32>(
        ((c_full_uv.x * 2.0 - 1.0) * c_cw - z_c * u.proj[2].x - u.proj[3].x) / u.proj[0].x,
        ((1.0 - c_full_uv.y * 2.0) * c_cw - z_c * u.proj[2].y - u.proj[3].y) / u.proj[1].y,
        z_c,
    );
    let n_c = n_packed.xyz;

    let p_prev = (u.cur_to_prev_view * vec4<f32>(p_c, 1.0)).xyz;
    let n_prev_exp = vec3<f16>((u.cur_to_prev_view * vec4<f32>(n_c, 0.0)).xyz);
    let prev_clip = u.prev_proj * vec4<f32>(p_prev, 1.0);
    if prev_clip.w <= 1e-5 {
        return cur_val_f;
    }
    let prev_ndc = prev_clip.xy / prev_clip.w;
    let prev_uv = vec2<f32>(prev_ndc.x * 0.5 + 0.5, 0.5 - prev_ndc.y * 0.5);
    if prev_uv.x < 0.0 || prev_uv.x > 1.0 || prev_uv.y < 0.0 || prev_uv.y > 1.0 {
        return cur_val_f;
    }

    let prev_ao_px = clamp_ao_px(vec2<i32>(prev_uv * u.params2.zw));
    let prev_meta = textureLoad(hist_meta_tex, prev_ao_px, 0);
    if prev_meta.w >= -1e-4 {
        return cur_val_f;
    }
    let rel_dz = abs(prev_meta.w - p_prev.z) / max(abs(p_prev.z), 0.1);
    let n_dot = dot(vec3<f16>(prev_meta.xyz), n_prev_exp);
    if rel_dz > 0.06 || n_dot < 0.85h {
        return cur_val_f;
    }

    let cur_val = max(vec4<f16>(cur_val_f), vec4<f16>(0.0h));
    let max_ao = max(vec2<i32>(u.params2.zw) - vec2<i32>(1), vec2<i32>(0));
    let x0 = max(ao_px.x - 1, 0);
    let x2 = min(ao_px.x + 1, max_ao.x);
    let y0 = max(ao_px.y - 1, 0);
    let y2 = min(ao_px.y + 1, max_ao.y);
    let s00 = load_gi_h(vec2<i32>(x0, y0));
    let s10 = load_gi_h(vec2<i32>(ao_px.x, y0));
    let s20 = load_gi_h(vec2<i32>(x2, y0));
    let s01 = load_gi_h(vec2<i32>(x0, ao_px.y));
    let s21 = load_gi_h(vec2<i32>(x2, ao_px.y));
    let s02 = load_gi_h(vec2<i32>(x0, y2));
    let s12 = load_gi_h(vec2<i32>(ao_px.x, y2));
    let s22 = load_gi_h(vec2<i32>(x2, y2));
    let min_v = min(
        min(min(s00, s10), min(s20, s01)),
        min(min(cur_val, s21), min(s02, min(s12, s22))),
    );
    let max_v = max(
        max(max(s00, s10), max(s20, s01)),
        max(max(cur_val, s21), max(s02, max(s12, s22))),
    );
    let pad = vec4<f16>(0.02h, 0.02h, 0.02h, 0.025h);
    let lo = max(min_v - pad, vec4<f16>(0.0h));
    let hi = vec4<f16>(max_v.rgb + pad.rgb, min(max_v.a + pad.a, 1.0h));
    let hist_val = max(
        vec4<f16>(textureSampleLevel(hist_gi_tex, lin_sampler, prev_uv, 0.0)),
        vec4<f16>(0.0h),
    );
    let clamped_hist = clamp(hist_val, lo, hi);
    let alpha = clamp(u.temporal.z, 0.05, 1.0);
    return mix(vec4<f32>(clamped_hist), vec4<f32>(cur_val), alpha);
}
"#
    )
}
