//! Pass 4 Fullscreen Direct-Lighting Resolve & Temporal Radiance Stabilization WGSL
//! (`fs_restir_accum` + `fs_restir_composite`, `--features compute`).
//!
//! Reads screen-space tile-packed winning light records `[pos_range, weighted_color_emit]` from
//! `reservoirs_final[2 * res_total + 2 * r_idx .. +1]` (`100%` coalesced L1 hits, zero random
//! `lights[]` gathers for point/emissive lights, and zero redundant full-res BVH shadow rays since
//! Pass 1 already shadow-tested every candidate winner), evaluates **deterministic 4-tap bilateral
//! blending** across all 4 surrounding half-res cells (`sum(bw_k * shade(cell_k)) / sum(bw_k)`),
//! and blends temporally across reprojected `prev_rad_tex` (`a = cam_dist`).

use super::compute_wgsl::RESTIR_COMMON_WGSL;

const ACCUM_BINDINGS_WGSL: &str = r#"
@group(0) @binding(0) var<uniform> u: RestirUniforms;
@group(0) @binding(1) var<storage, read> lights: array<GpuRestirLight>;
@group(0) @binding(2) var<storage, read> reservoirs_final: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> hist_curr: array<vec4<u32>>;
@group(0) @binding(4) var curr_depth_tex: texture_depth_2d;
@group(0) @binding(5) var curr_norm_tex: texture_2d<f32>;
@group(0) @binding(6) var curr_diff_tex: texture_2d<f32>;
@group(0) @binding(7) var curr_f0_tex: texture_2d<f32>;
@group(0) @binding(8) var stbn_tex: texture_2d<f32>;
@group(0) @binding(9) var prev_rad_tex: texture_2d<f32>;
@group(0) @binding(10) var rad_sampler: sampler;

struct ResolveVertOut {
    @builtin(position) clip_pos: vec4<f32>,
};

fn f_schlick_vec(cos_theta: f32, f0: vec3<f32>) -> vec3<f32> {
    return f0 + (vec3<f32>(1.0) - f0) * pow5_scalar(clamp(1.0 - cos_theta, 0.0, 1.0));
}

fn approx_ggx_ess(ndotv: f32, roughness: f32) -> f32 {
    let r2 = roughness * roughness;
    let one_minus_v = 1.0 - clamp(ndotv, 0.0, 1.0);
    let edge_loss = r2 * (0.42 * one_minus_v * one_minus_v + 0.14);
    let rough_loss = r2 * r2 * 0.36;
    return clamp(1.0 - edge_loss - rough_loss, 0.25, 1.0);
}

// Evaluates Cook-Torrance GGX + Turquin multi-scattering from a screen-space packed light sample
// `(pr, ce)` with zero random `lights[]` gather for point/emissive lights (`pr.w >= 0.0`).
fn eval_packed_tap_brdf(
    pr: vec4<f32>,
    ce: vec4<f32>,
    world_pos: vec3<f32>,
    n: vec3<f32>,
    v: vec3<f32>,
    ndotv: f32,
    alpha2: f32,
    k_direct: f32,
    diff_rgb: vec3<f32>,
    f0_rgb: vec3<f32>,
    ms_comp: vec3<f32>,
) -> vec3<f32> {
    if (pr.w > -1.5 && pr.w < -0.5) {
        return vec3<f32>(0.0);
    }
    let to_light = pr.xyz - world_pos;
    let ndot_u = dot(n, to_light);
    if (ndot_u <= 0.0) {
        return vec3<f32>(0.0);
    }
    let dist2 = dot(to_light, to_light);
    let inv_d = inverseSqrt(max(dist2, 1e-8));
    let l = to_light * inv_d;
    let ndotl = ndot_u * inv_d;
    if (ndotl <= 1e-5) {
        return vec3<f32>(0.0);
    }

    var atten = 1.0 / max(dist2, ce.w * ce.w);
    if (pr.w > 0.0) {
        let c2 = pr.w * pr.w;
        if (dist2 >= c2) {
            return vec3<f32>(0.0);
        }
        let ratio2 = dist2 / c2;
        let win = max(1.0 - ratio2 * ratio2, 0.0);
        atten = atten * (win * win);
    } else if (pr.w < -1.5) {
        let l_idx = min(u32(-pr.w - 1.5), u.counts_a.x - 1u);
        let cutoff = lights[l_idx].pos_range.w;
        if (cutoff > 0.0) {
            let c2 = cutoff * cutoff;
            if (dist2 >= c2) {
                return vec3<f32>(0.0);
            }
            let ratio2 = dist2 / c2;
            let win = max(1.0 - ratio2 * ratio2, 0.0);
            atten = atten * (win * win);
        }
        let dc = lights[l_idx].dir_cos_outer;
        let cos_cone = dot(-l, dc.xyz);
        let t = clamp((cos_cone - dc.w) * lights[l_idx].inv_cone_delta, 0.0, 1.0);
        if (t <= 0.0) {
            return vec3<f32>(0.0);
        }
        atten = atten * (t * t * (3.0 - 2.0 * t));
    }

    let vdotl = dot(v, l);
    let inv_h = inverseSqrt(max(2.0 + 2.0 * vdotl, 1e-6));
    let ndoth = clamp((ndotv + ndotl) * inv_h, 0.0, 1.0);
    let vdoth = clamp((1.0 + vdotl) * inv_h, 0.0, 1.0);

    let denom = ndoth * ndoth * (alpha2 - 1.0) + 1.0;
    let d_ggx = alpha2 / max(PI * denom * denom, 1e-8);
    let omk = 1.0 - k_direct;
    let vis_smith = 0.25 / max((ndotv * omk + k_direct) * (ndotl * omk + k_direct), 1e-5);
    let f = f_schlick_vec(vdoth, f0_rgb);

    let spec = min(d_ggx * vis_smith, 64.0) * f * ms_comp;
    let diff = (vec3<f32>(1.0) - f) * diff_rgb * (1.0 / PI);
    var rgb = (diff + spec) * (ce.rgb * (atten * ndotl));

    let max_luma = u.params_b.x;
    if (max_luma > 0.0) {
        let luma = luminance_rgb(rgb);
        if (luma > max_luma) {
            rgb = rgb * (max_luma / luma);
        }
    }
    return rgb;
}

@vertex
fn vs_restir_accum(@builtin(vertex_index) vi: u32) -> ResolveVertOut {
    let uv = vec2<f32>(f32((vi << 1u) & 2u), f32(vi & 2u));
    var out: ResolveVertOut;
    out.clip_pos = vec4<f32>(uv * 2.0 - 1.0, 0.0, 1.0);
    return out;
}
"#;

const ACCUM_STEADY_FS_WGSL: &str = r#"
@fragment
fn fs_restir_accum(in: ResolveVertOut) -> @location(0) vec4<f32> {
    let w = u32(u.viewport.x);
    let h = u32(u.viewport.y);
    let px_u = vec2<u32>(u32(in.clip_pos.x), u32(in.clip_pos.y));
    if (px_u.x >= w || px_u.y >= h || u.counts_a.x == 0u) {
        return vec4<f32>(0.0);
    }

    let px = vec2<i32>(i32(px_u.x), i32(px_u.y));
    let d = textureLoad(curr_depth_tex, px, 0);
    if (d >= 0.99999) {
        return vec4<f32>(0.0);
    }
    let nr = textureLoad(curr_norm_tex, px, 0);
    if (nr.w < 0.5) {
        return vec4<f32>(0.0);
    }
    let uv = (vec2<f32>(px) + vec2<f32>(0.5)) * u.viewport.zw;
    let world_pos = unproject_world(uv, d, u.inv_view_proj);
    let n = decode_oct_01(nr.xy);
    let to_cam = u.camera_pos_hdr.xyz - world_pos;
    let cam_dist = max(length(to_cam), 1e-4);
    let stored_dist = min(cam_dist, 65000.0);

    let rw = u.res_dims.x;
    let rh = u.res_dims.y;
    let res_total = rw * rh;
    let pack_offset = 2u * res_total;
    var curr_rgb = vec3<f32>(0.0);
    var tap_min_rgb = vec3<f32>(1e9);
    var tap_max_rgb = vec3<f32>(0.0);

    if (u.res_dims.z <= 1u) {
        // 1:1 full-resolution reservoir path (`full_res_reservoirs == true`, unchanged).
        let pb = pack_offset + 2u * (px_u.y * rw + px_u.x);
        let pr = bitcast<vec4<f32>>(reservoirs_final[pb]);
        if (!(pr.w > -1.5 && pr.w < -0.5)) {
            let ce = bitcast<vec4<f32>>(reservoirs_final[pb + 1u]);
            let da = textureLoad(curr_diff_tex, px, 0);
            let fm = textureLoad(curr_f0_tex, px, 0);
            let diff_rgb = da.rgb * da.rgb;
            let f0_rgb = fm.rgb * fm.rgb;
            let roughness = clamp(nr.z, 0.04, 1.0);
            let alpha = max(roughness * roughness, 0.002);
            let alpha2 = alpha * alpha;
            let r1 = roughness + 1.0;
            let k_direct = (r1 * r1) * 0.125;
            let v = to_cam / cam_dist;
            let ndotv = max(dot(n, v), 1e-4);
            var ms_comp = vec3<f32>(1.0);
            if (u.params_b.y > 0.5) {
                let e_ss = approx_ggx_ess(ndotv, roughness);
                ms_comp = vec3<f32>(1.0) + f0_rgb * (1.0 / e_ss - 1.0);
            }
            curr_rgb = eval_packed_tap_brdf(
                pr, ce, world_pos, n, v, ndotv, alpha2, k_direct, diff_rgb, f0_rgb, ms_comp,
            );
        }
        tap_min_rgb = curr_rgb;
        tap_max_rgb = curr_rgb;
    } else {
        // Deterministic 4-tap bilateral blending across all 4 valid half-res reservoirs
        // (`sum(bw_k * shade(cell_k)) / sum(bw_k)`, nearest-cell fallback when `sum_b <= 1e-7`).
        let surf_oct_i = vec2<i32>(i32(nr.x * 255.0 + 0.5), i32(nr.y * 255.0 + 0.5));
        let jit = curr_subpixel_jitter();
        let res_f = (vec2<f32>(px - jit) - vec2<f32>(0.5)) * 0.5;
        let base_rc = vec2<i32>(floor(res_f));
        let frac_xy = clamp(res_f - vec2<f32>(base_rc), vec2<f32>(0.0), vec2<f32>(1.0));
        let res_max = vec2<i32>(i32(rw) - 1, i32(rh) - 1);
        let plane_limit = u.params_a.y * max(cam_dist, 0.35);

        var b_weights = vec4<f32>(0.0);
        var cell_indices = vec4<u32>(0u);
        var sum_b = 0.0;

        for (var k: u32 = 0u; k < 4u; k = k + 1u) {
            let ox = i32(k & 1u);
            let oy = i32((k >> 1u) & 1u);
            let rc = clamp(base_rc + vec2<i32>(ox, oy), vec2<i32>(0), res_max);
            let r_idx = u32(rc.y) * rw + u32(rc.x);
            cell_indices[k] = r_idx;

            let cs = hist_curr[res_total + r_idx];
            if (cs.w == 0u) {
                continue;
            }
            let d_oct = abs(surf_oct_i.x - i32(cs.w & 255u)) + abs(surf_oct_i.y - i32((cs.w >> 8u) & 255u));
            if (d_oct > 46) {
                continue;
            }
            let cell_pos = vec3<f32>(bitcast<f32>(cs.x), bitcast<f32>(cs.y), bitcast<f32>(cs.z));
            let plane_err = abs(dot(n, cell_pos - world_pos));
            if (plane_err > plane_limit) {
                continue;
            }

            let wx = select(1.0 - frac_xy.x, frac_xy.x, ox == 1);
            let wy = select(1.0 - frac_xy.y, frac_xy.y, oy == 1);
            let w_bilin = max(wx * wy, 0.02);
            let depth_sim = 1.0 - clamp(plane_err / max(plane_limit, 1e-4), 0.0, 0.95);
            let bw = w_bilin * depth_sim;
            b_weights[k] = bw;
            sum_b = sum_b + bw;
        }

        if (sum_b <= 1e-7) {
            let near_rc = clamp(vec2<i32>(round(res_f)), vec2<i32>(0), res_max);
            cell_indices = vec4<u32>(u32(near_rc.y) * rw + u32(near_rc.x), 0u, 0u, 0u);
            b_weights = vec4<f32>(1.0, 0.0, 0.0, 0.0);
            sum_b = 1.0;
        }

        let da = textureLoad(curr_diff_tex, px, 0);
        let fm = textureLoad(curr_f0_tex, px, 0);
        let diff_rgb = da.rgb * da.rgb;
        let f0_rgb = fm.rgb * fm.rgb;
        let roughness = clamp(nr.z, 0.04, 1.0);
        let alpha = max(roughness * roughness, 0.002);
        let alpha2 = alpha * alpha;
        let r1 = roughness + 1.0;
        let k_direct = (r1 * r1) * 0.125;
        let v = to_cam / cam_dist;
        let ndotv = max(dot(n, v), 1e-4);
        var ms_comp = vec3<f32>(1.0);
        if (u.params_b.y > 0.5) {
            let e_ss = approx_ggx_ess(ndotv, roughness);
            ms_comp = vec3<f32>(1.0) + f0_rgb * (1.0 / e_ss - 1.0);
        }

        var accum_rgb = vec3<f32>(0.0);
        for (var k: u32 = 0u; k < 4u; k = k + 1u) {
            let bw = b_weights[k];
            if (bw <= 0.0) {
                continue;
            }
            let pb = pack_offset + 2u * cell_indices[k];
            let pr = bitcast<vec4<f32>>(reservoirs_final[pb]);
            var c_k = vec3<f32>(0.0);
            if (!(pr.w > -1.5 && pr.w < -0.5)) {
                let ce = bitcast<vec4<f32>>(reservoirs_final[pb + 1u]);
                c_k = eval_packed_tap_brdf(
                    pr, ce, world_pos, n, v, ndotv, alpha2, k_direct, diff_rgb, f0_rgb, ms_comp,
                );
            }
            tap_min_rgb = min(tap_min_rgb, c_k);
            tap_max_rgb = max(tap_max_rgb, c_k);
            accum_rgb = accum_rgb + c_k * bw;
        }
        if (tap_min_rgb.x > 1e8) {
            tap_min_rgb = vec3<f32>(0.0);
        }
        curr_rgb = accum_rgb / sum_b;
    }

    var out_rgb = max(curr_rgb, vec3<f32>(0.0));

    if ((u.counts_b.z & 1u) != 0u) {
        let prev_clip = u.prev_view_proj * vec4<f32>(world_pos, 1.0);
        if (prev_clip.w > 1e-4) {
            let prev_ndc = prev_clip.xyz / prev_clip.w;
            let prev_uv = vec2<f32>(prev_ndc.x * 0.5 + 0.5, 0.5 - prev_ndc.y * 0.5);
            if (prev_uv.x > 0.001 && prev_uv.x < 0.999 && prev_uv.y > 0.001 && prev_uv.y < 0.999) {
                let prev_s = textureSampleLevel(prev_rad_tex, rad_sampler, prev_uv, 0.0);
                let exp_dist = length(u.prev_camera_pos.xyz - world_pos);
                if (prev_s.a > 0.0 && abs(prev_s.a - exp_dist) <= 0.10 * max(exp_dist, 0.4)) {
                    let env_lo = min(tap_min_rgb, out_rgb);
                    let env_hi = max(tap_max_rgb, out_rgb);
                    let slack = max(out_rgb * 0.85, vec3<f32>(0.08));
                    let clamped_prev = clamp(
                        prev_s.rgb,
                        max(env_lo - slack, vec3<f32>(0.0)),
                        env_hi + slack * 1.35,
                    );
                    out_rgb = mix(clamped_prev, out_rgb, 0.15);
                }
            }
        }
    }

    return vec4<f32>(max(out_rgb, vec3<f32>(0.0)), stored_dist);
}
"#;

const ACCUM_COLD_FS_WGSL: &str = r#"
@fragment
fn fs_restir_accum(in: ResolveVertOut) -> @location(0) vec4<f32> {
    let w = u32(u.viewport.x);
    let h = u32(u.viewport.y);
    let px_u = vec2<u32>(u32(in.clip_pos.x), u32(in.clip_pos.y));
    if (px_u.x >= w || px_u.y >= h || u.counts_a.x == 0u) {
        return vec4<f32>(0.0);
    }

    let px = vec2<i32>(i32(px_u.x), i32(px_u.y));
    let d = textureLoad(curr_depth_tex, px, 0);
    if (d >= 0.99999) {
        return vec4<f32>(0.0);
    }
    let nr = textureLoad(curr_norm_tex, px, 0);
    if (nr.w < 0.5) {
        return vec4<f32>(0.0);
    }
    let uv = (vec2<f32>(px) + vec2<f32>(0.5)) * u.viewport.zw;
    let world_pos = unproject_world(uv, d, u.inv_view_proj);
    let surf_oct_i = vec2<i32>(i32(nr.x * 255.0 + 0.5), i32(nr.y * 255.0 + 0.5));
    let n = decode_oct_01(nr.xy);
    let to_cam = u.camera_pos_hdr.xyz - world_pos;
    let cam_dist = max(length(to_cam), 1e-4);
    let stored_dist = min(cam_dist, 65000.0);

    let da = textureLoad(curr_diff_tex, px, 0);
    let fm = textureLoad(curr_f0_tex, px, 0);
    let diff_rgb = da.rgb * da.rgb;
    let f0_rgb = fm.rgb * fm.rgb;
    let roughness = clamp(nr.z, 0.04, 1.0);
    let alpha = max(roughness * roughness, 0.002);
    let alpha2 = alpha * alpha;
    let r1 = roughness + 1.0;
    let k_direct = (r1 * r1) * 0.125;
    let v = to_cam / cam_dist;
    let ndotv = max(dot(n, v), 1e-4);
    var ms_comp = vec3<f32>(1.0);
    if (u.params_b.y > 0.5) {
        let e_ss = approx_ggx_ess(ndotv, roughness);
        ms_comp = vec3<f32>(1.0) + f0_rgb * (1.0 / e_ss - 1.0);
    }

    let rw = u.res_dims.x;
    let rh = u.res_dims.y;
    let res_total = rw * rh;
    let pack_offset = 2u * res_total;
    let jit = curr_subpixel_jitter();
    let res_f = (vec2<f32>(px - jit) - vec2<f32>(0.5)) * 0.5;
    let center_rc = clamp(vec2<i32>(round(res_f)), vec2<i32>(0), vec2<i32>(i32(rw) - 1, i32(rh) - 1));
    let res_max = vec2<i32>(i32(rw) - 1, i32(rh) - 1);
    let plane_limit = u.params_a.y * max(cam_dist, 0.35);
    let rough_i = i32(roughness * 254.0 + 1.5);

    let stbn = textureLoad(stbn_tex, vec2<i32>(i32(px_u.x & 63u), i32(px_u.y & 63u)), 0);
    let base_angle = stbn.x * TAU;
    var dir_sc = vec2<f32>(cos(base_angle), sin(base_angle));
    let disk_radius_cells = mix(2.0, 7.0, clamp(roughness * 1.25, 0.0, 1.0));

    var accum_rgb = vec3<f32>(0.0);
    var sum_w = 0.0;

    {
        let r0_idx = u32(center_rc.y) * rw + u32(center_rc.x);
        let cs0 = hist_curr[res_total + r0_idx];
        if (cs0.w != 0u) {
            let d_oct = abs(surf_oct_i.x - i32(cs0.w & 255u)) + abs(surf_oct_i.y - i32((cs0.w >> 8u) & 255u));
            let cell_pos = vec3<f32>(bitcast<f32>(cs0.x), bitcast<f32>(cs0.y), bitcast<f32>(cs0.z));
            let plane_err = abs(dot(n, cell_pos - world_pos));
            if (d_oct <= 46 && plane_err <= plane_limit) {
                let pb = pack_offset + 2u * r0_idx;
                let pr = bitcast<vec4<f32>>(reservoirs_final[pb]);
                if (!(pr.w > -1.5 && pr.w < -0.5)) {
                    let ce = bitcast<vec4<f32>>(reservoirs_final[pb + 1u]);
                    accum_rgb = eval_packed_tap_brdf(
                        pr, ce, world_pos, n, v, ndotv, alpha2, k_direct, diff_rgb, f0_rgb, ms_comp,
                    );
                }
                sum_w = 1.0;
            }
        }
    }

    for (var tap: u32 = 0u; tap < 12u; tap = tap + 1u) {
        let r_frac = sqrt((f32(tap) + 0.5) * (1.0 / 12.0));
        let offset = vec2<f32>(dir_sc * (disk_radius_cells * r_frac));
        dir_sc = vec2<f32>(
            dir_sc.x * -0.73736888 - dir_sc.y * 0.67549029,
            dir_sc.x * 0.67549029 + dir_sc.y * -0.73736888,
        );
        let rc = vec2<i32>(round(res_f + offset));
        if (rc.x < 0 || rc.x > res_max.x || rc.y < 0 || rc.y > res_max.y) {
            continue;
        }
        let r_idx = u32(rc.y) * rw + u32(rc.x);
        let cs = hist_curr[res_total + r_idx];
        if (cs.w == 0u) {
            continue;
        }
        let d_oct = abs(surf_oct_i.x - i32(cs.w & 255u)) + abs(surf_oct_i.y - i32((cs.w >> 8u) & 255u));
        let d_rough = abs(rough_i - i32((cs.w >> 16u) & 255u));
        if (d_oct > 36 || d_rough > 64) {
            continue;
        }
        let cell_pos = vec3<f32>(bitcast<f32>(cs.x), bitcast<f32>(cs.y), bitcast<f32>(cs.z));
        let plane_err = abs(dot(n, cell_pos - world_pos));
        if (plane_err > plane_limit) {
            continue;
        }
        let spatial_w = exp(-1.15 * r_frac * r_frac);
        let normal_w = 1.0 - f32(d_oct) * (1.0 / 40.0);
        let depth_w = 1.0 - clamp(plane_err / max(plane_limit, 1e-4), 0.0, 0.94);
        let bw = spatial_w * normal_w * depth_w;
        let pb = pack_offset + 2u * r_idx;
        let pr = bitcast<vec4<f32>>(reservoirs_final[pb]);
        if (!(pr.w > -1.5 && pr.w < -0.5)) {
            let ce = bitcast<vec4<f32>>(reservoirs_final[pb + 1u]);
            accum_rgb = accum_rgb + eval_packed_tap_brdf(
                pr, ce, world_pos, n, v, ndotv, alpha2, k_direct, diff_rgb, f0_rgb, ms_comp,
            ) * bw;
        }
        sum_w = sum_w + bw;
    }

    var direct_rgb = vec3<f32>(0.0);
    if (sum_w > 1e-7) {
        direct_rgb = accum_rgb / sum_w;
    } else {
        let pb = pack_offset + 2u * (u32(center_rc.y) * rw + u32(center_rc.x));
        let pr = bitcast<vec4<f32>>(reservoirs_final[pb]);
        if (!(pr.w > -1.5 && pr.w < -0.5)) {
            let ce = bitcast<vec4<f32>>(reservoirs_final[pb + 1u]);
            direct_rgb = eval_packed_tap_brdf(
                pr, ce, world_pos, n, v, ndotv, alpha2, k_direct, diff_rgb, f0_rgb, ms_comp,
            );
        }
    }

    return vec4<f32>(max(direct_rgb, vec3<f32>(0.0)), stored_dist);
}
"#;

const COMPOSITE_WGSL: &str = r#"
@group(0) @binding(0) var<uniform> u: RestirUniforms;
@group(0) @binding(1) var curr_rad_tex: texture_2d<f32>;
@group(0) @binding(2) var curr_depth_tex: texture_depth_2d;

struct CompositeVertOut {
    @builtin(position) clip_pos: vec4<f32>,
};

@vertex
fn vs_restir_composite(@builtin(vertex_index) vi: u32) -> CompositeVertOut {
    let uv = vec2<f32>(f32((vi << 1u) & 2u), f32(vi & 2u));
    var out: CompositeVertOut;
    out.clip_pos = vec4<f32>(uv * 2.0 - 1.0, 0.0, 1.0);
    return out;
}

@fragment
fn fs_restir_composite(in: CompositeVertOut) -> @location(0) vec4<f32> {
    let w = u32(u.viewport.x);
    let h = u32(u.viewport.y);
    let px_u = vec2<u32>(u32(in.clip_pos.x), u32(in.clip_pos.y));
    if (px_u.x >= w || px_u.y >= h || u.counts_a.x == 0u) {
        return vec4<f32>(0.0);
    }
    let px = vec2<i32>(i32(px_u.x), i32(px_u.y));
    let rad = textureLoad(curr_rad_tex, px, 0);
    if (rad.a <= 0.0 || dot(rad.rgb, vec3<f32>(1.0)) <= 1e-7) {
        return vec4<f32>(0.0);
    }

    //@hook:    let d = textureLoad(curr_depth_tex, px, 0);
    //@hook:    let uv = (vec2<f32>(px) + vec2<f32>(0.5)) * u.viewport.zw;
    //@hook:    let world_pos = unproject_world(uv, d, u.inv_view_proj);
    //@hook:    var out_rgb = _relic_hook(rad.rgb, world_pos);
    var out_rgb = rad.rgb; //@nohook
    if (u.camera_pos_hdr.w < 0.5) {
        let exp_c = max(out_rgb, vec3<f32>(0.0)) * max(u.params_b.z, 0.01);
        out_rgb = exp_c / (vec3<f32>(1.0) + exp_c);
    }
    return vec4<f32>(max(out_rgb, vec3<f32>(0.0)), 0.0);
}
"#;

/// Builds the direct-lighting resolve + temporal radiance stabilization WGSL (`Rgba16Float` output).
pub(crate) fn build_accum_wgsl(cold: bool) -> String {
    let fs_body = if cold {
        ACCUM_COLD_FS_WGSL
    } else {
        ACCUM_STEADY_FS_WGSL
    };
    format!("{RESTIR_COMMON_WGSL}\n{ACCUM_BINDINGS_WGSL}\n{fs_body}")
}

/// Builds the lightweight additive fullscreen composite WGSL onto the scene HDR/LDR target.
pub(crate) fn build_composite_wgsl() -> String {
    format!("{RESTIR_COMMON_WGSL}\n{COMPOSITE_WGSL}")
}
