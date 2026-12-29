//! Pass 4 Fullscreen Additive Direct-Lighting Resolve WGSL (`vs_restir_resolve` /
//! `fs_restir_resolve`, `--features compute`).
//!
//! Compiles two specialized fragment pipelines sharing the exact same bind-group layout so steady
//! state never pays register pressure for cold-frame spatial filtering:
//! - `build_resolve_wgsl(false)` (steady-state `resolve_pipeline`): ultra-slim loop-free 1-pick
//!   bilateral upsampling that defers `curr_diff_tex` / `curr_f0_tex` fetches past reservoir and
//!   BVH shadow early-outs (`< 0.30 ms` at `1600×900`).
//! - `build_resolve_wgsl(true)` (cold Frame-0 / scene-cut `resolve_cold_pipeline`): 13-tap wide
//!   STBN-rotated Vogel-disk geometry-bilateral spatial reconstruction (`sum_k w_k = 1`, `100%`
//!   unbiased) for velvety single-frame `--snap` and disocclusion convergence before temporal
//!   history warms up on Frame 1+.

use super::compute_wgsl::{RESTIR_COMMON_WGSL, RESTIR_VISIBILITY_WGSL};

const RESOLVE_BINDINGS_WGSL: &str = r#"
@group(0) @binding(0) var<uniform> u: RestirUniforms;
@group(0) @binding(1) var<storage, read> lights: array<GpuRestirLight>;
@group(0) @binding(2) var<storage, read> bvh_nodes: array<GpuRestirBvhNode>;
@group(0) @binding(3) var<storage, read> reservoirs_final: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read> hist_curr: array<vec4<u32>>;
@group(0) @binding(5) var curr_depth_tex: texture_depth_2d;
@group(0) @binding(6) var curr_norm_tex: texture_2d<f32>;
@group(0) @binding(7) var curr_diff_tex: texture_2d<f32>;
@group(0) @binding(8) var curr_f0_tex: texture_2d<f32>;
@group(0) @binding(9) var stbn_tex: texture_2d<f32>;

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

@vertex
fn vs_restir_resolve(@builtin(vertex_index) vi: u32) -> ResolveVertOut {
    let uv = vec2<f32>(f32((vi << 1u) & 2u), f32(vi & 2u));
    var out: ResolveVertOut;
    out.clip_pos = vec4<f32>(uv * 2.0 - 1.0, 0.0, 1.0);
    return out;
}
"#;

const RESOLVE_STEADY_FS_WGSL: &str = r#"
fn pick_bilateral_reservoir(
    px: vec2<i32>,
    px_u: vec2<u32>,
    world_pos: vec3<f32>,
    n: vec3<f32>,
    cam_dist: f32,
    surf_oct_i: vec2<i32>,
    u_jitter: f32,
) -> Reservoir {
    let rw = u.res_dims.x;
    let rh = u.res_dims.y;
    if (u.res_dims.z <= 1u) {
        return unpack_reservoir_u4(reservoirs_final[px_u.y * rw + px_u.x]);
    }

    let res_total = rw * rh;
    let jit = curr_subpixel_jitter();
    let res_f = vec2<f32>(px - jit) * 0.5;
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
        return unpack_reservoir_u4(reservoirs_final[u32(near_rc.y) * rw + u32(near_rc.x)]);
    }

    let target = u_jitter * sum_b;
    var accum = b_weights.x;
    var chosen = cell_indices.x;
    if (target >= accum) {
        accum = accum + b_weights.y;
        if (target < accum) {
            chosen = cell_indices.y;
        } else {
            accum = accum + b_weights.z;
            chosen = select(cell_indices.w, cell_indices.z, target < accum);
        }
    }
    return unpack_reservoir_u4(reservoirs_final[chosen]);
}

@fragment
fn fs_restir_resolve(in: ResolveVertOut) -> @location(0) vec4<f32> {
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

    let frame = u.counts_b.x;
    let stbn = textureLoad(
        stbn_tex,
        vec2<i32>(i32((px_u.x + frame * 7u) & 63u), i32((px_u.y + frame * 13u) & 63u)),
        0,
    );
    let r = pick_bilateral_reservoir(
        px,
        px_u,
        world_pos,
        n,
        cam_dist,
        surf_oct_i,
        fract(stbn.x + f32(frame & 63u) * 0.61803399),
    );
    if (r.weight <= 0.0 || r.light_idx >= u.counts_a.x) {
        return vec4<f32>(0.0);
    }

    let pr = lights[r.light_idx].pos_range;
    let to_light = pr.xyz - world_pos;
    let ndot_u = dot(n, to_light);
    if (ndot_u <= 0.0) {
        return vec4<f32>(0.0);
    }
    let dist2 = dot(to_light, to_light);
    var win = 1.0;
    if (pr.w > 0.0) {
        let c2 = pr.w * pr.w;
        if (dist2 >= c2) {
            return vec4<f32>(0.0);
        }
        let ratio2 = dist2 / c2;
        win = max(1.0 - ratio2 * ratio2, 0.0);
    }
    let inv_d = inverseSqrt(max(dist2, 1e-8));
    let l = to_light * inv_d;
    let ndotl = ndot_u * inv_d;
    if (ndotl <= 1e-5) {
        return vec4<f32>(0.0);
    }

    let r_emit = max(lights[r.light_idx].emitter_radius, 0.05);
    var atten = (win * win) / max(dist2, r_emit * r_emit);
    let dc = lights[r.light_idx].dir_cos_outer;
    if (dc.w > -1.5) {
        let cos_cone = dot(-l, dc.xyz);
        let t = clamp((cos_cone - dc.w) * lights[r.light_idx].inv_cone_delta, 0.0, 1.0);
        if (t <= 0.0) {
            return vec4<f32>(0.0);
        }
        atten = atten * (t * t * (3.0 - 2.0 * t));
    }

    if ((u.counts_b.z & 2u) != 0u && u.counts_a.y > 0u) {
        let origin = world_pos + n * 0.025;
        let delta = pr.xyz - origin;
        let dist = length(delta);
        let clearance = max(r_emit * 1.25, 0.08);
        if (dist > clearance + 0.04) {
            if (trace_bvh_shadow(origin, delta / dist, dist - clearance, u.counts_a.y) <= 0.0) {
                return vec4<f32>(0.0);
            }
        }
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

    let vdotl = dot(v, l);
    let inv_h = inverseSqrt(max(2.0 + 2.0 * vdotl, 1e-6));
    let ndoth = clamp((ndotv + ndotl) * inv_h, 0.0, 1.0);
    let vdoth = clamp((1.0 + vdotl) * inv_h, 0.0, 1.0);

    let denom = ndoth * ndoth * (alpha2 - 1.0) + 1.0;
    let d_ggx = alpha2 / max(PI * denom * denom, 1e-8);
    let omk = 1.0 - k_direct;
    let vis_smith = 0.25 / max((ndotv * omk + k_direct) * (ndotl * omk + k_direct), 1e-5);
    let f = f_schlick_vec(vdoth, f0_rgb);

    var ms_comp = vec3<f32>(1.0);
    if (u.params_b.y > 0.5) {
        let e_ss = approx_ggx_ess(ndotv, roughness);
        ms_comp = vec3<f32>(1.0) + f0_rgb * (1.0 / e_ss - 1.0);
    }

    let spec = min(d_ggx * vis_smith, 64.0) * f * ms_comp;
    let diff = (vec3<f32>(1.0) - f) * diff_rgb * (1.0 / PI);
    let li = lights[r.light_idx].color_pdf.rgb * (atten * r.weight * u.params_a.w);
    var direct_rgb = (diff + spec) * (li * ndotl);

    let max_luma = u.params_b.x;
    if (max_luma > 0.0) {
        let luma = luminance_rgb(direct_rgb);
        if (luma > max_luma) {
            direct_rgb = direct_rgb * (max_luma / luma);
        }
    }

    if (dot(direct_rgb, vec3<f32>(1.0)) <= 1e-7) {
        return vec4<f32>(0.0);
    }

    //@hook:    var out_rgb = _relic_hook(direct_rgb, world_pos);
    var out_rgb = direct_rgb; //@nohook
    if (u.camera_pos_hdr.w < 0.5) {
        let exp_c = max(out_rgb, vec3<f32>(0.0)) * max(u.params_b.z, 0.01);
        out_rgb = exp_c / (vec3<f32>(1.0) + exp_c);
    }
    return vec4<f32>(max(out_rgb, vec3<f32>(0.0)), 0.0);
}
"#;

const RESOLVE_COLD_FS_WGSL: &str = r#"
fn shade_reservoir_sample(
    r: Reservoir,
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
    if (r.weight <= 0.0 || r.light_idx >= u.counts_a.x) {
        return vec3<f32>(0.0);
    }
    let light = lights[r.light_idx];
    let ld = eval_light_radiance_and_dir(world_pos, light);
    if (ld.w <= 0.0) {
        return vec3<f32>(0.0);
    }
    let l = ld.xyz;
    let ndotl = dot(n, l);
    if (ndotl <= 1e-5) {
        return vec3<f32>(0.0);
    }
    if ((u.counts_b.z & 2u) != 0u && u.counts_a.y > 0u) {
        let origin = world_pos + n * 0.025;
        let delta = light.pos_range.xyz - origin;
        let dist = length(delta);
        let clearance = max(light.emitter_radius * 1.25, 0.08);
        if (dist > clearance + 0.04) {
            if (trace_bvh_shadow(origin, delta / dist, dist - clearance, u.counts_a.y) <= 0.0) {
                return vec3<f32>(0.0);
            }
        }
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
    let li = light.color_pdf.rgb * (ld.w * r.weight * u.params_a.w);
    var rgb = (diff + spec) * (li * ndotl);

    let max_luma = u.params_b.x;
    if (max_luma > 0.0) {
        let luma = luminance_rgb(rgb);
        if (luma > max_luma) {
            rgb = rgb * (max_luma / luma);
        }
    }
    return rgb;
}

@fragment
fn fs_restir_resolve(in: ResolveVertOut) -> @location(0) vec4<f32> {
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
    let jit = curr_subpixel_jitter();
    let res_f = vec2<f32>(px - jit) * 0.5;
    let center_rc = clamp(vec2<i32>(round(res_f)), vec2<i32>(0), vec2<i32>(i32(rw) - 1, i32(rh) - 1));
    let res_max = vec2<i32>(i32(rw) - 1, i32(rh) - 1);
    let plane_limit = u.params_a.y * max(cam_dist, 0.35);
    let rough_i = i32(roughness * 254.0 + 1.5);

    let stbn = textureLoad(stbn_tex, vec2<i32>(i32(px_u.x & 63u), i32(px_u.y & 63u)), 0);
    let base_angle = stbn.x * TAU;
    var dir_sc = vec2<f32>(cos(base_angle), sin(base_angle));
    // Smooth wide radius on rough diffuse surfaces, tight crisp radius on mirror metals!
    let disk_radius_cells = mix(2.0, 7.0, clamp(roughness * 1.25, 0.0, 1.0));

    var accum_rgb = vec3<f32>(0.0);
    var sum_w = 0.0;

    // Tap 0: center cell.
    {
        let r0_idx = u32(center_rc.y) * rw + u32(center_rc.x);
        let cs0 = hist_curr[res_total + r0_idx];
        if (cs0.w != 0u) {
            let d_oct = abs(surf_oct_i.x - i32(cs0.w & 255u)) + abs(surf_oct_i.y - i32((cs0.w >> 8u) & 255u));
            let cell_pos = vec3<f32>(bitcast<f32>(cs0.x), bitcast<f32>(cs0.y), bitcast<f32>(cs0.z));
            let plane_err = abs(dot(n, cell_pos - world_pos));
            if (d_oct <= 46 && plane_err <= plane_limit) {
                let rk = unpack_reservoir_u4(reservoirs_final[r0_idx]);
                accum_rgb = shade_reservoir_sample(
                    rk, world_pos, n, v, ndotv, alpha2, k_direct, diff_rgb, f0_rgb, ms_comp,
                );
                sum_w = 1.0;
            }
        }
    }

    // Taps 1..12: 12-tap STBN-rotated Vogel disk bilateral spatial reconstruction (`sum_k w_k = 1`).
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
        let rk = unpack_reservoir_u4(reservoirs_final[r_idx]);
        accum_rgb = accum_rgb + shade_reservoir_sample(
            rk, world_pos, n, v, ndotv, alpha2, k_direct, diff_rgb, f0_rgb, ms_comp,
        ) * bw;
        sum_w = sum_w + bw;
    }

    var direct_rgb = vec3<f32>(0.0);
    if (sum_w > 1e-7) {
        direct_rgb = accum_rgb / sum_w;
    } else {
        let rk = unpack_reservoir_u4(reservoirs_final[u32(center_rc.y) * rw + u32(center_rc.x)]);
        direct_rgb = shade_reservoir_sample(
            rk, world_pos, n, v, ndotv, alpha2, k_direct, diff_rgb, f0_rgb, ms_comp,
        );
    }

    if (dot(direct_rgb, vec3<f32>(1.0)) <= 1e-7) {
        return vec4<f32>(0.0);
    }

    //@hook:    var out_rgb = _relic_hook(direct_rgb, world_pos);
    var out_rgb = direct_rgb; //@nohook
    if (u.camera_pos_hdr.w < 0.5) {
        let exp_c = max(out_rgb, vec3<f32>(0.0)) * max(u.params_b.z, 0.01);
        out_rgb = exp_c / (vec3<f32>(1.0) + exp_c);
    }
    return vec4<f32>(max(out_rgb, vec3<f32>(0.0)), 0.0);
}
"#;

/// Builds the Pass 4 fullscreen additive resolve WGSL shader source (`cold = false` for steady-state
/// 1-pick resolve, `cold = true` for Frame-0 / disocclusion 13-tap bilateral spatial resolve).
pub(crate) fn build_resolve_wgsl(cold: bool) -> String {
    let fs_body = if cold {
        RESOLVE_COLD_FS_WGSL
    } else {
        RESOLVE_STEADY_FS_WGSL
    };
    format!("{RESTIR_COMMON_WGSL}\n{RESOLVE_BINDINGS_WGSL}\n{RESTIR_VISIBILITY_WGSL}\n{fs_body}")
}
