//! Portable WGSL vertex and fragment shader for [`crate::SdfShadowsPass`]:
//! - Depth-buffer world-position and silhouette-preserving 4-tap geometric normal reconstruction,
//! - Inigo Quilez radical-axis two-sphere triangulation soft-shadow sphere tracing (DFSS) through
//!   the 3D `R16Float` [`relic_core::GlobalSdfVolume`],
//! - 4–6 tap quadratic hemisphere normal cone-marching Distance Field Ambient Occlusion (DFAO),
//! - Optional real-time horizontal **SDF Iso-Slice Debug Overlay** contour visualization.
//!
//! Requires only `wgpu::Features::empty()` and `Limits::downlevel_defaults()`, translating cleanly
//! to MSL, SPIR-V, HLSL, and WebGPU with full [`crate::ColorHook`] weaving.

/// Builds the complete WGSL module source for [`crate::SdfShadowsPass`].
#[must_use]
pub fn build_sdf_shadows_wgsl() -> &'static str {
    SDF_SHADOWS_WGSL
}

const SDF_SHADOWS_WGSL: &str = r#"
struct SdfShadowsUniforms {
    inv_view_proj: mat4x4<f32>,
    view_proj: mat4x4<f32>,
    camera_pos_px: vec4<f32>,
    viewport: vec4<f32>,
    bounds_min_max_vox: vec4<f32>,
    inv_extent_min_vox: vec4<f32>,
    sun_dir_softness: vec4<f32>,
    shadow_dfao_params: vec4<f32>,
    light_balance_slice: vec4<f32>,
    counts_flags: vec4<u32>,
};

@group(0) @binding(0) var<uniform> u: SdfShadowsUniforms;
@group(0) @binding(1) var scene_depth: texture_depth_2d;
@group(0) @binding(2) var sdf_volume: texture_3d<f32>;
@group(0) @binding(3) var sdf_sampler: sampler;

struct SdfVsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_sdf_shadows(@builtin(vertex_index) vi: u32) -> SdfVsOut {
    let uv = vec2<f32>(f32((vi << 1u) & 2u), f32(vi & 2u));
    var out_v: SdfVsOut;
    out_v.pos = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
    out_v.uv = uv;
    return out_v;
}

fn clamp_px_sdf(px: vec2<i32>) -> vec2<i32> {
    let max_px = max(vec2<i32>(u.viewport.xy) - vec2<i32>(1), vec2<i32>(0));
    return clamp(px, vec2<i32>(0), max_px);
}

fn px_to_uv_sdf(px: vec2<i32>) -> vec2<f32> {
    return (vec2<f32>(px) + vec2<f32>(0.5)) * u.viewport.zw;
}

fn reconstruct_world_pos(px: vec2<i32>, depth: f32) -> vec3<f32> {
    let uv = px_to_uv_sdf(px);
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0);
    let w = u.inv_view_proj * ndc;
    return w.xyz / max(w.w, 1.0e-6);
}

fn reconstruct_world_normal(px: vec2<i32>, d_c: f32, p_c: vec3<f32>) -> vec3<f32> {
    let px_l = clamp_px_sdf(px + vec2<i32>(-1, 0));
    let px_r = clamp_px_sdf(px + vec2<i32>( 1, 0));
    let px_u = clamp_px_sdf(px + vec2<i32>( 0, -1));
    let px_d = clamp_px_sdf(px + vec2<i32>( 0,  1));
    let d_l = textureLoad(scene_depth, px_l, 0);
    let d_r = textureLoad(scene_depth, px_r, 0);
    let d_u = textureLoad(scene_depth, px_u, 0);
    let d_d = textureLoad(scene_depth, px_d, 0);

    let use_r = abs(d_r - d_c) < abs(d_c - d_l);
    let use_u = abs(d_u - d_c) < abs(d_c - d_d);
    let p_x = reconstruct_world_pos(select(px_l, px_r, use_r), select(d_l, d_r, use_r));
    let p_y = reconstruct_world_pos(select(px_d, px_u, use_u), select(d_d, d_u, use_u));
    let dp_dx = select(p_c - p_x, p_x - p_c, use_r);
    let dp_dy = select(p_c - p_y, p_y - p_c, use_u);
    let raw_n = cross(dp_dx, dp_dy);
    let n_len2 = dot(raw_n, raw_n);
    if (n_len2 <= 1.0e-14) {
        return vec3<f32>(0.0, 1.0, 0.0);
    }
    var n = raw_n * inverseSqrt(n_len2);
    let to_eye = u.camera_pos_px.xyz - p_c;
    if (dot(n, to_eye) < 0.0) {
        n = -n;
    }
    return n;
}

fn sdf_world_to_uvw(p: vec3<f32>) -> vec3<f32> {
    return (p - u.bounds_min_max_vox.xyz) * u.inv_extent_min_vox.xyz;
}

fn sample_global_sdf(p: vec3<f32>) -> f32 {
    let extent = 1.0 / max(u.inv_extent_min_vox.xyz, vec3<f32>(1.0e-5));
    let bmin = u.bounds_min_max_vox.xyz;
    let bmax = bmin + extent;
    let clamped_p = clamp(p, bmin, bmax);
    let outside_d = length(p - clamped_p);
    let uvw = clamp((clamped_p - bmin) * u.inv_extent_min_vox.xyz, vec3<f32>(0.0), vec3<f32>(1.0));
    let edge_d = textureSampleLevel(sdf_volume, sdf_sampler, uvw, 0.0).r;
    if (outside_d > 0.0) {
        return max(edge_d, 0.0) + outside_d;
    }
    return edge_d;
}

fn sdf_ray_exiting(uvw: vec3<f32>, dir: vec3<f32>) -> bool {
    return (uvw.x < 0.0 && dir.x <= 0.0)
        || (uvw.x > 1.0 && dir.x >= 0.0)
        || (uvw.y < 0.0 && dir.y <= 0.0)
        || (uvw.y > 1.0 && dir.y >= 0.0)
        || (uvw.z < 0.0 && dir.z <= 0.0)
        || (uvw.z > 1.0 && dir.z >= 0.0);
}

fn trace_dfss_soft_shadow(origin: vec3<f32>, light_dir: vec3<f32>) -> f32 {
    let k = u.sun_dir_softness.w;
    let max_vox = u.bounds_min_max_vox.w;
    let min_vox = u.inv_extent_min_vox.w;
    let extent = 1.0 / max(u.inv_extent_min_vox.xyz, vec3<f32>(1.0e-5));
    let max_dist = length(extent);
    let min_step = min_vox * 0.35;
    let steps = min(u.counts_flags.x, 64u);

    var t = max_vox * 0.65;
    var prev_h = 1.0e10;
    var prev_dt = 0.0;
    var res = 1.0;

    for (var i = 0u; i < steps; i = i + 1u) {
        if (t >= max_dist) {
            break;
        }
        let sample_p = origin + light_dir * t;
        let uvw = sdf_world_to_uvw(sample_p);
        if (i > 0u && sdf_ray_exiting(uvw, light_dir)) {
            break;
        }
        let h = sample_global_sdf(sample_p);
        if (h <= 1.0e-4) {
            return 0.0;
        }
        var est = clamp(k * h / t, 0.0, 1.0);
        if (i > 0u && prev_dt > 1.0e-5 && abs(h - prev_h) < prev_dt) {
            let y = clamp((prev_dt * prev_dt + h * h - prev_h * prev_h) / (2.0 * prev_dt), 0.0, h);
            if (y > 0.0 && y < prev_dt) {
                let d = sqrt(max(h * h - y * y, 0.0));
                let t_eff = max(t - y, 1.0e-4);
                est = min(est, clamp(k * d / t_eff, 0.0, 1.0));
            }
        }
        res = min(res, est);
        if (res <= 1.0e-3) {
            return 0.0;
        }
        let dt = max(h, min_step);
        prev_h = h;
        prev_dt = dt;
        t = t + dt;
    }

    let s = clamp(res, 0.0, 1.0);
    return s * s * (3.0 - 2.0 * s);
}

fn eval_sdf_dfao(world_pos: vec3<f32>, normal: vec3<f32>) -> f32 {
    let reach = u.shadow_dfao_params.y;
    let strength = u.shadow_dfao_params.z;
    if (strength <= 0.0 || reach <= 0.0) {
        return 1.0;
    }
    let steps = clamp(u.counts_flags.y, 2u, 12u);
    let max_vox = u.bounds_min_max_vox.w;
    let min_t = min(max_vox * 0.85, reach * 0.35);
    let voxel_bias = max_vox * 0.30;

    var occ_sum = 0.0;
    var weight_sum = 0.0;
    for (var i = 0u; i < steps; i = i + 1u) {
        let f = f32(i + 1u) / f32(steps);
        let t = min_t + (reach - min_t) * (f * f);
        let d = sample_global_sdf(world_pos + normal * t);
        let expected_clear = max(t * 0.94 - voxel_bias, 0.0);
        let occ = clamp((expected_clear - d) / max(t, 1.0e-3), 0.0, 1.0);
        let w = 1.0 / (1.0 + 1.6 * f);
        occ_sum = occ_sum + occ * w;
        weight_sum = weight_sum + w;
    }

    let mean_occ = occ_sum / max(weight_sum, 1.0e-6);
    return clamp(1.0 - strength * mean_occ, 0.0, 1.0);
}

fn eval_iso_slice_palette(sd: f32, aa_width: f32) -> vec3<f32> {
    let warm_ext = vec3<f32>(0.96, 0.42, 0.06);
    let cool_ext = vec3<f32>(0.02, 0.30, 0.54);
    let deep_int = vec3<f32>(0.14, 0.10, 0.72);

    var col = select(
        deep_int * (0.45 + 0.55 * exp(1.5 * sd)),
        mix(warm_ext, cool_ext, clamp(sd * 0.52, 0.0, 1.0)),
        sd >= 0.0,
    );

    // Sinusoidal iso-distance bands + crisp dark minor lines every 0.32 m & gold rings every 1.05 m.
    let wave = 0.84 + 0.16 * cos(sd * 19.634954);
    col = col * wave;

    let minor_phase = abs(fract(sd / 0.32 + 0.5) - 0.5) * 0.32;
    let minor_line = 1.0 - smoothstep(0.0, clamp(aa_width * 0.85, 0.008, 0.026), minor_phase);
    col = col * (1.0 - 0.70 * minor_line);

    let major_phase = abs(fract(sd / 1.05 + 0.5) - 0.5) * 1.05;
    let major_line = 1.0 - smoothstep(0.0, clamp(aa_width * 1.15, 0.012, 0.036), major_phase);
    col = mix(col, vec3<f32>(1.0, 0.82, 0.32), 0.78 * major_line);

    // Razor-crisp ivory-white zero-isosurface boundary ring (`sd == 0`).
    let zero_ring = 1.0 - smoothstep(0.0, clamp(aa_width * 1.5, 0.016, 0.045), abs(sd));
    col = mix(col, vec3<f32>(1.0, 0.98, 0.92), zero_ring);
    return col;
}

@fragment
fn fs_sdf_shadows(in_f: SdfVsOut) -> @location(0) vec4<f32> {
    let px = clamp_px_sdf(vec2<i32>(in_f.pos.xy));
    let d_c = textureLoad(scene_depth, px, 0);
    let is_surface = d_c < 0.99999;

    var factor = 1.0;
    var world_pos = vec3<f32>(0.0);

    if (is_surface) {
        world_pos = reconstruct_world_pos(px, d_c);
        let uvw = sdf_world_to_uvw(world_pos);
        let edge_dist = min(
            min(uvw.x, 1.0 - uvw.x),
            min(min(uvw.y, 1.0 - uvw.y), min(uvw.z, 1.0 - uvw.z)),
        );
        let vol_fade = smoothstep(0.0, 0.045, edge_dist);

        if (vol_fade > 1.0e-4) {
            let n = reconstruct_world_normal(px, d_c, world_pos);
            let l = u.sun_dir_softness.xyz;
            let ndl = dot(n, l);

            var shadow_vis = 1.0;
            if (u.sun_dir_softness.w > 0.0 && u.shadow_dfao_params.x > 0.0 && ndl > 0.0) {
                let bias_origin = world_pos + n * u.shadow_dfao_params.w;
                let traced = trace_dfss_soft_shadow(bias_origin, l);
                let term_fade = smoothstep(0.0, 0.10, ndl);
                shadow_vis = mix(1.0, traced, term_fade);
            }

            let dfao_raw = eval_sdf_dfao(world_pos + n * (u.shadow_dfao_params.w * 0.25), n);
            let ao_bounced = dfao_raw + dfao_raw * (1.0 - dfao_raw) * 0.22;

            let sun_lum = u.light_balance_slice.x;
            let i_sun = sun_lum * max(ndl, 0.0);
            let hemi_t = clamp(n.y * 0.5 + 0.5, 0.0, 1.0);
            let amb_est = mix(u.light_balance_slice.z, u.light_balance_slice.y, hemi_t);
            let i_amb = max(amb_est, 0.09 * sun_lum + 1.0e-3);
            let f_sun = i_sun / (i_sun + i_amb);
            let f_amb = 1.0 - f_sun;

            let direct_vis = mix(1.0, shadow_vis, u.shadow_dfao_params.x);
            let raw_factor = f_sun * direct_vis * mix(1.0, ao_bounced, 0.25) + f_amb * ao_bounced;
            factor = mix(1.0, clamp(raw_factor, 0.0, 1.0), vol_fade);
        }
    }

    var overlay_rgb = vec3<f32>(0.0);
    if (u.counts_flags.z != 0u) {
        let slice_y = u.light_balance_slice.w;
        let eye = u.camera_pos_px.xyz;
        let far_p = reconstruct_world_pos(px, 0.5);
        let ray_v = far_p - eye;
        let ray_l2 = dot(ray_v, ray_v);
        if (ray_l2 > 1.0e-10) {
            let ray_dir = ray_v * inverseSqrt(ray_l2);
            if (abs(ray_dir.y) > 1.0e-5) {
                let t_plane = (slice_y - eye.y) / ray_dir.y;
                if (t_plane > 0.05) {
                    let slice_pt = eye + ray_dir * t_plane;
                    let clip_p = u.view_proj * vec4<f32>(slice_pt, 1.0);
                    if (clip_p.w > 1.0e-5) {
                        let slice_ndc_z = clip_p.z / clip_p.w;
                        if (slice_ndc_z >= 0.0 && slice_ndc_z <= d_c) {
                            let s_uvw = sdf_world_to_uvw(slice_pt);
                            let xz_edge = min(
                                min(s_uvw.x, 1.0 - s_uvw.x),
                                min(s_uvw.z, 1.0 - s_uvw.z),
                            );
                            let plane_fade = smoothstep(0.0, 0.035, xz_edge);
                            if (plane_fade > 1.0e-4 && s_uvw.y >= 0.0 && s_uvw.y <= 1.0) {
                                let sd = textureSampleLevel(
                                    sdf_volume,
                                    sdf_sampler,
                                    clamp(s_uvw, vec3<f32>(0.0), vec3<f32>(1.0)),
                                    0.0,
                                ).r;
                                let aa_w = clamp(t_plane * u.camera_pos_px.w * 1.6, 0.008, 0.09);
                                var slice_col = eval_iso_slice_palette(sd, aa_w);
                                if (u.counts_flags.w == 0u) {
                                    slice_col = clamp(slice_col, vec3<f32>(0.0), vec3<f32>(1.0));
                                } else {
                                    slice_col = slice_col * 1.25;
                                }
//@hook:                                slice_col = _relic_hook(slice_col, slice_pt);
                                let alpha_dbg = 0.86 * plane_fade;
                                overlay_rgb = slice_col * alpha_dbg;
                                factor = factor * (1.0 - alpha_dbg);
                            }
                        }
                    }
                }
            }
        }

        // Crisp glowing laser intersection line where 3D surfaces inside the SDF volume cross `slice_y`.
        if (is_surface) {
            let surf_uvw = sdf_world_to_uvw(world_pos);
            let in_vol = all(surf_uvw >= vec3<f32>(0.0)) && all(surf_uvw <= vec3<f32>(1.0));
            let band = 1.0 - smoothstep(0.0, 0.032, abs(world_pos.y - slice_y));
            if (in_vol && band > 1.0e-3) {
                var laser = vec3<f32>(1.0, 0.88, 0.36) * select(1.0, 1.65, u.counts_flags.w != 0u);
//@hook:                laser = _relic_hook(laser, world_pos);
                let a_laser = 0.90 * band;
                overlay_rgb = overlay_rgb * (1.0 - a_laser) + laser * a_laser;
                factor = factor * (1.0 - a_laser);
            }
        }
    }

    return vec4<f32>(overlay_rgb, clamp(factor, 0.0, 1.0));
}
"#;
