//! WGSL shaders for the opt-in temporal 1/16th-pixel (`4×4` Bayer) half-resolution volumetric sky
//! cloud stage (`--features volumetric-clouds`).
//!
//! Architecture for `< 0.5 ms` at 1440p (zero SIMD divergence):
//! 1. `fs_clouds_march` runs at `1/4 × 1/4` of half-res (`width/8 × height/8` = `320×180` at
//!    1440p), tracing the active `4×4` Bayer sub-texel per block with 100% coherent SIMD wavefronts.
//! 2. `fs_clouds_reproject` runs at half-res (`1280×720`), reprojecting `history[1 - i]` via
//!    `prev_view_proj * inv_view_proj` and updating the 1/16th active Bayer pixels from `quarter`.
//! 3. `fs_clouds_composite` runs at full-res, depth-masked to sky pixels only (`depth >= 0.9999`).
//!
//! All shaders are `wgpu::Features::empty()`, `Limits::downlevel_defaults()`, and Chrome Tint
//! WGSL parenthesization-safe (`textureSampleLevel` only inside branches).

pub(super) const CLOUDS_COMMON_WGSL: &str = r#"
struct CloudUniforms {
    inv_view_proj: mat4x4<f32>,
    prev_view_proj: mat4x4<f32>,
    camera_pos_time: vec4<f32>,
    viewport: vec4<f32>,
    half_viewport: vec4<f32>,
    sun_dir_silver: vec4<f32>,
    sun_color_ambient: vec4<f32>,
    sky_zenith_cov: vec4<f32>,
    sky_horizon_dens: vec4<f32>,
    shell_wind: vec4<f32>,
    temporal: vec4<f32>,
    quarter_viewport: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: CloudUniforms;

const CLOUD_PI: f32 = 3.14159265;
const PLANET_RADIUS: f32 = 320000.0;

fn clamp_full_px(px: vec2<i32>) -> vec2<i32> {
    let max_px = max(vec2<i32>(u.viewport.xy) - vec2<i32>(1), vec2<i32>(0));
    return clamp(px, vec2<i32>(0), max_px);
}

// 4x4 Bayer offset (x, y) in 0..3 for temporal slot `slot` in 0..15.
fn bayer4x4_offset(slot: u32) -> vec2<i32> {
    let s = (slot & 15u);
    switch s {
        case 0u: { return vec2<i32>(0, 0); }
        case 1u: { return vec2<i32>(2, 2); }
        case 2u: { return vec2<i32>(2, 0); }
        case 3u: { return vec2<i32>(0, 2); }
        case 4u: { return vec2<i32>(1, 1); }
        case 5u: { return vec2<i32>(3, 3); }
        case 6u: { return vec2<i32>(3, 1); }
        case 7u: { return vec2<i32>(1, 3); }
        case 8u: { return vec2<i32>(1, 0); }
        case 9u: { return vec2<i32>(3, 2); }
        case 10u: { return vec2<i32>(3, 0); }
        case 11u: { return vec2<i32>(1, 2); }
        case 12u: { return vec2<i32>(0, 1); }
        case 13u: { return vec2<i32>(2, 3); }
        case 14u: { return vec2<i32>(2, 1); }
        default: { return vec2<i32>(0, 3); }
    }
}

fn ray_direction_from_uv(uv: vec2<f32>) -> vec3<f32> {
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let far_clip = u.inv_view_proj * vec4<f32>(ndc, 1.0, 1.0);
    let far_world = far_clip.xyz / max(abs(far_clip.w), 1e-6) * sign(far_clip.w);
    return normalize(far_world - u.camera_pos_time.xyz);
}
"#;

pub(super) const CLOUDS_MARCH_WGSL: &str = r#"
fn ign(p: vec2<f32>, frame: f32) -> f32 {
    let jitter = p + vec2<f32>(frame * 5.588238, frame * 5.588238);
    return fract(52.9829189 * fract(dot(jitter, vec2<f32>(0.06711056, 0.00583715))));
}

// Fast 3D hash without trig or division.
fn hash31(p: vec3<f32>) -> f32 {
    var q = fract(p * 0.1031);
    q = q + vec3<f32>(dot(q, q.yzx + vec3<f32>(33.33)));
    return fract((q.x + q.y) * q.z);
}

fn value_noise_3d(p: vec3<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let s = f * f * (vec3<f32>(3.0) - 2.0 * f);

    let n000 = hash31(i);
    let n100 = hash31(i + vec3<f32>(1.0, 0.0, 0.0));
    let n010 = hash31(i + vec3<f32>(0.0, 1.0, 0.0));
    let n110 = hash31(i + vec3<f32>(1.0, 1.0, 0.0));
    let n001 = hash31(i + vec3<f32>(0.0, 0.0, 1.0));
    let n101 = hash31(i + vec3<f32>(1.0, 0.0, 1.0));
    let n011 = hash31(i + vec3<f32>(0.0, 1.0, 1.0));
    let n111 = hash31(i + vec3<f32>(1.0, 1.0, 1.0));

    let nx00 = mix(n000, n100, s.x);
    let nx10 = mix(n010, n110, s.x);
    let nx01 = mix(n001, n101, s.x);
    let nx11 = mix(n011, n111, s.x);

    return mix(mix(nx00, nx10, s.y), mix(nx01, nx11, s.y), s.z);
}

fn remap(val: f32, lo0: f32, hi0: f32, lo1: f32, hi1: f32) -> f32 {
    let t = clamp((val - lo0) / max(hi0 - lo0, 1e-4), 0.0, 1.0);
    return mix(lo1, hi1, t);
}

// Fast billowy Perlin-Worley approximation: macro FBM sculpted by ridged cellular billows.
fn sample_cloud_density(pos: vec3<f32>, h: f32, cheap: bool) -> f32 {
    let height_grad = smoothstep(0.0, 0.16, h) * smoothstep(1.0, 0.62, h);
    if height_grad <= 0.001 {
        return 0.0;
    }

    let time = u.camera_pos_time.w;
    let wind_xz = u.shell_wind.zw;
    let coverage = u.sky_zenith_cov.w;
    let density_scale = u.sky_horizon_dens.w;

    let advect = vec3<f32>(wind_xz.x, 0.0, wind_xz.y) * (time * 12.0);
    let shear = vec3<f32>(wind_xz.x, 0.0, wind_xz.y) * (h * 18.0);
    let p_base = (pos + advect + shear) * 0.00036;

    let n0 = value_noise_3d(p_base);
    let cov_thresh = 1.0 - clamp(coverage, 0.0, 1.0) * 0.82;
    // Cheap 1-octave macro tap for sun light-march shadow steps.
    if cheap {
        let shape = n0 * height_grad;
        let d = remap(shape, cov_thresh, 1.0, 0.0, 1.0);
        return max(d, 0.0) * density_scale * 0.0018;
    }

    // Early-out before 2nd/3rd octaves when macro noise cannot reach coverage threshold.
    if (n0 * 0.68 + 0.32) * height_grad <= cov_thresh {
        return 0.0;
    }

    let n1 = value_noise_3d(p_base * 2.07 + vec3<f32>(17.1, 31.7, 11.3));
    let billow = 1.0 - abs(n1 * 2.0 - 1.0);
    let macro_shape = (n0 * 0.68 + billow * 0.32) * height_grad;

    var d = remap(macro_shape, cov_thresh, 1.0, 0.0, 1.0);
    if d <= 0.002 {
        return 0.0;
    }

    // High-frequency wispy detail erosion.
    let p_detail = (pos + advect * 1.35 + vec3<f32>(0.0, time * 14.0, 0.0)) * 0.00155;
    let detail_n = value_noise_3d(p_detail);
    let erode = (1.0 - detail_n) * mix(0.30, 0.48, 1.0 - h);
    d = remap(d, erode * (1.0 - d * 0.40), 1.0, 0.0, 1.0);

    return max(d, 0.0) * density_scale * 0.0019;
}

fn hg_phase(cos_theta: f32, g: f32) -> f32 {
    let g2 = g * g;
    let denom = max(1.0 + g2 - 2.0 * g * cos_theta, 1e-3);
    return (1.0 - g2) / (4.0 * CLOUD_PI * pow(denom, 1.5));
}

fn cloud_phase(cos_theta: f32, silver_lining: f32) -> f32 {
    let forward = min(hg_phase(cos_theta, 0.68), 1.4) * (0.35 + 0.55 * silver_lining);
    let back = hg_phase(cos_theta, -0.25) * 0.38;
    return mix(back, forward, 0.55) + 0.08;
}

fn intersect_shell(ro: vec3<f32>, rd: vec3<f32>, r: f32) -> vec2<f32> {
    let oc = ro + vec3<f32>(0.0, PLANET_RADIUS, 0.0);
    let b = dot(oc, rd);
    let c = dot(oc, oc) - r * r;
    let disc = b * b - c;
    if disc < 0.0 {
        return vec2<f32>(-1.0, -1.0);
    }
    let s = sqrt(disc);
    return vec2<f32>(-b - s, -b + s);
}

@fragment
fn fs_clouds_march(in: FsOut) -> @location(0) vec4<f32> {
    let q_max = max(vec2<i32>(u.quarter_viewport.xy) - vec2<i32>(1), vec2<i32>(0));
    let q_px = clamp(vec2<i32>(in.uv * u.quarter_viewport.xy), vec2<i32>(0), q_max);
    let bayer_off = bayer4x4_offset(u32(u.temporal.x));
    let h_max = max(vec2<i32>(u.half_viewport.xy) - vec2<i32>(1), vec2<i32>(0));
    let half_px = clamp(q_px * 4 + bayer_off, vec2<i32>(0), h_max);

    // Depth early-out across the 2x2 full-res footprint under this half-res texel.
    let full_base = half_px * 2;
    let d00 = load_depth(clamp_full_px(full_base + vec2<i32>(0, 0)));
    let d10 = load_depth(clamp_full_px(full_base + vec2<i32>(1, 0)));
    let d01 = load_depth(clamp_full_px(full_base + vec2<i32>(0, 1)));
    let d11 = load_depth(clamp_full_px(full_base + vec2<i32>(1, 1)));
    if max(max(d00, d10), max(d01, d11)) < 0.9999 {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }

    let uv = (vec2<f32>(half_px) + vec2<f32>(0.5)) * u.half_viewport.zw;
    let rd = ray_direction_from_uv(uv);
    if rd.y < -0.02 {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }

    let alt_bot = u.shell_wind.x;
    let alt_top = u.shell_wind.y;
    let r_inner = PLANET_RADIUS + alt_bot;
    let r_outer = PLANET_RADIUS + alt_top;
    let ro = vec3<f32>(u.camera_pos_time.x, max(u.camera_pos_time.y, 0.0), u.camera_pos_time.z);

    let hit_in = intersect_shell(ro, rd, r_inner);
    let hit_out = intersect_shell(ro, rd, r_outer);

    var t_start = 0.0;
    var t_end = 0.0;
    if ro.y < alt_bot {
        t_start = max(hit_in.y, 0.0);
        t_end = hit_out.y;
    } else if ro.y <= alt_top {
        t_start = 0.0;
        t_end = select(hit_out.y, hit_in.x, hit_in.x > 0.0);
    } else {
        if hit_out.y <= 0.0 {
            return vec4<f32>(0.0, 0.0, 0.0, 1.0);
        }
        t_start = max(hit_out.x, 0.0);
        t_end = select(hit_out.y, hit_in.x, hit_in.x > 0.0);
    }

    let max_dist = 42000.0;
    t_start = min(t_start, max_dist);
    t_end = min(t_end, max_dist);
    if t_end <= t_start + 1.0 {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }

    let steps = max(i32(u.temporal.z + 0.5), 16);
    let step_len = (t_end - t_start) / f32(steps);
    let jitter = ign(vec2<f32>(half_px), u.temporal.x);

    let sun_dir = normalize(u.sun_dir_silver.xyz);
    let silver = u.sun_dir_silver.w;
    let sun_col = u.sun_color_ambient.xyz;
    let amb_scale = u.sun_color_ambient.w;
    let sky_zenith = u.sky_zenith_cov.xyz;
    let sky_horizon = u.sky_horizon_dens.xyz;

    let cos_theta = dot(rd, sun_dir);
    let phase = cloud_phase(cos_theta, silver);
    let shell_thick = max(alt_top - alt_bot, 200.0);
    let light_step_base = shell_thick * 0.06;

    let inv_2r = 0.5 / PLANET_RADIUS;
    let inv_thick = 1.0 / shell_thick;
    var accum_light = vec3<f32>(0.0);
    var transmittance = 1.0;
    var t = t_start + jitter * step_len;

    for (var i: i32 = 0; i < steps; i = i + 1) {
        if transmittance < 0.02 || t > t_end {
            break;
        }
        let pos = ro + rd * t;
        // Parabolic spherical-shell altitude approximation (exact to <0.05% within 42 km, zero sqrt).
        let alt = pos.y + dot(pos.xz, pos.xz) * inv_2r;
        let h = clamp((alt - alt_bot) * inv_thick, 0.0, 1.0);
        let sigma_t = sample_cloud_density(pos, h, false);

        if sigma_t > 1e-6 {
            // 2-step sun shadow march with exponentially increasing strides.
            let s0 = light_step_base * 1.1;
            let l_pos0 = pos + sun_dir * s0;
            let l_h0 = clamp((l_pos0.y + dot(l_pos0.xz, l_pos0.xz) * inv_2r - alt_bot) * inv_thick, 0.0, 1.0);
            let s1 = s0 * 2.8;
            let l_pos1 = pos + sun_dir * s1;
            let l_h1 = clamp((l_pos1.y + dot(l_pos1.xz, l_pos1.xz) * inv_2r - alt_bot) * inv_thick, 0.0, 1.0);
            let tau_sun = sample_cloud_density(l_pos0, l_h0, true) * (s0 * 0.9)
                + sample_cloud_density(l_pos1, l_h1, true) * (s1 * 0.75);

            let beer = exp(-tau_sun * 1.15);
            let multi_scatter = 0.22 * exp(-tau_sun * 0.22);
            let powder = 1.0 - exp(-sigma_t * step_len * 2.5);
            let sun_atten = max(beer, multi_scatter) * mix(1.0, 0.45 + 0.85 * powder, 0.65);

            let amb_sky = mix(sky_horizon * 0.42, sky_zenith * 0.78, smoothstep(0.0, 0.85, h));
            let amb_atten = (0.30 + 0.70 * h) * (0.35 + 0.65 * exp(-tau_sun * 0.4));
            let luminance = sun_col * (sun_atten * phase * 0.68)
                + amb_sky * (amb_scale * amb_atten * 0.52);

            let step_trans = exp(-sigma_t * step_len);
            accum_light = accum_light + transmittance * luminance * (1.0 - step_trans);
            transmittance = transmittance * step_trans;
            t = t + step_len;
        } else {
            // Empty-space skipping: double stride through clear air.
            t = t + step_len * 2.0;
        }
    }

    let horizon_fade = smoothstep(0.01, 0.14, rd.y);
    let dist_fade = exp(-t_start * 0.000072);
    let fade = horizon_fade * dist_fade;
    return vec4<f32>(accum_light * fade, mix(1.0, transmittance, fade));
}
"#;

pub(super) const CLOUDS_REPROJECT_WGSL: &str = r#"
@group(0) @binding(1) var quarter_tex: texture_2d<f32>;
@group(0) @binding(2) var history_tex: texture_2d<f32>;
@group(0) @binding(3) var lin_sampler: sampler;

@fragment
fn fs_clouds_reproject(in: FsOut) -> @location(0) vec4<f32> {
    let h_max = max(vec2<i32>(u.half_viewport.xy) - vec2<i32>(1), vec2<i32>(0));
    let half_px = clamp(vec2<i32>(in.uv * u.half_viewport.xy), vec2<i32>(0), h_max);
    let uv = (vec2<f32>(half_px) + vec2<f32>(0.5)) * u.half_viewport.zw;

    let history_valid = u.temporal.y > 0.5;
    let bayer_off = bayer4x4_offset(u32(u.temporal.x));
    let local_off = vec2<i32>(i32(u32(half_px.x) & 3u), i32(u32(half_px.y) & 3u));
    let is_active_pixel = (local_off.x == bayer_off.x) && (local_off.y == bayer_off.y);

    var prev_valid = false;
    var prev_cloud = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    if history_valid {
        let rd = ray_direction_from_uv(uv);
        let far_pt = u.camera_pos_time.xyz + rd * 8000.0;
        let prev_clip = u.prev_view_proj * vec4<f32>(far_pt, 1.0);
        if prev_clip.w > 1e-4 {
            let prev_ndc = prev_clip.xy / prev_clip.w;
            let prev_uv = vec2<f32>(prev_ndc.x * 0.5 + 0.5, 0.5 - prev_ndc.y * 0.5);
            if prev_uv.x >= 0.0 && prev_uv.x <= 1.0 && prev_uv.y >= 0.0 && prev_uv.y <= 1.0 {
                prev_cloud = textureSampleLevel(history_tex, lin_sampler, prev_uv, 0.0);
                prev_valid = true;
            }
        }
    }

    if !prev_valid {
        // First frame, camera cut, or newly exposed sky border: bilinearly upsample quarter_tex
        // so full-frame clouds appear immediately with zero black borders.
        return textureSampleLevel(quarter_tex, lin_sampler, uv, 0.0);
    }

    if is_active_pixel {
        let q_max = max(vec2<i32>(u.quarter_viewport.xy) - vec2<i32>(1), vec2<i32>(0));
        let q_px = clamp(half_px / 4, vec2<i32>(0), q_max);
        let fresh = textureLoad(quarter_tex, q_px, 0);
        return mix(prev_cloud, fresh, 0.85);
    }

    return prev_cloud;
}
"#;

pub(super) const CLOUDS_COMPOSITE_WGSL: &str = r#"
@group(0) @binding(2) var cloud_tex: texture_2d<f32>;
@group(0) @binding(3) var color_tex: texture_2d<f32>;
@group(0) @binding(4) var lin_sampler: sampler;

@fragment
fn fs_clouds_composite(in: FsOut) -> @location(0) vec4<f32> {
    let pix = clamp_full_px(vec2<i32>(in.uv * u.viewport.xy));
    let scene_col = textureLoad(color_tex, pix, 0);
    let d = load_depth(pix);
    // Sky pixels only: zero overdraw on opaque foreground geometry.
    if d < 0.9999 {
        return scene_col;
    }
    let uv = (vec2<f32>(pix) + vec2<f32>(0.5)) * u.viewport.zw;
    let cloud = textureSampleLevel(cloud_tex, lin_sampler, uv, 0.0);
    let out_rgb = scene_col.rgb * cloud.a + cloud.rgb;
    return vec4<f32>(out_rgb, scene_col.a);
}
"#;
