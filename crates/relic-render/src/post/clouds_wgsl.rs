//! WGSL shaders for the opt-in temporal 1/4-pixel (`2×2` Bayer) half-resolution volumetric sky
//! cloud stage (`--features volumetric-clouds`).
//!
//! Architecture for `< 1.0 ms` at 1440p with zero wind ghosting or slice banding:
//! 1. `fs_clouds_march` runs at `1/2 × 1/2` of half-res (`width/4 × height/4` = `640×360` at
//!    1440p), tracing the active `2×2` Bayer sub-texel per block with coherent SIMD wavefronts,
//!    unit-stride IGN + golden-ratio temporal jitter, and Nyquist-safe detail fade.
//! 2. `fs_clouds_reproject` runs at half-res (`1280×720`), reprojecting `history[1 - i]` via
//!    `prev_view_proj * inv_view_proj`, clamping history against the current frame's `quarter`
//!    neighborhood to eliminate wind smear/ghost trails, and updating the 1/4 active Bayer pixels.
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
    cloud_shadow_matrix: mat4x4<f32>,
    cloud_shadow_params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: CloudUniforms;

const CLOUD_PI: f32 = 3.14159265;
const PLANET_RADIUS: f32 = 320000.0;

fn clamp_full_px(px: vec2<i32>) -> vec2<i32> {
    let max_px = max(vec2<i32>(u.viewport.xy) - vec2<i32>(1), vec2<i32>(0));
    return clamp(px, vec2<i32>(0), max_px);
}

// 2x2 Bayer offset (x, y) in 0..1 for temporal slot `slot` in 0..3 (4-frame full convergence).
fn bayer2x2_offset(slot: u32) -> vec2<i32> {
    let s = (slot & 3u);
    switch s {
        case 0u: { return vec2<i32>(0, 0); }
        case 1u: { return vec2<i32>(1, 1); }
        case 2u: { return vec2<i32>(1, 0); }
        default: { return vec2<i32>(0, 1); }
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
// Stratified 4x4 Bayer blue-noise dither + deterministic per-subpixel micro-offset:
// - Zero linear screen-space wavevector (zero Moire contour rings against spherical `t_start(uv)`).
// - Every 2x2 quarter-res bilinear tap averages 4 maximally opposite ray phases (`~0.5 +/- 0.015`),
//   eliminating white-noise clumps or stippled dots even on Frame 0.
// -Temporally invariant per `half_px` (`bayer_off` in 0..3) so stationary skies converge to zero
//   15 Hz pumping across consecutive frames.
fn ray_jitter(q_px: vec2<i32>, bayer_off: vec2<i32>) -> f32 {
    let x = u32(q_px.x) & 3u;
    let y = u32(q_px.y) & 3u;
    let b0 = (((x ^ y) & 1u) << 1u) | (y & 1u);
    let b1 = ((((x >> 1u) ^ (y >> 1u)) & 1u) << 1u) | ((y >> 1u) & 1u);
    let bayer16 = (f32((b0 << 2u) | b1) + 0.5) * (1.0 / 16.0);
    let sub_slot = f32(((u32(bayer_off.x) ^ u32(bayer_off.y)) << 1u) | u32(bayer_off.y)) * 0.25;
    var p3 = fract(vec3<f32>(f32(q_px.x * 2 + bayer_off.x), f32(q_px.y * 2 + bayer_off.y), f32(q_px.x)) * 0.1031);
    p3 = p3 + vec3<f32>(dot(p3, p3.yzx + vec3<f32>(33.33)));
    let micro = (fract((p3.x + p3.y) * p3.z) - 0.5) * (1.0 / 16.0);
    return fract(bayer16 + sub_slot + micro);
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

// Orthonormal 3D rotation to break axis-aligned lattice alignment between noise octaves.
fn rotate_octave(p: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        0.80 * p.y + 0.60 * p.z,
       -0.80 * p.x + 0.36 * p.y - 0.48 * p.z,
       -0.60 * p.x - 0.48 * p.y + 0.64 * p.z,
    );
}

fn remap(val: f32, lo0: f32, hi0: f32, lo1: f32, hi1: f32) -> f32 {
    let t = clamp((val - lo0) / max(hi0 - lo0, 1e-4), 0.0, 1.0);
    return mix(lo1, hi1, t);
}

// Loop-invariant ray parameters hoisted out of `sample_cloud_density`.
struct CloudRayParams {
    advect: vec3<f32>,
    wind_dir: vec2<f32>,
    cov_thresh: f32,
    cov_hi_cheap: f32,
    cov_hi_full: f32,
    density_cheap: f32,
    density_full: f32,
    billow_fold: f32,
    detail_weight: f32,
    time_detail: f32,
};

// Isotropic 3D cumulus billow density with Nyquist-bandlimited ridges and C1-continuous detail fade.
fn sample_cloud_density(pos: vec3<f32>, h: f32, cheap: bool, cp: CloudRayParams) -> f32 {
    // Classic cumulus profile: crisp flat base, full mid-body, softly rounded dome top.
    let height_grad = smoothstep(0.0, 0.14, h) * smoothstep(1.0, 0.56, h);
    if height_grad <= 0.001 {
        return 0.0;
    }

    // Gentle advection + bounded direction-only shear so fast winds never stretch clouds.
    let shear = vec3<f32>(cp.wind_dir.x, 0.0, cp.wind_dir.y) * (h * 120.0);
    let p_base = (pos + cp.advect + shear) * vec3<f32>(0.00040, 0.00052, 0.00040);

    let n0 = value_noise_3d(p_base);
    if cheap {
        let shape = n0 * height_grad;
        let d = smoothstep(cp.cov_thresh, cp.cov_hi_cheap, shape);
        return d * cp.density_cheap;
    }

    // Early-out before 2nd/3rd octaves when macro noise cannot reach coverage threshold.
    if (n0 * 0.64 + 0.36) * height_grad <= cp.cov_thresh {
        return 0.0;
    }

    // Rotated 2nd octave for rounded cauliflower cumulus billows, Nyquist-bandlimited when
    // low-elevation ray steps exceed the folded ~220 m ridge width (preventing wispy stippling).
    let p1 = rotate_octave(p_base) * 2.05 + vec3<f32>(17.1, 31.7, 11.3);
    let n1 = value_noise_3d(p1);
    let puff = 1.0 - abs(n1 * 2.0 - 1.0);
    let billow = mix(n1, 0.30 * n1 + 0.70 * puff * puff, cp.billow_fold);
    let macro_shape = (n0 * 0.64 + billow * 0.36) * height_grad;

    // Smooth density ramp prevents discrete raymarch shell contour rings on cloud undersides.
    var d = smoothstep(cp.cov_thresh, cp.cov_hi_full, macro_shape);
    if d <= 0.002 {
        return 0.0;
    }

    // Nyquist-safe 3rd-octave detail erosion blended toward identity (`mix(d, eroded, w)`) so
    // `detail_weight -> 0` never introduces a `smoothstep(0, 1, d) != d` horizontal sky seam.
    if cp.detail_weight > 0.001 {
        let p_detail = rotate_octave(p1) * 1.95 + vec3<f32>(0.0, cp.time_detail, 23.4);
        let detail_n = value_noise_3d(p_detail);
        let erode = (1.0 - detail_n) * mix(0.22, 0.34, 1.0 - h);
        let eroded = smoothstep(erode * (1.0 - d * 0.5), 1.0, d);
        d = mix(d, eroded, cp.detail_weight);
    }

    return d * cp.density_full;
}

fn hg_phase(cos_theta: f32, g: f32) -> f32 {
    let g2 = g * g;
    let denom = max(1.0 + g2 - 2.0 * g * cos_theta, 1e-3);
    return (1.0 - g2) * (0.25 / CLOUD_PI) * inverseSqrt(denom) / denom;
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
    let bayer_off = bayer2x2_offset(u32(u.temporal.x));
    let h_max = max(vec2<i32>(u.half_viewport.xy) - vec2<i32>(1), vec2<i32>(0));
    let half_px = clamp(q_px * 2 + bayer_off, vec2<i32>(0), h_max);

    // Depth early-out across the 4x4 full-res footprint covered by this quarter-res texel so
    // silhouette-straddling quarter texels still trace valid clouds (preventing clear-sky halos).
    let q_full = q_px * 4;
    let c00 = load_depth(clamp_full_px(q_full));
    let c30 = load_depth(clamp_full_px(q_full + vec2<i32>(3, 0)));
    let c03 = load_depth(clamp_full_px(q_full + vec2<i32>(0, 3)));
    let c33 = load_depth(clamp_full_px(q_full + vec2<i32>(3, 3)));
    if max(max(c00, c30), max(c03, c33)) < 0.9999 {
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

    let max_dist = 30000.0;
    let max_span = 18000.0;
    t_start = min(t_start, max_dist);
    let raw_end = min(t_end, max_dist);
    let capped_span = raw_end > t_start + max_span;
    t_end = min(raw_end, t_start + max_span);
    if t_end <= t_start + 1.0 {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }

    let steps = clamp(i32(u.temporal.z + 0.5), 16, 48);
    let step_len = (t_end - t_start) / f32(steps);
    let jitter = ray_jitter(q_px, bayer_off);

    let sun_dir = normalize(u.sun_dir_silver.xyz);
    let silver = u.sun_dir_silver.w;
    let sun_col = u.sun_color_ambient.xyz; //@nohook
//@hook:    // Clouds stand in the sky, so the light that lights them is recoloured as the sky is.
//@hook:    let sun_col = _relic_hook_sky(u.sun_color_ambient.xyz, rd);
    let amb_scale = u.sun_color_ambient.w;
    let sky_zenith = u.sky_zenith_cov.xyz; //@nohook
    let sky_horizon = u.sky_horizon_dens.xyz; //@nohook
//@hook:    let sky_zenith = _relic_hook_sky(u.sky_zenith_cov.xyz, rd);
//@hook:    let sky_horizon = _relic_hook_sky(u.sky_horizon_dens.xyz, rd);

    let cos_theta = dot(rd, sun_dir);
    let phase = cloud_phase(cos_theta, silver);
    let shell_thick = max(alt_top - alt_bot, 200.0);
    let light_step_base = shell_thick * 0.06;

    let inv_2r = 0.5 / PLANET_RADIUS;
    let inv_thick = 1.0 / shell_thick;
    let time = u.camera_pos_time.w;
    let wind_xz = u.shell_wind.zw;
    let wind_len = length(wind_xz);
    let wind_dir = select(vec2<f32>(1.0, 0.0), wind_xz / max(wind_len, 1e-4), wind_len > 1e-4);
    let cov_thresh = 1.0 - clamp(u.sky_zenith_cov.w, 0.0, 1.0) * 0.78;
    let density_scale = u.sky_horizon_dens.w;
    let cp = CloudRayParams(
        vec3<f32>(wind_xz.x, 0.0, wind_xz.y) * (time * 3.5),
        wind_dir,
        cov_thresh,
        min(cov_thresh + 0.42, 1.0),
        min(cov_thresh + 0.40, 1.0),
        density_scale * 0.0014,
        density_scale * 0.00145,
        smoothstep(540.0, 180.0, step_len),
        smoothstep(380.0, 120.0, step_len),
        time * 0.06,
    );
    let s0 = light_step_base * 1.1;
    let s1 = s0 * 2.8;
    let sun_off0 = sun_dir * s0;
    let sun_off1 = sun_dir * s1;
    let sun_w0 = s0 * 0.9;
    let sun_w1 = s1 * 0.75;
    let sun_phase_scale = sun_col * (phase * 0.68);

    var accum_light = vec3<f32>(0.0);
    var transmittance = 1.0;
    var t = t_start + jitter * step_len;
    var pos = ro + rd * t;
    let dpos = rd * step_len;

    for (var i: i32 = 0; i < steps; i = i + 1) {
        if transmittance < 0.03 || t > t_end {
            break;
        }
        // Parabolic spherical-shell altitude approximation (exact to <0.05% within 36 km, zero sqrt).
        let alt = pos.y + dot(pos.xz, pos.xz) * inv_2r;
        let h = clamp((alt - alt_bot) * inv_thick, 0.0, 1.0);
        let span_fade = select(1.0, smoothstep(t_end, t_start + max_span * 0.70, t), capped_span);
        let sigma_t = sample_cloud_density(pos, h, false, cp) * span_fade;

        if sigma_t > 1e-6 {
            // 2-step sun shadow march with exponentially increasing strides.
            let l_pos0 = pos + sun_off0;
            let l_h0 = clamp((l_pos0.y + dot(l_pos0.xz, l_pos0.xz) * inv_2r - alt_bot) * inv_thick, 0.0, 1.0);
            let l_pos1 = pos + sun_off1;
            let l_h1 = clamp((l_pos1.y + dot(l_pos1.xz, l_pos1.xz) * inv_2r - alt_bot) * inv_thick, 0.0, 1.0);
            let tau_sun = sample_cloud_density(l_pos0, l_h0, true, cp) * sun_w0
                + sample_cloud_density(l_pos1, l_h1, true, cp) * sun_w1;

            let beer = exp(-tau_sun * 1.15);
            let multi_scatter = 0.22 * exp(-tau_sun * 0.22);
            let powder = 1.0 - exp(-sigma_t * step_len * 2.5);
            let sun_atten = max(beer, multi_scatter) * mix(1.0, 0.45 + 0.85 * powder, 0.65);

            let amb_sky = mix(sky_horizon * 0.42, sky_zenith * 0.78, smoothstep(0.0, 0.85, h));
            let amb_atten = (0.30 + 0.70 * h) * (0.35 + 0.65 * exp(-tau_sun * 0.4));
            let luminance = sun_phase_scale * sun_atten
                + amb_sky * (amb_scale * amb_atten * 0.52);

            let step_trans = exp(-sigma_t * step_len);
            accum_light = accum_light + transmittance * luminance * (1.0 - step_trans);
            transmittance = transmittance * step_trans;
        }
        // Uniform step size (macro early-out keeps empty air cheap without skipping thin cloud edges).
        t = t + step_len;
        pos = pos + dpos;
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

    let q_max = max(vec2<i32>(u.quarter_viewport.xy) - vec2<i32>(1), vec2<i32>(0));
    let q_px = clamp(half_px / 2, vec2<i32>(0), q_max);
    let fresh = textureLoad(quarter_tex, q_px, 0);

    let history_valid = u.temporal.y > 0.5;
    let bayer_off = bayer2x2_offset(u32(u.temporal.x));
    let local_off = vec2<i32>(i32(u32(half_px.x) & 1u), i32(u32(half_px.y) & 1u));
    let is_active_pixel = (local_off.x == bayer_off.x) && (local_off.y == bayer_off.y);

    // Align 4-tap bilinear `(1, 2, 1) x (1, 2, 1) / 16` Gaussian tent lookups into `quarter_tex`
    // with the exact Bayer sub-pixel traced this frame (eliminating 4-frame sub-texel wobble and
    // cancelling 4x4 Bayer raymarch dither in 4 hardware-filtered taps, while reusing those taps
    // directly for the variance-guided history clamp).
    let q_texel = u.quarter_viewport.zw;
    let q_uv = clamp(
        uv - (vec2<f32>(bayer_off) - vec2<f32>(0.5)) * (0.5 * q_texel),
        q_texel * 0.5,
        vec2<f32>(1.0) - q_texel * 0.5,
    );
    let d_off = q_texel * 0.5;
    let b1 = textureSampleLevel(quarter_tex, lin_sampler, q_uv + vec2<f32>(-d_off.x, -d_off.y), 0.0);
    let b2 = textureSampleLevel(quarter_tex, lin_sampler, q_uv + vec2<f32>( d_off.x, -d_off.y), 0.0);
    let b3 = textureSampleLevel(quarter_tex, lin_sampler, q_uv + vec2<f32>(-d_off.x,  d_off.y), 0.0);
    let b4 = textureSampleLevel(quarter_tex, lin_sampler, q_uv + vec2<f32>( d_off.x,  d_off.y), 0.0);
    let filtered_curr = (b1 + b2 + b3 + b4) * 0.25;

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
        // First frame, camera cut, or newly exposed sky border: smooth 3x3 Gaussian tent upsample.
        return filtered_curr;
    }

    // Variance-guided neighborhood clamp (`mean +/- 1.65 * stddev`) computed directly from the 5
    // current-frame samples (`b1..b4` + `fresh`) prevents wind-drift ghost trails while absorbing
    // step variance so stationary clouds never pump or boil.
    let m1 = (b1 + b2 + b3 + b4 + fresh) * 0.2;
    let m2 = (b1 * b1 + b2 * b2 + b3 * b3 + b4 * b4 + fresh * fresh) * 0.2;
    let stddev = sqrt(max(m2 - m1 * m1, vec4<f32>(0.0)));
    let extent = max(stddev * 1.65, vec4<f32>(0.014, 0.014, 0.014, 0.018));
    let lo = vec4<f32>(
        max(m1.rgb - extent.rgb, vec3<f32>(0.0)),
        clamp(m1.a - extent.a, 0.0, 1.0),
    );
    let hi = vec4<f32>(
        max(m1.rgb + extent.rgb, vec3<f32>(0.0)),
        clamp(m1.a + extent.a, 0.0, 1.0),
    );

    let clamped_prev = clamp(prev_cloud, lo, hi);
    if is_active_pixel {
        let active_sample = mix(fresh, filtered_curr, 0.45);
        return mix(clamped_prev, active_sample, 0.22);
    }
    // Inactive Bayer sub-pixels retain their own converged `clamped_prev` (still variance-clamped
    // against `[lo, hi]` every frame so wind drift never ghosts) instead of decaying toward
    // neighbor-averaged `filtered_curr` in a 15 Hz sawtooth cycle.
    return clamped_prev;
}
"#;

pub(super) const CLOUDS_COMPOSITE_WGSL: &str = r#"
@group(0) @binding(2) var cloud_tex: texture_2d<f32>;
@group(0) @binding(3) var color_tex: texture_2d<f32>;
@group(0) @binding(4) var lin_sampler: sampler;
@group(0) @binding(5) var cloud_shadow_tex: texture_2d<f32>;

@fragment
fn fs_clouds_composite(in: FsOut) -> @location(0) vec4<f32> {
    let pix = clamp_full_px(vec2<i32>(in.uv * u.viewport.xy));
    let scene_col = textureLoad(color_tex, pix, 0);
    let d = load_depth(pix);
    let uv = (vec2<f32>(pix) + vec2<f32>(0.5)) * u.viewport.zw;
    // Foreground geometry: optionally modulate sunlit landscape/architecture with scalar cloud
    // shadow transmittance so drifting clouds sweep pools of light and shade across the ground.
    if d < 0.9999 {
        if u.cloud_shadow_params.x > 0.5 && u.cloud_shadow_params.z > 1e-4 {
            let ndc = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, d, 1.0);
            let wp_h = u.inv_view_proj * ndc;
            let wp = wp_h.xyz / select(wp_h.w, 1e-6, abs(wp_h.w) < 1e-6);
            let c_trans = eval_cloud_shadow_map(
                cloud_shadow_tex,
                lin_sampler,
                wp,
                u.cloud_shadow_matrix,
                u.cloud_shadow_params,
            );
            let surf_mul = mix(1.0, c_trans, u.cloud_shadow_params.z);
            return vec4<f32>(scene_col.rgb * surf_mul, scene_col.a);
        }
        return scene_col;
    }
    // Lightweight 2-tap rotated bilinear post-temporal filter smooths half-res Bayer phase with
    // minimal bandwidth while keeping `clouds` < 1.0 ms at 2560x1440.
    let h_off = vec2<f32>(0.35, -0.35) * u.half_viewport.zw;
    let c0 = textureSampleLevel(cloud_tex, lin_sampler, uv - h_off, 0.0);
    let c1 = textureSampleLevel(cloud_tex, lin_sampler, uv + h_off, 0.0);
    let cloud = (c0 + c1) * 0.5;
    let out_rgb = scene_col.rgb * cloud.a + cloud.rgb;
    return vec4<f32>(out_rgb, scene_col.a);
}
"#;
