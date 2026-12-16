//! WGSL compute and fullscreen shaders for hierarchical screen-space Radiance Cascades
//! (`RadianceCascadesConfig`, Sannikov / Freeman / Margel 2025):
//!
//! 1. `rc_pyramid_mip0_wgsl`: builds mip 0 of the half-resolution linear HDR radiance and
//!    `(view_normal.xyz, view_z)` geometry pyramids from `1×` or `4×` MSAA scene depth + HDR color.
//! 2. `RC_PYRAMID_DOWN_WGSL`: generates coarser half-resolution mip levels (`1..M`), preserving
//!    frontmost valid geometry so coarse silhouette probes never drop out.
//! 3. `RC_COARSE_BOUNCE_WGSL`: evaluates coarse 1st-bounce diffuse irradiance at mip 2 (`W/8 × H/8`)
//!    so cascade ray hits pick up stateless in-frame 2nd-bounce indirect light on frame 0.
//! 4. `RC_CASCADE_TRACE_WGSL`: dispatches coarse-to-fine cascades (`c = N-1` down to `0`) in
//!    direction-major layout, tracing disjoint 3D ray intervals with 1-step secant crossing
//!    refinement and merging the coarser cascade `(c + 1)` across 4 child directions and `2×2`
//!    bilateral spatial probes whenever an interval misses.
//! 5. `RC_PROBE_SH_WGSL` & `RC_SH_FILTER_WGSL`: projects cascade 0's 16 octahedral directions per
//!    probe into L1 Spherical Harmonics and applies a `3×3` plane- and normal-aware bilateral
//!    probe filter.
//! 6. `RC_COMPOSITE_WGSL`: upsamples cascade-0 L1 SH probes bilaterally at full resolution
//!    (`1×` or `4×` MSAA depth/normals), reconstructs non-negative Geomerics L1 clamped-cosine
//!    diffuse irradiance, and composites indirect bounce into linear HDR scene color.

const RC_SHARED_WGSL: &str = r#"
// Maps `[0, 1]^2` octahedral coordinates onto the unit 3D sphere `S^2` in view space.
fn rc_oct_to_dir(uv01: vec2<f32>) -> vec3<f32> {
    let st = uv01 * 2.0 - vec2<f32>(1.0);
    var v = vec3<f32>(st.x, st.y, 1.0 - abs(st.x) - abs(st.y));
    if v.z < 0.0 {
        let ox = (1.0 - abs(v.y)) * select(-1.0, 1.0, v.x >= 0.0);
        let oy = (1.0 - abs(v.x)) * select(-1.0, 1.0, v.y >= 0.0);
        v.x = ox;
        v.y = oy;
    }
    return normalize(v);
}

// Linearizes `0..=1` hardware depth into view-space `Z < 0` for perspective and orthographic
// right-handed projections without a `4x4` matrix multiply.
fn rc_view_z_from_depth(proj: mat4x4<f32>, depth: f32) -> f32 {
    let denom = depth * proj[2][3] - proj[2][2];
    return (proj[3][2] - depth * proj[3][3]) / select(denom, -1e-6, abs(denom) < 1e-6);
}

// Reconstructs view-space 3D position `(vx, vy, vz)` directly from `[0, 1]^2` UV and linear
// `view_z < 0` for perspective, TAA-jittered perspective, and orthographic projections.
fn rc_view_pos_from_uv_z(proj: mat4x4<f32>, uv: vec2<f32>, view_z: f32) -> vec3<f32> {
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let clip_w = proj[2][3] * view_z + proj[3][3];
    let vx = (ndc.x * clip_w - proj[2][0] * view_z - proj[3][0]) / proj[0][0];
    let vy = (ndc.y * clip_w - proj[2][1] * view_z - proj[3][1]) / proj[1][1];
    return vec3<f32>(vx, vy, view_z);
}

// Diffuse receiver reflectance estimator: defaults to neutral `0.70` on dark/shadowed receivers
// so unlit surfaces receive full colored bounce light while lit colored receivers preserve tint.
fn rc_receiver_albedo(hdr: vec3<f32>) -> vec3<f32> {
    let safe = max(hdr, vec3<f32>(0.0));
    let lum = dot(safe, vec3<f32>(0.2126, 0.7152, 0.0722));
    let neutral = vec3<f32>(0.70);
    let tinted = clamp(safe * (0.70 / max(lum, 1e-4)), vec3<f32>(0.10), vec3<f32>(0.88));
    return mix(neutral, tinted, clamp(lum * 6.0, 0.0, 1.0));
}

// Smoothly compresses extreme single-pixel specular fireflies while keeping HDR walls linear.
fn rc_soft_clamp_hdr(hdr: vec3<f32>) -> vec3<f32> {
    let safe = max(hdr, vec3<f32>(0.0));
    let lum = dot(safe, vec3<f32>(0.2126, 0.7152, 0.0722));
    return safe * (14.0 / max(lum, 14.0));
}
"#;

const RC_COMMON_UNIFORMS_WGSL: &str = r#"
struct RcCommonUniforms {
    proj: mat4x4<f32>,
    inv_proj: mat4x4<f32>,
    // [full_w, full_h, 1 / full_w, 1 / full_h]
    full_viewport: vec4<f32>,
    // [half_w, half_h, 1 / half_w, 1 / half_h]
    half_viewport: vec4<f32>,
    // [base_probes_x, base_probes_y, atlas_w, atlas_h]
    probe_grid: vec4<f32>,
    // [intensity, max_distance, sky_intensity, bounce_mip]
    gi_params: vec4<f32>,
};
"#;

const RC_DEPTH_1X_COMPUTE_DECL: &str = r#"
@group(0) @binding(1) var depth_tex: texture_depth_2d;

fn rc_load_closest_depth(px: vec2<i32>) -> f32 {
    return textureLoad(depth_tex, px, 0);
}
"#;

const RC_DEPTH_MSAA_COMPUTE_DECL: &str = r#"
@group(0) @binding(1) var depth_tex: texture_depth_multisampled_2d;

fn rc_load_closest_depth(px: vec2<i32>) -> f32 {
    return textureLoad(depth_tex, px, 0);
}
"#;

/// Pass 1a: Builds mip 0 of the half-resolution HDR radiance and `(view_normal.xyz, view_z)`
/// geometry pyramids from full-resolution HDR color and `1×` or `4×` MSAA scene depth.
pub(in crate::post) fn rc_pyramid_mip0_wgsl(msaa: bool) -> String {
    let depth_decl = if msaa {
        RC_DEPTH_MSAA_COMPUTE_DECL
    } else {
        RC_DEPTH_1X_COMPUTE_DECL
    };
    format!(
        "{RC_SHARED_WGSL}\n{RC_COMMON_UNIFORMS_WGSL}\n{depth_decl}\n{}",
        r#"
@group(0) @binding(0) var<uniform> u: RcCommonUniforms;
@group(0) @binding(2) var hdr_tex: texture_2d<f32>;
@group(0) @binding(3) var out_rad: texture_storage_2d<rgba16float, write>;
@group(0) @binding(4) var out_geom: texture_storage_2d<rgba16float, write>;

fn clamp_full_px(px: vec2<i32>) -> vec2<i32> {
    let max_px = max(vec2<i32>(u.full_viewport.xy) - vec2<i32>(1), vec2<i32>(0));
    return clamp(px, vec2<i32>(0), max_px);
}

fn full_px_to_uv(px: vec2<i32>) -> vec2<f32> {
    return (vec2<f32>(px) + vec2<f32>(0.5)) * u.full_viewport.zw;
}

fn reconstruct_full_view_pos(uv: vec2<f32>, depth: f32) -> vec3<f32> {
    let vz = rc_view_z_from_depth(u.proj, depth);
    return rc_view_pos_from_uv_z(u.proj, uv, vz);
}

@compute @workgroup_size(8, 8, 1)
fn cs_pyramid_mip0(@builtin(global_invocation_id) gid: vec3<u32>) {
    let half_dims = max(vec2<i32>(u.half_viewport.xy), vec2<i32>(1));
    let hpx = vec2<i32>(gid.xy);
    if hpx.x >= half_dims.x || hpx.y >= half_dims.y {
        return;
    }

    let base_px = hpx * 2;
    var best_px = clamp_full_px(base_px);
    var best_d = 1.0;
    var geom_rad_sum = vec3<f32>(0.0);
    var geom_count = 0.0;
    var sky_rad_sum = vec3<f32>(0.0);

    for (var oy: i32 = 0; oy < 2; oy = oy + 1) {
        for (var ox: i32 = 0; ox < 2; ox = ox + 1) {
            let fpx = clamp_full_px(base_px + vec2<i32>(ox, oy));
            let d = rc_load_closest_depth(fpx);
            let c = max(textureLoad(hdr_tex, fpx, 0).rgb, vec3<f32>(0.0));
            sky_rad_sum += c;
            if d < 0.99999 {
                geom_rad_sum += c;
                geom_count += 1.0;
                if d < best_d {
                    best_d = d;
                    best_px = fpx;
                }
            }
        }
    }

    if geom_count < 0.5 {
        let sky_rgb = rc_soft_clamp_hdr(sky_rad_sum * 0.25 * max(u.gi_params.z, 0.0));
        textureStore(out_rad, hpx, vec4<f32>(sky_rgb, 0.0));
        textureStore(out_geom, hpx, vec4<f32>(0.0, 0.0, 1.0, 0.0));
        return;
    }

    let p_c = reconstruct_full_view_pos(full_px_to_uv(best_px), best_d);
    let px_l = clamp_full_px(best_px + vec2<i32>(-1, 0));
    let px_r = clamp_full_px(best_px + vec2<i32>( 1, 0));
    let px_u = clamp_full_px(best_px + vec2<i32>( 0, -1));
    let px_d = clamp_full_px(best_px + vec2<i32>( 0,  1));

    let d_l = rc_load_closest_depth(px_l);
    let d_r = rc_load_closest_depth(px_r);
    let d_u = rc_load_closest_depth(px_u);
    let d_d = rc_load_closest_depth(px_d);

    let use_r = abs(d_r - best_d) < abs(best_d - d_l);
    let use_u = abs(d_u - best_d) < abs(best_d - d_d);
    let valid_h = select(d_l < 0.99999, d_r < 0.99999, use_r);
    let valid_v = select(d_d < 0.99999, d_u < 0.99999, use_u);

    let is_persp = u.proj[3][3] < 0.5;
    let view_dir = select(vec3<f32>(0.0, 0.0, 1.0), normalize(-p_c), is_persp);
    var n = view_dir;
    if valid_h && valid_v {
        let p_h = select(
            reconstruct_full_view_pos(full_px_to_uv(px_l), d_l),
            reconstruct_full_view_pos(full_px_to_uv(px_r), d_r),
            use_r,
        );
        let p_v = select(
            reconstruct_full_view_pos(full_px_to_uv(px_d), d_d),
            reconstruct_full_view_pos(full_px_to_uv(px_u), d_u),
            use_u,
        );
        let dp_dx = select(p_c - p_h, p_h - p_c, use_r);
        let dp_dy = select(p_c - p_v, p_v - p_c, use_u);
        let raw_n = cross(dp_dx, dp_dy);
        let n_len2 = dot(raw_n, raw_n);
        if n_len2 > 1e-14 {
            n = raw_n * inverseSqrt(n_len2);
            if dot(n, view_dir) < 0.0 {
                n = -n;
            }
        }
    }

    let avg_hdr = rc_soft_clamp_hdr(geom_rad_sum / geom_count);
    textureStore(out_rad, hpx, vec4<f32>(avg_hdr, 1.0));
    textureStore(out_geom, hpx, vec4<f32>(n, min(p_c.z, -1e-3)));
}
"#
    )
}

/// Pass 1b: Downsamples mip `m - 1` of the half-res radiance and geometry pyramids into mip `m`.
pub(in crate::post) const RC_PYRAMID_DOWN_WGSL: &str = r#"
struct RcMipDownUniforms {
    // [src_w, src_h, dst_w, dst_h]
    dims: vec4<u32>,
};

@group(0) @binding(0) var<uniform> u: RcMipDownUniforms;
@group(0) @binding(1) var src_rad: texture_2d<f32>;
@group(0) @binding(2) var src_geom: texture_2d<f32>;
@group(0) @binding(3) var dst_rad: texture_storage_2d<rgba16float, write>;
@group(0) @binding(4) var dst_geom: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn cs_pyramid_down(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= u.dims.z || gid.y >= u.dims.w {
        return;
    }
    let dpx = vec2<i32>(gid.xy);
    let src_max = max(vec2<i32>(i32(u.dims.x) - 1, i32(u.dims.y) - 1), vec2<i32>(0));
    let base = dpx * 2;

    var rad_geom_sum = vec3<f32>(0.0);
    var rad_sky_sum = vec3<f32>(0.0);
    var geom_count = 0.0;
    var front_z = -1e9;
    var taps_g: array<vec4<f32>, 4>;

    for (var oy: i32 = 0; oy < 2; oy = oy + 1) {
        for (var ox: i32 = 0; ox < 2; ox = ox + 1) {
            let spx = clamp(base + vec2<i32>(ox, oy), vec2<i32>(0), src_max);
            let r = textureLoad(src_rad, spx, 0);
            let g = textureLoad(src_geom, spx, 0);
            taps_g[oy * 2 + ox] = g;
            rad_sky_sum += r.rgb;
            if g.w < -1e-4 {
                rad_geom_sum += r.rgb;
                geom_count += 1.0;
                front_z = max(front_z, g.w);
            }
        }
    }

    if geom_count < 0.5 {
        textureStore(dst_rad, dpx, vec4<f32>(rad_sky_sum * 0.25, 0.0));
        textureStore(dst_geom, dpx, vec4<f32>(0.0, 0.0, 1.0, 0.0));
        return;
    }

    let inv_z_sigma = 1.0 / max(0.10 * abs(front_z), 0.05);
    var n_sum = vec3<f32>(0.0);
    for (var i: i32 = 0; i < 4; i = i + 1) {
        let g = taps_g[i];
        if g.w < -1e-4 {
            let wz = exp(-abs(g.w - front_z) * inv_z_sigma);
            n_sum += g.xyz * wz;
        }
    }
    let n_len2 = dot(n_sum, n_sum);
    let n_out = select(vec3<f32>(0.0, 0.0, 1.0), n_sum * inverseSqrt(n_len2), n_len2 > 1e-10);
    textureStore(dst_rad, dpx, vec4<f32>(rad_geom_sum / geom_count, 1.0));
    textureStore(dst_geom, dpx, vec4<f32>(n_out, min(front_z, -1e-3)));
}
"#;

/// Pass 2: Stateless coarse 1st-bounce diffuse irradiance pass at `bounce_mip` (`W/8 × H/8`)
/// feeding secondary diffuse bounce into all subsequent cascade ray hits.
pub(in crate::post) fn rc_coarse_bounce_wgsl() -> String {
    format!(
        "{RC_SHARED_WGSL}\n{RC_COMMON_UNIFORMS_WGSL}\n{}",
        r#"
@group(0) @binding(0) var<uniform> u: RcCommonUniforms;
@group(0) @binding(1) var rad_pyr: texture_2d<f32>;
@group(0) @binding(2) var geom_pyr: texture_2d<f32>;
@group(0) @binding(3) var lin_sampler: sampler;
@group(0) @binding(4) var out_bounce: texture_storage_2d<rgba16float, write>;

// 8 deterministic Fibonacci hemisphere samples `(cos_phi * sin_theta, sin_phi * sin_theta, cos_theta)`.
const HEMI_DIRS: array<vec3<f32>, 8> = array<vec3<f32>, 8>(
    vec3<f32>( 0.353553,  0.000000, 0.935414),
    vec3<f32>(-0.415627,  0.380266, 0.826136),
    vec3<f32>( 0.064109, -0.697843, 0.713369),
    vec3<f32>( 0.562422,  0.583895, 0.585447),
    vec3<f32>(-0.858845, -0.088823, 0.504476),
    vec3<f32>( 0.654032, -0.635877, 0.409759),
    vec3<f32>(-0.081523,  0.946953, 0.310860),
    vec3<f32>(-0.719155, -0.669630, 0.185505),
);

fn build_onb(n: vec3<f32>) -> mat3x3<f32> {
    let s = select(-1.0, 1.0, n.z >= 0.0);
    let a = -1.0 / (s + n.z);
    let b = n.x * n.y * a;
    let t = vec3<f32>(1.0 + s * n.x * n.x * a, s * b, -s * n.x);
    let bitan = vec3<f32>(b, s + n.y * n.y * a, -n.y);
    return mat3x3<f32>(t, bitan, n);
}

@compute @workgroup_size(8, 8, 1)
fn cs_coarse_bounce(@builtin(global_invocation_id) gid: vec3<u32>) {
    let mip = i32(u.gi_params.w);
    let b_dims = vec2<i32>(textureDimensions(geom_pyr, mip));
    let bpx = vec2<i32>(gid.xy);
    if bpx.x >= b_dims.x || bpx.y >= b_dims.y {
        return;
    }

    let g0 = textureLoad(geom_pyr, bpx, mip);
    if g0.w >= -1e-4 {
        textureStore(out_bounce, bpx, vec4<f32>(0.0));
        return;
    }

    let r0 = textureLoad(rad_pyr, bpx, mip).rgb;
    let uv0 = (vec2<f32>(bpx) + vec2<f32>(0.5)) / vec2<f32>(b_dims);
    let n0 = normalize(g0.xyz);
    let p0 = rc_view_pos_from_uv_z(u.proj, uv0, g0.w) + n0 * max(0.05, 0.02 * abs(g0.w));
    let basis = build_onb(n0);

    let max_d = max(u.gi_params.y * 0.75, 0.5);
    let dt = max_d * 0.25;
    let c_orig = u.proj * vec4<f32>(p0, 1.0);

    var irr_sum = vec3<f32>(0.0);
    var w_sum = 0.0;

    for (var d: u32 = 0u; d < 8u; d = d + 1u) {
        let local = HEMI_DIRS[d];
        let omega = basis * local;
        let cos_w = local.z;
        w_sum += cos_w;
        let c_dir = u.proj * vec4<f32>(omega, 0.0);
        var was_front = true;

        for (var s: u32 = 1u; s <= 4u; s = s + 1u) {
            let t = dt * f32(s);
            let ray_z = p0.z + omega.z * t;
            if ray_z >= -1e-2 {
                break;
            }
            let clip = c_orig + c_dir * t;
            if clip.w <= 1e-5 {
                break;
            }
            let ndc = clip.xy / clip.w;
            let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
            if uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 {
                break;
            }
            let spx = clamp(vec2<i32>(uv * vec2<f32>(b_dims)), vec2<i32>(0), b_dims - vec2<i32>(1));
            let gs = textureLoad(geom_pyr, spx, mip);
            if gs.w >= -1e-4 {
                was_front = true;
                continue;
            }
            let dz = ray_z - gs.w;
            let thick = max(0.45, 2.0 * dt);
            if dz <= 0.0 && dz >= -thick && was_front {
                let ns = normalize(gs.xyz);
                let facing = smoothstep(-0.15, 0.25, dot(ns, -omega));
                if facing > 1e-4 {
                    let hit_rad = max(
                        textureSampleLevel(rad_pyr, lin_sampler, uv, f32(mip)).rgb,
                        vec3<f32>(0.0),
                    );
                    irr_sum += hit_rad * facing * cos_w;
                }
                break;
            }
            was_front = dz > -0.05;
        }
    }

    let irr = irr_sum / max(w_sum, 1e-4);
    let albedo = rc_receiver_albedo(r0);
    let second_emit = albedo * 0.45 * irr;
    textureStore(out_bounce, bpx, vec4<f32>(second_emit, 1.0));
}
"#
    )
}

/// Pass 3: Coarse-to-fine screen-space Radiance Cascades compute pass (`c = N-1` down to `0`).
pub(in crate::post) fn rc_cascade_trace_wgsl() -> String {
    format!(
        "{RC_SHARED_WGSL}\n{}",
        r#"
struct RcCascadeUniforms {
    proj: mat4x4<f32>,
    // [half_w, half_h, 1 / half_w, 1 / half_h]
    half_viewport: vec4<f32>,
    // [probes_x, probes_y, ang_dim, cascade_index]
    cascade_dims: vec4<u32>,
    // [coarse_probes_x, coarse_probes_y, coarse_ang_dim, is_coarsest]
    coarse_dims: vec4<u32>,
    // [t_start, t_end, step_count_f, max_distance]
    interval: vec4<f32>,
    // [near_plane, sky_intensity, rad_mip_level, geom_mip_level]
    trace_params: vec4<f32>,
    // [atlas_w, atlas_h, pyramid_mips, use_second_bounce]
    atlas_dims: vec4<u32>,
};

@group(0) @binding(0) var<uniform> u: RcCascadeUniforms;
@group(0) @binding(1) var rad_pyr: texture_2d<f32>;
@group(0) @binding(2) var geom_pyr: texture_2d<f32>;
@group(0) @binding(3) var bounce_tex: texture_2d<f32>;
@group(0) @binding(4) var coarse_cascade_tex: texture_2d<f32>;
@group(0) @binding(5) var lin_sampler: sampler;
@group(0) @binding(6) var dst_cascade_tex: texture_storage_2d<rgba16float, write>;

fn load_probe_geom(uv: vec2<f32>, d0: vec2<i32>, fallback_mip: i32) -> vec4<f32> {
    let p0 = clamp(vec2<i32>(uv * vec2<f32>(d0)), vec2<i32>(0), d0 - vec2<i32>(1));
    let g0 = textureLoad(geom_pyr, p0, 0);
    if g0.w < -1e-4 || fallback_mip <= 0 {
        return g0;
    }
    let df = vec2<i32>(textureDimensions(geom_pyr, fallback_mip));
    let pf = clamp(vec2<i32>(uv * vec2<f32>(df)), vec2<i32>(0), df - vec2<i32>(1));
    return textureLoad(geom_pyr, pf, fallback_mip);
}

@compute @workgroup_size(8, 8, 1)
fn cs_trace_cascade(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= u.atlas_dims.x || gid.y >= u.atlas_dims.y {
        return;
    }

    let probes_x = u.cascade_dims.x;
    let probes_y = u.cascade_dims.y;
    let ang_dim = u.cascade_dims.z;
    let cascade_idx = u.cascade_dims.w;
    let max_mip = max(i32(u.atlas_dims.z) - 1, 0);
    let g0_dims = max(vec2<i32>(u.half_viewport.xy), vec2<i32>(1));

    // Direction-major layout: all threads in an 8x8 workgroup trace the exact same 3D ray
    // direction across adjacent spatial probes for maximum L1 texture cache coherence.
    let dir_idx = vec2<u32>(gid.x / probes_x, gid.y / probes_y);
    let probe_idx = vec2<u32>(gid.x % probes_x, gid.y % probes_y);
    let dst_px = vec2<i32>(gid.xy);

    let probe_uv = (vec2<f32>(probe_idx) + vec2<f32>(0.5))
        / vec2<f32>(f32(probes_x), f32(probes_y));
    let g_probe = load_probe_geom(probe_uv, g0_dims, min(i32(cascade_idx), max_mip));
    if g_probe.w >= -1e-4 {
        textureStore(dst_cascade_tex, dst_px, vec4<f32>(0.0));
        return;
    }

    let n_0 = normalize(g_probe.xyz);
    let z_0 = g_probe.w;
    let oct_uv = (vec2<f32>(dir_idx) + vec2<f32>(0.5)) / f32(ang_dim);
    let omega = rc_oct_to_dir(oct_uv);

    // Skip deep back-hemisphere rays while leaving generous horizon margin for curved neighbors.
    let hemi_cutoff = select(-0.35, -0.20, cascade_idx == 0u);
    if dot(omega, n_0) <= hemi_cutoff {
        textureStore(dst_cascade_tex, dst_px, vec4<f32>(0.0));
        return;
    }

    let p_0 = rc_view_pos_from_uv_z(u.proj, probe_uv, z_0);
    let normal_bias = max(0.02, 0.008 * abs(z_0));
    let p_origin = p_0 + n_0 * normal_bias;

    let c_orig = u.proj * vec4<f32>(p_origin, 1.0);
    let c_dir = u.proj * vec4<f32>(omega, 0.0);

    let t_start = u.interval.x;
    let t_end = u.interval.y;
    let steps = max(u32(u.interval.z), 1u);
    let dt = (t_end - t_start) / f32(steps);
    let near_z = -max(u.trace_params.x, 1e-3);
    let rad_mip = u.trace_params.z;
    let geom_mip = clamp(i32(u.trace_params.w), 0, max_mip);
    let geom_dims = vec2<i32>(textureDimensions(geom_pyr, geom_mip));

    var prev_uv = probe_uv;
    var prev_dz = normal_bias;
    var was_in_front = true;
    var last_sky_uv = probe_uv;
    var last_was_sky = false;

    if t_start > 0.0 {
        let z_init = p_origin.z + omega.z * t_start;
        let clip_init = c_orig + c_dir * t_start;
        if z_init < near_z && clip_init.w > 1e-5 {
            let ndc0 = clip_init.xy / clip_init.w;
            let uv0 = vec2<f32>(ndc0.x * 0.5 + 0.5, 0.5 - ndc0.y * 0.5);
            if uv0.x >= 0.0 && uv0.x <= 1.0 && uv0.y >= 0.0 && uv0.y <= 1.0 {
                prev_uv = uv0;
                let gpx0 = clamp(
                    vec2<i32>(uv0 * vec2<f32>(geom_dims)),
                    vec2<i32>(0),
                    geom_dims - vec2<i32>(1),
                );
                let g0 = textureLoad(geom_pyr, gpx0, geom_mip);
                if g0.w < -1e-4 {
                    let dz0 = z_init - g0.w;
                    was_in_front = dz0 > -0.04;
                    prev_dz = max(dz0, 0.0);
                }
            }
        }
    }

    var hit = false;
    var out_radiance = vec3<f32>(0.0);

    for (var s: u32 = 1u; s <= steps; s = s + 1u) {
        let t = t_start + dt * f32(s);
        let ray_z = p_origin.z + omega.z * t;
        if ray_z >= near_z {
            break;
        }
        let clip = c_orig + c_dir * t;
        if clip.w <= 1e-5 {
            break;
        }
        let ndc = clip.xy / clip.w;
        let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
        if uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 {
            break;
        }

        let gpx = clamp(
            vec2<i32>(uv * vec2<f32>(geom_dims)),
            vec2<i32>(0),
            geom_dims - vec2<i32>(1),
        );
        let g_sample = textureLoad(geom_pyr, gpx, geom_mip);
        if g_sample.w >= -1e-4 {
            was_in_front = true;
            prev_uv = uv;
            prev_dz = 1.0;
            last_sky_uv = uv;
            last_was_sky = true;
            continue;
        }
        last_was_sky = false;

        let cur_dz = ray_z - g_sample.w;
        let thickness = max(0.28, 1.85 * dt + 0.06 * t);
        if cur_dz <= 0.0 && cur_dz >= -thickness && was_in_front {
            let alpha = clamp(prev_dz / max(prev_dz - cur_dz, 1e-4), 0.0, 1.0);
            let hit_uv = mix(prev_uv, uv, alpha);
            let hit_t = mix(t - dt, t, alpha);

            let hit_px0 = clamp(
                vec2<i32>(hit_uv * vec2<f32>(g0_dims)),
                vec2<i32>(0),
                g0_dims - vec2<i32>(1),
            );
            let g_hit0 = textureLoad(geom_pyr, hit_px0, 0);
            let g_hit = select(g_sample, g_hit0, g_hit0.w < -1e-4);
            let p_surf = rc_view_pos_from_uv_z(u.proj, hit_uv, g_hit.w);

            if dot(p_surf - p_0, n_0) > 0.015 + 0.008 * hit_t {
                hit = true;
                let n_hit = normalize(g_hit.xyz);
                let facing = smoothstep(-0.15, 0.25, dot(n_hit, -omega));
                if facing > 1e-4 {
                    let direct_rad = max(
                        textureSampleLevel(rad_pyr, lin_sampler, hit_uv, rad_mip).rgb,
                        vec3<f32>(0.0),
                    );
                    var second_rad = vec3<f32>(0.0);
                    if u.atlas_dims.w != 0u {
                        second_rad = max(
                            textureSampleLevel(bounce_tex, lin_sampler, hit_uv, 0.0).rgb,
                            vec3<f32>(0.0),
                        );
                    }
                    let range_fade = 1.0 - smoothstep(u.interval.w * 0.80, u.interval.w, hit_t);
                    out_radiance = (direct_rad + second_rad) * facing * range_fade;
                }
                break;
            }
        }

        was_in_front = cur_dz > -0.03;
        prev_uv = uv;
        prev_dz = max(cur_dz, 0.0);
    }

    if !hit {
        if u.coarse_dims.w != 0u {
            if last_was_sky && u.trace_params.y > 0.0 {
                out_radiance = max(
                    textureSampleLevel(rad_pyr, lin_sampler, last_sky_uv, rad_mip).rgb,
                    vec3<f32>(0.0),
                );
            }
        } else {
            let c_px = i32(u.coarse_dims.x);
            let c_py = i32(u.coarse_dims.y);
            let c_dims_f = vec2<f32>(f32(c_px), f32(c_py));
            let cp_f = probe_uv * c_dims_f - vec2<f32>(0.5);
            let cp_base = vec2<i32>(floor(cp_f));
            let frac = clamp(cp_f - vec2<f32>(cp_base), vec2<f32>(0.0), vec2<f32>(1.0));
            let inv_plane_sigma = 1.0 / max(0.08 * abs(z_0), 0.05);
            let smooth_plane_tol = max(0.02 * abs(z_0), 0.015);
            let coarse_fallback_mip = min(i32(cascade_idx + 1u), max_mip);

            var tap_cp: array<vec2<i32>, 4>;
            var tap_bilin: array<f32, 4>;
            var tap_w: array<f32, 4>;
            var tap_valid: array<bool, 4>;
            var tap_fb_ok: array<bool, 4>;
            var all_smooth = true;

            for (var oy: i32 = 0; oy < 2; oy = oy + 1) {
                let wy = select(1.0 - frac.y, frac.y, oy == 1);
                for (var ox: i32 = 0; ox < 2; ox = ox + 1) {
                    let idx = oy * 2 + ox;
                    let wx = select(1.0 - frac.x, frac.x, ox == 1);
                    let w_bilin = wx * wy;
                    let cp = clamp(
                        cp_base + vec2<i32>(ox, oy),
                        vec2<i32>(0),
                        vec2<i32>(c_px - 1, c_py - 1),
                    );
                    tap_cp[idx] = cp;
                    tap_bilin[idx] = w_bilin;
                    let cp_uv = (vec2<f32>(cp) + vec2<f32>(0.5)) / c_dims_f;
                    let gc = load_probe_geom(cp_uv, g0_dims, coarse_fallback_mip);
                    if gc.w < -1e-4 {
                        tap_valid[idx] = true;
                        let n_c = normalize(gc.xyz);
                        let nd = dot(n_0, n_c);
                        tap_fb_ok[idx] = nd > -0.10;
                        if nd > 0.05 {
                            let p_c = rc_view_pos_from_uv_z(u.proj, cp_uv, gc.w);
                            let plane_d = abs(dot(n_0, p_c - p_0));
                            let nd2 = nd * nd;
                            tap_w[idx] = w_bilin * exp(-plane_d * inv_plane_sigma) * (nd2 * nd2);
                            if nd < 0.94 || plane_d > smooth_plane_tol {
                                all_smooth = false;
                            }
                        } else {
                            tap_w[idx] = 0.0;
                            all_smooth = false;
                        }
                    } else {
                        tap_valid[idx] = false;
                        tap_fb_ok[idx] = false;
                        tap_w[idx] = 0.0;
                        all_smooth = false;
                    }
                }
            }

            if all_smooth {
                // Fast path on planar interiors: 1 hardware-bilinear tap per child direction tile
                // (4 taps instead of 16 loads), clamped half a texel inside each tile boundary.
                let inv_atlas = 1.0 / vec2<f32>(f32(u.atlas_dims.x), f32(u.atlas_dims.y));
                let local_xy = clamp(
                    probe_uv * c_dims_f,
                    vec2<f32>(0.5),
                    max(c_dims_f - vec2<f32>(0.5), vec2<f32>(0.5)),
                );
                var branch_sum = vec3<f32>(0.0);
                for (var ay: u32 = 0u; ay < 2u; ay = ay + 1u) {
                    let tile_y = f32((dir_idx.y * 2u + ay) * u.coarse_dims.y) + local_xy.y;
                    for (var ax: u32 = 0u; ax < 2u; ax = ax + 1u) {
                        let tile_x = f32((dir_idx.x * 2u + ax) * u.coarse_dims.x) + local_xy.x;
                        branch_sum += textureSampleLevel(
                            coarse_cascade_tex,
                            lin_sampler,
                            vec2<f32>(tile_x, tile_y) * inv_atlas,
                            0.0,
                        ).rgb;
                    }
                }
                out_radiance = branch_sum * 0.25;
            } else {
                var merged_sum = vec3<f32>(0.0);
                var w_sum = 0.0;
                var fallback_sum = vec3<f32>(0.0);
                var fallback_w = 0.0;

                for (var idx: i32 = 0; idx < 4; idx = idx + 1) {
                    if tap_valid[idx] && (tap_w[idx] > 1e-6 || tap_fb_ok[idx]) {
                        let cp = tap_cp[idx];
                        var branch_sum = vec3<f32>(0.0);
                        for (var ay: u32 = 0u; ay < 2u; ay = ay + 1u) {
                            let cdy = i32(dir_idx.y * 2u + ay) * c_py + cp.y;
                            for (var ax: u32 = 0u; ax < 2u; ax = ax + 1u) {
                                let cdx = i32(dir_idx.x * 2u + ax) * c_px + cp.x;
                                branch_sum += textureLoad(
                                    coarse_cascade_tex,
                                    vec2<i32>(cdx, cdy),
                                    0,
                                ).rgb;
                            }
                        }
                        let branch_avg = branch_sum * 0.25;
                        if tap_w[idx] > 1e-6 {
                            merged_sum += branch_avg * tap_w[idx];
                            w_sum += tap_w[idx];
                        }
                        if tap_fb_ok[idx] {
                            fallback_sum += branch_avg * tap_bilin[idx];
                            fallback_w += tap_bilin[idx];
                        }
                    }
                }

                if w_sum > 1e-6 {
                    out_radiance = merged_sum / w_sum;
                } else if fallback_w > 1e-6 {
                    out_radiance = fallback_sum / fallback_w;
                }
            }
        }
    }

    textureStore(
        dst_cascade_tex,
        dst_px,
        vec4<f32>(max(out_radiance, vec3<f32>(0.0)), select(1.0, 0.0, hit)),
    );
}
"#
    )
}

/// Pass 4a: Projects cascade 0's `4×4 = 16` octahedral directions per probe into L1 Spherical
/// Harmonics `(R_0, R_1.x, R_1.y, R_1.z)` for R, G, and B.
pub(in crate::post) fn rc_probe_sh_wgsl() -> String {
    format!(
        "{RC_SHARED_WGSL}\n{RC_COMMON_UNIFORMS_WGSL}\n{}",
        r#"
@group(0) @binding(0) var<uniform> u: RcCommonUniforms;
@group(0) @binding(1) var cascade0_tex: texture_2d<f32>;
@group(0) @binding(2) var geom_pyr: texture_2d<f32>;
@group(0) @binding(3) var out_sh_r: texture_storage_2d<rgba16float, write>;
@group(0) @binding(4) var out_sh_g: texture_storage_2d<rgba16float, write>;
@group(0) @binding(5) var out_sh_b: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn cs_collapse_probes_sh(@builtin(global_invocation_id) gid: vec3<u32>) {
    let probes = max(vec2<i32>(u.probe_grid.xy), vec2<i32>(1));
    let p = vec2<i32>(gid.xy);
    if p.x >= probes.x || p.y >= probes.y {
        return;
    }

    let p_uv = (vec2<f32>(p) + vec2<f32>(0.5)) / vec2<f32>(probes);
    let g_dims = vec2<i32>(textureDimensions(geom_pyr, 0));
    let gpx = clamp(vec2<i32>(p_uv * vec2<f32>(g_dims)), vec2<i32>(0), g_dims - vec2<i32>(1));
    let g = textureLoad(geom_pyr, gpx, 0);
    if g.w >= -1e-4 {
        textureStore(out_sh_r, p, vec4<f32>(0.0));
        textureStore(out_sh_g, p, vec4<f32>(0.0));
        textureStore(out_sh_b, p, vec4<f32>(0.0));
        return;
    }

    let n_p = normalize(g.xyz);
    var sh_r = vec4<f32>(0.0);
    var sh_g = vec4<f32>(0.0);
    var sh_b = vec4<f32>(0.0);

    for (var dy: i32 = 0; dy < 4; dy = dy + 1) {
        let ay = dy * probes.y + p.y;
        for (var dx: i32 = 0; dx < 4; dx = dx + 1) {
            let ax = dx * probes.x + p.x;
            let oct_uv = (vec2<f32>(f32(dx), f32(dy)) + vec2<f32>(0.5)) * 0.25;
            let omega = rc_oct_to_dir(oct_uv);
            let hemi_w = smoothstep(-0.15, 0.05, dot(omega, n_p));
            if hemi_w > 1e-4 {
                let rad = max(textureLoad(cascade0_tex, vec2<i32>(ax, ay), 0).rgb, vec3<f32>(0.0))
                    * hemi_w;
                let basis = vec4<f32>(1.0, omega.x, omega.y, omega.z);
                sh_r += basis * rad.r;
                sh_g += basis * rad.g;
                sh_b += basis * rad.b;
            }
        }
    }

    let scale = 1.0 / 16.0;
    textureStore(out_sh_r, p, sh_r * scale);
    textureStore(out_sh_g, p, sh_g * scale);
    textureStore(out_sh_b, p, sh_b * scale);
}
"#
    )
}

/// Pass 4b: `3×3` plane- and normal-aware cross-bilateral probe filter in L1 SH space, ensuring
/// completely smooth spatial irradiance fields while preserving crisp 90° creases and silhouettes.
pub(in crate::post) fn rc_sh_filter_wgsl() -> String {
    format!(
        "{RC_SHARED_WGSL}\n{RC_COMMON_UNIFORMS_WGSL}\n{}",
        r#"
@group(0) @binding(0) var<uniform> u: RcCommonUniforms;
@group(0) @binding(1) var geom_pyr: texture_2d<f32>;
@group(0) @binding(2) var in_sh_r: texture_2d<f32>;
@group(0) @binding(3) var in_sh_g: texture_2d<f32>;
@group(0) @binding(4) var in_sh_b: texture_2d<f32>;
@group(0) @binding(5) var out_sh_r: texture_storage_2d<rgba16float, write>;
@group(0) @binding(6) var out_sh_g: texture_storage_2d<rgba16float, write>;
@group(0) @binding(7) var out_sh_b: texture_storage_2d<rgba16float, write>;

const KERNEL_1D: array<f32, 3> = array<f32, 3>(0.5, 1.0, 0.5);

@compute @workgroup_size(8, 8, 1)
fn cs_filter_probes_sh(@builtin(global_invocation_id) gid: vec3<u32>) {
    let probes = max(vec2<i32>(u.probe_grid.xy), vec2<i32>(1));
    let p = vec2<i32>(gid.xy);
    if p.x >= probes.x || p.y >= probes.y {
        return;
    }

    let g_dims = vec2<i32>(textureDimensions(geom_pyr, 0));
    let p_uv = (vec2<f32>(p) + vec2<f32>(0.5)) / vec2<f32>(probes);
    let gpx = clamp(vec2<i32>(p_uv * vec2<f32>(g_dims)), vec2<i32>(0), g_dims - vec2<i32>(1));
    let g0 = textureLoad(geom_pyr, gpx, 0);
    if g0.w >= -1e-4 {
        textureStore(out_sh_r, p, vec4<f32>(0.0));
        textureStore(out_sh_g, p, vec4<f32>(0.0));
        textureStore(out_sh_b, p, vec4<f32>(0.0));
        return;
    }

    let n0 = normalize(g0.xyz);
    let pos0 = rc_view_pos_from_uv_z(u.proj, p_uv, g0.w);
    let inv_plane_sigma = 1.0 / max(0.05 * abs(g0.w), 0.035);

    var sum_r = vec4<f32>(0.0);
    var sum_g = vec4<f32>(0.0);
    var sum_b = vec4<f32>(0.0);
    var sum_w = 0.0;

    for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
        let ky = KERNEL_1D[dy + 1];
        for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
            let q = clamp(p + vec2<i32>(dx, dy), vec2<i32>(0), probes - vec2<i32>(1));
            let q_uv = (vec2<f32>(q) + vec2<f32>(0.5)) / vec2<f32>(probes);
            let q_gpx = clamp(
                vec2<i32>(q_uv * vec2<f32>(g_dims)),
                vec2<i32>(0),
                g_dims - vec2<i32>(1),
            );
            let gq = textureLoad(geom_pyr, q_gpx, 0);
            if gq.w < -1e-4 {
                let nq = normalize(gq.xyz);
                let nd = dot(n0, nq);
                if nd > 0.10 {
                    let posq = rc_view_pos_from_uv_z(u.proj, q_uv, gq.w);
                    let plane_d = abs(dot(n0, posq - pos0));
                    let nd2 = nd * nd;
                    let w = KERNEL_1D[dx + 1] * ky * exp(-plane_d * inv_plane_sigma) * (nd2 * nd2);
                    sum_r += textureLoad(in_sh_r, q, 0) * w;
                    sum_g += textureLoad(in_sh_g, q, 0) * w;
                    sum_b += textureLoad(in_sh_b, q, 0) * w;
                    sum_w += w;
                }
            }
        }
    }

    if sum_w <= 1e-6 {
        textureStore(out_sh_r, p, textureLoad(in_sh_r, p, 0));
        textureStore(out_sh_g, p, textureLoad(in_sh_g, p, 0));
        textureStore(out_sh_b, p, textureLoad(in_sh_b, p, 0));
        return;
    }

    let inv_w = 1.0 / sum_w;
    textureStore(out_sh_r, p, sum_r * inv_w);
    textureStore(out_sh_g, p, sum_g * inv_w);
    textureStore(out_sh_b, p, sum_b * inv_w);
}
"#
    )
}

const RC_DEPTH_1X_FS_DECL: &str = r#"
@group(0) @binding(1) var depth_tex: texture_depth_2d;

fn rc_fs_sample0_depth(px: vec2<i32>) -> f32 {
    return textureLoad(depth_tex, px, 0);
}
"#;

const RC_DEPTH_MSAA_FS_DECL: &str = r#"
@group(0) @binding(1) var depth_tex: texture_depth_multisampled_2d;

fn rc_fs_sample0_depth(px: vec2<i32>) -> f32 {
    return textureLoad(depth_tex, px, 0);
}
"#;

/// Pass 5: Full-resolution HDR composite pass (`1×` and `4×` MSAA depth/normal reconstruction,
/// `2×2` bilateral probe upsampling, and Geomerics non-negative L1 SH clamped-cosine evaluation).
pub(in crate::post) fn rc_composite_body_wgsl(msaa: bool) -> String {
    let depth_decl = if msaa {
        RC_DEPTH_MSAA_FS_DECL
    } else {
        RC_DEPTH_1X_FS_DECL
    };
    format!(
        "{RC_SHARED_WGSL}\n{RC_COMMON_UNIFORMS_WGSL}\n{depth_decl}\n{}",
        r#"
@group(0) @binding(0) var<uniform> u: RcCommonUniforms;
@group(0) @binding(2) var hdr_tex: texture_2d<f32>;
@group(0) @binding(3) var geom_pyr: texture_2d<f32>;
@group(0) @binding(4) var sh_r_tex: texture_2d<f32>;
@group(0) @binding(5) var sh_g_tex: texture_2d<f32>;
@group(0) @binding(6) var sh_b_tex: texture_2d<f32>;
@group(0) @binding(7) var lin_sampler: sampler;

fn clamp_full_px(px: vec2<i32>) -> vec2<i32> {
    let max_px = max(vec2<i32>(u.full_viewport.xy) - vec2<i32>(1), vec2<i32>(0));
    return clamp(px, vec2<i32>(0), max_px);
}

fn full_px_to_uv(px: vec2<i32>) -> vec2<f32> {
    return (vec2<f32>(px) + vec2<f32>(0.5)) * u.full_viewport.zw;
}

fn reconstruct_full_view_pos(uv: vec2<f32>, depth: f32) -> vec3<f32> {
    let vz = rc_view_z_from_depth(u.proj, depth);
    return rc_view_pos_from_uv_z(u.proj, uv, vz);
}

// Geomerics non-negative L1 Spherical Harmonics clamped-cosine diffuse irradiance reconstruction
// (Graham Hazel): strictly `>= 0.0`, exact on isotropic and directional delta fields.
fn eval_geomerics_l1(sh: vec4<f32>, normal: vec3<f32>) -> f32 {
    let r0 = max(sh.x, 0.0);
    if r0 <= 1e-6 {
        return 0.0;
    }
    let r1 = sh.yzw;
    let r1_len = length(r1);
    if r1_len <= 1e-6 {
        return r0;
    }
    let dir = r1 / r1_len;
    let ratio = clamp(r1_len / r0, 0.0, 1.0);
    let q = clamp(0.5 * (1.0 + dot(dir, normal)), 0.0, 1.0);
    let p = 1.0 + 2.0 * ratio;
    let a = (1.0 - ratio) / (1.0 + ratio);
    return r0 * (a + (1.0 - a) * (p + 1.0) * pow(q, p));
}

@fragment
fn fs_rc_composite(in: FsOut) -> @location(0) vec4<f32> {
    let px = clamp_full_px(vec2<i32>(in.position.xy));
    let hdr = max(textureLoad(hdr_tex, px, 0).rgb, vec3<f32>(0.0));
    let d_c = rc_fs_sample0_depth(px);
    if d_c >= 0.99999 {
        return vec4<f32>(hdr, 1.0);
    }

    let uv = full_px_to_uv(px);
    let p_full = reconstruct_full_view_pos(uv, d_c);
    let is_persp = u.proj[3][3] < 0.5;
    let view_dir = select(vec3<f32>(0.0, 0.0, 1.0), normalize(-p_full), is_persp);

    let px_l = clamp_full_px(px + vec2<i32>(-1, 0));
    let px_r = clamp_full_px(px + vec2<i32>( 1, 0));
    let px_u = clamp_full_px(px + vec2<i32>( 0, -1));
    let px_d = clamp_full_px(px + vec2<i32>( 0,  1));

    let d_l = rc_fs_sample0_depth(px_l);
    let d_r = rc_fs_sample0_depth(px_r);
    let d_u = rc_fs_sample0_depth(px_u);
    let d_d = rc_fs_sample0_depth(px_d);

    let use_r = abs(d_r - d_c) < abs(d_c - d_l);
    let use_u = abs(d_u - d_c) < abs(d_c - d_d);
    let valid_h = select(d_l < 0.99999, d_r < 0.99999, use_r);
    let valid_v = select(d_d < 0.99999, d_u < 0.99999, use_u);

    var n_full = view_dir;
    if valid_h && valid_v {
        let p_h = select(
            reconstruct_full_view_pos(full_px_to_uv(px_l), d_l),
            reconstruct_full_view_pos(full_px_to_uv(px_r), d_r),
            use_r,
        );
        let p_v = select(
            reconstruct_full_view_pos(full_px_to_uv(px_d), d_d),
            reconstruct_full_view_pos(full_px_to_uv(px_u), d_u),
            use_u,
        );
        let dp_dx = select(p_full - p_h, p_h - p_full, use_r);
        let dp_dy = select(p_full - p_v, p_v - p_full, use_u);
        let raw_n = cross(dp_dx, dp_dy);
        let n_len2 = dot(raw_n, raw_n);
        if n_len2 > 1e-14 {
            n_full = raw_n * inverseSqrt(n_len2);
            if dot(n_full, view_dir) < 0.0 {
                n_full = -n_full;
            }
        }
    }

    let probes = max(vec2<i32>(u.probe_grid.xy), vec2<i32>(1));
    let probes_f = vec2<f32>(probes);
    let fp_f = uv * probes_f - vec2<f32>(0.5);
    let base = vec2<i32>(floor(fp_f));
    let frac = clamp(fp_f - vec2<f32>(base), vec2<f32>(0.0), vec2<f32>(1.0));
    let g_dims = max(vec2<i32>(u.half_viewport.xy), vec2<i32>(1));
    let inv_plane_sigma = 1.0 / max(0.04 * abs(p_full.z), 0.03);
    let smooth_plane_tol = max(0.015 * abs(p_full.z), 0.012);

    var tap_pk: array<vec2<i32>, 4>;
    var tap_bilin: array<f32, 4>;
    var tap_w: array<f32, 4>;
    var tap_valid: array<bool, 4>;
    var tap_fb_ok: array<bool, 4>;
    var all_smooth = true;

    for (var oy: i32 = 0; oy < 2; oy = oy + 1) {
        let wy = select(1.0 - frac.y, frac.y, oy == 1);
        for (var ox: i32 = 0; ox < 2; ox = ox + 1) {
            let idx = oy * 2 + ox;
            let wx = select(1.0 - frac.x, frac.x, ox == 1);
            let w_bilin = wx * wy;
            let pk = clamp(base + vec2<i32>(ox, oy), vec2<i32>(0), probes - vec2<i32>(1));
            tap_pk[idx] = pk;
            tap_bilin[idx] = w_bilin;
            let pk_uv = (vec2<f32>(pk) + vec2<f32>(0.5)) / probes_f;
            let gpx = clamp(
                vec2<i32>(pk_uv * vec2<f32>(g_dims)),
                vec2<i32>(0),
                g_dims - vec2<i32>(1),
            );
            let gk = textureLoad(geom_pyr, gpx, 0);
            if gk.w < -1e-4 {
                tap_valid[idx] = true;
                let nk = normalize(gk.xyz);
                let nd = dot(n_full, nk);
                tap_fb_ok[idx] = nd > -0.10;
                if nd > 0.05 {
                    let pos_k = rc_view_pos_from_uv_z(u.proj, pk_uv, gk.w);
                    let plane_d = abs(dot(n_full, pos_k - p_full));
                    let nd2 = nd * nd;
                    tap_w[idx] = w_bilin * exp(-plane_d * inv_plane_sigma) * (nd2 * nd2);
                    if nd < 0.94 || plane_d > smooth_plane_tol {
                        all_smooth = false;
                    }
                } else {
                    tap_w[idx] = 0.0;
                    all_smooth = false;
                }
            } else {
                tap_valid[idx] = false;
                tap_fb_ok[idx] = false;
                tap_w[idx] = 0.0;
                all_smooth = false;
            }
        }
    }

    var sh_r = vec4<f32>(0.0);
    var sh_g = vec4<f32>(0.0);
    var sh_b = vec4<f32>(0.0);

    if all_smooth {
        sh_r = textureSampleLevel(sh_r_tex, lin_sampler, uv, 0.0);
        sh_g = textureSampleLevel(sh_g_tex, lin_sampler, uv, 0.0);
        sh_b = textureSampleLevel(sh_b_tex, lin_sampler, uv, 0.0);
    } else {
        var sum_w = 0.0;
        var fb_r = vec4<f32>(0.0);
        var fb_g = vec4<f32>(0.0);
        var fb_b = vec4<f32>(0.0);
        var fb_w = 0.0;

        for (var idx: i32 = 0; idx < 4; idx = idx + 1) {
            if tap_valid[idx] && (tap_w[idx] > 1e-6 || tap_fb_ok[idx]) {
                let pk = tap_pk[idx];
                let sr = textureLoad(sh_r_tex, pk, 0);
                let sg = textureLoad(sh_g_tex, pk, 0);
                let sb = textureLoad(sh_b_tex, pk, 0);
                if tap_w[idx] > 1e-6 {
                    sh_r += sr * tap_w[idx];
                    sh_g += sg * tap_w[idx];
                    sh_b += sb * tap_w[idx];
                    sum_w += tap_w[idx];
                }
                if tap_fb_ok[idx] {
                    fb_r += sr * tap_bilin[idx];
                    fb_g += sg * tap_bilin[idx];
                    fb_b += sb * tap_bilin[idx];
                    fb_w += tap_bilin[idx];
                }
            }
        }

        if sum_w > 1e-6 {
            let inv_w = 1.0 / sum_w;
            sh_r *= inv_w;
            sh_g *= inv_w;
            sh_b *= inv_w;
        } else if fb_w > 1e-6 {
            let inv_w = 1.0 / fb_w;
            sh_r = fb_r * inv_w;
            sh_g = fb_g * inv_w;
            sh_b = fb_b * inv_w;
        } else {
            return vec4<f32>(hdr, 1.0);
        }
    }

    let irradiance = vec3<f32>(
        eval_geomerics_l1(sh_r, n_full),
        eval_geomerics_l1(sh_g, n_full),
        eval_geomerics_l1(sh_b, n_full),
    );
    let bounce = rc_receiver_albedo(hdr) * irradiance * max(u.gi_params.x, 0.0);
    return vec4<f32>(hdr + bounce, 1.0);
}
"#
    )
}
