//! WGSL shaders for Visibility-Bitmask Screen-Space Indirect Lighting (VBGI — Therrien,
//! Lévesque, Gilet 2023, arXiv:2301.11376):
//!
//! 1. `VBGI_NORMALS_BODY_WGSL`: reconstructs view-space geometric normals from full-resolution
//!    minimum-depth-delta neighbors so silhouettes never straddle depth discontinuities.
//! 2. `VBGI_RAYMARCH_BODY_WGSL`: marches IGN-rotated screen-space slices using 32-bit visibility
//!    bitmasks (`u32`) for both thin-occluder-accurate ambient occlusion (`gi_thickness`),
//!    4-octant popcount bent-normal directional alignment, and 1-bounce colored diffuse GI
//!    weighted by newly unoccluded sectors (`countOneBits(gi_mask & ~gi_bitmask)`).
//! 3. `VBGI_BLUR_BODY_WGSL`: 2-pass separable (`7 + 7`-tap) depth- and normal-aware cross-bilateral
//!    denoiser writing linear `Rgba16Float` `(gi.r, gi.g, gi.b, ao)`.
//! 4. `VBGI_COMPOSITE_WGSL`: shared diffuse receiver albedo estimator and depth/normal-aware `2×2`
//!    bilateral upsampler consumed by both `COMPOSITE_WGSL` and `OcclusionStage`.

/// Packed view-space normal (`xyz = N`) + linear view-space depth (`w = view_z < 0`, `0.0` on sky).
pub(in crate::post) const VBGI_NORM_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// Linear HDR indirect diffuse radiance (`rgb`) + visibility ambient occlusion (`a` in `0..=1`).
pub(in crate::post) const VBGI_GI_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

const VBGI_COMMON_WGSL: &str = r#"
struct VbgiUniforms {
    proj: mat4x4<f32>,
    inv_proj: mat4x4<f32>,
    prev_proj: mat4x4<f32>,
    cur_to_prev_view: mat4x4<f32>,
    // [hdr_w, hdr_h, 1 / hdr_w, 1 / hdr_h]
    viewport: vec4<f32>,
    // [radius, bias, ao_intensity, res_divisor]
    params: vec4<f32>,
    // [gi_intensity, gi_thickness, ao_w, ao_h]
    params2: vec4<f32>,
    // [frame_index_f, reset_flag, blend_alpha, 0.0]
    temporal: vec4<f32>,
    // [prev_inv_proj[2].z, prev_inv_proj[3].z, prev_inv_proj[2].w, prev_inv_proj[3].w]
    prev_depth_proj: vec4<f32>,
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
    let ao_dims = max(u.params2.zw, vec2<f32>(1.0));
    return (vec2<f32>(ao_px) + vec2<f32>(0.5)) / ao_dims;
}

fn reconstruct_view_pos(uv: vec2<f32>, depth: f32) -> vec3<f32> {
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0);
    let v = u.inv_proj * ndc;
    return v.xyz / max(v.w, 1e-6);
}

fn reconstruct_view_z(uv: vec2<f32>, depth: f32) -> f32 {
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0);
    let vz = dot(vec4<f32>(u.inv_proj[0].z, u.inv_proj[1].z, u.inv_proj[2].z, u.inv_proj[3].z), ndc);
    let vw = dot(vec4<f32>(u.inv_proj[0].w, u.inv_proj[1].w, u.inv_proj[2].w, u.inv_proj[3].w), ndc);
    return vz / max(vw, 1e-6);
}
"#;

/// Pass 1: reconstructs view-space geometric normals at `(ao_w, ao_h)` from full-resolution
/// minimum-depth-delta neighbors.
pub(in crate::post) const VBGI_NORMALS_BODY_WGSL: &str = r#"
struct VbgiUniforms {
    proj: mat4x4<f32>,
    inv_proj: mat4x4<f32>,
    prev_proj: mat4x4<f32>,
    cur_to_prev_view: mat4x4<f32>,
    viewport: vec4<f32>,
    params: vec4<f32>,
    params2: vec4<f32>,
    temporal: vec4<f32>,
    prev_depth_proj: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: VbgiUniforms;

fn clamp_px(px: vec2<i32>) -> vec2<i32> {
    let max_px = max(vec2<i32>(u.viewport.xy) - vec2<i32>(1), vec2<i32>(0));
    return clamp(px, vec2<i32>(0), max_px);
}

fn px_to_uv(px: vec2<i32>) -> vec2<f32> {
    return (vec2<f32>(px) + vec2<f32>(0.5)) * u.viewport.zw;
}

fn reconstruct_view_pos(uv: vec2<f32>, depth: f32) -> vec3<f32> {
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0);
    let v = u.inv_proj * ndc;
    return v.xyz / max(v.w, 1e-6);
}

@fragment
fn fs_vbgi_normals(in: FsOut) -> @location(0) vec4<f32> {
    let ao_px = vec2<i32>(in.position.xy);
    let ao_dims = max(u.params2.zw, vec2<f32>(1.0));
    let ao_uv = (vec2<f32>(ao_px) + vec2<f32>(0.5)) / ao_dims;
    let px = clamp_px(vec2<i32>(ao_uv * u.viewport.xy));
    let d_c = load_depth(px);
    if d_c >= 0.99999 {
        return vec4<f32>(0.0, 0.0, 1.0, 0.0);
    }

    let p_c = reconstruct_view_pos(px_to_uv(px), d_c);
    let px_l = clamp_px(px + vec2<i32>(-1, 0));
    let px_r = clamp_px(px + vec2<i32>( 1, 0));
    let px_u = clamp_px(px + vec2<i32>( 0, -1));
    let px_d = clamp_px(px + vec2<i32>( 0,  1));

    let d_l = load_depth(px_l);
    let d_r = load_depth(px_r);
    let d_u = load_depth(px_u);
    let d_d = load_depth(px_d);

    let p_l = reconstruct_view_pos(px_to_uv(px_l), d_l);
    let p_r = reconstruct_view_pos(px_to_uv(px_r), d_r);
    let p_u = reconstruct_view_pos(px_to_uv(px_u), d_u);
    let p_d = reconstruct_view_pos(px_to_uv(px_d), d_d);

    let dp_dx = select(p_c - p_l, p_r - p_c, abs(d_r - d_c) < abs(d_c - d_l));
    let dp_dy = select(p_c - p_d, p_u - p_c, abs(d_u - d_c) < abs(d_c - d_d));
    let raw_n = cross(dp_dx, dp_dy);
    let n_len2 = dot(raw_n, raw_n);
    if n_len2 <= 1e-14 {
        return vec4<f32>(0.0, 0.0, 1.0, min(p_c.z, -1e-3));
    }
    var n = raw_n * inverseSqrt(n_len2);
    let is_persp = u.proj[3][3] < 0.5;
    let view_dir = select(vec3<f32>(0.0, 0.0, 1.0), normalize(-p_c), is_persp);
    if dot(n, view_dir) < 0.0 {
        n = -n;
    }
    return vec4<f32>(n, min(p_c.z, -1e-3));
}
"#;

/// Pass 2: 32-bit visibility-bitmask SSGI + thin-occluder AO + bent normals.
pub(in crate::post) fn vbgi_raymarch_wgsl() -> String {
    format!(
        "{VBGI_COMMON_WGSL}\n{}",
        r#"
@group(0) @binding(2) var norm_tex: texture_2d<f32>;
@group(0) @binding(3) var hdr_tex: texture_2d<f32>;
@group(0) @binding(4) var lin_sampler: sampler;

const PI: f32 = 3.14159265;
const N_SLICES: u32 = 3u;
const N_STEPS: u32 = 4u;

// Maps `(dx, dy)` in the slice tangent hemisphere `(S_tangent, proj_n)` to cosine-weighted
// bitmask coordinate `u = 0.5 * (1 - cos(theta))` in `[0.0, 1.0]`.
// Because `du = 0.5 * sin(theta) d_theta`, every bit in `0..32` spans equal Lambertian
// projected solid angle and requires zero `acos` transcendentals.
fn hemisphere_u(dx: f32, dy: f32, positive_side: bool) -> f32 {
    if dy <= 0.0 {
        return select(1.0, 0.0, positive_side);
    }
    let len2 = dx * dx + dy * dy;
    if len2 <= 1e-12 {
        return 0.5;
    }
    let cos_theta = clamp(dx * inverseSqrt(len2), -1.0, 1.0);
    return clamp(0.5 * (1.0 - cos_theta), 0.0, 1.0);
}

// Converts `[u_min, u_max]` in `[0.0, 1.0]` into a 32-bit sector bitmask without shift-by-32 UB.
fn u_sector_bitmask(u_min: f32, u_max: f32) -> u32 {
    let b_start = u32(clamp(floor(u_min * 32.0 + 0.5), 0.0, 32.0));
    let b_end = u32(clamp(floor(u_max * 32.0 + 0.5), 0.0, 32.0));
    if b_end <= b_start {
        return 0u;
    }
    let count = b_end - b_start;
    if count >= 32u {
        return 0xffffffffu;
    }
    return ((1u << count) - 1u) << b_start;
}

@fragment
fn fs_vbgi_raymarch(in: FsOut) -> @location(0) vec4<f32> {
    let ao_px = clamp_ao_px(vec2<i32>(in.position.xy));
    let n_packed = textureLoad(norm_tex, ao_px, 0);
    if n_packed.w >= -1e-4 {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }

    let c_uv = ao_px_to_uv(ao_px);
    let c_px = clamp_px(vec2<i32>(c_uv * u.viewport.xy));
    let d_c = load_depth(c_px);
    if d_c >= 0.99999 {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }

    let p_c = reconstruct_view_pos(px_to_uv(c_px), d_c);
    let n_c = normalize(n_packed.xyz);
    let is_persp = u.proj[3][3] < 0.5;
    let view_dir = select(vec3<f32>(0.0, 0.0, 1.0), normalize(-p_c), is_persp);

    let r_ao = max(u.params.x, 0.01);
    let r_ao_fade = r_ao * 1.15;
    let r_gi = r_ao * 2.6;
    let bias = max(u.params.y, 0.0);
    let ao_intensity = max(u.params.z, 0.0);
    let gi_enabled = u.params2.x > 1e-5;
    let thickness = max(u.params2.y, 0.005);

    // Project `r_gi` into screen UV radius at `p_c.z`, preserving circular view-space aspect.
    let z_dist = select(1.0, max(-p_c.z, 1e-3), is_persp);
    let raw_uv_rad = vec2<f32>(
        r_gi * abs(u.proj[0][0]),
        r_gi * abs(u.proj[1][1]),
    ) / (2.0 * z_dist);
    let max_comp = max(raw_uv_rad.x, raw_uv_rad.y);
    let uv_scale = min(1.0, 0.30 / max(max_comp, 1e-5));
    let uv_rad_gi = raw_uv_rad * uv_scale;
    let min_step_uv = u.viewport.zw * 1.25;

    // Decorrelated deterministic per-pixel IGN azimuth + R2 radial step jitter
    // (rotated per frame when temporal accumulation is active).
    let frame_f = u.temporal.x;
    let px_f = vec2<f32>(ao_px);
    let px_t = px_f + vec2<f32>(5.588238 * frame_f);
    let ign_phi = fract(52.9829189 * fract(0.06711056 * px_t.x + 0.00583715 * px_t.y));
    let ign_step = fract(0.754877666 * px_f.x + 0.569840291 * px_f.y + 0.618033989 * frame_f);

    var occ_accum = 0.0;
    var weight_accum = 0.0;
    var gi_accum = vec3<f32>(0.0);
    var bent_accum = vec3<f32>(0.0);

    for (var slice: u32 = 0u; slice < N_SLICES; slice = slice + 1u) {
        let phi = (f32(slice) + ign_phi) * (PI / f32(N_SLICES));
        let omega = vec2<f32>(cos(phi), sin(phi));
        let dir_v = vec3<f32>(omega.x, omega.y, 0.0);
        let screen_dir = vec2<f32>(omega.x, -omega.y);

        // Orthonormal slice basis `(t_slice, view_dir)` and projected surface normal `proj_n`.
        let ortho_dir = dir_v - dot(dir_v, view_dir) * view_dir;
        let ortho_len2 = dot(ortho_dir, ortho_dir);
        if ortho_len2 <= 1e-8 {
            continue;
        }
        let t_slice = ortho_dir * inverseSqrt(ortho_len2);
        let slice_n = cross(t_slice, view_dir);
        let proj_n_vec = n_c - dot(n_c, slice_n) * slice_n;
        let proj_n_len = length(proj_n_vec);
        if proj_n_len <= 1e-4 {
            continue;
        }
        let proj_n = proj_n_vec / proj_n_len;
        let pn_t = dot(proj_n, t_slice);
        let pn_v = max(dot(proj_n, view_dir), 0.0);
        // Unit tangent in the slice plane perpendicular to `proj_n`, pointing toward `+t_slice`.
        let s_tangent = pn_v * t_slice - pn_t * view_dir;

        var ao_bitmask: u32 = 0u;
        var gi_bitmask: u32 = 0u;

        for (var side: u32 = 0u; side < 2u; side = side + 1u) {
            let positive_side = side == 0u;
            let side_sign = select(-1.0, 1.0, positive_side);
            let step_dir_uv = screen_dir * side_sign;

            for (var step: u32 = 0u; step < N_STEPS; step = step + 1u) {
                let t_norm = (f32(step) + 0.25 + 0.75 * ign_step) / f32(N_STEPS);
                let frac = t_norm * t_norm;
                let step_uv = step_dir_uv * max(uv_rad_gi * frac, min_step_uv * f32(step + 1u));
                let s_uv = c_uv + step_uv;
                if s_uv.x < 0.0 || s_uv.x > 1.0 || s_uv.y < 0.0 || s_uv.y > 1.0 {
                    break;
                }

                let s_px = clamp_px(vec2<i32>(s_uv * u.viewport.xy));
                if all(s_px == c_px) {
                    continue;
                }
                let s_depth = load_depth(s_px);
                if s_depth >= 0.99999 {
                    continue;
                }

                let p_s = reconstruct_view_pos(px_to_uv(s_px), s_depth);
                let v_f = p_s - p_c;
                let dist2 = dot(v_f, v_f);
                if dist2 <= 1e-8 {
                    continue;
                }
                let dist = sqrt(dist2);
                if dist >= r_gi || dot(v_f, n_c) <= bias + dist * 0.015 {
                    continue;
                }

                // Front and thickness-extruded back horizon coordinates in `(s_tangent, proj_n)`.
                let dx_f = dot(v_f, s_tangent);
                let dy_f = dot(v_f, proj_n);
                if dy_f <= 0.0 {
                    continue;
                }
                let v_b = v_f - view_dir * thickness;
                let dx_b = dot(v_b, s_tangent);
                let dy_b = dot(v_b, proj_n);

                let u_f = hemisphere_u(dx_f, dy_f, positive_side);
                let u_b = hemisphere_u(dx_b, dy_b, positive_side);
                let u_min = min(u_f, u_b);
                let u_max = max(u_f, u_b);

                // 1) Thin-geometry-accurate AO bitmask within `r_ao_fade`.
                if dist < r_ao_fade {
                    let q = dist / r_ao_fade;
                    let ao_w = clamp(1.0 - q * q, 0.0, 1.0);
                    let u_mid = 0.5 * (u_min + u_max);
                    let half_span = 0.5 * (u_max - u_min) * ao_w;
                    ao_bitmask |= u_sector_bitmask(u_mid - half_span, u_mid + half_span);
                }

                // 2) 1-bounce colored diffuse GI from newly unoccluded visibility sectors.
                let gi_mask = u_sector_bitmask(u_min, u_max);
                let new_bits = gi_mask & (~gi_bitmask);
                if gi_enabled && new_bits != 0u {
                    let s_ao_px = clamp_ao_px(vec2<i32>(s_uv * u.params2.zw));
                    let sn_packed = textureLoad(norm_tex, s_ao_px, 0);
                    if sn_packed.w < -1e-4 {
                        let n_s = normalize(sn_packed.xyz);
                        let emitter_facing = smoothstep(-0.05, 0.25, dot(n_s, -v_f / dist));
                        if emitter_facing > 1e-4 {
                            let raw_hdr = max(
                                textureSampleLevel(hdr_tex, lin_sampler, px_to_uv(s_px), 0.0).rgb,
                                vec3<f32>(0.0),
                            );
                            let s_luma = dot(raw_hdr, vec3<f32>(0.2126, 0.7152, 0.0722));
                            let safe_hdr = raw_hdr * (6.0 / max(s_luma, 6.0));
                            let dist_fade = 1.0 - smoothstep(r_gi * 0.60, r_gi, dist);
                            let sector_w = (f32(countOneBits(new_bits)) / 32.0)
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

        let slice_occ = f32(countOneBits(ao_bitmask)) / 32.0;
        occ_accum += slice_occ * proj_n_len;
        weight_accum += proj_n_len;

        // O(1) 4-octant popcount bent normal over unoccluded sectors `~ao_bitmask`.
        let open_mask = ~ao_bitmask;
        let q0 = f32(countOneBits(open_mask & 0x000000ffu));
        let q1 = f32(countOneBits(open_mask & 0x0000ff00u));
        let q2 = f32(countOneBits(open_mask & 0x00ff0000u));
        let q3 = f32(countOneBits(open_mask & 0xff000000u));
        let bent_s = (0.75 * (q0 - q3) + 0.25 * (q1 - q2)) * (1.0 / 32.0);
        let bent_n = (0.62 * (q0 + q3) + 0.96 * (q1 + q2)) * (1.0 / 32.0);
        bent_accum += (s_tangent * bent_s + proj_n * bent_n) * proj_n_len;
    }

    let inv_w = 1.0 / max(weight_accum, 1e-4);
    let mean_occ = clamp(occ_accum * inv_w, 0.0, 1.0);
    let bent_normal = normalize(bent_accum + n_c * 1e-3);
    let bent_align = mix(1.0, clamp(dot(bent_normal, n_c), 0.35, 1.0), 0.25);
    let raw_vis = clamp(1.0 - mean_occ * ao_intensity, 0.0, 1.0);
    let ao = select(1.0, clamp(raw_vis * bent_align, 0.0, 1.0), ao_intensity > 0.0);
    let gi = max(gi_accum * inv_w, vec3<f32>(0.0));
    return vec4<f32>(gi, ao);
}
"#
    )
}

/// Pass 3 & 4: separable `7 + 7`-tap depth- and normal-aware cross-bilateral denoiser.
/// Reads view-space normal and linear view-space depth directly from `norm_tex` (`Rgba16Float`),
/// avoiding full-resolution MSAA depth fetches.
pub(in crate::post) fn vbgi_blur_wgsl() -> String {
    format!(
        "{VBGI_COMMON_WGSL}\n{}",
        r#"
@group(0) @binding(1) var norm_tex: texture_2d<f32>;
@group(0) @binding(2) var src_tex: texture_2d<f32>;

const SPATIAL_1D: array<f32, 4> = array<f32, 4>(1.0, 0.800737, 0.411112, 0.135335);

fn blur_vbgi_1d(in_pos: vec2<f32>, step_dir: vec2<i32>) -> vec4<f32> {
    let ao_px = clamp_ao_px(vec2<i32>(in_pos));
    let c_norm_packed = textureLoad(norm_tex, ao_px, 0);
    if c_norm_packed.w >= -1e-4 {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }

    let n_c = normalize(c_norm_packed.xyz);
    let z_c = c_norm_packed.w;
    let inv_depth_sigma = 1.0 / max(u.params.x * 0.14, 0.025);

    var sum_val = vec4<f32>(0.0);
    var sum_w = 0.0;
    for (var delta: i32 = -3; delta <= 3; delta = delta + 1) {
        let tap_ao_px = clamp_ao_px(ao_px + step_dir * delta);
        let tap_norm_packed = textureLoad(norm_tex, tap_ao_px, 0);
        if tap_norm_packed.w < -1e-4 {
            let tap_n = normalize(tap_norm_packed.xyz);
            let n_dot = clamp(dot(tap_n, n_c), 0.0, 1.0);
            let n2 = n_dot * n_dot;
            let n4 = n2 * n2;
            let w_norm = n4 * n4;
            let w_depth = exp(-abs(tap_norm_packed.w - z_c) * inv_depth_sigma);
            let w = SPATIAL_1D[abs(delta)] * w_depth * w_norm;
            if w > 1e-6 {
                sum_val += textureLoad(src_tex, tap_ao_px, 0) * w;
                sum_w += w;
            }
        }
    }

    if sum_w <= 1e-5 {
        return textureLoad(src_tex, ao_px, 0);
    }
    return sum_val / sum_w;
}

@fragment
fn fs_vbgi_blur_h(in: FsOut) -> @location(0) vec4<f32> {
    return blur_vbgi_1d(in.position.xy, vec2<i32>(1, 0));
}

@fragment
fn fs_vbgi_blur_v(in: FsOut) -> @location(0) vec4<f32> {
    return blur_vbgi_1d(in.position.xy, vec2<i32>(0, 1));
}
"#
    )
}

/// Pass 5 (opt-in temporal): motion-reprojected temporal accumulation with depth + normal
/// disocclusion rejection and 3×3 neighborhood clamping.
pub(in crate::post) fn vbgi_temporal_wgsl() -> String {
    format!(
        "{VBGI_COMMON_WGSL}\n{}",
        r#"
@group(0) @binding(2) var norm_tex: texture_2d<f32>;
@group(0) @binding(3) var cur_gi_tex: texture_2d<f32>;
@group(0) @binding(4) var hist_gi_tex: texture_2d<f32>;
@group(0) @binding(5) var hist_meta_tex: texture_2d<f32>;
@group(0) @binding(6) var lin_sampler: sampler;

@fragment
fn fs_vbgi_temporal(in: FsOut) -> @location(0) vec4<f32> {
    let ao_px = clamp_ao_px(vec2<i32>(in.position.xy));
    let cur_val = textureLoad(cur_gi_tex, ao_px, 0);
    let n_packed = textureLoad(norm_tex, ao_px, 0);
    if n_packed.w >= -1e-4 {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }

    if u.temporal.y > 0.5 {
        return cur_val;
    }

    let c_uv = ao_px_to_uv(ao_px);
    let c_px = clamp_px(vec2<i32>(c_uv * u.viewport.xy));
    let d_c = load_depth(c_px);
    if d_c >= 0.99999 {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }

    let p_c = reconstruct_view_pos(px_to_uv(c_px), d_c);
    let n_c = normalize(n_packed.xyz);

    let p_prev = (u.cur_to_prev_view * vec4<f32>(p_c, 1.0)).xyz;
    let n_prev_exp = normalize((u.cur_to_prev_view * vec4<f32>(n_c, 0.0)).xyz);
    let prev_clip = u.prev_proj * vec4<f32>(p_prev, 1.0);
    if prev_clip.w <= 1e-5 {
        return cur_val;
    }
    let prev_ndc = prev_clip.xy / prev_clip.w;
    let prev_uv = vec2<f32>(prev_ndc.x * 0.5 + 0.5, 0.5 - prev_ndc.y * 0.5);
    if prev_uv.x < 0.0 || prev_uv.x > 1.0 || prev_uv.y < 0.0 || prev_uv.y > 1.0 {
        return cur_val;
    }

    let prev_ao_px = clamp_ao_px(vec2<i32>(prev_uv * u.params2.zw));
    let prev_meta = textureLoad(hist_meta_tex, prev_ao_px, 0);
    if prev_meta.w >= -1e-4 {
        return cur_val;
    }
    let rel_dz = abs(prev_meta.w - p_prev.z) / max(abs(p_prev.z), 0.1);
    let prev_n_len2 = dot(prev_meta.xyz, prev_meta.xyz);
    let prev_n = select(vec3<f32>(0.0, 0.0, 1.0), prev_meta.xyz * inverseSqrt(prev_n_len2), prev_n_len2 > 1e-8);
    let n_dot = dot(prev_n, n_prev_exp);
    if rel_dz > 0.06 || n_dot < 0.85 {
        return cur_val;
    }

    // 3x3 neighborhood clamping prevents ghosting from moving objects or dynamic lights.
    var min_v = cur_val;
    var max_v = cur_val;
    for (var oy: i32 = -1; oy <= 1; oy = oy + 1) {
        for (var ox: i32 = -1; ox <= 1; ox = ox + 1) {
            let n_px = clamp_ao_px(ao_px + vec2<i32>(ox, oy));
            let s = textureLoad(cur_gi_tex, n_px, 0);
            min_v = min(min_v, s);
            max_v = max(max_v, s);
        }
    }
    let pad = vec4<f32>(0.02, 0.02, 0.02, 0.025);
    let lo = max(min_v - pad, vec4<f32>(0.0));
    let hi = vec4<f32>(max_v.rgb + pad.rgb, min(max_v.a + pad.a, 1.0));
    let hist_val = textureSampleLevel(hist_gi_tex, lin_sampler, prev_uv, 0.0);
    let clamped_hist = clamp(hist_val, lo, hi);
    let alpha = clamp(u.temporal.z, 0.05, 1.0);
    return mix(clamped_hist, cur_val, alpha);
}
"#
    )
}

/// Shared diffuse receiver albedo estimator consumed by `COMPOSITE_WGSL` and `OcclusionStage`
/// when folding VBGI's 1-bounce indirect diffuse radiance into linear HDR scene color.
pub(in crate::post) const VBGI_RECEIVER_WGSL: &str = r#"
fn vbgi_receiver_albedo(hdr: vec3<f32>) -> vec3<f32> {
    let safe = max(hdr, vec3<f32>(0.0));
    let lum = dot(safe, vec3<f32>(0.2126, 0.7152, 0.0722));
    let neutral = vec3<f32>(0.70);
    let tinted = clamp(safe * (0.70 / max(lum, 1e-4)), vec3<f32>(0.10), vec3<f32>(0.90));
    return mix(neutral, tinted, clamp(lum * 6.0, 0.0, 1.0));
}
"#;
