//! WGSL shaders for Visibility-Bitmask Screen-Space Indirect Lighting (VBGI — Therrien,
//! Lévesque, Gilet 2023, arXiv:2301.11376):
//!
//! 1. `VBGI_NORMALS_BODY_WGSL`: reconstructs unit view-space geometric normals from full-resolution
//!    minimum-depth-delta neighbors (evaluating only the two winning neighbors) and writes both
//!    `norm_tex` (`Rgba16Float`) and mip 0 of the `R32Float` linear view-Z pyramid in one MRT pass.
//! 2. `vbgi_mip1_gi_wgsl` & `VBGI_DEPTH_DOWN_BODY_WGSL`: fuses mip 1 of the `R32Float` linear
//!    view-Z pyramid, the half-AO-resolution firefly-clamped HDR GI radiance prefilter, and a
//!    compact `Rgba8Unorm` half-AO emitter-normal mip into one MRT pass, then downsamples mips
//!    `2..4` of `depth_pyr` so wide raymarch taps stay 100% cache-resident.
//! 3. `vbgi_raymarch_wgsl`: marches IGN-rotated screen-space slices against the 4-mip linear
//!    view-Z pyramid using 32-bit visibility bitmasks (`u32`) for thin-occluder-accurate ambient
//!    occlusion (`gi_thickness`), 4-octant popcount bent-normal directional alignment, and
//!    1-bounce colored diffuse GI weighted by newly unoccluded sectors.
//! 4. `vbgi_blur_wgsl`: 2-pass separable (`7 + 7`-tap) depth- and normal-aware cross-bilateral
//!    denoiser writing linear `Rgba16Float` `(gi.r, gi.g, gi.b, ao)`.

/// Packed unit view-space normal (`xyz = N`) + linear view-space depth (`w = view_z < 0`, `0.0` on sky).
pub(in crate::post) const VBGI_NORM_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// Compact half-AO-resolution emitter normal (`rgb = N * 0.5 + 0.5`, `a = 1.0` on geometry, `0.0` on sky).
pub(in crate::post) const VBGI_NORM_HALF_FORMAT: wgpu::TextureFormat =
    wgpu::TextureFormat::Rgba8Unorm;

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
    // [frame_index_f, reset_flag, blend_alpha, max_pyr_mip_f]
    temporal: vec4<f32>,
    // [1 / ao_w, 1 / ao_h, 1 / gi_w, 1 / gi_h]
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

/// Pass 1: reconstructs unit view-space geometric normals at `(ao_w, ao_h)` from full-resolution
/// minimum-depth-delta neighbors and writes exact `f32` linear `view_z` to mip 0 of `depth_pyr`.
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
    inv_dims: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: VbgiUniforms;

struct NormalsOut {
    @location(0) norm: vec4<f32>,
    @location(1) view_z: vec4<f32>,
};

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

@fragment
fn fs_vbgi_normals(in: FsOut) -> NormalsOut {
    let ao_px = vec2<i32>(in.position.xy);
    let ao_uv = (vec2<f32>(ao_px) + vec2<f32>(0.5)) * u.inv_dims.xy;
    let px = clamp_px(vec2<i32>(ao_uv * u.viewport.xy));
    let d_c = load_depth(px);
    var out: NormalsOut;
    if d_c >= 0.99999 {
        out.norm = vec4<f32>(0.0, 0.0, 1.0, 0.0);
        out.view_z = vec4<f32>(1.0, 0.0, 0.0, 1.0);
        return out;
    }

    let inv_p00 = 1.0 / u.proj[0].x;
    let inv_p11 = 1.0 / u.proj[1].y;
    let px_scale = vec2<f32>(2.0 * u.viewport.z * inv_p00, -2.0 * u.viewport.w * inv_p11);
    let px_bias = vec2<f32>((u.viewport.z - 1.0) * inv_p00, (1.0 - u.viewport.w) * inv_p11);
    let p2_xy = vec2<f32>(u.proj[2].x * inv_p00, u.proj[2].y * inv_p11);
    let p3_xy = vec2<f32>(u.proj[3].x * inv_p00, u.proj[3].y * inv_p11);
    let oblique = (abs(u.inv_proj[0].z) + abs(u.inv_proj[1].z) + abs(u.inv_proj[0].w) + abs(u.inv_proj[1].w)) > 1e-7;

    let p_c = reconstruct_view_pos_fast(px, d_c, oblique, px_scale, px_bias, p2_xy, p3_xy);
    let vz = min(p_c.z, -1e-3);
    out.view_z = vec4<f32>(vz, 0.0, 0.0, 1.0);

    let px_l = clamp_px(px + vec2<i32>(-1, 0));
    let px_r = clamp_px(px + vec2<i32>( 1, 0));
    let px_u = clamp_px(px + vec2<i32>( 0, -1));
    let px_d = clamp_px(px + vec2<i32>( 0,  1));

    let d_l = load_depth(px_l);
    let d_r = load_depth(px_r);
    let d_u = load_depth(px_u);
    let d_d = load_depth(px_d);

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
    if n_len2 <= 1e-14 {
        out.norm = vec4<f32>(0.0, 0.0, 1.0, vz);
        return out;
    }
    var n = raw_n * inverseSqrt(n_len2);
    let is_persp = u.proj[3][3] < 0.5;
    let view_dir = select(vec3<f32>(0.0, 0.0, 1.0), normalize(-p_c), is_persp);
    if dot(n, view_dir) < 0.0 {
        n = -n;
    }
    out.norm = vec4<f32>(n, vz);
    return out;
}
"#;

/// Exact `(0, 0)` sub-texel downsample for VBGI's `R32Float` linear view-Z pyramid: texel `mip_px`
/// at level `m` stores the exact `view_z` of mip-0 texel `mip_px << m`, so unprojecting at
/// `orig_ao_px = mip_px << m` reconstructs the exact 3D surface point with zero grazing-angle bias.
pub(in crate::post) const VBGI_DEPTH_DOWN_BODY_WGSL: &str = r#"
@group(0) @binding(0) var prev_mip_tex: texture_2d<f32>;

@fragment
fn fs_vbgi_depth_down(in: FsOut) -> @location(0) vec4<f32> {
    let mip_px = vec2<i32>(in.position.xy);
    let src_dims = max(vec2<i32>(textureDimensions(prev_mip_tex)), vec2<i32>(1));
    let src_px = clamp(mip_px * 2, vec2<i32>(0), src_dims - vec2<i32>(1));
    return vec4<f32>(textureLoad(prev_mip_tex, src_px, 0).r, 0.0, 0.0, 1.0);
}
"#;

/// Fused half-AO-resolution (`(ao_w >> 1, ao_h >> 1)`) MRT pass writing:
/// - `@location(0)`: `depth_pyr` mip 1 (`R32Float`, exact `(0, 0)` sub-texel linear `view_z`),
/// - `@location(1)`: `gi_rad_tex` (`Rgba16Float`, 4-tap bilinear firefly-clamped HDR radiance),
/// - `@location(2)`: `norm_half_tex` (`Rgba8Unorm`, compact emitter normal `N * 0.5 + 0.5`).
pub(in crate::post) fn vbgi_mip1_gi_wgsl() -> String {
    format!(
        "{VBGI_COMMON_WGSL}\n{}",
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

fn clamp_firefly(raw: vec3<f32>) -> vec3<f32> {
    let safe = max(raw, vec3<f32>(0.0));
    let luma = dot(safe, vec3<f32>(0.2126, 0.7152, 0.0722));
    return safe * (6.0 / max(luma, 6.0));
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
            out.norm_half = vec4<f32>(sn.xyz * 0.5 + vec3<f32>(0.5), 1.0);
        } else {
            out.norm_half = vec4<f32>(0.5, 0.5, 1.0, 0.0);
        }
        let off = u.inv_dims.zw * 0.25;
        let c0 = clamp_firefly(textureSampleLevel(hdr_tex, lin_sampler, in.uv + vec2<f32>(-off.x, -off.y), 0.0).rgb);
        let c1 = clamp_firefly(textureSampleLevel(hdr_tex, lin_sampler, in.uv + vec2<f32>( off.x, -off.y), 0.0).rgb);
        let c2 = clamp_firefly(textureSampleLevel(hdr_tex, lin_sampler, in.uv + vec2<f32>(-off.x,  off.y), 0.0).rgb);
        let c3 = clamp_firefly(textureSampleLevel(hdr_tex, lin_sampler, in.uv + vec2<f32>( off.x,  off.y), 0.0).rgb);
        out.gi_rad = vec4<f32>((c0 + c1 + c2 + c3) * 0.25, 1.0);
    } else {
        out.norm_half = vec4<f32>(0.5, 0.5, 1.0, 0.0);
        out.gi_rad = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    return out;
}
"#
    )
}

/// Pass 2: 32-bit visibility-bitmask SSGI + thin-occluder AO + bent normals reading the 4-mip
/// `R32Float` linear view-Z pyramid, compact half-AO emitter normals, and prefiltered GI radiance.
pub(in crate::post) fn vbgi_raymarch_wgsl() -> String {
    format!(
        "{VBGI_COMMON_WGSL}\n{}",
        r#"
@group(0) @binding(1) var depth_pyr_tex: texture_2d<f32>;
@group(0) @binding(2) var norm_tex: texture_2d<f32>;
@group(0) @binding(3) var gi_rad_tex: texture_2d<f32>;
@group(0) @binding(4) var lin_sampler: sampler;
@group(0) @binding(5) var norm_half_tex: texture_2d<f32>;

const PI: f32 = 3.14159265;
const N_SLICES: u32 = 3u;
const N_STEPS: u32 = 4u;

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
    let z_c = textureLoad(depth_pyr_tex, ao_px, 0).r;
    if z_c >= 0.0 {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }

    let inv_p00 = 1.0 / u.proj[0].x;
    let inv_p11 = 1.0 / u.proj[1].y;
    let p20 = u.proj[2].x;
    let p30 = u.proj[3].x;
    let p21 = u.proj[2].y;
    let p31 = u.proj[3].y;
    let p23 = u.proj[2].w;
    let p33 = u.proj[3].w;

    let c_uv = ao_px_to_uv(ao_px);
    let c_px = clamp_px(vec2<i32>(c_uv * u.viewport.xy));
    let c_full_uv = px_to_uv(c_px);
    let c_cw = z_c * p23 + p33;
    let p_c = vec3<f32>(
        ((c_full_uv.x * 2.0 - 1.0) * c_cw - z_c * p20 - p30) * inv_p00,
        ((1.0 - c_full_uv.y * 2.0) * c_cw - z_c * p21 - p31) * inv_p11,
        z_c,
    );
    let n_c = n_packed.xyz;
    let is_persp = p33 < 0.5;
    let view_dir = select(vec3<f32>(0.0, 0.0, 1.0), -p_c * inverseSqrt(max(dot(p_c, p_c), 1e-12)), is_persp);

    let r_ao = max(u.params.x, 0.01);
    let r_ao_fade = r_ao * 1.15;
    let inv_r_ao_fade = 1.0 / r_ao_fade;
    let r_gi = r_ao * 2.6;
    let r_gi2 = r_gi * r_gi;
    let bias = max(u.params.y, 0.0) + 5e-4 * abs(z_c);
    let ao_intensity = max(u.params.z, 0.0);
    let gi_enabled = u.params2.x > 1e-5;
    let thickness = max(u.params2.y, 0.005);
    let ao_dims_f = max(u.params2.zw, vec2<f32>(1.0));
    let ao_dims_i = max(vec2<i32>(ao_dims_f), vec2<i32>(1));
    let max_ao_i = ao_dims_i - vec2<i32>(1);
    let max_half_i = max((ao_dims_i >> vec2<u32>(1u)) - vec2<i32>(1), vec2<i32>(0));
    let max_pyr_mip = max(i32(u.temporal.w), 0);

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

    var occ_accum = 0.0;
    var weight_accum = 0.0;
    var gi_accum = vec3<f32>(0.0);
    var bent_accum = vec3<f32>(0.0);

    for (var slice: u32 = 0u; slice < N_SLICES; slice = slice + 1u) {
        let phi = (f32(slice) + ign_phi) * (PI / f32(N_SLICES));
        let omega = vec2<f32>(cos(phi), sin(phi));
        let dir_v = vec3<f32>(omega.x, omega.y, 0.0);
        let screen_dir = vec2<f32>(omega.x, -omega.y);

        let ortho_dir = dir_v - dot(dir_v, view_dir) * view_dir;
        let ortho_len2 = dot(ortho_dir, ortho_dir);
        if ortho_len2 <= 1e-8 {
            continue;
        }
        let t_slice = ortho_dir * inverseSqrt(ortho_len2);
        let slice_n = cross(t_slice, view_dir);
        let proj_n_vec = n_c - dot(n_c, slice_n) * slice_n;
        let proj_n_len2 = dot(proj_n_vec, proj_n_vec);
        if proj_n_len2 <= 1e-8 {
            continue;
        }
        let inv_proj_n_len = inverseSqrt(proj_n_len2);
        let proj_n_len = proj_n_len2 * inv_proj_n_len;
        let proj_n = proj_n_vec * inv_proj_n_len;
        let pn_t = dot(proj_n, t_slice);
        let vd_pn = dot(proj_n, view_dir);
        let pn_v = max(vd_pn, 0.0);
        let s_tangent = pn_v * t_slice - pn_t * view_dir;
        let thick_dx = dot(view_dir, s_tangent) * thickness;
        let thick_dy = vd_pn * thickness;

        var ao_bitmask: u32 = 0u;
        var gi_bitmask: u32 = 0u;

        for (var side: u32 = 0u; side < 2u; side = side + 1u) {
            let positive_side = side == 0u;
            let side_sign = select(-1.0, 1.0, positive_side);
            let step_dir_uv = screen_dir * side_sign;

            for (var step: u32 = 0u; step < N_STEPS; step = step + 1u) {
                let s_uv = c_uv + step_dir_uv * step_rad[step];
                if s_uv.x < 0.0 || s_uv.x > 1.0 || s_uv.y < 0.0 || s_uv.y > 1.0 {
                    break;
                }

                let d_ao = abs(s_uv - c_uv) * ao_dims_f;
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
                let s_px = clamp_px(vec2<i32>(ao_px_to_uv(orig_ao_px) * u.viewport.xy));
                if all(s_px == c_px) {
                    continue;
                }
                let z_s = textureLoad(depth_pyr_tex, s_mip_px, mip).r;
                if z_s >= 0.0 {
                    continue;
                }

                let s_full_uv = px_to_uv(s_px);
                let s_cw = z_s * p23 + p33;
                let p_s = vec3<f32>(
                    ((s_full_uv.x * 2.0 - 1.0) * s_cw - z_s * p20 - p30) * inv_p00,
                    ((1.0 - s_full_uv.y * 2.0) * s_cw - z_s * p21 - p31) * inv_p11,
                    z_s,
                );
                let v_f = p_s - p_c;
                let dist2 = dot(v_f, v_f);
                if dist2 <= 1e-8 || dist2 >= r_gi2 {
                    continue;
                }
                let inv_dist = inverseSqrt(dist2);
                let dist = dist2 * inv_dist;
                if dot(v_f, n_c) <= bias + dist * 0.015 {
                    continue;
                }

                let dx_f = dot(v_f, s_tangent);
                let dy_f = dot(v_f, proj_n);
                if dy_f <= 0.0 {
                    continue;
                }
                let dx_b = dx_f - thick_dx;
                let dy_b = dy_f - thick_dy;

                let u_f = hemisphere_u(dx_f, dy_f, positive_side);
                let u_b = hemisphere_u(dx_b, dy_b, positive_side);
                let u_min = min(u_f, u_b);
                let u_max = max(u_f, u_b);

                if dist < r_ao_fade {
                    let q = dist * inv_r_ao_fade;
                    let ao_w = clamp(1.0 - q * q, 0.0, 1.0);
                    let u_mid = 0.5 * (u_min + u_max);
                    let half_span = 0.5 * (u_max - u_min) * ao_w;
                    ao_bitmask |= u_sector_bitmask(u_mid - half_span, u_mid + half_span);
                }

                if gi_enabled {
                    let gi_mask = u_sector_bitmask(u_min, u_max);
                    let new_bits = gi_mask & (~gi_bitmask);
                    if new_bits != 0u {
                        var n_s: vec3<f32>;
                        var valid_emitter: bool;
                        if max_pyr_mip > 0 {
                            let half_px = min(orig_ao_px >> vec2<u32>(1u), max_half_i);
                            let sn_h = textureLoad(norm_half_tex, half_px, 0);
                            n_s = sn_h.xyz * 2.0 - vec3<f32>(1.0);
                            valid_emitter = sn_h.a > 0.5;
                        } else {
                            let sn = textureLoad(norm_tex, orig_ao_px, 0);
                            n_s = sn.xyz;
                            valid_emitter = sn.w < -1e-4;
                        }
                        if valid_emitter {
                            let emitter_facing = smoothstep(-0.05, 0.25, -dot(n_s, v_f) * inv_dist);
                            if emitter_facing > 1e-4 {
                                let safe_hdr = textureSampleLevel(gi_rad_tex, lin_sampler, s_full_uv, 0.0).rgb;
                                let dist_fade = 1.0 - smoothstep(r_gi * 0.60, r_gi, dist);
                                let sector_w = (f32(countOneBits(new_bits)) * (1.0 / 32.0))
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

        let slice_occ = f32(countOneBits(ao_bitmask)) * (1.0 / 32.0);
        occ_accum += slice_occ * proj_n_len;
        weight_accum += proj_n_len;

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
pub(in crate::post) fn vbgi_blur_wgsl() -> String {
    format!(
        "{VBGI_COMMON_WGSL}\n{}",
        r#"
@group(0) @binding(1) var norm_tex: texture_2d<f32>;
@group(0) @binding(2) var src_tex: texture_2d<f32>;

const SPATIAL_1: f32 = 0.882497;
const SPATIAL_2: f32 = 0.606531;
const SPATIAL_3: f32 = 0.324652;
const LOG2_E: f32 = 1.442695;

fn gi_karis_weight(rgb: vec3<f32>) -> f32 {
    let luma = dot(max(rgb, vec3<f32>(0.0)), vec3<f32>(0.2126, 0.7152, 0.0722));
    return 1.0 / (1.0 + luma * 3.5);
}

fn accum_blur_tap(
    tap_ao_px: vec2<i32>,
    n_c: vec3<f32>,
    z_c: f32,
    neg_inv_sigma_log2: f32,
    spatial_w: f32,
    sum_gi: ptr<function, vec3<f32>>,
    sum_w_gi: ptr<function, f32>,
    sum_ao: ptr<function, f32>,
    sum_w_ao: ptr<function, f32>,
) {
    let tap_norm_packed = textureLoad(norm_tex, tap_ao_px, 0);
    if tap_norm_packed.w < -1e-4 {
        let n_dot = clamp(dot(tap_norm_packed.xyz, n_c), 0.0, 1.0);
        let n2 = n_dot * n_dot;
        let w_norm = n2 * n2;
        let w_depth = exp2(abs(tap_norm_packed.w - z_c) * neg_inv_sigma_log2);
        let w = spatial_w * w_depth * w_norm;
        let tap_val = textureLoad(src_tex, tap_ao_px, 0);
        let w_gi = w * gi_karis_weight(tap_val.rgb);
        *sum_gi = *sum_gi + tap_val.rgb * w_gi;
        *sum_w_gi = *sum_w_gi + w_gi;
        *sum_ao = *sum_ao + tap_val.a * w;
        *sum_w_ao = *sum_w_ao + w;
    }
}

fn blur_vbgi_1d(in_pos: vec2<f32>, step_dir: vec2<i32>) -> vec4<f32> {
    let ao_px = clamp_ao_px(vec2<i32>(in_pos));
    let c_norm_packed = textureLoad(norm_tex, ao_px, 0);
    if c_norm_packed.w >= -1e-4 {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }

    let n_c = c_norm_packed.xyz;
    let z_c = c_norm_packed.w;
    let neg_inv_sigma_log2 = -LOG2_E / max(max(u.params.x * 0.14, 0.025), 0.025 * abs(z_c));

    let c_val = textureLoad(src_tex, ao_px, 0);
    let c_w_gi = gi_karis_weight(c_val.rgb);
    var sum_gi = c_val.rgb * c_w_gi;
    var sum_w_gi = c_w_gi;
    var sum_ao = c_val.a;
    var sum_w_ao = 1.0;

    accum_blur_tap(clamp_ao_px(ao_px - step_dir), n_c, z_c, neg_inv_sigma_log2, SPATIAL_1, &sum_gi, &sum_w_gi, &sum_ao, &sum_w_ao);
    accum_blur_tap(clamp_ao_px(ao_px + step_dir), n_c, z_c, neg_inv_sigma_log2, SPATIAL_1, &sum_gi, &sum_w_gi, &sum_ao, &sum_w_ao);
    accum_blur_tap(clamp_ao_px(ao_px - step_dir * 2), n_c, z_c, neg_inv_sigma_log2, SPATIAL_2, &sum_gi, &sum_w_gi, &sum_ao, &sum_w_ao);
    accum_blur_tap(clamp_ao_px(ao_px + step_dir * 2), n_c, z_c, neg_inv_sigma_log2, SPATIAL_2, &sum_gi, &sum_w_gi, &sum_ao, &sum_w_ao);
    accum_blur_tap(clamp_ao_px(ao_px - step_dir * 3), n_c, z_c, neg_inv_sigma_log2, SPATIAL_3, &sum_gi, &sum_w_gi, &sum_ao, &sum_w_ao);
    accum_blur_tap(clamp_ao_px(ao_px + step_dir * 3), n_c, z_c, neg_inv_sigma_log2, SPATIAL_3, &sum_gi, &sum_w_gi, &sum_ao, &sum_w_ao);

    return vec4<f32>(sum_gi / max(sum_w_gi, 1e-5), sum_ao / sum_w_ao);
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

/// Pass 5 (opt-in temporal): motion-reprojected temporal accumulation reading mip 0 of the
/// `R32Float` linear view-Z pyramid (zero `4×` MSAA depth fetches) with depth + normal
/// disocclusion rejection and 3×3 neighborhood clamping.
pub(in crate::post) fn vbgi_temporal_wgsl() -> String {
    format!(
        "{VBGI_COMMON_WGSL}\n{}",
        r#"
@group(0) @binding(1) var depth_pyr_tex: texture_2d<f32>;
@group(0) @binding(2) var norm_tex: texture_2d<f32>;
@group(0) @binding(3) var cur_gi_tex: texture_2d<f32>;
@group(0) @binding(4) var hist_gi_tex: texture_2d<f32>;
@group(0) @binding(5) var hist_meta_tex: texture_2d<f32>;
@group(0) @binding(6) var lin_sampler: sampler;

@fragment
fn fs_vbgi_temporal(in: FsOut) -> @location(0) vec4<f32> {
    let ao_px = clamp_ao_px(vec2<i32>(in.position.xy));
    let n_packed = textureLoad(norm_tex, ao_px, 0);
    if n_packed.w >= -1e-4 {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    let cur_val = textureLoad(cur_gi_tex, ao_px, 0);
    if u.temporal.y > 0.5 {
        return cur_val;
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
    let n_prev_exp = (u.cur_to_prev_view * vec4<f32>(n_c, 0.0)).xyz;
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
    let n_dot = dot(prev_meta.xyz, n_prev_exp);
    if rel_dz > 0.06 || n_dot < 0.85 {
        return cur_val;
    }

    var min_v = cur_val;
    var max_v = cur_val;
    for (var oy: i32 = -1; oy <= 1; oy = oy + 1) {
        for (var ox: i32 = -1; ox <= 1; ox = ox + 1) {
            if ox != 0 || oy != 0 {
                let n_px = clamp_ao_px(ao_px + vec2<i32>(ox, oy));
                let s = textureLoad(cur_gi_tex, n_px, 0);
                min_v = min(min_v, s);
                max_v = max(max_v, s);
            }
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
