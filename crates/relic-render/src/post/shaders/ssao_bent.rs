//! Compact octahedral view-space bent-normal SSAO trace (`f32` and `enable f16;`), separable
//! depth-bilateral bent-normal blur, temporal bent-normal reprojection, and Jiménez 2016
//! Ground-Truth Specular Occlusion (GTSO) + bent-normal IBL steering WGSL shaders.

/// Compact raw view-space bent-normal attachment format (`Rg8Unorm`, `2` bytes/texel).
pub(in crate::post) const BENT_RAW_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rg8Unorm;
/// Filtered AO + bent-normal attachment format (`r` = AO, `gb` = octahedral bent normal, `a` = mask).
pub(in crate::post) const AO_BENT_BLUR_FORMAT: wgpu::TextureFormat =
    wgpu::TextureFormat::Rgba8Unorm;

macro_rules! ao_bent_codec_wgsl {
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
fn oct_encode_unorm(v: vec3<f32>) -> vec2<f32> {
    let l1 = max(abs(v.x) + abs(v.y) + abs(v.z), 1e-6);
    var p = v.xy / l1;
    if v.z < 0.0 {
        p = (vec2<f32>(1.0) - abs(p.yx)) * vec2<f32>(select(-1.0, 1.0, p.x >= 0.0), select(-1.0, 1.0, p.y >= 0.0));
    }
    return clamp(p * 0.5 + vec2<f32>(0.5), vec2<f32>(0.0), vec2<f32>(1.0));
}
fn oct_decode_unorm(u_oct: vec2<f32>) -> vec3<f32> {
    let e = clamp(u_oct, vec2<f32>(0.0), vec2<f32>(1.0)) * 2.0 - vec2<f32>(1.0);
    var v = vec3<f32>(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
    if v.z < 0.0 {
        let ox = v.x;
        let oy = v.y;
        v.x = (1.0 - abs(oy)) * select(-1.0, 1.0, ox >= 0.0);
        v.y = (1.0 - abs(ox)) * select(-1.0, 1.0, oy >= 0.0);
    }
    let len2 = dot(v, v);
    return select(v * inverseSqrt(max(len2, 1e-12)), vec3<f32>(0.0, 0.0, 1.0), len2 <= 1e-12);
}
"#
    };
}

/// MRT SSAO + octahedral view-space bent-normal trace (`f32`).
pub(in crate::post) const SSAO_BENT_BODY_WGSL: &str = concat!(
    ao_bent_codec_wgsl!(),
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

struct SsaoBentOut {
    @location(0) ao_depth: vec4<f32>,
    @location(1) bent_oct: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: SsaoUniforms;
@group(0) @binding(2) var depth_pyr_tex: texture_2d<f32>;

const KERNEL_NEAR: vec3<f32> = vec3<f32>(0.044, 0.000, 0.125);

const KERNEL_PYR: array<vec3<f32>, 9> = array<vec3<f32>, 9>(
    vec3<f32>(-0.063,  0.058, 0.145),
    vec3<f32>( 0.012, -0.132, 0.172),
    vec3<f32>( 0.112,  0.147, 0.200),
    vec3<f32>(-0.231, -0.041, 0.232),
    vec3<f32>( 0.244, -0.156, 0.268),
    vec3<f32>(-0.096,  0.357, 0.312),
    vec3<f32>(-0.211, -0.403, 0.365),
    vec3<f32>( 0.516,  0.188, 0.435),
    vec3<f32>(-0.425, -0.525, 0.535),
);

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

fn reconstruct_view_z_uv(uv: vec2<f32>, depth: f32) -> f32 {
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0);
    let vz = dot(vec4<f32>(u.inv_proj[0].z, u.inv_proj[1].z, u.inv_proj[2].z, u.inv_proj[3].z), ndc);
    let vw = dot(vec4<f32>(u.inv_proj[0].w, u.inv_proj[1].w, u.inv_proj[2].w, u.inv_proj[3].w), ndc);
    return vz / max(vw, 1e-6);
}

@fragment
fn fs_ssao_bent(in: FsOut) -> SsaoBentOut {
    let ao_px = vec2<i32>(in.position.xy);
    let ao_dims_i = max(vec2<i32>(u.ao_dims.xy), vec2<i32>(1));
    let inv_ao_dims = vec2<f32>(1.0) / vec2<f32>(ao_dims_i);
    let ao_uv = (vec2<f32>(ao_px) + vec2<f32>(0.5)) * inv_ao_dims;
    let px = clamp_px(vec2<i32>(ao_uv * u.viewport.xy));
    let d_c = load_depth(px);
    var out: SsaoBentOut;
    if d_c >= 0.99999 {
        out.ao_depth = ao_with_depth(1.0, d_c);
        out.bent_oct = vec4<f32>(0.5, 0.5, 0.0, 1.0);
        return out;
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

    let use_r = abs(d_r - d_c) < abs(d_c - d_l);
    let use_u = abs(d_u - d_c) < abs(d_c - d_d);
    let p_x = reconstruct_view_pos(px_to_uv(select(px_l, px_r, use_r)), select(d_l, d_r, use_r));
    let p_y = reconstruct_view_pos(px_to_uv(select(px_d, px_u, use_u)), select(d_d, d_u, use_u));
    let dp_dx = select(p_c - p_x, p_x - p_c, use_r);
    let dp_dy = select(p_c - p_y, p_y - p_c, use_u);

    let raw_n = cross(dp_dx, dp_dy);
    let n_len2 = dot(raw_n, raw_n);
    if n_len2 <= 1e-12 {
        out.ao_depth = ao_with_depth(1.0, d_c);
        out.bent_oct = vec4<f32>(0.5, 0.5, 0.0, 1.0);
        return out;
    }
    var n = raw_n * inverseSqrt(n_len2);
    let is_persp = u.proj[3].w < 0.5;
    let view_dir = select(
        vec3<f32>(0.0, 0.0, 1.0),
        -p_c * inverseSqrt(max(dot(p_c, p_c), 1e-12)),
        is_persp,
    );
    if dot(n, view_dir) < 0.0 {
        n = -n;
    }

    let frame_f = u.temporal.x;
    let px_t = vec2<f32>(ao_px) + vec2<f32>(5.588238 * frame_f);
    let ign = fract(52.9829189 * fract(0.06711056 * px_t.x + 0.00583715 * px_t.y));
    let angle = ign * 6.2831853;
    let ca = cos(angle);
    let sa = sin(angle);

    let ref_up = select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(0.0, 1.0, 0.0), abs(n.z) > 0.9);
    let t0 = normalize(cross(ref_up, n));
    let b0 = cross(n, t0);

    let radius = max(u.params.x, 0.01);
    let bias = max(u.params.y, 0.0);
    let ndotv_trace = clamp(dot(n, view_dir), 0.0, 1.0);
    let om_nv_trace = 1.0 - ndotv_trace;
    // Grazing surfaces suffer quantized depth-derivative and pyramid-mip stair-stepping;
    // scale self-occlusion bias smoothly with `(1 - NdotV)^2` while leaving front-facing crevices untouched.
    let grazing_bias = om_nv_trace * om_nv_trace * (0.045 * radius + 0.006 * abs(p_c.z));
    let eff_bias = bias + 5e-4 * abs(p_c.z) + grazing_bias;
    let intensity = max(u.params.z, 0.0);
    let t_r = (t0 * ca + b0 * sa) * radius;
    let b_r = (-t0 * sa + b0 * ca) * radius;
    let n_r = n * radius;
    let max_pyr_mip = max(i32(u.temporal.w), 0);
    let pyr0_dims = max(vec2<i32>(textureDimensions(depth_pyr_tex, 0)), vec2<i32>(1));
    let max_ao_i = ao_dims_i - vec2<i32>(1);

    let p00 = u.proj[0].x;
    let inv_p00 = 1.0 / p00;
    let p20 = u.proj[2].x;
    let p30 = u.proj[3].x;
    let p11 = u.proj[1].y;
    let inv_p11 = 1.0 / p11;
    let p21 = u.proj[2].y;
    let p31 = u.proj[3].y;
    let p23 = u.proj[2].w;
    let p33 = u.proj[3].w;

    var occlusion = 0.0;
    var occ_dir = vec3<f32>(0.0);

    {
        let s_pos0 = p_c + t_r * KERNEL_NEAR.x + b_r * KERNEL_NEAR.y + n_r * KERNEL_NEAR.z;
        let cw0 = s_pos0.z * p23 + p33;
        if cw0 > 1e-5 {
            let iw0 = 1.0 / cw0;
            let s_uv0 = vec2<f32>(
                (s_pos0.x * p00 + s_pos0.z * p20 + p30) * iw0 * 0.5 + 0.5,
                0.5 - (s_pos0.y * p11 + s_pos0.z * p21 + p31) * iw0 * 0.5,
            );
            if s_uv0.x >= 0.0 && s_uv0.x <= 1.0 && s_uv0.y >= 0.0 && s_uv0.y <= 1.0 {
                let s_px0 = clamp_px(vec2<i32>(s_uv0 * u.viewport.xy));
                if !all(s_px0 == px) {
                    let s_d0 = load_depth(s_px0);
                    if s_d0 < 0.99999 {
                        let s_uv0_exact = px_to_uv(s_px0);
                        let az0 = reconstruct_view_z_uv(s_uv0_exact, s_d0);
                        let cw_s0 = az0 * p23 + p33;
                        let p_s0 = vec3<f32>(
                            ((s_uv0_exact.x * 2.0 - 1.0) * cw_s0 - az0 * p20 - p30) * inv_p00,
                            ((1.0 - s_uv0_exact.y * 2.0) * cw_s0 - az0 * p21 - p31) * inv_p11,
                            az0,
                        );
                        let v0 = p_s0 - p_c;
                        if dot(v0, n) >= KERNEL_NEAR.z * radius + eff_bias {
                            let inv_len0 = inverseSqrt(max(dot(v0, v0), 1e-12));
                            let r0 = clamp(radius * inv_len0, 0.0, 1.0);
                            let w0 = r0 * r0 * (3.0 - 2.0 * r0);
                            occlusion += w0;
                            occ_dir += (v0 * inv_len0) * w0;
                        }
                    }
                }
            }
        }
    }

    for (var i: u32 = 0u; i < 9u; i = i + 1u) {
        let k = KERNEL_PYR[i];
        let sample_pos = p_c + t_r * k.x + b_r * k.y + n_r * k.z;
        let clip_w = sample_pos.z * p23 + p33;
        if clip_w > 1e-5 {
            let inv_w = 1.0 / clip_w;
            let s_uv = vec2<f32>(
                (sample_pos.x * p00 + sample_pos.z * p20 + p30) * inv_w * 0.5 + 0.5,
                0.5 - (sample_pos.y * p11 + sample_pos.z * p21 + p31) * inv_w * 0.5,
            );
            if s_uv.x >= 0.0 && s_uv.x <= 1.0 && s_uv.y >= 0.0 && s_uv.y <= 1.0 {
                let d_uv = abs(s_uv - ao_uv) * u.ao_dims.xy;
                let dist_ao_px = max(d_uv.x, d_uv.y);
                var s_px: vec2<i32>;
                var actual_z = 0.0;
                if i < 3u || dist_ao_px < 10.0 {
                    // Sample full-resolution depth directly for near-field taps to avoid the 4x-coarser
                    // pyramid quantization grid causing moire on grazing walls and un-occluded moats at seams.
                    s_px = clamp_px(vec2<i32>(s_uv * u.viewport.xy));
                    if !all(s_px == px) {
                        let s_d = load_depth(s_px);
                        if s_d < 0.99999 {
                            actual_z = reconstruct_view_z_uv(px_to_uv(s_px), s_d);
                        }
                    }
                } else {
                    let raw_mip = select(
                        select(0, 1, dist_ao_px >= 18.0),
                        select(2, 3, dist_ao_px >= 78.0),
                        dist_ao_px >= 38.0,
                    );
                    let mip = min(raw_mip, max_pyr_mip);
                    let shift = vec2<u32>(u32(mip));
                    let mip_dims = max(pyr0_dims >> shift, vec2<i32>(1));
                    let step_ao = f32(2u << u32(mip));
                    let s_mip_px = clamp(
                        vec2<i32>(floor((s_uv * u.ao_dims.xy - vec2<f32>(0.5)) / step_ao + vec2<f32>(0.5))),
                        vec2<i32>(0),
                        mip_dims - vec2<i32>(1),
                    );
                    let orig_ao_px = min((s_mip_px << shift) * 2, max_ao_i);
                    s_px = clamp_px(vec2<i32>(((vec2<f32>(orig_ao_px) + vec2<f32>(0.5)) * inv_ao_dims) * u.viewport.xy));
                    if !all(s_px == px) {
                        actual_z = textureLoad(depth_pyr_tex, s_mip_px, mip).r;
                    }
                }
                if actual_z < 0.0 {
                    let s_uv_exact = px_to_uv(s_px);
                    let cw_s = actual_z * p23 + p33;
                    let p_s = vec3<f32>(
                        ((s_uv_exact.x * 2.0 - 1.0) * cw_s - actual_z * p20 - p30) * inv_p00,
                        ((1.0 - s_uv_exact.y * 2.0) * cw_s - actual_z * p21 - p31) * inv_p11,
                        actual_z,
                    );
                    let v = p_s - p_c;
                    if dot(v, n) >= k.z * radius + eff_bias {
                        let inv_len = inverseSqrt(max(dot(v, v), 1e-12));
                        let ratio = clamp(radius * inv_len, 0.0, 1.0);
                        let w = ratio * ratio * (3.0 - 2.0 * ratio);
                        occlusion += w;
                        occ_dir += (v * inv_len) * w;
                    }
                }
            }
        }
    }

    let ao = clamp(1.0 - (occlusion * 0.1) * intensity, 0.0, 1.0);
    let occ_tangent = occ_dir - n * dot(occ_dir, n);
    let bent_raw = n - occ_tangent * (0.25 * min(intensity, 2.0));
    let floor_push = max(0.05 - dot(bent_raw, n), 0.0);
    let bent_n = normalize(bent_raw + n * floor_push);
    let oct = oct_encode_unorm(bent_n);

    out.ao_depth = ao_with_depth(ao, d_c);
    out.bent_oct = vec4<f32>(oct.x, oct.y, 0.0, 1.0);
    return out;
}
"#
);

/// Separable `5 + 5`-tap depth-bilateral blur filtering both scalar AO and 3D view-space bent
/// normals into `Rgba8Unorm` `(ao, oct_bent.x, oct_bent.y, 1.0)`.
pub(in crate::post) const SSAO_BENT_BLUR_BODY_WGSL: &str = concat!(
    ao_bent_codec_wgsl!(),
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
@group(0) @binding(3) var bent_raw_tex: texture_2d<f32>;

const SPATIAL_1D: array<f32, 3> = array<f32, 3>(1.0, 0.67032, 0.20190);

fn clamp_px(px: vec2<i32>) -> vec2<i32> {
    let max_px = max(vec2<i32>(u.viewport.xy) - vec2<i32>(1), vec2<i32>(0));
    return clamp(px, vec2<i32>(0), max_px);
}

fn view_z_blur(ao_px: vec2<i32>, inv_ao_dims: vec2<f32>, depth: f32, oblique: bool) -> f32 {
    if !oblique {
        return (depth * u.inv_proj[2].z + u.inv_proj[3].z) / max(depth * u.inv_proj[2].w + u.inv_proj[3].w, 1e-6);
    }
    let ao_uv = (vec2<f32>(ao_px) + vec2<f32>(0.5)) * inv_ao_dims;
    let px = clamp_px(vec2<i32>(ao_uv * u.viewport.xy));
    let uv = (vec2<f32>(px) + vec2<f32>(0.5)) * u.viewport.zw;
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0);
    let vz = dot(vec4<f32>(u.inv_proj[0].z, u.inv_proj[1].z, u.inv_proj[2].z, u.inv_proj[3].z), ndc);
    let vw = dot(vec4<f32>(u.inv_proj[0].w, u.inv_proj[1].w, u.inv_proj[2].w, u.inv_proj[3].w), ndc);
    return vz / max(vw, 1e-6);
}

fn has_oblique_proj() -> bool {
    return (abs(u.inv_proj[0].z) + abs(u.inv_proj[1].z) + abs(u.inv_proj[0].w) + abs(u.inv_proj[1].w)) > 1e-7;
}

@fragment
fn fs_ssao_blur_h_bent(in: FsOut) -> @location(0) vec4<f32> {
    let ao_dims = max(vec2<i32>(u.ao_dims.xy), vec2<i32>(1));
    let max_ao_px = ao_dims - vec2<i32>(1);
    let ao_px = clamp(vec2<i32>(in.position.xy), vec2<i32>(0), max_ao_px);

    let c_packed = textureLoad(ao_depth_tex, ao_px, 0);
    let d_c = unpack_depth(c_packed);
    if d_c >= 0.99999 {
        return vec4<f32>(1.0, 0.5, 0.5, 0.0);
    }

    let inv_ao_dims = vec2<f32>(1.0) / vec2<f32>(ao_dims);
    let oblique = has_oblique_proj();
    let z_c = view_z_blur(ao_px, inv_ao_dims, d_c, oblique);
    let base_depth_sigma = max(u.params.x * 0.15, 0.025);
    let inv_depth_sigma = 1.0 / max(base_depth_sigma, 0.025 * abs(z_c));

    // Estimate local horizontal depth slope from the closer of left/right neighbors so steeply
    // grazing flat walls stay fully blurred (no un-blurred IGN diagonal hatching) while depth
    // discontinuities at silhouettes remain sharp.
    let l_px = vec2<i32>(max(ao_px.x - 1, 0), ao_px.y);
    let r_px = vec2<i32>(min(ao_px.x + 1, max_ao_px.x), ao_px.y);
    let d_l = unpack_depth(textureLoad(ao_depth_tex, l_px, 0));
    let d_r = unpack_depth(textureLoad(ao_depth_tex, r_px, 0));
    let dz_l = select(1e6, z_c - view_z_blur(l_px, inv_ao_dims, d_l, oblique), d_l < 0.99999);
    let dz_r = select(1e6, view_z_blur(r_px, inv_ao_dims, d_r, oblique) - z_c, d_r < 0.99999);
    let raw_slope = select(dz_l, dz_r, abs(dz_r) < abs(dz_l));
    let max_slope = max(0.35 * abs(z_c), 0.25);
    let slope_x = select(0.0, clamp(raw_slope, -max_slope, max_slope), abs(raw_slope) < 1e5);

    var sum_ao = c_packed.r;
    var sum_bent = oct_decode_unorm(textureLoad(bent_raw_tex, ao_px, 0).rg);
    var sum_w = 1.0;

    for (var delta: i32 = -2; delta <= 2; delta = delta + 1) {
        if delta != 0 {
            let tap_px = vec2<i32>(clamp(ao_px.x + delta, 0, max_ao_px.x), ao_px.y);
            let tap_packed = textureLoad(ao_depth_tex, tap_px, 0);
            let tap_d = unpack_depth(tap_packed);
            if tap_d < 0.99999 {
                let tap_z = view_z_blur(tap_px, inv_ao_dims, tap_d, oblique);
                let plane_dz = abs(tap_z - (z_c + f32(delta) * slope_x));
                let w = SPATIAL_1D[abs(delta)] * exp(-plane_dz * inv_depth_sigma);
                sum_ao += tap_packed.r * w;
                sum_bent += oct_decode_unorm(textureLoad(bent_raw_tex, tap_px, 0).rg) * w;
                sum_w += w;
            }
        }
    }

    let b_len2 = dot(sum_bent, sum_bent);
    let unit_b = select(vec3<f32>(0.0, 0.0, 1.0), sum_bent * inverseSqrt(b_len2), b_len2 > 1e-12);
    let oct = oct_encode_unorm(unit_b);
    return vec4<f32>(sum_ao / sum_w, oct.x, oct.y, 1.0);
}

@fragment
fn fs_ssao_blur_v_bent(in: FsOut) -> @location(0) vec4<f32> {
    let ao_dims = max(vec2<i32>(u.ao_dims.xy), vec2<i32>(1));
    let max_ao_px = ao_dims - vec2<i32>(1);
    let ao_px = clamp(vec2<i32>(in.position.xy), vec2<i32>(0), max_ao_px);

    let c_packed = textureLoad(ao_depth_tex, ao_px, 0);
    let d_c = unpack_depth(c_packed);
    if d_c >= 0.99999 {
        return vec4<f32>(1.0, 0.5, 0.5, 0.0);
    }

    let inv_ao_dims = vec2<f32>(1.0) / vec2<f32>(ao_dims);
    let oblique = has_oblique_proj();
    let z_c = view_z_blur(ao_px, inv_ao_dims, d_c, oblique);
    let base_depth_sigma = max(u.params.x * 0.15, 0.025);
    let inv_depth_sigma = 1.0 / max(base_depth_sigma, 0.025 * abs(z_c));

    // Estimate local vertical depth slope so grazing floors and ramps stay smoothly blurred.
    let u_px = vec2<i32>(ao_px.x, max(ao_px.y - 1, 0));
    let d_px = vec2<i32>(ao_px.x, min(ao_px.y + 1, max_ao_px.y));
    let d_u = unpack_depth(textureLoad(ao_depth_tex, u_px, 0));
    let d_d = unpack_depth(textureLoad(ao_depth_tex, d_px, 0));
    let dz_u = select(1e6, z_c - view_z_blur(u_px, inv_ao_dims, d_u, oblique), d_u < 0.99999);
    let dz_d = select(1e6, view_z_blur(d_px, inv_ao_dims, d_d, oblique) - z_c, d_d < 0.99999);
    let raw_slope = select(dz_u, dz_d, abs(dz_d) < abs(dz_u));
    let max_slope = max(0.35 * abs(z_c), 0.25);
    let slope_y = select(0.0, clamp(raw_slope, -max_slope, max_slope), abs(raw_slope) < 1e5);

    let c_src = textureLoad(ao_src_tex, ao_px, 0);
    var sum_ao = c_src.r;
    var sum_bent = oct_decode_unorm(c_src.gb);
    var sum_w = 1.0;

    for (var delta: i32 = -2; delta <= 2; delta = delta + 1) {
        if delta != 0 {
            let tap_px = vec2<i32>(ao_px.x, clamp(ao_px.y + delta, 0, max_ao_px.y));
            let tap_packed = textureLoad(ao_depth_tex, tap_px, 0);
            let tap_d = unpack_depth(tap_packed);
            if tap_d < 0.99999 {
                let tap_z = view_z_blur(tap_px, inv_ao_dims, tap_d, oblique);
                let plane_dz = abs(tap_z - (z_c + f32(delta) * slope_y));
                let w = SPATIAL_1D[abs(delta)] * exp(-plane_dz * inv_depth_sigma);
                let tap_src = textureLoad(ao_src_tex, tap_px, 0);
                sum_ao += tap_src.r * w;
                sum_bent += oct_decode_unorm(tap_src.gb) * w;
                sum_w += w;
            }
        }
    }

    let b_len2 = dot(sum_bent, sum_bent);
    let unit_b = select(vec3<f32>(0.0, 0.0, 1.0), sum_bent * inverseSqrt(b_len2), b_len2 > 1e-12);
    let oct = oct_encode_unorm(unit_b);
    return vec4<f32>(sum_ao / sum_w, oct.x, oct.y, 1.0);
}
"#
);

/// Temporal reprojection + 3×3 neighborhood clamping for packed `(ao, oct_bent.x, oct_bent.y, 1.0)`,
/// rotating history view-space bent normals into the current camera frame via
/// `transpose(mat3(u.cur_to_prev_view))`.
pub(in crate::post) const SSAO_BENT_TEMPORAL_BODY_WGSL: &str = concat!(
    ao_bent_codec_wgsl!(),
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
fn fs_ssao_temporal_bent(in: FsOut) -> @location(0) vec4<f32> {
    let ao_dims_i = max(vec2<i32>(textureDimensions(cur_ao_tex)), vec2<i32>(1));
    let max_ao = ao_dims_i - vec2<i32>(1);
    let ao_px = clamp(vec2<i32>(in.position.xy), vec2<i32>(0), max_ao);
    let cur_sample = textureLoad(cur_ao_tex, ao_px, 0);
    let cur_ao = cur_sample.r;
    let d_c = unpack_depth(textureLoad(ao_depth_tex, ao_px, 0));

    if d_c >= 0.99999 || u.temporal.y > 0.5 {
        return cur_sample;
    }

    let c_uv = (vec2<f32>(ao_px) + vec2<f32>(0.5)) * u.ao_dims.zw;
    let p_c = reconstruct_view_pos(c_uv, d_c);
    let p_prev = (u.cur_to_prev_view * vec4<f32>(p_c, 1.0)).xyz;
    let prev_clip = u.prev_proj * vec4<f32>(p_prev, 1.0);
    if prev_clip.w <= 1e-5 {
        return cur_sample;
    }
    let prev_ndc = prev_clip.xy / prev_clip.w;
    let prev_uv = vec2<f32>(prev_ndc.x * 0.5 + 0.5, 0.5 - prev_ndc.y * 0.5);
    if prev_uv.x < 0.0 || prev_uv.x > 1.0 || prev_uv.y < 0.0 || prev_uv.y > 1.0 {
        return cur_sample;
    }

    let prev_px = clamp(vec2<i32>(prev_uv * vec2<f32>(ao_dims_i)), vec2<i32>(0), max_ao);
    let prev_d = unpack_depth(textureLoad(hist_depth_tex, prev_px, 0));
    if prev_d >= 0.99999 {
        return cur_sample;
    }
    let prev_z = prev_view_z(prev_d);
    let rel_dz = abs(prev_z - p_prev.z) / max(abs(p_prev.z), 0.1);
    if rel_dz > 0.06 {
        return cur_sample;
    }

    var min_ao = cur_ao;
    var max_ao_v = cur_ao;
    var min_b = oct_decode_unorm(cur_sample.gb);
    var max_b = min_b;
    let cur_b = min_b;
    for (var oy: i32 = -1; oy <= 1; oy = oy + 1) {
        for (var ox: i32 = -1; ox <= 1; ox = ox + 1) {
            let n_px = clamp(ao_px + vec2<i32>(ox, oy), vec2<i32>(0), max_ao);
            let n_s = textureLoad(cur_ao_tex, n_px, 0);
            min_ao = min(min_ao, n_s.r);
            max_ao_v = max(max_ao_v, n_s.r);
            let nb = oct_decode_unorm(n_s.gb);
            min_b = min(min_b, nb);
            max_b = max(max_b, nb);
        }
    }

    let hist_s = textureSampleLevel(hist_ao_tex, lin_sampler, prev_uv, 0.0);
    let clamped_ao = clamp(hist_s.r, max(min_ao - 0.025, 0.0), min(max_ao_v + 0.025, 1.0));
    let prev_b = oct_decode_unorm(hist_s.gb);
    // Rotate previous view-space bent normal back into current view space (`R_prev_to_cur = R_cur_to_prev^T`).
    let prev_to_cur = transpose(mat3x3<f32>(
        u.cur_to_prev_view[0].xyz,
        u.cur_to_prev_view[1].xyz,
        u.cur_to_prev_view[2].xyz,
    ));
    let hist_b_cur = clamp(prev_to_cur * prev_b, min_b - vec3<f32>(0.08), max_b + vec3<f32>(0.08));
    let alpha = clamp(u.temporal.z, 0.05, 1.0);
    let out_ao = mix(clamped_ao, cur_ao, alpha);
    let out_b = normalize(mix(hist_b_cur, cur_b, alpha));
    let oct = oct_encode_unorm(out_b);
    return vec4<f32>(out_ao, oct.x, oct.y, 1.0);
}
"#
);

/// Jiménez et al. 2016 ("Practical Realtime Strategies for Accurate Indirect Occlusion")
/// Ground-Truth Specular Occlusion (`gtso_specular_occlusion`), spherical-cap bent-normal
/// reflection cone visibility, and cubemap/hemisphere bent-normal IBL steering shared by
/// [`crate::post::contact_wgsl`].
pub(in crate::post) const GTSO_BENT_IBL_WGSL: &str = r#"
fn oct_decode_bent(u_oct: vec2<f32>) -> vec3<f32> {
    let e = clamp(u_oct, vec2<f32>(0.0), vec2<f32>(1.0)) * 2.0 - vec2<f32>(1.0);
    var v = vec3<f32>(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
    if v.z < 0.0 {
        let ox = v.x;
        let oy = v.y;
        v.x = (1.0 - abs(oy)) * select(-1.0, 1.0, ox >= 0.0);
        v.y = (1.0 - abs(ox)) * select(-1.0, 1.0, oy >= 0.0);
    }
    let len2 = dot(v, v);
    if len2 <= 1e-12 {
        return vec3<f32>(0.0, 0.0, 1.0);
    }
    return v * inverseSqrt(len2);
}

fn rotate_ibl_y_occ(v: vec3<f32>, cos_yaw: f32, sin_yaw: f32) -> vec3<f32> {
    return vec3<f32>(
        v.x * cos_yaw + v.z * sin_yaw,
        v.y,
        -v.x * sin_yaw + v.z * cos_yaw,
    );
}

// Jiménez / Lagarde Ground-Truth Specular Occlusion (`GTSO`):
// `saturate(pow(NdotV + ao, exp2(-16 * roughness - 1)) - 1 + ao)`.
// Exact boundary behavior: `ao == 1 -> 1.0` for every `NdotV` and `roughness`;
// `ao == 0 -> 0.0`; grazing crevices (`NdotV -> 0`, low roughness) attenuate far more strongly
// than diffuse `ao`, suppressing Fresnel-boosted glowing glossy crevices.
fn specular_occlusion(ndotv: f32, ao: f32, roughness: f32) -> f32 {
    let nv = clamp(ndotv, 0.0, 1.0);
    let v = clamp(ao, 0.0, 1.0);
    let r = clamp(roughness, 0.04, 1.0);
    let exponent = exp2(-16.0 * r - 1.0);
    return clamp(pow(max(nv + v, 1e-5), exponent) - 1.0 + v, 0.0, 1.0);
}

// Smooth directional reflection-vs-bent-normal cone visibility.
// Avoids `sqrt(1 - ao)` (whose derivative diverges as `ao -> 1`, amplifying tiny `±0.05` SSAO
// noise on grazing open surfaces into 0..1 zebra bands) while still extinguishing reflections
// pointing into occluding walls inside real crevices (`ao < 0.7`).
fn bent_cone_specular_occlusion(refl: vec3<f32>, bent_n: vec3<f32>, ao: f32, roughness: f32) -> f32 {
    let occ = clamp(1.0 - ao, 0.0, 1.0);
    let cos_v = min(occ * 1.45, 0.92);
    let lobe_soft = max(roughness * roughness, 0.06) + 0.18;
    let cos_rb = dot(refl, bent_n);
    let cone = smoothstep(cos_v - lobe_soft, cos_v, cos_rb);
    return mix(1.0, cone, smoothstep(0.10, 0.32, occ));
}

fn reconstruct_view_normal_occ(px: vec2<i32>, d_c: f32) -> vec3<f32> {
    let uv_c = px_to_uv(px);
    let ndc_c = vec4<f32>(uv_c.x * 2.0 - 1.0, 1.0 - uv_c.y * 2.0, d_c, 1.0);
    let vc = u.inv_proj * ndc_c;
    let p_c = vc.xyz / max(vc.w, 1e-6);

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

    let uv_x = px_to_uv(select(px_l, px_r, use_r));
    let dx = select(d_l, d_r, use_r);
    let vx = u.inv_proj * vec4<f32>(uv_x.x * 2.0 - 1.0, 1.0 - uv_x.y * 2.0, dx, 1.0);
    let p_x = vx.xyz / max(vx.w, 1e-6);

    let uv_y = px_to_uv(select(px_d, px_u, use_u));
    let dy = select(d_d, d_u, use_u);
    let vy = u.inv_proj * vec4<f32>(uv_y.x * 2.0 - 1.0, 1.0 - uv_y.y * 2.0, dy, 1.0);
    let p_y = vy.xyz / max(vy.w, 1e-6);

    let dp_dx = select(p_c - p_x, p_x - p_c, use_r);
    let dp_dy = select(p_c - p_y, p_y - p_c, use_u);
    let raw_n = cross(dp_dx, dp_dy);
    let n_len2 = dot(raw_n, raw_n);
    if n_len2 <= 1e-14 {
        return vec3<f32>(0.0, 0.0, 1.0);
    }
    var n = raw_n * inverseSqrt(n_len2);
    let is_persp = u.proj[3][3] < 0.5;
    let v_dir = select(vec3<f32>(0.0, 0.0, 1.0), -p_c * inverseSqrt(max(dot(p_c, p_c), 1e-12)), is_persp);
    if dot(n, v_dir) < 0.0 {
        n = -n;
    }
    return n;
}

fn bilateral_upsample_ao_bent_occ(uv: vec2<f32>, px: vec2<i32>, d_full: f32) -> vec4<f32> {
    let ao_dims_f = max(u.params3.zw, vec2<f32>(1.0));
    let max_ao = max(vec2<i32>(ao_dims_f) - vec2<i32>(1), vec2<i32>(0));
    let f = uv * ao_dims_f - vec2<f32>(0.5);
    let base = vec2<i32>(floor(f));
    let frac = clamp(f - vec2<f32>(base), vec2<f32>(0.0), vec2<f32>(1.0));

    let p00 = clamp(base, vec2<i32>(0), max_ao);
    let p10 = clamp(base + vec2<i32>(1, 0), vec2<i32>(0), max_ao);
    let p01 = clamp(base + vec2<i32>(0, 1), vec2<i32>(0), max_ao);
    let p11 = clamp(base + vec2<i32>(1, 1), vec2<i32>(0), max_ao);

    let t00 = textureLoad(ao_norm_tex, p00, 0);
    let t10 = textureLoad(ao_norm_tex, p10, 0);
    let t01 = textureLoad(ao_norm_tex, p01, 0);
    let t11 = textureLoad(ao_norm_tex, p11, 0);
    let d4 = vec4<f32>(
        unpack_ao_depth_occ(t00),
        unpack_ao_depth_occ(t10),
        unpack_ao_depth_occ(t01),
        unpack_ao_depth_occ(t11),
    );
    let s00 = textureLoad(ao_tex, p00, 0);
    let s10 = textureLoad(ao_tex, p10, 0);
    let s01 = textureLoad(ao_tex, p01, 0);
    let s11 = textureLoad(ao_tex, p11, 0);

    let z_full = view_z_occ(px, d_full);
    let inv_sigma = min(u.params3.y, 1.0 / max(0.025 * abs(z_full), 1e-4));
    var z4: vec4<f32>;
    if !has_oblique_occ() {
        let p2z = u.inv_proj[2].z;
        let p3z = u.inv_proj[3].z;
        let p2w = u.inv_proj[2].w;
        let p3w = u.inv_proj[3].w;
        z4 = (d4 * p2z + vec4<f32>(p3z)) / max(d4 * p2w + vec4<f32>(p3w), vec4<f32>(1e-6));
    } else {
        z4 = vec4<f32>(
            view_z_occ(px, d4.x),
            view_z_occ(px, d4.y),
            view_z_occ(px, d4.z),
            view_z_occ(px, d4.w),
        );
    }
    let wx0 = 1.0 - frac.x;
    let wy0 = 1.0 - frac.y;
    let bilin4 = vec4<f32>(wx0 * wy0, frac.x * wy0, wx0 * frac.y, frac.x * frac.y);
    let dz4 = abs(z4 - vec4<f32>(z_full));
    let dz_log2 = max(-dz4 * (inv_sigma * LOG2_E_OCC), vec4<f32>(-24.0));
    let w4 = select(vec4<f32>(0.0), bilin4 * exp2(dz_log2), d4 < vec4<f32>(0.99999));
    let sum_w = dot(w4, vec4<f32>(1.0));
    if sum_w > 1e-5 {
        let ao = dot(vec4<f32>(s00.r, s10.r, s01.r, s11.r), w4) / sum_w;
        let b_sum = oct_decode_bent(s00.gb) * w4.x
            + oct_decode_bent(s10.gb) * w4.y
            + oct_decode_bent(s01.gb) * w4.z
            + oct_decode_bent(s11.gb) * w4.w;
        let b_len2 = dot(b_sum, b_sum);
        let b_unit = select(vec3<f32>(0.0, 0.0, 1.0), b_sum * inverseSqrt(b_len2), b_len2 > 1e-12);
        return vec4<f32>(ao, b_unit);
    }
    // At steep depth discontinuities where all 4 bilateral weights underflow, pick the
    // nearest-depth valid half-res sample instead of unfiltered bilinear across the seam.
    var best_dz = 1e30;
    var best_s = s00;
    if d4.x < 0.99999 && dz4.x < best_dz { best_dz = dz4.x; best_s = s00; }
    if d4.y < 0.99999 && dz4.y < best_dz { best_dz = dz4.y; best_s = s10; }
    if d4.z < 0.99999 && dz4.z < best_dz { best_dz = dz4.z; best_s = s01; }
    if d4.w < 0.99999 && dz4.w < best_dz { best_s = s11; }
    return vec4<f32>(best_s.r, oct_decode_bent(best_s.gb));
}

fn apply_gtso_and_bent_ibl(
    rgb: vec3<f32>,
    px: vec2<i32>,
    d_c: f32,
    ao: f32,
    diff_vis: vec3<f32>,
    bent_view_in: vec3<f32>,
    contact_vis: f32,
) -> vec3<f32> {
    let gtso_strength = clamp(u.ibl_params.w, 0.0, 1.0);
    let n_view = reconstruct_view_normal_occ(px, d_c);
    let uv_c = px_to_uv(px);
    let vc = u.inv_proj * vec4<f32>(uv_c.x * 2.0 - 1.0, 1.0 - uv_c.y * 2.0, d_c, 1.0);
    let p_c = vc.xyz / max(vc.w, 1e-6);
    let is_persp = u.proj[3][3] < 0.5;
    let v_view = select(vec3<f32>(0.0, 0.0, 1.0), -p_c * inverseSqrt(max(dot(p_c, p_c), 1e-12)), is_persp);

    let floor_push = max(0.05 - dot(bent_view_in, n_view), 0.0);
    let bent_view = normalize(bent_view_in + n_view * floor_push);

    let inv_v3 = mat3x3<f32>(u.inv_view[0].xyz, u.inv_view[1].xyz, u.inv_view[2].xyz);
    let n_w = normalize(inv_v3 * n_view);
    let b_w = normalize(inv_v3 * bent_view);
    let v_w = normalize(inv_v3 * v_view);
    let ndotv = clamp(dot(n_w, v_w), 1e-3, 1.0);

    let est_rough = 0.22;
    let r_unbent = reflect(-v_w, n_w);
    let steer_t = clamp((1.0 - ao) * 0.85, 0.0, 0.92) * gtso_strength;
    let n_steered = normalize(mix(n_w, b_w, steer_t));
    let r_bent = reflect(-v_w, n_steered);

    let ibl_intensity = u.ibl_params.x;
    var irr_n: vec3<f32>;
    var irr_b: vec3<f32>;
    var pref_n: vec3<f32>;
    var pref_b: vec3<f32>;
    if ibl_intensity > 0.0 {
        let cy = u.ibl_params.y;
        let sy = u.ibl_params.z;
        // Sample a broad prefilter mip (`>= 0.60`) for post-process reflection steering so flat
        // depth-reconstructed triangle normals on smooth curved chrome meshes never punch dark
        // facet cutouts where a sharp sun disc shifts across polygon edges.
        let steer_mip = 0.62 * 5.0;
        let bent_mip = mix(0.62, min(0.62 + 0.25 * (1.0 - ao), 1.0), gtso_strength) * 5.0;
        irr_n = textureSampleLevel(ibl_irr_tex, lin_sampler, rotate_ibl_y_occ(n_w, cy, sy), 0.0).rgb
            * ibl_intensity + u.ambient_env.rgb;
        irr_b = textureSampleLevel(ibl_irr_tex, lin_sampler, rotate_ibl_y_occ(b_w, cy, sy), 0.0).rgb
            * ibl_intensity + u.ambient_env.rgb;
        pref_n = textureSampleLevel(ibl_pref_tex, lin_sampler, rotate_ibl_y_occ(r_unbent, cy, sy), steer_mip).rgb
            * ibl_intensity;
        pref_b = textureSampleLevel(ibl_pref_tex, lin_sampler, rotate_ibl_y_occ(r_bent, cy, sy), bent_mip).rgb
            * ibl_intensity;
    } else {
        let amb = max(u.ambient_env.rgb, vec3<f32>(0.08));
        let env_s = max(u.ambient_env.w, 0.25);
        irr_n = mix(vec3<f32>(0.32, 0.30, 0.28), vec3<f32>(0.88, 0.92, 1.0), n_w.y * 0.5 + 0.5) * amb;
        irr_b = mix(vec3<f32>(0.32, 0.30, 0.28), vec3<f32>(0.88, 0.92, 1.0), b_w.y * 0.5 + 0.5) * amb;
        pref_n = mix(vec3<f32>(0.03), vec3<f32>(0.38, 0.42, 0.50), smoothstep(-0.2, 0.9, r_unbent.y)) * env_s;
        pref_b = mix(vec3<f32>(0.03), vec3<f32>(0.38, 0.42, 0.50), smoothstep(-0.2, 0.9, r_bent.y)) * env_s;
    }

    let gtso = specular_occlusion(max(ndotv, 0.06), ao, est_rough);
    let cone_vis = bent_cone_specular_occlusion(r_unbent, b_w, ao, est_rough);
    let spec_vis = mix(ao, gtso * cone_vis, gtso_strength);

//@hook:    // `rgb` is recoloured already, so the environment that steers it is too.
//@hook:    let hook_here = _relic_hook_at((u.inv_view * vec4<f32>(p_c, 1.0)).xyz);
    let diff_steer = mix(
        vec3<f32>(1.0),
        clamp((irr_b + vec3<f32>(1e-3)) / (irr_n + vec3<f32>(1e-3)), vec3<f32>(0.08), vec3<f32>(1.0)), //@nohook
//@hook:        clamp((_relic_hook_filter(irr_b, hook_here) + vec3<f32>(1e-3)) / (_relic_hook_filter(irr_n, hook_here) + vec3<f32>(1e-3)), vec3<f32>(0.08), vec3<f32>(1.0)),
        gtso_strength,
    );
    let spec_steer = mix(
        vec3<f32>(1.0),
        clamp((pref_b + vec3<f32>(1e-3)) / (pref_n + vec3<f32>(1e-3)), vec3<f32>(0.05), vec3<f32>(1.0)), //@nohook
//@hook:        clamp((_relic_hook_filter(pref_b, hook_here) + vec3<f32>(1e-3)) / (_relic_hook_filter(pref_n, hook_here) + vec3<f32>(1e-3)), vec3<f32>(0.05), vec3<f32>(1.0)),
        gtso_strength,
    );

    let om_nv = 1.0 - ndotv;
    let om2 = om_nv * om_nv;
    let f_grazing = 0.04 + 0.96 * (om2 * om2 * om_nv);
    let ibl_ceiling = max(irr_n * 1.25 + pref_n * (0.30 + 0.95 * f_grazing), vec3<f32>(0.40)); //@nohook
//@hook:    let ibl_ceiling = _relic_hook_grade(
//@hook:        max(irr_n * 1.25 + pref_n * (0.30 + 0.95 * f_grazing), vec3<f32>(0.40)),
//@hook:        hook_here,
//@hook:    );
    let indirect_rgb = min(rgb, ibl_ceiling);
    let direct_excess = max(rgb - ibl_ceiling, vec3<f32>(0.0));

    let luma_w = vec3<f32>(0.2126, 0.7152, 0.0722);
    let pref_luma = dot(pref_n, luma_w) * (0.20 + 0.80 * f_grazing);
    let irr_luma = dot(irr_n, luma_w) * 0.45;
    let spec_share = clamp(pref_luma / max(pref_luma + irr_luma, 1e-4), f_grazing, 0.95);

    let combined_indirect = mix(diff_vis * diff_steer, vec3<f32>(spec_vis) * spec_steer, spec_share) * contact_vis;
    let direct_vis = mix(vec3<f32>(1.0), diff_vis, 0.20) * contact_vis;
    return indirect_rgb * combined_indirect + direct_excess * direct_vis;
}
"#;
