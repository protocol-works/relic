//! WGSL for the SSAO stage of [`crate::post::EffectComposer`]: the occlusion pass, its
//! depth-aware blur, and the texel packing they share.

pub(in crate::post) const SSAO_DEPTH_1X_DECL: &str = r#"
@group(0) @binding(1) var depth_tex: texture_depth_2d;

fn load_depth(px: vec2<i32>) -> f32 {
    return textureLoad(depth_tex, px, 0);
}
"#;

pub(in crate::post) const SSAO_DEPTH_MSAA_DECL: &str = r#"
@group(0) @binding(1) var depth_tex: texture_depth_multisampled_2d;

fn load_depth(px: vec2<i32>) -> f32 {
    return textureLoad(depth_tex, px, 0);
}
"#;

/// Format of the unblurred SSAO target: occlusion in red, and the depth of the scene pixel under
/// the texel centre in the other three channels, so the blur reads both from one texel.
pub(in crate::post) const AO_RAW_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

/// Format of the half-resolution 4-mip linear view-Z pyramid (`R32Float`, negative view-Z on
/// geometry and `+1.0` on sky, universally renderable and `textureLoad`-able under
/// `wgpu::Features::empty()`).
pub(in crate::post) const SSAO_DEPTH_PYR_FORMAT: wgpu::TextureFormat =
    wgpu::TextureFormat::R32Float;

/// Half-resolution mip-0 prefilter converting full-res (1× or 4× MSAA) depth into linear view-Z
/// at the exact `(0, 0)` AO sub-texel so every pyramid mip reconstructs an exact 3D surface point
/// without diagonal checkerboard parity or slope self-occlusion.
pub(in crate::post) const SSAO_DEPTH_MIP0_BODY_WGSL: &str = r#"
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

@fragment
fn fs_ssao_depth_mip0(in: FsOut) -> @location(0) vec4<f32> {
    let mip_px = vec2<i32>(in.position.xy);
    let max_vp_i = max(vec2<i32>(u.viewport.xy) - vec2<i32>(1), vec2<i32>(0));
    var src_px = min(mip_px * 2, max_vp_i);
    if u.pyr_info.w > 1.5 || u.pyr_info.w < 0.5 {
        let ao_dims_i = max(vec2<i32>(u.ao_dims.xy), vec2<i32>(1));
        let ao_px = min(mip_px * 2, ao_dims_i - vec2<i32>(1));
        if u.pyr_info.w > 1.5 {
            src_px = min(ao_px * 2, max_vp_i);
        } else {
            let ao_uv = (vec2<f32>(ao_px) + vec2<f32>(0.5)) * u.ao_dims.zw;
            src_px = clamp(vec2<i32>(ao_uv * u.viewport.xy), vec2<i32>(0), max_vp_i);
        }
    }
    let d = load_depth(src_px);
    if d >= 0.99999 {
        return vec4<f32>(1.0, 0.0, 0.0, 1.0);
    }
    if u.pyr_info.z < 1.5 {
        let vz = d * u.depth_proj.x + u.depth_proj.y;
        let vw = d * u.depth_proj.z + u.depth_proj.w;
        return vec4<f32>(vz / max(vw, 1e-6), 0.0, 0.0, 1.0);
    }
    let uv = (vec2<f32>(src_px) + vec2<f32>(0.5)) * u.viewport.zw;
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, d, 1.0);
    let vz = dot(vec4<f32>(u.inv_proj[0].z, u.inv_proj[1].z, u.inv_proj[2].z, u.inv_proj[3].z), ndc);
    let vw = dot(vec4<f32>(u.inv_proj[0].w, u.inv_proj[1].w, u.inv_proj[2].w, u.inv_proj[3].w), ndc);
    return vec4<f32>(vz / max(vw, 1e-6), 0.0, 0.0, 1.0);
}
"#;

/// Exact `(0, 0)` sub-texel downsample for the linear view-Z pyramid: texel `mip_px` at level `k`
/// stores the exact `view_z` of AO texel `(mip_px << k) * 2`, so unprojecting at that texel's UV
/// reconstructs the exact 3D surface point with zero grazing-angle slope bias.
pub(in crate::post) const SSAO_DEPTH_DOWN_BODY_WGSL: &str = r#"
@group(0) @binding(0) var prev_mip_tex: texture_2d<f32>;

@fragment
fn fs_ssao_depth_down(in: FsOut) -> @location(0) vec4<f32> {
    let mip_px = vec2<i32>(in.position.xy);
    let src_dims = max(vec2<i32>(textureDimensions(prev_mip_tex)), vec2<i32>(1));
    let src_px = clamp(mip_px * 2, vec2<i32>(0), src_dims - vec2<i32>(1));
    return vec4<f32>(textureLoad(prev_mip_tex, src_px, 0).r, 0.0, 0.0, 1.0);
}
"#;

/// Jiménez et al. 2016 ("Practical Realtime Strategies for Accurate Indirect Occlusion") cubic
/// multi-bounce ambient occlusion helper shared by the HDR occlusion fold and tone-map composite.
pub(in crate::post) const MULTI_BOUNCE_AO_WGSL: &str = r#"
fn estimate_hdr_albedo(hdr: vec3<f32>) -> vec3<f32> {
    let lum = dot(hdr, vec3<f32>(0.2126, 0.7152, 0.0722));
    return clamp(hdr * (0.5 / max(lum + 0.35, 1e-4)), vec3<f32>(0.0), vec3<f32>(0.85));
}

fn multi_bounce_ao(visibility: f32, albedo: vec3<f32>) -> vec3<f32> {
    let v = clamp(visibility, 0.0, 1.0);
    let a =  2.0404 * albedo - vec3<f32>(0.3324);
    let b = -4.7951 * albedo + vec3<f32>(0.6417);
    let c =  2.7552 * albedo + vec3<f32>(0.6903);
    let bounced = ((v * a + b) * v + c) * v;
    return clamp(max(vec3<f32>(v), bounced), vec3<f32>(0.0), vec3<f32>(1.0));
}
"#;

/// Packs a depth beside the occlusion in an [`AO_RAW_FORMAT`] texel, and reads it back.
macro_rules! ao_depth_pack_wgsl {
    () => {
        r#"
// Occlusion with a depth packed into 24 bits across the green, blue and alpha channels.
// Depths from 0.5 up are multiples of 2^-24 in `f32` and are stored exactly; nearer depths are
// rounded down by less than 2^-24. A depth of 1 is stored as the largest value below it, which
// the blur still reads as sky.
fn ao_with_depth(ao: f32, depth: f32) -> vec4<f32> {
    let bits = min(u32(clamp(depth, 0.0, 1.0) * 16777216.0), 16777215u);
    let channels = vec3<u32>(bits >> 16u, (bits >> 8u) & 255u, bits & 255u);
    return vec4<f32>(ao, vec3<f32>(channels) / 255.0);
}

// The depth packed beside the occlusion by the SSAO pass. A GPU may decode an 8-bit channel a
// rounding error off, so the stored bytes are restored first.
fn unpack_depth(texel: vec4<f32>) -> f32 {
    let channels = floor(texel.gba * 255.0 + vec3<f32>(0.5));
    return dot(channels, vec3<f32>(1.0 / 256.0, 1.0 / 65536.0, 1.0 / 16777216.0));
}
"#
    };
}

pub(in crate::post) const SSAO_BODY_WGSL: &str = concat!(
    ao_depth_pack_wgsl!(),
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
@group(0) @binding(2) var depth_pyr_tex: texture_2d<f32>;

const KERNEL_0: vec3<f32> = vec3<f32>( 0.135,  0.000, 0.155);
const KERNEL_1: vec3<f32> = vec3<f32>(-0.145,  0.251, 0.260);
const KERNEL_2: vec3<f32> = vec3<f32>(-0.270, -0.468, 0.430);

// Minimal per-pixel state shared across the depth-pyramid taps; all uniform projection and
// dimension constants are read directly from `u` to keep VGPR occupancy high.
struct TapFrame {
    p_c: vec3<f32>,
    n: vec3<f32>,
    px: vec2<i32>,
    pyr0_max: vec2<i32>,
    pyr1_max: vec2<i32>,
    max_vp_i: vec2<i32>,
    ao_center: vec2<f32>,
    eff_bias: f32,
    has_mip1: bool,
    px_shift: u32,
};

fn px_to_ndc(px: vec2<i32>) -> vec2<f32> {
    let uv = (vec2<f32>(px) + vec2<f32>(0.5)) * u.viewport.zw;
    return vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
}

fn reconstruct_view_z(px: vec2<i32>, depth: f32) -> f32 {
    var vz = depth * u.depth_proj.x + u.depth_proj.y;
    var vw = depth * u.depth_proj.z + u.depth_proj.w;
    if u.pyr_info.z > 1.5 {
        let ndc = px_to_ndc(px);
        vz += dot(vec2<f32>(u.inv_proj[0].z, u.inv_proj[1].z), ndc);
        vw += dot(vec2<f32>(u.inv_proj[0].w, u.inv_proj[1].w), ndc);
    }
    return vz / max(vw, 1e-6);
}

fn unproject_px(px: vec2<i32>, z: f32) -> vec3<f32> {
    let px_f = vec2<f32>(px);
    var xy = (px_f * u.unproj_z.xy + u.unproj_z.zw) * z;
    if u.pyr_info.z > 0.5 {
        xy += px_f * u.unproj_c.xy + u.unproj_c.zw;
    }
    return vec3<f32>(xy, z);
}

fn reconstruct_view_pos(px: vec2<i32>, depth: f32) -> vec3<f32> {
    if u.pyr_info.z > 1.5 {
        let v = u.inv_proj * vec4<f32>(px_to_ndc(px), depth, 1.0);
        return v.xyz / max(v.w, 1e-6);
    }
    return unproject_px(px, reconstruct_view_z(px, depth));
}

fn occluder_falloff(v: vec3<f32>, radius: f32) -> f32 {
    let ratio = min(radius * inverseSqrt(max(dot(v, v), 1e-12)), 1.0);
    return ratio * ratio * (3.0 - 2.0 * ratio);
}

fn pyr_sample_occlusion(s_ao: vec2<f32>, dist_ao_px: f32, kz: f32, f: TapFrame) -> f32 {
    let use_m1 = (dist_ao_px >= 5.0) && f.has_mip1;
    let mip = select(0, 1, use_m1);
    let mip_u = select(0u, 1u, use_m1);
    let mip_max = select(f.pyr0_max, f.pyr1_max, use_m1);
    let inv_step_ao = select(0.5, 0.25, use_m1);
    let s_mip_px = min(
        vec2<i32>((s_ao - vec2<f32>(0.5)) * inv_step_ao + vec2<f32>(0.5)),
        mip_max,
    );
    var s_px: vec2<i32>;
    if f.px_shift > 0u {
        s_px = min(s_mip_px << vec2<u32>(mip_u + f.px_shift), f.max_vp_i);
    } else {
        let max_ao_i = max(vec2<i32>(u.ao_dims.xy), vec2<i32>(1)) - vec2<i32>(1);
        let ao_p = min(s_mip_px << vec2<u32>(mip_u + 1u), max_ao_i);
        let ao_uv = (vec2<f32>(ao_p) + vec2<f32>(0.5)) * u.ao_dims.zw;
        s_px = min(vec2<i32>(ao_uv * u.viewport.xy), f.max_vp_i);
    }
    if all(s_px == f.px) {
        return 0.0;
    }
    let actual_z = textureLoad(depth_pyr_tex, s_mip_px, mip).r;
    if actual_z >= 0.0 {
        return 0.0;
    }
    let radius = u.params.x;
    let v = unproject_px(s_px, actual_z) - f.p_c;
    if dot(v, f.n) < kz * radius + f.eff_bias {
        return 0.0;
    }
    return occluder_falloff(v, radius);
}

fn pyramid_tap(s_h: vec3<f32>, kz: f32, f: TapFrame) -> f32 {
    if s_h.z <= 1e-5 {
        return 0.0;
    }
    let ao_dims_f = max(u.ao_dims.xy, vec2<f32>(1.0));
    let s_ao = s_h.xy * (1.0 / s_h.z);
    if s_ao.x < 0.0 || s_ao.x > ao_dims_f.x || s_ao.y < 0.0 || s_ao.y > ao_dims_f.y {
        return 0.0;
    }
    let d_ao = abs(s_ao - f.ao_center);
    return pyr_sample_occlusion(s_ao, max(d_ao.x, d_ao.y), kz, f);
}

@fragment
fn fs_ssao(in: FsOut) -> @location(0) vec4<f32> {
    let ao_px = vec2<i32>(in.position.xy);
    let vp_dims_i = max(vec2<i32>(u.viewport.xy), vec2<i32>(1));
    let max_vp_i = vp_dims_i - vec2<i32>(1);
    let ao_center = vec2<f32>(ao_px) + vec2<f32>(0.5);
    let px_shift = u32(max(i32(u.pyr_info.w + 0.5), 0));
    var px = min(ao_px, max_vp_i);
    if px_shift != 1u {
        let inv_ao = vec2<f32>(1.0) / max(vec2<f32>(vec2<i32>(u.ao_dims.xy)), vec2<f32>(1.0));
        px = clamp(vec2<i32>((ao_center * inv_ao) * u.viewport.xy), vec2<i32>(0), max_vp_i);
    }
    let d_c = load_depth(px);
    let is_sky = d_c >= 0.99999;
    let p_c = reconstruct_view_pos(px, select(d_c, 0.5, is_sky));
    let quad_dx = dpdx(p_c);
    let quad_dy = -dpdy(p_c);
    let sky_f = select(0.0, 1.0, is_sky);
    let quad_sky_x = dpdx(sky_f);
    let quad_sky_y = dpdy(sky_f);
    if is_sky {
        return ao_with_depth(1.0, d_c);
    }

    let z_thr = 0.10 * abs(p_c.z);
    var dp_dx = quad_dx;
    var dp_dy = quad_dy;
    let dx_len2 = dot(quad_dx, quad_dx);
    let dy_len2 = dot(quad_dy, quad_dy);
    let bad_x = quad_sky_x != 0.0 || abs(quad_dx.z) > z_thr || dx_len2 <= 1e-10;
    let bad_y = quad_sky_y != 0.0 || abs(quad_dy.z) > z_thr || dy_len2 <= 1e-10;
    if bad_x || bad_y {
        if bad_x {
            let odd_x = (ao_px.x & 1) != 0;
            let opp_x = select(max(px.x - 1, 0), min(px.x + 1, max_vp_i.x), odd_x);
            let px_opp = vec2<i32>(opp_x, px.y);
            let d_opp = load_depth(px_opp);
            if d_opp < 0.99999 {
                let p_opp = reconstruct_view_pos(px_opp, d_opp);
                let cand_dx = select(p_c - p_opp, p_opp - p_c, odd_x);
                if quad_sky_x != 0.0 || dx_len2 <= 1e-10 || abs(cand_dx.z) < abs(quad_dx.z) {
                    dp_dx = cand_dx;
                }
            }
        }
        if bad_y {
            let odd_y = (ao_px.y & 1) != 0;
            let opp_y = select(max(px.y - 1, 0), min(px.y + 1, max_vp_i.y), odd_y);
            let px_opp = vec2<i32>(px.x, opp_y);
            let d_opp = load_depth(px_opp);
            if d_opp < 0.99999 {
                let p_opp = reconstruct_view_pos(px_opp, d_opp);
                let cand_dy = select(p_opp - p_c, p_c - p_opp, odd_y);
                if quad_sky_y != 0.0 || dy_len2 <= 1e-10 || abs(cand_dy.z) < abs(quad_dy.z) {
                    dp_dy = cand_dy;
                }
            }
        }
    }

    let raw_n = cross(dp_dx, dp_dy);
    let n_len2 = dot(raw_n, raw_n);
    if n_len2 <= 1e-12 {
        return ao_with_depth(1.0, d_c);
    }
    var n = raw_n * inverseSqrt(n_len2);
    let p23 = u.proj_ao_3.z;
    let p33 = u.proj_ao_3.w;
    if select(n.z < 0.0, dot(n, p_c) > 0.0, p33 < 0.5) {
        n = -n;
    }

    let px_t = vec2<f32>(ao_px) + vec2<f32>(5.588238 * u.temporal.x);
    let ign = fract(52.9829189 * fract(0.06711056 * px_t.x + 0.00583715 * px_t.y));
    let s_rot = select(-1.0, 1.0, ign >= 0.5);
    let t_rot = fract(ign * 2.0) * 2.0 - 1.0;
    let t2_rot = t_rot * t_rot;
    let inv_rot = s_rot / (1.0 + t2_rot);
    let ca = (1.0 - t2_rot) * inv_rot;
    let sa = (2.0 * t_rot) * inv_rot;

    let sgn = select(-1.0, 1.0, n.z >= 0.0);
    let a_onb = -1.0 / (sgn + n.z);
    let b_onb = n.x * n.y * a_onb;
    let t0 = vec3<f32>(1.0 + sgn * n.x * n.x * a_onb, sgn * b_onb, -sgn * n.x);
    let b0 = vec3<f32>(b_onb, sgn + n.y * n.y * a_onb, -n.y);

    let radius = u.params.x;
    let eff_bias = u.params.y + 5e-4 * abs(p_c.z);
    let t_r = (t0 * ca + b0 * sa) * radius;
    let b_r = (-t0 * sa + b0 * ca) * radius;
    let n_r = n * radius;

    let ao_s = u.proj_ao.xy;
    let ao_2 = u.proj_ao.zw;
    let c_h = vec3<f32>(p_c.xy * ao_s + p_c.z * ao_2 + u.proj_ao_3.xy, p_c.z * p23 + p33);
    let t_h = vec3<f32>(t_r.xy * ao_s + t_r.z * ao_2, t_r.z * p23);
    let b_h = vec3<f32>(b_r.xy * ao_s + b_r.z * ao_2, b_r.z * p23);
    let n_h = vec3<f32>(n_r.xy * ao_s + n_r.z * ao_2, n_r.z * p23);
    let s_h0 = c_h + t_h * KERNEL_0.x + n_h * KERNEL_0.z;
    let s_h1 = c_h + t_h * KERNEL_1.x + b_h * KERNEL_1.y + n_h * KERNEL_1.z;
    let s_h2 = c_h + t_h * KERNEL_2.x + b_h * KERNEL_2.y + n_h * KERNEL_2.z;
    let pyr0_dims = max(vec2<i32>(u.pyr_info.xy), vec2<i32>(1));
    let f = TapFrame(
        p_c,
        n,
        px,
        pyr0_dims - vec2<i32>(1),
        max((pyr0_dims >> vec2<u32>(1u)) - vec2<i32>(1), vec2<i32>(0)),
        max_vp_i,
        ao_center,
        eff_bias,
        i32(u.temporal.w) > 0,
        px_shift,
    );

    let occlusion = pyramid_tap(s_h0, KERNEL_0.z, f)
        + pyramid_tap(s_h1, KERNEL_1.z, f)
        + pyramid_tap(s_h2, KERNEL_2.z, f);

    let ao = clamp(1.0 - (occlusion * (1.0 / 3.0)) * u.params.z, 0.0, 1.0);
    return ao_with_depth(ao, d_c);
}
"#
);

pub(in crate::post) const SSAO_BLUR_BODY_WGSL: &str = concat!(
    ao_depth_pack_wgsl!(),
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

const SPATIAL_4: vec4<f32> = vec4<f32>(0.20190, 0.67032, 0.67032, 0.20190);
const SPATIAL_1D: array<f32, 3> = array<f32, 3>(1.0, 0.67032, 0.20190);
const LOG2_E_SSAO_BLUR: f32 = 1.44269504;

fn clamp_px(px: vec2<i32>) -> vec2<i32> {
    let max_px = max(vec2<i32>(u.viewport.xy) - vec2<i32>(1), vec2<i32>(0));
    return clamp(px, vec2<i32>(0), max_px);
}

fn reconstruct_view_z(px: vec2<i32>, depth: f32) -> f32 {
    let uv = (vec2<f32>(px) + vec2<f32>(0.5)) * u.viewport.zw;
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0);
    let vz = dot(vec4<f32>(u.inv_proj[0].z, u.inv_proj[1].z, u.inv_proj[2].z, u.inv_proj[3].z), ndc);
    let vw = dot(vec4<f32>(u.inv_proj[0].w, u.inv_proj[1].w, u.inv_proj[2].w, u.inv_proj[3].w), ndc);
    return vz / max(vw, 1e-6);
}

@fragment
fn fs_ssao_blur_h(in: FsOut) -> @location(0) vec4<f32> {
    let ao_dims = max(vec2<i32>(u.ao_dims.xy), vec2<i32>(1));
    let max_ao_px = ao_dims - vec2<i32>(1);
    let ao_px = clamp(vec2<i32>(in.position.xy), vec2<i32>(0), max_ao_px);

    let c_packed = textureLoad(ao_depth_tex, ao_px, 0);
    let d_c = unpack_depth(c_packed);
    if d_c >= 0.99999 {
        return vec4<f32>(1.0, 0.0, 0.0, 1.0);
    }

    let base_depth_sigma = max(u.params.x * 0.15, 0.025);
    if u.pyr_info.z < 1.5 {
        let x_m2 = max(ao_px.x - 2, 0);
        let x_m1 = max(ao_px.x - 1, 0);
        let x_p1 = min(ao_px.x + 1, max_ao_px.x);
        let x_p2 = min(ao_px.x + 2, max_ao_px.x);
        let t_m2 = textureLoad(ao_depth_tex, vec2<i32>(x_m2, ao_px.y), 0);
        let t_m1 = textureLoad(ao_depth_tex, vec2<i32>(x_m1, ao_px.y), 0);
        let t_p1 = textureLoad(ao_depth_tex, vec2<i32>(x_p1, ao_px.y), 0);
        let t_p2 = textureLoad(ao_depth_tex, vec2<i32>(x_p2, ao_px.y), 0);
        let tap_ao = vec4<f32>(t_m2.r, t_m1.r, t_p1.r, t_p2.r);
        let min_ao = min(c_packed.r, min(min(tap_ao.x, tap_ao.y), min(tap_ao.z, tap_ao.w)));
        let max_ao = max(c_packed.r, max(max(tap_ao.x, tap_ao.y), max(tap_ao.z, tap_ao.w)));
        if min_ao == max_ao {
            return vec4<f32>(c_packed.r, 0.0, 0.0, 1.0);
        }

        let p2z = u.depth_proj.x;
        let p3z = u.depth_proj.y;
        let p2w = u.depth_proj.z;
        let p3w = u.depth_proj.w;
        let z_c = (d_c * p2z + p3z) / max(d_c * p2w + p3w, 1e-6);
        let neg_inv_sigma_log2 = -LOG2_E_SSAO_BLUR / max(base_depth_sigma, 0.025 * abs(z_c));

        let tap_d = vec4<f32>(
            unpack_depth(t_m2),
            unpack_depth(t_m1),
            unpack_depth(t_p1),
            unpack_depth(t_p2),
        );
        let valid = tap_d < vec4<f32>(0.99999);
        let tap_z = (tap_d * p2z + vec4<f32>(p3z)) / max(tap_d * p2w + vec4<f32>(p3w), vec4<f32>(1e-6));
        let w = select(vec4<f32>(0.0), SPATIAL_4 * exp2(max(abs(tap_z - vec4<f32>(z_c)) * neg_inv_sigma_log2, vec4<f32>(-24.0))), valid);
        let sum_ao = c_packed.r + dot(tap_ao, w);
        let sum_w = 1.0 + dot(w, vec4<f32>(1.0));
        return vec4<f32>(sum_ao / sum_w, 0.0, 0.0, 1.0);
    }

    let inv_ao_dims = vec2<f32>(1.0) / vec2<f32>(ao_dims);
    let c_uv = (vec2<f32>(ao_px) + vec2<f32>(0.5)) * inv_ao_dims;
    let z_c = reconstruct_view_z(clamp_px(vec2<i32>(c_uv * u.viewport.xy)), d_c);
    let inv_depth_sigma = 1.0 / max(base_depth_sigma, 0.025 * abs(z_c));
    var sum_ao = c_packed.r;
    var sum_w = 1.0;
    for (var delta: i32 = -2; delta <= 2; delta = delta + 1) {
        if delta != 0 {
            let tap_ao_px = vec2<i32>(clamp(ao_px.x + delta, 0, max_ao_px.x), ao_px.y);
            let tap_packed = textureLoad(ao_depth_tex, tap_ao_px, 0);
            let tap_d = unpack_depth(tap_packed);
            if tap_d < 0.99999 {
                let tap_uv = (vec2<f32>(tap_ao_px) + vec2<f32>(0.5)) * inv_ao_dims;
                let tap_z = reconstruct_view_z(clamp_px(vec2<i32>(tap_uv * u.viewport.xy)), tap_d);
                let w = SPATIAL_1D[abs(delta)] * exp(-abs(tap_z - z_c) * inv_depth_sigma);
                sum_ao += tap_packed.r * w;
                sum_w += w;
            }
        }
    }
    return vec4<f32>(sum_ao / sum_w, 0.0, 0.0, 1.0);
}

@fragment
fn fs_ssao_blur_v(in: FsOut) -> @location(0) vec4<f32> {
    let ao_dims = max(vec2<i32>(u.ao_dims.xy), vec2<i32>(1));
    let max_ao_px = ao_dims - vec2<i32>(1);
    let ao_px = clamp(vec2<i32>(in.position.xy), vec2<i32>(0), max_ao_px);

    let y_m2 = max(ao_px.y - 2, 0);
    let y_m1 = max(ao_px.y - 1, 0);
    let y_p1 = min(ao_px.y + 1, max_ao_px.y);
    let y_p2 = min(ao_px.y + 2, max_ao_px.y);
    let c_ao = textureLoad(ao_src_tex, ao_px, 0).r;
    let ao_m2 = textureLoad(ao_src_tex, vec2<i32>(ao_px.x, y_m2), 0).r;
    let ao_m1 = textureLoad(ao_src_tex, vec2<i32>(ao_px.x, y_m1), 0).r;
    let ao_p1 = textureLoad(ao_src_tex, vec2<i32>(ao_px.x, y_p1), 0).r;
    let ao_p2 = textureLoad(ao_src_tex, vec2<i32>(ao_px.x, y_p2), 0).r;
    let min_ao = min(c_ao, min(min(ao_m2, ao_m1), min(ao_p1, ao_p2)));
    let max_ao = max(c_ao, max(max(ao_m2, ao_m1), max(ao_p1, ao_p2)));
    if min_ao == max_ao {
        return vec4<f32>(c_ao, 0.0, 0.0, 1.0);
    }

    let c_packed = textureLoad(ao_depth_tex, ao_px, 0);
    let d_c = unpack_depth(c_packed);
    if d_c >= 0.99999 {
        return vec4<f32>(1.0, 0.0, 0.0, 1.0);
    }

    let base_depth_sigma = max(u.params.x * 0.15, 0.025);
    if u.pyr_info.z < 1.5 {
        let t_m2 = textureLoad(ao_depth_tex, vec2<i32>(ao_px.x, y_m2), 0);
        let t_m1 = textureLoad(ao_depth_tex, vec2<i32>(ao_px.x, y_m1), 0);
        let t_p1 = textureLoad(ao_depth_tex, vec2<i32>(ao_px.x, y_p1), 0);
        let t_p2 = textureLoad(ao_depth_tex, vec2<i32>(ao_px.x, y_p2), 0);

        let p2z = u.depth_proj.x;
        let p3z = u.depth_proj.y;
        let p2w = u.depth_proj.z;
        let p3w = u.depth_proj.w;
        let z_c = (d_c * p2z + p3z) / max(d_c * p2w + p3w, 1e-6);
        let neg_inv_sigma_log2 = -LOG2_E_SSAO_BLUR / max(base_depth_sigma, 0.025 * abs(z_c));

        let tap_d = vec4<f32>(
            unpack_depth(t_m2),
            unpack_depth(t_m1),
            unpack_depth(t_p1),
            unpack_depth(t_p2),
        );
        let valid = tap_d < vec4<f32>(0.99999);
        let tap_z = (tap_d * p2z + vec4<f32>(p3z)) / max(tap_d * p2w + vec4<f32>(p3w), vec4<f32>(1e-6));
        let w = select(vec4<f32>(0.0), SPATIAL_4 * exp2(max(abs(tap_z - vec4<f32>(z_c)) * neg_inv_sigma_log2, vec4<f32>(-24.0))), valid);
        let tap_ao = vec4<f32>(ao_m2, ao_m1, ao_p1, ao_p2);
        let sum_ao = c_ao + dot(tap_ao, w);
        let sum_w = 1.0 + dot(w, vec4<f32>(1.0));
        return vec4<f32>(sum_ao / sum_w, 0.0, 0.0, 1.0);
    }

    let inv_ao_dims = vec2<f32>(1.0) / vec2<f32>(ao_dims);
    let c_uv = (vec2<f32>(ao_px) + vec2<f32>(0.5)) * inv_ao_dims;
    let z_c = reconstruct_view_z(clamp_px(vec2<i32>(c_uv * u.viewport.xy)), d_c);
    let inv_depth_sigma = 1.0 / max(base_depth_sigma, 0.025 * abs(z_c));
    var sum_ao = c_ao;
    var sum_w = 1.0;
    let tap_aos = array<f32, 4>(ao_m2, ao_m1, ao_p1, ao_p2);
    let tap_ys = array<i32, 4>(y_m2, y_m1, y_p1, y_p2);
    let tap_sp = array<f32, 4>(0.20190, 0.67032, 0.67032, 0.20190);
    for (var ti: u32 = 0u; ti < 4u; ti = ti + 1u) {
        let tap_ao_px = vec2<i32>(ao_px.x, tap_ys[ti]);
        let tap_packed = textureLoad(ao_depth_tex, tap_ao_px, 0);
        let tap_d = unpack_depth(tap_packed);
        if tap_d < 0.99999 {
            let tap_uv = (vec2<f32>(tap_ao_px) + vec2<f32>(0.5)) * inv_ao_dims;
            let tap_z = reconstruct_view_z(clamp_px(vec2<i32>(tap_uv * u.viewport.xy)), tap_d);
            let w = tap_sp[ti] * exp(-abs(tap_z - z_c) * inv_depth_sigma);
            sum_ao += tap_aos[ti] * w;
            sum_w += w;
        }
    }
    return vec4<f32>(sum_ao / sum_w, 0.0, 0.0, 1.0);
}
"#
);

/// Temporal reprojection + depth-disocclusion rejection pass for classic SSAO.
pub(in crate::post) const SSAO_TEMPORAL_BODY_WGSL: &str = concat!(
    ao_depth_pack_wgsl!(),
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
fn fs_ssao_temporal(in: FsOut) -> @location(0) vec4<f32> {
    let ao_dims_i = max(vec2<i32>(textureDimensions(cur_ao_tex)), vec2<i32>(1));
    let max_ao = ao_dims_i - vec2<i32>(1);
    let ao_px = clamp(vec2<i32>(in.position.xy), vec2<i32>(0), max_ao);
    let cur_ao = textureLoad(cur_ao_tex, ao_px, 0).r;
    let d_c = unpack_depth(textureLoad(ao_depth_tex, ao_px, 0));

    if d_c >= 0.99999 || u.temporal.y > 0.5 {
        return vec4<f32>(cur_ao, 0.0, 0.0, 1.0);
    }

    let c_uv = (vec2<f32>(ao_px) + vec2<f32>(0.5)) * u.ao_dims.zw;
    let p_c = reconstruct_view_pos(c_uv, d_c);
    let p_prev = (u.cur_to_prev_view * vec4<f32>(p_c, 1.0)).xyz;
    let prev_clip = u.prev_proj * vec4<f32>(p_prev, 1.0);
    if prev_clip.w <= 1e-5 {
        return vec4<f32>(cur_ao, 0.0, 0.0, 1.0);
    }
    let prev_ndc = prev_clip.xy / prev_clip.w;
    let prev_uv = vec2<f32>(prev_ndc.x * 0.5 + 0.5, 0.5 - prev_ndc.y * 0.5);
    if prev_uv.x < 0.0 || prev_uv.x > 1.0 || prev_uv.y < 0.0 || prev_uv.y > 1.0 {
        return vec4<f32>(cur_ao, 0.0, 0.0, 1.0);
    }

    let prev_px = clamp(vec2<i32>(prev_uv * vec2<f32>(ao_dims_i)), vec2<i32>(0), max_ao);
    let prev_d = unpack_depth(textureLoad(hist_depth_tex, prev_px, 0));
    if prev_d >= 0.99999 {
        return vec4<f32>(cur_ao, 0.0, 0.0, 1.0);
    }
    let prev_z = prev_view_z(prev_d);
    let rel_dz = abs(prev_z - p_prev.z) / max(abs(p_prev.z), 0.1);
    if rel_dz > 0.06 {
        return vec4<f32>(cur_ao, 0.0, 0.0, 1.0);
    }

    // 3x3 neighborhood clamping prevents ghosting from dynamic objects or lighting changes.
    var min_ao = cur_ao;
    var max_ao_v = cur_ao;
    for (var oy: i32 = -1; oy <= 1; oy = oy + 1) {
        for (var ox: i32 = -1; ox <= 1; ox = ox + 1) {
            let n_px = clamp(ao_px + vec2<i32>(ox, oy), vec2<i32>(0), max_ao);
            let n_ao = textureLoad(cur_ao_tex, n_px, 0).r;
            min_ao = min(min_ao, n_ao);
            max_ao_v = max(max_ao_v, n_ao);
        }
    }
    let hist_ao = textureSampleLevel(hist_ao_tex, lin_sampler, prev_uv, 0.0).r;
    let clamped_hist = clamp(hist_ao, max(min_ao - 0.025, 0.0), min(max_ao_v + 0.025, 1.0));
    let alpha = clamp(u.temporal.z, 0.05, 1.0);
    return vec4<f32>(mix(clamped_hist, cur_ao, alpha), 0.0, 0.0, 1.0);
}
"#
);

#[cfg(test)]
mod tests {
    use glam::{Quat, Vec3};
    use relic_core::PerspectiveCamera;

    use super::super::FULLSCREEN_VS_WGSL;
    use super::{AO_RAW_FORMAT, SSAO_DEPTH_1X_DECL, SSAO_DEPTH_MSAA_DECL};
    use crate::context::uniform_entry;
    use crate::post::{
        AO_COLOR_FORMAT, EffectComposer, PostProcessConfig, SsaoConfig, create_2d_attachment,
        create_fullscreen_pipeline,
    };
    use crate::texture::sampled_texture_entry;
    use crate::{
        GpuContext, InstanceData, InstancedMeshPass, OffscreenTarget, SceneLighting, ShadowAtlas,
        TargetFormats,
    };

    /// One depth per pixel: rows 0 to 3 walk different parts of the range in steps of 2^-24,
    /// the spacing of `f32` depths from 0.5 up, and row 0 ends on the far plane. Row 4 walks
    /// depths below 0.5 in steps half that size, which have no exact slot.
    const TEST_WGSL: &str = r#"
fn depth_at(px: vec2<i32>) -> f32 {
    let step = f32(px.x) / 16777216.0;
    if px.y == 0 {
        return 1.0 - step;
    }
    if px.y == 1 {
        return 0.5 + step;
    }
    if px.y == 2 {
        return 0.75 + step * 4096.0;
    }
    if px.y == 3 {
        return 0.99998 + step;
    }
    return 0.25 + step * 0.5;
}

@fragment
fn fs_pack(in: FsOut) -> @location(0) vec4<f32> {
    let px = vec2<i32>(in.position.xy);
    return ao_with_depth(f32(px.x) / 255.0, depth_at(px));
}

@group(0) @binding(0) var packed_tex: texture_2d<f32>;

@fragment
fn fs_check(in: FsOut) -> @location(0) vec4<f32> {
    let px = vec2<i32>(in.position.xy);
    let texel = textureLoad(packed_tex, px, 0);
    let depth = depth_at(px);
    let stored = unpack_depth(texel);
    // The far plane has no exact slot; it must still read as sky. Nor do depths below 0.5,
    // which may only round down, by less than one step.
    let near_ok = depth < 0.5 && stored <= depth && depth - stored < 1.0 / 16777216.0;
    let depth_ok = stored == depth || (depth == 1.0 && stored >= 0.99999) || near_ok;
    let ao_ok = abs(texel.r - f32(px.x) / 255.0) < 0.002;
    return vec4<f32>(f32(depth_ok), f32(ao_ok), 0.0, 1.0);
}
"#;

    #[test]
    fn a_depth_packed_beside_the_occlusion_reads_back_within_its_stated_bound() {
        // The blur weighs each occlusion texel by the depth stored next to it. Any error there
        // changes the blur, most of all at distance, where depths crowd together below 1. From
        // 0.5 up the depth must come back exactly; below, within one 2^-24 step.
        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let (w, h) = (256_u32, 5_u32);
        let formats = TargetFormats {
            samples: 1,
            ..TargetFormats::default()
        };
        let target = OffscreenTarget::new(&gpu.device, w, h, formats);
        let (_packed_tex, packed_view) =
            create_2d_attachment(&gpu.device, "test-packed", w, h, AO_RAW_FORMAT);

        let shader = gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("test-ao-depth-pack"),
                source: wgpu::ShaderSource::Wgsl(
                    format!(
                        "{FULLSCREEN_VS_WGSL}\n{}\n{TEST_WGSL}",
                        ao_depth_pack_wgsl!()
                    )
                    .into(),
                ),
            });
        let bgl = gpu
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("test-check-bgl"),
                entries: &[sampled_texture_entry(0)],
            });
        let layout = |bind_group_layouts: &[Option<&wgpu::BindGroupLayout>]| {
            gpu.device
                .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("test-pl"),
                    bind_group_layouts,
                    immediate_size: 0,
                })
        };
        let pack = create_fullscreen_pipeline(
            &gpu.device,
            "test-pack",
            &layout(&[]),
            &shader,
            "fs_pack",
            AO_RAW_FORMAT,
            None,
        );
        let check = create_fullscreen_pipeline(
            &gpu.device,
            "test-check",
            &layout(&[Some(&bgl)]),
            &shader,
            "fs_check",
            target.formats().color,
            None,
        );
        let bind_group = |view: &wgpu::TextureView| {
            gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("test-bg"),
                layout: &bgl,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(view),
                }],
            })
        };
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        for (pipeline, dst, src) in [
            (&pack, &packed_view, None),
            (&check, target.resolve_view(), Some(&packed_view)),
        ] {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("test-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: dst,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(pipeline);
            if let Some(src) = src {
                pass.set_bind_group(0, &bind_group(src), &[]);
            }
            pass.draw(0..3, 0..1);
        }
        gpu.queue.submit([enc.finish()]);

        let rgba = target.read_rgba(&gpu.device, &gpu.queue).expect("readback");
        for (i, px) in rgba.as_chunks::<4>().0.iter().enumerate() {
            let (x, y) = (i as u32 % w, i as u32 / w);
            assert_eq!(
                px[0], 255,
                "depth at ({x}, {y}) read back outside its bound"
            );
            assert_eq!(px[1], 255, "occlusion at ({x}, {y}) was disturbed");
        }
    }

    /// Separable 2-pass reference blur where every tap loads the scene depth directly instead of
    /// unpacking the 24-bit depth stored beside the occlusion texel.
    const REFERENCE_BLUR_WGSL: &str = r#"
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
};

@group(0) @binding(0) var<uniform> u: SsaoUniforms;
@group(0) @binding(2) var ao_src_tex: texture_2d<f32>;

const SPATIAL_1D: array<f32, 3> = array<f32, 3>(1.0, 0.67032, 0.20190);

fn clamp_px(px: vec2<i32>) -> vec2<i32> {
    let max_px = max(vec2<i32>(u.viewport.xy) - vec2<i32>(1), vec2<i32>(0));
    return clamp(px, vec2<i32>(0), max_px);
}

fn reconstruct_view_z(px: vec2<i32>, depth: f32) -> f32 {
    let uv = (vec2<f32>(px) + vec2<f32>(0.5)) * u.viewport.zw;
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0);
    let vz = dot(vec4<f32>(u.inv_proj[0].z, u.inv_proj[1].z, u.inv_proj[2].z, u.inv_proj[3].z), ndc);
    let vw = dot(vec4<f32>(u.inv_proj[0].w, u.inv_proj[1].w, u.inv_proj[2].w, u.inv_proj[3].w), ndc);
    return vz / max(vw, 1e-6);
}

fn reference_blur_1d(in_pos: vec2<f32>, step_dir: vec2<i32>) -> vec4<f32> {
    let ao_dims = max(vec2<i32>(textureDimensions(ao_src_tex)), vec2<i32>(1));
    let inv_ao_dims = vec2<f32>(1.0) / vec2<f32>(ao_dims);
    let max_ao_px = ao_dims - vec2<i32>(1);
    let ao_px = clamp(vec2<i32>(in_pos), vec2<i32>(0), max_ao_px);

    let c_uv = (vec2<f32>(ao_px) + vec2<f32>(0.5)) * inv_ao_dims;
    let c_depth_px = clamp_px(vec2<i32>(c_uv * u.viewport.xy));
    let d_c = load_depth(c_depth_px);
    if d_c >= 0.99999 {
        return vec4<f32>(1.0, 0.0, 0.0, 1.0);
    }

    let z_c = reconstruct_view_z(c_depth_px, d_c);
    let inv_depth_sigma = 1.0 / max(max(u.params.x * 0.15, 0.025), 0.025 * abs(z_c));

    var sum_ao = 0.0;
    var sum_w = 0.0;
    for (var delta: i32 = -2; delta <= 2; delta = delta + 1) {
        let tap_ao_px = clamp(ao_px + step_dir * delta, vec2<i32>(0), max_ao_px);
        let tap_uv = (vec2<f32>(tap_ao_px) + vec2<f32>(0.5)) * inv_ao_dims;
        let tap_depth_px = clamp_px(vec2<i32>(tap_uv * u.viewport.xy));
        let tap_d = load_depth(tap_depth_px);
        if tap_d < 0.99999 {
            let tap_ao = textureLoad(ao_src_tex, tap_ao_px, 0).r;
            let tap_z = reconstruct_view_z(tap_depth_px, tap_d);
            let w = SPATIAL_1D[abs(delta)] * exp(-abs(tap_z - z_c) * inv_depth_sigma);
            sum_ao += tap_ao * w;
            sum_w += w;
        }
    }

    let blurred = select(1.0, sum_ao / sum_w, sum_w > 1e-5);
    return vec4<f32>(blurred, 0.0, 0.0, 1.0);
}

@fragment
fn fs_reference_blur_h(in: FsOut) -> @location(0) vec4<f32> {
    return reference_blur_1d(in.position.xy, vec2<i32>(1, 0));
}

@fragment
fn fs_reference_blur_v(in: FsOut) -> @location(0) vec4<f32> {
    return reference_blur_1d(in.position.xy, vec2<i32>(0, 1));
}
"#;

    /// Red: the two blurs agree on this texel. Green: the blur darkened it. Blue: it is sky.
    const COMPARE_WGSL: &str = r#"
@group(0) @binding(0) var got_tex: texture_2d<f32>;
@group(0) @binding(1) var want_tex: texture_2d<f32>;
@group(0) @binding(2) var raw_tex: texture_2d<f32>;

@fragment
fn fs_compare(in: FsOut) -> @location(0) vec4<f32> {
    let px = vec2<i32>(in.position.xy);
    let got = textureLoad(got_tex, px, 0).r;
    let want = textureLoad(want_tex, px, 0).r;
    let sky = unpack_depth(textureLoad(raw_tex, px, 0)) >= 0.99999;
    return vec4<f32>(f32(got == want), f32(got < 0.9), f32(sky), 1.0);
}
"#;

    #[test]
    fn the_blur_matches_one_that_loads_scene_depth_at_odd_and_even_sizes_with_and_without_msaa() {
        // The SSAO pass must store, for each texel, the depth of the scene pixel the blur used to
        // load for it. A depth from a neighbouring pixel, a half-resolution size that disagrees
        // with the target's, or sky stored as geometry would each change the blur's weights.
        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        // An odd size, whose half-resolution target rounds up, and an even one, where each
        // texel centre falls on the corner of four scene pixels.
        for (w, h, ao_w, ao_h) in [(127, 65, 64, 33), (126, 66, 63, 33)] {
            assert_blur_matches_reference(&gpu, w, h, ao_w, ao_h);
        }
    }

    fn assert_blur_matches_reference(gpu: &GpuContext, w: u32, h: u32, ao_w: u32, ao_h: u32) {
        let single_sample = TargetFormats {
            samples: 1,
            ..TargetFormats::default()
        };
        let out_target = OffscreenTarget::new(&gpu.device, w, h, single_sample);
        let verdict = OffscreenTarget::new(&gpu.device, ao_w, ao_h, single_sample);

        // A floor, a back wall and a box standing on the floor, with sky to either side. Every
        // surface is far enough from the near plane for its depth to be 0.5 or more, where the
        // packing is exact, so the two blurs must agree to the bit.
        let cam = PerspectiveCamera::new(0.85, w as f32 / h as f32, 0.2, 30.0)
            .look_at(Vec3::new(0.0, 2.4, 2.4), Vec3::new(0.0, 0.15, 0.15));
        let lighting = SceneLighting {
            ambient_intensity: 0.95,
            lights: Vec::new(),
            hdr_output: true,
            ..SceneLighting::default()
        };
        let slab = |centre: Vec3, size: Vec3| {
            InstanceData::box_at(centre, size, Quat::IDENTITY, [0.88, 0.88, 0.88]).unfogged()
        };
        let instances = [
            slab(Vec3::new(0.0, -0.25, 0.9), Vec3::new(2.4, 0.5, 2.4)),
            slab(Vec3::new(0.0, 0.6, -0.25), Vec3::new(2.4, 1.2, 0.5)),
            slab(Vec3::new(0.4, 0.25, 0.9), Vec3::splat(0.5)),
        ];
        let mut atlas = ShadowAtlas::with_size(&gpu.device, 64);
        atlas.ensure_initialized(&gpu.queue);

        let compare_bgl = gpu
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("test-compare-bgl"),
                entries: &[
                    sampled_texture_entry(0),
                    sampled_texture_entry(1),
                    sampled_texture_entry(2),
                ],
            });
        let compare_shader = gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("test-compare"),
                source: wgpu::ShaderSource::Wgsl(
                    format!(
                        "{FULLSCREEN_VS_WGSL}\n{}\n{COMPARE_WGSL}",
                        ao_depth_pack_wgsl!()
                    )
                    .into(),
                ),
            });
        let pipeline_layout = |bgl: &wgpu::BindGroupLayout| {
            gpu.device
                .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("test-pl"),
                    bind_group_layouts: &[Some(bgl)],
                    immediate_size: 0,
                })
        };
        let compare = create_fullscreen_pipeline(
            &gpu.device,
            "test-compare",
            &pipeline_layout(&compare_bgl),
            &compare_shader,
            "fs_compare",
            verdict.formats().color,
            None,
        );

        for samples in [1_u32, 4_u32] {
            let mut composer = EffectComposer::with_config(
                &gpu.device,
                w,
                h,
                samples,
                PostProcessConfig::default()
                    .without_bloom()
                    .without_fxaa()
                    .with_ssao(
                        SsaoConfig::default()
                            .with_radius(0.65)
                            .with_intensity(1.8)
                            .with_half_res(true),
                    ),
            );
            let mut boxes = InstancedMeshPass::boxes(&gpu.device, composer.hdr_formats(), 4);
            boxes.upload_lit(
                &gpu.device,
                &gpu.queue,
                &cam,
                &lighting,
                atlas.dummy_view(),
                atlas.sampler(),
                &instances,
            );
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            {
                let mut hdr_pass = composer.begin_hdr(&mut enc, wgpu::Color::BLACK);
                boxes.draw(&mut hdr_pass);
            }
            composer.encode_post(&gpu.device, &gpu.queue, &mut enc, &cam, &out_target);
            gpu.queue.submit([enc.finish()]);

            // Three half-res SSAO targets (4 + 1 + 1 = 6 bytes per texel) plus the 4-mip
            // half-res linear-depth pyramid.
            assert_eq!(
                composer.estimated_post_attachment_bytes(),
                u64::from(ao_w * ao_h) * 6
                    + crate::post::ssao::ssao_depth_pyramid_bytes(ao_w, ao_h),
                "{samples}x MSAA"
            );

            // Run the 2-pass reference blur over the composer's own occlusion, depth and uniforms.
            let depth_decl = if samples > 1 {
                SSAO_DEPTH_MSAA_DECL
            } else {
                SSAO_DEPTH_1X_DECL
            };
            let ref_bgl = gpu
                .device
                .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("test-ref-blur-bgl"),
                    entries: &[
                        uniform_entry(0, wgpu::ShaderStages::FRAGMENT),
                        wgpu::BindGroupLayoutEntry {
                            binding: 1,
                            visibility: wgpu::ShaderStages::FRAGMENT,
                            ty: wgpu::BindingType::Texture {
                                sample_type: wgpu::TextureSampleType::Depth,
                                view_dimension: wgpu::TextureViewDimension::D2,
                                multisampled: samples > 1,
                            },
                            count: None,
                        },
                        sampled_texture_entry(2),
                    ],
                });
            let ref_pl = pipeline_layout(&ref_bgl);
            let reference_shader = gpu
                .device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("test-reference-blur"),
                    source: wgpu::ShaderSource::Wgsl(
                        format!("{FULLSCREEN_VS_WGSL}\n{depth_decl}\n{REFERENCE_BLUR_WGSL}").into(),
                    ),
                });
            let reference_h = create_fullscreen_pipeline(
                &gpu.device,
                "test-reference-blur-h",
                &ref_pl,
                &reference_shader,
                "fs_reference_blur_h",
                AO_COLOR_FORMAT,
                None,
            );
            let reference_v = create_fullscreen_pipeline(
                &gpu.device,
                "test-reference-blur-v",
                &ref_pl,
                &reference_shader,
                "fs_reference_blur_v",
                AO_COLOR_FORMAT,
                None,
            );
            let (_want_temp_tex, want_temp_view) =
                create_2d_attachment(&gpu.device, "test-want-h", ao_w, ao_h, AO_COLOR_FORMAT);
            let (_want_tex, want_view) =
                create_2d_attachment(&gpu.device, "test-want", ao_w, ao_h, AO_COLOR_FORMAT);
            let ssao = composer.attachments.ssao.as_ref().expect("SSAO targets");
            assert_eq!((ssao.width, ssao.height), (ao_w, ao_h));
            let hdr_depth = composer.hdr_target.depth_view().expect("hdr depth");
            fn texture(binding: u32, view: &wgpu::TextureView) -> wgpu::BindGroupEntry<'_> {
                wgpu::BindGroupEntry {
                    binding,
                    resource: wgpu::BindingResource::TextureView(view),
                }
            }
            let ref_h_bg = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("test-ref-h-bg"),
                layout: &ref_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: composer.ssao_uniform_buf.as_entire_binding(),
                    },
                    texture(1, hdr_depth),
                    texture(2, &ssao.ao_raw_view),
                ],
            });
            let ref_v_bg = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("test-ref-v-bg"),
                layout: &ref_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: composer.ssao_uniform_buf.as_entire_binding(),
                    },
                    texture(1, hdr_depth),
                    texture(2, &want_temp_view),
                ],
            });
            let compare_bg = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("test-compare-bg"),
                layout: &compare_bgl,
                entries: &[
                    texture(0, &ssao.ao_blur_view),
                    texture(1, &want_view),
                    texture(2, &ssao.ao_raw_view),
                ],
            });

            let mut enc = gpu.device.create_command_encoder(&Default::default());
            for (pipeline, dst, bind_group) in [
                (&reference_h, &want_temp_view, &ref_h_bg),
                (&reference_v, &want_view, &ref_v_bg),
                (&compare, verdict.resolve_view(), &compare_bg),
            ] {
                let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("test-pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: dst,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, bind_group, &[]);
                pass.draw(0..3, 0..1);
            }
            gpu.queue.submit([enc.finish()]);

            let rgba = verdict
                .read_rgba(&gpu.device, &gpu.queue)
                .expect("readback");
            let (mut darkened, mut sky) = (0, 0);
            for (i, px) in rgba.as_chunks::<4>().0.iter().enumerate() {
                let (x, y) = (i as u32 % ao_w, i as u32 / ao_w);
                assert_eq!(
                    px[0], 255,
                    "{w}x{h} at {samples}x MSAA: the blur at ({x}, {y}) differs from the reference"
                );
                darkened += u32::from(px[1] == 255);
                sky += u32::from(px[2] == 255);
            }
            // The comparison means something only with occlusion to blur and sky to skip.
            assert!(darkened > 20, "{samples}x MSAA: {darkened} darkened texels");
            assert!(sky > 20, "{samples}x MSAA: {sky} sky texels");
        }
    }
}
