//! Half-precision (`enable f16;`) WGSL variants for Dual-Kawase HDR bloom prefilter, wide
//! upscaling prefilter, downsample, and tent upsample (`wgpu::Features::SHADER_F16`).
//!
//! Keeps all texture UVs and texel steps in full `f32` while evaluating Karis-weighted soft
//! thresholding and Dual-Kawase color taps in `f16` (`vec3<f16>` / `vec4<f16>`). Pre-multiplying
//! `g * karis_weight(g)` bounds every prefilter channel to `<= 13.86h`, preventing `f16` overflow
//! across the full `Rgba16Float` range.

pub(in crate::post) const BLOOM_F16_WGSL: &str = r#"enable f16;

struct FsOut {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_fullscreen(@builtin(vertex_index) vi: u32) -> FsOut {
    let x = f32((vi << 1u) & 2u);
    let y = f32(vi & 2u);
    var out: FsOut;
    out.position = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    out.uv = vec2<f32>(x, y);
    return out;
}

struct BloomUniforms {
    texel_threshold: vec4<f32>,
    params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: BloomUniforms;
@group(0) @binding(1) var lin_sampler: sampler;
@group(0) @binding(2) var src_tex: texture_2d<f32>;

struct ThresholdParamsH {
    th: f16,
    th_minus_k: f16,
    two_k: f16,
    inv_four_k: f16,
};

fn make_threshold_params_h(th_f: f32, knee_f: f32) -> ThresholdParamsH {
    let k = clamp(knee_f, 1e-3, 16384.0);
    let th = clamp(th_f, 0.0, 32768.0);
    return ThresholdParamsH(
        f16(th),
        f16(th - k),
        f16(min(2.0 * k, 32768.0)),
        f16(0.25 / k),
    );
}

fn prefilter_weighted_h(raw: vec3<f32>, tp: ThresholdParamsH) -> vec4<f16> {
    let safe_c = vec3<f16>(clamp(raw, vec3<f32>(0.0), vec3<f32>(16384.0)));
    let br = max(safe_c.r, max(safe_c.g, safe_c.b));
    let soft = clamp(br - tp.th_minus_k, 0.0h, tp.two_k);
    let soft_term = (soft * tp.inv_four_k) * soft;
    let contrib = max(max(soft_term, br - tp.th), 0.0h) / max(br, 1e-4h);
    let g = safe_c * contrib;
    let luma = dot(g, vec3<f16>(0.2126h, 0.7152h, 0.0722h));
    let kw = 1.0h / (1.0h + max(luma, 0.0h));
    return vec4<f16>(g * kw, kw);
}

fn clamp_hdr3_h(raw: vec3<f32>) -> vec3<f16> {
    return max(vec3<f16>(raw), vec3<f16>(0.0h));
}

@fragment
fn fs_bloom_prefilter(in: FsOut) -> @location(0) vec4<f32> {
    let dt = u.texel_threshold.xy;
    let uv = in.uv;
    let tp = make_threshold_params_h(u.texel_threshold.z, u.texel_threshold.w);

    let s0 = textureSampleLevel(src_tex, lin_sampler, uv, 0.0).rgb;
    let s1 = textureSampleLevel(src_tex, lin_sampler, uv + vec2<f32>(-dt.x, -dt.y), 0.0).rgb;
    let s2 = textureSampleLevel(src_tex, lin_sampler, uv + vec2<f32>( dt.x, -dt.y), 0.0).rgb;
    let s3 = textureSampleLevel(src_tex, lin_sampler, uv + vec2<f32>(-dt.x,  dt.y), 0.0).rgb;
    let s4 = textureSampleLevel(src_tex, lin_sampler, uv + vec2<f32>( dt.x,  dt.y), 0.0).rgb;

    let t0 = prefilter_weighted_h(s0, tp);
    let t1 = prefilter_weighted_h(s1, tp);
    let t2 = prefilter_weighted_h(s2, tp);
    let t3 = prefilter_weighted_h(s3, tp);
    let t4 = prefilter_weighted_h(s4, tp);

    let acc = t0 * 0.5h + (t1 + t2 + t3 + t4) * 0.125h;
    let out_rgb = vec3<f32>(acc.rgb) / max(f32(acc.w), 1e-5);
    return vec4<f32>(max(out_rgb, vec3<f32>(0.0)), 1.0);
}

@fragment
fn fs_bloom_downsample(in: FsOut) -> @location(0) vec4<f32> {
    let dt = u.texel_threshold.xy;
    let uv = in.uv;

    let c0 = clamp_hdr3_h(textureSampleLevel(src_tex, lin_sampler, uv, 0.0).rgb);
    let c1 = clamp_hdr3_h(textureSampleLevel(src_tex, lin_sampler, uv + vec2<f32>(-dt.x, -dt.y), 0.0).rgb);
    let c2 = clamp_hdr3_h(textureSampleLevel(src_tex, lin_sampler, uv + vec2<f32>( dt.x, -dt.y), 0.0).rgb);
    let c3 = clamp_hdr3_h(textureSampleLevel(src_tex, lin_sampler, uv + vec2<f32>(-dt.x,  dt.y), 0.0).rgb);
    let c4 = clamp_hdr3_h(textureSampleLevel(src_tex, lin_sampler, uv + vec2<f32>( dt.x,  dt.y), 0.0).rgb);

    let out_rgb = c0 * 0.5h + c1 * 0.125h + c2 * 0.125h + c3 * 0.125h + c4 * 0.125h;
    return vec4<f32>(vec3<f32>(out_rgb), 1.0);
}

@fragment
fn fs_bloom_upsample(in: FsOut) -> @location(0) vec4<f32> {
    let d = u.texel_threshold.xy * max(u.params.x, 0.1);
    let hd = d * 0.5;
    let uv = in.uv;

    let s0 = clamp_hdr3_h(textureSampleLevel(src_tex, lin_sampler, uv + vec2<f32>(-d.x,  0.0), 0.0).rgb);
    let s1 = clamp_hdr3_h(textureSampleLevel(src_tex, lin_sampler, uv + vec2<f32>( d.x,  0.0), 0.0).rgb);
    let s2 = clamp_hdr3_h(textureSampleLevel(src_tex, lin_sampler, uv + vec2<f32>( 0.0, -d.y), 0.0).rgb);
    let s3 = clamp_hdr3_h(textureSampleLevel(src_tex, lin_sampler, uv + vec2<f32>( 0.0,  d.y), 0.0).rgb);

    let s4 = clamp_hdr3_h(textureSampleLevel(src_tex, lin_sampler, uv + vec2<f32>(-hd.x, -hd.y), 0.0).rgb);
    let s5 = clamp_hdr3_h(textureSampleLevel(src_tex, lin_sampler, uv + vec2<f32>( hd.x, -hd.y), 0.0).rgb);
    let s6 = clamp_hdr3_h(textureSampleLevel(src_tex, lin_sampler, uv + vec2<f32>(-hd.x,  hd.y), 0.0).rgb);
    let s7 = clamp_hdr3_h(textureSampleLevel(src_tex, lin_sampler, uv + vec2<f32>( hd.x,  hd.y), 0.0).rgb);

    let w1 = f16(clamp(u.params.y, 0.0, 2.0) * (1.0 / 12.0));
    let w2 = w1 * 2.0h;
    let tent = s0 * w1 + s1 * w1 + s2 * w1 + s3 * w1 + s4 * w2 + s5 * w2 + s6 * w2 + s7 * w2;
    return vec4<f32>(vec3<f32>(max(tent, vec3<f16>(0.0h))), 1.0);
}
"#;

/// Appended to [`BLOOM_F16_WGSL`] (which already begins with `enable f16;`).
pub(in crate::post) const BLOOM_WIDE_PREFILTER_F16_WGSL: &str = r#"
fn prefilter_tap_h(uv: vec2<f32>, tp: ThresholdParamsH) -> vec4<f16> {
    return prefilter_weighted_h(textureSampleLevel(src_tex, lin_sampler, uv, 0.0).rgb, tp);
}

fn karis_mix5_h(c: vec4<f16>, k0: vec4<f16>, k1: vec4<f16>, k2: vec4<f16>, k3: vec4<f16>) -> vec3<f16> {
    let acc = c * 0.5h + (k0 + k1 + k2 + k3) * 0.125h;
    return max(acc.rgb / max(acc.w, 6.2e-5h), vec3<f16>(0.0h));
}

fn prefilter_at_h(uv: vec2<f32>, dt: vec2<f32>, tp: ThresholdParamsH) -> vec3<f16> {
    let r_c = textureSampleLevel(src_tex, lin_sampler, uv, 0.0).rgb;
    let r_0 = textureSampleLevel(src_tex, lin_sampler, uv + vec2<f32>(-dt.x, -dt.y), 0.0).rgb;
    let r_1 = textureSampleLevel(src_tex, lin_sampler, uv + vec2<f32>( dt.x, -dt.y), 0.0).rgb;
    let r_2 = textureSampleLevel(src_tex, lin_sampler, uv + vec2<f32>(-dt.x,  dt.y), 0.0).rgb;
    let r_3 = textureSampleLevel(src_tex, lin_sampler, uv + vec2<f32>( dt.x,  dt.y), 0.0).rgb;
    return karis_mix5_h(
        prefilter_weighted_h(r_c, tp),
        prefilter_weighted_h(r_0, tp),
        prefilter_weighted_h(r_1, tp),
        prefilter_weighted_h(r_2, tp),
        prefilter_weighted_h(r_3, tp),
    );
}

@fragment
fn fs_bloom_prefilter_wide(in: FsOut) -> @location(0) vec4<f32> {
    let dt = u.texel_threshold.xy;
    let tp = make_threshold_params_h(u.texel_threshold.z, u.texel_threshold.w);
    let n = max(i32(u.params.z), 1);
    if n == 2 {
        let uv = in.uv;
        let dt2 = dt * 2.0;
        let r_a00 = textureSampleLevel(src_tex, lin_sampler, uv + vec2<f32>(-dt2.x, -dt2.y), 0.0).rgb;
        let r_a10 = textureSampleLevel(src_tex, lin_sampler, uv + vec2<f32>(   0.0, -dt2.y), 0.0).rgb;
        let r_a20 = textureSampleLevel(src_tex, lin_sampler, uv + vec2<f32>( dt2.x, -dt2.y), 0.0).rgb;
        let r_a01 = textureSampleLevel(src_tex, lin_sampler, uv + vec2<f32>(-dt2.x,    0.0), 0.0).rgb;
        let r_a11 = textureSampleLevel(src_tex, lin_sampler, uv, 0.0).rgb;
        let r_a21 = textureSampleLevel(src_tex, lin_sampler, uv + vec2<f32>( dt2.x,    0.0), 0.0).rgb;
        let r_a02 = textureSampleLevel(src_tex, lin_sampler, uv + vec2<f32>(-dt2.x,  dt2.y), 0.0).rgb;
        let r_a12 = textureSampleLevel(src_tex, lin_sampler, uv + vec2<f32>(   0.0,  dt2.y), 0.0).rgb;
        let r_a22 = textureSampleLevel(src_tex, lin_sampler, uv + vec2<f32>( dt2.x,  dt2.y), 0.0).rgb;
        let r_b00 = textureSampleLevel(src_tex, lin_sampler, uv + vec2<f32>(-dt.x, -dt.y), 0.0).rgb;
        let r_b10 = textureSampleLevel(src_tex, lin_sampler, uv + vec2<f32>( dt.x, -dt.y), 0.0).rgb;
        let r_b01 = textureSampleLevel(src_tex, lin_sampler, uv + vec2<f32>(-dt.x,  dt.y), 0.0).rgb;
        let r_b11 = textureSampleLevel(src_tex, lin_sampler, uv + vec2<f32>( dt.x,  dt.y), 0.0).rgb;

        let a00 = prefilter_weighted_h(r_a00, tp);
        let a10 = prefilter_weighted_h(r_a10, tp);
        let a20 = prefilter_weighted_h(r_a20, tp);
        let a01 = prefilter_weighted_h(r_a01, tp);
        let a11 = prefilter_weighted_h(r_a11, tp);
        let a21 = prefilter_weighted_h(r_a21, tp);
        let a02 = prefilter_weighted_h(r_a02, tp);
        let a12 = prefilter_weighted_h(r_a12, tp);
        let a22 = prefilter_weighted_h(r_a22, tp);
        let b00 = prefilter_weighted_h(r_b00, tp);
        let b10 = prefilter_weighted_h(r_b10, tp);
        let b01 = prefilter_weighted_h(r_b01, tp);
        let b11 = prefilter_weighted_h(r_b11, tp);

        let s00 = karis_mix5_h(b00, a00, a10, a01, a11);
        let s10 = karis_mix5_h(b10, a10, a20, a11, a21);
        let s01 = karis_mix5_h(b01, a01, a11, a02, a12);
        let s11 = karis_mix5_h(b11, a11, a21, a12, a22);
        let out_h = s00 * 0.25h + s10 * 0.25h + s01 * 0.25h + s11 * 0.25h;
        return vec4<f32>(vec3<f32>(out_h), 1.0);
    }

    let first = 2.0 * dt;
    let corner = in.uv - 0.5 * f32(n) * first;
    var sum = vec3<f32>(0.0);
    for (var y = 0; y < n; y = y + 1) {
        for (var x = 0; x < n; x = x + 1) {
            let tap_uv = corner + (vec2<f32>(f32(x), f32(y)) + 0.5) * first;
            sum = sum + vec3<f32>(prefilter_at_h(tap_uv, dt, tp));
        }
    }
    return vec4<f32>(sum / f32(n * n), 1.0);
}
"#;
