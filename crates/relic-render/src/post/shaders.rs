//! WGSL shaders for [`super::EffectComposer`] (outline mask & overlay, SSAO + bilateral blur,
//! dual-filter HDR bloom, ACES/AgX/Reinhard tone-mapping composite, and FXAA 3.11).

pub(super) const OUTLINE_MASK_INSTANCED_WGSL: &str = r#"
struct CameraUniforms {
    view_proj: mat4x4<f32>,
};

@group(0) @binding(0) var<uniform> cam: CameraUniforms;

struct VertIn {
    @location(0) pos: vec3<f32>,
    @location(3) inst_pos_emissive: vec4<f32>,
    @location(4) inst_scale_fog: vec4<f32>,
    @location(5) inst_rot: vec4<f32>,
};

fn quat_rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

@vertex
fn vs_mask(v: VertIn) -> @builtin(position) vec4<f32> {
    let scaled = v.pos * v.inst_scale_fog.xyz;
    let world_pos = v.inst_pos_emissive.xyz + quat_rotate(v.inst_rot, scaled);
    return cam.view_proj * vec4<f32>(world_pos, 1.0);
}

@fragment
fn fs_mask() -> @location(0) vec4<f32> {
    return vec4<f32>(1.0, 0.0, 0.0, 1.0);
}
"#;

pub(super) const OUTLINE_MASK_SKINNED_WGSL: &str = r#"
struct CameraUniforms {
    view_proj: mat4x4<f32>,
};

struct SkinnedDrawUniforms {
    joints: array<mat4x4<f32>, 64>,
    color_metallic: vec4<f32>,
    material_params: vec4<f32>,
    emissive_fog_shadow: vec4<f32>,
    uv_transform: vec4<f32>,
    physical_params: vec4<f32>,
    sheen_params: vec4<f32>,
    extra_params: vec4<f32>,
    volume_iridescence: vec4<f32>,
    aniso_film: vec4<f32>,
};

@group(0) @binding(0) var<uniform> cam: CameraUniforms;
@group(1) @binding(0) var<uniform> skin: SkinnedDrawUniforms;

struct VertIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) joints: vec4<u32>,
    @location(4) weights: vec4<f32>,
};

@vertex
fn vs_skin_mask(v: VertIn) -> @builtin(position) vec4<f32> {
    let j = min(v.joints, vec4<u32>(63u));
    let w_sum = v.weights.x + v.weights.y + v.weights.z + v.weights.w;
    let w = select(vec4<f32>(1.0, 0.0, 0.0, 0.0), v.weights / w_sum, w_sum > 1e-6);
    let skin_mat = w.x * skin.joints[j.x]
        + w.y * skin.joints[j.y]
        + w.z * skin.joints[j.z]
        + w.w * skin.joints[j.w];
    let world_pos = (skin_mat * vec4<f32>(v.pos, 1.0)).xyz;
    return cam.view_proj * vec4<f32>(world_pos, 1.0);
}

@fragment
fn fs_skin_mask() -> @location(0) vec4<f32> {
    return vec4<f32>(1.0, 0.0, 0.0, 1.0);
}
"#;

pub(super) const OUTLINE_OVERLAY_BODY_WGSL: &str = r#"
struct OutlineUniforms {
    color_occluded: vec4<f32>,
    params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: OutlineUniforms;
@group(0) @binding(2) var outline_span_tex: texture_2d<f32>;
@group(0) @binding(3) var outline_depth_tex: texture_depth_2d;

fn clamp_px(px: vec2<i32>) -> vec2<i32> {
    let max_px = max(vec2<i32>(u.params.xy) - vec2<i32>(1), vec2<i32>(0));
    return clamp(px, vec2<i32>(0), max_px);
}

// Horizontal offset to the nearest mask pixel in the row of `px`, as written by the span pass:
// `0` when there is none in reach, otherwise the offset plus `SPAN_BIAS`.
fn load_span(px: vec2<i32>) -> i32 {
    return i32(textureLoad(outline_span_tex, px, 0).r * 255.0 + 0.5);
}

@fragment
fn fs_outline(in: FsOut) -> @location(0) vec4<f32> {
    let px = clamp_px(vec2<i32>(in.uv * u.params.xy));
    if load_span(px) == SPAN_BIAS {
        discard;
    }

    let thickness = clamp(u.params.z, 0.5, 8.0);
    let max_edge = thickness + 0.6;
    let max_dist2 = max_edge * max_edge;
    let search_r = i32(max_edge);
    var min_dist2 = max_dist2;
    var nearest_px = px;

    // The nearest mask pixel overall is the nearest one of some row, so one span per row in
    // reach is enough. Rows are visited top to bottom and only a strictly nearer pixel replaces
    // the current one.
    for (var dy: i32 = -search_r; dy <= search_r; dy = dy + 1) {
        let dy2 = dy * dy;
        if f32(dy2) >= min_dist2 {
            continue;
        }
        let span = load_span(clamp_px(px + vec2<i32>(0, dy)));
        if span == 0 {
            continue;
        }
        let dx = span - SPAN_BIAS;
        let d2 = f32(dx * dx + dy2);
        if d2 < min_dist2 {
            min_dist2 = d2;
            nearest_px = clamp_px(px + vec2<i32>(dx, dy));
        }
    }

    if min_dist2 >= max_dist2 {
        discard;
    }

    let min_dist = sqrt(min_dist2);
    let ring_aa = 1.0 - smoothstep(max(thickness - 0.5, 0.0), max_edge, min_dist);
    if ring_aa <= 1e-3 {
        discard;
    }

    let mask_depth = textureLoad(outline_depth_tex, nearest_px, 0);
    let scene_depth = load_depth(px);
    let is_occluded = scene_depth + 0.0025 < mask_depth;
    let vis_opacity = select(1.0, clamp(u.color_occluded.w, 0.0, 1.0), is_occluded);
    let out_alpha = ring_aa * vis_opacity;
    if out_alpha <= 1e-3 {
        discard;
    }

    return vec4<f32>(max(u.color_occluded.rgb, vec3<f32>(0.0)), out_alpha);
}
"#;

pub(super) const FULLSCREEN_VS_WGSL: &str = r#"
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
"#;

pub(super) const SSAO_DEPTH_1X_DECL: &str = r#"
@group(0) @binding(1) var depth_tex: texture_depth_2d;

fn load_depth(px: vec2<i32>) -> f32 {
    return textureLoad(depth_tex, px, 0);
}
"#;

pub(super) const SSAO_DEPTH_MSAA_DECL: &str = r#"
@group(0) @binding(1) var depth_tex: texture_depth_multisampled_2d;

fn load_depth(px: vec2<i32>) -> f32 {
    return textureLoad(depth_tex, px, 0);
}
"#;

pub(super) const SSAO_BODY_WGSL: &str = r#"
struct SsaoUniforms {
    proj: mat4x4<f32>,
    inv_proj: mat4x4<f32>,
    viewport: vec4<f32>,
    params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: SsaoUniforms;

const KERNEL: array<vec3<f32>, 16> = array<vec3<f32>, 16>(
    vec3<f32>( 0.038,  0.022, 0.125),
    vec3<f32>(-0.062,  0.048, 0.140),
    vec3<f32>( 0.045, -0.095, 0.165),
    vec3<f32>(-0.125, -0.055, 0.185),
    vec3<f32>( 0.165,  0.092, 0.210),
    vec3<f32>(-0.088,  0.205, 0.235),
    vec3<f32>(-0.245,  0.042, 0.260),
    vec3<f32>( 0.195, -0.210, 0.280),
    vec3<f32>( 0.055,  0.345, 0.310),
    vec3<f32>(-0.315, -0.225, 0.340),
    vec3<f32>( 0.415,  0.085, 0.370),
    vec3<f32>(-0.165,  0.465, 0.405),
    vec3<f32>( 0.355, -0.440, 0.440),
    vec3<f32>(-0.560,  0.145, 0.480),
    vec3<f32>( 0.220,  0.640, 0.540),
    vec3<f32>(-0.460, -0.590, 0.620),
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
fn fs_ssao(in: FsOut) -> @location(0) vec4<f32> {
    let ao_px = vec2<i32>(in.position.xy);
    let px = clamp_px(vec2<i32>(in.uv * u.viewport.xy));
    let d_c = load_depth(px);
    if d_c >= 0.99999 {
        return vec4<f32>(1.0, 0.0, 0.0, 1.0);
    }

    let p_c = reconstruct_view_pos(px_to_uv(px), d_c);

    // Reconstruct view-space normal using minimum-depth-delta neighbors so silhouettes
    // never pick background depth jumps and never produce dark halo outlines.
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
    // Note: `px_u` (`y - 1`) is HIGHER on screen (+Y in view space); `px_d` (`y + 1`) is LOWER (-Y).
    let dp_dy = select(p_c - p_d, p_u - p_c, abs(d_u - d_c) < abs(d_c - d_d));

    let raw_n = cross(dp_dx, dp_dy);
    let n_len2 = dot(raw_n, raw_n);
    if n_len2 <= 1e-12 {
        return vec4<f32>(1.0, 0.0, 0.0, 1.0);
    }
    let n = raw_n * inverseSqrt(n_len2);

    // Deterministic per-pixel Interleaved Gradient Noise (IGN) tangent-plane rotation.
    let ign = fract(52.9829189 * fract(0.06711056 * f32(ao_px.x) + 0.00583715 * f32(ao_px.y)));
    let angle = ign * 6.2831853;
    let ca = cos(angle);
    let sa = sin(angle);

    let ref_up = select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(0.0, 1.0, 0.0), abs(n.z) > 0.9);
    let t0 = normalize(cross(ref_up, n));
    let b0 = cross(n, t0);
    let tangent = t0 * ca + b0 * sa;
    let bitangent = -t0 * sa + b0 * ca;

    let radius = max(u.params.x, 0.01);
    let bias = max(u.params.y, 0.0);
    let intensity = max(u.params.z, 0.0);

    var occlusion = 0.0;
    for (var i: u32 = 0u; i < 16u; i = i + 1u) {
        let k = KERNEL[i];
        let sample_pos = p_c + (tangent * k.x + bitangent * k.y + n * k.z) * radius;
        let clip = u.proj * vec4<f32>(sample_pos, 1.0);
        if clip.w > 1e-5 {
            let ndc = clip.xyz / clip.w;
            let s_uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
            if s_uv.x >= 0.0 && s_uv.x <= 1.0 && s_uv.y >= 0.0 && s_uv.y <= 1.0 {
                let s_px = clamp_px(vec2<i32>(s_uv * u.viewport.xy));
                let s_depth = load_depth(s_px);
                if s_depth < 0.99999 {
                    let actual_z = reconstruct_view_z_uv(px_to_uv(s_px), s_depth);
                    let dist = abs(p_c.z - actual_z);
                    let range_check = smoothstep(0.0, 1.0, radius / max(dist, 1e-4));
                    if actual_z >= sample_pos.z + bias {
                        occlusion += range_check;
                    }
                }
            }
        }
    }

    let ao = clamp(1.0 - (occlusion / 16.0) * intensity, 0.0, 1.0);
    return vec4<f32>(ao, 0.0, 0.0, 1.0);
}
"#;

pub(super) const SSAO_BLUR_BODY_WGSL: &str = r#"
struct SsaoUniforms {
    proj: mat4x4<f32>,
    inv_proj: mat4x4<f32>,
    viewport: vec4<f32>,
    params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: SsaoUniforms;
@group(0) @binding(2) var ao_raw_tex: texture_2d<f32>;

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

@fragment
fn fs_ssao_blur(in: FsOut) -> @location(0) vec4<f32> {
    let ao_dims = max(vec2<i32>(textureDimensions(ao_raw_tex)), vec2<i32>(1));
    let inv_ao_dims = vec2<f32>(1.0) / vec2<f32>(ao_dims);
    let max_ao_px = ao_dims - vec2<i32>(1);
    let ao_px = clamp(vec2<i32>(in.position.xy), vec2<i32>(0), max_ao_px);

    let c_uv = (vec2<f32>(ao_px) + vec2<f32>(0.5)) * inv_ao_dims;
    let c_depth_px = clamp_px(vec2<i32>(c_uv * u.viewport.xy));
    let d_c = load_depth(c_depth_px);
    if d_c >= 0.99999 {
        return vec4<f32>(1.0, 0.0, 0.0, 1.0);
    }

    let z_c = reconstruct_view_z(c_depth_px, d_c);
    let inv_depth_sigma = 1.0 / max(u.params.x * 0.15, 0.025);

    var sum_ao = 0.0;
    var sum_w = 0.0;
    for (var dy: i32 = -2; dy <= 2; dy = dy + 1) {
        let wy = SPATIAL_1D[abs(dy)];
        for (var dx: i32 = -2; dx <= 2; dx = dx + 1) {
            let tap_ao_px = clamp(ao_px + vec2<i32>(dx, dy), vec2<i32>(0), max_ao_px);
            let tap_uv = (vec2<f32>(tap_ao_px) + vec2<f32>(0.5)) * inv_ao_dims;
            let tap_depth_px = clamp_px(vec2<i32>(tap_uv * u.viewport.xy));
            let tap_d = load_depth(tap_depth_px);
            if tap_d < 0.99999 {
                let tap_ao = textureLoad(ao_raw_tex, tap_ao_px, 0).r;
                let tap_z = reconstruct_view_z(tap_depth_px, tap_d);
                let w_spatial = SPATIAL_1D[abs(dx)] * wy;
                let w_depth = exp(-abs(tap_z - z_c) * inv_depth_sigma);
                let w = w_spatial * w_depth;
                sum_ao += tap_ao * w;
                sum_w += w;
            }
        }
    }

    let blurred = select(1.0, sum_ao / sum_w, sum_w > 1e-5);
    return vec4<f32>(blurred, 0.0, 0.0, 1.0);
}
"#;

pub(super) const BLOOM_WGSL: &str = r#"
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

fn soft_threshold(c: vec3<f32>, threshold: f32, knee: f32) -> vec3<f32> {
    let safe_c = max(c, vec3<f32>(0.0));
    let br = max(safe_c.r, max(safe_c.g, safe_c.b));
    let k = max(knee, 1e-4);
    let soft = clamp(br - threshold + k, 0.0, 2.0 * k);
    let soft_term = (soft * soft) / (4.0 * k);
    let contrib = max(soft_term, br - threshold) / max(br, 1e-4);
    return safe_c * max(contrib, 0.0);
}

fn karis_weight(c: vec3<f32>) -> f32 {
    let luma = dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
    return 1.0 / (1.0 + max(luma, 0.0));
}

@fragment
fn fs_bloom_prefilter(in: FsOut) -> @location(0) vec4<f32> {
    let dt = u.texel_threshold.xy;
    let uv = in.uv;

    // All 13 Jimenez taps unconditionally in uniform control flow.
    let a = textureSample(src_tex, lin_sampler, uv + vec2<f32>(-1.0, -1.0) * dt).rgb;
    let b = textureSample(src_tex, lin_sampler, uv + vec2<f32>( 1.0, -1.0) * dt).rgb;
    let c = textureSample(src_tex, lin_sampler, uv + vec2<f32>(-1.0,  1.0) * dt).rgb;
    let d = textureSample(src_tex, lin_sampler, uv + vec2<f32>( 1.0,  1.0) * dt).rgb;

    let e = textureSample(src_tex, lin_sampler, uv + vec2<f32>(-2.0, -2.0) * dt).rgb;
    let f = textureSample(src_tex, lin_sampler, uv + vec2<f32>( 2.0, -2.0) * dt).rgb;
    let g = textureSample(src_tex, lin_sampler, uv + vec2<f32>(-2.0,  2.0) * dt).rgb;
    let h = textureSample(src_tex, lin_sampler, uv + vec2<f32>( 2.0,  2.0) * dt).rgb;

    let i = textureSample(src_tex, lin_sampler, uv + vec2<f32>( 0.0, -2.0) * dt).rgb;
    let j = textureSample(src_tex, lin_sampler, uv + vec2<f32>(-2.0,  0.0) * dt).rgb;
    let k = textureSample(src_tex, lin_sampler, uv + vec2<f32>( 2.0,  0.0) * dt).rgb;
    let l = textureSample(src_tex, lin_sampler, uv + vec2<f32>( 0.0,  2.0) * dt).rgb;
    let m = textureSample(src_tex, lin_sampler, uv).rgb;

    let th = u.texel_threshold.z;
    let kn = u.texel_threshold.w;

    let g0 = soft_threshold((a + b + c + d) * 0.25, th, kn);
    let g1 = soft_threshold((e + i + j + m) * 0.25, th, kn);
    let g2 = soft_threshold((i + f + m + k) * 0.25, th, kn);
    let g3 = soft_threshold((j + m + g + l) * 0.25, th, kn);
    let g4 = soft_threshold((m + k + l + h) * 0.25, th, kn);

    let w0 = karis_weight(g0) * 0.5;
    let w1 = karis_weight(g1) * 0.125;
    let w2 = karis_weight(g2) * 0.125;
    let w3 = karis_weight(g3) * 0.125;
    let w4 = karis_weight(g4) * 0.125;
    let w_sum = max(w0 + w1 + w2 + w3 + w4, 1e-5);

    let out_rgb = (g0 * w0 + g1 * w1 + g2 * w2 + g3 * w3 + g4 * w4) / w_sum;
    return vec4<f32>(max(out_rgb, vec3<f32>(0.0)), 1.0);
}

@fragment
fn fs_bloom_downsample(in: FsOut) -> @location(0) vec4<f32> {
    let dt = u.texel_threshold.xy;
    let uv = in.uv;

    let a = max(textureSample(src_tex, lin_sampler, uv + vec2<f32>(-1.0, -1.0) * dt).rgb, vec3<f32>(0.0));
    let b = max(textureSample(src_tex, lin_sampler, uv + vec2<f32>( 1.0, -1.0) * dt).rgb, vec3<f32>(0.0));
    let c = max(textureSample(src_tex, lin_sampler, uv + vec2<f32>(-1.0,  1.0) * dt).rgb, vec3<f32>(0.0));
    let d = max(textureSample(src_tex, lin_sampler, uv + vec2<f32>( 1.0,  1.0) * dt).rgb, vec3<f32>(0.0));

    let e = max(textureSample(src_tex, lin_sampler, uv + vec2<f32>(-2.0, -2.0) * dt).rgb, vec3<f32>(0.0));
    let f = max(textureSample(src_tex, lin_sampler, uv + vec2<f32>( 2.0, -2.0) * dt).rgb, vec3<f32>(0.0));
    let g = max(textureSample(src_tex, lin_sampler, uv + vec2<f32>(-2.0,  2.0) * dt).rgb, vec3<f32>(0.0));
    let h = max(textureSample(src_tex, lin_sampler, uv + vec2<f32>( 2.0,  2.0) * dt).rgb, vec3<f32>(0.0));

    let i = max(textureSample(src_tex, lin_sampler, uv + vec2<f32>( 0.0, -2.0) * dt).rgb, vec3<f32>(0.0));
    let j = max(textureSample(src_tex, lin_sampler, uv + vec2<f32>(-2.0,  0.0) * dt).rgb, vec3<f32>(0.0));
    let k = max(textureSample(src_tex, lin_sampler, uv + vec2<f32>( 2.0,  0.0) * dt).rgb, vec3<f32>(0.0));
    let l = max(textureSample(src_tex, lin_sampler, uv + vec2<f32>( 0.0,  2.0) * dt).rgb, vec3<f32>(0.0));
    let m = max(textureSample(src_tex, lin_sampler, uv).rgb, vec3<f32>(0.0));

    let g0 = (a + b + c + d) * 0.25;
    let g1 = (e + i + j + m) * 0.25;
    let g2 = (i + f + m + k) * 0.25;
    let g3 = (j + m + g + l) * 0.25;
    let g4 = (m + k + l + h) * 0.25;

    let out_rgb = g0 * 0.5 + (g1 + g2 + g3 + g4) * 0.125;
    return vec4<f32>(out_rgb, 1.0);
}

@fragment
fn fs_bloom_upsample(in: FsOut) -> @location(0) vec4<f32> {
    let d = u.texel_threshold.xy * max(u.params.x, 0.1);
    let uv = in.uv;

    // 9-tap 3x3 tent filter ([1, 2, 1; 2, 4, 2; 1, 2, 1] / 16).
    let s0 = textureSample(src_tex, lin_sampler, uv + vec2<f32>(-d.x, -d.y)).rgb;
    let s1 = textureSample(src_tex, lin_sampler, uv + vec2<f32>( 0.0, -d.y)).rgb * 2.0;
    let s2 = textureSample(src_tex, lin_sampler, uv + vec2<f32>( d.x, -d.y)).rgb;
    let s3 = textureSample(src_tex, lin_sampler, uv + vec2<f32>(-d.x,  0.0)).rgb * 2.0;
    let s4 = textureSample(src_tex, lin_sampler, uv).rgb * 4.0;
    let s5 = textureSample(src_tex, lin_sampler, uv + vec2<f32>( d.x,  0.0)).rgb * 2.0;
    let s6 = textureSample(src_tex, lin_sampler, uv + vec2<f32>(-d.x,  d.y)).rgb;
    let s7 = textureSample(src_tex, lin_sampler, uv + vec2<f32>( 0.0,  d.y)).rgb * 2.0;
    let s8 = textureSample(src_tex, lin_sampler, uv + vec2<f32>( d.x,  d.y)).rgb;

    let tent = (s0 + s1 + s2 + s3 + s4 + s5 + s6 + s7 + s8) * (1.0 / 16.0);
    return vec4<f32>(max(tent, vec3<f32>(0.0)) * max(u.params.y, 0.0), 1.0);
}
"#;

pub(super) const COMPOSITE_WGSL: &str = r#"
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

struct CompositeUniforms {
    params: vec4<f32>,
    mode: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: CompositeUniforms;
@group(0) @binding(1) var lin_sampler: sampler;
@group(0) @binding(2) var hdr_tex: texture_2d<f32>;
@group(0) @binding(3) var ao_tex: texture_2d<f32>;
@group(0) @binding(4) var bloom_tex: texture_2d<f32>;

// Stephen Hill's RRT + ODT fitted ACES Filmic curve (explicit row dot products preserve D65 white).
fn tonemap_aces(c: vec3<f32>) -> vec3<f32> {
    let ap1 = vec3<f32>(
        dot(c, vec3<f32>(0.59719, 0.35458, 0.04823)),
        dot(c, vec3<f32>(0.07600, 0.90834, 0.01566)),
        dot(c, vec3<f32>(0.02840, 0.13383, 0.83777)),
    );
    let a = ap1 * (ap1 + vec3<f32>(0.0245786)) - vec3<f32>(0.000090537);
    let b = ap1 * (0.983729 * ap1 + vec3<f32>(0.4329510)) + vec3<f32>(0.238081);
    let v = a / b;
    let out = vec3<f32>(
        dot(v, vec3<f32>( 1.60475, -0.53108, -0.07367)),
        dot(v, vec3<f32>(-0.10208,  1.10813, -0.00605)),
        dot(v, vec3<f32>(-0.00327, -0.07276,  1.07602)),
    );
    return clamp(out, vec3<f32>(0.0), vec3<f32>(1.0));
}

// Troy Sobotka / Benjamin Wrensch AgX minimal display transform returning linear [0..1] RGB.
fn agx_contrast(x: vec3<f32>) -> vec3<f32> {
    let x2 = x * x;
    let x4 = x2 * x2;
    return 15.5 * x4 * x2
        - 40.14 * x4 * x
        + 31.96 * x4
        - 6.868 * x2 * x
        + 0.4298 * x2
        + 0.1191 * x
        - vec3<f32>(0.00232);
}

fn tonemap_agx(c: vec3<f32>) -> vec3<f32> {
    let inset = max(
        vec3<f32>(
            dot(c, vec3<f32>(0.84247906, 0.07843360, 0.07922375)),
            dot(c, vec3<f32>(0.04232824, 0.87846864, 0.07916613)),
            dot(c, vec3<f32>(0.04237565, 0.07843360, 0.87914297)),
        ),
        vec3<f32>(1e-10),
    );
    let min_ev = -12.47393;
    let max_ev = 4.026069;
    let ev = clamp((log2(inset) - vec3<f32>(min_ev)) / (max_ev - min_ev), vec3<f32>(0.0), vec3<f32>(1.0));
    let curved = agx_contrast(ev);
    let outset = clamp(
        vec3<f32>(
            dot(curved, vec3<f32>( 1.19687901, -0.09802088, -0.09902974)),
            dot(curved, vec3<f32>(-0.05289685,  1.15190313, -0.09896118)),
            dot(curved, vec3<f32>(-0.05297164, -0.09804345,  1.15107367)),
        ),
        vec3<f32>(0.0),
        vec3<f32>(1.0),
    );
    return pow(outset, vec3<f32>(2.2));
}

@fragment
fn fs_composite(in: FsOut) -> @location(0) vec4<f32> {
    // Unconditional texture sampling in uniform control flow.
    let hdr_sample = textureSample(hdr_tex, lin_sampler, in.uv);
    let ao_sample = textureSample(ao_tex, lin_sampler, in.uv).r;
    let bloom_sample = textureSample(bloom_tex, lin_sampler, in.uv).rgb;

    var hdr = max(hdr_sample.rgb, vec3<f32>(0.0));
    if u.params.z > 0.5 {
        // Shield self-luminous / blazing HDR emissive pixels from ambient occlusion darkening.
        let lum = dot(hdr, vec3<f32>(0.2126, 0.7152, 0.0722));
        let shield = clamp((lum - 1.0) * 0.5, 0.0, 1.0);
        hdr = hdr * mix(ao_sample, 1.0, shield);
    }
    if u.params.w > 0.5 {
        hdr = hdr + max(bloom_sample, vec3<f32>(0.0)) * max(u.params.y, 0.0);
    }

    let exposed = hdr * max(u.params.x, 0.0);
    let tm = u.mode.x;
    var ldr = clamp(exposed, vec3<f32>(0.0), vec3<f32>(1.0));
    if tm > 2.5 {
        ldr = tonemap_agx(exposed);
    } else if tm > 1.5 {
        ldr = tonemap_aces(exposed);
    } else if tm > 0.5 {
        ldr = exposed / (vec3<f32>(1.0) + exposed);
    }

    // Store sqrt perceptual luma in `.a` for FXAA 3.11 edge detection (or `1.0` when FXAA is off).
    let perceptual_luma = sqrt(clamp(dot(ldr, vec3<f32>(0.299, 0.587, 0.114)), 0.0, 1.0));
    let out_alpha = select(1.0, perceptual_luma, u.mode.y > 0.5);
    return vec4<f32>(ldr, out_alpha);
}
"#;

pub(super) const FXAA_WGSL: &str = r#"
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

struct FxaaUniforms {
    texel_size: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: FxaaUniforms;
@group(0) @binding(1) var lin_sampler: sampler;
@group(0) @binding(2) var ldr_tex: texture_2d<f32>;

const EDGE_THRESHOLD_MIN: f32 = 0.0312;
const EDGE_THRESHOLD: f32 = 0.125;
const SUBPIXEL_QUALITY: f32 = 0.75;
const STEP_SIZES: array<f32, 8> = array<f32, 8>(1.0, 1.0, 1.0, 1.5, 2.0, 2.0, 2.0, 4.0);

@fragment
fn fs_fxaa(in: FsOut) -> @location(0) vec4<f32> {
    let dt = u.texel_size.xy;
    let uv = in.uv;

    // Sample the 3x3 neighborhood unconditionally at the top of `fs_fxaa`.
    let center = textureSample(ldr_tex, lin_sampler, uv);
    let luma_m  = center.a;
    let luma_n  = textureSample(ldr_tex, lin_sampler, uv + vec2<f32>( 0.0, -dt.y)).a;
    let luma_s  = textureSample(ldr_tex, lin_sampler, uv + vec2<f32>( 0.0,  dt.y)).a;
    let luma_w  = textureSample(ldr_tex, lin_sampler, uv + vec2<f32>(-dt.x,  0.0)).a;
    let luma_e  = textureSample(ldr_tex, lin_sampler, uv + vec2<f32>( dt.x,  0.0)).a;
    let luma_nw = textureSample(ldr_tex, lin_sampler, uv + vec2<f32>(-dt.x, -dt.y)).a;
    let luma_ne = textureSample(ldr_tex, lin_sampler, uv + vec2<f32>( dt.x, -dt.y)).a;
    let luma_sw = textureSample(ldr_tex, lin_sampler, uv + vec2<f32>(-dt.x,  dt.y)).a;
    let luma_se = textureSample(ldr_tex, lin_sampler, uv + vec2<f32>( dt.x,  dt.y)).a;

    let luma_min = min(luma_m, min(min(luma_n, luma_s), min(luma_w, luma_e)));
    let luma_max = max(luma_m, max(max(luma_n, luma_s), max(luma_w, luma_e)));
    let luma_range = luma_max - luma_min;

    if luma_range < max(EDGE_THRESHOLD_MIN, luma_max * EDGE_THRESHOLD) {
        return vec4<f32>(center.rgb, 1.0);
    }

    // Sub-pixel aliasing blend factor.
    let luma_avg = (2.0 * (luma_n + luma_s + luma_w + luma_e) + (luma_nw + luma_ne + luma_sw + luma_se)) * (1.0 / 12.0);
    let subpix_offset = clamp(abs(luma_avg - luma_m) / max(luma_range, 1e-5), 0.0, 1.0);
    let subpix_smooth = smoothstep(0.0, 1.0, subpix_offset);
    let subpix_final = subpix_smooth * subpix_smooth * SUBPIXEL_QUALITY;

    // Edge orientation (horizontal vs vertical).
    let edge_horz = abs(luma_nw - 2.0 * luma_n + luma_ne)
        + 2.0 * abs(luma_w - 2.0 * luma_m + luma_e)
        + abs(luma_sw - 2.0 * luma_s + luma_se);
    let edge_vert = abs(luma_nw - 2.0 * luma_w + luma_sw)
        + 2.0 * abs(luma_n - 2.0 * luma_m + luma_s)
        + abs(luma_ne - 2.0 * luma_e + luma_se);
    let is_horz = edge_horz >= edge_vert;

    let luma1 = select(luma_w, luma_n, is_horz);
    let luma2 = select(luma_e, luma_s, is_horz);
    let grad1 = abs(luma1 - luma_m);
    let grad2 = abs(luma2 - luma_m);
    let is_1_steepest = grad1 >= grad2;
    let grad_scaled = 0.25 * max(grad1, grad2);

    var step_len = select(dt.x, dt.y, is_horz);
    var luma_local_avg = 0.0;
    if is_1_steepest {
        step_len = -step_len;
        luma_local_avg = 0.5 * (luma1 + luma_m);
    } else {
        luma_local_avg = 0.5 * (luma2 + luma_m);
    }

    var edge_uv = uv;
    if is_horz {
        edge_uv.y += step_len * 0.5;
    } else {
        edge_uv.x += step_len * 0.5;
    }

    // 8-step bidirectional edge-end walk using explicit mip-0 `textureSampleLevel`
    // (100% legal in non-uniform control flow across all WebGPU / Naga backends).
    let tangent_step = select(vec2<f32>(0.0, dt.y), vec2<f32>(dt.x, 0.0), is_horz);
    var uv1 = edge_uv - tangent_step;
    var uv2 = edge_uv + tangent_step;
    var luma_end1 = textureSampleLevel(ldr_tex, lin_sampler, uv1, 0.0).a - luma_local_avg;
    var luma_end2 = textureSampleLevel(ldr_tex, lin_sampler, uv2, 0.0).a - luma_local_avg;
    var reached1 = abs(luma_end1) >= grad_scaled;
    var reached2 = abs(luma_end2) >= grad_scaled;

    for (var i: u32 = 1u; i < 8u; i = i + 1u) {
        if reached1 && reached2 {
            break;
        }
        let jump = tangent_step * STEP_SIZES[i];
        if !reached1 {
            uv1 -= jump;
            luma_end1 = textureSampleLevel(ldr_tex, lin_sampler, uv1, 0.0).a - luma_local_avg;
            reached1 = abs(luma_end1) >= grad_scaled;
        }
        if !reached2 {
            uv2 += jump;
            luma_end2 = textureSampleLevel(ldr_tex, lin_sampler, uv2, 0.0).a - luma_local_avg;
            reached2 = abs(luma_end2) >= grad_scaled;
        }
    }

    let dist1 = select(uv.y - uv1.y, uv.x - uv1.x, is_horz);
    let dist2 = select(uv2.y - uv.y, uv2.x - uv.x, is_horz);
    let is_dir1 = dist1 < dist2;
    let dist_min = min(dist1, dist2);
    let span = max(dist1 + dist2, 1e-5);

    let luma_end_near = select(luma_end2, luma_end1, is_dir1);
    let is_luma_m_smaller = luma_m < luma_local_avg;
    let good_span = (luma_end_near < 0.0) != is_luma_m_smaller;
    let edge_offset = select(0.0, 0.5 - dist_min / span, good_span);

    let final_offset = max(edge_offset, subpix_final);
    var final_uv = uv;
    if is_horz {
        final_uv.y += final_offset * step_len;
    } else {
        final_uv.x += final_offset * step_len;
    }

    let aa_rgb = textureSampleLevel(ldr_tex, lin_sampler, final_uv, 0.0).rgb;
    return vec4<f32>(aa_rgb, 1.0);
}
"#;
