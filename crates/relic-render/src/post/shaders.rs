//! WGSL shaders for [`super::EffectComposer`] (outline mask & overlay, SSAO + bilateral blur,
//! dual-filter HDR bloom, ACES/AgX/Reinhard tone-mapping composite, and FXAA 3.11).

#[cfg(feature = "compute")]
mod froxel;
mod ssao;
mod vbgi;

#[cfg(feature = "compute")]
pub(super) use froxel::{
    FROXEL_ACCUMULATE_WGSL, FROXEL_COMMON_WGSL, FROXEL_COMPOSITE_WGSL, FROXEL_INJECT_WGSL,
};
pub(super) use ssao::{
    AO_RAW_FORMAT, MULTI_BOUNCE_AO_WGSL, SSAO_BLUR_BODY_WGSL, SSAO_BODY_WGSL, SSAO_DEPTH_1X_DECL,
    SSAO_DEPTH_MSAA_DECL,
};
pub(super) use vbgi::{
    VBGI_GI_FORMAT, VBGI_NORM_FORMAT, VBGI_NORMALS_BODY_WGSL, VBGI_RECEIVER_WGSL, vbgi_blur_wgsl,
    vbgi_raymarch_wgsl,
};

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

    // Distances are in mask pixels; `u.params.w` is mask pixels per output pixel, below `1`
    // while TAA upscales a smaller scene. The ring's size is in output pixels, so it scales by
    // that, and the distance is measured from this output pixel's centre within its mask pixel
    // (`sub`) rather than from the mask pixel's centre, so the ring does not step in mask-pixel
    // blocks. A mask pixel's edge lies half a mask pixel from its centre, which is `inset` more
    // than the half output pixel the ring's size assumes. At `1` all three are exact no-ops.
    let scale = clamp(u.params.w, 0.01, 1.0);
    let upscaled = scale < 1.0;
    let sub = select(vec2<f32>(0.0), in.uv * u.params.xy - (vec2<f32>(px) + vec2<f32>(0.5)), upscaled);
    let inset = 0.5 - 0.5 * scale;
    let thickness = clamp(u.params.z, 0.5, 8.0) * scale + inset;
    let max_edge = (clamp(u.params.z, 0.5, 8.0) + 0.6) * scale + inset;
    let max_dist2 = max_edge * max_edge;
    let search_r = i32(max_edge + select(0.0, 1.0, upscaled));
    var min_dist2 = max_dist2;
    var nearest_px = px;

    // The nearest mask pixel overall is the nearest one of some row, so one span per row in
    // reach is enough. Rows are visited top to bottom and only a strictly nearer pixel replaces
    // the current one.
    for (var dy: i32 = -search_r; dy <= search_r; dy = dy + 1) {
        let ry = f32(dy) - sub.y;
        let ry2 = ry * ry;
        if ry2 >= min_dist2 {
            continue;
        }
        let span = load_span(clamp_px(px + vec2<i32>(0, dy)));
        if span == 0 {
            continue;
        }
        let dx = span - SPAN_BIAS;
        let rx = f32(dx) - sub.x;
        let d2 = rx * rx + ry2;
        if d2 < min_dist2 {
            min_dist2 = d2;
            nearest_px = clamp_px(px + vec2<i32>(dx, dy));
        }
    }

    if min_dist2 >= max_dist2 {
        discard;
    }

    let min_dist = sqrt(min_dist2);
    let ring_aa = 1.0 - smoothstep(max(thickness - 0.5 * scale, 0.0), max_edge, min_dist);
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

pub(super) const COMPOSITE_DEPTH_1X_DECL: &str = r#"
@group(0) @binding(6) var depth_tex: texture_depth_2d;

fn load_depth(px: vec2<i32>) -> f32 {
    return textureLoad(depth_tex, px, 0);
}
"#;

pub(super) const COMPOSITE_DEPTH_MSAA_DECL: &str = r#"
@group(0) @binding(6) var depth_tex: texture_depth_multisampled_2d;

fn load_depth(px: vec2<i32>) -> f32 {
    return textureLoad(depth_tex, px, 0);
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
    vignette: vec4<f32>,
    grain: vec4<f32>,
    seed: vec4<u32>,
    depth_proj: vec4<f32>,
    viewport: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: CompositeUniforms;
@group(0) @binding(1) var lin_sampler: sampler;
@group(0) @binding(2) var hdr_tex: texture_2d<f32>;
@group(0) @binding(3) var ao_tex: texture_2d<f32>;
@group(0) @binding(4) var bloom_tex: texture_2d<f32>;
@group(0) @binding(5) var ao_depth_tex: texture_2d<f32>;

fn unpack_ao_depth(texel: vec4<f32>) -> f32 {
    let channels = vec3<u32>(texel.gba * 255.0 + vec3<f32>(0.5));
    return f32((channels.x << 16u) | (channels.y << 8u) | channels.z) / 16777216.0;
}

fn composite_view_z(depth: f32) -> f32 {
    let vz = depth * u.depth_proj.x + u.depth_proj.y;
    let vw = depth * u.depth_proj.z + u.depth_proj.w;
    return vz / max(vw, 1e-6);
}

fn bilateral_upsample_ao(uv: vec2<f32>, fallback_ao: f32) -> f32 {
    let full_dims = max(vec2<i32>(u.viewport.xy), vec2<i32>(1));
    let px = clamp(vec2<i32>(uv * u.viewport.xy), vec2<i32>(0), full_dims - vec2<i32>(1));
    let d_full = load_depth(px);
    if d_full >= 0.99999 {
        return 1.0;
    }
    let z_full = composite_view_z(d_full);
    let ao_dims = max(vec2<i32>(textureDimensions(ao_tex)), vec2<i32>(1));
    let max_ao = ao_dims - vec2<i32>(1);
    let f = uv * vec2<f32>(ao_dims) - vec2<f32>(0.5);
    let base = vec2<i32>(floor(f));
    let frac = clamp(f - vec2<f32>(base), vec2<f32>(0.0), vec2<f32>(1.0));
    let inv_sigma = u.mode.w;

    var sum_ao = 0.0;
    var sum_w = 0.0;
    for (var oy: i32 = 0; oy <= 1; oy = oy + 1) {
        let wy = select(1.0 - frac.y, frac.y, oy == 1);
        for (var ox: i32 = 0; ox <= 1; ox = ox + 1) {
            let wx = select(1.0 - frac.x, frac.x, ox == 1);
            let p = clamp(base + vec2<i32>(ox, oy), vec2<i32>(0), max_ao);
            let d_ao = unpack_ao_depth(textureLoad(ao_depth_tex, p, 0));
            if d_ao < 0.99999 {
                let z_ao = composite_view_z(d_ao);
                let w = wx * wy * exp(-abs(z_ao - z_full) * inv_sigma);
                sum_ao += textureLoad(ao_tex, p, 0).r * w;
                sum_w += w;
            }
        }
    }
    return select(fallback_ao, sum_ao / sum_w, sum_w > 1e-5);
}

fn bilateral_upsample_vbgi(uv: vec2<f32>, fallback: vec4<f32>) -> vec4<f32> {
    let full_dims = max(vec2<i32>(u.viewport.xy), vec2<i32>(1));
    let px = clamp(vec2<i32>(uv * u.viewport.xy), vec2<i32>(0), full_dims - vec2<i32>(1));
    let d_full = load_depth(px);
    if d_full >= 0.99999 {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    let z_full = composite_view_z(d_full);
    let ao_dims = max(vec2<i32>(textureDimensions(ao_tex)), vec2<i32>(1));
    let inv_ao_dims = vec2<f32>(1.0) / vec2<f32>(ao_dims);
    let max_ao = ao_dims - vec2<i32>(1);
    let f = uv * vec2<f32>(ao_dims) - vec2<f32>(0.5);
    let base = vec2<i32>(floor(f));
    let frac = clamp(f - vec2<f32>(base), vec2<f32>(0.0), vec2<f32>(1.0));
    let inv_sigma = u.mode.w;

    var best_dz = 1e9;
    var n_ref = vec3<f32>(0.0, 0.0, 1.0);
    var has_ref = false;
    for (var ry: i32 = 0; ry <= 1; ry = ry + 1) {
        for (var rx: i32 = 0; rx <= 1; rx = rx + 1) {
            let rp = clamp(base + vec2<i32>(rx, ry), vec2<i32>(0), max_ao);
            let rn_packed = textureLoad(ao_depth_tex, rp, 0);
            if rn_packed.a > 0.5 {
                let r_uv = (vec2<f32>(rp) + vec2<f32>(0.5)) * inv_ao_dims;
                let r_px = clamp(vec2<i32>(r_uv * u.viewport.xy), vec2<i32>(0), full_dims - vec2<i32>(1));
                let r_d = load_depth(r_px);
                if r_d < 0.99999 {
                    let dz = abs(composite_view_z(r_d) - z_full);
                    if dz < best_dz {
                        best_dz = dz;
                        n_ref = normalize(rn_packed.rgb * 2.0 - vec3<f32>(1.0));
                        has_ref = true;
                    }
                }
            }
        }
    }

    var sum_val = vec4<f32>(0.0);
    var sum_w = 0.0;
    for (var oy: i32 = 0; oy <= 1; oy = oy + 1) {
        let wy = select(1.0 - frac.y, frac.y, oy == 1);
        for (var ox: i32 = 0; ox <= 1; ox = ox + 1) {
            let wx = select(1.0 - frac.x, frac.x, ox == 1);
            let p = clamp(base + vec2<i32>(ox, oy), vec2<i32>(0), max_ao);
            let n_packed = textureLoad(ao_depth_tex, p, 0);
            if n_packed.a > 0.5 {
                let p_uv = (vec2<f32>(p) + vec2<f32>(0.5)) * inv_ao_dims;
                let p_px = clamp(vec2<i32>(p_uv * u.viewport.xy), vec2<i32>(0), full_dims - vec2<i32>(1));
                let d_ao = load_depth(p_px);
                if d_ao < 0.99999 {
                    let z_ao = composite_view_z(d_ao);
                    var w_norm = 1.0;
                    if has_ref {
                        let tap_n = normalize(n_packed.rgb * 2.0 - vec3<f32>(1.0));
                        let nd = clamp(dot(tap_n, n_ref), 0.0, 1.0);
                        let nd2 = nd * nd;
                        w_norm = nd2 * nd2;
                    }
                    let w = wx * wy * exp(-abs(z_ao - z_full) * inv_sigma) * w_norm;
                    sum_val += textureLoad(ao_tex, p, 0) * w;
                    sum_w += w;
                }
            }
        }
    }
    return select(fallback, sum_val / sum_w, sum_w > 1e-5);
}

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

// Official Khronos PBR Neutral tone-mapping operator (linear Rec. 709 -> linear Rec. 709 [0..1]).
fn tonemap_pbr_neutral(c: vec3<f32>) -> vec3<f32> {
    let start_compression = 0.8 - 0.04;
    let desaturation = 0.15;

    let x = min(c.r, min(c.g, c.b));
    let offset = select(0.04, x - 6.25 * x * x, x < 0.08);
    var color = c - vec3<f32>(offset);

    let peak = max(color.r, max(color.g, color.b));
    if peak < start_compression {
        return max(color, vec3<f32>(0.0));
    }

    let d = 1.0 - start_compression;
    let new_peak = 1.0 - d * d / (peak + d - start_compression);
    color *= new_peak / peak;

    let g = 1.0 - 1.0 / (desaturation * (peak - new_peak) + 1.0);
    return mix(color, vec3<f32>(new_peak), g);
}

@fragment
fn fs_composite(in: FsOut) -> @location(0) vec4<f32> {
    // Unconditional texture sampling in uniform control flow.
    let hdr_sample = textureSample(hdr_tex, lin_sampler, in.uv);
    let ao_texel = textureSample(ao_tex, lin_sampler, in.uv);
    let bloom_sample = textureSample(bloom_tex, lin_sampler, in.uv).rgb;

    var hdr = max(hdr_sample.rgb, vec3<f32>(0.0));
    if u.params.z > 0.5 {
        if u.seed.z != 0u {
            let full_dims = max(vec2<i32>(u.viewport.xy), vec2<i32>(1));
            let px = clamp(vec2<i32>(in.uv * u.viewport.xy), vec2<i32>(0), full_dims - vec2<i32>(1));
            if load_depth(px) < 0.99999 {
                var vbgi_val = ao_texel;
                if u.mode.z > 0.5 {
                    vbgi_val = bilateral_upsample_vbgi(in.uv, ao_texel);
                }
                let ao_val = clamp(vbgi_val.a, 0.0, 1.0);
                let gi_rgb = max(vbgi_val.rgb, vec3<f32>(0.0));
                let lum = dot(hdr, vec3<f32>(0.2126, 0.7152, 0.0722));
                let shield = clamp((lum - 1.0) * 0.5, 0.0, 1.0);
                let ao_rgb = select(
                    vec3<f32>(ao_val),
                    multi_bounce_ao(ao_val, estimate_hdr_albedo(hdr)),
                    u.seed.y != 0u,
                );
                let bounce = vbgi_receiver_albedo(hdr) * gi_rgb * max(u.grain.z, 0.0);
                hdr = hdr * mix(ao_rgb, vec3<f32>(1.0), shield) + bounce;
            }
        } else {
            let ao_sample = ao_texel.r;
            let ao_val = select(ao_sample, bilateral_upsample_ao(in.uv, ao_sample), u.mode.z > 0.5);
            // Shield self-luminous / blazing HDR emissive pixels from ambient occlusion darkening.
            let lum = dot(hdr, vec3<f32>(0.2126, 0.7152, 0.0722));
            let shield = clamp((lum - 1.0) * 0.5, 0.0, 1.0);
            let ao_rgb = select(
                vec3<f32>(ao_val),
                multi_bounce_ao(ao_val, estimate_hdr_albedo(hdr)),
                u.seed.y != 0u,
            );
            hdr = hdr * mix(ao_rgb, vec3<f32>(1.0), shield);
        }
    }
    if u.params.w > 0.5 {
        hdr = hdr + max(bloom_sample, vec3<f32>(0.0)) * max(u.params.y, 0.0);
    }

    let exposed = hdr * max(u.params.x, 0.0);
    let tm = u.mode.x;
    var ldr = clamp(exposed, vec3<f32>(0.0), vec3<f32>(1.0));
    if tm > 3.5 {
        ldr = tonemap_pbr_neutral(exposed);
    } else if tm > 2.5 {
        ldr = tonemap_agx(exposed);
    } else if tm > 1.5 {
        ldr = tonemap_aces(exposed);
    } else if tm > 0.5 {
        ldr = exposed / (vec3<f32>(1.0) + exposed);
    }

    if u.vignette.x > 0.0 {
        ldr = ldr * film_vignette(in.uv, u.vignette);
    }

    // Store sqrt perceptual luma in `.a` for FXAA 3.11 edge detection (or `1.0` when FXAA is off).
    let perceptual_luma = sqrt(clamp(dot(ldr, vec3<f32>(0.299, 0.587, 0.114)), 0.0, 1.0));
    let out_alpha = select(1.0, perceptual_luma, u.mode.y > 0.5);

    // Grain goes in after the luma so anti-aliasing never reads it as edges, and in
    // display-encoded space so it is as visible in shadows as in highlights.
    if u.grain.x > 0.0 {
        let noise = film_grain(in.position.xy, u.grain.y, u.seed.x) * u.grain.x;
        let encoded = pow(ldr, vec3<f32>(1.0 / 2.2)) + vec3<f32>(noise);
        ldr = pow(clamp(encoded, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(2.2));
    }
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
