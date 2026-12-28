//! WGSL for [`super::ssr`]: the half-resolution `R32Float` Hi-Z depth pyramid, 3-level HDR color
//! prefilter pyramid, half-resolution 1-spp VNDF GGX importance-sampled Hi-Z raymarch,
//! half-resolution spatial GGX + variance-clamped temporal filter, and full-resolution
//! normal-steered / bilateral Fresnel composite.
//!
//! Every shader uses explicit `textureLoad` or `textureSampleLevel` reads so non-uniform early
//! outs and raymarch loops remain 100% portable across WebGPU / Chrome Tint.

/// Uniforms and view-space helpers shared across the SSR passes.
#[cfg(feature = "postfx-extended")]
pub(super) const SSR_UNIFORMS_WGSL: &str = r#"
const PI: f32 = 3.14159265359;
const TAU: f32 = 6.28318530718;

struct SsrUniforms {
    proj: mat4x4<f32>,
    inv_proj: mat4x4<f32>,
    reproject: mat4x4<f32>,
    viewport: vec4<f32>,
    half_viewport: vec4<f32>,
    // [max_distance, thickness, intensity, max_roughness]
    params: vec4<f32>,
    // [max_steps, hiz_max_level, edge_fade, pyramid_max_lod]
    params2: vec4<f32>,
    // [near, 0, 0, 0]
    params3: vec4<f32>,
    // [frame_phase, temporal_blend, history_valid, has_velocity]
    temporal: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: SsrUniforms;

fn decode_oct_normal_01(e01: vec2<f32>) -> vec3<f32> {
    let e = e01 * 2.0 - vec2<f32>(1.0);
    var n = vec3<f32>(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
    let t = max(-n.z, 0.0);
    n.x += select(t, -t, n.x >= 0.0);
    n.y += select(t, -t, n.y >= 0.0);
    return normalize(n);
}

fn linear_dist(depth: f32) -> f32 {
    let denom = u.inv_proj[2].w * depth + u.inv_proj[3].w;
    let vz = (u.inv_proj[2].z * depth + u.inv_proj[3].z) / select(denom, 1e-6, abs(denom) < 1e-6);
    return -vz;
}

fn view_pos(uv: vec2<f32>, depth: f32) -> vec3<f32> {
    let ndc_x = uv.x * 2.0 - 1.0;
    let ndc_y = 1.0 - uv.y * 2.0;
    let vx = u.inv_proj[0].x * ndc_x + u.inv_proj[2].x * depth + u.inv_proj[3].x;
    let vy = u.inv_proj[1].y * ndc_y + u.inv_proj[2].y * depth + u.inv_proj[3].y;
    let vz = u.inv_proj[2].z * depth + u.inv_proj[3].z;
    let vw = max(u.inv_proj[2].w * depth + u.inv_proj[3].w, 1e-6);
    return vec3<f32>(vx, vy, vz) * (1.0 / vw);
}

fn project(p: vec3<f32>) -> vec3<f32> {
    let clip = u.proj * vec4<f32>(p, 1.0);
    let inv_w = 1.0 / max(clip.w, 1e-6);
    return vec3<f32>(clip.x * inv_w * 0.5 + 0.5, 0.5 - clip.y * inv_w * 0.5, clip.z * inv_w);
}

fn quad_subpixel(idx: u32) -> vec2<i32> {
    let q = (idx & 3u);
    let x = i32(((q & 1u) ^ ((q >> 1u) & 1u)));
    let y = i32((q & 1u));
    return vec2<i32>(x, y);
}
"#;

/// Builds Hi-Z mip `0` at half resolution (`R32Float`) directly from scene depth (`1×` or `4×`
/// MSAA via `load_depth`), eliminating a full-resolution depth copy pass.
#[cfg(feature = "postfx-extended")]
pub(super) const SSR_HIZ_MIP0_WGSL: &str = r#"
@fragment
fn fs_hiz_mip0(in: FsOut) -> @location(0) vec4<f32> {
    let src_dims = max(vec2<i32>(u.viewport.xy), vec2<i32>(1));
    let max_px = src_dims - vec2<i32>(1);
    let base = vec2<i32>(in.position.xy) * 2;
    let odd = (src_dims & vec2<i32>(1));
    let extra = odd * vec2<i32>(i32(src_dims.x > 1), i32(src_dims.y > 1));
    let d00 = load_depth(clamp(base, vec2<i32>(0), max_px));
    let d10 = load_depth(clamp(base + vec2<i32>(1, 0), vec2<i32>(0), max_px));
    let d01 = load_depth(clamp(base + vec2<i32>(0, 1), vec2<i32>(0), max_px));
    let d11 = load_depth(clamp(base + vec2<i32>(1, 1), vec2<i32>(0), max_px));
    var closest = min(min(d00, d10), min(d01, d11));
    if extra.x != 0 {
        closest = min(closest, min(
            load_depth(clamp(base + vec2<i32>(2, 0), vec2<i32>(0), max_px)),
            load_depth(clamp(base + vec2<i32>(2, 1), vec2<i32>(0), max_px)),
        ));
    }
    if extra.y != 0 {
        closest = min(closest, min(
            load_depth(clamp(base + vec2<i32>(0, 2), vec2<i32>(0), max_px)),
            load_depth(clamp(base + vec2<i32>(1, 2), vec2<i32>(0), max_px)),
        ));
        if extra.x != 0 {
            closest = min(closest, load_depth(clamp(base + vec2<i32>(2, 2), vec2<i32>(0), max_px)));
        }
    }
    return vec4<f32>(closest, 0.0, 0.0, 1.0);
}
"#;

/// Reduces one `R32Float` Hi-Z level to the next, keeping the minimum (closest) depth.
#[cfg(feature = "postfx-extended")]
pub(super) const SSR_HIZ_DOWN_WGSL: &str = r#"
@group(0) @binding(0) var src_tex: texture_2d<f32>;

@fragment
fn fs_hiz_down(in: FsOut) -> @location(0) vec4<f32> {
    let src_dims = vec2<i32>(textureDimensions(src_tex, 0));
    let max_px = max(src_dims - vec2<i32>(1), vec2<i32>(0));
    let base = vec2<i32>(in.position.xy) * 2;
    let odd = (src_dims & vec2<i32>(1));
    let extra = odd * vec2<i32>(i32(src_dims.x > 1), i32(src_dims.y > 1));
    let d00 = textureLoad(src_tex, clamp(base, vec2<i32>(0), max_px), 0).r;
    let d10 = textureLoad(src_tex, clamp(base + vec2<i32>(1, 0), vec2<i32>(0), max_px), 0).r;
    let d01 = textureLoad(src_tex, clamp(base + vec2<i32>(0, 1), vec2<i32>(0), max_px), 0).r;
    let d11 = textureLoad(src_tex, clamp(base + vec2<i32>(1, 1), vec2<i32>(0), max_px), 0).r;
    var closest = min(min(d00, d10), min(d01, d11));
    if extra.x != 0 {
        closest = min(closest, min(
            textureLoad(src_tex, clamp(base + vec2<i32>(2, 0), vec2<i32>(0), max_px), 0).r,
            textureLoad(src_tex, clamp(base + vec2<i32>(2, 1), vec2<i32>(0), max_px), 0).r,
        ));
    }
    if extra.y != 0 {
        closest = min(closest, min(
            textureLoad(src_tex, clamp(base + vec2<i32>(0, 2), vec2<i32>(0), max_px), 0).r,
            textureLoad(src_tex, clamp(base + vec2<i32>(1, 2), vec2<i32>(0), max_px), 0).r,
        ));
        if extra.x != 0 {
            closest = min(closest, textureLoad(src_tex, clamp(base + vec2<i32>(2, 2), vec2<i32>(0), max_px), 0).r);
        }
    }
    return vec4<f32>(closest, 0.0, 0.0, 1.0);
}
"#;

/// 4-tap bilinear tent downsample building the HDR color prefilter pyramid for wide rough cones.
#[cfg(feature = "postfx-extended")]
pub(super) const SSR_PYRAMID_DOWN_WGSL: &str = r#"
@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var lin_sampler: sampler;

@fragment
fn fs_pyramid_down(in: FsOut) -> @location(0) vec4<f32> {
    let texel = 1.0 / vec2<f32>(max(textureDimensions(src_tex, 0), vec2<u32>(1u)));
    let a = textureSampleLevel(src_tex, lin_sampler, in.uv + vec2<f32>(-texel.x, -texel.y), 0.0).rgb;
    let b = textureSampleLevel(src_tex, lin_sampler, in.uv + vec2<f32>( texel.x, -texel.y), 0.0).rgb;
    let c = textureSampleLevel(src_tex, lin_sampler, in.uv + vec2<f32>(-texel.x,  texel.y), 0.0).rgb;
    let d = textureSampleLevel(src_tex, lin_sampler, clamp(in.uv + vec2<f32>(texel.x, texel.y), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).rgb;
    return vec4<f32>(clamp((a + b + c + d) * 0.25, vec3<f32>(0.0), vec3<f32>(65000.0)), 1.0);
}
"#;

/// Half-resolution 1-spp VNDF GGX importance-sampled Hi-Z raymarch writing
/// `(hit_uv.x, hit_uv.y, 1.0 - hit_depth, ray_confidence)` into `trace_hit_tex` (`Rgba16Float`).
#[cfg(feature = "postfx-extended")]
pub(super) const SSR_TRACE_WGSL: &str = r#"
@group(0) @binding(2) var hiz_tex: texture_2d<f32>;
@group(0) @binding(3) var surface_nr_tex: texture_2d<f32>;
@group(0) @binding(4) var surface_f0_tex: texture_2d<f32>;
@group(0) @binding(5) var surface_depth_tex: texture_depth_2d;

fn spatial_temporal_xi(px: vec2<i32>, frame: f32) -> vec2<f32> {
    let p = vec2<f32>(px);
    let ign1 = fract(52.9829189 * fract(0.06711056 * p.x + 0.00583715 * p.y));
    let ign2 = fract(52.9829189 * fract(0.00583715 * (p.x + 19.0) + 0.06711056 * (p.y + 37.0)));
    return fract(vec2<f32>(ign1, ign2) + frame * vec2<f32>(0.754877666, 0.569840291));
}

fn build_onb(n: vec3<f32>) -> mat3x3<f32> {
    let s = select(-1.0, 1.0, n.z >= 0.0);
    let a = -1.0 / (s + n.z);
    let b = n.x * n.y * a;
    let t1 = vec3<f32>(1.0 + s * n.x * n.x * a, s * b, -s * n.x);
    let t2 = vec3<f32>(b, s + n.y * n.y * a, -n.y);
    return mat3x3<f32>(t1, t2, n);
}

fn sample_ggx_vndf(v_eye: vec3<f32>, n: vec3<f32>, alpha: f32, xi: vec2<f32>) -> vec3<f32> {
    if alpha <= 0.0045 {
        return n;
    }
    let onb = build_onb(n);
    let v_local = vec3<f32>(
        dot(v_eye, onb[0]),
        dot(v_eye, onb[1]),
        max(dot(v_eye, onb[2]), 1e-4),
    );
    let vh = normalize(vec3<f32>(alpha * v_local.x, alpha * v_local.y, v_local.z));
    let lensq = vh.x * vh.x + vh.y * vh.y;
    let t1 = select(
        vec3<f32>(1.0, 0.0, 0.0),
        vec3<f32>(-vh.y, vh.x, 0.0) * inverseSqrt(max(lensq, 1e-12)),
        lensq > 1e-7,
    );
    let t2 = cross(vh, t1);

    let cone_fade = smoothstep(0.0045, 0.012, alpha);
    let r = sqrt(clamp(xi.x, 0.0, 1.0) * 0.78) * cone_fade;
    let phi = TAU * xi.y;
    let p1 = r * cos(phi);
    var p2 = r * sin(phi);
    let s = 0.5 * (1.0 + vh.z);
    p2 = (1.0 - s) * sqrt(max(1.0 - p1 * p1, 0.0)) + s * p2;
    let nh = p1 * t1 + p2 * t2 + sqrt(max(1.0 - p1 * p1 - p2 * p2, 0.0)) * vh;
    let h_local = normalize(vec3<f32>(alpha * nh.x, alpha * nh.y, max(nh.z, 1e-4)));
    return normalize(onb * h_local);
}

fn load_hiz(icell: vec2<i32>, level: i32, full_max_px: vec2<i32>) -> f32 {
    if level <= 0 {
        return load_depth(clamp(icell, vec2<i32>(0), full_max_px));
    }
    let mip = level - 1;
    let dims = max(vec2<i32>(textureDimensions(hiz_tex, mip)) - vec2<i32>(1), vec2<i32>(0));
    return textureLoad(hiz_tex, clamp(icell, vec2<i32>(0), dims), mip).r;
}

fn trace(
    s0: vec3<f32>,
    s1: vec3<f32>,
    full_max_px: vec2<i32>,
    min_level: i32,
    steps: i32,
) -> vec4<f32> {
    let miss = vec4<f32>(0.0);
    let size = u.viewport.xy;
    let o = vec3<f32>(s0.xy * size, s0.z);
    var d = vec3<f32>((s1.xy - s0.xy) * size, s1.z - s0.z);
    if dot(d.xy, d.xy) < 1.0 {
        return miss;
    }
    d.x = select(d.x, 1e-5, abs(d.x) < 1e-5);
    d.y = select(d.y, 1e-5, abs(d.y) < 1e-5);

    let toward = d.xy > vec2<f32>(0.0);
    let step01 = select(vec2<f32>(0.0), vec2<f32>(1.0), toward);
    let nudge = select(vec2<f32>(-0.01), vec2<f32>(0.01), toward);
    let inv_d = vec2<f32>(1.0) / d.xy;
    let o_inv_d = o.xy * inv_d;
    let dz_pos = d.z > 0.0;
    let inv_dz = select(0.0, 1.0 / max(d.z, 1e-7), dz_pos);

    let screen_exit = select(vec2<f32>(0.0), size, toward) * inv_d - o_inv_d;
    var t_max = min(1.0, min(screen_exit.x, screen_exit.y));
    if dz_pos {
        t_max = min(t_max, (0.99999 - o.z) * inv_dz);
    }

    let max_level = i32(u.params2.y);
    let thickness = u.params.y;

    var cell_size = f32((1u << u32(min_level)));
    var inv_cell_size = 1.0 / cell_size;
    let first = ((floor(o.xy * inv_cell_size) + step01) * cell_size + nudge) * inv_d - o_inv_d;
    var t = max(min(first.x, first.y), 0.0);
    var level: i32 = min_level;

    for (var i: i32 = 0; i < steps; i = i + 1) {
        if t >= t_max {
            return miss;
        }
        let p = o + d * t;
        let cell = floor(p.xy * inv_cell_size);
        let closest = load_hiz(vec2<i32>(cell), level, full_max_px);

        let boundary = (cell + step01) * cell_size + nudge;
        let exit = boundary * inv_d - o_inv_d;
        let t_exit = min(exit.x, exit.y);

        if p.z >= closest {
            if level > min_level {
                level = level - 1;
                cell_size *= 0.5;
                inv_cell_size *= 2.0;
                continue;
            }
            if linear_dist(p.z) - linear_dist(closest) <= thickness {
                return vec4<f32>(p.xy, closest, 1.0);
            }
            t = t_exit;
            continue;
        }
        if dz_pos {
            let t_depth = (closest - o.z) * inv_dz;
            if t_depth < t_exit {
                t = max(t_depth, t);
                if level == min_level {
                    return vec4<f32>((o + d * t).xy, closest, 1.0);
                }
                level = level - 1;
                cell_size *= 0.5;
                inv_cell_size *= 2.0;
                continue;
            }
        }
        t = t_exit;
        if level < max_level {
            level = level + 1;
            cell_size *= 2.0;
            inv_cell_size *= 0.5;
        }
    }
    return miss;
}

struct ReceiverSample {
    surface: vec4<f32>,
    depth: f32,
    valid: bool,
};

fn load_valid_receiver(px: vec2<i32>, max_roughness: f32) -> ReceiverSample {
    let invalid = ReceiverSample(vec4<f32>(0.0), 1.0, false);
    let depth = load_depth(px);
    if depth >= 0.99999 {
        return invalid;
    }
    let surface = textureLoad(surface_nr_tex, px, 0);
    if surface.a < 0.5 || surface.b >= max_roughness {
        return invalid;
    }
    let surface_f0 = textureLoad(surface_f0_tex, px, 0);
    if surface_f0.a <= 1e-3 {
        return invalid;
    }
    let s_depth = textureLoad(surface_depth_tex, px, 0);
    if abs(s_depth - depth) <= 1e-5 {
        return ReceiverSample(surface, depth, true);
    }
    let dist = linear_dist(depth);
    if abs(linear_dist(s_depth) - dist) <= 0.02 * dist + 0.005 {
        return ReceiverSample(surface, depth, true);
    }
    return invalid;
}

@fragment
fn fs_ssr_trace(in: FsOut) -> @location(0) vec4<f32> {
    let half_max = max(vec2<i32>(u.half_viewport.xy) - vec2<i32>(1), vec2<i32>(0));
    let full_max = max(vec2<i32>(u.viewport.xy) - vec2<i32>(1), vec2<i32>(0));
    let half_px = clamp(vec2<i32>(in.position.xy), vec2<i32>(0), half_max);
    let base_px = half_px * 2;
    let max_roughness = u.params.w;

    // Temporally stationary, spatially dithered 2x2 sub-pixel selection prevents half-res texels
    // on normal-mapped / grout-lined floors from jumping between glossy tile and dry grout at 60 Hz.
    let sub_seed = u32(half_px.x) ^ (u32(half_px.y) * 3u);
    var px = clamp(base_px + quad_subpixel(sub_seed), vec2<i32>(0), full_max);
    var rec = load_valid_receiver(px, max_roughness);
    if !rec.valid {
        for (var alt: u32 = 1u; alt < 4u; alt = alt + 1u) {
            let cand = clamp(base_px + quad_subpixel(sub_seed + alt), vec2<i32>(0), full_max);
            let cand_rec = load_valid_receiver(cand, max_roughness);
            if cand_rec.valid {
                px = cand;
                rec = cand_rec;
                break;
            }
        }
        if !rec.valid {
            return vec4<f32>(0.0);
        }
    }

    let surface = rec.surface;
    let roughness = surface.b;
    let depth = rec.depth;
    let dist = linear_dist(depth);
    let uv = (vec2<f32>(px) + vec2<f32>(0.5)) * u.viewport.zw;
    let p = view_pos(uv, depth);
    let n = decode_oct_normal_01(surface.xy);
    let is_persp = u.proj[3][3] < 0.5;
    let v = select(vec3<f32>(0.0, 0.0, -1.0), normalize(p), is_persp);

    let alpha = roughness * roughness;
    let xi = spatial_temporal_xi(half_px, u.temporal.x);
    let h = sample_ggx_vndf(-v, n, alpha, xi);
    var r = reflect(v, h);
    if dot(n, r) <= 1e-3 {
        r = reflect(v, n);
    }
    // Rays pointing back toward the camera have zero `1.0 - smoothstep(0.3, 0.7, r.z)` confidence.
    if r.z >= 0.7 {
        return vec4<f32>(0.0);
    }

    let px_size = select(1.0, dist, is_persp) * 2.0 / max(abs(u.proj[1][1]) * u.viewport.y, 1e-4);
    let origin = p + n * (px_size * 2.0);
    var len = u.params.x;
    let near = u.params3.x;
    if is_persp && origin.z + r.z * len > -near {
        len = (-near - origin.z) / select(r.z, 1e-5, abs(r.z) < 1e-5) * 0.999;
    }
    if len <= 0.0 {
        return vec4<f32>(0.0);
    }

    let min_level = select(0, min(1, i32(u.params2.y)), roughness > 0.24);
    let step_budget = max(
        i32(round(u.params2.x * mix(1.0, 0.62, clamp((roughness - 0.1) * 2.2, 0.0, 1.0)))),
        6,
    );
    let hit = trace(project(origin), project(origin + r * len), full_max, min_level, step_budget);
    if hit.w < 0.5 {
        return vec4<f32>(0.0);
    }
    let hit_uv = clamp(hit.xy * u.viewport.zw, vec2<f32>(0.0), vec2<f32>(1.0));
    let hit_pos = view_pos(hit_uv, hit.z);
    let travel = distance(hit_pos, p);

    let edge = min(min(hit_uv.x, 1.0 - hit_uv.x), min(hit_uv.y, 1.0 - hit_uv.y));
    var ray_conf = smoothstep(0.0, max(u.params2.z, 1e-4), edge);
    ray_conf *= 1.0 - smoothstep(0.8, 1.0, travel / max(u.params.x, 1e-4));
    ray_conf *= 1.0 - smoothstep(0.3, 0.7, r.z);
    if ray_conf <= 1e-4 {
        return vec4<f32>(0.0);
    }
    return vec4<f32>(hit_uv.x, hit_uv.y, clamp(1.0 - hit.z, 0.0, 1.0), clamp(ray_conf, 1e-3, 1.0));
}
"#;

/// Half-resolution Spatial GGX BRDF ray reuse + virtual-depth / velocity temporal reprojection +
/// variance-guided `3×3` YCoCg neighborhood clamp (`1/4` pixel count and `1/4` history VRAM).
#[cfg(feature = "postfx-extended")]
pub(super) const SSR_FILTER_WGSL: &str = r#"
@group(0) @binding(2) var color_tex: texture_2d<f32>;
@group(0) @binding(3) var trace_hit_tex: texture_2d<f32>;
@group(0) @binding(4) var surface_nr_tex: texture_2d<f32>;
@group(0) @binding(5) var surface_f0_tex: texture_2d<f32>;
@group(0) @binding(6) var surface_depth_tex: texture_depth_2d;
@group(0) @binding(7) var pyramid_tex: texture_2d<f32>;
@group(0) @binding(8) var tri_sampler: sampler;
@group(0) @binding(9) var history_tex: texture_2d<f32>;
@group(0) @binding(10) var velocity_tex: texture_2d<f32>;
@group(0) @binding(11) var motion_depth_tex: texture_depth_2d;

fn d_ggx(ndoth: f32, alpha: f32) -> f32 {
    let a2 = alpha * alpha;
    let denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
    return a2 / max(PI * denom * denom, 1e-7);
}

fn rgb_to_ycocg(c: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        0.25 * c.r + 0.5 * c.g + 0.25 * c.b,
        0.5 * c.r - 0.5 * c.b,
        -0.25 * c.r + 0.5 * c.g - 0.25 * c.b,
    );
}

fn ycocg_to_rgb(c: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(c.x + c.y - c.z, c.x + c.z, c.x - c.y - c.z);
}

fn clip_to_box(lo: vec3<f32>, hi: vec3<f32>, history: vec3<f32>) -> vec3<f32> {
    let center = 0.5 * (hi + lo);
    let extent = max(0.5 * (hi - lo), vec3<f32>(1e-3 + 1e-2 * max(center.x, 0.0)));
    let offset = history - center;
    let units = abs(offset / extent);
    return center + offset / max(max(units.x, max(units.y, units.z)), 1.0);
}

struct FilterReceiver {
    surface: vec4<f32>,
    depth: f32,
    valid: bool,
};

fn load_valid_filter_receiver(px: vec2<i32>, max_roughness: f32) -> FilterReceiver {
    let invalid = FilterReceiver(vec4<f32>(0.0), 1.0, false);
    let depth = load_depth(px);
    if depth >= 0.99999 {
        return invalid;
    }
    let surface = textureLoad(surface_nr_tex, px, 0);
    if surface.a < 0.5 || surface.b >= max_roughness {
        return invalid;
    }
    let surface_f0 = textureLoad(surface_f0_tex, px, 0);
    if surface_f0.a <= 1e-3 {
        return invalid;
    }
    let s_depth = textureLoad(surface_depth_tex, px, 0);
    if abs(s_depth - depth) <= 1e-5 {
        return FilterReceiver(surface, depth, true);
    }
    let dist = linear_dist(depth);
    if abs(linear_dist(s_depth) - dist) <= 0.02 * dist + 0.005 {
        return FilterReceiver(surface, depth, true);
    }
    return invalid;
}

fn sample_prefiltered_hdr(hit_uv: vec2<f32>, cone_lod: f32) -> vec3<f32> {
    if cone_lod >= 1.0 {
        return clamp(
            textureSampleLevel(
                pyramid_tex,
                tri_sampler,
                hit_uv,
                clamp(cone_lod - 1.0, 0.0, u.params2.w),
            ).rgb,
            vec3<f32>(0.0),
            vec3<f32>(65000.0),
        );
    }
    let sharp = clamp(
        textureSampleLevel(color_tex, tri_sampler, hit_uv, 0.0).rgb,
        vec3<f32>(0.0),
        vec3<f32>(65000.0),
    );
    if cone_lod <= 0.05 {
        return sharp;
    }
    let half_c = clamp(
        textureSampleLevel(pyramid_tex, tri_sampler, hit_uv, 0.0).rgb,
        vec3<f32>(0.0),
        vec3<f32>(65000.0),
    );
    return mix(sharp, half_c, cone_lod);
}

@fragment
fn fs_ssr_filter(in: FsOut) -> @location(0) vec4<f32> {
    let half_max = max(vec2<i32>(u.half_viewport.xy) - vec2<i32>(1), vec2<i32>(0));
    let full_max = max(vec2<i32>(u.viewport.xy) - vec2<i32>(1), vec2<i32>(0));
    let half_px = clamp(vec2<i32>(in.position.xy), vec2<i32>(0), half_max);
    let base_px = half_px * 2;
    let max_roughness = u.params.w;

    // Temporally stationary, spatially dithered 2x2 sub-pixel selection prevents half-res texels
    // on normal-mapped / grout-lined floors from jumping between glossy tile and dry grout at 60 Hz.
    let sub_seed = u32(half_px.x) ^ (u32(half_px.y) * 3u);
    var px = clamp(base_px + quad_subpixel(sub_seed), vec2<i32>(0), full_max);
    var rec = load_valid_filter_receiver(px, max_roughness);
    if !rec.valid {
        for (var alt: u32 = 1u; alt < 4u; alt = alt + 1u) {
            let cand = clamp(base_px + quad_subpixel(sub_seed + alt), vec2<i32>(0), full_max);
            let cand_rec = load_valid_filter_receiver(cand, max_roughness);
            if cand_rec.valid {
                px = cand;
                rec = cand_rec;
                break;
            }
        }
        if !rec.valid {
            return vec4<f32>(0.0);
        }
    }

    let surface = rec.surface;
    let roughness = surface.b;
    let depth = rec.depth;
    let dist = linear_dist(depth);
    let uv = (vec2<f32>(px) + vec2<f32>(0.5)) * u.viewport.zw;
    let p = view_pos(uv, depth);
    let n = decode_oct_normal_01(surface.xy);
    let is_persp = u.proj[3][3] < 0.5;
    let v = select(vec3<f32>(0.0, 0.0, -1.0), normalize(p), is_persp);

    let rough2 = roughness * roughness;
    let eff_alpha = max(rough2, 0.012);
    let cone_scale = rough2 * 0.4;
    let karis_scale = 0.18 * roughness;
    let px_center = vec2<f32>(px) + vec2<f32>(0.5);

    var sum_rad = vec3<f32>(0.0);
    var sum_rad_w = 0.0;
    var sum_conf = 0.0;
    var sum_total_w = 0.0;
    var sum_dist = 0.0;
    var sum_hit_w = 0.0;

    var m1 = vec3<f32>(0.0);
    var m2 = vec3<f32>(0.0);
    var lo = vec3<f32>(1e20);
    var hi = vec3<f32>(-1e20);
    var conf_lo = 1.0;
    var conf_hi = 0.0;
    var hit_count: i32 = 0;

    let diag = (((u32(half_px.x) + u32(half_px.y)) & 1u) != 0u);
    for (var k: i32 = 0; k < 5; k = k + 1) {
        var off = vec2<i32>(0, 0);
        if k == 1 {
            off = select(vec2<i32>(1, 0), vec2<i32>(1, 1), diag);
        } else if k == 2 {
            off = select(vec2<i32>(-1, 0), vec2<i32>(-1, 1), diag);
        } else if k == 3 {
            off = select(vec2<i32>(0, 1), vec2<i32>(1, -1), diag);
        } else if k == 4 {
            off = select(vec2<i32>(0, -1), vec2<i32>(-1, -1), diag);
        }
        let tap_half = clamp(half_px + off, vec2<i32>(0), half_max);
        let w_spatial = select(0.58, 1.0, k == 0);
        let hit = textureLoad(trace_hit_tex, tap_half, 0);
        if hit.w <= 1e-4 {
            sum_total_w += w_spatial * 0.35;
            conf_lo = 0.0;
            continue;
        }
        let hit_depth = clamp(1.0 - hit.z, 0.0, 0.99999);
        let p_hit = view_pos(hit.xy, hit_depth);
        let to_hit = p_hit - p;
        let d_hit = length(to_hit);
        let l = to_hit / max(d_hit, 1e-4);
        let ndotl = max(dot(n, l), 0.0);
        if ndotl <= 1e-3 {
            continue;
        }
        let h_vec = normalize(l - v);
        let ndoth = max(dot(n, h_vec), 0.0);
        let w_ggx = clamp(d_ggx(ndoth, eff_alpha) * max(ndotl, 0.05), 1e-3, 24.0);
        let w = w_spatial * w_ggx;

        let cone_px = cone_scale * distance(hit.xy * u.viewport.xy, px_center);
        let cone_lod = log2(max(cone_px, 1.0));
        let tap_rgb = sample_prefiltered_hdr(hit.xy, cone_lod);
        let tap_lum = dot(tap_rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
        let karis = 1.0 / (1.0 + tap_lum * karis_scale);
        let wk = w * karis;

        sum_rad += tap_rgb * wk;
        sum_rad_w += wk;
        sum_conf += hit.w * w;
        sum_total_w += w;
        sum_dist += d_hit * w;
        sum_hit_w += w;

        let y = rgb_to_ycocg(tap_rgb);
        m1 += y;
        m2 += y * y;
        lo = min(lo, y);
        hi = max(hi, y);
        conf_lo = min(conf_lo, hit.w);
        conf_hi = max(conf_hi, hit.w);
        hit_count = hit_count + 1;
    }

    var current_rgb = vec3<f32>(0.0);
    var current_conf = 0.0;
    var avg_hit_dist = 0.0;
    if hit_count > 0 && sum_rad_w > 1e-6 {
        current_rgb = sum_rad / sum_rad_w;
        current_conf = clamp(sum_conf / max(sum_total_w, 1e-5), 0.0, 1.0);
        avg_hit_dist = sum_dist / max(sum_hit_w, 1e-5);
        let cy = rgb_to_ycocg(current_rgb);
        lo = min(lo, cy);
        hi = max(hi, cy);
        conf_lo = min(conf_lo, current_conf);
        conf_hi = max(conf_hi, current_conf);
    } else {
        lo = vec3<f32>(0.0);
        hi = vec3<f32>(0.0);
        conf_lo = 0.0;
        conf_hi = 0.0;
    }

    var final_rgb = current_rgb;
    var final_conf = current_conf;

    if u.temporal.z > 0.5 && u.temporal.y > 0.0 {
        let ndc_xy = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
        let surf_h = u.reproject * vec4<f32>(ndc_xy, depth, 1.0);
        var surf_prev_uv = vec2<f32>(-1.0);
        if surf_h.w > 1e-6 {
            let s_ndc = surf_h.xy / surf_h.w;
            surf_prev_uv = vec2<f32>(s_ndc.x * 0.5 + 0.5, 0.5 - s_ndc.y * 0.5);
        }
        var has_obj_motion = false;
        if u.temporal.w > 0.5 {
            let m_depth = textureLoad(motion_depth_tex, px, 0);
            if m_depth < 1.0 && abs(m_depth - depth) <= 0.02 * max(1.0 - depth, 1e-4) + 1e-5 {
                surf_prev_uv = uv - textureLoad(velocity_tex, px, 0).xy;
                has_obj_motion = true;
            }
        }

        var prev_uv = surf_prev_uv;
        if !has_obj_motion && is_persp && avg_hit_dist > 1e-3 {
            let virt_vz = -(dist + avg_hit_dist);
            let virt_denom = u.proj[2].w * virt_vz + u.proj[3].w;
            let virt_clip_z = (u.proj[2].z * virt_vz + u.proj[3].z)
                / select(virt_denom, 1e-6, abs(virt_denom) < 1e-6);
            let virt_h = u.reproject * vec4<f32>(ndc_xy, clamp(virt_clip_z, 0.0, 0.99999), 1.0);
            if virt_h.w > 1e-6 {
                let v_ndc = virt_h.xy / virt_h.w;
                let virt_prev_uv = vec2<f32>(v_ndc.x * 0.5 + 0.5, 0.5 - v_ndc.y * 0.5);
                let surf_blend = clamp(roughness * 2.2, 0.0, 1.0);
                let candidate = mix(virt_prev_uv, surf_prev_uv, surf_blend);
                if all(candidate >= vec2<f32>(0.0)) && all(candidate <= vec2<f32>(1.0)) {
                    prev_uv = candidate;
                }
            }
        }

        if all(prev_uv >= vec2<f32>(0.0)) && all(prev_uv <= vec2<f32>(1.0)) {
            let hist = textureSampleLevel(history_tex, tri_sampler, prev_uv, 0.0);
            let n_samples = max(f32(hit_count), 1.0);
            let mean = m1 / n_samples;
            let sigma = sqrt(max(m2 / n_samples - mean * mean, vec3<f32>(0.0)));
            let gamma = mix(1.0, 1.75, clamp(roughness * 2.5, 0.0, 1.0));
            let box_lo = select(vec3<f32>(0.0), max(mean - gamma * sigma, lo), hit_count > 0);
            let box_hi = select(vec3<f32>(0.0), min(mean + gamma * sigma, hi), hit_count > 0);
            let clipped = clip_to_box(
                box_lo,
                box_hi,
                rgb_to_ycocg(clamp(hist.rgb, vec3<f32>(0.0), vec3<f32>(65000.0))),
            );
            let hist_rgb = clamp(ycocg_to_rgb(clipped), vec3<f32>(0.0), vec3<f32>(65000.0));
            let hist_conf = clamp(hist.a, max(conf_lo - 0.12, 0.0), min(conf_hi + 0.12, 1.0));

            let motion_px = length((uv - prev_uv) * u.viewport.xy);
            let rough_w = mix(0.6, 1.0, clamp(roughness * 4.0, 0.0, 1.0));
            let motion_atten = 1.0 - 0.4 * clamp(motion_px / 24.0, 0.0, 1.0);
            let blend = clamp(u.temporal.y * rough_w * motion_atten, 0.0, 0.93);

            final_rgb = mix(current_rgb, hist_rgb, blend);
            final_conf = mix(current_conf, hist_conf, blend);
        }
    }

    return vec4<f32>(final_rgb, final_conf);
}
"#;

/// Lightweight full-resolution bilateral + normal-steered mirror composite over HDR scene color.
#[cfg(feature = "postfx-extended")]
pub(super) const SSR_COMPOSITE_WGSL: &str = r#"
@group(0) @binding(2) var color_tex: texture_2d<f32>;
@group(0) @binding(3) var trace_hit_tex: texture_2d<f32>;
@group(0) @binding(4) var refl_half_tex: texture_2d<f32>;
@group(0) @binding(5) var surface_nr_tex: texture_2d<f32>;
@group(0) @binding(6) var surface_f0_tex: texture_2d<f32>;
@group(0) @binding(7) var surface_depth_tex: texture_depth_2d;
@group(0) @binding(8) var tri_sampler: sampler;

fn pow5(x: f32) -> f32 {
    let x2 = x * x;
    return x2 * x2 * x;
}

@fragment
fn fs_ssr_composite(in: FsOut) -> @location(0) vec4<f32> {
    let full_max = max(vec2<i32>(u.viewport.xy) - vec2<i32>(1), vec2<i32>(0));
    let px = clamp(vec2<i32>(in.position.xy), vec2<i32>(0), full_max);
    let color = textureLoad(color_tex, px, 0);
    let base = vec4<f32>(clamp(color.rgb, vec3<f32>(0.0), vec3<f32>(65000.0)), color.a);

    let depth = load_depth(px);
    if depth >= 0.99999 {
        return base;
    }
    let surface = textureLoad(surface_nr_tex, px, 0);
    let roughness = surface.b;
    let max_roughness = u.params.w;
    if surface.a < 0.5 || roughness >= max_roughness {
        return base;
    }
    let surface_f0 = textureLoad(surface_f0_tex, px, 0);
    let receiver_mask = surface_f0.a;
    if receiver_mask <= 1e-3 {
        return base;
    }
    let dist = linear_dist(depth);
    let s_depth = textureLoad(surface_depth_tex, px, 0);
    if abs(s_depth - depth) > 1e-5 && abs(linear_dist(s_depth) - dist) > 0.02 * dist + 0.005 {
        return base;
    }

    let uv = (vec2<f32>(px) + vec2<f32>(0.5)) * u.viewport.zw;
    let p = view_pos(uv, depth);
    let n = decode_oct_normal_01(surface.xy);
    let is_persp = u.proj[3][3] < 0.5;
    let v = select(vec3<f32>(0.0, 0.0, -1.0), normalize(p), is_persp);
    let rough_fade = 1.0 - smoothstep(max_roughness * 0.6, max_roughness, roughness);
    let half_max = max(vec2<i32>(u.half_viewport.xy) - vec2<i32>(1), vec2<i32>(0));

    var reflected = vec3<f32>(0.0);
    var ray_conf = 0.0;

    // Rough / glossy bilateral upsample (`2x2` half-res taps weighted by full-res normal & depth).
    if roughness > 0.03 {
        let pos = (vec2<f32>(px) + vec2<f32>(0.5)) * 0.5 - vec2<f32>(0.5);
        let base_h = vec2<i32>(floor(pos));
        let f = pos - floor(pos);
        var b_rgb = vec3<f32>(0.0);
        var b_conf = 0.0;
        var b_w = 0.0;
        let depth_scale = 1.0 / max(0.06 * (1.0 - depth) + 1e-4, 1e-4);
        for (var j: i32 = 0; j <= 1; j = j + 1) {
            for (var i: i32 = 0; i <= 1; i = i + 1) {
                let tap_h = clamp(base_h + vec2<i32>(i, j), vec2<i32>(0), half_max);
                let bil = select(1.0 - f.x, f.x, i == 1) * select(1.0 - f.y, f.y, j == 1);
                let sample_refl = textureLoad(refl_half_tex, tap_h, 0);
                let rep_px = clamp(tap_h * 2, vec2<i32>(0), full_max);
                let tap_s = textureLoad(surface_nr_tex, rep_px, 0);
                var w = bil;
                if tap_s.a >= 0.5 {
                    let tap_n = decode_oct_normal_01(tap_s.xy);
                    let ndot = max(dot(n, tap_n), 0.0);
                    let ndot2 = ndot * ndot;
                    let dw = max(0.0, 1.0 - abs(load_depth(rep_px) - depth) * depth_scale);
                    w *= (ndot2 * ndot2) * dw;
                } else {
                    w *= 0.02;
                }
                b_rgb += sample_refl.rgb * w;
                b_conf += sample_refl.a * w;
                b_w += w;
            }
        }
        if b_w > 1e-4 {
            reflected = b_rgb / b_w;
            ray_conf = b_conf / b_w;
        } else {
            let fb = textureSampleLevel(refl_half_tex, tri_sampler, uv, 0.0);
            reflected = fb.rgb;
            ray_conf = fb.a;
        }
    }

    // Native full-resolution normal-steered mirror lookup only where VNDF cone jitter is zero/minimal.
    let mirror_blend = 1.0 - smoothstep(0.03, 0.075, roughness);
    if mirror_blend > 0.0 {
        let base_h = clamp((px - vec2<i32>(1)) / 2, vec2<i32>(0), half_max);
        var best_hit = vec4<f32>(0.0);
        for (var qy: i32 = 0; qy <= 1; qy = qy + 1) {
            for (var qx: i32 = 0; qx <= 1; qx = qx + 1) {
                let h = textureLoad(trace_hit_tex, clamp(base_h + vec2<i32>(qx, qy), vec2<i32>(0), half_max), 0);
                if h.w > best_hit.w {
                    best_hit = h;
                }
            }
        }
        if best_hit.w > 1e-4 {
            let best_p_hit = view_pos(best_hit.xy, clamp(1.0 - best_hit.z, 0.0, 0.99999));
            let d_mirror = distance(best_p_hit, p);
            let r_mirror = reflect(v, n);
            let steered = project(p + r_mirror * d_mirror);
            var mirror_uv = best_hit.xy;
            if all(steered.xy > vec2<f32>(0.001))
                && all(steered.xy < vec2<f32>(0.999))
                && steered.z > 0.0
                && steered.z < 0.99999
            {
                let steered_px = clamp(vec2<i32>(steered.xy * u.viewport.xy), vec2<i32>(0), full_max);
                let actual_d = linear_dist(load_depth(steered_px));
                let expect_d = linear_dist(steered.z);
                if abs(actual_d - expect_d) <= max(u.params.y * 1.5, 0.08 * dist) {
                    mirror_uv = steered.xy;
                }
            }
            let mirror_rgb = clamp(
                textureSampleLevel(color_tex, tri_sampler, mirror_uv, 0.0).rgb,
                vec3<f32>(0.0),
                vec3<f32>(65000.0),
            );
            reflected = mix(reflected, mirror_rgb, mirror_blend);
            ray_conf = mix(ray_conf, best_hit.w, mirror_blend);
        } else if roughness <= 0.03 {
            ray_conf = 0.0;
        }
    }

    let confidence = clamp(ray_conf * rough_fade, 0.0, 1.0);
    if confidence <= 1e-4 {
        return base;
    }

    let f0 = surface_f0.rgb;
    let ndv = clamp(dot(n, -v), 0.0, 1.0);
    let fresnel = f0 + (max(vec3<f32>(1.0 - roughness), f0) - f0) * pow5(1.0 - ndv);
    let weight = clamp(confidence, 0.0, 1.0) * max(u.params.z, 0.0) * receiver_mask;
    let k_s = clamp(fresnel * weight, vec3<f32>(0.0), vec3<f32>(1.0));
    let base_lum = dot(base.rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
    let direct_shield = clamp((base_lum - 1.0) * 0.5, 0.0, 1.0);
    let metallic_est = clamp((max(f0.r, max(f0.g, f0.b)) - 0.04) / 0.96, 0.0, 1.0);
    let replace_k = k_s * mix(0.25, 1.0, metallic_est) * (1.0 - direct_shield);
    return vec4<f32>(base.rgb * (vec3<f32>(1.0) - replace_k) + reflected * k_s, base.a);
}
"#;
