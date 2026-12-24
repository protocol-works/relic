//! WGSL shaders for [`super::ssr_surface::SsrSurfacePipeline`]: base and surface-detail
//! (`DetailMap`, `Parallax`, `hex_tiling`) variants stamping normal-mapped view-space normals,
//! roughness (including physical wetness/puddles, clearcoat, and specular AA), IOR/metallic
//! specular color (`F0`), and emissive receiver mask.

const SURFACE_HEADER_WGSL: &str = r#"
const TAU: f32 = 6.28318530718;

struct SurfaceCamera {
    view_proj: mat4x4<f32>,
    view: mat4x4<f32>,
    camera_pos: vec4<f32>,
    // `y` = material texture mip bias (negative while TAA upscales).
    irr_fog: vec4<f32>,
    film: array<vec4<f32>, 19>,
};

@group(0) @binding(0) var<uniform> u: SurfaceCamera;

@group(1) @binding(0) var mat_sampler: sampler;
@group(1) @binding(1) var albedo_tex: texture_2d<f32>;
@group(1) @binding(2) var normal_tex: texture_2d<f32>;
@group(1) @binding(3) var roughness_tex: texture_2d<f32>;
@group(1) @binding(4) var emissive_tex: texture_2d<f32>;
@group(1) @binding(5) var ao_tex: texture_2d<f32>;

struct VertIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal_oct: vec2<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) inst_pos_emissive: vec4<f32>,
    @location(4) inst_scale_fog: vec4<f32>,
    @location(5) inst_rot: vec4<f32>,
    @location(6) inst_color_metallic: vec4<f32>,
    @location(7) inst_material: vec4<f32>,
    @location(8) inst_uv_transform: vec4<f32>,
    @location(9) inst_shadow_flags: vec4<f32>,
    @location(10) inst_physical: vec4<f32>,
};

struct VertOut {
    @builtin(position) position: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) @interpolate(flat) color_metallic: vec4<f32>,
    @location(4) @interpolate(flat) mat_params: vec4<f32>,
    @location(5) @interpolate(flat) emissive_wet_fade_ao: vec4<f32>,
    @location(6) @interpolate(flat) physical_cutoff: vec4<f32>,
};

fn quat_rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

fn encode_oct_normal_01(n: vec3<f32>) -> vec2<f32> {
    let inv_l1 = 1.0 / max(abs(n.x) + abs(n.y) + abs(n.z), 1e-6);
    var e = n.xy * inv_l1;
    if n.z < 0.0 {
        let ox = (1.0 - abs(e.y)) * select(-1.0, 1.0, e.x >= 0.0);
        let oy = (1.0 - abs(e.x)) * select(-1.0, 1.0, e.y >= 0.0);
        e = vec2<f32>(ox, oy);
    }
    return clamp(e * 0.5 + vec2<f32>(0.5), vec2<f32>(0.0), vec2<f32>(1.0));
}

fn decode_oct_normal(e: vec2<f32>) -> vec3<f32> {
    var n = vec3<f32>(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
    let t = max(-n.z, 0.0);
    n.x += select(t, -t, n.x >= 0.0);
    n.y += select(t, -t, n.y >= 0.0);
    return normalize(n);
}

fn perturb_normal(
    geom_n: vec3<f32>,
    dp1: vec3<f32>,
    dp2: vec3<f32>,
    duv1: vec2<f32>,
    duv2: vec2<f32>,
    map_rgb: vec3<f32>,
    normal_scale: f32,
) -> vec3<f32> {
    if abs(normal_scale) <= 1e-4 {
        return geom_n;
    }
    let duv_len2 = dot(duv1, duv1) + dot(duv2, duv2);
    let det = duv1.x * duv2.y - duv1.y * duv2.x;
    if abs(det) <= 1e-6 * duv_len2 {
        return geom_n;
    }
    let sign_det = select(-1.0, 1.0, det >= 0.0);
    let pu = (dp1 * duv2.y - dp2 * duv1.y) * sign_det;
    let pv = (dp2 * duv1.x - dp1 * duv2.x) * sign_det;
    let t_ortho = pu - geom_n * dot(geom_n, pu);
    let b_ortho = pv - geom_n * dot(geom_n, pv);
    let t_len2 = dot(t_ortho, t_ortho);
    let b_len2 = dot(b_ortho, b_ortho);
    let frame_len2 = (dot(dp1, dp1) + dot(dp2, dp2)) * duv_len2;
    if t_len2 <= 1e-8 * frame_len2 || b_len2 <= 1e-8 * frame_len2 {
        return geom_n;
    }
    let t = t_ortho * inverseSqrt(t_len2);
    let b = b_ortho * inverseSqrt(b_len2);
    let ts_n = vec3<f32>(
        (map_rgb.x * 2.0 - 1.0) * normal_scale,
        (map_rgb.y * 2.0 - 1.0) * normal_scale,
        max(map_rgb.z * 2.0 - 1.0, 1e-3),
    );
    return normalize(t * ts_n.x + b * ts_n.y + geom_n * ts_n.z);
}

fn unpack_ao_intensity(packed: f32) -> f32 {
    if packed >= 0.0 {
        return clamp(packed, 0.0, 1.0);
    }
    let bits = u32(floor(-packed + 0.5));
    return f32((bits >> 17u) & 127u) * (1.0 / 127.0);
}

struct WetSurface {
    albedo: vec3<f32>,
    raw_roughness: f32,
    n: vec3<f32>,
    dielec_f0: f32,
    clearcoat: f32,
    cc_raw_roughness: f32,
};

fn decode_instance_wetness(raw_fog_wet: f32) -> f32 {
    return clamp(select(-raw_fog_wet, raw_fog_wet - 1.0, raw_fog_wet >= 0.5), 0.0, 1.0);
}

fn apply_material_wetness(
    wetness: f32,
    albedo: vec3<f32>,
    metallic: f32,
    raw_roughness: f32,
    n: vec3<f32>,
    geom_n: vec3<f32>,
    height_alpha: f32,
    ao: f32,
    dielec_f0: f32,
    clearcoat: f32,
    cc_raw_roughness: f32,
) -> WetSurface {
    var out: WetSurface;
    out.albedo = albedo;
    out.raw_roughness = raw_roughness;
    out.n = n;
    out.dielec_f0 = dielec_f0;
    out.clearcoat = clearcoat;
    out.cc_raw_roughness = cc_raw_roughness;
    if wetness <= 1e-4 {
        return out;
    }
    let height_cavity = 1.0 - clamp(height_alpha, 0.0, 1.0);
    let ao_cavity = 1.0 - clamp(ao, 0.0, 1.0);
    let normal_cavity = clamp((1.0 - clamp(dot(n, geom_n), 0.0, 1.0)) * 2.5, 0.0, 1.0);
    let depression = clamp(
        max(height_cavity, max(ao_cavity * 0.85, normal_cavity * 0.65)),
        0.0,
        1.0,
    );
    let cavity_wick = depression * 0.55;
    let damp = smoothstep(
        0.0,
        0.75,
        clamp(wetness * (1.0 + cavity_wick) + cavity_wick * wetness, 0.0, 1.0),
    );
    let puddle = smoothstep(0.35, 1.0, clamp(wetness * (0.65 + 0.55 * depression), 0.0, 1.0));
    let wet_film = clamp(damp * 0.5 + puddle * 0.5, 0.0, 1.0);

    let porosity = (1.0 - metallic) * clamp(raw_roughness * 1.15, 0.12, 1.0);
    let porous_wet = damp * porosity;
    out.albedo = pow(max(albedo, vec3<f32>(1e-4)), vec3<f32>(1.0 + 0.35 * porous_wet))
        * mix(1.0, 0.42, porous_wet);

    out.raw_roughness = mix(raw_roughness, 0.045, clamp(damp * 0.55 + puddle * 0.45, 0.0, 0.96));
    out.n = normalize(mix(n, geom_n, puddle * 0.75));
    out.dielec_f0 = mix(dielec_f0, max(dielec_f0, 0.055), wet_film);
    out.clearcoat = max(clearcoat, wet_film * 0.65);
    let water_coat_rough = mix(0.16, 0.045, puddle);
    out.cc_raw_roughness = select(
        min(cc_raw_roughness, water_coat_rough),
        water_coat_rough,
        clearcoat <= 1e-4,
    );
    return out;
}

fn specular_aa_roughness(raw_roughness: f32, dn1: vec3<f32>, dn2: vec3<f32>) -> f32 {
    // Tokuyoshi & Kaplanyan: the shading normal's screen-space variance widens the GGX lobe
    // in alpha^2 space (alpha = roughness^2), capped at kappa = 0.18 per pixel.
    let kernel_alpha2 = min(0.5 * (dot(dn1, dn1) + dot(dn2, dn2)), 0.18);
    let alpha = raw_roughness * raw_roughness;
    return clamp(sqrt(sqrt(alpha * alpha + kernel_alpha2)), 0.04, 1.0);
}

@vertex
fn vs_surface(v: VertIn) -> VertOut {
    let scale = v.inst_scale_fog.xyz;
    let world_pos = v.inst_pos_emissive.xyz + quat_rotate(v.inst_rot, v.pos * scale);
    let safe_scale = select(scale, vec3<f32>(1.0), abs(scale) < vec3<f32>(1e-6));
    let local_normal = decode_oct_normal(v.normal_oct);
    let world_normal = quat_rotate(v.inst_rot, local_normal / safe_scale);

    var out: VertOut;
    out.position = u.view_proj * vec4<f32>(world_pos, 1.0);
    out.world_pos = world_pos;
    out.world_normal = world_normal;
    out.uv = v.uv * v.inst_uv_transform.xy + v.inst_uv_transform.zw;
    out.color_metallic = v.inst_color_metallic;
    out.mat_params = v.inst_material;
    out.emissive_wet_fade_ao = vec4<f32>(
        v.inst_pos_emissive.w,
        v.inst_scale_fog.w,
        v.inst_shadow_flags.x,
        v.inst_shadow_flags.y,
    );
    out.physical_cutoff = vec4<f32>(
        v.inst_physical.x,
        v.inst_physical.y,
        v.inst_physical.w,
        v.inst_shadow_flags.z,
    );
    return out;
}

struct SurfaceOut {
    @location(0) normal_roughness: vec4<f32>,
    @location(1) specular: vec4<f32>,
};
"#;

const SURFACE_DETAIL_EXT_WGSL: &str = r#"
struct SurfaceDetail {
    detail_uv: vec4<f32>,
    detail: vec4<f32>,
    parallax: vec4<f32>,
    parallax_fade: vec4<f32>,
};

@group(2) @binding(0) var detail_tex: texture_2d<f32>;
@group(2) @binding(1) var<uniform> surface_detail: SurfaceDetail;
@group(2) @binding(2) var detail_sampler: sampler;

const DETAIL_NEUTRAL: f32 = 128.0 / 255.0;
const MAX_PARALLAX_STEPS: u32 = 64u;
const PARALLAX_MIN_COS: f32 = 0.08;

fn sample_detail(uv: vec2<f32>, duv1: vec2<f32>, duv2: vec2<f32>) -> vec4<f32> {
    var texel = vec4<f32>(DETAIL_NEUTRAL, DETAIL_NEUTRAL, DETAIL_NEUTRAL, 1.0);
    if surface_detail.detail.w > 0.5 {
        let scale = surface_detail.detail_uv.xy;
        let detail_uv = uv * scale + surface_detail.detail_uv.zw;
        texel = textureSampleGrad(detail_tex, detail_sampler, detail_uv, duv1 * scale, duv2 * scale);
    }
    return texel;
}

fn detail_albedo(base: vec3<f32>, texel: vec4<f32>, weight: f32) -> vec3<f32> {
    let full = texel.r * (255.0 / 128.0);
    return base * (1.0 + (full - 1.0) * clamp(weight, 0.0, 1.0));
}

fn decode_detail_normal(texel: vec4<f32>, weight: f32) -> vec3<f32> {
    let xy = (texel.gb * 255.0 - vec2<f32>(128.0)) * (clamp(weight, 0.0, 1.0) / 127.0);
    let z = sqrt(max(1.0 - dot(xy, xy), 0.0));
    let n = vec3<f32>(xy, z);
    let len2 = dot(n, n);
    return select(vec3<f32>(0.0, 0.0, 1.0), n * inverseSqrt(len2), len2 > 1e-12);
}

fn blend_detail_normal(base: vec3<f32>, detail: vec3<f32>) -> vec3<f32> {
    let t = base + vec3<f32>(0.0, 0.0, 1.0);
    let d = detail * vec3<f32>(-1.0, -1.0, 1.0);
    return normalize(t * (dot(t, d) / t.z) - d);
}

fn perturb_normal_detailed(
    geom_n: vec3<f32>,
    dp1: vec3<f32>,
    dp2: vec3<f32>,
    duv1: vec2<f32>,
    duv2: vec2<f32>,
    map_rgb: vec3<f32>,
    normal_scale: f32,
    detail: vec3<f32>,
) -> vec3<f32> {
    let duv_len2 = dot(duv1, duv1) + dot(duv2, duv2);
    let det = duv1.x * duv2.y - duv1.y * duv2.x;
    if abs(det) <= 1e-6 * duv_len2 {
        return geom_n;
    }
    let sign_det = select(-1.0, 1.0, det >= 0.0);
    let pu = (dp1 * duv2.y - dp2 * duv1.y) * sign_det;
    let pv = (dp2 * duv1.x - dp1 * duv2.x) * sign_det;
    let t_ortho = pu - geom_n * dot(geom_n, pu);
    let b_ortho = pv - geom_n * dot(geom_n, pv);
    let t_len2 = dot(t_ortho, t_ortho);
    let b_len2 = dot(b_ortho, b_ortho);
    let frame_len2 = (dot(dp1, dp1) + dot(dp2, dp2)) * duv_len2;
    if t_len2 <= 1e-8 * frame_len2 || b_len2 <= 1e-8 * frame_len2 {
        return geom_n;
    }
    let t = t_ortho * inverseSqrt(t_len2);
    let b = b_ortho * inverseSqrt(b_len2);
    let base = normalize(vec3<f32>(
        (map_rgb.x * 2.0 - 1.0) * normal_scale,
        (map_rgb.y * 2.0 - 1.0) * normal_scale,
        max(map_rgb.z * 2.0 - 1.0, 1e-3),
    ));
    let ts_n = blend_detail_normal(base, detail);
    return normalize(t * ts_n.x + b * ts_n.y + geom_n * ts_n.z);
}

fn parallax_fade(distance: f32) -> f32 {
    let start = surface_detail.parallax_fade.x;
    let end = surface_detail.parallax_fade.y;
    let span = end - start;
    if span <= 0.0 {
        return select(0.0, 1.0, distance < end);
    }
    let t = clamp((distance - start) / span, 0.0, 1.0);
    return 1.0 - t * t * (3.0 - 2.0 * t);
}

fn parallax_steps(cos_view: f32) -> u32 {
    let min_steps = surface_detail.parallax.y;
    let max_steps = surface_detail.parallax.z;
    let steps = floor(max_steps + (min_steps - max_steps) * clamp(cos_view, 0.0, 1.0) + 0.5);
    return clamp(u32(steps), 1u, MAX_PARALLAX_STEPS);
}

fn parallax_depth(uv: vec2<f32>, duv1: vec2<f32>, duv2: vec2<f32>) -> f32 {
    let lod_scale = exp2(u.irr_fog.y);
    return 1.0 - textureSampleGrad(normal_tex, mat_sampler, uv, duv1 * lod_scale, duv2 * lod_scale).a;
}

fn parallax_march(
    uv: vec2<f32>,
    shift: vec2<f32>,
    steps: u32,
    duv1: vec2<f32>,
    duv2: vec2<f32>,
) -> vec2<f32> {
    let layer = 1.0 / f32(steps);
    let delta = shift * layer;
    var at = uv;
    var depth = 0.0;
    var below = parallax_depth(at, duv1, duv2);
    var prev_at = at;
    var prev_depth = depth;
    var prev_below = below;
    for (var i = 0u; i < steps; i = i + 1u) {
        if depth >= below {
            break;
        }
        prev_at = at;
        prev_depth = depth;
        prev_below = below;
        at = at + delta;
        depth = depth + layer;
        below = parallax_depth(at, duv1, duv2);
    }
    let after = below - depth;
    let before = prev_below - prev_depth;
    let denom = after - before;
    let refined = abs(denom) > 1e-6;
    let back = select(0.0, clamp(after / select(1.0, denom, refined), 0.0, 1.0), refined);
    return mix(at, prev_at, back);
}

fn parallax_uv(
    uv: vec2<f32>,
    world_pos: vec3<f32>,
    n: vec3<f32>,
    dp1: vec3<f32>,
    dp2: vec3<f32>,
    duv1: vec2<f32>,
    duv2: vec2<f32>,
) -> vec2<f32> {
    var result = uv;
    let scale = surface_detail.parallax.x;
    if scale > 0.0 {
        let to_eye = u.camera_pos.xyz - world_pos;
        let distance = length(to_eye);
        let v = to_eye / max(distance, 1e-6);
        let cos_view = dot(v, n);
        let fade = parallax_fade(distance);
        let sigma_x = cross(dp2, n);
        let sigma_y = cross(n, dp1);
        let det = dot(dp1, sigma_x);
        if fade > 0.0 && cos_view > 0.0 && abs(det) > 1e-30 {
            let grad_u = (sigma_x * duv1.x + sigma_y * duv2.x) / det;
            let grad_v = (sigma_x * duv1.y + sigma_y * duv2.y) / det;
            let len_u = length(grad_u);
            let len_v = length(grad_v);
            if min(len_u, len_v) > 1e-4 * max(len_u, len_v) {
                let repeat = inverseSqrt(len_u * len_v);
                let along = v - n * cos_view;
                let toward_eye = vec2<f32>(dot(along, grad_u), dot(along, grad_v)) * repeat;
                let shift = -toward_eye / max(cos_view, PARALLAX_MIN_COS) * (scale * fade);
                result = parallax_march(uv, shift, parallax_steps(cos_view), duv1, duv2);
            }
        }
    }
    return result;
}

struct HexTileSetup {
    uv1: vec2<f32>,
    uv2: vec2<f32>,
    uv3: vec2<f32>,
    gx1: vec2<f32>,
    gy1: vec2<f32>,
    gx2: vec2<f32>,
    gy2: vec2<f32>,
    gx3: vec2<f32>,
    gy3: vec2<f32>,
    cs1: vec2<f32>,
    cs2: vec2<f32>,
    cs3: vec2<f32>,
    weights: vec3<f32>,
};

fn hex_hash3(v: vec2<f32>) -> vec3<f32> {
    let p = vec2<i32>(floor(v + vec2<f32>(0.5)));
    var h = bitcast<vec3<u32>>(vec3<i32>(p.x, p.y, ((p.x * 73856093) ^ (p.y * 19349663))));
    h = h * 1664525u + vec3<u32>(1013904223u);
    h.x += h.y * h.z;
    h.y += h.z * h.x;
    h.z += h.x * h.y;
    h = (h ^ (h >> vec3<u32>(16u)));
    h.x += h.y * h.z;
    h.y += h.z * h.x;
    h.z += h.x * h.y;
    return vec3<f32>(h & vec3<u32>(0x00ffffffu)) * (1.0 / 16777216.0);
}

fn hex_rot2(v: vec2<f32>, cs: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(v.x * cs.x - v.y * cs.y, v.x * cs.y + v.y * cs.x);
}

fn hex_inv_rot2(v: vec2<f32>, cs: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(v.x * cs.x + v.y * cs.y, -v.x * cs.y + v.y * cs.x);
}

fn hex_tile_setup(uv: vec2<f32>, gx: vec2<f32>, gy: vec2<f32>) -> HexTileSetup {
    let s = vec2<f32>(uv.x - uv.y * 0.57735027, uv.y * 1.15470054);
    let base_id = floor(s);
    let f = s - base_id;
    let z = 1.0 - f.x - f.y;

    var v1: vec2<f32>;
    var v2: vec2<f32>;
    var v3: vec2<f32>;
    var w: vec3<f32>;
    if z > 0.0 {
        v1 = base_id;
        v2 = base_id + vec2<f32>(1.0, 0.0);
        v3 = base_id + vec2<f32>(0.0, 1.0);
        w = vec3<f32>(z, f.x, f.y);
    } else {
        v1 = base_id + vec2<f32>(1.0, 1.0);
        v2 = base_id + vec2<f32>(1.0, 0.0);
        v3 = base_id + vec2<f32>(0.0, 1.0);
        w = vec3<f32>(-z, 1.0 - f.y, 1.0 - f.x);
    }
    let w_pow = pow(max(w, vec3<f32>(1e-5)), vec3<f32>(7.0));
    let weights = w_pow / (w_pow.x + w_pow.y + w_pow.z);

    let h1 = hex_hash3(v1);
    let h2 = hex_hash3(v2);
    let h3 = hex_hash3(v3);
    let a1 = h1.z * TAU;
    let a2 = h2.z * TAU;
    let a3 = h3.z * TAU;

    var out: HexTileSetup;
    out.cs1 = vec2<f32>(cos(a1), sin(a1));
    out.cs2 = vec2<f32>(cos(a2), sin(a2));
    out.cs3 = vec2<f32>(cos(a3), sin(a3));
    out.uv1 = hex_rot2(uv, out.cs1) + h1.xy;
    out.uv2 = hex_rot2(uv, out.cs2) + h2.xy;
    out.uv3 = hex_rot2(uv, out.cs3) + h3.xy;
    out.gx1 = hex_rot2(gx, out.cs1);
    out.gy1 = hex_rot2(gy, out.cs1);
    out.gx2 = hex_rot2(gx, out.cs2);
    out.gy2 = hex_rot2(gy, out.cs2);
    out.gx3 = hex_rot2(gx, out.cs3);
    out.gy3 = hex_rot2(gy, out.cs3);
    out.weights = weights;
    return out;
}

fn hex_sample_rgba(tex: texture_2d<f32>, samp: sampler, ht: HexTileSetup) -> vec4<f32> {
    let c1 = textureSampleGrad(tex, samp, ht.uv1, ht.gx1, ht.gy1);
    let c2 = textureSampleGrad(tex, samp, ht.uv2, ht.gx2, ht.gy2);
    let c3 = textureSampleGrad(tex, samp, ht.uv3, ht.gx3, ht.gy3);
    return c1 * ht.weights.x + c2 * ht.weights.y + c3 * ht.weights.z;
}

fn hex_sample_normal(tex: texture_2d<f32>, samp: sampler, ht: HexTileSetup) -> vec4<f32> {
    let t1 = textureSampleGrad(tex, samp, ht.uv1, ht.gx1, ht.gy1);
    let t2 = textureSampleGrad(tex, samp, ht.uv2, ht.gx2, ht.gy2);
    let t3 = textureSampleGrad(tex, samp, ht.uv3, ht.gx3, ht.gy3);
    let n1 = vec3<f32>(hex_inv_rot2(t1.xy * 2.0 - vec2<f32>(1.0), ht.cs1), t1.z * 2.0 - 1.0);
    let n2 = vec3<f32>(hex_inv_rot2(t2.xy * 2.0 - vec2<f32>(1.0), ht.cs2), t2.z * 2.0 - 1.0);
    let n3 = vec3<f32>(hex_inv_rot2(t3.xy * 2.0 - vec2<f32>(1.0), ht.cs3), t3.z * 2.0 - 1.0);
    let blended = normalize(n1 * ht.weights.x + n2 * ht.weights.y + n3 * ht.weights.z);
    let height = t1.a * ht.weights.x + t2.a * ht.weights.y + t3.a * ht.weights.z;
    return vec4<f32>(blended * 0.5 + vec3<f32>(0.5), height);
}
"#;

const BASE_READS_WGSL: &str = r#"
    var albedo_sample: vec4<f32>;
    var normal_sample: vec4<f32>;
    var roughness_sample: vec4<f32>;
    var emissive_sample: vec4<f32>;
    var ao_sample: vec4<f32>;
    let lod_bias = u.irr_fog.y;
    if lod_bias == 0.0 {
        albedo_sample = textureSample(albedo_tex, mat_sampler, in.uv);
        normal_sample = textureSample(normal_tex, mat_sampler, in.uv);
        roughness_sample = textureSample(roughness_tex, mat_sampler, in.uv);
        emissive_sample = textureSample(emissive_tex, mat_sampler, in.uv);
        ao_sample = textureSample(ao_tex, mat_sampler, in.uv);
    } else {
        albedo_sample = textureSampleBias(albedo_tex, mat_sampler, in.uv, lod_bias);
        normal_sample = textureSampleBias(normal_tex, mat_sampler, in.uv, lod_bias);
        roughness_sample = textureSampleBias(roughness_tex, mat_sampler, in.uv, lod_bias);
        emissive_sample = textureSampleBias(emissive_tex, mat_sampler, in.uv, lod_bias);
        ao_sample = textureSampleBias(ao_tex, mat_sampler, in.uv, lod_bias);
    }
    let dp1 = dpdx(in.world_pos);
    let dp2 = dpdy(in.world_pos);
    let duv1 = dpdx(in.uv);
    let duv2 = dpdy(in.uv);
    let unit_world_n = normalize(in.world_normal);
    let dn1 = dpdx(unit_world_n);
    let dn2 = dpdy(unit_world_n);
    var albedo = max(in.color_metallic.rgb * albedo_sample.rgb, vec3<f32>(0.0));
"#;

const BASE_PERTURB_WGSL: &str = r#"
    let mapped_n = perturb_normal(
        geom_n,
        dp1,
        dp2,
        duv1,
        duv2,
        normal_sample.rgb,
        in.mat_params.w,
    );
"#;

const DETAIL_READS_WGSL: &str = r#"
    let dp1 = dpdx(in.world_pos);
    let dp2 = dpdy(in.world_pos);
    let duv1 = dpdx(in.uv);
    let duv2 = dpdy(in.uv);
    let unit_world_n = normalize(in.world_normal);
    let dn1 = dpdx(unit_world_n);
    let dn2 = dpdy(unit_world_n);
    let surface_n = unit_world_n * select(-1.0, 1.0, front_facing);
    let surface_uv = parallax_uv(in.uv, in.world_pos, surface_n, dp1, dp2, duv1, duv2);
    let lod_scale = exp2(u.irr_fog.y);
    let gx = duv1 * lod_scale;
    let gy = duv2 * lod_scale;
    var albedo_sample: vec4<f32>;
    var normal_sample: vec4<f32>;
    var roughness_sample: vec4<f32>;
    var emissive_sample: vec4<f32>;
    var ao_sample: vec4<f32>;
    if surface_detail.parallax.w > 0.5 {
        let ht = hex_tile_setup(surface_uv, gx, gy);
        albedo_sample = hex_sample_rgba(albedo_tex, mat_sampler, ht);
        normal_sample = hex_sample_normal(normal_tex, mat_sampler, ht);
        roughness_sample = hex_sample_rgba(roughness_tex, mat_sampler, ht);
        emissive_sample = hex_sample_rgba(emissive_tex, mat_sampler, ht);
        ao_sample = hex_sample_rgba(ao_tex, mat_sampler, ht);
    } else {
        albedo_sample = textureSampleGrad(albedo_tex, mat_sampler, surface_uv, gx, gy);
        normal_sample = textureSampleGrad(normal_tex, mat_sampler, surface_uv, gx, gy);
        roughness_sample = textureSampleGrad(roughness_tex, mat_sampler, surface_uv, gx, gy);
        emissive_sample = textureSampleGrad(emissive_tex, mat_sampler, surface_uv, gx, gy);
        ao_sample = textureSampleGrad(ao_tex, mat_sampler, surface_uv, gx, gy);
    }
    let detail_sample = sample_detail(surface_uv, gx, gy);
    let detail_mask = select(1.0, roughness_sample.a, surface_detail.detail.z > 0.5);
    var albedo = max(
        in.color_metallic.rgb
            * detail_albedo(albedo_sample.rgb, detail_sample, surface_detail.detail.x * detail_mask),
        vec3<f32>(0.0),
    );
"#;

const DETAIL_PERTURB_WGSL: &str = r#"
    let mapped_n = perturb_normal_detailed(
        geom_n,
        dp1,
        dp2,
        duv1,
        duv2,
        normal_sample.rgb,
        in.mat_params.w,
        decode_detail_normal(detail_sample, surface_detail.detail.y * detail_mask),
    );
"#;

const SURFACE_BODY_TAIL_WGSL: &str = r#"
    let alpha = clamp(in.mat_params.z * albedo_sample.a, 0.0, 1.0);
    let raw_cutoff = in.physical_cutoff.w;
    var alpha_cutoff = raw_cutoff;
    var mip_scale = 0.0;
    if raw_cutoff < 0.0 {
        let packed = -raw_cutoff;
        let q = floor((packed - 1e-5) * 0.5);
        alpha_cutoff = clamp(packed - q * 2.0, 0.0, 1.0);
        mip_scale = q * (1.0 / 512.0);
    }
    let size = vec2<f32>(textureDimensions(albedo_tex, 0));
    let texels = max(dot(duv1 * size, duv1 * size), dot(duv2 * size, duv2 * size));
    let mip = max(0.5 * log2(max(texels, 1e-8)) + u.irr_fog.y, 0.0);
    if alpha_cutoff > 0.0 && alpha * (1.0 + mip_scale * mip) < alpha_cutoff {
        discard;
    }

    let raw_shadow_fade = in.emissive_wet_fade_ao.z;
    var shadow_mode = raw_shadow_fade;
    if abs(raw_shadow_fade) >= 3.5 {
        let mag = abs(raw_shadow_fade) - 4.0;
        shadow_mode = floor(mag);
        let cov = mag - shadow_mode;
        let px = floor(in.position.xy);
        let ign = fract(52.9829189 * fract(0.06711056 * px.x + 0.00583715 * px.y));
        if raw_shadow_fade > 0.0 {
            if ign < (1.0 - cov) {
                discard;
            }
        } else if ign >= cov {
            discard;
        }
    }
    if shadow_mode >= 1.5 {
        discard;
    }

    let geom_n = unit_world_n * select(-1.0, 1.0, front_facing);
/*PERTURB_NORMAL*/

    let metallic = clamp(in.color_metallic.w, 0.0, 1.0);
    let base_raw_roughness = clamp(in.mat_params.x * roughness_sample.g, 0.04, 1.0);
    let ao_intensity = unpack_ao_intensity(in.emissive_wet_fade_ao.w);
    let ao = clamp(mix(1.0, ao_sample.r, ao_intensity), 0.0, 1.0);

    let base_clearcoat = clamp(in.physical_cutoff.x, 0.0, 1.0);
    let base_cc_rough = clamp(in.physical_cutoff.y, 0.04, 1.0);
    let ior = clamp(in.physical_cutoff.z, 1.0, 2.5);
    let ior_ratio = (ior - 1.0) / (ior + 1.0);
    let base_dielec_f0 = clamp(ior_ratio * ior_ratio, 0.0, 0.25);

    let wetness_amount = decode_instance_wetness(in.emissive_wet_fade_ao.y);
    var world_n = mapped_n;
    var wet_raw_rough = base_raw_roughness;
    var clearcoat = base_clearcoat;
    var wet_cc_rough = base_cc_rough;
    var dielec_f0 = base_dielec_f0;
    if wetness_amount > 1e-4 {
        let wet = apply_material_wetness(
            wetness_amount,
            albedo,
            metallic,
            base_raw_roughness,
            mapped_n,
            geom_n,
            normal_sample.a,
            ao,
            base_dielec_f0,
            base_clearcoat,
            base_cc_rough,
        );
        albedo = wet.albedo;
        world_n = wet.n;
        wet_raw_rough = wet.raw_roughness;
        clearcoat = wet.clearcoat;
        wet_cc_rough = wet.cc_raw_roughness;
        dielec_f0 = wet.dielec_f0;
    }

    let raw_view_n = (u.view * vec4<f32>(world_n, 0.0)).xyz;
    let vn_len2 = dot(raw_view_n, raw_view_n);
    let view_n = select(
        vec3<f32>(0.0, 0.0, 1.0),
        raw_view_n * inverseSqrt(vn_len2),
        vn_len2 > 1e-12,
    );

    let glow = in.emissive_wet_fade_ao.x;
    var aa_roughness = specular_aa_roughness(wet_raw_rough, dn1, dn2);
    if clearcoat > 1e-4 {
        let cc_aa_rough = specular_aa_roughness(wet_cc_rough, dn1, dn2);
        aa_roughness = mix(aa_roughness, cc_aa_rough, clearcoat * 0.85);
    }
    // Flat unlit instances (`emissive < 0`) never receive reflections.
    let roughness = select(aa_roughness, 1.0, glow < 0.0);

    var specular_color = mix(vec3<f32>(dielec_f0), albedo, metallic);
    if clearcoat > 1e-4 {
        specular_color = clamp(
            specular_color + vec3<f32>(0.04 * clearcoat) * (1.0 - metallic),
            vec3<f32>(0.0),
            vec3<f32>(1.0),
        );
    }
    // Tints the reflected scene, which already went through the film.
    specular_color = film_filter(specular_color, film_at(in.world_pos));
    let emissive_lum = max(glow, 0.0)
        * dot(max(emissive_sample.rgb, vec3<f32>(0.0)), vec3<f32>(0.2126, 0.7152, 0.0722));
    // `1.0` for normal lit receivers, `0.0` for unlit or strongly emissive surfaces.
    let receiver_mask = select(clamp(1.0 - emissive_lum * 2.0, 0.0, 1.0), 0.0, glow < 0.0);

    var out: SurfaceOut;
    out.normal_roughness = vec4<f32>(
        encode_oct_normal_01(view_n),
        roughness,
        select(1.0, 0.0, glow < 0.0),
    );
    out.specular = vec4<f32>(specular_color, receiver_mask);
    return out;
}
"#;

/// Builds the WGSL source for either the base (`with_detail = false`) or `@group(2)` surface-detail
/// (`with_detail = true`: `DetailMap`, `Parallax`, and `hex_tiling`) SSR surface prepass shader.
pub(super) fn build_ssr_surface_wgsl(with_detail: bool) -> String {
    let (ext, reads, perturb) = if with_detail {
        (
            SURFACE_DETAIL_EXT_WGSL,
            DETAIL_READS_WGSL,
            DETAIL_PERTURB_WGSL,
        )
    } else {
        ("", BASE_READS_WGSL, BASE_PERTURB_WGSL)
    };
    let film = crate::film::film_wgsl("u.film");
    let tail = SURFACE_BODY_TAIL_WGSL.replace("/*PERTURB_NORMAL*/", perturb);
    format!(
        "{SURFACE_HEADER_WGSL}\n{film}\n{ext}\n@fragment\nfn fs_surface(in: VertOut, @builtin(front_facing) front_facing: bool) -> SurfaceOut {{\n{reads}\n{tail}"
    )
}
