//! WGSL shaders for [`super::DynamicGiPass`]'s fullscreen Chebyshev-weighted indirect diffuse
//! composite pass and hardware-instanced 3D debug probe visualization pass.
//!
//! Portable across `wgpu::Features::empty()` and `wgpu::Limits::downlevel_defaults()`, with zero
//! `STORAGE_BINDING` on HDR targets, zero `textureLoad` inside `select()`, and full
//! [`crate::ColorHook`] weaving (`//@hook:` / `//@nohook`).

/// Shared uniform block and octahedral probe-atlas lookup helpers for composite and debug passes.
const DDGI_RENDER_HEADER_WGSL: &str = r#"
const IRR_INT: u32 = 8u;
const IRR_TILE: u32 = 10u;
const MOM_INT: u32 = 16u;
const MOM_TILE: u32 = 18u;

struct GpuGiLight {
    pos_kind: vec4<f32>,
    dir_range: vec4<f32>,
    color_intensity: vec4<f32>,
    cone_params: vec4<f32>,
};

struct DynamicGiUniforms {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    camera_pos_hdr: vec4<f32>,
    viewport: vec4<f32>,
    grid_min_hysteresis: vec4<f32>,
    prev_grid_min_valid: vec4<f32>,
    probe_spacing_max_dist: vec4<f32>,
    inv_probe_spacing_intensity: vec4<f32>,
    biases_bounce_sky: vec4<f32>,
    sky_up_radius: vec4<f32>,
    sky_ground_exposure: vec4<f32>,
    rot_row0: vec4<f32>,
    rot_row1: vec4<f32>,
    rot_row2: vec4<f32>,
    atlas_inv_sizes: vec4<f32>,
    grid_dims: vec4<u32>,
    counts: vec4<u32>,
    lights: array<GpuGiLight, 32>,
};

fn oct_sign_not_zero(v: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(
        select(-1.0, 1.0, v.x >= 0.0),
        select(-1.0, 1.0, v.y >= 0.0),
    );
}

fn ddgi_dir_to_oct(dir: vec3<f32>) -> vec2<f32> {
    let l1 = max(abs(dir.x) + abs(dir.y) + abs(dir.z), 1e-8);
    var p = dir.xy / l1;
    if (dir.z < 0.0) {
        p = (vec2<f32>(1.0) - abs(p.yx)) * oct_sign_not_zero(p);
    }
    return clamp(p, vec2<f32>(-1.0), vec2<f32>(1.0));
}

fn probe_coord_from_index(probe_idx: u32, dims: vec3<u32>) -> vec3<u32> {
    let nx = max(dims.x, 1u);
    let nxy = max(nx * dims.y, 1u);
    let iz = probe_idx / nxy;
    let rem = probe_idx - iz * nxy;
    let iy = rem / nx;
    let ix = rem - iy * nx;
    return vec3<u32>(ix, iy, iz);
}

fn probe_index_from_coord(c: vec3<u32>, dims: vec3<u32>) -> u32 {
    return (c.z * dims.y + c.y) * dims.x + c.x;
}

fn irradiance_atlas_uv(
    probe_idx: u32,
    dir: vec3<f32>,
    probes_per_row: u32,
    inv_irr_atlas: vec2<f32>,
) -> vec2<f32> {
    let ppr = max(probes_per_row, 1u);
    let col = probe_idx % ppr;
    let row = probe_idx / ppr;
    let tile_origin = vec2<f32>(f32(col * IRR_TILE), f32(row * IRR_TILE));
    let uv01 = ddgi_dir_to_oct(dir) * 0.5 + vec2<f32>(0.5);
    let local_px = vec2<f32>(1.0) + uv01 * f32(IRR_INT);
    return (tile_origin + local_px) * inv_irr_atlas;
}

fn moments_atlas_uv(
    probe_idx: u32,
    dir: vec3<f32>,
    probes_per_row: u32,
    inv_mom_atlas: vec2<f32>,
) -> vec2<f32> {
    let ppr = max(probes_per_row, 1u);
    let col = probe_idx % ppr;
    let row = probe_idx / ppr;
    let tile_origin = vec2<f32>(f32(col * MOM_TILE), f32(row * MOM_TILE));
    let uv01 = ddgi_dir_to_oct(dir) * 0.5 + vec2<f32>(0.5);
    let local_px = vec2<f32>(1.0) + uv01 * f32(MOM_INT);
    return (tile_origin + local_px) * inv_mom_atlas;
}
"#;

/// Fullscreen indirect diffuse DDGI composite WGSL (`vs_ddgi_composite` / `fs_ddgi_composite`).
pub(super) fn build_composite_wgsl() -> String {
    format!(
        "{DDGI_RENDER_HEADER_WGSL}\n{}",
        r#"
@group(0) @binding(0) var<uniform> u: DynamicGiUniforms;
@group(0) @binding(1) var scene_depth: texture_depth_2d;
@group(0) @binding(2) var opaque_color_tex: texture_2d<f32>;
@group(0) @binding(3) var irr_atlas: texture_2d<f32>;
@group(0) @binding(4) var mom_atlas: texture_2d<f32>;
@group(0) @binding(5) var lin_sampler: sampler;

struct FsOut {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_ddgi_composite(@builtin(vertex_index) vi: u32) -> FsOut {
    let x = f32((vi << 1u) & 2u);
    let y = f32(vi & 2u);
    var out: FsOut;
    out.position = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    out.uv = vec2<f32>(x, y);
    return out;
}

fn clamp_px(px: vec2<i32>) -> vec2<i32> {
    let max_px = max(vec2<i32>(u.viewport.xy) - vec2<i32>(1), vec2<i32>(0));
    return clamp(px, vec2<i32>(0), max_px);
}

fn px_to_uv(px: vec2<i32>) -> vec2<f32> {
    return (vec2<f32>(px) + vec2<f32>(0.5)) * u.viewport.zw;
}

fn reconstruct_world_pos(uv: vec2<f32>, depth: f32) -> vec3<f32> {
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0);
    let wp = u.inv_view_proj * ndc;
    let inv_w = 1.0 / select(wp.w, 1e-6, abs(wp.w) < 1e-6);
    return wp.xyz * inv_w;
}

// Estimates diffuse receiver reflectance via peak-channel chromaticity: preserves true saturated
// wall/floor hues (even in deep shadow with minimal ambient) while falling back cleanly to neutral
// `0.78` matte white on `0.0`-lit surfaces (`ambient = 0`).
fn estimate_receiver_albedo(opaque_rgb: vec3<f32>) -> vec3<f32> {
    let safe = max(opaque_rgb, vec3<f32>(0.0));
    let peak = max(safe.r, max(safe.g, safe.b));
    let neutral = vec3<f32>(0.78);
    let chroma = clamp(safe * (0.78 / max(peak, 1e-5)), vec3<f32>(0.03), vec3<f32>(0.90));
    return mix(neutral, chroma, smoothstep(0.00015, 0.0020, peak));
}

fn sample_ddgi_irradiance(world_pos: vec3<f32>, normal: vec3<f32>, view_dir: vec3<f32>) -> vec3<f32> {
    let dims = u.grid_dims.xyz;
    let grid_min = u.grid_min_hysteresis.xyz;
    let spacing = u.probe_spacing_max_dist.xyz;
    let inv_spacing = u.inv_probe_spacing_intensity.xyz;
    let max_coord = vec3<f32>(dims - vec3<u32>(1u));

    // Smooth boundary fade outside the world-space probe volume so edges never hard-cut.
    let raw_rel = (world_pos - grid_min) * inv_spacing;
    let over_lo = max(vec3<f32>(0.0) - raw_rel, vec3<f32>(0.0));
    let over_hi = max(raw_rel - max_coord, vec3<f32>(0.0));
    let outside = max(max(over_lo.x, over_hi.x), max(max(over_lo.y, over_hi.y), max(over_lo.z, over_hi.z)));
    if (outside >= 1.25) {
        return vec3<f32>(0.0);
    }
    let volume_fade = 1.0 - smoothstep(0.15, 1.25, outside);

    // Biased surface point prevents receiver self-shadowing and grazing corner acne.
    let biased_pos = world_pos
        + normal * u.biases_bounce_sky.x
        + view_dir * u.biases_bounce_sky.y;

    let grid_coord = clamp((biased_pos - grid_min) * inv_spacing, vec3<f32>(0.0), max_coord);
    let base_f = floor(grid_coord);
    let alpha = grid_coord - base_f;
    let base = min(vec3<u32>(base_f), dims - vec3<u32>(1u));
    let max_idx = dims - vec3<u32>(1u);
    let ppr = u.counts.w;
    let inv_irr = u.atlas_inv_sizes.xy;
    let inv_mom = u.atlas_inv_sizes.zw;

    var sum_irr = vec3<f32>(0.0);
    var sum_w = 0.0;
    var fallback_irr = vec3<f32>(0.0);
    var fallback_w = 0.0;

    for (var k = 0u; k < 8u; k = k + 1u) {
        let off = vec3<u32>(k & 1u, (k >> 1u) & 1u, (k >> 2u) & 1u);
        let c = min(base + off, max_idx);
        let wx = select(1.0 - alpha.x, alpha.x, off.x == 1u);
        let wy = select(1.0 - alpha.y, alpha.y, off.y == 1u);
        let wz = select(1.0 - alpha.z, alpha.z, off.z == 1u);
        let trilin = wx * wy * wz;
        if (trilin <= 1e-6) {
            continue;
        }

        let probe_pos = grid_min + vec3<f32>(c) * spacing;

        // Backface weight from true unbiased surface point rejects probes behind thin walls.
        let true_to_probe = probe_pos - world_pos;
        let true_len = length(true_to_probe);
        let true_dir = select(normal, true_to_probe / max(true_len, 1e-5), true_len > 1e-5);
        let wrap_nd = (dot(true_dir, normal) + 0.08) * (1.0 / 1.08);
        if (wrap_nd <= 0.0) {
            continue;
        }
        let backface_w = wrap_nd * wrap_nd;

        // Chebyshev radial depth visibility test from probe to biased surface point.
        let probe_to_biased = biased_pos - probe_pos;
        let dist_to_biased = length(probe_to_biased);
        let dir_from_probe = select(
            -normal,
            probe_to_biased / max(dist_to_biased, 1e-5),
            dist_to_biased > 1e-5,
        );

        let pidx = probe_index_from_coord(c, dims);
        let mom_uv = moments_atlas_uv(pidx, dir_from_probe, ppr, inv_mom);
        let mom = textureSampleLevel(mom_atlas, lin_sampler, mom_uv, 0.0).xy;
        let mean = mom.x;
        let dist_check = max(dist_to_biased, true_len - 0.06);
        var cheb_w = 1.0;
        if (dist_check > mean) {
            let variance = abs(mom.y - mean * mean) + 0.0002;
            let diff = dist_check - mean;
            let raw_cheb = variance / (variance + diff * diff);
            // Cubic sharpening + floor crush completely eliminates light bleed across thin walls.
            let cubed = raw_cheb * raw_cheb * raw_cheb;
            cheb_w = smoothstep(0.08, 1.0, cubed);
        }

        // Majercik DDGI small-weight crush prevents near-zero residual probe weights from
        // inflating when normalized by `sum_w`.
        var vis_w = backface_w * cheb_w;
        if (vis_w < 0.20) {
            vis_w = (vis_w * vis_w * vis_w) * 25.0;
        }

        let irr_uv = irradiance_atlas_uv(pidx, normal, ppr, inv_irr);
        let probe_irr = max(textureSampleLevel(irr_atlas, lin_sampler, irr_uv, 0.0).rgb, vec3<f32>(0.0));

        let bf_trilin = trilin * backface_w;
        fallback_irr += probe_irr * bf_trilin;
        fallback_w += bf_trilin;

        let weight = trilin * vis_w;
        if (weight > 1e-6) {
            sum_irr += probe_irr * weight;
            sum_w += weight;
        }
    }

    if (fallback_w <= 1e-5) {
        return vec3<f32>(0.0);
    }
    // When at least one same-side probe is visible (`sum_w >= 0.004`, including dark rooms behind
    // dividing walls where dark-side probes have `cheb_w = 1`), `valid_t == 1.0` so Chebyshev
    // wall isolation is 100% strict; only when ALL 8 probes self-occlude inside a tight concave
    // architectural coffer/pilaster pocket (`sum_w -> 0`) does backface-weighted fallback prevent
    // black corner cutouts.
    let valid_t = clamp(sum_w * 250.0, 0.0, 1.0);
    let primary = sum_irr / max(sum_w, 1e-5);
    let fb = fallback_irr / max(fallback_w, 1e-5);
    return mix(fb, primary, valid_t) * volume_fade;
}

@fragment
fn fs_ddgi_composite(in: FsOut) -> @location(0) vec4<f32> {
    let intensity = u.inv_probe_spacing_intensity.w;
    if (intensity <= 1e-5) {
        return vec4<f32>(0.0);
    }

    let px = clamp_px(vec2<i32>(in.position.xy));
    let d_c = textureLoad(scene_depth, px, 0);
    if (d_c >= 0.99999) {
        return vec4<f32>(0.0);
    }

    let uv = px_to_uv(px);
    let world_pos = reconstruct_world_pos(uv, d_c);
    let to_cam = u.camera_pos_hdr.xyz - world_pos;
    let view_dir = normalize(select(vec3<f32>(0.0, 0.0, 1.0), to_cam, dot(to_cam, to_cam) > 1e-10));

    // Edge-preserving closest-depth normal reconstruction (never wraps textureLoad in select()).
    let px_l = clamp_px(px + vec2<i32>(-1, 0));
    let px_r = clamp_px(px + vec2<i32>(1, 0));
    let px_u = clamp_px(px + vec2<i32>(0, -1));
    let px_d = clamp_px(px + vec2<i32>(0, 1));

    let d_l = textureLoad(scene_depth, px_l, 0);
    let d_r = textureLoad(scene_depth, px_r, 0);
    let d_u = textureLoad(scene_depth, px_u, 0);
    let d_d = textureLoad(scene_depth, px_d, 0);

    let use_r = abs(d_r - d_c) < abs(d_c - d_l);
    let use_u = abs(d_u - d_c) < abs(d_c - d_d);
    let px_h = select(px_l, px_r, use_r);
    let px_v = select(px_d, px_u, use_u);
    let d_h = select(d_l, d_r, use_r);
    let d_v = select(d_d, d_u, use_u);

    var normal = view_dir;
    if (d_h < 0.99999 && d_v < 0.99999) {
        let p_h = reconstruct_world_pos(px_to_uv(px_h), d_h);
        let p_v = reconstruct_world_pos(px_to_uv(px_v), d_v);
        let dp_dx = select(world_pos - p_h, p_h - world_pos, use_r);
        let dp_dy = select(world_pos - p_v, p_v - world_pos, use_u);
        // Screen +Y goes down while world/NDC +Y goes up: cross(dp_dy, dp_dx) points toward viewer.
        let raw_n = cross(dp_dy, dp_dx);
        let n_len2 = dot(raw_n, raw_n);
        if (n_len2 > 1e-14) {
            normal = raw_n * inverseSqrt(n_len2);
            if (dot(normal, view_dir) < 0.0) {
                normal = -normal;
            }
        }
    }

    let irr = sample_ddgi_irradiance(world_pos, normal, view_dir);
    if (dot(irr, vec3<f32>(1.0)) <= 1e-6) {
        return vec4<f32>(0.0);
    }

    let opaque_rgb = textureLoad(opaque_color_tex, px, 0).rgb;
    let albedo = estimate_receiver_albedo(opaque_rgb);
    let gi_bounce = albedo * irr * intensity;

    //@hook:    var out_rgb = _relic_hook(gi_bounce, world_pos);
    var out_rgb = gi_bounce; //@nohook
    if (u.camera_pos_hdr.w < 0.5) {
        let exp_gi = max(out_rgb, vec3<f32>(0.0)) * max(u.sky_ground_exposure.w, 0.01);
        out_rgb = exp_gi / (vec3<f32>(1.0) + exp_gi);
    }
    return vec4<f32>(max(out_rgb, vec3<f32>(0.0)), 0.0);
}
"#
    )
}

/// Hardware-instanced 3D debug probe spheres WGSL (`vs_ddgi_debug_probe` / `fs_ddgi_debug_probe`).
pub(super) fn build_debug_probe_wgsl() -> String {
    format!(
        "{DDGI_RENDER_HEADER_WGSL}\n{}",
        r#"
@group(0) @binding(0) var<uniform> u: DynamicGiUniforms;
@group(0) @binding(3) var irr_atlas: texture_2d<f32>;
@group(0) @binding(5) var lin_sampler: sampler;

struct ProbeVertIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
};

struct ProbeVertOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) @interpolate(flat) probe_idx: u32,
};

@vertex
fn vs_ddgi_debug_probe(
    v: ProbeVertIn,
    @builtin(instance_index) iid: u32,
) -> ProbeVertOut {
    let center = u.grid_min_hysteresis.xyz
        + vec3<f32>(probe_coord_from_index(iid, u.grid_dims.xyz)) * u.probe_spacing_max_dist.xyz;
    let radius = u.sky_up_radius.w;
    let world_pos = center + v.pos * radius;

    var out: ProbeVertOut;
    out.clip_pos = u.view_proj * vec4<f32>(world_pos, 1.0);
    out.world_pos = world_pos;
    out.normal = v.normal;
    out.probe_idx = iid;
    return out;
}

@fragment
fn fs_ddgi_debug_probe(in: ProbeVertOut) -> @location(0) vec4<f32> {
    let n = normalize(in.normal);
    let uv = irradiance_atlas_uv(in.probe_idx, n, u.counts.w, u.atlas_inv_sizes.xy);
    let irr = max(textureSampleLevel(irr_atlas, lin_sampler, uv, 0.0).rgb, vec3<f32>(0.0));
    let view_dir = normalize(u.camera_pos_hdr.xyz - in.world_pos);
    let rim = pow(1.0 - clamp(dot(n, view_dir), 0.0, 1.0), 3.0) * 0.06;
    let raw_rgb = irr * max(u.inv_probe_spacing_intensity.w, 0.25) + vec3<f32>(rim);

    //@hook:    var out_rgb = _relic_hook(raw_rgb, in.world_pos);
    var out_rgb = raw_rgb; //@nohook
    if (u.camera_pos_hdr.w < 0.5) {
        let exp_c = max(out_rgb, vec3<f32>(0.0)) * max(u.sky_ground_exposure.w, 0.01);
        out_rgb = exp_c / (vec3<f32>(1.0) + exp_c);
    }
    return vec4<f32>(max(out_rgb, vec3<f32>(0.0)), 1.0);
}
"#
    )
}
