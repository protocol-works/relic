//! WGSL shaders for [`super::DynamicGiPass`]'s 3-stage Lumen-grade screen-space radiance probe
//! pipeline (gather with bent-normal contact GI + 3D GDF DFAO -> depth/normal-aware spatial-
//! temporal bilateral à-trous filter -> albedo-deconvolved additive composite + Fresnel specular)
//! and hardware-instanced 3D debug probe visualization pass.
//!
//! Portable across `wgpu::Features::empty()` and `wgpu::Limits::downlevel_defaults()`, with zero
//! `STORAGE_BINDING` on HDR targets, zero `textureLoad` inside `select()`, and full
//! [`crate::ColorHook`] weaving (`//@hook:` / `//@nohook`).

use super::gdf_wgsl::GDF_QUERY_WGSL;

/// Shared uniform block and octahedral probe-atlas lookup helpers for gather, filter, composite,
/// and debug passes.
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
    lumen_params: vec4<f32>,
    prev_view_proj: mat4x4<f32>,
    gdf_min_voxel: vec4<f32>,
    gdf_inv_size_band: vec4<f32>,
    gdf_dims_quads: vec4<u32>,
    gi_filter_params: vec4<f32>,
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

fn probe_state_px(probe_idx: u32, probes_per_row: u32) -> vec2<i32> {
    let ppr = max(probes_per_row, 1u);
    return vec2<i32>(i32(probe_idx % ppr), i32(probe_idx / ppr));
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

fn ddgi_sample_radiance_common(
    irr_atlas: texture_2d<f32>,
    mom_atlas: texture_2d<f32>,
    state_tex: texture_2d<f32>,
    lin_sampler: sampler,
    world_pos: vec3<f32>,
    surface_normal: vec3<f32>,
    query_dir: vec3<f32>,
    view_dir: vec3<f32>,
) -> vec3<f32> {
    let normal = surface_normal;
    let dims = u.grid_dims.xyz;
    let grid_min = u.grid_min_hysteresis.xyz;
    let spacing = u.probe_spacing_max_dist.xyz;
    let inv_spacing = u.inv_probe_spacing_intensity.xyz;
    let max_coord = vec3<f32>(dims - vec3<u32>(1u));

    let raw_rel = (world_pos - grid_min) * inv_spacing;
    let over_lo = max(vec3<f32>(0.0) - raw_rel, vec3<f32>(0.0));
    let over_hi = max(raw_rel - max_coord, vec3<f32>(0.0));
    let outside = max(max(over_lo.x, over_hi.x), max(max(over_lo.y, over_hi.y), max(over_lo.z, over_hi.z)));
    if (outside >= 1.25) {
        return vec3<f32>(0.0);
    }
    let volume_fade = 1.0 - smoothstep(0.15, 1.25, outside);

    let ndotv = max(dot(normal, view_dir), 0.0);
    let biased_pos = world_pos
        + normal * u.biases_bounce_sky.x
        + view_dir * (u.biases_bounce_sky.y * (1.0 - 0.45 * ndotv));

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
        let pidx = probe_index_from_coord(c, dims);
        let state = textureLoad(state_tex, probe_state_px(pidx, ppr), 0);
        if (state.w < 0.5) {
            continue;
        }
        let wx = max(select(1.0 - alpha.x, alpha.x, off.x == 1u), 0.005);
        let wy = max(select(1.0 - alpha.y, alpha.y, off.y == 1u), 0.005);
        let wz = max(select(1.0 - alpha.z, alpha.z, off.z == 1u), 0.005);
        let trilin = wx * wy * wz;

        let probe_pos = grid_min + vec3<f32>(c) * spacing + state.xyz;
        let true_to_probe = probe_pos - world_pos;
        let true_len = length(true_to_probe);
        let true_dir = select(normal, true_to_probe / max(true_len, 1e-5), true_len > 1e-5);
        let raw_nd = dot(true_dir, normal);
        if (raw_nd <= -0.02) {
            continue;
        }
        let backface_w = smoothstep(-0.02, 0.24, raw_nd);

        let irr_sample = textureSampleLevel(
            irr_atlas,
            lin_sampler,
            irradiance_atlas_uv(pidx, query_dir, ppr, inv_irr),
            0.0,
        );
        if (irr_sample.a < 0.5) {
            continue;
        }
        let probe_irr = max(irr_sample.rgb, vec3<f32>(0.0));

        let probe_to_biased = biased_pos - probe_pos;
        let dist_to_biased = length(probe_to_biased);
        let dir_from_probe = select(
            -normal,
            probe_to_biased / max(dist_to_biased, 1e-5),
            dist_to_biased > 1e-5,
        );
        let mom = textureSampleLevel(
            mom_atlas,
            lin_sampler,
            moments_atlas_uv(pidx, dir_from_probe, ppr, inv_mom),
            0.0,
        ).xy;
        let mean = mom.x;
        let dist_check = max(dist_to_biased - 0.02, 0.0);
        var raw_cheb = 1.0;
        var cheb_w = 1.0;
        if (dist_check > mean) {
            let variance = abs(mom.y - mean * mean) + 0.0020;
            let diff = dist_check - mean;
            raw_cheb = variance / (variance + diff * diff);
            let cubed = raw_cheb * raw_cheb * raw_cheb;
            cheb_w = smoothstep(0.08, 1.0, cubed);
        }
        if (cheb_w < 0.20) {
            cheb_w = (cheb_w * cheb_w * cheb_w) * 25.0;
        }
        let vis_w = backface_w * cheb_w;

        let bf_trilin = trilin * backface_w * max(raw_cheb, 1e-4);
        fallback_irr += probe_irr * bf_trilin;
        fallback_w += bf_trilin;

        let weight = trilin * vis_w;
        if (weight > 1e-6) {
            sum_irr += probe_irr * weight;
            sum_w += weight;
        }
    }

    if (fallback_w <= 1e-7) {
        return vec3<f32>(0.0);
    }
    let valid_t = clamp(sum_w * 250.0, 0.0, 1.0);
    let primary = sum_irr / max(sum_w, 1e-5);
    let fb = fallback_irr / max(fallback_w, 1e-7);
    return mix(fb, primary, valid_t) * volume_fade;
}
"#;

/// Stage 1: Fullscreen gather writing raw indirect diffuse + bent-normal contact GI + GDF DFAO
/// (`@location(0)`) and `(world_normal, linear_view_dist)` (`@location(1)`).
pub(super) fn build_gather_wgsl() -> String {
    let header = DDGI_RENDER_HEADER_WGSL
        .split("fn ddgi_sample_radiance_common")
        .next()
        .unwrap_or(DDGI_RENDER_HEADER_WGSL);
    let sample_fn = DDGI_RENDER_HEADER_WGSL
        .find("fn ddgi_sample_radiance_common")
        .map_or("", |i| &DDGI_RENDER_HEADER_WGSL[i..]);
    format!(
        "{header}\n{GDF_QUERY_WGSL}\n{}\n{sample_fn}\n{}",
        r#"
@group(0) @binding(0) var<uniform> u: DynamicGiUniforms;
@group(0) @binding(1) var scene_depth: texture_depth_2d;
@group(0) @binding(2) var opaque_color_tex: texture_2d<f32>;
@group(0) @binding(3) var irr_atlas: texture_2d<f32>;
@group(0) @binding(4) var mom_atlas: texture_2d<f32>;
@group(0) @binding(5) var lin_sampler: sampler;
@group(0) @binding(6) var state_tex: texture_2d<f32>;
@group(0) @binding(7) var gdf_tex: texture_3d<f32>;
"#,
        r#"

struct FsOut {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

struct GatherOut {
    @location(0) raw_gi: vec4<f32>,
    @location(1) gbuf: vec4<f32>,
};

@vertex
fn vs_ddgi_gather(@builtin(vertex_index) vi: u32) -> FsOut {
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

struct ContactGiSample {
    bounce_rgb: vec3<f32>,
    visibility: f32,
    bent_normal: vec3<f32>,
};

// High-frequency screen-space bent-normal contact GI (`8 dirs × 4 steps`): accumulates near-field
// horizon bounce, contact visibility, and unoccluded bent normal tilted away from crevices.
fn eval_bent_contact_gi(
    px: vec2<i32>,
    world_pos: vec3<f32>,
    normal: vec3<f32>,
    radius: f32,
    phase: f32,
) -> ContactGiSample {
    let p = vec2<f32>(px);
    let ign = fract(52.9829189 * fract(0.06711056 * p.x + 0.00583715 * p.y) + phase * 0.61803399);
    let base_angle = ign * 6.2831853;
    let min_dim = min(u.viewport.x, u.viewport.y);
    let max_px_r = clamp(min_dim * 0.06, 10.0, 56.0);
    let inv_r = 1.0 / max(radius, 0.15);

    var bounce_sum = vec3<f32>(0.0);
    var occ_sum = 0.0;
    var bent_acc = normal * 1.4;
    let dirs: u32 = 8u;
    let steps: u32 = 4u;

    for (var d: u32 = 0u; d < dirs; d = d + 1u) {
        let ang = base_angle + f32(d) * 0.78539816;
        let dir2 = vec2<f32>(cos(ang), sin(ang));
        var max_occ = 0.0;
        var dir_bounce = vec3<f32>(0.0);
        var occ_dir_sum = vec3<f32>(0.0);

        for (var s: u32 = 1u; s <= steps; s = s + 1u) {
            let frac = (f32(s) - 0.30 + 0.30 * ign) / f32(steps);
            let step_px = dir2 * (frac * frac * max_px_r + 2.0);
            let tap_px = clamp_px(px + vec2<i32>(round(step_px)));
            if (tap_px.x == px.x && tap_px.y == px.y) {
                continue;
            }
            let tap_d = textureLoad(scene_depth, tap_px, 0);
            if (tap_d >= 0.99999) {
                continue;
            }
            let tap_pos = reconstruct_world_pos(px_to_uv(tap_px), tap_d);
            let delta = tap_pos - world_pos;
            let dist = length(delta);
            if (dist < 0.04 || dist > radius) {
                continue;
            }
            let l_dir = delta / dist;
            let ndotl = dot(normal, l_dir);
            if (ndotl <= 0.04) {
                continue;
            }
            let atten = 1.0 - dist * inv_r;
            let falloff = atten * atten;
            let occ = clamp((ndotl - 0.06) * 1.15, 0.0, 1.0) * falloff;
            if (occ > max_occ) {
                max_occ = occ;
                occ_dir_sum = l_dir * occ;
            }

            let tap_rgb = clamp(textureLoad(opaque_color_tex, tap_px, 0).rgb, vec3<f32>(0.0), vec3<f32>(8.0));
            dir_bounce += tap_rgb * (ndotl * falloff * (1.0 / f32(steps)));
        }

        occ_sum += max_occ;
        bounce_sum += dir_bounce;
        // Tilt bent normal away from nearby occluders in screen space!
        bent_acc -= occ_dir_sum * 0.24;
    }

    let inv_dirs = 1.0 / f32(dirs);
    let vis = clamp(1.0 - occ_sum * inv_dirs * 0.68, 0.30, 1.0);
    let raw_bn = normalize(select(normal, bent_acc, dot(bent_acc, bent_acc) > 1e-6));
    let bent_n = normalize(mix(normal, raw_bn, 0.65));

    var res: ContactGiSample;
    res.bounce_rgb = bounce_sum * inv_dirs * 0.9;
    res.visibility = vis;
    res.bent_normal = bent_n;
    return res;
}

@fragment
fn fs_ddgi_gather(in: FsOut) -> GatherOut {
    var out: GatherOut;
    let px = clamp_px(vec2<i32>(in.position.xy));
    let d_c = textureLoad(scene_depth, px, 0);
    if (d_c >= 0.99999) {
        out.raw_gi = vec4<f32>(0.0, 0.0, 0.0, 1.0);
        out.gbuf = vec4<f32>(0.0, 0.0, 0.0, -1.0);
        return out;
    }

    let uv = px_to_uv(px);
    let world_pos = reconstruct_world_pos(uv, d_c);
    let to_cam = u.camera_pos_hdr.xyz - world_pos;
    let view_dist = length(to_cam);
    let view_dir = select(vec3<f32>(0.0, 0.0, 1.0), to_cam / max(view_dist, 1e-5), view_dist > 1e-5);

    // Sagitta-gated multi-scale normal reconstruction (zero textureLoad inside select()).
    let px_l = clamp_px(px + vec2<i32>(-1, 0));
    let px_r = clamp_px(px + vec2<i32>(1, 0));
    let px_u = clamp_px(px + vec2<i32>(0, -1));
    let px_d = clamp_px(px + vec2<i32>(0, 1));
    let px_l3 = clamp_px(px + vec2<i32>(-3, 0));
    let px_r3 = clamp_px(px + vec2<i32>(3, 0));
    let px_u3 = clamp_px(px + vec2<i32>(0, -3));
    let px_d3 = clamp_px(px + vec2<i32>(0, 3));

    let d_l = textureLoad(scene_depth, px_l, 0);
    let d_r = textureLoad(scene_depth, px_r, 0);
    let d_u = textureLoad(scene_depth, px_u, 0);
    let d_d = textureLoad(scene_depth, px_d, 0);
    let d_l3 = textureLoad(scene_depth, px_l3, 0);
    let d_r3 = textureLoad(scene_depth, px_r3, 0);
    let d_u3 = textureLoad(scene_depth, px_u3, 0);
    let d_d3 = textureLoad(scene_depth, px_d3, 0);

    var dp_dx = vec3<f32>(0.0);
    var sum_wx = 0.0;
    if (d_l < 0.99999 && px_l.x != px.x) {
        var t_l = world_pos - reconstruct_world_pos(px_to_uv(px_l), d_l);
        let l2 = dot(t_l, t_l);
        if (d_l3 < 0.99999 && px.x - px_l3.x == 3) {
            let raw_l3 = world_pos - reconstruct_world_pos(px_to_uv(px_l3), d_l3);
            let sag = length(raw_l3 - t_l * 3.0);
            t_l = mix(t_l, raw_l3 * (1.0 / 3.0), 1.0 - smoothstep(0.006, 0.024, sag));
        }
        let wl = 1.0 / (1e-6 + l2 * l2 * 25000.0);
        dp_dx += t_l * wl;
        sum_wx += wl;
    }
    if (d_r < 0.99999 && px_r.x != px.x) {
        var t_r = reconstruct_world_pos(px_to_uv(px_r), d_r) - world_pos;
        let l2 = dot(t_r, t_r);
        if (d_r3 < 0.99999 && px_r3.x - px.x == 3) {
            let raw_r3 = reconstruct_world_pos(px_to_uv(px_r3), d_r3) - world_pos;
            let sag = length(raw_r3 - t_r * 3.0);
            t_r = mix(t_r, raw_r3 * (1.0 / 3.0), 1.0 - smoothstep(0.006, 0.024, sag));
        }
        let wr = 1.0 / (1e-6 + l2 * l2 * 25000.0);
        dp_dx += t_r * wr;
        sum_wx += wr;
    }
    var dp_dy = vec3<f32>(0.0);
    var sum_wy = 0.0;
    if (d_u < 0.99999 && px_u.y != px.y) {
        var t_u = world_pos - reconstruct_world_pos(px_to_uv(px_u), d_u);
        let l2 = dot(t_u, t_u);
        if (d_u3 < 0.99999 && px.y - px_u3.y == 3) {
            let raw_u3 = world_pos - reconstruct_world_pos(px_to_uv(px_u3), d_u3);
            let sag = length(raw_u3 - t_u * 3.0);
            t_u = mix(t_u, raw_u3 * (1.0 / 3.0), 1.0 - smoothstep(0.006, 0.024, sag));
        }
        let wu = 1.0 / (1e-6 + l2 * l2 * 25000.0);
        dp_dy += t_u * wu;
        sum_wy += wu;
    }
    if (d_d < 0.99999 && px_d.y != px.y) {
        var t_d = reconstruct_world_pos(px_to_uv(px_d), d_d) - world_pos;
        let l2 = dot(t_d, t_d);
        if (d_d3 < 0.99999 && px_d3.y - px.y == 3) {
            let raw_d3 = reconstruct_world_pos(px_to_uv(px_d3), d_d3) - world_pos;
            let sag = length(raw_d3 - t_d * 3.0);
            t_d = mix(t_d, raw_d3 * (1.0 / 3.0), 1.0 - smoothstep(0.006, 0.024, sag));
        }
        let wd = 1.0 / (1e-6 + l2 * l2 * 25000.0);
        dp_dy += t_d * wd;
        sum_wy += wd;
    }

    var normal = view_dir;
    if (sum_wx > 0.0 && sum_wy > 0.0) {
        let raw_n = cross(dp_dy / sum_wy, dp_dx / sum_wx);
        let n_len2 = dot(raw_n, raw_n);
        if (n_len2 > 1e-14) {
            normal = raw_n * inverseSqrt(n_len2);
            if (dot(normal, view_dir) < 0.0) {
                normal = -normal;
            }
        }
    }

    let contact_intensity = u.lumen_params.y;
    let contact_radius = u.lumen_params.z;
    var contact_vis = 1.0;
    var contact_bounce = vec3<f32>(0.0);
    var query_normal = normal;
    if (contact_intensity > 1e-4) {
        let contact = eval_bent_contact_gi(px, world_pos, normal, contact_radius, u.lumen_params.w);
        contact_bounce = contact.bounce_rgb;
        contact_vis = contact.visibility;
        query_normal = contact.bent_normal;
    }

    var dfao = 1.0;
    if (u.gdf_dims_quads.x > 1u && u.gi_filter_params.z > 1e-4) {
        let raw_dfao = eval_dfao_gdf(
            gdf_tex,
            lin_sampler,
            world_pos,
            query_normal,
            u.gdf_min_voxel.xyz,
            u.gdf_inv_size_band.xyz,
            u.gdf_min_voxel.w,
        );
        dfao = mix(1.0, raw_dfao, clamp(u.gi_filter_params.z, 0.0, 1.0));
    }

    let irr = ddgi_sample_radiance_common(
        irr_atlas,
        mom_atlas,
        state_tex,
        lin_sampler,
        world_pos,
        normal,
        query_normal,
        view_dir,
    );
    let combined_ao = contact_vis * dfao;
    let raw_diffuse = irr * (u.inv_probe_spacing_intensity.w * combined_ao)
        + contact_bounce * contact_intensity;

    out.raw_gi = vec4<f32>(clamp(raw_diffuse, vec3<f32>(0.0), vec3<f32>(32.0)), combined_ao);
    out.gbuf = vec4<f32>(normal, view_dist);
    return out;
}
"#
    )
}

/// Stage 2: Depth/normal-aware spatial-temporal bilateral à-trous filter (`gi_raw` -> `gi_hist`).
pub(super) fn build_filter_wgsl() -> String {
    let header = DDGI_RENDER_HEADER_WGSL
        .split("fn ddgi_sample_radiance_common")
        .next()
        .unwrap_or(DDGI_RENDER_HEADER_WGSL);
    format!(
        "{header}\n{}",
        r#"
@group(0) @binding(0) var<uniform> u: DynamicGiUniforms;
@group(0) @binding(1) var scene_depth: texture_depth_2d;
@group(0) @binding(2) var gi_raw_tex: texture_2d<f32>;
@group(0) @binding(3) var cur_gbuf_tex: texture_2d<f32>;
@group(0) @binding(4) var prev_hist_tex: texture_2d<f32>;
@group(0) @binding(5) var prev_gbuf_tex: texture_2d<f32>;
@group(0) @binding(6) var lin_sampler: sampler;

struct FsOut {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_ddgi_filter(@builtin(vertex_index) vi: u32) -> FsOut {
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

fn reconstruct_world_pos(uv: vec2<f32>, depth: f32) -> vec3<f32> {
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0);
    let wp = u.inv_view_proj * ndc;
    let inv_w = 1.0 / select(wp.w, 1e-6, abs(wp.w) < 1e-6);
    return wp.xyz * inv_w;
}

@fragment
fn fs_ddgi_filter(in: FsOut) -> @location(0) vec4<f32> {
    let px = clamp_px(vec2<i32>(in.position.xy));
    let center_g = textureLoad(cur_gbuf_tex, px, 0);
    if (center_g.w < 0.0) {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    let center_raw = textureLoad(gi_raw_tex, px, 0);
    let n_c = center_g.xyz;
    let z_c = center_g.w;
    let depth_sigma = max(z_c * 0.045, 0.06);

    // 9-tap edge-stopped à-trous bilateral spatial filter preserves crisp corners & thin walls.
    let offsets = array<vec2<i32>, 9>(
        vec2<i32>(0, 0),
        vec2<i32>(-1, 0),
        vec2<i32>(1, 0),
        vec2<i32>(0, -1),
        vec2<i32>(0, 1),
        vec2<i32>(-2, -2),
        vec2<i32>(2, -2),
        vec2<i32>(-2, 2),
        vec2<i32>(2, 2),
    );
    let weights = array<f32, 9>(0.24, 0.13, 0.13, 0.13, 0.13, 0.06, 0.06, 0.06, 0.06);

    var acc = center_raw * weights[0];
    var w_sum = weights[0];
    for (var i = 1u; i < 9u; i = i + 1u) {
        let q_px = clamp_px(px + offsets[i]);
        let g_q = textureLoad(cur_gbuf_tex, q_px, 0);
        if (g_q.w < 0.0) {
            continue;
        }
        let dz = abs(g_q.w - z_c) / depth_sigma;
        let w_z = exp(-dz * dz * 2.5);
        let nd = max(dot(n_c, g_q.xyz), 0.0);
        let nd2 = nd * nd;
        let nd4 = nd2 * nd2;
        let w_n = nd4 * nd4;
        let w = weights[i] * w_z * w_n;
        if (w > 1e-4) {
            acc += textureLoad(gi_raw_tex, q_px, 0) * w;
            w_sum += w;
        }
    }
    var filtered = acc / max(w_sum, 1e-5);

    // Temporal reprojection & depth/normal disocclusion rejection.
    let hist_valid = u.gi_filter_params.y > 0.5;
    let alpha = clamp(u.gi_filter_params.x, 0.05, 1.0);
    if (hist_valid && alpha < 0.999) {
        let d_c = textureLoad(scene_depth, px, 0);
        let uv = (vec2<f32>(px) + vec2<f32>(0.5)) * u.viewport.zw;
        let wp = reconstruct_world_pos(uv, d_c);
        let prev_clip = u.prev_view_proj * vec4<f32>(wp, 1.0);
        if (prev_clip.w > 1e-5) {
            let p_ndc = prev_clip.xy / prev_clip.w;
            let p_uv = vec2<f32>(p_ndc.x * 0.5 + 0.5, 0.5 - p_ndc.y * 0.5);
            if (all(p_uv >= vec2<f32>(0.0)) && all(p_uv <= vec2<f32>(1.0))) {
                let prev_px = clamp_px(vec2<i32>(floor(p_uv * u.viewport.xy)));
                let prev_g = textureLoad(prev_gbuf_tex, prev_px, 0);
                let z_tol = max(z_c * 0.08, 0.14);
                if (prev_g.w >= 0.0 && abs(prev_g.w - z_c) <= z_tol && dot(prev_g.xyz, n_c) > 0.85) {
                    let prev_h = textureSampleLevel(prev_hist_tex, lin_sampler, p_uv, 0.0);
                    filtered = mix(prev_h, filtered, alpha);
                }
            }
        }
    }

    return vec4<f32>(clamp(filtered.rgb, vec3<f32>(0.0), vec3<f32>(32.0)), clamp(filtered.a, 0.0, 1.0));
}
"#
    )
}

/// Stage 3: Fullscreen additive composite (`filtered_gi` + albedo deconvolution + Fresnel specular
/// + [`crate::ColorHook`]).
pub(super) fn build_composite_wgsl() -> String {
    let header = DDGI_RENDER_HEADER_WGSL
        .split("fn ddgi_sample_radiance_common")
        .next()
        .unwrap_or(DDGI_RENDER_HEADER_WGSL);
    let sample_fn = DDGI_RENDER_HEADER_WGSL
        .find("fn ddgi_sample_radiance_common")
        .map_or("", |i| &DDGI_RENDER_HEADER_WGSL[i..]);
    format!(
        "{header}\n{}\n{sample_fn}\n{}",
        r#"
@group(0) @binding(0) var<uniform> u: DynamicGiUniforms;
@group(0) @binding(1) var scene_depth: texture_depth_2d;
@group(0) @binding(2) var opaque_color_tex: texture_2d<f32>;
@group(0) @binding(3) var irr_atlas: texture_2d<f32>;
@group(0) @binding(4) var mom_atlas: texture_2d<f32>;
@group(0) @binding(5) var lin_sampler: sampler;
@group(0) @binding(6) var state_tex: texture_2d<f32>;
@group(0) @binding(7) var filtered_gi_tex: texture_2d<f32>;
@group(0) @binding(8) var cur_gbuf_tex: texture_2d<f32>;
"#,
        r#"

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

fn reconstruct_world_pos(uv: vec2<f32>, depth: f32) -> vec3<f32> {
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0);
    let wp = u.inv_view_proj * ndc;
    let inv_w = 1.0 / select(wp.w, 1e-6, abs(wp.w) < 1e-6);
    return wp.xyz * inv_w;
}

fn estimate_receiver_albedo(opaque_rgb: vec3<f32>, normal: vec3<f32>) -> vec3<f32> {
    let safe = max(opaque_rgb, vec3<f32>(0.0));
    let hemi_t = clamp(normal.y * 0.5 + 0.5, 0.0, 1.0);
    let e_amb = mix(u.sky_ground_exposure.rgb, u.sky_up_radius.rgb, hemi_t) * 0.955;
    let c_dir = max(vec3<f32>(u.rot_row0.w, u.rot_row1.w, u.rot_row2.w), vec3<f32>(0.25));

    let max_refl = 0.86;
    let k_vec = (safe * (1.0 / max_refl) - e_amb) / c_dir;
    let k_dir = max(0.0, max(k_vec.r, max(k_vec.g, k_vec.b)));
    let denom = max(e_amb + k_dir * c_dir, vec3<f32>(1e-5));
    let deconv = clamp(safe / denom, vec3<f32>(0.03), vec3<f32>(0.88));

    let detinted = safe / c_dir;
    let peak_dt = max(detinted.r, max(detinted.g, detinted.b));
    let neutral = vec3<f32>(0.78);
    let zero_amb_chroma = clamp(detinted * (0.80 / max(peak_dt, 1e-5)), vec3<f32>(0.03), vec3<f32>(0.88));
    let zero_amb = mix(neutral, zero_amb_chroma, smoothstep(0.004, 0.06, peak_dt));

    let min_amb = min(e_amb.r, min(e_amb.g, e_amb.b));
    let max_safe = max(safe.r, max(safe.g, safe.b));
    // Avoid amplifying 8-bit sRGB black-floor quantization (e.g. `[0, 0, 1]`) into saturated tint.
    let quant_valid = select(1.0, smoothstep(0.0008, 0.0035, max_safe), u.camera_pos_hdr.w < 0.5);
    return mix(zero_amb, deconv, smoothstep(0.00002, 0.00015, min_amb) * quant_valid);
}

@fragment
fn fs_ddgi_composite(in: FsOut) -> @location(0) vec4<f32> {
    let intensity = u.inv_probe_spacing_intensity.w;
    let spec_intensity = u.lumen_params.x;
    let contact_intensity = u.lumen_params.y;
    if (intensity <= 1e-5 && spec_intensity <= 1e-5 && contact_intensity <= 1e-5) {
        return vec4<f32>(0.0);
    }

    let px = clamp_px(vec2<i32>(in.position.xy));
    let d_c = textureLoad(scene_depth, px, 0);
    if (d_c >= 0.99999) {
        return vec4<f32>(0.0);
    }
    let gbuf = textureLoad(cur_gbuf_tex, px, 0);
    if (gbuf.w < 0.0) {
        return vec4<f32>(0.0);
    }

    let uv = (vec2<f32>(px) + vec2<f32>(0.5)) * u.viewport.zw;
    let world_pos = reconstruct_world_pos(uv, d_c);
    let normal = gbuf.xyz;
    let to_cam = u.camera_pos_hdr.xyz - world_pos;
    let view_dir = normalize(select(vec3<f32>(0.0, 0.0, 1.0), to_cam, dot(to_cam, to_cam) > 1e-10));

    let filtered = textureLoad(filtered_gi_tex, px, 0);
    let opaque_rgb = textureLoad(opaque_color_tex, px, 0).rgb;
    let albedo = estimate_receiver_albedo(opaque_rgb, normal);

    var spec_bounce = vec3<f32>(0.0);
    if (spec_intensity > 1e-4) {
        let refl_dir = normalize(reflect(-view_dir, normal));
        let spec_rad = ddgi_sample_radiance_common(
            irr_atlas,
            mom_atlas,
            state_tex,
            lin_sampler,
            world_pos,
            normal,
            refl_dir,
            view_dir,
        );
        let ndotv = clamp(dot(normal, view_dir), 0.0, 1.0);
        let om = 1.0 - ndotv;
        let om2 = om * om;
        let fresnel = 0.04 + 0.96 * (om2 * om2 * om);
        spec_bounce = spec_rad * (fresnel * spec_intensity * filtered.a);
    }

    let gi_bounce = albedo * filtered.rgb + spec_bounce;
    if (dot(gi_bounce, vec3<f32>(1.0)) <= 1e-6) {
        return vec4<f32>(0.0);
    }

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
    let header = DDGI_RENDER_HEADER_WGSL
        .split("fn ddgi_sample_radiance_common")
        .next()
        .unwrap_or(DDGI_RENDER_HEADER_WGSL);
    format!(
        "{header}\n{}",
        r#"
@group(0) @binding(0) var<uniform> u: DynamicGiUniforms;
@group(0) @binding(3) var irr_atlas: texture_2d<f32>;
@group(0) @binding(5) var lin_sampler: sampler;
@group(0) @binding(6) var state_tex: texture_2d<f32>;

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
    let ppr = max(u.counts.w, 1u);
    let state = textureLoad(state_tex, probe_state_px(iid, ppr), 0);
    let col = iid % ppr;
    let row = iid / ppr;
    let irr_sample = textureLoad(
        irr_atlas,
        vec2<i32>(i32(col * IRR_TILE + 1u), i32(row * IRR_TILE + 1u)),
        0,
    );
    let is_active = state.w >= 0.5 && irr_sample.a >= 0.5;
    let center = u.grid_min_hysteresis.xyz
        + vec3<f32>(probe_coord_from_index(iid, u.grid_dims.xyz)) * u.probe_spacing_max_dist.xyz
        + state.xyz;
    let radius = select(0.0, u.sky_up_radius.w, is_active);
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
