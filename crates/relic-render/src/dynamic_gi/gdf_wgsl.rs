//! WGSL compute shaders and shared sphere-tracing helpers for the `64 × 32 × 64` Global Distance
//! Field (GDF) clipmap, soft distance-field shadows, DFAO, and per-proxy-face multi-bounce
//! Surface Cache (`--features "dynamic-gi compute"`).
//!
//! Uses `Rgba16Float` 3D texture storage (`.r` = signed distance in metres, `.gba` = smooth outward
//! SDF normal) because baseline WebGPU (`wgpu::Features::empty()`) guarantees `STORAGE_BINDING` and
//! hardware trilinear filtering on `Rgba16Float` (whereas `R16Float` lacks `STORAGE_BINDING` in
//! baseline WebGPU).

#[cfg(feature = "compute")]
use super::compute_wgsl::DDGI_COMPUTE_COMMON_WGSL;

/// Build-uniform header shared by `cs_gdf_build` (`@workgroup_size(4, 4, 4)`).
#[cfg(feature = "compute")]
const GDF_BUILD_WGSL: &str = r#"
struct GpuGiProxy {
    inv_world: mat4x4<f32>,
    world_sphere: vec4<f32>,
    shape_params: vec4<f32>,
    albedo_flags: vec4<f32>,
    emissive_rough: vec4<f32>,
};

struct GdfBuildUniforms {
    // xyz = world min corner of GDF volume, w = max voxel edge length in metres
    gdf_min_voxel: vec4<f32>,
    // xyz = voxel size in metres, w = signed distance clamp band in metres
    voxel_size_band: vec4<f32>,
    // xyz = dirty voxel offset, w = proxy_count
    voxel_offset_proxies: vec4<u32>,
    // xyz = dirty voxel extent, w = full grid dims packed (nx | (ny << 8) | (nz << 16))
    voxel_dims_packed: vec4<u32>,
};

@group(0) @binding(0) var<uniform> gu: GdfBuildUniforms;
@group(0) @binding(1) var<storage, read> proxies: array<GpuGiProxy>;
@group(0) @binding(2) var out_gdf_tex: texture_storage_3d<rgba16float, write>;
@group(0) @binding(3) var<storage, read_write> out_gdf_owner: array<u32>;

struct ProxySdfSample {
    dist: f32,
    normal: vec3<f32>,
};

fn eval_proxy_sdf(p: GpuGiProxy, world_pos: vec3<f32>) -> ProxySdfSample {
    let W = p.inv_world;
    let row0 = vec3<f32>(W[0].x, W[1].x, W[2].x);
    let row1 = vec3<f32>(W[0].y, W[1].y, W[2].y);
    let row2 = vec3<f32>(W[0].z, W[1].z, W[2].z);
    let inv_s = max(vec3<f32>(length(row0), length(row1), length(row2)), vec3<f32>(1e-6));
    let scale = 1.0 / inv_s;
    let ax0 = row0 * scale.x;
    let ax1 = row1 * scale.y;
    let ax2 = row2 * scale.z;
    let lp = (W * vec4<f32>(world_pos, 1.0)).xyz * scale;
    let kind = p.shape_params.w;

    var d = 1e6;
    var ln = vec3<f32>(0.0, 1.0, 0.0);
    if (kind < 0.5) {
        let h = p.shape_params.xyz * scale;
        let q = abs(lp) - h;
        let out_v = max(q, vec3<f32>(0.0));
        let out_len = length(out_v);
        let inside = min(max(q.x, max(q.y, q.z)), 0.0);
        d = out_len + inside;
        let sgn = vec3<f32>(
            select(-1.0, 1.0, lp.x >= 0.0),
            select(-1.0, 1.0, lp.y >= 0.0),
            select(-1.0, 1.0, lp.z >= 0.0),
        );
        if (out_len > 1e-5) {
            ln = (out_v * sgn) / out_len;
        } else if (q.x >= q.y && q.x >= q.z) {
            ln = vec3<f32>(sgn.x, 0.0, 0.0);
        } else if (q.y >= q.z) {
            ln = vec3<f32>(0.0, sgn.y, 0.0);
        } else {
            ln = vec3<f32>(0.0, 0.0, sgn.z);
        }
    } else if (kind < 1.5) {
        let r = p.shape_params.x * max(scale.x, max(scale.y, scale.z));
        let l = length(lp);
        d = l - r;
        ln = select(vec3<f32>(0.0, 1.0, 0.0), lp / max(l, 1e-5), l > 1e-5);
    } else {
        // Y-axis cylinder SDF (quads are checked analytically so zero-thickness planes never leak).
        let r = p.shape_params.x * max(scale.x, scale.z);
        let hh = p.shape_params.y * scale.y;
        let r_xz = length(lp.xz);
        let d2 = vec2<f32>(r_xz - r, abs(lp.y) - hh);
        let out2 = max(d2, vec2<f32>(0.0));
        let out_l = length(out2);
        d = min(max(d2.x, d2.y), 0.0) + out_l;
        let r_dir = select(vec2<f32>(1.0, 0.0), lp.xz / max(r_xz, 1e-5), r_xz > 1e-5);
        let sy = select(-1.0, 1.0, lp.y >= 0.0);
        if (out_l > 1e-5) {
            let w2 = out2 / out_l;
            ln = vec3<f32>(r_dir.x * w2.x, sy * w2.y, r_dir.y * w2.x);
        } else if (d2.x > d2.y) {
            ln = vec3<f32>(r_dir.x, 0.0, r_dir.y);
        } else {
            ln = vec3<f32>(0.0, sy, 0.0);
        }
    }

    let wn = ax0 * ln.x + ax1 * ln.y + ax2 * ln.z;
    let wn_l = length(wn);
    var res: ProxySdfSample;
    res.dist = d;
    res.normal = select(vec3<f32>(0.0, 1.0, 0.0), wn / max(wn_l, 1e-5), wn_l > 1e-5);
    return res;
}

@compute @workgroup_size(4, 4, 4)
fn cs_gdf_build(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dirty_dims = gu.voxel_dims_packed.xyz;
    if (any(gid >= dirty_dims)) {
        return;
    }
    let packed = gu.voxel_dims_packed.w;
    let nx = packed & 0xffu;
    let ny = (packed >> 8u) & 0xffu;
    let voxel = gu.voxel_offset_proxies.xyz + gid;
    let voxel_size = gu.voxel_size_band.xyz;
    let band = gu.voxel_size_band.w;
    let world_p = gu.gdf_min_voxel.xyz + (vec3<f32>(voxel) + vec3<f32>(0.5)) * voxel_size;

    var best_d = band;
    var best_n = vec3<f32>(0.0, 1.0, 0.0);
    var best_owner = 0xffffffffu;
    let proxy_count = gu.voxel_offset_proxies.w;

    for (var i = 0u; i < proxy_count; i = i + 1u) {
        let p = proxies[i];
        let kind = p.shape_params.w;
        // Skip zero-thickness single-sided quads (handled analytically) and non-shadow-casters.
        if (kind >= 1.5 && kind < 2.5) {
            continue;
        }
        let flags = u32(p.albedo_flags.w + 0.25);
        if ((flags & 1u) == 0u) {
            continue;
        }
        let lb = distance(world_p, p.world_sphere.xyz) - p.world_sphere.w;
        if (lb >= best_d) {
            continue;
        }
        let s = eval_proxy_sdf(p, world_p);
        if (s.dist < best_d) {
            best_d = s.dist;
            best_n = s.normal;
            best_owner = i;
        }
    }

    let clamped_d = clamp(best_d, -band, band);
    textureStore(out_gdf_tex, vec3<i32>(voxel), vec4<f32>(clamped_d, best_n));
    let flat_idx = (voxel.z * ny + voxel.y) * nx + voxel.x;
    out_gdf_owner[flat_idx] = best_owner;
}
"#;

/// Shared WGSL helpers for sampling the 3D GDF clipmap (DFAO, soft SDF shadows, sphere-tracing,
/// and proxy-face surface-cache indexing).
pub(super) const GDF_QUERY_WGSL: &str = r#"
fn gdf_box_max(u_gdf_min: vec3<f32>, u_gdf_inv_size: vec3<f32>) -> vec3<f32> {
    return u_gdf_min + 1.0 / max(u_gdf_inv_size, vec3<f32>(1e-5));
}

fn gdf_world_to_uvw(p: vec3<f32>, gdf_min: vec3<f32>, gdf_inv_size: vec3<f32>) -> vec3<f32> {
    return (p - gdf_min) * gdf_inv_size;
}

fn gdf_in_bounds(uvw: vec3<f32>) -> bool {
    return all(uvw >= vec3<f32>(0.01)) && all(uvw <= vec3<f32>(0.99));
}

fn gdf_owner_index(uvw: vec3<f32>, dims: vec3<u32>) -> u32 {
    let f = clamp(uvw * vec3<f32>(dims), vec3<f32>(0.0), vec3<f32>(dims) - vec3<f32>(0.5));
    let c = min(vec3<u32>(floor(f)), dims - vec3<u32>(1u));
    return (c.z * dims.y + c.y) * dims.x + c.x;
}

fn gdf_local_face_index(local_n: vec3<f32>) -> u32 {
    let ax = abs(local_n.x);
    let ay = abs(local_n.y);
    let az = abs(local_n.z);
    if (ax >= ay && ax >= az) {
        return select(1u, 0u, local_n.x >= 0.0);
    }
    if (ay >= az) {
        return select(3u, 2u, local_n.y >= 0.0);
    }
    return select(5u, 4u, local_n.z >= 0.0);
}

fn gdf_face_local_normal(face_id: u32) -> vec3<f32> {
    if (face_id == 0u) { return vec3<f32>(1.0, 0.0, 0.0); }
    if (face_id == 1u) { return vec3<f32>(-1.0, 0.0, 0.0); }
    if (face_id == 2u) { return vec3<f32>(0.0, 1.0, 0.0); }
    if (face_id == 3u) { return vec3<f32>(0.0, -1.0, 0.0); }
    if (face_id == 4u) { return vec3<f32>(0.0, 0.0, 1.0); }
    return vec3<f32>(0.0, 0.0, -1.0);
}

const SC_TILES_PER_SIDE: u32 = 4u;
const SC_TILES_PER_FACE: u32 = 16u;
const SC_CARDS_PER_PROXY: u32 = 96u;

fn gdf_face_tile_index(local_pos: vec3<f32>, local_n: vec3<f32>, half_ext: vec3<f32>) -> u32 {
    let face_id = gdf_local_face_index(local_n);
    let safe_h = max(half_ext, vec3<f32>(1e-4));
    var uv_n = vec2<f32>(0.0);
    if (face_id <= 1u) {
        uv_n = vec2<f32>(local_pos.z / safe_h.z, local_pos.y / safe_h.y);
    } else if (face_id <= 3u) {
        uv_n = vec2<f32>(local_pos.x / safe_h.x, local_pos.z / safe_h.z);
    } else {
        uv_n = vec2<f32>(local_pos.x / safe_h.x, local_pos.y / safe_h.y);
    }
    let uv01 = clamp(uv_n * 0.5 + vec2<f32>(0.5), vec2<f32>(0.0), vec2<f32>(0.9999));
    let tu = min(u32(floor(uv01.x * f32(SC_TILES_PER_SIDE))), SC_TILES_PER_SIDE - 1u);
    let tv = min(u32(floor(uv01.y * f32(SC_TILES_PER_SIDE))), SC_TILES_PER_SIDE - 1u);
    return face_id * SC_TILES_PER_FACE + tv * SC_TILES_PER_SIDE + tu;
}

fn eval_dfao_gdf(
    gdf_tex: texture_3d<f32>,
    lin_sampler: sampler,
    pos: vec3<f32>,
    normal: vec3<f32>,
    gdf_min: vec3<f32>,
    gdf_inv_size: vec3<f32>,
    voxel_m: f32,
) -> f32 {
    let base_step = clamp(voxel_m * 1.15, 0.14, 0.65);
    var occ = 0.0;
    var w = 0.55;
    for (var s = 1u; s <= 4u; s = s + 1u) {
        let dist_s = base_step * f32(s) * (0.75 + 0.25 * f32(s));
        let sp = pos + normal * dist_s;
        let uvw = gdf_world_to_uvw(sp, gdf_min, gdf_inv_size);
        if (gdf_in_bounds(uvw)) {
            let d = textureSampleLevel(gdf_tex, lin_sampler, uvw, 0.0).r;
            let delta = max(dist_s - d, 0.0);
            occ += (delta / max(dist_s, 1e-4)) * w;
        }
        w *= 0.54;
    }
    return clamp(1.0 - occ * 1.25, 0.18, 1.0);
}
"#;

/// Builds the WGSL source for `cs_gdf_build`.
#[cfg(feature = "compute")]
pub(super) fn build_gdf_wgsl() -> String {
    GDF_BUILD_WGSL.to_owned()
}

/// Builds the WGSL source for `cs_ddgi_update_surface_cache`, computing per-proxy-face direct +
/// emissive + previous-frame indirect irradiance feedback clamped for energy conservation.
#[cfg(feature = "compute")]
pub(super) fn build_surface_cache_wgsl() -> String {
    format!(
        "{DDGI_COMPUTE_COMMON_WGSL}\n{GDF_QUERY_WGSL}\n{}",
        r#"
@group(0) @binding(0) var<uniform> u: DynamicGiUniforms;
@group(0) @binding(1) var<storage, read> proxies: array<GpuGiProxy>;
@group(0) @binding(2) var prev_irr_atlas: texture_2d<f32>;
@group(0) @binding(3) var prev_mom_atlas: texture_2d<f32>;
@group(0) @binding(4) var lin_sampler: sampler;
@group(0) @binding(5) var prev_state_tex: texture_2d<f32>;
@group(0) @binding(6) var gdf_tex: texture_3d<f32>;
@group(0) @binding(7) var<storage, read> prev_surface_cache: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read_write> cur_surface_cache: array<vec4<f32>>;

fn sc_soft_shadow(ro: vec3<f32>, rd: vec3<f32>, max_t: f32) -> f32 {
    if (u.gdf_dims_quads.x <= 1u) {
        return 1.0;
    }
    let gdf_min = u.gdf_min_voxel.xyz;
    let gdf_inv_size = u.gdf_inv_size_band.xyz;
    let voxel_m = max(u.gdf_min_voxel.w, 0.08);
    var t = voxel_m * 0.45;
    var vis = 1.0;
    for (var s = 0u; s < 18u; s = s + 1u) {
        if (t >= max_t) {
            break;
        }
        let uvw = gdf_world_to_uvw(ro + rd * t, gdf_min, gdf_inv_size);
        if (!gdf_in_bounds(uvw)) {
            break;
        }
        let d = textureSampleLevel(gdf_tex, lin_sampler, uvw, 0.0).r;
        if (d < 0.015) {
            return 0.0;
        }
        vis = min(vis, clamp((8.0 * d) / max(t, 0.05), 0.0, 1.0));
        t += max(d * 0.90, voxel_m * 0.25);
    }
    return smoothstep(0.0, 1.0, vis);
}

fn sc_sample_prev_irradiance(world_pos: vec3<f32>, normal: vec3<f32>) -> vec3<f32> {
    if (u.prev_grid_min_valid.w < 0.5) {
        return vec3<f32>(0.0);
    }
    let dims = u.grid_dims.xyz;
    let prev_min = u.prev_grid_min_valid.xyz;
    let spacing = u.probe_spacing_max_dist.xyz;
    let max_coord = vec3<f32>(dims - vec3<u32>(1u));
    let biased_pos = world_pos + normal * max(u.biases_bounce_sky.x * 0.65, 0.08);
    let rel = (biased_pos - prev_min) * u.inv_probe_spacing_intensity.xyz;
    if (any(rel < vec3<f32>(-0.5)) || any(rel > max_coord + vec3<f32>(0.5))) {
        return vec3<f32>(0.0);
    }
    let clamped = clamp(rel, vec3<f32>(0.0), max_coord);
    let base_f = floor(clamped);
    let alpha = clamped - base_f;
    let base = min(vec3<u32>(base_f), dims - vec3<u32>(1u));
    let max_idx = dims - vec3<u32>(1u);
    let ppr = u.counts.w;
    let inv_irr = u.atlas_inv_sizes.xy;
    let inv_mom = u.atlas_inv_sizes.zw;

    var sum_irr = vec3<f32>(0.0);
    var sum_w = 0.0;
    for (var k = 0u; k < 8u; k = k + 1u) {
        let off = vec3<u32>(k & 1u, (k >> 1u) & 1u, (k >> 2u) & 1u);
        let c = min(base + off, max_idx);
        let pidx = probe_index_from_coord(c, dims);
        let pstate = textureLoad(prev_state_tex, probe_state_px(pidx, ppr), 0);
        if (pstate.w < 0.5) {
            continue;
        }
        let wx = max(select(1.0 - alpha.x, alpha.x, off.x == 1u), 0.005);
        let wy = max(select(1.0 - alpha.y, alpha.y, off.y == 1u), 0.005);
        let wz = max(select(1.0 - alpha.z, alpha.z, off.z == 1u), 0.005);
        let trilin = wx * wy * wz;
        let probe_pos = prev_min + vec3<f32>(c) * spacing + pstate.xyz;
        let true_to_probe = probe_pos - world_pos;
        let true_len = length(true_to_probe);
        let true_dir = select(normal, true_to_probe / max(true_len, 1e-5), true_len > 1e-5);
        let raw_nd = dot(true_dir, normal);
        if (raw_nd <= -0.02) {
            continue;
        }
        let backface_w = smoothstep(-0.02, 0.24, raw_nd);
        let probe_to_biased = biased_pos - probe_pos;
        let dist_to_biased = length(probe_to_biased);
        let dir_from_probe = select(
            -normal,
            probe_to_biased / max(dist_to_biased, 1e-5),
            dist_to_biased > 1e-5,
        );
        let mom = textureSampleLevel(
            prev_mom_atlas,
            lin_sampler,
            moments_atlas_uv(pidx, dir_from_probe, ppr, inv_mom),
            0.0,
        ).xy;
        let dist_check = max(dist_to_biased - 0.03, 0.0);
        var cheb_w = 1.0;
        if (dist_check > mom.x) {
            let variance = abs(mom.y - mom.x * mom.x) + 0.0020;
            let diff = dist_check - mom.x;
            let raw_cheb = variance / (variance + diff * diff);
            let cubed = raw_cheb * raw_cheb * raw_cheb;
            cheb_w = smoothstep(0.08, 1.0, cubed);
        }
        if (cheb_w < 0.20) {
            cheb_w = (cheb_w * cheb_w * cheb_w) * 25.0;
        }
        let w = trilin * backface_w * cheb_w;
        if (w > 1e-6) {
            let irr_s = textureSampleLevel(
                prev_irr_atlas,
                lin_sampler,
                irradiance_atlas_uv(pidx, normal, ppr, inv_irr),
                0.0,
            );
            if (irr_s.a >= 0.5) {
                sum_irr += max(irr_s.rgb, vec3<f32>(0.0)) * w;
                sum_w += w;
            }
        }
    }
    if (sum_w <= 1e-5) {
        return vec3<f32>(0.0);
    }
    return sum_irr / max(sum_w, 1e-3);
}

@compute @workgroup_size(64, 1, 1)
fn cs_ddgi_update_surface_cache(@builtin(global_invocation_id) gid: vec3<u32>) {
    let proxy_count = u.counts.y;
    let total_cards = proxy_count * SC_CARDS_PER_PROXY;
    if (gid.x >= total_cards) {
        return;
    }
    let pidx = gid.x / SC_CARDS_PER_PROXY;
    let card_in_proxy = gid.x - pidx * SC_CARDS_PER_PROXY;
    let face_id = card_in_proxy / SC_TILES_PER_FACE;
    let tile_id = card_in_proxy - face_id * SC_TILES_PER_FACE;
    let tu = tile_id % SC_TILES_PER_SIDE;
    let tv = tile_id / SC_TILES_PER_SIDE;
    let tile_uv = vec2<f32>(
        ((f32(tu) + 0.5) / f32(SC_TILES_PER_SIDE)) * 2.0 - 1.0,
        ((f32(tv) + 0.5) / f32(SC_TILES_PER_SIDE)) * 2.0 - 1.0,
    );
    let p = proxies[pidx];

    let W = p.inv_world;
    let row0 = vec3<f32>(W[0].x, W[1].x, W[2].x);
    let row1 = vec3<f32>(W[0].y, W[1].y, W[2].y);
    let row2 = vec3<f32>(W[0].z, W[1].z, W[2].z);
    let inv_s = max(vec3<f32>(length(row0), length(row1), length(row2)), vec3<f32>(1e-6));
    let scale = 1.0 / inv_s;
    let ax0 = row0 * scale.x;
    let ax1 = row1 * scale.y;
    let ax2 = row2 * scale.z;

    let ln = gdf_face_local_normal(face_id);
    let kind = p.shape_params.w;
    var local_offset = vec3<f32>(0.0);
    if (kind < 0.5 || (kind >= 1.5 && kind < 2.5)) {
        let h = select(
            p.shape_params.xyz * scale,
            vec3<f32>(p.shape_params.x * scale.x, 0.01, p.shape_params.z * scale.z),
            kind >= 1.5,
        );
        if (face_id <= 1u) {
            local_offset = vec3<f32>(ln.x * h.x, tile_uv.y * h.y, tile_uv.x * h.z);
        } else if (face_id <= 3u) {
            local_offset = vec3<f32>(tile_uv.x * h.x, ln.y * h.y, tile_uv.y * h.z);
        } else {
            local_offset = vec3<f32>(tile_uv.x * h.x, tile_uv.y * h.y, ln.z * h.z);
        }
    } else if (kind < 1.5) {
        let r = p.shape_params.x * max(scale.x, max(scale.y, scale.z));
        local_offset = ln * r;
    } else {
        let r = p.shape_params.x * max(scale.x, scale.z);
        let hh = p.shape_params.y * scale.y;
        let ext = select(r, hh, abs(ln.y) > 0.5);
        local_offset = ln * ext;
    }
    let world_n_raw = ax0 * ln.x + ax1 * ln.y + ax2 * ln.z;
    let world_n = normalize(select(vec3<f32>(0.0, 1.0, 0.0), world_n_raw, dot(world_n_raw, world_n_raw) > 1e-10));
    let face_pos = p.world_sphere.xyz + ax0 * local_offset.x + ax1 * local_offset.y + ax2 * local_offset.z;

    // Energy-conserving albedo clamp guarantees multi-bounce convergence (`albedo * bounce <= 0.81`).
    let albedo = min(max(p.albedo_flags.rgb, vec3<f32>(0.0)), vec3<f32>(0.85));
    let bounce_k = clamp(u.biases_bounce_sky.z, 0.0, 0.95);
    var indirect_irr = vec3<f32>(0.0);
    if (bounce_k > 1e-4 && dot(albedo, vec3<f32>(1.0)) > 1e-4) {
        indirect_irr = sc_sample_prev_irradiance(face_pos, world_n) * bounce_k;
    }
    // Store outgoing indirect radiance contributed by this face tile onto probe hits.
    let new_val = clamp(albedo * indirect_irr, vec3<f32>(0.0), vec3<f32>(32.0));
    let hyst = u.grid_min_hysteresis.w;
    let prev = prev_surface_cache[gid.x];
    var final_val = new_val;
    if (u.prev_grid_min_valid.w > 0.5 && prev.w > 0.5 && hyst > 1e-4) {
        final_val = mix(new_val, max(prev.rgb, vec3<f32>(0.0)), hyst);
    }
    cur_surface_cache[gid.x] = vec4<f32>(final_val, 1.0);
}
"#
    )
}

#[cfg(test)]
mod tests {
    use super::super::composite_wgsl::{
        build_composite_wgsl, build_debug_probe_wgsl, build_filter_wgsl, build_gather_wgsl,
    };
    #[cfg(feature = "compute")]
    use super::super::{compute_wgsl, trace_wgsl};
    #[cfg(feature = "compute")]
    use super::*;

    fn assert_wgsl_all_backends(label: &str, src: &str) {
        rune_wgsl::parse_and_validate_with_caps(src, rune_wgsl::WgslCapabilities::empty())
            .unwrap_or_else(|e| panic!("{label}: WGSL validation failed: {e}"));
        let _ = rune_wgsl::compile_to_msl(src, &rune_wgsl::MslOptions::default())
            .unwrap_or_else(|e| panic!("{label}: MSL compile failed: {e}"));
        let _ = rune_wgsl::compile_to_hlsl(src, &rune_wgsl::HlslOptions::default())
            .unwrap_or_else(|e| panic!("{label}: HLSL compile failed: {e}"));
        let _ = rune_wgsl::compile_to_spv(src, &rune_wgsl::SpvOptions::default())
            .unwrap_or_else(|e| panic!("{label}: SPIR-V compile failed: {e}"));
    }

    #[test]
    fn lumen_dynamic_gi_shaders_compile_to_msl_hlsl_and_spirv() {
        assert_wgsl_all_backends("ddgi_gather", &build_gather_wgsl());
        assert_wgsl_all_backends("ddgi_filter", &build_filter_wgsl());
        assert_wgsl_all_backends("ddgi_composite", &build_composite_wgsl());
        assert_wgsl_all_backends("ddgi_debug_probe", &build_debug_probe_wgsl());
        #[cfg(feature = "compute")]
        {
            assert_wgsl_all_backends("ddgi_gdf_build", &build_gdf_wgsl());
            assert_wgsl_all_backends("ddgi_surface_cache", &build_surface_cache_wgsl());
            assert_wgsl_all_backends("ddgi_relocate", &trace_wgsl::build_relocate_wgsl());
            assert_wgsl_all_backends("ddgi_trace", &trace_wgsl::build_trace_wgsl());
            assert_wgsl_all_backends("ddgi_update", &compute_wgsl::build_update_wgsl());
        }
    }
}
