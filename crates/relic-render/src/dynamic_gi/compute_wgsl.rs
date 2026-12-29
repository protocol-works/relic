//! Shared WGSL compute definitions and DDGI Compute Pass 2 (`cs_ddgi_update_irradiance`,
//! `cs_ddgi_update_moments`, `--features compute`).
//!
//! Performs cooperative workgroup shared-memory octahedral convolution (`8 × 8` interior + `1 px`
//! border for diffuse irradiance; `16 × 16` interior + `1 px` border for Chebyshev radial depth
//! moments) with world-space temporal hysteresis and seam-free octahedral wrap border copy.

/// Shared WGSL structs, octahedral bijection, and spherical-Fibonacci ray generator shared across
/// `trace_wgsl` and `compute_wgsl`.
pub(super) const DDGI_COMPUTE_COMMON_WGSL: &str = r#"
const PI: f32 = 3.14159265359;
const GOLDEN_ANGLE: f32 = 2.39996322973;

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

struct GpuGiProxy {
    inv_world: mat4x4<f32>,
    world_sphere: vec4<f32>,
    shape_params: vec4<f32>,
    albedo_flags: vec4<f32>,
    emissive_rough: vec4<f32>,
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

fn ddgi_oct_to_dir(oct: vec2<f32>) -> vec3<f32> {
    var v = vec3<f32>(oct.x, oct.y, 1.0 - abs(oct.x) - abs(oct.y));
    if (v.z < 0.0) {
        let folded = (vec2<f32>(1.0) - abs(v.yx)) * oct_sign_not_zero(v.xy);
        v.x = folded.x;
        v.y = folded.y;
    }
    return normalize(v);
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

fn probe_world_pos(probe_idx: u32, grid_min: vec3<f32>, spacing: vec3<f32>, dims: vec3<u32>) -> vec3<f32> {
    let c = probe_coord_from_index(probe_idx, dims);
    return grid_min + vec3<f32>(c) * spacing;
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

fn spherical_fibonacci_rotated(
    ray_idx: u32,
    ray_count: u32,
    r0: vec3<f32>,
    r1: vec3<f32>,
    r2: vec3<f32>,
) -> vec3<f32> {
    let n = max(f32(ray_count), 1.0);
    let z = 1.0 - (2.0 * (f32(ray_idx) + 0.5)) / n;
    let r = sqrt(max(1.0 - z * z, 0.0));
    let phi = f32(ray_idx) * GOLDEN_ANGLE;
    let raw = vec3<f32>(r * cos(phi), z, r * sin(phi));
    return normalize(vec3<f32>(dot(r0, raw), dot(r1, raw), dot(r2, raw)));
}
"#;

/// Compute Pass 2a & 2b (`update`): updates `8 × 8` (+1px border) octahedral irradiance and
/// `16 × 16` (+1px border) Chebyshev moments with cooperative workgroup shared memory.
pub(super) fn build_update_wgsl() -> String {
    format!(
        "{DDGI_COMPUTE_COMMON_WGSL}\n{}",
        r#"
@group(0) @binding(0) var<uniform> u: DynamicGiUniforms;
@group(0) @binding(1) var<storage, read> ray_results: array<vec4<f32>>;
@group(0) @binding(2) var prev_irr_atlas: texture_2d<f32>;
@group(0) @binding(3) var prev_mom_atlas: texture_2d<f32>;
@group(0) @binding(4) var lin_sampler: sampler;
@group(0) @binding(5) var out_irr_atlas: texture_storage_2d<rgba16float, write>;
@group(0) @binding(6) var out_mom_atlas: texture_storage_2d<rgba16float, write>;
@group(0) @binding(7) var cur_state_tex: texture_2d<f32>;

var<workgroup> wg_rays: array<vec4<f32>, 128>;
var<workgroup> wg_dirs: array<vec3<f32>, 128>;
var<workgroup> wg_irr: array<vec3<f32>, 64>;
var<workgroup> wg_mom: array<vec2<f32>, 256>;

fn border_mapping(b: u32, s: u32) -> vec4<u32> {
    if (b < s) {
        let lx = b + 1u;
        return vec4<u32>(lx, 0u, s - 1u - b, 0u);
    }
    if (b < 2u * s) {
        let k = b - s;
        let lx = k + 1u;
        return vec4<u32>(lx, s + 1u, s - 1u - k, s - 1u);
    }
    if (b < 3u * s) {
        let k = b - 2u * s;
        let ly = k + 1u;
        return vec4<u32>(0u, ly, 0u, s - 1u - k);
    }
    if (b < 4u * s) {
        let k = b - 3u * s;
        let ly = k + 1u;
        return vec4<u32>(s + 1u, ly, s - 1u, s - 1u - k);
    }
    let corner = b - 4u * s;
    if (corner == 0u) {
        return vec4<u32>(0u, 0u, s - 1u, s - 1u);
    }
    if (corner == 1u) {
        return vec4<u32>(s + 1u, 0u, 0u, s - 1u);
    }
    if (corner == 2u) {
        return vec4<u32>(0u, s + 1u, s - 1u, 0u);
    }
    return vec4<u32>(s + 1u, s + 1u, 0u, 0u);
}

fn find_prev_probe_index(probe_idx: u32) -> i32 {
    if (u.prev_grid_min_valid.w < 0.5) {
        return -1;
    }
    let dims = u.grid_dims.xyz;
    let wp = probe_world_pos(
        probe_idx,
        u.grid_min_hysteresis.xyz,
        u.probe_spacing_max_dist.xyz,
        dims,
    );
    let prev_cell_f = round((wp - u.prev_grid_min_valid.xyz) * u.inv_probe_spacing_intensity.xyz);
    let prev_cell = vec3<i32>(prev_cell_f);
    if (any(prev_cell < vec3<i32>(0)) || any(prev_cell >= vec3<i32>(dims))) {
        return -1;
    }
    return i32(probe_index_from_coord(vec3<u32>(prev_cell), dims));
}

@compute @workgroup_size(64, 1, 1)
fn cs_ddgi_update_irradiance(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    let probe_idx = wid.x;
    if (probe_idx >= u.grid_dims.w) {
        return;
    }
    let ray_count = min(u.counts.x, 128u);
    let base_ray = probe_idx * u.counts.x;
    var r_load = lid;
    while (r_load < ray_count) {
        wg_rays[r_load] = ray_results[base_ray + r_load];
        wg_dirs[r_load] = spherical_fibonacci_rotated(
            r_load,
            ray_count,
            u.rot_row0.xyz,
            u.rot_row1.xyz,
            u.rot_row2.xyz,
        );
        r_load = r_load + 64u;
    }
    workgroupBarrier();

    let ppr = max(u.counts.w, 1u);
    let state = textureLoad(cur_state_tex, probe_state_px(probe_idx, ppr), 0);

    var backface_rays = 0u;
    for (var r = 0u; r < ray_count; r = r + 1u) {
        if (wg_rays[r].w < 0.0) {
            backface_rays = backface_rays + 1u;
        }
    }
    let probe_active = select(0.0, 1.0, state.w >= 0.5 && backface_rays * 4u <= ray_count);

    let ix = lid & 7u;
    let iy = lid >> 3u;
    let oct = (vec2<f32>(f32(ix) + 0.5, f32(iy) + 0.5) * (1.0 / f32(IRR_INT))) * 2.0 - vec2<f32>(1.0);
    let texel_dir = ddgi_oct_to_dir(oct);

    var sum_rad = vec3<f32>(0.0);
    var sum_w = 0.0;
    if (probe_active >= 0.5) {
        for (var r = 0u; r < ray_count; r = r + 1u) {
            if (wg_rays[r].w < 0.0) {
                continue;
            }
            let w = max(dot(texel_dir, wg_dirs[r]), 0.0);
            if (w > 1e-5) {
                sum_rad += wg_rays[r].rgb * w;
                sum_w += w;
            }
        }
    }

    var new_irr = vec3<f32>(0.0);
    if (sum_w > 1e-5) {
        new_irr = sum_rad / sum_w;
    }

    let prev_pidx = find_prev_probe_index(probe_idx);
    var final_irr = new_irr;
    let hyst = u.grid_min_hysteresis.w;
    if (probe_active >= 0.5 && prev_pidx >= 0 && hyst > 1e-4) {
        let p_col = u32(prev_pidx) % ppr;
        let p_row = u32(prev_pidx) / ppr;
        let prev_px = vec2<i32>(i32(p_col * IRR_TILE + 1u + ix), i32(p_row * IRR_TILE + 1u + iy));
        let prev_sample = textureLoad(prev_irr_atlas, prev_px, 0);
        if (prev_sample.a >= 0.5) {
            let prev_irr = max(prev_sample.rgb, vec3<f32>(0.0));
            final_irr = mix(new_irr, prev_irr, hyst);
        }
    }
    final_irr = clamp(final_irr, vec3<f32>(0.0), vec3<f32>(64.0)) * probe_active;
    wg_irr[lid] = final_irr;

    let col = probe_idx % ppr;
    let row = probe_idx / ppr;
    let tile_base = vec2<i32>(i32(col * IRR_TILE), i32(row * IRR_TILE));
    textureStore(
        out_irr_atlas,
        tile_base + vec2<i32>(i32(1u + ix), i32(1u + iy)),
        vec4<f32>(final_irr, probe_active),
    );
    workgroupBarrier();

    if (lid < 36u) {
        let bm = border_mapping(lid, IRR_INT);
        let border_val = wg_irr[bm.w * IRR_INT + bm.z];
        textureStore(
            out_irr_atlas,
            tile_base + vec2<i32>(i32(bm.x), i32(bm.y)),
            vec4<f32>(border_val, probe_active),
        );
    }
}

@compute @workgroup_size(256, 1, 1)
fn cs_ddgi_update_moments(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    let probe_idx = wid.x;
    if (probe_idx >= u.grid_dims.w) {
        return;
    }
    let ray_count = min(u.counts.x, 128u);
    let base_ray = probe_idx * u.counts.x;
    if (lid < ray_count) {
        wg_rays[lid] = ray_results[base_ray + lid];
        wg_dirs[lid] = spherical_fibonacci_rotated(
            lid,
            ray_count,
            u.rot_row0.xyz,
            u.rot_row1.xyz,
            u.rot_row2.xyz,
        );
    }
    workgroupBarrier();

    let ix = lid & 15u;
    let iy = lid >> 4u;
    let oct = (vec2<f32>(f32(ix) + 0.5, f32(iy) + 0.5) * (1.0 / f32(MOM_INT))) * 2.0 - vec2<f32>(1.0);
    let texel_dir = ddgi_oct_to_dir(oct);
    let max_probe_dist = length(u.probe_spacing_max_dist.xyz) * 1.08;

    let ppr = max(u.counts.w, 1u);
    let state = textureLoad(cur_state_tex, probe_state_px(probe_idx, ppr), 0);
    let state_active = select(0.0, 1.0, state.w >= 0.5);

    var sum_mom = vec2<f32>(0.0);
    var sum_w = 0.0;
    var best_c = -2.0;
    var best_d = max_probe_dist;
    for (var r = 0u; r < ray_count; r = r + 1u) {
        let raw_c = dot(texel_dir, wg_dirs[r]);
        let d = min(max(wg_rays[r].w, 0.02), max_probe_dist);
        if (raw_c > best_c) {
            best_c = raw_c;
            best_d = d;
        }
        let c = max(raw_c, 0.0);
        if (c > 0.70) {
            // Razor-sharp c^64 lobe isolates close wall occluders from grazing open-air rays.
            let c2 = c * c;
            let c4 = c2 * c2;
            let c8 = c4 * c4;
            let c16 = c8 * c8;
            let c32 = c16 * c16;
            let w = c32 * c32;
            sum_mom += vec2<f32>(d, d * d) * w;
            sum_w += w;
        }
    }

    var new_mom = vec2<f32>(best_d, best_d * best_d);
    if (sum_w > 1e-9) {
        new_mom = sum_mom / sum_w;
    }

    let prev_pidx = find_prev_probe_index(probe_idx);
    var final_mom = new_mom;
    let hyst = u.grid_min_hysteresis.w;
    if (state_active >= 0.5 && prev_pidx >= 0 && hyst > 1e-4) {
        let p_col = u32(prev_pidx) % ppr;
        let p_row = u32(prev_pidx) / ppr;
        let prev_px = vec2<i32>(i32(p_col * MOM_TILE + 1u + ix), i32(p_row * MOM_TILE + 1u + iy));
        let prev_sample = textureLoad(prev_mom_atlas, prev_px, 0);
        if (prev_sample.w >= 0.5) {
            let prev_mom = max(prev_sample.xy, vec2<f32>(0.0));
            final_mom = mix(new_mom, prev_mom, hyst);
        }
    }
    final_mom = clamp(final_mom, vec2<f32>(0.0), vec2<f32>(250.0, 62500.0));
    wg_mom[lid] = final_mom;

    let col = probe_idx % ppr;
    let row = probe_idx / ppr;
    let tile_base = vec2<i32>(i32(col * MOM_TILE), i32(row * MOM_TILE));
    textureStore(
        out_mom_atlas,
        tile_base + vec2<i32>(i32(1u + ix), i32(1u + iy)),
        vec4<f32>(final_mom, 0.0, state_active),
    );
    workgroupBarrier();

    if (lid < 68u) {
        let bm = border_mapping(lid, MOM_INT);
        let border_val = wg_mom[bm.w * MOM_INT + bm.z];
        textureStore(
            out_mom_atlas,
            tile_base + vec2<i32>(i32(bm.x), i32(bm.y)),
            vec4<f32>(border_val, 0.0, state_active),
        );
    }
}
"#
    )
}
