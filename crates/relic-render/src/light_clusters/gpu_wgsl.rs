//! Baseline WebGPU compute shader (`wgpu::Features::empty()`) that bins up to 128 dynamic lights
//! into the finer 3D tile-slice cluster grid (`8`-column 2D slice sheet) and `512` fine 1D Z-bins
//! in a single compute dispatch.
//!
//! Workgroups (`@workgroup_size(8, 4, 1)` = 32 threads, one hardware SIMDgroup/warp) with
//! `workgroup_id.z < slices` first cooperatively cull all bounded light spheres against the
//! workgroup's `8 × 4` super-tile frustum cell into shared `var<workgroup>` memory, then refine
//! only the surviving lights per tile using exact view-space slab AABB + 4-plane Cauchy-Schwarz
//! frustum signed-distance tests (supporting both monocular and single-pass `VK_KHR_multiview`
//! stereo views). Layer `workgroup_id.z == slices` populates the 1D Z-bin rows in the same pass.

pub(super) const LIGHT_CLUSTER_BIN_WGSL: &str = r#"
struct GpuClusterSphere {
    // xyz = primary/left view-space (vx, vy, depth), w = padded radius (> 0).
    left_xyzr: vec4<f32>,
    // xyz = secondary/right view-space (vx, vy, depth) for stereo multiview, w = unused.
    right_xyz: vec4<f32>,
    // x = lo_l, y = hi_l, z = base_shift, w = cant_pad.
    depth_span: vec4<f32>,
    // x = light_slot (0..127), y = first_slice | (last_slice << 16), z = first_z, w = last_z.
    bins: vec4<u32>,
};

struct ClusterBinUniforms {
    everywhere: vec4<u32>,
    // x = tiles_x, y = tiles_y, z = slices, w = sphere_count.
    grid_counts: vec4<u32>,
    // x = is_perspective_left, y = is_perspective_right, z = is_stereo, w = z_bins.
    flags: vec4<u32>,
    // x = 1 / scale_x, y = 1 / scale_y, z = offset_x, w = offset_y.
    left_inv_proj: vec4<f32>,
    right_inv_proj: vec4<f32>,
    // x = left_near, y = left_far, z = right_near, w = right_far.
    clip_planes: vec4<f32>,
    // x = 1 / tiles_x, y = 1 / tiles_y, z = tile_pad, w = unused.
    tile_inv_pad: vec4<f32>,
    // [slab_near, slab_far, 0.0, 0.0] per depth slice.
    slab_depths: array<vec4<f32>, 64>,
    spheres: array<GpuClusterSphere, 128>,
};

@group(0) @binding(0) var<uniform> u: ClusterBinUniforms;
@group(0) @binding(1) var out_clusters: texture_storage_2d<rgba32uint, write>;

var<workgroup> wg_count: atomic<u32>;
var<workgroup> wg_spheres: array<u32, 128>;
// Cached monocular slice-clamped parameters `(sx, sy, sd, rem2_z)` and `(za, zb, r2_plane, slot)`
// so the per-tile phase broadcasts sequentially from on-chip Threadgroup SRAM.
var<workgroup> wg_mono_xyz_rem2: array<vec4<f32>, 128>;
var<workgroup> wg_mono_zab_r2p_slot: array<vec4<f32>, 128>;

fn set_mask_bit(mask: vec4<u32>, light_slot: u32) -> vec4<u32> {
    let word = light_slot >> 5u;
    let bit = 1u << (light_slot & 31u);
    return vec4<u32>(
        mask.x | select(0u, bit, word == 0u),
        mask.y | select(0u, bit, word == 1u),
        mask.z | select(0u, bit, word == 2u),
        mask.w | select(0u, bit, word == 3u),
    );
}

// Returns vec4(kx0, kx1, ky0, ky1) in view-space slope (perspective) or world-unit (orthographic)
// coordinates for the inclusive tile span [tx0..tx1_excl) x [ty0..ty1_excl) padded by `tile_pad`.
fn tile_rect_k(
    tx0: u32,
    tx1_excl: u32,
    ty0: u32,
    ty1_excl: u32,
    inv_proj: vec4<f32>,
) -> vec4<f32> {
    let inv_tx = u.tile_inv_pad.x;
    let inv_ty = u.tile_inv_pad.y;
    let pad = u.tile_inv_pad.z;
    let u0 = (f32(tx0) - pad) * inv_tx;
    let u1 = (f32(tx1_excl) + pad) * inv_tx;
    let v0 = (f32(ty0) - pad) * inv_ty;
    let v1 = (f32(ty1_excl) + pad) * inv_ty;
    let kx0 = (2.0 * u0 - 1.0 - inv_proj.z) * inv_proj.x;
    let kx1 = (2.0 * u1 - 1.0 - inv_proj.z) * inv_proj.x;
    let ky0 = (1.0 - 2.0 * v1 - inv_proj.w) * inv_proj.y;
    let ky1 = (1.0 - 2.0 * v0 - inv_proj.w) * inv_proj.y;
    return vec4<f32>(kx0, kx1, ky0, ky1);
}

fn sphere_hits_frustum_rect_norm(
    rect_k: vec4<f32>,
    rect_norm2: vec4<f32>,
    is_persp: bool,
    za: f32,
    zb: f32,
    sx: f32,
    sy: f32,
    sd: f32,
    rem2_z: f32,
    r2_plane: f32,
) -> bool {
    let kx0 = rect_k.x;
    let kx1 = rect_k.y;
    let ky0 = rect_k.z;
    let ky1 = rect_k.w;
    if (!is_persp) {
        let dx = max(max(kx0 - sx, sx - kx1), 0.0);
        let dy = max(max(ky0 - sy, sy - ky1), 0.0);
        return ((dx * dx + dy * dy) <= rem2_z);
    }
    let vx_min = kx0 * select(zb, za, kx0 >= 0.0);
    let vx_max = kx1 * select(za, zb, kx1 >= 0.0);
    let dx = max(max(vx_min - sx, sx - vx_max), 0.0);
    let rem2_x = rem2_z - dx * dx;
    if (rem2_x < 0.0) {
        return false;
    }
    let vy_min = ky0 * select(zb, za, ky0 >= 0.0);
    let vy_max = ky1 * select(za, zb, ky1 >= 0.0);
    let dy = max(max(vy_min - sy, sy - vy_max), 0.0);
    if ((dy * dy) > rem2_x) {
        return false;
    }
    // Conservative Cauchy-Schwarz plane distance tests against the 4 perspective side planes
    // through the camera origin (`+2e-5` relative slack guards FMA rounding at grazing tangency).
    let dl = kx0 * sd - sx;
    if ((dl > 0.0) && ((dl * dl) > (r2_plane * rect_norm2.x))) {
        return false;
    }
    let dr = sx - kx1 * sd;
    if ((dr > 0.0) && ((dr * dr) > (r2_plane * rect_norm2.y))) {
        return false;
    }
    let db = ky0 * sd - sy;
    if ((db > 0.0) && ((db * db) > (r2_plane * rect_norm2.z))) {
        return false;
    }
    let dt = sy - ky1 * sd;
    if ((dt > 0.0) && ((dt * dt) > (r2_plane * rect_norm2.w))) {
        return false;
    }
    // Exact Cauchy-Schwarz separating hyperplane across the active corner edge where an X side
    // plane and a Y side plane meet (`dot(N, p) <= 0` for all `p` in the frustum cell).
    let use_l = dl >= dr;
    let use_b = db >= dt;
    let dx_p = select(dr, dl, use_l);
    let dy_p = select(dt, db, use_b);
    if ((dx_p > 0.0) && (dy_p > 0.0)) {
        let sx_s = select(1.0, -1.0, use_l);
        let sy_s = select(1.0, -1.0, use_b);
        let kx = select(kx1, kx0, use_l);
        let ky = select(ky1, ky0, use_b);
        let ax = select(rect_norm2.y, rect_norm2.x, use_l);
        let ay = select(rect_norm2.w, rect_norm2.z, use_b);
        let c_xy = sx_s * sy_s * kx * ky;
        let u_w = max(ay * dx_p - c_xy * dy_p, 0.0);
        let v_w = max(ax * dy_p - c_xy * dx_p, 0.0);
        let dot_ns = u_w * dx_p + v_w * dy_p;
        let dot_nn = u_w * u_w * ax + 2.0 * u_w * v_w * c_xy + v_w * v_w * ay;
        if ((dot_nn > 0.0) && ((dot_ns * dot_ns) > (r2_plane * dot_nn))) {
            return false;
        }
    }
    return true;
}

fn sphere_hits_frustum_rect(
    rect_k: vec4<f32>,
    is_persp: bool,
    za: f32,
    zb: f32,
    s_xyzr: vec4<f32>,
) -> bool {
    if (za > zb) {
        return false;
    }
    let sd = s_xyzr.z;
    let r = s_xyzr.w;
    let r2 = r * r;
    let dz = max(max(za - sd, sd - zb), 0.0);
    let dz2 = dz * dz;
    if (dz2 >= r2) {
        return false;
    }
    let rect_norm2 = vec4<f32>(1.0) + rect_k * rect_k;
    return sphere_hits_frustum_rect_norm(
        rect_k,
        rect_norm2,
        is_persp,
        za,
        zb,
        s_xyzr.x,
        s_xyzr.y,
        sd,
        r2 - dz2,
        r2 * 1.00002,
    );
}

fn sphere_hits_rect_for_slice(
    sphere: GpuClusterSphere,
    slab: vec2<f32>,
    left_rect: vec4<f32>,
    right_rect: vec4<f32>,
    is_persp_l: bool,
    is_persp_r: bool,
    is_stereo: bool,
) -> bool {
    let lo_l = sphere.depth_span.x;
    let hi_l = sphere.depth_span.y;
    let za_raw = max(slab.x, lo_l);
    let zb_raw = min(slab.y, hi_l);
    if (za_raw > zb_raw) {
        return false;
    }
    let za_l = max(za_raw, u.clip_planes.x);
    let zb_l = min(zb_raw, u.clip_planes.y);
    if (sphere_hits_frustum_rect(left_rect, is_persp_l, za_l, zb_l, sphere.left_xyzr)) {
        return true;
    }
    if (!is_stereo) {
        return false;
    }
    let r = sphere.left_xyzr.w;
    let sr_depth = sphere.right_xyz.z;
    let base_shift = sphere.depth_span.z;
    let cant_pad = sphere.depth_span.w;
    let za_r = max(max(za_raw + base_shift - cant_pad, sr_depth - r), u.clip_planes.z);
    let zb_r = min(min(zb_raw + base_shift + cant_pad, sr_depth + r), u.clip_planes.w);
    let right_xyzr = vec4<f32>(sphere.right_xyz.xyz, r);
    return sphere_hits_frustum_rect(right_rect, is_persp_r, za_r, zb_r, right_xyzr);
}

@compute @workgroup_size(8, 4, 1)
fn cs_main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(local_invocation_index) local_idx: u32,
) {
    let tiles_x = u.grid_counts.x;
    let tiles_y = u.grid_counts.y;
    let slices = u.grid_counts.z;
    let sphere_count = min(u.grid_counts.w, 128u);

    // Layer `wid.z == slices` computes the 1D view-depth Z-bin rows (workgroup-uniform branch).
    if (wid.z >= slices) {
        let z_bins = u.flags.w;
        let z_base_y = ((slices + 7u) >> 3u) * tiles_y;
        let z_tid = (wid.y * nwg.x + wid.x) * 32u + local_idx;
        let z_stride = max(nwg.x * nwg.y * 32u, 1u);
        for (var z_bin: u32 = z_tid; z_bin < z_bins; z_bin = z_bin + z_stride) {
            var z_mask = u.everywhere;
            for (var s_i: u32 = 0u; s_i < sphere_count; s_i = s_i + 1u) {
                let bins = u.spheres[s_i].bins;
                if ((z_bin >= bins.z) && (z_bin <= bins.w)) {
                    z_mask = set_mask_bit(z_mask, bins.x);
                }
            }
            textureStore(
                out_clusters,
                vec2<u32>(z_bin & 255u, z_base_y + (z_bin >> 8u)),
                z_mask,
            );
        }
        return;
    }

    let slice = wid.z;
    if (local_idx == 0u) {
        atomicStore(&wg_count, 0u);
    }
    workgroupBarrier();

    let is_persp_l = u.flags.x != 0u;
    let is_persp_r = u.flags.y != 0u;
    let is_stereo = u.flags.z != 0u;
    let slab = u.slab_depths[slice].xy;

    let wg_tx0 = wid.x * 8u;
    let wg_tx1 = min(wg_tx0 + 8u, tiles_x);
    let wg_ty0 = wid.y * 4u;
    let wg_ty1 = min(wg_ty0 + 4u, tiles_y);

    if ((sphere_count > 0u) && (wg_tx0 < tiles_x) && (wg_ty0 < tiles_y)) {
        let wg_left_rect = tile_rect_k(wg_tx0, wg_tx1, wg_ty0, wg_ty1, u.left_inv_proj);
        let wg_left_norm2 = vec4<f32>(1.0) + wg_left_rect * wg_left_rect;
        if (!is_stereo) {
            for (var idx: u32 = local_idx; idx < sphere_count; idx = idx + 32u) {
                let slice_pack = u.spheres[idx].bins.y;
                if ((slice < (slice_pack & 0xffffu)) || (slice > (slice_pack >> 16u))) {
                    continue;
                }
                let span = u.spheres[idx].depth_span.xy;
                let za_l = max(max(slab.x, span.x), u.clip_planes.x);
                let zb_l = min(min(slab.y, span.y), u.clip_planes.y);
                if (za_l > zb_l) {
                    continue;
                }
                let s_xyzr = u.spheres[idx].left_xyzr;
                let r2 = s_xyzr.w * s_xyzr.w;
                let dz = max(max(za_l - s_xyzr.z, s_xyzr.z - zb_l), 0.0);
                let rem2_z = r2 - dz * dz;
                if (rem2_z <= 0.0) {
                    continue;
                }
                let r2_plane = r2 * 1.00002;
                if (sphere_hits_frustum_rect_norm(
                    wg_left_rect,
                    wg_left_norm2,
                    is_persp_l,
                    za_l,
                    zb_l,
                    s_xyzr.x,
                    s_xyzr.y,
                    s_xyzr.z,
                    rem2_z,
                    r2_plane,
                )) {
                    let dst = atomicAdd(&wg_count, 1u);
                    if (dst < 128u) {
                        let slot = u.spheres[idx].bins.x;
                        wg_mono_xyz_rem2[dst] = vec4<f32>(s_xyzr.xyz, rem2_z);
                        wg_mono_zab_r2p_slot[dst] = vec4<f32>(za_l, zb_l, r2_plane, bitcast<f32>(slot));
                    }
                }
            }
        } else {
            let wg_right_rect = tile_rect_k(wg_tx0, wg_tx1, wg_ty0, wg_ty1, u.right_inv_proj);
            for (var idx: u32 = local_idx; idx < sphere_count; idx = idx + 32u) {
                let sphere = u.spheres[idx];
                let slice_pack = sphere.bins.y;
                let first_slice = slice_pack & 0xffffu;
                let last_slice = slice_pack >> 16u;
                if ((slice < first_slice) || (slice > last_slice)) {
                    continue;
                }
                if (sphere_hits_rect_for_slice(
                    sphere,
                    slab,
                    wg_left_rect,
                    wg_right_rect,
                    is_persp_l,
                    is_persp_r,
                    true,
                )) {
                    let dst = atomicAdd(&wg_count, 1u);
                    if (dst < 128u) {
                        wg_spheres[dst] = idx;
                    }
                }
            }
        }
    }
    workgroupBarrier();

    let tx = wg_tx0 + lid.x;
    let ty = wg_ty0 + lid.y;
    if ((tx >= tiles_x) || (ty >= tiles_y)) {
        return;
    }

    var mask = u.everywhere;
    let count = min(atomicLoad(&wg_count), 128u);
    if (count > 0u) {
        let tile_left_rect = tile_rect_k(tx, tx + 1u, ty, ty + 1u, u.left_inv_proj);
        if (!is_stereo) {
            let tile_left_norm2 = vec4<f32>(1.0) + tile_left_rect * tile_left_rect;
            for (var k: u32 = 0u; k < count; k = k + 1u) {
                let xyz_rem = wg_mono_xyz_rem2[k];
                let zab_r2p = wg_mono_zab_r2p_slot[k];
                if (sphere_hits_frustum_rect_norm(
                    tile_left_rect,
                    tile_left_norm2,
                    is_persp_l,
                    zab_r2p.x,
                    zab_r2p.y,
                    xyz_rem.x,
                    xyz_rem.y,
                    xyz_rem.z,
                    xyz_rem.w,
                    zab_r2p.z,
                )) {
                    mask = set_mask_bit(mask, bitcast<u32>(zab_r2p.w));
                }
            }
        } else {
            let tile_right_rect = tile_rect_k(tx, tx + 1u, ty, ty + 1u, u.right_inv_proj);
            for (var k: u32 = 0u; k < count; k = k + 1u) {
                let sphere = u.spheres[wg_spheres[k]];
                if (sphere_hits_rect_for_slice(
                    sphere,
                    slab,
                    tile_left_rect,
                    tile_right_rect,
                    is_persp_l,
                    is_persp_r,
                    true,
                )) {
                    mask = set_mask_bit(mask, sphere.bins.x);
                }
            }
        }
    }

    let tex_xy = vec2<u32>((slice & 7u) * tiles_x + tx, (slice >> 3u) * tiles_y + ty);
    textureStore(out_clusters, tex_xy, mask);
}
"#;
