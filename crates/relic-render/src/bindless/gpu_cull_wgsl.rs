//! WGSL compute shaders (`64`-thread workgroups, `<= 4` storage buffers per stage) for
//! [`super::GpuDrivenBindlessCuller`]:
//! 1. [`BINDLESS_CULL_PREP_WGSL`] (`cs_bindless_reset` & `cs_bindless_prefix_indirect`): resets
//!    per-mesh counters and computes a uniform-barrier 64-wide prefix sum across all mesh slices,
//!    emitting `DrawIndexedIndirectArgs` and `count_buffer[0]`.
//! 2. [`BINDLESS_CULL_TEST_WGSL`] (`cs_bindless_cull`): tests each instance's world AABB &
//!    bounding sphere against the 6 camera frustum planes and projects its 8 world AABB corners
//!    against the conservative max-depth mip of [`crate::HiZPyramid`], selects LOD mesh slices by
//!    projected size/distance, and atomically reserves per-mesh output slots.
//! 3. [`BINDLESS_CULL_COMPACT_WGSL`] (`cs_bindless_compact`): scatters surviving
//!    [`super::BindlessDrawInstance`] records into contiguous per-mesh indirect ranges inside
//!    [`super::BindlessMeshPass`].

/// Compute shader resetting per-frame atomic counters (`cs_bindless_reset`) and computing
/// per-mesh prefix-summed instance offsets + `DrawIndexedIndirectArgs` + `count_buffer`
/// (`cs_bindless_prefix_indirect`) inside the single culling `ComputePass`.
///
/// Uses `4` storage buffers (`<= 4` WebGPU downlevel limit):
/// - `@binding(1)`: `mesh_slices` (`read`, `[index_count, first_index, base_vertex_bits, 0]`)
/// - `@binding(2)`: `mesh_state` (`read_write`, `[stats[0..8], counts[0..cap], offsets[0..cap]]`)
/// - `@binding(3)`: `indirect_args` (`read_write`, `5 × u32` `DrawIndexedIndirectArgs` records)
/// - `@binding(4)`: `draw_count_out` (`read_write`, `count_buffer[0]`)
pub(crate) const BINDLESS_CULL_PREP_WGSL: &str = r#"
struct GpuBindlessMeshSlice {
    /// `[index_count, first_index, bitcast<u32>(base_vertex), 0]`.
    info: vec4<u32>,
};

struct BindlessCullUniforms {
    frustum_planes: array<vec4<f32>, 6>,
    hiz_view: mat4x4<f32>,
    hiz_view_proj: mat4x4<f32>,
    /// `[z_near, depth_epsilon, require_inside_screen (1.0 or 0.0), 0.0]`.
    hiz_clip: vec4<f32>,
    /// `xyz` = cull camera world eye position, `w` = 0.0.
    cull_eye: vec4<f32>,
    /// `[lod1_dist, lod2_dist, lod3_dist, 0.0]`.
    lod_distances: vec4<f32>,
    /// `[src_width, src_height, hiz_enabled (0 or 1), hiz_mip_count]`.
    hiz_info: vec4<u32>,
    /// `[instance_count, mesh_count, mesh_capacity, flags (bit0=frustum, bit1=compact_draws)]`.
    counts_flags: vec4<u32>,
};

@group(0) @binding(0) var<uniform> u: BindlessCullUniforms;
@group(0) @binding(1) var<storage, read> mesh_slices: array<GpuBindlessMeshSlice>;
@group(0) @binding(2) var<storage, read_write> mesh_state: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> indirect_args: array<u32>;
@group(0) @binding(4) var<storage, read_write> draw_count_out: array<u32>;

var<workgroup> wg_scan_inst: array<u32, 64>;
var<workgroup> wg_scan_draw: array<u32, 64>;
var<workgroup> wg_running_inst: u32;
var<workgroup> wg_running_draw: u32;

@compute @workgroup_size(64, 1, 1)
fn cs_bindless_reset(@builtin(local_invocation_index) lidx: u32) {
    let mesh_cap = u.counts_flags.z;
    let total_state_words = 8u + mesh_cap * 2u;
    var idx = lidx;
    while idx < total_state_words {
        atomicStore(&mesh_state[idx], 0u);
        idx = idx + 64u;
    }
    if lidx == 0u {
        draw_count_out[0] = 0u;
    }
}

@compute @workgroup_size(64, 1, 1)
fn cs_bindless_prefix_indirect(@builtin(local_invocation_index) lidx: u32) {
    if lidx == 0u {
        wg_running_inst = 0u;
        wg_running_draw = 0u;
    }
    workgroupBarrier();

    let mesh_count = u.counts_flags.y;
    let mesh_cap = u.counts_flags.z;
    let compact_draws = (u.counts_flags.w & 2u) != 0u;

    var base = 0u;
    while base < mesh_count {
        let m = base + lidx;
        var cnt = 0u;
        if m < mesh_count {
            cnt = atomicLoad(&mesh_state[8u + m]);
        }
        let has_draw = select(0u, 1u, cnt > 0u);
        wg_scan_inst[lidx] = cnt;
        wg_scan_draw[lidx] = has_draw;
        workgroupBarrier();

        for (var step: u32 = 0u; step < 6u; step = step + 1u) {
            let off = 1u << step;
            var add_inst = 0u;
            var add_draw = 0u;
            if lidx >= off {
                add_inst = wg_scan_inst[lidx - off];
                add_draw = wg_scan_draw[lidx - off];
            }
            workgroupBarrier();
            wg_scan_inst[lidx] = wg_scan_inst[lidx] + add_inst;
            wg_scan_draw[lidx] = wg_scan_draw[lidx] + add_draw;
            workgroupBarrier();
        }

        let excl_inst = wg_running_inst + wg_scan_inst[lidx] - cnt;
        let excl_draw = wg_running_draw + wg_scan_draw[lidx] - has_draw;

        if m < mesh_count {
            atomicStore(&mesh_state[8u + mesh_cap + m], excl_inst);
            let slice = mesh_slices[m].info;
            if compact_draws {
                if cnt > 0u {
                    let arg_base = excl_draw * 5u;
                    indirect_args[arg_base + 0u] = slice.x;
                    indirect_args[arg_base + 1u] = cnt;
                    indirect_args[arg_base + 2u] = slice.y;
                    indirect_args[arg_base + 3u] = slice.z;
                    indirect_args[arg_base + 4u] = excl_inst;
                }
            } else {
                let arg_base = m * 5u;
                indirect_args[arg_base + 0u] = slice.x;
                indirect_args[arg_base + 1u] = cnt;
                indirect_args[arg_base + 2u] = slice.y;
                indirect_args[arg_base + 3u] = slice.z;
                indirect_args[arg_base + 4u] = excl_inst;
            }
        }
        workgroupBarrier();

        if lidx == 63u {
            wg_running_inst = wg_running_inst + wg_scan_inst[63u];
            wg_running_draw = wg_running_draw + wg_scan_draw[63u];
        }
        workgroupBarrier();
        base = base + 64u;
    }

    if lidx == 0u {
        let active_subdraws = wg_running_draw;
        let mdi_calls = select(0u, 1u, wg_running_inst > 0u && mesh_count > 0u);
        atomicStore(&mesh_state[3u], active_subdraws);
        atomicStore(&mesh_state[4u], mdi_calls);
        draw_count_out[0] = select(mesh_count, active_subdraws, compact_draws);
    }
}
"#;

/// Compute shader (`64`-thread workgroup) testing each instance's [`super::GpuCullBounds`] against
/// the 6 camera frustum planes and conservative [`crate::HiZPyramid`] max-depth mip, selecting LOD
/// mesh slice `0..=3`, reserving per-mesh slot rank, and aggregating telemetry counters.
///
/// Uses `3` storage buffers (`<= 4` WebGPU downlevel limit) + `1` `texture_2d_array<f32>`:
/// - `@binding(1)`: `cull_bounds` (`read`)
/// - `@binding(2)`: `mesh_state` (`read_write`)
/// - `@binding(3)`: `vis_records` (`read_write`, `[mesh_id, rank_in_mesh, src_inst, tex_slot]`)
/// - `@binding(4)`: `hiz_tex` (`texture_2d_array<f32>`)
pub(crate) const BINDLESS_CULL_TEST_WGSL: &str = r#"
struct GpuCullBounds {
    /// `xyz` = world AABB min, `w` = bounding-sphere radius (`< 0` = disabled).
    aabb_min: vec4<f32>,
    /// `xyz` = world AABB max, `w` = projected-size / LOD distance scale (`1.0` = default).
    aabb_max: vec4<f32>,
    /// `BindlessMeshId` indices for LOD tiers `0..=3`.
    lod_mesh_ids: vec4<u32>,
    /// `[texture_slot, lod_count (1..=4), instance_index, flags (bit0 = active)]`.
    slot_meta: vec4<u32>,
};

struct BindlessCullUniforms {
    frustum_planes: array<vec4<f32>, 6>,
    hiz_view: mat4x4<f32>,
    hiz_view_proj: mat4x4<f32>,
    /// `[z_near, depth_epsilon, require_inside_screen (1.0 or 0.0), 0.0]`.
    hiz_clip: vec4<f32>,
    /// `xyz` = cull camera world eye position, `w` = 0.0.
    cull_eye: vec4<f32>,
    /// `[lod1_dist, lod2_dist, lod3_dist, 0.0]`.
    lod_distances: vec4<f32>,
    /// `[src_width, src_height, hiz_enabled (0 or 1), hiz_mip_count]`.
    hiz_info: vec4<u32>,
    /// `[instance_count, mesh_count, mesh_capacity, flags (bit0=frustum, bit1=compact_draws)]`.
    counts_flags: vec4<u32>,
};

@group(0) @binding(0) var<uniform> u: BindlessCullUniforms;
@group(0) @binding(1) var<storage, read> cull_bounds: array<GpuCullBounds>;
@group(0) @binding(2) var<storage, read_write> mesh_state: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> vis_records: array<vec4<u32>>;
@group(0) @binding(4) var hiz_tex: texture_2d_array<f32>;

var<workgroup> wg_visible: atomic<u32>;
var<workgroup> wg_frustum_culled: atomic<u32>;
var<workgroup> wg_hiz_culled: atomic<u32>;

fn bounds_in_frustum(bmin: vec3<f32>, bmax: vec3<f32>, sphere_r: f32) -> bool {
    let center = (bmin + bmax) * 0.5;
    let half = max((bmax - bmin) * 0.5, vec3<f32>(0.0));
    let neg_r = -max(sphere_r, 0.0);
    for (var i: u32 = 0u; i < 6u; i = i + 1u) {
        let p = u.frustum_planes[i];
        let dist = dot(p.xyz, center) + p.w;
        if !(dist >= neg_r) {
            return false;
        }
        let aabb_r = dot(half, abs(p.xyz));
        if !(dist >= -aabb_r) {
            return false;
        }
    }
    return true;
}

fn aabb_visible_in_hiz(bmin: vec3<f32>, bmax: vec3<f32>) -> bool {
    if u.hiz_info.z == 0u || u.hiz_info.w == 0u {
        return true;
    }
    let z_near = u.hiz_clip.x;
    var ndc_min = vec2<f32>(1e30, 1e30);
    var ndc_max = vec2<f32>(-1e30, -1e30);
    var z_min = 1.0;

    for (var c: u32 = 0u; c < 8u; c = c + 1u) {
        let corner = vec3<f32>(
            select(bmin.x, bmax.x, (c & 1u) != 0u),
            select(bmin.y, bmax.y, (c & 2u) != 0u),
            select(bmin.z, bmax.z, (c & 4u) != 0u),
        );
        let cv = (u.hiz_view * vec4<f32>(corner, 1.0)).xyz;
        if -cv.z <= z_near {
            return true;
        }
        let clip = u.hiz_view_proj * vec4<f32>(corner, 1.0);
        if clip.w <= 1e-6 {
            return true;
        }
        let ndc = clip.xyz / clip.w;
        ndc_min = min(ndc_min, ndc.xy);
        ndc_max = max(ndc_max, ndc.xy);
        z_min = min(z_min, ndc.z);
    }

    if z_min <= 0.0 {
        return true;
    }
    let z_test = max(z_min - u.hiz_clip.y, 0.0);

    let u_min_raw = 0.5 * ndc_min.x + 0.5;
    let u_max_raw = 0.5 * ndc_max.x + 0.5;
    let v_min_raw = 0.5 - 0.5 * ndc_max.y;
    let v_max_raw = 0.5 - 0.5 * ndc_min.y;

    if u.hiz_clip.z > 0.5 {
        // Frozen camera or frustum-cull disabled: keep off-screen instances visible so Hi-Z never
        // acts as an unintended frustum culler outside the pyramid's [0, 1]^2 coverage.
        if u_min_raw < 0.0 || u_max_raw > 1.0 || v_min_raw < 0.0 || v_max_raw > 1.0 {
            return true;
        }
    } else if u_max_raw < 0.0 || u_min_raw > 1.0 || v_max_raw < 0.0 || v_min_raw > 1.0 {
        return false;
    }

    let src_w = u.hiz_info.x;
    let src_h = u.hiz_info.y;
    let fw = f32(src_w);
    let fh = f32(src_h);
    let max_px_x = f32(src_w - 1u);
    let max_px_y = f32(src_h - 1u);

    let px_min = u32(clamp(floor(clamp(u_min_raw, 0.0, 1.0) * fw - 0.5), 0.0, max_px_x));
    let px_max = u32(clamp(ceil(clamp(u_max_raw, 0.0, 1.0) * fw + 0.5), 0.0, max_px_x));
    let py_min = u32(clamp(floor(clamp(v_min_raw, 0.0, 1.0) * fh - 0.5), 0.0, max_px_y));
    let py_max = u32(clamp(ceil(clamp(v_max_raw, 0.0, 1.0) * fh + 0.5), 0.0, max_px_y));

    let span = max(px_max - px_min, py_max - py_min);
    let mip_cap = u.hiz_info.w - 1u;
    var mip = min(select(0u, 31u - countLeadingZeros(span), span > 1u), mip_cap);
    if mip > 0u {
        let finer = mip - 1u;
        let shift_f = finer + 1u;
        if ((px_max >> shift_f) - (px_min >> shift_f) <= 1u)
            && ((py_max >> shift_f) - (py_min >> shift_f) <= 1u) {
            mip = finer;
        }
    }

    let shift = mip + 1u;
    let mip_dims = vec2<u32>(textureDimensions(hiz_tex, i32(mip)));
    let tx0 = min(px_min >> shift, mip_dims.x - 1u);
    let tx1 = min(px_max >> shift, mip_dims.x - 1u);
    let ty0 = min(py_min >> shift, mip_dims.y - 1u);
    let ty1 = min(py_max >> shift, mip_dims.y - 1u);

    let d00 = textureLoad(hiz_tex, vec2<i32>(i32(tx0), i32(ty0)), 0, i32(mip)).r;
    let d10 = textureLoad(hiz_tex, vec2<i32>(i32(tx1), i32(ty0)), 0, i32(mip)).r;
    let d01 = textureLoad(hiz_tex, vec2<i32>(i32(tx0), i32(ty1)), 0, i32(mip)).r;
    let d11 = textureLoad(hiz_tex, vec2<i32>(i32(tx1), i32(ty1)), 0, i32(mip)).r;
    let max_hiz = max(max(d00, d10), max(d01, d11));

    return !(z_test > max_hiz);
}

fn select_lod_mesh(b: GpuCullBounds, center: vec3<f32>) -> u32 {
    let lod_count = clamp(b.slot_meta.y, 1u, 4u);
    let lod_scale = max(b.aabb_max.w, 1e-4);
    let effective_dist = distance(center, u.cull_eye.xyz) / lod_scale;

    var tier = 0u;
    if effective_dist >= u.lod_distances.x {
        tier = 1u;
    }
    if effective_dist >= u.lod_distances.y {
        tier = 2u;
    }
    if effective_dist >= u.lod_distances.z {
        tier = 3u;
    }
    tier = min(tier, lod_count - 1u);

    if tier == 0u {
        return b.lod_mesh_ids.x;
    }
    if tier == 1u {
        return b.lod_mesh_ids.y;
    }
    if tier == 2u {
        return b.lod_mesh_ids.z;
    }
    return b.lod_mesh_ids.w;
}

@compute @workgroup_size(64, 1, 1)
fn cs_bindless_cull(
    @builtin(local_invocation_index) lidx: u32,
    @builtin(global_invocation_id) gid: vec3<u32>,
) {
    if lidx == 0u {
        atomicStore(&wg_visible, 0u);
        atomicStore(&wg_frustum_culled, 0u);
        atomicStore(&wg_hiz_culled, 0u);
    }
    workgroupBarrier();

    let instance_count = u.counts_flags.x;
    let mesh_count = u.counts_flags.y;
    let frustum_enabled = (u.counts_flags.w & 1u) != 0u;
    let idx = gid.x;

    if idx < instance_count {
        let b = cull_bounds[idx];
        let is_active = (b.slot_meta.w & 1u) != 0u && b.aabb_min.w >= 0.0 && mesh_count > 0u;
        if !is_active {
            vis_records[idx] = vec4<u32>(0xffffffffu, 0u, 0u, 0u);
        } else {
            let bmin = b.aabb_min.xyz;
            let bmax = b.aabb_max.xyz;
            let skip_frustum = (b.slot_meta.w & 2u) != 0u;
            let in_frustum = !frustum_enabled || skip_frustum || bounds_in_frustum(bmin, bmax, b.aabb_min.w);
            if !in_frustum {
                vis_records[idx] = vec4<u32>(0xffffffffu, 0u, 0u, 0u);
                atomicAdd(&wg_frustum_culled, 1u);
            } else if !aabb_visible_in_hiz(bmin, bmax) {
                vis_records[idx] = vec4<u32>(0xffffffffu, 0u, 0u, 0u);
                atomicAdd(&wg_hiz_culled, 1u);
            } else {
                let center = (bmin + bmax) * 0.5;
                let mesh_id = min(select_lod_mesh(b, center), mesh_count - 1u);
                let rank = atomicAdd(&mesh_state[8u + mesh_id], 1u);
                vis_records[idx] = vec4<u32>(mesh_id, rank, b.slot_meta.z, b.slot_meta.x);
                atomicAdd(&wg_visible, 1u);
            }
        }
    }
    workgroupBarrier();

    if lidx == 0u {
        let v = atomicLoad(&wg_visible);
        let fc = atomicLoad(&wg_frustum_culled);
        let hc = atomicLoad(&wg_hiz_culled);
        if v > 0u {
            atomicAdd(&mesh_state[0u], v);
        }
        if fc > 0u {
            atomicAdd(&mesh_state[1u], fc);
        }
        if hc > 0u {
            atomicAdd(&mesh_state[2u], hc);
        }
    }
}
"#;

/// Compute shader (`64`-thread workgroup) scattering surviving [`super::BindlessDrawInstance`]
/// records into their prefix-summed per-mesh ranges inside [`super::BindlessMeshPass`]'s instance
/// vertex buffer.
///
/// Uses `4` storage buffers (`<= 4` WebGPU downlevel limit):
/// - `@binding(1)`: `src_instances` (`read`)
/// - `@binding(2)`: `mesh_state` (`read`)
/// - `@binding(3)`: `vis_records` (`read`)
/// - `@binding(4)`: `out_instances` (`read_write`)
pub(crate) const BINDLESS_CULL_COMPACT_WGSL: &str = r#"
struct GpuBindlessInstance {
    model_col0: vec4<f32>,
    model_col1: vec4<f32>,
    model_col2: vec4<f32>,
    model_col3: vec4<f32>,
    color: vec4<f32>,
    uv_scale_offset: vec4<f32>,
    slot_meta: vec4<u32>,
};

struct BindlessCullUniforms {
    frustum_planes: array<vec4<f32>, 6>,
    hiz_view: mat4x4<f32>,
    hiz_view_proj: mat4x4<f32>,
    hiz_clip: vec4<f32>,
    cull_eye: vec4<f32>,
    lod_distances: vec4<f32>,
    hiz_info: vec4<u32>,
    counts_flags: vec4<u32>,
};

@group(0) @binding(0) var<uniform> u: BindlessCullUniforms;
@group(0) @binding(1) var<storage, read> src_instances: array<GpuBindlessInstance>;
@group(0) @binding(2) var<storage, read> mesh_state: array<u32>;
@group(0) @binding(3) var<storage, read> vis_records: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read_write> out_instances: array<GpuBindlessInstance>;

@compute @workgroup_size(64, 1, 1)
fn cs_bindless_compact(@builtin(global_invocation_id) gid: vec3<u32>) {
    let instance_count = u.counts_flags.x;
    let mesh_cap = u.counts_flags.z;
    let idx = gid.x;
    if idx >= instance_count {
        return;
    }
    let rec = vis_records[idx];
    let mesh_id = rec.x;
    if mesh_id == 0xffffffffu {
        return;
    }
    let rank = rec.y;
    let src_idx = rec.z;
    let tex_slot = rec.w;
    let base_offset = mesh_state[8u + mesh_cap + mesh_id];
    let dst_idx = base_offset + rank;
    if dst_idx >= instance_count {
        return;
    }
    var inst = src_instances[src_idx];
    inst.slot_meta.x = tex_slot;
    out_instances[dst_idx] = inst;
}
"#;

#[cfg(test)]
pub(crate) fn cross_backend_gpu_cull_wgsl_sources() -> [(&'static str, &'static str); 3] {
    [
        ("bindless/gpu_cull_prep", BINDLESS_CULL_PREP_WGSL),
        ("bindless/gpu_cull_test", BINDLESS_CULL_TEST_WGSL),
        ("bindless/gpu_cull_compact", BINDLESS_CULL_COMPACT_WGSL),
    ]
}
