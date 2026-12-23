//! WGSL compute shaders (`--features compute`, `wgpu::Features::empty()`, `<= 4` storage buffers)
//! for GPU-driven two-phase [`super::hiz::HiZPyramid`] occlusion culling of:
//! 1. **Whole opaque `MeshDraw`s** (`CULL_WHOLE_DRAWS_WGSL`): exact 8-corner world-space AABB
//!    projection writing `instance_count = 0 | N` into `DrawIndexedIndirectArgs` (`first_instance = 0`),
//!    with two-phase `prev_hiz` -> Early draw -> refresh `HiZ` -> Phase 2 disocclusion re-test.
//! 2. **Large auto-instanced opaque `MeshDraw`s** (`CULL_DIRECT_INSTANCES_WGSL`): per-instance
//!    bounding-sphere derivation directly from uploaded `InstanceData` records + two-phase Hi-Z
//!    compaction and telescoping `dispatch_workgroups_indirect` counts.

/// Compute shader testing `0..draw_count` whole opaque `MeshDraw` world-space AABBs against
/// `HiZPyramid` via exact 8-corner projective convex-hull projection and writing
/// `DrawIndexedIndirectArgs.instance_count = 0 | N` (`first_instance = 0`).
///
/// Uses `3` storage buffers (`<= 4` WebGPU downlevel limit):
/// - `@binding(1)`: `draw_records` (`read`)
/// - `@binding(2)`: `draw_indirect_args` (`read_write`, `16 × u32 = 64` B per draw)
/// - `@binding(3)`: `draw_stats` (`read_write`, `8 × atomic<u32>` workgroup-aggregated telemetry)
pub(super) const CULL_WHOLE_DRAWS_WGSL: &str = r#"
struct GpuWholeDrawRecord {
    /// `xyz` = world AABB min, `w` = `bitcast<f32>(index_count)`.
    aabb_min_index: vec4<f32>,
    /// `xyz` = world AABB max, `w` = `bitcast<f32>(instance_count)`.
    aabb_max_instances: vec4<f32>,
};

struct WholeDrawEyeUniforms {
    frustum_planes: array<vec4<f32>, 6>,
    hiz_view: mat4x4<f32>,
    hiz_view_proj: mat4x4<f32>,
    /// `[near, depth_epsilon, require_inside_screen (1.0 for prev_hiz, 0.0 for cur_hiz), 0.0]`.
    hiz_clip: vec4<f32>,
};

struct WholeDrawCullUniforms {
    eyes: array<WholeDrawEyeUniforms, 2>,
    /// `[src_width, src_height, hiz_enabled (0 or 1), hiz_mip_count]`.
    hiz_info: vec4<u32>,
    /// `[draw_count, mode (1 = SinglePhase, 2 = TwoPhaseEarly, 3 = TwoPhaseLate), first_draw_slot, eye_count (1 or 2)]`.
    counts: vec4<u32>,
};

@group(0) @binding(0) var<uniform> u: WholeDrawCullUniforms;
@group(0) @binding(1) var<storage, read> draw_records: array<GpuWholeDrawRecord>;
@group(0) @binding(2) var<storage, read_write> draw_indirect_args: array<u32>;
@group(0) @binding(3) var<storage, read_write> draw_stats: array<atomic<u32>, 8>;
@group(0) @binding(4) var hiz_tex: texture_2d_array<f32>;

var<workgroup> wg_early_draws: atomic<u32>;
var<workgroup> wg_cand_draws: atomic<u32>;
var<workgroup> wg_late_draws: atomic<u32>;
var<workgroup> wg_culled_draws: atomic<u32>;
var<workgroup> wg_early_insts: atomic<u32>;
var<workgroup> wg_late_insts: atomic<u32>;
var<workgroup> wg_culled_insts: atomic<u32>;

fn aabb_in_frustum_eye(bmin: vec3<f32>, bmax: vec3<f32>, eye_idx: u32) -> bool {
    let center = (bmin + bmax) * 0.5;
    let half = abs(bmax - bmin) * 0.5;
    for (var i: u32 = 0u; i < 6u; i = i + 1u) {
        let p = u.eyes[eye_idx].frustum_planes[i];
        let r = dot(half, abs(p.xyz));
        let dist = dot(p.xyz, center) + p.w;
        if !(dist >= -r) {
            return false;
        }
    }
    return true;
}

// Conservative 8-corner world-AABB test against `hiz_tex` layer `eye_idx`:
// returns `false` ONLY when all 8 corners lie strictly in front of `z_near`, project onto valid
// `hiz_tex` screen coverage, and every pixel & MSAA sample in the projected 2D screen box has
// max-Z strictly closer than `min_corner_ndc_z - depth_epsilon`.
fn aabb_visible_in_hiz_eye(bmin: vec3<f32>, bmax: vec3<f32>, eye_idx: u32) -> bool {
    if u.hiz_info.z == 0u || u.hiz_info.w == 0u {
        return true;
    }
    let eye = u.eyes[eye_idx];
    let z_near = eye.hiz_clip.x;
    var ndc_min = vec2<f32>(1e30, 1e30);
    var ndc_max = vec2<f32>(-1e30, -1e30);
    var z_min = 1.0;

    for (var c: u32 = 0u; c < 8u; c = c + 1u) {
        let corner = vec3<f32>(
            select(bmin.x, bmax.x, (c & 1u) != 0u),
            select(bmin.y, bmax.y, (c & 2u) != 0u),
            select(bmin.z, bmax.z, (c & 4u) != 0u),
        );
        let cv = (eye.hiz_view * vec4<f32>(corner, 1.0)).xyz;
        if -cv.z <= z_near {
            // Straddles or touches camera near plane: conservatively visible.
            return true;
        }
        let clip = eye.hiz_view_proj * vec4<f32>(corner, 1.0);
        if clip.w <= 1e-6 {
            return true;
        }
        let inv_w = 1.0 / clip.w;
        let ndc = clip.xyz * inv_w;
        ndc_min = min(ndc_min, ndc.xy);
        ndc_max = max(ndc_max, ndc.xy);
        z_min = min(z_min, ndc.z);
    }

    if z_min <= 0.0 {
        return true;
    }
    let z_test = max(z_min - eye.hiz_clip.y, 0.0);

    let u_min_raw = 0.5 * ndc_min.x + 0.5;
    let u_max_raw = 0.5 * ndc_max.x + 0.5;
    let v_min_raw = 0.5 - 0.5 * ndc_max.y;
    let v_max_raw = 0.5 - 0.5 * ndc_min.y;

    if eye.hiz_clip.z > 0.5 {
        // Prior-frame Hi-Z: keep visible in Phase 1 if any corner extends outside prior screen.
        if u_min_raw < 0.0 || u_max_raw > 1.0 || v_min_raw < 0.0 || v_max_raw > 1.0 {
            return true;
        }
    } else {
        // Current-frame Hi-Z: completely off-screen AABB covers zero pixels.
        if u_max_raw < 0.0 || u_min_raw > 1.0 || v_max_raw < 0.0 || v_min_raw > 1.0 {
            return false;
        }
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
    let layer = i32(eye_idx);

    let d00 = textureLoad(hiz_tex, vec2<i32>(i32(tx0), i32(ty0)), layer, i32(mip)).r;
    let d10 = textureLoad(hiz_tex, vec2<i32>(i32(tx1), i32(ty0)), layer, i32(mip)).r;
    let d01 = textureLoad(hiz_tex, vec2<i32>(i32(tx0), i32(ty1)), layer, i32(mip)).r;
    let d11 = textureLoad(hiz_tex, vec2<i32>(i32(tx1), i32(ty1)), layer, i32(mip)).r;
    let max_hiz = max(max(d00, d10), max(d01, d11));

    return !(z_test > max_hiz);
}

@compute @workgroup_size(64, 1, 1)
fn cs_cull_whole_draws(
    @builtin(local_invocation_index) lidx: u32,
    @builtin(global_invocation_id) gid: vec3<u32>,
) {
    if lidx == 0u {
        atomicStore(&wg_early_draws, 0u);
        atomicStore(&wg_cand_draws, 0u);
        atomicStore(&wg_late_draws, 0u);
        atomicStore(&wg_culled_draws, 0u);
        atomicStore(&wg_early_insts, 0u);
        atomicStore(&wg_late_insts, 0u);
        atomicStore(&wg_culled_insts, 0u);
    }
    workgroupBarrier();

    let count = u.counts.x;
    let mode = u.counts.y;
    let first_slot = u.counts.z;
    let stereo = u.counts.w > 1u;

    if gid.x < count {
        let slot = first_slot + gid.x;
        let rec = draw_records[slot];
        let bmin = rec.aabb_min_index.xyz;
        let bmax = rec.aabb_max_instances.xyz;
        let index_count = bitcast<u32>(rec.aabb_min_index.w);
        let inst_count = bitcast<u32>(rec.aabb_max_instances.w);
        let base = slot * 16u;

        if mode == 3u {
            // Phase 2 (Late Disocclusion): test only Phase-1 occluded draws against `cur_hiz`
            // across BOTH stereo eyes (visible if visible in EITHER eye).
            if draw_indirect_args[base + 5u] != 0u {
                var vis = aabb_in_frustum_eye(bmin, bmax, 0u)
                    && aabb_visible_in_hiz_eye(bmin, bmax, 0u);
                if !vis && stereo {
                    vis = aabb_in_frustum_eye(bmin, bmax, 1u)
                        && aabb_visible_in_hiz_eye(bmin, bmax, 1u);
                }
                if vis {
                    draw_indirect_args[base + 9u] = inst_count;
                    atomicAdd(&wg_late_draws, 1u);
                    atomicAdd(&wg_late_insts, inst_count);
                } else {
                    atomicAdd(&wg_culled_draws, 1u);
                    atomicAdd(&wg_culled_insts, inst_count);
                }
            }
        } else {
            let in_f0 = aabb_in_frustum_eye(bmin, bmax, 0u);
            let in_f1 = stereo && aabb_in_frustum_eye(bmin, bmax, 1u);
            let in_any_frustum = in_f0 || in_f1;
            var visible = in_f0 && aabb_visible_in_hiz_eye(bmin, bmax, 0u);
            if !visible && in_f1 {
                visible = aabb_visible_in_hiz_eye(bmin, bmax, 1u);
            }
            let early_n = select(0u, inst_count, visible);
            let cand_flag = select(0u, 1u, in_any_frustum && !visible && mode == 2u);

            // Write Early DrawIndexedIndirectArgs (`[0..5]`), Phase-2 flag (`[5]`),
            // and Late DrawIndexedIndirectArgs (`[8..13]`) directly with zero `clear_buffer`!
            draw_indirect_args[base + 0u] = index_count;
            draw_indirect_args[base + 1u] = early_n;
            draw_indirect_args[base + 2u] = 0u;
            draw_indirect_args[base + 3u] = 0u;
            draw_indirect_args[base + 4u] = 0u;
            draw_indirect_args[base + 5u] = cand_flag;
            draw_indirect_args[base + 8u] = index_count;
            draw_indirect_args[base + 9u] = 0u;
            draw_indirect_args[base + 10u] = 0u;
            draw_indirect_args[base + 11u] = 0u;
            draw_indirect_args[base + 12u] = 0u;

            if visible {
                atomicAdd(&wg_early_draws, 1u);
                atomicAdd(&wg_early_insts, inst_count);
            } else if cand_flag != 0u {
                atomicAdd(&wg_cand_draws, 1u);
            } else {
                atomicAdd(&wg_culled_draws, 1u);
                atomicAdd(&wg_culled_insts, inst_count);
            }
        }
    }
    workgroupBarrier();

    if lidx == 0u {
        let ed = atomicLoad(&wg_early_draws);
        let cd = atomicLoad(&wg_cand_draws);
        let ld = atomicLoad(&wg_late_draws);
        let xd = atomicLoad(&wg_culled_draws);
        let ei = atomicLoad(&wg_early_insts);
        let li = atomicLoad(&wg_late_insts);
        let xi = atomicLoad(&wg_culled_insts);
        if ed > 0u { atomicAdd(&draw_stats[0], ed); }
        if cd > 0u { atomicAdd(&draw_stats[1], cd); }
        if ld > 0u { atomicAdd(&draw_stats[2], ld); }
        if xd > 0u { atomicAdd(&draw_stats[3], xd); }
        if ei > 0u { atomicAdd(&draw_stats[4], ei); }
        if li > 0u { atomicAdd(&draw_stats[5], li); }
        if xi > 0u { atomicAdd(&draw_stats[6], xi); }
    }
}
"#;

/// Compute shader reading `InstanceData` directly from a `GeoBatch`'s uploaded instance buffer
/// (`[first_slot .. first_slot + instance_count]`), deriving exact tight world-space bounding
/// spheres `(pos + quat_rotate(rot, local_center * scale), length(local_half * abs(scale)))`,
/// performing two-phase `HiZPyramid` occlusion culling (monocular or conservative dual-eye stereo),
/// and emitting compacted source slot indices + telescoping `DispatchIndirectArgs` workgroup counts
/// for `cs_compact`.
pub(super) const CULL_DIRECT_INSTANCES_WGSL: &str = r#"
struct GpuInstanceData {
    pos_emissive: vec4<f32>,
    scale_fog: vec4<f32>,
    rotation: vec4<f32>,
    color_metallic: vec4<f32>,
    material_params: vec4<f32>,
    uv_transform: vec4<f32>,
    shadow_flags: vec4<f32>,
    physical_params: vec4<f32>,
    sheen_params: vec4<f32>,
    volume_iridescence: vec4<f32>,
    aniso_film: vec4<f32>,
    lightmap_transform: vec4<f32>,
};

struct CullEyeUniforms {
    frustum_planes: array<vec4<f32>, 6>,
    hiz_view: mat4x4<f32>,
    hiz_proj: vec4<f32>,
    hiz_proj_ext: vec4<f32>,
    hiz_clip: vec4<f32>,
};

struct DirectBatchCullUniforms {
    eyes: array<CullEyeUniforms, 2>,
    local_center: vec4<f32>,
    local_half: vec4<f32>,
    hiz_info: vec4<u32>,
    /// `[first_slot, instance_count, capacity, mode (1 = SinglePhase, 2 = TwoPhaseEarly, 3 = TwoPhaseLate)]`.
    counts: vec4<u32>,
    /// `[eye_count (1 or 2), 0, 0, 0]`.
    eye_info: vec4<u32>,
};

@group(0) @binding(0) var<uniform> u: DirectBatchCullUniforms;
@group(0) @binding(1) var<storage, read> src_instances: array<GpuInstanceData>;
@group(0) @binding(2) var<storage, read_write> vis_and_flags: array<u32>;
@group(0) @binding(3) var<storage, read_write> indirect_args: array<atomic<u32>, 32>;
@group(0) @binding(4) var hiz_tex: texture_2d_array<f32>;

var<workgroup> wg_surviving: atomic<u32>;
var<workgroup> wg_base_offset: u32;
var<workgroup> wg_candidates: atomic<u32>;
var<workgroup> wg_cand_base: u32;

fn quat_rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

fn is_finite_f32(x: f32) -> bool {
    return (bitcast<u32>(x) & 0x7f800000u) != 0x7f800000u;
}

fn instance_world_sphere(inst: GpuInstanceData) -> vec4<f32> {
    let pos = inst.pos_emissive.xyz;
    let scale = inst.scale_fog.xyz;
    let abs_s = abs(scale);
    let max_s = max(max(abs_s.x, abs_s.y), abs_s.z);
    if !(is_finite_f32(pos.x) && is_finite_f32(pos.y) && is_finite_f32(pos.z)
        && is_finite_f32(max_s) && max_s > 0.0) {
        return vec4<f32>(0.0, 0.0, 0.0, -1.0);
    }
    let center = pos + quat_rotate(inst.rotation, u.local_center.xyz * scale);
    let radius = length(u.local_half.xyz * abs_s);
    return vec4<f32>(center, radius);
}

fn sphere_in_frustum_eye(center: vec3<f32>, radius: f32, eye_idx: u32) -> bool {
    let neg_r = -max(radius, 0.0);
    for (var i: u32 = 0u; i < 6u; i = i + 1u) {
        let p = u.eyes[eye_idx].frustum_planes[i];
        let dist = dot(p.xyz, center) + p.w;
        if !(dist >= neg_r) {
            return false;
        }
    }
    return true;
}

fn sphere_visible_in_hiz_eye(world_center: vec3<f32>, radius: f32, eye_idx: u32) -> bool {
    if u.hiz_info.z == 0u || u.hiz_info.w == 0u {
        return true;
    }
    let eye = u.eyes[eye_idx];
    let r = max(radius, 0.0);
    let cv = (eye.hiz_view * vec4<f32>(world_center, 1.0)).xyz;
    let d = -cv.z;
    let z_near = eye.hiz_clip.x;
    let d_near = d - r;
    if d_near <= z_near {
        return true;
    }

    let p00 = eye.hiz_proj.x;
    let p11 = eye.hiz_proj.y;
    let p22 = eye.hiz_proj.z;
    let p32 = eye.hiz_proj.w;
    let p23 = eye.hiz_proj_ext.x;
    let p33 = eye.hiz_proj_ext.y;
    let off_x = eye.hiz_proj_ext.z;
    let off_y = eye.hiz_proj_ext.w;

    let z_clip = p22 * (-d_near) + p32;
    let w_clip = p23 * (-d_near) + p33;
    if w_clip <= 1e-6 {
        return true;
    }
    let z_min = z_clip / w_clip;
    if z_min <= 0.0 {
        return true;
    }
    let z_test = max(z_min - eye.hiz_clip.y, 0.0);

    var ndc_min_x: f32;
    var ndc_max_x: f32;
    var ndc_min_y: f32;
    var ndc_max_y: f32;

    if eye.hiz_clip.z > 0.5 {
        let x0 = p00 * (cv.x - r) + off_x;
        let x1 = p00 * (cv.x + r) + off_x;
        let y0 = p11 * (cv.y - r) + off_y;
        let y1 = p11 * (cv.y + r) + off_y;
        ndc_min_x = min(x0, x1);
        ndc_max_x = max(x0, x1);
        ndc_min_y = min(y0, y1);
        ndc_max_y = max(y0, y1);
    } else {
        let denom = d * d - r * r;
        if denom <= 1e-8 {
            return true;
        }
        let inv_denom = 1.0 / denom;
        let ax = sqrt(max(cv.x * cv.x + denom, 0.0));
        let ay = sqrt(max(cv.y * cv.y + denom, 0.0));
        let mx0 = (cv.x * d - r * ax) * inv_denom;
        let mx1 = (cv.x * d + r * ax) * inv_denom;
        let my0 = (cv.y * d - r * ay) * inv_denom;
        let my1 = (cv.y * d + r * ay) * inv_denom;
        ndc_min_x = min(p00 * mx0, p00 * mx1) + off_x;
        ndc_max_x = max(p00 * mx0, p00 * mx1) + off_x;
        ndc_min_y = min(p11 * my0, p11 * my1) + off_y;
        ndc_max_y = max(p11 * my0, p11 * my1) + off_y;
    }

    let u_min_raw = 0.5 * ndc_min_x + 0.5;
    let u_max_raw = 0.5 * ndc_max_x + 0.5;
    let v_min_raw = 0.5 - 0.5 * ndc_max_y;
    let v_max_raw = 0.5 - 0.5 * ndc_min_y;

    if eye.hiz_clip.w > 0.5 {
        if u_min_raw < 0.0 || u_max_raw > 1.0 || v_min_raw < 0.0 || v_max_raw > 1.0 {
            return true;
        }
    } else {
        if u_max_raw < 0.0 || u_min_raw > 1.0 || v_max_raw < 0.0 || v_min_raw > 1.0 {
            return false;
        }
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
    let layer = i32(eye_idx);

    let d00 = textureLoad(hiz_tex, vec2<i32>(i32(tx0), i32(ty0)), layer, i32(mip)).r;
    let d10 = textureLoad(hiz_tex, vec2<i32>(i32(tx1), i32(ty0)), layer, i32(mip)).r;
    let d01 = textureLoad(hiz_tex, vec2<i32>(i32(tx0), i32(ty1)), layer, i32(mip)).r;
    let d11 = textureLoad(hiz_tex, vec2<i32>(i32(tx1), i32(ty1)), layer, i32(mip)).r;
    let max_hiz = max(max(d00, d10), max(d01, d11));

    return !(z_test > max_hiz);
}

@compute @workgroup_size(64, 1, 1)
fn cs_cull_direct_instances(
    @builtin(local_invocation_index) lidx: u32,
    @builtin(global_invocation_id) gid: vec3<u32>,
) {
    if lidx == 0u {
        atomicStore(&wg_surviving, 0u);
        atomicStore(&wg_candidates, 0u);
    }
    workgroupBarrier();

    let first_slot = u.counts.x;
    let count = u.counts.y;
    let cap = u.counts.z;
    let mode = u.counts.w;
    let stereo = u.eye_info.x > 1u;
    let cand_base = cap * 2u;

    var survives = false;
    var is_candidate = false;
    var src_slot = 0u;

    if mode == 3u {
        let cand_count = min(atomicLoad(&indirect_args[5]), cap);
        if gid.x < cand_count {
            src_slot = vis_and_flags[cand_base + gid.x];
            let s = instance_world_sphere(src_instances[src_slot]);
            if s.w >= 0.0 {
                var vis = sphere_in_frustum_eye(s.xyz, s.w, 0u)
                    && sphere_visible_in_hiz_eye(s.xyz, s.w, 0u);
                if !vis && stereo {
                    vis = sphere_in_frustum_eye(s.xyz, s.w, 1u)
                        && sphere_visible_in_hiz_eye(s.xyz, s.w, 1u);
                }
                if vis {
                    survives = true;
                }
            }
        }
    } else if gid.x < count {
        src_slot = first_slot + gid.x;
        let s = instance_world_sphere(src_instances[src_slot]);
        if s.w >= 0.0 {
            let in_f0 = sphere_in_frustum_eye(s.xyz, s.w, 0u);
            let in_f1 = stereo && sphere_in_frustum_eye(s.xyz, s.w, 1u);
            if in_f0 || in_f1 {
                var vis = in_f0 && sphere_visible_in_hiz_eye(s.xyz, s.w, 0u);
                if !vis && in_f1 {
                    vis = sphere_visible_in_hiz_eye(s.xyz, s.w, 1u);
                }
                if vis {
                    survives = true;
                } else if mode == 2u {
                    is_candidate = true;
                }
            }
        }
    }

    var local_rank = 0u;
    if survives {
        local_rank = atomicAdd(&wg_surviving, 1u);
    }
    var cand_rank = 0u;
    if is_candidate {
        cand_rank = atomicAdd(&wg_candidates, 1u);
    }
    workgroupBarrier();

    if lidx == 0u {
        let wg_total = atomicLoad(&wg_surviving);
        if wg_total > 0u {
            if mode == 3u {
                let old_l = atomicAdd(&indirect_args[9], wg_total);
                atomicAdd(&indirect_args[13], wg_total);
                let late_wg = ((old_l + wg_total + 63u) >> 6u) - ((old_l + 63u) >> 6u);
                if late_wg > 0u {
                    atomicAdd(&indirect_args[24], late_wg);
                }
                wg_base_offset = old_l;
            } else {
                let old_e = atomicAdd(&indirect_args[1], wg_total);
                atomicAdd(&indirect_args[13], wg_total);
                let early_wg = ((old_e + wg_total + 63u) >> 6u) - ((old_e + 63u) >> 6u);
                if early_wg > 0u {
                    atomicAdd(&indirect_args[16], early_wg);
                }
                wg_base_offset = old_e;
            }
        } else {
            wg_base_offset = 0u;
        }

        let wg_cand = atomicLoad(&wg_candidates);
        if wg_cand > 0u {
            let old_c = atomicAdd(&indirect_args[5], wg_cand);
            let cand_wg = ((old_c + wg_cand + 63u) >> 6u) - ((old_c + 63u) >> 6u);
            if cand_wg > 0u {
                atomicAdd(&indirect_args[20], cand_wg);
            }
            wg_cand_base = old_c;
        } else {
            wg_cand_base = 0u;
        }
    }
    workgroupBarrier();

    if survives {
        let vis_base = select(0u, cap, mode == 3u);
        let dst_idx = wg_base_offset + local_rank;
        if dst_idx < cap {
            vis_and_flags[vis_base + dst_idx] = src_slot;
        }
    }
    if is_candidate {
        let dst_cand = wg_cand_base + cand_rank;
        if dst_cand < cap {
            vis_and_flags[cand_base + dst_cand] = src_slot;
        }
    }
}
"#;
