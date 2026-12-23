//! WGSL compute shaders for GPU-driven retained instance transform synchronization, 6-plane
//! frustum + Hi-Z max-depth pyramid occlusion culling, visibility-index compaction, and indirect
//! instance gather (`--features compute`).

/// Compute shader transforming persistent local instance matrices (`GpuLocalInstance`) by the
/// parent node's `world` matrix, decomposing `(translation, scale, rotation_quat)` identically to
/// `glam::Mat4::to_scale_rotation_translation`, writing `InstanceData` into the retained GPU
/// instance buffer, and writing tight world-space bounding spheres into `world_spheres`.
pub(super) const CULL_SYNC_WGSL: &str = r#"
struct GpuLocalInstance {
    col0_tint_r: vec4<f32>,
    col1_tint_g: vec4<f32>,
    col2_tint_b: vec4<f32>,
    col3_valid: vec4<f32>,
};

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

struct SyncUniforms {
    template_inst: GpuInstanceData,
    world: mat4x4<f32>,
    geom_scale_thickness: vec4<f32>,
    local_sphere: vec4<f32>,
    /// `[first_slot, slot_count, total_count, 0]`.
    slot_range: vec4<u32>,
};

@group(0) @binding(0) var<uniform> u: SyncUniforms;
@group(0) @binding(1) var<storage, read> local_instances: array<GpuLocalInstance>;
@group(0) @binding(2) var<storage, read_write> retained_instances: array<GpuInstanceData>;
@group(0) @binding(3) var<storage, read_write> world_spheres: array<vec4<f32>>;

fn is_finite_f32(x: f32) -> bool {
    // Portable WGSL finite check without relying on fast-math NaN optimizations.
    return (bitcast<u32>(x) & 0x7f800000u) != 0x7f800000u;
}

fn is_finite_vec3(v: vec3<f32>) -> bool {
    return is_finite_f32(v.x) && is_finite_f32(v.y) && is_finite_f32(v.z);
}

// Exact port of `glam::Quat::from_rotation_axes` (Shepperd's method).
fn mat3_to_quat(c0: vec3<f32>, c1: vec3<f32>, c2: vec3<f32>) -> vec4<f32> {
    let m00 = c0.x;
    let m01 = c0.y;
    let m02 = c0.z;
    let m10 = c1.x;
    let m11 = c1.y;
    let m12 = c1.z;
    let m20 = c2.x;
    let m21 = c2.y;
    let m22 = c2.z;

    var q: vec4<f32>;
    if m22 <= 0.0 {
        let dif10 = m11 - m00;
        let omr22 = 1.0 - m22;
        if dif10 <= 0.0 {
            let four_xsq = max(omr22 - dif10, 1e-24);
            let inv4x = 0.5 * inverseSqrt(four_xsq);
            q = vec4<f32>(
                four_xsq * inv4x,
                (m01 + m10) * inv4x,
                (m02 + m20) * inv4x,
                (m12 - m21) * inv4x,
            );
        } else {
            let four_ysq = max(omr22 + dif10, 1e-24);
            let inv4y = 0.5 * inverseSqrt(four_ysq);
            q = vec4<f32>(
                (m01 + m10) * inv4y,
                four_ysq * inv4y,
                (m12 + m21) * inv4y,
                (m20 - m02) * inv4y,
            );
        }
    } else {
        let sum10 = m11 + m00;
        let opr22 = 1.0 + m22;
        if sum10 <= 0.0 {
            let four_zsq = max(opr22 - sum10, 1e-24);
            let inv4z = 0.5 * inverseSqrt(four_zsq);
            q = vec4<f32>(
                (m02 + m20) * inv4z,
                (m12 + m21) * inv4z,
                four_zsq * inv4z,
                (m01 - m10) * inv4z,
            );
        } else {
            let four_wsq = max(opr22 + sum10, 1e-24);
            let inv4w = 0.5 * inverseSqrt(four_wsq);
            q = vec4<f32>(
                (m12 - m21) * inv4w,
                (m20 - m02) * inv4w,
                (m01 - m10) * inv4w,
                four_wsq * inv4w,
            );
        }
    }
    return normalize(q);
}

@compute @workgroup_size(64, 1, 1)
fn cs_sync_retained(@builtin(global_invocation_id) gid: vec3<u32>) {
    let rel_idx = gid.x;
    if rel_idx >= u.slot_range.y {
        return;
    }
    let slot = u.slot_range.x + rel_idx;
    if slot >= u.slot_range.z {
        return;
    }

    let src = local_instances[slot];
    let tint = vec3<f32>(src.col0_tint_r.w, src.col1_tint_g.w, src.col2_tint_b.w);
    var inst = u.template_inst;
    inst.color_metallic = vec4<f32>(
        u.template_inst.color_metallic.xyz * tint,
        u.template_inst.color_metallic.w,
    );

    if src.col3_valid.w == 0.0 {
        inst.pos_emissive = vec4<f32>(0.0, 0.0, 0.0, u.template_inst.pos_emissive.w);
        inst.scale_fog = vec4<f32>(0.0, 0.0, 0.0, u.template_inst.scale_fog.w);
        inst.rotation = vec4<f32>(0.0, 0.0, 0.0, 1.0);
        if inst.shadow_flags.w >= 0.0 {
            inst.shadow_flags.w = 0.0;
        }
        retained_instances[slot] = inst;
        world_spheres[slot] = vec4<f32>(0.0, 0.0, 0.0, -1.0);
        return;
    }

    let local_m = mat4x4<f32>(
        vec4<f32>(src.col0_tint_r.xyz, 0.0),
        vec4<f32>(src.col1_tint_g.xyz, 0.0),
        vec4<f32>(src.col2_tint_b.xyz, 0.0),
        vec4<f32>(src.col3_valid.xyz, src.col3_valid.w),
    );
    let m = u.world * local_m;
    let c0 = m[0].xyz;
    let c1 = m[1].xyz;
    let c2 = m[2].xyz;
    let inv_w = select(1.0, 1.0 / m[3].w, m[3].w != 1.0 && m[3].w != 0.0);
    let pos = m[3].xyz * inv_w;

    let det = dot(c0, cross(c1, c2));
    let len0_sq = dot(c0, c0);
    let len1_sq = dot(c1, c1);
    let len2_sq = dot(c2, c2);
    let max_scale = sqrt(max(max(len0_sq, len1_sq), len2_sq));

    var scale = vec3<f32>(0.0);
    var rot = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    var sphere = vec4<f32>(0.0, 0.0, 0.0, -1.0);

    if is_finite_vec3(pos) && is_finite_f32(det) && is_finite_f32(max_scale) && max_scale > 0.0 {
        if det != 0.0 && len0_sq > 1e-36 && len1_sq > 1e-36 && len2_sq > 1e-36 {
            let sx = sqrt(len0_sq) * select(1.0, -1.0, det < 0.0);
            let sy = sqrt(len1_sq);
            let sz = sqrt(len2_sq);
            scale = vec3<f32>(sx, sy, sz);
            rot = mat3_to_quat(c0 / sx, c1 / sy, c2 / sz);
        } else {
            scale = vec3<f32>(sqrt(len0_sq), sqrt(len1_sq), sqrt(len2_sq));
        }
        let world_center = (m * vec4<f32>(u.local_sphere.xyz, 1.0)).xyz;
        let world_radius = max(u.local_sphere.w * max_scale, 0.0);
        if is_finite_vec3(world_center) && is_finite_f32(world_radius) {
            sphere = vec4<f32>(world_center, world_radius);
        }
    }

    let geom_scale = u.geom_scale_thickness.xyz;
    inst.pos_emissive = vec4<f32>(pos, u.template_inst.pos_emissive.w);
    inst.scale_fog = vec4<f32>(scale * geom_scale, u.template_inst.scale_fog.w);
    inst.rotation = rot;
    if inst.shadow_flags.w >= 0.0 {
        let mean_scale = (abs(scale.x) + abs(scale.y) + abs(scale.z)) * (1.0 / 3.0);
        let vol_scale = select(1.0, mean_scale, is_finite_f32(mean_scale));
        inst.shadow_flags.w = max(u.geom_scale_thickness.w * vol_scale, 0.0);
    }

    retained_instances[slot] = inst;
    world_spheres[slot] = sphere;
}
"#;

/// Compute shader executing 6-plane camera frustum culling + conservative Mara-McGuire 2D sphere
/// projection + bit-shifted 4-tap `HiZPyramid` max-Z occlusion culling, compacting visible slot
/// indices into `vis_and_flags` and updating `DrawIndexedIndirectArgs.instance_count` with
/// workgroup-aggregated atomics.
///
/// Modes (`u.counts.z`):
/// - `0`: Unculled (`frustum_culled == false`) — emits all valid (`sphere.w >= 0`) slots into
///   early visibility (`0..count`).
/// - `1`: Single-phase frustum (and optional current-frame Hi-Z when `u.hiz_info.z != 0`) cull —
///   emits visible slots into early visibility.
/// - `2`: Two-phase **Phase 1 (Early)** — tests `cur_frustum` + `prev_hiz` (`hiz_view` /
///   `hiz_proj`): visible instances go into early visibility (`candidate = 0`), while
///   frustum-visible instances occluded by `prev_hiz` set `candidate = 1` for Phase 2!
/// - `3`: Two-phase **Phase 2 (Late Disocclusion)** — tests ONLY instances with `candidate == 1`
///   against `cur_hiz`: newly disoccluded instances go into late visibility (`[capacity .. 2*capacity)`).
pub(super) const CULL_PASS_WGSL: &str = r#"
struct CullEyeUniforms {
    frustum_planes: array<vec4<f32>, 6>,
    hiz_view: mat4x4<f32>,
    /// `[p00, p11, p22, p32]` of the projection that rendered `hiz_tex[eye]`.
    hiz_proj: vec4<f32>,
    /// `[p23, p33, jitter_x_or_p30, jitter_y_or_p31]`.
    hiz_proj_ext: vec4<f32>,
    /// `[near, depth_epsilon, is_ortho (1.0 or 0.0), require_inside_screen (1.0 for prev_hiz, 0.0 for cur_hiz)]`.
    hiz_clip: vec4<f32>,
};

struct CullUniforms {
    eyes: array<CullEyeUniforms, 2>,
    /// `[src_width, src_height, hiz_enabled (0 or 1), hiz_mip_count]`.
    hiz_info: vec4<u32>,
    /// `[instance_count, capacity, mode (0..=3), eye_count (1 = monocular, 2 = stereo)]`.
    counts: vec4<u32>,
};

@group(0) @binding(0) var<uniform> u: CullUniforms;
@group(0) @binding(1) var<storage, read> world_spheres: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> vis_and_flags: array<u32>;
@group(0) @binding(3) var<storage, read_write> indirect_args: array<atomic<u32>, 32>;
@group(0) @binding(4) var hiz_tex: texture_2d_array<f32>;

var<workgroup> wg_surviving: atomic<u32>;
var<workgroup> wg_base_offset: u32;
var<workgroup> wg_candidates: atomic<u32>;
var<workgroup> wg_cand_base: u32;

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

// Returns `true` when `(world_center, radius)` is conservatively visible against `hiz_tex` layer
// `eye_idx` (`false` ONLY when every pixel and MSAA sample in its projected screen AABB has max
// depth strictly closer than the sphere's nearest clip depth).
fn sphere_visible_in_hiz_eye(world_center: vec3<f32>, radius: f32, eye_idx: u32) -> bool {
    if u.hiz_info.z == 0u || u.hiz_info.w == 0u {
        return true;
    }
    let eye = u.eyes[eye_idx];
    let r = max(radius, 0.0);
    let cv = (eye.hiz_view * vec4<f32>(world_center, 1.0)).xyz;
    // Camera looks down -Z in view space, so forward distance is `d = -cv.z`.
    let d = -cv.z;
    let z_near = eye.hiz_clip.x;
    let d_near = d - r;
    if d_near <= z_near {
        // Intersects or straddles the near plane: never occlude.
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
        // Orthographic projection.
        let x0 = p00 * (cv.x - r) + off_x;
        let x1 = p00 * (cv.x + r) + off_x;
        let y0 = p11 * (cv.y - r) + off_y;
        let y1 = p11 * (cv.y + r) + off_y;
        ndc_min_x = min(x0, x1);
        ndc_max_x = max(x0, x1);
        ndc_min_y = min(y0, y1);
        ndc_max_y = max(y0, y1);
    } else {
        // Exact Mara & McGuire 2013 perspective sphere silhouette tangent bounds.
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

    // Convert NDC (`+Y` up) to normalized top-left UV `[0, 1]^2` (`+V` down).
    let u_min_raw = 0.5 * ndc_min_x + 0.5;
    let u_max_raw = 0.5 * ndc_max_x + 0.5;
    let v_min_raw = 0.5 - 0.5 * ndc_max_y;
    let v_max_raw = 0.5 - 0.5 * ndc_min_y;

    if eye.hiz_clip.w > 0.5 {
        // Testing against prior-frame Hi-Z: any portion outside last frame's screen has no valid
        // depth history, so keep it visible in Phase 1.
        if u_min_raw < 0.0 || u_max_raw > 1.0 || v_min_raw < 0.0 || v_max_raw > 1.0 {
            return true;
        }
    } else {
        // Testing against current-frame Hi-Z: completely off-screen spheres cover no pixels.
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

    // Pad outward by 0.5 source pixel so MSAA sample offsets and edge pixels are strictly covered.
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
fn cs_cull(
    @builtin(local_invocation_index) lidx: u32,
    @builtin(global_invocation_id) gid: vec3<u32>,
) {
    if lidx == 0u {
        atomicStore(&wg_surviving, 0u);
        atomicStore(&wg_candidates, 0u);
    }
    workgroupBarrier();

    let count = u.counts.x;
    let cap = u.counts.y;
    let mode = u.counts.z;
    let stereo = u.counts.w > 1u;
    let cand_base = cap * 2u;

    var survives = false;
    var is_candidate = false;
    var out_slot = gid.x;

    if mode == 3u {
        // Phase 2 (Late disocclusion confirmation): test ONLY densely queued Phase-1 occluded slots
        // against BOTH eyes' current frustums + current Hi-Z layers (survives if visible in EITHER eye).
        let cand_count = min(atomicLoad(&indirect_args[5]), cap);
        if gid.x < cand_count {
            let slot = vis_and_flags[cand_base + gid.x];
            let s = world_spheres[slot];
            if s.w >= 0.0 {
                var vis = sphere_in_frustum_eye(s.xyz, s.w, 0u)
                    && sphere_visible_in_hiz_eye(s.xyz, s.w, 0u);
                if !vis && stereo {
                    vis = sphere_in_frustum_eye(s.xyz, s.w, 1u)
                        && sphere_visible_in_hiz_eye(s.xyz, s.w, 1u);
                }
                if vis {
                    survives = true;
                    out_slot = slot;
                }
            }
        }
    } else if gid.x < count {
        let slot = gid.x;
        let s = world_spheres[slot];
        let valid = s.w >= 0.0;
        if mode == 0u {
            survives = valid;
        } else if valid {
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
                    // Occluded by prior-frame Hi-Z in every frustum-intersecting eye: queue for Phase 2.
                    is_candidate = true;
                }
            }
        }
    }

    var local_rank: u32 = 0u;
    if survives {
        local_rank = atomicAdd(&wg_surviving, 1u);
    }
    var cand_rank: u32 = 0u;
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
            vis_and_flags[vis_base + dst_idx] = out_slot;
        }
    }
    if is_candidate {
        let dst_cand = wg_cand_base + cand_rank;
        if dst_cand < cap {
            vis_and_flags[cand_base + dst_cand] = out_slot;
        }
    }
}
"#;

/// Compute shader gathering surviving `InstanceData` records indexed by the GPU visibility index
/// buffer into a contiguous `VERTEX | STORAGE` buffer consumed by `RenderPass::draw_indexed_indirect`.
pub(super) const CULL_COMPACT_WGSL: &str = r#"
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

struct CompactUniforms {
    /// `[vis_base_offset, args_count_u32_idx (1 or 9), capacity, 0]`.
    params: vec4<u32>,
};

@group(0) @binding(0) var<uniform> u: CompactUniforms;
@group(0) @binding(1) var<storage, read> retained_instances: array<GpuInstanceData>;
@group(0) @binding(2) var<storage, read> vis_and_flags: array<u32>;
@group(0) @binding(3) var<storage, read> indirect_args: array<u32, 32>;
@group(0) @binding(4) var<storage, read_write> out_instances: array<GpuInstanceData>;

@compute @workgroup_size(64, 1, 1)
fn cs_compact(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let visible_count = min(indirect_args[u.params.y], u.params.z);
    if idx >= visible_count {
        return;
    }
    let src_slot = vis_and_flags[u.params.x + idx];
    out_instances[idx] = retained_instances[src_slot];
}
"#;
