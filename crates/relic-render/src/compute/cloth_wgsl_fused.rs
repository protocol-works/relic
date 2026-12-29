//! Accelerated 10-core 2D-spatial GPU PBD cloth kernels (`cs_predict_flagged`,
//! `cs_project_flagged`, `cs_relax_flagged`, `cs_polish_tagged`, `cs_finalize_and_predict`,
//! `cs_finalize_and_pack`) for [`super::cloth::GpuSpringCloth`].
//!
//! * Encodes a lossless 29-bit normal-float substep broadphase & contact tag inside
//!   `prev_or_vel.w` (`0x2000_0000 | more_prims | (prim_mask18 << 10) | near_bvh | has_contact |
//!   friction_u8`) once per substep in `cs_predict_flagged` / `cs_finalize_and_predict`.
//!   Airborne vertices skip 100% of `TriMesh` BVH walks, uniform collider-bank fetches, and
//!   primitive sweeps across all 20 PBD iterations, while collider-adjacent vertices test only
//!   overlapping primitives via `countTrailingZeros` with single-site collider codegen.
//! * Dispatches `cs_project_flagged` and `cs_relax_flagged` in `8×8` 2D spatial threadblocks
//!   (`@workgroup_size(8, 8, 1)`), loading only `16 B` `.pos_inv_mass` neighbor vectors and
//!   reusing structural neighbors in the 2D Laplacian anti-kink filter.
//! * Adds a mathematically exact fixed-point early-out after iteration 0 of `cs_polish_tagged`
//!   when zero edges in the `18×18` shared-memory tile exceed `1.01 × rest`, and fuses
//!   inter-substep `finalize + predict` and final `finalize + pack_geom`.

pub(in crate::compute) const CLOTH_TILED_WGSL: &str = r#"
const CLOTH_TAG_MARKER: u32 = 0x20000000u;
const CLOTH_TAG_CONTACT_BIT: u32 = 0x100u;
const CLOTH_TAG_BVH_BIT: u32 = 0x200u;
const CLOTH_TAG_MORE_PRIMS_BIT: u32 = 0x10000000u;
const CLOTH_TAG_BROADPHASE_KEEP: u32 = 0x1FFFFE00u;
const CLOTH_TAG_ANY_COLLIDER_MASK: u32 = 0x1FFFFE00u;

var<workgroup> wg_polish_moved: atomic<u32>;

fn update_substep_tag(prev_tag: u32, friction: f32, has_contact: bool) -> f32 {
    let f_u8 = u32(clamp(friction, 0.0, 1.0) * 255.0 + 0.5) & 0xFFu;
    let c_bit = select(0u, CLOTH_TAG_CONTACT_BIT, has_contact);
    let keep = (prev_tag & CLOTH_TAG_BROADPHASE_KEEP) | CLOTH_TAG_MARKER;
    return bitcast<f32>(keep | c_bit | f_u8);
}

fn compute_substep_broadphase_tag(
    ref_pos: vec3<f32>,
    pred_pos: vec3<f32>,
    alpha_0: f32,
    alpha_1: f32,
    frame_dt: f32,
) -> f32 {
    var bits: u32 = CLOTH_TAG_MARKER;
    let s_min = min(ref_pos, pred_pos);
    let s_max = max(ref_pos, pred_pos);
    let skin = max(u.time_sweep.y, 0.025);
    if colliders.counts_pad.y > 0u && colliders.counts_pad.z > 0u {
        let bp = vec3<f32>(skin + 0.55);
        if bvh_any_leaf_overlaps(s_min - bp, s_max + bp) {
            bits = bits | CLOTH_TAG_BVH_BIT;
        }
    }
    let prim_count = colliders.counts_pad.x;
    if prim_count > 0u {
        let probe_skin = max(min(skin, 0.015), 0.0085) * 1.35;
        let pp = vec3<f32>(0.48);
        let p_min = s_min - pp;
        let p_max = s_max + pp;
        let u_min = colliders.union_min.xyz - vec3<f32>(probe_skin);
        let u_max = colliders.union_max.xyz + vec3<f32>(probe_skin);
        if aabb_overlap(u_min, u_max, p_min, p_max) {
            let pm = prim_substep_mask_64(p_min, p_max, probe_skin, alpha_0, alpha_1, frame_dt);
            let mask18 = pm.x & 0x3FFFFu;
            bits = bits | (mask18 << 10u);
            if ((pm.x >> 18u) != 0u) || (pm.y != 0u) || (prim_count > 64u) {
                bits = bits | CLOTH_TAG_MORE_PRIMS_BIT;
            }
        }
    }
    return bitcast<f32>(bits);
}

fn resolve_cloth_colliders_tagged(
    substep_start_pos: vec3<f32>,
    in_pos: vec3<f32>,
    in_contact_f: f32,
    in_has_contact: bool,
    tag: u32,
    tri_skin: f32,
    prim_skin: f32,
    alpha_0: f32,
    alpha_1: f32,
    frame_dt: f32,
) -> vec4<f32> {
    let disp = in_pos - substep_start_pos;
    let big_step = dot(disp, disp) > 0.09;
    if ((tag & CLOTH_TAG_ANY_COLLIDER_MASK) == 0u) && !big_step {
        return vec4<f32>(in_pos, select(in_contact_f, in_contact_f + 100.0, in_has_contact));
    }

    let has_bvh_scene = colliders.counts_pad.y > 0u && colliders.counts_pad.z > 0u;
    let prim_count = colliders.counts_pad.x;
    let run_bvh = has_bvh_scene && (((tag & CLOTH_TAG_BVH_BIT) != 0u) || big_step);
    let full_prims = (prim_count > 0u) && (((tag & CLOTH_TAG_MORE_PRIMS_BIT) != 0u) || big_step);
    let mask18 = (tag >> 10u) & 0x3FFFFu;
    let run_prims = full_prims || (mask18 != 0u);

    if !run_bvh && !run_prims {
        return vec4<f32>(in_pos, select(in_contact_f, in_contact_f + 100.0, in_has_contact));
    }

    var col_state = CollideState(in_pos, vec3<f32>(0.0), vec3<f32>(0.0), 0u, in_contact_f);
    var sweep_origin = substep_start_pos;
    for (var pass_i: u32 = 0u; pass_i < 2u; pass_i = pass_i + 1u) {
        if run_bvh {
            col_state = resolve_trimesh_bvh(sweep_origin, col_state, tri_skin, true);
        }
        if pass_i == 1u || !run_prims {
            break;
        }
        let after_bvh = col_state.pos;
        if full_prims && prim_count > 18u {
            col_state = resolve_collider_primitives_swept(
                substep_start_pos,
                col_state,
                prim_skin,
                true,
                alpha_0,
                alpha_1,
                frame_dt,
                0.0,
            );
        } else {
            let eff_mask = select(mask18, (1u << prim_count) - 1u, full_prims);
            col_state = resolve_collider_primitives_swept_masked(
                col_state,
                prim_skin,
                alpha_0,
                alpha_1,
                frame_dt,
                vec2<u32>(eff_mask, 0u),
            );
        }
        if !run_bvh || all(col_state.pos == after_bvh) {
            break;
        }
        sweep_origin = after_bvh;
    }

    let out_contact = in_has_contact || col_state.has_support != 0u || any(col_state.pos != in_pos);
    return vec4<f32>(
        col_state.pos,
        select(col_state.hit_friction, col_state.hit_friction + 100.0, out_contact),
    );
}

fn pbd_accum_pos4(
    pos: vec3<f32>,
    nb_p: vec4<f32>,
    rest_len: f32,
    k_w: f32,
    is_structural: bool,
    corr_sum: ptr<function, vec3<f32>>,
    weight_sum: ptr<function, f32>,
) {
    let delta = nb_p.xyz - pos;
    let d2 = dot(delta, delta);
    if d2 <= 1e-12 {
        return;
    }
    let inv_d = inverseSqrt(d2);
    let d = d2 * inv_d;
    let share = select(0.5, 1.0, nb_p.w <= 0.0);
    let err = d - rest_len;
    var eff_w = k_w;
    if is_structural && d > rest_len * 1.02 {
        let strain_excess = (d / max(rest_len, 1e-5)) - 1.02;
        eff_w = k_w * (1.0 + clamp(strain_excess * 24.0, 0.0, 8.0));
    }
    *corr_sum = *corr_sum + delta * (inv_d * err * share * eff_w);
    *weight_sum = *weight_sum + eff_w;
}

fn pbd_accum_grid_pos(
    pos: vec3<f32>,
    cols: i32,
    rows: i32,
    nc: i32,
    nr: i32,
    rest_len: f32,
    k_w: f32,
    corr_sum: ptr<function, vec3<f32>>,
    weight_sum: ptr<function, f32>,
) {
    if nc < 0 || nc >= cols || nr < 0 || nr >= rows {
        return;
    }
    let nb_p = src_verts[u32(nr * cols + nc)].pos_inv_mass;
    pbd_accum_pos4(pos, nb_p, rest_len, k_w, false, corr_sum, weight_sum);
}

fn provot_accum_grid_pos(
    pos: vec3<f32>,
    cols: i32,
    rows: i32,
    nc: i32,
    nr: i32,
    max_len: f32,
    weight: f32,
    pin_full_share: bool,
    corr_sum: ptr<function, vec3<f32>>,
    over_weight: ptr<function, f32>,
) {
    if nc < 0 || nc >= cols || nr < 0 || nr >= rows {
        return;
    }
    let nb_p = src_verts[u32(nr * cols + nc)].pos_inv_mass;
    let delta = nb_p.xyz - pos;
    let d2 = dot(delta, delta);
    if d2 <= max_len * max_len || d2 <= 1e-12 {
        return;
    }
    let inv_d = inverseSqrt(d2);
    let d = d2 * inv_d;
    let share = select(0.5, 1.0, pin_full_share && nb_p.w <= 0.0);
    let strain_excess = max((d / max(max_len, 1e-5)) - 1.02, 0.0);
    let eff_w = weight * (1.0 + clamp(strain_excess * 28.0 + strain_excess * strain_excess * 480.0, 0.0, 32.0));
    *corr_sum = *corr_sum + delta * (inv_d * (d - max_len) * share * eff_w);
    *over_weight = *over_weight + eff_w;
}

@compute @workgroup_size(64)
fn cs_predict_flagged(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let count = u.grid_counts.z;
    if idx >= count {
        return;
    }

    var v = src_verts[idx];
    let inv_mass = v.pos_inv_mass.w;
    if inv_mass <= 0.0 {
        v.prev_or_vel = vec4<f32>(0.0);
        dst_verts[idx] = v;
        return;
    }

    let cols = i32(u.grid_counts.x);
    let rows = i32(u.grid_counts.y);
    let c = i32(idx) % cols;
    let r = i32(idx) / cols;

    let pos = v.pos_inv_mass.xyz;
    var vel = v.prev_or_vel.xyz;

    let pl = src_verts[u32(r * cols + max(c - 1, 0))].pos_inv_mass.xyz;
    let pr = src_verts[u32(r * cols + min(c + 1, cols - 1))].pos_inv_mass.xyz;
    let pu = src_verts[u32(max(r - 1, 0) * cols + c)].pos_inv_mass.xyz;
    let pd = src_verts[u32(min(r + 1, rows - 1) * cols + c)].pos_inv_mass.xyz;
    let n_raw = cross(pr - pl, pu - pd);
    let n_len2 = dot(n_raw, n_raw);
    let n = select(vec3<f32>(0.0, 0.0, 1.0), n_raw * inverseSqrt(max(n_len2, 1e-20)), n_len2 > 1e-16);

    let time = u.time_sweep.x;
    let phase = dot(pos, vec3<f32>(2.1, 1.4, 1.7)) - time * 4.5;
    let gust = vec3<f32>(
        sin(phase),
        cos(phase * 0.87 + f32(c) * 0.11),
        sin(phase * 1.23 + 1.1),
    ) * u.wind_turb.w;
    let rel_wind = clamp(u.wind_turb.xyz + gust - vel, vec3<f32>(-16.0), vec3<f32>(16.0));
    let n_proj = dot(rel_wind, n);
    let wind_acc = n * (n_proj * abs(n_proj) * 0.7) + rel_wind * 2.2;

    let sub_dt = clamp(u.gravity_dt.w, 0.0, 0.02);
    let damp = exp(-max(u.rest_stiff_damp.w, 0.0) * sub_dt);
    vel = clamp((vel + (u.gravity_dt.xyz + wind_acc) * sub_dt) * damp, vec3<f32>(-15.0), vec3<f32>(15.0));
    let step_pred = vel * sub_dt;
    let pred_pos = pos + step_pred;
    let ref_pos = pos - step_pred * ((1.0 - 0.68) / 0.68);
    let tag_w = compute_substep_broadphase_tag(
        ref_pos,
        pred_pos,
        u.time_sweep.z,
        u.time_sweep.w,
        u.origin_frame_dt.w,
    );

    v.pos_inv_mass = vec4<f32>(pred_pos, inv_mass);
    v.prev_or_vel = vec4<f32>(ref_pos, tag_w);
    dst_verts[idx] = v;
}

@compute @workgroup_size(64)
fn cs_finalize_and_predict(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let count = u.grid_counts.z;
    if idx >= count {
        return;
    }

    var v = src_verts[idx];
    let inv_mass = v.pos_inv_mass.w;
    if inv_mass <= 0.0 {
        v.prev_or_vel = vec4<f32>(0.0);
        dst_verts[idx] = v;
        return;
    }

    let cols = i32(u.grid_counts.x);
    let rows = i32(u.grid_counts.y);
    let c = i32(idx) % cols;
    let r = i32(idx) / cols;

    let sub_dt = clamp(u.gravity_dt.w, 0.0, 0.02);
    let inv_sub_dt = 1.0 / max(sub_dt, 1e-5);
    var nb_vel_sum = vec3<f32>(0.0);
    var nb_count = 0.0;
    if c > 0 {
        nb_vel_sum += recover_raw_pbd_vel(src_verts[u32(r * cols + (c - 1))], inv_sub_dt);
        nb_count += 1.0;
    }
    if (c + 1) < cols {
        nb_vel_sum += recover_raw_pbd_vel(src_verts[u32(r * cols + (c + 1))], inv_sub_dt);
        nb_count += 1.0;
    }
    if r > 0 {
        nb_vel_sum += recover_raw_pbd_vel(src_verts[u32((r - 1) * cols + c)], inv_sub_dt);
        nb_count += 1.0;
    }
    if (r + 1) < rows {
        nb_vel_sum += recover_raw_pbd_vel(src_verts[u32((r + 1) * cols + c)], inv_sub_dt);
        nb_count += 1.0;
    }

    let prev_tag = bitcast<u32>(v.prev_or_vel.w);
    let contact_friction = f32(prev_tag & 0xFFu) * (1.0 / 255.0);
    var raw_vel = recover_raw_pbd_vel(v, inv_sub_dt);
    if nb_count > 0.0 {
        raw_vel = mix(raw_vel, nb_vel_sum / nb_count, 0.32);
    }
    if contact_friction > 0.0 {
        raw_vel = raw_vel * clamp(1.0 - contact_friction * 0.18, 0.65, 0.98);
    }
    var vel = clamp(raw_vel, vec3<f32>(-15.0), vec3<f32>(15.0));

    let pos = v.pos_inv_mass.xyz;
    let pl = src_verts[u32(r * cols + max(c - 1, 0))].pos_inv_mass.xyz;
    let pr = src_verts[u32(r * cols + min(c + 1, cols - 1))].pos_inv_mass.xyz;
    let pu = src_verts[u32(max(r - 1, 0) * cols + c)].pos_inv_mass.xyz;
    let pd = src_verts[u32(min(r + 1, rows - 1) * cols + c)].pos_inv_mass.xyz;
    let n_raw = cross(pr - pl, pu - pd);
    let n_len2 = dot(n_raw, n_raw);
    let n = select(vec3<f32>(0.0, 0.0, 1.0), n_raw * inverseSqrt(max(n_len2, 1e-20)), n_len2 > 1e-16);

    let time = u.time_sweep.x;
    let phase = dot(pos, vec3<f32>(2.1, 1.4, 1.7)) - time * 4.5;
    let gust = vec3<f32>(
        sin(phase),
        cos(phase * 0.87 + f32(c) * 0.11),
        sin(phase * 1.23 + 1.1),
    ) * u.wind_turb.w;
    let rel_wind = clamp(u.wind_turb.xyz + gust - vel, vec3<f32>(-16.0), vec3<f32>(16.0));
    let n_proj = dot(rel_wind, n);
    let wind_acc = n * (n_proj * abs(n_proj) * 0.7) + rel_wind * 2.2;

    let damp = exp(-max(u.rest_stiff_damp.w, 0.0) * sub_dt);
    vel = clamp((vel + (u.gravity_dt.xyz + wind_acc) * sub_dt) * damp, vec3<f32>(-15.0), vec3<f32>(15.0));
    let step_pred = vel * sub_dt;
    let pred_pos = pos + step_pred;
    let ref_pos = pos - step_pred * ((1.0 - 0.68) / 0.68);
    let tag_w = compute_substep_broadphase_tag(
        ref_pos,
        pred_pos,
        u.time_sweep.z,
        u.time_sweep.w,
        u.origin_frame_dt.w,
    );

    v.pos_inv_mass = vec4<f32>(pred_pos, inv_mass);
    v.prev_or_vel = vec4<f32>(ref_pos, tag_w);
    dst_verts[idx] = v;
}

@compute @workgroup_size(8, 8, 1)
fn cs_project_flagged(@builtin(global_invocation_id) gid: vec3<u32>) {
    let cols_u = u.grid_counts.x;
    let rows_u = u.grid_counts.y;
    if gid.x >= cols_u || gid.y >= rows_u {
        return;
    }
    let cols = i32(cols_u);
    let rows = i32(rows_u);
    let c = i32(gid.x);
    let r = i32(gid.y);
    let idx = gid.y * cols_u + gid.x;

    var v = src_verts[idx];
    let inv_mass = v.pos_inv_mass.w;
    if inv_mass <= 0.0 {
        dst_verts[idx] = v;
        return;
    }

    let dx = u.rest_stiff_damp.x;
    let dy = u.rest_stiff_damp.y;
    let diag = sqrt(dx * dx + dy * dy);
    let w_s = clamp(u.rest_stiff_damp.z / 450.0, 0.15, 1.0);
    let w_shear = w_s * 0.45;
    let w_bend = w_s * 0.18;

    let src_pos = v.pos_inv_mass.xyz;
    var pos = src_pos;
    var substep_start_pos = v.prev_or_vel.xyz;
    let tag = bitcast<u32>(v.prev_or_vel.w);
    var has_contact = (tag & CLOTH_TAG_CONTACT_BIT) != 0u;
    var contact_f = f32(tag & 0xFFu) * (1.0 / 255.0);

    var corr_sum = vec3<f32>(0.0);
    var weight_sum = 0.0;

    var nl = vec4<f32>(0.0);
    var nr = vec4<f32>(0.0);
    var nu = vec4<f32>(0.0);
    var nd = vec4<f32>(0.0);
    if c > 0 {
        nl = src_verts[idx - 1u].pos_inv_mass;
        pbd_accum_pos4(src_pos, nl, dx, w_s, true, &corr_sum, &weight_sum);
    }
    if (c + 1) < cols {
        nr = src_verts[idx + 1u].pos_inv_mass;
        pbd_accum_pos4(src_pos, nr, dx, w_s, true, &corr_sum, &weight_sum);
    }
    if r > 0 {
        nu = src_verts[idx - cols_u].pos_inv_mass;
        pbd_accum_pos4(src_pos, nu, dy, w_s, true, &corr_sum, &weight_sum);
    }
    if (r + 1) < rows {
        nd = src_verts[idx + cols_u].pos_inv_mass;
        pbd_accum_pos4(src_pos, nd, dy, w_s, true, &corr_sum, &weight_sum);
    }

    pbd_accum_grid_pos(src_pos, cols, rows, c - 1, r - 1, diag, w_shear, &corr_sum, &weight_sum);
    pbd_accum_grid_pos(src_pos, cols, rows, c + 1, r - 1, diag, w_shear, &corr_sum, &weight_sum);
    pbd_accum_grid_pos(src_pos, cols, rows, c - 1, r + 1, diag, w_shear, &corr_sum, &weight_sum);
    pbd_accum_grid_pos(src_pos, cols, rows, c + 1, r + 1, diag, w_shear, &corr_sum, &weight_sum);

    pbd_accum_grid_pos(src_pos, cols, rows, c - 2, r, dx * 2.0, w_bend, &corr_sum, &weight_sum);
    pbd_accum_grid_pos(src_pos, cols, rows, c + 2, r, dx * 2.0, w_bend, &corr_sum, &weight_sum);
    pbd_accum_grid_pos(src_pos, cols, rows, c, r - 2, dy * 2.0, w_bend, &corr_sum, &weight_sum);
    pbd_accum_grid_pos(src_pos, cols, rows, c, r + 2, dy * 2.0, w_bend, &corr_sum, &weight_sum);

    if weight_sum > 1e-6 {
        pos = pos + corr_sum * (1.35 / max(weight_sum, 1.0));
    }

    let bend_smooth = u.extent_pins.w;
    if bend_smooth > 0.0 {
        var lap_perp = vec3<f32>(0.0);
        var lap_axes = 0.0;
        if c > 0 && (c + 1) < cols {
            let chord_x = nr.xyz - nl.xyz;
            let res_x = 0.5 * (nl.xyz + nr.xyz) - src_pos;
            let cx2 = dot(chord_x, chord_x);
            lap_perp = lap_perp + select(res_x, res_x - chord_x * (dot(res_x, chord_x) / cx2), cx2 > 1e-8);
            lap_axes = lap_axes + 1.0;
        }
        if r > 0 && (r + 1) < rows {
            let chord_y = nd.xyz - nu.xyz;
            let res_y = 0.5 * (nu.xyz + nd.xyz) - src_pos;
            let cy2 = dot(chord_y, chord_y);
            lap_perp = lap_perp + select(res_y, res_y - chord_y * (dot(res_y, chord_y) / cy2), cy2 > 1e-8);
            lap_axes = lap_axes + 1.0;
        }
        if lap_axes > 0.0 {
            lap_perp = lap_perp / lap_axes;
            let kink_ratio = length(lap_perp) / max(min(dx, dy), 1e-5);
            let gain = smoothstep(0.14, 0.34, kink_ratio);
            if gain > 0.0 {
                let bend_delta = lap_perp * (bend_smooth * 0.40 * gain);
                pos = pos + bend_delta;
                substep_start_pos = substep_start_pos + bend_delta * smoothstep(0.20, 0.35, kink_ratio);
            }
        }
    }

    var span_corr = vec3<f32>(0.0);
    var span_w = 0.0;
    let cl12 = max(c - 12, 0);
    let cr12 = min(c + 12, cols - 1);
    let ru12 = max(r - 12, 0);
    let rd12 = min(r + 12, rows - 1);
    if cl12 < c {
        provot_accum_grid_pos(pos, cols, rows, cl12, r, dx * f32(c - cl12) * 1.005, 1.0, false, &span_corr, &span_w);
    }
    if cr12 > c {
        provot_accum_grid_pos(pos, cols, rows, cr12, r, dx * f32(cr12 - c) * 1.005, 1.0, false, &span_corr, &span_w);
    }
    if ru12 < r {
        provot_accum_grid_pos(pos, cols, rows, c, ru12, dy * f32(r - ru12) * 1.005, 1.0, false, &span_corr, &span_w);
    }
    if rd12 > r {
        provot_accum_grid_pos(pos, cols, rows, c, rd12, dy * f32(rd12 - r) * 1.005, 1.0, false, &span_corr, &span_w);
    }
    let before_span = pos;
    if span_w > 0.0 {
        pos = pos + span_corr / span_w;
    }

    pos = apply_provot_pin_tether(pos, c, r, cols, rows, 1.045);
    substep_start_pos = substep_start_pos + (pos - before_span);

    if (u.grid_counts.w & 1u) != 0u {
        let center = u.sphere.xyz;
        let min_r = u.sphere.w + 0.02;
        let to_vert = pos - center;
        let dist = length(to_vert);
        if dist < min_r {
            pos = center + select(vec3<f32>(0.0, 1.0, 0.0), to_vert / max(dist, 1e-5), dist > 1e-5) * min_r;
            contact_f = max(contact_f, 0.35);
            has_contact = true;
        }
    }

    let skin = max(u.time_sweep.y, 0.002);
    let res = resolve_cloth_colliders_tagged(
        substep_start_pos,
        pos,
        contact_f,
        has_contact,
        tag,
        skin,
        min(skin, 0.015),
        u.time_sweep.z,
        u.time_sweep.w,
        u.origin_frame_dt.w,
    );
    pos = res.xyz;
    has_contact = res.w >= 50.0;
    contact_f = unpack_contact_friction(res.w);

    v.pos_inv_mass = vec4<f32>(pos, inv_mass);
    v.prev_or_vel = vec4<f32>(substep_start_pos, update_substep_tag(tag, contact_f, has_contact));
    dst_verts[idx] = v;
}

@compute @workgroup_size(8, 8, 1)
fn cs_relax_flagged(@builtin(global_invocation_id) gid: vec3<u32>) {
    let cols_u = u.grid_counts.x;
    let rows_u = u.grid_counts.y;
    if gid.x >= cols_u || gid.y >= rows_u {
        return;
    }
    let cols = i32(cols_u);
    let rows = i32(rows_u);
    let c = i32(gid.x);
    let r = i32(gid.y);
    let idx = gid.y * cols_u + gid.x;

    var v = src_verts[idx];
    let inv_mass = v.pos_inv_mass.w;
    if inv_mass <= 0.0 {
        dst_verts[idx] = v;
        return;
    }

    let max_dx = u.rest_stiff_damp.x * 0.99;
    let max_dy = u.rest_stiff_damp.y * 0.99;
    let span_dx = u.rest_stiff_damp.x * 1.005;
    let span_dy = u.rest_stiff_damp.y * 1.005;

    var pos = v.pos_inv_mass.xyz;
    var substep_start_pos = v.prev_or_vel.xyz;
    let tag = bitcast<u32>(v.prev_or_vel.w);
    var has_contact = (tag & CLOTH_TAG_CONTACT_BIT) != 0u;
    var contact_f = f32(tag & 0xFFu) * (1.0 / 255.0);

    let aspect_wy = clamp((max_dx / max(max_dy, 1e-4)) * 1.01, 0.7, 1.6);
    var corr_sum = vec3<f32>(0.0);
    var over_weight = 0.0;

    provot_accum_grid_pos(pos, cols, rows, c - 1, r, max_dx, 1.0, true, &corr_sum, &over_weight);
    provot_accum_grid_pos(pos, cols, rows, c + 1, r, max_dx, 1.0, true, &corr_sum, &over_weight);
    provot_accum_grid_pos(pos, cols, rows, c, r - 1, max_dy, aspect_wy, true, &corr_sum, &over_weight);
    provot_accum_grid_pos(pos, cols, rows, c, r + 1, max_dy, aspect_wy, true, &corr_sum, &over_weight);

    var span_corr = vec3<f32>(0.0);
    var span_w = 0.0;
    let cl6 = max(c - 6, 0);
    let cr6 = min(c + 6, cols - 1);
    let ru6 = max(r - 6, 0);
    let rd6 = min(r + 6, rows - 1);
    if cl6 < c {
        provot_accum_grid_pos(pos, cols, rows, cl6, r, span_dx * f32(c - cl6), 1.0, false, &span_corr, &span_w);
    }
    if cr6 > c {
        provot_accum_grid_pos(pos, cols, rows, cr6, r, span_dx * f32(cr6 - c), 1.0, false, &span_corr, &span_w);
    }
    if ru6 < r {
        provot_accum_grid_pos(pos, cols, rows, c, ru6, span_dy * f32(r - ru6), aspect_wy, false, &span_corr, &span_w);
    }
    if rd6 > r {
        provot_accum_grid_pos(pos, cols, rows, c, rd6, span_dy * f32(rd6 - r), aspect_wy, false, &span_corr, &span_w);
    }

    let before_strain = pos;
    if over_weight > 0.0 && span_w > 0.0 {
        pos = pos + (corr_sum / over_weight) * 0.58 + (span_corr / span_w) * 0.38;
    } else if over_weight > 0.0 {
        pos = pos + corr_sum * (0.96 / over_weight);
    } else if span_w > 0.0 {
        pos = pos + span_corr * (0.92 / span_w);
    }
    pos = apply_provot_pin_tether(pos, c, r, cols, rows, 1.055);
    substep_start_pos = substep_start_pos + (pos - before_strain);

    if (u.grid_counts.w & 1u) != 0u {
        let center = u.sphere.xyz;
        let min_r = u.sphere.w + 0.022;
        let to_vert = pos - center;
        let dist = length(to_vert);
        if dist < min_r {
            pos = center + select(vec3<f32>(0.0, 1.0, 0.0), to_vert / max(dist, 1e-5), dist > 1e-5) * min_r;
            contact_f = max(contact_f, 0.35);
            has_contact = true;
        }
    }

    let bare_tri_skin = min(max(u.time_sweep.y * 0.72, 0.025), max(u.time_sweep.y, 0.025));
    let bare_prim_skin = min(max(u.time_sweep.y * 0.24, 0.0085), max(u.time_sweep.y, 0.0085));
    let alpha_1 = u.time_sweep.w;
    let res = resolve_cloth_colliders_tagged(
        substep_start_pos,
        pos,
        contact_f,
        has_contact,
        tag,
        bare_tri_skin,
        bare_prim_skin,
        alpha_1,
        alpha_1,
        u.origin_frame_dt.w,
    );
    pos = res.xyz;
    has_contact = res.w >= 50.0;
    contact_f = unpack_contact_friction(res.w);

    v.pos_inv_mass = vec4<f32>(pos, inv_mass);
    v.prev_or_vel = vec4<f32>(substep_start_pos, update_substep_tag(tag, contact_f, has_contact));
    dst_verts[idx] = v;
}

@compute @workgroup_size(8, 8, 1)
fn cs_polish_tagged(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let cols = i32(u.grid_counts.x);
    let rows = i32(u.grid_counts.y);
    let base_c = i32(wg_id.x) * 8;
    let base_r = i32(wg_id.y) * 8;
    let flat_tid = lid.y * 8u + lid.x;

    if flat_tid == 0u {
        atomicStore(&wg_polish_moved, 0u);
    }

    let max_dx = u.rest_stiff_damp.x * 1.01;
    let max_dy = u.rest_stiff_damp.y * 1.01;
    let aspect_wy = clamp((max_dx / max(max_dy, 1e-4)) * 1.015, 0.7, 1.6);

    for (var slot: u32 = flat_tid; slot < 324u; slot = slot + 64u) {
        let lx = i32(slot % 18u);
        let ly = i32(slot / 18u);
        let gc = base_c - 5 + lx;
        let gr = base_r - 5 + ly;
        if gc >= 0 && gc < cols && gr >= 0 && gr < rows {
            let sv = src_verts[u32(gr * cols + gc)];
            let tag = bitcast<u32>(sv.prev_or_vel.w);
            let code = select(
                select(1.0, 2.0, (tag & 0x1FFu) != 0u),
                0.0,
                sv.pos_inv_mass.w <= 0.0,
            );
            polish_tile_a[slot] = vec4<f32>(sv.pos_inv_mass.xyz, code);
        } else {
            polish_tile_a[slot] = vec4<f32>(0.0, 0.0, 0.0, -1.0);
        }
    }
    workgroupBarrier();

    var local_moved: u32 = 0u;
    for (var slot: u32 = flat_tid; slot < 324u; slot = slot + 64u) {
        let lx = i32(slot % 18u);
        let ly = i32(slot / 18u);
        if lx >= 1 && lx < 17 && ly >= 1 && ly < 17 {
            let old_v = polish_tile_a[slot];
            let new_v = polish_tile_eval(
                old_v,
                polish_tile_a[slot - 1u],
                polish_tile_a[slot + 1u],
                polish_tile_a[slot - 18u],
                polish_tile_a[slot + 18u],
                max_dx,
                max_dy,
                aspect_wy,
            );
            polish_tile_b[slot] = new_v;
            if any(new_v.xyz != old_v.xyz) {
                local_moved = 1u;
            }
        }
    }
    if local_moved != 0u {
        atomicStore(&wg_polish_moved, 1u);
    }
    workgroupBarrier();

    let tile_moved = atomicLoad(&wg_polish_moved) != 0u;

    if tile_moved {
        for (var slot: u32 = flat_tid; slot < 324u; slot = slot + 64u) {
            let lx = i32(slot % 18u);
            let ly = i32(slot / 18u);
            if lx >= 2 && lx < 16 && ly >= 2 && ly < 16 {
                polish_tile_a[slot] = polish_tile_eval(
                    polish_tile_b[slot], polish_tile_b[slot - 1u], polish_tile_b[slot + 1u],
                    polish_tile_b[slot - 18u], polish_tile_b[slot + 18u], max_dx, max_dy, aspect_wy,
                );
            }
        }
    }
    workgroupBarrier();

    if tile_moved {
        for (var slot: u32 = flat_tid; slot < 324u; slot = slot + 64u) {
            let lx = i32(slot % 18u);
            let ly = i32(slot / 18u);
            if lx >= 3 && lx < 15 && ly >= 3 && ly < 15 {
                polish_tile_b[slot] = polish_tile_eval(
                    polish_tile_a[slot], polish_tile_a[slot - 1u], polish_tile_a[slot + 1u],
                    polish_tile_a[slot - 18u], polish_tile_a[slot + 18u], max_dx, max_dy, aspect_wy,
                );
            }
        }
    }
    workgroupBarrier();

    if tile_moved {
        for (var slot: u32 = flat_tid; slot < 324u; slot = slot + 64u) {
            let lx = i32(slot % 18u);
            let ly = i32(slot / 18u);
            if lx >= 4 && lx < 14 && ly >= 4 && ly < 14 {
                polish_tile_a[slot] = polish_tile_eval(
                    polish_tile_b[slot], polish_tile_b[slot - 1u], polish_tile_b[slot + 1u],
                    polish_tile_b[slot - 18u], polish_tile_b[slot + 18u], max_dx, max_dy, aspect_wy,
                );
            }
        }
    }
    workgroupBarrier();

    let out_c = base_c + i32(lid.x);
    let out_r = base_r + i32(lid.y);
    if out_c < cols && out_r < rows {
        let g_idx = u32(out_r * cols + out_c);
        var out_vert = src_verts[g_idx];
        if tile_moved && out_vert.pos_inv_mass.w > 0.0 {
            let out_slot = (lid.y + 5u) * 18u + (lid.x + 5u);
            let final_v = polish_tile_eval(
                polish_tile_a[out_slot],
                polish_tile_a[out_slot - 1u],
                polish_tile_a[out_slot + 1u],
                polish_tile_a[out_slot - 18u],
                polish_tile_a[out_slot + 18u],
                max_dx,
                max_dy,
                aspect_wy,
            );
            let total_delta = final_v.xyz - out_vert.pos_inv_mass.xyz;
            out_vert.pos_inv_mass = vec4<f32>(final_v.xyz, out_vert.pos_inv_mass.w);
            out_vert.prev_or_vel = vec4<f32>(
                out_vert.prev_or_vel.xyz + total_delta,
                out_vert.prev_or_vel.w,
            );
        }
        dst_verts[g_idx] = out_vert;
    }
}
"#;

pub(in crate::compute) const CLOTH_FINALIZE_PACK_WGSL: &str = r#"
struct ClothSimNode {
    pos_inv_mass: vec4<f32>,
    prev_or_vel: vec4<f32>,
};

struct ClothSimUniforms {
    grid_counts: vec4<u32>,
    rest_stiff_damp: vec4<f32>,
    gravity_dt: vec4<f32>,
    wind_turb: vec4<f32>,
    sphere: vec4<f32>,
    time_sweep: vec4<f32>,
    origin_frame_dt: vec4<f32>,
    extent_pins: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: ClothSimUniforms;
@group(0) @binding(1) var<storage, read> src_nodes: array<ClothSimNode>;
@group(0) @binding(2) var<storage, read_write> dst_nodes: array<ClothSimNode>;
@group(0) @binding(3) var<storage, read_write> dst_texels: array<vec4<f32>>;

fn recover_vel(vert: ClothSimNode, inv_sub_dt: f32) -> vec3<f32> {
    if vert.pos_inv_mass.w <= 0.0 {
        return vec3<f32>(0.0);
    }
    return ((vert.pos_inv_mass.xyz - vert.prev_or_vel.xyz) * inv_sub_dt) * 0.68;
}

@compute @workgroup_size(64)
fn cs_finalize_and_pack(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let count = u.grid_counts.z;
    if idx >= count {
        return;
    }
    let cols_u = u.grid_counts.x;
    let rows_u = u.grid_counts.y;
    let row_stride = u.grid_counts.w >> 1u;
    let cols = i32(cols_u);
    let rows = i32(rows_u);
    let c_u = idx % cols_u;
    let r_u = idx / cols_u;
    let c = i32(c_u);
    let r = i32(r_u);

    var v = src_nodes[idx];
    if v.pos_inv_mass.w <= 0.0 {
        v.prev_or_vel = vec4<f32>(0.0);
        dst_nodes[idx] = v;
        dst_texels[r_u * row_stride + c_u] = vec4<f32>(v.pos_inv_mass.xyz, 0.0);
        return;
    }

    let inv_sub_dt = 1.0 / max(u.gravity_dt.w, 1e-5);
    var nb_vel_sum = vec3<f32>(0.0);
    var nb_count = 0.0;
    if c > 0 {
        nb_vel_sum += recover_vel(src_nodes[u32(r * cols + (c - 1))], inv_sub_dt);
        nb_count += 1.0;
    }
    if (c + 1) < cols {
        nb_vel_sum += recover_vel(src_nodes[u32(r * cols + (c + 1))], inv_sub_dt);
        nb_count += 1.0;
    }
    if r > 0 {
        nb_vel_sum += recover_vel(src_nodes[u32((r - 1) * cols + c)], inv_sub_dt);
        nb_count += 1.0;
    }
    if (r + 1) < rows {
        nb_vel_sum += recover_vel(src_nodes[u32((r + 1) * cols + c)], inv_sub_dt);
        nb_count += 1.0;
    }

    let tag = bitcast<u32>(v.prev_or_vel.w);
    let has_contact = (tag & 0x1FFu) != 0u;
    let contact_friction = f32(tag & 0xFFu) * (1.0 / 255.0);
    var raw_vel = recover_vel(v, inv_sub_dt);
    if nb_count > 0.0 {
        raw_vel = mix(raw_vel, nb_vel_sum / nb_count, 0.32);
    }
    if contact_friction > 0.0 {
        raw_vel = raw_vel * clamp(1.0 - contact_friction * 0.18, 0.65, 0.98);
    }
    let vel = clamp(raw_vel, vec3<f32>(-15.0), vec3<f32>(15.0));
    let support_flag = select(0.0, 1.0, has_contact);
    v.prev_or_vel = vec4<f32>(vel, support_flag);
    dst_nodes[idx] = v;
    dst_texels[r_u * row_stride + c_u] = vec4<f32>(v.pos_inv_mass.xyz, support_flag);
}
"#;
