//! WGSL compute, Geometry-Image pack, and Catmull-Rom bicubic render shaders for
//! [`super::cloth::GpuSpringCloth`].

#[path = "cloth_wgsl_fused.rs"]
mod cloth_wgsl_fused;
#[path = "cloth_wgsl_pack.rs"]
mod cloth_wgsl_pack;

pub(super) use cloth_wgsl_fused::CLOTH_TILED_WGSL;
pub(super) use cloth_wgsl_pack::CLOTH_FINALIZE_PACK_WGSL;

pub(super) const CLOTH_COMPUTE_BINDINGS_WGSL: &str = r#"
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
@group(0) @binding(1) var<storage, read> src_verts: array<ClothSimNode>;
@group(0) @binding(2) var<storage, read_write> dst_verts: array<ClothSimNode>;
@group(0) @binding(3) var<storage, read> bvh_nodes: array<BvhNode>;
@group(0) @binding(4) var<storage, read> bvh_tris: array<BvhTri>;
@group(0) @binding(5) var<uniform> colliders: GpuPrimitiveBank;
"#;

pub(super) const CLOTH_COMPUTE_BODY_WGSL: &str = r#"
fn pbd_accum_neighbor(
    pos: vec3<f32>,
    cols: i32,
    rows: i32,
    nc: i32,
    nr: i32,
    rest_len: f32,
    k_w: f32,
    is_structural: bool,
    corr_sum: ptr<function, vec3<f32>>,
    weight_sum: ptr<function, f32>,
) {
    if nc < 0 || nc >= cols || nr < 0 || nr >= rows {
        return;
    }
    let nb = src_verts[u32(nr * cols + nc)];
    let delta = nb.pos_inv_mass.xyz - pos;
    let d2 = dot(delta, delta);
    if d2 <= 1e-12 {
        return;
    }
    let inv_d = inverseSqrt(d2);
    let d = d2 * inv_d;
    let share = select(0.5, 1.0, nb.pos_inv_mass.w <= 0.0);
    let err = d - rest_len;
    var eff_w = k_w;
    if is_structural && d > rest_len * 1.02 {
        let strain_excess = (d / max(rest_len, 1e-5)) - 1.02;
        eff_w = k_w * (1.0 + clamp(strain_excess * 24.0, 0.0, 8.0));
    }
    *corr_sum = *corr_sum + delta * (inv_d * err * share * eff_w);
    *weight_sum = *weight_sum + eff_w;
}

fn provot_accum_overstretched(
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
    let nb = src_verts[u32(nr * cols + nc)];
    let delta = nb.pos_inv_mass.xyz - pos;
    let d2 = dot(delta, delta);
    if d2 <= max_len * max_len || d2 <= 1e-12 {
        return;
    }
    let inv_d = inverseSqrt(d2);
    let d = d2 * inv_d;
    let share = select(0.5, 1.0, pin_full_share && nb.pos_inv_mass.w <= 0.0);
    let strain_excess = max((d / max(max_len, 1e-5)) - 1.02, 0.0);
    let eff_w = weight * (1.0 + clamp(strain_excess * 28.0 + strain_excess * strain_excess * 480.0, 0.0, 32.0));
    *corr_sum = *corr_sum + delta * (inv_d * (d - max_len) * share * eff_w);
    *over_weight = *over_weight + eff_w;
}

fn clamp_tether_to_pin(pos: vec3<f32>, pin: vec3<f32>, max_dist: f32) -> vec3<f32> {
    let to_pos = pos - pin;
    let d = length(to_pos);
    if d > max_dist && d > 1e-6 {
        return pin + to_pos * (max_dist / d);
    }
    return pos;
}

fn apply_provot_pin_tether(
    in_pos: vec3<f32>,
    c: i32,
    r: i32,
    cols: i32,
    rows: i32,
    slack: f32,
) -> vec3<f32> {
    var pos = in_pos;
    let u_coord = f32(c) / f32(max(cols - 1, 1));
    let v_coord = f32(r) / f32(max(rows - 1, 1));
    let origin = u.origin_frame_dt.xyz;
    let width = u.extent_pins.x;
    let height = u.extent_pins.y;
    let pins_kind = u32(u.extent_pins.z + 0.5);

    if pins_kind == 2u {
        let eff_slack = slack + u_coord * u_coord * 0.17;
        let pin_r = origin + vec3<f32>(-0.5 * width, (0.5 - v_coord) * height, 0.0);
        let max_d = max(u_coord * width * eff_slack, 0.02);
        pos = clamp_tether_to_pin(pos, pin_r, max_d);
    } else if pins_kind == 0u {
        let eff_slack = slack + v_coord * v_coord * 0.17;
        let pin_c = origin + vec3<f32>((u_coord - 0.5) * width, 0.5 * height, 0.0);
        let max_d = max(v_coord * height * eff_slack, 0.02);
        pos = clamp_tether_to_pin(pos, pin_c, max_d);
    } else {
        let span = sqrt(width * width + height * height) * (slack + 0.02);
        let pin_tl = origin + vec3<f32>(-0.5 * width, 0.5 * height, 0.0);
        let pin_tr = origin + vec3<f32>(0.5 * width, 0.5 * height, 0.0);
        let max_tl = max(min((u_coord * width + v_coord * height) * slack, span), 0.02);
        let max_tr = max(min(((1.0 - u_coord) * width + v_coord * height) * slack, span), 0.02);
        pos = clamp_tether_to_pin(pos, pin_tl, max_tl);
        pos = clamp_tether_to_pin(pos, pin_tr, max_tr);
    }
    return pos;
}

fn unpack_contact_friction(raw_w: f32) -> f32 {
    return select(raw_w, raw_w - 100.0, raw_w >= 50.0);
}

fn pack_contact_state(friction: f32, has_contact: bool) -> f32 {
    return max(friction, 0.0) + select(0.0, 100.0, has_contact);
}

@compute @workgroup_size(64)
fn cs_predict(@builtin(global_invocation_id) gid: vec3<u32>) {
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
    let wind_vel = u.wind_turb.xyz + gust;
    let rel_wind = clamp(wind_vel - vel, vec3<f32>(-16.0), vec3<f32>(16.0));
    let n_proj = dot(rel_wind, n);
    let wind_acc = n * (n_proj * abs(n_proj) * 0.7) + rel_wind * 2.2;

    let sub_dt = clamp(u.gravity_dt.w, 0.0, 0.02);
    let acc = u.gravity_dt.xyz + wind_acc;
    let damp = exp(-max(u.rest_stiff_damp.w, 0.0) * sub_dt);
    vel = clamp((vel + acc * sub_dt) * damp, vec3<f32>(-15.0), vec3<f32>(15.0));
    let step_pred = vel * sub_dt;
    let pred_pos = pos + step_pred;
    let ref_pos = pos - step_pred * ((1.0 - 0.68) / 0.68);

    v.pos_inv_mass = vec4<f32>(pred_pos, inv_mass);
    v.prev_or_vel = vec4<f32>(ref_pos, 0.0);
    dst_verts[idx] = v;
}

@compute @workgroup_size(64)
fn cs_project(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let count = u.grid_counts.z;
    if idx >= count {
        return;
    }

    var v = src_verts[idx];
    let inv_mass = v.pos_inv_mass.w;
    if inv_mass <= 0.0 {
        dst_verts[idx] = v;
        return;
    }

    let cols = i32(u.grid_counts.x);
    let rows = i32(u.grid_counts.y);
    let c = i32(idx) % cols;
    let r = i32(idx) / cols;

    let dx = u.rest_stiff_damp.x;
    let dy = u.rest_stiff_damp.y;
    let diag = sqrt(dx * dx + dy * dy);
    let w_s = clamp(u.rest_stiff_damp.z / 450.0, 0.15, 1.0);
    let w_shear = w_s * 0.45;
    let w_bend = w_s * 0.18;

    let src_pos = v.pos_inv_mass.xyz;
    var pos = src_pos;
    var substep_start_pos = v.prev_or_vel.xyz;
    let raw_w = v.prev_or_vel.w;
    var has_contact = raw_w >= 50.0;
    var contact_f = unpack_contact_friction(raw_w);

    var corr_sum = vec3<f32>(0.0);
    var weight_sum = 0.0;

    pbd_accum_neighbor(src_pos, cols, rows, c - 1, r, dx, w_s, true, &corr_sum, &weight_sum);
    pbd_accum_neighbor(src_pos, cols, rows, c + 1, r, dx, w_s, true, &corr_sum, &weight_sum);
    pbd_accum_neighbor(src_pos, cols, rows, c, r - 1, dy, w_s, true, &corr_sum, &weight_sum);
    pbd_accum_neighbor(src_pos, cols, rows, c, r + 1, dy, w_s, true, &corr_sum, &weight_sum);

    pbd_accum_neighbor(src_pos, cols, rows, c - 1, r - 1, diag, w_shear, false, &corr_sum, &weight_sum);
    pbd_accum_neighbor(src_pos, cols, rows, c + 1, r - 1, diag, w_shear, false, &corr_sum, &weight_sum);
    pbd_accum_neighbor(src_pos, cols, rows, c - 1, r + 1, diag, w_shear, false, &corr_sum, &weight_sum);
    pbd_accum_neighbor(src_pos, cols, rows, c + 1, r + 1, diag, w_shear, false, &corr_sum, &weight_sum);

    pbd_accum_neighbor(src_pos, cols, rows, c - 2, r, dx * 2.0, w_bend, false, &corr_sum, &weight_sum);
    pbd_accum_neighbor(src_pos, cols, rows, c + 2, r, dx * 2.0, w_bend, false, &corr_sum, &weight_sum);
    pbd_accum_neighbor(src_pos, cols, rows, c, r - 2, dy * 2.0, w_bend, false, &corr_sum, &weight_sum);
    pbd_accum_neighbor(src_pos, cols, rows, c, r + 2, dy * 2.0, w_bend, false, &corr_sum, &weight_sum);

    if weight_sum > 1e-6 {
        let omega = 1.35 / max(weight_sum, 1.0);
        pos = pos + corr_sum * omega;
    }

    let bend_smooth = u.extent_pins.w;
    if bend_smooth > 0.0 {
        var lap_perp = vec3<f32>(0.0);
        var lap_axes = 0.0;
        if c > 0 && (c + 1) < cols {
            let pl = src_verts[u32(r * cols + (c - 1))].pos_inv_mass.xyz;
            let pr = src_verts[u32(r * cols + (c + 1))].pos_inv_mass.xyz;
            let chord_x = pr - pl;
            let res_x = 0.5 * (pl + pr) - src_pos;
            let cx2 = dot(chord_x, chord_x);
            let perp_x = select(res_x, res_x - chord_x * (dot(res_x, chord_x) / cx2), cx2 > 1e-8);
            lap_perp = lap_perp + perp_x;
            lap_axes = lap_axes + 1.0;
        }
        if r > 0 && (r + 1) < rows {
            let pu = src_verts[u32((r - 1) * cols + c)].pos_inv_mass.xyz;
            let pd = src_verts[u32((r + 1) * cols + c)].pos_inv_mass.xyz;
            let chord_y = pd - pu;
            let res_y = 0.5 * (pu + pd) - src_pos;
            let cy2 = dot(chord_y, chord_y);
            let perp_y = select(res_y, res_y - chord_y * (dot(res_y, chord_y) / cy2), cy2 > 1e-8);
            lap_perp = lap_perp + perp_y;
            lap_axes = lap_axes + 1.0;
        }
        if lap_axes > 0.0 {
            lap_perp = lap_perp / lap_axes;
            let rest_min = max(min(dx, dy), 1e-5);
            let kink_ratio = length(lap_perp) / rest_min;
            let gain = smoothstep(0.14, 0.34, kink_ratio);
            if gain > 0.0 {
                let bend_delta = lap_perp * (bend_smooth * 0.40 * gain);
                pos = pos + bend_delta;
                let split_damp = smoothstep(0.20, 0.35, kink_ratio);
                substep_start_pos = substep_start_pos + bend_delta * split_damp;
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
        provot_accum_overstretched(pos, cols, rows, cl12, r, dx * f32(c - cl12) * 1.005, 1.0, false, &span_corr, &span_w);
    }
    if cr12 > c {
        provot_accum_overstretched(pos, cols, rows, cr12, r, dx * f32(cr12 - c) * 1.005, 1.0, false, &span_corr, &span_w);
    }
    if ru12 < r {
        provot_accum_overstretched(pos, cols, rows, c, ru12, dy * f32(r - ru12) * 1.005, 1.0, false, &span_corr, &span_w);
    }
    if rd12 > r {
        provot_accum_overstretched(pos, cols, rows, c, rd12, dy * f32(rd12 - r) * 1.005, 1.0, false, &span_corr, &span_w);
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
            let push_n = select(vec3<f32>(0.0, 1.0, 0.0), to_vert / max(dist, 1e-5), dist > 1e-5);
            pos = center + push_n * min_r;
            contact_f = max(contact_f, 0.35);
            has_contact = true;
        }
    }

    let skin = max(u.time_sweep.y, 0.002);
    let prim_skin = min(skin, 0.015);
    let alpha_0 = u.time_sweep.z;
    let alpha_1 = u.time_sweep.w;
    let frame_dt = u.origin_frame_dt.w;
    let sub_dt = clamp(u.gravity_dt.w, 0.0, 0.02);

    var col_state = CollideState(pos, vec3<f32>(0.0), vec3<f32>(0.0), 0u, contact_f);
    col_state = resolve_trimesh_bvh(substep_start_pos, col_state, skin, true);
    let after_bvh = col_state.pos;
    col_state = resolve_collider_primitives_swept(
        substep_start_pos,
        col_state,
        prim_skin,
        true,
        alpha_0,
        alpha_1,
        frame_dt,
        sub_dt,
    );
    if any(col_state.pos != after_bvh) {
        col_state = resolve_trimesh_bvh(after_bvh, col_state, skin, true);
    }
    has_contact = has_contact || col_state.has_support != 0u || any(col_state.pos != pos);
    pos = col_state.pos;
    contact_f = col_state.hit_friction;

    v.pos_inv_mass = vec4<f32>(pos, inv_mass);
    v.prev_or_vel = vec4<f32>(substep_start_pos, pack_contact_state(contact_f, has_contact));
    dst_verts[idx] = v;
}

@compute @workgroup_size(64)
fn cs_relax_edges(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let count = u.grid_counts.z;
    if idx >= count {
        return;
    }

    var v = src_verts[idx];
    let inv_mass = v.pos_inv_mass.w;
    if inv_mass <= 0.0 {
        dst_verts[idx] = v;
        return;
    }

    let cols = i32(u.grid_counts.x);
    let rows = i32(u.grid_counts.y);
    let c = i32(idx) % cols;
    let r = i32(idx) / cols;

    let max_dx = u.rest_stiff_damp.x * 0.99;
    let max_dy = u.rest_stiff_damp.y * 0.99;
    let span_dx = u.rest_stiff_damp.x * 1.005;
    let span_dy = u.rest_stiff_damp.y * 1.005;

    var pos = v.pos_inv_mass.xyz;
    var substep_start_pos = v.prev_or_vel.xyz;
    let raw_w = v.prev_or_vel.w;
    var has_contact = raw_w >= 50.0;
    var contact_f = unpack_contact_friction(raw_w);

    let aspect_wy = clamp((max_dx / max(max_dy, 1e-4)) * 1.01, 0.7, 1.6);
    var corr_sum = vec3<f32>(0.0);
    var over_weight = 0.0;

    provot_accum_overstretched(pos, cols, rows, c - 1, r, max_dx, 1.0, true, &corr_sum, &over_weight);
    provot_accum_overstretched(pos, cols, rows, c + 1, r, max_dx, 1.0, true, &corr_sum, &over_weight);
    provot_accum_overstretched(pos, cols, rows, c, r - 1, max_dy, aspect_wy, true, &corr_sum, &over_weight);
    provot_accum_overstretched(pos, cols, rows, c, r + 1, max_dy, aspect_wy, true, &corr_sum, &over_weight);

    var span_corr = vec3<f32>(0.0);
    var span_w = 0.0;
    let cl6 = max(c - 6, 0);
    let cr6 = min(c + 6, cols - 1);
    let ru6 = max(r - 6, 0);
    let rd6 = min(r + 6, rows - 1);
    if cl6 < c {
        provot_accum_overstretched(pos, cols, rows, cl6, r, span_dx * f32(c - cl6), 1.0, false, &span_corr, &span_w);
    }
    if cr6 > c {
        provot_accum_overstretched(pos, cols, rows, cr6, r, span_dx * f32(cr6 - c), 1.0, false, &span_corr, &span_w);
    }
    if ru6 < r {
        provot_accum_overstretched(pos, cols, rows, c, ru6, span_dy * f32(r - ru6), aspect_wy, false, &span_corr, &span_w);
    }
    if rd6 > r {
        provot_accum_overstretched(pos, cols, rows, c, rd6, span_dy * f32(rd6 - r), aspect_wy, false, &span_corr, &span_w);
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
            let push_n = select(vec3<f32>(0.0, 1.0, 0.0), to_vert / max(dist, 1e-5), dist > 1e-5);
            pos = center + push_n * min_r;
            contact_f = max(contact_f, 0.35);
            has_contact = true;
        }
    }

    let bare_tri_skin = min(max(u.time_sweep.y * 0.72, 0.025), max(u.time_sweep.y, 0.025));
    let bare_prim_skin = min(max(u.time_sweep.y * 0.24, 0.0085), max(u.time_sweep.y, 0.0085));
    let alpha_1 = u.time_sweep.w;
    let frame_dt = u.origin_frame_dt.w;
    var col_state = CollideState(pos, vec3<f32>(0.0), vec3<f32>(0.0), 0u, contact_f);
    col_state = resolve_trimesh_bvh(substep_start_pos, col_state, bare_tri_skin, true);
    let after_bvh = col_state.pos;
    col_state = resolve_collider_primitives_swept(
        substep_start_pos,
        col_state,
        bare_prim_skin,
        true,
        alpha_1,
        alpha_1,
        frame_dt,
        0.0,
    );
    if any(col_state.pos != after_bvh) {
        col_state = resolve_trimesh_bvh(after_bvh, col_state, bare_tri_skin, true);
    }
    has_contact = has_contact || col_state.has_support != 0u || any(col_state.pos != pos);
    pos = col_state.pos;
    contact_f = col_state.hit_friction;

    v.pos_inv_mass = vec4<f32>(pos, inv_mass);
    v.prev_or_vel = vec4<f32>(substep_start_pos, pack_contact_state(contact_f, has_contact));
    dst_verts[idx] = v;
}

var<workgroup> polish_tile_a: array<vec4<f32>, 324>;
var<workgroup> polish_tile_b: array<vec4<f32>, 324>;

fn provot_tile_accum(
    pos: vec3<f32>,
    nb: vec4<f32>,
    max_len: f32,
    weight: f32,
    corr_sum: ptr<function, vec3<f32>>,
    over_weight: ptr<function, f32>,
) {
    if nb.w < -0.5 {
        return;
    }
    let delta = nb.xyz - pos;
    let d2 = dot(delta, delta);
    if d2 <= max_len * max_len || d2 <= 1e-12 {
        return;
    }
    let inv_d = inverseSqrt(d2);
    let d = d2 * inv_d;
    let share = select(0.5, 1.0, nb.w == 0.0);
    let strain_excess = max((d / max(max_len, 1e-5)) - 1.02, 0.0);
    let eff_w = weight * (1.0 + clamp(strain_excess * 28.0 + strain_excess * strain_excess * 480.0, 0.0, 32.0));
    *corr_sum = *corr_sum + delta * (inv_d * (d - max_len) * share * eff_w);
    *over_weight = *over_weight + eff_w;
}

fn polish_tile_eval(
    self_v: vec4<f32>,
    nb_l: vec4<f32>,
    nb_r: vec4<f32>,
    nb_u: vec4<f32>,
    nb_d: vec4<f32>,
    max_dx: f32,
    max_dy: f32,
    aspect_wy: f32,
) -> vec4<f32> {
    if self_v.w <= 0.0 {
        return self_v;
    }
    let pos = self_v.xyz;
    var corr_sum = vec3<f32>(0.0);
    var over_weight = 0.0;
    provot_tile_accum(pos, nb_l, max_dx, 1.0, &corr_sum, &over_weight);
    provot_tile_accum(pos, nb_r, max_dx, 1.0, &corr_sum, &over_weight);
    provot_tile_accum(pos, nb_u, max_dy, aspect_wy, &corr_sum, &over_weight);
    provot_tile_accum(pos, nb_d, max_dy, aspect_wy, &corr_sum, &over_weight);
    if over_weight > 0.0 {
        var step = corr_sum * (0.96 / over_weight);
        let step_len = length(step);
        if self_v.w > 1.5 && step_len > 0.0014 {
            step = step * (0.0014 / step_len);
        }
        return vec4<f32>(pos + step, self_v.w);
    }
    return self_v;
}

@compute @workgroup_size(8, 8, 1)
fn cs_polish_edges(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let cols = i32(u.grid_counts.x);
    let rows = i32(u.grid_counts.y);
    let base_c = i32(wg_id.x) * 8;
    let base_r = i32(wg_id.y) * 8;
    let flat_tid = lid.y * 8u + lid.x;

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
            let code = select(
                select(1.0, 2.0, sv.prev_or_vel.w > 0.0),
                0.0,
                sv.pos_inv_mass.w <= 0.0,
            );
            polish_tile_a[slot] = vec4<f32>(sv.pos_inv_mass.xyz, code);
        } else {
            polish_tile_a[slot] = vec4<f32>(0.0, 0.0, 0.0, -1.0);
        }
    }
    workgroupBarrier();

    for (var pair_i: i32 = 0; pair_i < 2; pair_i = pair_i + 1) {
        let m0 = pair_i * 2 + 1;
        for (var slot: u32 = flat_tid; slot < 324u; slot = slot + 64u) {
            let lx = i32(slot % 18u);
            let ly = i32(slot / 18u);
            if lx >= m0 && lx < (18 - m0) && ly >= m0 && ly < (18 - m0) {
                polish_tile_b[slot] = polish_tile_eval(
                    polish_tile_a[slot],
                    polish_tile_a[slot - 1u],
                    polish_tile_a[slot + 1u],
                    polish_tile_a[slot - 18u],
                    polish_tile_a[slot + 18u],
                    max_dx,
                    max_dy,
                    aspect_wy,
                );
            }
        }
        workgroupBarrier();

        let m1 = m0 + 1;
        for (var slot: u32 = flat_tid; slot < 324u; slot = slot + 64u) {
            let lx = i32(slot % 18u);
            let ly = i32(slot / 18u);
            if lx >= m1 && lx < (18 - m1) && ly >= m1 && ly < (18 - m1) {
                polish_tile_a[slot] = polish_tile_eval(
                    polish_tile_b[slot],
                    polish_tile_b[slot - 1u],
                    polish_tile_b[slot + 1u],
                    polish_tile_b[slot - 18u],
                    polish_tile_b[slot + 18u],
                    max_dx,
                    max_dy,
                    aspect_wy,
                );
            }
        }
        workgroupBarrier();
    }

    let out_c = base_c + i32(lid.x);
    let out_r = base_r + i32(lid.y);
    if out_c < cols && out_r < rows {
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
        let g_idx = u32(out_r * cols + out_c);
        var out_vert = src_verts[g_idx];
        if out_vert.pos_inv_mass.w > 0.0 {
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

fn recover_raw_pbd_vel(vert: ClothSimNode, inv_sub_dt: f32) -> vec3<f32> {
    if vert.pos_inv_mass.w <= 0.0 {
        return vec3<f32>(0.0);
    }
    return ((vert.pos_inv_mass.xyz - vert.prev_or_vel.xyz) * inv_sub_dt) * 0.68;
}

@compute @workgroup_size(64)
fn cs_finalize(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let count = u.grid_counts.z;
    if idx >= count {
        return;
    }

    let cols = i32(u.grid_counts.x);
    let rows = i32(u.grid_counts.y);
    let c = i32(idx) % cols;
    let r = i32(idx) / cols;

    var v = src_verts[idx];
    if v.pos_inv_mass.w <= 0.0 {
        v.prev_or_vel = vec4<f32>(0.0);
        dst_verts[idx] = v;
        return;
    }

    let inv_sub_dt = 1.0 / max(u.gravity_dt.w, 1e-5);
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

    let raw_w = v.prev_or_vel.w;
    let has_contact = raw_w >= 50.0 || raw_w > 0.0;
    let contact_friction = unpack_contact_friction(raw_w);
    var raw_vel = recover_raw_pbd_vel(v, inv_sub_dt);
    if nb_count > 0.0 {
        raw_vel = mix(raw_vel, nb_vel_sum / nb_count, 0.32);
    }
    if contact_friction > 0.0 {
        raw_vel = raw_vel * clamp(1.0 - contact_friction * 0.18, 0.65, 0.98);
    }
    let vel = clamp(raw_vel, vec3<f32>(-15.0), vec3<f32>(15.0));
    let support_flag = select(0.0, 1.0, has_contact);
    v.prev_or_vel = vec4<f32>(vel, support_flag);
    dst_verts[idx] = v;
}
"#;

pub(super) const CLOTH_PACK_GEOM_WGSL: &str = r#"
struct ClothSimNode {
    pos_inv_mass: vec4<f32>,
    prev_or_vel: vec4<f32>,
};

struct ClothPackUniforms {
    grid_stride: vec4<u32>,
};

@group(0) @binding(0) var<uniform> pack_u: ClothPackUniforms;
@group(0) @binding(1) var<storage, read> src_nodes: array<ClothSimNode>;
@group(0) @binding(2) var<storage, read_write> dst_texels: array<vec4<f32>>;

@compute @workgroup_size(64)
fn cs_pack_geom(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if idx >= pack_u.grid_stride.z {
        return;
    }
    let cols = pack_u.grid_stride.x;
    let row_stride = pack_u.grid_stride.w;
    let c = idx % cols;
    let r = idx / cols;
    let node = src_nodes[idx];
    dst_texels[r * row_stride + c] = vec4<f32>(node.pos_inv_mass.xyz, node.prev_or_vel.w);
}
"#;

pub(super) const CLOTH_RENDER_VS_WGSL: &str = r#"
const PI: f32 = 3.14159265359;

struct ClothDrawUniforms {
    view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    sun_dir_diffuse: vec4<f32>,
    sun_color_spec: vec4<f32>,
    ambient_rim: vec4<f32>,
    albedo_metallic: vec4<f32>,
    mat_fog: vec4<f32>,
    fog_color: vec4<f32>,
    grid_subdiv: vec4<u32>,
};

@group(0) @binding(0) var<uniform> u: ClothDrawUniforms;
@group(0) @binding(1) var geom_tex: texture_2d<f32>;

struct VertOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) uv_tint: vec3<f32>,
};

fn catmull_weights(t: f32) -> vec4<f32> {
    let t2 = t * t;
    let t3 = t2 * t;
    return 0.5 * vec4<f32>(
        -t + 2.0 * t2 - t3,
        2.0 - 5.0 * t2 + 3.0 * t3,
        t + 4.0 * t2 - 3.0 * t3,
        -t2 + t3,
    );
}

fn catmull_deriv_weights(t: f32) -> vec4<f32> {
    let t2 = t * t;
    return 0.5 * vec4<f32>(
        -1.0 + 4.0 * t - 3.0 * t2,
        -10.0 * t + 9.0 * t2,
        1.0 + 8.0 * t - 9.0 * t2,
        -2.0 * t + 3.0 * t2,
    );
}

fn load_row_extrap_x(gx: i32, cy: i32, cols: i32) -> vec3<f32> {
    if gx < 0 {
        let p0 = textureLoad(geom_tex, vec2<i32>(0, cy), 0).xyz;
        let p1 = textureLoad(geom_tex, vec2<i32>(1, cy), 0).xyz;
        return 2.0 * p0 - p1;
    }
    if gx >= cols {
        let pn1 = textureLoad(geom_tex, vec2<i32>(cols - 1, cy), 0).xyz;
        let pn2 = textureLoad(geom_tex, vec2<i32>(cols - 2, cy), 0).xyz;
        return 2.0 * pn1 - pn2;
    }
    return textureLoad(geom_tex, vec2<i32>(gx, cy), 0).xyz;
}

fn load_control_extrap(gx: i32, gy: i32, cols: i32, rows: i32) -> vec3<f32> {
    if gy < 0 {
        return 2.0 * load_row_extrap_x(gx, 0, cols) - load_row_extrap_x(gx, 1, cols);
    }
    if gy >= rows {
        return 2.0 * load_row_extrap_x(gx, rows - 1, cols)
            - load_row_extrap_x(gx, rows - 2, cols);
    }
    return load_row_extrap_x(gx, gy, cols);
}

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VertOut {
    let cols_u = u.grid_subdiv.x;
    let rows_u = u.grid_subdiv.y;
    let subdiv = max(u.grid_subdiv.z, 1u);
    let render_cols = u.grid_subdiv.w;
    let render_rows = (rows_u - 1u) * subdiv + 1u;

    let rc = vid % render_cols;
    let rr = min(vid / render_cols, render_rows - 1u);

    let cols = i32(cols_u);
    let rows = i32(rows_u);
    let rem_x = rc % subdiv;
    let rem_y = rr % subdiv;

    var world_pos: vec3<f32>;
    var world_normal: vec3<f32>;

    if rem_x == 0u && rem_y == 0u {
        // Exact Catmull-Rom knot evaluation: 5 texture loads instead of 16, zero bicubic math.
        let gx = i32(rc / subdiv);
        let gy = i32(rr / subdiv);
        world_pos = textureLoad(geom_tex, vec2<i32>(gx, gy), 0).xyz;
        let pl = load_row_extrap_x(gx - 1, gy, cols);
        let pr = load_row_extrap_x(gx + 1, gy, cols);
        let pu = load_control_extrap(gx, gy - 1, cols, rows);
        let pd = load_control_extrap(gx, gy + 1, cols, rows);
        let n_raw = cross(pd - pu, pr - pl);
        let n_len2 = dot(n_raw, n_raw);
        world_normal = select(
            vec3<f32>(0.0, 0.0, 1.0),
            n_raw * inverseSqrt(max(n_len2, 1e-20)),
            n_len2 > 1e-16,
        );
    } else {
        let cell_x = min(rc / subdiv, cols_u - 2u);
        let cell_y = min(rr / subdiv, rows_u - 2u);
        let inv_sub = 1.0 / f32(subdiv);
        let fx = f32(rc - cell_x * subdiv) * inv_sub;
        let fy = f32(rr - cell_y * subdiv) * inv_sub;

        let ix = i32(cell_x);
        let iy = i32(cell_y);

        let t00 = textureLoad(geom_tex, vec2<i32>(ix, iy), 0);
        let t10 = textureLoad(geom_tex, vec2<i32>(ix + 1, iy), 0);
        let t01 = textureLoad(geom_tex, vec2<i32>(ix, iy + 1), 0);
        let t11 = textureLoad(geom_tex, vec2<i32>(ix + 1, iy + 1), 0);

        var q00: vec3<f32>;
        var q10: vec3<f32>;
        var q20: vec3<f32>;
        var q30: vec3<f32>;
        var q01: vec3<f32>;
        var q31: vec3<f32>;
        var q02: vec3<f32>;
        var q32: vec3<f32>;
        var q03: vec3<f32>;
        var q13: vec3<f32>;
        var q23: vec3<f32>;
        var q33: vec3<f32>;
        let q11 = t00.xyz;
        let q21 = t10.xyz;
        let q12 = t01.xyz;
        let q22 = t11.xyz;

        if ix >= 1 && (ix + 2) < cols && iy >= 1 && (iy + 2) < rows {
            q00 = textureLoad(geom_tex, vec2<i32>(ix - 1, iy - 1), 0).xyz;
            q10 = textureLoad(geom_tex, vec2<i32>(ix, iy - 1), 0).xyz;
            q20 = textureLoad(geom_tex, vec2<i32>(ix + 1, iy - 1), 0).xyz;
            q30 = textureLoad(geom_tex, vec2<i32>(ix + 2, iy - 1), 0).xyz;
            q01 = textureLoad(geom_tex, vec2<i32>(ix - 1, iy), 0).xyz;
            q31 = textureLoad(geom_tex, vec2<i32>(ix + 2, iy), 0).xyz;
            q02 = textureLoad(geom_tex, vec2<i32>(ix - 1, iy + 1), 0).xyz;
            q32 = textureLoad(geom_tex, vec2<i32>(ix + 2, iy + 1), 0).xyz;
            q03 = textureLoad(geom_tex, vec2<i32>(ix - 1, iy + 2), 0).xyz;
            q13 = textureLoad(geom_tex, vec2<i32>(ix, iy + 2), 0).xyz;
            q23 = textureLoad(geom_tex, vec2<i32>(ix + 1, iy + 2), 0).xyz;
            q33 = textureLoad(geom_tex, vec2<i32>(ix + 2, iy + 2), 0).xyz;
        } else {
            q00 = load_control_extrap(ix - 1, iy - 1, cols, rows);
            q10 = load_control_extrap(ix, iy - 1, cols, rows);
            q20 = load_control_extrap(ix + 1, iy - 1, cols, rows);
            q30 = load_control_extrap(ix + 2, iy - 1, cols, rows);
            q01 = load_row_extrap_x(ix - 1, iy, cols);
            q31 = load_row_extrap_x(ix + 2, iy, cols);
            q02 = load_row_extrap_x(ix - 1, iy + 1, cols);
            q32 = load_row_extrap_x(ix + 2, iy + 1, cols);
            q03 = load_control_extrap(ix - 1, iy + 2, cols, rows);
            q13 = load_control_extrap(ix, iy + 2, cols, rows);
            q23 = load_control_extrap(ix + 1, iy + 2, cols, rows);
            q33 = load_control_extrap(ix + 2, iy + 2, cols, rows);
        }

        let wx = catmull_weights(fx);
        let dwx = catmull_deriv_weights(fx);
        let wy = catmull_weights(fy);
        let dwy = catmull_deriv_weights(fy);

        let row0 = wx.x * q00 + wx.y * q10 + wx.z * q20 + wx.w * q30;
        let row1 = wx.x * q01 + wx.y * q11 + wx.z * q21 + wx.w * q31;
        let row2 = wx.x * q02 + wx.y * q12 + wx.z * q22 + wx.w * q32;
        let row3 = wx.x * q03 + wx.y * q13 + wx.z * q23 + wx.w * q33;

        let drow0 = dwx.x * q00 + dwx.y * q10 + dwx.z * q20 + dwx.w * q30;
        let drow1 = dwx.x * q01 + dwx.y * q11 + dwx.z * q21 + dwx.w * q31;
        let drow2 = dwx.x * q02 + dwx.y * q12 + dwx.z * q22 + dwx.w * q32;
        let drow3 = dwx.x * q03 + dwx.y * q13 + dwx.z * q23 + dwx.w * q33;

        let p_cubic = wy.x * row0 + wy.y * row1 + wy.z * row2 + wy.w * row3;
        let dp_du = wy.x * drow0 + wy.y * drow1 + wy.z * drow2 + wy.w * drow3;
        let dp_dv = dwy.x * row0 + dwy.y * row1 + dwy.z * row2 + dwy.w * row3;

        let n_raw = cross(dp_dv, dp_du);
        let n_len2 = dot(n_raw, n_raw);
        world_normal = select(
            vec3<f32>(0.0, 0.0, 1.0),
            n_raw * inverseSqrt(max(n_len2, 1e-20)),
            n_len2 > 1e-16,
        );

        let p_bilinear = mix(mix(q11, q21, fx), mix(q12, q22, fx), fy);
        let c00 = select(0.0, 1.0, t00.w > 0.5);
        let c10 = select(0.0, 1.0, t10.w > 0.5);
        let c01 = select(0.0, 1.0, t01.w > 0.5);
        let c11 = select(0.0, 1.0, t11.w > 0.5);
        let contact_bilin = mix(mix(c00, c10, fx), mix(c01, c11, fx), fy);
        let contact_t = clamp(contact_bilin * 16.0, 0.0, 1.0);
        world_pos = mix(p_cubic, p_bilinear, contact_t);
    }

    let u_uv = f32(rc) / f32(max(render_cols - 1u, 1u));
    let v_uv = f32(rr) / f32(max(render_rows - 1u, 1u));
    let border = clamp(min(min(u_uv, 1.0 - u_uv), min(v_uv, 1.0 - v_uv)) * 14.0, 0.0, 1.0);
    let tint = 0.88 + 0.12 * border;

    var out: VertOut;
    out.clip_pos = u.view_proj * vec4<f32>(world_pos, 1.0);
    out.world_pos = world_pos;
    out.world_normal = world_normal;
    out.uv_tint = vec3<f32>(u_uv, v_uv, tint);
    return out;
}
"#;

pub(super) const CLOTH_RENDER_FS_F32_WGSL: &str = r#"
fn d_ggx(ndoth: f32, alpha: f32) -> f32 {
    let a2 = alpha * alpha;
    let denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
    return a2 / max(PI * denom * denom, 1e-5);
}

fn g_schlick_ggx(ndotv: f32, roughness: f32) -> f32 {
    let r = roughness + 1.0;
    let k = (r * r) * 0.125;
    return ndotv / max(ndotv * (1.0 - k) + k, 1e-5);
}

fn g_smith(ndotv: f32, ndotl: f32, roughness: f32) -> f32 {
    return g_schlick_ggx(ndotv, roughness) * g_schlick_ggx(ndotl, roughness);
}

fn f_schlick(cos_theta: f32, f0: vec3<f32>) -> vec3<f32> {
    let x = clamp(1.0 - cos_theta, 0.0, 1.0);
    let x2 = x * x;
    return f0 + (vec3<f32>(1.0) - f0) * (x2 * x2 * x);
}

@fragment
fn fs_main(in: VertOut, @builtin(front_facing) front_facing: bool) -> @location(0) vec4<f32> {
    let n_len2 = dot(in.world_normal, in.world_normal);
    let raw_n = select(
        vec3<f32>(0.0, 0.0, 1.0),
        in.world_normal * inverseSqrt(max(n_len2, 1e-16)),
        n_len2 > 1e-8,
    );
    let n = select(-raw_n, raw_n, front_facing);
    let to_cam = u.camera_pos.xyz - in.world_pos;
    let cam_d2 = dot(to_cam, to_cam);
    let inv_cam_d = inverseSqrt(max(cam_d2, 1e-12));
    let v = to_cam * inv_cam_d;
    let l = u.sun_dir_diffuse.xyz;
    let h = normalize(v + l);

    let ndotv = max(dot(n, v), 1e-4);
    let ndotl = max(dot(n, l), 0.0);
    let ndoth = max(dot(n, h), 0.0);
    let vdoth = max(dot(v, h), 0.0);

    let weave = 0.96 + 0.04 * sin(in.uv_tint.x * 96.0) * sin(in.uv_tint.y * 96.0);
    let albedo = u.albedo_metallic.rgb * (in.uv_tint.z * weave);
    let metallic = clamp(u.albedo_metallic.w, 0.0, 1.0);
    let roughness = clamp(u.mat_fog.x, 0.04, 1.0);
    let f0 = mix(vec3<f32>(0.045), albedo, metallic);

    let alpha = max(roughness * roughness, 0.002);
    let d = d_ggx(ndoth, alpha);
    let g = g_smith(ndotv, ndotl, roughness);
    let f = f_schlick(vdoth, f0);
    let spec = (d * g * f) / max(4.0 * ndotv * ndotl, 1e-4) * u.sun_color_spec.w;
    let kd = (vec3<f32>(1.0) - f) * (1.0 - metallic);

    let key_radiance = u.sun_color_spec.rgb * (u.sun_dir_diffuse.w * 2.2);
    let direct = (kd * albedo * (1.0 / PI) + spec) * key_radiance * ndotl;

    let hemi_t = n.y * 0.5 + 0.5;
    let ambient = albedo * u.ambient_rim.rgb * mix(0.55, 1.15, hemi_t);
    let omv = 1.0 - ndotv;
    let sheen = (omv * omv * omv) * u.ambient_rim.w * mix(albedo, vec3<f32>(0.78, 0.88, 1.0), 0.45);

    var color = ambient + direct + sheen;
    color = color / (vec3<f32>(1.0) + color * 0.35);

    if u.mat_fog.z > 1e-4 {
        let dist = cam_d2 * inv_cam_d;
        let fog_t = clamp((dist - u.mat_fog.y) / u.mat_fog.z, 0.0, 1.0);
        color = mix(color, u.fog_color.rgb, fog_t);
    }

    //@hook:    return vec4<f32>(_relic_hook(color, in.world_pos), 1.0);
    return vec4<f32>(color, 1.0); //@nohook
}

/// TAA reactive mask: every pixel the cloth covers.
@fragment
fn fs_mask(in: VertOut) -> @location(0) vec4<f32> {
    return vec4<f32>(1.0);
}
"#;

pub(super) const CLOTH_RENDER_FS_F16_WGSL: &str = r#"
fn d_ggx_h(ndoth: f16, alpha: f16) -> f16 {
    let a2 = alpha * alpha;
    let denom = ndoth * ndoth * (a2 - 1.0h) + 1.0h;
    return a2 / max(3.14159h * denom * denom, 1e-4h);
}

fn g_schlick_ggx_h(ndotv: f16, roughness: f16) -> f16 {
    let r = roughness + 1.0h;
    let k = (r * r) * 0.125h;
    return ndotv / max(ndotv * (1.0h - k) + k, 1e-4h);
}

fn f_schlick_h(cos_theta: f16, f0: vec3<f16>) -> vec3<f16> {
    let x = clamp(1.0h - cos_theta, 0.0h, 1.0h);
    let x2 = x * x;
    return f0 + (vec3<f16>(1.0h) - f0) * (x2 * x2 * x);
}

@fragment
fn fs_main(in: VertOut, @builtin(front_facing) front_facing: bool) -> @location(0) vec4<f32> {
    let n_len2 = dot(in.world_normal, in.world_normal);
    let raw_n = select(
        vec3<f32>(0.0, 0.0, 1.0),
        in.world_normal * inverseSqrt(max(n_len2, 1e-16)),
        n_len2 > 1e-8,
    );
    let n = vec3<f16>(select(-raw_n, raw_n, front_facing));
    let to_cam = u.camera_pos.xyz - in.world_pos;
    let cam_d2 = dot(to_cam, to_cam);
    let inv_cam_d = inverseSqrt(max(cam_d2, 1e-12));
    let v = vec3<f16>(to_cam * inv_cam_d);
    let l = vec3<f16>(u.sun_dir_diffuse.xyz);
    let h = normalize(v + l);

    let ndotv = max(dot(n, v), 1e-3h);
    let ndotl = max(dot(n, l), 0.0h);
    let ndoth = max(dot(n, h), 0.0h);
    let vdoth = max(dot(v, h), 0.0h);

    let weave = f16(0.96 + 0.04 * sin(in.uv_tint.x * 96.0) * sin(in.uv_tint.y * 96.0));
    let albedo = vec3<f16>(u.albedo_metallic.rgb) * (f16(in.uv_tint.z) * weave);
    let metallic = clamp(f16(u.albedo_metallic.w), 0.0h, 1.0h);
    let roughness = clamp(f16(u.mat_fog.x), 0.04h, 1.0h);
    let f0 = mix(vec3<f16>(0.045h), albedo, metallic);

    let alpha = max(roughness * roughness, 0.002h);
    let d = d_ggx_h(ndoth, alpha);
    let g = g_schlick_ggx_h(ndotv, roughness) * g_schlick_ggx_h(ndotl, roughness);
    let f = f_schlick_h(vdoth, f0);
    let spec = (d * g * f) / max(4.0h * ndotv * ndotl, 1e-3h) * f16(u.sun_color_spec.w);
    let kd = (vec3<f16>(1.0h) - f) * (1.0h - metallic);

    let key_radiance = vec3<f16>(u.sun_color_spec.rgb) * f16(u.sun_dir_diffuse.w * 2.2);
    let direct = (kd * albedo * 0.31831h + spec) * key_radiance * ndotl;

    let hemi_t = n.y * 0.5h + 0.5h;
    let ambient = albedo * vec3<f16>(u.ambient_rim.rgb) * mix(0.55h, 1.15h, hemi_t);
    let omv = 1.0h - ndotv;
    let sheen = (omv * omv * omv) * f16(u.ambient_rim.w) * mix(albedo, vec3<f16>(0.78h, 0.88h, 1.0h), 0.45h);

    var color = vec3<f32>(ambient + direct + sheen);
    color = color / (vec3<f32>(1.0) + color * 0.35);

    if u.mat_fog.z > 1e-4 {
        let dist = cam_d2 * inv_cam_d;
        let fog_t = clamp((dist - u.mat_fog.y) / u.mat_fog.z, 0.0, 1.0);
        color = mix(color, u.fog_color.rgb, fog_t);
    }

    //@hook:    return vec4<f32>(_relic_hook(color, in.world_pos), 1.0);
    return vec4<f32>(color, 1.0); //@nohook
}

/// TAA reactive mask: every pixel the cloth covers.
@fragment
fn fs_mask(in: VertOut) -> @location(0) vec4<f32> {
    return vec4<f32>(1.0);
}
"#;

pub(super) fn cloth_render_wgsl(shader_f16: bool) -> String {
    if shader_f16 {
        format!("enable f16;\n{CLOTH_RENDER_VS_WGSL}\n{CLOTH_RENDER_FS_F16_WGSL}")
    } else {
        format!("{CLOTH_RENDER_VS_WGSL}\n{CLOTH_RENDER_FS_F32_WGSL}")
    }
}
