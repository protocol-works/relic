//! Shared WGSL collider structs and `TriMesh` BVH / rigid-body primitive collision routines for
//! [`super::super::GpuParticleSystem`] and [`super::super::GpuSpringCloth`].

pub(in crate::compute) const COLLIDER_COMMON_STRUCTS_WGSL: &str = r#"
struct BvhNode {
    min_v: vec3<f32>,
    right_or_first: u32,
    max_v: vec3<f32>,
    tri_count: u32,
};

struct BvhTri {
    a_friction: vec4<f32>,
    b_restitution: vec4<f32>,
    c_pad: vec4<f32>,
    normal_pad: vec4<f32>,
};

struct GpuPrimitiveSlot {
    pos_kind: vec4<f32>,
    rot: vec4<f32>,
    extents_friction: vec4<f32>,
    lin_vel_rest: vec4<f32>,
    ang_vel_pad: vec4<f32>,
};

struct GpuPrimitiveBank {
    counts_pad: vec4<u32>,
    union_min: vec4<f32>,
    union_max: vec4<f32>,
    slots: array<GpuPrimitiveSlot, 128>,
};

struct CollideState {
    pos: vec3<f32>,
    vel: vec3<f32>,
    support_n: vec3<f32>,
    has_support: u32,
    hit_friction: f32,
};
"#;

pub(in crate::compute) const COLLIDER_COMMON_FUNCS_WGSL: &str = r#"
fn quat_rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

fn quat_rotate_inv(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let nq = -q.xyz;
    let t = 2.0 * cross(nq, v);
    return v + q.w * t + cross(nq, t);
}

fn aabb_overlap(a_min: vec3<f32>, a_max: vec3<f32>, b_min: vec3<f32>, b_max: vec3<f32>) -> bool {
    return a_min.x <= b_max.x && a_max.x >= b_min.x
        && a_min.y <= b_max.y && a_max.y >= b_min.y
        && a_min.z <= b_max.z && a_max.z >= b_min.z;
}

fn closest_point_on_triangle(p: vec3<f32>, a: vec3<f32>, b: vec3<f32>, c: vec3<f32>) -> vec3<f32> {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = dot(ab, ap);
    let d2 = dot(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }

    let bp = p - b;
    let d3 = dot(ab, bp);
    let d4 = dot(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / max(d1 - d3, 1e-12);
        return a + ab * v;
    }

    let cp = p - c;
    let d5 = dot(ab, cp);
    let d6 = dot(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / max(d2 - d6, 1e-12);
        return a + ac * w;
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / max((d4 - d3) + (d5 - d6), 1e-12);
        return b + (c - b) * w;
    }

    let sum = va + vb + vc;
    if abs(sum) <= 1e-12 {
        return (a + b + c) * 0.33333334;
    }
    let inv = 1.0 / sum;
    return a + ab * (vb * inv) + ac * (vc * inv);
}

fn apply_contact_velocity(
    vel: vec3<f32>,
    push_n: vec3<f32>,
    v_body: vec3<f32>,
    friction: f32,
    restitution: f32,
    is_cloth: bool,
) -> vec3<f32> {
    let v_rel = vel - v_body;
    let vn = dot(v_rel, push_n);
    if vn >= 0.0 {
        return vel;
    }
    let v_t = v_rel - push_n * vn;
    let damp_t = clamp(1.0 - friction * 0.40, 0.20, 0.96);
    let eff_rest = select(max(0.45, restitution), 0.05 * restitution, is_cloth);
    return v_body + v_t * damp_t - push_n * (vn * eff_rest);
}

fn pick_box_interior_face(
    local_p: vec3<f32>,
    ext: vec3<f32>,
    skin: f32,
    rot: vec4<f32>,
    constrain_support: bool,
    support_n: vec3<f32>,
) -> vec4<f32> {
    let dirs = array<vec3<f32>, 6>(
        vec3<f32>(1.0, 0.0, 0.0),
        vec3<f32>(-1.0, 0.0, 0.0),
        vec3<f32>(0.0, 1.0, 0.0),
        vec3<f32>(0.0, -1.0, 0.0),
        vec3<f32>(0.0, 0.0, 1.0),
        vec3<f32>(0.0, 0.0, -1.0),
    );
    let pens = array<f32, 6>(
        (ext.x + skin) - local_p.x,
        (ext.x + skin) + local_p.x,
        (ext.y + skin) - local_p.y,
        (ext.y + skin) + local_p.y,
        (ext.z + skin) - local_p.z,
        (ext.z + skin) + local_p.z,
    );
    var best_n = vec3<f32>(0.0, 1.0, 0.0);
    var best_pen = 1e9;
    for (var fi: u32 = 0u; fi < 6u; fi = fi + 1u) {
        let ln = dirs[fi];
        let wn = quat_rotate(rot, ln);
        if constrain_support && dot(wn, support_n) < -0.1 {
            continue;
        }
        let pen = max(pens[fi], 0.0);
        if pen < best_pen {
            best_pen = pen;
            best_n = ln;
        }
    }
    return vec4<f32>(best_n, best_pen);
}

fn probe_slot_cloth_support(
    si: u32,
    pos: vec3<f32>,
    probe_skin: f32,
    t_back_1: f32,
    out_n: ptr<function, vec3<f32>>,
) -> bool {
    let s_pos_kind = colliders.slots[si].pos_kind;
    let s_lin_vel = colliders.slots[si].lin_vel_rest.xyz;
    let s_p1 = s_pos_kind.xyz - s_lin_vel * t_back_1;
    let s_bound_r = colliders.slots[si].ang_vel_pad.w + probe_skin;
    let s_delta = pos - s_p1;
    if dot(s_delta, s_delta) >= s_bound_r * s_bound_r {
        return false;
    }
    let s_kind = u32(s_pos_kind.w + 0.5);
    let s_rot = colliders.slots[si].rot;
    let s_ext = colliders.slots[si].extents_friction.xyz;
    if s_kind == 2u {
        let lp = quat_rotate_inv(s_rot, s_delta);
        let he_p = s_ext + vec3<f32>(probe_skin);
        if abs(lp.x) < he_p.x && abs(lp.y) < he_p.y && abs(lp.z) < he_p.z {
            let cl = clamp(lp, -s_ext, s_ext);
            let dl = lp - cl;
            let d2 = dot(dl, dl);
            if d2 > 1e-10 && d2 < probe_skin * probe_skin {
                let wn = quat_rotate(s_rot, dl * inverseSqrt(d2));
                if wn.y > 0.35 {
                    *out_n = wn;
                    return true;
                }
            }
        }
    } else if s_kind == 1u {
        let r_p = s_ext.x + probe_skin;
        let d2 = dot(s_delta, s_delta);
        if d2 > 1e-10 && d2 < r_p * r_p {
            let wn = s_delta * inverseSqrt(d2);
            if wn.y > 0.35 {
                *out_n = wn;
                return true;
            }
        }
    } else if s_kind == 3u {
        let lp = quat_rotate_inv(s_rot, s_delta);
        let seg_pt = vec3<f32>(0.0, clamp(lp.y, -s_ext.y, s_ext.y), 0.0);
        let dl = lp - seg_pt;
        let r_p = s_ext.x + probe_skin;
        let d2 = dot(dl, dl);
        if d2 > 1e-10 && d2 < r_p * r_p {
            let wn = quat_rotate(s_rot, dl * inverseSqrt(d2));
            if wn.y > 0.35 {
                *out_n = wn;
                return true;
            }
        }
    }
    return false;
}

fn resolve_single_primitive_swept(
    i: u32,
    in_state: CollideState,
    skin: f32,
    is_cloth: bool,
    t_back_0: f32,
    t_back_1: f32,
) -> CollideState {
    var pos = in_state.pos;
    var vel = in_state.vel;
    var support_n = in_state.support_n;
    var has_support = in_state.has_support;
    var hit_f = in_state.hit_friction;

    let pos_kind = colliders.slots[i].pos_kind;
    let lin_vel_rest = colliders.slots[i].lin_vel_rest;
    let ang_vel_bound = colliders.slots[i].ang_vel_pad;
    let end_pos = pos_kind.xyz;
    let lin_vel = lin_vel_rest.xyz;

    let body_p0 = end_pos - lin_vel * t_back_0;
    let body_p1 = end_pos - lin_vel * t_back_1;
    let bound_r = ang_vel_bound.w + skin;
    let seg_min = min(body_p0, body_p1) - vec3<f32>(bound_r);
    let seg_max = max(body_p0, body_p1) + vec3<f32>(bound_r);
    if pos.x < seg_min.x || pos.y < seg_min.y || pos.z < seg_min.z
        || pos.x > seg_max.x || pos.y > seg_max.y || pos.z > seg_max.z
    {
        return CollideState(pos, vel, support_n, has_support, hit_f);
    }

    let kind = u32(pos_kind.w + 0.5);
    let rot = colliders.slots[i].rot;
    let ext_fric = colliders.slots[i].extents_friction;
    let ext = ext_fric.xyz;
    let friction = ext_fric.w;
    let rest = lin_vel_rest.w;
    let ang_vel = ang_vel_bound.xyz;

    if kind == 1u {
        let r = ext.x + skin;
        let ab = body_p1 - body_p0;
        let ab_len2 = dot(ab, ab);
        let t_seg = select(1.0, clamp(dot(pos - body_p0, ab) / ab_len2, 0.0, 1.0), ab_len2 > 1e-8);
        let seg_c = body_p0 + ab * t_seg;
        let diff_seg = pos - seg_c;
        let d2_seg = dot(diff_seg, diff_seg);
        if d2_seg < r * r {
            let pos_before = pos;
            let speed = length(lin_vel);
            let d_seg = sqrt(d2_seg);
            let fallback_n = select(
                vec3<f32>(0.0, 1.0, 0.0),
                lin_vel / max(speed, 1e-5),
                speed > 1e-3,
            );
            var push_n = select(fallback_n, diff_seg / max(d_seg, 1e-5), d_seg > 1e-5);
            if is_cloth && ab_len2 > 1e-8 && dot(pos - body_p1, ab) < 0.0 {
                let m = body_p0 - pos;
                let b_half = dot(m, ab);
                let c_quad = dot(m, m) - r * r;
                var t_hit = 0.0;
                if c_quad > 0.0 {
                    let disc = max(b_half * b_half - ab_len2 * c_quad, 0.0);
                    t_hit = clamp((-b_half - sqrt(disc)) / ab_len2, 0.0, 1.0);
                }
                let c_hit = body_p0 + ab * t_hit;
                let hit_vec = pos - c_hit;
                let hit_d = length(hit_vec);
                push_n = select(fallback_n, hit_vec / max(hit_d, 1e-5), hit_d > 1e-5);
                let normal_advance = max(dot(body_p1 - c_hit, push_n), 0.0);
                pos = c_hit + push_n * (r + normal_advance);
            } else {
                pos = seg_c + push_n * r;
            }

            let diff_end = pos - body_p1;
            let d2_end = dot(diff_end, diff_end);
            if d2_end < r * r {
                let d_end = sqrt(d2_end);
                let end_n = select(push_n, diff_end / max(d_end, 1e-5), d_end > 1e-5);
                pos = body_p1 + end_n * r;
                push_n = end_n;
            }

            if is_cloth && has_support != 0u && dot(push_n, support_n) < -0.1 {
                let slide = push_n - support_n * dot(push_n, support_n);
                let slide_len = length(slide);
                if slide_len > 1e-4 {
                    push_n = slide / slide_len;
                    let pen = max(r - d_seg, 0.0);
                    pos = pos_before + push_n * min(pen, 0.045);
                } else {
                    pos = pos_before;
                }
            } else if is_cloth && has_support == 0u && push_n.y > 0.35 {
                support_n = push_n;
                has_support = 1u;
            }

            let v_body = lin_vel + cross(ang_vel, pos - body_p1);
            vel = apply_contact_velocity(vel, push_n, v_body, friction, rest, is_cloth);
            hit_f = max(hit_f, friction);
        }
    } else if kind == 2u {
        let sweep_vec = body_p1 - body_p0;
        let sweep_dist = length(sweep_vec);
        let min_he = min(ext.x, min(ext.y, ext.z)) + skin;
        let n_samples = select(
            1u,
            clamp(u32(ceil(sweep_dist / max(min_he, 0.04))), 1u, 4u),
            is_cloth && sweep_dist > min_he * 0.75,
        );
        for (var si: u32 = 1u; si <= n_samples; si = si + 1u) {
            let body_p = mix(body_p0, body_p1, f32(si) / f32(n_samples));
            let local_p = quat_rotate_inv(rot, pos - body_p);
            let he_skin = ext + vec3<f32>(skin);
            if abs(local_p.x) < he_skin.x && abs(local_p.y) < he_skin.y && abs(local_p.z) < he_skin.z {
                let closest = clamp(local_p, -ext, ext);
                let diff_local = local_p - closest;
                let d2 = dot(diff_local, diff_local);
                if d2 > 1e-10 {
                    if d2 < skin * skin {
                        let d = sqrt(d2);
                        let local_n = diff_local / d;
                        let push_n = quat_rotate(rot, local_n);
                        let push_vec = push_n * (skin - d);
                        if is_cloth && has_support != 0u && dot(push_n, support_n) < -0.1 {
                            let tangent_push = push_vec - support_n * min(dot(push_vec, support_n), 0.0);
                            pos = pos + tangent_push;
                        } else {
                            pos = pos + push_vec;
                            let v_body = lin_vel + cross(ang_vel, pos - body_p);
                            vel = apply_contact_velocity(vel, push_n, v_body, friction, rest, is_cloth);
                            if is_cloth && has_support == 0u && push_n.y > 0.35 {
                                support_n = push_n;
                                has_support = 1u;
                            }
                        }
                        hit_f = max(hit_f, friction);
                    }
                } else {
                    let face = pick_box_interior_face(
                        local_p,
                        ext,
                        skin,
                        rot,
                        is_cloth && has_support != 0u,
                        support_n,
                    );
                    let local_n = face.xyz;
                    let push_n = quat_rotate(rot, local_n);
                    let step_pen = select(face.w, min(face.w, 0.045), is_cloth);
                    pos = pos + push_n * step_pen;
                    let v_body = lin_vel + cross(ang_vel, pos - body_p);
                    vel = apply_contact_velocity(vel, push_n, v_body, friction, rest, is_cloth);
                    if is_cloth && has_support == 0u && push_n.y > 0.35 {
                        support_n = push_n;
                        has_support = 1u;
                    }
                    hit_f = max(hit_f, friction);
                }
            }
        }
    } else if kind == 3u {
        let r = ext.x + skin;
        let hh = ext.y;
        let sweep_vec = body_p1 - body_p0;
        let sweep_dist = length(sweep_vec);
        let n_samples = select(
            1u,
            clamp(u32(ceil(sweep_dist / max(r, 0.04))), 1u, 4u),
            is_cloth && sweep_dist > r * 0.75,
        );
        for (var si: u32 = 1u; si <= n_samples; si = si + 1u) {
            let body_p = mix(body_p0, body_p1, f32(si) / f32(n_samples));
            let local_p = quat_rotate_inv(rot, pos - body_p);
            let seg_pt = vec3<f32>(0.0, clamp(local_p.y, -hh, hh), 0.0);
            let diff_local = local_p - seg_pt;
            let d2 = dot(diff_local, diff_local);
            if d2 < r * r {
                let d = sqrt(d2);
                let local_n = select(vec3<f32>(1.0, 0.0, 0.0), diff_local / max(d, 1e-5), d > 1e-5);
                var push_n = quat_rotate(rot, local_n);
                let pen = r - d;
                if is_cloth && has_support != 0u && dot(push_n, support_n) < -0.1 {
                    let slide = push_n - support_n * dot(push_n, support_n);
                    let slide_len = length(slide);
                    if slide_len > 1e-4 {
                        push_n = slide / slide_len;
                        pos = pos + push_n * min(pen, 0.045);
                    }
                } else {
                    let resolved_local = seg_pt + local_n * r;
                    pos = body_p + quat_rotate(rot, resolved_local);
                    if is_cloth && has_support == 0u && push_n.y > 0.35 {
                        support_n = push_n;
                        has_support = 1u;
                    }
                }
                let v_body = lin_vel + cross(ang_vel, pos - body_p);
                vel = apply_contact_velocity(vel, push_n, v_body, friction, rest, is_cloth);
                hit_f = max(hit_f, friction);
            }
        }
    }
    return CollideState(pos, vel, support_n, has_support, hit_f);
}

fn resolve_collider_primitives_swept(
    prev_pos: vec3<f32>,
    in_state: CollideState,
    skin: f32,
    is_cloth: bool,
    alpha_0: f32,
    alpha_1: f32,
    frame_dt: f32,
    sub_dt: f32,
) -> CollideState {
    var state = in_state;
    let prim_count = colliders.counts_pad.x;
    if prim_count == 0u {
        return state;
    }

    let u_min = colliders.union_min.xyz - vec3<f32>(skin);
    let u_max = colliders.union_max.xyz + vec3<f32>(skin);
    if state.pos.x < u_min.x || state.pos.y < u_min.y || state.pos.z < u_min.z
        || state.pos.x > u_max.x || state.pos.y > u_max.y || state.pos.z > u_max.z
    {
        return state;
    }

    let t_back_0 = (1.0 - alpha_0) * frame_dt;
    let t_back_1 = (1.0 - alpha_1) * frame_dt;
    if is_cloth && state.has_support == 0u {
        let probe_skin = skin * 1.35;
        var sup_n = vec3<f32>(0.0);
        for (var si: u32 = 0u; si < prim_count; si = si + 1u) {
            if probe_slot_cloth_support(si, state.pos, probe_skin, t_back_1, &sup_n) {
                state.support_n = sup_n;
                state.has_support = 1u;
                break;
            }
        }
    }

    for (var i: u32 = 0u; i < prim_count; i = i + 1u) {
        state = resolve_single_primitive_swept(i, state, skin, is_cloth, t_back_0, t_back_1);
    }
    return state;
}

fn prim_substep_mask_64(
    q_min: vec3<f32>,
    q_max: vec3<f32>,
    probe_skin: f32,
    alpha_0: f32,
    alpha_1: f32,
    frame_dt: f32,
) -> vec2<u32> {
    let prim_count = min(colliders.counts_pad.x, 64u);
    if prim_count == 0u {
        return vec2<u32>(0u, 0u);
    }
    let u_min = colliders.union_min.xyz - vec3<f32>(probe_skin);
    let u_max = colliders.union_max.xyz + vec3<f32>(probe_skin);
    if !aabb_overlap(u_min, u_max, q_min, q_max) {
        return vec2<u32>(0u, 0u);
    }
    let t_back_0 = (1.0 - alpha_0) * frame_dt;
    let t_back_1 = (1.0 - alpha_1) * frame_dt;
    var lo: u32 = 0u;
    var hi: u32 = 0u;
    for (var i: u32 = 0u; i < prim_count; i = i + 1u) {
        let end_pos = colliders.slots[i].pos_kind.xyz;
        let lin_vel = colliders.slots[i].lin_vel_rest.xyz;
        let bound_r = colliders.slots[i].ang_vel_pad.w + probe_skin;
        let p0 = end_pos - lin_vel * t_back_0;
        let p1 = end_pos - lin_vel * t_back_1;
        let s_min = min(p0, p1) - vec3<f32>(bound_r);
        let s_max = max(p0, p1) + vec3<f32>(bound_r);
        if aabb_overlap(s_min, s_max, q_min, q_max) {
            if i < 32u {
                lo = lo | (1u << i);
            } else {
                hi = hi | (1u << (i - 32u));
            }
        }
    }
    return vec2<u32>(lo, hi);
}

fn resolve_collider_primitives_swept_masked(
    in_state: CollideState,
    skin: f32,
    alpha_0: f32,
    alpha_1: f32,
    frame_dt: f32,
    mask: vec2<u32>,
) -> CollideState {
    if (mask.x | mask.y) == 0u {
        return in_state;
    }
    var state = in_state;
    let u_min = colliders.union_min.xyz - vec3<f32>(skin);
    let u_max = colliders.union_max.xyz + vec3<f32>(skin);
    if state.pos.x < u_min.x || state.pos.y < u_min.y || state.pos.z < u_min.z
        || state.pos.x > u_max.x || state.pos.y > u_max.y || state.pos.z > u_max.z
    {
        return state;
    }

    let t_back_0 = (1.0 - alpha_0) * frame_dt;
    let t_back_1 = (1.0 - alpha_1) * frame_dt;
    if state.has_support == 0u {
        let probe_skin = skin * 1.35;
        var sup_n = vec3<f32>(0.0);
        var m0 = mask.x;
        while m0 != 0u {
            let b = countTrailingZeros(m0);
            m0 = m0 & (m0 - 1u);
            if probe_slot_cloth_support(b, state.pos, probe_skin, t_back_1, &sup_n) {
                state.support_n = sup_n;
                state.has_support = 1u;
                break;
            }
        }
        if state.has_support == 0u {
            var m1 = mask.y;
            while m1 != 0u {
                let b = countTrailingZeros(m1);
                m1 = m1 & (m1 - 1u);
                if probe_slot_cloth_support(b + 32u, state.pos, probe_skin, t_back_1, &sup_n) {
                    state.support_n = sup_n;
                    state.has_support = 1u;
                    break;
                }
            }
        }
    }

    var r0 = mask.x;
    while r0 != 0u {
        let b = countTrailingZeros(r0);
        r0 = r0 & (r0 - 1u);
        state = resolve_single_primitive_swept(b, state, skin, true, t_back_0, t_back_1);
    }
    var r1 = mask.y;
    while r1 != 0u {
        let b = countTrailingZeros(r1);
        r1 = r1 & (r1 - 1u);
        state = resolve_single_primitive_swept(b + 32u, state, skin, true, t_back_0, t_back_1);
    }
    return state;
}

fn resolve_collider_primitives_point(
    in_pos: vec3<f32>,
    in_vel: vec3<f32>,
    skin: f32,
) -> CollideState {
    var pos = in_pos;
    var vel = in_vel;
    let prim_count = colliders.counts_pad.x;
    if prim_count == 0u {
        return CollideState(pos, vel, vec3<f32>(0.0), 0u, 0.0);
    }
    let u_min = colliders.union_min.xyz - vec3<f32>(skin);
    let u_max = colliders.union_max.xyz + vec3<f32>(skin);
    if pos.x < u_min.x || pos.y < u_min.y || pos.z < u_min.z
        || pos.x > u_max.x || pos.y > u_max.y || pos.z > u_max.z
    {
        return CollideState(pos, vel, vec3<f32>(0.0), 0u, 0.0);
    }

    for (var i: u32 = 0u; i < prim_count; i = i + 1u) {
        let pos_kind = colliders.slots[i].pos_kind;
        let ang_vel_bound = colliders.slots[i].ang_vel_pad;
        let body_p = pos_kind.xyz;
        let bound_r = ang_vel_bound.w + skin;
        let delta = pos - body_p;
        if abs(delta.x) >= bound_r || abs(delta.y) >= bound_r || abs(delta.z) >= bound_r {
            continue;
        }
        let d2_center = dot(delta, delta);
        if d2_center >= bound_r * bound_r {
            continue;
        }

        let kind = u32(pos_kind.w + 0.5);
        let ext_fric = colliders.slots[i].extents_friction;
        let ext = ext_fric.xyz;
        let friction = ext_fric.w;
        let lin_vel_rest = colliders.slots[i].lin_vel_rest;
        let lin_vel = lin_vel_rest.xyz;
        let rest = lin_vel_rest.w;
        let ang_vel = ang_vel_bound.xyz;

        if kind == 1u {
            let r = ext.x + skin;
            if d2_center < r * r {
                let d = sqrt(d2_center);
                let push_n = select(vec3<f32>(0.0, 1.0, 0.0), delta / max(d, 1e-5), d > 1e-5);
                pos = body_p + push_n * r;
                let v_body = lin_vel + cross(ang_vel, pos - body_p);
                vel = apply_contact_velocity(vel, push_n, v_body, friction, rest, false);
            }
        } else if kind == 2u {
            let rot = colliders.slots[i].rot;
            let local_p = quat_rotate_inv(rot, delta);
            let he_skin = ext + vec3<f32>(skin);
            if abs(local_p.x) < he_skin.x && abs(local_p.y) < he_skin.y && abs(local_p.z) < he_skin.z {
                let closest = clamp(local_p, -ext, ext);
                let diff_local = local_p - closest;
                let d2 = dot(diff_local, diff_local);
                if d2 > 1e-10 {
                    if d2 < skin * skin {
                        let d = sqrt(d2);
                        let push_n = quat_rotate(rot, diff_local / d);
                        pos = pos + push_n * (skin - d);
                        let v_body = lin_vel + cross(ang_vel, pos - body_p);
                        vel = apply_contact_velocity(vel, push_n, v_body, friction, rest, false);
                    }
                } else {
                    let face = pick_box_interior_face(local_p, ext, skin, rot, false, vec3<f32>(0.0));
                    let push_n = quat_rotate(rot, face.xyz);
                    pos = pos + push_n * face.w;
                    let v_body = lin_vel + cross(ang_vel, pos - body_p);
                    vel = apply_contact_velocity(vel, push_n, v_body, friction, rest, false);
                }
            }
        } else if kind == 3u {
            let rot = colliders.slots[i].rot;
            let r = ext.x + skin;
            let local_p = quat_rotate_inv(rot, delta);
            let seg_pt = vec3<f32>(0.0, clamp(local_p.y, -ext.y, ext.y), 0.0);
            let diff_local = local_p - seg_pt;
            let d2 = dot(diff_local, diff_local);
            if d2 < r * r {
                let d = sqrt(d2);
                let local_n = select(vec3<f32>(1.0, 0.0, 0.0), diff_local / max(d, 1e-5), d > 1e-5);
                let push_n = quat_rotate(rot, local_n);
                pos = body_p + quat_rotate(rot, seg_pt + local_n * r);
                let v_body = lin_vel + cross(ang_vel, pos - body_p);
                vel = apply_contact_velocity(vel, push_n, v_body, friction, rest, false);
            }
        }
    }
    return CollideState(pos, vel, vec3<f32>(0.0), 0u, 0.0);
}

fn resolve_collider_primitives(in_state: CollideState, skin: f32, is_cloth: bool) -> CollideState {
    if !is_cloth {
        return resolve_collider_primitives_point(in_state.pos, in_state.vel, skin);
    }
    return resolve_collider_primitives_swept(in_state.pos, in_state, skin, true, 1.0, 1.0, 0.0, 0.0);
}

fn bvh_any_leaf_overlaps(q_min: vec3<f32>, q_max: vec3<f32>) -> bool {
    let node_count = colliders.counts_pad.y;
    let total_tris = colliders.counts_pad.z;
    if node_count == 0u || total_tris == 0u {
        return false;
    }
    let root = bvh_nodes[0u];
    if !aabb_overlap(root.min_v, root.max_v, q_min, q_max) {
        return false;
    }
    var stack: array<u32, 24>;
    stack[0] = 0u;
    var sp: u32 = 1u;
    var iter: u32 = 0u;
    while sp > 0u && iter < 256u {
        iter = iter + 1u;
        sp = sp - 1u;
        let node_idx = stack[sp];
        if node_idx >= node_count {
            continue;
        }
        let node = bvh_nodes[node_idx];
        if node.tri_count > 0u {
            let first = node.right_or_first;
            let end = min(first + node.tri_count, total_tris);
            for (var ti: u32 = first; ti < end; ti = ti + 1u) {
                let tri = bvh_tris[ti];
                let a = tri.a_friction.xyz;
                let b = tri.b_restitution.xyz;
                let c = tri.c_pad.xyz;
                if aabb_overlap(min(a, min(b, c)), max(a, max(b, c)), q_min, q_max) {
                    return true;
                }
            }
        } else {
            let left_idx = node_idx + 1u;
            let right_idx = node.right_or_first;
            if right_idx < node_count && sp < 24u {
                let rn = bvh_nodes[right_idx];
                if aabb_overlap(rn.min_v, rn.max_v, q_min, q_max) {
                    stack[sp] = right_idx;
                    sp = sp + 1u;
                }
            }
            if left_idx < node_count && sp < 24u {
                let ln = bvh_nodes[left_idx];
                if aabb_overlap(ln.min_v, ln.max_v, q_min, q_max) {
                    stack[sp] = left_idx;
                    sp = sp + 1u;
                }
            }
        }
    }
    return false;
}

fn resolve_trimesh_bvh(
    prev_pos: vec3<f32>,
    in_state: CollideState,
    skin: f32,
    is_cloth: bool,
) -> CollideState {
    var next_pos = in_state.pos;
    var vel = in_state.vel;
    var support_n = in_state.support_n;
    var has_support = in_state.has_support;
    var hit_f = in_state.hit_friction;
    let node_count = colliders.counts_pad.y;
    let total_tris = colliders.counts_pad.z;
    if node_count == 0u || total_tris == 0u {
        return CollideState(next_pos, vel, support_n, has_support, hit_f);
    }

    let pad = vec3<f32>(skin + select(0.06, 0.25, is_cloth));
    let q_min = min(prev_pos, next_pos) - pad;
    let q_max = max(prev_pos, next_pos) + pad;

    let root = bvh_nodes[0u];
    if !aabb_overlap(root.min_v, root.max_v, q_min, q_max) {
        return CollideState(next_pos, vel, support_n, has_support, hit_f);
    }

    var stack: array<u32, 24>;
    stack[0] = 0u;
    var sp: u32 = 1u;
    var iter: u32 = 0u;

    while sp > 0u && iter < 256u {
        iter = iter + 1u;
        sp = sp - 1u;
        let node_idx = stack[sp];
        if node_idx >= node_count {
            continue;
        }
        let node = bvh_nodes[node_idx];
        if node.tri_count > 0u {
            let first = node.right_or_first;
            let end = min(first + node.tri_count, total_tris);
            for (var ti: u32 = first; ti < end; ti = ti + 1u) {
                let tri = bvh_tris[ti];
                let a = tri.a_friction.xyz;
                let b = tri.b_restitution.xyz;
                let c = tri.c_pad.xyz;
                let tri_n = tri.normal_pad.xyz;

                let t_min = min(a, min(b, c));
                let t_max = max(a, max(b, c));
                if !aabb_overlap(t_min, t_max, q_min, q_max) {
                    continue;
                }

                let cp = closest_point_on_triangle(next_pos, a, b, c);
                let rel = next_pos - cp;
                let sh = dot(rel, tri_n);

                var hit = false;
                var push_n = tri_n;
                var push_dist = 0.0;

                if sh >= 0.0 {
                    let d2 = dot(rel, rel);
                    if d2 < skin * skin {
                        let d = sqrt(d2);
                        push_n = select(tri_n, rel / max(d, 1e-5), d > 1e-5);
                        push_dist = skin - d;
                        hit = true;
                    } else if is_cloth && d2 < (skin * 1.35) * (skin * 1.35) {
                        let inv_d = inverseSqrt(max(d2, 1e-10));
                        support_n = select(tri_n, rel * inv_d, d2 > 1e-10);
                        has_support = 1u;
                    }
                } else if sh > -0.25 && dot(prev_pos - cp, tri_n) >= -0.15 {
                    let lat = rel - tri_n * sh;
                    let max_lat = skin + 0.03 + abs(sh) * 0.5;
                    if dot(lat, lat) <= max_lat * max_lat {
                        push_n = tri_n;
                        push_dist = skin - sh;
                        hit = true;
                    }
                }

                if hit {
                    next_pos = next_pos + push_n * push_dist;
                    vel = apply_contact_velocity(
                        vel,
                        push_n,
                        vec3<f32>(0.0),
                        tri.a_friction.w,
                        tri.b_restitution.w,
                        is_cloth,
                    );
                    support_n = push_n;
                    has_support = 1u;
                    hit_f = max(hit_f, tri.a_friction.w);
                }
            }
        } else {
            let left_idx = node_idx + 1u;
            let right_idx = node.right_or_first;
            if right_idx < node_count && sp < 24u {
                let rn = bvh_nodes[right_idx];
                if aabb_overlap(rn.min_v, rn.max_v, q_min, q_max) {
                    stack[sp] = right_idx;
                    sp = sp + 1u;
                }
            }
            if left_idx < node_count && sp < 24u {
                let ln = bvh_nodes[left_idx];
                if aabb_overlap(ln.min_v, ln.max_v, q_min, q_max) {
                    stack[sp] = left_idx;
                    sp = sp + 1u;
                }
            }
        }
    }

    return CollideState(next_pos, vel, support_n, has_support, hit_f);
}
"#;
