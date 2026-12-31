//! Register-direct GPU `TriMesh` SAH BVH traversal routines included in
//! [`super::COLLIDER_COMMON_FUNCS_WGSL`].

macro_rules! collider_bvh_funcs_wgsl {
    () => {
        r#"
fn bvh_any_leaf_overlaps(q_min: vec3<f32>, q_max: vec3<f32>) -> bool {
    let node_count = colliders.counts_pad.y;
    let total_tris = colliders.counts_pad.z;
    if node_count == 0u || total_tris == 0u {
        return false;
    }
    var cur = bvh_nodes[0u];
    if !aabb_overlap(cur.min_v, cur.max_v, q_min, q_max) {
        return false;
    }
    var cur_idx: u32 = 0u;
    var stack: array<u32, 20>;
    var sp: u32 = 0u;
    var iter: u32 = 0u;
    loop {
        iter = iter + 1u;
        if cur.tri_count > 0u {
            let first = cur.right_or_first;
            let end = min(first + cur.tri_count, total_tris);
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
            let left_idx = cur_idx + 1u;
            let right_idx = cur.right_or_first;
            var go_left = false;
            var ln = cur;
            if left_idx < node_count {
                ln = bvh_nodes[left_idx];
                go_left = aabb_overlap(ln.min_v, ln.max_v, q_min, q_max);
            }
            var go_right = false;
            var rn = cur;
            if right_idx < node_count {
                rn = bvh_nodes[right_idx];
                go_right = aabb_overlap(rn.min_v, rn.max_v, q_min, q_max);
            }
            if go_left {
                if go_right && sp < 20u {
                    stack[sp] = right_idx;
                    sp = sp + 1u;
                }
                cur_idx = left_idx;
                cur = ln;
                if iter < 256u {
                    continue;
                }
            } else if go_right {
                cur_idx = right_idx;
                cur = rn;
                if iter < 256u {
                    continue;
                }
            }
        }
        if sp == 0u || iter >= 256u {
            break;
        }
        sp = sp - 1u;
        cur_idx = stack[sp];
        cur = bvh_nodes[cur_idx];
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

    var cur = bvh_nodes[0u];
    if !aabb_overlap(cur.min_v, cur.max_v, q_min, q_max) {
        return CollideState(next_pos, vel, support_n, has_support, hit_f);
    }

    let max_front = select(skin, skin * 1.35, is_cloth) + 1e-4;
    var cur_idx: u32 = 0u;
    var stack: array<u32, 20>;
    var sp: u32 = 0u;
    var iter: u32 = 0u;

    loop {
        iter = iter + 1u;
        if cur.tri_count > 0u {
            let first = cur.right_or_first;
            let end = min(first + cur.tri_count, total_tris);
            for (var ti: u32 = first; ti < end; ti = ti + 1u) {
                let tri = bvh_tris[ti];
                let a = tri.a_friction.xyz;
                let b = tri.b_restitution.xyz;
                let c = tri.c_pad.xyz;
                let tri_n = tri.normal_pad.xyz;

                let plane_d = dot(next_pos - a, tri_n);
                if plane_d > max_front || plane_d < -0.2501 {
                    continue;
                }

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
            let left_idx = cur_idx + 1u;
            let right_idx = cur.right_or_first;
            var go_left = false;
            var ln = cur;
            if left_idx < node_count {
                ln = bvh_nodes[left_idx];
                go_left = aabb_overlap(ln.min_v, ln.max_v, q_min, q_max);
            }
            var go_right = false;
            var rn = cur;
            if right_idx < node_count {
                rn = bvh_nodes[right_idx];
                go_right = aabb_overlap(rn.min_v, rn.max_v, q_min, q_max);
            }
            if go_left {
                if go_right && sp < 20u {
                    stack[sp] = right_idx;
                    sp = sp + 1u;
                }
                cur_idx = left_idx;
                cur = ln;
                if iter < 256u {
                    continue;
                }
            } else if go_right {
                cur_idx = right_idx;
                cur = rn;
                if iter < 256u {
                    continue;
                }
            }
        }
        if sp == 0u || iter >= 256u {
            break;
        }
        sp = sp - 1u;
        cur_idx = stack[sp];
        cur = bvh_nodes[cur_idx];
    }

    return CollideState(next_pos, vel, support_n, has_support, hit_f);
}
"#
    };
}
