//! Early-exit 4-wide SIMD occlusion traversal for [`super::WideTree`].

use glam::{Vec3A, Vec4};

use super::{
    BARY_EPS, DET_EPS, INLINE_STACK_CAP, LEAF_BIT, LEAF_FIRST_BITS, LEAF_FIRST_MASK, WIDTH,
    WideTree, cross, dot, simd_madd,
};
use crate::camera::Ray;

#[inline]
pub(super) fn traverse_occluded<const CULL_BACKFACES: bool>(
    tree: &WideTree,
    ray: &Ray,
    inv_dir: Vec3A,
    neg_o_inv: Vec3A,
    max_t: f32,
) -> bool {
    let oct = usize::from(inv_dir.x < 0.0)
        | (usize::from(inv_dir.y < 0.0) << 1)
        | (usize::from(inv_dir.z < 0.0) << 2);
    match oct & 7 {
        0 => traverse_occluded_oct::<CULL_BACKFACES, 0>(tree, ray, inv_dir, neg_o_inv, max_t),
        1 => traverse_occluded_oct::<CULL_BACKFACES, 1>(tree, ray, inv_dir, neg_o_inv, max_t),
        2 => traverse_occluded_oct::<CULL_BACKFACES, 2>(tree, ray, inv_dir, neg_o_inv, max_t),
        3 => traverse_occluded_oct::<CULL_BACKFACES, 3>(tree, ray, inv_dir, neg_o_inv, max_t),
        4 => traverse_occluded_oct::<CULL_BACKFACES, 4>(tree, ray, inv_dir, neg_o_inv, max_t),
        5 => traverse_occluded_oct::<CULL_BACKFACES, 5>(tree, ray, inv_dir, neg_o_inv, max_t),
        6 => traverse_occluded_oct::<CULL_BACKFACES, 6>(tree, ray, inv_dir, neg_o_inv, max_t),
        _ => traverse_occluded_oct::<CULL_BACKFACES, 7>(tree, ray, inv_dir, neg_o_inv, max_t),
    }
}

fn traverse_occluded_oct<const CULL_BACKFACES: bool, const OCT: usize>(
    tree: &WideTree,
    ray: &Ray,
    inv_dir: Vec3A,
    neg_o_inv: Vec3A,
    max_t: f32,
) -> bool {
    let sx = OCT & 1;
    let sy = (OCT >> 1) & 1;
    let sz = (OCT >> 2) & 1;

    let nodes = tree.nodes.as_slice();
    let packets = tree.packets.as_slice();
    let dir = ray.dir;
    let origin = ray.origin;
    let dir4 = [Vec4::splat(dir.x), Vec4::splat(dir.y), Vec4::splat(dir.z)];
    let origin4 = [
        Vec4::splat(origin.x),
        Vec4::splat(origin.y),
        Vec4::splat(origin.z),
    ];
    let (ix, iy, iz) = (
        Vec4::splat(inv_dir.x),
        Vec4::splat(inv_dir.y),
        Vec4::splat(inv_dir.z),
    );
    let (neg_ox_ix, neg_oy_iy, neg_oz_iz) = (
        Vec4::splat(neg_o_inv.x),
        Vec4::splat(neg_o_inv.y),
        Vec4::splat(neg_o_inv.z),
    );
    let max_t_v = Vec4::splat(max_t);
    let det_eps = Vec4::splat(DET_EPS);
    let bary_lo = Vec4::splat(-BARY_EPS);
    let bary_hi = Vec4::splat(1.0 + BARY_EPS);

    let mut stack = [0_u32; INLINE_STACK_CAP];
    let mut sp = 0_usize;
    let mut overflow: Vec<u32> = Vec::new();
    let mut cur_child = 0_u32;

    'traverse: loop {
        while (cur_child & LEAF_BIT) == 0 {
            let Some(node) = nodes.get(cur_child as usize) else {
                break;
            };
            let t0x = simd_madd(node.x[sx], ix, neg_ox_ix);
            let t1x = simd_madd(node.x[1 - sx], ix, neg_ox_ix);
            let t0y = simd_madd(node.y[sy], iy, neg_oy_iy);
            let t1y = simd_madd(node.y[1 - sy], iy, neg_oy_iy);
            let t0z = simd_madd(node.z[sz], iz, neg_oz_iz);
            let t1z = simd_madd(node.z[1 - sz], iz, neg_oz_iz);

            let near = t0x.max(t0y).max(t0z);
            let far = t1x.min(t1y).min(t1z);
            let hit = near.cmple(far) & far.cmpge(Vec4::ZERO) & near.cmplt(max_t_v);
            let mut mask = hit.bitmask();

            if mask == 0 {
                if let Some(top) = overflow.pop() {
                    cur_child = top;
                } else if sp > 0 {
                    sp -= 1;
                    cur_child = stack[sp];
                } else {
                    return false;
                }
                continue 'traverse;
            }
            let first_lane = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let next_child = node.child[first_lane];
            while mask != 0 {
                let lane = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let c = node.child[lane];
                if sp < INLINE_STACK_CAP {
                    stack[sp] = c;
                    sp += 1;
                } else {
                    overflow.push(c);
                }
            }
            cur_child = next_child;
        }

        let raw = cur_child & !LEAF_BIT;
        let first_packet = (raw & LEAF_FIRST_MASK) as usize;
        let tri_count = (raw >> LEAF_FIRST_BITS) + 1;
        let packet_count = (tri_count as usize).div_ceil(WIDTH);

        if let Some(leaf_packets) = packets.get(first_packet..first_packet + packet_count) {
            for packet in leaf_packets {
                let pvec = cross(dir4, packet.e2);
                let det = dot(packet.e1, pvec);
                let det_ok = if CULL_BACKFACES {
                    let ok = det.cmpgt(det_eps);
                    if ok.bitmask() == 0 {
                        continue;
                    }
                    ok
                } else {
                    det.abs().cmpgt(det_eps)
                };
                let tvec = [
                    origin4[0] - packet.a[0],
                    origin4[1] - packet.a[1],
                    origin4[2] - packet.a[2],
                ];
                let u_raw = dot(tvec, pvec);
                let (pos_det, u_num, neg_det) = if CULL_BACKFACES {
                    (det, u_raw, glam::BVec4A::FALSE)
                } else {
                    let neg = det.cmplt(Vec4::ZERO);
                    (det.abs(), Vec4::select(neg, -u_raw, u_raw), neg)
                };
                let lo = pos_det * bary_lo;
                let hi = pos_det * bary_hi;
                let u_ok = det_ok & u_num.cmpge(lo) & u_num.cmple(hi);
                if u_ok.bitmask() == 0 {
                    continue;
                }
                let qvec = cross(tvec, packet.e1);
                let v_raw = dot(dir4, qvec);
                let t_raw = dot(packet.e2, qvec);
                let (v_num, t_num) = if CULL_BACKFACES {
                    (v_raw, t_raw)
                } else {
                    (
                        Vec4::select(neg_det, -v_raw, v_raw),
                        Vec4::select(neg_det, -t_raw, t_raw),
                    )
                };
                let hit = u_ok
                    & v_num.cmpge(lo)
                    & (u_num + v_num).cmple(hi)
                    & t_num.cmpge(Vec4::ZERO)
                    & t_num.cmplt(pos_det * max_t_v);
                if hit.bitmask() != 0 {
                    return true;
                }
            }
        }

        if let Some(top) = overflow.pop() {
            cur_child = top;
        } else if sp > 0 {
            sp -= 1;
            cur_child = stack[sp];
        } else {
            return false;
        }
    }
}
