//! Early-exit 4-wide SIMD occlusion traversal for [`super::WideTree`].

use glam::{Vec3, Vec4};

use super::{
    BARY_EPS, DET_EPS, LEAF_BIT, LEAF_FIRST_BITS, LEAF_FIRST_MASK, STACK_CAP, WIDTH, WideTree,
    cross, dot, simd_madd,
};
use crate::camera::Ray;

pub(super) fn traverse_occluded<const CULL_BACKFACES: bool>(
    tree: &WideTree,
    ray: &Ray,
    inv_dir: Vec3,
    neg_o_inv: Vec3,
    max_t: f32,
) -> bool {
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

    let mut stack = [0_u32; STACK_CAP];
    let mut sp = 0_usize;
    let mut cur_child = 0_u32;

    'traverse: loop {
        while (cur_child & LEAF_BIT) == 0 {
            let Some(node) = nodes.get(cur_child as usize) else {
                break;
            };
            let t0x = simd_madd(node.min_x, ix, neg_ox_ix);
            let t1x = simd_madd(node.max_x, ix, neg_ox_ix);
            let t0y = simd_madd(node.min_y, iy, neg_oy_iy);
            let t1y = simd_madd(node.max_y, iy, neg_oy_iy);
            let t0z = simd_madd(node.min_z, iz, neg_oz_iz);
            let t1z = simd_madd(node.max_z, iz, neg_oz_iz);

            let near = t0x.min(t1x).max(t0y.min(t1y)).max(t0z.min(t1z));
            let far = t0x.max(t1x).min(t0y.max(t1y)).min(t0z.max(t1z));
            let hit = near.cmple(far) & far.cmpge(Vec4::ZERO) & near.cmplt(max_t_v);
            let mut mask = hit.bitmask();

            if mask == 0 {
                if sp == 0 {
                    return false;
                }
                sp -= 1;
                cur_child = stack[sp];
                continue 'traverse;
            }
            let first_lane = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let next_child = node.child[first_lane];
            while mask != 0 && sp < stack.len() {
                let lane = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                stack[sp] = node.child[lane];
                sp += 1;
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
                let facing = if CULL_BACKFACES {
                    det.cmpgt(det_eps)
                } else {
                    det.abs().cmpgt(det_eps)
                };
                let inv_det = Vec4::ONE / det;
                let tvec = [
                    origin4[0] - packet.a[0],
                    origin4[1] - packet.a[1],
                    origin4[2] - packet.a[2],
                ];
                let u = dot(tvec, pvec) * inv_det;
                let qvec = cross(tvec, packet.e1);
                let v = dot(dir4, qvec) * inv_det;
                let t = dot(packet.e2, qvec) * inv_det;
                let hit = facing
                    & u.cmpge(bary_lo)
                    & u.cmple(bary_hi)
                    & v.cmpge(bary_lo)
                    & (u + v).cmple(bary_hi)
                    & t.cmpge(Vec4::ZERO)
                    & t.cmplt(max_t_v);
                if hit.bitmask() != 0 {
                    return true;
                }
            }
        }

        if sp == 0 {
            return false;
        }
        sp -= 1;
        cur_child = stack[sp];
    }
}
