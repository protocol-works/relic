//! Four-wide SoA QBVH traversal structure for [`Bvh`] raycasts.
//!
//! Collapses the binary SAH hierarchy into 112-byte 4-wide Structure-of-Arrays [`WideNode`]s
//! (`min_x, max_x, min_y, max_y, min_z, max_z` `Vec4` bounds + bit-packed child/leaf descriptors),
//! paired with 144-byte 4-triangle SoA [`TriPacket`]s and a separate cold [`TriHitMeta`] table for
//! zero-gather hit reconstruction.
//!
//! Both traversals agree on whether a ray hits. When a ray hits two triangles at near-equal
//! distance (overlapping coplanar triangles, or a ray through a shared edge or vertex), which one
//! is reported can depend on the order leaves are visited, which differs between the trees, and
//! the reported distance can then differ by floating-point rounding.

use glam::{Vec2, Vec3, Vec4};

use super::{
    BARY_EPS, BvhNode, BvhTraverseStats, DET_EPS, LeafTri, SLAB_PAD_EPS, aabb_half_area,
    clamp_barycentrics,
};
use crate::camera::Ray;
use crate::raycast::TriangleHit;

mod occlude;

const WIDTH: usize = 4;
/// Marks an unused child lane.
const EMPTY: u32 = u32::MAX;
/// High bit marking a packed leaf reference in [`WideNode::child`].
const LEAF_BIT: u32 = 0x8000_0000;
/// Bit width of `first_packet` in a packed leaf reference (`4,194,303` packets = `16.7M` tris).
const LEAF_FIRST_BITS: u32 = 22;
const LEAF_FIRST_MASK: u32 = (1 << LEAF_FIRST_BITS) - 1;
/// Maximum triangles per leaf representable in the remaining 9 bits (`1..=512`).
const MAX_PACKED_LEAF_TRIS: usize = 1 << (31 - LEAF_FIRST_BITS);
/// Deepest binary tree that is collapsed; a deeper one keeps the binary traversal.
pub(super) const MAX_COLLAPSE_DEPTH: u32 = 24;
/// Maximum simultaneous deferred siblings on the stack (at most `WIDTH - 1` pushed per wide level).
const STACK_CAP: usize = (WIDTH - 1) * MAX_COLLAPSE_DEPTH as usize + WIDTH;

/// Four child AABBs in SoA layout (`112` bytes: 6 `Vec4`s loaded in 3 SIMD pair loads + 4 `u32`s).
/// Each axis stores `[min, max]` so traversal can index directly by ray-direction sign without
/// per-axis `min`/`max` swaps.
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub(super) struct WideNode {
    x: [Vec4; 2],
    y: [Vec4; 2],
    z: [Vec4; 2],
    /// Per lane: `WideNode` index when `child & LEAF_BIT == 0`, else packed `(tri_count - 1, first_packet)`.
    child: [u32; WIDTH],
}

/// Four leaf triangles stored one coordinate per SIMD lane (`144` bytes = `9` `Vec4` registers).
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub(super) struct TriPacket {
    a: [Vec4; 3],
    e1: [Vec4; 3],
    e2: [Vec4; 3],
}

/// Cold per-lane surface attributes read only on an exact distance tie or once for the winning hit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct TriHitMeta {
    normal: Vec3,
    face_index: u32,
    uv_a: Vec2,
    uv_b: Vec2,
    uv_c: Vec2,
}

impl TriHitMeta {
    const UNUSED: Self = Self {
        normal: Vec3::Y,
        face_index: u32::MAX,
        uv_a: Vec2::ZERO,
        uv_b: Vec2::ZERO,
        uv_c: Vec2::ZERO,
    };
}

#[derive(Clone, Copy)]
struct StackEntry {
    child: u32,
    t_enter: f32,
}

impl StackEntry {
    const ZERO: Self = Self {
        child: 0,
        t_enter: 0.0,
    };
}

#[inline(always)]
fn sort2_asc(a: &mut StackEntry, b: &mut StackEntry) {
    if b.t_enter < a.t_enter {
        std::mem::swap(a, b);
    }
}

impl TriPacket {
    fn from_tris(tris: &[LeafTri], meta_out: &mut Vec<TriHitMeta>) -> Self {
        let column = |pick: fn(&LeafTri) -> f32| {
            Vec4::from_array(std::array::from_fn(|i| tris.get(i).map_or(0.0, pick)))
        };
        for i in 0..WIDTH {
            meta_out.push(tris.get(i).map_or(TriHitMeta::UNUSED, |t| TriHitMeta {
                normal: t.normal,
                face_index: t.face_index,
                uv_a: t.uv_a,
                uv_b: t.uv_b,
                uv_c: t.uv_c,
            }));
        }
        Self {
            a: [column(|t| t.a.x), column(|t| t.a.y), column(|t| t.a.z)],
            e1: [column(|t| t.e1.x), column(|t| t.e1.y), column(|t| t.e1.z)],
            e2: [column(|t| t.e2.x), column(|t| t.e2.y), column(|t| t.e2.z)],
        }
    }
}

/// The four-wide nodes, hot triangle packets, and cold hit metadata table.
#[derive(Clone, Debug, Default, PartialEq)]
pub(super) struct WideTree {
    nodes: Vec<WideNode>,
    packets: Vec<TriPacket>,
    meta: Vec<TriHitMeta>,
}

impl WideTree {
    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Bytes the tree occupies outside itself.
    pub(super) fn heap_bytes(&self) -> usize {
        self.nodes.capacity() * size_of::<WideNode>()
            + self.packets.capacity() * size_of::<TriPacket>()
            + self.meta.capacity() * size_of::<TriHitMeta>()
    }
}

/// Evaluates `a * b + c` using a single hardware 4-wide FMA instruction where guaranteed
/// (`aarch64` NEON `fmla.4s` or `x86`/`x86_64` `+fma`), and pure SIMD `mul` + `add` elsewhere
/// (avoiding scalar software `fmaf` fallbacks on baseline SSE2 and WebAssembly `simd128`).
#[inline(always)]
fn simd_madd(a: Vec4, b: Vec4, c: Vec4) -> Vec4 {
    #[cfg(any(target_arch = "aarch64", target_feature = "fma"))]
    {
        a.mul_add(b, c)
    }
    #[cfg(not(any(target_arch = "aarch64", target_feature = "fma")))]
    {
        a * b + c
    }
}

#[inline(always)]
fn cross(a: [Vec4; 3], b: [Vec4; 3]) -> [Vec4; 3] {
    [
        a[1] * b[2] - b[1] * a[2],
        a[2] * b[0] - b[2] * a[0],
        a[0] * b[1] - b[0] * a[1],
    ]
}

#[inline(always)]
fn dot(a: [Vec4; 3], b: [Vec4; 3]) -> Vec4 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn slab_pad(v: f32) -> f32 {
    if v.is_finite() {
        SLAB_PAD_EPS.max(v.abs() * 5e-7)
    } else {
        0.0
    }
}

/// One child lane while a node is assembled.
#[derive(Clone, Copy)]
struct Lane {
    min: Vec3,
    max: Vec3,
    child: u32,
}

impl WideNode {
    fn from_lanes(lanes: &[Lane]) -> Self {
        // A box at `+inf..+inf` yields `(+inf, +inf)` for positive `inv_dir` (failing `near < best_t`)
        // and `(-inf, -inf)` for negative `inv_dir` (failing `far >= 0`), so unused lanes always miss.
        let empty = Lane {
            min: Vec3::splat(f32::INFINITY),
            max: Vec3::splat(f32::INFINITY),
            child: EMPTY,
        };
        let lane = |i: usize| lanes.get(i).copied().unwrap_or(empty);
        let col_min = |pick: fn(&Lane) -> f32| {
            Vec4::from_array(std::array::from_fn(|i| {
                let v = pick(&lane(i));
                v - slab_pad(v)
            }))
        };
        let col_max = |pick: fn(&Lane) -> f32| {
            Vec4::from_array(std::array::from_fn(|i| {
                let v = pick(&lane(i));
                v + slab_pad(v)
            }))
        };
        Self {
            x: [col_min(|l| l.min.x), col_max(|l| l.max.x)],
            y: [col_min(|l| l.min.y), col_max(|l| l.max.y)],
            z: [col_min(|l| l.min.z), col_max(|l| l.max.z)],
            child: std::array::from_fn(|i| lane(i).child),
        }
    }
}

/// Collapses the pre-order binary tree `nodes` into four-wide nodes, root first.
pub(super) fn collapse(nodes: &[BvhNode], leaf_tris: &[LeafTri]) -> WideTree {
    let mut tree = WideTree::default();
    if nodes.is_empty() {
        return tree;
    }
    let packet_count: usize = nodes
        .iter()
        .map(|node| (node.tri_count as usize).div_ceil(WIDTH))
        .sum();
    if packet_count > (LEAF_FIRST_MASK as usize)
        || nodes
            .iter()
            .any(|n| (n.tri_count as usize) > MAX_PACKED_LEAF_TRIS)
    {
        return tree;
    }
    tree.packets.reserve_exact(packet_count);
    tree.meta.reserve_exact(packet_count * WIDTH);
    tree.nodes.reserve(nodes.len() / 3 + 1);
    tree.nodes.push(WideNode::from_lanes(&[]));
    if !fill(nodes, leaf_tris, 0, 0, &mut tree) {
        return WideTree::default();
    }
    tree.nodes.shrink_to_fit();
    tree
}

/// Writes the wide node for the binary subtree at `binary_idx` into `tree.nodes[slot]`.
fn fill(
    nodes: &[BvhNode],
    leaf_tris: &[LeafTri],
    binary_idx: u32,
    slot: usize,
    tree: &mut WideTree,
) -> bool {
    let mut kids = [binary_idx; WIDTH];
    let mut kid_count = 1;
    while kid_count < WIDTH {
        let widest = kids[..kid_count]
            .iter()
            .enumerate()
            .filter_map(|(i, &kid)| {
                let node = nodes.get(kid as usize)?;
                (node.tri_count == 0).then(|| (i, aabb_half_area(node.aabb)))
            })
            .fold(None, |best: Option<(usize, f32)>, cand| match best {
                Some(b) if b.1 >= cand.1 => Some(b),
                _ => Some(cand),
            });
        let Some((i, _)) = widest else {
            break;
        };
        let Some(node) = nodes.get(kids[i] as usize) else {
            break;
        };
        let (left, right) = (kids[i] + 1, node.right_or_first);
        kids[i] = left;
        kids[kid_count] = right;
        kid_count += 1;
    }

    let mut lanes = [Lane {
        min: Vec3::ZERO,
        max: Vec3::ZERO,
        child: EMPTY,
    }; WIDTH];
    let mut lane_count = 0;
    let mut pending = [(0_u32, 0_usize); WIDTH];
    let mut pending_count = 0;
    for &kid in &kids[..kid_count] {
        let Some(node) = nodes.get(kid as usize) else {
            continue;
        };
        let child = if node.tri_count > 0 {
            let tri_count = node.tri_count as usize;
            let first = node.right_or_first as usize;
            let tris = leaf_tris.get(first..first + tri_count).unwrap_or(&[]);
            if tris.is_empty() || tris.len() > MAX_PACKED_LEAF_TRIS {
                return false;
            }
            let first_packet = tree.packets.len();
            if first_packet > (LEAF_FIRST_MASK as usize) {
                return false;
            }
            for chunk in tris.chunks(WIDTH) {
                tree.packets
                    .push(TriPacket::from_tris(chunk, &mut tree.meta));
            }
            LEAF_BIT | (((tris.len() as u32) - 1) << LEAF_FIRST_BITS) | (first_packet as u32)
        } else {
            let child_slot = tree.nodes.len();
            if child_slot >= (LEAF_BIT as usize) {
                return false;
            }
            tree.nodes.push(WideNode::from_lanes(&[]));
            pending[pending_count] = (kid, child_slot);
            pending_count += 1;
            child_slot as u32
        };
        lanes[lane_count] = Lane {
            min: node.aabb.min,
            max: node.aabb.max,
            child,
        };
        lane_count += 1;
    }
    if let Some(target) = tree.nodes.get_mut(slot) {
        *target = WideNode::from_lanes(&lanes[..lane_count]);
    }
    for &(kid, child_slot) in &pending[..pending_count] {
        if !fill(nodes, leaf_tris, kid, child_slot, tree) {
            return false;
        }
    }
    true
}

/// Nearest-first 4-wide SIMD traversal of `tree` for a ray with finite `origin * inv_dir`.
pub(super) fn traverse<const TRACK_STATS: bool>(
    tree: &WideTree,
    ray: &Ray,
    inv_dir: Vec3,
    neg_o_inv: Vec3,
    max_t: f32,
    cull_backfaces: bool,
    flip_winding: bool,
    stats: &mut BvhTraverseStats,
) -> Option<TriangleHit> {
    if cull_backfaces {
        traverse_closest::<true, TRACK_STATS>(
            tree,
            ray,
            inv_dir,
            neg_o_inv,
            max_t,
            flip_winding,
            stats,
        )
    } else {
        traverse_closest::<false, TRACK_STATS>(tree, ray, inv_dir, neg_o_inv, max_t, false, stats)
    }
}

/// Early-exit 4-wide SIMD occlusion traversal returning `true` on the first hit with `t < max_t`.
pub(super) fn traverse_any(
    tree: &WideTree,
    ray: &Ray,
    inv_dir: Vec3,
    neg_o_inv: Vec3,
    max_t: f32,
    cull_backfaces: bool,
) -> bool {
    if cull_backfaces {
        occlude::traverse_occluded::<true>(tree, ray, inv_dir, neg_o_inv, max_t)
    } else {
        occlude::traverse_occluded::<false>(tree, ray, inv_dir, neg_o_inv, max_t)
    }
}

fn traverse_closest<const CULL_BACKFACES: bool, const TRACK_STATS: bool>(
    tree: &WideTree,
    ray: &Ray,
    inv_dir: Vec3,
    neg_o_inv: Vec3,
    max_t: f32,
    flipped: bool,
    stats: &mut BvhTraverseStats,
) -> Option<TriangleHit> {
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

    let det_eps = Vec4::splat(DET_EPS);
    let bary_lo = Vec4::splat(-BARY_EPS);
    let bary_hi = Vec4::splat(1.0 + BARY_EPS);

    let sx = usize::from(inv_dir.x < 0.0);
    let sy = usize::from(inv_dir.y < 0.0);
    let sz = usize::from(inv_dir.z < 0.0);

    let mut best_t = max_t;
    let mut best_t_v = Vec4::splat(max_t);
    let mut best_raw_u = 0.0_f32;
    let mut best_raw_v = 0.0_f32;
    let mut best_slot = u32::MAX;

    let mut stack = [StackEntry::ZERO; STACK_CAP];
    let mut sp = 0_usize;
    let mut cur_child = 0_u32;

    'traverse: loop {
        while (cur_child & LEAF_BIT) == 0 {
            let Some(node) = nodes.get(cur_child as usize) else {
                break;
            };
            if TRACK_STATS {
                stats.nodes_visited += WIDTH as u32;
            }

            let t0x = simd_madd(node.x[sx], ix, neg_ox_ix);
            let t1x = simd_madd(node.x[1 - sx], ix, neg_ox_ix);
            let t0y = simd_madd(node.y[sy], iy, neg_oy_iy);
            let t1y = simd_madd(node.y[1 - sy], iy, neg_oy_iy);
            let t0z = simd_madd(node.z[sz], iz, neg_oz_iz);
            let t1z = simd_madd(node.z[1 - sz], iz, neg_oz_iz);

            let near = t0x.max(t0y).max(t0z);
            let far = t1x.min(t1y).min(t1z);
            let hit = near.cmple(far) & far.cmpge(Vec4::ZERO) & near.cmplt(best_t_v);
            let mask = hit.bitmask();

            if mask == 0 {
                loop {
                    if sp == 0 {
                        break 'traverse;
                    }
                    sp -= 1;
                    let entry = stack[sp];
                    if entry.t_enter < best_t {
                        cur_child = entry.child;
                        continue 'traverse;
                    }
                }
            }

            let m1 = mask & (mask - 1);
            if m1 == 0 {
                cur_child = node.child[mask.trailing_zeros() as usize];
                continue;
            }

            let near_arr = near.to_array();
            let m2 = m1 & (m1 - 1);
            if m2 == 0 {
                let l0 = mask.trailing_zeros() as usize;
                let l1 = m1.trailing_zeros() as usize;
                let (c0, n0) = (node.child[l0], near_arr[l0]);
                let (c1, n1) = (node.child[l1], near_arr[l1]);
                let (near_c, far_c, far_t) = if n0 <= n1 { (c0, c1, n1) } else { (c1, c0, n0) };
                if sp < stack.len() {
                    stack[sp] = StackEntry {
                        child: far_c,
                        t_enter: far_t,
                    };
                    sp += 1;
                }
                cur_child = near_c;
                continue;
            }

            if mask != 0b1111 {
                let l0 = mask.trailing_zeros() as usize;
                let l1 = m1.trailing_zeros() as usize;
                let l2 = m2.trailing_zeros() as usize;
                let mut e0 = StackEntry {
                    child: node.child[l0],
                    t_enter: near_arr[l0],
                };
                let mut e1 = StackEntry {
                    child: node.child[l1],
                    t_enter: near_arr[l1],
                };
                let mut e2 = StackEntry {
                    child: node.child[l2],
                    t_enter: near_arr[l2],
                };
                sort2_asc(&mut e0, &mut e1);
                sort2_asc(&mut e1, &mut e2);
                sort2_asc(&mut e0, &mut e1);
                if sp + 2 <= stack.len() {
                    stack[sp] = e2;
                    stack[sp + 1] = e1;
                    sp += 2;
                }
                cur_child = e0.child;
                continue;
            }

            let mut e0 = StackEntry {
                child: node.child[0],
                t_enter: near_arr[0],
            };
            let mut e1 = StackEntry {
                child: node.child[1],
                t_enter: near_arr[1],
            };
            let mut e2 = StackEntry {
                child: node.child[2],
                t_enter: near_arr[2],
            };
            let mut e3 = StackEntry {
                child: node.child[3],
                t_enter: near_arr[3],
            };
            sort2_asc(&mut e0, &mut e1);
            sort2_asc(&mut e2, &mut e3);
            sort2_asc(&mut e0, &mut e2);
            sort2_asc(&mut e1, &mut e3);
            sort2_asc(&mut e1, &mut e2);
            if sp + 3 <= stack.len() {
                stack[sp] = e3;
                stack[sp + 1] = e2;
                stack[sp + 2] = e1;
                sp += 3;
            }
            cur_child = e0.child;
        }

        let raw = cur_child & !LEAF_BIT;
        let first_packet = (raw & LEAF_FIRST_MASK) as usize;
        let tri_count = (raw >> LEAF_FIRST_BITS) + 1;
        if TRACK_STATS {
            stats.triangles_tested += tri_count;
        }

        if tri_count <= WIDTH as u32 {
            if let Some(packet) = packets.get(first_packet) {
                test_packet::<CULL_BACKFACES>(
                    packet,
                    first_packet,
                    dir4,
                    origin4,
                    det_eps,
                    bary_lo,
                    bary_hi,
                    flipped,
                    &tree.meta,
                    &mut best_t,
                    &mut best_t_v,
                    &mut best_raw_u,
                    &mut best_raw_v,
                    &mut best_slot,
                );
            }
        } else {
            let packet_count = (tri_count as usize).div_ceil(WIDTH);
            if let Some(leaf_packets) = packets.get(first_packet..first_packet + packet_count) {
                for (offset, packet) in leaf_packets.iter().enumerate() {
                    test_packet::<CULL_BACKFACES>(
                        packet,
                        first_packet + offset,
                        dir4,
                        origin4,
                        det_eps,
                        bary_lo,
                        bary_hi,
                        flipped,
                        &tree.meta,
                        &mut best_t,
                        &mut best_t_v,
                        &mut best_raw_u,
                        &mut best_raw_v,
                        &mut best_slot,
                    );
                }
            }
        }

        loop {
            if sp == 0 {
                break 'traverse;
            }
            sp -= 1;
            let entry = stack[sp];
            if entry.t_enter < best_t {
                cur_child = entry.child;
                break;
            }
        }
    }

    if best_slot == u32::MAX {
        return None;
    }
    let meta = tree.meta.get(best_slot as usize)?;
    let (u_clamped, v_clamped) = clamp_barycentrics(best_raw_u, best_raw_v);
    let (u, v) = if CULL_BACKFACES && flipped {
        (v_clamped, u_clamped)
    } else {
        (u_clamped, v_clamped)
    };
    let w = (1.0 - u - v).max(0.0);
    let mut normal = meta.normal;
    if normal.dot(dir) > 0.0 {
        normal = -normal;
    }
    let uv = meta.uv_a * w + meta.uv_b * u + meta.uv_c * v;
    Some(TriangleHit {
        distance: best_t,
        point: ray.at(best_t),
        normal,
        uv,
        barycentric: Vec3::new(w, u, v),
        face_index: meta.face_index as usize,
    })
}

#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "hot SIMD triangle packet intersection passes broadcast ray lanes directly"
)]
fn test_packet<const CULL_BACKFACES: bool>(
    packet: &TriPacket,
    packet_idx: usize,
    dir4: [Vec4; 3],
    origin4: [Vec4; 3],
    det_eps: Vec4,
    bary_lo: Vec4,
    bary_hi: Vec4,
    flipped: bool,
    meta: &[TriHitMeta],
    best_t: &mut f32,
    best_t_v: &mut Vec4,
    best_raw_u: &mut f32,
    best_raw_v: &mut f32,
    best_slot: &mut u32,
) {
    let (e1, e2) = if CULL_BACKFACES && flipped {
        (packet.e2, packet.e1)
    } else {
        (packet.e1, packet.e2)
    };
    let pvec = cross(dir4, e2);
    let det = dot(e1, pvec);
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
    let u_ok = pos_det.cmpgt(det_eps) & u_num.cmpge(lo) & u_num.cmple(hi);
    if u_ok.bitmask() == 0 {
        return;
    }

    let qvec = cross(tvec, e1);
    let v_raw = dot(dir4, qvec);
    let t_raw = dot(e2, qvec);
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
        & t_num.cmple(pos_det * (*best_t_v * Vec4::splat(1.0 + 1e-6)));
    let mut hits = hit.bitmask();
    if hits == 0 {
        return;
    }

    let det_arr = pos_det.to_array();
    let t_arr = t_num.to_array();
    let u_arr = u_num.to_array();
    let v_arr = v_num.to_array();
    let base_slot = (packet_idx * WIDTH) as u32;
    while hits != 0 {
        let lane = hits.trailing_zeros() as usize;
        hits &= hits - 1;
        let inv_det = 1.0 / det_arr[lane];
        let lane_t = t_arr[lane] * inv_det;
        let slot = base_slot + (lane as u32);
        let wins = if *best_slot == u32::MAX {
            lane_t < *best_t
        } else if lane_t < *best_t {
            true
        } else if lane_t <= *best_t {
            let cand_face = meta.get(slot as usize).map_or(u32::MAX, |m| m.face_index);
            let cur_face = meta
                .get(*best_slot as usize)
                .map_or(u32::MAX, |m| m.face_index);
            cand_face < cur_face
        } else {
            false
        };
        if wins {
            *best_t = lane_t;
            *best_t_v = Vec4::splat(lane_t);
            *best_raw_u = u_arr[lane] * inv_det;
            *best_raw_v = v_arr[lane] * inv_det;
            *best_slot = slot;
        }
    }
}

#[cfg(test)]
mod tests {
    use glam::Vec3;

    use super::super::Bvh;
    use super::{MAX_COLLAPSE_DEPTH, WIDTH, WideTree};
    use crate::camera::Ray;
    use crate::geometry::{TorusGeometry, Vertex};
    use crate::math::hash;

    fn rays_around(count: i32, reach: f32) -> Vec<Ray> {
        (0..count)
            .map(|i| {
                let unit = |channel| hash(i, channel) * 2.0 - 1.0;
                let origin = Vec3::new(unit(1), unit(2), unit(3)).normalize_or(Vec3::X) * reach;
                let target = Vec3::new(unit(4), unit(5), unit(6)) * 0.6 * reach;
                Ray::new(origin, (target - origin).normalize_or(Vec3::NEG_Z))
            })
            .collect()
    }

    fn nested_coplanar_triangles(z: f32) -> (Vec<Vertex>, Vec<u16>) {
        let mut vertices = Vec::new();
        let mut indices = Vec::new();
        for i in 0..12_u16 {
            let size = 0.4 + 0.1 * f32::from(i);
            for (x, y) in [(-size, -size), (2.0 * size, -size), (-size, 2.0 * size)] {
                vertices.push(Vertex {
                    pos: [x, y, z],
                    normal: [0.0, 0.0, 1.0],
                    uv: [0.0, 0.0],
                });
            }
            indices.extend([i * 3, i * 3 + 1, i * 3 + 2]);
        }
        (vertices, indices)
    }

    fn wide_and_binary(vertices: &[Vertex], indices: &[u16]) -> (Bvh, Bvh) {
        let wide = Bvh::build(vertices, indices);
        assert!(
            !wide.wide.is_empty(),
            "the mesh is collapsed into a wide tree"
        );
        let mut binary = wide.clone();
        binary.wide = WideTree::default();
        (wide, binary)
    }

    fn assert_wide_matches_binary(vertices: &[Vertex], indices: &[u16], rays: &[Ray]) {
        let (wide, binary) = wide_and_binary(vertices, indices);

        let mut hits = 0;
        for ray in rays {
            for (double_sided, flip_winding) in [(false, false), (true, false), (false, true)] {
                let cast = |bvh: &Bvh| {
                    bvh.raycast_inner_tracked::<true>(
                        vertices,
                        indices,
                        ray,
                        double_sided,
                        flip_winding,
                    )
                };
                let ((from_wide, wide_stats), (from_binary, _)) = (cast(&wide), cast(&binary));
                assert_eq!(
                    from_wide, from_binary,
                    "double_sided={double_sided} flip_winding={flip_winding} ray={ray:?}"
                );
                if let Some(hit) = from_wide {
                    hits += 1;
                    assert!(wide_stats.triangles_tested > 0);
                    assert!(wide_stats.nodes_visited > WIDTH as u32);
                    if !flip_winding {
                        assert!(wide.raycast_any(
                            vertices,
                            indices,
                            ray,
                            hit.distance + 1e-3,
                            double_sided
                        ));
                        if hit.distance > 1e-3 {
                            assert!(!wide.raycast_any(
                                vertices,
                                indices,
                                ray,
                                hit.distance - 1e-3,
                                double_sided
                            ));
                        }
                    }
                } else if !flip_winding {
                    assert!(!wide.raycast_any(vertices, indices, ray, f32::INFINITY, double_sided));
                }
            }
        }
        assert!(hits > rays.len() / 4, "the rays exercise real hits: {hits}");
    }

    #[test]
    fn wide_traversal_returns_exactly_the_binary_traversal_hits_for_a_mesh_at_the_origin() {
        let mesh = TorusGeometry::new(1.0, 0.35, 24, 32).to_mesh_data();
        assert_wide_matches_binary(&mesh.vertices, &mesh.indices, &rays_around(600, 2.5));
    }

    #[test]
    fn tied_coplanar_hits_near_the_origin_pick_the_same_triangle_as_the_binary_traversal() {
        let (vertices, indices) = nested_coplanar_triangles(0.0);
        assert_wide_matches_binary(&vertices, &indices, &rays_around(300, 3.0));
    }

    #[test]
    fn tied_coplanar_hits_far_from_the_origin_agree_on_the_surface_within_rounding() {
        let (vertices, indices) = nested_coplanar_triangles(100.0);
        let (wide, binary) = wide_and_binary(&vertices, &indices);

        let mut hits = 0;
        for i in 0..300 {
            let unit = |channel| hash(i, channel) * 2.0 - 1.0;
            let origin = Vec3::new(unit(1) * 3.0, unit(2) * 3.0, 103.0);
            let target = Vec3::new(unit(3) * 0.8, unit(4) * 0.8, 100.0);
            let ray = Ray::new(origin, (target - origin).normalize_or(Vec3::NEG_Z));
            let from_wide = wide.raycast(&vertices, &indices, &ray, true);
            let from_binary = binary.raycast(&vertices, &indices, &ray, true);
            match (from_wide, from_binary) {
                (Some(w), Some(b)) => {
                    hits += 1;
                    assert!((w.distance - b.distance).abs() <= 1e-4, "{w:?} {b:?}");
                    assert!((w.point - b.point).length() <= 1e-3, "{w:?} {b:?}");
                }
                (None, None) => {}
                (w, b) => panic!("one traversal missed: wide={w:?} binary={b:?} ray={ray:?}"),
            }
        }
        assert!(hits > 100, "the rays exercise real hits: {hits}");
    }

    #[test]
    fn trees_deeper_than_the_collapse_limit_keep_the_binary_traversal() {
        let mut vertices = Vec::new();
        let mut indices = Vec::new();
        for i in 0..40_u16 {
            let x = 8.0_f32.powi(i32::from(i) - 20);
            let size = x * 0.1;
            for (dx, dy) in [(0.0, 0.0), (size, 0.0), (0.0, size)] {
                vertices.push(Vertex {
                    pos: [x + dx, dy, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    uv: [0.0, 0.0],
                });
            }
            indices.extend([i * 3, i * 3 + 1, i * 3 + 2]);
        }
        let bvh = Bvh::build(&vertices, &indices);
        assert!(
            bvh.stats().max_depth > MAX_COLLAPSE_DEPTH,
            "depth {}",
            bvh.stats().max_depth
        );
        assert!(bvh.wide.is_empty(), "too deep to collapse");

        let x = 8.0_f32.powi(5);
        let target = Vec3::new(x * 1.03, x * 0.03, 0.0);
        let origin = target + Vec3::new(x * 0.01, x * 0.02, x);
        let ray = Ray::new(origin, (target - origin).normalize());
        let hit = bvh.raycast(&vertices, &indices, &ray, true);
        assert_eq!(hit.map(|h| h.face_index), Some(25), "{hit:?}");
        assert!(bvh.raycast_any(&vertices, &indices, &ray, f32::INFINITY, true));
    }

    #[test]
    fn axis_parallel_rays_and_edited_meshes_fall_back_to_the_binary_tree() {
        let mesh = TorusGeometry::new(1.0, 0.35, 24, 32).to_mesh_data();
        let bvh = Bvh::from_mesh(&mesh);

        let down = Ray::new(Vec3::new(1.0, 0.0, 5.0), Vec3::NEG_Z);
        let hit = bvh.raycast(&mesh.vertices, &mesh.indices, &down, false);
        assert!(
            hit.is_some_and(|h| (h.distance - 4.65).abs() < 0.02),
            "{hit:?}"
        );
        assert!(bvh.raycast_any(&mesh.vertices, &mesh.indices, &down, 4.70, false));
        assert!(!bvh.raycast_any(&mesh.vertices, &mesh.indices, &down, 4.50, false));

        let mut moved = mesh.clone();
        for v in &mut moved.vertices {
            v.pos[2] += 0.25;
        }
        let slanted = Ray::new(
            Vec3::new(1.0, 0.01, 5.0),
            Vec3::new(0.001, 0.002, -1.0).normalize(),
        );
        let before = bvh.raycast(&mesh.vertices, &mesh.indices, &slanted, false);
        let after = bvh.raycast(&moved.vertices, &moved.indices, &slanted, false);
        let (Some(before), Some(after)) = (before, after) else {
            panic!("both casts hit: {before:?} {after:?}");
        };
        assert!((before.distance - after.distance - 0.25).abs() < 1e-3);
    }
}
