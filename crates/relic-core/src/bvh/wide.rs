//! Four-wide traversal structure for [`Bvh`] raycasts.
//!
//! A binary tree costs one hard-to-predict branch per node a ray visits. Collapsing it so each
//! node holds up to four children, with their boxes stored one coordinate per SIMD lane, tests
//! four boxes in the time of one and roughly halves the depth a ray descends.
//!
//! The wide tree is a second copy of the hierarchy and of the leaf triangles, kept next to the
//! binary tree, so a built [`Bvh`] uses a little over twice the memory it would without it.
//!
//! Both traversals agree on whether a ray hits. When a ray hits two triangles at near-equal
//! distance (overlapping coplanar triangles, or a ray through a shared edge or vertex), which one
//! is reported can depend on the order leaves are visited, which differs between the trees, and
//! the reported distance can then differ by floating-point rounding. This shows up for geometry
//! away from the origin, where the fixed slab padding is rounded away.

use glam::{Vec3, Vec4};

use super::{
    BARY_EPS, BvhNode, BvhTraverseStats, DET_EPS, LeafTester, LeafTri, SLAB_PAD_EPS,
    aabb_half_area, clamp_barycentrics,
};

const WIDTH: usize = 4;
/// Marks an unused child lane.
const EMPTY: u32 = u32::MAX;
/// Deepest binary tree that is collapsed; a deeper one keeps the binary traversal. The bound
/// keeps the traversal stack, which is cleared for every ray, small.
pub(super) const MAX_COLLAPSE_DEPTH: u32 = 24;
/// A popped node pushes at most `WIDTH` children, and the stack holds at most `WIDTH - 1`
/// siblings for every level above it.
const STACK_CAP: usize = (WIDTH - 1) * MAX_COLLAPSE_DEPTH as usize + WIDTH;

/// Up to four children with their bounding boxes stored one coordinate per lane.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct WideNode {
    min_x: Vec4,
    min_y: Vec4,
    min_z: Vec4,
    max_x: Vec4,
    max_y: Vec4,
    max_z: Vec4,
    /// Per lane: a `WideNode` index when `packet_count` is zero, else the leaf's first packet.
    child: [u32; WIDTH],
    /// Per lane: number of triangle packets in a leaf child, `0` for a node child or an empty
    /// lane.
    packet_count: [u32; WIDTH],
}

/// Up to four leaf triangles stored one coordinate per lane, tested against a ray together.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct TriPacket {
    a: [Vec4; 3],
    e1: [Vec4; 3],
    e2: [Vec4; 3],
    /// Source triangle index per lane.
    face: [u32; WIDTH],
    /// Number of lanes in use. The unused ones hold a zero-area triangle no ray can hit.
    len: u32,
}

impl TriPacket {
    fn from_tris(tris: &[LeafTri]) -> Self {
        let column = |pick: fn(&LeafTri) -> f32| {
            Vec4::from_array(std::array::from_fn(|i| tris.get(i).map_or(0.0, pick)))
        };
        Self {
            a: [column(|t| t.a.x), column(|t| t.a.y), column(|t| t.a.z)],
            e1: [column(|t| t.e1.x), column(|t| t.e1.y), column(|t| t.e1.z)],
            e2: [column(|t| t.e2.x), column(|t| t.e2.y), column(|t| t.e2.z)],
            face: std::array::from_fn(|i| tris.get(i).map_or(u32::MAX, |t| t.face_index)),
            len: tris.len().min(WIDTH) as u32,
        }
    }
}

/// The four-wide nodes and the triangle packets their leaves point at.
#[derive(Clone, Debug, Default, PartialEq)]
pub(super) struct WideTree {
    nodes: Vec<WideNode>,
    packets: Vec<TriPacket>,
}

impl WideTree {
    pub(super) fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }
}

#[inline]
fn cross(a: [Vec4; 3], b: [Vec4; 3]) -> [Vec4; 3] {
    [
        a[1] * b[2] - b[1] * a[2],
        a[2] * b[0] - b[2] * a[0],
        a[0] * b[1] - b[0] * a[1],
    ]
}

#[inline]
fn dot(a: [Vec4; 3], b: [Vec4; 3]) -> Vec4 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// One child lane while a node is assembled.
#[derive(Clone, Copy)]
struct Lane {
    min: Vec3,
    max: Vec3,
    child: u32,
    packet_count: u32,
}

impl WideNode {
    fn from_lanes(lanes: &[Lane]) -> Self {
        // A box at infinity fails the slab test for every ray, so traversal never has to ask
        // whether a lane is in use. Its entry distance is `+inf` at best, so this relies on the
        // test's strict `near < best_t`: relaxing that to `<=` would let empty lanes through.
        let empty = Lane {
            min: Vec3::splat(f32::INFINITY),
            max: Vec3::splat(f32::INFINITY),
            child: EMPTY,
            packet_count: 0,
        };
        let lane = |i: usize| lanes.get(i).copied().unwrap_or(empty);
        let column =
            |pick: fn(&Lane) -> f32| Vec4::from_array(std::array::from_fn(|i| pick(&lane(i))));
        Self {
            // The slab padding is baked in so traversal does not add it per test.
            min_x: column(|l| l.min.x - SLAB_PAD_EPS),
            min_y: column(|l| l.min.y - SLAB_PAD_EPS),
            min_z: column(|l| l.min.z - SLAB_PAD_EPS),
            max_x: column(|l| l.max.x + SLAB_PAD_EPS),
            max_y: column(|l| l.max.y + SLAB_PAD_EPS),
            max_z: column(|l| l.max.z + SLAB_PAD_EPS),
            child: std::array::from_fn(|i| lane(i).child),
            packet_count: std::array::from_fn(|i| lane(i).packet_count),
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
    tree.packets.reserve_exact(packet_count);
    tree.nodes.reserve(nodes.len() / 3 + 1);
    tree.nodes.push(WideNode::from_lanes(&[]));
    fill(nodes, leaf_tris, 0, 0, &mut tree);
    // The tree lives as long as the mesh, so give back what the node estimate over-reserved.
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
) {
    // Start from the subtree root and keep replacing the largest internal child with its two
    // children: the biggest boxes are the ones most rays hit, so opening them saves the most.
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
        packet_count: 0,
    }; WIDTH];
    let mut lane_count = 0;
    let mut pending = [(0_u32, 0_usize); WIDTH];
    let mut pending_count = 0;
    for &kid in &kids[..kid_count] {
        let Some(node) = nodes.get(kid as usize) else {
            continue;
        };
        let (child, packet_count) = if node.tri_count > 0 {
            let first = node.right_or_first as usize;
            let tris = leaf_tris
                .get(first..first + node.tri_count as usize)
                .unwrap_or(&[]);
            let first_packet = tree.packets.len();
            tree.packets
                .extend(tris.chunks(WIDTH).map(TriPacket::from_tris));
            (
                first_packet as u32,
                (tree.packets.len() - first_packet) as u32,
            )
        } else {
            let child_slot = tree.nodes.len();
            tree.nodes.push(WideNode::from_lanes(&[]));
            pending[pending_count] = (kid, child_slot);
            pending_count += 1;
            (child_slot as u32, 0)
        };
        lanes[lane_count] = Lane {
            min: node.aabb.min,
            max: node.aabb.max,
            child,
            packet_count,
        };
        lane_count += 1;
    }
    if let Some(target) = tree.nodes.get_mut(slot) {
        *target = WideNode::from_lanes(&lanes[..lane_count]);
    }
    for &(kid, child_slot) in &pending[..pending_count] {
        fill(nodes, leaf_tris, kid, child_slot, tree);
    }
}

/// Nearest-first traversal of `tree` for a ray with no axis-parallel direction component.
///
/// `origin` and `inv_dir` are the ray origin and the reciprocal of its direction; `root_t` is the
/// ray's entry distance into the whole tree.
pub(super) fn traverse(
    tree: &WideTree,
    origin: Vec3,
    inv_dir: Vec3,
    root_t: f32,
    tester: &mut LeafTester<'_>,
    stats: &mut BvhTraverseStats,
) {
    let nodes = tree.nodes.as_slice();
    let dir = tester.ray.dir;
    let dir4 = [Vec4::splat(dir.x), Vec4::splat(dir.y), Vec4::splat(dir.z)];
    // With flipped winding the scalar test swaps the edges and then the barycentrics back.
    let flipped = tester.flip_winding && tester.cull_backfaces;
    let det_eps = Vec4::splat(DET_EPS);
    let bary_lo = Vec4::splat(-BARY_EPS);
    let bary_hi = Vec4::splat(1.0 + BARY_EPS);

    let origin4 = [
        Vec4::splat(origin.x),
        Vec4::splat(origin.y),
        Vec4::splat(origin.z),
    ];
    let [ox, oy, oz] = origin4;
    let (ix, iy, iz) = (
        Vec4::splat(inv_dir.x),
        Vec4::splat(inv_dir.y),
        Vec4::splat(inv_dir.z),
    );

    // (child, packet_count, entry distance), nearest on top.
    let mut stack = [(0_u32, 0_u32, 0.0_f32); STACK_CAP];
    stack[0] = (0, 0, root_t);
    let mut sp = 1_usize;

    while sp > 0 {
        sp -= 1;
        let (child, packet_count, t_enter) = stack[sp];
        if t_enter >= tester.best_t {
            continue;
        }
        if packet_count > 0 {
            let first = child as usize;
            let Some(packets) = tree.packets.get(first..first + packet_count as usize) else {
                continue;
            };
            // A leaf is a single packet unless the builder emits one larger than `WIDTH`
            // triangles, which it only does at a depth this tree is never collapsed from.
            for packet in packets {
                tester.triangles_tested += packet.len;
                // Möller–Trumbore on four triangles at once, with the same operations in the
                // same order as the scalar test so both compute the same distance and
                // barycentrics for a triangle.
                let (e1, e2) = if flipped {
                    (packet.e2, packet.e1)
                } else {
                    (packet.e1, packet.e2)
                };
                let pvec = cross(dir4, e2);
                let det = dot(e1, pvec);
                let facing = if tester.cull_backfaces {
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
                let qvec = cross(tvec, e1);
                let v = dot(dir4, qvec) * inv_det;
                let t = dot(e2, qvec) * inv_det;
                let hit = facing
                    & u.cmpge(bary_lo)
                    & u.cmple(bary_hi)
                    & v.cmpge(bary_lo)
                    & (u + v).cmple(bary_hi)
                    & t.cmpge(Vec4::ZERO);
                let mut hits = hit.bitmask();
                while hits != 0 {
                    let lane = hits.trailing_zeros() as usize;
                    hits &= hits - 1;
                    let (lane_u, lane_v) =
                        clamp_barycentrics(u.to_array()[lane], v.to_array()[lane]);
                    let (lane_u, lane_v) = if flipped {
                        (lane_v, lane_u)
                    } else {
                        (lane_u, lane_v)
                    };
                    tester.consider(
                        t.to_array()[lane],
                        lane_u,
                        lane_v,
                        packet.face[lane] as usize,
                    );
                }
            }
            continue;
        }
        let Some(node) = nodes.get(child as usize) else {
            continue;
        };
        stats.nodes_visited += WIDTH as u32;

        let t0x = (node.min_x - ox) * ix;
        let t1x = (node.max_x - ox) * ix;
        let t0y = (node.min_y - oy) * iy;
        let t1y = (node.max_y - oy) * iy;
        let t0z = (node.min_z - oz) * iz;
        let t1z = (node.max_z - oz) * iz;
        let near = t0x.min(t1x).max(t0y.min(t1y)).max(t0z.min(t1z));
        let far = t0x.max(t1x).min(t0y.max(t1y)).min(t0z.max(t1z));
        let hit = near.cmple(far) & far.cmpge(Vec4::ZERO) & near.cmplt(Vec4::splat(tester.best_t));
        let mut mask = hit.bitmask();

        let near = near.to_array();
        let first_pushed = sp;
        // Visit only the lanes that were hit: one loop exit to predict per node instead of a
        // hit-or-miss branch per lane.
        while mask != 0 && sp < STACK_CAP {
            let lane = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            // Insert so the pushed children end up farthest first, nearest on top.
            let entry = (node.child[lane], node.packet_count[lane], near[lane]);
            let mut at = sp;
            while at > first_pushed && stack[at - 1].2 < entry.2 {
                stack[at] = stack[at - 1];
                at -= 1;
            }
            stack[at] = entry;
            sp += 1;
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

    /// The twelve nested triangles of the tie-break tests: one plane at height `z`, sharing a
    /// centroid, so a ray through the middle hits several at exactly the same distance.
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

    /// The same tree with and without its wide collapse.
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

    /// Every ray returns the same hit, bit for bit, from the wide tree as from the binary tree.
    fn assert_wide_matches_binary(vertices: &[Vertex], indices: &[u16], rays: &[Ray]) {
        let (wide, binary) = wide_and_binary(vertices, indices);

        let mut hits = 0;
        for ray in rays {
            for (double_sided, flip_winding) in [(false, false), (true, false), (false, true)] {
                let cast = |bvh: &Bvh| {
                    bvh.raycast_inner(vertices, indices, ray, double_sided, flip_winding)
                };
                let ((from_wide, wide_stats), (from_binary, _)) = (cast(&wide), cast(&binary));
                assert_eq!(
                    from_wide, from_binary,
                    "double_sided={double_sided} flip_winding={flip_winding} ray={ray:?}"
                );
                if from_wide.is_some() {
                    hits += 1;
                    // A hit needs at least one triangle test, and one wide node's four boxes on
                    // top of the root box every cast counts.
                    assert!(wide_stats.triangles_tested > 0);
                    assert!(wide_stats.nodes_visited > WIDTH as u32);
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
        // Near the origin the slab padding keeps every tied leaf alive in both trees, so the
        // lowest face index must win whichever packet lane or leaf it sits in.
        let (vertices, indices) = nested_coplanar_triangles(0.0);
        assert_wide_matches_binary(&vertices, &indices, &rays_around(300, 3.0));
    }

    #[test]
    fn tied_coplanar_hits_far_from_the_origin_agree_on_the_surface_within_rounding() {
        // At this height the absolute slab padding is rounded away, so a tied leaf can be pruned
        // and the two trees may report different triangles of the tie, with distances that differ
        // by rounding. That limit is accepted; what must hold is that both hit, at the same point
        // of the surface to within rounding.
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
        // The wide traversal's stack is sized for `MAX_COLLAPSE_DEPTH`. Triangles spaced by
        // powers of eight make the builder peel them off one at a time into a tree deeper
        // than that, which must not be collapsed and must still raycast correctly.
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

        // A slanted ray (no axis-parallel component) into triangle 25.
        let x = 8.0_f32.powi(5);
        let target = Vec3::new(x * 1.03, x * 0.03, 0.0);
        let origin = target + Vec3::new(x * 0.01, x * 0.02, x);
        let ray = Ray::new(origin, (target - origin).normalize());
        let hit = bvh.raycast(&vertices, &indices, &ray, true);
        assert_eq!(hit.map(|h| h.face_index), Some(25), "{hit:?}");
    }

    #[test]
    fn axis_parallel_rays_and_edited_meshes_fall_back_to_the_binary_tree() {
        let mesh = TorusGeometry::new(1.0, 0.35, 24, 32).to_mesh_data();
        let bvh = Bvh::from_mesh(&mesh);

        // Straight down an axis through the tube: handled by the binary traversal.
        let down = Ray::new(Vec3::new(1.0, 0.0, 5.0), Vec3::NEG_Z);
        let hit = bvh.raycast(&mesh.vertices, &mesh.indices, &down, false);
        assert!(
            hit.is_some_and(|h| (h.distance - 4.65).abs() < 0.02),
            "{hit:?}"
        );

        // Vertices moved after the build: the wide tree's triangle copies are stale, so the cast
        // reads the live vertices through the binary tree and sees the shifted surface. The ray
        // has no zero direction component, so only the stale-mesh check keeps it off the wide
        // tree.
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
