//! Flat SIMD-aligned 12-bin SAH Static BVH construction, point-box queries, and dual-tree
//! `DynamicBvh`-vs-`StaticBvh` cluster overlap traversal for [`super::WorldDynamicBroadphase`].

use glam::{Vec3, Vec3A};
use relic_core::Aabb;

use super::{StaticBvhNode, StaticLeaf, WorldDynamicBroadphase, half_area_3a};
use crate::body::{BodyType, RigidBodyId};

const STATIC_SAH_BINS: usize = 12;
const STATIC_MAX_LEAF: usize = 4;
const WIDE_STATIC_AREA_FACTOR: f32 = 64.0;
const MIN_STATICS_TO_SPLIT_WIDE: usize = 16;

impl WorldDynamicBroadphase {
    pub(super) fn ensure_static_bvh_built(&mut self) {
        if self.static_built {
            return;
        }
        self.static_built = true;
        self.static_nodes.clear();
        self.static_leaves.clear();
        self.wide_statics.clear();

        if self.static_raw_inputs.is_empty() {
            return;
        }

        #[derive(Clone, Copy)]
        struct BuildStat {
            leaf: StaticLeaf,
            aabb: Aabb,
            centroid: Vec3,
        }

        let mut items = Vec::with_capacity(self.static_raw_inputs.len());
        if self.static_raw_inputs.len() >= MIN_STATICS_TO_SPLIT_WIDE {
            let mut areas: Vec<f32> = self
                .static_raw_inputs
                .iter()
                .map(|(_, b)| half_area_3a(Vec3A::from(b.min), Vec3A::from(b.max)))
                .collect();
            let mid = areas.len() / 2;
            let (_, median_area, _) = areas.select_nth_unstable_by(mid, f32::total_cmp);
            let area_limit = (*median_area).max(1e-4) * WIDE_STATIC_AREA_FACTOR;
            for &(id, aabb) in &self.static_raw_inputs {
                let min3 = Vec3A::from(aabb.min);
                let max3 = Vec3A::from(aabb.max);
                let leaf = StaticLeaf {
                    min: min3,
                    max: max3,
                    id,
                };
                if half_area_3a(min3, max3) > area_limit {
                    self.wide_statics.push(leaf);
                } else {
                    items.push(BuildStat {
                        leaf,
                        aabb,
                        centroid: 0.5 * (aabb.min + aabb.max),
                    });
                }
            }
        } else {
            for &(id, aabb) in &self.static_raw_inputs {
                items.push(BuildStat {
                    leaf: StaticLeaf {
                        min: Vec3A::from(aabb.min),
                        max: Vec3A::from(aabb.max),
                        id,
                    },
                    aabb,
                    centroid: 0.5 * (aabb.min + aabb.max),
                });
            }
        }

        if items.is_empty() {
            return;
        }

        self.static_nodes.reserve(items.len() * 2);
        self.static_leaves.reserve(items.len());

        fn build_rec(
            nodes: &mut Vec<StaticBvhNode>,
            leaves: &mut Vec<StaticLeaf>,
            items: &mut [BuildStat],
            depth: u32,
        ) -> u32 {
            let mut bmin = Vec3::splat(f32::INFINITY);
            let mut bmax = Vec3::splat(f32::NEG_INFINITY);
            let mut cmin = Vec3::splat(f32::INFINITY);
            let mut cmax = Vec3::splat(f32::NEG_INFINITY);
            for it in items.iter() {
                bmin = bmin.min(it.aabb.min);
                bmax = bmax.max(it.aabb.max);
                cmin = cmin.min(it.centroid);
                cmax = cmax.max(it.centroid);
            }
            let node_idx = nodes.len() as u32;
            nodes.push(StaticBvhNode {
                min: Vec3A::from(bmin),
                max: Vec3A::from(bmax),
                right_or_first: 0,
                count: 0,
            });

            if items.len() <= STATIC_MAX_LEAF || depth >= 48 {
                let first = leaves.len() as u32;
                for it in items.iter() {
                    leaves.push(it.leaf);
                }
                nodes[node_idx as usize].right_or_first = first;
                nodes[node_idx as usize].count = items.len() as u32;
                return node_idx;
            }

            let cspan = cmax - cmin;
            let mut best_cost = f32::INFINITY;
            let mut best_split: Option<(usize, usize, f32, f32)> = None;
            for axis in 0..3 {
                let ext = cspan[axis];
                if ext <= 1e-7 {
                    continue;
                }
                let clo = cmin[axis];
                let scale = STATIC_SAH_BINS as f32 / ext;
                let mut bin_count = [0_u32; STATIC_SAH_BINS];
                let mut bin_min = [Vec3A::splat(f32::INFINITY); STATIC_SAH_BINS];
                let mut bin_max = [Vec3A::splat(f32::NEG_INFINITY); STATIC_SAH_BINS];
                for it in items.iter() {
                    let b = (((it.centroid[axis] - clo) * scale) as usize).min(STATIC_SAH_BINS - 1);
                    bin_count[b] += 1;
                    bin_min[b] = bin_min[b].min(it.leaf.min);
                    bin_max[b] = bin_max[b].max(it.leaf.max);
                }
                let mut l_area = [0.0_f32; STATIC_SAH_BINS - 1];
                let mut l_cnt = [0_u32; STATIC_SAH_BINS - 1];
                let mut cur_min = Vec3A::splat(f32::INFINITY);
                let mut cur_max = Vec3A::splat(f32::NEG_INFINITY);
                let mut cur_c = 0_u32;
                for i in 0..(STATIC_SAH_BINS - 1) {
                    if bin_count[i] > 0 {
                        cur_c += bin_count[i];
                        cur_min = cur_min.min(bin_min[i]);
                        cur_max = cur_max.max(bin_max[i]);
                    }
                    l_cnt[i] = cur_c;
                    l_area[i] = if cur_c > 0 {
                        half_area_3a(cur_min, cur_max)
                    } else {
                        0.0
                    };
                }
                cur_min = Vec3A::splat(f32::INFINITY);
                cur_max = Vec3A::splat(f32::NEG_INFINITY);
                cur_c = 0;
                for i in (0..(STATIC_SAH_BINS - 1)).rev() {
                    if bin_count[i + 1] > 0 {
                        cur_c += bin_count[i + 1];
                        cur_min = cur_min.min(bin_min[i + 1]);
                        cur_max = cur_max.max(bin_max[i + 1]);
                    }
                    if l_cnt[i] == 0 || cur_c == 0 {
                        continue;
                    }
                    let cost = l_area[i] * (l_cnt[i] as f32)
                        + half_area_3a(cur_min, cur_max) * (cur_c as f32);
                    if cost < best_cost {
                        best_cost = cost;
                        best_split = Some((axis, i, clo, scale));
                    }
                }
            }

            let mid = if let Some((axis, sbin, clo, scale)) = best_split {
                let mut l = 0_usize;
                let mut r = items.len();
                while l < r {
                    let b = (((items[l].centroid[axis] - clo) * scale) as usize)
                        .min(STATIC_SAH_BINS - 1);
                    if b <= sbin {
                        l += 1;
                    } else {
                        r -= 1;
                        items.swap(l, r);
                    }
                }
                if l == 0 || l == items.len() {
                    items.len() / 2
                } else {
                    l
                }
            } else {
                let ext = bmax - bmin;
                let axis = if ext.x >= ext.y && ext.x >= ext.z {
                    0
                } else if ext.y >= ext.z {
                    1
                } else {
                    2
                };
                items.sort_by(|a, b| {
                    a.centroid[axis]
                        .total_cmp(&b.centroid[axis])
                        .then_with(|| a.leaf.id.cmp(&b.leaf.id))
                });
                items.len() / 2
            };

            let (left_slice, right_slice) = items.split_at_mut(mid);
            let _left_idx = build_rec(nodes, leaves, left_slice, depth + 1);
            let right_idx = build_rec(nodes, leaves, right_slice, depth + 1);
            nodes[node_idx as usize].right_or_first = right_idx;
            node_idx
        }

        build_rec(
            &mut self.static_nodes,
            &mut self.static_leaves,
            &mut items,
            1,
        );
    }

    #[inline]
    pub(super) fn query_static_bvh(
        &self,
        qmin: Vec3A,
        qmax: Vec3A,
        mut visit: impl FnMut(RigidBodyId),
    ) {
        let Some(root) = self.static_nodes.first() else {
            return;
        };
        if !(root.min.cmple(qmax) & root.max.cmpge(qmin)).all() {
            return;
        }
        let mut stack = [0_u32; 64];
        stack[0] = 0;
        let mut sp = 1_usize;

        while sp > 0 {
            sp -= 1;
            let idx = stack[sp] as usize;
            let node = &self.static_nodes[idx];
            if node.count > 0 {
                let start = node.right_or_first as usize;
                let end = start + node.count as usize;
                for leaf in &self.static_leaves[start..end] {
                    if (leaf.min.cmple(qmax) & leaf.max.cmpge(qmin)).all() {
                        visit(leaf.id);
                    }
                }
            } else {
                let left = (idx + 1) as u32;
                let right = node.right_or_first;
                let rn = &self.static_nodes[right as usize];
                if (rn.min.cmple(qmax) & rn.max.cmpge(qmin)).all() && sp < stack.len() {
                    stack[sp] = right;
                    sp += 1;
                }
                let ln = &self.static_nodes[left as usize];
                if (ln.min.cmple(qmax) & ln.max.cmpge(qmin)).all() && sp < stack.len() {
                    stack[sp] = left;
                    sp += 1;
                }
            }
        }
    }

    /// Dual-tree traversal pairing `dynamic_tree` clusters directly against `static_nodes` clusters.
    pub(super) fn query_dual_dynamic_vs_static_bvh(
        &self,
        moved_mask: Option<&[bool]>,
        out_pairs: &mut Vec<(RigidBodyId, RigidBodyId)>,
    ) {
        let (Some(dyn_root), false) = (
            self.dynamic_tree.root_raw_index(),
            self.static_nodes.is_empty(),
        ) else {
            return;
        };
        let mut stack = [(0_u32, 0_u32); 256];
        stack[0] = (dyn_root, 0);
        let mut sp = 1_usize;

        while sp > 0 {
            sp -= 1;
            let (d_idx, s_idx) = stack[sp];
            let (dmin, dmax, d_children, d_proxy) =
                self.dynamic_tree.raw_node_bounds_and_children(d_idx);
            let sn = &self.static_nodes[s_idx as usize];
            if !(dmin.cmple(sn.max) & dmax.cmpge(sn.min)).all() {
                continue;
            }

            match (d_children, sn.count > 0) {
                (None, true) => {
                    self.emit_dyn_leaf_vs_static_leaf(d_proxy, sn, moved_mask, out_pairs);
                }
                (None, false) => {
                    let (tmin, tmax, slot_a_u32) =
                        self.dynamic_tree.raw_proxy_tight_and_payload(d_proxy);
                    let sa = slot_a_u32 as usize;
                    let Some((_, id_a, type_a, sleep_a)) = self.slot_proxies[sa] else {
                        continue;
                    };
                    if type_a != BodyType::Dynamic
                        || sleep_a
                        || moved_mask.is_some_and(|m| !m.get(sa).copied().unwrap_or(false))
                    {
                        continue;
                    }
                    self.query_static_subtree(s_idx, tmin, tmax, id_a, out_pairs);
                }
                (Some((dl, dr)), true) => {
                    let r_over = self.dynamic_tree.raw_node_overlaps(dr, sn.min, sn.max);
                    let l_over = self.dynamic_tree.raw_node_overlaps(dl, sn.min, sn.max);
                    if sp + 2 <= stack.len() {
                        if r_over {
                            stack[sp] = (dr, s_idx);
                            sp += 1;
                        }
                        if l_over {
                            stack[sp] = (dl, s_idx);
                            sp += 1;
                        }
                    } else {
                        if l_over {
                            self.query_dual_deep(dl, s_idx, moved_mask, out_pairs);
                        }
                        if r_over {
                            self.query_dual_deep(dr, s_idx, moved_mask, out_pairs);
                        }
                    }
                }
                (Some((dl, dr)), false) => {
                    let sl = s_idx + 1;
                    let sr = sn.right_or_first;
                    if half_area_3a(dmin, dmax) >= half_area_3a(sn.min, sn.max) {
                        let r_over = self.dynamic_tree.raw_node_overlaps(dr, sn.min, sn.max);
                        let l_over = self.dynamic_tree.raw_node_overlaps(dl, sn.min, sn.max);
                        if sp + 2 <= stack.len() {
                            if r_over {
                                stack[sp] = (dr, s_idx);
                                sp += 1;
                            }
                            if l_over {
                                stack[sp] = (dl, s_idx);
                                sp += 1;
                            }
                        } else {
                            if l_over {
                                self.query_dual_deep(dl, s_idx, moved_mask, out_pairs);
                            }
                            if r_over {
                                self.query_dual_deep(dr, s_idx, moved_mask, out_pairs);
                            }
                        }
                    } else {
                        let sn_r = &self.static_nodes[sr as usize];
                        let sn_l = &self.static_nodes[sl as usize];
                        let r_over = (dmin.cmple(sn_r.max) & dmax.cmpge(sn_r.min)).all();
                        let l_over = (dmin.cmple(sn_l.max) & dmax.cmpge(sn_l.min)).all();
                        if sp + 2 <= stack.len() {
                            if r_over {
                                stack[sp] = (d_idx, sr);
                                sp += 1;
                            }
                            if l_over {
                                stack[sp] = (d_idx, sl);
                                sp += 1;
                            }
                        } else {
                            if l_over {
                                self.query_dual_deep(d_idx, sl, moved_mask, out_pairs);
                            }
                            if r_over {
                                self.query_dual_deep(d_idx, sr, moved_mask, out_pairs);
                            }
                        }
                    }
                }
            }
        }
    }

    #[cold]
    fn query_dual_deep(
        &self,
        start_d: u32,
        start_s: u32,
        moved_mask: Option<&[bool]>,
        out_pairs: &mut Vec<(RigidBodyId, RigidBodyId)>,
    ) {
        let mut stack = vec![(start_d, start_s)];
        while let Some((d_idx, s_idx)) = stack.pop() {
            let (dmin, dmax, d_children, d_proxy) =
                self.dynamic_tree.raw_node_bounds_and_children(d_idx);
            let sn = &self.static_nodes[s_idx as usize];
            if !(dmin.cmple(sn.max) & dmax.cmpge(sn.min)).all() {
                continue;
            }
            match (d_children, sn.count > 0) {
                (None, true) => {
                    self.emit_dyn_leaf_vs_static_leaf(d_proxy, sn, moved_mask, out_pairs);
                }
                (None, false) => {
                    let (tmin, tmax, slot_a_u32) =
                        self.dynamic_tree.raw_proxy_tight_and_payload(d_proxy);
                    let sa = slot_a_u32 as usize;
                    if let Some((_, id_a, BodyType::Dynamic, false)) = self.slot_proxies[sa]
                        && moved_mask.is_none_or(|m| m.get(sa).copied().unwrap_or(false))
                    {
                        self.query_static_subtree(s_idx, tmin, tmax, id_a, out_pairs);
                    }
                }
                (Some((dl, dr)), true) => {
                    stack.push((dr, s_idx));
                    stack.push((dl, s_idx));
                }
                (Some((dl, dr)), false) => {
                    if half_area_3a(dmin, dmax) >= half_area_3a(sn.min, sn.max) {
                        stack.push((dr, s_idx));
                        stack.push((dl, s_idx));
                    } else {
                        stack.push((d_idx, sn.right_or_first));
                        stack.push((d_idx, s_idx + 1));
                    }
                }
            }
        }
    }

    #[inline]
    fn emit_dyn_leaf_vs_static_leaf(
        &self,
        d_proxy: u32,
        sn: &StaticBvhNode,
        moved_mask: Option<&[bool]>,
        out_pairs: &mut Vec<(RigidBodyId, RigidBodyId)>,
    ) {
        let (tmin, tmax, slot_a_u32) = self.dynamic_tree.raw_proxy_tight_and_payload(d_proxy);
        let sa = slot_a_u32 as usize;
        let Some((_, id_a, type_a, sleep_a)) = self.slot_proxies[sa] else {
            return;
        };
        if type_a != BodyType::Dynamic
            || sleep_a
            || moved_mask.is_some_and(|m| !m.get(sa).copied().unwrap_or(false))
        {
            return;
        }
        let start = sn.right_or_first as usize;
        let end = start + sn.count as usize;
        for leaf in &self.static_leaves[start..end] {
            if (leaf.min.cmple(tmax) & leaf.max.cmpge(tmin)).all() {
                let pair = if id_a < leaf.id {
                    (id_a, leaf.id)
                } else {
                    (leaf.id, id_a)
                };
                out_pairs.push(pair);
            }
        }
    }

    #[inline]
    fn query_static_subtree(
        &self,
        start_idx: u32,
        qmin: Vec3A,
        qmax: Vec3A,
        id_a: RigidBodyId,
        out_pairs: &mut Vec<(RigidBodyId, RigidBodyId)>,
    ) {
        let mut stack = [0_u32; 64];
        stack[0] = start_idx;
        let mut sp = 1_usize;
        while sp > 0 {
            sp -= 1;
            let idx = stack[sp] as usize;
            let node = &self.static_nodes[idx];
            if node.count > 0 {
                let start = node.right_or_first as usize;
                let end = start + node.count as usize;
                for leaf in &self.static_leaves[start..end] {
                    if (leaf.min.cmple(qmax) & leaf.max.cmpge(qmin)).all() {
                        let pair = if id_a < leaf.id {
                            (id_a, leaf.id)
                        } else {
                            (leaf.id, id_a)
                        };
                        out_pairs.push(pair);
                    }
                }
            } else {
                let left = (idx + 1) as u32;
                let right = node.right_or_first;
                let rn = &self.static_nodes[right as usize];
                if (rn.min.cmple(qmax) & rn.max.cmpge(qmin)).all() && sp < stack.len() {
                    stack[sp] = right;
                    sp += 1;
                }
                let ln = &self.static_nodes[left as usize];
                if (ln.min.cmple(qmax) & ln.max.cmpge(qmin)).all() && sp < stack.len() {
                    stack[sp] = left;
                    sp += 1;
                }
            }
        }
    }
}
