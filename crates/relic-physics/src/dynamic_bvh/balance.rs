//! Branch-and-bound SAH sibling search, SAH-preserving tree rotations, top-down bulk SAH build,
//! and structural validation for [`super::DynamicBvh`].

use glam::{Vec3, Vec3A};
use relic_core::Aabb;

use super::{
    DynamicBvh, DynamicBvhNode, DynamicBvhProxyId, NULL_NODE, ProxySlot, fatten_bounds,
    half_area_3a,
};

const BULK_SAH_BINS: usize = 12;

/// Subtree height above which extreme imbalance (`|balance| > EMERGENCY_IMBALANCE`) forces a
/// minimum-area rotation so adversarial sorted insertions remain `O(log N)` bounded.
const EMERGENCY_ROTATE_HEIGHT: i32 = 15;
const EMERGENCY_IMBALANCE: i32 = 4;

#[derive(Clone, Copy)]
struct BulkBuildItem {
    proxy_idx: u32,
    fat_min: Vec3A,
    fat_max: Vec3A,
    centroid: Vec3,
}

impl DynamicBvh {
    /// Clears and bulk-builds an optimal balanced 12-bin SAH hierarchy from `(tight_aabb, payload)`
    /// items in `O(N log N)` time, writing proxy handles into `out_proxies`.
    pub(crate) fn rebuild_optimal(
        &mut self,
        items: &[(Aabb, u32)],
        out_proxies: &mut Vec<DynamicBvhProxyId>,
    ) {
        self.clear();
        out_proxies.clear();
        if items.is_empty() {
            return;
        }

        let count = items.len();
        out_proxies.reserve(count);
        self.proxies.reserve(count);
        self.nodes.reserve(count * 2);

        let mut build_items = Vec::with_capacity(count);
        for &(tight, payload) in items {
            let (fat_min, fat_max) = fatten_bounds(tight, self.fatten_margin, Vec3::ZERO);
            let proxy_idx = self.proxies.len() as u32;
            self.proxies.push(ProxySlot {
                tight_min: Vec3A::from(tight.min),
                tight_max: Vec3A::from(tight.max),
                leaf: NULL_NODE,
                payload,
                generation: 0,
                alive: true,
            });
            out_proxies.push(DynamicBvhProxyId {
                index: proxy_idx,
                generation: 0,
            });
            build_items.push(BulkBuildItem {
                proxy_idx,
                fat_min,
                fat_max,
                centroid: 0.5 * (tight.min + tight.max),
            });
        }

        self.live_proxies = count;
        self.root = Self::build_bulk_rec(
            &mut self.nodes,
            &mut self.proxies,
            &mut build_items,
            NULL_NODE,
            0,
        );
    }

    fn build_bulk_rec(
        nodes: &mut Vec<DynamicBvhNode>,
        proxies: &mut [ProxySlot],
        items: &mut [BulkBuildItem],
        parent: u32,
        depth: u32,
    ) -> u32 {
        let node_idx = nodes.len() as u32;
        if items.len() == 1 {
            let it = items[0];
            nodes.push(DynamicBvhNode {
                min: it.fat_min,
                max: it.fat_max,
                parent_or_next: parent,
                left: NULL_NODE,
                right_or_proxy: it.proxy_idx,
                height: 0,
            });
            proxies[it.proxy_idx as usize].leaf = node_idx;
            return node_idx;
        }

        let mut bmin = Vec3A::splat(f32::INFINITY);
        let mut bmax = Vec3A::splat(f32::NEG_INFINITY);
        let mut cmin = Vec3::splat(f32::INFINITY);
        let mut cmax = Vec3::splat(f32::NEG_INFINITY);
        for it in items.iter() {
            bmin = bmin.min(it.fat_min);
            bmax = bmax.max(it.fat_max);
            cmin = cmin.min(it.centroid);
            cmax = cmax.max(it.centroid);
        }

        nodes.push(DynamicBvhNode {
            min: bmin,
            max: bmax,
            parent_or_next: parent,
            left: NULL_NODE,
            right_or_proxy: NULL_NODE,
            height: 1,
        });

        let mid = if items.len() == 2 || depth >= 48 {
            items.len() / 2
        } else {
            Self::partition_bulk_sah(items, bmin, bmax, cmin, cmax)
        };

        let (left_slice, right_slice) = items.split_at_mut(mid);
        let left_idx = Self::build_bulk_rec(nodes, proxies, left_slice, node_idx, depth + 1);
        let right_idx = Self::build_bulk_rec(nodes, proxies, right_slice, node_idx, depth + 1);
        let lh = nodes[left_idx as usize].height;
        let rh = nodes[right_idx as usize].height;
        let node = &mut nodes[node_idx as usize];
        node.left = left_idx;
        node.right_or_proxy = right_idx;
        node.height = 1 + lh.max(rh);
        node_idx
    }

    fn partition_bulk_sah(
        items: &mut [BulkBuildItem],
        bmin: Vec3A,
        bmax: Vec3A,
        cmin: Vec3,
        cmax: Vec3,
    ) -> usize {
        let cspan = cmax - cmin;
        let mut best_cost = f32::INFINITY;
        let mut best_split: Option<(usize, usize, f32, f32)> = None;

        for axis in 0..3 {
            let ext = cspan[axis];
            if ext <= 1e-7 {
                continue;
            }
            let clo = cmin[axis];
            let scale = BULK_SAH_BINS as f32 / ext;
            let mut bin_count = [0_u32; BULK_SAH_BINS];
            let mut bin_min = [Vec3A::splat(f32::INFINITY); BULK_SAH_BINS];
            let mut bin_max = [Vec3A::splat(f32::NEG_INFINITY); BULK_SAH_BINS];
            for it in items.iter() {
                let b = (((it.centroid[axis] - clo) * scale) as usize).min(BULK_SAH_BINS - 1);
                bin_count[b] += 1;
                bin_min[b] = bin_min[b].min(it.fat_min);
                bin_max[b] = bin_max[b].max(it.fat_max);
            }
            let mut l_area = [0.0_f32; BULK_SAH_BINS - 1];
            let mut l_cnt = [0_u32; BULK_SAH_BINS - 1];
            let mut cur_min = Vec3A::splat(f32::INFINITY);
            let mut cur_max = Vec3A::splat(f32::NEG_INFINITY);
            let mut cur_c = 0_u32;
            for i in 0..(BULK_SAH_BINS - 1) {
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
            for i in (0..(BULK_SAH_BINS - 1)).rev() {
                if bin_count[i + 1] > 0 {
                    cur_c += bin_count[i + 1];
                    cur_min = cur_min.min(bin_min[i + 1]);
                    cur_max = cur_max.max(bin_max[i + 1]);
                }
                if l_cnt[i] == 0 || cur_c == 0 {
                    continue;
                }
                let cost =
                    l_area[i] * (l_cnt[i] as f32) + half_area_3a(cur_min, cur_max) * (cur_c as f32);
                if cost < best_cost {
                    best_cost = cost;
                    best_split = Some((axis, i, clo, scale));
                }
            }
        }

        if let Some((axis, sbin, clo, scale)) = best_split {
            let mut l = 0_usize;
            let mut r = items.len();
            while l < r {
                let b = (((items[l].centroid[axis] - clo) * scale) as usize).min(BULK_SAH_BINS - 1);
                if b <= sbin {
                    l += 1;
                } else {
                    r -= 1;
                    items.swap(l, r);
                }
            }
            if l > 0 && l < items.len() {
                return l;
            }
        }

        let ext = bmax - bmin;
        let axis = if ext.x >= ext.y && ext.x >= ext.z {
            0
        } else if ext.y >= ext.z {
            1
        } else {
            2
        };
        let mid = items.len() / 2;
        items.select_nth_unstable_by(mid, |a, b| {
            a.centroid[axis]
                .total_cmp(&b.centroid[axis])
                .then_with(|| a.proxy_idx.cmp(&b.proxy_idx))
        });
        mid
    }

    /// Branch-and-bound Surface Area Heuristic (SAH) sibling search (Catto GDC 2019).
    pub(super) fn find_best_sibling(&mut self, leaf_min: Vec3A, leaf_max: Vec3A) -> u32 {
        let root = self.root;
        let leaf_area = half_area_3a(leaf_min, leaf_max);
        let root_node = &self.nodes[root as usize];
        let root_combined = half_area_3a(root_node.min.min(leaf_min), root_node.max.max(leaf_max));

        let mut best_node = root;
        let mut best_cost = root_combined;

        self.sah_stack.clear();
        if !root_node.is_leaf() {
            let root_area = half_area_3a(root_node.min, root_node.max);
            let inherited = root_combined - root_area;
            if inherited + leaf_area < best_cost {
                self.sah_stack.push((root_node.right_or_proxy, inherited));
                self.sah_stack.push((root_node.left, inherited));
            }
        }

        while let Some((curr_idx, inherited_cost)) = self.sah_stack.pop() {
            if inherited_cost + leaf_area >= best_cost {
                continue;
            }
            let curr = &self.nodes[curr_idx as usize];
            let combined_area = half_area_3a(curr.min.min(leaf_min), curr.max.max(leaf_max));
            let cost = combined_area + inherited_cost;
            if cost < best_cost || (cost <= best_cost && curr_idx < best_node) {
                best_cost = cost;
                best_node = curr_idx;
            }
            if !curr.is_leaf() {
                let curr_area = half_area_3a(curr.min, curr.max);
                let child_inherited = inherited_cost + (combined_area - curr_area);
                if child_inherited + leaf_area < best_cost {
                    let left = curr.left;
                    let right = curr.right_or_proxy;
                    let ln = &self.nodes[left as usize];
                    let rn = &self.nodes[right as usize];
                    let l_comb = half_area_3a(ln.min.min(leaf_min), ln.max.max(leaf_max));
                    let r_comb = half_area_3a(rn.min.min(leaf_min), rn.max.max(leaf_max));
                    if l_comb <= r_comb {
                        self.sah_stack.push((right, child_inherited));
                        self.sah_stack.push((left, child_inherited));
                    } else {
                        self.sah_stack.push((left, child_inherited));
                        self.sah_stack.push((right, child_inherited));
                    }
                }
            }
        }

        best_node
    }

    pub(super) fn insert_leaf(&mut self, leaf: u32) {
        if self.root == NULL_NODE {
            self.root = leaf;
            self.nodes[leaf as usize].parent_or_next = NULL_NODE;
            return;
        }

        let leaf_min = self.nodes[leaf as usize].min;
        let leaf_max = self.nodes[leaf as usize].max;
        let sibling = self.find_best_sibling(leaf_min, leaf_max);

        let old_parent = self.nodes[sibling as usize].parent_or_next;
        let sib_min = self.nodes[sibling as usize].min;
        let sib_max = self.nodes[sibling as usize].max;
        let sib_h = self.nodes[sibling as usize].height;

        let new_parent = self.alloc_node(DynamicBvhNode {
            min: leaf_min.min(sib_min),
            max: leaf_max.max(sib_max),
            parent_or_next: old_parent,
            left: sibling,
            right_or_proxy: leaf,
            height: sib_h + 1,
        });

        self.nodes[sibling as usize].parent_or_next = new_parent;
        self.nodes[leaf as usize].parent_or_next = new_parent;

        if old_parent != NULL_NODE {
            if self.nodes[old_parent as usize].left == sibling {
                self.nodes[old_parent as usize].left = new_parent;
            } else {
                self.nodes[old_parent as usize].right_or_proxy = new_parent;
            }
        } else {
            self.root = new_parent;
        }

        self.refit_ancestors(new_parent);
    }

    pub(super) fn remove_leaf(&mut self, leaf: u32) {
        if leaf == self.root {
            self.root = NULL_NODE;
            return;
        }

        let parent = self.nodes[leaf as usize].parent_or_next;
        let grand_parent = self.nodes[parent as usize].parent_or_next;
        let sibling = if self.nodes[parent as usize].left == leaf {
            self.nodes[parent as usize].right_or_proxy
        } else {
            self.nodes[parent as usize].left
        };

        if grand_parent != NULL_NODE {
            if self.nodes[grand_parent as usize].left == parent {
                self.nodes[grand_parent as usize].left = sibling;
            } else {
                self.nodes[grand_parent as usize].right_or_proxy = sibling;
            }
            self.nodes[sibling as usize].parent_or_next = grand_parent;
            self.free_node_slot(parent);
            self.refit_ancestors(grand_parent);
        } else {
            self.root = sibling;
            self.nodes[sibling as usize].parent_or_next = NULL_NODE;
            self.free_node_slot(parent);
        }
    }

    pub(super) fn refit_ancestors(&mut self, mut idx: u32) {
        while idx != NULL_NODE {
            idx = self.balance(idx);
            let left = self.nodes[idx as usize].left;
            let right = self.nodes[idx as usize].right_or_proxy;
            let l_min = self.nodes[left as usize].min;
            let l_max = self.nodes[left as usize].max;
            let l_h = self.nodes[left as usize].height;
            let r_min = self.nodes[right as usize].min;
            let r_max = self.nodes[right as usize].max;
            let r_h = self.nodes[right as usize].height;

            let node = &mut self.nodes[idx as usize];
            node.min = l_min.min(r_min);
            node.max = l_max.max(r_max);
            node.height = 1 + l_h.max(r_h);
            idx = node.parent_or_next;
        }
    }

    /// Performs a SAH-preserving tree rotation when `|height(left) - height(right)| > 1` AND the
    /// rotation either improves (or maintains) internal surface area or remedies extreme height
    /// imbalance (`height > EMERGENCY_ROTATE_HEIGHT && |balance| > EMERGENCY_IMBALANCE`).
    fn balance(&mut self, a: u32) -> u32 {
        let node_a = self.nodes[a as usize];
        if node_a.is_leaf() || node_a.height < 2 {
            return a;
        }
        let b = node_a.left;
        let c = node_a.right_or_proxy;
        let nb = self.nodes[b as usize];
        let nc = self.nodes[c as usize];
        let balance = nc.height - nb.height;

        if balance > 1 {
            let f = nc.left;
            let g = nc.right_or_proxy;
            let nf = self.nodes[f as usize];
            let ng = self.nodes[g as usize];

            let area_c = half_area_3a(nc.min, nc.max);
            let area_bg = half_area_3a(nb.min.min(ng.min), nb.max.max(ng.max));
            let area_bf = half_area_3a(nb.min.min(nf.min), nb.max.max(nf.max));
            let pair_bg = area_bg < area_bf || (area_bg <= area_bf && nf.height > ng.height);
            let best_area = if pair_bg { area_bg } else { area_bf };

            if best_area > area_c
                && !(node_a.height > EMERGENCY_ROTATE_HEIGHT && balance > EMERGENCY_IMBALANCE)
            {
                return a;
            }

            self.nodes[c as usize].left = a;
            self.nodes[c as usize].parent_or_next = node_a.parent_or_next;
            self.nodes[a as usize].parent_or_next = c;

            if node_a.parent_or_next != NULL_NODE {
                let p = node_a.parent_or_next as usize;
                if self.nodes[p].left == a {
                    self.nodes[p].left = c;
                } else {
                    self.nodes[p].right_or_proxy = c;
                }
            } else {
                self.root = c;
            }

            if pair_bg {
                self.nodes[c as usize].right_or_proxy = f;
                self.nodes[a as usize].right_or_proxy = g;
                self.nodes[g as usize].parent_or_next = a;
                self.recompute_internal(a, b, g);
                self.recompute_internal(c, a, f);
            } else {
                self.nodes[c as usize].right_or_proxy = g;
                self.nodes[a as usize].right_or_proxy = f;
                self.nodes[f as usize].parent_or_next = a;
                self.recompute_internal(a, b, f);
                self.recompute_internal(c, a, g);
            }
            return c;
        }

        if balance < -1 {
            let d = nb.left;
            let e = nb.right_or_proxy;
            let nd = self.nodes[d as usize];
            let ne = self.nodes[e as usize];

            let area_b = half_area_3a(nb.min, nb.max);
            let area_ce = half_area_3a(nc.min.min(ne.min), nc.max.max(ne.max));
            let area_cd = half_area_3a(nc.min.min(nd.min), nc.max.max(nd.max));
            let pair_ce = area_ce < area_cd || (area_ce <= area_cd && nd.height > ne.height);
            let best_area = if pair_ce { area_ce } else { area_cd };

            if best_area > area_b
                && !(node_a.height > EMERGENCY_ROTATE_HEIGHT && balance < -EMERGENCY_IMBALANCE)
            {
                return a;
            }

            self.nodes[b as usize].left = a;
            self.nodes[b as usize].parent_or_next = node_a.parent_or_next;
            self.nodes[a as usize].parent_or_next = b;

            if node_a.parent_or_next != NULL_NODE {
                let p = node_a.parent_or_next as usize;
                if self.nodes[p].left == a {
                    self.nodes[p].left = b;
                } else {
                    self.nodes[p].right_or_proxy = b;
                }
            } else {
                self.root = b;
            }

            if pair_ce {
                self.nodes[b as usize].right_or_proxy = d;
                self.nodes[a as usize].left = e;
                self.nodes[e as usize].parent_or_next = a;
                self.recompute_internal(a, e, c);
                self.recompute_internal(b, a, d);
            } else {
                self.nodes[b as usize].right_or_proxy = e;
                self.nodes[a as usize].left = d;
                self.nodes[d as usize].parent_or_next = a;
                self.recompute_internal(a, d, c);
                self.recompute_internal(b, a, e);
            }
            return b;
        }

        a
    }

    #[inline]
    fn recompute_internal(&mut self, node_idx: u32, child1: u32, child2: u32) {
        let c1 = self.nodes[child1 as usize];
        let c2 = self.nodes[child2 as usize];
        let n = &mut self.nodes[node_idx as usize];
        n.min = c1.min.min(c2.min);
        n.max = c1.max.max(c2.max);
        n.height = 1 + c1.height.max(c2.height);
    }

    /// Dual-tree self-overlap traversal visiting each unordered distinct pair `(payload_a, payload_b)`
    /// of leaves whose exact `tight_aabb`s overlap (`O(N + K)` without redundant top-of-tree walks).
    pub(crate) fn query_self_tight_raw(&self, mut visit_pair: impl FnMut(u32, u32)) {
        if self.root == NULL_NODE || self.live_proxies < 2 {
            return;
        }
        let mut stack = [(0_u32, 0_u32); 256];
        stack[0] = (self.root, self.root);
        let mut sp = 1_usize;

        while sp > 0 {
            sp -= 1;
            let (ia, ib) = stack[sp];
            if ia == ib {
                let n = &self.nodes[ia as usize];
                if n.is_leaf() {
                    continue;
                }
                let l = n.left;
                let r = n.right_or_proxy;
                let nl = &self.nodes[l as usize];
                let nr = &self.nodes[r as usize];
                let lr_over = (nl.min.cmple(nr.max) & nl.max.cmpge(nr.min)).all();
                if sp + 3 <= stack.len() {
                    if !nr.is_leaf() {
                        stack[sp] = (r, r);
                        sp += 1;
                    }
                    if lr_over {
                        stack[sp] = (l, r);
                        sp += 1;
                    }
                    if !nl.is_leaf() {
                        stack[sp] = (l, l);
                        sp += 1;
                    }
                } else {
                    self.query_self_deep(l, l, &mut visit_pair);
                    if lr_over {
                        self.query_self_deep(l, r, &mut visit_pair);
                    }
                    self.query_self_deep(r, r, &mut visit_pair);
                }
                continue;
            }

            let na = &self.nodes[ia as usize];
            let nb = &self.nodes[ib as usize];
            if !(na.min.cmple(nb.max) & na.max.cmpge(nb.min)).all() {
                continue;
            }

            match (na.is_leaf(), nb.is_leaf()) {
                (true, true) => {
                    let sa = &self.proxies[na.right_or_proxy as usize];
                    let sb = &self.proxies[nb.right_or_proxy as usize];
                    if (sa.tight_min.cmple(sb.tight_max) & sa.tight_max.cmpge(sb.tight_min)).all() {
                        visit_pair(sa.payload, sb.payload);
                    }
                }
                (true, false) => {
                    if sp + 2 <= stack.len() {
                        stack[sp] = (ia, nb.right_or_proxy);
                        stack[sp + 1] = (ia, nb.left);
                        sp += 2;
                    } else {
                        self.query_self_deep(ia, nb.left, &mut visit_pair);
                        self.query_self_deep(ia, nb.right_or_proxy, &mut visit_pair);
                    }
                }
                (false, true) => {
                    if sp + 2 <= stack.len() {
                        stack[sp] = (na.right_or_proxy, ib);
                        stack[sp + 1] = (na.left, ib);
                        sp += 2;
                    } else {
                        self.query_self_deep(na.left, ib, &mut visit_pair);
                        self.query_self_deep(na.right_or_proxy, ib, &mut visit_pair);
                    }
                }
                (false, false) => {
                    if na.height >= nb.height {
                        if sp + 2 <= stack.len() {
                            stack[sp] = (na.right_or_proxy, ib);
                            stack[sp + 1] = (na.left, ib);
                            sp += 2;
                        } else {
                            self.query_self_deep(na.left, ib, &mut visit_pair);
                            self.query_self_deep(na.right_or_proxy, ib, &mut visit_pair);
                        }
                    } else if sp + 2 <= stack.len() {
                        stack[sp] = (ia, nb.right_or_proxy);
                        stack[sp + 1] = (ia, nb.left);
                        sp += 2;
                    } else {
                        self.query_self_deep(ia, nb.left, &mut visit_pair);
                        self.query_self_deep(ia, nb.right_or_proxy, &mut visit_pair);
                    }
                }
            }
        }
    }

    #[cold]
    fn query_self_deep(&self, start_a: u32, start_b: u32, visit_pair: &mut impl FnMut(u32, u32)) {
        let mut stack = vec![(start_a, start_b)];
        while let Some((ia, ib)) = stack.pop() {
            if ia == ib {
                let n = &self.nodes[ia as usize];
                if !n.is_leaf() {
                    stack.push((n.right_or_proxy, n.right_or_proxy));
                    stack.push((n.left, n.right_or_proxy));
                    stack.push((n.left, n.left));
                }
                continue;
            }
            let na = &self.nodes[ia as usize];
            let nb = &self.nodes[ib as usize];
            if !(na.min.cmple(nb.max) & na.max.cmpge(nb.min)).all() {
                continue;
            }
            match (na.is_leaf(), nb.is_leaf()) {
                (true, true) => {
                    let sa = &self.proxies[na.right_or_proxy as usize];
                    let sb = &self.proxies[nb.right_or_proxy as usize];
                    if (sa.tight_min.cmple(sb.tight_max) & sa.tight_max.cmpge(sb.tight_min)).all() {
                        visit_pair(sa.payload, sb.payload);
                    }
                }
                (true, false) => {
                    stack.push((ia, nb.right_or_proxy));
                    stack.push((ia, nb.left));
                }
                (false, true) => {
                    stack.push((na.right_or_proxy, ib));
                    stack.push((na.left, ib));
                }
                (false, false) => {
                    if na.height >= nb.height {
                        stack.push((na.right_or_proxy, ib));
                        stack.push((na.left, ib));
                    } else {
                        stack.push((ia, nb.right_or_proxy));
                        stack.push((ia, nb.left));
                    }
                }
            }
        }
    }

    #[inline]
    pub(crate) fn raw_node_overlaps(&self, node_idx: u32, qmin: Vec3A, qmax: Vec3A) -> bool {
        let n = &self.nodes[node_idx as usize];
        (n.min.cmple(qmax) & n.max.cmpge(qmin)).all()
    }

    #[inline]
    pub(crate) fn root_raw_index(&self) -> Option<u32> {
        (self.root != NULL_NODE).then_some(self.root)
    }

    #[inline]
    pub(crate) fn raw_node_bounds_and_children(
        &self,
        node_idx: u32,
    ) -> (Vec3A, Vec3A, Option<(u32, u32)>, u32) {
        let n = &self.nodes[node_idx as usize];
        let children = (!n.is_leaf()).then_some((n.left, n.right_or_proxy));
        (n.min, n.max, children, n.right_or_proxy)
    }

    #[inline]
    pub(crate) fn raw_proxy_tight_and_payload(&self, proxy_idx: u32) -> (Vec3A, Vec3A, u32) {
        let s = &self.proxies[proxy_idx as usize];
        (s.tight_min, s.tight_max, s.payload)
    }

    #[cfg(test)]
    pub(crate) fn validate_invariants(&self) -> bool {
        if self.root == NULL_NODE {
            return self.live_proxies == 0;
        }
        if self.nodes[self.root as usize].parent_or_next != NULL_NODE {
            return false;
        }
        let mut count = 0_usize;
        if !self.validate_subtree(self.root, &mut count) {
            return false;
        }
        count == self.live_proxies
    }

    #[cfg(test)]
    fn validate_subtree(&self, idx: u32, leaf_count: &mut usize) -> bool {
        let Some(node) = self.nodes.get(idx as usize) else {
            return false;
        };
        if node.height < 0 {
            return false;
        }
        if node.is_leaf() {
            *leaf_count += 1;
            let Some(slot) = self.proxies.get(node.right_or_proxy as usize) else {
                return false;
            };
            return slot.alive
                && slot.leaf == idx
                && (node.min.cmple(slot.tight_min) & node.max.cmpge(slot.tight_max)).all();
        }
        let left = node.left;
        let right = node.right_or_proxy;
        let (Some(ln), Some(rn)) = (
            self.nodes.get(left as usize),
            self.nodes.get(right as usize),
        ) else {
            return false;
        };
        if ln.parent_or_next != idx || rn.parent_or_next != idx {
            return false;
        }
        let expected_h = 1 + ln.height.max(rn.height);
        if node.height != expected_h {
            return false;
        }
        let encloses_l = (node.min.cmple(ln.min) & node.max.cmpge(ln.max)).all();
        let encloses_r = (node.min.cmple(rn.min) & node.max.cmpge(rn.max)).all();
        encloses_l
            && encloses_r
            && self.validate_subtree(left, leaf_count)
            && self.validate_subtree(right, leaf_count)
    }
}
