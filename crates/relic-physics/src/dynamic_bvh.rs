//! Dynamic fattened-AABB Bounding Volume Hierarchy ([`DynamicBvh`], [`DynamicAabbTree`]) with
//! branch-and-bound Surface Area Heuristic (SAH) insertion, AVL height-balancing rotations,
//! incremental ancestor refitting for local motion, and `O(log N)` spatial overlap & ray queries.

use glam::{Vec3, Vec3A};
use relic_core::{Aabb, Ray};

mod balance;

/// Default world-space fattening margin (`8 cm`) added around tight leaf [`Aabb`]s so resting
/// jitter and small sub-frame motions require zero tree topology updates.
pub const DEFAULT_FATTEN_MARGIN: f32 = 0.08;

/// Multiplier applied to per-step displacement when expanding a moving proxy's fattened [`Aabb`].
const FATTEN_DISPLACEMENT_MULT: f32 = 2.0;

/// Maximum directional displacement expansion (`1.0 m`) so high-speed projectiles do not create
/// overly wide persistent fat boxes across subsequent slow frames.
const MAX_DISPLACEMENT_FATTEN: f32 = 1.0;

/// Maximum ratio of `area(parent)` to `area(leaf) + area(sibling)` under which an out-of-margin
/// leaf is refitted in place along its ancestor chain rather than removed and SAH-reinserted.
/// Comparing against the sum of child areas (rather than previous parent area) prevents unbounded
/// compounding parent bloat when two initially adjacent siblings travel in opposite directions.
const REFIT_MAX_DEAD_SPACE_RATIO: f32 = 2.2;

const NULL_NODE: u32 = u32::MAX;
const TRAVERSAL_STACK_CAP: usize = 128;
const SLAB_PAD_EPS: f32 = 2e-6;

/// Alias for [`DynamicBvh`]: dynamic fattened-AABB tree for broadphase and spatial queries.
pub type DynamicAabbTree = DynamicBvh;

/// Generational proxy handle identifying a leaf inserted into a [`DynamicBvh`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct DynamicBvhProxyId {
    index: u32,
    generation: u32,
}

impl DynamicBvhProxyId {
    pub(crate) const SENTINEL: Self = Self {
        index: NULL_NODE,
        generation: u32::MAX,
    };

    /// Raw zero-based proxy slot index.
    #[inline]
    pub const fn index(self) -> usize {
        self.index as usize
    }

    /// Proxy slot generation counter.
    #[inline]
    pub const fn generation(self) -> u32 {
        self.generation
    }
}

/// Outcome of a [`DynamicBvh::update`] call on a moved proxy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DynamicBvhUpdate {
    /// The new tight [`Aabb`] remained enclosed within the leaf's existing fattened [`Aabb`]
    /// (`O(1)` tight-bound update, zero tree traversal).
    Unchanged,
    /// The leaf expanded locally and its ancestor chain was refitted and rebalanced in `O(height)`.
    Refitted,
    /// The leaf migrated far enough to warrant removal and branch-and-bound SAH reinsertion (`O(log N)`).
    Reinserted,
}

/// Compact 48-byte SIMD-aligned binary BVH node.
#[derive(Clone, Copy, Debug)]
struct DynamicBvhNode {
    min: Vec3A,
    max: Vec3A,
    /// Parent node index (`NULL_NODE` for root), or next free node when `height == -1`.
    parent_or_next: u32,
    /// Left child index for internal nodes (`height > 0`).
    left: u32,
    /// Right child index for internal nodes (`height > 0`), or proxy index for leaves (`height == 0`).
    right_or_proxy: u32,
    /// `0` = leaf, `> 0` = subtree height, `-1` = free slot.
    height: i32,
}

impl DynamicBvhNode {
    #[inline]
    const fn is_leaf(&self) -> bool {
        self.height == 0
    }

    #[inline]
    fn aabb(&self) -> Aabb {
        Aabb {
            min: Vec3::from(self.min),
            max: Vec3::from(self.max),
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct ProxySlot {
    tight_min: Vec3A,
    tight_max: Vec3A,
    leaf: u32,
    payload: u32,
    generation: u32,
    alive: bool,
}

#[inline]
fn half_area_3a(min: Vec3A, max: Vec3A) -> f32 {
    let e = (max - min).max(Vec3A::ZERO);
    e.x * e.y + e.y * e.z + e.z * e.x
}

#[inline]
fn fatten_bounds(tight: Aabb, margin: f32, displacement: Vec3) -> (Vec3A, Vec3A) {
    let m = Vec3::splat(margin.max(0.0));
    let mut min = tight.min - m;
    let mut max = tight.max + m;
    if displacement.is_finite() {
        let d = (displacement * FATTEN_DISPLACEMENT_MULT).clamp(
            Vec3::splat(-MAX_DISPLACEMENT_FATTEN),
            Vec3::splat(MAX_DISPLACEMENT_FATTEN),
        );
        min += d.min(Vec3::ZERO);
        max += d.max(Vec3::ZERO);
    }
    (Vec3A::from(min), Vec3A::from(max))
}

#[derive(Clone, Copy)]
struct RaySlabPrecomp {
    inv_dir_v: Vec3,
    min_bias_v: Vec3,
    max_bias_v: Vec3,
    origin: [f32; 3],
    inv_dir: [f32; 3],
    parallel: [bool; 3],
    has_parallel: bool,
    pad: [f32; 3],
}

impl RaySlabPrecomp {
    #[inline]
    fn new(ray: &Ray, pad: Vec3) -> Self {
        let origin = ray.origin.to_array();
        let dir = ray.dir.to_array();
        let mut inv_dir = [0.0_f32; 3];
        let mut parallel = [false; 3];
        let mut has_parallel = false;
        for axis in 0..3 {
            if dir[axis].abs() < 1e-12 {
                parallel[axis] = true;
                has_parallel = true;
            } else {
                inv_dir[axis] = 1.0 / dir[axis];
            }
        }
        let inv_dir_v = Vec3::from_array(inv_dir);
        let min_bias_v = -(ray.origin + pad) * inv_dir_v;
        let max_bias_v = -(ray.origin - pad) * inv_dir_v;
        Self {
            inv_dir_v,
            min_bias_v,
            max_bias_v,
            origin,
            inv_dir,
            parallel,
            has_parallel,
            pad: pad.to_array(),
        }
    }

    #[inline]
    fn intersect(&self, min_3a: Vec3A, max_3a: Vec3A, max_t: f32) -> Option<f32> {
        let min_v = Vec3::from(min_3a);
        let max_v = Vec3::from(max_3a);
        if !self.has_parallel {
            let t0 = min_v * self.inv_dir_v + self.min_bias_v;
            let t1 = max_v * self.inv_dir_v + self.max_bias_v;
            let near = t0.min(t1);
            let far = t0.max(t1);
            let t_enter = near.max_element();
            let t_exit = far.min_element();
            return if t_enter <= t_exit && t_exit >= 0.0 && t_enter <= max_t {
                Some(t_enter.max(0.0))
            } else {
                None
            };
        }

        let mut t_enter = f32::NEG_INFINITY;
        let mut t_exit = f32::INFINITY;
        for axis in 0..3 {
            let p_axis = self.pad[axis];
            let lo = min_v[axis] - p_axis;
            let hi = max_v[axis] + p_axis;
            let o = self.origin[axis];
            if self.parallel[axis] {
                if o < lo || o > hi {
                    return None;
                }
            } else {
                let inv = self.inv_dir[axis];
                let t0 = (lo - o) * inv;
                let t1 = (hi - o) * inv;
                let (near_t, far_t) = if t0 <= t1 { (t0, t1) } else { (t1, t0) };
                if near_t > t_enter {
                    t_enter = near_t;
                }
                if far_t < t_exit {
                    t_exit = far_t;
                }
                if t_enter > t_exit {
                    return None;
                }
            }
        }
        if t_enter <= t_exit && t_exit >= 0.0 && t_enter <= max_t {
            Some(t_enter.max(0.0))
        } else {
            None
        }
    }
}

/// Arena-backed dynamic fattened-AABB bounding volume hierarchy supporting `O(1)` in-margin updates,
/// `O(height)` incremental ancestor refits, `O(log N)` branch-and-bound SAH insertions, and
/// `O(log N)` overlap and ray queries with zero steady-state heap allocations.
#[derive(Clone, Debug)]
pub struct DynamicBvh {
    nodes: Vec<DynamicBvhNode>,
    free_node: u32,
    root: u32,
    proxies: Vec<ProxySlot>,
    free_proxies: Vec<u32>,
    live_proxies: usize,
    fatten_margin: f32,
    sah_stack: Vec<(u32, f32)>,
}

impl Default for DynamicBvh {
    fn default() -> Self {
        Self::new()
    }
}

impl DynamicBvh {
    /// Creates an empty [`DynamicBvh`] using [`DEFAULT_FATTEN_MARGIN`].
    pub fn new() -> Self {
        Self::with_fatten_margin(DEFAULT_FATTEN_MARGIN)
    }

    /// Creates an empty [`DynamicBvh`] with a custom leaf fattening `margin` (`>= 0.0`).
    pub fn with_fatten_margin(margin: f32) -> Self {
        Self {
            nodes: Vec::new(),
            free_node: NULL_NODE,
            root: NULL_NODE,
            proxies: Vec::new(),
            free_proxies: Vec::new(),
            live_proxies: 0,
            fatten_margin: if margin.is_finite() {
                margin.max(0.0)
            } else {
                DEFAULT_FATTEN_MARGIN
            },
            sah_stack: Vec::with_capacity(64),
        }
    }

    /// Clears all nodes and proxies while retaining arena capacity.
    pub fn clear(&mut self) {
        self.nodes.clear();
        self.free_node = NULL_NODE;
        self.root = NULL_NODE;
        self.proxies.clear();
        self.free_proxies.clear();
        self.live_proxies = 0;
    }

    /// Number of live proxies currently stored in the tree.
    #[inline]
    pub const fn proxy_count(&self) -> usize {
        self.live_proxies
    }

    /// Whether the tree holds zero live proxies.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.live_proxies == 0
    }

    /// Height of the balanced binary hierarchy (`0` when empty or holding a single leaf).
    #[inline]
    pub fn height(&self) -> u32 {
        if self.root == NULL_NODE {
            0
        } else {
            self.nodes[self.root as usize].height.max(0) as u32
        }
    }

    /// Root fattened [`Aabb`] enclosing the entire hierarchy, or `None` when empty.
    #[inline]
    pub fn root_aabb(&self) -> Option<Aabb> {
        (self.root != NULL_NODE).then(|| self.nodes[self.root as usize].aabb())
    }

    /// Looks up the exact tight [`Aabb`] of `proxy`.
    #[inline]
    pub fn tight_aabb(&self, proxy: DynamicBvhProxyId) -> Option<Aabb> {
        let slot = self.proxy_slot(proxy)?;
        Some(Aabb {
            min: Vec3::from(slot.tight_min),
            max: Vec3::from(slot.tight_max),
        })
    }

    /// Looks up the fattened leaf [`Aabb`] of `proxy`.
    #[inline]
    pub fn fat_aabb(&self, proxy: DynamicBvhProxyId) -> Option<Aabb> {
        let slot = self.proxy_slot(proxy)?;
        self.nodes.get(slot.leaf as usize).map(DynamicBvhNode::aabb)
    }

    /// Looks up the user `payload` integer associated with `proxy`.
    #[inline]
    pub fn payload(&self, proxy: DynamicBvhProxyId) -> Option<u32> {
        self.proxy_slot(proxy).map(|s| s.payload)
    }

    /// Inserts a new proxy with `tight_aabb` and user `payload` using branch-and-bound SAH.
    pub fn insert(&mut self, tight_aabb: Aabb, payload: u32) -> DynamicBvhProxyId {
        self.insert_with_displacement(tight_aabb, Vec3::ZERO, payload)
    }

    /// Inserts a new proxy whose initial fattened [`Aabb`] also accounts for `displacement`.
    pub fn insert_with_displacement(
        &mut self,
        tight_aabb: Aabb,
        displacement: Vec3,
        payload: u32,
    ) -> DynamicBvhProxyId {
        let (fat_min, fat_max) = fatten_bounds(tight_aabb, self.fatten_margin, displacement);
        let tight_min = Vec3A::from(tight_aabb.min);
        let tight_max = Vec3A::from(tight_aabb.max);

        let proxy_idx = if let Some(idx) = self.free_proxies.pop() {
            idx
        } else {
            let idx = self.proxies.len() as u32;
            self.proxies.push(ProxySlot {
                tight_min,
                tight_max,
                leaf: NULL_NODE,
                payload,
                generation: 0,
                alive: false,
            });
            idx
        };

        let leaf = self.alloc_node(DynamicBvhNode {
            min: fat_min,
            max: fat_max,
            parent_or_next: NULL_NODE,
            left: NULL_NODE,
            right_or_proxy: proxy_idx,
            height: 0,
        });

        let generation = {
            let slot = &mut self.proxies[proxy_idx as usize];
            slot.tight_min = tight_min;
            slot.tight_max = tight_max;
            slot.leaf = leaf;
            slot.payload = payload;
            slot.alive = true;
            slot.generation
        };
        self.live_proxies += 1;
        self.insert_leaf(leaf);

        DynamicBvhProxyId {
            index: proxy_idx,
            generation,
        }
    }

    /// Removes `proxy` from the hierarchy, returning `true` if it was live.
    pub fn remove(&mut self, proxy: DynamicBvhProxyId) -> bool {
        let Some(slot) = self.proxies.get_mut(proxy.index as usize) else {
            return false;
        };
        if !slot.alive || slot.generation != proxy.generation {
            return false;
        }
        let leaf = slot.leaf;
        slot.alive = false;
        slot.leaf = NULL_NODE;
        slot.generation = slot.generation.wrapping_add(1);
        self.free_proxies.push(proxy.index);
        self.live_proxies = self.live_proxies.saturating_sub(1);

        self.remove_leaf(leaf);
        self.free_node_slot(leaf);
        true
    }

    /// Updates `proxy`'s tight [`Aabb`] after moving by `displacement`.
    ///
    /// * Returns [`DynamicBvhUpdate::Unchanged`] in `O(1)` if `tight_aabb` still fits inside the
    ///   leaf's fattened [`Aabb`].
    /// * Returns [`DynamicBvhUpdate::Refitted`] in `O(height)` if the leaf moved locally without
    ///   introducing excessive dead space relative to its sibling's surface area.
    /// * Returns [`DynamicBvhUpdate::Reinserted`] in `O(log N)` via remove + SAH reinsert otherwise.
    pub fn update(
        &mut self,
        proxy: DynamicBvhProxyId,
        tight_aabb: Aabb,
        displacement: Vec3,
    ) -> Option<DynamicBvhUpdate> {
        let slot = self.proxies.get_mut(proxy.index as usize)?;
        if !slot.alive || slot.generation != proxy.generation {
            return None;
        }
        let tight_min = Vec3A::from(tight_aabb.min);
        let tight_max = Vec3A::from(tight_aabb.max);
        slot.tight_min = tight_min;
        slot.tight_max = tight_max;
        let leaf = slot.leaf;

        let leaf_node = &self.nodes[leaf as usize];
        if (leaf_node.min.cmple(tight_min) & leaf_node.max.cmpge(tight_max)).all() {
            return Some(DynamicBvhUpdate::Unchanged);
        }

        let (fat_min, fat_max) = fatten_bounds(tight_aabb, self.fatten_margin, displacement);
        let parent = leaf_node.parent_or_next;
        if parent == NULL_NODE {
            self.nodes[leaf as usize].min = fat_min;
            self.nodes[leaf as usize].max = fat_max;
            return Some(DynamicBvhUpdate::Refitted);
        }

        // Compare merged parent surface area against the sum of the two children's areas so
        // diverging siblings cannot compound parent bloat across frames.
        let p_node = self.nodes[parent as usize];
        let sibling = if p_node.left == leaf {
            p_node.right_or_proxy
        } else {
            p_node.left
        };
        let sib_node = self.nodes[sibling as usize];
        let new_p_min = fat_min.min(sib_node.min);
        let new_p_max = fat_max.max(sib_node.max);
        let children_area_sum =
            (half_area_3a(fat_min, fat_max) + half_area_3a(sib_node.min, sib_node.max)).max(1e-12);
        let new_parent_area = half_area_3a(new_p_min, new_p_max);

        if new_parent_area <= children_area_sum * REFIT_MAX_DEAD_SPACE_RATIO {
            self.nodes[leaf as usize].min = fat_min;
            self.nodes[leaf as usize].max = fat_max;
            self.refit_ancestors(parent);
            return Some(DynamicBvhUpdate::Refitted);
        }

        self.remove_leaf(leaf);
        self.nodes[leaf as usize].min = fat_min;
        self.nodes[leaf as usize].max = fat_max;
        self.insert_leaf(leaf);
        Some(DynamicBvhUpdate::Reinserted)
    }

    /// Recomputes all internal node bounds bottom-up from current leaf fattened bounds in `O(N)`.
    pub fn refit_all(&mut self) {
        if self.root == NULL_NODE {
            return;
        }
        // Post-order stack traversal.
        let mut order = Vec::with_capacity(self.nodes.len());
        let mut stack = vec![self.root];
        while let Some(idx) = stack.pop() {
            let n = &self.nodes[idx as usize];
            if !n.is_leaf() {
                order.push(idx);
                stack.push(n.left);
                stack.push(n.right_or_proxy);
            }
        }
        for &idx in order.iter().rev() {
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
        }
    }

    /// Visits every live proxy whose exact `tight_aabb` overlaps `query_aabb` in `O(log N)`.
    pub fn query_aabb(&self, query_aabb: &Aabb, mut visit: impl FnMut(DynamicBvhProxyId, u32)) {
        let qmin = Vec3A::from(query_aabb.min);
        let qmax = Vec3A::from(query_aabb.max);
        self.query_raw_3a(qmin, qmax, |proxy_idx| {
            let slot = &self.proxies[proxy_idx as usize];
            if (slot.tight_min.cmple(qmax) & slot.tight_max.cmpge(qmin)).all() {
                visit(
                    DynamicBvhProxyId {
                        index: proxy_idx,
                        generation: slot.generation,
                    },
                    slot.payload,
                );
            }
        });
    }

    /// Fast internal raw-proxy query against SIMD `(qmin, qmax)` checking exact `tight_aabb` at leaves.
    #[inline]
    pub(crate) fn query_tight_raw(
        &self,
        qmin: Vec3A,
        qmax: Vec3A,
        mut visit_payload: impl FnMut(u32, u32),
    ) {
        self.query_raw_3a(qmin, qmax, |proxy_idx| {
            let slot = &self.proxies[proxy_idx as usize];
            if (slot.tight_min.cmple(qmax) & slot.tight_max.cmpge(qmin)).all() {
                visit_payload(proxy_idx, slot.payload);
            }
        });
    }

    #[inline]
    fn query_raw_3a(&self, qmin: Vec3A, qmax: Vec3A, mut visit_leaf_proxy: impl FnMut(u32)) {
        if self.root == NULL_NODE {
            return;
        }
        let root_node = &self.nodes[self.root as usize];
        if !(root_node.min.cmple(qmax) & root_node.max.cmpge(qmin)).all() {
            return;
        }
        if root_node.is_leaf() {
            visit_leaf_proxy(root_node.right_or_proxy);
            return;
        }

        let mut stack = [0_u32; TRAVERSAL_STACK_CAP];
        stack[0] = root_node.right_or_proxy;
        stack[1] = root_node.left;
        let mut sp = 2_usize;

        while sp > 0 {
            sp -= 1;
            let node_idx = stack[sp];
            let node = &self.nodes[node_idx as usize];
            if !(node.min.cmple(qmax) & node.max.cmpge(qmin)).all() {
                continue;
            }
            if node.is_leaf() {
                visit_leaf_proxy(node.right_or_proxy);
            } else if sp + 2 <= TRAVERSAL_STACK_CAP {
                stack[sp] = node.right_or_proxy;
                stack[sp + 1] = node.left;
                sp += 2;
            } else {
                self.query_raw_3a_deep(node.left, qmin, qmax, &mut visit_leaf_proxy);
                self.query_raw_3a_deep(node.right_or_proxy, qmin, qmax, &mut visit_leaf_proxy);
            }
        }
    }

    #[cold]
    fn query_raw_3a_deep(
        &self,
        start_idx: u32,
        qmin: Vec3A,
        qmax: Vec3A,
        visit_leaf_proxy: &mut impl FnMut(u32),
    ) {
        let mut stack = vec![start_idx];
        while let Some(node_idx) = stack.pop() {
            let node = &self.nodes[node_idx as usize];
            if !(node.min.cmple(qmax) & node.max.cmpge(qmin)).all() {
                continue;
            }
            if node.is_leaf() {
                visit_leaf_proxy(node.right_or_proxy);
            } else {
                stack.push(node.right_or_proxy);
                stack.push(node.left);
            }
        }
    }

    /// Front-to-back ray traversal over node [`Aabb`]s expanded by `pad`, invoking
    /// `test_proxy(proxy_id, payload, tight_aabb, current_max_t) -> updated_max_t`.
    pub fn traverse_ray_padded(
        &self,
        ray: &Ray,
        pad: Vec3,
        initial_max_t: f32,
        mut test_proxy: impl FnMut(DynamicBvhProxyId, u32, Aabb, f32) -> f32,
    ) {
        if self.root == NULL_NODE || ray.dir.length_squared() < 1e-12 || initial_max_t < 0.0 {
            return;
        }
        let pre = RaySlabPrecomp::new(ray, pad.abs() + Vec3::splat(SLAB_PAD_EPS));
        let root_node = &self.nodes[self.root as usize];
        let Some(root_t) = pre.intersect(root_node.min, root_node.max, initial_max_t) else {
            return;
        };

        let mut stack = [(0_u32, 0.0_f32); TRAVERSAL_STACK_CAP];
        stack[0] = (self.root, root_t);
        let mut sp = 1_usize;
        let mut best_t = initial_max_t;

        while sp > 0 {
            sp -= 1;
            let (node_idx, t_enter) = stack[sp];
            if t_enter > best_t {
                continue;
            }
            let node = &self.nodes[node_idx as usize];
            if node.is_leaf() {
                let proxy_idx = node.right_or_proxy;
                let slot = &self.proxies[proxy_idx as usize];
                if pre
                    .intersect(slot.tight_min, slot.tight_max, best_t)
                    .is_some()
                {
                    let tight = Aabb {
                        min: Vec3::from(slot.tight_min),
                        max: Vec3::from(slot.tight_max),
                    };
                    best_t = test_proxy(
                        DynamicBvhProxyId {
                            index: proxy_idx,
                            generation: slot.generation,
                        },
                        slot.payload,
                        tight,
                        best_t,
                    );
                }
            } else {
                let left = node.left;
                let right = node.right_or_proxy;
                let ln = &self.nodes[left as usize];
                let rn = &self.nodes[right as usize];
                let lt = pre.intersect(ln.min, ln.max, best_t);
                let rt = pre.intersect(rn.min, rn.max, best_t);
                match (lt, rt) {
                    (Some(lt), Some(rt)) => {
                        let ((near_i, near_t), (far_i, far_t)) = if lt <= rt {
                            ((left, lt), (right, rt))
                        } else {
                            ((right, rt), (left, lt))
                        };
                        if sp < stack.len() {
                            stack[sp] = (far_i, far_t);
                            sp += 1;
                        }
                        if sp < stack.len() {
                            stack[sp] = (near_i, near_t);
                            sp += 1;
                        }
                    }
                    (Some(lt), None) => {
                        if sp < stack.len() {
                            stack[sp] = (left, lt);
                            sp += 1;
                        }
                    }
                    (None, Some(rt)) => {
                        if sp < stack.len() {
                            stack[sp] = (right, rt);
                            sp += 1;
                        }
                    }
                    (None, None) => {}
                }
            }
        }
    }

    #[inline]
    fn proxy_slot(&self, proxy: DynamicBvhProxyId) -> Option<&ProxySlot> {
        let slot = self.proxies.get(proxy.index as usize)?;
        (slot.alive && slot.generation == proxy.generation).then_some(slot)
    }

    #[inline]
    pub(crate) fn tight_bounds_by_raw_index(&self, proxy_index: usize) -> (Vec3A, Vec3A) {
        let s = &self.proxies[proxy_index];
        (s.tight_min, s.tight_max)
    }

    fn alloc_node(&mut self, node: DynamicBvhNode) -> u32 {
        if self.free_node != NULL_NODE {
            let idx = self.free_node;
            self.free_node = self.nodes[idx as usize].parent_or_next;
            self.nodes[idx as usize] = node;
            idx
        } else {
            let idx = self.nodes.len() as u32;
            self.nodes.push(node);
            idx
        }
    }

    fn free_node_slot(&mut self, idx: u32) {
        let slot = &mut self.nodes[idx as usize];
        slot.parent_or_next = self.free_node;
        slot.height = -1;
        self.free_node = idx;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dynamic_bvh_balances_sorted_insertions_and_maintains_invariants() {
        let mut bvh = DynamicBvh::new();
        let mut handles = Vec::with_capacity(1_000);
        // Pathological monotonically increasing coordinates must rebalance to O(log N) height.
        for i in 0..1_000_u32 {
            let p = Vec3::new(i as f32 * 0.5, (i % 7) as f32 * 0.3, (i / 32) as f32);
            let aabb = Aabb::from_center_half(p, Vec3::splat(0.3));
            handles.push(bvh.insert(aabb, i));
        }
        assert_eq!(bvh.proxy_count(), 1_000);
        assert!(
            bvh.height() <= 20,
            "expected balanced O(log N) height <= 20 for 1,000 leaves, got {}",
            bvh.height()
        );
        assert!(bvh.validate_invariants());

        // Small sub-margin drift must return `Unchanged`.
        let a0 = bvh.tight_aabb(handles[10]).expect("tight aabb");
        let shifted = Aabb {
            min: a0.min + Vec3::splat(0.01),
            max: a0.max + Vec3::splat(0.01),
        };
        assert_eq!(
            bvh.update(handles[10], shifted, Vec3::splat(0.01)),
            Some(DynamicBvhUpdate::Unchanged)
        );

        // Moderate local drift must incrementally refit; cross-world teleport must reinsert.
        let local_drift = Aabb {
            min: a0.min + Vec3::new(0.12, 0.0, 0.0),
            max: a0.max + Vec3::new(0.12, 0.0, 0.0),
        };
        assert_eq!(
            bvh.update(handles[10], local_drift, Vec3::new(0.02, 0.0, 0.0)),
            Some(DynamicBvhUpdate::Refitted)
        );
        let teleport = Aabb::from_center_half(Vec3::new(-500.0, 200.0, 300.0), Vec3::splat(0.3));
        assert_eq!(
            bvh.update(handles[10], teleport, Vec3::ZERO),
            Some(DynamicBvhUpdate::Reinserted)
        );
        assert!(bvh.validate_invariants());

        // Remove half and verify generational safety + invariants.
        for &h in handles.iter().step_by(2) {
            assert!(bvh.remove(h));
            assert!(!bvh.remove(h));
            assert!(bvh.tight_aabb(h).is_none());
        }
        assert_eq!(bvh.proxy_count(), 500);
        assert!(bvh.validate_invariants());
    }
}
