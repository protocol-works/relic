//! Hierarchical scene graph: [`Transform`], [`SceneNode`], and an arena-backed [`SceneGraph`]
//! composing parent → child world matrices (the same model as Three.js `Object3D` / `Group`).

use std::collections::BTreeSet;
use std::sync::{Mutex, OnceLock};

use glam::{Mat4, Quat, Vec3};

pub(crate) mod stamp;

/// Local translation / rotation / scale plus a visibility flag.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Transform {
    /// Translation relative to the parent.
    pub position: Vec3,
    /// Rotation relative to the parent.
    pub rotation: Quat,
    /// Non-uniform scale relative to the parent.
    pub scale: Vec3,
    /// Hidden nodes hide their whole subtree (see [`SceneGraph::world_visible`]).
    pub visible: bool,
}

impl Default for Transform {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Transform {
    /// The identity transform (visible).
    pub const IDENTITY: Self = Self {
        position: Vec3::ZERO,
        rotation: Quat::IDENTITY,
        scale: Vec3::ONE,
        visible: true,
    };

    /// Identity rotation and scale at `(x, y, z)`.
    pub fn from_xyz(x: f32, y: f32, z: f32) -> Self {
        Self::from_translation(Vec3::new(x, y, z))
    }

    /// Identity rotation and scale at `position`.
    pub fn from_translation(position: Vec3) -> Self {
        Self {
            position,
            ..Self::IDENTITY
        }
    }

    /// Replaces the local position.
    #[must_use]
    pub fn with_position(mut self, position: Vec3) -> Self {
        self.position = position;
        self
    }

    /// Replaces the local `(x, y, z)` position.
    #[must_use]
    pub fn with_xyz(mut self, x: f32, y: f32, z: f32) -> Self {
        self.position = Vec3::new(x, y, z);
        self
    }

    /// Replaces the rotation.
    #[must_use]
    pub fn with_rotation(mut self, rotation: Quat) -> Self {
        self.rotation = rotation;
        self
    }

    /// Replaces the scale.
    #[must_use]
    pub fn with_scale(mut self, scale: Vec3) -> Self {
        self.scale = scale;
        self
    }

    /// Replaces the scale with a uniform factor.
    #[must_use]
    pub fn with_uniform_scale(mut self, s: f32) -> Self {
        self.scale = Vec3::splat(s);
        self
    }

    /// Replaces the visibility flag.
    #[must_use]
    pub fn with_visible(mut self, visible: bool) -> Self {
        self.visible = visible;
        self
    }

    /// The local `scale → rotate → translate` matrix.
    #[inline]
    pub fn local_matrix(&self) -> Mat4 {
        Mat4::from_scale_rotation_translation(self.scale, self.rotation, self.position)
    }
}

/// Generational handle to a node inside a [`SceneGraph`].
///
/// Handles are only valid for the graph that created them and carry a `u32` generation counter
/// that invalidates stale handles immediately upon [`SceneGraph::remove`] or [`SceneGraph::clear`]
/// even after the underlying arena slot index is recycled.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct NodeId {
    index: u32,
    generation: u32,
}

impl NodeId {
    #[inline]
    fn new(index: usize, generation: u32) -> Self {
        Self {
            index: index as u32,
            generation,
        }
    }

    /// Arena index of the node.
    #[inline]
    pub fn index(self) -> usize {
        self.index as usize
    }

    /// Generational stamp preventing ABA aliasing when a removed slot index is recycled.
    #[inline]
    pub fn generation(self) -> u32 {
        self.generation
    }
}

/// A node: a name, an optional parent, and a local transform.
#[derive(Clone, Debug, PartialEq)]
pub struct SceneNode {
    /// Debug name.
    pub name: String,
    /// Parent node, or `None` for a root.
    pub parent: Option<NodeId>,
    /// Transform relative to the parent.
    pub transform: Transform,
}

const NONE_SLOT: u32 = u32::MAX;
/// Minimum arena length before using incremental dirty-subtree world-matrix updates.
const INCREMENTAL_MIN_SLOTS: usize = 64;
/// Maximum retained sparse mutation log entries for incremental downstream caches (e.g. TLAS refit).
const DIRTY_LOG_CAP: usize = 256;

#[inline]
fn vec3_bits_eq(a: Vec3, b: Vec3) -> bool {
    a.x.to_bits() == b.x.to_bits()
        && a.y.to_bits() == b.y.to_bits()
        && a.z.to_bits() == b.z.to_bits()
}

#[inline]
fn quat_bits_eq(a: Quat, b: Quat) -> bool {
    a.x.to_bits() == b.x.to_bits()
        && a.y.to_bits() == b.y.to_bits()
        && a.z.to_bits() == b.z.to_bits()
        && a.w.to_bits() == b.w.to_bits()
}

#[inline]
fn transform_srs_bits_eq(a: &Transform, b: &Transform) -> bool {
    vec3_bits_eq(a.position, b.position)
        && quat_bits_eq(a.rotation, b.rotation)
        && vec3_bits_eq(a.scale, b.scale)
}

/// Arena-allocated parent → child scene graph.
///
/// Parents are always created before children (`parent.index() < child.index()`), so the arena
/// order is a valid topological order and world matrices can be computed in a single forward sweep
/// ([`SceneGraph::world_matrices_slice`], lazily cached and automatically invalidated on transform
/// or hierarchy mutations). Removed node slots ([`SceneGraph::remove`]) increment their slot
/// generation counter before being recycled for future nodes whose parent precedes the freed index.
#[derive(Debug)]
pub struct SceneGraph {
    pub(crate) slots: Vec<Option<SceneNode>>,
    generations: Vec<u32>,
    child_counts: Vec<u32>,
    first_child: Vec<u32>,
    last_child: Vec<u32>,
    prev_sibling: Vec<u32>,
    next_sibling: Vec<u32>,
    free_slots: BTreeSet<usize>,
    live_count: usize,
    base_generation: u32,
    max_generation: u32,
    version: u64,
    /// Names the nodes, their parents and local transforms: see [`Self::placement_stamp`].
    stamp: stamp::Stamp,
    /// Lazily populated double-precision (`f64`) per-node world anchors (empty until any node sets
    /// a non-zero [`crate::WorldOrigin`]).
    pub(crate) node_origins: Vec<glam::DVec3>,
    dirty_roots: Vec<u32>,
    full_dirty: bool,
    dirty_vis_roots: Vec<u32>,
    full_vis_dirty: bool,
    dirty_log: Vec<(u64, u32)>,
    dirty_log_base: u64,
    cached_worlds: OnceLock<Vec<Mat4>>,
    staged_worlds: Mutex<Vec<Mat4>>,
    cached_visible: OnceLock<Vec<bool>>,
    staged_visible: Mutex<Vec<bool>>,
}

impl Default for SceneGraph {
    fn default() -> Self {
        Self {
            slots: Vec::new(),
            generations: Vec::new(),
            child_counts: Vec::new(),
            first_child: Vec::new(),
            last_child: Vec::new(),
            prev_sibling: Vec::new(),
            next_sibling: Vec::new(),
            free_slots: BTreeSet::new(),
            live_count: 0,
            base_generation: 0,
            max_generation: 0,
            version: 0,
            stamp: stamp::Stamp::default(),
            node_origins: Vec::new(),
            dirty_roots: Vec::new(),
            full_dirty: true,
            dirty_vis_roots: Vec::new(),
            full_vis_dirty: true,
            dirty_log: Vec::new(),
            dirty_log_base: 0,
            cached_worlds: OnceLock::new(),
            staged_worlds: Mutex::new(Vec::new()),
            cached_visible: OnceLock::new(),
            staged_visible: Mutex::new(Vec::new()),
        }
    }
}

impl Clone for SceneGraph {
    fn clone(&self) -> Self {
        let (cached_worlds, full_dirty) = match self.cached_worlds.get() {
            Some(worlds) => (OnceLock::from(worlds.clone()), false),
            None => (OnceLock::new(), true),
        };
        let (cached_visible, full_vis_dirty) = match self.cached_visible.get() {
            Some(vis) => (OnceLock::from(vis.clone()), false),
            None => (OnceLock::new(), true),
        };
        Self {
            slots: self.slots.clone(),
            generations: self.generations.clone(),
            child_counts: self.child_counts.clone(),
            first_child: self.first_child.clone(),
            last_child: self.last_child.clone(),
            prev_sibling: self.prev_sibling.clone(),
            next_sibling: self.next_sibling.clone(),
            free_slots: self.free_slots.clone(),
            live_count: self.live_count,
            base_generation: self.base_generation,
            max_generation: self.max_generation,
            version: self.version,
            stamp: self.stamp.clone(),
            node_origins: self.node_origins.clone(),
            dirty_roots: Vec::new(),
            full_dirty,
            dirty_vis_roots: Vec::new(),
            full_vis_dirty,
            dirty_log: Vec::new(),
            dirty_log_base: self.version,
            cached_worlds,
            staged_worlds: Mutex::new(Vec::new()),
            cached_visible,
            staged_visible: Mutex::new(Vec::new()),
        }
    }
}

impl SceneGraph {
    /// Creates an empty graph.
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of live nodes currently in the graph.
    pub fn len(&self) -> usize {
        self.live_count
    }

    /// Whether the graph has no live nodes.
    pub fn is_empty(&self) -> bool {
        self.live_count == 0
    }

    /// Returns `true` if `id` refers to a currently live node whose generation matches its slot.
    #[inline]
    pub fn is_live(&self, id: NodeId) -> bool {
        let idx = id.index();
        self.slots.get(idx).is_some_and(Option::is_some)
            && self.generations.get(idx).copied() == Some(id.generation)
    }

    #[inline]
    pub(crate) fn version(&self) -> u64 {
        self.version
    }

    /// Names the world matrices and visibility of every node. Equal stamps, of any two graphs,
    /// mean equal placements; different stamps only mean that they may differ.
    #[doc(hidden)]
    #[inline]
    pub fn placement_stamp(&self) -> u64 {
        self.stamp.get()
    }

    /// Returns the sparse list of mutated subtree root slot indices since `since_version`, or
    /// `None` if structural/bulk mutations occurred or the log rolled past `since_version`.
    #[inline]
    pub(crate) fn dirty_roots_since(&self, since_version: u64) -> Option<&[(u64, u32)]> {
        if since_version < self.dirty_log_base || since_version > self.version {
            return None;
        }
        if since_version == self.version {
            return Some(&[]);
        }
        let start = self.dirty_log.partition_point(|&(v, _)| v <= since_version);
        Some(&self.dirty_log[start..])
    }

    #[inline]
    fn stash_cached_worlds(&mut self) -> bool {
        if let Some(prev) = self.cached_worlds.take() {
            if let Ok(staged) = self.staged_worlds.get_mut() {
                *staged = prev;
            }
            return true;
        }
        false
    }

    #[inline]
    fn record_dirty_log(&mut self, idx: u32) {
        if self.dirty_log.len() >= DIRTY_LOG_CAP {
            let drop_count = DIRTY_LOG_CAP / 2;
            self.dirty_log.drain(..drop_count);
            if let Some(&(first_v, _)) = self.dirty_log.first() {
                self.dirty_log_base = first_v.saturating_sub(1);
            }
        }
        self.dirty_log.push((self.version, idx));
    }

    #[inline]
    fn stash_cached_visible(&mut self) -> bool {
        if let Some(prev) = self.cached_visible.take() {
            if let Ok(staged) = self.staged_visible.get_mut() {
                *staged = prev;
            }
            return true;
        }
        false
    }

    #[inline]
    fn mark_node_visible_dirty(&mut self, idx: usize) {
        self.stamp.touch();
        if self.stash_cached_visible() {
            self.dirty_vis_roots.clear();
            self.full_vis_dirty = false;
        }
        let idx_u32 = idx as u32;
        if !self.full_vis_dirty {
            let max_sparse = self.slots.len() / 10;
            if self.slots.len() < INCREMENTAL_MIN_SLOTS || self.dirty_vis_roots.len() >= max_sparse
            {
                self.full_vis_dirty = true;
                self.dirty_vis_roots.clear();
            } else if self.dirty_vis_roots.last().copied() != Some(idx_u32) {
                self.dirty_vis_roots.push(idx_u32);
            }
        }
    }

    #[inline]
    fn invalidate_worlds(&mut self) {
        self.stamp.touch();
        self.version = self.version.wrapping_add(1);
        let _ = self.stash_cached_worlds();
        let _ = self.stash_cached_visible();
        self.full_dirty = true;
        self.dirty_roots.clear();
        self.full_vis_dirty = true;
        self.dirty_vis_roots.clear();
        self.dirty_log.clear();
        self.dirty_log_base = self.version;
    }

    #[inline]
    pub(crate) fn mark_node_dirty(&mut self, idx: usize, invalidate_vis: bool, log_for_tlas: bool) {
        self.stamp.touch();
        self.version = self.version.wrapping_add(1);
        if invalidate_vis {
            self.mark_node_visible_dirty(idx);
        }
        if self.stash_cached_worlds() {
            self.dirty_roots.clear();
            self.full_dirty = false;
        }
        let idx_u32 = idx as u32;
        if !self.full_dirty {
            let max_sparse = self.slots.len() / 10;
            if self.slots.len() < INCREMENTAL_MIN_SLOTS || self.dirty_roots.len() >= max_sparse {
                self.full_dirty = true;
                self.dirty_roots.clear();
            } else if self.dirty_roots.last().copied() != Some(idx_u32) {
                self.dirty_roots.push(idx_u32);
            }
        }
        if log_for_tlas {
            self.record_dirty_log(idx_u32);
        } else {
            self.dirty_log.clear();
            self.dirty_log_base = self.version;
        }
    }

    /// Inserts `child_idx` into `parent_idx`'s intrusive doubly-linked child list in ascending
    /// arena index order (`O(1)` when appending at the tail, which is the common case).
    fn link_child(&mut self, parent_idx: usize, child_idx: usize) {
        let c = child_idx as u32;
        self.prev_sibling[child_idx] = NONE_SLOT;
        self.next_sibling[child_idx] = NONE_SLOT;
        if let Some(cnt) = self.child_counts.get_mut(parent_idx) {
            *cnt = cnt.saturating_add(1);
        }
        let last = self.last_child[parent_idx];
        if last == NONE_SLOT {
            self.first_child[parent_idx] = c;
            self.last_child[parent_idx] = c;
            return;
        }
        if c > last {
            self.next_sibling[last as usize] = c;
            self.prev_sibling[child_idx] = last;
            self.last_child[parent_idx] = c;
            return;
        }
        let mut cur = self.first_child[parent_idx];
        while cur != NONE_SLOT && cur < c {
            cur = self.next_sibling[cur as usize];
        }
        if cur == NONE_SLOT {
            self.next_sibling[last as usize] = c;
            self.prev_sibling[child_idx] = last;
            self.last_child[parent_idx] = c;
        } else {
            let prev = self.prev_sibling[cur as usize];
            self.prev_sibling[child_idx] = prev;
            self.next_sibling[child_idx] = cur;
            self.prev_sibling[cur as usize] = c;
            if prev == NONE_SLOT {
                self.first_child[parent_idx] = c;
            } else {
                self.next_sibling[prev as usize] = c;
            }
        }
    }

    /// Unlinks `child_idx` from `parent_idx`'s intrusive doubly-linked child list in `O(1)`.
    fn unlink_child(&mut self, parent_idx: usize, child_idx: usize) {
        let prev = self.prev_sibling[child_idx];
        let next = self.next_sibling[child_idx];
        if prev == NONE_SLOT {
            if self.first_child.get(parent_idx).copied() == Some(child_idx as u32) {
                self.first_child[parent_idx] = next;
            }
        } else if let Some(slot) = self.next_sibling.get_mut(prev as usize) {
            *slot = next;
        }
        if next == NONE_SLOT {
            if self.last_child.get(parent_idx).copied() == Some(child_idx as u32) {
                self.last_child[parent_idx] = prev;
            }
        } else if let Some(slot) = self.prev_sibling.get_mut(next as usize) {
            *slot = prev;
        }
        self.prev_sibling[child_idx] = NONE_SLOT;
        self.next_sibling[child_idx] = NONE_SLOT;
        if let Some(cnt) = self.child_counts.get_mut(parent_idx) {
            *cnt = cnt.saturating_sub(1);
        }
    }

    /// Removes every node, invalidating all [`NodeId`]s (including future reuse of slot `0`).
    pub fn clear(&mut self) {
        self.slots.clear();
        self.node_origins.clear();
        self.child_counts.clear();
        self.first_child.clear();
        self.last_child.clear();
        self.prev_sibling.clear();
        self.next_sibling.clear();
        self.free_slots.clear();
        self.live_count = 0;
        self.base_generation = self.max_generation.wrapping_add(1);
        self.max_generation = self.base_generation;
        self.generations.clear();
        self.invalidate_worlds();
    }

    /// Adds a root node.
    pub fn add_root(&mut self, name: impl Into<String>, transform: Transform) -> NodeId {
        self.push(name.into(), None, transform)
    }

    /// Adds a child of `parent`.
    ///
    /// # Panics
    ///
    /// Never; an unknown or stale `parent` is treated as a root so the arena order invariant holds.
    pub fn add_child(
        &mut self,
        parent: NodeId,
        name: impl Into<String>,
        transform: Transform,
    ) -> NodeId {
        let parent = self.is_live(parent).then_some(parent);
        self.push(name.into(), parent, transform)
    }

    fn push(&mut self, name: String, parent: Option<NodeId>, transform: Transform) -> NodeId {
        let min_index = parent.map_or(0, |p| p.index() + 1);
        let node = SceneNode {
            name,
            parent,
            transform,
        };
        self.live_count += 1;
        if let Some(reuse_idx) = self.free_slots.range(min_index..).next().copied() {
            self.free_slots.remove(&reuse_idx);
            if let Some(slot) = self.slots.get_mut(reuse_idx) {
                *slot = Some(node);
                if let Some(orig) = self.node_origins.get_mut(reuse_idx) {
                    *orig = glam::DVec3::ZERO;
                }
                self.child_counts[reuse_idx] = 0;
                self.first_child[reuse_idx] = NONE_SLOT;
                self.last_child[reuse_idx] = NONE_SLOT;
                self.prev_sibling[reuse_idx] = NONE_SLOT;
                self.next_sibling[reuse_idx] = NONE_SLOT;
                if let Some(p) = parent {
                    self.link_child(p.index(), reuse_idx);
                }
                let generation = self
                    .generations
                    .get(reuse_idx)
                    .copied()
                    .unwrap_or(self.base_generation);
                self.mark_node_dirty(reuse_idx, true, false);
                return NodeId::new(reuse_idx, generation);
            }
        }
        let idx = self.slots.len();
        self.slots.push(Some(node));
        if !self.node_origins.is_empty() {
            self.node_origins
                .resize(self.slots.len(), glam::DVec3::ZERO);
        }
        self.child_counts.push(0);
        self.first_child.push(NONE_SLOT);
        self.last_child.push(NONE_SLOT);
        self.prev_sibling.push(NONE_SLOT);
        self.next_sibling.push(NONE_SLOT);
        if let Some(p) = parent {
            self.link_child(p.index(), idx);
        }
        let generation = if idx < self.generations.len() {
            self.generations[idx]
        } else {
            self.generations.resize(idx + 1, self.base_generation);
            self.base_generation
        };
        self.mark_node_dirty(idx, true, false);
        NodeId::new(idx, generation)
    }

    /// Returns `true` if `id` is live and currently has at least one direct child.
    #[inline]
    pub fn has_children(&self, id: NodeId) -> bool {
        self.is_live(id) && self.child_counts.get(id.index()).copied().unwrap_or(0) > 0
    }

    /// Visits `root_slot` and every live descendant slot index in `O(|subtree|)` using intrusive
    /// child links (allocation-free up to depth 32). Returning `false` from `f` stops traversal
    /// early.
    pub(crate) fn for_each_slot_in_subtree(
        &self,
        root_slot: usize,
        mut f: impl FnMut(usize) -> bool,
    ) -> bool {
        if !self.slots.get(root_slot).is_some_and(Option::is_some) {
            return true;
        }
        if !f(root_slot) {
            return false;
        }
        let first = self
            .first_child
            .get(root_slot)
            .copied()
            .unwrap_or(NONE_SLOT);
        if first == NONE_SLOT {
            return true;
        }
        let mut inline_stack = [0_u32; 32];
        let mut sp = 1_usize;
        inline_stack[0] = first;
        let mut overflow: Vec<u32> = Vec::new();

        loop {
            let cur = if let Some(top) = overflow.pop() {
                top
            } else if sp > 0 {
                sp -= 1;
                inline_stack[sp]
            } else {
                break;
            };
            let cur_idx = cur as usize;
            let next_sib = self.next_sibling.get(cur_idx).copied().unwrap_or(NONE_SLOT);
            if next_sib != NONE_SLOT {
                if sp < inline_stack.len() && overflow.is_empty() {
                    inline_stack[sp] = next_sib;
                    sp += 1;
                } else {
                    overflow.push(next_sib);
                }
            }
            if self.slots.get(cur_idx).is_some_and(Option::is_some) {
                if !f(cur_idx) {
                    return false;
                }
                let kid = self.first_child.get(cur_idx).copied().unwrap_or(NONE_SLOT);
                if kid != NONE_SLOT {
                    if sp < inline_stack.len() && overflow.is_empty() {
                        inline_stack[sp] = kid;
                        sp += 1;
                    } else {
                        overflow.push(kid);
                    }
                }
            }
        }
        true
    }

    /// Visits every descendant of `id` (excluding `id` itself) in `O(|subtree|)` using intrusive
    /// child links (allocation-free up to depth 32).
    pub(crate) fn for_each_descendant(&self, id: NodeId, mut f: impl FnMut(NodeId)) {
        if !self.has_children(id) {
            return;
        }
        let first = self.first_child[id.index()];
        if first == NONE_SLOT {
            return;
        }
        let mut inline_stack = [0_u32; 32];
        let mut sp = 1_usize;
        inline_stack[0] = first;
        let mut overflow: Vec<u32> = Vec::new();

        loop {
            let cur = if let Some(top) = overflow.pop() {
                top
            } else if sp > 0 {
                sp -= 1;
                inline_stack[sp]
            } else {
                break;
            };
            let cur_idx = cur as usize;
            let next_sib = self.next_sibling[cur_idx];
            if next_sib != NONE_SLOT {
                if sp < inline_stack.len() && overflow.is_empty() {
                    inline_stack[sp] = next_sib;
                    sp += 1;
                } else {
                    overflow.push(next_sib);
                }
            }
            if self.slots.get(cur_idx).is_some_and(Option::is_some) {
                let generation = self
                    .generations
                    .get(cur_idx)
                    .copied()
                    .unwrap_or(self.base_generation);
                f(NodeId::new(cur_idx, generation));
                let kid = self.first_child[cur_idx];
                if kid != NONE_SLOT {
                    if sp < inline_stack.len() && overflow.is_empty() {
                        inline_stack[sp] = kid;
                        sp += 1;
                    } else {
                        overflow.push(kid);
                    }
                }
            }
        }
    }

    /// Collects `id` and all of its descendants in ascending topological order (`id` first).
    /// Returns an empty `Vec` if `id` is not live.
    pub fn subtree_nodes(&self, id: NodeId) -> Vec<NodeId> {
        if !self.is_live(id) {
            return Vec::new();
        }
        if !self.has_children(id) {
            return vec![id];
        }
        let mut out = Vec::with_capacity(1 + self.child_counts[id.index()] as usize);
        out.push(id);
        self.for_each_descendant(id, |desc| out.push(desc));
        if !out.is_sorted() {
            out.sort_unstable();
        }
        out
    }

    /// Removes `id` from the graph, detaching any direct children so they become roots, bumps its
    /// slot generation counter, and reclaims its arena slot for future nodes whose parent precedes
    /// `id`.
    ///
    /// Returns `false` if `id` is unknown, stale, or was already removed.
    pub fn remove(&mut self, id: NodeId) -> bool {
        if !self.is_live(id) {
            return false;
        }
        let idx = id.index();
        let Some(removed) = self.slots.get_mut(idx).and_then(Option::take) else {
            return false;
        };
        if let Some(orig) = self.node_origins.get_mut(idx) {
            *orig = glam::DVec3::ZERO;
        }
        if let Some(gen_slot) = self.generations.get_mut(idx) {
            *gen_slot = gen_slot.wrapping_add(1);
            if *gen_slot > self.max_generation {
                self.max_generation = *gen_slot;
            }
        }
        if let Some(p) = removed.parent {
            self.unlink_child(p.index(), idx);
        }
        self.live_count = self.live_count.saturating_sub(1);
        let mut child_cur = self.first_child[idx];
        self.first_child[idx] = NONE_SLOT;
        self.last_child[idx] = NONE_SLOT;
        self.child_counts[idx] = 0;
        while child_cur != NONE_SLOT {
            let c_idx = child_cur as usize;
            let next = self.next_sibling[c_idx];
            self.prev_sibling[c_idx] = NONE_SLOT;
            self.next_sibling[c_idx] = NONE_SLOT;
            if let Some(Some(child)) = self.slots.get_mut(c_idx) {
                child.parent = None;
            }
            child_cur = next;
        }
        self.free_slots.insert(idx);
        while self.slots.last().is_some_and(Option::is_none) {
            let popped_idx = self.slots.len() - 1;
            self.slots.pop();
            if self.node_origins.len() > self.slots.len() {
                self.node_origins.truncate(self.slots.len());
            }
            self.child_counts.pop();
            self.first_child.pop();
            self.last_child.pop();
            self.prev_sibling.pop();
            self.next_sibling.pop();
            self.free_slots.remove(&popped_idx);
        }
        self.invalidate_worlds();
        true
    }

    /// Updates `id`'s debug name in place; returns `false` if `id` is unknown or stale.
    pub fn set_name(&mut self, id: NodeId, name: impl AsRef<str>) -> bool {
        if !self.is_live(id) {
            return false;
        }
        let Some(Some(node)) = self.slots.get_mut(id.index()) else {
            return false;
        };
        let new_name = name.as_ref();
        if node.name != new_name {
            node.name.clear();
            node.name.push_str(new_name);
        }
        true
    }

    /// Reparents `id` to `parent` in place when doing so preserves the arena's topological order
    /// (`parent` is `None`, or `parent` is live and `parent.index() < id.index()`).
    ///
    /// Returns `false` without mutating the graph if `id` is unknown/stale, `parent` is
    /// unknown/stale, or `parent.index() >= id.index()`.
    pub fn set_parent(&mut self, id: NodeId, parent: Option<NodeId>) -> bool {
        if !self.is_live(id) {
            return false;
        }
        if let Some(p) = parent
            && (p.index() >= id.index() || !self.is_live(p))
        {
            return false;
        }
        let Some(Some(node)) = self.slots.get_mut(id.index()) else {
            return false;
        };
        let old_parent = node.parent;
        if old_parent == parent {
            return true;
        }
        node.parent = parent;
        if let Some(old_p) = old_parent {
            self.unlink_child(old_p.index(), id.index());
        }
        if let Some(new_p) = parent {
            self.link_child(new_p.index(), id.index());
        }
        self.mark_node_dirty(id.index(), true, true);
        true
    }

    /// Looks up a node (`None` if unknown or stale).
    #[inline]
    pub fn node(&self, id: NodeId) -> Option<&SceneNode> {
        if !self.is_live(id) {
            return None;
        }
        self.slots.get(id.index()).and_then(Option::as_ref)
    }

    /// Looks up a node's transform mutably (`None` if unknown or stale).
    pub fn transform_mut(&mut self, id: NodeId) -> Option<&mut Transform> {
        if !self.is_live(id) {
            return None;
        }
        self.mark_node_dirty(id.index(), true, true);
        self.slots
            .get_mut(id.index())
            .and_then(Option::as_mut)
            .map(|n| &mut n.transform)
    }

    /// Replaces `id`'s local [`Transform`] in place, invalidating cached world matrices only when
    /// translation, rotation, or scale bits change and cached visibility only when `visible`
    /// changes. Returns `true` if `id` is live.
    pub(crate) fn set_transform_if_changed(&mut self, id: NodeId, next: Transform) -> bool {
        if !self.is_live(id) {
            return false;
        }
        let Some(Some(node)) = self.slots.get_mut(id.index()) else {
            return false;
        };
        let srs_changed = !transform_srs_bits_eq(&node.transform, &next);
        let vis_changed = node.transform.visible != next.visible;
        node.transform = next;
        if srs_changed {
            self.mark_node_dirty(id.index(), vis_changed, true);
        } else if vis_changed {
            self.mark_node_visible_dirty(id.index());
        }
        true
    }

    /// Updates `id`'s local translation if any component bit differs.
    #[inline]
    pub(crate) fn set_position_if_changed(&mut self, id: NodeId, position: Vec3) -> bool {
        if !self.is_live(id) {
            return false;
        }
        let Some(Some(node)) = self.slots.get_mut(id.index()) else {
            return false;
        };
        if !vec3_bits_eq(node.transform.position, position) {
            node.transform.position = position;
            self.mark_node_dirty(id.index(), false, true);
        }
        true
    }

    /// Updates `id`'s local rotation if any component bit differs.
    #[inline]
    pub(crate) fn set_rotation_if_changed(&mut self, id: NodeId, rotation: Quat) -> bool {
        if !self.is_live(id) {
            return false;
        }
        let Some(Some(node)) = self.slots.get_mut(id.index()) else {
            return false;
        };
        if !quat_bits_eq(node.transform.rotation, rotation) {
            node.transform.rotation = rotation;
            self.mark_node_dirty(id.index(), false, true);
        }
        true
    }

    /// Updates `id`'s local scale if any component bit differs.
    #[inline]
    pub(crate) fn set_scale_if_changed(&mut self, id: NodeId, scale: Vec3) -> bool {
        if !self.is_live(id) {
            return false;
        }
        let Some(Some(node)) = self.slots.get_mut(id.index()) else {
            return false;
        };
        if !vec3_bits_eq(node.transform.scale, scale) {
            node.transform.scale = scale;
            self.mark_node_dirty(id.index(), false, true);
        }
        true
    }

    /// Applies optional animated `(position, rotation, scale)` channels in one slot lookup,
    /// invalidating cached world matrices only if at least one component bit changed.
    #[inline]
    pub(crate) fn set_trs_if_changed(
        &mut self,
        id: NodeId,
        position: Option<Vec3>,
        rotation: Option<Quat>,
        scale: Option<Vec3>,
    ) -> bool {
        if !self.is_live(id) {
            return false;
        }
        let Some(Some(node)) = self.slots.get_mut(id.index()) else {
            return false;
        };
        let mut changed = false;
        if let Some(p) = position
            && !vec3_bits_eq(node.transform.position, p)
        {
            node.transform.position = p;
            changed = true;
        }
        if let Some(r) = rotation
            && !quat_bits_eq(node.transform.rotation, r)
        {
            node.transform.rotation = r;
            changed = true;
        }
        if let Some(s) = scale
            && !vec3_bits_eq(node.transform.scale, s)
        {
            node.transform.scale = s;
            changed = true;
        }
        if changed {
            self.mark_node_dirty(id.index(), false, true);
        }
        true
    }

    /// Upper bound on currently allocated arena slot indices (`slots.len()`).
    #[inline]
    pub(crate) fn slot_capacity(&self) -> usize {
        self.slots.len()
    }

    /// Sets `id`'s local visibility flag; returns `false` if `id` is unknown or stale.
    pub fn set_visible(&mut self, id: NodeId, visible: bool) -> bool {
        if !self.is_live(id) {
            return false;
        }
        if let Some(Some(node)) = self.slots.get_mut(id.index()) {
            if node.transform.visible != visible {
                node.transform.visible = visible;
                self.mark_node_visible_dirty(id.index());
            }
            true
        } else {
            false
        }
    }

    /// Iterates live `(id, node)` pairs in ascending arena (topological) order.
    pub fn iter(&self) -> impl Iterator<Item = (NodeId, &SceneNode)> + '_ {
        self.slots.iter().enumerate().filter_map(|(i, slot)| {
            slot.as_ref().map(|n| {
                let generation = self
                    .generations
                    .get(i)
                    .copied()
                    .unwrap_or(self.base_generation);
                (NodeId::new(i, generation), n)
            })
        })
    }

    /// Direct children of `id` in ascending arena (topological) order (`O(degree)`).
    pub fn children(&self, id: NodeId) -> impl Iterator<Item = NodeId> + '_ {
        let mut next = if self.is_live(id) {
            self.first_child
                .get(id.index())
                .copied()
                .unwrap_or(NONE_SLOT)
        } else {
            NONE_SLOT
        };
        std::iter::from_fn(move || {
            while next != NONE_SLOT {
                let idx = next as usize;
                next = self.next_sibling.get(idx).copied().unwrap_or(NONE_SLOT);
                if self.slots.get(idx).is_some_and(Option::is_some) {
                    let generation = self
                        .generations
                        .get(idx)
                        .copied()
                        .unwrap_or(self.base_generation);
                    return Some(NodeId::new(idx, generation));
                }
            }
            None
        })
    }

    /// `false` if this node or any ancestor is hidden (or the id is unknown/stale).
    #[inline]
    pub fn world_visible(&self, id: NodeId) -> bool {
        if !self.is_live(id) {
            return false;
        }
        if let Some(cached) = self.cached_visible.get()
            && let Some(&vis) = cached.get(id.index())
        {
            return vis;
        }
        let mut cur = Some(id);
        while let Some(nid) = cur {
            let Some(node) = self.node(nid) else {
                return false;
            };
            if !node.transform.visible {
                return false;
            }
            cur = node.parent;
        }
        true
    }

    /// Composed `root * … * parent * local` world matrix for `id`
    /// (identity for an unknown or stale id).
    pub fn world_matrix(&self, id: NodeId) -> Mat4 {
        if !self.is_live(id) {
            return Mat4::IDENTITY;
        }
        if let Some(cached) = self.cached_worlds.get() {
            return cached.get(id.index()).copied().unwrap_or(Mat4::IDENTITY);
        }
        let Some(node) = self.slots.get(id.index()).and_then(Option::as_ref) else {
            return Mat4::IDENTITY;
        };
        let mut local = node.transform.local_matrix();
        if let Some(&anchor) = self.node_origins.get(id.index())
            && anchor != glam::DVec3::ZERO
        {
            let pos = (anchor + node.transform.position.as_dvec3()).as_vec3();
            local.w_axis = pos.extend(1.0);
        }
        match node.parent {
            // Parents always have smaller indices, so this recursion terminates.
            Some(p) if p.index() < id.index() => self.world_matrix(p) * local,
            _ => local,
        }
    }

    /// Composed world-space origin of `id` ([`Vec3::ZERO`] for an unknown or stale id).
    pub fn world_position(&self, id: NodeId) -> Vec3 {
        self.world_matrix(id).transform_point3(Vec3::ZERO)
    }

    /// Cached world matrices for every arena slot, indexed by [`NodeId::index`], computed lazily
    /// in one `O(n)` forward sweep and reused across subsequent queries (`O(1)`, zero allocations)
    /// until the next transform or hierarchy mutation ([`Mat4::IDENTITY`] for vacant slots).
    pub fn world_matrices_slice(&self) -> &[Mat4] {
        self.cached_worlds
            .get_or_init(|| self.compute_world_matrices())
            .as_slice()
    }

    /// Cached world-visibility flags for every arena slot, indexed by [`NodeId::index`], computed
    /// lazily in one `O(n)` forward sweep (`false` for vacant slots or nodes with a hidden
    /// ancestor).
    pub fn world_visibility_slice(&self) -> &[bool] {
        self.cached_visible
            .get_or_init(|| self.compute_world_visibility())
            .as_slice()
    }

    /// Returns whether the cached world-matrix table is currently populated and up to date.
    #[inline]
    pub fn has_cached_world_matrices(&self) -> bool {
        self.cached_worlds.get().is_some()
    }

    #[inline]
    fn compute_slot_world(
        slots: &[Option<SceneNode>],
        node_origins: &[glam::DVec3],
        worlds: &[Mat4],
        idx: usize,
    ) -> Mat4 {
        match slots.get(idx).and_then(Option::as_ref) {
            Some(node) => {
                let mut local = node.transform.local_matrix();
                if let Some(&anchor) = node_origins.get(idx)
                    && anchor != glam::DVec3::ZERO
                {
                    let pos = (anchor + node.transform.position.as_dvec3()).as_vec3();
                    local.w_axis = pos.extend(1.0);
                }
                match node.parent.and_then(|p| worlds.get(p.index())) {
                    Some(parent) if *parent == Mat4::IDENTITY => local,
                    Some(parent)
                        if parent.x_axis == glam::Vec4::X
                            && parent.y_axis == glam::Vec4::Y
                            && parent.z_axis == glam::Vec4::Z
                            && parent.w_axis.w.to_bits() == 1.0_f32.to_bits() =>
                    {
                        let mut m = local;
                        m.w_axis.x += parent.w_axis.x;
                        m.w_axis.y += parent.w_axis.y;
                        m.w_axis.z += parent.w_axis.z;
                        m
                    }
                    Some(parent) => *parent * local,
                    None => local,
                }
            }
            None => Mat4::IDENTITY,
        }
    }

    fn update_dirty_subtree(&self, root: usize, out: &mut [Mat4], mut on_visit: impl FnMut(u32)) {
        if root >= out.len() {
            return;
        }
        out[root] = Self::compute_slot_world(&self.slots, &self.node_origins, out, root);
        let first = self.first_child.get(root).copied().unwrap_or(NONE_SLOT);
        if first == NONE_SLOT {
            return;
        }
        let mut inline_stack = [0_u32; 64];
        let mut sp = 1_usize;
        inline_stack[0] = first;
        let mut overflow: Vec<u32> = Vec::new();

        loop {
            let cur = if let Some(top) = overflow.pop() {
                top
            } else if sp > 0 {
                sp -= 1;
                inline_stack[sp]
            } else {
                break;
            };
            let cur_idx = cur as usize;
            let next_sib = self.next_sibling.get(cur_idx).copied().unwrap_or(NONE_SLOT);
            if next_sib != NONE_SLOT {
                if sp < inline_stack.len() && overflow.is_empty() {
                    inline_stack[sp] = next_sib;
                    sp += 1;
                } else {
                    overflow.push(next_sib);
                }
            }
            if cur_idx < out.len() {
                out[cur_idx] =
                    Self::compute_slot_world(&self.slots, &self.node_origins, out, cur_idx);
                on_visit(cur);
            }
            let kid = self.first_child.get(cur_idx).copied().unwrap_or(NONE_SLOT);
            if kid != NONE_SLOT {
                if sp < inline_stack.len() && overflow.is_empty() {
                    inline_stack[sp] = kid;
                    sp += 1;
                } else {
                    overflow.push(kid);
                }
            }
        }
    }

    fn compute_world_matrices(&self) -> Vec<Mat4> {
        let mut out = self
            .staged_worlds
            .lock()
            .map(|mut g| std::mem::take(&mut *g))
            .unwrap_or_default();

        if !self.full_dirty
            && !out.is_empty()
            && out.len() <= self.slots.len()
            && !self.dirty_roots.is_empty()
        {
            if out.len() < self.slots.len() {
                out.resize(self.slots.len(), Mat4::IDENTITY);
            }
            if self.dirty_roots.len() == 1 {
                self.update_dirty_subtree(self.dirty_roots[0] as usize, &mut out, |_| {});
                return out;
            }
            if self.dirty_roots.len() <= 64 {
                let mut sorted = [0_u32; 64];
                let raw_len = self.dirty_roots.len();
                sorted[..raw_len].copy_from_slice(&self.dirty_roots);
                sorted[..raw_len].sort_unstable();
                let mut k = 0_usize;
                for idx in 0..raw_len {
                    let v = sorted[idx];
                    if k == 0 || sorted[k - 1] != v {
                        sorted[k] = v;
                        k += 1;
                    }
                }
                let mut done_mask = 0_u64;
                let max_dirty = sorted[k - 1];
                for i in 0..k {
                    if (done_mask & (1_u64 << i)) != 0 {
                        continue;
                    }
                    let tail = &sorted[i + 1..k];
                    let next_min = tail.first().copied().unwrap_or(u32::MAX);
                    self.update_dirty_subtree(sorted[i] as usize, &mut out, |desc| {
                        if desc >= next_min
                            && desc <= max_dirty
                            && let Ok(rel) = tail.binary_search(&desc)
                        {
                            done_mask |= 1_u64 << (i + 1 + rel);
                        }
                    });
                }
                return out;
            }
            let mut sorted = self.dirty_roots.clone();
            sorted.sort_unstable();
            sorted.dedup();
            let k = sorted.len();
            let mut done = vec![false; k];
            let max_dirty = sorted[k - 1];
            for i in 0..k {
                if done[i] {
                    continue;
                }
                let tail = &sorted[i + 1..k];
                let next_min = tail.first().copied().unwrap_or(u32::MAX);
                self.update_dirty_subtree(sorted[i] as usize, &mut out, |desc| {
                    if desc >= next_min
                        && desc <= max_dirty
                        && let Ok(rel) = tail.binary_search(&desc)
                    {
                        done[i + 1 + rel] = true;
                    }
                });
            }
            return out;
        }

        out.clear();
        out.reserve(self.slots.len());
        for i in 0..self.slots.len() {
            let world = Self::compute_slot_world(&self.slots, &self.node_origins, &out, i);
            out.push(world);
        }
        out
    }

    #[inline]
    fn compute_slot_visible(slots: &[Option<SceneNode>], vis: &[bool], idx: usize) -> bool {
        match slots.get(idx).and_then(Option::as_ref) {
            Some(node) => {
                let parent_vis = node
                    .parent
                    .and_then(|p| vis.get(p.index()).copied())
                    .unwrap_or(true);
                node.transform.visible && parent_vis
            }
            None => false,
        }
    }

    fn compute_world_visibility(&self) -> Vec<bool> {
        let mut out = self
            .staged_visible
            .lock()
            .map(|mut g| std::mem::take(&mut *g))
            .unwrap_or_default();

        if !self.full_vis_dirty
            && !out.is_empty()
            && out.len() <= self.slots.len()
            && !self.dirty_vis_roots.is_empty()
        {
            if out.len() < self.slots.len() {
                out.resize(self.slots.len(), false);
            }
            let mut sorted = self.dirty_vis_roots.clone();
            if sorted.len() > 1 {
                sorted.sort_unstable();
                sorted.dedup();
            }
            for &root in &sorted {
                let _ = self.for_each_slot_in_subtree(root as usize, |slot_idx| {
                    if slot_idx < out.len() {
                        out[slot_idx] = Self::compute_slot_visible(&self.slots, &out, slot_idx);
                    }
                    true
                });
            }
            return out;
        }

        out.clear();
        out.reserve(self.slots.len());
        for i in 0..self.slots.len() {
            let vis = Self::compute_slot_visible(&self.slots, &out, i);
            out.push(vis);
        }
        out
    }

    /// World matrices for every arena slot, indexed by [`NodeId::index`], in one O(n) sweep
    /// ([`Mat4::IDENTITY`] for vacant slots). Prefer [`Self::world_matrices_slice`] in hot paths
    /// to borrow the dirty-tracked cache without copying.
    pub fn world_matrices(&self) -> Vec<Mat4> {
        self.world_matrices_slice().to_vec()
    }

    /// Transforms a local box (`position`, `rotation`, `scale`) by `parent`'s world matrix,
    /// returning its world `(position, rotation, scale)`.
    pub fn transform_box(
        &self,
        parent: NodeId,
        local_pos: Vec3,
        local_rot: Quat,
        local_scale: Vec3,
    ) -> (Vec3, Quat, Vec3) {
        let world = self.world_matrix(parent)
            * Mat4::from_scale_rotation_translation(local_scale, local_rot, local_pos);
        let (scale, rot, pos) = world.to_scale_rotation_translation();
        (pos, rot, scale)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn child_world_matrix_composes_parent_transform() {
        let mut g = SceneGraph::new();
        let root = g.add_root(
            "root",
            Transform::from_xyz(10.0, 0.0, 0.0)
                .with_rotation(Quat::from_rotation_y(std::f32::consts::FRAC_PI_2))
                .with_uniform_scale(2.0),
        );
        let child = g.add_child(root, "child", Transform::IDENTITY.with_xyz(1.0, 0.0, 0.0));
        let p = g.world_position(child);
        // +X rotated 90° about Y becomes -Z, scaled by 2, then offset by (10, 0, 0).
        assert!(p.distance(Vec3::new(10.0, 0.0, -2.0)) < 1e-5, "{p}");

        let sweep = g.world_matrices();
        assert!(sweep[child.index()].abs_diff_eq(g.world_matrix(child), 1e-6));
        assert_eq!(g.children(root).collect::<Vec<_>>(), vec![child]);
    }

    #[test]
    fn hidden_ancestor_hides_subtree() {
        let mut g = SceneGraph::new();
        let root = g.add_root("root", Transform::IDENTITY.with_visible(false));
        let child = g.add_child(root, "child", Transform::IDENTITY);
        assert!(!g.world_visible(child));
        assert!(g.set_visible(root, true));
        assert!(g.world_visible(child));
    }

    #[test]
    fn remove_reclaims_slots_while_preserving_topological_parent_order() {
        let mut g = SceneGraph::new();
        let n0 = g.add_root("n0", Transform::from_xyz(1.0, 0.0, 0.0));
        let n1 = g.add_child(n0, "n1", Transform::from_xyz(0.0, 2.0, 0.0));
        let n2 = g.add_root("n2", Transform::from_xyz(0.0, 0.0, 3.0));
        assert_eq!(g.len(), 3);

        // Removing n0 detaches n1 to root and frees slot 0.
        assert!(g.remove(n0));
        assert!(!g.remove(n0));
        assert_eq!(g.len(), 2);
        assert_eq!(g.node(n1).and_then(|n| n.parent), None);
        assert!(!g.world_visible(n0));

        // A new child of n2 (index 2) cannot reuse slot 0 because 0 < 2 would violate parent < child!
        let n3 = g.add_child(n2, "n3", Transform::from_xyz(4.0, 0.0, 0.0));
        assert!(n3.index() > n2.index());
        assert!(g.world_position(n3).distance(Vec3::new(4.0, 0.0, 3.0)) < 1e-5);

        // A new root node CAN reuse freed slot 0.
        let reused_root = g.add_root("reused_root", Transform::IDENTITY);
        assert_eq!(reused_root.index(), 0);
        assert!(g.set_parent(n3, Some(reused_root)));
        assert!(!g.set_parent(reused_root, Some(n3)));
        assert!(g.set_name(reused_root, "renamed_root"));
        assert_eq!(
            g.node(reused_root).map(|n| n.name.as_str()),
            Some("renamed_root")
        );
        // Generational ABA guard: stale handle n0 shares index 0 with reused_root,
        // yet must never alias or mutate reused_root!
        assert_ne!(reused_root, n0);
        assert!(reused_root.generation() > n0.generation());
        assert!(g.node(n0).is_none());
        assert!(g.transform_mut(n0).is_none());
        assert!(!g.set_visible(n0, false));
        assert!(!g.set_name(n0, "corrupt"));
        assert!(!g.remove(n0));
        assert!(g.node(reused_root).is_some());
    }

    #[test]
    fn generational_ids_survive_trailing_pop_and_clear_and_world_cache_tracks_dirty() {
        let mut g = SceneGraph::new();
        let a = g.add_root("a", Transform::from_xyz(1.0, 2.0, 3.0));
        let b = g.add_child(a, "b", Transform::from_xyz(0.0, 5.0, 0.0));
        assert!(!g.has_cached_world_matrices());

        let ptr1 = g.world_matrices_slice().as_ptr();
        assert!(g.has_cached_world_matrices());
        // Repeated read hits the exact cached slice with zero reallocation.
        let ptr2 = g.world_matrices_slice().as_ptr();
        assert_eq!(ptr1, ptr2);
        assert!(g.world_position(b).distance(Vec3::new(1.0, 7.0, 3.0)) < 1e-5);

        // set_visible / set_name do not invalidate cached world matrices.
        assert!(g.set_visible(a, false));
        assert!(g.set_name(a, "a_renamed"));
        assert!(g.has_cached_world_matrices());

        // transform_mut invalidates the cache.
        g.transform_mut(a).expect("a").position = Vec3::new(10.0, 0.0, 0.0);
        assert!(!g.has_cached_world_matrices());
        assert!(g.world_position(b).distance(Vec3::new(10.0, 5.0, 0.0)) < 1e-5);

        // Removing trailing slot `b` and re-adding at the same index bumps generation.
        let b_idx = b.index();
        assert!(g.remove(b));
        let b2 = g.add_child(a, "b2", Transform::IDENTITY);
        assert_eq!(b2.index(), b_idx);
        assert_ne!(b2, b);
        assert!(g.node(b).is_none());
        assert!(g.node(b2).is_some());

        // Clearing invalidates all old handles even when new nodes start at index 0.
        g.clear();
        let a2 = g.add_root("a2", Transform::IDENTITY);
        assert_eq!(a2.index(), a.index());
        assert_ne!(a2, a);
        assert!(g.node(a).is_none());
        assert!(g.node(a2).is_some());
    }

    #[test]
    fn intrusive_children_and_subtree_preserve_topological_order_and_idempotent_setters_keep_caches()
     {
        let mut g = SceneGraph::new();
        let root = g.add_root("root", Transform::from_xyz(1.0, 2.0, 3.0));
        let hole_a = g.add_child(root, "hole_a", Transform::IDENTITY);
        let kept_mid = g.add_child(root, "kept_mid", Transform::IDENTITY);
        let hole_b = g.add_child(root, "hole_b", Transform::IDENTITY);
        let kept_hi = g.add_child(root, "kept_hi", Transform::IDENTITY);

        // Free slots 1 and 3, then add a new child of `root` (reuses slot 1 < kept_mid=2)
        // and another child of `root` (reuses slot 3 between kept_mid=2 and kept_hi=4).
        assert!(g.remove(hole_a));
        assert!(g.remove(hole_b));
        let reused_lo = g.add_child(root, "reused_lo", Transform::IDENTITY);
        let reused_mid = g.add_child(root, "reused_mid", Transform::IDENTITY);
        let leaf = g.add_child(kept_mid, "leaf", Transform::IDENTITY);

        assert_eq!(reused_lo.index(), 1);
        assert_eq!(reused_mid.index(), 3);
        assert_eq!(
            g.children(root).collect::<Vec<_>>(),
            vec![reused_lo, kept_mid, reused_mid, kept_hi]
        );
        assert_eq!(
            g.subtree_nodes(root),
            vec![root, reused_lo, kept_mid, reused_mid, kept_hi, leaf]
        );

        // Reparent `reused_mid` (3) under `kept_mid` (2 < 3) and check both sibling lists.
        assert!(g.set_parent(reused_mid, Some(kept_mid)));
        assert_eq!(
            g.children(root).collect::<Vec<_>>(),
            vec![reused_lo, kept_mid, kept_hi]
        );
        assert_eq!(
            g.children(kept_mid).collect::<Vec<_>>(),
            vec![reused_mid, leaf]
        );

        // Populate both caches and verify bit-identical setter calls do not bump `version` or drop caches.
        let _ = g.world_matrices_slice();
        let _ = g.world_visibility_slice();
        let v0 = g.version();
        assert!(g.has_cached_world_matrices());
        assert!(g.set_position_if_changed(root, Vec3::new(1.0, 2.0, 3.0)));
        assert!(g.set_rotation_if_changed(root, Quat::IDENTITY));
        assert!(g.set_scale_if_changed(root, Vec3::ONE));
        assert!(g.set_transform_if_changed(root, Transform::from_xyz(1.0, 2.0, 3.0)));
        assert_eq!(g.version(), v0);
        assert!(g.has_cached_world_matrices());

        // Real translation update invalidates matrices while keeping visibility consistent.
        assert!(g.set_position_if_changed(root, Vec3::new(4.0, 2.0, 3.0)));
        assert_ne!(g.version(), v0);
        assert!(!g.has_cached_world_matrices());
        assert!(g.world_visible(leaf));
    }

    #[test]
    fn incremental_dirty_subtree_world_matrices_match_full_sweep_across_sparse_and_bulk_edits() {
        let mut g = SceneGraph::new();
        let root = g.add_root("root", Transform::from_xyz(1.0, 2.0, 3.0));
        let mut groups = Vec::new();
        let mut leaves = Vec::new();
        for i in 0..32_usize {
            let grp = g.add_child(
                root,
                format!("grp_{i}"),
                Transform::from_xyz(i as f32, 0.5, -1.0)
                    .with_rotation(Quat::from_rotation_y(i as f32 * 0.1)),
            );
            groups.push(grp);
            for j in 0..4_usize {
                let leaf = g.add_child(
                    grp,
                    format!("leaf_{i}_{j}"),
                    Transform::from_xyz(0.0, j as f32 * 0.5, 0.25),
                );
                leaves.push(leaf);
            }
        }
        assert!(g.len() > INCREMENTAL_MIN_SLOTS);

        let assert_matches_fresh = |graph: &SceneGraph| {
            let cached = graph.world_matrices_slice();
            let fresh = {
                let mut clone = graph.clone();
                clone.invalidate_worlds();
                clone.world_matrices()
            };
            assert_eq!(cached.len(), fresh.len());
            for (idx, (a, b)) in cached.iter().zip(fresh.iter()).enumerate() {
                assert!(
                    a.abs_diff_eq(*b, 1e-6),
                    "mismatch at slot {idx}: incremental={a:?}, fresh={b:?}"
                );
            }
        };

        // Initial build.
        let _ = g.world_matrices_slice();
        assert_matches_fresh(&g);

        // 1. Single dirty leaf node.
        assert!(g.set_position_if_changed(leaves[7], Vec3::new(9.0, 8.0, 7.0)));
        assert_matches_fresh(&g);

        // 2. Single dirty parent with children.
        assert!(g.set_rotation_if_changed(groups[3], Quat::from_rotation_x(0.75)));
        assert_matches_fresh(&g);

        // 3. Multiple dirty nodes including an ancestor and its own descendant (out-of-order).
        assert!(g.set_position_if_changed(leaves[12], Vec3::new(-3.0, 1.0, 2.0)));
        assert!(g.set_position_if_changed(groups[3], Vec3::new(5.0, -2.0, 4.0)));
        assert!(g.set_scale_if_changed(leaves[90], Vec3::splat(2.5)));
        assert_matches_fresh(&g);

        // 4. Reparenting a leaf under an earlier group.
        assert!(g.set_parent(leaves[20], Some(groups[1])));
        assert_matches_fresh(&g);

        // 5. Adding a new node after cache is populated.
        let extra = g.add_child(groups[0], "extra", Transform::from_xyz(2.0, 3.0, 4.0));
        assert_matches_fresh(&g);
        assert!(g.world_position(extra).is_finite());

        // 6. Bulk mutation (>10% of nodes) cleanly falls back to full linear sweep.
        for (k, &leaf) in leaves.iter().take(30).enumerate() {
            assert!(g.set_position_if_changed(leaf, Vec3::new(k as f32, 1.0, -1.0)));
        }
        assert_matches_fresh(&g);
    }
}
