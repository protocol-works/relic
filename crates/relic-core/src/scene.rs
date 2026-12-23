//! Hierarchical scene graph: [`Transform`], [`SceneNode`], and an arena-backed [`SceneGraph`]
//! composing parent → child world matrices (the same model as Three.js `Object3D` / `Group`).

use std::collections::BTreeSet;
use std::sync::OnceLock;

use glam::{Mat4, Quat, Vec3};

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

/// Arena-allocated parent → child scene graph.
///
/// Parents are always created before children (`parent.index() < child.index()`), so the arena
/// order is a valid topological order and world matrices can be computed in a single forward sweep
/// ([`SceneGraph::world_matrices_slice`], lazily cached and automatically invalidated on transform
/// or hierarchy mutations). Removed node slots ([`SceneGraph::remove`]) increment their slot
/// generation counter before being recycled for future nodes whose parent precedes the freed index.
#[derive(Clone, Debug, Default)]
pub struct SceneGraph {
    slots: Vec<Option<SceneNode>>,
    generations: Vec<u32>,
    child_counts: Vec<u32>,
    free_slots: BTreeSet<usize>,
    live_count: usize,
    base_generation: u32,
    max_generation: u32,
    version: u64,
    cached_worlds: OnceLock<Vec<Mat4>>,
    cached_visible: OnceLock<Vec<bool>>,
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

    #[inline]
    fn invalidate_worlds(&mut self) {
        self.version = self.version.wrapping_add(1);
        let _ = self.cached_worlds.take();
        let _ = self.cached_visible.take();
    }

    /// Removes every node, invalidating all [`NodeId`]s (including future reuse of slot `0`).
    pub fn clear(&mut self) {
        self.slots.clear();
        self.child_counts.clear();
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
        if let Some(p) = parent
            && let Some(cnt) = self.child_counts.get_mut(p.index())
        {
            *cnt = cnt.saturating_add(1);
        }
        self.live_count += 1;
        self.invalidate_worlds();
        if let Some(reuse_idx) = self.free_slots.range(min_index..).next().copied() {
            self.free_slots.remove(&reuse_idx);
            if let Some(slot) = self.slots.get_mut(reuse_idx) {
                *slot = Some(node);
                if let Some(cnt) = self.child_counts.get_mut(reuse_idx) {
                    *cnt = 0;
                }
                let generation = self
                    .generations
                    .get(reuse_idx)
                    .copied()
                    .unwrap_or(self.base_generation);
                return NodeId::new(reuse_idx, generation);
            }
        }
        let idx = self.slots.len();
        self.slots.push(Some(node));
        self.child_counts.push(0);
        let generation = if idx < self.generations.len() {
            self.generations[idx]
        } else {
            self.generations.resize(idx + 1, self.base_generation);
            self.base_generation
        };
        NodeId::new(idx, generation)
    }

    /// Returns `true` if `id` is live and currently has at least one direct child.
    #[inline]
    pub fn has_children(&self, id: NodeId) -> bool {
        self.is_live(id) && self.child_counts.get(id.index()).copied().unwrap_or(0) > 0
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
        let mut out = vec![id];
        let base = id.index();
        let span = self.slots.len() - base;
        let mut in_subtree = vec![false; span];
        in_subtree[0] = true;
        for idx in (base + 1)..self.slots.len() {
            if let Some(node) = &self.slots[idx]
                && let Some(parent) = node.parent
                && parent.index() >= base
                && in_subtree[parent.index() - base]
            {
                in_subtree[idx - base] = true;
                let generation = self
                    .generations
                    .get(idx)
                    .copied()
                    .unwrap_or(self.base_generation);
                out.push(NodeId::new(idx, generation));
            }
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
        if let Some(gen_slot) = self.generations.get_mut(idx) {
            *gen_slot = gen_slot.wrapping_add(1);
            if *gen_slot > self.max_generation {
                self.max_generation = *gen_slot;
            }
        }
        if let Some(p) = removed.parent
            && let Some(cnt) = self.child_counts.get_mut(p.index())
        {
            *cnt = cnt.saturating_sub(1);
        }
        self.live_count = self.live_count.saturating_sub(1);
        let had_children = self.child_counts.get(idx).copied().unwrap_or(0) > 0;
        if let Some(cnt) = self.child_counts.get_mut(idx) {
            *cnt = 0;
        }
        if had_children {
            for child_slot in self.slots.iter_mut().skip(idx + 1) {
                if let Some(child) = child_slot
                    && child.parent == Some(id)
                {
                    child.parent = None;
                }
            }
        }
        self.free_slots.insert(idx);
        while self.slots.last().is_some_and(Option::is_none) {
            let popped_idx = self.slots.len() - 1;
            self.slots.pop();
            self.child_counts.pop();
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
        if let Some(old_p) = old_parent
            && let Some(cnt) = self.child_counts.get_mut(old_p.index())
        {
            *cnt = cnt.saturating_sub(1);
        }
        if let Some(new_p) = parent
            && let Some(cnt) = self.child_counts.get_mut(new_p.index())
        {
            *cnt = cnt.saturating_add(1);
        }
        self.invalidate_worlds();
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
        self.invalidate_worlds();
        self.slots
            .get_mut(id.index())
            .and_then(Option::as_mut)
            .map(|n| &mut n.transform)
    }

    /// Sets `id`'s local visibility flag; returns `false` if `id` is unknown or stale.
    pub fn set_visible(&mut self, id: NodeId, visible: bool) -> bool {
        if !self.is_live(id) {
            return false;
        }
        if let Some(Some(node)) = self.slots.get_mut(id.index()) {
            if node.transform.visible != visible {
                node.transform.visible = visible;
                let _ = self.cached_visible.take();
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

    /// Direct children of `id`.
    pub fn children(&self, id: NodeId) -> impl Iterator<Item = NodeId> + '_ {
        self.iter()
            .filter(move |(_, n)| n.parent == Some(id))
            .map(|(cid, _)| cid)
    }

    /// `false` if this node or any ancestor is hidden (or the id is unknown/stale).
    pub fn world_visible(&self, id: NodeId) -> bool {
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
        let local = node.transform.local_matrix();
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

    fn compute_world_matrices(&self) -> Vec<Mat4> {
        let mut out: Vec<Mat4> = Vec::with_capacity(self.slots.len());
        for slot in &self.slots {
            let world = match slot {
                Some(node) => {
                    let local = node.transform.local_matrix();
                    match node.parent.and_then(|p| out.get(p.index())) {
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
            };
            out.push(world);
        }
        out
    }

    fn compute_world_visibility(&self) -> Vec<bool> {
        let mut out: Vec<bool> = Vec::with_capacity(self.slots.len());
        for slot in &self.slots {
            let vis = match slot {
                Some(node) => {
                    let parent_vis = node
                        .parent
                        .and_then(|p| out.get(p.index()).copied())
                        .unwrap_or(true);
                    node.transform.visible && parent_vis
                }
                None => false,
            };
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
}
