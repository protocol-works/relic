//! Hierarchical scene graph: [`Transform`], [`SceneNode`], and an arena-backed [`SceneGraph`]
//! composing parent → child world matrices (the same model as Three.js `Object3D` / `Group`).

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

/// Handle to a node inside a [`SceneGraph`]. Handles are only valid for the graph that
/// created them and are invalidated by [`SceneGraph::clear`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct NodeId(usize);

impl NodeId {
    /// Arena index of the node.
    pub fn index(self) -> usize {
        self.0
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
/// Parents are always created before children, so the arena order is a valid
/// topological order and world matrices can be computed in a single forward sweep
/// ([`SceneGraph::world_matrices`]).
#[derive(Clone, Debug, Default)]
pub struct SceneGraph {
    nodes: Vec<SceneNode>,
}

impl SceneGraph {
    /// Creates an empty graph.
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of nodes.
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Whether the graph has no nodes.
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Removes every node, invalidating all [`NodeId`]s.
    pub fn clear(&mut self) {
        self.nodes.clear();
    }

    /// Adds a root node.
    pub fn add_root(&mut self, name: impl Into<String>, transform: Transform) -> NodeId {
        self.push(name.into(), None, transform)
    }

    /// Adds a child of `parent`.
    ///
    /// # Panics
    ///
    /// Never; an unknown `parent` is treated as a root so the arena order invariant holds.
    pub fn add_child(
        &mut self,
        parent: NodeId,
        name: impl Into<String>,
        transform: Transform,
    ) -> NodeId {
        let parent = (parent.0 < self.nodes.len()).then_some(parent);
        self.push(name.into(), parent, transform)
    }

    fn push(&mut self, name: String, parent: Option<NodeId>, transform: Transform) -> NodeId {
        let id = NodeId(self.nodes.len());
        self.nodes.push(SceneNode {
            name,
            parent,
            transform,
        });
        id
    }

    /// Looks up a node.
    pub fn node(&self, id: NodeId) -> Option<&SceneNode> {
        self.nodes.get(id.0)
    }

    /// Looks up a node's transform mutably.
    pub fn transform_mut(&mut self, id: NodeId) -> Option<&mut Transform> {
        self.nodes.get_mut(id.0).map(|n| &mut n.transform)
    }

    /// Sets `id`'s local visibility flag; returns `false` if `id` is unknown.
    pub fn set_visible(&mut self, id: NodeId, visible: bool) -> bool {
        if let Some(node) = self.nodes.get_mut(id.0) {
            node.transform.visible = visible;
            true
        } else {
            false
        }
    }

    /// Iterates `(id, node)` pairs in creation (topological) order.
    pub fn iter(&self) -> impl Iterator<Item = (NodeId, &SceneNode)> + '_ {
        self.nodes.iter().enumerate().map(|(i, n)| (NodeId(i), n))
    }

    /// Direct children of `id`.
    pub fn children(&self, id: NodeId) -> impl Iterator<Item = NodeId> + '_ {
        self.iter()
            .filter(move |(_, n)| n.parent == Some(id))
            .map(|(cid, _)| cid)
    }

    /// `false` if this node or any ancestor is hidden (or the id is unknown).
    pub fn world_visible(&self, id: NodeId) -> bool {
        let mut cur = Some(id);
        while let Some(nid) = cur {
            let Some(node) = self.nodes.get(nid.0) else {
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
    /// (identity for an unknown id).
    pub fn world_matrix(&self, id: NodeId) -> Mat4 {
        let Some(node) = self.nodes.get(id.0) else {
            return Mat4::IDENTITY;
        };
        let local = node.transform.local_matrix();
        match node.parent {
            // Parents always have smaller indices, so this recursion terminates.
            Some(p) if p.0 < id.0 => self.world_matrix(p) * local,
            _ => local,
        }
    }

    /// Composed world-space origin of `id` ([`Vec3::ZERO`] for an unknown id).
    pub fn world_position(&self, id: NodeId) -> Vec3 {
        self.world_matrix(id).transform_point3(Vec3::ZERO)
    }

    /// World matrices for every node, indexed by [`NodeId::index`], in one O(n) sweep.
    pub fn world_matrices(&self) -> Vec<Mat4> {
        let mut out: Vec<Mat4> = Vec::with_capacity(self.nodes.len());
        for node in &self.nodes {
            let local = node.transform.local_matrix();
            let world = match node.parent.and_then(|p| out.get(p.0)) {
                Some(parent) => *parent * local,
                None => local,
            };
            out.push(world);
        }
        out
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
}
