//! Command-Pattern scene undo/redo engine ([`EditorCommand`], [`EditorHistory`]).

use std::collections::VecDeque;

use glam::Vec3;

use crate::material::StandardMaterial;
use crate::scene::{NodeId, Transform};
use crate::world::{Mesh, Scene};

/// Default maximum undo stack capacity retained by [`EditorHistory::new`] (`128` commands).
pub const DEFAULT_EDITOR_HISTORY_LIMIT: usize = 128;

/// Snapshot of a single scene node and its optional [`Mesh`] payload inside a
/// [`NodeSubtreeSnapshot`].
#[derive(Clone, Debug, PartialEq)]
pub struct SavedNodeEntry {
    /// Node debug name.
    pub name: String,
    /// Parent index inside [`NodeSubtreeSnapshot::entries`] (`None` for the subtree root).
    pub local_parent: Option<usize>,
    /// Local transform relative to `local_parent` (or [`NodeSubtreeSnapshot::parent`]).
    pub transform: Transform,
    /// Optional full [`Mesh`] payload (preserving geometry, material, morphs, and shadow/pick flags).
    pub mesh: Option<Mesh>,
    /// Whether this node was highlighted in [`Scene::outlined_nodes`].
    pub outlined: bool,
}

/// Complete hierarchical snapshot of a [`Scene`] node and all of its descendants, enabling
/// lossless [`EditorCommand::DuplicateNode`] and [`EditorCommand::DeleteNode`] undo/redo cycles.
#[derive(Clone, Debug, PartialEq)]
pub struct NodeSubtreeSnapshot {
    /// Parent of the subtree root in the target [`Scene`] (`None` for root-level nodes).
    pub parent: Option<NodeId>,
    /// Topological list of nodes in the subtree (`entries[0]` is the subtree root).
    pub entries: Vec<SavedNodeEntry>,
    /// Live [`NodeId`] of each entry when last present in the scene, used to remap historical
    /// commands when a deleted or un-duplicated subtree is respawned with new generational handles.
    pub live_ids: Vec<NodeId>,
}

impl NodeSubtreeSnapshot {
    /// Captures `root` and all of its descendants from `scene` (`None` if `root` is not live).
    pub fn capture(scene: &Scene, root: NodeId) -> Option<Self> {
        let graph = scene.graph();
        let root_node = graph.node(root)?;
        let parent = root_node.parent;
        let subtree = graph.subtree_nodes(root);
        if subtree.is_empty() {
            return None;
        }

        let mut entries = Vec::with_capacity(subtree.len());
        for (local_idx, &nid) in subtree.iter().enumerate() {
            let snode = graph.node(nid)?;
            let local_parent = if local_idx == 0 {
                None
            } else {
                snode
                    .parent
                    .and_then(|p| subtree[..local_idx].iter().position(|&cand| cand == p))
            };
            let mesh = scene.mesh(nid).map(|entry| {
                let mut m = Mesh::new(entry.geometry.clone(), entry.material)
                    .with_name(snode.name.clone())
                    .with_transform(snode.transform)
                    .with_pickable(entry.pickable)
                    .with_cast_shadow(entry.cast_shadow)
                    .with_receive_shadow(entry.receive_shadow)
                    .with_frustum_culled(entry.frustum_culled)
                    .with_reflect_in_mirrors(entry.reflect_in_mirrors);
                m.shader = entry.shader.clone();
                m.morph_targets = entry.morph_targets.clone();
                m.morph_weights = entry.morph_weights.clone();
                m.env_probe = entry.env_probe;
                m.lightmap = entry.lightmap;
                m
            });
            entries.push(SavedNodeEntry {
                name: snode.name.clone(),
                local_parent,
                transform: snode.transform,
                mesh,
                outlined: scene.is_outlined(nid),
            });
        }

        Some(Self {
            parent,
            entries,
            live_ids: subtree,
        })
    }

    fn spawn_into(
        &self,
        scene: &mut Scene,
        root_offset: Vec3,
        override_root_name: Option<&str>,
        preserve_outlines: bool,
    ) -> Option<(NodeId, Vec<NodeId>)> {
        let first = self.entries.first()?;
        let attach_parent = self.parent.filter(|&p| scene.graph().is_live(p));
        let mut spawned = Vec::with_capacity(self.entries.len());

        for (i, entry) in self.entries.iter().enumerate() {
            let name = if i == 0 {
                override_root_name.unwrap_or(&first.name)
            } else {
                entry.name.as_str()
            };
            let mut tf = entry.transform;
            if i == 0 {
                tf.position += root_offset;
            }
            let parent_id = if i == 0 {
                attach_parent
            } else {
                entry.local_parent.and_then(|lp| spawned.get(lp).copied())
            };

            let nid = match &entry.mesh {
                Some(template) => {
                    let mut mesh = template.clone();
                    mesh.name = name.to_owned();
                    mesh.transform = tf;
                    match parent_id {
                        Some(p) => scene.add_mesh_to(p, mesh),
                        None => scene.add_mesh(mesh),
                    }
                }
                None => match parent_id {
                    Some(p) => scene.add_group_to(p, name.to_owned(), tf),
                    None => scene.add_group(name.to_owned(), tf),
                },
            };
            if preserve_outlines && entry.outlined {
                scene.add_outlined_node(nid);
            }
            spawned.push(nid);
        }

        let root_id = *spawned.first()?;
        Some((root_id, spawned))
    }

    fn remap_id(&mut self, old: NodeId, new: NodeId) {
        if self.parent == Some(old) {
            self.parent = Some(new);
        }
        for id in &mut self.live_ids {
            if *id == old {
                *id = new;
            }
        }
    }
}

/// Reversible scene-editing command executed and tracked by [`EditorHistory`].
#[derive(Clone, Debug, PartialEq)]
#[expect(
    clippy::large_enum_variant,
    reason = "bounded undo stack stores Copy StandardMaterial snapshots inline without per-edit heap allocations"
)]
pub enum EditorCommand {
    /// Replaces `node`'s local [`Transform`] (`before` → `after`).
    SetTransform {
        /// Target scene node.
        node: NodeId,
        /// Local transform prior to the edit.
        before: Transform,
        /// Local transform after the edit.
        after: Transform,
    },
    /// Replaces `node`'s surface [`StandardMaterial`] (`before` → `after`).
    SetMaterial {
        /// Target surface node.
        node: NodeId,
        /// Material prior to the edit.
        before: StandardMaterial,
        /// Material after the edit.
        after: StandardMaterial,
    },
    /// Replaces `node`'s local visibility flag (`before` → `after`).
    SetVisibility {
        /// Target scene node.
        node: NodeId,
        /// Visibility flag prior to the edit.
        before: bool,
        /// Visibility flag after the edit.
        after: bool,
    },
    /// Clones `source` (and all of its descendants) as a sibling subtree translated by
    /// `position_offset`.
    DuplicateNode {
        /// Source node to duplicate.
        source: NodeId,
        /// Local translation offset applied to the duplicated subtree root.
        position_offset: Vec3,
        /// Optional explicit name for the duplicated root (`None` appends `" Copy"`).
        new_name: Option<String>,
        /// Captured subtree snapshot (automatically populated on first execution when `None`).
        snapshot: Option<NodeSubtreeSnapshot>,
        /// Live [`NodeId`] of the spawned duplicate root while present in the scene.
        spawned: Option<NodeId>,
    },
    /// Removes `node` (and all of its descendants) from the scene while retaining a full
    /// [`NodeSubtreeSnapshot`] for exact restoration on undo.
    DeleteNode {
        /// Target node to remove.
        node: NodeId,
        /// Captured subtree snapshot (automatically populated prior to removal when `None`).
        snapshot: Option<NodeSubtreeSnapshot>,
    },
}

impl EditorCommand {
    /// Creates a [`Self::SetTransform`] command.
    pub const fn set_transform(node: NodeId, before: Transform, after: Transform) -> Self {
        Self::SetTransform {
            node,
            before,
            after,
        }
    }

    /// Creates a [`Self::SetMaterial`] command.
    pub const fn set_material(
        node: NodeId,
        before: StandardMaterial,
        after: StandardMaterial,
    ) -> Self {
        Self::SetMaterial {
            node,
            before,
            after,
        }
    }

    /// Creates a [`Self::SetVisibility`] command.
    pub const fn set_visibility(node: NodeId, before: bool, after: bool) -> Self {
        Self::SetVisibility {
            node,
            before,
            after,
        }
    }

    /// Creates a [`Self::DuplicateNode`] command offsetting the duplicate root by `position_offset`.
    pub const fn duplicate_node(source: NodeId, position_offset: Vec3) -> Self {
        Self::DuplicateNode {
            source,
            position_offset,
            new_name: None,
            snapshot: None,
            spawned: None,
        }
    }

    /// Creates a [`Self::DuplicateNode`] command with an explicit root `name`.
    pub fn duplicate_node_named(
        source: NodeId,
        position_offset: Vec3,
        name: impl Into<String>,
    ) -> Self {
        Self::DuplicateNode {
            source,
            position_offset,
            new_name: Some(name.into()),
            snapshot: None,
            spawned: None,
        }
    }

    /// Creates a [`Self::DeleteNode`] command for `node`.
    pub const fn delete_node(node: NodeId) -> Self {
        Self::DeleteNode {
            node,
            snapshot: None,
        }
    }

    /// Human-readable action title suitable for undo/redo menu labels.
    pub const fn label(&self) -> &'static str {
        match self {
            Self::SetTransform { .. } => "Set Transform",
            Self::SetMaterial { .. } => "Set Material",
            Self::SetVisibility { .. } => "Set Visibility",
            Self::DuplicateNode { .. } => "Duplicate Node",
            Self::DeleteNode { .. } => "Delete Node",
        }
    }

    /// Primary [`NodeId`] affected by this command (for [`Self::DuplicateNode`], returns the
    /// spawned duplicate root when live, falling back to `source`).
    pub fn primary_node(&self) -> NodeId {
        match *self {
            Self::SetTransform { node, .. }
            | Self::SetMaterial { node, .. }
            | Self::SetVisibility { node, .. }
            | Self::DeleteNode { node, .. } => node,
            Self::DuplicateNode {
                source, spawned, ..
            } => spawned.unwrap_or(source),
        }
    }

    fn remap_node_id(&mut self, old: NodeId, new: NodeId) {
        match self {
            Self::SetTransform { node, .. }
            | Self::SetMaterial { node, .. }
            | Self::SetVisibility { node, .. } => {
                if *node == old {
                    *node = new;
                }
            }
            Self::DuplicateNode {
                source,
                snapshot,
                spawned,
                ..
            } => {
                if *source == old {
                    *source = new;
                }
                if *spawned == Some(old) {
                    *spawned = Some(new);
                }
                if let Some(snap) = snapshot {
                    snap.remap_id(old, new);
                }
            }
            Self::DeleteNode { node, snapshot } => {
                if *node == old {
                    *node = new;
                }
                if let Some(snap) = snapshot {
                    snap.remap_id(old, new);
                }
            }
        }
    }

    fn apply_forward(&mut self, scene: &mut Scene) -> Option<Vec<(NodeId, NodeId)>> {
        match self {
            Self::SetTransform { node, after, .. } => {
                let tf = scene.transform_mut(*node)?;
                *tf = *after;
                Some(Vec::new())
            }
            Self::SetMaterial { node, after, .. } => {
                let _ = scene.material(*node)?;
                scene.replace_node_material(*node, *after);
                Some(Vec::new())
            }
            Self::SetVisibility { node, after, .. } => {
                scene.set_visible(*node, *after).then_some(Vec::new())
            }
            Self::DuplicateNode {
                source,
                position_offset,
                new_name,
                snapshot,
                spawned,
            } => {
                if snapshot.is_none() {
                    *snapshot = NodeSubtreeSnapshot::capture(scene, *source);
                }
                let snap = snapshot.as_mut()?;
                let prev_ids = snap.live_ids.clone();
                let first_time = spawned.is_none();
                let default_copy_name = snap
                    .entries
                    .first()
                    .map(|e| format!("{} Copy", e.name))
                    .unwrap_or_else(|| String::from("Node Copy"));
                let chosen_name = new_name.as_deref().unwrap_or(default_copy_name.as_str());
                let (root_id, spawned_ids) =
                    snap.spawn_into(scene, *position_offset, Some(chosen_name), false)?;
                let mut remaps = Vec::new();
                if !first_time && prev_ids.len() == spawned_ids.len() {
                    for (&old_id, &new_id) in prev_ids.iter().zip(spawned_ids.iter()) {
                        if old_id != new_id {
                            remaps.push((old_id, new_id));
                        }
                    }
                }
                snap.live_ids = spawned_ids;
                *spawned = Some(root_id);
                Some(remaps)
            }
            Self::DeleteNode { node, snapshot } => {
                if !scene.graph().is_live(*node) {
                    return None;
                }
                let fresh = NodeSubtreeSnapshot::capture(scene, *node)?;
                *snapshot = Some(fresh);
                scene.remove_node(*node).then_some(Vec::new())
            }
        }
    }

    fn apply_backward(&mut self, scene: &mut Scene) -> Option<Vec<(NodeId, NodeId)>> {
        match self {
            Self::SetTransform { node, before, .. } => {
                let tf = scene.transform_mut(*node)?;
                *tf = *before;
                Some(Vec::new())
            }
            Self::SetMaterial { node, before, .. } => {
                let _ = scene.material(*node)?;
                scene.replace_node_material(*node, *before);
                Some(Vec::new())
            }
            Self::SetVisibility { node, before, .. } => {
                scene.set_visible(*node, *before).then_some(Vec::new())
            }
            Self::DuplicateNode { spawned, .. } => {
                let dup_root = (*spawned)?;
                scene.remove_node(dup_root).then_some(Vec::new())
            }
            Self::DeleteNode { node, snapshot } => {
                let snap = snapshot.as_mut()?;
                let prev_ids = snap.live_ids.clone();
                let (restored_root, restored_ids) =
                    snap.spawn_into(scene, Vec3::ZERO, None, true)?;
                let mut remaps = Vec::new();
                if prev_ids.len() == restored_ids.len() {
                    for (&old_id, &new_id) in prev_ids.iter().zip(restored_ids.iter()) {
                        if old_id != new_id {
                            remaps.push((old_id, new_id));
                        }
                    }
                }
                snap.live_ids = restored_ids;
                *node = restored_root;
                Some(remaps)
            }
        }
    }
}

/// Bounded Command-Pattern undo/redo stack driving reversible edits on a [`Scene`].
#[derive(Clone, Debug)]
pub struct EditorHistory {
    undo_stack: VecDeque<EditorCommand>,
    redo_stack: Vec<EditorCommand>,
    max_entries: usize,
}

impl Default for EditorHistory {
    fn default() -> Self {
        Self::new()
    }
}

impl EditorHistory {
    /// Creates an empty [`EditorHistory`] retaining up to [`DEFAULT_EDITOR_HISTORY_LIMIT`] (`128`)
    /// undo steps.
    pub fn new() -> Self {
        Self::with_max_entries(DEFAULT_EDITOR_HISTORY_LIMIT)
    }

    /// Creates an empty [`EditorHistory`] bounded to at most `max_entries` (`>= 1`) undo steps.
    pub fn with_max_entries(max_entries: usize) -> Self {
        let cap = max_entries.max(1);
        Self {
            undo_stack: VecDeque::with_capacity(cap.min(64)),
            redo_stack: Vec::new(),
            max_entries: cap,
        }
    }

    /// Maximum number of undo entries retained before the oldest entry is evicted.
    #[inline]
    pub const fn max_entries(&self) -> usize {
        self.max_entries
    }

    /// Whether at least one executed command can be undone.
    #[inline]
    pub fn can_undo(&self) -> bool {
        !self.undo_stack.is_empty()
    }

    /// Whether at least one undone command can be redone.
    #[inline]
    pub fn can_redo(&self) -> bool {
        !self.redo_stack.is_empty()
    }

    /// Number of commands currently on the undo stack.
    #[inline]
    pub fn undo_len(&self) -> usize {
        self.undo_stack.len()
    }

    /// Number of commands currently on the redo stack.
    #[inline]
    pub fn redo_len(&self) -> usize {
        self.redo_stack.len()
    }

    /// Clears both the undo and redo stacks.
    pub fn clear(&mut self) {
        self.undo_stack.clear();
        self.redo_stack.clear();
    }

    /// Inspects the most recently executed command at the top of the undo stack.
    #[inline]
    pub fn peek_undo(&self) -> Option<&EditorCommand> {
        self.undo_stack.back()
    }

    /// Inspects the next command that [`Self::redo`] will re-apply.
    #[inline]
    pub fn peek_redo(&self) -> Option<&EditorCommand> {
        self.redo_stack.last()
    }

    /// If the command at the top of the undo stack is a [`EditorCommand::DuplicateNode`], returns
    /// its newly spawned root [`NodeId`].
    pub fn last_spawned_node(&self) -> Option<NodeId> {
        match self.undo_stack.back()? {
            EditorCommand::DuplicateNode { spawned, .. } => *spawned,
            _ => None,
        }
    }

    /// Executes `cmd` against `scene`, clearing any pending redo branch and pushing `cmd` onto the
    /// bounded undo stack. Returns `false` without altering history if `cmd` targeted an invalid
    /// or non-existent node.
    pub fn execute(&mut self, scene: &mut Scene, mut cmd: EditorCommand) -> bool {
        let Some(remaps) = cmd.apply_forward(scene) else {
            return false;
        };
        self.apply_remaps(&remaps);
        self.redo_stack.clear();
        while self.undo_stack.len() >= self.max_entries {
            self.undo_stack.pop_front();
        }
        self.undo_stack.push_back(cmd);
        true
    }

    /// Reverses the most recent command on the undo stack and moves it onto the redo stack.
    /// Returns `false` if [`Self::can_undo`] is `false` or the undo step could not be applied.
    pub fn undo(&mut self, scene: &mut Scene) -> bool {
        let Some(mut cmd) = self.undo_stack.pop_back() else {
            return false;
        };
        let Some(remaps) = cmd.apply_backward(scene) else {
            return false;
        };
        self.apply_remaps(&remaps);
        self.redo_stack.push(cmd);
        true
    }

    /// Re-applies the most recently undone command from the redo stack and moves it back onto the
    /// undo stack. Returns `false` if [`Self::can_redo`] is `false`.
    pub fn redo(&mut self, scene: &mut Scene) -> bool {
        let Some(mut cmd) = self.redo_stack.pop() else {
            return false;
        };
        let Some(remaps) = cmd.apply_forward(scene) else {
            return false;
        };
        self.apply_remaps(&remaps);
        while self.undo_stack.len() >= self.max_entries {
            self.undo_stack.pop_front();
        }
        self.undo_stack.push_back(cmd);
        true
    }

    fn apply_remaps(&mut self, remaps: &[(NodeId, NodeId)]) {
        for &(old, new) in remaps {
            for entry in &mut self.undo_stack {
                entry.remap_node_id(old, new);
            }
            for entry in &mut self.redo_stack {
                entry.remap_node_id(old, new);
            }
        }
    }
}
