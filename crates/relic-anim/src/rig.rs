//! Topological skeletal rig descriptor ([`Rig`], [`RigBuilder`], [`RigError`]).
//!
//! Every bone index `i` in a [`Rig`] strictly satisfies `parent(i) < i`, enabling single-pass
//! forward kinematics, branch masking, and inverse-kinematics propagation with zero recursion or
//! steady-state heap allocations.

use std::collections::HashMap;
use std::fmt;

use glam::Mat4;
use relic_core::{NodeId, Scene, SceneGraph, Skeleton, Transform};

use crate::math::decompose_mat4_to_transform;

/// Validation error returned when constructing a [`Rig`] with invalid hierarchy indices or slices.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RigError {
    /// Input arrays (`names`, `parents`, `bind_transforms`) have mismatched lengths.
    LengthMismatch {
        /// Number of bone names provided.
        names: usize,
        /// Number of parent entries provided.
        parents: usize,
        /// Number of bind transforms provided.
        transforms: usize,
    },
    /// A bone referenced a parent index `>= bone_index`, violating topological order (`parent < child`).
    NonTopologicalParent {
        /// Child bone index.
        bone: usize,
        /// Invalid parent bone index (`>= bone`).
        parent: usize,
    },
    /// Two bones shared the same non-empty name.
    DuplicateBoneName(String),
}

impl fmt::Display for RigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LengthMismatch {
                names,
                parents,
                transforms,
            } => write!(
                f,
                "rig slice length mismatch (names={names}, parents={parents}, transforms={transforms})"
            ),
            Self::NonTopologicalParent { bone, parent } => write!(
                f,
                "bone {bone} has parent {parent} (topological order requires parent < bone)"
            ),
            Self::DuplicateBoneName(name) => write!(f, "duplicate bone name '{name}' in rig"),
        }
    }
}

impl std::error::Error for RigError {}

/// Incremental builder for constructing a topological [`Rig`].
#[derive(Clone, Debug, Default)]
pub struct RigBuilder {
    names: Vec<String>,
    parents: Vec<Option<usize>>,
    bind_local: Vec<Transform>,
    custom_ibms: Vec<Option<Mat4>>,
    root_motion_bone: Option<usize>,
}

impl RigBuilder {
    /// Creates an empty rig builder.
    pub fn new() -> Self {
        Self::default()
    }

    /// Appends a root bone (no parent) and returns its bone index.
    pub fn add_root(&mut self, name: impl Into<String>, bind: Transform) -> usize {
        self.push_bone(name.into(), None, bind, None)
    }

    /// Appends a child bone under `parent` (`parent < new_index`) and returns its bone index.
    pub fn add_bone(&mut self, name: impl Into<String>, parent: usize, bind: Transform) -> usize {
        self.push_bone(name.into(), Some(parent), bind, None)
    }

    /// Appends a bone with an optional parent and explicit inverse-bind matrix.
    pub fn add_bone_with_ibm(
        &mut self,
        name: impl Into<String>,
        parent: Option<usize>,
        bind: Transform,
        inverse_bind_matrix: Mat4,
    ) -> usize {
        self.push_bone(name.into(), parent, bind, Some(inverse_bind_matrix))
    }

    /// Designates which bone carries root motion (defaults to bone `0` when non-empty).
    #[must_use]
    pub fn with_root_motion_bone(mut self, bone: usize) -> Self {
        self.root_motion_bone = Some(bone);
        self
    }

    fn push_bone(
        &mut self,
        name: String,
        parent: Option<usize>,
        bind: Transform,
        ibm: Option<Mat4>,
    ) -> usize {
        let idx = self.names.len();
        self.names.push(name);
        self.parents.push(parent);
        self.bind_local.push(bind);
        self.custom_ibms.push(ibm);
        idx
    }

    /// Validates topological order and builds the immutable [`Rig`].
    pub fn build(self) -> Result<Rig, RigError> {
        let mut rig = Rig::new(self.names, self.parents, self.bind_local)?;
        for (i, maybe_ibm) in self.custom_ibms.into_iter().enumerate() {
            if let Some(ibm) = maybe_ibm {
                rig.inverse_bind_matrices[i] = ibm;
            }
        }
        if let Some(rm) = self.root_motion_bone
            && rm < rig.bone_count()
        {
            rig.root_motion_bone = Some(rm);
        }
        Ok(rig)
    }
}

/// Immutable, data-oriented character skeleton definition in strict topological order (`parent < child`).
#[derive(Clone, Debug, PartialEq)]
pub struct Rig {
    names: Vec<String>,
    parents: Vec<Option<usize>>,
    bind_local: Vec<Transform>,
    bind_model: Vec<Mat4>,
    inverse_bind_matrices: Vec<Mat4>,
    name_to_index: HashMap<String, usize>,
    skeleton_joint_to_bone: Vec<usize>,
    root_motion_bone: Option<usize>,
}

impl Rig {
    /// Starts a [`RigBuilder`].
    pub fn builder() -> RigBuilder {
        RigBuilder::new()
    }

    /// Constructs a [`Rig`] from parallel slices in strict topological order (`parent < child`).
    pub fn new(
        names: Vec<String>,
        parents: Vec<Option<usize>>,
        bind_local: Vec<Transform>,
    ) -> Result<Self, RigError> {
        let n = names.len();
        if parents.len() != n || bind_local.len() != n {
            return Err(RigError::LengthMismatch {
                names: n,
                parents: parents.len(),
                transforms: bind_local.len(),
            });
        }
        let mut name_to_index = HashMap::with_capacity(n);
        let mut bind_model = Vec::with_capacity(n);
        let mut inverse_bind_matrices = Vec::with_capacity(n);

        for i in 0..n {
            if let Some(p) = parents[i]
                && p >= i
            {
                return Err(RigError::NonTopologicalParent { bone: i, parent: p });
            }
            if !names[i].is_empty() && name_to_index.insert(names[i].clone(), i).is_some() {
                return Err(RigError::DuplicateBoneName(names[i].clone()));
            }
            let local_m = bind_local[i].local_matrix();
            let model_m = match parents[i] {
                Some(p) => bind_model[p] * local_m,
                None => local_m,
            };
            let ibm = if model_m.determinant().abs() > 1e-12 {
                model_m.inverse()
            } else {
                Mat4::IDENTITY
            };
            bind_model.push(model_m);
            inverse_bind_matrices.push(ibm);
        }

        let skeleton_joint_to_bone = (0..n).collect();
        let root_motion_bone = (n > 0).then_some(0);

        Ok(Self {
            names,
            parents,
            bind_local,
            bind_model,
            inverse_bind_matrices,
            name_to_index,
            skeleton_joint_to_bone,
            root_motion_bone,
        })
    }

    /// Bridges directly from a [`relic_core::Skeleton`] without requiring a [`SceneGraph`].
    ///
    /// Extracts bind-pose model matrices by inverting [`Skeleton::inverse_bind_matrices`] and
    /// assigns deterministic `"joint_{i}"` names. When a [`SceneGraph`] or [`Scene`] is also
    /// available, prefer [`Self::from_skeleton_in_graph`] or [`Self::from_skeleton_in_scene`] so
    /// bone names and parent-child topology are imported as well.
    pub fn from_skeleton(skeleton: &Skeleton) -> Self {
        let n = skeleton.joint_count();
        let mut names = Vec::with_capacity(n);
        let parents = vec![None; n];
        let mut bind_local = Vec::with_capacity(n);
        let mut bind_model = Vec::with_capacity(n);
        let mut inverse_bind_matrices = Vec::with_capacity(n);
        let mut name_to_index = HashMap::with_capacity(n);

        for i in 0..n {
            let name = format!("joint_{i}");
            name_to_index.insert(name.clone(), i);
            names.push(name);

            let ibm = skeleton
                .inverse_bind_matrices
                .get(i)
                .copied()
                .unwrap_or(Mat4::IDENTITY);
            let world = if ibm.determinant().abs() > 1e-12 {
                ibm.inverse()
            } else {
                Mat4::IDENTITY
            };
            bind_local.push(decompose_mat4_to_transform(world));
            bind_model.push(world);
            inverse_bind_matrices.push(ibm);
        }

        Self {
            names,
            parents,
            bind_local,
            bind_model,
            inverse_bind_matrices,
            name_to_index,
            skeleton_joint_to_bone: (0..n).collect(),
            root_motion_bone: (n > 0).then_some(0),
        }
    }

    /// Builds a full hierarchical [`Rig`] from a [`Skeleton`] and its owning [`SceneGraph`],
    /// preserving node names, resolving nearest-skeleton-ancestor parent links, and topologically
    /// ordering bones (`parent < child`) while retaining the exact joint-palette mapping.
    pub fn from_skeleton_in_graph(skeleton: &Skeleton, graph: &SceneGraph) -> Self {
        let n = skeleton.joint_count();
        if n == 0 {
            return Self::from_skeleton(skeleton);
        }
        let mut node_to_joint: HashMap<NodeId, usize> = HashMap::with_capacity(n);
        for (j, &nid) in skeleton.joints.iter().take(n).enumerate() {
            node_to_joint.insert(nid, j);
        }

        // Resolve each joint's nearest ancestor that is also in `skeleton.joints`.
        let mut joint_parents: Vec<Option<usize>> = vec![None; n];
        for (j, &nid) in skeleton.joints.iter().take(n).enumerate() {
            let mut cur = graph.node(nid).and_then(|node| node.parent);
            while let Some(anc) = cur {
                if let Some(&pj) = node_to_joint.get(&anc)
                    && pj != j
                {
                    joint_parents[j] = Some(pj);
                    break;
                }
                cur = graph.node(anc).and_then(|node| node.parent);
            }
        }

        // Produce a topological ordering (`parent < child`) via depth-first post-order over roots.
        let mut order: Vec<usize> = Vec::with_capacity(n);
        let mut state = vec![0_u8; n]; // 0 = unvisited, 1 = visiting, 2 = emitted
        fn visit(
            j: usize,
            joint_parents: &[Option<usize>],
            state: &mut [u8],
            order: &mut Vec<usize>,
        ) {
            if state[j] == 2 {
                return;
            }
            if state[j] == 1 {
                // Break unexpected cycle defensively.
                return;
            }
            state[j] = 1;
            if let Some(p) = joint_parents[j] {
                visit(p, joint_parents, state, order);
            }
            state[j] = 2;
            order.push(j);
        }
        for j in 0..n {
            visit(j, &joint_parents, &mut state, &mut order);
        }

        let mut skeleton_joint_to_bone = vec![0_usize; n];
        for (bone_idx, &joint_idx) in order.iter().enumerate() {
            skeleton_joint_to_bone[joint_idx] = bone_idx;
        }

        let mut names = Vec::with_capacity(n);
        let mut parents = Vec::with_capacity(n);
        let mut bind_local = Vec::with_capacity(n);
        let mut bind_model = Vec::with_capacity(n);
        let mut inverse_bind_matrices = Vec::with_capacity(n);
        let mut name_to_index = HashMap::with_capacity(n);

        for (bone_idx, &joint_idx) in order.iter().enumerate() {
            let nid = skeleton.joints[joint_idx];
            let raw_name = graph
                .node(nid)
                .map(|sn| sn.name.as_str())
                .filter(|s| !s.is_empty());
            let mut name = match raw_name {
                Some(s) => s.to_owned(),
                None => format!("joint_{joint_idx}"),
            };
            if name_to_index.contains_key(&name) {
                name = format!("{name}_{joint_idx}");
            }
            name_to_index.insert(name.clone(), bone_idx);
            names.push(name);

            let parent_bone = joint_parents[joint_idx]
                .map(|pj| skeleton_joint_to_bone[pj])
                .filter(|&pb| pb < bone_idx);
            parents.push(parent_bone);

            let ibm = skeleton
                .inverse_bind_matrices
                .get(joint_idx)
                .copied()
                .unwrap_or(Mat4::IDENTITY);
            let model_m = if ibm.determinant().abs() > 1e-12 {
                ibm.inverse()
            } else {
                graph.world_matrix(nid)
            };
            let local_tf = match parent_bone {
                Some(pb) => {
                    let p_model: Mat4 = bind_model[pb];
                    if p_model.determinant().abs() > 1e-12 {
                        decompose_mat4_to_transform(p_model.inverse() * model_m)
                    } else {
                        graph
                            .node(nid)
                            .map_or(Transform::IDENTITY, |sn| sn.transform)
                    }
                }
                None => decompose_mat4_to_transform(model_m),
            };
            bind_local.push(local_tf);
            bind_model.push(model_m);
            inverse_bind_matrices.push(ibm);
        }

        Self {
            names,
            parents,
            bind_local,
            bind_model,
            inverse_bind_matrices,
            name_to_index,
            skeleton_joint_to_bone,
            root_motion_bone: (n > 0).then_some(0),
        }
    }

    /// Builds a full hierarchical [`Rig`] from a [`Skeleton`] and its owning [`Scene`].
    #[inline]
    pub fn from_skeleton_in_scene(skeleton: &Skeleton, scene: &Scene) -> Self {
        Self::from_skeleton_in_graph(skeleton, scene.graph())
    }

    /// Sets the designated root-motion bone index (clamped to valid bones).
    #[must_use]
    pub fn with_root_motion_bone(mut self, bone: usize) -> Self {
        if bone < self.names.len() {
            self.root_motion_bone = Some(bone);
        }
        self
    }

    /// Number of bones in this rig.
    #[inline]
    pub fn bone_count(&self) -> usize {
        self.names.len()
    }

    /// Whether this rig has zero bones.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.names.is_empty()
    }

    /// Looks up a bone index by name in `O(1)`.
    #[inline]
    pub fn bone_index(&self, name: &str) -> Option<usize> {
        self.name_to_index.get(name).copied()
    }

    /// Returns `bone`'s debug name (`None` if out of range).
    #[inline]
    pub fn bone_name(&self, bone: usize) -> Option<&str> {
        self.names.get(bone).map(String::as_str)
    }

    /// Parent bone index of `bone` (`None` for root bones or out-of-range indices).
    #[inline]
    pub fn parent(&self, bone: usize) -> Option<usize> {
        self.parents.get(bone).copied().flatten()
    }

    /// Slice of parent bone indices (`parent < child` for every entry).
    #[inline]
    pub fn parents(&self) -> &[Option<usize>] {
        &self.parents
    }

    /// Local bind-pose [`Transform`] of `bone` ([`Transform::IDENTITY`] if out of range).
    #[inline]
    pub fn bind_transform(&self, bone: usize) -> Transform {
        self.bind_local
            .get(bone)
            .copied()
            .unwrap_or(Transform::IDENTITY)
    }

    /// All local bind-pose [`Transform`]s in topological bone order.
    #[inline]
    pub fn bind_transforms(&self) -> &[Transform] {
        &self.bind_local
    }

    /// Bind-pose model-space matrix of `bone` ([`Mat4::IDENTITY`] if out of range).
    #[inline]
    pub fn bind_model_matrix(&self, bone: usize) -> Mat4 {
        self.bind_model.get(bone).copied().unwrap_or(Mat4::IDENTITY)
    }

    /// All bind-pose model-space matrices in topological bone order.
    #[inline]
    pub fn bind_model_matrices(&self) -> &[Mat4] {
        &self.bind_model
    }

    /// Inverse-bind matrix of `bone` ([`Mat4::IDENTITY`] if out of range).
    #[inline]
    pub fn inverse_bind_matrix(&self, bone: usize) -> Mat4 {
        self.inverse_bind_matrices
            .get(bone)
            .copied()
            .unwrap_or(Mat4::IDENTITY)
    }

    /// All inverse-bind matrices in topological bone order.
    #[inline]
    pub fn inverse_bind_matrices(&self) -> &[Mat4] {
        &self.inverse_bind_matrices
    }

    /// Maps a [`Skeleton::joints`] palette index to its topological bone index in this rig.
    #[inline]
    pub fn bone_for_skeleton_joint(&self, joint_index: usize) -> Option<usize> {
        self.skeleton_joint_to_bone.get(joint_index).copied()
    }

    /// Number of [`Skeleton`] palette joints represented by this rig.
    #[inline]
    pub fn skeleton_joint_count(&self) -> usize {
        self.skeleton_joint_to_bone.len()
    }

    /// Designated root-motion bone index (defaults to `Some(0)` when non-empty).
    #[inline]
    pub fn root_motion_bone(&self) -> Option<usize> {
        self.root_motion_bone
    }

    /// Returns `true` if `ancestor` is `bone` itself or an ancestor of `bone`.
    pub fn is_ancestor(&self, ancestor: usize, bone: usize) -> bool {
        if ancestor >= self.names.len() || bone >= self.names.len() || ancestor > bone {
            return false;
        }
        let mut cur = Some(bone);
        while let Some(b) = cur {
            if b == ancestor {
                return true;
            }
            if b < ancestor {
                return false;
            }
            cur = self.parents[b];
        }
        false
    }

    /// Collects the ordered chain `[ancestor, ..., tip]` along parent links, returning `None`
    /// if `ancestor` is not an ancestor of `tip`.
    pub fn chain_between(&self, ancestor: usize, tip: usize) -> Option<Vec<usize>> {
        if ancestor >= self.names.len() || tip >= self.names.len() || ancestor > tip {
            return None;
        }
        let mut chain = Vec::new();
        let mut cur = Some(tip);
        while let Some(b) = cur {
            chain.push(b);
            if b == ancestor {
                chain.reverse();
                return Some(chain);
            }
            if b < ancestor {
                return None;
            }
            cur = self.parents[b];
        }
        None
    }
}
