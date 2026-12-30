//! Pre-baked 12-bin SAH [`CookedBvh`] and cycle-validated [`BundleScene`] hierarchy sections.

use std::sync::Arc;

use glam::{Quat, Vec3};

use super::wire::{ByteReader, ByteWriter};
use super::{BundleEntryKind, BundleError};
use crate::bvh::Bvh;
use crate::geometry::MeshData;
use crate::raycast::Aabb;
use crate::scene::Transform;

const MAX_COOKED_BVH_DEPTH: u32 = 48;

/// Flat pre-order SAH node record stored in a [`CookedBvh`] section.
///
/// Matches both [`crate::Bvh`]'s internal binary hierarchy and `relic_physics::TriBvhNode` 1:1 so
/// picking and physics triangle-mesh colliders hydrate without runtime SAH binning.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CookedBvhNode {
    /// Tight local-space bounding box enclosing all triangles in this subtree.
    pub aabb: Aabb,
    /// Internal node (`tri_count == 0`): right-child index in [`CookedBvh::nodes`] (left child is
    /// `node_idx + 1`). Leaf node (`tri_count > 0`): starting index in [`CookedBvh::face_order`].
    pub right_or_first: u32,
    /// Contiguous leaf triangle count (`0` for internal split nodes).
    pub tri_count: u32,
}

/// Pre-baked, structurally validated 12-bin SAH triangle-mesh bounding volume hierarchy stored in
/// a `.relicpack` bundle.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CookedBvh {
    nodes: Vec<CookedBvhNode>,
    face_order: Vec<u32>,
    leaf_count: u32,
    max_depth: u32,
}

impl CookedBvh {
    /// Extracts a [`CookedBvh`] from `mesh`'s 12-bin SAH [`Bvh`] (warming it if not yet cached).
    #[must_use]
    pub fn from_mesh(mesh: &MeshData) -> Self {
        Self::from_bvh(mesh.bvh())
    }

    /// Extracts a [`CookedBvh`] from an already-built [`Bvh`].
    #[must_use]
    pub fn from_bvh(bvh: &Bvh) -> Self {
        let (raw_nodes, tri_order) = bvh.cooked_parts();
        let stats = bvh.stats();
        let nodes = raw_nodes
            .into_iter()
            .map(|(aabb, right_or_first, tri_count)| CookedBvhNode {
                aabb,
                right_or_first,
                tri_count,
            })
            .collect();
        Self {
            nodes,
            face_order: tri_order.to_vec(),
            leaf_count: stats.leaf_count as u32,
            max_depth: stats.max_depth,
        }
    }

    /// Validates and constructs a [`CookedBvh`] from raw pre-order `nodes` and leaf `face_order`.
    pub fn try_new(nodes: Vec<CookedBvhNode>, face_order: Vec<u32>) -> Result<Self, BundleError> {
        let (leaf_count, max_depth) = validate_bvh_topology(&nodes, face_order.len())?;
        Ok(Self {
            nodes,
            face_order,
            leaf_count,
            max_depth,
        })
    }

    /// Flat pre-order SAH node array (`nodes[0]` is the root).
    #[inline]
    pub fn nodes(&self) -> &[CookedBvhNode] {
        &self.nodes
    }

    /// Leaf-ordered zero-based triangle face indices into [`MeshData::indices`].
    #[inline]
    pub fn face_order(&self) -> &[u32] {
        &self.face_order
    }

    /// Whether the hierarchy contains zero nodes.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Number of leaf nodes in the hierarchy.
    #[inline]
    pub const fn leaf_count(&self) -> u32 {
        self.leaf_count
    }

    /// Maximum root-to-leaf tree depth (`0` when empty).
    #[inline]
    pub const fn max_depth(&self) -> u32 {
        self.max_depth
    }

    /// Hydrates a [`Bvh`] (including its 4-wide SIMD QBVH collapse) against `mesh` in a single
    /// linear pass without running 12-bin SAH partitioning.
    pub fn to_bvh(&self, mesh: &MeshData) -> Result<Bvh, BundleError> {
        let raw_nodes: Vec<(Aabb, u32, u32)> = self
            .nodes
            .iter()
            .map(|n| (n.aabb, n.right_or_first, n.tri_count))
            .collect();
        Bvh::from_cooked_parts(
            &raw_nodes,
            self.face_order.clone(),
            &mesh.vertices,
            &mesh.indices,
        )
        .ok_or_else(|| BundleError::CorruptPayload {
            kind: BundleEntryKind::Bvh,
            detail: "CookedBvh face indices do not match target MeshData".into(),
        })
    }

    /// Hydrates and attaches this pre-baked hierarchy directly into `mesh`'s internal [`Bvh`]
    /// cache so `mesh.has_cached_bvh()` is immediately `true`.
    pub fn attach_to_mesh(&self, mesh: &mut MeshData) -> Result<(), BundleError> {
        let bvh = self.to_bvh(mesh)?;
        mesh.set_prebaked_bvh(Arc::new(bvh));
        Ok(())
    }
}

fn validate_bvh_topology(
    nodes: &[CookedBvhNode],
    face_order_len: usize,
) -> Result<(u32, u32), BundleError> {
    let err = |msg: &str| BundleError::CorruptPayload {
        kind: BundleEntryKind::Bvh,
        detail: msg.to_owned(),
    };
    if nodes.is_empty() {
        if face_order_len != 0 {
            return Err(err("empty BVH node list with non-empty face_order"));
        }
        return Ok((0, 0));
    }

    let mut visited = vec![false; nodes.len()];
    let mut stack = Vec::with_capacity(MAX_COOKED_BVH_DEPTH as usize + 1);
    stack.push((0_u32, 1_u32));
    let mut max_depth = 0_u32;
    let mut leaf_count = 0_u32;
    let mut next_leaf_offset = 0_usize;

    while let Some((node_idx, depth)) = stack.pop() {
        if depth > MAX_COOKED_BVH_DEPTH {
            return Err(err("BVH depth exceeds maximum 48"));
        }
        let idx = node_idx as usize;
        let Some(node) = nodes.get(idx) else {
            return Err(err("BVH child index out of bounds"));
        };
        if visited[idx] {
            return Err(err("BVH contains cycle or shared subtree"));
        }
        visited[idx] = true;
        if !node.aabb.min.is_finite()
            || !node.aabb.max.is_finite()
            || !node.aabb.min.cmple(node.aabb.max).all()
        {
            return Err(err("BVH node AABB has non-finite or inverted bounds"));
        }
        max_depth = max_depth.max(depth);

        if node.tri_count == 0 {
            let Some(left) = node_idx.checked_add(1) else {
                return Err(err("BVH left child index overflow"));
            };
            let right = node.right_or_first;
            if (left as usize) >= nodes.len() || (right as usize) >= nodes.len() || right <= left {
                return Err(err(
                    "BVH internal node child indices out of pre-order bounds",
                ));
            }
            stack.push((right, depth + 1));
            stack.push((left, depth + 1));
        } else {
            leaf_count = leaf_count.saturating_add(1);
            if node.right_or_first as usize != next_leaf_offset {
                return Err(err("BVH leaf face_order range is not contiguous"));
            }
            let Some(end) = next_leaf_offset.checked_add(node.tri_count as usize) else {
                return Err(err("BVH leaf triangle range overflow"));
            };
            if end > face_order_len {
                return Err(err("BVH leaf triangle range exceeds face_order length"));
            }
            next_leaf_offset = end;
        }
    }

    if next_leaf_offset != face_order_len {
        return Err(err("BVH leaves do not cover entire face_order array"));
    }
    if !visited.into_iter().all(|v| v) {
        return Err(err("BVH contains unreachable orphan nodes"));
    }
    Ok((leaf_count, max_depth))
}

pub(super) fn encode_bvh(bvh: &CookedBvh) -> Vec<u8> {
    let mut w = ByteWriter::with_capacity(8 + bvh.nodes.len() * 32 + bvh.face_order.len() * 4);
    w.write_u32(bvh.nodes.len() as u32);
    w.write_u32(bvh.face_order.len() as u32);
    for n in &bvh.nodes {
        w.write_f32_3(n.aabb.min.to_array());
        w.write_f32_3(n.aabb.max.to_array());
        w.write_u32(n.right_or_first);
        w.write_u32(n.tri_count);
    }
    for &face in &bvh.face_order {
        w.write_u32(face);
    }
    w.into_inner()
}

pub(super) fn decode_bvh(bytes: &[u8]) -> Result<CookedBvh, BundleError> {
    let mut r = ByteReader::new(bytes, BundleEntryKind::Bvh);
    let node_count = r.read_u32()? as usize;
    let face_count = r.read_u32()? as usize;

    r.ensure_items(node_count, 32)?;
    let mut nodes = Vec::with_capacity(node_count);
    for _ in 0..node_count {
        let min = Vec3::from(r.read_f32_3()?);
        let max = Vec3::from(r.read_f32_3()?);
        let right_or_first = r.read_u32()?;
        let tri_count = r.read_u32()?;
        nodes.push(CookedBvhNode {
            aabb: Aabb::new(min, max),
            right_or_first,
            tri_count,
        });
    }

    r.ensure_items(face_count, 4)?;
    let mut face_order = Vec::with_capacity(face_count);
    for _ in 0..face_count {
        face_order.push(r.read_u32()?);
    }
    r.finish()?;
    CookedBvh::try_new(nodes, face_order)
}

/// One mesh/material draw binding attached to a [`BundleNode`] in a [`BundleScene`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BundlePrimitive {
    /// Zero-based mesh ordinal in [`AssetBundle::meshes`](super::AssetBundle::meshes).
    pub mesh_index: u32,
    /// Optional zero-based material ordinal in [`AssetBundle::materials`](super::AssetBundle::materials).
    pub material_index: Option<u32>,
    /// Optional zero-based pre-baked [`CookedBvh`] ordinal in [`AssetBundle::bvhs`](super::AssetBundle::bvhs).
    pub bvh_index: Option<u32>,
    /// Optional zero-based pre-baked `MeshletDag` ordinal (`--features meshlets`).
    pub meshlet_dag_index: Option<u32>,
}

impl BundlePrimitive {
    /// Creates a primitive referencing `mesh_index` with no explicit material, BVH, or meshlet override.
    #[inline]
    pub const fn new(mesh_index: u32) -> Self {
        Self {
            mesh_index,
            material_index: None,
            bvh_index: None,
            meshlet_dag_index: None,
        }
    }

    /// Binds a material ordinal.
    #[inline]
    #[must_use]
    pub const fn with_material(mut self, material_index: u32) -> Self {
        self.material_index = Some(material_index);
        self
    }

    /// Binds a pre-baked [`CookedBvh`] ordinal.
    #[inline]
    #[must_use]
    pub const fn with_bvh(mut self, bvh_index: u32) -> Self {
        self.bvh_index = Some(bvh_index);
        self
    }

    /// Binds a pre-baked `MeshletDag` ordinal.
    #[inline]
    #[must_use]
    pub const fn with_meshlet_dag(mut self, dag_index: u32) -> Self {
        self.meshlet_dag_index = Some(dag_index);
        self
    }
}

/// One transform node in a cooked [`BundleScene`] hierarchy.
#[derive(Clone, Debug, PartialEq)]
pub struct BundleNode {
    /// Debug / scene-graph node name.
    pub name: String,
    /// Local TRS transform relative to parent (or world root).
    pub transform: Transform,
    /// Zero-based child node indices into [`BundleScene::nodes`].
    pub children: Vec<u32>,
    /// Attached geometry primitives drawn at this node.
    pub primitives: Vec<BundlePrimitive>,
}

impl Default for BundleNode {
    #[inline]
    fn default() -> Self {
        Self::new("", Transform::IDENTITY)
    }
}

impl BundleNode {
    /// Creates a node with `name` and local `transform`.
    pub fn new(name: impl Into<String>, transform: Transform) -> Self {
        Self {
            name: name.into(),
            transform,
            children: Vec::new(),
            primitives: Vec::new(),
        }
    }

    /// Attaches child node indices.
    #[must_use]
    pub fn with_children(mut self, children: Vec<u32>) -> Self {
        self.children = children;
        self
    }

    /// Attaches draw primitives.
    #[must_use]
    pub fn with_primitives(mut self, primitives: Vec<BundlePrimitive>) -> Self {
        self.primitives = primitives;
        self
    }
}

/// Cycle-free scene-graph hierarchy stored inside a `.relicpack` bundle.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct BundleScene {
    /// Scene identifier.
    pub name: String,
    /// Root node indices into [`Self::nodes`].
    pub roots: Vec<u32>,
    /// Flat node arena referenced by [`Self::roots`] and [`BundleNode::children`].
    pub nodes: Vec<BundleNode>,
}

impl BundleScene {
    /// Creates a scene descriptor and validates that its root/child graph is a valid cycle-free
    /// forest (every referenced index in bounds, at most one parent per node, zero cycles).
    pub fn try_new(
        name: impl Into<String>,
        roots: Vec<u32>,
        nodes: Vec<BundleNode>,
    ) -> Result<Self, BundleError> {
        let scene = Self {
            name: name.into(),
            roots,
            nodes,
        };
        scene.validate()?;
        Ok(scene)
    }

    pub(super) fn validate(&self) -> Result<(), BundleError> {
        let err = |msg: String| BundleError::CorruptPayload {
            kind: BundleEntryKind::Scene,
            detail: msg,
        };
        let n = self.nodes.len();
        // 0 = unvisited, 1 = on active DFS stack, 2 = completed.
        let mut state = vec![0_u8; n];
        let mut has_parent = vec![false; n];

        for (pi, node) in self.nodes.iter().enumerate() {
            if !node.transform.position.is_finite()
                || !node.transform.rotation.is_finite()
                || !node.transform.scale.is_finite()
            {
                return Err(err(format!("node {pi} has non-finite transform")));
            }
            for &ci in &node.children {
                let c = ci as usize;
                if c >= n {
                    return Err(err(format!(
                        "node {pi} child {ci} out of bounds ({n} nodes)"
                    )));
                }
                if has_parent[c] {
                    return Err(err(format!("node {ci} has multiple parents")));
                }
                has_parent[c] = true;
            }
        }

        let mut root_seen = vec![false; n];
        for &ri in &self.roots {
            let r = ri as usize;
            if r >= n {
                return Err(err(format!("root index {ri} out of bounds ({n} nodes)")));
            }
            if root_seen[r] {
                return Err(err(format!("duplicate root node {ri}")));
            }
            if has_parent[r] {
                return Err(err(format!("root node {ri} also appears as a child")));
            }
            root_seen[r] = true;
        }

        // Iterative 3-color DFS across all nodes to reject disconnected cycles too.
        let mut stack: Vec<(usize, bool)> = Vec::new();
        for start in 0..n {
            if state[start] != 0 {
                continue;
            }
            stack.push((start, false));
            while let Some((idx, exiting)) = stack.pop() {
                if exiting {
                    state[idx] = 2;
                    continue;
                }
                if state[idx] == 1 {
                    return Err(err(format!("cycle detected at scene node {idx}")));
                }
                if state[idx] == 2 {
                    continue;
                }
                state[idx] = 1;
                stack.push((idx, true));
                for &ci in self.nodes[idx].children.iter().rev() {
                    let c = ci as usize;
                    if state[c] == 1 {
                        return Err(err(format!("cycle detected on edge {idx} -> {c}")));
                    }
                    if state[c] == 0 {
                        stack.push((c, false));
                    }
                }
            }
        }
        Ok(())
    }
}

pub(super) fn encode_scene(scene: &BundleScene) -> Result<Vec<u8>, BundleError> {
    scene.validate()?;
    let mut w = ByteWriter::with_capacity(64 + scene.nodes.len() * 64);
    w.write_str(&scene.name)?;
    w.write_u32(scene.roots.len() as u32);
    for &r in &scene.roots {
        w.write_u32(r);
    }
    w.write_u32(scene.nodes.len() as u32);
    for node in &scene.nodes {
        w.write_str(&node.name)?;
        w.write_f32_3(node.transform.position.to_array());
        w.write_f32_4(node.transform.rotation.to_array());
        w.write_f32_3(node.transform.scale.to_array());
        w.write_bool(node.transform.visible);
        w.write_u32(node.children.len() as u32);
        for &c in &node.children {
            w.write_u32(c);
        }
        w.write_u32(node.primitives.len() as u32);
        for prim in &node.primitives {
            w.write_u32(prim.mesh_index);
            w.write_opt_u32(prim.material_index);
            w.write_opt_u32(prim.bvh_index);
            w.write_opt_u32(prim.meshlet_dag_index);
        }
    }
    Ok(w.into_inner())
}

pub(super) fn decode_scene(bytes: &[u8]) -> Result<BundleScene, BundleError> {
    let mut r = ByteReader::new(bytes, BundleEntryKind::Scene);
    let name = r.read_str()?;
    let root_count = r.read_u32()? as usize;
    r.ensure_items(root_count, 4)?;
    let mut roots = Vec::with_capacity(root_count);
    for _ in 0..root_count {
        roots.push(r.read_u32()?);
    }

    let node_count = r.read_u32()? as usize;
    // Minimum wire footprint per node: 2 (name_len) + 41 (transform+visible) + 4 (children) + 4 (prims) = 51 bytes.
    r.ensure_items(node_count, 51)?;
    let mut nodes = Vec::with_capacity(node_count);
    for _ in 0..node_count {
        let n_name = r.read_str()?;
        let pos = Vec3::from(r.read_f32_3()?);
        let rot_arr = r.read_f32_4()?;
        let rot = Quat::from_xyzw(rot_arr[0], rot_arr[1], rot_arr[2], rot_arr[3]);
        let scale = Vec3::from(r.read_f32_3()?);
        let visible = r.read_bool()?;

        let child_count = r.read_u32()? as usize;
        r.ensure_items(child_count, 4)?;
        let mut children = Vec::with_capacity(child_count);
        for _ in 0..child_count {
            children.push(r.read_u32()?);
        }

        let prim_count = r.read_u32()? as usize;
        r.ensure_items(prim_count, 16)?;
        let mut primitives = Vec::with_capacity(prim_count);
        for _ in 0..prim_count {
            let mesh_index = r.read_u32()?;
            let material_index = r.read_opt_u32()?;
            let bvh_index = r.read_opt_u32()?;
            let meshlet_dag_index = r.read_opt_u32()?;
            primitives.push(BundlePrimitive {
                mesh_index,
                material_index,
                bvh_index,
                meshlet_dag_index,
            });
        }
        nodes.push(BundleNode {
            name: n_name,
            transform: Transform {
                position: pos,
                rotation: rot,
                scale,
                visible,
            },
            children,
            primitives,
        });
    }
    r.finish()?;
    BundleScene::try_new(name, roots, nodes)
}
