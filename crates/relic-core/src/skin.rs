//! Morph targets ([`MorphTarget`]), skeletal hierarchies ([`Skeleton`]), and linear-blend
//! skinned meshes ([`SkinnedMesh`], [`SkinnedMeshEntry`]).

use std::sync::Arc;

use glam::{Mat3, Mat4, Quat, Vec3};

use crate::geometry::{MeshData, Vertex};
use crate::material::StandardMaterial;
use crate::raycast::Aabb;
use crate::scene::{NodeId, Transform};

/// Maximum number of joints supported per [`Skeleton`] (matching WebGPU uniform-buffer limits).
pub const MAX_SKIN_JOINTS: usize = 64;

/// Named per-vertex blend-shape displacement (`THREE.MorphTarget` / glTF `primitive.targets` analogue).
#[derive(Clone, Debug, PartialEq)]
pub struct MorphTarget {
    /// Debug / channel label (such as `"smile"` or `"blink"`).
    pub name: String,
    /// Per-vertex local-space position deltas aligned with the base mesh's vertex array.
    pub position_deltas: Vec<[f32; 3]>,
    /// Optional per-vertex local-space normal deltas (may be empty when only positions deform).
    pub normal_deltas: Vec<[f32; 3]>,
}

impl MorphTarget {
    /// Creates a morph target with `position_deltas` and no normal deltas.
    pub fn new(name: impl Into<String>, position_deltas: Vec<[f32; 3]>) -> Self {
        Self {
            name: name.into(),
            position_deltas,
            normal_deltas: Vec::new(),
        }
    }

    /// Attaches per-vertex normal deltas applied alongside [`Self::position_deltas`].
    #[must_use]
    pub fn with_normal_deltas(mut self, normal_deltas: Vec<[f32; 3]>) -> Self {
        self.normal_deltas = normal_deltas;
        self
    }
}

/// Evaluates weighted [`MorphTarget`] displacements over `base` vertices into `out`.
///
/// Copies `base` into `out`, accumulates `weight * delta` for every target whose finite weight
/// satisfies `|weight| > 1e-6`, and renormalizes normals whenever any active target supplies
/// non-empty [`MorphTarget::normal_deltas`].
pub fn evaluate_morph_vertices(
    base: &[Vertex],
    targets: &[MorphTarget],
    weights: &[f32],
    out: &mut Vec<Vertex>,
) {
    out.clear();
    out.extend_from_slice(base);
    if out.is_empty() || targets.is_empty() || weights.is_empty() {
        return;
    }

    let mut normals_modified = false;
    for (target, &w) in targets.iter().zip(weights.iter()) {
        if !w.is_finite() || w.abs() <= 1e-6 {
            continue;
        }
        for (v, delta) in out.iter_mut().zip(target.position_deltas.iter()) {
            v.pos[0] += w * delta[0];
            v.pos[1] += w * delta[1];
            v.pos[2] += w * delta[2];
        }
        if !target.normal_deltas.is_empty() {
            normals_modified = true;
            for (v, nd) in out.iter_mut().zip(target.normal_deltas.iter()) {
                v.normal[0] += w * nd[0];
                v.normal[1] += w * nd[1];
                v.normal[2] += w * nd[2];
            }
        }
    }

    if normals_modified {
        for v in out.iter_mut() {
            v.normal = Vec3::from(v.normal).normalize_or(Vec3::Y).to_array();
        }
    }
}

/// Normalizes four per-vertex bone weights so non-negative finite weights sum to `1.0`
/// (falling back to `[1.0, 0.0, 0.0, 0.0]` when the sum is `<= 1e-6`).
#[inline]
pub fn normalize_skin_weights(raw: [f32; 4]) -> [f32; 4] {
    let clean = [
        if raw[0].is_finite() {
            raw[0].max(0.0)
        } else {
            0.0
        },
        if raw[1].is_finite() {
            raw[1].max(0.0)
        } else {
            0.0
        },
        if raw[2].is_finite() {
            raw[2].max(0.0)
        } else {
            0.0
        },
        if raw[3].is_finite() {
            raw[3].max(0.0)
        } else {
            0.0
        },
    ];
    let sum = clean[0] + clean[1] + clean[2] + clean[3];
    if sum > 1e-6 {
        let inv = 1.0 / sum;
        [
            clean[0] * inv,
            clean[1] * inv,
            clean[2] * inv,
            clean[3] * inv,
        ]
    } else {
        [1.0, 0.0, 0.0, 0.0]
    }
}

/// Ordered list of bone [`NodeId`]s and bind-pose inverse matrices (`THREE.Skeleton` / glTF `skin`).
#[derive(Clone, Debug, PartialEq)]
pub struct Skeleton {
    /// Scene-graph bone nodes (up to [`MAX_SKIN_JOINTS`]).
    pub joints: Vec<NodeId>,
    /// Bind-pose inverse matrices aligned 1:1 with [`Self::joints`].
    pub inverse_bind_matrices: Vec<Mat4>,
}

impl Skeleton {
    /// Creates a skeleton from `joints` (clamped to [`MAX_SKIN_JOINTS`]) and `inverse_bind_matrices`,
    /// padding any missing inverse-bind entries with [`Mat4::IDENTITY`].
    pub fn new(mut joints: Vec<NodeId>, mut inverse_bind_matrices: Vec<Mat4>) -> Self {
        if joints.len() > MAX_SKIN_JOINTS {
            joints.truncate(MAX_SKIN_JOINTS);
        }
        inverse_bind_matrices.resize(joints.len(), Mat4::IDENTITY);
        Self {
            joints,
            inverse_bind_matrices,
        }
    }

    /// Builds a skeleton directly from the current bind-pose `world_matrices` (from
    /// [`crate::SceneGraph::world_matrices`]), computing `world.inverse()` for each joint.
    pub fn from_bind_world_matrices(joints: Vec<NodeId>, world_matrices: &[Mat4]) -> Self {
        let count = joints.len().min(MAX_SKIN_JOINTS);
        let mut ibms = Vec::with_capacity(count);
        for &joint in joints.iter().take(count) {
            let world = world_matrices
                .get(joint.index())
                .copied()
                .unwrap_or(Mat4::IDENTITY);
            let ibm = if world.determinant().abs() > 1e-12 {
                world.inverse()
            } else {
                Mat4::IDENTITY
            };
            ibms.push(ibm);
        }
        Self::new(joints, ibms)
    }

    /// Effective number of joints (`<= MAX_SKIN_JOINTS`).
    #[inline]
    pub fn joint_count(&self) -> usize {
        self.joints.len().min(MAX_SKIN_JOINTS)
    }

    /// Computes final `joint_world * inverse_bind_matrix` skinning matrices for each joint
    /// (clamped to [`MAX_SKIN_JOINTS`]), transforming bind-space vertices directly into world space.
    pub fn compute_joint_matrices(&self, world_matrices: &[Mat4]) -> Vec<Mat4> {
        let count = self.joint_count();
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            let joint_world = world_matrices
                .get(self.joints[i].index())
                .copied()
                .unwrap_or(Mat4::IDENTITY);
            let ibm = self
                .inverse_bind_matrices
                .get(i)
                .copied()
                .unwrap_or(Mat4::IDENTITY);
            out.push(joint_world * ibm);
        }
        out
    }
}

/// A 4-bone linear-blend skinned mesh descriptor (`THREE.SkinnedMesh` analogue) with optional
/// [`MorphTarget`] blend shapes and PBR [`StandardMaterial`].
#[derive(Clone, Debug, PartialEq)]
pub struct SkinnedMesh {
    /// Optional debug label.
    pub name: String,
    /// Bind-pose indexed triangle mesh.
    pub base_mesh: Arc<MeshData>,
    /// Per-vertex 4-joint palette indices into [`Skeleton::joints`].
    pub joints: Arc<[[u16; 4]]>,
    /// Per-vertex normalized 4-joint blend weights summing to `1.0`.
    pub weights: Arc<[[f32; 4]]>,
    /// Optional blend-shape morph targets applied in bind space prior to skinning.
    pub morph_targets: Arc<[MorphTarget]>,
    /// Current weight per [`MorphTarget`].
    pub morph_weights: Vec<f32>,
    /// Bound bone hierarchy and inverse-bind matrices.
    pub skeleton: Skeleton,
    /// Surface PBR material.
    pub material: StandardMaterial,
    /// Local transform of the skinned-mesh scene node.
    pub transform: Transform,
    /// Whether this skinned mesh casts shadows into the shadow atlas (default `true`).
    pub cast_shadow: bool,
    /// Whether this skinned mesh receives shadows from shadow-casting lights (default `true`).
    pub receive_shadow: bool,
    /// Whether [`crate::Scene::pick`] tests this skinned mesh (default `true`).
    pub pickable: bool,
    /// Whether camera frustum culling may skip this skinned mesh when offscreen (default `true`).
    pub frustum_culled: bool,
}

impl SkinnedMesh {
    /// Creates a skinned mesh, normalizing each vertex's 4 weights to sum to `1.0`
    /// (or `[1.0, 0.0, 0.0, 0.0]` when the weight sum is `<= 1e-6`).
    pub fn new(
        base_mesh: MeshData,
        joints: Vec<[u16; 4]>,
        mut weights: Vec<[f32; 4]>,
        skeleton: Skeleton,
        material: StandardMaterial,
    ) -> Self {
        for w in &mut weights {
            *w = normalize_skin_weights(*w);
        }
        Self {
            name: String::from("skinned_mesh"),
            base_mesh: Arc::new(base_mesh),
            joints: Arc::from(joints),
            weights: Arc::from(weights),
            morph_targets: Arc::from([]),
            morph_weights: Vec::new(),
            skeleton,
            material,
            transform: Transform::IDENTITY,
            cast_shadow: true,
            receive_shadow: true,
            pickable: true,
            frustum_culled: true,
        }
    }

    /// Sets the debug name.
    #[must_use]
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }

    /// Attaches morph targets and initial blend weights (padded with `0.0` or truncated to `targets.len()`).
    #[must_use]
    pub fn with_morph_targets(
        mut self,
        targets: Vec<MorphTarget>,
        mut initial_weights: Vec<f32>,
    ) -> Self {
        initial_weights.resize(targets.len(), 0.0);
        self.morph_targets = Arc::from(targets);
        self.morph_weights = initial_weights;
        self
    }

    /// Replaces the local transform.
    #[must_use]
    pub fn with_transform(mut self, transform: Transform) -> Self {
        self.transform = transform;
        self
    }

    /// Sets local position.
    #[must_use]
    pub fn with_position(mut self, position: Vec3) -> Self {
        self.transform.position = position;
        self
    }

    /// Sets local `(x, y, z)` position.
    #[must_use]
    pub fn with_xyz(mut self, x: f32, y: f32, z: f32) -> Self {
        self.transform.position = Vec3::new(x, y, z);
        self
    }

    /// Sets local rotation.
    #[must_use]
    pub fn with_rotation(mut self, rotation: Quat) -> Self {
        self.transform.rotation = rotation;
        self
    }

    /// Sets local non-uniform scale.
    #[must_use]
    pub fn with_scale(mut self, scale: Vec3) -> Self {
        self.transform.scale = scale;
        self
    }

    /// Sets local uniform scale across all three axes.
    #[must_use]
    pub fn with_uniform_scale(mut self, s: f32) -> Self {
        self.transform.scale = Vec3::splat(s);
        self
    }

    /// Controls whether this skinned mesh casts shadows into shadow maps.
    #[must_use]
    pub fn with_cast_shadow(mut self, cast_shadow: bool) -> Self {
        self.cast_shadow = cast_shadow;
        self
    }

    /// Controls whether this skinned mesh receives shadows from shadow-casting lights.
    #[must_use]
    pub fn with_receive_shadow(mut self, receive_shadow: bool) -> Self {
        self.receive_shadow = receive_shadow;
        self
    }

    /// Controls whether [`crate::Scene::pick`] tests this skinned mesh.
    #[must_use]
    pub fn with_pickable(mut self, pickable: bool) -> Self {
        self.pickable = pickable;
        self
    }

    /// Controls whether camera frustum culling may skip this skinned mesh when offscreen.
    #[must_use]
    pub fn with_frustum_culled(mut self, frustum_culled: bool) -> Self {
        self.frustum_culled = frustum_culled;
        self
    }
}

/// Stored [`SkinnedMesh`] attachment for a node in [`crate::Scene`].
#[derive(Clone, Debug, PartialEq)]
pub struct SkinnedMeshEntry {
    /// Owning scene-graph node.
    pub node: NodeId,
    /// Bind-pose indexed triangle mesh.
    pub base_mesh: Arc<MeshData>,
    /// Per-vertex 4-joint indices into [`Skeleton::joints`].
    pub joints: Arc<[[u16; 4]]>,
    /// Per-vertex normalized 4-joint weights.
    pub weights: Arc<[[f32; 4]]>,
    /// Optional bind-space morph targets.
    pub morph_targets: Arc<[MorphTarget]>,
    /// Current weight per [`MorphTarget`].
    pub morph_weights: Vec<f32>,
    /// Monotonic counter incremented whenever [`Self::morph_weights`] change via [`crate::Scene::set_morph_weights`].
    pub morph_generation: u64,
    /// Bound bone hierarchy and inverse-bind matrices.
    pub skeleton: Skeleton,
    /// Surface PBR material.
    pub material: StandardMaterial,
    /// Whether this skinned mesh casts shadows.
    pub cast_shadow: bool,
    /// Whether this skinned mesh receives shadows.
    pub receive_shadow: bool,
    /// Whether [`crate::Scene::pick`] includes this skinned mesh.
    pub pickable: bool,
    /// Whether camera frustum culling applies to this skinned mesh.
    pub frustum_culled: bool,
}

impl SkinnedMeshEntry {
    /// Whether [`Self::morph_targets`] is non-empty and at least one weight has `|w| > 1e-6`.
    #[inline]
    pub fn has_active_morphs(&self) -> bool {
        !self.morph_targets.is_empty()
            && self
                .morph_targets
                .iter()
                .zip(self.morph_weights.iter())
                .any(|(_, &w)| w.is_finite() && w.abs() > 1e-6)
    }

    /// Evaluates morph-target displacements on [`Self::base_mesh`] into `out` (in bind space,
    /// prior to skeletal joint deformation).
    pub fn evaluate_morphed_vertices(&self, out: &mut Vec<Vertex>) {
        if self.has_active_morphs() {
            evaluate_morph_vertices(
                &self.base_mesh.vertices,
                &self.morph_targets,
                &self.morph_weights,
                out,
            );
        } else {
            out.clear();
            out.extend_from_slice(&self.base_mesh.vertices);
        }
    }

    /// Evaluates morph targets and 4-bone linear-blend skinning on the CPU into `out` world-space
    /// vertices using `world_matrices` from [`crate::SceneGraph::world_matrices`].
    pub fn evaluate_deformed_world_vertices(&self, world_matrices: &[Mat4], out: &mut Vec<Vertex>) {
        self.evaluate_morphed_vertices(out);
        if out.is_empty() {
            return;
        }

        let joint_matrices = self.skeleton.compute_joint_matrices(world_matrices);
        let fallback_world = if joint_matrices.is_empty() {
            world_matrices
                .get(self.node.index())
                .copied()
                .unwrap_or(Mat4::IDENTITY)
        } else {
            Mat4::IDENTITY
        };

        for (i, v) in out.iter_mut().enumerate() {
            let vj = self.joints.get(i).copied().unwrap_or([0; 4]);
            let vw = self.weights.get(i).copied().unwrap_or([1.0, 0.0, 0.0, 0.0]);

            let mut skin_mat = Mat4::ZERO;
            let mut weight_sum = 0.0_f32;
            for k in 0..4 {
                let w = vw[k];
                if !w.is_finite() || w.abs() <= 1e-8 {
                    continue;
                }
                let j_idx = (vj[k] as usize).min(MAX_SKIN_JOINTS - 1);
                let m = joint_matrices.get(j_idx).copied().unwrap_or(fallback_world);
                skin_mat += m * w;
                weight_sum += w;
            }
            if weight_sum.abs() <= 1e-8 {
                skin_mat = fallback_world;
            }

            let base_pos = Vec3::from(v.pos);
            let base_nrm = Vec3::from(v.normal);
            let world_pos = (skin_mat * base_pos.extend(1.0)).truncate();
            let upper = Mat3::from_mat4(skin_mat);
            let world_nrm = if upper.determinant().abs() > 1e-12 {
                (upper.inverse().transpose() * base_nrm).normalize_or(Vec3::Y)
            } else {
                (upper * base_nrm).normalize_or(Vec3::Y)
            };
            v.pos = world_pos.to_array();
            v.normal = world_nrm.to_array();
        }
    }

    /// Evaluates morph targets and 4-bone linear-blend skinning on the CPU, returning a world-space
    /// [`MeshData`] suitable for exact Möller–Trumbore raycasting and deformed [`Aabb`] queries.
    pub fn deformed_world_mesh(&self, world_matrices: &[Mat4]) -> MeshData {
        let mut vertices = Vec::with_capacity(self.base_mesh.vertices.len());
        self.evaluate_deformed_world_vertices(world_matrices, &mut vertices);
        MeshData::new(vertices, self.base_mesh.indices.clone())
    }

    /// Computes the exact world-space [`Aabb`] of the deformed vertices (`None` if empty).
    pub fn world_aabb(&self, world_matrices: &[Mat4]) -> Option<Aabb> {
        let mut vertices = Vec::with_capacity(self.base_mesh.vertices.len());
        self.evaluate_deformed_world_vertices(world_matrices, &mut vertices);
        let first = vertices.first()?;
        let mut lo = Vec3::from(first.pos);
        let mut hi = lo;
        for v in &vertices[1..] {
            let p = Vec3::from(v.pos);
            lo = lo.min(p);
            hi = hi.max(p);
        }
        Some(Aabb::new(lo, hi))
    }
}

#[cfg(test)]
mod tests {
    use std::f32::consts::FRAC_PI_2;

    use super::*;
    use crate::geometry::box_mesh;
    use crate::scene::SceneGraph;

    #[test]
    fn morph_targets_blend_positions_and_renormalize_normals() {
        let base = vec![
            Vertex::new([0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0]),
            Vertex::new([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0]),
        ];
        let target_a = MorphTarget::new("lift", vec![[0.0, 2.0, 0.0], [0.0, 4.0, 0.0]]);
        let target_b = MorphTarget::new("tilt", vec![[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
            .with_normal_deltas(vec![[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]);

        let mut out = Vec::new();
        evaluate_morph_vertices(
            &base,
            &[target_a.clone(), target_b.clone()],
            &[0.0, 0.0],
            &mut out,
        );
        assert_eq!(out, base);

        evaluate_morph_vertices(&base, &[target_a, target_b], &[0.5, 1.0], &mut out);
        assert!((Vec3::from(out[0].pos) - Vec3::new(1.0, 1.0, 0.0)).length() < 1e-6);
        assert!((Vec3::from(out[1].pos) - Vec3::new(2.0, 2.0, 0.0)).length() < 1e-6);

        let n0 = Vec3::from(out[0].normal);
        let n1 = Vec3::from(out[1].normal);
        assert!((n0.length() - 1.0).abs() < 1e-5);
        assert!((n1.length() - 1.0).abs() < 1e-5);
        assert!((n0 - Vec3::new(1.0, 1.0, 0.0).normalize()).length() < 1e-5);
        assert!((n1 - Vec3::new(0.0, 1.0, 1.0).normalize()).length() < 1e-5);
    }

    #[test]
    fn skeleton_and_skinned_mesh_normalize_weights_and_deform_vertices() {
        let mut graph = SceneGraph::new();
        let root = graph.add_root("root", Transform::from_xyz(0.0, 0.0, 0.0));
        let elbow = graph.add_child(root, "elbow", Transform::from_xyz(0.0, 1.0, 0.0));

        let bind_worlds = graph.world_matrices();
        let skel = Skeleton::from_bind_world_matrices(vec![root, elbow], &bind_worlds);
        let bind_joint_mats = skel.compute_joint_matrices(&bind_worlds);
        assert_eq!(bind_joint_mats.len(), 2);
        assert!(bind_joint_mats[0].abs_diff_eq(Mat4::IDENTITY, 1e-6));
        assert!(bind_joint_mats[1].abs_diff_eq(Mat4::IDENTITY, 1e-6));

        // Padding & MAX_SKIN_JOINTS clamping on Skeleton::new.
        let many_nodes: Vec<NodeId> = (0..80)
            .map(|i| graph.add_root(format!("b{i}"), Transform::IDENTITY))
            .collect();
        let clamped_skel = Skeleton::new(many_nodes, vec![Mat4::IDENTITY]);
        assert_eq!(clamped_skel.joints.len(), MAX_SKIN_JOINTS);
        assert_eq!(clamped_skel.inverse_bind_matrices.len(), MAX_SKIN_JOINTS);

        // Build a simple 2-vertex mesh: v0 at origin bound to root, v1 at (0, 2, 0) bound to elbow.
        let mesh = MeshData::new(
            vec![
                Vertex::new([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0]),
                Vertex::new([0.0, 2.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0]),
                Vertex::new([0.1, 2.0, 0.0], [0.0, 1.0, 0.0], [0.5, 1.0]),
            ],
            vec![0, 1, 2],
        );
        let skinned = SkinnedMesh::new(
            mesh,
            vec![[0, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0]],
            vec![
                [0.0, 0.0, 0.0, 0.0], // zero sum -> falls back to [1, 0, 0, 0]
                [4.0, 0.0, 0.0, 0.0], // normalized to [1, 0, 0, 0]
                [2.0, 2.0, 0.0, 0.0], // normalized to [0.5, 0.5, 0, 0]
            ],
            skel,
            StandardMaterial::gold(),
        );
        assert!((skinned.weights[0][0] - 1.0).abs() < 1e-6);
        assert!((skinned.weights[1][0] - 1.0).abs() < 1e-6);
        assert!((skinned.weights[2][0] - 0.5).abs() < 1e-6);
        assert!((skinned.weights[2][1] - 0.5).abs() < 1e-6);

        // Rotate elbow -90 degrees around Z: bind point (0, 2, 0) is (0, 1, 0) above elbow (0, 1, 0),
        // so after -90 deg Z rotation around elbow it lands at (1, 1, 0)!
        graph.transform_mut(elbow).expect("elbow").rotation = Quat::from_rotation_z(-FRAC_PI_2);
        let posed_worlds = graph.world_matrices();
        let entry = SkinnedMeshEntry {
            node: root,
            base_mesh: Arc::clone(&skinned.base_mesh),
            joints: Arc::clone(&skinned.joints),
            weights: Arc::clone(&skinned.weights),
            morph_targets: Arc::from([]),
            morph_weights: Vec::new(),
            morph_generation: 0,
            skeleton: skinned.skeleton,
            material: skinned.material,
            cast_shadow: true,
            receive_shadow: true,
            pickable: true,
            frustum_culled: true,
        };
        let deformed = entry.deformed_world_mesh(&posed_worlds);
        assert!(Vec3::from(deformed.vertices[0].pos).length() < 1e-5);
        assert!(
            (Vec3::from(deformed.vertices[1].pos) - Vec3::new(1.0, 1.0, 0.0)).length() < 1e-5,
            "got {:?}",
            deformed.vertices[1].pos
        );
        // Normal [0, 1, 0] rotated -90 deg around Z points along +X ([1, 0, 0]).
        assert!((Vec3::from(deformed.vertices[1].normal) - Vec3::X).length() < 1e-5);

        let aabb = entry.world_aabb(&posed_worlds).expect("aabb");
        assert!((aabb.min - Vec3::ZERO).length() < 1e-5);
        assert!((aabb.max - Vec3::new(1.0, 1.45, 0.0)).length() < 1e-5);
        assert!(aabb.contains(Vec3::new(0.95, 1.0, 0.0)));
        let _ = box_mesh(Vec3::ONE);
    }
}
