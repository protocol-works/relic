//! Morph targets ([`MorphTarget`]), skeletal hierarchies ([`Skeleton`]), and linear-blend or
//! dual-quaternion skinned meshes ([`SkinnedMesh`], [`SkinnedMeshEntry`], [`DualQuat`],
//! [`SkinningMode`]).

mod dqs;

pub use dqs::{DualQuat, SkinningMode};

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use glam::{Mat3, Mat4, Quat, Vec2, Vec3};

use crate::camera::Ray;
use crate::cull::transform_aabb;
use crate::geometry::{MeshData, Vertex};
use crate::lightmap::Lightmap;
use crate::material::StandardMaterial;
use crate::raycast::{Aabb, raycast_aabb, raycast_triangle};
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

/// A morph generation no mesh of any scene has had before, so a renderer that draws several
/// scenes tells their morphed meshes apart even where they share a [`NodeId`].
pub(crate) fn next_morph_generation() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

/// The morph generation of a mesh being attached with `targets`: `0` without any.
pub(crate) fn first_morph_generation(targets: &[MorphTarget]) -> u64 {
    if targets.is_empty() {
        0
    } else {
        next_morph_generation()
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

/// Computes the component-wise maximum `|delta|` across all vertices for each [`MorphTarget`].
///
/// Used to conservatively pad local or per-joint bounding boxes in `O(targets)` without running
/// full per-vertex morph evaluation.
pub(crate) fn compute_morph_max_deltas(targets: &[MorphTarget]) -> Arc<[Vec3]> {
    if targets.is_empty() {
        return Arc::from([]);
    }
    let deltas: Vec<Vec3> = targets
        .iter()
        .map(|target| {
            let mut max_abs = Vec3::ZERO;
            for &d in &target.position_deltas {
                let v = Vec3::new(
                    if d[0].is_finite() { d[0].abs() } else { 0.0 },
                    if d[1].is_finite() { d[1].abs() } else { 0.0 },
                    if d[2].is_finite() { d[2].abs() } else { 0.0 },
                );
                max_abs = max_abs.max(v);
            }
            max_abs
        })
        .collect();
    Arc::from(deltas)
}

/// Computes the conservative bind-space half-extent padding induced by `weights` over
/// `morph_max_deltas` in `O(targets)` with zero allocations.
#[inline]
pub(crate) fn morph_padding(morph_max_deltas: &[Vec3], weights: &[f32]) -> Vec3 {
    let mut pad = Vec3::ZERO;
    for (&max_delta, &w) in morph_max_deltas.iter().zip(weights.iter()) {
        if w.is_finite() && w.abs() > 1e-6 {
            pad += max_delta * w.abs();
        }
    }
    pad
}

#[inline]
fn abs_mat3_mul_vec3(m: Mat4, v: Vec3) -> Vec3 {
    m.x_axis.truncate().abs() * v.x
        + m.y_axis.truncate().abs() * v.y
        + m.z_axis.truncate().abs() * v.z
}

#[inline]
fn expand_aabb(acc: &mut Option<Aabb>, p: Vec3) {
    *acc = Some(match *acc {
        None => Aabb::new(p, p),
        Some(aabb) => Aabb::new(aabb.min.min(p), aabb.max.max(p)),
    });
}

/// Precomputes per-joint local bind-pose [`Aabb`]s by transforming every vertex into the local
/// space of each influencing joint via [`Skeleton::inverse_bind_matrices`].
///
/// Because linear-blend skinning outputs a convex combination of per-joint transformed vertices
/// (`sum_k w_k * W_{j_k} * (IBM_{j_k} * p)`), the union of the `O(bones)` world-transformed joint
/// AABBs conservatively bounds the deformed mesh in `O(bones)` with zero heap allocations.
pub(crate) fn compute_joint_local_aabbs(
    base_mesh: &MeshData,
    joints: &[[u16; 4]],
    weights: &[[f32; 4]],
    skeleton: &Skeleton,
) -> Arc<[Option<Aabb>]> {
    let joint_count = skeleton.joint_count();
    if joint_count == 0 || base_mesh.vertices.is_empty() {
        return Arc::from([]);
    }
    let mut bounds: Vec<Option<Aabb>> = vec![None; joint_count];
    for (i, v) in base_mesh.vertices.iter().enumerate() {
        let p = Vec3::from(v.pos);
        let vj = joints.get(i).copied().unwrap_or([0; 4]);
        let vw = weights.get(i).copied().unwrap_or([1.0, 0.0, 0.0, 0.0]);
        let mut any = false;
        for k in 0..4 {
            let w = vw[k];
            if !w.is_finite() || w.abs() <= 1e-8 {
                continue;
            }
            any = true;
            let j_idx = (vj[k] as usize).min(MAX_SKIN_JOINTS - 1);
            if j_idx < joint_count {
                let ibm = skeleton
                    .inverse_bind_matrices
                    .get(j_idx)
                    .copied()
                    .unwrap_or(Mat4::IDENTITY);
                expand_aabb(&mut bounds[j_idx], ibm.transform_point3(p));
            }
        }
        if !any {
            let ibm = skeleton
                .inverse_bind_matrices
                .first()
                .copied()
                .unwrap_or(Mat4::IDENTITY);
            expand_aabb(&mut bounds[0], ibm.transform_point3(p));
        }
    }
    Arc::from(bounds)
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
        let mut stack = [Mat4::IDENTITY; MAX_SKIN_JOINTS];
        let count = self.compute_joint_matrices_stack(world_matrices, &mut stack);
        stack[..count].to_vec()
    }

    /// Zero-allocation stack computation of up to [`MAX_SKIN_JOINTS`] final skinning matrices.
    #[inline]
    pub(crate) fn compute_joint_matrices_stack(
        &self,
        world_matrices: &[Mat4],
        out: &mut [Mat4; MAX_SKIN_JOINTS],
    ) -> usize {
        let count = self.joint_count();
        for (i, slot) in out.iter_mut().enumerate().take(count) {
            let joint_world = world_matrices
                .get(self.joints[i].index())
                .copied()
                .unwrap_or(Mat4::IDENTITY);
            let ibm = self
                .inverse_bind_matrices
                .get(i)
                .copied()
                .unwrap_or(Mat4::IDENTITY);
            *slot = joint_world * ibm;
        }
        count
    }
}

/// Transforms a local normal `base_nrm` by the signed cofactor matrix of `skin_mat`'s upper `3×3`
/// (`det.signum() * adj(M)^T * base_nrm`), avoiding `Mat3::determinant()` + `Mat3::inverse()`
/// redundant cross products and scalar divisions before unit normalization.
#[inline]
fn transform_skin_cols_normal(c0: Vec3, c1: Vec3, c2: Vec3, base_nrm: Vec3) -> Vec3 {
    let n0 = c1.cross(c2);
    let det = c0.dot(n0);
    let raw = if det.abs() > 1e-12 {
        let n1 = c2.cross(c0);
        let n2 = c0.cross(c1);
        let adj = n0 * base_nrm.x + n1 * base_nrm.y + n2 * base_nrm.z;
        if det < 0.0 { -adj } else { adj }
    } else {
        c0 * base_nrm.x + c1 * base_nrm.y + c2 * base_nrm.z
    };
    raw.normalize_or(Vec3::Y)
}

#[inline]
fn normal_matrix_for_skin_mat(skin_mat: Mat4) -> Mat3 {
    let c0 = skin_mat.x_axis.truncate();
    let c1 = skin_mat.y_axis.truncate();
    let c2 = skin_mat.z_axis.truncate();
    let n0 = c1.cross(c2);
    let det = c0.dot(n0);
    if det.abs() > 1e-12 {
        let n1 = c2.cross(c0);
        let n2 = c0.cross(c1);
        if det < 0.0 {
            Mat3::from_cols(-n0, -n1, -n2)
        } else {
            Mat3::from_cols(n0, n1, n2)
        }
    } else {
        Mat3::from_cols(c0, c1, c2)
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
    /// Skeletal vertex-blend mode (default [`SkinningMode::LinearBlend`]).
    pub skinning_mode: SkinningMode,
    /// Whether this skinned mesh casts shadows into the shadow atlas (default `true`).
    pub cast_shadow: bool,
    /// Whether this skinned mesh receives shadows from shadow-casting lights (default `true`).
    pub receive_shadow: bool,
    /// Whether [`crate::Scene::pick`] tests this skinned mesh (default `true`).
    pub pickable: bool,
    /// Whether camera frustum culling may skip this skinned mesh when offscreen (default `true`).
    pub frustum_culled: bool,
    /// Whether planar [`crate::Reflector`] and [`crate::Water`] mirror passes draw this skinned
    /// mesh (default `true`).
    pub reflect_in_mirrors: bool,
    /// Baked light this skinned mesh receives (see [`Lightmap`]), read through
    /// [`MeshData::lightmap_uvs`] of [`Self::base_mesh`].
    pub lightmap: Option<Lightmap>,
    pub(crate) base_local_aabb: Option<Aabb>,
    pub(crate) joint_local_aabbs: Arc<[Option<Aabb>]>,
    pub(crate) morph_max_deltas: Arc<[Vec3]>,
}

impl SkinnedMesh {
    /// Creates a skinned mesh, normalizing each vertex's 4 weights to sum to `1.0`
    /// (or `[1.0, 0.0, 0.0, 0.0]` when the weight sum is `<= 1e-6`), and precomputing per-joint
    /// local bind-pose [`Aabb`]s so [`SkinnedMeshEntry::world_aabb`] runs in `O(bones)` with zero
    /// heap allocations.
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
        let base_local_aabb = base_mesh.local_aabb();
        let joint_local_aabbs = compute_joint_local_aabbs(&base_mesh, &joints, &weights, &skeleton);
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
            skinning_mode: SkinningMode::LinearBlend,
            cast_shadow: true,
            receive_shadow: true,
            pickable: true,
            frustum_culled: true,
            reflect_in_mirrors: true,
            lightmap: None,
            base_local_aabb,
            joint_local_aabbs,
            morph_max_deltas: Arc::from([]),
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
        self.morph_max_deltas = compute_morph_max_deltas(&targets);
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

    /// Controls whether planar [`crate::Reflector`] and [`crate::Water`] mirror passes draw this
    /// skinned mesh (default `true`).
    #[must_use]
    pub fn with_reflect_in_mirrors(mut self, reflect_in_mirrors: bool) -> Self {
        self.reflect_in_mirrors = reflect_in_mirrors;
        self
    }

    /// Lights this skinned mesh with the baked `lightmap`. The bake follows the surface as it
    /// deforms, so it suits light that stays valid in every pose.
    #[must_use]
    pub fn with_lightmap(mut self, lightmap: Lightmap) -> Self {
        self.lightmap = Some(lightmap);
        self
    }

    /// Current skeletal vertex-blend mode ([`SkinningMode::LinearBlend`] or
    /// [`SkinningMode::DualQuaternion`]).
    #[inline]
    pub fn skinning_mode(&self) -> SkinningMode {
        self.skinning_mode
    }

    /// Selects the skeletal vertex-blend mode ([`SkinningMode::LinearBlend`] or
    /// [`SkinningMode::DualQuaternion`]).
    #[inline]
    #[must_use]
    pub fn with_skinning_mode(mut self, mode: SkinningMode) -> Self {
        self.skinning_mode = mode;
        self
    }

    /// Updates the skeletal vertex-blend mode in place.
    #[inline]
    pub fn set_skinning_mode(&mut self, mode: SkinningMode) {
        self.skinning_mode = mode;
    }

    /// Evaluates morph targets and 4-bone skeletal skinning on the CPU into `out` world-space
    /// vertices according to [`Self::skinning_mode`] (with antipodal hemisphere alignment under
    /// [`SkinningMode::DualQuaternion`]).
    pub fn deform_vertices(&self, world_matrices: &[Mat4], out: &mut Vec<Vertex>) {
        let has_morphs = !self.morph_targets.is_empty()
            && self
                .morph_targets
                .iter()
                .zip(self.morph_weights.iter())
                .any(|(_, &w)| w.is_finite() && w.abs() > 1e-6);
        let fallback_world = self.transform.local_matrix();
        match self.skinning_mode {
            SkinningMode::LinearBlend => evaluate_lbs_vertices_raw(
                &self.base_mesh,
                &self.joints,
                &self.weights,
                &self.morph_targets,
                &self.morph_weights,
                has_morphs,
                &self.skeleton,
                fallback_world,
                world_matrices,
                out,
            ),
            SkinningMode::DualQuaternion => dqs::evaluate_dqs_vertices_raw(
                &self.base_mesh,
                &self.joints,
                &self.weights,
                &self.morph_targets,
                &self.morph_weights,
                has_morphs,
                &self.skeleton,
                fallback_world,
                world_matrices,
                out,
            ),
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "borrows mesh, skin, morph slices, skeleton, and fallback transform directly with zero clones"
)]
fn evaluate_lbs_vertices_raw(
    base_mesh: &MeshData,
    joints: &[[u16; 4]],
    weights: &[[f32; 4]],
    morph_targets: &[MorphTarget],
    morph_weights: &[f32],
    has_active_morphs: bool,
    skeleton: &Skeleton,
    fallback_world: Mat4,
    world_matrices: &[Mat4],
    out: &mut Vec<Vertex>,
) {
    if base_mesh.vertices.is_empty() {
        out.clear();
        return;
    }

    let mut joint_stack = [Mat4::IDENTITY; MAX_SKIN_JOINTS];
    let joint_count = skeleton.compute_joint_matrices_stack(world_matrices, &mut joint_stack);
    let joint_matrices = &joint_stack[..joint_count];
    let fallback_world = if joint_count == 0 {
        fallback_world
    } else {
        Mat4::IDENTITY
    };
    let fallback_nrm = normal_matrix_for_skin_mat(fallback_world);
    let mut joint_nrms = [Mat3::IDENTITY; MAX_SKIN_JOINTS];
    for (slot, &jm) in joint_nrms.iter_mut().zip(joint_matrices.iter()) {
        *slot = normal_matrix_for_skin_mat(jm);
    }

    let deform_one = |i: usize, base_pos: Vec3, base_nrm: Vec3, uv: [f32; 2]| -> Vertex {
        let vj = joints.get(i).copied().unwrap_or([0; 4]);
        let vw = weights.get(i).copied().unwrap_or([1.0, 0.0, 0.0, 0.0]);

        // Fast single-bone rigid vertex path (common for 70-85% of character vertices).
        if vw[0].is_finite()
            && vw[0] > 1e-8
            && (!vw[1].is_finite() || vw[1].abs() <= 1e-8)
            && (!vw[2].is_finite() || vw[2].abs() <= 1e-8)
            && (!vw[3].is_finite() || vw[3].abs() <= 1e-8)
        {
            let j0 = (vj[0] as usize).min(MAX_SKIN_JOINTS - 1);
            let (m, nm) = if j0 < joint_count {
                (joint_matrices[j0] * vw[0], joint_nrms[j0])
            } else {
                (fallback_world * vw[0], fallback_nrm)
            };
            let world_pos = (m * base_pos.extend(1.0)).truncate();
            let world_nrm = (nm * base_nrm).normalize_or(Vec3::Y);
            return Vertex::new(world_pos.to_array(), world_nrm.to_array(), uv);
        }

        let mut world_pos = Vec3::ZERO;
        let mut c0 = Vec3::ZERO;
        let mut c1 = Vec3::ZERO;
        let mut c2 = Vec3::ZERO;
        let mut weight_sum = 0.0_f32;
        for k in 0..4 {
            let w = vw[k];
            if !w.is_finite() || w.abs() <= 1e-8 {
                continue;
            }
            let j_idx = (vj[k] as usize).min(MAX_SKIN_JOINTS - 1);
            let m = if j_idx < joint_count {
                joint_matrices[j_idx]
            } else {
                fallback_world
            };
            world_pos += m.transform_point3(base_pos) * w;
            c0 += m.x_axis.truncate() * w;
            c1 += m.y_axis.truncate() * w;
            c2 += m.z_axis.truncate() * w;
            weight_sum += w;
        }
        if weight_sum.abs() <= 1e-8 {
            let fallback_pos = fallback_world.transform_point3(base_pos);
            let world_nrm = (fallback_nrm * base_nrm).normalize_or(Vec3::Y);
            return Vertex::new(fallback_pos.to_array(), world_nrm.to_array(), uv);
        }

        let world_nrm = transform_skin_cols_normal(c0, c1, c2, base_nrm);
        Vertex::new(world_pos.to_array(), world_nrm.to_array(), uv)
    };

    if has_active_morphs {
        evaluate_morph_vertices(&base_mesh.vertices, morph_targets, morph_weights, out);
        for (i, v) in out.iter_mut().enumerate() {
            *v = deform_one(i, Vec3::from(v.pos), Vec3::from(v.normal), v.uv);
        }
    } else {
        out.clear();
        out.reserve(base_mesh.vertices.len());
        for (i, v) in base_mesh.vertices.iter().enumerate() {
            out.push(deform_one(i, Vec3::from(v.pos), Vec3::from(v.normal), v.uv));
        }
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
    /// Number renewed whenever [`Self::morph_weights`] change via
    /// [`crate::Scene::set_morph_weights`]. No two skinned meshes with morph targets share one,
    /// in this scene or another, except clones of one scene until either changes. `0` for a mesh
    /// that never had any.
    pub morph_generation: u64,
    /// Bound bone hierarchy and inverse-bind matrices.
    pub skeleton: Skeleton,
    /// Surface PBR material.
    pub material: StandardMaterial,
    /// Skeletal vertex-blend mode ([`SkinningMode::LinearBlend`] or [`SkinningMode::DualQuaternion`]).
    pub skinning_mode: SkinningMode,
    /// Whether this skinned mesh casts shadows.
    pub cast_shadow: bool,
    /// Whether this skinned mesh receives shadows.
    pub receive_shadow: bool,
    /// Whether [`crate::Scene::pick`] includes this skinned mesh.
    pub pickable: bool,
    /// Whether camera frustum culling applies to this skinned mesh.
    pub frustum_culled: bool,
    /// Whether planar mirror passes draw this skinned mesh.
    pub reflect_in_mirrors: bool,
    /// Baked light this skinned mesh receives (see [`Lightmap`]).
    pub lightmap: Option<Lightmap>,
    pub(crate) base_local_aabb: Option<Aabb>,
    pub(crate) joint_local_aabbs: Arc<[Option<Aabb>]>,
    pub(crate) morph_max_deltas: Arc<[Vec3]>,
}

impl SkinnedMeshEntry {
    pub(crate) fn from_skinned(node: NodeId, mut mesh: SkinnedMesh) -> Self {
        if !mesh.morph_targets.is_empty() {
            mesh.morph_weights.resize(mesh.morph_targets.len(), 0.0);
        }
        let morph_generation = first_morph_generation(&mesh.morph_targets);
        Self {
            node,
            base_mesh: mesh.base_mesh,
            joints: mesh.joints,
            weights: mesh.weights,
            morph_targets: mesh.morph_targets,
            morph_weights: mesh.morph_weights,
            morph_generation,
            skeleton: mesh.skeleton,
            material: mesh.material,
            skinning_mode: mesh.skinning_mode,
            cast_shadow: mesh.cast_shadow,
            receive_shadow: mesh.receive_shadow,
            pickable: mesh.pickable,
            frustum_culled: mesh.frustum_culled,
            reflect_in_mirrors: mesh.reflect_in_mirrors,
            lightmap: mesh.lightmap,
            base_local_aabb: mesh.base_local_aabb,
            joint_local_aabbs: mesh.joint_local_aabbs,
            morph_max_deltas: mesh.morph_max_deltas,
        }
    }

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

    /// Current skeletal vertex-blend mode ([`SkinningMode::LinearBlend`] or
    /// [`SkinningMode::DualQuaternion`]).
    #[inline]
    pub fn skinning_mode(&self) -> SkinningMode {
        self.skinning_mode
    }

    /// Updates the skeletal vertex-blend mode in place.
    #[inline]
    pub fn set_skinning_mode(&mut self, mode: SkinningMode) {
        self.skinning_mode = mode;
    }

    /// Evaluates morph targets and 4-bone skeletal skinning on the CPU into `out` world-space
    /// vertices according to [`Self::skinning_mode`] (alias for
    /// [`Self::evaluate_deformed_world_vertices`]).
    #[inline]
    pub fn deform_vertices(&self, world_matrices: &[Mat4], out: &mut Vec<Vertex>) {
        self.evaluate_deformed_world_vertices(world_matrices, out);
    }

    /// Evaluates morph targets and 4-bone linear-blend or dual-quaternion skinning on the CPU into
    /// `out` world-space vertices using `world_matrices` from [`crate::SceneGraph::world_matrices`].
    pub fn evaluate_deformed_world_vertices(&self, world_matrices: &[Mat4], out: &mut Vec<Vertex>) {
        if self.base_mesh.vertices.is_empty() {
            out.clear();
            return;
        }
        if self.skinning_mode == SkinningMode::DualQuaternion {
            dqs::evaluate_dqs_world_vertices(self, world_matrices, out);
            return;
        }

        let fallback_world = world_matrices
            .get(self.node.index())
            .copied()
            .unwrap_or(Mat4::IDENTITY);
        evaluate_lbs_vertices_raw(
            &self.base_mesh,
            &self.joints,
            &self.weights,
            &self.morph_targets,
            &self.morph_weights,
            self.has_active_morphs(),
            &self.skeleton,
            fallback_world,
            world_matrices,
            out,
        );
    }

    /// Evaluates morph targets and 4-bone linear-blend skinning on the CPU, returning a world-space
    /// [`MeshData`] suitable for exact Möller–Trumbore raycasting and deformed [`Aabb`] queries.
    pub fn deformed_world_mesh(&self, world_matrices: &[Mat4]) -> MeshData {
        let mut vertices = Vec::with_capacity(self.base_mesh.vertices.len());
        self.evaluate_deformed_world_vertices(world_matrices, &mut vertices);
        MeshData::new(vertices, self.base_mesh.indices.clone())
    }

    /// Computes a conservative world-space [`Aabb`] of the deformed mesh in `O(bones)` with zero
    /// heap allocations by unioning the world-transformed per-joint local bind-pose AABBs (padded
    /// by active morph target displacements). Returns `None` if the base mesh has no vertices.
    pub fn world_aabb(&self, world_matrices: &[Mat4]) -> Option<Aabb> {
        if self.base_mesh.vertices.is_empty() {
            return None;
        }
        let morph_pad = morph_padding(&self.morph_max_deltas, &self.morph_weights);
        let has_morph_pad = morph_pad != Vec3::ZERO;

        if self.joint_local_aabbs.is_empty() {
            let mut local = self.base_local_aabb?;
            if has_morph_pad {
                local = Aabb::new(local.min - morph_pad, local.max + morph_pad);
            }
            let world = world_matrices
                .get(self.node.index())
                .copied()
                .unwrap_or(Mat4::IDENTITY);
            return Some(transform_aabb(local, world));
        }

        let mut acc: Option<Aabb> = None;
        for (j, maybe_local) in self.joint_local_aabbs.iter().enumerate() {
            let Some(mut local) = *maybe_local else {
                continue;
            };
            if has_morph_pad {
                let ibm = self
                    .skeleton
                    .inverse_bind_matrices
                    .get(j)
                    .copied()
                    .unwrap_or(Mat4::IDENTITY);
                let j_pad = abs_mat3_mul_vec3(ibm, morph_pad);
                local = Aabb::new(local.min - j_pad, local.max + j_pad);
            }
            let joint_world = self
                .skeleton
                .joints
                .get(j)
                .and_then(|nid| world_matrices.get(nid.index()).copied())
                .unwrap_or(Mat4::IDENTITY);
            let mut wb = transform_aabb(local, joint_world);
            if self.skinning_mode == SkinningMode::DualQuaternion {
                // Dual-quaternion blending rotates points along spherical arcs rather than linear
                // chords (e.g. a flat ribbon twisted 180° swings out of its bind plane by radius r).
                let local_r = local.min.abs().max(local.max.abs()).length();
                let origin = joint_world.w_axis.truncate();
                let r_vec = Vec3::splat(local_r);
                wb = Aabb::new(wb.min.min(origin - r_vec), wb.max.max(origin + r_vec));
            }
            acc = Some(match acc {
                None => wb,
                Some(cur) => Aabb::new(cur.min.min(wb.min), cur.max.max(wb.max)),
            });
        }
        acc
    }

    /// Evaluates morph targets and 4-bone linear-blend skinning for positions only (skipping
    /// per-vertex `Mat3::inverse().transpose()` normal transforms) into `out`.
    pub(crate) fn evaluate_deformed_world_positions(
        &self,
        joint_matrices: &[Mat4],
        fallback_world: Mat4,
        out: &mut Vec<Vec3>,
    ) {
        let base_verts = &self.base_mesh.vertices;
        out.clear();
        out.reserve(base_verts.len());
        if base_verts.is_empty() {
            return;
        }
        if self.has_active_morphs() {
            out.extend(base_verts.iter().map(|v| Vec3::from(v.pos)));
            for (target, &w) in self.morph_targets.iter().zip(self.morph_weights.iter()) {
                if !w.is_finite() || w.abs() <= 1e-6 {
                    continue;
                }
                for (pos, &delta) in out.iter_mut().zip(target.position_deltas.iter()) {
                    *pos += Vec3::from(delta) * w;
                }
            }
            for (i, pos) in out.iter_mut().enumerate() {
                *pos = self.deform_vertex_point(i, *pos, joint_matrices, fallback_world);
            }
        } else {
            for (i, v) in base_verts.iter().enumerate() {
                out.push(self.deform_vertex_point(
                    i,
                    Vec3::from(v.pos),
                    joint_matrices,
                    fallback_world,
                ));
            }
        }
    }

    #[inline]
    fn deform_vertex_point(
        &self,
        vertex_index: usize,
        pos: Vec3,
        joint_matrices: &[Mat4],
        fallback_world: Mat4,
    ) -> Vec3 {
        let vj = self.joints.get(vertex_index).copied().unwrap_or([0; 4]);
        let vw = self
            .weights
            .get(vertex_index)
            .copied()
            .unwrap_or([1.0, 0.0, 0.0, 0.0]);
        if vw[0].is_finite()
            && vw[0] > 1e-8
            && (!vw[1].is_finite() || vw[1].abs() <= 1e-8)
            && (!vw[2].is_finite() || vw[2].abs() <= 1e-8)
            && (!vw[3].is_finite() || vw[3].abs() <= 1e-8)
        {
            let j0 = (vj[0] as usize).min(MAX_SKIN_JOINTS - 1);
            let m = joint_matrices.get(j0).copied().unwrap_or(fallback_world);
            return m.transform_point3(pos) * vw[0];
        }
        let mut acc = Vec3::ZERO;
        let mut weight_sum = 0.0_f32;
        for k in 0..4 {
            let w = vw[k];
            if !w.is_finite() || w.abs() <= 1e-8 {
                continue;
            }
            let j_idx = (vj[k] as usize).min(MAX_SKIN_JOINTS - 1);
            let m = joint_matrices.get(j_idx).copied().unwrap_or(fallback_world);
            acc += m.transform_point3(pos) * w;
            weight_sum += w;
        }
        if weight_sum.abs() <= 1e-8 {
            fallback_world.transform_point3(pos)
        } else {
            acc
        }
    }

    /// Raycasts this skinned mesh in world space, first gating on the `O(bones)` zero-allocation
    /// [`Self::world_aabb`] before evaluating deformed vertex positions (skipping per-vertex
    /// `Mat3::inverse().transpose()` normal transforms entirely).
    pub(crate) fn raycast_deformed_world(
        &self,
        world_matrices: &[Mat4],
        ray: &Ray,
        double_sided: bool,
        max_dist: f32,
        compute_normal_and_uv: bool,
    ) -> Option<(f32, Vec3, Vec2, usize)> {
        let coarse = self.world_aabb(world_matrices)?;
        let aabb_hit = raycast_aabb(ray, &coarse)?;
        if aabb_hit.t >= max_dist {
            return None;
        }

        let mut positions = Vec::with_capacity(self.base_mesh.vertices.len());
        if self.skinning_mode == SkinningMode::DualQuaternion {
            dqs::evaluate_dqs_world_positions(self, world_matrices, &mut positions);
        } else {
            let mut joint_stack = [Mat4::IDENTITY; MAX_SKIN_JOINTS];
            let joint_count = self
                .skeleton
                .compute_joint_matrices_stack(world_matrices, &mut joint_stack);
            let joint_matrices = &joint_stack[..joint_count];
            let fallback_world = if joint_count == 0 {
                world_matrices
                    .get(self.node.index())
                    .copied()
                    .unwrap_or(Mat4::IDENTITY)
            } else {
                Mat4::IDENTITY
            };
            self.evaluate_deformed_world_positions(joint_matrices, fallback_world, &mut positions);
        }

        let cull_backfaces = !double_sided;
        let mut best: Option<(f32, f32, f32, usize, [usize; 3])> = None;
        for (face_index, tri) in self.base_mesh.indices.as_chunks::<3>().0.iter().enumerate() {
            let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            let (Some(&a), Some(&b), Some(&c)) =
                (positions.get(i0), positions.get(i1), positions.get(i2))
            else {
                continue;
            };
            if let Some((t, u, v)) = raycast_triangle(ray, a, b, c, cull_backfaces)
                && t < max_dist
                && best.is_none_or(|(bt, ..)| t < bt)
            {
                best = Some((t, u, v, face_index, [i0, i1, i2]));
            }
        }

        let (distance, u, v, face_index, [i0, i1, i2]) = best?;
        if !compute_normal_and_uv {
            return Some((distance, Vec3::Y, Vec2::ZERO, face_index));
        }

        let w = (1.0 - u - v).max(0.0);
        let a = positions[i0];
        let b = positions[i1];
        let c = positions[i2];
        let mut normal = (b - a).cross(c - a).normalize_or(Vec3::Y);
        if normal.dot(ray.dir) > 0.0 {
            normal = -normal;
        }
        let uv = Vec2::from(self.base_mesh.vertices[i0].uv) * w
            + Vec2::from(self.base_mesh.vertices[i1].uv) * u
            + Vec2::from(self.base_mesh.vertices[i2].uv) * v;
        Some((distance, normal, uv, face_index))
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
        let entry = SkinnedMeshEntry::from_skinned(root, skinned);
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
        for v in &deformed.vertices {
            let p = Vec3::from(v.pos);
            assert!(
                aabb.min.x <= p.x + 1e-5
                    && aabb.min.y <= p.y + 1e-5
                    && aabb.min.z <= p.z + 1e-5
                    && aabb.max.x >= p.x - 1e-5
                    && aabb.max.y >= p.y - 1e-5
                    && aabb.max.z >= p.z - 1e-5,
                "O(bones) AABB {aabb:?} must enclose deformed vertex {p}"
            );
        }
        assert!(aabb.contains(Vec3::new(0.95, 1.0, 0.0)));
        assert!(aabb.max.x >= 1.0 - 1e-5 && aabb.max.x <= 1.05);
        let _ = box_mesh(Vec3::ONE);
    }

    #[test]
    fn obones_world_aabb_encloses_morphed_and_posed_skinned_vertices() {
        let mut graph = SceneGraph::new();
        let root = graph.add_root("root", Transform::IDENTITY);
        let tip = graph.add_child(root, "tip", Transform::from_xyz(0.0, 1.0, 0.0));
        let bind_worlds = graph.world_matrices();
        let skel = Skeleton::from_bind_world_matrices(vec![root, tip], &bind_worlds);

        let mesh = box_mesh(Vec3::new(0.4, 2.0, 0.4));
        let vc = mesh.vertices.len();
        let joints: Vec<[u16; 4]> = (0..vc).map(|_| [0, 1, 0, 0]).collect();
        let weights: Vec<[f32; 4]> = mesh
            .vertices
            .iter()
            .map(|v| {
                let t = ((v.pos[1] + 1.0) * 0.5).clamp(0.0, 1.0);
                [1.0 - t, t, 0.0, 0.0]
            })
            .collect();
        let deltas: Vec<[f32; 3]> = (0..vc).map(|_| [0.3, 0.5, -0.25]).collect();
        let skinned = SkinnedMesh::new(mesh, joints, weights, skel, StandardMaterial::gold())
            .with_morph_targets(vec![MorphTarget::new("swell", deltas)], vec![0.75]);

        graph.transform_mut(tip).expect("tip").rotation = Quat::from_rotation_x(0.8);
        graph.transform_mut(root).expect("root").position = Vec3::new(2.0, -1.0, 0.5);
        let posed = graph.world_matrices();

        let entry = SkinnedMeshEntry::from_skinned(root, skinned);
        let aabb = entry.world_aabb(&posed).expect("world aabb");
        let deformed = entry.deformed_world_mesh(&posed);
        for v in &deformed.vertices {
            let p = Vec3::from(v.pos);
            assert!(
                aabb.min.x <= p.x + 1e-4
                    && aabb.min.y <= p.y + 1e-4
                    && aabb.min.z <= p.z + 1e-4
                    && aabb.max.x >= p.x - 1e-4
                    && aabb.max.y >= p.y - 1e-4
                    && aabb.max.z >= p.z - 1e-4,
                "O(bones)+morph AABB {aabb:?} missed vertex {p}"
            );
        }
    }
}
