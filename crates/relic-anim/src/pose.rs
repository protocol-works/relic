//! Flat, zero-steady-state-allocation [`LocalPose`], [`ModelPose`], [`BoneMask`], and
//! [`RootMotionDelta`] buffers.

use glam::{Mat4, Quat, Vec3};
use relic_core::{MAX_SKIN_JOINTS, Scene, Skeleton, Transform};

use crate::math::{
    decompose_mat4_to_transform, quat_slerp_shortest, safe_normalize_quat,
    swing_twist_decomposition,
};
use crate::rig::Rig;

/// Per-bone blend-weight mask (`0.0..=1.0`) for partial-body layers (such as upper-body aim or reload).
#[derive(Clone, Debug, PartialEq)]
pub struct BoneMask {
    weights: Vec<f32>,
}

impl BoneMask {
    /// Creates a mask of `bone_count` entries initialized to `weight` (clamped to `0.0..=1.0`).
    pub fn all(bone_count: usize, weight: f32) -> Self {
        Self {
            weights: vec![weight.clamp(0.0, 1.0); bone_count],
        }
    }

    /// Creates an all-zero mask of `bone_count` bones.
    pub fn zeros(bone_count: usize) -> Self {
        Self::all(bone_count, 0.0)
    }

    /// Creates an all-one mask of `bone_count` bones.
    pub fn ones(bone_count: usize) -> Self {
        Self::all(bone_count, 1.0)
    }

    /// Builds a mask initialized to `default_weight` everywhere except `branch_root` and all of its
    /// descendants in `rig`, which receive `branch_weight` in a single topological pass.
    pub fn from_branch(
        rig: &Rig,
        branch_root: usize,
        branch_weight: f32,
        default_weight: f32,
    ) -> Self {
        let mut mask = Self::all(rig.bone_count(), default_weight);
        mask.set_branch_weight(rig, branch_root, branch_weight);
        mask
    }

    /// Number of bone weights stored.
    #[inline]
    pub fn len(&self) -> usize {
        self.weights.len()
    }

    /// Whether the mask has zero entries.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.weights.is_empty()
    }

    /// Weight for `bone` (`0.0` if out of range).
    #[inline]
    pub fn weight(&self, bone: usize) -> f32 {
        self.weights.get(bone).copied().unwrap_or(0.0)
    }

    /// Underlying per-bone weight slice.
    #[inline]
    pub fn weights(&self) -> &[f32] {
        &self.weights
    }

    /// Sets `bone`'s blend weight (clamped to `0.0..=1.0`).
    pub fn set_weight(&mut self, bone: usize, weight: f32) {
        if let Some(slot) = self.weights.get_mut(bone) {
            *slot = weight.clamp(0.0, 1.0);
        }
    }

    /// Sets `weight` on `branch_root` and all of its descendants in `rig` in `O(bones)`.
    pub fn set_branch_weight(&mut self, rig: &Rig, branch_root: usize, weight: f32) {
        let n = rig.bone_count().min(self.weights.len());
        if branch_root >= n {
            return;
        }
        let w = weight.clamp(0.0, 1.0);
        // Temporary bitset via sign-free stack/small vec; for <= 64 bones use a u64 bitmask!
        if n <= 64 {
            let mut in_branch = 1_u64 << branch_root;
            self.weights[branch_root] = w;
            for b in (branch_root + 1)..n {
                if let Some(p) = rig.parent(b)
                    && (in_branch & (1_u64 << p)) != 0
                {
                    in_branch |= 1_u64 << b;
                    self.weights[b] = w;
                }
            }
        } else {
            self.weights[branch_root] = w;
            for b in (branch_root + 1)..n {
                if rig.is_ancestor(branch_root, b) {
                    self.weights[b] = w;
                }
            }
        }
    }
}

/// How root-motion extraction separates character world locomotion from in-place skeletal pose.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum RootMotionMode {
    /// Extracts horizontal `XZ` translation and `Y`-axis yaw, keeping vertical bounce and pitch/roll on the hips.
    #[default]
    PlanarXz,
    /// Extracts full 3D translation and full 3D rotation from the root-motion bone.
    Full3D,
}

/// Incremental character-space translation and rotation delta extracted from a root-motion bone.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RootMotionDelta {
    /// Local-frame translation delta (relative to the character's previous orientation).
    pub translation: Vec3,
    /// Local-frame rotation delta (`prev_rot.conjugate() * cur_rot`).
    pub rotation: Quat,
}

impl Default for RootMotionDelta {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl RootMotionDelta {
    /// Zero translation and identity rotation delta.
    pub const IDENTITY: Self = Self {
        translation: Vec3::ZERO,
        rotation: Quat::IDENTITY,
    };

    /// Extracts the root-motion delta from `prev_root` to `cur_root` under `mode`.
    pub fn extract_between(
        prev_root: Transform,
        cur_root: Transform,
        mode: RootMotionMode,
    ) -> Self {
        match mode {
            RootMotionMode::Full3D => {
                let prev_inv = safe_normalize_quat(prev_root.rotation).conjugate();
                let translation = prev_inv * (cur_root.position - prev_root.position);
                let rotation = safe_normalize_quat(prev_inv * cur_root.rotation);
                Self {
                    translation,
                    rotation,
                }
            }
            RootMotionMode::PlanarXz => {
                let (_, prev_yaw) = swing_twist_decomposition(prev_root.rotation, Vec3::Y);
                let (_, cur_yaw) = swing_twist_decomposition(cur_root.rotation, Vec3::Y);
                let prev_yaw_inv = prev_yaw.conjugate();
                let world_xz = Vec3::new(
                    cur_root.position.x - prev_root.position.x,
                    0.0,
                    cur_root.position.z - prev_root.position.z,
                );
                Self {
                    translation: prev_yaw_inv * world_xz,
                    rotation: safe_normalize_quat(prev_yaw_inv * cur_yaw),
                }
            }
        }
    }

    /// Composes `self` followed by `next` in character space.
    #[inline]
    #[must_use]
    pub fn then(self, next: Self) -> Self {
        Self {
            translation: self.translation + self.rotation * next.translation,
            rotation: safe_normalize_quat(self.rotation * next.rotation),
        }
    }

    /// Applies this delta to a character controller / root scene [`Transform`].
    #[inline]
    pub fn apply_to_transform(&self, character: &mut Transform) {
        character.position += character.rotation * self.translation;
        character.rotation = safe_normalize_quat(character.rotation * self.rotation);
    }
}

/// Contiguous parent-relative [`Transform`] buffer aligned 1:1 with [`Rig`] bones.
///
/// Reusing a [`LocalPose`] across frames performs `0` heap allocations.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LocalPose {
    transforms: Vec<Transform>,
}

impl LocalPose {
    /// Creates a [`LocalPose`] initialized to `rig`'s bind pose.
    pub fn from_rig(rig: &Rig) -> Self {
        Self {
            transforms: rig.bind_transforms().to_vec(),
        }
    }

    /// Creates a [`LocalPose`] of `bone_count` identity transforms.
    pub fn identity(bone_count: usize) -> Self {
        Self {
            transforms: vec![Transform::IDENTITY; bone_count],
        }
    }

    /// Wraps an explicit vector of local transforms.
    pub fn from_transforms(transforms: Vec<Transform>) -> Self {
        Self { transforms }
    }

    /// Resets all bones to `rig`'s bind pose without reallocating once sized.
    pub fn reset_to_bind(&mut self, rig: &Rig) {
        let bind = rig.bind_transforms();
        self.transforms.resize(bind.len(), Transform::IDENTITY);
        self.transforms.copy_from_slice(bind);
    }

    /// Copies `other` into `self` without reallocating once sized.
    pub fn copy_from(&mut self, other: &Self) {
        self.transforms
            .resize(other.transforms.len(), Transform::IDENTITY);
        self.transforms.copy_from_slice(&other.transforms);
    }

    /// Number of bones in this pose.
    #[inline]
    pub fn bone_count(&self) -> usize {
        self.transforms.len()
    }

    /// Whether this pose contains zero bones.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.transforms.is_empty()
    }

    /// Contiguous slice of local bone transforms.
    #[inline]
    pub fn transforms(&self) -> &[Transform] {
        &self.transforms
    }

    /// Mutable contiguous slice of local bone transforms.
    #[inline]
    pub fn transforms_mut(&mut self) -> &mut [Transform] {
        &mut self.transforms
    }

    /// Looks up `bone`'s local [`Transform`].
    #[inline]
    pub fn get(&self, bone: usize) -> Option<&Transform> {
        self.transforms.get(bone)
    }

    /// Mutably looks up `bone`'s local [`Transform`].
    #[inline]
    pub fn get_mut(&mut self, bone: usize) -> Option<&mut Transform> {
        self.transforms.get_mut(bone)
    }

    /// Sets `bone`'s local [`Transform`], returning `false` if out of range.
    #[inline]
    pub fn set(&mut self, bone: usize, transform: Transform) -> bool {
        if let Some(slot) = self.transforms.get_mut(bone) {
            *slot = transform;
            true
        } else {
            false
        }
    }

    /// Linearly blends `self` toward `other` by `alpha` (`0.0..=1.0`) in place using shortest-arc `slerp`.
    pub fn blend_lerp(&mut self, other: &Self, alpha: f32) {
        let t = alpha.clamp(0.0, 1.0);
        if t <= 0.0 {
            return;
        }
        let n = self.transforms.len().min(other.transforms.len());
        if (t - 1.0).abs() <= 1e-7 {
            self.transforms[..n].copy_from_slice(&other.transforms[..n]);
            return;
        }
        for i in 0..n {
            self.transforms[i] = lerp_transform(self.transforms[i], other.transforms[i], t);
        }
    }

    /// Blends `self` toward `other` weighted per bone by `mask.weight(i) * alpha`.
    pub fn blend_masked(&mut self, other: &Self, mask: &BoneMask, alpha: f32) {
        let base_t = alpha.clamp(0.0, 1.0);
        if base_t <= 0.0 {
            return;
        }
        let n = self.transforms.len().min(other.transforms.len());
        for i in 0..n {
            let w = (base_t * mask.weight(i)).clamp(0.0, 1.0);
            if w > 0.0 {
                self.transforms[i] = lerp_transform(self.transforms[i], other.transforms[i], w);
            }
        }
    }

    /// Applies an additive pose difference `(additive - reference)` onto `self` scaled by `weight`.
    ///
    /// When `self == reference` and `weight == 1.0`, `self` becomes equal to `additive`.
    pub fn blend_additive(&mut self, additive: &Self, reference: &Self, weight: f32) {
        if !weight.is_finite() || weight.abs() <= 1e-7 {
            return;
        }
        let n = self
            .transforms
            .len()
            .min(additive.transforms.len())
            .min(reference.transforms.len());
        for i in 0..n {
            apply_additive_bone(
                &mut self.transforms[i],
                additive.transforms[i],
                reference.transforms[i],
                weight,
            );
        }
    }

    /// Applies a masked additive pose difference `(additive - reference)` onto `self` scaled per bone
    /// by `weight * mask.weight(i)`.
    pub fn blend_additive_masked(
        &mut self,
        additive: &Self,
        reference: &Self,
        mask: &BoneMask,
        weight: f32,
    ) {
        if !weight.is_finite() || weight.abs() <= 1e-7 {
            return;
        }
        let n = self
            .transforms
            .len()
            .min(additive.transforms.len())
            .min(reference.transforms.len());
        for i in 0..n {
            let w = weight * mask.weight(i);
            if w.abs() > 1e-7 {
                apply_additive_bone(
                    &mut self.transforms[i],
                    additive.transforms[i],
                    reference.transforms[i],
                    w,
                );
            }
        }
    }

    /// Locks the designated root-motion bone in `rig` back to its bind-pose planar `XZ` / yaw (or
    /// full 3D bind transform) so extracted root motion is not applied twice.
    pub fn lock_root_motion_bone(&mut self, rig: &Rig, mode: RootMotionMode) {
        let Some(root_idx) = rig.root_motion_bone() else {
            return;
        };
        let bind = rig.bind_transform(root_idx);
        let Some(cur) = self.transforms.get_mut(root_idx) else {
            return;
        };
        match mode {
            RootMotionMode::Full3D => {
                cur.position = bind.position;
                cur.rotation = bind.rotation;
            }
            RootMotionMode::PlanarXz => {
                cur.position.x = bind.position.x;
                cur.position.z = bind.position.z;
                let (cur_swing, _) = swing_twist_decomposition(cur.rotation, Vec3::Y);
                let (_, bind_yaw) = swing_twist_decomposition(bind.rotation, Vec3::Y);
                cur.rotation = safe_normalize_quat(cur_swing * bind_yaw);
            }
        }
    }
}

#[inline]
fn lerp_transform(a: Transform, b: Transform, t: f32) -> Transform {
    Transform {
        position: a.position.lerp(b.position, t),
        rotation: quat_slerp_shortest(a.rotation, b.rotation, t),
        scale: a.scale.lerp(b.scale, t),
        visible: if t < 0.5 { a.visible } else { b.visible },
    }
}

#[inline]
fn apply_additive_bone(base: &mut Transform, add: Transform, reference: Transform, weight: f32) {
    base.position += (add.position - reference.position) * weight;

    let ref_inv = safe_normalize_quat(reference.rotation).conjugate();
    let delta_rot = safe_normalize_quat(ref_inv * add.rotation);
    let weighted_rot = if (0.0..=1.0).contains(&weight) {
        quat_slerp_shortest(Quat::IDENTITY, delta_rot, weight)
    } else {
        let aa = crate::math::quat_to_scaled_angle_axis(delta_rot);
        crate::math::quat_from_scaled_angle_axis(aa * weight)
    };
    base.rotation = safe_normalize_quat(base.rotation * weighted_rot);

    let safe_ref_scale = Vec3::new(
        if reference.scale.x.abs() > 1e-6 {
            reference.scale.x
        } else {
            1.0
        },
        if reference.scale.y.abs() > 1e-6 {
            reference.scale.y
        } else {
            1.0
        },
        if reference.scale.z.abs() > 1e-6 {
            reference.scale.z
        } else {
            1.0
        },
    );
    let ratio = add.scale / safe_ref_scale;
    base.scale *= Vec3::ONE + (ratio - Vec3::ONE) * weight;
}

/// Contiguous model-space (character-root-relative) [`Transform`] and [`Mat4`] buffers aligned 1:1
/// with [`Rig`] bones.
///
/// Reusing a [`ModelPose`] across frames performs `0` steady-state heap allocations.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ModelPose {
    transforms: Vec<Transform>,
    matrices: Vec<Mat4>,
}

impl ModelPose {
    /// Allocates a [`ModelPose`] sized for `rig` and initialized to `rig`'s bind model pose.
    pub fn from_rig(rig: &Rig) -> Self {
        let mut pose = Self {
            transforms: Vec::with_capacity(rig.bone_count()),
            matrices: Vec::with_capacity(rig.bone_count()),
        };
        let local = LocalPose::from_rig(rig);
        pose.compute_from(rig, &local);
        pose
    }

    /// Creates an empty [`ModelPose`] with preallocated capacity for `bone_count` bones.
    pub fn with_capacity(bone_count: usize) -> Self {
        Self {
            transforms: Vec::with_capacity(bone_count),
            matrices: Vec::with_capacity(bone_count),
        }
    }

    /// Copies `other` into `self` without reallocating once sized (`0` steady-state allocations).
    pub fn copy_from(&mut self, other: &Self) {
        self.transforms
            .resize(other.transforms.len(), Transform::IDENTITY);
        self.transforms.copy_from_slice(&other.transforms);
        self.matrices.resize(other.matrices.len(), Mat4::IDENTITY);
        self.matrices.copy_from_slice(&other.matrices);
    }

    /// Number of bones stored in this model pose.
    #[inline]
    pub fn bone_count(&self) -> usize {
        self.transforms.len()
    }

    /// Whether this model pose is empty.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.transforms.is_empty()
    }

    /// Model-space [`Transform`] of `bone` ([`Transform::IDENTITY`] if out of range).
    #[inline]
    pub fn transform(&self, bone: usize) -> Transform {
        self.transforms
            .get(bone)
            .copied()
            .unwrap_or(Transform::IDENTITY)
    }

    /// Model-space [`Transform`] slice.
    #[inline]
    pub fn transforms(&self) -> &[Transform] {
        &self.transforms
    }

    /// Mutable model-space [`Transform`] slice (call [`Self::sync_matrices`] after direct edits).
    #[inline]
    pub fn transforms_mut(&mut self) -> &mut [Transform] {
        &mut self.transforms
    }

    /// Model-space [`Mat4`] of `bone` ([`Mat4::IDENTITY`] if out of range).
    #[inline]
    pub fn matrix(&self, bone: usize) -> Mat4 {
        self.matrices.get(bone).copied().unwrap_or(Mat4::IDENTITY)
    }

    /// Model-space [`Mat4`] slice.
    #[inline]
    pub fn matrices(&self) -> &[Mat4] {
        &self.matrices
    }

    /// Evaluates forward kinematics from `local` across `rig` in one topological sweep (`0` allocations).
    pub fn compute_from(&mut self, rig: &Rig, local: &LocalPose) {
        self.compute_range_from(rig, local, 0);
    }

    /// Re-evaluates forward kinematics starting from `start_bone` (`0` allocations), useful after
    /// IK modifies a limb's local rotations.
    pub fn compute_range_from(&mut self, rig: &Rig, local: &LocalPose, start_bone: usize) {
        let n = rig.bone_count();
        if self.transforms.len() != n {
            self.transforms.resize(n, Transform::IDENTITY);
            self.matrices.resize(n, Mat4::IDENTITY);
        }
        let local_tfs = local.transforms();
        for i in start_bone.min(n)..n {
            self.update_single_bone(rig, local_tfs, i);
        }
    }

    /// Re-evaluates forward kinematics strictly for `subtree_root` and its descendants (`0` allocations).
    ///
    /// Uses a single `u64` bitmask for rigs up to `64` bones so IK and spring-bone solvers skip
    /// sibling limbs completely instead of re-multiplying unrelated branches.
    pub fn compute_subtree_from(&mut self, rig: &Rig, local: &LocalPose, subtree_root: usize) {
        let n = rig.bone_count();
        if subtree_root >= n {
            return;
        }
        if self.transforms.len() != n {
            self.compute_range_from(rig, local, 0);
            return;
        }
        let local_tfs = local.transforms();
        self.update_single_bone(rig, local_tfs, subtree_root);
        if n <= 64 {
            let mut dirty = 1_u64 << subtree_root;
            for i in (subtree_root + 1)..n {
                if let Some(p) = rig.parent(i)
                    && (dirty & (1_u64 << p)) != 0
                {
                    dirty |= 1_u64 << i;
                    self.update_single_bone(rig, local_tfs, i);
                }
            }
        } else {
            for i in (subtree_root + 1)..n {
                if rig.is_ancestor(subtree_root, i) {
                    self.update_single_bone(rig, local_tfs, i);
                }
            }
        }
    }

    #[inline]
    fn update_single_bone(&mut self, rig: &Rig, local_tfs: &[Transform], i: usize) {
        let l = local_tfs
            .get(i)
            .copied()
            .unwrap_or_else(|| rig.bind_transform(i));
        let l_mat = l.local_matrix();
        match rig.parent(i) {
            None => {
                self.transforms[i] = Transform {
                    rotation: safe_normalize_quat(l.rotation),
                    ..l
                };
                self.matrices[i] = l_mat;
            }
            Some(p) => {
                let p_mat = self.matrices[p];
                let m = p_mat * l_mat;
                self.matrices[i] = m;
                let p_tf = self.transforms[p];
                if is_uniform_positive_scale(p_tf.scale) {
                    self.transforms[i] = Transform {
                        position: p_tf.position + p_tf.rotation * (p_tf.scale * l.position),
                        rotation: safe_normalize_quat(p_tf.rotation * l.rotation),
                        scale: p_tf.scale * l.scale,
                        visible: p_tf.visible && l.visible,
                    };
                } else {
                    let mut decomposed = decompose_mat4_to_transform(m);
                    decomposed.visible = p_tf.visible && l.visible;
                    self.transforms[i] = decomposed;
                }
            }
        }
    }

    /// Synchronizes [`Self::matrices`] after direct edits to [`Self::transforms`].
    pub fn sync_matrices(&mut self) {
        let n = self.transforms.len();
        self.matrices.resize(n, Mat4::IDENTITY);
        for (m, tf) in self.matrices.iter_mut().zip(self.transforms.iter()) {
            *m = tf.local_matrix();
        }
    }

    /// Converts this model-space pose back into parent-relative `out` [`LocalPose`] (`0` allocations).
    pub fn to_local_pose(&self, rig: &Rig, out: &mut LocalPose) {
        let n = rig.bone_count();
        let out_tfs = &mut out.transforms;
        out_tfs.resize(n, Transform::IDENTITY);
        for (i, slot) in out_tfs.iter_mut().enumerate() {
            let cur_tf = self.transform(i);
            match rig.parent(i) {
                None => *slot = cur_tf,
                Some(p) => {
                    let p_tf = self.transform(p);
                    *slot = relative_transform(p_tf, self.matrix(p), cur_tf, self.matrix(i));
                }
            }
        }
    }

    /// Writes final `model_matrix * inverse_bind_matrix` skinning matrices into `out` in
    /// [`Skeleton::joints`] palette order, returning the number of matrices written (`0` allocations).
    pub fn write_joint_matrices(&self, rig: &Rig, out: &mut [Mat4]) -> usize {
        let count = rig.skeleton_joint_count().min(out.len());
        for (j, slot) in out.iter_mut().enumerate().take(count) {
            let bone = rig.bone_for_skeleton_joint(j).unwrap_or(j);
            let model = self.matrix(bone);
            let ibm = rig.inverse_bind_matrix(bone);
            *slot = model * ibm;
        }
        count
    }

    /// Writes final rigid skinning dual quaternions (`DualQuat::from_mat4(model * ibm)`) into `out`
    /// in [`Skeleton::joints`] palette order, returning the number of dual quaternions written
    /// (`0` allocations).
    pub fn write_joint_dual_quats(&self, rig: &Rig, out: &mut [relic_core::DualQuat]) -> usize {
        let count = rig.skeleton_joint_count().min(out.len());
        for (j, slot) in out.iter_mut().enumerate().take(count) {
            let bone = rig.bone_for_skeleton_joint(j).unwrap_or(j);
            let model = self.matrix(bone);
            let ibm = rig.inverse_bind_matrix(bone);
            *slot = relic_core::DualQuat::from_mat4(model * ibm);
        }
        count
    }

    /// Writes this model pose into `skeleton`'s [`Scene`] graph nodes so [`Scene`], [`Skeleton`],
    /// and GPU/CPU [`relic_core::SkinnedMesh`] rendering reflect the animated pose (`0` allocations).
    pub fn apply_to_scene(&self, rig: &Rig, skeleton: &Skeleton, scene: &mut Scene) {
        let joint_count = skeleton.joint_count().min(MAX_SKIN_JOINTS);
        if joint_count == 0 {
            return;
        }

        // Stack lookup of each skeleton joint's immediate parent joint index in `skeleton.joints`
        // so both hierarchical rigs and flat `Rig::from_skeleton` rigs apply accurately.
        let mut parent_joint = [None::<usize>; MAX_SKIN_JOINTS];
        {
            let graph = scene.graph();
            for (j, slot) in parent_joint.iter_mut().enumerate().take(joint_count) {
                let nid = skeleton.joints[j];
                let mut cur = graph.node(nid).and_then(|sn| sn.parent);
                while let Some(anc) = cur {
                    if let Some(pj) = skeleton.joints[..joint_count]
                        .iter()
                        .position(|&cand| cand == anc)
                        && pj != j
                    {
                        *slot = Some(pj);
                        break;
                    }
                    cur = graph.node(anc).and_then(|sn| sn.parent);
                }
            }
        }

        let graph = scene.graph_mut();
        for (j, &parent_j) in parent_joint.iter().enumerate().take(joint_count) {
            let nid = skeleton.joints[j];
            let Some(bone) = rig.bone_for_skeleton_joint(j) else {
                continue;
            };
            let local_tf = match parent_j.and_then(|pj| rig.bone_for_skeleton_joint(pj)) {
                Some(parent_bone) => relative_transform(
                    self.transform(parent_bone),
                    self.matrix(parent_bone),
                    self.transform(bone),
                    self.matrix(bone),
                ),
                None => self.transform(bone),
            };
            if let Some(dst) = graph.transform_mut(nid) {
                *dst = local_tf;
            }
        }
    }
}

#[inline]
fn is_uniform_positive_scale(s: Vec3) -> bool {
    s.x > 1e-5 && (s.x - s.y).abs() <= 1e-4 && (s.x - s.z).abs() <= 1e-4 && s.is_finite()
}

#[inline]
pub(crate) fn relative_transform(
    parent_tf: Transform,
    parent_mat: Mat4,
    child_tf: Transform,
    child_mat: Mat4,
) -> Transform {
    if is_uniform_positive_scale(parent_tf.scale) {
        let inv_s = 1.0 / parent_tf.scale.x;
        let inv_r = safe_normalize_quat(parent_tf.rotation).conjugate();
        Transform {
            position: (inv_r * (child_tf.position - parent_tf.position)) * inv_s,
            rotation: safe_normalize_quat(inv_r * child_tf.rotation),
            scale: child_tf.scale * inv_s,
            visible: child_tf.visible,
        }
    } else if parent_mat.determinant().abs() > 1e-12 {
        let mut tf = decompose_mat4_to_transform(parent_mat.inverse() * child_mat);
        tf.visible = child_tf.visible;
        tf
    } else {
        child_tf
    }
}
