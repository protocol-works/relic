//! Dual-quaternion skinning ([`DualQuat`], [`SkinningMode`]) for volume-preserving skeletal
//! vertex deformation (Kavan et al. 2007, *Skinning with Dual Quaternions*).

use bytemuck::{Pod, Zeroable};
use glam::{Mat3, Mat4, Quat, Vec3};

use super::{MAX_SKIN_JOINTS, MorphTarget, Skeleton, SkinnedMeshEntry, evaluate_morph_vertices};
use crate::geometry::{MeshData, Vertex};
use crate::scene::SceneGraph;

/// Skeletal vertex-blend mode for [`super::SkinnedMesh`] and [`SkinnedMeshEntry`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum SkinningMode {
    /// Classic 4-bone Linear-Blend Skinning (`sum_k w_k * M_k * v`).
    #[default]
    LinearBlend,
    /// Volume-preserving 4-bone Dual-Quaternion Skinning with antipodal hemisphere alignment,
    /// eliminating "candy-wrapper" twist collapse and halving GPU bone-palette bandwidth
    /// (`32 B/bone` vs `64 B/bone`).
    DualQuaternion,
}

/// Rigid transformation encoded as a unit dual quaternion (`2 × vec4<f32>` = 32 bytes,
/// 16-byte aligned for WGSL uniform/storage buffers).
///
/// * [`Self::real`] stores the unit rotation quaternion `[x, y, z, w]`.
/// * [`Self::dual`] stores `0.5 * (tx, ty, tz, 0) ⊗ real` in `[x, y, z, w]`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct DualQuat {
    /// Real (unit rotation) quaternion `[x, y, z, w]`.
    pub real: [f32; 4],
    /// Dual (translation-encoding) quaternion `[x, y, z, w]`.
    pub dual: [f32; 4],
}

impl Default for DualQuat {
    #[inline]
    fn default() -> Self {
        Self::IDENTITY
    }
}

#[inline]
fn dot4(a: [f32; 4], b: [f32; 4]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
}

#[inline]
fn sanitize_unit_quat(rotation: Quat) -> Quat {
    if !rotation.is_finite() {
        return Quat::IDENTITY;
    }
    let len_sq = rotation.length_squared();
    if len_sq <= 1e-12 {
        Quat::IDENTITY
    } else if (len_sq - 1.0).abs() <= 1e-6 {
        rotation
    } else {
        rotation * (1.0 / len_sq.sqrt())
    }
}

impl DualQuat {
    /// Identity dual quaternion (zero rotation and zero translation).
    pub const IDENTITY: Self = Self {
        real: [0.0, 0.0, 0.0, 1.0],
        dual: [0.0, 0.0, 0.0, 0.0],
    };

    /// Encodes a rigid `rotation` followed by `translation` (`p' = rotation * p + translation`).
    #[inline]
    pub fn from_rotation_translation(rotation: Quat, translation: Vec3) -> Self {
        let q = sanitize_unit_quat(rotation);
        let t = if translation.is_finite() {
            translation
        } else {
            Vec3::ZERO
        };
        let [qx, qy, qz, qw] = q.to_array();
        let (tx, ty, tz) = (t.x, t.y, t.z);
        Self {
            real: [qx, qy, qz, qw],
            dual: [
                0.5 * (tx * qw + ty * qz - tz * qy),
                0.5 * (-tx * qz + ty * qw + tz * qx),
                0.5 * (tx * qy - ty * qx + tz * qw),
                -0.5 * (tx * qx + ty * qy + tz * qz),
            ],
        }
    }

    /// Extracts the rigid rotation and translation from an affine `4 × 4` joint matrix.
    ///
    /// Already-orthonormal right-handed joint matrices take a zero-`sqrt` fast path; scaled,
    /// reflected, or slightly sheared matrices orthonormalize cleanly without panicking on
    /// singular inputs.
    #[inline]
    pub fn from_mat4(mat: Mat4) -> Self {
        let c0 = mat.x_axis.truncate();
        let c1 = mat.y_axis.truncate();
        let c2 = mat.z_axis.truncate();
        let t = mat.w_axis.truncate();
        let translation = if t.is_finite() { t } else { Vec3::ZERO };

        if !c0.is_finite() || !c1.is_finite() || !c2.is_finite() {
            return Self::from_rotation_translation(Quat::IDENTITY, translation);
        }

        let l0 = c0.length_squared();
        let l1 = c1.length_squared();
        let l2 = c2.length_squared();

        // Fast path for rigid unit-scale right-handed bone transforms (skips 3 column sqrts).
        if (l0 - 1.0).abs() < 1e-4
            && (l1 - 1.0).abs() < 1e-4
            && (l2 - 1.0).abs() < 1e-4
            && c0.dot(c1.cross(c2)) > 0.0
        {
            let rot = Quat::from_mat3(&Mat3::from_cols(c0, c1, c2));
            return Self::from_rotation_translation(rot, translation);
        }

        if l0 <= 1e-12 || l1 <= 1e-12 || l2 <= 1e-12 {
            return Self::from_rotation_translation(Quat::IDENTITY, translation);
        }

        let mut u0 = c0 * (1.0 / l0.sqrt());
        let u1_raw = c1 * (1.0 / l1.sqrt());
        let u2_raw = c2 * (1.0 / l2.sqrt());
        if u0.dot(u1_raw.cross(u2_raw)) < 0.0 {
            u0 = -u0;
        }
        // Orthonormalize against minor non-uniform scale + shear so `Quat::from_mat3` always sees SO(3).
        let u1_proj = u1_raw - u0 * u0.dot(u1_raw);
        let u1_len_sq = u1_proj.length_squared();
        if u1_len_sq <= 1e-12 {
            return Self::from_rotation_translation(Quat::IDENTITY, translation);
        }
        let u1 = u1_proj * (1.0 / u1_len_sq.sqrt());
        let u2 = u0.cross(u1);
        let rot = Quat::from_mat3(&Mat3::from_cols(u0, u1, u2));
        Self::from_rotation_translation(rot, translation)
    }

    /// Returns the unit rotation quaternion encoded in [`Self::real`].
    #[inline]
    pub fn real_quat(self) -> Quat {
        Quat::from_array(self.real)
    }

    /// Returns the raw dual quaternion part [`Self::dual`].
    #[inline]
    pub fn dual_quat(self) -> Quat {
        Quat::from_array(self.dual)
    }

    /// Recovers the world translation `2 * vec(dual ⊗ real*)` assuming [`Self::real`] is unit-length.
    #[inline]
    pub fn translation(self) -> Vec3 {
        let v0 = Vec3::new(self.real[0], self.real[1], self.real[2]);
        let w0 = self.real[3];
        let ve = Vec3::new(self.dual[0], self.dual[1], self.dual[2]);
        let we = self.dual[3];
        2.0 * (w0 * ve - we * v0 + v0.cross(ve))
    }

    /// Converts this unit dual quaternion back into a rigid `4 × 4` homogeneous matrix.
    #[inline]
    pub fn to_mat4(self) -> Mat4 {
        Mat4::from_rotation_translation(sanitize_unit_quat(self.real_quat()), self.translation())
    }

    /// Transforms a 3D point by this normalized dual quaternion (`R * point + t`).
    #[inline]
    pub fn transform_point3(self, point: Vec3) -> Vec3 {
        let v0 = Vec3::new(self.real[0], self.real[1], self.real[2]);
        let w0 = self.real[3];
        let ve = Vec3::new(self.dual[0], self.dual[1], self.dual[2]);
        let we = self.dual[3];
        let rotated = point + 2.0 * v0.cross(v0.cross(point) + w0 * point);
        let trans = 2.0 * (w0 * ve - we * v0 + v0.cross(ve));
        rotated + trans
    }

    /// Rotates a 3D direction / vector by the unit real quaternion of `self`.
    #[inline]
    pub fn transform_vector3(self, vector: Vec3) -> Vec3 {
        let v0 = Vec3::new(self.real[0], self.real[1], self.real[2]);
        let w0 = self.real[3];
        vector + 2.0 * v0.cross(v0.cross(vector) + w0 * vector)
    }

    /// Rotates and renormalizes a surface normal (falling back to [`Vec3::Y`] if degenerate).
    #[inline]
    pub fn transform_normal(self, normal: Vec3) -> Vec3 {
        self.transform_vector3(normal).normalize_or(Vec3::Y)
    }

    /// Rotates a 4-component glTF tangent `[tx, ty, tz, handedness]`, preserving `handedness`.
    #[inline]
    pub fn transform_tangent(self, tangent: [f32; 4]) -> [f32; 4] {
        let t = self
            .transform_vector3(Vec3::new(tangent[0], tangent[1], tangent[2]))
            .normalize_or(Vec3::X);
        [t.x, t.y, t.z, tangent[3]]
    }

    /// Blends up to four dual quaternions with antipodal hemisphere alignment
    /// (`dot(q_ref, q_i) < 0 => negate`) and normalizes by `||b_real||` (matching the WGSL DQS
    /// vertex shader).
    #[inline]
    pub fn blend_4(dqs: [Self; 4], weights: [f32; 4]) -> Self {
        let w = super::normalize_skin_weights(weights);
        let q_ref = if w[0] > 1e-8 {
            dqs[0].real
        } else if w[1] > 1e-8 {
            dqs[1].real
        } else if w[2] > 1e-8 {
            dqs[2].real
        } else {
            dqs[3].real
        };

        let mut b_real = [0.0_f32; 4];
        let mut b_dual = [0.0_f32; 4];
        for k in 0..4 {
            let wk = w[k];
            if wk <= 1e-8 {
                continue;
            }
            let dq = dqs[k];
            let s = if dot4(q_ref, dq.real) < 0.0 { -wk } else { wk };
            b_real[0] += s * dq.real[0];
            b_real[1] += s * dq.real[1];
            b_real[2] += s * dq.real[2];
            b_real[3] += s * dq.real[3];
            b_dual[0] += s * dq.dual[0];
            b_dual[1] += s * dq.dual[1];
            b_dual[2] += s * dq.dual[2];
            b_dual[3] += s * dq.dual[3];
        }

        let len_sq = dot4(b_real, b_real);
        if len_sq <= 1e-12 {
            return Self::IDENTITY;
        }
        let inv_len = 1.0 / len_sq.sqrt();
        Self {
            real: [
                b_real[0] * inv_len,
                b_real[1] * inv_len,
                b_real[2] * inv_len,
                b_real[3] * inv_len,
            ],
            dual: [
                b_dual[0] * inv_len,
                b_dual[1] * inv_len,
                b_dual[2] * inv_len,
                b_dual[3] * inv_len,
            ],
        }
    }
}

impl Skeleton {
    /// Computes final `DualQuat::from_mat4(joint_world * inverse_bind_matrix)` dual quaternions
    /// for each joint in `graph` into `out` (using a zero-allocation stack fast path for up to
    /// [`MAX_SKIN_JOINTS`] = `64` joints).
    pub fn compute_joint_dual_quats(&self, graph: &SceneGraph, out: &mut Vec<DualQuat>) {
        self.compute_joint_dual_quats_from_worlds(graph.world_matrices_slice(), out);
    }

    /// Computes final joint [`DualQuat`]s from pre-evaluated `world_matrices` into `out` (using
    /// the `<= 64`-joint stack fast path and reusing `out`'s existing heap capacity).
    pub fn compute_joint_dual_quats_from_worlds(
        &self,
        world_matrices: &[Mat4],
        out: &mut Vec<DualQuat>,
    ) {
        let mut stack = [DualQuat::IDENTITY; MAX_SKIN_JOINTS];
        let count = self.compute_joint_dual_quats_stack(world_matrices, &mut stack);
        out.clear();
        out.extend_from_slice(&stack[..count]);
    }

    /// Zero-allocation stack computation of up to [`MAX_SKIN_JOINTS`] (`64`) final skinning
    /// [`DualQuat`]s, returning the active joint count.
    #[inline]
    pub fn compute_joint_dual_quats_stack(
        &self,
        world_matrices: &[Mat4],
        out: &mut [DualQuat; MAX_SKIN_JOINTS],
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
            *slot = DualQuat::from_mat4(joint_world * ibm);
        }
        count
    }
}

#[inline]
fn resolve_vertex_dqs(
    joints: [u16; 4],
    weights: [f32; 4],
    palette: &[DualQuat],
    fallback: DualQuat,
) -> DualQuat {
    // Fast single-bone rigid vertex path (common for 70-85% of character vertices).
    if weights[0].is_finite()
        && weights[0] > 1e-8
        && (!weights[1].is_finite() || weights[1].abs() <= 1e-8)
        && (!weights[2].is_finite() || weights[2].abs() <= 1e-8)
        && (!weights[3].is_finite() || weights[3].abs() <= 1e-8)
    {
        let j0 = (joints[0] as usize).min(MAX_SKIN_JOINTS - 1);
        return palette.get(j0).copied().unwrap_or(fallback);
    }

    let lookup = |idx: u16| -> DualQuat {
        let j = (idx as usize).min(MAX_SKIN_JOINTS - 1);
        palette.get(j).copied().unwrap_or(fallback)
    };
    let dqs = [
        lookup(joints[0]),
        lookup(joints[1]),
        lookup(joints[2]),
        lookup(joints[3]),
    ];
    DualQuat::blend_4(dqs, weights)
}

#[expect(
    clippy::too_many_arguments,
    reason = "borrows mesh, skin, morph slices, skeleton, and fallback transform directly with zero clones"
)]
pub(super) fn evaluate_dqs_vertices_raw(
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

    let mut dq_stack = [DualQuat::IDENTITY; MAX_SKIN_JOINTS];
    let joint_count = skeleton.compute_joint_dual_quats_stack(world_matrices, &mut dq_stack);
    let palette = &dq_stack[..joint_count];
    let fallback = if joint_count == 0 {
        DualQuat::from_mat4(fallback_world)
    } else {
        DualQuat::IDENTITY
    };

    let deform_one = |i: usize, base_pos: Vec3, base_nrm: Vec3, uv: [f32; 2]| -> Vertex {
        let vj = joints.get(i).copied().unwrap_or([0; 4]);
        let vw = weights.get(i).copied().unwrap_or([1.0, 0.0, 0.0, 0.0]);
        let dq = resolve_vertex_dqs(vj, vw, palette, fallback);
        let world_pos = dq.transform_point3(base_pos);
        let world_nrm = dq.transform_normal(base_nrm);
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

pub(super) fn evaluate_dqs_world_vertices(
    entry: &SkinnedMeshEntry,
    world_matrices: &[Mat4],
    out: &mut Vec<Vertex>,
) {
    let fallback_world = world_matrices
        .get(entry.node.index())
        .copied()
        .unwrap_or(Mat4::IDENTITY);
    evaluate_dqs_vertices_raw(
        &entry.base_mesh,
        &entry.joints,
        &entry.weights,
        &entry.morph_targets,
        &entry.morph_weights,
        entry.has_active_morphs(),
        &entry.skeleton,
        fallback_world,
        world_matrices,
        out,
    );
}

pub(super) fn evaluate_dqs_world_positions(
    entry: &SkinnedMeshEntry,
    world_matrices: &[Mat4],
    out: &mut Vec<Vec3>,
) {
    let base_verts = &entry.base_mesh.vertices;
    out.clear();
    out.reserve(base_verts.len());
    if base_verts.is_empty() {
        return;
    }

    let mut dq_stack = [DualQuat::IDENTITY; MAX_SKIN_JOINTS];
    let joint_count = entry
        .skeleton
        .compute_joint_dual_quats_stack(world_matrices, &mut dq_stack);
    let palette = &dq_stack[..joint_count];
    let fallback = if joint_count == 0 {
        DualQuat::from_mat4(
            world_matrices
                .get(entry.node.index())
                .copied()
                .unwrap_or(Mat4::IDENTITY),
        )
    } else {
        DualQuat::IDENTITY
    };

    if entry.has_active_morphs() {
        out.extend(base_verts.iter().map(|v| Vec3::from(v.pos)));
        for (target, &w) in entry.morph_targets.iter().zip(entry.morph_weights.iter()) {
            if !w.is_finite() || w.abs() <= 1e-6 {
                continue;
            }
            for (pos, &delta) in out.iter_mut().zip(target.position_deltas.iter()) {
                *pos += Vec3::from(delta) * w;
            }
        }
        for (i, pos) in out.iter_mut().enumerate() {
            let vj = entry.joints.get(i).copied().unwrap_or([0; 4]);
            let vw = entry
                .weights
                .get(i)
                .copied()
                .unwrap_or([1.0, 0.0, 0.0, 0.0]);
            *pos = resolve_vertex_dqs(vj, vw, palette, fallback).transform_point3(*pos);
        }
    } else {
        for (i, v) in base_verts.iter().enumerate() {
            let vj = entry.joints.get(i).copied().unwrap_or([0; 4]);
            let vw = entry
                .weights
                .get(i)
                .copied()
                .unwrap_or([1.0, 0.0, 0.0, 0.0]);
            out.push(
                resolve_vertex_dqs(vj, vw, palette, fallback).transform_point3(Vec3::from(v.pos)),
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use std::f32::consts::{FRAC_PI_2, PI};

    use super::*;
    use crate::camera::Ray;
    use crate::geometry::MeshData;
    use crate::material::StandardMaterial;
    use crate::scene::Transform;
    use crate::skin::SkinnedMesh;

    #[test]
    fn dual_quat_layout_and_rigid_roundtrip_match_mat4() {
        assert_eq!(std::mem::size_of::<DualQuat>(), 32);
        assert_eq!(std::mem::size_of::<DualQuat>() % 16, 0);
        assert_eq!(DualQuat::default(), DualQuat::IDENTITY);
        assert_eq!(SkinningMode::default(), SkinningMode::LinearBlend);

        let rot = Quat::from_euler(glam::EulerRot::YXZ, 0.73, -0.41, 1.15);
        let trans = Vec3::new(3.25, -1.75, 4.5);
        let mat = Mat4::from_rotation_translation(rot, trans);

        let dq_rt = DualQuat::from_rotation_translation(rot, trans);
        let dq_m = DualQuat::from_mat4(mat);

        for p in [
            Vec3::ZERO,
            Vec3::X,
            Vec3::new(-2.4, 0.9, 5.1),
            Vec3::new(10.0, -3.0, -0.5),
        ] {
            let expected = mat.transform_point3(p);
            assert!(
                (dq_rt.transform_point3(p) - expected).length() < 1e-5,
                "from_rotation_translation mismatch for {p}"
            );
            assert!(
                (dq_m.transform_point3(p) - expected).length() < 1e-5,
                "from_mat4 mismatch for {p}"
            );
        }

        let n = Vec3::new(0.3, 0.8, -0.5).normalize();
        let expected_n = (rot * n).normalize();
        assert!((dq_m.transform_normal(n) - expected_n).length() < 1e-5);

        let tan = dq_m.transform_tangent([1.0, 0.0, 0.0, -1.0]);
        let expected_t = rot * Vec3::X;
        assert!((Vec3::new(tan[0], tan[1], tan[2]) - expected_t).length() < 1e-5);
        assert_eq!(tan[3], -1.0);

        // Singular / zero matrices never panic.
        let zero_dq = DualQuat::from_mat4(Mat4::ZERO);
        assert_eq!(zero_dq, DualQuat::IDENTITY);
    }

    #[test]
    fn antipodal_180_degree_twist_preserves_cylinder_radius_under_dqs() {
        let mut graph = SceneGraph::new();
        let root = graph.add_root("root", Transform::from_xyz(0.0, -1.0, 0.0));
        let tip = graph.add_child(root, "tip", Transform::from_xyz(0.0, 2.0, 0.0));
        let bind_worlds = graph.world_matrices();
        let skel = Skeleton::from_bind_world_matrices(vec![root, tip], &bind_worlds);

        // Mid-shaft ring at y = 0.0 (50% root, 50% tip) with radius 0.5, plus a ribbon quad so
        // CPU raycasting and O(bones) DQS world_aabb are exercised on out-of-plane twist too.
        let radius = 0.5_f32;
        let mesh = MeshData::new(
            vec![
                Vertex::new([radius, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.5]),
                Vertex::new([-radius, 0.0, 0.0], [-1.0, 0.0, 0.0], [1.0, 0.5]),
                Vertex::new([radius, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0]),
            ],
            vec![0, 2, 1],
        );
        let mut skinned = SkinnedMesh::new(
            mesh,
            vec![[0, 1, 0, 0], [0, 1, 0, 0], [0, 1, 0, 0]],
            vec![
                [0.5, 0.5, 0.0, 0.0],
                [0.5, 0.5, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
            ],
            skel.clone(),
            StandardMaterial::gold(),
        );

        // Twist tip by exact 180 degrees (`PI` rad, where `cos(PI/2) < 0` in f32 triggers
        // antipodal hemisphere alignment `dot(q0, q1) < 0 => negate`).
        graph.transform_mut(tip).expect("tip").rotation = Quat::from_rotation_y(PI);
        let posed_worlds = graph.world_matrices();

        let mut dqs_vec = Vec::new();
        skel.compute_joint_dual_quats(&graph, &mut dqs_vec);
        assert_eq!(dqs_vec.len(), 2);

        // LinearBlend collapses mid-shaft vertices (y = 0) straight to the axis (radius ~ 0)!
        let mut lbs_verts = Vec::new();
        skinned.deform_vertices(&posed_worlds, &mut lbs_verts);
        let lbs_r0 = glam::Vec2::new(lbs_verts[0].pos[0], lbs_verts[0].pos[2]).length();
        assert!(
            lbs_r0 < 1e-5,
            "LBS 180-deg twist collapses to 0, got {lbs_r0}"
        );

        // DualQuaternion preserves exact radius 0.5 (rotated 90 deg around Y to +/-Z)!
        skinned.set_skinning_mode(SkinningMode::DualQuaternion);
        assert_eq!(skinned.skinning_mode(), SkinningMode::DualQuaternion);
        let mut dqs_verts = Vec::new();
        skinned.deform_vertices(&posed_worlds, &mut dqs_verts);
        let p0 = Vec3::from(dqs_verts[0].pos);
        let p1 = Vec3::from(dqs_verts[1].pos);
        assert!(
            (glam::Vec2::new(p0.x, p0.z).length() - radius).abs() < 1e-5,
            "DQS must preserve mid-shaft radius {radius}, got {p0:?}"
        );
        assert!((glam::Vec2::new(p1.x, p1.z).length() - radius).abs() < 1e-5);
        // Outward normal [1, 0, 0] also rotates cleanly by 90 deg to +/-Z rather than zeroing out!
        let n0 = Vec3::from(dqs_verts[0].normal);
        assert!((n0.length() - 1.0).abs() < 1e-5 && n0.z.abs() > 0.999);

        // Verify SkinnedMeshEntry world_aabb encloses the out-of-plane twisted vertices and
        // CPU raycast hits the twisted triangle.
        let entry = SkinnedMeshEntry::from_skinned(root, skinned);
        let aabb = entry.world_aabb(&posed_worlds).expect("aabb");
        for v in &dqs_verts {
            let p = Vec3::from(v.pos);
            assert!(
                aabb.min.x <= p.x + 1e-4
                    && aabb.min.y <= p.y + 1e-4
                    && aabb.min.z <= p.z + 1e-4
                    && aabb.max.x >= p.x - 1e-4
                    && aabb.max.y >= p.y - 1e-4
                    && aabb.max.z >= p.z - 1e-4,
                "DQS world_aabb {aabb:?} must enclose {p:?}"
            );
        }

        let centroid = (Vec3::from(dqs_verts[0].pos)
            + Vec3::from(dqs_verts[1].pos)
            + Vec3::from(dqs_verts[2].pos))
            / 3.0;
        let ray = Ray::new(centroid + Vec3::new(2.0, 0.0, 0.0), Vec3::NEG_X);
        let hit = entry.raycast_deformed_world(&posed_worlds, &ray, true, 10.0, true);
        assert!(
            hit.is_some(),
            "DQS raycast must hit out-of-plane twisted triangle"
        );
        let _ = FRAC_PI_2;
    }
}
