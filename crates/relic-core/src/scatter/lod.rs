//! Deterministic camera-distance partitioner ([`LodHandoffSplit`]) splitting scattered 3D foliage
//! and props into near [`crate::InstancedMesh`] geometry and far [`crate::OctahedralImpostor`]
//! billboards with hysteresis so zero boundary popping or rapid thrashing occurs.

use std::sync::Arc;

use glam::Vec3;

use crate::geometry::Geometry;
use crate::impostor::{ImpostorAtlas, ImpostorInstance, OctahedralImpostor};
use crate::instanced::InstancedMesh;
use crate::material::StandardMaterial;

use super::ScatterInstance;

/// Default camera handoff distance in metres between full 3D meshes and octahedral impostors.
pub const DEFAULT_IMPOSTOR_HANDOFF_DISTANCE: f32 = 55.0;
/// Default hysteresis deadzone width in metres preventing boundary thrashing.
pub const DEFAULT_IMPOSTOR_HYSTERESIS_BAND: f32 = 6.0;

/// Deterministic camera-distance LOD partitioner with per-instance hysteresis between near full-3D
/// [`InstancedMesh`] instances and far multi-view [`ImpostorInstance`] billboards.
///
/// An instance currently assigned to the near 3D mesh tier stays in `near_mesh_instances` until its
/// distance from `camera_pos` exceeds `handoff_distance + 0.5 * hysteresis_band`; conversely, an
/// instance in the far impostor tier stays in `far_impostor_instances` until its distance drops
/// below `(handoff_distance - 0.5 * hysteresis_band).max(0.0)`. Across every update, every input
/// [`ScatterInstance`] appears in **exclusively** one of the two output slices (zero dropped or
/// duplicated trees).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LodHandoffSplit {
    /// Scattered instances currently rendered as full-detail 3D [`InstancedMesh`] geometry.
    pub near_mesh_instances: Vec<ScatterInstance>,
    /// Scattered instances currently rendered as multi-view [`ImpostorInstance`] quads.
    pub far_impostor_instances: Vec<ImpostorInstance>,
    /// Indices into the source `&[ScatterInstance]` slice corresponding to `near_mesh_instances`.
    pub near_indices: Vec<usize>,
    /// Indices into the source `&[ScatterInstance]` slice corresponding to `far_impostor_instances`.
    pub far_indices: Vec<usize>,
    /// Persistent per-source-instance tier state (`true` = far impostor, `false` = near 3D mesh).
    impostor_state: Vec<bool>,
}

impl LodHandoffSplit {
    /// Creates an empty reusable partitioner.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            near_mesh_instances: Vec::new(),
            far_impostor_instances: Vec::new(),
            near_indices: Vec::new(),
            far_indices: Vec::new(),
            impostor_state: Vec::new(),
        }
    }

    /// One-shot partition of `instances` around `camera_pos` at `handoff_distance` with
    /// `hysteresis_band`.
    #[must_use]
    pub fn partition(
        instances: &[ScatterInstance],
        camera_pos: Vec3,
        handoff_distance: f32,
        hysteresis_band: f32,
    ) -> Self {
        let mut split = Self::new();
        split.update(instances, camera_pos, handoff_distance, hysteresis_band);
        split
    }

    /// Clears stored per-instance hysteresis history so the next [`Self::update`] initializes
    /// cleanly from `dist > handoff_distance` (call when reseeding or replacing the source slice).
    pub fn reset_hysteresis(&mut self) {
        self.impostor_state.clear();
    }

    /// Re-partitions `instances` in place around `camera_pos`, reusing internal buffers and
    /// preserving per-instance hysteresis across camera motion.
    pub fn update(
        &mut self,
        instances: &[ScatterInstance],
        camera_pos: Vec3,
        handoff_distance: f32,
        hysteresis_band: f32,
    ) {
        let cam = if camera_pos.is_finite() {
            camera_pos
        } else {
            Vec3::ZERO
        };
        let handoff = if handoff_distance.is_finite() {
            handoff_distance.max(0.0)
        } else {
            DEFAULT_IMPOSTOR_HANDOFF_DISTANCE
        };
        let half_band = if hysteresis_band.is_finite() {
            0.5 * hysteresis_band.max(0.0)
        } else {
            0.5 * DEFAULT_IMPOSTOR_HYSTERESIS_BAND
        };

        let far_to_near = (handoff - half_band).max(0.0);
        let near_to_far = handoff + half_band;
        let handoff_sq = handoff * handoff;
        let far_to_near_sq = far_to_near * far_to_near;
        let near_to_far_sq = near_to_far * near_to_far;

        let fresh = self.impostor_state.len() != instances.len();
        if fresh {
            self.impostor_state.clear();
            self.impostor_state.reserve(instances.len());
        }

        self.near_mesh_instances.clear();
        self.far_impostor_instances.clear();
        self.near_indices.clear();
        self.far_indices.clear();

        for (idx, inst) in instances.iter().enumerate() {
            let pos = if inst.position.is_finite() {
                inst.position
            } else {
                Vec3::ZERO
            };
            let dist_sq = pos.distance_squared(cam);
            let is_impostor = if fresh {
                let tier = dist_sq > handoff_sq;
                self.impostor_state.push(tier);
                tier
            } else {
                let prev = self.impostor_state[idx];
                let next = if prev {
                    // Currently far impostor: stay impostor until strictly inside `far_to_near`.
                    dist_sq >= far_to_near_sq && handoff > 0.0 || handoff <= 0.0
                } else {
                    // Currently near 3D mesh: switch to impostor once beyond `near_to_far`
                    // (or immediately when `handoff == 0.0`).
                    handoff <= 0.0 || dist_sq > near_to_far_sq
                };
                self.impostor_state[idx] = next;
                next
            };

            if is_impostor {
                self.far_impostor_instances
                    .push(inst.to_impostor_instance());
                self.far_indices.push(idx);
            } else {
                self.near_mesh_instances.push(*inst);
                self.near_indices.push(idx);
            }
        }
    }

    /// Total number of partitioned instances (`near_count() + far_count()`).
    #[inline]
    #[must_use]
    pub fn total_count(&self) -> usize {
        self.near_mesh_instances.len() + self.far_impostor_instances.len()
    }

    /// Number of instances assigned to the near full-3D [`InstancedMesh`] tier.
    #[inline]
    #[must_use]
    pub fn near_count(&self) -> usize {
        self.near_mesh_instances.len()
    }

    /// Number of instances assigned to the far [`OctahedralImpostor`] tier.
    #[inline]
    #[must_use]
    pub fn far_count(&self) -> usize {
        self.far_impostor_instances.len()
    }

    /// Returns whether source instance `source_index` is currently in the far impostor tier.
    #[inline]
    #[must_use]
    pub fn is_far_impostor(&self, source_index: usize) -> Option<bool> {
        self.impostor_state.get(source_index).copied()
    }

    /// Builds a ready-to-render [`InstancedMesh`] populated with `near_mesh_instances` matrices
    /// and per-instance linear RGB tints.
    #[must_use]
    pub fn build_near_instanced_mesh(
        &self,
        geometry: impl Into<Geometry>,
        material: impl Into<StandardMaterial>,
    ) -> InstancedMesh {
        let mut mesh = InstancedMesh::from_matrices(
            geometry,
            material,
            self.near_mesh_instances.iter().map(ScatterInstance::matrix),
        );
        for (i, inst) in self.near_mesh_instances.iter().enumerate() {
            let _ = mesh.set_color_at(i, inst.tint);
        }
        mesh
    }

    /// Synchronizes an existing [`InstancedMesh`] with `near_mesh_instances`, optionally
    /// multiplying every near instance tint by `tint_multiplier` (e.g. for LOD split debugging).
    pub fn sync_near_instanced_mesh(&self, mesh: &mut InstancedMesh, tint_multiplier: [f32; 3]) {
        mesh.set_instance_count(self.near_mesh_instances.len());
        mesh.update_matrices(|i, mat| {
            *mat = self.near_mesh_instances[i].matrix();
        });
        for (i, inst) in self.near_mesh_instances.iter().enumerate() {
            let c = [
                (inst.tint[0] * tint_multiplier[0]).max(0.0),
                (inst.tint[1] * tint_multiplier[1]).max(0.0),
                (inst.tint[2] * tint_multiplier[2]).max(0.0),
            ];
            let _ = mesh.set_color_at(i, c);
        }
    }

    /// Builds a ready-to-render [`OctahedralImpostor`] batch from `far_impostor_instances`.
    #[must_use]
    pub fn build_far_impostor(&self, atlas: Arc<ImpostorAtlas>) -> OctahedralImpostor {
        OctahedralImpostor::new(atlas, self.far_impostor_instances.clone())
    }

    /// Copies `far_impostor_instances` into `out`, multiplying each tint by `tint_multiplier`.
    pub fn write_far_impostors_tinted(
        &self,
        out: &mut Vec<ImpostorInstance>,
        tint_multiplier: [f32; 3],
    ) {
        out.clear();
        out.reserve(self.far_impostor_instances.len());
        for inst in &self.far_impostor_instances {
            let mut copy = *inst;
            copy.tint = [
                (inst.tint[0] * tint_multiplier[0]).max(0.0),
                (inst.tint[1] * tint_multiplier[1]).max(0.0),
                (inst.tint[2] * tint_multiplier[2]).max(0.0),
            ];
            out.push(copy);
        }
    }
}
