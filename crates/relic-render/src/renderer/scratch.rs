//! Reusable per-view preparation scratch buffers, transient sort items, and shadow-caster bounds
//! for [`super::Renderer`].

use std::sync::Arc;

use glam::{Mat4, Vec3};
use relic_core::{Aabb, CubeCameraId, MeshData, NodeId};

use super::geo_key::GeoKey;
use super::material_cache::MatTexKey;
#[cfg(feature = "vat")]
use super::vat_encode::{AssignedVatCaster, VatItem};
use super::{MeshDraw, ShaderTexKey};
use crate::mesh::{GpuLight, InstanceData, MeshPipelineKey, MeshShadingProfile};
#[cfg(feature = "skinned")]
use crate::skinned::SkinnedDrawUniforms;
use crate::sprite::SpriteInstance;

/// Per-frame PBR mesh record before instance-buffer assignment.
#[derive(Clone, Copy, Debug)]
pub(super) struct MeshItem {
    pub(super) node: NodeId,
    pub(super) key: GeoKey,
    pub(super) batch_order: usize,
    pub(super) instance: InstanceData,
    pub(super) pipeline: MeshPipelineKey,
    pub(super) profile: MeshShadingProfile,
    pub(super) pipeline_bucket: u16,
    pub(super) tex: MatTexKey,
    pub(super) depth_bucket: u16,
    pub(super) solid: bool,
    pub(super) cutout: Option<(MatTexKey, bool)>,
    pub(super) cast_shadow: bool,
    pub(super) frustum_culled: bool,
    pub(super) world_aabb: Option<Aabb>,
    pub(super) outlined: bool,
}

/// Source entry for an off-camera opaque PBR shadow caster whose transform decomposition,
/// [`InstanceData`] packing, material texture resolution, and batch lookup are deferred until its
/// world AABB actually intersects an active shadow frustum.
#[derive(Clone, Debug)]
pub(super) enum OffscreenCasterKind {
    Mesh {
        entry_index: u32,
        probe: Option<CubeCameraId>,
        morphed: Option<(u64, Arc<MeshData>)>,
    },
    Lod {
        lod_index: u32,
        primary_level: u32,
    },
}

/// Off-camera opaque PBR shadow caster skipped by camera culling but eligible for shadow slots.
#[derive(Clone, Debug)]
pub(super) struct OffscreenCaster {
    pub(super) kind: OffscreenCasterKind,
    pub(super) frustum_culled: bool,
    pub(super) world_aabb: Option<Aabb>,
}

/// Assigned opaque PBR shadow caster with its concrete instance-buffer slot index.
#[derive(Clone, Copy, Debug)]
pub(super) struct AssignedCaster {
    pub(super) key: GeoKey,
    pub(super) batch_order: usize,
    pub(super) inst_idx: u32,
    pub(super) cutout: Option<(MatTexKey, bool)>,
    pub(super) frustum_culled: bool,
    pub(super) world_aabb: Option<Aabb>,
}

/// Per-frame GPU-skinned mesh record before [`crate::SkinnedMeshPass`] upload.
#[cfg(feature = "skinned")]
#[derive(Clone, Debug)]
pub(super) struct SkinnedItem {
    pub(super) mesh_id: u64,
    /// Which upload of its vertices the mesh holds ([`super::skin_cache::SkinSlot::revision`]).
    pub(super) revision: u64,
    pub(super) tri_count: u64,
    pub(super) uniforms: SkinnedDrawUniforms,
    pub(super) pipeline: MeshPipelineKey,
    pub(super) tex: MatTexKey,
    pub(super) cast_shadow: bool,
    pub(super) frustum_culled: bool,
    pub(super) world_aabb: Option<Aabb>,
    pub(super) outlined: bool,
}

/// Per-frame custom-shader mesh record.
#[derive(Clone, Copy, Debug)]
pub(super) struct ShaderItem {
    pub(super) key: GeoKey,
    pub(super) entry_index: usize,
    pub(super) world: Mat4,
    pub(super) pipeline: MeshPipelineKey,
    pub(super) tex: ShaderTexKey,
}

#[expect(
    clippy::large_enum_variant,
    reason = "MeshDraw stays unboxed to avoid per-frame heap allocations on transmissive batches"
)]
#[derive(Clone, Debug)]
pub(super) enum TransmissiveKind {
    Mesh(Box<MeshItem>),
    /// A draw of instances already in their batch's buffer.
    Batch(MeshDraw),
    #[cfg(feature = "vat")]
    Vat(Box<VatItem>),
    #[cfg(feature = "skinned")]
    Skinned(Box<SkinnedItem>),
}

/// A refractive transmissive draw awaiting back-to-front sorting in Pass 2.
#[derive(Clone, Debug)]
pub(super) struct TransmissiveItem {
    pub(super) depth: f32,
    pub(super) order: usize,
    pub(super) needs_mips: bool,
    pub(super) kind: TransmissiveKind,
}

#[cfg_attr(
    not(feature = "vat"),
    expect(
        clippy::large_enum_variant,
        reason = "MeshItem stays unboxed to avoid per-transparent-mesh heap allocations"
    )
)]
#[derive(Clone, Debug)]
pub(super) enum SortedKind {
    Mesh(MeshItem),
    /// A draw of instances already in their batch's buffer.
    Batch(MeshDraw),
    #[cfg(feature = "vat")]
    Vat(VatItem),
    #[cfg(feature = "skinned")]
    Skinned(Box<SkinnedItem>),
    Shader(ShaderItem),
    Sprite(SpriteInstance, Option<u64>, [bool; 3]),
}

/// A transparent draw awaiting back-to-front sorting.
#[derive(Clone, Debug)]
pub(super) struct SortedItem {
    pub(super) depth: f32,
    pub(super) order: usize,
    pub(super) kind: SortedKind,
}

/// Accumulates world-space bounds of shadow casters for directional auto-fitting.
#[derive(Clone, Copy, Debug)]
pub(super) struct Bounds {
    min: Vec3,
    max: Vec3,
    any: bool,
}

impl Default for Bounds {
    fn default() -> Self {
        Self {
            min: Vec3::splat(f32::INFINITY),
            max: Vec3::splat(f32::NEG_INFINITY),
            any: false,
        }
    }
}

impl Bounds {
    pub(super) fn add_aabb(&mut self, aabb: Aabb) {
        if aabb.min.is_finite() && aabb.max.is_finite() {
            let lo = aabb.min.min(aabb.max);
            let hi = aabb.min.max(aabb.max);
            self.min = self.min.min(lo);
            self.max = self.max.max(hi);
            self.any = true;
        }
    }

    pub(super) fn sphere(&self) -> Option<(Vec3, f32)> {
        self.any.then(|| {
            (
                (self.min + self.max) * 0.5,
                (self.max - self.min).length() * 0.5,
            )
        })
    }
}

/// Persistent `prepare_for` scratch buffers reused across views so steady-state frames do not
/// heap-allocate transient item lists.
#[derive(Debug, Default)]
pub(super) struct PrepareScratch {
    pub(super) opaque: Vec<MeshItem>,
    /// Compact `(packed_key, opaque_index)` sort buffer for untextured opaque items (16 bytes/item).
    pub(super) opaque_order_fast: Vec<(u64, u32)>,
    /// Compact `(pipeline_bucket, tex, packed_tail, opaque_index)` sort buffer when textured items exist.
    pub(super) opaque_order_tex: Vec<(u16, MatTexKey, u64, u32)>,
    pub(super) offscreen_casters: Vec<OffscreenCaster>,
    pub(super) assigned_casters: Vec<AssignedCaster>,
    #[cfg(feature = "skinned")]
    pub(super) skinned_items: Vec<SkinnedItem>,
    #[cfg(feature = "skinned")]
    pub(super) offscreen_skinned_casters: Vec<SkinnedItem>,
    #[cfg(feature = "vat")]
    pub(super) opaque_vat: Vec<VatItem>,
    #[cfg(feature = "vat")]
    pub(super) offscreen_vat_casters: Vec<VatItem>,
    #[cfg(feature = "vat")]
    pub(super) assigned_vat_casters: Vec<AssignedVatCaster>,
    pub(super) shader_items: Vec<ShaderItem>,
    pub(super) shader_tri_counts: Vec<u64>,
    pub(super) transmissive: Vec<TransmissiveItem>,
    pub(super) sorted: Vec<SortedItem>,
    pub(super) lights: Vec<GpuLight>,
}

impl PrepareScratch {
    pub(super) fn clear(&mut self) {
        self.opaque.clear();
        self.opaque_order_fast.clear();
        self.opaque_order_tex.clear();
        self.offscreen_casters.clear();
        self.assigned_casters.clear();
        #[cfg(feature = "skinned")]
        {
            self.skinned_items.clear();
            self.offscreen_skinned_casters.clear();
        }
        #[cfg(feature = "vat")]
        {
            self.opaque_vat.clear();
            self.offscreen_vat_casters.clear();
            self.assigned_vat_casters.clear();
        }
        self.shader_items.clear();
        self.shader_tri_counts.clear();
        self.transmissive.clear();
        self.sorted.clear();
        self.lights.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use relic_core::transform_aabb;

    #[test]
    fn bounds_fit_world_space_boxes_into_a_bounding_sphere() {
        let mut b = Bounds::default();
        assert!(b.sphere().is_none());
        b.add_aabb(transform_aabb(
            Aabb::new(Vec3::splat(-1.0), Vec3::splat(1.0)),
            Mat4::from_translation(Vec3::new(2.0, 0.0, 0.0)),
        ));
        let Some((center, radius)) = b.sphere() else {
            panic!("bounds should be non-empty");
        };
        assert!((center - Vec3::new(2.0, 0.0, 0.0)).length() < 1e-5);
        assert!((radius - 3.0_f32.sqrt()).abs() < 1e-5);
    }
}
