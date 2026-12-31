//! Reusable per-view preparation scratch buffers, transient sort items, and shadow-caster bounds
//! for [`super::Renderer`].

use std::sync::Arc;

use glam::{Mat4, Vec3, Vec4};
use relic_core::{Aabb, CubeCameraId, MeshData, NodeId, StandardMaterial};

use super::batch_arena::BatchId;
use super::geo_key::GeoKey;
use super::material_cache::MatTexId;
#[cfg(feature = "vat")]
use super::vat_encode::{AssignedVatCaster, VatItem};
use super::{MeshDraw, ShaderTexKey};
use crate::mesh::{GpuLight, InstanceData, MeshPipelineKey, MeshShadingProfile};
use crate::shadow::MAX_SHADOW_MAPS;
#[cfg(feature = "skinned")]
use crate::skinned::{SkinnedDqsDrawUniforms, SkinnedDrawUniforms, SkinnedUniformsRef};
use crate::sprite::SpriteInstance;

/// Branchless 64-byte bitwise equality check for two [`Mat4`] transforms (auto-vectorizes to 4×
/// 128-bit SIMD XOR-OR comparisons without calling `bcmp`).
#[inline]
pub(super) fn mat4_bits_eq(a: &Mat4, b: &Mat4) -> bool {
    let ab: &[f32; 16] = a.as_ref();
    let bb: &[f32; 16] = b.as_ref();
    let mut diff = 0_u32;
    let mut i = 0;
    while i < 16 {
        diff |= ab[i].to_bits() ^ bb[i].to_bits();
        i += 1;
    }
    diff == 0
}

#[inline]
fn mat4_slice_bits_eq(a: &[Mat4], b: &[Mat4]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    for (x, y) in a.iter().zip(b.iter()) {
        if !mat4_bits_eq(x, y) {
            return false;
        }
    }
    true
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mat4Delta {
    Unchanged,
    PureTranslation,
    General,
}

#[inline]
fn classify_mat4_delta(a: &Mat4, b: &Mat4) -> Mat4Delta {
    let ab: &[f32; 16] = a.as_ref();
    let bb: &[f32; 16] = b.as_ref();
    let mut upper_diff = ab[15].to_bits() ^ bb[15].to_bits();
    let mut i = 0;
    while i < 12 {
        upper_diff |= ab[i].to_bits() ^ bb[i].to_bits();
        i += 1;
    }
    let trans_diff = (ab[12].to_bits() ^ bb[12].to_bits())
        | (ab[13].to_bits() ^ bb[13].to_bits())
        | (ab[14].to_bits() ^ bb[14].to_bits());
    if (upper_diff | trans_diff) == 0 {
        Mat4Delta::Unchanged
    } else if upper_diff == 0 {
        Mat4Delta::PureTranslation
    } else {
        Mat4Delta::General
    }
}

/// Transforms a local [`Aabb`] by `world` into `(center, half_extents)`, fast-pathing origin-centered bounds.
#[inline]
pub(super) fn transform_aabb_center_half(local: Aabb, world: Mat4) -> (Vec3, Vec3) {
    let lc = (local.min + local.max) * 0.5;
    let lh = (local.max - local.min) * 0.5;
    let c = if lc == Vec3::ZERO {
        world.w_axis.truncate()
    } else {
        world.transform_point3(lc)
    };
    let ax = world.x_axis.truncate().abs();
    let ay = world.y_axis.truncate().abs();
    let az = world.z_axis.truncate().abs();
    let h = ax * lh.x + ay * lh.y + az * lh.z;
    (c, h)
}

/// Per-frame PBR mesh record before instance-buffer assignment.
#[derive(Clone, Copy, Debug)]
pub(super) struct MeshItem {
    pub(super) node: NodeId,
    pub(super) batch_id: BatchId,
    pub(super) key: GeoKey,
    pub(super) batch_order: usize,
    pub(super) instance: InstanceData,
    pub(super) pipeline: MeshPipelineKey,
    pub(super) profile: MeshShadingProfile,
    pub(super) pipeline_bucket: u16,
    pub(super) tex: MatTexId,
    pub(super) depth_bucket: u16,
    pub(super) solid: bool,
    pub(super) alpha_masked: bool,
    pub(super) cast_shadow: bool,
    pub(super) frustum_culled: bool,
    pub(super) world_aabb: Option<Aabb>,
    pub(super) outlined: bool,
}

/// Source entry for an off-camera opaque PBR shadow caster whose transform decomposition,
/// [`InstanceData`] packing, material texture resolution, and batch lookup are deferred until its
/// world AABB actually intersects an active shadow frustum.
#[derive(Clone, Copy, Debug)]
pub(super) enum OffscreenCasterKind {
    Mesh {
        entry_index: u32,
        probe: Option<CubeCameraId>,
        /// Index into [`PrepareScratch::offscreen_morphed`], or `u32::MAX` when unmorphed.
        morph_idx: u32,
    },
    Lod {
        lod_index: u32,
        primary_level: u32,
    },
}

/// Off-camera opaque PBR shadow caster skipped by camera culling but eligible for shadow slots.
#[derive(Clone, Copy, Debug)]
pub(super) struct OffscreenCaster {
    pub(super) kind: OffscreenCasterKind,
    pub(super) bounded: bool,
    pub(super) center: Vec3,
    pub(super) half: Vec3,
}

/// Camera-visible opaque PBR shadow caster awaiting SIMD per-slot shadow-frustum mask evaluation.
#[derive(Clone, Copy, Debug)]
pub(super) struct VisibleCaster {
    pub(super) batch_id: BatchId,
    pub(super) batch_order: u32,
    pub(super) inst_idx: u32,
    /// Index in [`MeshPrepCache::entries`], or `u32::MAX` for uncached casters.
    pub(super) cache_entry_idx: u32,
    pub(super) cutout: Option<(MatTexId, bool)>,
    pub(super) bounded: bool,
    pub(super) center: Vec3,
    pub(super) half: Vec3,
}

/// Compact 20-byte assigned opaque PBR shadow caster carrying its concrete instance-buffer index
/// and pre-evaluated 16-slot shadow visibility bitmask.
#[derive(Clone, Copy, Debug)]
pub(super) struct AssignedCaster {
    pub(super) batch_id: BatchId,
    pub(super) batch_order: u32,
    pub(super) inst_idx: u32,
    pub(super) slot_mask: u16,
    /// `0` = no cutout, `1` = single-sided cutout, `2` = double-sided cutout.
    pub(super) cutout_flags: u8,
    pub(super) cutout_tex: MatTexId,
}

impl AssignedCaster {
    #[inline]
    pub(super) const fn new(
        batch_id: BatchId,
        batch_order: u32,
        inst_idx: u32,
        slot_mask: u16,
        cutout: Option<(MatTexId, bool)>,
    ) -> Self {
        let (cutout_flags, cutout_tex) = match cutout {
            None => (0, MatTexId::NONE),
            Some((tex, false)) => (1, tex),
            Some((tex, true)) => (2, tex),
        };
        Self {
            batch_id,
            batch_order,
            inst_idx,
            slot_mask,
            cutout_flags,
            cutout_tex,
        }
    }

    #[inline]
    pub(super) const fn cutout(self) -> Option<(MatTexId, bool)> {
        match self.cutout_flags {
            0 => None,
            1 => Some((self.cutout_tex, false)),
            _ => Some((self.cutout_tex, true)),
        }
    }
}

/// Per-character LBS (`4,256` B) or DQS (`2,208` B) GPU draw uniforms prepared by the renderer.
#[cfg(feature = "skinned")]
#[derive(Clone, Debug)]
#[expect(
    clippy::large_enum_variant,
    reason = "stored contiguously inside PrepareScratch::skinned_items with zero per-frame heap allocations"
)]
pub(super) enum SkinnedPaletteUniforms {
    LinearBlend(SkinnedDrawUniforms),
    DualQuaternion(SkinnedDqsDrawUniforms),
}

#[cfg(feature = "skinned")]
impl SkinnedPaletteUniforms {
    #[inline]
    pub(super) fn as_ref(&self) -> SkinnedUniformsRef<'_> {
        match self {
            Self::LinearBlend(u) => SkinnedUniformsRef::LinearBlend(u),
            Self::DualQuaternion(u) => SkinnedUniformsRef::DualQuaternion(u),
        }
    }
}

/// Per-frame GPU-skinned mesh record before [`crate::SkinnedMeshPass`] upload.
#[cfg(feature = "skinned")]
#[derive(Clone, Debug)]
pub(super) struct SkinnedItem {
    pub(super) mesh_id: u64,
    /// Which upload of its vertices the mesh holds ([`super::skin_cache::SkinSlot::revision`]).
    pub(super) revision: u64,
    pub(super) tri_count: u64,
    pub(super) uniforms: SkinnedPaletteUniforms,
    pub(super) pipeline: MeshPipelineKey,
    pub(super) tex: MatTexId,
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
    /// What is drawn first whatever its depth: [`relic_core::InstancedMesh::render_order`].
    pub(super) rank: i32,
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

    #[inline]
    pub(super) fn add_center_half(&mut self, center: Vec3, half: Vec3) {
        let lo = center - half;
        let hi = center + half;
        if lo.is_finite() && hi.is_finite() {
            self.min = self.min.min(lo);
            self.max = self.max.max(hi);
            self.any = true;
        }
    }

    #[inline]
    pub(super) fn merge(&mut self, other: Self) {
        if other.any {
            self.min = self.min.min(other.min);
            self.max = self.max.max(other.max);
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

/// Compact 32-byte decomposed non-translation world transform (`world_scale * geom_scale`, volume
/// scale factor, and world quaternion) cached per mesh entry. Pure-translation node or parent
/// moves leave [`CachedTrs`] completely unchanged (`0` bytes written).
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct CachedTrs {
    pub(super) scale_geom: [f32; 3],
    pub(super) volume_scale: f32,
    pub(super) rotation: [f32; 4],
}

/// Assembles a full 192-byte [`InstanceData`] from an L1-resident material `template` plus world
/// `pos` and cached `trs`.
#[inline]
pub(super) fn materialize_cached_instance(
    res: &CachedResolvedMat,
    pos: [f32; 3],
    trs: &CachedTrs,
) -> InstanceData {
    let mut inst = res.template;
    inst.pos_emissive[0] = pos[0];
    inst.pos_emissive[1] = pos[1];
    inst.pos_emissive[2] = pos[2];
    inst.scale_fog[0] = trs.scale_geom[0];
    inst.scale_fog[1] = trs.scale_geom[1];
    inst.scale_fog[2] = trs.scale_geom[2];
    inst.rotation = trs.rotation;
    if res.scales_volume_thickness {
        inst.set_volume_thickness(res.base_thickness * trs.volume_scale);
    }
    inst
}

pub(super) const REF_OUTLINED: u8 = 1 << 0;
pub(super) const REF_FRUSTUM_CULLED: u8 = 1 << 1;
pub(super) const REF_CAST_SHADOW: u8 = 1 << 2;
pub(super) const REF_SLOT_OVERFLOW: u8 = 1 << 3;

/// Compact 16-byte reference to a camera-visible cached opaque mesh in [`MeshPrepCache`], scanned
/// sequentially during draw-order sorting without allocating `280`-byte [`MeshItem`]s or chasing
/// random metadata cache lines.
#[derive(Clone, Copy, Debug)]
pub(super) struct CachedOpaqueRef {
    pub(super) entry_idx: u32,
    pub(super) batch_order: u32,
    pub(super) depth_bucket: u16,
    pub(super) geo_slot: u16,
    pub(super) mat_slot: u16,
    pub(super) flags: u8,
}

/// Sequential 56-byte per-visible-opaque-item payload gathered in ascending entry order during
/// camera collection so post-sort instance emission reads a compact L2-resident buffer rather than
/// 8 random cache lines across multi-megabyte SoA tables.
#[derive(Clone, Copy, Debug)]
pub(super) struct VisOpaquePayload {
    pub(super) center: [f32; 3],
    pub(super) half: [f32; 3],
    pub(super) trs: CachedTrs,
}

pub(super) const NODE_ENTRY_IDX_MASK: u32 = 0x3fff_ffff;
pub(super) const NODE_SINGLE_ORIGIN_FAST_BIT: u32 = 1 << 31;
pub(super) const NODE_SINGLE_CASTER_BIT: u32 = 1 << 30;

pub(super) const ENTRY_ACTIVE: u16 = 1 << 0;
pub(super) const ENTRY_FRUSTUM_CULLED: u16 = 1 << 1;
pub(super) const ENTRY_HAS_AABB: u16 = 1 << 2;
pub(super) const ENTRY_IS_PLANE: u16 = 1 << 3;
pub(super) const ENTRY_CAST_SHADOW: u16 = 1 << 4;
pub(super) const ENTRY_RECEIVE_SHADOW: u16 = 1 << 5;
pub(super) const ENTRY_REFLECT_IN_MIRRORS: u16 = 1 << 6;
pub(super) const ENTRY_FALLBACK: u16 = 1 << 7;

/// Compact per-entry metadata for a cached [`relic_core::MeshEntry`] inside [`MeshPrepCache`].
#[derive(Clone, Copy, Debug)]
pub(super) struct CachedEntryMeta {
    pub(super) node: NodeId,
    pub(super) geo_slot: u32,
    pub(super) mat_slot: u32,
    pub(super) flags: u16,
}

impl CachedEntryMeta {
    #[inline]
    pub(super) const fn is_active(self) -> bool {
        (self.flags & ENTRY_ACTIVE) != 0
    }

    #[inline]
    pub(super) const fn is_frustum_culled(self) -> bool {
        (self.flags & ENTRY_FRUSTUM_CULLED) != 0
    }

    #[inline]
    pub(super) const fn has_aabb(self) -> bool {
        (self.flags & ENTRY_HAS_AABB) != 0
    }

    #[inline]
    pub(super) const fn is_plane(self) -> bool {
        (self.flags & ENTRY_IS_PLANE) != 0
    }

    #[inline]
    pub(super) const fn cast_shadow(self) -> bool {
        (self.flags & ENTRY_CAST_SHADOW) != 0
    }

    #[inline]
    pub(super) const fn is_fallback(self) -> bool {
        (self.flags & ENTRY_FALLBACK) != 0
    }
}

/// Interned geometry descriptor in [`MeshPrepCache`].
#[derive(Debug)]
pub(super) struct CachedGeoSlot {
    pub(super) raw_key: GeoKey,
    pub(super) geom_scale: Vec3,
    pub(super) local_aabb: Option<Aabb>,
    pub(super) local_center: Vec3,
    pub(super) origin_centered: bool,
    pub(super) is_empty: bool,
    pub(super) is_plane: bool,
    /// Retains custom [`MeshData`] so its `Arc` pointer cannot be ABA-reused while cached.
    pub(super) _custom_keepalive: Option<Arc<MeshData>>,
    pub(super) batch_id: Option<BatchId>,
    pub(super) view_batch: (BatchId, usize),
    pub(super) last_touched_view: u64,
}

/// Lazily resolved GPU material & pipeline classification for a [`CachedMaterialSlot`].
#[derive(Clone, Copy, Debug)]
pub(super) struct CachedResolvedMat {
    pub(super) template: InstanceData,
    pub(super) base_thickness: f32,
    pub(super) tex: MatTexId,
    pub(super) pipeline: MeshPipelineKey,
    pub(super) profile: MeshShadingProfile,
    pub(super) pipeline_bucket: u16,
    pub(super) solid: bool,
    pub(super) alpha_masked: bool,
    pub(super) transmissive: bool,
    pub(super) transparent: bool,
    pub(super) needs_mips: bool,
    pub(super) scales_volume_thickness: bool,
    /// [`super::material_cache::MaterialBindCache::eviction_generation`] that `tex` is from.
    pub(super) bind_generation: u64,
}

/// Interned `(StandardMaterial, receive_shadow)` descriptor in [`MeshPrepCache`].
#[derive(Debug)]
pub(super) struct CachedMaterialSlot {
    pub(super) material: StandardMaterial,
    pub(super) receive_shadow: bool,
    pub(super) is_opaque_caster_mat: bool,
    pub(super) is_alpha_masked: bool,
    pub(super) resolved: Option<CachedResolvedMat>,
    pub(super) last_touched_view: u64,
    pub(super) max_footprint_px: f32,
    pub(super) demand_view: u64,
}

/// Per-entry [`InstanceData`] lifecycle state inside [`MeshPrepCache`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum CachedInstState {
    /// Entry has not yet entered the camera or an active shadow frustum; no GPU batch or texture
    /// has been allocated for it.
    #[default]
    Unbuilt,
    /// `instances[i]` needs world scale/rotation/position refreshed on next visible draw.
    TrsDirty,
    /// `instances[i]` holds complete, current material + world TRS data.
    Ready,
}

/// Persistent SoA world-AABB, interned geometry/material, and [`InstanceData`] cache across frames
/// for [`relic_core::Scene::meshes`].
#[derive(Debug, Default)]
pub(super) struct MeshPrepCache {
    pub(super) valid: bool,
    pub(super) active_this_view: bool,
    pub(super) unchanged_this_view: bool,
    pub(super) has_no_uncached_casters: bool,
    pub(super) view_gen: u64,
    pub(super) scene_id: u64,
    pub(super) formats_generation: u64,
    pub(super) samples: u32,
    pub(super) batch_eviction_gen: u64,
    pub(super) texture_content_ids: Vec<u64>,
    pub(super) graph_worlds: Vec<Mat4>,
    pub(super) graph_visibility: Vec<bool>,
    pub(super) node_to_first_entry: Vec<u32>,
    pub(super) entry_next_on_node: Vec<u32>,
    pub(super) geo_slots: Vec<CachedGeoSlot>,
    pub(super) mat_slots: Vec<CachedMaterialSlot>,
    pub(super) entries: Vec<CachedEntryMeta>,
    /// [`relic_core::SceneGraph::placement_stamp`] of the placements held here.
    pub(super) placement_stamp: u64,
    /// Normalized `[u64; 3]` bits of the floating `WorldOrigin` the placements held here are
    /// expressed relative to.
    pub(super) render_origin_bits: [u64; 3],
    /// [`relic_core::Scene::meshes_stamp`] of the entries held here, once every one of them was
    /// compared in full. `0`, which names nothing, before that.
    pub(super) entries_stamp: u64,
    /// The stamp of the entries last compared, in full or not.
    pub(super) compared_stamp: u64,
    pub(super) fallback_indices: Vec<u32>,
    pub(super) non_default_indices: Vec<u32>,
    pub(super) caster_runs: Vec<(u32, u32)>,
    pub(super) plane_caster_indices: Vec<u32>,
    pub(super) active_count: u32,
    pub(super) cx: Vec<f32>,
    pub(super) cy: Vec<f32>,
    pub(super) cz: Vec<f32>,
    pub(super) hx: Vec<f32>,
    pub(super) hy: Vec<f32>,
    pub(super) hz: Vec<f32>,
    pub(super) in_camera: Vec<bool>,
    pub(super) in_shadow_scratch: Vec<bool>,
    pub(super) shadow_mask_scratch: Vec<u16>,
    pub(super) inst_state: Vec<CachedInstState>,
    pub(super) trs: Vec<CachedTrs>,
    pub(super) bounds_dirty: bool,
    pub(super) caster_bounds: Bounds,
    pub(super) plane_bounds: Bounds,
}

impl MeshPrepCache {
    pub(super) fn invalidate(&mut self) {
        self.valid = false;
        self.active_this_view = false;
        self.unchanged_this_view = false;
        self.entries.clear();
    }

    pub(super) fn update_entry_material(
        &mut self,
        ei: usize,
        material: &StandardMaterial,
        receive_shadow: bool,
    ) -> u32 {
        if let Some(last_idx) = self.mat_slots.len().checked_sub(1) {
            let last = &self.mat_slots[last_idx];
            if last.receive_shadow == receive_shadow && last.material == *material {
                let slot = last_idx as u32;
                self.entries[ei].mat_slot = slot;
                return slot;
            }
        }
        let slot = self.mat_slots.len() as u32;
        self.mat_slots.push(CachedMaterialSlot {
            material: *material,
            receive_shadow,
            is_opaque_caster_mat: !material.wireframe
                && !material.is_transparent()
                && !material.is_transmissive(),
            is_alpha_masked: material.is_alpha_masked(),
            resolved: None,
            last_touched_view: 0,
            max_footprint_px: 0.0,
            demand_view: 0,
        });
        self.entries[ei].mat_slot = slot;
        slot
    }

    pub(super) fn rebuild_non_default_indices(&mut self) {
        self.non_default_indices.clear();
        self.caster_runs.clear();
        self.plane_caster_indices.clear();
        let mut active = 0_u32;
        let default_mask = ENTRY_ACTIVE | ENTRY_FRUSTUM_CULLED;
        let caster_mask = ENTRY_ACTIVE | ENTRY_CAST_SHADOW | ENTRY_HAS_AABB;
        for (i, meta) in self.entries.iter().enumerate() {
            if meta.is_active() {
                active += 1;
            }
            if (meta.flags & default_mask) != default_mask {
                self.non_default_indices.push(i as u32);
            }
            if !meta.is_fallback()
                && (meta.flags & caster_mask) == caster_mask
                && self.mat_slots[meta.mat_slot as usize].is_opaque_caster_mat
            {
                let idx = i as u32;
                if meta.is_plane() {
                    self.plane_caster_indices.push(idx);
                } else {
                    match self.caster_runs.last_mut() {
                        Some((_, end)) if *end == idx => *end = idx + 1,
                        _ => self.caster_runs.push((idx, idx + 1)),
                    }
                }
            }
        }
        self.active_count = active;
    }

    pub(super) fn recompute_shadow_bounds(&mut self) {
        let mut cb = Bounds::default();
        let mut pb = Bounds::default();

        for &(start_u32, end_u32) in &self.caster_runs {
            let start = start_u32 as usize;
            let end = end_u32 as usize;
            let mut k = start;
            if end - start >= 4 {
                let mut min_x = Vec4::splat(f32::INFINITY);
                let mut min_y = Vec4::splat(f32::INFINITY);
                let mut min_z = Vec4::splat(f32::INFINITY);
                let mut max_x = Vec4::splat(f32::NEG_INFINITY);
                let mut max_y = Vec4::splat(f32::NEG_INFINITY);
                let mut max_z = Vec4::splat(f32::NEG_INFINITY);
                while k + 4 <= end {
                    let cx = Vec4::from_slice(&self.cx[k..k + 4]);
                    let cy = Vec4::from_slice(&self.cy[k..k + 4]);
                    let cz = Vec4::from_slice(&self.cz[k..k + 4]);
                    let hx = Vec4::from_slice(&self.hx[k..k + 4]);
                    let hy = Vec4::from_slice(&self.hy[k..k + 4]);
                    let hz = Vec4::from_slice(&self.hz[k..k + 4]);
                    min_x = min_x.min(cx - hx);
                    min_y = min_y.min(cy - hy);
                    min_z = min_z.min(cz - hz);
                    max_x = max_x.max(cx + hx);
                    max_y = max_y.max(cy + hy);
                    max_z = max_z.max(cz + hz);
                    k += 4;
                }
                let lo = Vec3::new(
                    min_x.min_element(),
                    min_y.min_element(),
                    min_z.min_element(),
                );
                let hi = Vec3::new(
                    max_x.max_element(),
                    max_y.max_element(),
                    max_z.max_element(),
                );
                if lo.is_finite() && hi.is_finite() {
                    cb.min = cb.min.min(lo);
                    cb.max = cb.max.max(hi);
                    cb.any = true;
                } else {
                    k = start;
                }
            }
            while k < end {
                cb.add_center_half(
                    Vec3::new(self.cx[k], self.cy[k], self.cz[k]),
                    Vec3::new(self.hx[k], self.hy[k], self.hz[k]),
                );
                k += 1;
            }
        }

        for &idx_u32 in &self.plane_caster_indices {
            let i = idx_u32 as usize;
            pb.add_center_half(
                Vec3::new(self.cx[i], self.cy[i], self.cz[i]),
                Vec3::new(self.hx[i], self.hy[i], self.hz[i]),
            );
        }

        self.caster_bounds = cb;
        self.plane_bounds = pb;
        self.bounds_dirty = false;
    }

    /// Synchronizes cached node world visibility against `visible_nodes`, returning `true` when
    /// visibility was completely unchanged.
    pub(super) fn sync_graph_visibility(&mut self, visible_nodes: &[bool]) -> bool {
        if visible_nodes == self.graph_visibility.as_slice() {
            return true;
        }
        if visible_nodes.len() != self.graph_visibility.len() {
            self.valid = false;
            return false;
        }
        let mut any_flag_changed = false;
        for (node_idx, (&vis, cached_vis)) in visible_nodes
            .iter()
            .zip(self.graph_visibility.iter_mut())
            .enumerate()
        {
            if vis == *cached_vis {
                continue;
            }
            *cached_vis = vis;
            let raw_e = self
                .node_to_first_entry
                .get(node_idx)
                .copied()
                .unwrap_or(u32::MAX);
            if raw_e == u32::MAX {
                continue;
            }
            if (raw_e & NODE_SINGLE_ORIGIN_FAST_BIT) != 0 {
                self.node_to_first_entry[node_idx] = raw_e & NODE_ENTRY_IDX_MASK;
            }
            let mut e = raw_e & NODE_ENTRY_IDX_MASK;
            while e != u32::MAX {
                let ei = e as usize;
                let meta = &mut self.entries[ei];
                if !meta.is_fallback() {
                    let non_empty = !self.geo_slots[meta.geo_slot as usize].is_empty;
                    let new_active = vis && non_empty;
                    if meta.is_active() != new_active {
                        if new_active {
                            meta.flags |= ENTRY_ACTIVE;
                        } else {
                            meta.flags &= !ENTRY_ACTIVE;
                        }
                        any_flag_changed = true;
                    }
                }
                e = self.entry_next_on_node[ei];
            }
        }
        if any_flag_changed {
            self.rebuild_non_default_indices();
            self.bounds_dirty = true;
        }
        false
    }

    /// Synchronizes cached SoA world AABBs and [`InstanceData`] transforms against `worlds` in
    /// 64-matrix chunks, fast-pathing pure translation deltas without matrix decomposition.
    /// Returns `true` when all world matrices were bit-identical.
    pub(super) fn sync_graph_transforms(&mut self, worlds: &[Mat4]) -> bool {
        if worlds.len() != self.graph_worlds.len() {
            self.valid = false;
            return false;
        }
        if mat4_slice_bits_eq(worlds, &self.graph_worlds) {
            return true;
        }
        const CHUNK: usize = 64;
        let mut base = 0;
        while base < worlds.len() {
            let end = (base + CHUNK).min(worlds.len());
            let new_chunk = &worlds[base..end];
            let old_chunk = &mut self.graph_worlds[base..end];
            if mat4_slice_bits_eq(new_chunk, old_chunk) {
                base = end;
                continue;
            }
            for offset in 0..(end - base) {
                let new_w = new_chunk[offset];
                let delta = classify_mat4_delta(&new_w, &old_chunk[offset]);
                if delta == Mat4Delta::Unchanged {
                    continue;
                }
                let pure_translation = delta == Mat4Delta::PureTranslation;
                if pure_translation {
                    old_chunk[offset].w_axis = new_w.w_axis;
                } else {
                    old_chunk[offset] = new_w;
                }
                let node_idx = base + offset;
                let raw_e = self
                    .node_to_first_entry
                    .get(node_idx)
                    .copied()
                    .unwrap_or(u32::MAX);
                if raw_e == u32::MAX {
                    continue;
                }
                if pure_translation && (raw_e & NODE_SINGLE_ORIGIN_FAST_BIT) != 0 {
                    let ei = (raw_e & NODE_ENTRY_IDX_MASK) as usize;
                    let c = new_w.w_axis;
                    self.cx[ei] = c.x;
                    self.cy[ei] = c.y;
                    self.cz[ei] = c.z;
                    if (raw_e & NODE_SINGLE_CASTER_BIT) != 0 {
                        self.bounds_dirty = true;
                    }
                    continue;
                }
                let mut e = raw_e & NODE_ENTRY_IDX_MASK;
                while e != u32::MAX {
                    let ei = e as usize;
                    let meta = self.entries[ei];
                    if !meta.is_fallback() {
                        let gs = &self.geo_slots[meta.geo_slot as usize];
                        if pure_translation {
                            let c = if gs.origin_centered {
                                new_w.w_axis.truncate()
                            } else {
                                new_w.transform_point3(gs.local_center)
                            };
                            self.cx[ei] = c.x;
                            self.cy[ei] = c.y;
                            self.cz[ei] = c.z;
                        } else {
                            let (c, h) = match gs.local_aabb {
                                Some(b) => transform_aabb_center_half(b, new_w),
                                None => (new_w.w_axis.truncate(), Vec3::ZERO),
                            };
                            self.cx[ei] = c.x;
                            self.cy[ei] = c.y;
                            self.cz[ei] = c.z;
                            self.hx[ei] = h.x;
                            self.hy[ei] = h.y;
                            self.hz[ei] = h.z;
                            if self.inst_state[ei] == CachedInstState::Ready {
                                self.inst_state[ei] = CachedInstState::TrsDirty;
                            }
                        }
                        if meta.is_active() && meta.cast_shadow() && meta.has_aabb() {
                            self.bounds_dirty = true;
                        }
                    }
                    e = self.entry_next_on_node[ei];
                }
            }
            base = end;
        }
        false
    }
}

/// Cross-frame memoized scene shadow-caster state skipping shadow frustum culling and per-instance
/// `CasterSet` hashing for shadow-atlas slots whose light matrix and scene casters are unchanged.
#[derive(Debug)]
pub(super) struct ShadowSceneMemo {
    pub(super) valid: bool,
    pub(super) scene_id: u64,
    pub(super) atlas_size: u32,
    pub(super) slot_count: usize,
    pub(super) had_lod_casters: bool,
    pub(super) had_skinned_casters: bool,
    pub(super) had_vat_casters: bool,
    pub(super) instanced_casters_sig: u64,
    pub(super) slot_is_octa: [bool; MAX_SHADOW_MAPS],
    pub(super) slot_view_projs: [Mat4; MAX_SHADOW_MAPS],
    pub(super) slot_signatures: [u64; MAX_SHADOW_MAPS],
}

impl Default for ShadowSceneMemo {
    fn default() -> Self {
        Self {
            valid: false,
            scene_id: 0,
            atlas_size: 0,
            slot_count: 0,
            had_lod_casters: false,
            had_skinned_casters: false,
            had_vat_casters: false,
            instanced_casters_sig: 0,
            slot_is_octa: [false; MAX_SHADOW_MAPS],
            slot_view_projs: [Mat4::IDENTITY; MAX_SHADOW_MAPS],
            slot_signatures: [0; MAX_SHADOW_MAPS],
        }
    }
}

/// Persistent `prepare_for` scratch buffers reused across views so steady-state frames do not
/// heap-allocate transient item lists.
#[derive(Debug, Default)]
pub(super) struct PrepareScratch {
    pub(super) opaque: Vec<MeshItem>,
    pub(super) opaque_cached: Vec<CachedOpaqueRef>,
    pub(super) opaque_vis_payload: Vec<VisOpaquePayload>,
    pub(super) has_textured_opaque: bool,
    /// Visible cached entries that are transparent or transmissive, ascending.
    pub(super) blended: Vec<u32>,
    /// Compact `(packed_key, opaque_index)` sort buffer for untextured opaque items (16 bytes/item).
    pub(super) opaque_order_fast: Vec<(u64, u32)>,
    /// Ping-pong buffer for 2-pass 11-bit `O(N)` radix sort over `opaque_order_fast`.
    pub(super) opaque_order_fast_alt: Vec<(u64, u32)>,
    /// Compact `(packed_hi, packed_lo, opaque_index)` sort buffer when textured items exist (24 bytes/item).
    pub(super) opaque_order_tex: Vec<(u64, u64, u32)>,
    pub(super) offscreen_casters: Vec<OffscreenCaster>,
    pub(super) offscreen_morphed: Vec<(u64, Arc<MeshData>)>,
    pub(super) visible_casters: Vec<VisibleCaster>,
    pub(super) assigned_casters: Vec<AssignedCaster>,
    pub(super) assigned_casters_sorted: Vec<AssignedCaster>,
    pub(super) caster_batch_offsets: Vec<u32>,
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
    #[cfg(feature = "meshlets")]
    pub(super) collected_meshlets: Vec<super::meshlets::CollectedMeshlet>,
    #[cfg(feature = "meshlets")]
    pub(super) shadow_frustums: Vec<relic_core::Frustum>,
    pub(super) shader_items: Vec<ShaderItem>,
    pub(super) shader_tri_counts: Vec<u64>,
    pub(super) transmissive: Vec<TransmissiveItem>,
    pub(super) sorted: Vec<SortedItem>,
    pub(super) lights: Vec<GpuLight>,
    pub(super) mesh_cache: MeshPrepCache,
    pub(super) shadow_memo: ShadowSceneMemo,
}

impl PrepareScratch {
    pub(super) fn clear(&mut self) {
        self.opaque.clear();
        self.opaque_cached.clear();
        self.opaque_vis_payload.clear();
        self.has_textured_opaque = false;
        self.blended.clear();
        self.opaque_order_fast.clear();
        self.opaque_order_fast_alt.clear();
        self.opaque_order_tex.clear();
        self.offscreen_casters.clear();
        self.offscreen_morphed.clear();
        self.visible_casters.clear();
        self.assigned_casters.clear();
        self.assigned_casters_sorted.clear();
        self.caster_batch_offsets.clear();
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
        #[cfg(feature = "meshlets")]
        {
            self.collected_meshlets.clear();
            self.shadow_frustums.clear();
        }
        self.shader_items.clear();
        self.shader_tri_counts.clear();
        self.transmissive.clear();
        self.sorted.clear();
        self.lights.clear();
        self.mesh_cache.active_this_view = false;
        self.mesh_cache.unchanged_this_view = false;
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
