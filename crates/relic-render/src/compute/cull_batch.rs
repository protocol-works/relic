//! Per-batch GPU buffers, uniform/storage Pod layouts, and diagnostic readback counts for
//! [`super::cull::GpuInstanceCuller`] (`--features compute`).

use bytemuck::{Pod, Zeroable};
use glam::Mat4;
use relic_core::{Aabb, StandardMaterial};
use wgpu::util::DeviceExt;

use crate::mesh::InstanceData;
use crate::renderer::geo_key::GeoKey;

/// Byte offset of the Phase-1 (early / single-phase) `DrawIndexedIndirectArgs` inside a batch's
/// `indirect_args_buf`.
pub(crate) const EARLY_INDIRECT_OFFSET: u64 = 0;

/// Byte offset of the Phase-2 (late disocclusion) `DrawIndexedIndirectArgs` inside a batch's
/// `indirect_args_buf`.
pub(crate) const LATE_INDIRECT_OFFSET: u64 = 32;

/// Byte offset of the Phase-1 `cs_compact` `DispatchIndirectArgs` (`[early_wg_x, 1, 1]`).
pub(crate) const EARLY_COMPACT_DISPATCH_OFFSET: u64 = 64;

/// Byte offset of the Phase-2 candidate `cs_cull` `DispatchIndirectArgs` (`[cand_wg_x, 1, 1]`).
pub(crate) const PHASE2_CULL_DISPATCH_OFFSET: u64 = 80;

/// Byte offset of the Phase-2 `cs_compact` `DispatchIndirectArgs` (`[late_wg_x, 1, 1]`).
pub(crate) const LATE_COMPACT_DISPATCH_OFFSET: u64 = 96;

/// Packed 64-byte local instance transform and linear RGB tint stored persistently in VRAM.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub(crate) struct GpuLocalInstance {
    pub(crate) col0_tint_r: [f32; 4],
    pub(crate) col1_tint_g: [f32; 4],
    pub(crate) col2_tint_b: [f32; 4],
    pub(crate) col3_valid: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<GpuLocalInstance>() == 64);
const _: () = assert!(std::mem::size_of::<GpuLocalInstance>().is_multiple_of(16));

impl GpuLocalInstance {
    #[inline]
    pub(crate) fn from_matrix_and_tint(local: Mat4, tint: [f32; 3]) -> Self {
        let valid = if local.is_finite() && local.w_axis.w != 0.0 {
            local.w_axis.w
        } else {
            0.0
        };
        Self {
            col0_tint_r: [local.x_axis.x, local.x_axis.y, local.x_axis.z, tint[0]],
            col1_tint_g: [local.y_axis.x, local.y_axis.y, local.y_axis.z, tint[1]],
            col2_tint_b: [local.z_axis.x, local.z_axis.y, local.z_axis.z, tint[2]],
            col3_valid: [local.w_axis.x, local.w_axis.y, local.w_axis.z, valid],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(crate) struct SyncUniforms {
    pub(crate) template_inst: InstanceData,
    pub(crate) world: [[f32; 4]; 4],
    pub(crate) geom_scale_thickness: [f32; 4],
    pub(crate) local_sphere: [f32; 4],
    pub(crate) slot_range: [u32; 4],
}

const _: () = assert!(std::mem::size_of::<SyncUniforms>() == 304);
const _: () = assert!(std::mem::size_of::<SyncUniforms>().is_multiple_of(16));

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(crate) struct CullEyeUniforms {
    pub(crate) frustum_planes: [[f32; 4]; 6],
    pub(crate) hiz_view: [[f32; 4]; 4],
    pub(crate) hiz_proj: [f32; 4],
    pub(crate) hiz_proj_ext: [f32; 4],
    pub(crate) hiz_clip: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<CullEyeUniforms>() == 208);
const _: () = assert!(std::mem::size_of::<CullEyeUniforms>().is_multiple_of(16));

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(crate) struct CullUniforms {
    pub(crate) eyes: [CullEyeUniforms; 2],
    pub(crate) hiz_info: [u32; 4],
    pub(crate) counts: [u32; 4],
}

const _: () = assert!(std::mem::size_of::<CullUniforms>() == 448);
const _: () = assert!(std::mem::size_of::<CullUniforms>().is_multiple_of(16));

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(crate) struct CompactUniforms {
    pub(crate) params: [u32; 4],
}

const _: () = assert!(std::mem::size_of::<CompactUniforms>() == 16);

/// Diagnostic GPU indirect instance counts read back in GPU regression tests (never read back
/// during normal rendering).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GpuCullReadback {
    /// Instances drawn in Phase 1 (early / single-phase `DrawIndexedIndirectArgs.instance_count`).
    pub early_instances: u32,
    /// Frustum-visible instances rejected by prior-frame Hi-Z and tested in Phase 2.
    pub phase2_candidates: u32,
    /// Disoccluded instances drawn in Phase 2 (`DrawIndexedIndirectArgs.instance_count` at offset 32).
    pub late_instances: u32,
    /// Total visible instances drawn across the frame (`early_instances + late_instances`).
    pub total_instances: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GpuCullMode {
    /// `frustum_culled == false`: keeps all valid instances.
    Unculled = 0,
    /// Single-phase frustum (and optional current-frame Hi-Z) cull.
    SinglePhase = 1,
    /// Two-phase Phase 1: current frustum + prior-frame Hi-Z.
    TwoPhaseEarly = 2,
    /// Two-phase Phase 2: tests Phase-1 occluded candidates against current-frame Hi-Z.
    TwoPhaseLate = 3,
}

#[derive(Debug)]
pub(super) struct GpuBatchSyncState {
    pub(super) index_id: u64,
    pub(super) version: u64,
    pub(super) geometry: GeoKey,
    pub(super) world: Mat4,
    pub(super) material: StandardMaterial,
    pub(super) receive_shadow: bool,
    pub(super) world_aabb: Option<Aabb>,
}

/// What the retained instance buffer of a batch holds before the culler writes to it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RetainedInstances {
    /// Instances composed with this frame's geometry, world matrix and material.
    Current,
    /// Anything else. The CPU path writes the same buffer, for this batch or for one of another
    /// scene, and the culler does not see it do so.
    Outdated,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum GpuSyncPlan {
    Nothing,
    WorldOrMaterialOnly,
    StaleChunks,
    Everything,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct PendingSyncDispatch {
    pub(super) first_slot: u32,
    pub(super) slot_count: u32,
}

/// Persistent GPU buffers and cached bind groups for one GPU-culled `InstancedMesh` or
/// `BatchedMesh` geometry part.
#[derive(Debug)]
pub(crate) struct GpuCulledBatch {
    pub(super) capacity: usize,
    pub(super) count: u32,
    index_count: u32,
    buffer_generation: u64,
    retained_buf: Option<wgpu::Buffer>,
    pub(crate) last_used: u64,
    pub(super) local_buf: wgpu::Buffer,
    pub(super) world_spheres_buf: wgpu::Buffer,
    pub(super) vis_and_flags_buf: wgpu::Buffer,
    pub(crate) indirect_args_buf: wgpu::Buffer,
    pub(super) phase2_dispatch_buf: wgpu::Buffer,
    pub(crate) early_instance_buf: wgpu::Buffer,
    pub(crate) late_instance_buf: Option<wgpu::Buffer>,
    pub(super) sync_bg: Option<wgpu::BindGroup>,
    pub(super) cull_bg: Option<(wgpu::TextureView, wgpu::BindGroup)>,
    pub(super) compact_early_bg: Option<wgpu::BindGroup>,
    pub(super) compact_late_bg: Option<wgpu::BindGroup>,
    pub(super) state: Option<GpuBatchSyncState>,
    pub(super) pending_template: InstanceData,
    pub(super) pending_world: Mat4,
    pub(super) pending_geom_scale_thickness: [f32; 4],
    pub(super) pending_local_sphere: [f32; 4],
    pub(super) pending_syncs: Vec<PendingSyncDispatch>,
    pub(crate) frustum_culled: bool,
    pub(crate) solid_opaque: bool,
    pub(crate) synced_this_frame: bool,
    pub(crate) camera_drawn_this_frame: bool,
    pub(crate) two_phase_this_frame: bool,
}

impl GpuCulledBatch {
    pub(super) fn new(
        device: &wgpu::Device,
        capacity: usize,
        index_count: u32,
        frame: u64,
    ) -> Self {
        let cap = capacity.next_power_of_two().max(1);
        let local_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relic-cull-local-instances"),
            size: (cap * std::mem::size_of::<GpuLocalInstance>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let world_spheres_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relic-cull-world-spheres"),
            size: (cap * 16) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let vis_and_flags_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relic-cull-vis-indices"),
            size: (cap * 3 * std::mem::size_of::<u32>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let mut init_words = [0_u32; 32];
        init_words[0] = index_count;
        init_words[8] = index_count;
        init_words[17] = 1;
        init_words[18] = 1;
        init_words[21] = 1;
        init_words[22] = 1;
        init_words[25] = 1;
        init_words[26] = 1;
        let indirect_args_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-cull-indirect-args"),
            contents: bytemuck::cast_slice(&init_words),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
        });
        let phase2_dispatch_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-cull-phase2-dispatch"),
            contents: bytemuck::cast_slice(&[0_u32, 1, 1, 0]),
            usage: wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST,
        });
        let early_instance_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relic-cull-early-instances"),
            size: (cap * std::mem::size_of::<InstanceData>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::VERTEX,
            mapped_at_creation: false,
        });

        Self {
            capacity: cap,
            count: 0,
            index_count,
            buffer_generation: 1,
            retained_buf: None,
            last_used: frame,
            local_buf,
            world_spheres_buf,
            vis_and_flags_buf,
            indirect_args_buf,
            phase2_dispatch_buf,
            early_instance_buf,
            late_instance_buf: None,
            sync_bg: None,
            cull_bg: None,
            compact_early_bg: None,
            compact_late_bg: None,
            state: None,
            pending_template: InstanceData::zeroed(),
            pending_world: Mat4::IDENTITY,
            pending_geom_scale_thickness: [1.0, 1.0, 1.0, 0.0],
            pending_local_sphere: [0.0; 4],
            pending_syncs: Vec::new(),
            frustum_culled: true,
            solid_opaque: true,
            synced_this_frame: false,
            camera_drawn_this_frame: false,
            two_phase_this_frame: false,
        }
    }

    #[inline]
    pub(crate) fn buffer_generation(&self) -> u64 {
        self.buffer_generation
    }

    pub(super) fn ensure_capacity(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        needed: usize,
        index_count: u32,
        retained_buf: &wgpu::Buffer,
    ) -> bool {
        let mut reallocated = false;
        if needed > self.capacity {
            let cap = needed.next_power_of_two().max(1);
            self.local_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("relic-cull-local-instances"),
                size: (cap * std::mem::size_of::<GpuLocalInstance>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.world_spheres_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("relic-cull-world-spheres"),
                size: (cap * 16) as u64,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            self.vis_and_flags_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("relic-cull-vis-indices"),
                size: (cap * 3 * std::mem::size_of::<u32>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            self.early_instance_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("relic-cull-early-instances"),
                size: (cap * std::mem::size_of::<InstanceData>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::VERTEX,
                mapped_at_creation: false,
            });
            self.late_instance_buf = None;
            self.capacity = cap;
            self.buffer_generation = self.buffer_generation.wrapping_add(1);
            self.sync_bg = None;
            self.cull_bg = None;
            self.compact_early_bg = None;
            self.compact_late_bg = None;
            reallocated = true;
        }
        if self.retained_buf.as_ref() != Some(retained_buf) {
            self.retained_buf = Some(retained_buf.clone());
            self.sync_bg = None;
            self.compact_early_bg = None;
            self.compact_late_bg = None;
            // The new buffer is empty, whatever was last written to the old one.
            reallocated = true;
        }
        if self.index_count != index_count {
            self.index_count = index_count;
            queue.write_buffer(&self.indirect_args_buf, 0, bytemuck::bytes_of(&index_count));
            queue.write_buffer(
                &self.indirect_args_buf,
                32,
                bytemuck::bytes_of(&index_count),
            );
        }
        reallocated
    }

    pub(crate) fn ensure_late_buffer(&mut self, device: &wgpu::Device) {
        if self.late_instance_buf.is_none() {
            self.late_instance_buf = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("relic-cull-late-instances"),
                size: (self.capacity * std::mem::size_of::<InstanceData>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::VERTEX,
                mapped_at_creation: false,
            }));
            self.compact_late_bg = None;
            self.buffer_generation = self.buffer_generation.wrapping_add(1);
        }
    }
}
