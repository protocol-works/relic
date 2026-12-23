//! GPU-driven retained instance transform sync, 6-plane frustum + [`HiZPyramid`] occlusion culling,
//! visibility-index compaction, and `draw_indexed_indirect` buffer management (`--features compute`).

use std::collections::HashMap;
use std::num::NonZeroU64;
use std::ops::Range;
use std::sync::atomic::AtomicU32;

use bytemuck::Zeroable;
use glam::{Mat4, Quat, Vec3};
use relic_core::{
    Aabb, Camera, Frustum, InstanceBvh, Projection, StandardMaterial, bounding_sphere_of_aabb,
    transform_aabb,
};

pub(crate) use super::cull_batch::{
    CompactUniforms, CullEyeUniforms, CullUniforms, EARLY_INDIRECT_OFFSET, GpuCullMode,
    GpuCullReadback, GpuCulledBatch, GpuLocalInstance, LATE_INDIRECT_OFFSET, RetainedInstances,
    SyncUniforms,
};
use super::cull_batch::{
    EARLY_COMPACT_DISPATCH_OFFSET, GpuBatchSyncState, GpuSyncPlan, LATE_COMPACT_DISPATCH_OFFSET,
    PHASE2_CULL_DISPATCH_OFFSET, PendingSyncDispatch,
};
use super::cull_draw::{GpuAutoBatchPool, GpuWholeDrawCuller};
use super::cull_wgsl::{CULL_COMPACT_WGSL, CULL_PASS_WGSL, CULL_SYNC_WGSL};
use super::hiz::{HIZ_FORMAT, HiZPyramid, supports_hiz};
use super::{dynamic_uniform_entry, read_gpu_pod_slice, storage_entry};
use crate::context::RenderError;
use crate::mesh::InstanceData;
use crate::post::is_camera_cut;
use crate::renderer::GpuOcclusionStats;
use crate::renderer::geo_key::GeoKey;
use crate::timing::{PassTimer, sub_compute_pass_writes};

const CULL_RING_SLOTS: u32 = 4096;
const WORKGROUP_SIZE: u32 = 64;
/// Conservative clip-depth bias subtracted from a sphere's nearest projected depth before testing
/// against [`HiZPyramid`] so `f32` raster/projection rounding never self-occludes visible faces.
pub(super) const HIZ_DEPTH_EPSILON: f32 = 2e-5;

/// Current-frame camera(s) driving frustum tests (`secondary = Some(right_eye)` in stereo mode).
#[derive(Clone, Copy, Debug)]
pub(crate) struct CullCameras<'a> {
    pub(crate) primary: &'a Camera,
    pub(crate) secondary: Option<&'a Camera>,
}

impl<'a> CullCameras<'a> {
    #[inline]
    pub(crate) const fn monocular(camera: &'a Camera) -> Self {
        Self {
            primary: camera,
            secondary: None,
        }
    }

    #[inline]
    #[cfg_attr(
        not(feature = "xr"),
        expect(
            dead_code,
            reason = "used by stereoscopic rendering behind feature `xr`"
        )
    )]
    pub(crate) const fn stereo(left: &'a Camera, right: &'a Camera) -> Self {
        Self {
            primary: left,
            secondary: Some(right),
        }
    }

    #[inline]
    pub(crate) const fn layer_count(self) -> u32 {
        if self.secondary.is_some() { 2 } else { 1 }
    }

    #[inline]
    pub(crate) fn has_clip_plane(self) -> bool {
        self.primary.clip_plane.is_some() || self.secondary.is_some_and(|r| r.clip_plane.is_some())
    }
}

/// Camera(s) whose depth rendered the bound `1`- or `2`-layer [`HiZPyramid`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct HiZCameras<'a> {
    pub(crate) primary: &'a Camera,
    pub(crate) secondary: Option<&'a Camera>,
    pub(crate) require_inside_screen: bool,
}

/// GPU compute pipelines, uniform ring buffers, [`HiZPyramid`], and retained per-batch state
/// driving indirect frustum and occlusion culling on [`crate::Renderer`].
#[derive(Debug)]
pub(crate) struct GpuInstanceCuller {
    sync_bgl: wgpu::BindGroupLayout,
    sync_pipeline: wgpu::ComputePipeline,
    cull_bgl: wgpu::BindGroupLayout,
    cull_pipeline: wgpu::ComputePipeline,
    compact_bgl: wgpu::BindGroupLayout,
    compact_pipeline: wgpu::ComputePipeline,
    sync_uniform_buf: wgpu::Buffer,
    sync_stride: u64,
    sync_cursor: AtomicU32,
    cull_uniform_buf: wgpu::Buffer,
    cull_stride: u64,
    cull_cursor: AtomicU32,
    compact_uniform_buf: wgpu::Buffer,
    compact_stride: u64,
    compact_cursor: AtomicU32,
    _dummy_hiz_tex: wgpu::Texture,
    dummy_hiz_view: wgpu::TextureView,
    pub(crate) hiz: HiZPyramid,
    prev_cameras: Option<(Camera, Option<Camera>)>,
    prev_hiz_size: Option<(u32, u32)>,
    cur_hiz_built_this_frame: bool,
    any_synced_this_frame: bool,
    prev_scene_sig: Option<u64>,
    cur_scene_sig: u64,
    settled_static: bool,
    batches: HashMap<GeoKey, GpuCulledBatch>,
    active_keys: Vec<GeoKey>,
    local_scratch: Vec<GpuLocalInstance>,
    pub(crate) whole_draws: GpuWholeDrawCuller,
    pub(crate) auto_batches: GpuAutoBatchPool,
}

impl GpuInstanceCuller {
    /// Whether `device` supports [`GpuInstanceCuller`] and [`HiZPyramid`] without compiling any
    /// shaders yet.
    #[inline]
    pub(crate) fn is_supported(device: &wgpu::Device) -> bool {
        supports_hiz(device)
    }

    /// Compiles all GPU instance-sync, frustum+Hi-Z cull, compaction, and [`HiZPyramid`] compute
    /// pipelines, returning `None` on downlevel devices where [`supports_hiz`] is `false`.
    pub(crate) fn try_new(device: &wgpu::Device) -> Option<Self> {
        if !Self::is_supported(device) {
            return None;
        }
        let hiz = HiZPyramid::try_new(device)?;

        let sync_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-cull-sync-bgl"),
            entries: &[
                dynamic_uniform_entry(
                    0,
                    wgpu::ShaderStages::COMPUTE,
                    std::mem::size_of::<SyncUniforms>(),
                ),
                storage_entry(
                    1,
                    wgpu::ShaderStages::COMPUTE,
                    true,
                    std::mem::size_of::<GpuLocalInstance>(),
                ),
                storage_entry(
                    2,
                    wgpu::ShaderStages::COMPUTE,
                    false,
                    std::mem::size_of::<InstanceData>(),
                ),
                storage_entry(3, wgpu::ShaderStages::COMPUTE, false, 16),
            ],
        });
        let sync_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-cull-sync-pl"),
            bind_group_layouts: &[Some(&sync_bgl)],
            immediate_size: 0,
        });
        let sync_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-cull-sync-shader"),
            source: wgpu::ShaderSource::Wgsl(CULL_SYNC_WGSL.into()),
        });
        let sync_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("relic-cull-sync-pipeline"),
            layout: Some(&sync_pl),
            module: &sync_shader,
            entry_point: Some("cs_sync_retained"),
            compilation_options: Default::default(),
            cache: None,
        });

        let cull_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-cull-pass-bgl"),
            entries: &[
                dynamic_uniform_entry(
                    0,
                    wgpu::ShaderStages::COMPUTE,
                    std::mem::size_of::<CullUniforms>(),
                ),
                storage_entry(1, wgpu::ShaderStages::COMPUTE, true, 16),
                storage_entry(2, wgpu::ShaderStages::COMPUTE, false, 12),
                storage_entry(3, wgpu::ShaderStages::COMPUTE, false, 128),
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let cull_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-cull-pass-pl"),
            bind_group_layouts: &[Some(&cull_bgl)],
            immediate_size: 0,
        });
        let cull_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-cull-pass-shader"),
            source: wgpu::ShaderSource::Wgsl(CULL_PASS_WGSL.into()),
        });
        let cull_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("relic-cull-pass-pipeline"),
            layout: Some(&cull_pl),
            module: &cull_shader,
            entry_point: Some("cs_cull"),
            compilation_options: Default::default(),
            cache: None,
        });

        let compact_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-cull-compact-bgl"),
            entries: &[
                dynamic_uniform_entry(
                    0,
                    wgpu::ShaderStages::COMPUTE,
                    std::mem::size_of::<CompactUniforms>(),
                ),
                storage_entry(
                    1,
                    wgpu::ShaderStages::COMPUTE,
                    true,
                    std::mem::size_of::<InstanceData>(),
                ),
                storage_entry(2, wgpu::ShaderStages::COMPUTE, true, 12),
                storage_entry(3, wgpu::ShaderStages::COMPUTE, true, 128),
                storage_entry(
                    4,
                    wgpu::ShaderStages::COMPUTE,
                    false,
                    std::mem::size_of::<InstanceData>(),
                ),
            ],
        });
        let compact_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-cull-compact-pl"),
            bind_group_layouts: &[Some(&compact_bgl)],
            immediate_size: 0,
        });
        let compact_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-cull-compact-shader"),
            source: wgpu::ShaderSource::Wgsl(CULL_COMPACT_WGSL.into()),
        });
        let compact_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("relic-cull-compact-pipeline"),
            layout: Some(&compact_pl),
            module: &compact_shader,
            entry_point: Some("cs_compact"),
            compilation_options: Default::default(),
            cache: None,
        });

        let align = u64::from(device.limits().min_uniform_buffer_offset_alignment.max(256));
        let ring = |label: &str, struct_size: usize| -> (wgpu::Buffer, u64) {
            let stride = (struct_size as u64).div_ceil(align) * align;
            let buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: stride * u64::from(CULL_RING_SLOTS),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            (buf, stride)
        };
        let (sync_uniform_buf, sync_stride) =
            ring("relic-cull-sync-ub", std::mem::size_of::<SyncUniforms>());
        let (cull_uniform_buf, cull_stride) =
            ring("relic-cull-pass-ub", std::mem::size_of::<CullUniforms>());
        let (compact_uniform_buf, compact_stride) = ring(
            "relic-cull-compact-ub",
            std::mem::size_of::<CompactUniforms>(),
        );

        let dummy_hiz_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("relic-cull-dummy-hiz"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: HIZ_FORMAT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
            view_formats: &[],
        });
        let dummy_hiz_view = dummy_hiz_tex.create_view(&wgpu::TextureViewDescriptor {
            label: Some("relic-cull-dummy-hiz-array"),
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            base_array_layer: 0,
            array_layer_count: Some(1),
            ..Default::default()
        });

        let whole_draws = GpuWholeDrawCuller::new(device);
        let auto_batches = GpuAutoBatchPool::new(device);

        Some(Self {
            sync_bgl,
            sync_pipeline,
            cull_bgl,
            cull_pipeline,
            compact_bgl,
            compact_pipeline,
            sync_uniform_buf,
            sync_stride,
            sync_cursor: AtomicU32::new(0),
            cull_uniform_buf,
            cull_stride,
            cull_cursor: AtomicU32::new(0),
            compact_uniform_buf,
            compact_stride,
            compact_cursor: AtomicU32::new(0),
            _dummy_hiz_tex: dummy_hiz_tex,
            dummy_hiz_view,
            hiz,
            prev_cameras: None,
            prev_hiz_size: None,
            cur_hiz_built_this_frame: false,
            any_synced_this_frame: false,
            prev_scene_sig: None,
            cur_scene_sig: 0,
            settled_static: false,
            batches: HashMap::new(),
            active_keys: Vec::new(),
            local_scratch: Vec::new(),
            whole_draws,
            auto_batches,
        })
    }

    pub(crate) fn begin_view(&mut self) {
        self.active_keys.clear();
        self.whole_draws.begin_view();
        self.auto_batches.begin_view();
        self.cur_hiz_built_this_frame = false;
        self.any_synced_this_frame = false;
        self.cur_scene_sig = 0;
        for batch in self.batches.values_mut() {
            batch.synced_this_frame = false;
            batch.camera_drawn_this_frame = false;
            batch.two_phase_this_frame = false;
            batch.pending_syncs.clear();
        }
    }

    pub(crate) fn mark_camera_drawn(&mut self, key: GeoKey, solid_opaque: bool) {
        if let Some(batch) = self.batches.get_mut(&key) {
            batch.camera_drawn_this_frame = true;
            batch.solid_opaque = solid_opaque;
        }
    }

    pub(crate) fn reset_history(&mut self) {
        self.prev_cameras = None;
        self.prev_hiz_size = None;
        self.cur_hiz_built_this_frame = false;
        self.any_synced_this_frame = false;
        self.prev_scene_sig = None;
        self.settled_static = false;
        self.hiz.release();
    }

    pub(crate) fn set_cur_scene_sig(&mut self, sig: u64) {
        self.cur_scene_sig = sig;
    }

    #[inline]
    fn matches_exact_prev_cameras(&self, cameras: CullCameras<'_>) -> bool {
        match (&self.prev_cameras, cameras.secondary) {
            (Some((pl, None)), None) => pl == cameras.primary,
            (Some((pl, Some(pr))), Some(cr)) => pl == cameras.primary && pr == cr,
            _ => false,
        }
    }

    /// True when camera(s), viewport size, regular solid occluders, and GPU-culled batches are
    /// all completely unchanged after a converged Hi-Z settle frame, so `early_instance_buf` and
    /// `indirect_args_buf` already hold the exact visible set with zero compute dispatches needed.
    #[inline]
    pub(crate) fn can_reuse_static(
        &self,
        cameras: CullCameras<'_>,
        target_size: (u32, u32),
    ) -> bool {
        self.settled_static
            && !self.any_synced_this_frame
            && !cameras.has_clip_plane()
            && self.prev_hiz_size == Some(target_size)
            && self.hiz.layer_count() == cameras.layer_count()
            && self.matches_exact_prev_cameras(cameras)
            && self.prev_scene_sig == Some(self.cur_scene_sig)
            && self.hiz.array_view().is_some()
    }

    /// True when the scene and camera(s) did not move since the previous frame (making this frame
    /// the settle frame that folds any Phase-2 instances into Phase 1).
    #[inline]
    pub(crate) fn is_unchanged_since_prev(
        &self,
        cameras: CullCameras<'_>,
        target_size: (u32, u32),
    ) -> bool {
        !self.any_synced_this_frame
            && !cameras.has_clip_plane()
            && self.prev_hiz_size == Some(target_size)
            && self.hiz.layer_count() == cameras.layer_count()
            && self.matches_exact_prev_cameras(cameras)
            && self.prev_scene_sig == Some(self.cur_scene_sig)
    }

    #[inline]
    pub(crate) fn commit_frame_static_state(&mut self, settled: bool) {
        self.prev_scene_sig = Some(self.cur_scene_sig);
        self.settled_static = settled;
    }

    pub(crate) fn evict_stale<S: std::hash::BuildHasher>(
        &mut self,
        live_batches: &HashMap<GeoKey, super::super::renderer::GeoBatch, S>,
    ) {
        self.batches.retain(|key, _| live_batches.contains_key(key));
    }

    #[inline]
    pub(crate) fn batch(&self, key: &GeoKey) -> Option<&GpuCulledBatch> {
        self.batches.get(key)
    }

    /// Pre-allocates the Phase-2 disocclusion instance buffer and marks `two_phase_this_frame`
    /// ahead of [`crate::Renderer::prepare_opaque_bundle`] when prior-frame Hi-Z is active.
    pub(crate) fn batch_mut_for_bundle(
        &mut self,
        key: &GeoKey,
        device: &wgpu::Device,
    ) -> Option<&mut GpuCulledBatch> {
        let batch = self.batches.get_mut(key)?;
        if batch.camera_drawn_this_frame && batch.solid_opaque && batch.frustum_culled {
            batch.two_phase_this_frame = true;
            batch.ensure_late_buffer(device);
        }
        Some(batch)
    }

    #[inline]
    pub(crate) fn has_camera_drawn_batches(&self) -> bool {
        self.whole_draws.total_draws() > 0
            || !self.auto_batches.active_slots().is_empty()
            || self.active_keys.iter().any(|k| {
                self.batches
                    .get(k)
                    .is_some_and(|b| b.camera_drawn_this_frame)
            })
    }

    #[inline]
    pub(crate) fn has_active_solid_batches(&self) -> bool {
        self.whole_draws.has_solid_draws()
            || self.auto_batches.has_active_solid()
            || self.active_keys.iter().any(|k| {
                self.batches
                    .get(k)
                    .is_some_and(|b| b.camera_drawn_this_frame && b.solid_opaque)
            })
    }

    #[inline]
    pub(crate) fn has_active_nonsolid_batches(&self) -> bool {
        self.whole_draws.has_nonsolid_draws()
            || self.auto_batches.has_active_nonsolid()
            || self.active_keys.iter().any(|k| {
                self.batches
                    .get(k)
                    .is_some_and(|b| b.camera_drawn_this_frame && !b.solid_opaque)
            })
    }

    /// Whether prior-frame [`HiZPyramid`] history is valid for `cameras` at `target_size` (no
    /// resize, matching `1`- or `2`-layer mode, no oblique clip plane, and no camera teleport or
    /// lens cut on either eye).
    pub(crate) fn prior_hiz_valid(
        &self,
        cameras: CullCameras<'_>,
        target_size: (u32, u32),
    ) -> bool {
        if cameras.has_clip_plane()
            || self.prev_hiz_size != Some(target_size)
            || self.hiz.layer_count() != cameras.layer_count()
            || self.hiz.array_view().is_none()
        {
            return false;
        }
        match (&self.prev_cameras, cameras.secondary) {
            (Some((prev_l, None)), None) => !is_camera_cut(prev_l, cameras.primary),
            (Some((prev_l, Some(prev_r))), Some(cur_r)) => {
                !is_camera_cut(prev_l, cameras.primary) && !is_camera_cut(prev_r, cur_r)
            }
            _ => false,
        }
    }

    /// Synchronizes local instance matrices/tints for `key` into its persistent GPU storage buffer
    /// (uploading `0` bytes when static or when only `world` / `material` / `receive_shadow`
    /// changed!) and queues `cs_sync_retained` dispatches when needed.
    ///
    /// `retained` says what `retained_buf` holds. If that is [`RetainedInstances::Outdated`], every
    /// instance is composed again, from the local instances this batch already has.
    ///
    /// Returns `(world_aabb, uploaded_instances, changed)`.
    #[expect(
        clippy::too_many_arguments,
        reason = "GPU batch sync compares index, version, geometry, world matrix, material, and shadow flags in one call"
    )]
    pub(crate) fn sync_batch(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        key: GeoKey,
        geometry_key: GeoKey,
        index: &InstanceBvh,
        matrices: &[Mat4],
        colors: Option<&[[f32; 3]]>,
        version: u64,
        world: Mat4,
        material: &StandardMaterial,
        receive_shadow: bool,
        frustum_culled: bool,
        solid_opaque: bool,
        geom_scale: Vec3,
        local_aabb: Option<Aabb>,
        index_count: u32,
        retained_buf: &wgpu::Buffer,
        retained: RetainedInstances,
        frame: u64,
    ) -> (Option<Aabb>, u32, bool) {
        let count = matrices.len();
        let entry = self
            .batches
            .entry(key)
            .or_insert_with(|| GpuCulledBatch::new(device, count, index_count, frame));
        entry.last_used = frame;
        let reallocated = entry.ensure_capacity(device, queue, count, index_count, retained_buf);
        entry.count = count as u32;
        entry.frustum_culled = frustum_culled;
        entry.solid_opaque = solid_opaque;
        if !entry.synced_this_frame {
            entry.synced_this_frame = true;
            self.active_keys.push(key);
        }

        let plan = match &entry.state {
            Some(prev)
                if !reallocated && prev.index_id == index.id() && prev.geometry == geometry_key =>
            {
                let same_world_mat = retained == RetainedInstances::Current
                    && prev.world == world
                    && prev.material == *material
                    && prev.receive_shadow == receive_shadow;
                if prev.version == version {
                    if same_world_mat {
                        GpuSyncPlan::Nothing
                    } else {
                        GpuSyncPlan::WorldOrMaterialOnly
                    }
                } else if same_world_mat {
                    GpuSyncPlan::StaleChunks
                } else {
                    // Local instances and world/material both changed: upload only stale chunks to
                    // `local_buf`, then transform all slots once on the GPU.
                    GpuSyncPlan::Everything
                }
            }
            _ => GpuSyncPlan::Everything,
        };

        if plan == GpuSyncPlan::Nothing {
            let cached_aabb = entry.state.as_ref().and_then(|s| s.world_aabb);
            return (cached_aabb, 0, false);
        }
        self.any_synced_this_frame = true;
        self.settled_static = false;

        let had_previous = entry.state.is_some();
        let written_from = entry.state.as_ref().map_or(0, |s| s.version);
        let same_local = !reallocated
            && entry.state.as_ref().is_some_and(|p| {
                p.index_id == index.id() && p.geometry == geometry_key && p.version == version
            });

        let (local_center, local_radius) =
            local_aabb.map_or((Vec3::ZERO, 0.0), bounding_sphere_of_aabb);
        entry.pending_template = InstanceData::for_material(
            material,
            receive_shadow,
            Vec3::ZERO,
            (Vec3::ONE, Vec3::ONE),
            Quat::IDENTITY,
        );
        entry.pending_world = world;
        entry.pending_geom_scale_thickness =
            [geom_scale.x, geom_scale.y, geom_scale.z, material.thickness];
        entry.pending_local_sphere = [local_center.x, local_center.y, local_center.z, local_radius];

        let mut uploaded = 0_u32;
        let scratch = &mut self.local_scratch;
        let fill_local = |slots: Range<u32>, out: &mut Vec<GpuLocalInstance>| {
            let slot_slice = &index.order()[slots.start as usize..slots.end as usize];
            out.resize(slot_slice.len(), GpuLocalInstance::zeroed());
            if let Some(tints) = colors {
                for (dst, &inst_idx) in out.iter_mut().zip(slot_slice) {
                    let i = inst_idx as usize;
                    let mat = matrices.get(i).copied().unwrap_or(Mat4::IDENTITY);
                    let tint = tints.get(i).copied().unwrap_or([1.0; 3]);
                    *dst = GpuLocalInstance::from_matrix_and_tint(mat, tint);
                }
            } else {
                for (dst, &inst_idx) in out.iter_mut().zip(slot_slice) {
                    let mat = matrices
                        .get(inst_idx as usize)
                        .copied()
                        .unwrap_or(Mat4::IDENTITY);
                    *dst = GpuLocalInstance::from_matrix_and_tint(mat, [1.0; 3]);
                }
            }
        };

        match plan {
            GpuSyncPlan::Nothing => {}
            GpuSyncPlan::WorldOrMaterialOnly => {
                // Zero bytes uploaded to `local_buf`; GPU transforms all `count` slots in VRAM!
                entry.pending_syncs.push(PendingSyncDispatch {
                    first_slot: 0,
                    slot_count: count as u32,
                });
                uploaded = count as u32;
            }
            GpuSyncPlan::StaleChunks => {
                let stale = |chunk: usize| index.chunk_version(chunk) > written_from;
                let mut chunk = 0;
                while chunk < index.chunk_count() {
                    if !stale(chunk) {
                        chunk += 1;
                        continue;
                    }
                    let first = chunk;
                    while chunk < index.chunk_count() && stale(chunk) {
                        chunk += 1;
                    }
                    let slots = index.chunk_slots(first).start..index.chunk_slots(chunk - 1).end;
                    fill_local(slots.clone(), scratch);
                    queue.write_buffer(
                        &entry.local_buf,
                        u64::from(slots.start) * std::mem::size_of::<GpuLocalInstance>() as u64,
                        bytemuck::cast_slice(scratch),
                    );
                    entry.pending_syncs.push(PendingSyncDispatch {
                        first_slot: slots.start,
                        slot_count: scratch.len() as u32,
                    });
                    uploaded += scratch.len() as u32;
                }
            }
            GpuSyncPlan::Everything => {
                if !same_local {
                    fill_local(0..count as u32, scratch);
                    queue.write_buffer(&entry.local_buf, 0, bytemuck::cast_slice(scratch));
                }
                entry.pending_syncs.push(PendingSyncDispatch {
                    first_slot: 0,
                    slot_count: count as u32,
                });
                uploaded = count as u32;
            }
        }

        let world_aabb = (0..index.chunk_count())
            .filter_map(|chunk| index.chunk_aabb(chunk))
            .map(|aabb| transform_aabb(aabb, world))
            .reduce(|a, b| Aabb::new(a.min.min(b.min), a.max.max(b.max)));
        entry.state = Some(GpuBatchSyncState {
            index_id: index.id(),
            version,
            geometry: geometry_key,
            world,
            material: *material,
            receive_shadow,
            world_aabb,
        });
        (world_aabb, uploaded, had_previous)
    }

    /// Dispatches all queued `cs_sync_retained` updates into each batch's `retained_instance_buf`
    /// and `world_spheres_buf` ahead of shadow and camera passes.
    pub(crate) fn encode_pending_syncs<S: std::hash::BuildHasher>(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        batches: &HashMap<GeoKey, super::super::renderer::GeoBatch, S>,
        pass_timer: Option<&PassTimer>,
    ) {
        let any_pending = self.active_keys.iter().any(|k| {
            self.batches
                .get(k)
                .is_some_and(|b| !b.pending_syncs.is_empty())
        });
        if !any_pending {
            return;
        }

        for key in &self.active_keys {
            let (Some(cull_batch), Some(geo_batch)) = (self.batches.get_mut(key), batches.get(key))
            else {
                continue;
            };
            if cull_batch.pending_syncs.is_empty() {
                continue;
            }
            if cull_batch.sync_bg.is_none() {
                cull_batch.sync_bg = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("relic-cull-sync-bg"),
                    layout: &self.sync_bgl,
                    entries: &[
                        dyn_uniform_bind(
                            0,
                            &self.sync_uniform_buf,
                            std::mem::size_of::<SyncUniforms>(),
                        ),
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: cull_batch.local_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: geo_batch.pass.instance_buffer().as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: cull_batch.world_spheres_buf.as_entire_binding(),
                        },
                    ],
                }));
            }
        }

        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("relic-cull-sync-retained-pass"),
            timestamp_writes: sub_compute_pass_writes(pass_timer, "gpu cull", "gpu_cull:sync"),
        });
        pass.set_pipeline(&self.sync_pipeline);

        for key in &self.active_keys {
            let Some(cull_batch) = self.batches.get_mut(key) else {
                continue;
            };
            if cull_batch.pending_syncs.is_empty() {
                continue;
            }
            let Some(sync_bg) = cull_batch.sync_bg.as_ref() else {
                continue;
            };
            for span in cull_batch.pending_syncs.drain(..) {
                if span.slot_count == 0 {
                    continue;
                }
                let uniforms = SyncUniforms {
                    template_inst: cull_batch.pending_template,
                    world: cull_batch.pending_world.to_cols_array_2d(),
                    geom_scale_thickness: cull_batch.pending_geom_scale_thickness,
                    local_sphere: cull_batch.pending_local_sphere,
                    slot_range: [span.first_slot, span.slot_count, cull_batch.count, 0],
                };
                let offset = next_cull_ring_offset(&self.sync_cursor, self.sync_stride);
                queue.write_buffer(
                    &self.sync_uniform_buf,
                    u64::from(offset),
                    bytemuck::bytes_of(&uniforms),
                );
                pass.set_bind_group(0, sync_bg, &[offset]);
                pass.dispatch_workgroups(span.slot_count.div_ceil(WORKGROUP_SIZE), 1, 1);
            }
        }
    }

    /// Encodes compute frustum (+ optional `1`- or `2`-layer [`HiZPyramid`]) culling and compaction
    /// for retained batches, auto-instanced large batches, and whole-draw AABB entries matching
    /// `filter_solid` (`Some(true)` = solid opaque only, `Some(false)` = non-solid only, `None` =
    /// all active).
    #[expect(
        clippy::too_many_arguments,
        reason = "batched GPU cull pass encodes retained, auto-batch, and whole-draw dispatches with optional timestamp timer"
    )]
    pub(crate) fn encode_cull_and_compact<S: std::hash::BuildHasher>(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        batches: &HashMap<GeoKey, super::super::renderer::GeoBatch, S>,
        cameras: CullCameras<'_>,
        hiz_cameras: Option<HiZCameras<'_>>,
        mode: GpuCullMode,
        filter_solid: Option<bool>,
        pass_timer: Option<&PassTimer>,
    ) {
        let matching_retained = self.active_keys.iter().any(|k| {
            self.batches.get(k).is_some_and(|b| {
                b.camera_drawn_this_frame
                    && b.count > 0
                    && filter_solid.is_none_or(|want| b.solid_opaque == want)
                    && (mode != GpuCullMode::TwoPhaseLate || b.two_phase_this_frame)
            })
        });

        let want_layers = cameras.layer_count();
        let use_hiz = hiz_cameras.is_some()
            && self.hiz.array_view().is_some()
            && self.hiz.layer_count() >= want_layers
            && self.hiz.mip_count() > 0;
        let hiz_view = if use_hiz {
            self.hiz
                .array_view()
                .unwrap_or(&self.dummy_hiz_view)
                .clone()
        } else {
            self.dummy_hiz_view.clone()
        };
        let (src_w, src_h) = self.hiz.source_dimensions().unwrap_or((1, 1));
        let hiz_mips = if use_hiz { self.hiz.mip_count() } else { 0 };

        let matching_auto = self.auto_batches.prepare_slots_for_pass(
            device,
            encoder,
            &self.compact_bgl,
            &self.compact_uniform_buf,
            &hiz_view,
            use_hiz,
            mode,
            filter_solid,
        );
        let whole_draw_plan = self.whole_draws.prepare_for_pass(
            device,
            queue,
            encoder,
            &hiz_view,
            (src_w, src_h, hiz_mips),
            cameras,
            hiz_cameras,
            mode,
            filter_solid,
        );
        if !matching_retained && !matching_auto && whole_draw_plan.is_none() {
            return;
        }

        // Prepare indirect args reset, Phase-2 indirect workgroup count copies, and bind groups
        // before opening the compute pass.
        if matching_retained {
            for key in &self.active_keys {
                let (Some(cull_batch), Some(geo_batch)) =
                    (self.batches.get_mut(key), batches.get(key))
                else {
                    continue;
                };
                if !cull_batch.camera_drawn_this_frame
                    || cull_batch.count == 0
                    || filter_solid.is_some_and(|want| cull_batch.solid_opaque != want)
                    || (mode == GpuCullMode::TwoPhaseLate && !cull_batch.two_phase_this_frame)
                {
                    continue;
                }
                if mode == GpuCullMode::TwoPhaseLate {
                    encoder.copy_buffer_to_buffer(
                        &cull_batch.indirect_args_buf,
                        PHASE2_CULL_DISPATCH_OFFSET,
                        &cull_batch.phase2_dispatch_buf,
                        0,
                        12,
                    );
                } else {
                    // Clear `instance_count` + counters of both Early (4..32) and Late (36..64),
                    // plus the three `wg_x` dispatch words, leaving `index_count` and `wg_y/z = 1` intact.
                    encoder.clear_buffer(&cull_batch.indirect_args_buf, 4, Some(28));
                    encoder.clear_buffer(&cull_batch.indirect_args_buf, 36, Some(28));
                    encoder.clear_buffer(
                        &cull_batch.indirect_args_buf,
                        EARLY_COMPACT_DISPATCH_OFFSET,
                        Some(4),
                    );
                    encoder.clear_buffer(
                        &cull_batch.indirect_args_buf,
                        PHASE2_CULL_DISPATCH_OFFSET,
                        Some(4),
                    );
                    encoder.clear_buffer(
                        &cull_batch.indirect_args_buf,
                        LATE_COMPACT_DISPATCH_OFFSET,
                        Some(4),
                    );
                    cull_batch.two_phase_this_frame =
                        mode == GpuCullMode::TwoPhaseEarly && cull_batch.frustum_culled && use_hiz;
                    if cull_batch.two_phase_this_frame {
                        cull_batch.ensure_late_buffer(device);
                    }
                }

                if cull_batch
                    .cull_bg
                    .as_ref()
                    .is_none_or(|(v, _)| *v != hiz_view)
                {
                    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("relic-cull-pass-bg"),
                        layout: &self.cull_bgl,
                        entries: &[
                            dyn_uniform_bind(
                                0,
                                &self.cull_uniform_buf,
                                std::mem::size_of::<CullUniforms>(),
                            ),
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: cull_batch.world_spheres_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: cull_batch.vis_and_flags_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: cull_batch.indirect_args_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 4,
                                resource: wgpu::BindingResource::TextureView(&hiz_view),
                            },
                        ],
                    });
                    cull_batch.cull_bg = Some((hiz_view.clone(), bg));
                }

                if mode == GpuCullMode::TwoPhaseLate {
                    if cull_batch.compact_late_bg.is_none()
                        && let Some(late_buf) = cull_batch.late_instance_buf.as_ref()
                    {
                        cull_batch.compact_late_bg = Some(create_compact_bg(
                            device,
                            &self.compact_bgl,
                            &self.compact_uniform_buf,
                            geo_batch.pass.instance_buffer(),
                            &cull_batch.vis_and_flags_buf,
                            &cull_batch.indirect_args_buf,
                            late_buf,
                        ));
                    }
                } else if cull_batch.compact_early_bg.is_none() {
                    cull_batch.compact_early_bg = Some(create_compact_bg(
                        device,
                        &self.compact_bgl,
                        &self.compact_uniform_buf,
                        geo_batch.pass.instance_buffer(),
                        &cull_batch.vis_and_flags_buf,
                        &cull_batch.indirect_args_buf,
                        &cull_batch.early_instance_buf,
                    ));
                }
            }
        }

        let detailed_name = match mode {
            GpuCullMode::TwoPhaseLate => "gpu_cull:late",
            _ => "gpu_cull:early",
        };
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some(match mode {
                GpuCullMode::TwoPhaseLate => "relic-gpu-cull-late-pass",
                _ => "relic-gpu-cull-early-pass",
            }),
            timestamp_writes: sub_compute_pass_writes(pass_timer, "gpu cull", detailed_name),
        });

        if matching_retained {
            let (eyes, eye_count) = pack_cull_eyes(cameras, hiz_cameras, use_hiz);

            // 1. Visibility test & index compaction (`cs_cull`).
            pass.set_pipeline(&self.cull_pipeline);
            for key in &self.active_keys {
                let Some(cull_batch) = self.batches.get(key) else {
                    continue;
                };
                if !cull_batch.camera_drawn_this_frame
                    || cull_batch.count == 0
                    || filter_solid.is_some_and(|want| cull_batch.solid_opaque != want)
                    || (mode == GpuCullMode::TwoPhaseLate && !cull_batch.two_phase_this_frame)
                {
                    continue;
                }
                let Some((_, cull_bg)) = cull_batch.cull_bg.as_ref() else {
                    continue;
                };
                let batch_mode = if !cull_batch.frustum_culled {
                    GpuCullMode::Unculled
                } else if mode == GpuCullMode::TwoPhaseEarly && !use_hiz {
                    GpuCullMode::SinglePhase
                } else {
                    mode
                };
                let batch_hiz_on = u32::from(use_hiz && cull_batch.frustum_culled);
                let uniforms = CullUniforms {
                    eyes,
                    hiz_info: [src_w, src_h, batch_hiz_on, hiz_mips],
                    counts: [
                        cull_batch.count,
                        cull_batch.capacity as u32,
                        batch_mode as u32,
                        eye_count,
                    ],
                };
                let offset = next_cull_ring_offset(&self.cull_cursor, self.cull_stride);
                queue.write_buffer(
                    &self.cull_uniform_buf,
                    u64::from(offset),
                    bytemuck::bytes_of(&uniforms),
                );
                pass.set_bind_group(0, cull_bg, &[offset]);
                if mode == GpuCullMode::TwoPhaseLate {
                    pass.dispatch_workgroups_indirect(&cull_batch.phase2_dispatch_buf, 0);
                } else {
                    pass.dispatch_workgroups(cull_batch.count.div_ceil(WORKGROUP_SIZE), 1, 1);
                }
            }

            // 2. Gather surviving `InstanceData` records (`cs_compact`) via `dispatch_workgroups_indirect`
            //    so workgroups scale strictly with surviving instances rather than total capacity.
            pass.set_pipeline(&self.compact_pipeline);
            for key in &self.active_keys {
                let Some(cull_batch) = self.batches.get(key) else {
                    continue;
                };
                if !cull_batch.camera_drawn_this_frame
                    || cull_batch.count == 0
                    || filter_solid.is_some_and(|want| cull_batch.solid_opaque != want)
                    || (mode == GpuCullMode::TwoPhaseLate && !cull_batch.two_phase_this_frame)
                {
                    continue;
                }
                let (bg_opt, vis_base, count_idx, dispatch_off) =
                    if mode == GpuCullMode::TwoPhaseLate {
                        (
                            cull_batch.compact_late_bg.as_ref(),
                            cull_batch.capacity as u32,
                            9_u32,
                            LATE_COMPACT_DISPATCH_OFFSET,
                        )
                    } else {
                        (
                            cull_batch.compact_early_bg.as_ref(),
                            0_u32,
                            1_u32,
                            EARLY_COMPACT_DISPATCH_OFFSET,
                        )
                    };
                let Some(compact_bg) = bg_opt else {
                    continue;
                };
                let uniforms = CompactUniforms {
                    params: [vis_base, count_idx, cull_batch.capacity as u32, 0],
                };
                let offset = next_cull_ring_offset(&self.compact_cursor, self.compact_stride);
                queue.write_buffer(
                    &self.compact_uniform_buf,
                    u64::from(offset),
                    bytemuck::bytes_of(&uniforms),
                );
                pass.set_bind_group(0, compact_bg, &[offset]);
                pass.dispatch_workgroups_indirect(&cull_batch.indirect_args_buf, dispatch_off);
            }
        }

        if matching_auto {
            self.auto_batches.record_in_pass(
                queue,
                &mut pass,
                &self.compact_pipeline,
                &self.compact_uniform_buf,
                &self.compact_cursor,
                self.compact_stride,
                CULL_RING_SLOTS,
                (src_w, src_h, hiz_mips),
                cameras,
                hiz_cameras,
                mode,
                filter_solid,
            );
        }

        if let Some((dyn_offset, wgs)) = whole_draw_plan {
            self.whole_draws.record_in_pass(&mut pass, dyn_offset, wgs);
        }
    }

    fn record_hiz_history(&mut self, cameras: CullCameras<'_>, width: u32, height: u32) {
        if !cameras.has_clip_plane() {
            self.prev_cameras = Some((*cameras.primary, cameras.secondary.copied()));
            self.prev_hiz_size = Some((width.max(1), height.max(1)));
            self.cur_hiz_built_this_frame = true;
        } else {
            self.prev_cameras = None;
            self.prev_hiz_size = None;
            self.cur_hiz_built_this_frame = false;
        }
    }

    /// Builds the current frame's `1`-layer [`HiZPyramid`] from `depth_view` and records `camera`
    /// as the prior-frame Hi-Z reference for the next frame.
    #[expect(
        clippy::too_many_arguments,
        reason = "Hi-Z build forwards device, queue, encoder, depth source, size, samples, camera, and optional timestamps"
    )]
    pub(crate) fn build_hiz_from_depth(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        depth_view: &wgpu::TextureView,
        width: u32,
        height: u32,
        samples: u32,
        camera: &Camera,
        timestamps: Option<wgpu::ComputePassTimestampWrites<'_>>,
    ) {
        self.hiz.encode_timed(
            device, queue, encoder, depth_view, width, height, samples, timestamps,
        );
        self.record_hiz_history(CullCameras::monocular(camera), width, height);
    }

    /// Builds a `2`-layer stereoscopic [`HiZPyramid`] from a `2`-layer `D2Array` multiview depth
    /// attachment (`1×`, `2×`, or `4×` MSAA) and records `(left_cam, right_cam)` as the prior-frame
    /// stereo Hi-Z reference.
    #[cfg(feature = "xr")]
    #[expect(
        clippy::too_many_arguments,
        reason = "stereo multiview Hi-Z build forwards device, queue, encoder, depth array view, size, samples, stereo cameras, and timestamps"
    )]
    pub(crate) fn build_stereo_hiz_from_array(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        depth_array_view: &wgpu::TextureView,
        width: u32,
        height: u32,
        samples: u32,
        left_cam: &Camera,
        right_cam: &Camera,
        timestamps: Option<wgpu::ComputePassTimestampWrites<'_>>,
    ) {
        self.hiz.encode_stereo_array_timed(
            device,
            queue,
            encoder,
            depth_array_view,
            width,
            height,
            samples,
            timestamps,
        );
        self.record_hiz_history(CullCameras::stereo(left_cam, right_cam), width, height);
    }

    /// Builds a `2`-layer stereoscopic [`HiZPyramid`] from separate left and right `D2` depth
    /// attachments (`wgpu::Features::empty()`) and records `(left_cam, right_cam)` as the
    /// prior-frame stereo Hi-Z reference.
    #[cfg(feature = "xr")]
    #[expect(
        clippy::too_many_arguments,
        reason = "stereo dual-eye Hi-Z build forwards device, queue, encoder, left/right depth views, size, samples, stereo cameras, and timestamps"
    )]
    pub(crate) fn build_stereo_hiz_from_views(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        left_depth_view: &wgpu::TextureView,
        right_depth_view: &wgpu::TextureView,
        width: u32,
        height: u32,
        samples: u32,
        left_cam: &Camera,
        right_cam: &Camera,
        timestamps: Option<wgpu::ComputePassTimestampWrites<'_>>,
    ) {
        self.hiz.encode_stereo_timed(
            device,
            queue,
            encoder,
            left_depth_view,
            right_depth_view,
            width,
            height,
            samples,
            timestamps,
        );
        self.record_hiz_history(CullCameras::stereo(left_cam, right_cam), width, height);
    }

    #[inline]
    pub(crate) fn prev_monocular_camera(&self) -> Option<Camera> {
        match self.prev_cameras {
            Some((cam, None)) => Some(cam),
            _ => None,
        }
    }

    #[cfg(feature = "xr")]
    #[inline]
    pub(crate) fn prev_stereo_cameras(&self) -> Option<(Camera, Camera)> {
        match self.prev_cameras {
            Some((left, Some(right))) => Some((left, right)),
            _ => None,
        }
    }

    /// Reads back the last frame's indirect draw counts and compacted surviving slot indices for
    /// `key` (for GPU regression testing; never called during normal rendering).
    pub(crate) fn read_batch_counts_and_indices(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        key: GeoKey,
    ) -> Result<Option<(GpuCullReadback, Vec<u32>)>, RenderError> {
        let Some(batch) = self.batches.get(&key) else {
            return Ok(None);
        };
        let words = read_gpu_pod_slice::<u32>(device, queue, &batch.indirect_args_buf, 16)?;
        let counts = GpuCullReadback {
            early_instances: words[1],
            phase2_candidates: words[5],
            late_instances: words[9],
            total_instances: words[13],
        };
        let early_n = (counts.early_instances as usize).min(batch.capacity);
        let late_n = (counts.late_instances as usize).min(batch.capacity);
        let all_vis = if early_n + late_n > 0 {
            let raw = read_gpu_pod_slice::<u32>(
                device,
                queue,
                &batch.vis_and_flags_buf,
                batch.capacity * 2,
            )?;
            let mut indices = Vec::with_capacity(early_n + late_n);
            indices.extend_from_slice(&raw[..early_n]);
            if batch.two_phase_this_frame && late_n > 0 {
                indices.extend_from_slice(&raw[batch.capacity..batch.capacity + late_n]);
            }
            indices
        } else {
            Vec::new()
        };
        Ok(Some((counts, all_vis)))
    }

    /// Reads back aggregated GPU indirect draw & instance occlusion telemetry across all active
    /// retained batches, auto-instanced batches, and whole-draw AABB entries of the last frame.
    pub(crate) fn read_occlusion_stats(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<GpuOcclusionStats, RenderError> {
        let mut stats = GpuOcclusionStats::default();
        for key in &self.active_keys {
            let Some(batch) = self.batches.get(key) else {
                continue;
            };
            if !batch.camera_drawn_this_frame || batch.count == 0 {
                continue;
            }
            let words = read_gpu_pod_slice::<u32>(device, queue, &batch.indirect_args_buf, 16)?;
            let early = words[1];
            let late = if batch.two_phase_this_frame {
                words[9]
            } else {
                0
            };
            let vis = early.saturating_add(late);
            stats.submitted_draws += 1;
            stats.submitted_instances += batch.count;
            stats.early_visible_instances += early;
            stats.late_disoccluded_instances += late;
            stats.culled_instances += batch.count.saturating_sub(vis);
            if early > 0 {
                stats.early_visible_draws += 1;
            } else if late > 0 {
                stats.late_disoccluded_draws += 1;
            } else {
                stats.culled_draws += 1;
            }
        }

        let (a_sub_d, a_early_d, a_late_d, a_sub_i, a_early_i, a_late_i) =
            self.auto_batches.read_stats(device, queue)?;
        stats.submitted_draws += a_sub_d;
        stats.early_visible_draws += a_early_d;
        stats.late_disoccluded_draws += a_late_d;
        stats.culled_draws += a_sub_d.saturating_sub(a_early_d + a_late_d);
        stats.submitted_instances += a_sub_i;
        stats.early_visible_instances += a_early_i;
        stats.late_disoccluded_instances += a_late_i;
        stats.culled_instances += a_sub_i.saturating_sub(a_early_i + a_late_i);

        let (w_arr, w_sub_d, w_sub_i) = self.whole_draws.read_stats(device, queue)?;
        stats.submitted_draws += w_sub_d;
        stats.early_visible_draws += w_arr[0];
        stats.late_disoccluded_draws += w_arr[2];
        stats.culled_draws += w_arr[3];
        stats.submitted_instances += w_sub_i;
        stats.early_visible_instances += w_arr[4];
        stats.late_disoccluded_instances += w_arr[5];
        stats.culled_instances += w_arr[6];
        Ok(stats)
    }
}

fn next_cull_ring_offset(cursor: &AtomicU32, stride: u64) -> u32 {
    let slot = cursor.fetch_add(1, std::sync::atomic::Ordering::Relaxed) % CULL_RING_SLOTS;
    slot * (stride as u32)
}

fn dyn_uniform_bind(binding: u32, buffer: &wgpu::Buffer, size: usize) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer,
            offset: 0,
            size: NonZeroU64::new(size as u64),
        }),
    }
}

fn create_compact_bg(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    uniform_buf: &wgpu::Buffer,
    retained_buf: &wgpu::Buffer,
    vis_buf: &wgpu::Buffer,
    indirect_buf: &wgpu::Buffer,
    out_buf: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("relic-cull-compact-bg"),
        layout,
        entries: &[
            dyn_uniform_bind(0, uniform_buf, std::mem::size_of::<CompactUniforms>()),
            wgpu::BindGroupEntry {
                binding: 1,
                resource: retained_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: vis_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: indirect_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: out_buf.as_entire_binding(),
            },
        ],
    })
}

pub(super) fn pack_cull_eyes(
    cameras: CullCameras<'_>,
    hiz_cameras: Option<HiZCameras<'_>>,
    use_hiz: bool,
) -> ([CullEyeUniforms; 2], u32) {
    let pack_one = |frustum_cam: &Camera, hiz_cam: Option<(&Camera, bool)>| -> CullEyeUniforms {
        let frustum_planes = Frustum::from_camera(frustum_cam)
            .planes
            .map(|p| [p.normal.x, p.normal.y, p.normal.z, p.d]);
        let (hiz_view, hiz_proj, hiz_proj_ext, hiz_clip) = match hiz_cam {
            Some((hcam, require_inside)) if use_hiz => pack_hiz_camera_params(hcam, require_inside),
            _ => (
                Mat4::IDENTITY.to_cols_array_2d(),
                [0.0; 4],
                [0.0; 4],
                [0.1, HIZ_DEPTH_EPSILON, 0.0, 0.0],
            ),
        };
        CullEyeUniforms {
            frustum_planes,
            hiz_view,
            hiz_proj,
            hiz_proj_ext,
            hiz_clip,
        }
    };
    let eye0 = pack_one(
        cameras.primary,
        hiz_cameras.map(|hc| (hc.primary, hc.require_inside_screen)),
    );
    let (eye1, eye_count) = match cameras.secondary {
        Some(right_cam) => (
            pack_one(
                right_cam,
                hiz_cameras
                    .map(|hc| (hc.secondary.unwrap_or(hc.primary), hc.require_inside_screen)),
            ),
            2_u32,
        ),
        None => (CullEyeUniforms::zeroed(), 1_u32),
    };
    ([eye0, eye1], eye_count)
}

pub(super) fn pack_hiz_camera_params(
    camera: &Camera,
    require_inside_screen: bool,
) -> ([[f32; 4]; 4], [f32; 4], [f32; 4], [f32; 4]) {
    let view = camera.view_matrix().to_cols_array_2d();
    let unclipped_proj = camera.unclipped_proj_matrix();
    let (near, is_ortho) = match camera.projection {
        Projection::Perspective { near, .. } | Projection::AsymmetricPerspective { near, .. } => {
            (near.max(1e-4), false)
        }
        Projection::Orthographic { near, .. } => (near, true),
    };
    let hiz_proj = [
        unclipped_proj.x_axis.x,
        unclipped_proj.y_axis.y,
        unclipped_proj.z_axis.z,
        unclipped_proj.w_axis.z,
    ];
    let hiz_proj_ext = [
        unclipped_proj.z_axis.w,
        unclipped_proj.w_axis.w,
        camera.jitter.x - unclipped_proj.z_axis.x,
        camera.jitter.y - unclipped_proj.z_axis.y,
    ];
    let hiz_clip = [
        near,
        HIZ_DEPTH_EPSILON,
        if is_ortho { 1.0 } else { 0.0 },
        if require_inside_screen { 1.0 } else { 0.0 },
    ];
    (view, hiz_proj, hiz_proj_ext, hiz_clip)
}
