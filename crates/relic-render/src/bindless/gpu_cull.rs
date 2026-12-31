//! Unified GPU-driven 6-plane frustum + `HiZPyramid` conservative max-depth occlusion
//! culling, distance / projected-size LOD selection, and single-pass per-mesh indirect compaction
//! feeding [`super::BindlessMeshPass`] (with automatic zero-allocation CPU fallback on
//! [`wgpu::Features::empty()`], non-`compute` builds, and `wasm32`).

use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use relic_core::{Aabb, Camera, Frustum, bounding_sphere_of_aabb};

use super::{
    BindlessDrawBatch, BindlessDrawInstance, BindlessLighting, BindlessMeshId, BindlessMeshPass,
};
use crate::context::RenderError;

#[cfg(feature = "compute")]
use super::gpu_cull_compute::GpuDrivenCullCompute;

/// Default world-space distance thresholds `[lod1_dist, lod2_dist, lod3_dist]` (in meters)
/// separating up to [`MAX_BINDLESS_LOD_LEVELS`] (`4`) LOD mesh slices per prop.
pub const DEFAULT_BINDLESS_LOD_DISTANCES: [f32; 3] = [24.0, 56.0, 110.0];

/// Maximum LOD tiers addressable per instance in [`GpuCullBounds`] (`LOD 0..=3`).
pub const MAX_BINDLESS_LOD_LEVELS: usize = 4;

const BOUND_FLAG_ACTIVE: u32 = 1;
const BOUND_FLAG_SKIP_FRUSTUM: u32 = 1 << 1;

/// Configuration for [`GpuDrivenBindlessCuller`] and [`crate::Renderer`]'s GPU-driven bindless
/// multi-draw indirect culling pipeline.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GpuDrivenBindlessConfig {
    /// Rejects instances outside the 6 planes of the active (or frozen) cull camera frustum
    /// (default `true`).
    pub frustum_cull: bool,
    /// Rejects frustum-surviving instances occluded by the conservative max-depth
    /// `HiZPyramid` when a pyramid is available on a compute-capable device
    /// (default `true`).
    pub hiz_occlusion: bool,
    /// Monotonically non-decreasing distance thresholds `[d1, d2, d3]` selecting `LOD 0`
    /// (`dist < d1`), `LOD 1` (`d1 <= dist < d2`), `LOD 2` (`d2 <= dist < d3`), or `LOD 3`
    /// (`dist >= d3`).
    pub lod_distances: [f32; 3],
    /// Freezes the frustum planes, LOD reference eye, and `HiZPyramid` depth snapshot so
    /// the render camera can orbit freely around the culled volume (default `false`).
    pub freeze_cull_camera: bool,
}

impl Default for GpuDrivenBindlessConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl GpuDrivenBindlessConfig {
    /// Default GPU-driven bindless culling configuration (`frustum_cull = true`,
    /// `hiz_occlusion = true`, `lod_distances = [24.0, 56.0, 110.0]`,
    /// `freeze_cull_camera = false`).
    #[inline]
    pub const fn new() -> Self {
        Self {
            frustum_cull: true,
            hiz_occlusion: true,
            lod_distances: DEFAULT_BINDLESS_LOD_DISTANCES,
            freeze_cull_camera: false,
        }
    }

    /// Enables or disables 6-plane camera frustum culling.
    #[inline]
    #[must_use]
    pub const fn with_frustum_cull(mut self, frustum_cull: bool) -> Self {
        self.frustum_cull = frustum_cull;
        self
    }

    /// Enables or disables `HiZPyramid` conservative max-depth occlusion culling.
    #[inline]
    #[must_use]
    pub const fn with_hiz_occlusion(mut self, hiz_occlusion: bool) -> Self {
        self.hiz_occlusion = hiz_occlusion;
        self
    }

    /// Sets the distance thresholds `[d1, d2, d3]` separating `LOD 0..=3`, sanitizing non-finite
    /// or out-of-order entries into a monotonic non-negative triple.
    #[inline]
    #[must_use]
    pub fn with_lod_distances(mut self, lod_distances: [f32; 3]) -> Self {
        self.lod_distances = sanitize_lod_distances(lod_distances);
        self
    }

    /// Freezes (`true`) or unfreezes (`false`) the cull camera and `HiZPyramid` depth
    /// snapshot while allowing the render camera to keep moving.
    #[inline]
    #[must_use]
    pub const fn with_freeze_cull_camera(mut self, freeze_cull_camera: bool) -> Self {
        self.freeze_cull_camera = freeze_cull_camera;
        self
    }

    /// Sanitizes [`Self::lod_distances`] into a finite, non-negative, non-decreasing triple.
    #[inline]
    pub fn sanitized_lod_distances(&self) -> [f32; 3] {
        sanitize_lod_distances(self.lod_distances)
    }

    /// Selects LOD tier `0..lod_count.clamp(1, 4)` for `distance` and `lod_scale` using the exact
    /// threshold rule executed by the GPU compute shader.
    #[inline]
    pub fn select_lod_tier(&self, distance: f32, lod_scale: f32, lod_count: u32) -> usize {
        let clamped_count = lod_count.clamp(1, MAX_BINDLESS_LOD_LEVELS as u32) as usize;
        let clean_scale = if lod_scale.is_finite() {
            lod_scale.max(1e-4)
        } else {
            1.0
        };
        let eff_dist = if distance.is_finite() {
            distance.max(0.0) / clean_scale
        } else {
            0.0
        };
        let [d0, d1, d2] = self.sanitized_lod_distances();
        let mut tier = 0_usize;
        if eff_dist >= d0 {
            tier = 1;
        }
        if eff_dist >= d1 {
            tier = 2;
        }
        if eff_dist >= d2 {
            tier = 3;
        }
        tier.min(clamped_count - 1)
    }
}

#[inline]
fn sanitize_lod_distances(raw: [f32; 3]) -> [f32; 3] {
    let clean = |v: f32, fallback: f32| {
        if v.is_finite() { v.max(0.0) } else { fallback }
    };
    let d0 = clean(raw[0], DEFAULT_BINDLESS_LOD_DISTANCES[0]);
    let d1 = clean(raw[1], DEFAULT_BINDLESS_LOD_DISTANCES[1]).max(d0);
    let d2 = clean(raw[2], DEFAULT_BINDLESS_LOD_DISTANCES[2]).max(d1);
    [d0, d1, d2]
}

/// Per-instance 64-byte (`16`-byte aligned) world-space culling bounds, LOD mesh slice table, and
/// [`super::BindlessTextureTable`] slot metadata consumed by [`GpuDrivenBindlessCuller`].
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuCullBounds {
    /// `[min_x, min_y, min_z, sphere_radius]` in world space (`sphere_radius < 0.0` disables the
    /// instance).
    pub aabb_min: [f32; 4],
    /// `[max_x, max_y, max_z, lod_scale]` in world space (`lod_scale = 1.0` default; larger values
    /// keep finer LODs further out proportionally to projected screen footprint).
    pub aabb_max: [f32; 4],
    /// Packed [`BindlessMeshId`] indices for `LOD 0..=3` (unused trailing slots repeat the
    /// coarsest registered LOD mesh).
    pub lod_mesh_ids: [u32; 4],
    /// `[texture_slot, lod_count (1..=4), instance_index, flags]`.
    pub slot_meta: [u32; 4],
}

const _: () = {
    assert!(std::mem::size_of::<GpuCullBounds>() == 64);
    assert!(std::mem::align_of::<GpuCullBounds>() == 16);
    assert!(std::mem::size_of::<GpuCullBounds>().is_multiple_of(16));
    assert!(std::mem::offset_of!(GpuCullBounds, aabb_min) == 0);
    assert!(std::mem::offset_of!(GpuCullBounds, aabb_max) == 16);
    assert!(std::mem::offset_of!(GpuCullBounds, lod_mesh_ids) == 32);
    assert!(std::mem::offset_of!(GpuCullBounds, slot_meta) == 48);
};

impl Default for GpuCullBounds {
    fn default() -> Self {
        Self {
            aabb_min: [0.0, 0.0, 0.0, -1.0],
            aabb_max: [0.0, 0.0, 0.0, 1.0],
            lod_mesh_ids: [0; 4],
            slot_meta: [0, 1, 0, 0],
        }
    }
}

impl GpuCullBounds {
    /// Builds active culling bounds from a world-space [`Aabb`], `1..=4` LOD [`BindlessMeshId`]s
    /// (finest to coarsest), a [`super::BindlessTextureTable`] `texture_slot`, and the source
    /// `instance_index` inside the retained [`BindlessDrawInstance`] array.
    pub fn from_aabb(
        world_aabb: Aabb,
        lod_meshes: &[BindlessMeshId],
        texture_slot: u32,
        instance_index: u32,
    ) -> Self {
        let lo = world_aabb.min.min(world_aabb.max);
        let hi = world_aabb.min.max(world_aabb.max);
        let clean_aabb = Aabb::new(lo, hi);
        let (_, radius) = bounding_sphere_of_aabb(clean_aabb);
        Self::pack(lo, hi, radius, lod_meshes, texture_slot, instance_index)
    }

    /// Builds active single-LOD culling bounds from a world-space [`Aabb`] and one
    /// [`BindlessMeshId`].
    #[inline]
    pub fn single_lod(
        world_aabb: Aabb,
        mesh: BindlessMeshId,
        texture_slot: u32,
        instance_index: u32,
    ) -> Self {
        Self::from_aabb(
            world_aabb,
            std::slice::from_ref(&mesh),
            texture_slot,
            instance_index,
        )
    }

    /// Builds active culling bounds from a world-space bounding sphere `(center, radius)` and
    /// `1..=4` LOD [`BindlessMeshId`]s.
    pub fn from_sphere(
        center: Vec3,
        radius: f32,
        lod_meshes: &[BindlessMeshId],
        texture_slot: u32,
        instance_index: u32,
    ) -> Self {
        let r = if radius.is_finite() {
            radius.max(0.0)
        } else {
            0.0
        };
        let half = Vec3::splat(r);
        Self::pack(
            center - half,
            center + half,
            r,
            lod_meshes,
            texture_slot,
            instance_index,
        )
    }

    fn pack(
        min: Vec3,
        max: Vec3,
        radius: f32,
        lod_meshes: &[BindlessMeshId],
        texture_slot: u32,
        instance_index: u32,
    ) -> Self {
        if !min.is_finite() || !max.is_finite() || !radius.is_finite() || lod_meshes.is_empty() {
            return Self::default();
        }
        let lod_count = lod_meshes.len().clamp(1, MAX_BINDLESS_LOD_LEVELS);
        let fallback_id = lod_meshes[lod_count - 1].index() as u32;
        let mut ids = [fallback_id; 4];
        for (dst, mesh_id) in ids.iter_mut().zip(lod_meshes.iter().take(lod_count)) {
            *dst = mesh_id.index() as u32;
        }
        Self {
            aabb_min: [min.x, min.y, min.z, radius.max(0.0)],
            aabb_max: [max.x, max.y, max.z, 1.0],
            lod_mesh_ids: ids,
            slot_meta: [
                texture_slot,
                lod_count as u32,
                instance_index,
                BOUND_FLAG_ACTIVE,
            ],
        }
    }

    /// Sets the per-instance projected-size / LOD distance scale multiplier (`> 0.0`, default
    /// `1.0`).
    #[inline]
    #[must_use]
    pub fn with_lod_scale(mut self, lod_scale: f32) -> Self {
        if lod_scale.is_finite() && lod_scale > 0.0 {
            self.aabb_max[3] = lod_scale;
        }
        self
    }

    /// Marks whether this instance participates in camera frustum culling (`true` by default).
    #[inline]
    #[must_use]
    pub const fn with_frustum_culled(mut self, frustum_culled: bool) -> Self {
        if frustum_culled {
            self.slot_meta[3] &= !BOUND_FLAG_SKIP_FRUSTUM;
        } else {
            self.slot_meta[3] |= BOUND_FLAG_SKIP_FRUSTUM;
        }
        self
    }

    /// World-space [`Aabb`] stored in this record.
    #[inline]
    pub fn world_aabb(&self) -> Aabb {
        Aabb::new(
            Vec3::new(self.aabb_min[0], self.aabb_min[1], self.aabb_min[2]),
            Vec3::new(self.aabb_max[0], self.aabb_max[1], self.aabb_max[2]),
        )
    }

    /// World-space `(center, radius)` bounding sphere stored in this record.
    #[inline]
    pub fn bounding_sphere(&self) -> (Vec3, f32) {
        let center = 0.5
            * Vec3::new(
                self.aabb_min[0] + self.aabb_max[0],
                self.aabb_min[1] + self.aabb_max[1],
                self.aabb_min[2] + self.aabb_max[2],
            );
        (center, self.aabb_min[3])
    }

    /// [`super::BindlessTextureTable`] slot index assigned to this instance.
    #[inline]
    pub const fn texture_slot(&self) -> u32 {
        self.slot_meta[0]
    }

    /// Number of active LOD mesh tiers (`1..=4`).
    #[inline]
    pub fn lod_count(&self) -> u32 {
        self.slot_meta[1].clamp(1, MAX_BINDLESS_LOD_LEVELS as u32)
    }

    /// Source index into the retained [`BindlessDrawInstance`] buffer.
    #[inline]
    pub const fn instance_index(&self) -> u32 {
        self.slot_meta[2]
    }

    /// Whether this bounds entry is active (`true`) rather than disabled (`false`).
    #[inline]
    pub fn is_active(&self) -> bool {
        (self.slot_meta[3] & BOUND_FLAG_ACTIVE) != 0 && self.aabb_min[3] >= 0.0
    }

    /// Whether per-instance frustum culling is skipped on this entry.
    #[inline]
    pub const fn skips_frustum_cull(&self) -> bool {
        (self.slot_meta[3] & BOUND_FLAG_SKIP_FRUSTUM) != 0
    }

    /// Returns the [`BindlessMeshId`] selected for LOD `tier` (`0..=3`).
    #[inline]
    pub fn lod_mesh_id(&self, tier: usize) -> BindlessMeshId {
        let clamped = tier.min((self.lod_count() as usize).saturating_sub(1));
        BindlessMeshId::from_raw(self.lod_mesh_ids[clamped] as usize)
    }
}

/// Per-frame culling and indirect multi-draw telemetry reported by [`GpuDrivenBindlessCuller`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GpuDrivenBindlessStats {
    /// Total active candidate instances evaluated by the culler.
    pub total_instances: u32,
    /// Surviving instances compacted into [`super::BindlessMeshPass`]'s instance buffer.
    pub visible_instances: u32,
    /// Instances rejected by the 6-plane camera frustum test.
    pub frustum_culled: u32,
    /// Frustum-surviving instances rejected by `HiZPyramid` conservative max-depth
    /// occlusion culling.
    pub hiz_culled: u32,
    /// Number of `multi_draw_indexed_indirect(_count)` calls issued (`1` when
    /// `visible_instances > 0`, `0` when empty).
    pub mdi_draw_calls: u32,
}

impl GpuDrivenBindlessStats {
    /// Total instances rejected by either frustum or Hi-Z occlusion culling.
    #[inline]
    pub const fn culled_instances(&self) -> u32 {
        self.frustum_culled.saturating_add(self.hiz_culled)
    }

    /// Fraction (`0.0..=1.0`) of [`Self::total_instances`] rejected by `HiZPyramid`
    /// occlusion culling.
    #[inline]
    pub fn hiz_occluded_ratio(&self) -> f32 {
        if self.total_instances == 0 {
            0.0
        } else {
            (self.hiz_culled as f32) / (self.total_instances as f32)
        }
    }
}

/// Unified GPU-driven frustum + `HiZPyramid` occlusion + LOD culler compacting visible
/// [`BindlessDrawInstance`] records and writing `DrawIndexedIndirectArgs` + `count_buffer` into
/// [`BindlessMeshPass`] in a single `ComputePass`, with a zero-allocation portable CPU fallback.
#[derive(Debug)]
pub struct GpuDrivenBindlessCuller {
    config: GpuDrivenBindlessConfig,
    explicit_frozen_camera: Option<Camera>,
    latched_cull_camera: Option<Camera>,
    cpu_instances: Vec<BindlessDrawInstance>,
    cpu_bounds: Vec<GpuCullBounds>,
    cpu_mesh_buckets: Vec<Vec<BindlessDrawInstance>>,
    last_stats: GpuDrivenBindlessStats,
    #[cfg(feature = "compute")]
    gpu: Option<GpuDrivenCullCompute>,
}

impl GpuDrivenBindlessCuller {
    /// Creates a culler with [`GpuDrivenBindlessConfig::default`], compiling GPU compute pipelines
    /// when `--features compute` is active and `supports_compute` holds on `device`, and
    /// otherwise using the portable zero-allocation CPU fallback.
    pub fn new(device: &wgpu::Device) -> Self {
        Self::with_config(device, GpuDrivenBindlessConfig::default())
    }

    /// Creates a culler with explicit `config`.
    pub fn with_config(device: &wgpu::Device, config: GpuDrivenBindlessConfig) -> Self {
        #[cfg(feature = "compute")]
        let gpu = GpuDrivenCullCompute::try_new(device);
        #[cfg(not(feature = "compute"))]
        let _ = device;

        Self {
            config: config.with_lod_distances(config.lod_distances),
            explicit_frozen_camera: None,
            latched_cull_camera: None,
            cpu_instances: Vec::new(),
            cpu_bounds: Vec::new(),
            cpu_mesh_buckets: Vec::new(),
            last_stats: GpuDrivenBindlessStats::default(),
            #[cfg(feature = "compute")]
            gpu,
        }
    }

    /// Whether the hardware GPU compute culling & compaction pipeline is active (`false` on
    /// non-`compute` builds, `wasm32`, or downlevel non-compute adapters).
    #[inline]
    pub const fn is_gpu_compute(&self) -> bool {
        #[cfg(feature = "compute")]
        {
            self.gpu.is_some()
        }
        #[cfg(not(feature = "compute"))]
        {
            false
        }
    }

    /// Current culling configuration.
    #[inline]
    pub const fn config(&self) -> GpuDrivenBindlessConfig {
        self.config
    }

    /// Updates the culling configuration. When [`GpuDrivenBindlessConfig::freeze_cull_camera`] is
    /// turned off, any automatically latched camera is released.
    pub fn set_config(&mut self, config: GpuDrivenBindlessConfig) {
        let sanitized = config.with_lod_distances(config.lod_distances);
        if !sanitized.freeze_cull_camera {
            self.explicit_frozen_camera = None;
        }
        self.config = sanitized;
    }

    /// Overrides the frozen cull camera explicitly (used when `config.freeze_cull_camera` is
    /// enabled before the first un-frozen frame, or to inspect a specific viewpoint from afar).
    pub fn set_frozen_cull_camera(&mut self, camera: Option<Camera>) {
        self.explicit_frozen_camera = camera;
        if let Some(cam) = camera {
            self.latched_cull_camera = Some(cam);
        }
    }

    /// Active frozen cull camera when [`GpuDrivenBindlessConfig::freeze_cull_camera`] is `true`.
    #[inline]
    pub fn frozen_cull_camera(&self) -> Option<&Camera> {
        if !self.config.freeze_cull_camera {
            return None;
        }
        self.explicit_frozen_camera
            .as_ref()
            .or(self.latched_cull_camera.as_ref())
    }

    /// Resolves the camera used for frustum, Hi-Z, and LOD evaluation on a frame rendered from
    /// `render_camera`, latching `render_camera` when `freeze_cull_camera` is newly enabled.
    pub fn resolve_cull_camera(&mut self, render_camera: &Camera) -> Camera {
        if self.config.freeze_cull_camera {
            if let Some(explicit) = self.explicit_frozen_camera {
                return explicit;
            }
            if let Some(latched) = self.latched_cull_camera {
                return latched;
            }
            self.latched_cull_camera = Some(*render_camera);
            *render_camera
        } else {
            self.latched_cull_camera = Some(*render_camera);
            *render_camera
        }
    }

    /// Number of retained candidate instances currently loaded in this culler.
    #[inline]
    pub fn instance_count(&self) -> usize {
        self.cpu_bounds.len()
    }

    /// Most recent stats computed on the CPU fallback or read back via [`Self::read_stats`].
    #[inline]
    pub const fn last_stats(&self) -> GpuDrivenBindlessStats {
        self.last_stats
    }

    /// Uploads (or updates) the retained candidate `instances` and per-instance `bounds`.
    ///
    /// Both slices are retained without steady-state heap allocations when capacities already fit;
    /// if `bounds` references an out-of-range `instance_index`, it is clamped safely.
    pub fn set_instances(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        instances: &[BindlessDrawInstance],
        bounds: &[GpuCullBounds],
    ) {
        self.cpu_instances.clear();
        self.cpu_instances.extend_from_slice(instances);
        self.cpu_bounds.clear();
        let max_inst = instances.len().saturating_sub(1) as u32;
        self.cpu_bounds.extend(bounds.iter().copied().map(|mut b| {
            if instances.is_empty() {
                b.aabb_min[3] = -1.0;
                b.slot_meta[3] = 0;
            } else if b.slot_meta[2] > max_inst {
                b.slot_meta[2] = max_inst;
            }
            b
        }));

        #[cfg(feature = "compute")]
        if let Some(gpu) = &mut self.gpu {
            gpu.upload_instances(device, queue, &self.cpu_instances, &self.cpu_bounds);
        }
        #[cfg(not(feature = "compute"))]
        let _ = (device, queue);
    }

    /// Portable zero-allocation CPU 6-plane frustum + LOD culling fallback feeding `batch`
    /// directly (`Features::empty()`, non-`compute` builds, and `wasm32`).
    pub fn cull_cpu_into_batch(
        &mut self,
        render_camera: &Camera,
        batch: &mut BindlessDrawBatch,
    ) -> GpuDrivenBindlessStats {
        batch.clear_draws();
        let mesh_count = batch.mesh_count();
        if mesh_count == 0 || self.cpu_instances.is_empty() || self.cpu_bounds.is_empty() {
            self.last_stats = GpuDrivenBindlessStats::default();
            return self.last_stats;
        }

        let cull_cam = self.resolve_cull_camera(render_camera);
        let frustum = Frustum::from_camera(&cull_cam);
        if self.cpu_mesh_buckets.len() < mesh_count {
            self.cpu_mesh_buckets.resize_with(mesh_count, Vec::new);
        }
        for bucket in self.cpu_mesh_buckets.iter_mut().take(mesh_count) {
            bucket.clear();
        }

        let mut total_active = 0_u32;
        let mut visible = 0_u32;
        let mut frustum_culled = 0_u32;

        for b in &self.cpu_bounds {
            if !b.is_active() {
                continue;
            }
            total_active = total_active.saturating_add(1);
            let aabb = b.world_aabb();
            let (center, radius) = b.bounding_sphere();
            if self.config.frustum_cull
                && !b.skips_frustum_cull()
                && (!frustum.intersects_sphere(center, radius) || !frustum.intersects_aabb(&aabb))
            {
                frustum_culled = frustum_culled.saturating_add(1);
                continue;
            }
            let dist = center.distance(cull_cam.eye);
            let tier = self
                .config
                .select_lod_tier(dist, b.aabb_max[3], b.lod_count());
            let mesh_idx = b.lod_mesh_id(tier).index().min(mesh_count - 1);
            let Some(&src_inst) = self.cpu_instances.get(b.instance_index() as usize) else {
                continue;
            };
            self.cpu_mesh_buckets[mesh_idx].push(src_inst.with_texture_slot(b.texture_slot()));
            visible = visible.saturating_add(1);
        }

        batch.reserve_draws(mesh_count, visible as usize);
        for (mesh_idx, bucket) in self.cpu_mesh_buckets.iter().take(mesh_count).enumerate() {
            if !bucket.is_empty() {
                let _ = batch.push_instanced(BindlessMeshId::from_raw(mesh_idx), bucket);
            }
        }

        let stats = GpuDrivenBindlessStats {
            total_instances: total_active,
            visible_instances: visible,
            frustum_culled,
            hiz_culled: 0,
            mdi_draw_calls: u32::from(batch.draw_count() > 0),
        };
        self.last_stats = stats;
        stats
    }

    /// Encodes GPU frustum + LOD culling and indirect compaction into `pass` inside a single
    /// `ComputePass` when [`Self::is_gpu_compute`] is `true`, or runs [`Self::cull_cpu_into_batch`]
    /// + [`BindlessMeshPass::upload`] on portable non-compute targets.
    pub fn encode_cull(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        render_camera: &Camera,
        lighting: BindlessLighting,
        batch: &mut BindlessDrawBatch,
        pass: &mut BindlessMeshPass,
    ) {
        #[cfg(feature = "compute")]
        {
            self.encode_cull_with_hiz(
                device,
                queue,
                encoder,
                render_camera,
                lighting,
                None,
                batch,
                pass,
            );
        }
        #[cfg(not(feature = "compute"))]
        {
            let _ = encoder;
            let _ = self.cull_cpu_into_batch(render_camera, batch);
            pass.upload(device, queue, render_camera, lighting, batch);
        }
    }

    /// Encodes GPU 6-plane frustum + [`crate::HiZPyramid`] conservative max-depth occlusion + LOD
    /// culling and per-mesh indirect compaction directly into `pass` in **one `ComputePass`**
    /// (`--features compute`), falling back cleanly to [`Self::cull_cpu_into_batch`] on downlevel
    /// non-compute adapters.
    #[cfg(feature = "compute")]
    pub fn encode_cull_with_hiz(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        render_camera: &Camera,
        lighting: BindlessLighting,
        hiz: Option<&crate::HiZPyramid>,
        batch: &mut BindlessDrawBatch,
        pass: &mut BindlessMeshPass,
    ) {
        if !self.is_gpu_compute() {
            let _ = hiz;
            let _ = self.cull_cpu_into_batch(render_camera, batch);
            pass.upload(device, queue, render_camera, lighting, batch);
            return;
        }
        pass.write_scene_uniforms(queue, render_camera, lighting);
        let _ = self.encode_cull_into_pass_buffers(
            device,
            queue,
            encoder,
            render_camera,
            hiz,
            batch,
            pass,
        );
    }

    /// Internal entry point shared by [`Self::encode_cull_with_hiz`] and [`crate::Renderer`]'s
    /// PBR-lit `bindless_opaque` pass (which binds `SharedLitScene` rather than `BindlessLighting`).
    #[cfg(feature = "compute")]
    pub(crate) fn encode_cull_into_pass_buffers(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        render_camera: &Camera,
        hiz: Option<&crate::HiZPyramid>,
        batch: &BindlessDrawBatch,
        pass: &mut BindlessMeshPass,
    ) -> u64 {
        let mesh_count = batch.mesh_count();
        let total_active = self.cpu_bounds.iter().filter(|b| b.is_active()).count() as u32;
        if mesh_count == 0 || self.cpu_bounds.is_empty() || self.cpu_instances.is_empty() {
            pass.clear_active_draws();
            self.last_stats = GpuDrivenBindlessStats::default();
            return 0;
        }
        let cull_cam = self.resolve_cull_camera(render_camera);
        let require_inside_screen = !self.config.frustum_cull
            || self.config.freeze_cull_camera
            || cull_cam != *render_camera;
        let written = pass.ensure_gpu_driven_targets(
            device,
            queue,
            batch,
            self.cpu_bounds.len(),
            mesh_count as u32,
        );
        let Some(gpu) = &mut self.gpu else {
            return written;
        };
        gpu.encode_single_pass(
            device,
            queue,
            encoder,
            &cull_cam,
            self.config,
            require_inside_screen,
            hiz,
            batch,
            pass,
            self.cpu_bounds.len() as u32,
        );
        self.last_stats = GpuDrivenBindlessStats {
            total_instances: total_active,
            visible_instances: total_active,
            frustum_culled: 0,
            hiz_culled: 0,
            mdi_draw_calls: 1,
        };
        written
    }

    /// Reads back the exact GPU-computed [`GpuDrivenBindlessStats`] from the most recent compute
    /// pass (intended for GPU tests, benchmarks, and diagnostic queries; normal frame rendering
    /// performs zero synchronous CPU readbacks).
    pub fn read_stats(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<GpuDrivenBindlessStats, RenderError> {
        #[cfg(feature = "compute")]
        if let Some(gpu) = &self.gpu {
            let total_active = self.cpu_bounds.iter().filter(|b| b.is_active()).count() as u32;
            let stats = gpu.read_stats(device, queue, total_active)?;
            self.last_stats = stats;
            return Ok(stats);
        }
        #[cfg(not(feature = "compute"))]
        let _ = (device, queue);
        Ok(self.last_stats)
    }
}
