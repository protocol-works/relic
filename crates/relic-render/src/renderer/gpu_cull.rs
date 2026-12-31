//! [`Renderer`] integration for GPU-driven frustum + `HiZPyramid` indirect instance
//! culling (`--features compute` with graceful CPU fallback).

use relic_core::Camera;

use super::Renderer;
#[cfg(feature = "compute")]
use super::opaque::GpuIndirectKind;
use super::opaque::GpuOcclusionConfig;
use crate::target::OffscreenTarget;

#[cfg(feature = "compute")]
use {
    super::batch_arena::BatchId,
    super::instanced::{InstancedState, Part, Sync, plan_sync},
    super::shadow_cache::DeterministicHasher,
    super::{GeoBatch, GeoKey, MeshDraw, base_mesh, base_scale},
    crate::compute::cull::{
        CullCameras, EARLY_INDIRECT_OFFSET, GpuCullMode, GpuCullReadback, GpuCulledBatch,
        GpuInstanceCuller, HiZCameras, LATE_INDIRECT_OFFSET, RetainedInstances,
    },
    crate::mesh::InstancedMeshPass,
    crate::timing::{GpuTimer, sub_compute_pass_writes},
    glam::Mat4,
    relic_core::Aabb,
    std::hash::{Hash, Hasher},
    std::sync::Arc,
};

/// Renderer-owned GPU culling toggle and lazily compiled compute culler state.
#[derive(Debug)]
pub(super) struct RendererGpuCull {
    pub(super) enabled: bool,
    pub(super) config: GpuOcclusionConfig,
    #[cfg(feature = "compute")]
    pub(super) supported: bool,
    #[cfg(feature = "compute")]
    pub(super) culler: Option<GpuInstanceCuller>,
    #[cfg(all(feature = "compute", feature = "xr"))]
    pub(super) stereo_depth: super::gpu_cull_stereo::StereoDepthPrepass,
}

impl RendererGpuCull {
    pub(super) fn new(device: &wgpu::Device) -> Self {
        #[cfg(feature = "compute")]
        {
            let supported = GpuInstanceCuller::is_supported(device);
            Self {
                enabled: supported,
                config: GpuOcclusionConfig::default(),
                supported,
                culler: None,
                #[cfg(feature = "xr")]
                stereo_depth: super::gpu_cull_stereo::StereoDepthPrepass::default(),
            }
        }
        #[cfg(not(feature = "compute"))]
        {
            let _ = device;
            Self {
                enabled: false,
                config: GpuOcclusionConfig::default(),
            }
        }
    }

    #[inline]
    pub(super) fn is_enabled(&self) -> bool {
        #[cfg(feature = "compute")]
        {
            self.enabled && self.supported
        }
        #[cfg(not(feature = "compute"))]
        {
            let _ = self.enabled;
            false
        }
    }

    #[cfg(feature = "compute")]
    pub(super) fn ensure_culler(
        &mut self,
        device: &wgpu::Device,
    ) -> Option<&mut GpuInstanceCuller> {
        if !self.enabled || !self.supported {
            return None;
        }
        if self.culler.is_none() {
            self.culler = GpuInstanceCuller::try_new(device);
            if self.culler.is_none() {
                self.supported = false;
                self.enabled = false;
            }
        }
        self.culler.as_mut()
    }
}

impl Renderer {
    /// Enables or disables GPU-driven compute frustum and hierarchical-Z (`Hi-Z`) indirect
    /// instance culling for [`relic_core::InstancedMesh`] and [`relic_core::BatchedMesh`] batches.
    ///
    /// Defaults to `true` when compiled with `--features compute` on a device satisfying
    /// `supports_compute`, and gracefully remains `false` (falling back to SIMD CPU
    /// frustum culling) on default non-compute builds, downlevel non-compute adapters, or when
    /// disabled with `set_gpu_culling(false)`.
    pub fn set_gpu_culling(&mut self, enabled: bool) {
        self.gpu_cull.config.enabled = enabled;
        #[cfg(feature = "compute")]
        {
            let next = enabled && self.gpu_cull.supported;
            if self.gpu_cull.enabled != next {
                self.gpu_cull.enabled = next;
                self.opaque_bundle.invalidate();
                if !next && let Some(culler) = self.gpu_cull.culler.as_mut() {
                    culler.reset_history();
                }
            }
        }
        #[cfg(not(feature = "compute"))]
        {
            self.gpu_cull.enabled = false;
        }
    }

    /// Whether GPU-driven compute frustum and Hi-Z indirect instance culling is currently active
    /// on this renderer (see [`Self::set_gpu_culling`]).
    #[inline]
    pub fn gpu_culling(&self) -> bool {
        self.gpu_cull.is_enabled()
    }

    /// Reads back the most recent GPU indirect instance counts and compacted visible slot indices
    /// for the [`relic_core::InstancedMesh`] attached to `node` (intended for GPU regression tests;
    /// normal rendering performs zero CPU readbacks).
    #[cfg(feature = "compute")]
    pub fn read_instanced_gpu_cull(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        node: relic_core::NodeId,
    ) -> Result<Option<(GpuCullReadback, Vec<u32>)>, crate::RenderError> {
        let Some(culler) = self.gpu_cull.culler.as_ref() else {
            return Ok(None);
        };
        culler.read_batch_counts_and_indices(
            device,
            queue,
            GeoKey::Instanced(self.last_scene_id, node),
        )
    }

    /// Active [`crate::HiZPyramid`] owned by the GPU instance culler, when `--features compute`
    /// and [`Self::gpu_culling`] are enabled.
    #[cfg(feature = "compute")]
    #[inline]
    pub fn hiz_pyramid(&self) -> Option<&crate::HiZPyramid> {
        self.gpu_cull
            .culler
            .as_ref()
            .filter(|_| self.gpu_cull.enabled)
            .map(|c| &c.hiz)
    }

    #[inline]
    pub(super) fn use_gpu_cull_for_view(&self, target_size: Option<[u32; 2]>) -> bool {
        target_size.is_some() && self.offscreen.pass.is_none() && self.gpu_cull.is_enabled()
    }

    /// Whether retained instances of a view are culled and drawn by the GPU.
    ///
    /// In stereo the GPU has something to add only with the depth pre-pass: that is what it tests
    /// occlusion against. Without it all that is left is the frustum of both eyes, which the CPU
    /// tests as exactly, and what a tile-based headset GPU gets for it are extra compute passes and
    /// draws whose instance counts are written by another pass of the same frame. On an Adreno 740
    /// those draws showed nothing, so without the pre-pass stereo draws its instances directly.
    #[inline]
    pub(super) fn use_gpu_cull_for_instances(
        &self,
        target_size: Option<[u32; 2]>,
        stereo: bool,
    ) -> bool {
        self.use_gpu_cull_for_view(target_size) && (!stereo || self.depth_prepass)
    }

    pub(super) fn begin_gpu_cull_view(&mut self, target_size: Option<[u32; 2]>) {
        #[cfg(feature = "compute")]
        if self.use_gpu_cull_for_view(target_size)
            && let Some(culler) = self.gpu_cull.culler.as_mut()
        {
            culler.begin_view();
        }
        #[cfg(not(feature = "compute"))]
        let _ = target_size;
    }

    pub(super) fn evict_stale_gpu_cull(&mut self) {
        #[cfg(feature = "compute")]
        if let Some(culler) = self.gpu_cull.culler.as_mut() {
            culler.evict_stale(&self.batches);
        }
    }

    pub(super) fn release_gpu_cull_transient_targets(&mut self) {
        #[cfg(feature = "compute")]
        if let Some(culler) = self.gpu_cull.culler.as_mut() {
            culler.reset_history();
        }
    }

    /// Synchronizes `part` into its persistent GPU local-instance buffer and queues GPU transform
    /// composition (`cs_sync_retained`) while keeping [`Renderer::instanced`] shadow/upload state
    /// coherent across offscreen mirror views and CPU/GPU toggles.
    #[cfg(feature = "compute")]
    pub(super) fn sync_instanced_gpu(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        part: &Part<'_>,
        world: Mat4,
        solid_opaque: bool,
        frame: u64,
    ) -> (BatchId, Option<Aabb>) {
        if !self.gpu_cull.enabled || !self.gpu_cull.supported {
            return self.sync_instanced(device, queue, part, world, frame);
        }
        if self.gpu_cull.culler.is_none() && self.gpu_cull.ensure_culler(device).is_none() {
            return self.sync_instanced(device, queue, part, world, frame);
        }
        let mesh = part.instances;
        let geometry = mesh.geometry;
        let geo = GeoKey::of(geometry);
        let key = part.key;
        let index = mesh.index;
        let count = mesh.count();
        let previous = self.instanced.states.get(&key);
        if previous.is_some_and(|s| s.geometry != geo)
            || self.batches.get(&key).is_some_and(|b| b.geo_key != geo)
        {
            self.batches.remove(&key);
        }

        let mesh_shared = &self.mesh_shared;
        let batch = self.batches.get_or_insert_with(key, || {
            let base = base_mesh(geometry);
            GeoBatch::new(
                InstancedMeshPass::with_shared(device, Arc::clone(mesh_shared), &base, count),
                geo,
                base,
                geo == GeoKey::Box,
                frame,
            )
        });
        let batch_id = batch.id;
        batch.last_used = frame;
        if batch.order == usize::MAX {
            batch.order = self.batch_order.len();
            self.batch_order.push(batch_id);
        }
        let reallocated = batch.pass.retain_instances(device, count);
        let index_count = batch.pass.index_count();
        let retained_buf = batch.pass.instance_buffer().clone();

        let current = InstancedState {
            index_id: index.id(),
            version: mesh.version,
            geometry: geo,
            world,
            material: *part.material,
            receive_shadow: part.receive_shadow,
            world_aabb: None,
        };
        let retained_plan = plan_sync(previous, &current, reallocated);

        let Some(culler) = self.gpu_cull.ensure_culler(device) else {
            return self.sync_instanced(device, queue, part, world, frame);
        };
        let (world_aabb, gpu_uploaded, had_gpu_prev) = culler.sync_batch(
            device,
            queue,
            key,
            geo,
            index,
            mesh.matrices,
            mesh.colors,
            mesh.version,
            world,
            part.material,
            part.receive_shadow,
            part.frustum_culled,
            solid_opaque,
            base_scale(geometry),
            geometry.local_aabb(),
            index_count,
            &retained_buf,
            if retained_plan == Sync::Everything {
                RetainedInstances::Outdated
            } else {
                RetainedInstances::Current
            },
            frame,
        );

        if retained_plan != Sync::Nothing {
            if previous.is_some() || had_gpu_prev {
                self.motion.note_change();
            }
            self.stats.uploaded_instances += gpu_uploaded;
            self.instanced.states.insert(
                key,
                InstancedState {
                    world_aabb,
                    ..current
                },
            );
        }
        (batch_id, world_aabb)
    }

    #[cfg(feature = "compute")]
    #[inline]
    pub(super) fn gpu_culled_batch(&self, key: &GeoKey) -> Option<&GpuCulledBatch> {
        self.gpu_cull.culler.as_ref()?.batch(key)
    }

    #[cfg(feature = "compute")]
    fn compute_gpu_cull_scene_sig(&self) -> u64 {
        let mut h = DeterministicHasher::default();
        h.mix_u64(self.opaque_draws.len() as u64);
        for draw in &self.opaque_draws {
            draw.key.hash(&mut h);
            h.write_bool(draw.solid);
            draw.gpu_indirect.hash(&mut h);
            h.write_bool(draw.pipeline.double_sided);
            if !matches!(draw.gpu_indirect, GpuIndirectKind::RetainedCompacted) {
                h.mix_u64(u64::from(draw.range.start));
                h.mix_u64(u64::from(draw.range.end));
                if let Some(batch) = self.batches.get_id(draw.batch_id) {
                    h.mix_u64(batch.pass.instance_content_generation());
                }
            }
        }
        h.finish()
    }

    /// Pre-configures two-phase indirect buffers on active GPU-culled batches before
    /// [`Renderer::prepare_opaque_bundle`] computes its signature.
    pub(super) fn prepare_gpu_cull_for_bundle(
        &mut self,
        device: &wgpu::Device,
        camera: &Camera,
        right_camera: Option<&Camera>,
        target_size: Option<[u32; 2]>,
    ) {
        #[cfg(feature = "compute")]
        {
            let Some([w, h]) = target_size else {
                return;
            };
            if !self.use_gpu_cull_for_view(target_size) {
                return;
            }
            if !self
                .gpu_cull
                .culler
                .as_ref()
                .is_some_and(GpuInstanceCuller::has_camera_drawn_batches)
            {
                return;
            }
            let any_solid = self.has_solid_opaque_draws();
            let depth_prepass = self.depth_prepass;
            let scene_sig = self.compute_gpu_cull_scene_sig();
            let Some(culler) = self.gpu_cull.culler.as_mut() else {
                return;
            };
            culler.set_cur_scene_sig(scene_sig);
            let dims = (w.max(1), h.max(1));
            let cameras = CullCameras {
                primary: camera,
                secondary: right_camera,
            };
            if depth_prepass && any_solid && culler.can_reuse_static(cameras, dims) {
                return;
            }
            let two_phase = depth_prepass && any_solid && culler.prior_hiz_valid(cameras, dims);
            if two_phase {
                if culler.whole_draws.has_solid_draws() {
                    culler.whole_draws.two_phase_solid_this_frame = true;
                }
                for draw in &self.opaque_draws[..self.solid_opaque_count] {
                    match draw.gpu_indirect {
                        GpuIndirectKind::Direct => {}
                        GpuIndirectKind::RetainedCompacted => {
                            if let Some(b) = culler.batch_mut_for_bundle(&draw.key, device) {
                                let _ = b;
                            }
                        }
                        GpuIndirectKind::AutoBatchCompacted(slot) => {
                            if let Some(s) = culler.auto_batches.slot_mut_for_bundle(slot, device) {
                                let _ = s;
                            }
                        }
                        GpuIndirectKind::WholeDrawIndirect(_) => {}
                    }
                }
            }
        }
        #[cfg(not(feature = "compute"))]
        {
            let _ = (device, camera, right_camera, target_size);
        }
    }

    pub(super) fn encode_gpu_cull_syncs(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
    ) {
        #[cfg(feature = "compute")]
        if self.offscreen.pass.is_none()
            && self.gpu_cull.enabled
            && let Some(culler) = self.gpu_cull.culler.as_mut()
        {
            let timer = self.gpu_timer.as_ref().map(GpuTimer::passes);
            culler.encode_pending_syncs(device, queue, encoder, &self.batches, timer);
        }
        #[cfg(not(feature = "compute"))]
        {
            let _ = (device, queue, encoder);
        }
    }

    /// Executes GPU compute culling (1-phase or 2-phase disocclusion-safe Hi-Z), depth pre-pass,
    /// and [`crate::HiZPyramid`] construction for the prepared frame, returning `true` when the
    /// target's depth attachment was populated by the depth pre-pass.
    pub(super) fn encode_cull_and_depth_prepass(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        camera: &Camera,
        target: &OffscreenTarget,
    ) -> bool {
        #[cfg(feature = "compute")]
        if self.offscreen.pass.is_none()
            && (self.gpu_cull.is_enabled() || self.bindless_opaque.needs_gpu_cull_encode())
        {
            return self
                .encode_gpu_cull_and_depth_prepass_compute(device, queue, encoder, camera, target);
        }
        #[cfg(not(feature = "compute"))]
        {
            let _ = (device, queue, camera);
        }
        self.encode_depth_prepass(encoder, target)
    }

    #[cfg(feature = "compute")]
    fn encode_gpu_cull_and_depth_prepass_compute(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        camera: &Camera,
        target: &OffscreenTarget,
    ) -> bool {
        let has_depth = target.has_depth();
        let any_solid = self.has_solid_opaque_draws();
        let (w, h, samples) = (target.width(), target.height(), target.samples());

        let has_gpu_batches = self
            .gpu_cull
            .culler
            .as_ref()
            .is_some_and(GpuInstanceCuller::has_camera_drawn_batches);

        // No GPU-culled batches/draws in view: run GPU-driven bindless culler if queued, or
        // standard depth prepass without allocating or dispatching a full-screen Hi-Z pyramid.
        if !has_gpu_batches {
            if let Some(culler) = self.gpu_cull.culler.as_mut() {
                culler.reset_history();
            }
            if self.bindless_opaque.needs_gpu_cull_encode() {
                return self.encode_bindless_only_cull_and_depth_prepass(
                    device, queue, encoder, camera, target,
                );
            }
            return self.encode_depth_prepass(encoder, target);
        }

        if self.bindless_opaque.needs_gpu_cull_encode() {
            let b_cfg = self.bindless_opaque.gpu_driven.config();
            let b_cam = self
                .bindless_opaque
                .gpu_driven
                .culler
                .as_mut()
                .map_or(*camera, |c| c.resolve_cull_camera(camera));
            if b_cfg.freeze_cull_camera
                && b_cfg.hiz_occlusion
                && has_depth
                && self.depth_prepass
                && self.bindless_opaque.gpu_driven.frozen_hiz_key != Some((b_cam, w, h))
            {
                self.capture_frozen_occluder_hiz(device, queue, encoder, &b_cam, target);
            }
        }

        let cameras = CullCameras::monocular(camera);

        // Depth prepass off or color-only target: run 1-phase GPU frustum culling.
        if !self.depth_prepass || !has_depth || !any_solid {
            let timer = self.gpu_timer.as_ref().map(GpuTimer::passes);
            if let Some(culler) = self.gpu_cull.culler.as_mut() {
                culler.encode_cull_and_compact(
                    device,
                    queue,
                    encoder,
                    &self.batches,
                    cameras,
                    None,
                    GpuCullMode::SinglePhase,
                    None,
                    timer,
                );
                culler.commit_frame_static_state(false);
            }
            if self.bindless_opaque.needs_gpu_cull_encode() {
                self.bindless_opaque
                    .dispatch_cull_compute(device, queue, encoder, camera, None);
            }
            return false;
        }

        // Static converged frame: camera, viewport, regular solid occluders, and GPU-culled
        // batches/draws are all unchanged after a 2-phase settle frame, so `early_instance_buf`
        // and `indirect_args_buf` already hold the exact Hi-Z-culled survivors (0 compute passes!).
        if !self.bindless_opaque.needs_gpu_cull_encode()
            && self
                .gpu_cull
                .culler
                .as_ref()
                .is_some_and(|c| c.can_reuse_static(cameras, (w, h)))
        {
            return self.encode_depth_prepass_phase(encoder, target);
        }

        let prior_cam = self
            .gpu_cull
            .culler
            .as_ref()
            .filter(|c| c.prior_hiz_valid(cameras, (w, h)))
            .and_then(GpuInstanceCuller::prev_monocular_camera);

        if let Some(prev_cam) = prior_cam {
            let static_settle = self
                .gpu_cull
                .culler
                .as_ref()
                .is_some_and(|c| c.is_unchanged_since_prev(cameras, (w, h)));
            // Two-phase steady-state & motion-safe Hi-Z culling:
            // 1. Phase 1 tests solid batches & whole draws against `cur_frustum` + `prev_hiz`.
            {
                let timer = self.gpu_timer.as_ref().map(GpuTimer::passes);
                if let Some(culler) = self.gpu_cull.culler.as_mut() {
                    culler.encode_cull_and_compact(
                        device,
                        queue,
                        encoder,
                        &self.batches,
                        cameras,
                        Some(HiZCameras {
                            primary: &prev_cam,
                            secondary: None,
                            require_inside_screen: true,
                        }),
                        GpuCullMode::TwoPhaseEarly,
                        Some(true),
                        timer,
                    );
                }
            }
            // 2. Single Early depth prepass (`Clear(1.0)`): direct solid meshes + Phase-1 survivors.
            let prepass_ran = self.encode_depth_prepass_phase(encoder, target);
            // 3. Build current-frame Hi-Z pyramid from Early depth prepass.
            if let (Some(depth_view), Some(culler)) =
                (target.depth_view(), self.gpu_cull.culler.as_mut())
            {
                let ts = sub_compute_pass_writes(
                    self.gpu_timer.as_ref().map(GpuTimer::passes),
                    "hiz pyramid",
                    "hiz:early",
                );
                culler.build_hiz_from_depth(
                    device, queue, encoder, depth_view, w, h, samples, camera, ts,
                );
            }
            if self.bindless_opaque.needs_gpu_cull_encode() {
                let ext_hiz = self.gpu_cull.culler.as_ref().map(|c| &c.hiz);
                self.bindless_opaque
                    .dispatch_cull_compute(device, queue, encoder, camera, ext_hiz);
                if let Some(mut pass) = target.begin_depth_prepass_load(encoder) {
                    self.draw_bindless_depth_prepass(&mut pass);
                }
            }
            // 4. Phase 2 tests Phase-1-occluded candidates against `cur_hiz` for immediate
            //    disocclusion (drawn with `OpaqueColorMode::Solid` depth-write directly in the
            //    main color pass), and culls any non-solid batches/draws against `cur_hiz`.
            {
                let timer = self.gpu_timer.as_ref().map(GpuTimer::passes);
                let cur_hiz = Some(HiZCameras {
                    primary: camera,
                    secondary: None,
                    require_inside_screen: false,
                });
                if let Some(culler) = self.gpu_cull.culler.as_mut() {
                    culler.encode_cull_and_compact(
                        device,
                        queue,
                        encoder,
                        &self.batches,
                        cameras,
                        cur_hiz,
                        GpuCullMode::TwoPhaseLate,
                        Some(true),
                        timer,
                    );
                    if culler.has_active_nonsolid_batches() {
                        culler.encode_cull_and_compact(
                            device,
                            queue,
                            encoder,
                            &self.batches,
                            cameras,
                            cur_hiz,
                            GpuCullMode::SinglePhase,
                            Some(false),
                            timer,
                        );
                    }
                    culler.commit_frame_static_state(static_settle);
                }
            }
            return prepass_ran;
        }

        // Frame 0 / resize / camera cut (no prior-frame Hi-Z):
        let has_regular_solid = self
            .solid_opaque_draws()
            .iter()
            .any(|d| !d.is_gpu_indirect() && !d.bindless_collapsed);
        if has_regular_solid {
            // 1. Rasterize direct solid meshes (foreground walls, terrain, buildings) into depth first.
            let prepass_ran = self.encode_regular_solid_depth_prepass(encoder, target);
            // 2. Build `cur_hiz` from those static occluders so even Frame 0 occludes behind walls!
            if let (Some(depth_view), Some(culler)) =
                (target.depth_view(), self.gpu_cull.culler.as_mut())
            {
                let ts = sub_compute_pass_writes(
                    self.gpu_timer.as_ref().map(GpuTimer::passes),
                    "hiz pyramid",
                    "hiz:early",
                );
                culler.build_hiz_from_depth(
                    device, queue, encoder, depth_view, w, h, samples, camera, ts,
                );
            }
            // 3. Single-phase GPU frustum + `cur_hiz` cull for all active indirect batches/draws.
            let mut has_solid_gpu = false;
            {
                let timer = self.gpu_timer.as_ref().map(GpuTimer::passes);
                if let Some(culler) = self.gpu_cull.culler.as_mut() {
                    culler.encode_cull_and_compact(
                        device,
                        queue,
                        encoder,
                        &self.batches,
                        cameras,
                        Some(HiZCameras {
                            primary: camera,
                            secondary: None,
                            require_inside_screen: false,
                        }),
                        GpuCullMode::SinglePhase,
                        None,
                        timer,
                    );
                    has_solid_gpu = culler.has_active_solid_batches();
                }
            }
            // 4. Stamp surviving solid indirect draws into depth (`LoadOp::Load`) and refresh
            //    `cur_hiz` so Frame 1 also self-occludes among indirect props.
            let has_bindless_gpu = self.bindless_opaque.needs_gpu_cull_encode();
            if has_bindless_gpu {
                let ext_hiz = self.gpu_cull.culler.as_ref().map(|c| &c.hiz);
                self.bindless_opaque
                    .dispatch_cull_compute(device, queue, encoder, camera, ext_hiz);
            }
            if has_solid_gpu || has_bindless_gpu {
                self.encode_indirect_only_depth_prepass_load(encoder, target);
                if let (Some(depth_view), Some(culler)) =
                    (target.depth_view(), self.gpu_cull.culler.as_mut())
                {
                    let ts = sub_compute_pass_writes(
                        self.gpu_timer.as_ref().map(GpuTimer::passes),
                        "hiz pyramid",
                        "hiz:refresh",
                    );
                    culler.build_hiz_from_depth(
                        device, queue, encoder, depth_view, w, h, samples, camera, ts,
                    );
                }
            }
            if let Some(culler) = self.gpu_cull.culler.as_mut() {
                culler.commit_frame_static_state(false);
            }
            prepass_ran
        } else {
            // Only indirect batches exist on Frame 0: single-phase GPU frustum cull -> depth
            // prepass -> build Hi-Z for Frame 1+.
            {
                let timer = self.gpu_timer.as_ref().map(GpuTimer::passes);
                if let Some(culler) = self.gpu_cull.culler.as_mut() {
                    culler.encode_cull_and_compact(
                        device,
                        queue,
                        encoder,
                        &self.batches,
                        cameras,
                        None,
                        GpuCullMode::SinglePhase,
                        None,
                        timer,
                    );
                }
            }
            let prepass_ran = self.encode_depth_prepass_phase(encoder, target);
            if prepass_ran
                && let (Some(depth_view), Some(culler)) =
                    (target.depth_view(), self.gpu_cull.culler.as_mut())
            {
                let ts = sub_compute_pass_writes(
                    self.gpu_timer.as_ref().map(GpuTimer::passes),
                    "hiz pyramid",
                    "hiz:early",
                );
                culler.build_hiz_from_depth(
                    device, queue, encoder, depth_view, w, h, samples, camera, ts,
                );
            }
            if let Some(culler) = self.gpu_cull.culler.as_mut() {
                culler.commit_frame_static_state(false);
            }
            if self.bindless_opaque.needs_gpu_cull_encode() {
                let ext_hiz = self.gpu_cull.culler.as_ref().map(|c| &c.hiz);
                self.bindless_opaque
                    .dispatch_cull_compute(device, queue, encoder, camera, ext_hiz);
                if let Some(mut pass) = target.begin_depth_prepass_load(encoder) {
                    self.draw_bindless_depth_prepass(&mut pass);
                }
            }
            prepass_ran
        }
    }

    #[cfg(feature = "compute")]
    fn encode_depth_prepass_phase(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        target: &OffscreenTarget,
    ) -> bool {
        let timestamps = self.pass_timestamps("depth prepass");
        let Some(mut pass) = target.begin_depth_prepass(encoder, timestamps) else {
            return false;
        };
        pass.set_bind_group(0, &self.depth_camera_bg, &[]);
        let mut active_double_sided: Option<bool> = None;
        let mut active_batch_ptr = 0usize;
        for draw in self.solid_opaque_draws() {
            if draw.bindless_collapsed {
                continue;
            }
            let Some(batch) = self.batches.get_id(draw.batch_id) else {
                continue;
            };
            let ds = draw.pipeline.double_sided;
            if active_double_sided != Some(ds) {
                pass.set_pipeline(self.mesh_shared.depth_pipeline(ds));
                active_double_sided = Some(ds);
            }
            match draw.gpu_indirect {
                GpuIndirectKind::Direct => {
                    batch.pass.draw_depth_prepass_tracked(
                        &mut pass,
                        draw.range.clone(),
                        &mut active_batch_ptr,
                    );
                }
                GpuIndirectKind::RetainedCompacted => {
                    if let Some(cull_batch) = self.gpu_culled_batch(&draw.key) {
                        batch.pass.draw_depth_prepass_indirect(
                            &mut pass,
                            &cull_batch.early_instance_buf,
                            &cull_batch.indirect_args_buf,
                            EARLY_INDIRECT_OFFSET,
                            &mut active_batch_ptr,
                        );
                    }
                }
                GpuIndirectKind::AutoBatchCompacted(slot) => {
                    if let Some(auto_slot) = self
                        .gpu_cull
                        .culler
                        .as_ref()
                        .and_then(|c| c.auto_batches.slot(slot))
                    {
                        batch.pass.draw_depth_prepass_indirect(
                            &mut pass,
                            &auto_slot.early_instance_buf,
                            &auto_slot.indirect_args_buf,
                            EARLY_INDIRECT_OFFSET,
                            &mut active_batch_ptr,
                        );
                    }
                }
                GpuIndirectKind::WholeDrawIndirect(slot) => {
                    if let Some(culler) = self.gpu_cull.culler.as_ref() {
                        let (early_off, _) = self.whole_draw_indirect_offsets(slot, true);
                        batch.pass.draw_depth_prepass_indirect_slice(
                            &mut pass,
                            draw.range.clone(),
                            &culler.whole_draws.indirect_args_buf,
                            early_off,
                            &mut active_batch_ptr,
                        );
                    }
                }
            }
        }
        if !self.bindless_opaque.needs_gpu_cull_encode() {
            self.draw_bindless_depth_prepass(&mut pass);
        }
        true
    }

    #[cfg(feature = "compute")]
    fn encode_regular_solid_depth_prepass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        target: &OffscreenTarget,
    ) -> bool {
        let timestamps = self.pass_timestamps("depth prepass");
        let Some(mut pass) = target.begin_depth_prepass(encoder, timestamps) else {
            return false;
        };
        pass.set_bind_group(0, &self.depth_camera_bg, &[]);
        let mut active_double_sided: Option<bool> = None;
        let mut active_batch_ptr = 0usize;
        for draw in self.solid_opaque_draws() {
            if draw.is_gpu_indirect() || draw.bindless_collapsed {
                continue;
            }
            let Some(batch) = self.batches.get_id(draw.batch_id) else {
                continue;
            };
            let ds = draw.pipeline.double_sided;
            if active_double_sided != Some(ds) {
                pass.set_pipeline(self.mesh_shared.depth_pipeline(ds));
                active_double_sided = Some(ds);
            }
            batch.pass.draw_depth_prepass_tracked(
                &mut pass,
                draw.range.clone(),
                &mut active_batch_ptr,
            );
        }
        if !self.bindless_opaque.needs_gpu_cull_encode() {
            self.draw_bindless_depth_prepass(&mut pass);
        }
        true
    }

    #[cfg(feature = "compute")]
    fn encode_indirect_only_depth_prepass_load(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        target: &OffscreenTarget,
    ) {
        let Some(mut pass) = target.begin_depth_prepass_load(encoder) else {
            return;
        };
        pass.set_bind_group(0, &self.depth_camera_bg, &[]);
        let mut active_double_sided: Option<bool> = None;
        let mut active_batch_ptr = 0usize;
        for draw in self.solid_opaque_draws() {
            if !draw.is_gpu_indirect() {
                continue;
            }
            let Some(batch) = self.batches.get_id(draw.batch_id) else {
                continue;
            };
            let ds = draw.pipeline.double_sided;
            if active_double_sided != Some(ds) {
                pass.set_pipeline(self.mesh_shared.depth_pipeline(ds));
                active_double_sided = Some(ds);
            }
            match draw.gpu_indirect {
                GpuIndirectKind::Direct => {}
                GpuIndirectKind::RetainedCompacted => {
                    if let Some(cull_batch) = self.gpu_culled_batch(&draw.key) {
                        batch.pass.draw_depth_prepass_indirect(
                            &mut pass,
                            &cull_batch.early_instance_buf,
                            &cull_batch.indirect_args_buf,
                            EARLY_INDIRECT_OFFSET,
                            &mut active_batch_ptr,
                        );
                    }
                }
                GpuIndirectKind::AutoBatchCompacted(slot) => {
                    if let Some(auto_slot) = self
                        .gpu_cull
                        .culler
                        .as_ref()
                        .and_then(|c| c.auto_batches.slot(slot))
                    {
                        batch.pass.draw_depth_prepass_indirect(
                            &mut pass,
                            &auto_slot.early_instance_buf,
                            &auto_slot.indirect_args_buf,
                            EARLY_INDIRECT_OFFSET,
                            &mut active_batch_ptr,
                        );
                    }
                }
                GpuIndirectKind::WholeDrawIndirect(slot) => {
                    if let Some(culler) = self.gpu_cull.culler.as_ref() {
                        let (early_off, _) = self.whole_draw_indirect_offsets(slot, true);
                        batch.pass.draw_depth_prepass_indirect_slice(
                            &mut pass,
                            draw.range.clone(),
                            &culler.whole_draws.indirect_args_buf,
                            early_off,
                            &mut active_batch_ptr,
                        );
                    }
                }
            }
        }
        if self.bindless_opaque.is_gpu_driven_this_view() {
            self.draw_bindless_depth_prepass(&mut pass);
        }
    }

    #[cfg(feature = "compute")]
    pub(super) fn draw_gpu_indirect_mesh_with_state<'a, E: crate::mesh::MeshDrawEncoder<'a>>(
        &'a self,
        pass: &mut E,
        draw: &MeshDraw,
        mode: crate::mesh::MeshColorMode,
        state: &mut crate::mesh::ActiveMeshDrawState,
    ) {
        let Some(batch) = self.batches.get_id(draw.batch_id) else {
            return;
        };
        let Some(culler) = self.gpu_cull.culler.as_ref() else {
            return;
        };
        let scene_bg = batch
            .uses_shared_scene_bg
            .then(|| self.shared_lit_scene.bind_group())
            .flatten();
        let material_bg = self.material_bgs.get(draw.tex);
        let detail_bg = self.detail_bind_group(draw.tex);

        match draw.gpu_indirect {
            GpuIndirectKind::Direct => {}
            GpuIndirectKind::RetainedCompacted => {
                let Some(cull_batch) = culler.batch(&draw.key) else {
                    return;
                };
                let late_buf = cull_batch
                    .two_phase_this_frame
                    .then_some(cull_batch.late_instance_buf.as_ref())
                    .flatten();
                batch.pass.draw_detailed_indirect_with_state(
                    pass,
                    draw.pipeline,
                    mode,
                    scene_bg,
                    material_bg,
                    detail_bg,
                    &cull_batch.early_instance_buf,
                    late_buf,
                    &cull_batch.indirect_args_buf,
                    EARLY_INDIRECT_OFFSET,
                    LATE_INDIRECT_OFFSET,
                    state,
                );
            }
            GpuIndirectKind::AutoBatchCompacted(slot) => {
                let Some(auto_slot) = culler.auto_batches.slot(slot) else {
                    return;
                };
                let late_buf = auto_slot
                    .two_phase_this_frame
                    .then_some(auto_slot.late_instance_buf.as_ref())
                    .flatten();
                batch.pass.draw_detailed_indirect_with_state(
                    pass,
                    draw.pipeline,
                    mode,
                    scene_bg,
                    material_bg,
                    detail_bg,
                    &auto_slot.early_instance_buf,
                    late_buf,
                    &auto_slot.indirect_args_buf,
                    EARLY_INDIRECT_OFFSET,
                    LATE_INDIRECT_OFFSET,
                    state,
                );
            }
            GpuIndirectKind::WholeDrawIndirect(slot) => {
                let (early_off, late_off) = self.whole_draw_indirect_offsets(slot, draw.solid);
                batch.pass.draw_detailed_indirect_slice_with_state(
                    pass,
                    draw.pipeline,
                    mode,
                    scene_bg,
                    material_bg,
                    detail_bg,
                    draw.range.clone(),
                    &culler.whole_draws.indirect_args_buf,
                    early_off,
                    late_off,
                    state,
                );
            }
        }
    }
}
