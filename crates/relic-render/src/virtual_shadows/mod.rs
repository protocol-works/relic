//! Demand-paged toroidal clipmap Virtual Shadow Maps ([`VirtualShadowPass`],
//! [`VirtualShadowStats`], `--features virtual-shadows`).
//!
//! Replaces fixed-cascade directional shadow maps with `2..=6` concentric world-anchored virtual
//! clipmap rings (`pages_per_clipmap²` pages of `128 × 128` texels per ring, e.g. `1024 × 1024`
//! virtual texels per level) backed by a single physical `Depth32Float` tile pool (`128 × 128`
//! physical tiles):
//! - **Static-Page Caching & Toroidal Scrolling**: virtual pages stay anchored to fixed light-space
//!   world coordinates, so static casters render once and cost `0` shadow draws on steady frames,
//!   camera movement scrolls clipmaps toroidally (invalidating only newly exposed border pages),
//!   and moving dynamic casters selectively invalidate only the pages overlapping their previous
//!   and current light-space AABBs.
//! - **Demand Page Marking**: marks only virtual pages visible from the active camera (combining
//!   WebGPU compute depth-buffer page marking under `--features compute` with exact CPU frustum +
//!   receiver-AABB demand marking fallback when `!supports_compute`).
//! - **Seamless PCF & Debug Visualization**: 4-texel physical tile guard bands eliminate cross-page
//!   PCF border artifacts with a single page-table lookup per fragment, continuous footprint + ring
//!   edge cross-fading eliminates cascade seams, and `debug_pages` overlays a live clipmap-level
//!   and cache-hit vs. dirty-render visualization.

pub(crate) mod demand;
pub(crate) mod page_table;
pub(crate) mod raster;
pub mod wgsl;

use bytemuck::Zeroable;
use glam::{Mat4, Vec2, Vec3};
use relic_core::{Aabb, Camera, Frustum, MAX_VSM_CLIPMAP_LEVELS, VirtualShadowConfig};
use wgpu::util::DeviceExt;

use crate::renderer::{BatchArena, BatchId, MatTexId, MaterialBindCache};
use crate::shadow::{GpuShadowSlot, ShadowTile};
#[cfg(feature = "compute")]
use crate::target::OffscreenTarget;
use crate::upload::BufferUploader;

use demand::{DemandBitmask, cameras_coherent_for_gpu_demand, mark_visible_pages_cpu};
pub use page_table::VirtualShadowStats;
use page_table::{
    CasterSnapshot, ClipmapRing, DirtyPageJob, LightFrame, VirtualPageTable,
    camera_pixel_footprint_scales, physical_pool_grid,
};
use raster::{PreparedDirtyPage, VsmBatchDraw, VsmPoolRasterizer};
pub use wgsl::{
    GpuVsmClipmap, MAX_VSM_TOTAL_VIRTUAL_PAGES, VSM_PAGE_RENDERED_THIS_FRAME_BIT,
    VSM_PAGE_RESIDENT_BIT, VSM_PAGE_TABLE_VEC4S, VSM_SHADOW_SLOT_SENTINEL, VSM_UNIFORM_BINDING,
    VsmUniforms, pack_vsm_page_entry,
};

/// One materialized shadow-caster instance ready for per-dirty-page 2D light-space culling.
#[derive(Clone, Copy, Debug)]
pub(crate) struct MaterializedVsmCaster {
    pub(crate) batch_id: BatchId,
    pub(crate) batch_order: u32,
    pub(crate) inst_idx: u32,
    pub(crate) cutout: Option<(MatTexId, bool)>,
    pub(crate) light_rect: [f32; 4],
}

/// Demand-paged clipmap Virtual Shadow Map pass (`--features virtual-shadows`).
///
/// Requires only [`wgpu::Features::empty()`] and [`wgpu::Limits::downlevel_defaults()`] (`16`
/// sampled textures, `16 KiB` uniform buffer bindings, `2048 × 2048` max 2D texture dimension).
#[derive(Debug)]
pub struct VirtualShadowPass {
    table: VirtualPageTable,
    raster: VsmPoolRasterizer,
    uniform_buf: wgpu::Buffer,
    #[cfg(feature = "compute")]
    gpu_demand: Option<demand::GpuDepthDemandMarker>,
    cpu_demand: DemandBitmask,
    effective_demand: DemandBitmask,
    rings: Vec<ClipmapRing>,
    dirty_jobs: Vec<DirtyPageJob>,
    prepared_dirty_pages: Vec<PreparedDirtyPage>,
    pending_uniforms: Option<VsmUniforms>,
    last_light_frame: Option<LightFrame>,
    active_this_frame: bool,
    cohosting_spot_shadows: bool,
    stats: VirtualShadowStats,
}

impl VirtualShadowPass {
    /// Compiles the depth-only, alpha-cutout, and scissor-clear virtual shadow pipelines (plus the
    /// optional WebGPU compute depth-buffer demand page marker when `--features compute` and
    /// `supports_compute` are available), deferring physical `Depth32Float` pool allocation until
    /// the first active frame.
    pub fn new(device: &wgpu::Device) -> Self {
        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-vsm-uniforms"),
            contents: bytemuck::bytes_of(&VsmUniforms::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        Self {
            table: VirtualPageTable::default(),
            raster: VsmPoolRasterizer::new(device),
            uniform_buf,
            #[cfg(feature = "compute")]
            gpu_demand: demand::GpuDepthDemandMarker::try_new(device),
            cpu_demand: DemandBitmask::default(),
            effective_demand: DemandBitmask::default(),
            rings: Vec::with_capacity(MAX_VSM_CLIPMAP_LEVELS as usize),
            dirty_jobs: Vec::new(),
            prepared_dirty_pages: Vec::new(),
            pending_uniforms: None,
            last_light_frame: None,
            active_this_frame: false,
            cohosting_spot_shadows: false,
            stats: VirtualShadowStats::default(),
        }
    }

    /// Telemetry from the most recently prepared frame.
    #[inline]
    pub fn stats(&self) -> VirtualShadowStats {
        self.stats
    }

    /// Whether Virtual Shadow Maps were active on the most recently prepared frame.
    #[inline]
    pub fn is_active(&self) -> bool {
        self.active_this_frame
    }

    /// Whether the physical `Depth32Float` page pool texture is currently resident on the GPU.
    #[inline]
    pub fn has_pool(&self) -> bool {
        self.raster.has_pool()
    }

    /// Releases the physical `Depth32Float` page pool texture while keeping compiled shadow and
    /// demand-marking pipelines warm.
    pub fn release_pool(&mut self) {
        self.raster.release_pool();
        self.table.invalidate_all();
        #[cfg(feature = "compute")]
        if let Some(gd) = &mut self.gpu_demand {
            gd.reset();
        }
    }

    /// Forces all cached physical shadow pages to invalidate and re-render on the next frame.
    pub fn invalidate(&mut self) {
        self.table.invalidate_all();
    }

    /// Selectively invalidates only the cached virtual shadow pages whose light-space bounds
    /// overlap `world_aabb`, leaving all non-overlapping static pages cached.
    pub fn invalidate_world_aabb(&mut self, world_aabb: Aabb) {
        self.table.invalidate_world_aabb(world_aabb);
    }

    /// GPU uniform buffer holding [`VsmUniforms`] (`@group(0) @binding(12)`).
    #[inline]
    pub fn uniform_buffer(&self) -> &wgpu::Buffer {
        &self.uniform_buf
    }

    /// Physical `Depth32Float` page pool texture view (or `1 × 1` dummy view when unallocated).
    #[inline]
    pub fn atlas_view(&self) -> &wgpu::TextureView {
        self.raster.atlas_view()
    }

    /// Atlas pixel dimensions `(width, height)` of the currently allocated physical pool texture.
    #[inline]
    pub fn atlas_dimensions(&self) -> (u32, u32) {
        self.raster.atlas_dimensions()
    }

    /// Resets per-frame active flag at the beginning of a view; uploads `enabled = 0` when a scene
    /// turns VSM off while keeping cached state ready if re-enabled.
    pub(crate) fn deactivate_for_frame(&mut self, uploader: &mut BufferUploader<'_>) {
        if self.active_this_frame {
            self.active_this_frame = false;
            self.cohosting_spot_shadows = false;
            self.dirty_jobs.clear();
            self.prepared_dirty_pages.clear();
            self.stats = VirtualShadowStats::default();
            uploader.write_buffer(
                &self.uniform_buf,
                0,
                bytemuck::bytes_of(&VsmUniforms::zeroed()),
            );
        }
    }

    /// When a VSM scene ALSO contains `active_spot_slots > 0` shadow-casting spot or point lights,
    /// returns the sub-tile rectangle inside the lower half (`y = 1024..2048`) of the shared
    /// `2048 × 2048` `Depth32Float` texture so both VSM and spot/point shadows bind simultaneously
    /// through `@group(0) @binding(1)` within WebGPU's 16-texture downlevel limit.
    pub(crate) fn cohosted_spot_tile(slot: usize, active_spot_slots: usize) -> ShadowTile {
        let clamped = slot.min(15) as u32;
        if active_spot_slots <= 8 {
            // 4 × 2 grid of 512 × 512 square tiles in y = 1024..2048.
            let col = clamped % 4;
            let row = clamped / 4;
            ShadowTile {
                px_x: col * 512,
                px_y: 1024 + row * 512,
                px_size: 512,
                uv_offset: [col as f32 * 0.25, 0.5 + row as f32 * 0.25],
                uv_scale: 0.25,
            }
        } else {
            // 8 × 2 grid of 256 × 256 square tiles in y = 1024..1536.
            let col = clamped % 8;
            let row = clamped / 8;
            ShadowTile {
                px_x: col * 256,
                px_y: 1024 + row * 256,
                px_size: 256,
                uv_offset: [col as f32 * 0.125, 0.5 + row as f32 * 0.125],
                uv_scale: 0.125,
            }
        }
    }

    /// Builds a co-hosted [`GpuShadowSlot`] descriptor in the lower half of the shared
    /// `2048 × 2048` `Depth32Float` pool texture.
    pub(crate) fn cohosted_spot_descriptor(
        slot: usize,
        active_spot_slots: usize,
        view_proj: Mat4,
        bias: f32,
    ) -> GpuShadowSlot {
        let t = Self::cohosted_spot_tile(slot, active_spot_slots);
        GpuShadowSlot::new(view_proj, t.uv_offset, t.uv_scale, bias)
    }

    /// Builds a co-hosted octahedral point-light [`GpuShadowSlot`] descriptor in the lower half of
    /// the shared `2048 × 2048` `Depth32Float` pool texture.
    pub(crate) fn cohosted_octa_point_descriptor(
        slot: usize,
        active_spot_slots: usize,
        light_pos: Vec3,
        far: f32,
        bias: f32,
    ) -> GpuShadowSlot {
        let t = Self::cohosted_spot_tile(slot, active_spot_slots);
        GpuShadowSlot::octahedral_point(light_pos, far, t.uv_offset, t.uv_scale, bias)
    }

    /// Whether this pass is currently active and co-hosting spot/point shadow maps in `y = 1024..2048`.
    #[inline]
    pub(crate) fn is_cohosting_spot_shadows(&self) -> bool {
        self.active_this_frame && self.cohosting_spot_shadows
    }

    /// Begins a `LoadOp::Load` depth render pass over [`Self::atlas_view`] so co-hosted spot/point
    /// shadow tiles render into `y = 1024..2048` without disturbing VSM pages in `y = 0..1024`.
    pub(crate) fn begin_cohosted_spot_pass<'a>(
        &'a self,
        encoder: &'a mut wgpu::CommandEncoder,
        timestamps: Option<wgpu::RenderPassTimestampWrites<'a>>,
    ) -> wgpu::RenderPass<'a> {
        encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("relic-vsm-cohosted-spot-shadows"),
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: self.atlas_view(),
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: timestamps,
            occlusion_query_set: None,
            multiview_mask: None,
        })
    }

    /// Sets viewport and scissor for a co-hosted spot/directional shadow tile in `y = 1024..2048`.
    pub(crate) fn set_cohosted_tile_viewport(
        pass: &mut wgpu::RenderPass<'_>,
        slot: usize,
        active_spot_slots: usize,
    ) {
        let t = Self::cohosted_spot_tile(slot, active_spot_slots);
        pass.set_viewport(
            t.px_x as f32,
            t.px_y as f32,
            t.px_size as f32,
            t.px_size as f32,
            0.0,
            1.0,
        );
        pass.set_scissor_rect(t.px_x, t.px_y, t.px_size, t.px_size);
    }

    /// Sets viewport and scissor for one hemisphere (`0` or `1`) of a co-hosted octahedral point
    /// shadow tile in `y = 1024..2048`.
    pub(crate) fn set_cohosted_hemisphere_viewport(
        pass: &mut wgpu::RenderPass<'_>,
        slot: usize,
        active_spot_slots: usize,
        hemi: usize,
    ) {
        let t = Self::cohosted_spot_tile(slot, active_spot_slots);
        let half_w = (t.px_size / 2).max(1);
        let x = t.px_x + ((hemi.min(1) as u32) * half_w);
        pass.set_viewport(
            x as f32,
            t.px_y as f32,
            half_w as f32,
            t.px_size as f32,
            0.0,
            1.0,
        );
        pass.set_scissor_rect(x, t.px_y, half_w, t.px_size);
    }

    /// Step 1 of `prepare`: builds the `LightFrame`, clipmap rings, physical pool allocation,
    /// demand page mask, static-page cache lookup, and `DirtyPageJob` list (before materializing
    /// off-camera casters so off-camera casters are ONLY materialized when they overlap at least
    /// one dirty page!).
    #[expect(
        clippy::too_many_arguments,
        reason = "coordinates device, config, scene/frame IDs, directional sun, camera, viewport, cohost flag, receivers, and caster snapshots"
    )]
    pub(crate) fn begin_frame_page_table(
        &mut self,
        device: &wgpu::Device,
        raw_cfg: &VirtualShadowConfig,
        scene_id: u64,
        frame: u64,
        sun_direction: Vec3,
        camera: &Camera,
        viewport_size: [f32; 2],
        cohost_spot_shadows: bool,
        visible_receivers: &[Aabb],
        casters_unchanged_fast: bool,
        caster_snapshots: &[CasterSnapshot],
    ) -> (LightFrame, Frustum) {
        let mut cfg = raw_cfg.sanitized();
        if cohost_spot_shadows && cfg.physical_pool_pages > 128 {
            // Top 1024 px (`16 × 8 = 128` pages) holds VSM pool; bottom 1024 px holds spot/point tiles.
            cfg.physical_pool_pages = 128;
        }
        let (pool_cols, pool_rows) = physical_pool_grid(cfg.physical_pool_pages);
        let (atlas_w, atlas_h) =
            self.raster
                .ensure_pool(device, pool_cols, pool_rows, cohost_spot_shadows);

        #[cfg(feature = "compute")]
        if let Some(gd) = &mut self.gpu_demand {
            gd.poll_harvest(device);
        }

        let light_frame = LightFrame::new(sun_direction, camera, cfg.max_clipmap_half_extent());
        self.rings.clear();
        for lv in 0..cfg.clipmap_levels {
            let he = cfg.clipmap_half_extent(lv);
            let focus_world = camera.eye + camera.forward() * (he * 0.48);
            let fl = light_frame.world_to_light(focus_world);
            self.rings.push(ClipmapRing::new(
                lv,
                cfg.pages_per_clipmap,
                he,
                Vec2::new(fl.x, fl.y),
            ));
        }
        let outer_frustum = self.rings.last().map_or_else(
            || Frustum::from_camera(camera),
            |r| light_frame.outer_frustum(r),
        );

        mark_visible_pages_cpu(
            camera,
            viewport_size,
            &light_frame,
            &self.rings,
            visible_receivers,
            &mut self.cpu_demand,
        );
        self.effective_demand = self.cpu_demand;

        #[cfg(feature = "compute")]
        let gpu_demand_active = {
            let mut active = false;
            if let Some(gd) = &self.gpu_demand {
                active = true;
                if let Some((prev_cam, mut gpu_mask, prev_cpu_mask)) =
                    gd.latest_remapped_for(&self.rings)
                    && gpu_mask.count_ones() > 0
                    && cameras_coherent_for_gpu_demand(prev_cam, camera, cfg.first_clipmap_extent)
                {
                    demand::union_frustum_delta_border(
                        &self.cpu_demand,
                        &prev_cpu_mask,
                        &mut gpu_mask,
                    );
                    self.effective_demand = gpu_mask;
                }
            }
            active
        };
        #[cfg(not(feature = "compute"))]
        let gpu_demand_active = {
            let _ = cameras_coherent_for_gpu_demand(camera, camera, cfg.first_clipmap_extent);
            false
        };

        let mut page_table_words = [[0_u32; 4]; VSM_PAGE_TABLE_VEC4S];
        let mut stats = self.table.update(
            &cfg,
            scene_id,
            self.raster.pool_generation(),
            frame,
            &light_frame,
            &self.rings,
            &self.effective_demand,
            casters_unchanged_fast,
            caster_snapshots,
            &mut self.dirty_jobs,
            &mut page_table_words,
        );
        stats.gpu_demand_marking = gpu_demand_active;

        let (proj_px, ortho_px) = camera_pixel_footprint_scales(camera, viewport_size[1]);
        let mut gpu_clipmaps = [GpuVsmClipmap::zeroed(); MAX_VSM_CLIPMAP_LEVELS as usize];
        for (i, ring) in self
            .rings
            .iter()
            .enumerate()
            .take(MAX_VSM_CLIPMAP_LEVELS as usize)
        {
            gpu_clipmaps[i] = ring.to_gpu();
        }
        let depth_span = (light_frame.far - light_frame.near).max(1.0);
        let ndc_base_bias = cfg.bias * (12.0 / depth_span);
        let uniforms = VsmUniforms {
            light_space: light_frame.light_space_matrix.to_cols_array_2d(),
            camera_pos_scale: [camera.eye.x, camera.eye.y, camera.eye.z, proj_px],
            light_dir_bias: [
                light_frame.light_dir.x,
                light_frame.light_dir.y,
                light_frame.light_dir.z,
                ndc_base_bias,
            ],
            params: [
                1.0,
                cfg.pcf_radius,
                cfg.normal_bias,
                if cfg.debug_pages { 1.0 } else { 0.0 },
            ],
            pool_info: [
                cfg.clipmap_levels,
                cfg.pages_per_clipmap,
                pool_cols,
                pool_rows,
            ],
            atlas_info: [
                1.0 / (atlas_w.max(1) as f32),
                1.0 / (atlas_h.max(1) as f32),
                atlas_w as f32,
                ortho_px,
            ],
            clipmaps: gpu_clipmaps,
            page_table: page_table_words,
        };

        self.pending_uniforms = Some(uniforms);
        self.last_light_frame = Some(light_frame);
        self.active_this_frame = true;
        self.cohosting_spot_shadows = cohost_spot_shadows;
        self.stats = stats;
        (light_frame, outer_frustum)
    }

    /// Dirty pages scheduled for rasterization in the current frame (`empty` when 100% cached!).
    #[inline]
    pub(crate) fn dirty_jobs(&self) -> &[DirtyPageJob] {
        &self.dirty_jobs
    }

    /// Returns `true` if `light_rect = [min_x, min_y, max_x, max_y]` overlaps at least one dirty
    /// page scheduled for rasterization this frame.
    #[inline]
    pub(crate) fn overlaps_any_dirty_page(&self, light_rect: [f32; 4]) -> bool {
        self.dirty_jobs.iter().any(|job| {
            let r = job.light_rect;
            light_rect[2] >= r[0]
                && light_rect[0] <= r[2]
                && light_rect[3] >= r[1]
                && light_rect[1] <= r[3]
        })
    }

    /// Step 2 of `prepare`: culls `casters` (sorted by `(batch_order, inst_idx)`) into per-dirty-page
    /// coalesced `VsmBatchDraw` lists, appends any `extra_page_draws` (such as `InstanceBvh`-culled
    /// retained `InstancedMesh` / `BatchedMesh` chunks), uploads `VsmUniforms` and dirty page
    /// matrices via `uploader`, and tallies exact shadow draw & triangle counts into `self.stats`.
    pub(crate) fn finalize_dirty_draws_and_upload(
        &mut self,
        uploader: &mut BufferUploader<'_>,
        mut casters: Vec<MaterializedVsmCaster>,
        extra_page_draws: &[Vec<VsmBatchDraw>],
        batches: &BatchArena,
    ) {
        if let Some(uniforms) = self.pending_uniforms.take() {
            uploader.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniforms));
        }

        let dirty_count = self.dirty_jobs.len();
        self.prepared_dirty_pages
            .resize_with(dirty_count, PreparedDirtyPage::default);
        for (i, job) in self.dirty_jobs.iter().enumerate() {
            let dst = &mut self.prepared_dirty_pages[i];
            dst.phys_col = job.phys_col;
            dst.phys_row = job.phys_row;
            dst.draws.clear();
        }
        self.prepared_dirty_pages.truncate(dirty_count);

        if dirty_count == 0 {
            return;
        }

        casters.sort_unstable_by_key(|c| (u64::from(c.batch_order) << 32) | u64::from(c.inst_idx));

        for c in &casters {
            for (page_i, job) in self.dirty_jobs.iter().enumerate() {
                let r = job.light_rect;
                if c.light_rect[2] < r[0]
                    || c.light_rect[0] > r[2]
                    || c.light_rect[3] < r[1]
                    || c.light_rect[1] > r[3]
                {
                    continue;
                }
                let list = &mut self.prepared_dirty_pages[page_i].draws;
                match list.last_mut() {
                    Some(last)
                        if last.batch_id == c.batch_id
                            && last.cutout == c.cutout
                            && last.range.end == c.inst_idx =>
                    {
                        last.range.end = c.inst_idx + 1;
                    }
                    _ => list.push(VsmBatchDraw {
                        batch_id: c.batch_id,
                        range: c.inst_idx..c.inst_idx + 1,
                        cutout: c.cutout,
                    }),
                }
            }
        }

        for (page_i, extras) in extra_page_draws.iter().enumerate().take(dirty_count) {
            self.prepared_dirty_pages[page_i]
                .draws
                .extend(extras.iter().cloned());
        }

        let mut total_draws = 0_u32;
        let mut total_tris = 0_u64;
        for page in &self.prepared_dirty_pages {
            for d in &page.draws {
                let count = d.range.len() as u64;
                let tris = batches.get_id(d.batch_id).map_or(0, |b| b.tri_count);
                if count > 0 && tris > 0 {
                    total_draws = total_draws.saturating_add(1);
                    total_tris = total_tris.saturating_add(tris * count);
                }
            }
        }
        self.stats.draw_calls = total_draws;
        self.stats.triangles = total_tris;

        self.raster
            .upload_dirty_page_matrices(uploader, &self.dirty_jobs);
    }

    /// Whether [`Self::encode_raster`] needs to open a depth render pass this frame (`false` on
    /// 100%-cached steady frames so zero GPU pass or timestamp query slot is recorded).
    #[inline]
    pub(crate) fn has_raster_work(&self) -> bool {
        self.active_this_frame
            && (!self.prepared_dirty_pages.is_empty() || self.table.needs_full_pool_clear())
    }

    /// Records the single-pass paged shadow rasterization for all dirty pages onto `encoder`
    /// (a zero-cost no-op when `rendered_pages == 0`!) and commits clean page signatures.
    pub(crate) fn encode_raster(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        batches: &BatchArena,
        material_bgs: &MaterialBindCache,
        timestamps: Option<wgpu::RenderPassTimestampWrites<'_>>,
    ) {
        if !self.active_this_frame {
            return;
        }
        let full_clear = self.table.needs_full_pool_clear();
        if self.prepared_dirty_pages.is_empty() && !full_clear {
            return;
        }
        self.raster.encode_dirty_pages(
            encoder,
            full_clear,
            &self.prepared_dirty_pages,
            batches,
            material_bgs,
            timestamps,
        );
        self.table.commit_rendered(&self.dirty_jobs);
    }

    /// Dispatches the WebGPU compute depth-buffer demand page marker after the opaque depth
    /// pre-pass (`--features compute`).
    #[cfg(feature = "compute")]
    pub(crate) fn encode_depth_demand_mark(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        target: &OffscreenTarget,
        camera: &Camera,
    ) {
        if !self.active_this_frame {
            return;
        }
        if let (Some(gd), Some(lf)) = (&mut self.gpu_demand, &self.last_light_frame) {
            gd.encode_mark(
                device,
                queue,
                encoder,
                target,
                camera,
                lf,
                &self.rings,
                &self.cpu_demand,
            );
        }
    }
}
