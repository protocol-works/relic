//! Toroidal virtual clipmap page table, physical `128 × 128` tile pool LRU allocator, static-page
//! cross-frame caching, and selective dynamic-caster AABB invalidation.

use std::collections::{HashMap, HashSet};

use glam::camera::rh::{proj::directx, view::look_at_mat4};
use glam::{Mat4, Vec2, Vec3};
use relic_core::{
    Aabb, Camera, Frustum, MAX_VSM_CLIPMAP_LEVELS, NodeId, Projection, VSM_PAGE_GUARD_TEXELS,
    VSM_PAGE_INNER_TEXELS, VirtualShadowConfig,
};

use super::demand::DemandBitmask;
use super::wgsl::{
    GpuVsmClipmap, MAX_VSM_TOTAL_VIRTUAL_PAGES, VSM_PAGE_TABLE_VEC4S, pack_vsm_page_entry,
};

/// Quantization step (metres) along the sun ray for the shared orthographic light-view `Z` anchor
/// so normal camera travel never invalidates cached pages.
const LIGHT_Z_QUANTUM_M: f32 = 128.0;

/// Per-frame telemetry reported by [`super::VirtualShadowPass`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct VirtualShadowStats {
    /// Virtual clipmap pages demanded as visible from the current camera view.
    pub visible_pages: u32,
    /// Dirty visible pages rasterized into physical pool tiles this frame (`0` on a steady cached
    /// frame!).
    pub rendered_pages: u32,
    /// Visible pages served directly from the cross-frame static page cache (`0` shadow draws).
    pub cached_pages: u32,
    /// Total physical `128 × 128` tiles currently holding resident cached or active pages.
    pub allocated_pages: u32,
    /// Total physical `128 × 128` tile capacity of the pool.
    pub pool_capacity: u32,
    /// Fraction of the physical pool currently utilized (`allocated_pages / pool_capacity` in
    /// `0.0..=1.0`).
    pub pool_utilization: f32,
    /// GPU shadow draw calls submitted across all dirty pages rendered this frame.
    pub draw_calls: u32,
    /// Total shadow caster triangles rasterized across all dirty pages this frame.
    pub triangles: u64,
    /// Whether WebGPU compute depth-buffer demand page marking is active on this device.
    pub gpu_demand_marking: bool,
}

/// Global integer page coordinate `(level, gx, gy)` in the world-anchored light-space grid.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct VirtualPageCoord {
    pub(crate) level: u8,
    pub(crate) gx: i32,
    pub(crate) gy: i32,
}

/// Geometry and toroidal window addressing of one virtual clipmap ring.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ClipmapRing {
    pub(crate) level: u32,
    pub(crate) pages_per_axis: u32,
    pub(crate) half_extent: f32,
    pub(crate) page_world_size: f32,
    pub(crate) inv_page_world_size: f32,
    pub(crate) texel_world_size: f32,
    pub(crate) guard_world_pad: f32,
    pub(crate) origin_gx: i32,
    pub(crate) origin_gy: i32,
    pub(crate) origin_mod_x: u32,
    pub(crate) origin_mod_y: u32,
}

impl ClipmapRing {
    pub(crate) fn new(
        level: u32,
        pages_per_axis: u32,
        half_extent: f32,
        focus_light_xy: Vec2,
    ) -> Self {
        let p = pages_per_axis.max(1);
        let page_world_size = (2.0 * half_extent) / (p as f32);
        let inv_page_world_size = 1.0 / page_world_size.max(1e-5);
        let texel_world_size = page_world_size / (VSM_PAGE_INNER_TEXELS as f32);
        let guard_world_pad = (VSM_PAGE_GUARD_TEXELS as f32) * texel_world_size;
        let half_p = (p as i32) / 2;
        let origin_gx = (focus_light_xy.x * inv_page_world_size).round() as i32 - half_p;
        let origin_gy = (focus_light_xy.y * inv_page_world_size).round() as i32 - half_p;
        let origin_mod_x = origin_gx.rem_euclid(p as i32) as u32;
        let origin_mod_y = origin_gy.rem_euclid(p as i32) as u32;
        Self {
            level,
            pages_per_axis: p,
            half_extent,
            page_world_size,
            inv_page_world_size,
            texel_world_size,
            guard_world_pad,
            origin_gx,
            origin_gy,
            origin_mod_x,
            origin_mod_y,
        }
    }

    #[inline]
    pub(crate) fn contains_global(&self, gx: i32, gy: i32) -> bool {
        let p = self.pages_per_axis as i32;
        let rx = gx - self.origin_gx;
        let ry = gy - self.origin_gy;
        rx >= 0 && rx < p && ry >= 0 && ry < p
    }

    #[inline]
    pub(crate) fn toroidal_slot(&self, gx: i32, gy: i32) -> usize {
        let p = self.pages_per_axis;
        let rx = (gx - self.origin_gx) as u32;
        let ry = (gy - self.origin_gy) as u32;
        let tx = (rx + self.origin_mod_x) % p;
        let ty = (ry + self.origin_mod_y) % p;
        (self.level * p * p + ty * p + tx) as usize
    }

    #[inline]
    pub(crate) fn coord_for_toroidal(&self, tx: u32, ty: u32) -> VirtualPageCoord {
        let p = self.pages_per_axis;
        let rx = (tx + p - self.origin_mod_x) % p;
        let ry = (ty + p - self.origin_mod_y) % p;
        VirtualPageCoord {
            level: self.level as u8,
            gx: self.origin_gx + rx as i32,
            gy: self.origin_gy + ry as i32,
        }
    }

    /// Guard-band-expanded light-space XY rectangle `[min_x, min_y, max_x, max_y]` rasterized
    /// into a physical `128 × 128` tile for `(gx, gy)`.
    #[inline]
    pub(crate) fn padded_light_rect(&self, gx: i32, gy: i32) -> [f32; 4] {
        let s = self.page_world_size;
        let pad = self.guard_world_pad;
        let min_x = (gx as f32) * s - pad;
        let min_y = (gy as f32) * s - pad;
        let max_x = ((gx + 1) as f32) * s + pad;
        let max_y = ((gy + 1) as f32) * s + pad;
        [min_x, min_y, max_x, max_y]
    }

    #[inline]
    pub(crate) fn to_gpu(self) -> GpuVsmClipmap {
        GpuVsmClipmap {
            origin_and_mod: [
                self.origin_gx,
                self.origin_gy,
                self.origin_mod_x as i32,
                self.origin_mod_y as i32,
            ],
            scale_and_extent: [
                self.inv_page_world_size,
                self.page_world_size,
                self.half_extent,
                self.texel_world_size,
            ],
        }
    }
}

/// Shared fixed-origin directional light basis and orthographic depth range for one frame.
#[derive(Clone, Copy, Debug)]
pub(crate) struct LightFrame {
    pub(crate) light_dir: Vec3,
    pub(crate) light_view: Mat4,
    pub(crate) inv_light_view: Mat4,
    pub(crate) light_space_matrix: Mat4,
    pub(crate) near: f32,
    pub(crate) far: f32,
    pub(crate) z_quantum: i32,
    abs_x: Vec3,
    abs_y: Vec3,
    abs_z: Vec3,
}

impl LightFrame {
    pub(crate) fn new(light_direction: Vec3, camera: &Camera, max_half_extent: f32) -> Self {
        let dir = light_direction.normalize_or(Vec3::Y);
        let up = if dir.y.abs() > 0.99 { Vec3::Z } else { Vec3::Y };
        let light_basis = look_at_mat4(dir, Vec3::ZERO, up);
        let inv_light_basis = light_basis.inverse();

        let cam_ls = light_basis.transform_point3(camera.eye);
        let z_quantum = (cam_ls.z / LIGHT_Z_QUANTUM_M).round() as i32;
        let anchor_z_ls = (z_quantum as f32) * LIGHT_Z_QUANTUM_M;
        let world_anchor = inv_light_basis.transform_point3(Vec3::new(0.0, 0.0, anchor_z_ls));

        let z_pullback = (max_half_extent * 3.0).max(240.0);
        let near = 0.5_f32;
        let far = z_pullback * 2.0;
        let eye = world_anchor + dir * z_pullback;
        let light_view = look_at_mat4(eye, world_anchor, up);
        let inv_light_view = light_view.inverse();
        let light_space_matrix =
            directx::orthographic(-1.0, 1.0, -1.0, 1.0, near, far) * light_view;

        // Columns of the upper-left 3x3 of `light_view` for fast O(1) AABB transforms.
        let c0 = light_view.x_axis.truncate().abs();
        let c1 = light_view.y_axis.truncate().abs();
        let c2 = light_view.z_axis.truncate().abs();
        Self {
            light_dir: dir,
            light_view,
            inv_light_view,
            light_space_matrix,
            near,
            far,
            z_quantum,
            abs_x: c0,
            abs_y: c1,
            abs_z: c2,
        }
    }

    #[inline]
    pub(crate) fn world_to_light(&self, p: Vec3) -> Vec3 {
        self.light_view.transform_point3(p)
    }

    /// Transforms a world-space `(center, half)` AABB into a tight light-view AABB in 15 float ops.
    #[inline]
    pub(crate) fn world_box_to_light(&self, center: Vec3, half: Vec3) -> Aabb {
        let lc = self.light_view.transform_point3(center);
        let lh = self.abs_x * half.x + self.abs_y * half.y + self.abs_z * half.z;
        Aabb::new(lc - lh, lc + lh)
    }

    #[inline]
    pub(crate) fn aabb_to_light(&self, aabb: Aabb) -> Aabb {
        let center = (aabb.min + aabb.max) * 0.5;
        let half = (aabb.max - aabb.min) * 0.5;
        self.world_box_to_light(center, half)
    }

    /// Builds the exact `light_view_proj` matrix for rasterizing `ring`'s page `(gx, gy)`
    /// (including its 4-texel PCF guard band) into a `128 × 128` physical tile.
    #[inline]
    pub(crate) fn page_view_proj(&self, ring: &ClipmapRing, gx: i32, gy: i32) -> Mat4 {
        let [min_x, min_y, max_x, max_y] = ring.padded_light_rect(gx, gy);
        directx::orthographic(min_x, max_x, min_y, max_y, self.near, self.far) * self.light_view
    }

    /// Conservative world-space [`Frustum`] enclosing the outermost clipmap ring (without near
    /// plane so tall upstream casters along the sun ray are retained).
    pub(crate) fn outer_frustum(&self, outer: &ClipmapRing) -> Frustum {
        let p = outer.pages_per_axis as i32;
        let s = outer.page_world_size;
        let pad = outer.guard_world_pad;
        let min_x = (outer.origin_gx as f32) * s - pad;
        let max_x = ((outer.origin_gx + p) as f32) * s + pad;
        let min_y = (outer.origin_gy as f32) * s - pad;
        let max_y = ((outer.origin_gy + p) as f32) * s + pad;
        let vp = directx::orthographic(min_x, max_x, min_y, max_y, self.near, self.far)
            * self.light_view;
        Frustum::from_view_proj(vp).without_near_plane()
    }
}

/// Computes pixel footprint projection terms `(proj_pixel_scale, ortho_pixel_size)` for `camera`
/// on a target of `viewport_height` pixels.
pub(crate) fn camera_pixel_footprint_scales(camera: &Camera, viewport_height: f32) -> (f32, f32) {
    let vh = viewport_height.max(1.0);
    match camera.projection {
        Projection::Perspective { fov_y_rad, .. } => {
            let scale = 2.0 * (fov_y_rad * 0.5).tan().max(1e-4) / vh;
            (scale, 0.0)
        }
        Projection::AsymmetricPerspective { fov, .. } => {
            let scale = 2.0 * (fov.vertical_fov_rad() * 0.5).tan().max(1e-4) / vh;
            (scale, 0.0)
        }
        Projection::Orthographic { half_height, .. } => (0.0, (2.0 * half_height.abs()) / vh),
    }
}

/// Stable identity key of a shadow-casting object tracked across frames for selective static-page
/// cache invalidation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum CasterId {
    Mesh(NodeId),
    Lod(NodeId),
    Instanced(NodeId),
    Batched(NodeId, u32),
}

/// One shadow caster observed in the current frame, with its 64-bit state signature and tight
/// light-view AABB.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CasterSnapshot {
    pub(crate) id: CasterId,
    pub(crate) sig: u64,
    pub(crate) light_aabb: Aabb,
}

/// One dirty visible virtual page scheduled for rasterization into its assigned physical tile.
#[derive(Clone, Copy, Debug)]
pub(crate) struct DirtyPageJob {
    pub(crate) coord: VirtualPageCoord,
    pub(crate) phys_tile: u16,
    pub(crate) phys_col: u32,
    pub(crate) phys_row: u32,
    pub(crate) light_rect: [f32; 4],
    pub(crate) view_proj: Mat4,
}

#[derive(Clone, Copy, Debug, Default)]
struct PhysicalTileSlot {
    resident: Option<VirtualPageCoord>,
    last_used_frame: u64,
    dirty: bool,
    rendered_this_frame: bool,
}

/// Selects physical tile grid dimensions `(cols, rows)` for `requested_pages` (`16..=256`).
#[inline]
pub(crate) fn physical_pool_grid(requested_pages: u32) -> (u32, u32) {
    let cols = if requested_pages <= 64 { 8 } else { 16 };
    let rows = requested_pages.div_ceil(cols).clamp(2, 16);
    (cols, rows)
}

/// Cross-frame toroidal virtual page table and physical `128 × 128` tile pool allocator.
#[derive(Debug, Default)]
pub(crate) struct VirtualPageTable {
    pool_cols: u32,
    pool_rows: u32,
    physical_slots: Vec<PhysicalTileSlot>,
    coord_to_phys: HashMap<VirtualPageCoord, u16>,
    prev_casters: HashMap<CasterId, AabbAndSig>,
    seen_casters: HashSet<CasterId>,
    dirty_light_aabbs: Vec<Aabb>,
    visible_coords: Vec<VirtualPageCoord>,
    pending_world_invalidations: Vec<Aabb>,
    prev_light_dir: Option<Vec3>,
    prev_z_quantum: Option<i32>,
    prev_scene_id: Option<u64>,
    prev_layout_key: Option<(u32, u32, u32, u32, u32, u64)>,
    force_invalidate: bool,
    needs_full_pool_clear: bool,
}

#[derive(Clone, Copy, Debug)]
struct AabbAndSig {
    sig: u64,
    light_aabb: Aabb,
}

impl VirtualPageTable {
    #[inline]
    pub(crate) fn invalidate_all(&mut self) {
        self.force_invalidate = true;
    }

    #[inline]
    pub(crate) fn invalidate_world_aabb(&mut self, world_aabb: Aabb) {
        self.pending_world_invalidations.push(world_aabb);
    }

    #[inline]
    pub(crate) fn needs_full_pool_clear(&self) -> bool {
        self.needs_full_pool_clear
    }

    /// Commits all dirty pages queued in the latest `update` once `encode_raster` records them.
    pub(crate) fn commit_rendered(&mut self, dirty_jobs: &[DirtyPageJob]) {
        self.needs_full_pool_clear = false;
        for job in dirty_jobs {
            if let Some(slot) = self.physical_slots.get_mut(usize::from(job.phys_tile))
                && slot.resident == Some(job.coord)
            {
                slot.dirty = false;
            }
        }
    }

    /// Updates the toroidal page table and physical pool for the current frame, populating
    /// `out_dirty_jobs` with ONLY the visible pages that require rasterization and writing the
    /// packed GPU page table into `out_page_table`.
    #[expect(
        clippy::too_many_arguments,
        reason = "page table update coordinates config, scene/atlas generations, light frame, clipmaps, demand mask, casters, and output buffers"
    )]
    pub(crate) fn update(
        &mut self,
        cfg: &VirtualShadowConfig,
        scene_id: u64,
        atlas_generation: u64,
        frame: u64,
        light_frame: &LightFrame,
        rings: &[ClipmapRing],
        demand: &DemandBitmask,
        casters_unchanged_fast: bool,
        casters: &[CasterSnapshot],
        out_dirty_jobs: &mut Vec<DirtyPageJob>,
        out_page_table: &mut [[u32; 4]; VSM_PAGE_TABLE_VEC4S],
    ) -> VirtualShadowStats {
        let (cols, rows) = physical_pool_grid(cfg.physical_pool_pages);
        let pool_capacity = (cols * rows).min(cfg.physical_pool_pages);
        let layout_key = (
            cfg.clipmap_levels,
            cfg.pages_per_clipmap,
            cols,
            rows,
            cfg.first_clipmap_extent.to_bits(),
            atlas_generation,
        );

        let same_light = self
            .prev_light_dir
            .is_some_and(|prev| (prev - light_frame.light_dir).length_squared() <= 1e-8)
            && self.prev_z_quantum == Some(light_frame.z_quantum);
        let global_reset = self.force_invalidate
            || !cfg.static_page_cache
            || self.prev_scene_id != Some(scene_id)
            || self.prev_layout_key != Some(layout_key)
            || !same_light;

        self.pool_cols = cols;
        self.pool_rows = rows;
        self.prev_scene_id = Some(scene_id);
        self.prev_layout_key = Some(layout_key);
        self.prev_light_dir = Some(light_frame.light_dir);
        self.prev_z_quantum = Some(light_frame.z_quantum);
        self.force_invalidate = false;

        if global_reset || self.physical_slots.len() != pool_capacity as usize {
            self.physical_slots.clear();
            self.physical_slots
                .resize(pool_capacity as usize, PhysicalTileSlot::default());
            self.coord_to_phys.clear();
            self.needs_full_pool_clear = true;
            self.pending_world_invalidations.clear();
            self.sync_prev_casters_reset(casters);
        } else {
            self.evict_scrolled_out_pages(rings);
            self.collect_and_apply_dirty_caster_aabbs(
                light_frame,
                rings,
                casters_unchanged_fast,
                casters,
            );
        }

        for slot in &mut self.physical_slots {
            slot.rendered_this_frame = false;
        }

        // Gather demand-marked visible pages in priority order:
        // Coarsest center fallback pages + fine-to-coarse (`L0 -> L(n-1)`) so close-up detail
        // never loses residency if the pool is tight.
        self.gather_visible_coords(rings, demand);

        // Pass 1: pin all already-resident visible pages at `frame` so LRU never evicts them.
        for &coord in &self.visible_coords {
            if let Some(&tile_idx) = self.coord_to_phys.get(&coord)
                && let Some(slot) = self.physical_slots.get_mut(usize::from(tile_idx))
            {
                slot.last_used_frame = frame;
            }
        }

        // Pass 2: allocate physical tiles for newly visible pages (free slot first, else LRU
        // non-visible slot).
        for vi in 0..self.visible_coords.len() {
            let coord = self.visible_coords[vi];
            if self.coord_to_phys.contains_key(&coord) {
                continue;
            }
            if let Some(tile_idx) = self.allocate_physical_slot(frame) {
                self.physical_slots[usize::from(tile_idx)] = PhysicalTileSlot {
                    resident: Some(coord),
                    last_used_frame: frame,
                    dirty: true,
                    rendered_this_frame: false,
                };
                self.coord_to_phys.insert(coord, tile_idx);
            }
        }

        // Build dirty rasterization jobs and pack the toroidal GPU page table.
        out_dirty_jobs.clear();
        *out_page_table = [[0_u32; 4]; VSM_PAGE_TABLE_VEC4S];

        let mut visible_pages = 0_u32;
        let mut rendered_pages = 0_u32;
        let mut cached_pages = 0_u32;

        for &coord in &self.visible_coords {
            visible_pages += 1;
            let Some(&tile_idx) = self.coord_to_phys.get(&coord) else {
                continue;
            };
            let phys_u32 = u32::from(tile_idx);
            let phys_col = phys_u32 % cols;
            let phys_row = phys_u32 / cols;
            let is_dirty = self.physical_slots[usize::from(tile_idx)].dirty;
            if is_dirty {
                self.physical_slots[usize::from(tile_idx)].rendered_this_frame = true;
                rendered_pages += 1;
                let ring = &rings[usize::from(coord.level)];
                out_dirty_jobs.push(DirtyPageJob {
                    coord,
                    phys_tile: tile_idx,
                    phys_col,
                    phys_row,
                    light_rect: ring.padded_light_rect(coord.gx, coord.gy),
                    view_proj: light_frame.page_view_proj(ring, coord.gx, coord.gy),
                });
            } else {
                cached_pages += 1;
            }
        }

        // Write EVERY currently resident in-window page into the GPU page table (including
        // LRU-retained non-demanded pages still inside the toroidal window, which provide free
        // bonus fallback coverage!).
        let mut allocated_pages = 0_u32;
        for (tile_i, slot) in self.physical_slots.iter().enumerate() {
            let Some(coord) = slot.resident else {
                continue;
            };
            allocated_pages += 1;
            let Some(ring) = rings.get(usize::from(coord.level)) else {
                continue;
            };
            if !ring.contains_global(coord.gx, coord.gy) {
                continue;
            }
            let vpage = ring.toroidal_slot(coord.gx, coord.gy);
            if vpage < MAX_VSM_TOTAL_VIRTUAL_PAGES {
                let phys_u32 = tile_i as u32;
                let phys_col = phys_u32 % cols;
                let phys_row = phys_u32 / cols;
                out_page_table[vpage >> 2][vpage & 3] =
                    pack_vsm_page_entry(phys_col, phys_row, slot.rendered_this_frame);
            }
        }

        let pool_utilization = if pool_capacity > 0 {
            (allocated_pages as f32 / pool_capacity as f32).clamp(0.0, 1.0)
        } else {
            0.0
        };

        VirtualShadowStats {
            visible_pages,
            rendered_pages,
            cached_pages,
            allocated_pages,
            pool_capacity,
            pool_utilization,
            draw_calls: 0,
            triangles: 0,
            gpu_demand_marking: false,
        }
    }

    fn sync_prev_casters_reset(&mut self, casters: &[CasterSnapshot]) {
        self.prev_casters.clear();
        for c in casters {
            self.prev_casters.insert(
                c.id,
                AabbAndSig {
                    sig: c.sig,
                    light_aabb: c.light_aabb,
                },
            );
        }
    }

    fn evict_scrolled_out_pages(&mut self, rings: &[ClipmapRing]) {
        for slot in &mut self.physical_slots {
            let Some(coord) = slot.resident else {
                continue;
            };
            let in_window = rings
                .get(usize::from(coord.level))
                .is_some_and(|r| r.contains_global(coord.gx, coord.gy));
            if !in_window {
                self.coord_to_phys.remove(&coord);
                *slot = PhysicalTileSlot::default();
            }
        }
    }

    fn collect_and_apply_dirty_caster_aabbs(
        &mut self,
        light_frame: &LightFrame,
        rings: &[ClipmapRing],
        casters_unchanged_fast: bool,
        casters: &[CasterSnapshot],
    ) {
        self.dirty_light_aabbs.clear();
        for world_aabb in self.pending_world_invalidations.drain(..) {
            self.dirty_light_aabbs
                .push(light_frame.aabb_to_light(world_aabb));
        }

        if !casters_unchanged_fast || self.prev_casters.len() != casters.len() {
            self.seen_casters.clear();
            for c in casters {
                self.seen_casters.insert(c.id);
                match self.prev_casters.get_mut(&c.id) {
                    Some(prev) if prev.sig == c.sig => {}
                    Some(prev) => {
                        if prev.light_aabb.max.x >= c.light_aabb.min.x
                            && prev.light_aabb.min.x <= c.light_aabb.max.x
                            && prev.light_aabb.max.y >= c.light_aabb.min.y
                            && prev.light_aabb.min.y <= c.light_aabb.max.y
                        {
                            self.dirty_light_aabbs.push(Aabb::new(
                                prev.light_aabb.min.min(c.light_aabb.min),
                                prev.light_aabb.max.max(c.light_aabb.max),
                            ));
                        } else {
                            self.dirty_light_aabbs.push(prev.light_aabb);
                            self.dirty_light_aabbs.push(c.light_aabb);
                        }
                        *prev = AabbAndSig {
                            sig: c.sig,
                            light_aabb: c.light_aabb,
                        };
                    }
                    None => {
                        self.dirty_light_aabbs.push(c.light_aabb);
                        self.prev_casters.insert(
                            c.id,
                            AabbAndSig {
                                sig: c.sig,
                                light_aabb: c.light_aabb,
                            },
                        );
                    }
                }
            }
            if self.prev_casters.len() != self.seen_casters.len() {
                let seen = &self.seen_casters;
                let dirty = &mut self.dirty_light_aabbs;
                self.prev_casters.retain(|id, rec| {
                    if seen.contains(id) {
                        true
                    } else {
                        dirty.push(rec.light_aabb);
                        false
                    }
                });
            }
        }

        if self.dirty_light_aabbs.is_empty() {
            return;
        }

        for aabb in &self.dirty_light_aabbs {
            for ring in rings.iter().take(MAX_VSM_CLIPMAP_LEVELS as usize) {
                let pad = ring.guard_world_pad;
                let gx_min = ((aabb.min.x - pad) * ring.inv_page_world_size).floor() as i32;
                let gx_max = ((aabb.max.x + pad) * ring.inv_page_world_size).floor() as i32;
                let gy_min = ((aabb.min.y - pad) * ring.inv_page_world_size).floor() as i32;
                let gy_max = ((aabb.max.y + pad) * ring.inv_page_world_size).floor() as i32;

                let p = ring.pages_per_axis as i32;
                let lo_x = gx_min.max(ring.origin_gx);
                let hi_x = gx_max.min(ring.origin_gx + p - 1);
                let lo_y = gy_min.max(ring.origin_gy);
                let hi_y = gy_max.min(ring.origin_gy + p - 1);
                if lo_x > hi_x || lo_y > hi_y {
                    continue;
                }
                for gy in lo_y..=hi_y {
                    for gx in lo_x..=hi_x {
                        let coord = VirtualPageCoord {
                            level: ring.level as u8,
                            gx,
                            gy,
                        };
                        if let Some(&tile_idx) = self.coord_to_phys.get(&coord)
                            && let Some(slot) = self.physical_slots.get_mut(usize::from(tile_idx))
                        {
                            slot.dirty = true;
                        }
                    }
                }
            }
        }
    }

    fn gather_visible_coords(&mut self, rings: &[ClipmapRing], demand: &DemandBitmask) {
        self.visible_coords.clear();
        for ring in rings {
            let p = ring.pages_per_axis;
            let base = (ring.level * p * p) as usize;
            for ty in 0..p {
                for tx in 0..p {
                    let vpage = base + (ty * p + tx) as usize;
                    if demand.is_set(vpage) {
                        self.visible_coords.push(ring.coord_for_toroidal(tx, ty));
                    }
                }
            }
        }
    }

    fn allocate_physical_slot(&mut self, current_frame: u64) -> Option<u16> {
        for (i, slot) in self.physical_slots.iter().enumerate() {
            if slot.resident.is_none() {
                return u16::try_from(i).ok();
            }
        }
        let mut oldest_idx: Option<usize> = None;
        let mut oldest_frame = u64::MAX;
        for (i, slot) in self.physical_slots.iter().enumerate() {
            if slot.last_used_frame < current_frame && slot.last_used_frame < oldest_frame {
                oldest_frame = slot.last_used_frame;
                oldest_idx = Some(i);
            }
        }
        if let Some(i) = oldest_idx {
            if let Some(old_coord) = self.physical_slots[i].resident.take() {
                self.coord_to_phys.remove(&old_coord);
            }
            return u16::try_from(i).ok();
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use relic_core::PerspectiveCamera;

    use super::*;

    fn make_rings(cfg: &VirtualShadowConfig, lf: &LightFrame, cam: &Camera) -> Vec<ClipmapRing> {
        let mut rings = Vec::new();
        for lv in 0..cfg.clipmap_levels {
            let he = cfg.clipmap_half_extent(lv);
            let focus = cam.eye + cam.forward() * (he * 0.25);
            let fl = lf.world_to_light(focus);
            rings.push(ClipmapRing::new(
                lv,
                cfg.pages_per_clipmap,
                he,
                Vec2::new(fl.x, fl.y),
            ));
        }
        rings
    }

    #[test]
    fn static_frame_caches_all_pages_and_selective_move_invalidates_only_touched_pages() {
        let cfg = VirtualShadowConfig::new()
            .with_clipmap_levels(3)
            .with_pages_per_clipmap(8)
            .with_physical_pool_pages(64)
            .with_first_clipmap_extent(8.0);
        let cam = PerspectiveCamera::new(0.8, 16.0 / 9.0, 0.1, 120.0)
            .look_at(Vec3::new(0.0, 4.0, 10.0), Vec3::ZERO)
            .into_camera();
        let sun = Vec3::new(-0.4, 0.85, 0.35).normalize();
        let lf = LightFrame::new(sun, &cam, cfg.max_clipmap_half_extent());
        let rings = make_rings(&cfg, &lf, &cam);

        let mut demand = DemandBitmask::default();
        for vpage in 0..24 {
            demand.set(vpage);
        }

        let mut graph = relic_core::SceneGraph::default();
        let n0 = graph.add_root("static_col", relic_core::Transform::IDENTITY);
        let n1 = graph.add_root("dynamic_orb", relic_core::Transform::IDENTITY);
        let static_col = CasterSnapshot {
            id: CasterId::Mesh(n0),
            sig: 101,
            light_aabb: lf.world_box_to_light(Vec3::new(-5.0, 2.0, -5.0), Vec3::splat(0.5)),
        };
        let mut dynamic_orb = CasterSnapshot {
            id: CasterId::Mesh(n1),
            sig: 202,
            light_aabb: lf.world_box_to_light(Vec3::new(0.2, 1.0, 0.2), Vec3::splat(0.25)),
        };

        let mut table = VirtualPageTable::default();
        let mut dirty = Vec::new();
        let mut gpu_table = [[0_u32; 4]; VSM_PAGE_TABLE_VEC4S];

        // Frame 1: cold start renders all 24 visible pages.
        let s1 = table.update(
            &cfg,
            1,
            1,
            1,
            &lf,
            &rings,
            &demand,
            false,
            &[static_col, dynamic_orb],
            &mut dirty,
            &mut gpu_table,
        );
        assert_eq!(s1.visible_pages, 24);
        assert_eq!(s1.rendered_pages, 24);
        assert_eq!(s1.cached_pages, 0);
        table.commit_rendered(&dirty);

        // Frame 2: steady static frame -> 0 rendered pages, 24 cached pages!
        let s2 = table.update(
            &cfg,
            1,
            1,
            2,
            &lf,
            &rings,
            &demand,
            true,
            &[static_col, dynamic_orb],
            &mut dirty,
            &mut gpu_table,
        );
        assert_eq!(s2.rendered_pages, 0);
        assert_eq!(s2.cached_pages, 24);
        assert!(dirty.is_empty());

        // Frame 3: move ONLY `dynamic_orb` slightly -> only overlapping pages re-render!
        dynamic_orb.sig = 203;
        dynamic_orb.light_aabb = lf.world_box_to_light(Vec3::new(0.4, 1.0, 0.2), Vec3::splat(0.25));
        let s3 = table.update(
            &cfg,
            1,
            1,
            3,
            &lf,
            &rings,
            &demand,
            false,
            &[static_col, dynamic_orb],
            &mut dirty,
            &mut gpu_table,
        );
        assert!(
            s3.rendered_pages >= 1 && s3.rendered_pages <= 6,
            "expected selective invalidation of 1..=6 pages, got {}",
            s3.rendered_pages
        );
        assert_eq!(s3.rendered_pages + s3.cached_pages, 24);
        table.commit_rendered(&dirty);

        // Frame 4: toroidal scroll by 1 page on clipmap 0 preserves interior cached pages!
        let cam_scrolled = PerspectiveCamera::new(0.8, 16.0 / 9.0, 0.1, 120.0)
            .look_at(Vec3::new(2.2, 4.0, 10.0), Vec3::new(2.2, 0.0, 0.0))
            .into_camera();
        let rings_scrolled = make_rings(&cfg, &lf, &cam_scrolled);
        let mut all_l0 = DemandBitmask::default();
        for vpage in 0..64 {
            all_l0.set(vpage);
        }
        // Populate all 64 L0 pages at original position first, then scroll by ~1 page.
        let _ = table.update(
            &cfg,
            1,
            1,
            4,
            &lf,
            &rings,
            &all_l0,
            true,
            &[static_col, dynamic_orb],
            &mut dirty,
            &mut gpu_table,
        );
        table.commit_rendered(&dirty);

        let s_scroll = table.update(
            &cfg,
            1,
            1,
            5,
            &lf,
            &rings_scrolled,
            &all_l0,
            true,
            &[static_col, dynamic_orb],
            &mut dirty,
            &mut gpu_table,
        );
        assert!(
            s_scroll.cached_pages >= 40 && s_scroll.rendered_pages <= 24,
            "toroidal scroll should keep interior pages cached: cached={}, rendered={}",
            s_scroll.cached_pages,
            s_scroll.rendered_pages
        );
    }
}
