//! Virtual clipmap demand page marking:
//! 1. Fast CPU frustum + visible-receiver AABB demand marking (always active on Frame 0 / camera
//!    cuts and whenever `!supports_compute`).
//! 2. WebGPU compute depth-buffer demand page marking (`--features compute`, reading `1×` or MSAA
//!    `Depth32Float` depth attachments with zero `STORAGE_BINDING` on HDR targets and zero
//!    `textureLoad` inside `select()`, feeding an async non-blocking double-buffered readback
//!    ring).

use glam::Vec3;
use relic_core::{Aabb, Camera, Frustum};

use super::page_table::{ClipmapRing, LightFrame, camera_pixel_footprint_scales};
use super::wgsl::MAX_VSM_TOTAL_VIRTUAL_PAGES;

/// Number of `u32` bitmask words covering [`MAX_VSM_TOTAL_VIRTUAL_PAGES`] (`1536 / 32 = 48`).
pub(crate) const DEMAND_WORDS: usize = MAX_VSM_TOTAL_VIRTUAL_PAGES / 32;

/// Stack-allocated `1,536`-bit virtual page demand mask (`192` bytes, zero heap allocations).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DemandBitmask {
    pub(crate) words: [u32; DEMAND_WORDS],
}

impl Default for DemandBitmask {
    fn default() -> Self {
        Self {
            words: [0; DEMAND_WORDS],
        }
    }
}

impl DemandBitmask {
    #[inline]
    pub(crate) fn clear(&mut self) {
        self.words = [0; DEMAND_WORDS];
    }

    #[inline]
    pub(crate) fn set(&mut self, vpage: usize) {
        if vpage < MAX_VSM_TOTAL_VIRTUAL_PAGES {
            self.words[vpage >> 5] |= 1_u32 << (vpage & 31);
        }
    }

    #[inline]
    pub(crate) fn is_set(&self, vpage: usize) -> bool {
        vpage < MAX_VSM_TOTAL_VIRTUAL_PAGES
            && (self.words[vpage >> 5] & (1_u32 << (vpage & 31))) != 0
    }

    #[inline]
    #[cfg(feature = "compute")]
    pub(crate) fn count_ones(&self) -> u32 {
        self.words.iter().map(|w| w.count_ones()).sum()
    }
}

/// Marks which virtual pages across `rings` are actually needed by `camera` given the camera-visible
/// world-space shadow-receiving AABBs (`visible_world_receivers`).
///
/// Uses an exact 3D light-shaft vs world-receiver slab intersection per `(receiver, page)` pair so
/// large horizontal ground planes clip to each `s × s` page's true 3D patch rather than a full-scene
/// light-space Z skewer, pruning off-frustum pages and inner/outer clipmap LOD annuli tightly.
pub(crate) fn mark_visible_pages_cpu(
    camera: &Camera,
    viewport_size: [f32; 2],
    light_frame: &LightFrame,
    rings: &[ClipmapRing],
    visible_world_receivers: &[Aabb],
    out: &mut DemandBitmask,
) {
    out.clear();
    if rings.is_empty() || visible_world_receivers.is_empty() {
        return;
    }

    let cam_frustum = Frustum::from_camera(camera);
    let (proj_px_scale, ortho_px_size) = camera_pixel_footprint_scales(camera, viewport_size[1]);
    let texel0 = rings[0].texel_world_size.max(1e-5);
    let cam_ls = light_frame.world_to_light(camera.eye);

    let inv_lv = &light_frame.inv_light_view;
    let x_w = inv_lv.x_axis.truncate();
    let y_w = inv_lv.y_axis.truncate();
    let z_w = inv_lv.z_axis.truncate();
    let abs_x_w = x_w.abs();
    let abs_y_w = y_w.abs();
    let abs_z_w = z_w.abs();

    #[derive(Clone, Copy)]
    struct RingFilter {
        min_dist_sq: f32,
        max_dist_sq: f32,
        prev_inner: Option<[f32; 4]>,
        next_safe: Option<[f32; 4]>,
    }

    let mut filters = [RingFilter {
        min_dist_sq: 0.0,
        max_dist_sq: f32::INFINITY,
        prev_inner: None,
        next_safe: None,
    }; 6];

    for (lv_idx, dst) in filters.iter_mut().enumerate().take(rings.len()) {
        let min_dist = if lv_idx == 0 || proj_px_scale <= 1e-6 {
            0.0
        } else {
            let target_lod = (lv_idx as f32) - 0.30;
            let needed_px = texel0 * 1.15 * target_lod.exp2();
            if ortho_px_size >= needed_px {
                0.0
            } else {
                ((needed_px / proj_px_scale) * 0.80 - 0.40).max(0.0)
            }
        };
        let max_dist = if lv_idx + 1 >= rings.len() || proj_px_scale <= 1e-6 {
            f32::INFINITY
        } else {
            let target_lod = ((lv_idx + 1) as f32) + 0.08;
            let needed_px = texel0 * 1.15 * target_lod.exp2();
            if ortho_px_size >= needed_px {
                0.0
            } else {
                (needed_px / proj_px_scale) * 1.15 + 0.60
            }
        };
        dst.min_dist_sq = min_dist * min_dist;
        dst.max_dist_sq = if max_dist.is_finite() {
            max_dist * max_dist
        } else {
            f32::INFINITY
        };
        if lv_idx > 0 {
            let prev = &rings[lv_idx - 1];
            let pp = prev.pages_per_axis as f32;
            let ps = prev.page_world_size;
            let margin = 0.16 * pp * ps;
            dst.prev_inner = Some([
                (prev.origin_gx as f32) * ps + margin,
                (prev.origin_gy as f32) * ps + margin,
                (prev.origin_gx as f32 + pp) * ps - margin,
                (prev.origin_gy as f32 + pp) * ps - margin,
            ]);
        }
        if lv_idx + 1 < rings.len() {
            let next = &rings[lv_idx + 1];
            let np = next.pages_per_axis as f32;
            let ns = next.page_world_size;
            let margin = 0.03 * np * ns;
            dst.next_safe = Some([
                (next.origin_gx as f32) * ns + margin,
                (next.origin_gy as f32) * ns + margin,
                (next.origin_gx as f32 + np) * ns - margin,
                (next.origin_gy as f32 + np) * ns - margin,
            ]);
        }
    }

    for r_world in visible_world_receivers {
        let r_ls = light_frame.aabb_to_light(*r_world);
        for (lv_idx, ring) in rings.iter().enumerate() {
            let p = ring.pages_per_axis as i32;
            let s = ring.page_world_size;
            let half_s = 0.5 * s;
            let h_xy = (abs_x_w + abs_y_w) * half_s;
            let flt = &filters[lv_idx];

            let lo_gx =
                ((r_ls.min.x * ring.inv_page_world_size).floor() as i32).max(ring.origin_gx);
            let hi_gx = ((r_ls.max.x * ring.inv_page_world_size).floor() as i32)
                .min(ring.origin_gx + p - 1);
            let lo_gy =
                ((r_ls.min.y * ring.inv_page_world_size).floor() as i32).max(ring.origin_gy);
            let hi_gy = ((r_ls.max.y * ring.inv_page_world_size).floor() as i32)
                .min(ring.origin_gy + p - 1);
            if lo_gx > hi_gx || lo_gy > hi_gy {
                continue;
            }

            for gy in lo_gy..=hi_gy {
                let min_y = (gy as f32) * s;
                let max_y = min_y + s;
                let cy = min_y + half_s;
                for gx in lo_gx..=hi_gx {
                    let vpage = ring.toroidal_slot(gx, gy);
                    if out.is_set(vpage) {
                        continue;
                    }
                    let min_x = (gx as f32) * s;
                    let max_x = min_x + s;
                    let cx = min_x + half_s;

                    // Slab-clip the light-space tile shaft `(cx ± half_s, cy ± half_s, lz)`
                    // against `r_world` to obtain the tight 3D world-space pierced patch!
                    let c0 = inv_lv.transform_point3(Vec3::new(cx, cy, 0.0));
                    let Some(patch_world) = clip_light_shaft_to_world_aabb(
                        c0, h_xy, z_w, abs_z_w, *r_world, r_ls.min.z, r_ls.max.z,
                    ) else {
                        continue;
                    };

                    if !cam_frustum.intersects_aabb(&patch_world) {
                        continue;
                    }

                    // Skip interior pages already 100% covered by `lv_idx - 1`'s non-blended core.
                    if let Some([ix0, iy0, ix1, iy1]) = flt.prev_inner
                        && min_x >= ix0
                        && max_x <= ix1
                        && min_y >= iy0
                        && max_y <= iy1
                        && flt.min_dist_sq > 0.0
                    {
                        let far_delta = (camera.eye - patch_world.min)
                            .abs()
                            .max((patch_world.max - camera.eye).abs());
                        if far_delta.length_squared() < flt.min_dist_sq {
                            continue;
                        }
                    }

                    // Skip distant pages where every pixel in `patch_world` already starts at
                    // `lv_idx + 1` or coarser.
                    if let Some([nx0, ny0, nx1, ny1]) = flt.next_safe
                        && min_x >= nx0
                        && max_x <= nx1
                        && min_y >= ny0
                        && max_y <= ny1
                        && flt.max_dist_sq.is_finite()
                    {
                        let near_pt = camera.eye.clamp(patch_world.min, patch_world.max);
                        if (near_pt - camera.eye).length_squared() > flt.max_dist_sq {
                            continue;
                        }
                    }

                    out.set(vpage);
                }
            }
        }
    }

    // Guarantee the coarsest ring's camera-focus page is marked when receivers exist.
    if let Some(coarsest) = rings.last()
        && coarsest.contains_global(
            (cam_ls.x * coarsest.inv_page_world_size).floor() as i32,
            (cam_ls.y * coarsest.inv_page_world_size).floor() as i32,
        )
    {
        let gx = (cam_ls.x * coarsest.inv_page_world_size).floor() as i32;
        let gy = (cam_ls.y * coarsest.inv_page_world_size).floor() as i32;
        out.set(coarsest.toroidal_slot(gx, gy));
    }
}

#[inline]
fn clip_light_shaft_to_world_aabb(
    c0: Vec3,
    h_xy: Vec3,
    z_w: Vec3,
    abs_z_w: Vec3,
    r_world: Aabb,
    mut lz_lo: f32,
    mut lz_hi: f32,
) -> Option<Aabb> {
    let eps = Vec3::splat(1e-3);
    let w_min = r_world.min - eps;
    let w_max = r_world.max + eps;
    let lo = w_min - h_xy - c0;
    let hi = w_max + h_xy - c0;
    for (d, (lo_a, hi_a)) in [
        (z_w.x, (lo.x, hi.x)),
        (z_w.y, (lo.y, hi.y)),
        (z_w.z, (lo.z, hi.z)),
    ] {
        if d.abs() > 1e-5 {
            let inv_d = 1.0 / d;
            let t0 = lo_a * inv_d;
            let t1 = hi_a * inv_d;
            lz_lo = lz_lo.max(t0.min(t1));
            lz_hi = lz_hi.min(t0.max(t1));
        } else if 0.0 < lo_a || 0.0 > hi_a {
            return None;
        }
        if lz_lo > lz_hi {
            return None;
        }
    }
    let lz_mid = 0.5 * (lz_lo + lz_hi);
    let lz_half = 0.5 * (lz_hi - lz_lo);
    let shaft_center = c0 + z_w * lz_mid;
    let shaft_half = h_xy + abs_z_w * lz_half + eps;
    let patch_min = (shaft_center - shaft_half).max(w_min);
    let patch_max = (shaft_center + shaft_half).min(w_max);
    if patch_min.x > patch_max.x || patch_min.y > patch_max.y || patch_min.z > patch_max.z {
        return None;
    }
    Some(Aabb::new(patch_min, patch_max))
}

/// Conservative check for whether two consecutive cameras represent a smooth pan/rotation rather
/// than an abrupt cut, so the previous frame's GPU depth demand bitmask + current frustum delta
/// can prune occluded pages safely.
pub(crate) fn cameras_coherent_for_gpu_demand(
    prev: &Camera,
    cur: &Camera,
    first_extent: f32,
) -> bool {
    let max_move = (first_extent * 0.35).max(0.5);
    if (prev.eye - cur.eye).length_squared() > max_move * max_move {
        return false;
    }
    prev.forward().dot(cur.forward()) >= 0.96
}

/// Unions only pages newly entering the CPU frustum demand mask (`cpu_current & !prev_cpu_remapped`)
/// into `gpu_refined`, adding `0` pages when the camera is stationary and pre-fetching newly
/// disoccluded frustum-border pages when panning.
#[cfg(feature = "compute")]
#[inline]
pub(crate) fn union_frustum_delta_border(
    cpu_current: &DemandBitmask,
    prev_cpu_remapped: &DemandBitmask,
    gpu_refined: &mut DemandBitmask,
) {
    for i in 0..DEMAND_WORDS {
        gpu_refined.words[i] |= cpu_current.words[i] & !prev_cpu_remapped.words[i];
    }
}

#[cfg(feature = "compute")]
pub(crate) use gpu_compute::GpuDepthDemandMarker;

#[cfg(feature = "compute")]
mod gpu_compute {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    use bytemuck::{Pod, Zeroable};
    use relic_core::{Camera, MAX_VSM_CLIPMAP_LEVELS};

    use super::super::page_table::{ClipmapRing, LightFrame, camera_pixel_footprint_scales};
    use super::super::wgsl::{GpuVsmClipmap, build_demand_mark_wgsl};
    use super::{DEMAND_WORDS, DemandBitmask};
    use crate::compute::storage_entry;
    use crate::context::{supports_compute, uniform_entry};
    use crate::target::OffscreenTarget;

    const DEMAND_BUF_BYTES: u64 = (DEMAND_WORDS * std::mem::size_of::<u32>()) as u64;

    #[repr(C)]
    #[derive(Clone, Copy, Debug, Pod, Zeroable)]
    struct DemandMarkUniforms {
        inv_view_proj: [[f32; 4]; 4],
        light_space: [[f32; 4]; 4],
        camera_pos_scale: [f32; 4],
        /// `[width, height, clipmap_levels, pages_per_clipmap]`.
        dims_and_pool: [u32; 4],
        /// `[ortho_pixel_size, 0, 0, 0]`.
        extra: [f32; 4],
        clipmaps: [GpuVsmClipmap; MAX_VSM_CLIPMAP_LEVELS as usize],
    }

    const _: () = assert!(std::mem::size_of::<DemandMarkUniforms>() == 368);
    const _: () = assert!(std::mem::size_of::<DemandMarkUniforms>().is_multiple_of(16));

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum SlotState {
        Idle,
        CopiedPendingMap,
        Mapping,
    }

    #[derive(Debug)]
    struct ReadbackSlot {
        buffer: wgpu::Buffer,
        state: SlotState,
        ready: Arc<AtomicBool>,
        ok: Arc<AtomicBool>,
        camera: Camera,
        rings: Vec<ClipmapRing>,
        cpu_mask: DemandBitmask,
    }

    /// WebGPU compute depth-buffer demand page marker (`wgpu::Features::empty()`, baseline
    /// `supports_compute` limits).
    #[derive(Debug)]
    pub(crate) struct GpuDepthDemandMarker {
        single_bgl: wgpu::BindGroupLayout,
        msaa_bgl: wgpu::BindGroupLayout,
        single_pipeline: wgpu::ComputePipeline,
        msaa_pipeline: wgpu::ComputePipeline,
        uniform_buf: wgpu::Buffer,
        demand_storage_buf: wgpu::Buffer,
        zero_words: [u32; DEMAND_WORDS],
        cached_bg: Option<(wgpu::TextureView, u32, wgpu::BindGroup)>,
        slots: [ReadbackSlot; 2],
        latest: Option<(Camera, Vec<ClipmapRing>, DemandBitmask, DemandBitmask)>,
    }

    impl GpuDepthDemandMarker {
        pub(crate) fn try_new(device: &wgpu::Device) -> Option<Self> {
            if !supports_compute(device) {
                return None;
            }
            let make_bgl = |label: &str, multisampled: bool| {
                device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some(label),
                    entries: &[
                        uniform_entry(0, wgpu::ShaderStages::COMPUTE),
                        wgpu::BindGroupLayoutEntry {
                            binding: 1,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::Texture {
                                sample_type: wgpu::TextureSampleType::Depth,
                                view_dimension: wgpu::TextureViewDimension::D2,
                                multisampled,
                            },
                            count: None,
                        },
                        storage_entry(
                            2,
                            wgpu::ShaderStages::COMPUTE,
                            false,
                            std::mem::size_of::<[u32; DEMAND_WORDS]>(),
                        ),
                    ],
                })
            };

            let single_bgl = make_bgl("relic-vsm-demand-1x-bgl", false);
            let msaa_bgl = make_bgl("relic-vsm-demand-msaa-bgl", true);

            let make_pipe = |label: &str, bgl: &wgpu::BindGroupLayout, msaa: bool| {
                let src = build_demand_mark_wgsl(msaa);
                let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some(label),
                    source: wgpu::ShaderSource::Wgsl(src.into()),
                });
                let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some(label),
                    bind_group_layouts: &[Some(bgl)],
                    immediate_size: 0,
                });
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(label),
                    layout: Some(&layout),
                    module: &module,
                    entry_point: Some("cs_vsm_mark_pages"),
                    compilation_options: Default::default(),
                    cache: None,
                })
            };

            let single_pipeline = make_pipe("relic-vsm-demand-1x-pipe", &single_bgl, false);
            let msaa_pipeline = make_pipe("relic-vsm-demand-msaa-pipe", &msaa_bgl, true);

            let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("relic-vsm-demand-ub"),
                size: std::mem::size_of::<DemandMarkUniforms>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let demand_storage_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("relic-vsm-demand-storage"),
                size: DEMAND_BUF_BYTES,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });

            let make_slot = |idx: usize| ReadbackSlot {
                buffer: device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(if idx == 0 {
                        "relic-vsm-demand-readback-0"
                    } else {
                        "relic-vsm-demand-readback-1"
                    }),
                    size: DEMAND_BUF_BYTES,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                }),
                state: SlotState::Idle,
                ready: Arc::new(AtomicBool::new(false)),
                ok: Arc::new(AtomicBool::new(false)),
                camera: Camera::perspective(
                    glam::Vec3::Z,
                    glam::Vec3::ZERO,
                    glam::Vec3::Y,
                    1.0,
                    1.0,
                    0.1,
                    10.0,
                ),
                rings: Vec::new(),
                cpu_mask: DemandBitmask::default(),
            };

            Some(Self {
                single_bgl,
                msaa_bgl,
                single_pipeline,
                msaa_pipeline,
                uniform_buf,
                demand_storage_buf,
                zero_words: [0; DEMAND_WORDS],
                cached_bg: None,
                slots: [make_slot(0), make_slot(1)],
                latest: None,
            })
        }

        pub(crate) fn reset(&mut self) {
            self.latest = None;
            self.cached_bg = None;
        }

        /// Non-blocking poll harvesting any completed 192-byte GPU demand bitmask readback.
        pub(crate) fn poll_harvest(&mut self, device: &wgpu::Device) {
            // Start `map_async` on any slot whose copy command buffer was submitted last frame,
            // then run a non-blocking `PollType::Poll` to harvest completed mappings.
            for slot in &mut self.slots {
                if slot.state == SlotState::CopiedPendingMap {
                    slot.ready.store(false, Ordering::Release);
                    slot.ok.store(false, Ordering::Release);
                    let ready = Arc::clone(&slot.ready);
                    let ok = Arc::clone(&slot.ok);
                    slot.buffer.map_async(wgpu::MapMode::Read, .., move |res| {
                        ok.store(res.is_ok(), Ordering::Release);
                        ready.store(true, Ordering::Release);
                    });
                    slot.state = SlotState::Mapping;
                }
            }
            if device.poll(wgpu::PollType::Poll).is_err() {
                return;
            }
            for slot in &mut self.slots {
                if slot.state == SlotState::Mapping && slot.ready.load(Ordering::Acquire) {
                    if slot.ok.load(Ordering::Acquire)
                        && let Ok(view) = slot.buffer.get_mapped_range(..)
                    {
                        let mut mask = DemandBitmask::default();
                        let bytes = bytemuck::bytes_of_mut(&mut mask.words);
                        if view.len() >= bytes.len() {
                            bytes.copy_from_slice(&view[..bytes.len()]);
                        }
                        drop(view);
                        self.latest = Some((slot.camera, slot.rings.clone(), mask, slot.cpu_mask));
                    }
                    slot.buffer.unmap();
                    slot.state = SlotState::Idle;
                }
            }
        }

        /// Latest harvested GPU depth-buffer demand bitmask (and matching previous-frame CPU
        /// demand bitmask), both re-mapped into `current_rings`'s toroidal coordinates.
        pub(crate) fn latest_remapped_for(
            &self,
            current_rings: &[ClipmapRing],
        ) -> Option<(&Camera, DemandBitmask, DemandBitmask)> {
            let (prev_cam, prev_rings, prev_mask, prev_cpu) = self.latest.as_ref()?;
            if prev_rings.len() != current_rings.len() {
                return None;
            }
            let mut remapped = DemandBitmask::default();
            let mut remapped_cpu = DemandBitmask::default();
            for (prev_r, cur_r) in prev_rings.iter().zip(current_rings) {
                if prev_r.pages_per_axis != cur_r.pages_per_axis {
                    return None;
                }
                let p = prev_r.pages_per_axis;
                let base = (prev_r.level * p * p) as usize;
                for ty in 0..p {
                    for tx in 0..p {
                        let old_vpage = base + (ty * p + tx) as usize;
                        let gpu_on = prev_mask.is_set(old_vpage);
                        let cpu_on = prev_cpu.is_set(old_vpage);
                        if gpu_on || cpu_on {
                            let coord = prev_r.coord_for_toroidal(tx, ty);
                            if cur_r.contains_global(coord.gx, coord.gy) {
                                let dst = cur_r.toroidal_slot(coord.gx, coord.gy);
                                if gpu_on {
                                    remapped.set(dst);
                                }
                                if cpu_on {
                                    remapped_cpu.set(dst);
                                }
                            }
                        }
                    }
                }
            }
            Some((prev_cam, remapped, remapped_cpu))
        }

        /// Dispatches `cs_vsm_mark_pages` reading `target.depth_view()` after the depth pre-pass.
        pub(crate) fn encode_mark(
            &mut self,
            device: &wgpu::Device,
            queue: &wgpu::Queue,
            encoder: &mut wgpu::CommandEncoder,
            target: &OffscreenTarget,
            camera: &Camera,
            light_frame: &LightFrame,
            rings: &[ClipmapRing],
            cpu_mask: &DemandBitmask,
        ) {
            let Some(depth_view) = target.depth_view() else {
                return;
            };
            if rings.is_empty() {
                return;
            }
            let (w, h, samples) = (target.width(), target.height(), target.samples());
            let (proj_px, ortho_px) = camera_pixel_footprint_scales(camera, h as f32);
            let mut gpu_clipmaps = [GpuVsmClipmap::zeroed(); MAX_VSM_CLIPMAP_LEVELS as usize];
            for (i, r) in rings
                .iter()
                .enumerate()
                .take(MAX_VSM_CLIPMAP_LEVELS as usize)
            {
                gpu_clipmaps[i] = r.to_gpu();
            }
            let uniforms = DemandMarkUniforms {
                inv_view_proj: camera.view_proj().inverse().to_cols_array_2d(),
                light_space: light_frame.light_space_matrix.to_cols_array_2d(),
                camera_pos_scale: [camera.eye.x, camera.eye.y, camera.eye.z, proj_px],
                dims_and_pool: [w, h, rings.len() as u32, rings[0].pages_per_axis],
                extra: [ortho_px, 0.0, 0.0, 0.0],
                clipmaps: gpu_clipmaps,
            };
            queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniforms));
            queue.write_buffer(
                &self.demand_storage_buf,
                0,
                bytemuck::bytes_of(&self.zero_words),
            );

            let hit = self
                .cached_bg
                .as_ref()
                .is_some_and(|(v, s, _)| *v == *depth_view && *s == samples);
            if !hit {
                let layout = if samples > 1 {
                    &self.msaa_bgl
                } else {
                    &self.single_bgl
                };
                let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("relic-vsm-demand-bg"),
                    layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: self.uniform_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(depth_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: self.demand_storage_buf.as_entire_binding(),
                        },
                    ],
                });
                self.cached_bg = Some((depth_view.clone(), samples, bg));
            }
            let Some((_, _, bg)) = self.cached_bg.as_ref() else {
                return;
            };

            {
                let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("relic-vsm-demand-mark-pass"),
                    timestamp_writes: None,
                });
                let pipe = if samples > 1 {
                    &self.msaa_pipeline
                } else {
                    &self.single_pipeline
                };
                cpass.set_pipeline(pipe);
                cpass.set_bind_group(0, bg, &[]);
                // Sample one depth texel per 2×2 pixel quad across 8×8 threads (`16×16` pixels per workgroup).
                cpass.dispatch_workgroups(w.div_ceil(16), h.div_ceil(16), 1);
            }

            if let Some(slot) = self.slots.iter_mut().find(|s| s.state == SlotState::Idle) {
                encoder.copy_buffer_to_buffer(
                    &self.demand_storage_buf,
                    0,
                    &slot.buffer,
                    0,
                    DEMAND_BUF_BYTES,
                );
                slot.camera = *camera;
                slot.rings.clear();
                slot.rings.extend_from_slice(rings);
                slot.cpu_mask = *cpu_mask;
                slot.state = SlotState::CopiedPendingMap;
            }
        }
    }
}
