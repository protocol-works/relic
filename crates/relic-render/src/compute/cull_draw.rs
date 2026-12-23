//! GPU-driven two-phase [`super::hiz::HiZPyramid`] indirect whole-draw occlusion culling for
//! non-retained opaque `MeshDraw`s (`--features compute`, `wgpu::Features::empty()`).
//!
//! [`GpuWholeDrawCuller`] evaluates exact 8-corner world-space AABB convex-hull occlusion against
//! the Hi-Z depth pyramid, writing `DrawIndexedIndirectArgs.instance_count = 0 | N`
//! (`first_instance = 0`) across all registered opaque draws in a single batched compute dispatch.
//! Large auto-instanced opaque `MeshDraw`s use [`GpuAutoBatchPool`] (`cull_auto_batch.rs`).

use std::sync::atomic::{AtomicU32, Ordering};

use bytemuck::{Pod, Zeroable};
use glam::Mat4;
use relic_core::{Aabb, Camera, Frustum, Projection};

use super::cull::{CullCameras, HIZ_DEPTH_EPSILON, HiZCameras};
pub(crate) use super::cull_auto_batch::GpuAutoBatchPool;
use super::cull_auto_batch::dyn_uniform_entry_bind;
use super::cull_batch::GpuCullMode;
use super::cull_draw_wgsl::CULL_WHOLE_DRAWS_WGSL;
use super::{dynamic_uniform_entry, read_gpu_pod_slice, storage_entry};
use crate::context::RenderError;

const WORKGROUP_SIZE: u32 = 64;
const DRAW_RING_SLOTS: u32 = 1024;
/// Bytes per whole-draw indirect record (`16 × u32 = 64` B: Early args at `+0`, Late args at `+32`).
pub(crate) const WHOLE_DRAW_INDIRECT_STRIDE: u64 = 64;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(crate) struct GpuWholeDrawRecord {
    pub(crate) aabb_min_index: [f32; 4],
    pub(crate) aabb_max_instances: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<GpuWholeDrawRecord>() == 32);
const _: () = assert!(std::mem::size_of::<GpuWholeDrawRecord>().is_multiple_of(16));

impl GpuWholeDrawRecord {
    #[inline]
    pub(crate) fn new(aabb: Aabb, index_count: u32, instance_count: u32) -> Self {
        let lo = aabb.min.min(aabb.max);
        let hi = aabb.min.max(aabb.max);
        Self {
            aabb_min_index: [lo.x, lo.y, lo.z, f32::from_bits(index_count)],
            aabb_max_instances: [hi.x, hi.y, hi.z, f32::from_bits(instance_count)],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(crate) struct WholeDrawEyeUniforms {
    pub(crate) frustum_planes: [[f32; 4]; 6],
    pub(crate) hiz_view: [[f32; 4]; 4],
    pub(crate) hiz_view_proj: [[f32; 4]; 4],
    pub(crate) hiz_clip: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<WholeDrawEyeUniforms>() == 240);
const _: () = assert!(std::mem::size_of::<WholeDrawEyeUniforms>().is_multiple_of(16));

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(crate) struct WholeDrawCullUniforms {
    pub(crate) eyes: [WholeDrawEyeUniforms; 2],
    pub(crate) hiz_info: [u32; 4],
    pub(crate) counts: [u32; 4],
}

const _: () = assert!(std::mem::size_of::<WholeDrawCullUniforms>() == 512);
const _: () = assert!(std::mem::size_of::<WholeDrawCullUniforms>().is_multiple_of(16));

/// Batched GPU whole-draw 8-corner world-AABB occlusion culler writing `instance_count = 0 | N`
/// into a single shared `STORAGE | INDIRECT` buffer across all registered solid and non-solid
/// opaque `MeshDraw`s of a view.
#[derive(Debug)]
pub(crate) struct GpuWholeDrawCuller {
    bgl: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
    uniform_buf: wgpu::Buffer,
    uniform_stride: u64,
    uniform_cursor: AtomicU32,
    capacity: usize,
    buffer_generation: u64,
    records_buf: wgpu::Buffer,
    pub(crate) indirect_args_buf: wgpu::Buffer,
    stats_buf: wgpu::Buffer,
    cached_bg: Option<(wgpu::TextureView, wgpu::BindGroup)>,
    records_scratch: Vec<GpuWholeDrawRecord>,
    solid_count: u32,
    nonsolid_count: u32,
    uploaded_this_frame: bool,
    stats_cleared_this_frame: bool,
    pub(crate) two_phase_solid_this_frame: bool,
}

impl GpuWholeDrawCuller {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-whole-draw-cull-bgl"),
            entries: &[
                dynamic_uniform_entry(
                    0,
                    wgpu::ShaderStages::COMPUTE,
                    std::mem::size_of::<WholeDrawCullUniforms>(),
                ),
                storage_entry(
                    1,
                    wgpu::ShaderStages::COMPUTE,
                    true,
                    std::mem::size_of::<GpuWholeDrawRecord>(),
                ),
                storage_entry(2, wgpu::ShaderStages::COMPUTE, false, 64),
                storage_entry(3, wgpu::ShaderStages::COMPUTE, false, 32),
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
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-whole-draw-cull-pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-whole-draw-cull-shader"),
            source: wgpu::ShaderSource::Wgsl(CULL_WHOLE_DRAWS_WGSL.into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("relic-whole-draw-cull-pipeline"),
            layout: Some(&pl),
            module: &shader,
            entry_point: Some("cs_cull_whole_draws"),
            compilation_options: Default::default(),
            cache: None,
        });

        let align = u64::from(device.limits().min_uniform_buffer_offset_alignment.max(256));
        let uniform_stride =
            (std::mem::size_of::<WholeDrawCullUniforms>() as u64).div_ceil(align) * align;
        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relic-whole-draw-cull-ub"),
            size: uniform_stride * u64::from(DRAW_RING_SLOTS),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let initial_cap = 64_usize;
        let (records_buf, indirect_args_buf) = Self::alloc_buffers(device, initial_cap);
        let stats_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relic-whole-draw-cull-stats"),
            size: 32,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        Self {
            bgl,
            pipeline,
            uniform_buf,
            uniform_stride,
            uniform_cursor: AtomicU32::new(0),
            capacity: initial_cap,
            buffer_generation: 1,
            records_buf,
            indirect_args_buf,
            stats_buf,
            cached_bg: None,
            records_scratch: Vec::with_capacity(initial_cap),
            solid_count: 0,
            nonsolid_count: 0,
            uploaded_this_frame: false,
            stats_cleared_this_frame: false,
            two_phase_solid_this_frame: false,
        }
    }

    fn alloc_buffers(device: &wgpu::Device, cap: usize) -> (wgpu::Buffer, wgpu::Buffer) {
        let records_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relic-whole-draw-records"),
            size: (cap * std::mem::size_of::<GpuWholeDrawRecord>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let indirect_args_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relic-whole-draw-indirect-args"),
            size: (cap as u64) * WHOLE_DRAW_INDIRECT_STRIDE,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        (records_buf, indirect_args_buf)
    }

    pub(crate) fn begin_view(&mut self) {
        self.records_scratch.clear();
        self.solid_count = 0;
        self.nonsolid_count = 0;
        self.uploaded_this_frame = false;
        self.stats_cleared_this_frame = false;
        self.two_phase_solid_this_frame = false;
    }

    /// Registers a whole opaque `MeshDraw` (must register all `solid == true` draws before any
    /// `solid == false` draws, matching [`crate::Renderer::opaque_draws`] TBDR order), returning
    /// its slot index in [`Self::indirect_args_buf`].
    pub(crate) fn push_draw(
        &mut self,
        aabb: Aabb,
        index_count: u32,
        instance_count: u32,
        solid: bool,
    ) -> u32 {
        let slot = self.records_scratch.len() as u32;
        self.records_scratch
            .push(GpuWholeDrawRecord::new(aabb, index_count, instance_count));
        if solid {
            self.solid_count += 1;
        } else {
            self.nonsolid_count += 1;
        }
        slot
    }

    #[inline]
    pub(crate) fn total_draws(&self) -> u32 {
        self.solid_count + self.nonsolid_count
    }

    #[inline]
    pub(crate) fn has_solid_draws(&self) -> bool {
        self.solid_count > 0
    }

    #[inline]
    pub(crate) fn has_nonsolid_draws(&self) -> bool {
        self.nonsolid_count > 0
    }

    #[inline]
    pub(crate) fn buffer_generation(&self) -> u64 {
        self.buffer_generation
    }

    pub(crate) fn prepare_buffers(&mut self, device: &wgpu::Device) {
        let needed = self.records_scratch.len();
        if needed > self.capacity {
            let cap = needed.next_power_of_two().max(64);
            let (rec, ind) = Self::alloc_buffers(device, cap);
            self.records_buf = rec;
            self.indirect_args_buf = ind;
            self.capacity = cap;
            self.buffer_generation = self.buffer_generation.wrapping_add(1);
            self.cached_bg = None;
        }
    }

    fn ensure_uploaded_and_bound(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        hiz_view: &wgpu::TextureView,
    ) {
        self.prepare_buffers(device);
        if !self.uploaded_this_frame && !self.records_scratch.is_empty() {
            queue.write_buffer(
                &self.records_buf,
                0,
                bytemuck::cast_slice(&self.records_scratch),
            );
            self.uploaded_this_frame = true;
        }
        if !self.stats_cleared_this_frame {
            encoder.clear_buffer(&self.stats_buf, 0, None);
            self.stats_cleared_this_frame = true;
        }
        if self.cached_bg.as_ref().is_none_or(|(v, _)| *v != *hiz_view) {
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("relic-whole-draw-cull-bg"),
                layout: &self.bgl,
                entries: &[
                    dyn_uniform_entry_bind(
                        0,
                        &self.uniform_buf,
                        std::mem::size_of::<WholeDrawCullUniforms>(),
                    ),
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self.records_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: self.indirect_args_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: self.stats_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(hiz_view),
                    },
                ],
            });
            self.cached_bg = Some((hiz_view.clone(), bg));
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "prepares whole-draw indirect culling uniforms across monocular or dual-eye stereo frustums and Hi-Z cameras"
    )]
    pub(crate) fn prepare_for_pass(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        hiz_view: &wgpu::TextureView,
        (src_w, src_h, hiz_mips): (u32, u32, u32),
        cameras: CullCameras<'_>,
        hiz_cameras: Option<HiZCameras<'_>>,
        mode: GpuCullMode,
        filter_solid: Option<bool>,
    ) -> Option<(u32, u32)> {
        let (first_slot, draw_count) = match filter_solid {
            Some(true) => (0, self.solid_count),
            Some(false) => (self.solid_count, self.nonsolid_count),
            None => (0, self.total_draws()),
        };
        if draw_count == 0 {
            return None;
        }
        if mode == GpuCullMode::TwoPhaseLate && !self.two_phase_solid_this_frame {
            return None;
        }
        let use_hiz = hiz_cameras.is_some() && hiz_mips > 0;
        if mode != GpuCullMode::TwoPhaseLate && filter_solid != Some(false) {
            self.two_phase_solid_this_frame = mode == GpuCullMode::TwoPhaseEarly && use_hiz;
        }
        self.ensure_uploaded_and_bound(device, queue, encoder, hiz_view);

        let pack_eye = |frustum_cam: &Camera, hiz_cam: Option<(&Camera, bool)>| {
            let frustum_planes = Frustum::from_camera(frustum_cam)
                .planes
                .map(|p| [p.normal.x, p.normal.y, p.normal.z, p.d]);
            let (hiz_view, hiz_view_proj, hiz_clip) = match hiz_cam {
                Some((hcam, require_inside)) if use_hiz => {
                    let near = match hcam.projection {
                        Projection::Perspective { near, .. }
                        | Projection::AsymmetricPerspective { near, .. } => near.max(1e-4),
                        Projection::Orthographic { near, .. } => near,
                    };
                    (
                        hcam.view_matrix().to_cols_array_2d(),
                        hcam.view_proj().to_cols_array_2d(),
                        [
                            near,
                            HIZ_DEPTH_EPSILON,
                            if require_inside { 1.0 } else { 0.0 },
                            0.0,
                        ],
                    )
                }
                _ => (
                    Mat4::IDENTITY.to_cols_array_2d(),
                    Mat4::IDENTITY.to_cols_array_2d(),
                    [0.1, HIZ_DEPTH_EPSILON, 0.0, 0.0],
                ),
            };
            WholeDrawEyeUniforms {
                frustum_planes,
                hiz_view,
                hiz_view_proj,
                hiz_clip,
            }
        };

        let eye0 = pack_eye(
            cameras.primary,
            hiz_cameras.map(|hc| (hc.primary, hc.require_inside_screen)),
        );
        let (eye1, eye_count) = match cameras.secondary {
            Some(right_cam) => (
                pack_eye(
                    right_cam,
                    hiz_cameras
                        .map(|hc| (hc.secondary.unwrap_or(hc.primary), hc.require_inside_screen)),
                ),
                2_u32,
            ),
            None => (WholeDrawEyeUniforms::zeroed(), 1_u32),
        };
        let eff_mode = if mode == GpuCullMode::TwoPhaseEarly && !use_hiz {
            GpuCullMode::SinglePhase
        } else {
            mode
        };
        let uniforms = WholeDrawCullUniforms {
            eyes: [eye0, eye1],
            hiz_info: [src_w, src_h, u32::from(use_hiz), hiz_mips],
            counts: [draw_count, eff_mode as u32, first_slot, eye_count],
        };
        let slot = self.uniform_cursor.fetch_add(1, Ordering::Relaxed) % DRAW_RING_SLOTS;
        let dyn_offset = slot * (self.uniform_stride as u32);
        queue.write_buffer(
            &self.uniform_buf,
            u64::from(dyn_offset),
            bytemuck::bytes_of(&uniforms),
        );
        Some((dyn_offset, draw_count.div_ceil(WORKGROUP_SIZE)))
    }

    pub(crate) fn record_in_pass(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        dyn_offset: u32,
        workgroups: u32,
    ) {
        if let Some((_, bg)) = self.cached_bg.as_ref() {
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, bg, &[dyn_offset]);
            pass.dispatch_workgroups(workgroups, 1, 1);
        }
    }

    /// Reads back `[early_draws, cand_draws, late_draws, culled_draws, early_insts, late_insts, culled_insts]`
    /// together with total submitted `(draws, instances)`.
    pub(crate) fn read_stats(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<([u32; 7], u32, u32), RenderError> {
        let total_draws = self.total_draws();
        if total_draws == 0 {
            return Ok(([0; 7], 0, 0));
        }
        let submitted_insts: u32 = self
            .records_scratch
            .iter()
            .map(|r| r.aabb_max_instances[3].to_bits())
            .sum();
        let raw = read_gpu_pod_slice::<u32>(device, queue, &self.stats_buf, 8)?;
        let mut arr = [0_u32; 7];
        arr.copy_from_slice(&raw[..7]);
        Ok((arr, total_draws, submitted_insts))
    }
}
