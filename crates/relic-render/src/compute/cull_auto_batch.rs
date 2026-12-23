//! Pooled per-instance two-phase [`super::hiz::HiZPyramid`] indirect occlusion culling and
//! compaction for large non-retained auto-instanced opaque `MeshDraw`s (`--features compute`,
//! `wgpu::Features::empty()`).

use std::num::NonZeroU64;
use std::sync::atomic::{AtomicU32, Ordering};

use bytemuck::{Pod, Zeroable};
use glam::Mat4;
use relic_core::{Aabb, Camera};
use wgpu::util::DeviceExt;

use super::cull::{HIZ_DEPTH_EPSILON, pack_hiz_camera_params};
use super::cull_batch::{
    CompactUniforms, EARLY_COMPACT_DISPATCH_OFFSET, GpuCullMode, LATE_COMPACT_DISPATCH_OFFSET,
    PHASE2_CULL_DISPATCH_OFFSET,
};
use super::cull_draw_wgsl::CULL_DIRECT_INSTANCES_WGSL;
use super::{dynamic_uniform_entry, read_gpu_pod_slice, storage_entry};
use crate::context::RenderError;
use crate::mesh::InstanceData;
use crate::renderer::geo_key::GeoKey;

const WORKGROUP_SIZE: u32 = 64;
const DRAW_RING_SLOTS: u32 = 1024;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(crate) struct DirectBatchCullUniforms {
    pub(crate) hiz_view: [[f32; 4]; 4],
    pub(crate) hiz_proj: [f32; 4],
    pub(crate) hiz_proj_ext: [f32; 4],
    pub(crate) hiz_clip: [f32; 4],
    pub(crate) local_center: [f32; 4],
    pub(crate) local_half: [f32; 4],
    pub(crate) hiz_info: [u32; 4],
    pub(crate) counts: [u32; 4],
}

const _: () = assert!(std::mem::size_of::<DirectBatchCullUniforms>() == 176);
const _: () = assert!(std::mem::size_of::<DirectBatchCullUniforms>().is_multiple_of(16));

/// Pooled GPU buffers for one large non-retained auto-instanced opaque `MeshDraw` undergoing
/// per-instance two-phase Hi-Z compaction.
#[derive(Debug)]
pub(crate) struct GpuAutoBatchSlot {
    capacity: usize,
    pub(crate) first_slot: u32,
    pub(crate) count: u32,
    index_count: u32,
    buffer_generation: u64,
    pub(crate) batch_key: GeoKey,
    src_buf: Option<wgpu::Buffer>,
    local_center: [f32; 4],
    local_half: [f32; 4],
    pub(crate) solid_opaque: bool,
    pub(crate) two_phase_this_frame: bool,
    vis_and_flags_buf: wgpu::Buffer,
    pub(crate) indirect_args_buf: wgpu::Buffer,
    phase2_dispatch_buf: wgpu::Buffer,
    pub(crate) early_instance_buf: wgpu::Buffer,
    pub(crate) late_instance_buf: Option<wgpu::Buffer>,
    cull_bg: Option<(wgpu::TextureView, wgpu::BindGroup)>,
    compact_early_bg: Option<wgpu::BindGroup>,
    compact_late_bg: Option<wgpu::BindGroup>,
}

impl GpuAutoBatchSlot {
    fn new(device: &wgpu::Device, capacity: usize, index_count: u32) -> Self {
        let cap = capacity.next_power_of_two().max(64);
        let vis_and_flags_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relic-auto-batch-vis-indices"),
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
            label: Some("relic-auto-batch-indirect-args"),
            contents: bytemuck::cast_slice(&init_words),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
        });
        let phase2_dispatch_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-auto-batch-phase2-dispatch"),
            contents: bytemuck::cast_slice(&[0_u32, 1, 1, 0]),
            usage: wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST,
        });
        let early_instance_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relic-auto-batch-early-instances"),
            size: (cap * std::mem::size_of::<InstanceData>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::VERTEX,
            mapped_at_creation: false,
        });

        Self {
            capacity: cap,
            first_slot: 0,
            count: 0,
            index_count,
            buffer_generation: 1,
            batch_key: GeoKey::Box,
            src_buf: None,
            local_center: [0.0; 4],
            local_half: [0.5, 0.5, 0.5, 0.0],
            solid_opaque: true,
            two_phase_this_frame: false,
            vis_and_flags_buf,
            indirect_args_buf,
            phase2_dispatch_buf,
            early_instance_buf,
            late_instance_buf: None,
            cull_bg: None,
            compact_early_bg: None,
            compact_late_bg: None,
        }
    }

    #[inline]
    pub(crate) fn buffer_generation(&self) -> u64 {
        self.buffer_generation
    }

    pub(crate) fn ensure_late_buffer(&mut self, device: &wgpu::Device) {
        if self.late_instance_buf.is_none() {
            self.late_instance_buf = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("relic-auto-batch-late-instances"),
                size: (self.capacity * std::mem::size_of::<InstanceData>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::VERTEX,
                mapped_at_creation: false,
            }));
            self.compact_late_bg = None;
            self.buffer_generation = self.buffer_generation.wrapping_add(1);
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "reconfigures pooled auto-batch slot capacity, source buffer, local AABB, and draw slice"
    )]
    fn configure(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        batch_key: GeoKey,
        src_buf: &wgpu::Buffer,
        first_slot: u32,
        count: u32,
        index_count: u32,
        local_aabb: Aabb,
        solid_opaque: bool,
    ) {
        let needed = count as usize;
        if needed > self.capacity {
            let cap = needed.next_power_of_two().max(64);
            self.vis_and_flags_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("relic-auto-batch-vis-indices"),
                size: (cap * 3 * std::mem::size_of::<u32>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            self.early_instance_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("relic-auto-batch-early-instances"),
                size: (cap * std::mem::size_of::<InstanceData>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::VERTEX,
                mapped_at_creation: false,
            });
            self.late_instance_buf = None;
            self.capacity = cap;
            self.buffer_generation = self.buffer_generation.wrapping_add(1);
            self.cull_bg = None;
            self.compact_early_bg = None;
            self.compact_late_bg = None;
        }
        if self.src_buf.as_ref() != Some(src_buf) {
            self.src_buf = Some(src_buf.clone());
            self.cull_bg = None;
            self.compact_early_bg = None;
            self.compact_late_bg = None;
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
        let lc = (local_aabb.min + local_aabb.max) * 0.5;
        let lh = (local_aabb.max - local_aabb.min) * 0.5;
        self.batch_key = batch_key;
        self.first_slot = first_slot;
        self.count = count;
        self.local_center = [lc.x, lc.y, lc.z, 0.0];
        self.local_half = [lh.x.abs(), lh.y.abs(), lh.z.abs(), 0.0];
        self.solid_opaque = solid_opaque;
        self.two_phase_this_frame = false;
    }
}

/// Pool of reusable [`GpuAutoBatchSlot`]s and direct-`InstanceData` Hi-Z cull pipeline.
#[derive(Debug)]
pub(crate) struct GpuAutoBatchPool {
    cull_bgl: wgpu::BindGroupLayout,
    cull_pipeline: wgpu::ComputePipeline,
    cull_uniform_buf: wgpu::Buffer,
    cull_stride: u64,
    cull_cursor: AtomicU32,
    slots: Vec<GpuAutoBatchSlot>,
    active_count: usize,
}

impl GpuAutoBatchPool {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        let cull_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-direct-batch-cull-bgl"),
            entries: &[
                dynamic_uniform_entry(
                    0,
                    wgpu::ShaderStages::COMPUTE,
                    std::mem::size_of::<DirectBatchCullUniforms>(),
                ),
                storage_entry(
                    1,
                    wgpu::ShaderStages::COMPUTE,
                    true,
                    std::mem::size_of::<InstanceData>(),
                ),
                storage_entry(2, wgpu::ShaderStages::COMPUTE, false, 12),
                storage_entry(3, wgpu::ShaderStages::COMPUTE, false, 128),
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-direct-batch-cull-pl"),
            bind_group_layouts: &[Some(&cull_bgl)],
            immediate_size: 0,
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-direct-batch-cull-shader"),
            source: wgpu::ShaderSource::Wgsl(CULL_DIRECT_INSTANCES_WGSL.into()),
        });
        let cull_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("relic-direct-batch-cull-pipeline"),
            layout: Some(&pl),
            module: &shader,
            entry_point: Some("cs_cull_direct_instances"),
            compilation_options: Default::default(),
            cache: None,
        });

        let align = u64::from(device.limits().min_uniform_buffer_offset_alignment.max(256));
        let cull_stride =
            (std::mem::size_of::<DirectBatchCullUniforms>() as u64).div_ceil(align) * align;
        let cull_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relic-direct-batch-cull-ub"),
            size: cull_stride * u64::from(DRAW_RING_SLOTS),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Self {
            cull_bgl,
            cull_pipeline,
            cull_uniform_buf,
            cull_stride,
            cull_cursor: AtomicU32::new(0),
            slots: Vec::new(),
            active_count: 0,
        }
    }

    pub(crate) fn begin_view(&mut self) {
        self.active_count = 0;
        if self.slots.len() > 64 {
            self.slots.truncate(64);
        }
    }

    #[inline]
    pub(crate) fn active_slots(&self) -> &[GpuAutoBatchSlot] {
        &self.slots[..self.active_count]
    }

    #[inline]
    pub(crate) fn slot(&self, idx: u32) -> Option<&GpuAutoBatchSlot> {
        self.active_slots().get(idx as usize)
    }

    pub(crate) fn slot_mut_for_bundle(
        &mut self,
        idx: u32,
        device: &wgpu::Device,
    ) -> Option<&mut GpuAutoBatchSlot> {
        let slot = self.slots[..self.active_count].get_mut(idx as usize)?;
        if slot.solid_opaque {
            slot.two_phase_this_frame = true;
            slot.ensure_late_buffer(device);
        }
        Some(slot)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "allocates/reuses one pooled GPU auto-batch slot for a large non-retained MeshDraw"
    )]
    pub(crate) fn register_batch(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        batch_key: GeoKey,
        src_buf: &wgpu::Buffer,
        first_slot: u32,
        count: u32,
        index_count: u32,
        local_aabb: Aabb,
        solid_opaque: bool,
    ) -> u32 {
        let idx = self.active_count;
        if idx == self.slots.len() {
            self.slots
                .push(GpuAutoBatchSlot::new(device, count as usize, index_count));
        }
        self.active_count += 1;
        self.slots[idx].configure(
            device,
            queue,
            batch_key,
            src_buf,
            first_slot,
            count,
            index_count,
            local_aabb,
            solid_opaque,
        );
        idx as u32
    }

    #[inline]
    pub(crate) fn has_active_solid(&self) -> bool {
        self.active_slots().iter().any(|s| s.solid_opaque)
    }

    #[inline]
    pub(crate) fn has_active_nonsolid(&self) -> bool {
        self.active_slots().iter().any(|s| !s.solid_opaque)
    }

    /// Prepares indirect buffer clears, Phase-2 candidate indirect dispatch copies, and bind groups
    /// ahead of opening the compute pass.
    pub(crate) fn prepare_slots_for_pass(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        compact_bgl: &wgpu::BindGroupLayout,
        compact_uniform_buf: &wgpu::Buffer,
        hiz_view: &wgpu::TextureView,
        use_hiz: bool,
        mode: GpuCullMode,
        filter_solid: Option<bool>,
    ) -> bool {
        let mut any = false;
        for slot in &mut self.slots[..self.active_count] {
            if slot.count == 0
                || filter_solid.is_some_and(|want| slot.solid_opaque != want)
                || (mode == GpuCullMode::TwoPhaseLate && !slot.two_phase_this_frame)
            {
                continue;
            }
            let Some(src_buf) = slot.src_buf.clone() else {
                continue;
            };
            any = true;
            if mode == GpuCullMode::TwoPhaseLate {
                encoder.copy_buffer_to_buffer(
                    &slot.indirect_args_buf,
                    PHASE2_CULL_DISPATCH_OFFSET,
                    &slot.phase2_dispatch_buf,
                    0,
                    12,
                );
            } else {
                encoder.clear_buffer(&slot.indirect_args_buf, 4, Some(28));
                encoder.clear_buffer(&slot.indirect_args_buf, 36, Some(28));
                encoder.clear_buffer(
                    &slot.indirect_args_buf,
                    EARLY_COMPACT_DISPATCH_OFFSET,
                    Some(4),
                );
                encoder.clear_buffer(
                    &slot.indirect_args_buf,
                    PHASE2_CULL_DISPATCH_OFFSET,
                    Some(4),
                );
                encoder.clear_buffer(
                    &slot.indirect_args_buf,
                    LATE_COMPACT_DISPATCH_OFFSET,
                    Some(4),
                );
                slot.two_phase_this_frame = mode == GpuCullMode::TwoPhaseEarly && use_hiz;
                if slot.two_phase_this_frame {
                    slot.ensure_late_buffer(device);
                }
            }

            if slot.cull_bg.as_ref().is_none_or(|(v, _)| *v != *hiz_view) {
                let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("relic-direct-batch-cull-bg"),
                    layout: &self.cull_bgl,
                    entries: &[
                        dyn_uniform_entry_bind(
                            0,
                            &self.cull_uniform_buf,
                            std::mem::size_of::<DirectBatchCullUniforms>(),
                        ),
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: src_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: slot.vis_and_flags_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: slot.indirect_args_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: wgpu::BindingResource::TextureView(hiz_view),
                        },
                    ],
                });
                slot.cull_bg = Some((hiz_view.clone(), bg));
            }

            if mode == GpuCullMode::TwoPhaseLate {
                if slot.compact_late_bg.is_none()
                    && let Some(late_buf) = slot.late_instance_buf.as_ref()
                {
                    slot.compact_late_bg = Some(create_auto_compact_bg(
                        device,
                        compact_bgl,
                        compact_uniform_buf,
                        &src_buf,
                        &slot.vis_and_flags_buf,
                        &slot.indirect_args_buf,
                        late_buf,
                    ));
                }
            } else if slot.compact_early_bg.is_none() {
                slot.compact_early_bg = Some(create_auto_compact_bg(
                    device,
                    compact_bgl,
                    compact_uniform_buf,
                    &src_buf,
                    &slot.vis_and_flags_buf,
                    &slot.indirect_args_buf,
                    &slot.early_instance_buf,
                ));
            }
        }
        any
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "records direct-instance cull and indirect compaction inside the shared compute pass"
    )]
    pub(crate) fn record_in_pass(
        &self,
        queue: &wgpu::Queue,
        pass: &mut wgpu::ComputePass<'_>,
        compact_pipeline: &wgpu::ComputePipeline,
        compact_uniform_buf: &wgpu::Buffer,
        compact_cursor: &AtomicU32,
        compact_stride: u64,
        compact_ring_slots: u32,
        (src_w, src_h, hiz_mips): (u32, u32, u32),
        hiz_camera: Option<(&Camera, bool)>,
        mode: GpuCullMode,
        filter_solid: Option<bool>,
    ) {
        let use_hiz = hiz_camera.is_some() && hiz_mips > 0;
        let (hiz_view_mat, hiz_proj, hiz_proj_ext, hiz_clip) = match hiz_camera {
            Some((hcam, require_inside)) if use_hiz => pack_hiz_camera_params(hcam, require_inside),
            _ => (
                Mat4::IDENTITY.to_cols_array_2d(),
                [0.0; 4],
                [0.0; 4],
                [0.1, HIZ_DEPTH_EPSILON, 0.0, 0.0],
            ),
        };
        let eff_mode = if mode == GpuCullMode::TwoPhaseEarly && !use_hiz {
            GpuCullMode::SinglePhase
        } else {
            mode
        };

        pass.set_pipeline(&self.cull_pipeline);
        for slot in self.active_slots() {
            if slot.count == 0
                || filter_solid.is_some_and(|want| slot.solid_opaque != want)
                || (mode == GpuCullMode::TwoPhaseLate && !slot.two_phase_this_frame)
            {
                continue;
            }
            let Some((_, cull_bg)) = slot.cull_bg.as_ref() else {
                continue;
            };
            let uniforms = DirectBatchCullUniforms {
                hiz_view: hiz_view_mat,
                hiz_proj,
                hiz_proj_ext,
                hiz_clip,
                local_center: slot.local_center,
                local_half: slot.local_half,
                hiz_info: [src_w, src_h, u32::from(use_hiz), hiz_mips],
                counts: [
                    slot.first_slot,
                    slot.count,
                    slot.capacity as u32,
                    eff_mode as u32,
                ],
            };
            let ring_slot = self.cull_cursor.fetch_add(1, Ordering::Relaxed) % DRAW_RING_SLOTS;
            let offset = ring_slot * (self.cull_stride as u32);
            queue.write_buffer(
                &self.cull_uniform_buf,
                u64::from(offset),
                bytemuck::bytes_of(&uniforms),
            );
            pass.set_bind_group(0, cull_bg, &[offset]);
            if mode == GpuCullMode::TwoPhaseLate {
                pass.dispatch_workgroups_indirect(&slot.phase2_dispatch_buf, 0);
            } else {
                pass.dispatch_workgroups(slot.count.div_ceil(WORKGROUP_SIZE), 1, 1);
            }
        }

        pass.set_pipeline(compact_pipeline);
        for slot in self.active_slots() {
            if slot.count == 0
                || filter_solid.is_some_and(|want| slot.solid_opaque != want)
                || (mode == GpuCullMode::TwoPhaseLate && !slot.two_phase_this_frame)
            {
                continue;
            }
            let (bg_opt, vis_base, count_idx, dispatch_off) = if mode == GpuCullMode::TwoPhaseLate {
                (
                    slot.compact_late_bg.as_ref(),
                    slot.capacity as u32,
                    9_u32,
                    LATE_COMPACT_DISPATCH_OFFSET,
                )
            } else {
                (
                    slot.compact_early_bg.as_ref(),
                    0_u32,
                    1_u32,
                    EARLY_COMPACT_DISPATCH_OFFSET,
                )
            };
            let Some(compact_bg) = bg_opt else {
                continue;
            };
            let uniforms = CompactUniforms {
                params: [vis_base, count_idx, slot.capacity as u32, 0],
            };
            let c_slot = compact_cursor.fetch_add(1, Ordering::Relaxed) % compact_ring_slots;
            let offset = c_slot * (compact_stride as u32);
            queue.write_buffer(
                compact_uniform_buf,
                u64::from(offset),
                bytemuck::bytes_of(&uniforms),
            );
            pass.set_bind_group(0, compact_bg, &[offset]);
            pass.dispatch_workgroups_indirect(&slot.indirect_args_buf, dispatch_off);
        }
    }

    pub(crate) fn read_stats(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<(u32, u32, u32, u32, u32, u32), RenderError> {
        let mut sub_draws = 0_u32;
        let mut early_draws = 0_u32;
        let mut late_draws = 0_u32;
        let mut sub_insts = 0_u32;
        let mut early_insts = 0_u32;
        let mut late_insts = 0_u32;
        for slot in self.active_slots() {
            if slot.count == 0 {
                continue;
            }
            sub_draws += 1;
            sub_insts += slot.count;
            let words = read_gpu_pod_slice::<u32>(device, queue, &slot.indirect_args_buf, 16)?;
            let e = words[1];
            let l = if slot.two_phase_this_frame {
                words[9]
            } else {
                0
            };
            if e > 0 {
                early_draws += 1;
            } else if l > 0 {
                late_draws += 1;
            }
            early_insts += e;
            late_insts += l;
        }
        Ok((
            sub_draws,
            early_draws,
            late_draws,
            sub_insts,
            early_insts,
            late_insts,
        ))
    }
}

pub(super) fn dyn_uniform_entry_bind(
    binding: u32,
    buffer: &wgpu::Buffer,
    size: usize,
) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer,
            offset: 0,
            size: NonZeroU64::new(size as u64),
        }),
    }
}

fn create_auto_compact_bg(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    uniform_buf: &wgpu::Buffer,
    src_buf: &wgpu::Buffer,
    vis_buf: &wgpu::Buffer,
    indirect_buf: &wgpu::Buffer,
    out_buf: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("relic-auto-batch-compact-bg"),
        layout,
        entries: &[
            dyn_uniform_entry_bind(0, uniform_buf, std::mem::size_of::<CompactUniforms>()),
            wgpu::BindGroupEntry {
                binding: 1,
                resource: src_buf.as_entire_binding(),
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
