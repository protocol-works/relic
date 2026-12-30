//! Pure-compute 8-slice EWA Screen Transmittance (Hi-T) occlusion culling & `u32` index stream
//! compaction for [`super::SplatMesh`] (`--features compute`).
//!
//! Processes `order_buf` in 8 front-to-back depth slices inside a single `ComputePass` (zero
//! render passes, zero `splat_data` texture gathers!), reading the 8-byte SLC-resident EWA
//! `footprints` buffer packed sequentially during `cull_key_hist0` and accumulating conservative
//! fixed-point `-ln(T)` into a `512 × 256` (`512 KB`) atomic buffer.

use bytemuck::{Pod, Zeroable};

use super::gpu_project_wgsl::{
    COMPACT_COUNT_WGSL, COMPACT_PREFIX_WGSL, COMPACT_SCATTER_WGSL, HI_T_ACCUM_WGSL, HI_T_CULL_WGSL,
};
use super::gpu_sort::HI_T_MIN_SPLATS;
use crate::context::supports_compute;

const WORKGROUP_SIZE: u32 = 256;
const SLICE_PCTS: [(u32, u32); 10] = [
    (0, 4),
    (4, 9),
    (9, 16),
    (16, 25),
    (25, 36),
    (36, 49),
    (49, 64),
    (64, 80),
    (80, 91),
    (91, 100),
];
const NUM_SLICES: usize = SLICE_PCTS.len();
const SLICE_UNIFORM_STRIDE: u32 = 256;
const HI_T_MAX_W: u32 = 512;
const HI_T_MAX_H: u32 = 256;
const HI_T_CELLS: u64 = (HI_T_MAX_W * HI_T_MAX_H) as u64;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SliceUniform {
    params: [u32; 4],
}

/// Per-mesh buffers and bind groups for pure-compute Hi-T culling and `u32` compaction.
#[derive(Debug)]
pub(super) struct MeshCull {
    flags_buf: wgpu::Buffer,
    compacted_order_buf: wgpu::Buffer,
    accum_bg: wgpu::BindGroup,
    cull_bg: wgpu::BindGroup,
    compact_count_bg: wgpu::BindGroup,
    compact_prefix_bg: wgpu::BindGroup,
    compact_scatter_bg0: wgpu::BindGroup,
    compact_scatter_bg1: wgpu::BindGroup,
}

impl MeshCull {
    /// Dense compacted `u32` splat index buffer (4 bytes/splat).
    #[inline]
    pub(super) fn compacted_buffer(&self) -> &wgpu::Buffer {
        &self.compacted_order_buf
    }
}

/// Shared pure-compute Hi-T buffer and pipelines owned by [`super::SplatPass`].
#[derive(Debug)]
pub(super) struct CullPipeline {
    accum_bgl: wgpu::BindGroupLayout,
    cull_bgl: wgpu::BindGroupLayout,
    compact_count_bgl: wgpu::BindGroupLayout,
    compact_prefix_bgl: wgpu::BindGroupLayout,
    compact_scatter_bgl0: wgpu::BindGroupLayout,
    compact_scatter_bgl1: wgpu::BindGroupLayout,
    accum_pipeline: wgpu::ComputePipeline,
    cull_pipeline: wgpu::ComputePipeline,
    compact_count_pipeline: wgpu::ComputePipeline,
    compact_prefix_pipeline: wgpu::ComputePipeline,
    compact_scatter_pipeline: wgpu::ComputePipeline,
    hi_t_buf: wgpu::Buffer,
    slice_buf: wgpu::Buffer,
    max_splats: u32,
}

impl CullPipeline {
    pub(super) fn new(device: &wgpu::Device) -> Option<Self> {
        let limits = device.limits();
        if !supports_compute(device)
            || limits.max_compute_workgroup_size_x < WORKGROUP_SIZE
            || limits.max_compute_invocations_per_workgroup < WORKGROUP_SIZE
            || limits.max_storage_buffers_per_shader_stage < 4
        {
            return None;
        }

        let hi_t_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relic-splat-hi-t-buf"),
            size: (HI_T_CELLS + 4) * 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let dyn_slice_entry = wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: true,
                min_binding_size: wgpu::BufferSize::new(std::mem::size_of::<SliceUniform>() as u64),
            },
            count: None,
        };
        let storage = |binding, read_only| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };

        let make_compute = |label, wgsl: &str, entry, bgls: &[Option<&wgpu::BindGroupLayout>]| {
            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: bgls,
                immediate_size: 0,
            });
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(wgsl.into()),
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&pl),
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };

        let accum_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-splat-hit-accum-bgl"),
            entries: &[
                dyn_slice_entry,
                storage(1, true),
                storage(2, true),
                storage(3, true),
                storage(4, false),
            ],
        });
        let accum_pipeline = make_compute(
            "relic-splat-hit-accum",
            HI_T_ACCUM_WGSL,
            "accum_slice",
            &[Some(&accum_bgl)],
        );

        let cull_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-splat-hit-cull-bgl"),
            entries: &[
                dyn_slice_entry,
                storage(1, true),
                storage(2, true),
                storage(3, true),
                storage(4, false),
            ],
        });
        let cull_pipeline = make_compute(
            "relic-splat-hit-cull",
            HI_T_CULL_WGSL,
            "cull_slice",
            &[Some(&cull_bgl)],
        );

        let compact_count_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-splat-compact-count-bgl"),
            entries: &[storage(0, true), storage(1, true), storage(2, false)],
        });
        let compact_count_pipeline = make_compute(
            "relic-splat-compact-count",
            COMPACT_COUNT_WGSL,
            "compact_count",
            &[Some(&compact_count_bgl)],
        );

        let compact_prefix_bgl =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("relic-splat-compact-prefix-bgl"),
                entries: &[storage(0, false), storage(1, false)],
            });
        let compact_prefix_pipeline = make_compute(
            "relic-splat-compact-prefix",
            COMPACT_PREFIX_WGSL,
            "compact_prefix",
            &[Some(&compact_prefix_bgl)],
        );

        let compact_scatter_bgl0 =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("relic-splat-compact-scatter-bgl0"),
                entries: &[
                    storage(0, true),
                    storage(1, true),
                    storage(2, true),
                    storage(3, false),
                ],
            });
        let compact_scatter_bgl1 =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("relic-splat-compact-scatter-bgl1"),
                entries: &[storage(0, true)],
            });
        let compact_scatter_pipeline = make_compute(
            "relic-splat-compact-scatter",
            COMPACT_SCATTER_WGSL,
            "compact_scatter",
            &[Some(&compact_scatter_bgl0), Some(&compact_scatter_bgl1)],
        );

        let slice_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relic-splat-hit-slices"),
            size: u64::from(NUM_SLICES as u32 * SLICE_UNIFORM_STRIDE),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let max_by_dispatch = limits
            .max_compute_workgroups_per_dimension
            .saturating_mul(WORKGROUP_SIZE);
        let max_by_binding =
            (limits.max_storage_buffer_binding_size / 8).min(u64::from(u32::MAX)) as u32;
        Some(Self {
            accum_bgl,
            cull_bgl,
            compact_count_bgl,
            compact_prefix_bgl,
            compact_scatter_bgl0,
            compact_scatter_bgl1,
            accum_pipeline,
            cull_pipeline,
            compact_count_pipeline,
            compact_prefix_pipeline,
            compact_scatter_pipeline,
            hi_t_buf,
            slice_buf,
            max_splats: max_by_dispatch.min(max_by_binding),
        })
    }

    pub(super) fn attach(
        &self,
        device: &wgpu::Device,
        block_sums_buf: &wgpu::Buffer,
        order_buf: &wgpu::Buffer,
        footprints_buf: &wgpu::Buffer,
        count: u32,
    ) -> Option<MeshCull> {
        if count < HI_T_MIN_SPLATS || count > self.max_splats {
            return None;
        }
        let num_wgs = count.div_ceil(WORKGROUP_SIZE);
        let flags_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relic-splat-hit-flags"),
            size: u64::from(count) * 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let compacted_order_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relic-splat-compacted-order"),
            size: u64::from(count) * 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::VERTEX,
            mapped_at_creation: false,
        });
        let wg_counts_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relic-splat-compact-wg-counts"),
            size: u64::from(num_wgs.max(1)) * 4,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let slice_binding = wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer: &self.slice_buf,
            offset: 0,
            size: wgpu::BufferSize::new(std::mem::size_of::<SliceUniform>() as u64),
        });
        let accum_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-splat-hit-accum-bg"),
            layout: &self.accum_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: slice_binding.clone(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: order_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: footprints_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: flags_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: self.hi_t_buf.as_entire_binding(),
                },
            ],
        });
        let cull_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-splat-hit-cull-bg"),
            layout: &self.cull_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: slice_binding,
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: order_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: footprints_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.hi_t_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: flags_buf.as_entire_binding(),
                },
            ],
        });
        let compact_count_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-splat-compact-count-bg"),
            layout: &self.compact_count_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: block_sums_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: flags_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wg_counts_buf.as_entire_binding(),
                },
            ],
        });
        let compact_prefix_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-splat-compact-prefix-bg"),
            layout: &self.compact_prefix_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: block_sums_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wg_counts_buf.as_entire_binding(),
                },
            ],
        });
        let compact_scatter_bg0 = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-splat-compact-scatter-bg0"),
            layout: &self.compact_scatter_bgl0,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: block_sums_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: order_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: flags_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: compacted_order_buf.as_entire_binding(),
                },
            ],
        });
        let compact_scatter_bg1 = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-splat-compact-scatter-bg1"),
            layout: &self.compact_scatter_bgl1,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wg_counts_buf.as_entire_binding(),
            }],
        });
        Some(MeshCull {
            flags_buf,
            compacted_order_buf,
            accum_bg,
            cull_bg,
            compact_count_bg,
            compact_prefix_bg,
            compact_scatter_bg0,
            compact_scatter_bg1,
        })
    }

    pub(super) fn encode(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        block_sums_buf: &wgpu::Buffer,
        mesh: &MeshCull,
        count: u32,
        viewport: [f32; 2],
    ) {
        let hi_w = (viewport[0].max(1.0).floor() as u32).min(HI_T_MAX_W);
        let hi_h = (viewport[1].max(1.0).floor() as u32).min(HI_T_MAX_H);
        let downsampled =
            u32::from((hi_w as f32) < viewport[0] * 0.99 || (hi_h as f32) < viewport[1] * 0.99);
        let hi_h_flags = hi_h | (downsampled << 16);
        let mut slice_bytes = [0u8; NUM_SLICES * SLICE_UNIFORM_STRIDE as usize];
        for (s, &(p0, p1)) in SLICE_PCTS.iter().enumerate() {
            let u = SliceUniform {
                params: [p0, p1, hi_w, hi_h_flags],
            };
            let start = s * SLICE_UNIFORM_STRIDE as usize;
            let bytes = bytemuck::bytes_of(&u);
            slice_bytes[start..start + bytes.len()].copy_from_slice(bytes);
        }
        queue.write_buffer(&self.slice_buf, 0, &slice_bytes);

        encoder.clear_buffer(&self.hi_t_buf, 0, Some(HI_T_CELLS * 4));
        encoder.clear_buffer(&mesh.flags_buf, 0, None);
        encoder.copy_buffer_to_buffer(block_sums_buf, 4, &self.hi_t_buf, HI_T_CELLS * 4, 4);

        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("relic-splat-hi-t-cull-and-compact"),
            timestamp_writes: None,
        });

        for (s, &(p0, p1)) in SLICE_PCTS.iter().enumerate() {
            let dyn_offset = (s as u32) * SLICE_UNIFORM_STRIDE;
            let slice_cap = (u64::from(count) * u64::from(p1 - p0)).div_ceil(100) as u32 + 2;
            let groups = slice_cap.div_ceil(WORKGROUP_SIZE);

            cpass.set_pipeline(&self.cull_pipeline);
            cpass.set_bind_group(0, &mesh.cull_bg, &[dyn_offset]);
            cpass.dispatch_workgroups(groups, 1, 1);

            if s + 1 < NUM_SLICES {
                cpass.set_pipeline(&self.accum_pipeline);
                cpass.set_bind_group(0, &mesh.accum_bg, &[dyn_offset]);
                cpass.dispatch_workgroups(groups, 1, 1);
            }
        }

        let all_groups = count.div_ceil(WORKGROUP_SIZE);
        cpass.set_pipeline(&self.compact_count_pipeline);
        cpass.set_bind_group(0, &mesh.compact_count_bg, &[]);
        cpass.dispatch_workgroups(all_groups, 1, 1);

        cpass.set_pipeline(&self.compact_prefix_pipeline);
        cpass.set_bind_group(0, &mesh.compact_prefix_bg, &[]);
        cpass.dispatch_workgroups(1, 1, 1);

        cpass.set_pipeline(&self.compact_scatter_pipeline);
        cpass.set_bind_group(0, &mesh.compact_scatter_bg0, &[]);
        cpass.set_bind_group(1, &mesh.compact_scatter_bg1, &[]);
        cpass.dispatch_workgroups(all_groups, 1, 1);
    }
}
