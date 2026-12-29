//! Hierarchical Transmittance (Hi-T) occlusion culling & stream compaction for
//! [`super::SplatMesh`] (`--features compute`).
//!
//! Processes the back-to-front sorted `ProjectedSplat` buffer in 8 front-to-back depth slices
//! using a shared `2048 × 1024` `R16Float` `neg_log_T` target (`-ln(T) = ∑ -ln(1 - α)`) and a
//! 4×4 `min`-mip pyramid (`2048×1024` → `512×256` → `128×64` → `32×16`):
//! 1. Each front slice rasterizes surviving splats into mip 0 with 1× additive blending.
//! 2. Three fullscreen 4×4 `min`-reduction passes build mips 2, 4, and 6.
//! 3. An O(1) compute pass tests each splat in the next slice at the tightest populated mip level
//!    covering its screen-space AABB; if every covered texel already has `-ln(T) >= -ln(1/256)`,
//!    the splat is marked occluded (`z = 2.0`).
//! 4. A 3-pass parallel stream compaction packs surviving `ProjectedSplat` records into a dense
//!    instance buffer and updates the compacted `DrawIndirectArgs`.

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use super::gpu_project_wgsl::{
    COMPACT_COUNT_WGSL, COMPACT_PREFIX_WGSL, COMPACT_SCATTER_WGSL, HI_T_ACCUM_WGSL, HI_T_CULL_WGSL,
    HI_T_DOWN2_WGSL,
};
use crate::context::supports_compute;

const WORKGROUP_SIZE: u32 = 256;
/// Byte size of one `ProjectedSplat` instance record (`vec4<f32>` × 2 + `vec4<u32>`).
pub(super) const PROJECTED_STRIDE: u64 = 48;
/// Number of front-to-back depth slices.
const NUM_SLICES: u32 = 4;
/// Dynamic uniform stride (256 bytes satisfies `downlevel_defaults()`).
const SLICE_UNIFORM_STRIDE: u32 = 256;
/// Fixed Hi-T pyramid base resolution (256 KB `R16Float`, fits in Apple Silicon SLC/L2).
const HI_T_W: u32 = 512;
const HI_T_H: u32 = 256;
/// Mip levels allocated (`0..4`: `512×256` down to `64×32`).
const HI_T_MIPS: u32 = 4;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SliceUniform {
    slice_index: u32,
    num_slices: u32,
    hi_t_w: u32,
    hi_t_h: u32,
}

/// Per-mesh buffers and bind groups for Hi-T culling and stream compaction.
#[derive(Debug)]
pub(super) struct MeshCull {
    compacted_buf: wgpu::Buffer,
    accum_bg: wgpu::BindGroup,
    cull_bg: wgpu::BindGroup,
    compact_count_bg: wgpu::BindGroup,
    compact_prefix_bg: wgpu::BindGroup,
    compact_scatter_bg: wgpu::BindGroup,
}

impl MeshCull {
    /// Dense compacted `ProjectedSplat` instance buffer (48 bytes/splat).
    #[inline]
    pub(super) fn compacted_buffer(&self) -> &wgpu::Buffer {
        &self.compacted_buf
    }
}

/// Shared Hi-T `R16Float` pyramid and compaction pipelines owned by [`super::SplatPass`].
#[derive(Debug)]
pub(super) struct CullPipeline {
    accum_bgl: wgpu::BindGroupLayout,
    cull_bgl: wgpu::BindGroupLayout,
    compact_count_bgl: wgpu::BindGroupLayout,
    compact_prefix_bgl: wgpu::BindGroupLayout,
    compact_scatter_bgl: wgpu::BindGroupLayout,
    accum_pipeline: wgpu::RenderPipeline,
    down_pipeline: wgpu::RenderPipeline,
    cull_pipeline: wgpu::ComputePipeline,
    compact_count_pipeline: wgpu::ComputePipeline,
    compact_prefix_pipeline: wgpu::ComputePipeline,
    compact_scatter_pipeline: wgpu::ComputePipeline,
    slice_buf: wgpu::Buffer,
    mip_views: Vec<wgpu::TextureView>,
    full_view: wgpu::TextureView,
    down_bgs: Vec<wgpu::BindGroup>,
    max_splats: u32,
}

impl CullPipeline {
    pub(super) fn new(device: &wgpu::Device) -> Option<Self> {
        let limits = device.limits();
        if !supports_compute(device)
            || limits.max_compute_workgroup_size_x < WORKGROUP_SIZE
            || limits.max_compute_invocations_per_workgroup < WORKGROUP_SIZE
            || limits.max_texture_dimension_2d < HI_T_W
        {
            return None;
        }

        let hi_t_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("relic-splat-hi-t"),
            size: wgpu::Extent3d {
                width: HI_T_W,
                height: HI_T_H,
                depth_or_array_layers: 1,
            },
            mip_level_count: HI_T_MIPS,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R16Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let mip_views: Vec<wgpu::TextureView> = (0..HI_T_MIPS)
            .map(|mip| {
                hi_t_tex.create_view(&wgpu::TextureViewDescriptor {
                    base_mip_level: mip,
                    mip_level_count: Some(1),
                    ..Default::default()
                })
            })
            .collect();
        let full_view = hi_t_tex.create_view(&Default::default());

        let dyn_slice_entry = |visibility| wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: true,
                min_binding_size: wgpu::BufferSize::new(std::mem::size_of::<SliceUniform>() as u64),
            },
            count: None,
        };
        let storage = |binding, visibility, read_only| wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let float_tex = |binding, visibility| wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };

        let accum_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-splat-hit-accum-bgl"),
            entries: &[
                dyn_slice_entry(wgpu::ShaderStages::VERTEX),
                storage(1, wgpu::ShaderStages::VERTEX, true),
                storage(2, wgpu::ShaderStages::VERTEX, true),
            ],
        });
        let accum_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-splat-hit-accum-pl"),
            bind_group_layouts: &[Some(&accum_bgl)],
            immediate_size: 0,
        });
        let accum_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-splat-hit-accum-shader"),
            source: wgpu::ShaderSource::Wgsl(HI_T_ACCUM_WGSL.into()),
        });
        let accum_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("relic-splat-hit-accum-pipeline"),
            layout: Some(&accum_pl),
            vertex: wgpu::VertexState {
                module: &accum_shader,
                entry_point: Some("vs_hit_accum"),
                compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: 8,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &wgpu::vertex_attr_array![0 => Float32x2],
                })],
            },
            fragment: Some(wgpu::FragmentState {
                module: &accum_shader,
                entry_point: Some("fs_hit_accum"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::R16Float,
                    blend: Some(wgpu::BlendState {
                        color: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::One,
                            dst_factor: wgpu::BlendFactor::One,
                            operation: wgpu::BlendOperation::Add,
                        },
                        alpha: wgpu::BlendComponent::OVER,
                    }),
                    write_mask: wgpu::ColorWrites::RED,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleStrip,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let down_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-splat-hit-down-bgl"),
            entries: &[float_tex(0, wgpu::ShaderStages::FRAGMENT)],
        });
        let down_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-splat-hit-down-pl"),
            bind_group_layouts: &[Some(&down_bgl)],
            immediate_size: 0,
        });
        let down_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-splat-hit-down-shader"),
            source: wgpu::ShaderSource::Wgsl(HI_T_DOWN2_WGSL.into()),
        });
        let down_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("relic-splat-hit-down-pipeline"),
            layout: Some(&down_pl),
            vertex: wgpu::VertexState {
                module: &down_shader,
                entry_point: Some("vs_down"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &down_shader,
                entry_point: Some("fs_down"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::R16Float,
                    blend: None,
                    write_mask: wgpu::ColorWrites::RED,
                })],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        let down_bgs: Vec<wgpu::BindGroup> = (0..(HI_T_MIPS - 1) as usize)
            .map(|src_mip| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("relic-splat-hit-down-bg"),
                    layout: &down_bgl,
                    entries: &[wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&mip_views[src_mip]),
                    }],
                })
            })
            .collect();

        let make_compute = |label, wgsl: &str, entry, bgl: &wgpu::BindGroupLayout| {
            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[Some(bgl)],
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

        let cull_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-splat-hit-cull-bgl"),
            entries: &[
                dyn_slice_entry(wgpu::ShaderStages::COMPUTE),
                storage(1, wgpu::ShaderStages::COMPUTE, true),
                storage(2, wgpu::ShaderStages::COMPUTE, false),
                float_tex(3, wgpu::ShaderStages::COMPUTE),
            ],
        });
        let cull_pipeline = make_compute(
            "relic-splat-hit-cull",
            HI_T_CULL_WGSL,
            "cull_slice",
            &cull_bgl,
        );

        let compact_count_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-splat-compact-count-bgl"),
            entries: &[
                storage(0, wgpu::ShaderStages::COMPUTE, true),
                storage(1, wgpu::ShaderStages::COMPUTE, true),
                storage(2, wgpu::ShaderStages::COMPUTE, false),
            ],
        });
        let compact_count_pipeline = make_compute(
            "relic-splat-compact-count",
            COMPACT_COUNT_WGSL,
            "compact_count",
            &compact_count_bgl,
        );

        let compact_prefix_bgl =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("relic-splat-compact-prefix-bgl"),
                entries: &[
                    storage(0, wgpu::ShaderStages::COMPUTE, false),
                    storage(1, wgpu::ShaderStages::COMPUTE, false),
                ],
            });
        let compact_prefix_pipeline = make_compute(
            "relic-splat-compact-prefix",
            COMPACT_PREFIX_WGSL,
            "compact_prefix",
            &compact_prefix_bgl,
        );

        let compact_scatter_bgl =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("relic-splat-compact-scatter-bgl"),
                entries: &[
                    storage(0, wgpu::ShaderStages::COMPUTE, true),
                    storage(1, wgpu::ShaderStages::COMPUTE, true),
                    storage(2, wgpu::ShaderStages::COMPUTE, true),
                    storage(3, wgpu::ShaderStages::COMPUTE, false),
                ],
            });
        let compact_scatter_pipeline = make_compute(
            "relic-splat-compact-scatter",
            COMPACT_SCATTER_WGSL,
            "compact_scatter",
            &compact_scatter_bgl,
        );

        let mut slice_bytes = vec![0u8; (NUM_SLICES * SLICE_UNIFORM_STRIDE) as usize];
        for s in 0..NUM_SLICES {
            let u = SliceUniform {
                slice_index: s,
                num_slices: NUM_SLICES,
                hi_t_w: HI_T_W,
                hi_t_h: HI_T_H,
            };
            let start = (s * SLICE_UNIFORM_STRIDE) as usize;
            let bytes = bytemuck::bytes_of(&u);
            slice_bytes[start..start + bytes.len()].copy_from_slice(bytes);
        }
        let slice_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-splat-hit-slices"),
            contents: &slice_bytes,
            usage: wgpu::BufferUsages::UNIFORM,
        });

        let max_by_dispatch = limits
            .max_compute_workgroups_per_dimension
            .saturating_mul(WORKGROUP_SIZE);
        let max_by_binding = (limits.max_storage_buffer_binding_size / PROJECTED_STRIDE)
            .min(u64::from(u32::MAX)) as u32;
        Some(Self {
            accum_bgl,
            cull_bgl,
            compact_count_bgl,
            compact_prefix_bgl,
            compact_scatter_bgl,
            accum_pipeline,
            down_pipeline,
            cull_pipeline,
            compact_count_pipeline,
            compact_prefix_pipeline,
            compact_scatter_pipeline,
            slice_buf,
            mip_views,
            full_view,
            down_bgs,
            max_splats: max_by_dispatch.min(max_by_binding),
        })
    }

    pub(super) fn attach(
        &self,
        device: &wgpu::Device,
        block_sums_buf: &wgpu::Buffer,
        projected_buf: &wgpu::Buffer,
        count: u32,
    ) -> Option<MeshCull> {
        if count < 4_096 || count > self.max_splats {
            return None;
        }
        let num_wgs = count.div_ceil(WORKGROUP_SIZE);
        let compacted_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relic-splat-compacted"),
            size: u64::from(count) * PROJECTED_STRIDE,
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
                    resource: block_sums_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: projected_buf.as_entire_binding(),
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
                    resource: block_sums_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: projected_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&self.full_view),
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
                    resource: projected_buf.as_entire_binding(),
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
        let compact_scatter_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-splat-compact-scatter-bg"),
            layout: &self.compact_scatter_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: block_sums_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: projected_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wg_counts_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: compacted_buf.as_entire_binding(),
                },
            ],
        });
        Some(MeshCull {
            compacted_buf,
            accum_bg,
            cull_bg,
            compact_count_bg,
            compact_prefix_bg,
            compact_scatter_bg,
        })
    }

    pub(super) fn encode(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        quad_buf: &wgpu::Buffer,
        mesh: &MeshCull,
        count: u32,
    ) {
        let slice_len = count.div_ceil(NUM_SLICES);
        let groups = slice_len.div_ceil(WORKGROUP_SIZE);

        for s in 0..NUM_SLICES {
            let dyn_offset = s * SLICE_UNIFORM_STRIDE;
            if s > 0 {
                // 1. Rebuild 2x2 min-mip pyramid (mips 1..=5).
                for mip in 0..(HI_T_MIPS - 1) as usize {
                    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("relic-splat-hit-down"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: &self.mip_views[mip + 1],
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: None,
                        timestamp_writes: None,
                        occlusion_query_set: None,
                        multiview_mask: None,
                    });
                    pass.set_pipeline(&self.down_pipeline);
                    pass.set_bind_group(0, &self.down_bgs[mip], &[]);
                    pass.draw(0..3, 0..1);
                }
                // 2. O(1) conservative occlusion cull for slice `s`.
                let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("relic-splat-hit-cull"),
                    timestamp_writes: None,
                });
                cpass.set_pipeline(&self.cull_pipeline);
                cpass.set_bind_group(0, &mesh.cull_bg, &[dyn_offset]);
                cpass.dispatch_workgroups(groups, 1, 1);
            }
            if s + 1 < NUM_SLICES {
                // 3. Accumulate surviving splats of slice `s` into mip 0 (1x R16Float additive).
                let load = if s == 0 {
                    wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT)
                } else {
                    wgpu::LoadOp::Load
                };
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("relic-splat-hit-accum"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &self.mip_views[0],
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load,
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_pipeline(&self.accum_pipeline);
                pass.set_bind_group(0, &mesh.accum_bg, &[dyn_offset]);
                pass.set_vertex_buffer(0, quad_buf.slice(..));
                pass.draw(0..6, 0..slice_len);
            }
        }

        // 4. Compact surviving splats into `compacted_buf` and update `INDIRECT_COMPACT_OFFSET`.
        let all_groups = count.div_ceil(WORKGROUP_SIZE);
        for (pipeline, bg, g) in [
            (
                &self.compact_count_pipeline,
                &mesh.compact_count_bg,
                all_groups,
            ),
            (&self.compact_prefix_pipeline, &mesh.compact_prefix_bg, 1),
            (
                &self.compact_scatter_pipeline,
                &mesh.compact_scatter_bg,
                all_groups,
            ),
        ] {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("relic-splat-compact"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(pipeline);
            cpass.set_bind_group(0, bg, &[]);
            cpass.dispatch_workgroups(g, 1, 1);
        }
    }
}
