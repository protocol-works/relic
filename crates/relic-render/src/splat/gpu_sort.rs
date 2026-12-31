//! GPU depth sort for [`super::SplatMesh`] (`--features compute`).
//!
//! A 2-pass 8-bit workgroup-tiled LSD radix sort over a 16-bit logarithmic depth key:
//! - Pass 0 fuses exact 2D oriented-ellipse frustum/opacity pre-culling, 8-byte EWA screen
//!   footprint packing (`footprints[index]`), 16-bit depth key quantization, and a 256-bin
//!   workgroup-shared histogram (`1 KB` shared memory, zero global atomics).
//! - Pass 1 builds per-tile high-byte histograms over the compacted survivors and stably scatters
//!   the back-to-front draw order straight into `order_buf`.

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3, Vec4};
use relic_core::Aabb;
use wgpu::util::DeviceExt;

use super::gpu_sort_wgsl::{
    SPLAT_HIST0_WGSL, SPLAT_HIST1_WGSL, SPLAT_SCAN_WGSL, SPLAT_SCATTER0_WGSL, SPLAT_SCATTER1_WGSL,
};
use crate::context::{supports_compute, uniform_entry};

const BUCKETS: u32 = 1 << 16;
const RADIX: u32 = 256;
const WORKGROUP_SIZE: u32 = 256;
const TILE_SIZE: u32 = 1024;
const MAX_PACKED_SPLATS: u32 = 1 << 24;
const SCATTER_WG_BYTES: u32 = 10_240;
/// Minimum splat count at which EWA screen footprints and compute Hi-T culling engage.
pub(super) const HI_T_MIN_SPLATS: u32 = 4_096;
/// Byte offset of the 4-`u32` `DrawIndirectArgs` stored at the head of `block_sums_buf`.
pub(super) const INDIRECT_ARGS_OFFSET: u64 = 0;
/// Byte offset of the compacted 4-`u32` `DrawIndirectArgs` populated by Hi-T stream compaction.
pub(super) const INDIRECT_COMPACT_OFFSET: u64 = 16;

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
struct SortUniforms {
    depth_row: [f32; 4],
    range: [f32; 4],
    dims: [u32; 4],
    cull_params: [f32; 4],
    clip_from_model: [[f32; 4]; 4],
    side_planes: [[f32; 4]; 4],
}

const _: () = assert!(std::mem::size_of::<SortUniforms>() == 192);

impl SortUniforms {
    #[expect(
        clippy::too_many_arguments,
        reason = "SortUniforms packs camera depth row, matrices, planes, bounds, dims, and pre-cull settings"
    )]
    fn new(
        depth_row: Vec4,
        proj: &Mat4,
        clip_from_model: &Mat4,
        side_planes: [Vec4; 4],
        bounds: Aabb,
        dims: [u32; 2],
        num_tiles: u32,
        frustum_cull: bool,
        min_opacity: f32,
        emit_footprints: bool,
    ) -> Self {
        let (mut near, mut far) = (f32::INFINITY, f32::NEG_INFINITY);
        for corner in 0..8u32 {
            let pick = |bit: u32, lo: f32, hi: f32| if corner >> bit & 1 == 0 { lo } else { hi };
            let p = Vec3::new(
                pick(0, bounds.min.x, bounds.max.x),
                pick(1, bounds.min.y, bounds.max.y),
                pick(2, bounds.min.z, bounds.max.z),
            );
            let distance = -depth_row.dot(p.extend(1.0));
            near = near.min(distance);
            far = far.max(distance);
        }
        if let Some((visible_near, visible_far)) = visible_distances(proj) {
            near = near.max(visible_near);
            far = far.min(visible_far);
        }
        let logarithmic = near > 0.0;
        let span = if logarithmic {
            (far / near).ln()
        } else {
            far - near
        };
        let range = if span > 0.0 && span.is_finite() && near.is_finite() {
            let scale = (BUCKETS - 1) as f32 / span;
            [near, span, scale, f32::from(u8::from(logarithmic))]
        } else {
            [0.0; 4]
        };
        let w_shift = if dims[0].is_power_of_two() {
            dims[0].trailing_zeros()
        } else {
            0
        };
        Self {
            depth_row: depth_row.to_array(),
            range,
            dims: [dims[0], dims[1], u32::from(frustum_cull), w_shift],
            cull_params: [
                min_opacity,
                f32::from_bits(num_tiles),
                f32::from(u8::from(emit_footprints)),
                0.0,
            ],
            clip_from_model: clip_from_model.to_cols_array_2d(),
            side_planes: side_planes.map(|p| p.to_array()),
        }
    }
}

fn visible_distances(proj: &Mat4) -> Option<(f32, f32)> {
    let (a, b) = (proj.z_axis.z, proj.w_axis.z);
    let (c, d) = (proj.z_axis.w, proj.w_axis.w);
    let near = b / a;
    let far = -(d - b) / (a - c);
    let far = if far.is_finite() && far > near {
        far
    } else {
        f32::INFINITY
    };
    near.is_finite().then_some((near, far))
}

/// Per-mesh buffers and bind groups for the 2-pass 8-bit GPU radix sort.
#[derive(Debug)]
pub(super) struct MeshSort {
    uniform_buf: wgpu::Buffer,
    block_sums_buf: wgpu::Buffer,
    footprints_buf: wgpu::Buffer,
    hist0_bg: wgpu::BindGroup,
    scan_bg: wgpu::BindGroup,
    scatter0_bg: wgpu::BindGroup,
    hist1_bg: wgpu::BindGroup,
    scatter1_bg: wgpu::BindGroup,
    num_tiles: u32,
    emit_footprints: bool,
}

impl MeshSort {
    /// Indirect draw buffer (`DrawIndirectArgs` at [`INDIRECT_ARGS_OFFSET`]).
    #[inline]
    pub(super) fn indirect_buffer(&self) -> &wgpu::Buffer {
        &self.block_sums_buf
    }

    /// 8-byte per-splat EWA screen footprint buffer (`vec2<u32>`).
    #[inline]
    pub(super) fn footprints_buffer(&self) -> &wgpu::Buffer {
        &self.footprints_buf
    }
}

/// Shared compute pipelines for the 2-pass 8-bit workgroup-tiled radix sort.
#[derive(Debug)]
pub(super) struct SortPipelines {
    hist0_bgl: wgpu::BindGroupLayout,
    scan_bgl: wgpu::BindGroupLayout,
    scatter0_bgl: wgpu::BindGroupLayout,
    hist1_bgl: wgpu::BindGroupLayout,
    scatter1_bgl: wgpu::BindGroupLayout,
    hist0: wgpu::ComputePipeline,
    scan_blocks: wgpu::ComputePipeline,
    scan_block_sums: wgpu::ComputePipeline,
    add_block_offsets: wgpu::ComputePipeline,
    scatter0: wgpu::ComputePipeline,
    hist1: wgpu::ComputePipeline,
    scatter1: wgpu::ComputePipeline,
    max_splats: u32,
}

impl SortPipelines {
    /// Compiles the sort pipelines, or returns `None` when the device cannot run them.
    pub(super) fn new(device: &wgpu::Device) -> Option<Self> {
        let limits = device.limits();
        if !supports_compute(device)
            || limits.max_compute_workgroup_size_x < WORKGROUP_SIZE
            || limits.max_compute_invocations_per_workgroup < WORKGROUP_SIZE
            || limits.max_compute_workgroup_storage_size < SCATTER_WG_BYTES
            || limits.max_storage_buffers_per_shader_stage < 3
        {
            return None;
        }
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
        let tex_entry = wgpu::BindGroupLayoutEntry {
            binding: 2,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Uint,
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };

        let hist0_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-splat-hist0-bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::COMPUTE),
                uniform_entry(1, wgpu::ShaderStages::COMPUTE),
                tex_entry,
                storage(3, false),
                storage(4, false),
                storage(5, false),
            ],
        });
        let scan_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-splat-scan-bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::COMPUTE),
                storage(1, false),
                storage(2, false),
            ],
        });
        let scatter0_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-splat-scatter0-bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::COMPUTE),
                storage(1, true),
                storage(2, true),
                storage(3, false),
            ],
        });
        let hist1_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-splat-hist1-bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::COMPUTE),
                storage(1, true),
                storage(2, true),
                storage(3, false),
            ],
        });
        let scatter1_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-splat-scatter1-bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::COMPUTE),
                storage(1, true),
                storage(2, true),
                storage(3, false),
            ],
        });

        let compile = |label: &str, bgl: &wgpu::BindGroupLayout, wgsl: &str, entry: &str| {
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

        let scan_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-splat-scan-pl"),
            bind_group_layouts: &[Some(&scan_bgl)],
            immediate_size: 0,
        });
        let scan_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-splat-scan-shader"),
            source: wgpu::ShaderSource::Wgsl(SPLAT_SCAN_WGSL.into()),
        });
        let make_scan = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("relic-splat-scan"),
                layout: Some(&scan_pl),
                module: &scan_module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };

        let max_by_dispatch = limits
            .max_compute_workgroups_per_dimension
            .saturating_mul(TILE_SIZE);
        let max_by_binding =
            (limits.max_storage_buffer_binding_size / 8).min(u64::from(u32::MAX)) as u32;
        let max_by_hist = ((limits.max_storage_buffer_binding_size / 4).saturating_sub(4)
            / u64::from(RADIX))
        .saturating_mul(u64::from(TILE_SIZE))
        .min(u64::from(u32::MAX)) as u32;

        Some(Self {
            hist0: compile(
                "relic-splat-hist0",
                &hist0_bgl,
                SPLAT_HIST0_WGSL,
                "cull_key_hist0",
            ),
            scan_blocks: make_scan("scan_blocks"),
            scan_block_sums: make_scan("scan_block_sums"),
            add_block_offsets: make_scan("add_block_offsets"),
            scatter0: compile(
                "relic-splat-scatter0",
                &scatter0_bgl,
                SPLAT_SCATTER0_WGSL,
                "scatter0",
            ),
            hist1: compile("relic-splat-hist1", &hist1_bgl, SPLAT_HIST1_WGSL, "hist1"),
            scatter1: compile(
                "relic-splat-scatter1",
                &scatter1_bgl,
                SPLAT_SCATTER1_WGSL,
                "scatter1",
            ),
            hist0_bgl,
            scan_bgl,
            scatter0_bgl,
            hist1_bgl,
            scatter1_bgl,
            max_splats: max_by_dispatch
                .min(max_by_binding)
                .min(max_by_hist)
                .min(MAX_PACKED_SPLATS),
        })
    }

    /// Allocates GPU sort buffers for a mesh of `count` splats.
    pub(super) fn attach(
        &self,
        device: &wgpu::Device,
        splat_uniform_buf: &wgpu::Buffer,
        data_view: &wgpu::TextureView,
        order_buf: &wgpu::Buffer,
        count: u32,
        enable_hi_t: bool,
    ) -> Option<MeshSort> {
        if count == 0 || count > self.max_splats {
            return None;
        }
        let emit_footprints = enable_hi_t && count >= HI_T_MIN_SPLATS;
        let num_tiles = count.div_ceil(TILE_SIZE).max(1);
        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-splat-sort-uniforms"),
            contents: bytemuck::bytes_of(&SortUniforms::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let keys_a_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relic-splat-sort-keys-a"),
            size: u64::from(count) * 4,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let intermediate_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relic-splat-sort-intermediate"),
            size: u64::from(count) * 4,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let tile_hists_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relic-splat-sort-tile-hists"),
            size: (u64::from(RADIX) * u64::from(num_tiles) + 4) * 4,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let foot_count = if emit_footprints { count } else { 1 };
        let footprints_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relic-splat-footprints"),
            size: u64::from(foot_count) * 8,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let mut block_sums_init = vec![0u32; num_tiles as usize + 8];
        block_sums_init[0] = 6;
        block_sums_init[1] = count;
        block_sums_init[4] = 6;
        block_sums_init[5] = count;
        let block_sums_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-splat-sort-block-sums"),
            contents: bytemuck::cast_slice(&block_sums_init),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        });

        let hist0_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-splat-hist0-bg"),
            layout: &self.hist0_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: splat_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(data_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: keys_a_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: tile_hists_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: footprints_buf.as_entire_binding(),
                },
            ],
        });
        let scan_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-splat-scan-bg"),
            layout: &self.scan_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: tile_hists_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: block_sums_buf.as_entire_binding(),
                },
            ],
        });
        let scatter0_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-splat-scatter0-bg"),
            layout: &self.scatter0_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: keys_a_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: tile_hists_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: intermediate_buf.as_entire_binding(),
                },
            ],
        });
        let hist1_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-splat-hist1-bg"),
            layout: &self.hist1_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: intermediate_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: block_sums_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: tile_hists_buf.as_entire_binding(),
                },
            ],
        });
        let scatter1_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-splat-scatter1-bg"),
            layout: &self.scatter1_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: intermediate_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: tile_hists_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: order_buf.as_entire_binding(),
                },
            ],
        });

        Some(MeshSort {
            uniform_buf,
            block_sums_buf,
            footprints_buf,
            hist0_bg,
            scan_bg,
            scatter0_bg,
            hist1_bg,
            scatter1_bg,
            num_tiles,
            emit_footprints,
        })
    }

    /// Encodes the 2-pass 8-bit workgroup-tiled GPU radix sort inside a single `ComputePass`.
    #[expect(
        clippy::too_many_arguments,
        reason = "GPU sort dispatch receives command/queue handles, matrices, planes, bounds, dims, and pre-cull config"
    )]
    pub(super) fn encode(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        mesh: &MeshSort,
        depth_row: Vec4,
        proj: &Mat4,
        clip_from_model: &Mat4,
        side_planes: [Vec4; 4],
        bounds: Aabb,
        dims: [u32; 2],
        frustum_cull: bool,
        min_opacity: f32,
    ) {
        let uniforms = SortUniforms::new(
            depth_row,
            proj,
            clip_from_model,
            side_planes,
            bounds,
            dims,
            mesh.num_tiles,
            frustum_cull,
            min_opacity,
            mesh.emit_footprints,
        );
        queue.write_buffer(&mesh.uniform_buf, 0, bytemuck::bytes_of(&uniforms));

        let num_tiles = mesh.num_tiles;
        let scan_groups = (RADIX * num_tiles).div_ceil(WORKGROUP_SIZE);

        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("relic-splat-radix-sort"),
            timestamp_writes: None,
        });

        pass.set_pipeline(&self.hist0);
        pass.set_bind_group(0, &mesh.hist0_bg, &[]);
        pass.dispatch_workgroups(num_tiles, 1, 1);

        pass.set_pipeline(&self.scan_blocks);
        pass.set_bind_group(0, &mesh.scan_bg, &[]);
        pass.dispatch_workgroups(scan_groups, 1, 1);

        pass.set_pipeline(&self.scan_block_sums);
        pass.dispatch_workgroups(1, 1, 1);

        pass.set_pipeline(&self.add_block_offsets);
        pass.dispatch_workgroups(scan_groups, 1, 1);

        pass.set_pipeline(&self.scatter0);
        pass.set_bind_group(0, &mesh.scatter0_bg, &[]);
        pass.dispatch_workgroups(num_tiles, 1, 1);

        pass.set_pipeline(&self.hist1);
        pass.set_bind_group(0, &mesh.hist1_bg, &[]);
        pass.dispatch_workgroups(num_tiles, 1, 1);

        pass.set_pipeline(&self.scan_blocks);
        pass.set_bind_group(0, &mesh.scan_bg, &[]);
        pass.dispatch_workgroups(scan_groups, 1, 1);

        pass.set_pipeline(&self.scan_block_sums);
        pass.dispatch_workgroups(1, 1, 1);

        pass.set_pipeline(&self.add_block_offsets);
        pass.dispatch_workgroups(scan_groups, 1, 1);

        pass.set_pipeline(&self.scatter1);
        pass.set_bind_group(0, &mesh.scatter1_bg, &[]);
        pass.dispatch_workgroups(num_tiles, 1, 1);
    }
}
