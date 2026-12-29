//! GPU depth sort for [`super::SplatMesh`] (`--features compute`).
//!
//! A counting sort over a 16-bit depth key: build a histogram, prefix-sum it into bucket
//! offsets (in parallel, one invocation per block of 256 buckets), and scatter each splat index
//! to its slot. The output buffer is the instance buffer
//! the render pass draws from, so the order never leaves the GPU.
//!
//! The key covers only the part of the cloud's depth range the camera can see (between its near
//! and far planes), and is logarithmic in distance whenever that part lies in front of the
//! camera, so a stray splat far away or behind the camera does not use up the precision of the
//! rest. Each bucket then spans the same fraction of its distance: `ln(far / near) / 65536`.
//!
//! Splats in the same bucket come out in an arbitrary order, so the result is not reproducible
//! splat for splat, and overlapping splats closer together than a bucket can blend in the wrong
//! order. [`super::SplatSortMode::Cpu`] orders by exact depth.

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3, Vec4};
use relic_core::Aabb;
use wgpu::util::DeviceExt;

use super::gpu_project::PROJECTED_STRIDE;
use super::wgsl::{SPLAT_SCATTER_WGSL, SPLAT_SORT_WGSL};
use crate::context::{supports_compute, uniform_entry};

const BUCKETS: u32 = 1 << 16;
const WORKGROUP_SIZE: u32 = 256;
/// Buckets per prefix-sum block; one workgroup covers all `BUCKETS / BLOCK` blocks.
const BLOCK: u32 = 256;
/// Byte offset of the 4-`u32` `DrawIndirectArgs` stored at the tail of `block_sums_buf`.
pub(super) const INDIRECT_ARGS_OFFSET: u64 = (BUCKETS / BLOCK) as u64 * 4;
/// Byte offset of the compacted 4-`u32` `DrawIndirectArgs` populated by Hi-T stream compaction.
pub(super) const INDIRECT_COMPACT_OFFSET: u64 = INDIRECT_ARGS_OFFSET + 16;

/// Uniform block for the sort + pre-cull shader (192 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
struct SortUniforms {
    /// Row 2 of `view * model`.
    depth_row: [f32; 4],
    /// `x` = nearest distance keyed, `y` = key coordinate of the farthest distance, `z` = keys
    /// per unit of key coordinate, `w` = 1 when the coordinate is logarithmic.
    range: [f32; 4],
    /// `x` = data texture width in texels, `y` = splat count, `z` = frustum_cull (0/1), `w` = 0.
    dims: [u32; 4],
    /// `x` = min_opacity threshold, `yzw` = unused.
    cull_params: [f32; 4],
    /// Model -> clip matrix (`proj * view_model`).
    clip_from_model: [[f32; 4]; 4],
    /// Normalized model-space side frustum planes (left, right, bottom, top).
    side_planes: [[f32; 4]; 4],
}

const _: () = assert!(std::mem::size_of::<SortUniforms>() == 192);

impl SortUniforms {
    fn new(
        depth_row: Vec4,
        proj: &Mat4,
        clip_from_model: &Mat4,
        side_planes: [Vec4; 4],
        bounds: Aabb,
        dims: [u32; 2],
        frustum_cull: bool,
        min_opacity: f32,
    ) -> Self {
        // The eight corners bound every center's distance, so no GPU reduction is needed.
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
        // Splats outside the camera's depth range are not drawn, so their order is irrelevant.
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
            // Nothing to tell apart: every splat gets key 0.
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
            cull_params: [min_opacity, 0.0, 0.0, 0.0],
            clip_from_model: clip_from_model.to_cols_array_2d(),
            side_planes: side_planes.map(|p| p.to_array()),
        }
    }
}

/// Distances in front of the camera at which `proj` places its near and far planes (clip depth
/// 0 and 1), or `None` for a matrix without a near plane. The far distance is infinite when the
/// matrix cannot express it: from a far/near ratio of about 2·10⁷ a perspective matrix rounds
/// to the one for an infinite far plane.
fn visible_distances(proj: &Mat4) -> Option<(f32, f32)> {
    // clip.z = a·z + b and clip.w = c·z + d for a view-space point at depth z.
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

/// Per-mesh buffers and bindings for the sort and fused projection.
#[derive(Debug)]
pub(super) struct MeshSort {
    uniform_buf: wgpu::Buffer,
    buckets_buf: wgpu::Buffer,
    block_sums_buf: wgpu::Buffer,
    projected_buf: wgpu::Buffer,
    sort_bg: wgpu::BindGroup,
    scatter_bg: wgpu::BindGroup,
}

impl MeshSort {
    /// Indirect draw buffer (`DrawIndirectArgs` at [`INDIRECT_ARGS_OFFSET`]).
    #[inline]
    pub(super) fn indirect_buffer(&self) -> &wgpu::Buffer {
        &self.block_sums_buf
    }

    /// Pre-projected `ProjectedSplat` instance buffer (32 bytes/splat).
    #[inline]
    pub(super) fn projected_buffer(&self) -> &wgpu::Buffer {
        &self.projected_buf
    }
}

/// The five compute pipelines, shared by every mesh.
#[derive(Debug)]
pub(super) struct SortPipelines {
    sort_layout: wgpu::BindGroupLayout,
    scatter_layout: wgpu::BindGroupLayout,
    count_keys: wgpu::ComputePipeline,
    scan_blocks: wgpu::ComputePipeline,
    scan_block_sums: wgpu::ComputePipeline,
    add_block_offsets: wgpu::ComputePipeline,
    scatter: wgpu::ComputePipeline,
    max_splats: u32,
}

impl SortPipelines {
    /// Compiles the sort, or returns `None` when the device cannot run it.
    pub(super) fn new(device: &wgpu::Device) -> Option<Self> {
        let limits = device.limits();
        if !supports_compute(device)
            || limits.max_compute_workgroup_size_x < WORKGROUP_SIZE
            || limits.max_compute_invocations_per_workgroup < WORKGROUP_SIZE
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
            binding: 1,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Uint,
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let sort_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-splat-sort-bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::COMPUTE),
                tex_entry,
                storage(2, false),
                storage(3, false),
                storage(4, false),
            ],
        });
        let scatter_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-splat-scatter-bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::COMPUTE),
                tex_entry,
                storage(2, true),
                storage(3, false),
                storage(4, false),
                uniform_entry(5, wgpu::ShaderStages::COMPUTE),
                storage(6, false),
            ],
        });
        let sort_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-splat-sort-pl"),
            bind_group_layouts: &[Some(&sort_layout)],
            immediate_size: 0,
        });
        let scatter_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-splat-scatter-pl"),
            bind_group_layouts: &[Some(&scatter_layout)],
            immediate_size: 0,
        });
        let sort_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-splat-sort-shader"),
            source: wgpu::ShaderSource::Wgsl(SPLAT_SORT_WGSL.into()),
        });
        let scatter_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-splat-scatter-shader"),
            source: wgpu::ShaderSource::Wgsl(SPLAT_SCATTER_WGSL.into()),
        });
        let sort_pipe = |entry_point| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("relic-splat-sort"),
                layout: Some(&sort_pl),
                module: &sort_module,
                entry_point: Some(entry_point),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let scatter = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("relic-splat-scatter"),
            layout: Some(&scatter_pl),
            module: &scatter_module,
            entry_point: Some("scatter"),
            compilation_options: Default::default(),
            cache: None,
        });
        let max_by_dispatch = limits
            .max_compute_workgroups_per_dimension
            .saturating_mul(WORKGROUP_SIZE);
        let max_by_binding = (limits.max_storage_buffer_binding_size / PROJECTED_STRIDE)
            .min(u64::from(u32::MAX)) as u32;
        Some(Self {
            count_keys: sort_pipe("count_keys"),
            scan_blocks: sort_pipe("scan_blocks"),
            scan_block_sums: sort_pipe("scan_block_sums"),
            add_block_offsets: sort_pipe("add_block_offsets"),
            scatter,
            sort_layout,
            scatter_layout,
            max_splats: max_by_dispatch.min(max_by_binding),
        })
    }

    /// Allocates the sort's buffers for a mesh of `count` splats whose order lives in
    /// `order_buf`, or returns `None` when the mesh is empty or too large to dispatch.
    pub(super) fn attach(
        &self,
        device: &wgpu::Device,
        splat_uniform_buf: &wgpu::Buffer,
        data_view: &wgpu::TextureView,
        order_buf: &wgpu::Buffer,
        count: u32,
    ) -> Option<MeshSort> {
        if count == 0 || count > self.max_splats {
            return None;
        }
        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-splat-sort-uniforms"),
            contents: bytemuck::bytes_of(&SortUniforms::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let keys_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relic-splat-sort-keys"),
            size: u64::from(count) * 4,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let buckets_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relic-splat-sort-buckets"),
            size: u64::from(BUCKETS) * 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut block_sums_init = vec![0u32; (BUCKETS / BLOCK) as usize + 8];
        let base = (BUCKETS / BLOCK) as usize;
        block_sums_init[base] = 6;
        block_sums_init[base + 1] = count;
        block_sums_init[base + 4] = 6;
        block_sums_init[base + 5] = count;
        let block_sums_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-splat-sort-block-sums"),
            contents: bytemuck::cast_slice(&block_sums_init),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_DST,
        });
        let projected_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relic-splat-projected"),
            size: u64::from(count) * PROJECTED_STRIDE,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::VERTEX,
            mapped_at_creation: false,
        });
        let sort_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-splat-sort-bg"),
            layout: &self.sort_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(data_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: keys_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: buckets_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: block_sums_buf.as_entire_binding(),
                },
            ],
        });
        let scatter_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-splat-scatter-bg"),
            layout: &self.scatter_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(data_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: keys_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: buckets_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: order_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: splat_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: projected_buf.as_entire_binding(),
                },
            ],
        });
        Some(MeshSort {
            uniform_buf,
            buckets_buf,
            block_sums_buf,
            projected_buf,
            sort_bg,
            scatter_bg,
        })
    }

    /// Records a pre-culled sort of `mesh` along `depth_row` into `encoder`, keyed over the depth
    /// range `proj` shows, and populates both the indirect draw arguments and pre-projected
    /// instance buffer for surviving splats.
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
            frustum_cull,
            min_opacity,
        );
        queue.write_buffer(&mesh.uniform_buf, 0, bytemuck::bytes_of(&uniforms));
        encoder.clear_buffer(&mesh.buckets_buf, 0, None);

        let groups = dims[1].div_ceil(WORKGROUP_SIZE);
        let bucket_blocks = BUCKETS / BLOCK;
        for (pipeline, bg, groups) in [
            (&self.count_keys, &mesh.sort_bg, groups),
            (&self.scan_blocks, &mesh.sort_bg, bucket_blocks),
            (&self.scan_block_sums, &mesh.sort_bg, 1),
            (&self.add_block_offsets, &mesh.sort_bg, bucket_blocks),
            (&self.scatter, &mesh.scatter_bg, groups),
        ] {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("relic-splat-sort"),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, bg, &[]);
            pass.dispatch_workgroups(groups, 1, 1);
        }
    }
}
