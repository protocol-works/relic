//! GPU depth sort for [`super::SplatMesh`] (`--features compute`).
//!
//! A counting sort over a 16-bit depth key: build a histogram, prefix-sum it into bucket
//! offsets (in parallel, one invocation per block of 256 buckets), and scatter each splat index
//! to its slot. The output buffer is the instance buffer
//! the render pass draws from, so the order never leaves the GPU.
//!
//! Splats whose depths fall in the same bucket (1/65536 of the cloud's depth range) come out in
//! an arbitrary order. That is invisible when blending, but it means the result is not
//! reproducible splat for splat; [`super::SplatSortMode::Cpu`] is.

use bytemuck::{Pod, Zeroable};
use glam::{Vec3, Vec4};
use relic_core::Aabb;
use wgpu::util::DeviceExt;

use super::wgsl::SPLAT_SORT_WGSL;
use crate::context::{supports_compute, uniform_entry};

const BUCKETS: u32 = 1 << 16;
const WORKGROUP_SIZE: u32 = 256;
/// Buckets per prefix-sum block; one workgroup covers all `BUCKETS / BLOCK` blocks.
const BLOCK: u32 = 256;

/// Uniform block for the sort shader (48 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
struct SortUniforms {
    /// Row 2 of `view * model`.
    depth_row: [f32; 4],
    /// `x` = view z of the farthest point, `y` = keys per unit of depth.
    range: [f32; 4],
    /// `x` = data texture width in texels, `y` = splat count.
    dims: [u32; 4],
}

const _: () = assert!(std::mem::size_of::<SortUniforms>() == 48);

impl SortUniforms {
    fn new(depth_row: Vec4, bounds: Aabb, dims: [u32; 2]) -> Self {
        // The eight corners bound every center's depth, so no GPU reduction is needed.
        let (mut far, mut near) = (f32::INFINITY, f32::NEG_INFINITY);
        for corner in 0..8u32 {
            let pick = |bit: u32, lo: f32, hi: f32| if corner >> bit & 1 == 0 { lo } else { hi };
            let p = Vec3::new(
                pick(0, bounds.min.x, bounds.max.x),
                pick(1, bounds.min.y, bounds.max.y),
                pick(2, bounds.min.z, bounds.max.z),
            );
            let z = depth_row.dot(p.extend(1.0));
            far = far.min(z);
            near = near.max(z);
        }
        let span = near - far;
        let scale = if span > 0.0 && span.is_finite() {
            (BUCKETS - 1) as f32 / span
        } else {
            0.0
        };
        Self {
            depth_row: depth_row.to_array(),
            range: [if far.is_finite() { far } else { 0.0 }, scale, 0.0, 0.0],
            dims: [dims[0], dims[1], 0, 0],
        }
    }
}

/// Per-mesh buffers and bindings for the sort.
#[derive(Debug)]
pub(super) struct MeshSort {
    uniform_buf: wgpu::Buffer,
    buckets_buf: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
}

/// The four compute pipelines, shared by every mesh.
#[derive(Debug)]
pub(super) struct SortPipelines {
    layout: wgpu::BindGroupLayout,
    count_keys: wgpu::ComputePipeline,
    sum_blocks: wgpu::ComputePipeline,
    prefix_sum: wgpu::ComputePipeline,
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
        let storage = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-splat-sort-bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::COMPUTE),
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                storage(2),
                storage(3),
                storage(4),
                storage(5),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-splat-sort-pl"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-splat-sort-shader"),
            source: wgpu::ShaderSource::Wgsl(SPLAT_SORT_WGSL.into()),
        });
        let pipeline = |entry_point| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("relic-splat-sort"),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some(entry_point),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let max_groups = limits.max_compute_workgroups_per_dimension;
        Some(Self {
            count_keys: pipeline("count_keys"),
            sum_blocks: pipeline("sum_blocks"),
            prefix_sum: pipeline("prefix_sum"),
            scatter: pipeline("scatter"),
            layout,
            max_splats: max_groups.saturating_mul(WORKGROUP_SIZE),
        })
    }

    /// Allocates the sort's buffers for a mesh of `count` splats whose order lives in
    /// `order_buf`, or returns `None` when the mesh is empty or too large to dispatch.
    pub(super) fn attach(
        &self,
        device: &wgpu::Device,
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
        let block_sums_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relic-splat-sort-block-sums"),
            size: u64::from(BUCKETS / BLOCK) * 4,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-splat-sort-bg"),
            layout: &self.layout,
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
                    resource: block_sums_buf.as_entire_binding(),
                },
            ],
        });
        Some(MeshSort {
            uniform_buf,
            buckets_buf,
            bind_group,
        })
    }

    /// Records a sort of `mesh` along `depth_row` into `encoder`. `dims` is the data texture
    /// width and the splat count.
    pub(super) fn encode(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        mesh: &MeshSort,
        depth_row: Vec4,
        bounds: Aabb,
        dims: [u32; 2],
    ) {
        let uniforms = SortUniforms::new(depth_row, bounds, dims);
        queue.write_buffer(&mesh.uniform_buf, 0, bytemuck::bytes_of(&uniforms));
        encoder.clear_buffer(&mesh.buckets_buf, 0, None);

        let groups = dims[1].div_ceil(WORKGROUP_SIZE);
        // One pass per stage: each reads what the previous one wrote.
        for (pipeline, groups) in [
            (&self.count_keys, groups),
            (&self.sum_blocks, 1),
            (&self.prefix_sum, 1),
            (&self.scatter, groups),
        ] {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("relic-splat-sort"),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &mesh.bind_group, &[]);
            pass.dispatch_workgroups(groups, 1, 1);
        }
    }
}
