//! Hardware WebGPU compute backend (`#[cfg(feature = "compute")]`, `<= 4` storage buffers per
//! stage) for [`super::GpuDrivenBindlessCuller`].

use std::num::NonZeroU64;
use std::sync::atomic::{AtomicU32, Ordering};

use bytemuck::{Pod, Zeroable};
use glam::Mat4;
use relic_core::{Camera, Frustum, Projection};

use super::gpu_cull::{GpuCullBounds, GpuDrivenBindlessConfig, GpuDrivenBindlessStats};
use super::gpu_cull_wgsl::{
    BINDLESS_CULL_COMPACT_WGSL, BINDLESS_CULL_PREP_WGSL, BINDLESS_CULL_TEST_WGSL,
};
use super::pass::alloc_buffer;
use super::{BindlessDrawBatch, BindlessDrawInstance, BindlessMeshPass};
use crate::compute::{HIZ_FORMAT, HiZPyramid};
use crate::context::{RenderError, supports_compute};

const WORKGROUP_SIZE: u32 = 64;
const UNIFORM_RING_SLOTS: u32 = 256;
const HIZ_DEPTH_EPSILON: f32 = 2e-5;
const INITIAL_MESH_CAPACITY: usize = 32;
const INITIAL_INSTANCE_CAPACITY: usize = 64;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct GpuBindlessMeshSlice {
    info: [u32; 4],
}

const _: () = assert!(std::mem::size_of::<GpuBindlessMeshSlice>() == 16);

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct BindlessCullUniforms {
    frustum_planes: [[f32; 4]; 6],
    hiz_view: [[f32; 4]; 4],
    hiz_view_proj: [[f32; 4]; 4],
    hiz_clip: [f32; 4],
    cull_eye: [f32; 4],
    lod_distances: [f32; 4],
    hiz_info: [u32; 4],
    counts_flags: [u32; 4],
}

const _: () = {
    assert!(std::mem::size_of::<BindlessCullUniforms>() == 304);
    assert!(std::mem::size_of::<BindlessCullUniforms>().is_multiple_of(16));
};

#[derive(Debug)]
pub(super) struct GpuDrivenCullCompute {
    prep_bgl: wgpu::BindGroupLayout,
    reset_pipeline: wgpu::ComputePipeline,
    prefix_pipeline: wgpu::ComputePipeline,
    test_bgl: wgpu::BindGroupLayout,
    test_pipeline: wgpu::ComputePipeline,
    compact_bgl: wgpu::BindGroupLayout,
    compact_pipeline: wgpu::ComputePipeline,
    uniform_buf: wgpu::Buffer,
    uniform_stride: u64,
    uniform_cursor: AtomicU32,
    _dummy_hiz_tex: wgpu::Texture,
    dummy_hiz_view: wgpu::TextureView,
    src_instances_buf: wgpu::Buffer,
    src_instances_cap: usize,
    bounds_buf: wgpu::Buffer,
    bounds_cap: usize,
    vis_records_buf: wgpu::Buffer,
    vis_records_cap: usize,
    mesh_slices_buf: wgpu::Buffer,
    mesh_cap: usize,
    mesh_state_buf: wgpu::Buffer,
    uploaded_slice_rev: u64,
    has_dispatched: bool,
}

impl GpuDrivenCullCompute {
    pub(super) fn try_new(device: &wgpu::Device) -> Option<Self> {
        if !supports_compute(device) {
            return None;
        }
        rune_wgsl_gpu::install();

        let dyn_uniform = wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: true,
                min_binding_size: NonZeroU64::new(
                    std::mem::size_of::<BindlessCullUniforms>() as u64
                ),
            },
            count: None,
        };
        let storage_bgl_entry =
            |binding: u32, read_only: bool, min_bytes: usize| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only },
                    has_dynamic_offset: false,
                    min_binding_size: NonZeroU64::new(min_bytes.max(4) as u64),
                },
                count: None,
            };

        let prep_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-bindless-cull-prep-bgl"),
            entries: &[
                dyn_uniform,
                storage_bgl_entry(1, true, std::mem::size_of::<GpuBindlessMeshSlice>()),
                storage_bgl_entry(2, false, 32),
                storage_bgl_entry(3, false, 20),
                storage_bgl_entry(4, false, 4),
            ],
        });
        let prep_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-bindless-cull-prep-pl"),
            bind_group_layouts: &[Some(&prep_bgl)],
            immediate_size: 0,
        });
        let prep_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-bindless-cull-prep-shader"),
            source: wgpu::ShaderSource::Wgsl(BINDLESS_CULL_PREP_WGSL.into()),
        });
        let reset_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("relic-bindless-cull-reset-pipeline"),
            layout: Some(&prep_pl),
            module: &prep_module,
            entry_point: Some("cs_bindless_reset"),
            compilation_options: Default::default(),
            cache: None,
        });
        let prefix_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("relic-bindless-cull-prefix-pipeline"),
            layout: Some(&prep_pl),
            module: &prep_module,
            entry_point: Some("cs_bindless_prefix_indirect"),
            compilation_options: Default::default(),
            cache: None,
        });

        let test_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-bindless-cull-test-bgl"),
            entries: &[
                dyn_uniform,
                storage_bgl_entry(1, true, std::mem::size_of::<GpuCullBounds>()),
                storage_bgl_entry(2, false, 32),
                storage_bgl_entry(3, false, 16),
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
        let test_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-bindless-cull-test-pl"),
            bind_group_layouts: &[Some(&test_bgl)],
            immediate_size: 0,
        });
        let test_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-bindless-cull-test-shader"),
            source: wgpu::ShaderSource::Wgsl(BINDLESS_CULL_TEST_WGSL.into()),
        });
        let test_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("relic-bindless-cull-test-pipeline"),
            layout: Some(&test_pl),
            module: &test_module,
            entry_point: Some("cs_bindless_cull"),
            compilation_options: Default::default(),
            cache: None,
        });

        let compact_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-bindless-cull-compact-bgl"),
            entries: &[
                dyn_uniform,
                storage_bgl_entry(1, true, std::mem::size_of::<BindlessDrawInstance>()),
                storage_bgl_entry(2, true, 32),
                storage_bgl_entry(3, true, 16),
                storage_bgl_entry(4, false, std::mem::size_of::<BindlessDrawInstance>()),
            ],
        });
        let compact_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-bindless-cull-compact-pl"),
            bind_group_layouts: &[Some(&compact_bgl)],
            immediate_size: 0,
        });
        let compact_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-bindless-cull-compact-shader"),
            source: wgpu::ShaderSource::Wgsl(BINDLESS_CULL_COMPACT_WGSL.into()),
        });
        let compact_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("relic-bindless-cull-compact-pipeline"),
            layout: Some(&compact_pl),
            module: &compact_module,
            entry_point: Some("cs_bindless_compact"),
            compilation_options: Default::default(),
            cache: None,
        });

        let align = u64::from(device.limits().min_uniform_buffer_offset_alignment.max(256));
        let struct_bytes = std::mem::size_of::<BindlessCullUniforms>() as u64;
        let uniform_stride = struct_bytes.div_ceil(align) * align;
        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relic-bindless-cull-uniforms"),
            size: uniform_stride * u64::from(UNIFORM_RING_SLOTS),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let dummy_hiz_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("relic-bindless-cull-dummy-hiz"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: HIZ_FORMAT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let dummy_hiz_view = dummy_hiz_tex.create_view(&wgpu::TextureViewDescriptor {
            label: Some("relic-bindless-cull-dummy-hiz-array"),
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            base_array_layer: 0,
            array_layer_count: Some(1),
            ..Default::default()
        });

        let src_instances_buf = alloc_buffer::<BindlessDrawInstance>(
            device,
            "relic-bindless-cull-src-instances",
            INITIAL_INSTANCE_CAPACITY,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        let bounds_buf = alloc_buffer::<GpuCullBounds>(
            device,
            "relic-bindless-cull-bounds",
            INITIAL_INSTANCE_CAPACITY,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        let vis_records_buf = alloc_buffer::<[u32; 4]>(
            device,
            "relic-bindless-cull-vis-records",
            INITIAL_INSTANCE_CAPACITY,
            wgpu::BufferUsages::STORAGE,
        );
        let mesh_slices_buf = alloc_buffer::<GpuBindlessMeshSlice>(
            device,
            "relic-bindless-cull-mesh-slices",
            INITIAL_MESH_CAPACITY,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        let mesh_state_buf = alloc_buffer::<u32>(
            device,
            "relic-bindless-cull-mesh-state",
            8 + INITIAL_MESH_CAPACITY * 2,
            wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        );

        Some(Self {
            prep_bgl,
            reset_pipeline,
            prefix_pipeline,
            test_bgl,
            test_pipeline,
            compact_bgl,
            compact_pipeline,
            uniform_buf,
            uniform_stride,
            uniform_cursor: AtomicU32::new(0),
            _dummy_hiz_tex: dummy_hiz_tex,
            dummy_hiz_view,
            src_instances_buf,
            src_instances_cap: INITIAL_INSTANCE_CAPACITY,
            bounds_buf,
            bounds_cap: INITIAL_INSTANCE_CAPACITY,
            vis_records_buf,
            vis_records_cap: INITIAL_INSTANCE_CAPACITY,
            mesh_slices_buf,
            mesh_cap: INITIAL_MESH_CAPACITY,
            mesh_state_buf,
            uploaded_slice_rev: 0,
            has_dispatched: false,
        })
    }

    pub(super) fn upload_instances(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        instances: &[BindlessDrawInstance],
        bounds: &[GpuCullBounds],
    ) {
        if instances.is_empty() || bounds.is_empty() {
            return;
        }
        if instances.len() > self.src_instances_cap {
            self.src_instances_cap = grow_cap(self.src_instances_cap, instances.len());
            self.src_instances_buf = alloc_buffer::<BindlessDrawInstance>(
                device,
                "relic-bindless-cull-src-instances",
                self.src_instances_cap,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            );
        }
        if bounds.len() > self.bounds_cap {
            self.bounds_cap = grow_cap(self.bounds_cap, bounds.len());
            self.bounds_buf = alloc_buffer::<GpuCullBounds>(
                device,
                "relic-bindless-cull-bounds",
                self.bounds_cap,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            );
        }
        if bounds.len() > self.vis_records_cap {
            self.vis_records_cap = grow_cap(self.vis_records_cap, bounds.len());
            self.vis_records_buf = alloc_buffer::<[u32; 4]>(
                device,
                "relic-bindless-cull-vis-records",
                self.vis_records_cap,
                wgpu::BufferUsages::STORAGE,
            );
        }
        queue.write_buffer(&self.src_instances_buf, 0, bytemuck::cast_slice(instances));
        queue.write_buffer(&self.bounds_buf, 0, bytemuck::cast_slice(bounds));
    }

    fn ensure_mesh_slices(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        batch: &BindlessDrawBatch,
    ) {
        let slices = batch.mesh_slices();
        if slices.is_empty() {
            return;
        }
        let mut reallocated = false;
        if slices.len() > self.mesh_cap {
            self.mesh_cap = grow_cap(self.mesh_cap, slices.len());
            self.mesh_slices_buf = alloc_buffer::<GpuBindlessMeshSlice>(
                device,
                "relic-bindless-cull-mesh-slices",
                self.mesh_cap,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            );
            self.mesh_state_buf = alloc_buffer::<u32>(
                device,
                "relic-bindless-cull-mesh-state",
                8 + self.mesh_cap * 2,
                wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
            );
            reallocated = true;
        }
        if reallocated || self.uploaded_slice_rev != batch.geometry_revision() {
            let gpu_slices: Vec<GpuBindlessMeshSlice> = slices
                .iter()
                .map(|s| GpuBindlessMeshSlice {
                    info: [s.index_count, s.first_index, s.base_vertex as u32, 0],
                })
                .collect();
            queue.write_buffer(&self.mesh_slices_buf, 0, bytemuck::cast_slice(&gpu_slices));
            self.uploaded_slice_rev = batch.geometry_revision();
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "encodes all 4 compute dispatches inside a single ComputePass directly into BindlessMeshPass buffers"
    )]
    pub(super) fn encode_single_pass(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        cull_camera: &Camera,
        config: GpuDrivenBindlessConfig,
        require_inside_screen: bool,
        hiz: Option<&HiZPyramid>,
        batch: &BindlessDrawBatch,
        pass: &BindlessMeshPass,
        instance_count: u32,
    ) {
        let mesh_count = batch.mesh_count() as u32;
        if mesh_count == 0 || instance_count == 0 {
            return;
        }
        self.ensure_mesh_slices(device, queue, batch);

        let frustum_planes = Frustum::from_camera(cull_camera)
            .planes
            .map(|p| [p.normal.x, p.normal.y, p.normal.z, p.d]);

        let active_hiz = hiz.filter(|p| {
            config.hiz_occlusion && p.mip_count() > 0 && p.source_dimensions().is_some()
        });
        let (hiz_view, hiz_view_proj, hiz_clip, hiz_info, hiz_tex_view) = match active_hiz {
            Some(pyr) => {
                let (sw, sh) = pyr.source_dimensions().unwrap_or((1, 1));
                let z_near = match cull_camera.projection {
                    Projection::Perspective { near, .. }
                    | Projection::AsymmetricPerspective { near, .. } => near.max(1e-4),
                    Projection::Orthographic { near, .. } => near,
                };
                let view_ref = pyr.array_view().unwrap_or(&self.dummy_hiz_view);
                (
                    cull_camera.view_matrix().to_cols_array_2d(),
                    cull_camera.view_proj().to_cols_array_2d(),
                    [
                        z_near,
                        HIZ_DEPTH_EPSILON,
                        if require_inside_screen { 1.0 } else { 0.0 },
                        0.0,
                    ],
                    [sw.max(1), sh.max(1), 1, pyr.mip_count()],
                    view_ref,
                )
            }
            None => (
                Mat4::IDENTITY.to_cols_array_2d(),
                Mat4::IDENTITY.to_cols_array_2d(),
                [0.1, HIZ_DEPTH_EPSILON, 0.0, 0.0],
                [1, 1, 0, 0],
                &self.dummy_hiz_view,
            ),
        };

        let [d0, d1, d2] = config.sanitized_lod_distances();
        let flags =
            u32::from(config.frustum_cull) | (u32::from(pass.supports_indirect_count()) << 1);
        let uniforms = BindlessCullUniforms {
            frustum_planes,
            hiz_view,
            hiz_view_proj,
            hiz_clip,
            cull_eye: [cull_camera.eye.x, cull_camera.eye.y, cull_camera.eye.z, 0.0],
            lod_distances: [d0, d1, d2, 0.0],
            hiz_info,
            counts_flags: [instance_count, mesh_count, self.mesh_cap as u32, flags],
        };

        let ring_slot = self.uniform_cursor.fetch_add(1, Ordering::Relaxed) % UNIFORM_RING_SLOTS;
        let dyn_offset = ring_slot * (self.uniform_stride as u32);
        queue.write_buffer(
            &self.uniform_buf,
            u64::from(dyn_offset),
            bytemuck::bytes_of(&uniforms),
        );

        let ubo_binding = wgpu::BufferBinding {
            buffer: &self.uniform_buf,
            offset: 0,
            size: NonZeroU64::new(std::mem::size_of::<BindlessCullUniforms>() as u64),
        };

        let prep_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-bindless-cull-prep-bg"),
            layout: &self.prep_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(ubo_binding.clone()),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.mesh_slices_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.mesh_state_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: pass.indirect_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: pass.count_buf.as_entire_binding(),
                },
            ],
        });

        let test_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-bindless-cull-test-bg"),
            layout: &self.test_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(ubo_binding.clone()),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.bounds_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.mesh_state_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.vis_records_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(hiz_tex_view),
                },
            ],
        });

        let compact_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-bindless-cull-compact-bg"),
            layout: &self.compact_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(ubo_binding),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.src_instances_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.mesh_state_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.vis_records_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: pass.instance_buf.as_entire_binding(),
                },
            ],
        });

        let workgroups = instance_count.div_ceil(WORKGROUP_SIZE);
        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("relic-bindless-gpu-cull-pass"),
            timestamp_writes: None,
        });

        // 1. Reset counters & draw_count_out[0] = 0.
        cpass.set_pipeline(&self.reset_pipeline);
        cpass.set_bind_group(0, &prep_bg, &[dyn_offset]);
        cpass.dispatch_workgroups(1, 1, 1);

        // 2. Frustum + Hi-Z max-depth occlusion + LOD selection + atomic per-mesh count.
        cpass.set_pipeline(&self.test_pipeline);
        cpass.set_bind_group(0, &test_bg, &[dyn_offset]);
        cpass.dispatch_workgroups(workgroups, 1, 1);

        // 3. Per-mesh exclusive prefix sum + DrawIndexedIndirectArgs + count_buffer write.
        cpass.set_pipeline(&self.prefix_pipeline);
        cpass.set_bind_group(0, &prep_bg, &[dyn_offset]);
        cpass.dispatch_workgroups(1, 1, 1);

        // 4. Scatter surviving BindlessDrawInstance records into BindlessMeshPass::instance_buf.
        cpass.set_pipeline(&self.compact_pipeline);
        cpass.set_bind_group(0, &compact_bg, &[dyn_offset]);
        cpass.dispatch_workgroups(workgroups, 1, 1);

        drop(cpass);
        self.has_dispatched = true;
    }

    pub(super) fn read_stats(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        total_active: u32,
    ) -> Result<GpuDrivenBindlessStats, RenderError> {
        if !self.has_dispatched || total_active == 0 {
            return Ok(GpuDrivenBindlessStats::default());
        }
        let words =
            crate::compute::read_gpu_pod_slice::<u32>(device, queue, &self.mesh_state_buf, 5)?;
        let visible = words.first().copied().unwrap_or(0);
        let frustum_culled = words.get(1).copied().unwrap_or(0);
        let hiz_culled = words.get(2).copied().unwrap_or(0);
        let mdi_draw_calls = words.get(4).copied().unwrap_or(u32::from(visible > 0));
        Ok(GpuDrivenBindlessStats {
            total_instances: total_active,
            visible_instances: visible,
            frustum_culled,
            hiz_culled,
            mdi_draw_calls,
        })
    }
}

fn grow_cap(current: usize, required: usize) -> usize {
    required
        .checked_next_power_of_two()
        .unwrap_or(required)
        .max(current.saturating_mul(2))
}
