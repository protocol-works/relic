//! Lazy PBR-lit and depth-prepass pipelines (`BindlessLitPipelines`) + `StagingBelt` upload
//! helpers for [`super::BindlessMeshPass`].

use std::num::NonZeroU32;
use std::sync::OnceLock;

use glam::{Mat4, Quat, Vec3};

use super::lit_wgsl::{BINDLESS_DEPTH_PREPASS_WGSL, build_bindless_lit_mesh_wgsl};
use super::pass::{INSTANCE_ATTRS, alloc_buffer};
use super::{BindlessDrawBatch, BindlessDrawInstance, BindlessMeshPass, BindlessTextureTable};
use crate::context::{TargetFormats, color_target};
use crate::mesh::SharedMeshResources;
use crate::mesh::depth_wgsl::DEPTH_VERTEX_ATTRS;
use crate::mesh::instance_ext::decode_shadow_mode;
use crate::mesh::{GpuVertex, InstanceData, VERTEX_ATTRS, encode_f16};

const DEPTH_BINDLESS_INSTANCE_ATTRS: [wgpu::VertexAttribute; 4] = wgpu::vertex_attr_array![
    3 => Float32x4,
    4 => Float32x4,
    5 => Float32x4,
    6 => Float32x4,
];

impl BindlessDrawInstance {
    /// Converts a [`Renderer`] PBR [`InstanceData`] record into a 112-byte [`BindlessDrawInstance`]
    /// bound to `texture_slot` inside [`BindlessTextureTable`], packing metallic, roughness,
    /// emissive/unlit `glow`, Fresnel rim, shadow-receiving, fog participation, and
    /// `emissive_map == albedo_map` flags into `slot_meta[1..4]`.
    pub(crate) fn from_pbr_instance(
        inst: &InstanceData,
        texture_slot: u32,
        emissive_uses_albedo: bool,
        bevel: f32,
    ) -> Self {
        let pos = Vec3::new(
            inst.pos_emissive[0],
            inst.pos_emissive[1],
            inst.pos_emissive[2],
        );
        let scale = Vec3::new(inst.scale_fog[0], inst.scale_fog[1], inst.scale_fog[2]);
        let rot = Quat::from_array(inst.rotation);
        let cols = Mat4::from_scale_rotation_translation(scale, rot, pos).to_cols_array_2d();

        let metallic_f16 = u32::from(encode_f16(inst.color_metallic[3].clamp(0.0, 1.0)));
        let roughness_f16 = u32::from(encode_f16(inst.material_params[0].clamp(0.04, 1.0)));
        let packed_mr = metallic_f16 | (roughness_f16 << 16);

        let glow_bits = inst.pos_emissive[3].to_bits();

        let rim_f16 = u32::from(encode_f16(inst.material_params[1].max(0.0)));
        let receive_shadow = u32::from(decode_shadow_mode(inst.shadow_flags[0]) >= 0.5);
        let fog_enabled = u32::from(inst.scale_fog[3] > 0.5);
        let emissive_albedo = u32::from(emissive_uses_albedo);
        let flags = receive_shadow | (fog_enabled << 1) | (emissive_albedo << 2);
        let clean_bevel = if bevel.is_finite() {
            bevel.clamp(0.0, 2.0)
        } else {
            0.0
        };
        let bevel_q = ((clean_bevel * 4095.0).round() as u32).min(8191);
        let packed_rim_flags = rim_f16 | (flags << 16) | (bevel_q << 19);

        Self {
            model_col0: cols[0],
            model_col1: cols[1],
            model_col2: cols[2],
            model_col3: cols[3],
            color: [
                inst.color_metallic[0],
                inst.color_metallic[1],
                inst.color_metallic[2],
                inst.material_params[2].clamp(0.0, 1.0),
            ],
            uv_scale_offset: inst.uv_transform,
            slot_meta: [texture_slot, packed_mr, glow_bits, packed_rim_flags],
        }
    }
}

/// Lazily compiled camera depth-prepass and Cook-Torrance GGX PBR color pipelines for
/// [`Renderer`]'s `bindless_opaque` fast path.
#[derive(Debug)]
pub(crate) struct BindlessLitPipelines {
    formats: TargetFormats,
    table_capacity: NonZeroU32,
    resources_ptr: usize,
    pipeline_layout: wgpu::PipelineLayout,
    lit_shader: wgpu::ShaderModule,
    depth_shader: OnceLock<wgpu::ShaderModule>,
    /// Depth pre-pass pipelines indexed by `double_sided as usize`.
    depth_pipelines: [OnceLock<wgpu::RenderPipeline>; 2],
    /// Lit color pipelines indexed by `((after_prepass as usize) << 1) | (double_sided as usize)`.
    color_pipelines: [OnceLock<wgpu::RenderPipeline>; 4],
}

impl BindlessLitPipelines {
    pub(crate) fn new(
        device: &wgpu::Device,
        resources: &SharedMeshResources,
        formats: TargetFormats,
        table: &BindlessTextureTable,
    ) -> Self {
        let table_capacity = table.capacity_nonzero();
        let wgsl = build_bindless_lit_mesh_wgsl(table_capacity, resources.shader_caps());
        let lit_shader = crate::shader_module::create(
            device,
            "relic-bindless-lit-mesh-shader",
            &wgsl,
            resources.hook_shader(),
            None,
        );
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-bindless-lit-mesh-pl"),
            bind_group_layouts: &[Some(&resources.scene_bgl), Some(table.layout())],
            immediate_size: 0,
        });
        Self {
            formats,
            table_capacity,
            resources_ptr: std::ptr::from_ref(resources) as usize,
            pipeline_layout,
            lit_shader,
            depth_shader: OnceLock::new(),
            depth_pipelines: std::array::from_fn(|_| OnceLock::new()),
            color_pipelines: std::array::from_fn(|_| OnceLock::new()),
        }
    }

    #[inline]
    pub(crate) fn matches(
        &self,
        resources: &SharedMeshResources,
        formats: TargetFormats,
        table: &BindlessTextureTable,
    ) -> bool {
        self.formats == formats
            && self.table_capacity == table.capacity_nonzero()
            && self.resources_ptr == std::ptr::from_ref(resources) as usize
    }

    pub(crate) fn compiled_pipeline_count(&self) -> usize {
        self.depth_pipelines
            .iter()
            .filter(|p| p.get().is_some())
            .count()
            + self
                .color_pipelines
                .iter()
                .filter(|p| p.get().is_some())
                .count()
    }

    pub(crate) fn depth_pipeline(
        &self,
        device: &wgpu::Device,
        resources: &SharedMeshResources,
        double_sided: bool,
    ) -> &wgpu::RenderPipeline {
        let slot = usize::from(double_sided);
        self.depth_pipelines[slot].get_or_init(|| {
            let shader = self.depth_shader.get_or_init(|| {
                device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("relic-bindless-depth-prepass-shader"),
                    source: wgpu::ShaderSource::Wgsl(BINDLESS_DEPTH_PREPASS_WGSL.into()),
                })
            });
            let buffers = [
                Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<GpuVertex>() as wgpu::BufferAddress,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &DEPTH_VERTEX_ATTRS,
                }),
                Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<BindlessDrawInstance>()
                        as wgpu::BufferAddress,
                    step_mode: wgpu::VertexStepMode::Instance,
                    attributes: &DEPTH_BINDLESS_INSTANCE_ATTRS,
                }),
            ];
            let cull_mode = (!double_sided).then_some(wgpu::Face::Back);
            self.formats.create_pipeline(
                device,
                &wgpu::RenderPipelineDescriptor {
                    label: Some("relic-bindless-depth-prepass-pipeline"),
                    layout: Some(&resources.depth_layout),
                    vertex: wgpu::VertexState {
                        module: shader,
                        entry_point: Some("vs_depth"),
                        compilation_options: Default::default(),
                        buffers: &buffers,
                    },
                    primitive: wgpu::PrimitiveState {
                        topology: wgpu::PrimitiveTopology::TriangleList,
                        front_face: wgpu::FrontFace::Ccw,
                        cull_mode,
                        ..Default::default()
                    },
                    depth_stencil: self.formats.depth_state(true, wgpu::CompareFunction::Less),
                    multisample: self.formats.multisample(),
                    fragment: None,
                    multiview_mask: None,
                    cache: None,
                },
            )
        })
    }

    pub(crate) fn color_pipeline(
        &self,
        device: &wgpu::Device,
        after_prepass: bool,
        double_sided: bool,
    ) -> &wgpu::RenderPipeline {
        let slot = (usize::from(after_prepass) << 1) | usize::from(double_sided);
        self.color_pipelines[slot].get_or_init(|| {
            let targets = color_target(self.formats.color, None);
            let buffers = [
                Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<GpuVertex>() as wgpu::BufferAddress,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &VERTEX_ATTRS,
                }),
                Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<BindlessDrawInstance>()
                        as wgpu::BufferAddress,
                    step_mode: wgpu::VertexStepMode::Instance,
                    attributes: &INSTANCE_ATTRS,
                }),
            ];
            let cull_mode = (!double_sided).then_some(wgpu::Face::Back);
            let (depth_write, depth_compare, label) = if after_prepass {
                (
                    false,
                    wgpu::CompareFunction::Equal,
                    "relic-bindless-lit-after-prepass-pipeline",
                )
            } else {
                (
                    true,
                    wgpu::CompareFunction::Less,
                    "relic-bindless-lit-solid-pipeline",
                )
            };
            self.formats.create_pipeline(
                device,
                &wgpu::RenderPipelineDescriptor {
                    label: Some(label),
                    layout: Some(&self.pipeline_layout),
                    vertex: wgpu::VertexState {
                        module: &self.lit_shader,
                        entry_point: Some("vs_main"),
                        compilation_options: Default::default(),
                        buffers: &buffers,
                    },
                    primitive: wgpu::PrimitiveState {
                        topology: wgpu::PrimitiveTopology::TriangleList,
                        front_face: wgpu::FrontFace::Ccw,
                        cull_mode,
                        ..Default::default()
                    },
                    depth_stencil: self.formats.depth_state(depth_write, depth_compare),
                    multisample: self.formats.multisample(),
                    fragment: Some(wgpu::FragmentState {
                        module: &self.lit_shader,
                        entry_point: Some("fs_main"),
                        compilation_options: Default::default(),
                        targets: &targets,
                    }),
                    multiview_mask: None,
                    cache: None,
                },
            )
        })
    }
}

impl BindlessMeshPass {
    pub(super) fn bind_buffers_and_dispatch(&self, pass: &mut wgpu::RenderPass<'_>) {
        pass.set_vertex_buffer(0, self.vertex_buf.slice(..));
        pass.set_vertex_buffer(1, self.instance_buf.slice(..));
        pass.set_index_buffer(self.index_buf.slice(..), wgpu::IndexFormat::Uint16);
        if self.supports_mdi_count {
            pass.multi_draw_indexed_indirect_count(
                &self.indirect_buf,
                0,
                &self.count_buf,
                0,
                self.active_draw_count,
            );
        } else {
            pass.multi_draw_indexed_indirect(&self.indirect_buf, 0, self.active_draw_count);
        }
    }

    pub(super) fn ensure_and_write_batch(
        &mut self,
        device: &wgpu::Device,
        batch: &BindlessDrawBatch,
        mut write_fn: impl FnMut(&wgpu::Buffer, &[u8]),
    ) -> u64 {
        if batch.vertices.is_empty()
            || batch.indices.is_empty()
            || batch.instances.is_empty()
            || batch.indirect_args.is_empty()
        {
            self.active_draw_count = 0;
            return 0;
        }
        let mut bytes_written = 0_u64;
        if self.uploaded_geometry_revision != batch.geometry_revision {
            if batch.vertices.len() > self.vertex_cap {
                self.vertex_cap = next_capacity(self.vertex_cap, batch.vertices.len());
                self.vertex_buf = alloc_buffer::<GpuVertex>(
                    device,
                    "relic-bindless-vertices",
                    self.vertex_cap,
                    wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                );
            }
            if batch.indices.len() > self.index_cap {
                self.index_cap = next_capacity(self.index_cap, batch.indices.len());
                self.index_buf = alloc_buffer::<u16>(
                    device,
                    "relic-bindless-indices",
                    self.index_cap,
                    wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
                );
            }
            let v_bytes: &[u8] = bytemuck::cast_slice(&batch.vertices);
            let i_bytes: &[u8] = bytemuck::cast_slice(&batch.indices);
            write_fn(&self.vertex_buf, v_bytes);
            write_fn(&self.index_buf, i_bytes);
            bytes_written = bytes_written
                .saturating_add(v_bytes.len() as u64)
                .saturating_add(i_bytes.len() as u64);
            self.uploaded_geometry_revision = batch.geometry_revision;
        }
        let storage_flag = Self::storage_usage_flag(device);
        if batch.instances.len() > self.instance_cap {
            self.instance_cap = next_capacity(self.instance_cap, batch.instances.len());
            self.instance_buf = alloc_buffer::<BindlessDrawInstance>(
                device,
                "relic-bindless-instances",
                self.instance_cap,
                wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST | storage_flag,
            );
        }
        if batch.indirect_args.len() > self.indirect_cap {
            self.indirect_cap = next_capacity(self.indirect_cap, batch.indirect_args.len());
            self.indirect_buf = alloc_buffer::<wgpu::DrawIndexedIndirectArgs>(
                device,
                "relic-bindless-indirect-args",
                self.indirect_cap,
                wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST | storage_flag,
            );
        }
        let inst_bytes: &[u8] = bytemuck::cast_slice(&batch.instances);
        let ind_bytes: &[u8] = bytemuck::cast_slice(&batch.indirect_args);
        write_fn(&self.instance_buf, inst_bytes);
        write_fn(&self.indirect_buf, ind_bytes);
        bytes_written = bytes_written
            .saturating_add(inst_bytes.len() as u64)
            .saturating_add(ind_bytes.len() as u64);
        self.active_draw_count = batch.draw_count();
        if self.supports_mdi_count {
            let cnt_bytes = bytemuck::bytes_of(&self.active_draw_count);
            write_fn(&self.count_buf, cnt_bytes);
            bytes_written = bytes_written.saturating_add(cnt_bytes.len() as u64);
        }
        bytes_written
    }

    /// Uploads any newly registered geometry in `batch` plus the active frame's per-instance
    /// records and indirect draw arguments via `uploader` (`StagingBelt`), returning the total
    /// bytes written this frame.
    pub(crate) fn upload_batch_only(
        &mut self,
        device: &wgpu::Device,
        uploader: &mut crate::upload::BufferUploader<'_>,
        batch: &BindlessDrawBatch,
    ) -> u64 {
        self.ensure_and_write_batch(device, batch, |buf, bytes| {
            uploader.write_buffer(buf, 0, bytes);
        })
    }

    /// Ensures the packed vertex/index atlas in `batch` is uploaded and `instance_buf` /
    /// `indirect_buf` have capacity for `instance_capacity` GPU-compacted instances and
    /// `max_draws` indirect sub-draws, returning any newly uploaded geometry bytes.
    #[cfg(feature = "compute")]
    pub(crate) fn ensure_gpu_driven_targets(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        batch: &BindlessDrawBatch,
        instance_capacity: usize,
        max_draws: u32,
    ) -> u64 {
        if batch.vertices.is_empty()
            || batch.indices.is_empty()
            || instance_capacity == 0
            || max_draws == 0
        {
            self.active_draw_count = 0;
            return 0;
        }
        let mut bytes_written = 0_u64;
        if self.uploaded_geometry_revision != batch.geometry_revision {
            if batch.vertices.len() > self.vertex_cap {
                self.vertex_cap = next_capacity(self.vertex_cap, batch.vertices.len());
                self.vertex_buf = alloc_buffer::<GpuVertex>(
                    device,
                    "relic-bindless-vertices",
                    self.vertex_cap,
                    wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                );
            }
            if batch.indices.len() > self.index_cap {
                self.index_cap = next_capacity(self.index_cap, batch.indices.len());
                self.index_buf = alloc_buffer::<u16>(
                    device,
                    "relic-bindless-indices",
                    self.index_cap,
                    wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
                );
            }
            let v_bytes: &[u8] = bytemuck::cast_slice(&batch.vertices);
            let i_bytes: &[u8] = bytemuck::cast_slice(&batch.indices);
            queue.write_buffer(&self.vertex_buf, 0, v_bytes);
            queue.write_buffer(&self.index_buf, 0, i_bytes);
            bytes_written = bytes_written
                .saturating_add(v_bytes.len() as u64)
                .saturating_add(i_bytes.len() as u64);
            self.uploaded_geometry_revision = batch.geometry_revision;
        }
        let storage_flag = Self::storage_usage_flag(device);
        if instance_capacity > self.instance_cap {
            self.instance_cap = next_capacity(self.instance_cap, instance_capacity);
            self.instance_buf = alloc_buffer::<BindlessDrawInstance>(
                device,
                "relic-bindless-instances",
                self.instance_cap,
                wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST | storage_flag,
            );
        }
        let req_draws = max_draws as usize;
        if req_draws > self.indirect_cap {
            self.indirect_cap = next_capacity(self.indirect_cap, req_draws);
            self.indirect_buf = alloc_buffer::<wgpu::DrawIndexedIndirectArgs>(
                device,
                "relic-bindless-indirect-args",
                self.indirect_cap,
                wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST | storage_flag,
            );
        }
        self.active_draw_count = max_draws;
        bytes_written
    }

    #[inline]
    pub(crate) fn clear_active_draws(&mut self) {
        self.active_draw_count = 0;
    }

    #[inline]
    pub(crate) fn set_active_draw_count(&mut self, count: u32) {
        self.active_draw_count = count;
    }

    /// Records a single `multi_draw_indexed_indirect(_count)` depth pre-pass call using `pipeline`
    /// and `@group(0)` `depth_camera_bg`.
    pub(crate) fn draw_with_depth_pipeline(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        pipeline: &wgpu::RenderPipeline,
        depth_camera_bg: &wgpu::BindGroup,
    ) {
        if self.active_draw_count() == 0 {
            return;
        }
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, depth_camera_bg, &[]);
        self.bind_buffers_and_dispatch(pass);
    }

    /// Records a single `multi_draw_indexed_indirect(_count)` PBR-lit color draw using `pipeline`,
    /// `@group(0)` `scene_bg` ([`crate::mesh::SharedLitScene`]), and `@group(1)` `table_bind_group`
    /// ([`BindlessTextureTable`]).
    pub(crate) fn draw_with_lit_pipeline(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        pipeline: &wgpu::RenderPipeline,
        scene_bg: &wgpu::BindGroup,
        table_bind_group: &wgpu::BindGroup,
    ) {
        if self.active_draw_count() == 0 {
            return;
        }
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, scene_bg, &[]);
        pass.set_bind_group(1, table_bind_group, &[]);
        self.bind_buffers_and_dispatch(pass);
    }
}

fn next_capacity(current: usize, required: usize) -> usize {
    required
        .checked_next_power_of_two()
        .unwrap_or(required)
        .max(current.saturating_mul(2))
}
