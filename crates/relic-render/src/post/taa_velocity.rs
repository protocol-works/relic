//! Temporal anti-aliasing velocity prepass ([`TaaVelocityPipeline`]): redraws opaque instanced
//! meshes that moved since the previous frame and writes each pixel's screen-space motion, so the
//! resolve can follow moving objects instead of only the camera.

use std::ops::Range;

use bytemuck::{Pod, Zeroable};
use glam::Mat4;

use super::stage::{buffer_entry, uniform_buffer};
use super::taa_wgsl::TAA_VELOCITY_WGSL;
use crate::context::{DEPTH_FORMAT, uniform_entry};
use crate::mesh::{GpuVertex, INSTANCE_ATTRS, InstanceData, InstancedMeshPass};

/// Format of the velocity target: screen-space motion in UV units (current minus previous).
pub(super) const VELOCITY_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rg16Float;

/// The previous frame's placement of one mesh instance: the position, scale and rotation
/// columns of [`InstanceData`], in the same layout.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub(crate) struct TaaPrevInstance {
    pos: [f32; 4],
    scale: [f32; 4],
    rotation: [f32; 4],
}

impl TaaPrevInstance {
    /// The placement `instance` draws with.
    pub(crate) fn of(instance: &InstanceData) -> Self {
        Self {
            pos: instance.pos_emissive,
            scale: instance.scale_fog,
            rotation: instance.rotation,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct VelocityCameraUniforms {
    /// The matrix the scene was rasterized with, so prepass depth lines up with scene depth.
    jittered_view_proj: [[f32; 4]; 4],
    view_proj: [[f32; 4]; 4],
    prev_view_proj: [[f32; 4]; 4],
}

const VELOCITY_VERTEX_ATTRS: [wgpu::VertexAttribute; 1] = wgpu::vertex_attr_array![0 => Float32x3];
const PREV_INSTANCE_ATTRS: [wgpu::VertexAttribute; 3] =
    wgpu::vertex_attr_array![6 => Float32x4, 7 => Float32x4, 8 => Float32x4];
/// The prepass reads the first three [`InstanceData`] attributes (locations 3-5: position,
/// scale, rotation), sliced from the shared table so formats and offsets match the main pass.
const CURRENT_INSTANCE_ATTR_COUNT: usize = 3;

/// Pipeline that stamps instanced meshes' screen-space motion into the TAA velocity target.
#[derive(Debug)]
pub(crate) struct TaaVelocityPipeline {
    pipeline: wgpu::RenderPipeline,
    camera_buf: wgpu::Buffer,
    camera_bg: wgpu::BindGroup,
}

impl TaaVelocityPipeline {
    pub(super) fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-taa-velocity-shader"),
            source: wgpu::ShaderSource::Wgsl(TAA_VELOCITY_WGSL.into()),
        });
        let cam_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-taa-velocity-cam-bgl"),
            entries: &[uniform_entry(0, wgpu::ShaderStages::VERTEX)],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-taa-velocity-pl"),
            bind_group_layouts: &[Some(&cam_bgl)],
            immediate_size: 0,
        });
        let buffers = [
            Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<GpuVertex>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &VELOCITY_VERTEX_ATTRS,
            }),
            Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<InstanceData>() as u64,
                step_mode: wgpu::VertexStepMode::Instance,
                attributes: &INSTANCE_ATTRS[..CURRENT_INSTANCE_ATTR_COUNT],
            }),
            Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<TaaPrevInstance>() as u64,
                step_mode: wgpu::VertexStepMode::Instance,
                attributes: &PREV_INSTANCE_ATTRS,
            }),
        ];
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("relic-taa-velocity-pipeline"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_velocity"),
                compilation_options: Default::default(),
                buffers: &buffers,
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_velocity"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: VELOCITY_FORMAT,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        let camera_buf =
            uniform_buffer::<VelocityCameraUniforms>(device, "relic-taa-velocity-cam-ub");
        let camera_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-taa-velocity-cam-bg"),
            layout: &cam_bgl,
            entries: &[buffer_entry(0, &camera_buf)],
        });
        Self {
            pipeline,
            camera_buf,
            camera_bg,
        }
    }

    /// Uploads the frame's matrices: the jittered one the scene was drawn with, and the current
    /// and previous unjittered ones the motion is measured between.
    pub(super) fn upload_camera_with(
        &self,
        uploader: &mut crate::upload::BufferUploader<'_>,
        jittered_view_proj: Mat4,
        view_proj: Mat4,
        prev_view_proj: Mat4,
    ) {
        let uniforms = VelocityCameraUniforms {
            jittered_view_proj: jittered_view_proj.to_cols_array_2d(),
            view_proj: view_proj.to_cols_array_2d(),
            prev_view_proj: prev_view_proj.to_cols_array_2d(),
        };
        uploader.write_buffer(&self.camera_buf, 0, bytemuck::bytes_of(&uniforms));
    }

    /// Stamps `instance_range` of `mesh_pass`, whose previous placements are in `prev` (one
    /// [`TaaPrevInstance`] per instance of the batch), into an active velocity prepass.
    pub(crate) fn draw_instanced(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        mesh_pass: &InstancedMeshPass,
        prev: &wgpu::Buffer,
        instance_range: Range<u32>,
    ) {
        let prev_count = (prev.size() / std::mem::size_of::<TaaPrevInstance>() as u64) as u32;
        let end = instance_range.end.min(mesh_pass.count()).min(prev_count);
        let start = instance_range.start.min(end);
        if start >= end || mesh_pass.index_count() == 0 {
            return;
        }
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.camera_bg, &[]);
        pass.set_vertex_buffer(0, mesh_pass.vertex_buffer().slice(..));
        pass.set_vertex_buffer(1, mesh_pass.instance_buffer().slice(..));
        pass.set_vertex_buffer(2, prev.slice(..));
        pass.set_index_buffer(
            mesh_pass.index_buffer().slice(..),
            wgpu::IndexFormat::Uint16,
        );
        pass.draw_indexed(0..mesh_pass.index_count(), 0, start..end);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn velocity_layouts_are_16_byte_aligned_and_mirror_instance_data() {
        assert_eq!(std::mem::size_of::<VelocityCameraUniforms>(), 192);
        assert_eq!(std::mem::size_of::<TaaPrevInstance>(), 48);
        // The previous placement mirrors the first three `InstanceData` columns.
        assert_eq!(INSTANCE_ATTRS[0].offset, 0);
        assert_eq!(INSTANCE_ATTRS[1].offset, 16);
        assert_eq!(INSTANCE_ATTRS[2].offset, 32);
        assert_eq!(PREV_INSTANCE_ATTRS[2].offset, 32);
    }
}
