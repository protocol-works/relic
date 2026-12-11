//! Screen-space reflection surface prepass ([`SsrSurfacePipeline`]): stamps the view-space
//! normal, roughness, and specular color of opaque instanced meshes so the reflection resolve
//! knows which pixels reflect and how sharply.

use std::ops::Range;

use bytemuck::{Pod, Zeroable};
use relic_core::Camera;

use super::ssr_wgsl::SSR_SURFACE_WGSL;
use super::stage::{buffer_entry, uniform_buffer};
use crate::context::{DEPTH_FORMAT, uniform_entry};
use crate::mesh::{GpuVertex, INSTANCE_ATTRS, InstanceData, InstancedMeshPass};

/// Color format of the SSR surface prepass normal + roughness target.
pub(super) const SURFACE_NORMAL_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// Color format of the SSR surface prepass specular-color target.
pub(super) const SURFACE_SPECULAR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct SurfaceCameraUniforms {
    view_proj: [[f32; 4]; 4],
    view: [[f32; 4]; 4],
}

const SURFACE_VERTEX_ATTRS: [wgpu::VertexAttribute; 2] =
    wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3];
/// The prepass shader reads the first five [`InstanceData`] attributes (locations 3-7: position,
/// scale, rotation, color / metallic, material). Slicing the shared table keeps their formats and
/// offsets identical to the main pass; the count must match `SSR_SURFACE_WGSL`'s vertex inputs.
const SURFACE_INSTANCE_ATTR_COUNT: usize = 5;

/// Surface prepass pipeline stamping instanced `(GpuVertex, InstanceData)` meshes into
/// [`super::EffectComposer::begin_ssr_surface`]: view-space normal + roughness and specular color.
#[derive(Debug)]
pub struct SsrSurfacePipeline {
    pipeline: wgpu::RenderPipeline,
    camera_buf: wgpu::Buffer,
    camera_bg: wgpu::BindGroup,
}

impl SsrSurfacePipeline {
    /// Compiles the instanced surface prepass pipeline.
    pub fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-ssr-surface-shader"),
            source: wgpu::ShaderSource::Wgsl(SSR_SURFACE_WGSL.into()),
        });
        let cam_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-ssr-surface-cam-bgl"),
            entries: &[uniform_entry(0, wgpu::ShaderStages::VERTEX)],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-ssr-surface-pl"),
            bind_group_layouts: &[Some(&cam_bgl)],
            immediate_size: 0,
        });
        let buffers = [
            Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<GpuVertex>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &SURFACE_VERTEX_ATTRS,
            }),
            Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<InstanceData>() as u64,
                step_mode: wgpu::VertexStepMode::Instance,
                attributes: &INSTANCE_ATTRS[..SURFACE_INSTANCE_ATTR_COUNT],
            }),
        ];
        let targets = [SURFACE_NORMAL_FORMAT, SURFACE_SPECULAR_FORMAT].map(|format| {
            Some(wgpu::ColorTargetState {
                format,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("relic-ssr-surface-pipeline"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_surface"),
                compilation_options: Default::default(),
                buffers: &buffers,
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_surface"),
                compilation_options: Default::default(),
                targets: &targets,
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
            uniform_buffer::<SurfaceCameraUniforms>(device, "relic-ssr-surface-cam-ub");
        let camera_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-ssr-surface-cam-bg"),
            layout: &cam_bgl,
            entries: &[buffer_entry(0, &camera_buf)],
        });
        Self {
            pipeline,
            camera_buf,
            camera_bg,
        }
    }

    /// Uploads `camera`'s view and view-projection matrices prior to recording surface draws.
    pub fn upload_camera(&self, queue: &wgpu::Queue, camera: &Camera) {
        let uniforms = SurfaceCameraUniforms {
            view_proj: camera.view_proj().to_cols_array_2d(),
            view: camera.view_matrix().to_cols_array_2d(),
        };
        queue.write_buffer(&self.camera_buf, 0, bytemuck::bytes_of(&uniforms));
    }

    /// Stamps `instance_range` of an [`InstancedMeshPass`] into an active surface prepass (call
    /// [`Self::upload_camera`] and [`super::EffectComposer::begin_ssr_surface`] first).
    pub fn draw_instanced(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        mesh_pass: &InstancedMeshPass,
        instance_range: Range<u32>,
    ) {
        let start = instance_range.start.min(mesh_pass.count());
        let end = instance_range.end.min(mesh_pass.count());
        if start >= end || mesh_pass.index_count() == 0 {
            return;
        }
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.camera_bg, &[]);
        pass.set_vertex_buffer(0, mesh_pass.vertex_buffer().slice(..));
        pass.set_vertex_buffer(1, mesh_pass.instance_buffer().slice(..));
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
    fn surface_camera_uniforms_are_16_byte_aligned() {
        assert_eq!(std::mem::size_of::<SurfaceCameraUniforms>(), 128);
    }
}
