//! Silhouette mask stamp pipeline ([`OutlineMaskPipeline`]) for the selection outline: draws
//! instanced and skinned meshes into [`EffectComposer::begin_outline_mask`].

use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use bytemuck::{Pod, Zeroable};
use glam::Mat4;
use relic_core::Camera;
use wgpu::util::DeviceExt;

#[cfg(doc)]
use super::EffectComposer;
use super::OUTLINE_MASK_FORMAT;
use super::shaders::OUTLINE_MASK_INSTANCED_WGSL;
#[cfg(feature = "skinned")]
use super::shaders::OUTLINE_MASK_SKINNED_WGSL;
use crate::context::{DEPTH_FORMAT, color_target, uniform_entry};
use crate::mesh::{GpuVertex, InstanceData, InstancedMeshPass};
#[cfg(feature = "skinned")]
use crate::skinned::{GpuSkinVertex, SKIN_VERTEX_ATTRS};
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct OutlineCameraUniforms {
    view_proj: [[f32; 4]; 4],
}

const OUTLINE_MASK_VERTEX_ATTRS: [wgpu::VertexAttribute; 1] =
    wgpu::vertex_attr_array![0 => Float32x3];
const OUTLINE_MASK_INSTANCE_ATTRS: [wgpu::VertexAttribute; 3] = wgpu::vertex_attr_array![
    3 => Float32x4,
    4 => Float32x4,
    5 => Float32x4
];

/// Lightweight silhouette mask stamp pipeline rendering instanced `(GpuVertex, InstanceData)`
/// meshes and skeletal [`GpuSkinVertex`] meshes into [`EffectComposer::begin_outline_mask`]
/// (`OUTLINE_MASK_FORMAT` `.r = 1.0` + `Depth32Float`).
#[derive(Debug)]
pub struct OutlineMaskPipeline {
    instanced_pipeline: wgpu::RenderPipeline,
    #[cfg(feature = "skinned")]
    skinned_pipeline: wgpu::RenderPipeline,
    #[cfg(feature = "skinned")]
    skin_bgl: wgpu::BindGroupLayout,
    #[cfg(feature = "skinned")]
    cam_bgl: wgpu::BindGroupLayout,
    camera_buf: wgpu::Buffer,
    camera_bg: wgpu::BindGroup,
    last_view_proj: [AtomicU32; 16],
    has_view_proj: AtomicBool,
}

impl OutlineMaskPipeline {
    /// Compiles both the instanced static-mesh and 4-bone skeletal-mesh silhouette mask pipelines.
    pub fn new(device: &wgpu::Device) -> Self {
        Self::with_cache(device, None)
    }

    /// Like [`Self::new`], forwarding an optional driver [`wgpu::PipelineCache`] into each
    /// silhouette mask pipeline descriptor.
    pub fn with_cache(device: &wgpu::Device, cache: Option<&wgpu::PipelineCache>) -> Self {
        let inst_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-outline-mask-instanced-shader"),
            source: wgpu::ShaderSource::Wgsl(OUTLINE_MASK_INSTANCED_WGSL.into()),
        });
        #[cfg(feature = "skinned")]
        let skin_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-outline-mask-skinned-shader"),
            source: wgpu::ShaderSource::Wgsl(OUTLINE_MASK_SKINNED_WGSL.into()),
        });

        let cam_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-outline-mask-cam-bgl"),
            entries: &[uniform_entry(0, wgpu::ShaderStages::VERTEX)],
        });
        #[cfg(feature = "skinned")]
        let skin_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-outline-mask-skin-bgl"),
            entries: &[uniform_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT)],
        });

        let inst_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-outline-mask-inst-pl"),
            bind_group_layouts: &[Some(&cam_bgl)],
            immediate_size: 0,
        });
        #[cfg(feature = "skinned")]
        let skin_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-outline-mask-skin-pl"),
            bind_group_layouts: &[Some(&cam_bgl), Some(&skin_bgl)],
            immediate_size: 0,
        });

        let depth_stencil = Some(wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::LessEqual),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        });

        let inst_buffers = [
            Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<GpuVertex>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &OUTLINE_MASK_VERTEX_ATTRS,
            }),
            Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<InstanceData>() as u64,
                step_mode: wgpu::VertexStepMode::Instance,
                attributes: &OUTLINE_MASK_INSTANCE_ATTRS,
            }),
        ];
        let instanced_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("relic-outline-mask-instanced-pipeline"),
            layout: Some(&inst_pl),
            vertex: wgpu::VertexState {
                module: &inst_shader,
                entry_point: Some("vs_mask"),
                compilation_options: Default::default(),
                buffers: &inst_buffers,
            },
            fragment: Some(wgpu::FragmentState {
                module: &inst_shader,
                entry_point: Some("fs_mask"),
                compilation_options: Default::default(),
                targets: &color_target(OUTLINE_MASK_FORMAT, None),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: depth_stencil.clone(),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache,
        });

        #[cfg(feature = "skinned")]
        let skinned_pipeline = {
            let skin_buffers = [Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<GpuSkinVertex>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &SKIN_VERTEX_ATTRS,
            })];
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("relic-outline-mask-skinned-pipeline"),
                layout: Some(&skin_pl),
                vertex: wgpu::VertexState {
                    module: &skin_shader,
                    entry_point: Some("vs_skin_mask"),
                    compilation_options: Default::default(),
                    buffers: &skin_buffers,
                },
                fragment: Some(wgpu::FragmentState {
                    module: &skin_shader,
                    entry_point: Some("fs_skin_mask"),
                    compilation_options: Default::default(),
                    targets: &color_target(OUTLINE_MASK_FORMAT, None),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil,
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache,
            })
        };

        let camera_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-outline-mask-cam-ub"),
            contents: bytemuck::bytes_of(&OutlineCameraUniforms::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let camera_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-outline-mask-cam-bg"),
            layout: &cam_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: camera_buf.as_entire_binding(),
            }],
        });

        Self {
            instanced_pipeline,
            #[cfg(feature = "skinned")]
            skinned_pipeline,
            #[cfg(feature = "skinned")]
            skin_bgl,
            #[cfg(feature = "skinned")]
            cam_bgl,
            camera_buf,
            camera_bg,
            last_view_proj: std::array::from_fn(|_| AtomicU32::new(0)),
            has_view_proj: AtomicBool::new(false),
        }
    }

    /// Uploads `camera.view_proj()` prior to recording silhouette mask draws.
    pub fn upload_camera(&self, queue: &wgpu::Queue, camera: &Camera) {
        let mut uploader = crate::upload::BufferUploader::from_queue(queue);
        self.upload_camera_with(&mut uploader, camera);
    }

    /// Like [`Self::upload_camera`], writing through `uploader`.
    pub(crate) fn upload_camera_with(
        &self,
        uploader: &mut crate::upload::BufferUploader<'_>,
        camera: &Camera,
    ) {
        let vp = camera.view_proj();
        let flat = vp.to_cols_array();
        for (dst, val) in self.last_view_proj.iter().zip(flat) {
            dst.store(val.to_bits(), Ordering::Relaxed);
        }
        self.has_view_proj.store(true, Ordering::Release);
        let u = OutlineCameraUniforms {
            view_proj: vp.to_cols_array_2d(),
        };
        uploader.write_buffer(&self.camera_buf, 0, bytemuck::bytes_of(&u));
    }

    /// Last `view_proj` matrix uploaded for the active outline mask pass, if any.
    pub(super) fn last_view_proj(&self) -> Option<Mat4> {
        if !self.has_view_proj.load(Ordering::Acquire) {
            return None;
        }
        let cols: [f32; 16] =
            std::array::from_fn(|i| f32::from_bits(self.last_view_proj[i].load(Ordering::Relaxed)));
        Some(Mat4::from_cols_array(&cols))
    }

    /// `@group(1)` [`crate::SkinnedDrawUniforms`] bind-group layout for skinned mask draws.
    #[cfg(feature = "skinned")]
    #[inline]
    pub fn skin_bind_group_layout(&self) -> &wgpu::BindGroupLayout {
        &self.skin_bgl
    }

    #[cfg(feature = "skinned")]
    #[inline]
    pub(crate) fn camera_bind_group_and_layout(
        &self,
    ) -> (&wgpu::BindGroup, &wgpu::BindGroupLayout) {
        (&self.camera_bg, &self.cam_bgl)
    }

    /// Creates a `@group(1)` skinned-draw bind group over a [`crate::SkinnedDrawUniforms`] buffer.
    #[cfg(feature = "skinned")]
    pub fn create_skin_bind_group(
        &self,
        device: &wgpu::Device,
        skin_uniform_buf: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-outline-mask-skin-bg"),
            layout: &self.skin_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: skin_uniform_buf.as_entire_binding(),
            }],
        })
    }

    /// Stamps `instance_range` of an [`InstancedMeshPass`] into an active outline mask pass
    /// (call [`Self::upload_camera`] and [`EffectComposer::begin_outline_mask`] first).
    pub fn draw_instanced(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        mesh_pass: &InstancedMeshPass,
        instance_range: Range<u32>,
    ) {
        let start = instance_range.start.min(mesh_pass.count());
        let end = instance_range.end.min(mesh_pass.count());
        self.draw_instanced_buffers(
            pass,
            mesh_pass.vertex_buffer(),
            mesh_pass.index_buffer(),
            mesh_pass.index_count(),
            mesh_pass.instance_buffer(),
            start..end,
        );
    }

    /// Stamps `instance_range` from raw `(GpuVertex, u16 index, InstanceData)` buffers into `pass`.
    pub fn draw_instanced_buffers(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        vertex_buf: &wgpu::Buffer,
        index_buf: &wgpu::Buffer,
        index_count: u32,
        instance_buf: &wgpu::Buffer,
        instance_range: Range<u32>,
    ) {
        if instance_range.start >= instance_range.end || index_count == 0 {
            return;
        }
        pass.set_pipeline(&self.instanced_pipeline);
        pass.set_bind_group(0, &self.camera_bg, &[]);
        pass.set_vertex_buffer(0, vertex_buf.slice(..));
        pass.set_vertex_buffer(1, instance_buf.slice(..));
        pass.set_index_buffer(index_buf.slice(..), wgpu::IndexFormat::Uint16);
        pass.draw_indexed(0..index_count, 0, instance_range);
    }

    /// Stamps a [`GpuSkinVertex`] mesh using `skin_bind_group` into an active outline mask pass.
    #[cfg(feature = "skinned")]
    pub fn draw_skinned_buffers(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        skin_bind_group: &wgpu::BindGroup,
        vertex_buf: &wgpu::Buffer,
        index_buf: &wgpu::Buffer,
        index_count: u32,
    ) {
        if index_count == 0 {
            return;
        }
        pass.set_pipeline(&self.skinned_pipeline);
        pass.set_bind_group(0, &self.camera_bg, &[]);
        pass.set_bind_group(1, skin_bind_group, &[]);
        pass.set_vertex_buffer(0, vertex_buf.slice(..));
        pass.set_index_buffer(index_buf.slice(..), wgpu::IndexFormat::Uint16);
        pass.draw_indexed(0..index_count, 0, 0..1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn outline_camera_uniforms_are_16_byte_aligned() {
        assert_eq!(std::mem::size_of::<OutlineCameraUniforms>(), 64);
        assert_eq!(std::mem::size_of::<OutlineCameraUniforms>() % 16, 0);
        assert!(std::mem::size_of::<OutlineCameraUniforms>() <= 16_384);
    }
}
