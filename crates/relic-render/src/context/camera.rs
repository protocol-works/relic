//! Shared camera/scene uniform block ([`SceneUniforms`]) and GPU binding ([`CameraBinding`]).

use bytemuck::{Pod, Zeroable};
use relic_core::Camera;
use wgpu::util::DeviceExt;

/// Shared camera/scene uniform block bound at group 0, binding 0 (WGSL `Camera`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct SceneUniforms {
    /// World → clip.
    pub view_proj: [[f32; 4]; 4],
    /// Eye position (`w = 1`).
    pub camera_pos: [f32; 4],
    /// Linear background / fog color (`w = 1`).
    pub fog_color: [f32; 4],
    /// `x`: time in seconds; `yzw`: reserved.
    pub params: [f32; 4],
}

impl SceneUniforms {
    /// Builds the block from a camera, a **linear** fog color, and a time in seconds.
    pub fn new(camera: &Camera, fog_linear: [f32; 3], time: f32) -> Self {
        Self {
            view_proj: camera.view_proj().to_cols_array_2d(),
            camera_pos: [camera.eye.x, camera.eye.y, camera.eye.z, 1.0],
            fog_color: [fog_linear[0], fog_linear[1], fog_linear[2], 1.0],
            params: [time, 0.0, 0.0, 0.0],
        }
    }
}

/// A uniform buffer holding [`SceneUniforms`] plus its bind group (group 0, binding 0).
#[derive(Debug)]
pub struct CameraBinding {
    /// The uniform buffer.
    pub buffer: wgpu::Buffer,
    /// Layout: one uniform buffer visible to vertex and fragment stages.
    pub layout: wgpu::BindGroupLayout,
    /// Bind group over [`Self::buffer`].
    pub bind_group: wgpu::BindGroup,
}

impl CameraBinding {
    /// Allocates the buffer and bind group.
    pub fn new(device: &wgpu::Device) -> Self {
        let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-camera-uniforms"),
            contents: bytemuck::bytes_of(&SceneUniforms::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-camera-bgl"),
            entries: &[uniform_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT)],
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-camera-bg"),
            layout: &layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: buffer.as_entire_binding(),
            }],
        });
        Self {
            buffer,
            layout,
            bind_group,
        }
    }

    /// Uploads new camera uniforms.
    pub fn write(&self, queue: &wgpu::Queue, uniforms: &SceneUniforms) {
        queue.write_buffer(&self.buffer, 0, bytemuck::bytes_of(uniforms));
    }

    /// Uploads new camera uniforms via `uploader` (batched staging belt or direct queue).
    pub(crate) fn write_with(
        &self,
        uploader: &mut crate::upload::BufferUploader<'_>,
        uniforms: &SceneUniforms,
    ) {
        uploader.write_buffer(&self.buffer, 0, bytemuck::bytes_of(uniforms));
    }
}

pub(crate) fn uniform_entry(
    binding: u32,
    visibility: wgpu::ShaderStages,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

pub(crate) fn color_target(
    format: wgpu::TextureFormat,
    blend: Option<wgpu::BlendState>,
) -> [Option<wgpu::ColorTargetState>; 1] {
    [Some(wgpu::ColorTargetState {
        format,
        blend,
        write_mask: wgpu::ColorWrites::ALL,
    })]
}
