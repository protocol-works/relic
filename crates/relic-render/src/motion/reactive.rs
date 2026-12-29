//! Lazily compiled depth-tested built-in scene reactive mask pass (`1× R8Unorm`) for TAA / TAAU.

use std::ops::Range;
use std::sync::OnceLock;

use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use relic_core::Camera;
use wgpu::util::DeviceExt;

use crate::context::uniform_entry;
use crate::mesh::{GpuVertex, InstancedMeshPass};
use crate::motion_wgsl::build_reactive_mask_wgsl;
use crate::points::PointInstance;
use crate::post::TAA_REACTIVE_MASK_FORMAT;
use crate::sprite::SpriteInstance;
use crate::upload::BufferUploader;

/// Camera and billboard basis uniform block for the built-in scene reactive mask pass (`128` B).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(crate) struct ReactiveCameraUniforms {
    view_proj: [[f32; 4]; 4],
    camera_pos: [f32; 4],
    camera_right: [f32; 4],
    camera_up: [f32; 4],
    viewport: [f32; 4],
}

/// Per-water-surface instance record for [`ReactiveMaskPass`] (`80` B, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(crate) struct WaterReactiveInstance {
    pub(crate) world: [[f32; 4]; 4],
    pub(crate) size_weight: [f32; 4],
}

const MASK_MAX_BLEND: wgpu::BlendState = wgpu::BlendState {
    color: wgpu::BlendComponent {
        src_factor: wgpu::BlendFactor::One,
        dst_factor: wgpu::BlendFactor::One,
        operation: wgpu::BlendOperation::Max,
    },
    alpha: wgpu::BlendComponent {
        src_factor: wgpu::BlendFactor::One,
        dst_factor: wgpu::BlendFactor::One,
        operation: wgpu::BlendOperation::Max,
    },
};

const REACTIVE_MESH_V_ATTRS: [wgpu::VertexAttribute; 1] = wgpu::vertex_attr_array![0 => Float32x3];
const REACTIVE_MESH_I_ATTRS: [wgpu::VertexAttribute; 6] = [
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x4,
        offset: 0,
        shader_location: 3,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x4,
        offset: 16,
        shader_location: 4,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x4,
        offset: 32,
        shader_location: 5,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x4,
        offset: 64,
        shader_location: 6,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x4,
        offset: 96,
        shader_location: 7,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x4,
        offset: 112,
        shader_location: 8,
    },
];

#[cfg(feature = "water")]
const REACTIVE_WATER_VERTEX_ATTRS: [wgpu::VertexAttribute; 1] =
    wgpu::vertex_attr_array![5 => Float32x3];
#[cfg(feature = "water")]
const REACTIVE_WATER_ATTRS: [wgpu::VertexAttribute; 5] = wgpu::vertex_attr_array![
    0 => Float32x4,
    1 => Float32x4,
    2 => Float32x4,
    3 => Float32x4,
    4 => Float32x4
];

const REACTIVE_QUAD_ATTRS: [wgpu::VertexAttribute; 2] =
    wgpu::vertex_attr_array![0 => Float32x2, 1 => Float32x2];
const REACTIVE_SPRITE_ATTRS: [wgpu::VertexAttribute; 4] = wgpu::vertex_attr_array![
    2 => Float32x4,
    3 => Float32x4,
    4 => Float32x4,
    5 => Float32x4
];
const REACTIVE_POINT_ATTRS: [wgpu::VertexAttribute; 2] =
    wgpu::vertex_attr_array![2 => Float32x4, 3 => Float32x4];

#[derive(Debug)]
struct ReactiveVariant {
    bgl: wgpu::BindGroupLayout,
    mesh: wgpu::RenderPipeline,
    #[cfg(feature = "water")]
    water: wgpu::RenderPipeline,
    sprite: wgpu::RenderPipeline,
    point: wgpu::RenderPipeline,
}

impl ReactiveVariant {
    fn new(device: &wgpu::Device, depth_msaa: bool) -> Self {
        let wgsl = build_reactive_mask_wgsl(depth_msaa);
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-taa-reactive-scene-shader"),
            source: wgpu::ShaderSource::Wgsl(wgsl.into()),
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-taa-reactive-scene-bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT),
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: depth_msaa,
                    },
                    count: None,
                },
            ],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-taa-reactive-scene-pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let make_pipe =
            |label: &str, vs: &str, fs: &str, buffers: &[Option<wgpu::VertexBufferLayout<'_>>]| {
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some(label),
                    layout: Some(&pl),
                    vertex: wgpu::VertexState {
                        module: &shader,
                        entry_point: Some(vs),
                        compilation_options: Default::default(),
                        buffers,
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &shader,
                        entry_point: Some(fs),
                        compilation_options: Default::default(),
                        targets: &[Some(wgpu::ColorTargetState {
                            format: TAA_REACTIVE_MASK_FORMAT,
                            blend: Some(MASK_MAX_BLEND),
                            write_mask: wgpu::ColorWrites::RED,
                        })],
                    }),
                    primitive: wgpu::PrimitiveState {
                        topology: wgpu::PrimitiveTopology::TriangleList,
                        front_face: wgpu::FrontFace::Ccw,
                        cull_mode: None,
                        ..Default::default()
                    },
                    depth_stencil: None,
                    multisample: wgpu::MultisampleState::default(),
                    multiview_mask: None,
                    cache: None,
                })
            };

        let mesh = make_pipe(
            "relic-taa-reactive-mesh-pipe",
            "vs_reactive_mesh",
            "fs_reactive_mesh",
            &[
                Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<GpuVertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &REACTIVE_MESH_V_ATTRS,
                }),
                Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<crate::InstanceData>() as u64,
                    step_mode: wgpu::VertexStepMode::Instance,
                    attributes: &REACTIVE_MESH_I_ATTRS,
                }),
            ],
        );
        #[cfg(feature = "water")]
        let water = make_pipe(
            "relic-taa-reactive-water-pipe",
            "vs_reactive_water",
            "fs_reactive_mesh",
            &[
                Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<crate::water::WaterVertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &REACTIVE_WATER_VERTEX_ATTRS,
                }),
                Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<WaterReactiveInstance>() as u64,
                    step_mode: wgpu::VertexStepMode::Instance,
                    attributes: &REACTIVE_WATER_ATTRS,
                }),
            ],
        );
        let sprite = make_pipe(
            "relic-taa-reactive-sprite-pipe",
            "vs_reactive_sprite",
            "fs_reactive_mesh",
            &[
                Some(wgpu::VertexBufferLayout {
                    array_stride: 16,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &REACTIVE_QUAD_ATTRS,
                }),
                Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<SpriteInstance>() as u64,
                    step_mode: wgpu::VertexStepMode::Instance,
                    attributes: &REACTIVE_SPRITE_ATTRS,
                }),
            ],
        );
        let point = make_pipe(
            "relic-taa-reactive-point-pipe",
            "vs_reactive_point",
            "fs_reactive_point",
            &[
                Some(wgpu::VertexBufferLayout {
                    array_stride: 16,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &REACTIVE_QUAD_ATTRS,
                }),
                Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<PointInstance>() as u64,
                    step_mode: wgpu::VertexStepMode::Instance,
                    attributes: &REACTIVE_POINT_ATTRS,
                }),
            ],
        );

        Self {
            bgl,
            mesh,
            #[cfg(feature = "water")]
            water,
            sprite,
            point,
        }
    }
}

/// Lazily compiled built-in reactive mask pass stamping water, transmissive glass, alpha-blended
/// meshes/sprites/particles, and moving thin cutouts into TAA's `1× R8Unorm` reactive target.
#[derive(Debug, Default)]
pub(crate) struct ReactiveMaskPass {
    ubo: OnceLock<wgpu::Buffer>,
    variants: [OnceLock<ReactiveVariant>; 2],
    cached_bg: [Option<(wgpu::TextureView, wgpu::BindGroup)>; 2],
    water_buf: Option<wgpu::Buffer>,
    water_scratch: Vec<WaterReactiveInstance>,
}

impl ReactiveMaskPass {
    pub(crate) fn release_attachments(&mut self) {
        self.cached_bg = [None, None];
        self.water_buf = None;
    }

    fn ubo(&self, device: &wgpu::Device) -> &wgpu::Buffer {
        self.ubo.get_or_init(|| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("relic-taa-reactive-cam-ub"),
                contents: bytemuck::bytes_of(&ReactiveCameraUniforms::zeroed()),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            })
        })
    }

    fn variant(&self, device: &wgpu::Device, depth_msaa: bool) -> &ReactiveVariant {
        self.variants[usize::from(depth_msaa)]
            .get_or_init(|| ReactiveVariant::new(device, depth_msaa))
    }

    /// Uploads camera and optional water instances and ensures the scene-depth bind group is ready.
    pub(crate) fn prepare(
        &mut self,
        device: &wgpu::Device,
        uploader: &mut BufferUploader<'_>,
        camera: &Camera,
        viewport: (u32, u32),
        depth_view: &wgpu::TextureView,
        depth_msaa: bool,
        waters: &[WaterReactiveInstance],
    ) {
        let view = camera.view_matrix();
        let right = Vec3::new(view.x_axis.x, view.y_axis.x, view.z_axis.x).normalize_or(Vec3::X);
        let up = Vec3::new(view.x_axis.y, view.y_axis.y, view.z_axis.y).normalize_or(Vec3::Y);
        let (vw, vh) = (viewport.0.max(1) as f32, viewport.1.max(1) as f32);
        let uniforms = ReactiveCameraUniforms {
            view_proj: camera.view_proj().to_cols_array_2d(),
            camera_pos: [camera.eye.x, camera.eye.y, camera.eye.z, 1.0],
            camera_right: [right.x, right.y, right.z, 0.0],
            camera_up: [up.x, up.y, up.z, 0.0],
            viewport: [vw, vh, 1.0 / vw, 1.0 / vh],
        };
        let ubo = self.ubo(device).clone();
        uploader.write_buffer(&ubo, 0, bytemuck::bytes_of(&uniforms));

        if !waters.is_empty() {
            let bytes = bytemuck::cast_slice(waters);
            let fits = self
                .water_buf
                .as_ref()
                .is_some_and(|b| b.size() >= bytes.len() as u64);
            if !fits {
                self.water_buf = Some(device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("relic-taa-reactive-water-vb"),
                    size: (bytes.len() as u64).next_power_of_two().max(256),
                    usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }));
            }
            if let Some(buf) = &self.water_buf {
                uploader.write_buffer(buf, 0, bytes);
            }
        }

        let slot = usize::from(depth_msaa);
        let bgl = self.variant(device, depth_msaa).bgl.clone();
        let needs_bg = self.cached_bg[slot]
            .as_ref()
            .is_none_or(|(v, _)| v != depth_view);
        if needs_bg {
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("relic-taa-reactive-scene-bg"),
                layout: &bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: ubo.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(depth_view),
                    },
                ],
            });
            self.cached_bg[slot] = Some((depth_view.clone(), bg));
        }
    }

    pub(crate) fn water_scratch_mut(&mut self) -> &mut Vec<WaterReactiveInstance> {
        &mut self.water_scratch
    }

    pub(crate) fn draw_meshes<'a>(
        &'a self,
        device: &wgpu::Device,
        depth_msaa: bool,
        pass: &mut wgpu::RenderPass<'a>,
        mesh_pass: &'a InstancedMeshPass,
        range: Range<u32>,
    ) {
        let end = range.end.min(mesh_pass.count());
        let start = range.start.min(end);
        if start >= end || mesh_pass.index_count() == 0 {
            return;
        }
        let Some((_, bg)) = self.cached_bg[usize::from(depth_msaa)].as_ref() else {
            return;
        };
        let variant = self.variant(device, depth_msaa);
        pass.set_pipeline(&variant.mesh);
        pass.set_bind_group(0, bg, &[]);
        pass.set_vertex_buffer(0, mesh_pass.vertex_buffer().slice(..));
        pass.set_vertex_buffer(1, mesh_pass.instance_buffer().slice(..));
        pass.set_index_buffer(
            mesh_pass.index_buffer().slice(..),
            wgpu::IndexFormat::Uint16,
        );
        pass.draw_indexed(0..mesh_pass.index_count(), 0, start..end);
    }

    /// Stamps the water of each prepared instance with its own vertices, so that one along a course
    /// is marked where it bends and falls.
    #[cfg(feature = "water")]
    pub(crate) fn draw_waters<'a>(
        &'a self,
        device: &wgpu::Device,
        depth_msaa: bool,
        pass: &mut wgpu::RenderPass<'a>,
        surfaces: impl Iterator<Item = (u32, Option<(&'a wgpu::Buffer, u32)>)>,
    ) {
        let (Some((_, bg)), Some(buf)) = (
            self.cached_bg[usize::from(depth_msaa)].as_ref(),
            self.water_buf.as_ref(),
        ) else {
            return;
        };
        let variant = self.variant(device, depth_msaa);
        pass.set_pipeline(&variant.water);
        pass.set_bind_group(0, bg, &[]);
        pass.set_vertex_buffer(1, buf.slice(..));
        for (instance, vertices) in surfaces {
            if let Some((vertices, count)) = vertices {
                pass.set_vertex_buffer(0, vertices.slice(..));
                pass.draw(0..count, instance..instance + 1);
            }
        }
    }

    pub(crate) fn draw_sprites<'a>(
        &'a self,
        device: &wgpu::Device,
        depth_msaa: bool,
        pass: &mut wgpu::RenderPass<'a>,
        quad_vb: &'a wgpu::Buffer,
        quad_ib: &'a wgpu::Buffer,
        instance_vb: &'a wgpu::Buffer,
        range: Range<u32>,
    ) {
        if range.start >= range.end {
            return;
        }
        let Some((_, bg)) = self.cached_bg[usize::from(depth_msaa)].as_ref() else {
            return;
        };
        let variant = self.variant(device, depth_msaa);
        pass.set_pipeline(&variant.sprite);
        pass.set_bind_group(0, bg, &[]);
        pass.set_vertex_buffer(0, quad_vb.slice(..));
        pass.set_vertex_buffer(1, instance_vb.slice(..));
        pass.set_index_buffer(quad_ib.slice(..), wgpu::IndexFormat::Uint16);
        pass.draw_indexed(0..6, 0, range);
    }

    pub(crate) fn draw_points<'a>(
        &'a self,
        device: &wgpu::Device,
        depth_msaa: bool,
        pass: &mut wgpu::RenderPass<'a>,
        disc_vb: &'a wgpu::Buffer,
        instance_vb: &'a wgpu::Buffer,
        range: Range<u32>,
    ) {
        if range.start >= range.end {
            return;
        }
        let Some((_, bg)) = self.cached_bg[usize::from(depth_msaa)].as_ref() else {
            return;
        };
        let variant = self.variant(device, depth_msaa);
        pass.set_pipeline(&variant.point);
        pass.set_bind_group(0, bg, &[]);
        pass.set_vertex_buffer(0, disc_vb.slice(..));
        pass.set_vertex_buffer(1, instance_vb.slice(..));
        pass.draw(0..3, range);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reactive_layouts_are_16_byte_aligned() {
        assert_eq!(std::mem::size_of::<ReactiveCameraUniforms>(), 128);
        assert_eq!(std::mem::size_of::<ReactiveCameraUniforms>() % 16, 0);
        assert_eq!(std::mem::size_of::<WaterReactiveInstance>(), 80);
        assert_eq!(std::mem::size_of::<WaterReactiveInstance>() % 16, 0);
    }
}
