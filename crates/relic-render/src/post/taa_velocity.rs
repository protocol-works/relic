//! Temporal anti-aliasing velocity prepass ([`TaaVelocityPipeline`]): redraws opaque instanced
//! meshes (solid and alpha-cutout) and 4-bone GPU-skinned meshes (LBS and DQS) that moved since
//! the previous frame, writing each pixel's screen-space UV motion (`1× Rg16Float`) and hardware
//! depth (`Depth32Float`).

use std::ops::Range;
use std::sync::OnceLock;

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Quat, Vec3};

use super::stage::{buffer_entry, uniform_buffer};
use crate::context::{DEPTH_FORMAT, uniform_entry};
use crate::mesh::{GpuVertex, INSTANCE_ATTRS, InstanceData, InstancedMeshPass};
use crate::motion_wgsl::{MOTION_INSTANCED_CUTOUT_WGSL, MOTION_INSTANCED_WGSL};
#[cfg(feature = "skinned")]
use crate::motion_wgsl::{MOTION_SKINNED_DQS_WGSL, MOTION_SKINNED_LBS_WGSL};
#[cfg(feature = "skinned")]
use crate::skinned::{GpuSkinVertex, SKIN_VERTEX_ATTRS};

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

    /// Reconstructs the world model matrix from `(position, scale, rotation)`.
    #[inline]
    pub(crate) fn model_matrix(&self) -> Mat4 {
        Mat4::from_scale_rotation_translation(
            Vec3::new(self.scale[0], self.scale[1], self.scale[2]),
            Quat::from_xyzw(
                self.rotation[0],
                self.rotation[1],
                self.rotation[2],
                self.rotation[3],
            ),
            Vec3::new(self.pos[0], self.pos[1], self.pos[2]),
        )
    }

    /// Constructs a [`TaaPrevInstance`] directly from decomposed `(position, scale, rotation)`.
    #[inline]
    pub(crate) fn from_trs(position: Vec3, scale: Vec3, rotation: Quat) -> Self {
        Self {
            pos: [position.x, position.y, position.z, 0.0],
            scale: [scale.x, scale.y, scale.z, 1.0],
            rotation: rotation.to_array(),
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
const CURRENT_INSTANCE_ATTR_COUNT: usize = 3;

const CUTOUT_VERTEX_ATTRS: [wgpu::VertexAttribute; 2] = [
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x3,
        offset: 0,
        shader_location: 0,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float16x2,
        offset: 16,
        shader_location: 2,
    },
];

const CUTOUT_INSTANCE_ATTRS: [wgpu::VertexAttribute; 6] = [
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
        shader_location: 9,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x4,
        offset: 80,
        shader_location: 10,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x4,
        offset: 96,
        shader_location: 11,
    },
];

fn velocity_depth_state() -> Option<wgpu::DepthStencilState> {
    Some(wgpu::DepthStencilState {
        format: DEPTH_FORMAT,
        depth_write_enabled: Some(true),
        depth_compare: Some(wgpu::CompareFunction::LessEqual),
        stencil: wgpu::StencilState::default(),
        bias: wgpu::DepthBiasState::default(),
    })
}

fn velocity_color_target() -> [Option<wgpu::ColorTargetState>; 1] {
    [Some(wgpu::ColorTargetState {
        format: VELOCITY_FORMAT,
        blend: None,
        write_mask: wgpu::ColorWrites::ALL,
    })]
}

/// Pipeline that stamps moved instanced and skinned meshes' screen-space motion into the TAA
/// velocity target. Cutout and skeletal variants compile lazily on first use.
#[derive(Debug)]
pub(crate) struct TaaVelocityPipeline {
    device: wgpu::Device,
    cam_bgl: wgpu::BindGroupLayout,
    pipeline: wgpu::RenderPipeline,
    prev_depth_pipeline: OnceLock<wgpu::RenderPipeline>,
    cutout_pipeline: OnceLock<wgpu::RenderPipeline>,
    cutout_prev_depth_pipeline: OnceLock<wgpu::RenderPipeline>,
    #[cfg(feature = "skinned")]
    prev_skin_bgl: OnceLock<wgpu::BindGroupLayout>,
    #[cfg(feature = "skinned")]
    skinned_lbs_pipeline: OnceLock<wgpu::RenderPipeline>,
    #[cfg(feature = "skinned")]
    skinned_lbs_prev_depth_pipeline: OnceLock<wgpu::RenderPipeline>,
    #[cfg(feature = "skinned")]
    skinned_dqs_pipeline: OnceLock<wgpu::RenderPipeline>,
    #[cfg(feature = "skinned")]
    skinned_dqs_prev_depth_pipeline: OnceLock<wgpu::RenderPipeline>,
    camera_buf: wgpu::Buffer,
    camera_bg: wgpu::BindGroup,
}

impl TaaVelocityPipeline {
    pub(super) fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-taa-velocity-shader"),
            source: wgpu::ShaderSource::Wgsl(MOTION_INSTANCED_WGSL.into()),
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
                targets: &velocity_color_target(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: velocity_depth_state(),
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
            device: device.clone(),
            cam_bgl,
            pipeline,
            prev_depth_pipeline: OnceLock::new(),
            cutout_pipeline: OnceLock::new(),
            cutout_prev_depth_pipeline: OnceLock::new(),
            #[cfg(feature = "skinned")]
            prev_skin_bgl: OnceLock::new(),
            #[cfg(feature = "skinned")]
            skinned_lbs_pipeline: OnceLock::new(),
            #[cfg(feature = "skinned")]
            skinned_lbs_prev_depth_pipeline: OnceLock::new(),
            #[cfg(feature = "skinned")]
            skinned_dqs_pipeline: OnceLock::new(),
            #[cfg(feature = "skinned")]
            skinned_dqs_prev_depth_pipeline: OnceLock::new(),
            camera_buf,
            camera_bg,
        }
    }

    fn prev_depth_pipeline(&self) -> &wgpu::RenderPipeline {
        self.prev_depth_pipeline.get_or_init(|| {
            let shader = self
                .device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("relic-taa-prev-depth-shader"),
                    source: wgpu::ShaderSource::Wgsl(MOTION_INSTANCED_WGSL.into()),
                });
            let layout = self
                .device
                .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("relic-taa-prev-depth-pl"),
                    bind_group_layouts: &[Some(&self.cam_bgl)],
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
            self.device
                .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("relic-taa-prev-depth-pipeline"),
                    layout: Some(&layout),
                    vertex: wgpu::VertexState {
                        module: &shader,
                        entry_point: Some("vs_prev_depth"),
                        compilation_options: Default::default(),
                        buffers: &buffers,
                    },
                    fragment: None,
                    primitive: wgpu::PrimitiveState {
                        topology: wgpu::PrimitiveTopology::TriangleList,
                        front_face: wgpu::FrontFace::Ccw,
                        cull_mode: None,
                        ..Default::default()
                    },
                    depth_stencil: velocity_depth_state(),
                    multisample: wgpu::MultisampleState::default(),
                    multiview_mask: None,
                    cache: None,
                })
        })
    }

    fn cutout_pipeline(
        &self,
        mat_bgl: &wgpu::BindGroupLayout,
        prev_only: bool,
    ) -> &wgpu::RenderPipeline {
        let slot = if prev_only {
            &self.cutout_prev_depth_pipeline
        } else {
            &self.cutout_pipeline
        };
        slot.get_or_init(|| {
            let shader = self
                .device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("relic-taa-velocity-cutout-shader"),
                    source: wgpu::ShaderSource::Wgsl(MOTION_INSTANCED_CUTOUT_WGSL.into()),
                });
            let layout = self
                .device
                .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("relic-taa-velocity-cutout-pl"),
                    bind_group_layouts: &[Some(&self.cam_bgl), Some(mat_bgl)],
                    immediate_size: 0,
                });
            let buffers = [
                Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<GpuVertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &CUTOUT_VERTEX_ATTRS,
                }),
                Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<InstanceData>() as u64,
                    step_mode: wgpu::VertexStepMode::Instance,
                    attributes: &CUTOUT_INSTANCE_ATTRS,
                }),
                Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<TaaPrevInstance>() as u64,
                    step_mode: wgpu::VertexStepMode::Instance,
                    attributes: &PREV_INSTANCE_ATTRS,
                }),
            ];
            let color = velocity_color_target();
            let targets: &[Option<wgpu::ColorTargetState>] = if prev_only { &[] } else { &color };
            self.device
                .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some(if prev_only {
                        "relic-taa-prev-depth-cutout-pipeline"
                    } else {
                        "relic-taa-velocity-cutout-pipeline"
                    }),
                    layout: Some(&layout),
                    vertex: wgpu::VertexState {
                        module: &shader,
                        entry_point: Some(if prev_only {
                            "vs_prev_depth_cutout"
                        } else {
                            "vs_velocity_cutout"
                        }),
                        compilation_options: Default::default(),
                        buffers: &buffers,
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &shader,
                        entry_point: Some(if prev_only {
                            "fs_prev_depth_cutout"
                        } else {
                            "fs_velocity_cutout"
                        }),
                        compilation_options: Default::default(),
                        targets,
                    }),
                    primitive: wgpu::PrimitiveState {
                        topology: wgpu::PrimitiveTopology::TriangleList,
                        front_face: wgpu::FrontFace::Ccw,
                        cull_mode: None,
                        ..Default::default()
                    },
                    depth_stencil: velocity_depth_state(),
                    multisample: wgpu::MultisampleState::default(),
                    multiview_mask: None,
                    cache: None,
                })
        })
    }

    #[cfg(feature = "skinned")]
    pub(crate) fn prev_skin_bind_group_layout(&self) -> &wgpu::BindGroupLayout {
        self.prev_skin_bgl.get_or_init(|| {
            self.device
                .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("relic-taa-prev-skin-bgl"),
                    entries: &[uniform_entry(0, wgpu::ShaderStages::VERTEX)],
                })
        })
    }

    #[cfg(feature = "skinned")]
    fn skinned_pipeline(
        &self,
        is_dqs: bool,
        prev_only: bool,
        curr_skin_bgl: &wgpu::BindGroupLayout,
    ) -> &wgpu::RenderPipeline {
        let prev_bgl = self.prev_skin_bind_group_layout();
        let build = |label: &str, wgsl: &str, vs: &str, fs: Option<&str>| {
            let shader = self
                .device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some(label),
                    source: wgpu::ShaderSource::Wgsl(wgsl.into()),
                });
            let layout = self
                .device
                .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some(label),
                    bind_group_layouts: &[Some(&self.cam_bgl), Some(curr_skin_bgl), Some(prev_bgl)],
                    immediate_size: 0,
                });
            let buffers = [Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<GpuSkinVertex>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &SKIN_VERTEX_ATTRS,
            })];
            let color = velocity_color_target();
            self.device
                .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some(label),
                    layout: Some(&layout),
                    vertex: wgpu::VertexState {
                        module: &shader,
                        entry_point: Some(vs),
                        compilation_options: Default::default(),
                        buffers: &buffers,
                    },
                    fragment: fs.map(|entry| wgpu::FragmentState {
                        module: &shader,
                        entry_point: Some(entry),
                        compilation_options: Default::default(),
                        targets: &color,
                    }),
                    primitive: wgpu::PrimitiveState {
                        topology: wgpu::PrimitiveTopology::TriangleList,
                        front_face: wgpu::FrontFace::Ccw,
                        cull_mode: None,
                        ..Default::default()
                    },
                    depth_stencil: velocity_depth_state(),
                    multisample: wgpu::MultisampleState::default(),
                    multiview_mask: None,
                    cache: None,
                })
        };
        match (is_dqs, prev_only) {
            (true, false) => self.skinned_dqs_pipeline.get_or_init(|| {
                build(
                    "relic-taa-velocity-skinned-dqs",
                    MOTION_SKINNED_DQS_WGSL,
                    "vs_skinned_dqs_velocity",
                    Some("fs_skinned_dqs_velocity"),
                )
            }),
            (true, true) => self.skinned_dqs_prev_depth_pipeline.get_or_init(|| {
                build(
                    "relic-taa-prev-depth-skinned-dqs",
                    MOTION_SKINNED_DQS_WGSL,
                    "vs_skinned_dqs_prev_depth",
                    None,
                )
            }),
            (false, false) => self.skinned_lbs_pipeline.get_or_init(|| {
                build(
                    "relic-taa-velocity-skinned-lbs",
                    MOTION_SKINNED_LBS_WGSL,
                    "vs_skinned_velocity",
                    Some("fs_skinned_velocity"),
                )
            }),
            (false, true) => self.skinned_lbs_prev_depth_pipeline.get_or_init(|| {
                build(
                    "relic-taa-prev-depth-skinned-lbs",
                    MOTION_SKINNED_LBS_WGSL,
                    "vs_skinned_prev_depth",
                    None,
                )
            }),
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

    /// Stamps `instance_range` of `mesh_pass`, whose previous placements are in `prev`, into an
    /// active velocity prepass.
    pub(crate) fn draw_instanced(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        prev_only: bool,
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
        let pipe = if prev_only {
            self.prev_depth_pipeline()
        } else {
            &self.pipeline
        };
        pass.set_pipeline(pipe);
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

    /// Stamps an alpha-cutout `instance_range` of `mesh_pass`, sampling `material_bg` (`albedo_tex`)
    /// so perforated meshes discard transparent holes in both velocity and motion depth.
    pub(crate) fn draw_instanced_cutout(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        prev_only: bool,
        mesh_pass: &InstancedMeshPass,
        material_bgl: &wgpu::BindGroupLayout,
        material_bg: &wgpu::BindGroup,
        prev: &wgpu::Buffer,
        instance_range: Range<u32>,
    ) {
        let prev_count = (prev.size() / std::mem::size_of::<TaaPrevInstance>() as u64) as u32;
        let end = instance_range.end.min(mesh_pass.count()).min(prev_count);
        let start = instance_range.start.min(end);
        if start >= end || mesh_pass.index_count() == 0 {
            return;
        }
        pass.set_pipeline(self.cutout_pipeline(material_bgl, prev_only));
        pass.set_bind_group(0, &self.camera_bg, &[]);
        pass.set_bind_group(1, material_bg, &[]);
        pass.set_vertex_buffer(0, mesh_pass.vertex_buffer().slice(..));
        pass.set_vertex_buffer(1, mesh_pass.instance_buffer().slice(..));
        pass.set_vertex_buffer(2, prev.slice(..));
        pass.set_index_buffer(
            mesh_pass.index_buffer().slice(..),
            wgpu::IndexFormat::Uint16,
        );
        pass.draw_indexed(0..mesh_pass.index_count(), 0, start..end);
    }

    /// Stamps a moved 4-bone skeletal mesh (`is_dqs = false` for LBS, `true` for DQS) using its
    /// prepared current-frame palette `curr_skin_bg` and previous-frame palette `prev_skin_bg`.
    #[cfg(feature = "skinned")]
    #[expect(
        clippy::too_many_arguments,
        reason = "binds explicit current and previous skeletal palette bind groups alongside mesh vertex/index buffers"
    )]
    pub(crate) fn draw_skinned(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        prev_only: bool,
        is_dqs: bool,
        curr_skin_bgl: &wgpu::BindGroupLayout,
        curr_skin_bg: &wgpu::BindGroup,
        prev_skin_bg: &wgpu::BindGroup,
        vertex_buf: &wgpu::Buffer,
        index_buf: &wgpu::Buffer,
        index_count: u32,
    ) {
        if index_count == 0 {
            return;
        }
        pass.set_pipeline(self.skinned_pipeline(is_dqs, prev_only, curr_skin_bgl));
        pass.set_bind_group(0, &self.camera_bg, &[]);
        pass.set_bind_group(1, curr_skin_bg, &[]);
        pass.set_bind_group(2, prev_skin_bg, &[]);
        pass.set_vertex_buffer(0, vertex_buf.slice(..));
        pass.set_index_buffer(index_buf.slice(..), wgpu::IndexFormat::Uint16);
        pass.draw_indexed(0..index_count, 0, 0..1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn velocity_layouts_are_16_byte_aligned_and_mirror_instance_data() {
        assert_eq!(std::mem::size_of::<VelocityCameraUniforms>(), 192);
        assert_eq!(std::mem::size_of::<TaaPrevInstance>(), 48);
        assert_eq!(INSTANCE_ATTRS[0].offset, 0);
        assert_eq!(INSTANCE_ATTRS[1].offset, 16);
        assert_eq!(INSTANCE_ATTRS[2].offset, 32);
        assert_eq!(PREV_INSTANCE_ATTRS[2].offset, 32);
    }
}
