//! Quarter-resolution Application SpaceWarp (`XR_FB_space_warp`) motion-vector (`Rgba16Float`)
//! and depth (`Depth32Float`) render pass.
//!
//! Renders the scene's already-extracted opaque mesh batches with a minimal vertex-only transform
//! and trivial fragment shader (no PBR, no lighting, no textures) outputting Vulkan-NDC motion
//! vectors (`curr_ndc - prev_ndc` with Y flipped for Vulkan top-left framebuffer origin, Z in
//! `0..=1`) and hardware depth (`0.0` near to `1.0` far).

use std::num::NonZeroU32;

use bytemuck::{Pod, Zeroable};
use glam::Mat4;
use relic_core::XrEye;
use wgpu::util::DeviceExt;

use crate::context::{DEPTH_FORMAT, uniform_entry};
use crate::mesh::{GpuVertex, InstanceData};
use crate::post::TaaPrevInstance;
use crate::xr::STEREO_MULTIVIEW_MASK;

/// Pixel format required by `XR_FB_space_warp` for motion-vector swapchains.
pub(crate) const SPACE_WARP_MOTION_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// Destination views for Application SpaceWarp (`XR_FB_space_warp`) quarter-res motion-vector
/// (`Rgba16Float`) and depth (`Depth32Float`) rendering.
#[derive(Clone, Copy, Debug)]
pub enum SpaceWarpMotionTarget<'a> {
    /// Single-pass `VK_KHR_multiview` (`multiview_mask = 0b11`) targeting `2`-layer `D2Array`
    /// motion-vector (`Rgba16Float`) and depth (`Depth32Float`) views.
    Multiview {
        /// `2`-layer `D2Array` `Rgba16Float` motion-vector view (`layers 0..2`).
        motion_array: &'a wgpu::TextureView,
        /// `2`-layer `D2Array` `Depth32Float` depth view (`layers 0..2`).
        depth_array: &'a wgpu::TextureView,
    },
    /// Two-pass fallback targeting separate per-eye `D2` motion-vector and depth views.
    Stereo {
        /// Left-eye `D2` `Rgba16Float` motion-vector view.
        left_motion: &'a wgpu::TextureView,
        /// Right-eye `D2` `Rgba16Float` motion-vector view.
        right_motion: &'a wgpu::TextureView,
        /// Left-eye `D2` `Depth32Float` depth view.
        left_depth: &'a wgpu::TextureView,
        /// Right-eye `D2` `Depth32Float` depth view.
        right_depth: &'a wgpu::TextureView,
    },
}

/// Current and previous frame view-projection matrices plus infinite-distance sky reprojection
/// matrices for both eyes (`384` bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
struct SpaceWarpUniforms {
    curr_vp_left: [[f32; 4]; 4],
    prev_vp_left: [[f32; 4]; 4],
    curr_vp_right: [[f32; 4]; 4],
    prev_vp_right: [[f32; 4]; 4],
    /// Maps current-frame far-plane NDC `(x, y, 1, 1)` to previous-frame clip space (rotation-only).
    reproj_sky_left: [[f32; 4]; 4],
    /// Right-eye equivalent of [`Self::reproj_sky_left`].
    reproj_sky_right: [[f32; 4]; 4],
}

#[derive(Debug)]
struct SpaceWarpPipelines {
    bgl: wgpu::BindGroupLayout,
    layout: wgpu::PipelineLayout,
    uniform_buf: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    /// `[cull_back, double_sided]` for left eye (2-pass).
    left: Option<[wgpu::RenderPipeline; 2]>,
    /// `[cull_back, double_sided]` for right eye (2-pass).
    right: Option<[wgpu::RenderPipeline; 2]>,
    /// `[cull_back, double_sided]` for single-pass `VK_KHR_multiview` (`0b11`).
    multiview: Option<[wgpu::RenderPipeline; 2]>,
    /// `[cull_back, double_sided]` per-object dynamic motion for left eye (2-pass).
    dyn_left: Option<[wgpu::RenderPipeline; 2]>,
    /// `[cull_back, double_sided]` per-object dynamic motion for right eye (2-pass).
    dyn_right: Option<[wgpu::RenderPipeline; 2]>,
    /// `[cull_back, double_sided]` per-object dynamic motion for single-pass multiview (`0b11`).
    dyn_multiview: Option<[wgpu::RenderPipeline; 2]>,
    /// Far-plane sky motion pipeline for left eye (2-pass).
    sky_left: Option<wgpu::RenderPipeline>,
    /// Far-plane sky motion pipeline for right eye (2-pass).
    sky_right: Option<wgpu::RenderPipeline>,
    /// Far-plane sky motion pipeline for single-pass `VK_KHR_multiview` (`0b11`).
    sky_multiview: Option<wgpu::RenderPipeline>,
}

impl SpaceWarpPipelines {
    fn new(device: &wgpu::Device) -> Self {
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-xr-spacewarp-bgl"),
            entries: &[uniform_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT)],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-xr-spacewarp-pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-xr-spacewarp-ub"),
            contents: bytemuck::bytes_of(&SpaceWarpUniforms::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-xr-spacewarp-bg"),
            layout: &bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buf.as_entire_binding(),
            }],
        });
        Self {
            bgl,
            layout,
            uniform_buf,
            bind_group,
            left: None,
            right: None,
            multiview: None,
            dyn_left: None,
            dyn_right: None,
            dyn_multiview: None,
            sky_left: None,
            sky_right: None,
            sky_multiview: None,
        }
    }

    fn build_pair_with_layout(
        layout: &wgpu::PipelineLayout,
        device: &wgpu::Device,
        label: &str,
        source: &str,
        vs_entry: &str,
        multiview_mask: Option<NonZeroU32>,
        dynamic: bool,
    ) -> [wgpu::RenderPipeline; 2] {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(label),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let vertex_attrs = [wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x3,
            offset: 0,
            shader_location: 0,
        }];
        let instance_attrs = [
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x4,
                offset: std::mem::offset_of!(InstanceData, pos_emissive) as u64,
                shader_location: 1,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x4,
                offset: std::mem::offset_of!(InstanceData, scale_fog) as u64,
                shader_location: 2,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x4,
                offset: std::mem::offset_of!(InstanceData, rotation) as u64,
                shader_location: 3,
            },
        ];
        let prev_instance_attrs = [
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x4,
                offset: 0,
                shader_location: 4,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x4,
                offset: 16,
                shader_location: 5,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x4,
                offset: 32,
                shader_location: 6,
            },
        ];
        let static_buffers = [
            Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<GpuVertex>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &vertex_attrs,
            }),
            Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<InstanceData>() as u64,
                step_mode: wgpu::VertexStepMode::Instance,
                attributes: &instance_attrs,
            }),
        ];
        let dynamic_buffers = [
            static_buffers[0].clone(),
            static_buffers[1].clone(),
            Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<TaaPrevInstance>() as u64,
                step_mode: wgpu::VertexStepMode::Instance,
                attributes: &prev_instance_attrs,
            }),
        ];
        let buffers: &[Option<wgpu::VertexBufferLayout<'_>>] = if dynamic {
            &dynamic_buffers
        } else {
            &static_buffers
        };
        let targets = [Some(wgpu::ColorTargetState {
            format: SPACE_WARP_MOTION_FORMAT,
            blend: None,
            write_mask: wgpu::ColorWrites::ALL,
        })];
        let build = |double_sided: bool| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some(vs_entry),
                    compilation_options: Default::default(),
                    buffers,
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_motion"),
                    compilation_options: Default::default(),
                    targets: &targets,
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    cull_mode: (!double_sided).then_some(wgpu::Face::Back),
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
                multiview_mask,
                cache: None,
            })
        };
        [build(false), build(true)]
    }

    fn build_pair(
        &self,
        device: &wgpu::Device,
        label: &str,
        source: &str,
        vs_entry: &str,
        multiview_mask: Option<NonZeroU32>,
        dynamic: bool,
    ) -> [wgpu::RenderPipeline; 2] {
        let _ = &self.bgl;
        Self::build_pair_with_layout(
            &self.layout,
            device,
            label,
            source,
            vs_entry,
            multiview_mask,
            dynamic,
        )
    }

    fn build_sky_with_layout(
        layout: &wgpu::PipelineLayout,
        device: &wgpu::Device,
        label: &str,
        source: &str,
        vs_entry: &str,
        fs_entry: &str,
        multiview_mask: Option<NonZeroU32>,
    ) -> wgpu::RenderPipeline {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(label),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let targets = [Some(wgpu::ColorTargetState {
            format: SPACE_WARP_MOTION_FORMAT,
            blend: None,
            write_mask: wgpu::ColorWrites::ALL,
        })];
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(label),
            layout: Some(layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some(vs_entry),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some(fs_entry),
                compilation_options: Default::default(),
                targets: &targets,
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::Equal),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask,
            cache: None,
        })
    }

    fn build_sky(
        &self,
        device: &wgpu::Device,
        label: &str,
        source: &str,
        vs_entry: &str,
        fs_entry: &str,
        multiview_mask: Option<NonZeroU32>,
    ) -> wgpu::RenderPipeline {
        Self::build_sky_with_layout(
            &self.layout,
            device,
            label,
            source,
            vs_entry,
            fs_entry,
            multiview_mask,
        )
    }

    fn ensure_eye(&mut self, device: &wgpu::Device, eye: XrEye, need_dynamic: bool) {
        match eye {
            XrEye::Left => {
                if self.left.is_none() {
                    self.left = Some(self.build_pair(
                        device,
                        "relic-xr-spacewarp-left",
                        SPACE_WARP_SINGLE_WGSL,
                        "vs_left",
                        None,
                        false,
                    ));
                }
                if need_dynamic && self.dyn_left.is_none() {
                    self.dyn_left = Some(self.build_pair(
                        device,
                        "relic-xr-spacewarp-dyn-left",
                        SPACE_WARP_SINGLE_WGSL,
                        "vs_dyn_left",
                        None,
                        true,
                    ));
                }
                if self.sky_left.is_none() {
                    self.sky_left = Some(self.build_sky(
                        device,
                        "relic-xr-spacewarp-sky-left",
                        SPACE_WARP_SINGLE_WGSL,
                        "vs_sky_single",
                        "fs_sky_left",
                        None,
                    ));
                }
            }
            XrEye::Right => {
                if self.right.is_none() {
                    self.right = Some(self.build_pair(
                        device,
                        "relic-xr-spacewarp-right",
                        SPACE_WARP_SINGLE_WGSL,
                        "vs_right",
                        None,
                        false,
                    ));
                }
                if need_dynamic && self.dyn_right.is_none() {
                    self.dyn_right = Some(self.build_pair(
                        device,
                        "relic-xr-spacewarp-dyn-right",
                        SPACE_WARP_SINGLE_WGSL,
                        "vs_dyn_right",
                        None,
                        true,
                    ));
                }
                if self.sky_right.is_none() {
                    self.sky_right = Some(self.build_sky(
                        device,
                        "relic-xr-spacewarp-sky-right",
                        SPACE_WARP_SINGLE_WGSL,
                        "vs_sky_single",
                        "fs_sky_right",
                        None,
                    ));
                }
            }
        }
    }

    fn ensure_multiview(&mut self, device: &wgpu::Device, need_dynamic: bool) {
        if self.multiview.is_none() {
            self.multiview = Some(self.build_pair(
                device,
                "relic-xr-spacewarp-multiview",
                SPACE_WARP_MULTIVIEW_WGSL,
                "vs_multiview",
                STEREO_MULTIVIEW_MASK,
                false,
            ));
        }
        if need_dynamic && self.dyn_multiview.is_none() {
            self.dyn_multiview = Some(self.build_pair(
                device,
                "relic-xr-spacewarp-dyn-multiview",
                SPACE_WARP_MULTIVIEW_WGSL,
                "vs_dyn_multiview",
                STEREO_MULTIVIEW_MASK,
                true,
            ));
        }
        if self.sky_multiview.is_none() {
            self.sky_multiview = Some(self.build_sky(
                device,
                "relic-xr-spacewarp-sky-multiview",
                SPACE_WARP_MULTIVIEW_WGSL,
                "vs_sky_multiview",
                "fs_sky_multiview",
                STEREO_MULTIVIEW_MASK,
            ));
        }
    }
}

/// Persistent renderer state for quarter-res `XR_FB_space_warp` motion-vector + depth passes.
///
/// Allocates zero GPU resources until [`crate::Renderer::encode_space_warp_motion_into`] is called.
#[derive(Debug, Default)]
pub(crate) struct SpaceWarpMotionState {
    prev_view_proj: Option<[Mat4; 2]>,
    prev_sky_vp: Option<[Mat4; 2]>,
    pipelines: Option<SpaceWarpPipelines>,
    /// Retained per-frame static draw list `(double_sided, batch_order, start, end)`, reused so
    /// coalescing the motion pass's draws never allocates in steady state.
    pub(crate) runs: Vec<(bool, u32, u32, u32)>,
}

impl SpaceWarpMotionState {
    /// Clears previous-frame camera history (call on scene cuts or teleports so the next frame
    /// emits zero motion vectors instead of smearing across the cut).
    #[inline]
    pub(crate) fn reset_history(&mut self) {
        self.prev_view_proj = None;
        self.prev_sky_vp = None;
    }

    /// Uploads current & previous stereo view-projection and far-plane sky reprojection matrices
    /// and ensures the required pipeline pair(s) are compiled.
    pub(crate) fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        curr_vp: [Mat4; 2],
        curr_sky_vp: [Mat4; 2],
        multiview: bool,
        need_dynamic: bool,
    ) {
        let prev_vp = self.prev_view_proj.unwrap_or(curr_vp);
        let prev_sky = self.prev_sky_vp.unwrap_or(curr_sky_vp);
        self.prev_view_proj = Some(curr_vp);
        self.prev_sky_vp = Some(curr_sky_vp);

        let reproj_left = prev_sky[0] * curr_sky_vp[0].inverse();
        let reproj_right = prev_sky[1] * curr_sky_vp[1].inverse();

        let pipes = self
            .pipelines
            .get_or_insert_with(|| SpaceWarpPipelines::new(device));
        if multiview {
            pipes.ensure_multiview(device, need_dynamic);
        } else {
            pipes.ensure_eye(device, XrEye::Left, need_dynamic);
            pipes.ensure_eye(device, XrEye::Right, need_dynamic);
        }
        let uniforms = SpaceWarpUniforms {
            curr_vp_left: curr_vp[0].to_cols_array_2d(),
            prev_vp_left: prev_vp[0].to_cols_array_2d(),
            curr_vp_right: curr_vp[1].to_cols_array_2d(),
            prev_vp_right: prev_vp[1].to_cols_array_2d(),
            reproj_sky_left: reproj_left.to_cols_array_2d(),
            reproj_sky_right: reproj_right.to_cols_array_2d(),
        };
        queue.write_buffer(&pipes.uniform_buf, 0, bytemuck::bytes_of(&uniforms));
    }

    pub(crate) fn bind_group(&self) -> Option<&wgpu::BindGroup> {
        self.pipelines.as_ref().map(|p| &p.bind_group)
    }

    pub(crate) fn multiview_pipelines(&self) -> Option<&[wgpu::RenderPipeline; 2]> {
        self.pipelines.as_ref().and_then(|p| p.multiview.as_ref())
    }

    pub(crate) fn dynamic_multiview_pipelines(&self) -> Option<&[wgpu::RenderPipeline; 2]> {
        self.pipelines
            .as_ref()
            .and_then(|p| p.dyn_multiview.as_ref())
    }

    pub(crate) fn sky_multiview_pipeline(&self) -> Option<&wgpu::RenderPipeline> {
        self.pipelines
            .as_ref()
            .and_then(|p| p.sky_multiview.as_ref())
    }

    pub(crate) fn eye_pipelines(&self, eye: XrEye) -> Option<&[wgpu::RenderPipeline; 2]> {
        self.pipelines.as_ref().and_then(|p| match eye {
            XrEye::Left => p.left.as_ref(),
            XrEye::Right => p.right.as_ref(),
        })
    }

    pub(crate) fn dynamic_eye_pipelines(&self, eye: XrEye) -> Option<&[wgpu::RenderPipeline; 2]> {
        self.pipelines.as_ref().and_then(|p| match eye {
            XrEye::Left => p.dyn_left.as_ref(),
            XrEye::Right => p.dyn_right.as_ref(),
        })
    }

    pub(crate) fn sky_eye_pipeline(&self, eye: XrEye) -> Option<&wgpu::RenderPipeline> {
        self.pipelines.as_ref().and_then(|p| match eye {
            XrEye::Left => p.sky_left.as_ref(),
            XrEye::Right => p.sky_right.as_ref(),
        })
    }

    pub(crate) fn compiled_pipeline_count(&self) -> usize {
        let Some(p) = &self.pipelines else {
            return 0;
        };
        let pairs = usize::from(p.left.is_some())
            + usize::from(p.right.is_some())
            + usize::from(p.multiview.is_some())
            + usize::from(p.dyn_left.is_some())
            + usize::from(p.dyn_right.is_some())
            + usize::from(p.dyn_multiview.is_some());
        let skies = usize::from(p.sky_left.is_some())
            + usize::from(p.sky_right.is_some())
            + usize::from(p.sky_multiview.is_some());
        pairs * 2 + skies
    }

    pub(crate) fn ensure_layout(&mut self, device: &wgpu::Device) -> &wgpu::PipelineLayout {
        &self
            .pipelines
            .get_or_insert_with(|| SpaceWarpPipelines::new(device))
            .layout
    }

    #[inline]
    pub(crate) fn has_multiview_static(&self) -> bool {
        self.multiview_pipelines().is_some()
    }

    #[inline]
    pub(crate) fn has_multiview_dynamic(&self) -> bool {
        self.dynamic_multiview_pipelines().is_some()
    }

    #[inline]
    pub(crate) fn has_multiview_sky(&self) -> bool {
        self.sky_multiview_pipeline().is_some()
    }

    pub(crate) fn build_multiview_static(
        device: &wgpu::Device,
        layout: &wgpu::PipelineLayout,
    ) -> [wgpu::RenderPipeline; 2] {
        SpaceWarpPipelines::build_pair_with_layout(
            layout,
            device,
            "relic-xr-spacewarp-multiview",
            SPACE_WARP_MULTIVIEW_WGSL,
            "vs_multiview",
            STEREO_MULTIVIEW_MASK,
            false,
        )
    }

    pub(crate) fn build_multiview_dynamic(
        device: &wgpu::Device,
        layout: &wgpu::PipelineLayout,
    ) -> [wgpu::RenderPipeline; 2] {
        SpaceWarpPipelines::build_pair_with_layout(
            layout,
            device,
            "relic-xr-spacewarp-dyn-multiview",
            SPACE_WARP_MULTIVIEW_WGSL,
            "vs_dyn_multiview",
            STEREO_MULTIVIEW_MASK,
            true,
        )
    }

    pub(crate) fn build_multiview_sky(
        device: &wgpu::Device,
        layout: &wgpu::PipelineLayout,
    ) -> wgpu::RenderPipeline {
        SpaceWarpPipelines::build_sky_with_layout(
            layout,
            device,
            "relic-xr-spacewarp-sky-multiview",
            SPACE_WARP_MULTIVIEW_WGSL,
            "vs_sky_multiview",
            "fs_sky_multiview",
            STEREO_MULTIVIEW_MASK,
        )
    }

    pub(crate) fn install_multiview_static(&mut self, pipes: [wgpu::RenderPipeline; 2]) {
        if let Some(p) = &mut self.pipelines {
            p.multiview = Some(pipes);
        }
    }

    pub(crate) fn install_multiview_dynamic(&mut self, pipes: [wgpu::RenderPipeline; 2]) {
        if let Some(p) = &mut self.pipelines {
            p.dyn_multiview = Some(pipes);
        }
    }

    pub(crate) fn install_multiview_sky(&mut self, pipe: wgpu::RenderPipeline) {
        if let Some(p) = &mut self.pipelines {
            p.sky_multiview = Some(pipe);
        }
    }
}

/// Begins a SpaceWarp motion-vector (`Rgba16Float`, cleared to `0`) + depth (`Depth32Float`,
/// cleared to `1.0`) render pass with `StoreOp::Store` on both attachments.
pub(crate) fn begin_space_warp_pass<'e>(
    encoder: &'e mut wgpu::CommandEncoder,
    motion_view: &'e wgpu::TextureView,
    depth_view: &'e wgpu::TextureView,
    multiview_mask: Option<NonZeroU32>,
    timestamps: Option<wgpu::RenderPassTimestampWrites<'_>>,
) -> wgpu::RenderPass<'e> {
    encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("relic-xr-spacewarp-motion-pass"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: motion_view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
            view: depth_view,
            depth_ops: Some(wgpu::Operations {
                load: wgpu::LoadOp::Clear(1.0),
                store: wgpu::StoreOp::Store,
            }),
            stencil_ops: None,
        }),
        timestamp_writes: timestamps,
        occlusion_query_set: None,
        multiview_mask,
    })
}

const SPACE_WARP_SINGLE_WGSL: &str = r#"
struct SpaceWarpUniforms {
    curr_vp_left: mat4x4<f32>,
    prev_vp_left: mat4x4<f32>,
    curr_vp_right: mat4x4<f32>,
    prev_vp_right: mat4x4<f32>,
    reproj_sky_left: mat4x4<f32>,
    reproj_sky_right: mat4x4<f32>,
};

@group(0) @binding(0) var<uniform> u: SpaceWarpUniforms;

struct VertIn {
    @location(0) pos: vec3<f32>,
    @location(1) inst_pos_emissive: vec4<f32>,
    @location(2) inst_scale_fog: vec4<f32>,
    @location(3) inst_rot: vec4<f32>,
};

fn quat_rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

struct VertOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) curr_clip: vec4<f32>,
    @location(1) prev_clip: vec4<f32>,
};

struct SkyOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) ndc: vec2<f32>,
};

@vertex
fn vs_left(v: VertIn) -> VertOut {
    let world_pos = v.inst_pos_emissive.xyz + quat_rotate(v.inst_rot, v.pos * v.inst_scale_fog.xyz);
    let world = vec4<f32>(world_pos, 1.0);
    let curr = u.curr_vp_left * world;
    let prev = u.prev_vp_left * world;
    return VertOut(curr, curr, prev);
}

@vertex
fn vs_right(v: VertIn) -> VertOut {
    let world_pos = v.inst_pos_emissive.xyz + quat_rotate(v.inst_rot, v.pos * v.inst_scale_fog.xyz);
    let world = vec4<f32>(world_pos, 1.0);
    let curr = u.curr_vp_right * world;
    let prev = u.prev_vp_right * world;
    return VertOut(curr, curr, prev);
}

struct DynVertIn {
    @location(0) pos: vec3<f32>,
    @location(1) inst_pos_emissive: vec4<f32>,
    @location(2) inst_scale_fog: vec4<f32>,
    @location(3) inst_rot: vec4<f32>,
    @location(4) prev_pos: vec4<f32>,
    @location(5) prev_scale: vec4<f32>,
    @location(6) prev_rot: vec4<f32>,
};

@vertex
fn vs_dyn_left(v: DynVertIn) -> VertOut {
    let curr_world = vec4<f32>(
        v.inst_pos_emissive.xyz + quat_rotate(v.inst_rot, v.pos * v.inst_scale_fog.xyz),
        1.0,
    );
    let prev_world = vec4<f32>(
        v.prev_pos.xyz + quat_rotate(v.prev_rot, v.pos * v.prev_scale.xyz),
        1.0,
    );
    let curr = u.curr_vp_left * curr_world;
    let prev = u.prev_vp_left * prev_world;
    return VertOut(curr, curr, prev);
}

@vertex
fn vs_dyn_right(v: DynVertIn) -> VertOut {
    let curr_world = vec4<f32>(
        v.inst_pos_emissive.xyz + quat_rotate(v.inst_rot, v.pos * v.inst_scale_fog.xyz),
        1.0,
    );
    let prev_world = vec4<f32>(
        v.prev_pos.xyz + quat_rotate(v.prev_rot, v.pos * v.prev_scale.xyz),
        1.0,
    );
    let curr = u.curr_vp_right * curr_world;
    let prev = u.prev_vp_right * prev_world;
    return VertOut(curr, curr, prev);
}

@fragment
fn fs_motion(in: VertOut) -> @location(0) vec4<f32> {
    let curr_w = select(in.curr_clip.w, 1e-6, abs(in.curr_clip.w) < 1e-6);
    let prev_w = select(in.prev_clip.w, 1e-6, abs(in.prev_clip.w) < 1e-6);
    let curr_ndc = in.curr_clip.xyz / curr_w;
    let prev_ndc = in.prev_clip.xyz / prev_w;
    // OpenXR XR_FB_space_warp NDC convention: +X right [-1, 1], +Y up [-1, 1], +Z [0, 1].
    // wgpu WGSL clip space is already +Y up (wgpu-hal flips Vulkan viewport height internally).
    return vec4<f32>(curr_ndc - prev_ndc, 0.0);
}

@vertex
fn vs_sky_single(@builtin(vertex_index) vi: u32) -> SkyOut {
    let x = f32((vi << 1u) & 2u);
    let y = f32(vi & 2u);
    let ndc = vec2<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0);
    return SkyOut(vec4<f32>(ndc.x, ndc.y, 1.0, 1.0), ndc);
}

fn eval_sky_motion(ndc: vec2<f32>, reproj: mat4x4<f32>) -> vec4<f32> {
    let prev_clip = reproj * vec4<f32>(ndc.x, ndc.y, 1.0, 1.0);
    let prev_w = select(prev_clip.w, 1e-6, abs(prev_clip.w) < 1e-6);
    let prev_ndc = prev_clip.xyz / prev_w;
    return vec4<f32>(ndc.x - prev_ndc.x, ndc.y - prev_ndc.y, 0.0, 0.0);
}

@fragment
fn fs_sky_left(in: SkyOut) -> @location(0) vec4<f32> {
    return eval_sky_motion(in.ndc, u.reproj_sky_left);
}

@fragment
fn fs_sky_right(in: SkyOut) -> @location(0) vec4<f32> {
    return eval_sky_motion(in.ndc, u.reproj_sky_right);
}
"#;

const SPACE_WARP_MULTIVIEW_WGSL: &str = r#"
struct SpaceWarpUniforms {
    curr_vp_left: mat4x4<f32>,
    prev_vp_left: mat4x4<f32>,
    curr_vp_right: mat4x4<f32>,
    prev_vp_right: mat4x4<f32>,
    reproj_sky_left: mat4x4<f32>,
    reproj_sky_right: mat4x4<f32>,
};

@group(0) @binding(0) var<uniform> u: SpaceWarpUniforms;

struct VertIn {
    @location(0) pos: vec3<f32>,
    @location(1) inst_pos_emissive: vec4<f32>,
    @location(2) inst_scale_fog: vec4<f32>,
    @location(3) inst_rot: vec4<f32>,
};

fn quat_rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

struct VertOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) curr_clip: vec4<f32>,
    @location(1) prev_clip: vec4<f32>,
};

struct SkyOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) ndc: vec2<f32>,
    @location(1) @interpolate(flat) view_index: u32,
};

@vertex
fn vs_multiview(v: VertIn, @builtin(view_index) view_index: u32) -> VertOut {
    let world_pos = v.inst_pos_emissive.xyz + quat_rotate(v.inst_rot, v.pos * v.inst_scale_fog.xyz);
    let world = vec4<f32>(world_pos, 1.0);
    var curr_vp = u.curr_vp_left;
    var prev_vp = u.prev_vp_left;
    if (view_index != 0u) {
        curr_vp = u.curr_vp_right;
        prev_vp = u.prev_vp_right;
    }
    let curr = curr_vp * world;
    let prev = prev_vp * world;
    return VertOut(curr, curr, prev);
}

struct DynVertIn {
    @location(0) pos: vec3<f32>,
    @location(1) inst_pos_emissive: vec4<f32>,
    @location(2) inst_scale_fog: vec4<f32>,
    @location(3) inst_rot: vec4<f32>,
    @location(4) prev_pos: vec4<f32>,
    @location(5) prev_scale: vec4<f32>,
    @location(6) prev_rot: vec4<f32>,
};

@vertex
fn vs_dyn_multiview(v: DynVertIn, @builtin(view_index) view_index: u32) -> VertOut {
    let curr_world = vec4<f32>(
        v.inst_pos_emissive.xyz + quat_rotate(v.inst_rot, v.pos * v.inst_scale_fog.xyz),
        1.0,
    );
    let prev_world = vec4<f32>(
        v.prev_pos.xyz + quat_rotate(v.prev_rot, v.pos * v.prev_scale.xyz),
        1.0,
    );
    var curr_vp = u.curr_vp_left;
    var prev_vp = u.prev_vp_left;
    if (view_index != 0u) {
        curr_vp = u.curr_vp_right;
        prev_vp = u.prev_vp_right;
    }
    let curr = curr_vp * curr_world;
    let prev = prev_vp * prev_world;
    return VertOut(curr, curr, prev);
}

@fragment
fn fs_motion(in: VertOut) -> @location(0) vec4<f32> {
    let curr_w = select(in.curr_clip.w, 1e-6, abs(in.curr_clip.w) < 1e-6);
    let prev_w = select(in.prev_clip.w, 1e-6, abs(in.prev_clip.w) < 1e-6);
    let curr_ndc = in.curr_clip.xyz / curr_w;
    let prev_ndc = in.prev_clip.xyz / prev_w;
    // OpenXR XR_FB_space_warp NDC convention: +X right [-1, 1], +Y up [-1, 1], +Z [0, 1].
    return vec4<f32>(curr_ndc - prev_ndc, 0.0);
}

@vertex
fn vs_sky_multiview(@builtin(vertex_index) vi: u32, @builtin(view_index) view_index: u32) -> SkyOut {
    let x = f32((vi << 1u) & 2u);
    let y = f32(vi & 2u);
    let ndc = vec2<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0);
    return SkyOut(vec4<f32>(ndc.x, ndc.y, 1.0, 1.0), ndc, view_index);
}

@fragment
fn fs_sky_multiview(in: SkyOut) -> @location(0) vec4<f32> {
    var reproj = u.reproj_sky_left;
    if (in.view_index != 0u) {
        reproj = u.reproj_sky_right;
    }
    let prev_clip = reproj * vec4<f32>(in.ndc.x, in.ndc.y, 1.0, 1.0);
    let prev_w = select(prev_clip.w, 1e-6, abs(prev_clip.w) < 1e-6);
    let prev_ndc = prev_clip.xyz / prev_w;
    return vec4<f32>(in.ndc.x - prev_ndc.x, in.ndc.y - prev_ndc.y, 0.0, 0.0);
}
"#;

#[cfg(test)]
mod tests {
    use glam::Vec3;
    use relic_core::{
        BoxGeometry, DirectionalLight, Mesh, Scene, StandardMaterial, XrPose, XrStereoViews,
    };

    use super::*;
    use crate::{
        GpuContext, GpuContextOptions, OffscreenTarget, Renderer, StereoTarget, TargetFormats,
    };

    #[test]
    fn space_warp_uniforms_are_16_byte_aligned() {
        assert_eq!(std::mem::size_of::<SpaceWarpUniforms>(), 384);
        assert_eq!(std::mem::size_of::<SpaceWarpUniforms>() % 16, 0);
    }

    #[test]
    fn space_warp_motion_emits_zero_on_first_frame_and_directional_ndc_delta_on_camera_pan() {
        let Ok(gpu) = GpuContext::headless_with(GpuContextOptions::new()) else {
            return;
        };
        let mut scene = Scene::new()
            .with_background(0x000000)
            .with_directional_light(DirectionalLight::new(Vec3::Y, 2.0));
        let cube = scene.add_mesh(Mesh::new(
            BoxGeometry::cube(1.0),
            StandardMaterial::from_hex(0xcccccc),
        ));
        if let Some(t) = scene.graph_mut().transform_mut(cube) {
            t.position = Vec3::new(0.1, -0.05, 0.5);
            t.rotation = glam::Quat::from_rotation_y(0.3);
            t.scale = Vec3::splat(1.8);
        }

        let formats = TargetFormats::single_sample();
        let left_color = OffscreenTarget::new(&gpu.device, 64, 64, formats);
        let right_color = OffscreenTarget::new(&gpu.device, 64, 64, formats);
        let mut renderer = Renderer::new(&gpu.device, formats);

        let (mw, mh) = (32_u32, 32_u32);
        let make_tex = |label, format| {
            gpu.device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: mw,
                    height: mh,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            })
        };
        let left_motion_tex = make_tex("sw-lm", SPACE_WARP_MOTION_FORMAT);
        let right_motion_tex = make_tex("sw-rm", SPACE_WARP_MOTION_FORMAT);
        let left_depth_tex = make_tex("sw-ld", DEPTH_FORMAT);
        let right_depth_tex = make_tex("sw-rd", DEPTH_FORMAT);
        let lm_view = left_motion_tex.create_view(&Default::default());
        let rm_view = right_motion_tex.create_view(&Default::default());
        let ld_view = left_depth_tex.create_view(&Default::default());
        let rd_view = right_depth_tex.create_view(&Default::default());

        let read_center_motion = |tex: &wgpu::Texture| -> [f32; 4] {
            let bpr = 256_u32;
            let buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("sw-readback"),
                size: u64::from(bpr * mh),
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            let mut enc = gpu
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("sw-copy"),
                });
            enc.copy_texture_to_buffer(
                tex.as_image_copy(),
                wgpu::TexelCopyBufferInfo {
                    buffer: &buf,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(bpr),
                        rows_per_image: Some(mh),
                    },
                },
                wgpu::Extent3d {
                    width: mw,
                    height: mh,
                    depth_or_array_layers: 1,
                },
            );
            gpu.queue.submit([enc.finish()]);
            let slice = buf.slice(..);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |res| {
                tx.send(res).expect("send");
            });
            gpu.device
                .poll(wgpu::PollType::wait_indefinitely())
                .expect("poll");
            rx.recv().expect("recv").expect("map");
            let mapped = slice.get_mapped_range().expect("range");
            let off = (mh / 2 * bpr + mw / 2 * 8) as usize;
            let f16_to_f32 = |lo: u8, hi: u8| -> f32 {
                let bits = u16::from_le_bytes([lo, hi]);
                let sign = u32::from((bits >> 15) & 1);
                let exp = u32::from((bits >> 10) & 0x1f);
                let frac = u32::from(bits & 0x3ff);
                if exp == 0 {
                    if frac == 0 {
                        return if sign == 1 { -0.0 } else { 0.0 };
                    }
                    let v = (frac as f32) * 2.0_f32.powi(-24);
                    return if sign == 1 { -v } else { v };
                }
                let f32_bits = (sign << 31) | ((exp + 112) << 23) | (frac << 13);
                f32::from_bits(f32_bits)
            };
            [
                f16_to_f32(mapped[off], mapped[off + 1]),
                f16_to_f32(mapped[off + 2], mapped[off + 3]),
                f16_to_f32(mapped[off + 4], mapped[off + 5]),
                f16_to_f32(mapped[off + 6], mapped[off + 7]),
            ]
        };

        // Frame 1: no previous history -> motion vector must be 0.
        let stereo_1 = XrStereoViews::from_head_pose(
            XrPose::from_position(Vec3::new(0.0, 0.0, 4.0)),
            0.064,
            1.0,
            1.0,
        );
        {
            let mut enc = gpu
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("sw-f1"),
                });
            renderer.encode_stereo_into(
                &gpu.device,
                &gpu.queue,
                &mut enc,
                &scene,
                &stereo_1,
                StereoTarget::from_offscreen(&left_color, &right_color),
            );
            renderer.encode_space_warp_motion_into(
                &gpu.device,
                &gpu.queue,
                &mut enc,
                &stereo_1,
                SpaceWarpMotionTarget::Stereo {
                    left_motion: &lm_view,
                    right_motion: &rm_view,
                    left_depth: &ld_view,
                    right_depth: &rd_view,
                },
            );
            gpu.queue.submit([enc.finish()]);
        }
        let m1 = read_center_motion(&left_motion_tex);
        assert!(
            m1[0].abs() < 1e-3 && m1[1].abs() < 1e-3,
            "frame 1 motion should be zero, got {m1:?}"
        );

        // Frame 2: camera moves +X (right) -> static cube shifts -X (left) in screen NDC.
        let stereo_2 = XrStereoViews::from_head_pose(
            XrPose::from_position(Vec3::new(0.4, 0.0, 4.0)),
            0.064,
            1.0,
            1.0,
        );
        {
            let mut enc = gpu
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("sw-f2"),
                });
            renderer.encode_stereo_into(
                &gpu.device,
                &gpu.queue,
                &mut enc,
                &scene,
                &stereo_2,
                StereoTarget::from_offscreen(&left_color, &right_color),
            );
            renderer.encode_space_warp_motion_into(
                &gpu.device,
                &gpu.queue,
                &mut enc,
                &stereo_2,
                SpaceWarpMotionTarget::Stereo {
                    left_motion: &lm_view,
                    right_motion: &rm_view,
                    left_depth: &ld_view,
                    right_depth: &rd_view,
                },
            );
            gpu.queue.submit([enc.finish()]);
        }
        let m2 = read_center_motion(&left_motion_tex);
        assert!(
            m2[0] < -0.05 && m2[1].abs() < 1e-2,
            "camera panning right should produce negative X NDC motion on static cube, got {m2:?}"
        );

        // Frame 3: camera moves +Y (up) and yaws left -> static cube shifts -Y (down) in +Y-up NDC,
        // and far-plane sky pixels at corner (1, 1) pick up positive +X rotational motion.
        let stereo_3 = XrStereoViews::from_head_pose(
            XrPose::new(
                Vec3::new(0.4, 0.4, 4.0),
                glam::Quat::from_rotation_y(0.15),
            ),
            0.064,
            1.0,
            1.0,
        );
        {
            let mut enc = gpu
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("sw-f3"),
                });
            renderer.encode_stereo_into(
                &gpu.device,
                &gpu.queue,
                &mut enc,
                &scene,
                &stereo_3,
                StereoTarget::from_offscreen(&left_color, &right_color),
            );
            renderer.encode_space_warp_motion_into(
                &gpu.device,
                &gpu.queue,
                &mut enc,
                &stereo_3,
                SpaceWarpMotionTarget::Stereo {
                    left_motion: &lm_view,
                    right_motion: &rm_view,
                    left_depth: &ld_view,
                    right_depth: &rd_view,
                },
            );
            gpu.queue.submit([enc.finish()]);
        }
        let m3 = read_center_motion(&left_motion_tex);
        assert!(
            m3[1] < -0.05,
            "camera moving +Y should produce negative Y NDC motion (+Y-up convention), got {m3:?}"
        );

        // Frame 4: camera stays completely stationary while the cube moves +0.35 in +X and +0.25
        // in +Y -> per-object dynamic SpaceWarp pass must emit positive +X and +Y NDC motion!
        if let Some(t) = scene.graph_mut().transform_mut(cube) {
            t.position += Vec3::new(0.35, 0.25, 0.0);
        }
        {
            let mut enc = gpu
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("sw-f4"),
                });
            renderer.encode_stereo_into(
                &gpu.device,
                &gpu.queue,
                &mut enc,
                &scene,
                &stereo_3,
                StereoTarget::from_offscreen(&left_color, &right_color),
            );
            renderer.encode_space_warp_motion_into(
                &gpu.device,
                &gpu.queue,
                &mut enc,
                &stereo_3,
                SpaceWarpMotionTarget::Stereo {
                    left_motion: &lm_view,
                    right_motion: &rm_view,
                    left_depth: &ld_view,
                    right_depth: &rd_view,
                },
            );
            gpu.queue.submit([enc.finish()]);
        }
        let m4 = read_center_motion(&left_motion_tex);
        assert!(
            m4[0] > 0.04 && m4[1] > 0.02,
            "moving object with stationary camera must emit positive +X/+Y NDC motion, got {m4:?}"
        );

        // Frame 5: place an alpha-cutout (`!draw.solid`) foliage card directly in front of the
        // camera and move ONLY that cutout card in -X while keeping the solid cube and camera
        // stationary -> SpaceWarp must skip `!draw.solid` cutouts and emit ~0 motion on the solid
        // cube behind it rather than stamping a solid bounding box for the cutout card!
        let cutout_card = scene.add_mesh(
            Mesh::new(
                BoxGeometry::cube(2.0),
                StandardMaterial::from_hex(0x40a040).with_alpha_cutoff(0.5),
            )
            .with_xyz(0.0, 0.0, 1.5),
        );
        for dx in [0.0_f32, -0.45_f32] {
            if let Some(t) = scene.graph_mut().transform_mut(cutout_card) {
                t.position.x = dx;
            }
            let mut enc = gpu
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("sw-cutout"),
                });
            renderer.encode_stereo_into(
                &gpu.device,
                &gpu.queue,
                &mut enc,
                &scene,
                &stereo_3,
                StereoTarget::from_offscreen(&left_color, &right_color),
            );
            renderer.encode_space_warp_motion_into(
                &gpu.device,
                &gpu.queue,
                &mut enc,
                &stereo_3,
                SpaceWarpMotionTarget::Stereo {
                    left_motion: &lm_view,
                    right_motion: &rm_view,
                    left_depth: &ld_view,
                    right_depth: &rd_view,
                },
            );
            gpu.queue.submit([enc.finish()]);
        }
        let m5 = read_center_motion(&left_motion_tex);
        assert!(
            m5[0].abs() < 1.0e-3 && m5[1].abs() < 1.0e-3,
            "moving alpha-cutout card must be skipped by SpaceWarp motion pass, got {m5:?}"
        );
    }
}
