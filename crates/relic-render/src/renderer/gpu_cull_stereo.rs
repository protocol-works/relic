//! Single-pass stereoscopic (`VK_KHR_multiview`) and dual-eye (`wgpu::Features::empty()`)
//! two-phase GPU `HiZPyramid` occlusion culling and depth pre-pass orchestration on [`Renderer`].

use bytemuck::{Pod, Zeroable};
use relic_core::Camera;
use wgpu::util::DeviceExt;

use super::Renderer;
use super::opaque::GpuIndirectKind;
use crate::compute::cull::{
    CullCameras, EARLY_INDIRECT_OFFSET, GpuCullMode, GpuInstanceCuller, HiZCameras,
};
use crate::context::{TargetFormats, uniform_entry};
use crate::mesh::{GpuVertex, InstanceData};
use crate::timing::{GpuTimer, sub_compute_pass_writes};
use crate::xr::{EyeTarget, MultiviewTarget, STEREO_MULTIVIEW_MASK};

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct MultiviewDepthUniforms {
    view_proj: [[f32; 4]; 4],
    view_proj_right: [[f32; 4]; 4],
}

const _: () = assert!(std::mem::size_of::<MultiviewDepthUniforms>() == 128);

/// Vertex-only `VK_KHR_multiview` (`multiview_mask = 0b11`) depth pre-pass shader matching the
/// exact `@invariant @builtin(position)` expression of `patch_mesh_wgsl_for_multiview` so
/// `OpaqueColorMode::SolidAfterPrepass` (`CompareFunction::Equal`) matches bit-for-bit.
const MULTIVIEW_DEPTH_PREPASS_WGSL: &str = r#"
struct MultiviewDepthCamera {
    view_proj: mat4x4<f32>,
    view_proj_right: mat4x4<f32>,
};

@group(0) @binding(0) var<uniform> u: MultiviewDepthCamera;

struct DepthVertIn {
    @location(0) pos: vec3<f32>,
    @location(3) inst_pos_emissive: vec4<f32>,
    @location(4) inst_scale_fog: vec4<f32>,
    @location(5) inst_rot: vec4<f32>,
};

struct DepthVertOut {
    @invariant @builtin(position) clip_pos: vec4<f32>,
};

fn quat_rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

@vertex
fn vs_depth_multiview(v: DepthVertIn, @builtin(view_index) view_index: u32) -> DepthVertOut {
    let scaled = v.pos * v.inst_scale_fog.xyz;
    let world_pos = v.inst_pos_emissive.xyz + quat_rotate(v.inst_rot, scaled);
    var out: DepthVertOut;
    if (view_index == 0u) {
        out.clip_pos = u.view_proj * vec4<f32>(world_pos, 1.0);
    } else {
        out.clip_pos = u.view_proj_right * vec4<f32>(world_pos, 1.0);
    }
    return out;
}
"#;

const SINGLE_EYE_DEPTH_PREPASS_WGSL: &str = r#"
struct DepthCamera {
    view_proj: mat4x4<f32>,
};

@group(0) @binding(0) var<uniform> u: DepthCamera;

struct DepthVertIn {
    @location(0) pos: vec3<f32>,
    @location(3) inst_pos_emissive: vec4<f32>,
    @location(4) inst_scale_fog: vec4<f32>,
    @location(5) inst_rot: vec4<f32>,
};

struct DepthVertOut {
    @invariant @builtin(position) clip_pos: vec4<f32>,
};

fn quat_rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

@vertex
fn vs_depth(v: DepthVertIn) -> DepthVertOut {
    let scaled = v.pos * v.inst_scale_fog.xyz;
    let world_pos = v.inst_pos_emissive.xyz + quat_rotate(v.inst_rot, scaled);
    var out: DepthVertOut;
    out.clip_pos = u.view_proj * vec4<f32>(world_pos, 1.0);
    return out;
}
"#;

#[derive(Debug)]
struct MultiviewDepthPipelines {
    formats: TargetFormats,
    uniform_buf: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    pipelines: [wgpu::RenderPipeline; 2],
}

#[derive(Debug)]
struct DualEyeDepthPipelines {
    formats: TargetFormats,
    left_buf: wgpu::Buffer,
    right_buf: wgpu::Buffer,
    left_bg: wgpu::BindGroup,
    right_bg: wgpu::BindGroup,
    pipelines: [wgpu::RenderPipeline; 2],
}

/// Lazily compiled stereoscopic depth pre-pass pipelines for single-pass `VK_KHR_multiview` and
/// two-pass `wgpu::Features::empty()` stereo Hi-Z occlusion culling.
#[derive(Debug, Default)]
pub(super) struct StereoDepthPrepass {
    multiview: Option<MultiviewDepthPipelines>,
    dual_eye: Option<DualEyeDepthPipelines>,
}

fn build_depth_pipeline_pair(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    label: &str,
    wgsl: &str,
    entry_point: &str,
    formats: TargetFormats,
    multiview_mask: Option<std::num::NonZeroU32>,
) -> [wgpu::RenderPipeline; 2] {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(wgsl.into()),
    });
    let vertex_attrs = [wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x3,
        offset: 0,
        shader_location: 0,
    }];
    let instance_attrs = [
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
    ];
    let buffers = [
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
    let make = |double_sided: bool| {
        formats.create_pipeline(
            device,
            &wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some(entry_point),
                    compilation_options: Default::default(),
                    buffers: &buffers,
                },
                fragment: None,
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode: (!double_sided).then_some(wgpu::Face::Back),
                    ..Default::default()
                },
                depth_stencil: formats.depth_state(true, wgpu::CompareFunction::Less),
                multisample: formats.multisample(),
                multiview_mask,
                cache: None,
            },
        )
    };
    [make(false), make(true)]
}

impl StereoDepthPrepass {
    fn ensure_multiview(
        &mut self,
        device: &wgpu::Device,
        formats: TargetFormats,
    ) -> &MultiviewDepthPipelines {
        let needs_rebuild = self.multiview.as_ref().is_none_or(|p| {
            p.formats.depth != formats.depth
                || p.formats.samples != formats.samples
                || p.formats.foveated != formats.foveated
        });
        if needs_rebuild {
            let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("relic-mv-depth-prepass-bgl"),
                entries: &[uniform_entry(0, wgpu::ShaderStages::VERTEX)],
            });
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("relic-mv-depth-prepass-pl"),
                bind_group_layouts: &[Some(&bgl)],
                immediate_size: 0,
            });
            let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("relic-mv-depth-prepass-ub"),
                contents: bytemuck::bytes_of(&MultiviewDepthUniforms::zeroed()),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("relic-mv-depth-prepass-bg"),
                layout: &bgl,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                }],
            });
            let pipelines = build_depth_pipeline_pair(
                device,
                &layout,
                "relic-mv-depth-prepass-pipeline",
                MULTIVIEW_DEPTH_PREPASS_WGSL,
                "vs_depth_multiview",
                formats,
                STEREO_MULTIVIEW_MASK,
            );
            self.multiview = Some(MultiviewDepthPipelines {
                formats,
                uniform_buf,
                bind_group,
                pipelines,
            });
        }
        #[expect(
            clippy::expect_used,
            reason = "initialized immediately above when `needs_rebuild` is true"
        )]
        self.multiview.as_ref().expect("multiview depth pipelines")
    }

    fn ensure_dual_eye(
        &mut self,
        device: &wgpu::Device,
        formats: TargetFormats,
    ) -> &DualEyeDepthPipelines {
        let needs_rebuild = self.dual_eye.as_ref().is_none_or(|p| {
            p.formats.depth != formats.depth || p.formats.samples != formats.samples
        });
        if needs_rebuild {
            let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("relic-stereo-depth-prepass-bgl"),
                entries: &[uniform_entry(0, wgpu::ShaderStages::VERTEX)],
            });
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("relic-stereo-depth-prepass-pl"),
                bind_group_layouts: &[Some(&bgl)],
                immediate_size: 0,
            });
            let zero_mat = [[0.0_f32; 4]; 4];
            let left_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("relic-stereo-depth-left-ub"),
                contents: bytemuck::bytes_of(&zero_mat),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });
            let right_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("relic-stereo-depth-right-ub"),
                contents: bytemuck::bytes_of(&zero_mat),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });
            let left_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("relic-stereo-depth-left-bg"),
                layout: &bgl,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: left_buf.as_entire_binding(),
                }],
            });
            let right_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("relic-stereo-depth-right-bg"),
                layout: &bgl,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: right_buf.as_entire_binding(),
                }],
            });
            let pipelines = build_depth_pipeline_pair(
                device,
                &layout,
                "relic-stereo-depth-prepass-pipeline",
                SINGLE_EYE_DEPTH_PREPASS_WGSL,
                "vs_depth",
                formats,
                None,
            );
            self.dual_eye = Some(DualEyeDepthPipelines {
                formats,
                left_buf,
                right_buf,
                left_bg,
                right_bg,
                pipelines,
            });
        }
        #[expect(
            clippy::expect_used,
            reason = "initialized immediately above when `needs_rebuild` is true"
        )]
        self.dual_eye.as_ref().expect("dual-eye depth pipelines")
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum DepthDrawFilter {
    All,
    DirectOnly,
    IndirectOnly,
}

#[derive(Clone, Copy)]
enum StereoDepthBackend<'a> {
    Multiview(MultiviewTarget<'a>),
    DualEye {
        left: EyeTarget<'a>,
        right: EyeTarget<'a>,
        viewport: Option<[u32; 2]>,
    },
}

impl<'a> StereoDepthBackend<'a> {
    #[inline]
    fn active_size(self) -> (u32, u32) {
        match self {
            Self::Multiview(t) => {
                let [w, h] = t.active_extent();
                (w, h)
            }
            Self::DualEye { left, viewport, .. } => {
                let [w, h] = viewport.unwrap_or([left.width(), left.height()]);
                (w.max(1), h.max(1))
            }
        }
    }

    #[inline]
    fn formats(self) -> TargetFormats {
        match self {
            Self::Multiview(t) => t.pass_formats(),
            Self::DualEye { left, .. } => left.formats(),
        }
    }

    #[inline]
    fn supports_hiz_depth(self) -> bool {
        match self {
            Self::Multiview(t) => {
                let tex = t.depth_view.texture();
                tex.depth_or_array_layers() >= 2
                    && tex.usage().contains(wgpu::TextureUsages::TEXTURE_BINDING)
            }
            Self::DualEye { left, right, .. } => match (left.depth_view(), right.depth_view()) {
                (Some(lv), Some(rv)) => {
                    lv.texture() != rv.texture()
                        && lv
                            .texture()
                            .usage()
                            .contains(wgpu::TextureUsages::TEXTURE_BINDING)
                        && rv
                            .texture()
                            .usage()
                            .contains(wgpu::TextureUsages::TEXTURE_BINDING)
                }
                _ => false,
            },
        }
    }
}

impl Renderer {
    /// Pre-warms the multiview depth pre-pass and compute culler pipelines when `warm_scene`
    /// detects a multiview scene that will execute GPU Hi-Z occlusion culling.
    pub(super) fn warm_multiview_gpu_cull(&mut self, device: &wgpu::Device) {
        if crate::supports_multiview(device) && self.gpu_cull.ensure_culler(device).is_some() {
            let _ = self
                .gpu_cull
                .stereo_depth
                .ensure_multiview(device, self.formats);
        }
    }

    /// Executes two-phase stereo `HiZPyramid` occlusion culling and multiview depth pre-pass for
    /// [`Self::encode_stereo_multiview_into`], returning `true` when `target.depth_view` was
    /// populated by the multiview depth pre-pass.
    pub(super) fn encode_multiview_cull_and_depth_prepass(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        left_cam: &Camera,
        right_cam: &Camera,
        target: MultiviewTarget<'_>,
    ) -> bool {
        if self.offscreen.pass.is_none() && self.gpu_cull.is_enabled() {
            return self.encode_stereo_gpu_cull_flow(
                device,
                queue,
                encoder,
                left_cam,
                right_cam,
                StereoDepthBackend::Multiview(target),
            );
        }
        false
    }

    /// Executes two-phase stereo `HiZPyramid` occlusion culling and dual-eye depth pre-passes for
    /// two-pass [`Self::encode_stereo_into`] / [`Self::encode_stereo_with_stereo_composer`]
    /// (`wgpu::Features::empty()`), returning `true` when both eye depth attachments were
    /// populated by the depth pre-pass.
    pub(super) fn encode_dual_eye_cull_and_depth_prepass(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        left_cam: &Camera,
        right_cam: &Camera,
        left_target: EyeTarget<'_>,
        right_target: EyeTarget<'_>,
        viewport: Option<[u32; 2]>,
    ) -> bool {
        if self.offscreen.pass.is_none() && self.gpu_cull.is_enabled() {
            return self.encode_stereo_gpu_cull_flow(
                device,
                queue,
                encoder,
                left_cam,
                right_cam,
                StereoDepthBackend::DualEye {
                    left: left_target,
                    right: right_target,
                    viewport,
                },
            );
        }
        false
    }

    fn encode_stereo_gpu_cull_flow(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        left_cam: &Camera,
        right_cam: &Camera,
        backend: StereoDepthBackend<'_>,
    ) -> bool {
        let any_solid = self.has_solid_opaque_draws();
        let (w, h) = backend.active_size();
        let samples = backend.formats().samples.max(1);
        let cameras = CullCameras::stereo(left_cam, right_cam);

        let has_gpu_batches = self
            .gpu_cull
            .culler
            .as_ref()
            .is_some_and(GpuInstanceCuller::has_camera_drawn_batches);
        if !has_gpu_batches {
            if let Some(culler) = self.gpu_cull.culler.as_mut() {
                culler.reset_history();
            }
            return false;
        }

        if !self.depth_prepass || !any_solid || !backend.supports_hiz_depth() {
            let timer = self.gpu_timer.as_ref().map(GpuTimer::passes);
            if let Some(culler) = self.gpu_cull.culler.as_mut() {
                culler.encode_cull_and_compact(
                    device,
                    queue,
                    encoder,
                    &self.batches,
                    cameras,
                    None,
                    GpuCullMode::SinglePhase,
                    None,
                    timer,
                );
                culler.commit_frame_static_state(false);
            }
            return false;
        }

        self.prepare_stereo_depth_uniforms(device, queue, encoder, left_cam, right_cam, backend);

        // Static converged stereo frame: 0 compute passes!
        if self
            .gpu_cull
            .culler
            .as_ref()
            .is_some_and(|c| c.can_reuse_static(cameras, (w, h)))
        {
            return self.record_stereo_depth_prepass(encoder, backend, DepthDrawFilter::All, false);
        }

        let prior_cams = self
            .gpu_cull
            .culler
            .as_ref()
            .filter(|c| c.prior_hiz_valid(cameras, (w, h)))
            .and_then(GpuInstanceCuller::prev_stereo_cameras);

        if let Some((prev_left, prev_right)) = prior_cams {
            let static_settle = self
                .gpu_cull
                .culler
                .as_ref()
                .is_some_and(|c| c.is_unchanged_since_prev(cameras, (w, h)));
            // 1. Phase 1: test solid draws against current dual-eye frustums + previous 2-layer stereo Hi-Z.
            {
                let timer = self.gpu_timer.as_ref().map(GpuTimer::passes);
                if let Some(culler) = self.gpu_cull.culler.as_mut() {
                    culler.encode_cull_and_compact(
                        device,
                        queue,
                        encoder,
                        &self.batches,
                        cameras,
                        Some(HiZCameras {
                            primary: &prev_left,
                            secondary: Some(&prev_right),
                            require_inside_screen: true,
                        }),
                        GpuCullMode::TwoPhaseEarly,
                        Some(true),
                        timer,
                    );
                }
            }
            // 2. Early stereo depth pre-pass (`Clear(1.0)`): direct solid occluders + Phase-1 survivors.
            let prepass_ran =
                self.record_stereo_depth_prepass(encoder, backend, DepthDrawFilter::All, false);
            // 3. Build current-frame 2-layer stereo Hi-Z pyramid from both eyes' depth attachments.
            self.encode_stereo_hiz_build(
                device,
                queue,
                encoder,
                backend,
                (w, h, samples),
                left_cam,
                right_cam,
                "hiz:early",
            );
            // 4. Phase 2: re-test Phase-1-occluded candidates against current 2-layer stereo Hi-Z
            //    for zero-popping head-strafe disocclusion, plus single-phase cull on non-solid draws.
            {
                let timer = self.gpu_timer.as_ref().map(GpuTimer::passes);
                let cur_hiz = Some(HiZCameras {
                    primary: left_cam,
                    secondary: Some(right_cam),
                    require_inside_screen: false,
                });
                if let Some(culler) = self.gpu_cull.culler.as_mut() {
                    culler.encode_cull_and_compact(
                        device,
                        queue,
                        encoder,
                        &self.batches,
                        cameras,
                        cur_hiz,
                        GpuCullMode::TwoPhaseLate,
                        Some(true),
                        timer,
                    );
                    if culler.has_active_nonsolid_batches() {
                        culler.encode_cull_and_compact(
                            device,
                            queue,
                            encoder,
                            &self.batches,
                            cameras,
                            cur_hiz,
                            GpuCullMode::SinglePhase,
                            Some(false),
                            timer,
                        );
                    }
                    culler.commit_frame_static_state(static_settle);
                }
            }
            return prepass_ran;
        }

        // Frame 0 / resize / camera teleport (no prior stereo Hi-Z):
        let has_regular_solid = self
            .solid_opaque_draws()
            .iter()
            .any(|d| !d.is_gpu_indirect());
        if has_regular_solid {
            let prepass_ran = self.record_stereo_depth_prepass(
                encoder,
                backend,
                DepthDrawFilter::DirectOnly,
                false,
            );
            self.encode_stereo_hiz_build(
                device,
                queue,
                encoder,
                backend,
                (w, h, samples),
                left_cam,
                right_cam,
                "hiz:early",
            );
            let mut has_solid_gpu = false;
            {
                let timer = self.gpu_timer.as_ref().map(GpuTimer::passes);
                if let Some(culler) = self.gpu_cull.culler.as_mut() {
                    culler.encode_cull_and_compact(
                        device,
                        queue,
                        encoder,
                        &self.batches,
                        cameras,
                        Some(HiZCameras {
                            primary: left_cam,
                            secondary: Some(right_cam),
                            require_inside_screen: false,
                        }),
                        GpuCullMode::SinglePhase,
                        None,
                        timer,
                    );
                    has_solid_gpu = culler.has_active_solid_batches();
                }
            }
            if has_solid_gpu {
                let _ = self.record_stereo_depth_prepass(
                    encoder,
                    backend,
                    DepthDrawFilter::IndirectOnly,
                    true,
                );
                self.encode_stereo_hiz_build(
                    device,
                    queue,
                    encoder,
                    backend,
                    (w, h, samples),
                    left_cam,
                    right_cam,
                    "hiz:refresh",
                );
            }
            if let Some(culler) = self.gpu_cull.culler.as_mut() {
                culler.commit_frame_static_state(false);
            }
            prepass_ran
        } else {
            {
                let timer = self.gpu_timer.as_ref().map(GpuTimer::passes);
                if let Some(culler) = self.gpu_cull.culler.as_mut() {
                    culler.encode_cull_and_compact(
                        device,
                        queue,
                        encoder,
                        &self.batches,
                        cameras,
                        None,
                        GpuCullMode::SinglePhase,
                        None,
                        timer,
                    );
                }
            }
            let prepass_ran =
                self.record_stereo_depth_prepass(encoder, backend, DepthDrawFilter::All, false);
            if prepass_ran {
                self.encode_stereo_hiz_build(
                    device,
                    queue,
                    encoder,
                    backend,
                    (w, h, samples),
                    left_cam,
                    right_cam,
                    "hiz:early",
                );
            }
            if let Some(culler) = self.gpu_cull.culler.as_mut() {
                culler.commit_frame_static_state(false);
            }
            prepass_ran
        }
    }

    fn prepare_stereo_depth_uniforms(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        left_cam: &Camera,
        right_cam: &Camera,
        backend: StereoDepthBackend<'_>,
    ) {
        let formats = backend.formats();
        match backend {
            StereoDepthBackend::Multiview(_) => {
                let pipes = self.gpu_cull.stereo_depth.ensure_multiview(device, formats);
                let uniforms = MultiviewDepthUniforms {
                    view_proj: left_cam.view_proj().to_cols_array_2d(),
                    view_proj_right: right_cam.view_proj().to_cols_array_2d(),
                };
                let mut uploader = crate::upload::BufferUploader::new(
                    &mut self.staging_belt,
                    Some(encoder),
                    queue,
                );
                uploader.write_buffer(&pipes.uniform_buf, 0, bytemuck::bytes_of(&uniforms));
            }
            StereoDepthBackend::DualEye { .. } => {
                let pipes = self.gpu_cull.stereo_depth.ensure_dual_eye(device, formats);
                let left_vp = left_cam.view_proj().to_cols_array_2d();
                let right_vp = right_cam.view_proj().to_cols_array_2d();
                let mut uploader = crate::upload::BufferUploader::new(
                    &mut self.staging_belt,
                    Some(encoder),
                    queue,
                );
                uploader.write_buffer(&pipes.left_buf, 0, bytemuck::bytes_of(&left_vp));
                uploader.write_buffer(&pipes.right_buf, 0, bytemuck::bytes_of(&right_vp));
            }
        }
    }

    fn encode_stereo_hiz_build(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        backend: StereoDepthBackend<'_>,
        (w, h, samples): (u32, u32, u32),
        left_cam: &Camera,
        right_cam: &Camera,
        detail_label: &'static str,
    ) {
        let ts = sub_compute_pass_writes(
            self.gpu_timer.as_ref().map(GpuTimer::passes),
            "hiz pyramid",
            detail_label,
        );
        let Some(culler) = self.gpu_cull.culler.as_mut() else {
            return;
        };
        match backend {
            StereoDepthBackend::Multiview(t) => {
                culler.build_stereo_hiz_from_array(
                    device,
                    queue,
                    encoder,
                    t.depth_view,
                    w,
                    h,
                    samples,
                    left_cam,
                    right_cam,
                    ts,
                );
            }
            StereoDepthBackend::DualEye { left, right, .. } => {
                if let (Some(lv), Some(rv)) = (left.depth_view(), right.depth_view()) {
                    culler.build_stereo_hiz_from_views(
                        device, queue, encoder, lv, rv, w, h, samples, left_cam, right_cam, ts,
                    );
                }
            }
        }
    }

    fn record_stereo_depth_prepass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        backend: StereoDepthBackend<'_>,
        filter: DepthDrawFilter,
        load_existing: bool,
    ) -> bool {
        match backend {
            StereoDepthBackend::Multiview(target) => {
                let Some(mv) = self.gpu_cull.stereo_depth.multiview.as_ref() else {
                    return false;
                };
                let ts = (!load_existing)
                    .then(|| self.pass_timestamps("depth prepass"))
                    .flatten();
                let mut pass = if load_existing {
                    target.begin_depth_prepass_load(encoder)
                } else {
                    target.begin_depth_prepass(encoder, ts)
                };
                if let Some([vw, vh]) = target.clamped_viewport() {
                    pass.set_viewport(0.0, 0.0, vw as f32, vh as f32, 0.0, 1.0);
                    pass.set_scissor_rect(0, 0, vw, vh);
                }
                self.record_stereo_depth_draws(&mut pass, &mv.bind_group, &mv.pipelines, filter);
                true
            }
            StereoDepthBackend::DualEye {
                left,
                right,
                viewport,
            } => {
                let Some(dual) = self.gpu_cull.stereo_depth.dual_eye.as_ref() else {
                    return false;
                };
                for (idx, (eye_target, bg)) in [(left, &dual.left_bg), (right, &dual.right_bg)]
                    .into_iter()
                    .enumerate()
                {
                    let ts = (!load_existing && idx == 0)
                        .then(|| self.pass_timestamps("depth prepass"))
                        .flatten();
                    let opt_pass = if load_existing {
                        eye_target.begin_depth_prepass_load(encoder)
                    } else {
                        eye_target.begin_depth_prepass(encoder, ts)
                    };
                    let Some(mut pass) = opt_pass else {
                        return false;
                    };
                    if let Some([vw, vh]) = viewport {
                        pass.set_viewport(0.0, 0.0, vw as f32, vh as f32, 0.0, 1.0);
                        pass.set_scissor_rect(0, 0, vw, vh);
                    }
                    self.record_stereo_depth_draws(&mut pass, bg, &dual.pipelines, filter);
                }
                true
            }
        }
    }

    fn record_stereo_depth_draws<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        camera_bg: &'a wgpu::BindGroup,
        pipelines: &'a [wgpu::RenderPipeline; 2],
        filter: DepthDrawFilter,
    ) {
        pass.set_bind_group(0, camera_bg, &[]);
        let mut active_ds: Option<bool> = None;
        let mut active_batch_ptr = 0_usize;
        for draw in self.solid_opaque_draws() {
            match filter {
                DepthDrawFilter::All => {}
                DepthDrawFilter::DirectOnly if draw.is_gpu_indirect() => continue,
                DepthDrawFilter::DirectOnly => {}
                DepthDrawFilter::IndirectOnly if !draw.is_gpu_indirect() => continue,
                DepthDrawFilter::IndirectOnly => {}
            }
            let Some(batch) = self.batches.get_id(draw.batch_id) else {
                continue;
            };
            let ds = draw.pipeline.double_sided;
            if active_ds != Some(ds) {
                pass.set_pipeline(&pipelines[usize::from(ds)]);
                active_ds = Some(ds);
            }
            match draw.gpu_indirect {
                GpuIndirectKind::Direct => {
                    batch.pass.draw_depth_prepass_tracked(
                        pass,
                        draw.range.clone(),
                        &mut active_batch_ptr,
                    );
                }
                GpuIndirectKind::RetainedCompacted => {
                    if let Some(cull_batch) = self.gpu_culled_batch(&draw.key) {
                        batch.pass.draw_depth_prepass_indirect(
                            pass,
                            &cull_batch.early_instance_buf,
                            &cull_batch.indirect_args_buf,
                            EARLY_INDIRECT_OFFSET,
                            &mut active_batch_ptr,
                        );
                    }
                }
                GpuIndirectKind::AutoBatchCompacted(slot) => {
                    if let Some(auto_slot) = self
                        .gpu_cull
                        .culler
                        .as_ref()
                        .and_then(|c| c.auto_batches.slot(slot))
                    {
                        batch.pass.draw_depth_prepass_indirect(
                            pass,
                            &auto_slot.early_instance_buf,
                            &auto_slot.indirect_args_buf,
                            EARLY_INDIRECT_OFFSET,
                            &mut active_batch_ptr,
                        );
                    }
                }
                GpuIndirectKind::WholeDrawIndirect(slot) => {
                    if let Some(culler) = self.gpu_cull.culler.as_ref() {
                        let (early_off, _) = self.whole_draw_indirect_offsets(slot, true);
                        batch.pass.draw_depth_prepass_indirect_slice(
                            pass,
                            draw.range.clone(),
                            &culler.whole_draws.indirect_args_buf,
                            early_off,
                            &mut active_batch_ptr,
                        );
                    }
                }
            }
        }
    }
}
