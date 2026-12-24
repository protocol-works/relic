//! Screen-space reflection surface prepass ([`SsrSurfacePipeline`]): stamps the normal-mapped
//! view-space normal, roughness (including physical wetness, clearcoat, and surface detail /
//! parallax / hex-tiling), and specular color (`F0`) of opaque instanced meshes so the stochastic
//! GGX reflection resolve knows how each pixel reflects.

use std::ops::Range;
use std::sync::OnceLock;

use bytemuck::{Pod, Zeroable};
use relic_core::Camera;

use super::ssr_surface_wgsl::build_ssr_surface_wgsl;
use super::stage::{buffer_entry, uniform_buffer};
use crate::color_hook::ColorHookBinding;
use crate::context::{DEPTH_FORMAT, uniform_entry};
use crate::mesh::{GpuVertex, INSTANCE_ATTRS, InstanceData, InstancedMeshPass, VERTEX_ATTRS};
use crate::texture::{DefaultTextures, create_surface_detail_layout};

/// Color format of the SSR surface prepass normal + roughness target (`20`-bit octahedral view
/// normal in `rg`, `10`-bit roughness in `b`, `2`-bit receiver flag in `a`: `4` bytes/pixel).
pub(super) const SURFACE_NORMAL_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgb10a2Unorm;
/// Color format of the SSR surface prepass specular-color target.
pub(super) const SURFACE_SPECULAR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct SurfaceCameraUniforms {
    view_proj: [[f32; 4]; 4],
    view: [[f32; 4]; 4],
    camera_pos: [f32; 4],
    /// `[0.0, texture_lod_bias, 0.0, 0.0]`.
    irr_fog: [f32; 4],
}

/// The prepass shader reads the first eight [`InstanceData`] attributes (locations 3–10: position,
/// scale/wetness, rotation, color/metallic, material, UV transform, shadow/alpha-cutoff flags, and
/// physical clearcoat/IOR parameters).
const SURFACE_INSTANCE_ATTR_COUNT: usize = 8;

/// Tracked GPU bind state across consecutive draws in an SSR surface prepass.
#[derive(Default)]
pub(crate) struct ActiveSurfaceDrawState {
    pipeline_key: Option<(bool, bool)>,
    batch_ptr: usize,
    material_ptr: usize,
    detail_ptr: usize,
}

/// Surface prepass pipeline stamping instanced `(GpuVertex, InstanceData)` meshes into
/// [`super::EffectComposer::begin_ssr_surface`]: normal-mapped view-space normal + roughness
/// (respecting material normal/roughness/AO maps, wetness, clearcoat, and optional `@group(2)`
/// detail/parallax/hex-tiling) and specular color + receiver mask.
#[derive(Debug)]
pub struct SsrSurfacePipeline {
    hook: Option<ColorHookBinding>,
    device: wgpu::Device,
    cam_bgl: wgpu::BindGroupLayout,
    /// `[cull_back, double_sided]` base pipelines.
    pipelines: [wgpu::RenderPipeline; 2],
    /// Lazily compiled `[cull_back, double_sided]` `@group(2)` surface-detail pipelines.
    detail_pipelines: OnceLock<[wgpu::RenderPipeline; 2]>,
    camera_buf: wgpu::Buffer,
    camera_bg: wgpu::BindGroup,
    defaults: DefaultTextures,
}

impl SsrSurfacePipeline {
    /// Compiles the instanced surface prepass pipeline.
    pub fn new(device: &wgpu::Device) -> Self {
        Self::with_hook(device, None)
    }

    pub(crate) fn with_hook(device: &wgpu::Device, hook: Option<&ColorHookBinding>) -> Self {
        let cam_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-ssr-surface-cam-bgl"),
            entries: &ColorHookBinding::with_layout_entry(
                hook,
                &[uniform_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT)],
            ),
        });
        let defaults = DefaultTextures::from_device(device);
        let pipelines = Self::compile_pair(device, &cam_bgl, &defaults.layout, None, hook);
        let camera_buf =
            uniform_buffer::<SurfaceCameraUniforms>(device, "relic-ssr-surface-cam-ub");
        let camera_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-ssr-surface-cam-bg"),
            layout: &cam_bgl,
            entries: &ColorHookBinding::with_entry(hook, &[buffer_entry(0, &camera_buf)]),
        });
        Self {
            hook: hook.cloned(),
            device: device.clone(),
            cam_bgl,
            pipelines,
            detail_pipelines: OnceLock::new(),
            camera_buf,
            camera_bg,
            defaults,
        }
    }

    fn compile_pair(
        device: &wgpu::Device,
        cam_bgl: &wgpu::BindGroupLayout,
        mat_bgl: &wgpu::BindGroupLayout,
        detail_bgl: Option<&wgpu::BindGroupLayout>,
        hook: Option<&ColorHookBinding>,
    ) -> [wgpu::RenderPipeline; 2] {
        let with_detail = detail_bgl.is_some();
        let wgsl = build_ssr_surface_wgsl(with_detail);
        let label = if with_detail {
            "relic-ssr-surface-detail-shader"
        } else {
            "relic-ssr-surface-shader"
        };
        let shader = crate::shader_module::create(
            device,
            label,
            &wgsl,
            hook.map(|hook| hook.shader(0)),
            None,
        );
        let layout = if let Some(detail) = detail_bgl {
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("relic-ssr-surface-detail-pl"),
                bind_group_layouts: &[Some(cam_bgl), Some(mat_bgl), Some(detail)],
                immediate_size: 0,
            })
        } else {
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("relic-ssr-surface-pl"),
                bind_group_layouts: &[Some(cam_bgl), Some(mat_bgl)],
                immediate_size: 0,
            })
        };
        let buffers = [
            Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<GpuVertex>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &VERTEX_ATTRS,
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
        [Some(wgpu::Face::Back), None].map(|cull_mode| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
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
                    cull_mode,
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
            })
        })
    }

    /// Compiles one pipeline of every shader variant.
    #[cfg(test)]
    pub(crate) fn compile_every_shader(&self) {
        for with_detail in [false, true] {
            self.pipeline_for(with_detail, false);
        }
    }

    fn pipeline_for(&self, with_detail: bool, double_sided: bool) -> &wgpu::RenderPipeline {
        let idx = usize::from(double_sided);
        if with_detail {
            let pair = self.detail_pipelines.get_or_init(|| {
                let detail_bgl = create_surface_detail_layout(&self.device);
                Self::compile_pair(
                    &self.device,
                    &self.cam_bgl,
                    &self.defaults.layout,
                    Some(&detail_bgl),
                    self.hook.as_ref(),
                )
            });
            &pair[idx]
        } else {
            &self.pipelines[idx]
        }
    }

    /// Uploads `camera`'s view, view-projection, and eye position prior to recording surface draws.
    pub fn upload_camera(&self, queue: &wgpu::Queue, camera: &Camera) {
        let mut uploader = crate::upload::BufferUploader::from_queue(queue);
        self.upload_camera_with(&mut uploader, camera, 0.0);
    }

    /// Like [`Self::upload_camera`], writing through `uploader` with an optional texture mip bias.
    pub(crate) fn upload_camera_with(
        &self,
        uploader: &mut crate::upload::BufferUploader<'_>,
        camera: &Camera,
        lod_bias: f32,
    ) {
        self.defaults.ensure_uploaded_shared(uploader.queue());
        let uniforms = SurfaceCameraUniforms {
            view_proj: camera.view_proj().to_cols_array_2d(),
            view: camera.view_matrix().to_cols_array_2d(),
            camera_pos: [camera.eye.x, camera.eye.y, camera.eye.z, 1.0],
            irr_fog: [0.0, lod_bias, 0.0, 0.0],
        };
        uploader.write_buffer(&self.camera_buf, 0, bytemuck::bytes_of(&uniforms));
    }

    /// Stamps `instance_range` of an [`InstancedMeshPass`] into an active surface prepass using
    /// default fallback material maps (call [`Self::upload_camera`] and
    /// [`super::EffectComposer::begin_ssr_surface`] first).
    pub fn draw_instanced(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        mesh_pass: &InstancedMeshPass,
        instance_range: Range<u32>,
    ) {
        self.draw_instanced_material(pass, mesh_pass, None, instance_range);
    }

    /// Stamps `instance_range` of an [`InstancedMeshPass`] into an active surface prepass with an
    /// optional `@group(1)` PBR material bind group (albedo, normal, roughness, emissive, and AO
    /// maps) matching [`DefaultTextures::layout`].
    pub fn draw_instanced_material(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        mesh_pass: &InstancedMeshPass,
        material_bg: Option<&wgpu::BindGroup>,
        instance_range: Range<u32>,
    ) {
        let mut state = ActiveSurfaceDrawState::default();
        self.draw_instanced_detailed(
            pass,
            mesh_pass,
            material_bg,
            None,
            true,
            instance_range,
            &mut state,
        );
    }

    /// Stamps `instance_range` with optional `@group(2)` surface-detail maps, backface culling,
    /// and tracked pipeline/bind-group state.
    pub(crate) fn draw_instanced_detailed(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        mesh_pass: &InstancedMeshPass,
        material_bg: Option<&wgpu::BindGroup>,
        detail_bg: Option<&wgpu::BindGroup>,
        double_sided: bool,
        instance_range: Range<u32>,
        state: &mut ActiveSurfaceDrawState,
    ) {
        let start = instance_range.start.min(mesh_pass.count());
        let end = instance_range.end.min(mesh_pass.count());
        if start >= end || mesh_pass.index_count() == 0 {
            return;
        }
        let key = (detail_bg.is_some(), double_sided);
        if state.pipeline_key != Some(key) {
            let had_cam = state.pipeline_key.is_some();
            pass.set_pipeline(self.pipeline_for(key.0, key.1));
            if !had_cam {
                pass.set_bind_group(0, &self.camera_bg, &[]);
            }
            state.pipeline_key = Some(key);
            state.detail_ptr = 0;
        }
        let mat = material_bg.unwrap_or(&self.defaults.default_bind_group);
        let mat_ptr = std::ptr::from_ref(mat) as usize;
        if state.material_ptr != mat_ptr {
            pass.set_bind_group(1, mat, &[]);
            state.material_ptr = mat_ptr;
        }
        if let Some(detail) = detail_bg {
            let det_ptr = std::ptr::from_ref(detail) as usize;
            if state.detail_ptr != det_ptr {
                pass.set_bind_group(2, detail, &[]);
                state.detail_ptr = det_ptr;
            }
        }
        let batch_ptr = std::ptr::from_ref(mesh_pass) as usize;
        if state.batch_ptr != batch_ptr {
            pass.set_vertex_buffer(0, mesh_pass.vertex_buffer().slice(..));
            pass.set_vertex_buffer(1, mesh_pass.instance_buffer().slice(..));
            pass.set_index_buffer(
                mesh_pass.index_buffer().slice(..),
                wgpu::IndexFormat::Uint16,
            );
            state.batch_ptr = batch_ptr;
        }
        pass.draw_indexed(0..mesh_pass.index_count(), 0, start..end);
    }

    /// Stamps GPU-culled indirect instances of `mesh_pass` into an active SSR surface prepass.
    #[cfg(feature = "compute")]
    #[expect(
        clippy::too_many_arguments,
        reason = "render pass + mesh batch + material/detail bind groups + cull flag + indirect buffers + tracked state"
    )]
    pub(crate) fn draw_instanced_detailed_indirect(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        mesh_pass: &InstancedMeshPass,
        material_bg: Option<&wgpu::BindGroup>,
        detail_bg: Option<&wgpu::BindGroup>,
        double_sided: bool,
        early_instances: &wgpu::Buffer,
        late_instances: Option<&wgpu::Buffer>,
        indirect_args: &wgpu::Buffer,
        early_offset: wgpu::BufferAddress,
        late_offset: wgpu::BufferAddress,
        state: &mut ActiveSurfaceDrawState,
    ) {
        if mesh_pass.count() == 0 || mesh_pass.index_count() == 0 {
            return;
        }
        let key = (detail_bg.is_some(), double_sided);
        if state.pipeline_key != Some(key) {
            let had_cam = state.pipeline_key.is_some();
            pass.set_pipeline(self.pipeline_for(key.0, key.1));
            if !had_cam {
                pass.set_bind_group(0, &self.camera_bg, &[]);
            }
            state.pipeline_key = Some(key);
            state.detail_ptr = 0;
        }
        let mat = material_bg.unwrap_or(&self.defaults.default_bind_group);
        let mat_ptr = std::ptr::from_ref(mat) as usize;
        if state.material_ptr != mat_ptr {
            pass.set_bind_group(1, mat, &[]);
            state.material_ptr = mat_ptr;
        }
        if let Some(detail) = detail_bg {
            let det_ptr = std::ptr::from_ref(detail) as usize;
            if state.detail_ptr != det_ptr {
                pass.set_bind_group(2, detail, &[]);
                state.detail_ptr = det_ptr;
            }
        }
        pass.set_vertex_buffer(0, mesh_pass.vertex_buffer().slice(..));
        pass.set_index_buffer(
            mesh_pass.index_buffer().slice(..),
            wgpu::IndexFormat::Uint16,
        );
        pass.set_vertex_buffer(1, early_instances.slice(..));
        pass.draw_indexed_indirect(indirect_args, early_offset);
        if let Some(late_buf) = late_instances {
            pass.set_vertex_buffer(1, late_buf.slice(..));
            pass.draw_indexed_indirect(indirect_args, late_offset);
        }
        // Indirect draw replaced slot-1 vertex buffer; force next direct draw to rebind it.
        state.batch_ptr = 0;
    }

    /// Stamps whole-draw GPU-culled indirect instances (`mesh_pass.instance_buffer()[instance_range]`)
    /// into an active SSR surface prepass.
    #[cfg(feature = "compute")]
    #[expect(
        clippy::too_many_arguments,
        reason = "render pass + mesh batch + material/detail bind groups + cull flag + slice + indirect offsets + tracked state"
    )]
    pub(crate) fn draw_instanced_detailed_indirect_slice(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        mesh_pass: &InstancedMeshPass,
        material_bg: Option<&wgpu::BindGroup>,
        detail_bg: Option<&wgpu::BindGroup>,
        double_sided: bool,
        instance_range: Range<u32>,
        indirect_args: &wgpu::Buffer,
        early_offset: wgpu::BufferAddress,
        late_offset: Option<wgpu::BufferAddress>,
        state: &mut ActiveSurfaceDrawState,
    ) {
        let start = instance_range.start.min(mesh_pass.count());
        let end = instance_range.end.min(mesh_pass.count());
        if start >= end || mesh_pass.index_count() == 0 {
            return;
        }
        let key = (detail_bg.is_some(), double_sided);
        if state.pipeline_key != Some(key) {
            let had_cam = state.pipeline_key.is_some();
            pass.set_pipeline(self.pipeline_for(key.0, key.1));
            if !had_cam {
                pass.set_bind_group(0, &self.camera_bg, &[]);
            }
            state.pipeline_key = Some(key);
            state.detail_ptr = 0;
        }
        let mat = material_bg.unwrap_or(&self.defaults.default_bind_group);
        let mat_ptr = std::ptr::from_ref(mat) as usize;
        if state.material_ptr != mat_ptr {
            pass.set_bind_group(1, mat, &[]);
            state.material_ptr = mat_ptr;
        }
        if let Some(detail) = detail_bg {
            let det_ptr = std::ptr::from_ref(detail) as usize;
            if state.detail_ptr != det_ptr {
                pass.set_bind_group(2, detail, &[]);
                state.detail_ptr = det_ptr;
            }
        }
        let stride = std::mem::size_of::<InstanceData>() as u64;
        pass.set_vertex_buffer(0, mesh_pass.vertex_buffer().slice(..));
        pass.set_index_buffer(
            mesh_pass.index_buffer().slice(..),
            wgpu::IndexFormat::Uint16,
        );
        pass.set_vertex_buffer(
            1,
            mesh_pass
                .instance_buffer()
                .slice(u64::from(start) * stride..u64::from(end) * stride),
        );
        pass.draw_indexed_indirect(indirect_args, early_offset);
        if let Some(late_off) = late_offset {
            pass.draw_indexed_indirect(indirect_args, late_off);
        }
        state.batch_ptr = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn surface_camera_uniforms_are_16_byte_aligned() {
        assert_eq!(std::mem::size_of::<SurfaceCameraUniforms>(), 160);
        assert_eq!(std::mem::size_of::<SurfaceCameraUniforms>() % 16, 0);
    }

    #[test]
    fn base_and_detail_surface_shaders_contain_no_unresolved_markers() {
        let base = build_ssr_surface_wgsl(false);
        let detail = build_ssr_surface_wgsl(true);
        assert!(!base.contains("/*"));
        assert!(!detail.contains("/*"));
        assert!(!base.contains("surface_detail"));
        assert!(detail.contains("surface_detail"));
        assert!(detail.contains("apply_material_wetness"));
        assert!(base.contains("apply_material_wetness"));
    }
}
