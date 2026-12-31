//! McGuire & Bavoil (2013) Weighted Blended Order-Independent Transparency (WBOIT) MRT targets,
//! WGSL shader patching, lazy pipeline caches, and fullscreen premultiplied-alpha resolve pass.
//!
//! Uses only [`wgpu::Features::empty()`]:
//! - `@location(0)` accumulation target ([`WBOIT_ACCUM_FORMAT`] = `Rgba16Float`), cleared to
//!   `TRANSPARENT` with additive `(One, One)` blending, storing `(rgb · α · w(z, α), α · w(z, α))`.
//! - `@location(1)` revealage target ([`WBOIT_REVEAL_FORMAT`] = `R8Unorm`), cleared to `WHITE`
//!   (`1.0`) with multiplicative `(Zero, OneMinusSrc)` blending, storing `∏(1 - α)`.
//! - Depth attachment shared from the scene [`crate::OffscreenTarget`] with
//!   `CompareFunction::LessEqual` and `depth_write_enabled: false`.
//! - Fullscreen resolve pass (`WBOIT_RESOLVE_WGSL`) compositing `(accum.rgb / accum.a) * (1 - reveal)`
//!   over the opaque scene color buffer via `PREMULTIPLIED_ALPHA_BLENDING`.

mod patch;

use std::sync::{Arc, OnceLock};

pub use patch::cross_backend_wgsl_sources;
pub(crate) use patch::{WBOIT_RESOLVE_WGSL, patch_wgsl_for_wboit};

use crate::color_hook::ColorHookBinding;
use crate::context::{TargetFormats, color_target};
use crate::mesh::{
    COATED_SURFACE_INSTANCE_ATTRS, GpuVertex, INSTANCE_ATTRS, InstanceData,
    LEAN_TEXTURED_INSTANCE_ATTRS, LEAN_TRANSLUCENT_INSTANCE_ATTRS,
    LEAN_TRANSMISSIVE_INSTANCE_ATTRS, LEAN_UNTEXTURED_INSTANCE_ATTRS, LIGHTMAP_UV_ATTRS,
    LIGHTMAP_UV_STRIDE, MeshPipelineKey, MeshShadingProfile, SharedMeshResources, VERTEX_ATTRS,
};

/// Color format of the WBOIT weighted premultiplied-radiance accumulation MRT attachment.
pub const WBOIT_ACCUM_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// Color format of the WBOIT multiplicative transmittance (`revealage = ∏(1 - α)`) MRT attachment.
pub const WBOIT_REVEAL_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R8Unorm;

/// Color target descriptors for the 2-attachment WBOIT accumulation pass.
pub(crate) fn wboit_color_targets() -> [Option<wgpu::ColorTargetState>; 2] {
    [
        Some(wgpu::ColorTargetState {
            format: WBOIT_ACCUM_FORMAT,
            blend: Some(wgpu::BlendState {
                color: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::One,
                    dst_factor: wgpu::BlendFactor::One,
                    operation: wgpu::BlendOperation::Add,
                },
                alpha: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::One,
                    dst_factor: wgpu::BlendFactor::One,
                    operation: wgpu::BlendOperation::Add,
                },
            }),
            write_mask: wgpu::ColorWrites::ALL,
        }),
        Some(wgpu::ColorTargetState {
            format: WBOIT_REVEAL_FORMAT,
            blend: Some(wgpu::BlendState {
                color: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::Zero,
                    dst_factor: wgpu::BlendFactor::OneMinusSrc,
                    operation: wgpu::BlendOperation::Add,
                },
                alpha: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::Zero,
                    dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                    operation: wgpu::BlendOperation::Add,
                },
            }),
            write_mask: wgpu::ColorWrites::ALL,
        }),
    ]
}

/// Reusable offscreen MRT attachments (`Rgba16Float` accumulation + `R8Unorm` revealage) for
/// Weighted Blended Order-Independent Transparency.
#[derive(Debug)]
pub struct WboitTargets {
    width: u32,
    height: u32,
    samples: u32,
    accum_msaa: Option<wgpu::TextureView>,
    accum_view: wgpu::TextureView,
    reveal_msaa: Option<wgpu::TextureView>,
    reveal_view: wgpu::TextureView,
    resolve_bind_group: wgpu::BindGroup,
}

impl WboitTargets {
    pub(crate) fn new(
        device: &wgpu::Device,
        resolve_bgl: &wgpu::BindGroupLayout,
        width: u32,
        height: u32,
        samples: u32,
    ) -> Self {
        let width = width.max(1);
        let height = height.max(1);
        let samples = samples.max(1);
        let size = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        let make = |label: &str, sample_count: u32, format, usage| {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size,
                    mip_level_count: 1,
                    sample_count,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage,
                    view_formats: &[],
                })
                .create_view(&Default::default())
        };
        let accum_msaa = (samples > 1).then(|| {
            make(
                "relic-wboit-accum-msaa",
                samples,
                WBOIT_ACCUM_FORMAT,
                wgpu::TextureUsages::RENDER_ATTACHMENT,
            )
        });
        let accum_view = make(
            "relic-wboit-accum",
            1,
            WBOIT_ACCUM_FORMAT,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        );
        let reveal_msaa = (samples > 1).then(|| {
            make(
                "relic-wboit-reveal-msaa",
                samples,
                WBOIT_REVEAL_FORMAT,
                wgpu::TextureUsages::RENDER_ATTACHMENT,
            )
        });
        let reveal_view = make(
            "relic-wboit-reveal",
            1,
            WBOIT_REVEAL_FORMAT,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        );
        let resolve_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-wboit-resolve-bg"),
            layout: resolve_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&accum_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&reveal_view),
                },
            ],
        });
        Self {
            width,
            height,
            samples,
            accum_msaa,
            accum_view,
            reveal_msaa,
            reveal_view,
            resolve_bind_group,
        }
    }

    /// Width in pixels.
    #[inline]
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Height in pixels.
    #[inline]
    pub fn height(&self) -> u32 {
        self.height
    }

    /// MSAA sample count (`>= 1`).
    #[inline]
    pub fn samples(&self) -> u32 {
        self.samples
    }

    pub(crate) fn ensure_matching(
        &mut self,
        device: &wgpu::Device,
        resolve_bgl: &wgpu::BindGroupLayout,
        width: u32,
        height: u32,
        samples: u32,
    ) {
        let (w, h, s) = (width.max(1), height.max(1), samples.max(1));
        if self.width != w || self.height != h || self.samples != s {
            *self = Self::new(device, resolve_bgl, w, h, s);
        }
    }

    pub(crate) fn accum_attachment(&self) -> wgpu::RenderPassColorAttachment<'_> {
        let (view, resolve_target, store) = match &self.accum_msaa {
            Some(msaa) => (msaa, Some(&self.accum_view), wgpu::StoreOp::Discard),
            None => (&self.accum_view, None, wgpu::StoreOp::Store),
        };
        wgpu::RenderPassColorAttachment {
            view,
            depth_slice: None,
            resolve_target,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                store,
            },
        }
    }

    pub(crate) fn reveal_attachment(&self) -> wgpu::RenderPassColorAttachment<'_> {
        let (view, resolve_target, store) = match &self.reveal_msaa {
            Some(msaa) => (msaa, Some(&self.reveal_view), wgpu::StoreOp::Discard),
            None => (&self.reveal_view, None, wgpu::StoreOp::Store),
        };
        wgpu::RenderPassColorAttachment {
            view,
            depth_slice: None,
            resolve_target,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color::WHITE),
                store,
            },
        }
    }
}

const fn mesh_shader_slot(profile: MeshShadingProfile, detail: bool) -> usize {
    match profile {
        MeshShadingProfile::FullPhysical => detail as usize,
        MeshShadingProfile::CoatedSurface => 2 + (detail as usize),
        MeshShadingProfile::LeanTextured => 4,
        MeshShadingProfile::LeanTranslucent => 5,
        MeshShadingProfile::LeanTransmissive => 6,
        MeshShadingProfile::LeanUntextured => 7,
        MeshShadingProfile::Unlit => 8,
        MeshShadingProfile::MarschnerHair => 9 + (detail as usize),
        MeshShadingProfile::CorneaEye => 11 + (detail as usize),
    }
}

const MESH_WBOIT_SHADER_SLOTS: usize = 13;
const MESH_WBOIT_PIPELINE_SLOTS: usize = MESH_WBOIT_SHADER_SLOTS * 2;

/// Lazy WBOIT MRT pipelines and fullscreen composite state owned by [`crate::Renderer`].
#[derive(Debug)]
pub(crate) struct WboitState {
    resources: Arc<SharedMeshResources>,
    formats: TargetFormats,
    mesh_shaders: [OnceLock<wgpu::ShaderModule>; MESH_WBOIT_SHADER_SLOTS],
    mesh_pipelines: [OnceLock<wgpu::RenderPipeline>; MESH_WBOIT_PIPELINE_SLOTS],
    resolve_bgl: wgpu::BindGroupLayout,
    resolve_with_depth: wgpu::RenderPipeline,
    resolve_no_depth: wgpu::RenderPipeline,
    pub(crate) targets: Option<WboitTargets>,
    pub(crate) last_used_frame: u64,
}

impl WboitState {
    pub(crate) fn new(
        device: &wgpu::Device,
        resources: Arc<SharedMeshResources>,
        formats: TargetFormats,
    ) -> Self {
        let resolve_shader = crate::shader_module::create(
            device,
            "relic-wboit-resolve-shader",
            WBOIT_RESOLVE_WGSL,
            None,
            None,
        );
        let tex_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let resolve_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-wboit-resolve-bgl"),
            entries: &[tex_entry(0), tex_entry(1)],
        });
        let resolve_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-wboit-resolve-pl"),
            bind_group_layouts: &[Some(&resolve_bgl)],
            immediate_size: 0,
        });
        let make_resolve = |label: &str, depth_stencil: Option<wgpu::DepthStencilState>| {
            formats.create_pipeline(
                device,
                &wgpu::RenderPipelineDescriptor {
                    label: Some(label),
                    layout: Some(&resolve_pl),
                    vertex: wgpu::VertexState {
                        module: &resolve_shader,
                        entry_point: Some("vs_resolve"),
                        compilation_options: Default::default(),
                        buffers: &[],
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &resolve_shader,
                        entry_point: Some("fs_resolve"),
                        compilation_options: Default::default(),
                        targets: &color_target(
                            formats.color,
                            Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                        ),
                    }),
                    primitive: wgpu::PrimitiveState::default(),
                    depth_stencil,
                    multisample: formats.multisample(),
                    multiview_mask: None,
                    cache: None,
                },
            )
        };
        let resolve_with_depth = make_resolve(
            "relic-wboit-resolve-pipeline",
            formats.depth_state(false, wgpu::CompareFunction::Always),
        );
        let resolve_no_depth = make_resolve("relic-wboit-resolve-no-depth-pipeline", None);
        Self {
            resources,
            formats,
            mesh_shaders: std::array::from_fn(|_| OnceLock::new()),
            mesh_pipelines: std::array::from_fn(|_| OnceLock::new()),
            resolve_bgl,
            resolve_with_depth,
            resolve_no_depth,
            targets: None,
            last_used_frame: 0,
        }
    }

    pub(crate) fn ensure_matching(
        &mut self,
        device: &wgpu::Device,
        resources: &Arc<SharedMeshResources>,
        formats: TargetFormats,
    ) {
        if !Arc::ptr_eq(&self.resources, resources) || self.formats != formats {
            let prev_targets = self.targets.take();
            let last_used = self.last_used_frame;
            *self = Self::new(device, Arc::clone(resources), formats);
            self.targets = prev_targets;
            self.last_used_frame = last_used;
        }
    }

    pub(crate) fn ensure_targets(
        &mut self,
        device: &wgpu::Device,
        width: u32,
        height: u32,
        samples: u32,
        frame: u64,
    ) -> &WboitTargets {
        self.last_used_frame = frame;
        let bgl = &self.resolve_bgl;
        let targets = self
            .targets
            .get_or_insert_with(|| WboitTargets::new(device, bgl, width, height, samples));
        targets.ensure_matching(device, bgl, width, height, samples);
        targets
    }

    fn mesh_shader(&self, profile: MeshShadingProfile, detail: bool) -> &wgpu::ShaderModule {
        let slot = mesh_shader_slot(profile, detail);
        self.mesh_shaders[slot].get_or_init(|| {
            let caps = self.resources.shader_caps();
            let src = patch::build_raw_mesh_wgsl(profile, detail, caps);
            crate::shader_module::create(
                &self.resources.device,
                "relic-mesh-wboit-shader",
                &src,
                self.resources.hook_shader(),
                Some(&patch_wgsl_for_wboit),
            )
        })
    }

    pub(crate) fn mesh_pipeline(
        &self,
        key: MeshPipelineKey,
        profile: MeshShadingProfile,
    ) -> &wgpu::RenderPipeline {
        let detail = key.surface_detail
            && matches!(
                profile,
                MeshShadingProfile::FullPhysical
                    | MeshShadingProfile::MarschnerHair
                    | MeshShadingProfile::CorneaEye
                    | MeshShadingProfile::CoatedSurface
            );
        let p_slot = mesh_shader_slot(profile, detail) * 2 + usize::from(key.double_sided);
        self.mesh_pipelines[p_slot].get_or_init(|| {
            let module = self.mesh_shader(profile, detail);
            let untextured_buffers = [
                Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<GpuVertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &VERTEX_ATTRS,
                }),
                Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<InstanceData>() as u64,
                    step_mode: wgpu::VertexStepMode::Instance,
                    attributes: &LEAN_UNTEXTURED_INSTANCE_ATTRS,
                }),
            ];
            let lean_textured_buffers = [
                Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<GpuVertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &VERTEX_ATTRS,
                }),
                Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<InstanceData>() as u64,
                    step_mode: wgpu::VertexStepMode::Instance,
                    attributes: &LEAN_TEXTURED_INSTANCE_ATTRS,
                }),
                Some(wgpu::VertexBufferLayout {
                    array_stride: LIGHTMAP_UV_STRIDE,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &LIGHTMAP_UV_ATTRS,
                }),
            ];
            let lean_translucent_buffers = [
                Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<GpuVertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &VERTEX_ATTRS,
                }),
                Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<InstanceData>() as u64,
                    step_mode: wgpu::VertexStepMode::Instance,
                    attributes: &LEAN_TRANSLUCENT_INSTANCE_ATTRS,
                }),
                Some(wgpu::VertexBufferLayout {
                    array_stride: LIGHTMAP_UV_STRIDE,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &LIGHTMAP_UV_ATTRS,
                }),
            ];
            let lean_transmissive_buffers = [
                Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<GpuVertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &VERTEX_ATTRS,
                }),
                Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<InstanceData>() as u64,
                    step_mode: wgpu::VertexStepMode::Instance,
                    attributes: &LEAN_TRANSMISSIVE_INSTANCE_ATTRS,
                }),
                Some(wgpu::VertexBufferLayout {
                    array_stride: LIGHTMAP_UV_STRIDE,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &LIGHTMAP_UV_ATTRS,
                }),
            ];
            let coated_buffers = [
                Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<GpuVertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &VERTEX_ATTRS,
                }),
                Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<InstanceData>() as u64,
                    step_mode: wgpu::VertexStepMode::Instance,
                    attributes: &COATED_SURFACE_INSTANCE_ATTRS,
                }),
                Some(wgpu::VertexBufferLayout {
                    array_stride: LIGHTMAP_UV_STRIDE,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &LIGHTMAP_UV_ATTRS,
                }),
            ];
            let full_buffers = [
                Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<GpuVertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &VERTEX_ATTRS,
                }),
                Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<InstanceData>() as u64,
                    step_mode: wgpu::VertexStepMode::Instance,
                    attributes: &INSTANCE_ATTRS,
                }),
                Some(wgpu::VertexBufferLayout {
                    array_stride: LIGHTMAP_UV_STRIDE,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &LIGHTMAP_UV_ATTRS,
                }),
            ];
            let (layout, buffers): (
                &wgpu::PipelineLayout,
                &[Option<wgpu::VertexBufferLayout<'_>>],
            ) = match profile {
                MeshShadingProfile::LeanUntextured => (
                    self.resources.lean_untextured_pipeline_layout(),
                    &untextured_buffers,
                ),
                MeshShadingProfile::Unlit => (
                    self.resources.standard_pipeline_layout(),
                    &untextured_buffers,
                ),
                MeshShadingProfile::LeanTextured => (
                    self.resources.standard_pipeline_layout(),
                    &lean_textured_buffers,
                ),
                MeshShadingProfile::LeanTranslucent => (
                    self.resources.standard_pipeline_layout(),
                    &lean_translucent_buffers,
                ),
                MeshShadingProfile::LeanTransmissive => (
                    self.resources.standard_pipeline_layout(),
                    &lean_transmissive_buffers,
                ),
                MeshShadingProfile::CoatedSurface => (
                    self.resources.pipeline_layout_for_detail(detail),
                    &coated_buffers,
                ),
                MeshShadingProfile::FullPhysical
                | MeshShadingProfile::MarschnerHair
                | MeshShadingProfile::CorneaEye => (
                    self.resources.pipeline_layout_for_detail(detail),
                    &full_buffers,
                ),
            };
            let cull_mode = if key.double_sided {
                None
            } else {
                Some(wgpu::Face::Back)
            };
            let targets = wboit_color_targets();
            self.formats.create_pipeline(
                &self.resources.device,
                &wgpu::RenderPipelineDescriptor {
                    label: Some("relic-mesh-wboit-pipeline"),
                    layout: Some(layout),
                    vertex: wgpu::VertexState {
                        module,
                        entry_point: Some("vs_main"),
                        compilation_options: Default::default(),
                        buffers,
                    },
                    fragment: Some(wgpu::FragmentState {
                        module,
                        entry_point: Some("fs_main"),
                        compilation_options: Default::default(),
                        targets: &targets,
                    }),
                    primitive: wgpu::PrimitiveState {
                        topology: wgpu::PrimitiveTopology::TriangleList,
                        front_face: wgpu::FrontFace::Ccw,
                        cull_mode,
                        ..Default::default()
                    },
                    depth_stencil: self
                        .formats
                        .depth_state(false, wgpu::CompareFunction::LessEqual),
                    multisample: self.formats.multisample(),
                    multiview_mask: None,
                    cache: None,
                },
            )
        })
    }

    pub(crate) fn draw_resolve(&self, pass: &mut wgpu::RenderPass<'_>, has_depth: bool) {
        let Some(targets) = &self.targets else {
            return;
        };
        let pipe = if has_depth {
            &self.resolve_with_depth
        } else {
            &self.resolve_no_depth
        };
        pass.set_pipeline(pipe);
        pass.set_bind_group(0, &targets.resolve_bind_group, &[]);
        pass.draw(0..3, 0..1);
    }

    #[cfg(test)]
    pub(crate) fn compile_every_shader(&self) {
        for profile in [
            MeshShadingProfile::FullPhysical,
            MeshShadingProfile::MarschnerHair,
            MeshShadingProfile::CorneaEye,
            MeshShadingProfile::CoatedSurface,
            MeshShadingProfile::LeanTextured,
            MeshShadingProfile::LeanTranslucent,
            MeshShadingProfile::LeanTransmissive,
            MeshShadingProfile::LeanUntextured,
            MeshShadingProfile::Unlit,
        ] {
            let _ = self.mesh_pipeline(MeshPipelineKey::ALPHA, profile);
        }
        let detail_key = MeshPipelineKey::ALPHA.with_surface_detail(true);
        let _ = self.mesh_pipeline(detail_key, MeshShadingProfile::FullPhysical);
        let _ = self.mesh_pipeline(detail_key, MeshShadingProfile::CoatedSurface);
    }
}

/// Helper building a sprite WBOIT pipeline from [`crate::SpritePass`]'s shader and layout.
pub(crate) fn create_sprite_wboit_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    raw_wgsl: &str,
    buffers: &[Option<wgpu::VertexBufferLayout<'_>>],
    formats: TargetFormats,
    hook: Option<&ColorHookBinding>,
) -> wgpu::RenderPipeline {
    let shader = crate::shader_module::create(
        device,
        "relic-sprite-wboit-shader",
        raw_wgsl,
        hook.map(|h| h.shader(0)),
        Some(&patch_wgsl_for_wboit),
    );
    let targets = wboit_color_targets();
    formats.create_pipeline(
        device,
        &wgpu::RenderPipelineDescriptor {
            label: Some("relic-sprite-wboit-pipeline"),
            layout: Some(layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers,
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &targets,
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: formats.depth_state(false, wgpu::CompareFunction::LessEqual),
            multisample: formats.multisample(),
            multiview_mask: None,
            cache: None,
        },
    )
}
