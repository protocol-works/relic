//! Order-independent / hybrid transparency (OIT) MRT accumulation and resolve for [`super::SplatPass`].
//!
//! Uses only [`wgpu::Features::empty()`]:
//! - Accumulation target (`Rgba16Float`): additive blend (`One + One`) storing `(rgb·α·w, α·w)`.
//! - Revealage target (`R16Float`): multiplicative blend (`0 + (1 - α)·dst`) storing `∏(1 - α)`.
//! - Fullscreen resolve pass: divides `accum.rgb / accum.a` and composites with premultiplied
//!   alpha `coverage = 1 - reveal` over the scene color buffer.

use super::wgsl::SPLAT_OIT_RESOLVE_WGSL;
use super::{SplatMesh, SplatPass};
use crate::context::{TargetFormats, color_target};
use crate::target::OffscreenTarget;

/// Accumulation buffer format (`Rgba16Float`, universally renderable under `Features::empty()`).
pub(super) const OIT_ACCUM_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// Revealage buffer format (`R16Float`, universally renderable under `Features::empty()`).
pub(super) const OIT_REVEAL_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R16Float;

/// Reusable offscreen MRT attachments for order-independent [`super::SplatPass`] rendering.
///
/// Create once via [`super::SplatPass::create_oit_targets`] and resize on viewport changes via
/// [`Self::ensure_size`] so zero GPU allocations occur during steady-state rendering.
#[derive(Debug)]
pub struct SplatOitTargets {
    width: u32,
    height: u32,
    samples: u32,
    accum_msaa: Option<wgpu::TextureView>,
    accum_view: wgpu::TextureView,
    reveal_msaa: Option<wgpu::TextureView>,
    reveal_view: wgpu::TextureView,
    resolve_bind_group: wgpu::BindGroup,
}

impl SplatOitTargets {
    pub(super) fn new(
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
                "relic-splat-oit-accum-msaa",
                samples,
                OIT_ACCUM_FORMAT,
                wgpu::TextureUsages::RENDER_ATTACHMENT,
            )
        });
        let accum_view = make(
            "relic-splat-oit-accum",
            1,
            OIT_ACCUM_FORMAT,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        );
        let reveal_msaa = (samples > 1).then(|| {
            make(
                "relic-splat-oit-reveal-msaa",
                samples,
                OIT_REVEAL_FORMAT,
                wgpu::TextureUsages::RENDER_ATTACHMENT,
            )
        });
        let reveal_view = make(
            "relic-splat-oit-reveal",
            1,
            OIT_REVEAL_FORMAT,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        );
        let resolve_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-splat-oit-resolve-bg"),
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
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Height in pixels.
    pub fn height(&self) -> u32 {
        self.height
    }

    /// MSAA sample count matching the owning [`super::SplatPass`].
    pub fn samples(&self) -> u32 {
        self.samples
    }

    /// Reallocates internal MRT textures in place only if `(width, height)` changed.
    /// Returns `true` when reallocated.
    pub fn ensure_size(
        &mut self,
        device: &wgpu::Device,
        pass: &super::SplatPass,
        width: u32,
        height: u32,
    ) -> bool {
        let w = width.max(1);
        let h = height.max(1);
        if self.width == w && self.height == h {
            return false;
        }
        *self = Self::new(device, &pass.oit.resolve_bgl, w, h, self.samples);
        true
    }

    pub(super) fn accum_attachment(&self) -> wgpu::RenderPassColorAttachment<'_> {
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

    pub(super) fn reveal_attachment(&self) -> wgpu::RenderPassColorAttachment<'_> {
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

    pub(super) fn resolve_bind_group(&self) -> &wgpu::BindGroup {
        &self.resolve_bind_group
    }
}

/// The accumulation pipelines with and without a depth attachment, from the splat pass's own
/// shader and layout.
fn create_accum_pipelines(
    device: &wgpu::Device,
    splat_shader: &wgpu::ShaderModule,
    splat_layout: &wgpu::PipelineLayout,
    formats: TargetFormats,
) -> [wgpu::RenderPipeline; 2] {
    let accum_targets = [
        Some(wgpu::ColorTargetState {
            format: OIT_ACCUM_FORMAT,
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
            format: OIT_REVEAL_FORMAT,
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
    ];

    let make_accum = |label: &str, depth_stencil: Option<wgpu::DepthStencilState>| {
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(label),
            layout: Some(splat_layout),
            vertex: wgpu::VertexState {
                module: splat_shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[
                    Some(wgpu::VertexBufferLayout {
                        array_stride: 8,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &wgpu::vertex_attr_array![0 => Float32x2],
                    }),
                    Some(wgpu::VertexBufferLayout {
                        array_stride: 4,
                        step_mode: wgpu::VertexStepMode::Instance,
                        attributes: &wgpu::vertex_attr_array![1 => Uint32],
                    }),
                ],
            },
            fragment: Some(wgpu::FragmentState {
                module: splat_shader,
                entry_point: Some("fs_oit"),
                compilation_options: Default::default(),
                targets: &accum_targets,
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleStrip,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil,
            multisample: formats.multisample(),
            multiview_mask: None,
            cache: None,
        })
    };

    let with_depth = make_accum(
        "relic-splat-oit-accum-pipeline",
        formats.depth_state(false, wgpu::CompareFunction::LessEqual),
    );
    let no_depth = make_accum("relic-splat-oit-accum-no-depth-pipeline", None);
    [with_depth, no_depth]
}

/// Pipelines and bind group layout for OIT accumulation and fullscreen resolve.
#[derive(Debug)]
pub(super) struct OitPipelines {
    pub(super) accum_with_depth: wgpu::RenderPipeline,
    pub(super) accum_no_depth: wgpu::RenderPipeline,
    pub(super) resolve_with_depth: wgpu::RenderPipeline,
    pub(super) resolve_no_depth: wgpu::RenderPipeline,
    pub(super) resolve_bgl: wgpu::BindGroupLayout,
    pub(super) samples: u32,
}

impl OitPipelines {
    pub(super) fn new(
        device: &wgpu::Device,
        splat_shader: &wgpu::ShaderModule,
        splat_layout: &wgpu::PipelineLayout,
        formats: TargetFormats,
    ) -> Self {
        let [accum_with_depth, accum_no_depth] =
            create_accum_pipelines(device, splat_shader, splat_layout, formats);

        let resolve_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-splat-oit-resolve-shader"),
            source: wgpu::ShaderSource::Wgsl(SPLAT_OIT_RESOLVE_WGSL.into()),
        });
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
            label: Some("relic-splat-oit-resolve-bgl"),
            entries: &[tex_entry(0), tex_entry(1)],
        });
        let resolve_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-splat-oit-resolve-pl"),
            bind_group_layouts: &[Some(&resolve_bgl)],
            immediate_size: 0,
        });

        let make_resolve = |label: &str, depth_stencil: Option<wgpu::DepthStencilState>| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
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
            })
        };

        let resolve_with_depth = make_resolve(
            "relic-splat-oit-resolve-pipeline",
            formats.depth_state(false, wgpu::CompareFunction::Always),
        );
        let resolve_no_depth = make_resolve("relic-splat-oit-resolve-no-depth-pipeline", None);

        Self {
            accum_with_depth,
            accum_no_depth,
            resolve_with_depth,
            resolve_no_depth,
            resolve_bgl,
            samples: formats.samples.max(1),
        }
    }

    /// Follows the splat pass to another shader and layout. The targets of the caller stay valid.
    pub(super) fn set_splat_shader(
        &mut self,
        device: &wgpu::Device,
        splat_shader: &wgpu::ShaderModule,
        splat_layout: &wgpu::PipelineLayout,
        formats: TargetFormats,
    ) {
        [self.accum_with_depth, self.accum_no_depth] =
            create_accum_pipelines(device, splat_shader, splat_layout, formats);
    }
}

impl SplatPass {
    /// Allocates reusable MRT accumulation + revealage targets for order-independent rendering
    /// at `(width, height)` matching this pass's MSAA sample count.
    pub fn create_oit_targets(
        &self,
        device: &wgpu::Device,
        width: u32,
        height: u32,
    ) -> SplatOitTargets {
        SplatOitTargets::new(
            device,
            &self.oit.resolve_bgl,
            width,
            height,
            self.oit.samples,
        )
    }

    /// Encodes the OIT MRT accumulation + revealage pass for `meshes` into `oit`.
    ///
    /// Pass `depth_view` from the scene target (with matching sample count) so splats depth-test
    /// against opaque geometry without writing depth, or `None` when no depth buffer is attached.
    /// Follow with [`Self::draw_oit_resolve`] (or [`Self::draw_oit_resolve_no_depth`]) in the
    /// destination color pass.
    pub fn encode_oit_accum(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        oit: &SplatOitTargets,
        depth_view: Option<&wgpu::TextureView>,
        meshes: &[&SplatMesh],
    ) {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("relic-splat-oit-accum"),
            color_attachments: &[Some(oit.accum_attachment()), Some(oit.reveal_attachment())],
            depth_stencil_attachment: depth_view.map(|view| {
                wgpu::RenderPassDepthStencilAttachment {
                    view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        let pipeline = if depth_view.is_some() {
            &self.oit.accum_with_depth
        } else {
            &self.oit.accum_no_depth
        };
        pass.set_pipeline(pipeline);
        self.bind_hook(&mut pass);
        pass.set_vertex_buffer(0, self.quad_buf.slice(..));
        for mesh in meshes {
            if mesh.count == 0 || !mesh.prepared {
                continue;
            }
            pass.set_bind_group(0, &mesh.bind_group, &[]);
            pass.set_vertex_buffer(1, mesh.order_buf.slice(..));
            pass.draw(0..4, 0..mesh.count);
        }
    }

    /// Composites accumulated OIT splats from `oit` onto the active render pass (which must have a
    /// depth attachment matching this pass's [`TargetFormats`]).
    pub fn draw_oit_resolve(&self, pass: &mut wgpu::RenderPass<'_>, oit: &SplatOitTargets) {
        pass.set_pipeline(&self.oit.resolve_with_depth);
        pass.set_bind_group(0, oit.resolve_bind_group(), &[]);
        pass.draw(0..3, 0..1);
    }

    /// Like [`Self::draw_oit_resolve`], for a color-only render pass without a depth attachment.
    pub fn draw_oit_resolve_no_depth(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        oit: &SplatOitTargets,
    ) {
        pass.set_pipeline(&self.oit.resolve_no_depth);
        pass.set_bind_group(0, oit.resolve_bind_group(), &[]);
        pass.draw(0..3, 0..1);
    }

    /// Convenience helper: runs [`Self::encode_oit_accum`] against `target`'s depth buffer and
    /// resolves the result onto `target` via [`OffscreenTarget::begin_load`].
    ///
    /// When `target` uses MSAA (`samples > 1`), make sure the preceding pass preserved the MSAA
    /// color buffer via [`OffscreenTarget::begin_with_msaa_store`]`(..., true)`.
    pub fn encode_oit_to_target(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        target: &OffscreenTarget,
        oit: &SplatOitTargets,
        meshes: &[&SplatMesh],
    ) {
        self.encode_oit_accum(encoder, oit, target.depth_view(), meshes);
        let mut frame = target.begin_load(encoder);
        if target.has_depth() {
            self.draw_oit_resolve(&mut frame, oit);
        } else {
            self.draw_oit_resolve_no_depth(&mut frame, oit);
        }
    }
}
