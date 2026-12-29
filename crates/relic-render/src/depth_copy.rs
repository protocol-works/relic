//! Single-sample opaque scene depth copy shared by `water` and `decals`.

use crate::context::DEPTH_FORMAT;
use crate::target::OffscreenTarget;

#[cfg(feature = "water")]
use crate::water::DEPTH_COPY_WGSL;

#[cfg(not(feature = "water"))]
const DEPTH_COPY_WGSL: &str = r#"
@group(0) @binding(0) var source: /*DEPTH*/;

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
    let uv = vec2<f32>(f32((vi << 1u) & 2u), f32(vi & 2u));
    return vec4<f32>(uv * 2.0 - 1.0, 0.0, 1.0);
}

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @builtin(frag_depth) f32 {
    /*LOAD*/
}
"#;

/// A single-sample copy of the opaque scene's depth, taken between the opaque and the
/// transparent phase so that water and projected decals can read it while the depth attachment
/// is in use.
///
/// The pipeline stays compiled while the copy's texture comes and goes with the surfaces in view
/// (see [`Self::release_texture`]).
#[derive(Debug)]
pub(crate) struct SceneDepthCopy {
    pipeline: wgpu::RenderPipeline,
    bgl: wgpu::BindGroupLayout,
    samples: u32,
    /// The copy and its size, while it is allocated.
    texture: Option<((u32, u32), wgpu::TextureView)>,
    source: Option<(wgpu::TextureView, wgpu::BindGroup)>,
}

impl SceneDepthCopy {
    /// Compiles the copy for depth targets of `samples` samples. Its texture is allocated by
    /// [`Self::ensure_size`].
    pub(crate) fn new(device: &wgpu::Device, samples: u32) -> Self {
        let multisampled = samples > 1;
        let (source_type, load_body) = if multisampled {
            (
                "texture_depth_multisampled_2d",
                "let p = vec2<i32>(pos.xy); let n = textureNumSamples(source); var d = textureLoad(source, p, 0); for (var s = 1u; s < n; s += 1u) { d = min(d, textureLoad(source, p, i32(s))); } return d;",
            )
        } else {
            (
                "texture_depth_2d",
                "return textureLoad(source, vec2<i32>(pos.xy), 0);",
            )
        };
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-water-depth-copy-shader"),
            source: wgpu::ShaderSource::Wgsl(
                DEPTH_COPY_WGSL
                    .replace("/*DEPTH*/", source_type)
                    .replace("/*LOAD*/", load_body)
                    .into(),
            ),
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-water-depth-copy-bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Depth,
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled,
                },
                count: None,
            }],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-water-depth-copy-pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("relic-water-depth-copy-pipeline"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        Self {
            pipeline,
            bgl,
            samples,
            texture: None,
            source: None,
        }
    }

    fn allocate(device: &wgpu::Device, (width, height): (u32, u32)) -> wgpu::TextureView {
        device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("relic-water-scene-depth"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: DEPTH_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
            .create_view(&Default::default())
    }

    /// Whether this copy reads depth targets of `samples` samples.
    pub(crate) fn reads(&self, samples: u32) -> bool {
        self.samples == samples
    }

    /// Allocates the copy at `width × height`, or resizes it.
    pub(crate) fn ensure_size(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        let size = (width.max(1), height.max(1));
        if self.texture.as_ref().is_none_or(|(had, _)| *had != size) {
            self.texture = Some((size, Self::allocate(device, size)));
        }
    }

    /// Frees the copy's texture and keeps the pipeline.
    #[cfg(any(feature = "water", feature = "decals", feature = "dynamic-gi"))]
    pub(crate) fn release_texture(&mut self) {
        self.texture = None;
        self.source = None;
    }

    /// The copied depth, while the copy is allocated.
    pub(crate) fn view(&self) -> Option<&wgpu::TextureView> {
        self.texture.as_ref().map(|(_, view)| view)
    }

    /// Records the copy of `target`'s depth. A target without depth, or of another size or
    /// sample count than the copy, is left alone.
    pub(crate) fn capture(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        target: &OffscreenTarget,
    ) {
        let (Some(depth), Some((size, copy))) = (target.depth_view(), &self.texture) else {
            return;
        };
        if (target.width(), target.height()) != *size || target.samples() != self.samples {
            return;
        }
        if !self.source.as_ref().is_some_and(|(view, _)| view == depth) {
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("relic-water-depth-copy-bg"),
                layout: &self.bgl,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(depth),
                }],
            });
            self.source = Some((depth.clone(), bind_group));
        }
        let Some((_, bind_group)) = &self.source else {
            return;
        };
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("relic-water-depth-copy"),
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: copy,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, bind_group, &[]);
        pass.draw(0..3, 0..1);
    }

    /// Records a WebGPU-portable fullscreen depth copy from `src_view` into `dst_view` without
    /// requiring `COPY_SRC` / `COPY_DST` usage flags on `Depth32Float` attachments.
    #[cfg(feature = "meshlets")]
    pub(crate) fn copy_view_into(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        src_view: &wgpu::TextureView,
        dst_view: &wgpu::TextureView,
    ) {
        if !self
            .source
            .as_ref()
            .is_some_and(|(view, _)| view == src_view)
        {
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("relic-depth-copy-into-bg"),
                layout: &self.bgl,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(src_view),
                }],
            });
            self.source = Some((src_view.clone(), bind_group));
        }
        let Some((_, bind_group)) = &self.source else {
            return;
        };
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("relic-depth-copy-into"),
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: dst_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, bind_group, &[]);
        pass.draw(0..3, 0..1);
    }
}
