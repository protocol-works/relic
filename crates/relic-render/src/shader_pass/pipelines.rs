//! Custom-shader modules and pipelines that any thread may compile, once.

use std::num::NonZeroU32;
use std::sync::{Arc, OnceLock};

use super::{
    DirectShaderMode, SHADER_PRELUDE_WGSL, SHADER_PROBE_LIGHT_WGSL, hook_fs_main,
    transform_custom_wgsl,
};
use crate::color_hook::ColorHookBinding;
use crate::context::{TargetFormats, color_target};
use crate::irradiance_volume::probe_light_wgsl;
use crate::mesh::{GpuVertex, MeshPipelineKey, VERTEX_ATTRS};

/// How far a pipeline that was asked for ahead of its first draw is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PipelineState {
    /// Nobody compiles it.
    Missing,
    /// A compile thread has it.
    Compiling,
    /// It can be drawn with.
    Ready,
}

/// A shader module and what it is made from.
#[derive(Debug)]
pub(super) struct LazyModule {
    pub(super) device: wgpu::Device,
    pub(super) wgsl: Arc<str>,
    pub(super) is_fragment_only: bool,
    pub(super) is_multiview: bool,
    pub(super) direct_mode: DirectShaderMode,
    pub(super) hook: Option<ColorHookBinding>,
    pub(super) made: OnceLock<wgpu::ShaderModule>,
}

impl LazyModule {
    fn get(&self) -> &wgpu::ShaderModule {
        self.made.get_or_init(|| self.compile())
    }

    fn compile(&self) -> wgpu::ShaderModule {
        let wgsl = &self.wgsl;
        let base_wgsl = if self.is_fragment_only {
            #[cfg(feature = "audio-reactive")]
            let prelude = format!(
                "{SHADER_PRELUDE_WGSL}\n{}\n{}\n{SHADER_PROBE_LIGHT_WGSL}\n{wgsl}",
                crate::audio_spectrum::SHADER_AUDIO_WGSL,
                probe_light_wgsl(super::PROBE_GROUP)
            );
            #[cfg(not(feature = "audio-reactive"))]
            let prelude = format!(
                "{SHADER_PRELUDE_WGSL}\n{}\n{SHADER_PROBE_LIGHT_WGSL}\n{wgsl}",
                probe_light_wgsl(super::PROBE_GROUP)
            );
            prelude
        } else {
            wgsl.to_string()
        };
        let (is_multiview, direct_mode) = (self.is_multiview, self.direct_mode);
        let hook = self.hook.as_ref().map(|hook| hook.shader(0));
        crate::shader_module::create(
            &self.device,
            "relic-custom-wgsl-shader",
            &base_wgsl,
            hook,
            Some(&|src| match hook {
                Some(_) => {
                    let hooked = hook_fs_main(src, is_multiview);
                    transform_custom_wgsl(&hooked, is_multiview, direct_mode)
                }
                None => transform_custom_wgsl(src, is_multiview, direct_mode),
            }),
        )
    }
}

/// A render pipeline and what it is made from.
#[derive(Debug)]
pub(super) struct LazyPipeline {
    pub(super) module: Arc<LazyModule>,
    pub(super) layout: wgpu::PipelineLayout,
    pub(super) key: MeshPipelineKey,
    pub(super) formats: TargetFormats,
    pub(super) multiview_mask: Option<NonZeroU32>,
    pub(super) cache: Option<wgpu::PipelineCache>,
    pub(super) made: OnceLock<wgpu::RenderPipeline>,
}

impl LazyPipeline {
    /// The pipeline, compiled here if nobody has; waits for a thread that is at it.
    pub(super) fn get(&self) -> &wgpu::RenderPipeline {
        self.made.get_or_init(|| self.compile())
    }

    pub(super) fn is_ready(&self) -> bool {
        self.made.get().is_some()
    }

    fn compile(&self) -> wgpu::RenderPipeline {
        let shader = self.module.get();
        let key = self.key;
        let cull_mode = (!key.double_sided).then_some(wgpu::Face::Back);
        let buffers = [Some(wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<GpuVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &VERTEX_ATTRS,
        })];
        self.formats.create_pipeline(
            &self.module.device,
            &wgpu::RenderPipelineDescriptor {
                label: Some("relic-custom-wgsl-pipeline"),
                layout: Some(&self.layout),
                vertex: wgpu::VertexState {
                    module: shader,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &buffers,
                },
                fragment: Some(wgpu::FragmentState {
                    module: shader,
                    entry_point: Some("fs_main"),
                    compilation_options: Default::default(),
                    targets: &color_target(self.formats.color, key.blend.to_blend_state()),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode,
                    ..Default::default()
                },
                depth_stencil: self
                    .formats
                    .depth_state(key.depth_write, wgpu::CompareFunction::LessEqual),
                multisample: self.formats.multisample(),
                multiview_mask: self.multiview_mask,
                cache: self.cache.as_ref(),
            },
        )
    }
}
