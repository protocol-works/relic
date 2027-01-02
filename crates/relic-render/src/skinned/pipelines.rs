//! The lit pipelines of [`super::SkinnedMeshPass`], which any thread may compile.

use std::num::NonZeroU32;
use std::sync::{Arc, OnceLock};

use relic_core::SkinningMode;

use super::{SkinnedFragmentProfile, lightmap, shaders};
use crate::context::{COVERAGE_BLEND, TargetFormats, color_target};
use crate::mesh::{MeshPipelineKey, SharedMeshResources};

const KEYS: usize = 12;
const PROFILES: usize = SkinnedFragmentProfile::COUNT;

/// The lit pipelines for one set of targets and one colour hook, each compiled when it is first
/// asked for.
#[derive(Debug)]
pub(super) struct LitSkinPipelines {
    device: wgpu::Device,
    formats: TargetFormats,
    multiview_mask: Option<NonZeroU32>,
    layout: wgpu::PipelineLayout,
    shared: Arc<SharedMeshResources>,
    /// By skinning mode, see [`mode_index`].
    shaders: [OnceLock<wgpu::ShaderModule>; 2],
    pipelines: [[[OnceLock<wgpu::RenderPipeline>; KEYS]; PROFILES]; 2],
}

const fn mode_index(mode: SkinningMode) -> usize {
    match mode {
        SkinningMode::LinearBlend => 0,
        SkinningMode::DualQuaternion => 1,
    }
}

impl LitSkinPipelines {
    pub(super) fn new(
        device: &wgpu::Device,
        formats: TargetFormats,
        multiview_mask: Option<NonZeroU32>,
        layout: wgpu::PipelineLayout,
        shared: Arc<SharedMeshResources>,
    ) -> Self {
        Self {
            device: device.clone(),
            formats,
            multiview_mask,
            layout,
            shared,
            shaders: std::array::from_fn(|_| OnceLock::new()),
            pipelines: std::array::from_fn(|_| {
                std::array::from_fn(|_| std::array::from_fn(|_| OnceLock::new()))
            }),
        }
    }

    /// The same for other targets. The shaders stay unless the number of views changes.
    pub(super) fn for_targets(
        &self,
        formats: TargetFormats,
        multiview_mask: Option<NonZeroU32>,
    ) -> Self {
        let mut other = Self::new(
            &self.device,
            formats,
            multiview_mask,
            self.layout.clone(),
            self.shared.clone(),
        );
        if self.multiview_mask == multiview_mask {
            other.shaders = self.shaders.clone();
        }
        other
    }

    pub(super) fn compiled_count(&self) -> usize {
        let all = self.pipelines.iter().flatten().flatten();
        all.filter(|pipeline| pipeline.get().is_some()).count()
    }

    /// The number of one pipeline among all of them.
    pub(super) fn slot(
        mode: SkinningMode,
        key: MeshPipelineKey,
        profile: SkinnedFragmentProfile,
    ) -> usize {
        (mode_index(mode) * PROFILES + profile as usize) * KEYS + key.index()
    }

    pub(super) fn has(
        &self,
        mode: SkinningMode,
        key: MeshPipelineKey,
        profile: SkinnedFragmentProfile,
    ) -> bool {
        self.pipelines[mode_index(mode)][profile as usize][key.index()]
            .get()
            .is_some()
    }

    fn shader(&self, mode: SkinningMode) -> &wgpu::ShaderModule {
        self.shaders[mode_index(mode)].get_or_init(|| {
            let shader_f16 = crate::context::supports_shader_f16(&self.device);
            let (label, wgsl) = match mode {
                SkinningMode::LinearBlend => (
                    "relic-skinned-mesh-shader",
                    shaders::build_skinned_wgsl(shader_f16),
                ),
                SkinningMode::DualQuaternion => (
                    "relic-skinned-dqs-mesh-shader",
                    shaders::build_skinned_dqs_wgsl(shader_f16),
                ),
            };
            let patch: Option<crate::shader_module::Patch<'_>> = self
                .multiview_mask
                .map(|_| &shaders::patch_skinned_wgsl_for_multiview as _);
            let hook = self.shared.hook_shader();
            crate::shader_module::create(&self.device, label, &wgsl, hook, patch)
        })
    }

    /// The pipeline, compiled here if nobody has; waits for a thread that is at it.
    pub(super) fn get(
        &self,
        mode: SkinningMode,
        key: MeshPipelineKey,
        profile: SkinnedFragmentProfile,
    ) -> &wgpu::RenderPipeline {
        self.pipelines[mode_index(mode)][profile as usize][key.index()].get_or_init(|| {
            let shader = self.shader(mode);
            let label = match mode {
                SkinningMode::LinearBlend => "relic-skinned-mesh-pipeline",
                SkinningMode::DualQuaternion => "relic-skinned-dqs-mesh-pipeline",
            };
            let buffers = lightmap::lit_vertex_buffers();
            let compare = wgpu::CompareFunction::LessEqual;
            let cull_mode = (!key.double_sided).then_some(wgpu::Face::Back);
            let (blend, multisample) = if profile == SkinnedFragmentProfile::Coverage {
                (Some(COVERAGE_BLEND), self.formats.coverage_multisample())
            } else {
                (key.blend.to_blend_state(), self.formats.multisample())
            };
            self.formats.create_pipeline(
                &self.device,
                &wgpu::RenderPipelineDescriptor {
                    label: Some(label),
                    layout: Some(&self.layout),
                    vertex: wgpu::VertexState {
                        module: shader,
                        entry_point: Some("vs_main"),
                        compilation_options: Default::default(),
                        buffers: &buffers,
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: shader,
                        entry_point: Some(profile.entry_point()),
                        compilation_options: Default::default(),
                        targets: &color_target(self.formats.color, blend),
                    }),
                    primitive: wgpu::PrimitiveState {
                        topology: wgpu::PrimitiveTopology::TriangleList,
                        front_face: wgpu::FrontFace::Ccw,
                        cull_mode,
                        ..Default::default()
                    },
                    depth_stencil: self.formats.depth_state(key.depth_write, compare),
                    multisample,
                    multiview_mask: self.multiview_mask,
                    cache: None,
                },
            )
        })
    }
}
