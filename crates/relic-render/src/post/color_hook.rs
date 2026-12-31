//! The composer's half of the colour hook: stages that shade surfaces or skies are woven with the
//! hook of the renderer that draws the scene.

use super::chain::LazyStages;
#[cfg(feature = "volumetric-clouds")]
use super::clouds::CloudStage;
use super::contact::OcclusionStage;
use super::contact_wgsl::OcclusionKey;
#[cfg(feature = "volumetric-fog")]
use super::froxel_fog::FroxelFogPass;
use super::stage::StageHook;
use super::{EffectComposer, PostProcessConfig};
#[cfg(feature = "aerial-perspective")]
use crate::atmosphere_lut::AerialPerspectiveStage;
use crate::color_hook::ColorHookBinding;

/// What the composer has to know about the scene that is drawn with a hook.
#[derive(Clone, Copy, Debug)]
pub(crate) struct HookedScene {
    /// Whether it has values.
    pub(crate) active: bool,
    /// Whether its air veils what is far away.
    #[cfg(feature = "aerial-perspective")]
    pub(crate) aerial: bool,
    #[cfg(feature = "volumetric-clouds")]
    pub(crate) clouds: bool,
    #[cfg(feature = "volumetric-fog")]
    pub(crate) volumetric_fog: bool,
}

impl HookedScene {
    /// A scene that nobody has seen yet: it may need any stage.
    const UNKNOWN: Self = Self {
        active: false,
        #[cfg(feature = "aerial-perspective")]
        aerial: true,
        #[cfg(feature = "volumetric-clouds")]
        clouds: true,
        #[cfg(feature = "volumetric-fog")]
        volumetric_fog: true,
    };
}

/// The hook that the renderer handed over.
#[derive(Clone, Debug)]
pub(super) struct FedHook {
    binding: ColorHookBinding,
    scene: HookedScene,
}

impl FedHook {
    pub(super) fn stage(&self) -> StageHook<'_> {
        StageHook {
            binding: &self.binding,
            active: self.scene.active,
        }
    }
}

impl LazyStages {
    pub(super) fn hook_binding_any(&self) -> Option<&ColorHookBinding> {
        self.color_hook.as_ref().map(|hook| &hook.binding)
    }

    #[cfg(feature = "postfx-extended")]
    pub(super) fn hook_binding(&self) -> Option<&ColorHookBinding> {
        self.hook_binding_any()
    }

    /// Drops the stages that are woven with the hook.
    fn drop_hooked(&mut self) {
        self.occlusion = None;
        self.sdf_reflections = None;
        #[cfg(feature = "aerial-perspective")]
        {
            self.aerial = None;
        }
        #[cfg(feature = "volumetric-clouds")]
        {
            self.clouds = None;
        }
        #[cfg(feature = "volumetric-fog")]
        {
            self.froxel_fog = None;
        }
        #[cfg(feature = "postfx-extended")]
        {
            self.ssr = None;
        }
        self.dirty = true;
    }

    /// Compiles the stages that otherwise compile when they first run and that a project hook
    /// changes or switches on, one unit of `budget` for each that `cfg` and the scene need. Returns
    /// how many were compiled and how many are left. Without a hook or a pass there are none.
    pub(super) fn warm_for_hooks(
        &mut self,
        device: &wgpu::Device,
        hdr_format: wgpu::TextureFormat,
        msaa: bool,
        cfg: &PostProcessConfig,
        budget: usize,
    ) -> (usize, usize) {
        let hook = self.color_hook.as_ref().map(|fed| &fed.binding);
        let (mut compiled, mut remaining) = (0, 0);
        let mut unit = |cold: bool, compile: &mut dyn FnMut()| {
            if cold && compiled < budget {
                compile();
                compiled += 1;
            } else if cold {
                remaining += 1;
            }
        };
        // While a pass of the project runs, this stage applies ambient occlusion ahead of it.
        let occludes_first = !self.passes.is_empty() && cfg.ssao.active();
        if occludes_first || (hook.is_some() && cfg.ssao.bent_normals_active()) {
            let keys = OcclusionKey::of_frame(cfg.contact_shadows.active(), true, &cfg.ssao);
            let stage = &mut self.occlusion;
            let cold = stage
                .as_ref()
                .is_none_or(|stage| !stage.is_warm(hdr_format, msaa, &keys, hook));
            unit(cold, &mut || {
                stage
                    .get_or_insert_with(|| Box::new(OcclusionStage::new(device)))
                    .ensure_pipelines(device, hdr_format, msaa, &keys, hook);
            });
        }
        let Some(FedHook { scene, .. }) = &self.color_hook else {
            return (compiled, remaining);
        };
        #[cfg(feature = "aerial-perspective")]
        if scene.aerial {
            let stage = &mut self.aerial;
            let cold = stage
                .as_ref()
                .is_none_or(|stage| !stage.is_warm(hdr_format, msaa));
            unit(cold, &mut || {
                stage
                    .get_or_insert_with(|| Box::new(AerialPerspectiveStage::new(device)))
                    .ensure_pipeline(device, hdr_format, msaa, hook);
            });
        }
        #[cfg(feature = "volumetric-clouds")]
        if scene.clouds {
            let stage = &mut self.clouds;
            let cold = stage
                .as_ref()
                .is_none_or(|stage| !stage.is_warm(hdr_format, msaa));
            unit(cold, &mut || {
                stage
                    .get_or_insert_with(|| Box::new(CloudStage::new(device)))
                    .ensure_pipelines(device, hdr_format, msaa, hook);
            });
        }
        #[cfg(feature = "volumetric-fog")]
        if scene.volumetric_fog {
            let stage = &mut self.froxel_fog;
            let cold = stage
                .as_ref()
                .is_none_or(|stage| !stage.is_warm(device, hdr_format, msaa));
            unit(cold, &mut || {
                stage
                    .get_or_insert_with(|| Box::new(FroxelFogPass::new(device)))
                    .ensure_pipelines(device, hdr_format, msaa, hook);
            });
        }
        let _ = scene;
        (compiled, remaining)
    }
}

impl EffectComposer {
    #[cfg(all(test, feature = "xr", feature = "postfx-extended"))]
    pub(crate) fn color_hook(&self) -> Option<&crate::ColorHook> {
        self.lazy.hook_binding().map(ColorHookBinding::hook)
    }

    /// Sets the colour hook of the renderer that draws this composer's scenes
    /// ([`crate::Renderer::color_hook_binding`]).
    ///
    /// The renderer does this every frame. It is needed only to warm a composer that has drawn
    /// nothing yet, such as both halves of a `StereoComposer`: call it before
    /// [`Self::warm_pipelines`], which then compiles every stage that the hook changes and that
    /// some scene may need. Does nothing to a scene without [`relic_core::Scene::color_hook`].
    ///
    /// Give every renderer with a hook a composer of its own: each time a composer changes hands,
    /// it compiles the stages with the hook again, even when both renderers have the same code.
    pub fn set_color_hook(&mut self, hook: Option<&ColorHookBinding>) {
        self.feed_color_hook(hook, HookedScene::UNKNOWN);
    }

    /// [`Self::set_color_hook`] for the scene that is drawn or warmed next.
    pub(crate) fn feed_color_hook(&mut self, hook: Option<&ColorHookBinding>, scene: HookedScene) {
        let fed = &mut self.lazy.color_hook;
        if let (Some(fed), Some(hook)) = (fed.as_mut(), hook)
            && fed.binding.is(hook)
        {
            fed.scene = scene;
            return;
        }
        if fed.is_none() && hook.is_none() {
            return;
        }
        let same_source = ColorHookBinding::same_source(fed.as_ref().map(|f| &f.binding), hook);
        *fed = hook.map(|hook| FedHook {
            binding: hook.clone(),
            scene,
        });
        self.lazy.drop_hooked();
        if !same_source {
            self.reset_taa_history();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::post::{RenderPassFrame, RenderPassHook, RenderPassSetup, RenderPassStage};

    struct Off;

    impl RenderPassHook for Off {
        fn label(&self) -> &'static str {
            "off"
        }
        fn build(&mut self, _: &wgpu::Device, _: &RenderPassSetup<'_>) {}
        fn encode(&mut self, _: &mut RenderPassFrame<'_>) {}
        fn active(&self) -> bool {
            false
        }
    }

    #[test]
    fn a_pass_warms_the_occlusion_that_runs_ahead_of_it() {
        let Ok(gpu) = crate::GpuContext::headless() else {
            return;
        };
        let cfg = PostProcessConfig::new();
        assert!(cfg.ssao.active() && !cfg.ssao.bent_normals_active());
        let formats = crate::TargetFormats::default();
        let warmed = |pass: bool| {
            let mut composer = EffectComposer::with_config(&gpu.device, 4, 4, formats.samples, cfg);
            if pass {
                composer.add_render_pass(RenderPassStage::BeforeBloom, Off);
            }
            let (color, depth) = (formats.color, formats.depth);
            composer.warm_pipelines(&gpu.device, color, depth, formats.samples, &cfg, usize::MAX);
            let keys = OcclusionKey::of_frame(false, true, &cfg.ssao);
            let (hdr, msaa) = (composer.hdr_format(), formats.samples > 1);
            let stage = composer.lazy.occlusion.as_ref();
            stage.is_some_and(|stage| stage.is_warm(hdr, msaa, &keys, None))
        };
        assert!(warmed(true));
        assert!(!warmed(false), "nothing more without a pass");
    }
}
