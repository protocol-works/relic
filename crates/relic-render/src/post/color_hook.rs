//! The composer's half of the colour hook: stages that shade surfaces or skies are woven with the
//! hook of the renderer that draws the scene.

use super::chain::LazyStages;
#[cfg(feature = "volumetric-clouds")]
use super::clouds::CloudStage;
use super::contact::OcclusionStage;
use super::contact_wgsl::OcclusionKey;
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
}

impl HookedScene {
    /// A scene that nobody has seen yet: it may need any stage.
    const UNKNOWN: Self = Self {
        active: false,
        #[cfg(feature = "aerial-perspective")]
        aerial: true,
        #[cfg(feature = "volumetric-clouds")]
        clouds: true,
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
    #[cfg(feature = "postfx-extended")]
    pub(super) fn hook_binding(&self) -> Option<&ColorHookBinding> {
        self.color_hook.as_ref().map(|hook| &hook.binding)
    }

    /// Drops the stages that are woven with the hook.
    fn drop_hooked(&mut self) {
        self.occlusion = None;
        #[cfg(feature = "aerial-perspective")]
        {
            self.aerial = None;
        }
        #[cfg(feature = "volumetric-clouds")]
        {
            self.clouds = None;
        }
        #[cfg(feature = "postfx-extended")]
        {
            self.ssr = None;
        }
        self.dirty = true;
    }

    /// Compiles what the hook changes in the stages that otherwise compile when they first run,
    /// one unit of `budget` for each stage that `cfg` and the scene need. Returns how many were
    /// compiled and how many are left. Without a hook there are none.
    pub(super) fn warm_hooked(
        &mut self,
        device: &wgpu::Device,
        hdr_format: wgpu::TextureFormat,
        msaa: bool,
        cfg: &PostProcessConfig,
        budget: usize,
    ) -> (usize, usize) {
        let Some(FedHook { binding, scene }) = &self.color_hook else {
            return (0, 0);
        };
        let (hook, mut compiled, mut remaining) = (Some(binding), 0, 0);
        let mut unit = |cold: bool, compile: &mut dyn FnMut()| {
            if cold && compiled < budget {
                compile();
                compiled += 1;
            } else if cold {
                remaining += 1;
            }
        };
        if cfg.ssao.bent_normals_active() {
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
    /// nothing yet, such as both halves of a [`crate::StereoComposer`]: call it before
    /// [`Self::warm_pipelines`], which then compiles every stage that the hook changes and that
    /// some scene may need. Does nothing to a scene without [`relic_core::Scene::color_hook`].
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
