//! The composer's half of the colour hook: stages that shade surfaces or skies are woven with the
//! hook of the renderer that draws the scene.

use super::EffectComposer;
use super::chain::LazyStages;
use super::stage::StageHook;
use crate::color_hook::ColorHookBinding;

/// The hook that the renderer handed over.
#[derive(Clone, Debug)]
pub(super) struct FedHook {
    binding: ColorHookBinding,
    /// Whether the scene has values.
    active: bool,
}

impl FedHook {
    pub(super) fn stage(&self) -> StageHook<'_> {
        StageHook {
            binding: &self.binding,
            active: self.active,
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
    /// nothing yet: call it before [`Self::warm_pipelines`]. Does nothing to a scene without
    /// [`relic_core::Scene::color_hook`].
    pub fn set_color_hook(&mut self, hook: Option<&ColorHookBinding>) {
        self.feed_color_hook(hook, false);
    }

    /// [`Self::set_color_hook`] for the scene that is drawn next: `active` says whether it has
    /// values.
    pub(crate) fn feed_color_hook(&mut self, hook: Option<&ColorHookBinding>, active: bool) {
        let fed = &mut self.lazy.color_hook;
        if let (Some(fed), Some(hook)) = (fed.as_mut(), hook)
            && fed.binding.is(hook)
        {
            fed.active = active;
            return;
        }
        if fed.is_none() && hook.is_none() {
            return;
        }
        let same_source = ColorHookBinding::same_source(fed.as_ref().map(|f| &f.binding), hook);
        *fed = hook.map(|hook| FedHook {
            binding: hook.clone(),
            active,
        });
        self.lazy.drop_hooked();
        if !same_source {
            self.reset_taa_history();
        }
    }
}
