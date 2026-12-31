//! Configuration builder ([`RelicConfig`]) for [`super::RelicCompositor`].

use std::fmt;

use relic::prelude::{
    GPU_TIMING_FEATURES, OutlineConfig, PostProcessConfig, TargetFormats, TextureBudget,
    ViewportPool, wgpu,
};
use relic::render::{
    BINDLESS_TEXTURE_FEATURES, HDR_COMPACT_FEATURES, MULTI_DRAW_INDIRECT_COUNT_FEATURES,
    SHADER_F16_FEATURES, SUBGROUP_FEATURES,
};

use super::RelicFrame;

pub(super) type TickCallback<S> = Box<dyn FnMut(&mut S, f32)>;
pub(super) type AnimatingPred<S> = Box<dyn Fn(&S) -> bool>;
pub(super) type FrameHook<S> = Box<dyn FnMut(&mut S, &mut RelicFrame<'_>)>;
pub(super) type ReleaseGpuHook = Box<dyn FnMut()>;

/// Optional configuration passed to [`super::RelicAppExt::with_relic_config`] or
/// [`super::RelicCompositor::with_config`].
///
/// Enables HDR [`PostProcessConfig::default`] out of the box and supports application-level tick
/// hooks, custom animation liveness predicates, GPU device-loss release callbacks, and low-level
/// [`RelicFrame`] access for custom compute or retained 3D passes.
pub struct RelicConfig<S: 'static> {
    pub(crate) formats: TargetFormats,
    pub(crate) default_post_processing: Option<PostProcessConfig>,
    pub(crate) texture_budget: TextureBudget,
    pub(crate) render_scale: f32,
    pub(crate) bindless_opaque: bool,
    pub(crate) features: wgpu::Features,
    pub(crate) on_tick: Option<TickCallback<S>>,
    pub(crate) is_animating: Option<AnimatingPred<S>>,
    pub(crate) on_frame: Option<FrameHook<S>>,
    pub(crate) on_prewarm: Option<FrameHook<S>>,
    pub(crate) on_release_gpu: Option<ReleaseGpuHook>,
}

impl<S: 'static> fmt::Debug for RelicConfig<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RelicConfig")
            .field("formats", &self.formats)
            .field("default_post_processing", &self.default_post_processing)
            .field("render_scale", &self.render_scale)
            .field("features", &self.features)
            .finish_non_exhaustive()
    }
}

impl<S: 'static> Default for RelicConfig<S> {
    fn default() -> Self {
        Self::new()
    }
}

impl<S: 'static> RelicConfig<S> {
    /// Creates a default configuration with `4×` MSAA [`TargetFormats::default`], HDR
    /// [`PostProcessConfig::default`] (including gold selection outlines for `.set_outlined(true)`
    /// nodes), and `wgpu::Features::empty()`.
    pub fn new() -> Self {
        let mut post = PostProcessConfig::default();
        post.outline = OutlineConfig::gold(2.5);
        Self {
            formats: TargetFormats::default(),
            default_post_processing: Some(post),
            texture_budget: TextureBudget::unlimited(),
            render_scale: 1.0,
            bindless_opaque: false,
            features: wgpu::Features::empty(),
            on_tick: None,
            is_animating: None,
            on_frame: None,
            on_prewarm: None,
            on_release_gpu: None,
        }
    }

    /// Creates a fast-cold-start web preset with `1×` MSAA ([`TargetFormats::single_sample`]),
    /// HDR Bloom + `FXAA` (with `SSAO` and selection outlines disabled by default to avoid
    /// compiling their WGSL pipelines on Frame 1), and `wgpu::Features::empty()`.
    pub fn web() -> Self {
        let mut post = PostProcessConfig::default();
        post.ssao.enabled = false;
        post.fxaa = true;
        post.outline = OutlineConfig::default();
        Self {
            formats: TargetFormats::single_sample(),
            default_post_processing: Some(post),
            texture_budget: TextureBudget::unlimited(),
            render_scale: 1.0,
            bindless_opaque: false,
            features: wgpu::Features::empty(),
            on_tick: None,
            is_animating: None,
            on_frame: None,
            on_prewarm: None,
            on_release_gpu: None,
        }
    }

    /// Overrides the default HDR [`PostProcessConfig`] inherited by all 3D viewport slots (`None`
    /// disables HDR post-processing by default).
    #[must_use]
    pub fn post_processing(mut self, config: Option<PostProcessConfig>) -> Self {
        self.default_post_processing = config;
        self
    }

    /// Overrides the offscreen MSAA / color / depth [`TargetFormats`] for newly created slots.
    #[must_use]
    pub fn formats(mut self, formats: TargetFormats) -> Self {
        self.formats = formats;
        self
    }

    /// Sets the 2D [`TextureBudget`] applied to all 3D viewport slots created by the compositor.
    #[must_use]
    pub fn texture_budget(mut self, budget: TextureBudget) -> Self {
        self.texture_budget = budget;
        self
    }

    /// Sets the initial [`ViewportPool::render_scale`] (`0.25..=1.0`, default `1.0`) applied to
    /// all 3D viewport slots created by the compositor.
    #[must_use]
    pub fn render_scale(mut self, scale: f32) -> Self {
        self.render_scale = if scale.is_finite() {
            scale.clamp(ViewportPool::MIN_RENDER_SCALE, 1.0)
        } else {
            1.0
        };
        self
    }

    /// Opts into (`true`) or out of (`false`) compact 32-bit `Rg11b10Ufloat` HDR rendering
    /// ([`HDR_COMPACT_FEATURES`]), halving HDR color/bloom/post-FX memory bandwidth on adapters
    /// that support `RG11B10UFLOAT_RENDERABLE` while falling back cleanly to `Rgba16Float`
    /// otherwise.
    ///
    /// Updates both the requested [`wgpu::Features`] mask (preserving any other features already
    /// configured) and [`PostProcessConfig::hdr_compact`] on the default post-processing config
    /// when enabled.
    #[must_use]
    pub fn with_hdr_compact(mut self, enabled: bool) -> Self {
        if enabled {
            self.features |= HDR_COMPACT_FEATURES;
        } else {
            self.features.remove(HDR_COMPACT_FEATURES);
        }
        if let Some(post) = &mut self.default_post_processing {
            post.hdr_compact = enabled;
        }
        self
    }

    /// Opts into (`true`) or out of (`false`) half-precision WGSL `enable f16;` shader execution
    /// ([`SHADER_F16_FEATURES`]), selecting `f16` PBR BRDF and post-processing fast paths on
    /// adapters that support `SHADER_F16` while falling back cleanly to `f32` otherwise.
    #[must_use]
    pub fn with_shader_f16(mut self, enabled: bool) -> Self {
        if enabled {
            self.features |= SHADER_F16_FEATURES;
        } else {
            self.features.remove(SHADER_F16_FEATURES);
        }
        self
    }

    /// Opts into (`true`) or out of (`false`) subgroup collective operations
    /// ([`SUBGROUP_FEATURES`]), scalarizing clustered forward light loops via `subgroupOr` on
    /// adapters that support `SUBGROUP` while falling back cleanly to per-lane masks otherwise.
    #[must_use]
    pub fn with_subgroups(mut self, enabled: bool) -> Self {
        if enabled {
            self.features |= SUBGROUP_FEATURES;
        } else {
            self.features.remove(SUBGROUP_FEATURES);
        }
        self
    }

    /// Opts into (`true`) or out of (`false`, the default) bindless texture-array + single-call
    /// `multi_draw_indexed_indirect(_count)` batching for solid opaque `StandardMaterial` meshes
    /// ([`BINDLESS_TEXTURE_FEATURES`] + [`MULTI_DRAW_INDIRECT_COUNT_FEATURES`]).
    ///
    /// Masked automatically against the host adapter's supported features (`wasm32` / WebGPU
    /// ignores bindless features and executes the portable per-material path unchanged).
    #[must_use]
    pub fn with_bindless_opaque(mut self, enabled: bool) -> Self {
        self.bindless_opaque = enabled;
        #[cfg(not(target_arch = "wasm32"))]
        if enabled {
            self.features |= BINDLESS_TEXTURE_FEATURES | MULTI_DRAW_INDIRECT_COUNT_FEATURES;
        } else {
            self.features
                .remove(BINDLESS_TEXTURE_FEATURES | MULTI_DRAW_INDIRECT_COUNT_FEATURES);
        }
        self
    }

    /// Opts into (`true`) or out of (`false`) per-pass GPU timestamp queries
    /// ([`GPU_TIMING_FEATURES`]), allowing profiler HUDs to enable coarse or detailed
    /// [`relic::prelude::GpuTimings`] at runtime on adapters that support `TIMESTAMP_QUERY` while
    /// degrading gracefully on adapters without timestamp support.
    #[must_use]
    pub fn with_gpu_timings(mut self, enabled: bool) -> Self {
        if enabled {
            self.features |= GPU_TIMING_FEATURES;
        } else {
            self.features.remove(GPU_TIMING_FEATURES);
        }
        self
    }

    /// Requests optional `wgpu::Features` when supported by the host adapter (`empty()` by default).
    ///
    /// Rune owns the device and enables the subset of `features` its adapter offers, so asking
    /// can never fail and Relic keeps working without them.
    ///
    /// # Compressed textures
    ///
    /// Pass [`TEXTURE_COMPRESSION_FEATURES`](relic::render::TEXTURE_COMPRESSION_FEATURES) to keep
    /// block-compressed textures (BC and ASTC, for example decoded from KTX2) compressed in GPU
    /// memory; without the features every texture is uploaded as RGBA8:
    ///
    /// ```no_run
    /// use relic_rune::prelude::*;
    ///
    /// # #[derive(Default)]
    /// # struct AppState;
    /// let config = RelicConfig::<AppState>::new().features(TEXTURE_COMPRESSION_FEATURES);
    /// ```
    ///
    /// `rune-gpu` enables the subset of BC, ASTC, and ETC2 formats supported directly by the host
    /// GPU (including BC and ASTC on Apple Silicon Metal), falling back transparently to decoded
    /// RGBA8 uploads for any format the adapter does not offer.
    #[must_use]
    pub fn features(mut self, features: wgpu::Features) -> Self {
        self.features = features;
        self
    }

    /// Registers a per-frame simulation callback `(state, dt_seconds)` invoked before 3D slots are
    /// synchronized and encoded.
    #[must_use]
    pub fn on_tick(mut self, hook: impl FnMut(&mut S, f32) + 'static) -> Self {
        self.on_tick = Some(Box::new(hook));
        self
    }

    /// Registers a custom liveness predicate OR'd with automatic `cx.time()` and damped `.orbit`
    /// camera motion detection.
    #[must_use]
    pub fn is_animating(mut self, predicate: impl Fn(&S) -> bool + 'static) -> Self {
        self.is_animating = Some(Box::new(predicate));
        self
    }

    /// Registers a per-frame GPU rendering hook `(state, frame)` for advanced retained [`relic::prelude::Scene`]s
    /// or custom GPU compute passes (such as `GpuParticleSystem` and `GpuSpringCloth`).
    #[must_use]
    pub fn on_frame(mut self, hook: impl FnMut(&mut S, &mut RelicFrame<'_>) + 'static) -> Self {
        self.on_frame = Some(Box::new(hook));
        self
    }

    /// Registers an opt-in per-frame pre-warm hook `(state, frame)` invoked after mounted 3D slots
    /// are encoded so applications can stream-warm upcoming [`relic::prelude::Scene`]s via
    /// [`RelicFrame::warm_scene`] or [`RelicFrame::warm_retained_scene`] across frames without
    /// single-frame WebGPU hitches.
    #[must_use]
    pub fn on_prewarm(mut self, hook: impl FnMut(&mut S, &mut RelicFrame<'_>) + 'static) -> Self {
        self.on_prewarm = Some(Box::new(hook));
        self
    }

    /// Registers a cleanup callback invoked whenever [`rune::compose::Compositor::release_gpu`] runs
    /// or Rune recreates its `wgpu::Device` (`DeviceKey` change).
    #[must_use]
    pub fn on_release_gpu(mut self, hook: impl FnMut() + 'static) -> Self {
        self.on_release_gpu = Some(Box::new(hook));
        self
    }
}
