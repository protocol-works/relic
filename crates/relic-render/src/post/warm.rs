//! Incremental GPU pipeline pre-warming for [`EffectComposer`].
//!
//! Compiles active post-processing shader modules and render/compute pipelines under a per-frame
//! [`max_pipelines`](EffectComposer::warm_pipelines) cap so enabling VBGI, SSAO, TAA, Bloom,
//! Froxel Fog, SSR, Contact Shadows, Light Shafts, Bokeh, SMAA, FXAA, or Selection Outlines does
//! not hitch mid-frame.
//!
//! On native backends (`Metal`, `Vulkan`, `DX12`), multiple missing pipeline groups within the
//! current budget are compiled concurrently via [`crate::parallel_compile::run_parallel`]; on
//! `wasm32`, compilation runs sequentially on the calling thread.

#[cfg(feature = "postfx-extended")]
use super::bokeh::BokehStage;
#[cfg(feature = "postfx-cinematic")]
use super::cinematic::CinematicStage;
use super::composite::CompositePipelines;
use super::contact::OcclusionStage;
#[cfg(feature = "compute")]
use super::froxel::{FroxelStage, supports_froxel_compute};
use super::fused_wgsl::FusedCompositePipelines;
use super::outline::OutlineOverlayPipelines;
use super::outline_mask::OutlineMaskPipeline;
#[cfg(feature = "compute")]
use super::radiance_cascades::{RadianceCascadesStage, supports_radiance_cascades_compute};
use super::sdf_reflections::SdfReflectionsStage;
use super::shaders::CompositeKey;
#[cfg(feature = "postfx-extended")]
use super::shafts::ShaftStage;
#[cfg(feature = "postfx-extended")]
use super::smaa::SmaaStage;
use super::ssao::SsaoPipelines;
use super::ssao_bent::SsaoBentPipelines;
#[cfg(feature = "postfx-extended")]
use super::ssr::SsrStage;
use super::taa_stage::TaaStage;
use super::tsr_stage::TsrStage;
use super::upscale::SpatialUpscaleStage;
use super::vbgi::VbgiPipelines;
use super::{
    EffectComposer, FXAA_INTERMEDIATE_FORMAT, PostProcessConfig, bloom,
    create_fullscreen_pipeline_cached, sanitize_samples,
};
use crate::parallel_compile::run_parallel;

enum CoreWarmTask {
    Composite {
        format: wgpu::TextureFormat,
        key: CompositeKey,
    },
    FusedComposite {
        format: wgpu::TextureFormat,
        key: CompositeKey,
    },
    Fxaa {
        format: wgpu::TextureFormat,
    },
    Ssao {
        multisampled: bool,
    },
    SsaoBent {
        multisampled: bool,
    },
    Vbgi {
        multisampled: bool,
    },
    BloomWidePrefilter {
        hdr_format: wgpu::TextureFormat,
    },
    OutlineMask,
    OutlineOverlayNew {
        multisampled: bool,
        color_format: wgpu::TextureFormat,
    },
    OutlineOverlayFormat {
        color_format: wgpu::TextureFormat,
    },
}

enum LazyWarmTask {
    Occlusion,
    #[cfg(feature = "compute")]
    RadianceCascades {
        existing: Option<Box<RadianceCascadesStage>>,
        multisampled: bool,
        hdr_format: wgpu::TextureFormat,
    },
    #[cfg(feature = "postfx-extended")]
    Ssr {
        existing: Option<Box<SsrStage>>,
        multisampled: bool,
        hdr_format: wgpu::TextureFormat,
    },
    SdfReflections {
        existing: Option<Box<SdfReflectionsStage>>,
        multisampled: bool,
        hdr_format: wgpu::TextureFormat,
    },
    #[cfg(feature = "postfx-extended")]
    Shafts {
        existing: Option<Box<ShaftStage>>,
        multisampled: bool,
        hdr_format: wgpu::TextureFormat,
    },
    #[cfg(feature = "compute")]
    Froxel,
    #[cfg(feature = "postfx-extended")]
    Bokeh {
        existing: Option<Box<BokehStage>>,
        multisampled: bool,
        hdr_format: wgpu::TextureFormat,
    },
    Taa,
    Tsr,
    SpatialUpscale {
        color_format: wgpu::TextureFormat,
    },
    #[cfg(feature = "postfx-extended")]
    Smaa,
    #[cfg(feature = "postfx-cinematic")]
    Cinematic {
        existing: Option<Box<CinematicStage>>,
        color_format: wgpu::TextureFormat,
        multisampled: bool,
    },
}

enum PostWarmTask {
    Core(CoreWarmTask),
    Lazy(LazyWarmTask),
}

enum CoreWarmResult {
    Composite {
        format: wgpu::TextureFormat,
        key: CompositeKey,
        shader: Option<wgpu::ShaderModule>,
        pipeline: wgpu::RenderPipeline,
    },
    FusedComposite {
        format: wgpu::TextureFormat,
        key: CompositeKey,
        shader: Option<wgpu::ShaderModule>,
        pipeline: wgpu::RenderPipeline,
    },
    Fxaa {
        format: wgpu::TextureFormat,
        pipeline: wgpu::RenderPipeline,
    },
    Ssao(SsaoPipelines),
    SsaoBent(SsaoBentPipelines),
    Vbgi(VbgiPipelines),
    BloomWidePrefilter(wgpu::RenderPipeline),
    OutlineMask(OutlineMaskPipeline),
    OutlineOverlayNew(OutlineOverlayPipelines),
    OutlineOverlayFormat {
        color_format: wgpu::TextureFormat,
        pipeline: wgpu::RenderPipeline,
    },
}

enum LazyWarmResult {
    Occlusion(Box<OcclusionStage>),
    #[cfg(feature = "compute")]
    RadianceCascades(Box<RadianceCascadesStage>),
    #[cfg(feature = "postfx-extended")]
    Ssr(Box<SsrStage>),
    SdfReflections(Box<SdfReflectionsStage>),
    #[cfg(feature = "postfx-extended")]
    Shafts(Box<ShaftStage>),
    #[cfg(feature = "compute")]
    Froxel(Box<FroxelStage>),
    #[cfg(feature = "postfx-extended")]
    Bokeh(Box<BokehStage>),
    Taa(Box<TaaStage>),
    Tsr(Box<TsrStage>),
    SpatialUpscale(Box<SpatialUpscaleStage>),
    #[cfg(feature = "postfx-extended")]
    Smaa(Box<SmaaStage>),
    #[cfg(feature = "postfx-cinematic")]
    Cinematic(Box<CinematicStage>),
}

enum PostWarmResult {
    Core(CoreWarmResult),
    Lazy(LazyWarmResult),
}

struct WarmPlan {
    max_pipelines: usize,
    compiled: usize,
    remaining: usize,
    tasks: Vec<PostWarmTask>,
}

impl WarmPlan {
    fn new(max_pipelines: usize) -> Self {
        Self {
            max_pipelines,
            compiled: 0,
            remaining: 0,
            tasks: Vec::new(),
        }
    }

    #[inline]
    fn budget(&self) -> usize {
        self.max_pipelines.saturating_sub(self.compiled)
    }

    #[inline]
    fn has_budget(&self) -> bool {
        self.compiled < self.max_pipelines
    }

    fn record_external(&mut self, built: usize, left: usize) {
        self.compiled += built;
        self.remaining += left;
    }

    fn push_if(&mut self, needed: bool, make: impl FnOnce() -> PostWarmTask) {
        if !needed {
            return;
        }
        if self.has_budget() {
            self.tasks.push(make());
            self.compiled += 1;
        } else {
            self.remaining += 1;
        }
    }

    fn push_group_if(&mut self, needed: bool, fill: impl FnOnce(&mut Vec<PostWarmTask>)) {
        if !needed {
            return;
        }
        if self.has_budget() {
            fill(&mut self.tasks);
            self.compiled += 1;
        } else {
            self.remaining += 1;
        }
    }
}

struct WarmCompileCx<'a> {
    device: &'a wgpu::Device,
    pipeline_cache: Option<&'a wgpu::PipelineCache>,
    multisampled: bool,
    composite_ref: Option<&'a CompositePipelines>,
    fused_composite_ref: Option<&'a FusedCompositePipelines>,
    outline_ref: Option<&'a OutlineOverlayPipelines>,
    fxaa_pl: &'a wgpu::PipelineLayout,
    fxaa_shader: &'a wgpu::ShaderModule,
    bloom_bgl: &'a wgpu::BindGroupLayout,
    color_hook: Option<&'a crate::color_hook::ColorHookBinding>,
}

impl WarmCompileCx<'_> {
    fn compile(&self, task: PostWarmTask) -> PostWarmResult {
        match task {
            PostWarmTask::Core(core) => PostWarmResult::Core(self.compile_core(core)),
            PostWarmTask::Lazy(lazy) => PostWarmResult::Lazy(self.compile_lazy(lazy)),
        }
    }

    fn compile_core(&self, task: CoreWarmTask) -> CoreWarmResult {
        let device = self.device;
        let cache = self.pipeline_cache;
        match task {
            CoreWarmTask::Composite { format, key } => {
                let (shader, pipeline) = if let Some(comp) = self.composite_ref {
                    comp.build_pipeline(device, format, key)
                } else {
                    let comp = CompositePipelines::new_with_cache(device, self.multisampled, cache);
                    comp.build_pipeline(device, format, key)
                };
                CoreWarmResult::Composite {
                    format,
                    key,
                    shader,
                    pipeline,
                }
            }
            CoreWarmTask::FusedComposite { format, key } => {
                let (shader, pipeline) = if let Some(comp) = self.fused_composite_ref {
                    comp.build_pipeline(device, format, key)
                } else {
                    let comp =
                        FusedCompositePipelines::new_with_cache(device, self.multisampled, cache);
                    comp.build_pipeline(device, format, key)
                };
                CoreWarmResult::FusedComposite {
                    format,
                    key,
                    shader,
                    pipeline,
                }
            }
            CoreWarmTask::Fxaa { format } => {
                let pipeline = create_fullscreen_pipeline_cached(
                    device,
                    "relic-fxaa-pipeline",
                    self.fxaa_pl,
                    self.fxaa_shader,
                    "fs_fxaa",
                    format,
                    None,
                    cache,
                );
                CoreWarmResult::Fxaa { format, pipeline }
            }
            CoreWarmTask::Ssao { multisampled } => {
                CoreWarmResult::Ssao(SsaoPipelines::new(device, multisampled, cache))
            }
            CoreWarmTask::SsaoBent { multisampled } => {
                CoreWarmResult::SsaoBent(SsaoBentPipelines::new(device, multisampled, cache))
            }
            CoreWarmTask::Vbgi { multisampled } => {
                CoreWarmResult::Vbgi(VbgiPipelines::new(device, multisampled, cache))
            }
            CoreWarmTask::BloomWidePrefilter { hdr_format } => CoreWarmResult::BloomWidePrefilter(
                bloom::wide_prefilter_pipeline(device, self.bloom_bgl, hdr_format, cache),
            ),
            CoreWarmTask::OutlineMask => {
                CoreWarmResult::OutlineMask(OutlineMaskPipeline::with_cache(device, cache))
            }
            CoreWarmTask::OutlineOverlayNew {
                multisampled,
                color_format,
            } => {
                let mut overlay =
                    OutlineOverlayPipelines::new_with_cache(device, multisampled, cache);
                overlay.ensure_format(device, color_format);
                CoreWarmResult::OutlineOverlayNew(overlay)
            }
            CoreWarmTask::OutlineOverlayFormat { color_format } => {
                if let Some(overlay) = self.outline_ref {
                    CoreWarmResult::OutlineOverlayFormat {
                        color_format,
                        pipeline: overlay.build_format_pipeline(device, color_format),
                    }
                } else {
                    let mut overlay =
                        OutlineOverlayPipelines::new_with_cache(device, self.multisampled, cache);
                    overlay.ensure_format(device, color_format);
                    CoreWarmResult::OutlineOverlayNew(overlay)
                }
            }
        }
    }

    fn compile_lazy(&self, task: LazyWarmTask) -> LazyWarmResult {
        let device = self.device;
        match task {
            LazyWarmTask::Occlusion => {
                LazyWarmResult::Occlusion(Box::new(OcclusionStage::new(device)))
            }
            #[cfg(feature = "compute")]
            LazyWarmTask::RadianceCascades {
                existing,
                multisampled,
                hdr_format,
            } => {
                let mut stage =
                    existing.unwrap_or_else(|| Box::new(RadianceCascadesStage::new(device)));
                stage.ensure_pipelines(device, multisampled, hdr_format);
                LazyWarmResult::RadianceCascades(stage)
            }
            #[cfg(feature = "postfx-extended")]
            LazyWarmTask::Ssr {
                existing,
                multisampled,
                hdr_format,
            } => {
                let mut stage =
                    existing.unwrap_or_else(|| Box::new(SsrStage::new(device, self.color_hook)));
                stage.warm_pipelines(device, multisampled, hdr_format);
                LazyWarmResult::Ssr(stage)
            }
            LazyWarmTask::SdfReflections {
                existing,
                multisampled,
                hdr_format,
            } => {
                let mut stage = existing
                    .unwrap_or_else(|| Box::new(SdfReflectionsStage::new(device, self.color_hook)));
                stage.warm_pipelines(device, multisampled, hdr_format, self.color_hook);
                LazyWarmResult::SdfReflections(stage)
            }
            #[cfg(feature = "postfx-extended")]
            LazyWarmTask::Shafts {
                existing,
                multisampled,
                hdr_format,
            } => {
                let mut stage = existing.unwrap_or_else(|| Box::new(ShaftStage::new(device)));
                stage.warm_pipelines(device, multisampled, hdr_format);
                LazyWarmResult::Shafts(stage)
            }
            #[cfg(feature = "compute")]
            LazyWarmTask::Froxel => LazyWarmResult::Froxel(Box::new(FroxelStage::new(device))),
            #[cfg(feature = "postfx-extended")]
            LazyWarmTask::Bokeh {
                existing,
                multisampled,
                hdr_format,
            } => {
                let mut stage = existing.unwrap_or_else(|| Box::new(BokehStage::new(device)));
                stage.warm_pipelines(device, multisampled, hdr_format);
                LazyWarmResult::Bokeh(stage)
            }
            LazyWarmTask::Taa => LazyWarmResult::Taa(Box::new(TaaStage::new(device))),
            LazyWarmTask::Tsr => LazyWarmResult::Tsr(Box::new(TsrStage::new(device))),
            LazyWarmTask::SpatialUpscale { color_format } => {
                let mut stage = Box::new(SpatialUpscaleStage::new(device));
                stage.pass.prepare_format(device, color_format);
                LazyWarmResult::SpatialUpscale(stage)
            }
            #[cfg(feature = "postfx-extended")]
            LazyWarmTask::Smaa => LazyWarmResult::Smaa(Box::new(SmaaStage::new(device))),
            #[cfg(feature = "postfx-cinematic")]
            LazyWarmTask::Cinematic {
                existing,
                color_format,
                multisampled,
            } => {
                let mut stage = existing.unwrap_or_else(|| Box::new(CinematicStage::new(device)));
                stage.warm_pipeline(device, color_format, multisampled);
                LazyWarmResult::Cinematic(stage)
            }
        }
    }
}

fn compute_froxel_active(device: &wgpu::Device, cfg: &PostProcessConfig) -> bool {
    #[cfg(feature = "compute")]
    {
        cfg.froxel_fog.is_some_and(|c| c.active()) && supports_froxel_compute(device)
    }
    #[cfg(not(feature = "compute"))]
    {
        let _ = (device, cfg);
        false
    }
}

fn compute_radiance_cascades_active(device: &wgpu::Device, cfg: &PostProcessConfig) -> bool {
    #[cfg(feature = "compute")]
    {
        cfg.radiance_cascades.is_some_and(|c| c.active())
            && supports_radiance_cascades_compute(device)
    }
    #[cfg(not(feature = "compute"))]
    {
        let _ = (device, cfg);
        false
    }
}

#[inline]
fn pick_msaa<T>(multisampled: bool, msaa: T, single: T) -> T {
    if multisampled { msaa } else { single }
}

impl EffectComposer {
    /// Incrementally pre-compiles active post-processing pipelines for `cfg` targeting
    /// `(color_format, depth_format, sample_count)`, compiling at most `max_pipelines` uncached
    /// pipeline groups per call and returning how many were compiled.
    ///
    /// Already-compiled pipelines are skipped without consuming budget. Calling this across frames
    /// (or via [`crate::ViewportPool::warm_slot`]) eliminates mid-frame shader/pipeline compilation
    /// hitches when toggling VBGI, SSAO, TAA, Bloom, Froxel Fog, SSR, Contact Shadows, Light
    /// Shafts, Bokeh, SMAA, FXAA, or Selection Outlines. Passes of
    /// [`Self::add_render_pass`] count one each, whether or not they are active, and so do the
    /// stages that a colour hook changes ([`Self::set_color_hook`]).
    pub fn warm_pipelines(
        &mut self,
        device: &wgpu::Device,
        color_format: wgpu::TextureFormat,
        depth_format: wgpu::TextureFormat,
        sample_count: u32,
        cfg: &PostProcessConfig,
        max_pipelines: usize,
    ) -> usize {
        self.warm_pipelines_with_remaining(
            device,
            color_format,
            depth_format,
            sample_count,
            cfg,
            max_pipelines,
        )
        .0
    }

    /// Like [`Self::warm_pipelines`], also returning how many active pipeline groups remain
    /// uncompiled after `max_pipelines` is reached.
    pub(crate) fn warm_pipelines_with_remaining(
        &mut self,
        device: &wgpu::Device,
        color_format: wgpu::TextureFormat,
        depth_format: wgpu::TextureFormat,
        sample_count: u32,
        cfg: &PostProcessConfig,
        max_pipelines: usize,
    ) -> (usize, usize) {
        self.warm_pipelines_inner(
            device,
            color_format,
            depth_format,
            sample_count,
            cfg,
            max_pipelines,
            true,
        )
    }

    pub(crate) fn warm_pipelines_inner(
        &mut self,
        device: &wgpu::Device,
        color_format: wgpu::TextureFormat,
        depth_format: wgpu::TextureFormat,
        sample_count: u32,
        cfg: &PostProcessConfig,
        max_pipelines: usize,
        parallel: bool,
    ) -> (usize, usize) {
        let _ = depth_format;
        let multisampled = sanitize_samples(sample_count) > 1;
        let mut plan = WarmPlan::new(max_pipelines);

        self.collect_composite_and_hook_tasks(device, color_format, multisampled, cfg, &mut plan);
        self.collect_core_stage_tasks(color_format, multisampled, cfg, &mut plan);
        self.collect_lazy_stage_tasks(device, color_format, multisampled, cfg, &mut plan);

        if plan.tasks.is_empty() {
            return (plan.compiled, plan.remaining);
        }

        let cx = WarmCompileCx {
            device,
            pipeline_cache: self.pipeline_cache.as_ref(),
            multisampled,
            composite_ref: pick_msaa(
                multisampled,
                self.composite_msaa.as_ref(),
                self.composite_1x.as_ref(),
            ),
            fused_composite_ref: pick_msaa(
                multisampled,
                self.fused_composite_msaa.as_ref(),
                self.fused_composite_1x.as_ref(),
            ),
            outline_ref: pick_msaa(
                multisampled,
                self.outline_msaa.as_ref(),
                self.outline_1x.as_ref(),
            ),
            fxaa_pl: &self.fxaa_pl,
            fxaa_shader: &self.fxaa_shader,
            bloom_bgl: &self.bloom_bgl,
            color_hook: self.lazy.hook_binding_any(),
        };

        let results = if parallel {
            run_parallel(plan.tasks, |task| cx.compile(task))
        } else {
            plan.tasks
                .into_iter()
                .map(|task| cx.compile(task))
                .collect()
        };

        for result in results {
            self.install_warm_result(device, multisampled, result);
        }

        (plan.compiled, plan.remaining)
    }

    fn collect_composite_and_hook_tasks(
        &mut self,
        device: &wgpu::Device,
        color_format: wgpu::TextureFormat,
        multisampled: bool,
        cfg: &PostProcessConfig,
        plan: &mut WarmPlan,
    ) {
        // 1. Tone-mapping composite pipeline for the active output format and config key.
        let froxel_on = compute_froxel_active(device, cfg);
        let rc_on = compute_radiance_cascades_active(device, cfg);
        // A project's pass moves ambient occlusion out of the composite while it runs, so with one
        // both versions are warmed.
        let [plain_key, passes_key] =
            [false, true].map(|passes| CompositeKey::predicted(cfg, froxel_on, rc_on, passes));
        let passes_key =
            (!self.lazy.passes.is_empty() && passes_key != plain_key).then_some(passes_key);
        let use_aa_intermediate = cfg.smaa.enabled || cfg.fxaa || cfg.upscale.active();
        let composite_format = if use_aa_intermediate {
            FXAA_INTERMEDIATE_FORMAT
        } else {
            color_format
        };

        #[cfg(feature = "lens-flare")]
        let lens_flare_on = cfg.lens_flare_active();
        #[cfg(not(feature = "lens-flare"))]
        let lens_flare_on = false;

        let cache = self.pipeline_cache.as_ref();
        for comp_key in [Some(plain_key), passes_key].into_iter().flatten() {
            if comp_key.bloom && !lens_flare_on {
                let fused = if multisampled {
                    &mut self.fused_composite_msaa
                } else {
                    &mut self.fused_composite_1x
                };
                let missing = !fused
                    .as_ref()
                    .is_some_and(|c| c.get(composite_format, comp_key).is_some());
                plan.push_if(missing, || {
                    fused.get_or_insert_with(|| {
                        FusedCompositePipelines::new_with_cache(device, multisampled, cache)
                    });
                    PostWarmTask::Core(CoreWarmTask::FusedComposite {
                        format: composite_format,
                        key: comp_key,
                    })
                });
            } else {
                let composite = if multisampled {
                    &mut self.composite_msaa
                } else {
                    &mut self.composite_1x
                };
                let missing = !composite
                    .as_ref()
                    .is_some_and(|c| c.get(composite_format, comp_key).is_some());
                plan.push_if(missing, || {
                    composite.get_or_insert_with(|| {
                        CompositePipelines::new_with_cache(device, multisampled, cache)
                    });
                    PostWarmTask::Core(CoreWarmTask::Composite {
                        format: composite_format,
                        key: comp_key,
                    })
                });
            }
        }

        // The project's own passes, on this thread: they may hold anything.
        let hdr_format = self.hdr_format();
        let (built, left) = self
            .lazy
            .passes
            .warm(device, hdr_format, multisampled, plan.budget());
        plan.record_external(built, left);
        let (built, left) =
            self.lazy
                .warm_for_hooks(device, hdr_format, multisampled, cfg, plan.budget());
        plan.record_external(built, left);
    }

    fn collect_core_stage_tasks(
        &self,
        color_format: wgpu::TextureFormat,
        multisampled: bool,
        cfg: &PostProcessConfig,
        plan: &mut WarmPlan,
    ) {
        // 2. FXAA pipeline for `fxaa_dst_format`.
        let fxaa_dst_format = if cfg.upscale.active() {
            FXAA_INTERMEDIATE_FORMAT
        } else {
            color_format
        };
        plan.push_if(
            cfg.fxaa && !cfg.smaa.enabled && !self.fxaa_pipelines.contains_key(&fxaa_dst_format),
            || {
                PostWarmTask::Core(CoreWarmTask::Fxaa {
                    format: fxaa_dst_format,
                })
            },
        );

        // 3. SSAO pipelines.
        if cfg.ssao.ssao_only_active() {
            let ssao_slot = pick_msaa(multisampled, &self.ssao_msaa, &self.ssao_1x);
            plan.push_if(ssao_slot.get().is_none(), || {
                PostWarmTask::Core(CoreWarmTask::Ssao { multisampled })
            });
            let bent_slot = pick_msaa(multisampled, &self.ssao_bent_msaa, &self.ssao_bent_1x);
            plan.push_if(cfg.ssao.bent_normals && bent_slot.get().is_none(), || {
                PostWarmTask::Core(CoreWarmTask::SsaoBent { multisampled })
            });
        }

        // 4. VBGI pipelines.
        let vbgi_slot = pick_msaa(multisampled, &self.vbgi_msaa, &self.vbgi_1x);
        plan.push_if(cfg.ssao.vbgi_active() && vbgi_slot.get().is_none(), || {
            PostWarmTask::Core(CoreWarmTask::Vbgi { multisampled })
        });

        // 5. Wide bloom prefilter (used when TAA or TSR upscaling skips fine bloom mips).
        let need_wide_bloom = cfg.bloom.enabled
            && cfg.bloom.intensity > 0.0
            && cfg.temporal_active()
            && self.bloom_wide_prefilter_pipeline.get().is_none();
        plan.push_if(need_wide_bloom, || {
            PostWarmTask::Core(CoreWarmTask::BloomWidePrefilter {
                hdr_format: self.hdr_format(),
            })
        });

        // 6. Selection outline mask + overlay pipelines (counted as one budget group, but mask and
        //    overlay compile as independent tasks on native).
        self.collect_outline_tasks(color_format, multisampled, cfg, plan);
    }

    fn collect_outline_tasks(
        &self,
        color_format: wgpu::TextureFormat,
        multisampled: bool,
        cfg: &PostProcessConfig,
        plan: &mut WarmPlan,
    ) {
        if !cfg.outline.enabled {
            return;
        }
        let need_mask = self.outline_mask_pipeline.get().is_none();
        let overlay_ref = if multisampled {
            self.outline_msaa.as_ref()
        } else {
            self.outline_1x.as_ref()
        };
        let need_overlay_new = overlay_ref.is_none();
        let need_overlay_format = overlay_ref.is_some_and(|o| !o.has_format(color_format));
        plan.push_group_if(
            need_mask || need_overlay_new || need_overlay_format,
            |tasks| {
                if need_mask {
                    tasks.push(PostWarmTask::Core(CoreWarmTask::OutlineMask));
                }
                if need_overlay_new {
                    tasks.push(PostWarmTask::Core(CoreWarmTask::OutlineOverlayNew {
                        multisampled,
                        color_format,
                    }));
                } else if need_overlay_format {
                    tasks.push(PostWarmTask::Core(CoreWarmTask::OutlineOverlayFormat {
                        color_format,
                    }));
                }
            },
        );
    }

    fn collect_lazy_stage_tasks(
        &mut self,
        device: &wgpu::Device,
        color_format: wgpu::TextureFormat,
        multisampled: bool,
        cfg: &PostProcessConfig,
        plan: &mut WarmPlan,
    ) {
        // 7. Lazy opt-in HDR chain & AA stages.
        plan.push_if(
            (cfg.contact_shadows.active() || cfg.ssao.bent_normals_active())
                && self.lazy.occlusion.is_none(),
            || PostWarmTask::Lazy(LazyWarmTask::Occlusion),
        );

        #[cfg(feature = "compute")]
        {
            let need_rc = compute_radiance_cascades_active(device, cfg)
                && !self
                    .lazy
                    .radiance_cascades
                    .as_ref()
                    .is_some_and(|s| s.has_pipelines_for(multisampled));
            let hdr_format = self.hdr_format();
            plan.push_if(need_rc, || {
                PostWarmTask::Lazy(LazyWarmTask::RadianceCascades {
                    existing: self.lazy.radiance_cascades.take(),
                    multisampled,
                    hdr_format,
                })
            });
        }
        #[cfg(not(feature = "compute"))]
        let _ = (device, multisampled);

        {
            let hdr_format = self.hdr_format();
            let hook = self.lazy.hook_binding_any();
            let need_sdf = cfg.sdf_reflections.active()
                && !self
                    .lazy
                    .sdf_reflections
                    .as_ref()
                    .is_some_and(|s| s.has_pipelines_for(multisampled, hdr_format, hook));
            plan.push_if(need_sdf, || {
                PostWarmTask::Lazy(LazyWarmTask::SdfReflections {
                    existing: self.lazy.sdf_reflections.take(),
                    multisampled,
                    hdr_format,
                })
            });
        }

        #[cfg(feature = "postfx-extended")]
        {
            let hdr_format = self.hdr_format();
            let need_ssr = cfg.ssr.active()
                && !self
                    .lazy
                    .ssr
                    .as_ref()
                    .is_some_and(|s| s.has_pipelines_for(multisampled, hdr_format));
            plan.push_if(need_ssr, || {
                PostWarmTask::Lazy(LazyWarmTask::Ssr {
                    existing: self.lazy.ssr.take(),
                    multisampled,
                    hdr_format,
                })
            });
            let need_shafts = cfg.light_shafts.active()
                && !self
                    .lazy
                    .shafts
                    .as_ref()
                    .is_some_and(|s| s.has_pipelines_for(multisampled, hdr_format));
            plan.push_if(need_shafts, || {
                PostWarmTask::Lazy(LazyWarmTask::Shafts {
                    existing: self.lazy.shafts.take(),
                    multisampled,
                    hdr_format,
                })
            });
        }

        #[cfg(feature = "compute")]
        plan.push_if(
            compute_froxel_active(device, cfg) && self.lazy.froxel.is_none(),
            || PostWarmTask::Lazy(LazyWarmTask::Froxel),
        );

        #[cfg(feature = "postfx-extended")]
        {
            let hdr_format = self.hdr_format();
            let need_bokeh = cfg.bokeh.active()
                && !self
                    .lazy
                    .bokeh
                    .as_ref()
                    .is_some_and(|s| s.has_pipelines_for(multisampled, hdr_format));
            plan.push_if(need_bokeh, || {
                PostWarmTask::Lazy(LazyWarmTask::Bokeh {
                    existing: self.lazy.bokeh.take(),
                    multisampled,
                    hdr_format,
                })
            });
        }

        plan.push_if(
            cfg.taa.enabled && !cfg.tsr.enabled && self.lazy.taa.is_none(),
            || PostWarmTask::Lazy(LazyWarmTask::Taa),
        );
        plan.push_if(cfg.tsr.enabled && self.lazy.tsr.is_none(), || {
            PostWarmTask::Lazy(LazyWarmTask::Tsr)
        });
        plan.push_if(cfg.upscale.active() && self.lazy.upscale.is_none(), || {
            PostWarmTask::Lazy(LazyWarmTask::SpatialUpscale { color_format })
        });

        #[cfg(feature = "postfx-extended")]
        plan.push_if(cfg.smaa.enabled && self.lazy.smaa.is_none(), || {
            PostWarmTask::Lazy(LazyWarmTask::Smaa)
        });

        #[cfg(feature = "postfx-cinematic")]
        {
            let need_cinematic = cfg.cinematic_active()
                && !self
                    .lazy
                    .cinematic
                    .as_ref()
                    .is_some_and(|s| s.has_pipeline_for(color_format, multisampled));
            plan.push_if(need_cinematic, || {
                PostWarmTask::Lazy(LazyWarmTask::Cinematic {
                    existing: self.lazy.cinematic.take(),
                    color_format,
                    multisampled,
                })
            });
        }
    }

    fn install_warm_result(
        &mut self,
        device: &wgpu::Device,
        multisampled: bool,
        result: PostWarmResult,
    ) {
        match result {
            PostWarmResult::Core(core) => self.install_core_result(device, multisampled, core),
            PostWarmResult::Lazy(lazy) => self.install_lazy_result(lazy),
        }
    }

    fn install_core_result(
        &mut self,
        device: &wgpu::Device,
        multisampled: bool,
        result: CoreWarmResult,
    ) {
        let cache = self.pipeline_cache.as_ref();
        match result {
            CoreWarmResult::Composite {
                format,
                key,
                shader,
                pipeline,
            } => {
                let comp = pick_msaa(
                    multisampled,
                    &mut self.composite_msaa,
                    &mut self.composite_1x,
                )
                .get_or_insert_with(|| {
                    CompositePipelines::new_with_cache(device, multisampled, cache)
                });
                comp.insert_pipeline(format, key, shader, pipeline);
            }
            CoreWarmResult::FusedComposite {
                format,
                key,
                shader,
                pipeline,
            } => {
                let comp = pick_msaa(
                    multisampled,
                    &mut self.fused_composite_msaa,
                    &mut self.fused_composite_1x,
                )
                .get_or_insert_with(|| {
                    FusedCompositePipelines::new_with_cache(device, multisampled, cache)
                });
                comp.insert_pipeline(format, key, shader, pipeline);
            }
            CoreWarmResult::Fxaa { format, pipeline } => {
                self.fxaa_pipelines.entry(format).or_insert(pipeline);
            }
            CoreWarmResult::Ssao(pipelines) => {
                let _ = pick_msaa(multisampled, &self.ssao_msaa, &self.ssao_1x)
                    .get_or_init(|| pipelines);
            }
            CoreWarmResult::SsaoBent(pipelines) => {
                let _ = pick_msaa(multisampled, &self.ssao_bent_msaa, &self.ssao_bent_1x)
                    .get_or_init(|| pipelines);
            }
            CoreWarmResult::Vbgi(pipelines) => {
                let _ = pick_msaa(multisampled, &self.vbgi_msaa, &self.vbgi_1x)
                    .get_or_init(|| pipelines);
            }
            CoreWarmResult::BloomWidePrefilter(pipeline) => {
                let _ = self.bloom_wide_prefilter_pipeline.get_or_init(|| pipeline);
            }
            CoreWarmResult::OutlineMask(mask) => {
                let _ = self.outline_mask_pipeline.get_or_init(|| mask);
            }
            CoreWarmResult::OutlineOverlayNew(overlay) => {
                *pick_msaa(multisampled, &mut self.outline_msaa, &mut self.outline_1x) =
                    Some(overlay);
            }
            CoreWarmResult::OutlineOverlayFormat {
                color_format,
                pipeline,
            } => {
                let overlay = pick_msaa(multisampled, &mut self.outline_msaa, &mut self.outline_1x)
                    .get_or_insert_with(|| {
                        OutlineOverlayPipelines::new_with_cache(device, multisampled, cache)
                    });
                overlay.insert_format_pipeline(color_format, pipeline);
            }
        }
    }

    fn install_lazy_result(&mut self, result: LazyWarmResult) {
        match result {
            LazyWarmResult::Occlusion(stage) => self.lazy.occlusion = Some(stage),
            #[cfg(feature = "compute")]
            LazyWarmResult::RadianceCascades(stage) => self.lazy.radiance_cascades = Some(stage),
            #[cfg(feature = "postfx-extended")]
            LazyWarmResult::Ssr(stage) => self.lazy.ssr = Some(stage),
            LazyWarmResult::SdfReflections(stage) => self.lazy.sdf_reflections = Some(stage),
            #[cfg(feature = "postfx-extended")]
            LazyWarmResult::Shafts(stage) => self.lazy.shafts = Some(stage),
            #[cfg(feature = "compute")]
            LazyWarmResult::Froxel(stage) => self.lazy.froxel = Some(stage),
            #[cfg(feature = "postfx-extended")]
            LazyWarmResult::Bokeh(stage) => self.lazy.bokeh = Some(stage),
            LazyWarmResult::Taa(stage) => self.lazy.taa = Some(stage),
            LazyWarmResult::Tsr(stage) => self.lazy.tsr = Some(stage),
            LazyWarmResult::SpatialUpscale(stage) => self.lazy.upscale = Some(stage),
            #[cfg(feature = "postfx-extended")]
            LazyWarmResult::Smaa(stage) => self.lazy.smaa = Some(stage),
            #[cfg(feature = "postfx-cinematic")]
            LazyWarmResult::Cinematic(stage) => self.lazy.cinematic = Some(stage),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::{DEPTH_FORMAT, GpuContext};
    use crate::post::{OutlineConfig, SsaoConfig, TaaConfig};

    #[test]
    fn warm_pipelines_respects_budget_and_is_idempotent() {
        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let cfg = PostProcessConfig::new()
            .with_ssao(SsaoConfig::default().with_vbgi(true))
            .with_taa(TaaConfig::new())
            .with_outline(OutlineConfig::gold(2.0));
        let mut composer = EffectComposer::with_config(&gpu.device, 32, 32, 4, cfg);
        let fmt = wgpu::TextureFormat::Bgra8UnormSrgb;

        // Zero budget compiles nothing and leaves pipelines pending.
        let (compiled_zero, rem_zero) =
            composer.warm_pipelines_with_remaining(&gpu.device, fmt, DEPTH_FORMAT, 4, &cfg, 0);
        assert_eq!(compiled_zero, 0);
        assert!(
            rem_zero >= 3,
            "expected VBGI + TAA + outline pending, got {rem_zero}"
        );

        // Incremental 1-per-frame warming converges and becomes idempotent.
        let mut total_compiled = 0;
        let mut steps = 0;
        loop {
            let (c, r) =
                composer.warm_pipelines_with_remaining(&gpu.device, fmt, DEPTH_FORMAT, 4, &cfg, 1);
            assert!(c <= 1);
            total_compiled += c;
            steps += 1;
            if r == 0 {
                break;
            }
            assert!(steps < 16, "warm_pipelines did not converge");
        }
        assert!(total_compiled >= 3);
        assert!(composer.has_vbgi_pipelines());
        assert!(composer.has_outline_pipelines());

        // Subsequent warm call is a zero-work no-op.
        let again = composer.warm_pipelines(&gpu.device, fmt, DEPTH_FORMAT, 4, &cfg, 8);
        assert_eq!(again, 0);
    }

    #[test]
    fn warm_pipelines_parallel_batch_warms_all_active_stages() {
        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let cfg = PostProcessConfig::new()
            .with_ssao(SsaoConfig::default().with_vbgi(true))
            .with_taa(TaaConfig::new())
            .with_outline(OutlineConfig::gold(2.0));
        let mut composer = EffectComposer::with_config(&gpu.device, 32, 32, 4, cfg);
        let fmt = wgpu::TextureFormat::Bgra8UnormSrgb;

        let (compiled, rem) = composer.warm_pipelines_with_remaining(
            &gpu.device,
            fmt,
            DEPTH_FORMAT,
            4,
            &cfg,
            usize::MAX,
        );
        assert!(compiled >= 3);
        assert_eq!(rem, 0);
        assert!(composer.has_vbgi_pipelines());
        assert!(composer.has_outline_pipelines());
        assert_eq!(
            composer.warm_pipelines(&gpu.device, fmt, DEPTH_FORMAT, 4, &cfg, usize::MAX),
            0
        );
    }
}
