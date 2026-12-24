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
use super::composite::CompositePipelines;
use super::contact::OcclusionStage;
#[cfg(feature = "compute")]
use super::froxel::{FroxelStage, supports_froxel_compute};
use super::outline::OutlineOverlayPipelines;
use super::outline_mask::OutlineMaskPipeline;
#[cfg(feature = "compute")]
use super::radiance_cascades::{RadianceCascadesStage, supports_radiance_cascades_compute};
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
use super::upscale::SpatialUpscaleStage;
use super::vbgi::VbgiPipelines;
use super::{
    EffectComposer, FXAA_INTERMEDIATE_FORMAT, PostProcessConfig, bloom, create_fullscreen_pipeline,
    sanitize_samples,
};
use crate::parallel_compile::run_parallel;

enum PostWarmTask {
    Composite {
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
    Occlusion,
    #[cfg(feature = "compute")]
    RadianceCascades {
        existing: Option<Box<RadianceCascadesStage>>,
        multisampled: bool,
        hdr_format: wgpu::TextureFormat,
    },
    #[cfg(feature = "postfx-extended")]
    Ssr,
    #[cfg(feature = "postfx-extended")]
    Shafts,
    #[cfg(feature = "compute")]
    Froxel,
    #[cfg(feature = "postfx-extended")]
    Bokeh,
    Taa,
    SpatialUpscale {
        color_format: wgpu::TextureFormat,
    },
    #[cfg(feature = "postfx-extended")]
    Smaa,
}

enum PostWarmResult {
    Composite {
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
    Occlusion(Box<OcclusionStage>),
    #[cfg(feature = "compute")]
    RadianceCascades(Box<RadianceCascadesStage>),
    #[cfg(feature = "postfx-extended")]
    Ssr(Box<SsrStage>),
    #[cfg(feature = "postfx-extended")]
    Shafts(Box<ShaftStage>),
    #[cfg(feature = "compute")]
    Froxel(Box<FroxelStage>),
    #[cfg(feature = "postfx-extended")]
    Bokeh(Box<BokehStage>),
    Taa(Box<TaaStage>),
    SpatialUpscale(Box<SpatialUpscaleStage>),
    #[cfg(feature = "postfx-extended")]
    Smaa(Box<SmaaStage>),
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
        let mut compiled = 0_usize;
        let mut remaining = 0_usize;
        let mut tasks = Vec::new();

        // 1. Tone-mapping composite pipeline for the active output format and config key.
        #[cfg(feature = "compute")]
        let froxel_on =
            cfg.froxel_fog.is_some_and(|c| c.active()) && supports_froxel_compute(device);
        #[cfg(not(feature = "compute"))]
        let froxel_on = false;
        #[cfg(feature = "compute")]
        let rc_on = cfg.radiance_cascades.is_some_and(|c| c.active())
            && supports_radiance_cascades_compute(device);
        #[cfg(not(feature = "compute"))]
        let rc_on = false;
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
        for comp_key in [Some(plain_key), passes_key].into_iter().flatten() {
            let composite = if multisampled {
                &mut self.composite_msaa
            } else {
                &mut self.composite_1x
            };
            if composite
                .as_ref()
                .is_some_and(|c| c.get(composite_format, comp_key).is_some())
            {
                continue;
            }
            if compiled < max_pipelines {
                composite.get_or_insert_with(|| CompositePipelines::new(device, multisampled));
                tasks.push(PostWarmTask::Composite {
                    format: composite_format,
                    key: comp_key,
                });
                compiled += 1;
            } else {
                remaining += 1;
            }
        }

        // The project's own passes, on this thread: they may hold anything.
        let hdr_format = self.hdr_format();
        let budget = max_pipelines.saturating_sub(compiled);
        let (built, left) = self
            .lazy
            .passes
            .warm(device, hdr_format, multisampled, budget);
        compiled += built;
        remaining += left;
        let budget = max_pipelines.saturating_sub(compiled);
        let (built, left) = self
            .lazy
            .warm_for_hooks(device, hdr_format, multisampled, cfg, budget);
        compiled += built;
        remaining += left;

        // 2. FXAA pipeline for `fxaa_dst_format`.
        let fxaa_dst_format = if cfg.upscale.active() {
            FXAA_INTERMEDIATE_FORMAT
        } else {
            color_format
        };
        if cfg.fxaa && !cfg.smaa.enabled && !self.fxaa_pipelines.contains_key(&fxaa_dst_format) {
            if compiled < max_pipelines {
                tasks.push(PostWarmTask::Fxaa {
                    format: fxaa_dst_format,
                });
                compiled += 1;
            } else {
                remaining += 1;
            }
        }

        // 3. SSAO pipelines.
        if cfg.ssao.ssao_only_active() {
            let slot = if multisampled {
                &self.ssao_msaa
            } else {
                &self.ssao_1x
            };
            if slot.get().is_none() {
                if compiled < max_pipelines {
                    tasks.push(PostWarmTask::Ssao { multisampled });
                    compiled += 1;
                } else {
                    remaining += 1;
                }
            }
            if cfg.ssao.bent_normals {
                let bent_slot = if multisampled {
                    &self.ssao_bent_msaa
                } else {
                    &self.ssao_bent_1x
                };
                if bent_slot.get().is_none() {
                    if compiled < max_pipelines {
                        tasks.push(PostWarmTask::SsaoBent { multisampled });
                        compiled += 1;
                    } else {
                        remaining += 1;
                    }
                }
            }
        }

        // 4. VBGI pipelines.
        if cfg.ssao.vbgi_active() {
            let slot = if multisampled {
                &self.vbgi_msaa
            } else {
                &self.vbgi_1x
            };
            if slot.get().is_none() {
                if compiled < max_pipelines {
                    tasks.push(PostWarmTask::Vbgi { multisampled });
                    compiled += 1;
                } else {
                    remaining += 1;
                }
            }
        }

        // 5. Wide bloom prefilter (used when TAA upscaling skips fine bloom mips).
        if cfg.bloom.enabled
            && cfg.bloom.intensity > 0.0
            && cfg.taa.enabled
            && self.bloom_wide_prefilter_pipeline.get().is_none()
        {
            if compiled < max_pipelines {
                tasks.push(PostWarmTask::BloomWidePrefilter {
                    hdr_format: self.hdr_format(),
                });
                compiled += 1;
            } else {
                remaining += 1;
            }
        }

        // 6. Selection outline mask + overlay pipelines (counted as one budget group, but mask and
        //    overlay compile as independent tasks on native).
        if cfg.outline.enabled {
            let need_mask = self.outline_mask_pipeline.get().is_none();
            let overlay_ref = if multisampled {
                self.outline_msaa.as_ref()
            } else {
                self.outline_1x.as_ref()
            };
            let need_overlay_new = overlay_ref.is_none();
            let need_overlay_format = overlay_ref.is_some_and(|o| !o.has_format(color_format));
            if need_mask || need_overlay_new || need_overlay_format {
                if compiled < max_pipelines {
                    if need_mask {
                        tasks.push(PostWarmTask::OutlineMask);
                    }
                    if need_overlay_new {
                        tasks.push(PostWarmTask::OutlineOverlayNew {
                            multisampled,
                            color_format,
                        });
                    } else if need_overlay_format {
                        tasks.push(PostWarmTask::OutlineOverlayFormat { color_format });
                    }
                    compiled += 1;
                } else {
                    remaining += 1;
                }
            }
        }

        // 7. Lazy opt-in HDR chain & AA stages.
        if (cfg.contact_shadows.active() || cfg.ssao.bent_normals_active())
            && self.lazy.occlusion.is_none()
        {
            if compiled < max_pipelines {
                tasks.push(PostWarmTask::Occlusion);
                compiled += 1;
            } else {
                remaining += 1;
            }
        }
        #[cfg(feature = "compute")]
        if cfg.radiance_cascades.is_some_and(|c| c.active())
            && supports_radiance_cascades_compute(device)
            && !self
                .lazy
                .radiance_cascades
                .as_ref()
                .is_some_and(|s| s.has_pipelines_for(multisampled))
        {
            if compiled < max_pipelines {
                tasks.push(PostWarmTask::RadianceCascades {
                    existing: self.lazy.radiance_cascades.take(),
                    multisampled,
                    hdr_format: self.hdr_format(),
                });
                compiled += 1;
            } else {
                remaining += 1;
            }
        }
        #[cfg(feature = "postfx-extended")]
        if cfg.ssr.active() && self.lazy.ssr.is_none() {
            if compiled < max_pipelines {
                tasks.push(PostWarmTask::Ssr);
                compiled += 1;
            } else {
                remaining += 1;
            }
        }
        #[cfg(feature = "postfx-extended")]
        if cfg.light_shafts.active() && self.lazy.shafts.is_none() {
            if compiled < max_pipelines {
                tasks.push(PostWarmTask::Shafts);
                compiled += 1;
            } else {
                remaining += 1;
            }
        }
        #[cfg(feature = "compute")]
        if cfg.froxel_fog.is_some_and(|c| c.active())
            && supports_froxel_compute(device)
            && self.lazy.froxel.is_none()
        {
            if compiled < max_pipelines {
                tasks.push(PostWarmTask::Froxel);
                compiled += 1;
            } else {
                remaining += 1;
            }
        }
        #[cfg(feature = "postfx-extended")]
        if cfg.bokeh.active() && self.lazy.bokeh.is_none() {
            if compiled < max_pipelines {
                tasks.push(PostWarmTask::Bokeh);
                compiled += 1;
            } else {
                remaining += 1;
            }
        }
        if cfg.taa.enabled && self.lazy.taa.is_none() {
            if compiled < max_pipelines {
                tasks.push(PostWarmTask::Taa);
                compiled += 1;
            } else {
                remaining += 1;
            }
        }
        if cfg.upscale.active() && self.lazy.upscale.is_none() {
            if compiled < max_pipelines {
                tasks.push(PostWarmTask::SpatialUpscale { color_format });
                compiled += 1;
            } else {
                remaining += 1;
            }
        }
        #[cfg(feature = "postfx-extended")]
        if cfg.smaa.enabled && self.lazy.smaa.is_none() {
            if compiled < max_pipelines {
                tasks.push(PostWarmTask::Smaa);
                compiled += 1;
            } else {
                remaining += 1;
            }
        }

        if tasks.is_empty() {
            return (compiled, remaining);
        }

        let composite_ref = if multisampled {
            self.composite_msaa.as_ref()
        } else {
            self.composite_1x.as_ref()
        };
        let outline_ref = if multisampled {
            self.outline_msaa.as_ref()
        } else {
            self.outline_1x.as_ref()
        };
        let fxaa_pl = &self.fxaa_pl;
        let fxaa_shader = &self.fxaa_shader;
        let bloom_bgl = &self.bloom_bgl;
        #[cfg(feature = "postfx-extended")]
        let color_hook = self.lazy.hook_binding();

        let compile_task = |task: PostWarmTask| -> PostWarmResult {
            match task {
                PostWarmTask::Composite { format, key } => {
                    let (shader, pipeline) = if let Some(comp) = composite_ref {
                        comp.build_pipeline(device, format, key)
                    } else {
                        let comp = CompositePipelines::new(device, multisampled);
                        comp.build_pipeline(device, format, key)
                    };
                    PostWarmResult::Composite {
                        format,
                        key,
                        shader,
                        pipeline,
                    }
                }
                PostWarmTask::Fxaa { format } => {
                    let pipeline = create_fullscreen_pipeline(
                        device,
                        "relic-fxaa-pipeline",
                        fxaa_pl,
                        fxaa_shader,
                        "fs_fxaa",
                        format,
                        None,
                    );
                    PostWarmResult::Fxaa { format, pipeline }
                }
                PostWarmTask::Ssao { multisampled } => {
                    PostWarmResult::Ssao(SsaoPipelines::new(device, multisampled))
                }
                PostWarmTask::SsaoBent { multisampled } => {
                    PostWarmResult::SsaoBent(SsaoBentPipelines::new(device, multisampled))
                }
                PostWarmTask::Vbgi { multisampled } => {
                    PostWarmResult::Vbgi(VbgiPipelines::new(device, multisampled))
                }
                PostWarmTask::BloomWidePrefilter { hdr_format } => {
                    PostWarmResult::BloomWidePrefilter(bloom::wide_prefilter_pipeline(
                        device, bloom_bgl, hdr_format,
                    ))
                }
                PostWarmTask::OutlineMask => {
                    PostWarmResult::OutlineMask(OutlineMaskPipeline::new(device))
                }
                PostWarmTask::OutlineOverlayNew {
                    multisampled,
                    color_format,
                } => {
                    let mut overlay = OutlineOverlayPipelines::new(device, multisampled);
                    overlay.ensure_format(device, color_format);
                    PostWarmResult::OutlineOverlayNew(overlay)
                }
                PostWarmTask::OutlineOverlayFormat { color_format } => {
                    if let Some(overlay) = outline_ref {
                        PostWarmResult::OutlineOverlayFormat {
                            color_format,
                            pipeline: overlay.build_format_pipeline(device, color_format),
                        }
                    } else {
                        let mut overlay = OutlineOverlayPipelines::new(device, multisampled);
                        overlay.ensure_format(device, color_format);
                        PostWarmResult::OutlineOverlayNew(overlay)
                    }
                }
                PostWarmTask::Occlusion => {
                    PostWarmResult::Occlusion(Box::new(OcclusionStage::new(device)))
                }
                #[cfg(feature = "compute")]
                PostWarmTask::RadianceCascades {
                    existing,
                    multisampled,
                    hdr_format,
                } => {
                    let mut stage =
                        existing.unwrap_or_else(|| Box::new(RadianceCascadesStage::new(device)));
                    stage.ensure_pipelines(device, multisampled, hdr_format);
                    PostWarmResult::RadianceCascades(stage)
                }
                #[cfg(feature = "postfx-extended")]
                PostWarmTask::Ssr => {
                    PostWarmResult::Ssr(Box::new(SsrStage::new(device, color_hook)))
                }
                #[cfg(feature = "postfx-extended")]
                PostWarmTask::Shafts => PostWarmResult::Shafts(Box::new(ShaftStage::new(device))),
                #[cfg(feature = "compute")]
                PostWarmTask::Froxel => PostWarmResult::Froxel(Box::new(FroxelStage::new(device))),
                #[cfg(feature = "postfx-extended")]
                PostWarmTask::Bokeh => PostWarmResult::Bokeh(Box::new(BokehStage::new(device))),
                PostWarmTask::Taa => PostWarmResult::Taa(Box::new(TaaStage::new(device))),
                PostWarmTask::SpatialUpscale { color_format } => {
                    let mut stage = Box::new(SpatialUpscaleStage::new(device));
                    stage.pass.prepare_format(device, color_format);
                    PostWarmResult::SpatialUpscale(stage)
                }
                #[cfg(feature = "postfx-extended")]
                PostWarmTask::Smaa => PostWarmResult::Smaa(Box::new(SmaaStage::new(device))),
            }
        };

        let results = if parallel {
            run_parallel(tasks, compile_task)
        } else {
            tasks.into_iter().map(compile_task).collect()
        };

        for result in results {
            match result {
                PostWarmResult::Composite {
                    format,
                    key,
                    shader,
                    pipeline,
                } => {
                    let comp = if multisampled {
                        self.composite_msaa
                            .get_or_insert_with(|| CompositePipelines::new(device, true))
                    } else {
                        self.composite_1x
                            .get_or_insert_with(|| CompositePipelines::new(device, false))
                    };
                    comp.insert_pipeline(format, key, shader, pipeline);
                }
                PostWarmResult::Fxaa { format, pipeline } => {
                    self.fxaa_pipelines.entry(format).or_insert(pipeline);
                }
                PostWarmResult::Ssao(pipelines) => {
                    let slot = if multisampled {
                        &self.ssao_msaa
                    } else {
                        &self.ssao_1x
                    };
                    let _ = slot.get_or_init(|| pipelines);
                }
                PostWarmResult::SsaoBent(pipelines) => {
                    let slot = if multisampled {
                        &self.ssao_bent_msaa
                    } else {
                        &self.ssao_bent_1x
                    };
                    let _ = slot.get_or_init(|| pipelines);
                }
                PostWarmResult::Vbgi(pipelines) => {
                    let slot = if multisampled {
                        &self.vbgi_msaa
                    } else {
                        &self.vbgi_1x
                    };
                    let _ = slot.get_or_init(|| pipelines);
                }
                PostWarmResult::BloomWidePrefilter(pipeline) => {
                    let _ = self.bloom_wide_prefilter_pipeline.get_or_init(|| pipeline);
                }
                PostWarmResult::OutlineMask(mask) => {
                    let _ = self.outline_mask_pipeline.get_or_init(|| mask);
                }
                PostWarmResult::OutlineOverlayNew(overlay) => {
                    if multisampled {
                        self.outline_msaa = Some(overlay);
                    } else {
                        self.outline_1x = Some(overlay);
                    }
                }
                PostWarmResult::OutlineOverlayFormat {
                    color_format,
                    pipeline,
                } => {
                    let overlay = if multisampled {
                        self.outline_msaa
                            .get_or_insert_with(|| OutlineOverlayPipelines::new(device, true))
                    } else {
                        self.outline_1x
                            .get_or_insert_with(|| OutlineOverlayPipelines::new(device, false))
                    };
                    overlay.insert_format_pipeline(color_format, pipeline);
                }
                PostWarmResult::Occlusion(stage) => {
                    self.lazy.occlusion = Some(stage);
                }
                #[cfg(feature = "compute")]
                PostWarmResult::RadianceCascades(stage) => {
                    self.lazy.radiance_cascades = Some(stage);
                }
                #[cfg(feature = "postfx-extended")]
                PostWarmResult::Ssr(stage) => {
                    self.lazy.ssr = Some(stage);
                }
                #[cfg(feature = "postfx-extended")]
                PostWarmResult::Shafts(stage) => {
                    self.lazy.shafts = Some(stage);
                }
                #[cfg(feature = "compute")]
                PostWarmResult::Froxel(stage) => {
                    self.lazy.froxel = Some(stage);
                }
                #[cfg(feature = "postfx-extended")]
                PostWarmResult::Bokeh(stage) => {
                    self.lazy.bokeh = Some(stage);
                }
                PostWarmResult::Taa(stage) => {
                    self.lazy.taa = Some(stage);
                }
                PostWarmResult::SpatialUpscale(stage) => {
                    self.lazy.upscale = Some(stage);
                }
                #[cfg(feature = "postfx-extended")]
                PostWarmResult::Smaa(stage) => {
                    self.lazy.smaa = Some(stage);
                }
            }
        }

        (compiled, remaining)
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
