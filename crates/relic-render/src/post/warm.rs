//! Incremental GPU pipeline pre-warming for [`EffectComposer`].
//!
//! Compiles active post-processing shader modules and render/compute pipelines under a per-frame
//! [`max_pipelines`](EffectComposer::warm_pipelines) cap so enabling VBGI, SSAO, TAA, Bloom,
//! Froxel Fog, SSR, Contact Shadows, Light Shafts, Bokeh, SMAA, FXAA, or Selection Outlines does
//! not hitch mid-frame.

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
#[cfg(feature = "postfx-extended")]
use super::ssr::SsrStage;
use super::taa_stage::TaaStage;
use super::vbgi::VbgiPipelines;
use super::{EffectComposer, FXAA_INTERMEDIATE_FORMAT, PostProcessConfig, bloom, sanitize_samples};

impl EffectComposer {
    /// Incrementally pre-compiles active post-processing pipelines for `cfg` targeting
    /// `(color_format, depth_format, sample_count)`, compiling at most `max_pipelines` uncached
    /// pipeline groups per call and returning how many were compiled.
    ///
    /// Already-compiled pipelines are skipped without consuming budget. Calling this across frames
    /// (or via [`crate::ViewportPool::warm_slot`]) eliminates mid-frame shader/pipeline compilation
    /// hitches when toggling VBGI, SSAO, TAA, Bloom, Froxel Fog, SSR, Contact Shadows, Light
    /// Shafts, Bokeh, SMAA, FXAA, or Selection Outlines.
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
        let _ = depth_format;
        let multisampled = sanitize_samples(sample_count) > 1;
        let mut compiled = 0_usize;
        let mut remaining = 0_usize;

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
        let comp_key = CompositeKey::predicted(cfg, froxel_on, rc_on);
        let use_aa_intermediate = cfg.smaa.enabled || cfg.fxaa;
        let composite_format = if use_aa_intermediate {
            FXAA_INTERMEDIATE_FORMAT
        } else {
            color_format
        };
        let composite_warm = if multisampled {
            self.composite_msaa
                .as_ref()
                .is_some_and(|c| c.get(composite_format, comp_key).is_some())
        } else {
            self.composite_1x
                .as_ref()
                .is_some_and(|c| c.get(composite_format, comp_key).is_some())
        };
        if !composite_warm {
            if compiled < max_pipelines {
                let comp = if multisampled {
                    self.composite_msaa
                        .get_or_insert_with(|| CompositePipelines::new(device, true))
                } else {
                    self.composite_1x
                        .get_or_insert_with(|| CompositePipelines::new(device, false))
                };
                let _ = comp.pipeline_for(device, composite_format, comp_key);
                compiled += 1;
            } else {
                remaining += 1;
            }
        }

        // 2. FXAA pipeline for `color_format`.
        if cfg.fxaa && !cfg.smaa.enabled && !self.fxaa_pipelines.contains_key(&color_format) {
            if compiled < max_pipelines {
                self.ensure_fxaa_pipeline(device, color_format);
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
                    let _ = slot.get_or_init(|| SsaoPipelines::new(device, multisampled));
                    compiled += 1;
                } else {
                    remaining += 1;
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
                    let _ = slot.get_or_init(|| VbgiPipelines::new(device, multisampled));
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
                let hdr_format = self.hdr_format();
                let _ = self.bloom_wide_prefilter_pipeline.get_or_init(|| {
                    bloom::wide_prefilter_pipeline(device, &self.bloom_bgl, hdr_format)
                });
                compiled += 1;
            } else {
                remaining += 1;
            }
        }

        // 6. Selection outline mask + overlay pipelines.
        if cfg.outline.enabled {
            let outline_warm = self.outline_mask_pipeline.get().is_some()
                && if multisampled {
                    self.outline_msaa
                        .as_ref()
                        .is_some_and(|o| o.has_format(color_format))
                } else {
                    self.outline_1x
                        .as_ref()
                        .is_some_and(|o| o.has_format(color_format))
                };
            if !outline_warm {
                if compiled < max_pipelines {
                    let _ = self
                        .outline_mask_pipeline
                        .get_or_init(|| OutlineMaskPipeline::new(device));
                    let overlay = if multisampled {
                        self.outline_msaa
                            .get_or_insert_with(|| OutlineOverlayPipelines::new(device, true))
                    } else {
                        self.outline_1x
                            .get_or_insert_with(|| OutlineOverlayPipelines::new(device, false))
                    };
                    overlay.ensure_format(device, color_format);
                    compiled += 1;
                } else {
                    remaining += 1;
                }
            }
        }

        // 7. Lazy opt-in HDR chain & AA stages.
        if cfg.contact_shadows.active() && self.lazy.occlusion.is_none() {
            if compiled < max_pipelines {
                self.lazy.occlusion = Some(Box::new(OcclusionStage::new(device)));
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
                let hdr_format = self.hdr_format();
                self.lazy
                    .radiance_cascades
                    .get_or_insert_with(|| Box::new(RadianceCascadesStage::new(device)))
                    .ensure_pipelines(device, multisampled, hdr_format);
                compiled += 1;
            } else {
                remaining += 1;
            }
        }
        #[cfg(feature = "postfx-extended")]
        if cfg.ssr.active() && self.lazy.ssr.is_none() {
            if compiled < max_pipelines {
                self.lazy.ssr = Some(Box::new(SsrStage::new(device)));
                compiled += 1;
            } else {
                remaining += 1;
            }
        }
        #[cfg(feature = "postfx-extended")]
        if cfg.light_shafts.active() && self.lazy.shafts.is_none() {
            if compiled < max_pipelines {
                self.lazy.shafts = Some(Box::new(ShaftStage::new(device)));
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
                self.lazy.froxel = Some(Box::new(FroxelStage::new(device)));
                compiled += 1;
            } else {
                remaining += 1;
            }
        }
        #[cfg(feature = "postfx-extended")]
        if cfg.bokeh.active() && self.lazy.bokeh.is_none() {
            if compiled < max_pipelines {
                self.lazy.bokeh = Some(Box::new(BokehStage::new(device)));
                compiled += 1;
            } else {
                remaining += 1;
            }
        }
        if cfg.taa.enabled && self.lazy.taa.is_none() {
            if compiled < max_pipelines {
                self.lazy.taa = Some(Box::new(TaaStage::new(device)));
                compiled += 1;
            } else {
                remaining += 1;
            }
        }
        #[cfg(feature = "postfx-extended")]
        if cfg.smaa.enabled && self.lazy.smaa.is_none() {
            if compiled < max_pipelines {
                self.lazy.smaa = Some(Box::new(SmaaStage::new(device)));
                compiled += 1;
            } else {
                remaining += 1;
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
}
