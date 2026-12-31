//! HDR post-processing chain planning, preparation, and encoding for [`EffectComposer`].

use relic_core::Camera;

#[cfg(feature = "aerial-perspective")]
use super::AERIAL_BIT;
#[cfg(feature = "volumetric-clouds")]
use super::CLOUDS_BIT;
#[cfg(feature = "weather-rain")]
use super::RAIN_BIT;
#[cfg(feature = "pbr-sss")]
use super::SSS_BIT;
#[cfg(feature = "volumetric-fog")]
use super::VOLUMETRIC_FOG_BIT;
#[cfg(feature = "postfx-extended")]
use super::{BOKEH_BIT, SHAFT_BIT, SSR_BIT};
use super::{EffectComposer, LazyStages, OCCLUSION_BIT, SDF_REFLECTIONS_BIT, TAA_BIT, TSR_BIT};
#[cfg(feature = "compute")]
use super::{FROXEL_BIT, RADIANCE_CASCADES_BIT};

use crate::post::PostProcessConfig;
use crate::post::color_hook::FedHook;
use crate::post::contact::OcclusionStage;
use crate::post::render_pass::RenderPassStage;
use crate::post::sdf_reflections::SdfReflectionsStage;
use crate::post::stage::StageCx;
use crate::post::taa_stage::TaaStage;
use crate::post::tsr_stage::TsrStage;

#[cfg(feature = "aerial-perspective")]
use crate::atmosphere_lut::{AerialPerspectiveSources, AerialPerspectiveStage};
#[cfg(feature = "postfx-extended")]
use crate::post::bokeh::BokehStage;
#[cfg(feature = "volumetric-clouds")]
use crate::post::clouds::{CloudStage, VolumetricCloudSources};
#[cfg(feature = "compute")]
use crate::post::froxel::FroxelStage;
#[cfg(feature = "volumetric-fog")]
use crate::post::froxel_fog::{FroxelFogPass, VolumetricFogSources};
#[cfg(feature = "compute")]
use crate::post::radiance_cascades::RadianceCascadesStage;
#[cfg(feature = "weather-rain")]
use crate::post::rain::RainStage;
#[cfg(feature = "postfx-extended")]
use crate::post::shafts::ShaftStage;
#[cfg(feature = "pbr-sss")]
use crate::post::sss::SssStage;

/// Active HDR chain stage selection for the current frame.
struct HdrChainPlan {
    occlusion: bool,
    contact: bool,
    run_ssao: bool,
    #[cfg(feature = "pbr-sss")]
    sss: bool,
    #[cfg(feature = "aerial-perspective")]
    aerial: bool,
    #[cfg(feature = "volumetric-clouds")]
    clouds: bool,
    #[cfg(feature = "compute")]
    rc: bool,
    #[cfg(feature = "postfx-extended")]
    ssr: bool,
    sdf_reflections: bool,
    #[cfg(feature = "postfx-extended")]
    shafts: bool,
    #[cfg(feature = "compute")]
    froxel: bool,
    #[cfg(feature = "volumetric-fog")]
    volumetric_fog: bool,
    #[cfg(feature = "weather-rain")]
    rain: bool,
    #[cfg(feature = "postfx-extended")]
    bokeh: bool,
    taa: bool,
    tsr: bool,
    mask: u16,
}

impl EffectComposer {
    /// Decides which HDR chain stages run this frame and allocates their targets and bind
    /// groups. Must run after SSAO attachments are settled and before bloom / composite bind
    /// groups are built, because both read [`LazyStages::tail`].
    pub(in crate::post) fn prepare_hdr_chain(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        camera: &Camera,
        run_ssao: bool,
    ) {
        let plan = self.plan_hdr_chain(run_ssao);
        release_inactive_hdr_stages(&mut self.lazy, &plan);

        // Only touch the depth view when a stage runs: the default config pays nothing here.
        let has_depth = plan.mask != 0 && self.hdr_target.depth_view().is_some();
        if !has_depth {
            if self.lazy.tail.take().is_some() {
                // Bloom and the composite fall back to the raw HDR scene color.
                self.attachments.bloom = None;
                self.attachments.composite_bg_dirty = true;
            }
            self.lazy.mask = 0;
            self.lazy.ao_folded = false;
            return;
        }

        let cfg = self.config;
        let rebuild =
            self.lazy.dirty || self.attachments.composite_bg_dirty || plan.mask != self.lazy.mask;
        let taa_output = self.taa_output_size();
        let taa_area = self.taa_input_area();
        let tsr_area = self.tsr_input_area();
        let hdr_format = self.hdr_format();
        let width = self.hdr_target.width();
        let height = self.hdr_target.height();
        let msaa = self.hdr_target.samples() > 1;
        let Some(depth) = self.hdr_target.depth_view() else {
            return;
        };

        // Temporarily move out `color_hook` so `StageCx` borrows it without cloning while stage
        // helpers borrow `&mut self.lazy`.
        let color_hook = self.lazy.color_hook.take();
        let cx = StageCx {
            device,
            queue,
            camera,
            width,
            height,
            taa_output,
            msaa,
            hdr_format,
            depth,
            sampler: &self.linear_sampler,
            rebuild,
            color_hook: color_hook.as_ref().map(FedHook::stage),
            timer: None,
        };

        let mut color = self.hdr_target.resolve_view().clone();
        color = prepare_occlusion_stage(&mut self.lazy, &self.attachments, &cx, &plan, color, &cfg);
        color = prepare_environment_stages(&mut self.lazy, &cx, &plan, color);
        color = prepare_lighting_stages(&mut self.lazy, &cx, &plan, color, &cfg);
        color = prepare_taa_and_passes(&mut self.lazy, &cx, &plan, color, &cfg, taa_area, tsr_area);
        self.lazy.color_hook = color_hook;

        if rebuild {
            // Bloom's first downsample and the composite read the chain's final color.
            self.lazy.tail = Some(color);
            self.attachments.bloom = None;
            self.attachments.composite_bg_dirty = true;
        } else if self.lazy.tail.as_ref() != Some(&color) {
            self.lazy.tail = Some(color);
        }
        self.lazy.mask = plan.mask;
        self.lazy.dirty = false;
        self.lazy.ao_folded = plan.occlusion && run_ssao;
    }

    fn plan_hdr_chain(&mut self, run_ssao: bool) -> HdrChainPlan {
        let cfg = self.config;
        let stamped = std::mem::take(&mut self.lazy.ssr_surface_stamped);
        let contact = cfg.contact_shadows.active() && self.lazy.light_dir.is_some();

        #[cfg(feature = "postfx-extended")]
        let has_surface = self.lazy.ssr.as_ref().is_some_and(|s| s.has_surface());
        #[cfg(not(feature = "postfx-extended"))]
        let has_surface = self
            .lazy
            .sdf_reflections
            .as_ref()
            .is_some_and(|s| s.has_fallback_surface());

        #[cfg(feature = "postfx-extended")]
        let ssr = cfg.ssr.active() && stamped && has_surface;
        #[cfg(not(feature = "postfx-extended"))]
        let ssr = false;

        let sdf_reflections = cfg.sdf_reflections.active() && stamped && has_surface;

        // Shafts need a light with a shadow map: a light that casts no shadow forms none.
        #[cfg(feature = "postfx-extended")]
        let shafts = cfg.light_shafts.active()
            && self
                .lazy
                .shaft_sources
                .as_ref()
                .is_some_and(|s| s.lights().any(cfg.light_shafts.spot_lights));
        #[cfg(not(feature = "postfx-extended"))]
        let shafts = false;

        #[cfg(feature = "volumetric-fog")]
        let volumetric_fog = self.lazy.volumetric_fog_sources.is_some();
        #[cfg(not(feature = "volumetric-fog"))]
        let volumetric_fog = false;
        let froxel = !volumetric_fog && self.froxel_fog_active();
        let rc = self.radiance_cascades_active();
        #[cfg(feature = "postfx-extended")]
        let bokeh = cfg.bokeh.active();
        #[cfg(not(feature = "postfx-extended"))]
        let bokeh = false;
        let tsr = cfg.tsr.enabled;
        let taa = cfg.taa.enabled && !tsr;
        #[cfg(feature = "volumetric-clouds")]
        let clouds = self.lazy.cloud_sources.is_some();
        #[cfg(not(feature = "volumetric-clouds"))]
        let clouds = false;
        #[cfg(feature = "aerial-perspective")]
        let aerial = self.lazy.aerial_sources.is_some();
        #[cfg(not(feature = "aerial-perspective"))]
        let aerial = false;
        #[cfg(feature = "pbr-sss")]
        let sss = cfg.subsurface_active();
        #[cfg(not(feature = "pbr-sss"))]
        let sss = false;
        #[cfg(feature = "weather-rain")]
        let rain = cfg.rain_active();
        #[cfg(not(feature = "weather-rain"))]
        let rain = false;

        let pass_bits = self.refresh_render_passes();
        let bent_gtso = run_ssao && cfg.ssao.bent_normals_active();
        let hdr_reader = sss
            || aerial
            || clouds
            || rc
            || ssr
            || sdf_reflections
            || shafts
            || froxel
            || volumetric_fog
            || rain
            || bokeh
            || taa
            || tsr
            || pass_bits != 0;
        // Ambient occlusion (or GTSO + bent-normal IBL steering) is folded into the HDR color
        // before subsurface scattering, aerial perspective, and any stage that reads HDR color.
        let occlusion = contact || bent_gtso || (run_ssao && hdr_reader);

        let mask = (u16::from(occlusion) * OCCLUSION_BIT)
            | (u16::from(sdf_reflections) * SDF_REFLECTIONS_BIT)
            | pass_bits
            | (u16::from(taa) * TAA_BIT)
            | (u16::from(tsr) * TSR_BIT);
        #[cfg(feature = "pbr-sss")]
        let mask = mask | (u16::from(sss) * SSS_BIT);
        #[cfg(feature = "aerial-perspective")]
        let mask = mask | (u16::from(aerial) * AERIAL_BIT);
        #[cfg(feature = "volumetric-clouds")]
        let mask = mask | (u16::from(clouds) * CLOUDS_BIT);
        #[cfg(feature = "compute")]
        let mask =
            mask | (u16::from(rc) * RADIANCE_CASCADES_BIT) | (u16::from(froxel) * FROXEL_BIT);
        #[cfg(feature = "postfx-extended")]
        let mask = mask
            | (u16::from(ssr) * SSR_BIT)
            | (u16::from(shafts) * SHAFT_BIT)
            | (u16::from(bokeh) * BOKEH_BIT);
        #[cfg(feature = "weather-rain")]
        let mask = mask | (u16::from(rain) * RAIN_BIT);
        #[cfg(feature = "volumetric-fog")]
        let mask = mask | (u16::from(volumetric_fog) * VOLUMETRIC_FOG_BIT);

        HdrChainPlan {
            occlusion,
            contact,
            run_ssao,
            #[cfg(feature = "pbr-sss")]
            sss,
            #[cfg(feature = "aerial-perspective")]
            aerial,
            #[cfg(feature = "volumetric-clouds")]
            clouds,
            #[cfg(feature = "compute")]
            rc,
            #[cfg(feature = "postfx-extended")]
            ssr,
            sdf_reflections,
            #[cfg(feature = "postfx-extended")]
            shafts,
            #[cfg(feature = "compute")]
            froxel,
            #[cfg(feature = "volumetric-fog")]
            volumetric_fog,
            #[cfg(feature = "weather-rain")]
            rain,
            #[cfg(feature = "postfx-extended")]
            bokeh,
            taa,
            tsr,
            mask,
        }
    }

    /// Records the HDR chain stages chosen by [`Self::prepare_hdr_chain`].
    pub(in crate::post) fn encode_hdr_chain(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        mut belt: Option<&mut crate::upload::StagingBelt>,
        camera: &Camera,
    ) {
        let mask = self.lazy.mask;
        // The sources belong to this frame only: dropping them here keeps a composer that is no
        // longer fed from holding the shadow atlas or marching another frame's lights.
        let shaft_sources = self.lazy.shaft_sources.take();
        #[cfg(not(feature = "postfx-extended"))]
        let _ = shaft_sources;
        let froxel_sources = self.lazy.froxel_sources.take();
        #[cfg(not(feature = "compute"))]
        let _ = froxel_sources;
        #[cfg(feature = "volumetric-clouds")]
        let cloud_sources = self.lazy.cloud_sources.take();
        #[cfg(feature = "aerial-perspective")]
        let aerial_sources = self.lazy.aerial_sources.take();
        #[cfg(feature = "volumetric-fog")]
        let volumetric_fog_sources = {
            self.lazy.volumetric_fog_wanted = false;
            self.lazy.volumetric_fog_sources.take()
        };
        let occlusion_ibl = self.lazy.occlusion_ibl.take();
        let Some(depth) = self.hdr_target.depth_view().filter(|_| mask != 0) else {
            return;
        };

        let color_hook = self.lazy.color_hook.take();
        let cx = StageCx {
            device,
            queue,
            camera,
            width: self.hdr_target.width(),
            height: self.hdr_target.height(),
            taa_output: self.taa_output_size(),
            msaa: self.hdr_target.samples() > 1,
            hdr_format: self.hdr_format(),
            depth,
            sampler: &self.linear_sampler,
            rebuild: false,
            color_hook: color_hook.as_ref().map(FedHook::stage),
            timer: self.pass_timer.as_ref(),
        };

        let cfg = &self.config;
        if mask & OCCLUSION_BIT != 0
            && let Some(stage) = &self.lazy.occlusion
        {
            stage.encode(
                &cx,
                encoder,
                belt.as_deref_mut(),
                &cfg.contact_shadows,
                self.lazy.light_dir,
                occlusion_ibl.as_ref(),
                self.lazy.ao_folded,
                &cfg.ssao,
            );
        }

        encode_environment_stages(
            &mut self.lazy,
            &cx,
            mask,
            encoder,
            belt.as_deref_mut(),
            cfg,
            #[cfg(feature = "aerial-perspective")]
            aerial_sources.as_ref(),
            #[cfg(feature = "volumetric-clouds")]
            cloud_sources.as_ref(),
        );
        encode_lighting_stages(
            &mut self.lazy,
            &cx,
            mask,
            encoder,
            belt.as_deref_mut(),
            cfg,
            #[cfg(feature = "postfx-extended")]
            shaft_sources.as_ref(),
            #[cfg(feature = "compute")]
            froxel_sources.as_ref(),
            #[cfg(feature = "volumetric-fog")]
            volumetric_fog_sources.as_ref(),
        );

        let passes = &mut self.lazy.passes;
        passes.encode(
            RenderPassStage::BeforeTaa,
            &cx,
            encoder,
            belt.as_deref_mut(),
        );
        if mask & TAA_BIT != 0
            && let Some(stage) = &mut self.lazy.taa
        {
            stage.encode(&cx, encoder, belt.as_deref_mut());
        }
        if mask & TSR_BIT != 0
            && let Some(stage) = &mut self.lazy.tsr
        {
            stage.encode(&cx, encoder, belt.as_deref_mut());
        }
        passes.encode(RenderPassStage::BeforeBloom, &cx, encoder, belt);
        self.lazy.color_hook = color_hook;
    }
}

fn release_if_inactive<T>(active: bool, slot: &mut Option<Box<T>>, release: impl FnOnce(&mut T)) {
    if !active && let Some(stage) = slot {
        release(stage);
    }
}

fn release_inactive_hdr_stages(lazy: &mut LazyStages, plan: &HdrChainPlan) {
    release_if_inactive(plan.occlusion, &mut lazy.occlusion, |s| s.release());
    #[cfg(feature = "pbr-sss")]
    release_if_inactive(plan.sss, &mut lazy.sss, |s| s.release());
    #[cfg(feature = "aerial-perspective")]
    release_if_inactive(plan.aerial, &mut lazy.aerial, |s| s.release());
    #[cfg(feature = "volumetric-clouds")]
    release_if_inactive(plan.clouds, &mut lazy.clouds, |s| s.release());
    #[cfg(feature = "compute")]
    {
        release_if_inactive(plan.rc, &mut lazy.radiance_cascades, |s| s.release());
        release_if_inactive(plan.froxel, &mut lazy.froxel, |s| s.release());
    }
    #[cfg(feature = "volumetric-fog")]
    release_if_inactive(plan.volumetric_fog, &mut lazy.froxel_fog, |s| s.release());
    #[cfg(feature = "postfx-extended")]
    {
        if !plan.ssr {
            if plan.sdf_reflections {
                if let Some(ssr) = &mut lazy.ssr {
                    ssr.release_trace_targets();
                }
            } else if let Some(ssr) = &mut lazy.ssr {
                ssr.release();
            }
        }
        release_if_inactive(plan.shafts, &mut lazy.shafts, |s| s.release());
        release_if_inactive(plan.bokeh, &mut lazy.bokeh, |s| s.release());
    }
    release_if_inactive(plan.sdf_reflections, &mut lazy.sdf_reflections, |s| {
        s.release()
    });
    #[cfg(feature = "weather-rain")]
    release_if_inactive(plan.rain, &mut lazy.rain, |s| s.release());
    release_if_inactive(plan.taa, &mut lazy.taa, |s| s.release());
    release_if_inactive(plan.tsr, &mut lazy.tsr, |s| s.release());
}

fn prepare_occlusion_stage(
    lazy: &mut LazyStages,
    attachments: &crate::post::PostAttachments,
    cx: &StageCx<'_>,
    plan: &HdrChainPlan,
    color: wgpu::TextureView,
    cfg: &PostProcessConfig,
) -> wgpu::TextureView {
    if !plan.occlusion {
        return color;
    }
    let (ao, ao_norm) = if let Some(v) = &attachments.vbgi {
        (&v.gi_view, &v.norm_view)
    } else if let Some(s) = &attachments.ssao {
        (&s.ao_blur_view, &s.ao_raw_view)
    } else {
        (&attachments.dummy_ao_view, &attachments.dummy_ao_view)
    };
    lazy.occlusion
        .get_or_insert_with(|| Box::new(OcclusionStage::new(cx.device)))
        .prepare(
            cx,
            &color,
            ao,
            ao_norm,
            lazy.occlusion_ibl.as_ref(),
            plan.contact,
            plan.run_ssao,
            &cfg.ssao,
        )
}

fn prepare_environment_stages(
    lazy: &mut LazyStages,
    cx: &StageCx<'_>,
    plan: &HdrChainPlan,
    color: wgpu::TextureView,
) -> wgpu::TextureView {
    #[cfg(not(any(
        feature = "pbr-sss",
        feature = "aerial-perspective",
        feature = "volumetric-clouds"
    )))]
    let _ = (lazy, cx, plan);

    #[cfg(feature = "pbr-sss")]
    let color = if plan.sss {
        lazy.sss
            .get_or_insert_with(|| Box::new(SssStage::new(cx.device)))
            .prepare(cx, &color)
    } else {
        color
    };
    #[cfg(feature = "aerial-perspective")]
    let color = if plan.aerial
        && let Some(sources) = &lazy.aerial_sources
    {
        lazy.aerial
            .get_or_insert_with(|| Box::new(AerialPerspectiveStage::new(cx.device)))
            .prepare(cx, &color, sources)
    } else {
        color
    };
    #[cfg(feature = "volumetric-clouds")]
    let color = if plan.clouds {
        let sources = lazy.cloud_sources.as_ref();
        lazy.clouds
            .get_or_insert_with(|| Box::new(CloudStage::new(cx.device)))
            .prepare(cx, &color, sources)
    } else {
        color
    };
    color
}

fn prepare_lighting_stages(
    lazy: &mut LazyStages,
    cx: &StageCx<'_>,
    plan: &HdrChainPlan,
    color: wgpu::TextureView,
    cfg: &PostProcessConfig,
) -> wgpu::TextureView {
    #[cfg(not(any(
        feature = "compute",
        feature = "postfx-extended",
        feature = "weather-rain",
        feature = "volumetric-fog"
    )))]
    let _ = (lazy, cx, plan, cfg);

    #[cfg(feature = "compute")]
    let color = if plan.rc
        && let Some(rc_cfg) = &cfg.radiance_cascades
    {
        lazy.radiance_cascades
            .get_or_insert_with(|| Box::new(RadianceCascadesStage::new(cx.device)))
            .prepare(cx, &color, rc_cfg)
    } else {
        color
    };
    let pre_ssr_color = color.clone();
    #[cfg(feature = "postfx-extended")]
    let color = if plan.ssr {
        let taa_motion = if plan.tsr {
            lazy.tsr
                .as_ref()
                .and_then(|t| t.motion_views())
                .map(|(v, d, _)| (v, d))
        } else {
            lazy.taa
                .as_ref()
                .and_then(|t| t.motion_views())
                .map(|(v, d, _)| (v, d))
        };
        if let Some(stage) = &mut lazy.ssr
            && let Some(out) = stage.prepare(cx, &color, cfg.ssr.temporal, taa_motion)
        {
            out
        } else {
            color
        }
    } else {
        color
    };
    let color = if plan.sdf_reflections {
        let taa_motion = if plan.tsr {
            lazy.tsr
                .as_ref()
                .and_then(|t| t.motion_views())
                .map(|(v, d, _)| (v, d))
        } else {
            lazy.taa
                .as_ref()
                .and_then(|t| t.motion_views())
                .map(|(v, d, _)| (v, d))
        };
        #[cfg(feature = "postfx-extended")]
        let (surface_views, ssr_views) = match lazy.ssr.as_ref() {
            Some(ssr) => (
                ssr.surface_views(),
                if plan.ssr {
                    ssr.current_output_views(cfg.ssr.temporal)
                } else {
                    None
                },
            ),
            None => (None, None),
        };
        #[cfg(not(feature = "postfx-extended"))]
        let (surface_views, ssr_views) = (None, None);
        let hook = cx.hook_binding();
        lazy.sdf_reflections
            .get_or_insert_with(|| Box::new(SdfReflectionsStage::new(cx.device, hook)))
            .prepare(
                cx,
                &color,
                &pre_ssr_color,
                surface_views,
                ssr_views,
                cfg.sdf_reflections.temporal,
                taa_motion,
            )
            .unwrap_or(color)
    } else {
        color
    };
    #[cfg(feature = "volumetric-clouds")]
    let cloud_shadow = if plan.clouds {
        lazy.clouds
            .as_ref()
            .and_then(|c| c.shadow_binding())
            .cloned()
    } else {
        None
    };
    #[cfg(all(
        not(feature = "volumetric-clouds"),
        any(feature = "postfx-extended", feature = "volumetric-fog")
    ))]
    let cloud_shadow: Option<crate::post::cloud_shadow::CloudShadowBinding> = None;
    #[cfg(all(
        feature = "volumetric-clouds",
        not(any(feature = "postfx-extended", feature = "volumetric-fog"))
    ))]
    let _ = &cloud_shadow;

    #[cfg(feature = "postfx-extended")]
    let color = if plan.shafts
        && let Some(sources) = &lazy.shaft_sources
    {
        lazy.shafts
            .get_or_insert_with(|| {
                let _trace = crate::perf_trace::scope(
                    crate::perf_trace::TraceCategory::PipelineCompile,
                    "post-shafts",
                );
                Box::new(ShaftStage::new(cx.device))
            })
            .prepare(
                cx,
                &color,
                sources,
                cfg.light_shafts.temporal,
                cloud_shadow.as_ref(),
            )
    } else {
        color
    };
    #[cfg(feature = "compute")]
    let color = if plan.froxel {
        let froxel_sources = lazy.froxel_sources.as_ref();
        lazy.froxel
            .get_or_insert_with(|| Box::new(FroxelStage::new(cx.device)))
            .prepare(cx, &color, froxel_sources)
    } else {
        color
    };
    #[cfg(feature = "volumetric-fog")]
    let color = if plan.volumetric_fog
        && let Some(sources) = &lazy.volumetric_fog_sources
    {
        lazy.froxel_fog
            .get_or_insert_with(|| Box::new(FroxelFogPass::new(cx.device)))
            .prepare(cx, &color, sources, cloud_shadow.as_ref())
    } else {
        color
    };
    #[cfg(feature = "weather-rain")]
    let color = if plan.rain {
        lazy.rain
            .get_or_insert_with(|| Box::new(RainStage::new(cx.device)))
            .prepare(cx, &color)
    } else {
        color
    };
    #[cfg(feature = "postfx-extended")]
    let color = if plan.bokeh {
        lazy.bokeh
            .get_or_insert_with(|| {
                let _trace = crate::perf_trace::scope(
                    crate::perf_trace::TraceCategory::PipelineCompile,
                    "post-bokeh",
                );
                Box::new(BokehStage::new(cx.device))
            })
            .prepare(cx, &color)
    } else {
        color
    };
    color
}

fn prepare_taa_and_passes(
    lazy: &mut LazyStages,
    cx: &StageCx<'_>,
    plan: &HdrChainPlan,
    mut color: wgpu::TextureView,
    cfg: &PostProcessConfig,
    taa_area: f32,
    tsr_area: f32,
) -> wgpu::TextureView {
    color = lazy.passes.prepare(RenderPassStage::BeforeTaa, cx, color);
    if plan.tsr {
        color = lazy
            .tsr
            .get_or_insert_with(|| {
                let _trace = crate::perf_trace::scope(
                    crate::perf_trace::TraceCategory::PipelineCompile,
                    "post-tsr",
                );
                Box::new(TsrStage::new(cx.device))
            })
            .prepare(cx, &color, cfg, tsr_area);
    } else if plan.taa {
        // After everything of the engine that writes HDR color, so that all of it is
        // accumulated and bloom and tone mapping see the active ping-pong output slot.
        color = lazy
            .taa
            .get_or_insert_with(|| {
                let _trace = crate::perf_trace::scope(
                    crate::perf_trace::TraceCategory::PipelineCompile,
                    "post-taa",
                );
                Box::new(TaaStage::new(cx.device))
            })
            .prepare(cx, &color, cfg, taa_area);
    }
    lazy.passes.prepare(RenderPassStage::BeforeBloom, cx, color)
}

fn encode_environment_stages(
    lazy: &mut LazyStages,
    cx: &StageCx<'_>,
    mask: u16,
    encoder: &mut wgpu::CommandEncoder,
    mut belt: Option<&mut crate::upload::StagingBelt>,
    cfg: &PostProcessConfig,
    #[cfg(feature = "aerial-perspective")] aerial_sources: Option<&AerialPerspectiveSources>,
    #[cfg(feature = "volumetric-clouds")] cloud_sources: Option<&VolumetricCloudSources>,
) {
    #[cfg(not(any(feature = "pbr-sss", feature = "aerial-perspective")))]
    let _ = (&mut belt, cfg);
    #[cfg(not(any(
        feature = "pbr-sss",
        feature = "aerial-perspective",
        feature = "volumetric-clouds"
    )))]
    let _ = (lazy, cx, mask, encoder);

    #[cfg(feature = "pbr-sss")]
    if mask & SSS_BIT != 0
        && let Some(stage) = &lazy.sss
    {
        stage.encode(cx, encoder, belt.as_deref_mut(), &cfg.subsurface);
    }
    #[cfg(feature = "aerial-perspective")]
    if mask & AERIAL_BIT != 0
        && let (Some(stage), Some(sources)) = (&lazy.aerial, aerial_sources)
    {
        stage.encode(cx, encoder, belt.as_deref_mut(), sources);
    }
    #[cfg(feature = "volumetric-clouds")]
    if mask & CLOUDS_BIT != 0
        && let (Some(stage), Some(sources)) = (&mut lazy.clouds, cloud_sources)
    {
        stage.encode(cx, encoder, belt, sources);
    }
}

fn encode_lighting_stages(
    lazy: &mut LazyStages,
    cx: &StageCx<'_>,
    mask: u16,
    encoder: &mut wgpu::CommandEncoder,
    mut belt: Option<&mut crate::upload::StagingBelt>,
    cfg: &PostProcessConfig,
    #[cfg(feature = "postfx-extended")] shaft_sources: Option<
        &crate::post::shafts::LightShaftSources,
    >,
    #[cfg(feature = "compute")] froxel_sources: Option<&crate::post::froxel::FroxelFogSources>,
    #[cfg(feature = "volumetric-fog")] volumetric_fog_sources: Option<&VolumetricFogSources>,
) {
    #[cfg(not(any(
        feature = "compute",
        feature = "postfx-extended",
        feature = "weather-rain",
        feature = "volumetric-fog"
    )))]
    let _ = (lazy, cx, mask, encoder, &mut belt, cfg);

    #[cfg(feature = "compute")]
    if mask & RADIANCE_CASCADES_BIT != 0
        && let (Some(stage), Some(rc_cfg)) = (&mut lazy.radiance_cascades, &cfg.radiance_cascades)
    {
        stage.encode(cx, encoder, belt.as_deref_mut(), rc_cfg);
    }
    #[cfg(feature = "postfx-extended")]
    if mask & SSR_BIT != 0 {
        let velocity_stamped = if mask & TSR_BIT != 0 {
            lazy.tsr
                .as_ref()
                .and_then(|t| t.motion_views())
                .is_some_and(|(_, _, stamped)| stamped)
        } else {
            lazy.taa
                .as_ref()
                .and_then(|t| t.motion_views())
                .is_some_and(|(_, _, stamped)| stamped)
        };
        if let Some(stage) = &mut lazy.ssr {
            stage.encode(cx, encoder, belt.as_deref_mut(), &cfg.ssr, velocity_stamped);
        }
    }
    if mask & SDF_REFLECTIONS_BIT != 0 {
        let velocity_stamped = if mask & TSR_BIT != 0 {
            lazy.tsr
                .as_ref()
                .and_then(|t| t.motion_views())
                .is_some_and(|(_, _, stamped)| stamped)
        } else {
            lazy.taa
                .as_ref()
                .and_then(|t| t.motion_views())
                .is_some_and(|(_, _, stamped)| stamped)
        };
        #[cfg(feature = "postfx-extended")]
        let ssr_params = (mask & SSR_BIT != 0)
            .then_some((cfg.ssr.max_roughness.clamp(1e-3, 1.0), cfg.ssr.thickness));
        #[cfg(not(feature = "postfx-extended"))]
        let ssr_params = None;
        if let Some(stage) = &mut lazy.sdf_reflections {
            stage.encode(
                cx,
                encoder,
                belt.as_deref_mut(),
                &cfg.sdf_reflections,
                ssr_params,
                velocity_stamped,
            );
        }
    }
    #[cfg(feature = "volumetric-clouds")]
    let cloud_shadow = if mask & CLOUDS_BIT != 0 {
        lazy.clouds
            .as_ref()
            .and_then(|c| c.shadow_binding())
            .cloned()
    } else {
        None
    };
    #[cfg(all(
        not(feature = "volumetric-clouds"),
        any(feature = "postfx-extended", feature = "volumetric-fog")
    ))]
    let cloud_shadow: Option<crate::post::cloud_shadow::CloudShadowBinding> = None;
    #[cfg(all(
        feature = "volumetric-clouds",
        not(any(feature = "postfx-extended", feature = "volumetric-fog"))
    ))]
    let _ = &cloud_shadow;

    #[cfg(feature = "postfx-extended")]
    if mask & SHAFT_BIT != 0
        && let (Some(stage), Some(sources)) = (&mut lazy.shafts, shaft_sources)
    {
        stage.encode(
            cx,
            encoder,
            belt.as_deref_mut(),
            &cfg.light_shafts,
            sources,
            cloud_shadow.as_ref(),
        );
    }
    #[cfg(feature = "compute")]
    if mask & FROXEL_BIT != 0
        && let (Some(stage), Some(froxel_cfg)) = (&mut lazy.froxel, &cfg.froxel_fog)
    {
        stage.encode(cx, encoder, belt.as_deref_mut(), froxel_cfg, froxel_sources);
    }
    #[cfg(feature = "volumetric-fog")]
    if mask & VOLUMETRIC_FOG_BIT != 0
        && let (Some(stage), Some(sources)) = (&mut lazy.froxel_fog, volumetric_fog_sources)
    {
        stage.encode(
            cx,
            encoder,
            belt.as_deref_mut(),
            sources,
            cloud_shadow.as_ref(),
        );
    }
    #[cfg(feature = "weather-rain")]
    if mask & RAIN_BIT != 0
        && let Some(stage) = &lazy.rain
    {
        stage.encode(cx, encoder, belt.as_deref_mut(), &cfg.rain);
    }
    #[cfg(feature = "postfx-extended")]
    if mask & BOKEH_BIT != 0
        && let Some(stage) = &lazy.bokeh
    {
        stage.encode(cx, encoder, belt, &cfg.bokeh);
    }
}
