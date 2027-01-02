//! Pipeline compilation tasks and installation for staged scene pre-warming ([`super::warm`]).

use std::sync::Arc;

use super::Renderer;
#[cfg(feature = "atmosphere")]
use super::atmosphere::{AtmosphereIblBaker, AtmosphereSkyPass, AtmosphereState};
use crate::background_compile::{BackgroundCompiler, JobKey};
use crate::mesh::{MeshColorMode, MeshPipelineKey, SharedMeshPipelines};
use crate::parallel_compile::run_parallel;
use crate::shadow::ShadowPass;

pub(super) enum WarmPipelineTask {
    Depth(bool),
    Mesh(MeshPipelineKey, MeshColorMode),
    Points(crate::points::PointsPipelineKey),
    Sprites,
    Lines {
        has_fog: bool,
        has_probe: bool,
        variants: Vec<(crate::line::LineBlend, bool)>,
    },
    Skybox,
    #[cfg(feature = "water")]
    Water,
    #[cfg(feature = "water-ripples")]
    WaterRippleSim,
    ShadowPass,
    #[cfg(feature = "atmosphere")]
    AtmosphereSky,
    #[cfg(feature = "atmosphere")]
    AtmosphereIblBaker,
    #[cfg(feature = "xr")]
    HiddenAreaMask,
    #[cfg(feature = "xr")]
    SpaceWarpMultiviewStatic,
    #[cfg(feature = "xr")]
    SpaceWarpMultiviewDynamic,
    #[cfg(feature = "xr")]
    SpaceWarpMultiviewSky,
}

enum WarmPipelineResult {
    None,
    Sprites(Box<crate::sprite::SpritePass>),
    Lines(Box<crate::line::LinePass>),
    Skybox(Box<crate::ibl::SkyboxPass>),
    #[cfg(feature = "water")]
    Water(Box<crate::water::WaterPass>),
    #[cfg(feature = "water-ripples")]
    WaterRippleSim(crate::water::ripples::WaterRippleSimPass),
    ShadowPass(Box<ShadowPass>),
    #[cfg(feature = "atmosphere")]
    AtmosphereSky(AtmosphereSkyPass),
    #[cfg(feature = "atmosphere")]
    AtmosphereIblBaker(AtmosphereIblBaker),
    #[cfg(feature = "xr")]
    HiddenAreaMask(Box<crate::xr::HiddenMaskPipeline>),
    #[cfg(feature = "xr")]
    SpaceWarpMultiviewStatic([wgpu::RenderPipeline; 2]),
    #[cfg(feature = "xr")]
    SpaceWarpMultiviewDynamic([wgpu::RenderPipeline; 2]),
    #[cfg(feature = "xr")]
    SpaceWarpMultiviewSky(wgpu::RenderPipeline),
}

struct WarmCompileContext<'a> {
    device: &'a wgpu::Device,
    pipeline_cache: Option<&'a wgpu::PipelineCache>,
    mesh_shared: &'a SharedMeshPipelines,
    points_pass: Option<&'a crate::PointsPass>,
    color_hook: Option<&'a crate::color_hook::ColorHookBinding>,
    formats: crate::TargetFormats,
    multiview_mask: Option<std::num::NonZeroU32>,
    #[cfg(feature = "atmosphere")]
    ibl_cache: &'a std::sync::OnceLock<crate::ibl::IblCache>,
    #[cfg(feature = "xr")]
    sw_layout: Option<&'a wgpu::PipelineLayout>,
}

impl WarmCompileContext<'_> {
    fn compile(&self, task: WarmPipelineTask) -> WarmPipelineResult {
        match task {
            WarmPipelineTask::Depth(double_sided) => {
                let _ = self.mesh_shared.depth_pipeline(double_sided);
                WarmPipelineResult::None
            }
            WarmPipelineTask::Mesh(key, mode) => {
                let _ = self.mesh_shared.pipeline_for_mode(key, mode);
                WarmPipelineResult::None
            }
            WarmPipelineTask::Points(key) => {
                if let Some(p) = self.points_pass {
                    p.warm_pipeline(key);
                }
                WarmPipelineResult::None
            }
            WarmPipelineTask::Sprites => {
                WarmPipelineResult::Sprites(Box::new(crate::sprite::SpritePass::with_hook(
                    self.device,
                    self.formats,
                    256,
                    self.color_hook,
                )))
            }
            WarmPipelineTask::Lines {
                has_fog,
                has_probe,
                variants,
            } => {
                let pass = crate::line::LinePass::with_hook(
                    self.device,
                    self.formats,
                    4096,
                    self.color_hook,
                );
                for (blend, depth_write) in variants {
                    pass.warm_pipeline(has_fog, false, blend, depth_write);
                    if has_probe {
                        pass.warm_pipeline(has_fog, true, blend, depth_write);
                    }
                }
                WarmPipelineResult::Lines(Box::new(pass))
            }
            WarmPipelineTask::Skybox => {
                WarmPipelineResult::Skybox(Box::new(crate::ibl::SkyboxPass::new_with_multiview(
                    self.device,
                    self.formats,
                    self.multiview_mask,
                    self.color_hook,
                )))
            }
            #[cfg(feature = "water")]
            WarmPipelineTask::Water => {
                WarmPipelineResult::Water(Box::new(super::water::WaterState::build_pass(
                    self.device,
                    self.formats,
                    self.multiview_mask,
                    self.color_hook,
                )))
            }
            #[cfg(feature = "water-ripples")]
            WarmPipelineTask::WaterRippleSim => WarmPipelineResult::WaterRippleSim(
                super::water::WaterState::build_ripple_sim(self.device),
            ),
            WarmPipelineTask::ShadowPass => WarmPipelineResult::ShadowPass(Box::new(
                ShadowPass::with_cache(self.device, self.pipeline_cache),
            )),
            #[cfg(feature = "atmosphere")]
            WarmPipelineTask::AtmosphereSky => {
                WarmPipelineResult::AtmosphereSky(AtmosphereState::build_sky(
                    self.device,
                    self.formats,
                    self.multiview_mask,
                    self.color_hook,
                ))
            }
            #[cfg(feature = "atmosphere")]
            WarmPipelineTask::AtmosphereIblBaker => {
                let cache = self
                    .ibl_cache
                    .get_or_init(|| crate::ibl::IblCache::new(self.device));
                WarmPipelineResult::AtmosphereIblBaker(AtmosphereState::build_ibl_baker(
                    self.device,
                    cache,
                ))
            }
            #[cfg(feature = "xr")]
            WarmPipelineTask::HiddenAreaMask => WarmPipelineResult::HiddenAreaMask(Box::new(
                crate::xr::HiddenAreaMaskState::build_pipeline(
                    self.device,
                    self.formats,
                    self.multiview_mask,
                ),
            )),
            #[cfg(feature = "xr")]
            WarmPipelineTask::SpaceWarpMultiviewStatic => match self.sw_layout {
                Some(layout) => WarmPipelineResult::SpaceWarpMultiviewStatic(
                    crate::xr::SpaceWarpMotionState::build_multiview_static(self.device, layout),
                ),
                None => WarmPipelineResult::None,
            },
            #[cfg(feature = "xr")]
            WarmPipelineTask::SpaceWarpMultiviewDynamic => match self.sw_layout {
                Some(layout) => WarmPipelineResult::SpaceWarpMultiviewDynamic(
                    crate::xr::SpaceWarpMotionState::build_multiview_dynamic(self.device, layout),
                ),
                None => WarmPipelineResult::None,
            },
            #[cfg(feature = "xr")]
            WarmPipelineTask::SpaceWarpMultiviewSky => match self.sw_layout {
                Some(layout) => WarmPipelineResult::SpaceWarpMultiviewSky(
                    crate::xr::SpaceWarpMotionState::build_multiview_sky(self.device, layout),
                ),
                None => WarmPipelineResult::None,
            },
        }
    }
}

impl Renderer {
    /// Lets threads of their own compile what [`Self::warm_scene`] starts within a limited budget, so
    /// that a shader which takes the driver seconds does not hold up a frame. Off by default.
    ///
    /// A frame that needs a pipeline which is not done waits for it, as it would without the threads.
    /// Nothing changes where there are no threads (`wasm32`).
    pub fn set_background_compilation(&mut self, on: bool) {
        if !on {
            self.background_compiler = None;
        } else if self.background_compiler.is_none() {
            self.background_compiler = BackgroundCompiler::new();
        }
    }

    /// The compile threads' name for the mesh pipeline in `slot`.
    fn mesh_job(&self, slot: usize) -> JobKey {
        JobKey::Mesh {
            cache: Arc::as_ptr(&self.mesh_shared).addr(),
            slot,
        }
    }

    /// Whether the compile threads have the mesh pipeline in `slot`.
    pub(super) fn is_compiling(&self, slot: usize) -> bool {
        (self.background_compiler.as_ref())
            .is_some_and(|threads| threads.is_pending(self.mesh_job(slot)))
    }

    /// Hands the mesh pipelines among `tasks` to the compile threads and leaves the others.
    pub(super) fn start_mesh_tasks(&self, tasks: &mut Vec<WarmPipelineTask>) {
        let Some(threads) = &self.background_compiler else {
            return;
        };
        tasks.retain(|task| {
            let shared = self.mesh_shared.clone();
            match *task {
                WarmPipelineTask::Depth(double_sided) => {
                    let slot = SharedMeshPipelines::depth_pipeline_slot(double_sided);
                    threads.submit(self.mesh_job(slot), move || {
                        shared.depth_pipeline(double_sided);
                    });
                }
                WarmPipelineTask::Mesh(key, mode) => {
                    let slot = shared.pipeline_slot_for_mode(key, mode);
                    threads.submit(self.mesh_job(slot), move || {
                        shared.pipeline_for_mode(key, mode);
                    });
                }
                _ => return true,
            }
            false
        });
    }

    pub(super) fn compile_and_install_warm_tasks(
        &mut self,
        device: &wgpu::Device,
        parallel: bool,
        #[cfg(feature = "xr")] sw_layout: Option<&wgpu::PipelineLayout>,
        tasks: Vec<WarmPipelineTask>,
    ) {
        if tasks.is_empty() {
            return;
        }
        let ctx = WarmCompileContext {
            device,
            pipeline_cache: self.pipeline_cache.as_wgpu(),
            mesh_shared: &self.mesh_shared,
            points_pass: self.points.as_ref(),
            color_hook: self.color_hook.as_ref(),
            formats: self.formats,
            multiview_mask: self.multiview_mask,
            #[cfg(feature = "atmosphere")]
            ibl_cache: &self.ibl_cache,
            #[cfg(feature = "xr")]
            sw_layout,
        };
        let results = if parallel {
            run_parallel(tasks, |task| ctx.compile(task))
        } else {
            tasks.into_iter().map(|task| ctx.compile(task)).collect()
        };
        for result in results {
            self.install_warm_pipeline_result(result);
        }
    }

    fn install_warm_pipeline_result(&mut self, result: WarmPipelineResult) {
        match result {
            WarmPipelineResult::None => {}
            WarmPipelineResult::Sprites(pass) => self.sprites = Some(*pass),
            WarmPipelineResult::Lines(pass) => self.lines = Some(*pass),
            WarmPipelineResult::Skybox(pass) => self.skybox = Some(*pass),
            #[cfg(feature = "water")]
            WarmPipelineResult::Water(pass) => self.offscreen.water.install_pass(*pass),
            #[cfg(feature = "water-ripples")]
            WarmPipelineResult::WaterRippleSim(pass) => {
                self.offscreen.water.install_ripple_sim(pass);
            }
            WarmPipelineResult::ShadowPass(pass) => self.shadow_pass = Some(*pass),
            #[cfg(feature = "atmosphere")]
            WarmPipelineResult::AtmosphereSky(pass) => self.atmosphere.install_sky(pass),
            #[cfg(feature = "atmosphere")]
            WarmPipelineResult::AtmosphereIblBaker(baker) => {
                self.atmosphere.install_ibl_baker(baker);
            }
            #[cfg(feature = "xr")]
            WarmPipelineResult::HiddenAreaMask(pipe) => {
                self.hidden_area_mask.install_pipeline(*pipe);
            }
            #[cfg(feature = "xr")]
            WarmPipelineResult::SpaceWarpMultiviewStatic(pipes) => {
                self.space_warp.install_multiview_static(pipes);
            }
            #[cfg(feature = "xr")]
            WarmPipelineResult::SpaceWarpMultiviewDynamic(pipes) => {
                self.space_warp.install_multiview_dynamic(pipes);
            }
            #[cfg(feature = "xr")]
            WarmPipelineResult::SpaceWarpMultiviewSky(pipe) => {
                self.space_warp.install_multiview_sky(pipe);
            }
        }
    }
}
