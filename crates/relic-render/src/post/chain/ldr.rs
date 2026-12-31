//! Post-composite LDR stages (SMAA, cinematic post-FX, and spatial upscaling) for
//! [`EffectComposer`].

#[cfg(feature = "postfx-cinematic")]
use relic_core::Camera;

use super::EffectComposer;
#[cfg(feature = "postfx-cinematic")]
use crate::post::cinematic::{CinematicEncodeArgs, CinematicStage};
#[cfg(feature = "postfx-extended")]
use crate::post::smaa::SmaaStage;
use crate::post::upscale::SpatialUpscaleStage;

impl EffectComposer {
    /// Allocates (or frees) the SMAA targets over the LDR intermediate. `ldr_replaced` is `true`
    /// when that intermediate was reallocated this frame.
    pub(in crate::post) fn prepare_smaa(
        &mut self,
        device: &wgpu::Device,
        dst_format: wgpu::TextureFormat,
        ldr_replaced: bool,
    ) {
        #[cfg(feature = "postfx-extended")]
        {
            let ldr = self
                .attachments
                .fxaa
                .as_ref()
                .filter(|_| self.config.smaa_active());
            let Some(ldr) = ldr else {
                if let Some(stage) = &mut self.lazy.smaa {
                    stage.release();
                }
                return;
            };
            self.lazy
                .smaa
                .get_or_insert_with(|| {
                    let _trace = crate::perf_trace::scope(
                        crate::perf_trace::TraceCategory::PipelineCompile,
                        "post-smaa",
                    );
                    Box::new(SmaaStage::new(device))
                })
                .prepare(
                    device,
                    &self.linear_sampler,
                    &ldr.fxaa_ldr_view,
                    ldr.width,
                    ldr.height,
                    dst_format,
                    ldr_replaced,
                );
        }
        #[cfg(not(feature = "postfx-extended"))]
        {
            let _ = (device, dst_format, ldr_replaced);
        }
    }

    /// Records the three SMAA passes from the LDR intermediate into `dst_view`.
    pub(in crate::post) fn encode_smaa(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        belt: Option<&mut crate::upload::StagingBelt>,
        dst_view: &wgpu::TextureView,
        dst_format: wgpu::TextureFormat,
    ) {
        #[cfg(feature = "postfx-extended")]
        if let Some(stage) = &self.lazy.smaa {
            let timer = self.pass_timer.as_ref();
            stage.encode(
                queue,
                encoder,
                belt,
                &self.config.smaa,
                dst_view,
                dst_format,
                timer,
            );
        }
        #[cfg(not(feature = "postfx-extended"))]
        {
            let _ = (queue, encoder, belt, dst_view, dst_format);
        }
    }

    /// Prepares the opt-in cinematic stage, allocating an AA intermediate target only when both
    /// FXAA/SMAA and cinematic post-FX run in the same frame.
    #[cfg(feature = "postfx-cinematic")]
    pub(in crate::post) fn prepare_cinematic(&mut self, device: &wgpu::Device, aa_active: bool) {
        if !self.config.cinematic_active() {
            if let Some(stage) = &mut self.lazy.cinematic {
                stage.release();
            }
            return;
        }
        let (w, h) = self.scene_color_size();
        self.lazy
            .cinematic
            .get_or_insert_with(|| {
                let _trace = crate::perf_trace::scope(
                    crate::perf_trace::TraceCategory::PipelineCompile,
                    "post-cinematic",
                );
                Box::new(CinematicStage::new(device))
            })
            .prepare_aa_intermediate(device, aa_active, w, h);
    }

    /// Target view for FXAA / SMAA when cinematic post-FX follows them.
    #[cfg(feature = "postfx-cinematic")]
    pub(in crate::post) fn cinematic_aa_target_view(&self) -> Option<&wgpu::TextureView> {
        self.lazy
            .cinematic
            .as_ref()
            .and_then(|s| s.aa_intermediate_view())
    }

    /// Records the opt-in cinematic post-processing pass into `dst_view`.
    #[cfg(feature = "postfx-cinematic")]
    pub(in crate::post) fn encode_cinematic(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        belt: Option<&mut crate::upload::StagingBelt>,
        camera: &Camera,
        aa_active: bool,
        dst_view: &wgpu::TextureView,
        dst_format: wgpu::TextureFormat,
    ) {
        let Some(depth_view) = self.hdr_target.depth_view().cloned() else {
            return;
        };
        let src_view = if aa_active {
            self.lazy
                .cinematic
                .as_ref()
                .and_then(|s| s.aa_intermediate_view().cloned())
        } else {
            self.attachments
                .fxaa
                .as_ref()
                .map(|f| f.fxaa_ldr_view.clone())
        };
        let Some(src_view) = src_view else {
            return;
        };
        let velocity_view = if self.config.tsr.enabled {
            self.lazy
                .tsr
                .as_ref()
                .and_then(|t| t.velocity_view().cloned())
        } else {
            self.lazy
                .taa
                .as_ref()
                .and_then(|t| t.velocity_view().cloned())
        };
        let (width, height) = self.scene_color_size();
        let depth_msaa = self.hdr_target.samples() > 1;
        let cfg = self.config.cinematic;
        let sampler = self.linear_sampler.clone();
        let timer = self.pass_timer.as_ref();
        if let Some(stage) = &mut self.lazy.cinematic {
            let args = CinematicEncodeArgs {
                camera,
                cfg: &cfg,
                src_view: &src_view,
                depth_view: &depth_view,
                depth_msaa,
                velocity_view: velocity_view.as_ref(),
                sampler: &sampler,
                dst_view,
                dst_format,
                width,
                height,
                timer,
            };
            stage.encode(device, queue, encoder, belt, &args);
        }
    }

    /// Prepares the single-pass spatial upscaling + `RCAS` sharpening stage, allocating an
    /// internal-resolution LDR intermediate only when an earlier LDR pass (`FXAA`, `SMAA`, or
    /// `Cinematic`) writes between tone mapping and spatial upscaling.
    pub(in crate::post) fn prepare_spatial_upscale(
        &mut self,
        device: &wgpu::Device,
        active: bool,
        needs_intermediate: bool,
    ) {
        if !active {
            if let Some(stage) = &mut self.lazy.upscale {
                stage.release();
            }
            return;
        }
        let (w, h) = self.scene_color_size();
        self.lazy
            .upscale
            .get_or_insert_with(|| Box::new(SpatialUpscaleStage::new(device)))
            .prepare_intermediate(device, needs_intermediate, w, h);
    }

    /// Internal-resolution LDR intermediate written by `FXAA`, `SMAA`, or `Cinematic` when
    /// [`SpatialUpscaleStage`] follows them.
    pub(in crate::post) fn spatial_upscale_intermediate_view(&self) -> Option<&wgpu::TextureView> {
        self.lazy
            .upscale
            .as_ref()
            .and_then(|s| s.intermediate_view())
    }

    /// Records the single-pass 12-tap `SGSR 1` + `FSR RCAS` spatial upscaling / sharpening pass
    /// into `dst_view`.
    pub(in crate::post) fn encode_spatial_upscale(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        belt: Option<&mut crate::upload::StagingBelt>,
        from_intermediate: bool,
        dst_view: &wgpu::TextureView,
        dst_format: wgpu::TextureFormat,
    ) {
        let src_view = if from_intermediate {
            self.spatial_upscale_intermediate_view().cloned()
        } else {
            self.attachments
                .fxaa
                .as_ref()
                .map(|f| f.fxaa_ldr_view.clone())
        };
        let Some(src_view) = src_view else {
            return;
        };
        let src_extent = self.scene_color_size();
        let dst_extent = self.output_size;
        let cfg = self.config.upscale;
        let timestamps = crate::timing::sub_pass_writes(
            self.pass_timer.as_ref(),
            "spatial upscale",
            "upscale:sgsr-rcas",
        );
        if let Some(stage) = &mut self.lazy.upscale {
            stage.pass.encode_slot_timed(
                0, device, queue, encoder, belt, &src_view, src_extent, cfg, dst_view, dst_format,
                dst_extent, false, timestamps,
            );
        }
    }
}
