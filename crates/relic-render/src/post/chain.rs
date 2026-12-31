//! Orchestrates [`EffectComposer`]'s lazy, opt-in stages: the HDR chain (contact shadows →
//! screen-space reflections → light shafts → depth of field → temporal anti-aliasing) that runs
//! between the scene render and bloom / tone mapping, and SMAA on the tone-mapped image. A
//! project's own passes ([`super::RenderPassHook`]) run before and after temporal anti-aliasing.
//!
//! Each stage is created, compiled, and allocated only once its config enables it, and its
//! screen-sized targets are freed as soon as it is disabled.

mod hdr;
mod ldr;

use glam::Vec3;

use super::EffectComposer;
#[cfg(feature = "postfx-extended")]
use super::bokeh::BokehStage;
#[cfg(feature = "postfx-cinematic")]
use super::cinematic::CinematicStage;
#[cfg(feature = "volumetric-clouds")]
use super::clouds::{CloudStage, VolumetricCloudSources};
use super::color_hook::FedHook;
use super::contact::{OcclusionIblSources, OcclusionStage};
use super::froxel::FroxelFogSources;
#[cfg(feature = "compute")]
use super::froxel::{FroxelStage, supports_froxel_compute};
#[cfg(feature = "volumetric-fog")]
use super::froxel_fog::{FroxelFogPass, VolumetricFogSources};
#[cfg(feature = "lens-flare")]
use super::lens_flare::LensFlareStage;
#[cfg(feature = "compute")]
use super::radiance_cascades::{RadianceCascadesStage, supports_radiance_cascades_compute};
#[cfg(feature = "weather-rain")]
use super::rain::RainStage;
use super::render_pass::RenderPasses;
use super::sdf_reflections::SdfReflectionsStage;
use super::shafts::LightShaftSources;
#[cfg(feature = "postfx-extended")]
use super::shafts::ShaftStage;
#[cfg(feature = "postfx-extended")]
use super::smaa::SmaaStage;
#[cfg(feature = "postfx-extended")]
use super::ssr::SsrStage;
use super::ssr_surface::SsrSurfacePipeline;
#[cfg(feature = "pbr-sss")]
use super::sss::SssStage;
use super::taa_stage::TaaStage;
use super::tsr_stage::TsrStage;
use super::upscale::SpatialUpscaleStage;
#[cfg(feature = "aerial-perspective")]
use crate::atmosphere_lut::{AerialPerspectiveSources, AerialPerspectiveStage};

const OCCLUSION_BIT: u16 = 1;
#[cfg(feature = "postfx-extended")]
const SSR_BIT: u16 = 1 << 1;
#[cfg(feature = "postfx-extended")]
const BOKEH_BIT: u16 = 1 << 2;
#[cfg(feature = "postfx-extended")]
const SHAFT_BIT: u16 = 1 << 3;
const TAA_BIT: u16 = 1 << 4;
#[cfg(feature = "compute")]
const FROXEL_BIT: u16 = 1 << 5;
#[cfg(feature = "compute")]
const RADIANCE_CASCADES_BIT: u16 = 1 << 6;
#[cfg(feature = "volumetric-clouds")]
const CLOUDS_BIT: u16 = 1 << 7;
#[cfg(feature = "aerial-perspective")]
const AERIAL_BIT: u16 = 1 << 8;
#[cfg(feature = "pbr-sss")]
const SSS_BIT: u16 = 1 << 9;
#[cfg(feature = "weather-rain")]
const RAIN_BIT: u16 = 1 << 10;
// `render_pass.rs` uses `1 << 11` and `1 << 12`.
#[cfg(feature = "volumetric-fog")]
const VOLUMETRIC_FOG_BIT: u16 = 1 << 13;
const TSR_BIT: u16 = 1 << 14;
const SDF_REFLECTIONS_BIT: u16 = 1 << 15;

/// Lazily created stage state owned by [`EffectComposer`].
#[derive(Debug, Default)]
pub(super) struct LazyStages {
    pub(super) occlusion: Option<Box<OcclusionStage>>,
    #[cfg(feature = "pbr-sss")]
    pub(super) sss: Option<Box<SssStage>>,
    #[cfg(feature = "aerial-perspective")]
    pub(super) aerial: Option<Box<AerialPerspectiveStage>>,
    #[cfg(feature = "compute")]
    pub(super) radiance_cascades: Option<Box<RadianceCascadesStage>>,
    #[cfg(feature = "postfx-extended")]
    pub(super) ssr: Option<Box<SsrStage>>,
    pub(super) sdf_reflections: Option<Box<SdfReflectionsStage>>,
    #[cfg(feature = "postfx-extended")]
    pub(super) shafts: Option<Box<ShaftStage>>,
    #[cfg(feature = "compute")]
    pub(super) froxel: Option<Box<FroxelStage>>,
    #[cfg(feature = "volumetric-fog")]
    pub(super) froxel_fog: Option<Box<FroxelFogPass>>,
    #[cfg(feature = "postfx-extended")]
    pub(super) bokeh: Option<Box<BokehStage>>,
    #[cfg(feature = "postfx-extended")]
    pub(super) smaa: Option<Box<SmaaStage>>,
    #[cfg(feature = "postfx-cinematic")]
    pub(super) cinematic: Option<Box<CinematicStage>>,
    #[cfg(feature = "volumetric-clouds")]
    pub(super) clouds: Option<Box<CloudStage>>,
    #[cfg(feature = "lens-flare")]
    pub(super) lens_flare: Option<Box<LensFlareStage>>,
    #[cfg(feature = "weather-rain")]
    pub(super) rain: Option<Box<RainStage>>,
    pub(super) taa: Option<Box<TaaStage>>,
    pub(super) tsr: Option<Box<TsrStage>>,
    pub(super) upscale: Option<Box<SpatialUpscaleStage>>,
    /// The project's own passes.
    pub(super) passes: RenderPasses,
    /// The renderer's colour hook.
    pub(super) color_hook: Option<FedHook>,
    /// World-space unit direction toward the key light for contact shadows.
    light_dir: Option<Vec3>,
    /// Active scene IBL cubemaps and ambient terms for GTSO + bent-normal IBL steering.
    occlusion_ibl: Option<OcclusionIblSources>,
    /// Cached `32 × 32 × 32` `Rgba16Float` Hillaire 2020 Aerial Perspective Volume LUT.
    #[cfg(feature = "aerial-perspective")]
    aerial_sources: Option<AerialPerspectiveSources>,
    /// Shadow maps and lights that form light shafts.
    shaft_sources: Option<LightShaftSources>,
    /// Shadow atlas and scene lights for froxel volumetric fog.
    froxel_sources: Option<FroxelFogSources>,
    /// Sky, sun, and wind parameters for procedural volumetric clouds.
    #[cfg(feature = "volumetric-clouds")]
    cloud_sources: Option<VolumetricCloudSources>,
    /// Scene configuration, local volumes, lights, and shadows for `160×90×64` froxel fog.
    #[cfg(feature = "volumetric-fog")]
    pub(super) volumetric_fog_sources: Option<VolumetricFogSources>,
    /// Pre-scene-pass flag keeping scene depth alive when `Scene::volumetric_fog_active()` holds.
    #[cfg(feature = "volumetric-fog")]
    pub(super) volumetric_fog_wanted: bool,
    /// Whether the SSR surface prepass was prepared since the last [`EffectComposer::encode_post`].
    ssr_surface_stamped: bool,
    /// HDR chain stages that ran last frame.
    mask: u16,
    /// Set when an upstream view was reallocated and chain bind groups must be rebuilt.
    pub(super) dirty: bool,
    /// Output of the last HDR chain stage, read by bloom and the tone-mapping composite.
    pub(super) tail: Option<wgpu::TextureView>,
    /// Whether the occlusion stage already multiplied ambient occlusion into the HDR color.
    pub(super) ao_folded: bool,
}

impl LazyStages {
    /// Frees every screen-sized lazy target after the HDR scene target was reallocated.
    pub(super) fn invalidate(&mut self) {
        if let Some(stage) = &mut self.occlusion {
            stage.release();
        }
        #[cfg(feature = "pbr-sss")]
        if let Some(stage) = &mut self.sss {
            stage.release();
        }
        #[cfg(feature = "aerial-perspective")]
        if let Some(stage) = &mut self.aerial {
            stage.release();
        }
        #[cfg(feature = "compute")]
        if let Some(stage) = &mut self.radiance_cascades {
            stage.release();
        }
        #[cfg(feature = "postfx-extended")]
        if let Some(stage) = &mut self.ssr {
            stage.release();
        }
        if let Some(stage) = &mut self.sdf_reflections {
            stage.release();
        }
        #[cfg(feature = "postfx-extended")]
        if let Some(stage) = &mut self.shafts {
            stage.release();
        }
        #[cfg(feature = "compute")]
        if let Some(stage) = &mut self.froxel {
            stage.release();
        }
        #[cfg(feature = "volumetric-fog")]
        if let Some(stage) = &mut self.froxel_fog {
            stage.release();
        }
        #[cfg(feature = "postfx-extended")]
        if let Some(stage) = &mut self.bokeh {
            stage.release();
        }
        #[cfg(feature = "postfx-extended")]
        if let Some(stage) = &mut self.smaa {
            stage.release();
        }
        #[cfg(feature = "postfx-cinematic")]
        if let Some(stage) = &mut self.cinematic {
            stage.release();
        }
        #[cfg(feature = "volumetric-clouds")]
        if let Some(stage) = &mut self.clouds {
            stage.release();
        }
        #[cfg(feature = "lens-flare")]
        if let Some(stage) = &mut self.lens_flare {
            stage.release();
        }
        #[cfg(feature = "weather-rain")]
        if let Some(stage) = &mut self.rain {
            stage.release();
        }
        if let Some(stage) = &mut self.taa {
            stage.release();
        }
        if let Some(stage) = &mut self.tsr {
            stage.release();
        }
        if let Some(stage) = &mut self.upscale {
            stage.release();
        }
        self.passes.release();
        self.tail = None;
        self.mask = 0;
        self.ao_folded = false;
        self.dirty = true;
    }

    /// Estimated GPU bytes of every allocated lazy target.
    pub(super) fn bytes(&self) -> u64 {
        let base = self.occlusion.as_ref().map_or(0, |s| s.bytes())
            + self.sdf_reflections.as_ref().map_or(0, |s| s.bytes())
            + self.taa.as_ref().map_or(0, |s| s.bytes())
            + self.tsr.as_ref().map_or(0, |s| s.bytes())
            + self.upscale.as_ref().map_or(0, |s| s.bytes())
            + self.passes.bytes();
        #[cfg(feature = "postfx-extended")]
        let extended = self.ssr.as_ref().map_or(0, |s| s.bytes())
            + self.shafts.as_ref().map_or(0, |s| s.bytes())
            + self.bokeh.as_ref().map_or(0, |s| s.bytes())
            + self.smaa.as_ref().map_or(0, |s| s.bytes());
        #[cfg(not(feature = "postfx-extended"))]
        let extended = 0;
        #[cfg(feature = "compute")]
        let froxel = self.froxel.as_ref().map_or(0, |s| s.bytes());
        #[cfg(not(feature = "compute"))]
        let froxel = 0;
        #[cfg(feature = "compute")]
        let rc = self.radiance_cascades.as_ref().map_or(0, |s| s.bytes());
        #[cfg(not(feature = "compute"))]
        let rc = 0;
        #[cfg(feature = "postfx-cinematic")]
        let cinematic = self.cinematic.as_ref().map_or(0, |s| s.bytes());
        #[cfg(not(feature = "postfx-cinematic"))]
        let cinematic = 0;
        #[cfg(feature = "volumetric-clouds")]
        let clouds = self.clouds.as_ref().map_or(0, |s| s.bytes());
        #[cfg(not(feature = "volumetric-clouds"))]
        let clouds = 0;
        #[cfg(feature = "lens-flare")]
        let lens_flare = self.lens_flare.as_ref().map_or(0, |s| s.bytes());
        #[cfg(not(feature = "lens-flare"))]
        let lens_flare = 0;
        #[cfg(feature = "aerial-perspective")]
        let aerial = self.aerial.as_ref().map_or(0, |s| s.bytes());
        #[cfg(not(feature = "aerial-perspective"))]
        let aerial = 0;
        #[cfg(feature = "pbr-sss")]
        let sss = self.sss.as_ref().map_or(0, |s| s.bytes());
        #[cfg(not(feature = "pbr-sss"))]
        let sss = 0;
        #[cfg(feature = "weather-rain")]
        let rain = self.rain.as_ref().map_or(0, |s| s.bytes());
        #[cfg(not(feature = "weather-rain"))]
        let rain = 0;
        #[cfg(feature = "volumetric-fog")]
        let vol_fog = self.froxel_fog.as_ref().map_or(0, |s| s.bytes());
        #[cfg(not(feature = "volumetric-fog"))]
        let vol_fog = 0;
        base + extended
            + froxel
            + rc
            + cinematic
            + clouds
            + lens_flare
            + aerial
            + sss
            + rain
            + vol_fog
    }
}

impl EffectComposer {
    /// Sets the world-space direction *toward* the key light used by contact shadows
    /// ([`super::ContactShadowConfig`]), or `None` to disable the raymarch.
    ///
    /// [`crate::Renderer`] calls this each frame with the scene's primary directional light.
    pub fn set_contact_shadow_light(&mut self, direction_to_light: Option<Vec3>) {
        self.lazy.light_dir = direction_to_light
            .map(Vec3::normalize_or_zero)
            .filter(|d| *d != Vec3::ZERO);
    }

    /// Sets the active scene IBL cubemap views and ambient fallback terms consumed by
    /// [`super::SsaoConfig::bent_normals`] for Jiménez GTSO and bent-normal IBL steering.
    ///
    /// [`crate::Renderer`] populates this automatically each frame.
    pub fn set_occlusion_ibl_sources(&mut self, sources: Option<OcclusionIblSources>) {
        self.lazy.occlusion_ibl = sources;
    }

    /// Sets the `32 × 32 × 32` `Rgba16Float` Hillaire 2020 Aerial Perspective Volume LUT for this
    /// frame (`--features aerial-perspective`), or `None` to disable aerial perspective.
    ///
    /// [`crate::Renderer`] populates this automatically from [`relic_core::Scene::atmosphere`].
    #[cfg(feature = "aerial-perspective")]
    pub fn set_aerial_perspective(&mut self, sources: Option<AerialPerspectiveSources>) {
        self.lazy.aerial_sources = sources;
    }

    /// Sets the shadow maps and shadow-casting lights that light shafts
    /// ([`super::LightShaftConfig`]) march through, or `None` when no light casts a shadow.
    ///
    /// [`crate::Renderer`] calls this each frame after the scene's shadow maps are rendered. The
    /// next [`Self::encode_post`] uses the sources and drops them, so set them again for every
    /// frame; the atlas must hold the shadow maps of the frame being post-processed.
    pub fn set_light_shaft_sources(&mut self, sources: Option<LightShaftSources>) {
        self.lazy.shaft_sources = sources;
    }

    /// Sets the shadow atlas and scene lights consumed by froxel volumetric fog
    /// ([`super::FroxelFogConfig`]), or `None` for ambient-only fog.
    ///
    /// [`crate::Renderer`] calls this each frame automatically. The next [`Self::encode_post`]
    /// consumes and drops the sources, so standalone callers should set them each frame.
    pub fn set_froxel_fog_sources(&mut self, sources: Option<FroxelFogSources>) {
        self.lazy.froxel_sources = sources;
    }

    /// Sets the sky, sun, and config inputs for procedural volumetric sky clouds
    /// ([`VolumetricCloudSources`]), or `None` to disable clouds for this frame.
    ///
    /// [`crate::Renderer`] calls this automatically from [`relic_core::Scene::volumetric_clouds`].
    /// Standalone callers should set it each frame before [`Self::encode_post`].
    #[cfg(feature = "volumetric-clouds")]
    pub fn set_volumetric_clouds(&mut self, sources: Option<VolumetricCloudSources>) {
        self.lazy.cloud_sources = sources.filter(VolumetricCloudSources::active);
    }

    /// Returns `true` when froxel volumetric fog is configured, active, and supported on this
    /// build and device (`--features compute` + compute-capable limits).
    pub(super) fn froxel_fog_active(&self) -> bool {
        #[cfg(feature = "compute")]
        {
            self.config.froxel_fog.is_some_and(|c| c.active())
                && supports_froxel_compute(&self.device)
        }
        #[cfg(not(feature = "compute"))]
        {
            false
        }
    }

    /// Returns `true` when screen-space Radiance Cascades GI is configured, active, and supported
    /// on this build and device (`--features compute` + compute-capable limits).
    pub(super) fn radiance_cascades_active(&self) -> bool {
        #[cfg(feature = "compute")]
        {
            self.config.radiance_cascades.is_some_and(|c| c.active())
                && supports_radiance_cascades_compute(&self.device)
        }
        #[cfg(not(feature = "compute"))]
        {
            false
        }
    }

    /// Returns `true` when an enabled stage reads the scene depth buffer after the scene pass, so
    /// the renderer must store depth instead of discarding it.
    pub fn needs_scene_depth(&self) -> bool {
        #[cfg(feature = "postfx-cinematic")]
        let cin_depth = self.config.cinematic.motion_blur > 0.0;
        #[cfg(not(feature = "postfx-cinematic"))]
        let cin_depth = false;
        #[cfg(feature = "volumetric-clouds")]
        let clouds_depth = self.lazy.cloud_sources.is_some();
        #[cfg(not(feature = "volumetric-clouds"))]
        let clouds_depth = false;
        #[cfg(feature = "aerial-perspective")]
        let aerial_depth = self.lazy.aerial_sources.is_some();
        #[cfg(not(feature = "aerial-perspective"))]
        let aerial_depth = false;
        #[cfg(feature = "pbr-sss")]
        let sss_depth = self.config.subsurface_active();
        #[cfg(not(feature = "pbr-sss"))]
        let sss_depth = false;
        #[cfg(feature = "weather-rain")]
        let rain_depth = self.config.rain_active();
        #[cfg(not(feature = "weather-rain"))]
        let rain_depth = false;
        #[cfg(feature = "volumetric-fog")]
        let vol_fog_depth =
            self.lazy.volumetric_fog_wanted || self.lazy.volumetric_fog_sources.is_some();
        #[cfg(not(feature = "volumetric-fog"))]
        let vol_fog_depth = false;
        (self.config.contact_shadows.active() && self.lazy.light_dir.is_some())
            || self.config.ssao.bent_normals_active()
            || self.radiance_cascades_active()
            || self.config.ssr.active()
            || self.config.sdf_reflections.active()
            || self.config.light_shafts.active()
            || self.froxel_fog_active()
            || self.config.bokeh.active()
            || self.config.temporal_active()
            || self.lazy.passes.read_depth()
            || cin_depth
            || clouds_depth
            || aerial_depth
            || sss_depth
            || rain_depth
            || vol_fog_depth
    }

    /// Lazily allocates the screen-space reflection surface prepass targets and compiles
    /// [`SsrSurfacePipeline`]. Returns `false` (allocating nothing) while SSR is disabled.
    ///
    /// Call once per frame before [`Self::begin_ssr_surface`]; reflections are skipped on frames
    /// where the prepass was not prepared.
    pub fn prepare_ssr_surface(&mut self, device: &wgpu::Device) -> bool {
        if !self.config.ssr.active() && !self.config.sdf_reflections.active() {
            return false;
        }
        let (w, h) = (self.hdr_target.width(), self.hdr_target.height());
        #[cfg(feature = "postfx-extended")]
        {
            let hook = self.lazy.hook_binding().cloned();
            self.lazy
                .ssr
                .get_or_insert_with(|| {
                    let _trace = crate::perf_trace::scope(
                        crate::perf_trace::TraceCategory::PipelineCompile,
                        "post-ssr",
                    );
                    Box::new(SsrStage::new(device, hook.as_ref()))
                })
                .prepare_surface(device, w, h);
            self.lazy.ssr_surface_stamped = true;
            true
        }
        #[cfg(not(feature = "postfx-extended"))]
        {
            if !self.config.sdf_reflections.active() {
                return false;
            }
            let hook = self.lazy.hook_binding_any().cloned();
            self.lazy
                .sdf_reflections
                .get_or_insert_with(|| Box::new(SdfReflectionsStage::new(device, hook.as_ref())))
                .prepare_fallback_surface(device, w, h);
            self.lazy.ssr_surface_stamped = true;
            true
        }
    }

    /// The compiled [`SsrSurfacePipeline`], or `None` before [`Self::prepare_ssr_surface`].
    pub fn ssr_surface_pipeline(&self) -> Option<&SsrSurfacePipeline> {
        #[cfg(feature = "postfx-extended")]
        {
            self.lazy.ssr.as_ref().map(|s| s.surface_pipeline())
        }
        #[cfg(not(feature = "postfx-extended"))]
        {
            self.lazy
                .sdf_reflections
                .as_ref()
                .map(|s| s.surface_pipeline())
        }
    }

    /// Begins the SSR surface prepass (view-space normal + roughness, specular color, depth),
    /// clearing every pixel to "no reflection". Returns `None` before
    /// [`Self::prepare_ssr_surface`].
    pub fn begin_ssr_surface<'e>(
        &'e self,
        encoder: &'e mut wgpu::CommandEncoder,
    ) -> Option<wgpu::RenderPass<'e>> {
        #[cfg(feature = "postfx-extended")]
        {
            let timer = self.pass_timer.as_ref();
            self.lazy.ssr.as_ref()?.begin_surface(encoder, timer)
        }
        #[cfg(not(feature = "postfx-extended"))]
        {
            let timer = self.pass_timer.as_ref();
            self.lazy
                .sdf_reflections
                .as_ref()?
                .begin_fallback_surface(encoder, timer)
        }
    }

    /// Returns `true` if the contact-shadow / occlusion-fold output target is allocated.
    pub fn has_contact_shadow_attachments(&self) -> bool {
        self.lazy
            .occlusion
            .as_ref()
            .is_some_and(|s| s.has_attachments())
    }

    /// Returns `true` if any screen-space reflection target (surface prepass, Hi-Z, color
    /// pyramid, output) is allocated.
    pub fn has_ssr_attachments(&self) -> bool {
        #[cfg(feature = "postfx-extended")]
        {
            self.lazy.ssr.as_ref().is_some_and(|s| s.has_attachments())
        }
        #[cfg(not(feature = "postfx-extended"))]
        {
            false
        }
    }

    /// Returns `true` if the light-shaft march, blur, and output targets are allocated.
    pub fn has_light_shaft_attachments(&self) -> bool {
        #[cfg(feature = "postfx-extended")]
        {
            self.lazy
                .shafts
                .as_ref()
                .is_some_and(|s| s.has_attachments())
        }
        #[cfg(not(feature = "postfx-extended"))]
        {
            false
        }
    }

    /// Returns `true` if the 3D froxel volumetric fog volumes and composite target are allocated.
    pub fn has_froxel_fog_attachments(&self) -> bool {
        #[cfg(feature = "compute")]
        {
            self.lazy
                .froxel
                .as_ref()
                .is_some_and(|s| s.has_attachments())
        }
        #[cfg(not(feature = "compute"))]
        {
            false
        }
    }

    /// Returns `true` if the screen-space Radiance Cascades pyramid, cascade ping-pong, SH probe,
    /// and composite targets are allocated.
    pub fn has_radiance_cascades_attachments(&self) -> bool {
        #[cfg(feature = "compute")]
        {
            self.lazy
                .radiance_cascades
                .as_ref()
                .is_some_and(|s| s.has_attachments())
        }
        #[cfg(not(feature = "compute"))]
        {
            false
        }
    }

    /// Returns `true` if the depth-of-field targets are allocated.
    pub fn has_bokeh_attachments(&self) -> bool {
        #[cfg(feature = "postfx-extended")]
        {
            self.lazy
                .bokeh
                .as_ref()
                .is_some_and(|s| s.has_attachments())
        }
        #[cfg(not(feature = "postfx-extended"))]
        {
            false
        }
    }

    /// Returns `true` if the SMAA edge and weight targets are allocated.
    pub fn has_smaa_attachments(&self) -> bool {
        #[cfg(feature = "postfx-extended")]
        {
            self.lazy.smaa.as_ref().is_some_and(|s| s.has_attachments())
        }
        #[cfg(not(feature = "postfx-extended"))]
        {
            false
        }
    }

    /// Returns `true` once any lazy stage (contact shadows, SSR, light shafts, froxel fog,
    /// bokeh, SMAA, TAA) has been created and compiled its pipelines. A composer whose config
    /// never enabled one returns `false`.
    pub fn has_lazy_stage_pipelines(&self) -> bool {
        let base = self.lazy.occlusion.is_some()
            || self.lazy.sdf_reflections.is_some()
            || self.lazy.taa.is_some()
            || self.lazy.tsr.is_some()
            || self.lazy.upscale.is_some();
        #[cfg(feature = "postfx-extended")]
        let extended = self.lazy.ssr.is_some()
            || self.lazy.shafts.is_some()
            || self.lazy.bokeh.is_some()
            || self.lazy.smaa.is_some();
        #[cfg(not(feature = "postfx-extended"))]
        let extended = false;
        #[cfg(feature = "compute")]
        let froxel = self.lazy.froxel.is_some();
        #[cfg(not(feature = "compute"))]
        let froxel = false;
        #[cfg(feature = "compute")]
        let rc = self.lazy.radiance_cascades.is_some();
        #[cfg(not(feature = "compute"))]
        let rc = false;
        #[cfg(feature = "postfx-cinematic")]
        let cinematic = self.lazy.cinematic.is_some();
        #[cfg(not(feature = "postfx-cinematic"))]
        let cinematic = false;
        #[cfg(feature = "volumetric-clouds")]
        let clouds = self.lazy.clouds.is_some();
        #[cfg(not(feature = "volumetric-clouds"))]
        let clouds = false;
        #[cfg(feature = "lens-flare")]
        let lens_flare = self.lazy.lens_flare.is_some();
        #[cfg(not(feature = "lens-flare"))]
        let lens_flare = false;
        #[cfg(feature = "aerial-perspective")]
        let aerial = self.lazy.aerial.is_some();
        #[cfg(not(feature = "aerial-perspective"))]
        let aerial = false;
        #[cfg(feature = "pbr-sss")]
        let sss = self.lazy.sss.is_some();
        #[cfg(not(feature = "pbr-sss"))]
        let sss = false;
        #[cfg(feature = "weather-rain")]
        let rain = self.lazy.rain.is_some();
        #[cfg(not(feature = "weather-rain"))]
        let rain = false;
        #[cfg(feature = "volumetric-fog")]
        let vol_fog = self.lazy.froxel_fog.is_some();
        #[cfg(not(feature = "volumetric-fog"))]
        let vol_fog = false;
        base || extended
            || froxel
            || rc
            || cinematic
            || clouds
            || lens_flare
            || aerial
            || sss
            || rain
            || vol_fog
    }

    /// Frees the targets of every lazy stage the current config disables.
    pub(super) fn release_disabled_lazy_stages(&mut self) {
        let cfg = self.config;
        let ssao = cfg.ssao.active();
        let bent_gtso = cfg.ssao.bent_normals_active();
        let froxel_active = self.froxel_fog_active();
        let rc_active = self.radiance_cascades_active();
        #[cfg(feature = "volumetric-clouds")]
        let clouds_active = self.lazy.cloud_sources.is_some();
        #[cfg(not(feature = "volumetric-clouds"))]
        let clouds_active = false;
        #[cfg(feature = "aerial-perspective")]
        let aerial_active = self.lazy.aerial_sources.is_some();
        #[cfg(not(feature = "aerial-perspective"))]
        let aerial_active = false;
        #[cfg(feature = "pbr-sss")]
        let sss_active = cfg.subsurface_active();
        #[cfg(not(feature = "pbr-sss"))]
        let sss_active = false;
        #[cfg(feature = "weather-rain")]
        let rain_active = cfg.rain_active();
        #[cfg(not(feature = "weather-rain"))]
        let rain_active = false;
        #[cfg(feature = "volumetric-fog")]
        let vol_fog_active =
            self.lazy.volumetric_fog_wanted || self.lazy.volumetric_fog_sources.is_some();
        #[cfg(not(feature = "volumetric-fog"))]
        let vol_fog_active = false;

        let hdr_reader = rc_active
            || cfg.ssr.active()
            || cfg.sdf_reflections.active()
            || cfg.light_shafts.active()
            || froxel_active
            || cfg.bokeh.active()
            || cfg.temporal_active()
            || self.lazy.passes.any_active()
            || clouds_active
            || aerial_active
            || sss_active
            || rain_active
            || vol_fog_active;

        let mut chain_freed = false;
        chain_freed |= release_if_disabled(
            cfg.contact_shadows.active() || bent_gtso || (ssao && hdr_reader),
            &mut self.lazy.occlusion,
            |s| s.has_attachments(),
            |s| s.release(),
        );
        #[cfg(feature = "pbr-sss")]
        {
            chain_freed |= release_if_disabled(
                sss_active,
                &mut self.lazy.sss,
                |s| s.has_attachments(),
                |s| s.release(),
            );
        }
        #[cfg(feature = "aerial-perspective")]
        {
            chain_freed |= release_if_disabled(
                aerial_active,
                &mut self.lazy.aerial,
                |s| s.has_attachments(),
                |s| s.release(),
            );
        }
        #[cfg(feature = "compute")]
        {
            chain_freed |= release_if_disabled(
                rc_active,
                &mut self.lazy.radiance_cascades,
                |s| s.has_attachments(),
                |s| s.release(),
            );
            chain_freed |= release_if_disabled(
                froxel_active,
                &mut self.lazy.froxel,
                |s| s.has_attachments(),
                |s| s.release(),
            );
        }
        #[cfg(feature = "postfx-extended")]
        {
            if cfg.sdf_reflections.active() && !cfg.ssr.active() {
                if let Some(ssr) = &mut self.lazy.ssr
                    && ssr.has_attachments()
                {
                    ssr.release_trace_targets();
                    chain_freed = true;
                }
            } else {
                chain_freed |= release_if_disabled(
                    cfg.ssr.active(),
                    &mut self.lazy.ssr,
                    |s| s.has_attachments(),
                    |s| s.release(),
                );
            }
            chain_freed |= release_if_disabled(
                cfg.light_shafts.active(),
                &mut self.lazy.shafts,
                |s| s.has_attachments(),
                |s| s.release(),
            );
            chain_freed |= release_if_disabled(
                cfg.bokeh.active(),
                &mut self.lazy.bokeh,
                |s| s.has_attachments(),
                |s| s.release(),
            );
            release_if_disabled(
                cfg.smaa_active(),
                &mut self.lazy.smaa,
                |_| false,
                |s| s.release(),
            );
        }
        #[cfg(feature = "postfx-cinematic")]
        release_if_disabled(
            cfg.cinematic_active(),
            &mut self.lazy.cinematic,
            |_| false,
            |s| s.release(),
        );
        #[cfg(feature = "volumetric-clouds")]
        {
            chain_freed |= release_if_disabled(
                clouds_active,
                &mut self.lazy.clouds,
                |s| s.has_attachments(),
                |s| s.release(),
            );
        }
        #[cfg(feature = "lens-flare")]
        release_if_disabled(
            cfg.lens_flare_active(),
            &mut self.lazy.lens_flare,
            |_| false,
            |s| s.release(),
        );
        #[cfg(feature = "weather-rain")]
        {
            chain_freed |= release_if_disabled(
                rain_active,
                &mut self.lazy.rain,
                |s| s.has_attachments(),
                |s| s.release(),
            );
        }
        #[cfg(feature = "volumetric-fog")]
        {
            chain_freed |= release_if_disabled(
                vol_fog_active,
                &mut self.lazy.froxel_fog,
                |s| s.has_attachments(),
                |s| s.release(),
            );
        }
        chain_freed |= release_if_disabled(
            cfg.sdf_reflections.active(),
            &mut self.lazy.sdf_reflections,
            |s| s.has_attachments(),
            |s| s.release(),
        );
        chain_freed |= release_if_disabled(
            cfg.taa.enabled && !cfg.tsr.enabled,
            &mut self.lazy.taa,
            |s| s.has_attachments(),
            |s| s.release(),
        );
        chain_freed |= release_if_disabled(
            cfg.tsr.enabled,
            &mut self.lazy.tsr,
            |s| s.has_attachments(),
            |s| s.release(),
        );
        release_if_disabled(
            cfg.upscale.active(),
            &mut self.lazy.upscale,
            |_| false,
            |s| s.release(),
        );

        // The stage may be re-enabled before the next frame and allocate a new output while the
        // set of running stages looks unchanged, so every reader of the chain must rebind.
        self.lazy.dirty |= chain_freed;
    }

    /// Returns `true` if the opt-in cinematic post-processing stage has an allocated intermediate
    /// target (`--features postfx-cinematic`).
    #[cfg(feature = "postfx-cinematic")]
    pub fn has_cinematic_attachments(&self) -> bool {
        self.lazy
            .cinematic
            .as_ref()
            .is_some_and(|s| s.has_attachments())
    }

    /// Returns `true` if the opt-in volumetric sky cloud stage has allocated GPU targets
    /// (`--features volumetric-clouds`).
    #[cfg(feature = "volumetric-clouds")]
    pub fn has_volumetric_cloud_attachments(&self) -> bool {
        self.lazy
            .clouds
            .as_ref()
            .is_some_and(|s| s.has_attachments())
    }

    /// Returns `true` if the opt-in `32 × 32 × 32` aerial-perspective apply stage has an
    /// allocated HDR target (`--features aerial-perspective`).
    #[cfg(feature = "aerial-perspective")]
    pub fn has_aerial_perspective_attachments(&self) -> bool {
        self.lazy
            .aerial
            .as_ref()
            .is_some_and(|s| s.has_attachments())
    }

    /// Returns `true` if the opt-in separable screen-space subsurface scattering stage has
    /// compiled its pipelines (`--features pbr-sss`).
    #[cfg(feature = "pbr-sss")]
    pub fn has_subsurface_pipeline(&self) -> bool {
        self.lazy.sss.is_some()
    }

    /// Returns `true` if the opt-in separable screen-space subsurface scattering stage has
    /// allocated its ping-pong HDR targets (`--features pbr-sss`).
    #[cfg(feature = "pbr-sss")]
    pub fn has_subsurface_attachments(&self) -> bool {
        self.lazy.sss.as_ref().is_some_and(|s| s.has_attachments())
    }

    /// Returns `true` if the opt-in single-pass HDR rain & wetness stage has an allocated HDR
    /// target (`--features weather-rain`).
    #[cfg(feature = "weather-rain")]
    pub fn has_rain_attachments(&self) -> bool {
        self.lazy.rain.as_ref().is_some_and(|s| s.has_attachments())
    }
}

fn release_if_disabled<T>(
    active: bool,
    slot: &mut Option<Box<T>>,
    has_attachments: impl FnOnce(&T) -> bool,
    release: impl FnOnce(&mut T),
) -> bool {
    if active {
        return false;
    }
    let Some(stage) = slot else {
        return false;
    };
    let freed = has_attachments(stage);
    release(stage);
    freed
}
