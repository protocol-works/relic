//! Orchestrates [`EffectComposer`]'s lazy, opt-in stages: the HDR chain (contact shadows →
//! screen-space reflections → light shafts → depth of field → temporal anti-aliasing) that runs
//! between the scene render and bloom / tone mapping, and SMAA on the tone-mapped image. A
//! project's own passes ([`super::RenderPassHook`]) run before and after temporal anti-aliasing.
//!
//! Each stage is created, compiled, and allocated only once its config enables it, and its
//! screen-sized targets are freed as soon as it is disabled.

use glam::Vec3;
use relic_core::Camera;

use super::EffectComposer;
#[cfg(feature = "postfx-extended")]
use super::bokeh::BokehStage;
#[cfg(feature = "postfx-cinematic")]
use super::cinematic::{CinematicEncodeArgs, CinematicStage};
#[cfg(feature = "volumetric-clouds")]
use super::clouds::{CloudStage, VolumetricCloudSources};
use super::color_hook::FedHook;
use super::contact::{OcclusionIblSources, OcclusionStage};
use super::froxel::FroxelFogSources;
#[cfg(feature = "compute")]
use super::froxel::{FroxelStage, supports_froxel_compute};
#[cfg(feature = "lens-flare")]
use super::lens_flare::LensFlareStage;
#[cfg(feature = "compute")]
use super::radiance_cascades::{RadianceCascadesStage, supports_radiance_cascades_compute};
#[cfg(feature = "weather-rain")]
use super::rain::RainStage;
use super::render_pass::{RenderPassStage, RenderPasses};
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
use super::stage::StageCx;
use super::taa_stage::TaaStage;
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
// `render_pass.rs` has the next two.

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
    #[cfg(feature = "postfx-extended")]
    pub(super) shafts: Option<Box<ShaftStage>>,
    #[cfg(feature = "compute")]
    pub(super) froxel: Option<Box<FroxelStage>>,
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
        #[cfg(feature = "postfx-extended")]
        if let Some(stage) = &mut self.shafts {
            stage.release();
        }
        #[cfg(feature = "compute")]
        if let Some(stage) = &mut self.froxel {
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
            + self.taa.as_ref().map_or(0, |s| s.bytes())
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
        base + extended + froxel + rc + cinematic + clouds + lens_flare + aerial + sss + rain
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
        (self.config.contact_shadows.active() && self.lazy.light_dir.is_some())
            || self.config.ssao.bent_normals_active()
            || self.radiance_cascades_active()
            || self.config.ssr.active()
            || self.config.light_shafts.active()
            || self.froxel_fog_active()
            || self.config.bokeh.active()
            || self.config.taa.enabled
            || self.lazy.passes.read_depth()
            || cin_depth
            || clouds_depth
            || aerial_depth
            || sss_depth
            || rain_depth
    }

    /// Lazily allocates the screen-space reflection surface prepass targets and compiles
    /// [`SsrSurfacePipeline`]. Returns `false` (allocating nothing) while SSR is disabled.
    ///
    /// Call once per frame before [`Self::begin_ssr_surface`]; reflections are skipped on frames
    /// where the prepass was not prepared.
    pub fn prepare_ssr_surface(&mut self, device: &wgpu::Device) -> bool {
        #[cfg(feature = "postfx-extended")]
        {
            if !self.config.ssr.active() {
                return false;
            }
            let (w, h) = (self.hdr_target.width(), self.hdr_target.height());
            let hook = self.lazy.hook_binding().cloned();
            self.lazy
                .ssr
                .get_or_insert_with(|| Box::new(SsrStage::new(device, hook.as_ref())))
                .prepare_surface(device, w, h);
            self.lazy.ssr_surface_stamped = true;
            true
        }
        #[cfg(not(feature = "postfx-extended"))]
        {
            let _ = device;
            false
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
            None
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
            let _ = encoder;
            None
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
        let base =
            self.lazy.occlusion.is_some() || self.lazy.taa.is_some() || self.lazy.upscale.is_some();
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
        base || extended
            || froxel
            || rc
            || cinematic
            || clouds
            || lens_flare
            || aerial
            || sss
            || rain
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
        let hdr_reader = rc_active
            || cfg.ssr.active()
            || cfg.light_shafts.active()
            || froxel_active
            || cfg.bokeh.active()
            || cfg.taa.enabled
            || self.lazy.passes.any_active()
            || clouds_active
            || aerial_active
            || sss_active
            || rain_active;
        let mut chain_freed = false;
        if !(cfg.contact_shadows.active() || bent_gtso || (ssao && hdr_reader))
            && let Some(stage) = &mut self.lazy.occlusion
        {
            chain_freed |= stage.has_attachments();
            stage.release();
        }
        #[cfg(feature = "pbr-sss")]
        if !sss_active && let Some(stage) = &mut self.lazy.sss {
            chain_freed |= stage.has_attachments();
            stage.release();
        }
        #[cfg(feature = "aerial-perspective")]
        if !aerial_active && let Some(stage) = &mut self.lazy.aerial {
            chain_freed |= stage.has_attachments();
            stage.release();
        }
        #[cfg(feature = "compute")]
        if !rc_active && let Some(stage) = &mut self.lazy.radiance_cascades {
            chain_freed |= stage.has_attachments();
            stage.release();
        }
        #[cfg(feature = "postfx-extended")]
        if !cfg.ssr.active()
            && let Some(stage) = &mut self.lazy.ssr
        {
            chain_freed |= stage.has_attachments();
            stage.release();
        }
        #[cfg(feature = "postfx-extended")]
        if !cfg.light_shafts.active()
            && let Some(stage) = &mut self.lazy.shafts
        {
            chain_freed |= stage.has_attachments();
            stage.release();
        }
        #[cfg(feature = "compute")]
        if !froxel_active && let Some(stage) = &mut self.lazy.froxel {
            chain_freed |= stage.has_attachments();
            stage.release();
        }
        #[cfg(feature = "postfx-extended")]
        if !cfg.bokeh.active()
            && let Some(stage) = &mut self.lazy.bokeh
        {
            chain_freed |= stage.has_attachments();
            stage.release();
        }
        #[cfg(feature = "postfx-extended")]
        if !cfg.smaa_active()
            && let Some(stage) = &mut self.lazy.smaa
        {
            stage.release();
        }
        #[cfg(feature = "postfx-cinematic")]
        if !cfg.cinematic_active()
            && let Some(stage) = &mut self.lazy.cinematic
        {
            stage.release();
        }
        #[cfg(feature = "volumetric-clouds")]
        if !clouds_active && let Some(stage) = &mut self.lazy.clouds {
            chain_freed |= stage.has_attachments();
            stage.release();
        }
        #[cfg(feature = "lens-flare")]
        if !cfg.lens_flare_active()
            && let Some(stage) = &mut self.lazy.lens_flare
        {
            stage.release();
        }
        #[cfg(feature = "weather-rain")]
        if !rain_active && let Some(stage) = &mut self.lazy.rain {
            chain_freed |= stage.has_attachments();
            stage.release();
        }
        if !cfg.taa.enabled
            && let Some(stage) = &mut self.lazy.taa
        {
            chain_freed |= stage.has_attachments();
            stage.release();
        }
        if !cfg.upscale.active()
            && let Some(stage) = &mut self.lazy.upscale
        {
            stage.release();
        }
        // The stage may be re-enabled before the next frame and allocate a new output while the
        // set of running stages looks unchanged, so every reader of the chain must rebind.
        self.lazy.dirty |= chain_freed;
    }

    /// Decides which HDR chain stages run this frame and allocates their targets and bind
    /// groups. Must run after SSAO attachments are settled and before bloom / composite bind
    /// groups are built, because both read [`LazyStages::tail`].
    pub(super) fn prepare_hdr_chain(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        camera: &Camera,
        run_ssao: bool,
    ) {
        let cfg = self.config;
        let stamped = std::mem::take(&mut self.lazy.ssr_surface_stamped);
        let contact = cfg.contact_shadows.active() && self.lazy.light_dir.is_some();
        #[cfg(feature = "postfx-extended")]
        let ssr =
            cfg.ssr.active() && stamped && self.lazy.ssr.as_ref().is_some_and(|s| s.has_surface());
        #[cfg(not(feature = "postfx-extended"))]
        let ssr = {
            let _ = stamped;
            false
        };
        // Shafts need a light with a shadow map: a light that casts no shadow forms none.
        #[cfg(feature = "postfx-extended")]
        let shaft_sources =
            self.lazy.shaft_sources.clone().filter(|s| {
                cfg.light_shafts.active() && s.lights().any(cfg.light_shafts.spot_lights)
            });
        #[cfg(feature = "postfx-extended")]
        let shafts = shaft_sources.is_some();
        #[cfg(not(feature = "postfx-extended"))]
        let shafts = false;
        let froxel = self.froxel_fog_active();
        let rc = self.radiance_cascades_active();
        #[cfg(feature = "postfx-extended")]
        let bokeh = cfg.bokeh.active();
        #[cfg(not(feature = "postfx-extended"))]
        let bokeh = false;
        let taa = cfg.taa.enabled;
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
        // Ambient occlusion (or GTSO + bent-normal IBL steering) is folded into the HDR color
        // before subsurface scattering, aerial perspective, and any stage that reads HDR color.
        let occlusion = contact
            || bent_gtso
            || (run_ssao
                && (sss
                    || aerial
                    || clouds
                    || rc
                    || ssr
                    || shafts
                    || froxel
                    || rain
                    || bokeh
                    || taa
                    || pass_bits != 0));
        #[cfg(feature = "compute")]
        let froxel_bit = u16::from(froxel) * FROXEL_BIT;
        #[cfg(not(feature = "compute"))]
        let froxel_bit = 0;
        #[cfg(feature = "compute")]
        let rc_bit = u16::from(rc) * RADIANCE_CASCADES_BIT;
        #[cfg(not(feature = "compute"))]
        let rc_bit = 0;
        #[cfg(feature = "volumetric-clouds")]
        let clouds_bit = u16::from(clouds) * CLOUDS_BIT;
        #[cfg(not(feature = "volumetric-clouds"))]
        let clouds_bit = 0;
        #[cfg(feature = "aerial-perspective")]
        let aerial_bit = u16::from(aerial) * AERIAL_BIT;
        #[cfg(not(feature = "aerial-perspective"))]
        let aerial_bit = 0;
        #[cfg(feature = "pbr-sss")]
        let sss_bit = u16::from(sss) * SSS_BIT;
        #[cfg(not(feature = "pbr-sss"))]
        let sss_bit = 0;
        #[cfg(feature = "weather-rain")]
        let rain_bit = u16::from(rain) * RAIN_BIT;
        #[cfg(not(feature = "weather-rain"))]
        let rain_bit = 0;
        #[cfg(feature = "postfx-extended")]
        let extended_bits = (u16::from(ssr) * SSR_BIT)
            | (u16::from(shafts) * SHAFT_BIT)
            | (u16::from(bokeh) * BOKEH_BIT);
        #[cfg(not(feature = "postfx-extended"))]
        let extended_bits = 0;
        let mask = (u16::from(occlusion) * OCCLUSION_BIT)
            | sss_bit
            | aerial_bit
            | clouds_bit
            | rc_bit
            | extended_bits
            | froxel_bit
            | rain_bit
            | pass_bits
            | (u16::from(taa) * TAA_BIT);

        if !occlusion && let Some(stage) = &mut self.lazy.occlusion {
            stage.release();
        }
        #[cfg(feature = "pbr-sss")]
        if !sss && let Some(stage) = &mut self.lazy.sss {
            stage.release();
        }
        #[cfg(feature = "aerial-perspective")]
        if !aerial && let Some(stage) = &mut self.lazy.aerial {
            stage.release();
        }
        #[cfg(feature = "volumetric-clouds")]
        if !clouds && let Some(stage) = &mut self.lazy.clouds {
            stage.release();
        }
        #[cfg(feature = "compute")]
        if !rc && let Some(stage) = &mut self.lazy.radiance_cascades {
            stage.release();
        }
        #[cfg(feature = "postfx-extended")]
        if !ssr && let Some(stage) = &mut self.lazy.ssr {
            stage.release();
        }
        #[cfg(feature = "postfx-extended")]
        if !shafts && let Some(stage) = &mut self.lazy.shafts {
            stage.release();
        }
        #[cfg(feature = "compute")]
        if !froxel && let Some(stage) = &mut self.lazy.froxel {
            stage.release();
        }
        #[cfg(feature = "weather-rain")]
        if !rain && let Some(stage) = &mut self.lazy.rain {
            stage.release();
        }
        #[cfg(feature = "postfx-extended")]
        if !bokeh && let Some(stage) = &mut self.lazy.bokeh {
            stage.release();
        }
        if !taa && let Some(stage) = &mut self.lazy.taa {
            stage.release();
        }

        // Only touch the depth view when a stage runs: the default config pays nothing here.
        let depth = (mask != 0)
            .then(|| self.hdr_target.depth_view().cloned())
            .flatten();
        let Some(depth) = depth else {
            if self.lazy.tail.take().is_some() {
                // Bloom and the composite fall back to the raw HDR scene color.
                self.attachments.bloom = None;
                self.attachments.composite_bg_dirty = true;
            }
            self.lazy.mask = 0;
            self.lazy.ao_folded = false;
            return;
        };

        let rebuild =
            self.lazy.dirty || self.attachments.composite_bg_dirty || mask != self.lazy.mask;
        let sampler = self.linear_sampler.clone();
        let color_hook = self.lazy.color_hook.clone();
        let cx = StageCx {
            device,
            queue,
            camera,
            width: self.hdr_target.width(),
            height: self.hdr_target.height(),
            taa_output: self.taa_output_size(),
            msaa: self.hdr_target.samples() > 1,
            hdr_format: self.hdr_format(),
            depth: &depth,
            sampler: &sampler,
            rebuild,
            color_hook: color_hook.as_ref().map(FedHook::stage),
            timer: None,
        };
        let mut color = self.hdr_target.resolve_view().clone();
        if occlusion {
            let (ao, ao_norm) = if let Some(v) = &self.attachments.vbgi {
                (&v.gi_view, &v.norm_view)
            } else if let Some(s) = &self.attachments.ssao {
                (&s.ao_blur_view, &s.ao_raw_view)
            } else {
                (
                    &self.attachments.dummy_ao_view,
                    &self.attachments.dummy_ao_view,
                )
            };
            color = self
                .lazy
                .occlusion
                .get_or_insert_with(|| Box::new(OcclusionStage::new(device)))
                .prepare(
                    &cx,
                    &color,
                    ao,
                    ao_norm,
                    self.lazy.occlusion_ibl.as_ref(),
                    contact,
                    run_ssao,
                    &cfg.ssao,
                );
        }
        #[cfg(feature = "pbr-sss")]
        if sss {
            color = self
                .lazy
                .sss
                .get_or_insert_with(|| Box::new(SssStage::new(device)))
                .prepare(&cx, &color);
        }
        #[cfg(feature = "aerial-perspective")]
        if let Some(sources) = &self.lazy.aerial_sources {
            color = self
                .lazy
                .aerial
                .get_or_insert_with(|| Box::new(AerialPerspectiveStage::new(device)))
                .prepare(&cx, &color, sources);
        }
        #[cfg(feature = "volumetric-clouds")]
        if clouds {
            color = self
                .lazy
                .clouds
                .get_or_insert_with(|| Box::new(CloudStage::new(device)))
                .prepare(&cx, &color);
        }
        #[cfg(feature = "compute")]
        if rc && let Some(rc_cfg) = &cfg.radiance_cascades {
            color = self
                .lazy
                .radiance_cascades
                .get_or_insert_with(|| Box::new(RadianceCascadesStage::new(device)))
                .prepare(&cx, &color, rc_cfg);
        }
        #[cfg(feature = "postfx-extended")]
        if ssr {
            let taa_motion = self
                .lazy
                .taa
                .as_ref()
                .and_then(|t| t.motion_views())
                .map(|(v, d, _)| (v, d));
            if let Some(stage) = &mut self.lazy.ssr
                && let Some(out) = stage.prepare(&cx, &color, cfg.ssr.temporal, taa_motion)
            {
                color = out;
            }
        }
        #[cfg(feature = "postfx-extended")]
        if let Some(sources) = &shaft_sources {
            color = self
                .lazy
                .shafts
                .get_or_insert_with(|| Box::new(ShaftStage::new(device)))
                .prepare(&cx, &color, sources, cfg.light_shafts.temporal);
        }
        #[cfg(feature = "compute")]
        if froxel {
            let froxel_sources = self.lazy.froxel_sources.as_ref();
            color = self
                .lazy
                .froxel
                .get_or_insert_with(|| Box::new(FroxelStage::new(device)))
                .prepare(&cx, &color, froxel_sources);
        }
        #[cfg(feature = "weather-rain")]
        if rain {
            color = self
                .lazy
                .rain
                .get_or_insert_with(|| Box::new(RainStage::new(device)))
                .prepare(&cx, &color);
        }
        #[cfg(feature = "postfx-extended")]
        if bokeh {
            color = self
                .lazy
                .bokeh
                .get_or_insert_with(|| Box::new(BokehStage::new(device)))
                .prepare(&cx, &color);
        }
        let before_taa = RenderPassStage::BeforeTaa;
        color = self.lazy.passes.prepare(before_taa, &cx, color);
        if taa {
            // After everything of the engine that writes HDR color, so that all of it is
            // accumulated and bloom and tone mapping see the active ping-pong output slot.
            let taa_area = self.taa_input_area();
            color = self
                .lazy
                .taa
                .get_or_insert_with(|| Box::new(TaaStage::new(device)))
                .prepare(&cx, &color, &cfg, taa_area);
        }
        let before_bloom = RenderPassStage::BeforeBloom;
        color = self.lazy.passes.prepare(before_bloom, &cx, color);

        if rebuild {
            // Bloom's first downsample and the composite read the chain's final color.
            self.lazy.tail = Some(color);
            self.attachments.bloom = None;
            self.attachments.composite_bg_dirty = true;
        } else if self.lazy.tail.as_ref() != Some(&color) {
            self.lazy.tail = Some(color);
        }
        self.lazy.mask = mask;
        self.lazy.dirty = false;
        self.lazy.ao_folded = occlusion && run_ssao;
    }

    /// Records the HDR chain stages chosen by [`Self::prepare_hdr_chain`].
    pub(super) fn encode_hdr_chain(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        mut belt: Option<&mut wgpu::util::StagingBelt>,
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
        let occlusion_ibl = self.lazy.occlusion_ibl.take();
        let Some(depth) = self.hdr_target.depth_view().filter(|_| mask != 0) else {
            return;
        };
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
            color_hook: self.lazy.color_hook.as_ref().map(FedHook::stage),
            timer: self.pass_timer.as_ref(),
        };
        if mask & OCCLUSION_BIT != 0
            && let Some(stage) = &self.lazy.occlusion
        {
            stage.encode(
                &cx,
                encoder,
                belt.as_deref_mut(),
                &self.config.contact_shadows,
                self.lazy.light_dir,
                occlusion_ibl.as_ref(),
                self.lazy.ao_folded,
                &self.config.ssao,
            );
        }
        #[cfg(feature = "pbr-sss")]
        if mask & SSS_BIT != 0
            && let Some(stage) = &self.lazy.sss
        {
            stage.encode(&cx, encoder, belt.as_deref_mut(), &self.config.subsurface);
        }
        #[cfg(feature = "aerial-perspective")]
        if mask & AERIAL_BIT != 0
            && let (Some(stage), Some(sources)) = (&self.lazy.aerial, &aerial_sources)
        {
            stage.encode(&cx, encoder, belt.as_deref_mut(), sources);
        }
        #[cfg(feature = "volumetric-clouds")]
        if mask & CLOUDS_BIT != 0
            && let (Some(stage), Some(sources)) = (&mut self.lazy.clouds, &cloud_sources)
        {
            stage.encode(&cx, encoder, belt.as_deref_mut(), sources);
        }
        #[cfg(feature = "compute")]
        if mask & RADIANCE_CASCADES_BIT != 0
            && let (Some(stage), Some(cfg)) = (
                &mut self.lazy.radiance_cascades,
                &self.config.radiance_cascades,
            )
        {
            stage.encode(&cx, encoder, belt.as_deref_mut(), cfg);
        }
        #[cfg(feature = "postfx-extended")]
        if mask & SSR_BIT != 0 {
            let velocity_stamped = self
                .lazy
                .taa
                .as_ref()
                .and_then(|t| t.motion_views())
                .is_some_and(|(_, _, stamped)| stamped);
            if let Some(stage) = &mut self.lazy.ssr {
                stage.encode(
                    &cx,
                    encoder,
                    belt.as_deref_mut(),
                    &self.config.ssr,
                    velocity_stamped,
                );
            }
        }
        #[cfg(feature = "postfx-extended")]
        if mask & SHAFT_BIT != 0
            && let (Some(stage), Some(sources)) = (&mut self.lazy.shafts, &shaft_sources)
        {
            stage.encode(
                &cx,
                encoder,
                belt.as_deref_mut(),
                &self.config.light_shafts,
                sources,
            );
        }
        #[cfg(feature = "compute")]
        if mask & FROXEL_BIT != 0
            && let (Some(stage), Some(cfg)) = (&mut self.lazy.froxel, &self.config.froxel_fog)
        {
            stage.encode(
                &cx,
                encoder,
                belt.as_deref_mut(),
                cfg,
                froxel_sources.as_ref(),
            );
        }
        #[cfg(feature = "weather-rain")]
        if mask & RAIN_BIT != 0
            && let Some(stage) = &self.lazy.rain
        {
            stage.encode(&cx, encoder, belt.as_deref_mut(), &self.config.rain);
        }
        #[cfg(feature = "postfx-extended")]
        if mask & BOKEH_BIT != 0
            && let Some(stage) = &self.lazy.bokeh
        {
            stage.encode(&cx, encoder, belt.as_deref_mut(), &self.config.bokeh);
        }
        let passes = &mut self.lazy.passes;
        let before_taa = RenderPassStage::BeforeTaa;
        passes.encode(before_taa, &cx, encoder, belt.as_deref_mut());
        if mask & TAA_BIT != 0
            && let Some(stage) = &mut self.lazy.taa
        {
            stage.encode(&cx, encoder, belt.as_deref_mut());
        }
        passes.encode(RenderPassStage::BeforeBloom, &cx, encoder, belt);
    }

    /// Allocates (or frees) the SMAA targets over the LDR intermediate. `ldr_replaced` is `true`
    /// when that intermediate was reallocated this frame.
    pub(super) fn prepare_smaa(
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
                .get_or_insert_with(|| Box::new(SmaaStage::new(device)))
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
    pub(super) fn encode_smaa(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        belt: Option<&mut wgpu::util::StagingBelt>,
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

    /// Prepares the opt-in cinematic stage, allocating an AA intermediate target only when both
    /// FXAA/SMAA and cinematic post-FX run in the same frame.
    #[cfg(feature = "postfx-cinematic")]
    pub(super) fn prepare_cinematic(&mut self, device: &wgpu::Device, aa_active: bool) {
        if !self.config.cinematic_active() {
            if let Some(stage) = &mut self.lazy.cinematic {
                stage.release();
            }
            return;
        }
        let (w, h) = self.scene_color_size();
        self.lazy
            .cinematic
            .get_or_insert_with(|| Box::new(CinematicStage::new(device)))
            .prepare_aa_intermediate(device, aa_active, w, h);
    }

    /// Target view for FXAA / SMAA when cinematic post-FX follows them.
    #[cfg(feature = "postfx-cinematic")]
    pub(super) fn cinematic_aa_target_view(&self) -> Option<&wgpu::TextureView> {
        self.lazy
            .cinematic
            .as_ref()
            .and_then(|s| s.aa_intermediate_view())
    }

    /// Records the opt-in cinematic post-processing pass into `dst_view`.
    #[cfg(feature = "postfx-cinematic")]
    pub(super) fn encode_cinematic(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        belt: Option<&mut wgpu::util::StagingBelt>,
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
        let velocity_view = self
            .lazy
            .taa
            .as_ref()
            .and_then(|t| t.velocity_view().cloned());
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
    pub(super) fn prepare_spatial_upscale(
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
    pub(super) fn spatial_upscale_intermediate_view(&self) -> Option<&wgpu::TextureView> {
        self.lazy
            .upscale
            .as_ref()
            .and_then(|s| s.intermediate_view())
    }

    /// Records the single-pass 12-tap `SGSR 1` + `FSR RCAS` spatial upscaling / sharpening pass
    /// into `dst_view`.
    pub(super) fn encode_spatial_upscale(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        belt: Option<&mut wgpu::util::StagingBelt>,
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
