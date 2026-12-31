//! Render-scale management for [`EffectComposer`], temporal vs single-pass spatial upscaling
//! (`SGSR 1`-style 12-tap directional edge-aware Lanczos2), and anti-ringing contrast-adaptive
//! sharpening (`FSR RCAS`: [`UpscaleFilter`], [`UpscaleConfig`], [`SpatialUpscalePass`]).
//!
//! While either TAA upscales ([`super::TaaConfig::upscale`]) or spatial upscaling is enabled
//! ([`UpscaleConfig::upscales`]) and [`EffectComposer::render_scale`] is below `1.0`:
//! - **TAA temporal upscaling**: the scene and HDR chain before TAA run at the scaled size of
//!   [`EffectComposer::hdr_target`], the TAA resolve reconstructs the output size temporally in
//!   HDR, and tone mapping runs at the output size.
//! - **Single-pass spatial upscaling (`SGSR 1 + RCAS`)**: the scene, SSAO/VBGI, HDR chain, bloom,
//!   tone-mapping composite, and FXAA/SMAA/TAA all run at the scaled internal size, and a single
//!   [`SpatialUpscalePass`] fragment pass reconstructs and sharpens the full output size directly
//!   into the destination view with zero history buffers, zero motion vectors, and zero ghosting.

use super::EffectComposer;
pub use super::upscale_pass::SpatialUpscalePass;
pub(super) use super::upscale_pass::SpatialUpscaleStage;

/// Smallest render scale: a quarter of the output size on each axis.
pub(crate) const MIN_RENDER_SCALE: f32 = 0.25;

/// Default anti-ringing contrast-adaptive sharpening (`FSR RCAS`) strength (`0.45` in `0.0..=1.0`)
/// used by [`UpscaleConfig::new`].
pub const DEFAULT_UPSCALE_SHARPNESS: f32 = 0.45;

/// `scale` clamped to [`MIN_RENDER_SCALE`]`..=1.0`; a scale that is not a finite number means
/// `1.0`.
#[must_use]
pub(crate) fn sanitize_render_scale(scale: f32) -> f32 {
    if scale.is_finite() {
        scale.clamp(MIN_RENDER_SCALE, 1.0)
    } else {
        1.0
    }
}

/// `extent` scaled by `scale`, rounded, and never below one pixel.
#[must_use]
pub(crate) fn scaled_extent(extent: u32, scale: f32) -> u32 {
    ((extent.max(1) as f32 * scale).round() as u32).max(1)
}

/// Spatial upscaling filter mode for [`UpscaleConfig`], [`EffectComposer`],
/// [`SpatialUpscalePass`], and `StereoCompositePass`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum UpscaleFilter {
    /// Spatial upscaling disabled (`PostProcessConfig` default). When
    /// [`UpscaleConfig::sharpness`] is `> 0.0`, native-resolution 5-tap contrast-adaptive
    /// sharpening (`FSR RCAS`) still runs.
    #[default]
    None,
    /// Exact float32 bilinear upscaling with optional fused anti-ringing `RCAS` sharpening.
    Bilinear,
    /// Single-pass 12-tap directional edge-aware spatial upscaling (`SGSR 1`-style
    /// structure-tensor directional Lanczos2) fused with anti-ringing contrast-adaptive
    /// sharpening (`FSR RCAS`).
    ///
    /// Reconstructs crisp diagonal edges, thin geometry, and high-frequency surface detail from
    /// `0.50×–0.75×` internal render scales in a single fragment pass with zero history buffers,
    /// zero motion vectors, and zero ghosting.
    SpatialEdge,
}

impl UpscaleFilter {
    /// Numeric shader mode code (`0` = `None`, `1` = `Bilinear`, `2` = `SpatialEdge`).
    #[inline]
    pub(crate) const fn code(self) -> u32 {
        match self {
            Self::None => 0,
            Self::Bilinear => 1,
            Self::SpatialEdge => 2,
        }
    }
}

/// Single-pass spatial upscaling and anti-ringing contrast-adaptive sharpening (`SGSR 1` +
/// `FSR RCAS`) settings for [`EffectComposer`], [`SpatialUpscalePass`], and
/// `StereoCompositePass`.
///
/// Disabled by default ([`UpscaleFilter::None`], `sharpness = 0.0`), adding zero GPU passes and
/// zero allocations until enabled via [`Self::new`], [`Self::spatial_edge`], [`Self::bilinear`],
/// or [`Self::sharpen_only`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UpscaleConfig {
    /// Spatial reconstruction filter applied when [`EffectComposer::render_scale`] (or the input
    /// eye/texture extent) is below the output resolution (default [`UpscaleFilter::None`]).
    pub filter: UpscaleFilter,
    /// Anti-ringing contrast-adaptive sharpening (`FSR RCAS`) strength in `0.0..=1.0`
    /// (`0.0` = no sharpening, `1.0` = maximum safe local-contrast sharpening; default `0.0` when
    /// disabled, [`DEFAULT_UPSCALE_SHARPNESS`] when constructed with [`Self::new`]).
    pub sharpness: f32,
}

impl Default for UpscaleConfig {
    fn default() -> Self {
        Self::disabled()
    }
}

impl UpscaleConfig {
    /// Disabled spatial upscaling and sharpening (`UpscaleFilter::None`, `sharpness = 0.0`).
    #[inline]
    #[must_use]
    pub const fn disabled() -> Self {
        Self {
            filter: UpscaleFilter::None,
            sharpness: 0.0,
        }
    }

    /// Enabled single-pass 12-tap edge-aware spatial upscaling ([`UpscaleFilter::SpatialEdge`])
    /// paired with [`DEFAULT_UPSCALE_SHARPNESS`] (`0.45`) anti-ringing `RCAS` sharpening.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            filter: UpscaleFilter::SpatialEdge,
            sharpness: DEFAULT_UPSCALE_SHARPNESS,
        }
    }

    /// Enabled single-pass 12-tap edge-aware spatial upscaling ([`UpscaleFilter::SpatialEdge`])
    /// with explicit `sharpness` (`0.0..=1.0`).
    #[inline]
    #[must_use]
    pub const fn spatial_edge(sharpness: f32) -> Self {
        Self {
            filter: UpscaleFilter::SpatialEdge,
            sharpness,
        }
    }

    /// Bilinear spatial upscaling ([`UpscaleFilter::Bilinear`]) with `sharpness = 0.0`.
    #[inline]
    #[must_use]
    pub const fn bilinear() -> Self {
        Self {
            filter: UpscaleFilter::Bilinear,
            sharpness: 0.0,
        }
    }

    /// Native-resolution anti-ringing `RCAS` sharpening (`UpscaleFilter::None`) without spatial
    /// upscaling.
    #[inline]
    #[must_use]
    pub const fn sharpen_only(sharpness: f32) -> Self {
        Self {
            filter: UpscaleFilter::None,
            sharpness,
        }
    }

    /// Sets the [`UpscaleFilter`].
    #[inline]
    #[must_use]
    pub const fn with_filter(mut self, filter: UpscaleFilter) -> Self {
        self.filter = filter;
        self
    }

    /// Sets the anti-ringing `RCAS` sharpness (`0.0..=1.0`, clamped on upload).
    #[inline]
    #[must_use]
    pub const fn with_sharpness(mut self, sharpness: f32) -> Self {
        self.sharpness = sharpness;
        self
    }

    /// Finite `sharpness` clamped to `0.0..=1.0` (non-finite values sanitize to `0.0`).
    #[inline]
    #[must_use]
    pub fn sanitized_sharpness(&self) -> f32 {
        if self.sharpness.is_finite() {
            self.sharpness.clamp(0.0, 1.0)
        } else {
            0.0
        }
    }

    /// Whether spatial upscaling is enabled (`filter != UpscaleFilter::None`).
    #[inline]
    #[must_use]
    pub const fn upscales(&self) -> bool {
        !matches!(self.filter, UpscaleFilter::None)
    }

    /// Whether `RCAS` sharpening is active (`sanitized_sharpness() > 0.0`).
    #[inline]
    #[must_use]
    pub fn sharpens(&self) -> bool {
        self.sanitized_sharpness() > 0.0
    }

    /// Whether either spatial upscaling or `RCAS` sharpening is configured.
    #[inline]
    #[must_use]
    pub fn active(&self) -> bool {
        self.upscales() || self.sharpens()
    }
}

impl EffectComposer {
    /// Smallest [`Self::render_scale`]: a quarter of the output size on each axis.
    pub const MIN_RENDER_SCALE: f32 = MIN_RENDER_SCALE;

    /// Renders the scene at `scale` times the output size on each axis while either TAA upscales
    /// ([`super::TaaConfig::upscale`]) or single-pass spatial upscaling is enabled
    /// ([`UpscaleConfig::upscales`]), clamped to [`Self::MIN_RENDER_SCALE`]`..=1.0` (a
    /// non-finite `scale` means `1.0`). Mesh materials (standard, skinned, VAT) sample their
    /// textures with a mip bias of `log2(scale)` so they stay as sharp as at full resolution.
    ///
    /// Without upscaling the scene renders at the output size whatever the scale. Takes effect
    /// at the next [`Self::ensure_output_size`] (which [`crate::Renderer::encode_with_composer`]
    /// calls every frame); a new internal size drops the TAA history.
    pub fn set_render_scale(&mut self, scale: f32) {
        self.render_scale = sanitize_render_scale(scale);
    }

    /// The render scale set with [`Self::set_render_scale`] (`1.0` by default).
    #[inline]
    #[must_use]
    pub fn render_scale(&self) -> f32 {
        self.render_scale
    }

    /// Effective per-axis internal render scale: [`crate::TsrConfig::render_scale`] when Temporal
    /// Super-Resolution is enabled, [`Self::render_scale`] when TAA or spatial upscaling is
    /// enabled, and `1.0` otherwise.
    #[inline]
    #[must_use]
    pub fn effective_render_scale(&self) -> f32 {
        if self.config.tsr.enabled {
            self.config.tsr.render_scale()
        } else if self.config.upscales() {
            self.render_scale
        } else {
            1.0
        }
    }

    /// Sizes the composer for an output of `(width, height)` (clamped to `>= 1`): the HDR scene
    /// target is the output size, or the output scaled by [`Self::effective_render_scale`] while
    /// TSR, temporal TAA upscaling, or spatial upscaling is enabled
    /// ([`super::PostProcessConfig::upscales`]). Reallocates and invalidates cached attachments
    /// only when a size changes, and returns `true` if it did.
    pub fn ensure_output_size(&mut self, device: &wgpu::Device, width: u32, height: u32) -> bool {
        self.targets_released = false;
        let output = (width.max(1), height.max(1));
        let scale = self.effective_render_scale();
        let (w, h) = if self.config.upscales() && scale < 1.0 {
            (
                scaled_extent(output.0, scale),
                scaled_extent(output.1, scale),
            )
        } else {
            output
        };
        let output_changed = std::mem::replace(&mut self.output_size, output) != output;
        let resized = self.hdr_target.ensure_size(device, w, h);
        if resized || output_changed {
            self.invalidate_attachments(device);
        }
        resized || output_changed
    }

    /// Size of the image the composer writes: [`Self::hdr_target`]'s size, or the larger
    /// output it reconstructs while [`Self::upscaling`].
    #[inline]
    #[must_use]
    pub fn output_size(&self) -> (u32, u32) {
        self.output_size
    }

    /// Whether either temporal ([`Self::taa_upscaling`]) or single-pass spatial
    /// ([`Self::spatial_upscaling`]) upscaling reconstructs a larger [`Self::output_size`] from a
    /// scaled [`Self::hdr_target`].
    #[must_use]
    pub fn upscaling(&self) -> bool {
        self.config.upscales() && self.hdr_size() != self.output_size
    }

    /// Whether TAA upscales this composer's frames: it is enabled with
    /// [`super::TaaConfig::upscale`] (and not superseded by TSR) and the scene renders below the
    /// output size.
    #[must_use]
    pub fn taa_upscaling(&self) -> bool {
        !self.config.tsr.enabled
            && self.config.taa.upscales()
            && self.hdr_size() != self.output_size
    }

    /// Whether single-pass spatial upscaling (`SGSR 1` / `Bilinear`) reconstructs
    /// [`Self::output_size`] from a smaller [`Self::hdr_target`] (active when
    /// [`UpscaleConfig::upscales`] is enabled, TSR and TAA temporal upscaling are not already
    /// upscaling in HDR, and the scene renders below the output size).
    #[must_use]
    pub fn spatial_upscaling(&self) -> bool {
        !self.config.tsr.enabled
            && !self.config.taa.upscales()
            && self.config.upscale.upscales()
            && self.hdr_size() != self.output_size
    }

    /// Returns `true` if the spatial upscaler holds an allocated internal LDR ping-pong target.
    #[must_use]
    pub fn has_spatial_upscale_attachments(&self) -> bool {
        self.lazy
            .upscale
            .as_ref()
            .is_some_and(|s| s.has_attachments())
    }

    /// Whether [`SpatialUpscalePass`] should execute as the final LDR upscaling / `RCAS`
    /// sharpening pass this frame.
    pub(super) fn spatial_upscale_active(&self) -> bool {
        let ldr_size = self.scene_color_size();
        (ldr_size != self.output_size && self.config.upscale.upscales())
            || self.config.upscale.sharpens()
    }

    /// Mip bias that mesh materials (standard, skinned, VAT) sample their textures with: `log2`
    /// of the render scale while temporal or spatial upscaling is active, so the textures of the
    /// low-resolution frames stay as sharp as at the output resolution, and `0` otherwise.
    #[must_use]
    pub fn texture_lod_bias(&self) -> f32 {
        if self.upscaling() {
            0.5 * self.upscale_input_area().log2()
        } else {
            0.0
        }
    }

    /// Pixel count of the HDR scene target relative to the output while any upscaler is active,
    /// `1` otherwise.
    fn upscale_input_area(&self) -> f32 {
        if !self.upscaling() {
            return 1.0;
        }
        let (w, h) = self.hdr_size();
        let (ow, oh) = self.output_size;
        (w as f32 * h as f32) / (ow as f32 * oh as f32)
    }

    /// Pixel count of the HDR scene target relative to the output while TAA upscales, `1`
    /// otherwise: the area one jittered frame covers of an output pixel.
    pub(super) fn taa_input_area(&self) -> f32 {
        if !self.taa_upscaling() {
            return 1.0;
        }
        let (w, h) = self.hdr_size();
        let (ow, oh) = self.output_size;
        (w as f32 * h as f32) / (ow as f32 * oh as f32)
    }

    /// Size of the temporal resolve's output: the output size while TSR is active or TAA upscales,
    /// the HDR size otherwise.
    pub(super) fn taa_output_size(&self) -> (u32, u32) {
        if self.config.tsr.enabled || self.taa_upscaling() {
            self.output_size
        } else {
            self.hdr_size()
        }
    }

    /// Size of the HDR color bloom and the composite read (see `scene_color_view`).
    pub(super) fn scene_color_size(&self) -> (u32, u32) {
        if self.lazy.tail.is_some() {
            self.taa_output_size()
        } else {
            self.hdr_size()
        }
    }

    fn hdr_size(&self) -> (u32, u32) {
        (self.hdr_target.width(), self.hdr_target.height())
    }
}

#[cfg(test)]
mod tests {
    #[cfg(feature = "postfx-extended")]
    use glam::Vec3;
    #[cfg(feature = "postfx-extended")]
    use relic_core::{
        BoxGeometry, DirectionalLight, Mesh, PerspectiveCamera, PlaneGeometry, Scene,
        StandardMaterial,
    };

    use super::super::upscale_pass::SgsrUniforms;
    use super::{DEFAULT_UPSCALE_SHARPNESS, UpscaleConfig, UpscaleFilter, scaled_extent};
    #[cfg(feature = "postfx-extended")]
    use crate::post::{
        BloomConfig, BokehConfig, ContactShadowConfig, EffectComposer, LightShaftConfig,
        PostProcessConfig, SsrConfig, TaaConfig,
    };
    #[cfg(feature = "postfx-extended")]
    use crate::{GpuContext, OffscreenTarget, Renderer, TargetFormats};

    #[test]
    fn sgsr_uniforms_are_16_byte_aligned_and_upscale_configs_sanitize() {
        assert_eq!(std::mem::size_of::<SgsrUniforms>(), 48);
        assert_eq!(std::mem::size_of::<SgsrUniforms>() % 16, 0);

        let off = UpscaleConfig::default();
        assert_eq!(off, UpscaleConfig::disabled());
        assert!(!off.upscales() && !off.sharpens() && !off.active());

        let on = UpscaleConfig::new();
        assert_eq!(on.filter, UpscaleFilter::SpatialEdge);
        assert!((on.sharpness - DEFAULT_UPSCALE_SHARPNESS).abs() < 1e-6);
        assert!(on.upscales() && on.sharpens() && on.active());

        let nan_sharp = UpscaleConfig::sharpen_only(f32::NAN);
        assert_eq!(nan_sharp.sanitized_sharpness(), 0.0);
        assert!(!nan_sharp.active());

        let clamped = UpscaleConfig::spatial_edge(2.5);
        assert_eq!(clamped.sanitized_sharpness(), 1.0);
    }

    #[test]
    fn scaled_extents_round_and_never_vanish() {
        assert_eq!(scaled_extent(640, 0.5), 320);
        assert_eq!(scaled_extent(361, 0.5), 181);
        assert_eq!(scaled_extent(1, 0.25), 1);
        assert_eq!(scaled_extent(0, 1.0), 1);
    }

    /// Bytes of every post target but the TAA resolve's, after one frame of `scene` with
    /// every stage on, into a `width × height` output rendered at `scale` of it.
    #[cfg(feature = "postfx-extended")]
    fn post_bytes_beside_taa(
        gpu: &GpuContext,
        (width, height): (u32, u32),
        scale: f32,
        upscale: bool,
    ) -> (u64, EffectComposer) {
        let mut scene = Scene::new().with_directional_light(
            DirectionalLight::new(Vec3::new(-1.0, 1.0, 0.5), 3.0).with_cast_shadow(true),
        );
        scene.add_mesh(Mesh::new(
            PlaneGeometry::new(8.0, 8.0),
            StandardMaterial::dielectric_hex(0x808080, 0.2),
        ));
        scene.add_mesh(
            Mesh::new(
                BoxGeometry::new(1.0, 1.0, 1.0),
                StandardMaterial::emissive_hex(0xffffff, 4.0),
            )
            .with_xyz(0.0, 0.5, 0.0),
        );
        let camera = PerspectiveCamera::new(0.8, width as f32 / height as f32, 0.1, 30.0)
            .look_at(Vec3::new(3.0, 2.0, 4.0), Vec3::ZERO)
            .into_camera();
        let post = PostProcessConfig::new()
            .with_bloom(BloomConfig::default())
            .with_contact_shadows(ContactShadowConfig::new())
            .with_ssr(SsrConfig::new())
            .with_light_shafts(LightShaftConfig::new())
            .with_bokeh(BokehConfig::new())
            .with_taa(TaaConfig::new().with_upscaling(upscale));
        let formats = TargetFormats {
            samples: 1,
            ..TargetFormats::default()
        };
        let output = OffscreenTarget::new(&gpu.device, width, height, formats);
        let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());
        let mut composer = EffectComposer::with_config(&gpu.device, width, height, 4, post);
        composer.set_render_scale(scale);
        renderer.render_with_composer(
            &mut composer,
            &gpu.device,
            &gpu.queue,
            &scene,
            &camera,
            &output,
        );
        let taa = composer.lazy.taa.as_ref().map_or(0, |t| t.bytes());
        (composer.estimated_post_attachment_bytes() - taa, composer)
    }

    #[cfg(feature = "postfx-extended")]
    #[test]
    fn every_post_target_but_the_resolve_is_internal_sized_while_upscaling() {
        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let (output, internal) = ((384, 256), (192, 128));
        let (upscaled, composer) = post_bytes_beside_taa(&gpu, output, 0.5, true);
        assert!(composer.taa_upscaling());
        assert_eq!((composer.width(), composer.height()), internal);
        assert!(composer.has_ssao_attachments() && composer.has_bloom_attachments());
        assert!(composer.has_light_shaft_attachments() && composer.has_bokeh_attachments());
        assert!(composer.has_ssr_attachments() && composer.has_contact_shadow_attachments());
        // The bloom pyramid starts at half the scene's size, not half the output's.
        let bloom = composer
            .attachments
            .bloom
            .as_ref()
            .map(|b| &b.bloom_mips[0]);
        assert_eq!(bloom.map(|m| (m.width, m.height)), Some((96, 64)));

        // No more than the same stages rendering natively at the internal size hold.
        let (native, _) = post_bytes_beside_taa(&gpu, internal, 1.0, false);
        assert!(
            upscaled <= native,
            "upscaled {upscaled} bytes vs native at the internal size {native}"
        );
    }
}
