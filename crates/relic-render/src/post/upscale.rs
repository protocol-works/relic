//! The render scale of [`EffectComposer`] and the sizes temporal upscaling works at.
//!
//! While TAA upscales ([`super::TaaConfig::upscale`]) and the render scale is below `1`, the
//! scene, its depth and every stage before the TAA resolve run at the scaled size of
//! [`EffectComposer::hdr_target`]; the resolve writes the output size, and tone mapping and the
//! composite run there. Bloom reads the resolve's output, but its pyramid starts at half the
//! scaled size (`post/bloom.rs`). Otherwise everything runs at the output size and the render
//! scale is ignored.

use super::EffectComposer;

/// Smallest render scale: a quarter of the output size on each axis.
pub(crate) const MIN_RENDER_SCALE: f32 = 0.25;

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

impl EffectComposer {
    /// Smallest [`Self::render_scale`]: a quarter of the output size on each axis.
    pub const MIN_RENDER_SCALE: f32 = MIN_RENDER_SCALE;

    /// Renders the scene at `scale` times the output size on each axis while TAA upscales
    /// ([`super::TaaConfig::upscale`]), clamped to [`Self::MIN_RENDER_SCALE`]`..=1.0` (a
    /// non-finite `scale` means `1.0`). The resolve then reconstructs the output size from the
    /// jittered frames, and mesh materials (standard, skinned, VAT) sample their textures with a
    /// mip bias of `log2(scale)` so they stay as sharp as at full resolution.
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

    /// Sizes the composer for an output of `(width, height)` (clamped to `>= 1`): the HDR scene
    /// target is the output size, or the output scaled by [`Self::render_scale`] while TAA
    /// upscales. Reallocates and invalidates cached attachments only when a size changes, and
    /// returns `true` if it did.
    pub fn ensure_output_size(&mut self, device: &wgpu::Device, width: u32, height: u32) -> bool {
        self.targets_released = false;
        let output = (width.max(1), height.max(1));
        let (w, h) = if self.config.taa.upscales() {
            (
                scaled_extent(output.0, self.render_scale),
                scaled_extent(output.1, self.render_scale),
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
    /// output it reconstructs while [`Self::taa_upscaling`].
    #[inline]
    #[must_use]
    pub fn output_size(&self) -> (u32, u32) {
        self.output_size
    }

    /// Whether TAA upscales this composer's frames: it is enabled with
    /// [`super::TaaConfig::upscale`] and the scene renders below the output size.
    #[must_use]
    pub fn taa_upscaling(&self) -> bool {
        self.config.taa.upscales() && self.hdr_size() != self.output_size
    }

    /// Mip bias that mesh materials (standard, skinned, VAT) sample their textures with: `log2`
    /// of the render scale while TAA upscales, so the textures of the low-resolution frames are
    /// as sharp as at the output resolution, and `0` otherwise.
    #[must_use]
    pub fn texture_lod_bias(&self) -> f32 {
        if self.taa_upscaling() {
            0.5 * self.taa_input_area().log2()
        } else {
            0.0
        }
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

    /// Size of the TAA resolve's output: the output size while upscaling, the HDR size
    /// otherwise.
    pub(super) fn taa_output_size(&self) -> (u32, u32) {
        if self.taa_upscaling() {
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

    use super::scaled_extent;
    #[cfg(feature = "postfx-extended")]
    use crate::post::{
        BloomConfig, BokehConfig, ContactShadowConfig, EffectComposer, LightShaftConfig,
        PostProcessConfig, SsrConfig, TaaConfig,
    };
    #[cfg(feature = "postfx-extended")]
    use crate::{GpuContext, OffscreenTarget, Renderer, TargetFormats};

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
