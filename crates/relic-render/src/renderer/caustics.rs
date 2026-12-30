//! [`Renderer`] integration hooks for [`crate::SpectralCausticsPass`] (`--features water`).

use relic_core::{Camera, Scene};

use super::Renderer;
use crate::mesh::SceneLighting;

impl Renderer {
    /// Whether a [`crate::SpectralCausticsPass`] has been lazily allocated on this renderer
    /// (remains `false` with zero VRAM / zero pipelines while spectral caustics are disabled).
    #[inline]
    #[must_use]
    pub fn has_spectral_caustics_pass(&self) -> bool {
        self.spectral_caustics.is_some()
    }

    /// Per-frame telemetry from the active [`crate::SpectralCausticsPass`], if allocated.
    #[inline]
    #[must_use]
    pub fn spectral_caustics_stats(&self) -> Option<crate::caustics::SpectralCausticsStats> {
        self.spectral_caustics
            .as_ref()
            .map(crate::caustics::SpectralCausticsPass::stats)
    }

    /// Forces the non-compute analytical Cauchy fallback on [`crate::SpectralCausticsPass`],
    /// allocating the pass if needed.
    pub fn set_spectral_caustics_force_fallback(&mut self, force_fallback: bool) {
        let device = self.device.clone();
        let formats = self.formats;
        let hook = self.color_hook.as_ref();
        let pass = self.spectral_caustics.get_or_insert_with(|| {
            crate::caustics::SpectralCausticsPass::with_hook(&device, formats, hook)
        });
        pass.set_force_fallback(force_fallback);
    }

    pub(super) fn prepare_spectral_caustics(
        &mut self,
        device: &wgpu::Device,
        scene: &Scene,
        worlds: &[glam::Mat4],
        camera: &Camera,
        lighting: &SceneLighting,
        target_size: [u32; 2],
    ) {
        if scene.caustics_active()
            && let Some(cfg) = scene.caustics.as_ref()
        {
            let pass = self.spectral_caustics.get_or_insert_with(|| {
                crate::caustics::SpectralCausticsPass::with_hook(
                    device,
                    self.formats,
                    self.color_hook.as_ref(),
                )
            });
            pass.prepare(
                device,
                (scene, worlds),
                cfg,
                camera,
                lighting,
                &self.shadow_atlas,
                self.formats,
                target_size,
                self.hdr_output,
                self.direct_exposure,
            );
        } else if let Some(pass) = &mut self.spectral_caustics {
            pass.clear_frame();
        }
    }
}
