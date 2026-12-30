//! [`Renderer`] integration hooks for [`crate::SdfShadowsPass`].

use relic_core::{Camera, Scene};

use super::Renderer;

impl Renderer {
    /// Whether a [`crate::SdfShadowsPass`] has been lazily allocated on this renderer (remains
    /// `false` with zero VRAM / zero pipelines while [`Scene::global_sdf`] is inactive).
    #[inline]
    #[must_use]
    pub fn has_sdf_shadows_pass(&self) -> bool {
        self.sdf_shadows.is_some()
    }

    /// Per-frame telemetry from the active [`crate::SdfShadowsPass`], if allocated.
    #[inline]
    #[must_use]
    pub fn sdf_shadows_stats(&self) -> Option<crate::SdfShadowsStats> {
        self.sdf_shadows.as_ref().map(crate::SdfShadowsPass::stats)
    }

    /// Returns `true` when the main view shades [`Scene::directional_light`] soft shadows via
    /// [`crate::SdfShadowsPass`] (`replace_directional_shadow_map == true`), suppressing redundant
    /// CSM shadow-map rasterization.
    #[inline]
    pub(super) fn uses_sdf_shadows_for_primary_sun(&self, scene: &Scene) -> bool {
        self.offscreen.pass.is_none()
            && scene.global_sdf.as_ref().is_some_and(|vol| {
                let cfg = vol.config.sanitized();
                cfg.enabled && cfg.shadow_intensity > 0.0 && cfg.replace_directional_shadow_map
            })
    }

    #[inline]
    pub(super) fn has_active_sdf_shadows(&self) -> bool {
        self.offscreen.pass.is_none()
            && self
                .sdf_shadows
                .as_ref()
                .is_some_and(crate::SdfShadowsPass::has_draws)
    }

    pub(super) fn prepare_sdf_shadows(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene,
        camera: &Camera,
        target_size: [u32; 2],
    ) {
        let active = scene
            .global_sdf
            .as_ref()
            .is_some_and(|v| v.config.sanitized().active());
        if active {
            let render_origin = self.floating_origin.active_origin.0;
            let pass = self.sdf_shadows.get_or_insert_with(|| {
                crate::SdfShadowsPass::with_hook(device, self.formats, self.color_hook.as_ref())
            });
            pass.prepare(
                device,
                queue,
                scene,
                camera,
                render_origin,
                self.formats,
                target_size,
                self.hdr_output,
            );
        } else if let Some(pass) = &mut self.sdf_shadows {
            pass.clear_frame();
        }
    }
}
