//! [`Renderer`] integration hooks for [`crate::DynamicGiPass`] (`--features dynamic-gi`).

use relic_core::Scene;

use super::Renderer;

impl Renderer {
    /// Whether a world-space [`crate::DynamicGiPass`] has been lazily allocated on this renderer
    /// (remains `false` with zero VRAM / zero pipelines while dynamic GI is disabled).
    #[inline]
    pub fn has_dynamic_gi_pass(&self) -> bool {
        self.dynamic_gi.is_some()
    }

    /// Per-frame telemetry from the active [`crate::DynamicGiPass`], if allocated.
    #[inline]
    pub fn dynamic_gi_stats(&self) -> Option<crate::dynamic_gi::DynamicGiStats> {
        self.dynamic_gi
            .as_ref()
            .map(crate::dynamic_gi::DynamicGiPass::stats)
    }

    /// Resets accumulated temporal probe hysteresis on [`crate::DynamicGiPass`], if allocated.
    pub fn reset_dynamic_gi_history(&mut self) {
        if let Some(pass) = &mut self.dynamic_gi {
            pass.reset_history();
        }
    }

    pub(super) fn prepare_dynamic_gi(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene,
        worlds: &[glam::Mat4],
        camera: &relic_core::Camera,
        target_size: [u32; 2],
    ) {
        if let Some(gi_cfg) = scene.dynamic_gi.as_ref().filter(|g| g.active()) {
            let render_origin = self.floating_origin.active_origin.0;
            let pass = self.dynamic_gi.get_or_insert_with(|| {
                crate::dynamic_gi::DynamicGiPass::with_hook(
                    device,
                    self.formats,
                    self.color_hook.as_ref(),
                )
            });
            pass.prepare(
                device,
                queue,
                (scene, worlds, render_origin),
                gi_cfg,
                camera,
                self.formats,
                target_size,
                self.hdr_output,
                self.direct_exposure,
            );
        } else if let Some(pass) = &mut self.dynamic_gi {
            pass.clear_frame();
        }
    }
}
