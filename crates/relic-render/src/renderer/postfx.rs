//! [`Renderer`] passes that feed [`EffectComposer`] stages with scene geometry: the selection
//! outline silhouette mask and the screen-space reflection surface prepass.

use relic_core::{Camera, Scene};

use super::Renderer;
use crate::post::EffectComposer;

/// Direction toward the light that casts contact shadows: the scene's directional light, or
/// `None` when it adds no radiance and so casts no shadow.
pub(super) fn contact_shadow_light(scene: &Scene) -> Option<glam::Vec3> {
    let light = &scene.directional_light;
    (light.intensity > 0.0).then_some(light.direction)
}

impl Renderer {
    pub(super) fn encode_outline_mask_if_needed(
        &self,
        composer: &mut EffectComposer,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        _scene: &Scene,
        camera: &Camera,
    ) -> bool {
        let outline_cfg = composer.config().outline;
        if !outline_cfg.enabled || outline_cfg.thickness_px <= 0.0 || !self.has_outlined_draws() {
            composer.release_outline_attachments();
            return false;
        }
        composer.prepare_outline_mask(device);
        let outline_pipe = composer.outline_pipeline(device);
        outline_pipe.upload_camera(queue, camera);
        if !self.vat_state.outline_draws.is_empty()
            && let Some(vat_pass) = &self.vat_pass
        {
            vat_pass.upload_outline_camera(queue, camera);
        }
        let Some(mut mask_pass) = composer.begin_outline_mask(encoder) else {
            return false;
        };
        for (key, range) in &self.outline_mesh_draws {
            if let Some(batch) = self.batches.get(key) {
                outline_pipe.draw_instanced(&mut mask_pass, &batch.pass, range.clone());
            }
        }
        if let Some(skinned_pass) = &self.skinned_pass {
            for range in &self.outline_skinned_draws {
                skinned_pass.draw_outline_mask_range(outline_pipe, &mut mask_pass, range.clone());
            }
        }
        if let Some(vat_pass) = &self.vat_pass {
            for d in &self.vat_state.outline_draws {
                vat_pass.draw_outline_mask(
                    &mut mask_pass,
                    d.carrier,
                    d.source_slot,
                    d.range.clone(),
                );
            }
        }
        true
    }

    /// Stamps every opaque instanced mesh drawn this frame into `composer`'s screen-space
    /// reflection surface prepass. Does nothing (and allocates nothing) while SSR is disabled.
    pub(super) fn encode_ssr_surface_if_needed(
        &self,
        composer: &mut EffectComposer,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        camera: &Camera,
    ) {
        if !composer.prepare_ssr_surface(device) {
            return;
        }
        let Some(surface_pipe) = composer.ssr_surface_pipeline() else {
            return;
        };
        surface_pipe.upload_camera(queue, camera);
        let Some(mut pass) = composer.begin_ssr_surface(encoder) else {
            return;
        };
        for draw in &self.opaque_draws {
            if let Some(batch) = self.batches.get(&draw.key) {
                surface_pipe.draw_instanced(&mut pass, &batch.pass, draw.range.clone());
            }
        }
    }
}
