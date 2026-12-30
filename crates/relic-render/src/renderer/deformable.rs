//! Lazy [`DeformableSurfacePass`] integration on [`Renderer`].

use relic_core::{Camera, Scene};

use super::Renderer;
use crate::deformable::DeformableSurfacePass;
use crate::mesh::SceneLighting;

impl Renderer {
    /// Whether a [`DeformableSurfacePass`] has been lazily allocated on this renderer (remains
    /// `false` with zero compiled pipelines and zero VRAM while no deformable surface is active).
    #[inline]
    pub fn has_deformable_surface_pass(&self) -> bool {
        self.deformable.is_some()
    }

    pub(super) fn prepare_deformable_surface(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene,
        camera: &Camera,
        lighting: &SceneLighting,
    ) {
        if let Some(field) = scene.deformable_surface().filter(|f| f.config().enabled) {
            let ao = self.floating_origin.active_origin.0;
            let origin_shift = relic_core::glam::Vec3::new(ao.x as f32, ao.y as f32, ao.z as f32);
            let pass = self.deformable.get_or_insert_with(|| {
                DeformableSurfacePass::with_hook(device, self.formats, self.color_hook.as_ref())
            });
            pass.prepare(
                device,
                queue,
                scene,
                field,
                camera,
                self.formats,
                &self.shadow_atlas,
                lighting,
                origin_shift,
                self.hdr_output,
            );
        } else if let Some(pass) = &mut self.deformable {
            pass.clear_frame();
        }
    }
}
