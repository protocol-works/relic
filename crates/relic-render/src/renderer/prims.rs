//! Per-frame upload of the line, sprite and point instances collected by [`Renderer`].

use relic_core::{Camera, Fog};

use crate::context::TargetFormats;
use crate::irradiance_volume::LitFrameBindings;
use crate::line::LinePass;
use crate::points::PointsPass;
use crate::sprite::SpritePass;

use super::Renderer;

impl Renderer {
    /// Uploads this frame's lines, sprites and points, creating each pass on first use, and
    /// points the three passes and the main view's mirrors at the probe volume of `lit`.
    pub(super) fn upload_prims(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        camera: &Camera,
        formats: TargetFormats,
        fog: Option<Fog>,
        lit: &LitFrameBindings,
    ) {
        let volume = lit.irradiance.as_ref();
        let tint_fog = lit.tints_fog();
        self.offscreen.set_mirror_probe_light(device, queue, lit);
        if !self.line_verts.is_empty() {
            let lines = self
                .lines
                .get_or_insert_with(|| LinePass::new(device, formats, 4096));
            lines.ensure_capacity(device, self.line_verts.len());
            lines.upload(queue, camera, fog, &self.line_verts);
            lines.set_probe_light(device, queue, volume, tint_fog);
        } else if let Some(lines) = &mut self.lines {
            lines.upload(queue, camera, fog, &[]);
            lines.set_probe_light(device, queue, volume, tint_fog);
        }

        if !self.sprite_instances.is_empty() {
            let sprites = self
                .sprites
                .get_or_insert_with(|| SpritePass::new(device, formats, 256));
            sprites.ensure_capacity(device, self.sprite_instances.len());
            sprites.upload(queue, camera, fog, &self.sprite_instances);
            sprites.set_probe_light(device, queue, volume, tint_fog);
        } else if let Some(sprites) = &mut self.sprites {
            sprites.upload(queue, camera, fog, &[]);
            sprites.set_probe_light(device, queue, volume, tint_fog);
        }

        // Constant-size points measure pixels of the image shown, which while TAA upscales the
        // main view is the output, not the smaller target the scene renders into.
        let point_viewport = match self.lit_frame.upscaled_output {
            Some(output) if self.offscreen.pass.is_none() => output,
            _ => self.viewport,
        };
        if !self.point_instances.is_empty() {
            let points = self
                .points
                .get_or_insert_with(|| PointsPass::new(device, formats, 1024));
            points.ensure_capacity(device, self.point_instances.len());
            points.upload(queue, camera, point_viewport, fog, &self.point_instances);
            points.set_probe_light(device, queue, volume, tint_fog);
        } else if let Some(points) = &mut self.points {
            points.upload(queue, camera, point_viewport, fog, &[]);
            points.set_probe_light(device, queue, volume, tint_fog);
        }
    }
}
