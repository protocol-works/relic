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
        encoder: Option<&mut wgpu::CommandEncoder>,
        camera: &Camera,
        right_camera: Option<&Camera>,
        formats: TargetFormats,
        fog: Option<Fog>,
        lit: &LitFrameBindings,
    ) {
        let mut uploader =
            crate::upload::BufferUploader::new(&mut self.staging_belt, encoder, queue);
        let volume = lit.irradiance.as_ref();
        let tint_fog = lit.tints_fog();
        self.offscreen
            .set_mirror_probe_light(device, &mut uploader, lit);
        if !self.line_verts.is_empty() {
            let lines = self
                .lines
                .get_or_insert_with(|| LinePass::new(device, formats, 4096));
            lines.ensure_capacity(device, self.line_verts.len());
            lines.upload_with(&mut uploader, camera, fog, &self.line_verts);
            lines.set_probe_light(device, &mut uploader, volume, tint_fog);
        } else if let Some(lines) = &mut self.lines {
            lines.upload_with(&mut uploader, camera, fog, &[]);
            lines.set_probe_light(device, &mut uploader, volume, tint_fog);
        }

        if !self.sprite_instances.is_empty() {
            let sprites = self
                .sprites
                .get_or_insert_with(|| SpritePass::new(device, formats, 256));
            sprites.ensure_capacity(device, self.sprite_instances.len());
            sprites.upload_with(&mut uploader, camera, fog, &self.sprite_instances);
            sprites.set_probe_light(device, &mut uploader, volume, tint_fog);
        } else if let Some(sprites) = &mut self.sprites {
            sprites.upload_with(&mut uploader, camera, fog, &[]);
            sprites.set_probe_light(device, &mut uploader, volume, tint_fog);
        }

        // Constant-size points measure pixels of the image shown, which while TAA upscales the
        // main view is the output, not the smaller target the scene renders into.
        let point_viewport = match self.lit_frame.upscaled_output {
            Some(output) if self.offscreen.pass.is_none() => output,
            _ => self.viewport,
        };
        #[cfg(feature = "wide-lines")]
        self.wide_lines.upload_with(
            device,
            &mut uploader,
            camera,
            (
                point_viewport[0].max(1.0) as u32,
                point_viewport[1].max(1.0) as u32,
            ),
            formats,
            fog,
        );
        if !self.point_instances.is_empty() {
            let mv = self.multiview_mask;
            let points = self
                .points
                .get_or_insert_with(|| PointsPass::new_with_multiview(device, formats, 1024, mv));
            points.ensure_capacity(device, self.point_instances.len());
            points.upload_with_right(
                &mut uploader,
                camera,
                right_camera,
                point_viewport,
                fog,
                &self.point_instances,
            );
            points.set_probe_light(device, &mut uploader, volume, tint_fog);
        } else if let Some(points) = &mut self.points {
            points.upload_with_right(
                &mut uploader,
                camera,
                right_camera,
                point_viewport,
                fog,
                &[],
            );
            points.set_probe_light(device, &mut uploader, volume, tint_fog);
        }
    }
}
