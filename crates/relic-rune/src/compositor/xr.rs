//! Opt-in (`feature = "xr"`) stereoscopic [`RelicFrame::present_stereo_scene`] integration on top
//! of [`ViewportPool::encode_slot_stereo`].

use relic::prelude::{PostProcessConfig, RenderStats, Scene, StereoDisplayMode, XrStereoViews};

use super::{RelicFrame, taa_wants_frames};

impl RelicFrame<'_> {
    /// Encodes a stereoscopic [`Scene`] from `stereo_views` into `slot` when `slot` is mounted in
    /// the current frame — preparing scene lighting and the shadow atlas **once** across both eyes
    /// in a single [`relic::wgpu::CommandEncoder`] and compositing with `display_mode` — returning
    /// its combined [`RenderStats`].
    pub fn present_stereo_scene(
        &mut self,
        slot: u32,
        scene: &Scene,
        stereo_views: &XrStereoViews,
        display_mode: StereoDisplayMode,
        postfx: Option<PostProcessConfig>,
    ) -> Option<RenderStats> {
        let px_size = self.slot_pixel_size(slot)?;
        self.pool.set_slot_post_processing(slot, postfx);
        self.pool.encode_slot_stereo(
            slot,
            self.device,
            self.queue,
            self.encoder,
            scene,
            stereo_views,
            display_mode,
            px_size,
            self.surface_format,
        );
        if self.layer_format != self.surface_format {
            self.pool
                .prepare_slot_blit(slot, self.device, self.layer_format);
        }
        self.animating |= taa_wants_frames(self.pool, slot, rune::is_headless());
        self.pool.slot_stats(slot)
    }
}
