//! Scene texture upload cache ([`TextureCache`]) keyed by [`Texture2D::content_id`].
//!
//! [`Texture2D::content_id`]: relic_core::Texture2D::content_id

use std::collections::HashMap;

use relic_core::{Scene, TextureId};

use super::Cached;
use crate::texture::{GpuTexture2D, MipGenerator};

/// GPU texture cache keyed by [`relic_core::Texture2D::content_id`].
///
/// Each texture is uploaded once, on first use, together with its mip chain: stored levels are
/// copied as-is and missing ones are rendered by the shared [`MipGenerator`], whose pipelines are
/// compiled the first time a mipmapped texture is uploaded. Like the renderer's other lazily
/// created passes, the generator belongs to one renderer, so each viewport of a pool compiles its
/// own on first use.
#[derive(Debug, Default)]
pub(super) struct TextureCache {
    pub(super) map: HashMap<u64, Cached<GpuTexture2D>>,
    mips: MipGenerator,
}

impl TextureCache {
    /// Uploads (on first use) and returns the `content_id` of the texture registered at `id`.
    pub(super) fn resolve(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene,
        id: Option<TextureId>,
        frame: u64,
    ) -> Option<u64> {
        let tex = scene.texture(id?)?;
        let key = tex.content_id();
        let mips = &self.mips;
        let entry = self.map.entry(key).or_insert_with(|| {
            let gpu = mips.upload(device, queue, "relic-scene-texture", tex);
            Cached::new(gpu, frame)
        });
        entry.last_used = frame;
        Some(key)
    }

    pub(super) fn get(&self, key: Option<u64>) -> Option<&GpuTexture2D> {
        self.map.get(&key?).map(|c| &c.value)
    }
}
