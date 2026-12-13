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
///
/// Offscreen render targets live beside the uploads under keys of their own: a [`TextureId`]
/// bound with [`Self::bind_target`] resolves to its target instead of the scene texture.
#[derive(Debug, Default)]
pub(super) struct TextureCache {
    pub(super) map: HashMap<u64, Cached<GpuTexture2D>>,
    mips: MipGenerator,
    targets: HashMap<u64, GpuTexture2D>,
    bound_targets: HashMap<TextureId, u64>,
    hidden_target: Option<u64>,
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
        let id = id?;
        // A target is never sampled by the view being rendered into it; that view, like one
        // drawn before the target exists, reads the scene's placeholder texel instead.
        if let Some(&key) = self.bound_targets.get(&id)
            && self.hidden_target != Some(key)
            && self.targets.contains_key(&key)
        {
            return Some(key);
        }
        let tex = scene.texture(id)?;
        let key = tex.content_id();
        let mips = &self.mips;
        let entry = self.map.entry(key).or_insert_with(|| {
            let gpu = mips.upload(device, queue, "relic-scene-texture", tex);
            Cached::new(gpu, frame)
        });
        entry.last_used = frame;
        Some(key)
    }

    /// Uploads `texture` as a GPU texture the caller keeps, with its mip chain.
    pub(super) fn upload(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        label: &str,
        texture: &relic_core::Texture2D,
    ) -> GpuTexture2D {
        self.mips.upload(device, queue, label, texture)
    }

    pub(super) fn get(&self, key: Option<u64>) -> Option<&GpuTexture2D> {
        let key = key?;
        match self.map.get(&key) {
            Some(cached) => Some(&cached.value),
            None => self.targets.get(&key),
        }
    }

    /// Registers the color texture of an offscreen render target under `key`.
    pub(super) fn insert_target(&mut self, key: u64, texture: GpuTexture2D) {
        self.targets.insert(key, texture);
    }

    /// Forgets the render target registered under `key`.
    pub(super) fn remove_target(&mut self, key: u64) {
        self.targets.remove(&key);
    }

    /// Forgets which scene textures stand for render targets (the bindings of the last frame).
    pub(super) fn unbind_targets(&mut self) {
        self.bound_targets.clear();
    }

    /// Makes scene texture `id` resolve to the render target registered under `key`.
    pub(super) fn bind_target(&mut self, id: TextureId, key: u64) {
        self.bound_targets.insert(id, key);
    }

    /// Hides the target under `key` from [`Self::resolve`] while a view is rendered into it
    /// (`None` shows every target again).
    pub(super) fn hide_target(&mut self, key: Option<u64>) {
        self.hidden_target = key;
    }
}
