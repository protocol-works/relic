//! Textures whose only copy is the one on the GPU ([`Renderer::keep_textures`]), what carries them
//! from one renderer to the next ([`KeptTextures`]), and what is drawn for one that is gone.

use std::collections::HashMap;

use relic_core::{Scene, Texture2D, TextureFilter, TextureLife};

use super::{Cached, TextureCache};
use crate::renderer::Renderer;
use crate::texture::GpuTexture2D;

/// Key under which [`TextureCache::get`] finds the stand-in for a texture that is gone. Revisions
/// count up from one and render targets down from just below it, so nothing else has it.
const STAND_IN: u64 = u64::MAX;

/// The textures a [`Renderer`] kept when it was dropped, for the one that takes its place on the
/// same device ([`Renderer::take_kept_textures`], [`Renderer::adopt_kept_textures`]).
#[derive(Debug, Default)]
pub struct KeptTextures {
    textures: Vec<(u64, GpuTexture2D, TextureLife)>,
    linear_copies: Vec<(u64, u64)>,
}

impl KeptTextures {
    /// Whether there are none.
    pub fn is_empty(&self) -> bool {
        self.textures.is_empty()
    }
}

/// What [`TextureCache`] knows about released textures.
#[derive(Debug, Default)]
pub(super) struct Kept {
    /// Uploads that are the only copy of a texture, by key, until its last handle is dropped.
    lives: HashMap<u64, TextureLife>,
    /// Released textures that were asked for and are not on this device, with the frame they were
    /// last asked for in.
    missing: HashMap<u64, u64>,
    /// The checkerboard drawn for them, once there has been one.
    stand_in: Option<GpuTexture2D>,
}

impl Kept {
    /// Whether the upload under `key` is the only copy of a texture that is still in use.
    pub(super) fn holds(&self, key: u64) -> bool {
        self.lives.get(&key).is_some_and(TextureLife::is_alive)
    }

    /// Notes that the missing texture under `key` was asked for; `false` when none is missing.
    pub(super) fn touch_missing(&mut self, key: u64, frame: u64) -> bool {
        match self.missing.get_mut(&key) {
            Some(last_used) => {
                *last_used = frame;
                true
            }
            None => false,
        }
    }

    /// Forgets what is no longer in use.
    pub(super) fn evict(&mut self, fresh: impl Fn(u64) -> bool) {
        self.lives.retain(|_, life| life.is_alive());
        self.missing.retain(|_, last_used| fresh(*last_used));
    }

    pub(super) fn stand_in(&self, key: u64) -> Option<&GpuTexture2D> {
        self.stand_in.as_ref().filter(|_| key == STAND_IN)
    }
}

impl TextureCache {
    /// Marks the upload of `texture` as the only copy there will be, so nothing but the end of the
    /// texture drops it. `false`, and nothing is marked, unless the upload is complete: at full
    /// size, with its mip chain made.
    fn keep(&mut self, texture: &Texture2D) -> bool {
        let key = texture.content_id();
        let copy = self.linear_copies.get(&key).copied();
        let whole = |key: u64| {
            let pending = self.pending_mips.iter().any(|item| item.key == key);
            !pending
                && self.map.get(&key).is_some_and(|cached| {
                    let size = (cached.value.width(), cached.value.height());
                    size == (texture.width(), texture.height())
                })
        };
        if !whole(key) || copy.is_some_and(|copy| !whole(copy)) {
            return false;
        }
        for key in std::iter::once(key).chain(copy) {
            self.kept.lives.insert(key, texture.life());
        }
        true
    }

    /// The key of the checkerboard that stands in for the released texture under `key`, which this
    /// device does not have.
    pub(super) fn resolve_missing(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        key: u64,
        frame: u64,
    ) -> u64 {
        self.kept.missing.insert(key, frame);
        if self.kept.stand_in.is_none() {
            let checks = Texture2D::checkerboard(8, 8, 0xff00ff, 0x000000)
                .with_filter(TextureFilter::Nearest);
            let label = "relic-missing-texture";
            self.kept.stand_in = Some(self.mips.upload(device, queue, label, &checks));
        }
        STAND_IN
    }

    /// How many released textures were lately asked for that this device does not have.
    pub(in crate::renderer) fn missing(&self) -> u32 {
        self.kept.missing.len() as u32
    }

    fn take_kept(&mut self) -> KeptTextures {
        let mut taken = KeptTextures::default();
        for (key, life) in self.kept.lives.drain() {
            if life.is_alive()
                && let Some(cached) = self.map.remove(&key)
            {
                taken.textures.push((key, cached.value, life));
            }
        }
        let has = |key: u64| taken.textures.iter().any(|(k, ..)| *k == key);
        taken.linear_copies = (self.linear_copies.iter())
            .filter(|&(key, copy)| has(*key) && has(*copy))
            .map(|(key, copy)| (*key, *copy))
            .collect();
        taken
    }

    fn adopt_kept(&mut self, kept: KeptTextures, frame: u64) {
        for (key, texture, life) in kept.textures {
            self.kept.missing.remove(&key);
            self.kept.lives.insert(key, life);
            self.map.insert(key, Cached::new(texture, frame));
        }
        self.linear_copies.extend(kept.linear_copies);
    }
}

impl Renderer {
    /// Makes this renderer's copies of `scene`'s textures the only ones: every texture of the
    /// scene that is on the GPU, complete and at full size, is kept there until its last handle is
    /// dropped, and its pixels are released from the scene ([`Texture2D::release_pixels`]).
    /// Returns the bytes of pixels the scene let go of. They are free once the other handles of
    /// those textures, in another scene or in a loader's cache, have let go too
    /// ([`Self::keep_texture`]).
    ///
    /// Call it after [`Self::warm_scene`] has uploaded the scene's textures; textures that are not
    /// uploaded yet keep their pixels and can be kept later. A host whose main memory is the
    /// tightest limit, such as a browser with its 4 GiB for a 32-bit program, loads scene by scene
    /// this way and never holds more than one scene's pixels.
    ///
    /// The price is GPU memory: a kept texture is never evicted, however long it is not drawn, and
    /// a [`crate::TextureBudget`] set later does not shrink it. It belongs to this renderer:
    /// another one, or this one's successor after a lost device, draws a magenta checkerboard for
    /// it and counts it in [`crate::RenderStats::missing_textures`], and the host has to load the
    /// texture again. [`crate::ViewportPool`] hands kept textures on when it replaces a renderer
    /// on the same device.
    pub fn keep_textures(&mut self, scene: &mut Scene) -> u64 {
        scene.release_texture_pixels(|texture| self.textures.keep(texture))
    }

    /// [`Self::keep_textures`] for one handle of a texture outside a scene. Returns whether its
    /// pixels were released: `false` leaves `texture` as it was.
    pub fn keep_texture(&mut self, texture: &mut Texture2D) -> bool {
        texture.has_pixels() && self.textures.keep(texture) && texture.release_pixels()
    }

    /// How many released textures were asked for within the last few seconds, by drawing or by
    /// warming, that this renderer does not have ([`crate::RenderStats::missing_textures`]).
    pub fn missing_textures(&self) -> u32 {
        self.textures.missing()
    }

    /// Takes the textures only this renderer has out of it, before it is dropped. Finish its
    /// submitted work first.
    pub fn take_kept_textures(&mut self) -> KeptTextures {
        let kept = self.textures.take_kept();
        self.forget_texture_bindings();
        kept
    }

    /// Goes on keeping `kept`, which another renderer on the same device kept until now.
    pub fn adopt_kept_textures(&mut self, kept: KeptTextures) {
        self.textures.adopt_kept(kept, self.frame);
        self.forget_texture_bindings();
    }
}

#[cfg(test)]
mod tests {
    use relic_core::{BoxGeometry, DetailMap, Mesh, StandardMaterial};

    use super::*;
    use crate::{GpuContext, TargetFormats, TextureBudget, WarmBudget};

    /// A box with a colour map of `size` texels that is also its detail map, so the texture is
    /// uploaded as colour and as data.
    fn scene(size: u32) -> Scene {
        let mut scene = Scene::new();
        let map = scene.add_texture(Texture2D::checkerboard(size, 4, 0xffffff, 0x203040));
        let material = StandardMaterial::default()
            .with_albedo_map(map)
            .with_detail_map(DetailMap::new(map));
        scene.add_mesh(Mesh::new(BoxGeometry::cube(1.0), material));
        scene
    }

    fn warmed(gpu: &GpuContext, scene: &Scene) -> Renderer {
        let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());
        renderer.warm_scene(&gpu.device, &gpu.queue, scene, WarmBudget::unlimited());
        renderer
    }

    /// Asks for the scene's one texture, as colour and as data.
    fn resolve(gpu: &GpuContext, renderer: &mut Renderer, scene: &Scene) -> [Option<u64>; 2] {
        let id = Some(relic_core::TextureId::from_raw(0));
        let textures = &mut renderer.textures;
        [
            textures.resolve(&gpu.device, &gpu.queue, scene, id, 0),
            textures.resolve_linear(&gpu.device, &gpu.queue, scene, id, 0),
        ]
    }

    #[test]
    fn kept_textures_release_their_pixels_and_outlast_eviction_and_a_new_budget() {
        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let mut scene = scene(64);
        let mut handle = scene.textures()[0].clone();
        let mut renderer = warmed(&gpu, &scene);
        let before = resolve(&gpu, &mut renderer, &scene);
        assert_eq!(renderer.keep_textures(&mut scene), 64 * 64 * 4);
        assert_eq!(renderer.keep_textures(&mut scene), 0, "already released");
        assert!(!scene.textures()[0].has_pixels());
        assert!(handle.has_pixels());
        assert!(renderer.keep_texture(&mut handle));
        assert!(!handle.has_pixels());

        renderer.textures.evict(|_| false);
        renderer.set_texture_budget(TextureBudget::new().with_max_texture_dim(8));
        assert_eq!(resolve(&gpu, &mut renderer, &scene), before);
        assert_eq!(renderer.textures.missing(), 0);
        let gpu_copy = renderer.textures.get(before[0]).expect("kept");
        assert_eq!(gpu_copy.width(), 64, "a later budget does not shrink it");

        // Once nothing refers to the texture any more it goes the way of any other.
        drop((scene, handle));
        renderer.textures.evict(|_| false);
        assert_eq!(renderer.textures.map.len(), 0);
    }

    #[test]
    fn an_upload_that_is_not_whole_is_not_kept() {
        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let mut scene = scene(64);
        let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());
        assert_eq!(renderer.keep_textures(&mut scene), 0, "not uploaded");
        renderer.set_texture_budget(TextureBudget::new().with_max_texture_dim(8));
        renderer.warm_scene(&gpu.device, &gpu.queue, &scene, WarmBudget::unlimited());
        assert_eq!(renderer.keep_textures(&mut scene), 0, "uploaded smaller");
        assert!(scene.textures()[0].has_pixels());
    }

    #[test]
    fn another_renderer_adopts_kept_textures_and_shows_a_checkerboard_without_them() {
        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let mut scene = scene(64);
        let mut first = warmed(&gpu, &scene);
        let before = resolve(&gpu, &mut first, &scene);
        first.keep_textures(&mut scene);

        let mut second = Renderer::new(&gpu.device, TargetFormats::default());
        assert_eq!(resolve(&gpu, &mut second, &scene), [Some(STAND_IN); 2]);
        assert!(second.textures.get(Some(STAND_IN)).is_some());
        assert_eq!(second.textures.missing(), 1);
        // Warming does not wait for what will never come.
        let budget = WarmBudget::unlimited().with_max_textures(0);
        assert!(
            second
                .warm_scene(&gpu.device, &gpu.queue, &scene, budget)
                .complete
        );

        let kept = first.take_kept_textures();
        assert!(!kept.is_empty());
        assert!(first.take_kept_textures().is_empty());
        second.adopt_kept_textures(kept);
        assert_eq!(resolve(&gpu, &mut second, &scene), before);
        assert_eq!(second.textures.missing(), 0);
    }
}
