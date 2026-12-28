//! Textures whose only copy is the one on the GPU ([`Renderer::keep_textures`]), what carries them
//! from one renderer to the next ([`KeptTextures`]), and what is drawn for one that is gone.

use std::collections::HashMap;

use relic_core::{Scene, Texture2D, TextureFilter, TextureLife};

use super::{Cached, PendingUpload, TextureCache};
use crate::renderer::Renderer;
use crate::texture::GpuTexture2D;

/// Key under which [`TextureCache::get`] finds the stand-in for a texture that is gone. Revisions
/// count up from one and render targets down from just below it, so nothing else has it.
pub(in crate::renderer) const STAND_IN: u64 = u64::MAX;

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

    /// Lets go of textures that nothing refers to any more.
    pub(in crate::renderer) fn drop_unused(&mut self) {
        self.textures.retain(|(.., life)| life.is_alive());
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

    /// Notes that the texture under `key` is on this device again.
    pub(super) fn found(&mut self, key: u64) {
        self.missing.remove(&key);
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
    /// Marks the uploads of `texture`, read as colour and read as data, as the only copies there
    /// will be, so nothing but the end of the texture drops them. `false`, and nothing is marked,
    /// unless one of them is complete: at full size, with its mip chain made. One is enough,
    /// because the other can be made from it ([`Self::resolve_released`]).
    fn keep(&mut self, texture: &Texture2D) -> bool {
        let key = texture.content_id();
        let copy = self.linear_copies.get(&key).copied();
        let mut kept = false;
        for key in std::iter::once(key).chain(copy) {
            if self.is_whole(key, (texture.width(), texture.height())) {
                self.kept.lives.insert(key, texture.life());
                kept = true;
            }
        }
        kept
    }

    /// Whether the upload under `key` has `size` texels and all its levels.
    fn is_whole(&self, key: u64, size: (u32, u32)) -> bool {
        let cached = self.map.get(&key);
        cached.is_some_and(|cached| (cached.value.width(), cached.value.height()) == size)
            && !self.pending_mips.iter().any(|item| item.key == key)
    }

    /// Whether `tex` has no pixels to upload, no upload to copy, and was noted as missing before.
    pub(super) fn is_known_missing(&mut self, tex: &Texture2D, frame: u64) -> bool {
        let key = tex.content_id();
        let is_here = |key: &u64| self.map.contains_key(key);
        let copy = self.linear_copies.get(&key);
        !tex.has_pixels()
            && !is_here(&key)
            && !copy.is_some_and(is_here)
            && self.kept.touch_missing(key, frame)
    }

    /// The key to draw `tex` with, whose pixels are released and which is not resident as it is
    /// asked for: as data if `linear`, as it is flagged if not. When it is resident the other way,
    /// the texels are copied from there on the GPU; otherwise the checkerboard stands in.
    pub(super) fn resolve_released(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        tex: &Texture2D,
        linear: bool,
        frame: u64,
    ) -> u64 {
        let key = tex.content_id();
        let source = if linear {
            Some(key)
        } else {
            self.linear_copies.get(&key).copied()
        };
        let Some(source) = source.and_then(|source| self.map.get(&source)) else {
            return self.resolve_missing(device, queue, key, frame);
        };
        let source = &source.value;
        let copy = source.allocate_reread(device, "relic-scene-texture-reread");
        let work = PendingUpload::Reread {
            source: source.texture().clone(),
            levels: source.reread_levels(),
        };
        let copy_key = if linear {
            let copy = tex.clone().with_srgb(false).content_id();
            self.linear_copies.insert(key, copy);
            copy
        } else {
            key
        };
        self.insert(copy_key, copy, Some(work), frame);
        copy_key
    }

    /// The key of the checkerboard that stands in for the released texture under `key`, which this
    /// device does not have.
    fn resolve_missing(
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
            .filter(|&(_, copy)| has(*copy))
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
        for (key, copy) in kept.linear_copies {
            self.kept.missing.remove(&key);
            self.linear_copies.insert(key, copy);
        }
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
    /// Several renderers can keep the same textures. Warm the scene in each of them first: once
    /// one has kept a texture its pixels are gone, and the others keep the copies they have.
    ///
    /// A texture is kept in whatever way it was read when this is called, as colour or as data
    /// (an sRGB texture used as a detail map, for example, is uploaded as linear). When it is read
    /// the other way later, that copy is made from the kept one on the GPU, with the same texels.
    /// Its smaller mip levels are made anew for the other flag, except supplied and
    /// block-compressed ones, which are copied.
    ///
    /// The price is GPU memory: a kept texture is never evicted, however long it is not drawn, and
    /// a [`crate::TextureBudget`] set later does not shrink it. It belongs to this renderer:
    /// one that has no copy, or this one's successor after a lost device, draws a magenta
    /// checkerboard for it and counts it in [`crate::RenderStats::missing_textures`], until the
    /// host gives it the texture with its pixels again. [`crate::ViewportPool`] hands kept
    /// textures on when it replaces a renderer on the same device.
    pub fn keep_textures(&mut self, scene: &mut Scene) -> u64 {
        scene.release_texture_pixels(|texture| self.textures.keep(texture))
    }

    /// [`Self::keep_textures`] for one handle of a texture outside a scene. Returns whether this
    /// renderer keeps the texture, and so whether the handle is without pixels now: `false` leaves
    /// `texture` as it was.
    pub fn keep_texture(&mut self, texture: &mut Texture2D) -> bool {
        let kept = self.textures.keep(texture);
        if kept {
            texture.release_pixels();
        }
        kept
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

    /// Goes on keeping `kept`, which another renderer on the same device kept until now. Do it before
    /// the first frame: an accumulated picture or a cached reflection does not notice it by itself
    /// (see [`crate::EffectComposer::note_taa_content_changed`]).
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

    #[test]
    fn each_of_several_renderers_keeps_the_copies_it_has() {
        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let mut scene = scene(64);
        let mut handle = scene.textures()[0].clone();
        let (mut first, mut second) = (warmed(&gpu, &scene), warmed(&gpu, &scene));
        let before = resolve(&gpu, &mut second, &scene);
        assert_eq!(first.keep_textures(&mut scene), 64 * 64 * 4);
        assert!(first.keep_texture(&mut handle));
        assert_eq!(second.keep_textures(&mut scene), 0, "nothing left to free");
        assert!(second.keep_texture(&mut handle), "kept all the same");

        second.textures.evict(|_| false);
        assert_eq!(resolve(&gpu, &mut second, &scene), before);
        assert_eq!(second.textures.missing(), 0);
    }

    #[test]
    fn a_missing_texture_that_comes_back_with_its_pixels_is_uploaded() {
        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let whole = scene(64);
        let mut released = scene(4);
        released.replace_texture(relic_core::TextureId::from_raw(0), {
            let mut texture = whole.textures()[0].clone();
            texture.release_pixels();
            texture
        });
        let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());
        assert_eq!(resolve(&gpu, &mut renderer, &released), [Some(STAND_IN); 2]);
        assert_eq!(renderer.missing_textures(), 1);

        let none = WarmBudget::unlimited().with_max_textures(0);
        let progress = renderer.warm_scene(&gpu.device, &gpu.queue, &whole, none);
        assert!(!progress.complete, "there is something to upload");
        let budget = WarmBudget::unlimited();
        let progress = renderer.warm_scene(&gpu.device, &gpu.queue, &whole, budget);
        assert_eq!(progress.uploaded_textures, 2, "as colour and as data");
        assert!(progress.complete);
        assert_eq!(renderer.missing_textures(), 0);
        let here = resolve(&gpu, &mut renderer, &released);
        assert!(!here.contains(&Some(STAND_IN)));
    }

    /// The bytes of level `level` of the texture under `key`, which has 4-byte texels or 16-byte
    /// blocks of 4 x 4.
    fn read(gpu: &GpuContext, renderer: &Renderer, key: Option<u64>, level: u32) -> Vec<u8> {
        let texture = renderer.textures.get(key).expect("resident");
        let (width, height) = texture.mip_size(level);
        let (block, _) = texture.format().block_dimensions();
        let row = width.div_ceil(block) * if block == 1 { 4 } else { 16 };
        let rows = height.div_ceil(block);
        let stride = row.next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: u64::from(stride * rows),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: texture.texture(),
                mip_level: level,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(stride),
                    rows_per_image: Some(rows),
                },
            },
            wgpu::Extent3d {
                width: width.next_multiple_of(block),
                height: height.next_multiple_of(block),
                depth_or_array_layers: 1,
            },
        );
        gpu.queue.submit([encoder.finish()]);
        let slice = buffer.slice(..);
        slice.map_async(wgpu::MapMode::Read, |mapped| mapped.expect("mapped"));
        gpu.device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("polled");
        let bytes = slice.get_mapped_range().expect("mapped");
        bytes
            .chunks(stride as usize)
            .flat_map(|line| line[..row as usize].to_vec())
            .collect()
    }

    /// Warms `texture` read in one way only and keeps it, then compares what the renderer makes
    /// of it for the other way with an upload from the pixels, level by level. The levels of a
    /// chain from the CPU are made again on the GPU, so they must be the ones it makes itself.
    fn assert_read_the_other_way(gpu: &GpuContext, texture: &Texture2D, colour_first: bool) {
        let id = Some(relic_core::TextureId::from_raw(0));
        let resolve = |renderer: &mut Renderer, scene: &Scene, colour: bool| {
            let (device, queue) = (&gpu.device, &gpu.queue);
            let key = if colour {
                (renderer.textures).resolve(device, queue, scene, id, 0)
            } else {
                (renderer.textures).resolve_linear(device, queue, scene, id, 0)
            };
            renderer.textures.submit_pending_mips(device, queue);
            key
        };
        let mut pixels = Scene::new();
        pixels.add_texture(if texture.has_cpu_mipmaps() {
            texture.clone().with_mip_levels(Vec::<Vec<u8>>::new())
        } else {
            texture.clone()
        });
        let mut fresh = Renderer::new(&gpu.device, TargetFormats::default());
        let expected = resolve(&mut fresh, &pixels, !colour_first);

        let mut scene = Scene::new();
        scene.add_texture(texture.clone());
        let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());
        let kept = resolve(&mut renderer, &scene, colour_first);
        assert!(renderer.keep_textures(&mut scene) > 0);
        assert!(!scene.textures()[0].has_pixels());
        let made = resolve(&mut renderer, &scene, !colour_first);
        assert_ne!(made, kept);
        assert_eq!(renderer.missing_textures(), 0);
        let get = |renderer: &Renderer, key| {
            let texture = renderer.textures.get(key).expect("resident");
            (texture.format(), texture.mip_level_count())
        };
        assert_eq!(get(&renderer, made), get(&fresh, expected));
        for level in 0..get(&renderer, made).1 {
            let (made, expected) = (
                read(gpu, &renderer, made, level),
                read(gpu, &fresh, expected, level),
            );
            let off = made
                .iter()
                .zip(&expected)
                .map(|(a, b)| a.abs_diff(*b))
                .max();
            assert_eq!(off, Some(0), "level {level}");
        }

        // It can go and be made once more, and keeping the scene again keeps it as well.
        renderer.textures.evict(|_| false);
        assert!(renderer.textures.get(made).is_none() && renderer.textures.get(kept).is_some());
        let again = resolve(&mut renderer, &scene, !colour_first);
        assert_ne!(again, Some(STAND_IN));
        renderer.keep_textures(&mut scene);
        renderer.textures.evict(|_| false);
        assert!(renderer.textures.get(again).is_some());
    }

    #[test]
    fn a_texture_kept_as_colour_can_be_read_as_data_later_and_the_reverse() {
        let Ok(gpu) = GpuContext::headless_with_texture_compression() else {
            return;
        };
        let pixels: Vec<u8> = (0..32 * 16 * 4_u32).map(|i| (i * 37 % 251) as u8).collect();
        let plain = Texture2D::from_rgba8(32, 16, pixels);
        let halves = |size: usize| vec![(size * 9) as u8; size];
        let supplied = (plain.clone()).with_mip_levels([halves(16 * 8 * 4), halves(8 * 4 * 4)]);
        assert_eq!(supplied.mip_level_count(), 3);
        // Block-compressed levels are copied as they are, where the device has the format.
        let blocks = |count: usize| (0..count * 16).map(|i| (i * 53 % 239) as u8).collect();
        let levels: [Vec<u8>; 3] = [blocks(8 * 4), blocks(4 * 2), blocks(2)];
        let compressed = (supplied.clone())
            .try_with_compressed(relic_core::CompressedFormat::Bc7, levels)
            .expect("three whole levels");
        for texture in [
            plain.clone(),
            plain.with_cpu_mipmaps(),
            supplied,
            compressed,
        ] {
            for colour_first in [true, false] {
                assert_read_the_other_way(&gpu, &texture, colour_first);
            }
        }
    }
}
