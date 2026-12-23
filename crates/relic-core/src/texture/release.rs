//! Letting go of a texture's pixels in main memory once a renderer keeps its own copy
//! ([`Texture2D::release_pixels`], [`TextureLife`]).

use std::sync::{Arc, Weak};

use super::Texture2D;

/// Says whether any clone of one revision of a [`Texture2D`] is left ([`Texture2D::life`]),
/// without keeping one alive itself. A renderer that holds the only copy of the pixels knows by
/// it when that copy can go.
#[derive(Clone, Debug)]
pub struct TextureLife(Weak<u64>);

impl TextureLife {
    /// Whether a texture with this [`Texture2D::content_id`] still exists.
    #[inline]
    pub fn is_alive(&self) -> bool {
        self.0.strong_count() > 0
    }
}

impl Texture2D {
    /// Whether the pixels are in main memory: `true` until [`Self::release_pixels`].
    #[inline]
    pub fn has_pixels(&self) -> bool {
        !self.rgba.is_empty()
    }

    /// Follows whether a clone of this revision of the texture is left.
    #[inline]
    pub fn life(&self) -> TextureLife {
        TextureLife(Arc::downgrade(&self.content_id))
    }

    /// Drops this handle's pixels, stored mip levels and block-compressed levels from main
    /// memory, and returns whether there were any. The size, the sampling and
    /// [`Self::content_id`] stay, so a renderer that has uploaded the texture goes on drawing it.
    ///
    /// Clones share the pixels: the memory is free once every one of them has released it.
    ///
    /// Do this only for a texture whose GPU copy is kept for good, which
    /// `relic_render::Renderer::keep_textures` sees to: it releases exactly the textures it keeps.
    /// Nothing can upload the texture again. A renderer that does not have it draws a magenta
    /// checkerboard in its place and counts it in its statistics.
    ///
    /// Without pixels [`Self::rgba`] is empty, a changed copy (`with_*`) is a new revision that no
    /// renderer has, and what is computed from pixels finds none: the light baker and
    /// `dynamic_bounce` read white, a packed map cannot be made, and a file export writes
    /// a single transparent pixel. Make derived textures first, and leave the textures of surfaces
    /// and gobos that dynamic bounce light reads as they are.
    pub fn release_pixels(&mut self) -> bool {
        if !self.has_pixels() {
            return false;
        }
        self.rgba = Arc::from([]);
        self.mips = Arc::from([]);
        self.compressed = None;
        true
    }
}

#[cfg(test)]
mod tests {
    use crate::{Texture2D, encode_png};

    #[test]
    fn a_released_texture_keeps_what_identifies_it_and_nothing_else() {
        let mut texture = Texture2D::checkerboard(8, 2, 0xff0000, 0x00ff00)
            .with_anisotropy(4)
            .with_cpu_mipmaps();
        let clone = texture.clone();
        let id = texture.content_id();
        assert!(texture.has_pixels());
        assert!(texture.release_pixels());
        assert!(!texture.release_pixels(), "there is nothing left to drop");
        assert!(!texture.has_pixels());
        assert!(texture.rgba().is_empty());
        assert_eq!((texture.width(), texture.height()), (8, 8));
        assert_eq!((texture.content_id(), texture.anisotropy()), (id, 4));
        assert_eq!(texture.mip_level_count(), 1);
        assert!(clone.has_pixels(), "a clone has its own say");
        assert_eq!(texture, clone, "still the same revision");
    }

    #[test]
    fn released_textures_are_equal_only_to_their_own_revision() {
        let mut a = Texture2D::solid_rgba8([1, 2, 3, 255], true);
        let mut b = Texture2D::solid_rgba8([9, 9, 9, 255], true);
        a.release_pixels();
        assert_ne!(a, b);
        b.release_pixels();
        assert_ne!(a, b);
    }

    #[test]
    fn nothing_that_reads_pixels_panics_without_them() {
        let full = Texture2D::solid_rgba8([1, 2, 3, 255], true);
        let mut gone = full.clone().with_cpu_mipmaps();
        gone.release_pixels();
        assert!(Texture2D::pack_detail_map(&gone, &full).is_none());
        assert!(Texture2D::pack_detail_map(&full, &gone).is_none());
        assert!(gone.with_height_in_alpha(&full).is_none());
        assert!(full.with_height_in_alpha(&gone).is_none());
        assert!(!encode_png(&gone).is_empty());
        let changed = gone.clone().with_srgb(false).with_cpu_mipmaps();
        assert!(!changed.has_pixels());
        assert_ne!(changed.content_id(), gone.content_id());
    }

    #[test]
    fn a_life_ends_with_the_last_clone_of_the_revision() {
        let texture = Texture2D::solid_rgba8([1, 2, 3, 255], true);
        let life = texture.life();
        let clone = texture.clone();
        let changed = texture.with_anisotropy(2);
        assert!(life.is_alive());
        drop(clone);
        assert!(!life.is_alive(), "a changed copy is another revision");
        assert!(changed.life().is_alive());
    }
}
