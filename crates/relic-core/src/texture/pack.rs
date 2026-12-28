//! Packing the surface-detail layers of a [`StandardMaterial`](crate::StandardMaterial) into the
//! textures the renderer reads them from, so they cost no extra texture slots.

use std::sync::Arc;

use super::{Texture2D, next_content_id};

impl Texture2D {
    /// Packs a detail albedo and a detail normal map of the same size into the one linear
    /// texture a [`DetailMap`](crate::DetailMap) reads: the albedo's luminance in red, the
    /// normal map's red and green (tangent-space `x` and `y`) in green and blue, and opaque
    /// alpha. `None` when the sizes differ or one of them has released its pixels.
    ///
    /// The albedo bytes are used as stored, so author it around mid-grey
    /// ([`crate::DETAIL_NEUTRAL`]): brighter texels lighten the base albedo, darker ones darken
    /// it. The result repeats, keeps the albedo's anisotropy, and generates its mip chain on
    /// upload.
    pub fn pack_detail_map(albedo: &Self, normal: &Self) -> Option<Self> {
        if (albedo.width, albedo.height) != (normal.width, normal.height) || !normal.has_pixels() {
            return None;
        }
        let rgba: Vec<u8> = albedo
            .rgba
            .as_chunks::<4>()
            .0
            .iter()
            .zip(normal.rgba.as_chunks::<4>().0)
            .flat_map(|(a, n)| {
                let [r, g, b] = [a[0], a[1], a[2]].map(f32::from);
                let grey = (0.2126 * r + 0.7152 * g + 0.0722 * b).round() as u8;
                [grey, n[0], n[1], 255]
            })
            .collect();
        let packed = Self::try_from_rgba8(albedo.width, albedo.height, rgba)?;
        Some(packed.with_srgb(false).with_anisotropy(albedo.anisotropy))
    }

    /// This normal map with the red channel of `height` (`255` the surface, `0` the deepest
    /// point) in its alpha, where [`Parallax`](crate::Parallax) reads it. `None` when the sizes
    /// differ or one of them has released its pixels.
    ///
    /// The normal map keeps its wrap, filter and anisotropy. Mip levels it carried and a
    /// compressed copy are dropped, since they lack the height; the chain is generated again on
    /// upload.
    pub fn with_height_in_alpha(&self, height: &Self) -> Option<Self> {
        if (self.width, self.height) != (height.width, height.height)
            || !self.has_pixels()
            || !height.has_pixels()
        {
            return None;
        }
        let rgba: Vec<u8> = self
            .rgba
            .as_chunks::<4>()
            .0
            .iter()
            .zip(height.rgba.as_chunks::<4>().0)
            .flat_map(|(n, h)| [n[0], n[1], n[2], h[0]])
            .collect();
        let mut packed = self.clone();
        packed.rgba = Arc::from(rgba);
        packed.mips = Arc::from([]);
        packed.compressed = None;
        packed.mips_from_cpu_filter = false;
        packed.generate_mipmaps = true;
        packed.content_id = next_content_id();
        Some(packed)
    }
}

#[cfg(test)]
mod tests {
    use crate::{DETAIL_NEUTRAL, Texture2D, TextureWrap};

    #[test]
    fn detail_map_packs_albedo_luminance_and_normal_xy() {
        let albedo = Texture2D::from_rgba8(2, 1, vec![128, 128, 128, 255, 255, 0, 0, 255]);
        let normal =
            Texture2D::from_linear_rgba8(2, 1, vec![128, 128, 255, 255, 200, 60, 230, 255]);
        let packed = Texture2D::pack_detail_map(&albedo, &normal)
            .unwrap_or_else(|| panic!("same-size maps pack"));
        assert!(
            !packed.srgb(),
            "the packed map holds normals, so it is linear"
        );
        assert_eq!(packed.wrap(), TextureWrap::Repeat);
        let n = DETAIL_NEUTRAL;
        assert_eq!(
            &packed.rgba()[..4],
            &[n, n, n, 255],
            "mid-grey and flat stay neutral"
        );
        assert_eq!(&packed.rgba()[4..], &[54, 200, 60, 255]);
    }

    #[test]
    fn height_goes_into_the_normal_maps_alpha() {
        let normal = Texture2D::from_linear_rgba8(2, 1, vec![10, 20, 30, 255, 40, 50, 60, 255])
            .with_wrap(TextureWrap::ClampToEdge);
        let height = Texture2D::from_linear_rgba8(2, 1, vec![0, 9, 9, 255, 200, 9, 9, 255]);
        let packed = normal
            .with_height_in_alpha(&height)
            .unwrap_or_else(|| panic!("same-size maps pack"));
        assert_eq!(packed.rgba(), &[10, 20, 30, 0, 40, 50, 60, 200]);
        assert_eq!(packed.wrap(), TextureWrap::ClampToEdge);
        assert_ne!(packed.content_id(), normal.content_id());
    }

    #[test]
    fn maps_of_different_sizes_do_not_pack() {
        let one = Texture2D::from_linear_rgba8(1, 1, vec![0; 4]);
        let two = Texture2D::from_linear_rgba8(2, 1, vec![0; 8]);
        assert!(Texture2D::pack_detail_map(&one, &two).is_none());
        assert!(one.with_height_in_alpha(&two).is_none());
    }
}
