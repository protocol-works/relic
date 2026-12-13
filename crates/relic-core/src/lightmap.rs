//! Baked lighting: a [`Lightmap`] texture read through a mesh's second UV set.

use crate::texture::TextureId;
use crate::world::Mesh;

/// Light baked into a texture, added to a [`Mesh`], [`crate::SkinnedMesh`] or
/// [`crate::VatMesh`] as diffuse light it receives.
///
/// The texture holds the light that arrives at each point of the surface: a texel of `1.0`
/// times [`Self::intensity`] shows the surface in its own base color, the way a white ambient
/// light of intensity `1.0` does. Register it with `srgb = true` when it was painted or encoded
/// as a picture and `srgb = false` when it stores linear values. It is sampled with its own wrap
/// mode and filter, so a clamped atlas does not bleed across its border, and [`Self::filter`]
/// can smooth it further.
///
/// The mesh is read through [`crate::MeshData::lightmap_uvs`], or through its first UV set when
/// it has no second one. A skinned mesh uses the second UV set of its base mesh, and a VAT mesh
/// the one given to [`crate::VatMesh::with_lightmap_uvs`]. [`Self::uv_scale`] and
/// [`Self::uv_offset`] then place those UVs inside the texture, so meshes that share one
/// geometry can each own a rectangle of a shared atlas.
///
/// A lightmap adds to the scene's lights rather than replacing them: turn off the lights and
/// ambient terms that were baked into it. It applies to meshes drawn with a
/// [`crate::StandardMaterial`]; transmissive surfaces let it through like any other diffuse
/// light, and unlit materials ignore it. [`crate::InstancedMesh`], [`crate::BatchedMesh`] and
/// [`crate::Lod`] nodes do not read lightmaps.
///
/// A lightmap may also carry a [`Self::direction`] texture: the main direction the baked light
/// arrives from at each texel, which lets a normal-mapped surface keep its relief under baked
/// light.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Lightmap {
    /// The baked texture.
    pub texture: TextureId,
    /// Scale applied to the mesh's lightmap UVs (default `[1.0, 1.0]`).
    pub uv_scale: [f32; 2],
    /// Offset added to the scaled lightmap UVs (default `[0.0, 0.0]`).
    pub uv_offset: [f32; 2],
    /// Multiplier on the baked light (`>= 0.0`, default `1.0`); values above `1.0` recover the
    /// range of a bake stored in eight bits per channel.
    pub intensity: f32,
    /// How the texture is filtered between texels (default [`LightmapFilter::Texture`]).
    pub filter: LightmapFilter,
    /// The direction the baked light comes from at each texel (default `None`), laid out like
    /// [`Self::texture`] and read through the same UVs, sampler and [`Self::filter`].
    ///
    /// Each texel holds a world-space unit direction toward the light in `rgb` as
    /// `direction * 0.5 + 0.5`, and in `a` how much of the light comes from that direction:
    /// `0.0` for light that arrives evenly from the whole hemisphere, `1.0` for light from that
    /// one direction. Register it with `srgb = false`. A surface whose normal map tilts its
    /// normal toward the direction receives more of the baked light and one tilted away less,
    /// by the half-Lambert ratio; a surface without a normal map receives the same light as
    /// without a direction. [`crate::LightmapBake::to_direction_texture`] encodes one.
    pub direction: Option<TextureId>,
}

/// How a [`Lightmap`] is read between the centres of its texels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum LightmapFilter {
    /// One read through the texture's own filter: bilinear, which shows the texel grid as
    /// creases and stair-stepped shadow edges where texels are large on screen.
    #[default]
    Texture,
    /// A cubic B-spline over the nearest four by four texels, taken in four bilinear reads:
    /// smooth across texels, at the cost of a slight blur. The read reaches one texel past the
    /// last one a bilinear read would use, so charts need at least two texels of padding to
    /// keep their neighbours' light out. A texture with nearest filtering is read through its
    /// own filter instead.
    Bicubic,
}

impl Lightmap {
    /// A lightmap that reads the whole of `texture` at intensity `1.0`.
    #[inline]
    pub const fn new(texture: TextureId) -> Self {
        Self {
            texture,
            uv_scale: [1.0, 1.0],
            uv_offset: [0.0, 0.0],
            intensity: 1.0,
            filter: LightmapFilter::Texture,
            direction: None,
        }
    }

    /// Places the mesh's lightmap UVs inside the texture: `uv * scale + offset`.
    #[inline]
    #[must_use]
    pub const fn with_uv_transform(mut self, scale: [f32; 2], offset: [f32; 2]) -> Self {
        self.uv_scale = scale;
        self.uv_offset = offset;
        self
    }

    /// Maps the mesh's `0.0..=1.0` lightmap UVs onto the rectangle of the texture that starts at
    /// `min` and spans `size`, both in UV units.
    #[inline]
    #[must_use]
    pub const fn with_uv_rect(self, min: [f32; 2], size: [f32; 2]) -> Self {
        self.with_uv_transform(size, min)
    }

    /// Sets how the texture is filtered between texels.
    #[inline]
    #[must_use]
    pub const fn with_filter(mut self, filter: LightmapFilter) -> Self {
        self.filter = filter;
        self
    }

    /// Reads the direction the baked light comes from out of `direction` (see
    /// [`Self::direction`]).
    #[inline]
    #[must_use]
    pub const fn with_direction(mut self, direction: TextureId) -> Self {
        self.direction = Some(direction);
        self
    }

    /// Sets the multiplier on the baked light; negative and non-finite values become `0.0`.
    #[inline]
    #[must_use]
    pub fn with_intensity(mut self, intensity: f32) -> Self {
        self.intensity = if intensity.is_finite() {
            intensity.max(0.0)
        } else {
            0.0
        };
        self
    }
}

impl Mesh {
    /// Lights this mesh with the baked `lightmap`.
    #[must_use]
    pub fn with_lightmap(mut self, lightmap: Lightmap) -> Self {
        self.lightmap = Some(lightmap);
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::{MeshData, PlaneGeometry};
    use crate::material::StandardMaterial;
    use crate::texture::Texture2D;
    use crate::world::Scene;

    #[test]
    fn lightmap_builders_place_uvs_and_sanitize_intensity() {
        let map = Lightmap::new(TextureId::from_raw(3));
        assert_eq!(
            (map.uv_scale, map.uv_offset, map.intensity, map.filter),
            ([1.0; 2], [0.0; 2], 1.0, LightmapFilter::Texture)
        );
        let smooth = map.with_filter(LightmapFilter::Bicubic);
        assert_eq!(smooth.filter, LightmapFilter::Bicubic);
        assert_eq!(map.direction, None);
        let directional = map.with_direction(TextureId::from_raw(4));
        assert_eq!(directional.direction, Some(TextureId::from_raw(4)));

        let tile = map.with_uv_rect([0.5, 0.25], [0.25, 0.5]);
        assert_eq!((tile.uv_scale, tile.uv_offset), ([0.25, 0.5], [0.5, 0.25]));

        assert_eq!(map.with_intensity(2.5).intensity, 2.5);
        assert_eq!(map.with_intensity(-1.0).intensity, 0.0);
        assert_eq!(map.with_intensity(f32::NAN).intensity, 0.0);
    }

    #[test]
    fn mesh_lightmap_reaches_the_scene_entry_and_can_be_changed() {
        let mut scene = Scene::new();
        let texture = scene.add_texture(Texture2D::from_rgba8(1, 1, vec![255; 4]));
        let map = Lightmap::new(texture).with_intensity(2.0);
        let mesh = Mesh::new(PlaneGeometry::new(1.0, 1.0), StandardMaterial::default());
        let node = scene.add_mesh(mesh.with_lightmap(map));
        assert_eq!(scene.mesh_mut(node).and_then(|m| m.lightmap), Some(map));

        if let Some(mut node) = scene.node_mut_by_id(node) {
            node.set_lightmap(None);
        }
        assert_eq!(scene.mesh_mut(node).and_then(|m| m.lightmap), None);
    }

    #[test]
    fn skinned_and_vat_meshes_carry_a_lightmap_that_set_lightmap_changes() {
        use crate::{Aabb, Skeleton, SkinnedMesh, VatMesh, VatSource};
        let mut scene = Scene::new();
        let texture = scene.add_texture(Texture2D::from_rgba8(1, 1, vec![255; 4]));
        let map = Lightmap::new(texture).with_uv_rect([0.5, 0.0], [0.5, 1.0]);
        let quad = MeshData::unit_plane();
        let count = quad.vertices.len();
        let skin = SkinnedMesh::new(
            quad,
            vec![[0; 4]; count],
            vec![[1.0, 0.0, 0.0, 0.0]; count],
            Skeleton::new(Vec::new(), Vec::new()),
            StandardMaterial::default(),
        );
        let skinned = scene.add_skinned_mesh(skin.with_lightmap(map));
        let source =
            VatSource::from_texture(texture, 2, 2, Aabb::new([0.0; 3].into(), [1.0; 3].into()));
        let vat = scene
            .add_vat_mesh(VatMesh::new(source, StandardMaterial::default()).with_lightmap(map));
        assert_eq!(
            scene.skinned_mesh(skinned).and_then(|e| e.lightmap),
            Some(map)
        );
        assert_eq!(scene.vat_meshes()[0].lightmap, Some(map));

        for node in [skinned, vat] {
            if let Some(mut node) = scene.node_mut_by_id(node) {
                node.set_lightmap(None);
            }
        }
        assert_eq!(scene.skinned_mesh(skinned).and_then(|e| e.lightmap), None);
        assert_eq!(scene.vat_meshes()[0].lightmap, None);
    }

    #[test]
    fn vat_lightmap_uvs_are_interpolated_between_control_points() {
        use crate::{Aabb, VatMesh, VatSource};
        let mut scene = Scene::new();
        let texture = scene.add_texture(Texture2D::from_rgba8(1, 1, vec![255; 4]));
        let source =
            VatSource::from_texture(texture, 3, 2, Aabb::new([0.0; 3].into(), [1.0; 3].into()));
        let sheet = VatMesh::new(source, StandardMaterial::default()).with_subdivision(2);
        // Two rows of three control points; `u` jumps unevenly so a per-cell lerp shows.
        let uvs = vec![
            [0.0, 0.0],
            [0.2, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [0.2, 1.0],
            [1.0, 1.0],
        ];
        scene.add_vat_mesh(sheet.clone().with_lightmap_uvs(uvs));
        let entry = &scene.vat_meshes()[0];
        assert!(entry.has_lightmap_uvs());
        let fine = entry.subdivided_lightmap_uvs().unwrap_or_default();
        // 5 x 3 vertices, row by row.
        assert_eq!(fine.len(), 15);
        let row: Vec<f32> = fine[..5].iter().map(|uv| uv[0]).collect();
        assert_eq!(row, [0.0, 0.1, 0.2, 0.6, 1.0]);
        assert_eq!(fine[5], [0.0, 0.5]);
        assert_eq!(fine[14], [1.0, 1.0]);

        // A set that does not match the control grid is ignored.
        scene.add_vat_mesh(sheet.with_lightmap_uvs(vec![[0.5, 0.5]; 5]));
        let wrong = &scene.vat_meshes()[1];
        assert!(!wrong.has_lightmap_uvs());
        assert_eq!(wrong.subdivided_lightmap_uvs(), None);
    }

    #[test]
    fn lightmap_uvs_fall_back_to_the_first_uv_set() {
        let plane = MeshData::unit_plane();
        let count = plane.vertices.len();
        assert!(!plane.has_lightmap_uvs());
        assert_eq!(plane.lightmap_uv(1), plane.vertices[1].uv);

        let second = plane.clone().with_lightmap_uvs(vec![[0.25, 0.75]; count]);
        assert!(second.has_lightmap_uvs());
        assert_eq!(second.lightmap_uv(1), [0.25, 0.75]);
        assert_ne!(second, plane, "the second UV set is part of the mesh");
        assert_eq!(second.clone(), second);

        // A set of the wrong length is dropped instead of being read out of step.
        let wrong = plane.clone().with_lightmap_uvs(vec![[0.5, 0.5]; count + 1]);
        assert!(!wrong.has_lightmap_uvs());
        assert_eq!(wrong.lightmap_uv(1), plane.vertices[1].uv);
    }
}
