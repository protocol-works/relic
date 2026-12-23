//! Offline light baking: a deterministic CPU path tracer that fills a [`Lightmap`] atlas and
//! [`IrradianceVolume`] probes from a [`Scene`]'s own lights.
//!
//! ```
//! use relic_core::{
//!     AmbientLight, BakeSettings, BoxGeometry, Mesh, PlaneGeometry, PointLight, Scene,
//!     StandardMaterial, bake_scene_lightmaps,
//! };
//! use glam::Vec3;
//!
//! let mut scene = Scene::new().with_ambient_light(AmbientLight::new(0xffffff, 0.2));
//! scene.directional_light.intensity = 0.0;
//! scene.add_point_light(PointLight::new(Vec3::new(0.0, 2.0, 0.0), 0xffffff, 1.0, 10.0));
//! scene.add_mesh(Mesh::new(PlaneGeometry::new(4.0, 4.0), StandardMaterial::default()));
//! let crate_node = scene.add_mesh(
//!     Mesh::new(BoxGeometry::cube(1.0), StandardMaterial::default()).with_xyz(0.0, 0.5, 0.0),
//! );
//!
//! // Bake once, outside the frame loop, then switch off the lights that were baked.
//! let settings = BakeSettings::default().with_samples(8).with_texels_per_unit(4.0);
//! let texture = bake_scene_lightmaps(&mut scene, &settings);
//! assert!(texture.is_some());
//! assert!(scene.mesh_mut(crate_node).is_some_and(|mesh| mesh.lightmap.is_some()));
//! scene.clear_extra_lights();
//! scene.ambient_light.intensity = 0.0;
//! ```
//!
//! Baking traces many rays per texel and is meant to run offline or behind an explicit call,
//! never inside a frame. The same scene and [`BakeSettings`] always produce the same texels:
//! every random number comes from [`crate::math::hash`], and the result does not depend on how
//! many threads traced it.

mod bvh;
mod direction;
mod incoming;
mod raster;
mod trace;
mod unwrap;

#[cfg(test)]
mod direction_tests;
#[cfg(test)]
mod tests;

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use glam::{Mat4, Vec2, Vec3};

use crate::color::linear_channel_to_srgb;
use crate::geometry::{Geometry, MeshData};
use crate::irradiance_volume::{AmbientCube, IrradianceVolume};
use crate::lightmap::{Lightmap, LightmapFilter};
use crate::scene::NodeId;
use crate::texture::{Texture2D, TextureId, TextureWrap};
use crate::world::{MeshEntry, Scene};

use raster::{AtlasTriangle, TexelRect, TexelSample, dilate, rasterize};
use trace::{BakeWorld, Sampler, SurfacePoint};
pub use unwrap::{LightmapUnwrap, UnwrapOptions, unwrap_lightmap_uvs};

/// Scale `relic-render`'s lit shader applies to directional, point and spot lights. The baker
/// applies the same scale, and a `relic-render` test holds the shader to it.
pub const RUNTIME_DIRECT_LIGHT_SCALE: f32 = 2.35;
/// Tint `relic-render`'s lit shader applies to directional lights.
pub const RUNTIME_DIRECTIONAL_TINT: Vec3 = Vec3::new(1.0, 0.97, 0.92);
/// Scale `relic-render`'s lit shader applies to [`crate::StandardMaterial::emissive`].
pub const RUNTIME_EMISSIVE_SCALE: f32 = 1.15;
/// Squared distance below which `relic-render`'s lit shader stops brightening a point or spot
/// light.
pub const RUNTIME_MIN_LIGHT_DISTANCE_SQUARED: f32 = 0.04;

/// Largest atlas side a bake lays out, whatever [`BakeSettings::max_atlas_size`] asks for.
const MAX_ATLAS_SIDE: u32 = 16_384;

/// Factor the texel density drops by each time the atlas does not fit.
const DENSITY_STEP: f32 = 0.85;

/// Most diffuse bounces a bake follows.
pub const MAX_BAKE_BOUNCES: u32 = 8;

/// Padding, in texels, that lets a bake be read with [`LightmapFilter::Bicubic`].
const BICUBIC_PADDING: u32 = 2;

/// Quality and layout of a bake.
#[derive(Clone, Debug, PartialEq)]
pub struct BakeSettings {
    /// Lightmap texels per world unit of surface length (`> 0.0`, default `8.0`). The density
    /// drops when the meshes would not fit [`Self::max_atlas_size`].
    pub texels_per_unit: f32,
    /// Largest width or height of the lightmap atlas in texels (`8..=16384`, default `1024`).
    pub max_atlas_size: u32,
    /// Texels kept free around every mesh's square of the atlas and between the charts of
    /// generated UVs, then filled by dilation (default `2`, at most a quarter of
    /// [`Self::max_atlas_size`]). With at least `2`, the bake's [`Lightmap`]s are read with
    /// [`LightmapFilter::Bicubic`], which smooths the texel grid away; with less, through the
    /// texture's bilinear filter, which stays inside a chart.
    pub padding: u32,
    /// Paths traced per texel and per probe face (default `64`). Noise falls with its square
    /// root. A texel spreads its paths over its area, four from each point, so shadow edges
    /// fall partly across texels instead of between them. Below about `16`, the soft edges of
    /// area-light shadows are also off, too bright or too dark depending on which part of the
    /// light is hidden, and at `4` or fewer a texel is baked at its centre alone.
    pub samples: u32,
    /// Diffuse bounces followed after the first surface (`0..=`[`MAX_BAKE_BOUNCES`], default
    /// `2`). `0` bakes direct light, sky light and the glow of emissive surfaces only.
    pub bounces: u32,
    /// Seed of the random sequence (default `0`). Bakes with the same seed are identical.
    /// A texel's sequence depends on its place in the atlas, so a different layout gives
    /// different noise.
    pub seed: u32,
    /// Brightest texel value the encoded [`Texture2D`] can hold (`>= 1.0`, default `8.0`);
    /// brighter texels clip. The atlas is stored in eight bits per channel and scaled back by
    /// [`Lightmap::intensity`], so a lower limit keeps more precision.
    pub max_intensity: f32,
    /// The meshes to bake lightmaps for, or `None` (the default) for every eligible mesh.
    /// Other meshes still block and bounce light.
    pub receivers: Option<Vec<NodeId>>,
    /// Whether to also bake the direction the light comes from at each texel (default
    /// `false`), so normal maps keep their relief under baked light. It is stored as a second
    /// atlas of the same layout ([`LightmapBake::to_direction_texture`]), which doubles the
    /// memory of the lightmap; see [`Lightmap::direction`].
    pub directional: bool,
}

impl Default for BakeSettings {
    fn default() -> Self {
        Self {
            texels_per_unit: 8.0,
            max_atlas_size: 1024,
            padding: 2,
            samples: 64,
            bounces: 2,
            seed: 0,
            max_intensity: 8.0,
            receivers: None,
            directional: false,
        }
    }
}

impl BakeSettings {
    /// Sets the texel density; non-finite and non-positive values keep the current one.
    #[must_use]
    pub fn with_texels_per_unit(mut self, texels_per_unit: f32) -> Self {
        if texels_per_unit.is_finite() && texels_per_unit > 0.0 {
            self.texels_per_unit = texels_per_unit;
        }
        self
    }

    /// Sets the largest atlas side in texels (at least `8`).
    #[must_use]
    pub fn with_max_atlas_size(mut self, max_atlas_size: u32) -> Self {
        self.max_atlas_size = max_atlas_size.max(8);
        self
    }

    /// Sets the padding in texels.
    #[must_use]
    pub const fn with_padding(mut self, padding: u32) -> Self {
        self.padding = padding;
        self
    }

    /// Sets the paths traced per texel (at least `1`).
    #[must_use]
    pub fn with_samples(mut self, samples: u32) -> Self {
        self.samples = samples.max(1);
        self
    }

    /// Sets the number of diffuse bounces (at most [`MAX_BAKE_BOUNCES`]).
    #[must_use]
    pub fn with_bounces(mut self, bounces: u32) -> Self {
        self.bounces = bounces.min(MAX_BAKE_BOUNCES);
        self
    }

    /// Sets the seed of the random sequence.
    #[must_use]
    pub const fn with_seed(mut self, seed: u32) -> Self {
        self.seed = seed;
        self
    }

    /// Sets the brightest texel value the encoded texture can hold (at least `1.0`).
    #[must_use]
    pub fn with_max_intensity(mut self, max_intensity: f32) -> Self {
        if max_intensity.is_finite() {
            self.max_intensity = max_intensity.max(1.0);
        }
        self
    }

    /// Bakes lightmaps for `nodes` only; every other mesh still blocks and bounces light.
    #[must_use]
    pub fn with_receivers(mut self, nodes: impl IntoIterator<Item = NodeId>) -> Self {
        self.receivers = Some(nodes.into_iter().collect());
        self
    }

    /// Sets whether to bake the direction the light comes from ([`Self::directional`]).
    #[must_use]
    pub const fn with_directional(mut self, directional: bool) -> Self {
        self.directional = directional;
        self
    }

    fn max_side(&self) -> u32 {
        self.max_atlas_size.clamp(8, MAX_ATLAS_SIDE)
    }

    /// [`Self::padding`], kept small enough that the atlas has room left for texels.
    fn effective_padding(&self) -> u32 {
        self.padding.min(self.max_side() / 4)
    }

    /// The densities a layout is tried at: the requested one, then ever lower.
    fn densities(&self) -> impl Iterator<Item = f32> {
        let requested = if self.texels_per_unit.is_finite() && self.texels_per_unit > 0.0 {
            self.texels_per_unit
        } else {
            Self::default().texels_per_unit
        };
        std::iter::successors(Some(requested), |density| Some(density * DENSITY_STEP)).take(96)
    }

    fn sample_count(&self) -> u32 {
        self.samples.max(1)
    }

    fn bounce_count(&self) -> u32 {
        self.bounces.min(MAX_BAKE_BOUNCES)
    }

    fn receiver_filter(&self) -> Option<HashSet<NodeId>> {
        self.receivers
            .as_ref()
            .map(|nodes| nodes.iter().copied().collect())
    }

    fn receives_with_filter(
        &self,
        entry: &MeshEntry,
        scene: &Scene,
        receiver_set: Option<&HashSet<NodeId>>,
    ) -> bool {
        entry.shader.is_none()
            && !entry.material.shadow_catcher
            && scene.graph().world_visible(entry.node)
            && receiver_set.is_none_or(|set| set.contains(&entry.node))
    }
}

/// Where one mesh's lightmap sits in the atlas of a [`LightmapBake`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LightmapPlacement {
    /// The mesh's node.
    pub node: NodeId,
    /// Origin in texels of the mesh's square of the atlas.
    pub origin: [u32; 2],
    /// Side in texels of that square: the mesh's lightmap UVs `0.0..=1.0` span it.
    pub resolution: u32,
    /// [`Lightmap::uv_scale`] that maps the mesh's lightmap UVs onto the square.
    pub uv_scale: [f32; 2],
    /// [`Lightmap::uv_offset`] that maps the mesh's lightmap UVs onto the square.
    pub uv_offset: [f32; 2],
}

/// The result of [`bake_lightmaps`]: one atlas of baked light and each mesh's place in it.
#[derive(Clone, Debug, PartialEq)]
pub struct LightmapBake {
    width: u32,
    height: u32,
    texels: Vec<[f32; 3]>,
    /// `[x, y, z, directionality]` per texel when the bake is directional, else empty.
    directions: Vec<[f32; 4]>,
    placements: Vec<LightmapPlacement>,
    max_intensity: f32,
    filter: LightmapFilter,
}

impl LightmapBake {
    /// Width of the atlas in texels (`0` when no mesh was baked).
    #[inline]
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Height of the atlas in texels (`0` when no mesh was baked).
    #[inline]
    pub fn height(&self) -> u32 {
        self.height
    }

    /// The baked light as rows of **linear** RGB texels, unclipped, in the units of a
    /// [`Lightmap`]: a texel of `1.0` shows a surface in its own base color. Texels no mesh
    /// covers hold the dilated light of their neighbours, or black.
    #[inline]
    pub fn texels(&self) -> &[[f32; 3]] {
        &self.texels
    }

    /// The texel at column `x` and row `y`, or `None` outside the atlas.
    pub fn texel(&self, x: u32, y: u32) -> Option<[f32; 3]> {
        (x < self.width && y < self.height)
            .then(|| self.texels.get((y * self.width + x) as usize).copied())
            .flatten()
    }

    /// Each baked mesh's place in the atlas.
    #[inline]
    pub fn placements(&self) -> &[LightmapPlacement] {
        &self.placements
    }

    /// The [`Lightmap::intensity`] that undoes the scaling of [`Self::to_texture`]: the
    /// brightest texel, kept between `1.0` and [`BakeSettings::max_intensity`].
    pub fn intensity(&self) -> f32 {
        let brightest = self
            .texels
            .iter()
            .flatten()
            .copied()
            .filter(|v| v.is_finite())
            .fold(0.0, f32::max);
        brightest.clamp(1.0, self.max_intensity.max(1.0))
    }

    /// The atlas as a texture for [`Lightmap`], or `None` when no mesh was baked.
    ///
    /// Texels are divided by [`Self::intensity`] and stored with the sRGB curve, which keeps
    /// the precision of eight bits where light is dim. The texture clamps at its edges and
    /// has no mipmaps, so squares of the atlas do not bleed into each other.
    pub fn to_texture(&self) -> Option<Texture2D> {
        let scale = 1.0 / self.intensity();
        let mut rgba = Vec::with_capacity(self.texels.len() * 4);
        for texel in &self.texels {
            for value in texel {
                let encoded = linear_channel_to_srgb((value * scale).clamp(0.0, 1.0));
                rgba.push((encoded * 255.0).round().clamp(0.0, 255.0) as u8);
            }
            rgba.push(255);
        }
        Texture2D::try_from_rgba8(self.width, self.height, rgba).map(|texture| {
            texture
                .with_wrap(TextureWrap::ClampToEdge)
                .with_generate_mipmaps(false)
        })
    }

    /// The [`Lightmap::filter`] the atlas suits: [`LightmapFilter::Bicubic`] when it was laid
    /// out with enough [`BakeSettings::padding`] for it, else [`LightmapFilter::Texture`].
    #[inline]
    pub fn filter(&self) -> LightmapFilter {
        self.filter
    }

    /// The [`Lightmap`] that reads `placement`'s square of the atlas registered as `texture`,
    /// with [`Self::filter`]. For a directional bake, register [`Self::to_direction_texture`]
    /// too and add it with [`Lightmap::with_direction`].
    pub fn lightmap(&self, texture: TextureId, placement: &LightmapPlacement) -> Lightmap {
        self.placed(texture, placement, self.intensity())
    }

    fn placed(
        &self,
        texture: TextureId,
        placement: &LightmapPlacement,
        intensity: f32,
    ) -> Lightmap {
        Lightmap::new(texture)
            .with_uv_transform(placement.uv_scale, placement.uv_offset)
            .with_intensity(intensity)
            .with_filter(self.filter)
    }

    /// Registers the atlas with `scene` and gives every baked mesh its [`Lightmap`]. A
    /// directional bake also registers [`Self::to_direction_texture`] and sets it as each
    /// lightmap's [`Lightmap::direction`].
    ///
    /// Returns the atlas texture, or `None` when no mesh was baked. The lights that were baked
    /// keep shining: turn them off, or the scene is lit twice.
    pub fn apply(&self, scene: &mut Scene) -> Option<TextureId> {
        let texture = scene.add_texture(self.to_texture()?);
        let direction = self
            .to_direction_texture()
            .map(|direction| scene.add_texture(direction));
        let intensity = self.intensity();
        for placement in &self.placements {
            let mut lightmap = self.placed(texture, placement, intensity);
            if let Some(direction) = direction {
                lightmap = lightmap.with_direction(direction);
            }
            if let Some(mesh) = scene.mesh_mut(placement.node) {
                mesh.lightmap = Some(lightmap);
            }
        }
        Some(texture)
    }
}

/// Runs `job` for every index below `count` and returns the results in index order, on all
/// available cores where the target has threads.
fn parallel_map<T: Send>(count: usize, job: impl Fn(usize) -> T + Sync) -> Vec<T> {
    parallel_map_on(available_threads(), count, job)
}

/// The cores a bake may use: all of them where the target has threads, else one.
fn available_threads() -> usize {
    #[cfg(not(target_arch = "wasm32"))]
    let threads = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);
    #[cfg(target_arch = "wasm32")]
    let threads = 1;
    threads
}

/// [`parallel_map`] on at most `threads` workers, each taking one contiguous run of indices;
/// a short job takes fewer.
fn parallel_map_on<T: Send>(
    threads: usize,
    count: usize,
    job: impl Fn(usize) -> T + Sync,
) -> Vec<T> {
    let threads = threads.min(count / 64 + 1);
    if threads <= 1 || cfg!(target_arch = "wasm32") {
        return (0..count).map(job).collect();
    }
    let chunk = count.div_ceil(threads).max(1);
    let job = &job;
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..threads)
            .map(|thread| {
                let range = (thread * chunk).min(count)..((thread + 1) * chunk).min(count);
                scope.spawn(move || range.map(job).collect::<Vec<T>>())
            })
            .collect();
        let mut results = Vec::with_capacity(count);
        for handle in handles {
            match handle.join() {
                Ok(part) => results.extend(part),
                Err(panic) => std::panic::resume_unwind(panic),
            }
        }
        results
    })
}

/// The mesh an entry draws: morphed when it has active morph targets.
fn entry_mesh(entry: &MeshEntry) -> Arc<MeshData> {
    match (&entry.geometry, entry.morphed_mesh_data()) {
        (_, Some(morphed)) => Arc::new(morphed),
        (Geometry::Custom(shared), None) => Arc::clone(shared),
        (geometry, None) => Arc::new(geometry.to_mesh_data()),
    }
}

/// World length one unit of a mesh's lightmap UV square stands for: the square root of its
/// world area over the share of UV space it uses. `None` for a mesh without area in either.
fn receiver_scale(mesh: &MeshData, world: Mat4) -> Option<f64> {
    let (mut world_area, mut uv_area) = (0.0f64, 0.0f64);
    for triangle in mesh.indices.as_chunks::<3>().0 {
        let ids = triangle.map(usize::from);
        let (Some(a), Some(b), Some(c)) = (
            mesh.vertices.get(ids[0]),
            mesh.vertices.get(ids[1]),
            mesh.vertices.get(ids[2]),
        ) else {
            continue;
        };
        let [pa, pb, pc] = [a, b, c].map(|v| world.transform_point3(Vec3::from(v.pos)));
        let [ua, ub, uc] = ids.map(|i| Vec2::from(mesh.lightmap_uv(i)));
        world_area += f64::from((pb - pa).cross(pc - pa).length()) * 0.5;
        uv_area += f64::from((ub - ua).perp_dot(uc - ua).abs()) * 0.5;
    }
    let usable = world_area.is_finite() && uv_area.is_finite() && world_area > 0.0;
    (usable && uv_area > 1e-9).then(|| (world_area / uv_area).sqrt())
}

/// Side in texels of the square a mesh of [`receiver_scale`] `scale` spans at `density` texels
/// per world unit.
fn receiver_side(scale: f64, density: f32) -> u32 {
    (scale * f64::from(density) - 1e-3)
        .ceil()
        .clamp(2.0, 16_384.0) as u32
}

/// Packs one square per mesh into the atlas at `density`. Returns the atlas side, each square's
/// origin and each square's side, or `None` when they do not fit.
fn pack_receivers(
    scales: &[f64],
    density: f32,
    settings: &BakeSettings,
) -> Option<(u32, Vec<[u32; 2]>, Vec<u32>)> {
    let sides: Vec<u32> = scales
        .iter()
        .map(|scale| receiver_side(*scale, density))
        .collect();
    let sizes: Vec<[u32; 2]> = sides.iter().map(|side| [*side; 2]).collect();
    let (side, origins) =
        unwrap::pack_square(&sizes, settings.effective_padding(), settings.max_side())?;
    Some((side, origins, sides))
}

/// Gives every mesh that [`bake_lightmaps`] would bake, and that has no second UV set, generated
/// lightmap UVs ([`unwrap_lightmap_uvs`] under the mesh's world transform). Returns the nodes
/// whose geometry was replaced.
///
/// The charts are laid out for the density [`bake_lightmaps`] will reach with the same
/// settings: when the scene does not fit [`BakeSettings::max_atlas_size`] at
/// [`BakeSettings::texels_per_unit`], the density is lowered first and the meshes are unwrapped
/// at the lower one, so the padding between charts is still [`BakeSettings::padding`] texels.
/// Nothing is replaced when the meshes cannot fit at any density.
///
/// The mesh's geometry becomes a [`Geometry::Custom`] copy with the new UV set, so a parametric
/// shape is no longer batched with others like it. Meshes with morph targets are left alone:
/// their targets are tied to the vertex order.
pub fn generate_lightmap_uvs(scene: &mut Scene, settings: &BakeSettings) -> Vec<NodeId> {
    let padding = settings.effective_padding();
    let max_resolution = settings.max_side().saturating_sub(padding * 2);
    let _ = scene.graph().world_visibility_slice();
    let receiver_set = settings.receiver_filter();
    // Every receiver, with the mesh to unwrap where it has no lightmap UVs of its own.
    let receivers: Vec<(NodeId, Arc<MeshData>, Mat4, bool)> = scene
        .meshes()
        .iter()
        .filter(|entry| settings.receives_with_filter(entry, scene, receiver_set.as_ref()))
        .map(|entry| {
            let mesh = entry_mesh(entry);
            let unwrap = !mesh.has_lightmap_uvs() && entry.morph_targets.is_empty();
            (entry.node, mesh, scene.world_matrix(entry.node), unwrap)
        })
        .collect();
    if !receivers.iter().any(|receiver| receiver.3) {
        return Vec::new();
    }

    for density in settings.densities() {
        let mut unwrapped: Vec<(NodeId, MeshData)> = Vec::new();
        let mut scales = Vec::with_capacity(receivers.len());
        for (node, mesh, world, unwrap) in &receivers {
            let options = UnwrapOptions::default()
                .with_texels_per_unit(density)
                .with_padding(padding)
                .with_max_resolution(max_resolution)
                .with_transform(*world);
            let generated = unwrap
                .then(|| unwrap_lightmap_uvs(mesh, &options))
                .flatten();
            let scale = receiver_scale(generated.as_ref().map_or(mesh, |g| &g.mesh), *world);
            scales.extend(scale);
            if let Some(generated) = generated {
                unwrapped.push((*node, generated.mesh));
            }
        }
        if pack_receivers(&scales, density, settings).is_none() {
            continue;
        }
        let mut replaced = Vec::with_capacity(unwrapped.len());
        for (node, mesh) in unwrapped {
            if let Some(entry) = scene.mesh_mut(node) {
                entry.geometry = Geometry::custom(mesh);
                replaced.push(node);
            }
        }
        return replaced;
    }
    Vec::new()
}

/// Bakes the light of `scene` into one lightmap atlas, without changing the scene.
///
/// Every visible mesh with a [`crate::StandardMaterial`] (or those named by
/// [`BakeSettings::receivers`]) gets a square of the atlas, sized from its world-space area,
/// and is read through its second UV set or, without one, its first. UVs that overlap share
/// texels, so call [`generate_lightmap_uvs`] first for meshes that were not authored with
/// lightmap UVs, or use [`bake_scene_lightmaps`], which does both and applies the result.
///
/// Each texel gathers, in the units of a [`Lightmap`] and averaged over the part of the surface
/// it covers:
///
/// - the scene's directional, point, spot and rectangular area lights, with traced shadows, as
///   bright as the renderer's diffuse shading of them;
/// - the sky wherever a ray leaves the scene: the ambient light, the hemisphere light and the
///   environment map, each as light arriving from that direction;
/// - the glow of emissive surfaces, and all of the above bounced diffusely off other surfaces
///   up to [`BakeSettings::bounces`] times, tinted by their base color and albedo map.
///
/// Sky light is occluded, which the renderer's own ambient terms are not, and it differs from
/// them in the open too: a hemisphere light reaches an upward surface at about five sixths of
/// its sky color mixed with a sixth of its ground color, where the renderer shows the sky
/// color alone, and the tint the renderer gives the ambient light in a scene without an
/// environment map is not baked.
///
/// Light is blocked and bounced by visible, opaque, shadow-casting [`crate::Mesh`] nodes;
/// skinned, VAT, instanced, batched and LOD meshes take no part. The back of a single-sided
/// surface is black. The part of a texel buried inside another mesh is left out of its average,
/// and a texel buried for the most part takes the light of its neighbours.
///
/// With [`BakeSettings::directional`], each texel also records the direction its light comes
/// from, weighted by brightness: each path along its first ray, each lamp and area light along
/// the line to it.
pub fn bake_lightmaps(scene: &Scene, settings: &BakeSettings) -> LightmapBake {
    bake_lightmaps_on(scene, settings, available_threads())
}

/// [`bake_lightmaps`] traced on at most `threads` workers.
fn bake_lightmaps_on(scene: &Scene, settings: &BakeSettings, threads: usize) -> LightmapBake {
    let padding = settings.effective_padding();
    let filter = if padding >= BICUBIC_PADDING {
        LightmapFilter::Bicubic
    } else {
        LightmapFilter::Texture
    };
    let empty = LightmapBake {
        width: 0,
        height: 0,
        texels: Vec::new(),
        directions: Vec::new(),
        placements: Vec::new(),
        max_intensity: settings.max_intensity,
        filter,
    };

    // The meshes to bake and the world length their lightmap UVs span.
    let _ = scene.graph().world_visibility_slice();
    let receiver_set = settings.receiver_filter();
    let mut receivers: Vec<(NodeId, Arc<MeshData>, Mat4)> = Vec::new();
    let mut scales: Vec<f64> = Vec::new();
    for entry in scene.meshes() {
        if !settings.receives_with_filter(entry, scene, receiver_set.as_ref()) {
            continue;
        }
        let mesh = entry_mesh(entry);
        let world = scene.world_matrix(entry.node);
        if let Some(scale) = receiver_scale(&mesh, world) {
            receivers.push((entry.node, mesh, world));
            scales.push(scale);
        }
    }
    if receivers.is_empty() {
        return empty;
    }

    // Lower the density until the atlas fits.
    let Some((side, origins, sides)) = settings
        .densities()
        .find_map(|density| pack_receivers(&scales, density, settings))
    else {
        return empty;
    };
    let width = side;
    let height = origins
        .iter()
        .zip(&sides)
        .map(|(origin, side)| origin[1] + side + padding)
        .max()
        .unwrap_or(side)
        .min(side);

    let mut samples: Vec<Option<TexelSample>> = vec![None; (width * height) as usize];
    let mut triangles: Vec<AtlasTriangle> = Vec::new();
    let mut placements = Vec::with_capacity(receivers.len());
    for ((node, mesh, world), (origin, side)) in receivers.iter().zip(origins.iter().zip(&sides)) {
        let rect = TexelRect {
            x: origin[0],
            y: origin[1],
            size: *side,
        };
        rasterize(mesh, *world, rect, width, &mut samples, &mut triangles);
        placements.push(LightmapPlacement {
            node: *node,
            origin: *origin,
            resolution: rect.size,
            uv_scale: [
                rect.size as f32 / width as f32,
                rect.size as f32 / height as f32,
            ],
            uv_offset: [
                origin[0] as f32 / width as f32,
                origin[1] as f32 / height as f32,
            ],
        });
    }

    let shared: HashMap<NodeId, Arc<MeshData>> = receivers
        .iter()
        .map(|(node, mesh, _)| (*node, Arc::clone(mesh)))
        .collect();
    let world = BakeWorld::new(scene, &shared);
    let covered: Vec<(usize, TexelSample)> = samples
        .iter()
        .enumerate()
        .filter_map(|(slot, sample)| sample.map(|sample| (slot, sample)))
        .collect();
    let (count, bounces) = (settings.sample_count(), settings.bounce_count());
    let traced = parallel_map_on(threads, covered.len(), |index| {
        let (slot, sample) = covered[index];
        let (x, y) = (slot as u32 % width, slot as u32 / width);
        let corner = Vec2::new(x as f32, y as f32);
        let footprint = |offset: Vec2| sample.point(&triangles, corner, offset);
        let received = world.receive(sample.centre, Some(&footprint), bounces, count, |path| {
            Sampler::new(x, y, settings.seed, path)
        });
        // Mostly buried inside a mesh: leave the texel to dilation.
        (received.buried * 2 <= count).then_some(received.incoming)
    });

    let mut texels = vec![Vec3::ZERO; samples.len()];
    let mut toward = vec![Vec3::ZERO; samples.len()];
    let mut valid = vec![false; samples.len()];
    for (&(slot, _), incoming) in covered.iter().zip(traced) {
        if let Some(incoming) = incoming.filter(|incoming| incoming.light.is_finite()) {
            texels[slot] = incoming.light.max(Vec3::ZERO);
            toward[slot] = incoming.mean_direction();
            valid[slot] = true;
        }
    }
    // The directions are dilated from the same texels as the light, so both atlases match.
    let directions = if settings.directional {
        let mut direction_valid = valid.clone();
        dilate(
            &mut toward,
            &mut direction_valid,
            width,
            height,
            padding.max(1),
        );
        toward.iter().map(|mean| direction::encode(*mean)).collect()
    } else {
        Vec::new()
    };
    dilate(&mut texels, &mut valid, width, height, padding.max(1));

    LightmapBake {
        width,
        height,
        texels: texels.iter().map(Vec3::to_array).collect(),
        directions,
        placements,
        max_intensity: settings.max_intensity,
        filter,
    }
}

/// Bakes `scene`'s lightmaps and applies them: [`generate_lightmap_uvs`], [`bake_lightmaps`],
/// then [`LightmapBake::apply`]. Returns the atlas texture, or `None` when no mesh was baked.
///
/// The lights that were baked keep shining: turn them off, or the scene is lit twice.
pub fn bake_scene_lightmaps(scene: &mut Scene, settings: &BakeSettings) -> Option<TextureId> {
    generate_lightmap_uvs(scene, settings);
    bake_lightmaps(scene, settings).apply(scene)
}

/// Bakes an [`IrradianceVolume`] of `counts` probes over the box from `min` to `max`, for the
/// meshes a lightmap cannot light.
///
/// Each face of each probe gathers the light a surface at the probe facing that way would
/// receive, exactly as a texel of [`bake_lightmaps`] does, with [`BakeSettings::samples`] paths
/// and [`BakeSettings::bounces`] bounces. A probe inside a mesh sees little light, so keep the
/// box clear of walls and floors.
pub fn bake_irradiance_volume(
    scene: &Scene,
    min: Vec3,
    max: Vec3,
    counts: [u32; 3],
    settings: &BakeSettings,
) -> IrradianceVolume {
    const AXES: [Vec3; 6] = [
        Vec3::X,
        Vec3::NEG_X,
        Vec3::Y,
        Vec3::NEG_Y,
        Vec3::Z,
        Vec3::NEG_Z,
    ];
    let mut volume = IrradianceVolume::new(min, max, counts);
    let [nx, ny, nz] = volume.counts();
    let probe_count = (nx * ny * nz) as usize;
    let world = BakeWorld::new(scene, &HashMap::new());
    let (count, bounces) = (settings.sample_count(), settings.bounce_count());
    let index_of = |slot: usize| {
        let slot = slot as u32;
        [slot % nx, slot / nx % ny, slot / (nx * ny)]
    };
    let positions: Vec<Vec3> = (0..probe_count)
        .map(|slot| volume.probe_position(index_of(slot)))
        .collect();
    let faces = parallel_map(probe_count * 6, |job| {
        let (probe, face) = (job / 6, job % 6);
        // The face picks the row, so the six faces of a probe draw different sequences.
        let point = SurfacePoint {
            position: positions[probe],
            normal: AXES[face],
            geometric_normal: AXES[face],
        };
        let light = world
            .receive(point, None, bounces, count, |path| {
                Sampler::new(probe as u32, 0x800 + face as u32, settings.seed, path)
            })
            .incoming
            .light;
        if light.is_finite() {
            light.max(Vec3::ZERO).to_array()
        } else {
            [0.0; 3]
        }
    });
    for (probe, cube) in faces.as_chunks::<6>().0.iter().enumerate() {
        volume.set_probe(index_of(probe), AmbientCube::new(*cube));
    }
    volume
}
