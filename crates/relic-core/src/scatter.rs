//! Deterministic Procedural Content Generation (PCG) biome & foliage scatterer
//! ([`BiomeScatterer`], [`ScatterLayer`], [`ScatterRule`], [`PoissonDisk2D`], [`ExclusionZone`]),
//! automatic camera-distance [`LodHandoffSplit`] (near 3D [`crate::InstancedMesh`] ↔ far
//! [`crate::OctahedralImpostor`]), and unified gust + radial-vortex [`ScatterWindField`].
//!
//! Designed for open-world valleys, terraced hillsides, and architectural landscapes:
//!
//! 1. [`PoissonDisk2D`] generates `O(N)` Bridson blue-noise 2D candidate coordinates using an
//!    open-addressed spatial hash grid and seedable [`crate::math::hash`] RNG (100% deterministic
//!    across runs with zero clocks or global state).
//! 2. [`BiomeScatterer`] evaluates ordered [`ScatterLayer`]s (such as [`BiomeLayerKind::CanopyTrees`],
//!    [`BiomeLayerKind::MossyBoulders`], [`BiomeLayerKind::UnderstoryBushes`], and
//!    [`BiomeLayerKind::AlpineWildflowers`]) against any [`BiomeSurface`] height/normal sampler
//!    (closures, [`HeightSampler`], or `TerrainConfig` / `HeightField`), enforcing elevation bands,
//!    cliff slope limits, FBM moisture thresholds, [`ExclusionZone`] paths/clearings, and
//!    **inter-layer physical trunk/footprint exclusion radii** so boulders and shrubs never spawn
//!    inside tree trunks.
//! 3. [`LodHandoffSplit`] partitions scattered instances around the active camera with a
//!    configurable hysteresis deadzone, feeding near instances to [`crate::InstancedMesh`] and
//!    distant instances to [`crate::OctahedralImpostor`] with zero popping or boundary thrashing.
//! 4. [`ScatterWindField`] evaluates travelling valley gust fronts and localized [`WindVortex`]
//!    swirls into per-instance lean rotations and sway vectors.

mod lod;
mod poisson;
mod rule;
mod wind;

#[cfg(test)]
mod tests;

use glam::{Mat4, Quat, Vec2, Vec3};

use crate::impostor::ImpostorInstance;
use crate::scene::Transform;

pub use lod::{
    DEFAULT_IMPOSTOR_HANDOFF_DISTANCE, DEFAULT_IMPOSTOR_HYSTERESIS_BAND, LodHandoffSplit,
};
pub use poisson::{
    DEFAULT_MAX_POISSON_POINTS, DEFAULT_POISSON_ATTEMPTS, MAX_POISSON_ATTEMPTS,
    MIN_POISSON_ATTEMPTS, PoissonDisk2D,
};
pub use rule::{ExclusionZone, ScatterRule, scatter_fbm_2d};
pub use wind::{InstanceWindSample, ScatterWindField, WindVortex};

use poisson::{FootprintGrid2D, ScatterRng, sanitize_positive, sanitize_vec2};

/// Semantic archetype of a [`ScatterLayer`] inside a [`BiomeScatterer`] stack.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum BiomeLayerKind {
    /// Dominant overstory trees (pines, spruces, birches, oaks) reserving trunk footprints.
    CanopyTrees,
    /// Mid-tier shrubs, ferns, and krummholz bushes clustering beneath or around canopy gaps.
    UnderstoryBushes,
    /// Weathered granite/mossy boulders and talus rocks respecting tree trunk clearance.
    MossyBoulders,
    /// Fine ground-cover wildflowers, heather, and alpine tufts filling open meadow soil.
    AlpineWildflowers,
    /// User-defined custom prop or vegetation layer.
    #[default]
    Custom,
}

/// Height and surface-normal query interface sampled by [`BiomeScatterer`] at world-space `(x, z)`.
///
/// Automatically implemented for any `Fn(f32, f32) -> (f32, Vec3)` closure returning
/// `(elevation_y, unit_surface_normal)`, for [`HeightSampler`] wrapping a height-only closure
/// `Fn(f32, f32) -> f32`, and (with `feature = "terrain-clipmaps"`) for `TerrainConfig` and
/// `HeightFieldSurface`.
pub trait BiomeSurface {
    /// Samples `(elevation_y, surface_normal)` at world-space `(x, z)`.
    fn sample_height_normal(&self, x: f32, z: f32) -> (f32, Vec3);
}

impl<F> BiomeSurface for F
where
    F: Fn(f32, f32) -> (f32, Vec3),
{
    #[inline]
    fn sample_height_normal(&self, x: f32, z: f32) -> (f32, Vec3) {
        let (y, n) = (self)(x, z);
        let clean_y = if y.is_finite() { y } else { 0.0 };
        let clean_n = if n.is_finite() {
            n.try_normalize().unwrap_or(Vec3::Y)
        } else {
            Vec3::Y
        };
        (clean_y, clean_n)
    }
}

/// Adapter wrapping a height-only closure `Fn(f32, f32) -> f32` into a [`BiomeSurface`] via
/// analytic central-difference normals.
#[derive(Clone, Copy, Debug)]
pub struct HeightSampler<F> {
    /// Height closure `f(x, z) -> elevation_y`.
    pub height_fn: F,
    /// Central-difference step size in metres (`> 0.0`, default `0.25`).
    pub sample_step: f32,
}

impl<F> HeightSampler<F>
where
    F: Fn(f32, f32) -> f32,
{
    /// Wraps `height_fn` with central-difference step `sample_step` metres.
    #[inline]
    #[must_use]
    pub fn new(height_fn: F, sample_step: f32) -> Self {
        Self {
            height_fn,
            sample_step: sanitize_positive(sample_step, 0.25),
        }
    }
}

impl<F> BiomeSurface for HeightSampler<F>
where
    F: Fn(f32, f32) -> f32,
{
    #[inline]
    fn sample_height_normal(&self, x: f32, z: f32) -> (f32, Vec3) {
        let eps = sanitize_positive(self.sample_step, 0.25);
        let h = (self.height_fn)(x, z);
        let hl = (self.height_fn)(x - eps, z);
        let hr = (self.height_fn)(x + eps, z);
        let hd = (self.height_fn)(x, z - eps);
        let hu = (self.height_fn)(x, z + eps);
        let clean_y = if h.is_finite() { h } else { 0.0 };
        let normal = if hl.is_finite() && hr.is_finite() && hd.is_finite() && hu.is_finite() {
            Vec3::new(hl - hr, 2.0 * eps, hd - hu)
                .try_normalize()
                .unwrap_or(Vec3::Y)
        } else {
            Vec3::Y
        };
        (clean_y, normal)
    }
}

#[cfg(feature = "terrain-clipmaps")]
impl BiomeSurface for crate::TerrainConfig {
    #[inline]
    fn sample_height_normal(&self, x: f32, z: f32) -> (f32, Vec3) {
        (self.sample_height(x, z), self.sample_normal(x, z))
    }
}

/// [`BiomeSurface`] view over a [`crate::HeightField`] centered at `origin` with horizontal span
/// `world_size` and vertical scale `max_height`.
#[cfg(feature = "terrain-clipmaps")]
#[derive(Clone, Copy, Debug)]
pub struct HeightFieldSurface<'a> {
    /// Source normalized heightfield.
    pub heightfield: &'a crate::HeightField,
    /// Horizontal world-space span in metres (`> 0.0`).
    pub world_size: f32,
    /// Peak elevation scale in metres (`>= 0.0`).
    pub max_height: f32,
    /// World-space XZ center of the heightfield.
    pub origin: Vec2,
}

#[cfg(feature = "terrain-clipmaps")]
impl<'a> HeightFieldSurface<'a> {
    /// Creates a [`BiomeSurface`] view over `heightfield` centered at `(0, 0)`.
    #[inline]
    #[must_use]
    pub const fn new(
        heightfield: &'a crate::HeightField,
        world_size: f32,
        max_height: f32,
    ) -> Self {
        Self {
            heightfield,
            world_size,
            max_height,
            origin: Vec2::ZERO,
        }
    }

    /// Offsets the world-space XZ center of the heightfield.
    #[inline]
    #[must_use]
    pub const fn with_origin(mut self, origin: Vec2) -> Self {
        self.origin = origin;
        self
    }
}

#[cfg(feature = "terrain-clipmaps")]
impl BiomeSurface for HeightFieldSurface<'_> {
    #[inline]
    fn sample_height_normal(&self, x: f32, z: f32) -> (f32, Vec3) {
        let ox = if self.origin.x.is_finite() {
            self.origin.x
        } else {
            0.0
        };
        let oz = if self.origin.y.is_finite() {
            self.origin.y
        } else {
            0.0
        };
        let lx = x - ox;
        let lz = z - oz;
        (
            self.heightfield
                .sample_height(lx, lz, self.world_size, self.max_height),
            self.heightfield
                .sample_normal(lx, lz, self.world_size, self.max_height),
        )
    }
}

/// One deterministically scattered world-space prop or foliage instance emitted by [`BiomeScatterer`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScatterInstance {
    /// World-space ground placement position `(x, elevation_y, z)`.
    pub position: Vec3,
    /// World-space 3D orientation (local `+Y` yawed and blended toward `surface_normal`).
    pub rotation: Quat,
    /// Uniform scale multiplier (`> 0.0`).
    pub scale: f32,
    /// **Linear** RGB per-instance albedo tint.
    pub tint: [f32; 3],
    /// Unit terrain normal sampled at `(position.x, position.z)`.
    pub surface_normal: Vec3,
    /// Terrain slope angle in radians (`0.0` = flat horizontal).
    pub slope_rad: f32,
    /// Local FBM moisture/density value in `[0.0, 1.0]`.
    pub moisture: f32,
    /// Deterministic per-instance hash token for sub-species selection and wind phase variation.
    pub variant_hash: u32,
}

impl ScatterInstance {
    /// Converts this instance into a [`Transform`] with uniform `Vec3::splat(self.scale)`.
    #[inline]
    #[must_use]
    pub fn transform(&self) -> Transform {
        Transform {
            position: self.position,
            rotation: self.rotation,
            scale: Vec3::splat(self.scale),
            visible: true,
        }
    }

    /// Local-to-world [`Mat4`] suitable for [`crate::InstancedMesh`].
    #[inline]
    #[must_use]
    pub fn matrix(&self) -> Mat4 {
        Mat4::from_scale_rotation_translation(Vec3::splat(self.scale), self.rotation, self.position)
    }

    /// Converts this instance into a Wave 31B [`ImpostorInstance`] with matching origin, scale,
    /// 3D orientation, and linear RGB tint.
    #[inline]
    #[must_use]
    pub const fn to_impostor_instance(&self) -> ImpostorInstance {
        ImpostorInstance {
            position: self.position,
            scale: self.scale,
            rotation: self.rotation,
            tint: self.tint,
        }
    }

    /// Deterministically selects a sub-species/variant index in `0..variant_count`.
    #[inline]
    #[must_use]
    pub const fn variant_index(&self, variant_count: usize) -> usize {
        if variant_count <= 1 {
            0
        } else {
            (self.variant_hash as usize) % variant_count
        }
    }
}

/// One ordered biome layer (spacing, physical trunk/rock footprint radius, and [`ScatterRule`])
/// evaluated inside a [`BiomeScatterer`].
#[derive(Clone, Debug, PartialEq)]
pub struct ScatterLayer {
    /// Identifier label for looking up emitted instances in [`BiomeScatterOutput`].
    pub name: String,
    /// Semantic layer archetype.
    pub kind: BiomeLayerKind,
    /// Intra-layer 2D Poisson-disk minimum spacing in metres (`> 0.0`).
    pub min_spacing: f32,
    /// Physical trunk/rock radius in metres reserved at `scale = 1.0` so later layers cannot
    /// overlap this instance (`0.0` reserves no inter-layer obstacle).
    pub footprint_radius: f32,
    /// Extra safety margin in metres required between this layer's footprint and prior layers'
    /// footprints (default `0.0`).
    pub prior_clearance: f32,
    /// Whether candidates in this layer reject placements overlapping prior layers' footprints
    /// (default `true`).
    pub respect_prior_layers: bool,
    /// Layer-specific seed salt added to [`BiomeScatterer::seed`].
    pub seed_offset: u64,
    /// Optional cap on emitted instances for this layer.
    pub max_instances: Option<usize>,
    /// Environmental filtering and variation rules.
    pub rule: ScatterRule,
}

impl ScatterLayer {
    /// Creates a custom scatter layer with `name`, Poisson-disk `min_spacing`, and `rule`.
    #[must_use]
    pub fn new(name: impl Into<String>, min_spacing: f32, rule: ScatterRule) -> Self {
        Self {
            name: name.into(),
            kind: BiomeLayerKind::Custom,
            min_spacing: sanitize_positive(min_spacing, 2.0),
            footprint_radius: 0.0,
            prior_clearance: 0.0,
            respect_prior_layers: true,
            seed_offset: 0,
            max_instances: None,
            rule,
        }
    }

    /// Preset overstory tree layer (`CanopyTrees`): upright trunks (`normal_align = 0.12`),
    /// moderate slope limit (`34°`), and `0.85 m` unit trunk footprint exclusion radius.
    #[must_use]
    pub fn canopy_trees(min_spacing: f32) -> Self {
        let sp = sanitize_positive(min_spacing, 4.5);
        Self::new(
            "canopy_trees",
            sp,
            ScatterRule::new()
                .with_max_slope(34.0_f32.to_radians())
                .with_scale_range(0.82, 1.28)
                .with_normal_align(0.12)
                .with_tint_variation(0.15),
        )
        .with_kind(BiomeLayerKind::CanopyTrees)
        .with_footprint_radius(0.85)
        .with_seed_offset(101)
    }

    /// Preset mossy boulder layer (`MossyBoulders`): seated along terrain slope (`normal_align = 0.55`),
    /// up to `50°` talus slopes, `1.10 m` unit rock footprint, and `0.25 m` trunk clearance.
    #[must_use]
    pub fn mossy_boulders(min_spacing: f32) -> Self {
        let sp = sanitize_positive(min_spacing, 5.0);
        Self::new(
            "mossy_boulders",
            sp,
            ScatterRule::new()
                .with_max_slope(50.0_f32.to_radians())
                .with_scale_range(0.65, 1.45)
                .with_normal_align(0.55)
                .with_tint_variation(0.18),
        )
        .with_kind(BiomeLayerKind::MossyBoulders)
        .with_footprint_radius(1.10)
        .with_prior_clearance(0.25)
        .with_seed_offset(202)
    }

    /// Preset understory shrub layer (`UnderstoryBushes`): moisture-clustered bushes avoiding
    /// tree trunks and boulders (`0.45 m` unit footprint).
    #[must_use]
    pub fn understory_bushes(min_spacing: f32) -> Self {
        let sp = sanitize_positive(min_spacing, 2.2);
        Self::new(
            "understory_bushes",
            sp,
            ScatterRule::new()
                .with_max_slope(38.0_f32.to_radians())
                .with_moisture_noise(0.32, 0.03)
                .with_scale_range(0.75, 1.28)
                .with_normal_align(0.28)
                .with_tint_variation(0.18),
        )
        .with_kind(BiomeLayerKind::UnderstoryBushes)
        .with_footprint_radius(0.45)
        .with_prior_clearance(0.15)
        .with_seed_offset(303)
    }

    /// Preset alpine wildflower ground-cover layer (`AlpineWildflowers`): dense meadow clusters
    /// respecting tree trunk, boulder, and shrub footprints.
    #[must_use]
    pub fn alpine_wildflowers(min_spacing: f32) -> Self {
        let sp = sanitize_positive(min_spacing, 1.1);
        Self::new(
            "alpine_wildflowers",
            sp,
            ScatterRule::new()
                .with_max_slope(30.0_f32.to_radians())
                .with_moisture_noise(0.38, 0.045)
                .with_scale_range(0.75, 1.35)
                .with_normal_align(0.68)
                .with_tint_variation(0.22),
        )
        .with_kind(BiomeLayerKind::AlpineWildflowers)
        .with_prior_clearance(0.12)
        .with_seed_offset(404)
    }

    /// Overrides the layer's lookup name.
    #[must_use]
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }

    /// Sets the semantic [`BiomeLayerKind`].
    #[inline]
    #[must_use]
    pub const fn with_kind(mut self, kind: BiomeLayerKind) -> Self {
        self.kind = kind;
        self
    }

    /// Replaces the layer's [`ScatterRule`].
    #[must_use]
    pub fn with_rule(mut self, rule: ScatterRule) -> Self {
        self.rule = rule;
        self
    }

    /// Sets the physical trunk/footprint radius in metres at `scale = 1.0` (`>= 0.0`).
    #[inline]
    #[must_use]
    pub fn with_footprint_radius(mut self, radius: f32) -> Self {
        self.footprint_radius = if radius.is_finite() {
            radius.max(0.0)
        } else {
            0.0
        };
        self
    }

    /// Sets extra clearance padding in metres from prior layers' footprints (`>= 0.0`).
    #[inline]
    #[must_use]
    pub fn with_prior_clearance(mut self, clearance: f32) -> Self {
        self.prior_clearance = if clearance.is_finite() {
            clearance.max(0.0)
        } else {
            0.0
        };
        self
    }

    /// Enables or disables checking against prior layers' physical footprints.
    #[inline]
    #[must_use]
    pub const fn with_respect_prior_layers(mut self, respect: bool) -> Self {
        self.respect_prior_layers = respect;
        self
    }

    /// Sets the deterministic per-layer seed salt.
    #[inline]
    #[must_use]
    pub const fn with_seed_offset(mut self, seed_offset: u64) -> Self {
        self.seed_offset = seed_offset;
        self
    }

    /// Caps the maximum number of emitted instances for this layer.
    #[inline]
    #[must_use]
    pub const fn with_max_instances(mut self, max_instances: usize) -> Self {
        self.max_instances = Some(max_instances);
        self
    }
}

/// Emitted instances for a single [`ScatterLayer`].
#[derive(Clone, Debug, PartialEq)]
pub struct ScatterLayerOutput {
    /// Layer name from [`ScatterLayer::name`].
    pub name: String,
    /// Layer archetype from [`ScatterLayer::kind`].
    pub kind: BiomeLayerKind,
    /// Deterministically placed world-space instances.
    pub instances: Vec<ScatterInstance>,
}

/// Multi-layer placement result produced by [`BiomeScatterer::scatter`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct BiomeScatterOutput {
    /// Ordered layer outputs matching [`BiomeScatterer::layers`].
    pub layers: Vec<ScatterLayerOutput>,
}

impl BiomeScatterOutput {
    /// Looks up layer `index`.
    #[inline]
    #[must_use]
    pub fn layer(&self, index: usize) -> Option<&ScatterLayerOutput> {
        self.layers.get(index)
    }

    /// Looks up the first layer named `name`.
    #[inline]
    #[must_use]
    pub fn layer_by_name(&self, name: &str) -> Option<&ScatterLayerOutput> {
        self.layers.iter().find(|l| l.name == name)
    }

    /// Returns instances of the first layer matching `kind` (or `&[]` if absent).
    #[inline]
    #[must_use]
    pub fn instances_of(&self, kind: BiomeLayerKind) -> &[ScatterInstance] {
        self.layers
            .iter()
            .find(|l| l.kind == kind)
            .map_or(&[], |l| l.instances.as_slice())
    }

    /// Total number of scattered instances across all layers.
    #[inline]
    #[must_use]
    pub fn total_instances(&self) -> usize {
        self.layers.iter().map(|l| l.instances.len()).sum()
    }
}

/// Multi-layer deterministic PCG biome & foliage scatterer.
///
/// Evaluates ordered [`ScatterLayer`]s across a 2D XZ bounding region against any [`BiomeSurface`]
/// sampler, sharing [`ExclusionZone`]s (paths, clearings, buildings) and propagating physical
/// trunk/boulder footprint exclusions from earlier layers into later layers.
#[derive(Clone, Debug, PartialEq)]
pub struct BiomeScatterer {
    /// Minimum world-space XZ corner `(min_x, min_z)`.
    pub bounds_min: Vec2,
    /// Maximum world-space XZ corner `(max_x, max_z)`.
    pub bounds_max: Vec2,
    /// Master 64-bit deterministic biome seed.
    pub seed: u64,
    /// Bridson Poisson-disk candidate attempts (`k`, default `30`).
    pub poisson_attempts: u32,
    /// Shared 2D [`ExclusionZone`]s applied across every layer in [`Self::layers`].
    pub shared_exclusions: Vec<ExclusionZone>,
    /// Ordered biome layers evaluated top-to-bottom (e.g. trees → boulders → shrubs → wildflowers).
    pub layers: Vec<ScatterLayer>,
}

impl Default for BiomeScatterer {
    #[inline]
    fn default() -> Self {
        Self::centered(Vec2::splat(120.0))
    }
}

impl BiomeScatterer {
    /// Creates an empty multi-layer biome scatterer spanning `[bounds_min, bounds_max]`.
    #[inline]
    #[must_use]
    pub fn new(bounds_min: Vec2, bounds_max: Vec2) -> Self {
        let a = sanitize_vec2(bounds_min, Vec2::splat(-60.0));
        let b = sanitize_vec2(bounds_max, Vec2::splat(60.0));
        Self {
            bounds_min: a.min(b),
            bounds_max: a.max(b),
            seed: 42,
            poisson_attempts: DEFAULT_POISSON_ATTEMPTS,
            shared_exclusions: Vec::new(),
            layers: Vec::new(),
        }
    }

    /// Creates an empty multi-layer biome scatterer centered at `(0, 0)` spanning
    /// `[-extent/2, +extent/2]`.
    #[inline]
    #[must_use]
    pub fn centered(extent: Vec2) -> Self {
        let half = 0.5 * sanitize_vec2(extent, Vec2::splat(120.0)).abs();
        Self::new(-half, half)
    }

    /// Sets the master deterministic 64-bit seed.
    #[inline]
    #[must_use]
    pub const fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Sets Bridson's per-point candidate attempts (`k`, clamped to `4..=128`).
    #[inline]
    #[must_use]
    pub fn with_poisson_attempts(mut self, attempts: u32) -> Self {
        self.poisson_attempts = attempts.clamp(MIN_POISSON_ATTEMPTS, MAX_POISSON_ATTEMPTS);
        self
    }

    /// Appends a shared [`ExclusionZone`] applied across all layers.
    #[must_use]
    pub fn with_exclusion(mut self, zone: ExclusionZone) -> Self {
        self.shared_exclusions.push(zone);
        self
    }

    /// Appends an ordered [`ScatterLayer`] to the evaluation stack.
    #[must_use]
    pub fn with_layer(mut self, layer: ScatterLayer) -> Self {
        self.layers.push(layer);
        self
    }

    /// Evaluates all ordered [`ScatterLayer`]s deterministically against `surface`.
    #[must_use]
    pub fn scatter(&self, surface: &impl BiomeSurface) -> BiomeScatterOutput {
        let a = sanitize_vec2(self.bounds_min, Vec2::ZERO);
        let b = sanitize_vec2(self.bounds_max, Vec2::ZERO);
        let lo = a.min(b);
        let hi = a.max(b);

        let max_footprint_cell = self
            .layers
            .iter()
            .map(|l| {
                let max_s = l.rule.scale_range.0.max(l.rule.scale_range.1).max(1.0);
                l.footprint_radius.max(0.0) * max_s * 2.0
            })
            .fold(2.0_f32, f32::max);

        let mut footprints = FootprintGrid2D::new(lo, hi, max_footprint_cell);
        let mut out_layers = Vec::with_capacity(self.layers.len());

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let layer_seed = self
                .seed
                .wrapping_add(layer.seed_offset)
                .wrapping_add((layer_idx as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));

            let candidates = PoissonDisk2D::new(lo, hi, layer.min_spacing)
                .with_seed(layer_seed)
                .with_max_attempts(self.poisson_attempts)
                .generate();

            let mut rng = ScatterRng::new(layer_seed, 0x4c41_5945_525f_4556);
            let cap = layer
                .max_instances
                .map_or(candidates.len(), |m| m.min(candidates.len()));
            let mut placed = Vec::with_capacity(cap.min(4096));

            for xz in candidates {
                if layer.max_instances.is_some_and(|max| placed.len() >= max) {
                    break;
                }
                let (y, normal) = surface.sample_height_normal(xz.x, xz.y);
                let Some((moisture, slope_rad)) = layer.rule.evaluate_acceptance(
                    xz,
                    y,
                    normal,
                    &self.shared_exclusions,
                    layer_seed,
                    &mut rng,
                ) else {
                    continue;
                };

                let (scale, rotation, tint) =
                    layer.rule.sample_variation(normal, moisture, &mut rng);
                let own_footprint = layer.footprint_radius.max(0.0) * scale;
                let required_margin = own_footprint + layer.prior_clearance.max(0.0);

                if layer.respect_prior_layers && footprints.overlaps(xz, required_margin) {
                    continue;
                }

                let variant_hash = rng.next_u32();
                if own_footprint > 0.0 {
                    footprints.insert(xz, own_footprint);
                }

                placed.push(ScatterInstance {
                    position: Vec3::new(xz.x, y, xz.y),
                    rotation,
                    scale,
                    tint,
                    surface_normal: normal,
                    slope_rad,
                    moisture,
                    variant_hash,
                });
            }

            out_layers.push(ScatterLayerOutput {
                name: layer.name.clone(),
                kind: layer.kind,
                instances: placed,
            });
        }

        BiomeScatterOutput { layers: out_layers }
    }
}
