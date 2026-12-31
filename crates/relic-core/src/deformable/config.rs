//! Configuration, material presets, and contact imprint descriptors for
//! [`super::DeformableSurfaceField`].

use glam::{Vec2, Vec3};

use crate::color::{hex_rgb, srgb_to_linear};
use crate::raycast::Aabb;

/// Default heightfield texel resolution per axis (`256 × 256`).
pub const DEFAULT_DEFORMABLE_RESOLUTION: u32 = 256;
/// Minimum heightfield texel resolution per axis (`32 × 32`).
pub const MIN_DEFORMABLE_RESOLUTION: u32 = 32;
/// Maximum heightfield texel resolution per axis (`1024 × 1024`).
pub const MAX_DEFORMABLE_RESOLUTION: u32 = 1024;

/// Default tessellated ground-mesh quad subdivisions per axis (`192 × 192`).
pub const DEFAULT_DEFORMABLE_MESH_SUBDIVISIONS: u32 = 192;
/// Minimum tessellated ground-mesh quad subdivisions per axis (`16 × 16`).
pub const MIN_DEFORMABLE_MESH_SUBDIVISIONS: u32 = 16;
/// Maximum tessellated ground-mesh quad subdivisions per axis (`384 × 384`).
pub const MAX_DEFORMABLE_MESH_SUBDIVISIONS: u32 = 384;

/// Physical material preset for a [`DeformableSurfaceConfig`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum DeformableSurfacePreset {
    /// Crisp alpine powder snow with cool glacial-blue subsurface scatter and intense diamond
    /// crystalline micro-facet glints.
    #[default]
    FreshSnow,
    /// Damp golden coastal sand with warm pore-water darkening, low glossy track roughness, and
    /// fine quartz mineral glints.
    WetSand,
    /// Waterlogged dark earth mud with tall squishy berms, warm dark rut tinting, and slick
    /// specular water pooling in compressed grooves.
    SoftMud,
}

impl DeformableSurfacePreset {
    /// All built-in deformable surface presets in UI display order.
    pub const ALL: [Self; 3] = [Self::FreshSnow, Self::WetSand, Self::SoftMud];

    /// Human-readable display label.
    #[inline]
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::FreshSnow => "Fresh Snow",
            Self::WetSand => "Wet Sand",
            Self::SoftMud => "Soft Mud",
        }
    }
}

/// Configuration for a deformable ground surface patch ([`super::DeformableSurfaceField`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DeformableSurfaceConfig {
    /// Whether the deformable surface pass renders this field (default `true`).
    pub enabled: bool,
    /// Active surface material preset (default [`DeformableSurfacePreset::FreshSnow`]).
    pub preset: DeformableSurfacePreset,
    /// World-space XZ center `[x, z]` of the deformable patch in meters (default `[0.0, 0.0]`).
    pub center: [f32; 2],
    /// Undisturbed world-space Y elevation in meters (default `0.0`).
    pub base_height: f32,
    /// World-space horizontal extent `[size_x, size_z]` in meters (default `[16.0, 16.0]`).
    pub world_size: [f32; 2],
    /// Square heightfield accumulator resolution per axis (`32..=1024`, default `256`).
    pub resolution: u32,
    /// Displaced ground-mesh quad subdivisions per axis (`16..=384`, default `192`).
    pub mesh_subdivisions: u32,
    /// Maximum downward track depression depth in meters (`0.01..=2.0`, default `0.32`).
    pub max_depth: f32,
    /// Ratio of compacted rim berm height relative to track depression depth (`0.0..=1.5`).
    pub berm_height_ratio: f32,
    /// Ratio of compacted rim berm radial width relative to imprint radius (`0.15..=2.0`).
    pub berm_width_ratio: f32,
    /// Exponential snowfall / wind-fill recovery rate in `1/s` (`0.0` disables recovery).
    pub recovery_rate: f32,
    /// View-dependent crystalline micro-facet glint HDR intensity (`>= 0.0`).
    pub glint_intensity: f32,
    /// World-space micro-facet glint cell density in cells per meter (`8.0..=400.0`).
    pub glint_density: f32,
    /// Linear RGB albedo of undisturbed surface material.
    pub albedo: [f32; 3],
    /// Linear RGB albedo tint inside compressed track cavities (cool blue ice or damp dark sand/mud).
    pub cavity_tint: [f32; 3],
    /// Linear RGB subsurface wrap-scattering tint across thin sunlit berms and shadow terminators.
    pub subsurface_tint: [f32; 3],
    /// Subsurface wrap-scattering and damp-darkening strength (`0.0..=2.0`).
    pub subsurface_strength: f32,
    /// Perceptual roughness of undisturbed surface (`0.04..=1.0`).
    pub roughness: f32,
    /// Perceptual roughness inside compressed ruts (`0.04..=1.0`; lower values yield icy or wet sheen).
    pub track_roughness: f32,
    /// Track-cavity ambient-occlusion darkening strength (`0.0..=2.0`, default `0.88`).
    pub cavity_ao_strength: f32,
}

impl Default for DeformableSurfaceConfig {
    fn default() -> Self {
        Self::fresh_snow()
    }
}

impl DeformableSurfaceConfig {
    /// Creates a [`DeformableSurfacePreset::FreshSnow`] configuration.
    #[must_use]
    pub fn new() -> Self {
        Self::fresh_snow()
    }

    /// Builds a configuration initialized from `preset`.
    #[must_use]
    pub fn from_preset(preset: DeformableSurfacePreset) -> Self {
        match preset {
            DeformableSurfacePreset::FreshSnow => Self::fresh_snow(),
            DeformableSurfacePreset::WetSand => Self::wet_sand(),
            DeformableSurfacePreset::SoftMud => Self::soft_mud(),
        }
    }

    /// Deep sunlit alpine powder snow with cool glacial-blue subsurface wrap scatter, high cavity
    /// contrast, and crisp diamond micro-glints.
    #[must_use]
    pub fn fresh_snow() -> Self {
        Self {
            enabled: true,
            preset: DeformableSurfacePreset::FreshSnow,
            center: [0.0, 0.0],
            base_height: 0.0,
            world_size: [16.0, 16.0],
            resolution: DEFAULT_DEFORMABLE_RESOLUTION,
            mesh_subdivisions: DEFAULT_DEFORMABLE_MESH_SUBDIVISIONS,
            max_depth: 0.32,
            berm_height_ratio: 0.44,
            berm_width_ratio: 0.56,
            recovery_rate: 0.035,
            glint_intensity: 1.45,
            glint_density: 88.0,
            albedo: srgb_to_linear(hex_rgb(0xf2f6fc)),
            cavity_tint: srgb_to_linear(hex_rgb(0x9ec0e6)),
            subsurface_tint: srgb_to_linear(hex_rgb(0x5ca4f2)),
            subsurface_strength: 0.78,
            roughness: 0.46,
            track_roughness: 0.30,
            cavity_ao_strength: 0.88,
        }
    }

    /// Damp coastal golden sand with warm pore-water darkening in compressed tracks and fine
    /// mineral quartz sparkles.
    #[must_use]
    pub fn wet_sand() -> Self {
        let mut cfg = Self::fresh_snow();
        cfg.apply_preset(DeformableSurfacePreset::WetSand);
        cfg
    }

    /// Soft waterlogged earth mud with prominent displaced berms and slick glossy rut bottoms.
    #[must_use]
    pub fn soft_mud() -> Self {
        let mut cfg = Self::fresh_snow();
        cfg.apply_preset(DeformableSurfacePreset::SoftMud);
        cfg
    }

    /// Applies the physical appearance and deformation profile of `preset` in place while
    /// preserving spatial placement (`enabled`, `center`, `base_height`, `world_size`,
    /// `resolution`, `mesh_subdivisions`, and `recovery_rate`).
    pub fn apply_preset(&mut self, preset: DeformableSurfacePreset) {
        self.preset = preset;
        match preset {
            DeformableSurfacePreset::FreshSnow => {
                self.max_depth = 0.32;
                self.berm_height_ratio = 0.44;
                self.berm_width_ratio = 0.56;
                self.glint_intensity = 1.45;
                self.glint_density = 88.0;
                self.albedo = srgb_to_linear(hex_rgb(0xf2f6fc));
                self.cavity_tint = srgb_to_linear(hex_rgb(0x9ec0e6));
                self.subsurface_tint = srgb_to_linear(hex_rgb(0x5ca4f2));
                self.subsurface_strength = 0.78;
                self.roughness = 0.46;
                self.track_roughness = 0.30;
                self.cavity_ao_strength = 0.88;
            }
            DeformableSurfacePreset::WetSand => {
                self.max_depth = 0.24;
                self.berm_height_ratio = 0.38;
                self.berm_width_ratio = 0.50;
                self.glint_intensity = 0.42;
                self.glint_density = 116.0;
                self.albedo = srgb_to_linear(hex_rgb(0xd4b384));
                self.cavity_tint = srgb_to_linear(hex_rgb(0x755331));
                self.subsurface_tint = srgb_to_linear(hex_rgb(0x8a5c32));
                self.subsurface_strength = 0.52;
                self.roughness = 0.58;
                self.track_roughness = 0.16;
                self.cavity_ao_strength = 0.94;
            }
            DeformableSurfacePreset::SoftMud => {
                self.max_depth = 0.28;
                self.berm_height_ratio = 0.56;
                self.berm_width_ratio = 0.64;
                self.glint_intensity = 0.16;
                self.glint_density = 64.0;
                self.albedo = srgb_to_linear(hex_rgb(0x634b38));
                self.cavity_tint = srgb_to_linear(hex_rgb(0x2b1e14));
                self.subsurface_tint = srgb_to_linear(hex_rgb(0x472e1c));
                self.subsurface_strength = 0.48;
                self.roughness = 0.48;
                self.track_roughness = 0.10;
                self.cavity_ao_strength = 1.02;
            }
        }
    }

    /// Switches material parameters to `preset` while keeping spatial bounds and resolution.
    #[must_use]
    pub fn with_preset(mut self, preset: DeformableSurfacePreset) -> Self {
        self.apply_preset(preset);
        self
    }

    /// Enables or disables rendering of this deformable surface.
    #[inline]
    #[must_use]
    pub const fn with_enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }

    /// Sets the world-space XZ center `[x, z]` in meters.
    #[inline]
    #[must_use]
    pub const fn with_center(mut self, center: [f32; 2]) -> Self {
        self.center = center;
        self
    }

    /// Sets the undisturbed world-space Y elevation in meters.
    #[inline]
    #[must_use]
    pub const fn with_base_height(mut self, base_height: f32) -> Self {
        self.base_height = base_height;
        self
    }

    /// Sets the world-space horizontal extent `[size_x, size_z]` in meters.
    #[inline]
    #[must_use]
    pub const fn with_world_size(mut self, world_size: [f32; 2]) -> Self {
        self.world_size = world_size;
        self
    }

    /// Sets a square world-space horizontal extent `[size, size]` in meters.
    #[inline]
    #[must_use]
    pub const fn with_uniform_size(mut self, size: f32) -> Self {
        self.world_size = [size, size];
        self
    }

    /// Sets the square heightfield accumulator resolution (`32..=1024`).
    #[inline]
    #[must_use]
    pub fn with_resolution(mut self, resolution: u32) -> Self {
        self.resolution = resolution.clamp(MIN_DEFORMABLE_RESOLUTION, MAX_DEFORMABLE_RESOLUTION);
        self
    }

    /// Sets the tessellated ground-mesh quad subdivisions per axis (`16..=384`).
    #[inline]
    #[must_use]
    pub fn with_mesh_subdivisions(mut self, subdivisions: u32) -> Self {
        self.mesh_subdivisions = subdivisions.clamp(
            MIN_DEFORMABLE_MESH_SUBDIVISIONS,
            MAX_DEFORMABLE_MESH_SUBDIVISIONS,
        );
        self
    }

    /// Sets the maximum track depression depth in meters (`0.01..=2.0`).
    #[inline]
    #[must_use]
    pub const fn with_max_depth(mut self, max_depth: f32) -> Self {
        self.max_depth = max_depth;
        self
    }

    /// Sets the compacted rim berm height ratio relative to track depth (`0.0..=1.5`).
    #[inline]
    #[must_use]
    pub const fn with_berm_height_ratio(mut self, ratio: f32) -> Self {
        self.berm_height_ratio = ratio;
        self
    }

    /// Sets the compacted rim berm radial width ratio relative to imprint radius (`0.15..=2.0`).
    #[inline]
    #[must_use]
    pub const fn with_berm_width_ratio(mut self, ratio: f32) -> Self {
        self.berm_width_ratio = ratio;
        self
    }

    /// Sets the exponential snowfall / wind-fill recovery rate in `1/s` (`0.0` = permanent tracks).
    #[inline]
    #[must_use]
    pub const fn with_recovery_rate(mut self, rate: f32) -> Self {
        self.recovery_rate = rate;
        self
    }

    /// Sets the view-dependent crystalline micro-facet glint HDR intensity (`>= 0.0`).
    #[inline]
    #[must_use]
    pub const fn with_glint_intensity(mut self, intensity: f32) -> Self {
        self.glint_intensity = intensity;
        self
    }

    /// Sets the world-space micro-facet glint cell density in cells per meter (`8.0..=400.0`).
    #[inline]
    #[must_use]
    pub const fn with_glint_density(mut self, density: f32) -> Self {
        self.glint_density = density;
        self
    }

    /// Sets the linear RGB undisturbed surface albedo.
    #[inline]
    #[must_use]
    pub const fn with_albedo(mut self, albedo: [f32; 3]) -> Self {
        self.albedo = albedo;
        self
    }

    /// Sets the undisturbed surface albedo from an sRGB `0xRRGGBB` hex color.
    #[must_use]
    pub fn with_albedo_hex(mut self, hex_srgb: u32) -> Self {
        self.albedo = srgb_to_linear(hex_rgb(hex_srgb));
        self
    }

    /// Sets the linear RGB compressed groove / cavity albedo tint.
    #[inline]
    #[must_use]
    pub const fn with_cavity_tint(mut self, tint: [f32; 3]) -> Self {
        self.cavity_tint = tint;
        self
    }

    /// Sets the compressed groove / cavity albedo tint from an sRGB `0xRRGGBB` hex color.
    #[must_use]
    pub fn with_cavity_tint_hex(mut self, hex_srgb: u32) -> Self {
        self.cavity_tint = srgb_to_linear(hex_rgb(hex_srgb));
        self
    }

    /// Sets the linear RGB subsurface wrap-scattering tint.
    #[inline]
    #[must_use]
    pub const fn with_subsurface_tint(mut self, tint: [f32; 3]) -> Self {
        self.subsurface_tint = tint;
        self
    }

    /// Sets the subsurface wrap-scattering tint from an sRGB `0xRRGGBB` hex color.
    #[must_use]
    pub fn with_subsurface_tint_hex(mut self, hex_srgb: u32) -> Self {
        self.subsurface_tint = srgb_to_linear(hex_rgb(hex_srgb));
        self
    }

    /// Sets the subsurface wrap-scattering strength (`0.0..=2.0`).
    #[inline]
    #[must_use]
    pub const fn with_subsurface_strength(mut self, strength: f32) -> Self {
        self.subsurface_strength = strength;
        self
    }

    /// Sets the perceptual roughness of undisturbed surface (`0.04..=1.0`).
    #[inline]
    #[must_use]
    pub const fn with_roughness(mut self, roughness: f32) -> Self {
        self.roughness = roughness;
        self
    }

    /// Sets the perceptual roughness inside compressed tracks (`0.04..=1.0`).
    #[inline]
    #[must_use]
    pub const fn with_track_roughness(mut self, track_roughness: f32) -> Self {
        self.track_roughness = track_roughness;
        self
    }

    /// Sets the track-cavity ambient-occlusion darkening strength (`0.0..=2.0`).
    #[inline]
    #[must_use]
    pub const fn with_cavity_ao_strength(mut self, strength: f32) -> Self {
        self.cavity_ao_strength = strength;
        self
    }

    /// Returns a copy with all numeric fields clamped to finite, valid physical ranges.
    #[must_use]
    pub fn sanitized(self) -> Self {
        let finite_or = |v: f32, fallback: f32| if v.is_finite() { v } else { fallback };
        let sanitize_rgb = |rgb: [f32; 3], fallback: [f32; 3]| {
            [
                finite_or(rgb[0], fallback[0]).clamp(0.0, 4.0),
                finite_or(rgb[1], fallback[1]).clamp(0.0, 4.0),
                finite_or(rgb[2], fallback[2]).clamp(0.0, 4.0),
            ]
        };
        let max_depth = finite_or(self.max_depth, 0.32).clamp(0.01, 2.0);
        let berm_height_ratio = finite_or(self.berm_height_ratio, 0.44).clamp(0.0, 1.5);
        Self {
            enabled: self.enabled,
            preset: self.preset,
            center: [
                finite_or(self.center[0], 0.0),
                finite_or(self.center[1], 0.0),
            ],
            base_height: finite_or(self.base_height, 0.0),
            world_size: [
                finite_or(self.world_size[0], 16.0).clamp(0.5, 4096.0),
                finite_or(self.world_size[1], 16.0).clamp(0.5, 4096.0),
            ],
            resolution: self
                .resolution
                .clamp(MIN_DEFORMABLE_RESOLUTION, MAX_DEFORMABLE_RESOLUTION),
            mesh_subdivisions: self.mesh_subdivisions.clamp(
                MIN_DEFORMABLE_MESH_SUBDIVISIONS,
                MAX_DEFORMABLE_MESH_SUBDIVISIONS,
            ),
            max_depth,
            berm_height_ratio,
            berm_width_ratio: finite_or(self.berm_width_ratio, 0.56).clamp(0.15, 2.0),
            recovery_rate: finite_or(self.recovery_rate, 0.035).clamp(0.0, 10.0),
            glint_intensity: finite_or(self.glint_intensity, 1.45).clamp(0.0, 8.0),
            glint_density: finite_or(self.glint_density, 88.0).clamp(8.0, 400.0),
            albedo: sanitize_rgb(self.albedo, [0.88, 0.92, 0.97]),
            cavity_tint: sanitize_rgb(self.cavity_tint, [0.35, 0.55, 0.80]),
            subsurface_tint: sanitize_rgb(self.subsurface_tint, [0.15, 0.42, 0.88]),
            subsurface_strength: finite_or(self.subsurface_strength, 0.78).clamp(0.0, 2.0),
            roughness: finite_or(self.roughness, 0.46).clamp(0.04, 1.0),
            track_roughness: finite_or(self.track_roughness, 0.30).clamp(0.04, 1.0),
            cavity_ao_strength: finite_or(self.cavity_ao_strength, 0.88).clamp(0.0, 2.0),
        }
    }

    /// Maximum upward berm displacement cap in meters (`max_depth * berm_height_ratio.max(0.1) * 1.6`).
    #[inline]
    #[must_use]
    pub fn max_berm_height(&self) -> f32 {
        (self.max_depth * self.berm_height_ratio.max(0.1) * 1.6).max(0.02)
    }

    /// Symmetric vertical encoding half-span in meters covering both `-max_depth` and
    /// `+max_berm_height` for 16-bit displacement packing.
    #[inline]
    #[must_use]
    pub fn displacement_half_span(&self) -> f32 {
        self.max_depth.max(self.max_berm_height()).max(0.05)
    }

    /// Conservative world-space [`Aabb`] enclosing the displaced surface patch.
    #[must_use]
    pub fn world_aabb(&self) -> Aabb {
        let cfg = self.sanitized();
        let hx = cfg.world_size[0] * 0.5;
        let hz = cfg.world_size[1] * 0.5;
        let span = cfg.displacement_half_span();
        Aabb::new(
            Vec3::new(
                cfg.center[0] - hx,
                cfg.base_height - cfg.max_depth,
                cfg.center[1] - hz,
            ),
            Vec3::new(
                cfg.center[0] + hx,
                cfg.base_height + span,
                cfg.center[1] + hz,
            ),
        )
    }
}

/// One contact imprint stamped into a [`super::DeformableSurfaceField`] (footstep, rolling boulder,
/// vehicle wheel, or sled ski runner).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DeformImprint {
    /// World-space contact center `[x, y, z]`.
    pub position: Vec3,
    /// Footprint contact radius in meters.
    pub radius: f32,
    /// Target track depression depth in meters.
    pub depth: f32,
    /// Horizontal travel velocity / motion vector in world space (orients capsule tracks and
    /// biases snowplow berms toward the flanks and leading bow wave).
    pub velocity: Vec3,
    /// Explicit capsule half-length extension in meters along [`Self::velocity`] (`0.0` for a
    /// circular stamp or subtle automatic velocity stretch).
    pub elongation: f32,
    /// Per-imprint multiplier on compacted rim berm height (default `1.0`).
    pub berm_scale: f32,
}

impl DeformImprint {
    /// Creates a circular contact imprint at `position` with `radius` and depression `depth`.
    #[inline]
    #[must_use]
    pub const fn new(position: Vec3, radius: f32, depth: f32) -> Self {
        Self {
            position,
            radius,
            depth,
            velocity: Vec3::ZERO,
            elongation: 0.0,
            berm_scale: 1.0,
        }
    }

    /// Creates a continuous swept capsule imprint spanning from `start` to `end` in world space,
    /// eliminating discrete stepping gaps for fast-moving spheres, wheels, and sled runners.
    #[must_use]
    pub fn capsule(start: Vec3, end: Vec3, radius: f32, depth: f32) -> Self {
        let delta = end - start;
        let half_len = 0.5 * Vec2::new(delta.x, delta.z).length();
        Self {
            position: (start + end) * 0.5,
            radius,
            depth,
            velocity: delta,
            elongation: half_len,
            berm_scale: 1.0,
        }
    }

    /// Sets the world-space motion velocity (orienting the imprint and biasing plowed berms to the
    /// flanks and bow wave).
    #[inline]
    #[must_use]
    pub const fn with_velocity(mut self, velocity: Vec3) -> Self {
        self.velocity = velocity;
        self
    }

    /// Sets the explicit capsule half-length extension in meters along [`Self::velocity`].
    #[inline]
    #[must_use]
    pub const fn with_elongation(mut self, elongation: f32) -> Self {
        self.elongation = elongation;
        self
    }

    /// Sets a per-imprint multiplier on compacted edge berm displacement (default `1.0`).
    #[inline]
    #[must_use]
    pub const fn with_berm_scale(mut self, berm_scale: f32) -> Self {
        self.berm_scale = berm_scale;
        self
    }

    /// World-space XZ capsule segment endpoints `(a, b)` and optional unit travel direction.
    #[must_use]
    pub fn segment_xz(&self) -> (Vec2, Vec2, Option<Vec2>) {
        let center = Vec2::new(self.position.x, self.position.z);
        let vel_xz = if self.velocity.is_finite() {
            Vec2::new(self.velocity.x, self.velocity.z)
        } else {
            Vec2::ZERO
        };
        let speed = vel_xz.length();
        if speed <= 1e-5 {
            return (center, center, None);
        }
        let dir = vel_xz / speed;
        let explicit = if self.elongation.is_finite() {
            self.elongation.max(0.0)
        } else {
            0.0
        };
        let half_len = if explicit > 0.0 {
            explicit
        } else {
            0.22 * self.radius.max(0.0) * (speed / (speed + 1.0))
        };
        (center - dir * half_len, center + dir * half_len, Some(dir))
    }
}
