//! Opt-in GPU instanced analytical Cubic-Bezier grass blades configuration
//! ([`GrassFieldConfig`], [`GrassInteractor`]).
//!
//! GPU- and UI-free: describes a deterministic meadow patch of tapered Cubic-Bezier grass blades
//! with layered travelling wind gusts, backlit subsurface tip translucency, distance fade, and up
//! to [`MAX_GRASS_INTERACTORS`] dynamic spherical trampling interactors. Attach to a
//! [`crate::Scene`] via [`crate::Scene::with_grass`] / [`crate::Scene::set_grass`] when the
//! `grass-blades` feature is enabled.

use crate::color::{hex_rgb, srgb_to_linear};
use crate::world::Scene;

/// Maximum number of dynamic trampling sphere interactors supported per grass field.
pub const MAX_GRASS_INTERACTORS: usize = 4;

/// Maximum number of instanced grass blades allowed per grass field.
pub const MAX_GRASS_BLADES: u32 = 250_000;

/// Minimum meadow patch side length in metres.
pub const MIN_GRASS_AREA_SIZE: f32 = 1.0;

/// Maximum meadow patch side length in metres.
pub const MAX_GRASS_AREA_SIZE: f32 = 512.0;

/// Dynamic spherical trampling interactor (player, rolling boulder, vehicle wheel) that parts and
/// bends nearby grass blades radially outward.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GrassInteractor {
    /// World-space center of the trampling sphere in metres.
    pub position: [f32; 3],
    /// World-space influence radius in metres.
    pub radius: f32,
    /// Bend strength multiplier (`0.0` = disabled, `1.0` = full radial parting).
    pub strength: f32,
}

impl Default for GrassInteractor {
    fn default() -> Self {
        Self {
            position: [0.0, 0.0, 0.0],
            radius: 0.0,
            strength: 0.0,
        }
    }
}

impl GrassInteractor {
    /// Creates a new trampling sphere interactor at `position` with `radius` and `strength`.
    #[inline]
    #[must_use]
    pub const fn new(position: [f32; 3], radius: f32, strength: f32) -> Self {
        Self {
            position,
            radius,
            strength,
        }
    }

    /// Returns a sanitized copy with finite position, non-negative radius, and clamped strength.
    #[must_use]
    pub fn sanitized(self) -> Self {
        let px = if self.position[0].is_finite() {
            self.position[0]
        } else {
            0.0
        };
        let py = if self.position[1].is_finite() {
            self.position[1]
        } else {
            0.0
        };
        let pz = if self.position[2].is_finite() {
            self.position[2]
        } else {
            0.0
        };
        let radius = if self.radius.is_finite() {
            self.radius.clamp(0.0, 64.0)
        } else {
            0.0
        };
        let strength = if self.strength.is_finite() {
            self.strength.clamp(0.0, 2.0)
        } else {
            0.0
        };
        Self {
            position: [px, py, pz],
            radius,
            strength,
        }
    }

    /// Whether this interactor has a positive radius and strength.
    #[inline]
    #[must_use]
    pub fn is_active(&self) -> bool {
        self.radius.is_finite()
            && self.radius > 1e-4
            && self.strength.is_finite()
            && self.strength > 1e-4
    }
}

/// Configuration for GPU instanced analytical Cubic-Bezier grass blades on a [`Scene`].
///
/// Requires the `grass-blades` Cargo feature (default OFF so lean default/WASM builds pay zero
/// code size when unused).
#[derive(Clone, Debug, PartialEq)]
pub struct GrassFieldConfig {
    /// Master enable switch (when `false`, no grass pass is allocated or drawn).
    pub enabled: bool,
    /// World-space center `(x, y, z)` of the meadow patch in metres (blades root at `y = center[1]`).
    pub center: [f32; 3],
    /// World-space `[width_x, depth_z]` footprint of the grass patch in metres.
    pub area_size: [f32; 2],
    /// Number of analytical Bezier grass blades scattered across `area_size`.
    pub blade_count: u32,
    /// Mean blade height in metres.
    pub blade_height: f32,
    /// Base blade width in metres (tapers quadratically to a pointed tip).
    pub blade_width: f32,
    /// Wind gust bend amplitude (`0.0` = still air, `1.0` = brisk meadow breeze, `2.0` = gale).
    pub wind_strength: f32,
    /// Wind wave travel speed multiplier.
    pub wind_speed: f32,
    /// Horizontal XZ travel direction of primary wind gusts (normalized when uploaded).
    pub wind_direction: [f32; 2],
    /// Linear RGB albedo at the shaded root of each blade.
    pub base_color: [f32; 3],
    /// Linear RGB albedo at the sunlit tip of each blade.
    pub tip_color: [f32; 3],
    /// Backlit subsurface tip translucency intensity (`0.0..=2.0`).
    pub translucency: f32,
    /// Distance from camera in metres where blades finish smoothly tapering to zero.
    pub fade_distance: f32,
    /// Deterministic GPU scatter hash seed.
    pub seed: u32,
    /// Up to [`MAX_GRASS_INTERACTORS`] dynamic trampling sphere interactors.
    pub interactors: [GrassInteractor; MAX_GRASS_INTERACTORS],
    /// Number of active entries in [`Self::interactors`] (`0..=4`).
    pub interactor_count: u32,
}

impl Default for GrassFieldConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            center: [0.0, 0.0, 0.0],
            area_size: [28.0, 28.0],
            blade_count: 50_000,
            blade_height: 0.58,
            blade_width: 0.048,
            wind_strength: 0.72,
            wind_speed: 1.35,
            wind_direction: [0.82, 0.57],
            base_color: srgb_to_linear(hex_rgb(0x1b3a14)),
            tip_color: srgb_to_linear(hex_rgb(0x8db83c)),
            translucency: 0.75,
            fade_distance: 46.0,
            seed: 1337,
            interactors: [GrassInteractor::default(); MAX_GRASS_INTERACTORS],
            interactor_count: 0,
        }
    }
}

impl GrassFieldConfig {
    /// Creates a new [`GrassFieldConfig`] with default golden-meadow parameters.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Enables or disables grass rendering.
    #[must_use]
    pub const fn with_enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }

    /// Sets the world-space center `(x, y, z)` of the meadow patch.
    #[must_use]
    pub const fn with_center(mut self, center: [f32; 3]) -> Self {
        self.center = center;
        self
    }

    /// Sets the world-space `[width_x, depth_z]` meadow extent in metres.
    #[must_use]
    pub const fn with_area_size(mut self, area_size: [f32; 2]) -> Self {
        self.area_size = area_size;
        self
    }

    /// Sets the number of scattered Bezier grass blades (clamped to `0..=MAX_GRASS_BLADES`).
    #[must_use]
    pub const fn with_blade_count(mut self, blade_count: u32) -> Self {
        self.blade_count = blade_count;
        self
    }

    /// Sets the mean blade height in metres.
    #[must_use]
    pub const fn with_blade_height(mut self, blade_height: f32) -> Self {
        self.blade_height = blade_height;
        self
    }

    /// Sets the base blade width in metres.
    #[must_use]
    pub const fn with_blade_width(mut self, blade_width: f32) -> Self {
        self.blade_width = blade_width;
        self
    }

    /// Sets the wind gust bend amplitude.
    #[must_use]
    pub const fn with_wind_strength(mut self, wind_strength: f32) -> Self {
        self.wind_strength = wind_strength;
        self
    }

    /// Sets the travelling wind wave speed multiplier.
    #[must_use]
    pub const fn with_wind_speed(mut self, wind_speed: f32) -> Self {
        self.wind_speed = wind_speed;
        self
    }

    /// Sets the horizontal XZ wind direction vector.
    #[must_use]
    pub const fn with_wind_direction(mut self, wind_direction: [f32; 2]) -> Self {
        self.wind_direction = wind_direction;
        self
    }

    /// Sets the linear RGB root color of each blade.
    #[must_use]
    pub const fn with_base_color(mut self, base_color: [f32; 3]) -> Self {
        self.base_color = base_color;
        self
    }

    /// Sets the root color from an sRGB `0xRRGGBB` hex literal.
    #[must_use]
    pub fn with_base_color_hex(mut self, hex_srgb: u32) -> Self {
        self.base_color = srgb_to_linear(hex_rgb(hex_srgb));
        self
    }

    /// Sets the linear RGB sunlit tip color of each blade.
    #[must_use]
    pub const fn with_tip_color(mut self, tip_color: [f32; 3]) -> Self {
        self.tip_color = tip_color;
        self
    }

    /// Sets the tip color from an sRGB `0xRRGGBB` hex literal.
    #[must_use]
    pub fn with_tip_color_hex(mut self, hex_srgb: u32) -> Self {
        self.tip_color = srgb_to_linear(hex_rgb(hex_srgb));
        self
    }

    /// Sets the backlit subsurface tip translucency intensity.
    #[must_use]
    pub const fn with_translucency(mut self, translucency: f32) -> Self {
        self.translucency = translucency;
        self
    }

    /// Sets the camera distance in metres where blades finish smoothly tapering out.
    #[must_use]
    pub const fn with_fade_distance(mut self, fade_distance: f32) -> Self {
        self.fade_distance = fade_distance;
        self
    }

    /// Sets the deterministic GPU scatter hash seed.
    #[must_use]
    pub const fn with_seed(mut self, seed: u32) -> Self {
        self.seed = seed;
        self
    }

    /// Appends a dynamic trampling sphere interactor (up to [`MAX_GRASS_INTERACTORS`]).
    #[must_use]
    pub fn with_interactor(mut self, interactor: GrassInteractor) -> Self {
        let idx = self.interactor_count as usize;
        if idx < MAX_GRASS_INTERACTORS {
            self.interactors[idx] = interactor;
            self.interactor_count += 1;
        }
        self
    }

    /// Replaces the active trampling interactors with up to [`MAX_GRASS_INTERACTORS`] entries.
    #[must_use]
    pub fn with_interactors(mut self, interactors: &[GrassInteractor]) -> Self {
        self.set_interactors(interactors);
        self
    }

    /// Updates the active trampling interactors in place (truncating past [`MAX_GRASS_INTERACTORS`]).
    pub fn set_interactors(&mut self, interactors: &[GrassInteractor]) {
        self.interactors = [GrassInteractor::default(); MAX_GRASS_INTERACTORS];
        let count = interactors.len().min(MAX_GRASS_INTERACTORS);
        self.interactors[..count].copy_from_slice(&interactors[..count]);
        self.interactor_count = count as u32;
    }

    /// Clears all dynamic trampling interactors.
    pub fn clear_interactors(&mut self) {
        self.interactors = [GrassInteractor::default(); MAX_GRASS_INTERACTORS];
        self.interactor_count = 0;
    }

    /// Returns `true` when this grass field is enabled and has at least one blade to render.
    #[inline]
    #[must_use]
    pub const fn active(&self) -> bool {
        self.enabled && self.blade_count > 0
    }

    /// Returns a sanitized copy with finite clamped parameters ready for GPU upload.
    #[must_use]
    pub fn sanitized(&self) -> Self {
        let clean = |v: f32, default: f32, min: f32, max: f32| -> f32 {
            if v.is_finite() {
                v.clamp(min, max)
            } else {
                default
            }
        };
        let clean_rgb = |c: [f32; 3], default: [f32; 3]| -> [f32; 3] {
            [
                clean(c[0], default[0], 0.0, 4.0),
                clean(c[1], default[1], 0.0, 4.0),
                clean(c[2], default[2], 0.0, 4.0),
            ]
        };
        let def = Self::default();
        let dx = if self.wind_direction[0].is_finite() {
            self.wind_direction[0]
        } else {
            def.wind_direction[0]
        };
        let dz = if self.wind_direction[1].is_finite() {
            self.wind_direction[1]
        } else {
            def.wind_direction[1]
        };
        let len = (dx * dx + dz * dz).sqrt();
        let wind_direction = if len > 1e-4 {
            [dx / len, dz / len]
        } else {
            [1.0, 0.0]
        };

        let mut interactors = [GrassInteractor::default(); MAX_GRASS_INTERACTORS];
        let raw_count = (self.interactor_count as usize).min(MAX_GRASS_INTERACTORS);
        let mut active_count = 0_usize;
        for interactor in self.interactors.iter().take(raw_count) {
            let s = interactor.sanitized();
            if s.is_active() {
                interactors[active_count] = s;
                active_count += 1;
            }
        }

        Self {
            enabled: self.enabled,
            center: [
                if self.center[0].is_finite() {
                    self.center[0]
                } else {
                    0.0
                },
                if self.center[1].is_finite() {
                    self.center[1]
                } else {
                    0.0
                },
                if self.center[2].is_finite() {
                    self.center[2]
                } else {
                    0.0
                },
            ],
            area_size: [
                clean(
                    self.area_size[0],
                    def.area_size[0],
                    MIN_GRASS_AREA_SIZE,
                    MAX_GRASS_AREA_SIZE,
                ),
                clean(
                    self.area_size[1],
                    def.area_size[1],
                    MIN_GRASS_AREA_SIZE,
                    MAX_GRASS_AREA_SIZE,
                ),
            ],
            blade_count: self.blade_count.min(MAX_GRASS_BLADES),
            blade_height: clean(self.blade_height, def.blade_height, 0.05, 4.0),
            blade_width: clean(self.blade_width, def.blade_width, 0.005, 0.5),
            wind_strength: clean(self.wind_strength, def.wind_strength, 0.0, 3.0),
            wind_speed: clean(self.wind_speed, def.wind_speed, 0.0, 6.0),
            wind_direction,
            base_color: clean_rgb(self.base_color, def.base_color),
            tip_color: clean_rgb(self.tip_color, def.tip_color),
            translucency: clean(self.translucency, def.translucency, 0.0, 2.0),
            fade_distance: clean(self.fade_distance, def.fade_distance, 4.0, 512.0),
            seed: self.seed,
            interactors,
            interactor_count: active_count as u32,
        }
    }
}

impl Scene {
    /// Attaches an instanced analytical Cubic-Bezier [`GrassFieldConfig`] to this scene.
    #[must_use]
    pub fn with_grass(mut self, grass: GrassFieldConfig) -> Self {
        self.grass = Some(grass);
        self
    }

    /// Sets or clears (`None`) the scene's [`GrassFieldConfig`].
    pub fn set_grass(&mut self, grass: Option<GrassFieldConfig>) {
        self.grass = grass;
    }

    /// Active [`GrassFieldConfig`], if configured.
    #[inline]
    pub fn grass(&self) -> Option<&GrassFieldConfig> {
        self.grass.as_ref()
    }

    /// Mutable access to the active [`GrassFieldConfig`], if configured.
    #[inline]
    pub fn grass_mut(&mut self) -> Option<&mut GrassFieldConfig> {
        self.grass.as_mut()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grass_config_defaults_and_builders_sanitize_safely() {
        let cfg = GrassFieldConfig::new()
            .with_area_size([40.0, 36.0])
            .with_blade_count(60_000)
            .with_blade_height(0.65)
            .with_blade_width(0.05)
            .with_wind_strength(0.9)
            .with_wind_speed(1.5)
            .with_wind_direction([3.0, 4.0])
            .with_translucency(0.8)
            .with_seed(42)
            .with_interactor(GrassInteractor::new([1.0, 0.5, -2.0], 1.8, 1.0));

        assert!(cfg.active());
        assert_eq!(cfg.interactor_count, 1);
        let s = cfg.sanitized();
        assert!((s.wind_direction[0] - 0.6).abs() < 1e-5);
        assert!((s.wind_direction[1] - 0.8).abs() < 1e-5);
        assert_eq!(s.blade_count, 60_000);
        assert_eq!(s.interactor_count, 1);

        let degenerate = GrassFieldConfig::new()
            .with_blade_count(u32::MAX)
            .with_blade_height(f32::NAN)
            .with_wind_direction([0.0, 0.0])
            .with_interactor(GrassInteractor::new([f32::NAN, 0.0, 0.0], 0.0, 1.0))
            .sanitized();
        assert_eq!(degenerate.blade_count, MAX_GRASS_BLADES);
        assert!(degenerate.blade_height.is_finite());
        assert_eq!(degenerate.wind_direction, [1.0, 0.0]);
        assert_eq!(degenerate.interactor_count, 0);
    }

    #[test]
    fn scene_grass_accessors_round_trip() {
        let mut scene = Scene::new();
        assert!(scene.grass().is_none());
        scene.set_grass(Some(GrassFieldConfig::new().with_blade_count(12_000)));
        assert_eq!(scene.grass().map(|g| g.blade_count), Some(12_000));
        if let Some(g) = scene.grass_mut() {
            g.wind_strength = 1.2;
        }
        assert!((scene.grass().map_or(0.0, |g| g.wind_strength) - 1.2).abs() < 1e-6);
        let built = Scene::new().with_grass(GrassFieldConfig::new().with_enabled(false));
        assert!(!built.grass().is_some_and(GrassFieldConfig::active));
    }
}
