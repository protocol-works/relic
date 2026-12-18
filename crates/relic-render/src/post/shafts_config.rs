//! Configuration ([`LightShaftConfig`]) and per-frame light/shadow/gobo source descriptors
//! ([`LightShaftLights`], [`LightShaftSources`]) for [`super::shafts`].

use bytemuck::Zeroable;

use crate::irradiance_volume::SpotGoboBinding;
use crate::mesh::{GpuLight, GpuSpotGobo, MAX_SPOT_GOBOS, SceneLighting};
use crate::shadow::{GpuShadowSlot, MAX_SHADOW_MAPS};

/// Maximum march steps per view ray of the light-shaft pass.
pub const MAX_LIGHT_SHAFT_STEPS: u32 = 64;

/// Maximum number of lights that form light shafts in one frame.
pub const MAX_LIGHT_SHAFT_LIGHTS: usize = 4;

/// Packs an optional world-space AABB `(min, max)` into `(bounds_min, bounds_max)` GPU uniform
/// vectors (`bounds_min[3] = 1.0` when active, `0.0` when disabled or non-finite).
#[cfg(any(feature = "postfx-extended", feature = "compute"))]
#[inline]
pub(super) fn pack_volumetric_bounds(bounds: Option<([f32; 3], [f32; 3])>) -> ([f32; 4], [f32; 4]) {
    match bounds {
        Some((bmin, bmax))
            if bmin.iter().all(|v| v.is_finite()) && bmax.iter().all(|v| v.is_finite()) =>
        {
            (
                [bmin[0], bmin[1], bmin[2], 1.0],
                [bmax[0], bmax[1], bmax[2], 0.0],
            )
        }
        _ => ([0.0; 4], [0.0; 4]),
    }
}

/// Fallback `1 × 1` texture and `ClampToEdge` linear/nearest samplers bound when a volumetric
/// stage has no active spotlight gobo texture this frame.
#[cfg(any(feature = "postfx-extended", feature = "compute"))]
#[derive(Debug)]
pub(super) struct VolumetricGoboFallback {
    _dummy_tex: wgpu::Texture,
    dummy_view: wgpu::TextureView,
    linear_sampler: wgpu::Sampler,
    nearest_sampler: wgpu::Sampler,
}

#[cfg(any(feature = "postfx-extended", feature = "compute"))]
impl VolumetricGoboFallback {
    pub(super) fn new(device: &wgpu::Device, prefix: &str) -> Self {
        let dummy_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(&format!("{prefix}-dummy-gobo")),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let dummy_view = dummy_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let make_sampler = |suffix: &str, filter: wgpu::FilterMode| {
            device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some(&format!("{prefix}-gobo-{suffix}")),
                address_mode_u: wgpu::AddressMode::ClampToEdge,
                address_mode_v: wgpu::AddressMode::ClampToEdge,
                address_mode_w: wgpu::AddressMode::ClampToEdge,
                mag_filter: filter,
                min_filter: filter,
                mipmap_filter: wgpu::MipmapFilterMode::Nearest,
                ..Default::default()
            })
        };
        Self {
            _dummy_tex: dummy_tex,
            dummy_view,
            linear_sampler: make_sampler("linear-sampler", wgpu::FilterMode::Linear),
            nearest_sampler: make_sampler("nearest-sampler", wgpu::FilterMode::Nearest),
        }
    }

    #[inline]
    pub(super) fn resolve<'a>(
        &'a self,
        gobo: Option<&'a SpotGoboBinding>,
    ) -> (&'a wgpu::TextureView, &'a wgpu::Sampler) {
        match gobo {
            Some(g) => (
                &g.view,
                if g.nearest {
                    &self.nearest_sampler
                } else {
                    &self.linear_sampler
                },
            ),
            None => (&self.dummy_view, &self.linear_sampler),
        }
    }
}

/// Volumetric light-shaft settings for [`super::EffectComposer`].
///
/// Shafts come from lights that have a shadow map this frame — directional lights (single map or
/// cascades) and, with [`Self::spot_lights`], spot lights — as well as spot lights projecting a
/// colored stained-glass / cookie gobo ([`relic_core::SpotLight::with_gobo`]). Point lights add
/// nothing. [`crate::Renderer`] supplies the lights, shadow maps, and gobo atlas automatically;
/// standalone composers call [`super::EffectComposer::set_light_shaft_sources`].
///
/// The haze is uniform (or clipped to an optional world-space room AABB via [`Self::with_bounds`])
/// and separate from [`relic_core::Fog`]: it adds scattered light on top of the shaded scene and
/// does not fade surfaces toward a fog color.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LightShaftConfig {
    /// Whether the light-shaft march executes each frame.
    pub enabled: bool,
    /// Brightness multiplier of the scattered light (default `0.3`).
    pub intensity: f32,
    /// Haze density: fraction of light scattered per world unit (default `0.02`).
    pub density: f32,
    /// Longest distance marched along a view ray in world units (default `40.0`).
    pub max_distance: f32,
    /// March step count, clamped to `1..=`[`MAX_LIGHT_SHAFT_STEPS`] (default `24`).
    pub steps: u32,
    /// Forward-scattering bias in `-0.95..=0.95`: positive values brighten shafts seen looking
    /// toward the light, `0.0` scatters evenly (default `0.35`).
    pub anisotropy: f32,
    /// Whether shadow-casting or gobo-projecting spot lights form shafts as well (default `true`).
    pub spot_lights: bool,
    /// When `true`, masks out shafts on unoccluded sky / far-plane pixels (`depth >= 0.99999`) so
    /// shafts attenuate against open sky without requiring blocker geometry (default `false`).
    pub sky_mask: bool,
    /// When `true`, advances the per-pixel IGN phase every frame and blends the half-resolution
    /// shafts with a reprojected, neighborhood-clamped previous-frame history buffer
    /// (default `false`).
    ///
    /// Temporal accumulation turns low-step raymarch grain into smooth volumetric beams across
    /// frames, letting callers halve [`Self::steps`] (e.g. `24` instead of `48`) for roughly `2×`
    /// the march speed with equivalent visual smoothness.
    pub temporal: bool,
    /// Optional world-space axis-aligned bounding box `(min, max)` clamping the raymarch interval
    /// `[t_start, t_end]` strictly inside a room or portal volume (default `None`).
    pub bounds: Option<([f32; 3], [f32; 3])>,
}

impl Default for LightShaftConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl LightShaftConfig {
    /// Enabled light shafts with the default haze.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            enabled: true,
            intensity: 0.3,
            density: 0.02,
            max_distance: 40.0,
            steps: 24,
            anisotropy: 0.35,
            spot_lights: true,
            sky_mask: false,
            temporal: false,
            bounds: None,
        }
    }

    /// Default settings with the pass disabled.
    #[inline]
    #[must_use]
    pub const fn disabled() -> Self {
        Self::new().with_enabled(false)
    }

    /// Enables or disables light shafts.
    #[inline]
    #[must_use]
    pub const fn with_enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }

    /// Sets the brightness multiplier of the scattered light.
    #[inline]
    #[must_use]
    pub const fn with_intensity(mut self, intensity: f32) -> Self {
        self.intensity = intensity;
        self
    }

    /// Sets the haze density per world unit.
    #[inline]
    #[must_use]
    pub const fn with_density(mut self, density: f32) -> Self {
        self.density = density;
        self
    }

    /// Sets the longest marched distance in world units.
    #[inline]
    #[must_use]
    pub const fn with_max_distance(mut self, max_distance: f32) -> Self {
        self.max_distance = max_distance;
        self
    }

    /// Sets the march step count.
    #[inline]
    #[must_use]
    pub const fn with_steps(mut self, steps: u32) -> Self {
        self.steps = steps;
        self
    }

    /// Sets the forward-scattering bias (clamped to `-0.95..=0.95` on upload).
    #[inline]
    #[must_use]
    pub const fn with_anisotropy(mut self, anisotropy: f32) -> Self {
        self.anisotropy = anisotropy;
        self
    }

    /// Includes or excludes spot lights.
    #[inline]
    #[must_use]
    pub const fn with_spot_lights(mut self, spot_lights: bool) -> Self {
        self.spot_lights = spot_lights;
        self
    }

    /// Enables or disables sky-depth masking (`depth >= 0.99999`) so unoccluded sky pixels do not
    /// accumulate light shafts without needing invisible blocker geometry.
    #[inline]
    #[must_use]
    pub const fn with_sky_mask(mut self, sky_mask: bool) -> Self {
        self.sky_mask = sky_mask;
        self
    }

    /// Enables or disables per-frame IGN jitter and reprojected half-resolution temporal
    /// accumulation (`3×3` neighborhood clamping + camera-cut reset).
    ///
    /// Pair with half the usual [`Self::steps`] (for example `24` instead of `48`) to cut shaft
    /// raymarch cost roughly in half while keeping smooth beams.
    #[inline]
    #[must_use]
    pub const fn with_temporal(mut self, temporal: bool) -> Self {
        self.temporal = temporal;
        self
    }

    /// Clips the volumetric raymarch strictly inside the world-space axis-aligned box
    /// `[min, max]`, preventing beams from leaking outside room walls/portals and skipping
    /// empty-space steps outside the volume.
    #[inline]
    #[must_use]
    pub const fn with_bounds(mut self, min: [f32; 3], max: [f32; 3]) -> Self {
        self.bounds = Some((min, max));
        self
    }

    /// Clears any world-space AABB clip set by [`Self::with_bounds`].
    #[inline]
    #[must_use]
    pub const fn without_bounds(mut self) -> Self {
        self.bounds = None;
        self
    }

    /// Whether the pass would add any light.
    pub(super) fn active(&self) -> bool {
        self.enabled && self.intensity > 0.0 && self.density > 0.0 && self.max_distance > 0.0
    }
}

/// The shadow-casting (or gobo-projecting) lights of one frame, their shadow-atlas slots, and
/// any projected spotlight gobo slots.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LightShaftLights {
    pub(super) lights: [GpuLight; MAX_LIGHT_SHAFT_LIGHTS],
    pub(super) gobo_slots: [i32; MAX_LIGHT_SHAFT_LIGHTS],
    pub(super) count: usize,
    pub(super) slots: [GpuShadowSlot; MAX_SHADOW_MAPS],
    pub(super) gobos: [GpuSpotGobo; MAX_SPOT_GOBOS],
}

impl Default for LightShaftLights {
    fn default() -> Self {
        Self {
            lights: [GpuLight::zeroed(); MAX_LIGHT_SHAFT_LIGHTS],
            gobo_slots: [-1; MAX_LIGHT_SHAFT_LIGHTS],
            count: 0,
            slots: [GpuShadowSlot::zeroed(); MAX_SHADOW_MAPS],
            gobos: [GpuSpotGobo::zeroed(); MAX_SPOT_GOBOS],
        }
    }
}

impl LightShaftLights {
    /// Collects the first [`MAX_LIGHT_SHAFT_LIGHTS`] directional and spot lights of `lighting`
    /// that own a shadow slot (or project a spotlight gobo), together with every shadow and gobo
    /// slot.
    pub fn from_lighting(lighting: &SceneLighting) -> Self {
        let mut out = Self {
            slots: lighting.shadows,
            gobos: lighting.gobos,
            ..Self::default()
        };
        let slot_count = lighting.shadow_count as usize;
        let casters = lighting.lights.iter().enumerate().filter(|&(idx, l)| {
            let kind = l.pos_kind[3];
            let is_dir = kind < 0.5;
            let is_spot = (kind - 2.0).abs() < 0.25;
            let slot = l.spot_shadow[2];
            let shadowed = slot > -0.25 && (slot as usize) < slot_count;
            let has_gobo = is_spot
                && lighting
                    .light_gobo_slots
                    .get(idx)
                    .is_some_and(|&g| (0..MAX_SPOT_GOBOS as i32).contains(&g));
            (is_dir || is_spot) && l.color_intensity[3] > 0.0 && (shadowed || has_gobo)
        });
        for (idx, light) in casters.take(MAX_LIGHT_SHAFT_LIGHTS) {
            let raw_gobo = if (light.pos_kind[3] - 2.0).abs() < 0.25 {
                lighting.light_gobo_slots.get(idx).copied().unwrap_or(-1)
            } else {
                -1
            };
            out.lights[out.count] = *light;
            out.gobo_slots[out.count] = if (0..MAX_SPOT_GOBOS as i32).contains(&raw_gobo) {
                raw_gobo
            } else {
                -1
            };
            out.count += 1;
        }
        out
    }

    /// Whether any extracted spotlight carries a projected gobo slot.
    #[inline]
    pub(crate) fn has_gobo(&self) -> bool {
        self.gobo_slots[..self.count].iter().any(|&g| g >= 0)
    }

    /// Lights (and their gobo slot indices) that form shafts, leaving out spot lights unless
    /// `spot_lights` is set.
    #[cfg(feature = "postfx-extended")]
    pub(super) fn selected(&self, spot_lights: bool) -> impl Iterator<Item = (&GpuLight, i32)> {
        self.lights[..self.count]
            .iter()
            .zip(self.gobo_slots[..self.count].iter().copied())
            .filter(move |(l, _)| spot_lights || l.pos_kind[3] < 0.5)
    }

    /// Whether any light would form shafts.
    #[cfg(feature = "postfx-extended")]
    pub(super) fn any(&self, spot_lights: bool) -> bool {
        self.selected(spot_lights).next().is_some()
    }
}

/// Everything the light-shaft pass reads besides the scene depth: the shadow atlas, its
/// comparison sampler, the lights casting into it, and an optional projected spotlight gobo
/// texture or multi-gobo atlas.
#[derive(Clone, Debug)]
#[cfg_attr(
    not(feature = "postfx-extended"),
    expect(
        dead_code,
        reason = "fields are read by the postfx-extended light-shaft stage"
    )
)]
pub struct LightShaftSources {
    pub(super) atlas: wgpu::TextureView,
    pub(super) sampler: wgpu::Sampler,
    pub(super) lights: LightShaftLights,
    pub(super) gobo: Option<SpotGoboBinding>,
}

impl LightShaftSources {
    /// Pairs `lights` with the depth `atlas` their shadow slots address and a comparison
    /// `sampler` (`LessEqual`), such as [`crate::ShadowAtlas::view`] and
    /// [`crate::ShadowAtlas::sampler`].
    pub fn new(atlas: wgpu::TextureView, sampler: wgpu::Sampler, lights: LightShaftLights) -> Self {
        Self {
            atlas,
            sampler,
            lights,
            gobo: None,
        }
    }

    /// Attaches a projected spotlight gobo texture or multi-gobo atlas (`nearest = true` selects
    /// nearest-neighbor `ClampToEdge` sampling instead of bilinear).
    #[inline]
    #[must_use]
    pub fn with_gobo(mut self, view: wgpu::TextureView, nearest: bool) -> Self {
        self.gobo = Some(SpotGoboBinding { view, nearest });
        self
    }

    #[inline]
    pub(crate) fn with_spot_gobo(mut self, gobo: Option<SpotGoboBinding>) -> Self {
        self.gobo = gobo;
        self
    }

    #[cfg(feature = "postfx-extended")]
    pub(super) fn lights(&self) -> &LightShaftLights {
        &self.lights
    }
}
