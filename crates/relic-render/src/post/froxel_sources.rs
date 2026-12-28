//! Per-frame light, shadow-slot, and spotlight-gobo source descriptors
//! ([`FroxelFogLights`], [`FroxelFogSources`]) for [`super::froxel`].

use bytemuck::Zeroable;

use crate::irradiance_volume::SpotGoboBinding;
use crate::mesh::{GpuLight, GpuSpotGobo, MAX_SPOT_GOBOS, SceneLighting};
use crate::shadow::{GpuShadowSlot, MAX_SHADOW_MAPS};

/// Horizontal froxel grid resolution (`96` columns across the view frustum).
pub const FROXEL_GRID_X: u32 = 96;

/// Vertical froxel grid resolution (`54` rows across the view frustum).
pub const FROXEL_GRID_Y: u32 = 54;

/// Exponential depth slice count of the froxel grid (`48` slices from near to `max_distance`).
pub const FROXEL_GRID_Z: u32 = 48;

/// Maximum number of lights (directional, point, and spot) evaluated per froxel.
pub const MAX_FROXEL_LIGHTS: usize = 32;

/// Scene lights, shadow-atlas slots, spotlight gobos, and ambient irradiance consumed by froxel
/// volumetric fog for one frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FroxelFogLights {
    pub(super) lights: [GpuLight; MAX_FROXEL_LIGHTS],
    pub(super) gobo_slots: [i32; MAX_FROXEL_LIGHTS],
    pub(super) light_count: usize,
    pub(super) slots: [GpuShadowSlot; MAX_SHADOW_MAPS],
    pub(super) shadow_count: usize,
    pub(super) gobos: [GpuSpotGobo; MAX_SPOT_GOBOS],
    pub(super) ambient_color: [f32; 3],
}

impl Default for FroxelFogLights {
    fn default() -> Self {
        Self {
            lights: [GpuLight::zeroed(); MAX_FROXEL_LIGHTS],
            gobo_slots: [-1; MAX_FROXEL_LIGHTS],
            light_count: 0,
            slots: [GpuShadowSlot::zeroed(); MAX_SHADOW_MAPS],
            shadow_count: 0,
            gobos: [GpuSpotGobo::zeroed(); MAX_SPOT_GOBOS],
            ambient_color: [1.0, 1.0, 1.0],
        }
    }
}

impl FroxelFogLights {
    /// Extracts up to [`MAX_FROXEL_LIGHTS`] active directional, point, and spot lights (both
    /// shadowed and unshadowed), all shadow-atlas and spotlight-gobo slots, and combined
    /// ambient/hemisphere irradiance from `lighting`.
    pub fn from_lighting(lighting: &SceneLighting) -> Self {
        let mut ambient = [
            lighting.ambient_color[0] * lighting.ambient_intensity.max(0.0),
            lighting.ambient_color[1] * lighting.ambient_intensity.max(0.0),
            lighting.ambient_color[2] * lighting.ambient_intensity.max(0.0),
        ];
        let mut out = Self {
            slots: lighting.shadows,
            shadow_count: (lighting.shadow_count as usize).min(MAX_SHADOW_MAPS),
            gobos: lighting.gobos,
            ambient_color: ambient,
            ..Self::default()
        };
        for (idx, light) in lighting.lights.iter().enumerate() {
            let kind = light.pos_kind[3];
            let intensity = light.color_intensity[3];
            if intensity <= 0.0 {
                continue;
            }
            if (kind - 3.0).abs() < 0.25 {
                // Fold hemisphere sky/ground average into volumetric ambient irradiance.
                for (dst, (&sky, &ground)) in ambient
                    .iter_mut()
                    .zip(light.color_intensity.iter().zip(light.spot_shadow.iter()))
                {
                    *dst += 0.5 * (sky + ground) * intensity;
                }
                continue;
            }
            if kind < 2.5 && out.light_count < MAX_FROXEL_LIGHTS {
                let raw_gobo = if (kind - 2.0).abs() < 0.25 {
                    lighting.light_gobo_slots.get(idx).copied().unwrap_or(-1)
                } else {
                    -1
                };
                let mut packed = *light;
                if kind < 0.5 || (kind - 2.0).abs() < 0.25 {
                    let [dx, dy, dz, w] = packed.dir_range;
                    let len2 = dx * dx + dy * dy + dz * dz;
                    if len2 > 1e-12 {
                        let inv_len = 1.0 / len2.sqrt();
                        packed.dir_range = [dx * inv_len, dy * inv_len, dz * inv_len, w];
                    } else {
                        packed.dir_range = [0.0, 1.0, 0.0, w];
                    }
                }
                out.lights[out.light_count] = packed;
                out.gobo_slots[out.light_count] = if (0..MAX_SPOT_GOBOS as i32).contains(&raw_gobo)
                {
                    raw_gobo
                } else {
                    -1
                };
                out.light_count += 1;
            }
        }
        out.ambient_color = ambient;
        out
    }

    /// Number of directional, point, and spot lights packed into this frame's froxel light table.
    #[inline]
    #[must_use]
    pub const fn light_count(&self) -> usize {
        self.light_count
    }

    /// Number of active shadow-atlas slots referenced by this frame's lights.
    #[inline]
    #[must_use]
    pub const fn shadow_count(&self) -> usize {
        self.shadow_count
    }
}

/// Shadow atlas, comparison sampler, optional spotlight gobo atlas, and scene lights fed into
/// [`super::EffectComposer`] for one frame of froxel volumetric fog.
#[derive(Clone, Debug)]
pub struct FroxelFogSources {
    pub(super) atlas: wgpu::TextureView,
    pub(super) sampler: wgpu::Sampler,
    pub(super) lights: FroxelFogLights,
    pub(super) gobo: Option<SpotGoboBinding>,
}

impl FroxelFogSources {
    /// Pairs `lights` with the depth `atlas` their shadow slots address and a comparison
    /// `sampler` (`LessEqual`), such as [`crate::ShadowAtlas::view`] and
    /// [`crate::ShadowAtlas::sampler`].
    pub fn new(atlas: wgpu::TextureView, sampler: wgpu::Sampler, lights: FroxelFogLights) -> Self {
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

    /// The scene lights and shadow-slot metadata carried by this source bundle.
    #[inline]
    #[must_use]
    pub const fn lights(&self) -> &FroxelFogLights {
        &self.lights
    }

    /// Shadow-atlas depth texture view referenced by [`Self::lights`].
    #[inline]
    #[must_use]
    pub const fn atlas(&self) -> &wgpu::TextureView {
        &self.atlas
    }

    /// Comparison sampler paired with [`Self::atlas`].
    #[inline]
    #[must_use]
    pub const fn sampler(&self) -> &wgpu::Sampler {
        &self.sampler
    }
}
