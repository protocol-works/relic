//! Packed GPU light ([`GpuLight`]) and projected spotlight gobo ([`GpuSpotGobo`]) uniform records.

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};

use crate::shadow::MAX_SHADOW_MAPS;

/// Maximum number of simultaneous projected spotlight gobo / cookie frusta evaluated per view.
pub const MAX_SPOT_GOBOS: usize = 8;

/// `@group(0)` binding of the projected spotlight gobo texture (or multi-gobo atlas) in lit shaders.
pub(crate) const SPOT_GOBO_BINDING: u32 = 9;

/// `@group(0)` binding of the `ClampToEdge` spotlight gobo sampler in lit shaders.
pub(crate) const SPOT_GOBO_SAMPLER_BINDING: u32 = 11;

/// GPU uniform record describing one projected spot-light gobo / cookie frustum and atlas tile
/// (80 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuSpotGobo {
    /// World → spot-light clip-space perspective projection matrix.
    pub light_view_proj: [[f32; 4]; 4],
    /// `xy` = tile UV minimum in `[0..1]`, `z` = tile UV width/height (`1.0` for a directly bound
    /// single gobo texture, `< 1.0` for a multi-gobo atlas tile), `w` = `1.0` when active.
    pub atlas_rect: [f32; 4],
}

impl Default for GpuSpotGobo {
    fn default() -> Self {
        Self::zeroed()
    }
}

impl GpuSpotGobo {
    /// Packs `light_view_proj` and normalized tile UV bounds (`uv_offset`, `uv_scale`) into an
    /// active GPU gobo slot record.
    #[inline]
    pub fn new(light_view_proj: Mat4, uv_offset: [f32; 2], uv_scale: f32) -> Self {
        Self {
            light_view_proj: light_view_proj.to_cols_array_2d(),
            atlas_rect: [
                uv_offset[0],
                uv_offset[1],
                uv_scale.max(0.0),
                if uv_scale > 0.0 { 1.0 } else { 0.0 },
            ],
        }
    }
}

/// Packed GPU light record (64 bytes, 16-byte aligned).
///
/// The light type is selected by `pos_kind[3]`:
/// * `0.0`: Directional (`dir_range.xyz` points *towards* the light).
/// * `1.0`: Point (`pos_kind.xyz` = world position, `dir_range.w` = cutoff range or `0.0` for infinite).
/// * `2.0`: Spot (`pos_kind.xyz` = world position, `dir_range.xyz` points *towards* the light, i.e.
///   `-shine_direction`; `spot_shadow.xy` = `(cos_inner, cos_outer)`).
/// * `3.0`: Hemisphere (`dir_range.xyz` = sky `up`, `color_intensity.xyz` = linear sky color,
///   `spot_shadow.xyz` = linear ground color).
/// * `4.0`: Rect area (`pos_kind.xyz` = panel centre, `dir_range.xyz` and `spot_shadow.xyz` = its
///   half-width and half-height edge vectors; see [`Self::rect_area`]).
/// * `5.0`: Disc area (`pos_kind.xyz` = disc centre, `dir_range.xyz` and `spot_shadow.xyz` = two
///   orthogonal radius vectors in the disc plane, `dir_range.w` = `1.0` when two-sided; see
///   [`Self::disc_area`]).
/// * `6.0`: Tube area (`pos_kind.xyz` = tube centre, `dir_range.xyz` = half-spine vector,
///   `dir_range.w` = capsule radius, `spot_shadow.xyz` = unit axis, `spot_shadow.w` = half-length;
///   see [`Self::tube_area`]).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuLight {
    /// `xyz` = world position (Point / Spot / Rect, Disc, or Tube area); `w` = light kind
    /// (`0.0..=6.0`).
    pub pos_kind: [f32; 4],
    /// `xyz` = unit direction (*towards* light for Directional/Spot; `up` axis for Hemisphere),
    /// or the half-width edge vector of a Rect area panel;
    /// `w` = distance cutoff range (`<= 0.0` disables range cutoff).
    pub dir_range: [f32; 4],
    /// `xyz` = **linear** RGB color (or sky RGB for Hemisphere); `w` = radiance intensity.
    pub color_intensity: [f32; 4],
    /// Shadow and cone encoding by light kind:
    /// * Directional (`kind == 0.0`): `x` = CSM cascade count (`1.0..=4.0`), `z` = first shadow
    ///   slot (`-1.0` = unshadowed), `w` = world-space normal offset (default `0.015`).
    /// * Point (`kind == 1.0`): `z` = single-tile octahedral shadow slot (`-1.0` = unshadowed),
    ///   `w` = normal offset.
    /// * Spot (`kind == 2.0`): `x` = `cos_inner`, `y` = `cos_outer`, `z` = shadow slot, `w` =
    ///   normal offset.
    /// * Hemisphere (`kind == 3.0`): `xyz` = **linear** RGB ground color, `w` = `0.0`.
    /// * Rect area (`kind == 4.0`): `xyz` = half-height edge vector, with the half-width edge
    ///   vector in `dir_range.xyz` (see [`Self::rect_area`]).
    /// * Disc area (`kind == 5.0`): `xyz` = second orthogonal radius vector, paired with the first
    ///   in `dir_range.xyz` and `two_sided` in `dir_range.w` (see [`Self::disc_area`]).
    /// * Tube area (`kind == 6.0`): `xyz` = unit spine axis, `w` = spine half-length (see
    ///   [`Self::tube_area`]).
    pub spot_shadow: [f32; 4],
}

impl GpuLight {
    /// Creates a directional light where `direction_towards_light` points *towards* the light source.
    #[inline]
    pub fn directional(
        direction_towards_light: Vec3,
        linear_color: [f32; 3],
        intensity: f32,
    ) -> Self {
        let d = direction_towards_light.normalize_or(Vec3::Y);
        Self {
            pos_kind: [0.0, 0.0, 0.0, 0.0],
            dir_range: [d.x, d.y, d.z, 0.0],
            color_intensity: [
                linear_color[0],
                linear_color[1],
                linear_color[2],
                intensity.max(0.0),
            ],
            spot_shadow: [1.0, 1.0, -1.0, 0.015],
        }
    }

    /// Creates an omnidirectional point light at `position` with optional cutoff `range`
    /// (`range <= 0.0` uses unbounded inverse-square falloff).
    #[inline]
    pub fn point(position: Vec3, linear_color: [f32; 3], intensity: f32, range: f32) -> Self {
        Self {
            pos_kind: [position.x, position.y, position.z, 1.0],
            dir_range: [0.0, 1.0, 0.0, range.max(0.0)],
            color_intensity: [
                linear_color[0],
                linear_color[1],
                linear_color[2],
                intensity.max(0.0),
            ],
            spot_shadow: [1.0, 1.0, -1.0, 0.015],
        }
    }

    /// Creates a cone spot light at `position` shining along `shine_direction` (from the light
    /// towards its target), storing `-shine_direction.normalize()` in `dir_range.xyz`.
    ///
    /// `inner_half_angle` and `outer_half_angle` are cone half-angles in radians.
    #[inline]
    pub fn spot(
        position: Vec3,
        shine_direction: Vec3,
        linear_color: [f32; 3],
        intensity: f32,
        range: f32,
        inner_half_angle: f32,
        outer_half_angle: f32,
    ) -> Self {
        let towards_light = (-shine_direction).normalize_or(Vec3::Y);
        let outer = outer_half_angle.clamp(0.001, std::f32::consts::PI * 0.499);
        let inner = inner_half_angle.clamp(0.0, outer);
        Self {
            pos_kind: [position.x, position.y, position.z, 2.0],
            dir_range: [
                towards_light.x,
                towards_light.y,
                towards_light.z,
                range.max(0.0),
            ],
            color_intensity: [
                linear_color[0],
                linear_color[1],
                linear_color[2],
                intensity.max(0.0),
            ],
            spot_shadow: [inner.cos(), outer.cos(), -1.0, 0.015],
        }
    }

    /// Creates a sky-to-ground hemisphere diffuse irradiance light aligned with `up`.
    #[inline]
    pub fn hemisphere(
        up: Vec3,
        sky_linear: [f32; 3],
        ground_linear: [f32; 3],
        intensity: f32,
    ) -> Self {
        let u = up.normalize_or(Vec3::Y);
        Self {
            pos_kind: [0.0, 0.0, 0.0, 3.0],
            dir_range: [u.x, u.y, u.z, 0.0],
            color_intensity: [
                sky_linear[0],
                sky_linear[1],
                sky_linear[2],
                intensity.max(0.0),
            ],
            spot_shadow: [ground_linear[0], ground_linear[1], ground_linear[2], 0.0],
        }
    }

    /// Associates this light with shadow-atlas `slot` (`0..MAX_SHADOW_MAPS`).
    ///
    /// For directional lights this assigns a single-cascade shadow slot (`cascade_count = 1`);
    /// use [`Self::with_csm_shadow_slots`] for multi-cascade CSM or
    /// [`Self::with_point_shadow_slots`] for 6-face omnidirectional point shadows.
    /// Ignored for [`Self::hemisphere`] lights (whose `spot_shadow` holds ground RGB).
    #[inline]
    #[must_use]
    pub fn with_shadow_slot(mut self, slot: usize) -> Self {
        if self.pos_kind[3] < 2.5 && slot < MAX_SHADOW_MAPS {
            self.spot_shadow[2] = slot as f32;
            if self.pos_kind[3] < 0.5 {
                self.spot_shadow[0] = 1.0;
            }
        }
        self
    }

    /// Associates a directional light with `cascade_count` (`1..=4`) contiguous CSM shadow-atlas
    /// slots starting at `first_slot` (`first_slot + cascade_count <= MAX_SHADOW_MAPS`).
    #[inline]
    #[must_use]
    pub fn with_csm_shadow_slots(mut self, first_slot: usize, cascade_count: usize) -> Self {
        if self.pos_kind[3] < 0.5 {
            let k = cascade_count.clamp(1, 4);
            if first_slot + k <= MAX_SHADOW_MAPS {
                self.spot_shadow[0] = k as f32;
                self.spot_shadow[2] = first_slot as f32;
            }
        }
        self
    }

    /// Associates a point light with an octahedral single-tile omnidirectional shadow-atlas slot
    /// (`first_slot < MAX_SHADOW_MAPS`).
    #[inline]
    #[must_use]
    pub fn with_point_shadow_slots(mut self, first_slot: usize) -> Self {
        if (self.pos_kind[3] - 1.0).abs() < 0.25 && first_slot < MAX_SHADOW_MAPS {
            self.spot_shadow[2] = first_slot as f32;
        }
        self
    }

    /// Associates a directional light with demand-paged clipmap Virtual Shadow Maps
    /// ([`crate::VirtualShadowPass`], `--features virtual-shadows`).
    #[cfg(feature = "virtual-shadows")]
    #[inline]
    #[must_use]
    pub fn with_virtual_shadow(mut self) -> Self {
        if self.pos_kind[3] < 0.5 {
            self.spot_shadow[0] = 1.0;
            self.spot_shadow[2] = crate::virtual_shadows::VSM_SHADOW_SLOT_SENTINEL;
        }
        self
    }

    /// Sets the world-space normal offset applied before projecting shadow receiver points
    /// (default `0.015`).
    #[inline]
    #[must_use]
    pub fn with_shadow_normal_offset(mut self, normal_offset: f32) -> Self {
        if self.pos_kind[3] < 2.5 {
            self.spot_shadow[3] = normal_offset.max(0.0);
        }
        self
    }
}

/// Packs per-slot PCSS UV radii (or negative [`crate::ShadowQuality`] fast-PCF sentinels `-1.0` /
/// `-2.0`) into 4 `vec4<f32>` uniform lanes (`0.0` for non-finite values).
#[inline]
pub(crate) fn pack_shadow_pcss_radii(
    radii: &[f32; MAX_SHADOW_MAPS],
) -> [[f32; 4]; MAX_SHADOW_MAPS / 4] {
    std::array::from_fn(|g| {
        std::array::from_fn(|k| {
            let r = radii[g * 4 + k];
            if !r.is_finite() {
                0.0
            } else if r <= -0.5 {
                r
            } else {
                r.max(0.0)
            }
        })
    })
}
