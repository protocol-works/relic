//! Biome filtering rules ([`ScatterRule`]), 2D exclusion footprints ([`ExclusionZone`]), and
//! deterministic rotated FBM moisture/density noise ([`scatter_fbm_2d`]).

use std::f32::consts::{FRAC_PI_2, TAU};

use glam::{Quat, Vec2, Vec3};

use crate::color::{hex_rgb, srgb_to_linear};
use crate::math::{clamp01, hash, smoothstep};

use super::poisson::{ScatterRng, sanitize_vec2};

/// Deterministic 2D lattice value hash in `[0.0, 1.0)` backed by [`crate::math::hash`].
#[inline]
fn lattice_hash_2d(ix: i32, iz: i32, seed: u64) -> f32 {
    let sx = ((seed & 0x7ff) as i32) - 1024;
    let sz = (((seed >> 11) & 0x7ff) as i32) - 1024;
    // Wrap lattice coordinates onto a prime-folded domain so `math::hash` receives bounded inputs.
    let a = (ix.wrapping_mul(73) ^ iz.wrapping_mul(19))
        .wrapping_add(sx)
        .rem_euclid(2048)
        - 1024;
    let b = (iz.wrapping_mul(89) ^ ix.wrapping_mul(31))
        .wrapping_add(sz)
        .rem_euclid(2048)
        - 1024;
    hash(a, b)
}

/// Quintic-interpolated 2D value noise in `[0.0, 1.0]`.
#[inline]
fn value_noise_2d(x: f32, z: f32, seed: u64) -> f32 {
    let ix = x.floor() as i32;
    let iz = z.floor() as i32;
    let fx = x - ix as f32;
    let fz = z - iz as f32;
    let ux = fx * fx * fx * (fx * (fx * 6.0 - 15.0) + 10.0);
    let uz = fz * fz * fz * (fz * (fz * 6.0 - 15.0) + 10.0);
    let v00 = lattice_hash_2d(ix, iz, seed);
    let v10 = lattice_hash_2d(ix.wrapping_add(1), iz, seed);
    let v01 = lattice_hash_2d(ix, iz.wrapping_add(1), seed);
    let v11 = lattice_hash_2d(ix.wrapping_add(1), iz.wrapping_add(1), seed);
    let top = v00 + (v10 - v00) * ux;
    let bot = v01 + (v11 - v01) * ux;
    clamp01(top + (bot - top) * uz)
}

/// Evaluates rotated multi-octave 2D fractional Brownian motion (FBM) in `[0.0, 1.0]` for
/// organic biome moisture, soil fertility, and grove clustering.
#[must_use]
pub fn scatter_fbm_2d(mut x: f32, mut z: f32, octaves: u32, seed: u64) -> f32 {
    if !x.is_finite() || !z.is_finite() {
        return 0.5;
    }
    let oct = octaves.clamp(1, 8);
    let mut sum = 0.0_f32;
    let mut amp = 0.5_f32;
    let mut norm = 0.0_f32;
    for i in 0..oct {
        let octave_seed = seed.wrapping_add(u64::from(i).wrapping_mul(0x9e37_79b9));
        sum += amp * value_noise_2d(x, z, octave_seed);
        norm += amp;
        let nx = (0.8 * x - 0.6 * z) * 2.03 + 13.7;
        let nz = (0.6 * x + 0.8 * z) * 2.03 - 9.4;
        x = nx;
        z = nz;
        amp *= 0.5;
    }
    if norm > 0.0 { clamp01(sum / norm) } else { 0.5 }
}

/// 2D world-space `(x, z)` region where scattered foliage or props are suppressed (such as
/// circular camp clearings, rectangular building footprints, or winding stone trails).
#[derive(Clone, Debug, PartialEq)]
pub enum ExclusionZone {
    /// Circular XZ clearing centered at `center` with hard exclusion `radius`.
    Circle {
        /// World-space XZ center `(x, z)`.
        center: Vec2,
        /// Hard exclusion radius in metres (`>= 0.0`).
        radius: f32,
        /// Optional soft probability ramp width beyond `radius` in metres (`>= 0.0`).
        falloff: f32,
    },
    /// Oriented 2D XZ box clearing (plazas, cabins, ruins, terraces).
    Box {
        /// World-space XZ center `(x, z)`.
        center: Vec2,
        /// Half-extents `(half_x, half_z)` in metres (`>= 0.0`).
        half_extents: Vec2,
        /// Counter-clockwise rotation around `+Y` in radians.
        yaw_rad: f32,
        /// Optional soft probability ramp width beyond the box boundary in metres (`>= 0.0`).
        falloff: f32,
    },
    /// Winding polyline corridor (stone paths, roads, streams) excluding points within
    /// `half_width` of any segment.
    Path {
        /// Ordered 2D XZ centerline waypoints.
        waypoints: Vec<Vec2>,
        /// Hard exclusion half-width from the centerline in metres (`>= 0.0`).
        half_width: f32,
        /// Optional soft probability verge beyond `half_width` in metres (`>= 0.0`).
        falloff: f32,
    },
}

impl ExclusionZone {
    /// Creates a circular XZ exclusion clearing of `radius` metres around `center`.
    #[inline]
    #[must_use]
    pub fn circle(center: Vec2, radius: f32) -> Self {
        Self::Circle {
            center: sanitize_vec2(center, Vec2::ZERO),
            radius: sanitize_nonneg(radius),
            falloff: 0.0,
        }
    }

    /// Creates an axis-aligned XZ rectangular exclusion footprint centered at `center`.
    #[inline]
    #[must_use]
    pub fn box_zone(center: Vec2, half_extents: Vec2) -> Self {
        Self::Box {
            center: sanitize_vec2(center, Vec2::ZERO),
            half_extents: sanitize_vec2(half_extents, Vec2::ZERO).abs(),
            yaw_rad: 0.0,
            falloff: 0.0,
        }
    }

    /// Creates an oriented XZ rectangular exclusion footprint rotated by `yaw_rad` around `+Y`.
    #[inline]
    #[must_use]
    pub fn oriented_box(center: Vec2, half_extents: Vec2, yaw_rad: f32) -> Self {
        Self::Box {
            center: sanitize_vec2(center, Vec2::ZERO),
            half_extents: sanitize_vec2(half_extents, Vec2::ZERO).abs(),
            yaw_rad: if yaw_rad.is_finite() { yaw_rad } else { 0.0 },
            falloff: 0.0,
        }
    }

    /// Creates a winding polyline corridor exclusion zone of `half_width` metres around `waypoints`.
    #[must_use]
    pub fn path(waypoints: impl Into<Vec<Vec2>>, half_width: f32) -> Self {
        let mut pts = waypoints.into();
        pts.retain(|p| p.is_finite());
        Self::Path {
            waypoints: pts,
            half_width: sanitize_nonneg(half_width),
            falloff: 0.0,
        }
    }

    /// Sets the soft probability ramp width (`>= 0.0` metres) outside the hard exclusion boundary.
    #[inline]
    #[must_use]
    pub fn with_falloff(mut self, falloff: f32) -> Self {
        let clean = sanitize_nonneg(falloff);
        match &mut self {
            Self::Circle { falloff: f, .. }
            | Self::Box { falloff: f, .. }
            | Self::Path { falloff: f, .. } => *f = clean,
        }
        self
    }

    /// Signed 2D distance in metres from `xz` to the hard exclusion boundary (`<= 0.0` inside,
    /// `> 0.0` outside).
    #[must_use]
    pub fn signed_distance(&self, xz: Vec2) -> f32 {
        if !xz.is_finite() {
            return f32::INFINITY;
        }
        match self {
            Self::Circle { center, radius, .. } => {
                let c = sanitize_vec2(*center, Vec2::ZERO);
                (xz - c).length() - sanitize_nonneg(*radius)
            }
            Self::Box {
                center,
                half_extents,
                yaw_rad,
                ..
            } => {
                let c = sanitize_vec2(*center, Vec2::ZERO);
                let he = sanitize_vec2(*half_extents, Vec2::ZERO).abs();
                let yaw = if yaw_rad.is_finite() { *yaw_rad } else { 0.0 };
                let (s, co) = (-yaw).sin_cos();
                let d = xz - c;
                let local = Vec2::new(d.x * co - d.y * s, d.x * s + d.y * co);
                let q = local.abs() - he;
                q.max(Vec2::ZERO).length() + q.x.max(q.y).min(0.0)
            }
            Self::Path {
                waypoints,
                half_width,
                ..
            } => {
                let hw = sanitize_nonneg(*half_width);
                if waypoints.is_empty() {
                    return f32::INFINITY;
                }
                if waypoints.len() == 1 {
                    let p0 = waypoints[0];
                    return if p0.is_finite() {
                        (xz - p0).length() - hw
                    } else {
                        f32::INFINITY
                    };
                }
                let mut min_d2 = f32::INFINITY;
                for seg in waypoints.windows(2) {
                    let (a, b) = (seg[0], seg[1]);
                    if !a.is_finite() || !b.is_finite() {
                        continue;
                    }
                    min_d2 = min_d2.min(point_segment_dist_sq(xz, a, b));
                }
                if min_d2.is_finite() {
                    min_d2.sqrt() - hw
                } else {
                    f32::INFINITY
                }
            }
        }
    }

    /// Returns `true` when `xz` falls inside or on the hard exclusion boundary (`signed_distance <= 0`).
    #[inline]
    #[must_use]
    pub fn contains(&self, xz: Vec2) -> bool {
        self.signed_distance(xz) <= 0.0
    }

    /// Survival probability in `[0.0, 1.0]` at `xz`: strictly `0.0` inside the hard exclusion
    /// boundary, ramping smoothly across `falloff` to `1.0` outside.
    #[inline]
    #[must_use]
    pub fn survival_weight(&self, xz: Vec2) -> f32 {
        let sd = self.signed_distance(xz);
        if sd <= 0.0 {
            return 0.0;
        }
        let falloff = match self {
            Self::Circle { falloff, .. }
            | Self::Box { falloff, .. }
            | Self::Path { falloff, .. } => sanitize_nonneg(*falloff),
        };
        if falloff > 1e-5 {
            smoothstep(0.0, falloff, sd)
        } else {
            1.0
        }
    }
}

/// Evaluates squared Euclidean distance from 2D point `p` to line segment `a..=b`.
#[inline]
pub(crate) fn point_segment_dist_sq(p: Vec2, a: Vec2, b: Vec2) -> f32 {
    let ab = b - a;
    let len_sq = ab.length_squared();
    if len_sq <= 1e-10 {
        return p.distance_squared(a);
    }
    let t = ((p - a).dot(ab) / len_sq).clamp(0.0, 1.0);
    p.distance_squared(a + ab * t)
}

/// Environmental filtering and instance-variation parameters governing a [`super::ScatterLayer`].
#[derive(Clone, Debug, PartialEq)]
pub struct ScatterRule {
    /// Minimum allowed surface elevation `y` in metres (inclusive).
    pub min_y: f32,
    /// Maximum allowed surface elevation `y` in metres (inclusive).
    pub max_y: f32,
    /// Optional interior feathering margin (metres) near `min_y`/`max_y` (default `0.0`).
    pub elevation_falloff: f32,
    /// Minimum allowed terrain slope angle in radians (`0.0` = flat horizontal).
    pub min_slope_rad: f32,
    /// Maximum allowed terrain slope angle in radians (`FRAC_PI_2` = vertical cliff).
    pub max_slope_rad: f32,
    /// Optional interior feathering margin (radians) near `max_slope_rad` (default `0.0`).
    pub slope_falloff_rad: f32,
    /// Overall layer density probability multiplier in `0.0..=1.0` (default `1.0`).
    pub density: f32,
    /// Minimum FBM moisture/density noise value in `0.0..=1.0` required for placement (default `0.0`).
    pub moisture_threshold: f32,
    /// Spatial frequency of 2D FBM moisture noise in cycles per metre (default `0.025`).
    pub moisture_frequency: f32,
    /// Number of FBM octaves (`1..=8`, default `3`).
    pub moisture_octaves: u32,
    /// Uniform instance scale range `(min_scale, max_scale)` (default `(0.85, 1.15)`).
    pub scale_range: (f32, f32),
    /// Random compass yaw rotation range `(min_rad, max_rad)` around local `+Y` (default `(0, 2π)`).
    pub yaw_range: (f32, f32),
    /// Blend weight in `0.0..=1.0` tilting instance `+Y` from world up toward surface normal
    /// (`0.0` = vertical tree trunk, `1.0` = flush with terrain slope).
    pub normal_align: f32,
    /// **Linear** RGB base albedo tint (default `[1.0, 1.0, 1.0]`).
    pub base_tint: [f32; 3],
    /// Per-instance linear RGB brightness & warm/cool hue jitter in `0.0..=1.0` (default `0.14`).
    pub tint_variation: f32,
    /// Layer-local 2D [`ExclusionZone`] masks (clearings, paths, footprints).
    pub exclusions: Vec<ExclusionZone>,
}

impl Default for ScatterRule {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl ScatterRule {
    /// Creates an unconstrained scatter rule accepting any elevation and any upward slope (`0..=90°`).
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            min_y: f32::NEG_INFINITY,
            max_y: f32::INFINITY,
            elevation_falloff: 0.0,
            min_slope_rad: 0.0,
            max_slope_rad: FRAC_PI_2,
            slope_falloff_rad: 0.0,
            density: 1.0,
            moisture_threshold: 0.0,
            moisture_frequency: 0.025,
            moisture_octaves: 3,
            scale_range: (0.85, 1.15),
            yaw_range: (0.0, TAU),
            normal_align: 0.12,
            base_tint: [1.0, 1.0, 1.0],
            tint_variation: 0.14,
            exclusions: Vec::new(),
        }
    }

    /// Sets the allowed world-space elevation range `min_y..=max_y` in metres.
    #[inline]
    #[must_use]
    pub fn with_elevation_range(mut self, min_y: f32, max_y: f32) -> Self {
        let lo = if min_y.is_finite() || min_y == f32::NEG_INFINITY {
            min_y
        } else {
            f32::NEG_INFINITY
        };
        let hi = if max_y.is_finite() || max_y == f32::INFINITY {
            max_y
        } else {
            f32::INFINITY
        };
        self.min_y = lo.min(hi);
        self.max_y = lo.max(hi);
        self
    }

    /// Sets an interior soft-thinning margin (in metres) approaching `min_y` and `max_y`
    /// (e.g., alpine timberline thinning) while keeping `min_y..=max_y` a strict hard bound.
    #[inline]
    #[must_use]
    pub fn with_elevation_falloff(mut self, falloff_m: f32) -> Self {
        self.elevation_falloff = sanitize_nonneg(falloff_m);
        self
    }

    /// Sets the allowed slope angle range `min_slope_rad..=max_slope_rad` in radians (`0.0` = flat).
    #[inline]
    #[must_use]
    pub fn with_slope_range(mut self, min_slope_rad: f32, max_slope_rad: f32) -> Self {
        let a = sanitize_nonneg(min_slope_rad).min(std::f32::consts::PI);
        let b = sanitize_nonneg(max_slope_rad).min(std::f32::consts::PI);
        self.min_slope_rad = a.min(b);
        self.max_slope_rad = a.max(b);
        self
    }

    /// Convenience builder setting `0.0..=max_slope_rad` in radians.
    #[inline]
    #[must_use]
    pub fn with_max_slope(self, max_slope_rad: f32) -> Self {
        self.with_slope_range(0.0, max_slope_rad)
    }

    /// Sets an interior soft-thinning margin (in radians) approaching `max_slope_rad`.
    #[inline]
    #[must_use]
    pub fn with_slope_falloff(mut self, falloff_rad: f32) -> Self {
        self.slope_falloff_rad = sanitize_nonneg(falloff_rad);
        self
    }

    /// Sets the overall survival density multiplier in `0.0..=1.0`.
    #[inline]
    #[must_use]
    pub fn with_density(mut self, density: f32) -> Self {
        self.density = if density.is_finite() {
            density.clamp(0.0, 1.0)
        } else {
            1.0
        };
        self
    }

    /// Sets the FBM moisture/density noise threshold (`0.0..=1.0`) and spatial `frequency` (cycles/m).
    #[inline]
    #[must_use]
    pub fn with_moisture_noise(mut self, threshold: f32, frequency: f32) -> Self {
        self.moisture_threshold = if threshold.is_finite() {
            threshold.clamp(0.0, 1.0)
        } else {
            0.0
        };
        self.moisture_frequency = sanitize_nonneg(frequency);
        self
    }

    /// Sets the number of 2D FBM octaves (`1..=8`) evaluated for moisture/density clustering.
    #[inline]
    #[must_use]
    pub fn with_moisture_octaves(mut self, octaves: u32) -> Self {
        self.moisture_octaves = octaves.clamp(1, 8);
        self
    }

    /// Sets the uniform per-instance scale range `(min_scale, max_scale)`.
    #[inline]
    #[must_use]
    pub fn with_scale_range(mut self, min_scale: f32, max_scale: f32) -> Self {
        let a = if min_scale.is_finite() && min_scale > 1e-4 {
            min_scale
        } else {
            1.0
        };
        let b = if max_scale.is_finite() && max_scale > 1e-4 {
            max_scale
        } else {
            a
        };
        self.scale_range = (a.min(b), a.max(b));
        self
    }

    /// Sets the random yaw angle range `(min_rad, max_rad)` around local `+Y`.
    #[inline]
    #[must_use]
    pub fn with_yaw_range(mut self, min_rad: f32, max_rad: f32) -> Self {
        let a = if min_rad.is_finite() { min_rad } else { 0.0 };
        let b = if max_rad.is_finite() { max_rad } else { TAU };
        self.yaw_range = (a.min(b), a.max(b));
        self
    }

    /// Sets the surface-normal tilt alignment blend (`0.0` = vertical `+Y`, `1.0` = surface normal).
    #[inline]
    #[must_use]
    pub fn with_normal_align(mut self, align: f32) -> Self {
        self.normal_align = if align.is_finite() {
            align.clamp(0.0, 1.0)
        } else {
            0.0
        };
        self
    }

    /// Sets the **linear** RGB base albedo tint.
    #[inline]
    #[must_use]
    pub fn with_base_tint(mut self, linear_rgb: [f32; 3]) -> Self {
        self.base_tint = sanitize_rgb(linear_rgb);
        self
    }

    /// Sets the base albedo tint from an sRGB `0xRRGGBB` hex literal.
    #[inline]
    #[must_use]
    pub fn with_base_tint_hex(self, hex_srgb: u32) -> Self {
        self.with_base_tint(srgb_to_linear(hex_rgb(hex_srgb)))
    }

    /// Sets the per-instance color tint variation strength in `0.0..=1.0`.
    #[inline]
    #[must_use]
    pub fn with_tint_variation(mut self, variation: f32) -> Self {
        self.tint_variation = if variation.is_finite() {
            variation.clamp(0.0, 1.0)
        } else {
            0.0
        };
        self
    }

    /// Appends a 2D [`ExclusionZone`] (clearing, footprint, or winding path) to this rule.
    #[must_use]
    pub fn with_exclusion(mut self, zone: ExclusionZone) -> Self {
        self.exclusions.push(zone);
        self
    }

    /// Appends multiple 2D [`ExclusionZone`]s to this rule.
    #[must_use]
    pub fn with_exclusions(mut self, zones: impl IntoIterator<Item = ExclusionZone>) -> Self {
        self.exclusions.extend(zones);
        self
    }

    /// Evaluates whether a candidate at `(xz, elevation_y, surface_normal)` passes all hard bounds,
    /// exclusion zones, and probabilistic density/moisture filters, returning `(moisture, slope_rad)`
    /// on acceptance.
    pub(crate) fn evaluate_acceptance(
        &self,
        xz: Vec2,
        elevation_y: f32,
        surface_normal: Vec3,
        shared_exclusions: &[ExclusionZone],
        noise_seed: u64,
        rng: &mut ScatterRng,
    ) -> Option<(f32, f32)> {
        if !elevation_y.is_finite() || elevation_y < self.min_y || elevation_y > self.max_y {
            return None;
        }
        let density = if self.density.is_finite() {
            self.density.clamp(0.0, 1.0)
        } else {
            0.0
        };
        if density <= 0.0 {
            return None;
        }

        let n = surface_normal.try_normalize().unwrap_or(Vec3::Y);
        let slope_rad = n.y.clamp(-1.0, 1.0).acos();
        if slope_rad < self.min_slope_rad || slope_rad > self.max_slope_rad {
            return None;
        }

        let mut weight = density;
        for zone in shared_exclusions.iter().chain(self.exclusions.iter()) {
            let w = zone.survival_weight(xz);
            if w <= 0.0 {
                return None;
            }
            weight *= w;
        }

        if self.elevation_falloff > 1e-5 {
            if self.min_y.is_finite() {
                weight *= smoothstep(self.min_y, self.min_y + self.elevation_falloff, elevation_y);
            }
            if self.max_y.is_finite() {
                weight *= smoothstep(self.max_y, self.max_y - self.elevation_falloff, elevation_y);
            }
        }
        if self.slope_falloff_rad > 1e-5 && self.max_slope_rad.is_finite() {
            weight *= smoothstep(
                self.max_slope_rad,
                (self.max_slope_rad - self.slope_falloff_rad).max(self.min_slope_rad),
                slope_rad,
            );
        }

        let freq = sanitize_nonneg(self.moisture_frequency);
        let moisture = if freq > 0.0 {
            scatter_fbm_2d(
                xz.x * freq,
                xz.y * freq,
                self.moisture_octaves,
                noise_seed ^ 0x4d4f_4953_5455_5245,
            )
        } else {
            1.0
        };
        let threshold = if self.moisture_threshold.is_finite() {
            self.moisture_threshold.clamp(0.0, 1.0)
        } else {
            0.0
        };
        if moisture < threshold {
            return None;
        }
        if threshold > 0.0 && threshold < 1.0 {
            let excess = ((moisture - threshold) / (1.0 - threshold)).clamp(0.0, 1.0);
            weight *= 0.35 + 0.65 * excess;
        }

        // Always draw one random acceptance roll so RNG advancement stays deterministic.
        let roll = rng.next_f32();
        if weight < 1.0 && roll >= weight {
            return None;
        }
        Some((moisture, slope_rad))
    }

    /// Synthesizes `(scale, rotation, tint)` for an accepted instance.
    pub(crate) fn sample_variation(
        &self,
        surface_normal: Vec3,
        moisture: f32,
        rng: &mut ScatterRng,
    ) -> (f32, Quat, [f32; 3]) {
        let (s0, s1) = self.scale_range;
        let raw_scale = rng.range_f32(s0.min(s1), s0.max(s1));
        // Subtle moisture vigor boost within `[min_scale, max_scale]`.
        let scale = (raw_scale * (0.94 + 0.12 * moisture))
            .clamp(s0.min(s1).max(1e-4), s0.max(s1).max(1e-4));

        let yaw = rng.range_f32(self.yaw_range.0, self.yaw_range.1);
        let align = if self.normal_align.is_finite() {
            self.normal_align.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let n = surface_normal.try_normalize().unwrap_or(Vec3::Y);
        let up_dir = Vec3::Y.lerp(n, align).try_normalize().unwrap_or(Vec3::Y);
        let tilt = Quat::from_rotation_arc(Vec3::Y, up_dir);
        let rotation = (tilt * Quat::from_rotation_y(yaw)).normalize();

        let var = if self.tint_variation.is_finite() {
            self.tint_variation.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let lum = 1.0 + (rng.next_f32() * 2.0 - 1.0) * var;
        let warm = (rng.next_f32() * 2.0 - 1.0) * (var * 0.45);
        let base = sanitize_rgb(self.base_tint);
        let tint = [
            (base[0] * (lum + warm)).max(0.0),
            (base[1] * lum).max(0.0),
            (base[2] * (lum - warm * 0.8)).max(0.0),
        ];

        (scale, rotation, tint)
    }
}

#[inline]
fn sanitize_nonneg(v: f32) -> f32 {
    if v.is_finite() { v.max(0.0) } else { 0.0 }
}

#[inline]
fn sanitize_rgb(c: [f32; 3]) -> [f32; 3] {
    [
        if c[0].is_finite() { c[0].max(0.0) } else { 1.0 },
        if c[1].is_finite() { c[1].max(0.0) } else { 1.0 },
        if c[2].is_finite() { c[2].max(0.0) } else { 1.0 },
    ]
}
