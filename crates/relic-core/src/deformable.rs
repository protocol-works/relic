//! Deterministic deformable snow, wet-sand, and soft-mud heightfield accumulator
//! ([`DeformableSurfaceField`], [`DeformableSurfaceConfig`], [`DeformImprint`],
//! [`DeformableSurfacePreset`]).
//!
//! Accumulates dual-channel surface deformation (`depth` depression + compacted edge `berm`
//! displacement) on a fixed world-space grid with zero steady-state heap allocations, frame-rate
//! independent exponential snowfall/wind recovery, bilinear height/normal/AO queries, and fast
//! central-difference normal + track-cavity ambient-occlusion [`Texture2D`] packing.

mod config;

use glam::{Vec2, Vec3};

use crate::texture::{Texture2D, TextureFilter, TextureWrap};

pub use config::{
    DEFAULT_DEFORMABLE_MESH_SUBDIVISIONS, DEFAULT_DEFORMABLE_RESOLUTION, DeformImprint,
    DeformableSurfaceConfig, DeformableSurfacePreset, MAX_DEFORMABLE_MESH_SUBDIVISIONS,
    MAX_DEFORMABLE_RESOLUTION, MIN_DEFORMABLE_MESH_SUBDIVISIONS, MIN_DEFORMABLE_RESOLUTION,
};

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn border_taper(index: u32, res: u32) -> f32 {
    let dist_from_edge = index.min(res.saturating_sub(1).saturating_sub(index));
    match dist_from_edge {
        0 => 0.0,
        1 => 0.35,
        2 => 0.78,
        _ => 1.0,
    }
}

#[inline]
fn closest_point_on_segment_2d(p: Vec2, a: Vec2, b: Vec2) -> (Vec2, f32) {
    let ab = b - a;
    let len_sq = ab.length_squared();
    if len_sq <= 1e-10 {
        return (a, 0.5);
    }
    let t = ((p - a).dot(ab) / len_sq).clamp(0.0, 1.0);
    (a + ab * t, t)
}

/// Deterministic, zero-steady-state-allocation dual-channel deformable surface heightfield.
///
/// Tracks downward compression (`depth`) and upward compacted rim displacement (`berm`) separately
/// so tracks depress cleanly while raising realistic snow/sand/mud shoulders along their flanks,
/// and decays exponentially back toward a flat blanket when [`DeformableSurfaceConfig::recovery_rate`]
/// is positive.
#[derive(Clone, Debug)]
pub struct DeformableSurfaceField {
    config: DeformableSurfaceConfig,
    depth: Vec<f32>,
    berm: Vec<f32>,
    packed_rgba: Vec<u8>,
    revision: u64,
    has_deformation: bool,
}

impl Default for DeformableSurfaceField {
    fn default() -> Self {
        Self::new(DeformableSurfaceConfig::default())
    }
}

impl DeformableSurfaceField {
    /// Creates an undisturbed [`DeformableSurfaceField`] pre-allocating all heightfield and
    /// packing buffers once.
    #[must_use]
    pub fn new(config: DeformableSurfaceConfig) -> Self {
        let cfg = config.sanitized();
        let count = (cfg.resolution as usize) * (cfg.resolution as usize);
        Self {
            config: cfg,
            depth: vec![0.0; count],
            berm: vec![0.0; count],
            packed_rgba: vec![0; count * 4],
            revision: 1,
            has_deformation: false,
        }
    }

    /// Active sanitized surface configuration.
    #[inline]
    #[must_use]
    pub const fn config(&self) -> &DeformableSurfaceConfig {
        &self.config
    }

    /// Updates the surface configuration in place, preserving existing tracks (resampling
    /// bilinearly only if [`DeformableSurfaceConfig::resolution`] changed) and clamping existing
    /// values to the new `max_depth` / `max_berm_height`.
    pub fn set_config(&mut self, config: DeformableSurfaceConfig) {
        let next = config.sanitized();
        if self.config == next {
            return;
        }
        let old_res = self.config.resolution;
        let new_res = next.resolution;
        if old_res != new_res {
            let count = (new_res as usize) * (new_res as usize);
            let mut new_depth = vec![0.0_f32; count];
            let mut new_berm = vec![0.0_f32; count];
            if self.has_deformation {
                let denom = (new_res.saturating_sub(1)).max(1) as f32;
                for iz in 0..new_res {
                    let v = iz as f32 / denom;
                    for ix in 0..new_res {
                        let u = ix as f32 / denom;
                        let dst = (iz as usize) * (new_res as usize) + (ix as usize);
                        new_depth[dst] = sample_channel_uv(&self.depth, old_res, u, v);
                        new_berm[dst] = sample_channel_uv(&self.berm, old_res, u, v);
                    }
                }
            }
            self.depth = new_depth;
            self.berm = new_berm;
            self.packed_rgba.resize(count * 4, 0);
        }

        let max_d = next.max_depth;
        let max_b = next.max_berm_height();
        if self.has_deformation {
            for (d, b) in self.depth.iter_mut().zip(self.berm.iter_mut()) {
                *d = d.clamp(0.0, max_d);
                *b = b.clamp(0.0, max_b);
            }
        }
        self.config = next;
        self.bump_revision();
    }

    /// Square heightfield texel resolution per axis.
    #[inline]
    #[must_use]
    pub const fn resolution(&self) -> u32 {
        self.config.resolution
    }

    /// Monotonically increasing revision counter bumped whenever tracks or configuration change.
    #[inline]
    #[must_use]
    pub const fn revision(&self) -> u64 {
        self.revision
    }

    /// Returns `true` when at least one texel currently carries non-zero depression or berm height.
    #[inline]
    #[must_use]
    pub const fn has_deformation(&self) -> bool {
        self.has_deformation
    }

    /// Raw downward depression channel (`res * res` row-major floats in `0.0..=max_depth`).
    #[inline]
    #[must_use]
    pub fn depth_channel(&self) -> &[f32] {
        &self.depth
    }

    /// Raw upward compacted berm channel (`res * res` row-major floats in `>= 0.0`).
    #[inline]
    #[must_use]
    pub fn berm_channel(&self) -> &[f32] {
        &self.berm
    }

    /// Heap memory owned by this heightfield's buffers in bytes.
    #[inline]
    #[must_use]
    pub fn heap_bytes(&self) -> usize {
        self.depth.capacity() * size_of::<f32>()
            + self.berm.capacity() * size_of::<f32>()
            + self.packed_rgba.capacity()
    }

    #[inline]
    fn bump_revision(&mut self) {
        self.revision = self.revision.wrapping_add(1).max(1);
    }

    /// Resets all tracks and berms back to an undisturbed flat surface with zero allocations.
    pub fn clear(&mut self) {
        if !self.has_deformation {
            return;
        }
        self.depth.fill(0.0);
        self.berm.fill(0.0);
        self.has_deformation = false;
        self.bump_revision();
    }

    /// Stamps a single [`DeformImprint`] using a volume-conserving U-trough + compacted rim berm
    /// profile that depresses the contact track while raising shoulders along the edges.
    ///
    /// Performs zero heap allocations and touches only the bounded texel sub-rectangle enclosing
    /// the imprint and its outer berm ring. Returns `true` if any texel changed.
    pub fn stamp_imprint(&mut self, imprint: DeformImprint) -> bool {
        if !imprint.position.is_finite()
            || !imprint.radius.is_finite()
            || !imprint.depth.is_finite()
            || imprint.radius <= 1e-4
            || imprint.depth <= 1e-5
        {
            return false;
        }

        let res = self.config.resolution;
        let res_usize = res as usize;
        let size_x = self.config.world_size[0];
        let size_z = self.config.world_size[1];
        let min_world_x = self.config.center[0] - size_x * 0.5;
        let min_world_z = self.config.center[1] - size_z * 0.5;

        let radius = imprint.radius.max(1e-3);
        let target_depth = imprint.depth.clamp(0.0, self.config.max_depth);
        let berm_scale = if imprint.berm_scale.is_finite() {
            imprint.berm_scale.clamp(0.0, 3.0)
        } else {
            1.0
        };
        let berm_w = self.config.berm_width_ratio;
        let berm_h_ratio = self.config.berm_height_ratio * berm_scale;
        let outer_radius = radius * (1.0 + berm_w * 1.95);

        let (seg_a, seg_b, travel_dir) = imprint.segment_xz();
        let seg_len = (seg_b - seg_a).length();
        let aabb_min_x = seg_a.x.min(seg_b.x) - outer_radius;
        let aabb_max_x = seg_a.x.max(seg_b.x) + outer_radius;
        let aabb_min_z = seg_a.y.min(seg_b.y) - outer_radius;
        let aabb_max_z = seg_a.y.max(seg_b.y) + outer_radius;

        if aabb_max_x < min_world_x
            || aabb_min_x > min_world_x + size_x
            || aabb_max_z < min_world_z
            || aabb_min_z > min_world_z + size_z
        {
            return false;
        }

        let denom = (res - 1) as f32;
        let to_tex_x = |wx: f32| ((wx - min_world_x) / size_x) * denom;
        let to_tex_z = |wz: f32| ((wz - min_world_z) / size_z) * denom;

        let step_x = size_x / denom;
        let step_z = size_z / denom;
        let texel_step = step_x.max(step_z);
        let inv_radius = 1.0 / radius;
        // Enforce a Nyquist-safe minimum physical berm half-width (>= 1.85 texels) so narrow ski
        // runners and boot prints always produce smooth, alias-free raised shoulders.
        let min_berm_sigma_u = (1.85 * texel_step) * inv_radius;
        let sigma_u = (0.24 * berm_w).max(min_berm_sigma_u).max(0.06);
        let u_peak = 1.0 + 1.15 * sigma_u;
        let inv_sigma = 1.0 / sigma_u;
        let outer_radius = radius * (u_peak + 2.75 * sigma_u);
        let aabb_min_x = seg_a.x.min(seg_b.x) - outer_radius;
        let aabb_max_x = seg_a.x.max(seg_b.x) + outer_radius;
        let aabb_min_z = seg_a.y.min(seg_b.y) - outer_radius;
        let aabb_max_z = seg_a.y.max(seg_b.y) + outer_radius;
        let ix_min = (to_tex_x(aabb_min_x).floor() as i32).clamp(0, res as i32 - 1) as u32;
        let ix_max = (to_tex_x(aabb_max_x).ceil() as i32).clamp(0, res as i32 - 1) as u32;
        let iz_min = (to_tex_z(aabb_min_z).floor() as i32).clamp(0, res as i32 - 1) as u32;
        let iz_max = (to_tex_z(aabb_max_z).ceil() as i32).clamp(0, res as i32 - 1) as u32;
        let max_depth = self.config.max_depth;
        let max_berm = self.config.max_berm_height();
        let swept_ratio = (seg_len * inv_radius).clamp(0.0, 1.0);

        let mut modified = false;

        for iz in iz_min..=iz_max {
            let wz = min_world_z + (iz as f32) * step_z;
            let taper_z = border_taper(iz, res);
            if taper_z <= 0.0 {
                continue;
            }
            let row_offset = (iz as usize) * res_usize;
            for ix in ix_min..=ix_max {
                let taper = taper_z * border_taper(ix, res);
                if taper <= 0.0 {
                    continue;
                }
                let wx = min_world_x + (ix as f32) * step_x;
                let p = Vec2::new(wx, wz);
                let (closest, _t_seg) = closest_point_on_segment_2d(p, seg_a, seg_b);
                let offset = p - closest;
                let dist = offset.length();
                if dist >= outer_radius {
                    continue;
                }

                let u = dist * inv_radius;
                let idx = row_offset + (ix as usize);
                let prev_d = self.depth[idx];
                let prev_b = self.berm[idx];
                let mut next_d = prev_d;
                let mut next_b = prev_b;

                // 1. Center U-trough depression (flat-bottomed with crisp steep sidewalls and C^1
                // smooth shoulder at u = 1.0) + crushing any pre-existing berm under contact.
                if u < 1.0 {
                    let u2 = u * u;
                    let s = 1.0 - u2 * u2;
                    let w_dep = s * s;
                    let stamped_d = (target_depth * w_dep * taper).min(max_depth);
                    if stamped_d > next_d {
                        next_d = stamped_d;
                    }
                    let crush = (w_dep * 1.45).clamp(0.0, 1.0);
                    next_b *= 1.0 - crush;
                }

                // 2. Compacted outer rim berm (tight Gaussian shoulder peaking at `u_peak > 1.0`).
                if berm_h_ratio > 0.0 && u > 0.82 {
                    let xi = (u - u_peak) * inv_sigma;
                    if xi.abs() < 2.65 {
                        let rim_onset = smoothstep(0.82, 1.03, u);
                        let rim_tail = 1.0 - smoothstep(1.85, 2.65, xi.abs());
                        let mut rim_bell = (-0.5 * xi * xi).exp() * rim_onset * rim_tail * 0.76;

                        if let Some(dir) = travel_dir
                            && dist > 1e-5
                        {
                            let out_dir = offset / dist;
                            let fwd_cos = out_dir.dot(dir);
                            let lateral = 1.0 - fwd_cos * fwd_cos;
                            let bow = fwd_cos.max(0.0);
                            let wake = 0.18 * (-fwd_cos).max(0.0);
                            let plowed = (1.08 * lateral + 0.86 * bow + wake).clamp(0.0, 1.15);
                            rim_bell *= 1.0 + swept_ratio * (plowed - 1.0);
                        }

                        let rut_guard = 1.0 - (next_d / max_depth.max(1e-4)).clamp(0.0, 0.85);
                        let target_b = (target_depth * berm_h_ratio * rim_bell * rut_guard * taper)
                            .min(max_berm);
                        if target_b > next_b {
                            next_b = target_b;
                        } else if target_b > 1e-4 {
                            next_b = (next_b + target_b * 0.18 * (1.0 - next_b / max_berm))
                                .min(max_berm);
                        }
                    }
                }

                if (next_d - prev_d).abs() > 1e-7 || (next_b - prev_b).abs() > 1e-7 {
                    self.depth[idx] = next_d;
                    self.berm[idx] = next_b;
                    modified = true;
                }
            }
        }

        if modified {
            self.has_deformation = true;
            self.bump_revision();
        }
        modified
    }

    /// Stamps a slice of [`DeformImprint`]s in order, returning how many modified the field.
    pub fn stamp_imprints(&mut self, imprints: &[DeformImprint]) -> usize {
        let mut count = 0;
        for &imp in imprints {
            if self.stamp_imprint(imp) {
                count += 1;
            }
        }
        count
    }

    /// Advances exponential snowfall / wind-fill recovery by `dt` seconds.
    ///
    /// Frame-rate independent (`exp(-recovery_rate * dt)`) and `O(1)` when the surface is
    /// undisturbed or `recovery_rate == 0.0`. Non-finite or non-positive `dt` values are ignored.
    pub fn step(&mut self, dt: f32) {
        if !self.has_deformation || !dt.is_finite() || dt <= 0.0 {
            return;
        }
        let rate = self.config.recovery_rate;
        if rate <= 0.0 {
            return;
        }
        let decay = (-rate * dt).exp();
        if decay >= 1.0 - 1e-7 {
            return;
        }
        let mut any_live = false;
        for (d, b) in self.depth.iter_mut().zip(self.berm.iter_mut()) {
            let nd = *d * decay;
            let nb = *b * decay;
            *d = if nd > 1e-6 {
                any_live = true;
                nd
            } else {
                0.0
            };
            *b = if nb > 1e-6 {
                any_live = true;
                nb
            } else {
                0.0
            };
        }
        self.has_deformation = any_live;
        self.bump_revision();
    }

    /// Net vertical displacement (`berm - depth`) in meters at integer texel `(ix, iz)`.
    #[inline]
    #[must_use]
    pub fn net_displacement_at_texel(&self, ix: u32, iz: u32) -> f32 {
        let res = self.config.resolution;
        let x = ix.min(res - 1) as usize;
        let z = iz.min(res - 1) as usize;
        let idx = z * (res as usize) + x;
        self.berm[idx] - self.depth[idx]
    }

    /// Maps world-space `(world_x, world_z)` to normalized `[0.0, 1.0]` UV coordinates on this
    /// patch (clamped to the patch edges).
    #[inline]
    #[must_use]
    pub fn world_to_uv(&self, world_x: f32, world_z: f32) -> (f32, f32) {
        let u =
            ((world_x - self.config.center[0]) / self.config.world_size[0] + 0.5).clamp(0.0, 1.0);
        let v =
            ((world_z - self.config.center[1]) / self.config.world_size[1] + 0.5).clamp(0.0, 1.0);
        (u, v)
    }

    /// Bilinearly samples net vertical displacement (`berm - depth`, in meters) at `(world_x, world_z)`.
    #[must_use]
    pub fn sample_displacement(&self, world_x: f32, world_z: f32) -> f32 {
        if !self.has_deformation {
            return 0.0;
        }
        let (u, v) = self.world_to_uv(world_x, world_z);
        let res = self.config.resolution;
        sample_channel_uv(&self.berm, res, u, v) - sample_channel_uv(&self.depth, res, u, v)
    }

    /// Bilinearly samples deformed world-space Y elevation (`base_height + displacement`) at
    /// `(world_x, world_z)`.
    #[inline]
    #[must_use]
    pub fn sample_height(&self, world_x: f32, world_z: f32) -> f32 {
        self.config.base_height + self.sample_displacement(world_x, world_z)
    }

    /// Evaluates the displaced world-space unit surface normal (`+Y` up) at `(world_x, world_z)`
    /// using central differences across one heightfield texel step.
    #[must_use]
    pub fn sample_normal(&self, world_x: f32, world_z: f32) -> Vec3 {
        if !self.has_deformation {
            return Vec3::Y;
        }
        let denom = (self.config.resolution - 1).max(1) as f32;
        let eps_x = (self.config.world_size[0] / denom).max(1e-3);
        let eps_z = (self.config.world_size[1] / denom).max(1e-3);
        let dh_dx = (self.sample_displacement(world_x + eps_x, world_z)
            - self.sample_displacement(world_x - eps_x, world_z))
            / (2.0 * eps_x);
        let dh_dz = (self.sample_displacement(world_x, world_z + eps_z)
            - self.sample_displacement(world_x, world_z - eps_z))
            / (2.0 * eps_z);
        Vec3::new(-dh_dx, 1.0, -dh_dz).normalize_or(Vec3::Y)
    }

    /// Bilinearly samples track-cavity ambient occlusion (`0.16..=1.0`) at `(world_x, world_z)`.
    #[must_use]
    pub fn sample_cavity_ao(&self, world_x: f32, world_z: f32) -> f32 {
        if !self.has_deformation {
            return 1.0;
        }
        let (u, v) = self.world_to_uv(world_x, world_z);
        let res = self.config.resolution;
        let g_x = u * (res - 1) as f32;
        let g_z = v * (res - 1) as f32;
        let x0 = (g_x.floor() as u32).min(res - 1);
        let z0 = (g_z.floor() as u32).min(res - 1);
        let x1 = (x0 + 1).min(res - 1);
        let z1 = (z0 + 1).min(res - 1);
        let fx = g_x - g_x.floor();
        let fz = g_z - g_z.floor();
        let a00 = self.texel_cavity_ao(x0, z0);
        let a10 = self.texel_cavity_ao(x1, z0);
        let a01 = self.texel_cavity_ao(x0, z1);
        let a11 = self.texel_cavity_ao(x1, z1);
        let top = a00 + (a10 - a00) * fx;
        let bot = a01 + (a11 - a01) * fx;
        top + (bot - top) * fz
    }

    /// Integrates `(depressed_volume_m3, raised_berm_volume_m3)` across the entire patch.
    #[must_use]
    pub fn displaced_volume_stats(&self) -> (f32, f32) {
        if !self.has_deformation {
            return (0.0, 0.0);
        }
        let denom = (self.config.resolution - 1).max(1) as f32;
        let cell_area = (self.config.world_size[0] / denom) * (self.config.world_size[1] / denom);
        let mut depressed = 0.0_f32;
        let mut raised = 0.0_f32;
        for (&d, &b) in self.depth.iter().zip(self.berm.iter()) {
            let net = b - d;
            if net < 0.0 {
                depressed += -net * cell_area;
            } else if net > 0.0 {
                raised += net * cell_area;
            }
        }
        (depressed, raised)
    }

    /// Computes discrete Laplacian + depth cavity ambient occlusion at texel `(ix, iz)`.
    #[inline]
    #[must_use]
    pub fn texel_cavity_ao(&self, ix: u32, iz: u32) -> f32 {
        let res = self.config.resolution;
        let res_u = res as usize;
        let x = ix.min(res - 1) as usize;
        let z = iz.min(res - 1) as usize;
        let xm = x.saturating_sub(1);
        let xp = (x + 1).min(res_u - 1);
        let zm = z.saturating_sub(1);
        let zp = (z + 1).min(res_u - 1);

        let idx = z * res_u + x;
        let h_c = self.berm[idx] - self.depth[idx];
        let h_l = self.berm[z * res_u + xm] - self.depth[z * res_u + xm];
        let h_r = self.berm[z * res_u + xp] - self.depth[z * res_u + xp];
        let h_d = self.berm[zm * res_u + x] - self.depth[zm * res_u + x];
        let h_u = self.berm[zp * res_u + x] - self.depth[zp * res_u + x];

        let avg_n = 0.25 * (h_l + h_r + h_d + h_u);
        let inv_max_d = 1.0 / self.config.max_depth.max(1e-3);
        let concavity = ((avg_n - h_c) * inv_max_d * 3.4).max(0.0);
        let depth_frac = (self.depth[idx] * inv_max_d).clamp(0.0, 1.0);
        let occ = self.config.cavity_ao_strength * (0.58 * depth_frac + 0.62 * concavity);
        (1.0 - occ).clamp(0.16, 1.0)
    }

    /// Packs central-difference surface normals, track-cavity ambient occlusion, and normalized
    /// signed displacement into [`Self`]'s reusable `RGBA8` buffer (`R = nx * 0.5 + 0.5`,
    /// `G = nz * 0.5 + 0.5`, `B = cavity_ao`, `A = signed_displacement * 0.5 + 0.5`) with zero
    /// steady-state heap allocations.
    pub fn pack_normal_ao_rgba(&mut self) -> &[u8] {
        let res = self.config.resolution;
        let res_u = res as usize;
        let count = res_u * res_u;
        if self.packed_rgba.len() != count * 4 {
            self.packed_rgba.resize(count * 4, 0);
        }
        if !self.has_deformation {
            for px in self.packed_rgba.as_chunks_mut::<4>().0 {
                *px = [128, 128, 255, 128];
            }
            return &self.packed_rgba;
        }

        let denom = (res - 1).max(1) as f32;
        let step_x = (self.config.world_size[0] / denom).max(1e-4);
        let step_z = (self.config.world_size[1] / denom).max(1e-4);
        let inv_span = 1.0 / self.config.displacement_half_span();
        let inv_max_d = 1.0 / self.config.max_depth.max(1e-3);
        let ao_str = self.config.cavity_ao_strength;

        for z in 0..res_u {
            let zm = z.saturating_sub(1);
            let zp = (z + 1).min(res_u - 1);
            let dz = ((zp - zm).max(1) as f32) * step_z;
            for x in 0..res_u {
                let xm = x.saturating_sub(1);
                let xp = (x + 1).min(res_u - 1);
                let dx = ((xp - xm).max(1) as f32) * step_x;

                let idx = z * res_u + x;
                let h_c = self.berm[idx] - self.depth[idx];
                let h_l = self.berm[z * res_u + xm] - self.depth[z * res_u + xm];
                let h_r = self.berm[z * res_u + xp] - self.depth[z * res_u + xp];
                let h_d = self.berm[zm * res_u + x] - self.depth[zm * res_u + x];
                let h_u = self.berm[zp * res_u + x] - self.depth[zp * res_u + x];

                let dh_dx = (h_r - h_l) / dx;
                let dh_dz = (h_u - h_d) / dz;
                let n = Vec3::new(-dh_dx, 1.0, -dh_dz).normalize_or(Vec3::Y);

                let avg_n = 0.25 * (h_l + h_r + h_d + h_u);
                let concavity = ((avg_n - h_c) * inv_max_d * 3.4).max(0.0);
                let depth_frac = (self.depth[idx] * inv_max_d).clamp(0.0, 1.0);
                let ao = (1.0 - ao_str * (0.58 * depth_frac + 0.62 * concavity)).clamp(0.16, 1.0);
                let h_norm = (h_c * inv_span * 0.5 + 0.5).clamp(0.0, 1.0);

                let out = &mut self.packed_rgba[idx * 4..idx * 4 + 4];
                out[0] = ((n.x * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
                out[1] = ((n.z * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
                out[2] = (ao * 255.0).round() as u8;
                out[3] = (h_norm * 255.0).round() as u8;
            }
        }
        &self.packed_rgba
    }

    /// Builds a linear `RGBA8` [`Texture2D`] (`srgb = false`, [`TextureWrap::ClampToEdge`],
    /// [`TextureFilter::Linear`], `generate_mipmaps = false`) containing packed central-difference
    /// surface normals `(nx, nz)`, track-cavity ambient occlusion, and normalized signed height.
    #[must_use]
    pub fn pack_normal_ao_texture(&mut self) -> Texture2D {
        let res = self.config.resolution;
        let bytes = self.pack_normal_ao_rgba().to_vec();
        Texture2D::from_linear_rgba8(res, res, bytes)
            .with_wrap(TextureWrap::ClampToEdge)
            .with_filter(TextureFilter::Linear)
            .with_generate_mipmaps(false)
    }

    /// Builds a linear `RGBA8` [`Texture2D`] packing 16-bit big-endian signed height displacement
    /// in `(R, G)`, normalized depression depth in `B`, and normalized berm height in `A`.
    #[must_use]
    pub fn pack_height_rg16_texture(&self) -> Texture2D {
        let res = self.config.resolution;
        let count = (res as usize) * (res as usize);
        let mut bytes = Vec::with_capacity(count * 4);
        let inv_span = 1.0 / self.config.displacement_half_span();
        let inv_max_d = 1.0 / self.config.max_depth.max(1e-3);
        let inv_max_b = 1.0 / self.config.max_berm_height();
        for (&d, &b) in self.depth.iter().zip(self.berm.iter()) {
            let h_01 = ((b - d) * inv_span * 0.5 + 0.5).clamp(0.0, 1.0);
            let q16 = (h_01 * 65535.0).round() as u16;
            let [hi, lo] = q16.to_be_bytes();
            let d_u8 = ((d * inv_max_d).clamp(0.0, 1.0) * 255.0).round() as u8;
            let b_u8 = ((b * inv_max_b).clamp(0.0, 1.0) * 255.0).round() as u8;
            bytes.extend_from_slice(&[hi, lo, d_u8, b_u8]);
        }
        Texture2D::from_linear_rgba8(res, res, bytes)
            .with_wrap(TextureWrap::ClampToEdge)
            .with_filter(TextureFilter::Nearest)
            .with_generate_mipmaps(false)
    }
}

#[inline]
fn sample_channel_uv(channel: &[f32], res: u32, u: f32, v: f32) -> f32 {
    let max_idx = res.saturating_sub(1);
    let gx = u.clamp(0.0, 1.0) * (max_idx as f32);
    let gz = v.clamp(0.0, 1.0) * (max_idx as f32);
    let x0 = (gx.floor() as u32).min(max_idx) as usize;
    let z0 = (gz.floor() as u32).min(max_idx) as usize;
    let x1 = (x0 + 1).min(max_idx as usize);
    let z1 = (z0 + 1).min(max_idx as usize);
    let fx = gx - gx.floor();
    let fz = gz - gz.floor();
    let stride = res as usize;
    let c00 = channel[z0 * stride + x0];
    let c10 = channel[z0 * stride + x1];
    let c01 = channel[z1 * stride + x0];
    let c11 = channel[z1 * stride + x1];
    let top = c00 + (c10 - c00) * fx;
    let bot = c01 + (c11 - c01) * fx;
    top + (bot - top) * fz
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sixty_imprint_and_recovery_steps_replay_bit_identically() {
        let cfg = DeformableSurfaceConfig::fresh_snow()
            .with_uniform_size(14.0)
            .with_resolution(128)
            .with_recovery_rate(0.08);
        let mut field_a = DeformableSurfaceField::new(cfg);
        let mut field_b = DeformableSurfaceField::new(cfg);

        let dt = 1.0 / 60.0;
        let mut prev = Vec3::new(-4.0, 0.0, -2.5);
        for step in 0..60 {
            let t = (step + 1) as f32 * dt;
            let angle = t * 1.4;
            let curr = Vec3::new(-4.0 + t * 6.5, 0.0, (angle * 2.2).sin() * 2.6);
            let imp = DeformImprint::capsule(prev, curr, 0.55, 0.24).with_berm_scale(1.1);
            assert!(field_a.stamp_imprint(imp));
            assert!(field_b.stamp_imprint(imp));
            field_a.step(dt);
            field_b.step(dt);
            prev = curr;
        }

        assert_eq!(field_a.revision(), field_b.revision());
        for (&da, &db) in field_a
            .depth_channel()
            .iter()
            .zip(field_b.depth_channel().iter())
        {
            assert_eq!(da.to_bits(), db.to_bits(), "depth channel diverged");
        }
        for (&ba, &bb) in field_a
            .berm_channel()
            .iter()
            .zip(field_b.berm_channel().iter())
        {
            assert_eq!(ba.to_bits(), bb.to_bits(), "berm channel diverged");
        }
    }

    #[test]
    fn imprint_depresses_center_and_raises_positive_compacted_berm_rim() {
        let cfg = DeformableSurfaceConfig::fresh_snow()
            .with_uniform_size(10.0)
            .with_resolution(128)
            .with_max_depth(0.30)
            .with_berm_height_ratio(0.45)
            .with_berm_width_ratio(0.55);
        let mut field = DeformableSurfaceField::new(cfg);

        let stamped = field.stamp_imprint(DeformImprint::new(Vec3::ZERO, 0.80, 0.24));
        assert!(stamped);
        assert!(field.has_deformation());

        let center_h = field.sample_displacement(0.0, 0.0);
        assert!(
            (-0.25..-0.20).contains(&center_h),
            "expected depressed center near -0.24m, got {center_h}"
        );

        let rim_h = field.sample_displacement(0.93, 0.0);
        assert!(
            rim_h > 0.04,
            "expected raised snow berm > 0.04m at rim edge, got {rim_h}"
        );

        let (depressed_vol, raised_vol) = field.displaced_volume_stats();
        assert!(depressed_vol > 0.20, "depressed volume={depressed_vol}");
        assert!(
            raised_vol > 0.05 && raised_vol <= depressed_vol,
            "compacted snow berm volume ({raised_vol}) must be positive and conserved <= depressed trough volume ({depressed_vol})"
        );

        let res = field.resolution();
        for i in 0..res {
            assert_eq!(field.net_displacement_at_texel(i, 0), 0.0);
            assert_eq!(field.net_displacement_at_texel(i, res - 1), 0.0);
            assert_eq!(field.net_displacement_at_texel(0, i), 0.0);
            assert_eq!(field.net_displacement_at_texel(res - 1, i), 0.0);
        }
    }

    #[test]
    fn swept_capsule_carves_gap_free_groove_with_flanking_berms_and_clean_wake() {
        let cfg = DeformableSurfaceConfig::fresh_snow()
            .with_uniform_size(12.0)
            .with_resolution(128);
        let mut field = DeformableSurfaceField::new(cfg);

        let start = Vec3::new(-2.5, 0.0, 0.0);
        let end = Vec3::new(2.5, 0.0, 0.0);
        assert!(field.stamp_imprint(DeformImprint::capsule(start, end, 0.60, 0.22)));

        let mid_h = field.sample_displacement(0.0, 0.0);
        assert!(
            mid_h < -0.19,
            "capsule midpoint must be carved, got {mid_h}"
        );

        let left_berm = field.sample_displacement(0.0, 0.70);
        let right_berm = field.sample_displacement(0.0, -0.70);
        assert!(left_berm > 0.035, "left flank berm={left_berm}");
        assert!(right_berm > 0.035, "right flank berm={right_berm}");
        assert!((left_berm - right_berm).abs() < 0.01);

        let bow = field.sample_displacement(3.19, 0.0);
        let wake = field.sample_displacement(-3.19, 0.0);
        assert!(
            bow > wake * 2.5,
            "leading bow wave ({bow}) should exceed trailing wake ({wake})"
        );
    }

    #[test]
    fn exponential_recovery_decays_frame_rate_independently_and_packs_normals_ao() {
        let cfg = DeformableSurfaceConfig::wet_sand()
            .with_uniform_size(10.0)
            .with_resolution(96)
            .with_recovery_rate(0.5);
        let mut a = DeformableSurfaceField::new(cfg);
        let mut b = DeformableSurfaceField::new(cfg);

        let imp = DeformImprint::new(Vec3::new(0.5, 0.0, -0.5), 0.9, 0.20);
        a.stamp_imprint(imp);
        b.stamp_imprint(imp);

        assert!(a.sample_cavity_ao(0.5, -0.5) < 0.82);
        assert!((a.sample_cavity_ao(-4.2, 4.2) - 1.0).abs() < 1e-4);
        let slope_n = a.sample_normal(0.5 + 0.48, -0.5);
        assert!(
            slope_n.x < -0.10 && (slope_n.length() - 1.0).abs() < 1e-4,
            "inner track wall normal should tilt toward groove center: {slope_n:?}"
        );
        let tex = a.pack_normal_ao_texture();
        assert_eq!((tex.width(), tex.height()), (96, 96));
        assert!(!tex.srgb());

        let rev_before = a.revision();
        a.step(0.0);
        a.step(-1.0);
        a.step(f32::NAN);
        a.step(f32::INFINITY);
        assert_eq!(a.revision(), rev_before);

        for _ in 0..60 {
            a.step(1.0 / 30.0);
        }
        for _ in 0..120 {
            b.step(1.0 / 60.0);
        }
        let ha = a.sample_displacement(0.5, -0.5);
        let hb = b.sample_displacement(0.5, -0.5);
        assert!((ha - hb).abs() < 1e-5, "ha={ha} vs hb={hb}");
        assert!((ha / -0.20 - (-1.0_f32).exp()).abs() < 0.03, "ha={ha}");

        a.clear();
        assert!(!a.has_deformation());
        assert_eq!(a.sample_displacement(0.5, -0.5), 0.0);
    }
}
