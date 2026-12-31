//! CPU reference trilinear SDF sampling, Inigo Quilez radical-axis soft-shadow sphere tracing
//! (DFSS), and hemisphere normal cone-marching (DFAO) on [`super::GlobalSdfVolume`].

use glam::Vec3;

use super::GlobalSdfVolume;

impl GlobalSdfVolume {
    /// Trilinearly samples the baked signed distance field at `world_pos` (in metres), matching
    /// GPU hardware `ClampToEdge` trilinear filtering inside `[bounds_min, bounds_max]` and
    /// extending continuously by Euclidean AABB exterior distance outside the volume box.
    #[must_use]
    pub fn sample_distance(&self, world_pos: Vec3) -> f32 {
        if !world_pos.is_finite() {
            return 0.0;
        }
        let extent = (self.bounds_max - self.bounds_min).max(Vec3::splat(1.0e-4));
        let clamped_pos = world_pos.clamp(self.bounds_min, self.bounds_max);
        let outside_dist = (world_pos - clamped_pos).length();

        let uvw = ((clamped_pos - self.bounds_min) / extent).clamp(Vec3::ZERO, Vec3::ONE);
        let [nx, ny, nz] = self.resolution;
        let max_g = Vec3::new((nx - 1) as f32, (ny - 1) as f32, (nz - 1) as f32);
        let g = (uvw * Vec3::new(nx as f32, ny as f32, nz as f32) - Vec3::splat(0.5))
            .clamp(Vec3::ZERO, max_g);

        let g0 = g.floor();
        let f = g - g0;
        let x0 = g0.x as u32;
        let y0 = g0.y as u32;
        let z0 = g0.z as u32;
        let x1 = (x0 + 1).min(nx - 1);
        let y1 = (y0 + 1).min(ny - 1);
        let z1 = (z0 + 1).min(nz - 1);

        let c000 = self.voxel([x0, y0, z0]);
        let c100 = self.voxel([x1, y0, z0]);
        let c010 = self.voxel([x0, y1, z0]);
        let c110 = self.voxel([x1, y1, z0]);
        let c001 = self.voxel([x0, y0, z1]);
        let c101 = self.voxel([x1, y0, z1]);
        let c011 = self.voxel([x0, y1, z1]);
        let c111 = self.voxel([x1, y1, z1]);

        let c00 = c000 + (c100 - c000) * f.x;
        let c10 = c010 + (c110 - c010) * f.x;
        let c01 = c001 + (c101 - c001) * f.x;
        let c11 = c011 + (c111 - c011) * f.x;
        let c0 = c00 + (c10 - c00) * f.y;
        let c1 = c01 + (c11 - c01) * f.y;
        let edge_d = c0 + (c1 - c0) * f.z;

        if outside_dist > 0.0 {
            edge_d.max(0.0) + outside_dist
        } else {
            edge_d
        }
    }

    /// Central-difference unit outward gradient of the trilinearly sampled SDF at `world_pos`.
    #[must_use]
    pub fn sample_gradient(&self, world_pos: Vec3) -> Vec3 {
        let h = self.voxel_size() * 0.5;
        let dx = self.sample_distance(world_pos + Vec3::X * h.x)
            - self.sample_distance(world_pos - Vec3::X * h.x);
        let dy = self.sample_distance(world_pos + Vec3::Y * h.y)
            - self.sample_distance(world_pos - Vec3::Y * h.y);
        let dz = self.sample_distance(world_pos + Vec3::Z * h.z)
            - self.sample_distance(world_pos - Vec3::Z * h.z);
        Vec3::new(dx, dy, dz).normalize_or(Vec3::Y)
    }

    /// Sphere-traces a soft directional shadow factor in `0.0..=1.0` (`0.0` = full umbra,
    /// `1.0` = fully sunlit) from `origin` toward `light_dir` using [`Self::config`].
    #[must_use]
    pub fn trace_soft_shadow(&self, origin: Vec3, light_dir: Vec3) -> f32 {
        let cfg = self.config.sanitized();
        self.trace_soft_shadow_with(
            origin,
            light_dir,
            cfg.penumbra_softness,
            cfg.max_trace_steps,
        )
    }

    /// Sphere-traces a soft directional shadow factor in `0.0..=1.0` from `origin` toward
    /// `light_dir` with explicit `penumbra_softness` (angular radius in radians) and `max_steps`,
    /// using Inigo Quilez's radical-axis two-sphere triangulation estimator for contact-hardening
    /// to wide-penumbra transitions.
    #[must_use]
    pub fn trace_soft_shadow_with(
        &self,
        origin: Vec3,
        light_dir: Vec3,
        penumbra_softness: f32,
        max_steps: u32,
    ) -> f32 {
        let dir = light_dir.normalize_or_zero();
        if dir == Vec3::ZERO || !origin.is_finite() {
            return 1.0;
        }
        let steps = max_steps.clamp(super::MIN_SDF_TRACE_STEPS, super::MAX_SDF_TRACE_STEPS);
        let theta = if penumbra_softness.is_finite() {
            penumbra_softness.clamp(0.005, 0.85)
        } else {
            0.10
        };
        let k = 1.0 / theta.tan().max(0.005);

        let vs = self.voxel_size();
        let min_voxel = vs.x.min(vs.y.min(vs.z)).max(1.0e-4);
        let max_voxel = vs.x.max(vs.y.max(vs.z)).max(1.0e-4);
        let max_dist = (self.bounds_max - self.bounds_min).length();
        let min_step = min_voxel * 0.35;

        let mut t = max_voxel * 0.65;
        let mut prev_h = 1.0e10_f32;
        let mut prev_dt = 0.0_f32;
        let mut res = 1.0_f32;

        for step_i in 0..steps {
            if t >= max_dist {
                break;
            }
            let sample_p = origin + dir * t;
            // Once the ray has stepped outside the volume AABB and is heading further away, no
            // baked occluder remains ahead.
            if step_i > 0 && is_exiting_bounds(sample_p, dir, self.bounds_min, self.bounds_max) {
                break;
            }

            let h = self.sample_distance(sample_p);
            if h <= 1.0e-4 {
                return 0.0;
            }

            let mut est = (k * h / t).clamp(0.0, 1.0);
            if step_i > 0 && prev_dt > 1.0e-5 && (h - prev_h).abs() < prev_dt {
                let y =
                    ((prev_dt * prev_dt + h * h - prev_h * prev_h) / (2.0 * prev_dt)).clamp(0.0, h);
                if y > 0.0 && y < prev_dt {
                    let d = (h * h - y * y).max(0.0).sqrt();
                    let t_eff = (t - y).max(1.0e-4);
                    est = est.min((k * d / t_eff).clamp(0.0, 1.0));
                }
            }
            res = res.min(est);
            if res <= 1.0e-3 {
                return 0.0;
            }

            let dt = h.max(min_step);
            prev_h = h;
            prev_dt = dt;
            t += dt;
        }

        let s = res.clamp(0.0, 1.0);
        s * s * (3.0 - 2.0 * s)
    }

    /// Evaluates large-scale Distance Field Ambient Occlusion (DFAO) visibility in `0.0..=1.0`
    /// (`1.0` = unoccluded open sky, `< 1.0` = darkened beneath overhangs, arches, or alcoves)
    /// at `world_pos` with outward surface `normal` using [`Self::config`].
    #[must_use]
    pub fn sample_dfao(&self, world_pos: Vec3, normal: Vec3) -> f32 {
        let cfg = self.config.sanitized();
        self.sample_dfao_with(
            world_pos,
            normal,
            cfg.dfao_radius,
            cfg.dfao_strength,
            cfg.dfao_steps,
        )
    }

    /// Evaluates large-scale Distance Field Ambient Occlusion (DFAO) visibility in `0.0..=1.0`
    /// via quadratic hemisphere normal cone-marching over `steps` taps out to `radius` metres.
    #[must_use]
    pub fn sample_dfao_with(
        &self,
        world_pos: Vec3,
        normal: Vec3,
        radius: f32,
        strength: f32,
        steps: u32,
    ) -> f32 {
        let n = normal.normalize_or_zero();
        if n == Vec3::ZERO || !world_pos.is_finite() || strength <= 0.0 || radius <= 0.0 {
            return 1.0;
        }
        let step_count = steps.clamp(2, 12);
        let reach = radius.clamp(0.1, 64.0);
        let vs = self.voxel_size();
        let max_voxel = vs.x.max(vs.y.max(vs.z)).max(1.0e-4);
        let min_t = (max_voxel * 0.85).min(reach * 0.35);
        let voxel_bias = max_voxel * 0.30;

        let mut occ_sum = 0.0_f32;
        let mut weight_sum = 0.0_f32;
        for i in 0..step_count {
            let f = (i + 1) as f32 / step_count as f32;
            let t = min_t + (reach - min_t) * (f * f);
            let d = self.sample_distance(world_pos + n * t);
            // On an open infinite plane with normal `n`, `d == t`. Any overhang, arch soffit, or
            // nearby colonnade pier reduces `d < t`, producing positive hemisphere cone occlusion.
            let expected_clear = (t * 0.94 - voxel_bias).max(0.0);
            let occ = ((expected_clear - d) / t.max(1.0e-3)).clamp(0.0, 1.0);
            let weight = 1.0 / (1.0 + 1.6 * f);
            occ_sum += occ * weight;
            weight_sum += weight;
        }

        let mean_occ = if weight_sum > 1.0e-6 {
            occ_sum / weight_sum
        } else {
            0.0
        };
        (1.0 - strength.clamp(0.0, 2.0) * mean_occ).clamp(0.0, 1.0)
    }
}

#[inline]
fn is_exiting_bounds(p: Vec3, dir: Vec3, min: Vec3, max: Vec3) -> bool {
    (p.x < min.x && dir.x <= 0.0)
        || (p.x > max.x && dir.x >= 0.0)
        || (p.y < min.y && dir.y <= 0.0)
        || (p.y > max.y && dir.y >= 0.0)
        || (p.z < min.z && dir.z <= 0.0)
        || (p.z > max.z && dir.z >= 0.0)
}
