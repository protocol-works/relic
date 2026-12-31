//! Deterministic 2D shallow-water wave, wake, and foam heightfield solver
//! ([`ShallowWaterConfig`], [`ShallowWaterBoundary`], [`ShallowWaterField`]).
//!
//! Integrates the damped 2D shallow-water wave equation on a uniform `XZ` heightfield using a
//! CFL-substepped symplectic semi-implicit scheme with optional semi-Lagrangian current
//! advection, reflective or absorbing boundaries, radial splash impulses, moving-hull Kelvin
//! wake doublets, and automatic rest detection (`0%` CPU/GPU churn when calm).

mod config;
mod render;
#[cfg(test)]
mod tests;

use glam::{Vec2, Vec3};

use config::sanitize_flow;
pub use config::{
    DEFAULT_SHALLOW_WATER_DAMPING, DEFAULT_SHALLOW_WATER_FOAM_DECAY, DEFAULT_SHALLOW_WATER_GRID,
    DEFAULT_SHALLOW_WATER_MAX_AMPLITUDE, DEFAULT_SHALLOW_WATER_REST_EPSILON,
    DEFAULT_SHALLOW_WATER_WAVE_SPEED, DEFAULT_SHALLOW_WATER_WORLD_SIZE, MAX_SHALLOW_WATER_GRID,
    MIN_SHALLOW_WATER_GRID, ShallowWaterBoundary, ShallowWaterConfig,
};

/// Deterministic 2D shallow-water heightfield solver with surface foam and hull-wake coupling.
///
/// Coordinates are centered at `(0.0, 0.0)` over `-world_size * 0.5 ..= +world_size * 0.5`.
/// All scratch buffers are pre-allocated at construction so [`Self::step`] performs zero heap
/// allocations, and calm basins short-circuit in `O(1)` when [`Self::is_at_rest`] is `true`.
#[derive(Clone, Debug)]
pub struct ShallowWaterField {
    config: ShallowWaterConfig,
    height: Vec<f32>,
    prev_height: Vec<f32>,
    velocity: Vec<f32>,
    foam: Vec<f32>,
    advect_h: Vec<f32>,
    advect_v: Vec<f32>,
    advect_f: Vec<f32>,
    peak_height: f32,
    at_rest: bool,
}

impl Default for ShallowWaterField {
    fn default() -> Self {
        Self::new(ShallowWaterConfig::default())
    }
}

impl ShallowWaterField {
    /// Creates a calm shallow-water heightfield with pre-allocated grid buffers.
    pub fn new(config: ShallowWaterConfig) -> Self {
        let config = config.sanitized();
        let len = (config.grid_x as usize) * (config.grid_z as usize);
        Self {
            config,
            height: vec![0.0; len],
            prev_height: vec![0.0; len],
            velocity: vec![0.0; len],
            foam: vec![0.0; len],
            advect_h: vec![0.0; len],
            advect_v: vec![0.0; len],
            advect_f: vec![0.0; len],
            peak_height: 0.0,
            at_rest: true,
        }
    }

    /// Active simulation configuration.
    #[inline]
    pub const fn config(&self) -> &ShallowWaterConfig {
        &self.config
    }

    /// Replaces the configuration, preserving current wave state if `(grid_x, grid_z)` is unchanged
    /// and resetting to a resized calm grid if the resolution changed.
    pub fn set_config(&mut self, config: ShallowWaterConfig) {
        let next = config.sanitized();
        if next.grid_x != self.config.grid_x || next.grid_z != self.config.grid_z {
            *self = Self::new(next);
        } else {
            self.config = next;
        }
    }

    /// Updates the horizontal current velocity `(vx, vz)` in meters per second.
    #[inline]
    pub fn set_flow_velocity(&mut self, flow: Vec2) {
        self.config.flow_velocity = sanitize_flow(flow);
    }

    /// Updates the shallow-water wave propagation speed in meters per second.
    #[inline]
    pub fn set_wave_speed(&mut self, wave_speed: f32) {
        if wave_speed.is_finite() {
            self.config.wave_speed = wave_speed.clamp(0.05, 50.0);
        }
    }

    /// Updates the exponential wave damping rate in `1/s`.
    #[inline]
    pub fn set_damping(&mut self, damping: f32) {
        if damping.is_finite() {
            self.config.damping = damping.clamp(0.0, 25.0);
        }
    }

    /// Grid dimensions `(grid_x, grid_z)`.
    #[inline]
    pub const fn grid_dimensions(&self) -> (u32, u32) {
        (self.config.grid_x, self.config.grid_z)
    }

    /// World-space spacing `(dx, dz)` between adjacent grid samples.
    #[inline]
    pub fn cell_size(&self) -> Vec2 {
        let nx = (self.config.grid_x.max(2) - 1) as f32;
        let nz = (self.config.grid_z.max(2) - 1) as f32;
        Vec2::new(self.config.world_size.x / nx, self.config.world_size.y / nz)
    }

    /// Row-major (`z * grid_x + x`) surface displacement samples in meters.
    #[inline]
    pub fn heights(&self) -> &[f32] {
        &self.height
    }

    /// Row-major (`z * grid_x + x`) surface displacement from the preceding integration substep.
    #[inline]
    pub fn prev_heights(&self) -> &[f32] {
        &self.prev_height
    }

    /// Row-major (`z * grid_x + x`) vertical surface velocity samples in meters per second.
    #[inline]
    pub fn velocities(&self) -> &[f32] {
        &self.velocity
    }

    /// Row-major (`z * grid_x + x`) surface foam density samples in `0.0..=1.0`.
    #[inline]
    pub fn foam(&self) -> &[f32] {
        &self.foam
    }

    /// Returns `true` when waves, velocities, and foam have settled below `rest_epsilon`.
    ///
    /// While `true`, [`Self::step`] performs zero work (`0%` CPU/GPU churn).
    #[inline]
    pub const fn is_at_rest(&self) -> bool {
        self.at_rest
    }

    /// Peak absolute surface displacement `max(|height|)` across the grid in meters (`0.0` at rest).
    #[inline]
    pub const fn peak_wave_height(&self) -> f32 {
        if self.at_rest { 0.0 } else { self.peak_height }
    }

    /// Resets all displacements, velocities, and foam to zero (`is_at_rest() == true`).
    pub fn clear(&mut self) {
        self.height.fill(0.0);
        self.prev_height.fill(0.0);
        self.velocity.fill(0.0);
        self.foam.fill(0.0);
        self.peak_height = 0.0;
        self.at_rest = true;
    }

    /// Discrete mechanical wave energy $\frac{1}{2} \sum (v^2 + c^2 |\nabla h|^2) \, \Delta x \Delta z$.
    pub fn total_energy(&self) -> f32 {
        if self.at_rest {
            return 0.0;
        }
        let nx = self.config.grid_x as usize;
        let nz = self.config.grid_z as usize;
        let cell = self.cell_size();
        let inv_dx2 = 1.0 / (cell.x * cell.x);
        let inv_dz2 = 1.0 / (cell.y * cell.y);
        let c2 = self.config.wave_speed * self.config.wave_speed;
        let area = cell.x * cell.y;

        let mut kinetic = 0.0_f32;
        for &v in &self.velocity {
            kinetic += v * v;
        }
        let mut potential = 0.0_f32;
        for iz in 0..nz {
            let row = iz * nx;
            for ix in 0..nx {
                let h = self.height[row + ix];
                if ix + 1 < nx {
                    let dhx = self.height[row + ix + 1] - h;
                    potential += dhx * dhx * inv_dx2;
                }
                if iz + 1 < nz {
                    let dhz = self.height[(iz + 1) * nx + ix] - h;
                    potential += dhz * dhz * inv_dz2;
                }
            }
        }
        0.5 * (kinetic + c2 * potential) * area
    }

    /// Converts world `(x, z)` into continuous grid coordinates `(gx, gz)`.
    #[inline]
    fn world_to_grid(&self, x: f32, z: f32) -> (f32, f32) {
        let half = self.config.world_size * 0.5;
        let nx_m1 = (self.config.grid_x.max(2) - 1) as f32;
        let nz_m1 = (self.config.grid_z.max(2) - 1) as f32;
        let u = ((x + half.x) / self.config.world_size.x).clamp(0.0, 1.0);
        let v = ((z + half.y) / self.config.world_size.y).clamp(0.0, 1.0);
        (u * nx_m1, v * nz_m1)
    }

    /// Bilinearly samples surface displacement `height` (in meters) at world `(x, z)`.
    #[inline]
    pub fn sample_height(&self, x: f32, z: f32) -> f32 {
        if self.at_rest || !x.is_finite() || !z.is_finite() {
            return 0.0;
        }
        let (gx, gz) = self.world_to_grid(x, z);
        bilinear_sample(
            &self.height,
            self.config.grid_x as usize,
            self.config.grid_z as usize,
            gx,
            gz,
        )
    }

    /// Bilinearly samples vertical surface velocity `dh/dt` (in m/s) at world `(x, z)`.
    #[inline]
    pub fn sample_vertical_velocity(&self, x: f32, z: f32) -> f32 {
        if self.at_rest || !x.is_finite() || !z.is_finite() {
            return 0.0;
        }
        let (gx, gz) = self.world_to_grid(x, z);
        bilinear_sample(
            &self.velocity,
            self.config.grid_x as usize,
            self.config.grid_z as usize,
            gx,
            gz,
        )
    }

    /// Bilinearly samples `(height, world_normal)` at world `(x, z)`.
    ///
    /// Returns `(0.0, Vec3::Y)` in `O(1)` when [`Self::is_at_rest`] is `true` or coordinates are non-finite.
    pub fn sample_height_and_normal(&self, x: f32, z: f32) -> (f32, Vec3) {
        if self.at_rest || !x.is_finite() || !z.is_finite() {
            return (0.0, Vec3::Y);
        }
        let nx = self.config.grid_x as usize;
        let nz = self.config.grid_z as usize;
        let (gx, gz) = self.world_to_grid(x, z);
        let h = bilinear_sample(&self.height, nx, nz, gx, gz);

        let cell = self.cell_size();
        let gx_l = (gx - 1.0).max(0.0);
        let gx_r = (gx + 1.0).min((nx - 1) as f32);
        let gz_d = (gz - 1.0).max(0.0);
        let gz_u = (gz + 1.0).min((nz - 1) as f32);

        let span_x = ((gx_r - gx_l) * cell.x).max(1e-5);
        let span_z = ((gz_u - gz_d) * cell.y).max(1e-5);
        let dh_dx = (bilinear_sample(&self.height, nx, nz, gx_r, gz)
            - bilinear_sample(&self.height, nx, nz, gx_l, gz))
            / span_x;
        let dh_dz = (bilinear_sample(&self.height, nx, nz, gx, gz_u)
            - bilinear_sample(&self.height, nx, nz, gx, gz_d))
            / span_z;
        let normal = Vec3::new(-dh_dx, 1.0, -dh_dz).normalize_or(Vec3::Y);
        (h, normal)
    }

    /// Bilinearly samples surface foam density (`0.0..=1.0`) at world `(x, z)`.
    #[inline]
    pub fn sample_foam(&self, x: f32, z: f32) -> f32 {
        if self.at_rest || !x.is_finite() || !z.is_finite() {
            return 0.0;
        }
        let (gx, gz) = self.world_to_grid(x, z);
        bilinear_sample(
            &self.foam,
            self.config.grid_x as usize,
            self.config.grid_z as usize,
            gx,
            gz,
        )
        .clamp(0.0, 1.0)
    }

    /// Injects a localized radial splash, droplet, or wave impulse centered at world `(x, z)`.
    ///
    /// Positive `strength` raises a smooth crest; negative `strength` carves a splash crater that
    /// rebounds into radiating circular wave rings.
    pub fn add_impulse(&mut self, x: f32, z: f32, radius: f32, strength: f32) {
        if !x.is_finite() || !z.is_finite() || !radius.is_finite() || !strength.is_finite() {
            return;
        }
        if strength.abs() <= 1e-7 {
            return;
        }
        let cell = self.cell_size();
        let min_r = cell.x.min(cell.y) * 0.85;
        let r = radius.abs().max(min_r);
        let half = self.config.world_size * 0.5;
        if x + r < -half.x || x - r > half.x || z + r < -half.y || z - r > half.y {
            return;
        }

        let nx = self.config.grid_x as usize;
        let nz = self.config.grid_z as usize;
        let (gx_min, gz_min) = self.world_to_grid(x - r, z - r);
        let (gx_max, gz_max) = self.world_to_grid(x + r, z + r);
        let ix0 = (gx_min.floor() as usize).min(nx - 1);
        let ix1 = (gx_max.ceil() as usize).min(nx - 1);
        let iz0 = (gz_min.floor() as usize).min(nz - 1);
        let iz1 = (gz_max.ceil() as usize).min(nz - 1);

        let inv_r = 1.0 / r;
        let max_amp = self.config.max_amplitude;
        let vel_scale = self.config.wave_speed * 1.35;
        let mut touched = false;

        for iz in iz0..=iz1 {
            let wz = -half.y + (iz as f32) * cell.y;
            let dz = (wz - z) * inv_r;
            let row = iz * nx;
            for ix in ix0..=ix1 {
                let wx = -half.x + (ix as f32) * cell.x;
                let dx = (wx - x) * inv_r;
                let d2 = dx * dx + dz * dz;
                if d2 >= 1.0 {
                    continue;
                }
                // Smooth C^2 compactly supported radial bell kernel.
                let falloff = (1.0 - d2) * (1.0 - d2) * (-1.8 * d2).exp();
                let dh = strength * falloff;
                let idx = row + ix;
                let new_h = (self.height[idx] + dh).clamp(-max_amp, max_amp);
                self.height[idx] = new_h;
                self.velocity[idx] =
                    (self.velocity[idx] + dh * vel_scale).clamp(-max_amp * 12.0, max_amp * 12.0);
                let splash_foam = (dh.abs() * 2.4).clamp(0.0, 1.0);
                self.foam[idx] = (self.foam[idx] + splash_foam).clamp(0.0, 1.0);
                self.peak_height = self.peak_height.max(new_h.abs());
                touched = true;
            }
        }

        if touched && self.peak_height > self.config.rest_epsilon {
            self.at_rest = false;
        }
    }

    /// Launches a directional traveling wave crest centered at `origin_xz` advancing along `dir_xz`
    /// with crest breadth `crest_length`, wavelength thickness `crest_width`, and `amplitude` (meters).
    pub fn add_directional_wave(
        &mut self,
        origin_xz: Vec2,
        dir_xz: Vec2,
        crest_length: f32,
        crest_width: f32,
        amplitude: f32,
    ) {
        if !origin_xz.is_finite()
            || !dir_xz.is_finite()
            || !crest_length.is_finite()
            || !crest_width.is_finite()
            || !amplitude.is_finite()
            || amplitude.abs() <= 1e-6
        {
            return;
        }
        let dir = dir_xz.normalize_or(Vec2::X);
        let side = Vec2::new(-dir.y, dir.x);
        let half_len = (crest_length.abs() * 0.5).max(0.25);
        let half_w = (crest_width.abs() * 0.5).max(0.2);
        let cell = self.cell_size();
        let half_world = self.config.world_size * 0.5;
        let nx = self.config.grid_x as usize;
        let nz = self.config.grid_z as usize;
        let max_amp = self.config.max_amplitude;
        let c = self.config.wave_speed;
        let mut touched = false;

        for iz in 0..nz {
            let wz = -half_world.y + (iz as f32) * cell.y;
            let row = iz * nx;
            for ix in 0..nx {
                let wx = -half_world.x + (ix as f32) * cell.x;
                let rel = Vec2::new(wx, wz) - origin_xz;
                let along = rel.dot(dir) / half_w;
                let across = rel.dot(side) / half_len;
                if along.abs() >= 1.0 || across.abs() >= 1.0 {
                    continue;
                }
                // Traveling wave packet h(s - c*t): dh/dt = -c * dh/ds!
                let env_across = (1.0 - across * across) * (1.0 - across * across);
                let env_along = (1.0 - along * along) * (1.0 - along * along);
                let h_wave = amplitude * env_along * env_across;
                // Derivative d(env_along)/d(world_s) = (-4 * along * (1 - along^2)) / half_w.
                let dh_ds =
                    amplitude * env_across * (-4.0 * along * (1.0 - along * along)) / half_w;
                let v_wave = -c * dh_ds;
                let idx = row + ix;
                let new_h = (self.height[idx] + h_wave).clamp(-max_amp, max_amp);
                self.height[idx] = new_h;
                self.velocity[idx] =
                    (self.velocity[idx] + v_wave).clamp(-max_amp * 14.0, max_amp * 14.0);
                self.foam[idx] =
                    (self.foam[idx] + (h_wave.abs() * 1.4).clamp(0.0, 0.75)).clamp(0.0, 1.0);
                self.peak_height = self.peak_height.max(new_h.abs());
                touched = true;
            }
        }
        if touched && self.peak_height > self.config.rest_epsilon {
            self.at_rest = false;
        }
    }

    /// Injects hydrodynamic bow/stern wake doublets, plunge splashes, and stern foam for a
    /// submerged hull at `pos` moving with world velocity `vel` and footprint `radius`.
    pub fn add_hull_wake(&mut self, pos: Vec3, vel: Vec3, radius: f32, dt: f32) {
        if !pos.is_finite()
            || !vel.is_finite()
            || !radius.is_finite()
            || !dt.is_finite()
            || dt <= 0.0
        {
            return;
        }
        let dt = dt.min(0.1);
        let cell = self.cell_size();
        let r = radius.abs().max(cell.x.min(cell.y) * 0.9);
        let rel_horiz = Vec2::new(vel.x, vel.z) - self.config.flow_velocity;
        let horiz_speed = rel_horiz.length();
        let vert_speed = vel.y;

        // Ignore micro-jitter on resting bodies so calm basins settle cleanly to 0% churn.
        if horiz_speed < 0.04 && vert_speed.abs() < 0.05 {
            return;
        }

        // 1. Horizontal translation carves a bow pressure crest + stern suction trough doublet
        //    that naturally radiates V-shaped Kelvin wake arms.
        if horiz_speed >= 0.04 {
            let dir = rel_horiz / horiz_speed;
            let offset = dir * (r * 0.65);
            let strength = (horiz_speed.min(7.5) * dt * 0.42).min(self.config.max_amplitude * 0.35);
            let lobe_r = (r * 0.85).max(cell.x.max(cell.y));
            self.add_impulse(pos.x + offset.x, pos.z + offset.y, lobe_r, strength);
            self.add_impulse(pos.x - offset.x, pos.z - offset.y, lobe_r, -strength * 0.92);
            self.add_foam_disc(
                pos.x - offset.x * 0.8,
                pos.z - offset.y * 0.8,
                r * 0.95,
                (horiz_speed * dt * 1.65).clamp(0.0, 0.85),
            );
        }

        // 2. Vertical plunge/heave displaces fluid beneath the hull; the 2D wave equation
        //    naturally rebounds the splash crater into an outward-radiating crest ring.
        if vert_speed.abs() >= 0.05 {
            let plunge = (vert_speed.clamp(-8.0, 8.0) * dt * 0.78).clamp(
                -self.config.max_amplitude * 0.55,
                self.config.max_amplitude * 0.55,
            );
            self.add_impulse(pos.x, pos.z, r * 1.15, plunge);
            if vert_speed < -0.35 {
                self.add_foam_disc(
                    pos.x,
                    pos.z,
                    r * 1.45,
                    ((-vert_speed) * dt * 3.2).clamp(0.0, 0.96),
                );
            }
        }
    }

    fn add_foam_disc(&mut self, x: f32, z: f32, radius: f32, amount: f32) {
        if amount <= 1e-5 {
            return;
        }
        let cell = self.cell_size();
        let r = radius.max(cell.x.min(cell.y));
        let half = self.config.world_size * 0.5;
        if x + r < -half.x || x - r > half.x || z + r < -half.y || z - r > half.y {
            return;
        }
        let nx = self.config.grid_x as usize;
        let nz = self.config.grid_z as usize;
        let (gx_min, gz_min) = self.world_to_grid(x - r, z - r);
        let (gx_max, gz_max) = self.world_to_grid(x + r, z + r);
        let ix0 = (gx_min.floor() as usize).min(nx - 1);
        let ix1 = (gx_max.ceil() as usize).min(nx - 1);
        let iz0 = (gz_min.floor() as usize).min(nz - 1);
        let iz1 = (gz_max.ceil() as usize).min(nz - 1);
        let inv_r = 1.0 / r;

        for iz in iz0..=iz1 {
            let wz = -half.y + (iz as f32) * cell.y;
            let dz = (wz - z) * inv_r;
            let row = iz * nx;
            for ix in ix0..=ix1 {
                let wx = -half.x + (ix as f32) * cell.x;
                let dx = (wx - x) * inv_r;
                let d2 = dx * dx + dz * dz;
                if d2 < 1.0 {
                    let w = (1.0 - d2) * (1.0 - d2);
                    let idx = row + ix;
                    self.foam[idx] = (self.foam[idx] + amount * w).clamp(0.0, 1.0);
                }
            }
        }
        self.at_rest = false;
    }

    /// Advances the shallow-water heightfield by `dt` seconds using CFL-safe substeps.
    ///
    /// Returns the number of internal substeps executed (`0` when `dt <= 0` or [`Self::is_at_rest`]).
    pub fn step(&mut self, dt: f32) -> u32 {
        if !dt.is_finite() || dt <= 0.0 || self.at_rest {
            return 0;
        }
        let clamped_dt = dt.min(0.25);
        let cell = self.cell_size();
        let inv_dx = 1.0 / cell.x;
        let inv_dz = 1.0 / cell.y;
        let wave_freq = self.config.wave_speed * (inv_dx * inv_dx + inv_dz * inv_dz).sqrt();
        let advect_freq =
            self.config.flow_velocity.x.abs() * inv_dx + self.config.flow_velocity.y.abs() * inv_dz;
        // Symplectic 2D Laplacian stability bound is CFL < 1.0; 0.42 gives high phase accuracy.
        let max_sub_dt = (0.42 / (wave_freq + advect_freq).max(1e-4)).min(1.0 / 60.0);
        let substeps = ((clamped_dt / max_sub_dt).ceil().max(1.0) as u32).min(32);
        let sub_dt = clamped_dt / (substeps as f32);

        for _ in 0..substeps {
            self.step_substep(sub_dt, cell);
        }

        if self.at_rest {
            self.clear();
        }
        substeps
    }

    fn step_substep(&mut self, h: f32, cell: Vec2) {
        let nx = self.config.grid_x as usize;
        let nz = self.config.grid_z as usize;

        // Optional semi-Lagrangian current advection when `flow_velocity` is non-zero.
        let flow = self.config.flow_velocity;
        if flow.length_squared() > 1e-10 {
            let shift_gx = flow.x * h / cell.x;
            let shift_gz = flow.y * h / cell.y;
            for iz in 0..nz {
                let src_z = (iz as f32 - shift_gz).clamp(0.0, (nz - 1) as f32);
                let row = iz * nx;
                for ix in 0..nx {
                    let src_x = (ix as f32 - shift_gx).clamp(0.0, (nx - 1) as f32);
                    let idx = row + ix;
                    self.advect_h[idx] = bilinear_sample(&self.height, nx, nz, src_x, src_z);
                    self.advect_v[idx] = bilinear_sample(&self.velocity, nx, nz, src_x, src_z);
                    self.advect_f[idx] = bilinear_sample(&self.foam, nx, nz, src_x, src_z);
                }
            }
            self.height.copy_from_slice(&self.advect_h);
            self.velocity.copy_from_slice(&self.advect_v);
            self.foam.copy_from_slice(&self.advect_f);
        }

        self.prev_height.copy_from_slice(&self.height);

        let inv_dx2 = 1.0 / (cell.x * cell.x);
        let inv_dz2 = 1.0 / (cell.y * cell.y);
        let c2 = self.config.wave_speed * self.config.wave_speed;
        let damping = self.config.damping;
        let vel_damp = if damping > 0.0 {
            (-damping * h).exp()
        } else {
            1.0
        };
        let foam_damp = (-self.config.foam_decay * h).exp();
        let max_amp = self.config.max_amplitude;
        let absorbing = self.config.boundary == ShallowWaterBoundary::Absorbing;
        let sponge_cells = (nx.min(nz) / 8).clamp(2, 8) as f32;

        // 1. Symplectic velocity kick: v^{n+1} = (v^n + dt * c^2 * laplacian(h^n)) * vel_damp.
        //    Homogeneous Neumann (zero normal gradient) ghost indexing conserves exact discrete
        //    volume and symplectic wave energy when `damping == 0.0` and `Reflective`.
        let mut sum_h = 0.0_f32;
        for iz in 0..nz {
            let iz_m = iz.saturating_sub(1);
            let iz_p = (iz + 1).min(nz - 1);
            let row = iz * nx;
            let row_m = iz_m * nx;
            let row_p = iz_p * nx;
            for ix in 0..nx {
                let ix_m = ix.saturating_sub(1);
                let ix_p = (ix + 1).min(nx - 1);
                let idx = row + ix;
                let hc = self.prev_height[idx];
                let hl = self.prev_height[row + ix_m];
                let hr = self.prev_height[row + ix_p];
                let hd = self.prev_height[row_m + ix];
                let hu = self.prev_height[row_p + ix];

                let lap = (hl - 2.0 * hc + hr) * inv_dx2 + (hd - 2.0 * hc + hu) * inv_dz2;
                let mut v = (self.velocity[idx] + h * c2 * lap) * vel_damp;

                if absorbing {
                    let dist_edge = ix.min(nx - 1 - ix).min(iz).min(nz - 1 - iz) as f32;
                    if dist_edge < sponge_cells {
                        let s = 1.0 - dist_edge / sponge_cells;
                        let sponge = (-5.5 * s * s * h * self.config.wave_speed).exp();
                        v *= sponge;
                    }
                }
                self.velocity[idx] = v;

                // Steep wave crests & strong upward accelerations generate subtle whitecap foam.
                let slope_x = (hr - hl) * 0.5 / cell.x;
                let slope_z = (hu - hd) * 0.5 / cell.y;
                let steepness = (slope_x * slope_x + slope_z * slope_z).sqrt();
                let crest_gen = ((steepness - 0.22).max(0.0) * 1.4 * h).min(0.25);
                self.foam[idx] = (self.foam[idx] * foam_damp + crest_gen).clamp(0.0, 1.0);
                sum_h += hc;
            }
        }

        // Gentle hydrostatic weir relaxation of any net DC volume offset ONLY when `damping > 0`,
        // ensuring monopole splash impulses decay back to exact `0.0` rest elevation while leaving
        // `damping == 0.0` 100% energy- and volume-conserving.
        let dc_relax = if damping > 0.0 {
            let mean_h = sum_h / ((nx * nz) as f32);
            mean_h * (1.0 - (-damping * 0.65 * h).exp())
        } else {
            0.0
        };

        // 2. Symplectic position drift: h^{n+1} = h^n + dt * v^{n+1}.
        let mut max_h = 0.0_f32;
        let mut max_v = 0.0_f32;
        let mut max_f = 0.0_f32;
        for iz in 0..nz {
            let row = iz * nx;
            for ix in 0..nx {
                let idx = row + ix;
                let mut hn = self.height[idx] + h * self.velocity[idx] - dc_relax;
                if absorbing {
                    let dist_edge = ix.min(nx - 1 - ix).min(iz).min(nz - 1 - iz) as f32;
                    if dist_edge < sponge_cells {
                        let s = 1.0 - dist_edge / sponge_cells;
                        hn *= (-3.5 * s * s * h * self.config.wave_speed).exp();
                    }
                }
                hn = hn.clamp(-max_amp, max_amp);
                self.height[idx] = hn;
                max_h = max_h.max(hn.abs());
                max_v = max_v.max(self.velocity[idx].abs());
                max_f = max_f.max(self.foam[idx]);
            }
        }

        self.peak_height = max_h;
        let eps = self.config.rest_epsilon;
        self.at_rest = max_h <= eps && max_v <= eps * 4.0 && max_f <= eps * 8.0;
    }
}

#[inline]
pub(crate) fn bilinear_sample(grid: &[f32], nx: usize, nz: usize, gx: f32, gz: f32) -> f32 {
    let x_clamped = gx.clamp(0.0, (nx - 1) as f32);
    let z_clamped = gz.clamp(0.0, (nz - 1) as f32);
    let x0 = (x_clamped.floor() as usize).min(nx - 1);
    let z0 = (z_clamped.floor() as usize).min(nz - 1);
    let x1 = (x0 + 1).min(nx - 1);
    let z1 = (z0 + 1).min(nz - 1);
    let tx = x_clamped - (x0 as f32);
    let tz = z_clamped - (z0 as f32);

    let r0 = z0 * nx;
    let r1 = z1 * nx;
    let h00 = grid[r0 + x0];
    let h10 = grid[r0 + x1];
    let h01 = grid[r1 + x0];
    let h11 = grid[r1 + x1];

    let hx0 = h00 + (h10 - h00) * tx;
    let hx1 = h01 + (h11 - h01) * tx;
    hx0 + (hx1 - hx0) * tz
}
