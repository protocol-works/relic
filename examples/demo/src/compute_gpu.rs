//! Opt-in GPU compute for the Physics arena: GPU particles and a cloth flag.

use relic::prelude::*;
use relic_example_scenes::{
    ARENA_FLOOR_Y, MAX_COMPUTE_PARTICLES, TIER4_CLOTH_GRID, TIER4_CLOTH_SIZE, Tier4Arena,
};

/// Opt-in zero-copy WebGPU compute controller (`1,048,576` curl-noise particles + `48×32`
/// flagpole `GpuSpringCloth`) active in Scene 6 (`Tier4Arena`).
pub(crate) struct Tier4ComputeGpu {
    formats: Option<TargetFormats>,
    particles: Option<GpuParticleSystem>,
    cloth: Option<GpuSpringCloth>,
    sim_clock: f32,
    /// Whether the last [`Self::prepare_and_step`] moved the particles or the cloth.
    moved: bool,
}

impl Default for Tier4ComputeGpu {
    fn default() -> Self {
        Self {
            formats: None,
            particles: None,
            cloth: None,
            sim_clock: 0.0,
            moved: false,
        }
    }
}

impl Tier4ComputeGpu {
    pub(crate) fn reset_simulation(&mut self) {
        self.formats = None;
        self.particles = None;
        self.cloth = None;
        self.sim_clock = 0.0;
    }

    pub(crate) fn prepare_and_step(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        formats: TargetFormats,
        arena: &Tier4Arena,
        dt: f32,
    ) {
        let needs_init = self.formats != Some(formats);
        self.moved = needs_init || dt > 0.0;
        if needs_init {
            self.formats = Some(formats);
            let particle_params = GpuParticleParams::new()
                .with_emitter(Vec3::new(0.55, 0.95, -1.55), 5.20)
                .with_attractor(Vec3::new(0.85, 0.65, -0.85), 4.20)
                .with_curl(5.20, 0.50)
                .with_drag(0.74)
                .with_gravity(Vec3::new(0.0, -0.22, 0.0))
                .with_point_size(0.0042)
                .with_floor_y(Some(ARENA_FLOOR_Y + 0.02))
                .with_additive(true);
            self.particles =
                GpuParticleSystem::try_new(device, formats, MAX_COMPUTE_PARTICLES, particle_params);

            let cloth_params = ClothParams::new()
                .with_wind(arena.cloth_wind_vector(), 1.45)
                .with_springs(420.0, 2.55)
                .with_material([0.86, 0.14, 0.22], 0.14, 0.35);
            self.cloth = GpuSpringCloth::try_new(
                device,
                formats,
                TIER4_CLOTH_GRID.0,
                TIER4_CLOTH_GRID.1,
                TIER4_CLOTH_SIZE,
                ClothPins::LeftFlagpole,
                cloth_params,
            );

            if let Some(ps) = &mut self.particles {
                ps.sync_physics_world(device, queue, &arena.physics);
            }
            if let Some(cl) = &mut self.cloth {
                cl.sync_physics_world(device, queue, &arena.physics);
            }

            // Warm up 64 particle steps + 22 cloth steps (each within its own 256-slot uniform
            // ring) so curl-noise filaments are braided and the banner is billowing at t=0.
            self.sync_controls(arena);
            for i in 0..64_u32 {
                let p_dt = 1.0 / 45.0;
                let t = (i as f32) * p_dt;
                if let Some(ps) = &mut self.particles
                    && ps.active_count() > 0
                {
                    ps.step(queue, encoder, p_dt, t, None);
                }
                self.sim_clock = t + p_dt;
            }
            if arena.compute_cloth_enabled()
                && let Some(cl) = &mut self.cloth
            {
                for i in 0..22_u32 {
                    let c_dt = 1.0 / 60.0;
                    cl.step_substeps(queue, encoder, c_dt, (i as f32) * c_dt, 6);
                }
            }
            return;
        }

        self.sync_controls(arena);
        if let Some(ps) = &mut self.particles {
            ps.sync_physics_world(device, queue, &arena.physics);
        }
        if let Some(cl) = &mut self.cloth {
            cl.sync_physics_world(device, queue, &arena.physics);
        }
        if dt > 0.0 {
            let step_dt = dt.clamp(0.0, 0.05);
            self.sim_clock += step_dt;
            if let Some(ps) = &mut self.particles
                && ps.active_count() > 0
            {
                ps.step(queue, encoder, step_dt, self.sim_clock, None);
            }
            if arena.compute_cloth_enabled()
                && let Some(cl) = &mut self.cloth
            {
                cl.step(queue, encoder, step_dt, self.sim_clock);
            }
        }
    }

    pub(crate) fn sync_controls(&mut self, arena: &Tier4Arena) {
        if let Some(ps) = &mut self.particles {
            ps.set_active_count(arena.effective_compute_particles());
        }
        if let Some(cl) = &mut self.cloth {
            cl.params_mut().wind = arena.cloth_wind_vector();
        }
    }

    pub(crate) fn draw_into(
        &self,
        queue: &wgpu::Queue,
        renderer: &mut Renderer,
        pass: &mut wgpu::RenderPass<'_>,
        camera: &Camera,
        arena: &Tier4Arena,
    ) {
        let mut ext_draws = 0_u32;
        let mut ext_tris = 0_u64;
        let mut ext_particles = 0_u32;

        if arena.compute_cloth_enabled()
            && let Some(cloth) = &self.cloth
        {
            let cloth_lighting = Lighting {
                sun_dir: arena.scene.directional_light.direction,
                sun_color: arena.scene.directional_light.color,
                ambient: 0.24,
                diffuse: 1.15,
                specular: 0.70,
                rim_light: 0.35,
                ..Lighting::default()
            };
            cloth.draw_with_lighting(queue, pass, camera, &cloth_lighting);
            ext_draws += 1;
            ext_tris += u64::from(cloth.index_count() / 3);
        }

        if let Some(ps) = &self.particles {
            let count = ps.active_count();
            if count > 0 {
                ps.draw(queue, pass, camera);
                ext_draws += 1;
                ext_tris += u64::from(count) * 2;
                ext_particles += count;
            }
        }

        renderer.add_external_stats(ext_draws, ext_tris, ext_particles);
    }

    /// Marks the cloth and particles in TAA's reactive mask, so TAA takes them as drawn this
    /// frame instead of blending in where they were. Returns whether they moved this frame:
    /// while they do, TAA keeps settling; paused, it rests.
    pub(crate) fn draw_taa_mask(
        &self,
        queue: &wgpu::Queue,
        pass: &mut wgpu::RenderPass<'_>,
        camera: &Camera,
        arena: &Tier4Arena,
    ) -> bool {
        if !self.moved {
            return false;
        }
        let mut marked = false;
        if arena.compute_cloth_enabled()
            && let Some(cloth) = &self.cloth
        {
            cloth.draw_taa_mask(queue, pass, camera);
            marked = true;
        }
        if let Some(ps) = &self.particles {
            marked |= ps.draw_taa_mask(queue, pass, camera);
        }
        marked
    }
}
