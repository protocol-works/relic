//! Feature scene `water-buoyancy`: sunlit Mediterranean stone harbor basin showcasing the
//! deterministic 2D [`ShallowWaterField`] wave & wake heightfield solver coupled two-ways with
//! multi-point [`PhysicsWorld`] Archimedes buoyancy, metacentric pitch/roll self-righting,
//! hydrodynamic drag, and live displaced refractive water + wake foam rendering.

mod harbor;

use std::sync::Arc;

use relic_core::glam::{Quat, Vec2, Vec3};
use relic_core::{
    AmbientLight, AtmosphereConfig, BlendMode, DirectionalLight, Geometry, HemisphereLight, Mesh,
    MeshData, NodeId, Ray, Scene, ShallowWaterBoundary, ShallowWaterConfig, ShallowWaterField,
    StandardMaterial, Texture2D, TextureId,
};
use relic_physics::{
    BuoyancyConfig, DEFAULT_FLUID_DENSITY, PhysicsWorld, apply_buoyancy_step_with_config,
    evaluate_body_submergence,
};

use self::harbor::{
    BARREL_SPAWNS, BASIN_D, BASIN_W, CRANE_DROP_Y, CRANE_HOOK_XZ, DROP_CRATE_POOL_LEN, HarborRig,
    RESIDENT_CRATE_SPAWNS, WATER_LEVEL, build_harbor_world, initial_drop_crate_states,
};
use super::{
    Control, ControlInput, FeatureInfo, FeatureScene, FeatureSsr, FeatureToneMapping, Readout,
};
use crate::perf::CameraPreset;

const BACKGROUND_HEX: u32 = 0x5f90be;
const FLOW_RANGE: (f32, f32) = (-1.8, 1.8);
const DENSITY_RANGE: (f32, f32) = (600.0, 1600.0);

const DEFAULT_FLOW_CURRENT: f32 = 0.0;
const DEFAULT_FLUID_DENSITY_UI: f32 = DEFAULT_FLUID_DENSITY;
const OPENING_SWELL_TIME: f32 = 1.05;
const OPENING_SPLASH_TIME: f32 = 2.28;

/// Explicit state machine sequencing the initial crane-drop & harbor-sluice opening before settling
/// permanently to `0%` GPU rest.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum OpeningSequence {
    /// Waiting for initial crane drop-crate plunge before firing the East sluice swell.
    #[default]
    AwaitSluice,
    /// East sluice swell launched; waiting for mid-basin cross-splash.
    AwaitCrossSplash,
    /// Opening choreography complete; basin damps naturally to `0%` GPU idle.
    Settling,
}

/// Interactive 2D shallow-water & rigid-body Archimedes buoyancy harbor showcase scene.
#[derive(Clone, Debug)]
pub struct WaterBuoyancyHarbor {
    scene: Scene,
    world: PhysicsWorld,
    water: ShallowWaterField,
    rig: HarborRig,
    water_mesh_node: NodeId,
    foam_mesh_node: NodeId,
    foam_tex_id: TextureId,
    water_mesh_scratch: MeshData,
    water_surface_dirty: bool,
    next_drop_slot: usize,
    crane_hook_y: f32,
    flow_current: f32,
    fluid_density: f32,
    paused: bool,
    elapsed: f32,
    opening: OpeningSequence,
    floating_body_count: usize,
    peak_wave_cm: f32,
    mean_submerged_pct: f32,
}

impl Default for WaterBuoyancyHarbor {
    fn default() -> Self {
        Self::new()
    }
}

impl WaterBuoyancyHarbor {
    /// Registry metadata for `--scene water-buoyancy`.
    pub const INFO: FeatureInfo = FeatureInfo {
        id: "water-buoyancy",
        title: "Shallow Water & Buoyancy",
        summary: "Deterministic 2D shallow-water wave & wake heightfield coupled two-ways to \
                  multi-point rigid-body Archimedes buoyancy in a sunlit stone harbor: drop crates \
                  from the crane, launch sluice waves, or click the water to rock the wooden skiff, \
                  oak crates, and brass barrels.",
        background_hex: BACKGROUND_HEX,
        home: CameraPreset {
            focus: Vec3::new(-0.10, 0.22, -0.35),
            yaw: 0.36,
            pitch: 0.43,
            distance: 11.8,
            fov_y: 0.58,
        },
    };

    /// Builds the sunlit stone harbor basin, shallow-water solver, refractive displaced water
    /// mesh, foam overlay, wooden skiff, floating oak crates, brass barrels, and crane.
    pub fn new() -> Self {
        let sun_dir = Vec3::new(-0.70, 0.65, 0.29).normalize();
        let mut scene = Scene::new()
            .with_background(BACKGROUND_HEX)
            .with_atmosphere(AtmosphereConfig::daylight())
            .with_ambient_light(AmbientLight::new(0xd2e8ff, 0.21))
            .with_hemisphere_light(HemisphereLight::new(0x9fd4ff, 0x564c3d, 0.36))
            .with_directional_light(
                DirectionalLight::new(sun_dir, 2.55)
                    .with_color_hex(0xfff2d9)
                    .with_csm(3, 38.0)
                    .with_cast_shadow(true),
            );
        scene.studio_fill_intensity = 0.0;

        let mut world = PhysicsWorld::new();
        let rig = build_harbor_world(&mut scene, &mut world);

        let water_cfg = ShallowWaterConfig::new()
            .with_grid(96, 80)
            .with_world_size(Vec2::new(BASIN_W, BASIN_D))
            .with_wave_speed(2.85)
            .with_damping(1.32)
            .with_foam_decay(1.55)
            .with_rest_epsilon(6.5e-4)
            .with_boundary(ShallowWaterBoundary::Reflective);
        let water = ShallowWaterField::new(water_cfg);

        let water_mesh_scratch = water.build_water_mesh();
        let shared_geo = Geometry::from_shared(Arc::new(water_mesh_scratch.clone()));
        let foam_tex_id = scene.add_texture(water.encode_foam_texture());
        let gentle_swell_normal = scene.add_texture(Texture2D::normal_wave(128, 2.0, 0.04));

        // Thin `thickness = 0.14` gives crisp Snell's-law wave-slope refraction of submerged tiles
        // and keels without screen-space ghosting of above-water crates behind the waterline!
        let water_mat = StandardMaterial::refractive_glass(0x28c7bc, 1.333, 0.06)
            .with_transmission(0.80, 1.333)
            .with_thickness(0.14)
            .with_normal_map(gentle_swell_normal)
            .with_uv_scale(3.0, 2.5)
            .with_clearcoat(0.32, 0.07);
        let water_mesh_node = scene.add(
            Mesh::new(shared_geo.clone(), water_mat)
                .with_name("ShallowWaterSurface")
                .with_xyz(0.0, WATER_LEVEL, 0.0)
                .with_cast_shadow(false)
                .with_receive_shadow(true)
                .with_pickable(false),
        );

        let foam_mat = StandardMaterial::dielectric_hex(0xffffff, 0.34)
            .with_albedo_map(foam_tex_id)
            .with_blend_mode(BlendMode::Alpha)
            .with_emissive(0.45);
        let foam_mesh_node = scene.add(
            Mesh::new(shared_geo, foam_mat)
                .with_name("ShallowWaterFoam")
                .with_xyz(0.0, WATER_LEVEL + 0.016, 0.0)
                .with_cast_shadow(false)
                .with_receive_shadow(true)
                .with_pickable(false)
                .with_reflect_in_mirrors(false),
        );

        let mut harbor = Self {
            scene,
            world,
            water,
            rig,
            water_mesh_node,
            foam_mesh_node,
            foam_tex_id,
            water_mesh_scratch,
            water_surface_dirty: false,
            next_drop_slot: 1,
            crane_hook_y: 2.52,
            flow_current: DEFAULT_FLOW_CURRENT,
            fluid_density: DEFAULT_FLUID_DENSITY_UI,
            paused: false,
            elapsed: 0.0,
            opening: OpeningSequence::AwaitSluice,
            floating_body_count: 0,
            peak_wave_cm: 0.0,
            mean_submerged_pct: 0.0,
        };
        harbor.refresh_readouts();
        harbor.sync_crane_hoist();
        harbor.world.sync_to_scene(&mut harbor.scene);
        harbor
    }

    fn buoyancy_config(&self) -> BuoyancyConfig {
        BuoyancyConfig::new()
            .with_fluid_density(self.fluid_density)
            .with_water_level(WATER_LEVEL)
            .with_linear_drag(2.35)
            .with_angular_drag(2.9)
            .with_wake_coupling(1.18)
            .with_flow_drag(3.4)
    }

    fn sync_water_visuals(&mut self) {
        self.water.update_water_mesh(&mut self.water_mesh_scratch);
        let shared = Geometry::from_shared(Arc::new(self.water_mesh_scratch.clone()));
        if let Some(entry) = self.scene.mesh_mut(self.water_mesh_node) {
            entry.geometry = shared.clone();
        }
        if let Some(entry) = self.scene.mesh_mut(self.foam_mesh_node) {
            entry.geometry = shared;
        }
        let _ = self
            .scene
            .replace_texture(self.foam_tex_id, self.water.encode_foam_texture());
        self.water_surface_dirty = false;
    }

    fn sync_crane_hoist(&mut self) {
        let jib_top_y = 3.38_f32;
        let hook_y = self.crane_hook_y.clamp(1.55, 2.95);
        if let Some(tf) = self.scene.transform_mut(self.rig.crane_hook_node) {
            tf.position = Vec3::new(CRANE_HOOK_XZ.0, hook_y, CRANE_HOOK_XZ.1);
        }
        let cable_len = (jib_top_y - (hook_y + 0.12)).max(0.15);
        if let Some(tf) = self.scene.transform_mut(self.rig.crane_cable_node) {
            tf.position = Vec3::new(
                CRANE_HOOK_XZ.0,
                jib_top_y - cable_len * 0.5,
                CRANE_HOOK_XZ.1,
            );
            tf.scale = Vec3::new(1.0, cable_len, 1.0);
        }
    }

    fn refresh_readouts(&mut self) {
        let override_cfg = self.buoyancy_config();
        let mut floating = 0_usize;
        let mut sub_sum = 0.0_f32;
        for b in &self.rig.buoyant_bodies {
            let sub = evaluate_body_submergence(&self.world, &self.water, b, Some(&override_cfg));
            if sub > 0.005 {
                floating += 1;
                sub_sum += sub;
            }
        }
        self.floating_body_count = floating;
        self.peak_wave_cm = self.water.peak_wave_height() * 100.0;
        self.mean_submerged_pct = if floating > 0 {
            (sub_sum / (floating as f32)) * 100.0
        } else {
            0.0
        };
    }

    fn trigger_drop_crate(&mut self) {
        let slot = self.next_drop_slot % DROP_CRATE_POOL_LEN;
        self.next_drop_slot = (self.next_drop_slot + 1) % DROP_CRATE_POOL_LEN;
        let jitter_x = ((slot as f32) - 1.0) * 0.24;
        let jitter_z = (((slot + 1) % 3) as f32 - 1.0) * 0.18;
        let body_id = self.rig.drop_crates[slot];
        if let Some(b) = self.world.body_mut(body_id) {
            b.position = Vec3::new(
                CRANE_HOOK_XZ.0 + jitter_x,
                CRANE_DROP_Y,
                CRANE_HOOK_XZ.1 + jitter_z,
            );
            b.rotation = Quat::from_euler(
                relic_core::glam::EulerRot::YXZ,
                0.35 * (slot as f32 + 1.0),
                0.18,
                -0.14,
            );
            b.linear_velocity = Vec3::new(0.0, -2.1, 0.0);
            b.angular_velocity = Vec3::new(0.6, 0.4, -0.5);
            b.wake_up();
        }
        self.crane_hook_y = CRANE_DROP_Y + 0.42;
        self.sync_crane_hoist();
        self.world.sync_to_scene(&mut self.scene);
        self.refresh_readouts();
    }

    fn trigger_send_wave(&mut self) {
        // Launch a broad harbor swell from the East iron sluice gate toward the West stairs & skiff.
        self.water.add_directional_wave(
            Vec2::new(BASIN_W * 0.5 - 0.95, 0.05),
            Vec2::new(-1.0, 0.08),
            BASIN_D * 0.82,
            1.65,
            0.165,
        );
        self.water_surface_dirty = true;
        if self.paused {
            self.sync_water_visuals();
        }
        self.refresh_readouts();
    }

    fn reset_basin(&mut self) {
        self.water.clear();
        self.water
            .set_flow_velocity(Vec2::new(-self.flow_current, self.flow_current * 0.22));
        self.elapsed = 0.0;
        self.opening = OpeningSequence::AwaitSluice;
        self.next_drop_slot = 1;
        self.crane_hook_y = 2.52;

        // Restore skiff.
        if let Some(b) = self.world.body_mut(self.rig.skiff_body) {
            b.position = Vec3::new(-1.55, 0.05, 0.18);
            b.rotation = Quat::from_rotation_y(0.42);
            b.linear_velocity = Vec3::ZERO;
            b.angular_velocity = Vec3::ZERO;
            b.wake_up();
        }
        // Restore resident crates.
        for (id, &(pos, _, _, yaw)) in self
            .rig
            .resident_crates
            .iter()
            .zip(RESIDENT_CRATE_SPAWNS.iter())
        {
            if let Some(b) = self.world.body_mut(*id) {
                b.position = pos;
                b.rotation = Quat::from_rotation_y(yaw);
                b.linear_velocity = Vec3::ZERO;
                b.angular_velocity = Vec3::ZERO;
                b.wake_up();
            }
        }
        // Restore brass barrels.
        for (id, &(pos, yaw, _)) in self.rig.barrels.iter().zip(BARREL_SPAWNS.iter()) {
            if let Some(b) = self.world.body_mut(*id) {
                b.position = pos;
                b.rotation =
                    Quat::from_rotation_y(yaw) * Quat::from_rotation_z(std::f32::consts::FRAC_PI_2);
                b.linear_velocity = Vec3::ZERO;
                b.angular_velocity = Vec3::ZERO;
                b.wake_up();
            }
        }
        // Restore pooled crane drop-crates (`#0` ready mid-drop under the crane hook).
        let drop_states = initial_drop_crate_states();
        for (id, &(pos, vel)) in self.rig.drop_crates.iter().zip(drop_states.iter()) {
            if let Some(b) = self.world.body_mut(*id) {
                b.position = pos;
                b.rotation = Quat::from_rotation_y(0.22);
                b.linear_velocity = vel;
                b.angular_velocity = Vec3::ZERO;
                b.wake_up();
            }
        }

        self.sync_crane_hoist();
        self.sync_water_visuals();
        self.world.sync_to_scene(&mut self.scene);
        self.refresh_readouts();
    }
}

impl FeatureScene for WaterBuoyancyHarbor {
    fn scene(&self) -> &Scene {
        &self.scene
    }

    fn step(&mut self, dt: f32) {
        if !dt.is_finite() || dt <= 0.0 || self.paused {
            return;
        }
        let clamped_dt = dt.min(0.1);
        self.elapsed += clamped_dt;
        self.scene.time += clamped_dt;

        match self.opening {
            OpeningSequence::AwaitSluice if self.elapsed >= OPENING_SWELL_TIME => {
                self.opening = OpeningSequence::AwaitCrossSplash;
                self.water.add_directional_wave(
                    Vec2::new(BASIN_W * 0.5 - 1.05, 0.10),
                    Vec2::new(-1.0, 0.06),
                    BASIN_D * 0.86,
                    1.50,
                    0.26,
                );
            }
            OpeningSequence::AwaitCrossSplash if self.elapsed >= OPENING_SPLASH_TIME => {
                self.opening = OpeningSequence::Settling;
                self.water.add_impulse(-0.25, 0.35, 0.88, -0.30);
            }
            _ => {}
        }

        // Smoothly retract crane hook back to rest height after a drop release.
        if (self.crane_hook_y - 2.65).abs() > 1e-3 {
            let alpha = (clamped_dt * 2.4).min(1.0);
            self.crane_hook_y += (2.65 - self.crane_hook_y) * alpha;
            if (self.crane_hook_y - 2.65).abs() <= 1e-3 {
                self.crane_hook_y = 2.65;
            }
            self.sync_crane_hoist();
        }

        let was_water_active = !self.water.is_at_rest() || self.water_surface_dirty;
        let cfg = self.buoyancy_config();
        let _stats = apply_buoyancy_step_with_config(
            &mut self.world,
            &mut self.water,
            &self.rig.buoyant_bodies,
            &cfg,
            clamped_dt,
        );
        self.water.step(clamped_dt);
        self.world.step(clamped_dt);
        self.world.sync_to_scene(&mut self.scene);

        if was_water_active || !self.water.is_at_rest() {
            self.sync_water_visuals();
        }
        self.refresh_readouts();
    }

    fn is_animating(&self) -> bool {
        if self.paused {
            return false;
        }
        self.opening != OpeningSequence::Settling
            || !self.water.is_at_rest()
            || self.world.awake_dynamic_body_count() > 0
            || self.flow_current.abs() > 1e-4
    }

    fn tone_mapping(&self) -> Option<FeatureToneMapping> {
        Some(FeatureToneMapping::AgX)
    }

    fn ssr(&self) -> Option<FeatureSsr> {
        Some(FeatureSsr {
            intensity: 0.65,
            max_distance: 18.0,
            max_roughness: 0.35,
            temporal: true,
        })
    }

    fn click(&mut self, ray: &Ray) -> bool {
        if ray.dir.y.abs() <= 1e-5 {
            return false;
        }
        let t = (WATER_LEVEL - ray.origin.y) / ray.dir.y;
        if t <= 0.0 {
            return false;
        }
        let hit = ray.origin + ray.dir * t;
        if hit.x.abs() <= BASIN_W * 0.5 && hit.z.abs() <= BASIN_D * 0.5 {
            self.water.add_impulse(hit.x, hit.z, 0.68, -0.22);
            self.water_surface_dirty = true;
            if self.paused {
                self.sync_water_visuals();
            }
            self.refresh_readouts();
            return true;
        }
        false
    }

    fn controls(&self) -> Vec<Control> {
        vec![
            Control::action("drop-crate", "Drop Crate"),
            Control::action("send-wave", "Send Wave"),
            Control::slider(
                "flow-current",
                "Flow Current",
                self.flow_current,
                FLOW_RANGE.0,
                FLOW_RANGE.1,
            ),
            Control::slider(
                "fluid-density",
                "Fluid Density",
                self.fluid_density,
                DENSITY_RANGE.0,
                DENSITY_RANGE.1,
            ),
            Control::action("reset-basin", "Reset Basin"),
            Control::toggle("pause-sim", "Pause Sim", self.paused)
                .with_hint("Pause shallow-water & rigid-body simulation (0% GPU)"),
        ]
    }

    fn apply(&mut self, control: &str, input: ControlInput<'_>) {
        match (control, input) {
            ("drop-crate", ControlInput::Action) => {
                self.trigger_drop_crate();
            }
            ("send-wave", ControlInput::Action) => {
                self.trigger_send_wave();
            }
            ("flow-current", ControlInput::Slider(v)) if v.is_finite() => {
                self.flow_current = v.clamp(FLOW_RANGE.0, FLOW_RANGE.1);
                self.water
                    .set_flow_velocity(Vec2::new(-self.flow_current, self.flow_current * 0.22));
            }
            ("fluid-density", ControlInput::Slider(v)) if v.is_finite() => {
                self.fluid_density = v.clamp(DENSITY_RANGE.0, DENSITY_RANGE.1);
                // Wake sleeping floating hulls if paused==false so they adjust to the new draft!
                for b in &self.rig.buoyant_bodies {
                    if let Some(body) = self.world.body_mut(b.body_id) {
                        body.wake_up();
                    }
                }
                self.refresh_readouts();
            }
            ("reset-basin", ControlInput::Action) => {
                self.reset_basin();
            }
            ("pause-sim", ControlInput::Toggle(paused)) => {
                self.paused = paused;
            }
            _ => {}
        }
    }

    fn readouts(&self) -> Vec<Readout> {
        vec![
            Readout::new("Floating Bodies", self.floating_body_count.to_string()),
            Readout::new("Peak Wave (cm)", format!("{:.1} cm", self.peak_wave_cm)),
            Readout::new("Submerged %", format!("{:.0}%", self.mean_submerged_pct)),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn water_buoyancy_harbor_drops_crates_sends_waves_pauses_at_zero_gpu_and_settles() {
        let mut scene = WaterBuoyancyHarbor::new();
        assert_eq!(WaterBuoyancyHarbor::INFO.id, "water-buoyancy");
        assert_eq!(scene.controls().len(), 6);
        assert_eq!(scene.readouts().len(), 3);
        assert!(scene.is_animating());

        // Step 3 seconds (initial crane crate plunges + opening sluice wave rocks floating hulls).
        for _ in 0..180 {
            scene.step(1.0 / 60.0);
        }
        assert!(
            scene.peak_wave_cm > 0.5,
            "expected live waves at t=3.0s, got {} cm",
            scene.peak_wave_cm
        );
        assert!(
            scene.floating_body_count >= 7,
            "skiff, 3 crates, 3 barrels, and dropped crate should be floating, got {}",
            scene.floating_body_count
        );

        // Pausing immediately drops `is_animating()` to false (`0%` GPU idle).
        scene.apply("pause-sim", ControlInput::Toggle(true));
        assert!(!scene.is_animating());
        scene.apply("pause-sim", ControlInput::Toggle(false));
        assert!(scene.is_animating());

        // Clicking water surface injects splash impulse; actions & sliders operate cleanly.
        let ray = Ray::new(Vec3::new(0.2, 5.0, -0.3), Vec3::NEG_Y);
        assert!(scene.click(&ray));
        scene.apply("send-wave", ControlInput::Action);
        scene.apply("drop-crate", ControlInput::Action);
        scene.apply("fluid-density", ControlInput::Slider(1250.0));
        for _ in 0..60 {
            scene.step(1.0 / 60.0);
        }
        let high_density_sub = scene.mean_submerged_pct;
        scene.apply("fluid-density", ControlInput::Slider(780.0));
        for _ in 0..90 {
            scene.step(1.0 / 60.0);
        }
        assert!(
            scene.mean_submerged_pct > high_density_sub,
            "lower fluid density must increase submerged draft %: {} vs {}",
            scene.mean_submerged_pct,
            high_density_sub
        );

        // Reset and run until waves and bodies naturally settle to 0% GPU rest!
        scene.apply("flow-current", ControlInput::Slider(0.0));
        scene.apply("fluid-density", ControlInput::Slider(1000.0));
        scene.apply("reset-basin", ControlInput::Action);
        for _ in 0..960 {
            scene.step(1.0 / 60.0);
            if !scene.is_animating() {
                break;
            }
        }
        assert!(
            !scene.is_animating(),
            "harbor basin must settle to 0% GPU idle once waves damp and bodies sleep"
        );
    }
}
