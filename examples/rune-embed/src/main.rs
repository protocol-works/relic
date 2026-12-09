//! `rune-embed` — Zero-copy Relic 3D `Scene` + Cook-Torrance GGX PBR `EmbeddedViewport`
//! inside a full-bleed 2D Rune desktop UI with a floating obsidian-glass HUD (`Compositor<S>`).
//!
//! Thin Rune UI + zero-copy `wgpu` compositor shell over [`relic_example_scenes`]:
//!
//! * **Scene 1 (`[1] Sculpture`)** — Poster-accurate 492-ingot 3D rounded/beveled liquid-gold
//!   **`RELIC`** sculpture in `#000000` space (`Click` to shatter 24 ingots, `[X]` Shatter All,
//!   `[R]` left-to-right spiral rebuild).
//! * **Scene 2 (`[2] Materials`)** — Interactive 6-sphere Cook-Torrance GGX PBR Materials Studio
//!   with live 60–120fps Rune sliders (**Metallic**, **Roughness**, **Rim**, **Emissive**), 8
//!   albedo tint swatches, **`Reset Preset`**, and click-to-focus `SpringCamera` inspection.
//! * **Scene 3 (`[3] Raycast`)** — Unified dark-obsidian studio & GPU stress test shared 1:1
//!   with `examples/demo`: **Raycast Inspector** (`face_index`, `uv`, `normal`, `point`, `distance`),
//!   live **`Lights` (`0..=128`)** and **`Particles` (`0..=250_000`)** stress sliders, and 4
//!   render toggles (**Shadows**, **Wireframe**, **Glass / Shader**, **Particles**).
//! * **Scene 4 (`[4] PostFX`)** — Unified HDR **PostFX & Animation Studio** shared 1:1 with
//!   `examples/demo`: imported glTF/GLB 4-bone kinetic arm with live `Sweep` ↔ `Pulse`
//!   [`AnimationMixer`] crossfading, Wavefront OBJ+MTL crystal, morph-target breathing sculpture,
//!   3-tier [`Lod`] colonnade, camera-frustum culling ring, 12-bin SAH [`Bvh`] torus, and live
//!   **ACES / AgX / Reinhard / None** tone mapping, **Exposure**, **HDR Bloom**, **SSAO**, and
//!   **FXAA 3.11** controls.
//! * **Scene 5 (`[5] Studio`)** — Unified **IBL & Physical PBR Studio**: live HDR `EnvironmentMap`
//!   switcher (`Sunset`, `Softbox .hdr` RGBE round-trip, `Nebula`), `Skybox Blur` slider,
//!   clearcoat / refractive glass (`IOR 1.52`) / diamond (`IOR 2.42`) / velvet sheen / alpha-cutout
//!   shadow lineup, 3-cascade CSM + 6-face `PointLight` shadows, BVH `DecalGeometry`, interactive
//!   3D RGB `TransformControls` gizmo (`Translate` / `Rotate` / `Scale`, `World` / `Local`), gold
//!   selection outlines, debug helpers, and 3D-projected **2D Rune HUD Anchor Badges** (dimming
//!   when occluded!).
//! * **Scene 6 (`[6] Physics`)** — Unified **Physics & 1M Compute Arena**: deterministic
//!   `PhysicsWorld` concave `TriMesh` amphitheater, 4-point SAT masonry towers, `DistanceJoint`
//!   wrecking-ball pendulum, `HingeJoint` swinging gate, click-to-fire ballistic cannonballs, plus
//!   zero-copy **`1,048,576` (`1.05M`) WebGPU compute curl-noise particles** & **`48×32` PBD
//!   `GpuSpringCloth` flagpole banner** composited directly inside the HDR `EffectComposer` pass!
//! * **Performance Overlay (`F3` / top-right pill / `--perf`)** — Toggleable obsidian-glass
//!   telemetry card with smoothed FPS, avg/max `ms/frame`, a 60-frame color-graded frame-time bar
//!   sparkline, and 1:1 GPU `EmbeddedViewport::stats()` counters.

#![forbid(unsafe_code)]

use std::error::Error;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use relic::prelude::*;
use relic_example_scenes::{
    ALBEDO_TINTS, ARENA_FLOOR_Y, DEFAULT_TIER2_EXPOSURE, FRAME_HISTORY_LEN, FrameStats,
    LabPickInfo, LabToggle, MAX_COMPUTE_PARTICLES, MAX_LAB_LIGHTS, MAX_LAB_PARTICLES,
    MAX_TIER2_EXPOSURE, MIN_TIER2_EXPOSURE, MaterialsStudio, PbrParam, RelicSculpture,
    RenderStatsSnapshot, SHATTER_BITE, SceneKind, TIER4_CLOTH_GRID, TIER4_CLOTH_SIZE, Tier1Lab,
    Tier2Lab, Tier3EnvPreset, Tier3Studio, Tier4Arena, compute_particles_from_slider_frac,
    estimate_scene_shadow_tiles, format_compact_u64, format_particle_count,
    particles_from_slider_frac, slider_frac_from_compute_particles, slider_frac_from_particles,
    step_compute_particle_count, step_light_count, step_particle_count,
};
use rune::compose::{Compositor, DeviceKey, Frame};
use rune::theme::srgb_decode;
use rune::tok::TextStyle;
use rune::{
    App, AppSpec, Color, Cursor, Cx, Drag, El, Key, KeyEvent, Phase, Shadow, Tx, WheelHandler, col,
    el, row, text,
};

const RELIC_SLOT: u32 = 1;
const VIEWPORT_KEY: &str = "relic-3d-viewport";

const ORBIT_SENSITIVITY: f32 = 0.0072;
const CLICK_DRAG_THRESHOLD_PX: f32 = 5.0;
const MIN_DISTANCE: f32 = 2.6;
const MAX_DISTANCE: f32 = 42.0;

const SLIDER_TRACK_W: f32 = 248.0;

/// Startup configuration parsed from CLI flags for the windowed / `--ui-snap` Rune runtime.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct StartupConfig {
    scene: Option<SceneKind>,
    lights: Option<usize>,
    particles: Option<usize>,
    postfx: Option<bool>,
    perf: bool,
}

static START_CONFIG: OnceLock<StartupConfig> = OnceLock::new();

fn default_postfx_for_scene(scene: SceneKind) -> PostProcessConfig {
    match scene {
        SceneKind::Sculpture => PostProcessConfig::new()
            .with_exposure(1.04)
            .with_bloom(
                BloomConfig::default()
                    .with_threshold(0.90)
                    .with_intensity(0.28),
            )
            .with_ssao(SsaoConfig::default().with_radius(0.42).with_intensity(0.95))
            .with_fxaa(true),
        SceneKind::Materials => PostProcessConfig::new()
            .with_exposure(1.05)
            .with_bloom(
                BloomConfig::default()
                    .with_threshold(0.95)
                    .with_intensity(0.26),
            )
            .with_ssao(SsaoConfig::default().with_radius(0.50).with_intensity(1.05))
            .with_fxaa(true),
        SceneKind::Tier1Lab => PostProcessConfig::new()
            .with_exposure(1.05)
            .with_bloom(
                BloomConfig::default()
                    .with_threshold(0.84)
                    .with_intensity(0.38),
            )
            .with_ssao(SsaoConfig::default().with_radius(0.55).with_intensity(1.10))
            .with_fxaa(true),
        SceneKind::Tier2Lab => PostProcessConfig::new()
            .with_exposure(DEFAULT_TIER2_EXPOSURE)
            .with_bloom(
                BloomConfig::default()
                    .with_threshold(0.82)
                    .with_intensity(0.46),
            )
            .with_ssao(SsaoConfig::default().with_radius(0.62).with_intensity(1.30))
            .with_fxaa(true),
        SceneKind::Tier3Studio => PostProcessConfig::new()
            .with_exposure(1.02)
            .with_bloom(
                BloomConfig::default()
                    .with_threshold(0.92)
                    .with_intensity(0.32),
            )
            .with_ssao(SsaoConfig::default().with_radius(0.55).with_intensity(1.15))
            .with_outline(OutlineConfig::gold(2.5))
            .with_fxaa(true),
        SceneKind::Tier4Arena => PostProcessConfig::new()
            .with_exposure(1.04)
            .with_bloom(
                BloomConfig::default()
                    .with_threshold(0.76)
                    .with_intensity(0.42),
            )
            .with_ssao(SsaoConfig::default().with_radius(0.58).with_intensity(1.12))
            .with_fxaa(true),
    }
}

const fn scene_uses_postfx_by_default(_scene: SceneKind) -> bool {
    true
}

const fn next_tone_mapping(tm: ToneMapping) -> ToneMapping {
    match tm {
        ToneMapping::Aces => ToneMapping::AgX,
        ToneMapping::AgX => ToneMapping::Reinhard,
        ToneMapping::Reinhard => ToneMapping::None,
        ToneMapping::None => ToneMapping::Aces,
    }
}

const fn tone_mapping_label(tm: ToneMapping) -> &'static str {
    match tm {
        ToneMapping::Aces => "ACES",
        ToneMapping::AgX => "AgX",
        ToneMapping::Reinhard => "Reinhard",
        ToneMapping::None => "None",
    }
}

const fn next_gizmo_mode(mode: GizmoMode) -> GizmoMode {
    match mode {
        GizmoMode::Translate => GizmoMode::Rotate,
        GizmoMode::Rotate => GizmoMode::Scale,
        GizmoMode::Scale => GizmoMode::Translate,
    }
}

fn snapshot_from_gpu_stats(s: RenderStats) -> RenderStatsSnapshot {
    RenderStatsSnapshot {
        draw_calls: s.draw_calls,
        instances: s.instances,
        culled_meshes: s.culled_meshes,
        active_lods: s.active_lods,
        triangles: s.triangles,
        active_lights: s.active_lights,
        shadow_tiles: s.shadow_tiles,
        particles: s.particles,
        sprites: s.sprites,
        lines: s.lines,
        cached_batches: s.cached_batches,
        cached_textures: s.cached_textures,
    }
}

/// Zero-copy WebGPU compute simulator & drawer (`1,048,576` curl-noise particles + `48×32`
/// flagpole `GpuSpringCloth`) driven inside `RelicCompositor` for Scene 6 (`Tier4Arena`).
#[derive(Default)]
struct Tier4ComputeGpu {
    formats: Option<TargetFormats>,
    particles: Option<GpuParticleSystem>,
    cloth: Option<GpuSpringCloth>,
    sim_clock: f32,
}

impl Tier4ComputeGpu {
    fn reset(&mut self) {
        self.formats = None;
        self.particles = None;
        self.cloth = None;
        self.sim_clock = 0.0;
    }

    fn prepare_and_step(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        formats: TargetFormats,
        arena: &Tier4Arena,
        dt: f32,
    ) {
        if self.formats != Some(formats) {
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

            self.sync_controls(arena);
            // Warm up 64 particle steps + 22 cloth steps (each within its own 256-slot uniform
            // ring) so 1.05M curl-noise filaments are braided and the banner billows on frame 1!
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

    fn sync_controls(&mut self, arena: &Tier4Arena) {
        if let Some(ps) = &mut self.particles {
            ps.set_active_count(arena.effective_compute_particles());
        }
        if let Some(cl) = &mut self.cloth {
            cl.params_mut().wind = arena.cloth_wind_vector();
        }
    }

    fn draw_into(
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
}

pub struct AppState {
    scene: SceneKind,
    rig: SpringCamera,
    auto_orbit: bool,
    pan_mode: bool,
    show_perf_overlay: bool,
    postfx_enabled: bool,
    postfx_config: PostProcessConfig,
    last_drag: [f32; 2],
    gizmo_dragging: bool,
    viewport_size: [f32; 2],
    time: f32,
    hovered_node: Option<NodeId>,
    hovered_swatch: Option<usize>,
    relic: RelicSculpture,
    gallery: MaterialsStudio,
    lab: Tier1Lab,
    tier2: Tier2Lab,
    tier3: Tier3Studio,
    tier4: Tier4Arena,
    tier4_needs_gpu_reset: bool,
    frame_stats: FrameStats,
    render_stats: RenderStatsSnapshot,
}

impl Default for AppState {
    fn default() -> Self {
        let scene = SceneKind::Sculpture;
        let home = scene.home_camera_with_hud(true);
        let rig = SpringCamera::new(home.focus, home.yaw, home.pitch, home.distance)
            .with_fov_y(home.fov_y)
            .with_distance_limits(MIN_DISTANCE, MAX_DISTANCE);
        let mut s = Self {
            scene,
            rig,
            auto_orbit: false,
            pan_mode: false,
            show_perf_overlay: false,
            postfx_enabled: scene_uses_postfx_by_default(scene),
            postfx_config: default_postfx_for_scene(scene),
            last_drag: [0.0, 0.0],
            gizmo_dragging: false,
            viewport_size: [1408.0, 768.0],
            time: 1.2,
            hovered_node: None,
            hovered_swatch: None,
            relic: RelicSculpture::new(),
            gallery: MaterialsStudio::new(),
            lab: Tier1Lab::new(),
            tier2: Tier2Lab::new(),
            tier3: Tier3Studio::new(),
            tier4: Tier4Arena::new(),
            tier4_needs_gpu_reset: false,
            frame_stats: FrameStats::new(),
            render_stats: RenderStatsSnapshot::default(),
        };
        let cam = s.rig.camera(1408.0 / 768.0);
        s.relic.step(0.0, None, s.time);
        s.gallery.step(0.0, None, true, s.time);
        s.lab.step(0.0, s.time);
        s.tier2.step(0.0, s.time);
        s.tier3.step(0.0, s.time, &cam);
        s.tier4.step(0.0);
        s.refresh_cpu_render_stats();
        s
    }
}

impl AppState {
    fn apply_startup(&mut self, cfg: StartupConfig) {
        if let Some(lights) = cfg.lights {
            self.lab.set_light_count(lights);
        }
        if let Some(particles) = cfg.particles {
            self.lab.set_particle_count(particles);
        }
        if cfg.perf {
            self.show_perf_overlay = true;
        }
        if let Some(scene) = cfg.scene {
            self.set_scene(scene);
            let home = scene.home_camera_with_hud(true);
            self.rig
                .snap_to(home.focus, home.yaw, home.pitch, home.distance);
        }
        if let Some(postfx) = cfg.postfx {
            self.postfx_enabled = postfx;
        }
        let cam = self.rig.camera(self.aspect());
        self.lab.step(0.0, self.time);
        self.tier2.step(0.0, self.time);
        self.tier3.step(0.0, self.time, &cam);
        self.tier4.step(0.0);
        self.refresh_cpu_render_stats();
    }

    fn aspect(&self) -> f32 {
        self.viewport_size[0].max(1.0) / self.viewport_size[1].max(1.0)
    }

    fn active_postfx(&self) -> Option<PostProcessConfig> {
        if !self.postfx_enabled {
            return None;
        }
        let mut cfg = self.postfx_config;
        if self.scene == SceneKind::Tier3Studio {
            cfg.outline = if self.tier3.outline_enabled() {
                OutlineConfig::gold(2.5)
            } else {
                OutlineConfig::disabled()
            };
        } else {
            cfg.outline = OutlineConfig::disabled();
        }
        Some(cfg)
    }

    fn active_scene(&self) -> &Scene {
        match self.scene {
            SceneKind::Sculpture => &self.relic.scene,
            SceneKind::Materials => &self.gallery.scene,
            SceneKind::Tier1Lab => &self.lab.scene,
            SceneKind::Tier2Lab => &self.tier2.scene,
            SceneKind::Tier3Studio => &self.tier3.scene,
            SceneKind::Tier4Arena => &self.tier4.scene,
        }
    }

    fn refresh_cpu_render_stats(&mut self) {
        let cam = self.rig.camera(self.aspect());
        let active = self.active_scene();
        let shadow_tiles = estimate_scene_shadow_tiles(active);
        let batches = self.render_stats.cached_batches.max(3) as usize;
        let textures = active.textures().len();
        let mut snap = RenderStatsSnapshot::from_scene_with_camera(
            active,
            Some(&cam),
            shadow_tiles,
            batches,
            textures,
        );
        if self.scene == SceneKind::Tier4Arena {
            let cp = self.tier4.effective_compute_particles();
            if cp > 0 {
                snap.draw_calls = snap.draw_calls.saturating_add(1);
                snap.particles = snap.particles.saturating_add(cp);
                snap.triangles = snap.triangles.saturating_add(u64::from(cp) * 2);
            }
            if self.tier4.compute_cloth_enabled() {
                let cloth_tris = u64::from((TIER4_CLOTH_GRID.0 - 1) * (TIER4_CLOTH_GRID.1 - 1) * 2);
                snap.draw_calls = snap.draw_calls.saturating_add(1);
                snap.triangles = snap.triangles.saturating_add(cloth_tris);
            }
        }
        self.render_stats = snap;
    }

    fn set_scene(&mut self, scene: SceneKind) {
        if self.scene == scene {
            return;
        }
        self.gizmo_dragging = false;
        self.tier3.end_gizmo_drag();
        self.scene = scene;
        self.postfx_enabled = scene_uses_postfx_by_default(scene);
        self.postfx_config = default_postfx_for_scene(scene);
        self.hovered_node = None;
        self.hovered_swatch = None;
        self.gallery.focused = None;
        self.lab.clear_hover();
        self.tier2.clear_hover();
        self.tier3.clear_hover();
        let home = scene.home_camera_with_hud(true);
        self.rig.fov_y = home.fov_y;
        self.reset_camera();
        if scene == SceneKind::Tier3Studio {
            // Sync overlays immediately after snapping/flying toward home so gizmo scale matches!
            let cam = SpringCamera::new(home.focus, home.yaw, home.pitch, home.distance)
                .with_fov_y(home.fov_y)
                .camera(self.aspect());
            self.tier3.sync_overlays(&cam);
        }
        self.refresh_cpu_render_stats();
    }

    fn reset_camera(&mut self) {
        self.gallery.focused = None;
        self.auto_orbit = false;
        let home = self.scene.home_camera_with_hud(true);
        self.rig.fov_y = home.fov_y;
        self.rig
            .fly_to(home.focus, home.yaw, home.pitch, home.distance);
    }

    fn focus_swatch(&mut self, index: usize) {
        if self.scene != SceneKind::Materials {
            self.scene = SceneKind::Materials;
            self.rig.fov_y = SceneKind::Materials.home_camera_with_hud(true).fov_y;
        }
        let Some(target) = self.gallery.select_and_focus(index, 0.52, 4.1) else {
            return;
        };
        self.rig
            .fly_to(target.focus, target.yaw, target.pitch, target.distance);
        self.refresh_cpu_render_stats();
    }

    fn trigger_rebuild_or_wave(&mut self) {
        match self.scene {
            SceneKind::Sculpture => {
                let _ = self.relic.trigger_spiral_rebuild();
            }
            SceneKind::Materials => self.gallery.wave(),
            SceneKind::Tier1Lab => self.lab.surge_plasma(),
            SceneKind::Tier2Lab => {
                let _ = self.tier2.crossfade_next_clip();
            }
            SceneKind::Tier3Studio => {
                let _ = self.tier3.cycle_env_preset();
                self.refresh_cpu_render_stats();
            }
            SceneKind::Tier4Arena => {
                self.reset_tier4_arena();
            }
        }
    }

    fn select_tier3_hero(&mut self, idx: usize) {
        self.tier3.select_hero(Some(idx));
        let cam = self.rig.camera(self.aspect());
        self.tier3.sync_overlays(&cam);
    }

    fn fire_tier4_cannon(&mut self) {
        let eye = self.rig.eye();
        let _ = self.tier4.fire_cannon_at_citadel(eye);
        self.refresh_cpu_render_stats();
    }

    fn reset_tier4_arena(&mut self) {
        self.tier4.reset();
        self.tier4_needs_gpu_reset = true;
        self.refresh_cpu_render_stats();
    }

    fn set_tone_mapping(&mut self, tm: ToneMapping) {
        self.postfx_enabled = true;
        self.postfx_config.tone_mapping = tm;
    }

    fn cycle_tone_mapping(&mut self) {
        self.postfx_enabled = true;
        self.postfx_config.tone_mapping = next_tone_mapping(self.postfx_config.tone_mapping);
    }

    fn set_exposure_frac(&mut self, frac: f32) {
        self.postfx_enabled = true;
        let f = frac.clamp(0.0, 1.0);
        self.postfx_config.exposure =
            MIN_TIER2_EXPOSURE + f * (MAX_TIER2_EXPOSURE - MIN_TIER2_EXPOSURE);
    }

    fn step_exposure(&mut self, up: bool, fine: bool) {
        self.postfx_enabled = true;
        let delta = if fine { 0.05 } else { 0.15 };
        let signed = if up { delta } else { -delta };
        self.postfx_config.exposure =
            (self.postfx_config.exposure + signed).clamp(MIN_TIER2_EXPOSURE, MAX_TIER2_EXPOSURE);
    }

    fn set_bloom_intensity_frac(&mut self, frac: f32) {
        self.postfx_enabled = true;
        let intensity = frac.clamp(0.0, 1.0) * 1.20;
        self.postfx_config.bloom.intensity = intensity;
        self.postfx_config.bloom.enabled = intensity > 0.01;
    }

    fn toggle_bloom(&mut self) {
        self.postfx_enabled = true;
        self.postfx_config.bloom.enabled = !self.postfx_config.bloom.enabled;
        if self.postfx_config.bloom.enabled && self.postfx_config.bloom.intensity <= 0.01 {
            self.postfx_config.bloom.intensity = 0.46;
        }
    }

    fn toggle_ssao(&mut self) {
        self.postfx_enabled = true;
        self.postfx_config.ssao.enabled = !self.postfx_config.ssao.enabled;
    }

    fn toggle_fxaa(&mut self) {
        self.postfx_enabled = true;
        self.postfx_config.fxaa = !self.postfx_config.fxaa;
    }

    fn toggle_postfx(&mut self) {
        self.postfx_enabled = !self.postfx_enabled;
    }

    fn crossfade_tier2(&mut self) {
        let _ = self.tier2.crossfade_next_clip();
    }

    fn trigger_shatter_all(&mut self) {
        if self.scene == SceneKind::Sculpture {
            let _ = self.relic.shatter_all();
        }
    }

    fn set_lab_lights(&mut self, count: usize) {
        self.lab.set_light_count(count);
        self.refresh_cpu_render_stats();
    }

    fn set_lab_particles(&mut self, count: usize) {
        self.lab.set_particle_count(count);
        self.refresh_cpu_render_stats();
    }

    fn toggle_lab(&mut self, toggle: LabToggle) {
        self.lab.toggle(toggle);
        self.refresh_cpu_render_stats();
    }

    fn orbit_drag(&mut self, dx: f32, dy: f32) {
        if self.gizmo_dragging || self.tier3.is_dragging_gizmo() {
            return;
        }
        self.rig
            .orbit_by(-dx * ORBIT_SENSITIVITY, dy * ORBIT_SENSITIVITY);
    }

    fn pan_drag(&mut self, dx: f32, dy: f32, _viewport_w: f32, viewport_h: f32) {
        self.rig.pan_pixels(dx, dy, viewport_h);
    }

    fn zoom_wheel(&mut self, factor: f32) {
        self.rig.zoom_by(factor);
    }

    fn clear_hover(&mut self) {
        self.hovered_node = None;
        self.hovered_swatch = None;
        self.lab.clear_hover();
        self.tier2.clear_hover();
        self.tier3.clear_hover();
    }

    fn update_hover(&mut self, x: f32, y: f32, width: f32, height: f32) {
        if width <= 0.0 || height <= 0.0 {
            self.clear_hover();
            return;
        }
        self.viewport_size = [width, height];
        let cam = self.rig.camera(width / height);
        match self.scene {
            SceneKind::Sculpture => {
                let ray = cam.screen_ray(x, y, width, height);
                self.hovered_node = self
                    .relic
                    .pick_intact(&ray)
                    .map(|(idx, _)| self.relic.tiles()[idx].node);
                self.hovered_swatch = None;
            }
            SceneKind::Materials => {
                let (node, swatch) = self.gallery.pick_screen(&cam, x, y, width, height);
                self.hovered_node = node;
                self.hovered_swatch = swatch;
            }
            SceneKind::Tier1Lab => {
                let ray = cam.screen_ray(x, y, width, height);
                let hit = self.lab.update_hover(&ray);
                self.hovered_node = hit.map(|h| h.node);
                self.hovered_swatch = None;
            }
            SceneKind::Tier2Lab => {
                let ray = cam.screen_ray(x, y, width, height);
                let hit = self.tier2.update_hover(&ray);
                self.hovered_node = hit.map(|h| h.node);
                self.hovered_swatch = None;
            }
            SceneKind::Tier3Studio => {
                let ray = cam.screen_ray(x, y, width, height);
                self.hovered_node = self.tier3.update_hover(&ray, &cam);
                self.hovered_swatch = None;
            }
            SceneKind::Tier4Arena => {
                let ray = cam.screen_ray(x, y, width, height);
                self.hovered_node = self.tier4.scene.pick(&ray).map(|h| h.tag);
                self.hovered_swatch = None;
            }
        }
    }

    fn click_at(&mut self, x: f32, y: f32, width: f32, height: f32) -> usize {
        if width <= 0.0 || height <= 0.0 {
            return 0;
        }
        self.viewport_size = [width, height];
        let cam = self.rig.camera(width / height);
        match self.scene {
            SceneKind::Sculpture => {
                let ray = cam.screen_ray(x, y, width, height);
                if let Some((tile_idx, hit_pt)) = self.relic.pick_intact(&ray) {
                    let taken = self.relic.shatter_around(tile_idx, hit_pt, SHATTER_BITE);
                    self.hovered_node = None;
                    return taken;
                }
                0
            }
            SceneKind::Materials => {
                let (_, swatch) = self.gallery.pick_screen(&cam, x, y, width, height);
                if let Some(idx) = swatch {
                    self.focus_swatch(idx);
                    1
                } else if self.gallery.focused.is_some() {
                    self.reset_camera();
                    0
                } else {
                    0
                }
            }
            SceneKind::Tier1Lab => {
                let ray = cam.screen_ray(x, y, width, height);
                let hit = self.lab.record_click(&ray);
                self.hovered_node = hit.map(|h| h.node);
                usize::from(hit.is_some())
            }
            SceneKind::Tier2Lab => {
                let ray = cam.screen_ray(x, y, width, height);
                let hit = self.tier2.record_click(&ray);
                self.hovered_node = hit.map(|h| h.node);
                usize::from(hit.is_some())
            }
            SceneKind::Tier3Studio => {
                let ray = cam.screen_ray(x, y, width, height);
                let picked = self.tier3.select_at_ray(&ray, &cam);
                usize::from(picked.is_some())
            }
            SceneKind::Tier4Arena => {
                let ray = cam.screen_ray(x, y, width, height);
                let _ = self.tier4.fire_cannon(ray);
                self.refresh_cpu_render_stats();
                1
            }
        }
    }

    fn step(&mut self, raw_dt: f32) {
        self.frame_stats.record_frame(raw_dt);
        let dt = raw_dt.clamp(0.0, 0.1);
        self.time += dt;
        if self.auto_orbit && !self.gizmo_dragging {
            self.rig.orbit_by(dt * 0.36, 0.0);
        }
        self.rig.step(dt);
        let cam = self.rig.camera(self.aspect());
        self.relic.step(dt, self.hovered_node, self.time);
        self.gallery.step(dt, self.hovered_swatch, true, self.time);
        self.lab.step(dt, self.time);
        self.tier2.step(dt, self.time);
        self.tier3.step(dt, self.time, &cam);
        if self.scene == SceneKind::Tier4Arena {
            self.tier4.step(dt);
        }
    }

    fn status_pill_label(&self) -> String {
        let fps = self.frame_stats.smoothed_fps();
        let ms = self.frame_stats.frame_ms();
        match self.scene {
            SceneKind::Tier2Lab => {
                let tm = if self.postfx_enabled {
                    tone_mapping_label(self.postfx_config.tone_mapping)
                } else {
                    "LDR"
                };
                format!(
                    "{fps:.0} FPS · {ms:.2} ms · {tm} · {} culled · {} LODs",
                    self.render_stats.culled_meshes, self.render_stats.active_lods,
                )
            }
            SceneKind::Tier3Studio => format!(
                "{fps:.0} FPS · {ms:.2} ms · {} · {} shadows",
                self.tier3.env_preset().label(),
                self.render_stats.shadow_tiles,
            ),
            SceneKind::Tier4Arena => format!(
                "{fps:.0} FPS · {ms:.2} ms · {} bodies · {} pts",
                self.tier4.body_count(),
                format_particle_count(self.render_stats.particles as usize),
            ),
            _ => {
                let (lights, particles) = match self.scene {
                    SceneKind::Tier1Lab => {
                        (self.lab.light_count() as u32, self.lab.particle_count())
                    }
                    _ => (
                        self.render_stats.active_lights,
                        self.render_stats.particles as usize,
                    ),
                };
                format!(
                    "{fps:.0} FPS · {ms:.2} ms · {lights} lights · {} particles",
                    format_particle_count(particles),
                )
            }
        }
    }

    fn is_moving(&self) -> bool {
        self.auto_orbit
            || !self.rig.yaw.is_settled(1e-4)
            || !self.rig.pitch.is_settled(1e-4)
            || !self.rig.distance.is_settled(1e-4)
            || !self.rig.focus.is_settled(1e-4)
            || matches!(
                self.scene,
                SceneKind::Materials
                    | SceneKind::Tier1Lab
                    | SceneKind::Tier2Lab
                    | SceneKind::Tier3Studio
                    | SceneKind::Tier4Arena
            )
            || self.relic.is_animating()
    }
}

fn ui_color(hex: u32, a: f32) -> Color {
    let [r, g, b] = hex_rgb(hex);
    Color {
        r: srgb_decode(r),
        g: srgb_decode(g),
        b: srgb_decode(b),
        a,
    }
}

const fn font_style(size: f32, weight: f32) -> TextStyle {
    TextStyle::new(size, weight)
}

fn glass_shadow() -> Shadow {
    Shadow {
        y: 8.0,
        blur: 24.0,
        color: ui_color(0x000000, 0.55),
        ..Shadow::default()
    }
}

fn keycap_pill(shortcut: &str, active: bool) -> El {
    let fill = if active {
        ui_color(0xffcb52, 0.22)
    } else {
        ui_color(0xffffff, 0.08)
    };
    let ink = if active {
        ui_color(0xffe69c, 1.0)
    } else {
        ui_color(0x9ca5b5, 0.92)
    };
    row()
        .px(5.0)
        .py(1.5)
        .radius(4.0)
        .fill(fill)
        .border(
            1.0,
            if active {
                ui_color(0xffcb52, 0.40)
            } else {
                ui_color(0xffffff, 0.11)
            },
        )
        .child(text(shortcut).font(font_style(9.8, 600.0)).color(ink))
}

fn dock_action(
    key: &str,
    label: &str,
    shortcut: &str,
    active: bool,
    on_click: impl Fn(&mut AppState) + 'static,
) -> El {
    let fill = if active {
        ui_color(0xffcb52, 0.18)
    } else {
        Color::TRANSPARENT
    };
    let border = if active {
        ui_color(0xffcb52, 0.55)
    } else {
        Color::TRANSPARENT
    };
    let ink = if active {
        ui_color(0xffe8a3, 1.0)
    } else {
        ui_color(0xedf0f5, 0.94)
    };
    row()
        .key(key)
        .role("button")
        .label(format!("{label} ({shortcut})"))
        .px(11.0)
        .py(6.0)
        .gap(6.5)
        .center_y()
        .radius(999.0)
        .fill(fill)
        .border(1.0, border)
        .hover_fill(if active {
            ui_color(0xffcb52, 0.26)
        } else {
            ui_color(0xffffff, 0.07)
        })
        .cursor(Cursor::Pointer)
        .on_press(on_click)
        .child(text(label).font(font_style(12.0, 540.0)).color(ink))
        .child(keycap_pill(shortcut, active))
}

fn scene_segment(
    key: &str,
    label: &str,
    shortcut: &str,
    active: bool,
    on_click: impl Fn(&mut AppState) + 'static,
) -> El {
    let fill = if active {
        ui_color(0xffcb52, 0.19)
    } else {
        Color::TRANSPARENT
    };
    let border = if active {
        ui_color(0xffcb52, 0.58)
    } else {
        Color::TRANSPARENT
    };
    let ink = if active {
        ui_color(0xffe8a3, 1.0)
    } else {
        ui_color(0xb0b8c6, 0.90)
    };
    row()
        .key(key)
        .role("button")
        .label(format!("{label} ({shortcut})"))
        .px(9.5)
        .py(4.8)
        .gap(5.0)
        .center_y()
        .radius(999.0)
        .fill(fill)
        .border(1.0, border)
        .hover_fill(if active {
            ui_color(0xffcb52, 0.26)
        } else {
            ui_color(0xffffff, 0.06)
        })
        .cursor(Cursor::Pointer)
        .on_press(on_click)
        .child(text(label).font(font_style(11.5, 580.0)).color(ink))
        .child(keycap_pill(shortcut, active))
}

/// Generic 60–120fps click-and-drag Rune slider track with custom `[0.0, 1.0]` thumb fraction.
fn slider_widget(
    key: &str,
    label: &str,
    value_label: String,
    unit_t: f32,
    track_w: f32,
    on_fraction: impl Fn(&mut AppState, f32) + 'static,
) -> El {
    let t = unit_t.clamp(0.0, 1.0);
    let fill_w = (track_w * t).max(3.0);
    let knob_x = (track_w * t - 6.5).clamp(0.0, track_w - 13.0);

    let fg = ui_color(0xedf0f5, 0.94);
    let gold = ui_color(0xffcb52, 1.0);
    let gold_text = ui_color(0xffe69c, 0.96);

    col()
        .w_full()
        .gap(3.0)
        .child(
            row()
                .w_full()
                .center_y()
                .child(
                    text(label)
                        .font(font_style(11.0, 540.0))
                        .color(fg)
                        .grow(1.0),
                )
                .child(
                    text(value_label.clone())
                        .font(font_style(11.0, 620.0))
                        .color(gold_text),
                ),
        )
        .child(
            el().key(key)
                .role("slider")
                .label(format!("{label}: {value_label}"))
                .w(track_w)
                .h(18.0)
                .cursor(Cursor::Pointer)
                .on_drag(move |s: &mut AppState, d: &mut Drag, _tx: &mut Tx| {
                    if matches!(d.phase, Phase::Down | Phase::Move | Phase::Up) && d.w > 1.0 {
                        let frac = (d.x / d.w).clamp(0.0, 1.0);
                        on_fraction(s, frac);
                    }
                })
                .child(
                    el().absolute(0.0, 6.5)
                        .w(track_w)
                        .h(5.0)
                        .radius(2.5)
                        .fill(ui_color(0xffffff, 0.11)),
                )
                .child(
                    el().absolute(0.0, 6.5)
                        .w(fill_w)
                        .h(5.0)
                        .radius(2.5)
                        .fill(gold),
                )
                .child(
                    el().absolute(knob_x, 2.5)
                        .size(13.0, 13.0)
                        .radius(6.5)
                        .fill(ui_color(0xfff4d2, 1.0))
                        .border(2.0, gold),
                ),
        )
}

fn pbr_slider(key: &str, label: &str, value: f32, min: f32, max: f32, param: PbrParam) -> El {
    let t = ((value - min) / (max - min).max(1e-5)).clamp(0.0, 1.0);
    slider_widget(
        key,
        label,
        format!("{value:.2}"),
        t,
        SLIDER_TRACK_W,
        move |s: &mut AppState, unit_t| {
            s.gallery.set_param(param, unit_t);
        },
    )
}

/// Blocks pointer hover, click/drag, and scroll-wheel events on floating 2D HUD
/// panels so pointer interaction never falls through to the 3D viewport underneath.
fn occlude_3d(panel: El) -> El {
    panel
        .on_pointer_move_local(|s: &mut AppState, _p, _tx| s.clear_hover())
        .on_drag(|_s: &mut AppState, _d: &mut Drag, _tx: &mut Tx| {})
        .on_wheel_handler(WheelHandler::new(|_s: &mut AppState, _ev, _| true))
}

fn build_materials_studio_card(s: &AppState) -> El {
    let glass_border = ui_color(0xffe8af, 0.18);
    let subtle_border = ui_color(0xffffff, 0.10);
    let fg = ui_color(0xf5f7fa, 1.0);
    let fg_muted = ui_color(0x98a1b2, 0.92);

    let sel_idx = s.gallery.selected.min(s.gallery.swatches.len() - 1);
    let active_sw = &s.gallery.swatches[sel_idx];
    let live = active_sw.live_material;
    let modified = active_sw.is_modified();

    let mut preset_rows = Vec::with_capacity(3);
    for pair in [0_usize, 2, 4] {
        let mut r = row().w_full().gap(6.0);
        for offset in 0..2 {
            let idx = pair + offset;
            let sw = &s.gallery.swatches[idx];
            let selected = sel_idx == idx;
            let dirty = sw.is_modified();
            r = r.child(
                row()
                    .key(format!("swatch-{idx}"))
                    .role("button")
                    .label(sw.name)
                    .grow(1.0)
                    .w(0.0)
                    .px(8.5)
                    .py(6.5)
                    .gap(6.5)
                    .center_y()
                    .radius(8.0)
                    .fill(if selected {
                        ui_color(0xffcb52, 0.17)
                    } else {
                        ui_color(0xffffff, 0.035)
                    })
                    .border(
                        1.0,
                        if selected {
                            ui_color(0xffcb52, 0.62)
                        } else {
                            ui_color(0xffffff, 0.08)
                        },
                    )
                    .hover_fill(ui_color(0xffffff, 0.08))
                    .cursor(Cursor::Pointer)
                    .on_press(move |s: &mut AppState| s.focus_swatch(idx))
                    .child(
                        el().size(11.0, 11.0)
                            .radius(5.5)
                            .fill(ui_color(sw.active_chip_hex, 1.0))
                            .border(1.0, ui_color(0xffffff, 0.30)),
                    )
                    .child(
                        text(sw.short_name)
                            .font(font_style(11.0, if selected { 620.0 } else { 500.0 }))
                            .color(if selected {
                                ui_color(0xffe8a3, 1.0)
                            } else {
                                fg
                            })
                            .grow(1.0),
                    )
                    .child(if dirty {
                        el().size(5.0, 5.0)
                            .radius(2.5)
                            .fill(ui_color(0xffcb52, 0.95))
                    } else {
                        el()
                    }),
            );
        }
        preset_rows.push(r);
    }

    let tint_dots: Vec<El> = ALBEDO_TINTS
        .iter()
        .enumerate()
        .map(|(ti, &(tname, hex))| {
            let active = active_sw.active_chip_hex == hex;
            el().key(format!("tint-{ti}"))
                .role("button")
                .label(format!("Albedo tint: {tname}"))
                .size(24.0, 24.0)
                .radius(12.0)
                .fill(ui_color(hex, 1.0))
                .border(
                    if active { 2.0 } else { 1.0 },
                    if active {
                        ui_color(0xfff6d6, 1.0)
                    } else {
                        ui_color(0xffffff, 0.25)
                    },
                )
                .cursor(Cursor::Pointer)
                .on_press(move |s: &mut AppState| s.gallery.set_albedo_tint(hex))
        })
        .collect();

    let header_actions = row()
        .w_full()
        .center_y()
        .gap(6.0)
        .child(
            col()
                .grow(1.0)
                .gap(1.5)
                .child(
                    text(active_sw.name)
                        .font(font_style(13.0, 660.0))
                        .color(ui_color(0xffe69c, 1.0)),
                )
                .child(
                    text(if modified {
                        "Custom Cook-Torrance GGX values"
                    } else {
                        "Factory StandardMaterial preset"
                    })
                    .font(font_style(10.0, 440.0))
                    .color(fg_muted),
                ),
        )
        .child(
            row()
                .key("btn-reset-preset")
                .role("button")
                .label("Reset Preset")
                .px(9.0)
                .py(4.5)
                .radius(6.0)
                .fill(if modified {
                    ui_color(0xffcb52, 0.16)
                } else {
                    ui_color(0xffffff, 0.05)
                })
                .border(
                    1.0,
                    if modified {
                        ui_color(0xffcb52, 0.52)
                    } else {
                        subtle_border
                    },
                )
                .hover_fill(ui_color(0xffcb52, 0.24))
                .cursor(Cursor::Pointer)
                .on_press(|s: &mut AppState| s.gallery.reset_selected_preset())
                .child(
                    text("Reset Preset")
                        .font(font_style(10.5, 580.0))
                        .color(if modified {
                            ui_color(0xffe8a3, 1.0)
                        } else {
                            fg_muted
                        }),
                ),
        );

    occlude_3d(
        col()
            .key("materials-floating-card")
            .w(SLIDER_TRACK_W + 28.0)
            .px(14.0)
            .py(10.5)
            .gap(7.5)
            .radius(15.0)
            .fill(ui_color(0x090b10, 0.84))
            .border(1.0, glass_border)
            .box_shadow(glass_shadow())
            .child(
                row()
                    .w_full()
                    .center_y()
                    .child(
                        text("PBR Material Studio")
                            .font(font_style(11.5, 680.0))
                            .color(fg)
                            .grow(1.0),
                    )
                    .child(if s.gallery.focused.is_some() {
                        row()
                            .key("btn-all-spheres")
                            .role("button")
                            .label("All 6 Spheres")
                            .px(8.0)
                            .py(3.0)
                            .radius(999.0)
                            .fill(ui_color(0xffffff, 0.07))
                            .border(1.0, subtle_border)
                            .hover_fill(ui_color(0xffffff, 0.13))
                            .cursor(Cursor::Pointer)
                            .on_press(|s: &mut AppState| s.reset_camera())
                            .child(
                                text("All 6 Spheres")
                                    .font(font_style(10.0, 540.0))
                                    .color(fg_muted),
                            )
                    } else {
                        text("Click sphere to zoom")
                            .font(font_style(10.0, 420.0))
                            .color(fg_muted)
                    }),
            )
            .child(col().w_full().gap(5.5).children(preset_rows))
            .child(el().w_full().h(1.0).fill(subtle_border))
            .child(header_actions)
            .child(
                col()
                    .w_full()
                    .gap(5.0)
                    .child(
                        text("Albedo Tint")
                            .font(font_style(10.5, 540.0))
                            .color(fg_muted),
                    )
                    .child(row().w_full().gap(8.0).center_y().children(tint_dots)),
            )
            .child(
                col()
                    .w_full()
                    .gap(6.0)
                    .child(pbr_slider(
                        "slider-metallic",
                        "Metallic",
                        live.metallic,
                        0.0,
                        1.0,
                        PbrParam::Metallic,
                    ))
                    .child(pbr_slider(
                        "slider-roughness",
                        "Roughness",
                        live.roughness,
                        0.04,
                        1.0,
                        PbrParam::Roughness,
                    ))
                    .child(pbr_slider(
                        "slider-rim",
                        "Rim Fresnel",
                        live.rim,
                        0.0,
                        1.0,
                        PbrParam::Rim,
                    ))
                    .child(pbr_slider(
                        "slider-emissive",
                        "Emissive Glow",
                        live.emissive,
                        0.0,
                        2.0,
                        PbrParam::Emissive,
                    )),
            ),
    )
}

fn fmt_vec2(v: Vec2) -> String {
    format!("({:.3}, {:.3})", v.x, v.y)
}

fn fmt_vec3(v: Vec3) -> String {
    format!("({:.2}, {:.2}, {:.2})", v.x, v.y, v.z)
}

fn inspector_row(key: &str, label: &str, value: String, accent: bool) -> El {
    row()
        .w_full()
        .center_y()
        .gap(6.0)
        .child(
            row().w(62.0).child(
                text(label)
                    .font(font_style(10.0, 500.0))
                    .color(ui_color(0x98a1b2, 0.92)),
            ),
        )
        .child(
            text(value)
                .key(key)
                .font(font_style(11.0, 620.0))
                .color(if accent {
                    ui_color(0xffe69c, 1.0)
                } else {
                    ui_color(0xf5f7fa, 1.0)
                })
                .grow(1.0),
        )
}

fn lab_toggle(key: &str, label: &str, detail: &str, on: bool, toggle: LabToggle) -> El {
    let knob_x = if on { 16.0 } else { 2.0 };
    row()
        .key(key)
        .role("button")
        .label(format!("{label}: {}", if on { "on" } else { "off" }))
        .w_full()
        .px(8.5)
        .py(3.2)
        .gap(8.0)
        .center_y()
        .radius(8.0)
        .fill(if on {
            ui_color(0xffcb52, 0.10)
        } else {
            ui_color(0xffffff, 0.03)
        })
        .border(
            1.0,
            if on {
                ui_color(0xffcb52, 0.42)
            } else {
                ui_color(0xffffff, 0.08)
            },
        )
        .hover_fill(ui_color(0xffffff, 0.08))
        .cursor(Cursor::Pointer)
        .on_press(move |s: &mut AppState| s.toggle_lab(toggle))
        .child(
            col()
                .grow(1.0)
                .gap(0.5)
                .child(text(label).font(font_style(11.0, 600.0)).color(if on {
                    ui_color(0xffe8a3, 1.0)
                } else {
                    ui_color(0xedf0f5, 0.94)
                }))
                .child(
                    text(detail)
                        .font(font_style(9.2, 440.0))
                        .color(ui_color(0x98a1b2, 0.90)),
                ),
        )
        .child(
            el().w(30.0)
                .h(16.0)
                .radius(8.0)
                .fill(if on {
                    ui_color(0xffcb52, 0.85)
                } else {
                    ui_color(0xffffff, 0.14)
                })
                .child(
                    el().absolute(knob_x, 2.0)
                        .size(12.0, 12.0)
                        .radius(6.0)
                        .fill(ui_color(0xfff8e6, 1.0)),
                ),
        )
}

/// Floating glass Raycast Inspector + Live Stress Sliders + Tier 1 render toggles (Scene 3).
fn build_tier1_lab_card(s: &AppState) -> El {
    const LAB_TRACK_W: f32 = 264.0;

    let lab = &s.lab;
    let subtle_border = ui_color(0xffffff, 0.10);
    let fg = ui_color(0xf5f7fa, 1.0);
    let fg_muted = ui_color(0x98a1b2, 0.92);

    let active_hit: Option<LabPickInfo> = lab.hovered().or_else(|| lab.last_clicked());
    let probed = lab.hovered_probed() || lab.last_click_probed();
    let mode = if lab.hovered_probed() {
        "Hover"
    } else if lab.last_click_probed() {
        "Click"
    } else {
        "Idle"
    };

    let dash = || String::from("—");
    let rows: Vec<El> = match active_hit {
        Some(r) => vec![
            inspector_row("inspector-mesh", "Mesh", r.name.to_string(), true),
            inspector_row(
                "inspector-face",
                "Face",
                r.face_index
                    .map_or_else(|| String::from("analytic"), |f| format!("#{f}")),
                false,
            ),
            inspector_row("inspector-uv", "UV", fmt_vec2(r.uv), false),
            inspector_row("inspector-normal", "Normal", fmt_vec3(r.normal), false),
            inspector_row("inspector-point", "Point", fmt_vec3(r.point), false),
            inspector_row(
                "inspector-distance",
                "Distance",
                format!("{:.2}", r.distance),
                false,
            ),
        ],
        None if probed => vec![
            inspector_row(
                "inspector-mesh",
                "Mesh",
                String::from("Background (miss)"),
                false,
            ),
            inspector_row("inspector-face", "Face", dash(), false),
            inspector_row("inspector-uv", "UV", dash(), false),
            inspector_row("inspector-normal", "Normal", dash(), false),
        ],
        None => vec![
            text("Hover or click a sculpture to raycast its exact triangle.")
                .font(font_style(10.2, 440.0))
                .color(fg_muted),
        ],
    };
    let last_click = match (lab.last_clicked(), lab.last_click_probed()) {
        (Some(p), _) => match p.face_index {
            Some(f) => format!("Last click: {} · face #{f}", p.name),
            None => format!("Last click: {}", p.name),
        },
        (None, true) => String::from("Last click: Background (miss)"),
        (None, false) => String::from("Last click: —"),
    };

    let light_count = lab.light_count();
    let light_frac = (light_count as f32 / MAX_LAB_LIGHTS as f32).clamp(0.0, 1.0);
    let lights_slider = slider_widget(
        "slider-lights",
        "Lights",
        light_count.to_string(),
        light_frac,
        LAB_TRACK_W,
        |s: &mut AppState, frac| {
            let count = (frac * MAX_LAB_LIGHTS as f32).round() as usize;
            s.set_lab_lights(count);
        },
    );

    let particle_count = lab.particle_count();
    let particle_frac = slider_frac_from_particles(particle_count);
    let particles_slider = slider_widget(
        "slider-particles",
        "Particles",
        format_particle_count(particle_count),
        particle_frac,
        LAB_TRACK_W,
        |s: &mut AppState, frac| {
            let count = particles_from_slider_frac(frac);
            s.set_lab_particles(count);
        },
    );

    occlude_3d(
        col()
            .key("lab-inspector-card")
            .w(LAB_TRACK_W + 28.0)
            .px(14.0)
            .py(9.5)
            .gap(5.0)
            .radius(15.0)
            .fill(ui_color(0x090b10, 0.84))
            .border(1.0, ui_color(0xffe8af, 0.18))
            .box_shadow(glass_shadow())
            .child(
                row()
                    .w_full()
                    .center_y()
                    .child(
                        text("Raycast Inspector")
                            .font(font_style(11.5, 680.0))
                            .color(fg)
                            .grow(1.0),
                    )
                    .child(
                        row()
                            .px(7.0)
                            .py(2.0)
                            .radius(999.0)
                            .fill(ui_color(0xffcb52, 0.14))
                            .border(1.0, ui_color(0xffcb52, 0.40))
                            .child(
                                text(mode)
                                    .font(font_style(9.5, 620.0))
                                    .color(ui_color(0xffe69c, 1.0)),
                            ),
                    ),
            )
            .child(col().w_full().gap(2.0).children(rows))
            .child(
                text(last_click)
                    .key("inspector-last-click")
                    .font(font_style(9.8, 460.0))
                    .color(fg_muted),
            )
            .child(el().w_full().h(1.0).fill(subtle_border))
            .child(
                row()
                    .w_full()
                    .center_y()
                    .child(
                        text("GPU Stress Engine")
                            .font(font_style(10.2, 580.0))
                            .color(fg_muted)
                            .grow(1.0),
                    )
                    .child(
                        text("0..128 lights · 0..250k pts")
                            .font(font_style(9.2, 460.0))
                            .color(ui_color(0x7c8698, 0.90)),
                    ),
            )
            .child(
                col()
                    .w_full()
                    .gap(4.0)
                    .child(lights_slider)
                    .child(particles_slider),
            )
            .child(el().w_full().h(1.0).fill(subtle_border))
            .child(
                text("Render Toggles")
                    .font(font_style(10.2, 580.0))
                    .color(fg_muted),
            )
            .child(
                col().w_full().gap(3.2).children(
                    [
                        (
                            "lab-toggle-shadows",
                            "Shadows",
                            "PCF directional + spot shadow atlas",
                            LabToggle::Shadows,
                        ),
                        (
                            "lab-toggle-wireframe",
                            "Wireframe",
                            "LineSegments edges + wireframe material",
                            LabToggle::Wireframe,
                        ),
                        (
                            "lab-toggle-glass",
                            "Glass / Shader",
                            "Glass domes + animated WGSL plasma",
                            LabToggle::GlassShader,
                        ),
                        (
                            "lab-toggle-particles",
                            "Particles",
                            "Additive Points galaxy + glow Sprites",
                            LabToggle::Particles,
                        ),
                    ]
                    .map(|(key, label, detail, t)| {
                        lab_toggle(key, label, detail, lab.toggle_state(t), t)
                    }),
                ),
            ),
    )
}

fn postfx_toggle_row(
    key: &str,
    label: &str,
    detail: &str,
    on: bool,
    on_click: impl Fn(&mut AppState) + 'static,
) -> El {
    let knob_x = if on { 16.0 } else { 2.0 };
    row()
        .key(key)
        .role("button")
        .label(format!("{label}: {}", if on { "on" } else { "off" }))
        .w_full()
        .px(8.5)
        .py(3.5)
        .gap(8.0)
        .center_y()
        .radius(8.0)
        .fill(if on {
            ui_color(0xffcb52, 0.10)
        } else {
            ui_color(0xffffff, 0.03)
        })
        .border(
            1.0,
            if on {
                ui_color(0xffcb52, 0.42)
            } else {
                ui_color(0xffffff, 0.08)
            },
        )
        .hover_fill(ui_color(0xffffff, 0.08))
        .cursor(Cursor::Pointer)
        .on_press(on_click)
        .child(
            col()
                .grow(1.0)
                .gap(0.5)
                .child(text(label).font(font_style(10.8, 600.0)).color(if on {
                    ui_color(0xffe8a3, 1.0)
                } else {
                    ui_color(0xedf0f5, 0.94)
                }))
                .child(
                    text(detail)
                        .font(font_style(9.0, 440.0))
                        .color(ui_color(0x98a1b2, 0.90)),
                ),
        )
        .child(
            el().w(30.0)
                .h(16.0)
                .radius(8.0)
                .fill(if on {
                    ui_color(0xffcb52, 0.85)
                } else {
                    ui_color(0xffffff, 0.14)
                })
                .child(
                    el().absolute(knob_x, 2.0)
                        .size(12.0, 12.0)
                        .radius(6.0)
                        .fill(ui_color(0xfff8e6, 1.0)),
                ),
        )
}

fn seg_pill(
    key: &str,
    label: &str,
    active: bool,
    on_click: impl Fn(&mut AppState) + 'static,
) -> El {
    row()
        .key(key)
        .role("button")
        .label(label)
        .grow(1.0)
        .w(0.0)
        .py(4.5)
        .center()
        .radius(7.0)
        .fill(if active {
            ui_color(0xffcb52, 0.20)
        } else {
            ui_color(0xffffff, 0.04)
        })
        .border(
            1.0,
            if active {
                ui_color(0xffcb52, 0.62)
            } else {
                ui_color(0xffffff, 0.09)
            },
        )
        .hover_fill(ui_color(0xffffff, 0.09))
        .cursor(Cursor::Pointer)
        .on_press(on_click)
        .child(
            text(label)
                .font(font_style(10.3, if active { 640.0 } else { 510.0 }))
                .color(if active {
                    ui_color(0xffe8a3, 1.0)
                } else {
                    ui_color(0xd8dee9, 0.92)
                }),
        )
}

fn tone_map_pill(key: &str, label: &str, active: bool, target: ToneMapping) -> El {
    seg_pill(key, label, active, move |s: &mut AppState| {
        s.set_tone_mapping(target);
    })
}

/// Floating obsidian-glass PostFX & Animation Studio + Raycast Inspector card (Scene 4).
fn build_tier2_lab_card(s: &AppState) -> El {
    const T2_TRACK_W: f32 = 264.0;

    let cfg = s.postfx_config;
    let enabled = s.postfx_enabled;
    let subtle_border = ui_color(0xffffff, 0.10);
    let fg = ui_color(0xf5f7fa, 1.0);
    let fg_muted = ui_color(0x98a1b2, 0.92);

    let ev_frac = ((cfg.exposure - MIN_TIER2_EXPOSURE)
        / (MAX_TIER2_EXPOSURE - MIN_TIER2_EXPOSURE).max(1e-5))
    .clamp(0.0, 1.0);
    let exposure_slider = slider_widget(
        "slider-exposure",
        "Exposure",
        format!("{:.2} EV", cfg.exposure),
        ev_frac,
        T2_TRACK_W,
        |s: &mut AppState, frac| s.set_exposure_frac(frac),
    );

    let bloom_frac = (cfg.bloom.intensity / 1.20).clamp(0.0, 1.0);
    let bloom_slider = slider_widget(
        "slider-bloom",
        "Bloom Intensity",
        format!("{:.2}", cfg.bloom.intensity),
        bloom_frac,
        T2_TRACK_W,
        |s: &mut AppState, frac| s.set_bloom_intensity_frac(frac),
    );

    let tm = cfg.tone_mapping;
    let tm_row = row()
        .w_full()
        .gap(5.0)
        .child(tone_map_pill(
            "tm-aces",
            "ACES",
            enabled && tm == ToneMapping::Aces,
            ToneMapping::Aces,
        ))
        .child(tone_map_pill(
            "tm-agx",
            "AgX",
            enabled && tm == ToneMapping::AgX,
            ToneMapping::AgX,
        ))
        .child(tone_map_pill(
            "tm-reinhard",
            "Reinhard",
            enabled && tm == ToneMapping::Reinhard,
            ToneMapping::Reinhard,
        ))
        .child(tone_map_pill(
            "tm-none",
            "None",
            enabled && tm == ToneMapping::None,
            ToneMapping::None,
        ));

    let active_hit: Option<LabPickInfo> = s.tier2.hovered().or_else(|| s.tier2.last_clicked());
    let hit_rows: Vec<El> = match active_hit {
        Some(r) => vec![
            inspector_row("inspector-mesh", "Mesh", r.name.to_string(), true),
            inspector_row(
                "inspector-face",
                "Face",
                r.face_index.map_or_else(
                    || String::from("analytic"),
                    |f| format!("#{f} · UV ({:.2}, {:.2})", r.uv.x, r.uv.y),
                ),
                false,
            ),
            inspector_row("inspector-normal", "Normal", fmt_vec3(r.normal), false),
        ],
        None => vec![
            text("Hover or click GLB rig, OBJ crystal, Morph orb, LOD, or SAH BVH torus.")
                .font(font_style(9.8, 440.0))
                .color(fg_muted),
        ],
    };

    occlude_3d(
        col()
            .key("tier2-studio-card")
            .w(T2_TRACK_W + 28.0)
            .px(14.0)
            .py(10.5)
            .gap(6.0)
            .radius(15.0)
            .fill(ui_color(0x090b10, 0.86))
            .border(1.0, ui_color(0xffe8af, 0.20))
            .box_shadow(glass_shadow())
            .child(
                row()
                    .w_full()
                    .center_y()
                    .child(
                        text("PostFX & Animation Studio")
                            .font(font_style(11.5, 680.0))
                            .color(fg)
                            .grow(1.0),
                    )
                    .child(
                        row()
                            .key("t2-toggle-postfx")
                            .role("button")
                            .label("Toggle HDR EffectComposer")
                            .px(7.5)
                            .py(2.0)
                            .radius(999.0)
                            .fill(if enabled {
                                ui_color(0x34d399, 0.16)
                            } else {
                                ui_color(0xffffff, 0.07)
                            })
                            .border(
                                1.0,
                                if enabled {
                                    ui_color(0x34d399, 0.55)
                                } else {
                                    subtle_border
                                },
                            )
                            .cursor(Cursor::Pointer)
                            .on_press(|s: &mut AppState| s.toggle_postfx())
                            .child(
                                text(if enabled { "HDR ON" } else { "HDR OFF" })
                                    .font(font_style(9.5, 640.0))
                                    .color(if enabled {
                                        ui_color(0x6ee7b7, 1.0)
                                    } else {
                                        fg_muted
                                    }),
                            ),
                    ),
            )
            .child(
                col()
                    .w_full()
                    .gap(3.5)
                    .child(
                        row()
                            .w_full()
                            .center_y()
                            .child(
                                text("Tone Mapping")
                                    .font(font_style(10.0, 560.0))
                                    .color(fg_muted)
                                    .grow(1.0),
                            )
                            .child(keycap_pill("T", false)),
                    )
                    .child(tm_row),
            )
            .child(
                col()
                    .w_full()
                    .gap(4.5)
                    .child(exposure_slider)
                    .child(bloom_slider),
            )
            .child(
                col()
                    .w_full()
                    .gap(3.5)
                    .child(postfx_toggle_row(
                        "t2-toggle-bloom",
                        "HDR Bloom",
                        "5-mip Jimenez dual-filter halo [B]",
                        enabled && cfg.bloom.enabled,
                        |s: &mut AppState| s.toggle_bloom(),
                    ))
                    .child(postfx_toggle_row(
                        "t2-toggle-ssao",
                        "SSAO",
                        "Depth-reconstructed bilateral AO [O]",
                        enabled && cfg.ssao.enabled,
                        |s: &mut AppState| s.toggle_ssao(),
                    ))
                    .child(postfx_toggle_row(
                        "t2-toggle-fxaa",
                        "FXAA 3.11",
                        "Perceptual luma anti-aliasing [F]",
                        enabled && cfg.fxaa,
                        |s: &mut AppState| s.toggle_fxaa(),
                    )),
            )
            .child(el().w_full().h(1.0).fill(subtle_border))
            .child(
                row()
                    .w_full()
                    .center_y()
                    .gap(6.0)
                    .child(
                        col()
                            .grow(1.0)
                            .gap(1.0)
                            .child(
                                text(format!("GLB Rig · {}", s.tier2.active_clip_name()))
                                    .key("tier2-active-clip")
                                    .font(font_style(11.0, 640.0))
                                    .color(ui_color(0xffe69c, 1.0)),
                            )
                            .child(
                                text("4-bone SkinnedMesh + Morph + OBJ")
                                    .font(font_style(9.2, 440.0))
                                    .color(fg_muted),
                            ),
                    )
                    .child(
                        row()
                            .key("btn-crossfade")
                            .role("button")
                            .label("Crossfade Clip (C)")
                            .px(9.5)
                            .py(5.0)
                            .gap(5.5)
                            .center_y()
                            .radius(7.5)
                            .fill(ui_color(0xffcb52, 0.18))
                            .border(1.0, ui_color(0xffcb52, 0.56))
                            .hover_fill(ui_color(0xffcb52, 0.27))
                            .cursor(Cursor::Pointer)
                            .on_press(|s: &mut AppState| s.crossfade_tier2())
                            .child(
                                text("Crossfade Clip")
                                    .font(font_style(10.5, 620.0))
                                    .color(ui_color(0xffe8a3, 1.0)),
                            )
                            .child(keycap_pill("C", true)),
                    ),
            )
            .child(el().w_full().h(1.0).fill(subtle_border))
            .child(col().w_full().gap(2.5).children(hit_rows)),
    )
}

/// Floating obsidian-glass IBL, PhysicalMaterial, 3D TransformControls & Selection Outline card (Scene 5).
fn build_tier3_studio_card(s: &AppState) -> El {
    const T3_TRACK_W: f32 = 264.0;

    let t3 = &s.tier3;
    let subtle_border = ui_color(0xffffff, 0.10);
    let fg = ui_color(0xf5f7fa, 1.0);
    let fg_muted = ui_color(0x98a1b2, 0.92);

    let preset = t3.env_preset();
    let env_row = row()
        .w_full()
        .gap(5.0)
        .child(seg_pill(
            "t3-env-sunset",
            "Sunset",
            preset == Tier3EnvPreset::SunsetSky,
            |s: &mut AppState| s.tier3.set_env_preset(Tier3EnvPreset::SunsetSky),
        ))
        .child(seg_pill(
            "t3-env-softbox",
            "Softbox .hdr",
            preset == Tier3EnvPreset::StudioSoftbox,
            |s: &mut AppState| s.tier3.set_env_preset(Tier3EnvPreset::StudioSoftbox),
        ))
        .child(seg_pill(
            "t3-env-nebula",
            "Nebula",
            preset == Tier3EnvPreset::NebulaStudio,
            |s: &mut AppState| s.tier3.set_env_preset(Tier3EnvPreset::NebulaStudio),
        ));

    let blur = t3.skybox_blur();
    let blur_slider = slider_widget(
        "slider-skybox-blur",
        "Skybox Blur",
        format!("{blur:.2}"),
        blur,
        T3_TRACK_W,
        |s: &mut AppState, frac| s.tier3.set_skybox_blur(frac),
    );

    let gmode = t3.gizmo_mode();
    let gspace = t3.gizmo_space();
    let space_label = match gspace {
        GizmoSpace::World => "World",
        GizmoSpace::Local => "Local",
    };
    let gizmo_row = row()
        .w_full()
        .gap(4.5)
        .child(seg_pill(
            "t3-gizmo-translate",
            "Move",
            gmode == GizmoMode::Translate,
            |s: &mut AppState| {
                s.tier3.set_gizmo_mode(GizmoMode::Translate);
                let cam = s.rig.camera(s.aspect());
                s.tier3.sync_overlays(&cam);
            },
        ))
        .child(seg_pill(
            "t3-gizmo-rotate",
            "Rotate",
            gmode == GizmoMode::Rotate,
            |s: &mut AppState| {
                s.tier3.set_gizmo_mode(GizmoMode::Rotate);
                let cam = s.rig.camera(s.aspect());
                s.tier3.sync_overlays(&cam);
            },
        ))
        .child(seg_pill(
            "t3-gizmo-scale",
            "Scale",
            gmode == GizmoMode::Scale,
            |s: &mut AppState| {
                s.tier3.set_gizmo_mode(GizmoMode::Scale);
                let cam = s.rig.camera(s.aspect());
                s.tier3.sync_overlays(&cam);
            },
        ))
        .child(seg_pill(
            "t3-gizmo-space",
            space_label,
            gspace == GizmoSpace::Local,
            |s: &mut AppState| {
                let _ = s.tier3.toggle_gizmo_space();
                let cam = s.rig.camera(s.aspect());
                s.tier3.sync_overlays(&cam);
            },
        ));

    let hero_summary = match t3.selected_hero() {
        Some(idx) => {
            let h = &t3.heroes()[idx];
            col()
                .w_full()
                .gap(1.5)
                .child(
                    row()
                        .w_full()
                        .center_y()
                        .gap(6.0)
                        .child(
                            text(h.name)
                                .key("t3-selected-name")
                                .font(font_style(11.2, 660.0))
                                .color(ui_color(0xffe69c, 1.0))
                                .grow(1.0),
                        )
                        .child(
                            row()
                                .px(6.5)
                                .py(1.5)
                                .radius(999.0)
                                .fill(ui_color(0xffcb52, 0.14))
                                .border(1.0, ui_color(0xffcb52, 0.42))
                                .child(
                                    text(h.badge)
                                        .font(font_style(9.2, 620.0))
                                        .color(ui_color(0xffe8a3, 1.0)),
                                ),
                        ),
                )
                .child(
                    text(h.summary)
                        .key("t3-selected-summary")
                        .font(font_style(9.1, 440.0))
                        .color(fg_muted),
                )
        }
        None => col().w_full().child(
            text("Click any 3D hero sculpture or 2D anchor badge to select & attach gizmo.")
                .key("t3-selected-name")
                .font(font_style(9.5, 450.0))
                .color(fg_muted),
        ),
    };

    let hdr_ok = t3.hdr_roundtrip_verified();

    occlude_3d(
        col()
            .key("tier3-studio-card")
            .w(T3_TRACK_W + 28.0)
            .px(14.0)
            .py(9.5)
            .gap(5.5)
            .radius(15.0)
            .fill(ui_color(0x090b10, 0.86))
            .border(1.0, ui_color(0xffe8af, 0.20))
            .box_shadow(glass_shadow())
            .child(
                row()
                    .w_full()
                    .center_y()
                    .child(
                        text("IBL & Physical PBR Studio")
                            .font(font_style(11.5, 680.0))
                            .color(fg)
                            .grow(1.0),
                    )
                    .child(
                        row()
                            .key("t3-hdr-badge")
                            .px(7.0)
                            .py(2.0)
                            .radius(999.0)
                            .fill(ui_color(if hdr_ok { 0x34d399 } else { 0xfb7185 }, 0.16))
                            .border(
                                1.0,
                                ui_color(if hdr_ok { 0x34d399 } else { 0xfb7185 }, 0.50),
                            )
                            .child(
                                text(if hdr_ok { ".hdr RGBE ✓" } else { ".hdr ERR" })
                                    .font(font_style(9.2, 640.0))
                                    .color(ui_color(0x6ee7b7, 1.0)),
                            ),
                    ),
            )
            .child(
                col()
                    .w_full()
                    .gap(3.5)
                    .child(
                        row()
                            .w_full()
                            .center_y()
                            .child(
                                text("HDR Environment & CSM/Point Shadows")
                                    .font(font_style(9.8, 550.0))
                                    .color(fg_muted)
                                    .grow(1.0),
                            )
                            .child(keycap_pill("I", false)),
                    )
                    .child(env_row),
            )
            .child(blur_slider)
            .child(
                col()
                    .w_full()
                    .gap(3.5)
                    .child(
                        row()
                            .w_full()
                            .center_y()
                            .child(
                                text("3D TransformControls Gizmo")
                                    .font(font_style(9.8, 550.0))
                                    .color(fg_muted)
                                    .grow(1.0),
                            )
                            .child(keycap_pill("M / L", false)),
                    )
                    .child(gizmo_row),
            )
            .child(
                col()
                    .w_full()
                    .gap(3.2)
                    .child(postfx_toggle_row(
                        "t3-toggle-outline",
                        "Gold Selection Outline",
                        "2.5px silhouette mask + occluded halo",
                        s.postfx_enabled && t3.outline_enabled(),
                        |s: &mut AppState| {
                            s.postfx_enabled = true;
                            let next = !s.tier3.outline_enabled();
                            s.tier3.set_outline_enabled(next);
                        },
                    ))
                    .child(postfx_toggle_row(
                        "t3-toggle-anchors",
                        "2D Viewport Anchor Pins",
                        "project_node_anchor + occlusion dim",
                        t3.show_anchors(),
                        |s: &mut AppState| {
                            let next = !s.tier3.show_anchors();
                            s.tier3.set_show_anchors(next);
                        },
                    ))
                    .child(postfx_toggle_row(
                        "t3-toggle-helpers",
                        "Debug Wireframe Helpers",
                        "BoxHelper + LightHelper + BvhHelper [H]",
                        t3.show_helpers(),
                        |s: &mut AppState| {
                            let next = !s.tier3.show_helpers();
                            s.tier3.set_show_helpers(next);
                            let cam = s.rig.camera(s.aspect());
                            s.tier3.sync_overlays(&cam);
                        },
                    )),
            )
            .child(el().w_full().h(1.0).fill(subtle_border))
            .child(hero_summary),
    )
}

fn build_tier3_anchor_overlay(s: &AppState) -> El {
    let [vw, vh] = s.viewport_size;
    let cam = s.rig.camera(s.aspect());
    let pins = s.tier3.project_anchors(&cam, vw, vh);

    // Keep pins clear of the top bar (`y < 58`), bottom dock (`y > vh - 64`), and right-hand
    // floating card (`x > vw - 332`).
    let right_limit = (vw - 332.0).max(240.0);
    let bottom_limit = (vh - 64.0).max(120.0);

    let mut children = Vec::with_capacity(pins.len());
    for pin in pins {
        let [sx, sy] = pin.screen;
        if sx < 16.0 || sx > right_limit || sy < 58.0 || sy > bottom_limit {
            continue;
        }
        let key_str = match pin.hero_index {
            Some(idx) => format!("anchor-pin-{idx}"),
            None => String::from("anchor-pin-backstage"),
        };

        let fill_alpha = if pin.occluded {
            0.38
        } else if pin.selected {
            0.88
        } else {
            0.76
        };
        let border_col = if pin.occluded {
            ui_color(0xffffff, 0.12)
        } else if pin.selected {
            ui_color(0xffcb52, 0.72)
        } else {
            ui_color(0xffe8af, 0.24)
        };
        let dot_col = if pin.occluded {
            ui_color(0x64748b, 0.55)
        } else if pin.selected {
            ui_color(0xffcb52, 1.0)
        } else {
            ui_color(0x38bdf8, 0.95)
        };
        let title_col = if pin.occluded {
            ui_color(0x94a3b8, 0.52)
        } else if pin.selected {
            ui_color(0xffe8a3, 1.0)
        } else {
            ui_color(0xf1f5f9, 0.94)
        };
        let badge_col = if pin.occluded {
            ui_color(0x94a3b8, 0.45)
        } else {
            ui_color(0xffcb52, 0.90)
        };

        let left = (sx - 62.0).clamp(14.0, (right_limit - 128.0).max(14.0));
        let top = (sy - 12.0).clamp(58.0, (bottom_limit - 24.0).max(58.0));

        let mut pill = row()
            .key(key_str)
            .absolute(left, top)
            .px(8.0)
            .py(3.5)
            .gap(5.5)
            .center_y()
            .radius(999.0)
            .fill(ui_color(0x080a10, fill_alpha))
            .border(1.0, border_col)
            .child(el().size(5.5, 5.5).radius(2.75).fill(dot_col))
            .child(
                text(pin.label)
                    .font(font_style(10.0, if pin.selected { 650.0 } else { 540.0 }))
                    .color(title_col),
            )
            .child(
                text(pin.badge)
                    .font(font_style(8.8, 600.0))
                    .color(badge_col),
            );

        if let Some(hero_idx) = pin.hero_index {
            pill = occlude_3d(
                pill.role("button")
                    .label(format!("Select {} ({})", pin.label, pin.badge))
                    .cursor(Cursor::Pointer)
                    .hover_fill(ui_color(0x141926, 0.92))
                    .on_press(move |s: &mut AppState| s.select_tier3_hero(hero_idx)),
            );
        }

        children.push(pill);
    }

    el().key("tier3-anchor-layer")
        .absolute(0.0, 0.0)
        .w_full()
        .h_full()
        .children(children)
}

fn stat_chip(key: &str, label: &str, value: String) -> El {
    col()
        .grow(1.0)
        .w(0.0)
        .px(6.0)
        .py(4.5)
        .gap(1.0)
        .center()
        .radius(8.0)
        .fill(ui_color(0xffffff, 0.04))
        .border(1.0, ui_color(0xffffff, 0.08))
        .child(
            text(value)
                .key(key)
                .font(font_style(11.5, 680.0))
                .color(ui_color(0xffe69c, 1.0)),
        )
        .child(
            text(label)
                .font(font_style(8.8, 480.0))
                .color(ui_color(0x98a1b2, 0.90)),
        )
}

/// Floating obsidian-glass Rigid-Body Physics & 1.05M Zero-Copy Compute Arena card (Scene 6).
fn build_tier4_arena_card(s: &AppState) -> El {
    const T4_TRACK_W: f32 = 264.0;

    let t4 = &s.tier4;
    let subtle_border = ui_color(0xffffff, 0.10);
    let fg = ui_color(0xf5f7fa, 1.0);
    let fg_muted = ui_color(0x98a1b2, 0.92);

    let p_count = t4.compute_particle_count();
    let p_frac = slider_frac_from_compute_particles(p_count);
    let compute_particles_slider = slider_widget(
        "slider-compute-particles",
        "Compute Particles",
        format_particle_count(p_count as usize),
        p_frac,
        T4_TRACK_W,
        |s: &mut AppState, frac| {
            let count = compute_particles_from_slider_frac(frac);
            s.tier4.set_compute_particle_count(count);
            if count > 0 && !s.tier4.compute_particles_enabled() {
                s.tier4.set_compute_particles_enabled(true);
            }
            s.refresh_cpu_render_stats();
        },
    );

    let wind = t4.wind_strength();
    let wind_frac = (wind / 2.5).clamp(0.0, 1.0);
    let wind_slider = slider_widget(
        "slider-cloth-wind",
        "Cloth Wind Speed",
        format!("{wind:.2}x"),
        wind_frac,
        T4_TRACK_W,
        |s: &mut AppState, frac| {
            s.tier4.set_wind_strength(frac * 2.5);
        },
    );

    let telemetry_row = row()
        .w_full()
        .gap(5.0)
        .child(stat_chip(
            "t4-bodies",
            "Bodies",
            t4.body_count().to_string(),
        ))
        .child(stat_chip(
            "t4-contacts",
            "Contacts",
            t4.active_contact_count().to_string(),
        ))
        .child(stat_chip(
            "t4-joints",
            "Joints",
            t4.joint_count().to_string(),
        ))
        .child(stat_chip("t4-shots", "Shots", t4.shots_fired().to_string()));

    let actions_row = row()
        .w_full()
        .gap(6.0)
        .child(
            row()
                .key("btn-fire-cannon")
                .role("button")
                .label("Fire Cannon (Space)")
                .grow(1.0)
                .w(0.0)
                .px(8.0)
                .py(5.5)
                .gap(5.5)
                .center()
                .radius(8.0)
                .fill(ui_color(0xffcb52, 0.20))
                .border(1.0, ui_color(0xffcb52, 0.58))
                .hover_fill(ui_color(0xffcb52, 0.28))
                .cursor(Cursor::Pointer)
                .on_press(|s: &mut AppState| s.fire_tier4_cannon())
                .child(
                    text("Fire Cannon")
                        .font(font_style(10.5, 640.0))
                        .color(ui_color(0xffe8a3, 1.0)),
                )
                .child(keycap_pill("Space", true)),
        )
        .child(
            row()
                .key("btn-reset-arena")
                .role("button")
                .label("Reset Arena (R)")
                .px(10.0)
                .py(5.5)
                .gap(5.0)
                .center()
                .radius(8.0)
                .fill(ui_color(0xffffff, 0.05))
                .border(1.0, subtle_border)
                .hover_fill(ui_color(0xffffff, 0.10))
                .cursor(Cursor::Pointer)
                .on_press(|s: &mut AppState| s.reset_tier4_arena())
                .child(text("Reset").font(font_style(10.5, 580.0)).color(fg))
                .child(keycap_pill("R", false)),
        );

    occlude_3d(
        col()
            .key("tier4-arena-card")
            .w(T4_TRACK_W + 28.0)
            .px(14.0)
            .py(9.5)
            .gap(5.5)
            .radius(15.0)
            .fill(ui_color(0x090b10, 0.86))
            .border(1.0, ui_color(0xffe8af, 0.20))
            .box_shadow(glass_shadow())
            .child(
                row()
                    .w_full()
                    .center_y()
                    .child(
                        text("Physics & 1M Compute Arena")
                            .font(font_style(11.5, 680.0))
                            .color(fg)
                            .grow(1.0),
                    )
                    .child(
                        row()
                            .px(7.0)
                            .py(2.0)
                            .radius(999.0)
                            .fill(ui_color(0x38bdf8, 0.16))
                            .border(1.0, ui_color(0x38bdf8, 0.48))
                            .child(
                                text("Zero-Copy")
                                    .font(font_style(9.2, 640.0))
                                    .color(ui_color(0x7dd3fc, 1.0)),
                            ),
                    ),
            )
            .child(telemetry_row)
            .child(actions_row)
            .child(
                text("Click anywhere on cloth or towers to launch a cannonball.")
                    .font(font_style(9.2, 440.0))
                    .color(fg_muted),
            )
            .child(el().w_full().h(1.0).fill(subtle_border))
            .child(
                col()
                    .w_full()
                    .gap(4.0)
                    .child(compute_particles_slider)
                    .child(wind_slider),
            )
            .child(
                col()
                    .w_full()
                    .gap(3.2)
                    .child(postfx_toggle_row(
                        "t4-toggle-particles",
                        "1.05M Curl-Noise Particles",
                        "Zero-copy STORAGE|VERTEX compute [G]",
                        t4.compute_particles_enabled(),
                        |s: &mut AppState| {
                            let _ = s.tier4.toggle_compute_particles();
                            s.refresh_cpu_render_stats();
                        },
                    ))
                    .child(postfx_toggle_row(
                        "t4-toggle-cloth",
                        "48×32 GPU Spring Cloth",
                        "PBD fabric + PhysicsWorld CCD [C]",
                        t4.compute_cloth_enabled(),
                        |s: &mut AppState| {
                            let _ = s.tier4.toggle_compute_cloth();
                            s.refresh_cpu_render_stats();
                        },
                    )),
            ),
    )
}

fn perf_stat_row(key: &str, label: &str, value: String) -> El {
    row()
        .w_full()
        .center_y()
        .child(
            text(label)
                .font(font_style(10.0, 480.0))
                .color(ui_color(0x98a1b2, 0.94))
                .grow(1.0),
        )
        .child(
            text(value)
                .key(key)
                .font(font_style(10.5, 620.0))
                .color(ui_color(0xf5f7fa, 1.0)),
        )
}

/// Toggleable obsidian-glass performance overlay (`"perf-overlay-card"`) below `"perf-status-pill"`.
fn build_perf_overlay_card(s: &AppState) -> El {
    const SPARK_H: f32 = 20.0;
    const SPARK_CEIL_MS: f32 = 33.33;

    let snap = s.frame_stats.snapshot(s.render_stats);
    let rs = snap.render;
    let subtle_border = ui_color(0xffffff, 0.10);

    let bars: Vec<El> = s
        .frame_stats
        .recent_ms()
        .iter()
        .enumerate()
        .map(|(i, &ms)| {
            let norm = (ms / SPARK_CEIL_MS).clamp(0.0, 1.0);
            let bar_h = if ms <= 0.0 {
                2.0
            } else {
                (norm * SPARK_H).clamp(2.5, SPARK_H)
            };
            let color = if ms <= 0.0 {
                ui_color(0xffffff, 0.10)
            } else if ms <= 10.5 {
                ui_color(0x34d399, 0.92) // emerald (100-120+ FPS)
            } else if ms <= 18.0 {
                ui_color(0xffcb52, 0.92) // gold (~60 FPS)
            } else {
                ui_color(0xfb7185, 0.95) // coral (>18ms spike)
            };
            col()
                .key(format!("perf-spark-bar-{i}"))
                .w(3.4)
                .h(SPARK_H)
                .child(el().grow(1.0))
                .child(el().w(3.4).h(bar_h).radius(1.2).fill(color))
        })
        .collect();

    debug_assert_eq!(bars.len(), FRAME_HISTORY_LEN);

    occlude_3d(
        col()
            .key("perf-overlay-card")
            .w(292.0)
            .px(13.0)
            .py(7.5)
            .gap(4.0)
            .radius(14.0)
            .fill(ui_color(0x090b10, 0.88))
            .border(1.0, ui_color(0xffcb52, 0.36))
            .box_shadow(glass_shadow())
            .child(
                row()
                    .w_full()
                    .center_y()
                    .gap(6.0)
                    .child(
                        text(format!("{:.0} FPS", snap.smoothed_fps))
                            .key("perf-fps-value")
                            .font(font_style(12.5, 720.0))
                            .color(ui_color(0xffe69c, 1.0)),
                    )
                    .child(
                        text(format!(
                            "avg {:.2} ms · max {:.2} ms",
                            snap.avg_ms, snap.max_ms
                        ))
                        .key("perf-ms-summary")
                        .font(font_style(9.8, 500.0))
                        .color(ui_color(0xb0b8c6, 0.94))
                        .grow(1.0),
                    )
                    .child(keycap_pill("F3", true)),
            )
            .child(
                row()
                    .key("perf-sparkline")
                    .w_full()
                    .h(SPARK_H + 6.0)
                    .px(5.0)
                    .py(3.0)
                    .gap(1.0)
                    .radius(6.0)
                    .fill(ui_color(0xffffff, 0.04))
                    .border(1.0, subtle_border)
                    .children(bars),
            )
            .child(el().w_full().h(1.0).fill(subtle_border))
            .child(
                col()
                    .w_full()
                    .gap(1.2)
                    .child(perf_stat_row(
                        "perf-draws",
                        "Draws",
                        rs.draw_calls.to_string(),
                    ))
                    .child(perf_stat_row(
                        "perf-instances",
                        "Instances",
                        rs.instances.to_string(),
                    ))
                    .child(perf_stat_row(
                        "perf-culled",
                        "Culled Meshes",
                        rs.culled_meshes.to_string(),
                    ))
                    .child(perf_stat_row(
                        "perf-lods",
                        "Active LODs",
                        rs.active_lods.to_string(),
                    ))
                    .child(perf_stat_row(
                        "perf-triangles",
                        "Triangles",
                        format_compact_u64(rs.triangles),
                    ))
                    .child(perf_stat_row(
                        "perf-lights",
                        "Lights",
                        rs.active_lights.to_string(),
                    ))
                    .child(perf_stat_row(
                        "perf-shadows",
                        "Shadow Tiles",
                        rs.shadow_tiles.to_string(),
                    ))
                    .child(perf_stat_row(
                        "perf-prims",
                        "Particles / Sprites / Lines",
                        format!(
                            "{} / {} / {}",
                            format_particle_count(rs.particles as usize),
                            rs.sprites,
                            rs.lines
                        ),
                    ))
                    .child(perf_stat_row(
                        "perf-caches",
                        "Cached Batches / Textures",
                        format!("{} / {}", rs.cached_batches, rs.cached_textures),
                    )),
            ),
    )
}

pub fn view(s: &AppState, _cx: &mut Cx<AppState>) -> El {
    let bg = ui_color(s.scene.background_hex(), 1.0);
    let glass_bg = ui_color(0x0a0c10, 0.78);
    let glass_border = ui_color(0xffe8af, 0.16);
    let subtle_border = ui_color(0xffffff, 0.11);
    let fg = ui_color(0xf5f7fa, 1.0);
    let fg_muted = ui_color(0x98a1b2, 0.95);

    let viewport = rune::effect(RELIC_SLOT)
        .key(VIEWPORT_KEY)
        .w_full()
        .h_full()
        .cursor(if s.hovered_node.is_some() {
            Cursor::Pointer
        } else {
            Cursor::Grab
        })
        .on_pointer_move_local(|s: &mut AppState, p, _tx| {
            s.update_hover(p.x, p.y, p.w, p.h);
        })
        .on_drag(
            |s: &mut AppState, d: &mut Drag, _tx: &mut Tx| match d.phase {
                Phase::Down => {
                    s.last_drag = [0.0, 0.0];
                    s.gizmo_dragging = false;
                    if d.w > 1.0 && d.h > 1.0 {
                        s.viewport_size = [d.w, d.h];
                        if s.scene == SceneKind::Tier3Studio && !s.pan_mode {
                            let cam = s.rig.camera(d.w / d.h);
                            let ray = cam.screen_ray(d.x, d.y, d.w, d.h);
                            if s.tier3.begin_gizmo_drag(&ray, &cam) {
                                s.gizmo_dragging = true;
                            }
                        }
                    }
                }
                Phase::Move => {
                    let frame_dx = d.dx - s.last_drag[0];
                    let frame_dy = d.dy - s.last_drag[1];
                    s.last_drag = [d.dx, d.dy];

                    if s.gizmo_dragging {
                        if d.w > 1.0 && d.h > 1.0 {
                            let cam = s.rig.camera(d.w / d.h);
                            let ray = cam.screen_ray(d.x, d.y, d.w, d.h);
                            let _ = s.tier3.update_gizmo_drag(&ray, &cam);
                        }
                    } else if s.pan_mode {
                        s.pan_drag(frame_dx, frame_dy, d.w, d.h);
                    } else {
                        s.orbit_drag(frame_dx, frame_dy);
                    }
                }
                Phase::Up => {
                    if s.gizmo_dragging {
                        let _ = s.tier3.end_gizmo_drag();
                        s.gizmo_dragging = false;
                    } else if d.dx.hypot(d.dy) < CLICK_DRAG_THRESHOLD_PX && d.w > 1.0 && d.h > 1.0 {
                        s.click_at(d.x, d.y, d.w, d.h);
                    }
                }
            },
        )
        .on_wheel_handler(WheelHandler::new(|s: &mut AppState, ev, _| {
            let factor = (-ev.dy * 0.0018).exp();
            s.zoom_wheel(factor);
            true
        }));

    let shattered = s.relic.any_shattered();

    let brand_pill = row()
        .key("brand-pill")
        .px(12.0)
        .py(6.8)
        .gap(8.0)
        .center_y()
        .radius(999.0)
        .fill(glass_bg)
        .border(1.0, glass_border)
        .box_shadow(glass_shadow())
        .child(
            el().size(7.0, 7.0)
                .radius(3.5)
                .fill(ui_color(0xffcb52, 1.0)),
        )
        .child(
            text("RELIC × RUNE")
                .font(font_style(11.5, 700.0))
                .color(ui_color(0xffe69c, 1.0)),
        )
        .child(el().w(1.0).h(11.0).fill(subtle_border))
        .child(
            text("Zero-Copy 4× MSAA")
                .font(font_style(10.8, 450.0))
                .color(fg_muted),
        );

    let switcher_pill = row()
        .key("scene-switcher")
        .px(4.0)
        .py(3.8)
        .gap(2.5)
        .center_y()
        .radius(999.0)
        .fill(glass_bg)
        .border(1.0, glass_border)
        .box_shadow(glass_shadow())
        .child(scene_segment(
            "tab-sculpture",
            "Sculpture",
            "1",
            s.scene == SceneKind::Sculpture,
            |s: &mut AppState| s.set_scene(SceneKind::Sculpture),
        ))
        .child(scene_segment(
            "tab-materials",
            "Materials",
            "2",
            s.scene == SceneKind::Materials,
            |s: &mut AppState| s.set_scene(SceneKind::Materials),
        ))
        .child(scene_segment(
            "tab-tier1",
            "Raycast",
            "3",
            s.scene == SceneKind::Tier1Lab,
            |s: &mut AppState| s.set_scene(SceneKind::Tier1Lab),
        ))
        .child(scene_segment(
            "tab-tier2",
            "PostFX",
            "4",
            s.scene == SceneKind::Tier2Lab,
            |s: &mut AppState| s.set_scene(SceneKind::Tier2Lab),
        ))
        .child(scene_segment(
            "tab-tier3",
            "Studio",
            "5",
            s.scene == SceneKind::Tier3Studio,
            |s: &mut AppState| s.set_scene(SceneKind::Tier3Studio),
        ))
        .child(scene_segment(
            "tab-tier4",
            "Physics",
            "6",
            s.scene == SceneKind::Tier4Arena,
            |s: &mut AppState| s.set_scene(SceneKind::Tier4Arena),
        ));

    let status_dot_color = if s.show_perf_overlay {
        ui_color(0x34d399, 1.0)
    } else if s.scene == SceneKind::Sculpture && shattered {
        ui_color(0xff9a28, 1.0)
    } else {
        ui_color(0xffcb52, 1.0)
    };
    let status_label = s.status_pill_label();
    let status_pill = row()
        .key("perf-status-pill")
        .role("button")
        .label(format!("{status_label} (F3 performance overlay)"))
        .px(11.5)
        .py(6.8)
        .gap(7.0)
        .center_y()
        .radius(999.0)
        .fill(if s.show_perf_overlay {
            ui_color(0x161a24, 0.90)
        } else if s.scene == SceneKind::Sculpture && shattered {
            ui_color(0x1f1608, 0.86)
        } else {
            glass_bg
        })
        .border(
            1.0,
            if s.show_perf_overlay || (s.scene == SceneKind::Sculpture && shattered) {
                ui_color(0xffcb52, 0.55)
            } else {
                glass_border
            },
        )
        .hover_fill(ui_color(0xffffff, 0.08))
        .cursor(Cursor::Pointer)
        .box_shadow(glass_shadow())
        .on_press(|s: &mut AppState| s.show_perf_overlay = !s.show_perf_overlay)
        .child(el().size(6.5, 6.5).radius(3.25).fill(status_dot_color))
        .child(
            text(status_label)
                .key("perf-status-text")
                .font(font_style(10.8, 580.0))
                .color(if s.show_perf_overlay {
                    ui_color(0xffe69c, 1.0)
                } else {
                    fg
                }),
        );

    let top_bar = row()
        .w_full()
        .center_y()
        .child(row().grow(1.0).child(occlude_3d(brand_pill)))
        .child(occlude_3d(switcher_pill))
        .child(
            row()
                .grow(1.0)
                .child(el().grow(1.0))
                .child(occlude_3d(status_pill)),
        );

    let scene_card = match s.scene {
        SceneKind::Materials => Some(build_materials_studio_card(s)),
        SceneKind::Tier1Lab => Some(build_tier1_lab_card(s)),
        SceneKind::Tier2Lab => Some(build_tier2_lab_card(s)),
        SceneKind::Tier3Studio => Some(build_tier3_studio_card(s)),
        SceneKind::Tier4Arena => Some(build_tier4_arena_card(s)),
        SceneKind::Sculpture => None,
    };
    let middle_area = match (s.show_perf_overlay, scene_card) {
        (false, None) => el().w_full().grow(1.0),
        (false, Some(card)) => row()
            .w_full()
            .grow(1.0)
            .center_y()
            .child(el().grow(1.0))
            .child(card),
        (true, None) => row()
            .w_full()
            .grow(1.0)
            .py(8.0)
            .child(el().grow(1.0))
            .child(col().child(build_perf_overlay_card(s))),
        (true, Some(card)) => row()
            .w_full()
            .grow(1.0)
            .py(4.0)
            .center_y()
            .child(el().grow(1.0))
            .child(col().gap(6.0).child(build_perf_overlay_card(s)).child(card)),
    };

    let mut dock = row()
        .key("bottom-glass-dock")
        .px(7.0)
        .py(5.5)
        .gap(4.0)
        .center_y()
        .radius(999.0)
        .fill(glass_bg)
        .border(1.0, glass_border)
        .box_shadow(glass_shadow());

    match s.scene {
        SceneKind::Sculpture => {
            dock = dock
                .child(dock_action(
                    "btn-shatter",
                    "Shatter",
                    "X",
                    false,
                    |s: &mut AppState| s.trigger_shatter_all(),
                ))
                .child(dock_action(
                    "btn-rebuild",
                    "Rebuild",
                    "R",
                    shattered,
                    |s: &mut AppState| s.trigger_rebuild_or_wave(),
                ))
                .child(el().w(1.0).h(16.0).mx(2.0).fill(subtle_border));
        }
        SceneKind::Tier2Lab => {
            dock = dock
                .child(dock_action(
                    "btn-rebuild",
                    "Crossfade",
                    "C",
                    false,
                    |s: &mut AppState| s.crossfade_tier2(),
                ))
                .child(el().w(1.0).h(16.0).mx(2.0).fill(subtle_border));
        }
        SceneKind::Tier3Studio => {
            dock = dock
                .child(dock_action(
                    "btn-rebuild",
                    "Cycle HDR",
                    "I",
                    false,
                    |s: &mut AppState| {
                        let _ = s.tier3.cycle_env_preset();
                    },
                ))
                .child(el().w(1.0).h(16.0).mx(2.0).fill(subtle_border));
        }
        SceneKind::Tier4Arena => {
            dock = dock
                .child(dock_action(
                    "btn-rebuild",
                    "Cannon",
                    "Space",
                    false,
                    |s: &mut AppState| s.fire_tier4_cannon(),
                ))
                .child(el().w(1.0).h(16.0).mx(2.0).fill(subtle_border));
        }
        SceneKind::Materials | SceneKind::Tier1Lab => {
            dock = dock
                .child(dock_action(
                    "btn-rebuild",
                    "Pulse Wave",
                    "R",
                    false,
                    |s: &mut AppState| s.trigger_rebuild_or_wave(),
                ))
                .child(el().w(1.0).h(16.0).mx(2.0).fill(subtle_border));
        }
    }

    let turntable_shortcut = if s.scene == SceneKind::Tier4Arena {
        "U"
    } else {
        "Space"
    };
    dock = dock
        .child(dock_action(
            "btn-postfx",
            "PostFX",
            "V",
            s.postfx_enabled,
            |s: &mut AppState| s.toggle_postfx(),
        ))
        .child(dock_action(
            "btn-turntable",
            "Turntable",
            turntable_shortcut,
            s.auto_orbit,
            |s: &mut AppState| s.auto_orbit = !s.auto_orbit,
        ))
        .child(dock_action(
            "btn-pan",
            if s.pan_mode { "Pan" } else { "Orbit" },
            "P",
            s.pan_mode,
            |s: &mut AppState| s.pan_mode = !s.pan_mode,
        ))
        .child(dock_action(
            "btn-reset",
            "Reset",
            "0",
            false,
            |s: &mut AppState| s.reset_camera(),
        ));

    let anchor_layer = if s.scene == SceneKind::Tier3Studio {
        build_tier3_anchor_overlay(s)
    } else {
        el()
    };

    let hud_layer = col()
        .absolute(0.0, 0.0)
        .w_full()
        .h_full()
        .px(22.0)
        .py(18.0)
        .child(top_bar)
        .child(middle_area)
        .child(row().w_full().center().child(occlude_3d(dock)));

    el().key("app-root")
        .w_full()
        .h_full()
        .fill(bg)
        .child(viewport)
        .child(anchor_layer)
        .child(hud_layer)
}

pub fn on_key(s: &mut AppState, ev: &KeyEvent, _tx: &mut Tx) -> bool {
    let fine = ev.mods.shift;
    match &ev.key {
        Key::Function(3) => {
            s.show_perf_overlay = !s.show_perf_overlay;
            true
        }
        Key::Text(k) if k == "1" => {
            s.set_scene(SceneKind::Sculpture);
            true
        }
        Key::Text(k) if k == "2" => {
            s.set_scene(SceneKind::Materials);
            true
        }
        Key::Text(k) if k == "3" => {
            s.set_scene(SceneKind::Tier1Lab);
            true
        }
        Key::Text(k) if k == "4" => {
            s.set_scene(SceneKind::Tier2Lab);
            true
        }
        Key::Text(k) if k == "5" => {
            s.set_scene(SceneKind::Tier3Studio);
            true
        }
        Key::Text(k) if k == "6" => {
            s.set_scene(SceneKind::Tier4Arena);
            true
        }
        Key::Text(k) if k.eq_ignore_ascii_case("b") => {
            s.toggle_bloom();
            true
        }
        Key::Text(k) if k.eq_ignore_ascii_case("o") => {
            s.toggle_ssao();
            true
        }
        Key::Text(k) if k.eq_ignore_ascii_case("t") => {
            s.cycle_tone_mapping();
            true
        }
        Key::Text(k) if k.eq_ignore_ascii_case("f") => {
            s.toggle_fxaa();
            true
        }
        Key::Text(k) if k.eq_ignore_ascii_case("v") => {
            s.toggle_postfx();
            true
        }
        Key::Text(k) if k.eq_ignore_ascii_case("c") => {
            if s.scene == SceneKind::Tier4Arena {
                let _ = s.tier4.toggle_compute_cloth();
                s.refresh_cpu_render_stats();
            } else {
                s.crossfade_tier2();
            }
            true
        }
        Key::Text(k) if k.eq_ignore_ascii_case("g") && s.scene == SceneKind::Tier4Arena => {
            let _ = s.tier4.toggle_compute_particles();
            s.refresh_cpu_render_stats();
            true
        }
        Key::Text(k) if k.eq_ignore_ascii_case("m") && s.scene == SceneKind::Tier3Studio => {
            let next = next_gizmo_mode(s.tier3.gizmo_mode());
            s.tier3.set_gizmo_mode(next);
            let cam = s.rig.camera(s.aspect());
            s.tier3.sync_overlays(&cam);
            true
        }
        Key::Text(k) if k.eq_ignore_ascii_case("l") && s.scene == SceneKind::Tier3Studio => {
            let _ = s.tier3.toggle_gizmo_space();
            let cam = s.rig.camera(s.aspect());
            s.tier3.sync_overlays(&cam);
            true
        }
        Key::Text(k) if k.eq_ignore_ascii_case("h") && s.scene == SceneKind::Tier3Studio => {
            let next = !s.tier3.show_helpers();
            s.tier3.set_show_helpers(next);
            let cam = s.rig.camera(s.aspect());
            s.tier3.sync_overlays(&cam);
            true
        }
        Key::Text(k) if k.eq_ignore_ascii_case("i") && s.scene == SceneKind::Tier3Studio => {
            let _ = s.tier3.cycle_env_preset();
            true
        }
        Key::Text(k) if k.eq_ignore_ascii_case("x") => {
            s.trigger_shatter_all();
            true
        }
        Key::Text(k) if k.eq_ignore_ascii_case("r") => {
            s.trigger_rebuild_or_wave();
            true
        }
        Key::Text(k) if k.eq_ignore_ascii_case("p") => {
            s.pan_mode = !s.pan_mode;
            true
        }
        Key::Text(k) if k.eq_ignore_ascii_case("u") => {
            s.auto_orbit = !s.auto_orbit;
            true
        }
        Key::Text(k) if k.eq_ignore_ascii_case("w") => {
            if s.scene == SceneKind::Tier3Studio {
                s.tier3.set_gizmo_mode(GizmoMode::Translate);
                let cam = s.rig.camera(s.aspect());
                s.tier3.sync_overlays(&cam);
                true
            } else if s.scene == SceneKind::Tier1Lab {
                s.toggle_lab(LabToggle::Wireframe);
                true
            } else {
                false
            }
        }
        Key::Text(k) if k.eq_ignore_ascii_case("e") && s.scene == SceneKind::Tier3Studio => {
            s.tier3.set_gizmo_mode(GizmoMode::Rotate);
            let cam = s.rig.camera(s.aspect());
            s.tier3.sync_overlays(&cam);
            true
        }
        Key::Text(k) if k.eq_ignore_ascii_case("s") && s.scene == SceneKind::Tier3Studio => {
            s.tier3.set_gizmo_mode(GizmoMode::Scale);
            let cam = s.rig.camera(s.aspect());
            s.tier3.sync_overlays(&cam);
            true
        }
        Key::Text(k) if k == "[" || k == "{" => {
            match s.scene {
                SceneKind::Tier2Lab => s.step_exposure(false, fine),
                SceneKind::Tier3Studio => {
                    let step = if fine { 0.03 } else { 0.10 };
                    s.tier3
                        .set_skybox_blur((s.tier3.skybox_blur() - step).clamp(0.0, 1.0));
                }
                SceneKind::Tier4Arena => {
                    let step = if fine { 0.05 } else { 0.20 };
                    s.tier4
                        .set_wind_strength((s.tier4.wind_strength() - step).clamp(0.0, 2.5));
                }
                _ => {
                    s.set_scene(SceneKind::Tier1Lab);
                    let next = step_light_count(s.lab.light_count(), false, fine);
                    s.set_lab_lights(next);
                }
            }
            true
        }
        Key::Text(k) if k == "]" || k == "}" => {
            match s.scene {
                SceneKind::Tier2Lab => s.step_exposure(true, fine),
                SceneKind::Tier3Studio => {
                    let step = if fine { 0.03 } else { 0.10 };
                    s.tier3
                        .set_skybox_blur((s.tier3.skybox_blur() + step).clamp(0.0, 1.0));
                }
                SceneKind::Tier4Arena => {
                    let step = if fine { 0.05 } else { 0.20 };
                    s.tier4
                        .set_wind_strength((s.tier4.wind_strength() + step).clamp(0.0, 2.5));
                }
                _ => {
                    s.set_scene(SceneKind::Tier1Lab);
                    let next = step_light_count(s.lab.light_count(), true, fine);
                    s.set_lab_lights(next);
                }
            }
            true
        }
        Key::Text(k) if k == "-" || k == "_" => {
            if s.scene == SceneKind::Tier4Arena {
                let next =
                    step_compute_particle_count(s.tier4.compute_particle_count(), false, fine);
                s.tier4.set_compute_particle_count(next);
                s.refresh_cpu_render_stats();
            } else {
                s.set_scene(SceneKind::Tier1Lab);
                let next = step_particle_count(s.lab.particle_count(), false, fine);
                s.set_lab_particles(next);
            }
            true
        }
        Key::Text(k) if k == "=" || k == "+" => {
            if s.scene == SceneKind::Tier4Arena {
                let next =
                    step_compute_particle_count(s.tier4.compute_particle_count(), true, fine);
                s.tier4.set_compute_particle_count(next);
                s.refresh_cpu_render_stats();
            } else {
                s.set_scene(SceneKind::Tier1Lab);
                let next = step_particle_count(s.lab.particle_count(), true, fine);
                s.set_lab_particles(next);
            }
            true
        }
        Key::Text(k) if k == " " => {
            if s.scene == SceneKind::Tier4Arena {
                s.fire_tier4_cannon();
            } else {
                s.auto_orbit = !s.auto_orbit;
            }
            true
        }
        Key::Text(k) if k == "0" => {
            s.reset_camera();
            true
        }
        _ => false,
    }
}

#[derive(Default)]
struct RelicCompositor {
    device_key: Option<DeviceKey>,
    viewport: Option<EmbeddedViewport>,
    compute: Tier4ComputeGpu,
    active: bool,
}

impl Compositor<AppState> for RelicCompositor {
    fn features(&self) -> wgpu::Features {
        wgpu::Features::empty()
    }

    fn render(&mut self, f: &mut Frame<'_, AppState>) {
        if self.device_key != Some(f.device_key()) {
            self.device_key = Some(f.device_key());
            self.viewport = Some(EmbeddedViewport::new(f.device));
            self.compute.reset();
        }

        if let Some((rect, _)) = f.rt.presented(VIEWPORT_KEY)
            && rect[2] > 1.0
            && rect[3] > 1.0
        {
            f.rt.state.viewport_size = [rect[2], rect[3]];
        }

        let dt = f.dt as f32;
        f.rt.state.step(dt);
        self.active = f.rt.state.is_moving();

        if f.rt.state.tier4_needs_gpu_reset {
            f.rt.state.tier4_needs_gpu_reset = false;
            self.compute.reset();
        }

        let scale = f.rt.env.scale.max(1.0);
        let slot_px = f.rt.presented(VIEWPORT_KEY).map(|(rect, _)| {
            (
                ((rect[2] * scale).round() as u32).clamp(64, 3840),
                ((rect[3] * scale).round() as u32).clamp(64, 2160),
            )
        });

        let Some(viewport) = self.viewport.as_mut() else {
            return f.draw_ui();
        };

        if let Some((px_w, px_h)) = slot_px {
            let aspect = px_w as f32 / px_h.max(1) as f32;
            let camera = f.rt.state.rig.camera(aspect);
            if f.rt.state.scene == SceneKind::Tier3Studio {
                f.rt.state.tier3.sync_overlays(&camera);
            }
            viewport.set_post_processing(f.rt.state.active_postfx());

            let is_tier4 = f.rt.state.scene == SceneKind::Tier4Arena;
            if is_tier4 {
                let scene_formats = viewport.active_scene_formats();
                self.compute.prepare_and_step(
                    f.device,
                    f.queue,
                    f.encoder,
                    scene_formats,
                    &f.rt.state.tier4,
                    dt,
                );
            }

            let compute_ref = &self.compute;
            let queue_ref = f.queue;
            let tier4_ref = &f.rt.state.tier4;
            let active_scene = f.rt.state.active_scene();

            viewport.encode_frame_with_custom_draws(
                f.device,
                f.queue,
                f.encoder,
                active_scene,
                &camera,
                (px_w, px_h),
                f.format,
                |renderer, pass| {
                    if is_tier4 {
                        compute_ref.draw_into(queue_ref, renderer, pass, &camera, tier4_ref);
                    }
                },
            );
            f.rt.state.render_stats = snapshot_from_gpu_stats(viewport.stats());
        }

        let (device, queue, clear) = (f.device, f.queue, f.rt.clear_color());
        f.ui.set_fade_stops(f.rt.fade_stops());
        f.ui.prepare(device, queue, &mut f.rt.text.atlas, &f.rt.instances, f.size);
        f.ui.draw_with(f.encoder, f.target, clear, &mut |pass, site| {
            if site.mark != RELIC_SLOT {
                return;
            }
            let [x, y, w, h] = site.instance.rect;
            viewport.blit(
                queue,
                pass,
                [x - site.origin[0], y - site.origin[1], w, h],
                [site.size[0] as f32, site.size[1] as f32],
                site.format,
                site.srgb_blend,
            );
        });
    }

    fn release_gpu(&mut self) {
        self.device_key = None;
        self.viewport = None;
        self.compute.reset();
    }

    fn animating(&self) -> bool {
        self.active
    }
}

fn sync_startup_postfx(s: &mut AppState) {
    if let Some(postfx) = START_CONFIG.get().and_then(|c| c.postfx) {
        s.postfx_enabled = postfx;
    }
}

fn scene_sculpture(s: &mut AppState) {
    s.set_scene(SceneKind::Sculpture);
    sync_startup_postfx(s);
    s.rig.step(2.0);
    s.step(1.0 / 60.0);
}

fn scene_shattered(s: &mut AppState) {
    s.set_scene(SceneKind::Sculpture);
    sync_startup_postfx(s);
    s.rig.step(2.0);
    let p0 = s.relic.tiles()[42].home_pos;
    let p1 = s.relic.tiles()[186].home_pos;
    let _ = s.relic.shatter_around(42, p0, SHATTER_BITE);
    let _ = s.relic.shatter_around(186, p1, SHATTER_BITE);
    for _ in 0..14 {
        s.step(1.0 / 60.0);
    }
}

fn scene_materials(s: &mut AppState) {
    s.set_scene(SceneKind::Materials);
    sync_startup_postfx(s);
    s.rig.step(2.0);
    s.step(1.0 / 60.0);
}

fn scene_materials_custom(s: &mut AppState) {
    s.set_scene(SceneKind::Materials);
    sync_startup_postfx(s);
    s.focus_swatch(2);
    s.gallery.set_albedo_tint(0x2ec486);
    s.gallery.set_param(PbrParam::Metallic, 0.92);
    s.gallery.set_param(PbrParam::Roughness, 0.14);
    s.gallery.set_param(PbrParam::Rim, 0.68);
    s.gallery.set_param(PbrParam::Emissive, 0.08);
    for _ in 0..40 {
        s.step(1.0 / 60.0);
    }
}

/// Aims a ray from the current camera eye at `target` (exact, independent of viewport size).
fn eye_ray(s: &AppState, target: Vec3) -> Ray {
    let origin = s.rig.eye();
    Ray {
        origin,
        dir: (target - origin).normalize_or(Vec3::NEG_Z),
    }
}

fn scene_tier1(s: &mut AppState) {
    s.set_scene(SceneKind::Tier1Lab);
    sync_startup_postfx(s);
    let home = SceneKind::Tier1Lab.home_camera_with_hud(true);
    s.rig
        .snap_to(home.focus, home.yaw, home.pitch, home.distance);
    if s.frame_stats.frames() <= 2 {
        for _ in 0..60 {
            s.frame_stats.record_frame(1.0 / 120.0);
        }
    }
    s.step(1.0 / 120.0);
    let ray = eye_ray(s, s.lab.torus_ring_point());
    let readout = s.lab.pick(&ray);
    s.lab.pin_hit(readout);
    s.refresh_cpu_render_stats();
}

fn scene_tier1_wireframe(s: &mut AppState) {
    scene_tier1(s);
    s.toggle_lab(LabToggle::Wireframe);
}

fn scene_tier2(s: &mut AppState) {
    s.set_scene(SceneKind::Tier2Lab);
    sync_startup_postfx(s);
    let home = SceneKind::Tier2Lab.home_camera_with_hud(true);
    s.rig
        .snap_to(home.focus, home.yaw, home.pitch, home.distance);
    if s.frame_stats.frames() <= 2 {
        for _ in 0..60 {
            s.frame_stats.record_frame(1.0 / 120.0);
        }
    }
    s.step(1.0 / 120.0);
    let ray = eye_ray(s, s.tier2.bvh_knot_pick_point());
    let readout = s.tier2.pick(&ray);
    s.tier2.pin_hit(readout);
    s.refresh_cpu_render_stats();
}

fn scene_tier3(s: &mut AppState) {
    s.set_scene(SceneKind::Tier3Studio);
    sync_startup_postfx(s);
    let home = SceneKind::Tier3Studio.home_camera_with_hud(true);
    s.rig
        .snap_to(home.focus, home.yaw, home.pitch, home.distance);
    if s.frame_stats.frames() <= 2 {
        for _ in 0..60 {
            s.frame_stats.record_frame(1.0 / 120.0);
        }
    }
    s.step(1.0 / 120.0);
    let cam = s.rig.camera(s.aspect());
    s.tier3.sync_overlays(&cam);
    s.refresh_cpu_render_stats();
}

fn scene_tier4(s: &mut AppState) {
    s.set_scene(SceneKind::Tier4Arena);
    sync_startup_postfx(s);
    let home = SceneKind::Tier4Arena.home_camera_with_hud(true);
    s.rig
        .snap_to(home.focus, home.yaw, home.pitch, home.distance);
    // Only advance the rigid-body warmup once on initial snapshot entry so Rune's multi-pass
    // UI snapshot harness observes a crisp, dynamic mid-impact pose.
    if s.frame_stats.frames() <= 2 {
        for _ in 0..36 {
            s.tier4.step(1.0 / 60.0);
        }
        for _ in 0..60 {
            s.frame_stats.record_frame(1.0 / 120.0);
        }
    }
    s.refresh_cpu_render_stats();
}

fn initial_state() -> AppState {
    let mut s = AppState::default();
    if let Some(&cfg) = START_CONFIG.get() {
        s.apply_startup(cfg);
    }
    s
}

/// Parsed `rune-embed` command line. Flags it does not own pass through to Rune's tooling.
#[derive(Debug, PartialEq)]
struct CliArgs {
    snap: Option<PathBuf>,
    ui_snap: Option<String>,
    scene: Option<SceneKind>,
    lights: Option<usize>,
    particles: Option<usize>,
    postfx: Option<bool>,
    perf: bool,
    size: (u32, u32),
    passthrough: Vec<String>,
}

fn parse_size_arg(value: &str) -> Option<(u32, u32)> {
    let (w, h) = value.split_once(['x', 'X'])?;
    let (w, h) = (w.trim().parse::<u32>().ok()?, h.trim().parse::<u32>().ok()?);
    ((16..=8192).contains(&w) && (16..=8192).contains(&h)).then_some((w, h))
}

fn parse_bounded_usize(raw: &str, flag: &str, max: usize) -> Result<usize, String> {
    let cleaned = raw.trim().replace('_', "");
    let value = cleaned
        .parse::<usize>()
        .map_err(|_| format!("{flag} expects 0..={max}, got '{raw}'"))?;
    if value > max {
        return Err(format!("{flag} expects 0..={max}, got {value}"));
    }
    Ok(value)
}

fn parse_cli(argv: Vec<String>) -> Result<CliArgs, String> {
    let mut cli = CliArgs {
        snap: None,
        ui_snap: None,
        scene: None,
        lights: None,
        particles: None,
        postfx: None,
        perf: false,
        size: (1408, 768),
        passthrough: Vec::new(),
    };
    let mut it = argv.into_iter();
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--snap" => {
                let path = it.next().ok_or("--snap needs a PATH")?;
                cli.snap = Some(PathBuf::from(path));
            }
            "--ui-snap" => cli.ui_snap = Some(it.next().ok_or("--ui-snap needs a PATH")?),
            "--sculpture" | "--relic" => cli.scene = Some(SceneKind::Sculpture),
            "--materials" => cli.scene = Some(SceneKind::Materials),
            "--raycast" | "--tier1" => cli.scene = Some(SceneKind::Tier1Lab),
            "--animation" | "--tier2" => cli.scene = Some(SceneKind::Tier2Lab),
            "--studio" | "--tier3" => cli.scene = Some(SceneKind::Tier3Studio),
            "--physics" | "--arena" | "--tier4" => cli.scene = Some(SceneKind::Tier4Arena),
            "--postfx" => cli.postfx = Some(true),
            "--no-postfx" => cli.postfx = Some(false),
            "--lights" => {
                let value = it.next().ok_or("--lights needs 0..=128")?;
                cli.lights = Some(parse_bounded_usize(&value, "--lights", MAX_LAB_LIGHTS)?);
            }
            "--particles" => {
                let value = it.next().ok_or("--particles needs 0..=250000")?;
                cli.particles = Some(parse_bounded_usize(
                    &value,
                    "--particles",
                    MAX_LAB_PARTICLES,
                )?);
            }
            "--perf" => cli.perf = true,
            "--scene" => {
                let value = it.next().ok_or("--scene needs a value")?;
                match SceneKind::parse(&value) {
                    Some(kind) => cli.scene = Some(kind),
                    // Rune snapshot scenes such as `shattered` / `materials-custom`.
                    None => cli.passthrough.extend([arg, value]),
                }
            }
            "--size" => {
                let value = it.next().ok_or("--size needs WxH")?;
                cli.size = parse_size_arg(&value).ok_or_else(|| format!("bad --size {value}"))?;
                cli.passthrough.extend([arg, value]);
            }
            _ => cli.passthrough.push(arg),
        }
    }
    Ok(cli)
}

/// CRC-32 (IEEE) over the concatenation of `parts`, as required by PNG chunks.
fn crc32(parts: &[&[u8]]) -> u32 {
    let mut table = [0_u32; 256];
    for (n, slot) in table.iter_mut().enumerate() {
        let mut c = n as u32;
        for _ in 0..8 {
            c = if c & 1 == 1 {
                0xedb8_8320 ^ (c >> 1)
            } else {
                c >> 1
            };
        }
        *slot = c;
    }
    let mut crc = 0xffff_ffff_u32;
    for part in parts {
        for &byte in *part {
            crc = table[((crc ^ u32::from(byte)) & 0xff) as usize] ^ (crc >> 8);
        }
    }
    crc ^ 0xffff_ffff
}

/// Wraps `raw` in a zlib stream of uncompressed (stored) deflate blocks.
fn zlib_stored(raw: &[u8]) -> Vec<u8> {
    const BLOCK: usize = 65_535;
    let mut out = Vec::with_capacity(raw.len() + raw.len() / BLOCK * 5 + 16);
    out.extend_from_slice(&[0x78, 0x01]);
    if raw.is_empty() {
        out.extend_from_slice(&[1, 0, 0, 0xff, 0xff]);
    }
    let mut blocks = raw.chunks(BLOCK).peekable();
    while let Some(block) = blocks.next() {
        out.push(u8::from(blocks.peek().is_none()));
        let len = block.len() as u16;
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&(!len).to_le_bytes());
        out.extend_from_slice(block);
    }
    let (mut a, mut b) = (1_u32, 0_u32);
    for &byte in raw {
        a = (a + u32::from(byte)) % 65_521;
        b = (b + a) % 65_521;
    }
    out.extend_from_slice(&((b << 16) | a).to_be_bytes());
    out
}

/// Dependency-free 8-bit RGBA PNG encoder for `--snap` (tightly packed, top row first).
fn encode_png(width: u32, height: u32, rgba: &[u8]) -> Result<Vec<u8>, String> {
    let row = width as usize * 4;
    if row == 0 || rgba.len() != row * height as usize {
        return Err(format!(
            "expected {width}x{height} RGBA8 ({} bytes), got {}",
            row * height as usize,
            rgba.len()
        ));
    }
    let mut raw = Vec::with_capacity((row + 1) * height as usize);
    for line in rgba.chunks_exact(row) {
        raw.push(0);
        raw.extend_from_slice(line);
    }
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.extend_from_slice(&[8, 6, 0, 0, 0]);
    let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
    for (tag, data) in [
        (*b"IHDR", ihdr),
        (*b"IDAT", zlib_stored(&raw)),
        (*b"IEND", Vec::new()),
    ] {
        png.extend_from_slice(&(data.len() as u32).to_be_bytes());
        png.extend_from_slice(&tag);
        png.extend_from_slice(&data);
        png.extend_from_slice(&crc32(&[&tag, &data]).to_be_bytes());
    }
    Ok(png)
}

/// Renders the 3D viewport of `cfg` headlessly (no window) and writes it to `out` as PNG.
fn run_headless_snap(
    out: &Path,
    cfg: StartupConfig,
    size: (u32, u32),
) -> Result<(), Box<dyn Error>> {
    let gpu = GpuContext::headless_compute()?;
    let target = OffscreenTarget::new(&gpu.device, size.0, size.1, TargetFormats::default());
    let mut renderer = Renderer::new(&gpu.device, target.formats());
    let mut compute = Tier4ComputeGpu::default();

    let scene = cfg.scene.unwrap_or(SceneKind::Sculpture);
    let mut state = AppState {
        viewport_size: [size.0 as f32, size.1 as f32],
        ..AppState::default()
    };
    state.apply_startup(StartupConfig {
        scene: Some(scene),
        ..cfg
    });
    let mut composer = state.active_postfx().map(|postfx_cfg| {
        EffectComposer::with_config(
            &gpu.device,
            target.width(),
            target.height(),
            target.formats().samples,
            postfx_cfg,
        )
    });
    let scene_formats = composer
        .as_ref()
        .map_or_else(|| target.formats(), |c| c.hdr_target().formats());
    if state.scene == SceneKind::Tier4Arena {
        let mut init_enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("relic-rune-snap-compute-init"),
            });
        compute.prepare_and_step(
            &gpu.device,
            &gpu.queue,
            &mut init_enc,
            scene_formats,
            &state.tier4,
            0.0,
        );
        gpu.queue.submit([init_enc.finish()]);
    }
    for _ in 0..32 {
        state.step(1.0 / 60.0);
        if state.scene == SceneKind::Tier4Arena {
            let mut step_enc = gpu
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("relic-rune-snap-compute-step"),
                });
            compute.prepare_and_step(
                &gpu.device,
                &gpu.queue,
                &mut step_enc,
                scene_formats,
                &state.tier4,
                1.0 / 60.0,
            );
            gpu.queue.submit([step_enc.finish()]);
        }
    }

    let camera = state.rig.camera(target.aspect());
    if state.scene == SceneKind::Tier3Studio {
        state.tier3.sync_overlays(&camera);
    }
    let mut encoder = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("relic-rune-headless-snap"),
        });

    if state.scene == SceneKind::Tier4Arena {
        compute.prepare_and_step(
            &gpu.device,
            &gpu.queue,
            &mut encoder,
            scene_formats,
            &state.tier4,
            0.0,
        );
    }

    if let Some(composer) = &mut composer {
        renderer.encode_with_composer_and_custom_draws(
            composer,
            &gpu.device,
            &gpu.queue,
            &mut encoder,
            state.active_scene(),
            &camera,
            &target,
            |r, pass| {
                if state.scene == SceneKind::Tier4Arena {
                    compute.draw_into(&gpu.queue, r, pass, &camera, &state.tier4);
                }
            },
        );
    } else {
        renderer.encode_into_with_custom_draws(
            &gpu.device,
            &gpu.queue,
            &mut encoder,
            state.active_scene(),
            &camera,
            &target,
            |r, pass| {
                if state.scene == SceneKind::Tier4Arena {
                    compute.draw_into(&gpu.queue, r, pass, &camera, &state.tier4);
                }
            },
        );
    }
    gpu.queue.submit([encoder.finish()]);
    let rgba = target.read_rgba(&gpu.device, &gpu.queue)?;
    let png = encode_png(target.width(), target.height(), &rgba)?;
    if let Some(dir) = out.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir)?;
    }
    std::fs::write(out, png)?;
    println!(
        "wrote {} ({}x{}, scene={scene:?}, draws={}, particles={})",
        out.display(),
        target.width(),
        target.height(),
        renderer.stats().draw_calls,
        renderer.stats().particles,
    );
    Ok(())
}

fn main() {
    let cli = match parse_cli(std::env::args().skip(1).collect()) {
        Ok(cli) => cli,
        Err(e) => {
            eprintln!(
                "rune-embed: {e}\nusage: rune-embed [--snap PATH | --ui-snap PATH] [--scene sculpture|materials|raycast|postfx|studio|physics] [--sculpture] [--materials] [--raycast] [--animation] [--studio] [--physics|--arena] [--postfx|--no-postfx] [--lights 0..128] [--particles 0..250000] [--perf] [--size WxH]"
            );
            std::process::exit(2);
        }
    };

    let startup = StartupConfig {
        scene: cli.scene,
        lights: cli.lights,
        particles: cli.particles,
        postfx: cli.postfx,
        perf: cli.perf,
    };

    if let Some(out) = &cli.snap {
        if let Err(e) = run_headless_snap(out, startup, cli.size) {
            eprintln!("rune-embed: --snap failed: {e}");
            std::process::exit(1);
        }
        return;
    }

    let _ = START_CONFIG.set(startup);

    let mut rune_args = cli.passthrough;
    if let Some(path) = cli.ui_snap {
        if let Some(scene) = cli.scene {
            let name = match scene {
                SceneKind::Sculpture => "sculpture",
                SceneKind::Materials => "materials",
                SceneKind::Tier1Lab => "raycast",
                SceneKind::Tier2Lab => "postfx",
                SceneKind::Tier3Studio => "studio",
                SceneKind::Tier4Arena => "physics",
            };
            rune_args.extend(["--scene".to_string(), name.to_string()]);
        }
        rune_args.extend(["--snap".to_string(), path]);
    }

    let spec = AppSpec::<AppState> {
        on_key: Some(on_key),
        scenes: &[
            ("sculpture", scene_sculpture),
            ("shattered", scene_shattered),
            ("materials", scene_materials),
            ("materials-custom", scene_materials_custom),
            ("raycast", scene_tier1),
            ("raycast-wireframe", scene_tier1_wireframe),
            ("postfx", scene_tier2),
            ("animation", scene_tier2),
            ("studio", scene_tier3),
            ("physics", scene_tier4),
            ("arena", scene_tier4),
            ("tier1", scene_tier1),
            ("tier1-wireframe", scene_tier1_wireframe),
            ("tier2", scene_tier2),
            ("tier3", scene_tier3),
            ("tier4", scene_tier4),
        ],
        ..AppSpec::new(
            "Relic × Rune — Zero-Copy 3D Studio",
            (1408.0, 768.0),
            initial_state,
            view,
        )
    };
    App::new(spec)
        .args(rune_args)
        .compositor(RelicCompositor::default())
        .run();
}

#[cfg(test)]
mod tests {
    use super::*;
    use relic_example_scenes::{
        DEFAULT_COMPUTE_PARTICLES, DEFAULT_LAB_LIGHTS, DEFAULT_LAB_PARTICLES, LAB_TORUS_RADIUS,
        LAB_TORUS_TUBE,
    };
    use rune::{Env, Runtime};

    fn click(rt: &mut Runtime<AppState>, key: &str) {
        let (x, y) = rt
            .find(key)
            .unwrap_or_else(|| panic!("missing UI element {key}"));
        rt.pointer_down(x, y);
        rt.pointer_up(x, y);
        rt.frame(1.0 / 60.0);
    }

    #[test]
    fn sculpture_3d_click_shatters_24_ingots_shatter_all_rebuilds_and_drag_is_linear() {
        let env = Env {
            system_dark: true,
            scale: 2.0,
        };
        let mut rt = Runtime::new(AppState::default(), view, (1408.0, 768.0), env);
        rt.frame(0.0);

        let total = rt.state.relic.tile_count();
        assert_eq!(
            total, 492,
            "164 cells × 3 Z layers = 492 liquid-gold ingots"
        );
        assert_eq!(rt.state.relic.intact_count(), 492);
        assert!(
            rt.find("materials-floating-card").is_none(),
            "Scene 1 has full-bleed viewport with zero sidebar clutter"
        );

        let (rect, _) = rt.presented(VIEWPORT_KEY).expect("3D viewport laid out");
        let [rx, ry, rw, rh] = rect;
        assert!((rw - 1408.0).abs() < 1e-3 && (rh - 768.0).abs() < 1e-3);
        let cam = rt.state.rig.camera(rw / rh);
        let [lx, ly] = cam
            .project_to_screen(rt.state.relic.tiles()[0].home_pos, rw, rh)
            .expect("first gold ingot projects into 3D viewport");

        rt.pointer_down(rx + lx, ry + ly);
        rt.pointer_up(rx + lx, ry + ly);
        rt.frame(1.0 / 60.0);
        rt.state.step(0.12);
        rt.frame(1.0 / 60.0);

        assert_eq!(
            rt.state.relic.intact_count(),
            total - SHATTER_BITE,
            "3D raycast click shattered SHATTER_BITE (24) ingots"
        );

        click(&mut rt, "btn-shatter");
        assert_eq!(rt.state.relic.intact_count(), 0);

        click(&mut rt, "btn-rebuild");
        for _ in 0..30 {
            rt.state.step(0.05);
        }
        rt.frame(1.0 / 60.0);
        assert_eq!(
            rt.state.relic.intact_count(),
            total,
            "all 492 shattered gold ingots rebuilt into exact home slots"
        );

        let yaw_before = rt.state.rig.yaw.target;
        let cx = rx + rw * 0.5;
        let cy = ry + rh * 0.5;
        rt.pointer_down(cx, cy);
        rt.frame(1.0 / 60.0);
        for step in 1..=5 {
            rt.pointer_move(cx + step as f32 * 20.0, cy);
            rt.frame(1.0 / 60.0);
        }
        rt.pointer_up(cx + 100.0, cy);
        rt.frame(1.0 / 60.0);

        let expected_yaw = yaw_before - 100.0 * ORBIT_SENSITIVITY;
        assert!(
            (rt.state.rig.yaw.target - expected_yaw).abs() < 1e-4,
            "expected linear yaw delta {expected_yaw}, got {}",
            rt.state.rig.yaw.target
        );
    }

    #[test]
    fn materials_studio_sliders_albedo_tints_and_reset_preset_mutate_3d_scene_live() {
        let env = Env {
            system_dark: true,
            scale: 2.0,
        };
        let mut rt = Runtime::new(AppState::default(), view, (1408.0, 768.0), env);
        rt.frame(0.0);

        click(&mut rt, "tab-materials");
        assert_eq!(rt.state.scene, SceneKind::Materials);
        assert!(
            rt.find("materials-floating-card").is_some(),
            "floating glass PBR Material Studio card appears in Scene 2"
        );
        for _ in 0..30 {
            rt.state.step(0.05);
        }
        rt.frame(1.0 / 60.0);

        let (rect, _) = rt.presented(VIEWPORT_KEY).expect("3D viewport laid out");
        let [rx, ry, rw, rh] = rect;
        let cam = rt.state.rig.camera(rw / rh);
        let orb_world = rt.state.gallery.swatches[2].sphere_home;
        let [sx, sy] = cam
            .project_to_screen(orb_world, rw, rh)
            .expect("Burnished Copper sphere projects to screen");

        rt.pointer_down(rx + sx, ry + sy);
        rt.pointer_up(rx + sx, ry + sy);
        rt.frame(1.0 / 60.0);
        assert_eq!(rt.state.gallery.selected, 2);
        assert_eq!(rt.state.gallery.focused, Some(2));

        let factory_mat = rt.state.gallery.swatches[2].default_material;
        let sphere_node = rt.state.gallery.swatches[2].sphere_node;

        let (srect, _) = rt
            .presented("slider-roughness")
            .expect("roughness slider presented");
        let target_x = srect[0] + srect[2] * 0.75;
        let target_y = srect[1] + srect[3] * 0.5;
        rt.pointer_down(srect[0] + 4.0, target_y);
        rt.frame(1.0 / 60.0);
        rt.pointer_move(target_x, target_y);
        rt.frame(1.0 / 60.0);
        rt.pointer_up(target_x, target_y);
        rt.frame(1.0 / 60.0);

        let expected_rough = 0.04 + (1.0 - 0.04) * 0.75;
        assert!(
            (rt.state.gallery.swatches[2].live_material.roughness - expected_rough).abs() < 0.02,
            "roughness slider updated live_material to ~{expected_rough}, got {}",
            rt.state.gallery.swatches[2].live_material.roughness
        );

        for (slider_key, frac) in [
            ("slider-metallic", 0.25_f32),
            ("slider-rim", 0.80_f32),
            ("slider-emissive", 0.50_f32),
        ] {
            let (r, _) = rt.presented(slider_key).expect("slider presented");
            let px = r[0] + r[2] * frac;
            let py = r[1] + r[3] * 0.5;
            rt.pointer_down(px, py);
            rt.pointer_up(px, py);
            rt.frame(1.0 / 60.0);
        }
        let live = rt.state.gallery.swatches[2].live_material;
        assert!((live.metallic - 0.25).abs() < 0.02);
        assert!((live.rim - 0.80).abs() < 0.02);
        assert!((live.emissive - 1.00).abs() < 0.04);

        click(&mut rt, "tint-6");
        let emerald_lin = srgb_to_linear(hex_rgb(0x2ec486));
        let scene_mat = rt
            .state
            .gallery
            .scene
            .meshes()
            .iter()
            .find(|m| m.node == sphere_node)
            .expect("sphere mesh in scene")
            .material;
        assert!((scene_mat.color[1] - emerald_lin[1]).abs() < 1e-4);
        assert!(rt.state.gallery.swatches[2].is_modified());

        click(&mut rt, "btn-reset-preset");
        assert!(!rt.state.gallery.swatches[2].is_modified());
        assert_eq!(rt.state.gallery.swatches[2].live_material, factory_mat);
    }

    fn mesh_entry(scene: &Scene, node: NodeId) -> &MeshEntry {
        scene
            .meshes()
            .iter()
            .find(|m| m.node == node)
            .expect("mesh entry in scene")
    }

    fn hover_and_click(rt: &mut Runtime<AppState>, origin: [f32; 2], local: [f32; 2]) {
        let (x, y) = (origin[0] + local[0], origin[1] + local[1]);
        rt.pointer_move(x, y);
        rt.frame(1.0 / 60.0);
        rt.pointer_down(x, y);
        rt.pointer_up(x, y);
        rt.frame(1.0 / 60.0);
    }

    #[test]
    fn tier1_lab_raycast_inspector_misses_torus_hole_hits_ring_and_toggles_mutate_scene() {
        let env = Env {
            system_dark: true,
            scale: 2.0,
        };
        let mut rt = Runtime::new(AppState::default(), view, (1408.0, 768.0), env);
        rt.frame(0.0);

        click(&mut rt, "tab-tier1");
        assert_eq!(rt.state.scene, SceneKind::Tier1Lab);
        assert!(
            rt.find("lab-inspector-card").is_some(),
            "floating glass Raycast Inspector card appears in Scene 3"
        );
        assert!(rt.find("materials-floating-card").is_none());
        for _ in 0..40 {
            rt.state.step(0.05);
        }
        rt.frame(1.0 / 60.0);

        let torus = rt.state.lab.torus_node();
        let (rect, _) = rt.presented(VIEWPORT_KEY).expect("3D viewport laid out");
        let [rx, ry, rw, rh] = rect;
        let cam = rt.state.rig.camera(rw / rh);

        let hole = rt.state.lab.torus_hole_center();
        let axial = Ray {
            origin: hole + Vec3::Z * 6.0,
            dir: Vec3::NEG_Z,
        };
        assert_ne!(
            rt.state.lab.scene.pick(&axial).map(|h| h.tag),
            Some(torus),
            "axial ray through the torus hole must miss the torus"
        );

        let [hx, hy] = cam
            .project_to_screen(hole, rw, rh)
            .expect("torus hole projects into the viewport");
        hover_and_click(&mut rt, [rx, ry], [hx, hy]);
        assert!(rt.state.lab.last_click_probed());
        if let Some(through) = rt.state.lab.last_clicked() {
            assert_ne!(through.node, torus, "clicking the hole missed the torus");
            assert_ne!(through.name, "Torus");
        }

        let ring = rt.state.lab.torus_ring_point();
        let [tx, ty] = cam
            .project_to_screen(ring, rw, rh)
            .expect("torus ring projects into the viewport");
        hover_and_click(&mut rt, [rx, ry], [tx, ty]);
        let hit = rt
            .state
            .lab
            .last_clicked()
            .expect("clicking ring recorded a torus hit");
        assert_eq!(hit.node, torus, "clicking the ring hits the torus");
        assert_eq!(hit.name, "Torus");
        assert!(
            hit.face_index.is_some(),
            "triangle-exact hit reports face_index"
        );
        assert!(
            (0.0..=1.0).contains(&hit.uv.x) && (0.0..=1.0).contains(&hit.uv.y),
            "uv {:?} within [0,1]",
            hit.uv
        );
        assert!(
            (hit.normal.length() - 1.0).abs() < 1e-3,
            "normal {:?} is unit length",
            hit.normal
        );
        let view_ray = cam.screen_ray(tx, ty, rw, rh);
        assert!(
            hit.normal.dot(view_ray.dir) < 0.0,
            "front-face normal points back toward the camera"
        );
        let local = rt
            .state
            .lab
            .scene
            .world_matrix(torus)
            .inverse()
            .transform_point3(hit.point);
        let ring_dist = (Vec2::new(local.x, local.y).length() - LAB_TORUS_RADIUS).hypot(local.z);
        assert!(
            (ring_dist - LAB_TORUS_TUBE).abs() < 0.02,
            "hit point is on the tube surface (dist {ring_dist})"
        );
        assert!(rt.find("inspector-face").is_some());
        assert_eq!(rt.state.hovered_node, Some(torus));

        let sun_shadow = |rt: &Runtime<AppState>| rt.state.lab.scene.directional_light.cast_shadow;
        assert!(sun_shadow(&rt));
        click(&mut rt, "lab-toggle-shadows");
        assert!(!rt.state.lab.shadows());
        assert!(!sun_shadow(&rt));
        assert!(
            rt.state
                .lab
                .scene
                .spot_lights()
                .iter()
                .all(|l| !l.cast_shadow)
        );
        click(&mut rt, "lab-toggle-shadows");
        assert!(sun_shadow(&rt));
        assert!(
            rt.state
                .lab
                .scene
                .spot_lights()
                .iter()
                .all(|l| l.cast_shadow)
        );

        let wire = rt.state.lab.torus_wire_node();
        assert!(!rt.state.lab.scene.graph().world_visible(wire));
        click(&mut rt, "lab-toggle-wireframe");
        assert!(rt.state.lab.wireframe());
        rt.state.step(0.05);
        assert!(mesh_entry(&rt.state.lab.scene, torus).material.wireframe);
        assert!(rt.state.lab.scene.graph().world_visible(wire));
        click(&mut rt, "lab-toggle-wireframe");
        assert!(!mesh_entry(&rt.state.lab.scene, torus).material.wireframe);

        let plasma = rt.state.lab.plasma_node();
        let plasma_ray = eye_ray(&rt.state, rt.state.lab.scene.world_position(plasma));
        assert_eq!(rt.state.lab.pick(&plasma_ray).map(|h| h.node), Some(plasma));
        click(&mut rt, "lab-toggle-glass");
        assert!(!rt.state.lab.glass_and_shader());
        assert!(!rt.state.lab.scene.graph().world_visible(plasma));
        assert!(
            rt.state.lab.glass_shell_nodes().iter().all(|&g| !rt
                .state
                .lab
                .scene
                .graph()
                .world_visible(g))
        );
        assert_ne!(rt.state.lab.pick(&plasma_ray).map(|h| h.node), Some(plasma));
        click(&mut rt, "lab-toggle-glass");
        assert_eq!(rt.state.lab.pick(&plasma_ray).map(|h| h.node), Some(plasma));

        let particles_root = rt.state.lab.particles_root_node();
        assert!(rt.state.lab.scene.graph().world_visible(particles_root));
        click(&mut rt, "lab-toggle-particles");
        assert!(!rt.state.lab.particles_visible());
        assert!(!rt.state.lab.scene.graph().world_visible(particles_root));
        assert!(
            rt.state.lab.rim_beacon_nodes().iter().all(|&b| !rt
                .state
                .lab
                .scene
                .graph()
                .world_visible(b))
        );
        click(&mut rt, "lab-toggle-particles");
        assert!(rt.state.lab.scene.graph().world_visible(particles_root));
        for t in [
            LabToggle::Shadows,
            LabToggle::Wireframe,
            LabToggle::GlassShader,
            LabToggle::Particles,
        ] {
            assert_eq!(
                rt.state.lab.toggle_state(t),
                t != LabToggle::Wireframe,
                "{t:?} restored to its default"
            );
        }

        click(&mut rt, "tab-sculpture");
        assert_eq!(rt.state.scene, SceneKind::Sculpture);
        assert!(rt.find("lab-inspector-card").is_none());
        rt.on_key = Some(on_key);
        rt.key(KeyEvent {
            key: Key::Text("3".into()),
            mods: rune::Mods::default(),
        });
        rt.frame(1.0 / 60.0);
        assert_eq!(rt.state.scene, SceneKind::Tier1Lab);
        assert!(rt.find("lab-inspector-card").is_some());
    }

    #[test]
    fn tier1_lab_scene_exercises_every_tier1_primitive() {
        let lab = Tier1Lab::new();
        let scene = &lab.scene;
        assert!(scene.hemisphere_light.is_some());
        assert!(scene.directional_light.cast_shadow);
        assert_eq!(scene.point_lights().len(), DEFAULT_LAB_LIGHTS - 3);
        assert_eq!(scene.spot_lights().len(), 1);
        assert!(scene.textures().len() >= 10);
        assert!(!scene.sprites().is_empty());
        assert!(
            scene
                .sprites()
                .iter()
                .all(|s| s.texture.is_some() && !s.pickable)
        );
        assert_eq!(lab.total_scene_particles(), DEFAULT_LAB_PARTICLES);
        assert!(scene.lines().len() >= 5, "grid + 4 wireframe overlays");
        let shader = mesh_entry(scene, lab.plasma_node())
            .shader
            .as_ref()
            .expect("plasma uses a ShaderMaterial");
        assert!(shader.is_fragment_only);
        let glass = mesh_entry(scene, lab.glass_shell_nodes()[0]).material;
        assert!(glass.is_transparent());
        let torus = mesh_entry(scene, lab.torus_node()).material;
        assert!(torus.albedo_map.is_some() && torus.normal_map.is_some());
        assert!(torus.roughness_map.is_some());
    }

    #[test]
    fn cli_parses_snap_scene_and_passes_rune_flags_through() {
        let args = |v: &[&str]| v.iter().map(|s| (*s).to_string()).collect::<Vec<_>>();
        let cli = parse_cli(args(&[
            "--snap",
            "out.png",
            "--scene",
            "3",
            "--lights",
            "128",
            "--particles",
            "100_000",
        ]))
        .expect("valid");
        assert_eq!(cli.snap, Some(PathBuf::from("out.png")));
        assert_eq!(cli.scene, Some(SceneKind::Tier1Lab));
        assert_eq!(cli.lights, Some(128));
        assert_eq!(cli.particles, Some(100_000));
        assert!(cli.passthrough.is_empty());

        let cli = parse_cli(args(&[
            "--tier1",
            "--size",
            "640x360",
            "--scene",
            "shattered",
        ]))
        .expect("valid");
        assert_eq!(cli.scene, Some(SceneKind::Tier1Lab));
        assert_eq!(cli.size, (640, 360));
        assert_eq!(
            cli.passthrough,
            args(&["--size", "640x360", "--scene", "shattered"])
        );
        assert!(parse_cli(args(&["--snap"])).is_err());
        assert!(parse_cli(args(&["--lights", "129"])).is_err());
        assert!(parse_cli(args(&["--particles", "250001"])).is_err());
        let ui = parse_cli(args(&["--ui-snap", "ui.png", "--scene", "2", "--perf"])).expect("ok");
        assert_eq!(ui.ui_snap.as_deref(), Some("ui.png"));
        assert_eq!((ui.snap, ui.scene), (None, Some(SceneKind::Materials)));
        assert!(ui.perf);
        assert_eq!(
            parse_cli(args(&["--sculpture"])).expect("sculpture").scene,
            Some(SceneKind::Sculpture)
        );
        assert_eq!(
            parse_cli(args(&["--materials"])).expect("materials").scene,
            Some(SceneKind::Materials)
        );
        assert_eq!(
            parse_cli(args(&["--raycast"])).expect("raycast").scene,
            Some(SceneKind::Tier1Lab)
        );
        assert_eq!(
            parse_cli(args(&["--animation"])).expect("animation").scene,
            Some(SceneKind::Tier2Lab)
        );
        assert_eq!(
            parse_cli(args(&["--scene", "postfx"]))
                .expect("scene postfx")
                .scene,
            Some(SceneKind::Tier2Lab)
        );
        assert_eq!(
            parse_cli(args(&["--studio"])).expect("studio").scene,
            Some(SceneKind::Tier3Studio)
        );
        assert_eq!(
            parse_cli(args(&["--physics"])).expect("physics").scene,
            Some(SceneKind::Tier4Arena)
        );
        assert_eq!(
            parse_cli(args(&["--arena"])).expect("arena").scene,
            Some(SceneKind::Tier4Arena)
        );
        assert_eq!(
            parse_cli(args(&["--tier3"])).expect("tier3").scene,
            Some(SceneKind::Tier3Studio)
        );
        assert_eq!(
            parse_cli(args(&["--tier4"])).expect("tier4").scene,
            Some(SceneKind::Tier4Arena)
        );
        assert_eq!(
            parse_cli(args(&["--postfx"])).expect("postfx").postfx,
            Some(true)
        );
        assert_eq!(
            parse_cli(args(&["--no-postfx"])).expect("no-postfx").postfx,
            Some(false)
        );
        let mut no_fx_state = AppState::default();
        assert!(no_fx_state.postfx_enabled);
        no_fx_state.apply_startup(StartupConfig {
            postfx: Some(false),
            ..StartupConfig::default()
        });
        assert!(!no_fx_state.postfx_enabled);
        assert!(no_fx_state.active_postfx().is_none());
        assert!(parse_cli(args(&["--size", "0x0"])).is_err());
    }

    #[test]
    fn png_encoder_emits_valid_chunks_and_rejects_bad_buffers() {
        let png = encode_png(2, 1, &[255, 0, 0, 255, 0, 255, 0, 128]).expect("valid buffer");
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
        assert_eq!(&png[12..16], b"IHDR");
        assert_eq!(&png[png.len() - 4..], &[0xae, 0x42, 0x60, 0x82]);
        assert!(encode_png(2, 2, &[0; 8]).is_err());
    }

    #[test]
    fn tier1_lab_stress_sliders_drive_128_lights_250k_particles_and_frame_stats_readout() {
        let env = Env {
            system_dark: true,
            scale: 2.0,
        };
        let mut rt = Runtime::new(AppState::default(), view, (1408.0, 768.0), env);
        rt.frame(0.0);

        click(&mut rt, "tab-tier1");
        assert_eq!(rt.state.scene, SceneKind::Tier1Lab);

        let (lrect, _) = rt
            .presented("slider-lights")
            .expect("slider-lights presented");
        let ly = lrect[1] + lrect[3] * 0.5;
        rt.pointer_down(lrect[0], ly);
        rt.pointer_up(lrect[0], ly);
        rt.frame(1.0 / 60.0);
        assert_eq!(rt.state.lab.light_count(), 0);
        assert!(rt.state.lab.scene.point_lights().is_empty());

        let lx_max = lrect[0] + lrect[2];
        rt.pointer_down(lrect[0] + 4.0, ly);
        rt.frame(1.0 / 60.0);
        rt.pointer_move(lx_max, ly);
        rt.frame(1.0 / 60.0);
        rt.pointer_up(lx_max, ly);
        rt.frame(1.0 / 60.0);
        assert_eq!(rt.state.lab.light_count(), MAX_LAB_LIGHTS);
        assert_eq!(rt.state.lab.scene.point_lights().len(), MAX_LAB_LIGHTS - 3);

        let (prect, _) = rt
            .presented("slider-particles")
            .expect("slider-particles presented");
        let py = prect[1] + prect[3] * 0.5;
        rt.pointer_down(prect[0], py);
        rt.pointer_up(prect[0], py);
        rt.frame(1.0 / 60.0);
        assert_eq!(rt.state.lab.particle_count(), 0);
        assert_eq!(rt.state.lab.total_scene_particles(), 0);

        let px_max = prect[0] + prect[2];
        rt.pointer_down(prect[0] + 4.0, py);
        rt.frame(1.0 / 60.0);
        rt.pointer_move(px_max, py);
        rt.frame(1.0 / 60.0);
        rt.pointer_up(px_max, py);
        rt.frame(1.0 / 60.0);
        assert_eq!(rt.state.lab.particle_count(), MAX_LAB_PARTICLES);
        assert_eq!(rt.state.lab.total_scene_particles(), MAX_LAB_PARTICLES);

        for _ in 0..60 {
            rt.state.step(1.0 / 120.0);
        }
        rt.frame(1.0 / 120.0);
        let label = rt.state.status_pill_label();
        assert!(
            label.contains("120 FPS") && label.contains("8.33 ms"),
            "unexpected FPS/ms status label: {label}"
        );
        assert!(
            label.contains("128 lights") && label.contains("250.0k particles"),
            "unexpected stress counts in status label: {label}"
        );
    }

    #[test]
    fn perf_status_pill_and_f3_key_toggle_perf_overlay_card_with_sparkline() {
        let env = Env {
            system_dark: true,
            scale: 2.0,
        };
        let mut rt = Runtime::new(AppState::default(), view, (1408.0, 768.0), env);
        rt.on_key = Some(on_key);
        for _ in 0..10 {
            rt.state.step(1.0 / 60.0);
        }
        rt.frame(1.0 / 60.0);

        assert!(!rt.state.show_perf_overlay);
        assert!(rt.find("perf-overlay-card").is_none());

        click(&mut rt, "perf-status-pill");
        assert!(rt.state.show_perf_overlay);
        assert!(rt.find("perf-overlay-card").is_some());
        assert!(rt.find("perf-sparkline").is_some());
        assert!(rt.find("perf-spark-bar-0").is_some());
        assert!(rt.find("perf-spark-bar-59").is_some());
        assert!(rt.find("perf-draws").is_some());
        assert!(rt.find("perf-triangles").is_some());
        assert!(rt.find("perf-caches").is_some());

        let (crect, _) = rt
            .presented("perf-overlay-card")
            .expect("perf-overlay-card presented");
        let yaw_before = rt.state.rig.yaw.target;
        let cx = crect[0] + crect[2] * 0.5;
        let cy = crect[1] + crect[3] * 0.5;
        rt.pointer_down(cx, cy);
        rt.frame(1.0 / 60.0);
        rt.pointer_move(cx + 60.0, cy);
        rt.frame(1.0 / 60.0);
        rt.pointer_up(cx + 60.0, cy);
        rt.frame(1.0 / 60.0);
        assert!(
            (rt.state.rig.yaw.target - yaw_before).abs() < 1e-5,
            "perf-overlay-card must occlude 3D camera orbit drags"
        );

        rt.key(KeyEvent {
            key: Key::Function(3),
            mods: rune::Mods::default(),
        });
        rt.frame(1.0 / 60.0);
        assert!(!rt.state.show_perf_overlay);
        assert!(rt.find("perf-overlay-card").is_none());

        rt.key(KeyEvent {
            key: Key::Function(3),
            mods: rune::Mods::default(),
        });
        rt.frame(1.0 / 60.0);
        assert!(rt.state.show_perf_overlay);
        assert!(rt.find("perf-overlay-card").is_some());

        // Verify stacked F3 overlay + scene HUD card + top bar + bottom dock fit completely inside
        // 1408x768 without clipping or overlapping across ALL 6 scenes!
        for (tab_key, card_key) in [
            ("tab-sculpture", None),
            ("tab-materials", Some("materials-floating-card")),
            ("tab-tier1", Some("lab-inspector-card")),
            ("tab-tier2", Some("tier2-studio-card")),
            ("tab-tier3", Some("tier3-studio-card")),
            ("tab-tier4", Some("tier4-arena-card")),
        ] {
            click(&mut rt, tab_key);
            let (sw_rect, _) = rt
                .presented("scene-switcher")
                .expect("scene-switcher presented");
            let (brand_rect, _) = rt.presented("brand-pill").expect("brand-pill presented");
            let (status_rect, _) = rt
                .presented("perf-status-pill")
                .expect("perf-status-pill presented");
            assert!(
                brand_rect[0] + brand_rect[2] <= sw_rect[0]
                    && sw_rect[0] + sw_rect[2] <= status_rect[0]
                    && status_rect[0] + status_rect[2] <= 1408.0,
                "{tab_key}: top bar pills overlapped or overflowed 1408px: brand={brand_rect:?}, switcher={sw_rect:?}, status={status_rect:?}"
            );

            let (dock_rect, _) = rt
                .presented("bottom-glass-dock")
                .expect("bottom-glass-dock presented");
            assert!(
                dock_rect[1] >= 0.0 && dock_rect[1] + dock_rect[3] <= 768.0,
                "{tab_key}: bottom-glass-dock clipped outside 768px viewport: {dock_rect:?}"
            );
            let (perf_rect, _) = rt
                .presented("perf-overlay-card")
                .expect("perf-overlay-card presented");
            assert!(
                perf_rect[1] >= 0.0 && perf_rect[1] + perf_rect[3] <= 768.0,
                "{tab_key}: perf-overlay-card clipped outside 768px viewport: {perf_rect:?}"
            );
            if let Some(ck) = card_key {
                let (card_rect, _) = rt.presented(ck).expect("scene card presented");
                assert!(
                    card_rect[1] >= perf_rect[1] + perf_rect[3]
                        && card_rect[1] + card_rect[3] <= 768.0,
                    "{tab_key}: {ck} clipped or overlapped perf overlay: perf={perf_rect:?}, card={card_rect:?}"
                );
            }
        }
    }

    #[test]
    fn tier2_lab_postfx_controls_tonemapping_exposure_and_animation_crossfade_mutate_live() {
        let env = Env {
            system_dark: true,
            scale: 2.0,
        };
        let mut rt = Runtime::new(AppState::default(), view, (1408.0, 768.0), env);
        rt.on_key = Some(on_key);
        rt.frame(0.0);

        assert!(
            rt.state.postfx_enabled,
            "Scene 1 (Sculpture) enables PostProcessConfig by default"
        );
        assert!((rt.state.postfx_config.exposure - 1.04).abs() < 1e-6);
        assert!((rt.state.postfx_config.bloom.threshold - 0.90).abs() < 1e-6);
        assert!((rt.state.postfx_config.bloom.intensity - 0.28).abs() < 1e-6);
        assert!((rt.state.postfx_config.ssao.radius - 0.42).abs() < 1e-6);
        assert!((rt.state.postfx_config.ssao.intensity - 0.95).abs() < 1e-6);
        assert!(rt.state.postfx_config.fxaa);

        // `[V]` key and `"btn-postfx"` toggle PostFX off and back on cleanly.
        rt.key(KeyEvent {
            key: Key::Text("v".into()),
            mods: rune::Mods::default(),
        });
        rt.frame(1.0 / 60.0);
        assert!(!rt.state.postfx_enabled);
        assert!(rt.state.active_postfx().is_none());
        click(&mut rt, "btn-postfx");
        assert!(rt.state.postfx_enabled);
        assert!(rt.state.active_postfx().is_some());

        for (tab_key, expected_scene, expected_ev) in [
            ("tab-materials", SceneKind::Materials, 1.05_f32),
            ("tab-tier1", SceneKind::Tier1Lab, 1.05_f32),
        ] {
            click(&mut rt, tab_key);
            assert_eq!(rt.state.scene, expected_scene);
            assert!(rt.state.postfx_enabled);
            assert!((rt.state.postfx_config.exposure - expected_ev).abs() < 1e-6);
        }

        click(&mut rt, "tab-tier2");
        assert_eq!(rt.state.scene, SceneKind::Tier2Lab);
        assert!(
            rt.state.postfx_enabled,
            "Scene 4 enables PostProcessConfig by default"
        );
        assert!(rt.find("tier2-studio-card").is_some());
        assert_eq!(rt.state.postfx_config.tone_mapping, ToneMapping::Aces);
        assert!(rt.state.postfx_config.bloom.enabled);
        assert!(rt.state.postfx_config.ssao.enabled);
        assert!(rt.state.postfx_config.fxaa);
        assert!(rt.state.render_stats.culled_meshes > 0);
        assert!(rt.state.render_stats.active_lods > 0);

        click(&mut rt, "t2-toggle-bloom");
        assert!(!rt.state.postfx_config.bloom.enabled);
        click(&mut rt, "t2-toggle-bloom");
        assert!(rt.state.postfx_config.bloom.enabled);

        click(&mut rt, "t2-toggle-ssao");
        assert!(!rt.state.postfx_config.ssao.enabled);
        click(&mut rt, "t2-toggle-ssao");
        assert!(rt.state.postfx_config.ssao.enabled);

        click(&mut rt, "t2-toggle-fxaa");
        assert!(!rt.state.postfx_config.fxaa);
        click(&mut rt, "t2-toggle-fxaa");
        assert!(rt.state.postfx_config.fxaa);

        click(&mut rt, "tm-agx");
        assert_eq!(rt.state.postfx_config.tone_mapping, ToneMapping::AgX);
        click(&mut rt, "tm-reinhard");
        assert_eq!(rt.state.postfx_config.tone_mapping, ToneMapping::Reinhard);
        click(&mut rt, "tm-none");
        assert_eq!(rt.state.postfx_config.tone_mapping, ToneMapping::None);
        click(&mut rt, "tm-aces");
        assert_eq!(rt.state.postfx_config.tone_mapping, ToneMapping::Aces);

        let (erect, _) = rt
            .presented("slider-exposure")
            .expect("slider-exposure presented");
        let ey = erect[1] + erect[3] * 0.5;
        let ex_target = erect[0] + erect[2] * 0.80;
        rt.pointer_down(erect[0] + 4.0, ey);
        rt.frame(1.0 / 60.0);
        rt.pointer_move(ex_target, ey);
        rt.frame(1.0 / 60.0);
        rt.pointer_up(ex_target, ey);
        rt.frame(1.0 / 60.0);
        let expected_ev = MIN_TIER2_EXPOSURE + 0.80 * (MAX_TIER2_EXPOSURE - MIN_TIER2_EXPOSURE);
        assert!(
            (rt.state.postfx_config.exposure - expected_ev).abs() < 0.05,
            "expected exposure ~{expected_ev:.2}, got {:.2}",
            rt.state.postfx_config.exposure
        );

        assert_eq!(rt.state.tier2.active_clip_name(), "Sweep");
        assert_eq!(rt.state.tier2.crossfade_count(), 0);
        let prev_action = rt.state.tier2.active_arm_action();
        click(&mut rt, "btn-crossfade");
        assert_eq!(rt.state.tier2.active_clip_name(), "Pulse");
        assert_eq!(rt.state.tier2.crossfade_count(), 1);
        let next_action = rt.state.tier2.active_arm_action();
        assert_ne!(prev_action, next_action);
        for _ in 0..3 {
            rt.state.step(0.08);
        }
        rt.frame(1.0 / 60.0);
        let pulse_weight = rt
            .state
            .tier2
            .mixer
            .action(next_action)
            .expect("pulse action active")
            .weight;
        assert!(
            pulse_weight > 0.45,
            "crossfade action weight must ramp up during step, got {pulse_weight}"
        );

        click(&mut rt, "perf-status-pill");
        assert!(rt.find("perf-culled").is_some());
        assert!(rt.find("perf-lods").is_some());
    }

    #[test]
    fn tier3_studio_gizmo_drag_selection_outlines_env_switcher_and_2d_anchor_pins_work() {
        let env = Env {
            system_dark: true,
            scale: 2.0,
        };
        let mut rt = Runtime::new(AppState::default(), view, (1408.0, 768.0), env);
        rt.on_key = Some(on_key);
        rt.frame(0.0);

        click(&mut rt, "tab-tier3");
        assert_eq!(rt.state.scene, SceneKind::Tier3Studio);
        // Settle SpringCamera to Tier 3 home preset.
        for _ in 0..35 {
            rt.state.step(0.05);
        }
        rt.frame(1.0 / 60.0);

        assert!(rt.find("tier3-studio-card").is_some());
        assert!(rt.state.tier3.hdr_roundtrip_verified());
        assert!(rt.state.active_postfx().expect("postfx").outline.enabled);
        assert_eq!(rt.state.render_stats.shadow_tiles, 9);

        // 1. Floating 2D HUD anchor badges are projected onto the viewport (including the occluded
        //    backstage beacon), and clicking `"anchor-pin-1"` selects Hero 1 (`Refractive Glass`)!
        assert!(rt.find("anchor-pin-0").is_some());
        assert!(rt.find("anchor-pin-1").is_some());
        assert!(rt.find("anchor-pin-backstage").is_some());

        // Every hero summary line must stay cleanly inside `"tier3-studio-card"` horizontal padding.
        for idx in 0..rt.state.tier3.heroes().len() {
            rt.state.select_tier3_hero(idx);
            rt.frame(1.0 / 60.0);
            let (card_rect, _) = rt
                .presented("tier3-studio-card")
                .expect("tier3-studio-card presented");
            let (sum_rect, _) = rt
                .presented("t3-selected-summary")
                .expect("t3-selected-summary presented");
            assert!(
                sum_rect[0] >= card_rect[0] + 10.0
                    && sum_rect[0] + sum_rect[2] <= card_rect[0] + card_rect[2] - 10.0,
                "hero {idx} summary overflowed tier3-studio-card: summary={sum_rect:?}, card={card_rect:?}"
            );
        }
        rt.state.select_tier3_hero(0);
        rt.frame(1.0 / 60.0);

        click(&mut rt, "anchor-pin-1");
        assert_eq!(rt.state.tier3.selected_hero(), Some(1));
        assert_eq!(
            rt.state.tier3.scene.outlined_nodes(),
            &[rt.state.tier3.heroes()[1].node]
        );

        // 2. Dragging Hero 1's +X 3D TransformControls gizmo handle translates the Refractive Glass
        //    sphere AND suppresses camera orbit!
        let (vrect, _) = rt.presented(VIEWPORT_KEY).expect("viewport presented");
        let [rx, ry, rw, rh] = vrect;
        let cam = rt.state.rig.camera(rw / rh);
        let glass_node = rt.state.tier3.heroes()[1].node;
        let start_pos = rt.state.tier3.scene.world_position(glass_node);
        let handle_len = rt.state.tier3.gizmo.gizmo_scale(start_pos, &cam);
        let [gx, gy] = cam
            .project_to_screen(start_pos + Vec3::X * (0.65 * handle_len), rw, rh)
            .expect("+X gizmo handle projects");
        let [gx2, gy2] = cam
            .project_to_screen(start_pos + Vec3::X * (1.20 * handle_len), rw, rh)
            .expect("+X drag target projects");

        let yaw_before = rt.state.rig.yaw.target;
        rt.pointer_down(rx + gx, ry + gy);
        rt.frame(1.0 / 60.0);
        rt.pointer_move(rx + gx2, ry + gy2);
        rt.frame(1.0 / 60.0);
        rt.pointer_up(rx + gx2, ry + gy2);
        rt.frame(1.0 / 60.0);

        assert!(
            (rt.state.rig.yaw.target - yaw_before).abs() < 1e-5,
            "gizmo handle drag must suppress camera orbit"
        );
        let end_pos = rt.state.tier3.scene.world_position(glass_node);
        assert!(
            end_pos.x > start_pos.x + 0.30,
            "gizmo drag translated hero +X from {} to {}",
            start_pos.x,
            end_pos.x
        );

        // 3. Switch HDR environment pills, drag Skybox Blur slider, switch gizmo mode/space, and toggle helpers.
        click(&mut rt, "t3-env-softbox");
        assert_eq!(rt.state.tier3.env_preset(), Tier3EnvPreset::StudioSoftbox);
        let (brect, _) = rt
            .presented("slider-skybox-blur")
            .expect("blur slider presented");
        let bx = brect[0] + brect[2] * 0.70;
        let by = brect[1] + brect[3] * 0.5;
        rt.pointer_down(bx, by);
        rt.pointer_up(bx, by);
        rt.frame(1.0 / 60.0);
        assert!((rt.state.tier3.skybox_blur() - 0.70).abs() < 0.03);

        click(&mut rt, "t3-gizmo-rotate");
        assert_eq!(rt.state.tier3.gizmo_mode(), GizmoMode::Rotate);
        click(&mut rt, "t3-gizmo-space");
        assert_eq!(rt.state.tier3.gizmo_space(), GizmoSpace::Local);
        click(&mut rt, "t3-toggle-helpers");
        assert!(rt.state.tier3.show_helpers());
    }

    #[test]
    fn tier4_arena_cannonballs_smash_towers_and_1m_compute_controls_mutate_live() {
        let env = Env {
            system_dark: true,
            scale: 2.0,
        };
        let mut rt = Runtime::new(AppState::default(), view, (1408.0, 768.0), env);
        rt.on_key = Some(on_key);
        rt.frame(0.0);

        click(&mut rt, "tab-tier4");
        assert_eq!(rt.state.scene, SceneKind::Tier4Arena);
        for _ in 0..30 {
            rt.state.rig.step(0.05);
        }
        rt.frame(1.0 / 60.0);

        assert!(rt.find("tier4-arena-card").is_some());
        assert_eq!(rt.state.render_stats.particles, DEFAULT_COMPUTE_PARTICLES);
        assert!(rt.state.status_pill_label().contains("1.05M pts"));

        // 1. Click `"btn-fire-cannon"` and click in 3D viewport to launch cannonballs that displace
        //    the 5-tier Citadel masonry tower!
        let citadel_top = *rt.state.tier4.citadel_blocks().last().expect("citadel top");
        let top_before = rt
            .state
            .tier4
            .physics
            .body(citadel_top)
            .expect("body")
            .position;
        click(&mut rt, "btn-fire-cannon");
        assert_eq!(rt.state.tier4.shots_fired(), 1);

        // Also click directly in the 3D viewport left-center area (`x = 520, y = 380`).
        rt.pointer_down(520.0, 380.0);
        rt.pointer_up(520.0, 380.0);
        rt.frame(1.0 / 60.0);
        assert_eq!(rt.state.tier4.shots_fired(), 2);

        for _ in 0..45 {
            rt.state.step(1.0 / 60.0);
        }
        rt.frame(1.0 / 60.0);
        let top_after = rt
            .state
            .tier4
            .physics
            .body(citadel_top)
            .expect("body")
            .position;
        assert!(
            top_after.distance(top_before) > 0.20,
            "cannonball must topple Citadel blocks (before={top_before:?}, after={top_after:?})"
        );

        // 2. Drag `"slider-compute-particles"` and `"slider-cloth-wind"`, toggle compute switches,
        //    and click `"btn-reset-arena"`.
        let (cprect, _) = rt
            .presented("slider-compute-particles")
            .expect("compute particle slider");
        let cpy = cprect[1] + cprect[3] * 0.5;
        rt.pointer_down(cprect[0] + cprect[2] * 0.5, cpy);
        rt.pointer_up(cprect[0] + cprect[2] * 0.5, cpy);
        rt.frame(1.0 / 60.0);
        assert!(
            rt.state.tier4.compute_particle_count() > 100_000
                && rt.state.tier4.compute_particle_count() < 400_000
        );

        click(&mut rt, "t4-toggle-particles");
        assert!(!rt.state.tier4.compute_particles_enabled());
        assert_eq!(rt.state.render_stats.particles, 0);
        click(&mut rt, "t4-toggle-particles");
        assert!(rt.state.tier4.compute_particles_enabled());

        click(&mut rt, "t4-toggle-cloth");
        assert!(!rt.state.tier4.compute_cloth_enabled());
        click(&mut rt, "t4-toggle-cloth");
        assert!(rt.state.tier4.compute_cloth_enabled());

        click(&mut rt, "btn-reset-arena");
        assert_eq!(rt.state.tier4.shots_fired(), 0);
    }
}
