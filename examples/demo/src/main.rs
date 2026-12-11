//! `demo` — interactive 60–120fps 3D viewer and stress-test shell for Relic on `winit` + `wgpu`.
//!
//! Thin native window + headless `--snap PATH` shell driving [`relic_example_scenes`]:
//!
//! * **Scene 1 (`1`, `--sculpture`)** — 492-ingot 3D beveled liquid-gold **`RELIC`** sculpture
//!   (`Click` to shatter 24 ingots, `X` to shatter all, `R` to spiral-rebuild).
//! * **Scene 2 (`2`, `--materials`)** — 6-sphere Cook-Torrance GGX PBR **Materials** showcase
//!   (`Click` to fly [`SpringCamera`] into close-up inspection, `R` for spring wave).
//! * **Scene 3 (`3`, `--raycast`)** — Unified **Raycast** & GPU Stress Lab (`0..=128` dynamic
//!   lights via `[` / `]` or `--lights N`; `0..=250_000` instanced GPU particles via `-` / `=` or
//!   `--particles N`; `W` wireframe; `R` plasma surge; `Click` exact triangle raycast printout).
//! * **Scene 4 (`4`, `--animation` / `--scene postfx`)** — Unified **PostFX** & Animation Studio
//!   (animated glTF/GLB 4-bone kinetic arm with `[C]`/`[R]` live crossfade, Wavefront OBJ+MTL
//!   crystal, morph-target orb, 3-tier `Lod` pillars, frustum culling, `[B]` Bloom, `[O]` SSAO,
//!   `[T]` ToneMapping cycle `ACES → AgX → Reinhard → None`, `[F]` FXAA, `[[/]]` exposure,
//!   `[V]` PostFX toggle).
//! * **Scene 5 (`5`, `--studio`)** — Unified **Studio** (HDR IBL skybox presets via `[I]`/`[R]`,
//!   `[[/]]` skybox blur, `PhysicalMaterial` clearcoat / refractive glass / diamond / velvet /
//!   alpha-cutout shadows, 3-cascade CSM + 6-face `PointLight` shadows, BVH `DecalGeometry`,
//!   interactive 3D `TransformControls` gizmo `[W/E/S]`/`[M]` + `[L]` space + gold selection
//!   outline + `[H]` debug helpers).
//! * **Scene 6 (`6`, `--physics` / `--arena`)** — Unified **Physics** Arena (deterministic
//!   `PhysicsWorld` concave `TriMesh` basin, 4-point SAT masonry towers, `DistanceJoint`
//!   wrecking-ball pendulum, `HingeJoint` gate, `Click`/`[Space]` ballistic cannonball launcher,
//!   `[R]` reset, plus opt-in `--features compute` `1,048,576` zero-copy WebGPU compute curl-noise
//!   particles `[G]`/`[-/=]` and `48×32` wind-blown PBD `GpuSpringCloth` banner `[C]`/`[[/]]`).
//! * **Telemetry (`F3`, `--perf`)** — throttled ~4 Hz live window title (`FPS · ms · draws · tris ·
//!   lights · particles`) and toggleable `F3` console performance readout with live `Renderer::stats()`.

#![forbid(unsafe_code)]

use std::error::Error;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use relic::prelude::*;
#[cfg(feature = "compute")]
use relic_example_scenes::{ARENA_FLOOR_Y, TIER4_CLOTH_GRID, TIER4_CLOTH_SIZE};
use relic_example_scenes::{
    DEFAULT_TIER2_EXPOSURE, FrameStats, MAX_COMPUTE_PARTICLES, MAX_LAB_LIGHTS, MAX_LAB_PARTICLES,
    MAX_TIER2_EXPOSURE, MIN_TIER2_EXPOSURE, MaterialsStudio, RelicSculpture, RenderStatsSnapshot,
    SHATTER_BITE, SceneKind, Tier1Lab, Tier2Lab, Tier3Studio, Tier4Arena,
    estimate_scene_shadow_tiles, format_compact_u64, format_particle_count,
    step_compute_particle_count, step_light_count, step_particle_count,
};
use winit::application::ApplicationHandler;
use winit::dpi::{LogicalSize, PhysicalPosition, PhysicalSize};
use winit::event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::keyboard::{KeyCode, ModifiersState, PhysicalKey};
use winit::window::{Window, WindowAttributes, WindowId};

const WINDOW_TITLE: &str = "Relic — Interactive 3D Demo";
const CONTROL_LEGEND: &str = "Relic Demo — Click: shatter/focus/raycast/select/cannon · Drag gizmo: transform (Studio) · [1..6] scene · [R] rebuild/wave/crossfade/env/reset · [W/E/S/M] gizmo mode · [L] world/local · [H] helpers · [I] HDR env · [G/C] compute particles/cloth (Physics) · [Space] turntable / cannon (Physics) · [B/O/T/F/V] PostFX · [[/]] lights/exposure/blur/wind · [-/=] particles · [F3] perf · [0] reset cam · [Esc] quit";

const ORBIT_SENSITIVITY: f32 = 0.0072;
const CLICK_DRAG_THRESHOLD_PX: f32 = 5.0;
const MIN_DISTANCE: f32 = 2.6;
const MAX_DISTANCE: f32 = 42.0;
const TITLE_UPDATE_INTERVAL_SECS: f32 = 0.25;
const PERF_LOG_INTERVAL_SECS: f32 = 1.0;

struct Args {
    snap: Option<PathBuf>,
    width: u32,
    height: u32,
    scene: SceneKind,
    pulse: bool,
    shatter: bool,
    focus: Option<usize>,
    wireframe: bool,
    no_shadows: bool,
    lights: Option<usize>,
    particles: Option<usize>,
    compute_particles: Option<u32>,
    frames: Option<u32>,
    wind: Option<f32>,
    fire_cannon: bool,
    fire_at_cloth: bool,
    postfx: Option<bool>,
    perf: bool,
}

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

fn parse_usize_clean(raw: &str, flag: &str, max: usize) -> Result<usize, Box<dyn Error>> {
    let cleaned = raw.trim().replace('_', "");
    let value = cleaned
        .parse::<usize>()
        .map_err(|_| format!("{flag} expects an integer in 0..={max}, got '{raw}'"))?;
    if value > max {
        return Err(format!("{flag} expects 0..={max}, got {value}").into());
    }
    Ok(value)
}

fn parse_args_from<I, S>(argv: I) -> Result<Args, Box<dyn Error>>
where
    I: IntoIterator<Item = S>,
    S: Into<String>,
{
    let mut args = Args {
        snap: None,
        width: 1408,
        height: 768,
        scene: SceneKind::Sculpture,
        pulse: false,
        shatter: false,
        focus: None,
        wireframe: false,
        no_shadows: false,
        lights: None,
        particles: None,
        compute_particles: None,
        frames: None,
        wind: None,
        fire_cannon: false,
        fire_at_cloth: false,
        postfx: None,
        perf: false,
    };
    let mut it = argv.into_iter().map(Into::into);
    while let Some(flag) = it.next() {
        let mut next_val = || it.next().ok_or_else(|| format!("{flag} requires a value"));
        match flag.as_str() {
            "--snap" | "--out" => args.snap = Some(PathBuf::from(next_val()?)),
            "--size" => {
                let raw = next_val()?;
                let (w, h) = raw.split_once(['x', 'X']).ok_or("--size expects WxH")?;
                args.width = w.parse::<u32>()?.max(1);
                args.height = h.parse::<u32>()?.max(1);
            }
            "--scene" => {
                let s = next_val()?;
                args.scene = SceneKind::parse(&s).ok_or_else(|| {
                    format!(
                        "unknown --scene {s} (expected sculpture|materials|raycast|postfx|studio|physics)"
                    )
                })?;
            }
            "--sculpture" | "--relic" => args.scene = SceneKind::Sculpture,
            "--materials" => args.scene = SceneKind::Materials,
            "--raycast" | "--tier1" => args.scene = SceneKind::Tier1Lab,
            "--animation" | "--tier2" => args.scene = SceneKind::Tier2Lab,
            "--studio" | "--tier3" => args.scene = SceneKind::Tier3Studio,
            "--physics" | "--arena" | "--tier4" => args.scene = SceneKind::Tier4Arena,
            "--postfx" => args.postfx = Some(true),
            "--no-postfx" => args.postfx = Some(false),
            "--wireframe" => args.wireframe = true,
            "--no-shadows" => args.no_shadows = true,
            "--pulse" => args.pulse = true,
            "--shatter" => args.shatter = true,
            "--focus" => args.focus = Some(next_val()?.parse::<usize>()?),
            "--lights" => {
                args.lights = Some(parse_usize_clean(&next_val()?, "--lights", MAX_LAB_LIGHTS)?);
            }
            "--particles" => {
                args.particles = Some(parse_usize_clean(
                    &next_val()?,
                    "--particles",
                    MAX_LAB_PARTICLES,
                )?);
            }
            "--compute-particles" => {
                let n = parse_usize_clean(
                    &next_val()?,
                    "--compute-particles",
                    MAX_COMPUTE_PARTICLES as usize,
                )?;
                args.compute_particles = Some(n as u32);
            }
            "--frames" => {
                let n = parse_usize_clean(&next_val()?, "--frames", 3_600)?;
                args.frames = Some(n as u32);
            }
            "--wind" => {
                let raw = next_val()?;
                let w = raw
                    .trim()
                    .parse::<f32>()
                    .map_err(|_| format!("--wind expects a float in 0.0..=2.5, got '{raw}'"))?;
                if !w.is_finite() || !(0.0..=2.5).contains(&w) {
                    return Err(format!("--wind expects 0.0..=2.5, got {raw}").into());
                }
                args.wind = Some(w);
            }
            "--fire-cannon" => args.fire_cannon = true,
            "--fire-at-cloth" => args.fire_at_cloth = true,
            "--perf" => args.perf = true,
            "-h" | "--help" => {
                println!(
                    "demo [--snap PATH] [--size WxH] [--scene sculpture|materials|raycast|postfx|studio|physics] [--sculpture] [--materials] [--raycast] [--animation] [--studio] [--physics|--arena] [--frames 0..3600] [--wind 0.0..2.5] [--fire-cannon] [--fire-at-cloth] [--postfx|--no-postfx] [--lights 0..128] [--particles 0..250000] [--compute-particles 0..1048576] [--perf] [--wireframe] [--no-shadows] [--shatter] [--pulse] [--focus 0..5]\n{CONTROL_LEGEND}"
                );
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument {other}").into()),
        }
    }
    Ok(args)
}

/// Opt-in zero-copy WebGPU compute controller (`1,048,576` curl-noise particles + `48×32`
/// flagpole `GpuSpringCloth`) active in Scene 6 (`Tier4Arena`).
#[cfg(feature = "compute")]
struct Tier4ComputeGpu {
    formats: Option<TargetFormats>,
    particles: Option<GpuParticleSystem>,
    cloth: Option<GpuSpringCloth>,
    sim_clock: f32,
}

#[cfg(feature = "compute")]
impl Default for Tier4ComputeGpu {
    fn default() -> Self {
        Self {
            formats: None,
            particles: None,
            cloth: None,
            sim_clock: 0.0,
        }
    }
}

#[cfg(feature = "compute")]
impl Tier4ComputeGpu {
    fn reset_simulation(&mut self) {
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
        let needs_init = self.formats != Some(formats);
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

/// Pure CPU simulation + interaction state (unit-tested without a window or GPU).
struct DemoWorld {
    scene: SceneKind,
    rig: SpringCamera,
    auto_orbit: bool,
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
    postfx_enabled: bool,
    postfx_config: PostProcessConfig,
    frame_stats: FrameStats,
    render_stats: RenderStatsSnapshot,
}

impl DemoWorld {
    fn new(scene: SceneKind, auto_orbit: bool) -> Self {
        let home = scene.home_camera();
        let rig = SpringCamera::new(home.focus, home.yaw, home.pitch, home.distance)
            .with_fov_y(home.fov_y)
            .with_distance_limits(MIN_DISTANCE, MAX_DISTANCE);
        let mut world = Self {
            scene,
            rig,
            auto_orbit,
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
            postfx_enabled: scene_uses_postfx_by_default(scene),
            postfx_config: default_postfx_for_scene(scene),
            frame_stats: FrameStats::new(),
            render_stats: RenderStatsSnapshot::default(),
        };
        let cam = world.rig.camera(1408.0 / 768.0);
        world.relic.step(0.0, None, world.time);
        world.gallery.step(0.0, None, false, world.time);
        world.lab.step(0.0, world.time);
        world.tier2.step(0.0, world.time);
        world.tier3.step(0.0, world.time, &cam);
        world.tier4.step(0.0);
        world.refresh_cpu_render_stats();
        world
    }

    fn apply_cli(&mut self, args: &Args) {
        if let Some(lights) = args.lights {
            self.lab.set_light_count(lights);
        }
        if let Some(particles) = args.particles {
            self.lab.set_particle_count(particles);
        }
        if let Some(cp) = args.compute_particles {
            self.tier4.set_compute_particle_count(cp);
        }
        if let Some(wind) = args.wind {
            self.tier4.set_wind_strength(wind);
        }
        if args.fire_at_cloth && self.scene == SceneKind::Tier4Arena {
            let eye = self.rig.eye();
            let dir = (Vec3::new(-0.35, -0.05, 0.48) - eye).normalize_or(Vec3::NEG_Z);
            let _ = self.tier4.fire_cannon(Ray::new(eye, dir));
        }
        if args.fire_cannon && self.scene == SceneKind::Tier4Arena {
            let eye = self.rig.eye();
            let _ = self.tier4.fire_cannon_at_citadel(eye);
        }
        if args.wireframe {
            self.lab.set_wireframe(true);
        }
        if args.no_shadows {
            self.lab.set_shadows(false);
            self.tier2.scene.directional_light.cast_shadow = false;
            for spot in self.tier2.scene.spot_lights_mut() {
                spot.cast_shadow = false;
            }
            self.tier3.scene.directional_light.cast_shadow = false;
            for pt in self.tier3.scene.point_lights_mut() {
                pt.cast_shadow = false;
            }
            self.tier4.scene.directional_light.cast_shadow = false;
        }
        if let Some(idx) = args.focus {
            self.set_scene(SceneKind::Materials);
            self.focus_swatch(idx, true);
        }
        if let Some(postfx) = args.postfx {
            self.postfx_enabled = postfx;
        }
        let cam = self.rig.camera(1408.0 / 768.0);
        self.lab.step(0.0, self.time);
        self.tier2.step(0.0, self.time);
        self.tier3.step(0.0, self.time, &cam);
        self.tier4.step(0.0);
        self.refresh_cpu_render_stats();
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

    fn sync_tier3_for_aspect(&mut self, aspect: f32) {
        if self.scene == SceneKind::Tier3Studio {
            let cam = self.rig.camera(aspect);
            self.tier3.sync_overlays(&cam);
        }
    }

    fn refresh_cpu_render_stats(&mut self) {
        let cam = self.rig.camera(1408.0 / 768.0);
        let active = self.active_scene();
        let shadow_tiles = estimate_scene_shadow_tiles(active);
        let batches = usize::from(self.render_stats.cached_batches.max(3) as u16);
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
            snap.particles = snap.particles.saturating_add(cp);
            snap.triangles = snap.triangles.saturating_add(u64::from(cp) * 2);
        }
        self.render_stats = snap;
    }

    fn set_scene(&mut self, scene: SceneKind) {
        if self.scene == scene {
            return;
        }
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
        let home = scene.home_camera();
        self.rig.fov_y = home.fov_y;
        self.reset_camera();
        self.sync_tier3_for_aspect(1408.0 / 768.0);
        self.refresh_cpu_render_stats();
    }

    fn reset_camera(&mut self) {
        self.gallery.focused = None;
        let home = self.scene.home_camera();
        self.rig.fov_y = home.fov_y;
        self.rig
            .fly_to(home.focus, home.yaw, home.pitch, home.distance);
    }

    fn focus_swatch(&mut self, index: usize, snap: bool) {
        let Some(target) = self.gallery.select_and_focus(index, 0.0, 3.8) else {
            return;
        };
        if snap {
            self.rig
                .snap_to(target.focus, target.yaw, target.pitch, target.distance);
        } else {
            self.rig
                .fly_to(target.focus, target.yaw, target.pitch, target.distance);
        }
    }

    fn toggle_turntable(&mut self) {
        self.auto_orbit = !self.auto_orbit;
    }

    fn trigger_rebuild_or_wave(&mut self) {
        match self.scene {
            SceneKind::Sculpture => {
                let _ = self.relic.trigger_spiral_rebuild();
            }
            SceneKind::Materials => self.gallery.wave(),
            SceneKind::Tier1Lab => self.lab.surge_plasma(),
            SceneKind::Tier2Lab => {
                let (_, clip_name) = self.tier2.crossfade_next_clip();
                println!("postfx: crossfaded GLB kinetic arm -> clip '{clip_name}'");
            }
            SceneKind::Tier3Studio => {
                let preset = self.tier3.cycle_env_preset();
                println!("studio: HDR Environment = '{}'", preset.full_name());
            }
            SceneKind::Tier4Arena => {
                self.tier4.reset();
                self.tier4_needs_gpu_reset = true;
                self.refresh_cpu_render_stats();
                println!("physics: Arena reset");
            }
        }
    }

    fn toggle_postfx(&mut self) -> bool {
        self.postfx_enabled = !self.postfx_enabled;
        self.postfx_enabled
    }

    fn toggle_bloom(&mut self) -> bool {
        self.postfx_enabled = true;
        self.postfx_config.bloom.enabled = !self.postfx_config.bloom.enabled;
        self.postfx_config.bloom.enabled
    }

    fn toggle_ssao(&mut self) -> bool {
        self.postfx_enabled = true;
        self.postfx_config.ssao.enabled = !self.postfx_config.ssao.enabled;
        self.postfx_config.ssao.enabled
    }

    fn cycle_tone_mapping(&mut self) -> ToneMapping {
        self.postfx_enabled = true;
        self.postfx_config.tone_mapping = next_tone_mapping(self.postfx_config.tone_mapping);
        self.postfx_config.tone_mapping
    }

    fn toggle_fxaa(&mut self) -> bool {
        self.postfx_enabled = true;
        self.postfx_config.fxaa = !self.postfx_config.fxaa;
        self.postfx_config.fxaa
    }

    fn step_exposure(&mut self, up: bool, fine: bool) -> f32 {
        self.postfx_enabled = true;
        let delta = if fine { 0.05 } else { 0.15 };
        let signed = if up { delta } else { -delta };
        self.postfx_config.exposure =
            (self.postfx_config.exposure + signed).clamp(MIN_TIER2_EXPOSURE, MAX_TIER2_EXPOSURE);
        self.postfx_config.exposure
    }

    fn crossfade_tier2_clip(&mut self) -> &'static str {
        self.tier2.crossfade_next_clip().1
    }

    fn toggle_wireframe(&mut self) {
        if self.scene == SceneKind::Tier1Lab {
            self.lab.set_wireframe(!self.lab.wireframe());
            self.refresh_cpu_render_stats();
        }
    }

    fn trigger_shatter_all(&mut self) {
        if self.scene == SceneKind::Sculpture {
            let _ = self.relic.shatter_all();
        }
    }

    fn step_lights(&mut self, up: bool, fine: bool) -> usize {
        let next = step_light_count(self.lab.light_count(), up, fine);
        self.lab.set_light_count(next);
        self.refresh_cpu_render_stats();
        next
    }

    fn step_particles(&mut self, up: bool, fine: bool) -> usize {
        let next = step_particle_count(self.lab.particle_count(), up, fine);
        self.lab.set_particle_count(next);
        self.refresh_cpu_render_stats();
        next
    }

    fn orbit_drag(&mut self, dx: f32, dy: f32) {
        if self.scene == SceneKind::Tier3Studio && self.tier3.is_dragging_gizmo() {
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

    /// Tests whether a left-button press at `(x, y)` initiates a 3D [`TransformControls`] gizmo
    /// handle drag in Scene 5 (`Tier3Studio`). When `true`, camera orbit is suppressed.
    fn begin_pointer_down(&mut self, x: f32, y: f32, width: f32, height: f32) -> bool {
        if self.scene != SceneKind::Tier3Studio || width <= 0.0 || height <= 0.0 {
            return false;
        }
        let cam = self.rig.camera(width / height);
        let ray = cam.screen_ray(x, y, width, height);
        self.tier3.begin_gizmo_drag(&ray, &cam)
    }

    /// Updates an active Scene 5 [`TransformControls`] handle drag at `(x, y)`.
    fn update_gizmo_pointer_drag(&mut self, x: f32, y: f32, width: f32, height: f32) -> bool {
        if self.scene != SceneKind::Tier3Studio
            || !self.tier3.is_dragging_gizmo()
            || width <= 0.0
            || height <= 0.0
        {
            return false;
        }
        let cam = self.rig.camera(width / height);
        let ray = cam.screen_ray(x, y, width, height);
        self.tier3.update_gizmo_drag(&ray, &cam)
    }

    /// Finishes any active Scene 5 [`TransformControls`] handle drag.
    fn end_pointer_up(&mut self) -> bool {
        self.tier3.end_gizmo_drag()
    }

    fn update_hover(&mut self, x: f32, y: f32, width: f32, height: f32) {
        if width <= 0.0 || height <= 0.0 {
            self.hovered_node = None;
            self.hovered_swatch = None;
            self.lab.clear_hover();
            self.tier2.clear_hover();
            self.tier3.clear_hover();
            return;
        }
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
                self.hovered_node = self.lab.update_hover(&ray).map(|h| h.node);
                self.hovered_swatch = None;
            }
            SceneKind::Tier2Lab => {
                let ray = cam.screen_ray(x, y, width, height);
                self.hovered_node = self.tier2.update_hover(&ray).map(|h| h.node);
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
                    self.focus_swatch(idx, false);
                    let s = &self.gallery.swatches[idx];
                    println!(
                        "focused '{}' (metallic={:.2}, roughness={:.2}, emissive={:.2})",
                        s.name,
                        s.live_material.metallic,
                        s.live_material.roughness,
                        s.live_material.emissive
                    );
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
                let Some(hit) = self.lab.record_click(&ray) else {
                    return 0;
                };
                let face = hit
                    .face_index
                    .map_or_else(|| String::from("-"), |f| f.to_string());
                println!(
                    "hit '{}' face={face} uv=({:.3}, {:.3}) normal=({:.2}, {:.2}, {:.2}) dist={:.2}",
                    hit.name,
                    hit.uv.x,
                    hit.uv.y,
                    hit.normal.x,
                    hit.normal.y,
                    hit.normal.z,
                    hit.distance
                );
                1
            }
            SceneKind::Tier2Lab => {
                let ray = cam.screen_ray(x, y, width, height);
                let Some(hit) = self.tier2.record_click(&ray) else {
                    return 0;
                };
                let face = hit
                    .face_index
                    .map_or_else(|| String::from("-"), |f| f.to_string());
                println!(
                    "hit '{}' face={face} uv=({:.3}, {:.3}) normal=({:.2}, {:.2}, {:.2}) dist={:.2}",
                    hit.name,
                    hit.uv.x,
                    hit.uv.y,
                    hit.normal.x,
                    hit.normal.y,
                    hit.normal.z,
                    hit.distance
                );
                1
            }
            SceneKind::Tier3Studio => {
                let ray = cam.screen_ray(x, y, width, height);
                match self.tier3.select_at_ray(&ray, &cam) {
                    Some(idx) => {
                        let hero = &self.tier3.heroes()[idx];
                        println!(
                            "selected '{}' ({}) — {}",
                            hero.name, hero.badge, hero.summary
                        );
                        1
                    }
                    None => 0,
                }
            }
            SceneKind::Tier4Arena => {
                let ray = cam.screen_ray(x, y, width, height);
                let _ = self.tier4.fire_cannon(ray);
                self.refresh_cpu_render_stats();
                1
            }
        }
    }

    fn step(&mut self, raw_dt: f32, pointer_dragging: bool) {
        self.frame_stats.record_frame(raw_dt);
        let dt = raw_dt.clamp(0.0, 0.05);
        self.time += dt;
        if self.auto_orbit && !pointer_dragging && !self.tier3.is_dragging_gizmo() {
            self.rig.yaw.target += dt * 0.24;
        }
        self.rig.step(dt);
        let cam = self.rig.camera(1408.0 / 768.0);
        self.relic.step(dt, self.hovered_node, self.time);
        self.gallery.step(dt, self.hovered_swatch, false, self.time);
        self.lab.step(dt, self.time);
        self.tier2.step(dt, self.time);
        self.tier3.step(dt, self.time, &cam);
        if self.scene == SceneKind::Tier4Arena {
            self.tier4.step(dt);
        }
    }

    fn format_window_title(&self) -> String {
        let fps = self.frame_stats.smoothed_fps();
        let ms = self.frame_stats.frame_ms();
        let rs = self.render_stats;
        match self.scene {
            SceneKind::Tier2Lab => {
                let fx = if self.postfx_enabled {
                    format!(
                        "{} EV {:.2}",
                        tone_mapping_label(self.postfx_config.tone_mapping),
                        self.postfx_config.exposure
                    )
                } else {
                    String::from("PostFX Off")
                };
                format!(
                    "Relic — {} · {:.0} FPS · {:.2} ms · {} draws · {} tris · {} culled · {} LODs · {}",
                    self.scene.label(),
                    fps,
                    ms,
                    rs.draw_calls,
                    format_compact_u64(rs.triangles),
                    rs.culled_meshes,
                    rs.active_lods,
                    fx,
                )
            }
            SceneKind::Tier3Studio => {
                let hero_label = self
                    .tier3
                    .selected_hero()
                    .map_or("None", |i| self.tier3.heroes()[i].name);
                format!(
                    "Relic — {} · {:.0} FPS · {:.2} ms · {} · blur {:.2} · {:?} ({:?}) · {} · {} shadows",
                    self.scene.label(),
                    fps,
                    ms,
                    self.tier3.env_preset().label(),
                    self.tier3.skybox_blur(),
                    self.tier3.gizmo_mode(),
                    self.tier3.gizmo_space(),
                    hero_label,
                    rs.shadow_tiles,
                )
            }
            SceneKind::Tier4Arena => format!(
                "Relic — {} · {:.0} FPS · {:.2} ms · {} bodies · {} contacts · {} tris · {} particles",
                self.scene.label(),
                fps,
                ms,
                self.tier4.body_count(),
                self.tier4.active_contact_count(),
                format_compact_u64(rs.triangles),
                format_particle_count(rs.particles as usize),
            ),
            _ => {
                let lights = match self.scene {
                    SceneKind::Tier1Lab => self.lab.light_count() as u32,
                    _ => rs.active_lights,
                };
                let particles = match self.scene {
                    SceneKind::Tier1Lab => self.lab.particle_count(),
                    _ => rs.particles as usize,
                };
                format!(
                    "Relic — {} · {:.0} FPS · {:.2} ms · {} draws · {} tris · {} lights · {} particles",
                    self.scene.label(),
                    fps,
                    ms,
                    rs.draw_calls,
                    format_compact_u64(rs.triangles),
                    lights,
                    format_particle_count(particles),
                )
            }
        }
    }

    fn format_perf_line(&self) -> String {
        let snap = self.frame_stats.snapshot(self.render_stats);
        let rs = snap.render;
        format!(
            "[perf] {:.0} FPS (avg {:.2} ms, max {:.2} ms) · draws={} instances={} culled={} lods={} tris={} · lights={} shadows={} · particles={} sprites={} lines={} · batches={} textures={}",
            snap.smoothed_fps,
            snap.avg_ms,
            snap.max_ms,
            rs.draw_calls,
            rs.instances,
            rs.culled_meshes,
            rs.active_lods,
            format_compact_u64(rs.triangles),
            rs.active_lights,
            rs.shadow_tiles,
            format_particle_count(rs.particles as usize),
            rs.sprites,
            rs.lines,
            rs.cached_batches,
            rs.cached_textures,
        )
    }
}

fn write_png(path: &Path, width: u32, height: u32, rgba: &[u8]) -> Result<(), Box<dyn Error>> {
    if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir)?;
    }
    let file = std::io::BufWriter::new(std::fs::File::create(path)?);
    let mut encoder = png::Encoder::new(file, width, height);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    encoder.write_header()?.write_image_data(rgba)?;
    Ok(())
}

fn run_headless_snap(args: &Args, out: &Path) -> Result<(), Box<dyn Error>> {
    // No `with_texture_compression`: snapshots keep decoded textures to match across machines.
    let options = GpuContextOptions::new().with_compute(cfg!(feature = "compute"));
    let gpu = GpuContext::headless_with(options)?;

    let target = OffscreenTarget::new(
        &gpu.device,
        args.width,
        args.height,
        TargetFormats::default(),
    );
    let mut renderer = Renderer::new(&gpu.device, target.formats());
    let mut world = DemoWorld::new(args.scene, false);
    world.apply_cli(args);

    let mut composer = world.active_postfx().map(|cfg| {
        EffectComposer::with_config(
            &gpu.device,
            target.width(),
            target.height(),
            target.formats().samples,
            cfg,
        )
    });
    #[cfg(feature = "compute")]
    let scene_formats = composer
        .as_ref()
        .map_or_else(|| target.formats(), |c| c.hdr_target().formats());
    #[cfg(feature = "compute")]
    let mut compute_gpu = Tier4ComputeGpu::default();

    #[cfg(feature = "compute")]
    if world.scene == SceneKind::Tier4Arena {
        let mut init_enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("relic-demo-snap-compute-init"),
            });
        compute_gpu.prepare_and_step(
            &gpu.device,
            &gpu.queue,
            &mut init_enc,
            scene_formats,
            &world.tier4,
            0.0,
        );
        gpu.queue.submit([init_enc.finish()]);
    }

    let sim_frames = if args.shatter {
        let w = args.width as f32;
        let h = args.height as f32;
        let cam = world.rig.camera(w / h);
        for target_x in [-1.55_f32, 3.35_f32] {
            if let Some(tile_pos) = world
                .relic
                .tiles()
                .iter()
                .filter(|t| t.is_intact() && t.home_pos.z.abs() < 1e-4 && t.home_pos.y > 0.55)
                .min_by(|a, b| {
                    (a.home_pos.x - target_x)
                        .abs()
                        .total_cmp(&(b.home_pos.x - target_x).abs())
                })
                .map(|t| t.home_pos)
                && let Some([sx, sy]) = cam.project_to_screen(tile_pos, w, h)
            {
                let _ = world.click_at(sx, sy, w, h);
            }
        }
        Some(args.frames.unwrap_or(22))
    } else if args.pulse {
        world.trigger_rebuild_or_wave();
        Some(args.frames.unwrap_or(14))
    } else if let Some(n_frames) = args.frames {
        Some(n_frames)
    } else if world.scene == SceneKind::Tier4Arena {
        Some(38)
    } else {
        world.step(0.0, false);
        None
    };

    if let Some(count) = sim_frames {
        for frame_idx in 0..count {
            if args.fire_cannon && world.scene == SceneKind::Tier4Arena && frame_idx == 114 {
                let eye = world.rig.eye();
                let banner_aim = Vec3::new(-0.15, 0.91, 0.25);
                let dir = (banner_aim - eye).normalize_or(Vec3::NEG_Z);
                let _ = world.tier4.fire_cannon(Ray::new(eye, dir));
            }
            world.step(1.0 / 60.0, false);
            #[cfg(feature = "compute")]
            if world.scene == SceneKind::Tier4Arena {
                let mut step_enc =
                    gpu.device
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("relic-demo-snap-compute-step"),
                        });
                compute_gpu.prepare_and_step(
                    &gpu.device,
                    &gpu.queue,
                    &mut step_enc,
                    scene_formats,
                    &world.tier4,
                    1.0 / 60.0,
                );
                gpu.queue.submit([step_enc.finish()]);
            }
        }
    }

    world.sync_tier3_for_aspect(target.aspect());
    let camera = world.rig.camera(target.aspect());
    let mut encoder = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("relic-demo-snap-encoder"),
        });

    #[cfg(feature = "compute")]
    if world.scene == SceneKind::Tier4Arena {
        compute_gpu.prepare_and_step(
            &gpu.device,
            &gpu.queue,
            &mut encoder,
            scene_formats,
            &world.tier4,
            0.0,
        );
    }

    if let Some(composer) = &mut composer {
        renderer.encode_with_composer_and_custom_draws(
            composer,
            &gpu.device,
            &gpu.queue,
            &mut encoder,
            world.active_scene(),
            &camera,
            &target,
            |_r, _pass| {
                #[cfg(feature = "compute")]
                if world.scene == SceneKind::Tier4Arena {
                    compute_gpu.draw_into(&gpu.queue, _r, _pass, &camera, &world.tier4);
                }
            },
        );
    } else {
        renderer.encode_into_with_custom_draws(
            &gpu.device,
            &gpu.queue,
            &mut encoder,
            world.active_scene(),
            &camera,
            &target,
            |_r, _pass| {
                #[cfg(feature = "compute")]
                if world.scene == SceneKind::Tier4Arena {
                    compute_gpu.draw_into(&gpu.queue, _r, _pass, &camera, &world.tier4);
                }
            },
        );
    }

    gpu.queue.submit([encoder.finish()]);
    world.render_stats = snapshot_from_gpu_stats(renderer.stats());
    let rgba = target.read_rgba(&gpu.device, &gpu.queue)?;
    write_png(out, target.width(), target.height(), &rgba)?;
    println!(
        "wrote {} ({}x{}, scene={}, postfx={}, draws={}, tris={}, shadows={}, particles={})",
        out.display(),
        target.width(),
        target.height(),
        world.scene.label(),
        world.postfx_enabled,
        world.render_stats.draw_calls,
        world.render_stats.triangles,
        world.render_stats.shadow_tiles,
        world.render_stats.particles,
    );
    Ok(())
}

/// Windowed swapchain + zero-copy 4× MSAA [`EmbeddedViewport`].
///
/// Field order ensures `surface` drops before `window`.
struct WindowGpu {
    surface: wgpu::Surface<'static>,
    surface_config: wgpu::SurfaceConfiguration,
    device: wgpu::Device,
    queue: wgpu::Queue,
    viewport: EmbeddedViewport,
    #[cfg(feature = "compute")]
    compute: Tier4ComputeGpu,
    window: Arc<Window>,
}

impl WindowGpu {
    fn new(window: Arc<Window>) -> Result<Self, Box<dyn Error>> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let surface = instance.create_surface(window.clone())?;
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            ..Default::default()
        }))
        .map_err(|e| RenderError::NoAdapter(e.to_string()))?;

        #[cfg(feature = "compute")]
        let required_limits = wgpu::Limits::default().using_resolution(adapter.limits());
        #[cfg(not(feature = "compute"))]
        let required_limits = wgpu::Limits::downlevel_defaults().using_resolution(adapter.limits());

        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("relic-demo-device"),
            // Optional: only what this adapter offers, and textures decode to RGBA8 without it.
            required_features: supported_texture_compression(&adapter),
            required_limits,
            ..Default::default()
        }))
        .map_err(|e| RenderError::RequestDevice(e.to_string()))?;

        let caps = surface.get_capabilities(&adapter);
        let surface_format = caps
            .formats
            .iter()
            .copied()
            .find(wgpu::TextureFormat::is_srgb)
            .or_else(|| caps.formats.first().copied())
            .ok_or("surface reported no supported formats")?;
        let alpha_mode = caps
            .alpha_modes
            .first()
            .copied()
            .unwrap_or(wgpu::CompositeAlphaMode::Auto);

        let max_dim = device.limits().max_texture_dimension_2d.max(1);
        let size = window.inner_size();
        let width = size.width.clamp(1, max_dim);
        let height = size.height.clamp(1, max_dim);

        let surface_config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format: surface_format,
            width,
            height,
            present_mode: wgpu::PresentMode::AutoVsync,
            desired_maximum_frame_latency: 2,
            alpha_mode,
            view_formats: Vec::new(),
            color_space: wgpu::SurfaceColorSpace::Auto,
        };
        surface.configure(&device, &surface_config);

        let viewport = EmbeddedViewport::new(&device);

        Ok(Self {
            surface,
            surface_config,
            device,
            queue,
            viewport,
            #[cfg(feature = "compute")]
            compute: Tier4ComputeGpu::default(),
            window,
        })
    }

    fn resize(&mut self, new_size: PhysicalSize<u32>) {
        if new_size.width == 0 || new_size.height == 0 {
            return;
        }
        let max_dim = self.device.limits().max_texture_dimension_2d.max(1);
        let width = new_size.width.clamp(1, max_dim);
        let height = new_size.height.clamp(1, max_dim);
        if self.surface_config.width == width && self.surface_config.height == height {
            return;
        }
        self.surface_config.width = width;
        self.surface_config.height = height;
        self.surface.configure(&self.device, &self.surface_config);
    }

    fn reconfigure(&mut self) {
        self.surface.configure(&self.device, &self.surface_config);
    }

    fn draw_frame(&mut self, world: &mut DemoWorld, dt: f32) {
        #[cfg(not(feature = "compute"))]
        let _ = dt;

        let (frame, suboptimal) = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(frame) => (frame, false),
            wgpu::CurrentSurfaceTexture::Suboptimal(frame) => (frame, true),
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                self.reconfigure();
                return;
            }
            wgpu::CurrentSurfaceTexture::Occluded
            | wgpu::CurrentSurfaceTexture::Timeout
            | wgpu::CurrentSurfaceTexture::Validation => return,
        };

        let (px_w, px_h) = (self.surface_config.width, self.surface_config.height);
        let aspect = px_w as f32 / px_h.max(1) as f32;
        world.sync_tier3_for_aspect(aspect);
        let camera = world.rig.camera(aspect);
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("relic-demo-frame-encoder"),
            });
        self.viewport.set_post_processing(world.active_postfx());

        if world.tier4_needs_gpu_reset {
            world.tier4_needs_gpu_reset = false;
            #[cfg(feature = "compute")]
            self.compute.reset_simulation();
        }

        #[cfg(feature = "compute")]
        if world.scene == SceneKind::Tier4Arena {
            let scene_formats = self.viewport.active_scene_formats();
            self.compute.prepare_and_step(
                &self.device,
                &self.queue,
                &mut encoder,
                scene_formats,
                &world.tier4,
                dt,
            );
        }

        #[cfg(feature = "compute")]
        let compute_ref = &self.compute;
        let queue_ref = &self.queue;
        let _ = queue_ref;

        self.viewport.encode_frame_with_custom_draws(
            &self.device,
            &self.queue,
            &mut encoder,
            world.active_scene(),
            &camera,
            (px_w, px_h),
            self.surface_config.format,
            |_r, _pass| {
                #[cfg(feature = "compute")]
                if world.scene == SceneKind::Tier4Arena {
                    compute_ref.draw_into(queue_ref, _r, _pass, &camera, &world.tier4);
                }
            },
        );
        world.render_stats = snapshot_from_gpu_stats(self.viewport.stats());

        let frame_view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("relic-demo-present-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &frame_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            let (w, h) = (px_w as f32, px_h as f32);
            let encode_srgb = !self.surface_config.format.is_srgb();
            self.viewport.blit(
                &self.queue,
                &mut pass,
                [0.0, 0.0, w, h],
                [w, h],
                self.surface_config.format,
                encode_srgb,
            );
        }

        self.queue.submit([encoder.finish()]);
        self.window.pre_present_notify();
        self.queue.present(frame);

        if suboptimal {
            self.reconfigure();
        }
    }
}

struct DemoApp {
    initial_size: (u32, u32),
    world: DemoWorld,
    gpu: Option<WindowGpu>,
    init_error: Option<Box<dyn Error>>,
    last_frame: Instant,
    title_accum: f32,
    perf_log_enabled: bool,
    perf_log_accum: f32,
    cursor_pos: Option<Vec2>,
    left_down: bool,
    right_down: bool,
    left_press_pos: Option<Vec2>,
    left_dragged: bool,
    gizmo_dragging: bool,
    modifiers: ModifiersState,
    occluded: bool,
}

impl DemoApp {
    fn new(args: &Args) -> Self {
        let mut world = DemoWorld::new(args.scene, false);
        world.apply_cli(args);
        Self {
            initial_size: (args.width, args.height),
            world,
            gpu: None,
            init_error: None,
            last_frame: Instant::now(),
            title_accum: TITLE_UPDATE_INTERVAL_SECS,
            perf_log_enabled: args.perf,
            perf_log_accum: 0.0,
            cursor_pos: None,
            left_down: false,
            right_down: false,
            left_press_pos: None,
            left_dragged: false,
            gizmo_dragging: false,
            modifiers: ModifiersState::empty(),
            occluded: false,
        }
    }

    fn is_dragging(&self) -> bool {
        (self.left_down && self.left_dragged) || self.right_down || self.gizmo_dragging
    }

    fn refresh_window_title_now(&mut self) {
        self.title_accum = 0.0;
        if let Some(gpu) = &self.gpu {
            gpu.window.set_title(&self.world.format_window_title());
        }
    }

    fn print_stress_status(&self) {
        println!(
            "raycast: {} lights · {} particles · {:.0} FPS ({:.2} ms/frame)",
            self.world.lab.light_count(),
            format_particle_count(self.world.lab.particle_count()),
            self.world.frame_stats.smoothed_fps(),
            self.world.frame_stats.frame_ms(),
        );
    }
}

impl ApplicationHandler for DemoApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.gpu.is_some() {
            return;
        }
        let attrs = WindowAttributes::default()
            .with_title(WINDOW_TITLE)
            .with_inner_size(LogicalSize::new(
                f64::from(self.initial_size.0),
                f64::from(self.initial_size.1),
            ));
        let window = match event_loop.create_window(attrs) {
            Ok(w) => Arc::new(w),
            Err(e) => {
                self.init_error = Some(Box::new(e));
                event_loop.exit();
                return;
            }
        };
        match WindowGpu::new(window) {
            Ok(gpu) => {
                println!("{CONTROL_LEGEND}");
                self.last_frame = Instant::now();
                gpu.window.request_redraw();
                self.gpu = Some(gpu);
            }
            Err(e) => {
                self.init_error = Some(e);
                event_loop.exit();
            }
        }
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Occluded(occluded) => {
                self.occluded = occluded;
                if !occluded && let Some(gpu) = &self.gpu {
                    self.last_frame = Instant::now();
                    gpu.window.request_redraw();
                }
            }
            WindowEvent::Resized(size) => {
                if let Some(gpu) = &mut self.gpu {
                    gpu.resize(size);
                    gpu.window.request_redraw();
                }
            }
            WindowEvent::ModifiersChanged(mods) => {
                self.modifiers = mods.state();
            }
            WindowEvent::CursorMoved {
                position: PhysicalPosition { x, y },
                ..
            } => {
                let next = Vec2::new(x as f32, y as f32);
                let (vw, vh) = self.gpu.as_ref().map_or((1408.0, 768.0), |g| {
                    (
                        g.surface_config.width as f32,
                        g.surface_config.height as f32,
                    )
                });
                if self.gizmo_dragging {
                    self.left_dragged = true;
                    let _ = self.world.update_gizmo_pointer_drag(next.x, next.y, vw, vh);
                } else if let Some(prev) = self.cursor_pos {
                    let delta = next - prev;
                    if self.right_down || (self.left_down && self.modifiers.shift_key()) {
                        self.left_dragged = true;
                        self.world.pan_drag(delta.x, delta.y, vw, vh);
                    } else if self.left_down {
                        if let Some(press) = self.left_press_pos
                            && next.distance(press) >= CLICK_DRAG_THRESHOLD_PX
                        {
                            self.left_dragged = true;
                        }
                        if self.left_dragged {
                            self.world.orbit_drag(delta.x, delta.y);
                        }
                    } else {
                        self.world.update_hover(next.x, next.y, vw, vh);
                    }
                } else {
                    self.world.update_hover(next.x, next.y, vw, vh);
                }
                self.cursor_pos = Some(next);
            }
            WindowEvent::MouseInput { state, button, .. } => match (button, state) {
                (MouseButton::Left, ElementState::Pressed) => {
                    self.left_down = true;
                    self.left_press_pos = self.cursor_pos;
                    self.left_dragged = false;
                    self.gizmo_dragging = false;
                    if !self.modifiers.shift_key()
                        && let Some(pos) = self.cursor_pos
                    {
                        let (vw, vh) = self.gpu.as_ref().map_or((1408.0, 768.0), |g| {
                            (
                                g.surface_config.width as f32,
                                g.surface_config.height as f32,
                            )
                        });
                        if self.world.begin_pointer_down(pos.x, pos.y, vw, vh) {
                            self.gizmo_dragging = true;
                        }
                    }
                }
                (MouseButton::Left, ElementState::Released) => {
                    if self.gizmo_dragging {
                        let _ = self.world.end_pointer_up();
                    } else if self.left_down
                        && !self.left_dragged
                        && !self.modifiers.shift_key()
                        && let (Some(pos), Some(gpu)) = (self.cursor_pos, &self.gpu)
                    {
                        let vw = gpu.surface_config.width as f32;
                        let vh = gpu.surface_config.height as f32;
                        let _ = self.world.click_at(pos.x, pos.y, vw, vh);
                    }
                    self.left_down = false;
                    self.left_press_pos = None;
                    self.left_dragged = false;
                    self.gizmo_dragging = false;
                }
                (MouseButton::Right, ElementState::Pressed) => {
                    self.right_down = true;
                }
                (MouseButton::Right, ElementState::Released) => {
                    self.right_down = false;
                }
                _ => {}
            },
            WindowEvent::MouseWheel { delta, .. } => {
                let factor = match delta {
                    MouseScrollDelta::LineDelta(_, y) => (-y * 0.12).exp(),
                    MouseScrollDelta::PixelDelta(pos) => (-pos.y as f32 * 0.0025).exp(),
                };
                self.world.zoom_wheel(factor);
            }
            WindowEvent::KeyboardInput { event, .. }
                if event.state == ElementState::Pressed && !event.repeat =>
            {
                let fine = self.modifiers.shift_key();
                match event.physical_key {
                    PhysicalKey::Code(KeyCode::Escape) => event_loop.exit(),
                    PhysicalKey::Code(KeyCode::KeyR) => {
                        self.world.trigger_rebuild_or_wave();
                        self.refresh_window_title_now();
                    }
                    PhysicalKey::Code(KeyCode::KeyX) => self.world.trigger_shatter_all(),
                    PhysicalKey::Code(KeyCode::Space) => {
                        if self.world.scene == SceneKind::Tier4Arena {
                            let eye = self.world.rig.eye();
                            let _ = self.world.tier4.fire_cannon_at_citadel(eye);
                            self.world.refresh_cpu_render_stats();
                            println!(
                                "physics: Fired cannonball #{} ({} active bodies)",
                                self.world.tier4.shots_fired(),
                                self.world.tier4.body_count()
                            );
                            self.refresh_window_title_now();
                        } else {
                            self.world.toggle_turntable();
                        }
                    }
                    PhysicalKey::Code(KeyCode::Digit1) => {
                        self.world.set_scene(SceneKind::Sculpture);
                        self.refresh_window_title_now();
                    }
                    PhysicalKey::Code(KeyCode::Digit2) => {
                        self.world.set_scene(SceneKind::Materials);
                        self.refresh_window_title_now();
                    }
                    PhysicalKey::Code(KeyCode::Digit3) => {
                        self.world.set_scene(SceneKind::Tier1Lab);
                        self.refresh_window_title_now();
                    }
                    PhysicalKey::Code(KeyCode::Digit4) => {
                        self.world.set_scene(SceneKind::Tier2Lab);
                        self.refresh_window_title_now();
                    }
                    PhysicalKey::Code(KeyCode::Digit5) => {
                        self.world.set_scene(SceneKind::Tier3Studio);
                        self.refresh_window_title_now();
                    }
                    PhysicalKey::Code(KeyCode::Digit6) => {
                        self.world.set_scene(SceneKind::Tier4Arena);
                        self.refresh_window_title_now();
                    }
                    PhysicalKey::Code(KeyCode::KeyB) => {
                        let on = self.world.toggle_bloom();
                        println!("postfx: HDR Bloom = {}", if on { "ON" } else { "OFF" });
                        self.refresh_window_title_now();
                    }
                    PhysicalKey::Code(KeyCode::KeyO) => {
                        let on = self.world.toggle_ssao();
                        println!("postfx: SSAO = {}", if on { "ON" } else { "OFF" });
                        self.refresh_window_title_now();
                    }
                    PhysicalKey::Code(KeyCode::KeyT) => {
                        let tm = self.world.cycle_tone_mapping();
                        println!("postfx: ToneMapping = {}", tone_mapping_label(tm));
                        self.refresh_window_title_now();
                    }
                    PhysicalKey::Code(KeyCode::KeyF) => {
                        let on = self.world.toggle_fxaa();
                        println!("postfx: FXAA = {}", if on { "ON" } else { "OFF" });
                        self.refresh_window_title_now();
                    }
                    PhysicalKey::Code(KeyCode::KeyV) => {
                        let on = self.world.toggle_postfx();
                        println!("postfx: EffectComposer = {}", if on { "ON" } else { "OFF" });
                        self.refresh_window_title_now();
                    }
                    PhysicalKey::Code(KeyCode::KeyC) => {
                        if self.world.scene == SceneKind::Tier4Arena {
                            let on = self.world.tier4.toggle_compute_cloth();
                            println!(
                                "physics: Zero-copy GpuSpringCloth = {}",
                                if on { "ON" } else { "OFF" }
                            );
                        } else {
                            let clip = self.world.crossfade_tier2_clip();
                            println!("postfx: crossfaded GLB arm -> '{clip}'");
                        }
                        self.refresh_window_title_now();
                    }
                    PhysicalKey::Code(KeyCode::KeyG) => {
                        if self.world.scene == SceneKind::Tier4Arena {
                            let on = self.world.tier4.toggle_compute_particles();
                            self.world.refresh_cpu_render_stats();
                            println!(
                                "physics: 1.05M WebGPU Compute Particles = {}",
                                if on { "ON" } else { "OFF" }
                            );
                            self.refresh_window_title_now();
                        }
                    }
                    PhysicalKey::Code(KeyCode::KeyW) => {
                        if self.world.scene == SceneKind::Tier3Studio {
                            self.world.tier3.set_gizmo_mode(GizmoMode::Translate);
                            println!("studio: GizmoMode = Translate");
                        } else {
                            self.world.toggle_wireframe();
                        }
                        self.refresh_window_title_now();
                    }
                    PhysicalKey::Code(KeyCode::KeyE) => {
                        if self.world.scene == SceneKind::Tier3Studio {
                            self.world.tier3.set_gizmo_mode(GizmoMode::Rotate);
                            println!("studio: GizmoMode = Rotate");
                            self.refresh_window_title_now();
                        }
                    }
                    PhysicalKey::Code(KeyCode::KeyS) => {
                        if self.world.scene == SceneKind::Tier3Studio {
                            self.world.tier3.set_gizmo_mode(GizmoMode::Scale);
                            println!("studio: GizmoMode = Scale");
                            self.refresh_window_title_now();
                        }
                    }
                    PhysicalKey::Code(KeyCode::KeyM) => {
                        if self.world.scene == SceneKind::Tier3Studio {
                            let next = next_gizmo_mode(self.world.tier3.gizmo_mode());
                            self.world.tier3.set_gizmo_mode(next);
                            println!("studio: GizmoMode = {next:?}");
                            self.refresh_window_title_now();
                        }
                    }
                    PhysicalKey::Code(KeyCode::KeyL) => {
                        if self.world.scene == SceneKind::Tier3Studio {
                            let space = self.world.tier3.toggle_gizmo_space();
                            println!("studio: GizmoSpace = {space:?}");
                            self.refresh_window_title_now();
                        }
                    }
                    PhysicalKey::Code(KeyCode::KeyH) => {
                        if self.world.scene == SceneKind::Tier3Studio {
                            let next = !self.world.tier3.show_helpers();
                            self.world.tier3.set_show_helpers(next);
                            println!(
                                "studio: Debug Helpers (Box / Light / BVH) = {}",
                                if next { "ON" } else { "OFF" }
                            );
                        }
                    }
                    PhysicalKey::Code(KeyCode::KeyI) => {
                        if self.world.scene == SceneKind::Tier3Studio {
                            let preset = self.world.tier3.cycle_env_preset();
                            println!("studio: HDR Environment = '{}'", preset.full_name());
                            self.refresh_window_title_now();
                        }
                    }
                    PhysicalKey::Code(KeyCode::Digit0) => self.world.reset_camera(),
                    PhysicalKey::Code(KeyCode::BracketLeft) => {
                        match self.world.scene {
                            SceneKind::Tier2Lab => {
                                let ev = self.world.step_exposure(false, fine);
                                println!("postfx: Exposure = {ev:.2} EV");
                            }
                            SceneKind::Tier3Studio => {
                                let step = if fine { 0.03 } else { 0.10 };
                                let next = (self.world.tier3.skybox_blur() - step).clamp(0.0, 1.0);
                                self.world.tier3.set_skybox_blur(next);
                                println!("studio: Skybox Blur = {next:.2}");
                            }
                            SceneKind::Tier4Arena => {
                                let step = if fine { 0.05 } else { 0.20 };
                                let next =
                                    (self.world.tier4.wind_strength() - step).clamp(0.0, 2.5);
                                self.world.tier4.set_wind_strength(next);
                                println!("physics: Cloth Wind = {next:.2}x");
                            }
                            _ => {
                                self.world.set_scene(SceneKind::Tier1Lab);
                                self.world.step_lights(false, fine);
                                self.print_stress_status();
                            }
                        }
                        self.refresh_window_title_now();
                    }
                    PhysicalKey::Code(KeyCode::BracketRight) => {
                        match self.world.scene {
                            SceneKind::Tier2Lab => {
                                let ev = self.world.step_exposure(true, fine);
                                println!("postfx: Exposure = {ev:.2} EV");
                            }
                            SceneKind::Tier3Studio => {
                                let step = if fine { 0.03 } else { 0.10 };
                                let next = (self.world.tier3.skybox_blur() + step).clamp(0.0, 1.0);
                                self.world.tier3.set_skybox_blur(next);
                                println!("studio: Skybox Blur = {next:.2}");
                            }
                            SceneKind::Tier4Arena => {
                                let step = if fine { 0.05 } else { 0.20 };
                                let next =
                                    (self.world.tier4.wind_strength() + step).clamp(0.0, 2.5);
                                self.world.tier4.set_wind_strength(next);
                                println!("physics: Cloth Wind = {next:.2}x");
                            }
                            _ => {
                                self.world.set_scene(SceneKind::Tier1Lab);
                                self.world.step_lights(true, fine);
                                self.print_stress_status();
                            }
                        }
                        self.refresh_window_title_now();
                    }
                    PhysicalKey::Code(KeyCode::Minus) => {
                        if self.world.scene == SceneKind::Tier4Arena {
                            let next = step_compute_particle_count(
                                self.world.tier4.compute_particle_count(),
                                false,
                                fine,
                            );
                            self.world.tier4.set_compute_particle_count(next);
                            self.world.refresh_cpu_render_stats();
                            println!(
                                "physics: Compute Particles = {}",
                                format_particle_count(next as usize)
                            );
                        } else {
                            self.world.set_scene(SceneKind::Tier1Lab);
                            self.world.step_particles(false, fine);
                            self.print_stress_status();
                        }
                        self.refresh_window_title_now();
                    }
                    PhysicalKey::Code(KeyCode::Equal) => {
                        if self.world.scene == SceneKind::Tier4Arena {
                            let next = step_compute_particle_count(
                                self.world.tier4.compute_particle_count(),
                                true,
                                fine,
                            );
                            self.world.tier4.set_compute_particle_count(next);
                            self.world.refresh_cpu_render_stats();
                            println!(
                                "physics: Compute Particles = {}",
                                format_particle_count(next as usize)
                            );
                        } else {
                            self.world.set_scene(SceneKind::Tier1Lab);
                            self.world.step_particles(true, fine);
                            self.print_stress_status();
                        }
                        self.refresh_window_title_now();
                    }
                    PhysicalKey::Code(KeyCode::F3) => {
                        self.perf_log_enabled = !self.perf_log_enabled;
                        self.perf_log_accum = 0.0;
                        if self.perf_log_enabled {
                            println!("{}", self.world.format_perf_line());
                        } else {
                            println!("[perf] telemetry logging paused (press F3 to resume)");
                        }
                    }
                    _ => {}
                }
            }
            WindowEvent::RedrawRequested => {
                let now = Instant::now();
                let dt = now.duration_since(self.last_frame).as_secs_f32();
                self.last_frame = now;
                let dragging = self.is_dragging();
                self.world.step(dt, dragging);
                if let Some(gpu) = &mut self.gpu {
                    gpu.draw_frame(&mut self.world, dt);
                    self.title_accum += dt;
                    if self.title_accum >= TITLE_UPDATE_INTERVAL_SECS {
                        self.title_accum = 0.0;
                        gpu.window.set_title(&self.world.format_window_title());
                    }
                    if self.perf_log_enabled {
                        self.perf_log_accum += dt;
                        if self.perf_log_accum >= PERF_LOG_INTERVAL_SECS {
                            self.perf_log_accum = 0.0;
                            println!("{}", self.world.format_perf_line());
                        }
                    }
                    if !self.occluded {
                        gpu.window.request_redraw();
                    }
                }
            }
            _ => {}
        }
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let args = parse_args_from(std::env::args().skip(1))?;
    if let Some(out) = &args.snap {
        return run_headless_snap(&args, out);
    }

    let event_loop = EventLoop::new()?;
    let mut app = DemoApp::new(&args);
    event_loop.run_app(&mut app)?;
    if let Some(err) = app.init_error {
        return Err(err);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use relic_example_scenes::{
        DEFAULT_COMPUTE_PARTICLES, DEFAULT_LAB_LIGHTS, DEFAULT_LAB_PARTICLES, LAB_TORUS_RADIUS,
    };

    #[test]
    fn click_shatters_gold_tiles_and_rebuild_reassembles_relic_sculpture() {
        let mut world = DemoWorld::new(SceneKind::Sculpture, false);
        assert!(world.postfx_enabled);
        let sculp_fx = world
            .active_postfx()
            .expect("PostFX on by default in Scene 1");
        assert_eq!(sculp_fx.tone_mapping, ToneMapping::Aces);
        assert!(sculp_fx.fxaa);
        assert!((sculp_fx.exposure - 1.04).abs() < 1e-6);
        assert!((sculp_fx.bloom.threshold - 0.90).abs() < 1e-6);
        assert!((sculp_fx.bloom.intensity - 0.28).abs() < 1e-6);
        assert!((sculp_fx.ssao.radius - 0.42).abs() < 1e-6);
        assert!((sculp_fx.ssao.intensity - 0.95).abs() < 1e-6);
        assert!(!world.toggle_postfx());
        assert!(world.active_postfx().is_none());
        assert!(world.toggle_postfx());
        assert!(world.active_postfx().is_some());

        let total = world.relic.tile_count();
        assert_eq!(total, 492);
        assert_eq!(world.relic.intact_count(), total);

        let (w, h) = (1408.0, 768.0);
        let cam = world.rig.camera(w / h);
        let target_tile = world
            .relic
            .tiles()
            .iter()
            .find(|t| t.home_pos.z.abs() < 1e-4 && t.home_pos.x.abs() < 1.5)
            .expect("front center tile");
        let [sx, sy] = cam
            .project_to_screen(target_tile.home_pos, w, h)
            .expect("tile projects to screen");

        world.update_hover(sx, sy, w, h);
        assert!(world.hovered_node.is_some());
        world.step(1.0 / 60.0, false);

        let shattered = world.click_at(sx, sy, w, h);
        assert_eq!(shattered, SHATTER_BITE);
        assert_eq!(world.relic.intact_count(), total - SHATTER_BITE);

        for _ in 0..20 {
            world.step(1.0 / 60.0, false);
        }

        world.trigger_rebuild_or_wave();
        for _ in 0..100 {
            world.step(1.0 / 60.0, false);
        }
        assert_eq!(world.relic.intact_count(), total);

        world.trigger_shatter_all();
        assert_eq!(world.relic.intact_count(), 0);
        world.step(0.05, false);
        world.trigger_rebuild_or_wave();
        for _ in 0..110 {
            world.step(1.0 / 60.0, false);
        }
        assert_eq!(world.relic.intact_count(), total);
    }

    #[test]
    fn materials_scene_click_flies_camera_to_focused_sphere() {
        let mut world = DemoWorld::new(SceneKind::Materials, false);
        let (w, h) = (1280.0, 760.0);
        let cam = world.rig.camera(w / h);
        let target_sphere = world.gallery.swatches[0].sphere_pos(0, world.time);
        let [sx, sy] = cam
            .project_to_screen(target_sphere, w, h)
            .expect("Liquid Gold sphere projects");

        let hit_count = world.click_at(sx, sy, w, h);
        assert_eq!(hit_count, 1);
        assert_eq!(world.gallery.focused, Some(0));

        for _ in 0..180 {
            world.step(1.0 / 60.0, false);
        }
        assert!(
            world
                .rig
                .focus
                .value
                .distance(world.gallery.swatches[0].sphere_home)
                < 1e-2
        );
        assert!((world.rig.distance.value - 3.8).abs() < 1e-2);

        world.reset_camera();
        assert_eq!(world.gallery.focused, None);
    }

    #[test]
    fn tier1_lab_composes_every_tier1_feature_and_picks_exact_triangles() {
        let mut world = DemoWorld::new(SceneKind::Tier1Lab, false);
        let scene = &world.lab.scene;

        assert!(scene.directional_light.cast_shadow);
        assert!(scene.hemisphere_light.is_some());
        assert_eq!(scene.point_lights().len(), DEFAULT_LAB_LIGHTS - 3);
        assert_eq!(scene.spot_lights().len(), 1);
        assert!(scene.spot_lights()[0].cast_shadow);
        assert!(scene.textures().len() >= 10);
        assert!(!scene.sprites().is_empty());
        assert!(!scene.lines().is_empty());
        assert_eq!(world.lab.total_scene_particles(), DEFAULT_LAB_PARTICLES);
        assert!(scene.meshes().iter().any(|m| m.shader.is_some()));
        assert!(scene.meshes().iter().any(|m| m.material.is_transparent()));

        let before = scene.point_lights()[0].position;
        for _ in 0..30 {
            world.step(1.0 / 60.0, false);
        }
        assert!(world.lab.scene.point_lights()[0].position.distance(before) > 0.3);

        world.toggle_wireframe();
        let wired = world
            .lab
            .scene
            .meshes()
            .iter()
            .filter(|m| m.material.wireframe)
            .count();
        assert_eq!(wired, 4);
        world.toggle_wireframe();
        assert!(
            world
                .lab
                .scene
                .meshes()
                .iter()
                .all(|m| !m.material.wireframe)
        );

        let (w, h) = (1408.0, 768.0);
        let cam = world.rig.camera(w / h);
        let torus = world.lab.torus_node();
        let center = world.lab.torus_hole_center();
        let ring_pt = center + Vec3::Y * LAB_TORUS_RADIUS;
        let [rx, ry] = cam.project_to_screen(ring_pt, w, h).expect("ring projects");
        let ray = cam.screen_ray(rx, ry, w, h);
        let hit = world.lab.pick(&ray).expect("ring hit");
        assert_eq!(hit.node, torus);
        assert_eq!(hit.name, "Torus");
        assert!(hit.face_index.is_some());
        assert!((hit.normal.length() - 1.0).abs() < 1e-3);
        assert!((0.0..=1.0).contains(&hit.uv.x) && (0.0..=1.0).contains(&hit.uv.y));

        let [cx, cy] = cam.project_to_screen(center, w, h).expect("hole projects");
        let through_hole = world.lab.pick(&cam.screen_ray(cx, cy, w, h));
        assert!(through_hole.is_none_or(|h| h.node != torus));

        assert_eq!(world.click_at(rx, ry, w, h), 1);
    }

    #[test]
    fn cli_and_steppers_drive_lights_particles_and_window_title_stats() {
        let args = parse_args_from([
            "--raycast",
            "--lights",
            "128",
            "--particles",
            "100_000",
            "--perf",
        ])
        .expect("valid stress CLI");
        assert_eq!(args.scene, SceneKind::Tier1Lab);
        assert_eq!(
            parse_args_from(["--tier1"]).expect("legacy tier1").scene,
            SceneKind::Tier1Lab
        );
        assert_eq!(
            parse_args_from(["--sculpture"]).expect("sculpture").scene,
            SceneKind::Sculpture
        );
        assert_eq!(
            parse_args_from(["--materials"]).expect("materials").scene,
            SceneKind::Materials
        );
        assert_eq!(args.lights, Some(128));
        assert_eq!(args.particles, Some(100_000));
        assert!(args.perf);
        assert!(parse_args_from(["--lights", "129"]).is_err());
        assert!(parse_args_from(["--particles", "250001"]).is_err());

        let mut world = DemoWorld::new(args.scene, false);
        world.apply_cli(&args);
        world.step(1.0 / 60.0, false);
        let title = world.format_window_title();
        assert!(title.starts_with("Relic — Raycast ·"));
        assert!(title.contains("60 FPS"));
        assert!(title.contains("128 lights"));
        assert!(title.contains("100.0k particles"));

        assert_eq!(world.step_lights(false, false), 112);
        assert_eq!(world.step_particles(true, false), 175_000);

        for scene in [
            SceneKind::Sculpture,
            SceneKind::Materials,
            SceneKind::Tier1Lab,
            SceneKind::Tier2Lab,
            SceneKind::Tier3Studio,
            SceneKind::Tier4Arena,
        ] {
            world.set_scene(scene);
            assert!(
                world.postfx_enabled && world.active_postfx().is_some(),
                "{scene:?} must enable PostFX by default"
            );
        }

        let no_fx = parse_args_from(["--sculpture", "--no-postfx"]).expect("no-postfx CLI");
        assert_eq!(no_fx.postfx, Some(false));
        let mut plain_world = DemoWorld::new(no_fx.scene, false);
        plain_world.apply_cli(&no_fx);
        assert!(!plain_world.postfx_enabled);
        assert!(plain_world.active_postfx().is_none());
    }

    #[test]
    fn tier2_cli_postfx_hotkeys_crossfade_and_stats_work() {
        let args = parse_args_from(["--animation", "--perf"]).expect("valid postfx/animation CLI");
        assert_eq!(args.scene, SceneKind::Tier2Lab);
        assert_eq!(
            parse_args_from(["--scene", "postfx"])
                .expect("scene postfx")
                .scene,
            SceneKind::Tier2Lab
        );
        assert_eq!(
            parse_args_from(["--tier2"]).expect("legacy tier2").scene,
            SceneKind::Tier2Lab
        );

        let mut world = DemoWorld::new(args.scene, false);
        world.apply_cli(&args);
        assert!(world.format_window_title().starts_with("Relic — PostFX ·"));
        assert!(world.active_postfx().is_some());
        assert_eq!(world.postfx_config.tone_mapping, ToneMapping::Aces);
        assert!(world.render_stats.culled_meshes > 0);
        assert!(world.render_stats.active_lods > 0);

        assert!(!world.toggle_bloom());
        assert!(world.toggle_bloom());
        assert!(!world.toggle_ssao());
        assert!(world.toggle_ssao());
        assert!(!world.toggle_fxaa());
        assert!(world.toggle_fxaa());

        assert_eq!(world.cycle_tone_mapping(), ToneMapping::AgX);
        assert_eq!(world.cycle_tone_mapping(), ToneMapping::Reinhard);
        assert_eq!(world.cycle_tone_mapping(), ToneMapping::None);
        assert_eq!(world.cycle_tone_mapping(), ToneMapping::Aces);

        let ev_up = world.step_exposure(true, false);
        assert!(ev_up > DEFAULT_TIER2_EXPOSURE);
        assert_eq!(world.crossfade_tier2_clip(), "Pulse");
        world.step(1.0 / 60.0, false);

        let perf_line = world.format_perf_line();
        assert!(perf_line.contains("culled=") && perf_line.contains("lods="));
    }

    #[test]
    fn tier3_gizmo_drag_suppresses_orbit_and_tier4_clicks_launch_cannonballs() {
        // 1. Scene 5 (`--studio` / `--tier3`): gold outline active + gizmo drag moves hero without orbiting camera!
        let args = parse_args_from(["--studio"]).expect("valid studio CLI");
        assert_eq!(args.scene, SceneKind::Tier3Studio);
        assert_eq!(
            parse_args_from(["--tier3"]).expect("legacy tier3").scene,
            SceneKind::Tier3Studio
        );
        let mut world = DemoWorld::new(args.scene, false);
        world.apply_cli(&args);
        assert!(world.format_window_title().starts_with("Relic — Studio ·"));
        assert!(world.active_postfx().expect("postfx on").outline.enabled);
        assert_eq!(world.render_stats.shadow_tiles, 9); // 3 CSM cascades + 6 point faces

        let (w, h) = (1408.0, 768.0);
        let cam = world.rig.camera(w / h);
        let hero0_node = world.tier3.heroes()[0].node;
        let hero0_start = world.tier3.scene.world_position(hero0_node);
        let handle_len = world.tier3.gizmo.gizmo_scale(hero0_start, &cam);
        let [gx, gy] = cam
            .project_to_screen(hero0_start + Vec3::X * (0.65 * handle_len), w, h)
            .expect("+X gizmo shaft projects");
        let [gx2, gy2] = cam
            .project_to_screen(hero0_start + Vec3::X * (1.15 * handle_len), w, h)
            .expect("+X drag destination projects");

        let yaw_before = world.rig.yaw.target;
        assert!(world.begin_pointer_down(gx, gy, w, h));
        world.orbit_drag(80.0, 20.0);
        assert!(
            (world.rig.yaw.target - yaw_before).abs() < 1e-6,
            "camera orbit must be suppressed while dragging a TransformControls handle"
        );
        assert!(world.update_gizmo_pointer_drag(gx2, gy2, w, h));
        assert!(world.end_pointer_up());
        assert!(world.tier3.scene.world_position(hero0_node).x > hero0_start.x + 0.25);

        // 2. Scene 6 (`--physics` / `--arena` / `--tier4`): click launches physical cannonballs,
        //    CLI `--frames`/`--wind`/`--fire-cannon`/`--fire-at-cloth` parse & apply cleanly,
        //    and title reports `Relic — Physics` + 1.05M particles!
        let args4 = parse_args_from([
            "--physics",
            "--frames",
            "240",
            "--wind",
            "0.0",
            "--fire-cannon",
            "--fire-at-cloth",
        ])
        .expect("valid physics timeline CLI");
        assert_eq!(args4.scene, SceneKind::Tier4Arena);
        assert_eq!(
            parse_args_from(["--arena"]).expect("arena").scene,
            SceneKind::Tier4Arena
        );
        assert_eq!(
            parse_args_from(["--tier4"]).expect("legacy tier4").scene,
            SceneKind::Tier4Arena
        );
        assert_eq!(args4.frames, Some(240));
        assert_eq!(args4.wind, Some(0.0));
        assert!(args4.fire_cannon);
        assert!(args4.fire_at_cloth);
        assert!(parse_args_from(["--frames", "3601"]).is_err());
        assert!(parse_args_from(["--wind", "-0.1"]).is_err());
        assert!(parse_args_from(["--wind", "2.6"]).is_err());

        world.set_scene(SceneKind::Tier4Arena);
        assert_eq!(world.render_stats.particles, DEFAULT_COMPUTE_PARTICLES);
        let title4 = world.format_window_title();
        assert!(title4.starts_with("Relic — Physics ·"));
        assert!(title4.contains("1.05M particles"));

        let bodies_before = world.tier4.body_count();
        assert_eq!(world.click_at(704.0, 384.0, w, h), 1);
        assert_eq!(world.tier4.shots_fired(), 1);
        assert_eq!(world.tier4.body_count(), bodies_before + 1);

        world.apply_cli(&args4);
        assert!((world.tier4.wind_strength() - 0.0).abs() < 1e-6);
        assert_eq!(world.tier4.shots_fired(), 3);
    }
}
