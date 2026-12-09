//! `demo` — interactive 60–120fps 3D viewer and stress-test shell for Relic on `winit` + `wgpu`.
//!
//! Thin native window + headless `--snap PATH` shell driving [`relic_example_scenes`]:
//!
//! * **Scene 1 (`1`)** — 492-ingot 3D beveled liquid-gold **`RELIC`** sculpture (`Click` to shatter
//!   24 ingots, `X` to shatter all, `R` to spiral-rebuild).
//! * **Scene 2 (`2`)** — 6-sphere Cook-Torrance GGX PBR **Materials Showcase** (`Click` to fly
//!   [`SpringCamera`] into close-up inspection, `R` for spring wave).
//! * **Scene 3 (`3`, `--tier1`)** — Unified **Tier 1 Lab** & GPU Stress Test (`0..=128` dynamic
//!   lights via `[` / `]` or `--lights N`; `0..=250_000` instanced GPU particles via `-` / `=` or
//!   `--particles N`; `W` wireframe; `R` plasma surge; `Click` exact triangle raycast printout).
//! * **Scene 4 (`4`, `--tier2`)** — Unified **Tier 2 Lab** & HDR PostFX Studio (animated glTF/GLB
//!   4-bone kinetic arm with `[C]`/`[R]` live crossfade, Wavefront OBJ+MTL crystal, morph-target
//!   orb, 3-tier `Lod` pillars, frustum culling, `[B]` Bloom, `[O]` SSAO, `[T]` ToneMapping cycle
//!   `ACES → AgX → Reinhard → None`, `[F]` FXAA, `[[/]]` exposure, `[V]` PostFX toggle).
//! * **Telemetry (`F3`, `--perf`)** — throttled ~4 Hz live window title (`FPS · ms · draws · tris ·
//!   lights · particles`) and toggleable `F3` console performance readout with live `Renderer::stats()`.

#![forbid(unsafe_code)]

use std::error::Error;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use relic::prelude::*;
use relic_example_scenes::{
    DEFAULT_TIER2_EXPOSURE, FrameStats, MAX_LAB_LIGHTS, MAX_LAB_PARTICLES, MAX_TIER2_EXPOSURE,
    MIN_TIER2_EXPOSURE, MaterialsStudio, RelicSculpture, RenderStatsSnapshot, SHATTER_BITE,
    SceneKind, Tier1Lab, Tier2Lab, format_compact_u64, format_particle_count, step_light_count,
    step_particle_count,
};
use winit::application::ApplicationHandler;
use winit::dpi::{LogicalSize, PhysicalPosition, PhysicalSize};
use winit::event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::keyboard::{KeyCode, ModifiersState, PhysicalKey};
use winit::window::{Window, WindowAttributes, WindowId};

const WINDOW_TITLE: &str = "Relic — Interactive 3D Demo";
const CONTROL_LEGEND: &str = "Relic Demo — Click: shatter/focus/raycast · [R] rebuild/pulse/crossfade · [C] crossfade clip · [X] shatter all · [W] wireframe · [B] bloom · [O] SSAO · [T] tonemap · [F] FXAA · [V] PostFX · [[/]] lights/exposure · [-/=] particles · [F3] perf · Drag: orbit · Right/Shift-drag: pan · Scroll: zoom · [Space] turntable · [1/2/3/4] scene · [0] reset · [Esc] quit";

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
    postfx: Option<bool>,
    perf: bool,
}

fn default_tier2_postfx() -> PostProcessConfig {
    PostProcessConfig::new()
        .with_exposure(DEFAULT_TIER2_EXPOSURE)
        .with_bloom(
            BloomConfig::default()
                .with_threshold(0.82)
                .with_intensity(0.46),
        )
        .with_ssao(SsaoConfig::default().with_radius(0.62).with_intensity(1.30))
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
                    format!("unknown --scene {s} (expected relic|materials|tier1|tier2)")
                })?;
            }
            "--tier1" => args.scene = SceneKind::Tier1Lab,
            "--tier2" => args.scene = SceneKind::Tier2Lab,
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
            "--perf" => args.perf = true,
            "-h" | "--help" => {
                println!(
                    "demo [--snap PATH] [--size WxH] [--scene relic|materials|tier1|tier2] [--tier1] [--tier2] [--postfx|--no-postfx] [--lights 0..128] [--particles 0..250000] [--perf] [--wireframe] [--no-shadows] [--shatter] [--pulse] [--focus 0..5]\n{CONTROL_LEGEND}"
                );
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument {other}").into()),
        }
    }
    Ok(args)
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
            postfx_enabled: scene == SceneKind::Tier2Lab,
            postfx_config: default_tier2_postfx(),
            frame_stats: FrameStats::new(),
            render_stats: RenderStatsSnapshot::default(),
        };
        world.relic.step(0.0, None, world.time);
        world.gallery.step(0.0, None, false, world.time);
        world.lab.step(0.0, world.time);
        world.tier2.step(0.0, world.time);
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
        if args.wireframe {
            self.lab.set_wireframe(true);
        }
        if args.no_shadows {
            self.lab.set_shadows(false);
            self.tier2.scene.directional_light.cast_shadow = false;
            for spot in self.tier2.scene.spot_lights_mut() {
                spot.cast_shadow = false;
            }
        }
        if let Some(idx) = args.focus {
            self.set_scene(SceneKind::Materials);
            self.focus_swatch(idx, true);
        }
        if let Some(postfx) = args.postfx {
            self.postfx_enabled = postfx;
        }
        self.lab.step(0.0, self.time);
        self.tier2.step(0.0, self.time);
        self.refresh_cpu_render_stats();
    }

    fn active_postfx(&self) -> Option<PostProcessConfig> {
        self.postfx_enabled.then_some(self.postfx_config)
    }

    fn active_scene(&self) -> &Scene {
        match self.scene {
            SceneKind::Sculpture => &self.relic.scene,
            SceneKind::Materials => &self.gallery.scene,
            SceneKind::Tier1Lab => &self.lab.scene,
            SceneKind::Tier2Lab => &self.tier2.scene,
        }
    }

    fn refresh_cpu_render_stats(&mut self) {
        let cam = self.rig.camera(1408.0 / 768.0);
        let active = self.active_scene();
        let shadow_tiles = usize::from(
            active.directional_light.cast_shadow && active.directional_light.intensity > 0.0,
        ) + active
            .spot_lights()
            .iter()
            .filter(|s| s.cast_shadow && s.intensity > 0.0)
            .count();
        let batches = usize::from(self.render_stats.cached_batches.max(3) as u16);
        let textures = active.textures().len();
        self.render_stats = RenderStatsSnapshot::from_scene_with_camera(
            active,
            Some(&cam),
            shadow_tiles,
            batches,
            textures,
        );
    }

    fn set_scene(&mut self, scene: SceneKind) {
        if self.scene == scene {
            return;
        }
        self.scene = scene;
        self.postfx_enabled = scene == SceneKind::Tier2Lab;
        self.hovered_node = None;
        self.hovered_swatch = None;
        self.gallery.focused = None;
        self.lab.clear_hover();
        self.tier2.clear_hover();
        let home = scene.home_camera();
        self.rig.fov_y = home.fov_y;
        self.reset_camera();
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
                println!("crossfaded GLB kinetic arm -> clip '{clip_name}'");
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
        self.rig
            .orbit_by(-dx * ORBIT_SENSITIVITY, dy * ORBIT_SENSITIVITY);
    }

    fn pan_drag(&mut self, dx: f32, dy: f32, _viewport_w: f32, viewport_h: f32) {
        self.rig.pan_pixels(dx, dy, viewport_h);
    }

    fn zoom_wheel(&mut self, factor: f32) {
        self.rig.zoom_by(factor);
    }

    fn update_hover(&mut self, x: f32, y: f32, width: f32, height: f32) {
        if width <= 0.0 || height <= 0.0 {
            self.hovered_node = None;
            self.hovered_swatch = None;
            self.lab.clear_hover();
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
        }
    }

    fn step(&mut self, raw_dt: f32, pointer_dragging: bool) {
        self.frame_stats.record_frame(raw_dt);
        let dt = raw_dt.clamp(0.0, 0.05);
        self.time += dt;
        if self.auto_orbit && !pointer_dragging {
            self.rig.yaw.target += dt * 0.24;
        }
        self.rig.step(dt);
        self.relic.step(dt, self.hovered_node, self.time);
        self.gallery.step(dt, self.hovered_swatch, false, self.time);
        self.lab.step(dt, self.time);
        self.tier2.step(dt, self.time);
    }

    fn format_window_title(&self) -> String {
        let fps = self.frame_stats.smoothed_fps();
        let ms = self.frame_stats.frame_ms();
        let rs = self.render_stats;
        if self.scene == SceneKind::Tier2Lab {
            let fx = if self.postfx_enabled {
                format!(
                    "{} EV {:.2}",
                    tone_mapping_label(self.postfx_config.tone_mapping),
                    self.postfx_config.exposure
                )
            } else {
                String::from("PostFX Off")
            };
            return format!(
                "Relic — {} · {:.0} FPS · {:.2} ms · {} draws · {} tris · {} culled · {} LODs · {}",
                self.scene.label(),
                fps,
                ms,
                rs.draw_calls,
                format_compact_u64(rs.triangles),
                rs.culled_meshes,
                rs.active_lods,
                fx,
            );
        }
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
    let gpu = GpuContext::headless()?;
    let target = OffscreenTarget::new(
        &gpu.device,
        args.width,
        args.height,
        TargetFormats::default(),
    );
    let mut renderer = Renderer::new(&gpu.device, target.formats());
    let mut world = DemoWorld::new(args.scene, false);
    world.apply_cli(args);

    if args.shatter {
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
        for _ in 0..22 {
            world.step(1.0 / 60.0, false);
        }
    } else if args.pulse {
        world.trigger_rebuild_or_wave();
        for _ in 0..14 {
            world.step(1.0 / 60.0, false);
        }
    } else {
        world.step(0.0, false);
    }

    let camera = world.rig.camera(target.aspect());
    if let Some(cfg) = world.active_postfx() {
        let mut composer = EffectComposer::with_config(
            &gpu.device,
            target.width(),
            target.height(),
            target.formats().samples,
            cfg,
        );
        renderer.render_with_composer(
            &mut composer,
            &gpu.device,
            &gpu.queue,
            world.active_scene(),
            &camera,
            &target,
        );
    } else {
        renderer.render(
            &gpu.device,
            &gpu.queue,
            world.active_scene(),
            &camera,
            &target,
        );
    }
    world.render_stats = snapshot_from_gpu_stats(renderer.stats());
    let rgba = target.read_rgba(&gpu.device, &gpu.queue)?;
    write_png(out, target.width(), target.height(), &rgba)?;
    println!(
        "wrote {} ({}x{}, scene={:?}, postfx={}, draws={}, culled={}, lods={})",
        out.display(),
        target.width(),
        target.height(),
        world.scene,
        world.postfx_enabled,
        world.render_stats.draw_calls,
        world.render_stats.culled_meshes,
        world.render_stats.active_lods,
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

        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("relic-demo-device"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::downlevel_defaults().using_resolution(adapter.limits()),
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

    fn draw_frame(&mut self, world: &mut DemoWorld) {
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
        let camera = world.rig.camera(px_w as f32 / px_h.max(1) as f32);
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("relic-demo-frame-encoder"),
            });
        self.viewport.set_post_processing(world.active_postfx());
        self.viewport.encode_frame(
            &self.device,
            &self.queue,
            &mut encoder,
            world.active_scene(),
            &camera,
            px_w,
            px_h,
            self.surface_config.format,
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
            modifiers: ModifiersState::empty(),
            occluded: false,
        }
    }

    fn is_dragging(&self) -> bool {
        (self.left_down && self.left_dragged) || self.right_down
    }

    fn refresh_window_title_now(&mut self) {
        self.title_accum = 0.0;
        if let Some(gpu) = &self.gpu {
            gpu.window.set_title(&self.world.format_window_title());
        }
    }

    fn print_stress_status(&self) {
        println!(
            "stress: {} lights · {} particles · {:.0} FPS ({:.2} ms/frame)",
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
                if let Some(prev) = self.cursor_pos {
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
                }
                (MouseButton::Left, ElementState::Released) => {
                    if self.left_down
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
                    PhysicalKey::Code(KeyCode::KeyR) => self.world.trigger_rebuild_or_wave(),
                    PhysicalKey::Code(KeyCode::KeyX) => self.world.trigger_shatter_all(),
                    PhysicalKey::Code(KeyCode::Space) => self.world.toggle_turntable(),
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
                        let clip = self.world.crossfade_tier2_clip();
                        println!("tier2: crossfaded GLB arm -> '{clip}'");
                    }
                    PhysicalKey::Code(KeyCode::KeyW) => {
                        self.world.toggle_wireframe();
                        self.refresh_window_title_now();
                    }
                    PhysicalKey::Code(KeyCode::Digit0) => self.world.reset_camera(),
                    PhysicalKey::Code(KeyCode::BracketLeft) => {
                        if self.world.scene == SceneKind::Tier2Lab {
                            let ev = self.world.step_exposure(false, fine);
                            println!("postfx: Exposure = {ev:.2} EV");
                        } else {
                            self.world.set_scene(SceneKind::Tier1Lab);
                            self.world.step_lights(false, fine);
                            self.print_stress_status();
                        }
                        self.refresh_window_title_now();
                    }
                    PhysicalKey::Code(KeyCode::BracketRight) => {
                        if self.world.scene == SceneKind::Tier2Lab {
                            let ev = self.world.step_exposure(true, fine);
                            println!("postfx: Exposure = {ev:.2} EV");
                        } else {
                            self.world.set_scene(SceneKind::Tier1Lab);
                            self.world.step_lights(true, fine);
                            self.print_stress_status();
                        }
                        self.refresh_window_title_now();
                    }
                    PhysicalKey::Code(KeyCode::Minus) => {
                        self.world.set_scene(SceneKind::Tier1Lab);
                        self.world.step_particles(false, fine);
                        self.print_stress_status();
                        self.refresh_window_title_now();
                    }
                    PhysicalKey::Code(KeyCode::Equal) => {
                        self.world.set_scene(SceneKind::Tier1Lab);
                        self.world.step_particles(true, fine);
                        self.print_stress_status();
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
                    gpu.draw_frame(&mut self.world);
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
    use relic_example_scenes::{DEFAULT_LAB_LIGHTS, DEFAULT_LAB_PARTICLES, LAB_TORUS_RADIUS};

    #[test]
    fn click_shatters_gold_tiles_and_rebuild_reassembles_relic_sculpture() {
        let mut world = DemoWorld::new(SceneKind::Sculpture, false);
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

        // Exact triangle picking: the torus ring is hit with a face index, its open hole is not.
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
            "--tier1",
            "--lights",
            "128",
            "--particles",
            "100_000",
            "--perf",
        ])
        .expect("valid stress CLI");
        assert_eq!(args.scene, SceneKind::Tier1Lab);
        assert_eq!(args.lights, Some(128));
        assert_eq!(args.particles, Some(100_000));
        assert!(args.perf);
        assert!(parse_args_from(["--lights", "129"]).is_err());
        assert!(parse_args_from(["--particles", "250001"]).is_err());

        let mut world = DemoWorld::new(args.scene, false);
        world.apply_cli(&args);
        world.step(1.0 / 60.0, false);
        let title = world.format_window_title();
        assert!(title.contains("60 FPS"));
        assert!(title.contains("128 lights"));
        assert!(title.contains("100.0k particles"));

        assert_eq!(world.step_lights(false, false), 112);
        assert_eq!(world.step_particles(true, false), 175_000);
    }

    #[test]
    fn tier2_cli_postfx_hotkeys_crossfade_and_stats_work() {
        let args = parse_args_from(["--tier2", "--perf"]).expect("valid tier2 CLI");
        assert_eq!(args.scene, SceneKind::Tier2Lab);

        let mut world = DemoWorld::new(args.scene, false);
        world.apply_cli(&args);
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
}
