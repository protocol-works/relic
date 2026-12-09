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
//! * **Scene 3 (`[3] Tier 1 Lab`)** — Unified dark-obsidian studio & GPU stress test shared 1:1
//!   with `examples/demo`: **Raycast Inspector** (`face_index`, `uv`, `normal`, `point`, `distance`),
//!   live **`Lights` (`0..=128`)** and **`Particles` (`0..=250_000`)** stress sliders, and 4 Tier 1
//!   render toggles (**Shadows**, **Wireframe**, **Glass / Shader**, **Particles**).
//! * **Scene 4 (`[4] Tier 2 Lab`)** — Unified HDR **PostFX & Animation Studio** shared 1:1 with
//!   `examples/demo`: imported glTF/GLB 4-bone kinetic arm with live `Sweep` ↔ `Pulse`
//!   [`AnimationMixer`] crossfading, Wavefront OBJ+MTL crystal, morph-target breathing sculpture,
//!   3-tier [`Lod`] colonnade, camera-frustum culling ring, 12-bin SAH [`Bvh`] torus, and live
//!   **ACES / AgX / Reinhard / None** tone mapping, **Exposure**, **HDR Bloom**, **SSAO**, and
//!   **FXAA 3.11** controls.
//! * **Performance Overlay (`F3` / top-right pill / `--perf`)** — Toggleable obsidian-glass
//!   telemetry card with smoothed FPS, avg/max `ms/frame`, a 60-frame color-graded frame-time bar
//!   sparkline, and 1:1 GPU `EmbeddedViewport::stats()` counters (including `Culled Meshes` and
//!   `Active LODs`).

#![forbid(unsafe_code)]

use std::error::Error;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use relic::prelude::*;
use relic_example_scenes::{
    ALBEDO_TINTS, DEFAULT_TIER2_EXPOSURE, FRAME_HISTORY_LEN, FrameStats, LabPickInfo, LabToggle,
    MAX_LAB_LIGHTS, MAX_LAB_PARTICLES, MAX_TIER2_EXPOSURE, MIN_TIER2_EXPOSURE, MaterialsStudio,
    PbrParam, RelicSculpture, RenderStatsSnapshot, SHATTER_BITE, SceneKind, Tier1Lab, Tier2Lab,
    format_compact_u64, format_particle_count, particles_from_slider_frac,
    slider_frac_from_particles, step_light_count, step_particle_count,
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

pub struct AppState {
    scene: SceneKind,
    rig: SpringCamera,
    auto_orbit: bool,
    pan_mode: bool,
    show_perf_overlay: bool,
    postfx_enabled: bool,
    postfx_config: PostProcessConfig,
    last_drag: [f32; 2],
    time: f32,
    hovered_node: Option<NodeId>,
    hovered_swatch: Option<usize>,
    relic: RelicSculpture,
    gallery: MaterialsStudio,
    lab: Tier1Lab,
    tier2: Tier2Lab,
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
            postfx_enabled: false,
            postfx_config: default_tier2_postfx(),
            last_drag: [0.0, 0.0],
            time: 1.2,
            hovered_node: None,
            hovered_swatch: None,
            relic: RelicSculpture::new(),
            gallery: MaterialsStudio::new(),
            lab: Tier1Lab::new(),
            tier2: Tier2Lab::new(),
            frame_stats: FrameStats::new(),
            render_stats: RenderStatsSnapshot::default(),
        };
        s.relic.step(0.0, None, s.time);
        s.gallery.step(0.0, None, true, s.time);
        s.lab.step(0.0, s.time);
        s.tier2.step(0.0, s.time);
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
        let batches = self.render_stats.cached_batches.max(3) as usize;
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
        let home = scene.home_camera_with_hud(true);
        self.rig.fov_y = home.fov_y;
        self.reset_camera();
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
        }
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
    }

    fn update_hover(&mut self, x: f32, y: f32, width: f32, height: f32) {
        if width <= 0.0 || height <= 0.0 {
            self.clear_hover();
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
        }
    }

    fn step(&mut self, raw_dt: f32) {
        self.frame_stats.record_frame(raw_dt);
        let dt = raw_dt.clamp(0.0, 0.1);
        self.time += dt;
        if self.auto_orbit {
            self.rig.orbit_by(dt * 0.36, 0.0);
        }
        self.rig.step(dt);
        self.relic.step(dt, self.hovered_node, self.time);
        self.gallery.step(dt, self.hovered_swatch, true, self.time);
        self.lab.step(dt, self.time);
        self.tier2.step(dt, self.time);
    }

    fn status_pill_label(&self) -> String {
        let fps = self.frame_stats.smoothed_fps();
        let ms = self.frame_stats.frame_ms();
        if self.scene == SceneKind::Tier2Lab {
            let tm = if self.postfx_enabled {
                tone_mapping_label(self.postfx_config.tone_mapping)
            } else {
                "LDR"
            };
            return format!(
                "{fps:.0} FPS · {ms:.2} ms · {tm} · {} culled · {} LODs",
                self.render_stats.culled_meshes, self.render_stats.active_lods,
            );
        }
        let (lights, particles) = match self.scene {
            SceneKind::Tier1Lab => (self.lab.light_count() as u32, self.lab.particle_count()),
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

    fn is_moving(&self) -> bool {
        self.auto_orbit
            || !self.rig.yaw.is_settled(1e-4)
            || !self.rig.pitch.is_settled(1e-4)
            || !self.rig.distance.is_settled(1e-4)
            || !self.rig.focus.is_settled(1e-4)
            || self.scene == SceneKind::Materials
            || self.scene == SceneKind::Tier1Lab
            || self.scene == SceneKind::Tier2Lab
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
        .px(5.5)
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
        .child(text(shortcut).font(font_style(10.0, 600.0)).color(ink))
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
        .px(12.0)
        .py(5.0)
        .gap(6.0)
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
        .child(text(label).font(font_style(12.0, 580.0)).color(ink))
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
                text("Tier 1 Render Toggles")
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

fn tone_map_pill(key: &str, label: &str, active: bool, target: ToneMapping) -> El {
    row()
        .key(key)
        .role("button")
        .label(format!("Tone Mapping: {label}"))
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
        .on_press(move |s: &mut AppState| s.set_tone_mapping(target))
        .child(
            text(label)
                .font(font_style(10.5, if active { 640.0 } else { 510.0 }))
                .color(if active {
                    ui_color(0xffe8a3, 1.0)
                } else {
                    ui_color(0xd8dee9, 0.92)
                }),
        )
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
                }
                Phase::Move => {
                    let frame_dx = d.dx - s.last_drag[0];
                    let frame_dy = d.dy - s.last_drag[1];
                    s.last_drag = [d.dx, d.dy];

                    if s.pan_mode {
                        s.pan_drag(frame_dx, frame_dy, d.w, d.h);
                    } else {
                        s.orbit_drag(frame_dx, frame_dy);
                    }
                }
                Phase::Up => {
                    if d.dx.hypot(d.dy) < CLICK_DRAG_THRESHOLD_PX && d.w > 1.0 && d.h > 1.0 {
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
        .px(13.0)
        .py(7.0)
        .gap(8.5)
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
                .font(font_style(11.0, 450.0))
                .color(fg_muted),
        );

    let switcher_pill = row()
        .key("scene-switcher")
        .px(4.0)
        .py(4.0)
        .gap(3.0)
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
            "Tier 1 Lab",
            "3",
            s.scene == SceneKind::Tier1Lab,
            |s: &mut AppState| s.set_scene(SceneKind::Tier1Lab),
        ))
        .child(scene_segment(
            "tab-tier2",
            "Tier 2 Lab",
            "4",
            s.scene == SceneKind::Tier2Lab,
            |s: &mut AppState| s.set_scene(SceneKind::Tier2Lab),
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
        .px(12.5)
        .py(7.0)
        .gap(7.5)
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
                .font(font_style(11.0, 580.0))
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

    if s.scene == SceneKind::Sculpture {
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
    } else if s.scene == SceneKind::Tier2Lab {
        dock = dock
            .child(dock_action(
                "btn-rebuild",
                "Crossfade",
                "C",
                false,
                |s: &mut AppState| s.crossfade_tier2(),
            ))
            .child(el().w(1.0).h(16.0).mx(2.0).fill(subtle_border));
    } else {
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
            "Space",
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
            s.crossfade_tier2();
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
        Key::Text(k) if k.eq_ignore_ascii_case("w") && s.scene == SceneKind::Tier1Lab => {
            s.toggle_lab(LabToggle::Wireframe);
            true
        }
        Key::Text(k) if k == "[" || k == "{" => {
            if s.scene == SceneKind::Tier2Lab {
                s.step_exposure(false, fine);
            } else {
                s.set_scene(SceneKind::Tier1Lab);
                let next = step_light_count(s.lab.light_count(), false, fine);
                s.set_lab_lights(next);
            }
            true
        }
        Key::Text(k) if k == "]" || k == "}" => {
            if s.scene == SceneKind::Tier2Lab {
                s.step_exposure(true, fine);
            } else {
                s.set_scene(SceneKind::Tier1Lab);
                let next = step_light_count(s.lab.light_count(), true, fine);
                s.set_lab_lights(next);
            }
            true
        }
        Key::Text(k) if k == "-" || k == "_" => {
            s.set_scene(SceneKind::Tier1Lab);
            let next = step_particle_count(s.lab.particle_count(), false, fine);
            s.set_lab_particles(next);
            true
        }
        Key::Text(k) if k == "=" || k == "+" => {
            s.set_scene(SceneKind::Tier1Lab);
            let next = step_particle_count(s.lab.particle_count(), true, fine);
            s.set_lab_particles(next);
            true
        }
        Key::Text(k) if k == " " => {
            s.auto_orbit = !s.auto_orbit;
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
        }

        f.rt.state.step(f.dt as f32);
        self.active = f.rt.state.is_moving();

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
            let camera = f.rt.state.rig.camera(px_w as f32 / px_h.max(1) as f32);
            viewport.set_post_processing(f.rt.state.active_postfx());
            viewport.encode_frame(
                f.device,
                f.queue,
                f.encoder,
                f.rt.state.active_scene(),
                &camera,
                px_w,
                px_h,
                f.format,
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
    }

    fn animating(&self) -> bool {
        self.active
    }
}

fn scene_sculpture(s: &mut AppState) {
    s.set_scene(SceneKind::Sculpture);
    s.rig.step(2.0);
    s.step(1.0 / 60.0);
}

fn scene_shattered(s: &mut AppState) {
    s.set_scene(SceneKind::Sculpture);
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
    s.rig.step(2.0);
    s.step(1.0 / 60.0);
}

fn scene_materials_custom(s: &mut AppState) {
    s.set_scene(SceneKind::Materials);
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
            "--tier1" => cli.scene = Some(SceneKind::Tier1Lab),
            "--tier2" => cli.scene = Some(SceneKind::Tier2Lab),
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
    let gpu = GpuContext::headless()?;
    let target = OffscreenTarget::new(&gpu.device, size.0, size.1, TargetFormats::default());
    let mut renderer = Renderer::new(&gpu.device, target.formats());

    let scene = cfg.scene.unwrap_or(SceneKind::Sculpture);
    let mut state = AppState::default();
    state.apply_startup(StartupConfig {
        scene: Some(scene),
        ..cfg
    });
    for _ in 0..24 {
        state.step(1.0 / 60.0);
    }

    let camera = state.rig.camera(target.aspect());
    if let Some(postfx_cfg) = state.active_postfx() {
        let mut composer = EffectComposer::with_config(
            &gpu.device,
            target.width(),
            target.height(),
            target.formats().samples,
            postfx_cfg,
        );
        renderer.render_with_composer(
            &mut composer,
            &gpu.device,
            &gpu.queue,
            state.active_scene(),
            &camera,
            &target,
        );
    } else {
        renderer.render(
            &gpu.device,
            &gpu.queue,
            state.active_scene(),
            &camera,
            &target,
        );
    }
    let rgba = target.read_rgba(&gpu.device, &gpu.queue)?;
    let png = encode_png(target.width(), target.height(), &rgba)?;
    if let Some(dir) = out.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir)?;
    }
    std::fs::write(out, png)?;
    println!(
        "wrote {} ({}x{}, scene={scene:?}, lights={}, particles={})",
        out.display(),
        target.width(),
        target.height(),
        state.lab.light_count(),
        state.lab.particle_count(),
    );
    Ok(())
}

fn main() {
    let cli = match parse_cli(std::env::args().skip(1).collect()) {
        Ok(cli) => cli,
        Err(e) => {
            eprintln!(
                "rune-embed: {e}\nusage: rune-embed [--snap PATH | --ui-snap PATH] [--scene 1|2|3|4] [--tier1] [--tier2] [--postfx] [--lights 0..128] [--particles 0..250000] [--perf] [--size WxH]"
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
                SceneKind::Tier1Lab => "tier1",
                SceneKind::Tier2Lab => "tier2",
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
            ("tier1", scene_tier1),
            ("tier1-wireframe", scene_tier1_wireframe),
            ("tier2", scene_tier2),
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
        DEFAULT_LAB_LIGHTS, DEFAULT_LAB_PARTICLES, LAB_TORUS_RADIUS, LAB_TORUS_TUBE,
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

        // 1. Exact geometry: an axial ray straight through the open torus hole misses the torus.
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

        // 2. Click through the hole in the viewport: the inspector reports floor/stage/miss, never Torus.
        let [hx, hy] = cam
            .project_to_screen(hole, rw, rh)
            .expect("torus hole projects into the viewport");
        hover_and_click(&mut rt, [rx, ry], [hx, hy]);
        assert!(rt.state.lab.last_click_probed());
        if let Some(through) = rt.state.lab.last_clicked() {
            assert_ne!(through.node, torus, "clicking the hole missed the torus");
            assert_ne!(through.name, "Torus");
        }

        // 3. Click the torus ring: exact triangle hit with face index, UV in [0,1], unit normal.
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

        // 4. Toggles — each one mutates the live `Scene` immediately.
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

        // 1. Drag `slider-lights` to 0.0 -> 0 lights, then to 1.0 -> 128 lights!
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

        // 2. Drag `slider-particles` to 0.0 -> 0 particles, mid -> fine range, 1.0 -> 250,000!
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

        // 3. Step 60 deterministic 120Hz frames and verify status pill readout!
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

        // 1. Click `"perf-status-pill"` -> opens `"perf-overlay-card"` with 60 sparkline bars.
        click(&mut rt, "perf-status-pill");
        assert!(rt.state.show_perf_overlay);
        assert!(rt.find("perf-overlay-card").is_some());
        assert!(rt.find("perf-sparkline").is_some());
        assert!(rt.find("perf-spark-bar-0").is_some());
        assert!(rt.find("perf-spark-bar-59").is_some());
        assert!(rt.find("perf-draws").is_some());
        assert!(rt.find("perf-triangles").is_some());
        assert!(rt.find("perf-caches").is_some());

        // 2. Verify dragging on `"perf-overlay-card"` is occluded from orbiting the 3D camera!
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

        // 3. Press `F3` (`Key::Function(3)`) -> closes `"perf-overlay-card"`, pressing again reopens.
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

        // 4. Verify stacked F3 overlay + scene HUD card + bottom dock fit completely inside
        //    1408x768 without clipping across all 4 scenes.
        for (tab_key, card_key) in [
            ("tab-sculpture", None),
            ("tab-materials", Some("materials-floating-card")),
            ("tab-tier1", Some("lab-inspector-card")),
            ("tab-tier2", Some("tier2-studio-card")),
        ] {
            click(&mut rt, tab_key);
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

        assert!(!rt.state.postfx_enabled);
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

        // 1. Toggle Bloom, SSAO, and FXAA via UI switches.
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

        // 2. Switch ToneMapping pills ACES -> AgX -> Reinhard -> None -> ACES.
        click(&mut rt, "tm-agx");
        assert_eq!(rt.state.postfx_config.tone_mapping, ToneMapping::AgX);
        click(&mut rt, "tm-reinhard");
        assert_eq!(rt.state.postfx_config.tone_mapping, ToneMapping::Reinhard);
        click(&mut rt, "tm-none");
        assert_eq!(rt.state.postfx_config.tone_mapping, ToneMapping::None);
        click(&mut rt, "tm-aces");
        assert_eq!(rt.state.postfx_config.tone_mapping, ToneMapping::Aces);

        // 3. Drag `"slider-exposure"` across `0.25..=2.50`.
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

        // 4. Click `"btn-crossfade"` and verify `AnimationMixer` state mutates live (`Sweep` -> `Pulse`).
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

        // 5. Open F3 perf overlay in Scene 4 and verify `"perf-culled"` & `"perf-lods"` rows exist.
        click(&mut rt, "perf-status-pill");
        assert!(rt.find("perf-culled").is_some());
        assert!(rt.find("perf-lods").is_some());
    }
}
