//! `rune-embed` — Zero-copy Relic 3D `Scene` + Cook-Torrance GGX PBR `Renderer` embedded
//! inside a 2D Rune desktop UI via `Compositor<S>` + `BlitPass`.

#![forbid(unsafe_code)]

use std::f32::consts::TAU;

use relic::core::math::hash;
use relic::prelude::*;
use rune::compose::{Compositor, DeviceKey, Frame};
use rune::theme::srgb_decode;
use rune::tok::TextStyle;
use rune::{
    App, AppSpec, Color, Cursor, Cx, Drag, El, Key, KeyEvent, Phase, Tx, WheelHandler, col, el,
    row, text,
};

const RELIC_SLOT: u32 = 1;
const VIEWPORT_KEY: &str = "relic-3d-viewport";
const CELL: f32 = 0.34;
const LETTER_GAP: f32 = 1.6;
const BG_HEX: u32 = 0x07080b;

const GLYPHS: [(char, [&str; 7]); 5] = [
    (
        'R',
        [
            "####.", "#...#", "#...#", "####.", "#.#..", "#..#.", "#...#",
        ],
    ),
    (
        'E',
        [
            "#####", "#....", "#....", "####.", "#....", "#....", "#####",
        ],
    ),
    (
        'L',
        [
            "#....", "#....", "#....", "#....", "#....", "#....", "#####",
        ],
    ),
    (
        'I',
        [
            "#####", "..#..", "..#..", "..#..", "..#..", "..#..", "#####",
        ],
    ),
    (
        'C',
        [
            ".####", "#....", "#....", "#....", "#....", "#....", ".####",
        ],
    ),
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StudioMode {
    Sculpture,
    Materials,
}

#[derive(Clone, Copy)]
struct MaterialPresetSpec {
    name: &'static str,
    subtitle: &'static str,
    chip_hex: u32,
    material: fn() -> StandardMaterial,
}

const MATERIAL_SPECS: [MaterialPresetSpec; 6] = [
    MaterialPresetSpec {
        name: "Liquid Gold",
        subtitle: "metallic 1.00 · roughness 0.14",
        chip_hex: 0xf4c75c,
        material: StandardMaterial::gold,
    },
    MaterialPresetSpec {
        name: "Brushed Chrome",
        subtitle: "metallic 1.00 · roughness 0.20",
        chip_hex: 0xd4dce6,
        material: StandardMaterial::chrome,
    },
    MaterialPresetSpec {
        name: "Burnished Copper",
        subtitle: "metallic 1.00 · roughness 0.24",
        chip_hex: 0xd6754b,
        material: StandardMaterial::copper,
    },
    MaterialPresetSpec {
        name: "Matte Obsidian",
        subtitle: "metallic 0.06 · roughness 0.78",
        chip_hex: 0x2a313c,
        material: StandardMaterial::obsidian,
    },
    MaterialPresetSpec {
        name: "Satin Ceramic",
        subtitle: "metallic 0.02 · roughness 0.26",
        chip_hex: 0xebe6dc,
        material: StandardMaterial::ceramic,
    },
    MaterialPresetSpec {
        name: "Emissive Amber Core",
        subtitle: "emissive glow · roughness 0.18",
        chip_hex: 0xff9a28,
        material: StandardMaterial::amber_core,
    },
];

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

struct TileEntry {
    front_node: NodeId,
    back_node: NodeId,
    home_local: Vec3,
    world_home: Vec3,
    spring: SpringValue,
}

struct SatelliteEntry {
    node: NodeId,
    base_pos: Vec3,
    color_linear: [f32; 3],
    spring: SpringValue,
}

struct SwatchEntry {
    orb_node: NodeId,
    pedestal_pos: Vec3,
    base_y: f32,
    spring: SpringValue,
}

pub struct AppState {
    mode: StudioMode,
    sculpture_scene: Scene,
    materials_scene: Scene,
    tiles: Vec<TileEntry>,
    satellites: Vec<SatelliteEntry>,
    swatches: Vec<SwatchEntry>,
    selected_material: usize,
    camera: SpringCamera,
    turntable: bool,
    pan_mode: bool,
    last_drag: [f32; 2],
    drag_travel: f32,
    time: f32,
    pulse_count: u32,
}

impl Default for AppState {
    fn default() -> Self {
        let (sculpture_scene, tiles, satellites) = build_sculpture_scene();
        let (materials_scene, swatches) = build_materials_scene();
        let mut s = Self {
            mode: StudioMode::Sculpture,
            sculpture_scene,
            materials_scene,
            tiles,
            satellites,
            swatches,
            selected_material: 0,
            camera: Self::home_camera(StudioMode::Sculpture),
            turntable: false,
            pan_mode: false,
            last_drag: [0.0, 0.0],
            drag_travel: 0.0,
            time: 0.0,
            pulse_count: 0,
        };
        s.sync_dynamic_poses();
        s
    }
}

fn build_sculpture_scene() -> (Scene, Vec<TileEntry>, Vec<SatelliteEntry>) {
    let mut scene = Scene::new()
        .with_background(BG_HEX)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.36))
        .with_directional_light(DirectionalLight::new(Vec3::new(-0.44, 0.82, 0.66), 1.18))
        .with_fog(Fog::new(BG_HEX, 15.0, 38.0))
        .with_box_bevel(0.16);

    let slate = StandardMaterial::from_hex(0x181b22)
        .with_metallic(0.18)
        .with_roughness(0.58);
    let slate_trim = StandardMaterial::from_hex(0x252a35)
        .with_metallic(0.32)
        .with_roughness(0.42);
    scene.add_mesh(
        Mesh::new(BoxGeometry::new(14.2, 0.22, 2.2), slate)
            .with_xyz(0.0, 0.11, 0.0)
            .with_pickable(false),
    );
    scene.add_mesh(
        Mesh::new(BoxGeometry::new(13.2, 0.18, 1.7), slate_trim)
            .with_xyz(0.0, 0.31, 0.0)
            .with_pickable(false),
    );

    let plinth = scene.add_group("relic-plinth", Transform::from_xyz(0.0, 0.44, 0.0));
    let word_w = GLYPHS.len() as f32 * 5.0 * CELL + (GLYPHS.len() - 1) as f32 * LETTER_GAP * CELL;
    let base_gold = StandardMaterial::gold();
    let trim_gold = StandardMaterial::metal(
        shade_rgb(base_gold.color, 0.62),
        (base_gold.roughness + 0.08).min(0.45),
    );

    let mut tiles = Vec::new();
    for (li, (ch, rows)) in GLYPHS.iter().enumerate() {
        let x0 = -word_w * 0.5 + li as f32 * (5.0 + LETTER_GAP) * CELL;
        let letter_group = scene.add_group_to(
            plinth,
            format!("letter-{ch}"),
            Transform::from_xyz(x0, 0.0, 0.0).with_rotation(Quat::from_rotation_x(-0.07)),
        );
        for (r, line) in rows.iter().enumerate() {
            for (c, b) in line.bytes().enumerate() {
                if b != b'#' {
                    continue;
                }
                let home_local = Vec3::new((c as f32 + 0.5) * CELL, (6.5 - r as f32) * CELL, 0.0);
                let jitter = hash((li * 64 + r * 8 + c) as i32, 7);
                let mut tile_mat = base_gold;
                tile_mat.roughness = (0.11 + jitter * 0.10).clamp(0.08, 0.26);
                tile_mat.color = shade_rgb(base_gold.color, 0.90 + jitter * 0.22);

                let front_node = scene.add_mesh_to(
                    letter_group,
                    Mesh::new(
                        BoxGeometry::new(0.90 * CELL, 0.90 * CELL, 0.42 * CELL),
                        tile_mat,
                    )
                    .with_name(format!("tile-{ch}-{r}-{c}"))
                    .with_position(home_local),
                );
                let back_node = scene.add_mesh_to(
                    letter_group,
                    Mesh::new(
                        BoxGeometry::new(0.98 * CELL, 0.98 * CELL, 0.50 * CELL),
                        trim_gold,
                    )
                    .with_position(home_local + Vec3::new(0.0, 0.0, -0.28 * CELL))
                    .with_pickable(false),
                );
                let world_home = scene.world_matrix(front_node).transform_point3(Vec3::ZERO);
                tiles.push(TileEntry {
                    front_node,
                    back_node,
                    home_local,
                    world_home,
                    spring: SpringValue::underdamped(0.0, 175.0, 0.34),
                });
            }
        }
    }

    let sat_defs = [
        (
            "sat-chrome",
            Vec3::new(-5.2, 3.15, -1.35),
            0.56,
            StandardMaterial::chrome(),
        ),
        (
            "sat-copper",
            Vec3::new(5.1, 2.95, -1.15),
            0.62,
            StandardMaterial::copper(),
        ),
        (
            "sat-amber",
            Vec3::new(0.25, 4.15, -2.65),
            0.46,
            StandardMaterial::amber_core(),
        ),
    ];
    let mut satellites = Vec::with_capacity(sat_defs.len());
    for (name, base_pos, radius, mat) in sat_defs {
        let color_linear = mat.color;
        let node = scene.add_mesh(
            Mesh::new(SphereGeometry::new(radius, 56), mat)
                .with_name(name)
                .with_position(base_pos),
        );
        satellites.push(SatelliteEntry {
            node,
            base_pos,
            color_linear,
            spring: SpringValue::underdamped(0.0, 140.0, 0.36),
        });
    }

    (scene, tiles, satellites)
}

fn build_materials_scene() -> (Scene, Vec<SwatchEntry>) {
    let mut scene = Scene::new()
        .with_background(BG_HEX)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.38))
        .with_directional_light(DirectionalLight::new(Vec3::new(-0.42, 0.82, 0.68), 1.16))
        .with_fog(Fog::new(BG_HEX, 14.0, 36.0))
        .with_box_bevel(0.14);

    let runway = StandardMaterial::from_hex(0x13161d)
        .with_metallic(0.14)
        .with_roughness(0.68);
    let slate = StandardMaterial::from_hex(0x1c2029)
        .with_metallic(0.20)
        .with_roughness(0.54);
    scene.add_mesh(
        Mesh::new(BoxGeometry::new(13.8, 0.16, 3.6), runway)
            .with_xyz(0.0, 0.08, -0.05)
            .with_pickable(false),
    );

    let gallery = scene.add_group("materials-gallery", Transform::IDENTITY);
    let mut swatches = Vec::with_capacity(MATERIAL_SPECS.len());

    for (i, spec) in MATERIAL_SPECS.iter().enumerate() {
        let t = i as f32 / (MATERIAL_SPECS.len() - 1) as f32 - 0.5;
        let x = t * 10.6;
        let z = (t.abs() * 1.8).powi(2) * 0.45 - 0.35;
        let pedestal_pos = Vec3::new(x, 0.0, z);

        let pedestal = scene.add_group_to(
            gallery,
            spec.name,
            Transform::from_translation(pedestal_pos),
        );
        scene.add_mesh_to(
            pedestal,
            Mesh::new(BoxGeometry::new(1.32, 0.42, 1.32), slate)
                .with_xyz(0.0, 0.36, 0.0)
                .with_pickable(false),
        );
        let trim = StandardMaterial::metal(srgb_to_linear(hex_rgb(spec.chip_hex)), 0.22);
        scene.add_mesh_to(
            pedestal,
            Mesh::new(BoxGeometry::new(1.04, 0.08, 1.04), trim)
                .with_xyz(0.0, 0.61, 0.0)
                .with_rotation(Quat::from_rotation_y(i as f32 * 0.12))
                .with_pickable(false),
        );
        let base_y = 1.48;
        let orb_node = scene.add_mesh_to(
            pedestal,
            Mesh::new(SphereGeometry::new(0.76, 64), (spec.material)())
                .with_name(spec.name)
                .with_xyz(0.0, base_y, 0.0),
        );
        swatches.push(SwatchEntry {
            orb_node,
            pedestal_pos,
            base_y,
            spring: SpringValue::underdamped(0.0, 155.0, 0.36),
        });
    }

    let gold_rgb = StandardMaterial::gold().color;
    let ring_pts: Vec<Vec3> = (0..72)
        .map(|k| {
            let a = TAU * k as f32 / 72.0;
            Vec3::new(
                a.cos() * 6.6,
                0.22 + (a * 2.0).sin() * 0.08,
                a.sin() * 1.9 - 0.05,
            )
        })
        .collect();
    scene.add_ribbon(RibbonCurve::polyline(ring_pts, true, 0.055, gold_rgb, 0.65));
    scene.add_ribbon(RibbonCurve::bezier(
        Vec3::new(-5.8, 2.55, -1.2),
        Vec3::new(0.0, 3.35, -2.0),
        Vec3::new(5.8, 2.55, -1.2),
        0.06,
        gold_rgb,
        0.55,
        40,
    ));

    (scene, swatches)
}

impl AppState {
    fn home_camera(mode: StudioMode) -> SpringCamera {
        let (focus, yaw, pitch, dist) = match mode {
            StudioMode::Sculpture => (Vec3::new(0.0, 1.60, 0.0), 0.11, 0.18, 13.6),
            StudioMode::Materials => (Vec3::new(0.0, 1.35, 0.0), 0.08, 0.22, 12.6),
        };
        let mut cam = SpringCamera::new(focus, yaw, pitch, dist);
        cam.fov_y = 0.62;
        cam.pitch_limits = (-0.15, 1.32);
        cam
    }

    fn active_scene(&self) -> &Scene {
        match self.mode {
            StudioMode::Sculpture => &self.sculpture_scene,
            StudioMode::Materials => &self.materials_scene,
        }
    }

    fn switch_mode(&mut self, mode: StudioMode) {
        if self.mode == mode {
            return;
        }
        self.mode = mode;
        self.reset_camera();
    }

    fn reset_camera(&mut self) {
        let home = Self::home_camera(self.mode);
        self.camera.focus.set_target(home.focus.target);
        self.camera.yaw.set_target(home.yaw.target);
        self.camera.pitch.set_target(home.pitch.target);
        self.camera.distance.set_target(home.distance.target);
        self.turntable = false;
    }

    fn trigger_wave(&mut self, epicenter: Vec3) {
        self.pulse_count += 1;
        for tile in &mut self.tiles {
            let d = tile.world_home.distance(epicenter);
            let strength = (1.0 - d / 7.5).clamp(0.18, 1.0);
            tile.spring.impulse(5.4 * strength);
        }
        for sat in &mut self.satellites {
            sat.spring.impulse(3.6);
        }
        for sw in &mut self.swatches {
            sw.spring.impulse(2.8);
        }
    }

    fn focus_material(&mut self, idx: usize) {
        if idx >= self.swatches.len() {
            return;
        }
        self.selected_material = idx;
        if self.mode != StudioMode::Materials {
            self.mode = StudioMode::Materials;
        }
        let ped = self.swatches[idx].pedestal_pos;
        self.swatches[idx].spring.impulse(4.4);
        self.pulse_count += 1;
        self.camera.focus.set_target(Vec3::new(ped.x, 1.42, ped.z));
        self.camera.distance.set_target(4.8);
        self.camera.pitch.set_target(0.20);
        self.camera.yaw.set_target((idx as f32 - 2.5) * 0.08);
    }

    fn step(&mut self, dt: f32) {
        let dt = dt.clamp(0.0, 0.1);
        self.time += dt;
        self.sculpture_scene.time = self.time;
        self.materials_scene.time = self.time;

        if self.turntable {
            self.camera.orbit_by(dt * 0.42, 0.0);
        }
        self.camera.step(dt);

        for tile in &mut self.tiles {
            tile.spring.step(dt);
        }
        for sat in &mut self.satellites {
            sat.spring.step(dt);
        }
        for sw in &mut self.swatches {
            sw.spring.step(dt);
        }
        self.sync_dynamic_poses();
    }

    fn sync_dynamic_poses(&mut self) {
        for tile in &self.tiles {
            let disp = tile.spring.value;
            let z_push = disp * 0.38;
            let rot = Quat::from_rotation_y(disp * 0.45) * Quat::from_rotation_x(-disp * 0.25);
            let scale = Vec3::splat((1.0 + disp * 0.14).clamp(0.75, 1.45));
            if let Some(tf) = self.sculpture_scene.transform_mut(tile.front_node) {
                tf.position = tile.home_local + Vec3::new(0.0, 0.0, z_push);
                tf.rotation = rot;
                tf.scale = scale;
            }
            if let Some(tf) = self.sculpture_scene.transform_mut(tile.back_node) {
                tf.position = tile.home_local + Vec3::new(0.0, 0.0, -0.28 * CELL + z_push * 0.85);
                tf.rotation = rot;
                tf.scale = scale;
            }
        }

        self.sculpture_scene.clear_ribbons();
        let gold_rgb = StandardMaterial::gold().color;
        let orbit_ring: Vec<Vec3> = (0..64)
            .map(|k| {
                let a = TAU * k as f32 / 64.0 + self.time * 0.25;
                Vec3::new(a.cos() * 6.2, 0.52 + (a * 3.0).sin() * 0.08, a.sin() * 1.85)
            })
            .collect();
        self.sculpture_scene.add_ribbon(RibbonCurve::polyline(
            orbit_ring, true, 0.05, gold_rgb, 0.55,
        ));

        for (i, sat) in self.satellites.iter().enumerate() {
            let phase = self.time * 1.25 + i as f32 * 2.1;
            let bob = phase.sin() * 0.16 + sat.spring.value * 0.22;
            let pos = sat.base_pos + Vec3::new((phase * 0.5).cos() * 0.18, bob, 0.0);
            let s = (1.0 + sat.spring.value * 0.12).clamp(0.8, 1.35);
            if let Some(tf) = self.sculpture_scene.transform_mut(sat.node) {
                tf.position = pos;
                tf.scale = Vec3::splat(s);
            }
            let anchor = Vec3::new(pos.x * 0.34, 1.85, 0.0);
            let ctrl = (pos + anchor) * 0.5 + Vec3::Y * 1.15;
            self.sculpture_scene.add_ribbon(RibbonCurve::bezier(
                anchor,
                ctrl,
                pos,
                0.065,
                sat.color_linear,
                0.68,
                32,
            ));
        }

        for (i, sw) in self.swatches.iter().enumerate() {
            let selected_lift = if self.selected_material == i {
                0.08
            } else {
                0.0
            };
            let y = sw.base_y + selected_lift + sw.spring.value * 0.24;
            let s = (1.0 + sw.spring.value * 0.10).clamp(0.85, 1.30);
            if let Some(tf) = self.materials_scene.transform_mut(sw.orb_node) {
                tf.position.y = y;
                tf.scale = Vec3::splat(s);
            }
        }
    }

    fn is_moving(&self) -> bool {
        self.turntable
            || !self.camera.yaw.is_settled(1e-4)
            || !self.camera.pitch.is_settled(1e-4)
            || !self.camera.distance.is_settled(1e-4)
            || self.tiles.iter().any(|t| !t.spring.is_settled(1e-3))
            || self.satellites.iter().any(|s| !s.spring.is_settled(1e-3))
            || self.swatches.iter().any(|s| !s.spring.is_settled(1e-3))
    }

    fn click_viewport(&mut self, sx: f32, sy: f32, width: f32, height: f32) -> bool {
        if width <= 1.0 || height <= 1.0 {
            return false;
        }
        let ray = self
            .camera
            .camera(width / height)
            .screen_ray(sx, sy, width, height);
        match self.mode {
            StudioMode::Sculpture => {
                if let Some(hit) = self.sculpture_scene.pick(&ray) {
                    self.trigger_wave(hit.point);
                    return true;
                }
                false
            }
            StudioMode::Materials => {
                if let Some(hit) = self.materials_scene.pick(&ray)
                    && let Some(idx) = self.swatches.iter().position(|s| s.orb_node == hit.tag)
                {
                    self.focus_material(idx);
                    return true;
                }
                false
            }
        }
    }
}

fn hud_button(
    key: &str,
    label: &str,
    active: bool,
    on_click: impl Fn(&mut AppState) + 'static,
) -> El {
    let fill = if active {
        ui_color(0xf4c75c, 0.22)
    } else {
        ui_color(0x141720, 0.86)
    };
    let border = if active {
        ui_color(0xf4c75c, 0.65)
    } else {
        ui_color(0xffffff, 0.14)
    };
    let ink = if active {
        ui_color(0xf8da84, 1.0)
    } else {
        ui_color(0xe7e9ee, 0.92)
    };
    row()
        .key(key)
        .role("button")
        .label(label)
        .px(12.0)
        .py(6.0)
        .radius(6.0)
        .fill(fill)
        .border(1.0, border)
        .hover_fill(ui_color(0x222736, 0.94))
        .cursor(Cursor::Pointer)
        .on_press(on_click)
        .child(text(label).font(font_style(12.0, 500.0)).color(ink))
}

pub fn view(s: &AppState, _cx: &mut Cx<AppState>) -> El {
    let bg = ui_color(BG_HEX, 1.0);
    let panel = ui_color(0x0d1016, 1.0);
    let border = ui_color(0xffffff, 0.10);
    let fg = ui_color(0xf3f5f8, 1.0);
    let fg_muted = ui_color(0xa2aab8, 1.0);

    let header = row()
        .key("top-header")
        .w_full()
        .h(52.0)
        .px(18.0)
        .gap(12.0)
        .center_y()
        .fill(panel)
        .child(
            col()
                .grow(1.0)
                .gap(2.0)
                .child(
                    text("Relic × Rune")
                        .font(font_style(15.5, 650.0))
                        .color(fg),
                )
                .child(
                    text("Zero-copy 4× MSAA wgpu Scene + Cook-Torrance GGX PBR inside Rune Compositor<S>")
                        .font(font_style(11.5, 400.0))
                        .color(fg_muted),
                ),
        )
        .child(hud_button(
            "tab-sculpture",
            "[1] RELIC Sculpture",
            s.mode == StudioMode::Sculpture,
            |s: &mut AppState| s.switch_mode(StudioMode::Sculpture),
        ))
        .child(hud_button(
            "tab-materials",
            "[2] Materials Studio",
            s.mode == StudioMode::Materials,
            |s: &mut AppState| s.switch_mode(StudioMode::Materials),
        ));

    let viewport = rune::effect(RELIC_SLOT)
        .key(VIEWPORT_KEY)
        .w_full()
        .h_full()
        .cursor(Cursor::Grab)
        .on_drag(
            |s: &mut AppState, d: &mut Drag, _tx: &mut Tx| match d.phase {
                Phase::Down => {
                    s.last_drag = [0.0, 0.0];
                    s.drag_travel = 0.0;
                }
                Phase::Move => {
                    // Rune's `Drag.dx`/`dy` is cumulative from `Phase::Down`;
                    // diff against the previous move so orbit/pan is linear, not quadratic.
                    let step_dx = d.dx - s.last_drag[0];
                    let step_dy = d.dy - s.last_drag[1];
                    s.last_drag = [d.dx, d.dy];
                    s.drag_travel += step_dx.hypot(step_dy);
                    if s.pan_mode {
                        let scale = s.camera.distance.value * 0.0014;
                        let cam = s.camera.camera(1.0);
                        let forward = (cam.target - cam.eye).normalize_or_zero();
                        let right = forward.cross(Vec3::Y).normalize_or_zero();
                        let up = right.cross(forward).normalize_or_zero();
                        s.camera.pan_by((-right * step_dx + up * step_dy) * scale);
                    } else {
                        s.camera.orbit_by(-step_dx * 0.0065, step_dy * 0.0052);
                    }
                }
                Phase::Up => {
                    if s.drag_travel < 5.0 && d.w > 1.0 && d.h > 1.0 {
                        s.click_viewport(d.x, d.y, d.w, d.h);
                    }
                }
            },
        )
        .on_wheel_handler(WheelHandler::new(|s: &mut AppState, ev, _| {
            let factor = (-ev.dy * 0.0018).exp();
            s.camera.zoom_by(factor);
            s.camera.distance.target = s.camera.distance.target.clamp(2.8, 34.0);
            true
        }));

    let hint = match s.mode {
        StudioMode::Sculpture => {
            "Click any 3D gold tile or orbital sphere to send an elastic spring wave · Drag to orbit · Scroll to zoom"
        }
        StudioMode::Materials => {
            "Click any 3D PBR sphere to fly SpringCamera into close-up inspection · Drag to orbit · Scroll to zoom"
        }
    };

    let overlay_hud = col()
        .absolute(0.0, 0.0)
        .w_full()
        .h_full()
        .px(16.0)
        .py(14.0)
        .child(
            row().w_full().child(
                row()
                    .px(11.0)
                    .py(5.0)
                    .radius(999.0)
                    .fill(ui_color(0x0b0e14, 0.78))
                    .border(1.0, border)
                    .child(text(hint).font(font_style(11.5, 450.0)).color(fg_muted)),
            ),
        )
        .child(el().grow(1.0))
        .child(
            row()
                .w_full()
                .gap(8.0)
                .center_y()
                .child(hud_button(
                    "btn-pulse",
                    "Wave Pulse [R]",
                    false,
                    |s: &mut AppState| s.trigger_wave(Vec3::new(0.0, 1.6, 0.0)),
                ))
                .child(hud_button(
                    "btn-turntable",
                    if s.turntable {
                        "Turntable: On [Space]"
                    } else {
                        "Turntable [Space]"
                    },
                    s.turntable,
                    |s: &mut AppState| s.turntable = !s.turntable,
                ))
                .child(hud_button(
                    "btn-pan",
                    if s.pan_mode {
                        "Drag: Pan [P]"
                    } else {
                        "Drag: Orbit [P]"
                    },
                    s.pan_mode,
                    |s: &mut AppState| s.pan_mode = !s.pan_mode,
                ))
                .child(hud_button(
                    "btn-reset",
                    "Reset View [0]",
                    false,
                    |s: &mut AppState| s.reset_camera(),
                )),
        );

    let stage = el()
        .grow(1.0)
        .min_w(0.0)
        .h_full()
        .child(viewport)
        .child(overlay_hud);

    let swatch_cards: Vec<El> = MATERIAL_SPECS
        .iter()
        .enumerate()
        .map(|(i, spec)| {
            let selected = s.mode == StudioMode::Materials && s.selected_material == i;
            row()
                .key(format!("swatch-{i}"))
                .role("button")
                .label(spec.name)
                .w_full()
                .px(10.0)
                .py(9.0)
                .gap(10.0)
                .center_y()
                .radius(7.0)
                .fill(if selected {
                    ui_color(0xf4c75c, 0.14)
                } else {
                    ui_color(0x141821, 0.92)
                })
                .border(
                    1.0,
                    if selected {
                        ui_color(0xf4c75c, 0.62)
                    } else {
                        border
                    },
                )
                .hover_fill(ui_color(0x1c2230, 1.0))
                .cursor(Cursor::Pointer)
                .on_press(move |s: &mut AppState| s.focus_material(i))
                .child(
                    el().size(18.0, 18.0)
                        .radius(9.0)
                        .fill(ui_color(spec.chip_hex, 1.0))
                        .border(1.0, ui_color(0xffffff, 0.25)),
                )
                .child(
                    col()
                        .grow(1.0)
                        .gap(2.0)
                        .child(text(spec.name).font(font_style(12.5, 560.0)).color(fg))
                        .child(
                            text(spec.subtitle)
                                .font(font_style(10.5, 400.0))
                                .color(fg_muted),
                        ),
                )
        })
        .collect();

    let sidebar = col()
        .key("materials-sidebar")
        .w(276.0)
        .h_full()
        .px(14.0)
        .py(14.0)
        .gap(10.0)
        .fill(panel)
        .child(
            text("Signature PBR Materials")
                .font(font_style(13.0, 620.0))
                .color(fg),
        )
        .child(
            text("StandardMaterial presets rendered with Cook-Torrance GGX + studio reflection.")
                .font(font_style(11.0, 400.0))
                .color(fg_muted)
                .wrap(),
        )
        .child(col().w_full().gap(7.0).children(swatch_cards))
        .child(el().grow(1.0))
        .child(
            col()
                .w_full()
                .px(10.0)
                .py(8.0)
                .gap(3.0)
                .radius(6.0)
                .fill(ui_color(0x090b10, 0.9))
                .border(1.0, border)
                .child(
                    text(format!(
                        "Meshes: {} boxes/spheres · 4× MSAA",
                        s.active_scene().meshes().len()
                    ))
                    .font(font_style(10.5, 500.0))
                    .color(fg_muted),
                )
                .child(
                    text(format!("Spring pulses triggered: {}", s.pulse_count))
                        .font(font_style(10.5, 400.0))
                        .color(fg_muted),
                ),
        );

    col()
        .key("app-root")
        .w_full()
        .h_full()
        .fill(bg)
        .child(header)
        .child(el().w_full().h(1.0).fill(border))
        .child(
            row()
                .w_full()
                .grow(1.0)
                .min_h(0.0)
                .child(stage)
                .child(el().w(1.0).h_full().fill(border))
                .child(sidebar),
        )
}

pub fn on_key(s: &mut AppState, ev: &KeyEvent, _tx: &mut Tx) -> bool {
    match &ev.key {
        Key::Text(k) if k == "1" => {
            s.switch_mode(StudioMode::Sculpture);
            true
        }
        Key::Text(k) if k == "2" => {
            s.switch_mode(StudioMode::Materials);
            true
        }
        Key::Text(k) if k.eq_ignore_ascii_case("r") => {
            s.trigger_wave(Vec3::new(0.0, 1.6, 0.0));
            true
        }
        Key::Text(k) if k.eq_ignore_ascii_case("p") => {
            s.pan_mode = !s.pan_mode;
            true
        }
        Key::Text(k) if k == " " => {
            s.turntable = !s.turntable;
            true
        }
        Key::Text(k) if k == "0" => {
            s.reset_camera();
            true
        }
        _ => false,
    }
}

struct GpuViewport {
    renderer: Renderer,
    blit: BlitPass,
    target: Option<(OffscreenTarget, BlitSource)>,
    target_px: (u32, u32),
}

impl GpuViewport {
    fn new(device: &wgpu::Device) -> Self {
        Self {
            renderer: Renderer::new(device, TargetFormats::default()),
            blit: BlitPass::new(device),
            target: None,
            target_px: (0, 0),
        }
    }

    fn ensure_target(&mut self, device: &wgpu::Device, px_w: u32, px_h: u32) {
        if self.target.is_none() || self.target_px != (px_w, px_h) {
            let target = OffscreenTarget::new(device, px_w, px_h, TargetFormats::default());
            let source = self.blit.bind(device, target.resolve_view());
            self.target = Some((target, source));
            self.target_px = (px_w, px_h);
        }
    }

    fn encode_scene(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        state: &AppState,
        px_w: u32,
        px_h: u32,
    ) {
        self.ensure_target(device, px_w, px_h);
        let (target, _) = self.target.as_ref().expect("offscreen target allocated");
        let aspect = px_w as f32 / px_h.max(1) as f32;
        let camera = state.camera.camera(aspect);
        let scene = state.active_scene();

        self.renderer.prepare(device, queue, scene, &camera);
        let clear = wgpu::Color {
            r: f64::from(scene.background[0]),
            g: f64::from(scene.background[1]),
            b: f64::from(scene.background[2]),
            a: 1.0,
        };
        let mut pass = target.begin(encoder, clear);
        self.renderer.draw(&mut pass);
    }
}

#[derive(Default)]
struct RelicCompositor {
    device_key: Option<DeviceKey>,
    gpu: Option<GpuViewport>,
    active: bool,
}

impl Compositor<AppState> for RelicCompositor {
    fn features(&self) -> wgpu::Features {
        wgpu::Features::empty()
    }

    fn render(&mut self, f: &mut Frame<'_, AppState>) {
        if self.device_key != Some(f.device_key()) {
            self.device_key = Some(f.device_key());
            self.gpu = Some(GpuViewport::new(f.device));
        }

        f.rt.state.step(f.dt as f32);
        self.active = f.rt.state.is_moving();

        let scale = f.rt.env.scale.max(1.0);
        let slot_px = f.rt.presented(VIEWPORT_KEY).map(|(rect, _)| {
            (
                ((rect[2] * scale).round() as u32).clamp(64, 2560),
                ((rect[3] * scale).round() as u32).clamp(64, 2560),
            )
        });

        let Some(gpu) = self.gpu.as_mut() else {
            return f.draw_ui();
        };
        gpu.blit.prepare(f.device, f.format);

        if let Some((px_w, px_h)) = slot_px {
            gpu.encode_scene(f.device, f.queue, f.encoder, &f.rt.state, px_w, px_h);
        }

        let (device, queue, clear) = (f.device, f.queue, f.rt.clear_color());
        f.ui.set_fade_stops(f.rt.fade_stops());
        f.ui.prepare(device, queue, &mut f.rt.text.atlas, &f.rt.instances, f.size);
        f.ui.draw_with(f.encoder, f.target, clear, &mut |pass, site| {
            if site.mark != RELIC_SLOT {
                return;
            }
            let Some((_, ref source)) = gpu.target else {
                return;
            };
            let [x, y, w, h] = site.instance.rect;
            gpu.blit.draw(
                queue,
                pass,
                source,
                [x - site.origin[0], y - site.origin[1], w, h],
                [site.size[0] as f32, site.size[1] as f32],
                site.format,
                site.srgb_blend,
            );
        });
    }

    fn release_gpu(&mut self) {
        self.device_key = None;
        self.gpu = None;
    }

    fn animating(&self) -> bool {
        self.active
    }
}

fn scene_sculpture(s: &mut AppState) {
    s.switch_mode(StudioMode::Sculpture);
    s.camera.step(2.0);
}

fn scene_materials(s: &mut AppState) {
    s.switch_mode(StudioMode::Materials);
    s.camera.step(2.0);
}

fn main() {
    let spec = AppSpec::<AppState> {
        on_key: Some(on_key),
        scenes: &[
            ("sculpture", scene_sculpture),
            ("materials", scene_materials),
        ],
        ..AppSpec::new(
            "Relic × Rune — Zero-Copy 3D Studio",
            (1280.0, 760.0),
            AppState::default,
            view,
        )
    };
    App::new(spec).compositor(RelicCompositor::default()).run();
}

#[cfg(test)]
mod tests {
    use super::*;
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
    fn sculpture_3d_raycast_click_triggers_spring_wave_and_hud_controls_work() {
        let env = Env {
            system_dark: true,
            scale: 2.0,
        };
        let mut rt = Runtime::new(AppState::default(), view, (1280.0, 760.0), env);
        rt.frame(0.0);

        assert_eq!(rt.state.mode, StudioMode::Sculpture);
        assert_eq!(rt.state.pulse_count, 0);

        // Project a 3D gold tile onto the laid-out Rune effect slot and send a real pointer click.
        let (rect, _) = rt.presented(VIEWPORT_KEY).expect("3D viewport laid out");
        let [rx, ry, rw, rh] = rect;
        let cam = rt.state.camera.camera(rw / rh);
        let [lx, ly] = cam
            .project_to_screen(rt.state.tiles[0].world_home, rw, rh)
            .expect("first tile projects into 3D viewport");

        rt.pointer_down(rx + lx, ry + ly);
        rt.pointer_up(rx + lx, ry + ly);
        rt.frame(1.0 / 60.0);
        rt.state.step(1.0 / 60.0);
        rt.frame(1.0 / 60.0);

        assert_eq!(rt.state.pulse_count, 1, "3D raycast click triggered wave");
        assert!(
            rt.state.tiles[0].spring.value > 0.0,
            "tile spring displaced forward"
        );

        // Toggle Turntable and Reset View via 2D Rune HUD overlay buttons.
        click(&mut rt, "btn-turntable");
        assert!(rt.state.turntable);
        click(&mut rt, "btn-reset");
        assert!(!rt.state.turntable);
    }

    #[test]
    fn materials_studio_3d_sphere_pick_and_sidebar_presets_fly_spring_camera() {
        let env = Env {
            system_dark: true,
            scale: 2.0,
        };
        let mut rt = Runtime::new(AppState::default(), view, (1280.0, 760.0), env);
        rt.frame(0.0);

        click(&mut rt, "tab-materials");
        assert_eq!(rt.state.mode, StudioMode::Materials);
        for _ in 0..30 {
            rt.state.step(0.05);
        }
        rt.frame(1.0 / 60.0);

        // Project sphere #2 (Burnished Copper) onto the 3D viewport and click it in 3D!
        let (rect, _) = rt.presented(VIEWPORT_KEY).expect("3D viewport laid out");
        let [rx, ry, rw, rh] = rect;
        let cam = rt.state.camera.camera(rw / rh);
        let orb_world = rt
            .state
            .materials_scene
            .world_matrix(rt.state.swatches[2].orb_node)
            .transform_point3(Vec3::ZERO);
        let [sx, sy] = cam
            .project_to_screen(orb_world, rw, rh)
            .expect("Burnished Copper sphere projects to screen");

        rt.pointer_down(rx + sx, ry + sy);
        rt.pointer_up(rx + sx, ry + sy);
        rt.state.step(1.0 / 60.0);
        rt.frame(1.0 / 60.0);

        assert_eq!(rt.state.selected_material, 2);
        assert!(
            (rt.state.camera.distance.target - 4.8).abs() < 1e-4,
            "SpringCamera zooms into close-up inspection on clicked sphere"
        );
    }
}
