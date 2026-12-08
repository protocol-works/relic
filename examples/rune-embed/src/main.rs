//! `rune-embed` — Zero-copy Relic 3D `Scene` + Cook-Torrance GGX PBR `Renderer` embedded
//! inside a 2D Rune desktop UI via `Compositor<S>` + `BlitPass`.
//!
//! * **Scene 1 (`[1] RELIC Sculpture`)** — Poster-grade 3D extruded beveled liquid-gold `RELIC`
//!   monolith (11-row × 3-layer deep mosaic cubes on pitch-black `#000000`) with hover sheen,
//!   click-to-shatter destruction physics, `[X]` Shatter All, and `[R]` left-to-right spiral
//!   rebuild with elastic `SpringValue` snap.
//! * **Scene 2 (`[2] Materials Studio`)** — 6-sphere Cook-Torrance GGX PBR showcase with
//!   click-to-focus `SpringCamera` inspection and interactive 2D Rune preset inspector.

#![forbid(unsafe_code)]

use std::f32::consts::TAU;

use relic::core::math::{hash, smoothstep};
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

const CELL: f32 = 0.285;
const CUBE_FILL: f32 = 0.90;
const LETTER_GAP_CELLS: f32 = 1.45;
const DEPTH_LAYERS: usize = 3;
const GLYPH_ROWS: usize = 11;

const POSTER_BG_HEX: u32 = 0x000000;
const STUDIO_BG_HEX: u32 = 0x07080b;

const SHATTER_BITE: usize = 16;
const GRAVITY: Vec3 = Vec3::new(0.0, -9.4, 0.0);
const REBUILD_SPREAD: f32 = 0.44;
const REBUILD_FLIGHT: f32 = 0.56;

/// Exact 11-row, 2-cube-stroke bitmap matching `demo/relic-poster.png`.
const POSTER_GLYPHS: [(char, &[&str; GLYPH_ROWS]); 5] = [
    (
        'R',
        &[
            "######..", "#######.", "##....##", "##....##", "##....##", "#######.", "######..",
            "##..##..", "##...##.", "##....##", "##....##",
        ],
    ),
    (
        'E',
        &[
            "#######", "#######", "##.....", "##.....", "######.", "######.", "##.....", "##.....",
            "##.....", "#######", "#######",
        ],
    ),
    (
        'L',
        &[
            "##.....", "##.....", "##.....", "##.....", "##.....", "##.....", "##.....", "##.....",
            "##.....", "#######", "#######",
        ],
    ),
    (
        'I',
        &[
            "##", "##", "##", "##", "##", "##", "##", "##", "##", "##", "##",
        ],
    ),
    (
        'C',
        &[
            "..####..", ".######.", "##....##", "##....##", "##......", "##......", "##......",
            "##....##", "##....##", ".######.", "..####..",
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

#[derive(Clone, Copy, Debug)]
enum CubeMotion {
    Intact,
    Flying {
        pos: Vec3,
        vel: Vec3,
        rot: Quat,
        ang_axis: Vec3,
        ang_speed: f32,
        age: f32,
    },
    Rebuilding {
        from_pos: Vec3,
        from_rot: Quat,
        delay: f32,
        elapsed: f32,
    },
}

struct GoldCube {
    node: NodeId,
    home_pos: Vec3,
    home_rot: Quat,
    norm_x: f32,
    base_color: [f32; 3],
    motion: CubeMotion,
    snap_spring: SpringValue,
}

impl GoldCube {
    fn is_intact(&self) -> bool {
        matches!(self.motion, CubeMotion::Intact)
    }

    fn current_pos(&self) -> Vec3 {
        match self.motion {
            CubeMotion::Intact => self.home_pos + Vec3::Z * (self.snap_spring.value * 0.16),
            CubeMotion::Flying { pos, .. } => pos,
            CubeMotion::Rebuilding {
                from_pos,
                delay,
                elapsed,
                ..
            } => {
                let u = ((elapsed - delay) / REBUILD_FLIGHT).clamp(0.0, 1.0);
                let e = smoothstep(0.0, 1.0, u);
                let arc = (u * std::f32::consts::PI).sin() * 0.85;
                from_pos.lerp(self.home_pos, e) + Vec3::new(0.0, arc * 0.55, arc * 0.75)
            }
        }
    }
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
    cubes: Vec<GoldCube>,
    swatches: Vec<SwatchEntry>,
    hovered_cube: Option<usize>,
    selected_material: usize,
    camera: SpringCamera,
    turntable: bool,
    pan_mode: bool,
    last_drag: [f32; 2],
    time: f32,
    shatter_events: u32,
}

impl Default for AppState {
    fn default() -> Self {
        let (sculpture_scene, cubes) = build_poster_sculpture_scene();
        let (materials_scene, swatches) = build_materials_scene();
        let mut s = Self {
            mode: StudioMode::Sculpture,
            sculpture_scene,
            materials_scene,
            cubes,
            swatches,
            hovered_cube: None,
            selected_material: 0,
            camera: Self::home_camera(StudioMode::Sculpture),
            turntable: false,
            pan_mode: false,
            last_drag: [0.0, 0.0],
            time: 0.0,
            shatter_events: 0,
        };
        s.sync_dynamic_poses();
        s
    }
}

fn build_poster_sculpture_scene() -> (Scene, Vec<GoldCube>) {
    // Key light positioned ~15 deg upper-left of camera so hammered front-cube facets sweep
    // directly across the Cook-Torrance GGX specular lobe & studio softbox (`relic-poster.png`).
    let mut scene = Scene::new()
        .with_background(POSTER_BG_HEX)
        .with_ambient_light(AmbientLight::new(0xfff4d8, 0.27))
        .with_directional_light(DirectionalLight::new(Vec3::new(-0.04, 0.22, 0.97), 1.46))
        .with_box_bevel(0.36);
    scene.environment_intensity = 1.38;

    let total_cols: f32 = POSTER_GLYPHS
        .iter()
        .map(|(_, rows)| rows[0].len() as f32)
        .sum::<f32>()
        + (POSTER_GLYPHS.len() - 1) as f32 * LETTER_GAP_CELLS;

    let total_w = total_cols * CELL;
    let total_h = GLYPH_ROWS as f32 * CELL;
    let cube_size = CELL * CUBE_FILL;

    let champagne = srgb_to_linear(hex_rgb(0xf8d878));
    let rich_gold = srgb_to_linear(hex_rgb(0xe5ab3c));
    let burnished = srgb_to_linear(hex_rgb(0xb87d20));

    let root = scene.add_group("relic-monolith", Transform::IDENTITY);
    let mut cubes = Vec::with_capacity(540);
    let mut cursor_cols = 0.0_f32;

    for (li, (ch, rows)) in POSTER_GLYPHS.iter().enumerate() {
        let cols = rows[0].len();
        for (r, line) in rows.iter().enumerate() {
            for (c, b) in line.bytes().enumerate() {
                if b != b'#' {
                    continue;
                }
                let x = -total_w * 0.5 + (cursor_cols + c as f32 + 0.5) * CELL;
                let y = total_h * 0.5 - (r as f32 + 0.5) * CELL;
                let norm_x = ((x + total_w * 0.5) / total_w.max(1e-4)).clamp(0.0, 1.0);

                for z_layer in 0..DEPTH_LAYERS {
                    let z = ((DEPTH_LAYERS as f32 - 1.0) * 0.5 - z_layer as f32) * CELL;
                    let home_pos = Vec3::new(x, y, z);

                    let seed = (li * 512 + r * 32 + c * 4 + z_layer) as i32;
                    let h0 = hash(seed, 11);
                    let h1 = hash(seed, 23);
                    let h2 = hash(seed, 37);
                    let h3 = hash(seed, 53);

                    // Hammered micro-facet tilt (`±0.135 rad`) so neighboring front cubes catch
                    // blazing champagne glints vs deep burnished gold (`relic-poster.png`).
                    let tilt_amp = if z_layer == 0 { 0.135 } else { 0.055 };
                    let home_rot = Quat::from_rotation_x((h0 - 0.5) * 2.0 * tilt_amp + 0.045)
                        * Quat::from_rotation_y((h1 - 0.5) * 2.0 * tilt_amp)
                        * Quat::from_rotation_z((h2 - 0.5) * 0.6 * tilt_amp);

                    let base_color = if z_layer == 0 {
                        if h3 > 0.58 {
                            mix_rgb(rich_gold, champagne, (h3 - 0.58) * 2.2)
                        } else {
                            mix_rgb(burnished, rich_gold, 0.38 + h3 * 0.92)
                        }
                    } else {
                        mix_rgb(burnished, rich_gold, 0.20 + h3 * 0.35)
                    };

                    let roughness = if z_layer == 0 {
                        (0.155 + h1 * 0.135).clamp(0.15, 0.29)
                    } else {
                        0.24 + h1 * 0.12
                    };

                    let mat = StandardMaterial::metal(base_color, roughness).with_rim(0.32);
                    let node = scene.add_mesh_to(
                        root,
                        Mesh::new(BoxGeometry::new(cube_size, cube_size, cube_size), mat)
                            .with_name(format!("gold-{ch}-{r}-{c}-{z_layer}"))
                            .with_transform(
                                Transform::from_translation(home_pos).with_rotation(home_rot),
                            ),
                    );

                    cubes.push(GoldCube {
                        node,
                        home_pos,
                        home_rot,
                        norm_x,
                        base_color,
                        motion: CubeMotion::Intact,
                        snap_spring: SpringValue::underdamped(0.0, 220.0, 0.34),
                    });
                }
            }
        }
        cursor_cols += cols as f32 + LETTER_GAP_CELLS;
    }

    (scene, cubes)
}

fn build_materials_scene() -> (Scene, Vec<SwatchEntry>) {
    let mut scene = Scene::new()
        .with_background(STUDIO_BG_HEX)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.38))
        .with_directional_light(DirectionalLight::new(Vec3::new(-0.42, 0.82, 0.68), 1.16))
        .with_fog(Fog::new(STUDIO_BG_HEX, 14.0, 36.0))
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
        let (focus, yaw, pitch, dist, fov) = match mode {
            // Framed with generous pitch-black margins matching `demo/relic-poster.png`.
            StudioMode::Sculpture => (Vec3::new(0.0, -0.04, 0.0), -0.03, 0.035, 18.4, 0.52),
            StudioMode::Materials => (Vec3::new(0.0, 1.35, 0.0), 0.08, 0.22, 12.6, 0.62),
        };
        let mut cam = SpringCamera::new(focus, yaw, pitch, dist);
        cam.fov_y = fov;
        cam.pitch_limits = (-0.65, 1.32);
        cam
    }

    fn active_scene(&self) -> &Scene {
        match self.mode {
            StudioMode::Sculpture => &self.sculpture_scene,
            StudioMode::Materials => &self.materials_scene,
        }
    }

    fn intact_count(&self) -> usize {
        self.cubes.iter().filter(|c| c.is_intact()).count()
    }

    fn any_shattered(&self) -> bool {
        self.cubes.iter().any(|c| !c.is_intact())
    }

    fn switch_mode(&mut self, mode: StudioMode) {
        if self.mode == mode {
            return;
        }
        self.mode = mode;
        self.hovered_cube = None;
        let home = Self::home_camera(mode);
        self.camera.fov_y = home.fov_y;
        self.reset_camera();
    }

    fn reset_camera(&mut self) {
        let home = Self::home_camera(self.mode);
        self.camera.fov_y = home.fov_y;
        self.camera.focus.set_target(home.focus.target);
        self.camera.yaw.set_target(home.yaw.target);
        self.camera.pitch.set_target(home.pitch.target);
        self.camera.distance.set_target(home.distance.target);
        self.turntable = false;
    }

    /// Blasts `bite_count` nearest intact cubes loose around `epicenter` with outward impulse,
    /// deterministic spin, and gravity, while neighboring intact cubes recoil with an elastic spring.
    fn shatter_near(&mut self, epicenter: Vec3, bite_count: usize) -> usize {
        let mut intact_indices: Vec<(usize, f32)> = self
            .cubes
            .iter()
            .enumerate()
            .filter(|(_, c)| c.is_intact())
            .map(|(i, c)| (i, c.home_pos.distance_squared(epicenter)))
            .collect();
        if intact_indices.is_empty() {
            return 0;
        }
        intact_indices.sort_by(|a, b| a.1.total_cmp(&b.1));

        self.shatter_events += 1;
        let salt = self.shatter_events as i32 * 97;
        let count = bite_count.min(intact_indices.len());

        for &(idx, dist_sq) in &intact_indices[..count] {
            let cube = &mut self.cubes[idx];
            let pos = cube.current_pos();
            let jx = hash(idx as i32 + salt, 3) - 0.5;
            let jy = hash(idx as i32 + salt, 7) - 0.5;
            let jz = hash(idx as i32 + salt, 13) - 0.5;

            let radial = (pos - epicenter + Vec3::new(jx * 0.25, jy * 0.25 + 0.12, 0.38))
                .normalize_or_zero();
            let falloff = (1.0 / (1.0 + dist_sq * 0.35)).clamp(0.42, 1.0);
            let speed = (3.4 + hash(idx as i32 + salt, 19) * 3.8) * falloff;
            let vel =
                radial * speed + Vec3::new(jx * 1.4, 1.55 + jy.abs() * 1.6, 1.4 + jz.abs() * 2.0);

            let axis =
                Vec3::new(jx * 2.0 + 0.15, jy * 2.0 - 0.1, jz * 2.0 + 0.2).normalize_or_zero();
            let ang_axis = if axis.length_squared() > 0.1 {
                axis
            } else {
                Vec3::Y
            };
            let ang_speed = 4.5 + hash(idx as i32 + salt, 29) * 7.5;

            cube.motion = CubeMotion::Flying {
                pos,
                vel,
                rot: cube.home_rot,
                ang_axis,
                ang_speed,
                age: 0.0,
            };
        }

        // Remaining intact neighbors recoil slightly from the blast wave.
        for &(idx, dist_sq) in &intact_indices[count..] {
            let d = dist_sq.sqrt();
            if d < 2.2 {
                let kick = (1.0 - d / 2.2) * 2.6;
                self.cubes[idx].snap_spring.impulse(-kick);
            }
        }

        self.hovered_cube = None;
        self.sync_dynamic_poses();
        count
    }

    /// Shatters every remaining intact cube in the `RELIC` sculpture at once (`[X]`).
    fn shatter_all(&mut self) {
        let remaining = self.intact_count();
        if remaining > 0 {
            self.shatter_near(Vec3::new(0.0, -0.1, -0.4), remaining);
        }
    }

    /// Sweeps all scattered cubes back into their exact home slots from left to right (`[R]`).
    fn rebuild_sculpture(&mut self) {
        let mut changed = false;
        for cube in &mut self.cubes {
            match cube.motion {
                CubeMotion::Intact => {}
                CubeMotion::Flying { pos, rot, .. } => {
                    cube.motion = CubeMotion::Rebuilding {
                        from_pos: pos,
                        from_rot: rot,
                        delay: cube.norm_x * REBUILD_SPREAD,
                        elapsed: 0.0,
                    };
                    changed = true;
                }
                CubeMotion::Rebuilding { .. } => {
                    let pos = cube.current_pos();
                    cube.motion = CubeMotion::Rebuilding {
                        from_pos: pos,
                        from_rot: cube.home_rot,
                        delay: cube.norm_x * REBUILD_SPREAD * 0.5,
                        elapsed: 0.0,
                    };
                    changed = true;
                }
            }
        }
        if changed {
            self.sync_dynamic_poses();
        }
    }

    fn focus_material(&mut self, idx: usize) {
        if idx >= self.swatches.len() {
            return;
        }
        self.selected_material = idx;
        if self.mode != StudioMode::Materials {
            self.mode = StudioMode::Materials;
            self.camera.fov_y = Self::home_camera(StudioMode::Materials).fov_y;
        }
        let ped = self.swatches[idx].pedestal_pos;
        self.swatches[idx].spring.impulse(4.4);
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

        for cube in &mut self.cubes {
            cube.snap_spring.step(dt);
            match &mut cube.motion {
                CubeMotion::Intact => {}
                CubeMotion::Flying {
                    pos,
                    vel,
                    rot,
                    ang_axis,
                    ang_speed,
                    age,
                } => {
                    *age += dt;
                    *vel += GRAVITY * dt;
                    *vel *= (1.0 - 0.25 * dt).max(0.0);
                    *pos += *vel * dt;
                    *rot = (Quat::from_axis_angle(*ang_axis, *ang_speed * dt) * *rot).normalize();
                    // Bounce off an invisible dark studio floor below the logo so scattered gold
                    // cubes stay visible and catch light before `[R]` rebuilds them!
                    let floor_y = -2.65;
                    if pos.y < floor_y {
                        pos.y = floor_y;
                        if vel.y < 0.0 {
                            vel.y = -vel.y * 0.46;
                            vel.x *= 0.82;
                            vel.z *= 0.82;
                            *ang_speed *= 0.72;
                        }
                    }
                }
                CubeMotion::Rebuilding { delay, elapsed, .. } => {
                    *elapsed += dt;
                    if *elapsed >= *delay + REBUILD_FLIGHT {
                        cube.motion = CubeMotion::Intact;
                        cube.snap_spring.impulse(2.4);
                    }
                }
            }
        }

        for sw in &mut self.swatches {
            sw.spring.step(dt);
        }
        self.sync_dynamic_poses();
    }

    fn sync_dynamic_poses(&mut self) {
        let hovered = self.hovered_cube;
        for (idx, cube) in self.cubes.iter().enumerate() {
            let (pos, rot, scale, pickable) = match cube.motion {
                CubeMotion::Intact => {
                    let s = (1.0 + cube.snap_spring.value * 0.12).clamp(0.84, 1.24);
                    (
                        cube.home_pos + Vec3::Z * (cube.snap_spring.value * 0.16),
                        cube.home_rot,
                        Vec3::splat(s),
                        true,
                    )
                }
                CubeMotion::Flying { pos, rot, .. } => (pos, rot, Vec3::ONE, false),
                CubeMotion::Rebuilding {
                    from_rot,
                    delay,
                    elapsed,
                    ..
                } => {
                    let u = ((elapsed - delay) / REBUILD_FLIGHT).clamp(0.0, 1.0);
                    let e = smoothstep(0.0, 1.0, u);
                    let spin = Quat::from_rotation_y((1.0 - e) * 2.4);
                    let rot = from_rot.slerp(cube.home_rot, e) * spin;
                    (cube.current_pos(), rot.normalize(), Vec3::ONE, false)
                }
            };

            if let Some(tf) = self.sculpture_scene.transform_mut(cube.node) {
                tf.position = pos;
                tf.rotation = rot;
                tf.scale = scale;
            }
            if let Some(mat) = self.sculpture_scene.material_mut(cube.node) {
                if pickable && hovered == Some(idx) {
                    mat.color = mix_rgb(cube.base_color, [1.0, 0.94, 0.72], 0.35);
                    mat.emissive = 0.24;
                } else {
                    mat.color = cube.base_color;
                    mat.emissive = 0.0;
                }
            }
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
            || !self.camera.focus.is_settled(1e-4)
            || self
                .cubes
                .iter()
                .any(|c| !c.is_intact() || !c.snap_spring.is_settled(1e-3))
            || self.swatches.iter().any(|s| !s.spring.is_settled(1e-3))
    }

    fn update_hover(&mut self, sx: f32, sy: f32, width: f32, height: f32) {
        if self.mode != StudioMode::Sculpture || width <= 1.0 || height <= 1.0 {
            if self.hovered_cube.take().is_some() {
                self.sync_dynamic_poses();
            }
            return;
        }
        let ray = self
            .camera
            .camera(width / height)
            .screen_ray(sx, sy, width, height);
        let next = self.sculpture_scene.pick(&ray).and_then(|hit| {
            self.cubes
                .iter()
                .position(|c| c.node == hit.tag && c.is_intact())
        });
        if next != self.hovered_cube {
            self.hovered_cube = next;
            self.sync_dynamic_poses();
        }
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
                // Find the nearest intact gold cube hit by the ray.
                let caster = self.sculpture_scene.raycaster();
                let mut best: Option<(f32, Vec3)> = None;
                for c in caster.colliders() {
                    if let Some(t) = c.shape.raycast(&ray)
                        && self
                            .cubes
                            .iter()
                            .any(|cube| cube.node == c.tag && cube.is_intact())
                        && best.is_none_or(|(bt, _)| t < bt)
                    {
                        best = Some((t, ray.at(t)));
                    }
                }
                if let Some((_, pt)) = best {
                    return self.shatter_near(pt, SHATTER_BITE) > 0;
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
        ui_color(0x11131a, 0.88)
    };
    let border = if active {
        ui_color(0xf4c75c, 0.68)
    } else {
        ui_color(0xffffff, 0.15)
    };
    let ink = if active {
        ui_color(0xf8da84, 1.0)
    } else {
        ui_color(0xe7e9ee, 0.94)
    };
    row()
        .key(key)
        .role("button")
        .label(label)
        .px(11.5)
        .py(6.0)
        .radius(6.0)
        .fill(fill)
        .border(1.0, border)
        .hover_fill(ui_color(0x202534, 0.95))
        .cursor(Cursor::Pointer)
        .on_press(on_click)
        .child(text(label).font(font_style(11.5, 520.0)).color(ink))
}

pub fn view(s: &AppState, _cx: &mut Cx<AppState>) -> El {
    let bg = ui_color(
        match s.mode {
            StudioMode::Sculpture => POSTER_BG_HEX,
            StudioMode::Materials => STUDIO_BG_HEX,
        },
        1.0,
    );
    let panel = ui_color(0x0b0d12, 1.0);
    let border = ui_color(0xffffff, 0.11);
    let fg = ui_color(0xf3f5f8, 1.0);
    let fg_muted = ui_color(0x9ca5b4, 1.0);

    let header = row()
        .key("top-header")
        .w_full()
        .h(50.0)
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
                        .font(font_style(15.0, 650.0))
                        .color(fg),
                )
                .child(
                    text("Embeddable, GPU-rendered 3D in Rust · Zero-copy 4× MSAA inside Rune Compositor<S>")
                        .font(font_style(11.0, 400.0))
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
        .cursor(Cursor::Pointer)
        .on_pointer_move_local(|s: &mut AppState, p, _tx| {
            s.update_hover(p.x, p.y, p.w, p.h);
        })
        .on_drag(
            |s: &mut AppState, d: &mut Drag, _tx: &mut Tx| match d.phase {
                Phase::Down => {
                    s.last_drag = [0.0, 0.0];
                }
                Phase::Move => {
                    // `Drag.dx / dy` in Rune are cumulative from drag start; compute incremental
                    // frame delta via `last_drag` so orbit & pan respond linearly 1:1.
                    let frame_dx = d.dx - s.last_drag[0];
                    let frame_dy = d.dy - s.last_drag[1];
                    s.last_drag = [d.dx, d.dy];

                    if s.pan_mode {
                        let scale = s.camera.distance.value * 0.0014;
                        let cam = s.camera.camera(1.0);
                        let forward = (cam.target - cam.eye).normalize_or_zero();
                        let right = forward.cross(Vec3::Y).normalize_or_zero();
                        let up = right.cross(forward).normalize_or_zero();
                        s.camera.pan_by((-right * frame_dx + up * frame_dy) * scale);
                    } else {
                        s.camera.orbit_by(-frame_dx * 0.0072, frame_dy * 0.0056);
                    }
                }
                Phase::Up => {
                    if d.dx.hypot(d.dy) < 5.0 && d.w > 1.0 && d.h > 1.0 {
                        s.click_viewport(d.x, d.y, d.w, d.h);
                    }
                }
            },
        )
        .on_wheel_handler(WheelHandler::new(|s: &mut AppState, ev, _| {
            let factor = (-ev.dy * 0.0018).exp();
            s.camera.zoom_by(factor);
            s.camera.distance.target = s.camera.distance.target.clamp(3.2, 34.0);
            true
        }));

    let total_cubes = s.cubes.len();
    let intact_cubes = s.intact_count();
    let shattered = s.any_shattered();

    let hint = match s.mode {
        StudioMode::Sculpture => {
            "Click any gold cube to shatter · [X] shatter all · [R] spiral rebuild · Drag to orbit · Scroll to zoom"
        }
        StudioMode::Materials => {
            "Click any 3D PBR sphere to fly SpringCamera into close-up inspection · Drag to orbit · Scroll to zoom"
        }
    };

    let mut bottom_controls = row().w_full().gap(8.0).center_y();
    if s.mode == StudioMode::Sculpture {
        bottom_controls = bottom_controls
            .child(hud_button(
                "btn-shatter",
                "Shatter [X]",
                false,
                |s: &mut AppState| s.shatter_all(),
            ))
            .child(hud_button(
                "btn-rebuild",
                "Rebuild [R]",
                shattered,
                |s: &mut AppState| s.rebuild_sculpture(),
            ));
    }
    bottom_controls = bottom_controls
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
        ))
        .child(el().grow(1.0))
        .child(
            row()
                .key("intact-pill")
                .px(11.0)
                .py(5.5)
                .radius(999.0)
                .fill(if shattered {
                    ui_color(0xf4c75c, 0.16)
                } else {
                    ui_color(0x0d1017, 0.82)
                })
                .border(
                    1.0,
                    if shattered {
                        ui_color(0xf4c75c, 0.55)
                    } else {
                        border
                    },
                )
                .child(
                    text(format!("Intact: {intact_cubes} / {total_cubes}"))
                        .font(font_style(11.0, 560.0))
                        .color(if shattered {
                            ui_color(0xf8da84, 1.0)
                        } else {
                            fg_muted
                        }),
                ),
        );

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
                    .fill(ui_color(0x090b10, 0.78))
                    .border(1.0, border)
                    .child(text(hint).font(font_style(11.0, 450.0)).color(fg_muted)),
            ),
        )
        .child(el().grow(1.0))
        .child(bottom_controls);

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
                .py(8.5)
                .gap(10.0)
                .center_y()
                .radius(7.0)
                .fill(if selected {
                    ui_color(0xf4c75c, 0.14)
                } else {
                    ui_color(0x131720, 0.92)
                })
                .border(
                    1.0,
                    if selected {
                        ui_color(0xf4c75c, 0.62)
                    } else {
                        border
                    },
                )
                .hover_fill(ui_color(0x1b2130, 1.0))
                .cursor(Cursor::Pointer)
                .on_press(move |s: &mut AppState| s.focus_material(i))
                .child(
                    el().size(17.0, 17.0)
                        .radius(8.5)
                        .fill(ui_color(spec.chip_hex, 1.0))
                        .border(1.0, ui_color(0xffffff, 0.25)),
                )
                .child(
                    col()
                        .grow(1.0)
                        .gap(2.0)
                        .child(text(spec.name).font(font_style(12.0, 560.0)).color(fg))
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
        .w(268.0)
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
            text("Click a preset to inspect Cook-Torrance GGX studio spheres in Scene 2.")
                .font(font_style(11.0, 400.0))
                .color(fg_muted)
                .wrap(),
        )
        .child(col().w_full().gap(6.5).children(swatch_cards))
        .child(el().grow(1.0))
        .child(
            col()
                .w_full()
                .px(10.0)
                .py(8.0)
                .gap(3.0)
                .radius(6.0)
                .fill(ui_color(0x07090d, 0.92))
                .border(1.0, border)
                .child(
                    text(format!(
                        "Instanced meshes: {} · 4× MSAA",
                        s.active_scene().meshes().len()
                    ))
                    .font(font_style(10.5, 520.0))
                    .color(fg_muted),
                )
                .child(
                    text(format!("Intact gold cubes: {intact_cubes} / {total_cubes}"))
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
        Key::Text(k) if k.eq_ignore_ascii_case("x") => {
            s.shatter_all();
            true
        }
        Key::Text(k) if k.eq_ignore_ascii_case("r") => {
            s.rebuild_sculpture();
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

fn scene_shattered(s: &mut AppState) {
    s.switch_mode(StudioMode::Sculpture);
    s.camera.step(2.0);
    // Knock two bites out of `R` and `L` and advance 0.24s so flying gold cubes tumble mid-air!
    s.shatter_near(Vec3::new(-2.8, 0.4, 0.3), SHATTER_BITE);
    s.shatter_near(Vec3::new(1.1, -0.3, 0.3), SHATTER_BITE);
    for _ in 0..15 {
        s.step(1.0 / 60.0);
    }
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
            ("shattered", scene_shattered),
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
    fn sculpture_3d_click_shatters_cluster_shatter_all_rebuilds_and_drag_is_linear() {
        let env = Env {
            system_dark: true,
            scale: 2.0,
        };
        let mut rt = Runtime::new(AppState::default(), view, (1280.0, 760.0), env);
        rt.frame(0.0);

        let total = rt.state.cubes.len();
        assert!(
            total > 400,
            "3-layer extruded poster sculpture has {total} cubes"
        );
        assert_eq!(rt.state.intact_count(), total);

        // 1. Project a front-layer 3D gold cube onto the Rune viewport and click to shatter a bite!
        let (rect, _) = rt.presented(VIEWPORT_KEY).expect("3D viewport laid out");
        let [rx, ry, rw, rh] = rect;
        let cam = rt.state.camera.camera(rw / rh);
        let [lx, ly] = cam
            .project_to_screen(rt.state.cubes[0].home_pos, rw, rh)
            .expect("first gold cube projects into 3D viewport");

        rt.pointer_down(rx + lx, ry + ly);
        rt.pointer_up(rx + lx, ry + ly);
        rt.frame(1.0 / 60.0);
        rt.state.step(0.12);
        rt.frame(1.0 / 60.0);

        assert_eq!(
            rt.state.intact_count(),
            total - SHATTER_BITE,
            "3D raycast click shattered SHATTER_BITE cubes"
        );

        // 2. Click `Shatter [X]` in the bottom Rune HUD -> blasts all remaining cubes loose!
        click(&mut rt, "btn-shatter");
        assert_eq!(rt.state.intact_count(), 0);

        // 3. Click `Rebuild [R]` -> spirals all scattered cubes back home left-to-right!
        click(&mut rt, "btn-rebuild");
        for _ in 0..24 {
            rt.state.step(0.05);
        }
        rt.frame(1.0 / 60.0);
        assert_eq!(
            rt.state.intact_count(),
            total,
            "all shattered gold cubes rebuilt into exact home slots"
        );

        // 4. Verify cumulative Drag.dx/dy uses `last_drag` so a 100px multi-step drag orbits
        // by exactly `100 * 0.0072` radians (1:1 linear, not quadratic sum!).
        let yaw_before = rt.state.camera.yaw.target;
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

        let expected_yaw = yaw_before - 100.0 * 0.0072;
        assert!(
            (rt.state.camera.yaw.target - expected_yaw).abs() < 1e-4,
            "expected linear yaw delta {expected_yaw}, got {}",
            rt.state.camera.yaw.target
        );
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
