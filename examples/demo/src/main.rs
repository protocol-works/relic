//! `demo` — interactive 60–120fps 3D viewer for Relic on `winit` + `wgpu`.
//!
//! Exercises [`Scene`], [`Renderer`], [`StandardMaterial`], [`Raycaster`], and [`SpringCamera`] /
//! [`SpringValue`] live in a resizable native window (and headlessly via `--snap PATH` for CI):
//!
//! * **Scene 1 (`1`)** — monumental 3-layer-deep, 3D beveled liquid-gold **`RELIC`** voxel
//!   sculpture floating in pure `#000000` obsidian space (matching `demo/relic-poster.png`).
//!   * **Hover** any gold tile to brighten its molten specular glint.
//!   * **Click** any gold tile (`scene.pick(&ray)`) to **shatter** a cluster of 12 gleaming gold
//!     cubes outward with 3D tumble spin, gravity, and an elastic shockwave across neighboring
//!     tiles (knocked-loose cubes automatically spiral back after a few seconds).
//!   * Press **`X`** to **shatter the entire `RELIC` sculpture** at once, or **`R`** to
//!     magnetically **spiral-rebuild** all scattered gold cubes from left to right with an elastic
//!     [`SpringValue`] snap!
//! * **Scene 2 (`2`)** — **Signature PBR Materials Showcase**: 6 high-subdivision spheres on
//!   beveled pedestals (**Liquid Gold**, **Brushed Titanium**, **Burnished Copper**, **Matte
//!   Obsidian**, **Satin Ceramic**, **Emissive Amber Core**). Click any sphere to smoothly fly
//!   [`SpringCamera`] into a close-up inspection view.
//! * **Controls** — left-drag to orbit, right/Shift-drag to pan, scroll to zoom, click 3D objects
//!   to shatter/focus, `R` to rebuild/wave, `X` to shatter all, `Space` for turntable, `1`/`2` to
//!   switch scenes, `0` to reset the camera, `Esc` to quit.

use std::error::Error;
use std::f32::consts::TAU;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use relic::core::math::{clamp01, ease_out_cubic, hash};
use relic::prelude::*;
use winit::application::ApplicationHandler;
use winit::dpi::{LogicalSize, PhysicalPosition, PhysicalSize};
use winit::event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::keyboard::{KeyCode, ModifiersState, PhysicalKey};
use winit::window::{Window, WindowAttributes, WindowId};

const WINDOW_TITLE: &str = "Relic — Interactive 3D Demo";
const CONTROL_LEGEND: &str = "Relic Demo — Click gold tile: shatter · [R] rebuild · [X] shatter all · Drag: orbit · Right/Shift-drag: pan · Scroll: zoom · [Space] turntable · [1] RELIC · [2] Materials · [0] reset · [Esc] quit";

const RELIC_BG_HEX: u32 = 0x000000;
const MATERIALS_BG_HEX: u32 = 0x050608;

/// World pitch between adjacent voxel centers in the `RELIC` sculpture.
const RELIC_CELL: f32 = 0.38;
/// Individual beveled gold cube scale (`< 1.0` leaves razor-sharp `#000000` crevices between tiles).
const TILE_FILL: f32 = 0.925;
/// Extruded Z-depth layers (`z = 0, -1, -2` -> 3 cubes deep, 492 beveled gold cubes total).
const DEPTH_LAYERS: usize = 3;
/// Spacing in voxel columns between adjacent letters.
const LETTER_GAP_COLS: f32 = 0.88;
/// Number of nearest intact gold cubes blasted loose by a single click (~8 XY cells × 3 Z layers).
const SHATTER_BITE: usize = 24;
/// Seconds before a shattered cube automatically begins spiraling home if `[R]` wasn't pressed yet.
const AUTO_REBUILD_AFTER: f32 = 4.6;
/// Duration of one cube's spiral-home flight during rebuild.
const REBUILD_FLIGHT_SECS: f32 = 0.68;
/// Left-to-right stagger across the word during `[R]` rebuild.
const REBUILD_SWEEP_SECS: f32 = 0.55;

const ORBIT_SENSITIVITY: f32 = 0.0072;
const CLICK_DRAG_THRESHOLD_PX: f32 = 5.0;
const MIN_DISTANCE: f32 = 2.6;
const MAX_DISTANCE: f32 = 42.0;

/// Poster-accurate 10-row chunky sans-serif `R E L I C` voxel letterforms (`164` cells × `3` layers = `492` cubes).
const POSTER_GLYPHS: [(char, &[&str]); 5] = [
    (
        'R',
        &[
            "#####.", "######", "##..##", "##..##", "######", "#####.", "##.##.", "##..##",
            "##..##", "##..##",
        ],
    ),
    (
        'E',
        &[
            "#####", "#####", "##...", "##...", "####.", "####.", "##...", "##...", "#####",
            "#####",
        ],
    ),
    (
        'L',
        &[
            "##...", "##...", "##...", "##...", "##...", "##...", "##...", "##...", "#####",
            "#####",
        ],
    ),
    (
        'I',
        &["##", "##", "##", "##", "##", "##", "##", "##", "##", "##"],
    ),
    (
        'C',
        &[
            "..###.", ".#####", "##..##", "##..##", "##....", "##....", "##..##", "##..##",
            ".#####", "..###.",
        ],
    ),
];

/// Builds a seamless 3D rounded/beveled liquid-gold ingot (`[-0.5, 0.5]^3`) with smooth
/// quarter-circle chamfered edge/corner normals, a crisp ingot border rim, and a sculpted
/// molten-gold reflection wave inside each face.
fn liquid_gold_cube_geometry() -> Geometry {
    const STOPS: [f32; 11] = [
        -0.50, -0.45, -0.38, -0.31, -0.17, 0.0, 0.17, 0.31, 0.38, 0.45, 0.50,
    ];
    const INNER: f32 = 0.38;
    const BEVEL_R: f32 = 0.12;

    // Right-handed `(out, right, up)` face frames (`right × up == out` -> guaranteed CCW front faces).
    let faces: [(Vec3, Vec3, Vec3, f32); 6] = [
        (Vec3::Z, Vec3::X, Vec3::Y, 0.35),
        (Vec3::NEG_Z, Vec3::NEG_X, Vec3::Y, 1.45),
        (Vec3::X, Vec3::NEG_Z, Vec3::Y, 2.55),
        (Vec3::NEG_X, Vec3::Z, Vec3::Y, 3.65),
        (Vec3::Y, Vec3::X, Vec3::NEG_Z, 4.75),
        (Vec3::NEG_Y, Vec3::X, Vec3::Z, 5.85),
    ];

    let n = STOPS.len();
    let mut vertices = Vec::with_capacity(6 * n * n);
    let mut indices = Vec::with_capacity(6 * (n - 1) * (n - 1) * 6);

    for (out, right, up, phase) in faces {
        let base = vertices.len() as u16;
        for (j, &sj) in STOPS.iter().enumerate() {
            for (i, &si) in STOPS.iter().enumerate() {
                let p_box = out * 0.5 + right * si + up * sj;
                let core = p_box.clamp(Vec3::splat(-INNER), Vec3::splat(INNER));
                let diff = p_box - core;
                let dir = diff.normalize_or(out);
                let mut pos = core + dir * BEVEL_R;

                // Molten-gold interior relief + crisp ingot frame border (tapering strictly to 0
                // at `±INNER` so rounded bevel seams remain 100% watertight).
                let nx = (si / INNER).clamp(-1.0, 1.0);
                let ny = (sj / INNER).clamp(-1.0, 1.0);
                let pool = ((1.0 - nx * nx) * (1.0 - ny * ny)).max(0.0);

                let a = nx * 1.45 + ny * 0.95 + phase;
                let b = ny * 1.60 - nx * 0.85 - phase * 0.7;
                let dish = -0.016 * pool + (0.014 * a.sin() + 0.010 * b.cos()) * pool;
                pos += out * dish;

                // Analytic normal perturbation: broad half-wave molten pillow across `±0.42 rad`
                // so every cube catches smooth dark-amber pools (`refl.y < -0.3`) beside blazing
                // Cook-Torrance GGX champagne-gold crests, framed by a crisp golden rim.
                let rim_x = nx * (1.0 - nx * nx) * 0.30 * (1.0 - ny * ny);
                let rim_y = ny * (1.0 - ny * ny) * 0.30 * (1.0 - nx * nx);
                let wave_r = (-0.38 * a.cos() + 0.22 * b.sin()) * pool + rim_x;
                let wave_u = (-0.32 * a.cos() - 0.36 * b.sin()) * pool + rim_y;
                let normal = (dir + right * wave_r + up * wave_u).normalize_or(dir);

                let uv = [i as f32 / (n - 1) as f32, j as f32 / (n - 1) as f32];
                vertices.push(Vertex::new(pos.to_array(), normal.to_array(), uv));
            }
        }

        let stride = n as u16;
        for j in 0..(n as u16 - 1) {
            for i in 0..(n as u16 - 1) {
                let p00 = base + j * stride + i;
                let p10 = p00 + 1;
                let p01 = p00 + stride;
                let p11 = p01 + 1;
                indices.extend_from_slice(&[p00, p10, p11, p00, p11, p01]);
            }
        }
    }

    Geometry::custom(MeshData::new(vertices, indices))
}

/// Active interactive 3D scene.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SceneKind {
    /// Scene 1: Poster-accurate 3D beveled liquid-gold `RELIC` sculpture with shatter & rebuild.
    Relic,
    /// Scene 2: 6-sphere Cook-Torrance GGX PBR Materials Showcase with click-to-focus fly-to.
    Materials,
}

impl SceneKind {
    fn home_camera(self) -> (Vec3, f32, f32, f32, f32) {
        match self {
            // Centered straight-on poster framing matching `demo/relic-poster.png`:
            // slightly above vertical center (`y = -0.26` target) with perspective revealing
            // gleaming 3-cube-deep gold inner walls across `R`, `E`, `L`, `I`, `C`.
            Self::Relic => (Vec3::new(0.0, -0.26, -0.35), 0.0, 0.015, 14.3, 0.53),
            Self::Materials => (Vec3::new(0.0, 1.32, 0.0), 0.08, 0.22, 12.8, 0.60),
        }
    }
}

struct Args {
    snap: Option<PathBuf>,
    width: u32,
    height: u32,
    scene: SceneKind,
    pulse: bool,
    shatter: bool,
    focus: Option<usize>,
}

fn parse_args() -> Result<Args, Box<dyn Error>> {
    let mut args = Args {
        snap: None,
        width: 1408,
        height: 768,
        scene: SceneKind::Relic,
        pulse: false,
        shatter: false,
        focus: None,
    };
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        let mut next_val = || it.next().ok_or_else(|| format!("{flag} requires a value"));
        match flag.as_str() {
            "--snap" | "--out" => args.snap = Some(PathBuf::from(next_val()?)),
            "--size" => {
                let raw = next_val()?;
                let (w, h) = raw.split_once('x').ok_or("--size expects WxH")?;
                args.width = w.parse::<u32>()?.max(1);
                args.height = h.parse::<u32>()?.max(1);
            }
            "--scene" => {
                let s = next_val()?;
                args.scene = match s.as_str() {
                    "1" | "relic" => SceneKind::Relic,
                    "2" | "materials" => SceneKind::Materials,
                    other => {
                        return Err(
                            format!("unknown --scene {other} (expected relic|materials)").into(),
                        );
                    }
                };
            }
            "--pulse" => args.pulse = true,
            "--shatter" => args.shatter = true,
            "--focus" => args.focus = Some(next_val()?.parse::<usize>()?),
            "-h" | "--help" => {
                println!(
                    "demo [--snap PATH] [--size WxH] [--scene relic|materials] [--shatter] [--pulse] [--focus 0..5]\n{CONTROL_LEGEND}"
                );
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument {other}").into()),
        }
    }
    Ok(args)
}

#[derive(Clone, Copy, Debug)]
enum TileMotion {
    Intact,
    Shattered {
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
        elapsed: f32,
        delay: f32,
        swirl_sign: f32,
    },
}

struct GoldTile {
    node: NodeId,
    home_pos: Vec3,
    home_rot: Quat,
    along_x: f32,
    base_color: [f32; 3],
    base_roughness: f32,
    seed: i32,
    shock: SpringValue,
    motion: TileMotion,
}

impl GoldTile {
    fn is_intact(&self) -> bool {
        matches!(self.motion, TileMotion::Intact)
    }

    fn current_pos(&self) -> Vec3 {
        match self.motion {
            TileMotion::Intact => self.home_pos + Vec3::Z * (self.shock.value * 0.22),
            TileMotion::Shattered { pos, .. } => pos,
            TileMotion::Rebuilding {
                from_pos,
                elapsed,
                delay,
                swirl_sign,
                ..
            } => {
                let t = clamp01((elapsed - delay) / REBUILD_FLIGHT_SECS);
                let e = ease_out_cubic(t);
                let arc = (t * std::f32::consts::PI).sin() * 0.65;
                from_pos.lerp(self.home_pos, e)
                    + Vec3::new(0.0, arc * 0.45 * swirl_sign, arc * 0.75)
            }
        }
    }
}

struct RelicSculpture {
    scene: Scene,
    tiles: Vec<GoldTile>,
    node_to_tile: Vec<Option<usize>>,
}

impl RelicSculpture {
    fn new() -> Self {
        let mut scene = Scene::new()
            .with_background(RELIC_BG_HEX)
            .with_ambient_light(AmbientLight::new(0xffdca0, 0.12))
            .with_directional_light(
                DirectionalLight::new(Vec3::new(-0.18, 0.32, 0.93), 2.15).with_color_hex(0xfff6e0),
            )
            .with_box_bevel(0.0);
        scene.environment_intensity = 1.62;

        let cube_geo = liquid_gold_cube_geometry();
        let gold_warm = srgb_to_linear(hex_rgb(0xffcb52));
        let gold_deep = srgb_to_linear(hex_rgb(0xf2ad2c));

        let total_cols: f32 = POSTER_GLYPHS
            .iter()
            .map(|(_, rows)| rows[0].len() as f32)
            .sum::<f32>()
            + (POSTER_GLYPHS.len() - 1) as f32 * LETTER_GAP_COLS;
        let word_width = total_cols * RELIC_CELL;
        let rows_h = POSTER_GLYPHS[0].1.len() as f32;
        let tile_size = RELIC_CELL * TILE_FILL;

        let root = scene.add_group("relic-word", Transform::IDENTITY);
        let mut tiles = Vec::with_capacity(512);
        let mut node_to_tile = Vec::new();

        let mut cursor_cols = 0.0_f32;
        for (li, (ch, rows)) in POSTER_GLYPHS.iter().enumerate() {
            let letter_cols = rows[0].len() as f32;
            let letter_x0 = -word_width * 0.5 + cursor_cols * RELIC_CELL;
            let letter_group = scene.add_group_to(root, ch.to_string(), Transform::IDENTITY);

            for (row, line) in rows.iter().enumerate() {
                for (col, byte) in line.bytes().enumerate() {
                    if byte != b'#' {
                        continue;
                    }
                    for z_layer in 0..DEPTH_LAYERS {
                        let seed = (li * 512 + row * 32 + col * 4 + z_layer) as i32;
                        let h1 = hash(seed, 3);
                        let h2 = hash(seed, 7);
                        let h3 = hash(seed, 11);

                        let x = letter_x0 + (col as f32 + 0.5) * RELIC_CELL;
                        let y = ((rows_h - 1.0) * 0.5 - row as f32) * RELIC_CELL;
                        let z = -(z_layer as f32) * RELIC_CELL;
                        let home_pos = Vec3::new(x, y, z);
                        let along_x =
                            ((x + word_width * 0.5) / word_width.max(1e-3)).clamp(0.0, 1.0);

                        // Deterministic 90° Z-quadrant roll + micro-facet tilt (`±0.08 rad`) so
                        // every cube's molten liquid-gold wave swirls in an organic orientation
                        // while sharing a single 486-instance hardware draw call.
                        let quadrant = ((seed.unsigned_abs() as usize)
                            .wrapping_mul(7)
                            .wrapping_add(row * 3 + col * 5))
                            % 4;
                        let roll_z =
                            quadrant as f32 * std::f32::consts::FRAC_PI_2 + (h3 - 0.5) * 0.04;
                        let tilt_x = (h1 - 0.5) * 0.21;
                        let tilt_y = (h2 - 0.5) * 0.21;
                        let home_rot = Quat::from_rotation_x(tilt_x)
                            * Quat::from_rotation_y(tilt_y)
                            * Quat::from_rotation_z(roll_z);

                        // Cohesive 24k molten gold alloy across every cube (zero brown checkerboard;
                        // bright/dark contrast comes naturally from the sculpted molten wave normals!).
                        let base_color = mix_rgb(gold_deep, gold_warm, 0.35 + 0.55 * h1);
                        let base_roughness = 0.058 + 0.026 * h2;

                        // Deeper Z layers sit darker inside the 3D extrusion crevices for rich AO.
                        let depth_ao = 1.0 - z_layer as f32 * 0.20;
                        let shaded_color = [
                            base_color[0] * depth_ao,
                            base_color[1] * depth_ao,
                            base_color[2] * depth_ao,
                        ];

                        let mat =
                            StandardMaterial::metal(shaded_color, base_roughness).with_rim(0.42);
                        let node = scene.add_mesh_to(
                            letter_group,
                            Mesh::new(cube_geo.clone(), mat).with_transform(Transform {
                                position: home_pos,
                                rotation: home_rot,
                                scale: Vec3::splat(tile_size),
                                visible: true,
                            }),
                        );

                        let tile_idx = tiles.len();
                        if node.index() >= node_to_tile.len() {
                            node_to_tile.resize(node.index() + 1, None);
                        }
                        node_to_tile[node.index()] = Some(tile_idx);

                        tiles.push(GoldTile {
                            node,
                            home_pos,
                            home_rot,
                            along_x,
                            base_color: shaded_color,
                            base_roughness,
                            seed,
                            shock: SpringValue::underdamped(0.0, 190.0, 0.34),
                            motion: TileMotion::Intact,
                        });
                    }
                }
            }

            cursor_cols += letter_cols + LETTER_GAP_COLS;
        }

        Self {
            scene,
            tiles,
            node_to_tile,
        }
    }

    fn tile_for_node(&self, node: NodeId) -> Option<usize> {
        self.node_to_tile.get(node.index()).copied().flatten()
    }

    fn intact_count(&self) -> usize {
        self.tiles.iter().filter(|t| t.is_intact()).count()
    }

    /// Blasts loose `hit_idx` + its nearest `bite - 1` intact neighbors, sending gleaming gold
    /// cubes tumbling through 3D space while delivering an elastic shockwave to nearby intact tiles.
    fn shatter_around(&mut self, hit_idx: usize, impact_point: Vec3, bite: usize) -> usize {
        let Some(origin) = self.tiles.get(hit_idx).map(|t| t.home_pos) else {
            return 0;
        };

        let mut candidates: Vec<(f32, usize)> = self
            .tiles
            .iter()
            .enumerate()
            .filter(|(_, t)| t.is_intact())
            .map(|(i, t)| {
                // Weight XY tighter than Z so a single click bites cleanly through all 3 Z layers!
                let d = t.home_pos - origin;
                let metric = d.x * d.x + d.y * d.y + (d.z * 0.28).powi(2);
                (metric, i)
            })
            .collect();
        candidates.sort_by(|a, b| a.0.total_cmp(&b.0));

        let take = bite.min(candidates.len());
        for (rank, &(_, idx)) in candidates.iter().take(take).enumerate() {
            self.launch_tile(idx, impact_point, 1.0 - rank as f32 * 0.04);
        }

        // Elastic shockwave across neighboring intact gold tiles just outside the blast crater.
        for &(dist_sq, idx) in candidates.iter().skip(take) {
            let dist = dist_sq.sqrt();
            if dist < 2.1 {
                let falloff = (1.0 - dist / 2.1).powi(2);
                self.tiles[idx].shock.impulse(6.8 * falloff);
            }
        }

        take
    }

    /// Detonates every remaining intact gold tile outward from the sculpture center (`[X]`).
    fn shatter_all(&mut self) -> usize {
        let mut count = 0;
        for idx in 0..self.tiles.len() {
            if self.tiles[idx].is_intact() {
                self.launch_tile(idx, Vec3::new(0.0, 0.0, -0.6), 1.35);
                count += 1;
            }
        }
        count
    }

    fn launch_tile(&mut self, idx: usize, blast_origin: Vec3, power: f32) {
        let tile = &mut self.tiles[idx];
        let start_pos = tile.current_pos();
        let h1 = hash(tile.seed, 21) - 0.5;
        let h2 = hash(tile.seed, 23) - 0.5;
        let h3 = hash(tile.seed, 29) - 0.5;

        let radial = (start_pos - blast_origin + Vec3::new(h1 * 0.45, h2 * 0.45, 0.55))
            .normalize_or(Vec3::Z);
        let speed = (3.2 + 3.4 * hash(tile.seed, 31)) * power;
        let vel = Vec3::new(
            radial.x * speed * 1.15,
            radial.y * speed + 1.85 * power,
            radial.z.abs() * speed * 0.95 + 1.35 * power + h3 * 1.4,
        );
        let ang_axis = Vec3::new(h1 + 0.12, h2 - 0.08, h3 + 0.15).normalize_or(Vec3::Y);
        let ang_speed = 5.5 + 9.5 * hash(tile.seed, 37);

        tile.motion = TileMotion::Shattered {
            pos: start_pos,
            vel,
            rot: tile.home_rot,
            ang_axis,
            ang_speed,
            age: 0.0,
        };
    }

    /// Smoothly spirals every shattered gold tile back into its exact home slot from left to right (`[R]`).
    fn rebuild(&mut self) -> usize {
        let mut rebuilt = 0;
        for tile in &mut self.tiles {
            match tile.motion {
                TileMotion::Shattered { pos, rot, .. } => {
                    let swirl_sign = if hash(tile.seed, 41) >= 0.5 {
                        1.0
                    } else {
                        -1.0
                    };
                    tile.motion = TileMotion::Rebuilding {
                        from_pos: pos,
                        from_rot: rot,
                        elapsed: 0.0,
                        delay: tile.along_x * REBUILD_SWEEP_SECS,
                        swirl_sign,
                    };
                    rebuilt += 1;
                }
                TileMotion::Rebuilding { .. } => {
                    rebuilt += 1;
                }
                TileMotion::Intact => {}
            }
        }
        if rebuilt == 0 {
            // If every tile is already intact, send a gleaming left-to-right spring ripple across `RELIC`!
            for tile in &mut self.tiles {
                let phase = tile.along_x * TAU;
                tile.shock.impulse(4.8 + phase.sin() * 1.8);
            }
        }
        rebuilt
    }

    fn step(&mut self, dt: f32, hovered_node: Option<NodeId>, time: f32) {
        self.scene.time = time;
        let tile_base_scale = RELIC_CELL * TILE_FILL;
        let gold_hot = srgb_to_linear(hex_rgb(0xfff1be));

        for tile in &mut self.tiles {
            tile.shock.step(dt);
            let is_hovered = hovered_node == Some(tile.node) && tile.is_intact();

            let (pos, rot, scale_mul, flash, pickable) = match &mut tile.motion {
                TileMotion::Intact => {
                    let lift = tile.shock.value;
                    let p = tile.home_pos + Vec3::new(0.0, lift * 0.05, lift * 0.24);
                    let r = Quat::from_rotation_y(lift * 0.22) * tile.home_rot;
                    let s = if is_hovered { 1.05 } else { 1.0 };
                    let glow = (lift.abs() * 0.35 + if is_hovered { 0.24 } else { 0.0 }).min(0.85);
                    (p, r, s, glow, true)
                }
                TileMotion::Shattered {
                    pos,
                    vel,
                    rot,
                    ang_axis,
                    ang_speed,
                    age,
                } => {
                    *age += dt;
                    // Ballistic gravity + subtle air drag + invisible obsidian floor bounce at `y = -3.35`
                    vel.y -= 9.6 * dt;
                    *vel *= (1.0 - 0.35 * dt).max(0.0);
                    *pos += *vel * dt;
                    if pos.y < -3.35 {
                        pos.y = -3.35;
                        if vel.y < 0.0 {
                            vel.y = -vel.y * 0.44;
                            vel.x *= 0.80;
                            vel.z *= 0.80;
                            *ang_speed *= 0.72;
                        }
                    }
                    *rot = Quat::from_axis_angle(*ang_axis, *ang_speed * dt) * *rot;

                    let impact_flash = (0.95 * (-*age * 8.5).exp()).max(0.0);
                    if *age >= AUTO_REBUILD_AFTER {
                        let from_p = *pos;
                        let from_r = *rot;
                        let swirl_sign = if hash(tile.seed, 41) >= 0.5 {
                            1.0
                        } else {
                            -1.0
                        };
                        tile.motion = TileMotion::Rebuilding {
                            from_pos: from_p,
                            from_rot: from_r,
                            elapsed: 0.0,
                            delay: 0.0,
                            swirl_sign,
                        };
                        (from_p, from_r, 1.0, 0.15, false)
                    } else {
                        (*pos, *rot, 1.0, impact_flash, false)
                    }
                }
                TileMotion::Rebuilding {
                    from_pos,
                    from_rot,
                    elapsed,
                    delay,
                    swirl_sign,
                } => {
                    *elapsed += dt;
                    let raw = (*elapsed - *delay) / REBUILD_FLIGHT_SECS;
                    if raw >= 1.0 {
                        tile.motion = TileMotion::Intact;
                        tile.shock.impulse(3.1);
                        (tile.home_pos, tile.home_rot, 1.0, 0.30, true)
                    } else if raw <= 0.0 {
                        (*from_pos, *from_rot, 1.0, 0.05, false)
                    } else {
                        let e = ease_out_cubic(raw);
                        let arc = (raw * std::f32::consts::PI).sin();
                        let spiral_angle = (1.0 - e) * 4.2 * *swirl_sign;
                        let p = from_pos.lerp(tile.home_pos, e)
                            + Vec3::new(
                                spiral_angle.sin() * 0.28 * arc,
                                arc * 0.42 * *swirl_sign,
                                arc * 0.78,
                            );
                        let r = from_rot.slerp(tile.home_rot, e);
                        (p, r, 0.92 + 0.08 * e, 0.25 * arc, false)
                    }
                }
            };

            if let Some(tf) = self.scene.transform_mut(tile.node) {
                tf.position = pos;
                tf.rotation = rot;
                tf.scale = Vec3::splat(tile_base_scale * scale_mul);
            }
            if let Some(mat) = self.scene.material_mut(tile.node) {
                mat.color = if is_hovered {
                    mix_rgb(tile.base_color, gold_hot, 0.38)
                } else if flash > 0.05 {
                    mix_rgb(tile.base_color, gold_hot, (flash * 0.45).min(0.45))
                } else {
                    tile.base_color
                };
                mat.roughness = if is_hovered {
                    (tile.base_roughness * 0.65).max(0.045)
                } else {
                    tile.base_roughness
                };
                mat.emissive = flash;
            }
            let _ = pickable;
        }
    }

    /// Raycasts only currently **intact** gold tiles so flying debris never blocks clicks on the logo.
    fn pick_intact(&self, ray: &Ray) -> Option<(usize, Vec3)> {
        let half = Vec3::splat(RELIC_CELL * TILE_FILL * 0.5);
        let mut caster = Raycaster::new();
        for (idx, tile) in self.tiles.iter().enumerate() {
            if !tile.is_intact() {
                continue;
            }
            let pos = tile.current_pos();
            caster.push(Collider::aabb(idx, Aabb::from_center_half(pos, half)));
        }
        // Verify `Scene::pick` works on the scene hierarchy while preferring intact tiles when debris overlaps.
        if let Some(scene_hit) = self.scene.pick(ray)
            && let Some(idx) = self.tile_for_node(scene_hit.tag)
            && self.tiles[idx].is_intact()
        {
            return Some((idx, scene_hit.point));
        }
        caster.cast(ray).map(|h| (h.tag, h.point))
    }
}

struct MaterialSwatch {
    name: &'static str,
    sphere_node: NodeId,
    trim_node: NodeId,
    base_material: StandardMaterial,
    sphere_home: Vec3,
    bob: SpringValue,
}

struct MaterialsGallery {
    scene: Scene,
    swatches: Vec<MaterialSwatch>,
    focused: Option<usize>,
}

impl MaterialsGallery {
    fn new() -> Self {
        let mut scene = Scene::new()
            .with_background(MATERIALS_BG_HEX)
            .with_ambient_light(AmbientLight::new(0xffffff, 0.38))
            .with_directional_light(DirectionalLight::new(Vec3::new(-0.42, 0.82, 0.68), 1.15))
            .with_fog(Fog::new(MATERIALS_BG_HEX, 14.0, 38.0))
            .with_box_bevel(0.14);

        let slate = StandardMaterial::new(srgb_to_linear(hex_rgb(0x1b1e25)), 0.18, 0.58);
        let slate_dark = StandardMaterial::new(srgb_to_linear(hex_rgb(0x12141a)), 0.12, 0.72);
        scene.add_mesh(
            Mesh::new(BoxGeometry::new(13.8, 0.16, 3.6), slate_dark)
                .with_xyz(0.0, 0.08, -0.05)
                .with_pickable(false),
        );

        let gold = StandardMaterial::gold();
        let chrome = StandardMaterial::chrome();
        let copper = StandardMaterial::copper();
        let obsidian = StandardMaterial::obsidian();
        let ceramic = StandardMaterial::ceramic();
        let amber = StandardMaterial::amber_core();

        let specs: [(&str, StandardMaterial, [f32; 3]); 6] = [
            ("Liquid Gold", gold, gold.color),
            ("Brushed Titanium", chrome, chrome.color),
            ("Burnished Copper", copper, copper.color),
            (
                "Matte Obsidian",
                obsidian,
                srgb_to_linear(hex_rgb(0x4f9e9b)),
            ),
            ("Satin Ceramic", ceramic, gold.color),
            ("Emissive Amber Core", amber, amber.color),
        ];

        let mut swatches = Vec::with_capacity(specs.len());
        for (i, (name, material, accent)) in specs.into_iter().enumerate() {
            let t = i as f32 / (specs.len() - 1) as f32 - 0.5;
            let x = t * 10.6;
            let z = (t.abs() * 1.8).powi(2) * 0.45 - 0.35;
            let ped = scene.add_group(name, Transform::from_xyz(x, 0.0, z));
            scene.add_mesh_to(
                ped,
                Mesh::new(BoxGeometry::new(1.32, 0.42, 1.32), slate)
                    .with_xyz(0.0, 0.36, 0.0)
                    .with_pickable(false),
            );
            let trim_node = scene.add_mesh_to(
                ped,
                Mesh::new(
                    BoxGeometry::new(1.06, 0.08, 1.06),
                    StandardMaterial::metal(accent, 0.20),
                )
                .with_xyz(0.0, 0.61, 0.0)
                .with_pickable(false),
            );
            let sphere_node = scene.add_mesh_to(
                ped,
                Mesh::new(SphereGeometry::new(0.76, 64), material).with_xyz(0.0, 1.48, 0.0),
            );
            let sphere_home = scene.world_matrix(sphere_node).transform_point3(Vec3::ZERO);
            swatches.push(MaterialSwatch {
                name,
                sphere_node,
                trim_node,
                base_material: material,
                sphere_home,
                bob: SpringValue::underdamped(0.0, 110.0, 0.36),
            });
        }

        Self {
            scene,
            swatches,
            focused: None,
        }
    }

    #[cfg(test)]
    fn sphere_pos(&self, index: usize, time: f32) -> Vec3 {
        let s = &self.swatches[index];
        let idle = (time * 1.4 + index as f32 * 0.9).sin() * 0.035;
        s.sphere_home + Vec3::Y * (idle + s.bob.value * 0.22)
    }

    fn swatch_for_node(&self, node: NodeId) -> Option<usize> {
        self.swatches.iter().position(|s| s.sphere_node == node)
    }

    fn wave(&mut self) {
        for (i, s) in self.swatches.iter_mut().enumerate() {
            s.bob.impulse(4.8 - i as f32 * 0.35);
        }
    }

    fn step(&mut self, dt: f32, hovered_swatch: Option<usize>, time: f32) {
        self.scene.time = time;
        for (i, s) in self.swatches.iter_mut().enumerate() {
            s.bob.step(dt);
            let selected = self.focused == Some(i) || hovered_swatch == Some(i);
            let idle = (time * 1.4 + i as f32 * 0.9).sin() * 0.035;
            if let Some(tf) = self.scene.transform_mut(s.sphere_node) {
                tf.position.y = 1.48 + idle + s.bob.value * 0.22;
                tf.scale = Vec3::splat(if selected { 0.80 / 0.76 } else { 1.0 });
            }
            if let Some(tf) = self.scene.transform_mut(s.trim_node) {
                tf.rotation = Quat::from_rotation_y(i as f32 * 0.12 + time * 0.15);
            }
            if let Some(mat) = self.scene.material_mut(s.trim_node) {
                mat.emissive = if selected { 0.45 } else { 0.0 };
            }
            if let Some(mat) = self.scene.material_mut(s.sphere_node) {
                let mut m = s.base_material;
                if selected && m.emissive < 0.5 {
                    m.rim = (m.rim + 0.25).min(1.0);
                }
                *mat = m;
            }
        }

        let gold = self.swatches[0].base_material.color;
        self.scene.clear_ribbons();
        let ring_pts: Vec<Vec3> = (0..72)
            .map(|k| {
                let a = TAU * k as f32 / 72.0 + time * 0.25;
                Vec3::new(
                    a.cos() * 6.6,
                    0.2 + (a * 2.0).sin() * 0.08,
                    a.sin() * 1.9 - 0.05,
                )
            })
            .collect();
        self.scene
            .add_ribbon(RibbonCurve::polyline(ring_pts, true, 0.055, gold, 0.65));
        self.scene.add_ribbon(RibbonCurve::bezier(
            Vec3::new(-5.8, 2.5, -1.2),
            Vec3::new(0.0, 3.35 + (time * 0.8).sin() * 0.18, -2.0),
            Vec3::new(5.8, 2.5, -1.2),
            0.06,
            gold,
            0.55,
            40,
        ));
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
    gallery: MaterialsGallery,
}

impl DemoWorld {
    fn new(scene: SceneKind, auto_orbit: bool) -> Self {
        let (focus, yaw, pitch, distance, fov_y) = scene.home_camera();
        let mut rig = SpringCamera::new(focus, yaw, pitch, distance);
        rig.fov_y = fov_y;
        let mut world = Self {
            scene,
            rig,
            auto_orbit,
            time: 1.2,
            hovered_node: None,
            hovered_swatch: None,
            relic: RelicSculpture::new(),
            gallery: MaterialsGallery::new(),
        };
        world.relic.step(0.0, None, world.time);
        world.gallery.step(0.0, None, world.time);
        world
    }

    fn active_scene(&self) -> &Scene {
        match self.scene {
            SceneKind::Relic => &self.relic.scene,
            SceneKind::Materials => &self.gallery.scene,
        }
    }

    fn set_scene(&mut self, scene: SceneKind) {
        if self.scene == scene {
            return;
        }
        self.scene = scene;
        self.hovered_node = None;
        self.hovered_swatch = None;
        self.gallery.focused = None;
        let (_, _, _, _, fov_y) = scene.home_camera();
        self.rig.fov_y = fov_y;
        self.reset_camera();
    }

    fn reset_camera(&mut self) {
        self.gallery.focused = None;
        let (focus, home_yaw, pitch, distance, fov_y) = self.scene.home_camera();
        self.rig.fov_y = fov_y;
        let nearest_yaw = home_yaw + ((self.rig.yaw.value - home_yaw) / TAU).round() * TAU;
        self.rig.yaw.set_target(nearest_yaw);
        self.rig.pitch.set_target(pitch);
        self.rig.distance.set_target(distance);
        self.rig.focus.set_target(focus);
    }

    fn focus_swatch(&mut self, index: usize, snap: bool) {
        let Some(swatch) = self.gallery.swatches.get_mut(index) else {
            return;
        };
        swatch.bob.impulse(4.2);
        let focus = swatch.sphere_home;
        let target_yaw = (focus.x * 0.045).clamp(-0.35, 0.35);
        self.gallery.focused = Some(index);
        if snap {
            self.rig.focus.snap(focus);
            self.rig.yaw.snap(target_yaw);
            self.rig.pitch.snap(0.18);
            self.rig.distance.snap(3.8);
        } else {
            let nearest_yaw = target_yaw + ((self.rig.yaw.value - target_yaw) / TAU).round() * TAU;
            self.rig.focus.set_target(focus);
            self.rig.yaw.set_target(nearest_yaw);
            self.rig.pitch.set_target(0.18);
            self.rig.distance.set_target(3.8);
        }
    }

    fn toggle_turntable(&mut self) {
        self.auto_orbit = !self.auto_orbit;
    }

    fn trigger_rebuild_or_wave(&mut self) {
        match self.scene {
            SceneKind::Relic => {
                let _ = self.relic.rebuild();
            }
            SceneKind::Materials => self.gallery.wave(),
        }
    }

    fn trigger_shatter_all(&mut self) {
        if self.scene == SceneKind::Relic {
            let _ = self.relic.shatter_all();
        }
    }

    fn orbit_drag(&mut self, dx: f32, dy: f32) {
        self.rig
            .orbit_by(-dx * ORBIT_SENSITIVITY, dy * ORBIT_SENSITIVITY);
    }

    fn pan_drag(&mut self, dx: f32, dy: f32, viewport_w: f32, viewport_h: f32) {
        let aspect = viewport_w.max(1.0) / viewport_h.max(1.0);
        let cam = self.rig.camera(aspect);
        let forward = cam.forward();
        let right = forward.cross(Vec3::Y).normalize_or(Vec3::X);
        let up = right.cross(forward).normalize_or(Vec3::Y);
        let world_per_px =
            self.rig.distance.value * 2.0 * (self.rig.fov_y * 0.5).tan() / viewport_h.max(1.0);
        self.rig.pan_by((-right * dx + up * dy) * world_per_px);
    }

    fn zoom_wheel(&mut self, factor: f32) {
        self.rig.zoom_by(factor);
        self.rig.distance.target = self.rig.distance.target.clamp(MIN_DISTANCE, MAX_DISTANCE);
    }

    fn update_hover(&mut self, x: f32, y: f32, width: f32, height: f32) {
        if width <= 0.0 || height <= 0.0 {
            self.hovered_node = None;
            self.hovered_swatch = None;
            return;
        }
        let ray = self
            .rig
            .camera(width / height)
            .screen_ray(x, y, width, height);
        match self.scene {
            SceneKind::Relic => {
                self.hovered_node = self
                    .relic
                    .pick_intact(&ray)
                    .map(|(idx, _)| self.relic.tiles[idx].node);
                self.hovered_swatch = None;
            }
            SceneKind::Materials => {
                let hit = self.gallery.scene.pick(&ray);
                self.hovered_node = hit.map(|h| h.tag);
                self.hovered_swatch = hit.and_then(|h| self.gallery.swatch_for_node(h.tag));
            }
        }
    }

    /// Casts a picking ray through `(x, y)` and triggers either a 12-cube gold shatter blast
    /// (Scene 1) or camera fly-to material inspection (Scene 2). Returns affected object count.
    fn click_at(&mut self, x: f32, y: f32, width: f32, height: f32) -> usize {
        if width <= 0.0 || height <= 0.0 {
            return 0;
        }
        let ray = self
            .rig
            .camera(width / height)
            .screen_ray(x, y, width, height);

        match self.scene {
            SceneKind::Relic => {
                if let Some((tile_idx, hit_pt)) = self.relic.pick_intact(&ray) {
                    let taken = self.relic.shatter_around(tile_idx, hit_pt, SHATTER_BITE);
                    self.hovered_node = None;
                    return taken;
                }
                0
            }
            SceneKind::Materials => {
                let hit = self.gallery.scene.pick(&ray);
                if let Some(idx) = hit.and_then(|h| self.gallery.swatch_for_node(h.tag)) {
                    self.focus_swatch(idx, false);
                    let s = &self.gallery.swatches[idx];
                    println!(
                        "focused '{}' (metallic={:.2}, roughness={:.2}, emissive={:.2})",
                        s.name,
                        s.base_material.metallic,
                        s.base_material.roughness,
                        s.base_material.emissive
                    );
                    1
                } else if self.gallery.focused.is_some() {
                    self.reset_camera();
                    0
                } else {
                    0
                }
            }
        }
    }

    fn step(&mut self, dt: f32, pointer_dragging: bool) {
        let dt = dt.clamp(0.0, 0.05);
        self.time += dt;
        if self.auto_orbit && !pointer_dragging {
            self.rig.yaw.target += dt * 0.24;
        }
        self.rig.step(dt);
        self.relic.step(dt, self.hovered_node, self.time);
        self.gallery.step(dt, self.hovered_swatch, self.time);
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

    if let Some(idx) = args.focus {
        world.set_scene(SceneKind::Materials);
        world.focus_swatch(idx, true);
    }
    if args.shatter {
        // Project two front-layer gold tiles (upper-right of 'E' and top of 'C') and bite clean
        // 3D chunks out of both letters, stepping 0.36s so gleaming gold cubes tumble mid-air!
        let w = args.width as f32;
        let h = args.height as f32;
        let cam = world.rig.camera(w / h);
        for target_x in [-1.55_f32, 3.35_f32] {
            if let Some(tile) = world
                .relic
                .tiles
                .iter()
                .filter(|t| t.is_intact() && t.home_pos.z == 0.0 && t.home_pos.y > 0.55)
                .min_by(|a, b| {
                    (a.home_pos.x - target_x)
                        .abs()
                        .total_cmp(&(b.home_pos.x - target_x).abs())
                })
                .map(|t| t.home_pos)
                && let Some([sx, sy]) = cam.project_to_screen(tile, w, h)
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
    renderer.render(
        &gpu.device,
        &gpu.queue,
        world.active_scene(),
        &camera,
        &target,
    );
    let rgba = target.read_rgba(&gpu.device, &gpu.queue)?;
    write_png(out, target.width(), target.height(), &rgba)?;
    println!(
        "wrote {} ({}x{}, scene={:?}, intact={}/{})",
        out.display(),
        target.width(),
        target.height(),
        world.scene,
        world.relic.intact_count(),
        world.relic.tiles.len()
    );
    Ok(())
}

/// Windowed swapchain + 4× MSAA offscreen target + [`Renderer`] + [`BlitPass`].
///
/// Field order ensures `surface` drops before `window`.
struct WindowGpu {
    surface: wgpu::Surface<'static>,
    surface_config: wgpu::SurfaceConfiguration,
    device: wgpu::Device,
    queue: wgpu::Queue,
    target: OffscreenTarget,
    renderer: Renderer,
    blit: BlitPass,
    blit_source: BlitSource,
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

        let target = OffscreenTarget::new(&device, width, height, TargetFormats::default());
        let renderer = Renderer::new(&device, target.formats());
        let mut blit = BlitPass::new(&device);
        blit.prepare(&device, surface_format);
        let blit_source = blit.bind(&device, target.resolve_view());

        Ok(Self {
            surface,
            surface_config,
            device,
            queue,
            target,
            renderer,
            blit,
            blit_source,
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
        self.target = OffscreenTarget::new(&self.device, width, height, TargetFormats::default());
        self.blit_source = self.blit.bind(&self.device, self.target.resolve_view());
    }

    fn reconfigure(&mut self) {
        self.surface.configure(&self.device, &self.surface_config);
    }

    fn draw_frame(&mut self, world: &DemoWorld) {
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

        let camera = world.rig.camera(self.target.aspect());
        let scene_cmd = self.renderer.encode(
            &self.device,
            &self.queue,
            world.active_scene(),
            &camera,
            &self.target,
        );

        let frame_view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let mut blit_encoder =
            self.device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("relic-demo-blit-encoder"),
                });
        {
            let mut pass = blit_encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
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
            let w = self.surface_config.width as f32;
            let h = self.surface_config.height as f32;
            let encode_srgb = !self.surface_config.format.is_srgb();
            self.blit.draw(
                &self.queue,
                &mut pass,
                &self.blit_source,
                [0.0, 0.0, w, h],
                [w, h],
                self.surface_config.format,
                encode_srgb,
            );
        }

        self.queue.submit([scene_cmd, blit_encoder.finish()]);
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
    cursor_pos: Option<Vec2>,
    left_down: bool,
    right_down: bool,
    left_press_pos: Option<Vec2>,
    left_dragged: bool,
    modifiers: ModifiersState,
    occluded: bool,
}

impl DemoApp {
    fn new(width: u32, height: u32, scene: SceneKind) -> Self {
        Self {
            initial_size: (width, height),
            world: DemoWorld::new(scene, false),
            gpu: None,
            init_error: None,
            last_frame: Instant::now(),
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
                match event.physical_key {
                    PhysicalKey::Code(KeyCode::Escape) => event_loop.exit(),
                    PhysicalKey::Code(KeyCode::KeyR) => self.world.trigger_rebuild_or_wave(),
                    PhysicalKey::Code(KeyCode::KeyX) => self.world.trigger_shatter_all(),
                    PhysicalKey::Code(KeyCode::Space) => self.world.toggle_turntable(),
                    PhysicalKey::Code(KeyCode::Digit1) => self.world.set_scene(SceneKind::Relic),
                    PhysicalKey::Code(KeyCode::Digit2) => {
                        self.world.set_scene(SceneKind::Materials);
                    }
                    PhysicalKey::Code(KeyCode::Digit0) => self.world.reset_camera(),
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
                    gpu.draw_frame(&self.world);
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
    let args = parse_args()?;
    if let Some(out) = &args.snap {
        return run_headless_snap(&args, out);
    }

    let event_loop = EventLoop::new()?;
    let mut app = DemoApp::new(args.width, args.height, args.scene);
    event_loop.run_app(&mut app)?;
    if let Some(err) = app.init_error {
        return Err(err);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn click_shatters_gold_tiles_and_rebuild_reassembles_relic_sculpture() {
        let mut world = DemoWorld::new(SceneKind::Relic, false);
        let total = world.relic.tiles.len();
        assert_eq!(
            total, 492,
            "expected 164 cells × 3 Z-layers = 492 beveled gold cubes"
        );
        assert_eq!(world.relic.intact_count(), total);

        // Project a front-layer tile on 'E' to screen and click it to shatter a 12-cube bite.
        let (w, h) = (1408.0, 768.0);
        let cam = world.rig.camera(w / h);
        let target_tile = world
            .relic
            .tiles
            .iter()
            .find(|t| t.home_pos.z == 0.0 && t.home_pos.x.abs() < 1.5)
            .expect("front center tile");
        let [sx, sy] = cam
            .project_to_screen(target_tile.home_pos, w, h)
            .expect("tile projects to screen");

        // Hover brightens the struck tile's material before clicking.
        world.update_hover(sx, sy, w, h);
        assert!(world.hovered_node.is_some());
        world.step(1.0 / 60.0, false);

        let shattered = world.click_at(sx, sy, w, h);
        assert_eq!(shattered, SHATTER_BITE);
        assert_eq!(world.relic.intact_count(), total - SHATTER_BITE);

        // Step physics so knocked-loose gold cubes fly outward under velocity + gravity.
        for _ in 0..20 {
            world.step(1.0 / 60.0, false);
        }

        // Trigger `[R]` rebuild and verify every cube spirals smoothly back to its home slot.
        world.trigger_rebuild_or_wave();
        for _ in 0..100 {
            world.step(1.0 / 60.0, false);
        }
        assert_eq!(world.relic.intact_count(), total);

        // Trigger `[X]` shatter-all and `[R]` full reassembly.
        world.trigger_shatter_all();
        assert_eq!(world.relic.intact_count(), 0);
        world.step(0.1, false);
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
        let target_sphere = world.gallery.sphere_pos(0, world.time);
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
}
