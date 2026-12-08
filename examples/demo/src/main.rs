//! `demo` — interactive 60–120fps 3D viewer for Relic on `winit` + `wgpu`.
//!
//! Exercises [`Scene`], [`Renderer`], [`StandardMaterial`], [`Raycaster`], and [`SpringCamera`] /
//! [`SpringValue`] live in a resizable native window (and headlessly via `--snap PATH` for CI):
//!
//! * **Scene 1 (`1`)** — monumental 3-layer-deep, 3D beveled liquid-gold **`RELIC`** voxel
//!   sculpture floating in pure `#000000` obsidian space (matching `demo/relic-poster.png`).
//!   * **Hover** any gold tile to brighten its molten specular glint.
//!   * **Click** any gold tile (`scene.pick(&ray)`) to **shatter** a 3D cluster of 24 gleaming
//!     gold ingots outward across all 3 depth layers with 3D tumble spin, gravity, and an elastic
//!     shockwave across neighboring tiles (knocked-loose cubes automatically spiral back after
//!     `4.6s`).
//!   * Press **`X`** to **shatter the entire `RELIC` sculpture** at once, or **`R`** to
//!     magnetically **spiral-rebuild** all scattered gold cubes from left to right with an elastic
//!     [`SpringValue`] snap!
//! * **Scene 2 (`2`)** — **Signature PBR Materials Showcase**: 6 high-subdivision spheres on
//!   beveled pedestals (**Liquid Gold**, **Brushed Titanium**, **Burnished Copper**, **Matte
//!   Obsidian**, **Satin Ceramic**, **Emissive Amber Core**). Click any sphere to smoothly fly
//!   [`SpringCamera`] into a close-up inspection view.
//! * **Scene 3 (`3`, `--tier1`)** — **Tier 1 Lab**: textured + normal/roughness-mapped torus,
//!   cylinder, cone, and capsule sculptures casting PCF shadows under a shadow-casting key light,
//!   a magenta spotlight, two orbiting point lights, and a hemisphere fill; sorted glass shells;
//!   an animated custom-WGSL plasma core; a line grid with `W` wireframe toggle; additive glow
//!   sprite beacons; and an orbiting additive particle field. Click any object to print its exact
//!   triangle raycast (`face_index`, `uv`, `normal`); `R` surges the plasma core.
//! * **Controls** — left-drag to orbit, right/Shift-drag to pan, scroll to zoom, click 3D objects
//!   to shatter/focus/inspect, `R` to rebuild/wave/pulse, `X` to shatter all, `W` for wireframe
//!   (Scene 3), `Space` for turntable, `1`/`2`/`3` to switch scenes, `0` to reset the camera,
//!   `Esc` to quit.

use std::collections::HashMap;
use std::error::Error;
use std::f32::consts::TAU;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use relic::core::math::{clamp01, ease_out_cubic, hash};
use relic::core::{
    CapsuleGeometry, ConeGeometry, CylinderGeometry, HemisphereLight, LineSegments, PointLight,
    Points, PointsMaterial, ShaderMaterial, SpotLight, Sprite, Texture2D, TorusGeometry,
};
use relic::prelude::*;
use winit::application::ApplicationHandler;
use winit::dpi::{LogicalSize, PhysicalPosition, PhysicalSize};
use winit::event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::keyboard::{KeyCode, ModifiersState, PhysicalKey};
use winit::window::{Window, WindowAttributes, WindowId};

const WINDOW_TITLE: &str = "Relic — Interactive 3D Demo";
const CONTROL_LEGEND: &str = "Relic Demo — Click gold tile: shatter · [R] rebuild/pulse · [X] shatter all · [W] wireframe (Lab) · Drag: orbit · Right/Shift-drag: pan · Scroll: zoom · [Space] turntable · [1] RELIC · [2] Materials · [3] Tier 1 Lab · [0] reset · [Esc] quit";

const RELIC_BG_HEX: u32 = 0x000000;
const MATERIALS_BG_HEX: u32 = 0x050608;
const LAB_BG_HEX: u32 = 0x04050a;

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
    /// Scene 3: Tier 1 Lab (textures, multi-light shadows, glass, WGSL, lines, sprites, points).
    Lab,
}

impl SceneKind {
    fn home_camera(self) -> (Vec3, f32, f32, f32, f32) {
        match self {
            // Centered straight-on poster framing matching `demo/relic-poster.png`:
            // slightly above vertical center (`y = -0.26` target) with perspective revealing
            // gleaming 3-cube-deep gold inner walls across `R`, `E`, `L`, `I`, `C`.
            Self::Relic => (Vec3::new(0.0, -0.26, -0.35), 0.0, 0.015, 14.3, 0.53),
            Self::Materials => (Vec3::new(0.0, 1.32, 0.0), 0.08, 0.22, 12.8, 0.60),
            Self::Lab => (Vec3::new(0.0, 1.0, 0.1), 0.38, 0.27, 11.4, 0.58),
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
    wireframe: bool,
    no_shadows: bool,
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
        wireframe: false,
        no_shadows: false,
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
                    "3" | "tier1" | "lab" => SceneKind::Lab,
                    other => {
                        return Err(format!(
                            "unknown --scene {other} (expected relic|materials|tier1)"
                        )
                        .into());
                    }
                };
            }
            "--tier1" => args.scene = SceneKind::Lab,
            "--wireframe" => args.wireframe = true,
            "--no-shadows" => args.no_shadows = true,
            "--pulse" => args.pulse = true,
            "--shatter" => args.shatter = true,
            "--focus" => args.focus = Some(next_val()?.parse::<usize>()?),
            "-h" | "--help" => {
                println!(
                    "demo [--snap PATH] [--size WxH] [--scene relic|materials|tier1] [--tier1] [--wireframe] [--no-shadows] [--shatter] [--pulse] [--focus 0..5]\n{CONTROL_LEGEND}"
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
            .with_environment_intensity(1.62)
            .with_box_bevel(0.0);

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
                            Mesh::new(cube_geo.clone(), mat)
                                .with_position(home_pos)
                                .with_rotation(home_rot)
                                .with_uniform_scale(tile_size),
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
        scene.add(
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
            let sphere_home = scene.world_position(sphere_node);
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

/// Animated holographic plasma surface for the Scene 3 centerpiece: fragment-only WGSL compiled on
/// top of Relic's shader prelude (`scene.time`, `model.custom[..]`, `VertOut`).
///
/// `custom[0] = (speed, fresnel_power, pattern_scale, energy)`; `custom[1..=3]` hold the deep,
/// hot, and rim **linear** colors.
const PLASMA_FRAGMENT_WGSL: &str = r"
@fragment
fn fs_main(in: VertOut) -> @location(0) vec4<f32> {
    let params = model.custom[0];
    let t = scene.time.x * params.x;
    let n = normalize(in.world_normal);
    let v = normalize(scene.camera_pos.xyz - in.world_pos);
    let fresnel = pow(1.0 - clamp(dot(n, v), 0.0, 1.0), params.y);
    let p = in.world_pos * params.z;
    let w = sin(p.x * 3.1 + t)
        + sin(p.y * 4.3 - t * 1.3)
        + sin((p.x + p.z) * 2.7 + t * 0.7)
        + sin(length(p.xz) * 5.0 - t * 2.0);
    let k = 0.5 + 0.5 * sin(w * 1.6);
    let scan = smoothstep(0.86, 1.0, 0.5 + 0.5 * sin(in.world_pos.y * 22.0 - t * 3.0));
    let energy = params.w;
    var color = mix(model.custom[1].rgb, model.custom[2].rgb, k) * (0.35 + 0.9 * k * energy);
    color += model.custom[2].rgb * scan * 0.5 * energy;
    color += model.custom[3].rgb * fresnel * (1.4 + energy);
    let dist = distance(scene.camera_pos.xyz, in.world_pos);
    let fog_t = select(
        0.0,
        clamp((dist - scene.fog_params.x) / max(scene.fog_params.y, 1e-4), 0.0, 1.0),
        scene.fog_params.y > 0.0,
    );
    return vec4<f32>(mix(color, scene.fog_color.rgb, fog_t), 1.0);
}
";

/// A named Scene 3 mesh reported by the click raycast inspector.
struct LabObject {
    name: &'static str,
    node: NodeId,
    /// sRGB edge color shown when `[W]` wireframe mode is on (`None` = never wireframed).
    wire_hex: Option<u32>,
}

/// Scene 3: Tier 1 Lab — textured/normal/roughness-mapped primitives, multi-light PCF shadows,
/// sorted glass, a custom WGSL plasma sculpture, line grid + wireframes, sprites, and particles.
struct Tier1Lab {
    scene: Scene,
    objects: Vec<LabObject>,
    halo: NodeId,
    plasma: NodeId,
    plasma_home: Vec3,
    orbit_beacons: [NodeId; 2],
    particles: NodeId,
    wireframe: bool,
    /// Original material colors of wireframe-capable meshes, restored when `[W]` turns off.
    base_colors: HashMap<usize, [f32; 3]>,
    energy: SpringValue,
}

impl Tier1Lab {
    const DAIS_TOP: f32 = 0.24;
    const ORBIT_RADIUS: f32 = 3.5;

    fn new() -> Self {
        let mut scene = Scene::new()
            .with_background(LAB_BG_HEX)
            .with_ambient_light(AmbientLight::new(0xb8c4ff, 0.10))
            .with_hemisphere_light(HemisphereLight::new(0x5d72a3, 0x1d140e, 0.30))
            .with_directional_light(
                DirectionalLight::new(Vec3::new(-0.62, 0.78, 0.55), 1.9)
                    .with_color_hex(0xfff0dc)
                    .with_cast_shadow(true)
                    .with_shadow_extent(6.0),
            )
            .with_fog(Fog::new(LAB_BG_HEX, 9.5, 25.0))
            .with_environment_intensity(0.65)
            .with_box_bevel(0.0);

        // Procedural textures (sRGB albedo grids/checkers, linear normal + roughness maps, glows).
        let floor_albedo = scene.add_texture(Texture2D::uv_grid(512, 8, 3, 0x1c2333, 0x0a0c12));
        let floor_rough = scene.add_texture(Texture2D::roughness_checker(256, 8, 0.30, 0.80));
        let dais_albedo = scene.add_texture(Texture2D::checkerboard(512, 12, 0x3a3d47, 0x24262d));
        let wave_normal = scene.add_texture(Texture2D::normal_wave(256, 6.0, 0.65));
        let fine_normal = scene.add_texture(Texture2D::normal_wave(256, 14.0, 0.35));
        let brushed_rough = scene.add_texture(Texture2D::roughness_checker(256, 16, 0.14, 0.46));
        let copper_grid = scene.add_texture(Texture2D::uv_grid(512, 12, 4, 0xffd9a0, 0xc77a48));
        let ceramic_check = scene.add_texture(Texture2D::checkerboard(256, 8, 0xf3efe6, 0x2b2f38));
        let teal_grid = scene.add_texture(Texture2D::uv_grid(256, 6, 3, 0x46e0d0, 0x0b1416));
        let glow_cyan = scene.add_texture(Texture2D::radial_glow(128, 0x6fe6ff, 2.2));
        let glow_magenta = scene.add_texture(Texture2D::radial_glow(128, 0xff5fc8, 2.2));
        let glow_amber = scene.add_texture(Texture2D::radial_glow(128, 0xffb347, 2.2));

        let mut objects = Vec::new();

        // Infinite-feeling textured studio floor (fog dissolves its edges) + line grid overlay.
        scene.add(
            Mesh::new(
                PlaneGeometry::new(30.0, 30.0),
                StandardMaterial::dielectric_hex(0xffffff, 1.0)
                    .with_albedo_map(floor_albedo)
                    .with_roughness_map(floor_rough)
                    .with_uv_scale(7.5, 7.5),
            )
            .with_name("Studio Floor")
            .with_cast_shadow(false)
            .with_pickable(false),
        );
        scene.add_lines(LineSegments::grid(28.0, 56, 0x2a3a5c, 0.42).with_xyz(0.0, 0.004, 0.0));

        // Round textured obsidian dais with a glowing amber rim.
        let dais = scene.add(
            Mesh::new(
                CylinderGeometry::uniform(4.3, Self::DAIS_TOP, 96),
                StandardMaterial::dielectric_hex(0xffffff, 1.0)
                    .with_albedo_map(dais_albedo)
                    .with_roughness_map(brushed_rough)
                    .with_uv_scale(3.0, 3.0),
            )
            .with_name("Stage")
            .with_xyz(0.0, Self::DAIS_TOP * 0.5, 0.0)
            .with_cast_shadow(false),
        );
        objects.push(LabObject {
            name: "Stage",
            node: dais,
            wire_hex: None,
        });
        scene.add(
            Mesh::new(
                TorusGeometry::new(4.3, 0.035, 12, 192),
                StandardMaterial::emissive_hex(0xffb347, 1.1),
            )
            .with_xyz(0.0, Self::DAIS_TOP, 0.0)
            .with_rotation(Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2))
            .with_cast_shadow(false)
            .with_pickable(false),
        );

        // Copper Halo: upright torus (hole along Z) with UV-grid albedo + fine normal ripples.
        let halo = scene.add(
            Mesh::new(
                TorusGeometry::new(0.78, 0.24, 48, 128),
                StandardMaterial::metal_hex(0xffffff, 1.0)
                    .with_albedo_map(copper_grid)
                    .with_normal_map(fine_normal)
                    .with_normal_scale(0.8)
                    .with_roughness_map(brushed_rough)
                    .with_uv_scale(3.0, 1.0),
            )
            .with_name("Copper Halo")
            .with_xyz(-2.55, Self::DAIS_TOP + 1.02, -0.2)
            .with_rotation(Quat::from_rotation_y(0.55)),
        );
        objects.push(LabObject {
            name: "Copper Halo",
            node: halo,
            wire_hex: Some(0xffa66b),
        });

        // Fluted Column: chrome cylinder; sampling the normal-wave map along a single zero-slope
        // row (`v` scale 0 + quarter-period offset) turns it into pure vertical machined flutes.
        let column = scene.add(
            Mesh::new(
                CylinderGeometry::uniform(0.42, 2.1, 64),
                StandardMaterial::metal_hex(0xd8dee8, 1.0)
                    .with_normal_map(wave_normal)
                    .with_roughness_map(brushed_rough)
                    .with_uv_scale(4.0, 0.0)
                    .with_uv_offset(0.0, 0.25 / 6.0),
            )
            .with_name("Fluted Column")
            .with_xyz(2.6, Self::DAIS_TOP + 1.05, -0.5),
        );
        objects.push(LabObject {
            name: "Fluted Column",
            node: column,
            wire_hex: Some(0x8fe9ff),
        });

        // Ceramic Spire: checker-glazed cone with roughness-mapped glaze.
        let spire = scene.add(
            Mesh::new(
                ConeGeometry::new(0.55, 1.5, 64),
                StandardMaterial::dielectric_hex(0xffffff, 1.0)
                    .with_albedo_map(ceramic_check)
                    .with_normal_map(wave_normal)
                    .with_normal_scale(0.35)
                    .with_roughness_map(floor_rough)
                    .with_uv_scale(2.0, 1.0),
            )
            .with_name("Ceramic Spire")
            .with_xyz(-1.15, Self::DAIS_TOP + 0.75, 1.55),
        );
        objects.push(LabObject {
            name: "Ceramic Spire",
            node: spire,
            wire_hex: Some(0xffe2f4),
        });

        // Teal Lacquer capsule inside a sorted translucent glass shell.
        let capsule_pos = Vec3::new(1.4, Self::DAIS_TOP + 0.81, 1.45);
        let capsule = scene.add(
            Mesh::new(
                CapsuleGeometry::new(0.34, 0.9, 16, 48),
                StandardMaterial::dielectric_hex(0xffffff, 1.0)
                    .with_albedo_map(teal_grid)
                    .with_normal_map(fine_normal)
                    .with_normal_scale(0.5)
                    .with_roughness_map(brushed_rough)
                    .with_uv_scale(2.0, 2.0),
            )
            .with_name("Teal Lacquer Capsule")
            .with_position(capsule_pos),
        );
        objects.push(LabObject {
            name: "Teal Lacquer Capsule",
            node: capsule,
            wire_hex: Some(0x5cf2dc),
        });
        scene.add(
            Mesh::new(
                CapsuleGeometry::new(0.5, 0.9, 16, 48),
                StandardMaterial::glass(0xbff8ee, 0.16),
            )
            .with_name("Capsule Glass Shell")
            .with_position(capsule_pos + Vec3::Y * 0.02)
            .with_cast_shadow(false)
            .with_pickable(false),
        );

        // Plasma Core: animated custom-WGSL orb on an obsidian plinth under a glass dome.
        scene.add(
            Mesh::new(
                CylinderGeometry::new(0.55, 0.72, 0.5, 64),
                StandardMaterial::obsidian(),
            )
            .with_xyz(0.0, Self::DAIS_TOP + 0.25, -1.0)
            .with_pickable(false),
        );
        let plasma_home = Vec3::new(0.0, Self::DAIS_TOP + 1.42, -1.0);
        let plasma = scene.add(
            Mesh::from_shader(
                SphereGeometry::new(0.8, 96),
                ShaderMaterial::from_fragment(PLASMA_FRAGMENT_WGSL)
                    .with_uniform(0, [1.1, 2.6, 1.35, 1.0])
                    .with_uniform_color_hex(1, 0x2a0b6e, 1.0)
                    .with_uniform_color_hex(2, 0x29e6ff, 1.0)
                    .with_uniform_color_hex(3, 0xff6ad5, 1.0),
            )
            .with_name("Plasma Core")
            .with_position(plasma_home),
        );
        objects.push(LabObject {
            name: "Plasma Core",
            node: plasma,
            wire_hex: None,
        });
        scene.add(
            Mesh::new(
                SphereGeometry::new(1.1, 96),
                StandardMaterial::glass(0x9fdcff, 0.14),
            )
            .with_name("Plasma Glass Dome")
            .with_position(plasma_home)
            .with_cast_shadow(false)
            .with_pickable(false),
        );

        // Colored shadow-casting spotlight + two orbiting point lights.
        scene.add_spot_light(
            SpotLight::look_at(
                Vec3::new(3.8, 5.6, 3.4),
                Vec3::new(0.3, 0.3, 0.2),
                0xff5fc8,
                70.0,
                16.0,
                0.42,
            )
            .with_cast_shadow(true),
        );
        scene.add_point_light(PointLight::new(Vec3::ZERO, 0x4fd8ff, 4.0, 7.5));
        scene.add_point_light(PointLight::new(Vec3::ZERO, 0xffa040, 4.0, 7.5));

        // Additive radial-glow sprite beacons: two ride the orbiting lights, eight ring the dais.
        let orbit_beacons = [
            scene.add_sprite(
                Sprite::from_hex(1.0, 1.0, 0xffffff, 1.0)
                    .with_texture(glow_cyan)
                    .additive()
                    .with_pickable(false),
            ),
            scene.add_sprite(
                Sprite::from_hex(1.0, 1.0, 0xffffff, 1.0)
                    .with_texture(glow_amber)
                    .additive()
                    .with_pickable(false),
            ),
        ];
        for k in 0..8 {
            let a = TAU * (k as f32 + 0.5) / 8.0;
            let glow = if k % 2 == 0 { glow_magenta } else { glow_cyan };
            scene.add_sprite(
                Sprite::from_hex(0.6, 0.6, 0xffffff, 0.9)
                    .with_texture(glow)
                    .additive()
                    .with_xyz(a.cos() * 4.3, Self::DAIS_TOP + 0.12, a.sin() * 4.3)
                    .with_pickable(false),
            );
        }

        // Orbiting additive particle field: a softly flared galaxy disc around the stage.
        let palette = [
            srgb_to_linear(hex_rgb(0x58e4ff)),
            srgb_to_linear(hex_rgb(0xff5fc8)),
            srgb_to_linear(hex_rgb(0xffc36a)),
        ];
        let count = 1400;
        let mut positions = Vec::with_capacity(count);
        let mut colors = Vec::with_capacity(count);
        let mut sizes = Vec::with_capacity(count);
        for i in 0..count {
            let seed = i as i32;
            let arm = (i % 3) as f32;
            let r = 4.9 + 5.5 * hash(seed, 3).powf(0.8);
            let a = arm * TAU / 3.0 + r * 0.55 + (hash(seed, 5) - 0.5) * 0.9;
            let y = 0.35 + hash(seed, 7).powi(2) * 4.2;
            positions.push(Vec3::new(a.cos() * r, y, a.sin() * r));
            let c = palette[i % 3];
            let alpha = 0.55 + 0.45 * hash(seed, 11);
            colors.push([c[0], c[1], c[2], alpha]);
            sizes.push(0.45 + 1.1 * hash(seed, 13));
        }
        let particles = scene.add_points(
            Points::new(
                positions,
                PointsMaterial::from_hex(0xffffff, 0.04).additive(),
            )
            .with_colors(colors)
            .with_sizes(sizes)
            .with_name("Particle Field"),
        );

        let base_colors = objects
            .iter()
            .filter(|o| o.wire_hex.is_some())
            .filter_map(|o| {
                scene
                    .meshes()
                    .iter()
                    .find(|m| m.node == o.node)
                    .map(|m| (o.node.index(), m.material.color))
            })
            .collect();
        let mut lab = Self {
            scene,
            objects,
            halo,
            plasma,
            plasma_home,
            orbit_beacons,
            particles,
            wireframe: false,
            base_colors,
            energy: SpringValue::underdamped(0.0, 60.0, 0.30),
        };
        lab.step(0.0, 0.0);
        lab
    }

    fn object_for_node(&self, node: NodeId) -> Option<&LabObject> {
        self.objects.iter().find(|o| o.node == node)
    }

    /// Toggles `StandardMaterial::wireframe` on the four textured primitive sculptures.
    fn set_wireframe(&mut self, on: bool) {
        self.wireframe = on;
        for obj in &self.objects {
            let Some(wire_hex) = obj.wire_hex else {
                continue;
            };
            let base = self.base_colors.get(&obj.node.index()).copied();
            if let Some(mat) = self.scene.material_mut(obj.node) {
                mat.wireframe = on;
                if on {
                    mat.color = srgb_to_linear(hex_rgb(wire_hex));
                } else if let Some(color) = base {
                    mat.color = color;
                }
            }
        }
    }

    /// Enables or disables shadow casting on the Scene 3 key light and spotlight.
    fn set_shadows(&mut self, on: bool) {
        self.scene.directional_light.cast_shadow = on;
        for spot in self.scene.spot_lights_mut() {
            spot.cast_shadow = on;
        }
    }

    /// Surges the plasma core's `energy` uniform with an elastic spring.
    fn pulse(&mut self) {
        self.energy.impulse(6.0);
    }

    /// Exact triangle raycast against the lab meshes, returning the hit object's label.
    fn pick(&self, ray: &Ray) -> Option<(&'static str, RayHit<NodeId>)> {
        let hit = self.scene.pick(ray)?;
        let name = self.object_for_node(hit.tag).map_or("mesh", |o| o.name);
        Some((name, hit))
    }

    fn step(&mut self, dt: f32, time: f32) {
        self.scene.time = time;
        self.energy.step(dt);
        let energy = (1.0 + self.energy.value).max(0.2);

        for (i, beacon) in self.orbit_beacons.iter().enumerate() {
            let phase = i as f32 * std::f32::consts::PI;
            let a = time * 0.55 + phase;
            let pos = Vec3::new(
                a.cos() * Self::ORBIT_RADIUS,
                2.3 + (time * 1.3 + phase).sin() * 0.35,
                a.sin() * Self::ORBIT_RADIUS - 0.3,
            );
            if let Some(light) = self.scene.point_lights_mut().get_mut(i) {
                light.position = pos;
            }
            if let Some(tf) = self.scene.transform_mut(*beacon) {
                tf.position = pos;
            }
        }
        if let Some(tf) = self.scene.transform_mut(self.particles) {
            tf.rotation = Quat::from_rotation_y(time * 0.07);
        }
        if let Some(tf) = self.scene.transform_mut(self.halo) {
            tf.rotation = Quat::from_rotation_y(0.55 + (time * 0.5).sin() * 0.22);
        }
        if let Some(tf) = self.scene.transform_mut(self.plasma) {
            tf.position = self.plasma_home + Vec3::Y * ((time * 1.2).sin() * 0.05);
            tf.rotation = Quat::from_rotation_y(time * 0.4);
        }
        if let Some(shader) = self.scene.shader_mut(self.plasma) {
            shader.uniforms[0][3] = energy;
        }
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
    lab: Tier1Lab,
}

impl DemoWorld {
    fn new(scene: SceneKind, auto_orbit: bool) -> Self {
        let (focus, yaw, pitch, distance, fov_y) = scene.home_camera();
        let rig = SpringCamera::new(focus, yaw, pitch, distance)
            .with_fov_y(fov_y)
            .with_distance_limits(MIN_DISTANCE, MAX_DISTANCE);
        let mut world = Self {
            scene,
            rig,
            auto_orbit,
            time: 1.2,
            hovered_node: None,
            hovered_swatch: None,
            relic: RelicSculpture::new(),
            gallery: MaterialsGallery::new(),
            lab: Tier1Lab::new(),
        };
        world.relic.step(0.0, None, world.time);
        world.gallery.step(0.0, None, world.time);
        world.lab.step(0.0, world.time);
        world
    }

    fn active_scene(&self) -> &Scene {
        match self.scene {
            SceneKind::Relic => &self.relic.scene,
            SceneKind::Materials => &self.gallery.scene,
            SceneKind::Lab => &self.lab.scene,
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
        self.rig.fly_to(focus, home_yaw, pitch, distance);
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
            self.rig.snap_to(focus, target_yaw, 0.18, 3.8);
        } else {
            self.rig.fly_to(focus, target_yaw, 0.18, 3.8);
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
            SceneKind::Lab => self.lab.pulse(),
        }
    }

    /// Toggles Scene 3's wireframe mode (`[W]`); a no-op in other scenes.
    fn toggle_wireframe(&mut self) {
        if self.scene == SceneKind::Lab {
            let on = !self.lab.wireframe;
            self.lab.set_wireframe(on);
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
            return;
        }
        let cam = self.rig.camera(width / height);
        match self.scene {
            SceneKind::Relic => {
                let ray = cam.screen_ray(x, y, width, height);
                self.hovered_node = self
                    .relic
                    .pick_intact(&ray)
                    .map(|(idx, _)| self.relic.tiles[idx].node);
                self.hovered_swatch = None;
            }
            SceneKind::Materials => {
                let hit = self.gallery.scene.pick_screen(&cam, x, y, width, height);
                self.hovered_node = hit.map(|h| h.tag);
                self.hovered_swatch = hit.and_then(|h| self.gallery.swatch_for_node(h.tag));
            }
            SceneKind::Lab => {
                let ray = cam.screen_ray(x, y, width, height);
                self.hovered_node = self.lab.pick(&ray).map(|(_, h)| h.tag);
                self.hovered_swatch = None;
            }
        }
    }

    /// Casts a picking ray through `(x, y)` and triggers either a 24-ingot gold shatter blast
    /// (Scene 1) or camera fly-to material inspection (Scene 2). Returns affected object count.
    fn click_at(&mut self, x: f32, y: f32, width: f32, height: f32) -> usize {
        if width <= 0.0 || height <= 0.0 {
            return 0;
        }
        let cam = self.rig.camera(width / height);

        match self.scene {
            SceneKind::Relic => {
                let ray = cam.screen_ray(x, y, width, height);
                if let Some((tile_idx, hit_pt)) = self.relic.pick_intact(&ray) {
                    let taken = self.relic.shatter_around(tile_idx, hit_pt, SHATTER_BITE);
                    self.hovered_node = None;
                    return taken;
                }
                0
            }
            SceneKind::Materials => {
                let hit = self.gallery.scene.pick_screen(&cam, x, y, width, height);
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
            SceneKind::Lab => {
                let ray = cam.screen_ray(x, y, width, height);
                let Some((name, hit)) = self.lab.pick(&ray) else {
                    return 0;
                };
                let face = hit
                    .face_index
                    .map_or_else(|| String::from("-"), |f| f.to_string());
                println!(
                    "hit '{name}' face={face} uv=({:.3}, {:.3}) normal=({:.2}, {:.2}, {:.2}) dist={:.2}",
                    hit.uv.x, hit.uv.y, hit.normal.x, hit.normal.y, hit.normal.z, hit.distance
                );
                if hit.tag == self.lab.plasma {
                    self.lab.pulse();
                }
                1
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
        self.lab.step(dt, self.time);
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
    if args.wireframe {
        world.lab.set_wireframe(true);
    }
    if args.no_shadows {
        world.lab.set_shadows(false);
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

        let (px_w, px_h) = (self.surface_config.width, self.surface_config.height);
        let camera = world.rig.camera(px_w as f32 / px_h.max(1) as f32);
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("relic-demo-frame-encoder"),
            });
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
                    PhysicalKey::Code(KeyCode::Digit3) => self.world.set_scene(SceneKind::Lab),
                    PhysicalKey::Code(KeyCode::KeyW) => self.world.toggle_wireframe(),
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

    #[test]
    fn tier1_lab_composes_every_tier1_feature_and_picks_exact_triangles() {
        let mut world = DemoWorld::new(SceneKind::Lab, false);
        let lab = &world.lab;
        let scene = &lab.scene;

        // Every Tier 1 capability is present in the composition.
        assert!(scene.directional_light.cast_shadow);
        assert!(scene.hemisphere_light.is_some());
        assert_eq!(scene.point_lights().len(), 2);
        assert_eq!(scene.spot_lights().len(), 1);
        assert!(scene.spot_lights()[0].cast_shadow);
        assert!(scene.textures().len() >= 10);
        assert_eq!(scene.sprites().len(), 10);
        assert!(!scene.lines().is_empty());
        assert_eq!(scene.points().len(), 1);
        assert!(scene.meshes().iter().any(|m| m.shader.is_some()));
        assert!(scene.meshes().iter().any(|m| m.material.is_transparent()));

        // Point lights orbit with time.
        let before = scene.point_lights()[0].position;
        for _ in 0..30 {
            world.step(1.0 / 60.0, false);
        }
        assert!(world.lab.scene.point_lights()[0].position.distance(before) > 0.3);

        // `[W]` toggles wireframe on exactly the four textured primitive sculptures.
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
        let column = world
            .lab
            .objects
            .iter()
            .find(|o| o.name == "Fluted Column")
            .map(|o| o.node)
            .expect("column");
        assert_eq!(
            world.lab.scene.material_mut(column).map(|m| m.color),
            Some(srgb_to_linear(hex_rgb(0xd8dee8)))
        );
        assert!(
            world
                .lab
                .scene
                .meshes()
                .iter()
                .all(|m| !m.material.wireframe)
        );

        // Exact triangle picking: the torus ring is hit with a face index, its hole is not.
        let (w, h) = (1408.0, 768.0);
        let cam = world.rig.camera(w / h);
        let halo = world.lab.halo;
        let center = world.lab.scene.world_position(halo);
        let ring_top = center + Vec3::Y * 0.78;
        let [rx, ry] = cam
            .project_to_screen(ring_top, w, h)
            .expect("ring projects");
        let ray = cam.screen_ray(rx, ry, w, h);
        let (name, hit) = world.lab.pick(&ray).expect("ring hit");
        assert_eq!(hit.tag, halo);
        assert_eq!(name, "Copper Halo");
        assert!(hit.face_index.is_some());
        assert!((hit.normal.length() - 1.0).abs() < 1e-3);
        assert!((0.0..=1.0).contains(&hit.uv.x) && (0.0..=1.0).contains(&hit.uv.y));

        let [cx, cy] = cam.project_to_screen(center, w, h).expect("hole projects");
        let through_hole = world.lab.pick(&cam.screen_ray(cx, cy, w, h));
        assert!(through_hole.is_none_or(|(_, hit)| hit.tag != halo));

        assert_eq!(world.click_at(rx, ry, w, h), 1);
    }
}
