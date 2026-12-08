//! `rune-embed` — Zero-copy Relic 3D `Scene` + Cook-Torrance GGX PBR `EmbeddedViewport`
//! inside a full-bleed 2D Rune desktop UI with a floating obsidian-glass HUD (`Compositor<S>`).
//!
//! * **Scene 1 (`[1] Sculpture`)** — Poster-accurate 3-layer-deep (`492`-ingot) 3D rounded/beveled
//!   liquid-gold **`RELIC`** sculpture floating in pure `#000000` space (ported 1:1 from
//!   `examples/demo`), with hover sheen, 24-cube click-to-shatter blasts, elastic neighbor
//!   shockwaves, `4.6s` auto-regrow, `[X]` Shatter All, and `[R]` left-to-right spiral rebuild.
//! * **Scene 2 (`[2] Materials`)** — Interactive 6-sphere Cook-Torrance GGX PBR Materials Studio
//!   with live 60–120fps Rune sliders (**Metallic**, **Roughness**, **Rim**, **Emissive**), 8
//!   albedo tint swatches, **`Reset Preset`**, and click-to-focus `SpringCamera` inspection.
//! * **Scene 3 (`[3] Tier 1 Lab`)** — Obsidian studio exercising every Tier 1 Relic feature:
//!   textured / normal / roughness-mapped `Torus`, `Cylinder`, `Cone`, and `Capsule` sculptures
//!   on a textured stage with PCF shadows from a shadow-casting `DirectionalLight` and a colored
//!   `SpotLight`, orbiting `PointLight`s, a `HemisphereLight`, `StandardMaterial::glass` shells,
//!   an animated `ShaderMaterial::from_fragment` plasma hologram, a `LineSegments` grid and
//!   wireframe mode, additive `Texture2D::radial_glow` `Sprite` beacons, and an orbiting additive
//!   `Points` field. A floating glass **Raycast Inspector** reports the exact triangle hit
//!   (mesh, `face_index`, `uv`, world `normal`) under the pointer.
//!
//! `--snap PATH [--scene 1|2|3] [--tier1] [--size WxH]` renders the 3D viewport headlessly to a
//! PNG before any window opens.

#![forbid(unsafe_code)]

use std::error::Error;
use std::f32::consts::TAU;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use relic::core::math::{clamp01, ease_out_cubic, hash};
use relic::core::{
    CapsuleGeometry, ConeGeometry, CylinderGeometry, HemisphereLight, LineSegments, PointLight,
    Points, PointsMaterial, ShaderMaterial, SpotLight, Sprite, Texture2D, TorusGeometry,
};
use relic::prelude::*;
use rune::compose::{Compositor, DeviceKey, Frame};
use rune::theme::srgb_decode;
use rune::tok::TextStyle;
use rune::{
    App, AppSpec, Color, Cursor, Cx, Drag, El, Key, KeyEvent, Phase, Shadow, Tx, WheelHandler, col,
    el, row, text,
};

const RELIC_SLOT: u32 = 1;
const VIEWPORT_KEY: &str = "relic-3d-viewport";

const RELIC_BG_HEX: u32 = 0x000000;
const MATERIALS_BG_HEX: u32 = 0x050608;
const TIER1_BG_HEX: u32 = 0x04050a;

/// Tier 1 Lab torus ring radius (center of the tube) and tube radius; the hole radius is
/// `LAB_TORUS_RADIUS - LAB_TORUS_TUBE`.
const LAB_TORUS_RADIUS: f32 = 1.0;
const LAB_TORUS_TUBE: f32 = 0.34;
/// Number of additive particles orbiting the Tier 1 Lab stage.
const LAB_PARTICLES: usize = 720;

/// Fragment-only plasma / hologram WGSL for the Tier 1 Lab (`SHADER_PRELUDE_WGSL` supplies
/// `scene`, `model`, and `VertOut`). Custom uniforms:
/// * `model.custom[0]` = `(time, speed, spatial scale, intensity)`
/// * `model.custom[1]` / `model.custom[2]` = linear plasma colors A / B.
const PLASMA_WGSL: &str = r#"
@fragment
fn fs_main(in: VertOut) -> @location(0) vec4<f32> {
    let p = model.custom[0];
    let col_a = model.custom[1].rgb;
    let col_b = model.custom[2].rgb;
    let t = p.x * p.y;
    let q = in.world_pos * p.z;
    var v = sin(q.x * 1.7 + t) + sin(q.y * 2.3 - t * 1.3) + sin((q.x + q.z) * 1.1 + t * 0.7);
    v = v + sin(length(q.xz) * 3.0 - t * 2.0);
    let k = 0.5 + 0.5 * sin(v * 1.5707964);
    let n = normalize(in.world_normal);
    let view_dir = normalize(scene.camera_pos.xyz - in.world_pos);
    let fres = pow(1.0 - max(dot(n, view_dir), 0.0), 2.5);
    let scan = 0.72 + 0.28 * sin(in.world_pos.y * 38.0 - t * 6.0);
    let base = mix(col_a, col_b, k) * scan;
    let rgb = base * p.w + col_b * fres * 1.6;
    return vec4<f32>(rgb, 1.0);
}
"#;

/// World pitch between adjacent voxel centers in the `RELIC` sculpture.
const RELIC_CELL: f32 = 0.38;
/// Individual beveled gold ingot scale (`< 1.0` leaves razor-sharp `#000000` crevices between tiles).
const TILE_FILL: f32 = 0.925;
/// Extruded Z-depth layers (`z = 0, -1, -2` -> 3 ingots deep, 492 beveled gold cubes total).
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

const SLIDER_TRACK_W: f32 = 248.0;

/// 8 curated albedo tint swatches for live PBR material authoring in Scene 2.
const ALBEDO_TINTS: [(&str, u32); 8] = [
    ("Gold", 0xf4c75c),
    ("Chrome", 0xd8e0ea),
    ("Copper", 0xd6754b),
    ("Obsidian", 0x242a34),
    ("Ceramic", 0xefeae0),
    ("Amber", 0xff9a28),
    ("Emerald", 0x2ec486),
    ("Cobalt", 0x3b82f6),
];

/// Poster-accurate 10-row chunky sans-serif `R E L I C` voxel letterforms (`164` cells × `3` layers = `492` ingots).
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
/// molten-gold reflection wave inside each face (`examples/demo` 1:1).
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

                let nx = (si / INNER).clamp(-1.0, 1.0);
                let ny = (sj / INNER).clamp(-1.0, 1.0);
                let pool = ((1.0 - nx * nx) * (1.0 - ny * ny)).max(0.0);

                let a = nx * 1.45 + ny * 0.95 + phase;
                let b = ny * 1.60 - nx * 0.85 - phase * 0.7;
                let dish = -0.016 * pool + (0.014 * a.sin() + 0.010 * b.cos()) * pool;
                pos += out * dish;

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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SceneKind {
    Relic,
    Materials,
    Tier1,
}

impl SceneKind {
    fn home_camera(self) -> (Vec3, f32, f32, f32, f32) {
        match self {
            // Centered straight-on poster framing matching `demo/relic-poster.png` & `examples/demo`:
            Self::Relic => (Vec3::new(0.0, -0.26, -0.35), 0.0, 0.015, 14.3, 0.53),
            // Framed so all 6 PBR spheres sit cleanly to the left of the floating glass Studio card:
            Self::Materials => (Vec3::new(1.85, 1.32, 0.0), 0.06, 0.22, 15.2, 0.60),
            // Sculpture row sits left of the floating glass Raycast Inspector card:
            Self::Tier1 => (Vec3::new(1.6, 1.25, 0.0), 0.06, 0.17, 15.8, 0.58),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PbrParam {
    Metallic,
    Roughness,
    Rim,
    Emissive,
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

            for (r, line) in rows.iter().enumerate() {
                for (c, byte) in line.bytes().enumerate() {
                    if byte != b'#' {
                        continue;
                    }
                    for z_layer in 0..DEPTH_LAYERS {
                        let seed = (li * 512 + r * 32 + c * 4 + z_layer) as i32;
                        let h1 = hash(seed, 3);
                        let h2 = hash(seed, 7);
                        let h3 = hash(seed, 11);

                        let x = letter_x0 + (c as f32 + 0.5) * RELIC_CELL;
                        let y = ((rows_h - 1.0) * 0.5 - r as f32) * RELIC_CELL;
                        let z = -(z_layer as f32) * RELIC_CELL;
                        let home_pos = Vec3::new(x, y, z);
                        let along_x =
                            ((x + word_width * 0.5) / word_width.max(1e-3)).clamp(0.0, 1.0);

                        let quadrant = ((seed.unsigned_abs() as usize)
                            .wrapping_mul(7)
                            .wrapping_add(r * 3 + c * 5))
                            % 4;
                        let roll_z =
                            quadrant as f32 * std::f32::consts::FRAC_PI_2 + (h3 - 0.5) * 0.04;
                        let tilt_x = (h1 - 0.5) * 0.21;
                        let tilt_y = (h2 - 0.5) * 0.21;
                        let home_rot = Quat::from_rotation_x(tilt_x)
                            * Quat::from_rotation_y(tilt_y)
                            * Quat::from_rotation_z(roll_z);

                        let base_color = mix_rgb(gold_deep, gold_warm, 0.35 + 0.55 * h1);
                        let base_roughness = 0.058 + 0.026 * h2;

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

    fn any_shattered(&self) -> bool {
        self.tiles.iter().any(|t| !t.is_intact())
    }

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

        for &(dist_sq, idx) in candidates.iter().skip(take) {
            let dist = dist_sq.sqrt();
            if dist < 2.1 {
                let falloff = (1.0 - dist / 2.1).powi(2);
                self.tiles[idx].shock.impulse(6.8 * falloff);
            }
        }

        take
    }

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

            let (pos, rot, scale_mul, flash) = match &mut tile.motion {
                TileMotion::Intact => {
                    let lift = tile.shock.value;
                    let p = tile.home_pos + Vec3::new(0.0, lift * 0.05, lift * 0.24);
                    let r = Quat::from_rotation_y(lift * 0.22) * tile.home_rot;
                    let s = if is_hovered { 1.05 } else { 1.0 };
                    let glow = (lift.abs() * 0.35 + if is_hovered { 0.24 } else { 0.0 }).min(0.85);
                    (p, r, s, glow)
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
                    *rot = (Quat::from_axis_angle(*ang_axis, *ang_speed * dt) * *rot).normalize();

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
                        (from_p, from_r, 1.0, 0.15)
                    } else {
                        (*pos, *rot, 1.0, impact_flash)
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
                        (tile.home_pos, tile.home_rot, 1.0, 0.30)
                    } else if raw <= 0.0 {
                        (*from_pos, *from_rot, 1.0, 0.05)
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
                        (p, r, 0.92 + 0.08 * e, 0.25 * arc)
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
        }
    }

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
    short_name: &'static str,
    default_chip_hex: u32,
    active_chip_hex: u32,
    sphere_node: NodeId,
    trim_node: NodeId,
    default_material: StandardMaterial,
    live_material: StandardMaterial,
    sphere_home: Vec3,
    bob: SpringValue,
}

impl MaterialSwatch {
    fn is_modified(&self) -> bool {
        let a = self.live_material;
        let b = self.default_material;
        (a.metallic - b.metallic).abs() > 1e-3
            || (a.roughness - b.roughness).abs() > 1e-3
            || (a.rim - b.rim).abs() > 1e-3
            || (a.emissive - b.emissive).abs() > 1e-3
            || (a.color[0] - b.color[0]).abs() > 1e-3
            || (a.color[1] - b.color[1]).abs() > 1e-3
            || (a.color[2] - b.color[2]).abs() > 1e-3
    }
}

struct MaterialsGallery {
    scene: Scene,
    swatches: Vec<MaterialSwatch>,
    /// Always-valid active sphere edited by the live PBR sliders (`0..6`).
    selected: usize,
    /// Whether the camera is currently zoomed into a single sphere (`Some(i)`) vs panoramic (`None`).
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

        let specs: [(&str, &str, u32, StandardMaterial, [f32; 3]); 6] = [
            ("Liquid Gold", "Gold", 0xf4c75c, gold, gold.color),
            (
                "Brushed Titanium",
                "Titanium",
                0xd8e0ea,
                chrome,
                chrome.color,
            ),
            ("Burnished Copper", "Copper", 0xd6754b, copper, copper.color),
            (
                "Matte Obsidian",
                "Obsidian",
                0x242a34,
                obsidian,
                srgb_to_linear(hex_rgb(0x4f9e9b)),
            ),
            ("Satin Ceramic", "Ceramic", 0xefeae0, ceramic, gold.color),
            ("Emissive Amber", "Amber", 0xff9a28, amber, amber.color),
        ];

        let mut swatches = Vec::with_capacity(specs.len());
        for (i, (name, short_name, chip_hex, material, accent)) in specs.into_iter().enumerate() {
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
                short_name,
                default_chip_hex: chip_hex,
                active_chip_hex: chip_hex,
                sphere_node,
                trim_node,
                default_material: material,
                live_material: material,
                sphere_home,
                bob: SpringValue::underdamped(0.0, 110.0, 0.36),
            });
        }

        Self {
            scene,
            swatches,
            selected: 0,
            focused: None,
        }
    }

    fn swatch_for_node(&self, node: NodeId) -> Option<usize> {
        self.swatches.iter().position(|s| s.sphere_node == node)
    }

    fn sync_selected_to_scene(&mut self) {
        let idx = self.selected;
        let Some(sw) = self.swatches.get(idx) else {
            return;
        };
        let live = sw.live_material;
        let sphere_node = sw.sphere_node;
        let trim_node = sw.trim_node;
        let chip_rgb = srgb_to_linear(hex_rgb(sw.active_chip_hex));
        if let Some(mat) = self.scene.material_mut(sphere_node) {
            *mat = live;
        }
        if let Some(trim_mat) = self.scene.material_mut(trim_node) {
            trim_mat.color = chip_rgb;
        }
    }

    fn set_param(&mut self, param: PbrParam, unit_t: f32) {
        let t = unit_t.clamp(0.0, 1.0);
        if let Some(sw) = self.swatches.get_mut(self.selected) {
            match param {
                PbrParam::Metallic => sw.live_material.metallic = t,
                PbrParam::Roughness => sw.live_material.roughness = 0.04 + (1.0 - 0.04) * t,
                PbrParam::Rim => sw.live_material.rim = t,
                PbrParam::Emissive => sw.live_material.emissive = 2.0 * t,
            }
        }
        self.sync_selected_to_scene();
    }

    fn set_albedo_tint(&mut self, hex: u32) {
        if let Some(sw) = self.swatches.get_mut(self.selected) {
            sw.active_chip_hex = hex;
            sw.live_material.color = srgb_to_linear(hex_rgb(hex));
        }
        self.sync_selected_to_scene();
    }

    fn reset_selected_preset(&mut self) {
        if let Some(sw) = self.swatches.get_mut(self.selected) {
            sw.live_material = sw.default_material;
            sw.active_chip_hex = sw.default_chip_hex;
            sw.bob.impulse(3.2);
        }
        self.sync_selected_to_scene();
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
            let active = self.selected == i || hovered_swatch == Some(i);
            let idle = (time * 1.4 + i as f32 * 0.9).sin() * 0.035;
            if let Some(tf) = self.scene.transform_mut(s.sphere_node) {
                tf.position.y = 1.48 + idle + s.bob.value * 0.22;
                tf.scale = Vec3::splat(if self.selected == i { 0.80 / 0.76 } else { 1.0 });
            }
            if let Some(tf) = self.scene.transform_mut(s.trim_node) {
                tf.rotation = Quat::from_rotation_y(i as f32 * 0.12 + time * 0.15);
            }
            if let Some(mat) = self.scene.material_mut(s.trim_node) {
                mat.emissive = if active { 0.48 } else { 0.0 };
            }
            // Render the exact authored `live_material` 1:1 so slider drags reflect immediately
            // without any hidden rim/roughness overrides.
            if let Some(mat) = self.scene.material_mut(s.sphere_node) {
                *mat = s.live_material;
            }
        }

        let gold = self.swatches[0].default_material.color;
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

/// Scene 3 render-feature toggles exposed as Rune switches in the Raycast Inspector card.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LabToggle {
    Shadows,
    Wireframe,
    GlassShader,
    Particles,
}

/// One exact `Scene::pick` result as shown by the Raycast Inspector (`node == None` is a miss).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RaycastReadout {
    node: Option<NodeId>,
    name: &'static str,
    face_index: Option<usize>,
    uv: Vec2,
    normal: Vec3,
    point: Vec3,
    distance: f32,
}

impl RaycastReadout {
    const MISS: Self = Self {
        node: None,
        name: "Background (miss)",
        face_index: None,
        uv: Vec2::ZERO,
        normal: Vec3::ZERO,
        point: Vec3::ZERO,
        distance: f32::INFINITY,
    };
}

struct LabSculpture {
    mesh: NodeId,
    wire: NodeId,
    base: StandardMaterial,
    home: Vec3,
    spin_axis: Vec3,
    spin_speed: f32,
}

/// Scene 3 (`[3] Tier 1 Lab`): every Tier 1 Relic feature in one obsidian studio.
struct Tier1Lab {
    scene: Scene,
    /// `[Torus, Cylinder, Cone, Capsule]`.
    sculptures: Vec<LabSculpture>,
    plasma: NodeId,
    glass_shells: Vec<NodeId>,
    rim_beacons: Vec<NodeId>,
    light_beacons: Vec<NodeId>,
    particles: NodeId,
    named: Vec<(NodeId, &'static str)>,
    pulse: SpringValue,
    shadows: bool,
    wireframe: bool,
    glass_shader: bool,
    particles_on: bool,
    /// Sculpture under the pointer (emissive highlight).
    hovered: Option<usize>,
    /// Latest hover raycast.
    hover: Option<RaycastReadout>,
    /// Latest click raycast.
    pinned: Option<RaycastReadout>,
}

impl Tier1Lab {
    const TORUS: usize = 0;

    fn new() -> Self {
        let mut scene = Scene::new()
            .with_background(TIER1_BG_HEX)
            .with_ambient_light(AmbientLight::new(0xb4c0ff, 0.03))
            .with_hemisphere_light(HemisphereLight::new(0x7f9cff, 0x20140a, 0.22))
            .with_directional_light(
                DirectionalLight::new(Vec3::new(-0.72, 0.6, 0.26), 2.6)
                    .with_color_hex(0xfff0d8)
                    .with_cast_shadow(true)
                    .with_shadow_extent(9.5),
            )
            // Low unshadowed studio fill/IBL so PCF shadows and colored lights read clearly.
            .with_environment_intensity(0.32)
            .with_fog(Fog::new(TIER1_BG_HEX, 20.0, 44.0))
            .with_box_bevel(0.0);

        let uv_grid = scene.add_texture(Texture2D::uv_grid(256, 8, 3, 0xffcb52, 0x161a22));
        let checker = scene.add_texture(Texture2D::checkerboard(256, 8, 0xe9e4d8, 0x262b36));
        let floor_checker = scene.add_texture(Texture2D::checkerboard(64, 2, 0x12151c, 0x0a0c11));
        let stage_grid = scene.add_texture(Texture2D::uv_grid(512, 16, 2, 0x2dd4bf, 0x7a8396));
        let normal_wave = scene.add_texture(Texture2D::normal_wave(256, 6.0, 0.55));
        let rough = scene.add_texture(Texture2D::roughness_checker(256, 8, 0.12, 0.72));
        let glow = scene.add_texture(Texture2D::radial_glow(128, 0xffffff, 2.4));
        let spark = scene.add_texture(Texture2D::radial_glow(32, 0xffffff, 1.6));

        // Textured round stage (top at `y = 0`) over a dark checkered studio floor.
        let stage = scene.add_mesh(
            Mesh::new(
                CylinderGeometry::uniform(7.6, 0.3, 96),
                StandardMaterial::dielectric_hex(0xeef1f6, 0.6)
                    .with_map(stage_grid)
                    .with_roughness_map(rough),
            )
            .with_name("Textured Stage")
            .with_xyz(0.0, -0.15, 0.0)
            .with_cast_shadow(false),
        );
        let floor = scene.add_mesh(
            Mesh::new(
                PlaneGeometry::new(40.0, 28.0),
                StandardMaterial::dielectric_hex(0xffffff, 0.9)
                    .with_map(floor_checker)
                    .with_uv_scale(20.0, 14.0),
            )
            .with_name("Studio Floor")
            .with_xyz(0.0, -0.3, 0.0)
            .with_cast_shadow(false),
        );
        scene.add_lines(
            LineSegments::grid(15.0, 30, 0x2dd4bf, 0.22)
                .with_name("lab-grid")
                .with_xyz(0.0, 0.004, 0.0),
        );

        let specs: [(&'static str, Geometry, StandardMaterial, Vec3, Vec3, f32); 4] = [
            (
                "Torus",
                TorusGeometry::new(LAB_TORUS_RADIUS, LAB_TORUS_TUBE, 32, 96),
                StandardMaterial::metal_hex(0xe08a5a, 0.30)
                    .with_map(uv_grid)
                    .with_normal_map(normal_wave)
                    .with_normal_scale(0.6)
                    .with_roughness_map(rough)
                    .with_rim(0.4),
                Vec3::new(-5.0, 1.5, 0.0),
                // Spins in its own XY plane so the hole always faces the camera.
                Vec3::Z,
                0.35,
            ),
            (
                "Cylinder",
                CylinderGeometry::uniform(0.62, 2.4, 64),
                StandardMaterial::dielectric_hex(0xffffff, 0.45)
                    .with_map(checker)
                    .with_uv_scale(3.0, 2.0)
                    .with_roughness_map(rough)
                    .with_rim(0.35),
                Vec3::new(-2.5, 1.2, 0.0),
                Vec3::Y,
                0.45,
            ),
            (
                "Cone",
                ConeGeometry::new(0.82, 2.3, 64),
                StandardMaterial::metal_hex(0xf4c75c, 0.22)
                    .with_normal_map(normal_wave)
                    .with_normal_scale(0.45)
                    .with_roughness_map(rough)
                    .with_rim(0.35),
                Vec3::new(2.5, 1.15, 0.0),
                Vec3::Y,
                -0.5,
            ),
            (
                "Capsule",
                CapsuleGeometry::new(0.55, 1.2, 16, 48),
                StandardMaterial::metal_hex(0xd8e0ea, 0.16)
                    .with_normal_map(normal_wave)
                    .with_normal_scale(0.8)
                    .with_roughness_map(rough)
                    .with_rim(0.3),
                Vec3::new(5.0, 1.15, 0.0),
                Vec3::Y,
                0.3,
            ),
        ];

        let mut named = vec![(stage, "Textured Stage"), (floor, "Studio Floor")];
        let mut sculptures = Vec::with_capacity(specs.len());
        for (name, geometry, base, home, spin_axis, spin_speed) in specs {
            let wire = scene.add_lines(
                LineSegments::wireframe(&geometry, 0x5eead4, 0.8)
                    .with_name(format!("{name} wireframe"))
                    .with_position(home),
            );
            let mesh = scene.add_mesh(
                Mesh::new(geometry, base)
                    .with_name(name)
                    .with_position(home),
            );
            named.push((mesh, name));
            sculptures.push(LabSculpture {
                mesh,
                wire,
                base,
                home,
                spin_axis,
                spin_speed,
            });
        }

        // Animated WGSL plasma hologram floating over an obsidian plinth inside a glass shell.
        let plinth = scene.add_mesh(
            Mesh::new(
                CylinderGeometry::uniform(0.72, 0.36, 64),
                StandardMaterial::obsidian(),
            )
            .with_name("Obsidian Plinth")
            .with_xyz(0.0, 0.18, 0.0),
        );
        let plasma = scene.add_mesh(
            Mesh::from_shader(
                SphereGeometry::new(0.92, 64),
                ShaderMaterial::from_fragment(PLASMA_WGSL)
                    .with_uniform(0, [0.0, 1.0, 1.8, 1.2])
                    .with_uniform_color_hex(1, 0x00e5ff, 1.0)
                    .with_uniform_color_hex(2, 0xff3df2, 1.0),
            )
            .with_name("Plasma Hologram")
            .with_xyz(0.0, 1.4, 0.0),
        );
        named.push((plinth, "Obsidian Plinth"));
        named.push((plasma, "Plasma Hologram"));

        // Pick-through glass shells (non-pickable so the inspector reports what is inside).
        let glass_shells = vec![
            scene.add_mesh(
                Mesh::new(
                    SphereGeometry::new(1.22, 64),
                    StandardMaterial::glass(0xa5e8ff, 0.18),
                )
                .with_name("Plasma Glass Shell")
                .with_xyz(0.0, 1.4, 0.0)
                .with_pickable(false)
                .with_cast_shadow(false),
            ),
            scene.add_mesh(
                Mesh::new(
                    CapsuleGeometry::new(0.82, 1.3, 16, 48),
                    StandardMaterial::glass(0xffe1a8, 0.16),
                )
                .with_name("Capsule Glass Shell")
                .with_xyz(5.0, 1.5, 0.0)
                .with_pickable(false)
                .with_cast_shadow(false),
            ),
        ];

        scene.add_spot_light(
            SpotLight::look_at(
                Vec3::new(1.0, 5.6, 3.2),
                Vec3::new(1.0, 0.0, 0.2),
                0xff4fd8,
                55.0,
                14.0,
                0.44,
            )
            .with_cast_shadow(true),
        );

        let light_hexes = [0x38bdf8_u32, 0xffb347, 0x7cff9e];
        let mut light_beacons = Vec::with_capacity(light_hexes.len());
        for hex in light_hexes {
            scene.add_point_light(PointLight::new(Vec3::new(0.0, 2.3, 0.0), hex, 9.0, 7.0));
            let [r, g, b] = srgb_to_linear(hex_rgb(hex));
            light_beacons.push(
                scene.add_sprite(
                    Sprite::new(Vec2::splat(0.95), [r, g, b, 0.95])
                        .with_name("light beacon")
                        .with_texture(glow)
                        .additive()
                        .with_pickable(false),
                ),
            );
        }

        let [gr, gg, gb] = srgb_to_linear(hex_rgb(0xffcb52));
        let rim_beacons = (0..6)
            .map(|k| {
                let a = TAU * k as f32 / 6.0 + 0.26;
                scene.add_sprite(
                    Sprite::new(Vec2::splat(0.9), [gr, gg, gb, 0.85])
                        .with_name("rim beacon")
                        .with_texture(glow)
                        .additive()
                        .with_pickable(false)
                        .with_xyz(a.cos() * 7.25, 0.45, a.sin() * 7.25),
                )
            })
            .collect();

        let cyan = srgb_to_linear(hex_rgb(0x9fe8ff));
        let gold = srgb_to_linear(hex_rgb(0xffcb52));
        let mut positions = Vec::with_capacity(LAB_PARTICLES);
        let mut colors = Vec::with_capacity(LAB_PARTICLES);
        let mut sizes = Vec::with_capacity(LAB_PARTICLES);
        for i in 0..LAB_PARTICLES as i32 {
            let a = TAU * hash(i, 101);
            let r = 3.2 + 5.0 * hash(i, 103);
            positions.push(Vec3::new(
                a.cos() * r,
                0.3 + 4.2 * hash(i, 107),
                a.sin() * r,
            ));
            let c = mix_rgb(cyan, gold, hash(i, 109));
            colors.push([c[0], c[1], c[2], 0.55 + 0.45 * hash(i, 113)]);
            sizes.push(0.5 + 0.9 * hash(i, 127));
        }
        let particles = scene.add_points(
            Points::new(
                positions,
                PointsMaterial::from_hex(0xffffff, 0.085)
                    .additive()
                    .with_texture(spark),
            )
            .with_colors(colors)
            .with_sizes(sizes)
            .with_name("lab-particles"),
        );

        let mut lab = Self {
            scene,
            sculptures,
            plasma,
            glass_shells,
            rim_beacons,
            light_beacons,
            particles,
            named,
            pulse: SpringValue::underdamped(0.0, 120.0, 0.4),
            shadows: true,
            wireframe: false,
            glass_shader: true,
            particles_on: true,
            hovered: None,
            hover: None,
            pinned: None,
        };
        lab.apply_toggles();
        lab
    }

    fn name_of(&self, node: NodeId) -> &'static str {
        self.named
            .iter()
            .find(|(n, _)| *n == node)
            .map_or("Mesh", |(_, name)| name)
    }

    fn sculpture_index(&self, node: NodeId) -> Option<usize> {
        self.sculptures.iter().position(|s| s.mesh == node)
    }

    fn torus(&self) -> NodeId {
        self.sculptures[Self::TORUS].mesh
    }

    /// World-space center of the torus hole (the inspector demo clicks through it).
    #[cfg(test)]
    fn torus_hole_center(&self) -> Vec3 {
        self.scene.world_position(self.torus())
    }

    /// World-space point on the torus tube centerline (`+X` in the torus's local frame).
    fn torus_ring_point(&self) -> Vec3 {
        self.scene
            .world_matrix(self.torus())
            .transform_point3(Vec3::new(LAB_TORUS_RADIUS, 0.0, 0.0))
    }

    /// Exact Möller–Trumbore `Scene::pick` translated into an inspector readout.
    fn pick(&self, ray: &Ray) -> RaycastReadout {
        match self.scene.pick(ray) {
            Some(hit) => RaycastReadout {
                node: Some(hit.tag),
                name: self.name_of(hit.tag),
                face_index: hit.face_index,
                uv: hit.uv,
                normal: hit.normal,
                point: hit.point,
                distance: hit.distance,
            },
            None => RaycastReadout::MISS,
        }
    }

    fn toggle(&mut self, toggle: LabToggle) {
        match toggle {
            LabToggle::Shadows => self.shadows = !self.shadows,
            LabToggle::Wireframe => self.wireframe = !self.wireframe,
            LabToggle::GlassShader => self.glass_shader = !self.glass_shader,
            LabToggle::Particles => self.particles_on = !self.particles_on,
        }
        self.apply_toggles();
    }

    fn toggle_state(&self, toggle: LabToggle) -> bool {
        match toggle {
            LabToggle::Shadows => self.shadows,
            LabToggle::Wireframe => self.wireframe,
            LabToggle::GlassShader => self.glass_shader,
            LabToggle::Particles => self.particles_on,
        }
    }

    /// Pushes the four toggle flags into the `Scene` immediately (no frame step required).
    fn apply_toggles(&mut self) {
        self.scene.directional_light.cast_shadow = self.shadows;
        for spot in self.scene.spot_lights_mut() {
            spot.cast_shadow = self.shadows;
        }
        for s in &self.sculptures {
            self.scene.set_visible(s.wire, self.wireframe);
            if let Some(mat) = self.scene.material_mut(s.mesh) {
                mat.wireframe = self.wireframe;
            }
        }
        self.scene.set_visible(self.plasma, self.glass_shader);
        for &shell in &self.glass_shells {
            self.scene.set_visible(shell, self.glass_shader);
        }
        self.scene.set_visible(self.particles, self.particles_on);
        for &beacon in self.rim_beacons.iter().chain(&self.light_beacons) {
            self.scene.set_visible(beacon, self.particles_on);
        }
    }

    fn pulse(&mut self) {
        self.pulse.impulse(4.0);
    }

    fn step(&mut self, dt: f32, time: f32) {
        self.scene.time = time;
        self.pulse.step(dt);
        let pulse = self.pulse.value.abs();

        for (i, s) in self.sculptures.iter().enumerate() {
            let rotation = Quat::from_axis_angle(s.spin_axis, time * s.spin_speed);
            for node in [s.mesh, s.wire] {
                if let Some(tf) = self.scene.transform_mut(node) {
                    tf.position = s.home;
                    tf.rotation = rotation;
                }
            }
            if let Some(mat) = self.scene.material_mut(s.mesh) {
                let mut live = s.base;
                live.wireframe = self.wireframe;
                live.emissive += pulse * 0.12;
                if self.hovered == Some(i) {
                    live.emissive += 0.22;
                }
                *mat = live;
            }
        }

        if let Some(tf) = self.scene.transform_mut(self.plasma) {
            tf.position.y = 1.4 + (time * 1.3).sin() * 0.06;
            tf.rotation = Quat::from_rotation_y(time * 0.25);
        }
        if let Some(shader) = self.scene.shader_mut(self.plasma) {
            shader.uniforms[0] = [time, 1.0, 1.8, 1.2 + pulse * 0.9];
        }

        let mut light_positions = [Vec3::ZERO; 3];
        for (k, light) in self.scene.point_lights_mut().iter_mut().enumerate() {
            let a = time * 0.55 + k as f32 * TAU / 3.0;
            light.position = Vec3::new(
                a.cos() * 6.2,
                2.3 + (time * 1.1 + k as f32).sin() * 0.45,
                a.sin() * 2.6,
            );
            if let Some(slot) = light_positions.get_mut(k) {
                *slot = light.position;
            }
        }
        for (&beacon, pos) in self.light_beacons.iter().zip(light_positions) {
            if let Some(tf) = self.scene.transform_mut(beacon) {
                tf.position = pos;
            }
        }
        for (k, &beacon) in self.rim_beacons.iter().enumerate() {
            if let Some(tf) = self.scene.transform_mut(beacon) {
                tf.scale = Vec3::splat(1.0 + 0.14 * (time * 2.0 + k as f32).sin() + pulse * 0.2);
            }
        }
        if let Some(tf) = self.scene.transform_mut(self.particles) {
            tf.rotation = Quat::from_rotation_y(time * 0.12);
        }
    }
}

pub struct AppState {
    scene: SceneKind,
    rig: SpringCamera,
    auto_orbit: bool,
    pan_mode: bool,
    last_drag: [f32; 2],
    time: f32,
    hovered_node: Option<NodeId>,
    hovered_swatch: Option<usize>,
    relic: RelicSculpture,
    gallery: MaterialsGallery,
    lab: Tier1Lab,
}

impl Default for AppState {
    fn default() -> Self {
        let scene = SceneKind::Relic;
        let (focus, yaw, pitch, distance, fov_y) = scene.home_camera();
        let rig = SpringCamera::new(focus, yaw, pitch, distance)
            .with_fov_y(fov_y)
            .with_distance_limits(MIN_DISTANCE, MAX_DISTANCE);
        let mut s = Self {
            scene,
            rig,
            auto_orbit: false,
            pan_mode: false,
            last_drag: [0.0, 0.0],
            time: 1.2,
            hovered_node: None,
            hovered_swatch: None,
            relic: RelicSculpture::new(),
            gallery: MaterialsGallery::new(),
            lab: Tier1Lab::new(),
        };
        s.relic.step(0.0, None, s.time);
        s.gallery.step(0.0, None, s.time);
        s.lab.step(0.0, s.time);
        s
    }
}

impl AppState {
    fn active_scene(&self) -> &Scene {
        match self.scene {
            SceneKind::Relic => &self.relic.scene,
            SceneKind::Materials => &self.gallery.scene,
            SceneKind::Tier1 => &self.lab.scene,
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
        self.auto_orbit = false;
        let (focus, home_yaw, pitch, distance, fov_y) = self.scene.home_camera();
        self.rig.fov_y = fov_y;
        self.rig.fly_to(focus, home_yaw, pitch, distance);
    }

    fn focus_swatch(&mut self, index: usize) {
        if self.scene != SceneKind::Materials {
            self.scene = SceneKind::Materials;
            self.rig.fov_y = SceneKind::Materials.home_camera().4;
        }
        let Some(swatch) = self.gallery.swatches.get_mut(index) else {
            return;
        };
        swatch.bob.impulse(4.2);
        // Offset focus slightly `+X` (`+0.52`) so the zoomed-in sphere sits centered in the open
        // left-center stage clear of the floating right glass Material Studio panel!
        let focus = swatch.sphere_home + Vec3::new(0.52, 0.0, 0.0);
        let target_yaw = (swatch.sphere_home.x * 0.045).clamp(-0.35, 0.35);
        self.gallery.selected = index;
        self.gallery.focused = Some(index);
        self.rig.fly_to(focus, target_yaw, 0.18, 4.1);
    }

    fn trigger_rebuild_or_wave(&mut self) {
        match self.scene {
            SceneKind::Relic => {
                let _ = self.relic.rebuild();
            }
            SceneKind::Materials => self.gallery.wave(),
            SceneKind::Tier1 => self.lab.pulse(),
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

    fn clear_hover(&mut self) {
        self.hovered_node = None;
        self.hovered_swatch = None;
        self.lab.hovered = None;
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
            SceneKind::Tier1 => {
                let ray = cam.screen_ray(x, y, width, height);
                let readout = self.lab.pick(&ray);
                self.lab.hovered = readout.node.and_then(|n| self.lab.sculpture_index(n));
                self.hovered_node = readout
                    .node
                    .filter(|&n| self.lab.hovered.is_some() || n == self.lab.plasma);
                self.hovered_swatch = None;
                self.lab.hover = Some(readout);
            }
        }
    }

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
                    self.focus_swatch(idx);
                    1
                } else if self.gallery.focused.is_some() {
                    self.reset_camera();
                    0
                } else {
                    0
                }
            }
            SceneKind::Tier1 => {
                let ray = cam.screen_ray(x, y, width, height);
                let readout = self.lab.pick(&ray);
                self.lab.pinned = Some(readout);
                self.lab.hover = Some(readout);
                usize::from(readout.node.is_some())
            }
        }
    }

    fn step(&mut self, dt: f32) {
        let dt = dt.clamp(0.0, 0.1);
        self.time += dt;
        if self.auto_orbit {
            self.rig.orbit_by(dt * 0.36, 0.0);
        }
        self.rig.step(dt);
        self.relic.step(dt, self.hovered_node, self.time);
        self.gallery.step(dt, self.hovered_swatch, self.time);
        self.lab.step(dt, self.time);
    }

    fn is_moving(&self) -> bool {
        self.auto_orbit
            || !self.rig.yaw.is_settled(1e-4)
            || !self.rig.pitch.is_settled(1e-4)
            || !self.rig.distance.is_settled(1e-4)
            || !self.rig.focus.is_settled(1e-4)
            || self.scene == SceneKind::Materials
            || self.scene == SceneKind::Tier1
            || self
                .relic
                .tiles
                .iter()
                .any(|t| !t.is_intact() || !t.shock.is_settled(1e-3))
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

/// Smooth 60–120fps click-and-drag PBR parameter slider built with pure Rune layout + `on_drag`.
fn pbr_slider(key: &str, label: &str, value: f32, min: f32, max: f32, param: PbrParam) -> El {
    let t = ((value - min) / (max - min).max(1e-5)).clamp(0.0, 1.0);
    let fill_w = (SLIDER_TRACK_W * t).max(3.0);
    let knob_x = (SLIDER_TRACK_W * t - 6.5).clamp(0.0, SLIDER_TRACK_W - 13.0);

    let fg = ui_color(0xedf0f5, 0.94);
    let gold = ui_color(0xffcb52, 1.0);
    let gold_text = ui_color(0xffe69c, 0.96);

    col()
        .w_full()
        .gap(3.5)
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
                    text(format!("{value:.2}"))
                        .font(font_style(11.0, 620.0))
                        .color(gold_text),
                ),
        )
        .child(
            el().key(key)
                .role("slider")
                .label(format!("{label}: {value:.2}"))
                .w(SLIDER_TRACK_W)
                .h(18.0)
                .cursor(Cursor::Pointer)
                .on_drag(move |s: &mut AppState, d: &mut Drag, _tx: &mut Tx| {
                    if matches!(d.phase, Phase::Down | Phase::Move | Phase::Up) && d.w > 1.0 {
                        let unit_t = (d.x / d.w).clamp(0.0, 1.0);
                        s.gallery.set_param(param, unit_t);
                    }
                })
                .child(
                    // Background track groove
                    el().absolute(0.0, 6.5)
                        .w(SLIDER_TRACK_W)
                        .h(5.0)
                        .radius(2.5)
                        .fill(ui_color(0xffffff, 0.11)),
                )
                .child(
                    // Active gold fill bar
                    el().absolute(0.0, 6.5)
                        .w(fill_w)
                        .h(5.0)
                        .radius(2.5)
                        .fill(gold),
                )
                .child(
                    // Crisp circular slider thumb
                    el().absolute(knob_x, 2.5)
                        .size(13.0, 13.0)
                        .radius(6.5)
                        .fill(ui_color(0xfff4d2, 1.0))
                        .border(2.0, gold),
                ),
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

    // Compact 2-column × 3-row sphere selector pills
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

    // 8 Albedo Tint Swatches row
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
            .py(13.0)
            .gap(10.0)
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
                    .gap(8.0)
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
            row().w(66.0).child(
                text(label)
                    .font(font_style(10.5, 500.0))
                    .color(ui_color(0x98a1b2, 0.92)),
            ),
        )
        .child(
            text(value)
                .key(key)
                .font(font_style(11.5, 620.0))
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
        .px(9.0)
        .py(6.0)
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
        .on_press(move |s: &mut AppState| s.lab.toggle(toggle))
        .child(
            col()
                .grow(1.0)
                .gap(1.0)
                .child(text(label).font(font_style(11.5, 600.0)).color(if on {
                    ui_color(0xffe8a3, 1.0)
                } else {
                    ui_color(0xedf0f5, 0.94)
                }))
                .child(
                    text(detail)
                        .font(font_style(9.5, 440.0))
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

/// Floating glass Raycast Inspector + Tier 1 render toggles (Scene 3).
fn build_tier1_lab_card(s: &AppState) -> El {
    let lab = &s.lab;
    let subtle_border = ui_color(0xffffff, 0.10);
    let fg = ui_color(0xf5f7fa, 1.0);
    let fg_muted = ui_color(0x98a1b2, 0.92);

    let (mode, readout) = match (lab.hover, lab.pinned) {
        (Some(h), _) => ("Hover", Some(h)),
        (None, Some(p)) => ("Click", Some(p)),
        (None, None) => ("Idle", None),
    };
    let dash = || String::from("—");
    let rows: Vec<El> = match readout {
        Some(r) if r.node.is_some() => vec![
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
        Some(r) => vec![
            inspector_row("inspector-mesh", "Mesh", r.name.to_string(), false),
            inspector_row("inspector-face", "Face", dash(), false),
            inspector_row("inspector-uv", "UV", dash(), false),
            inspector_row("inspector-normal", "Normal", dash(), false),
        ],
        None => vec![
            text("Hover or click a sculpture to raycast its exact triangle.")
                .font(font_style(10.5, 440.0))
                .color(fg_muted),
        ],
    };
    let last_click = lab.pinned.map_or_else(
        || String::from("Last click: —"),
        |p| match p.face_index {
            Some(f) => format!("Last click: {} · face #{f}", p.name),
            None => format!("Last click: {}", p.name),
        },
    );

    occlude_3d(
        col()
            .key("lab-inspector-card")
            .w(SLIDER_TRACK_W + 44.0)
            .px(14.0)
            .py(13.0)
            .gap(9.0)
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
            .child(col().w_full().gap(5.0).children(rows))
            .child(
                text(last_click)
                    .key("inspector-last-click")
                    .font(font_style(10.0, 460.0))
                    .color(fg_muted),
            )
            .child(el().w_full().h(1.0).fill(subtle_border))
            .child(
                text("Tier 1 Render Toggles")
                    .font(font_style(10.5, 560.0))
                    .color(fg_muted),
            )
            .child(
                col().w_full().gap(5.0).children(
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
                            "Glass shells + animated WGSL plasma",
                            LabToggle::GlassShader,
                        ),
                        (
                            "lab-toggle-particles",
                            "Particles",
                            "Additive Points field + glow Sprites",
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

pub fn view(s: &AppState, _cx: &mut Cx<AppState>) -> El {
    let bg = ui_color(
        match s.scene {
            SceneKind::Relic => RELIC_BG_HEX,
            SceneKind::Materials => MATERIALS_BG_HEX,
            SceneKind::Tier1 => TIER1_BG_HEX,
        },
        1.0,
    );
    let glass_bg = ui_color(0x0a0c10, 0.78);
    let glass_border = ui_color(0xffe8af, 0.16);
    let subtle_border = ui_color(0xffffff, 0.11);
    let fg = ui_color(0xf5f7fa, 1.0);
    let fg_muted = ui_color(0x98a1b2, 0.95);

    // Full-bleed 3D Relic viewport spanning the entire window on pure `#000000`.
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

    let total_tiles = s.relic.tiles.len();
    let intact_tiles = s.relic.intact_count();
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
            s.scene == SceneKind::Relic,
            |s: &mut AppState| s.set_scene(SceneKind::Relic),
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
            s.scene == SceneKind::Tier1,
            |s: &mut AppState| s.set_scene(SceneKind::Tier1),
        ));

    let status_dot_color = match s.scene {
        SceneKind::Relic if shattered => ui_color(0xff9a28, 1.0),
        _ => ui_color(0xffcb52, 1.0),
    };
    let status_label = match s.scene {
        SceneKind::Relic => format!("Intact  {intact_tiles} / {total_tiles}"),
        SceneKind::Materials => {
            let sel = &s.gallery.swatches[s.gallery.selected];
            format!("Editing  {}", sel.name)
        }
        SceneKind::Tier1 => {
            let lights = 2
                + s.lab.scene.spot_lights().len()
                + s.lab.scene.point_lights().len()
                + s.lab.scene.extra_directional_lights().len();
            format!("{lights} lights  ·  {LAB_PARTICLES} particles")
        }
    };
    let status_pill = row()
        .key("intact-pill")
        .px(13.0)
        .py(7.0)
        .gap(8.0)
        .center_y()
        .radius(999.0)
        .fill(if s.scene == SceneKind::Relic && shattered {
            ui_color(0x1f1608, 0.86)
        } else {
            glass_bg
        })
        .border(
            1.0,
            if s.scene == SceneKind::Relic && shattered {
                ui_color(0xffcb52, 0.55)
            } else {
                glass_border
            },
        )
        .box_shadow(glass_shadow())
        .child(el().size(6.5, 6.5).radius(3.25).fill(status_dot_color))
        .child(text(status_label).font(font_style(11.5, 580.0)).color(
            if s.scene == SceneKind::Relic && shattered {
                ui_color(0xffe69c, 1.0)
            } else {
                fg
            },
        ));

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

    // Scene 1 stays 100% sidebar-free; Scene 2 mounts the interactive PBR Material Studio card;
    // Scene 3 mounts the Raycast Inspector + Tier 1 toggle card.
    let middle_area = match s.scene {
        SceneKind::Materials => row()
            .w_full()
            .grow(1.0)
            .center_y()
            .child(el().grow(1.0))
            .child(build_materials_studio_card(s)),
        SceneKind::Tier1 => row()
            .w_full()
            .grow(1.0)
            .center_y()
            .child(el().grow(1.0))
            .child(build_tier1_lab_card(s)),
        SceneKind::Relic => el().w_full().grow(1.0),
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

    if s.scene == SceneKind::Relic {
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
    match &ev.key {
        Key::Text(k) if k == "1" => {
            s.set_scene(SceneKind::Relic);
            true
        }
        Key::Text(k) if k == "2" => {
            s.set_scene(SceneKind::Materials);
            true
        }
        Key::Text(k) if k == "3" => {
            s.set_scene(SceneKind::Tier1);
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
    s.set_scene(SceneKind::Relic);
    s.rig.step(2.0);
}

fn scene_shattered(s: &mut AppState) {
    s.set_scene(SceneKind::Relic);
    s.rig.step(2.0);
    // Punch two 24-ingot 3D craters into `R` and `E` and advance 0.24s so molten-gold ingots tumble mid-air!
    let p0 = s.relic.tiles[42].home_pos;
    let p1 = s.relic.tiles[186].home_pos;
    let _ = s.relic.shatter_around(42, p0, SHATTER_BITE);
    let _ = s.relic.shatter_around(186, p1, SHATTER_BITE);
    for _ in 0..14 {
        s.step(1.0 / 60.0);
    }
}

fn scene_materials(s: &mut AppState) {
    s.set_scene(SceneKind::Materials);
    s.rig.step(2.0);
}

fn scene_materials_custom(s: &mut AppState) {
    s.set_scene(SceneKind::Materials);
    s.focus_swatch(2);
    // Showcase a custom anodized Emerald metal with crisp rim Fresnel via the live PBR controls:
    s.gallery.set_albedo_tint(0x2ec486);
    s.gallery.set_param(PbrParam::Metallic, 0.92);
    s.gallery.set_param(PbrParam::Roughness, 0.14);
    s.gallery.set_param(PbrParam::Rim, 0.68);
    s.gallery.set_param(PbrParam::Emissive, 0.08);
    for _ in 0..40 {
        s.step(0.05);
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
    s.set_scene(SceneKind::Tier1);
    let (focus, yaw, pitch, distance, _) = SceneKind::Tier1.home_camera();
    s.rig.snap_to(focus, yaw, pitch, distance);
    // Pin an exact torus-ring hit so the Raycast Inspector shows face / UV / normal readouts.
    let ray = eye_ray(s, s.lab.torus_ring_point());
    let readout = s.lab.pick(&ray);
    s.lab.pinned = Some(readout);
    s.lab.hover = Some(readout);
}

fn scene_tier1_wireframe(s: &mut AppState) {
    scene_tier1(s);
    s.lab.toggle(LabToggle::Wireframe);
}

/// Scene requested on the command line (`--scene 1|2|3`, `--tier1`) for the windowed app.
static START_SCENE: OnceLock<SceneKind> = OnceLock::new();

fn initial_state() -> AppState {
    let mut s = AppState::default();
    if let Some(&scene) = START_SCENE.get() {
        s.set_scene(scene);
        let (focus, yaw, pitch, distance, _) = scene.home_camera();
        s.rig.snap_to(focus, yaw, pitch, distance);
    }
    s
}

/// Parsed `rune-embed` command line. Flags it does not own pass through to Rune's tooling.
#[derive(Debug, PartialEq)]
struct CliArgs {
    snap: Option<PathBuf>,
    ui_snap: Option<String>,
    scene: Option<SceneKind>,
    size: (u32, u32),
    passthrough: Vec<String>,
}

fn parse_scene_arg(value: &str) -> Option<SceneKind> {
    match value.to_ascii_lowercase().as_str() {
        "1" | "sculpture" | "relic" => Some(SceneKind::Relic),
        "2" | "materials" => Some(SceneKind::Materials),
        "3" | "tier1" | "tier-1" | "lab" => Some(SceneKind::Tier1),
        _ => None,
    }
}

fn parse_size_arg(value: &str) -> Option<(u32, u32)> {
    let (w, h) = value.split_once(['x', 'X'])?;
    let (w, h) = (w.trim().parse::<u32>().ok()?, h.trim().parse::<u32>().ok()?);
    ((16..=8192).contains(&w) && (16..=8192).contains(&h)).then_some((w, h))
}

fn parse_cli(argv: Vec<String>) -> Result<CliArgs, String> {
    let mut cli = CliArgs {
        snap: None,
        ui_snap: None,
        scene: None,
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
            "--tier1" => cli.scene = Some(SceneKind::Tier1),
            "--scene" => {
                let value = it.next().ok_or("--scene needs a value")?;
                match parse_scene_arg(&value) {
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
        raw.push(0); // filter: None
        raw.extend_from_slice(line);
    }
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.extend_from_slice(&[8, 6, 0, 0, 0]); // 8-bit RGBA, deflate, adaptive, no interlace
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

/// Renders the 3D viewport of `scene` headlessly (no window) and writes it to `out` as PNG.
fn run_headless_snap(out: &Path, scene: SceneKind, size: (u32, u32)) -> Result<(), Box<dyn Error>> {
    let gpu = GpuContext::headless()?;
    let target = OffscreenTarget::new(&gpu.device, size.0, size.1, TargetFormats::default());
    let mut renderer = Renderer::new(&gpu.device, target.formats());

    let mut state = AppState::default();
    state.set_scene(scene);
    let (focus, yaw, pitch, distance, _) = scene.home_camera();
    state.rig.snap_to(focus, yaw, pitch, distance);
    for _ in 0..24 {
        state.step(1.0 / 60.0);
    }

    let camera = state.rig.camera(target.aspect());
    renderer.render(
        &gpu.device,
        &gpu.queue,
        state.active_scene(),
        &camera,
        &target,
    );
    let rgba = target.read_rgba(&gpu.device, &gpu.queue)?;
    let png = encode_png(target.width(), target.height(), &rgba)?;
    if let Some(dir) = out.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir)?;
    }
    std::fs::write(out, png)?;
    println!(
        "wrote {} ({}x{}, scene={scene:?})",
        out.display(),
        target.width(),
        target.height()
    );
    Ok(())
}

fn main() {
    let cli = match parse_cli(std::env::args().skip(1).collect()) {
        Ok(cli) => cli,
        Err(e) => {
            eprintln!(
                "rune-embed: {e}\nusage: rune-embed [--snap PATH | --ui-snap PATH] [--scene 1|2|3] [--tier1] [--size WxH]"
            );
            std::process::exit(2);
        }
    };

    if let Some(out) = &cli.snap {
        let scene = cli.scene.unwrap_or(SceneKind::Relic);
        if let Err(e) = run_headless_snap(out, scene, cli.size) {
            eprintln!("rune-embed: --snap failed: {e}");
            std::process::exit(1);
        }
        return;
    }
    if let Some(scene) = cli.scene {
        let _ = START_SCENE.set(scene);
    }
    // `--ui-snap PATH` keeps Rune's full-window (HUD + composited 3D) headless snapshot.
    let mut rune_args = cli.passthrough;
    if let Some(path) = cli.ui_snap {
        if let Some(scene) = cli.scene {
            let name = match scene {
                SceneKind::Relic => "sculpture",
                SceneKind::Materials => "materials",
                SceneKind::Tier1 => "tier1",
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

        let total = rt.state.relic.tiles.len();
        assert_eq!(
            total, 492,
            "164 cells × 3 Z layers = 492 liquid-gold ingots"
        );
        assert_eq!(rt.state.relic.intact_count(), 492);
        assert!(
            rt.find("materials-floating-card").is_none(),
            "Scene 1 has full-bleed viewport with zero sidebar clutter"
        );

        // 1. Project a front-layer 3D gold ingot onto the full-bleed Rune viewport and click it!
        let (rect, _) = rt.presented(VIEWPORT_KEY).expect("3D viewport laid out");
        let [rx, ry, rw, rh] = rect;
        assert_eq!((rw, rh), (1408.0, 768.0));
        let cam = rt.state.rig.camera(rw / rh);
        let [lx, ly] = cam
            .project_to_screen(rt.state.relic.tiles[0].home_pos, rw, rh)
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

        // 2. Click `Shatter [X]` in the bottom floating glass dock -> detonates all 492 ingots!
        click(&mut rt, "btn-shatter");
        assert_eq!(rt.state.relic.intact_count(), 0);

        // 3. Click `Rebuild [R]` -> spirals all scattered ingots back home left-to-right!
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

        // 4. Verify cumulative Drag.dx/dy uses `last_drag` so a 100px multi-step drag orbits
        // by exactly `100 * ORBIT_SENSITIVITY` radians (1:1 linear, not quadratic sum!).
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

        // 1. Click sphere #2 (Burnished Copper) directly in the 3D viewport!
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

        // 2. Drag the `Roughness`, `Metallic`, `Rim`, and `Emissive` sliders and verify the 3D
        // `Scene` mesh material updates live!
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

        // 3. Click Albedo Tint #6 (`Emerald`, `0x2ec486`) and verify the 3D Scene mesh material matches!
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

        // 4. Click `Reset Preset` -> restores exact factory `StandardMaterial`!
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

    /// Hovers then clicks viewport-local `(sx, sy)` through the real Rune pointer pipeline.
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
        assert_eq!(rt.state.scene, SceneKind::Tier1);
        assert!(
            rt.find("lab-inspector-card").is_some(),
            "floating glass Raycast Inspector card appears in Scene 3"
        );
        assert!(rt.find("materials-floating-card").is_none());
        for _ in 0..40 {
            rt.state.step(0.05);
        }
        rt.frame(1.0 / 60.0);

        let torus = rt.state.lab.torus();
        let (rect, _) = rt.presented(VIEWPORT_KEY).expect("3D viewport laid out");
        let [rx, ry, rw, rh] = rect;
        let cam = rt.state.rig.camera(rw / rh);

        // 1. Exact geometry: a ray straight down the torus axis threads the hole (the torus AABB
        // contains this ray, so only exact triangle picking can report the miss).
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

        // 2. Click through the hole in the viewport: the inspector reports floor/background.
        let [hx, hy] = cam
            .project_to_screen(hole, rw, rh)
            .expect("torus hole projects into the viewport");
        hover_and_click(&mut rt, [rx, ry], [hx, hy]);
        let through = rt.state.lab.pinned.expect("click recorded a raycast");
        assert_ne!(
            through.node,
            Some(torus),
            "clicking the hole missed the torus"
        );
        assert_ne!(through.name, "Torus");

        // 3. Click the torus ring: exact triangle hit with face index, UV in [0,1], unit normal.
        let ring = rt.state.lab.torus_ring_point();
        let [tx, ty] = cam
            .project_to_screen(ring, rw, rh)
            .expect("torus ring projects into the viewport");
        hover_and_click(&mut rt, [rx, ry], [tx, ty]);
        let hit = rt.state.lab.pinned.expect("click recorded a raycast");
        assert_eq!(hit.node, Some(torus), "clicking the ring hits the torus");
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
        // The hit lies on the tube surface: `LAB_TORUS_TUBE` from the ring centerline circle.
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
        assert!(!rt.state.lab.shadows);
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

        let wire = rt.state.lab.sculptures[Tier1Lab::TORUS].wire;
        assert!(!rt.state.lab.scene.graph().world_visible(wire));
        click(&mut rt, "lab-toggle-wireframe");
        assert!(rt.state.lab.wireframe);
        rt.state.step(0.05);
        assert!(mesh_entry(&rt.state.lab.scene, torus).material.wireframe);
        assert!(rt.state.lab.scene.graph().world_visible(wire));
        click(&mut rt, "lab-toggle-wireframe");
        assert!(!mesh_entry(&rt.state.lab.scene, torus).material.wireframe);

        // Glass / Shader off: the plasma hologram vanishes from rendering *and* picking.
        let plasma = rt.state.lab.plasma;
        let plasma_ray = eye_ray(&rt.state, rt.state.lab.scene.world_position(plasma));
        assert_eq!(rt.state.lab.pick(&plasma_ray).node, Some(plasma));
        click(&mut rt, "lab-toggle-glass");
        assert!(!rt.state.lab.glass_shader);
        assert!(!rt.state.lab.scene.graph().world_visible(plasma));
        assert!(
            rt.state
                .lab
                .glass_shells
                .iter()
                .all(|&g| !rt.state.lab.scene.graph().world_visible(g))
        );
        assert_ne!(rt.state.lab.pick(&plasma_ray).node, Some(plasma));
        click(&mut rt, "lab-toggle-glass");
        assert_eq!(rt.state.lab.pick(&plasma_ray).node, Some(plasma));

        let particles = rt.state.lab.particles;
        assert!(rt.state.lab.scene.graph().world_visible(particles));
        click(&mut rt, "lab-toggle-particles");
        assert!(!rt.state.lab.particles_on);
        assert!(!rt.state.lab.scene.graph().world_visible(particles));
        assert!(
            rt.state
                .lab
                .rim_beacons
                .iter()
                .all(|&b| !rt.state.lab.scene.graph().world_visible(b))
        );
        click(&mut rt, "lab-toggle-particles");
        assert!(rt.state.lab.scene.graph().world_visible(particles));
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

        // 5. Leaving the lab unmounts the card; key `3` brings it back.
        click(&mut rt, "tab-sculpture");
        assert_eq!(rt.state.scene, SceneKind::Relic);
        assert!(rt.find("lab-inspector-card").is_none());
        rt.on_key = Some(on_key);
        rt.key(KeyEvent {
            key: Key::Text("3".into()),
            mods: rune::Mods::default(),
        });
        rt.frame(1.0 / 60.0);
        assert_eq!(rt.state.scene, SceneKind::Tier1);
        assert!(rt.find("lab-inspector-card").is_some());
    }

    #[test]
    fn tier1_lab_scene_exercises_every_tier1_primitive() {
        let lab = Tier1Lab::new();
        let scene = &lab.scene;
        assert!(scene.hemisphere_light.is_some());
        assert!(scene.directional_light.cast_shadow);
        assert_eq!(scene.point_lights().len(), 3);
        assert_eq!(scene.spot_lights().len(), 1);
        assert!(scene.textures().len() >= 6);
        assert_eq!(scene.sprites().len(), 9);
        assert!(
            scene
                .sprites()
                .iter()
                .all(|s| s.texture.is_some() && !s.pickable)
        );
        assert_eq!(scene.points()[0].positions.len(), LAB_PARTICLES);
        assert!(scene.lines().len() >= 5, "grid + 4 wireframe overlays");
        let shader = mesh_entry(scene, lab.plasma)
            .shader
            .as_ref()
            .expect("plasma uses a ShaderMaterial");
        assert!(shader.is_fragment_only);
        let glass = mesh_entry(scene, lab.glass_shells[0]).material;
        assert!(glass.is_transparent());
        let torus = mesh_entry(scene, lab.torus()).material;
        assert!(torus.albedo_map.is_some() && torus.normal_map.is_some());
        assert!(torus.roughness_map.is_some());
    }

    #[test]
    fn cli_parses_snap_scene_and_passes_rune_flags_through() {
        let args = |v: &[&str]| v.iter().map(|s| (*s).to_string()).collect::<Vec<_>>();
        let cli = parse_cli(args(&["--snap", "out.png", "--scene", "3"])).expect("valid");
        assert_eq!(cli.snap, Some(PathBuf::from("out.png")));
        assert_eq!(cli.scene, Some(SceneKind::Tier1));
        assert!(cli.passthrough.is_empty());

        let cli = parse_cli(args(&[
            "--tier1",
            "--size",
            "640x360",
            "--scene",
            "shattered",
        ]))
        .expect("valid");
        assert_eq!(cli.scene, Some(SceneKind::Tier1));
        assert_eq!(cli.size, (640, 360));
        assert_eq!(
            cli.passthrough,
            args(&["--size", "640x360", "--scene", "shattered"])
        );
        assert!(parse_cli(args(&["--snap"])).is_err());
        let ui = parse_cli(args(&["--ui-snap", "ui.png", "--scene", "2"])).expect("valid");
        assert_eq!(ui.ui_snap.as_deref(), Some("ui.png"));
        assert_eq!((ui.snap, ui.scene), (None, Some(SceneKind::Materials)));
        assert!(parse_cli(args(&["--size", "0x0"])).is_err());
    }

    #[test]
    fn png_encoder_emits_valid_chunks_and_rejects_bad_buffers() {
        let png = encode_png(2, 1, &[255, 0, 0, 255, 0, 255, 0, 128]).expect("valid buffer");
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
        assert_eq!(&png[12..16], b"IHDR");
        // Well-known CRC of the empty IEND chunk.
        assert_eq!(&png[png.len() - 4..], &[0xae, 0x42, 0x60, 0x82]);
        assert!(encode_png(2, 2, &[0; 8]).is_err());
    }
}
