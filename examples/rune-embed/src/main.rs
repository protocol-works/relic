//! `rune-embed` — Zero-copy Relic 3D `Scene` + Cook-Torrance GGX PBR `Renderer` embedded
//! inside a full-bleed 2D Rune desktop UI with a floating obsidian-glass HUD (`Compositor<S>` + `BlitPass`).
//!
//! * **Scene 1 (`[1] Sculpture`)** — Poster-accurate 3-layer-deep (`492`-ingot) 3D rounded/beveled
//!   liquid-gold **`RELIC`** sculpture floating in pure `#000000` space (ported 1:1 from
//!   `examples/demo`), with hover sheen, 24-cube click-to-shatter blasts, elastic neighbor
//!   shockwaves, `4.6s` auto-regrow, `[X]` Shatter All, and `[R]` left-to-right spiral rebuild.
//! * **Scene 2 (`[2] Materials`)** — Interactive 6-sphere Cook-Torrance GGX PBR Materials Studio
//!   with live 60–120fps Rune sliders (**Metallic**, **Roughness**, **Rim**, **Emissive**), 8
//!   albedo tint swatches, **`Reset Preset`**, and click-to-focus `SpringCamera` inspection.

#![forbid(unsafe_code)]

use std::f32::consts::TAU;

use relic::core::math::{clamp01, ease_out_cubic, hash};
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
}

impl SceneKind {
    fn home_camera(self) -> (Vec3, f32, f32, f32, f32) {
        match self {
            // Centered straight-on poster framing matching `demo/relic-poster.png` & `examples/demo`:
            Self::Relic => (Vec3::new(0.0, -0.26, -0.35), 0.0, 0.015, 14.3, 0.53),
            // Framed so all 6 PBR spheres sit cleanly to the left of the floating glass Studio card:
            Self::Materials => (Vec3::new(1.85, 1.32, 0.0), 0.06, 0.22, 15.2, 0.60),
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
            let sphere_home = scene.world_matrix(sphere_node).transform_point3(Vec3::ZERO);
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
}

impl Default for AppState {
    fn default() -> Self {
        let scene = SceneKind::Relic;
        let (focus, yaw, pitch, distance, fov_y) = scene.home_camera();
        let mut rig = SpringCamera::new(focus, yaw, pitch, distance);
        rig.fov_y = fov_y;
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
        };
        s.relic.step(0.0, None, s.time);
        s.gallery.step(0.0, None, s.time);
        s
    }
}

impl AppState {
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
        self.auto_orbit = false;
        let (focus, home_yaw, pitch, distance, fov_y) = self.scene.home_camera();
        self.rig.fov_y = fov_y;
        let nearest_yaw = home_yaw + ((self.rig.yaw.value - home_yaw) / TAU).round() * TAU;
        self.rig.yaw.set_target(nearest_yaw);
        self.rig.pitch.set_target(pitch);
        self.rig.distance.set_target(distance);
        self.rig.focus.set_target(focus);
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
        let nearest_yaw = target_yaw + ((self.rig.yaw.value - target_yaw) / TAU).round() * TAU;
        self.rig.focus.set_target(focus);
        self.rig.yaw.set_target(nearest_yaw);
        self.rig.pitch.set_target(0.18);
        self.rig.distance.set_target(4.1);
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

    fn clear_hover(&mut self) {
        self.hovered_node = None;
        self.hovered_swatch = None;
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
                    self.focus_swatch(idx);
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

    fn step(&mut self, dt: f32) {
        let dt = dt.clamp(0.0, 0.1);
        self.time += dt;
        if self.auto_orbit {
            self.rig.orbit_by(dt * 0.36, 0.0);
        }
        self.rig.step(dt);
        self.relic.step(dt, self.hovered_node, self.time);
        self.gallery.step(dt, self.hovered_swatch, self.time);
    }

    fn is_moving(&self) -> bool {
        self.auto_orbit
            || !self.rig.yaw.is_settled(1e-4)
            || !self.rig.pitch.is_settled(1e-4)
            || !self.rig.distance.is_settled(1e-4)
            || !self.rig.focus.is_settled(1e-4)
            || self.scene == SceneKind::Materials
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

pub fn view(s: &AppState, _cx: &mut Cx<AppState>) -> El {
    let bg = ui_color(
        match s.scene {
            SceneKind::Relic => RELIC_BG_HEX,
            SceneKind::Materials => MATERIALS_BG_HEX,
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

    // Scene 1 stays 100% sidebar-free; Scene 2 mounts the interactive PBR Material Studio card!
    let middle_area = if s.scene == SceneKind::Materials {
        row()
            .w_full()
            .grow(1.0)
            .center_y()
            .child(el().grow(1.0))
            .child(build_materials_studio_card(s))
    } else {
        el().w_full().grow(1.0)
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
        let camera = state.rig.camera(aspect);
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
                ((rect[2] * scale).round() as u32).clamp(64, 3840),
                ((rect[3] * scale).round() as u32).clamp(64, 2160),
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

fn main() {
    let spec = AppSpec::<AppState> {
        on_key: Some(on_key),
        scenes: &[
            ("sculpture", scene_sculpture),
            ("shattered", scene_shattered),
            ("materials", scene_materials),
            ("materials-custom", scene_materials_custom),
        ],
        ..AppSpec::new(
            "Relic × Rune — Zero-Copy 3D Studio",
            (1408.0, 768.0),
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
}
