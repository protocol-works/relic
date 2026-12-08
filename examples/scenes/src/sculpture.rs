//! Poster-accurate 492-ingot 3D beveled liquid-gold **`RELIC`** voxel sculpture with hover glint,
//! 24-cube click-to-shatter blast, neighbor spring shockwave, `4.6s` auto-rebuild, and static
//! `--pulse` hero blast.

use std::f32::consts::TAU;

use relic_core::color::{hex_rgb, mix_rgb, srgb_to_linear};
use relic_core::glam::{Quat, Vec3};
use relic_core::math::{clamp01, ease_out_cubic, hash};
use relic_core::{
    Aabb, AmbientLight, Collider, DirectionalLight, Geometry, Mesh, MeshData, NodeId, Ray,
    Raycaster, Scene, StandardMaterial, Transform, Vertex,
};
use relic_physics::SpringValue;

/// Pure obsidian background color (`#000000`) for the `RELIC` sculpture.
pub const RELIC_BG_HEX: u32 = 0x000000;
/// World pitch between adjacent voxel centers in the `RELIC` sculpture.
pub const RELIC_CELL: f32 = 0.38;
/// Individual beveled gold ingot scale (`< 1.0` leaves razor-sharp `#000000` crevices between tiles).
pub const TILE_FILL: f32 = 0.925;
/// Extruded Z-depth layers (`z = 0, -1, -2` -> 3 cubes deep, 492 beveled gold cubes total).
pub const DEPTH_LAYERS: usize = 3;
/// Spacing in voxel columns between adjacent letters.
pub const LETTER_GAP_COLS: f32 = 0.88;
/// Number of nearest intact gold cubes blasted loose by a single click (~8 XY cells × 3 Z layers).
pub const SHATTER_BITE: usize = 24;
/// Seconds before a shattered cube automatically begins spiraling home if `[R]` wasn't pressed yet.
pub const AUTO_REBUILD_AFTER: f32 = 4.6;
/// Duration of one cube's spiral-home flight during rebuild.
pub const REBUILD_FLIGHT_SECS: f32 = 0.68;
/// Left-to-right stagger across the word during `[R]` rebuild.
pub const REBUILD_SWEEP_SECS: f32 = 0.55;

/// Poster-accurate 10-row chunky sans-serif `R E L I C` voxel letterforms (`164` cells × `3` layers = `492` ingots).
pub const POSTER_GLYPHS: [(char, &[&str]); 5] = [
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
pub fn liquid_gold_cube_geometry() -> Geometry {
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
                let dir = (p_box - core).normalize_or(out);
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

/// One beveled liquid-gold ingot in [`RelicSculpture`].
#[derive(Clone, Debug)]
pub struct GoldTile {
    /// Scene-graph mesh node.
    pub node: NodeId,
    /// Rest world-space position inside the `RELIC` word.
    pub home_pos: Vec3,
    /// Rest micro-faceted orientation.
    pub home_rot: Quat,
    /// Normalized `[0, 1]` horizontal coordinate across the word for left-to-right sweeps.
    pub along_x: f32,
    /// Depth-AO-shaded linear RGB gold base color.
    pub base_color: [f32; 3],
    /// Rest PBR roughness.
    pub base_roughness: f32,
    /// Deterministic per-tile hash seed.
    pub seed: i32,
    shock: SpringValue,
    motion: TileMotion,
}

impl GoldTile {
    /// Returns `true` when this tile sits in its intact letter slot (not shattered or mid-rebuild).
    pub const fn is_intact(&self) -> bool {
        matches!(self.motion, TileMotion::Intact)
    }

    /// Returns `true` when this tile is intact and its shockwave spring has settled.
    pub fn is_settled(&self) -> bool {
        self.is_intact() && self.shock.is_settled(1e-3)
    }

    /// Current world-space position of this gold ingot.
    pub fn current_pos(&self) -> Vec3 {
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

/// Interactive 492-ingot 3D beveled liquid-gold `RELIC` sculpture shared by `hero`, `demo`, and `rune-embed`.
pub struct RelicSculpture {
    /// Underlying Relic [`Scene`] containing the `"relic-word"` hierarchy and lights.
    pub scene: Scene,
    tiles: Vec<GoldTile>,
    node_to_tile: Vec<Option<usize>>,
}

impl Default for RelicSculpture {
    fn default() -> Self {
        Self::new()
    }
}

impl RelicSculpture {
    /// Constructs the 492-ingot 3D beveled liquid-gold `RELIC` sculpture in `#000000` obsidian space.
    pub fn new() -> Self {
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

    /// Slice of all 492 gold tiles.
    pub fn tiles(&self) -> &[GoldTile] {
        &self.tiles
    }

    /// Total number of gold tiles (`492`).
    pub fn tile_count(&self) -> usize {
        self.tiles.len()
    }

    /// Maps a [`NodeId`] back to its tile index in [`Self::tiles`].
    pub fn tile_for_node(&self, node: NodeId) -> Option<usize> {
        self.node_to_tile.get(node.index()).copied().flatten()
    }

    /// Number of tiles currently sitting intact in their letter slots.
    pub fn intact_count(&self) -> usize {
        self.tiles.iter().filter(|t| t.is_intact()).count()
    }

    /// Returns `true` if any tile is shattered or mid-rebuild.
    pub fn any_shattered(&self) -> bool {
        self.tiles.iter().any(|t| !t.is_intact())
    }

    /// Returns `true` if any tile is flying, rebuilding, or still oscillating from a shockwave.
    pub fn is_animating(&self) -> bool {
        self.tiles.iter().any(|t| !t.is_settled())
    }

    /// Blasts loose `hit_idx` plus its nearest `bite - 1` intact neighbors across all 3 Z layers,
    /// sending an elastic shockwave across nearby intact tiles.
    pub fn shatter_around(&mut self, hit_idx: usize, impact_point: Vec3, bite: usize) -> usize {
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

    /// Detonates every remaining intact gold tile outward from the sculpture center (`[X]`).
    pub fn shatter_all(&mut self) -> usize {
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
    ///
    /// If every tile is already intact, sends a gleaming left-to-right spring ripple across `RELIC`.
    pub fn trigger_spiral_rebuild(&mut self) -> usize {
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

    /// Applies the static poster `--pulse` 3D blast and neighboring underdamped [`SpringValue`]
    /// shockwave around `Vec3::new(2.8, 0.4, 0.0)` (shared with `examples/hero --pulse`).
    pub fn apply_hero_pulse(&mut self) {
        let blast_origin = Vec3::new(2.8, 0.4, 0.0);
        for tile in &mut self.tiles {
            let h1 = hash(tile.seed, 3);
            let h2 = hash(tile.seed, 7);
            let h3 = hash(tile.seed, 11);
            let dist = tile.home_pos.distance(blast_origin);

            let mut pos = tile.home_pos;
            let mut rot = tile.home_rot;
            let mut emissive = 0.0_f32;

            if dist < 1.35 {
                let dt = 0.32;
                let dir = (tile.home_pos - blast_origin + Vec3::new(0.0, 0.25, 0.65))
                    .normalize_or(Vec3::Z);
                let speed = 3.8 + 2.6 * h1;
                pos += dir * (speed * dt) + Vec3::Y * (-0.5 * 9.4 * dt * dt);
                let axis = Vec3::new(h1 - 0.3, h2 + 0.2, h3 - 0.4).normalize_or(Vec3::Y);
                rot = Quat::from_axis_angle(axis, (6.0 + 7.0 * h2) * dt) * rot;
                emissive = 0.22;
            } else if dist < 2.9 {
                let mut spring = SpringValue::underdamped(0.0, 175.0, 0.34);
                spring.impulse(6.8 * (1.0 - (dist - 1.35) / 1.55).powi(2));
                for _ in 0..14 {
                    spring.step(1.0 / 60.0);
                }
                pos.z += spring.value * 0.24;
                rot = Quat::from_rotation_y(spring.value * 0.22) * rot;
                emissive = (spring.value.abs() * 0.35).min(0.45);
            }

            if let Some(tf) = self.scene.transform_mut(tile.node) {
                tf.position = pos;
                tf.rotation = rot;
            }
            if let Some(mat) = self.scene.material_mut(tile.node) {
                mat.emissive = emissive;
            }
        }
    }

    /// Advances shatter physics, `4.6s` auto-rebuild, spring shockwaves, and hover glint by `dt` seconds.
    pub fn step(&mut self, dt: f32, hovered_node: Option<NodeId>, time: f32) {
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

    /// Raycasts only currently **intact** gold tiles so flying debris never blocks clicks on `RELIC`.
    pub fn pick_intact(&self, ray: &Ray) -> Option<(usize, Vec3)> {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sculpture_builds_492_ingots_shatters_and_auto_or_manually_rebuilds() {
        let mut sculpture = RelicSculpture::new();
        assert_eq!(sculpture.tile_count(), 492);
        assert_eq!(sculpture.intact_count(), 492);

        let impact = sculpture.tiles()[0].home_pos;
        let taken = sculpture.shatter_around(0, impact, SHATTER_BITE);
        assert_eq!(taken, SHATTER_BITE);
        assert_eq!(sculpture.intact_count(), 492 - SHATTER_BITE);

        // Advance past AUTO_REBUILD_AFTER + REBUILD_FLIGHT_SECS to confirm automatic regrow.
        for _ in 0..340 {
            sculpture.step(1.0 / 60.0, None, 1.0);
        }
        assert_eq!(sculpture.intact_count(), 492);

        assert_eq!(sculpture.shatter_all(), 492);
        assert_eq!(sculpture.intact_count(), 0);
        assert_eq!(sculpture.trigger_spiral_rebuild(), 492);
        for _ in 0..100 {
            sculpture.step(1.0 / 60.0, None, 2.0);
        }
        assert_eq!(sculpture.intact_count(), 492);
    }
}
