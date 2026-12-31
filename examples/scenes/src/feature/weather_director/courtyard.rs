//! Procedural PBR textures and 3D Alpine Sanctuary Courtyard builder for `weather-director`.

use std::f32::consts::{FRAC_PI_2, PI, TAU};

use relic_core::glam::{Quat, Vec3};
use relic_core::math::hash;
use relic_core::{
    BoxGeometry, CapsuleGeometry, ConeGeometry, CylinderGeometry, Mesh, NodeId, PlaneGeometry,
    PointLight, Scene, SphereGeometry, StandardMaterial, Texture2D, TextureFilter, TextureWrap,
    TorusGeometry, Transform,
};

const TEX_SIDE: usize = 256;

/// Handles to dynamic lantern lights and emissive glass cores modulated by ambient sky darkness.
#[derive(Clone, Debug)]
pub(super) struct CourtyardHandles {
    pub lantern_lights: Vec<usize>,
    pub lantern_cores: Vec<NodeId>,
}

fn value_noise(x: f32, y: f32, period: i32, seed: i32) -> f32 {
    let (ix, iy) = (x.floor() as i32, y.floor() as i32);
    let (fx, fy) = (x - x.floor(), y - y.floor());
    let corner = |dx: i32, dy: i32| {
        let cx = (ix + dx).rem_euclid(period);
        let cy = (iy + dy).rem_euclid(period);
        hash(cx + cy * period, seed)
    };
    let (sx, sy) = (fx * fx * (3.0 - 2.0 * fx), fy * fy * (3.0 - 2.0 * fy));
    let top = corner(0, 0) + (corner(1, 0) - corner(0, 0)) * sx;
    let bot = corner(0, 1) + (corner(1, 1) - corner(0, 1)) * sx;
    top + (bot - top) * sy
}

fn fbm2(px: usize, py: usize, base_cells: i32, octaves: u32, seed: i32) -> f32 {
    let (mut sum, mut weight, mut total) = (0.0_f32, 1.0_f32, 0.0_f32);
    for oct in 0..octaves {
        let cells = base_cells << oct;
        let scale = cells as f32 / TEX_SIDE as f32;
        sum += value_noise(
            px as f32 * scale,
            py as f32 * scale,
            cells,
            seed + oct as i32,
        ) * weight;
        total += weight;
        weight *= 0.5;
    }
    sum / total.max(1e-6)
}

fn wrap_tex(tex: Texture2D) -> Texture2D {
    tex.with_wrap(TextureWrap::Repeat)
        .with_filter(TextureFilter::Linear)
        .with_anisotropy(8)
}

fn normal_from_height(height: &[f32], strength: f32) -> Texture2D {
    let n = TEX_SIDE;
    let mut rgba = vec![0_u8; n * n * 4];
    for y in 0..n {
        let (ym, yp) = ((y + n - 1) % n, (y + 1) % n);
        for x in 0..n {
            let (xm, xp) = ((x + n - 1) % n, (x + 1) % n);
            let dx = (height[y * n + xp] - height[y * n + xm]) * strength;
            let dy = (height[yp * n + x] - height[ym * n + x]) * strength;
            let v = Vec3::new(-dx, -dy, 1.0).normalize();
            let i = (y * n + x) * 4;
            rgba[i] = ((v.x * 0.5 + 0.5) * 255.0).round() as u8;
            rgba[i + 1] = ((v.y * 0.5 + 0.5) * 255.0).round() as u8;
            rgba[i + 2] = ((v.z * 0.5 + 0.5) * 255.0).round() as u8;
            rgba[i + 3] = 255;
        }
    }
    wrap_tex(Texture2D::from_linear_rgba8(n as u32, n as u32, rgba))
}

/// Coursed alpine granite cobblestones `(albedo, normal, roughness)` with domed crowns and mortar
/// joints that pool rain puddles and catch snowdrifts.
fn cobblestone_textures() -> (Texture2D, Texture2D, Texture2D) {
    let (rows, cols) = (8_usize, 8_usize);
    let (rh, cw) = (TEX_SIDE / rows, TEX_SIDE / cols);
    let mut albedo = vec![0_u8; TEX_SIDE * TEX_SIDE * 4];
    let mut rough = vec![0_u8; TEX_SIDE * TEX_SIDE * 4];
    let mut height = vec![0.0_f32; TEX_SIDE * TEX_SIDE];

    for y in 0..TEX_SIDE {
        let row = y / rh;
        let stagger = if (row & 1) == 1 { cw / 2 } else { 0 };
        let ly = (y % rh) as f32 + 0.5;
        for x in 0..TEX_SIDE {
            let sx = (x + stagger) % TEX_SIDE;
            let col = sx / cw;
            let lx = (sx % cw) as f32 + 0.5;
            let id = (row * cols + col) as i32;

            let dx = (lx / cw as f32 - 0.5) * 2.0;
            let dy = (ly / rh as f32 - 0.5) * 2.0;
            let edge_dist = 1.0 - (dx * dx * 0.85 + dy * dy * 0.95).sqrt();
            let grain = fbm2(x, y, 16, 3, 37);
            let crown = (edge_dist * 2.4).clamp(0.0, 1.0);
            let h = if crown <= 0.05 {
                0.08 + grain * 0.04
            } else {
                0.12 + crown.sqrt() * 0.62 + (grain - 0.5) * 0.16
            };
            height[y * TEX_SIDE + x] = h;

            let tone = 0.78 + hash(id, 19) * 0.34;
            let warm_bias = hash(id, 53) * 14.0;
            let stone = [
                (106.0 + warm_bias) * tone * (0.86 + grain * 0.28),
                (104.0 + warm_bias * 0.6) * tone * (0.86 + grain * 0.28),
                (108.0 - warm_bias * 0.3) * tone * (0.86 + grain * 0.28),
            ];
            let mortar = [38.0, 40.0, 46.0];
            let t = ((crown - 0.05) * 3.4).clamp(0.0, 1.0);
            let i = (y * TEX_SIDE + x) * 4;
            for c in 0..3 {
                albedo[i + c] = (mortar[c] + (stone[c] - mortar[c]) * t).clamp(0.0, 255.0) as u8;
            }
            albedo[i + 3] = 255;

            let r_val = (0.44 + (1.0 - t) * 0.42 + grain * 0.18).clamp(0.28, 0.95);
            let rb = (r_val * 255.0).round() as u8;
            rough[i..i + 4].copy_from_slice(&[255, rb, 255, 255]);
        }
    }

    (
        wrap_tex(Texture2D::from_rgba8(
            TEX_SIDE as u32,
            TEX_SIDE as u32,
            albedo,
        )),
        normal_from_height(&height, 5.2),
        wrap_tex(Texture2D::from_linear_rgba8(
            TEX_SIDE as u32,
            TEX_SIDE as u32,
            rough,
        )),
    )
}

/// Polished dark-slate sanctuary flagstones `(albedo, normal, roughness)` framing the hero bronze
/// statue plinth so sky, sun, moon, and warm lantern reflections gleam across the courtyard.
fn reflective_flagstone_textures() -> (Texture2D, Texture2D, Texture2D) {
    let tile = TEX_SIDE / 4;
    let mut albedo = vec![0_u8; TEX_SIDE * TEX_SIDE * 4];
    let mut rough = vec![0_u8; TEX_SIDE * TEX_SIDE * 4];
    let mut height = vec![0.0_f32; TEX_SIDE * TEX_SIDE];

    for y in 0..TEX_SIDE {
        let row = y / tile;
        let stagger = if (row & 1) == 1 { tile / 2 } else { 0 };
        let ly = (y % tile) as f32 + 0.5;
        for x in 0..TEX_SIDE {
            let sx = (x + stagger) % TEX_SIDE;
            let col = sx / tile;
            let lx = (sx % tile) as f32 + 0.5;
            let seam = lx.min(tile as f32 - lx).min(ly.min(tile as f32 - ly)) - 1.8;
            let id = (row * 4 + col) as i32;
            let vein = fbm2(x, y, 8, 3, 113);
            let bevel = (seam / 3.2).clamp(0.0, 1.0);
            height[y * TEX_SIDE + x] = 0.10 + bevel * (0.65 + vein * 0.20);

            let tone = 0.84 + hash(id, 71) * 0.26;
            let slate = [72.0, 78.0, 90.0].map(|c| c * tone * (0.88 + vein * 0.24));
            let grout = [30.0, 33.0, 39.0];
            let i = (y * TEX_SIDE + x) * 4;
            for c in 0..3 {
                albedo[i + c] = (grout[c] + (slate[c] - grout[c]) * bevel).clamp(0.0, 255.0) as u8;
            }
            albedo[i + 3] = 255;

            let r_val = (0.24 + (1.0 - bevel) * 0.52 + vein * 0.14).clamp(0.18, 0.90);
            let rb = (r_val * 255.0).round() as u8;
            rough[i..i + 4].copy_from_slice(&[255, rb, 255, 255]);
        }
    }

    (
        wrap_tex(Texture2D::from_rgba8(
            TEX_SIDE as u32,
            TEX_SIDE as u32,
            albedo,
        )),
        normal_from_height(&height, 3.8),
        wrap_tex(Texture2D::from_linear_rgba8(
            TEX_SIDE as u32,
            TEX_SIDE as u32,
            rough,
        )),
    )
}

/// Carved warm alpine limestone ashlar `(albedo, normal)` for colonnades, arches, and pedestals.
fn limestone_ashlar_textures() -> (Texture2D, Texture2D) {
    let (course_h, block_w) = (TEX_SIDE / 8, TEX_SIDE / 4);
    let mut albedo = vec![0_u8; TEX_SIDE * TEX_SIDE * 4];
    let mut height = vec![0.0_f32; TEX_SIDE * TEX_SIDE];

    for y in 0..TEX_SIDE {
        let row = y / course_h;
        let stagger = if (row & 1) == 1 { block_w / 2 } else { 0 };
        let ly = (y % course_h) as f32 + 0.5;
        let strata = ((y as f32 / TEX_SIDE as f32) * TAU * 3.0).sin() * 0.5 + 0.5;
        for x in 0..TEX_SIDE {
            let sx = (x + stagger) % TEX_SIDE;
            let col = sx / block_w;
            let lx = (sx % block_w) as f32 + 0.5;
            let edge = lx
                .min(block_w as f32 - lx)
                .min(ly.min(course_h as f32 - ly))
                - 1.5;
            let edge_t = (edge / 3.0).clamp(0.0, 1.0);
            let grain = fbm2(x, y, 12, 3, 157);
            height[y * TEX_SIDE + x] = 0.14 + edge_t * (0.58 + grain * 0.26);

            let tone = 0.86 + hash((row * 4 + col) as i32, 89) * 0.22;
            let stone = [
                (166.0 + strata * 14.0) * tone * (0.88 + grain * 0.22),
                (156.0 + strata * 11.0) * tone * (0.88 + grain * 0.22),
                (142.0 + strata * 8.0) * tone * (0.88 + grain * 0.22),
            ];
            let mortar = [72.0, 69.0, 65.0];
            let i = (y * TEX_SIDE + x) * 4;
            for c in 0..3 {
                albedo[i + c] =
                    (mortar[c] + (stone[c] - mortar[c]) * edge_t).clamp(0.0, 255.0) as u8;
            }
            albedo[i + 3] = 255;
        }
    }

    (
        wrap_tex(Texture2D::from_rgba8(
            TEX_SIDE as u32,
            TEX_SIDE as u32,
            albedo,
        )),
        normal_from_height(&height, 4.0),
    )
}

/// Evergreen alpine pine needle foliage `(albedo, normal)` for multi-tier wind-swaying conifers.
fn pine_foliage_textures() -> (Texture2D, Texture2D) {
    let mut albedo = vec![0_u8; TEX_SIDE * TEX_SIDE * 4];
    let mut height = vec![0.0_f32; TEX_SIDE * TEX_SIDE];

    for y in 0..TEX_SIDE {
        for x in 0..TEX_SIDE {
            let tuft = fbm2(x, y, 16, 3, 211);
            let needle = fbm2(x, y, 48, 2, 251);
            let h = (0.25 + tuft * 0.48 + needle * 0.27).clamp(0.0, 1.0);
            height[y * TEX_SIDE + x] = h;
            let shade = 0.62 + h * 0.58;
            let i = (y * TEX_SIDE + x) * 4;
            albedo[i] = (34.0 * shade).clamp(0.0, 255.0) as u8;
            albedo[i + 1] = (74.0 * shade).clamp(0.0, 255.0) as u8;
            albedo[i + 2] = (46.0 * shade).clamp(0.0, 255.0) as u8;
            albedo[i + 3] = 255;
        }
    }

    (
        wrap_tex(Texture2D::from_rgba8(
            TEX_SIDE as u32,
            TEX_SIDE as u32,
            albedo,
        )),
        normal_from_height(&height, 4.6),
    )
}

/// Natural craggy alpine granite rock `(albedo, normal)` for distant peaks, valley floor, and
/// chiseled cornice trim (free of brick mortar lines).
fn alpine_granite_textures() -> (Texture2D, Texture2D) {
    let mut albedo = vec![0_u8; TEX_SIDE * TEX_SIDE * 4];
    let mut height = vec![0.0_f32; TEX_SIDE * TEX_SIDE];

    for y in 0..TEX_SIDE {
        for x in 0..TEX_SIDE {
            let ridge = fbm2(x, y, 6, 4, 281);
            let crag = fbm2((x + y / 2) % TEX_SIDE, y, 18, 3, 313);
            let grit = fbm2(x, y, 42, 2, 347);
            let strata =
                (((y as f32 * 1.4 + x as f32 * 0.45) / TEX_SIDE as f32) * TAU * 4.0).sin() * 0.08;
            let h = (0.18 + ridge * 0.46 + crag * 0.24 + grit * 0.12 + strata).clamp(0.0, 1.0);
            height[y * TEX_SIDE + x] = h;

            let shade = 0.62 + h * 0.56;
            let i = (y * TEX_SIDE + x) * 4;
            albedo[i] = (88.0 * shade).clamp(0.0, 255.0) as u8;
            albedo[i + 1] = (92.0 * shade).clamp(0.0, 255.0) as u8;
            albedo[i + 2] = (102.0 * shade).clamp(0.0, 255.0) as u8;
            albedo[i + 3] = 255;
        }
    }

    (
        wrap_tex(Texture2D::from_rgba8(
            TEX_SIDE as u32,
            TEX_SIDE as u32,
            albedo,
        )),
        normal_from_height(&height, 4.4),
    )
}

/// Populates the Alpine Sanctuary Courtyard into `scene` and returns dynamic lantern handles.
pub(super) fn build_alpine_courtyard(scene: &mut Scene) -> CourtyardHandles {
    let (cob_alb, cob_nrm, cob_rgh) = cobblestone_textures();
    let (cob_alb_id, cob_nrm_id, cob_rgh_id) = (
        scene.add_texture(cob_alb),
        scene.add_texture(cob_nrm),
        scene.add_texture(cob_rgh),
    );

    let (flg_alb, flg_nrm, flg_rgh) = reflective_flagstone_textures();
    let (flg_alb_id, flg_nrm_id, flg_rgh_id) = (
        scene.add_texture(flg_alb),
        scene.add_texture(flg_nrm),
        scene.add_texture(flg_rgh),
    );

    let (ash_alb, ash_nrm) = limestone_ashlar_textures();
    let (ash_alb_id, ash_nrm_id) = (scene.add_texture(ash_alb), scene.add_texture(ash_nrm));

    let (gran_alb, gran_nrm) = alpine_granite_textures();
    let (gran_alb_id, gran_nrm_id) = (scene.add_texture(gran_alb), scene.add_texture(gran_nrm));

    let (pine_alb, pine_nrm) = pine_foliage_textures();
    let (pine_alb_id, pine_nrm_id) = (scene.add_texture(pine_alb), scene.add_texture(pine_nrm));

    let cobble_mat = StandardMaterial::new([1.0; 3], 0.02, 0.72)
        .with_albedo_map(cob_alb_id)
        .with_normal_map(cob_nrm_id)
        .with_normal_scale(1.15)
        .with_roughness_map(cob_rgh_id)
        .with_uv_scale(9.0, 11.0)
        .with_rim(0.0);

    let flagstone_mat = StandardMaterial::new([1.0; 3], 0.05, 0.34)
        .with_albedo_map(flg_alb_id)
        .with_normal_map(flg_nrm_id)
        .with_normal_scale(0.85)
        .with_roughness_map(flg_rgh_id)
        .with_uv_scale(3.2, 3.8)
        .with_rim(0.0);

    let limestone_mat = StandardMaterial::new([0.96, 0.94, 0.90], 0.02, 0.78)
        .with_albedo_map(ash_alb_id)
        .with_normal_map(ash_nrm_id)
        .with_normal_scale(0.95)
        .with_uv_scale(1.6, 2.0)
        .with_rim(0.0);

    let trim_mat = StandardMaterial::dielectric_hex(0xb5aea2, 0.66)
        .with_normal_map(gran_nrm_id)
        .with_normal_scale(0.45)
        .with_uv_scale(2.5, 1.5)
        .with_rim(0.0);

    let mountain_rock_mat = StandardMaterial::new([0.74, 0.77, 0.84], 0.02, 0.90)
        .with_albedo_map(gran_alb_id)
        .with_normal_map(gran_nrm_id)
        .with_normal_scale(1.25)
        .with_uv_scale(5.5, 5.5)
        .with_rim(0.0);

    let bronze_mat = StandardMaterial::metal_hex(0xb67a3e, 0.23).with_rim(0.18);
    let dark_bronze_mat = StandardMaterial::metal_hex(0x5c4228, 0.34).with_rim(0.12);
    let iron_mat = StandardMaterial::metal_hex(0x20242b, 0.38).with_rim(0.05);
    let bark_mat = StandardMaterial::dielectric_hex(0x4a3525, 0.92).with_rim(0.0);

    let pine_base = StandardMaterial::new([1.0; 3], 0.0, 0.80)
        .with_albedo_map(pine_alb_id)
        .with_normal_map(pine_nrm_id)
        .with_normal_scale(1.0)
        .with_uv_scale(2.4, 2.4)
        .with_rim(0.08);
    #[cfg(feature = "foliage-wind")]
    let pine_mat = pine_base.with_wind_sway(0.36);
    #[cfg(not(feature = "foliage-wind"))]
    let pine_mat = pine_base;

    let lantern_core_mat = StandardMaterial::emissive_hex(0xffa43c, 3.6);

    // 1. Wide alpine valley ground skirt, cobblestone plaza & polished reflective flagstones.
    scene.add_mesh(
        Mesh::new(
            PlaneGeometry::new(180.0, 160.0),
            mountain_rock_mat.with_uv_scale(24.0, 22.0),
        )
        .with_name("AlpineValleySkirt")
        .with_xyz(0.0, -0.06, -34.0),
    );
    scene.add_mesh(
        Mesh::new(PlaneGeometry::new(38.0, 46.0), cobble_mat)
            .with_name("CobblestonePlaza")
            .with_xyz(0.0, 0.0, -7.0),
    );
    scene.add_mesh(
        Mesh::new(BoxGeometry::new(7.4, 0.08, 9.2), trim_mat)
            .with_name("FlagstoneCurb")
            .with_xyz(0.0, 0.04, -2.8),
    );
    scene.add_mesh(
        Mesh::new(BoxGeometry::new(6.9, 0.09, 8.7), flagstone_mat)
            .with_name("ReflectiveFlagstones")
            .with_xyz(0.0, 0.055, -2.8),
    );

    // 2. Twin 4-bay vaulted stone colonnades (`x = ±4.85 m`) + wall lanterns.
    let mut handles = CourtyardHandles {
        lantern_lights: Vec::new(),
        lantern_cores: Vec::new(),
    };
    let col_zs = [2.4_f32, -0.8, -4.0, -7.2];
    for side in [-1.0_f32, 1.0_f32] {
        let x = side * 4.85;
        for (i, &z) in col_zs.iter().enumerate() {
            scene.add_mesh(
                Mesh::new(BoxGeometry::new(0.86, 0.36, 0.86), trim_mat)
                    .with_name(format!("ColBase_{side}_{i}"))
                    .with_xyz(x, 0.18, z),
            );
            scene.add_mesh(
                Mesh::new(CylinderGeometry::new(0.28, 0.33, 3.55, 20), limestone_mat)
                    .with_name(format!("ColShaft_{side}_{i}"))
                    .with_xyz(x, 2.13, z),
            );
            scene.add_mesh(
                Mesh::new(BoxGeometry::new(0.82, 0.28, 0.82), trim_mat)
                    .with_name(format!("ColCap_{side}_{i}"))
                    .with_xyz(x, 4.04, z),
            );
        }

        for bay in 0..3 {
            let z_mid = (col_zs[bay] + col_zs[bay + 1]) * 0.5;
            let radius = 1.32_f32;
            let segs = 7_usize;
            for s in 0..segs {
                let t = (s as f32 + 0.5) / segs as f32;
                let ang = t * PI;
                let az = z_mid - ang.cos() * radius;
                let ay = 3.38 + ang.sin() * radius * 0.72;
                let rot = Quat::from_rotation_x(ang - FRAC_PI_2);
                scene.add_mesh(
                    Mesh::new(BoxGeometry::new(0.52, 0.38, 0.60), limestone_mat)
                        .with_position(Vec3::new(x, ay, az))
                        .with_rotation(rot),
                );
            }
            // Low carved stone balustrade wall between outer colonnade piers.
            scene.add_mesh(
                Mesh::new(BoxGeometry::new(0.42, 0.68, 2.35), limestone_mat).with_xyz(
                    x + side * 0.65,
                    0.34,
                    z_mid,
                ),
            );
            scene.add_mesh(
                Mesh::new(BoxGeometry::new(0.56, 0.12, 2.45), trim_mat).with_xyz(
                    x + side * 0.65,
                    0.74,
                    z_mid,
                ),
            );
        }

        // Entablature cornice & narrow colonnade roof ledge (collects crisp snow bands in blizzards).
        scene.add_mesh(
            Mesh::new(BoxGeometry::new(0.92, 0.44, 10.9), trim_mat).with_xyz(x, 4.40, -2.4),
        );
        scene.add_mesh(
            Mesh::new(BoxGeometry::new(1.55, 0.20, 11.2), trim_mat).with_xyz(
                x + side * 0.25,
                4.72,
                -2.4,
            ),
        );

        // Two wrought-iron wall lanterns per colonnade.
        for &lz in &[-0.8_f32, -4.0_f32] {
            let inward = -side;
            let lx = x + inward * 0.56;
            let ly = 2.75;
            scene.add_mesh(
                Mesh::new(BoxGeometry::new(0.48, 0.06, 0.06), iron_mat).with_xyz(
                    x + inward * 0.36,
                    ly + 0.24,
                    lz,
                ),
            );
            scene.add_mesh(
                Mesh::new(CylinderGeometry::new(0.19, 0.19, 0.08, 6), iron_mat).with_xyz(
                    lx,
                    ly + 0.17,
                    lz,
                ),
            );
            let core = scene.add_mesh(
                Mesh::new(CylinderGeometry::new(0.12, 0.12, 0.28, 6), lantern_core_mat)
                    .with_xyz(lx, ly, lz)
                    .with_cast_shadow(false),
            );
            scene.add_mesh(
                Mesh::new(CylinderGeometry::new(0.17, 0.17, 0.08, 6), iron_mat).with_xyz(
                    lx,
                    ly - 0.17,
                    lz,
                ),
            );
            let light = scene.add_point_light(PointLight::new(
                Vec3::new(lx + inward * 0.14, ly - 0.03, lz),
                0xffa244,
                2.4,
                11.0,
            ));
            handles.lantern_cores.push(core);
            handles.lantern_lights.push(light);
        }
    }

    // 3. Grand rear alpine sanctuary portal archway (`z = -8.8 m`).
    for side in [-1.0_f32, 1.0_f32] {
        scene.add_mesh(
            Mesh::new(BoxGeometry::new(2.6, 4.45, 0.92), limestone_mat).with_xyz(
                side * 3.55,
                2.225,
                -8.8,
            ),
        );
    }
    scene.add_mesh(
        Mesh::new(BoxGeometry::new(10.4, 0.62, 1.12), trim_mat).with_xyz(0.0, 4.76, -8.8),
    );
    let portal_segs = 11_usize;
    for s in 0..portal_segs {
        let t = (s as f32 + 0.5) / portal_segs as f32;
        let ang = t * PI;
        let ax = -ang.cos() * 2.15;
        let ay = 2.95 + ang.sin() * 1.52;
        let rot = Quat::from_rotation_z(FRAC_PI_2 - ang);
        scene.add_mesh(
            Mesh::new(BoxGeometry::new(0.70, 0.44, 0.98), trim_mat)
                .with_position(Vec3::new(ax, ay, -8.8))
                .with_rotation(rot),
        );
    }

    // 4. Hero Bronze Armillary Guardian Statue on stepped octagonal pedestal + flanking sentinels.
    let pz = -2.8_f32;
    scene.add_mesh(
        Mesh::new(CylinderGeometry::new(1.48, 1.58, 0.24, 8), trim_mat).with_xyz(0.0, 0.20, pz),
    );
    scene.add_mesh(
        Mesh::new(
            CylinderGeometry::new(1.08, 1.16, 0.78, 8),
            limestone_mat.with_uv_scale(2.4, 0.55),
        )
        .with_xyz(0.0, 0.71, pz),
    );
    scene.add_mesh(
        Mesh::new(CylinderGeometry::new(1.18, 1.12, 0.16, 8), trim_mat).with_xyz(0.0, 1.18, pz),
    );
    scene.add_mesh(
        Mesh::new(CylinderGeometry::new(0.62, 0.70, 0.14, 16), dark_bronze_mat)
            .with_xyz(0.0, 1.33, pz),
    );
    // Classical draped bronze guardian figure holding celestial armillary rings aloft.
    scene
        .add_mesh(Mesh::new(ConeGeometry::new(0.46, 0.96, 20), bronze_mat).with_xyz(0.0, 1.86, pz));
    scene.add_mesh(
        Mesh::new(CapsuleGeometry::new(0.24, 0.46, 12, 20), bronze_mat).with_xyz(0.0, 2.38, pz),
    );
    scene.add_mesh(
        Mesh::new(TorusGeometry::new(0.28, 0.07, 14, 28), dark_bronze_mat).with_transform(
            Transform::from_xyz(0.0, 2.58, pz).with_rotation(Quat::from_rotation_x(1.42)),
        ),
    );
    scene.add_mesh(Mesh::new(SphereGeometry::new(0.17, 20), bronze_mat).with_xyz(0.0, 2.84, pz));
    for sign in [-1.0_f32, 1.0_f32] {
        scene.add_mesh(
            Mesh::new(CapsuleGeometry::new(0.075, 0.56, 10, 16), bronze_mat).with_transform(
                Transform::from_xyz(sign * 0.34, 2.88, pz)
                    .with_rotation(Quat::from_rotation_z(-sign * 0.46)),
            ),
        );
    }
    // Celestial Armillary Sphere held overhead (`y = 3.52 m`).
    let arm_y = 3.52_f32;
    for (r, tube, rx, rz, mat) in [
        (0.56, 0.045, 0.35, 0.20, bronze_mat),
        (0.48, 0.038, 1.15, -0.45, dark_bronze_mat),
        (0.40, 0.032, -0.55, 0.95, bronze_mat),
    ] {
        scene.add_mesh(
            Mesh::new(TorusGeometry::new(r, tube, 16, 40), mat).with_transform(
                Transform::from_xyz(0.0, arm_y, pz)
                    .with_rotation(Quat::from_rotation_x(rx) * Quat::from_rotation_z(rz)),
            ),
        );
    }
    scene.add_mesh(Mesh::new(SphereGeometry::new(0.13, 20), bronze_mat).with_xyz(0.0, arm_y, pz));

    // Flanking bronze sentinel urns / statuettes & bollard lanterns.
    for sign in [-1.0_f32, 1.0_f32] {
        let sx = sign * 2.35;
        let sz = -5.85;
        scene.add_mesh(
            Mesh::new(BoxGeometry::new(0.68, 0.72, 0.68), limestone_mat).with_xyz(sx, 0.40, sz),
        );
        scene.add_mesh(
            Mesh::new(BoxGeometry::new(0.76, 0.12, 0.76), trim_mat).with_xyz(sx, 0.82, sz),
        );
        scene.add_mesh(
            Mesh::new(CylinderGeometry::new(0.24, 0.15, 0.44, 16), bronze_mat)
                .with_xyz(sx, 1.10, sz),
        );
        scene.add_mesh(Mesh::new(SphereGeometry::new(0.22, 18), bronze_mat).with_xyz(sx, 1.40, sz));
        scene.add_mesh(
            Mesh::new(TorusGeometry::new(0.24, 0.04, 12, 24), dark_bronze_mat)
                .with_xyz(sx, 1.40, sz),
        );

        // Low courtyard bollard lanterns beside the reflective flagstone apron.
        let bx = sign * 2.65;
        let bz = -0.35;
        scene.add_mesh(
            Mesh::new(BoxGeometry::new(0.30, 0.68, 0.30), trim_mat).with_xyz(bx, 0.34, bz),
        );
        let core = scene.add_mesh(
            Mesh::new(CylinderGeometry::new(0.11, 0.11, 0.24, 6), lantern_core_mat)
                .with_xyz(bx, 0.80, bz)
                .with_cast_shadow(false),
        );
        scene.add_mesh(
            Mesh::new(CylinderGeometry::new(0.18, 0.18, 0.08, 6), iron_mat).with_xyz(bx, 0.96, bz),
        );
        let light =
            scene.add_point_light(PointLight::new(Vec3::new(bx, 0.84, bz), 0xff9c38, 2.0, 8.5));
        handles.lantern_cores.push(core);
        handles.lantern_lights.push(light);
    }

    // 5. Multi-tier alpine pine grove (`10` trees flanking the colonnades & rear mountain vista).
    let pines: [([f32; 3], f32); 10] = [
        ([-7.2, 0.0, 1.4], 1.12),
        ([-7.8, 0.0, -3.2], 1.28),
        ([-6.9, 0.0, -7.8], 1.05),
        ([-5.6, 0.0, -11.6], 1.35),
        ([-2.6, 0.0, -13.2], 1.18),
        ([7.1, 0.0, 1.1], 1.08),
        ([7.9, 0.0, -3.6], 1.24),
        ([6.8, 0.0, -8.1], 1.15),
        ([5.4, 0.0, -11.8], 1.32),
        ([2.8, 0.0, -13.6], 1.10),
    ];
    for (idx, ([px, py, pz], scale)) in pines.into_iter().enumerate() {
        let trunk_h = 1.65 * scale;
        scene.add_mesh(
            Mesh::new(
                CylinderGeometry::new(0.13 * scale, 0.21 * scale, trunk_h, 10),
                bark_mat,
            )
            .with_name(format!("PineTrunk_{idx}"))
            .with_xyz(px, py + trunk_h * 0.5, pz),
        );
        for tier in 0..4 {
            let tf = tier as f32;
            let cone_r = (1.42 - tf * 0.26) * scale;
            let cone_h = (1.55 - tf * 0.18) * scale;
            let base_y = py + (1.15 + tf * 0.88) * scale;
            let yaw = idx as f32 * 0.9 + tf * 0.55;
            scene.add_mesh(
                Mesh::new(ConeGeometry::new(cone_r, cone_h, 9), pine_mat)
                    .with_name(format!("PineBough_{idx}_{tier}"))
                    .with_transform(
                        Transform::from_xyz(px, base_y + cone_h * 0.5, pz)
                            .with_rotation(Quat::from_rotation_y(yaw)),
                    ),
            );
        }
    }

    // 6. Distant craggy alpine mountain massifs & ridges framing the valley horizon.
    let peaks: [([f32; 3], f32, f32, f32, u32); 10] = [
        ([-22.0, -1.0, -28.0], 11.5, 13.5, 0.35, 9),
        ([-13.5, -1.0, -31.0], 9.0, 11.2, 1.10, 8),
        ([-8.5, -1.2, -37.0], 13.0, 18.2, 0.82, 9),
        ([1.8, -1.5, -43.0], 14.8, 20.5, 0.18, 9),
        ([9.2, -1.2, -38.0], 11.0, 14.8, 0.64, 8),
        ([14.5, -1.2, -35.0], 12.2, 16.8, 1.05, 9),
        ([23.0, -1.0, -27.0], 11.0, 13.2, 0.58, 9),
        ([-31.0, -1.5, -42.0], 16.0, 19.0, 0.44, 9),
        ([31.0, -1.5, -44.0], 16.5, 18.5, 0.91, 9),
        ([-1.5, -2.0, -56.0], 26.0, 23.0, 0.72, 10),
    ];
    for (idx, ([mx, my, mz], radius, height, yaw, segs)) in peaks.into_iter().enumerate() {
        scene.add_mesh(
            Mesh::new(ConeGeometry::new(radius, height, segs), mountain_rock_mat)
                .with_name(format!("AlpinePeak_{idx}"))
                .with_transform(
                    Transform::from_xyz(mx, my + height * 0.5, mz)
                        .with_rotation(Quat::from_rotation_y(yaw)),
                ),
        );
    }

    handles
}
