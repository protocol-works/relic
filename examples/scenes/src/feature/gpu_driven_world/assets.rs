//! Memoized procedural architectural stone, marble, mosaic, ceramic, and bronze textures plus
//! 3-tier multi-LOD sculpted architectural prop geometries (columns, obelisks, urns, arches,
//! monolith steles, and ceremonial braziers) for [`super::GpuDrivenWorld`].

use std::f32::consts::{FRAC_PI_2, PI, TAU};
use std::sync::{Arc, OnceLock};

use relic_core::glam::{Mat4, Quat, Vec3};
use relic_core::math::hash;
use relic_core::{
    Aabb, BoxGeometry, ConeGeometry, Geometry, Mesh, MeshData, Scene, StandardMaterial, Texture2D,
    Transform, Vertex, box_mesh, cone_mesh, cylinder_mesh, sphere_mesh, torus_mesh,
};

/// Distinct procedural `albedo_map` textures distributed across the temple city's props.
pub(super) const CITY_PROP_TEXTURE_COUNT: usize = 16;

/// Sculpted architectural prop archetypes (`Column`, `Obelisk`, `Urn`, `Arch`, `Monolith`,
/// `Brazier`), each carrying `3` LOD mesh tiers (`LOD 0`, `LOD 1`, `LOD 2`).
pub(super) const PROP_ARCHETYPE_COUNT: usize = 6;

const PROP_PALETTES: [(u32, u32, u32); CITY_PROP_TEXTURE_COUNT] = [
    (0xf0eadf, 0xb8ad9c, 0xd8c39e), // 0: Veined Carrara & Warm Travertine
    (0xd99e4e, 0x8f5b28, 0xf7e3be), // 1: Siena Golden Ochre Marble
    (0x88353b, 0xe6cdb2, 0x3b2126), // 2: Rosso Levanto & Cream Vein
    (0x286652, 0xc7a35a, 0xe9efe8), // 3: Verde Antico Serpentine & Brass
    (0xdfcba8, 0xa38c6b, 0xf7eedc), // 4: Dressed Limestone Ashlar
    (0xc96b45, 0x264466, 0xf2cf88), // 5: Terracotta & Aegean Lapis Fret
    (0x224c87, 0xd6ad4b, 0xf0ede6), // 6: Lapis Lazuli Mosaic & Gold Leaf
    (0x363b42, 0x6f7782, 0xb89658), // 7: Columnar Basalt & Electrum Trim
    (0xb87344, 0x4f7d6e, 0xebd7b9), // 8: Patinated Bronze & Verdigris
    (0x633c4d, 0xd8b07a, 0xf4e8d6), // 9: Imperial Porphyry Granite
    (0xc8835c, 0x8a4629, 0xf5dfc3), // 10: Desert Rose Sandstone Strata
    (0x2d7674, 0xdf7b58, 0xf2d194), // 11: Turquoise Faience & Coral
    (0x9a8f82, 0x56524d, 0xe5dfd6), // 12: Speckled Aswan Gray Granite
    (0xb58b3e, 0x3d2e1e, 0xffe4a3), // 13: Hammered Antique Gilt Bronze
    (0x355c48, 0x9fc4a8, 0xe4d5a7), // 14: Banded Malachite Inlay
    (0xa84438, 0xe8c06e, 0x283848), // 15: Cinnabar & Saffron Cloisonné
];

#[inline]
const fn unpack_rgb(hex: u32) -> [f32; 3] {
    [
        ((hex >> 16) & 0xff) as f32 / 255.0,
        ((hex >> 8) & 0xff) as f32 / 255.0,
        (hex & 0xff) as f32 / 255.0,
    ]
}

#[inline]
fn lerp_rgb(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    let k = t.clamp(0.0, 1.0);
    [
        a[0] + (b[0] - a[0]) * k,
        a[1] + (b[1] - a[1]) * k,
        a[2] + (b[2] - a[2]) * k,
    ]
}

#[inline]
fn pack_rgba8(rgb: [f32; 3]) -> [u8; 4] {
    [
        (rgb[0].clamp(0.0, 1.0) * 255.0).round() as u8,
        (rgb[1].clamp(0.0, 1.0) * 255.0).round() as u8,
        (rgb[2].clamp(0.0, 1.0) * 255.0).round() as u8,
        255,
    ]
}

fn value_noise(x: f32, y: f32, seed: i32) -> f32 {
    let xi = x.floor() as i32;
    let yi = y.floor() as i32;
    let xf = x - x.floor();
    let yf = y - y.floor();
    let u = xf * xf * (3.0 - 2.0 * xf);
    let v = yf * yf * (3.0 - 2.0 * yf);
    let h = |dx: i32, dy: i32| hash((xi + dx).wrapping_mul(73_856_093) ^ (yi + dy), seed);
    let n00 = h(0, 0);
    let n10 = h(1, 0);
    let n01 = h(0, 1);
    let n11 = h(1, 1);
    let nx0 = n00 + (n10 - n00) * u;
    let nx1 = n01 + (n11 - n01) * u;
    nx0 + (nx1 - nx0) * v
}

fn generate_prop_texture(slot: usize) -> Texture2D {
    const DIM: u32 = 64;
    let (h0, h1, h2) = PROP_PALETTES[slot % PROP_PALETTES.len()];
    let (c0, c1, c2) = (unpack_rgb(h0), unpack_rgb(h1), unpack_rgb(h2));
    let family = slot % 4;
    let seed = (slot as i32 + 1) * 131;
    let mut rgba = Vec::with_capacity((DIM * DIM * 4) as usize);

    for py in 0..DIM {
        let v = (py as f32 + 0.5) / (DIM as f32);
        for px in 0..DIM {
            let u = (px as f32 + 0.5) / (DIM as f32);
            let grain = (hash(px as i32 * 19 + py as i32 * 43, seed) - 0.5) * 0.04;
            let rgb = match family {
                // Veined marble & mineral strata.
                0 => {
                    let turb = value_noise(u * 5.0, v * 5.0, seed) * 0.65
                        + value_noise(u * 11.0, v * 11.0, seed + 17) * 0.35;
                    let vein = ((u * 2.2 + v * 1.4 + turb * 1.7) * PI).sin().abs();
                    let base = lerp_rgb(c0, c1, (1.0 - vein).powf(2.4));
                    let gold_thread = (1.0 - (vein - 0.16).abs() * 14.0).clamp(0.0, 1.0);
                    lerp_rgb(base, c2, gold_thread * 0.65)
                }
                //Coursed ashlar stone blocks & carved relief trim.
                1 => {
                    let su = u * 4.0;
                    let sv = v * 6.0;
                    let row = sv.floor() as i32;
                    let shifted_u = su + if row & 1 == 1 { 0.5 } else { 0.0 };
                    let bu = shifted_u.fract();
                    let bv = sv.fract();
                    let mortar = !(0.06..=0.94).contains(&bu) || !(0.08..=0.92).contains(&bv);
                    if mortar {
                        lerp_rgb(c1, [0.18, 0.16, 0.14], 0.45)
                    } else {
                        let cell_tint = hash(((shifted_u.floor() as i32) * 29) ^ row, seed);
                        let stone = lerp_rgb(c0, c2, cell_tint * 0.55);
                        let weather = value_noise(u * 12.0, v * 12.0, seed + 5);
                        lerp_rgb(stone, c1, weather * 0.25)
                    }
                }
                // Banded ceramic / mosaic inlay & Greek key border.
                2 => {
                    let band = (v * 5.0).fract();
                    if !(0.18..=0.82).contains(&band) {
                        let key =
                            (((u * 12.0).floor() as i32 + (band * 6.0).floor() as i32) & 1) == 0;
                        if key { c2 } else { c1 }
                    } else {
                        let tile_u = (u * 8.0).fract() - 0.5;
                        let tile_v = ((band - 0.18) / 0.64 * 4.0).fract() - 0.5;
                        let d = tile_u.abs() + tile_v.abs();
                        if d < 0.28 {
                            c2
                        } else if d < 0.44 {
                            c0
                        } else {
                            c1
                        }
                    }
                }
                // Fluted & patinated bronze / granite speckle.
                _ => {
                    let flute = 0.5 + 0.5 * (u * TAU * 8.0).cos();
                    let patina = value_noise(u * 9.0, v * 9.0, seed + 31);
                    let base = lerp_rgb(c0, c1, patina * 0.68);
                    lerp_rgb(base, c2, flute * 0.36)
                }
            };
            rgba.extend_from_slice(&pack_rgba8([
                rgb[0] + grain,
                rgb[1] + grain,
                rgb[2] + grain,
            ]));
        }
    }
    Texture2D::from_rgba8(DIM, DIM, rgba)
}

/// Process-memoized 16 procedural stone/marble/ceramic/bronze `Texture2D` assets for city props.
pub(super) fn city_prop_textures() -> &'static [Texture2D; CITY_PROP_TEXTURE_COUNT] {
    static CACHE: OnceLock<[Texture2D; CITY_PROP_TEXTURE_COUNT]> = OnceLock::new();
    CACHE.get_or_init(|| std::array::from_fn(generate_prop_texture))
}

/// Process-memoized `(albedo, tangent_normal)` texture pair for the towering fortified ashlar
/// stone occluder walls, watchtowers, gateway lintel, and paved courtyard slabs.
pub(super) fn fortress_masonry_textures() -> &'static (Texture2D, Texture2D) {
    static CACHE: OnceLock<(Texture2D, Texture2D)> = OnceLock::new();
    CACHE.get_or_init(|| {
        const DIM: u32 = 128;
        let mut heights = vec![0.0_f32; (DIM * DIM) as usize];
        let mut albedo = Vec::with_capacity((DIM * DIM * 4) as usize);

        for py in 0..DIM {
            let v = (py as f32 + 0.5) / (DIM as f32);
            for px in 0..DIM {
                let u = (px as f32 + 0.5) / (DIM as f32);
                let su = u * 4.0;
                let sv = v * 8.0;
                let row = sv.floor() as i32;
                let shifted_u = su + if row & 1 == 1 { 0.5 } else { 0.0 };
                let bu = shifted_u.fract();
                let bv = sv.fract();
                let block_id = (shifted_u.floor() as i32).wrapping_mul(37) ^ row.wrapping_mul(13);

                let edge_u = bu.min(1.0 - bu);
                let edge_v = bv.min(1.0 - bv);
                let bevel = ((edge_u - 0.035) * 22.0).clamp(0.0, 1.0)
                    * ((edge_v - 0.045) * 18.0).clamp(0.0, 1.0);
                let micro = value_noise(u * 24.0, v * 24.0, 907) * 0.16;
                let h = bevel * (0.84 + micro);
                heights[(py * DIM + px) as usize] = h;

                let warm_a = [0.80, 0.72, 0.60];
                let warm_b = [0.67, 0.59, 0.48];
                let mortar_c = [0.34, 0.30, 0.26];
                let block_var = hash(block_id, 411);
                let stone = lerp_rgb(warm_a, warm_b, block_var * 0.8 + micro * 0.5);
                let rgb = lerp_rgb(mortar_c, stone, bevel);
                albedo.extend_from_slice(&pack_rgba8(rgb));
            }
        }

        let mut normal_rgba = Vec::with_capacity((DIM * DIM * 4) as usize);
        let idx = |x: i32, y: i32| -> usize {
            let wx = x.rem_euclid(DIM as i32) as u32;
            let wy = y.rem_euclid(DIM as i32) as u32;
            (wy * DIM + wx) as usize
        };
        let strength = 2.6_f32;
        for py in 0..(DIM as i32) {
            for px in 0..(DIM as i32) {
                let dx = (heights[idx(px + 1, py)] - heights[idx(px - 1, py)]) * strength;
                let dy = (heights[idx(px, py + 1)] - heights[idx(px, py - 1)]) * strength;
                let n = Vec3::new(-dx, -dy, 1.0).normalize();
                normal_rgba.extend_from_slice(&[
                    ((n.x * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8,
                    ((n.y * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8,
                    ((n.z * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8,
                    255,
                ]);
            }
        }

        (
            Texture2D::from_rgba8(DIM, DIM, albedo),
            Texture2D::from_linear_rgba8(DIM, DIM, normal_rgba),
        )
    })
}

fn append_transformed_part(dst: &mut MeshData, part: &MeshData, xf: Mat4) {
    let Ok(base) = u16::try_from(dst.vertices.len()) else {
        return;
    };
    if dst
        .vertices
        .len()
        .checked_add(part.vertices.len())
        .is_none_or(|n| u16::try_from(n).is_err())
    {
        return;
    }
    let inv_t = xf.inverse().transpose();
    for v in &part.vertices {
        let p = xf.transform_point3(Vec3::from_array(v.pos));
        let n = inv_t
            .transform_vector3(Vec3::from_array(v.normal))
            .try_normalize()
            .unwrap_or(Vec3::Y);
        dst.vertices.push(Vertex {
            pos: p.to_array(),
            normal: n.to_array(),
            uv: v.uv,
        });
    }
    for &idx in &part.indices {
        dst.indices.push(base + idx);
    }
}

fn build_column_lod(segs: u32) -> Arc<MeshData> {
    let mut out = MeshData::default();
    append_transformed_part(
        &mut out,
        &box_mesh(Vec3::new(0.92, 0.24, 0.92)),
        Mat4::from_translation(Vec3::new(0.0, 0.12, 0.0)),
    );
    append_transformed_part(
        &mut out,
        &cylinder_mesh(0.30, 0.36, 2.35, segs, false),
        Mat4::from_translation(Vec3::new(0.0, 1.41, 0.0)),
    );
    if segs >= 10 {
        append_transformed_part(
            &mut out,
            &cylinder_mesh(0.46, 0.30, 0.18, segs, false),
            Mat4::from_translation(Vec3::new(0.0, 2.67, 0.0)),
        );
    }
    append_transformed_part(
        &mut out,
        &box_mesh(Vec3::new(0.98, 0.18, 0.98)),
        Mat4::from_translation(Vec3::new(0.0, 2.85, 0.0)),
    );
    Arc::new(out)
}

fn build_obelisk_lod(detail: u32) -> Arc<MeshData> {
    let mut out = MeshData::default();
    append_transformed_part(
        &mut out,
        &box_mesh(Vec3::new(1.05, 0.32, 1.05)),
        Mat4::from_translation(Vec3::new(0.0, 0.16, 0.0)),
    );
    if detail >= 1 {
        append_transformed_part(
            &mut out,
            &box_mesh(Vec3::new(0.80, 0.26, 0.80)),
            Mat4::from_translation(Vec3::new(0.0, 0.45, 0.0)),
        );
    }
    let rot45 = Quat::from_rotation_y(PI * 0.25);
    append_transformed_part(
        &mut out,
        &cylinder_mesh(0.28, 0.48, 3.0, 4, false),
        Mat4::from_rotation_translation(rot45, Vec3::new(0.0, 2.05, 0.0)),
    );
    append_transformed_part(
        &mut out,
        &cone_mesh(0.28, 0.62, 4, false),
        Mat4::from_rotation_translation(rot45, Vec3::new(0.0, 3.86, 0.0)),
    );
    Arc::new(out)
}

fn build_urn_lod(segs: u32) -> Arc<MeshData> {
    let mut out = MeshData::default();
    append_transformed_part(
        &mut out,
        &box_mesh(Vec3::new(0.74, 0.20, 0.74)),
        Mat4::from_translation(Vec3::new(0.0, 0.10, 0.0)),
    );
    append_transformed_part(
        &mut out,
        &cylinder_mesh(0.18, 0.28, 0.28, segs, false),
        Mat4::from_translation(Vec3::new(0.0, 0.34, 0.0)),
    );
    let stacks = (segs / 2).max(4);
    append_transformed_part(
        &mut out,
        &sphere_mesh(0.46, stacks, segs),
        Mat4::from_scale_rotation_translation(
            Vec3::new(1.0, 1.24, 1.0),
            Quat::IDENTITY,
            Vec3::new(0.0, 0.98, 0.0),
        ),
    );
    append_transformed_part(
        &mut out,
        &cylinder_mesh(0.26, 0.17, 0.38, segs, false),
        Mat4::from_translation(Vec3::new(0.0, 1.64, 0.0)),
    );
    if segs >= 10 {
        append_transformed_part(
            &mut out,
            &torus_mesh(0.27, 0.05, 6, segs),
            Mat4::from_rotation_translation(
                Quat::from_rotation_x(FRAC_PI_2),
                Vec3::new(0.0, 1.84, 0.0),
            ),
        );
    }
    Arc::new(out)
}

fn build_arch_lod(segs: u32) -> Arc<MeshData> {
    let mut out = MeshData::default();
    for sx in [-0.74_f32, 0.74_f32] {
        append_transformed_part(
            &mut out,
            &box_mesh(Vec3::new(0.50, 2.25, 0.56)),
            Mat4::from_translation(Vec3::new(sx, 1.125, 0.0)),
        );
        if segs >= 10 {
            append_transformed_part(
                &mut out,
                &box_mesh(Vec3::new(0.62, 0.16, 0.66)),
                Mat4::from_translation(Vec3::new(sx, 2.28, 0.0)),
            );
        }
    }
    let arch_steps = if segs >= 16 {
        7
    } else if segs >= 10 {
        5
    } else {
        3
    };
    for k in 0..arch_steps {
        let frac = (k as f32 + 0.5) / (arch_steps as f32);
        let theta = frac * PI;
        let x = -theta.cos() * 0.74;
        let y = 2.30 + theta.sin() * 0.72;
        let rot = Quat::from_rotation_z(theta - FRAC_PI_2);
        append_transformed_part(
            &mut out,
            &box_mesh(Vec3::new(0.38, 0.42, 0.54)),
            Mat4::from_rotation_translation(rot, Vec3::new(x, y, 0.0)),
        );
    }
    append_transformed_part(
        &mut out,
        &box_mesh(Vec3::new(2.18, 0.28, 0.68)),
        Mat4::from_translation(Vec3::new(0.0, 3.24, 0.0)),
    );
    Arc::new(out)
}

fn build_monolith_lod(detail: u32) -> Arc<MeshData> {
    let mut out = MeshData::default();
    append_transformed_part(
        &mut out,
        &box_mesh(Vec3::new(1.16, 0.26, 0.72)),
        Mat4::from_translation(Vec3::new(0.0, 0.13, 0.0)),
    );
    append_transformed_part(
        &mut out,
        &box_mesh(Vec3::new(0.88, 2.40, 0.42)),
        Mat4::from_translation(Vec3::new(0.0, 1.46, 0.0)),
    );
    if detail >= 1 {
        append_transformed_part(
            &mut out,
            &box_mesh(Vec3::new(1.04, 0.18, 0.54)),
            Mat4::from_translation(Vec3::new(0.0, 2.74, 0.0)),
        );
    }
    append_transformed_part(
        &mut out,
        &cone_mesh(0.56, 0.44, 4, false),
        Mat4::from_scale_rotation_translation(
            Vec3::new(1.25, 1.0, 0.72),
            Quat::from_rotation_y(PI * 0.25),
            Vec3::new(0.0, 3.02, 0.0),
        ),
    );
    Arc::new(out)
}

fn build_brazier_lod(segs: u32) -> Arc<MeshData> {
    let mut out = MeshData::default();
    append_transformed_part(
        &mut out,
        &box_mesh(Vec3::new(0.96, 0.24, 0.96)),
        Mat4::from_translation(Vec3::new(0.0, 0.12, 0.0)),
    );
    append_transformed_part(
        &mut out,
        &cylinder_mesh(0.20, 0.30, 0.86, segs, false),
        Mat4::from_translation(Vec3::new(0.0, 0.67, 0.0)),
    );
    append_transformed_part(
        &mut out,
        &cylinder_mesh(0.56, 0.22, 0.38, segs, false),
        Mat4::from_translation(Vec3::new(0.0, 1.29, 0.0)),
    );
    if segs >= 10 {
        append_transformed_part(
            &mut out,
            &torus_mesh(0.54, 0.06, 6, segs),
            Mat4::from_rotation_translation(
                Quat::from_rotation_x(FRAC_PI_2),
                Vec3::new(0.0, 1.48, 0.0),
            ),
        );
    }
    Arc::new(out)
}

/// Process-memoized 3-LOD (`[LOD0, LOD1, LOD2]`) [`Geometry`] triples for all 6 architectural
/// prop archetypes.
pub(super) fn prop_archetype_lods() -> &'static [[Geometry; 3]; PROP_ARCHETYPE_COUNT] {
    static CACHE: OnceLock<[[Geometry; 3]; PROP_ARCHETYPE_COUNT]> = OnceLock::new();
    CACHE.get_or_init(|| {
        [
            [
                Geometry::Custom(build_column_lod(20)),
                Geometry::Custom(build_column_lod(10)),
                Geometry::Custom(build_column_lod(6)),
            ],
            [
                Geometry::Custom(build_obelisk_lod(2)),
                Geometry::Custom(build_obelisk_lod(1)),
                Geometry::Custom(build_obelisk_lod(0)),
            ],
            [
                Geometry::Custom(build_urn_lod(18)),
                Geometry::Custom(build_urn_lod(10)),
                Geometry::Custom(build_urn_lod(6)),
            ],
            [
                Geometry::Custom(build_arch_lod(18)),
                Geometry::Custom(build_arch_lod(10)),
                Geometry::Custom(build_arch_lod(6)),
            ],
            [
                Geometry::Custom(build_monolith_lod(2)),
                Geometry::Custom(build_monolith_lod(1)),
                Geometry::Custom(build_monolith_lod(0)),
            ],
            [
                Geometry::Custom(build_brazier_lod(18)),
                Geometry::Custom(build_brazier_lod(10)),
                Geometry::Custom(build_brazier_lod(6)),
            ],
        ]
    })
}

/// Populates the paved courtyard floor, towering fortified ashlar stone curtain walls,
/// gatehouse watchtowers, central sanctuary gateway lintel, and inner sanctum rear wall into
/// `scene`, returning the solid occluder [`Aabb`] volumes.
pub(super) fn populate_fortress_architecture(scene: &mut Scene) -> Vec<Aabb> {
    let (wall_albedo, wall_normal) = fortress_masonry_textures();
    let wall_albedo_id = scene.add_texture(wall_albedo.clone());
    let wall_normal_id = scene.add_texture(wall_normal.clone());

    let floor_mat = StandardMaterial::from_hex(0xdacbb6)
        .with_roughness(0.80)
        .with_uv_scale(36.0, 56.0)
        .with_albedo_map(wall_albedo_id)
        .with_normal_map(wall_normal_id)
        .with_normal_scale(0.65);
    scene.add(
        Mesh::new(BoxGeometry::new(136.0, 0.6, 176.0), floor_mat)
            .with_name("CitadelTerraceFloor")
            .with_xyz(0.0, -0.3, -48.0)
            .with_pickable(false),
    );

    let wall_mat = StandardMaterial::from_hex(0xe2d4bf)
        .with_roughness(0.72)
        .with_uv_scale(10.0, 4.5)
        .with_albedo_map(wall_albedo_id)
        .with_normal_map(wall_normal_id)
        .with_normal_scale(0.90);
    let tower_mat = StandardMaterial::from_hex(0xd6c4ab)
        .with_roughness(0.68)
        .with_uv_scale(2.4, 5.5)
        .with_albedo_map(wall_albedo_id)
        .with_normal_map(wall_normal_id)
        .with_normal_scale(0.95);
    let trim_mat = StandardMaterial::from_hex(0xbca78c)
        .with_roughness(0.62)
        .with_uv_scale(8.0, 1.0)
        .with_albedo_map(wall_albedo_id)
        .with_normal_map(wall_normal_id)
        .with_normal_scale(0.50);
    let bronze_roof = StandardMaterial::from_hex(0xc99646)
        .with_metallic(0.76)
        .with_roughness(0.30);

    let mut occluder_walls = Vec::with_capacity(8);
    let add_occluder_box = |scene: &mut Scene,
                            walls: &mut Vec<Aabb>,
                            name: &str,
                            center: Vec3,
                            size: Vec3,
                            mat: StandardMaterial,
                            record_occluder: bool| {
        scene.add(
            Mesh::new(BoxGeometry::new(size.x, size.y, size.z), mat)
                .with_name(name)
                .with_xyz(center.x, center.y, center.z)
                .with_pickable(false),
        );
        if record_occluder {
            let half = size * 0.5;
            walls.push(Aabb::new(center - half, center + half));
        }
    };

    for (side_name, sign) in [("Left", -1.0_f32), ("Right", 1.0_f32)] {
        let wall_cx = sign * 26.6;
        add_occluder_box(
            scene,
            &mut occluder_walls,
            &format!("{side_name}CurtainWall"),
            Vec3::new(wall_cx, 7.3, -2.1),
            Vec3::new(44.8, 14.6, 3.4),
            wall_mat,
            true,
        );
        add_occluder_box(
            scene,
            &mut occluder_walls,
            &format!("{side_name}WallCornice"),
            Vec3::new(wall_cx, 14.85, -2.1),
            Vec3::new(45.2, 0.55, 3.85),
            trim_mat,
            false,
        );
        for m in 0..10 {
            let mx = sign * (9.2 + m as f32 * 4.1);
            add_occluder_box(
                scene,
                &mut occluder_walls,
                &format!("{side_name}Merlon_{m}"),
                Vec3::new(mx, 15.55, -0.7),
                Vec3::new(2.1, 0.9, 1.0),
                trim_mat,
                false,
            );
        }
        let tx = sign * 6.0;
        add_occluder_box(
            scene,
            &mut occluder_walls,
            &format!("{side_name}GateWatchtower"),
            Vec3::new(tx, 8.9, -1.8),
            Vec3::new(3.6, 17.8, 4.4),
            tower_mat,
            true,
        );
        add_occluder_box(
            scene,
            &mut occluder_walls,
            &format!("{side_name}TowerCrown"),
            Vec3::new(tx, 18.05, -1.8),
            Vec3::new(4.1, 0.55, 4.9),
            trim_mat,
            false,
        );
        scene.add(
            Mesh::new(ConeGeometry::new(2.6, 2.5, 4), bronze_roof)
                .with_name(format!("{side_name}TowerSpire"))
                .with_rotation(Quat::from_rotation_y(PI * 0.25))
                .with_xyz(tx, 19.55, -1.8)
                .with_pickable(false),
        );
    }

    add_occluder_box(
        scene,
        &mut occluder_walls,
        "GatewayLintelBridge",
        Vec3::new(0.0, 11.9, -2.1),
        Vec3::new(8.6, 5.4, 3.5),
        wall_mat,
        true,
    );
    add_occluder_box(
        scene,
        &mut occluder_walls,
        "GatewayAtticCrest",
        Vec3::new(0.0, 15.0, -1.9),
        Vec3::new(9.2, 0.85, 3.9),
        trim_mat,
        false,
    );
    add_occluder_box(
        scene,
        &mut occluder_walls,
        "InnerSanctumRearWall",
        Vec3::new(0.0, 7.2, -34.0),
        Vec3::new(30.0, 14.4, 3.2),
        wall_mat,
        true,
    );
    scene.add(
        Mesh::new(ConeGeometry::new(8.8, 3.4, 4), bronze_roof)
            .with_name("InnerSanctumPediment")
            .with_transform(
                Transform::from_xyz(0.0, 16.1, -34.0)
                    .with_rotation(Quat::from_rotation_y(PI * 0.25))
                    .with_scale(Vec3::new(1.85, 1.0, 0.42)),
            )
            .with_pickable(false),
    );
    occluder_walls
}
