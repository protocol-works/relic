//! A stone-tiled floor beside a brick wall, with optional detail maps and parallax occlusion,
//! shared by the `surface_detail` example and `bench_engine`.
//!
//! The textures are procedural and tile: a `4 × 4` block of stone tiles and a block of bricks,
//! each with its height in the normal map's alpha, and one packed grain detail map.

use std::f32::consts::FRAC_PI_2;

use glam::{Quat, Vec3};
use relic_core::math::hash;
use relic_core::{
    AmbientLight, DetailMap, DirectionalLight, Mesh, Parallax, PlaneGeometry, Scene,
    StandardMaterial, Texture2D, Transform,
};

/// Side in texels of every generated texture.
const SIDE: u32 = 256;

/// Floor extent along X and Z, and the floor's texture repeats (one per two units).
const FLOOR: (f32, f32) = (8.0, 24.0);
/// Wall length along Z and height; one brick texture repeat per unit.
const WALL: (f32, f32) = (24.0, 3.0);

/// Which surface layers [`scene`] puts on the floor and the wall.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Layers {
    /// Tile the grain detail map over both.
    pub(crate) detail: bool,
    /// Recess the mortar and grout with parallax occlusion.
    pub(crate) parallax: bool,
}

/// Smooth value noise at `(x, y)` on a lattice that wraps every `period` cells.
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
    let bottom = corner(0, 1) + (corner(1, 1) - corner(0, 1)) * sx;
    top + (bottom - top) * sy
}

/// Fractal value noise in `0.0..1.0` at texel `(x, y)`, tiling every [`SIDE`] texels, from
/// `base` cells per side over `octaves` octaves.
fn fbm(x: u32, y: u32, base: i32, octaves: u32, seed: i32) -> f32 {
    let (mut sum, mut weight, mut total) = (0.0, 1.0, 0.0);
    for octave in 0..octaves {
        let cells = base << octave;
        let scale = cells as f32 / SIDE as f32;
        sum += value_noise(
            x as f32 * scale,
            y as f32 * scale,
            cells,
            seed + octave as i32,
        ) * weight;
        total += weight;
        weight *= 0.5;
    }
    sum / total
}

/// A tangent-space normal map (with `height` in its alpha) from a tiling height field.
fn normal_map(height: &[f32], strength: f32) -> Texture2D {
    let side = SIDE as i64;
    let at = |x: i64, y: i64| height[(y.rem_euclid(side) * side + x.rem_euclid(side)) as usize];
    let mut rgba = Vec::with_capacity(height.len() * 4);
    for y in 0..side {
        for x in 0..side {
            let du = (at(x + 1, y) - at(x - 1, y)) * strength;
            let dv = (at(x, y + 1) - at(x, y - 1)) * strength;
            let n = Vec3::new(-du, -dv, 1.0).normalize();
            for axis in [n.x, n.y, n.z] {
                rgba.push(((axis * 0.5 + 0.5) * 255.0).round() as u8);
            }
            rgba.push((at(x, y).clamp(0.0, 1.0) * 255.0).round() as u8);
        }
    }
    Texture2D::from_linear_rgba8(SIDE, SIDE, rgba).with_anisotropy(8)
}

/// Height `0.0` in a joint rising to `1.0` over `bevel` texels from it, for a texel
/// `to_joint` texels from the nearest joint.
fn bevelled(to_joint: f32, bevel: f32) -> f32 {
    let t = (to_joint / bevel).clamp(0.0, 1.0);
    t * (2.0 - t)
}

/// The stone floor's albedo (sRGB) and normal map with height: `4 × 4` tiles per texture.
fn stone_tiles() -> (Texture2D, Texture2D) {
    let tile = SIDE / 4;
    let mut albedo = Vec::with_capacity((SIDE * SIDE * 4) as usize);
    let mut height = Vec::with_capacity((SIDE * SIDE) as usize);
    for y in 0..SIDE {
        for x in 0..SIDE {
            let (tx, ty) = ((x / tile) as i32, (y / tile) as i32);
            let (lx, ly) = ((x % tile) as f32 + 0.5, (y % tile) as f32 + 0.5);
            let to_joint = lx.min(tile as f32 - lx).min(ly.min(tile as f32 - ly)) - 2.0;
            let id = tx + ty * 4;
            // Each tile sits a little tilted and worn.
            let tilt = (hash(id, 1) - 0.5) * 0.004 * (lx - tile as f32 * 0.5);
            let wear = fbm(x, y, 8, 3, 11) * 0.18;
            let h = if to_joint <= 0.0 {
                0.0
            } else {
                bevelled(to_joint, 5.0) * (0.86 + wear + tilt)
            };
            height.push(h);

            let tone = 0.8 + hash(id, 2) * 0.35;
            let speckle = fbm(x, y, 32, 2, 17) * 0.25 + 0.88;
            let stone = [170.0, 160.0, 142.0].map(|c| c * tone * speckle);
            let grout = [92.0, 88.0, 82.0];
            let mix = (h * 4.0).clamp(0.0, 1.0);
            for (s, g) in stone.into_iter().zip(grout) {
                albedo.push((g + (s - g) * mix).clamp(0.0, 255.0) as u8);
            }
            albedo.push(255);
        }
    }
    (
        Texture2D::from_rgba8(SIDE, SIDE, albedo).with_anisotropy(8),
        normal_map(&height, 6.0),
    )
}

/// The wall's albedo (sRGB) and normal map with height: four rows of two bricks per texture.
fn bricks() -> (Texture2D, Texture2D) {
    let rows = 4.0;
    let side = SIDE as f32;
    let mut albedo = Vec::with_capacity((SIDE * SIDE * 4) as usize);
    let mut height = Vec::with_capacity((SIDE * SIDE) as usize);
    for y in 0..SIDE {
        for x in 0..SIDE {
            let (u, v) = ((x as f32 + 0.5) / side, (y as f32 + 0.5) / side);
            let row = (v * rows).floor();
            let along = u * 2.0 + if row as i32 % 2 == 0 { 0.0 } else { 0.5 };
            let column = along.floor() as i32 % 2;
            let (a, c) = (along.fract(), (v * rows).fract());
            let to_joint = (a.min(1.0 - a) * side / 2.0).min(c.min(1.0 - c) * side / rows) - 2.5;
            let rough = fbm(x, y, 16, 3, 23) * 0.22;
            let h = if to_joint <= 0.0 {
                0.0
            } else {
                bevelled(to_joint, 4.0) * (0.8 + rough)
            };
            height.push(h);

            let id = column * 7 + row as i32;
            let tone = 0.8 + hash(id, 5) * 0.35;
            let brick = [176.0, 88.0, 66.0].map(|c| c * tone * (0.9 + rough));
            let mortar = [168.0, 162.0, 150.0];
            let mix = (h * 4.0).clamp(0.0, 1.0);
            for (b, m) in brick.into_iter().zip(mortar) {
                albedo.push((m + (b - m) * mix).clamp(0.0, 255.0) as u8);
            }
            albedo.push(255);
        }
    }
    (
        Texture2D::from_rgba8(SIDE, SIDE, albedo).with_anisotropy(8),
        normal_map(&height, 5.0),
    )
}

/// A packed grain detail map: broad blotches and fine speckle around mid-grey, over a fine
/// pitted surface.
fn grain_detail() -> Texture2D {
    let mut albedo = Vec::with_capacity((SIDE * SIDE * 4) as usize);
    let mut height = Vec::with_capacity((SIDE * SIDE) as usize);
    for y in 0..SIDE {
        for x in 0..SIDE {
            let broad = fbm(x, y, 4, 3, 41) - 0.5;
            let fine = fbm(x, y, 64, 2, 43) - 0.5;
            let grey = (128.0 + broad * 150.0 + fine * 70.0).clamp(0.0, 255.0) as u8;
            albedo.extend_from_slice(&[grey, grey, grey, 255]);
            height.push(fbm(x, y, 32, 3, 47));
        }
    }
    let albedo = Texture2D::from_rgba8(SIDE, SIDE, albedo);
    let normal = normal_map(&height, 3.0);
    Texture2D::pack_detail_map(&albedo, &normal).map_or_else(
        || Texture2D::solid_rgba8([128, 128, 128, 255], false),
        |t| t.with_anisotropy(8),
    )
}

/// The floor and wall under a low sun, with `layers` on both.
pub(crate) fn scene(layers: Layers) -> Scene {
    let mut scene = Scene::new()
        .with_background(0x9fb3c8)
        .with_ambient_light(AmbientLight::new(0xc8d4e8, 0.35))
        .with_directional_light(
            DirectionalLight::new(Vec3::new(0.75, 0.42, -0.5), 2.2).with_cast_shadow(true),
        );

    let (stone_albedo, stone_normal) = stone_tiles();
    let (brick_albedo, brick_normal) = bricks();
    let grain = scene.add_texture(grain_detail());
    let mut floor = StandardMaterial::new([1.0; 3], 0.0, 0.85)
        .with_albedo_map(scene.add_texture(stone_albedo))
        .with_normal_map(scene.add_texture(stone_normal))
        .with_uv_scale(FLOOR.0 / 2.0, FLOOR.1 / 2.0)
        .with_rim(0.0);
    let mut wall = StandardMaterial::new([1.0; 3], 0.0, 0.9)
        .with_albedo_map(scene.add_texture(brick_albedo))
        .with_normal_map(scene.add_texture(brick_normal))
        .with_uv_scale(WALL.0, WALL.1)
        .with_rim(0.0);
    if layers.detail {
        // A ratio that is not a whole number, so tile and grain line up only rarely.
        floor = floor.with_detail_map(DetailMap::new(grain).with_uv_scale(2.37, 2.37));
        wall = wall.with_detail_map(
            DetailMap::new(grain)
                .with_uv_scale(1.31, 1.31)
                .with_albedo_strength(0.8),
        );
    }
    if layers.parallax {
        floor = floor.with_parallax(Parallax::new(0.02).with_fade(8.0, 16.0));
        wall = wall.with_parallax(Parallax::new(0.05).with_fade(8.0, 16.0));
    }

    scene.add_mesh(Mesh::new(PlaneGeometry::new(FLOOR.0, FLOOR.1), floor));
    // Stood up along Z, facing +X, its `u` running along the wall.
    let rotation = Quat::from_rotation_y(FRAC_PI_2) * Quat::from_rotation_x(FRAC_PI_2);
    scene.add_mesh(
        Mesh::new(PlaneGeometry::new(WALL.0, WALL.1), wall).with_transform(Transform {
            rotation,
            ..Transform::from_xyz(-FLOOR.0 * 0.5, WALL.1 * 0.5, 0.0)
        }),
    );
    scene
}
