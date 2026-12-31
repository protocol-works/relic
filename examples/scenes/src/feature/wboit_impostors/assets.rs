//! Procedural travertine, meadow, and leaded stained-glass textures plus the memoized
//! hemioctahedral stylized-tree [`ImpostorAtlas`] for [`super::WboitImpostorPavilion`].

use std::f32::consts::TAU;
use std::sync::{Arc, OnceLock};

use relic_core::glam::{Quat, Vec3};
use relic_core::math::hash;
use relic_core::{
    ImpostorAtlas, ImpostorBakeConfig, ImpostorBakePart, ImpostorInstance, OctahedralMode,
    Texture2D, TextureFilter, TextureWrap, Transform, cone_mesh, cylinder_mesh, sphere_mesh,
};

use super::PAVILION_Z;

const TEX_SIDE: usize = 256;

static BAKED_TREE_ATLAS: OnceLock<(Arc<ImpostorAtlas>, usize)> = OnceLock::new();
static PROCEDURAL_TEXTURES: OnceLock<[(Texture2D, Texture2D); 3]> = OnceLock::new();

fn value_noise(x: f32, y: f32, period: i32, seed: i32) -> f32 {
    let (ix, iy) = (x.floor() as i32, y.floor() as i32);
    let (fx, fy) = (x - x.floor(), y - y.floor());
    let c = |dx: i32, dy: i32| {
        hash(
            (ix + dx).rem_euclid(period) + (iy + dy).rem_euclid(period) * period,
            seed,
        )
    };
    let (sx, sy) = (fx * fx * (3.0 - 2.0 * fx), fy * fy * (3.0 - 2.0 * fy));
    let top = c(0, 0) + (c(1, 0) - c(0, 0)) * sx;
    let bot = c(0, 1) + (c(1, 1) - c(0, 1)) * sx;
    top + (bot - top) * sy
}

fn fbm2(px: usize, py: usize, base_cells: i32, octaves: u32, seed: i32) -> f32 {
    let (mut sum, mut weight, mut norm) = (0.0_f32, 1.0_f32, 0.0_f32);
    for oct in 0..octaves {
        let cells = base_cells << oct;
        let scale = cells as f32 / TEX_SIDE as f32;
        sum += value_noise(
            px as f32 * scale,
            py as f32 * scale,
            cells,
            seed + oct as i32,
        ) * weight;
        norm += weight;
        weight *= 0.5;
    }
    sum / norm.max(1e-6)
}

fn finish_texture_pair(albedo: Vec<u8>, height: &[f32], strength: f32) -> (Texture2D, Texture2D) {
    let n = TEX_SIDE;
    let mut normal = vec![0_u8; n * n * 4];
    for y in 0..n {
        let (ym, yp) = ((y + n - 1) % n, (y + 1) % n);
        for x in 0..n {
            let (xm, xp) = ((x + n - 1) % n, (x + 1) % n);
            let dx = (height[y * n + xp] - height[y * n + xm]) * strength;
            let dy = (height[yp * n + x] - height[ym * n + x]) * strength;
            let v = Vec3::new(-dx, -dy, 1.0).normalize();
            let i = (y * n + x) * 4;
            normal[i] = ((v.x * 0.5 + 0.5) * 255.0).round() as u8;
            normal[i + 1] = ((v.y * 0.5 + 0.5) * 255.0).round() as u8;
            normal[i + 2] = ((v.z * 0.5 + 0.5) * 255.0).round() as u8;
            normal[i + 3] = 255;
        }
    }
    let wrap = |t: Texture2D| {
        t.with_wrap(TextureWrap::Repeat)
            .with_filter(TextureFilter::Linear)
            .with_anisotropy(8)
    };
    (
        wrap(Texture2D::from_rgba8(n as u32, n as u32, albedo)),
        wrap(Texture2D::from_linear_rgba8(n as u32, n as u32, normal)),
    )
}

fn build_travertine_textures() -> (Texture2D, Texture2D) {
    let (mut albedo, mut height) = (
        vec![0_u8; TEX_SIDE * TEX_SIDE * 4],
        vec![0.5_f32; TEX_SIDE * TEX_SIDE],
    );
    let (row_h, col_w) = (TEX_SIDE / 8, TEX_SIDE / 4);
    for y in 0..TEX_SIDE {
        let (row, ly) = (y / row_h, y % row_h);
        let stagger = if (row & 1) == 1 { col_w / 2 } else { 0 };
        let vein = ((y as f32 / TEX_SIDE as f32) * TAU * 4.0).sin() * 0.5 + 0.5;
        for x in 0..TEX_SIDE {
            let sx = (x + stagger) % TEX_SIDE;
            let (col, lx) = (sx / col_w, sx % col_w);
            let seam = ly < 2 || lx < 2;
            let (pores, grain) = (fbm2(x, y, 10, 3, 37), fbm2(x, y, 32, 2, 73));
            let bvar = hash((row * 4 + col) as i32, 109);
            height[y * TEX_SIDE + x] = if seam {
                0.18 + grain * 0.06
            } else {
                (0.56 + pores * 0.22 + grain * 0.14 + bvar * 0.08).clamp(0.0, 1.0)
            };
            let s = if seam {
                0.56 + grain * 0.08
            } else {
                0.80 + bvar * 0.13 + (pores - 0.5) * 0.14 + (grain - 0.5) * 0.08
            };
            let i = (y * TEX_SIDE + x) * 4;
            albedo[i] = ((216.0 + vein * 14.0) * s).clamp(0.0, 255.0) as u8;
            albedo[i + 1] = ((204.0 + vein * 11.0) * s).clamp(0.0, 255.0) as u8;
            albedo[i + 2] = ((182.0 + vein * 8.0) * s).clamp(0.0, 255.0) as u8;
            albedo[i + 3] = 255;
        }
    }
    finish_texture_pair(albedo, &height, 3.2)
}

fn build_meadow_textures() -> (Texture2D, Texture2D) {
    let (mut albedo, mut height) = (
        vec![0_u8; TEX_SIDE * TEX_SIDE * 4],
        vec![0.5_f32; TEX_SIDE * TEX_SIDE],
    );
    for y in 0..TEX_SIDE {
        for x in 0..TEX_SIDE {
            let (patch, blades, clover) = (
                fbm2(x, y, 6, 3, 157),
                fbm2(x, y, 28, 3, 199),
                fbm2(x, y, 48, 2, 241),
            );
            height[y * TEX_SIDE + x] = (0.35 + blades * 0.42 + clover * 0.23).clamp(0.0, 1.0);
            let lit = 0.72 + patch * 0.38 + (blades - 0.5) * 0.22;
            let earth = (0.48 - patch).max(0.0) * 36.0;
            let i = (y * TEX_SIDE + x) * 4;
            albedo[i] = (68.0 * lit + earth).clamp(0.0, 255.0) as u8;
            albedo[i + 1] = (104.0 * lit + clover * 16.0).clamp(0.0, 255.0) as u8;
            albedo[i + 2] = (52.0 * lit + earth * 0.35).clamp(0.0, 255.0) as u8;
            albedo[i + 3] = 255;
        }
    }
    finish_texture_pair(albedo, &height, 3.0)
}

fn build_stained_glass_textures() -> (Texture2D, Texture2D) {
    let (mut albedo, mut height) = (
        vec![0_u8; TEX_SIDE * TEX_SIDE * 4],
        vec![0.5_f32; TEX_SIDE * TEX_SIDE],
    );
    let inv = 1.0 / TEX_SIDE as f32;
    for y in 0..TEX_SIDE {
        let v = y as f32 * inv;
        for x in 0..TEX_SIDE {
            let u = x as f32 * inv;
            let d1 = ((u * 4.0 + v * 6.0).fract() - 0.5).abs();
            let d2 = ((u * 4.0 - v * 6.0).rem_euclid(1.0) - 0.5).abs();
            let lead = d1 > 0.462 || d2 > 0.462 || ((v * 6.0).fract() - 0.5).abs() > 0.478;
            let (ripple, facet) = (fbm2(x, y, 12, 3, 311), (d1.min(d2) * 2.0).clamp(0.0, 1.0));
            height[y * TEX_SIDE + x] = if lead {
                0.88
            } else {
                (0.38 + ripple * 0.28 + facet * 0.16).clamp(0.0, 1.0)
            };
            let rgb = if lead {
                [44_u8, 40, 38]
            } else {
                let g = (224.0 + (ripple - 0.5) * 42.0 + (1.0 - facet) * 18.0).clamp(185.0, 255.0)
                    as u8;
                [g, g, g]
            };
            let i = (y * TEX_SIDE + x) * 4;
            albedo[i..i + 4].copy_from_slice(&[rgb[0], rgb[1], rgb[2], 255]);
        }
    }
    finish_texture_pair(albedo, &height, 2.2)
}

pub(super) fn cached_procedural_textures() -> &'static [(Texture2D, Texture2D); 3] {
    PROCEDURAL_TEXTURES.get_or_init(|| {
        [
            build_travertine_textures(),
            build_meadow_textures(),
            build_stained_glass_textures(),
        ]
    })
}

/// Bakes (once per process) a stylized multi-part botanical tree into an `8 × 8` hemioctahedral
/// [`ImpostorAtlas`] (`512 × 512`, `2×` supersampled, dilated) and returns `(atlas, source_tris)`.
pub(super) fn cached_stylized_tree_atlas() -> (Arc<ImpostorAtlas>, usize) {
    let (atlas, tris) = BAKED_TREE_ATLAS.get_or_init(|| {
        let bough_l = Transform::from_xyz(-0.36, 1.48, 0.12)
            .with_rotation(Quat::from_rotation_z(0.48) * Quat::from_rotation_x(-0.14));
        let bough_r = Transform::from_xyz(0.38, 1.56, -0.10)
            .with_rotation(Quat::from_rotation_z(-0.46) * Quat::from_rotation_x(0.16));
        let mut parts = vec![
            ImpostorBakePart::from_hex(cylinder_mesh(0.18, 0.34, 0.65, 14, false), 0x4b3120)
                .with_xyz(0.0, 0.32, 0.0),
            ImpostorBakePart::from_hex(cylinder_mesh(0.12, 0.20, 1.48, 14, false), 0x5b3c26)
                .with_xyz(0.0, 1.16, 0.0),
            ImpostorBakePart::from_hex(cylinder_mesh(0.07, 0.11, 0.96, 10, false), 0x61412a)
                .with_transform(bough_l),
            ImpostorBakePart::from_hex(cylinder_mesh(0.07, 0.11, 0.96, 10, false), 0x61412a)
                .with_transform(bough_r),
            ImpostorBakePart::from_hex(cone_mesh(1.24, 1.38, 20, false), 0x1b4724)
                .with_xyz(0.0, 1.82, 0.0),
            ImpostorBakePart::from_hex(cone_mesh(1.00, 1.32, 20, false), 0x286732)
                .with_xyz(0.0, 2.52, 0.0),
            ImpostorBakePart::from_hex(cone_mesh(0.72, 1.14, 18, false), 0x3b843e)
                .with_xyz(0.0, 3.18, 0.0),
            ImpostorBakePart::from_hex(cone_mesh(0.42, 0.82, 16, false), 0x4e9b49)
                .with_xyz(0.0, 3.74, 0.0),
        ];
        for (r, seg_r, seg_s, hex, pos) in [
            (0.56, 12, 16, 0x205229, [-0.68, 1.86, 0.24]),
            (0.54, 12, 16, 0x255d2e, [0.70, 1.94, -0.20]),
            (0.50, 12, 16, 0x1e4d26, [0.12, 1.88, 0.64]),
            (0.48, 12, 16, 0x24582c, [-0.18, 1.92, -0.62]),
            (0.48, 12, 16, 0x327939, [-0.46, 2.58, -0.32]),
            (0.46, 12, 16, 0x3c8640, [0.48, 2.64, 0.30]),
            (0.42, 12, 16, 0x459245, [-0.12, 2.76, 0.46]),
            (0.38, 12, 16, 0x4f9d4a, [0.26, 3.18, -0.28]),
            (0.26, 10, 14, 0xdc8c34, [0.58, 2.38, 0.38]),
            (0.24, 10, 14, 0xe6ac46, [-0.50, 2.88, 0.26]),
            (0.22, 10, 14, 0xd2782e, [0.20, 3.38, -0.30]),
        ] {
            parts.push(
                ImpostorBakePart::from_hex(sphere_mesh(r, seg_r, seg_s), hex)
                    .with_xyz(pos[0], pos[1], pos[2]),
            );
        }
        let source_tris: usize = parts.iter().map(|p| p.mesh.indices.len() / 3).sum();
        let atlas = Arc::new(ImpostorAtlas::bake_parts(
            &parts,
            ImpostorBakeConfig::new()
                .with_mode(OctahedralMode::Hemioctahedral)
                .with_grid_size(8)
                .with_tile_size(64)
                .with_supersample(2)
                .with_dilate_texels(2),
        ));
        (atlas, source_tris)
    });
    (Arc::clone(atlas), *tris)
}

pub(super) fn build_grove_instances(count: usize) -> Vec<ImpostorInstance> {
    let mut instances = Vec::with_capacity(count);
    let mut candidate = 0_i32;
    while instances.len() < count && candidate < 1200 {
        let i = candidate;
        candidate += 1;
        let frac = instances.len() as f32 / (count.max(1) as f32);
        let radius = 7.8 + frac.sqrt() * 34.0 + (hash(i, 11) - 0.5) * 2.4;
        let angle = (i as f32) * 2.399_963_1 + (hash(i, 17) - 0.5) * 0.18;
        let (x, z) = (
            angle.sin() * radius,
            PAVILION_Z + angle.cos() * radius - 3.2,
        );
        if (z > 0.5 && x.abs() < 6.4) || Vec3::new(x, 0.0, z - PAVILION_Z).length() < 7.2 {
            continue;
        }
        let tint = [
            0.88 + hash(i, 31) * 0.26,
            0.90 + hash(i, 37) * 0.20,
            0.86 + hash(i, 41) * 0.16,
        ];
        instances.push(
            ImpostorInstance::from_xyz(x, -0.04, z)
                .with_scale(0.86 + hash(i, 23) * 0.56)
                .with_yaw(hash(i, 29) * TAU)
                .with_tint(tint),
        );
    }
    instances
}
