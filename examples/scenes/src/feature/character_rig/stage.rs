//! Courtyard stage geometry and procedural ashlar stone textures for `character-rig`.

use std::f32::consts::FRAC_PI_2;

use relic_core::glam::{Quat, Vec3};
use relic_core::math::hash;
use relic_core::{
    BoxGeometry, CylinderGeometry, Mesh, MeshData, Scene, SphereGeometry, StandardMaterial,
    Texture2D, TorusGeometry, Vertex,
};

use super::mesh::normal_map_from_height;

/// Analytical height of the chamfered stepped/sloped terrace under world `(x, z)` so Foot IK
/// plants each boot cleanly on its local stone course.
pub(super) fn stage_height(x: f32, z: f32) -> f32 {
    let step_t = ((-x - 0.015) / 0.085).clamp(0.0, 1.0);
    let smooth_step = step_t * step_t * (3.0 - 2.0 * step_t);
    let slope = (z * 0.055).clamp(-0.04, 0.06);
    (smooth_step * 0.075 + slope).max(0.0)
}

/// Analytical surface normal of `stage_height(x, z)`.
pub(super) fn stage_normal(x: f32, z: f32) -> Vec3 {
    let eps = 0.035;
    let dhx = (stage_height(x + eps, z) - stage_height(x - eps, z)) / (2.0 * eps);
    let dhz = (stage_height(x, z + eps) - stage_height(x, z - eps)) / (2.0 * eps);
    Vec3::new(-dhx, 1.0, -dhz).normalize()
}

/// Procedural ashlar twilight-limestone & slate floor albedo + normal map.
fn stage_stone_textures() -> (Texture2D, Texture2D) {
    const SIDE: u32 = 256;
    let mut rgba = Vec::with_capacity((SIDE * SIDE * 4) as usize);
    let mut height = Vec::with_capacity((SIDE * SIDE) as usize);
    for y in 0..SIDE {
        let row = y / 64;
        let stagger = (row % 2) * 32;
        for x in 0..SIDE {
            let sx = (x + stagger) % SIDE;
            let mortar = (sx % 64) < 3 || (y % 64) < 3;
            let bevel = (sx % 64) < 6 || (y % 64) < 6 || (sx % 64) > 61 || (y % 64) > 61;
            let block_id = ((sx / 64) * 17 + row * 31) as i32;
            let block_tint = (hash(block_id, 41) - 0.5) * 14.0;
            let grain = (hash((x * 19 + y * 37) as i32, 93) - 0.5) * 9.0;
            let fine = (hash(((x / 2) * 11 + (y / 2) * 23) as i32, 127) - 0.5) * 7.0;

            let h = if mortar {
                0.15
            } else if bevel {
                0.36
            } else {
                0.55 + (grain + fine) * 0.012
            };
            height.push(h);

            let base = if mortar {
                34.0
            } else {
                72.0 + block_tint + grain + fine
            };
            rgba.extend_from_slice(&[
                (base * 0.96).clamp(0.0, 255.0) as u8,
                (base * 1.00).clamp(0.0, 255.0) as u8,
                (base * 1.10).clamp(0.0, 255.0) as u8,
                255,
            ]);
        }
    }
    let normal = normal_map_from_height(&height, SIDE, 2.1);
    (
        Texture2D::from_rgba8(SIDE, SIDE, rgba).with_anisotropy(8),
        normal,
    )
}

/// Builds the chamfered stepped terrace mesh matching `stage_height(x, z)`.
fn build_stage_mesh() -> MeshData {
    const NX: u16 = 44;
    const NZ: u16 = 40;
    const HALF_X: f32 = 2.25;
    const HALF_Z: f32 = 2.05;
    let mut verts = Vec::with_capacity(usize::from(NX + 1) * usize::from(NZ + 1));
    let mut indices = Vec::with_capacity(usize::from(NX) * usize::from(NZ) * 6);

    for iz in 0..=NZ {
        let v = f32::from(iz) / f32::from(NZ);
        let z = (v * 2.0 - 1.0) * HALF_Z;
        for ix in 0..=NX {
            let u = f32::from(ix) / f32::from(NX);
            let x = (u * 2.0 - 1.0) * HALF_X;
            let y = stage_height(x, z);
            let n = stage_normal(x, z);
            verts.push(Vertex {
                pos: [x, y, z],
                normal: n.to_array(),
                uv: [u * 4.5, v * 4.0],
            });
        }
    }
    let stride = NX + 1;
    for iz in 0..NZ {
        for ix in 0..NX {
            let i0 = iz * stride + ix;
            let i1 = i0 + 1;
            let i2 = i0 + stride;
            let i3 = i2 + 1;
            indices.extend_from_slice(&[i0, i2, i1, i1, i2, i3]);
        }
    }
    MeshData::new(verts, indices)
}

/// Appends a contoured brass nosing strip hugging the top edge of the terrace step from `-Z` to `+Z`.
fn build_step_nosing_mesh() -> MeshData {
    const NZ: u16 = 32;
    const HALF_Z: f32 = 2.05;
    const X_LEFT: f32 = -0.118;
    const X_RIGHT: f32 = -0.076;
    let mut verts = Vec::with_capacity(usize::from(NZ + 1) * 2);
    let mut indices = Vec::with_capacity(usize::from(NZ) * 6);

    for iz in 0..=NZ {
        let v = f32::from(iz) / f32::from(NZ);
        let z = (v * 2.0 - 1.0) * HALF_Z;
        for (u, x) in [(0.0_f32, X_LEFT), (1.0_f32, X_RIGHT)] {
            let y = stage_height(x, z) + 0.0035;
            let n = stage_normal(x, z);
            verts.push(Vertex {
                pos: [x, y, z],
                normal: n.to_array(),
                uv: [u, v * 8.0],
            });
        }
    }
    for iz in 0..NZ {
        let i0 = iz * 2;
        let i1 = i0 + 1;
        let i2 = i0 + 2;
        let i3 = i0 + 3;
        indices.extend_from_slice(&[i0, i2, i1, i1, i2, i3]);
    }
    MeshData::new(verts, indices)
}

/// Populates the stepped stone-and-brass dais and distant twilight courtyard colonnade/arch.
pub(super) fn build_courtyard_stage(scene: &mut Scene) {
    let (stone_albedo, stone_normal) = stage_stone_textures();
    let stone_tex = scene.add_texture(stone_albedo);
    let stone_nrm = scene.add_texture(stone_normal);

    let dais_stone = StandardMaterial::from_hex(0xd6deec)
        .with_albedo_map(stone_tex)
        .with_normal_map(stone_nrm)
        .with_normal_scale(0.65)
        .with_roughness(0.56)
        .with_metallic(0.05);
    let dark_plinth = StandardMaterial::from_hex(0x283142)
        .with_normal_map(stone_nrm)
        .with_normal_scale(0.4)
        .with_uv_scale(6.0, 6.0)
        .with_roughness(0.72)
        .with_metallic(0.08);
    let pillar_stone = StandardMaterial::from_hex(0x5a657a)
        .with_albedo_map(stone_tex)
        .with_normal_map(stone_nrm)
        .with_normal_scale(0.45)
        .with_uv_scale(2.0, 4.0)
        .with_roughness(0.68);
    let brass = StandardMaterial::metal_hex(0xd8a852, 0.28).with_rim(0.30);
    let sconce_glow = StandardMaterial::from_hex(0xffb85c)
        .with_emissive(3.2)
        .with_roughness(0.2);

    // Lower courtyard plaza receding into twilight fog.
    scene.add(
        Mesh::new(BoxGeometry::new(34.0, 0.24, 34.0), dark_plinth)
            .with_name("courtyard-plaza")
            .with_xyz(0.0, -0.28, -3.5),
    );

    // Dais foundation plinth + recessed brass perimeter trim molding (strictly below `y = 0.0`
    // so it frames the outer vertical curb without ever intersecting the top stone tiles).
    scene.add(
        Mesh::new(BoxGeometry::new(4.54, 0.18, 4.14), dark_plinth)
            .with_name("dais-foundation")
            .with_xyz(0.0, -0.095, 0.0),
    );
    scene.add(
        Mesh::new(BoxGeometry::new(4.62, 0.032, 4.22), brass)
            .with_name("dais-brass-molding")
            .with_xyz(0.0, -0.042, 0.0),
    );

    // Sculpted stepped terrace matching `stage_height(x, z)`.
    scene.add(Mesh::new(build_stage_mesh().into(), dais_stone).with_name("stage-floor"));

    // Inlaid burnished-brass step nosing hugging the terrace step crest from back to front.
    scene.add(Mesh::new(build_step_nosing_mesh().into(), brass).with_name("step-brass-nosing"));

    // Background courtyard archway & flanking pillars framing the character cleanly inside view.
    let arch_z = -3.85_f32;
    for (idx, &px) in [-1.62_f32, 1.62_f32].iter().enumerate() {
        scene.add(
            Mesh::new(CylinderGeometry::new(0.23, 0.27, 0.30, 24), dark_plinth)
                .with_name(format!("arch-plinth-{idx}"))
                .with_xyz(px, -0.01, arch_z),
        );
        scene.add(
            Mesh::new(CylinderGeometry::new(0.16, 0.19, 2.15, 24), pillar_stone)
                .with_name(format!("arch-pillar-{idx}"))
                .with_xyz(px, 1.20, arch_z),
        );
        for (ring_i, ry) in [(0, 0.15_f32), (1, 2.26_f32)] {
            scene.add(
                Mesh::new(TorusGeometry::new(0.19, 0.022, 12, 28), brass)
                    .with_name(format!("arch-ring-{idx}-{ring_i}"))
                    .with_xyz(px, ry, arch_z)
                    .with_rotation(Quat::from_rotation_x(FRAC_PI_2)),
            );
        }
        // Warm amber courtyard sconce lantern on each main arch pillar.
        scene.add(
            Mesh::new(SphereGeometry::new(0.058, 16), sconce_glow)
                .with_name(format!("arch-sconce-{idx}"))
                .with_xyz(px, 1.72, arch_z + 0.24),
        );
        scene.add(
            Mesh::new(TorusGeometry::new(0.086, 0.011, 10, 22), brass)
                .with_name(format!("arch-sconce-cage-{idx}"))
                .with_xyz(px, 1.72, arch_z + 0.24),
        );
    }

    // Segmental stone & brass arch spanning the two inner pillars overhead (`apex ~ 2.96`).
    let arch_segs = 9usize;
    for i in 0..arch_segs {
        let t = (i as f32 + 0.5) / arch_segs as f32;
        let ang = (t - 0.5) * 2.12;
        let r = 1.98_f32;
        let ax = ang.sin() * r;
        let ay = 1.44 + ang.cos() * r * 0.76;
        scene.add(
            Mesh::new(BoxGeometry::new(0.46, 0.21, 0.32), pillar_stone)
                .with_name(format!("arch-voussoir-{i}"))
                .with_xyz(ax, ay, arch_z)
                .with_rotation(Quat::from_rotation_z(-ang * 0.78)),
        );
    }
    scene.add(
        Mesh::new(BoxGeometry::new(0.24, 0.28, 0.36), brass)
            .with_name("arch-keystone-trim")
            .with_xyz(0.0, 2.96, arch_z),
    );

    // Outer receding colonnade pillars + low stone balustrade wall.
    scene.add(
        Mesh::new(BoxGeometry::new(9.2, 0.38, 0.28), dark_plinth)
            .with_name("courtyard-parapet")
            .with_xyz(0.0, 0.03, -4.75),
    );
    for (idx, &ox) in [-3.55_f32, 3.55_f32].iter().enumerate() {
        scene.add(
            Mesh::new(CylinderGeometry::new(0.15, 0.18, 2.05, 20), pillar_stone)
                .with_name(format!("outer-pillar-{idx}"))
                .with_xyz(ox, 0.92, -4.75),
        );
    }
}
