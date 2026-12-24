//! Sculpted rolling stone causeway, terraced overlook, ashlar & earth procedural textures, and
//! golden-hour ruin pillars for the `character-lab` showcase scene.

use std::f32::consts::{FRAC_PI_2, PI, TAU};

use relic_core::glam::{Quat, Vec2, Vec3};
use relic_core::math::hash;
use relic_core::{
    BoxGeometry, CylinderGeometry, Mesh, MeshData, Scene, SphereGeometry, StandardMaterial,
    Texture2D, TorusGeometry, Vertex,
};

/// Exact analytical heightfield `y(x, z)` shared 1:1 between the rendered 3D stone terrain mesh
/// and [`relic_character::CreatureAnimator`]'s multi-leg Two-Bone IK ground queries.
#[inline]
pub(super) fn terrain_height(x: f32, z: f32) -> f32 {
    let r2 = x * x + z * z;
    // Visibly sculpted rolling hills & terraced stone knoll along the patrol loop (`±0.42 m` relief)
    // so multi-leg Two-Bone IK and Center-of-Mass pitch/roll leveling stand out clearly.
    let envelope = (-r2 / 16.0).exp();
    let hill_west = 0.36 * (-((x + 1.15) * (x + 1.15) + (z - 0.10) * (z - 0.10)) / 2.1).exp();
    let hill_north = 0.28 * (-((x - 0.75) * (x - 0.75) + (z + 1.10) * (z + 1.10)) / 2.3).exp();
    let basin_east = -0.11 * (-((x - 1.10) * (x - 1.10) + (z - 0.45) * (z - 0.45)) / 1.8).exp();
    let undulation = 0.085 * (x * 1.10 + 0.35).sin() * (z * 1.05 - 0.15).cos() * envelope;
    let raw = hill_west + hill_north + basin_east + undulation;
    let terrace = raw + 0.028 * (raw * 16.0).sin() * envelope;
    terrace.max(-0.14)
}

/// Analytical finite-difference unit normal of [`terrain_height`].
#[inline]
pub(super) fn terrain_normal(x: f32, z: f32) -> Vec3 {
    const E: f32 = 0.04;
    let dx = (terrain_height(x + E, z) - terrain_height(x - E, z)) / (2.0 * E);
    let dz = (terrain_height(x, z + E) - terrain_height(x, z - E)) / (2.0 * E);
    Vec3::new(-dx, 1.0, -dz).normalize_or(Vec3::Y)
}

/// Closed oval patrol trajectory `(world_xz, unit_tangent_xz)` parameterized by arc progress `theta`.
#[inline]
pub(super) fn patrol_point_and_yaw(theta: f32) -> (Vec2, f32) {
    // Oval loop centered slightly near foreground so `--ui-snap` at `theta_0` frames a crisp 3/4 hero view.
    const RX: f32 = 1.28;
    const RZ: f32 = 0.98;
    let (s, c) = theta.sin_cos();
    let pos = Vec2::new(-RX * c + 0.05, RZ * s - 0.10);
    let vel = Vec2::new(RX * s, RZ * c).normalize_or(Vec2::Y);
    // Right-handed +Y yaw where yaw = 0 faces +Z and yaw = +PI/2 faces +X.
    let yaw = vel.x.atan2(vel.y);
    (pos, yaw)
}

/// Builds the subdivided `56 × 56` sculpted courtyard terrain mesh matching [`terrain_height`].
fn build_terrain_mesh() -> MeshData {
    const N: u16 = 56;
    const HALF: f32 = 4.6;
    let stride = N + 1;
    let mut verts = Vec::with_capacity(usize::from(stride) * usize::from(stride));
    let mut indices = Vec::with_capacity(usize::from(N) * usize::from(N) * 6);

    for iz in 0..=N {
        let vz = f32::from(iz) / f32::from(N);
        let z = -HALF + vz * (HALF * 2.0);
        for ix in 0..=N {
            let vx = f32::from(ix) / f32::from(N);
            let x = -HALF + vx * (HALF * 2.0);
            let y = terrain_height(x, z);
            let n = terrain_normal(x, z);
            verts.push(Vertex::new(
                [x, y, z],
                n.to_array(),
                [(x + HALF) * 0.85, (z + HALF) * 0.85],
            ));
        }
    }

    for iz in 0..N {
        for ix in 0..N {
            let i0 = iz * stride + ix;
            let i1 = i0 + 1;
            let i2 = i0 + stride;
            let i3 = i2 + 1;
            indices.extend_from_slice(&[i0, i2, i1, i1, i2, i3]);
        }
    }
    let mut mesh = MeshData::new(verts, indices);
    mesh.optimize_vertex_cache();
    mesh
}

fn courtyard_stone_textures() -> (Texture2D, Texture2D) {
    const SIDE: u32 = 256;
    let mut rgba = Vec::with_capacity((SIDE * SIDE * 4) as usize);
    let mut h_buf = vec![0.5_f32; (SIDE * SIDE) as usize];

    for y in 0..SIDE {
        let row = y / 64;
        let stagger = (row % 2) * 32;
        for x in 0..SIDE {
            let sx = (x + stagger) % SIDE;
            let gx = sx % 64;
            let gy = y % 64;
            let seam = !(3..=61).contains(&gx) || !(3..=61).contains(&gy);
            let bevel = !(6..=58).contains(&gx) || !(6..=58).contains(&gy);
            let block_id = ((sx / 64) * 23 + row * 41) as i32;
            let block_var = (hash(block_id, 17) - 0.5) * 18.0;
            let grain = (hash((x * 13 + y * 29) as i32, 71) - 0.5) * 11.0;

            let h = if seam {
                0.16
            } else if bevel {
                0.38
            } else {
                0.58 + grain * 0.012
            };
            h_buf[(y * SIDE + x) as usize] = h;

            // Warm golden-hour sandstone / travertine slate palette.
            let lum = if seam {
                44.0
            } else {
                112.0 + block_var + grain
            };
            rgba.extend_from_slice(&[
                (lum * 1.04).clamp(0.0, 255.0) as u8,
                (lum * 0.98).clamp(0.0, 255.0) as u8,
                (lum * 0.90).clamp(0.0, 255.0) as u8,
                255,
            ]);
        }
    }

    let mut nrm_rgba = Vec::with_capacity((SIDE * SIDE * 4) as usize);
    let mask = SIDE - 1;
    for y in 0..SIDE {
        for x in 0..SIDE {
            let h_l = h_buf[(y * SIDE + ((x + SIDE - 1) & mask)) as usize];
            let h_r = h_buf[(y * SIDE + ((x + 1) & mask)) as usize];
            let h_d = h_buf[(((y + SIDE - 1) & mask) * SIDE + x) as usize];
            let h_u = h_buf[(((y + 1) & mask) * SIDE + x) as usize];
            let n = Vec3::new((h_l - h_r) * 2.0, (h_d - h_u) * 2.0, 1.0).normalize();
            nrm_rgba.extend_from_slice(&[
                ((n.x * 0.5 + 0.5) * 255.0) as u8,
                ((n.y * 0.5 + 0.5) * 255.0) as u8,
                ((n.z * 0.5 + 0.5) * 255.0) as u8,
                255,
            ]);
        }
    }

    (
        Texture2D::from_rgba8(SIDE, SIDE, rgba).with_anisotropy(8),
        Texture2D::from_linear_rgba8(SIDE, SIDE, nrm_rgba).with_anisotropy(4),
    )
}

/// Populates the sculpted terrain courtyard, brass patrol markers, and background colonnade.
pub(super) fn build_character_lab_stage(scene: &mut Scene) {
    let (albedo_tex, normal_tex) = courtyard_stone_textures();
    let stone_alb = scene.add_texture(albedo_tex);
    let stone_nrm = scene.add_texture(normal_tex);

    let terrain_mat = StandardMaterial::from_hex(0xc9c2b4)
        .with_albedo_map(stone_alb)
        .with_normal_map(stone_nrm)
        .with_normal_scale(0.65)
        .with_roughness(0.64)
        .with_metallic(0.04);

    let dark_slate = StandardMaterial::from_hex(0x2a3140)
        .with_normal_map(stone_nrm)
        .with_normal_scale(0.45)
        .with_uv_scale(5.0, 5.0)
        .with_roughness(0.74)
        .with_metallic(0.08);

    let pillar_mat = StandardMaterial::from_hex(0x7c786e)
        .with_albedo_map(stone_alb)
        .with_normal_map(stone_nrm)
        .with_uv_scale(1.8, 3.6)
        .with_roughness(0.66);

    let brass = StandardMaterial::metal_hex(0xdca954, 0.26).with_rim(0.32);
    let amber_glow = StandardMaterial::from_hex(0xffb958)
        .with_emissive(2.8)
        .with_roughness(0.18);
    let cyan_gem = StandardMaterial::from_hex(0x4fd2ff)
        .with_emissive(1.8)
        .with_roughness(0.20);

    // Outer sunken plaza & sculpted undulating terrain causeway.
    scene.add(
        Mesh::new(BoxGeometry::new(34.0, 0.24, 34.0), dark_slate)
            .with_name("lab-outer-plaza")
            .with_xyz(0.0, -0.22, -1.5),
    );
    scene.add(Mesh::new(build_terrain_mesh().into(), terrain_mat).with_name("lab-terrain"));

    // Inlaid brass & azure patrol track markers sitting flush on `terrain_height(x, z)`.
    let marker_count = 24_usize;
    for i in 0..marker_count {
        let theta = (i as f32 / marker_count as f32) * TAU;
        let (xz, yaw) = patrol_point_and_yaw(theta);
        let y = terrain_height(xz.x, xz.y);
        let n = terrain_normal(xz.x, xz.y);
        let rot = Quat::from_rotation_arc(Vec3::Y, n) * Quat::from_rotation_y(yaw);

        scene.add(
            Mesh::new(BoxGeometry::new(0.075, 0.008, 0.115), brass)
                .with_name(format!("lab-track-brass-{i}"))
                .with_xyz(xz.x, y + 0.003, xz.y)
                .with_rotation(rot),
        );
        if i % 2 == 0 {
            scene.add(
                Mesh::new(BoxGeometry::new(0.032, 0.010, 0.065), cyan_gem)
                    .with_name(format!("lab-track-gem-{i}"))
                    .with_xyz(xz.x, y + 0.0045, xz.y)
                    .with_rotation(rot),
            );
        }
    }

    // Background framing sanctuary colonnade & warm brazier beacons.
    let pillar_coords = [
        (-2.65_f32, -2.55_f32, 2.25_f32),
        (-1.05, -3.35, 2.65),
        (1.05, -3.35, 2.65),
        (2.65, -2.55, 2.25),
    ];
    for (idx, &(px, pz, ph)) in pillar_coords.iter().enumerate() {
        let gy = terrain_height(px, pz);
        scene.add(
            Mesh::new(CylinderGeometry::new(0.24, 0.28, 0.26, 20), dark_slate)
                .with_name(format!("lab-pillar-base-{idx}"))
                .with_xyz(px, gy + 0.10, pz),
        );
        scene.add(
            Mesh::new(CylinderGeometry::new(0.16, 0.19, ph, 20), pillar_mat)
                .with_name(format!("lab-pillar-{idx}"))
                .with_xyz(px, gy + 0.22 + ph * 0.5, pz),
        );
        scene.add(
            Mesh::new(TorusGeometry::new(0.19, 0.022, 10, 24), brass)
                .with_name(format!("lab-pillar-collar-{idx}"))
                .with_xyz(px, gy + 0.22 + ph, pz)
                .with_rotation(Quat::from_rotation_x(FRAC_PI_2)),
        );
        if idx == 0 || idx == 3 {
            let sy = gy + 1.55;
            scene.add(
                Mesh::new(SphereGeometry::new(0.062, 16), amber_glow)
                    .with_name(format!("lab-brazier-orb-{idx}"))
                    .with_xyz(px, sy, pz + 0.24),
            );
            scene.add(
                Mesh::new(TorusGeometry::new(0.090, 0.011, 10, 22), brass)
                    .with_name(format!("lab-brazier-ring-{idx}"))
                    .with_xyz(px, sy, pz + 0.24)
                    .with_rotation(Quat::from_rotation_x(PI * 0.25)),
            );
        }
    }

    // Center ground astrolabe ring inlay tilted flush to the local hillside normal.
    let cy = terrain_height(0.05, -0.10);
    let cn = terrain_normal(0.05, -0.10);
    let ring_rot = Quat::from_rotation_arc(Vec3::Y, cn) * Quat::from_rotation_x(FRAC_PI_2);
    scene.add(
        Mesh::new(TorusGeometry::new(0.42, 0.013, 10, 36), brass)
            .with_name("lab-center-medallion")
            .with_xyz(0.05, cy + 0.016, -0.10)
            .with_rotation(ring_rot),
    );

    // Enclosing curved stone amphitheater parapet wall & archway lintel framing the horizon cleanly.
    let wall_segs = 11_usize;
    for i in 0..wall_segs {
        let u = (i as f32 / (wall_segs - 1) as f32) - 0.5;
        let ang = u * 1.75;
        let rad = 4.35_f32;
        let wx = ang.sin() * rad;
        let wz = -ang.cos() * rad + 0.35;
        let wy = terrain_height(wx, wz);
        scene.add(
            Mesh::new(BoxGeometry::new(0.84, 0.52, 0.28), dark_slate)
                .with_name(format!("lab-parapet-{i}"))
                .with_xyz(wx, wy + 0.18, wz)
                .with_rotation(Quat::from_rotation_y(-ang)),
        );
        scene.add(
            Mesh::new(BoxGeometry::new(0.86, 0.035, 0.32), brass)
                .with_name(format!("lab-parapet-coping-{i}"))
                .with_xyz(wx, wy + 0.45, wz)
                .with_rotation(Quat::from_rotation_y(-ang)),
        );
    }

    // Archway lintel spanning the two inner pillars.
    let arch_segs = 7_usize;
    for i in 0..arch_segs {
        let t = (i as f32 + 0.5) / (arch_segs as f32);
        let ang = (t - 0.5) * 1.45;
        let ax = ang.sin() * 1.55;
        let ay = 2.48 + ang.cos() * 0.62;
        scene.add(
            Mesh::new(BoxGeometry::new(0.42, 0.20, 0.30), pillar_mat)
                .with_name(format!("lab-arch-voussoir-{i}"))
                .with_xyz(ax, ay, -3.35)
                .with_rotation(Quat::from_rotation_z(-ang * 0.72)),
        );
    }
}
