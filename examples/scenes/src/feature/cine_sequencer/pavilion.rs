//! Procedural PBR textures, golden-hour colonnade pavilion geometry, kinetic Helios Orrery
//! sculpture, and miniature 3D cinema camera rig for [`super::CineSequencerScene`].

use std::f32::consts::TAU;

use relic_core::glam::{Quat, Vec3};
use relic_core::math::hash;
use relic_core::{
    AmbientLight, AtmosphereConfig, BoxGeometry, CylinderGeometry, DirectionalLight, Group,
    HemisphereLight, Mesh, NodeId, PhysicalMaterial, PointLight, Scene, SphereGeometry,
    StandardMaterial, Texture2D, TextureFilter, TextureWrap, TorusGeometry, Transform,
};

pub(super) const BACKGROUND_HEX: u32 = 0x181310;
const TEX_SIDE: usize = 256;

fn value_noise(x: f32, y: f32, period: i32, seed: i32) -> f32 {
    let (ix, iy) = (x.floor() as i32, y.floor() as i32);
    let (fx, fy) = (x - x.floor(), y - y.floor());
    let corner = |dx: i32, dy: i32| {
        hash(
            (ix + dx).rem_euclid(period) + (iy + dy).rem_euclid(period) * period,
            seed,
        )
    };
    let (sx, sy) = (fx * fx * (3.0 - 2.0 * fx), fy * fy * (3.0 - 2.0 * fy));
    let top = corner(0, 0) + (corner(1, 0) - corner(0, 0)) * sx;
    let bot = corner(0, 1) + (corner(1, 1) - corner(0, 1)) * sx;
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

fn wrap_repeat(tex: Texture2D) -> Texture2D {
    tex.with_wrap(TextureWrap::Repeat)
        .with_filter(TextureFilter::Linear)
        .with_anisotropy(8)
}

fn normal_from_height(height: &[f32], side: usize, strength: f32) -> Texture2D {
    let mut normal = vec![0_u8; side * side * 4];
    for y in 0..side {
        let (ym, yp) = ((y + side - 1) % side, (y + 1) % side);
        for x in 0..side {
            let (xm, xp) = ((x + side - 1) % side, (x + 1) % side);
            let dx = (height[y * side + xp] - height[y * side + xm]) * strength;
            let dy = (height[yp * side + x] - height[ym * side + x]) * strength;
            let n = Vec3::new(-dx, -dy, 1.0).normalize();
            let idx = (y * side + x) * 4;
            normal[idx] = ((n.x * 0.5 + 0.5) * 255.0).round() as u8;
            normal[idx + 1] = ((n.y * 0.5 + 0.5) * 255.0).round() as u8;
            normal[idx + 2] = ((n.z * 0.5 + 0.5) * 255.0).round() as u8;
            normal[idx + 3] = 255;
        }
    }
    wrap_repeat(Texture2D::from_linear_rgba8(
        side as u32,
        side as u32,
        normal,
    ))
}

/// Polished warm travertine marble slabs with dark bronze/obsidian grout seams `(albedo, normal, roughness)`.
fn build_travertine_textures() -> (Texture2D, Texture2D, Texture2D) {
    let mut albedo = vec![0_u8; TEX_SIDE * TEX_SIDE * 4];
    let mut rough = vec![0_u8; TEX_SIDE * TEX_SIDE * 4];
    let mut height = vec![0.5_f32; TEX_SIDE * TEX_SIDE];
    let tiles = 4_usize;
    let tile_px = TEX_SIDE / tiles;

    for y in 0..TEX_SIDE {
        let (ty, ly) = (y / tile_px, y % tile_px);
        let stagger = if (ty & 1) == 1 { tile_px / 2 } else { 0 };
        for x in 0..TEX_SIDE {
            let sx = (x + stagger) % TEX_SIDE;
            let (tx, lx) = (sx / tile_px, sx % tile_px);
            let seam = ly < 2 || lx < 2;
            let vein_f = fbm2(x, y, 6, 4, 37);
            let fine = fbm2(x, y, 24, 2, 83);
            let vein = ((x as f32 / TEX_SIDE as f32 * 3.0 + vein_f * 2.4) * TAU).sin() * 0.5 + 0.5;
            let slab_tint = hash((ty * tiles + tx) as i32, 131);

            height[y * TEX_SIDE + x] = if seam {
                0.16
            } else {
                0.62 + vein * 0.14 + fine * 0.08
            };
            let idx = (y * TEX_SIDE + x) * 4;
            if seam {
                albedo[idx] = 44;
                albedo[idx + 1] = 38;
                albedo[idx + 2] = 33;
                albedo[idx + 3] = 255;
                let r = 195_u8;
                rough[idx..idx + 4].copy_from_slice(&[r, r, r, 255]);
            } else {
                let shade = 0.78 + slab_tint * 0.14 + (vein - 0.5) * 0.18 + (fine - 0.5) * 0.08;
                albedo[idx] = (176.0 * shade).clamp(0.0, 255.0) as u8;
                albedo[idx + 1] = (152.0 * shade).clamp(0.0, 255.0) as u8;
                albedo[idx + 2] = (126.0 * shade).clamp(0.0, 255.0) as u8;
                albedo[idx + 3] = 255;
                let r =
                    ((0.22 + (1.0 - vein) * 0.16 + fine * 0.08) * 255.0).clamp(32.0, 150.0) as u8;
                rough[idx..idx + 4].copy_from_slice(&[r, r, r, 255]);
            }
        }
    }

    (
        wrap_repeat(Texture2D::from_rgba8(
            TEX_SIDE as u32,
            TEX_SIDE as u32,
            albedo,
        )),
        normal_from_height(&height, TEX_SIDE, 2.8),
        wrap_repeat(Texture2D::from_linear_rgba8(
            TEX_SIDE as u32,
            TEX_SIDE as u32,
            rough,
        )),
    )
}

/// Fluted warm golden-ochre limestone masonry `(albedo, normal)` for classical colonnade columns
/// and architraves.
fn build_limestone_textures() -> (Texture2D, Texture2D) {
    let mut albedo = vec![0_u8; TEX_SIDE * TEX_SIDE * 4];
    let mut height = vec![0.5_f32; TEX_SIDE * TEX_SIDE];
    let flutes = 16.0_f32;

    for y in 0..TEX_SIDE {
        let course_seam = (y % (TEX_SIDE / 4)) < 2;
        for x in 0..TEX_SIDE {
            let u = x as f32 / TEX_SIDE as f32;
            let flute = (u * flutes * TAU).cos() * 0.5 + 0.5;
            let grain = fbm2(x, y, 12, 3, 197);
            height[y * TEX_SIDE + x] = if course_seam {
                0.18
            } else {
                0.45 + flute * 0.34 + grain * 0.14
            };
            let shade = if course_seam {
                0.48
            } else {
                0.76 + flute * 0.16 + (grain - 0.5) * 0.16
            };
            let idx = (y * TEX_SIDE + x) * 4;
            albedo[idx] = (196.0 * shade).clamp(0.0, 255.0) as u8;
            albedo[idx + 1] = (162.0 * shade).clamp(0.0, 255.0) as u8;
            albedo[idx + 2] = (122.0 * shade).clamp(0.0, 255.0) as u8;
            albedo[idx + 3] = 255;
        }
    }

    (
        wrap_repeat(Texture2D::from_rgba8(
            TEX_SIDE as u32,
            TEX_SIDE as u32,
            albedo,
        )),
        normal_from_height(&height, TEX_SIDE, 3.4),
    )
}

/// Fine radial brushed gold / bronze normal map for kinetic astrolabe rings.
fn build_brushed_metal_normal() -> Texture2D {
    const SIDE: usize = 128;
    let mut height = vec![0.5_f32; SIDE * SIDE];
    for y in 0..SIDE {
        for x in 0..SIDE {
            let streak = ((y as f32 / SIDE as f32) * 28.0 * TAU).sin() * 0.25;
            let micro = hash((y * 7 + x / 8) as i32, 311) * 0.35;
            height[y * SIDE + x] = 0.35 + streak + micro;
        }
    }
    normal_from_height(&height, SIDE, 1.4)
}

/// Scene node handles animated by [`super::CineSequencerScene::step`].
#[derive(Clone, Copy, Debug)]
pub(super) struct PavilionHandles {
    pub(super) ring_outer: NodeId,
    pub(super) ring_mid: NodeId,
    pub(super) ring_inner: NodeId,
    pub(super) core_orb: NodeId,
    pub(super) finial_ring: NodeId,
    pub(super) cam_rig_group: Group,
}

/// Builds the golden-hour Helios Orrery sculpture pavilion and returns `(scene, handles)`.
pub(super) fn build_pavilion_scene() -> (Scene, PavilionHandles) {
    let sun_dir = Vec3::new(-0.74, 0.32, -0.59).normalize();
    let mut scene = Scene::new()
        .with_background(BACKGROUND_HEX)
        .with_atmosphere(
            AtmosphereConfig::golden_hour()
                .with_turbidity(2.65)
                .with_rayleigh(1.48)
                .with_mie_coefficient(0.0042)
                .with_mie_directional_g(0.80)
                .with_exposure(0.60),
        )
        .with_ambient_light(AmbientLight::new(0x7c98c2, 0.14))
        .with_hemisphere_light(HemisphereLight::new(0x8db4e8, 0x2b1d13, 0.32))
        .with_directional_light(
            DirectionalLight::new(sun_dir, 2.45)
                .with_color_hex(0xffcf96)
                .with_cast_shadow(true)
                .with_csm(2, 34.0),
        );
    scene.studio_fill_intensity = 0.0;

    let (trav_a, trav_n, trav_r) = build_travertine_textures();
    let (lime_a, lime_n) = build_limestone_textures();
    let trav_albedo = scene.add_texture(trav_a);
    let trav_normal = scene.add_texture(trav_n);
    let trav_rough = scene.add_texture(trav_r);
    let lime_albedo = scene.add_texture(lime_a);
    let lime_normal = scene.add_texture(lime_n);
    let metal_normal = scene.add_texture(build_brushed_metal_normal());

    let court_mat = StandardMaterial::from_hex(0xd8cfc4)
        .with_albedo_map(trav_albedo)
        .with_normal_map(trav_normal)
        .with_roughness_map(trav_rough)
        .with_roughness(0.36)
        .with_uv_scale(7.0, 7.0);
    let outer_terrace_mat = StandardMaterial::from_hex(0x4a433d)
        .with_albedo_map(trav_albedo)
        .with_normal_map(trav_normal)
        .with_roughness(0.78)
        .with_uv_scale(14.0, 14.0);
    let stone_mat = StandardMaterial::from_hex(0xffffff)
        .with_albedo_map(lime_albedo)
        .with_normal_map(lime_normal)
        .with_roughness(0.68)
        .with_uv_scale(1.0, 2.5);
    let beam_mat = StandardMaterial::from_hex(0xf5e8d6)
        .with_albedo_map(lime_albedo)
        .with_normal_map(lime_normal)
        .with_roughness(0.64)
        .with_uv_scale(2.2, 0.8);
    let obsidian_mat = StandardMaterial::obsidian()
        .with_normal_map(trav_normal)
        .with_roughness(0.20)
        .with_clearcoat(0.45, 0.14)
        .with_uv_scale(2.0, 2.0);
    let brushed_gold = StandardMaterial::gold()
        .with_normal_map(metal_normal)
        .with_roughness(0.18)
        .with_clearcoat(0.35, 0.12)
        .with_uv_scale(4.0, 2.0);
    let patina_bronze = StandardMaterial::from_hex(0x8c6239)
        .with_metallic(0.86)
        .with_roughness(0.34)
        .with_normal_map(metal_normal)
        .with_uv_scale(3.0, 3.0);

    // 1. Ground terrace & stepped sanctuary court.
    scene.add(
        Mesh::new(BoxGeometry::new(36.0, 0.24, 36.0), outer_terrace_mat)
            .with_name("Outer Terrace")
            .with_xyz(0.0, -0.22, 0.0),
    );
    scene.add(
        Mesh::new(CylinderGeometry::uniform(8.2, 0.20, 64), court_mat)
            .with_name("Pavilion Court")
            .with_xyz(0.0, -0.04, 0.0),
    );
    scene.add(
        Mesh::new(TorusGeometry::new(6.8, 0.05, 14, 96), brushed_gold)
            .with_name("Court Brass Inlay")
            .with_xyz(0.0, 0.065, 0.0)
            .with_rotation(Quat::from_rotation_x(std::f32::consts::FRAC_PI_2)),
    );

    // 2. Horseshoe classical colonnade framing the golden-hour sun (-Z horizon) while leaving +Z open.
    const COL_COUNT: usize = 9;
    const COL_RADIUS: f32 = 6.8;
    const COL_HEIGHT: f32 = 4.3;
    let start_ang = -2.22_f32;
    let end_ang = 2.22_f32;
    let mut col_tops = Vec::with_capacity(COL_COUNT);
    for i in 0..COL_COUNT {
        let frac = i as f32 / (COL_COUNT - 1) as f32;
        let ang = start_ang + (end_ang - start_ang) * frac;
        let x = ang.sin() * COL_RADIUS;
        let z = -ang.cos() * COL_RADIUS;
        col_tops.push(Vec3::new(x, COL_HEIGHT + 0.42, z));

        let col_grp = scene.add_group(
            format!("Colonnade Pier {}", i + 1),
            Transform::from_xyz(x, 0.06, z),
        );
        scene.add_mesh_to(
            col_grp,
            Mesh::new(BoxGeometry::new(0.86, 0.28, 0.86), stone_mat)
                .with_name("Column Plinth")
                .with_xyz(0.0, 0.14, 0.0),
        );
        scene.add_mesh_to(
            col_grp,
            Mesh::new(CylinderGeometry::new(0.28, 0.33, COL_HEIGHT, 28), stone_mat)
                .with_name("Fluted Column")
                .with_xyz(0.0, 0.28 + COL_HEIGHT * 0.5, 0.0),
        );
        scene.add_mesh_to(
            col_grp,
            Mesh::new(BoxGeometry::new(0.82, 0.24, 0.82), stone_mat)
                .with_name("Column Capital")
                .with_xyz(0.0, 0.28 + COL_HEIGHT + 0.12, 0.0),
        );
    }
    // Architrave beams linking adjacent columns along the crescent.
    for pair in col_tops.windows(2) {
        let mid = (pair[0] + pair[1]) * 0.5;
        let span = pair[0].distance(pair[1]);
        let dir = (pair[1] - pair[0]).normalize_or(Vec3::X);
        let yaw = (-dir.z).atan2(dir.x);
        scene.add(
            Mesh::new(BoxGeometry::new(span + 0.45, 0.38, 0.68), beam_mat)
                .with_name("Architrave Lintel")
                .with_position(mid + Vec3::Y * 0.24)
                .with_rotation(Quat::from_rotation_y(yaw)),
        );
    }

    // 3. Centerpiece stepped altar & kinetic "Helios Orrery" sculpture.
    let altar = scene.add_group("Helios Altar", Transform::IDENTITY);
    scene.add_mesh_to(
        altar,
        Mesh::new(CylinderGeometry::uniform(2.15, 0.24, 48), obsidian_mat)
            .with_name("Altar Lower Step")
            .with_xyz(0.0, 0.18, 0.0),
    );
    scene.add_mesh_to(
        altar,
        Mesh::new(CylinderGeometry::uniform(1.38, 0.52, 48), obsidian_mat)
            .with_name("Altar Pedestal")
            .with_xyz(0.0, 0.56, 0.0),
    );
    scene.add_mesh_to(
        altar,
        Mesh::new(TorusGeometry::new(1.39, 0.045, 16, 64), brushed_gold)
            .with_name("Altar Gold Collar")
            .with_xyz(0.0, 0.82, 0.0)
            .with_rotation(Quat::from_rotation_x(std::f32::consts::FRAC_PI_2)),
    );

    let orrery_center = Vec3::new(0.0, 2.28, 0.0);
    let orrery_root = scene.add_group("Helios Orrery", Transform::from_translation(orrery_center));
    let core_orb = scene.add_mesh_to(
        orrery_root,
        Mesh::new(
            SphereGeometry::new(0.38, 36),
            StandardMaterial::amber_core().with_emissive(2.1),
        )
        .with_name("Helios Sun Core"),
    );
    scene.add_mesh_to(
        orrery_root,
        Mesh::new(
            SphereGeometry::new(0.58, 40),
            PhysicalMaterial::refractive_glass(0xfff1d6, 1.52, 0.04),
        )
        .with_name("Helios Crystal Shell")
        .with_cast_shadow(false),
    );

    let ring_outer = scene.add_group_to(orrery_root, "Outer Gyro Ring", Transform::IDENTITY);
    scene.add_mesh_to(
        ring_outer,
        Mesh::new(TorusGeometry::new(1.48, 0.068, 20, 84), brushed_gold)
            .with_name("Outer Gold Ring"),
    );
    for s in [-1.0_f32, 1.0] {
        scene.add_mesh_to(
            ring_outer,
            Mesh::new(SphereGeometry::new(0.115, 24), brushed_gold)
                .with_name("Outer Ring Moon")
                .with_xyz(s * 1.48, 0.0, 0.0),
        );
    }

    let ring_mid = scene.add_group_to(orrery_root, "Middle Gyro Ring", Transform::IDENTITY);
    scene.add_mesh_to(
        ring_mid,
        Mesh::new(TorusGeometry::new(1.16, 0.058, 20, 76), brushed_gold)
            .with_name("Middle Gold Ring"),
    );
    for s in [-1.0_f32, 1.0] {
        scene.add_mesh_to(
            ring_mid,
            Mesh::new(
                SphereGeometry::new(0.095, 20),
                StandardMaterial::copper().with_roughness(0.20),
            )
            .with_name("Middle Ring Satellite")
            .with_xyz(0.0, s * 1.16, 0.0),
        );
    }

    let ring_inner = scene.add_group_to(orrery_root, "Inner Gyro Ring", Transform::IDENTITY);
    scene.add_mesh_to(
        ring_inner,
        Mesh::new(TorusGeometry::new(0.86, 0.048, 18, 68), brushed_gold)
            .with_name("Inner Gold Ring"),
    );

    // 4. Foreground bronze astrolabe finial pedestal (Shot 3 rack-focus foreground subject).
    let finial_pos = Vec3::new(2.22, 0.06, 2.52);
    let finial_grp = scene.add_group(
        "Sundial Finial Pedestal",
        Transform::from_translation(finial_pos),
    );
    scene.add_mesh_to(
        finial_grp,
        Mesh::new(CylinderGeometry::new(0.22, 0.30, 1.26, 28), patina_bronze)
            .with_name("Bronze Finial Column")
            .with_xyz(0.0, 0.63, 0.0),
    );
    let finial_ring = scene.add_group_to(
        finial_grp,
        "Sundial Armillary Finial",
        Transform::from_xyz(0.0, 1.56, 0.0),
    );
    scene.add_mesh_to(
        finial_ring,
        Mesh::new(TorusGeometry::new(0.26, 0.032, 16, 48), brushed_gold)
            .with_name("Finial Gold Ring"),
    );
    scene.add_mesh_to(
        finial_ring,
        Mesh::new(
            SphereGeometry::new(0.09, 24),
            StandardMaterial::amber_core().with_emissive(1.6),
        )
        .with_name("Finial Sun Bead"),
    );

    // 5. Flanking warm flame braziers & motivated amber point lights.
    for (i, bx) in [-3.35_f32, 3.35].into_iter().enumerate() {
        let bz = -2.35_f32;
        let bgrp = scene.add_group(
            format!("Sanctuary Brazier {}", i + 1),
            Transform::from_xyz(bx, 0.06, bz),
        );
        scene.add_mesh_to(
            bgrp,
            Mesh::new(CylinderGeometry::new(0.32, 0.22, 0.92, 24), patina_bronze)
                .with_name("Brazier Tripod")
                .with_xyz(0.0, 0.46, 0.0),
        );
        scene.add_mesh_to(
            bgrp,
            Mesh::new(
                SphereGeometry::new(0.18, 20),
                StandardMaterial::amber_core().with_emissive(2.6),
            )
            .with_name("Brazier Ember")
            .with_xyz(0.0, 0.98, 0.0),
        );
        scene.add_point_light(PointLight::new(Vec3::new(bx, 1.35, bz), 0xffa245, 4.2, 9.5));
    }
    // Warm under-glow beneath the central Helios Orrery.
    scene.add_point_light(PointLight::new(
        Vec3::new(0.0, 1.25, 0.0),
        0xffbf66,
        3.6,
        7.5,
    ));

    // 6. Miniature 3D cinema camera rig following `camera_pose` in `Overview Rail` mode.
    let cam_rig_group = scene.add_group("Director Camera Rig", Transform::IDENTITY);
    let rig_body_mat = StandardMaterial::obsidian().with_roughness(0.28);
    scene.add_mesh_to(
        cam_rig_group,
        Mesh::new(BoxGeometry::new(0.24, 0.20, 0.34), rig_body_mat)
            .with_name("Cinema Camera Body")
            .with_xyz(0.0, 0.0, 0.14)
            .with_pickable(false)
            .with_cast_shadow(false),
    );
    for reel_z in [0.06_f32, 0.24] {
        scene.add_mesh_to(
            cam_rig_group,
            Mesh::new(CylinderGeometry::uniform(0.085, 0.055, 20), brushed_gold)
                .with_name("Cinema Film Magazine")
                .with_xyz(0.0, 0.16, reel_z)
                .with_rotation(Quat::from_rotation_z(std::f32::consts::FRAC_PI_2))
                .with_pickable(false)
                .with_cast_shadow(false),
        );
    }
    scene.add_mesh_to(
        cam_rig_group,
        Mesh::new(CylinderGeometry::new(0.065, 0.075, 0.16, 20), brushed_gold)
            .with_name("Cinema Prime Lens")
            .with_xyz(0.0, 0.0, -0.08)
            .with_rotation(Quat::from_rotation_x(std::f32::consts::FRAC_PI_2))
            .with_pickable(false)
            .with_cast_shadow(false),
    );

    let handles = PavilionHandles {
        ring_outer,
        ring_mid,
        ring_inner,
        core_orb,
        finial_ring,
        cam_rig_group,
    };
    (scene, handles)
}
