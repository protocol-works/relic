//! Multi-part architectural district builders (full detail vs single-mesh HLOD proxy) and
//! tactical `12 × 12` world-partition grid/range overlays.

use std::f32::consts::{FRAC_PI_2, FRAC_PI_4, TAU};

use relic_core::glam::{Quat, Vec3};
use relic_core::{
    CellAssetRef, CellCoord, Group, LineSegments, LineVertexData, Mesh, NodeId, Scene, Transform,
    WorldOrigin,
};

use super::assets::ArchipelagoAssets;

#[inline]
fn decode_archetype_and_variation(asset: &CellAssetRef) -> (usize, Quat, f32) {
    let (arch, seed) = match *asset {
        CellAssetRef::Procedural { archetype, seed } => (archetype, seed),
        CellAssetRef::Bundle { .. } => (0, 0x9E37_79B9),
    };
    let kind = (arch as usize) & 3;
    let quarter_turns = ((seed >> 8) & 3) as f32;
    let rot = Quat::from_rotation_y(quarter_turns * FRAC_PI_2);
    let height_scale = 0.86 + (((seed >> 16) & 0xff) as f32 / 255.0) * 0.34;
    (kind, rot, height_scale)
}

/// Spawns a full-detail multi-part island district (`15–19` meshes: terraced island plinth,
/// emerald mossy courtyard, fluted stone colonnades, carved towers, gilded bronze roofs/domes, and
/// warm glowing windows + corner beacons) anchored at double-precision `origin`.
pub(super) fn spawn_detail_district(
    scene: &mut Scene,
    assets: &ArchipelagoAssets,
    coord: CellCoord,
    asset: &CellAssetRef,
    origin: WorldOrigin,
    show_grid: bool,
) -> (Vec<NodeId>, NodeId) {
    let (kind, rot, h_scale) = decode_archetype_and_variation(asset);
    let root = scene.add_group_with_origin(
        format!("cell_detail_{}_{}", coord.x, coord.z),
        origin,
        Transform::IDENTITY,
    );
    let district = scene.add_group_to(
        root,
        "district_arch",
        Transform::IDENTITY.with_rotation(rot),
    );

    // Shared terraced island foundation + emerald moss garden terrace.
    let _ = scene.add_mesh_to(
        district,
        Mesh::new(assets.island_plinth.clone(), assets.mat_stone).with_xyz(0.0, 3.25, 0.0),
    );
    let _ = scene.add_mesh_to(
        district,
        Mesh::new(assets.plaza_terrace.clone(), assets.mat_terrace_moss).with_xyz(0.0, 10.0, 0.0),
    );

    // Four corner plaza braziers.
    for (bx, bz) in [(-46.0, -46.0), (46.0, -46.0), (-46.0, 46.0), (46.0, 46.0)] {
        let _ = scene.add_mesh_to(
            district,
            Mesh::new(assets.lantern_beacon.clone(), assets.mat_warm_window).with_xyz(bx, 16.5, bz),
        );
    }

    match kind {
        0 => build_citadel_detail(scene, assets, district, h_scale),
        1 => build_basilica_detail(scene, assets, district, h_scale),
        2 => build_rotunda_detail(scene, assets, district, h_scale),
        _ => build_monolith_keep_detail(scene, assets, district, h_scale),
    }

    let border = scene.add_mesh_to(
        root,
        Mesh::new(assets.detail_border_frame.clone(), assets.mat_detail_border)
            .with_cast_shadow(false)
            .with_receive_shadow(false)
            .with_transform(Transform::IDENTITY.with_visible(show_grid)),
    );

    (vec![root], border)
}

fn build_citadel_detail(
    scene: &mut Scene,
    assets: &ArchipelagoAssets,
    parent: Group,
    h_scale: f32,
) {
    let tower_h = 54.0 * h_scale;
    let tower_cy = 13.75 + tower_h * 0.5;
    let _ = scene.add_mesh_to(
        parent,
        Mesh::new(assets.sanctum_tower.clone(), assets.mat_stone).with_transform(
            Transform::from_xyz(0.0, tower_cy, 0.0).with_scale(Vec3::new(1.0, h_scale, 1.0)),
        ),
    );
    for frac in [0.34_f32, 0.68] {
        let _ = scene.add_mesh_to(
            parent,
            Mesh::new(assets.window_band_wide.clone(), assets.mat_warm_window).with_xyz(
                0.0,
                13.75 + tower_h * frac,
                0.0,
            ),
        );
    }
    let _ = scene.add_mesh_to(
        parent,
        Mesh::new(assets.window_band_tall.clone(), assets.mat_warm_window)
            .with_xyz(0.0, tower_cy, 0.0),
    );
    let roof_y = 13.75 + tower_h + 12.0;
    let _ = scene.add_mesh_to(
        parent,
        Mesh::new(assets.pyramid_roof.clone(), assets.mat_gilded_roof).with_transform(
            Transform::from_xyz(0.0, roof_y, 0.0).with_rotation(Quat::from_rotation_y(FRAC_PI_4)),
        ),
    );
    let _ = scene.add_mesh_to(
        parent,
        Mesh::new(assets.spire.clone(), assets.mat_gilded_roof).with_xyz(0.0, roof_y + 18.0, 0.0),
    );
    // Six colonnade pillars framing the forecourt.
    for (px, pz) in [
        (-34.0, -34.0),
        (0.0, -38.0),
        (34.0, -34.0),
        (-34.0, 34.0),
        (0.0, 38.0),
        (34.0, 34.0),
    ] {
        let _ = scene.add_mesh_to(
            parent,
            Mesh::new(assets.colonnade_pillar.clone(), assets.mat_stone).with_xyz(px, 27.5, pz),
        );
    }
}

fn build_basilica_detail(
    scene: &mut Scene,
    assets: &ArchipelagoAssets,
    parent: Group,
    h_scale: f32,
) {
    let tower_h = 50.0 * h_scale;
    let cy = 13.75 + tower_h * 0.5;
    for sx in [-28.0_f32, 28.0] {
        let _ = scene.add_mesh_to(
            parent,
            Mesh::new(assets.side_tower.clone(), assets.mat_stone).with_transform(
                Transform::from_xyz(sx, cy, 0.0).with_scale(Vec3::new(1.0, h_scale, 1.0)),
            ),
        );
        let _ = scene.add_mesh_to(
            parent,
            Mesh::new(assets.window_band_wide.clone(), assets.mat_warm_window).with_transform(
                Transform::from_xyz(sx, 13.75 + tower_h * 0.58, 0.0)
                    .with_scale(Vec3::new(0.68, 1.0, 0.74)),
            ),
        );
        let _ = scene.add_mesh_to(
            parent,
            Mesh::new(assets.pyramid_roof.clone(), assets.mat_gilded_roof).with_transform(
                Transform::from_xyz(sx, 13.75 + tower_h + 9.0, 0.0)
                    .with_rotation(Quat::from_rotation_y(FRAC_PI_4))
                    .with_scale(Vec3::new(0.76, 0.75, 0.76)),
            ),
        );
    }
    let _ = scene.add_mesh_to(
        parent,
        Mesh::new(assets.skybridge.clone(), assets.mat_stone).with_xyz(
            0.0,
            13.75 + tower_h * 0.72,
            0.0,
        ),
    );
    for px in [-30.0_f32, -10.0, 10.0, 30.0] {
        for pz in [-34.0_f32, 34.0] {
            let _ = scene.add_mesh_to(
                parent,
                Mesh::new(assets.colonnade_pillar.clone(), assets.mat_stone).with_xyz(px, 27.5, pz),
            );
        }
    }
}

fn build_rotunda_detail(
    scene: &mut Scene,
    assets: &ArchipelagoAssets,
    parent: Group,
    h_scale: f32,
) {
    let drum_h = 34.0 * h_scale;
    let drum_cy = 13.75 + drum_h * 0.5;
    let _ = scene.add_mesh_to(
        parent,
        Mesh::new(assets.rotunda_drum.clone(), assets.mat_stone).with_transform(
            Transform::from_xyz(0.0, drum_cy, 0.0).with_scale(Vec3::new(1.0, h_scale, 1.0)),
        ),
    );
    let dome_y = 13.75 + drum_h;
    let _ = scene.add_mesh_to(
        parent,
        Mesh::new(assets.rotunda_dome.clone(), assets.mat_gilded_roof).with_xyz(0.0, dome_y, 0.0),
    );
    let _ = scene.add_mesh_to(
        parent,
        Mesh::new(assets.spire.clone(), assets.mat_gilded_roof).with_xyz(0.0, dome_y + 32.0, 0.0),
    );
    for i in 0..8_u32 {
        let a = (i as f32 / 8.0) * TAU;
        let r = 42.0_f32;
        let _ = scene.add_mesh_to(
            parent,
            Mesh::new(assets.colonnade_pillar.clone(), assets.mat_stone).with_xyz(
                a.cos() * r,
                27.5,
                a.sin() * r,
            ),
        );
        if i & 1 == 0 {
            let _ = scene.add_mesh_to(
                parent,
                Mesh::new(assets.lantern_beacon.clone(), assets.mat_warm_window).with_xyz(
                    a.cos() * 31.0,
                    13.75 + drum_h * 0.62,
                    a.sin() * 31.0,
                ),
            );
        }
    }
}

fn build_monolith_keep_detail(
    scene: &mut Scene,
    assets: &ArchipelagoAssets,
    parent: Group,
    h_scale: f32,
) {
    for (tx, tz, sx, sy, sz) in [
        (-16.0_f32, -12.0_f32, 0.78_f32, 1.24 * h_scale, 0.78_f32),
        (22.0, 14.0, 0.68, 0.88 * h_scale, 0.74),
        (18.0, -24.0, 0.62, 0.62 * h_scale, 0.62),
    ] {
        let h = 54.0 * sy;
        let cy = 13.75 + h * 0.5;
        let _ = scene.add_mesh_to(
            parent,
            Mesh::new(assets.sanctum_tower.clone(), assets.mat_stone)
                .with_transform(Transform::from_xyz(tx, cy, tz).with_scale(Vec3::new(sx, sy, sz))),
        );
        let _ = scene.add_mesh_to(
            parent,
            Mesh::new(assets.window_band_wide.clone(), assets.mat_warm_window).with_transform(
                Transform::from_xyz(tx, 13.75 + h * 0.72, tz).with_scale(Vec3::new(
                    sx * 1.02,
                    0.9,
                    sz * 1.02,
                )),
            ),
        );
        let _ = scene.add_mesh_to(
            parent,
            Mesh::new(assets.pyramid_roof.clone(), assets.mat_gilded_roof).with_transform(
                Transform::from_xyz(tx, 13.75 + h + 7.5, tz)
                    .with_rotation(Quat::from_rotation_y(FRAC_PI_4))
                    .with_scale(Vec3::new(sx, 0.65, sz)),
            ),
        );
    }
    let _ = scene.add_mesh_to(
        parent,
        Mesh::new(assets.spire.clone(), assets.mat_gilded_roof).with_xyz(-28.0, 24.0, 26.0),
    );
}

/// Spawns a single-mesh stylized **Amber HLOD Proxy** silhouette (`1` proxy mesh + `1` optional
/// amber tactical border frame) anchored at double-precision `origin`.
pub(super) fn spawn_hlod_district(
    scene: &mut Scene,
    assets: &ArchipelagoAssets,
    coord: CellCoord,
    asset: &CellAssetRef,
    origin: WorldOrigin,
    show_grid: bool,
) -> (NodeId, NodeId) {
    let (kind, rot, h_scale) = decode_archetype_and_variation(asset);
    let root = scene.add_group_with_origin(
        format!("cell_hlod_{}_{}", coord.x, coord.z),
        origin,
        Transform::IDENTITY,
    );
    let _ = scene.add_mesh_to(
        root,
        Mesh::new(assets.hlod_proxies[kind].clone(), assets.mat_hlod_proxy).with_transform(
            Transform::IDENTITY
                .with_rotation(rot)
                .with_scale(Vec3::new(1.0, h_scale, 1.0)),
        ),
    );
    let border = scene.add_mesh_to(
        root,
        Mesh::new(assets.hlod_border_frame.clone(), assets.mat_hlod_border)
            .with_cast_shadow(false)
            .with_receive_shadow(false)
            .with_transform(Transform::IDENTITY.with_visible(show_grid)),
    );
    (root, border)
}

/// Builds the static `12 × 12` (`2.4 km × 2.4 km`) spatial partition blueprint grid lines on the
/// sea plane (`y = 0.8 m`) anchored at `center_origin`.
pub(super) fn build_domain_grid_lines(
    grid_cells: i32,
    cell_size: f32,
    center_origin: WorldOrigin,
) -> LineSegments {
    let span = grid_cells as f32 * cell_size;
    let half = span * 0.5;
    let y = 0.8_f32;
    let mut verts = Vec::with_capacity(((grid_cells + 1) * 4) as usize);

    for i in 0..=grid_cells {
        let offset = -half + i as f32 * cell_size;
        let major = i == 0 || i == grid_cells || i % 3 == 0;
        let (hex, alpha) = if major {
            (0x6fa8dc, 0.78)
        } else {
            (0x3b5978, 0.52)
        };
        verts.push(LineVertexData::from_hex(
            Vec3::new(offset, y, -half),
            hex,
            alpha,
        ));
        verts.push(LineVertexData::from_hex(
            Vec3::new(offset, y, half),
            hex,
            alpha,
        ));
        verts.push(LineVertexData::from_hex(
            Vec3::new(-half, y, offset),
            hex,
            alpha,
        ));
        verts.push(LineVertexData::from_hex(
            Vec3::new(half, y, offset),
            hex,
            alpha,
        ));
    }

    LineSegments::from_colored_vertices(verts)
        .with_name("WorldPartition 12x12 Grid")
        .with_world_origin(center_origin)
}

/// Builds a horizontal unit-radius (`r = 1.0`) circle `LineSegments` so runtime radius sliders
/// resize `hlod_distance` and `load_radius` circles via `Transform::scale` with zero allocations!
pub(super) fn build_unit_circle_lines(hex: u32, opacity: f32, segments: usize) -> LineSegments {
    let mut pairs = Vec::with_capacity(segments);
    for i in 0..segments {
        let a0 = (i as f32 / segments as f32) * TAU;
        let a1 = ((i + 1) as f32 / segments as f32) * TAU;
        pairs.push([
            Vec3::new(a0.cos(), 0.0, a0.sin()),
            Vec3::new(a1.cos(), 0.0, a1.sin()),
        ]);
    }
    LineSegments::from_hex(&pairs, hex, opacity)
}

/// Builds a forward view-cone wedge `LineSegments` (`±38°`, unit radius `1.0` along `-Z`) scaled
/// by `load_radius` around the observer survey marker.
pub(super) fn build_unit_cone_lines(hex: u32, opacity: f32) -> LineSegments {
    let half_angle = 0.66_f32;
    let left = Vec3::new(-half_angle.sin(), 0.0, -half_angle.cos());
    let right = Vec3::new(half_angle.sin(), 0.0, -half_angle.cos());
    let mid = Vec3::new(0.0, 0.0, -1.0);
    let pairs = [
        [Vec3::ZERO, left],
        [Vec3::ZERO, right],
        [left, mid],
        [mid, right],
    ];
    LineSegments::from_hex(&pairs, hex, opacity)
}
