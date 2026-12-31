//! Pre-baked procedural PBR textures, merged HLOD proxy silhouettes, and shared [`Geometry`] /
//! [`StandardMaterial`] palette for [`super::WorldPartitionShowcase`].

use std::f32::consts::FRAC_PI_4;

use relic_core::glam::{Quat, Vec3};
use relic_core::math::hash;
use relic_core::{
    BoxGeometry, ConeGeometry, CylinderGeometry, Geometry, MeshData, Scene, SphereGeometry,
    StandardMaterial, Texture2D, Transform, Vertex,
};

const TEX_SIDE: u32 = 128;

fn value_noise(x: f32, y: f32, period: i32, seed: i32) -> f32 {
    let ix = x.floor() as i32;
    let iy = y.floor() as i32;
    let fx = x - x.floor();
    let fy = y - y.floor();
    let corner = |dx: i32, dy: i32| {
        let cx = (ix + dx).rem_euclid(period);
        let cy = (iy + dy).rem_euclid(period);
        hash(cx + cy * period, seed)
    };
    let sx = fx * fx * (3.0 - 2.0 * fx);
    let sy = fy * fy * (3.0 - 2.0 * fy);
    let top = corner(0, 0) + (corner(1, 0) - corner(0, 0)) * sx;
    let bot = corner(0, 1) + (corner(1, 1) - corner(0, 1)) * sx;
    top + (bot - top) * sy
}

fn normal_from_height(height: &[f32], strength: f32) -> Texture2D {
    let side = TEX_SIDE as i64;
    let at = |x: i64, y: i64| height[(y.rem_euclid(side) * side + x.rem_euclid(side)) as usize];
    let mut rgba = Vec::with_capacity(height.len() * 4);
    for y in 0..side {
        for x in 0..side {
            let du = (at(x + 1, y) - at(x - 1, y)) * strength;
            let dv = (at(x, y + 1) - at(x, y - 1)) * strength;
            let n = Vec3::new(-du, -dv, 1.0).normalize();
            for c in [n.x, n.y, n.z] {
                rgba.push(((c * 0.5 + 0.5) * 255.0).round() as u8);
            }
            rgba.push(255);
        }
    }
    Texture2D::from_linear_rgba8(TEX_SIDE, TEX_SIDE, rgba).with_anisotropy(8)
}

/// Dressed warm-travertine ashlar masonry albedo + tangent-space normal map.
fn travertine_stone_maps() -> (Texture2D, Texture2D) {
    let rows = 8_i32;
    let cols = 4_i32;
    let mut albedo = Vec::with_capacity((TEX_SIDE * TEX_SIDE * 4) as usize);
    let mut height = Vec::with_capacity((TEX_SIDE * TEX_SIDE) as usize);
    for y in 0..TEX_SIDE {
        let vf = y as f32 / TEX_SIDE as f32 * rows as f32;
        let row = vf.floor() as i32;
        let ly = vf - vf.floor();
        let stagger = if row.rem_euclid(2) == 0 { 0.0 } else { 0.5 };
        for x in 0..TEX_SIDE {
            let uf = x as f32 / TEX_SIDE as f32 * cols as f32 + stagger;
            let col = uf.floor() as i32;
            let lx = uf - uf.floor();
            let block_id = col.rem_euclid(cols) + row.rem_euclid(rows) * cols;
            let joint = lx.min(1.0 - lx).min(ly.min(1.0 - ly) * 0.55);
            let bevel = (joint / 0.055).clamp(0.0, 1.0);
            let grain = value_noise(x as f32 * 0.18, y as f32 * 0.18, 24, 17 + (block_id & 7));
            let h = (0.12 + bevel * (0.72 + grain * 0.16)).clamp(0.0, 1.0);
            height.push(h);

            let tone = 0.88 + hash(block_id, 41) * 0.20 + (grain - 0.5) * 0.12;
            let r = (212.0 * tone * (0.55 + 0.45 * bevel)).clamp(0.0, 255.0) as u8;
            let g = (195.0 * tone * (0.55 + 0.45 * bevel)).clamp(0.0, 255.0) as u8;
            let b = (166.0 * tone * (0.55 + 0.45 * bevel)).clamp(0.0, 255.0) as u8;
            albedo.extend_from_slice(&[r, g, b, 255]);
        }
    }
    (
        Texture2D::from_rgba8(TEX_SIDE, TEX_SIDE, albedo).with_anisotropy(8),
        normal_from_height(&height, 4.2),
    )
}

/// Ribbed verdigris-gold architectural roofing albedo + normal map.
fn gilded_roof_maps() -> (Texture2D, Texture2D) {
    let mut albedo = Vec::with_capacity((TEX_SIDE * TEX_SIDE * 4) as usize);
    let mut height = Vec::with_capacity((TEX_SIDE * TEX_SIDE) as usize);
    for y in 0..TEX_SIDE {
        let v = y as f32 / TEX_SIDE as f32;
        for x in 0..TEX_SIDE {
            let u = x as f32 / TEX_SIDE as f32;
            let seam = ((u * 12.0).fract() - 0.5).abs() * 2.0;
            let rib = (1.0 - ((seam - 0.82).max(0.0) / 0.18)).clamp(0.25, 1.0);
            let patina = value_noise(u * 10.0, v * 10.0, 10, 91);
            height.push((0.35 + (1.0 - rib) * 0.55 + patina * 0.1).clamp(0.0, 1.0));

            let gold_r = 216.0 - patina * 58.0;
            let gold_g = 178.0 - patina * 18.0;
            let gold_b = 98.0 + patina * 36.0;
            let shade = 0.72 + 0.28 * rib;
            albedo.extend_from_slice(&[
                (gold_r * shade).clamp(0.0, 255.0) as u8,
                (gold_g * shade).clamp(0.0, 255.0) as u8,
                (gold_b * shade).clamp(0.0, 255.0) as u8,
                255,
            ]);
        }
    }
    (
        Texture2D::from_rgba8(TEX_SIDE, TEX_SIDE, albedo).with_anisotropy(8),
        normal_from_height(&height, 3.6),
    )
}

/// Stylized amber HLOD massing contour texture with elevation strata lines so simplified mid-range
/// proxies read as engineered architectural massing blocks.
fn hlod_amber_contour_map() -> Texture2D {
    let mut albedo = Vec::with_capacity((TEX_SIDE * TEX_SIDE * 4) as usize);
    for y in 0..TEX_SIDE {
        let v = y as f32 / TEX_SIDE as f32;
        let strata = ((v * 8.0).fract() - 0.5).abs() * 2.0;
        let line = if strata > 0.84 { 1.24 } else { 0.94 };
        for x in 0..TEX_SIDE {
            let u = x as f32 / TEX_SIDE as f32;
            let grid_u = ((u * 8.0).fract() - 0.5).abs() * 2.0;
            let bay = if grid_u > 0.88 { 1.14 } else { 1.0 };
            let n = 0.92 + value_noise(u * 8.0, v * 8.0, 8, 133) * 0.16;
            let k = line * bay * n;
            albedo.extend_from_slice(&[
                (226.0 * k).clamp(0.0, 255.0) as u8,
                (148.0 * k).clamp(0.0, 255.0) as u8,
                (48.0 * k).clamp(0.0, 255.0) as u8,
                255,
            ]);
        }
    }
    Texture2D::from_rgba8(TEX_SIDE, TEX_SIDE, albedo).with_anisotropy(8)
}

/// Deep sapphire-teal archipelago ocean albedo + wave normal map.
fn ocean_sea_maps() -> (Texture2D, Texture2D) {
    let mut albedo = Vec::with_capacity((TEX_SIDE * TEX_SIDE * 4) as usize);
    let mut height = Vec::with_capacity((TEX_SIDE * TEX_SIDE) as usize);
    for y in 0..TEX_SIDE {
        for x in 0..TEX_SIDE {
            let swell = value_noise(x as f32 * 0.12, y as f32 * 0.18, 16, 211);
            let chop = value_noise(x as f32 * 0.34, y as f32 * 0.28, 32, 257);
            let h = (swell * 0.65 + chop * 0.35).clamp(0.0, 1.0);
            height.push(h);
            let k = 0.82 + h * 0.34;
            albedo.extend_from_slice(&[
                (16.0 * k).clamp(0.0, 255.0) as u8,
                (42.0 * k).clamp(0.0, 255.0) as u8,
                (68.0 * k).clamp(0.0, 255.0) as u8,
                255,
            ]);
        }
    }
    (
        Texture2D::from_rgba8(TEX_SIDE, TEX_SIDE, albedo).with_anisotropy(8),
        normal_from_height(&height, 2.8),
    )
}

/// Merges static `(MeshData, Transform)` sub-parts into a single `O(1)`-cloneable [`Geometry`]
/// (`1` draw call, `<= u16::MAX` vertices).
pub(super) fn merge_geometry_parts(parts: &[(MeshData, Transform)]) -> Geometry {
    let mut vertices = Vec::new();
    let mut indices = Vec::new();

    for (part, xf) in parts {
        if vertices.len() + part.vertices.len() > u16::MAX as usize {
            break;
        }
        let base_vertex = vertices.len() as u16;
        let mat = xf.local_matrix();
        let inv_t = mat.inverse().transpose();

        for v in &part.vertices {
            let p = mat.transform_point3(Vec3::from(v.pos));
            let n = inv_t
                .transform_vector3(Vec3::from(v.normal))
                .try_normalize()
                .unwrap_or(Vec3::Y);
            vertices.push(Vertex::new(p.to_array(), n.to_array(), v.uv));
        }
        for &idx in &part.indices {
            indices.push(base_vertex.saturating_add(idx));
        }
    }

    Geometry::custom(MeshData::new(vertices, indices))
}

fn build_cell_border_frame(span: f32, bar_width: f32, bar_height: f32, y: f32) -> Geometry {
    let half = span * 0.5;
    let ns_bar = BoxGeometry::new(span + bar_width, bar_height, bar_width).to_mesh_data();
    let ew_bar = BoxGeometry::new(bar_width, bar_height, span - bar_width).to_mesh_data();
    let corner_post =
        BoxGeometry::new(bar_width * 2.1, bar_height * 1.65, bar_width * 2.1).to_mesh_data();
    let mut parts = vec![
        (ns_bar.clone(), Transform::from_xyz(0.0, y, -half)),
        (ns_bar, Transform::from_xyz(0.0, y, half)),
        (ew_bar.clone(), Transform::from_xyz(-half, y, 0.0)),
        (ew_bar, Transform::from_xyz(half, y, 0.0)),
    ];
    for (cx, cz) in [(-half, -half), (half, -half), (-half, half), (half, half)] {
        parts.push((corner_post.clone(), Transform::from_xyz(cx, y + 0.5, cz)));
    }
    merge_geometry_parts(&parts)
}

fn build_hlod_proxy_archetypes() -> [Geometry; 4] {
    let island = BoxGeometry::new(152.0, 6.0, 152.0).to_mesh_data();
    let dais = BoxGeometry::new(104.0, 8.0, 104.0).to_mesh_data();

    // 0: Grand Obelisk Citadel single-mesh silhouette
    let citadel = merge_geometry_parts(&[
        (island.clone(), Transform::from_xyz(0.0, 3.0, 0.0)),
        (dais.clone(), Transform::from_xyz(0.0, 10.0, 0.0)),
        (
            BoxGeometry::new(42.0, 56.0, 42.0).to_mesh_data(),
            Transform::from_xyz(0.0, 42.0, 0.0),
        ),
        (
            ConeGeometry::new(32.0, 26.0, 4).to_mesh_data(),
            Transform::from_xyz(0.0, 83.0, 0.0).with_rotation(Quat::from_rotation_y(FRAC_PI_4)),
        ),
    ]);

    // 1: Twin Archway Basilica single-mesh silhouette
    let tower = BoxGeometry::new(28.0, 54.0, 32.0).to_mesh_data();
    let roof = ConeGeometry::new(22.0, 18.0, 4).to_mesh_data();
    let basilica = merge_geometry_parts(&[
        (island.clone(), Transform::from_xyz(0.0, 3.0, 0.0)),
        (dais.clone(), Transform::from_xyz(0.0, 10.0, 0.0)),
        (tower.clone(), Transform::from_xyz(-28.0, 41.0, 0.0)),
        (tower, Transform::from_xyz(28.0, 41.0, 0.0)),
        (
            BoxGeometry::new(56.0, 10.0, 18.0).to_mesh_data(),
            Transform::from_xyz(0.0, 50.0, 0.0),
        ),
        (
            roof.clone(),
            Transform::from_xyz(-28.0, 77.0, 0.0).with_rotation(Quat::from_rotation_y(FRAC_PI_4)),
        ),
        (
            roof,
            Transform::from_xyz(28.0, 77.0, 0.0).with_rotation(Quat::from_rotation_y(FRAC_PI_4)),
        ),
    ]);

    // 2: Circular Rotunda Observatory single-mesh silhouette
    let rotunda = merge_geometry_parts(&[
        (island.clone(), Transform::from_xyz(0.0, 3.0, 0.0)),
        (
            CylinderGeometry::new(54.0, 58.0, 10.0, 12).to_mesh_data(),
            Transform::from_xyz(0.0, 11.0, 0.0),
        ),
        (
            CylinderGeometry::new(30.0, 34.0, 36.0, 12).to_mesh_data(),
            Transform::from_xyz(0.0, 34.0, 0.0),
        ),
        (
            SphereGeometry::new(29.0, 12).to_mesh_data(),
            Transform::from_xyz(0.0, 52.0, 0.0),
        ),
    ]);

    // 3: Terraced Monolith Keep single-mesh silhouette
    let monolith = merge_geometry_parts(&[
        (island, Transform::from_xyz(0.0, 3.0, 0.0)),
        (dais, Transform::from_xyz(0.0, 10.0, 0.0)),
        (
            BoxGeometry::new(30.0, 68.0, 30.0).to_mesh_data(),
            Transform::from_xyz(-16.0, 48.0, -12.0),
        ),
        (
            BoxGeometry::new(26.0, 48.0, 28.0).to_mesh_data(),
            Transform::from_xyz(22.0, 38.0, 14.0),
        ),
        (
            BoxGeometry::new(24.0, 32.0, 24.0).to_mesh_data(),
            Transform::from_xyz(18.0, 30.0, -24.0),
        ),
    ]);

    [citadel, basilica, rotunda, monolith]
}

/// Shared geometries and textured PBR materials built once at startup (zero runtime allocation).
#[derive(Clone, Debug)]
pub(super) struct ArchipelagoAssets {
    pub(super) island_plinth: Geometry,
    pub(super) plaza_terrace: Geometry,
    pub(super) colonnade_pillar: Geometry,
    pub(super) sanctum_tower: Geometry,
    pub(super) side_tower: Geometry,
    pub(super) skybridge: Geometry,
    pub(super) pyramid_roof: Geometry,
    pub(super) rotunda_drum: Geometry,
    pub(super) rotunda_dome: Geometry,
    pub(super) spire: Geometry,
    pub(super) window_band_wide: Geometry,
    pub(super) window_band_tall: Geometry,
    pub(super) lantern_beacon: Geometry,
    pub(super) detail_border_frame: Geometry,
    pub(super) hlod_border_frame: Geometry,
    pub(super) hlod_proxies: [Geometry; 4],

    pub(super) mat_ocean: StandardMaterial,
    pub(super) mat_stone: StandardMaterial,
    pub(super) mat_terrace_moss: StandardMaterial,
    pub(super) mat_gilded_roof: StandardMaterial,
    pub(super) mat_warm_window: StandardMaterial,
    pub(super) mat_hlod_proxy: StandardMaterial,
    pub(super) mat_detail_border: StandardMaterial,
    pub(super) mat_hlod_border: StandardMaterial,
    pub(super) mat_beacon_cyan: StandardMaterial,
}

impl ArchipelagoAssets {
    pub(super) fn build(scene: &mut Scene) -> Self {
        let (stone_a, stone_n) = travertine_stone_maps();
        let (roof_a, roof_n) = gilded_roof_maps();
        let hlod_a = hlod_amber_contour_map();
        let (sea_a, sea_n) = ocean_sea_maps();

        let stone_albedo = scene.add_texture(stone_a);
        let stone_normal = scene.add_texture(stone_n);
        let roof_albedo = scene.add_texture(roof_a);
        let roof_normal = scene.add_texture(roof_n);
        let hlod_albedo = scene.add_texture(hlod_a);
        let sea_albedo = scene.add_texture(sea_a);
        let sea_normal = scene.add_texture(sea_n);

        let mat_ocean = StandardMaterial::dielectric_hex(0x163854, 0.20)
            .with_albedo_map(sea_albedo)
            .with_normal_map(sea_normal)
            .with_uv_scale(36.0, 36.0)
            .with_clearcoat(0.55, 0.14);

        let mat_stone = StandardMaterial::dielectric_hex(0xe8dcc8, 0.58)
            .with_albedo_map(stone_albedo)
            .with_normal_map(stone_normal)
            .with_uv_scale(4.0, 4.0);

        let mat_terrace_moss = StandardMaterial::dielectric_hex(0x4b8f6e, 0.72)
            .with_albedo_map(stone_albedo)
            .with_normal_map(stone_normal)
            .with_uv_scale(6.0, 6.0);

        let mat_gilded_roof = StandardMaterial::metal_hex(0xe4b85c, 0.28)
            .with_albedo_map(roof_albedo)
            .with_normal_map(roof_normal)
            .with_uv_scale(3.0, 3.0);

        let mat_warm_window = StandardMaterial::emissive_hex(0xffcf6e, 2.35);

        let mat_hlod_proxy = StandardMaterial::dielectric_hex(0xf59e0b, 0.46)
            .with_albedo_map(hlod_albedo)
            .with_uv_scale(2.0, 2.0)
            .with_emissive(0.30);

        let mat_detail_border =
            StandardMaterial::dielectric_hex(0x34d399, 0.35).with_emissive(0.85);

        let mat_hlod_border = StandardMaterial::dielectric_hex(0xf59e0b, 0.38).with_emissive(0.82);

        let mat_beacon_cyan = StandardMaterial::emissive_hex(0x38bdf8, 2.60);

        Self {
            island_plinth: BoxGeometry::new(158.0, 6.5, 158.0),
            plaza_terrace: BoxGeometry::new(112.0, 7.5, 112.0),
            colonnade_pillar: CylinderGeometry::new(3.1, 3.7, 28.0, 12),
            sanctum_tower: BoxGeometry::new(38.0, 54.0, 38.0),
            side_tower: BoxGeometry::new(26.0, 50.0, 28.0),
            skybridge: BoxGeometry::new(56.0, 8.5, 16.0),
            pyramid_roof: ConeGeometry::new(29.0, 24.0, 4),
            rotunda_drum: CylinderGeometry::new(29.0, 32.0, 34.0, 20),
            rotunda_dome: SphereGeometry::new(28.0, 20),
            spire: ConeGeometry::new(3.4, 20.0, 8),
            window_band_wide: BoxGeometry::new(40.2, 4.2, 40.2),
            window_band_tall: BoxGeometry::new(6.0, 36.0, 39.6),
            lantern_beacon: SphereGeometry::new(3.2, 12),
            detail_border_frame: build_cell_border_frame(188.0, 3.8, 2.6, 1.5),
            hlod_border_frame: build_cell_border_frame(188.0, 3.4, 2.2, 1.3),
            hlod_proxies: build_hlod_proxy_archetypes(),
            mat_ocean,
            mat_stone,
            mat_terrace_moss,
            mat_gilded_roof,
            mat_warm_window,
            mat_hlod_proxy,
            mat_detail_border,
            mat_hlod_border,
            mat_beacon_cyan,
        }
    }
}
