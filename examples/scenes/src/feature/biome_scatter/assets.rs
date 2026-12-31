//! Memoized (`OnceLock`) procedural 3D meshes, UV-split bark+foliage textures, and baked
//! hemioctahedral [`ImpostorAtlas`]es for Alpine Pines, Golden Mountain Birches, craggy mossy
//! boulders, understory shrubs, and delicate alpine wildflowers.

use std::f32::consts::TAU;
use std::sync::{Arc, OnceLock};

use relic_core::glam::{Quat, Vec3};
use relic_core::math::{clamp01, hash};
use relic_core::{
    Geometry, ImpostorAtlas, ImpostorBakeConfig, ImpostorBakePart, MeshData, OctahedralMode,
    Texture2D, Vertex, scatter_fbm_2d, sphere_mesh,
};

/// Memoized multi-species biome meshes, textures, and pre-baked hemioctahedral impostor atlases.
pub(super) struct MemoizedFoliageAssets {
    pub(super) pine_geom: Geometry,
    pub(super) pine_albedo: Texture2D,
    pub(super) pine_normal: Texture2D,
    pub(super) pine_atlas: Arc<ImpostorAtlas>,
    pub(super) birch_geom: Geometry,
    pub(super) birch_albedo: Texture2D,
    pub(super) birch_normal: Texture2D,
    pub(super) birch_atlas: Arc<ImpostorAtlas>,
    pub(super) boulder_geom: Geometry,
    pub(super) boulder_albedo: Texture2D,
    pub(super) boulder_normal: Texture2D,
    pub(super) shrub_geom: Geometry,
    pub(super) flower_geom: Geometry,
}

pub(super) fn foliage_assets() -> &'static MemoizedFoliageAssets {
    static ASSETS: OnceLock<MemoizedFoliageAssets> = OnceLock::new();
    ASSETS.get_or_init(build_foliage_assets)
}

fn build_foliage_assets() -> MemoizedFoliageAssets {
    let bake_cfg = ImpostorBakeConfig::new()
        .with_mode(OctahedralMode::Hemioctahedral)
        .with_grid_size(8)
        .with_tile_size(64)
        .with_supersample(2)
        .with_dilate_texels(3);

    let pine_mesh = Arc::new(build_alpine_pine_mesh());
    let (pine_albedo, pine_normal) = build_pine_bark_and_needle_textures();
    let pine_tex_arc = Arc::new(pine_albedo.clone());
    let pine_atlas = Arc::new(ImpostorAtlas::bake_parts(
        &[ImpostorBakePart::new((*pine_mesh).clone(), [1.0, 1.0, 1.0])
            .with_texture(pine_tex_arc, 0.0)
            .with_double_sided(true)],
        bake_cfg,
    ));

    let birch_mesh = Arc::new(build_golden_birch_mesh());
    let (birch_albedo, birch_normal) = build_birch_bark_and_leaf_textures();
    let birch_tex_arc = Arc::new(birch_albedo.clone());
    let birch_atlas = Arc::new(ImpostorAtlas::bake_parts(
        &[
            ImpostorBakePart::new((*birch_mesh).clone(), [1.0, 1.0, 1.0])
                .with_texture(birch_tex_arc, 0.0)
                .with_double_sided(true),
        ],
        bake_cfg,
    ));

    let boulder_mesh = Arc::new(build_craggy_boulder_mesh());
    let (boulder_albedo, boulder_normal) = build_granite_boulder_textures();
    let shrub_mesh = Arc::new(build_understory_shrub_mesh());
    let flower_mesh = Arc::new(build_alpine_wildflower_mesh());

    MemoizedFoliageAssets {
        pine_geom: Geometry::Custom(pine_mesh),
        pine_albedo,
        pine_normal,
        pine_atlas,
        birch_geom: Geometry::Custom(birch_mesh),
        birch_albedo,
        birch_normal,
        birch_atlas,
        boulder_geom: Geometry::Custom(boulder_mesh),
        boulder_albedo,
        boulder_normal,
        shrub_geom: Geometry::Custom(shrub_mesh),
        flower_geom: Geometry::Custom(flower_mesh),
    }
}

fn append_transformed_mesh(
    dst_v: &mut Vec<Vertex>,
    dst_i: &mut Vec<u16>,
    src: &MeshData,
    offset: Vec3,
    rot: Quat,
    scale: Vec3,
    v_band: (f32, f32),
) {
    let base = dst_v.len() as u16;
    for v in &src.vertices {
        let p = rot * (Vec3::from(v.pos) * scale) + offset;
        let n = (rot * (Vec3::from(v.normal) / scale.max(Vec3::splat(1e-3))))
            .try_normalize()
            .unwrap_or(Vec3::Y);
        let uv_y = v_band.0 + v.uv[1].clamp(0.0, 1.0) * (v_band.1 - v_band.0);
        dst_v.push(Vertex::new(p.to_array(), n.to_array(), [v.uv[0], uv_y]));
    }
    for &idx in &src.indices {
        dst_i.push(base + idx);
    }
}

fn push_tapered_trunk(
    verts: &mut Vec<Vertex>,
    indices: &mut Vec<u16>,
    base_pos: Vec3,
    top_pos: Vec3,
    r_bottom: f32,
    r_top: f32,
    radial_segs: usize,
    height_segs: usize,
) {
    let base_idx = verts.len() as u16;
    let axis = (top_pos - base_pos).try_normalize().unwrap_or(Vec3::Y);
    let ref_v = if axis.y.abs() < 0.92 {
        Vec3::Y
    } else {
        Vec3::X
    };
    let right = ref_v.cross(axis).normalize();
    let forward = axis.cross(right).normalize();

    for iy in 0..=height_segs {
        let t = iy as f32 / height_segs as f32;
        let bow = (t * std::f32::consts::PI).sin() * 0.10;
        let center = base_pos.lerp(top_pos, t) + right * bow;
        let rad = r_bottom + (r_top - r_bottom) * t;
        let uv_v = 0.02 + t * 0.21;
        for ir in 0..=radial_segs {
            let u = ir as f32 / radial_segs as f32;
            let ang = u * TAU;
            let (s, c) = ang.sin_cos();
            let dir = right * c + forward * s;
            let flare = if iy == 0 { 1.28 } else { 1.0 };
            let pos = center + dir * (rad * flare);
            verts.push(Vertex::new(pos.to_array(), dir.to_array(), [u, uv_v]));
        }
    }
    let stride = (radial_segs + 1) as u16;
    for iy in 0..(height_segs as u16) {
        for ir in 0..(radial_segs as u16) {
            let i00 = base_idx + iy * stride + ir;
            let i10 = i00 + 1;
            let i01 = i00 + stride;
            let i11 = i01 + 1;
            indices.extend_from_slice(&[i00, i10, i01, i10, i11, i01]);
        }
    }
}

/// Multi-tiered Alpine Spruce / Pine (`~7.9 m` tall) with 8 scalloped bough whorls and rich
/// interior bough self-occlusion.
fn build_alpine_pine_mesh() -> MeshData {
    let mut verts = Vec::new();
    let mut indices = Vec::new();

    push_tapered_trunk(
        &mut verts,
        &mut indices,
        Vec3::new(0.0, -0.25, 0.0),
        Vec3::new(0.08, 6.6, -0.04),
        0.26,
        0.05,
        10,
        5,
    );

    let tiers: [(f32, f32, f32, usize, f32); 8] = [
        (1.05, 2.15, 1.50, 9, 0.0),
        (1.88, 1.96, 1.46, 9, 0.34),
        (2.70, 1.74, 1.40, 8, 0.70),
        (3.52, 1.50, 1.34, 8, 1.08),
        (4.32, 1.26, 1.28, 7, 1.50),
        (5.10, 1.00, 1.20, 7, 1.92),
        (5.82, 0.74, 1.14, 6, 2.38),
        (6.48, 0.46, 1.32, 6, 2.82),
    ];

    let ring_segs = 18_usize;
    for (ti, &(y_base, radius, height, lobes, phase)) in tiers.iter().enumerate() {
        let apex_idx = verts.len() as u16;
        let lean_x = 0.08 * (ti as f32 / 7.0);
        let apex = Vec3::new(lean_x, y_base + height, -0.03);
        verts.push(Vertex::new(apex.to_array(), [0.0, 1.0, 0.0], [0.5, 0.96]));

        let skirt_start = verts.len() as u16;
        for si in 0..=ring_segs {
            let u = si as f32 / ring_segs as f32;
            let ang = u * TAU + phase;
            let lobe_wave = (ang * lobes as f32).cos();
            let jitter = (hash(ti as i32 * 31 + (si % ring_segs) as i32, 11) - 0.5) * 0.18;
            let r = radius * (0.80 + 0.24 * lobe_wave + jitter);
            let droop = -0.20 * (0.5 + 0.5 * lobe_wave) + jitter * 0.22;
            let (s, c) = ang.sin_cos();
            let pos = Vec3::new(lean_x + c * r, y_base + droop, -0.03 + s * r);
            let nrm = Vec3::new(c * 0.78, 0.62, s * 0.78).normalize();
            verts.push(Vertex::new(pos.to_array(), nrm.to_array(), [u * 2.0, 0.32]));
        }

        let under_idx = verts.len() as u16;
        let under = Vec3::new(lean_x, y_base + 0.24, -0.03);
        verts.push(Vertex::new(
            under.to_array(),
            [0.0, -0.88, 0.0],
            [0.5, 0.95],
        ));

        for si in 0..(ring_segs as u16) {
            let s0 = skirt_start + si;
            let s1 = s0 + 1;
            indices.extend_from_slice(&[apex_idx, s1, s0, under_idx, s0, s1]);
        }
    }

    let mesh = MeshData::new(verts, indices);
    let _ = mesh.local_aabb();
    mesh
}

/// Slender Golden Mountain Birch (`~7.0 m` tall) with forked white-bark trunk and 9 sculpted
/// irregular autumn leaf-cluster sub-crowns so no spherical lobe seams are visible.
fn build_golden_birch_mesh() -> MeshData {
    let mut verts = Vec::new();
    let mut indices = Vec::new();

    push_tapered_trunk(
        &mut verts,
        &mut indices,
        Vec3::new(0.0, -0.24, 0.0),
        Vec3::new(0.14, 4.45, 0.06),
        0.16,
        0.06,
        9,
        5,
    );
    push_tapered_trunk(
        &mut verts,
        &mut indices,
        Vec3::new(0.08, 2.45, 0.03),
        Vec3::new(-0.88, 4.95, 0.38),
        0.08,
        0.03,
        7,
        3,
    );
    push_tapered_trunk(
        &mut verts,
        &mut indices,
        Vec3::new(0.11, 2.95, 0.05),
        Vec3::new(0.90, 5.20, -0.35),
        0.075,
        0.03,
        7,
        3,
    );

    let unit_blob = sphere_mesh(1.0, 12, 16);
    let blobs: [(Vec3, Vec3, i32); 9] = [
        (Vec3::new(0.12, 5.45, 0.04), Vec3::new(1.02, 0.78, 1.00), 1),
        (Vec3::new(-0.84, 4.75, 0.36), Vec3::new(0.88, 0.70, 0.86), 2),
        (Vec3::new(0.88, 5.00, -0.32), Vec3::new(0.86, 0.68, 0.84), 3),
        (
            Vec3::new(-0.34, 3.85, -0.56),
            Vec3::new(0.80, 0.62, 0.78),
            4,
        ),
        (Vec3::new(0.46, 3.72, 0.58), Vec3::new(0.78, 0.60, 0.76), 5),
        (
            Vec3::new(-0.52, 5.65, -0.18),
            Vec3::new(0.74, 0.62, 0.74),
            6,
        ),
        (Vec3::new(0.52, 5.80, 0.24), Vec3::new(0.72, 0.60, 0.70), 7),
        (Vec3::new(0.04, 6.30, -0.06), Vec3::new(0.70, 0.64, 0.68), 8),
        (Vec3::new(-0.15, 4.45, 0.50), Vec3::new(0.76, 0.58, 0.74), 9),
    ];

    for (center, radii, salt) in blobs {
        let mut deformed = unit_blob.clone();
        for v in &mut deformed.vertices {
            let p = Vec3::from(v.pos);
            let lobe = 0.5 + 0.5 * ((p.x * 3.6 + salt as f32).sin() * (p.z * 3.4).cos());
            let crinkle = 0.78
                + 0.28
                    * scatter_fbm_2d(
                        p.x * 2.2 + salt as f32 * 3.7,
                        p.z * 2.2 + p.y * 1.8,
                        3,
                        salt as u64 * 97,
                    )
                + 0.12 * lobe;
            let local = p * radii * crinkle;
            v.pos = (center + local).to_array();
            let crown_out = (center + local - Vec3::new(0.0, 4.6, 0.0))
                .try_normalize()
                .unwrap_or(Vec3::Y);
            let soft_n = (crown_out * 0.65 + p * 0.35 + Vec3::Y * 0.28)
                .try_normalize()
                .unwrap_or(Vec3::Y);
            v.normal = soft_n.to_array();
            let sun_exposure = clamp01(0.45 + 0.55 * soft_n.y);
            v.uv = [v.uv[0] * 2.0, 0.30 + (1.0 - sun_exposure) * 0.64];
        }
        let base = verts.len() as u16;
        verts.extend_from_slice(&deformed.vertices);
        for &idx in &deformed.indices {
            indices.push(base + idx);
        }
    }

    let mesh = MeshData::new(verts, indices);
    let _ = mesh.local_aabb();
    mesh
}

fn build_craggy_boulder_mesh() -> MeshData {
    let mut rock = sphere_mesh(1.0, 12, 16);
    let planes = [
        (Vec3::new(0.62, 0.72, 0.31).normalize(), 0.74_f32),
        (Vec3::new(-0.74, 0.58, -0.34).normalize(), 0.76),
        (Vec3::new(0.18, 0.82, -0.54).normalize(), 0.70),
        (Vec3::new(-0.25, 0.65, 0.72).normalize(), 0.78),
    ];
    for v in &mut rock.vertices {
        let mut p = Vec3::from(v.pos);
        let f = scatter_fbm_2d(p.x * 2.1 + 3.0, p.z * 2.1 + p.y * 1.7, 3, 557);
        p *= 0.82 + 0.34 * f;
        for &(n, d) in &planes {
            let proj = p.dot(n);
            if proj > d {
                p -= n * ((proj - d) * 0.75);
            }
        }
        // Broad skirt buried `-0.36 m` below ground so boulders sit heavily anchored in hillside turf.
        p.y = (p.y * 0.58 + 0.14).max(-0.36);
        let skirt_flare = 1.0 + clamp01((0.25 - p.y) * 0.55) * 0.24;
        p.x *= 1.20 * skirt_flare;
        p.z *= 1.08 * skirt_flare;
        v.pos = p.to_array();
    }
    recompute_smooth_normals(&mut rock);
    let _ = rock.local_aabb();
    rock
}

fn build_understory_shrub_mesh() -> MeshData {
    let unit = sphere_mesh(0.58, 7, 10);
    let mut verts = Vec::new();
    let mut indices = Vec::new();
    for (i, (off, sc)) in [
        (Vec3::new(0.0, 0.26, 0.0), Vec3::new(1.18, 0.68, 1.12)),
        (Vec3::new(0.34, 0.19, 0.20), Vec3::new(0.86, 0.58, 0.84)),
        (Vec3::new(-0.32, 0.20, -0.18), Vec3::new(0.88, 0.60, 0.86)),
    ]
    .into_iter()
    .enumerate()
    {
        let mut mound = unit.clone();
        for (vi, v) in mound.vertices.iter_mut().enumerate() {
            let p = Vec3::from(v.pos);
            let tuft = 0.80 + 0.38 * hash((vi + i * 71) as i32, 23);
            v.pos = (p * tuft).to_array();
            v.normal = (p + Vec3::Y * 0.48)
                .try_normalize()
                .unwrap_or(Vec3::Y)
                .to_array();
        }
        append_transformed_mesh(
            &mut verts,
            &mut indices,
            &mound,
            off,
            Quat::from_rotation_y(i as f32 * 1.1),
            sc,
            (0.32, 0.88),
        );
    }
    let mesh = MeshData::new(verts, indices);
    let _ = mesh.local_aabb();
    mesh
}

/// Delicate multi-blossom alpine wildflower cluster (5 small flat star-florets at varied heights)
/// so wildflowers read as natural meadow blooms rather than large spheres.
fn build_alpine_wildflower_mesh() -> MeshData {
    let mut verts = Vec::new();
    let mut indices = Vec::new();
    let floret = sphere_mesh(0.058, 4, 6);
    for (i, pos) in [
        Vec3::new(0.0, 0.30, 0.0),
        Vec3::new(0.14, 0.25, 0.09),
        Vec3::new(-0.13, 0.24, -0.08),
        Vec3::new(0.08, 0.21, -0.14),
        Vec3::new(-0.10, 0.27, 0.12),
    ]
    .into_iter()
    .enumerate()
    {
        append_transformed_mesh(
            &mut verts,
            &mut indices,
            &floret,
            pos,
            Quat::from_rotation_y(i as f32 * 0.9),
            Vec3::new(1.35, 0.42, 1.35),
            (0.0, 1.0),
        );
    }
    let mesh = MeshData::new(verts, indices);
    let _ = mesh.local_aabb();
    mesh
}

fn recompute_smooth_normals(mesh: &mut MeshData) {
    let mut acc = vec![Vec3::ZERO; mesh.vertices.len()];
    for tri in mesh.indices.as_chunks::<3>().0 {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        let p0 = Vec3::from(mesh.vertices[i0].pos);
        let p1 = Vec3::from(mesh.vertices[i1].pos);
        let p2 = Vec3::from(mesh.vertices[i2].pos);
        let fnrm = (p1 - p0).cross(p2 - p0);
        acc[i0] += fnrm;
        acc[i1] += fnrm;
        acc[i2] += fnrm;
    }
    for (v, n) in mesh.vertices.iter_mut().zip(acc) {
        v.normal = n.try_normalize().unwrap_or(Vec3::Y).to_array();
    }
}

fn build_pine_bark_and_needle_textures() -> (Texture2D, Texture2D) {
    let side = 128_u32;
    let n = side as usize;
    let mut albedo = Vec::with_capacity(n * n * 4);
    let mut h_buf = vec![0.5_f32; n * n];
    for y in 0..n {
        let v = y as f32 / (side - 1) as f32;
        for x in 0..n {
            let u = x as f32 / side as f32;
            let grain = hash((x as i32 * 17) ^ (y as i32 * 31), 7);
            if v < 0.26 {
                let furrow = 0.5 + 0.5 * (u * TAU * 10.0 + grain * 1.4).sin();
                let h = clamp01(0.25 + 0.55 * furrow + 0.20 * grain);
                h_buf[y * n + x] = h;
                albedo.extend_from_slice(&[
                    (62.0 + 36.0 * h) as u8,
                    (40.0 + 24.0 * h) as u8,
                    (28.0 + 15.0 * h) as u8,
                    255,
                ]);
            } else {
                let tip_factor = 1.0 - clamp01((v - 0.28) / 0.68);
                let sprig = 0.5 + 0.5 * ((u * TAU * 14.0).sin() * (v * 42.0).cos());
                let h = clamp01(0.30 + 0.45 * sprig + 0.25 * grain);
                h_buf[y * n + x] = h;
                // Deep forest occlusion inside the boughs (`0.30`) contrasting with sunlit tips!
                let occ = 0.30 + 0.70 * tip_factor;
                let r = (20.0 + 48.0 * tip_factor + 16.0 * grain) * occ;
                let g = (52.0 + 78.0 * tip_factor + 22.0 * sprig) * occ;
                let b = (26.0 + 24.0 * tip_factor + 10.0 * grain) * occ;
                albedo.extend_from_slice(&[
                    r.clamp(0.0, 255.0) as u8,
                    g.clamp(0.0, 255.0) as u8,
                    b.clamp(0.0, 255.0) as u8,
                    255,
                ]);
            }
        }
    }
    (
        Texture2D::from_rgba8(side, side, albedo).with_anisotropy(4),
        height_to_normal_tex(side, &h_buf, 2.8),
    )
}

fn build_birch_bark_and_leaf_textures() -> (Texture2D, Texture2D) {
    let side = 128_u32;
    let n = side as usize;
    let mut albedo = Vec::with_capacity(n * n * 4);
    let mut h_buf = vec![0.5_f32; n * n];
    for y in 0..n {
        let v = y as f32 / (side - 1) as f32;
        for x in 0..n {
            let u = x as f32 / side as f32;
            let grain = hash((x as i32 * 23) ^ (y as i32 * 43), 13);
            if v < 0.26 {
                let band = ((v * 180.0 + (u * TAU * 2.0).sin() * 1.5).sin()).abs();
                let lenticel = if band < 0.16 && hash(y as i32, (x / 6) as i32) > 0.40 {
                    1.0
                } else {
                    0.0
                };
                let base_darken = 1.0 - clamp01((0.06 - v) * 14.0) * 0.55;
                let bark_v = (222.0 - lenticel * 155.0 - grain * 22.0) * base_darken;
                h_buf[y * n + x] = clamp01(0.65 - lenticel * 0.45 + grain * 0.15);
                albedo.extend_from_slice(&[
                    bark_v.clamp(0.0, 255.0) as u8,
                    (bark_v * 0.97).clamp(0.0, 255.0) as u8,
                    (bark_v * 0.92).clamp(0.0, 255.0) as u8,
                    255,
                ]);
            } else {
                let sun_t = 1.0 - clamp01((v - 0.28) / 0.68);
                let leaf = 0.5 + 0.5 * ((u * TAU * 14.0 + grain * 2.2).sin() * (v * 40.0).cos());
                h_buf[y * n + x] = clamp01(0.28 + 0.48 * leaf + 0.24 * grain);
                let occ = 0.40 + 0.60 * sun_t;
                // Rich autumn golden-amber & burnt-apricot leaf gradient.
                let r = (146.0 + 92.0 * sun_t + 20.0 * leaf) * occ;
                let g = (94.0 + 82.0 * sun_t + 18.0 * grain) * occ;
                let b = (20.0 + 20.0 * sun_t + 10.0 * leaf) * occ;
                albedo.extend_from_slice(&[
                    r.clamp(0.0, 255.0) as u8,
                    g.clamp(0.0, 255.0) as u8,
                    b.clamp(0.0, 255.0) as u8,
                    255,
                ]);
            }
        }
    }
    (
        Texture2D::from_rgba8(side, side, albedo).with_anisotropy(4),
        height_to_normal_tex(side, &h_buf, 2.6),
    )
}

fn build_granite_boulder_textures() -> (Texture2D, Texture2D) {
    let side = 128_u32;
    let n = side as usize;
    let mut albedo = Vec::with_capacity(n * n * 4);
    let mut h_buf = vec![0.5_f32; n * n];
    for y in 0..n {
        for x in 0..n {
            let f = scatter_fbm_2d(x as f32 * 0.08, y as f32 * 0.08, 4, 907);
            let sp = hash((x as i32 * 19) ^ (y as i32 * 37), 29);
            let h = clamp01(0.2 + 0.6 * f + 0.2 * sp);
            h_buf[y * n + x] = h;
            let shade = 78.0 + 68.0 * h;
            albedo.extend_from_slice(&[
                (shade * 1.03).clamp(0.0, 255.0) as u8,
                shade.clamp(0.0, 255.0) as u8,
                (shade * 0.94).clamp(0.0, 255.0) as u8,
                255,
            ]);
        }
    }
    (
        Texture2D::from_rgba8(side, side, albedo).with_anisotropy(4),
        height_to_normal_tex(side, &h_buf, 3.8),
    )
}

fn height_to_normal_tex(side: u32, h_buf: &[f32], strength: f32) -> Texture2D {
    let n = side as usize;
    let s = side as i32;
    let at = |x: i32, y: i32| h_buf[(y.clamp(0, s - 1) as usize) * n + (x.rem_euclid(s) as usize)];
    let mut rgba = Vec::with_capacity(n * n * 4);
    for y in 0..s {
        for x in 0..s {
            let du = (at(x + 1, y) - at(x - 1, y)) * strength;
            let dv = (at(x, y + 1) - at(x, y - 1)) * strength;
            let v = Vec3::new(-du, -dv, 1.0).normalize();
            rgba.extend_from_slice(&[
                ((v.x * 0.5 + 0.5) * 255.0).round() as u8,
                ((v.y * 0.5 + 0.5) * 255.0).round() as u8,
                ((v.z * 0.5 + 0.5) * 255.0).round() as u8,
                (at(x, y) * 255.0).round() as u8,
            ]);
        }
    }
    Texture2D::from_linear_rgba8(side, side, rgba).with_anisotropy(4)
}
