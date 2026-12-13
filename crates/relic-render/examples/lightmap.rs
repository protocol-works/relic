//! Headless comparison of realtime and baked lighting (`lightmap`).
//!
//! Renders the same room five times into one PNG, top to bottom. The room holds regular
//! meshes, a skinned sphere posed by its joint and a rippled VAT sheet, and all of them take a
//! lightmap:
//!
//! 1. lit at runtime by a shadow-mapped directional light and a flat ambient term;
//! 2. lit by lightmaps alone, with every runtime light switched off. `bake_lightmaps` path-traces
//!    an overhead area light and the sky into one atlas, so the shadows are soft, surfaces
//!    darken where they meet and colour bounces between them. The baker reads regular meshes
//!    only, so it is given a copy of the room in which the skinned sphere and the VAT sheet are
//!    plain meshes with the same shape and UVs. The three small spheres stand for objects that
//!    move: they have no lightmap, so they stay black;
//! 3. the same, plus an irradiance volume from `bake_irradiance_volume`. Each moving sphere now
//!    receives the light of the probes around it, including the one in the large sphere's shadow;
//! 4. the same, plus distance fog over a floor grid and a mirror, two clouds of dust and two
//!    plumes of smoke, all ignoring the volume: the fog is one flat colour and the dust and
//!    smoke in the shadows glow;
//! 5. the same, with the fog, the dust and the smoke taking the light of the probes.
//!
//! ```bash
//! cargo run -p relic-render --example lightmap --release -- --out target/lightmap.png
//! ```

#![forbid(unsafe_code)]

use std::error::Error;
use std::f32::consts::{FRAC_PI_2, TAU};
use std::path::{Path, PathBuf};

use glam::{Mat4, Quat, Vec2, Vec3};
use relic_core::math::hash;
use relic_core::{
    Aabb, AmbientLight, BakeSettings, DirectionalLight, Fog, Geometry, IrradianceVolume,
    LightmapBake, LineSegments, Mesh, MeshData, NodeId, PerspectiveCamera, PlaneGeometry, Points,
    PointsMaterial, RectAreaLight, Reflector, Scene, Skeleton, SkinnedMesh, SphereGeometry, Sprite,
    StandardMaterial, Texture2D, TextureWrap, Transform, VatMesh, VatSource, Vertex,
    bake_irradiance_volume, bake_lightmaps, pack_vat_position_texture,
};
use relic_render::{GpuContext, OffscreenTarget, Renderer, TargetFormats};

const ROW_WIDTH: u32 = 960;
const ROW_HEIGHT: u32 = 420;
/// Height in pixels of the dark separator between rows.
const GAP: u32 = 6;
const BACKGROUND: u32 = 0x0b0d12;

/// Centre of the baked area light and the point it faces.
const LIGHT_CENTER: Vec3 = Vec3::new(-3.0, 6.0, 3.0);
const LIGHT_TARGET: Vec3 = Vec3::new(0.0, 0.0, -0.5);
/// Side of the square area light, its colour and its radiance.
const LIGHT_SIZE: f32 = 2.8;
const LIGHT_COLOR: [f32; 3] = [1.0, 0.9, 0.76];
const LIGHT_RADIANCE: f32 = 20.0;
const SKY_COLOR: [f32; 3] = [0.2, 0.26, 0.36];
/// Lightmap texels per world unit and paths per texel of the bake.
const BAKE_DENSITY: f32 = 12.0;
const BAKE_SAMPLES: u32 = 128;

/// Control points per side of the VAT sheet.
const SHEET_GRID: u32 = 24;

/// Which pass draws a part of the room.
enum Pass {
    /// A regular mesh.
    Mesh(Geometry),
    /// A skinned mesh bound to one joint, which carries the part's transform.
    Skinned(Geometry),
    /// A VAT sheet whose control points are sampled from the part's surface.
    Vat,
}

/// Probes of the irradiance volume along each axis, and the box they span.
const PROBE_COUNTS: [u32; 3] = [11, 6, 11];
const PROBE_MIN: Vec3 = Vec3::new(-5.0, 0.25, -5.0);
const PROBE_MAX: Vec3 = Vec3::new(5.0, 5.0, 5.0);
/// Radius and centres of the spheres that stand for moving objects: in the open, in the large
/// sphere's shadow, and high up beside the light.
const MOVER_RADIUS: f32 = 0.32;
const MOVERS: [Vec3; 3] = [
    Vec3::new(1.5, 0.6, 2.4),
    Vec3::new(-0.7, 0.45, -1.9),
    Vec3::new(-2.6, 2.6, 1.2),
];

/// Centre and radius of each cloud of dust: in the large sphere's shadow and in the open.
const DUST_CLOUDS: [(Vec3, f32); 2] = [
    (Vec3::new(-0.3, 0.7, -2.3), 0.75),
    (Vec3::new(2.3, 0.9, 2.0), 0.75),
];
const DUST_PER_CLOUD: i32 = 260;
/// Foot of each plume of smoke: in the large sphere's shadow by the wall and in the open.
const SMOKE_PLUMES: [Vec3; 2] = [Vec3::new(-0.5, 0.4, -3.7), Vec3::new(3.7, 0.4, 1.0)];
const SMOKE_PUFFS: i32 = 7;
const FOG_COLOR: [f32; 3] = [0.5, 0.56, 0.66];
/// Half-extent in cells, and height, of the floor grid drawn in the fog.
const GRID_HALF: i32 = 4;
const GRID_Y: f32 = 0.02;
/// The mirror lying on the floor in the fog.
const MIRROR_CENTER: Vec3 = Vec3::new(-1.7, 0.03, 1.9);
const MIRROR_SIZE: f32 = 1.7;

/// One mesh of the room.
struct Part {
    pass: Pass,
    color: [f32; 3],
    transform: Transform,
}

/// Half extent of the VAT sheet.
const SHEET_HALF: f32 = 1.2;

/// A point of the rippled square sheet and its normal, laid out like a VAT grid: `u` along `+X`
/// and `v` along `+Z`.
fn sheet_surface(u: f32, v: f32) -> (Vec3, Vec3) {
    let at = |u: f32, v: f32| {
        let height = 0.16 * (u * TAU * 1.5).sin() * (v * TAU).cos();
        Vec3::new(
            (u * 2.0 - 1.0) * SHEET_HALF,
            height,
            (v * 2.0 - 1.0) * SHEET_HALF,
        )
    };
    let (du, dv) = (
        at(u + 1e-3, v) - at(u - 1e-3, v),
        at(u, v + 1e-3) - at(u, v - 1e-3),
    );
    (at(u, v), dv.cross(du).normalize())
}

/// The VAT sheet as a plain mesh for the baker: one vertex per control point, with the grid's
/// own UVs, which the sheet reads its lightmap through.
fn sheet_mesh() -> Geometry {
    let span = (SHEET_GRID - 1) as f32;
    let vertices = (0..SHEET_GRID * SHEET_GRID)
        .map(|i| {
            let (u, v) = (
                (i % SHEET_GRID) as f32 / span,
                (i / SHEET_GRID) as f32 / span,
            );
            let (position, normal) = sheet_surface(u, v);
            Vertex::new(position.to_array(), normal.to_array(), [u, v])
        })
        .collect();
    let mut indices = Vec::new();
    for row in 0..SHEET_GRID - 1 {
        for col in 0..SHEET_GRID - 1 {
            let corner = (row * SHEET_GRID + col) as u16;
            let below = corner + SHEET_GRID as u16;
            indices.extend([corner, below, corner + 1, corner + 1, below, below + 1]);
        }
    }
    MeshData::new(vertices, indices).into()
}

fn room() -> Vec<Part> {
    let plane = |color, transform| Part {
        pass: Pass::Mesh(PlaneGeometry::new(10.0, 10.0)),
        color,
        transform,
    };
    let sphere = |pass: fn(Geometry) -> Pass, radius: f32, color, x: f32, z: f32| Part {
        pass: pass(SphereGeometry::new(radius, 48)),
        color,
        transform: Transform::from_xyz(x, radius, z),
    };
    let wall = Transform {
        rotation: Quat::from_rotation_x(FRAC_PI_2),
        ..Transform::from_xyz(0.0, 5.0, -5.0)
    };
    vec![
        plane([0.78, 0.76, 0.72], Transform::IDENTITY),
        plane([0.7, 0.72, 0.76], wall),
        sphere(Pass::Mesh, 1.0, [0.86, 0.36, 0.2], -1.8, -1.0),
        sphere(Pass::Skinned, 0.7, [0.2, 0.62, 0.66], 0.6, 0.9),
        sphere(Pass::Mesh, 0.45, [0.9, 0.9, 0.9], 2.2, -0.3),
        Part {
            pass: Pass::Vat,
            color: [0.82, 0.7, 0.3],
            transform: Transform::from_xyz(2.9, 1.5, -2.6),
        },
    ]
}

/// The material every part of the room is drawn and baked with.
fn part_material(part: &Part) -> StandardMaterial {
    // Double-sided, so the floor also blocks rays that start just beneath it, where a resting
    // sphere touches it.
    StandardMaterial::new(part.color, 0.0, 0.9)
        .with_rim(0.0)
        .with_double_sided(true)
}

/// The room as the baker reads it: every part a regular mesh, under an overhead area light and
/// a sky. Returns the scene and each part's node, in the order of `parts`.
fn bake_room(parts: &[Part]) -> (Scene, Vec<NodeId>) {
    let mut scene = Scene::new().with_ambient_light(AmbientLight {
        color: SKY_COLOR,
        intensity: 1.0,
    });
    scene.directional_light.intensity = 0.0;
    scene.environment_intensity = 0.0;
    scene.add_rect_area_light(
        RectAreaLight::from_linear(
            LIGHT_CENTER,
            LIGHT_COLOR,
            LIGHT_RADIANCE,
            LIGHT_SIZE,
            LIGHT_SIZE,
        )
        .aimed_at(LIGHT_TARGET),
    );
    let nodes = parts
        .iter()
        .map(|part| {
            let geometry = match &part.pass {
                Pass::Mesh(geometry) | Pass::Skinned(geometry) => geometry.clone(),
                Pass::Vat => sheet_mesh(),
            };
            scene.add_mesh(Mesh::new(geometry, part_material(part)).with_transform(part.transform))
        })
        .collect();
    (scene, nodes)
}

/// The room, lit at runtime when `baked` is `None`. Otherwise each part reads its square of the
/// atlas of `baked`, whose nodes are listed in the order of `parts`.
fn build_room(parts: &[Part], baked: Option<(&LightmapBake, &[NodeId])>) -> Scene {
    let lightmaps = baked;
    let baked = lightmaps.is_some();
    let to_light = (LIGHT_CENTER - LIGHT_TARGET).normalize();
    let mut scene = Scene::new()
        .with_background(BACKGROUND)
        .with_ambient_light(AmbientLight::new(0xffffff, if baked { 0.0 } else { 0.3 }))
        .with_directional_light(
            DirectionalLight::new(to_light, if baked { 0.0 } else { 1.6 })
                .with_color_hex(0xffe6c2)
                .with_cast_shadow(!baked),
        );
    scene.environment_intensity = 0.0;
    let atlas = lightmaps.and_then(|(bake, nodes)| {
        let texture = scene.add_texture(bake.to_texture()?);
        Some((bake, nodes, texture))
    });
    for (index, part) in parts.iter().enumerate() {
        let material = part_material(part);
        let lightmap = atlas.and_then(|(bake, nodes, texture)| {
            let placement = bake
                .placements()
                .iter()
                .find(|placement| Some(&placement.node) == nodes.get(index))?;
            Some(bake.lightmap(texture, placement))
        });
        match &part.pass {
            Pass::Mesh(geometry) => {
                let mut mesh = Mesh::new(geometry.clone(), material).with_transform(part.transform);
                mesh.lightmap = lightmap;
                scene.add_mesh(mesh);
            }
            Pass::Skinned(geometry) => {
                let mesh = geometry.to_mesh_data();
                let count = mesh.vertices.len();
                let joint = scene.add_group("joint", part.transform);
                let mut skin = SkinnedMesh::new(
                    mesh,
                    vec![[0; 4]; count],
                    vec![[1.0, 0.0, 0.0, 0.0]; count],
                    Skeleton::new(vec![joint], vec![Mat4::IDENTITY]),
                    material,
                );
                skin.lightmap = lightmap;
                scene.add_skinned_mesh(skin);
            }
            Pass::Vat => {
                let half = Vec3::new(SHEET_HALF, 0.5, SHEET_HALF);
                let bounds = Aabb::new(-half, half);
                let span = (SHEET_GRID - 1) as f32;
                let points: Vec<Vec3> = (0..SHEET_GRID * SHEET_GRID)
                    .map(|i| {
                        let (u, v) = ((i % SHEET_GRID) as f32, (i / SHEET_GRID) as f32);
                        sheet_surface(u / span, v / span).0
                    })
                    .collect();
                let positions = pack_vat_position_texture(SHEET_GRID, SHEET_GRID, bounds, &points);
                let source = VatSource::from_texture(
                    scene.add_texture(positions),
                    SHEET_GRID,
                    SHEET_GRID,
                    bounds,
                );
                let mut sheet = VatMesh::new(source, material).with_transform(part.transform);
                sheet.lightmap = lightmap;
                scene.add_vat_mesh(sheet);
            }
        }
    }
    scene
}

/// Adds the moving spheres to `room`. They carry no lightmap: `volume` is their baked light.
fn with_movers(mut room: Scene, volume: Option<IrradianceVolume>) -> Scene {
    for center in MOVERS {
        let material = StandardMaterial::new([0.92, 0.9, 0.86], 0.0, 0.9).with_rim(0.0);
        room.add_mesh(
            Mesh::new(SphereGeometry::new(MOVER_RADIUS, 32), material).with_position(center),
        );
    }
    room.irradiance_volume = volume;
    room
}

/// A round puff that fades out toward its edge.
fn puff_texture() -> Texture2D {
    const SIZE: u32 = 64;
    let mut rgba = Vec::with_capacity((SIZE * SIZE * 4) as usize);
    for i in 0..SIZE * SIZE {
        let at = |k: u32| (k as f32 + 0.5) / SIZE as f32 * 2.0 - 1.0;
        let r2 = at(i % SIZE).powi(2) + at(i / SIZE).powi(2);
        let alpha = (1.0 - r2).clamp(0.0, 1.0).powi(2);
        rgba.extend([255, 255, 255, (alpha * 255.0).round() as u8]);
    }
    Texture2D::from_rgba8(SIZE, SIZE, rgba).with_wrap(TextureWrap::ClampToEdge)
}

/// Adds distance fog, dust and smoke to `room`. With `probe_light` all three take the light of
/// the room's irradiance volume; without it they are drawn in their own colour.
fn with_haze(mut room: Scene, probe_light: bool) -> Scene {
    room.fog = Some(Fog::from_linear(FOG_COLOR, 6.0, 18.0).with_probe_light(probe_light));
    for (cloud, (center, radius)) in DUST_CLOUDS.into_iter().enumerate() {
        let seed = cloud as i32 * 4;
        let positions = (0..DUST_PER_CLOUD)
            .map(|i| {
                let offset = Vec3::new(hash(i, seed), hash(i, seed + 1), hash(i, seed + 2));
                // Cubing the distance gathers the dust toward the middle of the cloud.
                center + (offset * 2.0 - 1.0) * radius * hash(i, seed + 3).powi(3).max(0.15)
            })
            .collect();
        let material = PointsMaterial::new([0.95, 0.93, 0.88], 0.07)
            .with_opacity(0.85)
            .with_probe_light(probe_light);
        room.add_points(Points::new(positions, material));
    }
    // A floor grid and a mirror: lines and reflectors fade into the same fog as the meshes.
    let grid: Vec<[Vec3; 2]> = (-GRID_HALF..=GRID_HALF)
        .flat_map(|i| {
            let (at, half) = (i as f32, GRID_HALF as f32);
            [
                [Vec3::new(at, GRID_Y, -half), Vec3::new(at, GRID_Y, half)],
                [Vec3::new(-half, GRID_Y, at), Vec3::new(half, GRID_Y, at)],
            ]
        })
        .collect();
    room.add_lines(LineSegments::new(&grid, [0.02, 0.02, 0.025, 1.0]));
    room.add_reflector(Reflector::new(MIRROR_SIZE, MIRROR_SIZE).with_position(MIRROR_CENTER));
    let puff = room.add_texture(puff_texture());
    for (plume, foot) in SMOKE_PLUMES.into_iter().enumerate() {
        for i in 0..SMOKE_PUFFS {
            let rise = i as f32 / (SMOKE_PUFFS - 1) as f32;
            let sway = (hash(i, 20 + plume as i32) - 0.5) * 0.5;
            let size = 0.7 + rise * 0.7;
            room.add_sprite(
                Sprite::new(Vec2::splat(size), [0.9, 0.9, 0.92, 0.5])
                    .with_texture(puff)
                    .with_position(foot + Vec3::new(sway, rise * 2.1, sway * 0.5))
                    .with_probe_light(probe_light),
            );
        }
    }
    room
}

fn write_png(path: &Path, width: u32, height: u32, rgba: &[u8]) -> Result<(), Box<dyn Error>> {
    if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir)?;
    }
    let file = std::io::BufWriter::new(std::fs::File::create(path)?);
    let mut encoder = png::Encoder::new(file, width, height);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    encoder.write_header()?.write_image_data(rgba)?;
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut out = PathBuf::from("target/lightmap.png");
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--out" => out = PathBuf::from(args.next().ok_or("--out needs a path")?),
            "-h" | "--help" => {
                println!("lightmap [--out PATH]");
                return Ok(());
            }
            other => return Err(format!("unknown argument {other}").into()),
        }
    }

    let gpu = GpuContext::headless()?;
    let formats = TargetFormats::default();
    let target = OffscreenTarget::new(&gpu.device, ROW_WIDTH, ROW_HEIGHT, formats);
    let camera = PerspectiveCamera::new(0.7, ROW_WIDTH as f32 / ROW_HEIGHT as f32, 0.1, 80.0)
        .look_at(Vec3::new(1.6, 3.4, 8.2), Vec3::new(0.0, 0.9, -0.8))
        .into_camera();

    let parts = room();
    // The bakes see only the room: what moves is not part of the baked light.
    let (bake_scene, nodes) = bake_room(&parts);
    let settings = BakeSettings::default()
        .with_texels_per_unit(BAKE_DENSITY)
        .with_samples(BAKE_SAMPLES);
    let bake = bake_lightmaps(&bake_scene, &settings);
    let volume = bake_irradiance_volume(&bake_scene, PROBE_MIN, PROBE_MAX, PROBE_COUNTS, &settings);
    let room = build_room(&parts, None);
    let baked_room = build_room(&parts, Some((&bake, &nodes)));
    let probed_room = with_movers(baked_room.clone(), Some(volume));
    let rows = [
        with_movers(room, None),
        with_movers(baked_room, None),
        probed_room.clone(),
        with_haze(probed_room.clone(), false),
        with_haze(probed_room, true),
    ];

    let height = ROW_HEIGHT * rows.len() as u32 + GAP * (rows.len() as u32 - 1);
    let mut image = vec![0_u8; (ROW_WIDTH * height * 4) as usize];
    for px in image.as_chunks_mut::<4>().0 {
        *px = [0x0b, 0x0d, 0x12, 0xff];
    }
    for (row, scene) in rows.iter().enumerate() {
        let mut renderer = Renderer::new(&gpu.device, formats);
        renderer.render(&gpu.device, &gpu.queue, scene, &camera, &target);
        let rgba = target.read_rgba(&gpu.device, &gpu.queue)?;
        let start = (row as u32 * (ROW_HEIGHT + GAP) * ROW_WIDTH * 4) as usize;
        image[start..start + rgba.len()].copy_from_slice(&rgba);
    }

    write_png(&out, ROW_WIDTH, height, &image)?;
    println!("wrote {} ({ROW_WIDTH}x{height})", out.display());
    Ok(())
}
