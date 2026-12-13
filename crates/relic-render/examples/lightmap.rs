//! Headless comparison of realtime and baked lighting (`lightmap`).
//!
//! Renders the same room five times into one PNG, top to bottom. The room holds regular
//! meshes, a skinned sphere posed by its joint and a rippled VAT sheet, and all of them take a
//! lightmap:
//!
//! 1. lit at runtime by a shadow-mapped directional light and a flat ambient term;
//! 2. lit by lightmaps alone, with every runtime light switched off. A small ray caster in this
//!    example bakes an overhead area light and the sky into one texture per mesh, so the shadows
//!    are soft and surfaces darken where they meet. The three small spheres stand for objects
//!    that move: they have no lightmap, so they stay black;
//! 3. the same, plus an irradiance volume baked by the same ray caster. Each moving sphere now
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
use std::f32::consts::{FRAC_PI_2, PI, TAU};
use std::path::{Path, PathBuf};

use glam::{Mat4, Quat, Vec2, Vec3};
use relic_core::math::hash;
use relic_core::{
    Aabb, AmbientCube, AmbientLight, DirectionalLight, Fog, Geometry, IrradianceVolume, Lightmap,
    LineSegments, Mesh, PerspectiveCamera, PlaneGeometry, Points, PointsMaterial, Ray, Reflector,
    Scene, Skeleton, SkinnedMesh, SphereGeometry, Sprite, StandardMaterial, Texture2D, TextureWrap,
    Transform, VatMesh, VatSource, pack_vat_position_texture,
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
/// Half the side of the square area light.
const LIGHT_HALF_SIZE: f32 = 1.4;
const LIGHT_COLOR: Vec3 = Vec3::new(1.0, 0.9, 0.76);
const SKY_COLOR: Vec3 = Vec3::new(0.2, 0.26, 0.36);
/// Samples per axis of the area light, and sky directions per texel.
const LIGHT_GRID: u32 = 6;
const SKY_SAMPLES: u32 = 36;
/// Brightest value a baked texel can hold; the lightmap intensity restores it.
const BAKE_RANGE: f32 = 2.0;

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

/// One mesh of the room and the surface point behind each of its lightmap UVs.
struct Part {
    pass: Pass,
    color: [f32; 3],
    transform: Transform,
    /// Lightmap resolution.
    size: (u32, u32),
    /// Local-space position and normal at a UV.
    surface: fn(f32, f32, f32) -> (Vec3, Vec3),
    /// Size parameter passed to [`Self::surface`]: the radius or the half extent.
    extent: f32,
}

/// A point of a square plane of half extent `half`, as `PlaneGeometry` lays out its UVs.
fn plane_surface(u: f32, v: f32, half: f32) -> (Vec3, Vec3) {
    let side = half * 2.0;
    (Vec3::new(u * side - half, 0.0, half - v * side), Vec3::Y)
}

/// A point of a sphere of radius `radius`, as `SphereGeometry` lays out its UVs.
fn sphere_surface(u: f32, v: f32, radius: f32) -> (Vec3, Vec3) {
    let (sin_phi, cos_phi) = (v * PI).sin_cos();
    let (sin_theta, cos_theta) = (u * TAU).sin_cos();
    let n = Vec3::new(sin_phi * cos_theta, cos_phi, sin_phi * sin_theta);
    (n * radius, n)
}

/// A point of a rippled square sheet of half extent `half`, laid out like a VAT grid: `u` along
/// `+X` and `v` along `+Z`.
fn sheet_surface(u: f32, v: f32, half: f32) -> (Vec3, Vec3) {
    let at = |u: f32, v: f32| {
        let height = 0.16 * (u * TAU * 1.5).sin() * (v * TAU).cos();
        Vec3::new((u * 2.0 - 1.0) * half, height, (v * 2.0 - 1.0) * half)
    };
    let (du, dv) = (
        at(u + 1e-3, v) - at(u - 1e-3, v),
        at(u, v + 1e-3) - at(u, v - 1e-3),
    );
    (at(u, v), dv.cross(du).normalize())
}

fn room() -> Vec<Part> {
    let plane = |color, transform| Part {
        pass: Pass::Mesh(PlaneGeometry::new(10.0, 10.0)),
        color,
        transform,
        size: (128, 128),
        surface: plane_surface,
        extent: 5.0,
    };
    let sphere = |pass: fn(Geometry) -> Pass, radius: f32, color, x: f32, z: f32| Part {
        pass: pass(SphereGeometry::new(radius, 48)),
        color,
        transform: Transform::from_xyz(x, radius, z),
        size: (96, 48),
        surface: sphere_surface,
        extent: radius,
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
            size: (96, 96),
            surface: sheet_surface,
            extent: 1.2,
        },
    ]
}

/// The room, lit at runtime when `lightmaps` is `None` and by one lightmap per part otherwise.
fn build_room(parts: &[Part], lightmaps: Option<Vec<Texture2D>>) -> Scene {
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
    let mut lightmaps = lightmaps.map(Vec::into_iter);
    for part in parts {
        // Double-sided, so the floor also blocks rays that start just beneath it, where a
        // resting sphere touches it.
        let material = StandardMaterial::new(part.color, 0.0, 0.9)
            .with_rim(0.0)
            .with_double_sided(true);
        let texture = lightmaps.as_mut().and_then(Iterator::next);
        let lightmap = texture
            .map(|texture| Lightmap::new(scene.add_texture(texture)).with_intensity(BAKE_RANGE));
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
                let half = Vec3::new(part.extent, 0.5, part.extent);
                let bounds = Aabb::new(-half, half);
                let span = (SHEET_GRID - 1) as f32;
                let points: Vec<Vec3> = (0..SHEET_GRID * SHEET_GRID)
                    .map(|i| {
                        let (u, v) = ((i % SHEET_GRID) as f32, (i / SHEET_GRID) as f32);
                        (part.surface)(u / span, v / span, part.extent).0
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

/// Whether nothing in `scene` blocks `ray` before it has travelled `reach`.
fn unblocked(scene: &Scene, ray: &Ray, reach: f32) -> bool {
    scene.pick(ray).is_none_or(|hit| hit.distance >= reach)
}

/// Light arriving at the surface point `origin` with normal `n`: the area light and the sky,
/// each weighted by how much of it the rest of the room leaves visible.
fn incoming_light(scene: &Scene, origin: Vec3, n: Vec3) -> Vec3 {
    let light_n = (LIGHT_TARGET - LIGHT_CENTER).normalize();
    let light_u = light_n.any_orthonormal_vector();
    let light_v = light_n.cross(light_u);
    let mut direct = 0.0;
    for i in 0..LIGHT_GRID * LIGHT_GRID {
        let cell = |k: u32| ((k as f32 + 0.5) / LIGHT_GRID as f32 * 2.0 - 1.0) * LIGHT_HALF_SIZE;
        let on_light =
            LIGHT_CENTER + light_u * cell(i % LIGHT_GRID) + light_v * cell(i / LIGHT_GRID);
        let to_light = on_light - origin;
        let distance = to_light.length();
        let dir = to_light / distance;
        let facing = n.dot(dir) * light_n.dot(-dir);
        if facing > 0.0 && unblocked(scene, &Ray::new(origin, dir), distance - 1e-3) {
            direct += facing / (distance * distance);
        }
    }
    let direct = direct / (LIGHT_GRID * LIGHT_GRID) as f32 * 62.0;

    // Cosine-weighted directions around the normal, the same set at every texel.
    let tangent = n.any_orthonormal_vector();
    let bitangent = n.cross(tangent);
    let mut open = 0.0;
    for i in 0..SKY_SAMPLES as i32 {
        let (r, angle) = (hash(i, 0).sqrt(), hash(i, 1) * TAU);
        let dir = tangent * (r * angle.cos())
            + bitangent * (r * angle.sin())
            + n * (1.0 - r * r).max(0.0).sqrt();
        if unblocked(scene, &Ray::new(origin, dir), f32::INFINITY) {
            open += 1.0;
        }
    }
    LIGHT_COLOR * direct + SKY_COLOR * (open / SKY_SAMPLES as f32)
}

/// Bakes the light arriving at every texel of `part` into a linear lightmap.
fn bake(scene: &Scene, part: &Part) -> Texture2D {
    let (width, height) = part.size;
    let mut rgba = Vec::with_capacity((width * height * 4) as usize);
    for y in 0..height {
        for x in 0..width {
            let u = (x as f32 + 0.5) / width as f32;
            let v = (y as f32 + 0.5) / height as f32;
            let (local, normal) = (part.surface)(u, v, part.extent);
            let n = part.transform.rotation * normal;
            let origin = part.transform.rotation * local + part.transform.position + n * 2e-2;
            let light = incoming_light(scene, origin, n) / BAKE_RANGE;
            rgba.extend(
                light
                    .to_array()
                    .map(|c| (c.clamp(0.0, 1.0) * 255.0).round() as u8),
            );
            rgba.push(255);
        }
    }
    Texture2D::from_rgba8(width, height, rgba)
        .with_srgb(false)
        .with_wrap(TextureWrap::ClampToEdge)
}

/// Bakes the light arriving from each axis direction at a grid of points in the room.
fn bake_volume(scene: &Scene) -> IrradianceVolume {
    IrradianceVolume::from_fn(PROBE_MIN, PROBE_MAX, PROBE_COUNTS, |position| {
        let faces = [
            Vec3::X,
            Vec3::NEG_X,
            Vec3::Y,
            Vec3::NEG_Y,
            Vec3::Z,
            Vec3::NEG_Z,
        ];
        AmbientCube::new(faces.map(|n| incoming_light(scene, position, n).to_array()))
    })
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
    let room = build_room(&parts, None);
    let lightmaps = parts.iter().map(|part| bake(&room, part)).collect();
    let volume = bake_volume(&room);
    let baked_room = build_room(&parts, Some(lightmaps));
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
