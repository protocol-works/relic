//! `geometry` — a gallery of Relic's procedural curve, shape, and sweep geometry: a beveled
//! [`ExtrudeGeometry`] star and gear plate (holes included), a [`LatheGeometry`] goblet, a closed
//! [`TubeGeometry`] trefoil knot, a Bézier heart with a rounded bevel, and a rail profile swept
//! along a [`CatmullRomCurve3`].
//!
//! Pass any TrueType font with `--font` to add 3D typography: a beveled [`TextGeometry`] title
//! extruded from the font's vector outlines, and a crisp signed-distance-field
//! ([`SdfFontAtlas`]) caption in front of every exhibit.
//!
//! ```text
//! cargo run -p relic-example-geometry --release -- --out out/geometry.png
//! cargo run -p relic-example-geometry --release -- --font path/to/Font.ttf --text RELIC
//! ```

#![forbid(unsafe_code)]

use std::error::Error;
use std::f32::consts::{FRAC_PI_2, TAU};
use std::path::{Path, PathBuf};

use relic::prelude::*;

const BG: u32 = 0x07080b;

struct Args {
    out: PathBuf,
    width: u32,
    height: u32,
    yaw: f32,
    font: Option<PathBuf>,
    text: String,
}

fn parse_args() -> Result<Args, Box<dyn Error>> {
    let mut args = Args {
        out: PathBuf::from("out/geometry.png"),
        width: 1280,
        height: 720,
        yaw: 0.0,
        font: None,
        text: String::from("RELIC"),
    };
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        let mut value = || it.next().ok_or_else(|| format!("{flag} needs a value"));
        match flag.as_str() {
            "--out" => args.out = PathBuf::from(value()?),
            "--size" => {
                let v = value()?;
                let (w, h) = v.split_once('x').ok_or("--size expects WxH")?;
                args.width = w.parse::<u32>()?.max(1);
                args.height = h.parse::<u32>()?.max(1);
            }
            "--yaw" => args.yaw = value()?.parse::<f32>()?,
            "--font" => args.font = Some(PathBuf::from(value()?)),
            "--text" => args.text = value()?,
            "-h" | "--help" => {
                println!(
                    "geometry [--out PATH] [--size WxH] [--yaw RADIANS] [--font TTF] [--text TITLE]"
                );
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument {other}").into()),
        }
    }
    Ok(args)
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

/// A classic `(2, 3)` torus knot: the kind of custom curve [`TubeGeometry`] is made for.
#[derive(Debug)]
struct TrefoilKnot {
    scale: f32,
}

impl Curve<Vec3> for TrefoilKnot {
    fn point(&self, t: f32) -> Vec3 {
        let a = t * TAU;
        Vec3::new(
            a.sin() + 2.0 * (2.0 * a).sin(),
            a.cos() - 2.0 * (2.0 * a).cos(),
            -(3.0 * a).sin(),
        ) * self.scale
    }
}

/// A spur gear outline with a keyed bore and lightening holes.
fn gear_shape(teeth: u32) -> Shape2D {
    let (root, tip) = (0.62, 0.78);
    let outline: Vec<Vec2> = (0..teeth * 4)
        .map(|i| {
            let radius = if i % 4 < 2 { tip } else { root };
            // Narrow the tooth crest relative to its root for a trapezoidal flank.
            let nudge = match i % 4 {
                0 => 0.18,
                1 => -0.18,
                _ => 0.0,
            };
            let angle = (i as f32 + nudge) / (teeth * 4) as f32 * TAU;
            Vec2::from_angle(angle) * radius
        })
        .collect();
    let mut gear = Shape2D::from_points(&outline).with_hole(Path2D::circle(Vec2::ZERO, 0.16));
    for i in 0..5 {
        let center = Vec2::from_angle(i as f32 / 5.0 * TAU + 0.3) * 0.39;
        gear.add_hole(Path2D::circle(center, 0.1));
    }
    gear
}

/// A heart drawn with four cubic Béziers.
fn heart_shape() -> Shape2D {
    Shape2D::new(
        Path2D::new()
            .move_to(Vec2::new(0.0, -0.55))
            .cubic_to(
                Vec2::new(-0.2, -0.3),
                Vec2::new(-0.75, 0.0),
                Vec2::new(-0.75, 0.3),
            )
            .cubic_to(
                Vec2::new(-0.75, 0.75),
                Vec2::new(-0.15, 0.8),
                Vec2::new(0.0, 0.42),
            )
            .cubic_to(
                Vec2::new(0.15, 0.8),
                Vec2::new(0.75, 0.75),
                Vec2::new(0.75, 0.3),
            )
            .cubic_to(
                Vec2::new(0.75, 0.0),
                Vec2::new(0.2, -0.3),
                Vec2::new(0.0, -0.55),
            ),
    )
}

/// A goblet profile as `(radius, height)` pairs: a quadratic-Bézier bowl on a stepped stem.
fn goblet_profile() -> Vec<Vec2> {
    let mut profile = vec![
        Vec2::new(0.0, 0.0),
        Vec2::new(0.42, 0.0),
        Vec2::new(0.42, 0.05),
        Vec2::new(0.1, 0.14),
        Vec2::new(0.07, 0.62),
    ];
    let bowl = QuadraticBezierCurve2::new(
        Vec2::new(0.07, 0.62),
        Vec2::new(0.52, 0.72),
        Vec2::new(0.4, 1.3),
    );
    profile.extend(bowl.points(16).into_iter().skip(1));
    // Rim thickness, then back down the inside of the bowl to the axis.
    profile.push(Vec2::new(0.36, 1.3));
    let inner = QuadraticBezierCurve2::new(
        Vec2::new(0.36, 1.3),
        Vec2::new(0.46, 0.78),
        Vec2::new(0.0, 0.7),
    );
    profile.extend(inner.points(16).into_iter().skip(1));
    profile
}

/// Adds an extruded title above the gallery and an SDF caption in front of each exhibit.
fn add_typography(scene: &mut Scene, font: &Font, title: &str, captions: &[(&'static str, f32)]) {
    // Vector outlines → beveled solid lettering, one merged mesh.
    let options = TextOptions::default()
        .with_size(1.1)
        .with_depth(0.3)
        .with_curve_segments(8)
        .with_bevel(Bevel::new(0.035, 0.03).with_segments(3))
        .with_align(TextAlign::Center);
    let lettering = StandardMaterial::metal_hex(0xf4c75c, 0.32);
    scene.add(
        Mesh::new(TextGeometry::new(title, font, &options), lettering)
            .with_name("Title")
            .with_xyz(0.0, 2.45, -1.7),
    );

    // One distance-field atlas serves every caption at any size.
    let atlas = SdfFontAtlas::ascii(font, &SdfAtlasConfig::default());
    let texture = scene.add_texture(atlas.texture().clone());
    let ink = SdfFontAtlas::material(texture, 0xe9edf5).with_roughness(0.9);
    let caption = TextOptions::default()
        .with_size(0.17)
        .with_align(TextAlign::Center);
    for &(label, x) in captions {
        scene.add(
            Mesh::new(SdfTextGeometry::new(label, font, &atlas, &caption), ink)
                // Pulled slightly toward the center so the outermost captions stay in frame.
                .with_xyz(x * 0.94, 0.06, 1.86)
                .with_rotation(Quat::from_rotation_x(-0.75)),
        );
    }
}

fn build_gallery(typography: Option<(&Font, &str)>) -> (Scene, Vec<(&'static str, usize)>) {
    let mut scene = Scene::new()
        .with_background(BG)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.3))
        .with_hemisphere_light(HemisphereLight::new(0xa9c4ff, 0x1a1410, 0.35))
        .with_directional_light(
            DirectionalLight::new(Vec3::new(-0.55, 0.72, 0.42), 2.1)
                .with_color_hex(0xfff4e6)
                .with_cast_shadow(true),
        )
        .with_fog(Fog::new(BG, 16.0, 40.0));
    scene.add_point_light(PointLight::new(
        Vec3::new(3.5, 2.6, 3.0),
        0x7fb4ff,
        2.4,
        12.0,
    ));

    let runway = StandardMaterial::from_hex(0x50555f)
        .with_metallic(0.05)
        .with_roughness(0.78);
    scene.add(Mesh::new(BoxGeometry::new(11.6, 0.16, 4.2), runway).with_xyz(0.0, -0.08, 0.0));

    let upright = Quat::IDENTITY;
    let mut exhibits: Vec<(&'static str, usize)> = Vec::new();
    let mut captions: Vec<(&'static str, f32)> = Vec::new();
    let mut place = |scene: &mut Scene,
                     name: &'static str,
                     geometry: Geometry,
                     material: StandardMaterial,
                     position: Vec3,
                     rotation: Quat| {
        let triangles = geometry.to_mesh_data().triangle_count();
        exhibits.push((name, triangles));
        captions.push((name, position.x));
        scene.add(
            Mesh::new(geometry, material)
                .with_name(name)
                .with_position(position)
                .with_rotation(rotation),
        );
    };

    // Beveled star: hard 72° tips, rounded rim.
    let star = ExtrudeGeometry::new(
        &Shape2D::star(0.8, 0.36, 5),
        &ExtrudeOptions::default()
            .with_depth(0.22)
            .with_bevel(Bevel::new(0.06, 0.05).with_segments(4)),
    );
    place(
        &mut scene,
        "Beveled Star",
        star,
        StandardMaterial::gold(),
        Vec3::new(-4.45, 0.92, -0.1),
        Quat::from_rotation_y(0.35),
    );

    // Gear plate: six holes bridged into one outline, chamfered edges.
    let gear = ExtrudeGeometry::new(
        &gear_shape(14),
        &ExtrudeOptions::default()
            .with_depth(0.2)
            .with_curve_segments(10)
            .with_bevel(Bevel::chamfer(0.025, 0.025)),
    );
    place(
        &mut scene,
        "Gear Plate",
        gear,
        StandardMaterial::chrome(),
        Vec3::new(-2.65, 0.84, 0.1),
        Quat::from_rotation_y(-0.25),
    );

    // Lathed goblet with a hollow bowl.
    place(
        &mut scene,
        "Lathed Goblet",
        LatheGeometry::new(&goblet_profile(), &LatheOptions::new(64)),
        StandardMaterial::copper(),
        Vec3::new(-0.9, 0.0, 0.2),
        upright,
    );

    // Closed tube along a trefoil knot on twist-free frames.
    let knot = TubeGeometry::new(
        &TrefoilKnot { scale: 0.27 },
        &TubeOptions::new(0.085)
            .with_tubular_segments(220)
            .with_radial_segments(14)
            .with_closed(true),
    );
    place(
        &mut scene,
        "Trefoil Tube",
        knot,
        StandardMaterial::ceramic(),
        Vec3::new(0.95, 0.98, 0.0),
        Quat::from_rotation_y(0.2),
    );

    // Bézier heart with a deep rounded bevel.
    let heart = ExtrudeGeometry::new(
        &heart_shape(),
        &ExtrudeOptions::default()
            .with_depth(0.12)
            .with_curve_segments(20)
            .with_bevel(Bevel::new(0.14, 0.12).with_segments(8)),
    );
    place(
        &mut scene,
        "Bezier Heart",
        heart,
        StandardMaterial::from_hex(0xc62f3f)
            .with_metallic(0.15)
            .with_roughness(0.28),
        Vec3::new(2.8, 0.85, 0.1),
        Quat::from_rotation_y(-0.3),
    );

    // A rounded rail profile swept along a rising spline.
    let spine = CatmullRomCurve3::new(vec![
        Vec3::new(-0.7, 0.12, 0.5),
        Vec3::new(-0.2, 0.5, -0.4),
        Vec3::new(0.35, 0.95, 0.4),
        Vec3::new(0.2, 1.45, -0.3),
        Vec3::new(-0.3, 1.75, 0.1),
    ]);
    let rail = ExtrudeGeometry::along(
        &Shape2D::rounded_rect(0.34, 0.12, 0.05),
        &spine,
        &SweepOptions::new(120).with_curve_segments(6),
    );
    place(
        &mut scene,
        "Swept Rail",
        rail,
        StandardMaterial::obsidian(),
        Vec3::new(4.5, 0.0, 0.0),
        upright,
    );

    // A flat double-sided shape: a triangulated rounded strip as a floor inlay.
    let inlay = StandardMaterial::metal_hex(0xf4c75c, 0.35).with_double_sided(true);
    scene.add(
        Mesh::new(
            ShapeGeometry::new(&Shape2D::rounded_rect(11.0, 0.12, 0.06), 8),
            inlay,
        )
        .with_xyz(0.0, 0.004, 1.6)
        .with_rotation(Quat::from_rotation_x(-FRAC_PI_2)),
    );

    if let Some((font, title)) = typography {
        add_typography(&mut scene, font, title, &captions);
    }
    (scene, exhibits)
}

fn main() -> Result<(), Box<dyn Error>> {
    let args = parse_args()?;
    let gpu = GpuContext::headless()?;
    let target = OffscreenTarget::new(
        &gpu.device,
        args.width,
        args.height,
        TargetFormats::default(),
    );
    let mut renderer = Renderer::new(&gpu.device, target.formats());
    let font = args.font.as_deref().map(load_font_from_path).transpose()?;
    let (scene, exhibits) = build_gallery(font.as_ref().map(|font| (font, args.text.as_str())));

    let mut rig = SpringCamera::new(Vec3::new(0.0, 0.8, 0.0), 0.0, 0.26, 11.2).with_fov_y(0.56);
    rig.yaw.snap(args.yaw);
    rig.step(1.0 / 60.0);
    let camera = rig.camera(target.aspect());

    renderer.render(&gpu.device, &gpu.queue, &scene, &camera, &target);
    let rgba = target.read_rgba(&gpu.device, &gpu.queue)?;
    write_png(&args.out, target.width(), target.height(), &rgba)?;

    let summary: Vec<String> = exhibits
        .iter()
        .map(|(name, triangles)| format!("{name} ({triangles} tris)"))
        .collect();
    println!("wrote {} — {}", args.out.display(), summary.join(", "));
    Ok(())
}
