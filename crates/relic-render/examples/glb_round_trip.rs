//! `glb_round_trip` — exports a textured, skinned, morphed, animated scene with
//! [`GltfExporter`], loads the `.glb` back with [`parse_glb`], and renders both side by side.
//!
//! ```text
//! cargo run -p relic-render --example glb_round_trip --release -- --out out/glb_round_trip.png
//! cargo run -p relic-render --example glb_round_trip --release -- --at 0.0 --glb out/scene.glb
//! ```
//!
//! The left half is the authored [`Scene`]; the right half is the same studio lighting around
//! whatever came back out of the file. Lights and the camera are not part of the export, so both
//! halves share them, and the mean per-pixel difference is printed. What remains is renderer
//! shading keyed on procedural shapes (box edge bevels, the shared sphere tessellation) and the
//! Relic-only `rim` material term, none of which a triangle mesh in a `.glb` can carry.

#![forbid(unsafe_code)]

use std::error::Error;
use std::f32::consts::{FRAC_PI_2, TAU};
use std::path::{Path, PathBuf};

use glam::{Quat, Vec3};
use relic_core::{
    AmbientLight, AnimationClip, AnimationMixer, BoxGeometry, Camera, DirectionalLight,
    GltfExporter, HemisphereLight, KeyframeTrack, Mesh, MeshData, MorphTarget, NodeId,
    PerspectiveCamera, PlaneGeometry, Scene, Skeleton, SkinnedMesh, SphereGeometry,
    StandardMaterial, Texture2D, TextureFilter, TorusGeometry, Transform, Vertex, encode_png,
    parse_glb,
};
use relic_render::{GpuContext, OffscreenTarget, Renderer, TargetFormats};

const BG: u32 = 0x0b0d12;
const PANEL: (u32, u32) = (960, 640);
const GAP: u32 = 6;

struct Args {
    out: PathBuf,
    glb: PathBuf,
    at: f32,
}

fn parse_args() -> Result<Args, Box<dyn Error>> {
    let mut args = Args {
        out: PathBuf::from("out/glb_round_trip.png"),
        glb: PathBuf::from("out/glb_round_trip.glb"),
        at: 0.6,
    };
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        let mut value = || it.next().ok_or_else(|| format!("{flag} needs a value"));
        match flag.as_str() {
            "--out" => args.out = PathBuf::from(value()?),
            "--glb" => args.glb = PathBuf::from(value()?),
            "--at" => args.at = value()?.parse::<f32>()?.max(0.0),
            "-h" | "--help" => {
                println!("glb_round_trip [--out PNG] [--glb PATH] [--at SECONDS]");
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument {other}").into()),
        }
    }
    Ok(args)
}

/// Lighting shared by both halves; glTF carries neither lights nor fog.
fn studio() -> Scene {
    Scene::new()
        .with_background(BG)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.18))
        .with_hemisphere_light(HemisphereLight::new(0xbfd4ff, 0x2a2320, 0.55))
        .with_directional_light(
            DirectionalLight::new(Vec3::new(-0.55, 0.75, 0.4), 2.4)
                .with_color_hex(0xfff1dc)
                .with_cast_shadow(true),
        )
}

/// Skinned tube geometry: bind-pose mesh, per-vertex joints and weights, and a `swell` morph target.
struct Tube {
    mesh: MeshData,
    joints: Vec<[u16; 4]>,
    weights: Vec<[f32; 4]>,
    swell: Vec<[f32; 3]>,
}

/// A flexible tube of `rings` vertex loops standing on `base` (skinned vertices are authored in
/// bind-pose world space), rigged to `bones` evenly spaced joints.
fn tube(base: Vec3, radius: f32, height: f32, rings: usize, sides: usize, bones: usize) -> Tube {
    let (mut vertices, mut indices) = (Vec::new(), Vec::new());
    let (mut joints, mut weights, mut swell) = (Vec::new(), Vec::new(), Vec::new());
    for ring in 0..rings {
        let t = ring as f32 / (rings - 1) as f32;
        let taper = radius * (1.0 - 0.45 * t);
        let bone = t * (bones - 1) as f32;
        let (lower, blend) = (bone.floor().min((bones - 2) as f32), bone.fract());
        let blend = if bone >= (bones - 1) as f32 {
            1.0
        } else {
            blend
        };
        for side in 0..=sides {
            let angle = TAU * side as f32 / sides as f32;
            let normal = [angle.cos(), 0.0, angle.sin()];
            vertices.push(Vertex {
                pos: (base + Vec3::new(normal[0] * taper, t * height, normal[2] * taper))
                    .to_array(),
                normal,
                uv: [side as f32 / sides as f32, t],
            });
            joints.push([lower as u16, lower as u16 + 1, 0, 0]);
            weights.push([1.0 - blend, blend, 0.0, 0.0]);
            let bulge = 0.22 * (TAU * 1.5 * t).sin().abs();
            swell.push([normal[0] * bulge, 0.0, normal[2] * bulge]);
        }
    }
    let stride = sides + 1;
    for ring in 0..rings - 1 {
        for side in 0..sides {
            let a = (ring * stride + side) as u16;
            let b = a + stride as u16;
            indices.extend_from_slice(&[a, b, a + 1, a + 1, b, b + 1]);
        }
    }
    Tube {
        mesh: MeshData::new(vertices, indices),
        joints,
        weights,
        swell,
    }
}

/// Builds the showcase into `scene` and returns the clip animating it.
fn populate(scene: &mut Scene) -> AnimationClip {
    let checker = scene.add_texture(
        Texture2D::checkerboard(64, 8, 0x3a4150, 0x262b36).with_filter(TextureFilter::Nearest),
    );
    let floor_rough = scene.add_texture(Texture2D::roughness_checker(64, 8, 0.35, 0.8));
    let grid = scene.add_texture(Texture2D::uv_grid(256, 8, 3, 0xffd27a, 0x1b2330));
    let waves = scene.add_texture(Texture2D::normal_wave(128, 6.0, 0.8));
    let glow = scene.add_texture(Texture2D::radial_glow(64, 0xffffff, 1.6));

    scene.add_mesh(
        Mesh::new(
            PlaneGeometry::new(16.0, 10.0),
            StandardMaterial::dielectric([1.0, 1.0, 1.0], 0.7)
                .with_albedo_map(checker)
                .with_roughness_map(floor_rough)
                .with_uv_scale(4.0, 2.5),
        )
        .with_name("floor"),
    );

    let swatches = [
        ("gold", StandardMaterial::gold()),
        (
            "paint",
            StandardMaterial::clearcoat_paint(0xc0262d, 0.5, 0.05),
        ),
        (
            "textured",
            StandardMaterial::dielectric([1.0, 1.0, 1.0], 0.45)
                .with_albedo_map(grid)
                .with_normal_map(waves)
                .with_normal_scale(0.9),
        ),
        ("velvet", StandardMaterial::velvet(0x3b1030, 0xff9ad5, 0.85)),
        (
            "lamp",
            StandardMaterial::emissive([1.0, 0.5, 0.15], 1.5).with_emissive_map(glow),
        ),
    ];
    let gallery = scene.add_group("gallery", Transform::from_xyz(0.0, 0.0, -0.6));
    for (i, (name, material)) in swatches.into_iter().enumerate() {
        let x = (i as f32 - 2.0) * 2.3;
        let stand = scene.add_group_to(
            gallery,
            format!("{name}_stand"),
            Transform::from_xyz(x, 0.0, 0.0),
        );
        scene.add_mesh_to(
            stand,
            Mesh::new(
                BoxGeometry::new(1.3, 0.5, 1.3),
                StandardMaterial::from_hex(0x596070).with_roughness(0.6),
            )
            .with_name(format!("{name}_plinth"))
            .with_xyz(0.0, 0.25, 0.0),
        );
        scene.add_mesh_to(
            stand,
            Mesh::new(SphereGeometry::new(0.78, 48), material)
                .with_name(name)
                .with_xyz(0.0, 1.3, 0.0),
        );
    }

    // Nested, animated transform hierarchy: a tilted gimbal carrying two rings.
    let gimbal = scene.add_group(
        "gimbal",
        Transform::from_xyz(-4.9, 1.35, 2.6).with_rotation(Quat::from_rotation_z(0.35)),
    );
    let outer = scene.add_mesh_to(
        gimbal,
        Mesh::new(
            TorusGeometry::new(0.8, 0.07, 12, 48),
            StandardMaterial::chrome(),
        )
        .with_name("outer_ring"),
    );
    scene.add_mesh_to(
        outer,
        Mesh::new(
            TorusGeometry::new(0.55, 0.07, 12, 40),
            StandardMaterial::copper(),
        )
        .with_name("inner_ring")
        .with_rotation(Quat::from_rotation_x(FRAC_PI_2)),
    );

    // Skinned, morphing tentacle on a four-bone chain.
    let bone_count = 4;
    let tentacle_base = Vec3::new(5.1, 0.0, 2.4);
    let segment = 0.8;
    let mut bones: Vec<NodeId> = Vec::new();
    for i in 0..bone_count {
        let bone = match bones.last() {
            Some(&parent) => scene.add_group_to(
                parent,
                format!("bone_{i}"),
                Transform::from_xyz(0.0, segment, 0.0),
            ),
            None => scene.add_group("bone_0", Transform::from_translation(tentacle_base)),
        };
        bones.push(bone);
    }
    let tube = tube(tentacle_base, 0.42, segment * 3.0, 25, 20, bone_count);
    let skeleton =
        Skeleton::from_bind_world_matrices(bones.clone(), &scene.graph().world_matrices());
    let tentacle = scene.add_skinned_mesh(
        SkinnedMesh::new(
            tube.mesh,
            tube.joints,
            tube.weights,
            skeleton,
            StandardMaterial::dielectric([0.2, 0.75, 0.6], 0.35).with_clearcoat(0.6, 0.1),
        )
        .with_name("tentacle")
        .with_morph_targets(vec![MorphTarget::new("swell", tube.swell)], vec![0.0]),
    );

    // Morphing crate: a box that stretches upward.
    let stretch: Vec<[f32; 3]> = BoxGeometry::new(1.0, 1.0, 1.0)
        .to_mesh_data()
        .vertices
        .iter()
        .map(|v| [0.0, v.pos[1].max(0.0) * 1.6, 0.0])
        .collect();
    let crate_node = scene.add_mesh(
        Mesh::new(
            BoxGeometry::new(1.0, 1.0, 1.0),
            StandardMaterial::refractive_glass(0xbfe6ff, 1.5, 0.08),
        )
        .with_name("crate")
        .with_xyz(-0.3, 0.5, 3.1)
        .with_morph_targets(vec![MorphTarget::new("stretch", stretch)], vec![0.0]),
    );

    let sway = |phase: f32| {
        vec![
            Quat::IDENTITY,
            Quat::from_rotation_z(0.55 * phase),
            Quat::from_rotation_x(0.4 * phase),
        ]
    };
    let mut tracks = vec![
        KeyframeTrack::rotation(
            outer,
            vec![0.0, 1.0, 2.0],
            vec![
                Quat::IDENTITY,
                Quat::from_rotation_y(2.0),
                Quat::from_rotation_y(4.0),
            ],
        ),
        KeyframeTrack::morph_weights(tentacle, vec![0.0, 1.0, 2.0], 1, vec![0.0, 1.0, 0.0]),
        KeyframeTrack::morph_weights(crate_node, vec![0.0, 1.0, 2.0], 1, vec![0.0, 1.0, 0.0]),
        KeyframeTrack::translation(
            crate_node,
            vec![0.0, 1.0, 2.0],
            vec![
                Vec3::new(-0.3, 0.5, 3.1),
                Vec3::new(0.5, 0.5, 3.5),
                Vec3::new(-0.3, 0.5, 3.1),
            ],
        ),
    ];
    for (i, &bone) in bones.iter().enumerate().skip(1) {
        let phase = if i % 2 == 0 { -1.0 } else { 1.0 };
        tracks.push(KeyframeTrack::rotation(
            bone,
            vec![0.0, 1.0, 2.0],
            sway(phase),
        ));
    }
    AnimationClip::new("showcase", tracks)
}

fn render(
    gpu: &GpuContext,
    renderer: &mut Renderer,
    target: &OffscreenTarget,
    scene: &Scene,
) -> Result<Vec<u8>, Box<dyn Error>> {
    let camera: Camera = PerspectiveCamera::new(0.62, target.aspect(), 0.1, 100.0)
        .look_at(Vec3::new(0.0, 5.8, 14.4), Vec3::new(0.0, 1.0, 0.7))
        .into();
    renderer.render(&gpu.device, &gpu.queue, scene, &camera, target);
    Ok(target.read_rgba(&gpu.device, &gpu.queue)?)
}

fn write_file(path: &Path, bytes: &[u8]) -> Result<(), Box<dyn Error>> {
    if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir)?;
    }
    Ok(std::fs::write(path, bytes)?)
}

fn main() -> Result<(), Box<dyn Error>> {
    let args = parse_args()?;

    // Author the scene and pose it at `--at` seconds.
    let mut original = studio();
    let mut mixer = AnimationMixer::new();
    let clip = mixer.add_clip(populate(&mut original));

    // Export (bind pose + clip), then rebuild a second scene purely from the file's bytes.
    let glb = GltfExporter::new()
        .with_clips(mixer.clips())
        .write_glb(&original);
    write_file(&args.glb, &glb)?;
    let asset = parse_glb(&glb)?;
    let mut restored = studio();
    let mut restored_mixer = AnimationMixer::new();
    let instance = asset.instantiate_animated_into(&mut restored, &mut restored_mixer);

    mixer.play(clip);
    mixer.update(args.at, &mut original);
    if let Some(&restored_clip) = instance.clips.first() {
        restored_mixer.play(restored_clip);
        restored_mixer.update(args.at, &mut restored);
    }

    let gpu = GpuContext::headless()?;
    let target = OffscreenTarget::new(&gpu.device, PANEL.0, PANEL.1, TargetFormats::default());
    let mut renderer = Renderer::new(&gpu.device, target.formats());
    let left = render(&gpu, &mut renderer, &target, &original)?;
    let mut renderer = Renderer::new(&gpu.device, target.formats());
    let right = render(&gpu, &mut renderer, &target, &restored)?;

    // Per-pixel worst channel difference between the two halves.
    let pixel_diffs: Vec<u8> = left
        .as_chunks::<4>()
        .0
        .iter()
        .zip(right.as_chunks::<4>().0)
        .map(|(a, b)| (0..3).map(|c| a[c].abs_diff(b[c])).max().unwrap_or(0))
        .collect();
    let mean_diff =
        pixel_diffs.iter().map(|&d| f64::from(d)).sum::<f64>() / pixel_diffs.len() as f64;
    let visible = pixel_diffs.iter().filter(|&&d| d > 8).count();

    let (w, h) = (PANEL.0 as usize, PANEL.1 as usize);
    let width = w * 2 + GAP as usize;
    let mut sheet = vec![255u8; width * h * 4];
    for y in 0..h {
        let row = &mut sheet[y * width * 4..(y + 1) * width * 4];
        row[..w * 4].copy_from_slice(&left[y * w * 4..(y + 1) * w * 4]);
        row[(w + GAP as usize) * 4..].copy_from_slice(&right[y * w * 4..(y + 1) * w * 4]);
    }
    let sheet = Texture2D::from_rgba8(width as u32, h as u32, sheet);
    write_file(&args.out, &encode_png(&sheet))?;

    println!(
        "wrote {} ({} bytes): {} nodes, {} meshes, {} materials, {} textures, {} skins, {} animations",
        args.glb.display(),
        glb.len(),
        asset.nodes.len(),
        asset.meshes.len(),
        asset.materials.len(),
        asset.textures.len(),
        asset.skins.len(),
        asset.animations.len(),
    );
    println!(
        "wrote {} at t = {:.2}s: original | round-tripped, mean channel diff {mean_diff:.3}/255, \
         {:.2}% of pixels differ by more than 8/255",
        args.out.display(),
        args.at,
        100.0 * visible as f64 / pixel_diffs.len() as f64,
    );
    Ok(())
}
