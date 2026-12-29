//! White-furnace test of image-based lighting: under a uniform white environment a white,
//! lossless surface returns exactly the light it receives, so it must vanish into the backdrop.
//!
//! Skips (passes) when no GPU adapter is available, e.g. on CI runners or in sandboxes.

use std::f32::consts::TAU;

use relic_core::glam::{Mat4, Vec3};
use relic_core::{
    AmbientLight, DirectionalLight, EnvironmentConfig, EnvironmentMap, Mesh, PerspectiveCamera,
    Scene, Skeleton, SkinnedMesh, SphereGeometry, StandardMaterial, Texture2D, Transform,
};
use relic_render::{
    GpuContext, GpuContextOptions, OffscreenTarget, Renderer, TargetFormats, supports_shader_f16,
};

mod ibl_support;
use ibl_support::{hdr_formats, hdr_target, read_hdr};

const SIZE: u32 = 128;
const ROUGHNESS: [f32; 4] = [0.1, 0.3, 0.5, 0.8];

/// The shading path a furnace sphere is drawn with.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Path {
    Lean,
    LeanTextured,
    Physical,
    Translucent,
    SkinnedLean,
    SkinnedPhysical,
}

const PATHS: [Path; 6] = [
    Path::Lean,
    Path::LeanTextured,
    Path::Physical,
    Path::Translucent,
    Path::SkinnedLean,
    Path::SkinnedPhysical,
];

fn furnace_scene(path: Path, roughness: f32, metallic: f32, multi_scatter: bool) -> Scene {
    colored_furnace_scene(path, [1.0; 3], roughness, metallic, multi_scatter)
}

fn colored_furnace_scene(
    path: Path,
    albedo: [f32; 3],
    roughness: f32,
    metallic: f32,
    multi_scatter: bool,
) -> Scene {
    let material = StandardMaterial::new(albedo, metallic, roughness);
    material_scene(path, material, multi_scatter)
}

fn material_scene(path: Path, mut material: StandardMaterial, multi_scatter: bool) -> Scene {
    let mut scene = Scene::new()
        .with_ambient_light(AmbientLight::new(0xffffff, 0.0))
        .with_directional_light(DirectionalLight::new(Vec3::NEG_Y, 0.0))
        .with_studio_fill_intensity(0.0)
        .with_box_bevel(0.0)
        .with_multi_scattering_ggx(multi_scatter)
        .with_environment(EnvironmentConfig::new(EnvironmentMap::solid([1.0; 3])));
    match path {
        // One step past the default index of refraction leaves the lean shader.
        Path::Physical => {
            material = material.with_ior(f32::from_bits(1.5_f32.to_bits() + 1));
        }
        // Skinned meshes leave it for a cutout, here one that cuts nothing.
        Path::SkinnedPhysical => material = material.with_alpha_cutoff(1.0e-4),
        Path::LeanTextured => {
            let white = scene.add_texture(Texture2D::solid_rgba8([255; 4], true));
            material = material.with_albedo_map(white);
        }
        Path::Translucent => material = material.with_translucency(0.5, 0xffffff),
        Path::Lean | Path::SkinnedLean => {}
    }
    let sphere = SphereGeometry::new(1.0, 64);
    if matches!(path, Path::SkinnedLean | Path::SkinnedPhysical) {
        let mesh = sphere.to_mesh_data();
        let count = mesh.vertices.len();
        let joint = scene.add_group("joint", Transform::IDENTITY);
        scene.add_skinned_mesh(SkinnedMesh::new(
            mesh,
            vec![[0; 4]; count],
            vec![[1.0, 0.0, 0.0, 0.0]; count],
            Skeleton::new(vec![joint], vec![Mat4::IDENTITY]),
            material,
        ));
    } else {
        scene.add_mesh(Mesh::new(sphere, material));
    }
    scene
}

/// The radius of the sphere in pixels.
fn sphere_radius() -> f32 {
    SIZE as f32 * 0.5 / (20.0 * (0.055_f32).tan())
}

/// The cosine between the normal and the view, and the radiance, of every pixel of the sphere.
fn furnace_pixels(gpu: &GpuContext, scene: &Scene) -> Vec<(f32, [f32; 3])> {
    // A distant camera sees the sphere almost to its true rim.
    let camera = PerspectiveCamera::new(0.11, 1.0, 1.0, 80.0)
        .look_at(Vec3::new(0.0, 0.0, 20.0), Vec3::ZERO)
        .into_camera();
    let target = hdr_target(gpu, SIZE, SIZE);
    let mut renderer = Renderer::new(&gpu.device, hdr_formats());
    renderer.set_hdr_output(true);
    renderer.render(&gpu.device, &gpu.queue, scene, &camera, &target);
    let radius = sphere_radius();
    let mut pixels = Vec::new();
    for (i, px) in read_hdr(gpu, &target).iter().enumerate() {
        let x = (i as u32 % SIZE) as f32 + 0.5 - SIZE as f32 * 0.5;
        let y = (i as u32 / SIZE) as f32 + 0.5 - SIZE as f32 * 0.5;
        let r = x.hypot(y);
        if r < radius - 1.0 {
            let cos = (1.0 - (r / radius).powi(2)).sqrt();
            pixels.push((cos, [px[0], px[1], px[2]]));
        }
    }
    pixels
}

/// The radiance of the darkest and brightest channel over the sphere's disc.
fn furnace_range(gpu: &GpuContext, scene: &Scene) -> (f32, f32) {
    furnace_pixels(gpu, scene)
        .iter()
        .flat_map(|(_, rgb)| rgb)
        .fold((f32::INFINITY, f32::NEG_INFINITY), |range, &c| {
            (range.0.min(c), range.1.max(c))
        })
}

/// The part of a white environment a GGX surface with normal reflectance 0.04 reflects toward a
/// view at `ndotv`, summed over directions of the half vector.
fn dielectric_reflectance(ndotv: f32, roughness: f32) -> f32 {
    const STEPS: u32 = 128;
    let a2 = roughness.powi(4);
    let k = roughness * roughness * 0.5;
    let shadowing = |cos: f32| cos / (cos * (1.0 - k) + k);
    let view = Vec3::new((1.0 - ndotv * ndotv).sqrt(), 0.0, ndotv);
    let mut sum = 0.0;
    for i in 0..STEPS * STEPS {
        let u = ((i / STEPS) as f32 + 0.5) / STEPS as f32;
        let (sin_phi, cos_phi) = (((i % STEPS) as f32 + 0.5) / STEPS as f32 * TAU).sin_cos();
        let cos = ((1.0 - u) / (1.0 + (a2 - 1.0) * u)).sqrt();
        let sin = (1.0 - cos * cos).sqrt();
        let half = Vec3::new(sin * cos_phi, sin * sin_phi, cos);
        let vdoth = view.dot(half);
        let ndotl = (2.0 * vdoth * half - view).z;
        if ndotl > 0.0 && vdoth > 0.0 {
            let fresnel = 0.04 + 0.96 * (1.0 - vdoth).powi(5);
            sum += fresnel * shadowing(ndotv) * shadowing(ndotl) * vdoth / (cos * ndotv);
        }
    }
    sum / (STEPS * STEPS) as f32
}

fn contexts() -> Vec<(&'static str, GpuContext)> {
    let mut contexts = Vec::new();
    match GpuContext::headless() {
        Ok(gpu) => contexts.push(("f32", gpu)),
        Err(e) => eprintln!("skipping GPU test: {e}"),
    }
    if let Ok(gpu) = GpuContext::headless_with(GpuContextOptions::new().with_shader_f16(true))
        && supports_shader_f16(&gpu.device)
    {
        contexts.push(("f16", gpu));
    }
    contexts
}

#[test]
fn white_dielectrics_vanish_in_a_white_furnace_on_every_shading_path() {
    let mut failures = Vec::new();
    for (precision, gpu) in contexts() {
        for path in PATHS {
            for roughness in ROUGHNESS {
                for multi_scatter in [true, false] {
                    let scene = furnace_scene(path, roughness, 0.0, multi_scatter);
                    let (min, max) = furnace_range(&gpu, &scene);
                    let line = format!(
                        "{precision} {path:?} roughness={roughness} multi_scatter={multi_scatter}: \
                         {min:.4}..{max:.4}"
                    );
                    eprintln!("{line}");
                    if min < 0.97 || max > 1.03 {
                        failures.push(line);
                    }
                }
            }
        }
    }
    assert!(
        failures.is_empty(),
        "radiance must stay within 3% of the furnace:\n{}",
        failures.join("\n")
    );
}

/// The coat takes from the layer below what it reflects itself. Without other features a coated
/// mesh leaves the lean shaders for the coated one, and with translucency for the full one.
#[test]
fn a_clearcoat_adds_and_loses_no_light_on_every_shading_path() {
    let mut failures = Vec::new();
    for (precision, gpu) in contexts() {
        for path in PATHS {
            for coat_roughness in [0.1, 0.3, 0.6, 1.0] {
                for (coat, roughness) in [(1.0, 0.1), (1.0, 0.8), (0.5, 0.5)] {
                    let material = StandardMaterial::new([1.0; 3], 0.0, roughness)
                        .with_clearcoat(coat, coat_roughness);
                    let (min, max) = furnace_range(&gpu, &material_scene(path, material, true));
                    let line = format!(
                        "{precision} {path:?} coat={coat} coat_roughness={coat_roughness} \
                         roughness={roughness}: {min:.4}..{max:.4}"
                    );
                    eprintln!("{line}");
                    if min < 0.995 || max > 1.005 {
                        failures.push(line);
                    }
                }
            }
        }
    }
    assert!(
        failures.is_empty(),
        "radiance must stay within 0.5% of the furnace:\n{}",
        failures.join("\n")
    );
}

#[test]
fn a_white_metal_keeps_its_energy_and_a_mixed_surface_gains_none() {
    const METAL_ROUGHNESS: [f32; 5] = [0.0, 0.3, 0.6, 0.9, 1.0];
    let mut failures = Vec::new();
    for (precision, gpu) in contexts() {
        for path in [
            Path::Lean,
            Path::LeanTextured,
            Path::Physical,
            Path::SkinnedLean,
            Path::SkinnedPhysical,
        ] {
            for roughness in METAL_ROUGHNESS {
                let pixels = furnace_pixels(&gpu, &furnace_scene(path, roughness, 1.0, true));
                assert!(!pixels.is_empty());
                let (mut min_all, mut max_all) = (f32::INFINITY, f32::NEG_INFINITY);
                let (mut rim_sum, mut rim_n) = (0.0_f32, 0_u32);
                let (mut center_sum, mut center_n) = (0.0_f32, 0_u32);
                for &(cos, rgb) in &pixels {
                    for c in rgb {
                        min_all = min_all.min(c);
                        max_all = max_all.max(c);
                    }
                    let luma = (rgb[0] + rgb[1] + rgb[2]) / 3.0;
                    if cos > 0.75 {
                        center_sum += luma;
                        center_n += 1;
                    } else if (0.15..0.38).contains(&cos) {
                        rim_sum += luma;
                        rim_n += 1;
                    }
                }
                let center_mean = center_sum / center_n.max(1) as f32;
                let rim_mean = rim_sum / rim_n.max(1) as f32;
                if min_all < 0.985 || max_all > 1.015 || (center_mean - rim_mean).abs() > 0.008 {
                    failures.push(format!(
                        "{precision} {path:?} metal roughness={roughness}: \
                         {min_all:.4}..{max_all:.4} (center={center_mean:.4}, rim={rim_mean:.4})"
                    ));
                }

                let (_, max) = furnace_range(&gpu, &furnace_scene(path, roughness, 0.5, true));
                assert!(
                    max < 1.02,
                    "{precision} {path:?} half metal roughness={roughness}: {max:.4}"
                );
            }
        }
        // Without Turquin multi-scattering compensation, rough white metal loses ~55% energy.
        let (min_off, _) = furnace_range(&gpu, &furnace_scene(Path::Lean, 1.0, 1.0, false));
        assert!(
            min_off < 0.60,
            "{precision} single-scatter rough white metal should exhibit expected energy loss ({min_off:.4})"
        );
    }
    assert!(
        failures.is_empty(),
        "Turquin multi-scattering white-metal furnace failed tight tolerance (no dark rim/halo):\n{}",
        failures.join("\n")
    );
}

/// White surfaces add up whatever share the reflection takes, so its size needs a black one.
#[test]
fn black_dielectrics_reflect_their_directional_albedo_on_every_shading_path() {
    let mut failures = Vec::new();
    for (precision, gpu) in contexts() {
        for path in PATHS {
            for roughness in ROUGHNESS {
                let scene = colored_furnace_scene(path, [0.0; 3], roughness, 0.0, false);
                let mut worst = (0.0_f32, 0.0, 0.0, 0.0);
                for (i, (cos, rgb)) in furnace_pixels(&gpu, &scene).into_iter().enumerate() {
                    if i % 97 != 0 || cos < 0.25 {
                        continue;
                    }
                    // Curvature within a pixel widens the lobe (specular antialiasing).
                    let spread = (0.5 + 0.5 / (cos * cos)) / sphere_radius().powi(2);
                    let widened = (roughness.powi(4) + spread).powf(0.25);
                    let expected = dielectric_reflectance(cos, widened);
                    let error = (rgb[0] - expected).abs();
                    if error > worst.0 {
                        worst = (error, cos, rgb[0], expected);
                    }
                }
                let (error, cos, got, expected) = worst;
                let line = format!(
                    "{precision} {path:?} roughness={roughness}: {got:.4} for {expected:.4} at \
                     cosine {cos:.2}"
                );
                eprintln!("{line}");
                if error > 0.006 {
                    failures.push(line);
                }
            }
        }
    }
    assert!(
        failures.is_empty(),
        "the reflection must match the integral:\n{}",
        failures.join("\n")
    );
}
