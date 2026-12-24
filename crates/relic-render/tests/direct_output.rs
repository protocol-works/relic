//! The direct output path (no `EffectComposer`): radiance is exposed and tone mapped with AgX
//! exactly once, also where a transmissive surface shows the scene behind it.
//!
//! Skips (passes) when no GPU adapter is available.

use relic_core::glam::Vec3;
use relic_core::{
    AmbientLight, Camera, DirectionalLight, Mesh, OrthographicCamera, PlaneGeometry, Scene,
    Skeleton, SkinnedMesh, StandardMaterial,
};
use relic_render::{GpuContext, OffscreenTarget, Renderer, TargetFormats};

const SIZE: u32 = 32;

/// Backdrops below 1.0 in every channel, so their radiance can be read back unclipped.
const BACKDROPS: [[f32; 3]; 4] = [
    [0.7, 0.02, 0.05],
    [0.02, 0.6, 0.75],
    [0.18, 0.18, 0.18],
    [0.8, 0.5, 0.1],
];

fn gpu() -> Option<GpuContext> {
    GpuContext::headless()
        .inspect_err(|e| eprintln!("skipping GPU test: {e}"))
        .ok()
}

/// How a frame leaves the renderer.
#[derive(Clone, Copy)]
enum Output {
    /// Radiance, as a composer would get it.
    Linear,
    /// Tone mapped for display after this exposure.
    Direct(f32),
}

/// An unlit scene that shows nothing but a glowing backdrop, seen from straight above.
fn backdrop(color: [f32; 3]) -> Scene {
    let mut scene = Scene::new()
        .with_background(0x000000)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.0))
        .with_directional_light(DirectionalLight::new(Vec3::Y, 0.0))
        .with_environment_intensity(0.0)
        .with_studio_fill_intensity(0.0);
    scene.add_mesh(
        Mesh::new(
            PlaneGeometry::new(4.0, 4.0),
            StandardMaterial::emissive(color, 1.0).with_rim(0.0),
        )
        .with_xyz(0.0, -1.0, 0.0),
    );
    scene
}

/// The linear value of an 8-bit sRGB one.
fn decode(c: u8) -> f32 {
    let c = f32::from(c) / 255.0;
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// The 8-bit sRGB value of a linear one, unrounded.
fn encode(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    255.0
        * if c <= 0.003_130_8 {
            c * 12.92
        } else {
            1.055 * c.powf(1.0 / 2.4) - 0.055
        }
}

/// The colour in the middle of the frame, in linear light.
fn center(gpu: &GpuContext, scene: &Scene, output: Output) -> [f32; 3] {
    let formats = TargetFormats::default();
    let camera: Camera = OrthographicCamera::new(1.0, 1.0, 0.1, 25.0).look_at_with_up(
        Vec3::new(0.0, 10.0, 0.0),
        Vec3::ZERO,
        Vec3::NEG_Z,
    );
    let target = OffscreenTarget::new(&gpu.device, SIZE, SIZE, formats);
    let mut renderer = Renderer::new(&gpu.device, formats);
    match output {
        Output::Linear => renderer.set_hdr_output(true),
        Output::Direct(exposure) => renderer.set_direct_exposure(exposure),
    }
    renderer.render(&gpu.device, &gpu.queue, scene, &camera, &target);
    let rgba = target.read_rgba(&gpu.device, &gpu.queue).expect("readback");
    let i = ((SIZE / 2 * SIZE + SIZE / 2) * 4) as usize;
    [0, 1, 2].map(|c| decode(rgba[i + c]))
}

/// The AgX display transform (Benjamin Wrensch's fit), from linear light to linear light.
fn agx(rgb: [f32; 3]) -> [f32; 3] {
    let mix = |m: [[f32; 3]; 3], v: [f32; 3]| m.map(|r| r[0] * v[0] + r[1] * v[1] + r[2] * v[2]);
    let inset = mix(
        [
            [0.842_479, 0.078_434, 0.079_224],
            [0.042_328, 0.878_469, 0.079_166],
            [0.042_376, 0.078_434, 0.879_143],
        ],
        rgb,
    );
    let curved = inset.map(|c| {
        let x = ((c.max(1e-10).log2() + 12.473_93) / 16.5).clamp(0.0, 1.0);
        let coefficients = [15.5, -40.14, 31.96, -6.868, 0.4298, 0.1191, -0.002_32];
        coefficients.into_iter().fold(0.0, |sum, k| sum * x + k)
    });
    mix(
        [
            [1.196_879, -0.098_021, -0.099_030],
            [-0.052_897, 1.151_903, -0.098_961],
            [-0.052_972, -0.098_043, 1.151_074],
        ],
        curved,
    )
    .map(|c| c.clamp(0.0, 1.0).powf(2.2))
}

#[test]
fn direct_output_is_the_exposed_radiance_tone_mapped_once_with_agx() {
    let Some(gpu) = gpu() else { return };
    for color in BACKDROPS {
        let scene = backdrop(color);
        let radiance = center(&gpu, &scene, Output::Linear);
        for exposure in [1.0, 0.4] {
            let shown = center(&gpu, &scene, Output::Direct(exposure));
            let expected = agx(radiance.map(|c| c * exposure));
            for c in 0..3 {
                assert!(
                    (encode(shown[c]) - encode(expected[c])).abs() < 3.0,
                    "{color:?} at exposure {exposure}: shows {shown:?}, expected {expected:?}"
                );
            }
        }
    }
}

/// Adds a pane of some mesh kind in front of the backdrop.
type AddPane = fn(&mut Scene);

/// A clear pane that neither bends nor blurs what is behind it.
fn clear() -> StandardMaterial {
    StandardMaterial::new([1.0, 1.0, 1.0], 0.0, 0.04)
        .with_rim(0.0)
        .with_transmission(1.0, 1.0)
}

#[test]
fn glass_shows_the_scene_behind_it_without_mapping_it_again() {
    let Some(gpu) = gpu() else { return };
    let panes: [(&str, AddPane); 3] = [
        ("lean", |scene| {
            scene.add_mesh(Mesh::new(PlaneGeometry::new(4.0, 4.0), clear()));
        }),
        ("full", |scene| {
            // An iridescence too faint to see takes the pane to the full shader.
            let glass = clear().with_iridescence(0.002, 1.3);
            scene.add_mesh(Mesh::new(PlaneGeometry::new(4.0, 4.0), glass));
        }),
        ("skinned", |scene| {
            let data = PlaneGeometry::new(4.0, 4.0).to_mesh_data();
            let count = data.vertices.len();
            scene.add_skinned_mesh(SkinnedMesh::new(
                data,
                vec![[0; 4]; count],
                vec![[1.0, 0.0, 0.0, 0.0]; count],
                Skeleton::new(Vec::new(), Vec::new()),
                clear(),
            ));
        }),
    ];
    for color in BACKDROPS {
        let open = backdrop(color);
        let bare = center(&gpu, &open, Output::Linear);
        for (what, add) in panes {
            let mut glazed = backdrop(color);
            add(&mut glazed);
            // What the pane lets through, measured in radiance.
            let behind = center(&gpu, &glazed, Output::Linear);
            let through = [0, 1, 2].map(|c| behind[c] / bare[c]);
            assert!(
                through.iter().all(|t| *t > 0.7),
                "{what}: the pane is clear, lets {through:?} of {color:?} through"
            );
            for exposure in [1.0, 0.4] {
                let scene_shown = center(&gpu, &open, Output::Direct(exposure));
                let pane_shown = center(&gpu, &glazed, Output::Direct(exposure));
                for c in 0..3 {
                    let expected = encode(scene_shown[c] * through[c]);
                    assert!(
                        (encode(pane_shown[c]) - expected).abs() < 4.0,
                        "{what} in front of {color:?} at exposure {exposure}: shows \
                         {pane_shown:?} of {scene_shown:?}"
                    );
                }
            }
        }
    }
}
