//! GPU tests for rectangular area lights and the volume absorption, anisotropy, and thin-film
//! iridescence lobes of [`StandardMaterial`].
//!
//! Skips (passes) when no GPU adapter is available, e.g. on CI runners or in sandboxes.

use std::f32::consts::FRAC_PI_2;

use relic_core::glam::{Mat4, Quat, Vec3};
use relic_core::{
    AmbientLight, BoxGeometry, Camera, DirectionalLight, Geometry, Mesh, PerspectiveCamera,
    PlaneGeometry, PointLight, RectAreaLight, Scene, Skeleton, SkinnedMesh, SphereGeometry,
    StandardMaterial, Transform,
};
use relic_render::{
    EffectComposer, GpuContext, OffscreenTarget, PostProcessConfig, Renderer, TargetFormats,
};

const W: u32 = 256;
const H: u32 = 192;

fn gpu() -> Option<GpuContext> {
    match GpuContext::headless() {
        Ok(gpu) => Some(gpu),
        Err(e) => {
            eprintln!("skipping GPU test: {e}");
            None
        }
    }
}

struct Frame {
    rgba: Vec<u8>,
}

impl Frame {
    fn px(&self, x: u32, y: u32) -> [f32; 3] {
        let i = ((y.min(H - 1) * W + x.min(W - 1)) * 4) as usize;
        [
            f32::from(self.rgba[i]),
            f32::from(self.rgba[i + 1]),
            f32::from(self.rgba[i + 2]),
        ]
    }

    /// Mean color of the `(2r + 1)²` block around the projection of `world`.
    fn at(&self, camera: &Camera, world: Vec3, r: i32) -> [f32; 3] {
        let [sx, sy] = camera
            .project_to_screen(world, W as f32, H as f32)
            .expect("point projects on screen");
        let mut sum = [0.0_f32; 3];
        let mut n = 0.0;
        for dy in -r..=r {
            for dx in -r..=r {
                let p = self.px(
                    (sx as i32 + dx).max(0) as u32,
                    (sy as i32 + dy).max(0) as u32,
                );
                for c in 0..3 {
                    sum[c] += p[c];
                }
                n += 1.0;
            }
        }
        sum.map(|s| s / n)
    }

    fn max_diff(&self, other: &Frame) -> u8 {
        self.rgba
            .iter()
            .zip(&other.rgba)
            .map(|(a, b)| a.abs_diff(*b))
            .max()
            .unwrap_or(0)
    }

    /// `(width, height)` in pixels of the bounding box of everything at least `fraction` as
    /// bright as the brightest pixel.
    fn highlight_extent(&self, fraction: f32) -> (f32, f32) {
        let mut peak = 0.0_f32;
        for y in 0..H {
            for x in 0..W {
                peak = peak.max(luma(self.px(x, y)));
            }
        }
        let (mut x0, mut x1, mut y0, mut y1) = (W, 0, H, 0);
        for y in 0..H {
            for x in 0..W {
                if luma(self.px(x, y)) >= peak * fraction {
                    x0 = x0.min(x);
                    x1 = x1.max(x);
                    y0 = y0.min(y);
                    y1 = y1.max(y);
                }
            }
        }
        assert!(peak > 8.0, "the frame has a highlight (peak {peak})");
        ((x1 - x0 + 1) as f32, (y1 - y0 + 1) as f32)
    }

    /// Mean `max - min` channel spread over the block around the projection of `world`: zero for
    /// neutral greys, large for saturated colours.
    fn chroma(&self, camera: &Camera, world: Vec3, r: i32) -> f32 {
        let [sx, sy] = camera
            .project_to_screen(world, W as f32, H as f32)
            .expect("point projects on screen");
        let mut sum = 0.0;
        let mut n = 0.0;
        for dy in -r..=r {
            for dx in -r..=r {
                let p = self.px(
                    (sx as i32 + dx).max(0) as u32,
                    (sy as i32 + dy).max(0) as u32,
                );
                sum += p[0].max(p[1]).max(p[2]) - p[0].min(p[1]).min(p[2]);
                n += 1.0;
            }
        }
        sum / n
    }
}

fn luma(p: [f32; 3]) -> f32 {
    0.299 * p[0] + 0.587 * p[1] + 0.114 * p[2]
}

struct Rig<'a> {
    gpu: &'a GpuContext,
    renderer: Renderer,
    composer: EffectComposer,
    output: OffscreenTarget,
}

impl<'a> Rig<'a> {
    fn new(gpu: &'a GpuContext) -> Self {
        let output = OffscreenTarget::new(
            &gpu.device,
            W,
            H,
            TargetFormats {
                samples: 1,
                ..TargetFormats::default()
            },
        );
        let renderer = Renderer::new(&gpu.device, TargetFormats::default());
        let config = PostProcessConfig::new()
            .without_ssao()
            .without_bloom()
            .without_fxaa();
        let composer = EffectComposer::with_config(&gpu.device, W, H, 1, config);
        Self {
            gpu,
            renderer,
            composer,
            output,
        }
    }

    fn render(&mut self, scene: &Scene, camera: &Camera) -> Frame {
        self.renderer.render_with_composer(
            &mut self.composer,
            &self.gpu.device,
            &self.gpu.queue,
            scene,
            camera,
            &self.output,
        );
        let rgba = self
            .output
            .read_rgba(&self.gpu.device, &self.gpu.queue)
            .expect("readback");
        Frame { rgba }
    }
}

fn camera() -> Camera {
    PerspectiveCamera::new(0.7, W as f32 / H as f32, 0.1, 60.0)
        .look_at(Vec3::new(0.0, 2.5, 5.0), Vec3::ZERO)
        .into_camera()
}

/// A scene with every built-in light and the analytic studio reflections switched off, so a test
/// sees only the lights it adds.
fn dark_scene() -> Scene {
    let mut scene = Scene::new()
        .with_background(0x000000)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.0))
        .with_directional_light(DirectionalLight::new(Vec3::Y, 0.0));
    scene.environment_intensity = 0.0;
    scene.studio_fill_intensity = 0.0;
    scene
}

fn with_floor(mut scene: Scene, material: StandardMaterial) -> Scene {
    scene.add_mesh(Mesh::new(PlaneGeometry::new(12.0, 12.0), material));
    scene
}

fn matte() -> StandardMaterial {
    StandardMaterial::dielectric_hex(0xffffff, 0.9).with_rim(0.0)
}

/// A panel hovering over the origin, shining straight down.
fn overhead_panel(width: f32, height: f32) -> RectAreaLight {
    RectAreaLight::look_at(Vec3::Y * 2.0, Vec3::ZERO, 0xffffff, 4.0, width, height)
}

#[test]
fn a_panel_lights_what_it_faces_and_nothing_behind_it() {
    let Some(gpu) = gpu() else { return };
    let mut rig = Rig::new(&gpu);
    let cam = camera();
    let under = Vec3::ZERO;

    let unlit = rig.render(&with_floor(dark_scene(), matte()), &cam);
    assert!(luma(unlit.at(&cam, under, 2)) < 2.0);

    let mut scene = with_floor(dark_scene(), matte());
    scene.add_rect_area_light(overhead_panel(2.0, 2.0));
    let lit = rig.render(&scene, &cam);
    let below = luma(lit.at(&cam, under, 2));
    let aside = luma(lit.at(&cam, Vec3::new(3.5, 0.0, 0.0), 2));
    assert!(below > 60.0, "floor under the panel is lit: {below}");
    assert!(
        below > aside * 2.0,
        "light falls off to the side: {below} vs {aside}"
    );

    // Flipped to face the ceiling, the same panel leaves the floor dark.
    scene.rect_area_lights_mut()[0] = overhead_panel(2.0, 2.0).aimed_at(Vec3::Y * 10.0);
    let flipped = rig.render(&scene, &cam);
    assert!(luma(flipped.at(&cam, under, 2)) < 2.0);
}

#[test]
fn a_larger_panel_is_brighter_and_a_tinted_panel_tints() {
    let Some(gpu) = gpu() else { return };
    let mut rig = Rig::new(&gpu);
    let cam = camera();
    let mut scene = with_floor(dark_scene(), matte());
    scene.add_rect_area_light(overhead_panel(0.6, 0.6).with_intensity(2.0));
    let small = luma(rig.render(&scene, &cam).at(&cam, Vec3::ZERO, 2));

    // Intensity is radiance, so the same radiance from four times the area lights far more.
    scene.rect_area_lights_mut()[0] = overhead_panel(1.2, 1.2).with_intensity(2.0);
    let large = luma(rig.render(&scene, &cam).at(&cam, Vec3::ZERO, 2));
    assert!(large > small * 2.0, "{large} vs {small}");

    scene.rect_area_lights_mut()[0] = overhead_panel(2.0, 2.0).with_color_hex(0xff2010);
    let [r, g, b] = rig.render(&scene, &cam).at(&cam, Vec3::ZERO, 2);
    assert!(r > g * 2.0 && r > b * 2.0, "red panel: {r} {g} {b}");

    scene.rect_area_lights_mut()[0] = overhead_panel(2.0, 2.0).with_intensity(0.0);
    assert!(luma(rig.render(&scene, &cam).at(&cam, Vec3::ZERO, 2)) < 2.0);
}

#[test]
fn the_specular_highlight_takes_the_shape_of_the_panel() {
    let Some(gpu) = gpu() else { return };
    let mut rig = Rig::new(&gpu);
    let cam = camera();
    // A dark glossy floor shows the panel's reflection and next to no diffuse wrap.
    let glossy = StandardMaterial::dielectric_hex(0x050505, 0.18).with_rim(0.0);
    let panel = |width: f32, height: f32| {
        RectAreaLight::look_at(
            Vec3::new(0.0, 2.0, -2.5),
            Vec3::new(0.0, 0.0, 0.5),
            0xffffff,
            6.0,
            width,
            height,
        )
    };

    let mut scene = with_floor(dark_scene(), glossy);
    scene.add_rect_area_light(panel(4.0, 0.4));
    let (wide_w, wide_h) = rig.render(&scene, &cam).highlight_extent(0.5);

    scene.rect_area_lights_mut()[0] = panel(0.4, 4.0);
    let (tall_w, tall_h) = rig.render(&scene, &cam).highlight_extent(0.5);

    assert!(
        wide_w > tall_w * 2.0,
        "a wide strip reflects wide: {wide_w} vs {tall_w}"
    );
    assert!(
        tall_h > wide_h * 1.5,
        "a tall strip reflects tall: {tall_h} vs {wide_h}"
    );
}

#[test]
fn rougher_surfaces_blur_the_panel_reflection() {
    let Some(gpu) = gpu() else { return };
    let mut rig = Rig::new(&gpu);
    let cam = camera();
    let extent = |rig: &mut Rig<'_>, roughness: f32| {
        let floor = StandardMaterial::dielectric_hex(0x050505, roughness).with_rim(0.0);
        let mut scene = with_floor(dark_scene(), floor);
        scene.add_rect_area_light(RectAreaLight::look_at(
            Vec3::new(0.0, 2.0, -2.5),
            Vec3::new(0.0, 0.0, 0.5),
            0xffffff,
            6.0,
            1.0,
            1.0,
        ));
        rig.render(&scene, &cam).highlight_extent(0.5)
    };
    let (sharp_w, sharp_h) = extent(&mut rig, 0.12);
    let (soft_w, soft_h) = extent(&mut rig, 0.6);
    assert!(
        soft_w * soft_h > sharp_w * sharp_h * 2.0,
        "{soft_w}x{soft_h} vs {sharp_w}x{sharp_h}"
    );
}

#[test]
fn anisotropy_stretches_the_highlight_along_its_rotated_tangent() {
    let Some(gpu) = gpu() else { return };
    let mut rig = Rig::new(&gpu);
    let cam = camera();
    let extent = |rig: &mut Rig<'_>, anisotropy: f32, rotation: f32| {
        let floor = StandardMaterial::metal_hex(0xffffff, 0.3)
            .with_rim(0.0)
            .with_anisotropy(anisotropy, rotation);
        let mut scene = with_floor(dark_scene(), floor);
        scene.add_point_light(PointLight::new(
            Vec3::new(0.0, 2.0, -2.0),
            0xffffff,
            6.0,
            30.0,
        ));
        rig.render(&scene, &cam).highlight_extent(0.5)
    };
    let (round_w, round_h) = extent(&mut rig, 0.0, 0.0);
    // The floor's UV tangent runs along world +X, which is horizontal on screen.
    let (along_w, along_h) = extent(&mut rig, 0.9, 0.0);
    let (across_w, across_h) = extent(&mut rig, 0.9, FRAC_PI_2);

    assert!(
        along_w > round_w * 1.5,
        "stretched along the tangent: {along_w} vs {round_w}"
    );
    assert!(
        across_h > round_h * 1.3,
        "stretched along the bitangent: {across_h} vs {round_h}"
    );
    assert!(along_w / along_h > (across_w / across_h) * 2.0);
}

/// The isotropic lobe is the zero-strength limit of the anisotropic one: a trace of anisotropy
/// must not change how bright the highlight is.
#[test]
fn a_trace_of_anisotropy_leaves_the_highlight_as_bright_as_none() {
    let Some(gpu) = gpu() else { return };
    let mut rig = Rig::new(&gpu);
    let cam = camera();
    for roughness in [0.3, 0.6] {
        let mut render = |anisotropy: f32| {
            let floor = StandardMaterial::metal_hex(0xffffff, roughness)
                .with_rim(0.0)
                .with_anisotropy(anisotropy, 0.0);
            let mut scene = with_floor(dark_scene(), floor);
            scene.add_point_light(PointLight::new(
                Vec3::new(0.0, 2.0, -2.0),
                0xffffff,
                6.0,
                30.0,
            ));
            rig.render(&scene, &cam)
        };
        let none = render(0.0);
        let trace = render(1e-3);
        assert!(
            trace.max_diff(&none) <= 2,
            "roughness {roughness}: differs by {}",
            trace.max_diff(&none)
        );
    }
}

/// A sphere in front of the camera under one white point light.
fn lit_sphere(material: StandardMaterial) -> Scene {
    let mut scene = sphere_lights();
    scene.add_mesh(Mesh::new(SphereGeometry::new(1.0, 48), material));
    scene
}

/// The lights of [`lit_sphere`] without the sphere.
fn sphere_lights() -> Scene {
    let mut scene = dark_scene();
    scene.add_point_light(PointLight::new(
        Vec3::new(1.0, 3.0, 4.0),
        0xffffff,
        6.0,
        30.0,
    ));
    scene.add_rect_area_light(RectAreaLight::look_at(
        Vec3::new(-2.0, 2.0, 3.0),
        Vec3::ZERO,
        0xffffff,
        3.0,
        2.0,
        2.0,
    ));
    scene
}

#[test]
fn iridescence_colours_a_neutral_metal_and_shifts_with_film_thickness() {
    let Some(gpu) = gpu() else { return };
    let mut rig = Rig::new(&gpu);
    let cam = camera();
    let facing = Vec3::new(0.0, 0.45, 0.89);
    let steel = StandardMaterial::metal_hex(0x9a9a9a, 0.35).with_rim(0.0);

    let plain = rig.render(&lit_sphere(steel), &cam);
    assert!(
        plain.chroma(&cam, facing, 6) < 6.0,
        "grey steel under white light is neutral"
    );

    let thin = rig.render(
        &lit_sphere(
            steel
                .with_iridescence(1.0, 1.8)
                .with_iridescence_thickness(100.0, 300.0),
        ),
        &cam,
    );
    assert!(
        thin.chroma(&cam, facing, 6) > 20.0,
        "the film tints the reflection: {}",
        thin.chroma(&cam, facing, 6)
    );

    let thick = rig.render(
        &lit_sphere(
            steel
                .with_iridescence(1.0, 1.8)
                .with_iridescence_thickness(100.0, 520.0),
        ),
        &cam,
    );
    let hue = |frame: &Frame| {
        let [r, g, b] = frame.at(&cam, facing, 6);
        let sum = (r + g + b).max(1.0);
        [r / sum, g / sum, b / sum]
    };
    let (thin_hue, thick_hue) = (hue(&thin), hue(&thick));
    let shift: f32 = (0..3).map(|c| (thin_hue[c] - thick_hue[c]).abs()).sum();
    assert!(shift > 0.1, "{thin_hue:?} vs {thick_hue:?}");
}

/// A glass slab between the camera and a bright white wall.
fn slab_before_wall(glass: StandardMaterial) -> Scene {
    let mut scene = dark_scene();
    scene.add_mesh(
        Mesh::new(
            BoxGeometry::new(8.0, 8.0, 0.2),
            StandardMaterial::emissive_hex(0xffffff, 1.0),
        )
        .with_xyz(0.0, 0.0, -3.0),
    );
    scene.add_mesh(
        Mesh::new(BoxGeometry::new(2.0, 2.0, 0.4), glass)
            .with_rotation(Quat::from_rotation_x(-0.45)),
    );
    scene
}

#[test]
fn volume_attenuation_tints_transmitted_light_and_deepens_with_thickness() {
    let Some(gpu) = gpu() else { return };
    let mut rig = Rig::new(&gpu);
    let cam = camera();
    let clear = StandardMaterial::refractive_glass(0xffffff, 1.1, 0.04)
        .with_clearcoat(0.0, 0.1)
        .with_rim(0.0)
        .with_thickness(0.5);

    let [r0, g0, b0] = rig
        .render(&slab_before_wall(clear), &cam)
        .at(&cam, Vec3::ZERO, 3);
    assert!(g0 > 60.0, "the wall shows through clear glass: {g0}");
    assert!((r0 - g0).abs() < 6.0 && (b0 - g0).abs() < 6.0);

    // After 0.5 units the body has absorbed three quarters of the red and blue.
    let green = clear.with_attenuation_linear([0.25, 1.0, 0.25], 0.5);
    let [r1, g1, b1] = rig
        .render(&slab_before_wall(green), &cam)
        .at(&cam, Vec3::ZERO, 3);
    assert!(
        (g1 - g0).abs() < 6.0,
        "green passes untouched: {g1} vs {g0}"
    );
    assert!(r1 < r0 * 0.75 && b1 < b0 * 0.75, "{r1} {b1} vs {r0} {b0}");

    // Twice the path through the same glass absorbs more.
    let thicker = green.with_thickness(1.0);
    let [r2, _, b2] =
        rig.render(&slab_before_wall(thicker), &cam)
            .at(&cam, Vec3::new(0.0, 0.0, 0.2), 1);
    let [r1c, _, b1c] =
        rig.render(&slab_before_wall(green), &cam)
            .at(&cam, Vec3::new(0.0, 0.0, 0.2), 1);
    assert!(r2 < r1c * 0.8 && b2 < b1c * 0.8, "{r2} {b2} vs {r1c} {b1c}");
}

#[test]
fn parameters_of_inactive_lobes_do_not_change_a_single_pixel() {
    let Some(gpu) = gpu() else { return };
    let mut rig = Rig::new(&gpu);
    let cam = camera();
    let base = StandardMaterial::refractive_glass(0xd8f3ff, 1.5, 0.2);
    let reference = rig.render(&lit_sphere(base), &cam);

    // Zero strength, unbounded distance: every lobe is configured but switched off.
    let dormant = base
        .with_anisotropy(0.0, 1.2)
        .with_iridescence(0.0, 2.1)
        .with_iridescence_thickness(250.0, 900.0)
        .with_attenuation_linear([0.1, 0.2, 0.3], f32::INFINITY);
    assert_eq!(
        rig.render(&lit_sphere(dormant), &cam).max_diff(&reference),
        0
    );
}

/// Skinned meshes are shaded by their own copy of the fragment shader. In its bind pose a
/// skinned sphere must look like the same sphere drawn as a plain mesh, lobes and area light
/// included.
#[test]
fn a_skinned_mesh_in_bind_pose_is_shaded_like_the_same_plain_mesh() {
    let Some(gpu) = gpu() else { return };
    let mut rig = Rig::new(&gpu);
    let cam = camera();
    let metal = StandardMaterial::metal_hex(0xd0d4dc, 0.3).with_rim(0.0);
    let materials = [
        metal.with_anisotropy(0.7, 0.4),
        metal
            .with_iridescence(1.0, 1.6)
            .with_iridescence_thickness(200.0, 480.0),
        matte(),
        StandardMaterial::tinted_glass(0x2fd0a0, 0.6),
    ];
    for material in materials {
        // Both draws use the same triangles, so only the shader copy can tell them apart.
        let sphere = SphereGeometry::new(1.0, 48).to_mesh_data();
        let mut plain_scene = sphere_lights();
        plain_scene.add_mesh(Mesh::new(Geometry::custom(sphere.clone()), material));
        let plain = rig.render(&plain_scene, &cam);

        let mut scene = sphere_lights();
        let joint = scene.add_group("joint", Transform::IDENTITY);
        let count = sphere.vertices.len();
        scene.add_skinned_mesh(SkinnedMesh::new(
            sphere,
            vec![[0, 0, 0, 0]; count],
            vec![[1.0, 0.0, 0.0, 0.0]; count],
            Skeleton::new(vec![joint], vec![Mat4::IDENTITY]),
            material,
        ));
        let skinned = rig.render(&scene, &cam);

        assert!(luma(skinned.at(&cam, Vec3::new(0.0, 0.0, 1.0), 6)) > 0.02);
        assert!(
            skinned.max_diff(&plain) <= 1,
            "skinned differs from plain by {}",
            skinned.max_diff(&plain)
        );
    }
}
