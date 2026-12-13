//! Thin-surface translucency (`StandardMaterial::with_translucency`): a card lit from behind
//! shows the light that crosses it, tinted, for directional and point lights and on instanced
//! meshes; what stands between the light and the card still shadows it; and a card lit from
//! the front reflects that much less.
//!
//! Skips (passes) when no GPU adapter is available.

use relic_core::glam::{Mat4, Vec3};
use relic_core::{
    AmbientLight, BoxGeometry, Camera, DirectionalLight, InstancedMesh, Mesh, OrthographicCamera,
    PlaneGeometry, PointLight, Scene, StandardMaterial,
};
use relic_render::{GpuContext, OffscreenTarget, Renderer, TargetFormats};

const SIZE: u32 = 64;

fn gpu() -> Option<GpuContext> {
    match GpuContext::headless() {
        Ok(gpu) => Some(gpu),
        Err(e) => {
            eprintln!("skipping GPU test: {e}");
            None
        }
    }
}

/// Looks straight down at the card, which fills the view.
fn top_down() -> Camera {
    OrthographicCamera::new(1.0, 1.0, 0.1, 25.0).look_at_with_up(
        Vec3::new(0.0, 10.0, 0.0),
        Vec3::ZERO,
        Vec3::NEG_Z,
    )
}

/// A scene with no ambient light and no studio reflections, so the card shows direct light only.
fn dark_scene() -> Scene {
    let mut scene = Scene::new()
        .with_background(0x000000)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.0));
    scene.environment_intensity = 0.0;
    scene
}

/// A sun shining straight up at the underside of the card.
fn sun_below() -> DirectionalLight {
    DirectionalLight::new(Vec3::NEG_Y, 1.0).with_cast_shadow(true)
}

fn white() -> StandardMaterial {
    StandardMaterial::new([1.0, 1.0, 1.0], 0.0, 1.0)
        .with_rim(0.0)
        .with_double_sided(true)
}

/// A `2 × 2` card on the ground plane, facing the camera.
fn card(material: StandardMaterial) -> Mesh {
    Mesh::new(PlaneGeometry::new(2.0, 2.0), material)
}

struct Frame(Vec<u8>);

impl Frame {
    fn render(gpu: &GpuContext, scene: &Scene) -> Self {
        let formats = TargetFormats::default();
        let target = OffscreenTarget::new(&gpu.device, SIZE, SIZE, formats);
        let mut renderer = Renderer::new(&gpu.device, formats);
        renderer.render(&gpu.device, &gpu.queue, scene, &top_down(), &target);
        Self(
            target
                .read_rgba(&gpu.device, &gpu.queue)
                .expect("read back the frame"),
        )
    }

    /// Color at the projection of the card point `(x, 0, z)`.
    fn at(&self, x: f32, z: f32) -> [f32; 3] {
        let px = ((x * 0.5 + 0.5) * SIZE as f32) as u32;
        let py = ((z * 0.5 + 0.5) * SIZE as f32) as u32;
        let i = ((py.min(SIZE - 1) * SIZE + px.min(SIZE - 1)) * 4) as usize;
        [0, 1, 2].map(|c| f32::from(self.0[i + c]))
    }
}

#[test]
fn a_card_lit_from_behind_shows_the_tinted_light_that_crosses_it() {
    let Some(gpu) = gpu() else { return };
    let backlit = |material: StandardMaterial| {
        let mut scene = dark_scene().with_directional_light(sun_below());
        scene.add(card(material));
        Frame::render(&gpu, &scene).at(0.0, 0.0)
    };

    let opaque = backlit(white());
    assert!(
        opaque.iter().all(|c| *c < 8.0),
        "an opaque card lit from behind stays dark, got {opaque:?}"
    );
    let leaf = backlit(white().with_translucency_linear(0.6, [1.0, 0.5, 0.0]));
    assert!(
        leaf[0] > 60.0,
        "light crosses the translucent card and does not shadow itself, got {leaf:?}"
    );
    // The tint filters what crosses: half the green of the red, and no blue.
    assert!(
        leaf[1] > 0.3 * leaf[0] && leaf[1] < 0.85 * leaf[0],
        "got {leaf:?}"
    );
    assert!(leaf[2] < 8.0, "got {leaf:?}");
    // More translucency lets more light through.
    let thin = backlit(white().with_translucency_linear(1.0, [1.0, 0.5, 0.0]));
    assert!(thin[0] > leaf[0] + 10.0, "{thin:?} vs {leaf:?}");
}

#[test]
fn what_stands_between_the_light_and_a_translucent_card_shadows_it() {
    let Some(gpu) = gpu() else { return };
    let mut scene = dark_scene().with_directional_light(sun_below());
    scene.add(card(white().with_translucency(0.6, 0xffffff)));
    // A slab under the left half of the card, between it and the sun.
    scene.add(Mesh::new(BoxGeometry::new(1.0, 0.1, 2.0), white()).with_xyz(-0.5, -1.0, 0.0));
    let frame = Frame::render(&gpu, &scene);

    let shadowed = frame.at(-0.5, 0.0);
    let lit = frame.at(0.5, 0.0);
    assert!(lit[0] > 60.0, "the open half is lit through, got {lit:?}");
    assert!(
        shadowed[0] < 0.15 * lit[0],
        "the slab's shadow shows through the card: {shadowed:?} vs {lit:?}"
    );
}

#[test]
fn instanced_and_scaled_cards_are_translucent_too() {
    let Some(gpu) = gpu() else { return };
    let leaf = white().with_translucency(0.6, 0xffffff);
    let mut single = dark_scene().with_directional_light(sun_below());
    single.add(card(leaf));
    let expected = Frame::render(&gpu, &single).at(0.0, 0.0);

    // The same card as one instance of a unit plane, scaled up to fill the view.
    let mut instanced = dark_scene().with_directional_light(sun_below());
    instanced.add_instanced_mesh(InstancedMesh::from_matrices(
        PlaneGeometry::new(1.0, 1.0),
        leaf,
        [Mat4::from_scale(Vec3::splat(2.0))],
    ));
    let got = Frame::render(&gpu, &instanced).at(0.0, 0.0);
    assert!(expected[0] > 60.0, "got {expected:?}");
    assert!(
        (got[0] - expected[0]).abs() < 4.0,
        "an instance transmits like a mesh: {got:?} vs {expected:?}"
    );
}

#[test]
fn a_point_light_behind_a_translucent_card_lights_it_through() {
    let Some(gpu) = gpu() else { return };
    let behind = |material: StandardMaterial| {
        // A zero sun stands in for the scene's default one.
        let mut scene = dark_scene().with_directional_light(DirectionalLight::new(Vec3::Y, 0.0));
        scene.add_point_light(
            PointLight::new(Vec3::new(0.0, -1.0, 0.0), 0xffffff, 2.0, 10.0).with_cast_shadow(true),
        );
        scene.add(card(material));
        let frame = Frame::render(&gpu, &scene);
        (frame.at(0.0, 0.0), frame.at(0.9, 0.9))
    };
    let (opaque, _) = behind(white());
    assert!(opaque[0] < 8.0, "got {opaque:?}");
    let (centre, corner) = behind(white().with_translucency(0.6, 0xffffff));
    assert!(centre[0] > 40.0, "got {centre:?}");
    // The lamp is closest to the middle of the card, so the glow falls off towards its corners.
    assert!(corner[0] < centre[0], "{corner:?} vs {centre:?}");
}

#[test]
fn a_translucent_card_reflects_less_of_the_light_in_front_of_it() {
    let Some(gpu) = gpu() else { return };
    let front_lit = |material: StandardMaterial| {
        let mut scene = dark_scene().with_directional_light(DirectionalLight::new(Vec3::Y, 0.5));
        scene.add(card(material));
        Frame::render(&gpu, &scene).at(0.0, 0.0)[0]
    };
    let opaque = front_lit(white());
    let leaf = front_lit(white().with_translucency(0.6, 0xffffff));
    assert!(opaque > 40.0, "got {opaque}");
    assert!(
        leaf < 0.8 * opaque && leaf > 0.2 * opaque,
        "the light that crosses the card is not reflected as well: {leaf} vs {opaque}"
    );
}
