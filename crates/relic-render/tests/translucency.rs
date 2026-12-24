//! Thin-surface translucency (`StandardMaterial::with_translucency`): a card lit from behind
//! shows the light that crosses it, tinted, for directional and point lights and on instanced
//! meshes; what stands between the light and the card still shadows it; and a card lit from
//! the front reflects that much less. Skinned and vertex-animated meshes are translucent too.
//!
//! Skips (passes) when no GPU adapter is available.

use std::sync::Arc;

use relic_core::glam::{Mat4, Quat, Vec3};
use relic_core::{
    AmbientLight, BoxGeometry, Camera, DirectionalLight, GeometryVideo, GeometryVideoConfig,
    InstancedMesh, Mesh, OrthographicCamera, PlaneGeometry, PointLight, Scene, Skeleton,
    SkinnedMesh, StandardMaterial, VatMesh,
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
    scene.studio_fill_intensity = 0.0;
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
    /// The frame as displayed: tone mapped by the direct output path.
    fn render(gpu: &GpuContext, scene: &Scene) -> Self {
        Self::render_with(gpu, scene, false)
    }

    /// The frame's radiance, clipped to `[0, 1]`: the tint's ratios hold here, before the display
    /// transform mixes the channels.
    fn radiance(gpu: &GpuContext, scene: &Scene) -> Self {
        Self::render_with(gpu, scene, true)
    }

    fn render_with(gpu: &GpuContext, scene: &Scene, linear: bool) -> Self {
        let formats = TargetFormats::default();
        let target = OffscreenTarget::new(&gpu.device, SIZE, SIZE, formats);
        let mut renderer = Renderer::new(&gpu.device, formats);
        renderer.set_hdr_output(linear);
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
        Frame::radiance(&gpu, &scene).at(0.0, 0.0)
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
fn a_cutout_leaf_under_a_low_sun_behind_it_does_not_shadow_itself() {
    let Some(gpu) = gpu() else { return };
    // A double-sided cutout casts from both faces, so the side away from the sun is in the
    // card's own shadow unless the lookup is made from the lit side. A low sun is the hard case:
    // the normal offset then reaches furthest along the light.
    let low_sun = |cast_shadow: bool| {
        let dir = Quat::from_rotation_x(75_f32.to_radians()) * Vec3::NEG_Y;
        DirectionalLight::new(dir, 1.0).with_cast_shadow(cast_shadow)
    };
    let leaf = white()
        .with_alpha_cutoff(0.5)
        .with_translucency(0.6, 0xffffff);
    let through = |cast_shadow: bool| {
        let mut scene = dark_scene().with_directional_light(low_sun(cast_shadow));
        scene.add(card(leaf));
        Frame::render(&gpu, &scene).at(0.0, 0.0)
    };
    let unshadowed = through(false);
    assert!(unshadowed[0] > 40.0, "got {unshadowed:?}");
    let shadowed = through(true);
    assert!(
        (shadowed[0] - unshadowed[0]).abs() < 4.0,
        "the leaf darkens itself: {shadowed:?} vs {unshadowed:?}"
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

/// The card as a skinned mesh bound to no joints.
fn skinned_card(material: StandardMaterial) -> SkinnedMesh {
    let data = PlaneGeometry::new(2.0, 2.0).to_mesh_data();
    let count = data.vertices.len();
    SkinnedMesh::new(
        data,
        vec![[0; 4]; count],
        vec![[1.0, 0.0, 0.0, 0.0]; count],
        Skeleton::new(Vec::new(), Vec::new()),
        material,
    )
}

/// The card as a two-frame vertex animation that holds it flat.
fn vat_card(material: StandardMaterial) -> VatMesh {
    let (cols, rows) = (4_u32, 4_u32);
    let flat: Vec<Vec3> = (0..rows)
        .flat_map(|r| (0..cols).map(move |c| (c as f32, r as f32)))
        .map(|(c, r)| Vec3::new(c * 2.4 / 3.0 - 1.2, 0.0, r * 2.4 / 3.0 - 1.2))
        .collect();
    let video = GeometryVideo::encode(
        cols,
        rows,
        &[flat.clone(), flat],
        GeometryVideoConfig::new(),
    )
    .expect("encode the flat card");
    VatMesh::new(Arc::new(video), material)
}

#[test]
fn skinned_and_vertex_animated_cards_let_the_light_through_like_a_mesh() {
    let Some(gpu) = gpu() else { return };
    let opaque = white();
    let leaf = white().with_translucency_linear(0.6, [1.0, 0.5, 0.0]);
    let lit = |add: &dyn Fn(&mut Scene), light: DirectionalLight| {
        let mut scene = dark_scene().with_directional_light(light);
        add(&mut scene);
        Frame::radiance(&gpu, &scene).at(0.0, 0.0)
    };
    // Ambient light only, which reaches the card's far side as well as its near one.
    let ambient = |add: &dyn Fn(&mut Scene)| {
        let mut scene = Scene::new()
            .with_background(0x000000)
            .with_ambient_light(AmbientLight::new(0xffffff, 1.0))
            .with_directional_light(DirectionalLight::new(Vec3::Y, 0.0));
        scene.environment_intensity = 0.0;
        scene.studio_fill_intensity = 0.0;
        add(&mut scene);
        Frame::radiance(&gpu, &scene).at(0.0, 0.0)
    };
    let mesh_leaf = |scene: &mut Scene| {
        scene.add(card(leaf));
    };
    let mesh_through = lit(&mesh_leaf, sun_below());
    assert!(mesh_through[0] > 60.0, "got {mesh_through:?}");
    let mesh_ambient = ambient(&mesh_leaf);

    for (what, add) in [
        (
            "skinned",
            &(|scene: &mut Scene, m: StandardMaterial| {
                scene.add_skinned_mesh(skinned_card(m));
            }) as &dyn Fn(&mut Scene, StandardMaterial),
        ),
        (
            "vertex-animated",
            &|scene: &mut Scene, m: StandardMaterial| {
                scene.add_vat_mesh(vat_card(m));
            },
        ),
    ] {
        // Lit from its own side, the card reflects the light whatever its translucency.
        let front = lit(
            &|scene| add(scene, leaf),
            DirectionalLight::new(Vec3::Y, 0.5),
        );
        assert!(front[0] > 20.0, "{what}: the lit side, got {front:?}");
        // Lit from behind, only a translucent card shows the light.
        let dark = lit(&|scene| add(scene, opaque), sun_below());
        assert!(
            dark.iter().all(|c| *c < 8.0),
            "{what}: opaque, got {dark:?}"
        );
        let through = lit(&|scene| add(scene, leaf), sun_below());
        assert!(
            (through[0] - mesh_through[0]).abs() < 6.0 && through[2] < 8.0,
            "{what}: crosses like a mesh card, {through:?} vs {mesh_through:?}"
        );
        let through_ambient = ambient(&|scene| add(scene, leaf));
        assert!(
            (0..3).all(|c| (through_ambient[c] - mesh_ambient[c]).abs() < 6.0),
            "{what}: ambient light crosses like a mesh card, {through_ambient:?} vs {mesh_ambient:?}"
        );
    }
}
