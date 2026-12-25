//! Tests of directional bakes: where each texel's light comes from.

use glam::Vec3;

use super::*;
use crate::geometry::PlaneGeometry;
use crate::material::{AmbientLight, DirectionalLight, PointLight, StandardMaterial};
use crate::world::Mesh;

/// Texels per side of the floor of [`floor_bake`].
const SIDE_TEXELS: u32 = 9;

/// A scene with no light of its own.
fn dark_scene() -> Scene {
    let mut scene = Scene::new().with_ambient_light(AmbientLight::new(0xffffff, 0.0));
    scene.directional_light.intensity = 0.0;
    scene
}

fn directional_settings(samples: u32) -> BakeSettings {
    BakeSettings::default()
        .with_texels_per_unit(SIDE_TEXELS as f32 / 2.0)
        .with_samples(samples)
        .with_bounces(1)
        .with_directional(true)
}

/// A `2 x 2` floor facing up at the origin, baked in `scene` with `settings`, and the origin of
/// its square of the atlas.
fn floor_bake(mut scene: Scene, settings: &BakeSettings) -> (LightmapBake, [u32; 2]) {
    let floor = scene.add_mesh(Mesh::new(
        PlaneGeometry::new(2.0, 2.0),
        StandardMaterial::new([0.8; 3], 0.0, 1.0),
    ));
    let bake = bake_lightmaps(&scene, &settings.clone().with_receivers([floor]));
    let placement = bake.placements()[0];
    assert_eq!(placement.resolution, SIDE_TEXELS);
    (bake, placement.origin)
}

/// The direction texel at the centre of the floor of [`floor_bake`].
fn centre_direction(bake: &LightmapBake, origin: [u32; 2]) -> (Vec3, f32) {
    let middle = SIDE_TEXELS / 2;
    let [x, y, z, directionality] = bake
        .direction(origin[0] + middle, origin[1] + middle)
        .unwrap_or_default();
    (Vec3::new(x, y, z), directionality)
}

#[test]
fn a_texel_lit_from_one_side_points_at_its_light() {
    // A low sun from the +X side: all of the light arrives from one direction.
    let toward_sun = Vec3::new(2.0, 1.0, 0.0).normalize();
    let mut sun = dark_scene();
    sun.directional_light = DirectionalLight::new(toward_sun, 1.0);
    let (bake, origin) = floor_bake(sun, &directional_settings(16));
    let (direction, directionality) = centre_direction(&bake, origin);
    assert!(
        direction.dot(toward_sun) > 0.999,
        "{direction} points at the sun"
    );
    assert!(directionality > 0.99, "directionality {directionality}");

    // A lamp off to the side of the texel, on the other side.
    let lamp = Vec3::new(-1.0, 0.5, 1.0);
    let mut point = dark_scene();
    point.add_point_light(PointLight::from_linear(lamp, [1.0; 3], 2.0, 1000.0));
    let (bake, origin) = floor_bake(point, &directional_settings(16));
    let (direction, directionality) = centre_direction(&bake, origin);
    assert!(
        direction.dot(lamp.normalize()) > 0.99,
        "{direction} points at the lamp"
    );
    assert!(directionality > 0.95, "directionality {directionality}");
}

#[test]
fn a_texel_under_an_even_sky_has_no_direction_to_speak_of() {
    let sky = dark_scene().with_ambient_light(AmbientLight::new(0xffffff, 1.0));
    let (bake, origin) = floor_bake(sky, &directional_settings(64));
    let (direction, directionality) = centre_direction(&bake, origin);
    assert!(directionality < 0.1, "directionality {directionality}");
    // What direction there is, is straight up, where the even sky is centred.
    assert!(direction.dot(Vec3::Y) > 0.98, "{direction}");

    // The same sky with a sun from the side: brighter light from one direction pulls the
    // texel toward it, part way.
    let toward_sun = Vec3::new(1.0, 1.0, 0.0).normalize();
    let mut mixed = dark_scene().with_ambient_light(AmbientLight::new(0xffffff, 1.0));
    mixed.directional_light = DirectionalLight::new(toward_sun, 1.0);
    let (bake, origin) = floor_bake(mixed, &directional_settings(64));
    let (direction, partial) = centre_direction(&bake, origin);
    assert!(
        (0.1..0.9).contains(&partial),
        "directionality {partial} of sky and sun"
    );
    assert!(direction.x > 0.1, "{direction} leans toward the sun");
}

#[test]
fn the_direction_atlas_matches_the_light_atlas_texel_for_texel() {
    let mut scene = dark_scene().with_ambient_light(AmbientLight::new(0x8090a0, 0.6));
    scene.directional_light = DirectionalLight::new(Vec3::new(0.3, 1.0, -0.2), 1.0);
    let (bake, _) = floor_bake(scene, &directional_settings(8));
    assert!(bake.is_directional());
    assert_eq!(bake.directions().len(), bake.texels().len());

    // Every texel that holds light, baked or dilated, holds a direction, and no other does.
    for (light, direction) in bake.texels().iter().zip(bake.directions()) {
        let lit = light.iter().any(|channel| *channel > 0.0);
        let directed = direction[..3].iter().any(|axis| *axis != 0.0);
        assert_eq!(lit, directed, "{light:?} and {direction:?}");
        if directed {
            let length = Vec3::new(direction[0], direction[1], direction[2]).length();
            assert!((length - 1.0).abs() < 1e-4, "unit direction, not {length}");
            assert!((0.0..=1.0).contains(&direction[3]));
        }
    }
    // The dilated padding around the floor's square is filled in both atlases.
    let padded = bake
        .texels()
        .iter()
        .filter(|light| light.iter().any(|channel| *channel > 0.0))
        .count();
    assert!(padded > (SIDE_TEXELS * SIDE_TEXELS) as usize);

    let (Some(light), Some(direction)) = (bake.to_texture(), bake.to_direction_texture()) else {
        panic!("both atlases encode");
    };
    assert_eq!(
        (direction.width(), direction.height()),
        (light.width(), light.height())
    );
    assert!(!direction.srgb(), "directions are stored linear");
    assert_eq!(direction.wrap(), TextureWrap::ClampToEdge);
    assert_eq!(direction.rgba().len(), light.rgba().len());
}

#[test]
fn directions_are_encoded_around_mid_grey() {
    assert_eq!(direction::encode(Vec3::ZERO), [0.0; 4]);
    assert_eq!(direction::encode(Vec3::Y), [0.0, 1.0, 0.0, 1.0]);
    // Light spread evenly over the hemisphere leaves a mean of two thirds of the normal.
    let [_, up, _, even] = direction::encode(Vec3::Y * (2.0 / 3.0));
    assert_eq!((up, even), (1.0, 0.0));
    let [.., half] = direction::encode(Vec3::X * (5.0 / 6.0));
    assert!((half - 0.5).abs() < 1e-5);

    let mut sun = dark_scene();
    sun.directional_light = DirectionalLight::new(Vec3::Y, 1.0);
    let (bake, origin) = floor_bake(sun, &directional_settings(4).with_bounces(0));
    let Some(texture) = bake.to_direction_texture() else {
        panic!("a directional bake encodes its directions");
    };
    let middle = SIDE_TEXELS / 2;
    let texel = ((origin[1] + middle) * texture.width() + origin[0] + middle) as usize * 4;
    assert_eq!(&texture.rgba()[texel..texel + 4], &[128, 255, 128, 255]);
}

#[test]
fn directional_bakes_do_not_depend_on_the_number_of_threads() {
    let mut scene = dark_scene().with_ambient_light(AmbientLight::new(0xffffff, 0.3));
    scene.add_point_light(PointLight::new(
        Vec3::new(0.5, 1.0, 0.2),
        0xffeedd,
        2.0,
        20.0,
    ));
    scene.add_mesh(Mesh::new(
        PlaneGeometry::new(4.0, 4.0),
        StandardMaterial::default(),
    ));
    scene.add_mesh(
        Mesh::new(
            crate::geometry::BoxGeometry::cube(0.6),
            StandardMaterial::default(),
        )
        .with_xyz(0.0, 0.3, 0.0),
    );
    // Enough texels that each thread count splits the atlas differently.
    let settings = BakeSettings::default()
        .with_texels_per_unit(12.0)
        .with_samples(8)
        .with_directional(true);
    let serial = bake_lightmaps_on(&scene, &settings, 1);
    assert!(serial.texels().len() > 64 * 16);
    for threads in [2, 4, 5, 10, 16] {
        assert_eq!(
            bake_lightmaps_on(&scene, &settings, threads),
            serial,
            "{threads} threads"
        );
    }
    // The light itself is the same whether or not its direction is baked.
    let plain = bake_lightmaps_on(&scene, &settings.clone().with_directional(false), 3);
    assert_eq!(plain.texels(), serial.texels());
    assert!(!plain.is_directional());
}

#[test]
fn only_a_directional_bake_gives_its_lightmaps_a_direction() {
    let build = || {
        let mut scene = dark_scene().with_ambient_light(AmbientLight::new(0xffffff, 1.0));
        scene.add_mesh(Mesh::new(
            PlaneGeometry::new(2.0, 2.0),
            StandardMaterial::default(),
        ));
        scene
    };
    let quick = BakeSettings::default().with_samples(4).with_bounces(0);
    assert!(!quick.directional, "off by default");

    let mut plain = build();
    let texture = bake_scene_lightmaps(&mut plain, &quick);
    assert!(texture.is_some());
    let lightmap = plain.meshes()[0]
        .lightmap
        .unwrap_or_else(|| panic!("baked"));
    assert_eq!(lightmap.direction, None);
    assert!(
        bake_lightmaps(&plain, &quick)
            .to_direction_texture()
            .is_none()
    );

    let mut directional = build();
    let texture = bake_scene_lightmaps(&mut directional, &quick.with_directional(true));
    let lightmap = directional.meshes()[0]
        .lightmap
        .unwrap_or_else(|| panic!("baked"));
    assert_eq!(Some(lightmap.texture), texture);
    let direction = lightmap.direction.and_then(|id| directional.texture(id));
    let atlas = texture.and_then(|id| directional.texture(id));
    assert_eq!(
        direction.map(|t| (t.width(), t.height())),
        atlas.map(|t| (t.width(), t.height()))
    );
}
