use std::f32::consts::{FRAC_PI_2, PI};

use glam::{Quat, Vec3};

use super::*;
use crate::area_light::RectAreaLight;
use crate::color::srgb_channel_to_linear;
use crate::environment::{EnvironmentConfig, EnvironmentMap};
use crate::geometry::{BoxGeometry, PlaneGeometry, SphereGeometry, Vertex};
use crate::material::{
    AmbientLight, DirectionalLight, HemisphereLight, PointLight, SpotLight, StandardMaterial,
};
use crate::scene::Transform;
use crate::world::Mesh;

/// Texels per side of each wall of [`closed_box`].
const WALL_TEXELS: u32 = 12;
const BOX_SIDE: f32 = 2.0;
const LIGHT_INTENSITY: f32 = 0.5;
const ALBEDO: f32 = 0.5;

/// A scene with no light of its own.
fn dark_scene() -> Scene {
    let mut scene = Scene::new().with_ambient_light(AmbientLight::new(0xffffff, 0.0));
    scene.directional_light.intensity = 0.0;
    scene
}

/// A closed box of six inward-facing walls with a point light at its centre.
fn closed_box() -> Scene {
    let mut scene = dark_scene();
    scene.add_point_light(PointLight::from_linear(
        Vec3::ZERO,
        [1.0; 3],
        LIGHT_INTENSITY,
        1000.0,
    ));
    let half = BOX_SIDE * 0.5;
    // Each rotation turns the plane's +Y face toward the centre of the box.
    let walls = [
        (Vec3::new(0.0, -half, 0.0), Quat::IDENTITY),
        (Vec3::new(0.0, half, 0.0), Quat::from_rotation_x(PI)),
        (
            Vec3::new(-half, 0.0, 0.0),
            Quat::from_rotation_z(-FRAC_PI_2),
        ),
        (Vec3::new(half, 0.0, 0.0), Quat::from_rotation_z(FRAC_PI_2)),
        (Vec3::new(0.0, 0.0, -half), Quat::from_rotation_x(FRAC_PI_2)),
        (Vec3::new(0.0, 0.0, half), Quat::from_rotation_x(-FRAC_PI_2)),
    ];
    // A dielectric's diffuse albedo is its base color.
    let material = StandardMaterial::new([ALBEDO; 3], 0.0, 1.0);
    for (position, rotation) in walls {
        scene.add_mesh(
            Mesh::new(PlaneGeometry::new(BOX_SIDE, BOX_SIDE), material).with_transform(Transform {
                rotation,
                ..Transform::from_translation(position)
            }),
        );
    }
    scene
}

fn box_settings(bounces: u32) -> BakeSettings {
    BakeSettings::default()
        .with_texels_per_unit(WALL_TEXELS as f32 / BOX_SIDE)
        .with_samples(48)
        .with_bounces(bounces)
}

/// Light summed over the surface of the box: each texel's value times the area it covers.
fn received_energy(bake: &LightmapBake) -> f32 {
    let texel_area = (BOX_SIDE / WALL_TEXELS as f32).powi(2);
    let mut energy = 0.0;
    for placement in bake.placements() {
        assert_eq!(placement.resolution, WALL_TEXELS);
        for y in 0..placement.resolution {
            for x in 0..placement.resolution {
                let texel = bake
                    .texel(placement.origin[0] + x, placement.origin[1] + y)
                    .unwrap_or_default();
                energy += texel[0] * texel_area;
            }
        }
    }
    energy
}

#[test]
fn closed_box_receives_all_the_light_of_its_point_light() {
    // Direct light: the walls subtend the whole sphere around the light, so the cosine-weighted
    // inverse-square falloff integrates to 4 pi times the light's shaded intensity. A texel
    // holds that over pi, the way the renderer's Lambert term does.
    let direct = received_energy(&bake_lightmaps(&closed_box(), &box_settings(0)));
    let emitted = 4.0 * LIGHT_INTENSITY * RUNTIME_DIRECT_LIGHT_SCALE;
    assert!(
        (direct / emitted - 1.0).abs() < 0.03,
        "direct {direct} vs emitted {emitted}"
    );

    // Nothing escapes a closed box, so each bounce returns the albedo's share of the last.
    let bounced = received_energy(&bake_lightmaps(&closed_box(), &box_settings(3)));
    let series = 1.0 + ALBEDO + ALBEDO.powi(2) + ALBEDO.powi(3);
    assert!(
        (bounced / (emitted * series) - 1.0).abs() < 0.04,
        "bounced {bounced} vs {}",
        emitted * series
    );
}

#[test]
fn bakes_are_identical_across_runs_and_follow_the_seed() {
    let scene = closed_box();
    let settings = box_settings(2).with_samples(8);
    let first = bake_lightmaps(&scene, &settings);
    let second = bake_lightmaps(&scene, &settings);
    assert_eq!(first, second);
    assert!(first.width() > 0 && first.texels().iter().any(|t| t[0] > 0.0));

    let reseeded = bake_lightmaps(&scene, &settings.clone().with_seed(7));
    assert_eq!(reseeded.placements(), first.placements());
    assert_ne!(reseeded.texels(), first.texels());
    // Every bit of the seed counts, not only the low ones.
    let high_seed = bake_lightmaps(&scene, &settings.clone().with_seed(1 << 10));
    assert_ne!(high_seed.texels(), first.texels());
}

#[test]
fn a_blocker_casts_a_shadow_and_a_bright_wall_bounces_colour() {
    let mut scene = dark_scene();
    scene.add_point_light(PointLight::from_linear(
        Vec3::new(0.0, 3.0, 0.0),
        [1.0; 3],
        2.0,
        50.0,
    ));
    let white = StandardMaterial::new([0.8; 3], 0.0, 1.0);
    let floor = scene.add_mesh(Mesh::new(PlaneGeometry::new(8.0, 8.0), white));
    // A small slab above the middle of the floor, and a red wall facing +X at the left edge.
    scene.add_mesh(Mesh::new(BoxGeometry::new(1.0, 0.1, 1.0), white).with_xyz(0.0, 1.5, 0.0));
    let red = StandardMaterial::new([0.9, 0.05, 0.05], 0.0, 1.0);
    scene.add_mesh(
        Mesh::new(PlaneGeometry::new(8.0, 4.0), red).with_transform(Transform {
            rotation: Quat::from_rotation_z(-FRAC_PI_2),
            ..Transform::from_xyz(-4.0, 2.0, 0.0)
        }),
    );

    let settings = BakeSettings::default()
        .with_texels_per_unit(4.0)
        .with_samples(64)
        .with_bounces(1)
        .with_receivers([floor]);
    let bake = bake_lightmaps(&scene, &settings);
    let placement = bake.placements()[0];
    assert_eq!((bake.placements().len(), placement.resolution), (1, 32));
    // PlaneGeometry lays `u` along +X; rows may run either way along Z, so sample mid-depth.
    let at = |x: u32| {
        bake.texel(placement.origin[0] + x, placement.origin[1] + 16)
            .unwrap_or_default()
    };
    let (under_slab, open_floor, beside_wall) = (at(16), at(26), at(1));
    assert!(
        under_slab[1] < open_floor[1] * 0.2,
        "shadow {under_slab:?} vs lit {open_floor:?}"
    );
    // Next to the red wall the floor picks up more red than green from the bounce.
    assert!(
        beside_wall[0] > beside_wall[1] * 1.05,
        "bounce {beside_wall:?}"
    );
    assert!((open_floor[0] - open_floor[1]).abs() < open_floor[1] * 0.2);
}

#[test]
fn unwrap_gives_every_triangle_its_own_padded_texels() {
    for geometry in [
        BoxGeometry::new(2.0, 1.0, 0.5),
        SphereGeometry::new(1.0, 16),
    ] {
        let source = geometry.to_mesh_data();
        let options = UnwrapOptions::default().with_texels_per_unit(16.0);
        let Some(unwrap) = unwrap_lightmap_uvs(&source, &options) else {
            panic!("unwrap failed");
        };
        let mesh = &unwrap.mesh;
        assert!(mesh.has_lightmap_uvs());
        assert_eq!(mesh.indices.len(), source.indices.len());
        assert!(unwrap.chart_count >= 6);
        // Triangles keep their order and their positions.
        for (new, old) in mesh.indices.iter().zip(&source.indices) {
            assert_eq!(
                mesh.vertices[*new as usize].pos,
                source.vertices[*old as usize].pos
            );
        }

        // Rasterizing each triangle on its own never claims a texel twice, and the UVs stay
        // inside the square with the padding free at its border.
        let side = unwrap.resolution;
        let mut owner = vec![usize::MAX; (side * side) as usize];
        for (triangle, ids) in mesh.indices.as_chunks::<3>().0.iter().enumerate() {
            let [a, b, c] = ids.map(|i| Vec2::from(mesh.lightmap_uvs[i as usize]) * side as f32);
            for uv in [a, b, c] {
                assert!(uv.min_element() >= 2.0 && uv.max_element() <= side as f32 - 2.0);
            }
            let area = (b - a).perp_dot(c - a);
            if area.abs() < 1e-6 {
                continue;
            }
            for y in 0..side {
                for x in 0..side {
                    let p = Vec2::new(x as f32 + 0.5, y as f32 + 0.5);
                    // Strictly inside, so texels on an edge two triangles share are skipped.
                    let weights = [
                        (b - a).perp_dot(p - a) / area,
                        (c - b).perp_dot(p - b) / area,
                        (a - c).perp_dot(p - c) / area,
                    ];
                    if weights.iter().all(|w| *w > 1e-3) {
                        let slot = &mut owner[(y * side + x) as usize];
                        assert_eq!(*slot, usize::MAX, "texel ({x}, {y}) is covered twice");
                        *slot = triangle;
                    }
                }
            }
        }
        assert!(owner.iter().any(|slot| *slot != usize::MAX));
    }

    assert_eq!(
        unwrap_lightmap_uvs(&MeshData::default(), &UnwrapOptions::default()),
        None
    );
}

#[test]
fn bake_scene_lightmaps_unwraps_applies_and_encodes_the_atlas() {
    let mut scene = dark_scene();
    scene.ambient_light = AmbientLight::new(0xffffff, 0.5);
    let material = StandardMaterial::new([0.8; 3], 0.0, 1.0);
    let floor = scene.add_mesh(Mesh::new(PlaneGeometry::new(4.0, 4.0), material));
    let cube = scene.add_mesh(Mesh::new(BoxGeometry::cube(1.0), material).with_xyz(0.0, 0.5, 0.0));
    let hidden =
        scene.add_mesh(Mesh::new(BoxGeometry::cube(1.0), material).with_xyz(9.0, 0.5, 0.0));
    scene.set_visible(hidden, false);

    let settings = BakeSettings::default()
        .with_texels_per_unit(6.0)
        .with_samples(32)
        .with_bounces(0);
    let Some(texture) = bake_scene_lightmaps(&mut scene, &settings) else {
        panic!("nothing was baked");
    };
    let lightmap = |scene: &mut Scene, node| scene.mesh_mut(node).and_then(|mesh| mesh.lightmap);
    let (Some(floor_map), Some(cube_map)) =
        (lightmap(&mut scene, floor), lightmap(&mut scene, cube))
    else {
        panic!("visible meshes were not lightmapped");
    };
    assert_eq!(lightmap(&mut scene, hidden), None);
    assert_eq!((floor_map.texture, cube_map.texture), (texture, texture));
    assert_ne!(floor_map.uv_offset, cube_map.uv_offset);
    // The cube's faces overlapped in its first UV set, so it was given a second one.
    assert!(
        scene
            .mesh_mut(cube)
            .is_some_and(|mesh| mesh.geometry.to_mesh_data().has_lightmap_uvs())
    );

    // Under a uniform sky of 0.5 an open floor texel receives 0.5; no texel exceeds it, so the
    // atlas is stored at intensity 1.0 and its texels decode back to the baked light.
    let bake = bake_lightmaps(&scene, &settings);
    assert_eq!(bake.intensity(), 1.0);
    let Some(encoded) = scene.texture(texture) else {
        panic!("atlas texture is missing");
    };
    assert_eq!(
        (encoded.width(), encoded.height()),
        (bake.width(), bake.height())
    );
    assert!(encoded.srgb() && !encoded.generate_mipmaps());
    let corner = bake.placements()[0];
    assert_eq!(corner.node, floor);
    // The floor's generated chart starts after two texels of padding inside its square.
    let open = bake
        .texel(corner.origin[0] + 3, corner.origin[1] + 3)
        .unwrap_or_default();
    assert!((open[0] - 0.5).abs() < 0.02, "open floor {open:?}");
    // The padding around the chart is dilated rather than black.
    let gutter = bake
        .texel(corner.origin[0] + 1, corner.origin[1] + 1)
        .unwrap_or_default();
    assert!(gutter[0] > 0.3, "gutter {gutter:?}");
    assert!(bake.texels().iter().all(|t| t[0] <= 0.5 + 1e-4));
}

#[test]
fn irradiance_probes_see_the_sky_above_and_the_floor_below() {
    let mut scene = dark_scene();
    scene.ambient_light = AmbientLight::new(0xffffff, 1.0);
    let grey = StandardMaterial::new([0.5; 3], 0.0, 1.0);
    scene.add_mesh(Mesh::new(PlaneGeometry::new(200.0, 200.0), grey));
    let settings = BakeSettings::default().with_samples(64).with_bounces(1);
    let volume = bake_irradiance_volume(
        &scene,
        Vec3::new(-1.0, 1.0, -1.0),
        Vec3::new(1.0, 1.0, 1.0),
        [2, 1, 2],
        &settings,
    );
    assert_eq!(volume.counts(), [2, 1, 2]);
    let Some(probe) = volume.probe([1, 0, 0]) else {
        panic!("probe is missing");
    };
    // Facing up: the whole sky. Facing down: the floor, lit by the sky and tinted by its albedo.
    assert!((probe.faces[2][0] - 1.0).abs() < 0.02, "{probe:?}");
    assert!((probe.faces[3][0] - 0.5).abs() < 0.05, "{probe:?}");
    // Facing sideways: half sky, half floor.
    assert!((probe.faces[0][0] - 0.75).abs() < 0.1, "{probe:?}");
    assert_eq!(
        volume.probe([0, 0, 1]),
        bake_irradiance_volume(
            &scene,
            Vec3::new(-1.0, 1.0, -1.0),
            Vec3::new(1.0, 1.0, 1.0),
            [2, 1, 2],
            &settings,
        )
        .probe([0, 0, 1])
    );
}

/// Light baked at the centre of a small open floor in `scene`, with no bounces.
fn floor_centre(scene: Scene, samples: u32) -> [f32; 3] {
    floor_centre_of(scene, 2.0, samples, 0)
}

/// The light baked at the centre of a square floor of `side` at the origin, facing up.
fn floor_centre_of(scene: Scene, side: f32, samples: u32, bounces: u32) -> [f32; 3] {
    floor_texels(scene, side, samples, bounces)[40]
}

/// The nine rows of nine texels baked on a square floor of `side` at the origin, facing up.
fn floor_texels(mut scene: Scene, side: f32, samples: u32, bounces: u32) -> Vec<[f32; 3]> {
    let floor = scene.add_mesh(Mesh::new(
        PlaneGeometry::new(side, side),
        StandardMaterial::new([0.8; 3], 0.0, 1.0),
    ));
    // Nine texels a side, so the middle texel's centre is the centre of the floor.
    let settings = BakeSettings::default()
        .with_texels_per_unit(9.0 / side)
        .with_samples(samples)
        .with_bounces(bounces)
        .with_receivers([floor]);
    let bake = bake_lightmaps(&scene, &settings);
    let placement = bake.placements()[0];
    assert_eq!(placement.resolution, 9);
    let [left, top] = placement.origin;
    (0..81)
        .map(|index| {
            bake.texel(left + index % 9, top + index / 9)
                .unwrap_or_default()
        })
        .collect()
}

fn assert_close(actual: [f32; 3], expected: [f32; 3], tolerance: f32, what: &str) {
    for (a, e) in actual.iter().zip(expected) {
        assert!(
            (a - e).abs() <= tolerance * e.abs().max(0.05),
            "{what}: {actual:?} vs {expected:?}"
        );
    }
}

#[test]
fn each_lamp_bakes_as_bright_as_the_renderer_shades_it() {
    // The renderer shades a lamp as albedo / pi * radiance * cosine, and a lightmap texel as
    // albedo * texel, so the texel is the lamp's radiance over pi.
    let lamp = RUNTIME_DIRECT_LIGHT_SCALE / PI;
    let above = Vec3::new(0.0, 2.0, 0.0);

    let mut sun = dark_scene();
    sun.directional_light = DirectionalLight::new(Vec3::Y, 1.0);
    let tinted = (RUNTIME_DIRECTIONAL_TINT * lamp).to_array();
    assert_close(floor_centre(sun, 4), tinted, 1e-3, "directional");

    let mut point = dark_scene();
    point.add_point_light(PointLight::from_linear(
        above,
        [1.0, 0.5, 0.25],
        3.0,
        1000.0,
    ));
    let falloff = 3.0 * lamp / 4.0;
    let coloured = [falloff, falloff * 0.5, falloff * 0.25];
    assert_close(floor_centre(point, 4), coloured, 1e-3, "point");

    let mut spot = dark_scene();
    spot.add_spot_light(SpotLight::new(
        above,
        Vec3::NEG_Y,
        0xffffff,
        3.0,
        1000.0,
        0.5,
    ));
    assert_close(floor_centre(spot, 4), [falloff; 3], 1e-3, "spot");

    // A spot is a cone: aimed 60 degrees off the floor's centre with a 0.5 rad cone, it misses.
    let mut aside = dark_scene();
    let tilted = Vec3::new(3f32.sqrt(), -1.0, 0.0);
    aside.add_spot_light(SpotLight::new(above, tilted, 0xffffff, 3.0, 1000.0, 0.5));
    assert_eq!(floor_centre(aside, 4), [0.0; 3]);

    // A projected spotlight gobo modulates baked direct light by `rgb * a`.
    let mut masked = dark_scene();
    let red_cookie = masked.add_texture(Texture2D::solid_rgba8([255, 0, 0, 128], false));
    masked.add_spot_light(
        SpotLight::new(above, Vec3::NEG_Y, 0xffffff, 3.0, 1000.0, 0.5).with_gobo(red_cookie),
    );
    assert_close(
        floor_centre(masked, 4),
        [falloff * (128.0 / 255.0), 0.0, 0.0],
        1e-3,
        "spot gobo",
    );

    // A short range fades the lamp before its cutoff, by the renderer's window (1 - (d/r)^4)^2.
    let mut short = dark_scene();
    short.add_point_light(PointLight::from_linear(above, [1.0; 3], 3.0, 2.5));
    let window = (1.0 - (2.0f32 / 2.5).powi(4)).powi(2);
    assert_close(floor_centre(short, 4), [falloff * window; 3], 1e-3, "range");
}

/// A dark scene lit by a sun straight overhead, and the light it bakes onto an open floor.
fn overhead_sun() -> (Scene, f32) {
    let mut scene = dark_scene();
    scene.directional_light = DirectionalLight::new(Vec3::Y, 1.0);
    let lit = RUNTIME_DIRECTIONAL_TINT.x * RUNTIME_DIRECT_LIGHT_SCALE / PI;
    (scene, lit)
}

#[test]
fn a_shadow_edge_across_a_texel_leaves_it_partly_lit() {
    // A blocker over the `x < 0` half of a 2 x 2 floor of nine texels a side: its edge runs
    // down the middle of the middle column.
    let (mut scene, lit) = overhead_sun();
    scene.add_mesh(
        Mesh::new(
            PlaneGeometry::new(10.0, 10.0),
            StandardMaterial::new([0.0; 3], 0.0, 1.0).with_double_sided(true),
        )
        .with_xyz(-5.0, 1.0, 0.0),
    );
    let texels = floor_texels(scene, 2.0, 64, 0);
    // PlaneGeometry lays `u` along +X; rows may run either way along Z, so read the middle row.
    let column = |x: usize| texels[4 * 9 + x][0];
    assert_eq!(column(3), 0.0, "fully shadowed");
    assert!((column(5) / lit - 1.0).abs() < 1e-3, "fully lit");
    // Paths spread over the texel: half of it in shadow, not all or nothing.
    let edge = column(4) / lit;
    assert!(
        (0.35..0.65).contains(&edge),
        "edge texel at {edge} of full light"
    );
}

#[test]
fn texels_at_the_foot_of_a_box_stay_as_bright_as_the_open_floor() {
    // A box standing on the `x < 0` half of the floor: half of the middle column's footprint
    // is buried inside it. That half is left out instead of counting as dark.
    let (mut scene, lit) = overhead_sun();
    let white = StandardMaterial::new([0.8; 3], 0.0, 1.0);
    scene.add_mesh(Mesh::new(BoxGeometry::new(2.0, 1.0, 4.0), white).with_xyz(-1.0, 0.5, 0.0));
    let texels = floor_texels(scene, 2.0, 64, 0);
    let foot = texels[4 * 9 + 4][0] / lit;
    assert!(
        (foot - 1.0).abs() < 1e-3,
        "foot of the box at {foot} of full light"
    );
}

#[test]
fn area_lights_match_their_exact_form_factor_near_and_far() {
    let panel = |height: f32, side: f32| {
        let mut scene = dark_scene();
        let light =
            RectAreaLight::from_linear(Vec3::new(0.0, height, 0.0), [1.0; 3], 0.7, side, side);
        scene.add_rect_area_light(light.aimed_at(Vec3::ZERO));
        floor_centre(scene, 4)[0]
    };
    // A panel filling the sky lights the floor with its radiance.
    assert!((panel(1.0, 4000.0) - 0.7).abs() < 0.005);
    // Far away it is a point source: radiance times area over pi distance squared.
    let far = 0.7 / (PI * 16.0);
    assert!((panel(4.0, 1.0) / far - 1.0).abs() < 0.03);
    // Close up, the closed form for a rectangle of half side `a` at height `h` over the point:
    // (4 / pi) * a / sqrt(a^2 + h^2) * atan(a / sqrt(a^2 + h^2)).
    let (a, h) = (1.0f32, 0.5f32);
    let slant = a / (a * a + h * h).sqrt();
    let near = 0.7 * 4.0 / PI * slant * slant.atan();
    assert!((panel(h, 2.0 * a) / near - 1.0).abs() < 0.01, "near panel");

    // Only the part of a panel above the surface counts: a wall panel standing on the floor
    // lights it exactly as one twice as tall that reaches as far below the floor.
    let wall = |centre_height: f32, height: f32| {
        let mut scene = dark_scene();
        let light = RectAreaLight::from_linear(
            Vec3::new(1.0, centre_height, 0.0),
            [1.0; 3],
            0.7,
            2.0,
            height,
        );
        scene.add_rect_area_light(light.aimed_at(Vec3::new(0.0, centre_height, 0.0)));
        floor_centre(scene, 4)[0]
    };
    let standing = wall(0.5, 1.0);
    assert!(standing > 0.01 && (wall(0.0, 2.0) / standing - 1.0).abs() < 1e-3);

    // A slab between panel and floor blocks the share of the panel behind it. Seen from the
    // floor's centre, a slab of half side `s` at height `b` hides the part of the panel inside
    // the same pyramid, whose form factor is the closed form above with `a = s`, `h = b`. A
    // texel holds the average over its area, so the floor is small enough that its middle
    // texel is all but that one point.
    let shadowed = |slab_height: f32| {
        let mut scene = dark_scene();
        let light = RectAreaLight::from_linear(Vec3::Y, [1.0; 3], 0.7, 4.0, 4.0);
        scene.add_rect_area_light(light.aimed_at(Vec3::ZERO));
        scene.add_mesh(
            Mesh::new(
                PlaneGeometry::new(0.5, 0.5),
                StandardMaterial::new([0.0; 3], 0.0, 1.0).with_double_sided(true),
            )
            .with_xyz(0.0, slab_height, 0.0),
        );
        floor_centre_of(scene, 0.05, 2048, 0)[0]
    };
    let square = |a: f32, h: f32| {
        let slant = a / (a * a + h * h).sqrt();
        0.7 * 4.0 / PI * slant * slant.atan()
    };
    for slab_height in [0.25, 0.5] {
        let expected = square(2.0, 1.0) - square(0.25, slab_height);
        let baked = shadowed(slab_height);
        assert!(
            (baked / expected - 1.0).abs() < 0.01,
            "slab at {slab_height}: {baked} vs {expected}"
        );
    }

    // Hidden behind a blocker the panel gives no light at all, even at a handful of samples.
    let mut hidden = dark_scene();
    let light = RectAreaLight::from_linear(Vec3::Y, [1.0; 3], 0.7, 4.0, 4.0);
    hidden.add_rect_area_light(light.aimed_at(Vec3::ZERO));
    hidden.add_mesh(
        Mesh::new(
            PlaneGeometry::new(40.0, 40.0),
            StandardMaterial::new([0.0; 3], 0.0, 1.0).with_double_sided(true),
        )
        .with_xyz(0.0, 0.5, 0.0),
    );
    assert_eq!(floor_centre(hidden, 8), [0.0; 3]);

    // A wall panel with only a sliver above the floor: few of its points are above the horizon,
    // so most texels must judge it by the centre of that sliver. It lights the floor in the
    // open and not at all from behind a wall, even at a handful of samples.
    let sliver = |walled: bool| {
        let mut scene = dark_scene();
        let light = RectAreaLight::from_linear(Vec3::new(1.5, -0.9, 0.0), [1.0; 3], 5.0, 2.0, 2.0);
        scene.add_rect_area_light(light.aimed_at(Vec3::new(0.0, -0.9, 0.0)));
        if walled {
            scene.add_mesh(
                Mesh::new(
                    PlaneGeometry::new(40.0, 40.0),
                    StandardMaterial::new([0.0; 3], 0.0, 1.0).with_double_sided(true),
                )
                .with_transform(Transform {
                    rotation: Quat::from_rotation_z(FRAC_PI_2),
                    ..Transform::from_translation(Vec3::new(1.25, 0.0, 0.0))
                }),
            );
        }
        floor_centre(scene, 8)[0]
    };
    assert!(sliver(false) > 1e-4);
    assert_eq!(sliver(true), 0.0);

    // A panel facing away lights nothing.
    let mut scene = dark_scene();
    scene.add_rect_area_light(
        RectAreaLight::from_linear(Vec3::Y, [1.0; 3], 0.7, 2.0, 2.0)
            .aimed_at(Vec3::new(0.0, 5.0, 0.0)),
    );
    assert_eq!(floor_centre(scene, 4), [0.0; 3]);
}

#[test]
fn area_light_bounces_off_a_ceiling_and_not_from_behind_a_blocker() {
    // A wide panel under a small floor shines up at a wide grey ceiling. The floor cannot see
    // the panel, only the ceiling, which the panel fills the view of: the ceiling shows the
    // panel's radiance times its albedo, and fills the floor's view in turn.
    let room = |blocked: bool| {
        let mut scene = dark_scene();
        let light = RectAreaLight::from_linear(Vec3::NEG_Y, [1.0; 3], 0.7, 400.0, 400.0);
        scene.add_rect_area_light(light.aimed_at(Vec3::Y));
        scene.add_mesh(
            Mesh::new(
                PlaneGeometry::new(400.0, 400.0),
                StandardMaterial::new([ALBEDO; 3], 0.0, 1.0),
            )
            .with_transform(Transform {
                rotation: Quat::from_rotation_x(PI),
                ..Transform::from_translation(Vec3::new(0.0, 3.0, 0.0))
            }),
        );
        if blocked {
            scene.add_mesh(
                Mesh::new(
                    PlaneGeometry::new(800.0, 800.0),
                    StandardMaterial::new([0.0; 3], 0.0, 1.0).with_double_sided(true),
                )
                .with_xyz(0.0, -0.5, 0.0),
            );
        }
        floor_texels(scene, 0.2, 64, 1)
    };
    let open = room(false)[40][0];
    assert!((open / (0.7 * ALBEDO) - 1.0).abs() < 0.02, "bounce {open}");
    // Hidden from the ceiling, the panel adds nothing to any texel, not even noise.
    assert_eq!(room(true), vec![[0.0; 3]; 81]);
}

#[test]
fn sky_and_emissive_light_arrive_as_their_radiance() {
    let env = dark_scene().with_environment(EnvironmentConfig::new(EnvironmentMap::solid([
        0.3, 0.2, 0.1,
    ])));
    assert_close(floor_centre(env, 16), [0.3, 0.2, 0.1], 1e-3, "environment");

    // An upward surface sees the upper half of a hemisphere light: on average five sixths sky.
    let mut hemisphere = dark_scene();
    hemisphere.hemisphere_light = Some(HemisphereLight::from_linear([1.0; 3], [0.0; 3], 1.0));
    assert_close(
        floor_centre(hemisphere, 256),
        [5.0 / 6.0; 3],
        0.02,
        "hemisphere",
    );

    // A glowing ceiling over the whole floor shows as the renderer draws it.
    let mut ceiling = dark_scene();
    let mut glow = StandardMaterial::new([0.5, 0.25, 0.5], 0.0, 1.0);
    glow.emissive = 2.0;
    ceiling.add_mesh(
        Mesh::new(PlaneGeometry::new(4000.0, 4000.0), glow).with_transform(Transform {
            rotation: Quat::from_rotation_x(PI),
            ..Transform::from_xyz(0.0, 1.0, 0.0)
        }),
    );
    let shown = 2.0 * RUNTIME_EMISSIVE_SCALE;
    assert_close(
        floor_centre(ceiling, 16),
        [0.5 * shown, 0.25 * shown, 0.5 * shown],
        0.01,
        "emissive",
    );
}

#[test]
fn bounced_light_takes_the_colour_of_an_albedo_map() {
    let mut scene = dark_scene();
    scene.add_point_light(PointLight::from_linear(
        Vec3::new(0.0, 0.5, 0.0),
        [1.0; 3],
        1.0,
        1000.0,
    ));
    let red = scene.add_texture(Texture2D::solid_rgba8([255, 0, 0, 255], true));
    let mut textured = StandardMaterial::new([1.0; 3], 0.0, 1.0);
    textured.albedo_map = Some(red);
    // A white ceiling with a red texture over a lit floor.
    scene.add_mesh(
        Mesh::new(PlaneGeometry::new(8.0, 8.0), textured).with_transform(Transform {
            rotation: Quat::from_rotation_x(PI),
            ..Transform::from_xyz(0.0, 1.0, 0.0)
        }),
    );
    let floor = scene.add_mesh(Mesh::new(
        PlaneGeometry::new(2.0, 2.0),
        StandardMaterial::new([0.8; 3], 0.0, 1.0),
    ));
    let centre = |bounces: u32| {
        let settings = BakeSettings::default()
            .with_texels_per_unit(4.5)
            .with_samples(64)
            .with_bounces(bounces)
            .with_receivers([floor]);
        let bake = bake_lightmaps(&scene, &settings);
        let placement = bake.placements()[0];
        bake.texel(placement.origin[0] + 4, placement.origin[1] + 4)
            .unwrap_or_default()
    };
    // What one bounce adds to the direct light came off the ceiling, so it is red alone.
    let (direct, bounced) = (centre(0), centre(1));
    assert!(bounced[0] > direct[0] * 1.05, "{direct:?} then {bounced:?}");
    assert!(
        (bounced[1] - direct[1]).abs() < 1e-5,
        "{direct:?} then {bounced:?}"
    );
}

#[test]
fn generated_charts_keep_their_padding_when_the_atlas_is_too_small() {
    let mut scene = dark_scene();
    scene.ambient_light = AmbientLight::new(0xffffff, 1.0);
    let material = StandardMaterial::new([0.8; 3], 0.0, 1.0);
    scene.add_mesh(Mesh::new(PlaneGeometry::new(40.0, 40.0), material));
    let cube = scene.add_mesh(Mesh::new(BoxGeometry::cube(1.0), material).with_xyz(0.0, 0.5, 0.0));
    // At eight texels per unit the floor alone would need 320 texels a side.
    let settings = BakeSettings::default()
        .with_max_atlas_size(128)
        .with_samples(1)
        .with_bounces(0);
    assert_eq!(generate_lightmap_uvs(&mut scene, &settings).len(), 2);
    let bake = bake_lightmaps(&scene, &settings);
    assert!(bake.width() <= 128 && bake.height() <= 128);
    let Some(placement) = bake.placements().iter().find(|p| p.node == cube) else {
        panic!("the cube was not baked");
    };
    let Some(mesh) = scene
        .mesh_mut(cube)
        .map(|entry| entry.geometry.to_mesh_data())
    else {
        panic!("the cube is missing");
    };

    // Bounds of each face's chart in bake texels; faces are told apart by their normal.
    let side = placement.resolution as f32;
    let mut charts: std::collections::HashMap<[i32; 3], (Vec2, Vec2)> = Default::default();
    for (vertex, uv) in mesh.vertices.iter().zip(&mesh.lightmap_uvs) {
        let texel = Vec2::from(*uv) * side;
        let bounds = charts
            .entry(vertex.normal.map(|n| n.round() as i32))
            .or_insert((texel, texel));
        *bounds = (bounds.0.min(texel), bounds.1.max(texel));
    }
    assert_eq!(charts.len(), 6);
    // Chart corners sit on texel centres, so two charts with `padding` free texels between
    // them are `padding + 1` apart. Anything less lets a bilinear read blend two faces.
    let charts: Vec<(Vec2, Vec2)> = charts.into_values().collect();
    for (index, a) in charts.iter().enumerate() {
        for b in &charts[index + 1..] {
            let gap = (a.0 - b.1).max(b.0 - a.1).max_element();
            assert!(
                gap >= settings.padding as f32 + 1.0 - 1e-3,
                "charts are {gap} texels apart"
            );
        }
    }
}

#[test]
fn bright_bakes_are_stored_scaled_and_decode_back() {
    let mut scene = dark_scene();
    scene.add_point_light(PointLight::from_linear(
        Vec3::new(0.0, 0.5, 0.0),
        [1.0; 3],
        1.5,
        1000.0,
    ));
    scene.add_mesh(Mesh::new(
        PlaneGeometry::new(2.0, 2.0),
        StandardMaterial::new([0.8; 3], 0.0, 1.0),
    ));
    let settings = BakeSettings::default().with_samples(2).with_bounces(0);
    let bake = bake_lightmaps(&scene, &settings);
    let brightest = bake.texels().iter().map(|t| t[0]).fold(0.0, f32::max);
    assert!(brightest > 2.0 && brightest < 8.0);
    assert_eq!(bake.intensity(), brightest);
    assert_eq!(
        bake.lightmap(TextureId::from_raw(0), &bake.placements()[0])
            .intensity,
        brightest
    );
    let Some(texture) = bake.to_texture() else {
        panic!("no texture");
    };
    for (texel, bytes) in bake.texels().iter().zip(texture.rgba().as_chunks::<4>().0) {
        let decoded = srgb_channel_to_linear(f32::from(bytes[0]) / 255.0) * brightest;
        assert!(
            (decoded - texel[0]).abs() < 0.02 * brightest,
            "{decoded} vs {texel:?}"
        );
    }

    // A lower limit clips instead.
    let clipped = bake_lightmaps(&scene, &settings.with_max_intensity(1.5));
    assert_eq!(clipped.intensity(), 1.5);
}

#[test]
fn extreme_settings_and_broken_meshes_are_refused_without_panicking() {
    let build = || {
        let mut scene = dark_scene();
        scene.ambient_light = AmbientLight::new(0xffffff, 1.0);
        scene.add_mesh(Mesh::new(
            BoxGeometry::cube(5.0),
            StandardMaterial::default(),
        ));
        scene
    };
    let quick = BakeSettings::default().with_samples(1).with_bounces(0);
    for settings in [
        quick.clone().with_padding(u32::MAX),
        quick.clone().with_padding(1 << 31).with_max_atlas_size(0),
        quick.clone().with_texels_per_unit(1e9),
        quick.clone().with_texels_per_unit(1e-9),
    ] {
        let mut scene = build();
        if let Some(texture) = bake_scene_lightmaps(&mut scene, &settings) {
            let side = scene.texture(texture).map_or(0, Texture2D::width);
            assert!(side >= 1 && side <= settings.max_atlas_size.max(8));
        }
    }

    // An absurd density still packs inside the square, even one the builder would refuse.
    let cube = BoxGeometry::cube(5.0).to_mesh_data();
    for texels_per_unit in [1e9, f32::MAX, f32::INFINITY] {
        let dense = UnwrapOptions {
            texels_per_unit,
            ..UnwrapOptions::default()
        };
        let Some(unwrap) = unwrap_lightmap_uvs(&cube, &dense) else {
            panic!("unwrap failed at {texels_per_unit}");
        };
        assert!(unwrap.resolution <= dense.max_resolution);
        assert!(
            unwrap
                .mesh
                .lightmap_uvs
                .iter()
                .flatten()
                .all(|uv| (0.0..=1.0).contains(uv))
        );
    }

    let mut broken = cube.clone();
    broken.vertices[3] = Vertex::new([f32::NAN, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0; 2]);
    assert_eq!(
        unwrap_lightmap_uvs(&broken, &UnwrapOptions::default()),
        None
    );
    let mut dangling = cube;
    dangling.indices[4] = u16::MAX;
    assert_eq!(
        unwrap_lightmap_uvs(&dangling, &UnwrapOptions::default()),
        None
    );

    // Nothing to bake is an empty result, not a white texture.
    let empty = bake_lightmaps(&dark_scene(), &quick);
    assert_eq!((empty.width(), empty.height()), (0, 0));
    assert_eq!(empty.to_texture(), None);
}

#[test]
fn a_crowded_atlas_lowers_the_density_to_the_first_that_fits() {
    let mut scene = dark_scene();
    let shapes = [
        BoxGeometry::cube(2.0),
        SphereGeometry::new(1.0, 24),
        Geometry::custom(crate::geometry::sphere_mesh(0.7, 12, 20)),
    ];
    for (i, shape) in shapes.into_iter().enumerate() {
        let transform = Transform::from_xyz(i as f32 * 3.0, 0.0, 0.0).with_scale(Vec3::new(
            1.0,
            1.5,
            0.5 + i as f32,
        ));
        scene.add_mesh(Mesh::new(shape, StandardMaterial::default()).with_transform(transform));
    }
    // This one keeps the UVs it came with, and still takes its share of the atlas.
    let source = PlaneGeometry::new(2.0, 2.0).to_mesh_data();
    let own_uvs = source.vertices.iter().map(|v| v.uv).collect();
    let authored = Geometry::custom(source.with_lightmap_uvs(own_uvs));
    let authored = scene.add_mesh(Mesh::new(authored, StandardMaterial::default()));

    let settings = BakeSettings::default()
        .with_texels_per_unit(100.0)
        .with_max_atlas_size(128);
    // The plain search: unwrap everything at each density until the squares fit.
    let (padding, side) = (settings.effective_padding(), settings.max_side());
    let mut tried = 0;
    let expected = settings.densities().find_map(|density| {
        tried += 1;
        let meshes: Vec<MeshData> = scene
            .meshes()
            .iter()
            .map(|entry| {
                let mesh = entry_mesh(entry);
                let options = UnwrapOptions::default()
                    .with_texels_per_unit(density)
                    .with_padding(padding)
                    .with_max_resolution(side - padding * 2)
                    .with_transform(scene.world_matrix(entry.node));
                if mesh.has_lightmap_uvs() {
                    MeshData::clone(&mesh)
                } else {
                    unwrap_lightmap_uvs(&mesh, &options).expect("unwraps").mesh
                }
            })
            .collect();
        let scales: Vec<f64> = meshes
            .iter()
            .zip(scene.meshes())
            .filter_map(|(mesh, entry)| receiver_scale(mesh, scene.world_matrix(entry.node)))
            .collect();
        pack_receivers(&scales, density, &settings).map(|_| meshes)
    });
    assert!(tried >= 5, "the atlas must be crowded: {tried} densities");
    let expected = expected.expect("fits at some density");

    let replaced = generate_lightmap_uvs(&mut scene, &settings);
    assert_eq!(replaced.len(), 3);
    assert!(!replaced.contains(&authored));
    for (entry, expected) in scene.meshes().iter().zip(&expected) {
        assert_eq!(*entry_mesh(entry), *expected);
    }
}
