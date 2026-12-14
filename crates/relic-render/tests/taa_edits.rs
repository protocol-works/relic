//! GPU tests that temporal anti-aliasing notices edits motion vectors do not carry: after one
//! edit to a converged view, [`relic_render::EffectComposer::taa_settling`] turns `true`, and
//! once it rests again the image matches a freshly converged render of the edited scene.
//!
//! Skips (passes) when no GPU adapter is available, e.g. on CI runners or in sandboxes.

mod taa_support;

use relic_core::glam::{Mat4, Quat, Vec2, Vec3};
use relic_core::{
    AmbientLight, BoxGeometry, DirectionalLight, EnvironmentConfig, EnvironmentMap, InstancedMesh,
    LineSegments, Mesh, NodeId, Points, PointsMaterial, RibbonCurve, Scene, Sprite,
    StandardMaterial, Texture2D, TextureId,
};
use relic_render::TaaConfig;
use taa_support::*;

/// Mean and largest luma difference allowed between the image at rest and a fresh render. The
/// pass after a change replays a fresh one, so the two match up to GPU float noise.
const NOISE_MEAN: f32 = 0.001;
const NOISE_MAX: f32 = 0.02;

/// A lit, textured slab behind thin emissive wires, a glass pane, and a few instanced bars,
/// under image-based lighting.
struct Studio {
    scene: Scene,
    slab: NodeId,
    glass: NodeId,
    bars: NodeId,
    checker: TextureId,
    grid: TextureId,
}

fn studio() -> Studio {
    let mut scene = Scene::new()
        .with_background(0x000000)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.3))
        .with_directional_light(DirectionalLight::new(Vec3::new(0.3, 0.5, 1.0), 1.5));
    scene.environment = Some(EnvironmentConfig::new(EnvironmentMap::studio_softbox(
        64, 32,
    )));
    let checker = scene.add_texture(Texture2D::checkerboard(64, 8, 0xe0e0e0, 0x202020));
    let grid = scene.add_texture(Texture2D::uv_grid(64, 4, 2, 0xff4020, 0x103060));
    let slab = scene.add_mesh(
        Mesh::new(
            BoxGeometry::new(3.0, 2.0, 0.05),
            StandardMaterial::from_hex(0xffffff).with_albedo_map(checker),
        )
        .with_xyz(0.0, 0.0, -0.4),
    );
    let wire = StandardMaterial::emissive_hex(0xffffff, 0.3);
    for i in 0..5 {
        scene.add_mesh(
            Mesh::new(BoxGeometry::new(0.01, 2.0, 0.02), wire)
                .with_xyz(-1.2 + i as f32 * 0.6, 0.0, 0.0)
                .with_rotation(Quat::from_rotation_z(0.07 + i as f32 * 0.04)),
        );
    }
    let glass = scene.add_mesh(
        Mesh::new(
            BoxGeometry::new(0.8, 0.8, 0.05),
            StandardMaterial::from_hex(0x40a0ff).transparent(0.5),
        )
        .with_xyz(-0.6, 0.3, 0.3),
    );
    let bars = scene.add_instanced_mesh(bars_at(0.6));
    Studio {
        scene,
        slab,
        glass,
        bars,
        checker,
        grid,
    }
}

/// Four instanced bars around `x`.
fn bars_at(x: f32) -> InstancedMesh {
    let mut bars = InstancedMesh::new(
        BoxGeometry::new(0.1, 0.6, 0.1),
        StandardMaterial::from_hex(0xffc040),
        4,
    );
    for i in 0..4 {
        let at = Vec3::new(x + i as f32 * 0.2, -0.5, 0.2);
        bars.set_matrix_at(i, Mat4::from_translation(at));
    }
    bars
}

/// What one edit did to a converged view.
struct Edited {
    /// [`relic_render::EffectComposer::taa_settling`] after the frame with the edit.
    settling: bool,
    /// The image once TAA rests again.
    at_rest: Frame,
    /// A freshly converged render of the edited scene.
    fresh: Frame,
}

fn converge_edit_and_rest(
    gpu: &relic_render::GpuContext,
    studio: &mut Studio,
    edit: impl FnOnce(&mut Studio),
) -> Edited {
    let cam = camera();
    let config = taa().with_taa(TaaConfig::new().with_samples(8));
    let mut rig = Rig::new(gpu, W, H, 1);
    rig.converge(&studio.scene, &cam, config);
    assert!(!rig.composer.taa_settling(), "converged before the edit");
    edit(studio);
    rig.render(&studio.scene, &cam, config);
    let settling = rig.composer.taa_settling();
    let (at_rest, _) = rig.converge(&studio.scene, &cam, config);
    let (fresh, _) = Rig::new(gpu, W, H, 1).converge(&studio.scene, &cam, config);
    Edited {
        settling,
        at_rest,
        fresh,
    }
}

/// Asserts that `edit` is noticed and leaves no trace of the scene before it.
fn assert_noticed(name: &str, edit: impl FnOnce(&mut Studio)) {
    assert_noticed_in(name, studio(), edit);
}

fn assert_noticed_in(name: &str, mut studio: Studio, edit: impl FnOnce(&mut Studio)) {
    let Some(gpu) = gpu() else { return };
    let edited = converge_edit_and_rest(&gpu, &mut studio, edit);
    let (mean, max) = (
        edited.at_rest.error(&edited.fresh),
        edited.at_rest.max_error(&edited.fresh),
    );
    eprintln!(
        "{name}: settling {}, mean {mean:.5}, max {max:.4}",
        edited.settling
    );
    assert!(edited.settling, "{name}: the edit reopens accumulation");
    assert!(mean < NOISE_MEAN, "{name}: mean error {mean} at rest");
    assert!(max < NOISE_MAX, "{name}: largest error {max} at rest");
}

#[test]
fn an_unedited_scene_rests_at_the_freshly_converged_image() {
    let Some(gpu) = gpu() else { return };
    let mut studio = studio();
    let edited = converge_edit_and_rest(&gpu, &mut studio, |_| {});
    let (mean, max) = (
        edited.at_rest.error(&edited.fresh),
        edited.at_rest.max_error(&edited.fresh),
    );
    eprintln!("baseline: mean {mean:.5}, max {max:.4}");
    assert!(
        !edited.settling,
        "a redraw with nothing changed stays at rest"
    );
    assert!(
        mean < NOISE_MEAN && max < NOISE_MAX,
        "baseline {mean} / {max}"
    );
}

#[test]
fn a_replaced_texture_is_noticed() {
    assert_noticed("replace_texture", |s| {
        s.scene.replace_texture(
            s.checker,
            Texture2D::checkerboard(64, 3, 0xff2020, 0x2020ff),
        );
    });
}

#[test]
fn a_swapped_albedo_map_is_noticed() {
    assert_noticed("albedo swap", |s| {
        if let Some(entry) = s.scene.mesh_mut(s.slab) {
            entry.material.albedo_map = Some(s.grid);
        }
    });
}

#[test]
fn a_swapped_environment_is_noticed() {
    assert_noticed("environment swap", |s| {
        let sky = EnvironmentMap::sunset_sky(64, 32, Vec3::new(0.2, 0.3, 1.0));
        s.scene.environment = Some(EnvironmentConfig::new(sky));
    });
}

#[test]
fn an_environment_intensity_change_is_noticed() {
    assert_noticed("environment intensity", |s| {
        if let Some(env) = &mut s.scene.environment {
            env.intensity *= 3.0;
        }
    });
}

#[test]
fn an_added_instanced_mesh_is_noticed() {
    assert_noticed("instanced added", |s| {
        s.scene.add_instanced_mesh(bars_at(-1.4));
    });
}

#[test]
fn a_removed_instanced_mesh_is_noticed() {
    assert_noticed("instanced removed", |s| {
        s.scene.remove_node(s.bars);
    });
}

#[test]
fn a_moved_transparent_mesh_is_noticed() {
    assert_noticed("transparent moved", |s| {
        if let Some(transform) = s.scene.transform_mut(s.glass) {
            transform.position.x += 0.5;
        }
    });
}

#[test]
fn a_recoloured_transparent_mesh_is_noticed() {
    assert_noticed("transparent colour", |s| {
        if let Some(entry) = s.scene.mesh_mut(s.glass) {
            entry.material.color = [1.0, 0.2, 0.1];
        }
    });
}

#[test]
fn hiding_a_textured_slab_leaves_none_of_it_behind() {
    // The slab starts in front of the wires. Once it is hidden, every frame of the pass that
    // follows must replace it: a 4σ still clip around wires thinner than a pixel would keep a
    // share of its texture.
    let mut front = studio();
    if let Some(transform) = front.scene.transform_mut(front.slab) {
        transform.position.z = 0.4;
    }
    assert_noticed_in("slab hidden", front, |s| {
        s.scene.set_visible(s.slab, false);
    });
}

/// Adds a sprite, line segments, points and a ribbon, returning the sprite.
fn add_primitives(scene: &mut Scene) -> NodeId {
    let sprite = scene
        .add_sprite(Sprite::new(Vec2::splat(0.3), [1.0, 0.8, 0.2, 0.8]).with_xyz(1.0, 0.6, 0.5));
    let lines = [[Vec3::new(-1.5, -0.9, 0.3), Vec3::new(1.5, -0.7, 0.3)]];
    scene.add_lines(LineSegments::new(&lines, [0.2, 1.0, 0.4, 1.0]));
    let cloud = (0..16)
        .map(|i| Vec3::new(-1.4 + i as f32 * 0.18, 0.8, 0.2))
        .collect();
    scene.add_points(Points::new(
        cloud,
        PointsMaterial::new([1.0, 1.0, 1.0], 0.04),
    ));
    scene.add_ribbon(RibbonCurve::bezier(
        Vec3::new(-1.5, -0.3, 0.4),
        Vec3::new(0.0, 0.6, 0.4),
        Vec3::new(1.5, -0.3, 0.4),
        0.05,
        [0.6, 0.3, 1.0],
        1.0,
        24,
    ));
    sprite
}

#[test]
fn sprites_lines_points_and_ribbons_rest_and_their_edits_are_noticed() {
    let Some(gpu) = gpu() else { return };
    // Converging at all shows their signature does not depend on the jitter.
    let mut with_primitives = studio();
    let sprite = add_primitives(&mut with_primitives.scene);
    let edited = converge_edit_and_rest(&gpu, &mut with_primitives, |_| {});
    assert!(
        !edited.settling,
        "a redraw with nothing changed stays at rest"
    );
    let mut with_primitives = studio();
    add_primitives(&mut with_primitives.scene);
    assert_noticed_in("sprite moved", with_primitives, |s| {
        if let Some(transform) = s.scene.transform_mut(sprite) {
            transform.position.x -= 0.6;
        }
    });
}

#[test]
fn an_explicit_note_covers_what_the_renderer_cannot_see() {
    let Some(gpu) = gpu() else { return };
    let studio = studio();
    let cam = camera();
    let config = taa().with_taa(TaaConfig::new().with_samples(8));
    let mut rig = Rig::new(&gpu, W, H, 1);
    rig.converge(&studio.scene, &cam, config);
    // Custom draws changed, say: the app says so, and TAA wants frames again at once.
    rig.composer.note_taa_content_changed();
    assert!(
        rig.composer.taa_settling(),
        "settling before the next frame"
    );
    let (_, frames) = rig.converge(&studio.scene, &cam, config);
    assert_eq!(
        frames,
        1 + 1 + 8,
        "the noted frame, one quiet frame, one pass"
    );
    assert!(!rig.composer.taa_settling());
}
