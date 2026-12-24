//! GPU tests that temporal anti-aliasing notices edits motion vectors do not carry: after one
//! edit to a converged view, [`relic_render::EffectComposer::taa_settling`] turns `true`, and
//! once it rests again the image matches a freshly converged render of the edited scene. Every
//! edit is checked at full resolution and again upscaled from half resolution
//! ([`TaaConfig::upscale`]).
//!
//! Skips (passes) when no GPU adapter is available, e.g. on CI runners or in sandboxes.

mod taa_support;

use relic_core::glam::{Mat4, Quat, Vec2, Vec3};
use relic_core::{
    AmbientLight, BoxGeometry, Camera, DetailMap, DirectionalLight, EnvironmentConfig,
    EnvironmentMap, Geometry, InstancedMesh, Lightmap, LightmapFilter, LineSegments, Mesh, NodeId,
    Parallax, PerspectiveCamera, Points, PointsMaterial, Reflector, RibbonCurve, Scene,
    SphereGeometry, Sprite, StandardMaterial, Texture2D, TextureId, Water, WaterSurface,
    plane_mesh,
};
use relic_render::{
    BokehConfig, GpuContext, MAX_TAA_SAMPLES, PostProcessConfig, TaaConfig, ViewportPool,
};
use taa_support::*;

/// Mean and largest luma difference allowed between the image at rest and a fresh render. The
/// pass after a change replays a fresh one, so the two match up to GPU float noise.
const NOISE_MEAN: f32 = 0.001;
const NOISE_MAX: f32 = 0.02;

/// A scene, the camera and post settings it is drawn with, and its named nodes and textures.
#[derive(Clone)]
struct Studio {
    scene: Scene,
    camera: Camera,
    config: PostProcessConfig,
    /// Render scale the scene is upscaled from (`1.0`: no upscaling).
    scale: f32,
    slab: NodeId,
    glass: NodeId,
    bars: NodeId,
    /// A lightmapped quad.
    baked: NodeId,
    checker: TextureId,
    grid: TextureId,
}

fn config() -> PostProcessConfig {
    taa().with_taa(TaaConfig::new().with_samples(8))
}

/// A lit, textured slab behind thin emissive wires, a glass pane, a few instanced bars and a
/// lightmapped quad, under image-based lighting.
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
    // Four big texels of red and blue light, so their filtering shows.
    let light = scene.add_texture(Texture2D::from_rgba8(
        2,
        2,
        vec![
            255, 40, 40, 255, 40, 40, 255, 255, 40, 40, 255, 255, 255, 40, 40, 255,
        ],
    ));
    let quad = plane_mesh(0.8, 0.8).with_lightmap_uvs(vec![
        [0.0, 0.0],
        [1.0, 0.0],
        [0.0, 1.0],
        [1.0, 1.0],
    ]);
    let baked = scene.add_mesh(
        Mesh::new(Geometry::custom(quad), StandardMaterial::from_hex(0xffffff))
            .with_lightmap(Lightmap::new(light))
            .with_xyz(1.1, -0.5, 0.3)
            .with_rotation(Quat::from_rotation_x(std::f32::consts::FRAC_PI_2)),
    );
    Studio {
        scene,
        camera: camera(),
        config: config(),
        scale: 1.0,
        slab,
        glass,
        bars,
        baked,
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

impl Edited {
    fn errors(&self) -> (f32, f32) {
        (
            self.at_rest.error(&self.fresh),
            self.at_rest.max_error(&self.fresh),
        )
    }
}

impl Studio {
    /// The studio upscaled from `scale` of the output resolution.
    fn upscaled(mut self, scale: f32) -> Self {
        self.scale = scale;
        self.config.taa = self.config.taa.with_upscaling(true);
        self
    }

    /// A rig that draws the studio at its render scale.
    fn rig<'a>(&self, gpu: &'a relic_render::GpuContext) -> Rig<'a> {
        let mut rig = Rig::new(gpu, W, H, 1);
        rig.composer.set_render_scale(self.scale);
        rig
    }
}

/// Converges `studio`, renders one frame after `edit`, converges again, and renders the edited
/// studio fresh.
fn converge_edit_and_rest(
    gpu: &relic_render::GpuContext,
    studio: &mut Studio,
    edit: impl FnOnce(&mut Studio),
) -> Edited {
    let mut rig = studio.rig(gpu);
    rig.converge(&studio.scene, &studio.camera, studio.config);
    assert!(!rig.composer.taa_settling(), "converged before the edit");
    edit(studio);
    rig.render(&studio.scene, &studio.camera, studio.config);
    let settling = rig.composer.taa_settling();
    let (at_rest, _) = rig.converge(&studio.scene, &studio.camera, studio.config);
    let (fresh, _) = studio
        .rig(gpu)
        .converge(&studio.scene, &studio.camera, studio.config);
    Edited {
        settling,
        at_rest,
        fresh,
    }
}

/// Asserts that `edit` is noticed and leaves no trace of the scene before it.
fn assert_noticed(name: &str, edit: impl Fn(&mut Studio)) {
    assert_noticed_in(name, studio(), edit);
}

/// [`assert_noticed`] in `studio`, at full resolution and upscaled from half of it.
fn assert_noticed_in(name: &str, studio: Studio, edit: impl Fn(&mut Studio)) {
    let Some(gpu) = gpu() else { return };
    for mut studio in [studio.clone(), studio.upscaled(0.5)] {
        let name = format!("{name} at scale {}", studio.scale);
        let edited = converge_edit_and_rest(&gpu, &mut studio, &edit);
        let (mean, max) = edited.errors();
        eprintln!(
            "{name}: settling {}, mean {mean:.5}, max {max:.4}",
            edited.settling
        );
        assert!(edited.settling, "{name}: the edit reopens accumulation");
        assert!(mean < NOISE_MEAN, "{name}: mean error {mean} at rest");
        assert!(max < NOISE_MAX, "{name}: largest error {max} at rest");
    }
}

#[test]
fn an_unedited_scene_rests_at_the_freshly_converged_image() {
    let Some(gpu) = gpu() else { return };
    for mut studio in [studio(), studio().upscaled(0.5)] {
        let edited = converge_edit_and_rest(&gpu, &mut studio, |_| {});
        let (mean, max) = edited.errors();
        eprintln!("baseline at {}: mean {mean:.5}, max {max:.4}", studio.scale);
        assert!(
            !edited.settling,
            "a redraw with nothing changed stays at rest"
        );
        assert!(
            mean < NOISE_MEAN && max < NOISE_MAX,
            "baseline {mean} / {max}"
        );
    }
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

/// A released texture that no renderer kept is drawn as a checkerboard until it is given back, as the
/// same revision.
#[test]
fn a_missing_texture_that_comes_back_is_noticed() {
    let mut missing = studio();
    let whole = missing.scene.textures()[missing.checker.index()].clone();
    let mut released = whole.clone();
    released.release_pixels();
    missing.scene.replace_texture(missing.checker, released);
    assert_noticed_in("texture given back", missing, |s| {
        s.scene.replace_texture(s.checker, whole.clone());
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

/// Upserts keyed line segments and points, as a UI sync restating the scene each redraw does.
fn upsert_primitives(scene: &mut Scene) {
    let lines = [[Vec3::new(-1.5, -0.9, 0.3), Vec3::new(1.5, -0.7, 0.3)]];
    scene.upsert_lines("rail", LineSegments::new(&lines, [0.2, 1.0, 0.4, 1.0]));
    let cloud = (0..16)
        .map(|i| Vec3::new(-1.4 + i as f32 * 0.18, 0.8, 0.2))
        .collect();
    scene.upsert_points(
        "stars",
        Points::new(cloud, PointsMaterial::new([1.0, 1.0, 1.0], 0.04)),
    );
}

#[test]
fn re_upserting_identical_lines_and_points_keeps_a_converged_view_at_rest() {
    let Some(gpu) = gpu() else { return };
    let mut studio = studio();
    upsert_primitives(&mut studio.scene);
    let mut rig = Rig::new(&gpu, W, H, 1);
    let (converged, _) = rig.converge(&studio.scene, &studio.camera, studio.config);
    upsert_primitives(&mut studio.scene);
    let redrawn = rig.render(&studio.scene, &studio.camera, studio.config);
    assert!(
        !rig.composer.taa_settling(),
        "restating unchanged primitives is not an edit"
    );
    let shift = converged.max_error(&redrawn);
    assert!(shift == 0.0, "the converged image moved by {shift}");
    assert_noticed_in("lines re-upserted elsewhere", studio, |s| {
        let lines = [[Vec3::new(-1.5, 0.9, 0.3), Vec3::new(1.5, 0.7, 0.3)]];
        s.scene
            .upsert_lines("rail", LineSegments::new(&lines, [0.2, 1.0, 0.4, 1.0]));
    });
}

#[test]
fn an_explicit_note_covers_what_the_renderer_cannot_see() {
    let Some(gpu) = gpu() else { return };
    let studio = studio();
    let (cam, config) = (studio.camera, studio.config);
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

#[test]
fn a_material_roughness_edit_is_noticed() {
    assert_noticed("roughness", |s| {
        if let Some(material) = s.scene.material_mut(s.slab) {
            material.roughness = 0.05;
            material.metallic = 1.0;
        }
    });
}

#[test]
fn a_detail_map_edit_is_noticed() {
    assert_noticed("detail map added", |s| {
        if let Some(material) = s.scene.material_mut(s.slab) {
            material.detail_map = Some(DetailMap::new(s.grid).with_uv_scale(6.0, 6.0));
        }
    });
}

#[test]
fn a_parallax_scale_edit_is_noticed() {
    let mut studio = studio();
    let flat = Texture2D::checkerboard(64, 8, 0x8080ff, 0x8080ff);
    let height = Texture2D::checkerboard(64, 8, 0xffffff, 0x000000);
    let Some(bumpy) = flat.with_height_in_alpha(&height) else {
        panic!("same size");
    };
    let normal = studio.scene.add_texture(bumpy);
    if let Some(material) = studio.scene.material_mut(studio.slab) {
        material.normal_map = Some(normal);
        material.parallax = Some(Parallax::new(0.02));
    }
    assert_noticed_in("parallax scale", studio, |s| {
        if let Some(material) = s.scene.material_mut(s.slab) {
            material.parallax = Some(Parallax::new(0.08));
        }
    });
}

#[test]
fn a_lightmap_intensity_edit_is_noticed() {
    assert_noticed("lightmap intensity", |s| {
        if let Some(entry) = s.scene.mesh_mut(s.baked)
            && let Some(lightmap) = &mut entry.lightmap
        {
            lightmap.intensity *= 4.0;
        }
    });
}

#[test]
fn a_lightmap_filter_edit_is_noticed() {
    assert_noticed("lightmap filter", |s| {
        if let Some(entry) = s.scene.mesh_mut(s.baked)
            && let Some(lightmap) = &mut entry.lightmap
        {
            lightmap.filter = LightmapFilter::Bicubic;
        }
    });
}

#[test]
fn an_ambient_occlusion_setting_before_the_resolve_is_noticed() {
    let mut occluded = studio();
    occluded.config.ssao = PostProcessConfig::new().ssao;
    occluded.config.ssao.intensity = 0.2;
    assert_noticed_in("ssao intensity", occluded, |s| {
        s.config.ssao.intensity = 2.0;
    });
}

#[test]
fn a_depth_of_field_focus_change_is_noticed() {
    let mut focused = studio();
    let bokeh = BokehConfig::new()
        .with_focus_distance(4.0)
        .with_aperture_fstop(1.4);
    focused.config = focused.config.with_bokeh(bokeh);
    assert_noticed_in("focus distance", focused, |s| {
        s.config.bokeh.focus_distance = 1.0;
    });
}

#[test]
fn a_settings_change_after_the_resolve_is_not_a_content_change() {
    let Some(gpu) = gpu() else { return };
    let mut studio = studio();
    let edited = converge_edit_and_rest(&gpu, &mut studio, |s| {
        s.config.exposure *= 2.0;
    });
    assert!(!edited.settling, "exposure applies to the resolved image");
    let (mean, max) = edited.errors();
    assert!(mean < NOISE_MEAN && max < NOISE_MAX, "{mean} / {max}");
}

/// A floor mirror and a pool of water seen from above, with a glowing ball over the camera's
/// view: it shows only in the mirror and casts no shadow.
fn pond() -> (Studio, NodeId, NodeId, NodeId) {
    let mut studio = studio();
    let mut scene = Scene::new()
        .with_background(0x101820)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.4));
    let mirror = scene.add_reflector(
        Reflector::new(3.0, 6.0)
            .with_position(Vec3::new(-1.6, -1.0, -1.0))
            .with_reflectivity(0.9),
    );
    let water = scene.add_water(
        Water::new(3.0, 6.0)
            .with_position(Vec3::new(1.6, -1.0, -1.0))
            .with_surface(WaterSurface::lake()),
    );
    let ball = scene.add_mesh(
        Mesh::new(
            SphereGeometry::new(0.4, 24),
            StandardMaterial::emissive_hex(0xffa040, 2.0),
        )
        .with_cast_shadow(false)
        .with_xyz(-1.6, 1.6, -3.0),
    );
    studio.scene = scene;
    studio.camera = PerspectiveCamera::new(0.7, W as f32 / H as f32, 0.1, 30.0)
        .look_at(Vec3::new(0.0, 0.2, 3.0), Vec3::new(0.0, -0.6, 0.0))
        .into_camera();
    (studio, mirror, water, ball)
}

#[test]
fn the_ball_is_seen_only_in_the_mirror() {
    let Some(gpu) = gpu() else { return };
    let (with_ball, _, _, ball) = pond();
    let (mut without, ..) = pond();
    without.scene.set_visible(ball, false);
    let frame = |s: &Studio| Rig::new(&gpu, W, H, 1).render(&s.scene, &s.camera, s.config);
    let (a, b) = (frame(&with_ball), frame(&without));
    // Only the reflection differs, low in the frame.
    let top = (0..W)
        .map(|x| (a.luma(x, 2) - b.luma(x, 2)).abs())
        .fold(0.0, f32::max);
    assert!(a.max_error(&b) > 0.1, "the ball shows in the mirror");
    assert!(top < 1e-4, "but not directly");
}

#[test]
fn a_mirror_tint_edit_is_noticed() {
    let (pond, mirror, ..) = pond();
    assert_noticed_in("mirror tint", pond, move |s| {
        if let Some(entry) = s.scene.reflector_mut(mirror) {
            entry.color = [0.4, 1.0, 0.4];
            entry.reflectivity = 0.5;
        }
    });
}

#[test]
fn an_object_seen_only_in_a_mirror_moving_is_noticed() {
    let (pond, _, _, ball) = pond();
    assert_noticed_in("mirrored ball moved", pond, move |s| {
        if let Some(transform) = s.scene.transform_mut(ball) {
            transform.position.x += 0.6;
        }
    });
}

#[test]
fn a_water_surface_colour_edit_is_noticed() {
    let (pond, _, water, _) = pond();
    assert_noticed_in("water colour", pond, move |s| {
        if let Some(entry) = s.scene.water_mut(water) {
            entry.surface.shallow_color = [0.8, 0.2, 0.1];
            entry.surface.deep_color = [0.3, 0.0, 0.1];
        }
    });
}

#[test]
fn a_field_of_view_change_is_motion_and_settles() {
    let Some(gpu) = gpu() else { return };
    let mut studio = studio();
    let edited = converge_edit_and_rest(&gpu, &mut studio, |s| {
        s.camera = PerspectiveCamera::new(0.6, W as f32 / H as f32, 0.1, 30.0)
            .look_at(Vec3::new(0.0, 0.0, 4.0), Vec3::ZERO)
            .into_camera();
    });
    let (mean, max) = edited.errors();
    eprintln!(
        "fov: settling {}, mean {mean:.5}, max {max:.4}",
        edited.settling
    );
    assert!(edited.settling, "a zoom reopens accumulation");
    // As after any camera motion, the history is reprojected rather than dropped, so part of it
    // stays at rest (a 0.06-unit pan leaves a mean of about 0.004 here).
    assert!(mean < 0.008, "mean error {mean} at rest");
}

#[test]
fn an_edit_made_while_the_camera_moves_is_cleaned_up_at_rest() {
    let Some(gpu) = gpu() else { return };
    let nudge = |studio: &mut Studio, recolour: bool| {
        let mut rig = Rig::new(&gpu, W, H, 1);
        rig.converge(&studio.scene, &studio.camera, studio.config);
        for step in 1..=3 {
            studio.camera = PerspectiveCamera::new(0.7, W as f32 / H as f32, 0.1, 30.0)
                .look_at(Vec3::new(step as f32 * 0.02, 0.0, 4.0), Vec3::ZERO)
                .into_camera();
            if recolour
                && step == 2
                && let Some(material) = studio.scene.material_mut(studio.slab)
            {
                material.color = [1.0, 0.3, 0.1];
            }
            rig.render(&studio.scene, &studio.camera, studio.config);
        }
        let (at_rest, _) = rig.converge(&studio.scene, &studio.camera, studio.config);
        let (fresh, _) =
            Rig::new(&gpu, W, H, 1).converge(&studio.scene, &studio.camera, studio.config);
        (at_rest.error(&fresh), at_rest.max_error(&fresh))
    };
    let (mean, max) = nudge(&mut studio(), true);
    let moved_only = nudge(&mut studio(), false);
    eprintln!("edit while moving: mean {mean:.5}, max {max:.4}; moved only {moved_only:?}");
    assert!(
        mean < NOISE_MEAN && max < NOISE_MAX,
        "the edit is gone at rest"
    );
}

/// Draws `slot` of `pool` once, then settles it for a capture as a headless host does.
fn draw_and_settle(pool: &mut ViewportPool, gpu: &GpuContext, s: &Studio) -> u32 {
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let mut encoder = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    pool.encode_slot(
        1,
        &gpu.device,
        &gpu.queue,
        &mut encoder,
        &s.scene,
        &s.camera,
        (W, H),
        format,
    );
    gpu.queue.submit([encoder.finish()]);
    1 + pool.settle_slot_taa(
        1,
        &gpu.device,
        &gpu.queue,
        &s.scene,
        &s.camera,
        (W, H),
        format,
    )
}

fn slot_frame(pool: &ViewportPool, gpu: &GpuContext) -> Frame {
    let target = pool
        .viewport(1)
        .and_then(|v| v.target())
        .expect("slot target");
    let rgba = target.read_rgba(&gpu.device, &gpu.queue).expect("readback");
    Frame::from_rgba(W, &rgba)
}

#[test]
fn a_capture_after_an_edit_converges_with_the_longest_sequence() {
    capture_after_an_edit(TaaConfig::new().with_samples(MAX_TAA_SAMPLES), 1.0);
}

/// Upscaling from half the size lengthens the default sequence to the same longest one.
#[test]
fn an_upscaled_capture_after_an_edit_converges_with_the_longest_sequence() {
    let taa = TaaConfig::new().with_upscaling(true);
    assert_eq!(taa.sample_count_at(0.25), MAX_TAA_SAMPLES);
    capture_after_an_edit(taa, 0.5);
}

/// Settles a pool slot, moves the slab, settles it again for a capture and compares it with a
/// fresh capture.
fn capture_after_an_edit(taa_config: TaaConfig, scale: f32) {
    let Some(gpu) = gpu() else { return };
    let mut s = studio();
    s.config = taa().with_taa(taa_config);
    let mut pool = ViewportPool::new();
    pool.set_render_scale(scale);
    pool.set_default_post_processing(Some(s.config));
    draw_and_settle(&mut pool, &gpu, &s);
    assert!(!pool.slot_taa_settling(1), "converged before the edit");
    if let Some(transform) = s.scene.transform_mut(s.slab) {
        transform.position.x += 0.2;
    }
    let frames = draw_and_settle(&mut pool, &gpu, &s);
    eprintln!("frames after the edit: {frames}");
    assert!(!pool.slot_taa_settling(1), "converged after the edit");
    let shown = slot_frame(&pool, &gpu);
    let mut fresh = ViewportPool::new();
    fresh.set_render_scale(scale);
    fresh.set_default_post_processing(Some(s.config));
    draw_and_settle(&mut fresh, &gpu, &s);
    let reference = slot_frame(&fresh, &gpu);
    let (mean, max) = (shown.error(&reference), shown.max_error(&reference));
    assert!(
        mean < NOISE_MEAN && max < NOISE_MAX,
        "mean {mean}, max {max}"
    );
}
