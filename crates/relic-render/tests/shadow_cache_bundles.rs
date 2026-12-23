//! Regression tests for static shadow-atlas tile caching, opt-in amortized CSM cascade
//! scheduling, and [`wgpu::RenderBundle`] static opaque batch replay.

use std::sync::Arc;

use glam::Vec3;
use relic_core::{
    Aabb, AmbientLight, BoxGeometry, Camera, CylinderGeometry, DirectionalLight, GeometryVideo,
    GeometryVideoConfig, InstancedMesh, Lightmap, Mesh, MorphTarget, PerspectiveCamera,
    PlaneGeometry, Scene, Skeleton, SkinnedMesh, SphereGeometry, SpotLight, StandardMaterial,
    Texture2D, Transform, VatMesh, VatSource, pack_vat_position_texture,
};
use relic_render::{GpuContext, OffscreenTarget, Renderer, TargetFormats};

fn build_shadow_scene(caster_x: f32, spot_x: f32) -> Scene {
    let mut scene = Scene::new().with_directional_light(
        DirectionalLight::new(Vec3::new(0.4, 1.0, 0.3), 1.4)
            .with_cast_shadow(true)
            .with_shadow_extent(12.0),
    );
    scene.add_spot_light(
        SpotLight::new(
            Vec3::new(spot_x, 5.0, 0.0),
            Vec3::new(0.0, -1.0, 0.0),
            0xfff5e4,
            6.0,
            18.0,
            0.75,
        )
        .with_cast_shadow(true),
    );

    scene.add_mesh(
        Mesh::new(
            PlaneGeometry::new(24.0, 24.0),
            StandardMaterial::new([0.75, 0.75, 0.75], 0.0, 0.85),
        )
        .with_name("ground"),
    );

    scene.add_mesh(
        Mesh::new(
            BoxGeometry::new(1.4, 1.4, 1.4),
            StandardMaterial::new([0.8, 0.25, 0.2], 0.0, 0.5),
        )
        .with_name("caster")
        .with_position(Vec3::new(caster_x, 1.0, 0.0)),
    );

    scene.add_mesh(
        Mesh::new(
            CylinderGeometry::uniform(0.5, 2.4, 16),
            StandardMaterial::new([0.25, 0.55, 0.8], 0.0, 0.4),
        )
        .with_name("pillar")
        .with_position(Vec3::new(-3.0, 1.2, -1.5)),
    );

    scene
}

fn render_frame(
    gpu: &GpuContext,
    renderer: &mut Renderer,
    scene: &Scene,
    camera: &Camera,
    target: &OffscreenTarget,
) -> Vec<u8> {
    let mut enc = gpu.device.create_command_encoder(&Default::default());
    renderer.encode_into(&gpu.device, &gpu.queue, &mut enc, scene, camera, target);
    gpu.queue.submit([enc.finish()]);
    target
        .read_rgba(&gpu.device, &gpu.queue)
        .expect("offscreen readback succeeds")
}

#[test]
fn static_shadow_tiles_skip_rerender_and_invalidate_on_edits() {
    let Ok(gpu) = GpuContext::headless() else {
        return;
    };
    let (w, h) = (128, 128);
    let formats = TargetFormats {
        samples: 1,
        ..TargetFormats::default()
    };
    let target = OffscreenTarget::new(&gpu.device, w, h, formats);
    let camera = PerspectiveCamera::new(45.0_f32.to_radians(), 1.0, 0.1, 80.0)
        .look_at(Vec3::new(0.0, 8.0, 11.0), Vec3::new(0.0, 0.5, 0.0))
        .into_camera();

    let mut renderer = Renderer::new(&gpu.device, formats);
    assert!(renderer.shadow_caching());

    // Frame 1: cold atlas, both shadow tiles must render.
    let scene_a = build_shadow_scene(0.0, 2.0);
    let frame1 = render_frame(&gpu, &mut renderer, &scene_a, &camera, &target);
    let stats1 = renderer.stats();
    assert_eq!(stats1.shadow_tiles, 2);
    assert_eq!(stats1.cached_shadow_tiles, 0);

    // Frame 2: identical scene -> both shadow tiles served from cache, pixels bit-identical.
    let frame2 = render_frame(&gpu, &mut renderer, &scene_a, &camera, &target);
    let stats2 = renderer.stats();
    assert_eq!(stats2.shadow_tiles, 2);
    assert_eq!(stats2.cached_shadow_tiles, 2);
    assert!(
        stats2.draw_calls < stats1.draw_calls && stats2.triangles < stats1.triangles,
        "a tile that is not drawn again counts no draws"
    );
    assert_eq!(frame1, frame2, "cached shadow tiles must match frame 1");

    // Frame 3: move ONLY the spot light -> directional tile stays cached (1), spot tile redraws (1).
    let scene_spot_moved = build_shadow_scene(0.0, 3.2);
    let frame3 = render_frame(&gpu, &mut renderer, &scene_spot_moved, &camera, &target);
    let stats3 = renderer.stats();
    assert_eq!(stats3.shadow_tiles, 2);
    assert_eq!(
        stats3.cached_shadow_tiles, 1,
        "only the unchanged directional tile should stay cached when spot light moves"
    );

    // Verify partial tile clear + redraw matches an uncached full redraw pixel-for-pixel.
    let mut ref_renderer = Renderer::new(&gpu.device, formats);
    ref_renderer.set_shadow_caching(false);
    let ref_frame3 = render_frame(&gpu, &mut ref_renderer, &scene_spot_moved, &camera, &target);
    assert_eq!(
        frame3, ref_frame3,
        "partial LoadOp::Load shadow update must match full uncached redraw"
    );

    // Frame 4: move the caster -> both lights see the moved caster, so both tiles redraw.
    let scene_caster_moved = build_shadow_scene(1.8, 3.2);
    let frame4 = render_frame(&gpu, &mut renderer, &scene_caster_moved, &camera, &target);
    let stats4 = renderer.stats();
    assert_eq!(stats4.shadow_tiles, 2);
    assert_eq!(stats4.cached_shadow_tiles, 0);
    let ref_frame4 = render_frame(
        &gpu,
        &mut ref_renderer,
        &scene_caster_moved,
        &camera,
        &target,
    );
    assert_eq!(frame4, ref_frame4);

    // Frame 5: unchanged again -> both tiles hit cache.
    let _frame5 = render_frame(&gpu, &mut renderer, &scene_caster_moved, &camera, &target);
    assert_eq!(renderer.stats().cached_shadow_tiles, 2);
}

#[test]
fn a_viewer_who_turns_round_keeps_the_tile_of_a_spot_light() {
    let Ok(gpu) = GpuContext::headless() else {
        return;
    };
    let formats = TargetFormats {
        samples: 1,
        ..TargetFormats::default()
    };
    let target = OffscreenTarget::new(&gpu.device, 96, 96, formats);
    let mut scene = build_shadow_scene(0.0, 0.0);
    scene.directional_light.cast_shadow = false;
    // Many of one shape, so that some of them are in the picture and some are not.
    for i in 0..9 {
        let look = StandardMaterial::new([0.8, 0.25, 0.2], 0.0, 0.5);
        scene.add_mesh(
            Mesh::new(BoxGeometry::new(0.3, 0.3, 0.3), look).with_position(Vec3::new(
                (i % 3) as f32 * 1.5 - 1.5,
                0.6,
                (i / 3) as f32 * 1.5 - 1.5,
            )),
        );
    }
    // Cutouts with a lightmap: a caster out of view is drawn without the lightmap.
    let holes = scene.add_texture(Texture2D::from_rgba8(
        2,
        1,
        vec![255, 255, 255, 255, 255, 255, 255, 0],
    ));
    let light = scene.add_texture(Texture2D::solid_rgba8([90, 90, 90, 255], false));
    for (x, z) in [(1.9, 0.4), (-1.9, 0.4), (0.0, -1.9)] {
        let grate = StandardMaterial::new([0.6, 0.6, 0.6], 0.0, 0.5)
            .with_albedo_map(holes)
            .with_alpha_cutoff(0.5);
        scene.add_mesh(
            Mesh::new(BoxGeometry::new(0.5, 0.5, 0.5), grate)
                .with_position(Vec3::new(x, 1.3, z))
                .with_lightmap(Lightmap::new(light)),
        );
    }
    let looking_at = |x: f32, z: f32| {
        PerspectiveCamera::new(45.0_f32.to_radians(), 1.0, 0.1, 80.0)
            .look_at(Vec3::new(0.0, 1.6, 0.4), Vec3::new(x, 0.8, z))
            .into_camera()
    };
    let mut renderer = Renderer::new(&gpu.device, formats);
    let mut fresh = Renderer::new(&gpu.device, formats);
    fresh.set_shadow_caching(false);
    for (turn, (x, z)) in [(3.0, 0.0), (0.0, -3.0), (-3.0, 0.5), (0.5, 3.0)]
        .into_iter()
        .enumerate()
    {
        let camera = looking_at(x, z);
        let kept = render_frame(&gpu, &mut renderer, &scene, &camera, &target);
        let stats = renderer.stats();
        assert_eq!(stats.shadow_tiles, 1);
        assert_eq!(
            stats.cached_shadow_tiles,
            u32::from(turn > 0),
            "turn {turn}"
        );
        let drawn = render_frame(&gpu, &mut fresh, &scene, &camera, &target);
        assert_eq!(kept, drawn, "turn {turn}");
    }

    // A caster that is added while the viewer turns does change the tile.
    scene.add_mesh(
        Mesh::new(
            BoxGeometry::new(0.3, 0.3, 0.3),
            StandardMaterial::new([0.8, 0.25, 0.2], 0.0, 0.5),
        )
        .with_position(Vec3::new(1.0, 1.6, 0.9)),
    );
    let camera = looking_at(3.0, 0.0);
    let redrawn = render_frame(&gpu, &mut renderer, &scene, &camera, &target);
    assert_eq!(renderer.stats().cached_shadow_tiles, 0);
    let drawn = render_frame(&gpu, &mut fresh, &scene, &camera, &target);
    assert_eq!(redrawn, drawn);
}

#[test]
fn amortized_csm_cascades_cache_far_slices_deterministically() {
    let Ok(gpu) = GpuContext::headless() else {
        return;
    };
    let (w, h) = (96, 96);
    let formats = TargetFormats {
        samples: 1,
        ..TargetFormats::default()
    };
    let target = OffscreenTarget::new(&gpu.device, w, h, formats);

    let mut scene = Scene::new().with_directional_light(
        DirectionalLight::new(Vec3::new(0.45, 0.9, 0.35), 1.3)
            .with_csm(4, 60.0)
            .with_csm_far_cadence(4),
    );
    scene.add_mesh(
        Mesh::new(
            PlaneGeometry::new(120.0, 120.0),
            StandardMaterial::new([0.7, 0.7, 0.7], 0.0, 0.85),
        )
        .with_name("ground"),
    );
    for i in 0..8 {
        let z = -(i as f32) * 5.0;
        scene.add_mesh(
            Mesh::new(
                BoxGeometry::new(1.2, 3.0, 1.2),
                StandardMaterial::new([0.6, 0.5, 0.4], 0.0, 0.7),
            )
            .with_name(format!("pillar_{i}"))
            .with_position(Vec3::new((i as f32 - 3.5) * 2.0, 1.5, z)),
        );
    }

    let cam_at = |x: f32| {
        PerspectiveCamera::new(45.0_f32.to_radians(), 1.0, 0.2, 100.0)
            .look_at(Vec3::new(x, 6.0, 14.0), Vec3::new(x, 1.0, -10.0))
            .into_camera()
    };

    let mut r1 = Renderer::new(&gpu.device, formats);
    let mut r2 = Renderer::new(&gpu.device, formats);

    let mut saw_amortized_hit = false;
    let mut seq_r1 = Vec::new();
    let mut seq_r2 = Vec::new();
    let mut last_px1 = Vec::new();
    let mut last_px2 = Vec::new();

    for step in 0..6 {
        // Gentle lateral camera drift (< 5% of csm_max_distance).
        let cam = cam_at(step as f32 * 0.2);
        last_px1 = render_frame(&gpu, &mut r1, &scene, &cam, &target);
        last_px2 = render_frame(&gpu, &mut r2, &scene, &cam, &target);
        let s1 = r1.stats();
        let s2 = r2.stats();
        assert_eq!(s1.shadow_tiles, 4);
        assert_eq!(s1.cached_shadow_tiles, s2.cached_shadow_tiles);
        seq_r1.push(s1.cached_shadow_tiles);
        seq_r2.push(s2.cached_shadow_tiles);
        if step > 0 && s1.cached_shadow_tiles >= 2 {
            saw_amortized_hit = true;
        }
    }
    assert_eq!(seq_r1, seq_r2, "amortized schedule must be deterministic");
    assert_eq!(last_px1, last_px2, "deterministic replay must match pixels");
    assert!(
        saw_amortized_hit,
        "far CSM cascades 2-3 should reuse cached tiles on gentle camera drift (seq={seq_r1:?})"
    );

    // Large camera teleport must immediately refresh all 4 cascades.
    let teleport_cam = cam_at(40.0);
    let _ = render_frame(&gpu, &mut r1, &scene, &teleport_cam, &target);
    assert_eq!(
        r1.stats().cached_shadow_tiles,
        0,
        "camera teleport must immediately refresh all cascades"
    );
}

#[test]
fn render_bundle_replays_pixel_identically_and_invalidates_cleanly() {
    let Ok(gpu) = GpuContext::headless() else {
        return;
    };
    let (w, h) = (128, 128);
    let formats = TargetFormats {
        samples: 1,
        ..TargetFormats::default()
    };
    let target = OffscreenTarget::new(&gpu.device, w, h, formats);
    let camera = PerspectiveCamera::new(45.0_f32.to_radians(), 1.0, 0.1, 60.0)
        .look_at(Vec3::new(0.0, 5.5, 10.0), Vec3::new(0.0, 0.5, 0.0))
        .into_camera();

    let mut scene = build_shadow_scene(0.0, 2.0);
    let tex_id = scene.add_texture(Texture2D::from_rgba8(
        2,
        2,
        vec![
            220, 180, 120, 255, 60, 80, 110, 255, 60, 80, 110, 255, 220, 180, 120, 255,
        ],
    ));
    scene.add_mesh(
        Mesh::new(
            SphereGeometry::new(0.85, 16),
            StandardMaterial::new([1.0, 1.0, 1.0], 0.0, 0.5)
                .with_albedo_map(tex_id)
                .with_double_sided(true),
        )
        .with_name("textured_sphere")
        .with_position(Vec3::new(2.2, 1.0, 1.0)),
    );

    // Reference without RenderBundles.
    let mut direct_renderer = Renderer::new(&gpu.device, formats);
    direct_renderer.set_render_bundles(false);
    let ref_pixels = render_frame(&gpu, &mut direct_renderer, &scene, &camera, &target);
    assert_eq!(direct_renderer.stats().render_bundle_replays, 0);

    // Renderer with RenderBundles enabled (default).
    let mut bundle_renderer = Renderer::new(&gpu.device, formats);
    assert!(bundle_renderer.render_bundles());

    // Frame 1: observes signature (direct draw).
    let px1 = render_frame(&gpu, &mut bundle_renderer, &scene, &camera, &target);
    assert_eq!(bundle_renderer.stats().render_bundle_replays, 0);
    assert_eq!(px1, ref_pixels);

    // Frame 2: second consecutive identical signature -> builds & replays RenderBundle.
    let px2 = render_frame(&gpu, &mut bundle_renderer, &scene, &camera, &target);
    assert_eq!(bundle_renderer.stats().render_bundle_replays, 1);
    assert_eq!(
        px2, ref_pixels,
        "RenderBundle replay must be pixel-identical to direct recording"
    );

    // Frame 3: steady-state cached RenderBundle replay.
    let px3 = render_frame(&gpu, &mut bundle_renderer, &scene, &camera, &target);
    assert_eq!(bundle_renderer.stats().render_bundle_replays, 1);
    assert_eq!(px3, ref_pixels);

    // Mutate scene: add a new visible opaque mesh -> bundle invalidates cleanly!
    scene.add_mesh(
        Mesh::new(
            BoxGeometry::new(1.0, 1.0, 1.0),
            StandardMaterial::new([0.2, 0.85, 0.35], 0.0, 0.5),
        )
        .with_name("extra_box")
        .with_position(Vec3::new(-1.5, 1.2, 2.0)),
    );

    let ref_mutated = render_frame(&gpu, &mut direct_renderer, &scene, &camera, &target);
    let px4 = render_frame(&gpu, &mut bundle_renderer, &scene, &camera, &target);
    assert_eq!(
        bundle_renderer.stats().render_bundle_replays,
        0,
        "adding a mesh must invalidate the cached RenderBundle"
    );
    assert_eq!(px4, ref_mutated);

    // Next unchanged frame re-engages RenderBundle replay for the mutated scene.
    let px5 = render_frame(&gpu, &mut bundle_renderer, &scene, &camera, &target);
    assert_eq!(bundle_renderer.stats().render_bundle_replays, 1);
    assert_eq!(px5, ref_mutated);

    // Target format / MSAA change must also invalidate cleanly without validation errors.
    let msaa_formats = TargetFormats {
        samples: 4,
        ..TargetFormats::default()
    };
    let msaa_target = OffscreenTarget::new(&gpu.device, w, h, msaa_formats);
    let ref_msaa = render_frame(&gpu, &mut direct_renderer, &scene, &camera, &msaa_target);
    let px_msaa = render_frame(&gpu, &mut bundle_renderer, &scene, &camera, &msaa_target);
    assert_eq!(bundle_renderer.stats().render_bundle_replays, 0);
    assert_eq!(px_msaa, ref_msaa);
}

#[test]
fn retained_instanced_shadow_cache_hits_and_invalidates() {
    let Ok(gpu) = GpuContext::headless() else {
        return;
    };
    let (w, h) = (96, 96);
    let formats = TargetFormats {
        samples: 1,
        ..TargetFormats::default()
    };
    let target = OffscreenTarget::new(&gpu.device, w, h, formats);
    let camera = PerspectiveCamera::new(45.0_f32.to_radians(), 1.0, 0.1, 80.0)
        .look_at(Vec3::new(0.0, 9.0, 14.0), Vec3::ZERO)
        .into_camera();

    let mut scene = Scene::new().with_directional_light(
        DirectionalLight::new(Vec3::new(0.4, 1.0, 0.3), 1.4)
            .with_cast_shadow(true)
            .with_shadow_extent(14.0),
    );
    scene.add_mesh(
        Mesh::new(
            PlaneGeometry::new(28.0, 28.0),
            StandardMaterial::new([0.75, 0.75, 0.75], 0.0, 0.85),
        )
        .with_name("ground"),
    );

    let mut inst = InstancedMesh::new(
        BoxGeometry::new(0.5, 0.5, 0.5),
        StandardMaterial::new([0.8, 0.3, 0.25], 0.0, 0.5),
        64,
    );
    for i in 0..64 {
        let gx = (i % 8) as f32 - 3.5;
        let gz = (i / 8) as f32 - 3.5;
        inst.set_transform_at(
            i,
            Transform::from_translation(Vec3::new(gx * 1.4, 0.5, gz * 1.4)),
        );
    }
    let inst_node = scene.add_instanced_mesh(inst);

    let mut renderer = Renderer::new(&gpu.device, formats);
    let _ = render_frame(&gpu, &mut renderer, &scene, &camera, &target);
    assert_eq!(renderer.stats().shadow_tiles, 1);
    assert_eq!(renderer.stats().cached_shadow_tiles, 0);

    // Unchanged retained InstancedMesh hits shadow cache in O(1).
    let _ = render_frame(&gpu, &mut renderer, &scene, &camera, &target);
    assert_eq!(renderer.stats().cached_shadow_tiles, 1);

    // Mutate one instance -> version bumps -> shadow tile invalidates immediately!
    if let Some(entry) = scene.instanced_mesh_mut(inst_node) {
        entry.set_transform_at(
            0,
            Transform::from_xyz(0.0, 2.5, 0.0).with_uniform_scale(1.2),
        );
    }
    let _ = render_frame(&gpu, &mut renderer, &scene, &camera, &target);
    assert_eq!(renderer.stats().cached_shadow_tiles, 0);

    // Next unchanged frame caches again.
    let _ = render_frame(&gpu, &mut renderer, &scene, &camera, &target);
    assert_eq!(renderer.stats().cached_shadow_tiles, 1);
}

/// A floor under one shadow-casting spot light, to put a deforming caster over.
fn caster_stage() -> Scene {
    let mut scene = Scene::new().with_ambient_light(AmbientLight::new(0xffffff, 0.8));
    scene.add_mesh(Mesh::new(
        PlaneGeometry::new(16.0, 16.0),
        StandardMaterial::dielectric_hex(0xdddddd, 0.8),
    ));
    let above = Vec3::new(0.0, 8.0, 0.0);
    scene.add_spot_light(
        SpotLight::new(above, Vec3::NEG_Y, 0xffffff, 40.0, 30.0, 0.7).with_cast_shadow(true),
    );
    scene
}

/// Draws `frames` in turn with one renderer, each twice. The first draw has to show what a
/// renderer that draws nothing else shows, shadow included; the second finds its tile cached.
fn assert_each_frame_casts_its_own_shadow(label: &str, frames: &[&Scene]) {
    let Ok(gpu) = GpuContext::headless() else {
        return;
    };
    let formats = TargetFormats::default();
    let target = OffscreenTarget::new(&gpu.device, 160, 120, formats);
    let camera = PerspectiveCamera::new(0.9, target.aspect(), 0.1, 80.0)
        .look_at(Vec3::new(0.0, 5.0, 8.0), Vec3::ZERO)
        .into_camera();
    let mut renderer = Renderer::new(&gpu.device, formats);
    for (index, scene) in frames.iter().enumerate() {
        let got = render_frame(&gpu, &mut renderer, scene, &camera, &target);
        let mut fresh = Renderer::new(&gpu.device, formats);
        let want = render_frame(&gpu, &mut fresh, scene, &camera, &target);
        assert_eq!(fresh.stats().shadow_tiles, 1);
        let pixels = got.as_chunks::<4>().0.iter().zip(want.as_chunks::<4>().0);
        let wrong = pixels
            .filter(|(a, b)| (0..3).any(|c| a[c].abs_diff(b[c]) > 2))
            .count();
        assert_eq!(wrong, 0, "{label}, frame {index}: {wrong} pixels are wrong");

        let again = render_frame(&gpu, &mut renderer, scene, &camera, &target);
        assert!(
            again == got,
            "{label}, frame {index}: a still frame changed"
        );
        assert_eq!(renderer.stats().cached_shadow_tiles, 1, "{label}: at rest");
    }
}

/// A skinned box hovering at `x`, in its vertices and not by its node.
fn skinned_box(x: f32) -> SkinnedMesh {
    let mut mesh = BoxGeometry::cube(1.0).to_mesh_data();
    for vertex in &mut mesh.vertices {
        vertex.pos[0] += x;
        vertex.pos[1] += 1.5;
    }
    let vertex_count = mesh.vertices.len();
    SkinnedMesh::new(
        mesh,
        vec![[0; 4]; vertex_count],
        vec![[1.0, 0.0, 0.0, 0.0]; vertex_count],
        Skeleton::new(Vec::new(), Vec::new()),
        StandardMaterial::dielectric_hex(0xde4e6a, 0.4),
    )
}

/// Two scenes that share the node, triangle count and joints of a skinned mesh, not its shape.
#[test]
fn a_skinned_mesh_casts_the_shadow_of_the_scene_drawn() {
    let [left, right] = [-2.0, 2.0].map(|x| {
        let mut scene = caster_stage();
        scene.add_skinned_mesh(skinned_box(x));
        scene
    });
    assert_each_frame_casts_its_own_shadow("skinned, two scenes", &[&left, &right, &left]);
}

#[test]
fn the_shadow_of_a_skinned_mesh_follows_its_morph_weights() {
    let skinned = skinned_box(-2.0);
    let deltas = vec![[4.0, 0.0, 0.0]; skinned.base_mesh.vertices.len()];
    let slide = MorphTarget::new("slide", deltas);
    let mut scene = caster_stage();
    let node = scene.add_skinned_mesh(skinned.with_morph_targets(vec![slide], vec![0.1]));
    let before = scene.clone();
    assert!(scene.set_morph_weights(node, &[1.0]));
    assert_each_frame_casts_its_own_shadow("skinned, morphed", &[&before, &scene]);
}

/// Two scenes whose VAT sheets differ in nothing but the positions in their texture.
#[test]
fn a_vat_mesh_casts_the_shadow_of_the_scene_drawn() {
    let bounds = Aabb::new(Vec3::new(-4.0, 0.0, -2.0), Vec3::new(4.0, 2.0, 2.0));
    let [left, right] = [-2.0, 2.0].map(|x| {
        let mut scene = caster_stage();
        let corners = [(-0.7, -0.7), (0.7, -0.7), (-0.7, 0.7), (0.7, 0.7)]
            .map(|(dx, z)| Vec3::new(x + dx, 1.5, z));
        let positions = scene.add_texture(pack_vat_position_texture(2, 2, bounds, &corners));
        scene.add_vat_mesh(VatMesh::new(
            VatSource::from_texture(positions, 2, 2, bounds),
            StandardMaterial::dielectric_hex(0xde4e6a, 0.4),
        ));
        scene
    });
    assert_each_frame_casts_its_own_shadow("VAT, two scenes", &[&left, &right, &left]);
}

/// Each frame of a playing geometry video is decoded into the texture of the one before.
#[test]
fn the_shadow_of_a_geometry_video_moves_with_it() {
    let side = 8_u32;
    let sheet = |x: f32| -> Vec<Vec3> {
        (0..side * side)
            .map(|i| {
                let at = |step: u32| (step as f32 / 7.0 - 0.5) * 1.4;
                Vec3::new(x + at(i % side), 1.5, at(i / side))
            })
            .collect()
    };
    let slide: Vec<_> = (0..8_u8)
        .map(|step| sheet(-2.0 + 4.0 * f32::from(step) / 7.0))
        .collect();
    let video = GeometryVideo::encode(side, side, &slide, GeometryVideoConfig::new());
    let video = Arc::new(video.expect("encode the video"));
    let [start, middle, end] = [0.0, 0.4, 0.8].map(|share| {
        let mut scene = caster_stage();
        let source = VatSource::Video {
            video: Arc::clone(&video),
            time: video.duration() * share,
            frequency_cutoff: 1.0,
        };
        let paint = StandardMaterial::dielectric_hex(0xde4e6a, 0.4);
        scene.add_vat_mesh(VatMesh::new(source, paint));
        scene
    });
    let frames = [&start, &middle, &end, &start];
    assert_each_frame_casts_its_own_shadow("geometry video", &frames);
}

#[test]
fn dirty_aabb_invalidation_refreshes_only_overlapping_tiles_and_respects_cadence_override() {
    let Ok(gpu) = GpuContext::headless() else {
        return;
    };
    let (w, h) = (96, 96);
    let formats = TargetFormats {
        samples: 1,
        ..TargetFormats::default()
    };
    let target = OffscreenTarget::new(&gpu.device, w, h, formats);
    let camera = PerspectiveCamera::new(45.0_f32.to_radians(), 1.0, 0.1, 80.0)
        .look_at(Vec3::new(0.0, 8.0, 11.0), Vec3::new(0.0, 0.5, 0.0))
        .into_camera();

    // Two disjoint spot lights at x = -12 and x = +12 (plus directional shadow).
    let mut scene = build_shadow_scene(0.0, -12.0);
    scene.add_spot_light(
        SpotLight::new(
            Vec3::new(12.0, 5.0, 0.0),
            Vec3::new(0.0, -1.0, 0.0),
            0xfff5e4,
            6.0,
            10.0,
            0.45,
        )
        .with_cast_shadow(true),
    );

    let mut renderer = Renderer::new(&gpu.device, formats);
    let _ = render_frame(&gpu, &mut renderer, &scene, &camera, &target);
    assert_eq!(renderer.stats().shadow_tiles, 3);
    assert_eq!(renderer.stats().cached_shadow_tiles, 0);

    // Frame 2: all 3 tiles hit cache.
    let _ = render_frame(&gpu, &mut renderer, &scene, &camera, &target);
    assert_eq!(renderer.stats().cached_shadow_tiles, 3);

    // Dirty AABB far away from all lights invalidates 0 tiles.
    let far_invalidated = renderer.invalidate_shadow_region(Aabb::new(
        Vec3::new(500.0, 0.0, 500.0),
        Vec3::new(502.0, 2.0, 502.0),
    ));
    assert_eq!(far_invalidated, 0);
    let _ = render_frame(&gpu, &mut renderer, &scene, &camera, &target);
    assert_eq!(renderer.stats().cached_shadow_tiles, 3);

    // Dirty AABB under the right spot light (x = 12) invalidates only overlapping tiles (< 3).
    let right_invalidated = renderer.invalidate_shadow_region(Aabb::new(
        Vec3::new(11.5, 0.0, -0.5),
        Vec3::new(12.5, 2.0, 0.5),
    ));
    assert!(
        (1..=2).contains(&right_invalidated),
        "expected surgical invalidation of 1..=2 tiles, got {right_invalidated}"
    );
    let _ = render_frame(&gpu, &mut renderer, &scene, &camera, &target);
    assert_eq!(
        renderer.stats().cached_shadow_tiles,
        (3 - right_invalidated) as u32,
        "unaffected static tiles must remain cached after dirty-AABB invalidation"
    );

    // Renderer-level CSM far-cascade cadence override works even when light.csm_far_cadence == 1.
    let mut csm_scene = Scene::new().with_directional_light(
        DirectionalLight::new(Vec3::new(0.45, 0.9, 0.35), 1.3).with_csm(4, 60.0),
    );
    csm_scene.add_mesh(Mesh::new(
        PlaneGeometry::new(120.0, 120.0),
        StandardMaterial::new([0.7, 0.7, 0.7], 0.0, 0.85),
    ));
    let mut r_override = Renderer::new(&gpu.device, formats);
    r_override.set_csm_far_cascade_cadence(Some(4));
    assert_eq!(r_override.csm_far_cascade_cadence(), Some(4));
    let mut saw_hit = false;
    for step in 0..5 {
        let cam = PerspectiveCamera::new(45.0_f32.to_radians(), 1.0, 0.2, 100.0)
            .look_at(
                Vec3::new(step as f32 * 0.2, 6.0, 14.0),
                Vec3::new(step as f32 * 0.2, 1.0, -10.0),
            )
            .into_camera();
        let _ = render_frame(&gpu, &mut r_override, &csm_scene, &cam, &target);
        if step > 0 && r_override.stats().cached_shadow_tiles >= 2 {
            saw_hit = true;
        }
    }
    assert!(
        saw_hit,
        "renderer-level CSM far-cascade cadence override must amortize far cascades"
    );
}
