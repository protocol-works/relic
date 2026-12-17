//! GPU pixel-parity and batch-coalescing regression tests for automatic `LeanUntextured` and
//! `LeanTextured` `StandardMaterial` PBR shader permutations.

use relic_core::glam::{Mat4, Quat, Vec3};
use relic_core::{
    AmbientLight, AtmosphereConfig, BoxGeometry, DirectionalLight, Fog, HemisphereLight,
    InstancedMesh, Lightmap, Lod, Mesh, PerspectiveCamera, PlaneGeometry, PointLight,
    RectAreaLight, Scene, SphereGeometry, SpotLight, StandardMaterial, Texture2D, TorusGeometry,
};
use relic_render::{
    EffectComposer, GpuContext, OffscreenTarget, PostProcessConfig, Renderer, TargetFormats,
};

fn gpu() -> Option<GpuContext> {
    match GpuContext::headless() {
        Ok(ctx) => Some(ctx),
        Err(e) => {
            eprintln!("skipping GPU test: {e}");
            None
        }
    }
}

/// Builds an identical multi-light, textured + untextured PBR test scene, either using standard
/// `ior = 1.5` (which selects `LeanUntextured` / `LeanTextured`) or `ior = 1.5 + 1 ULP` (which
/// routes every draw through `Physical` while altering `F0 = 0.04` by `< 2e-8`).
fn build_parity_scene(force_physical: bool, use_atmosphere_ibl: bool, cast_shadows: bool) -> Scene {
    let ior = if force_physical {
        f32::from_bits(1.5_f32.to_bits() + 1)
    } else {
        1.5
    };
    let tag = |m: StandardMaterial| m.with_ior(ior);

    let mut scene = Scene::new()
        .with_background(0x0b0e14)
        .with_ambient_light(AmbientLight::new(0xdbe6ff, 0.25))
        .with_hemisphere_light(HemisphereLight::new(0x9ec5ff, 0x3b2f26, 0.35))
        .with_directional_light(
            DirectionalLight::new(Vec3::new(-0.55, -1.0, -0.45), 1.6)
                .with_cast_shadow(cast_shadows),
        )
        .with_fog(Fog::new(0x141a24, 6.0, 28.0))
        .with_box_bevel(0.14);

    if use_atmosphere_ibl {
        scene = scene.with_atmosphere(AtmosphereConfig::default());
    }

    let checker = scene.add_texture(Texture2D::checkerboard(32, 4, 0xe8b86d, 0x335c81));
    let normal_tex = scene.add_texture(Texture2D::normal_wave(32, 3.0, 0.65));
    let rough_tex = scene.add_texture(Texture2D::roughness_checker(32, 4, 0.16, 0.78));
    let ao_tex = scene.add_texture(Texture2D::roughness_checker(16, 2, 0.45, 1.0));
    let emissive_tex = scene.add_texture(Texture2D::checkerboard(16, 2, 0xffaa44, 0x102030));
    let lm_tex = scene.add_texture(Texture2D::checkerboard(16, 2, 0xffe4b5, 0x607898));
    let gobo_tex = scene.add_texture(Texture2D::checkerboard(16, 2, 0xffffff, 0x4488ff));

    let mut cutout_rgba = vec![0_u8; 16 * 16 * 4];
    for y in 0..16 {
        for x in 0..16 {
            let i = (y * 16 + x) * 4;
            let solid = ((x / 4) + (y / 4)) % 2 == 0;
            cutout_rgba[i..i + 4].copy_from_slice(&[220, 95, 70, if solid { 255 } else { 20 }]);
        }
    }
    let cutout_tex = scene.add_texture(Texture2D::from_rgba8(16, 16, cutout_rgba));

    // Additional lights covering spotlight + gobo, shadowed & clustered point lights, and LTC area.
    scene.add_spot_light(
        SpotLight::look_at(
            Vec3::new(3.2, 4.5, 3.0),
            Vec3::ZERO,
            0xfff0d4,
            2.4,
            18.0,
            0.55,
        )
        .with_cast_shadow(cast_shadows)
        .with_gobo(gobo_tex),
    );
    scene.add_point_light(PointLight::new(
        Vec3::new(-2.4, 2.0, 2.2),
        0x66b2ff,
        2.2,
        10.0,
    ));
    scene.add_point_light(PointLight::new(
        Vec3::new(1.8, 1.4, -1.6),
        0xff8855,
        1.8,
        9.0,
    ));
    scene.add_rect_area_light(RectAreaLight::new(
        Vec3::new(0.0, 2.8, 3.6),
        0xffeedd,
        2.0,
        2.5,
        1.4,
    ));

    // Ground plane (textured + normal + roughness + AO).
    scene.add_mesh(
        Mesh::new(
            PlaneGeometry::new(12.0, 12.0),
            tag(StandardMaterial::dielectric_hex(0xd8dde6, 0.5)
                .with_albedo_map(checker)
                .with_normal_map(normal_tex)
                .with_normal_scale(0.8)
                .with_roughness_map(rough_tex)
                .with_ao_map(ao_tex)
                .with_ao_intensity(0.75)),
        )
        .with_xyz(0.0, -1.0, 0.0),
    );

    // Untextured beveled gold cube + dielectric sphere + glowing torus (`LeanUntextured`).
    scene.add_mesh(
        Mesh::new(
            BoxGeometry::new(1.3, 1.3, 1.3),
            tag(StandardMaterial::gold()),
        )
        .with_xyz(-1.7, -0.2, 0.0)
        .with_rotation(Quat::from_euler(
            relic_core::glam::EulerRot::YXZ,
            0.5,
            0.3,
            0.1,
        )),
    );
    scene.add_mesh(
        Mesh::new(
            SphereGeometry::new(0.75, 28),
            tag(StandardMaterial::dielectric_hex(0xc84b31, 0.24)),
        )
        .with_xyz(0.0, -0.2, 0.2),
    );
    scene.add_mesh(
        Mesh::new(
            TorusGeometry::new(0.55, 0.2, 16, 32),
            tag(StandardMaterial::metal_hex(0x9bb8d3, 0.18).with_emissive(0.45)),
        )
        .with_xyz(1.7, -0.1, -0.2),
    );

    // Lightmapped + emissive-mapped box (`LeanTextured`).
    let lm_node = scene.add_mesh(
        Mesh::new(
            BoxGeometry::cube(0.95),
            tag(StandardMaterial::dielectric_hex(0xffffff, 0.6)
                .with_emissive_map(emissive_tex)
                .with_emissive(0.35)),
        )
        .with_xyz(-1.5, 0.6, -1.8),
    );
    if let Some(mut n) = scene.node_mut_by_id(lm_node) {
        n.set_lightmap(Some(Lightmap::new(lm_tex).with_intensity(1.1)));
    }

    // Alpha-cutout discard & alpha-to-coverage panels (`LeanTextured`).
    scene.add_mesh(
        Mesh::new(
            PlaneGeometry::new(1.1, 1.1),
            tag(StandardMaterial::default()
                .with_albedo_map(cutout_tex)
                .with_alpha_cutoff(0.5)
                .with_double_sided(true)),
        )
        .with_xyz(0.2, 0.7, -1.5)
        .with_rotation(Quat::from_rotation_x(1.35)),
    );
    scene.add_mesh(
        Mesh::new(
            PlaneGeometry::new(1.1, 1.1),
            tag(StandardMaterial::default()
                .with_albedo_map(cutout_tex)
                .with_alpha_cutoff(0.5)
                .with_alpha_to_coverage(true)
                .with_double_sided(true)),
        )
        .with_xyz(1.6, 0.7, -1.5)
        .with_rotation(Quat::from_rotation_x(1.35)),
    );

    // Cross-fading LOD (`OpaqueColorMode::Standard` dither path on `LeanUntextured`).
    scene.add_lod(
        Lod::new(tag(StandardMaterial::metal_hex(0xd4af37, 0.25)))
            .add_level(0.0, SphereGeometry::new(0.45, 20))
            .add_level(6.2, BoxGeometry::cube(0.8))
            .with_cross_fade(0.35)
            .with_xyz(-0.4, 0.85, 0.1),
    );

    // Instanced untextured row (`LeanUntextured` via direct or GPU-culled indirect path).
    let mut inst = InstancedMesh::new(
        BoxGeometry::cube(0.45),
        tag(StandardMaterial::dielectric_hex(0x5da271, 0.35)),
        4,
    );
    for i in 0..4 {
        let x = -1.5 + i as f32 * 1.0;
        inst.set_matrix_at(i, Mat4::from_translation(Vec3::new(x, -0.72, 1.65)));
    }
    scene.add_instanced_mesh(inst);

    // Translucent alpha-blended untextured mesh (`LeanUntextured` in sorted transparent phase).
    scene.add_mesh(
        Mesh::new(
            SphereGeometry::new(0.42, 20),
            tag(StandardMaterial::dielectric_hex(0x66ccff, 0.15).with_opacity(0.55)),
        )
        .with_xyz(0.75, -0.35, 1.4),
    );

    scene
}

fn assert_rgba_matches(label: &str, lean: &[u8], physical: &[u8]) {
    assert_eq!(lean.len(), physical.len());
    let mut max_diff = 0_u8;
    let mut sum_diff = 0_u64;
    let mut over_one_pixels = 0_usize;
    let mut lit_pixels = 0_usize;
    for (a, b) in lean
        .as_chunks::<4>()
        .0
        .iter()
        .zip(physical.as_chunks::<4>().0)
    {
        if a[0] > 25 || a[1] > 25 || a[2] > 25 {
            lit_pixels += 1;
        }
        let mut px_max = 0_u8;
        for c in 0..4 {
            let d = a[c].abs_diff(b[c]);
            px_max = px_max.max(d);
            sum_diff += u64::from(d);
        }
        max_diff = max_diff.max(px_max);
        if px_max > 1 {
            over_one_pixels += 1;
        }
    }
    let total_pixels = lean.len() / 4;
    let mean_diff = sum_diff as f64 / lean.len() as f64;
    assert!(
        lit_pixels > 1500,
        "{label}: rendered frame was unexpectedly dark ({lit_pixels})"
    );
    // Discrete checkerboard / gobo texel boundaries and PCF `Depth32Float` taps can shift by 1 tap
    // on ~3 boundary pixels (<0.1% of the frame) under 1-ULP varying FMA scheduling, while >99.9%
    // of pixels match within <= 1 LSB and mean channel error stays < 0.01 LSB.
    assert!(
        max_diff <= 12 && over_one_pixels * 500 <= total_pixels && mean_diff < 0.01,
        "{label}: lean PBR diverged from physical PBR (max_diff={max_diff}, over_one={over_one_pixels}/{total_pixels}, mean_diff={mean_diff:.5})"
    );
}

#[test]
fn lean_untextured_and_textured_pbr_match_physical_across_msaa_prepass_and_ibl() {
    let Some(ctx) = gpu() else { return };
    let camera = PerspectiveCamera::new(0.72, 1.0, 0.1, 60.0)
        .look_at(Vec3::new(0.3, 1.8, 5.6), Vec3::new(0.0, -0.1, 0.0))
        .into_camera();

    for (samples, prepass, atmo_ibl, shadows) in [
        (1_u32, true, false, false),
        (1, true, false, true),
        (4, true, false, true),
        (1, false, true, true),
    ] {
        let label =
            format!("samples={samples} prepass={prepass} atmo_ibl={atmo_ibl} shadows={shadows}");
        let lean_scene = build_parity_scene(false, atmo_ibl, shadows);
        let phys_scene = build_parity_scene(true, atmo_ibl, shadows);

        let out_formats = TargetFormats::single_sample();
        let lean_target = OffscreenTarget::new(&ctx.device, 96, 96, out_formats);
        let phys_target = OffscreenTarget::new(&ctx.device, 96, 96, out_formats);

        let mut lean_renderer = Renderer::new(&ctx.device, out_formats);
        lean_renderer.set_depth_prepass(prepass);
        let mut phys_renderer = Renderer::new(&ctx.device, out_formats);
        phys_renderer.set_depth_prepass(prepass);

        let post = PostProcessConfig::new().with_fxaa(false);
        let mut lean_comp = EffectComposer::with_config(&ctx.device, 96, 96, samples, post);
        let mut phys_comp = EffectComposer::with_config(&ctx.device, 96, 96, samples, post);

        // First verify raw direct rendering without post-processing composer:
        lean_renderer.render(&ctx.device, &ctx.queue, &lean_scene, &camera, &lean_target);
        phys_renderer.render(&ctx.device, &ctx.queue, &phys_scene, &camera, &phys_target);
        let raw_lean = lean_target
            .read_rgba(&ctx.device, &ctx.queue)
            .expect("read raw lean");
        let raw_phys = phys_target
            .read_rgba(&ctx.device, &ctx.queue)
            .expect("read raw phys");
        assert_rgba_matches(&format!("raw {label}"), &raw_lean, &raw_phys);

        // Render twice so frame-2 cached RenderBundle & GPU-cull steady-state paths run too.
        for _ in 0..2 {
            lean_renderer.render_with_composer(
                &mut lean_comp,
                &ctx.device,
                &ctx.queue,
                &lean_scene,
                &camera,
                &lean_target,
            );
            phys_renderer.render_with_composer(
                &mut phys_comp,
                &ctx.device,
                &ctx.queue,
                &phys_scene,
                &camera,
                &phys_target,
            );
        }

        let lean_px = lean_target
            .read_rgba(&ctx.device, &ctx.queue)
            .expect("read lean target");
        let phys_px = phys_target
            .read_rgba(&ctx.device, &ctx.queue)
            .expect("read physical target");
        assert_rgba_matches(&label, &lean_px, &phys_px);
    }
}

#[test]
fn mixed_profiles_in_same_geometry_batch_do_not_miscoalesce_and_invalidate_bundles() {
    let Some(ctx) = gpu() else { return };
    let mut scene = Scene::new()
        .with_directional_light(DirectionalLight::new(Vec3::new(-0.4, -1.0, -0.6), 2.0));
    let tex = scene.add_texture(Texture2D::checkerboard(16, 2, 0xff4422, 0x2244ff));

    // Three `BoxGeometry` meshes sharing `GeoKey::Box` with three distinct profiles:
    // 1. `LeanUntextured`
    let mutable_box = scene.add_mesh(
        Mesh::new(BoxGeometry::cube(0.9), StandardMaterial::gold()).with_xyz(-1.3, 0.0, 0.0),
    );
    // 2. `LeanTextured`
    scene.add_mesh(
        Mesh::new(
            BoxGeometry::cube(0.9),
            StandardMaterial::default().with_albedo_map(tex),
        )
        .with_xyz(0.0, 0.0, 0.0),
    );
    // 3. `Physical` (clearcoat)
    scene.add_mesh(
        Mesh::new(
            BoxGeometry::cube(0.9),
            StandardMaterial::dielectric_hex(0x2266cc, 0.25).with_clearcoat(1.0, 0.06),
        )
        .with_xyz(1.3, 0.0, 0.0),
    );

    let camera = PerspectiveCamera::new(0.65, 16.0 / 9.0, 0.1, 50.0)
        .look_at(Vec3::new(0.0, 0.8, 4.5), Vec3::ZERO)
        .into_camera();
    let formats = TargetFormats::single_sample();
    let target = OffscreenTarget::new(&ctx.device, 96, 54, formats);
    let mut renderer = Renderer::new(&ctx.device, formats);

    for _ in 0..3 {
        renderer.render(&ctx.device, &ctx.queue, &scene, &camera, &target);
    }
    // 3 distinct profiles on `GeoKey::Box` -> 3 separate draw calls, replayed via RenderBundle on frame 3.
    assert_eq!(renderer.stats().draw_calls, 3);
    assert_eq!(renderer.stats().render_bundle_replays, 1);
    let before = target.read_rgba(&ctx.device, &ctx.queue).expect("readback");

    // Promote the left box in-place from `LeanUntextured` to `Physical` (`iridescence` + `clearcoat`):
    // the cached RenderBundle must invalidate immediately and re-shade with the physical pipeline.
    if let Some(mat) = scene.material_mut(mutable_box) {
        *mat = StandardMaterial::metal_hex(0x112244, 0.12)
            .with_clearcoat(1.0, 0.05)
            .with_iridescence(1.0, 1.3);
    }
    renderer.render(&ctx.device, &ctx.queue, &scene, &camera, &target);
    assert_eq!(renderer.stats().render_bundle_replays, 0);
    let after = target.read_rgba(&ctx.device, &ctx.queue).expect("readback");
    assert_ne!(
        before, after,
        "in-place profile transition must invalidate RenderBundle and re-shade"
    );
}
