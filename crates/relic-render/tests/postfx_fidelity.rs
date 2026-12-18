//! GPU regression tests for PostFX visual fidelity upgrades:
//! - Material normal-map and roughness-map sampling in `SsrSurfacePipeline`
//! - Energy-conserving SSR resolve that preserves emissive surfaces and direct lighting
//! - Sky-depth masking (`LightShaftConfig::with_sky_mask`) for volumetric light shafts
//! - Lightweight 8-tap IGN-jittered contact shadows (`ContactShadowConfig`)

use glam::Vec3;
use relic_core::{
    AmbientLight, BoxGeometry, Camera, DetailMap, DirectionalLight, Mesh, PerspectiveCamera,
    PlaneGeometry, Scene, StandardMaterial, Texture2D,
};
use relic_render::{
    BloomConfig, ContactShadowConfig, EffectComposer, GpuContext, LightShaftConfig,
    OffscreenTarget, PostProcessConfig, Renderer, SsaoConfig, SsrConfig, TargetFormats,
    ToneMapping,
};

const W: u32 = 160;
const H: u32 = 120;

fn gpu() -> Option<GpuContext> {
    match GpuContext::headless() {
        Ok(gpu) => Some(gpu),
        Err(e) => {
            eprintln!("skipping GPU test: {e}");
            None
        }
    }
}

fn bare() -> PostProcessConfig {
    PostProcessConfig::new()
        .with_ssao(SsaoConfig::disabled())
        .with_bloom(BloomConfig::disabled())
        .with_tone_mapping(ToneMapping::None)
        .with_fxaa(false)
}

fn camera() -> Camera {
    PerspectiveCamera::new(0.75, W as f32 / H as f32, 0.1, 60.0)
        .look_at(Vec3::new(0.0, 2.0, 4.5), Vec3::new(0.0, 0.4, 0.0))
        .into_camera()
}

struct Rig<'a> {
    gpu: &'a GpuContext,
    renderer: Renderer,
    composer: EffectComposer,
    output: OffscreenTarget,
}

impl<'a> Rig<'a> {
    fn new(gpu: &'a GpuContext, samples: u32) -> Self {
        let composer = EffectComposer::with_config(&gpu.device, W, H, samples, bare());
        let renderer = Renderer::new(&gpu.device, composer.hdr_formats());
        let output = OffscreenTarget::new(
            &gpu.device,
            W,
            H,
            TargetFormats {
                samples: 1,
                ..TargetFormats::default()
            },
        );
        Self {
            gpu,
            renderer,
            composer,
            output,
        }
    }

    fn render(&mut self, scene: &Scene, cam: &Camera, config: PostProcessConfig) -> Frame {
        self.composer.set_config(config);
        self.renderer.render_with_composer(
            &mut self.composer,
            &self.gpu.device,
            &self.gpu.queue,
            scene,
            cam,
            &self.output,
        );
        Frame {
            rgba: self
                .output
                .read_rgba(&self.gpu.device, &self.gpu.queue)
                .expect("readback"),
        }
    }
}

struct Frame {
    rgba: Vec<u8>,
}

impl Frame {
    fn at(&self, cam: &Camera, world: Vec3, radius: i32) -> [f32; 3] {
        let clip = cam.view_proj() * world.extend(1.0);
        assert!(
            clip.w > 0.0,
            "probe point {world:?} must lie in front of camera"
        );
        let ndc = clip.truncate() / clip.w;
        let cx = ((ndc.x * 0.5 + 0.5) * W as f32) as i32;
        let cy = ((0.5 - ndc.y * 0.5) * H as f32) as i32;
        let mut sum = [0.0f32; 3];
        let mut count = 0.0f32;
        for dy in -radius..=radius {
            for dx in -radius..=radius {
                let x = (cx + dx).clamp(0, W as i32 - 1) as usize;
                let y = (cy + dy).clamp(0, H as i32 - 1) as usize;
                let off = (y * W as usize + x) * 4;
                sum[0] += f32::from(self.rgba[off]);
                sum[1] += f32::from(self.rgba[off + 1]);
                sum[2] += f32::from(self.rgba[off + 2]);
                count += 1.0;
            }
        }
        [sum[0] / count, sum[1] / count, sum[2] / count]
    }
}

fn luma(rgb: [f32; 3]) -> f32 {
    0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
}

fn redness(rgb: [f32; 3]) -> f32 {
    rgb[0] - 0.5 * (rgb[1] + rgb[2])
}

fn blueness(rgb: [f32; 3]) -> f32 {
    rgb[2] - 0.5 * (rgb[0] + rgb[1])
}

/// `SsrSurfacePipeline` must sample material roughness maps rather than relying only on the
/// uniform material roughness scalar.
#[test]
fn ssr_respects_material_roughness_map() {
    let Some(gpu) = gpu() else { return };
    let cam = camera();
    let mirror_point = Vec3::new(0.0, 0.0, 1.0);

    let build_scene = |roughness_byte: u8| {
        let mut scene = Scene::new()
            .with_background(0x000000)
            .with_ambient_light(AmbientLight::new(0xffffff, 0.25))
            .with_directional_light(DirectionalLight::new(Vec3::new(1.0, 1.2, 0.5), 1.4));
        let rough_tex = scene.add_texture(Texture2D::from_linear_rgba8(
            2,
            2,
            [255, roughness_byte, 255, 255].repeat(4),
        ));
        let floor_mat = StandardMaterial::metal_hex(0xffffff, 1.0).with_roughness_map(rough_tex);
        scene.add_mesh(Mesh::new(PlaneGeometry::new(10.0, 10.0), floor_mat));
        scene.add_mesh(
            Mesh::new(
                BoxGeometry::new(1.2, 1.2, 1.2),
                StandardMaterial::emissive_hex(0xff2010, 1.6),
            )
            .with_xyz(0.0, 0.6, -1.1),
        );
        scene
    };

    let mut rig = Rig::new(&gpu, 1);

    // Smooth roughness map (g ≈ 0.08): floor must strongly reflect the red box.
    let smooth_scene = build_scene(20);
    let smooth_off = rig.render(&smooth_scene, &cam, bare());
    let smooth_on = rig.render(&smooth_scene, &cam, bare().with_ssr(SsrConfig::new()));
    let (r_off, r_on) = (
        redness(smooth_off.at(&cam, mirror_point, 2)),
        redness(smooth_on.at(&cam, mirror_point, 2)),
    );
    assert!(
        r_on > r_off + 35.0,
        "smooth roughness map must enable SSR reflection: off={r_off:.1}, on={r_on:.1}"
    );

    // Rough roughness map (g ≈ 0.95): SSR must skip the floor.
    let rough_scene = build_scene(242);
    let rough_off = rig.render(&rough_scene, &cam, bare());
    let rough_on = rig.render(&rough_scene, &cam, bare().with_ssr(SsrConfig::new()));
    let (q_off, q_on) = (
        luma(rough_off.at(&cam, mirror_point, 2)),
        luma(rough_on.at(&cam, mirror_point, 2)),
    );
    assert!(
        (q_on - q_off).abs() < 2.0,
        "rough roughness map must suppress SSR reflection: off={q_off:.1}, on={q_on:.1}"
    );
}

/// `SsrSurfacePipeline` must perturb view-space normals using material normal maps so reflected
/// rays bend with surface micro-geometry rather than flat geometric normals.
#[test]
fn ssr_respects_material_normal_map() {
    let Some(gpu) = gpu() else { return };
    let cam = camera();
    let mirror_point = Vec3::new(0.0, 0.0, 1.0);

    let build_scene = |normal_rgba: [u8; 4]| {
        let mut scene = Scene::new()
            .with_background(0x000000)
            .with_ambient_light(AmbientLight::new(0xffffff, 0.2))
            .with_directional_light(DirectionalLight::new(Vec3::new(0.0, 1.0, 0.4), 0.8));
        let normal_tex =
            scene.add_texture(Texture2D::from_linear_rgba8(2, 2, normal_rgba.repeat(4)));
        let floor_mat = StandardMaterial::metal_hex(0xffffff, 0.08).with_normal_map(normal_tex);
        scene.add_mesh(Mesh::new(PlaneGeometry::new(12.0, 12.0), floor_mat));
        // Red beacon centered directly in front of the flat mirror ray.
        scene.add_mesh(
            Mesh::new(
                BoxGeometry::new(0.9, 1.6, 0.6),
                StandardMaterial::emissive_hex(0xff2010, 1.8),
            )
            .with_xyz(0.0, 0.8, -1.2),
        );
        // Wide blue beacon to the +X side, reachable only when the normal map tilts the ray.
        scene.add_mesh(
            Mesh::new(
                BoxGeometry::new(2.2, 2.2, 0.8),
                StandardMaterial::emissive_hex(0x1040ff, 2.0),
            )
            .with_xyz(1.9, 1.1, -1.1),
        );
        scene
    };

    let mut rig = Rig::new(&gpu, 1);

    // Flat tangent-space normal (0, 0, 1): reflects the centered red box.
    let flat_scene = build_scene([128, 128, 255, 255]);
    let flat_on = rig.render(&flat_scene, &cam, bare().with_ssr(SsrConfig::new()));
    let flat_rgb = flat_on.at(&cam, mirror_point, 2);
    assert!(
        redness(flat_rgb) > 35.0,
        "flat normal map must reflect the centered red box: {flat_rgb:?}"
    );

    // Tilted tangent-space normal (+X tilt: R=215, G=128, B=220): bends reflection into the blue box.
    let tilted_scene = build_scene([215, 128, 220, 255]);
    let tilted_on = rig.render(&tilted_scene, &cam, bare().with_ssr(SsrConfig::new()));
    let tilted_rgb = tilted_on.at(&cam, mirror_point, 2);
    assert!(
        blueness(tilted_rgb) > redness(tilted_rgb) + 20.0,
        "tilted normal map must steer SSR reflection toward the blue beacon: flat={flat_rgb:?}, tilted={tilted_rgb:?}"
    );
}

/// Energy-conserving SSR must not darken emissive surfaces or heavily darken direct lighting on
/// glossy dielectrics, and must stay bounded even when `intensity > 1.0`.
#[test]
fn ssr_preserves_emissive_and_direct_lighting() {
    let Some(gpu) = gpu() else { return };
    let cam = camera();
    let mirror_point = Vec3::new(0.0, 0.0, 1.0);

    let mut rig = Rig::new(&gpu, 1);

    // 1. Low-roughness emissive floor facing a dark box must not be darkened by SSR.
    let mut emissive_scene = Scene::new()
        .with_background(0x000000)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.1));
    let mut emissive_floor = StandardMaterial::emissive_hex(0xd0b080, 0.85);
    emissive_floor.roughness = 0.08;
    emissive_scene.add_mesh(Mesh::new(PlaneGeometry::new(10.0, 10.0), emissive_floor));
    emissive_scene.add_mesh(
        Mesh::new(
            BoxGeometry::new(1.6, 1.6, 1.6),
            StandardMaterial::dielectric_hex(0x050505, 0.9),
        )
        .with_xyz(0.0, 0.8, -1.1),
    );
    let em_off = rig.render(&emissive_scene, &cam, bare());
    let em_on = rig.render(
        &emissive_scene,
        &cam,
        bare().with_ssr(SsrConfig::new().with_intensity(1.5)),
    );
    let (e_off, e_on) = (
        luma(em_off.at(&cam, mirror_point, 2)),
        luma(em_on.at(&cam, mirror_point, 2)),
    );
    assert!(
        (e_on - e_off).abs() < 2.0,
        "emissive low-roughness surface must not be darkened by SSR: off={e_off:.1}, on={e_on:.1}"
    );

    // 2. Direct-lit glossy dielectric floor reflecting a dark box must retain its direct lighting.
    let mut direct_scene = Scene::new()
        .with_background(0x000000)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.05))
        .with_directional_light(DirectionalLight::new(Vec3::new(0.2, 1.0, 0.3), 1.2));
    direct_scene.add_mesh(Mesh::new(
        PlaneGeometry::new(10.0, 10.0),
        StandardMaterial::dielectric_hex(0xd8d8d8, 0.08),
    ));
    direct_scene.add_mesh(
        Mesh::new(
            BoxGeometry::new(1.6, 1.6, 1.6),
            StandardMaterial::dielectric_hex(0x040404, 0.9),
        )
        .with_xyz(0.0, 0.8, -1.1),
    );
    let dir_off = rig.render(&direct_scene, &cam, bare());
    let dir_on = rig.render(
        &direct_scene,
        &cam,
        bare().with_ssr(SsrConfig::new().with_intensity(1.5)),
    );
    let (d_off, d_on) = (
        luma(dir_off.at(&cam, mirror_point, 2)),
        luma(dir_on.at(&cam, mirror_point, 2)),
    );
    assert!(
        d_on >= d_off * 0.92,
        "direct-lit dielectric floor must not be darkened by SSR: off={d_off:.1}, on={d_on:.1}"
    );
}

/// `LightShaftConfig::with_sky_mask(true)` must suppress volumetric scatter on unoccluded sky /
/// far-plane pixels while preserving light shafts in front of scene geometry.
#[test]
fn light_shafts_sky_mask_suppresses_unoccluded_sky_only() {
    let Some(gpu) = gpu() else { return };
    let mut scene = Scene::new()
        .with_background(0x000000)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.05))
        .with_directional_light(DirectionalLight::new(Vec3::Y, 1.6).with_cast_shadow(true));

    // Three roof slats forming illuminated gaps at x = -1 and x = +1.
    for x in [-2.0, 0.0, 2.0] {
        scene.add_mesh(
            Mesh::new(BoxGeometry::new(1.0, 0.1, 2.0), StandardMaterial::ceramic())
                .with_xyz(x, 3.0, 0.0),
        );
    }
    // A dark back wall covering ONLY the right gap (+X), leaving the left gap (-X) open to sky.
    scene.add_mesh(
        Mesh::new(
            BoxGeometry::new(2.2, 4.0, 0.2),
            StandardMaterial::dielectric_hex(0x050505, 0.9),
        )
        .with_xyz(1.2, 1.5, -2.5),
    );

    let cam = PerspectiveCamera::new(0.7, W as f32 / H as f32, 0.1, 60.0)
        .look_at(Vec3::new(0.0, 1.5, 6.0), Vec3::new(0.0, 1.5, 0.0))
        .into_camera();
    let sky_gap = Vec3::new(-1.0, 1.5, 0.0);
    let wall_gap = Vec3::new(1.0, 1.5, 0.0);

    let shafts_base = LightShaftConfig::new()
        .with_intensity(1.0)
        .with_density(0.06)
        .with_max_distance(8.0);

    let mut rig = Rig::new(&gpu, 1);
    let off = rig.render(&scene, &cam, bare());
    let unmasked = rig.render(&scene, &cam, bare().with_light_shafts(shafts_base));
    let masked = rig.render(
        &scene,
        &cam,
        bare().with_light_shafts(shafts_base.with_sky_mask(true)),
    );

    let sky_off = luma(off.at(&cam, sky_gap, 2));
    let sky_unmasked = luma(unmasked.at(&cam, sky_gap, 2));
    let sky_masked = luma(masked.at(&cam, sky_gap, 2));
    let wall_off = luma(off.at(&cam, wall_gap, 2));
    let wall_masked = luma(masked.at(&cam, wall_gap, 2));

    assert!(
        sky_unmasked > sky_off + 12.0,
        "unmasked light shafts must glow over open sky: off={sky_off:.1}, unmasked={sky_unmasked:.1}"
    );
    assert!(
        (sky_masked - sky_off).abs() < 1.5,
        "sky-masked light shafts must suppress open sky: off={sky_off:.1}, masked={sky_masked:.1}"
    );
    assert!(
        wall_masked > wall_off + 12.0,
        "sky-masked light shafts must still illuminate geometry in front of the wall: off={wall_off:.1}, masked={wall_masked:.1}"
    );
}

/// Lightweight 8-tap IGN-jittered contact shadows must darken floor crevices beside an occluder
/// while keeping open floor lit and shielding emissive surfaces.
#[test]
fn contact_shadows_8_tap_darkens_crevice_and_shields_emissive() {
    let Some(gpu) = gpu() else { return };
    let cam = camera();
    let mut scene = Scene::new()
        .with_background(0x000000)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.35))
        .with_directional_light(DirectionalLight::new(Vec3::new(1.0, 0.9, 0.2), 1.4));
    scene.add_mesh(Mesh::new(
        PlaneGeometry::new(12.0, 12.0),
        StandardMaterial::dielectric_hex(0x9a9a9a, 0.9),
    ));
    let block_center = Vec3::new(-0.3, 0.11, 0.8);
    scene.add_mesh(
        Mesh::new(
            BoxGeometry::new(0.22, 0.22, 0.22),
            StandardMaterial::ceramic(),
        )
        .with_position(block_center),
    );
    let emissive_pos = Vec3::new(1.4, 0.25, 0.8);
    scene.add_mesh(
        Mesh::new(
            BoxGeometry::new(0.5, 0.5, 0.5),
            StandardMaterial::emissive_hex(0xffe080, 1.8),
        )
        .with_position(emissive_pos),
    );

    let mut rig = Rig::new(&gpu, 1);
    let off = rig.render(&scene, &cam, bare());
    let on = rig.render(
        &scene,
        &cam,
        bare().with_contact_shadows(ContactShadowConfig::new().with_steps(8)),
    );

    let crevice = block_center + Vec3::new(-0.19, -0.11, 0.04);
    let open = Vec3::new(-2.0, 0.0, 0.8);
    let (c_off, c_on) = (
        luma(off.at(&cam, crevice, 1)),
        luma(on.at(&cam, crevice, 1)),
    );
    let (o_off, o_on) = (luma(off.at(&cam, open, 2)), luma(on.at(&cam, open, 2)));
    let (e_off, e_on) = (
        luma(off.at(&cam, emissive_pos, 1)),
        luma(on.at(&cam, emissive_pos, 1)),
    );

    assert!(
        c_on + 10.0 < c_off,
        "8-tap contact shadows must darken floor crevice: off={c_off:.1}, on={c_on:.1}"
    );
    assert!(
        (o_on - o_off).abs() < 2.0,
        "open floor must stay lit: off={o_off:.1}, on={o_on:.1}"
    );
    assert!(
        (e_on - e_off).abs() < 2.0,
        "emissive surface must be shielded from contact shadow darkening: off={e_off:.1}, on={e_on:.1}"
    );
}

/// `SsrSurfacePipeline` must apply physical material wetness (`StandardMaterial::with_wetness`),
/// turning a rough porous dry stone floor (`roughness = 0.82 > max_roughness`) into a glossy
/// puddle receiver where height cavities pool standing water.
#[test]
fn ssr_respects_material_wetness_puddles() {
    let Some(gpu) = gpu() else { return };
    let cam = camera();
    let mirror_point = Vec3::new(0.0, 0.0, 1.0);

    let build_scene = |wetness: f32| {
        let mut scene = Scene::new()
            .with_background(0x000000)
            .with_ambient_light(AmbientLight::new(0xffffff, 0.15))
            .with_directional_light(DirectionalLight::new(Vec3::new(0.2, 1.0, 0.4), 0.9));
        // Flat normal with low height alpha (`a = 25`) marking a recessed puddle cavity.
        let puddle_normal = scene.add_texture(Texture2D::from_linear_rgba8(
            2,
            2,
            [128, 128, 255, 25].repeat(4),
        ));
        let floor_mat = StandardMaterial::dielectric_hex(0x666a73, 0.82)
            .with_normal_map(puddle_normal)
            .with_wetness(wetness);
        scene.add_mesh(Mesh::new(PlaneGeometry::new(12.0, 12.0), floor_mat));
        scene.add_mesh(
            Mesh::new(
                BoxGeometry::new(1.4, 1.6, 1.0),
                StandardMaterial::emissive_hex(0xff2410, 2.2),
            )
            .with_xyz(0.0, 0.8, -1.1),
        );
        scene
    };

    let mut rig = Rig::new(&gpu, 1);

    // Dry stone (`roughness = 0.82 >= max_roughness = 0.6`): SSR skips the floor.
    let dry = build_scene(0.0);
    let dry_off = rig.render(&dry, &cam, bare());
    let dry_on = rig.render(&dry, &cam, bare().with_ssr(SsrConfig::new()));
    let (d_off, d_on) = (
        redness(dry_off.at(&cam, mirror_point, 2)),
        redness(dry_on.at(&cam, mirror_point, 2)),
    );
    assert!(
        (d_on - d_off).abs() < 2.0,
        "dry rough floor must receive no SSR reflection: off={d_off:.1}, on={d_on:.1}"
    );

    // Wet stone (`wetness = 0.85` in a recessed puddle): pooled water sharpens roughness and reflects.
    let wet = build_scene(0.85);
    let wet_off = rig.render(&wet, &cam, bare());
    let wet_on = rig.render(&wet, &cam, bare().with_ssr(SsrConfig::new()));
    let (w_off, w_on) = (
        redness(wet_off.at(&cam, mirror_point, 2)),
        redness(wet_on.at(&cam, mirror_point, 2)),
    );
    assert!(
        w_on > w_off + 18.0,
        "wetness puddle must enable glossy SSR reflection on rough stone: off={w_off:.1}, on={w_on:.1}"
    );
}

/// `SsrSurfacePipeline`'s `@group(2)` surface-detail variant must perturb reflection normals from
/// a bound [`DetailMap`] even when the base normal map is flat.
#[test]
fn ssr_respects_detail_normal_map() {
    let Some(gpu) = gpu() else { return };
    let cam = camera();
    let mirror_point = Vec3::new(0.0, 0.0, 1.0);

    let build_scene = |detail_nx_byte: u8| {
        let mut scene = Scene::new()
            .with_background(0x000000)
            .with_ambient_light(AmbientLight::new(0xffffff, 0.2))
            .with_directional_light(DirectionalLight::new(Vec3::new(0.0, 1.0, 0.4), 0.8));
        let flat_normal = scene.add_texture(Texture2D::from_linear_rgba8(
            2,
            2,
            [128, 128, 255, 255].repeat(4),
        ));
        // Packed detail map: R=albedo (128 neutral), G=normal.x, B=normal.y (128 neutral).
        let detail_tex = scene.add_texture(Texture2D::from_linear_rgba8(
            2,
            2,
            [128, detail_nx_byte, 128, 255].repeat(4),
        ));
        let floor_mat = StandardMaterial::metal_hex(0xffffff, 0.08)
            .with_normal_map(flat_normal)
            .with_detail_map(
                DetailMap::new(detail_tex)
                    .with_albedo_strength(0.0)
                    .with_normal_strength(1.0),
            );
        scene.add_mesh(Mesh::new(PlaneGeometry::new(12.0, 12.0), floor_mat));
        scene.add_mesh(
            Mesh::new(
                BoxGeometry::new(0.9, 1.6, 0.6),
                StandardMaterial::emissive_hex(0xff2010, 1.8),
            )
            .with_xyz(0.0, 0.8, -1.2),
        );
        scene.add_mesh(
            Mesh::new(
                BoxGeometry::new(2.2, 2.2, 0.8),
                StandardMaterial::emissive_hex(0x1040ff, 2.0),
            )
            .with_xyz(1.9, 1.1, -1.1),
        );
        scene
    };

    let mut rig = Rig::new(&gpu, 1);
    let neutral_rgb = rig
        .render(&build_scene(128), &cam, bare().with_ssr(SsrConfig::new()))
        .at(&cam, mirror_point, 2);
    let tilted_rgb = rig
        .render(&build_scene(215), &cam, bare().with_ssr(SsrConfig::new()))
        .at(&cam, mirror_point, 2);

    assert!(
        redness(neutral_rgb) > 35.0,
        "neutral detail normal must reflect centered red beacon: {neutral_rgb:?}"
    );
    assert!(
        blueness(tilted_rgb) > redness(tilted_rgb) + 20.0,
        "tilted detail normal must steer SSR reflection into blue beacon: neutral={neutral_rgb:?}, tilted={tilted_rgb:?}"
    );
}

/// Stochastic GGX temporal SSR must smoothly accumulate rough glossy reflections over consecutive
/// frames and reset cleanly on a camera cut without leaking stale history from the previous view.
#[test]
fn ssr_stochastic_ggx_converges_temporally_and_resets_on_camera_cut() {
    let Some(gpu) = gpu() else { return };
    let mut scene = Scene::new()
        .with_background(0x000000)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.12))
        .with_directional_light(DirectionalLight::new(Vec3::new(0.0, 1.0, 0.4), 0.7));
    scene.add_mesh(Mesh::new(
        PlaneGeometry::new(24.0, 24.0),
        StandardMaterial::metal_hex(0xffffff, 0.34),
    ));
    // Front (+Z view) has a bright red beacon; opposite (-Z view) has a dark empty horizon.
    scene.add_mesh(
        Mesh::new(
            BoxGeometry::new(1.4, 2.0, 0.8),
            StandardMaterial::emissive_hex(0xff2010, 2.4),
        )
        .with_xyz(0.0, 1.0, -1.3),
    );

    let cam_front = camera();
    let cam_cut = PerspectiveCamera::new(0.75, W as f32 / H as f32, 0.1, 60.0)
        .look_at(Vec3::new(0.0, 2.0, -6.5), Vec3::new(0.0, 0.4, -10.5))
        .into_camera();

    let cfg = bare().with_ssr(SsrConfig::new().with_temporal(true));
    let mut rig = Rig::new(&gpu, 1);

    // Accumulate 8 temporal frames looking at the red beacon.
    let mut settled_front = rig.render(&scene, &cam_front, cfg);
    for _ in 0..7 {
        settled_front = rig.render(&scene, &cam_front, cfg);
    }
    let front_red = redness(settled_front.at(&cam_front, Vec3::new(0.0, 0.0, 1.0), 3));
    assert!(
        front_red > 25.0,
        "rough glossy floor (r=0.34) must reflect the red beacon across the GGX cone: {front_red:.1}"
    );

    // Camera cut (>180 deg turn to empty dark floor): history must reset immediately on frame 1.
    let after_cut = rig.render(&scene, &cam_cut, cfg);
    let cut_red = redness(after_cut.at(&cam_cut, Vec3::new(0.0, 0.0, -8.5), 3));
    assert!(
        cut_red.abs() < 2.0,
        "camera cut must drop SSR history without ghosting red reflection onto empty floor: {cut_red:.1}"
    );
}

/// Distant tilted flat slopes (`|view_z| ~ 200..400 m`, where the 0.45 m SSAO hemisphere radius
/// spans ~1 pixel) must never self-occlude or imprint 45-degree diagonal / scanline hatching from
/// coarse depth-pyramid sub-texel quantization, across both `f32` and opt-in `shader-f16` paths.
#[test]
fn ssao_distant_tilted_slope_has_no_diagonal_hatching_or_false_self_occlusion() {
    let mut contexts = Vec::new();
    if let Some(g32) = gpu() {
        contexts.push(("f32", g32));
    }
    if let Ok(g16) =
        GpuContext::headless_with(relic_render::GpuContextOptions::new().with_shader_f16(true))
    {
        contexts.push(("f16", g16));
    }
    if contexts.is_empty() {
        return;
    }

    let mut scene = Scene::new()
        .with_background(0x000000)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.85));
    // Large flat hillside tilted across both X and Y at ~260 m view distance.
    let slope_rot = glam::Quat::from_rotation_y(0.42) * glam::Quat::from_rotation_x(0.95);
    scene.add_mesh(
        Mesh::new(
            PlaneGeometry::new(900.0, 900.0),
            StandardMaterial::from_hex(0xd8d8d8).with_roughness(1.0),
        )
        .with_xyz(0.0, -40.0, -260.0)
        .with_rotation(slope_rot),
    );
    let cam = PerspectiveCamera::new(0.75, W as f32 / H as f32, 0.5, 1200.0)
        .look_at(Vec3::new(0.0, 35.0, 0.0), Vec3::new(0.0, -40.0, -260.0))
        .into_camera();

    for (label, ctx) in &contexts {
        let mut rig = Rig::new(ctx, 1);
        let ref_frame = rig.render(&scene, &cam, bare());
        for (ao_label, ssao_cfg) in [
            ("ssao", SsaoConfig::default().with_intensity(1.4)),
            (
                "vbgi",
                SsaoConfig::default().with_vbgi(true).with_intensity(1.4),
            ),
        ] {
            let ao_frame = rig.render(&scene, &cam, bare().with_ssao(ssao_cfg));
            let mut ref_sum = 0.0_f32;
            let mut ao_sum = 0.0_f32;
            let mut max_hatch = 0.0_f32;
            let mut count = 0.0_f32;

            for y in (H / 2 - 12)..(H / 2 + 12) {
                for x in (W / 2 - 12)..(W / 2 + 12) {
                    let idx = ((y * W + x) * 4) as usize;
                    let idx_r = ((y * W + x + 1) * 4) as usize;
                    let idx_d = (((y + 1) * W + x) * 4) as usize;

                    let r_c = f32::from(ref_frame.rgba[idx]);
                    let a_c = f32::from(ao_frame.rgba[idx]);
                    let a_r = f32::from(ao_frame.rgba[idx_r]);
                    let a_d = f32::from(ao_frame.rgba[idx_d]);
                    let r_r = f32::from(ref_frame.rgba[idx_r]);
                    let r_d = f32::from(ref_frame.rgba[idx_d]);

                    ref_sum += r_c;
                    ao_sum += a_c;
                    // Isolate AO-induced pixel-to-pixel high-frequency checkerboard / hatching.
                    let ao_lap = (a_c - 0.5 * (a_r + a_d)) - (r_c - 0.5 * (r_r + r_d));
                    max_hatch = max_hatch.max(ao_lap.abs());
                    count += 1.0;
                }
            }

            let ref_mean = ref_sum / count;
            let ao_mean = ao_sum / count;
            assert!(
                ref_mean > 120.0,
                "{label}/{ao_label}: tilted slope must fill center viewport (ref_mean={ref_mean:.1})"
            );
            assert!(
                ao_mean >= ref_mean * 0.97,
                "{label}/{ao_label}: flat distant slope must not falsely self-occlude (ao={ao_mean:.2} vs ref={ref_mean:.2})"
            );
            assert!(
                max_hatch <= 1.5,
                "{label}/{ao_label}: distant slope must be free of 45-degree diagonal hatching (max_hatch={max_hatch:.2})"
            );
        }
    }
}
